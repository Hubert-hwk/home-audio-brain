"""每日简报与多渠道 Webhook 推送（飞书 / Bark / Telegram / 企业微信 / 通用 Webhook）.

完全基于 Python 标准库 `urllib.request`，零额外运行时依赖：
- 支持隐私脱敏（`summary_only=True` 时剥离原始转写并隐藏标记为 `private` 的内容）；
- 支持瞬时网络失败有限次重试；
- 内置 `DailyDigestScheduler` 定时在 `DAILY_SUMMARY_TIME` 自动汇总并推送，按日期幂等防重发。
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

from core.memory import MemoryStore, generate_daily_journal
from core.settings import Config, NotifyConfig

logger = logging.getLogger(__name__)

_RAW_DETAILS_RE = re.compile(r"<details>.*?</details>", re.DOTALL | re.IGNORECASE)
_CODE_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)


@dataclass(frozen=True, slots=True)
class NotifyResult:
    """一次推送调用结果."""

    sent: bool
    channel: str
    status_code: int | None = None
    error: str = ""


def sanitize_for_push(text: str, *, summary_only: bool = True) -> str:
    """脱敏清理：仅推摘要时剥离折叠原文与代码块，避免敏感原文外发."""
    cleaned = text.strip()
    if summary_only:
        cleaned = _RAW_DETAILS_RE.sub("", cleaned)
        cleaned = _CODE_BLOCK_RE.sub("", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned


def build_channel_request(
    config: NotifyConfig,
    *,
    title: str,
    body: str,
    date_str: str = "",
) -> tuple[str, dict[str, Any]]:
    """根据推送渠道构造 (目标 URL, JSON Payload)."""
    ch = config.channel.lower()
    if ch == "feishu":
        if not config.feishu_webhook:
            raise ValueError("FEISHU_WEBHOOK 未配置")
        return config.feishu_webhook, {
            "msg_type": "text",
            "content": {"text": f"{title}\n\n{body}"},
        }
    if ch == "wecom":
        if not config.wecom_webhook:
            raise ValueError("WECOM_WEBHOOK 未配置")
        return config.wecom_webhook, {
            "msgtype": "markdown",
            "markdown": {"content": f"### {title}\n{body}"},
        }
    if ch == "telegram":
        if not config.telegram_bot_token or not config.telegram_chat_id:
            raise ValueError("TELEGRAM_BOT_TOKEN 或 TELEGRAM_CHAT_ID 未配置")
        url = f"https://api.telegram.org/bot{config.telegram_bot_token}/sendMessage"
        return url, {
            "chat_id": config.telegram_chat_id,
            "text": f"{title}\n\n{body}",
        }
    if ch == "bark":
        if not config.bark_url:
            raise ValueError("BARK_URL 未配置")
        return config.bark_url, {
            "title": title,
            "body": body[:2000],
        }
    if ch == "webhook":
        if not config.generic_webhook:
            raise ValueError("GENERIC_WEBHOOK 未配置")
        return config.generic_webhook, {
            "title": title,
            "body": body,
            "date": date_str,
        }
    raise ValueError(f"不支持或未启用推送渠道：{config.channel}")


def build_daily_digest_message(
    date_str: str,
    *,
    store: MemoryStore,
    daily_path: Path | None = None,
    summary_only: bool = True,
) -> tuple[str, str]:
    """合成可用于推送的每日简报（自动过滤私密记忆原文与详情）."""
    items = store.list_by_date(date_str)
    open_comms = store.list_commitments(
        status="open",
        exclude_private=summary_only,
        limit=15,
    )
    private_count = sum(1 for it in items if it.private)

    title = f"🎙️ {date_str} 语音记忆简报（{len(items)} 段）"
    lines: list[str] = []

    if daily_path is not None and daily_path.is_file() and private_count == 0:
        raw = daily_path.read_text(encoding="utf-8")
        if raw.startswith("---"):
            parts = raw.split("---", 2)
            raw = parts[2].strip() if len(parts) >= 3 else raw
        body_clean = sanitize_for_push(raw, summary_only=summary_only)
        if body_clean:
            lines.append(body_clean[:1800])
    else:
        for it in items:
            t_str = datetime.fromtimestamp(it.created_at).strftime("%H:%M")
            if it.private and summary_only:
                lines.append(f"- [{t_str}] [私密片段已脱敏，请在本地看板查看]")
            else:
                snippet = sanitize_for_push(it.summary or it.source_name, summary_only=True)
                first_line = snippet.splitlines()[0] if snippet else it.source_name
                lines.append(f"- [{t_str}] {first_line[:120]}")
        if private_count and summary_only:
            lines.append(f"\n（注：含 {private_count} 条本地私密片段，已自动脱敏）")

    if open_comms:
        lines.append("\n待闭环承诺：")
        for c in open_comms[:8]:
            due = f"（{c.due_date or c.due_hint}）" if (c.due_date or c.due_hint) else ""
            lines.append(f"- [ ] [{c.owner}] {c.content}{due}")

    return title, "\n".join(lines).strip() or "今日暂无公开摘要。"


class Notifier:
    """多渠道 Webhook 推送客户端."""

    def __init__(
        self,
        config: NotifyConfig,
        *,
        urlopen_fn: Callable[..., Any] = urlopen,
        max_retries: int = 2,
        retry_delay_sec: float = 1.0,
    ) -> None:
        self._config = config
        self._urlopen = urlopen_fn
        self._max_retries = max(0, max_retries)
        self._retry_delay = retry_delay_sec

    def send(
        self,
        title: str,
        body: str,
        *,
        date_str: str = "",
    ) -> NotifyResult:
        if self._config.channel == "none":
            return NotifyResult(sent=False, channel="none", error="NOTIFY_CHANNEL=none")

        clean_body = sanitize_for_push(body, summary_only=self._config.summary_only)
        try:
            url, payload = build_channel_request(
                self._config, title=title, body=clean_body, date_str=date_str
            )
        except ValueError as exc:
            return NotifyResult(sent=False, channel=self._config.channel, error=str(exc))

        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        last_err = ""
        for attempt in range(self._max_retries + 1):
            req = Request(
                url,
                data=data,
                headers={"Content-Type": "application/json; charset=utf-8"},
                method="POST",
            )
            try:
                with self._urlopen(req, timeout=10) as resp:
                    status = getattr(resp, "status", 200)
                    if 200 <= status < 300:
                        return NotifyResult(
                            sent=True, channel=self._config.channel, status_code=status
                        )
                    last_err = f"HTTP {status}"
            except Exception as exc:  # noqa: BLE001 — 网络错误不拖垮主流程
                last_err = str(exc)
            if attempt < self._max_retries and self._retry_delay > 0:
                time.sleep(self._retry_delay)

        logger.warning("推送失败（%s）：%s", self._config.channel, last_err)
        return NotifyResult(sent=False, channel=self._config.channel, error=last_err)


class DailyDigestScheduler:
    """每日固定时间（如 22:30）自动生成每日语音日记并推送."""

    def __init__(
        self,
        config: Config,
        *,
        store: MemoryStore | None = None,
        notifier: Notifier | None = None,
        use_llm: bool = True,
        now_fn: Callable[[], datetime] = datetime.now,
    ) -> None:
        self._config = config
        self._store = store or MemoryStore(config.paths.memory_db)
        self._notifier = notifier or Notifier(config.notify)
        self._use_llm = use_llm
        self._now_fn = now_fn
        self._last_pushed_date: str | None = None

    def _target_hm(self) -> tuple[int, int]:
        raw = self._config.daily_summary_time.strip()
        try:
            hh_str, mm_str = raw.split(":", 1)
            return max(0, min(23, int(hh_str))), max(0, min(59, int(mm_str)))
        except ValueError:
            return 22, 30

    def tick_once(self) -> NotifyResult | None:
        """检查是否到达推送时间；若到达且当天尚未推送且有记录则执行汇总与推送."""
        now = self._now_fn()
        date_str = now.strftime("%Y-%m-%d")
        if self._last_pushed_date == date_str:
            return None

        target_h, target_m = self._target_hm()
        if (now.hour, now.minute) < (target_h, target_m):
            return None

        items = self._store.list_by_date(date_str)
        if not items:
            return None

        self._last_pushed_date = date_str
        daily_path: Path | None = None
        try:
            daily_path = generate_daily_journal(
                date_str,
                memory_store=self._store,
                config=self._config,
                use_llm=self._use_llm,
            )
        except Exception as exc:  # noqa: BLE001 — 日记失败仍尽量推送基础摘要
            logger.warning("定时生成每日日记失败，回退基础简报：%s", exc)

        title, body = build_daily_digest_message(
            date_str,
            store=self._store,
            daily_path=daily_path,
            summary_only=self._config.notify.summary_only,
        )
        return self._notifier.send(title, body, date_str=date_str)

    def run_forever(
        self,
        *,
        stop_event: threading.Event | None = None,
        poll_sec: float = 30.0,
    ) -> None:
        stopper = stop_event or threading.Event()
        while not stopper.is_set():
            try:
                self.tick_once()
            except Exception:  # noqa: BLE001
                logger.exception("每日定时推送异常")
            stopper.wait(timeout=poll_sec)
