"""本地个人语音记忆 Web 看板与 REST API（零外部依赖，基于标准库 ThreadingHTTPServer）.

提供：
1. 电子日记日历看板（GET /）：按月展示日历卡片，点击某天查看当日语音日记、时间线、口头标记与原文。
2. 轻量本地 REST API（供前端、快捷指令、局域网设备或任意外部 Agent 调用）：
   - GET /api/stats
   - GET /api/calendar?month=YYYY-MM
   - GET /api/day/YYYY-MM-DD
   - GET /api/search?q=...&scene=...&speaker=...&date=...&limit=...
"""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from core import __version__
from core.asr_diarize import load_voiceprint_gallery
from core.memory import MemoryItem, MemoryStore
from core.scenes import SCENE_LABELS_ZH, SceneType
from core.settings import Config, load_config

logger = logging.getLogger(__name__)

_UI_HTML_PATH = Path(__file__).with_name("web_ui.html")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_MONTH_RE = re.compile(r"^\d{4}-\d{2}$")


def _extract_preview(item: MemoryItem, max_len: int = 90) -> str:
    """从摘要或转写中提取一句干净的日历预览文案."""
    raw = (item.summary or item.transcript or "").strip()
    for line in raw.splitlines():
        clean = line.strip().lstrip("#>-* ").strip()
        if not clean or clean.startswith("```") or clean.startswith("---"):
            continue
        return clean[:max_len] + ("…" if len(clean) > max_len else "")
    return item.source_name


class MemoryWebApp:
    """可脱离 HTTP Server 直接单测的 Web API 业务处理器."""

    def __init__(self, store: MemoryStore, config: Config) -> None:
        self._store = store
        self._config = config

    def get_stats(self) -> dict[str, Any]:
        stats = self._store.stats()
        gallery = load_voiceprint_gallery(self._config.asr.voiceprint_path)
        all_items = self._store.list_recent(limit=500)
        months = sorted({item.recorded_date[:7] for item in all_items}, reverse=True)
        speakers_counter: Counter[str] = Counter()
        for item in all_items:
            for spk in item.speakers:
                speakers_counter[spk] += 1
        return {
            **stats,
            "version": __version__,
            "registered_voiceprints": sorted(gallery.keys()),
            "known_speakers": [spk for spk, _ in speakers_counter.most_common(30)],
            "available_months": months,
            "latest_date": all_items[0].recorded_date if all_items else None,
        }

    def get_calendar(self, month: str | None = None) -> dict[str, Any]:
        target_month = month if (month and _MONTH_RE.match(month)) else datetime.now().strftime("%Y-%m")
        all_items = self._store.list_recent(limit=1000)
        month_items = [it for it in all_items if it.recorded_date.startswith(target_month)]

        by_day: dict[str, list[MemoryItem]] = {}
        for item in month_items:
            by_day.setdefault(item.recorded_date, []).append(item)

        days: dict[str, dict[str, Any]] = {}
        for date_str, items in sorted(by_day.items()):
            items_sorted = sorted(items, key=lambda x: x.created_at)
            scenes = Counter(it.scene for it in items_sorted)
            speakers = []
            seen_spk: set[str] = set()
            for it in items_sorted:
                for spk in it.speakers:
                    if spk not in seen_spk:
                        seen_spk.add(spk)
                        speakers.append(spk)
            bookmarks = [bm for it in items_sorted for bm in it.bookmarks][:4]
            daily_md = self._config.paths.vault / "daily" / f"{date_str}.md"
            days[date_str] = {
                "date": date_str,
                "count": len(items_sorted),
                "total_duration_sec": round(sum(it.duration_sec for it in items_sorted), 1),
                "scenes": dict(scenes),
                "speakers": speakers[:6],
                "bookmarks": bookmarks,
                "preview": _extract_preview(items_sorted[0]),
                "has_daily_journal": daily_md.is_file(),
            }

        return {
            "month": target_month,
            "days": days,
            "active_days_count": len(days),
        }

    def get_day(self, date_str: str) -> dict[str, Any]:
        if not _DATE_RE.match(date_str):
            raise ValueError(f"日期格式非法，应为 YYYY-MM-DD：{date_str}")

        items = self._store.list_by_date(date_str)
        daily_md_path = self._config.paths.vault / "daily" / f"{date_str}.md"
        daily_journal_text = ""
        if daily_md_path.is_file():
            try:
                raw = daily_md_path.read_text(encoding="utf-8")
                # 剥离 YAML frontmatter 以便前端干净展示
                if raw.startswith("---"):
                    parts = raw.split("---", 2)
                    daily_journal_text = parts[2].strip() if len(parts) >= 3 else raw.strip()
                else:
                    daily_journal_text = raw.strip()
            except OSError:
                daily_journal_text = ""

        speakers: list[str] = []
        seen_spk: set[str] = set()
        bookmarks: list[str] = []
        for it in items:
            for spk in it.speakers:
                if spk not in seen_spk:
                    seen_spk.add(spk)
                    speakers.append(spk)
            bookmarks.extend(it.bookmarks)

        return {
            "date": date_str,
            "count": len(items),
            "total_duration_sec": round(sum(it.duration_sec for it in items), 1),
            "speakers": speakers,
            "bookmarks": bookmarks,
            "daily_journal": daily_journal_text,
            "memories": [it.to_dict(include_transcript=True) for it in items],
        }

    def search(
        self,
        *,
        query: str = "",
        scene: str | None = None,
        speaker: str | None = None,
        date: str | None = None,
        limit: int = 20,
    ) -> dict[str, Any]:
        safe_limit = max(1, min(50, int(limit)))
        items = self._store.search(
            query,
            scene=scene or None,
            speaker=speaker or None,
            date=date or None,
            limit=safe_limit,
        )
        return {
            "query": query,
            "count": len(items),
            "results": [it.to_dict(include_transcript=True) for it in items],
        }


def make_handler(app: MemoryWebApp) -> type[BaseHTTPRequestHandler]:
    """构造绑定 MemoryWebApp 的 HTTP 请求处理器类."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            logger.debug("HTTP %s - " + format, self.address_string(), *args)

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, html_bytes: bytes) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html_bytes)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(html_bytes)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            qs = parse_qs(parsed.query)

            try:
                if path == "/":
                    if not _UI_HTML_PATH.is_file():
                        self._send_json({"error": "UI HTML missing"}, HTTPStatus.INTERNAL_SERVER_ERROR)
                        return
                    self._send_html(_UI_HTML_PATH.read_bytes())
                    return

                if path == "/api/stats":
                    self._send_json(app.get_stats())
                    return

                if path == "/api/calendar":
                    month = qs.get("month", [None])[0]
                    self._send_json(app.get_calendar(month))
                    return

                if path.startswith("/api/day/"):
                    date_str = path[len("/api/day/") :]
                    self._send_json(app.get_day(date_str))
                    return

                if path == "/api/search":
                    q = qs.get("q", [""])[0]
                    scene = qs.get("scene", [None])[0]
                    speaker = qs.get("speaker", [None])[0]
                    date = qs.get("date", [None])[0]
                    limit_raw = qs.get("limit", ["20"])[0]
                    limit = int(limit_raw) if limit_raw.isdigit() else 20
                    self._send_json(
                        app.search(query=q, scene=scene, speaker=speaker, date=date, limit=limit)
                    )
                    return

                self._send_json({"error": f"Not found: {path}"}, HTTPStatus.NOT_FOUND)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            except Exception as exc:  # noqa: BLE001
                logger.exception("Web API 异常")
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    return Handler


def create_web_server(
    store: MemoryStore,
    config: Config,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> ThreadingHTTPServer:
    """创建本地 Web 看板服务器实例."""
    app = MemoryWebApp(store, config)
    return ThreadingHTTPServer((host, port), make_handler(app))


def serve_web(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    config: Config | None = None,
) -> None:
    """阻塞启动本地 Web 看板."""
    from core.memory import open_memory_store

    cfg = config or load_config()
    store = open_memory_store(cfg)
    server = create_web_server(store, cfg, host=host, port=port)
    logger.info("Home Audio Brain Web 看板已启动：http://%s:%d", host, port)
    try:
        server.serve_forever()
    finally:
        server.server_close()
