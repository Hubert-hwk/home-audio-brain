"""认知提炼与双模路由.

双模路由逻辑：
- 默认走云端 API（成本低、质量高）
- 检测到私密关键词 → 强制走本地 Ollama
- LLM_PROVIDER=local 时无条件本地

长文本处理：Map-Reduce
- 超过 MAP_CHUNK_CHARS 的转写文本先分段归纳（Map）
- 再对归纳结果做最终合并（Reduce）
- 支持 2 小时以上连续会议
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Final, Literal

from core.scenes import SCENE_LABELS_ZH, SceneType, get_system_prompt
from core.settings import LlmConfig, PathsConfig

logger = logging.getLogger(__name__)

Provider = Literal["cloud", "local"]

# 输出 Markdown 的结构化提示词
_SYSTEM_PROMPT: Final[str] = """你是一个个人会议与对话纪要助手。用户会给你一段语音转写文本（可能来自日常沟通、会议或随想）。

请严格按以下 Markdown 结构输出，不要添加额外解释：

## 核心共识
（这段对话达成的关键结论，2-5 条，每条一行）

## 承诺待办
（明确承诺要做的事，格式：- [ ] 事项 — 责任人 — 时间节点（若无则写"未提及"））
（若没有待办，写"- 无"）

## 关键事实
（重要信息、数据、决定、背景，3-8 条）

## 人脉信息
（提到的具体人名及其身份/关系/关注点；若无则写"无"）

## 一句话摘要
（不超过 50 字的整体概括）
"""

_MAP_PROMPT: Final[str] = """以下是长对话的一个片段。请提炼该片段的关键信息：
- 讨论了什么
- 达成的结论或决定
- 承诺要做的事（含责任人）
- 出现的人名与身份
用简洁的要点列出，不要评论，不要遗漏事实。
"""


class SummarizeError(RuntimeError):
    """提炼失败."""


@dataclass(frozen=True, slots=True)
class CommitmentDraft:
    """从纪要或转写中提取出的结构化承诺/待办."""

    owner: str
    counterparty: str
    content: str
    due_hint: str = ""
    due_date: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "owner": self.owner,
            "counterparty": self.counterparty,
            "content": self.content,
            "due_hint": self.due_hint,
            "due_date": self.due_date,
        }


@dataclass(frozen=True, slots=True)
class SummaryResult:
    """提炼结果."""

    markdown: str
    provider: Provider
    model: str
    private_triggered: bool
    commitments: tuple[CommitmentDraft, ...] = ()


def detect_private(text: str, keywords: list[str]) -> str | None:
    """检测私密关键词，返回命中的关键词（无命中返回 None）."""
    if not keywords:
        return None
    lowered = text.casefold()
    for keyword in keywords:
        if keyword and keyword.casefold() in lowered:
            return keyword
    return None


def route_provider(config: LlmConfig, transcript: str) -> tuple[Provider, str | None]:
    """决定使用云端还是本地.

    返回 (provider, 命中的私密关键词或 None)
    """
    hit = detect_private(transcript, config.private_keywords)
    if hit is not None:
        logger.info("检测到私密关键词 %r，强制本地推理", hit)
        return "local", hit
    if config.provider == "local":
        return "local", None
    return "cloud", None


def _make_client(config: LlmConfig, provider: Provider):
    """构造 OpenAI 兼容客户端."""
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise SummarizeError("缺少 openai 依赖，请 pip install openai") from exc

    if provider == "cloud":
        if not config.cloud_api_key:
            raise SummarizeError(
                "CLOUD_API_KEY 未配置。请复制 .env.example 为 .env 并填入密钥，"
                "或设置 LLM_PROVIDER=local 使用本地 Ollama。"
            )
        return OpenAI(base_url=config.cloud_base_url, api_key=config.cloud_api_key)
    # 本地 Ollama 的 OpenAI 兼容端点
    return OpenAI(base_url=f"{config.ollama_base_url}/v1", api_key="ollama")


def _make_cloud_fallback_client(config: LlmConfig):
    """若配置了备选云端端点（CLOUD_FALLBACK_*），构造兜底 OpenAI 兼容客户端."""
    if not (
        config.cloud_fallback_api_key
        and config.cloud_fallback_base_url
        and config.cloud_fallback_model
    ):
        return None
    try:
        from openai import OpenAI
    except ImportError:
        return None
    return (
        OpenAI(
            base_url=config.cloud_fallback_base_url,
            api_key=config.cloud_fallback_api_key,
        ),
        config.cloud_fallback_model,
    )


def _chat(client, model: str, system: str, user: str, *, temperature: float = 0.3) -> str:
    """发起一次对话请求."""
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=temperature,
        )
    except Exception as exc:  # noqa: BLE001 — 网络/鉴权/额度错误统一包装
        raise SummarizeError(f"LLM 请求失败：{exc}") from exc
    content = response.choices[0].message.content
    if not content:
        raise SummarizeError("LLM 返回空内容")
    return content.strip()


def _split_text(text: str, chunk_chars: int) -> list[str]:
    """按段落边界切分长文本，避免切断句子."""
    if len(text) <= chunk_chars:
        return [text]
    paragraphs = text.split("\n")
    chunks: list[str] = []
    buffer: list[str] = []
    size = 0
    for para in paragraphs:
        para_len = len(para) + 1
        if size + para_len > chunk_chars and buffer:
            chunks.append("\n".join(buffer))
            buffer = []
            size = 0
        buffer.append(para)
        size += para_len
    if buffer:
        chunks.append("\n".join(buffer))
    return chunks


def summarize(
    transcript: str,
    *,
    config: LlmConfig,
    title_hint: str = "",
    scene: SceneType | None = None,
    hotwords_hint: str = "",
) -> SummaryResult:
    """把转写文本提炼为结构化 Markdown（支持按场景自动切换提示词与云端主备容灾）."""
    if not transcript.strip():
        raise SummarizeError("转写文本为空")

    provider, hit = route_provider(config, transcript)
    model = config.cloud_model if provider == "cloud" else config.ollama_model
    client = _make_client(config, provider)
    system_prompt = get_system_prompt(scene) if scene is not None else _SYSTEM_PROMPT

    def _run_with_client(active_client, active_model: str) -> str:
        # ---------- Map 阶段：长文本分段归纳 ----------
        chunks = _split_text(transcript, config.map_chunk_chars)
        if len(chunks) > 1:
            logger.info("长文本分 %d 段进行 Map 归纳", len(chunks))
            partials: list[str] = []
            for index, chunk in enumerate(chunks, start=1):
                logger.info("Map %d/%d", index, len(chunks))
                partial = _chat(
                    active_client,
                    active_model,
                    _MAP_PROMPT,
                    f"片段 {index}：\n\n{chunk}",
                    temperature=0.2,
                )
                partials.append(f"### 片段 {index}\n{partial}")
            material = "\n\n".join(partials)
            header = "以下是长对话各片段的归纳结果，请综合后输出最终纪要。"
        else:
            material = transcript
            header = "以下是语音转写原文，请按模板整理。"

        # ---------- Reduce 阶段：最终结构化 ----------
        user_prompt = f"{header}\n\n{material}"
        if hotwords_hint:
            user_prompt = (
                f"（个人专有名词参考，整理时请确保拼写准确并结合语境纠正明显同音误识：{hotwords_hint}）\n\n"
                f"{user_prompt}"
            )
        if title_hint:
            user_prompt = f"（来源线索：{title_hint}）\n\n{user_prompt}"
        return _chat(active_client, active_model, system_prompt, user_prompt)

    used_model = model
    try:
        body = _run_with_client(client, model)
    except SummarizeError as primary_exc:
        if provider != "cloud":
            raise
        fb = _make_cloud_fallback_client(config)
        if fb is None:
            raise
        fb_client, fb_model = fb
        logger.warning(
            "主云端模型 %s 请求失败（%s），自动切换备选兜底模型 %s",
            model,
            primary_exc,
            fb_model,
        )
        body = _run_with_client(fb_client, fb_model)
        used_model = fb_model

    return SummaryResult(
        markdown=body,
        provider=provider,
        model=used_model,
        private_triggered=hit is not None,
    )


def build_markdown_file(
    result: SummaryResult,
    *,
    transcript: str,
    source_name: str,
    duration_sec: float | None,
    paths: PathsConfig,
    trace_source: bool = True,
    scene: SceneType | None = None,
    bookmarks: list[str] | tuple[str, ...] = (),
) -> Path:
    """生成带 YAML frontmatter 的 Markdown 并写入 vault."""
    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M:%S")
    safe_title = _safe_filename(source_name)

    frontmatter_lines = [
        "---",
        f"created: {now.isoformat(timespec='seconds')}",
        f"date: {date_str}",
        f"title: {safe_title}",
        f"provider: {result.provider}",
        f"model: {result.model}",
        f"private: {'true' if result.private_triggered else 'false'}",
    ]
    if scene is not None:
        frontmatter_lines.append(f"scene: {scene.value}")
        frontmatter_lines.append(f"scene_label: {SCENE_LABELS_ZH[scene]}")
    if duration_sec is not None:
        frontmatter_lines.append(f"duration_sec: {duration_sec:.1f}")
    if trace_source:
        frontmatter_lines.append(f"audio_source: {source_name}")
    frontmatter_lines.append("tags:")
    frontmatter_lines.append("  - audio-brain")
    frontmatter_lines.append(f"  - {date_str}")
    if scene is not None:
        frontmatter_lines.append(f"  - scene/{scene.value}")
    frontmatter_lines.append("---")

    scene_meta = f"　场景：{SCENE_LABELS_ZH[scene]}" if scene is not None else ""
    content_parts = [
        "\n".join(frontmatter_lines),
        "",
        f"# {safe_title}",
        "",
        f"> 生成时间：{date_str} {time_str}　来源：{source_name}{scene_meta}",
        "",
    ]
    if bookmarks:
        content_parts.append("> [!TIP] 口头标记（Voice Bookmarks）")
        for bm in bookmarks:
            content_parts.append(f"> - {bm}")
        content_parts.append("")

    content_parts.append(result.markdown)
    if trace_source:
        content_parts.extend(
            [
                "",
                "---",
                "",
                "<details>",
                "<summary>原始转写（点击展开）</summary>",
                "",
                "```text",
                transcript.strip(),
                "```",
                "",
                "</details>",
            ]
        )

    out_dir = (paths.vault / "episodes" / scene.value) if scene is not None else paths.vault
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{date_str}-{now.strftime('%H%M%S')}-{safe_title}.md"
    out_path.write_text("\n".join(content_parts) + "\n", encoding="utf-8")
    logger.info("已写入纪要：%s", out_path)
    return out_path


_UNSAFE_CHARS: Final[re.Pattern[str]] = re.compile(r'[\\/:*?"<>|\s]+')
_TODO_LINE_RE: Final[re.Pattern[str]] = re.compile(r"^[-*]\s*\[[ xX]?\]\s*(.+)$")
_SPEAKER_TEXT_RE: Final[re.Pattern[str]] = re.compile(
    r"^\[(?:\d{2}:)?\d{2}:\d{2}\]\s*\[([^\]]+)\]\s*(.*)$"
)
_ORAL_COMMITMENT_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:答应|别忘了|提醒我|待办|记得|下周|明天|后天|回头|一会儿|等下).*"
    r"|我(?:会|要|来|去|明天|下周|回头)?(?:把|给|发|交|买|约|改|查|确认|整理|联系)"
    r"|\b(?:remind me to|don't forget to|do not forget to|i'll|i will)\s+(?:send|email|share|check|finish|call|book|update|fix|buy|review|prepare)\b"
    r"|\b(?:need to|have to|gotta)\s+\w+.*?\b(?:tomorrow|next week|next (?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)|by (?:monday|tuesday|wednesday|thursday|friday|saturday|sunday))\b",
    re.IGNORECASE,
)
_FALSE_ORAL_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:我?记得(?:不行|我?当时|以前|之前|那时候|好像|那个)|.*来着$)"
    r"|^(?:i\s+remember\s+(?:when|that|back|buying|seeing|hearing|it)\b)",
    re.IGNORECASE,
)
_EN_WD_MAP: Final[dict[str, int]] = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}
_WD_CHAR_MAP: Final[dict[str, int]] = {
    "一": 0,
    "二": 1,
    "三": 2,
    "四": 3,
    "五": 4,
    "六": 5,
    "日": 6,
    "天": 6,
}


def _resolve_due_date(hint: str, ref: date) -> str | None:
    """将待办中的相对时间线索（明天/后天/下周三/YYYY-MM-DD）解析为 ISO 日期."""
    if not hint:
        return None
    m_iso = re.search(r"(?<!\d)(20\d{2})-(\d{1,2})-(\d{1,2})(?!\d)", hint)
    if m_iso:
        try:
            y, m, d = (int(g) for g in m_iso.groups())
            return date(y, m, d).isoformat()
        except ValueError:
            pass
    if "明天" in hint or re.search(r"\btomorrow\b", hint, re.IGNORECASE):
        return (ref + timedelta(days=1)).isoformat()
    if "后天" in hint:
        return (ref + timedelta(days=2)).isoformat()
    if "今天" in hint or re.search(r"\btoday\b", hint, re.IGNORECASE):
        return ref.isoformat()
    m_wd = re.search(r"(下周|下星期|本周|这周|周|星期)([一二三四五六日天])", hint)
    if m_wd:
        prefix, wd_char = m_wd.groups()
        target_wd = _WD_CHAR_MAP[wd_char]
        cur_mon = ref - timedelta(days=ref.weekday())
        if prefix.startswith("下"):
            return (cur_mon + timedelta(days=7 + target_wd)).isoformat()
        target = cur_mon + timedelta(days=target_wd)
        if not prefix.startswith(("本", "这")) and target < ref:
            target += timedelta(days=7)
        return target.isoformat()
    m_en_wd = re.search(
        r"\b(next|this|by)?\s*(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
        hint,
        re.IGNORECASE,
    )
    if m_en_wd:
        en_prefix = (m_en_wd.group(1) or "").lower()
        target_wd = _EN_WD_MAP[m_en_wd.group(2).lower()]
        cur_mon = ref - timedelta(days=ref.weekday())
        if en_prefix == "next":
            return (cur_mon + timedelta(days=7 + target_wd)).isoformat()
        target = cur_mon + timedelta(days=target_wd)
        if en_prefix != "this" and target < ref:
            target += timedelta(days=7)
        return target.isoformat()
    return None


def filter_ignored_transcript_lines(
    transcript: str,
    ignored_speakers: list[str] | tuple[str, ...] | set[str] | None,
) -> str:
    """剔除说话人属于环境音/广播屏蔽列表的转写行，供摘要与待办提取净室使用."""
    if not transcript:
        return ""
    ignore_set = {s.strip() for s in (ignored_speakers or ()) if s and s.strip()}
    if not ignore_set:
        return transcript
    kept: list[str] = []
    for raw_line in transcript.splitlines():
        m = _SPEAKER_TEXT_RE.match(raw_line.strip())
        if m and m.group(1).strip() in ignore_set:
            continue
        kept.append(raw_line)
    return "\n".join(kept)


def _infer_counterparty(
    owner: str,
    speakers: tuple[str, ...],
    ignored_set: set[str] | None = None,
) -> str:
    excl = {"我", "我本人", "UNKNOWN", "他人", owner}
    if ignored_set:
        excl |= ignored_set
    others = [
        s.strip()
        for s in speakers
        if s.strip() and s.strip() not in excl
    ]
    return others[0] if len(others) == 1 else ("、".join(others[:2]) if others else "")


def extract_commitments(
    markdown: str,
    transcript: str = "",
    *,
    speakers: tuple[str, ...] | list[str] = (),
    reference_date: date | None = None,
    ignored_speakers: list[str] | tuple[str, ...] | set[str] = (),
) -> list[CommitmentDraft]:
    """从结构化 Markdown 与原始转写中提取口头承诺与待办."""
    ref = reference_date or date.today()
    ignore_set = {s.strip() for s in (ignored_speakers or ()) if s and s.strip()}
    spk_tuple = tuple(s for s in speakers if s not in ignore_set)
    drafts: list[CommitmentDraft] = []
    seen_contents: set[str] = set()

    # 1. 从 Markdown checkbox 行提取（格式：事项 — 责任人 — 时间节点）
    for raw_line in (markdown or "").splitlines():
        line = raw_line.strip()
        m = _TODO_LINE_RE.match(line)
        if not m:
            continue
        body = m.group(1).strip()
        if not body or body in {"无", "暂无", "未提及", "N/A"}:
            continue
        parts = [p.strip() for p in re.split(r"\s*[—–]\s*|\s+--\s+", body) if p.strip()]
        content = parts[0] if parts else body
        if not content or content in {"无", "暂无"} or content in seen_contents:
            continue
        owner = parts[1] if len(parts) >= 2 and parts[1] not in {"未提及", "未知"} else "我"
        due_hint = parts[2] if len(parts) >= 3 and parts[2] not in {"未提及", "无"} else ""
        if not due_hint:
            # 从正文里试着抓时间词
            m_time = re.search(r"(明天|后天|今天|(?:下|本|这)?(?:周|星期)[一二三四五六日天]|20\d{2}-\d{1,2}-\d{1,2})", content)
            if m_time:
                due_hint = m_time.group(1)
        due_date = _resolve_due_date(due_hint or content, ref)
        counterparty = _infer_counterparty(owner, spk_tuple, ignore_set)
        seen_contents.add(content)
        drafts.append(
            CommitmentDraft(
                owner=owner,
                counterparty=counterparty,
                content=content,
                due_hint=due_hint,
                due_date=due_date,
            )
        )

    # 2. 若未从纪要抽到待办（如 --no-summary 离线模式），从转写原文捕捉口头承诺句
    if not drafts and transcript.strip():
        for raw_line in transcript.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            m_spk = _SPEAKER_TEXT_RE.match(line)
            if m_spk:
                spk = m_spk.group(1).strip()
                text = m_spk.group(2).strip()
                if spk in ignore_set:
                    continue
            else:
                spk = "我"
                text = line
            if not _ORAL_COMMITMENT_RE.search(text):
                continue
            content = re.sub(
                r"^(?:记一下|记录一下|待办|提醒我|别忘了|remind me to|don't forget to|do not forget to)[：:\s]*",
                "",
                text,
                flags=re.IGNORECASE,
            ).strip(" 。，.")
            if len(content) < 5 or _FALSE_ORAL_RE.search(content) or content in seen_contents:
                continue
            from core.memory import normalize_owner_alias

            norm_spk = normalize_owner_alias(spk)
            if norm_spk in {"我", ""}:
                owner = "我"
            elif norm_spk in {"UNKNOWN", "他人", "Misc_Other"}:
                owner = "未识别"
            else:
                owner = norm_spk
            due_date = _resolve_due_date(text, ref)
            m_time = re.search(
                r"(明天|后天|今天|(?:下|本|这)?(?:周|星期)[一二三四五六日天]|20\d{2}-\d{1,2}-\d{1,2}"
                r"|\btomorrow\b|\btoday\b|\b(?:next|this|by)\s+(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b)",
                text,
                re.IGNORECASE,
            )
            due_hint = m_time.group(1) if m_time else ""
            counterparty = _infer_counterparty(owner, spk_tuple, ignore_set)
            seen_contents.add(content)
            drafts.append(
                CommitmentDraft(
                    owner=owner,
                    counterparty=counterparty,
                    content=content,
                    due_hint=due_hint,
                    due_date=due_date,
                )
            )
    return drafts


def _safe_filename(name: str, *, max_len: int = 60) -> str:
    """转成跨平台安全文件名（Windows 不允许 : * ? " < > |）."""
    cleaned = _UNSAFE_CHARS.sub("-", name.strip()).strip("-")
    return (cleaned or "untitled")[:max_len]
