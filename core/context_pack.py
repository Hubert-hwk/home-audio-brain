"""Agent 上下文打包器（`audio-brain pack` / MCP `build_context_pack` / Web `/api/pack`）.

设计原则：
1. 零重型依赖（无需 tiktoken）：使用保守跨语种 Token 上界估算 + 增量渲染实测裁剪，
   硬性保证最终输出 `estimated_tokens <= max_tokens`；
2. 隐私默认隔离（`include_private=False`）：同时剔除 `private=True` 记忆及其连带关联承诺，
   仅统计被屏蔽条数，绝不泄漏任何私密文本；
3. 三级信噪比装填：
   - Tier 1：关联未闭环口头承诺（Open Commitments）
   - Tier 2：命中记忆的结构化摘要、时间/场景/说话人溯源头与口头标记
   - Tier 3：预算富余时按关键词/标记/情绪结论优先级补充带时间戳原声原句
4. 多格式输出：`markdown`（通用网页大模型）、`xml`（Claude 友好，严格转义保证合法闭合）、`json`。
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from datetime import date as date_cls
from datetime import datetime, timedelta
from typing import Any, Final
from xml.sax.saxutils import escape as xml_escape

from core.memory import CommitmentItem, MemoryItem, MemoryStore
from core.scenes import SCENE_LABELS_ZH, SceneType

VALID_PACK_FORMATS: Final[frozenset[str]] = frozenset({"markdown", "xml", "json"})
MIN_PACK_TOKENS: Final[int] = 250
MAX_PACK_TOKENS: Final[int] = 32000

_CJK_RE: Final[re.Pattern[str]] = re.compile(
    r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]"
)
_ASCII_WORD_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9_]+")
_LINE_RE: Final[re.Pattern[str]] = re.compile(
    r"^\[((?:\d{2}:)?\d{2}:\d{2})\]\s*\[([^\]]+)\]\s*(.*)$"
)
_BGM_MARKERS: Final[tuple[str, ...]] = ("🎼", "🎵", "🎶", "<|BGM|>")
_SIGNAL_MARKERS: Final[tuple[str, ...]] = (
    "😊",
    "😔",
    "😡",
    "记一下",
    "别忘了",
    "决定",
    "确认",
    "结论",
    "agreed",
    "decide",
    "todo",
    "memo",
)


def estimate_tokens(text: str) -> int:
    """保守估算中/英/日混合文本的 Token 上界（零外部依赖）."""
    if not text:
        return 0
    cjk_chars = len(_CJK_RE.findall(text))
    non_cjk = _CJK_RE.sub(" ", text)
    words = len(_ASCII_WORD_RE.findall(non_cjk))
    non_ws_other = sum(1 for ch in non_cjk if not ch.isspace())
    non_cjk_tokens = max(
        int(math.ceil(words * 1.35)),
        int(math.ceil(non_ws_other / 3.2)),
    )
    return max(1, cjk_chars + non_cjk_tokens)


def _xml_attr(val: object) -> str:
    return xml_escape("" if val is None else str(val), {'"': "&quot;", "'": "&apos;"})


def _xml_text(val: object) -> str:
    return xml_escape("" if val is None else str(val))


def _collapse_summary(raw: str, max_chars: int = 420) -> str:
    lines: list[str] = []
    for raw_line in (raw or "").splitlines():
        clean = raw_line.strip()
        if not clean or clean.startswith("```"):
            continue
        if clean.startswith("#"):
            clean = clean.lstrip("#").strip()
            if not clean:
                continue
        lines.append(clean)
    joined = " / ".join(lines).strip()
    if len(joined) > max_chars:
        return joined[: max(24, max_chars - 1)].rstrip() + "…"
    return joined


def _select_key_quotes(
    item: MemoryItem,
    *,
    keywords: list[str],
    max_quotes: int = 3,
    ignored_speakers: set[str] | None = None,
) -> list[str]:
    if not item.transcript or max_quotes <= 0:
        return []

    ignore_set = ignored_speakers or set()
    kw_lower = [k.casefold() for k in keywords if len(k) >= 2]
    bm_snippets = [b.strip().casefold() for b in item.bookmarks if b.strip()]
    candidates: list[tuple[int, int, str]] = []

    for idx, raw_line in enumerate(item.transcript.splitlines()):
        line = raw_line.strip()
        if not line or any(m in line for m in _BGM_MARKERS):
            continue
        m = _LINE_RE.match(line)
        if not m:
            continue
        ts, spk, txt = m.group(1), m.group(2).strip(), m.group(3).strip()
        if not txt or spk in ignore_set:
            continue
        low = txt.casefold()
        score = 0
        for kw in kw_lower:
            if kw in low:
                score += 10
        for bm in bm_snippets:
            if bm in low or low in bm:
                score += 5
        if any(sig in low or sig in txt for sig in _SIGNAL_MARKERS):
            score += 2
        if 10 <= len(txt) <= 150:
            score += 1

        trimmed_txt = txt[:160] + ("…" if len(txt) > 160 else "")
        formatted = f"[{ts}] [{spk}] {trimmed_txt}"
        candidates.append((score, idx, formatted))

    if not candidates:
        return []

    # 按得分降序、行号升序挑选，再恢复时间顺序
    candidates.sort(key=lambda t: (-t[0], t[1]))
    chosen = sorted(candidates[:max_quotes], key=lambda t: t[1])
    return [c[2] for c in chosen]


@dataclass(frozen=True, slots=True)
class PackedEpisode:
    memory_id: int
    recorded_date: str
    recorded_time: str
    scene: str
    scene_label: str
    speakers: list[str]
    summary: str
    bookmarks: list[str] = field(default_factory=list)
    quotes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "memory_id": self.memory_id,
            "recorded_date": self.recorded_date,
            "recorded_time": self.recorded_time,
            "scene": self.scene,
            "scene_label": self.scene_label,
            "speakers": list(self.speakers),
            "summary": self.summary,
            "bookmarks": list(self.bookmarks),
            "quotes": list(self.quotes),
        }


@dataclass(frozen=True, slots=True)
class ContextPackResult:
    format: str
    scope_label: str
    max_tokens: int
    estimated_tokens: int
    truncated: bool
    omitted_episodes: int
    redacted_private_memories: int
    commitments: list[dict[str, Any]]
    episodes: list[PackedEpisode]
    rendered_text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": self.format,
            "scope_label": self.scope_label,
            "max_tokens": self.max_tokens,
            "estimated_tokens": self.estimated_tokens,
            "truncated": self.truncated,
            "omitted_episodes": self.omitted_episodes,
            "redacted_private_memories": self.redacted_private_memories,
            "commitments_count": len(self.commitments),
            "episodes_count": len(self.episodes),
            "commitments": list(self.commitments),
            "episodes": [e.to_dict() for e in self.episodes],
            "rendered_text": self.rendered_text,
        }


def _render_markdown(
    *,
    scope_label: str,
    commitments: list[dict[str, Any]],
    episodes: list[PackedEpisode],
    omitted_episodes: int,
    redacted_private: int,
) -> str:
    lines: list[str] = [f"# Voice Memory Context ({scope_label})"]
    if redacted_private > 0:
        lines.append(f"> Privacy guard: {redacted_private} private episode(s) withheld.")

    if commitments:
        lines.append("")
        lines.append("## Open Commitments")
        for c in commitments:
            who = c["owner"]
            if c.get("counterparty"):
                who = f"{who} -> {c['counterparty']}"
            due = f" (due: {c['due_date'] or c['due_hint']})" if (c.get("due_date") or c.get("due_hint")) else ""
            src = f" [{c['recorded_date']}]" if c.get("recorded_date") else ""
            lines.append(f"- [ ] [{who}] {c['content']}{due}{src}")

    if episodes:
        lines.append("")
        lines.append("## Memory Timeline")
        for ep in episodes:
            spk = ", ".join(ep.speakers) if ep.speakers else "Unknown"
            lines.append(
                f"### [{ep.recorded_date} {ep.recorded_time}] {ep.scene_label} ({spk})"
            )
            if ep.summary:
                lines.append(f"- Summary: {ep.summary}")
            for bm in ep.bookmarks:
                lines.append(f"- Bookmark: {bm}")
            for q in ep.quotes:
                lines.append(f"  > {q}")
    elif not commitments:
        lines.append("")
        lines.append("_No matching voice memories in this scope._")

    if omitted_episodes > 0:
        lines.append("")
        lines.append(f"_({omitted_episodes} additional episode(s) omitted to fit token budget.)_")

    return "\n".join(lines).strip()


def _render_xml(
    *,
    scope_label: str,
    commitments: list[dict[str, Any]],
    episodes: list[PackedEpisode],
    omitted_episodes: int,
    redacted_private: int,
) -> str:
    lines: list[str] = [
        f'<voice_memory_context scope="{_xml_attr(scope_label)}" '
        f'redacted_private="{redacted_private}" omitted_episodes="{omitted_episodes}">'
    ]
    if commitments:
        lines.append("  <open_commitments>")
        for c in commitments:
            due_val = c.get("due_date") or c.get("due_hint") or ""
            lines.append(
                f'    <commitment id="{c["id"]}" owner="{_xml_attr(c["owner"])}" '
                f'counterparty="{_xml_attr(c.get("counterparty", ""))}" '
                f'due="{_xml_attr(due_val)}" recorded_date="{_xml_attr(c.get("recorded_date", ""))}">'
                f"{_xml_text(c['content'])}</commitment>"
            )
        lines.append("  </open_commitments>")

    if episodes:
        lines.append("  <episodes>")
        for ep in episodes:
            spk_str = ", ".join(ep.speakers)
            lines.append(
                f'    <episode id="{ep.memory_id}" date="{_xml_attr(ep.recorded_date)}" '
                f'time="{_xml_attr(ep.recorded_time)}" scene="{_xml_attr(ep.scene)}" '
                f'speakers="{_xml_attr(spk_str)}">'
            )
            if ep.summary:
                lines.append(f"      <summary>{_xml_text(ep.summary)}</summary>")
            for bm in ep.bookmarks:
                lines.append(f"      <bookmark>{_xml_text(bm)}</bookmark>")
            if ep.quotes:
                lines.append("      <quotes>")
                for q in ep.quotes:
                    lines.append(f"        <quote>{_xml_text(q)}</quote>")
                lines.append("      </quotes>")
            lines.append("    </episode>")
        lines.append("  </episodes>")

    lines.append("</voice_memory_context>")
    return "\n".join(lines)


def build_context_pack(
    store: MemoryStore,
    *,
    query: str = "",
    person: str | None = None,
    scene: str | None = None,
    date: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    days: int | None = None,
    max_tokens: int = 2400,
    output_format: str = "markdown",
    include_private: bool = False,
    include_quotes: bool = True,
    reference_date: date_cls | None = None,
    ignored_speakers: list[str] | tuple[str, ...] | set[str] = (),
) -> ContextPackResult:
    """构建遵守 Token 预算且默认隔离私密条目与环境广播的 Agent 上下文包."""
    fmt = (output_format or "markdown").strip().lower()
    if fmt not in VALID_PACK_FORMATS:
        raise ValueError(f"不支持的上下文格式：{output_format!r}（可选：{sorted(VALID_PACK_FORMATS)}）")
    ignore_set = {s.strip() for s in (ignored_speakers or ()) if s and s.strip()}

    safe_budget = max(MIN_PACK_TOKENS, min(MAX_PACK_TOKENS, int(max_tokens)))
    clean_q = (query or "").strip()
    clean_person = (person or "").strip() or None
    clean_scene = (scene or "").strip() or None
    clean_date = (date or "").strip() or None
    eff_from = (date_from or "").strip() or None
    eff_to = (date_to or "").strip() or None

    today = reference_date or date_cls.today()
    used_default_window = False
    if days is not None and int(days) > 0 and not clean_date and not eff_from:
        n_days = max(1, min(365, int(days)))
        eff_from = (today - timedelta(days=n_days - 1)).isoformat()
        eff_to = eff_to or today.isoformat()
    elif not any((clean_q, clean_person, clean_scene, clean_date, eff_from, eff_to)):
        used_default_window = True
        eff_from = (today - timedelta(days=6)).isoformat()
        eff_to = today.isoformat()

    raw_items, parsed = store.search_with_parsed(
        clean_q,
        scene=clean_scene,
        date=clean_date,
        date_from=eff_from,
        date_to=eff_to,
        speaker=clean_person,
        limit=40,
    )
    if used_default_window and not raw_items:
        raw_items = store.list_recent(limit=15)

    # 收集全库私密记忆 ID 集合，防止私密承诺旁路泄漏
    redacted_private = 0
    if include_private:
        visible_items = list(raw_items)
        private_ids: set[int] = set()
    else:
        redacted_private = sum(1 for it in raw_items if it.private)
        visible_items = [it for it in raw_items if not it.private]
        all_recent_for_priv = store.list_recent(limit=5000)
        private_ids = {it.id for it in all_recent_for_priv if it.private}

    visible_ids = {it.id for it in visible_items}

    # 筛选关联的未闭环口头承诺
    raw_comms: list[CommitmentItem] = store.list_commitments(
        status="open",
        person=clean_person,
        exclude_private=not include_private,
        limit=30,
    )
    filtered_comms: list[dict[str, Any]] = []
    kw_tokens = [tok for tok in re.split(r"\s+", parsed.clean_query or clean_q) if tok]

    for c in raw_comms:
        if not include_private and c.memory_id is not None and c.memory_id in private_ids:
            continue
        if clean_person:
            filtered_comms.append(c.to_dict())
        elif clean_date:
            if c.recorded_date == clean_date or (c.memory_id in visible_ids):
                filtered_comms.append(c.to_dict())
        elif clean_q:
            q_low = (parsed.clean_query or clean_q).casefold()
            if (c.memory_id in visible_ids) or (q_low and q_low in c.content.casefold()):
                filtered_comms.append(c.to_dict())
        else:
            filtered_comms.append(c.to_dict())

    # 构造范围描述标签（限制单段长度，防止超长自然语言 query 挤占极小 Token 预算）
    scope_parts: list[str] = []
    if clean_date:
        scope_parts.append(clean_date)
    elif eff_from or eff_to:
        scope_parts.append(f"{eff_from or '...'} ~ {eff_to or '...'}")
    if clean_person:
        scope_parts.append(f"person={clean_person[:32]}")
    if clean_scene:
        scope_parts.append(f"scene={clean_scene}")
    if clean_q:
        q_short = clean_q[:48] + ("…" if len(clean_q) > 48 else "")
        scope_parts.append(f"query={q_short}")
    scope_label = (" · ".join(scope_parts) or "Recent Voice Memories")[:120]

    def _render_json_payload(
        *,
        scope_label: str,
        commitments: list[dict[str, Any]],
        episodes: list[PackedEpisode],
        omitted_episodes: int,
        redacted_private: int,
    ) -> str:
        return json.dumps(
            {
                "scope_label": scope_label,
                "max_tokens": safe_budget,
                "omitted_episodes": omitted_episodes,
                "redacted_private_memories": redacted_private,
                "commitments": commitments,
                "episodes": [e.to_dict() for e in episodes],
            },
            ensure_ascii=False,
            indent=2,
        )

    if fmt == "xml":
        render_fn = _render_xml
    elif fmt == "json":
        render_fn = _render_json_payload
    else:
        render_fn = _render_markdown

    # ---------- 增量实测预算装填 ----------
    # 1. 若同时存在记忆，为记忆至少预留 55% 预算，避免承诺独占极小窗口
    comm_cap = int(safe_budget * 0.45) if visible_items else safe_budget
    chosen_comms: list[dict[str, Any]] = []
    for c_dict in filtered_comms:
        trial = chosen_comms + [c_dict]
        rendered_trial = render_fn(
            scope_label=scope_label,
            commitments=trial,
            episodes=[],
            omitted_episodes=0,
            redacted_private=redacted_private,
        )
        tok = estimate_tokens(rendered_trial)
        if tok <= comm_cap and tok <= safe_budget:
            chosen_comms = trial
        else:
            break

    # 2. 装填记忆摘要与口头标记
    draft_episodes: list[tuple[MemoryItem, PackedEpisode]] = []
    for it in visible_items:
        rec_time = datetime.fromtimestamp(it.created_at).strftime("%H:%M")
        try:
            sc_label = SCENE_LABELS_ZH.get(SceneType(it.scene), it.scene)
        except ValueError:
            sc_label = it.scene
        fallback_text = it.summary
        if not fallback_text and it.transcript:
            kept_lines = []
            for rl in it.transcript.splitlines():
                m_l = _LINE_RE.match(rl.strip())
                if m_l and m_l.group(2).strip() in ignore_set:
                    continue
                kept_lines.append(rl)
            fallback_text = "\n".join(kept_lines)
        ep = PackedEpisode(
            memory_id=it.id,
            recorded_date=it.recorded_date,
            recorded_time=rec_time,
            scene=it.scene,
            scene_label=sc_label,
            speakers=[
                s for s in it.speakers if not s.startswith("Speaker_") and s not in ignore_set
            ],
            summary=_collapse_summary(fallback_text, max_chars=360),
            bookmarks=[b.strip()[:120] for b in it.bookmarks[:3] if b.strip()],
            quotes=[],
        )
        draft_episodes.append((it, ep))

    chosen_episodes: list[PackedEpisode] = []
    chosen_items: list[MemoryItem] = []
    truncated = len(chosen_comms) < len(filtered_comms)

    for idx, (it, ep) in enumerate(draft_episodes):
        remaining_after = len(draft_episodes) - (idx + 1)
        trial_eps = chosen_episodes + [ep]
        rendered_trial = render_fn(
            scope_label=scope_label,
            commitments=chosen_comms,
            episodes=trial_eps,
            omitted_episodes=remaining_after,
            redacted_private=redacted_private,
        )
        if estimate_tokens(rendered_trial) <= safe_budget:
            chosen_episodes = trial_eps
            chosen_items.append(it)
            continue

        # 尝试压缩单条摘要以塞入至少一条或最后一条关键记忆
        short_ep = PackedEpisode(
            memory_id=ep.memory_id,
            recorded_date=ep.recorded_date,
            recorded_time=ep.recorded_time,
            scene=ep.scene,
            scene_label=ep.scene_label,
            speakers=ep.speakers[:3],
            summary=_collapse_summary(ep.summary, max_chars=90),
            bookmarks=[],
            quotes=[],
        )
        trial_short = chosen_episodes + [short_ep]
        rendered_short = render_fn(
            scope_label=scope_label,
            commitments=chosen_comms,
            episodes=trial_short,
            omitted_episodes=remaining_after,
            redacted_private=redacted_private,
        )
        if estimate_tokens(rendered_short) <= safe_budget:
            chosen_episodes = trial_short
            chosen_items.append(it)
            truncated = True
        else:
            truncated = True
            break

    omitted_episodes = max(0, len(draft_episodes) - len(chosen_episodes))
    if omitted_episodes > 0:
        truncated = True

    # 3. 预算富余且未被截断时，按需补充高信噪比原声原句
    if include_quotes and chosen_episodes and omitted_episodes == 0:
        for i, (it, ep) in enumerate(zip(chosen_items, chosen_episodes, strict=True)):
            quotes = _select_key_quotes(
                it, keywords=kw_tokens, max_quotes=3, ignored_speakers=ignore_set
            )
            if not quotes:
                continue
            accepted_quotes: list[str] = []
            for q in quotes:
                cand_ep = PackedEpisode(
                    memory_id=ep.memory_id,
                    recorded_date=ep.recorded_date,
                    recorded_time=ep.recorded_time,
                    scene=ep.scene,
                    scene_label=ep.scene_label,
                    speakers=ep.speakers,
                    summary=ep.summary,
                    bookmarks=ep.bookmarks,
                    quotes=accepted_quotes + [q],
                )
                trial_eps = list(chosen_episodes)
                trial_eps[i] = cand_ep
                rendered_q = render_fn(
                    scope_label=scope_label,
                    commitments=chosen_comms,
                    episodes=trial_eps,
                    omitted_episodes=0,
                    redacted_private=redacted_private,
                )
                if estimate_tokens(rendered_q) <= safe_budget:
                    accepted_quotes.append(q)
                    chosen_episodes[i] = cand_ep
                else:
                    break

    final_rendered = render_fn(
        scope_label=scope_label,
        commitments=chosen_comms,
        episodes=chosen_episodes,
        omitted_episodes=omitted_episodes,
        redacted_private=redacted_private,
    )

    # 极端窄预算兜底（如 250 tokens 且头部较长时进一步收敛）
    while estimate_tokens(final_rendered) > safe_budget and chosen_comms:
        chosen_comms = chosen_comms[:-1]
        truncated = True
        final_rendered = render_fn(
            scope_label=scope_label,
            commitments=chosen_comms,
            episodes=chosen_episodes,
            omitted_episodes=omitted_episodes,
            redacted_private=redacted_private,
        )

    est_tokens = estimate_tokens(final_rendered)
    return ContextPackResult(
        format=fmt,
        scope_label=scope_label,
        max_tokens=safe_budget,
        estimated_tokens=est_tokens,
        truncated=truncated,
        omitted_episodes=omitted_episodes,
        redacted_private_memories=redacted_private,
        commitments=chosen_comms,
        episodes=chosen_episodes,
        rendered_text=final_rendered,
    )
