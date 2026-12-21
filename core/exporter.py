"""隐私脱敏导出器（`audio-brain export --redact` / Web `GET /api/export`）.

设计原则：
1. 零重型依赖，纯确定性单遍非重叠区间脱敏：
   - 优先级顺序：`SECRET` > `EMAIL` > `ID` > `CARD(Luhn)` > `PHONE` > `IPV4` > `TERM` > `PERSON`；
   - 同一次导出会话内，同一归一化敏感实体映射为同一编号占位符（如 `[PHONE_1]`），保持上下文指代一致；
   - 已命中的高优先级区间锁定，杜绝身份证/密钥被手机号正则二次截断，也杜绝占位符被二次替换。
2. 说话人全字段代号化（`alias_speakers=True`）：
   - 本人（`我` 等）仅在说话人槽位映射为 `[ME]`，保护正文中的“我们/我觉得”不被误伤；
   - 其余真实人物说话人按出现顺序编号为 `[PERSON_A]`、`[PERSON_B]`…，并穿透替换摘要、转写、书签、承诺与文件名中的真名。
3. 严格隐私护栏：
   - 默认 `include_private=False`，同时过滤 `private=True` 记忆与连带关联承诺；
   - 彻底剥离宿主机绝对路径（不导出 `markdown_path`）；
   - 绝不在导出文件或返回结构中暴露“占位符 -> 原文”逆向映射表，仅报告脱敏类别计数。
4. 支持三种标准开放格式：`markdown`、`jsonl`、`txt`。
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date as date_cls
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Final

from core.memory import DEFAULT_OWNER_ALIASES, CommitmentItem, MemoryStore
from core.scenes import SCENE_LABELS_ZH, SceneType

VALID_EXPORT_FORMATS: Final[frozenset[str]] = frozenset({"markdown", "jsonl", "txt"})
EXPORT_MIME_TYPES: Final[dict[str, str]] = {
    "markdown": "text/markdown; charset=utf-8",
    "jsonl": "application/x-ndjson; charset=utf-8",
    "txt": "text/plain; charset=utf-8",
}
EXPORT_EXTENSIONS: Final[dict[str, str]] = {
    "markdown": ".md",
    "jsonl": ".jsonl",
    "txt": ".txt",
}

_LINE_RE: Final[re.Pattern[str]] = re.compile(
    r"^(\[(?:\d{2}:)?\d{2}:\d{2}\]\s*)\[([^\]]+)\](\s*.*)$"
)

# 匿名/系统保留说话人标签（无需再分配 [PERSON_*]）
_ANONYMOUS_SPEAKER_PREFIXES: Final[tuple[str, ...]] = ("Speaker_", "UNKNOWN")
_ANONYMOUS_SPEAKER_EXACT: Final[frozenset[str]] = frozenset(
    {"UNKNOWN", "Unknown", "Misc_Other", "Remote", "对方"}
)

# ---------- 敏感信息正则（按优先级从高到低匹配） ----------

_SECRET_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![A-Za-z0-9_-])(?:"
    r"sk-(?:proj-|ant-)?[A-Za-z0-9_-]{16,}"
    r"|gh[pousr]_[A-Za-z0-9]{20,}"
    r"|AKIA[0-9A-Z]{16}"
    r"|AIza[0-9A-Za-z_-]{30,}"
    r"|Bearer\s+[A-Za-z0-9._~+/=-]{20,}"
    r")(?![A-Za-z0-9_-])"
)

_EMAIL_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![A-Za-z0-9._%+-])"
)

# 18 位中国居民身份证号（含出生年月范围初筛，后续再校合法日历日期与地区码）
_CN_ID_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<!\d)([1-8]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx])(?![0-9A-Za-z])"
)

# 13-19 位银行卡 / 信用卡号（允许空格或短横线分隔，强制过 Luhn 与非时间戳校验）
_CARD_CANDIDATE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)"
)

# 手机号（中国大陆 +86 / 1[3-9]xxxxxxxxx）、中国座机（0xx-xxxxxxxx）、显式 +国际号
_PHONE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<!\d)(?:"
    r"(?:\+?86[-\s]?)?1[3-9]\d(?:[-\s]?\d{4}){2}"
    r"|0\d{2,3}-\d{7,8}"
    r"|\+[1-9]\d{0,2}[-\s]\d{2,4}[-\s]\d{3,4}(?:[-\s]\d{3,4})?"
    r")(?!\d)"
)

# 完整 4 段 IPv4 地址（排除 0.3.0 等 3 段版本号）
_IPV4_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<!\d)(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?!\d)"
)

_VALID_CN_PROVINCES: Final[frozenset[str]] = frozenset(
    {
        "11", "12", "13", "14", "15",
        "21", "22", "23",
        "31", "32", "33", "34", "35", "36", "37",
        "41", "42", "43", "44", "45", "46",
        "50", "51", "52", "53", "54",
        "61", "62", "63", "64", "65",
        "71", "81", "82",
    }
)


def _is_valid_cn_id(raw: str) -> bool:
    if len(raw) != 18 or raw[:2] not in _VALID_CN_PROVINCES:
        return False
    try:
        date_cls(int(raw[6:10]), int(raw[10:12]), int(raw[12:14]))
    except ValueError:
        return False
    return True


def _is_timestamp_like_digits(digits: str) -> bool:
    """排除 14 位 YYYYMMDDHHMMSS 等常见录音时间戳数字串."""
    if len(digits) == 14 and digits[:2] in ("19", "20"):
        try:
            date_cls(int(digits[0:4]), int(digits[4:6]), int(digits[6:8]))
            hh, mm, ss = int(digits[8:10]), int(digits[10:12]), int(digits[12:14])
            if 0 <= hh <= 23 and 0 <= mm <= 59 and 0 <= ss <= 59:
                return True
        except ValueError:
            return False
    return False


def _luhn_valid(digits: str) -> bool:
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    if len(set(digits)) == 1:
        return False
    if _is_timestamp_like_digits(digits):
        return False
    total = 0
    parity = len(digits) % 2
    for idx, ch in enumerate(digits):
        d = int(ch)
        if idx % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _index_to_alpha(index: int) -> str:
    """0 -> A, 1 -> B, ..., 25 -> Z, 26 -> AA."""
    chars: list[str] = []
    n = index
    while True:
        chars.append(chr(ord("A") + (n % 26)))
        n = n // 26 - 1
        if n < 0:
            break
    return "".join(reversed(chars))


def _is_owner_label(name: str) -> bool:
    return (name or "").strip().casefold() in DEFAULT_OWNER_ALIASES


def _is_anonymous_system_speaker(name: str) -> bool:
    clean = (name or "").strip()
    if not clean:
        return True
    if clean in _ANONYMOUS_SPEAKER_EXACT:
        return True
    if any(clean.startswith(pfx) for pfx in _ANONYMOUS_SPEAKER_PREFIXES):
        return True
    if "公交" in clean:
        return True
    return False


def _compile_literal_pattern(terms: Sequence[str]) -> re.Pattern[str] | None:
    cleaned = sorted(
        {t.strip() for t in terms if t and t.strip()},
        key=len,
        reverse=True,
    )
    if not cleaned:
        return None
    parts: list[str] = []
    for term in cleaned:
        escaped = re.escape(term)
        if term.isascii() and term[0].isalnum() and term[-1].isalnum():
            parts.append(rf"(?<![A-Za-z0-9_]){escaped}(?![A-Za-z0-9_])")
        else:
            parts.append(escaped)
    return re.compile("|".join(parts), re.IGNORECASE)


class PrivacyRedactor:
    """单次导出会话内保持指代一致的确定性脱敏引擎（不对外暴露原文映射）."""

    def __init__(
        self,
        *,
        redact_pii: bool = True,
        alias_speakers: bool = False,
        known_speakers: Sequence[str] = (),
        extra_terms: Sequence[str] = (),
    ) -> None:
        self._redact_pii = bool(redact_pii)
        self._alias_speakers = bool(alias_speakers)

        self._entity_maps: dict[str, dict[str, str]] = {}
        self._counts: Counter[str] = Counter()
        self._speaker_map: dict[str, str] = {}
        self._speaker_next_idx: int = 0

        # 收集需要穿透全文替换的非本人说话人姓名（长度 >= 2 防单字误伤）
        prose_names: list[str] = []
        if self._alias_speakers:
            for spk in known_speakers:
                clean = (spk or "").strip()
                if (
                    len(clean) >= 2
                    and not _is_owner_label(clean)
                    and not _is_anonymous_system_speaker(clean)
                ):
                    prose_names.append(clean)

        self._speaker_prose_re = _compile_literal_pattern(prose_names)
        self._extra_terms_re = _compile_literal_pattern(
            [t.strip() for t in extra_terms if t and len(t.strip()) >= 2]
        )

    @property
    def counts(self) -> dict[str, int]:
        return {k: v for k, v in sorted(self._counts.items()) if v > 0}

    @property
    def total_redactions(self) -> int:
        return sum(self._counts.values())

    def _allocate_token(self, category: str, normalized_key: str) -> str:
        bucket = self._entity_maps.setdefault(category, {})
        existing = bucket.get(normalized_key)
        if existing is not None:
            return existing
        token = f"[{category}_{len(bucket) + 1}]"
        bucket[normalized_key] = token
        return token

    def alias_speaker_label(self, label: str, *, count_hit: bool = True) -> str:
        """对说话人槽位（speakers 列表 / 承诺责任人 / [MM:SS] [说话人] 标签）做匿名代号化."""
        clean = (label or "").strip()
        if not clean:
            return clean
        if not self._alias_speakers:
            return self.redact_text(clean) if self._redact_pii else clean
        if _is_owner_label(clean):
            if count_hit:
                self._counts["PERSON"] += 1
            return "[ME]"
        if _is_anonymous_system_speaker(clean):
            return clean
        key = clean.casefold()
        alias = self._speaker_map.get(key)
        if alias is None:
            alias = f"[PERSON_{_index_to_alpha(self._speaker_next_idx)}]"
            self._speaker_next_idx += 1
            self._speaker_map[key] = alias
        if count_hit:
            self._counts["PERSON"] += 1
        return alias

    def redact_text(self, text: str) -> str:
        """单遍非重叠区间扫描，按优先级替换敏感信息、自定义词与已知人名."""
        if not text:
            return text
        if not (self._redact_pii or self._extra_terms_re or self._speaker_prose_re):
            return text

        # 候选元组：(priority, start, end, category, norm_key)
        candidates: list[tuple[int, int, int, str, str]] = []

        if self._redact_pii:
            for m in _SECRET_RE.finditer(text):
                raw = m.group(0)
                candidates.append((0, m.start(), m.end(), "SECRET", raw))

            for m in _EMAIL_RE.finditer(text):
                raw = m.group(0)
                candidates.append((1, m.start(), m.end(), "EMAIL", raw.casefold()))

            for m in _CN_ID_RE.finditer(text):
                raw = m.group(1)
                if _is_valid_cn_id(raw):
                    candidates.append((2, m.start(1), m.end(1), "ID", raw.upper()))

            for m in _CARD_CANDIDATE_RE.finditer(text):
                raw = m.group(0)
                digits = re.sub(r"[ -]", "", raw)
                if _luhn_valid(digits):
                    candidates.append((3, m.start(), m.end(), "CARD", digits))

            for m in _PHONE_RE.finditer(text):
                raw = m.group(0)
                norm = re.sub(r"[\s-]", "", raw)
                if norm.startswith("+86"):
                    norm = norm[3:]
                elif norm.startswith("86") and len(norm) == 13:
                    norm = norm[2:]
                candidates.append((4, m.start(), m.end(), "PHONE", norm))

            for m in _IPV4_RE.finditer(text):
                raw = m.group(0)
                candidates.append((5, m.start(), m.end(), "IP", raw))

        if self._extra_terms_re is not None:
            for m in self._extra_terms_re.finditer(text):
                raw = m.group(0)
                candidates.append((6, m.start(), m.end(), "TERM", raw.casefold()))

        if self._speaker_prose_re is not None:
            for m in self._speaker_prose_re.finditer(text):
                raw = m.group(0)
                candidates.append((7, m.start(), m.end(), "PERSON", raw.casefold()))

        if not candidates:
            return text

        # 按优先级升序、长度降序、起始位置升序挑选非重叠区间
        candidates.sort(key=lambda c: (c[0], -(c[2] - c[1]), c[1]))
        accepted: list[tuple[int, int, str, str]] = []
        for _prio, start, end, cat, norm_key in candidates:
            if any(not (end <= a_start or start >= a_end) for a_start, a_end, _, _ in accepted):
                continue
            accepted.append((start, end, cat, norm_key))

        # 恢复文档阅读顺序分配编号，保证 [PHONE_1] 永远出现在 [PHONE_2] 之前
        accepted.sort(key=lambda a: a[0])

        out: list[str] = []
        cursor = 0
        for start, end, cat, norm_key in accepted:
            if start > cursor:
                out.append(text[cursor:start])
            if cat == "PERSON":
                token = self.alias_speaker_label(text[start:end], count_hit=True)
            else:
                token = self._allocate_token(cat, norm_key)
                self._counts[cat] += 1
            out.append(token)
            cursor = end
        if cursor < len(text):
            out.append(text[cursor:])
        return "".join(out)

    def redact_transcript(self, transcript: str) -> str:
        """保护 `[MM:SS]` 时间戳，独立映射 `[说话人]` 槽位并对台词正文做脱敏."""
        if not transcript:
            return transcript
        lines: list[str] = []
        for raw_line in transcript.splitlines():
            m = _LINE_RE.match(raw_line)
            if m:
                ts_part, spk_part, body_part = m.group(1), m.group(2), m.group(3)
                new_spk = self.alias_speaker_label(spk_part, count_hit=True)
                new_body = self.redact_text(body_part)
                spk_tag = (
                    new_spk
                    if (new_spk.startswith("[") and new_spk.endswith("]"))
                    else f"[{new_spk}]"
                )
                lines.append(f"{ts_part}{spk_tag}{new_body}")
            else:
                lines.append(self.redact_text(raw_line))
        return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class ExportedEpisode:
    memory_id: int
    recorded_date: str
    recorded_time: str
    source_name: str
    scene: str
    scene_label: str
    duration_sec: float
    speakers: list[str]
    bookmarks: list[str]
    summary: str
    transcript: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_type": "episode",
            "memory_id": self.memory_id,
            "recorded_date": self.recorded_date,
            "recorded_time": self.recorded_time,
            "source_name": self.source_name,
            "scene": self.scene,
            "scene_label": self.scene_label,
            "duration_sec": round(self.duration_sec, 1),
            "speakers": list(self.speakers),
            "bookmarks": list(self.bookmarks),
            "summary": self.summary,
            "transcript": self.transcript,
        }


@dataclass(frozen=True, slots=True)
class ExportResult:
    format: str
    scope_label: str
    redacted: bool
    alias_speakers: bool
    summary_only: bool
    episodes_count: int
    commitments_count: int
    withheld_private_memories: int
    total_redactions: int
    redaction_counts: dict[str, int] = field(default_factory=dict)
    suggested_filename: str = "voice-export.md"
    rendered_text: str = ""

    def to_dict(self, *, include_text: bool = True) -> dict[str, Any]:
        data: dict[str, Any] = {
            "format": self.format,
            "scope_label": self.scope_label,
            "redacted": self.redacted,
            "alias_speakers": self.alias_speakers,
            "summary_only": self.summary_only,
            "episodes_count": self.episodes_count,
            "commitments_count": self.commitments_count,
            "withheld_private_memories": self.withheld_private_memories,
            "total_redactions": self.total_redactions,
            "redaction_counts": dict(self.redaction_counts),
            "suggested_filename": self.suggested_filename,
        }
        if include_text:
            data["rendered_text"] = self.rendered_text
        return data


def _sanitize_filename_slug(text: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-._")
    return (slug[:40] or "recent").lower()


def _render_markdown_export(
    *,
    scope_label: str,
    redacted: bool,
    alias_speakers: bool,
    withheld_private: int,
    redaction_counts: dict[str, int],
    commitments: list[dict[str, Any]],
    episodes: list[ExportedEpisode],
    summary_only: bool,
) -> str:
    lines: list[str] = [f"# Voice Memory Export ({scope_label})", ""]
    meta_bits = [
        f"Episodes: {len(episodes)}",
        f"Commitments: {len(commitments)}",
        f"PII Redaction: {'ON' if redacted else 'OFF'}",
        f"Speaker Aliasing: {'ON' if alias_speakers else 'OFF'}",
    ]
    if withheld_private > 0:
        meta_bits.append(f"Private withheld: {withheld_private}")
    lines.append(f"> {' · '.join(meta_bits)}")
    if redaction_counts:
        summary_pairs = ", ".join(f"{k}: {v}" for k, v in redaction_counts.items())
        lines.append(f"> Redaction summary: {summary_pairs}")

    if commitments:
        lines.extend(["", "## Commitments", ""])
        for c in commitments:
            box = "x" if c.get("status") == "done" else " "
            who = c["owner"]
            if c.get("counterparty"):
                who = f"{who} -> {c['counterparty']}"
            who_tag = who if (who.startswith("[") and who.endswith("]") and " -> " not in who) else f"[{who}]"
            due = (
                f" (due: {c['due_date'] or c['due_hint']})"
                if (c.get("due_date") or c.get("due_hint"))
                else ""
            )
            src = f" [{c['recorded_date']}]" if c.get("recorded_date") else ""
            lines.append(f"- [{box}] {who_tag} {c['content']}{due}{src}")

    if episodes:
        lines.extend(["", "## Episodes", ""])
        for ep in episodes:
            spk_str = ", ".join(ep.speakers) if ep.speakers else "Unknown"
            lines.append(
                f"### [{ep.recorded_date} {ep.recorded_time}] {ep.scene_label} ({spk_str})"
            )
            lines.append(f"- Source: `{ep.source_name}` · Duration: {int(round(ep.duration_sec))}s")
            if ep.summary:
                lines.append(f"- Summary: {ep.summary}")
            if ep.bookmarks:
                for bm in ep.bookmarks:
                    lines.append(f"- Bookmark: {bm}")
            if not summary_only and ep.transcript:
                lines.extend(["", "```text", ep.transcript, "```"])
            lines.append("")
    elif not commitments:
        lines.extend(["", "_No matching voice memories in this export scope._"])

    return "\n".join(lines).strip() + "\n"


def _render_jsonl_export(
    *,
    scope_label: str,
    redacted: bool,
    alias_speakers: bool,
    withheld_private: int,
    redaction_counts: dict[str, int],
    commitments: list[dict[str, Any]],
    episodes: list[ExportedEpisode],
    summary_only: bool,
) -> str:
    rows: list[dict[str, Any]] = [
        {
            "record_type": "meta",
            "schema_version": 1,
            "scope_label": scope_label,
            "redacted": redacted,
            "alias_speakers": alias_speakers,
            "summary_only": summary_only,
            "episodes_count": len(episodes),
            "commitments_count": len(commitments),
            "withheld_private_memories": withheld_private,
            "redaction_counts": dict(redaction_counts),
        }
    ]
    for c in commitments:
        rows.append({"record_type": "commitment", **c})
    for ep in episodes:
        d = ep.to_dict()
        if summary_only:
            d["transcript"] = ""
        rows.append(d)
    return "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"


def _render_txt_export(
    *,
    scope_label: str,
    withheld_private: int,
    commitments: list[dict[str, Any]],
    episodes: list[ExportedEpisode],
    summary_only: bool,
) -> str:
    lines: list[str] = [f"=== Voice Memory Export ({scope_label}) ==="]
    if withheld_private > 0:
        lines.append(f"[Privacy guard: {withheld_private} private episode(s) withheld]")
    if commitments:
        lines.extend(["", "--- Commitments ---"])
        for c in commitments:
            who = c["owner"]
            if c.get("counterparty"):
                who = f"{who} -> {c['counterparty']}"
            lines.append(f"[{c.get('status', 'open')}] [{who}] {c['content']}")
    for ep in episodes:
        spk_str = ", ".join(ep.speakers) if ep.speakers else "Unknown"
        lines.extend(
            [
                "",
                f"=== {ep.recorded_date} {ep.recorded_time} · {ep.scene_label} ({spk_str}) ===",
            ]
        )
        if ep.summary:
            lines.append(f"Summary: {ep.summary}")
        if not summary_only and ep.transcript:
            lines.append(ep.transcript)
    return "\n".join(lines).strip() + "\n"


def validate_export_output_path(output_path: Path, *, protected_paths: Sequence[Path] = ()) -> Path:
    """防止 CLI -o 误覆盖核心 SQLite 数据库、.env 或目录本身."""
    resolved = output_path.expanduser().resolve()
    if resolved.exists() and resolved.is_dir():
        raise ValueError(f"导出目标路径是目录而非文件：{output_path}")
    lower_name = resolved.name.lower()
    if lower_name in {".env", "memory.db", "tasks.db"}:
        raise ValueError(f"安全拦截：禁止覆盖敏感系统文件 {resolved.name}")
    for prot in protected_paths:
        try:
            if resolved == prot.expanduser().resolve():
                raise ValueError(f"安全拦截：禁止覆盖核心数据文件 {prot.name}")
        except OSError:
            continue
    return resolved


def parse_redact_terms(raw: str | Sequence[str] | None) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        parts = re.split(r"[,，;；\r\n]+", raw)
        return [p.strip() for p in parts if p.strip()]
    out: list[str] = []
    for item in raw:
        out.extend(parse_redact_terms(item))
    return out


def export_memories(
    store: MemoryStore,
    *,
    query: str = "",
    person: str | None = None,
    scene: str | None = None,
    date: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    days: int | None = None,
    output_format: str = "markdown",
    redact: bool = True,
    alias_speakers: bool = False,
    redact_terms: str | Sequence[str] | None = None,
    summary_only: bool = False,
    include_private: bool = False,
    limit: int = 200,
    reference_date: date_cls | None = None,
) -> ExportResult:
    """导出指定范围的语音记忆与承诺（默认隔离私密条目、剥离本机路径并可选 PII 脱敏）."""
    fmt = (output_format or "markdown").strip().lower()
    if fmt not in VALID_EXPORT_FORMATS:
        raise ValueError(f"不支持的导出格式：{output_format!r}（可选：{sorted(VALID_EXPORT_FORMATS)}）")

    safe_limit = max(1, min(1000, int(limit)))
    clean_q = (query or "").strip()
    clean_person = (person or "").strip() or None
    clean_scene = (scene or "").strip() or None
    clean_date = (date or "").strip() or None
    eff_from = (date_from or "").strip() or None
    eff_to = (date_to or "").strip() or None

    today = reference_date or date_cls.today()
    used_default_window = False
    if days is not None and int(days) > 0 and not clean_date and not eff_from:
        n_days = max(1, min(3650, int(days)))
        eff_from = (today - timedelta(days=n_days - 1)).isoformat()
        eff_to = eff_to or today.isoformat()
    elif not any((clean_q, clean_person, clean_scene, clean_date, eff_from, eff_to)):
        used_default_window = True
        eff_from = (today - timedelta(days=29)).isoformat()
        eff_to = today.isoformat()

    raw_items, parsed = store.search_with_parsed(
        clean_q,
        scene=clean_scene,
        date=clean_date,
        date_from=eff_from,
        date_to=eff_to,
        speaker=clean_person,
        limit=safe_limit,
    )
    if used_default_window and not raw_items:
        raw_items = store.list_recent(limit=min(50, safe_limit))

    # 1. 私密记忆与连带私密承诺隔离
    if include_private:
        visible_items = list(raw_items)
        withheld_private = 0
        private_ids: set[int] = set()
    else:
        withheld_private = sum(1 for it in raw_items if it.private)
        visible_items = [it for it in raw_items if not it.private]
        all_for_priv = store.list_recent(limit=5000)
        private_ids = {it.id for it in all_for_priv if it.private}

    # 按时间正序导出，便于外部阅读和归档
    visible_items.sort(key=lambda it: (it.recorded_date, it.created_at, it.id))
    visible_ids = {it.id for it in visible_items}

    raw_comms: list[CommitmentItem] = store.list_commitments(
        status="all",
        person=clean_person,
        exclude_private=not include_private,
        limit=200,
    )
    matched_comms: list[CommitmentItem] = []
    q_low = (parsed.clean_query or clean_q).casefold()
    for c in raw_comms:
        if c.status == "dismissed":
            continue
        if not include_private and c.memory_id is not None and c.memory_id in private_ids:
            continue
        if clean_person:
            matched_comms.append(c)
        elif clean_date:
            if c.recorded_date == clean_date or c.memory_id in visible_ids:
                matched_comms.append(c)
        elif clean_q:
            if c.memory_id in visible_ids or (q_low and q_low in c.content.casefold()):
                matched_comms.append(c)
        elif eff_from or eff_to:
            rec_d = c.recorded_date or ""
            in_range = True
            if eff_from and rec_d and rec_d < eff_from:
                in_range = False
            if eff_to and rec_d and rec_d > eff_to:
                in_range = False
            if (c.memory_id in visible_ids) or (rec_d and in_range):
                matched_comms.append(c)
        else:
            matched_comms.append(c)

    # 2. 收集全部已知人物名，用于 --alias-speakers 穿透脱敏
    known_speaker_names: list[str] = []
    if alias_speakers:
        seen_names: set[str] = set()
        for it in visible_items:
            for spk in it.speakers:
                if spk and spk not in seen_names:
                    seen_names.add(spk)
                    known_speaker_names.append(spk)
        for c in matched_comms:
            for nm in (c.owner, c.counterparty):
                if nm and nm not in seen_names:
                    seen_names.add(nm)
                    known_speaker_names.append(nm)
        if clean_person and clean_person not in seen_names:
            known_speaker_names.append(clean_person)

    redactor = PrivacyRedactor(
        redact_pii=bool(redact),
        alias_speakers=bool(alias_speakers),
        known_speakers=known_speaker_names,
        extra_terms=parse_redact_terms(redact_terms),
    )

    # 3. 逐条构造纯净导出对象（零本机路径泄漏）
    exported_comms: list[dict[str, Any]] = []
    for c in matched_comms:
        exported_comms.append(
            {
                "id": c.id,
                "owner": redactor.alias_speaker_label(c.owner, count_hit=True),
                "counterparty": (
                    redactor.alias_speaker_label(c.counterparty, count_hit=True)
                    if c.counterparty
                    else ""
                ),
                "content": redactor.redact_text(c.content),
                "due_hint": redactor.redact_text(c.due_hint),
                "due_date": c.due_date,
                "status": c.status,
                "recorded_date": c.recorded_date,
            }
        )

    exported_episodes: list[ExportedEpisode] = []
    for it in visible_items:
        rec_time = datetime.fromtimestamp(it.created_at).strftime("%H:%M")
        try:
            sc_label = SCENE_LABELS_ZH.get(SceneType(it.scene), it.scene)
        except ValueError:
            sc_label = it.scene
        safe_source_name = redactor.redact_text(Path(it.source_name).name)
        safe_speakers = [
            redactor.alias_speaker_label(s, count_hit=True)
            for s in it.speakers
            if s
        ]
        safe_bookmarks = [redactor.redact_text(b) for b in it.bookmarks if b]
        safe_summary = redactor.redact_text(it.summary)
        safe_transcript = "" if summary_only else redactor.redact_transcript(it.transcript)
        exported_episodes.append(
            ExportedEpisode(
                memory_id=it.id,
                recorded_date=it.recorded_date,
                recorded_time=rec_time,
                source_name=safe_source_name,
                scene=it.scene,
                scene_label=sc_label,
                duration_sec=it.duration_sec,
                speakers=safe_speakers,
                bookmarks=safe_bookmarks,
                summary=safe_summary,
                transcript=safe_transcript,
            )
        )

    # 构造脱敏后的范围标签与建议下载文件名（不暴露被匿名化的真名）
    scope_parts: list[str] = []
    if clean_date:
        scope_parts.append(clean_date)
    elif eff_from or eff_to:
        scope_parts.append(f"{eff_from or '...'} ~ {eff_to or '...'}")
    if clean_person:
        scope_parts.append(f"person={redactor.alias_speaker_label(clean_person, count_hit=False)}")
    if clean_scene:
        scope_parts.append(f"scene={clean_scene}")
    if clean_q:
        q_safe = redactor.redact_text(clean_q[:48])
        scope_parts.append(f"query={q_safe}")
    scope_label = " · ".join(scope_parts) or "Recent Voice Memories"

    counts_snapshot = redactor.counts
    if fmt == "jsonl":
        rendered = _render_jsonl_export(
            scope_label=scope_label,
            redacted=bool(redact),
            alias_speakers=bool(alias_speakers),
            withheld_private=withheld_private,
            redaction_counts=counts_snapshot,
            commitments=exported_comms,
            episodes=exported_episodes,
            summary_only=bool(summary_only),
        )
    elif fmt == "txt":
        rendered = _render_txt_export(
            scope_label=scope_label,
            withheld_private=withheld_private,
            commitments=exported_comms,
            episodes=exported_episodes,
            summary_only=bool(summary_only),
        )
    else:
        rendered = _render_markdown_export(
            scope_label=scope_label,
            redacted=bool(redact),
            alias_speakers=bool(alias_speakers),
            withheld_private=withheld_private,
            redaction_counts=counts_snapshot,
            commitments=exported_comms,
            episodes=exported_episodes,
            summary_only=bool(summary_only),
        )

    slug = _sanitize_filename_slug(clean_date or eff_to or today.isoformat())
    tag = "-redacted" if (redact or alias_speakers) else ""
    suggested_filename = f"voice-export-{slug}{tag}{EXPORT_EXTENSIONS[fmt]}"

    return ExportResult(
        format=fmt,
        scope_label=scope_label,
        redacted=bool(redact),
        alias_speakers=bool(alias_speakers),
        summary_only=bool(summary_only),
        episodes_count=len(exported_episodes),
        commitments_count=len(exported_comms),
        withheld_private_memories=withheld_private,
        total_redactions=redactor.total_redactions,
        redaction_counts=counts_snapshot,
        suggested_filename=suggested_filename,
        rendered_text=rendered,
    )
