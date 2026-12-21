"""确定性自然语言查询解析器.

将自然语言搜索语句中的时间范围、说话人、场景等确定性条件拆解为结构化过滤参数，
与剩余关键词分离，避免把时间与人名判断全部交给 LLM 或模糊匹配。
"""

from __future__ import annotations

import calendar
import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Final

_CN_NUMERALS: Final[dict[str, int]] = {
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
    "十": 10,
}

_WEEKDAY_MAP: Final[dict[str, int]] = {
    "一": 0,
    "二": 1,
    "三": 2,
    "四": 3,
    "五": 4,
    "六": 5,
    "日": 6,
    "天": 6,
}

_SCENE_ALIASES: Final[dict[str, str]] = {
    "monologue": "monologue",
    "独白": "monologue",
    "独白闪念": "monologue",
    "自言自语": "monologue",
    "闪念": "monologue",
    "social": "social",
    "社交": "social",
    "生活交流": "social",
    "闲聊": "social",
    "meeting": "meeting",
    "会议": "meeting",
    "深度讨论": "meeting",
    "讨论": "meeting",
    "ambient": "ambient",
    "环境": "ambient",
    "零碎": "ambient",
    "零碎留档": "ambient",
}

_ISO_DATE_RE: Final[re.Pattern[str]] = re.compile(r"(?<!\d)(20\d{2})-(\d{1,2})-(\d{1,2})(?!\d)")
_CN_FULL_DATE_RE: Final[re.Pattern[str]] = re.compile(r"(?<!\d)(20\d{2})年(\d{1,2})月(\d{1,2})[日号]?")
_CN_MONTH_DAY_RE: Final[re.Pattern[str]] = re.compile(r"(?<!\d)(\d{1,2})月(\d{1,2})[日号]")
_RECENT_DAYS_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:最近|近)\s*(\d{1,3}|[一二两三四五六七八九十])\s*[天日]"
)
_DAYS_AGO_RE: Final[re.Pattern[str]] = re.compile(
    r"(\d{1,3}|[一二两三四五六七八九十])\s*天前"
)
_WEEKDAY_RE: Final[re.Pattern[str]] = re.compile(
    r"(上周|上星期|上个星期|本周|这周|这个星期|这星期|周|星期)([一二三四五六日天])"
)
_EXPLICIT_SCENE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:scene|场景)\s*[:：]\s*([A-Za-z\u4e00-\u9fa5]+)"
)
_EXPLICIT_SPEAKER_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:speaker|说话人)\s*[:：]\s*([^\s,，。；;]+)"
)
_CONVERSATION_SPEAKER_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:和|跟|与)\s*([\u4e00-\u9fa5A-Za-z0-9_]{1,10}?)\s*(?:一起)?(?:聊|谈|说|沟通|讨论|交流|吃|见面|开会)(?:过|完|着|的|了)*"
)

_GENERIC_NON_SPEAKERS: Final[frozenset[str]] = frozenset(
    {
        "我",
        "大家",
        "别人",
        "他人",
        "朋友",
        "朋友们",
        "同事",
        "同事们",
        "家人",
        "同学",
        "老板",
        "领导",
        "客户",
        "对象",
        "亲友",
    }
)


@dataclass(frozen=True, slots=True)
class ParsedQuery:
    """结构化查询解析结果."""

    raw_query: str
    clean_query: str
    date_from: str | None = None
    date_to: str | None = None
    speaker: str | None = None
    speaker_from_known: bool = False
    scene: str | None = None

    def to_filter_dict(self) -> dict[str, str]:
        """转为非空过滤字典，方便调试与 JSON 输出."""
        out: dict[str, str] = {}
        if self.date_from:
            out["date_from"] = self.date_from
        if self.date_to:
            out["date_to"] = self.date_to
        if self.speaker:
            out["speaker"] = self.speaker
        if self.scene:
            out["scene"] = self.scene
        return out


def _parse_count(token: str) -> int | None:
    if token.isdigit():
        val = int(token)
        return val if val > 0 else None
    if token in _CN_NUMERALS:
        return _CN_NUMERALS[token]
    if token.startswith("十") and len(token) == 2 and token[1] in _CN_NUMERALS:
        return 10 + _CN_NUMERALS[token[1]]
    return None


def _month_bounds(year: int, month: int) -> tuple[str, str]:
    last_day = calendar.monthrange(year, month)[1]
    return (
        date(year, month, 1).isoformat(),
        date(year, month, last_day).isoformat(),
    )


def _extract_date_range(text: str, today: date) -> tuple[str | None, str | None, str]:
    """提取日期范围并从查询文本中剥离时间表达."""
    # 1. 显式 YYYY-MM-DD / YYYY年M月D日
    for pattern in (_ISO_DATE_RE, _CN_FULL_DATE_RE):
        match = pattern.search(text)
        if match:
            y, m, d = (int(g) for g in match.groups())
            try:
                iso = date(y, m, d).isoformat()
                cleaned = (text[: match.start()] + " " + text[match.end() :]).strip()
                return iso, iso, cleaned
            except ValueError:
                pass

    # 2. 月日（如 12月11日，默认取当前年，若在未来超过 30 天则回退上一年）
    match = _CN_MONTH_DAY_RE.search(text)
    if match:
        m, d = (int(g) for g in match.groups())
        try:
            candidate = date(today.year, m, d)
            if (candidate - today).days > 30:
                candidate = date(today.year - 1, m, d)
            iso = candidate.isoformat()
            cleaned = (text[: match.start()] + " " + text[match.end() :]).strip()
            return iso, iso, cleaned
        except ValueError:
            pass

    # 3. 周几（上周五 / 本周三 / 周二）
    match = _WEEKDAY_RE.search(text)
    if match:
        prefix, wd_char = match.groups()
        target_wd = _WEEKDAY_MAP[wd_char]
        current_monday = today - timedelta(days=today.weekday())
        if prefix.startswith("上"):
            target = current_monday - timedelta(days=7) + timedelta(days=target_wd)
        elif prefix.startswith(("本", "这")):
            target = current_monday + timedelta(days=target_wd)
        else:
            # 未指定本周/上周时，优先匹配不晚于今天的最近一次该星期几
            target = current_monday + timedelta(days=target_wd)
            if target > today:
                target -= timedelta(days=7)
        iso = target.isoformat()
        cleaned = (text[: match.start()] + " " + text[match.end() :]).strip()
        return iso, iso, cleaned

    # 4. 最近 N 天 / N 天前
    match = _RECENT_DAYS_RE.search(text)
    if match:
        days = _parse_count(match.group(1))
        if days is not None:
            start = today - timedelta(days=max(0, days - 1))
            cleaned = (text[: match.start()] + " " + text[match.end() :]).strip()
            return start.isoformat(), today.isoformat(), cleaned

    match = _DAYS_AGO_RE.search(text)
    if match:
        days = _parse_count(match.group(1))
        if days is not None:
            target = today - timedelta(days=days)
            cleaned = (text[: match.start()] + " " + text[match.end() :]).strip()
            return target.isoformat(), target.isoformat(), cleaned

    # 5. 常见相对词（按长度降序，防“大前天”被“前天”截断）
    relative_singles: tuple[tuple[str, int], ...] = (
        ("大前天", 3),
        ("前天", 2),
        ("昨天", 1),
        ("昨日", 1),
        ("今天", 0),
        ("今日", 0),
        ("yesterday", 1),
        ("today", 0),
    )
    lowered = text.casefold()
    for token, delta in relative_singles:
        idx = lowered.find(token)
        if idx != -1:
            iso = (today - timedelta(days=delta)).isoformat()
            cleaned = (text[:idx] + " " + text[idx + len(token) :]).strip()
            return iso, iso, cleaned

    # 6. 周/月区间
    current_monday = today - timedelta(days=today.weekday())
    week_ranges: tuple[tuple[str, date, date], ...] = (
        ("上星期", current_monday - timedelta(days=7), current_monday - timedelta(days=1)),
        ("上周", current_monday - timedelta(days=7), current_monday - timedelta(days=1)),
        ("这星期", current_monday, current_monday + timedelta(days=6)),
        ("本周", current_monday, current_monday + timedelta(days=6)),
        ("这周", current_monday, current_monday + timedelta(days=6)),
    )
    for token, start_d, end_d in week_ranges:
        idx = text.find(token)
        if idx != -1:
            cleaned = (text[:idx] + " " + text[idx + len(token) :]).strip()
            return start_d.isoformat(), end_d.isoformat(), cleaned

    for token in ("上个月", "上月"):
        idx = text.find(token)
        if idx != -1:
            first_this = today.replace(day=1)
            last_prev = first_this - timedelta(days=1)
            d_from, d_to = _month_bounds(last_prev.year, last_prev.month)
            cleaned = (text[:idx] + " " + text[idx + len(token) :]).strip()
            return d_from, d_to, cleaned

    for token in ("这个月", "本月"):
        idx = text.find(token)
        if idx != -1:
            d_from, d_to = _month_bounds(today.year, today.month)
            cleaned = (text[:idx] + " " + text[idx + len(token) :]).strip()
            return d_from, d_to, cleaned

    return None, None, text


def _extract_scene(text: str) -> tuple[str | None, str]:
    match = _EXPLICIT_SCENE_RE.search(text)
    if match:
        raw_scene = match.group(1).strip().lower()
        mapped = _SCENE_ALIASES.get(raw_scene)
        if mapped:
            cleaned = (text[: match.start()] + " " + text[match.end() :]).strip()
            return mapped, cleaned

    for prefix in ("仅看", "只看", "限定"):
        for alias, scene_val in _SCENE_ALIASES.items():
            phrase = f"{prefix}{alias}"
            idx = text.casefold().find(phrase.casefold())
            if idx != -1:
                cleaned = (text[:idx] + " " + text[idx + len(phrase) :]).strip()
                return scene_val, cleaned

    return None, text


def _extract_speaker(
    text: str,
    known_speakers: Iterable[str],
) -> tuple[str | None, bool, str]:
    known_list = sorted(
        {s.strip() for s in known_speakers if s and s.strip() and s.strip() != "UNKNOWN"},
        key=len,
        reverse=True,
    )
    known_set = set(known_list)

    # 1. 显式 speaker:xxx / 说话人:xxx
    match = _EXPLICIT_SPEAKER_RE.search(text)
    if match:
        spk = match.group(1).strip()
        cleaned = (text[: match.start()] + " " + text[match.end() :]).strip()
        return spk, spk in known_set, cleaned

    # 2. 对话句式（优先精确命中已知熟人，再回退常见中文句式，排除泛称）
    match = _CONVERSATION_SPEAKER_RE.search(text)
    if match:
        candidate = match.group(1).strip()
        if candidate and candidate not in _GENERIC_NON_SPEAKERS:
            cleaned = (text[: match.start()] + " " + text[match.end() :]).strip()
            return candidate, candidate in known_set, cleaned

    # 3. 已知说话人直接出现在查询中（排除“我”避免误伤普通词句）
    for spk in known_list:
        if spk == "我" or len(spk) < 2:
            continue
        idx = text.find(spk)
        if idx != -1:
            # 连同前面的“和/跟/与”介词一起剥离，防止残留孤立的“和”字
            start_idx = idx
            if idx > 0 and text[idx - 1] in {"和", "跟", "与"} and (idx == 1 or text[idx - 2].isspace()):
                start_idx = idx - 1
            cleaned = (text[:start_idx] + " " + text[idx + len(spk) :]).strip()
            return spk, True, cleaned

    return None, False, text


def _cleanup_residual_query(text: str) -> str:
    """清理剥离过滤条件后残留的连接词与多余空格."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    cleaned = re.sub(r"^(?:的|了|里|中|关于|有关)(?:\s+|$)", "", cleaned)
    cleaned = re.sub(r"^(?:和|跟|与)(?:\s+|$)", "", cleaned)
    cleaned = re.sub(r"(?:^|\s+)(?:的|吗|呢|呀|和|跟|与)$", "", cleaned)
    return cleaned.strip(" ,，。；;：:！？!?")


def parse_query(
    query: str,
    *,
    today: date | None = None,
    known_speakers: Iterable[str] = (),
) -> ParsedQuery:
    """解析搜索语句中的时间、说话人和场景条件."""
    raw = query or ""
    ref_day = today or date.today()

    working = raw.strip()
    if not working:
        return ParsedQuery(raw_query=raw, clean_query="")

    date_from, date_to, working = _extract_date_range(working, ref_day)
    scene, working = _extract_scene(working)
    speaker, from_known, working = _extract_speaker(working, known_speakers)
    clean_query = _cleanup_residual_query(working)

    return ParsedQuery(
        raw_query=raw,
        clean_query=clean_query,
        date_from=date_from,
        date_to=date_to,
        speaker=speaker,
        speaker_from_known=from_known,
        scene=scene,
    )
