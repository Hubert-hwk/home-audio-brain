"""零额外模型的语音情绪光谱解析（原生复用 SenseVoice 跨语种语调情绪线索）.

设计原则：
1. 100% 纯函数、零额外 ML 模型、天然支持中/英/日三语；
2. 显式排除含音乐事件符 `🎼` 的背景歌声与 `ignored_speakers`（如公交广播），防失真；
3. 区分「本人情绪（owner_mood）」与「整体对话氛围（overall_mood）」；
4. 提取情绪高光时刻（附 memory_id / start_sec / 原文），供 Web 看板点句回听原声。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Final

from core.memory import MemoryItem, normalize_owner_alias

_LINE_RE: Final[re.Pattern[str]] = re.compile(
    r"^\[((?:\d{2}:)?\d{2}:\d{2})\]\s*\[([^\]]+)\]\s*(.*)$"
)

_HAPPY_MARKERS: Final[tuple[str, ...]] = ("😊", "😀", "😄", "😁", "😆", "🥰", "<|HAPPY|>")
_SAD_MARKERS: Final[tuple[str, ...]] = ("😔", "😢", "😭", "😞", "🥺", "<|SAD|>")
_TENSE_MARKERS: Final[tuple[str, ...]] = ("😡", "😠", "🤬", "😰", "😨", "😱", "<|ANGRY|>", "<|FEARFUL|>")
_MUSIC_MARKERS: Final[tuple[str, ...]] = ("🎼", "🎵", "🎶", "<|BGM|>")

MOOD_LABELS_ZH: Final[dict[str, str]] = {
    "happy": "愉悦",
    "calm": "平静",
    "sad": "低落",
    "tense": "紧绷",
}

MOOD_EMOJI: Final[dict[str, str]] = {
    "happy": "☀️",
    "calm": "🌿",
    "sad": "🌧️",
    "tense": "⚡",
}


def _parse_ts_to_sec(ts: str) -> float:
    parts = [int(p) for p in ts.split(":")]
    if len(parts) == 3:
        return float(parts[0] * 3600 + parts[1] * 60 + parts[2])
    if len(parts) == 2:
        return float(parts[0] * 60 + parts[1])
    return 0.0


def classify_line_emotion(text: str) -> str | None:
    """识别单句转写的情绪类别；背景音乐/纯符号返回 None（跳过统计）."""
    if not text or not text.strip():
        return None
    if any(m in text for m in _MUSIC_MARKERS):
        return None
    if any(m in text for m in _TENSE_MARKERS):
        return "tense"
    if any(m in text for m in _SAD_MARKERS):
        return "sad"
    if any(m in text for m in _HAPPY_MARKERS):
        return "happy"
    return "calm"


@dataclass(frozen=True, slots=True)
class EmotionalHighlight:
    mood: str
    mood_label: str
    memory_id: int
    recorded_date: str
    timestamp: str
    start_sec: float
    speaker: str
    text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "mood": self.mood,
            "mood_label": self.mood_label,
            "memory_id": self.memory_id,
            "recorded_date": self.recorded_date,
            "timestamp": self.timestamp,
            "start_sec": round(self.start_sec, 1),
            "speaker": self.speaker,
            "text": self.text,
        }


@dataclass(slots=True)
class MoodDistribution:
    counts: dict[str, int] = field(
        default_factory=lambda: {"happy": 0, "calm": 0, "sad": 0, "tense": 0}
    )

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    @property
    def expressive_total(self) -> int:
        return self.counts["happy"] + self.counts["sad"] + self.counts["tense"]

    @property
    def dominant_mood(self) -> str:
        if self.total == 0:
            return "calm"
        # 若有显著非平静情绪（占表达句 >= 1 句且占总量 >= 8%），优先突出情绪倾向，否则显示平静
        if self.expressive_total > 0 and (self.expressive_total / self.total) >= 0.08:
            return max(("happy", "sad", "tense"), key=lambda k: self.counts[k])
        return "calm"

    def ratios(self) -> dict[str, float]:
        tot = self.total
        if tot <= 0:
            return {"happy": 0.0, "calm": 1.0, "sad": 0.0, "tense": 0.0}
        return {k: round(self.counts[k] / tot, 3) for k in ("happy", "calm", "sad", "tense")}

    def to_dict(self) -> dict[str, Any]:
        dom = self.dominant_mood
        return {
            "dominant": dom,
            "dominant_label": MOOD_LABELS_ZH[dom],
            "dominant_emoji": MOOD_EMOJI[dom],
            "total_utterances": self.total,
            "expressive_utterances": self.expressive_total,
            "counts": dict(self.counts),
            "ratios": self.ratios(),
        }


def analyze_mood_for_memories(
    items: list[MemoryItem],
    *,
    ignored_speakers: list[str] | tuple[str, ...] | set[str] = (),
    max_highlights: int = 6,
) -> dict[str, Any]:
    """统计一组记忆的整体氛围、本人情绪光谱及可点听的情绪高光时刻."""
    ignore_set = {s.strip() for s in ignored_speakers if s.strip()}
    overall = MoodDistribution()
    owner_dist = MoodDistribution()
    happy_cands: list[EmotionalHighlight] = []
    intense_cands: list[EmotionalHighlight] = []

    for item in items:
        for raw_line in (item.transcript or "").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            m = _LINE_RE.match(line)
            if not m:
                continue
            ts_str, raw_spk, text = m.group(1), m.group(2).strip(), m.group(3).strip()
            if raw_spk in ignore_set or "公交" in raw_spk:
                continue
            emo = classify_line_emotion(text)
            if emo is None:
                continue
            norm_spk = normalize_owner_alias(raw_spk)
            overall.counts[emo] += 1
            if norm_spk == "我":
                owner_dist.counts[emo] += 1

            # 收集有实质内容的情绪高光句（至少 6 个字符）
            clean_text = text.strip()
            if emo != "calm" and len(clean_text) >= 6:
                hl = EmotionalHighlight(
                    mood=emo,
                    mood_label=MOOD_LABELS_ZH[emo],
                    memory_id=item.id,
                    recorded_date=item.recorded_date,
                    timestamp=ts_str,
                    start_sec=_parse_ts_to_sec(ts_str),
                    speaker=norm_spk,
                    text=clean_text[:120],
                )
                if emo == "happy":
                    happy_cands.append(hl)
                else:
                    intense_cands.append(hl)

    # 优先选本人发言、字数适中的高光句，均衡展示愉悦与波动瞬间
    def _rank(h: EmotionalHighlight) -> tuple[int, int]:
        return (1 if h.speaker == "我" else 0, min(len(h.text), 48))

    happy_cands.sort(key=_rank, reverse=True)
    intense_cands.sort(key=_rank, reverse=True)

    half = max(1, max_highlights // 2)
    highlights = happy_cands[:half] + intense_cands[: max_highlights - len(happy_cands[:half])]
    if len(highlights) < max_highlights:
        extra = happy_cands[half : half + (max_highlights - len(highlights))]
        highlights.extend(extra)

    return {
        "overall": overall.to_dict(),
        "owner": owner_dist.to_dict(),
        "highlights": [h.to_dict() for h in highlights[:max_highlights]],
        "note": "基于语音语调线索统计（已过滤背景音乐与广播），仅供参考",
    }
