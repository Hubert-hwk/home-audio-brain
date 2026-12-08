"""场景识别、口头标记提取与分场景 Prompt.

核心理念：
日常录音里既有散步时的自言自语、也有和朋友吃饭闲聊、工作讨论与零碎杂音。
所有数据都值得保留并可检索，但必须「按场景分流」，避免给闲聊硬套会议纪要模板。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

# 默认口头触发词：散步或聊天时随口说一句即可高亮沉淀
DEFAULT_BOOKMARK_TRIGGERS: Final[tuple[str, ...]] = (
    "记一下",
    "记录一下",
    "记个笔记",
    "灵光一闪",
    "有个灵感",
    "灵感",
    "待办",
    "别忘了",
    "提醒我",
    "重点是",
    "总结一下",
    "bookmark",
    "todo",
)

# 场景关键词（用于零成本本地启发式分流）
_MEETING_KEYWORDS: Final[tuple[str, ...]] = (
    "方案",
    "需求",
    "排期",
    "上线",
    "评审",
    "接口",
    "架构",
    "预算",
    "合同",
    "报价",
    "客户",
    "项目",
    "进度",
    "里程碑",
    "同步一下",
    "对齐",
    "分工",
    "交付",
    "deadline",
    "sprint",
    "roadmap",
    "kpi",
    "okr",
)

_SOCIAL_KEYWORDS: Final[tuple[str, ...]] = (
    "吃饭",
    "火锅",
    "烧烤",
    "咖啡",
    "奶茶",
    "电影",
    "旅游",
    "出去玩",
    "逛街",
    "聚会",
    "周末",
    "放假",
    "好吃",
    "好玩",
    "餐厅",
    "喝酒",
    "散步",
    "健身",
    "跑步",
    "打球",
    "朋友",
    "家人",
)

_SPEAKER_LINE_RE: Final[re.Pattern[str]] = re.compile(
    r"^\[(?:\d{2}:)?\d{2}:\d{2}\]\s*\[([^\]]+)\]\s*(.*)$"
)


class SceneType(StrEnum):
    """录音场景类型."""

    MONOLOGUE = "monologue"  # 独白 / 散步随想 / 灵感
    SOCIAL = "social"  # 生活交流 / 吃饭聚会 / 出去玩
    MEETING = "meeting"  # 工作会议 / 学习讨论 / 协作
    AMBIENT = "ambient"  # 零碎片段 / 环境留档


SCENE_LABELS_ZH: Final[dict[SceneType, str]] = {
    SceneType.MONOLOGUE: "独白闪念",
    SceneType.SOCIAL: "生活交流",
    SceneType.MEETING: "深度讨论",
    SceneType.AMBIENT: "零碎留档",
}


@dataclass(frozen=True, slots=True)
class SceneClassification:
    """场景分流结果."""

    scene: SceneType
    reason: str
    speakers: tuple[str, ...]
    bookmarks: tuple[str, ...]


# ---------- 分场景系统提示词 ----------

_PROMPT_MEETING: Final[str] = """你是一个个人会议与深度讨论纪要助手。用户会给你一段带时间戳和说话人标签的语音转写。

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

_PROMPT_MONOLOGUE: Final[str] = """你是一个个人思维与灵感整理助手。用户正在散步、运动或独处时用语音自言自语记录想法（作为日常语音日记和思考沉淀）。

请保留用户的真实思考脉络与语气，不要强行套用商务会议口吻，按以下 Markdown 结构输出：

## 核心想法与灵感
（提炼这段自言自语里最有价值的观点、创意或思考，2-6 条）

## 情绪与状态
（一句话描述用户当下的心情、关注点或身体/精神状态）

## 延伸问题与行动念头
（用户提到想进一步探索的问题或准备去做的事；格式：- [ ] 事项；若无写"- 无"）

## 一句话日记
（不超过 50 字，像个人日记一样自然概括这段思考）
"""

_PROMPT_SOCIAL: Final[str] = """你是一个个人生活日志助手。用户刚和朋友、家人或熟人一起吃饭、逛街、运动或闲聊，希望把这段日常交流沉淀为温暖、真实的个人记忆（解决不写日记的痛点）。

请不要套用生硬的商务会议格式，按以下 Markdown 结构输出：

## 场景与氛围
（在做什么、大概气氛如何、整体感受，1-2 句）

## 聊到的有趣话题与故事
（这次聊天中值得记住的观点、趣事、推荐的地点/书影/美食等，2-6 条）

## 人物与相处细节
（对方近况、偏好、重要生活事件或后续约定；若未提及具体姓名可写"同行朋友"）

## 后续约定与小待办
（例如下次一起去哪、答应发某资料等；格式：- [ ] 事项；若无写"- 无"）

## 一句话日记
（不超过 50 字的轻松生活记录）
"""

_PROMPT_AMBIENT: Final[str] = """你是一个个人音频归档助手。这是一段较短或零碎的日常环境/对话片段，只需轻量留档供未来检索，**不要过度发挥，不要强行编造待办或核心共识**。

请按以下极简 Markdown 结构输出：

## 片段记录
（1-3 条客观概括说了什么，尽量保留人名、地点、物品等可检索信息）

## 一句话摘要
（不超过 35 字）
"""

_PROMPTS_BY_SCENE: Final[dict[SceneType, str]] = {
    SceneType.MEETING: _PROMPT_MEETING,
    SceneType.MONOLOGUE: _PROMPT_MONOLOGUE,
    SceneType.SOCIAL: _PROMPT_SOCIAL,
    SceneType.AMBIENT: _PROMPT_AMBIENT,
}


def get_system_prompt(scene: SceneType) -> str:
    """获取对应场景的 LLM 提炼提示词."""
    return _PROMPTS_BY_SCENE[scene]


def parse_speakers(transcript: str) -> list[str]:
    """从转写文本中按出现顺序提取去重说话人列表（不含 UNKNOWN）."""
    seen: list[str] = []
    for line in transcript.splitlines():
        match = _SPEAKER_LINE_RE.match(line.strip())
        if not match:
            continue
        speaker = match.group(1).strip()
        if speaker and speaker != "UNKNOWN" and speaker not in seen:
            seen.append(speaker)
    return seen


def extract_voice_bookmarks(
    transcript: str,
    triggers: list[str] | tuple[str, ...] = DEFAULT_BOOKMARK_TRIGGERS,
) -> list[str]:
    """提取包含口头触发词的高亮句子."""
    if not transcript.strip() or not triggers:
        return []
    folded_triggers = [t.casefold() for t in triggers if t.strip()]
    hits: list[str] = []
    for raw_line in transcript.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        lowered = line.casefold()
        if any(trigger in lowered for trigger in folded_triggers):
            hits.append(line)
    return hits


def _plain_char_count(transcript: str) -> int:
    """统计去掉时间戳和说话人前缀后的纯正文字符数."""
    total = 0
    for raw_line in transcript.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        match = _SPEAKER_LINE_RE.match(line)
        body = match.group(2) if match else line
        total += len(body.strip())
    return total


def classify_scene(
    transcript: str,
    *,
    duration_sec: float | None = None,
    override: str | SceneType | None = None,
    bookmark_triggers: list[str] | tuple[str, ...] = DEFAULT_BOOKMARK_TRIGGERS,
) -> SceneClassification:
    """基于说话人结构、长度和词汇，零成本判定录音场景."""
    speakers = tuple(parse_speakers(transcript))
    bookmarks = tuple(extract_voice_bookmarks(transcript, bookmark_triggers))

    if override is not None and str(override).lower() != "auto":
        scene = SceneType(str(override).lower())
        return SceneClassification(
            scene=scene,
            reason="手动指定场景",
            speakers=speakers,
            bookmarks=bookmarks,
        )

    char_count = _plain_char_count(transcript)
    lowered = transcript.casefold()

    # 1. 极短或几乎无有效正文（且无口头标记）→ 零碎留档
    if char_count < 25 and not bookmarks:
        return SceneClassification(
            scene=SceneType.AMBIENT,
            reason=f"正文仅 {char_count} 字，归入零碎留档",
            speakers=speakers,
            bookmarks=bookmarks,
        )

    # 统计说话人行数分布
    owner_lines = 0
    other_lines = 0
    for raw_line in transcript.splitlines():
        match = _SPEAKER_LINE_RE.match(raw_line.strip())
        if not match:
            continue
        spk = match.group(1).strip()
        if spk == "我":
            owner_lines += 1
        elif spk != "UNKNOWN":
            other_lines += 1

    meeting_hits = sum(1 for kw in _MEETING_KEYWORDS if kw in lowered)
    social_hits = sum(1 for kw in _SOCIAL_KEYWORDS if kw in lowered)

    # 2. 只有自己在说话（无他人参与）→ 独白闪念
    if owner_lines > 0 and other_lines == 0:
        return SceneClassification(
            scene=SceneType.MONOLOGUE,
            reason="单人自述（仅检测到 [我]）",
            speakers=speakers,
            bookmarks=bookmarks,
        )

    # 3. 多人对话：区分工作会议 vs 生活交流
    if other_lines > 0:
        if meeting_hits >= 2 and meeting_hits >= social_hits:
            return SceneClassification(
                scene=SceneType.MEETING,
                reason=f"多人对话且命中 {meeting_hits} 个讨论/工作词",
                speakers=speakers,
                bookmarks=bookmarks,
            )
        if social_hits >= 1 or meeting_hits == 0:
            return SceneClassification(
                scene=SceneType.SOCIAL,
                reason="多人日常交流场景",
                speakers=speakers,
                bookmarks=bookmarks,
            )
        return SceneClassification(
            scene=SceneType.MEETING,
            reason="多人对话且含工作关键词",
            speakers=speakers,
            bookmarks=bookmarks,
        )

    # 4. 未注册声纹（全 UNKNOWN）时根据关键词与时长推断
    if meeting_hits >= 2 and meeting_hits > social_hits:
        return SceneClassification(
            scene=SceneType.MEETING,
            reason=f"命中 {meeting_hits} 个工作/讨论关键词",
            speakers=speakers,
            bookmarks=bookmarks,
        )
    if social_hits >= 2:
        return SceneClassification(
            scene=SceneType.SOCIAL,
            reason=f"命中 {social_hits} 个生活交流关键词",
            speakers=speakers,
            bookmarks=bookmarks,
        )
    if duration_sec is not None and duration_sec < 20.0 and char_count < 40 and not bookmarks:
        return SceneClassification(
            scene=SceneType.AMBIENT,
            reason="短片段零碎语音",
            speakers=speakers,
            bookmarks=bookmarks,
        )
    return SceneClassification(
        scene=SceneType.MONOLOGUE,
        reason="默认归类为个人独白/语音随想",
        speakers=speakers,
        bookmarks=bookmarks,
    )
