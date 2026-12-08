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
from datetime import datetime
from pathlib import Path
from typing import Final, Literal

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
class SummaryResult:
    """提炼结果."""

    markdown: str
    provider: Provider
    model: str
    private_triggered: bool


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
) -> SummaryResult:
    """把转写文本提炼为结构化 Markdown（支持按场景自动切换提示词）."""
    if not transcript.strip():
        raise SummarizeError("转写文本为空")

    provider, hit = route_provider(config, transcript)
    model = config.cloud_model if provider == "cloud" else config.ollama_model
    client = _make_client(config, provider)
    system_prompt = get_system_prompt(scene) if scene is not None else _SYSTEM_PROMPT

    # ---------- Map 阶段：长文本分段归纳 ----------
    chunks = _split_text(transcript, config.map_chunk_chars)
    if len(chunks) > 1:
        logger.info("长文本分 %d 段进行 Map 归纳", len(chunks))
        partials: list[str] = []
        for index, chunk in enumerate(chunks, start=1):
            logger.info("Map %d/%d", index, len(chunks))
            partial = _chat(
                client, model, _MAP_PROMPT, f"片段 {index}：\n\n{chunk}", temperature=0.2
            )
            partials.append(f"### 片段 {index}\n{partial}")
        material = "\n\n".join(partials)
        header = "以下是长对话各片段的归纳结果，请综合后输出最终纪要。"
    else:
        material = transcript
        header = "以下是语音转写原文，请按模板整理。"

    # ---------- Reduce 阶段：最终结构化 ----------
    user_prompt = f"{header}\n\n{material}"
    if title_hint:
        user_prompt = f"（来源线索：{title_hint}）\n\n{user_prompt}"
    body = _chat(client, model, system_prompt, user_prompt)

    return SummaryResult(
        markdown=body, provider=provider, model=model, private_triggered=hit is not None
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


def _safe_filename(name: str, *, max_len: int = 60) -> str:
    """转成跨平台安全文件名（Windows 不允许 : * ? " < > |）."""
    cleaned = _UNSAFE_CHARS.sub("-", name.strip()).strip("-")
    return (cleaned or "untitled")[:max_len]
