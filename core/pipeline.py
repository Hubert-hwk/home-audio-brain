"""端到端音频处理流水线与 Worker 调度器.

完整闭环：
  原始音频 -> preprocessor（高通 + loudnorm + 归档）
           -> asr_diarize（VAD + SenseVoice + CAM++ 多人声纹）
           -> scenes（场景分流：独白/生活交流/深度讨论/零碎留档 + 口头标记提取）
           -> summarizer（按场景路由 Prompt + 双模 LLM 隐私保护 + 分目录 Markdown）
           -> MemoryStore（自动写入 SQLite FTS5 个人记忆库，供检索 / 每日日记 / MCP）
           -> TaskStore.mark_done / mark_failed
"""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from core.asr_diarize import (
    DiarizeResult,
    load_effective_ignored_speakers,
    transcribe_and_diarize,
)
from core.audio_source import read_source_meta
from core.hotwords import HotwordGlossary
from core.memory import MemoryStore, open_memory_store
from core.model_manager import ModelManager
from core.preprocessor import PreprocessResult, preprocess
from core.scenes import SCENE_LABELS_ZH, SceneType, classify_scene
from core.settings import Config
from core.state import TaskRecord, TaskStore
from core.summarizer import (
    SummaryResult,
    _safe_filename,
    build_markdown_file,
    detect_private,
    extract_commitments,
    filter_ignored_transcript_lines,
    summarize,
)

logger = logging.getLogger(__name__)


_FILENAME_DATE_RE = re.compile(r"(?<!\d)(20\d{2})[-_]?(\d{2})[-_]?(\d{2})(?!\d)")


def extract_recorded_date(source: Path) -> str:
    """从录音文件名提取真实录制日期（YYYY-MM-DD），未命中时回退今天.

    支持 DJI / Mic Mini 2S 命名如 TX02_MIC006_20261211_120424_orig.wav 或 2026-12-11.wav。
    """
    match = _FILENAME_DATE_RE.search(source.name)
    if match:
        y, m, d = match.groups()
        try:
            return datetime(int(y), int(m), int(d)).strftime("%Y-%m-%d")
        except ValueError:
            pass
    return datetime.now().strftime("%Y-%m-%d")


@dataclass(frozen=True, slots=True)
class PipelineResult:
    """单个音频文件的全链路处理结果."""

    source_path: Path
    duration_sec: float
    archive_file: Path
    transcript: str
    utterance_count: int
    voiceprint_enabled: bool
    summary_path: Path
    provider: str
    model: str
    private_triggered: bool
    summary_skipped: bool = False
    scene: SceneType = SceneType.MONOLOGUE
    bookmarks: tuple[str, ...] = ()


def _build_transcript_only_markdown(
    *,
    transcript: str,
    source_name: str,
    duration_sec: float,
    paths: Config,
    reason: str,
    scene: SceneType,
    bookmarks: tuple[str, ...] = (),
    private_triggered: bool = False,
) -> Path:
    """在跳过 LLM 或无人声时，仍输出带场景标签与口头标记的纯转写 Markdown."""
    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M:%S")
    safe_title = _safe_filename(source_name)

    frontmatter_lines = [
        "---",
        f"created: {now.isoformat(timespec='seconds')}",
        f"date: {date_str}",
        f"title: {safe_title}",
        f"scene: {scene.value}",
        f"scene_label: {SCENE_LABELS_ZH[scene]}",
        "provider: none",
        "model: none",
        f"private: {'true' if private_triggered else 'false'}",
        f"duration_sec: {duration_sec:.1f}",
    ]
    if paths.trace_audio_source:
        frontmatter_lines.append(f"audio_source: {source_name}")
    frontmatter_lines.extend(
        [
            "tags:",
            "  - audio-brain",
            f"  - {date_str}",
            f"  - scene/{scene.value}",
            "  - transcript-only",
            "---",
        ]
    )

    body_text = transcript.strip() or "（未检测到有效语音内容）"
    parts = [
        "\n".join(frontmatter_lines),
        "",
        f"# {safe_title}",
        "",
        f"> 生成时间：{date_str} {time_str}　来源：{source_name}　场景：{SCENE_LABELS_ZH[scene]}　说明：{reason}",
        "",
    ]
    if bookmarks:
        parts.append("> [!TIP] 口头标记（Voice Bookmarks）")
        for bm in bookmarks:
            parts.append(f"> - {bm}")
        parts.append("")
    parts.extend(
        [
            "## 原始转写",
            "",
            "```text",
            body_text,
            "```",
            "",
        ]
    )
    out_dir = paths.paths.vault / "episodes" / scene.value
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{date_str}-{now.strftime('%H%M%S')}-{safe_title}.md"
    out_path.write_text("\n".join(parts), encoding="utf-8")
    logger.info("已写入纯转写 Markdown：%s", out_path)
    return out_path


def _save_cached_voiceprints(
    mem_store: MemoryStore,
    mem_id: int,
    diarized: Any,
    ignored_speakers: list[str] | tuple[str, ...] | set[str] | None,
) -> None:
    """将每句的 192 维 CAM++ 声纹向量缓存到数据库，供后续秒级重标注."""
    import numpy as np

    ignore_set = {s.strip() for s in (ignored_speakers or ()) if s.strip()}
    items: list[tuple[int, float, float, bytes]] = []
    line_idx = 0
    for u in getattr(diarized, "utterances", ()):
        if not u.text.strip() or u.speaker_name in ignore_set:
            continue
        if u.embedding is not None:
            vec = np.asarray(u.embedding, dtype=np.float32)
            items.append((line_idx, float(u.start_sec), float(u.end_sec), vec.tobytes()))
        line_idx += 1
    if items:
        mem_store.save_utterance_voiceprints(mem_id, items)


def process_audio_file(
    source: Path,
    *,
    config: Config,
    manager: ModelManager | None = None,
    memory_store: MemoryStore | None = None,
    skip_summary: bool = False,
    keep_wav: bool = False,
    language: str = "auto",
    scene_override: str | SceneType | None = None,
    preprocess_fn: Callable[..., PreprocessResult] = preprocess,
    diarize_fn: Callable[..., DiarizeResult] = transcribe_and_diarize,
    summarize_fn: Callable[..., SummaryResult] = summarize,
) -> PipelineResult:
    """执行单个音频文件的完整端到端处理，并自动索引到个人记忆库."""
    owned_manager = manager is None
    active_manager = manager or ModelManager(
        config.asr, model_dir=config.paths.models
    )
    mem_store = memory_store or open_memory_store(config)

    prep = preprocess_fn(
        source,
        audio=config.audio,
        storage=config.storage,
        paths=config.paths,
    )
    try:
        diarized = diarize_fn(
            prep.asr_wav,
            vad_config=config.vad,
            asr_config=config.asr,
            manager=active_manager,
            language=language,
        )
        raw_transcript = diarized.to_transcript(
            ignored_speakers=config.asr.ignored_speakers
        )
        glossary = HotwordGlossary.from_file(config.paths.effective_hotwords_path)
        transcript, hw_hits = glossary.apply(raw_transcript)
        if hw_hits:
            logger.info("热词确定性纠偏：%d 处", hw_hits)
        effective_ignored = load_effective_ignored_speakers(config.asr)
        clean_transcript = filter_ignored_transcript_lines(transcript, effective_ignored)
        classification = classify_scene(
            clean_transcript if clean_transcript.strip() else transcript,
            duration_sec=prep.duration_sec,
            override=scene_override,
        )
        human_speakers = tuple(
            s for s in classification.speakers if s not in effective_ignored
        )
        logger.info(
            "场景分流：%s（%s），口头标记 %d 条",
            SCENE_LABELS_ZH[classification.scene],
            classification.reason,
            len(classification.bookmarks),
        )
        date_str = extract_recorded_date(source)
        source_meta = read_source_meta(source)
        recorded_ts = source_meta.recorded_at

        if skip_summary or not clean_transcript.strip():
            reason = (
                "已通过 --no-summary 跳过 LLM 提炼"
                if skip_summary
                else (
                    "仅检测到已屏蔽的环境音/广播，跳过 LLM 提炼"
                    if transcript.strip()
                    else "未检测到人声，跳过 LLM 提炼"
                )
            )
            private_hit = (
                detect_private(clean_transcript, config.llm.private_keywords) is not None
            )
            summary_path = _build_transcript_only_markdown(
                transcript=transcript,
                source_name=source.name,
                duration_sec=prep.duration_sec,
                paths=config,
                reason=reason,
                scene=classification.scene,
                bookmarks=classification.bookmarks,
                private_triggered=private_hit,
            )
            mem_id = mem_store.upsert_memory(
                recorded_date=date_str,
                source_name=source.name,
                scene=classification.scene.value,
                duration_sec=prep.duration_sec,
                speakers=human_speakers,
                bookmarks=classification.bookmarks,
                summary="",
                transcript=transcript,
                markdown_path=summary_path,
                private=private_hit,
                created_at=recorded_ts,
                source_id=source_meta.source_id,
                source_kind=source_meta.source_kind,
            )
            _save_cached_voiceprints(mem_store, mem_id, diarized, config.asr.ignored_speakers)
            drafts = extract_commitments(
                "",
                clean_transcript,
                speakers=human_speakers,
                reference_date=datetime.strptime(date_str, "%Y-%m-%d").date(),
                ignored_speakers=effective_ignored,
            )
            mem_store.replace_commitments_for_memory(
                mem_id, [d.to_dict() for d in drafts]
            )
            return PipelineResult(
                source_path=source,
                duration_sec=prep.duration_sec,
                archive_file=prep.archive_file,
                transcript=transcript,
                utterance_count=len(diarized.utterances),
                voiceprint_enabled=diarized.voiceprint_enabled,
                summary_path=summary_path,
                provider="none",
                model="none",
                private_triggered=private_hit,
                summary_skipped=True,
                scene=classification.scene,
                bookmarks=classification.bookmarks,
            )

        hotwords_hint = glossary.prompt_hint()
        try:
            summary_res = summarize_fn(
                clean_transcript,
                config=config.llm,
                title_hint=source.stem,
                scene=classification.scene,
                hotwords_hint=hotwords_hint,
            )
        except TypeError:
            try:
                summary_res = summarize_fn(
                    clean_transcript,
                    config=config.llm,
                    title_hint=source.stem,
                    scene=classification.scene,
                )
            except TypeError:
                # 兼容不接收 scene 参数的自定义/测试 summarize_fn
                summary_res = summarize_fn(
                    clean_transcript, config=config.llm, title_hint=source.stem
                )

        summary_path = build_markdown_file(
            summary_res,
            transcript=transcript,
            source_name=source.name,
            duration_sec=prep.duration_sec,
            paths=config.paths,
            trace_source=config.trace_audio_source,
            scene=classification.scene,
            bookmarks=classification.bookmarks,
        )
        mem_id = mem_store.upsert_memory(
            recorded_date=date_str,
            source_name=source.name,
            scene=classification.scene.value,
            duration_sec=prep.duration_sec,
            speakers=human_speakers,
            bookmarks=classification.bookmarks,
            summary=summary_res.markdown,
            transcript=transcript,
            markdown_path=summary_path,
            private=summary_res.private_triggered,
            created_at=recorded_ts,
            source_id=source_meta.source_id,
            source_kind=source_meta.source_kind,
        )
        _save_cached_voiceprints(mem_store, mem_id, diarized, config.asr.ignored_speakers)
        drafts = (
            list(summary_res.commitments)
            if summary_res.commitments
            else extract_commitments(
                summary_res.markdown,
                clean_transcript,
                speakers=human_speakers,
                reference_date=datetime.strptime(date_str, "%Y-%m-%d").date(),
                ignored_speakers=effective_ignored,
            )
        )
        mem_store.replace_commitments_for_memory(
            mem_id, [d.to_dict() for d in drafts]
        )
        return PipelineResult(
            source_path=source,
            duration_sec=prep.duration_sec,
            archive_file=prep.archive_file,
            transcript=transcript,
            utterance_count=len(diarized.utterances),
            voiceprint_enabled=diarized.voiceprint_enabled,
            summary_path=summary_path,
            provider=summary_res.provider,
            model=summary_res.model,
            private_triggered=summary_res.private_triggered,
            summary_skipped=False,
            scene=classification.scene,
            bookmarks=classification.bookmarks,
        )
    finally:
        if owned_manager:
            active_manager.unload()
        if not keep_wav:
            prep.asr_wav.unlink(missing_ok=True)


class AudioWorker:
    """从 SQLite 状态机领取任务并执行端到端管线的 Worker."""

    def __init__(
        self,
        config: Config,
        store: TaskStore,
        *,
        manager: ModelManager | None = None,
        memory_store: MemoryStore | None = None,
        skip_summary: bool = False,
        keep_wav: bool = False,
        language: str = "auto",
        process_fn: Callable[..., PipelineResult] = process_audio_file,
    ) -> None:
        self._config = config
        self._store = store
        self._owned_manager = manager is None
        self._manager = manager or ModelManager(
            config.asr, model_dir=config.paths.models
        )
        self._memory_store = memory_store or open_memory_store(config)
        self._skip_summary = skip_summary
        self._keep_wav = keep_wav
        self._language = language
        self._process_fn = process_fn

    @property
    def manager(self) -> ModelManager:
        return self._manager

    def run_once(self) -> TaskRecord | None:
        """领取并处理队列中的下一个任务，无任务返回 None."""
        task = self._store.claim_next()
        if task is None:
            return None

        logger.info("开始处理任务 #%d：%s", task.id, task.source_path.name)
        try:
            result = self._process_fn(
                task.source_path,
                config=self._config,
                manager=self._manager,
                memory_store=self._memory_store,
                skip_summary=self._skip_summary,
                keep_wav=self._keep_wav,
                language=self._language,
            )
        except Exception as exc:  # noqa: BLE001 — 单任务失败隔离，不能拖垮整个 Worker
            logger.exception("任务 #%d 处理失败：%s", task.id, exc)
            self._store.mark_failed(task.id, f"{type(exc).__name__}: {exc}")
            return self._store.get(task.id)

        self._store.mark_done(
            task.id,
            duration_sec=result.duration_sec,
            transcript=result.transcript,
            summary_path=result.summary_path,
        )
        logger.info(
            "任务 #%d 完成（%.1fs，%d 段，%s）-> %s",
            task.id,
            result.duration_sec,
            result.utterance_count,
            SCENE_LABELS_ZH[result.scene],
            result.summary_path.name,
        )
        return self._store.get(task.id)

    def drain(self) -> list[TaskRecord]:
        """连续处理完当前所有 PENDING 任务后返回."""
        processed: list[TaskRecord] = []
        while True:
            record = self.run_once()
            if record is None:
                break
            processed.append(record)
        return processed

    def run_forever(
        self,
        *,
        poll_interval_sec: float = 2.0,
        recover_older_than_sec: float = 3600.0,
        stop_event: threading.Event | None = None,
    ) -> None:
        """常驻循环：启动先恢复卡死任务，有任务就处理，闲置时按阈值释放显存."""
        recovered = self._store.recover_stale(older_than_sec=recover_older_than_sec)
        if recovered:
            logger.warning("启动恢复了 %d 个卡住的 PROCESSING 任务", recovered)

        stopper = stop_event or threading.Event()
        try:
            while not stopper.is_set():
                record = self.run_once()
                if record is None:
                    self._manager.unload_if_idle()
                    stopper.wait(timeout=max(0.2, poll_interval_sec))
        finally:
            if self._owned_manager:
                self._manager.unload()

    def close(self) -> None:
        if self._owned_manager:
            self._manager.unload()
