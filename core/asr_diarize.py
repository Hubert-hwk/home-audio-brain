"""VAD 切片、ASR 转写与三态声纹分离.

流水线：
1. 读取 16kHz 单声道 WAV
2. VAD 切分（Silero VAD 或 FunASR fsmn-vad）
3. 边界保护：前后 250ms padding + 重叠合并 + 超长段等分（复用 audio_utils）
4. 逐段 ASR 识别（SenseVoiceSmall）+ 标签清理
5. 声纹特征提取（CAM++）+ 余弦相似度三态判定（ADR-003）：
   - sim >= VOICEPRINT_THRESHOLD       -> [我]
   - UNKNOWN_FLOOR <= sim < THRESHOLD  -> [UNKNOWN]
   - sim < VOICEPRINT_UNKNOWN_FLOOR    -> [他人]
   未注册个人声纹时，全部标记为 [UNKNOWN]，不阻塞转写主流程。
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

import numpy as np

from core.audio_utils import (
    SpeechSegment,
    apply_padding,
    load_mono,
    merge_overlapping,
    slice_audio,
    split_long_segments,
)
from core.model_manager import ModelManager
from core.settings import AsrConfig, VadConfig

logger = logging.getLogger(__name__)

# SenseVoice 输出的语言/情感/事件控制标签，例如 <|zh|><|NEUTRAL|><|Speech|><|woitn|>
_SENSEVOICE_TAG_RE: Final[re.Pattern[str]] = re.compile(r"<\|[^|]+?\|>")

# 提取声纹的最短有效语音时长（秒），太短的拟声词声纹特征不可靠
_MIN_VOICEPRINT_SEC: Final[float] = 0.6

# 默认 ASR 采样率
_ASR_SAMPLE_RATE: Final[int] = 16_000


class DiarizeError(RuntimeError):
    """ASR 或声纹推理失败."""


class SpeakerLabel(StrEnum):
    """三态说话人标签（ADR-003）."""

    OWNER = "我"
    UNKNOWN = "UNKNOWN"
    OTHER = "他人"


@dataclass(frozen=True, slots=True)
class Utterance:
    """带时间戳与说话人标签的一句转写."""

    start_sec: float
    end_sec: float
    text: str
    speaker: SpeakerLabel | str
    similarity: float | None = None

    @property
    def speaker_name(self) -> str:
        return self.speaker.value if isinstance(self.speaker, SpeakerLabel) else str(self.speaker)

    def format_line(self) -> str:
        """格式化为 Markdown / LLM 友好的单行文本."""
        ts = format_timestamp(self.start_sec)
        return f"[{ts}] [{self.speaker_name}] {self.text}"


@dataclass(frozen=True, slots=True)
class DiarizeResult:
    """整段音频的转写与声纹结果."""

    utterances: list[Utterance]
    duration_sec: float
    voiceprint_enabled: bool

    def to_transcript(
        self,
        *,
        ignored_speakers: list[str] | tuple[str, ...] | set[str] | None = None,
    ) -> str:
        """拼接完整转写文本（可按 ignored_speakers 过滤公交报站等环境广播）."""
        ignore_set = {s.strip() for s in (ignored_speakers or ()) if s.strip()}
        return "\n".join(
            u.format_line()
            for u in self.utterances
            if u.text.strip() and u.speaker_name not in ignore_set
        )


# ---------- 纯函数工具（不依赖模型，纯 CPU 可测）----------


def format_timestamp(seconds: float) -> str:
    """把秒数格式化为 MM:SS（满 1 小时为 HH:MM:SS）."""
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def strip_sensevoice_tags(raw_text: str) -> str:
    """清理 SenseVoice 控制标签，保留可读文本."""
    if not raw_text:
        return ""
    try:
        from funasr.utils.postprocess_utils import (  # type: ignore[import-not-found]
            rich_transcription_postprocess,
        )

        cleaned = str(rich_transcription_postprocess(raw_text))
    except Exception:  # noqa: BLE001 — 未装 funasr 时走正则兜底
        cleaned = raw_text
    cleaned = _SENSEVOICE_TAG_RE.sub("", cleaned)
    return " ".join(cleaned.split()).strip()


def normalize_embedding(vector: np.ndarray) -> np.ndarray:
    """将声纹向量展平并 L2 归一化为 float32 一维数组."""
    arr = np.asarray(vector, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        raise ValueError("声纹向量为空")
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        raise ValueError("声纹向量全零，无法归一化")
    return arr / norm


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """计算两个向量的余弦相似度，范围 [-1.0, 1.0]."""
    va = np.asarray(a, dtype=np.float32).reshape(-1)
    vb = np.asarray(b, dtype=np.float32).reshape(-1)
    if va.shape != vb.shape or va.size == 0:
        raise ValueError(f"向量维度不匹配：{va.shape} vs {vb.shape}")
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom <= 1e-12:
        return 0.0
    score = float(np.dot(va, vb) / denom)
    return max(-1.0, min(1.0, score))


def classify_speaker(
    similarity: float | None,
    *,
    threshold: float,
    unknown_floor: float,
) -> SpeakerLabel:
    """三态声纹判定（ADR-003）."""
    if similarity is None:
        return SpeakerLabel.UNKNOWN
    if similarity >= threshold:
        return SpeakerLabel.OWNER
    if similarity >= unknown_floor:
        return SpeakerLabel.UNKNOWN
    return SpeakerLabel.OTHER


def load_owner_voiceprint(path: Path) -> np.ndarray | None:
    """加载已注册的个人声纹向量（不存在返回 None）."""
    if not path.is_file():
        return None
    raw = np.load(str(path))
    return normalize_embedding(raw)


def load_voiceprint_gallery(
    owner_path: Path,
    gallery_dir: Path | None = None,
) -> dict[str, np.ndarray]:
    """加载完整声纹库：{说话人名称: 归一化向量}.

    - owner_path（如 models/owner_voiceprint.npy）映射为 "我"
    - gallery_dir（默认 owner_path 同级 voiceprints/）下每个 <姓名>.npy 映射为 <姓名>
    """
    gallery: dict[str, np.ndarray] = {}
    owner_vec = load_owner_voiceprint(owner_path)
    if owner_vec is not None:
        gallery[SpeakerLabel.OWNER.value] = owner_vec

    target_dir = gallery_dir or (owner_path.parent / "voiceprints")
    if target_dir.is_dir():
        for npy_file in sorted(target_dir.glob("*.npy")):
            name = npy_file.stem.strip()
            if not name or name in gallery:
                continue
            try:
                gallery[name] = normalize_embedding(np.load(str(npy_file)))
            except Exception as exc:  # noqa: BLE001 — 损坏的单个声纹不影响整体
                logger.warning("跳过无效声纹文件 %s：%s", npy_file.name, exc)
    return gallery


def match_speaker(
    embedding: np.ndarray | None,
    gallery: dict[str, np.ndarray],
    *,
    threshold: float,
    unknown_floor: float,
) -> tuple[SpeakerLabel | str, float | None]:
    """在多人声纹库中执行三态匹配.

    返回 (SpeakerLabel 或注册联系人姓名, 最高余弦相似度)。
    """
    if embedding is None or not gallery:
        return SpeakerLabel.UNKNOWN, None

    best_name: str | None = None
    best_sim = -1.0
    for name, ref_vec in gallery.items():
        sim = cosine_similarity(embedding, ref_vec)
        if sim > best_sim:
            best_sim = sim
            best_name = name

    if best_name is not None and best_sim >= threshold:
        if best_name == SpeakerLabel.OWNER.value:
            return SpeakerLabel.OWNER, best_sim
        return best_name, best_sim
    if best_sim >= unknown_floor:
        return SpeakerLabel.UNKNOWN, best_sim
    return SpeakerLabel.OTHER, best_sim


def save_owner_voiceprint(path: Path, embedding: np.ndarray) -> Path:
    """归一化并保存个人声纹向量（.npy）."""
    normed = normalize_embedding(embedding)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(path), normed)
    logger.info("已保存个人声纹：%s（维度=%d）", path, normed.size)
    return path


def average_embeddings(embeddings: list[np.ndarray]) -> tuple[np.ndarray, float]:
    """合并多段语音的声纹向量，返回 (均值归一化向量, 内部平均一致性余弦分)."""
    if not embeddings:
        raise ValueError("没有可用于合成声纹的有效片段")
    normed = [normalize_embedding(emb) for emb in embeddings]
    mean_vec = normalize_embedding(np.mean(np.stack(normed, axis=0), axis=0))
    consistency = float(
        np.mean([cosine_similarity(vec, mean_vec) for vec in normed])
    )
    return mean_vec, consistency


# ---------- 模型调用适配层 ----------


def detect_speech_segments(
    audio: np.ndarray,
    *,
    sample_rate: int,
    vad_config: VadConfig,
    manager: ModelManager,
) -> list[SpeechSegment]:
    """运行 VAD 并做 padding / 合并 / 超长等分."""
    duration_sec = len(audio) / float(sample_rate) if len(audio) else 0.0
    if duration_sec <= 0.0:
        return []

    vad_model, backend = manager.get_vad()
    raw_segments: list[SpeechSegment] = []

    if backend == "silero":
        import torch  # noqa: PLC0415
        from silero_vad import (  # type: ignore[import-not-found]  # noqa: PLC0415
            get_speech_timestamps,
        )

        tensor = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))
        stamps = get_speech_timestamps(
            tensor,
            vad_model,
            sampling_rate=sample_rate,
            threshold=vad_config.threshold,
            min_speech_duration_ms=int(vad_config.min_speech_sec * 1000),
            min_silence_duration_ms=int(vad_config.min_silence_sec * 1000),
        )
        for item in stamps:
            raw_segments.append(
                SpeechSegment(
                    start_sec=float(item["start"]) / sample_rate,
                    end_sec=float(item["end"]) / sample_rate,
                )
            )
    elif backend == "funasr_fsmn":
        result = vad_model.generate(input=audio)
        pairs = _extract_fsmn_pairs(result)
        for start_ms, end_ms in pairs:
            seg = SpeechSegment(start_sec=start_ms / 1000.0, end_sec=end_ms / 1000.0)
            if seg.duration_sec >= vad_config.min_speech_sec:
                raw_segments.append(seg)
    elif backend == "callable":
        # 供单元测试直接注入自定义 VAD 函数
        raw_segments = list(vad_model(audio, sample_rate))
    else:
        raise DiarizeError(f"不支持的 VAD 后端：{backend}")

    if not raw_segments:
        return []

    # 合并间隔小于 min_silence_sec 的近邻语音段
    raw_segments = _merge_short_gaps(raw_segments, vad_config.min_silence_sec)
    # 边界保护（ADR-004）：前后加 padding 并合并新重叠
    padded = apply_padding(
        raw_segments,
        padding_ms=vad_config.padding_ms,
        total_duration_sec=duration_sec,
    )
    # 超长段等分，防显存/内存溢出
    return split_long_segments(padded, max_chunk_sec=float(vad_config.max_chunk_sec))


def _extract_fsmn_pairs(result: Any) -> list[tuple[float, float]]:
    """从 FunASR fsmn-vad 输出中提取 [(start_ms, end_ms), ...]."""
    if not result:
        return []
    first = result[0]
    raw_val = first.get("value", []) if isinstance(first, dict) else []
    pairs: list[tuple[float, float]] = []
    for item in raw_val:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            pairs.append((float(item[0]), float(item[1])))
    return pairs


def _merge_short_gaps(
    segments: list[SpeechSegment], min_silence_sec: float
) -> list[SpeechSegment]:
    """合并静音间隔小于 min_silence_sec 的相邻段."""
    ordered = merge_overlapping(segments)
    if not ordered or min_silence_sec <= 0:
        return ordered
    merged = [ordered[0]]
    for seg in ordered[1:]:
        prev = merged[-1]
        if seg.start_sec - prev.end_sec < min_silence_sec:
            merged[-1] = SpeechSegment(start_sec=prev.start_sec, end_sec=seg.end_sec)
        else:
            merged.append(seg)
    return merged


def recognize_chunk(
    chunk: np.ndarray,
    *,
    manager: ModelManager,
    language: str = "auto",
) -> str:
    """对单个 16kHz 音频片段做 ASR 识别，返回清理后的文本."""
    if chunk.size == 0:
        return ""
    asr_model, backend = manager.get_asr()
    if backend == "callable":
        return strip_sensevoice_tags(str(asr_model(chunk)))
    if backend != "funasr":
        raise DiarizeError(f"不支持的 ASR 后端：{backend}")

    result = asr_model.generate(
        input=chunk,
        cache={},
        language=language,
        use_itn=True,
        batch_size_s=60,
    )
    if not result:
        return ""
    first = result[0]
    raw_text = first.get("text", "") if isinstance(first, dict) else str(first)
    return strip_sensevoice_tags(raw_text)


def extract_embedding(
    chunk: np.ndarray,
    *,
    manager: ModelManager,
) -> np.ndarray | None:
    """提取单段音频的声纹向量（CAM++），过短或异常返回 None."""
    if chunk.size == 0:
        return None
    speaker_model, backend = manager.get_speaker()
    if backend == "callable":
        vec = speaker_model(chunk)
        return None if vec is None else normalize_embedding(np.asarray(vec))
    if backend != "funasr_campplus":
        raise DiarizeError(f"不支持的声纹后端：{backend}")

    result = speaker_model.generate(input=chunk)
    if not result:
        return None
    first = result[0]
    emb = first.get("spk_embedding") if isinstance(first, dict) else None
    if emb is None:
        return None
    if hasattr(emb, "detach"):
        emb = emb.detach().cpu().numpy()
    try:
        return normalize_embedding(np.asarray(emb))
    except ValueError:
        return None


# ---------- 主入口 ----------


def transcribe_and_diarize(
    wav_path: Path,
    *,
    vad_config: VadConfig,
    asr_config: AsrConfig,
    manager: ModelManager | None = None,
    language: str = "auto",
) -> DiarizeResult:
    """对预处理后的 16kHz WAV 执行完整 VAD → ASR → 声纹三态标注."""
    if not wav_path.is_file():
        raise DiarizeError(f"ASR 输入文件不存在：{wav_path}")

    audio, sr = load_mono(wav_path, sample_rate=_ASR_SAMPLE_RATE)
    duration_sec = len(audio) / float(sr) if len(audio) else 0.0
    if duration_sec <= 0.0:
        return DiarizeResult(utterances=[], duration_sec=0.0, voiceprint_enabled=False)

    owned_manager = manager is None
    active_manager = manager or ModelManager(asr_config)
    try:
        segments = detect_speech_segments(
            audio, sample_rate=sr, vad_config=vad_config, manager=active_manager
        )
        if not segments:
            logger.info("未检测到人声片段：%s", wav_path.name)
            return DiarizeResult(
                utterances=[],
                duration_sec=duration_sec,
                voiceprint_enabled=False,
            )

        gallery = load_voiceprint_gallery(asr_config.voiceprint_path)
        voiceprint_enabled = bool(gallery)
        if not voiceprint_enabled:
            logger.info(
                "未找到声纹文件 %s（及 voiceprints/），所有片段标记为 [UNKNOWN]",
                asr_config.voiceprint_path,
            )
        else:
            logger.info("已加载 %d 个声纹：%s", len(gallery), ", ".join(gallery))

        utterances: list[Utterance] = []
        for seg in segments:
            chunk = slice_audio(audio, seg, sample_rate=sr)
            if chunk.size == 0:
                continue

            text = recognize_chunk(chunk, manager=active_manager, language=language)
            if not text:
                continue

            speaker: SpeakerLabel | str = SpeakerLabel.UNKNOWN
            similarity: float | None = None
            if voiceprint_enabled:
                if seg.duration_sec >= _MIN_VOICEPRINT_SEC:
                    emb = extract_embedding(chunk, manager=active_manager)
                    speaker, similarity = match_speaker(
                        emb,
                        gallery,
                        threshold=asr_config.voiceprint_threshold,
                        unknown_floor=asr_config.voiceprint_unknown_floor,
                    )
            utterances.append(
                Utterance(
                    start_sec=seg.start_sec,
                    end_sec=seg.end_sec,
                    text=text,
                    speaker=speaker,
                    similarity=similarity,
                )
            )

        logger.info(
            "转写完成：%s（%.1fs，%d 段人声，声纹=%s）",
            wav_path.name,
            duration_sec,
            len(utterances),
            "开" if voiceprint_enabled else "关",
        )
        return DiarizeResult(
            utterances=utterances,
            duration_sec=duration_sec,
            voiceprint_enabled=voiceprint_enabled,
        )
    finally:
        if owned_manager:
            active_manager.unload()


def _resolve_voiceprint_target(
    speaker_name: str | None,
    asr_config: AsrConfig,
    output_path: Path | None = None,
) -> Path:
    """解析说话人对应的声纹 .npy 目标路径."""
    if output_path is not None:
        return output_path
    if (
        speaker_name
        and speaker_name.strip()
        and speaker_name.strip() not in {SpeakerLabel.OWNER.value, "我本人"}
    ):
        safe_name = re.sub(r'[\\/:*?"<>|\s]+', "_", speaker_name.strip()).strip("_")
        if not safe_name:
            raise ValueError(f"非法的说话人名称：{speaker_name!r}")
        return asr_config.voiceprint_path.parent / "voiceprints" / f"{safe_name}.npy"
    return asr_config.voiceprint_path


def _save_merged_voiceprint(
    target_path: Path,
    embeddings: list[np.ndarray],
    *,
    merge_existing: bool,
) -> tuple[Path, int, float]:
    """合并多段嵌入向量并按需与已有声纹按样本数加权融合."""
    mean_vec, consistency = average_embeddings(embeddings)
    total_count = len(embeddings)
    meta_path = target_path.with_suffix(".meta.json")

    if merge_existing and target_path.is_file():
        old_vec = load_owner_voiceprint(target_path)
        if old_vec is not None and old_vec.shape == mean_vec.shape:
            old_count = 1
            if meta_path.is_file():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    old_count = max(1, int(meta.get("sample_count", 1)))
                except (OSError, ValueError, TypeError):
                    old_count = 1
            blended = old_vec * float(old_count) + mean_vec * float(total_count)
            mean_vec = normalize_embedding(blended)
            total_count += old_count
            logger.info(
                "已增量融合已有声纹（旧样本=%d + 新样本=%d = %d）",
                old_count,
                len(embeddings),
                total_count,
            )

    saved = save_owner_voiceprint(target_path, mean_vec)
    try:
        meta_path.write_text(
            json.dumps({"sample_count": total_count}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except OSError:
        pass
    return saved, total_count, consistency


def enroll_from_segment(
    audio_path: Path,
    *,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    speaker_name: str,
    vad_config: VadConfig,
    asr_config: AsrConfig,
    manager: ModelManager | None = None,
    merge: bool = True,
    extract_fn: Any = None,
) -> tuple[Path, int]:
    """从归档音频的指定时间段抽取声纹并增量融合保存到声纹库."""
    src = audio_path.expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"音频文件不存在：{src}")
    target_path = _resolve_voiceprint_target(speaker_name, asr_config)

    audio, sr = load_mono(src, sample_rate=_ASR_SAMPLE_RATE)
    total_sec = len(audio) / float(sr)
    s_sec = max(0.0, float(start_sec))
    e_sec = total_sec if end_sec is None else min(total_sec, max(s_sec, float(end_sec)))
    # 若指定区间过短而整体不长，适度扩宽到整段兜底
    if e_sec - s_sec < 1.5 and total_sec > 1.5:
        s_sec = 0.0
        e_sec = min(total_sec, 30.0)
    s_idx = int(round(s_sec * sr))
    e_idx = int(round(e_sec * sr))
    clip = audio[s_idx:e_idx]
    if len(clip) < int(1.0 * sr):
        raise DiarizeError("选中片段有效音频不足 1 秒，无法提取声纹")

    if extract_fn is not None:
        emb = extract_fn(clip, sr)
        embeddings = [emb] if emb is not None else []
    else:
        owned_manager = manager is None
        active_manager = manager or ModelManager(asr_config)
        try:
            segments = detect_speech_segments(
                clip, sample_rate=sr, vad_config=vad_config, manager=active_manager
            )
            embeddings = []
            if segments:
                for seg in segments:
                    if seg.duration_sec < 1.0:
                        continue
                    chunk = slice_audio(clip, seg, sample_rate=sr)
                    emb = extract_embedding(chunk, manager=active_manager)
                    if emb is not None:
                        embeddings.append(emb)
            if not embeddings:
                emb = extract_embedding(clip, manager=active_manager)
                if emb is not None:
                    embeddings.append(emb)
        finally:
            if owned_manager:
                active_manager.unload()

    if not embeddings:
        raise DiarizeError("未能从该片段提取有效声纹向量")
    saved, total_count, _consistency = _save_merged_voiceprint(
        target_path, embeddings, merge_existing=merge
    )
    return saved, total_count


def register_owner_voiceprint(
    audio_files: list[Path],
    *,
    vad_config: VadConfig,
    asr_config: AsrConfig,
    output_path: Path | None = None,
    speaker_name: str | None = None,
    manager: ModelManager | None = None,
    preprocess_fn: Any = None,
    merge_existing: bool = False,
) -> tuple[Path, int, float]:
    """从一段或多段个人/熟人干声提取 CAM++ 声纹并保存为 .npy.

    - 未传 speaker_name：保存到 owner_voiceprint.npy（识别为 [我]）
    - 传入 speaker_name（如 "老王"）：保存到 voiceprints/老王.npy（识别为 [老王]）
    - merge_existing=True：若目标声纹已存在，按样本数加权融合（防声纹漂移，越用越准）
    返回 (保存路径, 参与合成的有效语音段数, 内部平均一致性余弦分)。
    """
    if not audio_files:
        raise ValueError("请至少提供一个干声音频文件")

    target_path = _resolve_voiceprint_target(speaker_name, asr_config, output_path=output_path)
    owned_manager = manager is None
    active_manager = manager or ModelManager(asr_config)
    embeddings: list[np.ndarray] = []

    try:
        for audio_file in audio_files:
            src = audio_file.expanduser().resolve()
            if not src.is_file():
                raise FileNotFoundError(f"音频文件不存在：{src}")

            wav_path = preprocess_fn(src) if preprocess_fn is not None else src
            audio, sr = load_mono(wav_path, sample_rate=_ASR_SAMPLE_RATE)
            segments = detect_speech_segments(
                audio,
                sample_rate=sr,
                vad_config=vad_config,
                manager=active_manager,
            )
            if not segments:
                emb = extract_embedding(audio, manager=active_manager)
                if emb is not None:
                    embeddings.append(emb)
                continue

            for seg in segments:
                if seg.duration_sec < _MIN_VOICEPRINT_SEC:
                    continue
                chunk = slice_audio(audio, seg, sample_rate=sr)
                emb = extract_embedding(chunk, manager=active_manager)
                if emb is not None:
                    embeddings.append(emb)

        if not embeddings:
            raise DiarizeError(
                "未能从提供的音频中提取到有效声纹，请检查录音是否清晰且时长 >= 5 秒"
            )

        return _save_merged_voiceprint(
            target_path, embeddings, merge_existing=merge_existing
        )
    finally:
        if owned_manager:
            active_manager.unload()
