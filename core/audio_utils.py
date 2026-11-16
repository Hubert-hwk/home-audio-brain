"""音频读写与切片工具（不依赖 FFmpeg 的部分）."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class SpeechSegment:
    """VAD 切出的一段语音."""

    start_sec: float
    end_sec: float

    @property
    def duration_sec(self) -> float:
        return self.end_sec - self.start_sec


def load_mono(path: Path, *, sample_rate: int = 16_000) -> tuple[np.ndarray, int]:
    """读取音频为 float32 单声道 numpy 数组.

    用 soundfile 读取，失败时抛 RuntimeError 提示用 preprocessor 转换。
    """
    import soundfile as sf

    data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != sample_rate:
        logger.warning("采样率 %d != %d，需先经 preprocessor 重采样", sr, sample_rate)
    return data.astype(np.float32, copy=False), sr


def apply_padding(
    segments: list[SpeechSegment],
    *,
    padding_ms: int,
    total_duration_sec: float,
) -> list[SpeechSegment]:
    """给每段加首尾 padding，防止词中间截断丢字.

    相邻段重叠时合并为一段，避免重复推理同一内容。
    """
    if padding_ms <= 0:
        return segments
    pad = padding_ms / 1000.0
    padded = [
        SpeechSegment(
            start_sec=max(0.0, seg.start_sec - pad),
            end_sec=min(total_duration_sec, seg.end_sec + pad),
        )
        for seg in segments
    ]
    return merge_overlapping(padded)


def merge_overlapping(segments: list[SpeechSegment]) -> list[SpeechSegment]:
    """合并重叠或相接的语音段."""
    if not segments:
        return []
    ordered = sorted(segments, key=lambda s: s.start_sec)
    merged = [ordered[0]]
    for seg in ordered[1:]:
        last = merged[-1]
        if seg.start_sec <= last.end_sec:
            merged[-1] = SpeechSegment(
                start_sec=last.start_sec, end_sec=max(last.end_sec, seg.end_sec)
            )
        else:
            merged.append(seg)
    return merged


def split_long_segments(
    segments: list[SpeechSegment], *, max_chunk_sec: float
) -> list[SpeechSegment]:
    """把超长段等分切分，防止内存/显存溢出."""
    if max_chunk_sec <= 0:
        return segments
    result: list[SpeechSegment] = []
    for seg in segments:
        if seg.duration_sec <= max_chunk_sec:
            result.append(seg)
            continue
        count = int(np.ceil(seg.duration_sec / max_chunk_sec))
        step = seg.duration_sec / count
        for index in range(count):
            start = seg.start_sec + index * step
            end = seg.start_sec + (index + 1) * step
            result.append(SpeechSegment(start_sec=start, end_sec=min(end, seg.end_sec)))
    return result


def slice_audio(
    audio: np.ndarray, segment: SpeechSegment, *, sample_rate: int
) -> np.ndarray:
    """按时间区间截取音频片段."""
    start_idx = max(0, int(segment.start_sec * sample_rate))
    end_idx = min(len(audio), int(segment.end_sec * sample_rate))
    return audio[start_idx:end_idx]


def write_wav(path: Path, audio: np.ndarray, *, sample_rate: int) -> None:
    """写 WAV（soundfile）."""
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio, sample_rate, subtype="PCM_16")
