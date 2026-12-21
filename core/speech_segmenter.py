"""纯 Python 流式语音切段器（SpeechSegmenter）.

核心行为借鉴涛声 `SpeechSegmenter.kt`：
1. 1 秒环形前滚（PreRoll）：开口前 1 秒声音不丢失，避免吞掉首字；
2. 尾静音收尾：连续静音达到阈值自动切段；
3. 5 分钟硬切保留 1 秒重叠：长对话自动分段且边界不丢样本；
4. 外放占比抑制：当片段中系统外放占比超过阈值（默认 50%）时自动丢弃，防刷视频污染记忆；
5. 隐私丢弃（discard）：不仅弃用当前片段，还将环形前滚缓冲区清零。
"""

from __future__ import annotations

import logging
import time
import wave
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from core.audio_source import SAMPLE_RATE, SourceMeta, write_source_meta

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class SegmentPolicy:
    """流式切段参数."""

    sample_rate: int = SAMPLE_RATE
    pre_roll_sec: float = 1.0
    end_silence_sec: float = 3.0
    max_segment_sec: float = 300.0
    min_speech_sec: float = 1.0
    playback_skip_ratio: float = 0.5
    skip_high_playback: bool = True

    @property
    def pre_roll_samples(self) -> int:
        return max(1, int(round(self.pre_roll_sec * self.sample_rate)))

    @property
    def end_silence_samples(self) -> int:
        return max(1, int(round(self.end_silence_sec * self.sample_rate)))

    @property
    def max_segment_samples(self) -> int:
        return max(self.pre_roll_samples + 1, int(round(self.max_segment_sec * self.sample_rate)))

    @property
    def min_speech_samples(self) -> int:
        return max(1, int(round(self.min_speech_sec * self.sample_rate)))


class SegmentSink(Protocol):
    """切段输出接收端契约."""

    def begin(self, start_sample: int) -> None: ...

    def write(self, samples: np.ndarray) -> None: ...

    def end(
        self,
        end_sample: int,
        *,
        keep: bool,
        playback_samples: int,
        total_samples: int,
    ) -> None: ...


class _PreRollBuffer:
    """固定容量环形前滚缓冲（同时保存 PCM 与外放标记）."""

    def __init__(self, capacity: int) -> None:
        self._capacity = capacity
        self._pcm = np.zeros(capacity, dtype=np.int16)
        self._playback = np.zeros(capacity, dtype=np.bool_)
        self._next = 0
        self.size = 0

    @property
    def _first(self) -> int:
        return (self._next - self.size + self._capacity) % self._capacity

    def append(self, source: np.ndarray, *, is_playback: bool) -> None:
        count = int(source.size)
        if count <= 0:
            return
        kept = min(count, self._capacity)
        src_slice = source[count - kept :]
        tail = min(kept, self._capacity - self._next)
        self._pcm[self._next : self._next + tail] = src_slice[:tail]
        self._playback[self._next : self._next + tail] = is_playback
        rem = kept - tail
        if rem > 0:
            self._pcm[:rem] = src_slice[tail:]
            self._playback[:rem] = is_playback
        self._next = (self._next + kept) % self._capacity
        self.size = min(self.size + kept, self._capacity)

    def audio(self) -> np.ndarray:
        if self.size == 0:
            return np.empty(0, dtype=np.int16)
        start = self._first
        tail = min(self.size, self._capacity - start)
        if tail == self.size:
            return self._pcm[start : start + tail].copy()
        return np.concatenate((self._pcm[start : start + tail], self._pcm[: self.size - tail]))

    def playback_count(self) -> int:
        if self.size == 0:
            return 0
        start = self._first
        tail = min(self.size, self._capacity - start)
        if tail == self.size:
            return int(np.count_nonzero(self._playback[start : start + tail]))
        return int(
            np.count_nonzero(self._playback[start : start + tail])
            + np.count_nonzero(self._playback[: self.size - tail])
        )

    def clear(self, *, wipe: bool = False) -> None:
        self.size = 0
        self._next = 0
        if wipe:
            self._pcm.fill(0)
            self._playback.fill(False)


class SpeechSegmenter:
    """流式人声切段状态机."""

    def __init__(self, sink: SegmentSink, policy: SegmentPolicy | None = None) -> None:
        self._sink = sink
        self._policy = policy or SegmentPolicy()
        self._pre_roll = _PreRollBuffer(self._policy.pre_roll_samples)
        self._cursor = 0
        self._start = 0
        self._voiced = 0
        self._silence = 0
        self._playback_samples = 0
        self._new_samples = 0
        self._continuation = False
        self._trailing_speech = 0
        self.active = False

    def accept(
        self,
        pcm: np.ndarray,
        *,
        is_speech: bool,
        is_playback: bool = False,
    ) -> None:
        """喂入一帧 int16 PCM 及 VAD / 外放标记."""
        arr = np.asarray(pcm, dtype=np.int16).reshape(-1)
        if arr.size == 0:
            return

        if not self.active and is_speech:
            self._start = self._cursor - self._pre_roll.size
            self.active = True
            self._sink.begin(self._start)
            if self._pre_roll.size > 0:
                self._sink.write(self._pre_roll.audio())
                self._playback_samples = self._pre_roll.playback_count()
            self._pre_roll.clear()

        if not self.active:
            self._pre_roll.append(arr, is_playback=is_playback)
            self._cursor += arr.size
            return

        offset = 0
        total_len = arr.size
        while offset < total_len:
            room = self._policy.max_segment_samples - (self._cursor - self._start)
            until_silence = (
                total_len - offset
                if is_speech
                else self._policy.end_silence_samples - self._silence
            )
            count = min(total_len - offset, room, until_silence)
            chunk = arr[offset : offset + count]
            self._sink.write(chunk)
            self._new_samples += count
            if is_playback:
                self._playback_samples += count
            self._trailing_speech = (
                min(self._trailing_speech + count, self._policy.pre_roll_samples)
                if is_speech
                else 0
            )
            self._pre_roll.append(chunk, is_playback=is_playback)
            self._cursor += count
            offset += count

            if is_speech:
                self._voiced += count
                self._silence = 0
            else:
                self._silence += count

            hit_max = (self._cursor - self._start) == self._policy.max_segment_samples
            hit_silence = self._silence == self._policy.end_silence_samples
            if hit_max or hit_silence:
                continuation = self._silence < self._policy.end_silence_samples
                tail_speech = self._trailing_speech
                self._close_segment(clear_history=False)
                if continuation and (is_speech or offset < total_len):
                    self._start = self._cursor - self._pre_roll.size
                    self.active = True
                    self._continuation = True
                    self._voiced = tail_speech
                    self._sink.begin(self._start)
                    if self._pre_roll.size > 0:
                        self._sink.write(self._pre_roll.audio())
                        self._playback_samples = self._pre_roll.playback_count()
                elif offset < total_len:
                    rem = arr[offset:]
                    self._pre_roll.append(rem, is_playback=is_playback)
                    self._cursor += rem.size
                    return

    def finish(self) -> None:
        """正常收尾（暂停、释放麦克风或退出时调用）."""
        self._close_segment(clear_history=True, wipe=False)

    def discard(self) -> None:
        """隐私立即丢弃当前片段与前滚缓存."""
        if self.active:
            total = self._cursor - self._start
            self._sink.end(
                self._cursor,
                keep=False,
                playback_samples=self._playback_samples,
                total_samples=total,
            )
            self.active = False
        self._close_segment(clear_history=True, wipe=True)

    def _close_segment(self, *, clear_history: bool, wipe: bool = False) -> None:
        if self.active:
            total = self._cursor - self._start
            enough_speech = self._voiced >= self._policy.min_speech_samples
            has_new = (not self._continuation) or (self._new_samples > 0)
            playback_ratio = (self._playback_samples / total) if total > 0 else 0.0
            playback_dominated = (
                self._policy.skip_high_playback
                and playback_ratio >= self._policy.playback_skip_ratio
            )
            keep = bool(enough_speech and has_new and not playback_dominated)
            self._sink.end(
                self._cursor,
                keep=keep,
                playback_samples=self._playback_samples,
                total_samples=total,
            )
        self.active = False
        self._voiced = 0
        self._silence = 0
        self._playback_samples = 0
        self._new_samples = 0
        self._continuation = False
        if clear_history:
            self._pre_roll.clear(wipe=wipe)
            self._trailing_speech = 0


class WavSegmentSink:
    """将切段后的 PCM 原子写入 inbox（先写 .part，确认保留后 rename 为 .wav + .meta.json）."""

    def __init__(
        self,
        output_dir: Path,
        *,
        prefix: str = "PC_MIC",
        source_id: str = "pc_mic",
        source_kind: str = "pc_mic",
        device_name: str = "PC Microphone",
        sample_rate: int = SAMPLE_RATE,
        now_fn: Callable[[], float] = time.time,
        on_saved: Callable[[Path], None] | None = None,
    ) -> None:
        self._dir = output_dir
        self._prefix = prefix
        self._source_id = source_id
        self._source_kind = source_kind
        self._device_name = device_name
        self._sample_rate = sample_rate
        self._now_fn = now_fn
        self._on_saved = on_saved
        self._part_path: Path | None = None
        self._target_path: Path | None = None
        self._writer: wave.Wave_write | None = None
        self._started_at: float = 0.0
        self.saved_files: list[Path] = []

    def begin(self, start_sample: int) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)
        self._started_at = self._now_fn()
        ts = time.strftime("%Y%m%d_%H%M%S", time.localtime(self._started_at))
        base = f"{self._prefix}_{ts}_{start_sample}"
        self._target_path = self._dir / f"{base}.wav"
        self._part_path = self._dir / f".{base}.part"
        w = wave.open(str(self._part_path), "wb")  # noqa: SIM115
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(self._sample_rate)
        self._writer = w

    def write(self, samples: np.ndarray) -> None:
        if self._writer is None:
            return
        arr = np.asarray(samples, dtype=np.int16).reshape(-1)
        if arr.size > 0:
            self._writer.writeframes(arr.tobytes())

    def end(
        self,
        end_sample: int,  # noqa: ARG002
        *,
        keep: bool,
        playback_samples: int,
        total_samples: int,
    ) -> None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None
        part = self._part_path
        target = self._target_path
        self._part_path = None
        self._target_path = None
        if part is None or target is None:
            return
        if not keep:
            part.unlink(missing_ok=True)
            logger.debug("丢弃切段（playback=%d/%d）", playback_samples, total_samples)
            return
        part.replace(target)
        write_source_meta(
            target,
            SourceMeta(
                source_id=self._source_id,
                source_kind=self._source_kind,
                device_name=self._device_name,
                recorded_at=self._started_at,
            ),
        )
        self.saved_files.append(target)
        if self._on_saved is not None:
            self._on_saved(target)
