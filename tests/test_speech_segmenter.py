"""M7 纯 Python 流式切段器测试."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from core.speech_segmenter import SegmentPolicy, SpeechSegmenter, WavSegmentSink


class _MemorySink:
    def __init__(self) -> None:
        self.segments: list[tuple[int, int, bool, np.ndarray]] = []
        self._start = 0
        self._buf: list[np.ndarray] = []

    def begin(self, start_sample: int) -> None:
        self._start = start_sample
        self._buf = []

    def write(self, samples: np.ndarray) -> None:
        self._buf.append(np.asarray(samples, dtype=np.int16).copy())

    def end(
        self,
        end_sample: int,
        *,
        keep: bool,
        playback_samples: int,
        total_samples: int,
    ) -> None:
        pcm = np.concatenate(self._buf) if self._buf else np.empty(0, dtype=np.int16)
        self.segments.append((self._start, end_sample, keep, pcm))


def test_preroll_and_trailing_silence_cut() -> None:
    # 使用小采样率（100Hz）测试确定性切段逻辑
    policy = SegmentPolicy(
        sample_rate=100,
        pre_roll_sec=1.0,       # 100 samples
        end_silence_sec=1.0,    # 100 samples
        max_segment_sec=5.0,    # 500 samples
        min_speech_sec=1.0,     # 100 samples
    )
    sink = _MemorySink()
    seg = SpeechSegmenter(sink, policy)

    # 先喂 150 个静音样本（其中前滚保留最后 100 个）
    pre = np.arange(150, dtype=np.int16)
    seg.accept(pre, is_speech=False)
    assert seg.active is False

    # 说话 120 样本，再静音 100 样本触发自动收尾
    speech = np.full(120, 777, dtype=np.int16)
    seg.accept(speech, is_speech=True)
    assert seg.active is True
    seg.accept(np.zeros(100, dtype=np.int16), is_speech=False)
    assert seg.active is False

    assert len(sink.segments) == 1
    start, end, keep, pcm = sink.segments[0]
    assert start == 50
    assert end == 370
    assert keep is True
    assert list(pcm[:5]) == [50, 51, 52, 53, 54]
    assert len(pcm) == 320


def test_max_segment_hard_cut_with_overlap() -> None:
    policy = SegmentPolicy(
        sample_rate=100,
        pre_roll_sec=1.0,     # 100 overlap
        end_silence_sec=2.0,  # 200
        max_segment_sec=3.0,  # 300 max
        min_speech_sec=1.0,
    )
    sink = _MemorySink()
    seg = SpeechSegmenter(sink, policy)

    # 连续说话 450 样本：应在第 300 处硬切一段，紧接着第二段从 200（1s 重叠）继续
    data = np.arange(450, dtype=np.int16)
    seg.accept(data, is_speech=True)
    seg.finish()

    assert len(sink.segments) == 2
    s1_start, s1_end, keep1, pcm1 = sink.segments[0]
    s2_start, s2_end, keep2, pcm2 = sink.segments[1]
    assert (s1_start, s1_end, keep1) == (0, 300, True)
    assert (s2_start, s2_end, keep2) == (200, 450, True)
    # 重叠区间 [200:300] 完全一致，不丢样本
    assert np.array_equal(pcm1[200:300], pcm2[:100])


def test_playback_dominated_and_discard() -> None:
    policy = SegmentPolicy(
        sample_rate=100,
        pre_roll_sec=1.0,
        end_silence_sec=1.0,
        max_segment_sec=5.0,
        min_speech_sec=1.0,
        playback_skip_ratio=0.5,
    )
    sink = _MemorySink()
    seg = SpeechSegmenter(sink, policy)

    # 全是电脑外放的音频 -> keep=False
    seg.accept(np.full(120, 500, dtype=np.int16), is_speech=True, is_playback=True)
    seg.accept(np.zeros(100, dtype=np.int16), is_speech=False, is_playback=False)
    assert len(sink.segments) == 1
    assert sink.segments[0][2] is False

    # discard 清空当前段及前滚
    seg.accept(np.full(50, 999, dtype=np.int16), is_speech=True, is_playback=False)
    seg.discard()
    assert seg.active is False
    assert sink.segments[-1][2] is False
    # 之后再次说话不应带出之前的 999 前滚样本
    seg.accept(np.full(120, 111, dtype=np.int16), is_speech=True)
    seg.finish()
    assert 999 not in sink.segments[-1][3]


def test_wav_segment_sink_writes_atomic_wav_and_sidecar(tmp_path: Path) -> None:
    policy = SegmentPolicy(
        sample_rate=16000,
        pre_roll_sec=0.2,
        end_silence_sec=0.2,
        max_segment_sec=10.0,
        min_speech_sec=0.2,
    )
    sink = WavSegmentSink(tmp_path, prefix="PC_MIC", now_fn=lambda: 1797400000.0)
    seg = SpeechSegmenter(sink, policy)
    seg.accept(np.full(4000, 300, dtype=np.int16), is_speech=True)
    seg.finish()

    assert len(sink.saved_files) == 1
    wav_path = sink.saved_files[0]
    assert wav_path.is_file()
    assert list(tmp_path.glob("*.part")) == []
    assert wav_path.with_name(wav_path.name + ".meta.json").is_file()
    with wave.open(str(wav_path), "rb") as w:
        assert w.getframerate() == 16000
        assert w.getnchannels() == 1
        assert w.getnframes() == 4000
