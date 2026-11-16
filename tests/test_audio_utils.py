"""音频切片与边界保护测试."""

from __future__ import annotations

import numpy as np

from core.audio_utils import (
    SpeechSegment,
    apply_padding,
    merge_overlapping,
    slice_audio,
    split_long_segments,
)


def test_merge_overlapping() -> None:
    segments = [
        SpeechSegment(0.0, 2.0),
        SpeechSegment(1.5, 3.0),
        SpeechSegment(5.0, 6.0),
    ]
    merged = merge_overlapping(segments)
    assert len(merged) == 2
    assert merged[0].start_sec == 0.0
    assert merged[0].end_sec == 3.0
    assert merged[1].start_sec == 5.0


def test_merge_adjacent() -> None:
    segments = [SpeechSegment(0.0, 2.0), SpeechSegment(2.0, 3.0)]
    merged = merge_overlapping(segments)
    assert len(merged) == 1
    assert merged[0].end_sec == 3.0


def test_apply_padding_expands() -> None:
    segments = [SpeechSegment(1.0, 2.0)]
    padded = apply_padding(segments, padding_ms=250, total_duration_sec=10.0)
    assert padded[0].start_sec == 0.75
    assert padded[0].end_sec == 2.25


def test_apply_padding_clamps_to_bounds() -> None:
    segments = [SpeechSegment(0.1, 9.9)]
    padded = apply_padding(segments, padding_ms=500, total_duration_sec=10.0)
    assert padded[0].start_sec == 0.0
    assert padded[0].end_sec == 10.0


def test_apply_padding_zero() -> None:
    segments = [SpeechSegment(1.0, 2.0)]
    assert apply_padding(segments, padding_ms=0, total_duration_sec=10.0) == segments


def test_padding_merges_newly_overlapping() -> None:
    # 两段原本不相邻，加 padding 后重叠，应合并
    segments = [SpeechSegment(1.0, 2.0), SpeechSegment(2.3, 3.0)]
    padded = apply_padding(segments, padding_ms=250, total_duration_sec=10.0)
    assert len(padded) == 1


def test_split_long_segments() -> None:
    segments = [SpeechSegment(0.0, 90.0)]
    split = split_long_segments(segments, max_chunk_sec=30.0)
    assert len(split) == 3
    assert split[0].start_sec == 0.0
    assert abs(split[-1].end_sec - 90.0) < 1e-6
    # 各段时长不超过上限
    assert all(seg.duration_sec <= 30.0 + 1e-6 for seg in split)


def test_split_short_segment_untouched() -> None:
    segments = [SpeechSegment(0.0, 10.0)]
    assert split_long_segments(segments, max_chunk_sec=30.0) == segments


def test_slice_audio() -> None:
    audio = np.arange(16_000, dtype=np.float32)
    segment = SpeechSegment(0.0, 0.5)
    sliced = slice_audio(audio, segment, sample_rate=16_000)
    assert len(sliced) == 8_000


def test_slice_audio_clamps_end() -> None:
    audio = np.zeros(1_000, dtype=np.float32)
    sliced = slice_audio(audio, SpeechSegment(0.0, 10.0), sample_rate=16_000)
    assert len(sliced) == 1_000
