"""M8 桌面端伴随收音（全零检测 / 看门狗 / 防外放 / 会议双轨）测试."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from core.audio_source import (
    FRAME_SAMPLES,
    SAMPLE_RATE,
    AudioAvailable,
    AudioBusy,
    AudioFrame,
    SourceKind,
    read_source_meta,
)
from core.desktop_capture import (
    DualTrackMeetingSession,
    FrameSpeechDetector,
    LoopbackPlaybackMonitor,
    ReadWatchdog,
    SoloCaptureSession,
    ZeroWatch,
)
from core.speech_segmenter import SegmentPolicy


class _MockAudioSource:
    def __init__(self, events, *, source_id: str = "mock", source_kind: str = "pc_mic") -> None:
        self._events = list(events)
        self.source_id = source_id
        self.source_kind = source_kind
        self.display_name = "Mock Mic"

    def events(self):
        yield from self._events


def test_zero_watch_and_watchdog() -> None:
    zw = ZeroWatch(max_zero_sec=0.1, sample_rate=1000)
    assert zw.accept(np.zeros(50, dtype=np.int16)) is False
    assert zw.accept(np.zeros(50, dtype=np.int16)) is True
    # 收到非零真声音后清零恢复
    assert zw.accept(np.array([10, -10], dtype=np.int16)) is False

    now = [0.0]
    wd = ReadWatchdog(stall_timeout_sec=5.0, monotonic_fn=lambda: now[0])
    assert wd.is_stalled() is False
    now[0] = 6.0
    assert wd.is_stalled() is True
    wd.beat()
    assert wd.is_stalled() is False


def test_solo_capture_skips_playback_and_handles_busy(tmp_path: Path) -> None:
    policy = SegmentPolicy(
        sample_rate=SAMPLE_RATE,
        pre_roll_sec=0.06,
        end_silence_sec=0.09,
        max_segment_sec=10.0,
        min_speech_sec=0.09,
        playback_skip_ratio=0.5,
    )
    loud = np.full(FRAME_SAMPLES, 3000, dtype=np.int16)
    quiet = np.zeros(FRAME_SAMPLES, dtype=np.int16)

    # 1. 外放视频片段（is_playback=True）应被丢弃
    # 2. Busy 事件触发前一段结束，恢复后真实发言片段应落盘
    events = [
        AudioFrame(loud, is_playback=True),
        AudioFrame(loud, is_playback=True),
        AudioFrame(loud, is_playback=True),
        AudioFrame(loud, is_playback=True),
        AudioBusy("系统静音"),
        AudioAvailable(),
        AudioFrame(loud, is_playback=False),
        AudioFrame(loud, is_playback=False),
        AudioFrame(loud, is_playback=False),
        AudioFrame(loud, is_playback=False),
        AudioFrame(quiet, is_playback=False),
    ]
    src = _MockAudioSource(events)
    session = SoloCaptureSession(tmp_path, policy=policy, vad=FrameSpeechDetector(base_rms_threshold=200.0))
    saved = session.run(src)

    assert len(saved) == 1
    meta = read_source_meta(saved[0])
    assert meta.source_kind == SourceKind.PC_MIC.value


def test_solo_capture_watchdog_timeout_raises(tmp_path: Path) -> None:
    now = [0.0]
    wd = ReadWatchdog(stall_timeout_sec=2.0, monotonic_fn=lambda: now[0])

    def _stalled_events():
        yield AudioFrame(np.zeros(FRAME_SAMPLES, dtype=np.int16))
        now[0] = 3.0
        yield AudioFrame(np.zeros(FRAME_SAMPLES, dtype=np.int16))

    class _Stalled:
        source_id = "s"
        source_kind = "pc_mic"
        display_name = "s"

        def events(self):
            return _stalled_events()

    session = SoloCaptureSession(tmp_path)
    with pytest.raises(TimeoutError):
        session.run(_Stalled(), watchdog=wd)


def test_dual_track_meeting_session_mixes_mic_and_loopback(tmp_path: Path) -> None:
    policy = SegmentPolicy(
        sample_rate=SAMPLE_RATE,
        pre_roll_sec=0.06,
        end_silence_sec=0.09,
        max_segment_sec=10.0,
        min_speech_sec=0.09,
    )
    mic_voice = np.full(FRAME_SAMPLES, 2500, dtype=np.int16)
    remote_voice = np.full(FRAME_SAMPLES, 2200, dtype=np.int16)
    silence = np.zeros(FRAME_SAMPLES, dtype=np.int16)

    mic_events = [
        AudioFrame(mic_voice),
        AudioFrame(mic_voice),
        AudioFrame(silence),
        AudioFrame(silence),
    ]
    loop_events = [
        AudioFrame(silence),
        AudioFrame(silence),
        AudioFrame(remote_voice),
        AudioFrame(remote_voice),
    ]

    meeting = DualTrackMeetingSession(
        tmp_path,
        policy=policy,
        mic_vad=FrameSpeechDetector(base_rms_threshold=200.0),
        loopback_vad=FrameSpeechDetector(base_rms_threshold=200.0),
    )
    saved = meeting.run_paired(
        _MockAudioSource(mic_events, source_id="mic"),
        _MockAudioSource(loop_events, source_id="loop", source_kind="pc_meeting"),
    )

    assert len(saved) == 1
    assert meeting.mic_active_frames == 2
    assert meeting.remote_active_frames == 2
    assert read_source_meta(saved[0]).source_kind == SourceKind.PC_MEETING.value


def test_loopback_playback_monitor_detects_active_audio() -> None:
    import time

    loud = np.full(FRAME_SAMPLES, 1500, dtype=np.int16)
    src = _MockAudioSource([AudioFrame(loud), AudioFrame(loud)], source_kind="pc_meeting")
    mon = LoopbackPlaybackMonitor(src, rms_threshold=200.0, hold_sec=0.5)
    mon.start()
    time.sleep(0.05)
    assert mon.is_active() is True
    mon.stop()
