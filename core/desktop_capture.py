"""桌面端伴随收音（PC 麦克风独白模式 + Windows WASAPI 会议双轨模式）.

借鉴涛声 `CaptureHealth`（看门狗 + 全零静音检测）与 `SpeechSegmenter`，
并结合 PC 端特有能力，解决桌面办公/开会的两个刚需场景：
1. `solo` 模式：PC 麦克风全天伴随收音；检测到系统扬声器外放（刷视频/听歌）时自动标记 `is_playback=True`，
   由 `SpeechSegmenter` 丢弃外放主导片段，防止污染个人记忆；
2. `meeting` 模式：同步采集麦克风（我）与系统回采音频（对方/线上会议），混合出高清归档音频并记录双轨说话人线索。

平台硬件库（`sounddevice` / `pyaudiowpatch`）均为可选依赖，缺失时优雅报错并引导安装 `.[desktop]`。
"""

from __future__ import annotations

import logging
import queue
import sys
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from core.audio_source import (
    FRAME_SAMPLES,
    SAMPLE_RATE,
    AudioAvailable,
    AudioBusy,
    AudioEvent,
    AudioFrame,
    AudioSource,
    SourceKind,
)
from core.speech_segmenter import SegmentPolicy, SpeechSegmenter, WavSegmentSink

logger = logging.getLogger(__name__)

CaptureMode = Literal["solo", "meeting"]


class DesktopCaptureUnavailable(RuntimeError):
    """缺少桌面采集可选依赖或无可用音频设备."""


class ZeroWatch:
    """全零 PCM 硬件静音/故障检测（借鉴涛声 CaptureHealth.ZeroWatch）."""

    def __init__(self, *, max_zero_sec: float = 5.0, sample_rate: int = SAMPLE_RATE) -> None:
        self._max_zero_samples = max(1, int(round(max_zero_sec * sample_rate)))
        self._zero_samples = 0
        self.tripped = False

    def accept(self, pcm: np.ndarray) -> bool:
        """喂入一帧 PCM；连续全零超过阈值返回 True."""
        arr = np.asarray(pcm, dtype=np.int16)
        if arr.size == 0:
            return self.tripped
        if np.any(arr != 0):
            self._zero_samples = 0
            self.tripped = False
            return False
        self._zero_samples += int(arr.size)
        if self._zero_samples >= self._max_zero_samples:
            self.tripped = True
        return self.tripped

    def reset(self) -> None:
        self._zero_samples = 0
        self.tripped = False


class ReadWatchdog:
    """阻塞读取超时看门狗."""

    def __init__(
        self,
        *,
        stall_timeout_sec: float = 5.0,
        monotonic_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._timeout = stall_timeout_sec
        self._monotonic = monotonic_fn
        self._last_beat = self._monotonic()

    def beat(self) -> None:
        self._last_beat = self._monotonic()

    def is_stalled(self) -> bool:
        return (self._monotonic() - self._last_beat) > self._timeout


class FrameSpeechDetector:
    """轻量纯 NumPy 自适应能量 VAD（免 PyTorch 实时判别人声与外放活跃度）."""

    def __init__(
        self,
        *,
        base_rms_threshold: float = 350.0,
        noise_multiplier: float = 2.6,
    ) -> None:
        self._base_threshold = base_rms_threshold
        self._multiplier = noise_multiplier
        self._noise_floor = base_rms_threshold * 0.5

    @staticmethod
    def rms(pcm: np.ndarray) -> float:
        arr = np.asarray(pcm, dtype=np.float32)
        if arr.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(arr * arr)))

    def is_speech(self, pcm: np.ndarray) -> bool:
        level = self.rms(pcm)
        threshold = max(self._base_threshold, self._noise_floor * self._multiplier)
        active = level >= threshold
        if not active:
            self._noise_floor = 0.95 * self._noise_floor + 0.05 * level
        return active


class SoundDeviceMicSource:
    """基于 sounddevice 的跨平台 PC 麦克风 AudioSource."""

    def __init__(
        self,
        *,
        device: int | str | None = None,
        sample_rate: int = SAMPLE_RATE,
        frame_samples: int = FRAME_SAMPLES,
        stop_event: threading.Event | None = None,
    ) -> None:
        self._device = device
        self._sample_rate = sample_rate
        self._frame_samples = frame_samples
        self._stop_event = stop_event or threading.Event()
        self.source_id = f"pc_mic:{device if device is not None else 'default'}"
        self.source_kind = SourceKind.PC_MIC.value
        self.display_name = "PC 麦克风"

    def events(self) -> Iterator[AudioEvent]:
        try:
            import sounddevice as sd  # ty: ignore[import-not-found]
        except ImportError as exc:
            raise DesktopCaptureUnavailable(
                '未安装 sounddevice，请执行：pip install -e ".[desktop]"'
            ) from exc

        zero_watch = ZeroWatch(sample_rate=self._sample_rate)
        was_busy = False
        with sd.InputStream(
            samplerate=self._sample_rate,
            channels=1,
            dtype="int16",
            blocksize=self._frame_samples,
            device=self._device,
        ) as stream:
            while not self._stop_event.is_set():
                data, overflowed = stream.read(self._frame_samples)
                if overflowed:
                    logger.debug("PC 麦克风输入缓冲溢出")
                pcm = np.asarray(data, dtype=np.int16).reshape(-1).copy()
                if zero_watch.accept(pcm):
                    if not was_busy:
                        was_busy = True
                        yield AudioBusy("麦克风连续全零静音，请检查系统静音开关")
                    continue
                if was_busy:
                    was_busy = False
                    yield AudioAvailable()
                yield AudioFrame(samples=pcm, is_playback=False, speaker_hint="我")


class WasapiLoopbackSource:
    """基于 pyaudiowpatch 的 Windows WASAPI 系统回采源（用于防外放与会议对方轨）."""

    def __init__(
        self,
        *,
        sample_rate: int = SAMPLE_RATE,
        frame_samples: int = FRAME_SAMPLES,
        stop_event: threading.Event | None = None,
    ) -> None:
        self._sample_rate = sample_rate
        self._frame_samples = frame_samples
        self._stop_event = stop_event or threading.Event()
        self.source_id = "wasapi_loopback"
        self.source_kind = SourceKind.PC_MEETING.value
        self.display_name = "系统音频回采 (WASAPI)"

    @staticmethod
    def _resample_to_mono_16k(
        raw: bytes,
        *,
        src_rate: int,
        channels: int,
        target_samples: int,
    ) -> np.ndarray:
        arr = np.frombuffer(raw, dtype=np.int16)
        if channels > 1:
            arr = arr.reshape(-1, channels).mean(axis=1).astype(np.int16)
        if src_rate != SAMPLE_RATE and arr.size > 1:
            x_old = np.linspace(0.0, 1.0, num=arr.size, endpoint=False)
            x_new = np.linspace(0.0, 1.0, num=target_samples, endpoint=False)
            arr = np.interp(x_new, x_old, arr.astype(np.float32)).astype(np.int16)
        return arr

    def events(self) -> Iterator[AudioEvent]:
        if sys.platform != "win32":
            raise DesktopCaptureUnavailable("WASAPI 回采仅支持 Windows 平台")
        try:
            import pyaudiowpatch as pyaudio  # ty: ignore[import-not-found]
        except ImportError as exc:
            raise DesktopCaptureUnavailable(
                '未安装 pyaudiowpatch，请执行：pip install -e ".[desktop]"'
            ) from exc

        pa = pyaudio.PyAudio()
        try:
            wasapi_info = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
            default_speakers = pa.get_device_info_by_index(wasapi_info["defaultOutputDevice"])
            loopback = None
            for dev in pa.get_loopback_device_info_generator():
                if default_speakers["name"] in dev["name"]:
                    loopback = dev
                    break
            if loopback is None:
                raise DesktopCaptureUnavailable("未找到默认扬声器的 WASAPI Loopback 设备")

            src_rate = int(loopback["defaultSampleRate"])
            channels = max(1, int(loopback["maxInputChannels"]))
            chunk = max(1, int(round(src_rate * (self._frame_samples / float(self._sample_rate)))))
            stream = pa.open(
                format=pyaudio.paInt16,
                channels=channels,
                rate=src_rate,
                input=True,
                frames_per_buffer=chunk,
                input_device_index=int(loopback["index"]),
            )
            try:
                while not self._stop_event.is_set():
                    raw = stream.read(chunk, exception_on_overflow=False)
                    pcm = self._resample_to_mono_16k(
                        raw,
                        src_rate=src_rate,
                        channels=channels,
                        target_samples=self._frame_samples,
                    )
                    yield AudioFrame(samples=pcm, is_playback=True, speaker_hint="对方")
            finally:
                stream.stop_stream()
                stream.close()
        finally:
            pa.terminate()


@dataclass
class SoloCaptureSession:
    """桌面独白伴随收音会话（支持外放活跃度抑制）."""

    output_dir: Path
    policy: SegmentPolicy | None = None
    vad: FrameSpeechDetector | None = None
    on_saved: Callable[[Path], None] | None = None

    def __post_init__(self) -> None:
        self._vad = self.vad or FrameSpeechDetector()
        self._sink = WavSegmentSink(
            self.output_dir,
            prefix="PC_MIC",
            source_id="pc_mic",
            source_kind=SourceKind.PC_MIC.value,
            device_name="PC Microphone",
            on_saved=self.on_saved,
        )
        self._segmenter = SpeechSegmenter(self._sink, self.policy)

    @property
    def saved_files(self) -> list[Path]:
        return self._sink.saved_files

    def run(
        self,
        source: AudioSource,
        *,
        is_playback_active: Callable[[], bool] | None = None,
        max_frames: int | None = None,
        watchdog: ReadWatchdog | None = None,
    ) -> list[Path]:
        frames_seen = 0
        try:
            for event in source.events():
                if watchdog is not None:
                    if watchdog.is_stalled():
                        raise TimeoutError("音频读取超时，看门狗触发重连")
                    watchdog.beat()
                if isinstance(event, AudioBusy):
                    logger.info("输入暂不可用：%s", event.reason)
                    self._segmenter.finish()
                    continue
                if isinstance(event, AudioAvailable):
                    logger.info("输入恢复正常")
                    continue
                playback = event.is_playback or bool(is_playback_active and is_playback_active())
                speech = self._vad.is_speech(event.samples)
                self._segmenter.accept(event.samples, is_speech=speech, is_playback=playback)
                frames_seen += 1
                if max_frames is not None and frames_seen >= max_frames:
                    break
        finally:
            self._segmenter.finish()
        return list(self._sink.saved_files)


@dataclass
class DualTrackMeetingSession:
    """线上会议双轨收音会话（麦克风 [我] + 系统回采 [对方]）."""

    output_dir: Path
    policy: SegmentPolicy | None = None
    mic_vad: FrameSpeechDetector | None = None
    loopback_vad: FrameSpeechDetector | None = None
    on_saved: Callable[[Path], None] | None = None

    def __post_init__(self) -> None:
        self._mic_vad = self.mic_vad or FrameSpeechDetector()
        self._loopback_vad = self.loopback_vad or FrameSpeechDetector()
        base_policy = self.policy or SegmentPolicy(skip_high_playback=False)
        if base_policy.skip_high_playback:
            base_policy = SegmentPolicy(
                sample_rate=base_policy.sample_rate,
                pre_roll_sec=base_policy.pre_roll_sec,
                end_silence_sec=base_policy.end_silence_sec,
                max_segment_sec=base_policy.max_segment_sec,
                min_speech_sec=base_policy.min_speech_sec,
                playback_skip_ratio=base_policy.playback_skip_ratio,
                skip_high_playback=False,
            )
        self._sink = WavSegmentSink(
            self.output_dir,
            prefix="MEETING",
            source_id="pc_meeting",
            source_kind=SourceKind.PC_MEETING.value,
            device_name="PC Meeting Dual-Track",
            on_saved=self.on_saved,
        )
        self._segmenter = SpeechSegmenter(self._sink, base_policy)
        self.mic_active_frames = 0
        self.remote_active_frames = 0

    @property
    def saved_files(self) -> list[Path]:
        return self._sink.saved_files

    @staticmethod
    def mix_frames(mic_pcm: np.ndarray, loopback_pcm: np.ndarray) -> np.ndarray:
        m = np.asarray(mic_pcm, dtype=np.int32).reshape(-1)
        r = np.asarray(loopback_pcm, dtype=np.int32).reshape(-1)
        length = min(m.size, r.size)
        if length == 0:
            return m.astype(np.int16) if m.size else r.astype(np.int16)
        mixed = (m[:length] + r[:length]) // 2
        return np.clip(mixed, -32768, 32767).astype(np.int16)

    def feed_pair(self, mic_pcm: np.ndarray, loopback_pcm: np.ndarray) -> None:
        mic_speech = self._mic_vad.is_speech(mic_pcm)
        remote_speech = self._loopback_vad.is_speech(loopback_pcm)
        if mic_speech:
            self.mic_active_frames += 1
        if remote_speech:
            self.remote_active_frames += 1
        mixed = self.mix_frames(mic_pcm, loopback_pcm)
        self._segmenter.accept(mixed, is_speech=(mic_speech or remote_speech), is_playback=False)

    def run_paired(
        self,
        mic_source: AudioSource,
        loopback_source: AudioSource,
        *,
        max_frames: int | None = None,
    ) -> list[Path]:
        """并发消费两路 AudioSource 帧流并配对混音，避免单线程串行阻塞掉帧."""
        mic_q: queue.Queue[AudioEvent | Exception | None] = queue.Queue(maxsize=32)
        loop_q: queue.Queue[AudioEvent | Exception | None] = queue.Queue(maxsize=32)
        stop_reading = threading.Event()

        def _pump(src: AudioSource, out_q: queue.Queue[AudioEvent | Exception | None]) -> None:
            try:
                for ev in src.events():
                    if stop_reading.is_set():
                        break
                    while not stop_reading.is_set():
                        try:
                            out_q.put(ev, timeout=0.1)
                            break
                        except queue.Full:
                            continue
            except Exception as exc:  # noqa: BLE001
                while not stop_reading.is_set():
                    try:
                        out_q.put(exc, timeout=0.1)
                        break
                    except queue.Full:
                        continue
            finally:
                try:
                    out_q.put(None, timeout=0.1)
                except queue.Full:
                    pass

        t_mic = threading.Thread(target=_pump, args=(mic_source, mic_q), daemon=True)
        t_loop = threading.Thread(target=_pump, args=(loopback_source, loop_q), daemon=True)
        t_mic.start()
        t_loop.start()

        count = 0
        try:
            while max_frames is None or count < max_frames:
                ev_mic = mic_q.get(timeout=10.0)
                if ev_mic is None:
                    break
                if isinstance(ev_mic, Exception):
                    raise ev_mic

                ev_loop = loop_q.get(timeout=10.0)
                if ev_loop is None:
                    break
                if isinstance(ev_loop, Exception):
                    raise ev_loop

                if isinstance(ev_mic, AudioFrame) and isinstance(ev_loop, AudioFrame):
                    self.feed_pair(ev_mic.samples, ev_loop.samples)
                    count += 1
                elif isinstance(ev_mic, AudioBusy):
                    self._segmenter.finish()
        finally:
            stop_reading.set()
            t_mic.join(timeout=1.5)
            t_loop.join(timeout=1.5)
            self._segmenter.finish()
        return list(self._sink.saved_files)

    def finish(self) -> list[Path]:
        self._segmenter.finish()
        return list(self._sink.saved_files)


class LoopbackPlaybackMonitor:
    """后台轻量监听系统回采电平，供 solo 模式判断电脑是否正在外放视频/音乐."""

    def __init__(
        self,
        source: AudioSource,
        *,
        rms_threshold: float = 200.0,
        hold_sec: float = 0.6,
        stop_event: threading.Event | None = None,
    ) -> None:
        self._source = source
        self._threshold = rms_threshold
        self._hold_sec = hold_sec
        self._stop_event = stop_event or threading.Event()
        self._last_active_mono = -1e9
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            for ev in self._source.events():
                if self._stop_event.is_set():
                    break
                if isinstance(ev, AudioFrame) and FrameSpeechDetector.rms(ev.samples) >= self._threshold:
                    self._last_active_mono = time.monotonic()
        except Exception as exc:  # noqa: BLE001
            logger.debug("系统外放监听结束：%s", exc)

    def is_active(self) -> bool:
        return (time.monotonic() - self._last_active_mono) <= self._hold_sec

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
