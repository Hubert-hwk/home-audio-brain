"""测试滑窗声纹变点检测（SCD）、能量谷吸附与无声纹缓存."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from core.asr_diarize import (
    _window_rms_db,
    find_speaker_change_points,
    snap_to_energy_valley,
    split_segment_by_speaker,
    transcribe_and_diarize,
)
from core.audio_utils import SpeechSegment
from core.settings import AsrConfig, ConfigError, VadConfig, load_config


def _unit(idx: int, dim: int = 16) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    v[idx] = 1.0
    return v


def test_find_change_points_detects_two_speaker_transition() -> None:
    times = [0.9, 1.65, 2.4, 3.15, 3.9, 4.65]
    embs = [_unit(0), _unit(0), _unit(0), _unit(1), _unit(1), _unit(1)]
    cuts = find_speaker_change_points(
        times,
        embs,
        threshold=0.55,
        min_subseg_sec=1.2,
        total_duration_sec=5.8,
    )
    assert len(cuts) == 1
    assert 2.4 < cuts[0] < 3.15


def test_find_change_points_suppresses_same_speaker_labels() -> None:
    times = [0.9, 1.65, 2.4, 3.15, 3.9, 4.65]
    # 即使向量因笑声瞬时正交，两侧标签均为高置信度同一人时应抑制切分
    embs = [_unit(0), _unit(0), _unit(2), _unit(1), _unit(1), _unit(1)]
    labels = ["我", "我", "我", "我", "我", "我"]
    cuts = find_speaker_change_points(
        times,
        embs,
        window_labels=labels,
        threshold=0.55,
        min_subseg_sec=1.2,
        total_duration_sec=5.8,
    )
    assert cuts == []


def test_find_change_points_boosts_borderline_different_known_speakers() -> None:
    v_a = _unit(0)
    # 构造相似度约 0.60 的向量（高于默认 0.55，但处于 edge_boost 0.63 内）
    v_b = np.zeros(16, dtype=np.float32)
    v_b[0] = 0.60
    v_b[1] = 0.80
    times = [0.9, 1.65, 2.4, 3.15]
    embs = [v_a, v_a, v_b, v_b]
    labels = ["我", "我", "姚鹏飞", "姚鹏飞"]
    cuts = find_speaker_change_points(
        times,
        embs,
        window_labels=labels,
        threshold=0.55,
        min_subseg_sec=1.2,
        total_duration_sec=4.2,
    )
    assert len(cuts) == 1


def test_find_change_points_ignores_single_frame_spike_via_consensus() -> None:
    times = [0.9, 1.65, 2.4, 3.15, 3.9, 4.65]
    # 仅第 3 帧混入笑声/噪音，其余全是同一人 -> 双侧 2 窗均值仍应保持高相似
    embs = [_unit(0), _unit(0), _unit(1), _unit(0), _unit(0), _unit(0)]
    cuts = find_speaker_change_points(
        times,
        embs,
        threshold=0.55,
        min_subseg_sec=1.2,
        total_duration_sec=5.8,
    )
    assert cuts == []


def test_snap_to_energy_valley_hits_quiet_gap() -> None:
    sr = 16_000
    t = np.arange(sr * 4, dtype=np.float32) / sr
    audio = 0.4 * np.sin(2 * np.pi * 220 * t)
    # 在 2.10s ~ 2.22s 制造明确静音谷
    audio[int(2.10 * sr) : int(2.22 * sr)] = 0.0
    snapped = snap_to_energy_valley(audio, 2.0, sample_rate=sr, search_radius_sec=0.35)
    assert 2.09 <= snapped <= 2.23


def test_silent_segment_and_short_segment_are_not_split() -> None:
    sr = 16_000
    asr_cfg = AsrConfig(
        device="cpu",
        asr_model="dummy",
        asr_use_vad=False,
        voiceprint_path=Path("missing.npy"),
        voiceprint_threshold=0.72,
        voiceprint_unknown_floor=0.55,
        model_idle_unload_sec=60,
        speaker_split_enabled=True,
        speaker_split_min_sec=5.0,
    )

    class _BoomManager:
        def get_speaker(self):
            raise AssertionError("静音或短段不应调用 CAM++")

    # 静音长段：被 RMS 门控过滤
    silent = np.zeros(sr * 8, dtype=np.float32)
    assert _window_rms_db(silent) < -45.0
    res_silent = split_segment_by_speaker(
        silent,
        SpeechSegment(0.0, 8.0),
        sample_rate=sr,
        asr_config=asr_cfg,
        gallery={},
        manager=_BoomManager(),  # type: ignore[arg-type]
    )
    assert len(res_silent) == 1

    # 短段：低于 speaker_split_min_sec
    short = 0.3 * np.ones(sr * 3, dtype=np.float32)
    res_short = split_segment_by_speaker(
        short,
        SpeechSegment(0.0, 3.0),
        sample_rate=sr,
        asr_config=asr_cfg,
        gallery={},
        manager=_BoomManager(),  # type: ignore[arg-type]
    )
    assert len(res_short) == 1


def test_invalid_scd_settings_rejected(monkeypatch) -> None:
    monkeypatch.setenv("SPEAKER_SPLIT_THRESHOLD", "1.2")
    with pytest.raises(ConfigError):
        load_config()

    monkeypatch.setenv("SPEAKER_SPLIT_THRESHOLD", "0.55")
    monkeypatch.setenv("SPEAKER_SPLIT_WINDOW_SEC", "0")
    with pytest.raises(ConfigError):
        load_config()


def test_transcribe_and_diarize_splits_and_caches_without_gallery(tmp_path: Path) -> None:
    import soundfile as sf

    sr = 16_000
    duration = 6.0
    t = np.arange(int(sr * duration), dtype=np.float32) / sr
    # 前半段 220Hz，后半段 440Hz，中间 3.0s 留静音谷
    audio = np.where(t < 3.0, 0.3 * np.sin(2 * np.pi * 220 * t), 0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    audio[int(2.95 * sr) : int(3.05 * sr)] = 0.0
    wav_path = tmp_path / "pair.wav"
    sf.write(str(wav_path), audio, sr)

    class _FakeManager:
        def get_vad(self):
            return (lambda a, s: [SpeechSegment(0.0, 6.0)]), "callable"

        def get_asr(self):
            def _asr(chunk: np.ndarray, language: str = "auto") -> str:
                # np.abs(np.diff(np.sign)) 每次过零为 2：220Hz≈0.055，440Hz≈0.11
                zc = float(np.mean(np.abs(np.diff(np.sign(chunk)))))
                return "前半句" if zc < 0.08 else "后半句"

            return _asr, "callable"

        def get_speaker(self):
            def _spk(chunk: np.ndarray) -> np.ndarray:
                zc = float(np.mean(np.abs(np.diff(np.sign(chunk)))))
                return _unit(0) if zc < 0.08 else _unit(1)

            return _spk, "callable"

        def unload(self) -> None:
            pass

    vad_cfg = VadConfig(threshold=0.5, min_silence_sec=0.5, min_speech_sec=0.25, padding_ms=250, max_chunk_sec=30)
    asr_cfg = AsrConfig(
        device="cpu",
        asr_model="dummy",
        asr_use_vad=False,
        voiceprint_path=tmp_path / "no_owner.npy",
        voiceprint_threshold=0.72,
        voiceprint_unknown_floor=0.55,
        model_idle_unload_sec=60,
        speaker_split_enabled=True,
        speaker_split_min_sec=5.0,
        speaker_split_window_sec=1.6,
        speaker_split_hop_sec=0.6,
        speaker_split_threshold=0.55,
        speaker_split_min_subseg_sec=1.2,
        cache_embeddings_without_gallery=True,
    )
    res = transcribe_and_diarize(
        wav_path,
        vad_config=vad_cfg,
        asr_config=asr_cfg,
        manager=_FakeManager(),  # type: ignore[arg-type]
    )
    assert res.voiceprint_enabled is False
    assert len(res.utterances) == 2
    assert res.utterances[0].text == "前半句"
    assert res.utterances[1].text == "后半句"
    assert res.utterances[0].embedding is not None
    assert res.utterances[1].embedding is not None


def test_find_change_points_consensus_gallery_suppresses_single_noisy_window() -> None:
    v_me = _unit(0)
    # 模拟单窗抖动（与 v_me 相似度仅 0.45，单窗会落入 OTHER/UNKNOWN），但左右 2 窗均值仍高置信度属于「我」
    v_noisy = np.zeros(16, dtype=np.float32)
    v_noisy[0] = 0.45
    v_noisy[2] = float(np.sqrt(1.0 - 0.45 * 0.45))

    times = [0.9, 1.65, 2.4, 3.15, 3.9, 4.65]
    embs = [v_me, v_me, v_noisy, v_me, v_me, v_me]
    cuts = find_speaker_change_points(
        times,
        embs,
        gallery={"我": v_me},
        voiceprint_threshold=0.72,
        voiceprint_unknown_floor=0.55,
        threshold=0.80,
        min_subseg_sec=1.2,
        total_duration_sec=5.8,
    )
    assert cuts == []

