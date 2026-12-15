"""ASR 与三态声纹模块测试（使用注入式模拟模型，无需下载权重）."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from core.asr_diarize import (
    SpeakerLabel,
    Utterance,
    average_embeddings,
    classify_speaker,
    cosine_similarity,
    format_timestamp,
    load_owner_voiceprint,
    load_voiceprint_gallery,
    match_speaker,
    register_owner_voiceprint,
    save_owner_voiceprint,
    strip_sensevoice_tags,
    transcribe_and_diarize,
)
from core.audio_utils import SpeechSegment, write_wav
from core.model_manager import ModelManager
from core.settings import AsrConfig, VadConfig


def _configs(tmp_path: Path) -> tuple[VadConfig, AsrConfig]:
    vad = VadConfig(
        threshold=0.5,
        min_silence_sec=0.5,
        min_speech_sec=0.25,
        padding_ms=250,
        max_chunk_sec=30,
    )
    asr = AsrConfig(
        device="cpu",
        asr_model="FunAudioLLM/SenseVoiceSmall",
        asr_use_vad=False,
        voiceprint_path=tmp_path / "owner.npy",
        voiceprint_threshold=0.72,
        voiceprint_unknown_floor=0.55,
        model_idle_unload_sec=300,
    )
    return vad, asr


def test_format_timestamp() -> None:
    assert format_timestamp(0) == "00:00"
    assert format_timestamp(65.2) == "01:05"
    assert format_timestamp(3661) == "01:01:01"


def test_strip_sensevoice_tags() -> None:
    raw = "<|zh|><|NEUTRAL|><|Speech|><|withitn|>今天 把阶段二  跑通了。"
    assert strip_sensevoice_tags(raw) == "今天 把阶段二 跑通了。"


def test_cosine_similarity_and_classify() -> None:
    v1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    v2 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    assert cosine_similarity(v1, v1) == pytest.approx(1.0)
    assert cosine_similarity(v1, v2) == pytest.approx(0.0)
    assert cosine_similarity(np.zeros(3), v1) == 0.0

    assert classify_speaker(0.85, threshold=0.72, unknown_floor=0.55) is SpeakerLabel.OWNER
    assert classify_speaker(0.65, threshold=0.72, unknown_floor=0.55) is SpeakerLabel.UNKNOWN
    assert classify_speaker(0.40, threshold=0.72, unknown_floor=0.55) is SpeakerLabel.OTHER
    assert classify_speaker(None, threshold=0.72, unknown_floor=0.55) is SpeakerLabel.UNKNOWN


def test_save_load_and_average_voiceprint(tmp_path: Path) -> None:
    vp_path = tmp_path / "models" / "owner.npy"
    assert load_owner_voiceprint(vp_path) is None

    e1 = np.array([1.0, 0.1, 0.0], dtype=np.float32)
    e2 = np.array([0.95, 0.05, 0.0], dtype=np.float32)
    mean_vec, consistency = average_embeddings([e1, e2])
    assert consistency > 0.99

    save_owner_voiceprint(vp_path, mean_vec)
    loaded = load_owner_voiceprint(vp_path)
    assert loaded is not None
    assert cosine_similarity(loaded, mean_vec) == pytest.approx(1.0, abs=1e-5)


def test_transcribe_and_diarize_three_state_labels(tmp_path: Path) -> None:
    vad_cfg, asr_cfg = _configs(tmp_path)
    # 构造 10 秒模拟 16kHz 音频：三段分别赋予不同幅值以区分模拟声纹
    sr = 16_000
    audio = np.zeros(10 * sr, dtype=np.float32)
    audio[1 * sr : 3 * sr] = 0.2  # 段 1：本人
    audio[4 * sr : 6 * sr] = 0.5  # 段 2：模糊区间
    audio[7 * sr : 9 * sr] = 0.8  # 段 3：他人
    wav_path = tmp_path / "sample.asr.wav"
    write_wav(wav_path, audio, sample_rate=sr)

    owner_vec = np.array([1.0, 0.0], dtype=np.float32)
    save_owner_voiceprint(asr_cfg.voiceprint_path, owner_vec)

    texts = iter(
        [
            "<|zh|><|NEUTRAL|>第一句是我说的。",
            "<|zh|><|NEUTRAL|>第二句不太确定。",
            "<|zh|><|NEUTRAL|>第三句是别人说的。",
        ]
    )

    def fake_vad(_audio: np.ndarray, _sr: int) -> list[SpeechSegment]:
        return [
            SpeechSegment(1.0, 3.0),
            SpeechSegment(4.0, 6.0),
            SpeechSegment(7.0, 9.0),
        ]

    def fake_speaker(chunk: np.ndarray) -> np.ndarray:
        peak = float(np.max(np.abs(chunk)))
        if peak < 0.35:
            return np.array([0.99, 0.14], dtype=np.float32)  # sim ≈ 0.99 -> [我]
        if peak < 0.65:
            return np.array([0.65, 0.76], dtype=np.float32)  # sim ≈ 0.65 -> [UNKNOWN]
        return np.array([0.10, 0.99], dtype=np.float32)  # sim ≈ 0.10 -> [他人]

    manager = ModelManager(
        asr_cfg,
        vad_factory=lambda _d: (fake_vad, "callable"),
        asr_factory=lambda _m, _d: (lambda _c: next(texts), "callable"),
        speaker_factory=lambda _d: (fake_speaker, "callable"),
    )

    res = transcribe_and_diarize(
        wav_path, vad_config=vad_cfg, asr_config=asr_cfg, manager=manager
    )
    assert res.voiceprint_enabled is True
    assert len(res.utterances) == 3
    assert [u.speaker for u in res.utterances] == [
        SpeakerLabel.OWNER,
        SpeakerLabel.UNKNOWN,
        SpeakerLabel.OTHER,
    ]
    transcript = res.to_transcript()
    assert "[我] 第一句是我说的。" in transcript
    assert "[UNKNOWN] 第二句不太确定。" in transcript
    assert "[他人] 第三句是别人说的。" in transcript


def test_transcribe_without_voiceprint_marks_unknown(tmp_path: Path) -> None:
    vad_cfg, asr_cfg = _configs(tmp_path)
    wav_path = tmp_path / "no_vp.wav"
    write_wav(wav_path, np.ones(16_000 * 3, dtype=np.float32) * 0.1, sample_rate=16_000)

    manager = ModelManager(
        asr_cfg,
        vad_factory=lambda _d: (lambda _a, _sr: [SpeechSegment(0.5, 2.5)], "callable"),
        asr_factory=lambda _m, _d: (lambda _c: "你好世界", "callable"),
    )
    res = transcribe_and_diarize(
        wav_path, vad_config=vad_cfg, asr_config=asr_cfg, manager=manager
    )
    assert res.voiceprint_enabled is False
    assert len(res.utterances) == 1
    assert res.utterances[0].speaker is SpeakerLabel.UNKNOWN
    assert res.utterances[0].text == "你好世界"


def test_register_owner_voiceprint(tmp_path: Path) -> None:
    vad_cfg, asr_cfg = _configs(tmp_path)
    wav_path = tmp_path / "owner_sample.wav"
    write_wav(wav_path, np.ones(16_000 * 5, dtype=np.float32) * 0.1, sample_rate=16_000)

    manager = ModelManager(
        asr_cfg,
        vad_factory=lambda _d: (
            lambda _a, _sr: [SpeechSegment(0.2, 2.0), SpeechSegment(2.6, 4.5)],
            "callable",
        ),
        speaker_factory=lambda _d: (
            lambda _c: np.array([0.8, 0.6, 0.0], dtype=np.float32),
            "callable",
        ),
    )
    saved, count, consistency = register_owner_voiceprint(
        [wav_path],
        vad_config=vad_cfg,
        asr_config=asr_cfg,
        manager=manager,
    )
    assert saved == asr_cfg.voiceprint_path
    assert saved.is_file()
    assert count == 2
    assert consistency == pytest.approx(1.0, abs=1e-5)


def test_utterance_format_line() -> None:
    u = Utterance(start_sec=83.0, end_sec=86.0, text="测试一下", speaker=SpeakerLabel.OWNER)
    assert u.format_line() == "[01:23] [我] 测试一下"
    u_friend = Utterance(start_sec=5.0, end_sec=8.0, text="周末去吃饭", speaker="老王")
    assert u_friend.format_line() == "[00:05] [老王] 周末去吃饭"


def test_multi_speaker_voiceprint_gallery(tmp_path: Path) -> None:
    vad_cfg, asr_cfg = _configs(tmp_path)
    save_owner_voiceprint(asr_cfg.voiceprint_path, np.array([1.0, 0.0, 0.0], dtype=np.float32))

    # 注册一个熟人声纹到 models/voiceprints/老王.npy
    friend_wav = tmp_path / "wang.wav"
    write_wav(friend_wav, np.ones(16_000 * 3, dtype=np.float32) * 0.1, sample_rate=16_000)
    manager = ModelManager(
        asr_cfg,
        vad_factory=lambda _d: (lambda _a, _sr: [SpeechSegment(0.2, 2.5)], "callable"),
        speaker_factory=lambda _d: (
            lambda _c: np.array([0.0, 1.0, 0.0], dtype=np.float32),
            "callable",
        ),
    )
    saved, count, _ = register_owner_voiceprint(
        [friend_wav],
        vad_config=vad_cfg,
        asr_config=asr_cfg,
        speaker_name="老王",
        manager=manager,
    )
    assert saved.name == "老王.npy"
    assert count == 1

    gallery = load_voiceprint_gallery(asr_cfg.voiceprint_path)
    assert set(gallery.keys()) == {"我", "老王"}

    spk1, _ = match_speaker(
        np.array([0.99, 0.05, 0.0], dtype=np.float32),
        gallery,
        threshold=0.72,
        unknown_floor=0.55,
    )
    spk2, _ = match_speaker(
        np.array([0.05, 0.99, 0.0], dtype=np.float32),
        gallery,
        threshold=0.72,
        unknown_floor=0.55,
    )
    spk3, _ = match_speaker(
        np.array([0.0, 0.0, 1.0], dtype=np.float32),
        gallery,
        threshold=0.72,
        unknown_floor=0.55,
    )
    assert spk1 is SpeakerLabel.OWNER
    assert spk2 == "老王"
    assert spk3 is SpeakerLabel.OTHER


def test_incremental_voiceprint_merge_and_ignored_speakers(tmp_path: Path) -> None:
    from core.asr_diarize import DiarizeResult

    vad_cfg, asr_cfg = _configs(tmp_path)
    wav1 = tmp_path / "s1.wav"
    wav2 = tmp_path / "s2.wav"
    write_wav(wav1, np.ones(16_000 * 2, dtype=np.float32) * 0.1, sample_rate=16_000)
    write_wav(wav2, np.ones(16_000 * 2, dtype=np.float32) * 0.1, sample_rate=16_000)

    # 首次注册 [1, 0, 0]
    m1 = ModelManager(
        asr_cfg,
        vad_factory=lambda _d: (lambda _a, _sr: [SpeechSegment(0.2, 1.8)], "callable"),
        speaker_factory=lambda _d: (lambda _c: np.array([1.0, 0.0, 0.0], dtype=np.float32), "callable"),
    )
    saved1, cnt1, _ = register_owner_voiceprint(
        [wav1], vad_config=vad_cfg, asr_config=asr_cfg, speaker_name="曹昕宇", manager=m1
    )
    assert cnt1 == 1

    # 增量融合 [0, 1, 0] -> 均值应接近 [0.707, 0.707, 0]
    m2 = ModelManager(
        asr_cfg,
        vad_factory=lambda _d: (lambda _a, _sr: [SpeechSegment(0.2, 1.8)], "callable"),
        speaker_factory=lambda _d: (lambda _c: np.array([0.0, 1.0, 0.0], dtype=np.float32), "callable"),
    )
    saved2, cnt2, _ = register_owner_voiceprint(
        [wav2],
        vad_config=vad_cfg,
        asr_config=asr_cfg,
        speaker_name="曹昕宇",
        manager=m2,
        merge_existing=True,
    )
    assert saved2 == saved1
    assert cnt2 == 2
    merged_vec = load_owner_voiceprint(saved2)
    assert merged_vec is not None
    assert merged_vec[0] == pytest.approx(merged_vec[1], abs=1e-4)

    # ignored_speakers 应过滤掉公交报站等环境广播
    dr = DiarizeResult(
        utterances=[
            Utterance(0.0, 2.0, "欢迎乘坐公交车", "公交中文报站", 0.9),
            Utterance(3.0, 5.0, "今天中午吃什么", SpeakerLabel.OWNER, 0.88),
        ],
        duration_sec=5.0,
        voiceprint_enabled=True,
    )
    filtered = dr.to_transcript(ignored_speakers=["公交中文报站"])
    assert "公交车" not in filtered
    assert "今天中午吃什么" in filtered
