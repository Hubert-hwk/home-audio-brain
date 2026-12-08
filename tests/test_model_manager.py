"""模型懒加载与闲置卸载测试（纯 CPU，无权重依赖）."""

from __future__ import annotations

from pathlib import Path

from core.model_manager import ModelManager
from core.settings import AsrConfig


def _asr_config(tmp_path: Path, *, idle_sec: int = 300) -> AsrConfig:
    return AsrConfig(
        device="cpu",
        asr_model="FunAudioLLM/SenseVoiceSmall",
        asr_use_vad=False,
        voiceprint_path=tmp_path / "owner.npy",
        voiceprint_threshold=0.72,
        voiceprint_unknown_floor=0.55,
        model_idle_unload_sec=idle_sec,
    )


def test_lazy_load_and_cache(tmp_path: Path) -> None:
    calls = {"vad": 0, "asr": 0, "speaker": 0}

    def vad_factory(device: str):
        calls["vad"] += 1
        return f"vad@{device}", "callable"

    def asr_factory(model: str, device: str):
        calls["asr"] += 1
        return f"asr:{model}@{device}", "callable"

    def spk_factory(device: str):
        calls["speaker"] += 1
        return f"spk@{device}", "callable"

    mm = ModelManager(
        _asr_config(tmp_path),
        vad_factory=vad_factory,
        asr_factory=asr_factory,
        speaker_factory=spk_factory,
    )
    assert mm.loaded_models == ()

    m1, b1 = mm.get_vad()
    m2, _ = mm.get_vad()
    assert m1 == m2 == "vad@cpu"
    assert b1 == "callable"
    assert calls["vad"] == 1
    assert calls["asr"] == 0

    mm.get_asr()
    mm.get_speaker()
    assert set(mm.loaded_models) == {"vad", "asr", "speaker"}


def test_manual_unload_and_context_manager(tmp_path: Path) -> None:
    mm = ModelManager(
        _asr_config(tmp_path),
        vad_factory=lambda _d: (object(), "callable"),
        asr_factory=lambda _m, _d: (object(), "callable"),
    )
    with mm:
        mm.get_vad()
        mm.get_asr()
        removed = mm.unload("vad")
        assert removed == ["vad"]
        assert mm.loaded_models == ("asr",)
    assert mm.loaded_models == ()


def test_idle_unload_respects_clock(tmp_path: Path) -> None:
    now = [100.0]
    mm = ModelManager(
        _asr_config(tmp_path, idle_sec=60),
        vad_factory=lambda _d: ("vad", "callable"),
        asr_factory=lambda _m, _d: ("asr", "callable"),
        clock=lambda: now[0],
    )
    mm.get_vad()
    now[0] = 130.0
    mm.get_asr()

    # 150s 时两者均未满 60s
    now[0] = 150.0
    assert mm.unload_if_idle() == []

    # 165s 时仅 vad 超过 60s
    now[0] = 165.0
    assert mm.unload_if_idle() == ["vad"]
    assert mm.loaded_models == ("asr",)

    # 200s 时 asr 也超时释放
    now[0] = 200.0
    assert mm.unload_if_idle() == ["asr"]
    assert mm.loaded_models == ()
