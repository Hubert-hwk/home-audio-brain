"""配置加载测试."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from core.settings import ConfigError, load_config, resolve_device


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """清掉可能干扰的环境变量."""
    for key in list(os.environ):
        if key.isupper() and key.replace("_", "").isalnum():
            monkeypatch.delenv(key, raising=False)


def test_load_defaults(tmp_path: Path) -> None:
    config = load_config(tmp_path / "nonexistent.env")
    assert config.storage.archive_format == "opus"
    assert config.audio.loudness_mode == "loudnorm"
    assert config.vad.padding_ms == 250
    assert config.asr.voiceprint_threshold == 0.72
    assert config.llm.provider == "cloud"
    assert config.notify.channel == "none"


def test_paths_resolve_relative_to_project_root() -> None:
    config = load_config("/nonexistent/.env")
    assert config.paths.inbox.is_absolute()
    assert config.paths.inbox.name == "inbox"


def test_env_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ARCHIVE_FORMAT", "flac")
    monkeypatch.setenv("HIGHPASS_HZ", "120")
    monkeypatch.setenv("VAD_PADDING_MS", "400")
    config = load_config(tmp_path / "none.env")
    assert config.storage.archive_format == "flac"
    assert config.audio.highpass_hz == 120
    assert config.vad.padding_ms == 400


def test_invalid_choice_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ARCHIVE_FORMAT", "mp3")
    with pytest.raises(ConfigError, match="ARCHIVE_FORMAT"):
        load_config(tmp_path / "none.env")


def test_invalid_int_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HIGHPASS_HZ", "abc")
    with pytest.raises(ConfigError, match="HIGHPASS_HZ"):
        load_config(tmp_path / "none.env")


def test_voiceprint_threshold_order_validated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VOICEPRINT_THRESHOLD", "0.5")
    monkeypatch.setenv("VOICEPRINT_UNKNOWN_FLOOR", "0.8")
    with pytest.raises(ConfigError, match="声纹阈值"):
        load_config(tmp_path / "none.env")


def test_private_keywords_parsed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PRIVATE_KEYWORDS", "私密, 机密 ,confidential")
    config = load_config(tmp_path / "none.env")
    assert config.llm.private_keywords == ["私密", "机密", "confidential"]


def test_resolve_device_cpu_fallback() -> None:
    # 显式指定时原样返回
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("cuda:0") == "cuda:0"
    # auto 在无 CUDA 环境下应回落 cpu
    assert resolve_device("auto") in {"cpu", "cuda:0"}
