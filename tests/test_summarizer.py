"""提炼与路由测试（不依赖真实 LLM）."""

from __future__ import annotations

from pathlib import Path

from core.settings import LlmConfig, PathsConfig
from core.summarizer import (
    SummaryResult,
    _safe_filename,
    _split_text,
    build_markdown_file,
    detect_private,
    route_provider,
)


def _llm_config(**overrides) -> LlmConfig:
    defaults = {
        "provider": "cloud",
        "cloud_base_url": "https://api.example.com/v1",
        "cloud_api_key": "sk-test",
        "cloud_model": "deepseek-chat",
        "ollama_base_url": "http://127.0.0.1:11434",
        "ollama_model": "qwen2.5:7b",
        "private_keywords": ["私密", "confidential"],
        "map_chunk_chars": 8000,
    }
    defaults.update(overrides)
    return LlmConfig(**defaults)


def test_detect_private_hit() -> None:
    assert detect_private("这是一段私密对话", ["私密"]) == "私密"


def test_detect_private_case_insensitive() -> None:
    assert detect_private("This is CONFIDENTIAL info", ["confidential"]) == "confidential"


def test_detect_private_miss() -> None:
    assert detect_private("今天天气不错", ["私密"]) is None


def test_detect_private_empty_keywords() -> None:
    assert detect_private("anything", []) is None


def test_route_cloud_by_default() -> None:
    provider, hit = route_provider(_llm_config(), "普通会议内容")
    assert provider == "cloud"
    assert hit is None


def test_route_local_on_private_keyword() -> None:
    provider, hit = route_provider(_llm_config(), "这段是私密内容")
    assert provider == "local"
    assert hit == "私密"


def test_route_local_when_configured() -> None:
    provider, hit = route_provider(_llm_config(provider="local"), "普通内容")
    assert provider == "local"
    assert hit is None


def test_split_text_short() -> None:
    assert _split_text("abc", 100) == ["abc"]


def test_split_text_long_respects_chunks() -> None:
    text = "\n".join(f"段落{i}内容" for i in range(500))
    chunks = _split_text(text, 200)
    assert len(chunks) > 1
    assert all(len(chunk) <= 260 for chunk in chunks)
    # 内容不丢失
    assert sum(len(chunk) for chunk in chunks) >= len(text) - len(chunks)


def test_safe_filename_removes_illegal_chars() -> None:
    assert _safe_filename('a:b*c?d"e<f>g|h') == "a-b-c-d-e-f-g-h"


def test_safe_filename_empty_fallback() -> None:
    assert _safe_filename("   ") == "untitled"


def test_safe_filename_truncates() -> None:
    assert len(_safe_filename("x" * 200)) == 60


def test_build_markdown_file(tmp_path: Path) -> None:
    paths = PathsConfig(
        inbox=tmp_path / "inbox",
        archive=tmp_path / "archive",
        vault=tmp_path / "vault",
        db=tmp_path / "db.sqlite",
        models=tmp_path / "models",
    )
    result = SummaryResult(
        markdown="## 核心共识\n- 结论一",
        provider="cloud",
        model="deepseek-chat",
        private_triggered=False,
    )
    out = build_markdown_file(
        result,
        transcript="这是原始转写",
        source_name="meeting.wav",
        duration_sec=123.4,
        paths=paths,
    )
    assert out.exists()
    text = out.read_text(encoding="utf-8")
    assert text.startswith("---")
    assert "provider: cloud" in text
    assert "duration_sec: 123.4" in text
    assert "audio_source: meeting.wav" in text
    assert "## 核心共识" in text
    assert "这是原始转写" in text
    assert "tags:" in text
