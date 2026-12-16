"""M1 确定性查询解析器与多源记忆契约测试."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from core.memory import MemoryStore
from core.memory_sources import MemoryHit, MemorySourceRegistry, VoiceMemorySource
from core.query_parser import ParsedQuery, parse_query


def test_parse_relative_weekdays_and_speaker() -> None:
    # 2026-12-16 是周三；上周五应为 2026-12-11
    today = date(2026, 12, 16)
    parsed = parse_query("上周五和老王聊的方案", today=today, known_speakers=["我", "老王"])
    assert parsed.date_from == "2026-12-11"
    assert parsed.date_to == "2026-12-11"
    assert parsed.speaker == "老王"
    assert parsed.speaker_from_known is True
    assert parsed.clean_query == "方案"


def test_parse_recent_days_and_explicit_scene() -> None:
    today = date(2026, 12, 16)
    parsed = parse_query("最近3天 仅看深度讨论 架构", today=today)
    assert parsed.date_from == "2026-12-14"
    assert parsed.date_to == "2026-12-16"
    assert parsed.scene == "meeting"
    assert parsed.clean_query == "架构"


def test_parse_month_bounds_and_yesterday() -> None:
    today = date(2026, 12, 16)
    p1 = parse_query("昨天 火锅", today=today)
    assert p1.date_from == "2026-12-15"
    assert p1.date_to == "2026-12-15"
    assert p1.clean_query == "火锅"

    p2 = parse_query("上个月", today=today)
    assert p2.date_from == "2026-11-01"
    assert p2.date_to == "2026-11-30"
    assert p2.clean_query == ""

    # 泛称不误判为具体说话人；已知说话人前置的“和”字不残留
    p_generic = parse_query("昨天和朋友吃饭", today=today, known_speakers=["老王"])
    assert p_generic.speaker is None
    assert "朋友" in p_generic.clean_query and "吃饭" in p_generic.clean_query

    p_dangling = parse_query("上周五和老王", today=today, known_speakers=["老王"])
    assert p_dangling.speaker == "老王"
    assert p_dangling.clean_query == ""


def test_memory_store_uses_deterministic_filters_and_explicit_overrides(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "memory.db")
    store.upsert_memory(
        recorded_date="2026-12-11",
        source_name="sync.wav",
        scene="meeting",
        duration_sec=300.0,
        speakers=["我", "老王"],
        bookmarks=[],
        summary="和老王确定了语音记忆库技术方案。",
        transcript="[00:10] [老王] 这个方案不错。",
        markdown_path=tmp_path / "vault" / "sync.md",
        created_at=1797000000.0,
    )
    store.upsert_memory(
        recorded_date="2026-12-10",
        source_name="other.wav",
        scene="meeting",
        duration_sec=120.0,
        speakers=["我", "张三"],
        bookmarks=[],
        summary="和张三讨论旧方案。",
        transcript="[00:10] [张三] 旧方案。",
        markdown_path=tmp_path / "vault" / "other.md",
        created_at=1796900000.0,
    )

    hits, parsed = store.search_with_parsed("2026-12-11和老王聊的方案")
    assert parsed.date_from == "2026-12-11"
    assert parsed.speaker == "老王"
    assert len(hits) == 1
    assert hits[0].source_name == "sync.wav"

    # 显式参数覆盖解析结果
    hits_override = store.search("2026-12-11和老王聊的方案", date="2026-12-10", speaker="张三")
    assert len(hits_override) == 1
    assert hits_override[0].source_name == "other.wav"


def test_memory_source_registry_extensibility(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "memory.db")
    store.upsert_memory(
        recorded_date="2026-12-11",
        source_name="voice.wav",
        scene="monologue",
        duration_sec=60.0,
        speakers=["我"],
        bookmarks=[],
        summary="思考多源记忆架构。",
        transcript="[00:01] [我] 思考多源记忆架构。",
        markdown_path=tmp_path / "vault" / "voice.md",
    )

    class _DummyObsidianSource:
        source_type = "obsidian_note"

        def search(self, parsed: ParsedQuery, *, limit: int = 10) -> list[MemoryHit]:
            return [
                MemoryHit(
                    source_type=self.source_type,
                    title="架构笔记.md",
                    date="2026-12-11",
                    snippet=f"匹配 {parsed.clean_query}",
                    uri="notes/arch.md",
                    score=0.9,
                )
            ][:limit]

    registry = MemorySourceRegistry([VoiceMemorySource(store), _DummyObsidianSource()])
    assert registry.source_types == ["voice", "obsidian_note"]
    _, hits = registry.search("架构")
    assert {h.source_type for h in hits} == {"voice", "obsidian_note"}
