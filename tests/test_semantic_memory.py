"""本地单文件 SQLite 语义向量与混合检索（FTS5 + RRF）单元测试."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from core.embeddings import EmbeddingConfig, LocalEmbedder, blob_to_vector, vector_to_blob
from core.memory import MemoryStore


def _toy_embed(text: str) -> np.ndarray:
    """确定性模拟中英文语义向量：
    - 维度 0: 工作/职业/离职/换工作
    - 维度 1: 饮食/午饭/点菜/火锅
    - 维度 2: 编程/APP/录音/声纹
    """
    vec = np.array([0.05, 0.05, 0.05], dtype=np.float32)
    if any(k in text for k in ("离职", "换工作", "升职", "公司电脑", "跳槽")):
        vec[0] += 1.0
    if any(k in text for k in ("午饭", "点菜", "吃饭", "火锅", "酱香")):
        vec[1] += 1.0
    if any(k in text for k in ("APP", "录音", "声纹", "代码")):
        vec[2] += 1.0
    return vec


def test_vector_blob_roundtrip() -> None:
    raw = np.array([3.0, 4.0, 0.0], dtype=np.float32)
    blob = vector_to_blob(raw)
    restored = blob_to_vector(blob)
    assert restored.shape == (3,)
    assert np.linalg.norm(restored) == pytest.approx(1.0, abs=1e-5)
    assert restored[0] == pytest.approx(0.6, abs=1e-5)


def test_semantic_and_hybrid_search(tmp_path: Path) -> None:
    embedder = LocalEmbedder(EmbeddingConfig(provider="local"), embed_fn=_toy_embed)
    store = MemoryStore(tmp_path / "memory.db", embedder=embedder, min_semantic_score=0.5)

    p1 = tmp_path / "m1.md"
    p2 = tmp_path / "m2.md"
    p1.write_text("m1", encoding="utf-8")
    p2.write_text("m2", encoding="utf-8")

    store.upsert_memory(
        recorded_date="2026-12-11",
        source_name="mic006.wav",
        scene="social",
        duration_sec=300.0,
        speakers=["我本人", "曹昕宇"],
        bookmarks=[],
        summary="聊到离职时间和公司电脑归还",
        transcript="他说昨天问我什么时候离职",
        markdown_path=p1,
    )
    store.upsert_memory(
        recorded_date="2026-12-11",
        source_name="mic007.wav",
        scene="social",
        duration_sec=200.0,
        speakers=["我本人", "曹昕宇"],
        bookmarks=[],
        summary="中午点菜吃酱香口味",
        transcript="感觉我要吃酱香的",
        markdown_path=p2,
    )

    # 1. 纯语义召回：原文中完全没有“换工作”三字，但语义向量应召回离职记录
    hits = store.search("换工作")
    assert len(hits) >= 1
    assert hits[0].source_name == "mic006.wav"

    # 2. 语义 + 场景/说话人过滤
    lunch_hits = store.search("火锅", speaker="曹昕宇", scene="social")
    assert len(lunch_hits) >= 1
    assert lunch_hits[0].source_name == "mic007.wav"

    # 3. 重建索引幂等
    reindexed = store.reindex_embeddings()
    assert reindexed == 2


def test_hybrid_search_falls_back_gracefully_on_embedder_error(tmp_path: Path) -> None:
    def failing_embed(_text: str) -> np.ndarray:
        raise RuntimeError("模拟模型不可用")

    embedder = LocalEmbedder(EmbeddingConfig(provider="local"), embed_fn=failing_embed)
    store = MemoryStore(tmp_path / "memory.db", embedder=embedder)

    p1 = tmp_path / "m1.md"
    p1.write_text("m1", encoding="utf-8")
    store.upsert_memory(
        recorded_date="2026-12-11",
        source_name="mic008.wav",
        scene="meeting",
        duration_sec=60.0,
        speakers=["我本人"],
        bookmarks=[],
        summary="讨论实验室项目进展",
        transcript="昨天去看那个实验室",
        markdown_path=p1,
    )

    # 即使向量模型报错，也必须无缝降级为 FTS5 关键词召回
    hits = store.search("实验室")
    assert len(hits) == 1
    assert hits[0].source_name == "mic008.wav"
