"""SQLite 状态机测试."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from core.state import TaskState, TaskStore, compute_md5


@pytest.fixture()
def store(tmp_path: Path) -> TaskStore:
    return TaskStore(tmp_path / "tasks.db")


@pytest.fixture()
def audio_file(tmp_path: Path) -> Path:
    path = tmp_path / "2026-01-01 10-00-00.wav"
    path.write_bytes(b"RIFF" + b"\x00" * 1000)
    return path


def test_enqueue_creates_pending(store: TaskStore, audio_file: Path) -> None:
    record = store.enqueue(audio_file)
    assert record is not None
    assert record.state is TaskState.PENDING
    assert record.attempts == 0


def test_enqueue_is_idempotent(store: TaskStore, audio_file: Path) -> None:
    first = store.enqueue(audio_file)
    second = store.enqueue(audio_file)
    assert first is not None
    assert second is None
    assert store.count_by_state()[TaskState.PENDING] == 1


def test_same_content_different_name_deduped(store: TaskStore, audio_file: Path) -> None:
    other = audio_file.with_name("renamed.wav")
    other.write_bytes(audio_file.read_bytes())
    assert store.enqueue(audio_file) is not None
    assert store.enqueue(other) is None


def test_claim_next_is_atomic(store: TaskStore, audio_file: Path) -> None:
    store.enqueue(audio_file)
    claimed = store.claim_next()
    assert claimed is not None
    assert claimed.state is TaskState.PROCESSING
    assert claimed.attempts == 1
    # 已无待处理任务
    assert store.claim_next() is None


def test_mark_done(store: TaskStore, audio_file: Path) -> None:
    store.enqueue(audio_file)
    claimed = store.claim_next()
    assert claimed is not None
    store.mark_done(
        claimed.id, duration_sec=42.5, transcript="hello", summary_path=Path("/tmp/x.md")
    )
    record = store.get(claimed.id)
    assert record is not None
    assert record.state is TaskState.DONE
    assert record.duration_sec == 42.5
    assert record.summary_path == Path("/tmp/x.md")


def test_mark_failed_and_retry(store: TaskStore, audio_file: Path) -> None:
    store.enqueue(audio_file)
    claimed = store.claim_next()
    assert claimed is not None
    store.mark_failed(claimed.id, "boom")
    failed = store.get(claimed.id)
    assert failed is not None
    assert failed.state is TaskState.FAILED
    assert failed.last_error == "boom"

    store.retry(claimed.id)
    retried = store.get(claimed.id)
    assert retried is not None
    assert retried.state is TaskState.PENDING


def test_recover_stale_processing(store: TaskStore, audio_file: Path) -> None:
    store.enqueue(audio_file)
    claimed = store.claim_next()
    assert claimed is not None
    # older_than_sec=0 应立刻恢复
    time.sleep(0.01)
    recovered = store.recover_stale(older_than_sec=0.0)
    assert recovered == 1
    record = store.get(claimed.id)
    assert record is not None
    assert record.state is TaskState.PENDING


def test_recover_stale_respects_threshold(store: TaskStore, audio_file: Path) -> None:
    store.enqueue(audio_file)
    store.claim_next()
    recovered = store.recover_stale(older_than_sec=3600.0)
    assert recovered == 0


def test_compute_md5_deterministic(tmp_path: Path) -> None:
    path = tmp_path / "x.bin"
    path.write_bytes(b"abc")
    assert compute_md5(path) == compute_md5(path)
    assert compute_md5(path) == "900150983cd24fb0d6963f7d28e17f72"


def test_list_recent_ordered(store: TaskStore, tmp_path: Path) -> None:
    for name in ("a.wav", "b.wav", "c.wav"):
        path = tmp_path / name
        path.write_bytes(name.encode())
        store.enqueue(path)
        time.sleep(0.01)
    recent = store.list_recent(limit=2)
    assert len(recent) == 2
    assert recent[0].source_path.name == "c.wav"
