"""InboxWatcher 扫描去重与变更重入队测试."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock

from core.watcher import InboxWatcher


def _make_watcher(inbox: Path) -> tuple[InboxWatcher, MagicMock]:
    config = MagicMock()
    config.paths.inbox = inbox
    store = MagicMock()
    store.enqueue.return_value = None
    return InboxWatcher(config, store), store


def test_unchanged_file_is_not_reenqueued(tmp_path: Path) -> None:
    audio = tmp_path / "sample.wav"
    audio.write_bytes(b"RIFF" + b"\x00" * 64)

    watcher, store = _make_watcher(tmp_path)
    watcher.scan_once()  # 首次发现，等待稳定性确认
    watcher.scan_once()  # 稳定后入队（即便返回 None 表示已存在）
    assert store.enqueue.call_count == 1

    for _ in range(5):
        watcher.scan_once()
    assert store.enqueue.call_count == 1


def test_modified_file_is_reenqueued_once(tmp_path: Path) -> None:
    audio = tmp_path / "sample.wav"
    audio.write_bytes(b"v1")

    watcher, store = _make_watcher(tmp_path)
    watcher.scan_once()
    watcher.scan_once()
    assert store.enqueue.call_count == 1

    # 同大小但更新 mtime 也应重新检测并入队一次
    audio.write_bytes(b"v2")
    stat = audio.stat()
    os.utime(audio, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))

    watcher.scan_once()
    watcher.scan_once()
    assert store.enqueue.call_count == 2

    watcher.scan_once()
    watcher.scan_once()
    assert store.enqueue.call_count == 2


def test_removed_and_recreated_file_is_reenqueued(tmp_path: Path) -> None:
    audio = tmp_path / "sample.wav"
    audio.write_bytes(b"audio-1")

    watcher, store = _make_watcher(tmp_path)
    watcher.scan_once()
    watcher.scan_once()
    assert store.enqueue.call_count == 1

    audio.unlink()
    watcher.scan_once()

    audio.write_bytes(b"audio-2")
    watcher.scan_once()
    watcher.scan_once()
    assert store.enqueue.call_count == 2


def test_oserror_during_enqueue_retries(tmp_path: Path) -> None:
    audio = tmp_path / "sample.wav"
    audio.write_bytes(b"audio")

    watcher, store = _make_watcher(tmp_path)
    store.enqueue.side_effect = [OSError("busy"), None]

    watcher.scan_once()
    watcher.scan_once()
    assert store.enqueue.call_count == 1

    # 失败不应写入 _seen，下次稳定后应继续重试
    watcher.scan_once()
    watcher.scan_once()
    assert store.enqueue.call_count == 2

    watcher.scan_once()
    watcher.scan_once()
    assert store.enqueue.call_count == 2
