"""目录监听与任务调度.

职责：
1. 监听 inbox 目录新增音频文件
2. 稳定检测（文件大小不再变化才入队，防止拷贝未完成就处理）
3. 调用状态机入队（幂等）
4. 可选：单次/轮询模式（无 watchdog 时降级）

注意 watchdog 在部分文件系统（如网络挂载）上事件不可靠，
因此同时提供 poll_scan() 作为兜底。
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from core.settings import Config
from core.state import TaskRecord, TaskStore

logger = logging.getLogger(__name__)

# 支持的音频扩展名
AUDIO_EXTENSIONS: Final[frozenset[str]] = frozenset(
    {".wav", ".mp3", ".m4a", ".aac", ".flac", ".opus", ".ogg", ".wma"}
)

# 文件大小连续两次采样不变则视为稳定
_STABILITY_CHECKS: Final[int] = 2


@dataclass
class _PendingFile:
    """待稳定性确认的文件."""

    path: Path
    last_size: int
    stable_count: int


def is_audio_file(path: Path) -> bool:
    """判断是否为待处理音频（排除推理中间产物）."""
    if not path.is_file():
        return False
    if path.suffix.lower() not in AUDIO_EXTENSIONS:
        return False
    # 排除我们自己的中间产物
    return not path.name.endswith(".asr.wav")


class InboxWatcher:
    """inbox 目录监听器."""

    def __init__(
        self,
        config: Config,
        store: TaskStore,
        *,
        on_enqueued: Callable[[TaskRecord], None] | None = None,
    ) -> None:
        self._config = config
        self._store = store
        self._on_enqueued = on_enqueued
        self._pending: dict[Path, _PendingFile] = {}
        self._seen: dict[Path, tuple[int, int]] = {}
        self._scan_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._observer = None
        self._thread: threading.Thread | None = None

    # ---------- 对外接口 ----------

    def scan_once(self) -> list[TaskRecord]:
        """扫描一次 inbox，把稳定且未入队的文件入队.

        返回本次新入队的任务。可在任何平台无 watchdog 使用。
        """
        inbox = self._config.paths.inbox
        inbox.mkdir(parents=True, exist_ok=True)
        enqueued: list[TaskRecord] = []
        with self._scan_lock:
            for path in sorted(inbox.iterdir()):
                if not is_audio_file(path):
                    continue
                try:
                    stat = path.stat()
                except OSError:
                    continue
                size = stat.st_size
                if size == 0:
                    continue
                sig = (size, stat.st_mtime_ns)
                if self._seen.get(path) == sig:
                    self._pending.pop(path, None)
                    continue

                entry = self._pending.get(path)
                if entry is None:
                    self._pending[path] = _PendingFile(path, size, 1)
                    continue
                if entry.last_size != size:
                    entry.last_size = size
                    entry.stable_count = 1
                    continue
                entry.stable_count += 1
                if entry.stable_count < _STABILITY_CHECKS:
                    continue

                # 稳定了，入队
                del self._pending[path]
                try:
                    record = self._store.enqueue(path)
                except OSError as exc:
                    logger.warning("入队失败 %s：%s", path, exc)
                    continue
                self._seen[path] = sig
                if record is not None:
                    logger.info("入队：%s (id=%d)", path.name, record.id)
                    enqueued.append(record)
                    if self._on_enqueued is not None:
                        try:
                            self._on_enqueued(record)
                        except Exception:  # noqa: BLE001 — 回调异常不影响主流程
                            logger.exception("入队回调异常")
            # 清理已消失的文件
            for path in list(self._pending):
                if not path.exists():
                    del self._pending[path]
            for path in list(self._seen):
                if not path.exists():
                    del self._seen[path]
        return enqueued

    def start(self) -> None:
        """启动监听（watchdog 事件 + 轮询兜底）."""
        try:
            from watchdog.observers import Observer
        except ImportError:
            logger.warning("watchdog 未安装，降级为纯轮询模式")
            self._start_poll_thread()
            return

        from watchdog.events import FileSystemEventHandler

        inbox = self._config.paths.inbox
        inbox.mkdir(parents=True, exist_ok=True)

        watcher = self

        class _Handler(FileSystemEventHandler):
            def on_created(self, event):  # noqa: ANN001
                if not event.is_directory:
                    watcher.scan_once()

            def on_moved(self, event):  # noqa: ANN001
                if not event.is_directory:
                    watcher.scan_once()

            def on_modified(self, event):  # noqa: ANN001
                if not event.is_directory:
                    watcher.scan_once()

        observer = Observer()
        observer.schedule(_Handler(), str(inbox), recursive=False)
        observer.start()
        self._observer = observer
        logger.info("watchdog 已监听：%s", inbox)

        # 事件之外再起一个低频轮询，兜底网络盘等场景
        self._start_poll_thread()

    def _start_poll_thread(self) -> None:
        interval = max(1, self._config.usb.poll_interval_sec)

        def _loop() -> None:
            while not self._stop_event.wait(interval):
                try:
                    self.scan_once()
                except Exception:  # noqa: BLE001
                    logger.exception("轮询扫描异常")

        self._thread = threading.Thread(
            target=_loop, name="inbox-poller", daemon=True
        )
        self._thread.start()
        logger.info("轮询线程已启动，间隔 %ds", interval)

    def stop(self) -> None:
        """停止监听."""
        self._stop_event.set()
        if self._observer is not None:
            self._observer.stop()
            self._observer.join(timeout=5)
            self._observer = None
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None
        logger.info("监听已停止")
