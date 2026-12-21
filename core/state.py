"""SQLite 任务状态机.

解决的问题：
1. 防重复推理 —— 同一文件（按 MD5）只处理一次
2. 断点重试 —— 进程崩溃后 PROCESSING 状态可恢复为 PENDING
3. 幂等 —— 重复投递同一文件不会产生多条记录

设计要点：
- 用文件内容 MD5 而非路径作为唯一键（同一文件改名/移动仍能识别）
- 状态流转严格单向：PENDING -> PROCESSING -> DONE / FAILED
- 所有写操作走同一连接，避免多线程 watchdog 回调竞态
"""

from __future__ import annotations

import hashlib
import sqlite3
import threading
import time
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Final

# MD5 分块读取大小，避免大文件一次性载入内存
_HASH_CHUNK_SIZE: Final[int] = 1024 * 1024


class TaskState(StrEnum):
    """任务状态."""

    PENDING = "PENDING"
    PROCESSING = "PROCESSING"
    DONE = "DONE"
    FAILED = "FAILED"


_SCHEMA: Final[str] = """
CREATE TABLE IF NOT EXISTS tasks (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    file_md5      TEXT    NOT NULL UNIQUE,
    source_path   TEXT    NOT NULL,
    state         TEXT    NOT NULL DEFAULT 'PENDING',
    attempts      INTEGER NOT NULL DEFAULT 0,
    last_error    TEXT,
    duration_sec  REAL,
    transcript    TEXT,
    summary_path  TEXT,
    created_at    REAL    NOT NULL,
    updated_at    REAL    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_tasks_state ON tasks(state);
CREATE INDEX IF NOT EXISTS idx_tasks_created ON tasks(created_at);
"""


@dataclass(frozen=True, slots=True)
class TaskRecord:
    """任务记录快照."""

    id: int
    file_md5: str
    source_path: Path
    state: TaskState
    attempts: int
    last_error: str | None
    duration_sec: float | None
    summary_path: Path | None

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> TaskRecord:
        summary_raw = row["summary_path"]
        return cls(
            id=row["id"],
            file_md5=row["file_md5"],
            source_path=Path(row["source_path"]),
            state=TaskState(row["state"]),
            attempts=row["attempts"],
            last_error=row["last_error"],
            duration_sec=row["duration_sec"],
            summary_path=Path(summary_raw) if summary_raw else None,
        )


def compute_md5(path: Path) -> str:
    """分块计算文件 MD5."""
    digest = hashlib.md5()  # noqa: S324 — 非密码学用途，仅做去重标识
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_HASH_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


class TaskStore:
    """SQLite 状态机封装（线程安全）."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection, None, None]:
        """连接上下文，自动提交/回滚，返回 Row 工厂."""
        conn = sqlite3.connect(self._db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(_SCHEMA)
            # WAL 模式提升并发读性能（watchdog 线程 + 主线程）
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")

    # ---------- 写入 ----------

    def enqueue(self, path: Path) -> TaskRecord | None:
        """投递任务.

        已存在同 MD5 的任务则返回 None（幂等，不重复入队）。
        """
        md5 = compute_md5(path)
        now = time.time()
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO tasks (file_md5, source_path, state, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(file_md5) DO NOTHING
                """,
                (md5, str(path), TaskState.PENDING.value, now, now),
            )
            if cursor.rowcount == 0:
                return None  # 已存在，幂等跳过
            row = conn.execute(
                "SELECT * FROM tasks WHERE file_md5 = ?", (md5,)
            ).fetchone()
            return TaskRecord.from_row(row)

    def claim_next(self) -> TaskRecord | None:
        """原子地取出一个 PENDING 任务并置为 PROCESSING.

        用 UPDATE ... RETURNING 语义模拟（SQLite 3.35+ 支持），
        这里用事务保证取任务与改状态不可分割。
        """
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM tasks WHERE state = ? ORDER BY created_at LIMIT 1",
                (TaskState.PENDING.value,),
            ).fetchone()
            if row is None:
                return None
            conn.execute(
                """
                UPDATE tasks
                SET state = ?, attempts = attempts + 1, updated_at = ?
                WHERE id = ?
                """,
                (TaskState.PROCESSING.value, time.time(), row["id"]),
            )
            refreshed = conn.execute(
                "SELECT * FROM tasks WHERE id = ?", (row["id"],)
            ).fetchone()
            return TaskRecord.from_row(refreshed)

    def mark_done(
        self,
        task_id: int,
        *,
        duration_sec: float | None = None,
        transcript: str | None = None,
        summary_path: Path | None = None,
    ) -> None:
        """标记完成."""
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE tasks
                SET state = ?, duration_sec = ?, transcript = ?,
                    summary_path = ?, last_error = NULL, updated_at = ?
                WHERE id = ?
                """,
                (
                    TaskState.DONE.value,
                    duration_sec,
                    transcript,
                    str(summary_path) if summary_path else None,
                    time.time(),
                    task_id,
                ),
            )

    def mark_failed(self, task_id: int, error: str) -> None:
        """标记失败，记录错误便于排查."""
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE tasks
                SET state = ?, last_error = ?, updated_at = ?
                WHERE id = ?
                """,
                (TaskState.FAILED.value, error[:2000], time.time(), task_id),
            )

    def retry(self, task_id: int) -> None:
        """把 FAILED 任务重新置为 PENDING."""
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE tasks SET state = ?, updated_at = ?
                WHERE id = ? AND state = ?
                """,
                (TaskState.PENDING.value, time.time(), task_id, TaskState.FAILED.value),
            )

    def recover_stale(self, *, older_than_sec: float = 3600.0) -> int:
        """把卡在 PROCESSING 超时的任务恢复为 PENDING.

        进程崩溃/断电后调用，避免任务永久卡死。
        返回恢复数量。
        """
        cutoff = time.time() - older_than_sec
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                """
                UPDATE tasks
                SET state = ?, updated_at = ?
                WHERE state = ? AND updated_at < ?
                """,
                (
                    TaskState.PENDING.value,
                    time.time(),
                    TaskState.PROCESSING.value,
                    cutoff,
                ),
            )
            return cursor.rowcount

    # ---------- 查询 ----------

    def get_by_md5(self, md5: str) -> TaskRecord | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM tasks WHERE file_md5 = ?", (md5,)
            ).fetchone()
            return TaskRecord.from_row(row) if row else None

    def get(self, task_id: int) -> TaskRecord | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM tasks WHERE id = ?", (task_id,)
            ).fetchone()
            return TaskRecord.from_row(row) if row else None

    def count_by_state(self) -> dict[TaskState, int]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT state, COUNT(*) AS n FROM tasks GROUP BY state"
            ).fetchall()
        counts = dict.fromkeys(TaskState, 0)
        for row in rows:
            counts[TaskState(row["state"])] = row["n"]
        return counts

    def pending_count(self) -> int:
        return self.count_by_state()[TaskState.PENDING]

    def list_recent(self, limit: int = 20) -> list[TaskRecord]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM tasks ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [TaskRecord.from_row(row) for row in rows]

    def delete_by_summary_or_source(
        self,
        *,
        summary_path: Path | None = None,
        source_name: str | None = None,
    ) -> int:
        """按纪要路径或源文件名清理任务记录（用于隐私彻底抹除）."""
        clauses: list[str] = []
        params: list[str] = []
        if summary_path is not None:
            clauses.append("summary_path = ?")
            params.append(str(summary_path))
        if source_name:
            clauses.append("source_path LIKE ?")
            params.append(f"%{source_name}")
        if not clauses:
            return 0
        where = " OR ".join(clauses)
        with self._lock, self._connect() as conn:
            cursor = conn.execute(f"DELETE FROM tasks WHERE {where}", params)
            return cursor.rowcount
