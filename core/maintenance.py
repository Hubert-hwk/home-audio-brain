"""冷热分层存储维护（四重安全互锁，默认只读预览 dry-run）.

清理规则（必须同时满足全部 4 项才允许清理热区原始音频）：
1. 文件严格位于 inbox 目录内，非符号链接，非 .part 临时文件；
2. 修改时间早于 retention_days（默认 HOT_RETENTION_DAYS，强制 >= 1 天）；
3. tasks.db 中存在对应任务记录且终态为 DONE（绝不清理 PENDING / PROCESSING / FAILED 或未入库文件）；
4. archive 目录中存在对应压缩归档（.opus / .flac / .wav）且体积 >= 1024 字节。

同时安全清理超过 24 小时且无活跃任务的孤立 *.asr.wav / .*.part 临时文件。
"""

from __future__ import annotations

import logging
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from core.audio_source import meta_sidecar_path
from core.settings import Config
from core.state import TaskState, TaskStore
from core.watcher import AUDIO_EXTENSIONS

logger = logging.getLogger(__name__)

_MIN_ARCHIVE_BYTES: Final[int] = 1024
_ORPHAN_TEMP_AGE_SEC: Final[float] = 24 * 3600.0


@dataclass(frozen=True, slots=True)
class CleanupCandidate:
    path: Path
    kind: str  # "hot_raw" | "sidecar" | "orphan_temp"
    size_bytes: int
    age_days: float
    archive_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "kind": self.kind,
            "size_bytes": self.size_bytes,
            "age_days": round(self.age_days, 1),
            "archive_path": str(self.archive_path) if self.archive_path else None,
        }


@dataclass(slots=True)
class MaintenanceReport:
    dry_run: bool
    retention_days: int
    candidates: list[CleanupCandidate] = field(default_factory=list)
    deleted_count: int = 0
    reclaimed_bytes: int = 0
    skipped: list[dict[str, str]] = field(default_factory=list)
    wal_checkpointed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "dry_run": self.dry_run,
            "retention_days": self.retention_days,
            "candidate_count": len(self.candidates),
            "deleted_count": self.deleted_count,
            "reclaimed_bytes": self.reclaimed_bytes,
            "reclaimed_mb": round(self.reclaimed_bytes / (1024 * 1024), 2),
            "candidates": [c.to_dict() for c in self.candidates],
            "skipped_count": len(self.skipped),
            "skipped": self.skipped[:50],
            "wal_checkpointed": self.wal_checkpointed,
        }


def _find_valid_archive(source_name: str, archive_dir: Path, preferred_ext: str) -> Path | None:
    stem = Path(source_name).stem
    exts = [f".{preferred_ext.lstrip('.')}"]
    for ext in (".opus", ".flac", ".wav", ".m4a"):
        if ext not in exts:
            exts.append(ext)
    for ext in exts:
        cand = archive_dir / f"{stem}{ext}"
        try:
            if cand.is_file() and not cand.is_symlink() and cand.stat().st_size >= _MIN_ARCHIVE_BYTES:
                return cand
        except OSError:
            continue
    return None


def _load_task_states_by_filename(db_path: Path) -> tuple[dict[str, str], bool]:
    """返回 ({basename_lower: state}, has_processing_tasks)."""
    if not db_path.is_file():
        return {}, False
    TaskStore(db_path)  # 确保表存在
    mapping: dict[str, str] = {}
    has_processing = False
    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT source_path, state FROM tasks ORDER BY updated_at ASC"
        ).fetchall()
        for r in rows:
            st = str(r["state"])
            if st == TaskState.PROCESSING.value:
                has_processing = True
            name = Path(str(r["source_path"])).name.lower()
            mapping[name] = st
    return mapping, has_processing


def run_maintenance(
    config: Config,
    *,
    retention_days: int | None = None,
    apply: bool = False,
    vacuum: bool = False,
    now_ts: float | None = None,
) -> MaintenanceReport:
    """扫描并可选清理超期热区原件与孤立临时文件（默认 dry-run，需 apply=True 才删除）."""
    days = config.storage.hot_retention_days if retention_days is None else int(retention_days)
    if days < 1:
        raise ValueError(f"retention_days 必须 >= 1，当前值：{days}")

    now = time.time() if now_ts is None else float(now_ts)
    cutoff_sec = days * 86400.0
    report = MaintenanceReport(dry_run=not apply, retention_days=days)

    inbox_dir = config.paths.inbox
    archive_dir = config.paths.archive
    if not inbox_dir.is_dir():
        return report

    inbox_resolved = inbox_dir.resolve()
    task_states, has_processing = _load_task_states_by_filename(config.paths.db)

    for entry in sorted(inbox_dir.iterdir()):
        # 互锁 1：拒绝符号链接与子目录，严格锚定在 inbox 内
        if entry.is_symlink() or not entry.is_file():
            if entry.is_symlink():
                report.skipped.append({"path": str(entry), "reason": "symlink_blocked"})
            continue
        try:
            resolved = entry.resolve()
        except OSError:
            continue
        if not resolved.is_relative_to(inbox_resolved):
            report.skipped.append({"path": str(entry), "reason": "outside_inbox"})
            continue

        try:
            stat = entry.stat()
        except OSError:
            continue
        age_sec = max(0.0, now - stat.st_mtime)
        age_days = age_sec / 86400.0
        name_lower = entry.name.lower()

        # 孤立临时文件（*.asr.wav / .*.part）
        if name_lower.endswith(".asr.wav") or name_lower.endswith(".part"):
            if not has_processing and age_sec >= _ORPHAN_TEMP_AGE_SEC:
                report.candidates.append(
                    CleanupCandidate(
                        path=entry,
                        kind="orphan_temp",
                        size_bytes=stat.st_size,
                        age_days=age_days,
                    )
                )
            else:
                report.skipped.append({"path": str(entry), "reason": "temp_active_or_recent"})
            continue

        # 只处理已知音频扩展名的热区原件
        if entry.suffix.lower() not in AUDIO_EXTENSIONS:
            continue

        # 互锁 2：未超期不删
        if age_sec < cutoff_sec:
            report.skipped.append({"path": str(entry), "reason": "within_retention"})
            continue

        # 互锁 3：tasks.db 必须为 DONE
        state = task_states.get(name_lower)
        if state != TaskState.DONE.value:
            report.skipped.append(
                {"path": str(entry), "reason": f"task_not_done({state or 'untracked'})"}
            )
            continue

        # 互锁 4：archive 目录存在且体积 >= 1024B
        archive_file = _find_valid_archive(
            entry.name, archive_dir, config.storage.archive_format
        )
        if archive_file is None:
            report.skipped.append({"path": str(entry), "reason": "archive_missing_or_empty"})
            continue

        report.candidates.append(
            CleanupCandidate(
                path=entry,
                kind="hot_raw",
                size_bytes=stat.st_size,
                age_days=age_days,
                archive_path=archive_file,
            )
        )
        sidecar = meta_sidecar_path(entry)
        if sidecar.is_file() and not sidecar.is_symlink():
            try:
                sc_size = sidecar.stat().st_size
                report.candidates.append(
                    CleanupCandidate(
                        path=sidecar,
                        kind="sidecar",
                        size_bytes=sc_size,
                        age_days=age_days,
                        archive_path=archive_file,
                    )
                )
            except OSError:
                pass

    if apply:
        for cand in report.candidates:
            try:
                cand.path.unlink()
                report.deleted_count += 1
                report.reclaimed_bytes += cand.size_bytes
            except OSError as exc:
                logger.warning("清理文件失败 %s：%s", cand.path, exc)
                report.skipped.append({"path": str(cand.path), "reason": f"unlink_error:{exc}"})

        if vacuum:
            for db_file in (config.paths.db, config.paths.memory_db):
                if db_file.is_file():
                    try:
                        with sqlite3.connect(str(db_file)) as conn:
                            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                        report.wal_checkpointed = True
                    except sqlite3.Error as exc:
                        logger.warning("WAL checkpoint 失败 %s：%s", db_file, exc)
    else:
        report.reclaimed_bytes = sum(c.size_bytes for c in report.candidates)

    return report
