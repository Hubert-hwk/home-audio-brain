"""测试冷热分层维护（四重安全互锁）与中英双语承诺/别名通用化."""

from __future__ import annotations

import os
import time
from datetime import date
from pathlib import Path

from core.audio_source import meta_sidecar_path
from core.maintenance import run_maintenance
from core.memory import normalize_owner_alias
from core.settings import load_config
from core.state import TaskStore
from core.summarizer import extract_commitments


def _touch_old(path: Path, age_days: float, content: bytes = b"x" * 2048) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    old_ts = time.time() - age_days * 86400.0
    os.utime(path, (old_ts, old_ts))


def test_maintenance_four_key_interlock_and_dry_run_default(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("INBOX_DIR", str(tmp_path / "inbox"))
    monkeypatch.setenv("ARCHIVE_DIR", str(tmp_path / "archive"))
    monkeypatch.setenv("VAULT_DIR", str(tmp_path / "vault"))
    monkeypatch.setenv("DB_PATH", str(tmp_path / "tasks.db"))
    monkeypatch.setenv("HOT_RETENTION_DAYS", "30")
    config = load_config()
    config.paths.ensure_dirs()
    tasks = TaskStore(config.paths.db)

    # 1. 满足全部 4 重条件的旧文件（应被清理）
    eligible = config.paths.inbox / "old_done.wav"
    _touch_old(eligible, 35, b"RIFF" + b"0" * 4096)
    sidecar = meta_sidecar_path(eligible)
    _touch_old(sidecar, 35, b'{"source_kind":"dji_usb"}')
    t1 = tasks.enqueue(eligible)
    tasks.claim_next()
    tasks.mark_done(t1.id, duration_sec=10.0, transcript="hi", summary_path=tmp_path / "s1.md")
    (config.paths.archive / "old_done.opus").write_bytes(b"OggS" + b"1" * 2048)

    # 2. 缺归档的旧文件（互锁 4 拦截）
    no_arch = config.paths.inbox / "old_no_archive.wav"
    _touch_old(no_arch, 40, b"RIFF" + b"2" * 4096)
    t2 = tasks.enqueue(no_arch)
    tasks.claim_next()
    tasks.mark_done(t2.id, duration_sec=10.0, transcript="hi", summary_path=tmp_path / "s2.md")

    # 3. 归档为空字节（互锁 4 拦截）
    empty_arch = config.paths.inbox / "old_empty_archive.wav"
    _touch_old(empty_arch, 40, b"RIFF" + b"3" * 4096)
    t3 = tasks.enqueue(empty_arch)
    tasks.claim_next()
    tasks.mark_done(t3.id, duration_sec=10.0, transcript="hi", summary_path=tmp_path / "s3.md")
    (config.paths.archive / "old_empty_archive.opus").write_bytes(b"")

    # 4. 任务仍 PENDING（互锁 3 拦截）
    pending_wav = config.paths.inbox / "old_pending.wav"
    _touch_old(pending_wav, 40, b"RIFF" + b"4" * 4096)
    tasks.enqueue(pending_wav)
    (config.paths.archive / "old_pending.opus").write_bytes(b"OggS" + b"4" * 2048)

    # 5. 未超期（互锁 2 拦截）
    recent_wav = config.paths.inbox / "recent_done.wav"
    _touch_old(recent_wav, 5, b"RIFF" + b"5" * 4096)
    t5 = tasks.enqueue(recent_wav)
    # 模拟该任务也 DONE（先标记 pending_wav 跳过直接写）
    with tasks._connect() as conn:  # noqa: SLF001
        conn.execute("UPDATE tasks SET state = 'DONE' WHERE id = ?", (t5.id,))
    (config.paths.archive / "recent_done.opus").write_bytes(b"OggS" + b"5" * 2048)

    # 6. 孤立的旧 .asr.wav（应被清理）
    orphan_asr = config.paths.inbox / "stale.asr.wav"
    _touch_old(orphan_asr, 3, b"0" * 2048)

    # 默认 dry-run：不删除任何文件
    dry = run_maintenance(config, apply=False)
    assert dry.dry_run is True
    assert dry.deleted_count == 0
    cand_names = {c.path.name for c in dry.candidates}
    assert cand_names == {"old_done.wav", "old_done.wav.meta.json", "stale.asr.wav"}
    assert eligible.exists()

    # apply=True：只删除合格候选，其余全部保护完好
    applied = run_maintenance(config, apply=True, vacuum=True)
    assert applied.dry_run is False
    assert applied.deleted_count == 3
    assert applied.wal_checkpointed is True
    assert not eligible.exists()
    assert not sidecar.exists()
    assert not orphan_asr.exists()
    assert no_arch.exists()
    assert empty_arch.exists()
    assert pending_wav.exists()
    assert recent_wav.exists()


def test_bilingual_commitments_and_generic_owner_aliases() -> None:
    assert normalize_owner_alias("我本人") == "我"
    assert normalize_owner_alias("Me") == "我"
    assert normalize_owner_alias("SELF") == "我"
    assert normalize_owner_alias("Owner") == "我"
    assert normalize_owner_alias("Hubert", extra_aliases=["hubert"]) == "我"
    assert normalize_owner_alias("Alex") == "Alex"

    transcript = "\n".join(
        [
            "[00:05] [Me] I'll send the API spec tomorrow.",
            "[00:15] [Alex] Remind me to book the flight next Monday.",
            "[00:25] [self] I remember when we bought that monitor.",
            "[00:35] [我本人] 明天上午提交周报。",
            "[00:45] [我] 我记得当时买的是20多。",
            "[00:55] [UNKNOWN] Need to review the PR by Friday.",
        ]
    )
    drafts = extract_commitments("", transcript, reference_date=date(2026, 12, 20))
    by_content = {d.content: (d.owner, d.due_date) for d in drafts}

    assert by_content["I'll send the API spec tomorrow"] == ("我", "2026-12-21")
    assert by_content["book the flight next Monday"] == ("Alex", "2026-12-21")
    assert by_content["明天上午提交周报"] == ("我", "2026-12-21")
    assert by_content["Need to review the PR by Friday"] == ("未识别", "2026-12-25")
    assert all("remember" not in k.lower() for k in by_content)
    assert all("记得当时" not in k for k in by_content)
