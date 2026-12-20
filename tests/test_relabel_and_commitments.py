"""测试增量声纹重标注缓存、说话人别名归一化与离线待办过滤."""

from __future__ import annotations

import json
import sqlite3
from datetime import date
from pathlib import Path

import numpy as np

from core.asr_diarize import save_owner_voiceprint
from core.memory import MemoryStore
from core.relabeler import relabel_memories
from core.settings import load_config
from core.summarizer import extract_commitments


def test_speaker_alias_normalized_on_upsert(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "memory.db")
    md = tmp_path / "ep.md"
    md.write_text("# test", encoding="utf-8")
    mem_id = store.upsert_memory(
        recorded_date="2026-12-16",
        source_name="a.wav",
        scene="monologue",
        duration_sec=10.0,
        speakers=["我本人", "我", "姚鹏飞"],
        bookmarks=[],
        summary="",
        transcript="[00:00] [我] 你好",
        markdown_path=md,
    )
    with sqlite3.connect(tmp_path / "memory.db") as conn:
        row = conn.execute("SELECT speakers_json FROM memories WHERE id = ?", (mem_id,)).fetchone()
    assert json.loads(row[0]) == ["我", "姚鹏飞"]


def test_offline_commitments_skip_unknown_as_owner_and_false_positives() -> None:
    transcript = "\n".join(
        [
            "[00:10] [UNKNOWN] 明天下午去开会",
            "[00:20] [姚鹏飞] 明天上午接着接",
            "[00:30] [我] 记得不行",
            "[00:40] [我] 我记得我当时买的是20多",
            "[00:50] [我] 明天去健身房做有氧",
        ]
    )
    drafts = extract_commitments("", transcript, reference_date=date(2026, 12, 16))
    contents = {d.content: d.owner for d in drafts}
    assert contents["明天下午去开会"] == "未识别"
    assert contents["明天上午接着接"] == "姚鹏飞"
    assert contents["明天去健身房做有氧"] == "我"
    assert "记得不行" not in contents
    assert "我记得我当时买的是20多" not in contents


def test_relabel_uses_cached_utterance_embeddings(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("INBOX_DIR", str(tmp_path / "inbox"))
    monkeypatch.setenv("ARCHIVE_DIR", str(tmp_path / "archive"))
    monkeypatch.setenv("VAULT_DIR", str(tmp_path / "vault"))
    monkeypatch.setenv("DB_PATH", str(tmp_path / "tasks.db"))
    monkeypatch.setenv("OWNER_VOICEPRINT", str(tmp_path / "models" / "owner_voiceprint.npy"))
    config = load_config()
    config.paths.vault.mkdir(parents=True, exist_ok=True)

    # Register synthetic owner and roommate voiceprints
    v_owner = np.zeros(192, dtype=np.float32)
    v_owner[0] = 1.0
    v_roommate = np.zeros(192, dtype=np.float32)
    v_roommate[1] = 1.0
    save_owner_voiceprint(config.asr.voiceprint_path, v_owner)
    save_owner_voiceprint(config.asr.voiceprint_path.parent / "voiceprints" / "姚鹏飞.npy", v_roommate)

    store = MemoryStore(config.paths.vault.parent / "memory.db")
    md = config.paths.vault / "ep.md"
    old_tr = "[00:01] [UNKNOWN] 第一句\n[00:10] [UNKNOWN] 第二句"
    md.write_text(f"```text\n{old_tr}\n```", encoding="utf-8")
    mem_id = store.upsert_memory(
        recorded_date="2026-12-16",
        source_name="missing.wav",
        scene="social",
        duration_sec=20.0,
        speakers=[],
        bookmarks=[],
        summary="",
        transcript=old_tr,
        markdown_path=md,
    )
    store.save_utterance_voiceprints(
        mem_id,
        [
            (0, 1.0, 4.0, v_owner.tobytes()),
            (1, 10.0, 14.0, v_roommate.tobytes()),
        ],
    )

    results = relabel_memories(config, store, date_str="2026-12-16")
    assert len(results) == 1
    assert results[0].used_cache is True
    assert results[0].speaker_counts == {"我": 1, "姚鹏飞": 1}
    assert "[00:01] [我] 第一句" in md.read_text(encoding="utf-8")
    assert "[00:10] [姚鹏飞] 第二句" in md.read_text(encoding="utf-8")
