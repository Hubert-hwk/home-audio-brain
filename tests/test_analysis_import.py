"""测试 import-analysis 回写契约、MCP 写权限门控与 relabeler 路径修复."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from core.analysis_import import AnalysisImportError, apply_analysis_payload
from core.asr_diarize import save_owner_voiceprint
from core.mcp_server import MemoryMcpServer
from core.memory import MemoryStore
from core.relabeler import relabel_memories
from core.settings import load_config


def _seed_memory(
    store: MemoryStore,
    vault: Path,
    *,
    date_str: str = "2026-12-16",
    source_name: str = "clip.wav",
    summary: str = "",
    private: bool = False,
    transcript: str = "[00:01] [UNKNOWN] 明天去健身房\n[00:10] [UNKNOWN] 晚上吃减脂餐",
) -> int:
    ep_dir = vault / "episodes" / "monologue"
    ep_dir.mkdir(parents=True, exist_ok=True)
    md = ep_dir / f"{date_str}-{source_name}.md"
    md.write_text(
        "---\n"
        f"date: {date_str}\n"
        "provider: none\n"
        "model: none\n"
        "---\n\n"
        f"# {source_name}\n\n"
        "## 原始转写\n\n"
        f"```text\n{transcript}\n```\n",
        encoding="utf-8",
    )
    return store.upsert_memory(
        recorded_date=date_str,
        source_name=source_name,
        scene="monologue",
        duration_sec=120.0,
        speakers=[],
        bookmarks=[],
        summary=summary,
        transcript=transcript,
        markdown_path=md,
        private=private,
    )


def test_import_analysis_dry_run_and_full_apply(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    store = MemoryStore(tmp_path / "memory.db")
    raw_tr = "[00:01] [UNKNOWN] 明天去健身房\n[00:10] [UNKNOWN] 晚上吃减脂餐"
    mem_id = _seed_memory(store, vault, transcript=raw_tr, private=True)
    noise_id = store.add_commitment(memory_id=mem_id, owner="我", content="记得不行")
    done_id = store.add_commitment(memory_id=mem_id, owner="我", content="已完成的旧事", status="done")

    assert store.stats()["pending_summary_count"] == 1

    payload = {
        "schema_version": 1,
        "provider": "antigravity",
        "model": "agent-manual",
        "episodes": [
            {
                "memory_id": mem_id,
                "summary": "晚间健身与饮食复盘",
                "scene": "social",
                "speakers_remap": {"UNKNOWN": "我本人"},
                "commitments": [
                    {"owner": "我本人", "content": "晚上吃减脂餐", "due_date": "2026-12-17"}
                ],
                "dismiss_commitment_ids": [noise_id],
            }
        ],
        "daily_journal": {
            "date": "2026-12-16",
            "body_markdown": "## 今日概览\n\n练后复盘。",
        },
    }

    # dry-run 不得产生任何副作用
    dry = apply_analysis_payload(payload, store=store, vault_dir=vault, dry_run=True)
    assert dry.dry_run is True
    assert dry.daily_journal_status == "would_create"
    assert store.get_memory(mem_id).summary == ""  # type: ignore[union-attr]
    assert not (vault / "daily" / "2026-12-16.md").exists()

    # 正式应用
    rep = apply_analysis_payload(payload, store=store, vault_dir=vault)
    assert rep.updated_episodes == [mem_id]
    assert rep.daily_journal_status == "created"
    assert store.stats()["pending_summary_count"] == 0

    item = store.get_memory(mem_id)
    assert item is not None
    assert item.summary == "晚间健身与饮食复盘"
    assert item.scene == "social"
    assert item.speakers == ("我",)
    # 仅重映射标签，原始文本内容不被篡改
    assert "明天去健身房" in item.transcript
    assert "晚上吃减脂餐" in item.transcript

    # Episode Markdown 同步了摘要且保留了原始转写
    ep_text = item.markdown_path.read_text(encoding="utf-8")
    assert "## 摘要" in ep_text
    assert "晚间健身与饮食复盘" in ep_text
    assert "## 原始转写" in ep_text
    assert "provider: antigravity" in ep_text

    # 日记继承 private: true 与片段索引
    daily_text = (vault / "daily" / "2026-12-16.md").read_text(encoding="utf-8")
    assert "private: true" in daily_text
    assert "## 今日概览" in daily_text
    assert "[[2026-12-16-clip.wav]]" in daily_text

    # 承诺保留 done/dismissed，新增条目归一化 我本人 -> 我
    all_comms = {c.id: c for c in store.list_commitments(status="all", limit=50)}
    assert all_comms[done_id].status == "done"
    assert all_comms[noise_id].status == "dismissed"
    open_comms = store.list_commitments(status="open", limit=50)
    assert len(open_comms) == 1
    assert open_comms[0].owner == "我"
    assert open_comms[0].content == "晚上吃减脂餐"

    # 默认 overwrite=False 保护已有摘要与日记
    rep2 = apply_analysis_payload(
        {
            "schema_version": 1,
            "episodes": [{"memory_id": mem_id, "summary": "试图覆盖"}],
            "daily_journal": {"date": "2026-12-16", "body_markdown": "试图覆盖日记"},
        },
        store=store,
        vault_dir=vault,
    )
    assert rep2.skipped_episodes == [{"memory_id": mem_id, "reason": "summary_exists"}]
    assert rep2.daily_journal_status == "skipped_existing"
    assert store.get_memory(mem_id).summary == "晚间健身与饮食复盘"  # type: ignore[union-attr]

    # force=True 可覆盖
    rep3 = apply_analysis_payload(
        {
            "schema_version": 1,
            "episodes": [{"memory_id": mem_id, "summary": "新版摘要"}],
            "daily_journal": {"date": "2026-12-16", "body_markdown": "新版日记"},
        },
        store=store,
        vault_dir=vault,
        force=True,
    )
    assert rep3.daily_journal_status == "overwritten"
    assert store.get_memory(mem_id).summary == "新版摘要"  # type: ignore[union-attr]


def test_import_analysis_preflight_rejects_bad_payload_atomically(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    store = MemoryStore(tmp_path / "memory.db")
    mem_a = _seed_memory(store, vault, source_name="a.wav")
    mem_b = _seed_memory(store, vault, source_name="b.wav")
    comm_b = store.add_commitment(memory_id=mem_b, owner="我", content="B的待办")

    # 未知 memory_id 整批拒绝，mem_a 不应被修改
    with pytest.raises(AnalysisImportError):
        apply_analysis_payload(
            {
                "schema_version": 1,
                "episodes": [
                    {"memory_id": mem_a, "summary": "不应写入"},
                    {"memory_id": 99999, "summary": "不存在"},
                ],
            },
            store=store,
            vault_dir=vault,
        )
    assert store.get_memory(mem_a).summary == ""  # type: ignore[union-attr]

    # 跨记忆 dismiss 拒绝
    with pytest.raises(AnalysisImportError):
        apply_analysis_payload(
            {
                "schema_version": 1,
                "episodes": [{"memory_id": mem_a, "dismiss_commitment_ids": [comm_b]}],
            },
            store=store,
            vault_dir=vault,
        )

    # 路径穿越拒绝
    with pytest.raises(AnalysisImportError):
        apply_analysis_payload(
            {
                "schema_version": 1,
                "daily_journal": {"date": "../../evil", "body_markdown": "x"},
            },
            store=store,
            vault_dir=vault,
        )


def test_mcp_write_tools_gated_by_allow_write(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    store = MemoryStore(tmp_path / "memory.db")
    mem_id = _seed_memory(store, vault)
    cid = store.add_commitment(memory_id=mem_id, owner="我", content="测试待办")

    # 默认只读
    ro_server = MemoryMcpServer(store, vault_dir=vault)
    tools_ro = ro_server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    names_ro = {t["name"] for t in tools_ro["result"]["tools"]}  # type: ignore[index]
    assert "import_memory_analysis" not in names_ro
    call_ro = ro_server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "update_commitment_status",
                "arguments": {"commitment_id": cid, "status": "done"},
            },
        }
    )
    assert call_ro["result"]["isError"] is True  # type: ignore[index]

    # 显式开启 allow_write=True
    rw_server = MemoryMcpServer(store, vault_dir=vault, allow_write=True)
    tools_rw = rw_server.handle_request({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
    names_rw = {t["name"] for t in tools_rw["result"]["tools"]}  # type: ignore[index]
    assert {"import_memory_analysis", "write_daily_journal", "update_commitment_status"}.issubset(names_rw)

    call_rw = rw_server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "import_memory_analysis",
                "arguments": {
                    "episodes": [{"memory_id": mem_id, "summary": "MCP 回写摘要"}],
                },
            },
        }
    )
    assert call_rw["result"]["isError"] is False  # type: ignore[index]
    payload = json.loads(call_rw["result"]["content"][0]["text"])  # type: ignore[index]
    assert payload["updated_episodes"] == [mem_id]
    assert store.get_memory(mem_id).summary == "MCP 回写摘要"  # type: ignore[union-attr]

    call_done = rw_server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "update_commitment_status",
                "arguments": {"commitment_id": cid, "status": "done"},
            },
        }
    )
    assert call_done["result"]["isError"] is False  # type: ignore[index]
    assert store.list_commitments(status="done")[0].id == cid


def test_relabeler_supports_separated_vault_and_db_plus_ts_fallback(tmp_path: Path, monkeypatch) -> None:
    separate_vault = tmp_path / "obsidian_vault"
    separate_db_dir = tmp_path / "sqlite_dir"
    separate_db_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("INBOX_DIR", str(tmp_path / "inbox"))
    monkeypatch.setenv("ARCHIVE_DIR", str(tmp_path / "archive"))
    monkeypatch.setenv("VAULT_DIR", str(separate_vault))
    monkeypatch.setenv("DB_PATH", str(separate_db_dir / "tasks.db"))
    monkeypatch.setenv("OWNER_VOICEPRINT", str(tmp_path / "models" / "owner_voiceprint.npy"))
    config = load_config()

    v_owner = np.zeros(192, dtype=np.float32)
    v_owner[0] = 1.0
    save_owner_voiceprint(config.asr.voiceprint_path, v_owner)

    store = MemoryStore(config.paths.memory_db)
    # 在开头插入空行模拟 line_index 漂移，验证时间戳兜底对齐
    tr = "\n[00:05] [UNKNOWN] 漂移后的一句话"
    mem_id = _seed_memory(store, separate_vault, transcript=tr)
    store.save_utterance_voiceprints(mem_id, [(0, 5.0, 8.0, v_owner.tobytes())])

    results = relabel_memories(config, store, date_str="2026-12-16")
    assert len(results) == 1
    assert results[0].used_cache is True
    assert results[0].speaker_counts == {"我": 1}


def test_import_analysis_handles_windows_backslashes_and_single_tx_rollback(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    store = MemoryStore(tmp_path / "memory.db")
    mem_a = _seed_memory(store, vault, source_name="win.wav")
    win_summary = r"排查路径 C:\Users\1\repo\n 与正则 \g<0> 问题"

    rep = apply_analysis_payload(
        {
            "schema_version": 1,
            "episodes": [
                {
                    "memory_id": mem_a,
                    "summary": win_summary,
                    "speakers_remap": {"UNKNOWN": "我"},
                }
            ],
        },
        store=store,
        vault_dir=vault,
    )
    assert rep.updated_episodes == [mem_a]
    item = store.get_memory(mem_a)
    assert item is not None
    assert item.summary == win_summary
    ep_text = item.markdown_path.read_text(encoding="utf-8")
    assert win_summary in ep_text
    assert "[我] 明天去健身房" in ep_text

    # 验证单事务回滚：批量第二条失败时，第一条也不得提交
    mem_b = _seed_memory(store, vault, source_name="b2.wav")
    with pytest.raises(ValueError):
        store.apply_episode_analysis_batch(
            [
                {"memory_id": mem_b, "effective_summary": "不应提交"},
                {"memory_id": 999999, "effective_summary": "触发回滚"},
            ]
        )
    assert store.get_memory(mem_b).summary == ""  # type: ignore[union-attr]

