"""热词幂等引擎、历史记忆安全回刷、CLI 与 Web REST API 测试."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from dataclasses import replace
from pathlib import Path

import pytest

from core.cli import main as cli_main
from core.demo import build_demo_config, seed_demo_sandbox
from core.hotwords import (
    HotwordEntry,
    HotwordGlossary,
    apply_hotwords_to_history,
    remove_hotword,
    upsert_hotword,
)
from core.memory import MemoryStore
from core.web_server import create_web_server


def _direct_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def test_containing_alias_is_strictly_idempotent_no_double_expansion() -> None:
    glossary = HotwordGlossary(
        [
            HotwordEntry("任务TODO表", ("TODO表", "图度表")),
        ]
    )
    raw = "我们今天先看任务TODO表，顺便把任务todo表、图度表和单独的TODO表合并。"
    once, hits1 = glossary.apply(raw)
    assert hits1 == 3
    assert "任务任务TODO表" not in once
    assert once == "我们今天先看任务TODO表，顺便把任务TODO表、任务TODO表和单独的任务TODO表合并。"

    twice, hits2 = glossary.apply(once)
    assert hits2 == 0
    assert twice == once


def test_special_regex_chars_backslashes_and_ascii_word_boundaries() -> None:
    glossary = HotwordGlossary(
        [
            HotwordEntry("C++", ("C加加",)),
            HotwordEntry(r"foo\1\gbar", ("foo1bar",)),
            HotwordEntry("OpenAI", ("ai_lab",)),
        ]
    )
    raw = "今天用 C加加 调了 foo1bar，没有误伤 paid 或 daily，只改了 ai_lab。"
    fixed, hits = glossary.apply(raw)
    assert hits == 3
    assert "C++" in fixed
    assert r"foo\1\gbar" in fixed
    assert "OpenAI" in fixed
    assert "paid" in fixed
    assert "daily" in fixed


def test_upsert_and_remove_validation_guardrails(tmp_path: Path) -> None:
    hw_path = tmp_path / "hotwords.txt"

    # 拦截单字符纯 ASCII 别名（防刷坏英文全库）
    with pytest.raises(ValueError, match="至少为 2 个字符"):
        upsert_hotword(hw_path, "Alpha", ["a"])

    # 拦截换行或 '=' 注入
    with pytest.raises(ValueError):
        upsert_hotword(hw_path, "Bad=Key", ["alias"])
    with pytest.raises(ValueError):
        upsert_hotword(hw_path, "GoodKey", ["bad\nalias"])

    e1 = upsert_hotword(hw_path, "SenseVoice", ["森思沃斯", "声思沃斯"])
    assert e1.aliases == ("森思沃斯", "声思沃斯")

    # replace_aliases=True 覆盖旧别名
    e2 = upsert_hotword(hw_path, "SenseVoice", ["森思沃斯"], replace_aliases=True)
    assert e2.aliases == ("森思沃斯",)

    assert remove_hotword(hw_path, "SenseVoice") is True
    assert remove_hotword(hw_path, "SenseVoice") is False
    assert HotwordGlossary.from_file(hw_path).entries == ()


def test_apply_hotwords_to_history_protects_structure_and_syncs_fts5(tmp_path: Path) -> None:
    cfg = build_demo_config(tmp_path / "box")
    cfg.paths.ensure_dirs()
    store = MemoryStore(cfg.paths.memory_db)

    ep_md = cfg.paths.vault / "episodes" / "2026-12-20" / "森思沃斯_rec.md"
    ep_md.parent.mkdir(parents=True, exist_ok=True)
    ep_md.write_text(
        "---\n"
        "date: 2026-12-20\n"
        "source: 森思沃斯_rec.wav\n"
        "---\n\n"
        "## 摘要\n"
        "测试图度表和森思沃斯的效果。\n\n"
        "## 原始转写\n\n"
        "[00:05] [森思沃斯] 这句说话人标签绝不能被替换，但正文的森思沃斯和图度表要替换。\n",
        encoding="utf-8",
    )

    daily_md = cfg.paths.vault / "daily" / "2026-12-20.md"
    daily_md.parent.mkdir(parents=True, exist_ok=True)
    daily_md.write_text(
        "---\ndate: 2026-12-20\nsource_tag: 图度表\n---\n\n今天完成了图度表整理。\n",
        encoding="utf-8",
    )

    mem_id = store.upsert_memory(
        recorded_date="2026-12-20",
        source_name="森思沃斯_rec.wav",
        scene="meeting",
        duration_sec=20.0,
        speakers=["森思沃斯"],
        bookmarks=["整理图度表"],
        summary="测试图度表和森思沃斯的效果。",
        transcript="[00:05] [森思沃斯] 这句说话人标签绝不能被替换，但正文的森思沃斯和图度表要替换。",
        markdown_path=ep_md,
    )
    store.add_commitment(
        memory_id=mem_id,
        owner="我",
        content="明天把图度表模板发到群里",
    )

    upsert_hotword(cfg.paths.effective_hotwords_path, "SenseVoice", ["森思沃斯"])
    upsert_hotword(cfg.paths.effective_hotwords_path, "任务TODO表", ["TODO表", "图度表"])

    # 1. Dry-run 仅预览不改动数据库与文件
    preview = apply_hotwords_to_history(store, cfg, dry_run=True)
    assert preview.dry_run is True
    assert preview.affected_memories == 1
    assert preview.total_replacements == 6  # transcript(2) + summary(2) + bookmark(1) + commitment(1)
    assert preview.commitments_updated == 1
    assert preview.episode_files_updated == 1
    assert preview.daily_files_updated == 1
    assert "图度表" in (store.get_memory(mem_id).summary)

    # 2. 正式执行回刷
    applied = apply_hotwords_to_history(store, cfg, dry_run=False)
    assert applied.dry_run is False
    assert applied.total_replacements == 6

    refreshed = store.get_memory(mem_id)
    assert refreshed is not None
    # 文件名与说话人前缀严禁被篡改
    assert refreshed.source_name == "森思沃斯_rec.wav"
    assert refreshed.transcript.startswith("[00:05] [森思沃斯] ")
    assert "正文的SenseVoice和任务TODO表要替换" in refreshed.transcript
    assert refreshed.bookmarks == ("整理任务TODO表",)
    assert store.list_commitments_for_memory(mem_id)[0].content == "明天把任务TODO表模板发到群里"

    # Episode 与 Daily Markdown 的 YAML Frontmatter 保持原样，正文完成纠偏
    new_ep_text = ep_md.read_text(encoding="utf-8")
    assert "source: 森思沃斯_rec.wav" in new_ep_text
    assert "[00:05] [森思沃斯] 这句说话人标签绝不能被替换，但正文的SenseVoice和任务TODO表要替换。" in new_ep_text

    new_daily_text = daily_md.read_text(encoding="utf-8")
    assert "source_tag: 图度表" in new_daily_text
    assert "今天完成了任务TODO表整理。" in new_daily_text

    # SQLite FTS5 全文索引已同步，搜新规范词立即可命中
    hits = store.search("任务TODO表")
    assert any(m.id == mem_id for m in hits)

    # 3. 二次执行严格幂等（0 处替换）
    second = apply_hotwords_to_history(store, cfg, dry_run=False)
    assert second.total_replacements == 0
    assert second.affected_memories == 0


def test_web_hotwords_api_crud_backfill_and_auth(tmp_path: Path) -> None:
    sandbox = tmp_path / "web_hw_demo"
    seed_demo_sandbox(sandbox)
    cfg = replace(build_demo_config(sandbox), web_auth_token="demo-secret-123")
    store = MemoryStore(cfg.paths.memory_db)

    server = create_web_server(store, cfg, host="127.0.0.1", port=0, demo_mode=True)
    port = server.server_address[1]
    base = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    opener = _direct_opener()

    try:
        # GET /api/hotwords 可正常读取沙盒预置的 3 条热词
        with opener.open(f"{base}/api/hotwords") as resp:
            listed = json.loads(resp.read().decode("utf-8"))
        assert listed["count"] >= 3

        # 未带 WEB_AUTH_TOKEN 时写接口必须返回 401
        unauth_req = urllib.request.Request(
            f"{base}/api/hotwords",
            data=json.dumps({"canonical": "TestTerm", "aliases": "testterm"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            opener.open(unauth_req)
        assert exc_info.value.code == 401

        auth_headers = {"Content-Type": "application/json", "X-Token": "demo-secret-123"}

        # Dry-run 预览命中沙盒内置的“森思沃斯”示例错词
        preview_req = urllib.request.Request(
            f"{base}/api/hotwords/apply-history",
            data=json.dumps({"dry_run": True}).encode("utf-8"),
            headers=auth_headers,
            method="POST",
        )
        with opener.open(preview_req) as resp:
            prev = json.loads(resp.read().decode("utf-8"))
        assert prev["dry_run"] is True
        assert prev["total_replacements"] >= 1

        # 正式执行回刷后再预览应归零
        apply_req = urllib.request.Request(
            f"{base}/api/hotwords/apply-history",
            data=json.dumps({"dry_run": False}).encode("utf-8"),
            headers=auth_headers,
            method="POST",
        )
        with opener.open(apply_req) as resp:
            applied = json.loads(resp.read().decode("utf-8"))
        assert applied["dry_run"] is False
        assert applied["total_replacements"] >= 1

        # 新增再删除一条热词
        add_req = urllib.request.Request(
            f"{base}/api/hotwords",
            data=json.dumps({"canonical": "Whisper", "aliases": "威斯珀"}).encode("utf-8"),
            headers=auth_headers,
            method="POST",
        )
        with opener.open(add_req) as resp:
            added = json.loads(resp.read().decode("utf-8"))
        assert added["entry"]["canonical"] == "Whisper"

        del_req = urllib.request.Request(
            f"{base}/api/hotwords?canonical=Whisper",
            headers={"X-Token": "demo-secret-123"},
            method="DELETE",
        )
        with opener.open(del_req) as resp:
            deleted = json.loads(resp.read().decode("utf-8"))
        assert deleted["deleted"] == "Whisper"
    finally:
        server.shutdown()
        server.server_close()


def test_cli_hotwords_apply_history_and_remove(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sandbox = tmp_path / "cli_hw_box"
    seed_demo_sandbox(sandbox)

    monkeypatch.setenv("DB_PATH", str(sandbox / "tasks.db"))
    monkeypatch.setenv("INBOX_DIR", str(sandbox / "inbox"))
    monkeypatch.setenv("ARCHIVE_DIR", str(sandbox / "archive"))
    monkeypatch.setenv("VAULT_DIR", str(sandbox / "vault"))
    monkeypatch.setenv("MODEL_DIR", str(sandbox / "models"))
    monkeypatch.setenv("OWNER_VOICEPRINT", str(sandbox / "models" / "owner_voiceprint.npy"))
    monkeypatch.setenv("HOTWORDS_FILE", str(sandbox / "hotwords.txt"))

    # 预览
    assert cli_main(["hotwords", "apply-history", "--json"]) == 0
    prev = json.loads(capsys.readouterr().out)
    assert prev["dry_run"] is True
    assert prev["total_replacements"] >= 1

    # 正式回刷
    assert cli_main(["hotwords", "apply-history", "--apply", "--json"]) == 0
    done = json.loads(capsys.readouterr().out)
    assert done["dry_run"] is False
    assert done["total_replacements"] >= 1

    # 删除
    assert cli_main(["hotwords", "remove", "SenseVoice", "--json"]) == 0
    rm = json.loads(capsys.readouterr().out)
    assert rm["removed"] is True
