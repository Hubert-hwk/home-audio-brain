"""多 Agent 迁移性与适配性测试（CLI --json / day / setup-agent / SKILL.md 安装）."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from core.agent_setup import install_agent_skill, render_agent_snippet
from core.cli import main as cli_main
from core.memory import MemoryStore


def test_render_agent_snippets_all_targets(tmp_path: Path) -> None:
    py = tmp_path / "python.exe"
    root = tmp_path / "hab"

    for target in ("claude-code", "codex", "cursor", "antigravity", "pi", "all"):
        out = render_agent_snippet(target, python_exe=py, project_root=root)
        assert "home-audio-brain" in out
        assert "core.cli" in out

    codex_out = render_agent_snippet("codex", python_exe=py, project_root=root)
    assert "[mcp_servers.home-audio-brain]" in codex_out

    pi_out = render_agent_snippet("pi", python_exe=py, project_root=root)
    assert "--json" in pi_out
    assert "SKILL.md" in pi_out


def test_install_agent_skill(tmp_path: Path) -> None:
    dest = install_agent_skill(
        target_dir=tmp_path / "skills" / "home-audio-brain",
        python_exe=tmp_path / "venv" / "python",
        project_root=tmp_path / "repo",
    )
    assert dest.is_file()
    content = dest.read_text(encoding="utf-8")
    assert "name: home-audio-brain" in content
    assert "Local Machine Paths" in content
    assert "--json" in content


def test_cli_json_commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    # 隔离 .env 路径到 tmp_path
    monkeypatch.setenv("INBOX_DIR", str(tmp_path / "inbox"))
    monkeypatch.setenv("ARCHIVE_DIR", str(tmp_path / "archive"))
    monkeypatch.setenv("VAULT_DIR", str(tmp_path / "vault"))
    monkeypatch.setenv("DB_PATH", str(tmp_path / "tasks.db"))
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("OWNER_VOICEPRINT", str(tmp_path / "models" / "owner.npy"))

    store = MemoryStore(tmp_path / "memory.db")
    md_path = tmp_path / "vault" / "episodes" / "social" / "2026-12-11-chat.md"
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("# chat", encoding="utf-8")
    store.upsert_memory(
        recorded_date="2026-12-11",
        source_name="TX02_MIC006_20261211_120424_orig.wav",
        scene="social",
        duration_sec=120.0,
        speakers=["我本人", "曹昕宇"],
        bookmarks=[],
        summary="和曹昕宇聊了录音 App",
        transcript="[12:04] [我本人] 最近在做自己的APP",
        markdown_path=md_path,
    )

    # 1. search --json
    assert cli_main(["search", "曹昕宇", "--json"]) == 0
    search_data = json.loads(capsys.readouterr().out)
    assert search_data["count"] == 1
    assert search_data["results"][0]["date"] == "2026-12-11"

    # 2. day --json
    assert cli_main(["day", "2026-12-11", "--json"]) == 0
    day_data = json.loads(capsys.readouterr().out)
    assert day_data["date"] == "2026-12-11"
    assert day_data["count"] == 1

    # 3. status --json
    assert cli_main(["status", "--json"]) == 0
    status_data = json.loads(capsys.readouterr().out)
    assert status_data["memory"]["total_memories"] == 1
