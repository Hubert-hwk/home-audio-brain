"""M10 多渠道 Webhook 推送与每日简报定时调度测试."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from core.cli import main as cli_main
from core.memory import MemoryStore
from core.notifier import (
    DailyDigestScheduler,
    Notifier,
    build_channel_request,
    build_daily_digest_message,
    sanitize_for_push,
)
from core.settings import NotifyConfig, load_config


class _FakeResponse:
    def __init__(self, status: int = 200) -> None:
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *_args) -> None:
        return None


def test_build_channel_requests_and_redaction() -> None:
    raw = "摘要内容\n<details><summary>原始转写</summary>\n秘密原文\n</details>\n```text\n原文\n```"
    clean = sanitize_for_push(raw, summary_only=True)
    assert "秘密原文" not in clean
    assert "摘要内容" in clean

    u1, p1 = build_channel_request(
        NotifyConfig("feishu", "https://feishu.test/hook", "", "", ""),
        title="日报",
        body="内容",
    )
    assert u1 == "https://feishu.test/hook"
    assert p1["msg_type"] == "text"

    u2, p2 = build_channel_request(
        NotifyConfig("wecom", "", "", "", "", wecom_webhook="https://wecom.test/hook"),
        title="日报",
        body="内容",
    )
    assert p2["msgtype"] == "markdown"

    u3, p3 = build_channel_request(
        NotifyConfig("telegram", "", "", "TOKEN123", "CHAT9"),
        title="日报",
        body="内容",
    )
    assert "botTOKEN123/sendMessage" in u3
    assert p3["chat_id"] == "CHAT9"

    _, p4 = build_channel_request(
        NotifyConfig("bark", "", "https://api.day.app/KEY", "", ""),
        title="日报",
        body="内容",
    )
    assert p4["title"] == "日报"

    _, p5 = build_channel_request(
        NotifyConfig("webhook", "", "", "", "", generic_webhook="https://hook.test/in"),
        title="日报",
        body="内容",
        date_str="2026-12-16",
    )
    assert p5["date"] == "2026-12-16"


def test_notifier_retry_and_privacy_masking(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "memory.db")
    md1 = tmp_path / "pub.md"
    md1.write_text("# pub", encoding="utf-8")
    md2 = tmp_path / "priv.md"
    md2.write_text("# priv", encoding="utf-8")

    store.upsert_memory(
        recorded_date="2026-12-16",
        source_name="pub.wav",
        scene="monologue",
        duration_sec=60.0,
        speakers=["我"],
        bookmarks=[],
        summary="今天散步想出了新架构",
        transcript="散步",
        markdown_path=md1,
        private=False,
    )
    priv_id = store.upsert_memory(
        recorded_date="2026-12-16",
        source_name="priv.wav",
        scene="monologue",
        duration_sec=30.0,
        speakers=["我"],
        bookmarks=[],
        summary="银行密码 123456",
        transcript="密码",
        markdown_path=md2,
        private=True,
    )
    store.add_commitment(owner="我", content="整理架构文档", due_hint="明天")
    store.add_commitment(memory_id=priv_id, owner="我", content="转移绝密密码")

    title, body = build_daily_digest_message("2026-12-16", store=store, summary_only=True)
    assert "2026-12-16" in title
    assert "新架构" in body
    assert "123456" not in body
    assert "转移绝密密码" not in body
    assert "脱敏" in body
    assert "整理架构文档" in body

    attempts = [0]

    def flaky_urlopen(_req, timeout=10):
        attempts[0] += 1
        if attempts[0] == 1:
            raise OSError("temporary network glitch")
        return _FakeResponse(200)

    notifier = Notifier(
        NotifyConfig("feishu", "https://feishu.test/hook", "", "", ""),
        urlopen_fn=flaky_urlopen,
        max_retries=2,
        retry_delay_sec=0.0,
    )
    res = notifier.send(title, body, date_str="2026-12-16")
    assert res.sent is True
    assert attempts[0] == 2


def test_daily_digest_scheduler_idempotent_and_cli_push(tmp_path: Path, monkeypatch, capsys) -> None:
    cfg = load_config()
    paths = replace(
        cfg.paths,
        inbox=tmp_path / "inbox",
        archive=tmp_path / "archive",
        vault=tmp_path / "vault",
        db=tmp_path / "tasks.db",
        models=tmp_path / "models",
    )
    paths.ensure_dirs()
    notify = NotifyConfig("webhook", "", "", "", "", generic_webhook="https://hook.test/daily")
    cfg = replace(cfg, paths=paths, notify=notify, daily_summary_time="22:30")

    store = MemoryStore(paths.memory_db)
    md = paths.vault / "d.md"
    md.write_text("# d", encoding="utf-8")
    store.upsert_memory(
        recorded_date="2026-12-16",
        source_name="walk.wav",
        scene="monologue",
        duration_sec=40.0,
        speakers=["我"],
        bookmarks=[],
        summary="完成今日规划",
        transcript="完成今日规划",
        markdown_path=md,
    )

    sent_payloads: list[dict] = []

    def fake_urlopen(req, timeout=10):
        sent_payloads.append(json.loads(req.data.decode("utf-8")))
        return _FakeResponse(200)

    # 22:29 不触发
    sched_early = DailyDigestScheduler(
        cfg,
        store=store,
        notifier=Notifier(notify, urlopen_fn=fake_urlopen, retry_delay_sec=0.0),
        use_llm=False,
        now_fn=lambda: datetime(2026, 12, 16, 22, 29),
    )
    assert sched_early.tick_once() is None
    assert len(sent_payloads) == 0

    # 22:30 触发一次，第二次同日不重复推送
    sched_due = DailyDigestScheduler(
        cfg,
        store=store,
        notifier=Notifier(notify, urlopen_fn=fake_urlopen, retry_delay_sec=0.0),
        use_llm=False,
        now_fn=lambda: datetime(2026, 12, 16, 22, 30),
    )
    r1 = sched_due.tick_once()
    assert r1 is not None and r1.sent is True
    assert sched_due.tick_once() is None
    assert len(sent_payloads) == 1

    # CLI daily --date 2026-12-16 --no-llm --push（无网络时优雅提示而不崩溃）
    monkeypatch.setenv("INBOX_DIR", str(paths.inbox))
    monkeypatch.setenv("ARCHIVE_DIR", str(paths.archive))
    monkeypatch.setenv("VAULT_DIR", str(paths.vault))
    monkeypatch.setenv("DB_PATH", str(paths.db))
    monkeypatch.setenv("MODEL_DIR", str(paths.models))
    monkeypatch.setenv("OWNER_VOICEPRINT", str(paths.models / "owner.npy"))
    monkeypatch.setenv("NOTIFY_CHANNEL", "none")

    assert cli_main(["daily", "--date", "2026-12-16", "--no-llm", "--push"]) == 0
    out = capsys.readouterr().out
    assert "每日语音日记已生成" in out
