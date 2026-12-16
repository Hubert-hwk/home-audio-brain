"""M2 口头承诺追踪与人物关系档案测试."""

from __future__ import annotations

import json
import threading
from datetime import date
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

from core.cli import main as cli_main
from core.mcp_server import MemoryMcpServer
from core.memory import MemoryStore
from core.pipeline import process_audio_file
from core.preprocessor import PreprocessResult
from core.asr_diarize import DiarizeResult, Utterance
from core.settings import load_config
from core.summarizer import SummaryResult, extract_commitments
from core.web_server import create_web_server


def test_extract_commitments_from_markdown_and_transcript() -> None:
    md = """## 核心共识
- 本周确定方案

## 承诺待办
- [ ] 把报价单发给老王 — 我 — 下周三
- [ ] 无
"""
    drafts = extract_commitments(
        md,
        "",
        speakers=("我", "老王"),
        reference_date=date(2026, 12, 16),  # 周三 -> 下周三 2026-12-23
    )
    assert len(drafts) == 1
    assert drafts[0].content == "把报价单发给老王"
    assert drafts[0].owner == "我"
    assert drafts[0].counterparty == "老王"
    assert drafts[0].due_date == "2026-12-23"

    # 无 LLM 时从转写兜底提取
    offline_drafts = extract_commitments(
        "",
        "[00:05] [我] 提醒我明天给张三发测试报告。",
        speakers=("我", "张三"),
        reference_date=date(2026, 12, 16),
    )
    assert len(offline_drafts) == 1
    assert offline_drafts[0].due_date == "2026-12-17"
    assert offline_drafts[0].counterparty == "张三"


def test_pipeline_populates_commitments_and_person_graph(tmp_path: Path) -> None:
    from dataclasses import replace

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
    cfg = replace(cfg, paths=paths)
    store = MemoryStore(paths.memory_db)

    src = tmp_path / "2026-12-16_meeting.wav"
    src.write_bytes(b"RIFF")

    def fake_preprocess(source: Path, **_kw):
        wav = tmp_path / "temp.asr.wav"
        wav.write_bytes(b"WAV")
        return PreprocessResult(asr_wav=wav, archive_file=tmp_path / "arch.opus", duration_sec=90.0)

    def fake_diarize(*_args, **_kwargs):
        return DiarizeResult(
            utterances=[
                Utterance(0.0, 5.0, "老王，下周三前我把报价单发你，同步一下接口方案。", "我", 0.9),
                Utterance(5.5, 9.0, "好，那我周五前确认预算。", "老王", 0.88),
            ],
            duration_sec=90.0,
            voiceprint_enabled=True,
        )

    def fake_summary(_tr, **_kw):
        return SummaryResult(
            markdown="## 承诺待办\n- [ ] 发送报价单 — 我 — 下周三\n- [ ] 确认预算 — 老王 — 周五",
            provider="cloud",
            model="test",
            private_triggered=False,
        )

    process_audio_file(
        src,
        config=cfg,
        memory_store=store,
        preprocess_fn=fake_preprocess,
        diarize_fn=fake_diarize,
        summarize_fn=fake_summary,
    )

    open_list = store.list_commitments(status="open", person="老王")
    assert len(open_list) == 2

    # 标记其中一条完成
    updated = store.update_commitment_status(open_list[0].id, "done")
    assert updated is not None and updated.status == "done"

    profile = store.get_person_profile("老王")
    assert profile["interaction_count"] == 1
    assert len(profile["open_commitments"]) == 1

    # 过去日期补传录音的相对待办日期应以录音日期为准，且保留 counterparty
    past_src = tmp_path / "2026-12-10_past.wav"
    past_src.write_bytes(b"RIFF")

    def fake_past_summary(_tr, **_kw):
        return SummaryResult(
            markdown="## 承诺待办\n- [ ] 发周报给老王 — 我 — 明天",
            provider="cloud",
            model="test",
            private_triggered=False,
        )

    process_audio_file(
        past_src,
        config=cfg,
        memory_store=store,
        preprocess_fn=fake_preprocess,
        diarize_fn=fake_diarize,
        summarize_fn=fake_past_summary,
    )
    past_comms = [c for c in store.list_commitments(status="open") if c.content == "发周报给老王"]
    assert len(past_comms) == 1
    assert past_comms[0].due_date == "2026-12-11"
    assert past_comms[0].counterparty == "老王"

    # MCP 工具验证
    mcp = MemoryMcpServer(store)
    comm_resp = mcp.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {"name": "list_open_commitments", "arguments": {"person": "老王"}},
        }
    )
    assert comm_resp is not None
    comm_payload = json.loads(comm_resp["result"]["content"][0]["text"])
    assert comm_payload["count"] == 2

    person_resp = mcp.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {"name": "get_person_history", "arguments": {"name": "老王"}},
        }
    )
    assert person_resp is not None
    person_payload = json.loads(person_resp["result"]["content"][0]["text"])
    assert person_payload["name"] == "老王"
    assert person_payload["interaction_count"] == 2


def test_commitments_and_person_web_and_cli(tmp_path: Path, monkeypatch, capsys) -> None:
    from dataclasses import replace

    monkeypatch.setenv("INBOX_DIR", str(tmp_path / "inbox"))
    monkeypatch.setenv("ARCHIVE_DIR", str(tmp_path / "archive"))
    monkeypatch.setenv("VAULT_DIR", str(tmp_path / "vault"))
    monkeypatch.setenv("DB_PATH", str(tmp_path / "tasks.db"))
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("OWNER_VOICEPRINT", str(tmp_path / "models" / "owner.npy"))

    cfg = load_config()
    cfg.paths.ensure_dirs()
    store = MemoryStore(cfg.paths.memory_db)
    md = cfg.paths.vault / "test.md"
    md.write_text("# test", encoding="utf-8")
    mid = store.upsert_memory(
        recorded_date="2026-12-16",
        source_name="chat.wav",
        scene="social",
        duration_sec=60.0,
        speakers=["我", "李四"],
        bookmarks=[],
        summary="和李四喝咖啡",
        transcript="[00:01] [李四] 周末一起爬山",
        markdown_path=md,
    )
    cid = store.add_commitment(memory_id=mid, owner="我", counterparty="李四", content="发爬山路线")

    # CLI test
    assert cli_main(["commitments", "list", "--json"]) == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["count"] == 1

    assert cli_main(["person", "李四", "--json"]) == 0
    person_out = json.loads(capsys.readouterr().out)
    assert person_out["interaction_count"] == 1

    # Web REST test
    server = create_web_server(store, cfg, host="127.0.0.1", port=0)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    opener = build_opener(ProxyHandler({}))
    try:
        req = Request(
            f"http://127.0.0.1:{port}/api/commitments/{cid}/status",
            data=json.dumps({"status": "done"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req, timeout=5) as resp:
            res = json.loads(resp.read().decode("utf-8"))
            assert res["commitment"]["status"] == "done"

        with opener.open(f"http://127.0.0.1:{port}/api/people", timeout=5) as resp:
            ppl = json.loads(resp.read().decode("utf-8"))
            assert ppl["count"] >= 2
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=3)
