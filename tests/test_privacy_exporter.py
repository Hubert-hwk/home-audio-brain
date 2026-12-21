"""隐私脱敏导出器（core.exporter / CLI export / Web /api/export）测试."""

from __future__ import annotations

import json
import threading
import urllib.request
from datetime import date
from pathlib import Path

import pytest

from core.cli import main as cli_main
from core.demo import build_demo_config
from core.exporter import PrivacyRedactor, export_memories, validate_export_output_path
from core.memory import MemoryStore
from core.web_server import create_web_server


def _direct_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def test_pii_redactor_consistency_priority_and_zero_false_positives() -> None:
    redactor = PrivacyRedactor(
        redact_pii=True,
        alias_speakers=False,
        extra_terms=["星海计划", "ApexLabs"],
    )

    # 覆盖全部敏感类别 + 绝不能被误伤的录音文件名、语义版本号、非 Luhn 普通长数字与 14 位时间戳
    sample = (
        "文件 TX02_MIC007_20261216_212030_orig.wav（版本号 v0.3.0，时间戳 20261216212030，普通单号 123456789012345）。\n"
        "主联系人电话 138-0013-8000，备用号 +86 13800138000（同一号码），另一位同事 13912345678，座机 010-88886666。\n"
        "邮箱 Alice.Test@Example.com，重复邮箱 alice.test@example.com。\n"
        "身份证 11010519900307123X，银行卡 4532-0151-1283-0366，内网 192.168.10.25。\n"
        "密钥 sk-proj-AbCdEf1234567890XyZ987654 与 ghp_1234567890abcdef1234567890ABCD。\n"
        "涉及内部代号星海计划与 ApexLabs 合作。"
    )
    out = redactor.redact_text(sample)

    # 1. 不应被误伤的内容必须完整保留
    assert "TX02_MIC007_20261216_212030_orig.wav" in out
    assert "v0.3.0" in out
    assert "20261216212030" in out
    assert "123456789012345" in out

    # 2. 全部敏感实体已被彻底抹除
    for raw_secret in (
        "138-0013-8000",
        "13800138000",
        "13912345678",
        "010-88886666",
        "Alice.Test@Example.com",
        "alice.test@example.com",
        "11010519900307123X",
        "4532-0151-1283-0366",
        "192.168.10.25",
        "sk-proj-AbCdEf1234567890XyZ987654",
        "ghp_1234567890abcdef1234567890ABCD",
        "星海计划",
        "ApexLabs",
    ):
        assert raw_secret not in out

    # 3. 同实体一致性编号验证
    assert out.count("[PHONE_1]") == 2  # 138-0013-8000 与 +86 13800138000 归一化一致
    assert "[PHONE_2]" in out
    assert "[PHONE_3]" in out
    assert out.count("[EMAIL_1]") == 2
    assert "[ID_1]" in out
    assert "[CARD_1]" in out
    assert "[IP_1]" in out
    assert "[SECRET_1]" in out and "[SECRET_2]" in out
    assert "[TERM_1]" in out and "[TERM_2]" in out


def _seed_export_store(tmp_path: Path) -> tuple[MemoryStore, Path]:
    box = tmp_path / "export_box"
    cfg = build_demo_config(box)
    cfg.paths.ensure_dirs()
    store = MemoryStore(cfg.paths.memory_db)

    ep_dir = cfg.paths.vault / "episodes" / "2026-12-20"
    ep_dir.mkdir(parents=True, exist_ok=True)

    m_pub = store.upsert_memory(
        recorded_date="2026-12-20",
        source_name="TX02_MIC007_20261220_101500_林溪.wav",
        scene="meeting",
        duration_sec=145.0,
        speakers=["我", "林溪", "陈默"],
        bookmarks=["发给林溪的新版接口文档，联系邮箱 linxi@demo.org"],
        summary="我们今天和林溪、陈默对齐了发布计划，我觉得节奏很稳，手机 13800138000。",
        transcript=(
            "[00:05] [我] 我们今天先把方案敲定，我觉得可以发给林溪审阅。\n"
            "[00:18] [林溪] 没问题，发我邮箱 linxi@demo.org，或者打 138-0013-8000。\n"
            "[00:34] [陈默] 我的测试 Key 是 sk-test-99887766554433221100aabb，别外传。\n"
        ),
        markdown_path=ep_dir / "pub_meeting.md",
        private=False,
    )
    store.add_commitment(
        memory_id=m_pub,
        owner="我",
        counterparty="林溪",
        content="今晚把脱敏后的文档发到 linxi@demo.org 给林溪",
        due_date="2026-12-21",
    )

    m_priv = store.upsert_memory(
        recorded_date="2026-12-20",
        source_name="priv_diary.wav",
        scene="monologue",
        duration_sec=40.0,
        speakers=["我"],
        bookmarks=["PRIVATE_EXPORT_SECRET_BM"],
        summary="PRIVATE_EXPORT_SECRET_SUMMARY 绝对不能出现在默认导出中。",
        transcript="[00:02] [我] PRIVATE_EXPORT_SECRET_LINE 银行密码独白。",
        markdown_path=ep_dir / "priv_diary.md",
        private=True,
    )
    store.add_commitment(
        memory_id=m_priv,
        owner="我",
        content="PRIVATE_EXPORT_SECRET_COMMIT 个人私密账单核对",
    )
    return store, box


def test_speaker_aliasing_protects_chinese_wo_in_prose_and_masks_all_fields(
    tmp_path: Path,
) -> None:
    store, box = _seed_export_store(tmp_path)

    res = export_memories(
        store,
        date="2026-12-20",
        output_format="markdown",
        redact=True,
        alias_speakers=True,
        reference_date=date(2026, 12, 20),
    )

    text = res.rendered_text
    assert res.episodes_count == 1
    assert res.commitments_count == 1
    assert res.withheld_private_memories == 1
    assert res.total_redactions > 0

    # 1. 私密记忆与连带承诺完全隔离
    for priv_tok in (
        "PRIVATE_EXPORT_SECRET_BM",
        "PRIVATE_EXPORT_SECRET_SUMMARY",
        "PRIVATE_EXPORT_SECRET_LINE",
        "PRIVATE_EXPORT_SECRET_COMMIT",
    ):
        assert priv_tok not in text

    # 2. 宿主机绝对路径绝不泄漏
    assert str(box) not in text
    assert "pub_meeting.md" not in text

    # 3. 说话人真名穿透脱敏 + “我们/我觉得”完好无损
    assert "林溪" not in text
    assert "陈默" not in text
    assert "linxi@demo.org" not in text
    assert "13800138000" not in text
    assert "138-0013-8000" not in text
    assert "sk-test-99887766554433221100aabb" not in text

    assert "[ME]" in text
    assert "[PERSON_A]" in text
    assert "[PERSON_B]" in text
    assert "我们今天先把方案敲定，我觉得可以发给[PERSON_A]审阅" in text
    assert "[ME]们" not in text
    assert "[ME]觉得" not in text
    assert "[00:05] [ME] " in text
    assert "[00:18] [PERSON_A] " in text
    assert "[00:34] [PERSON_B] " in text
    assert "[[ME]]" not in text
    assert "[[PERSON_A]]" not in text
    assert "TX02_MIC007_20261220_101500_[PERSON_A].wav" in text


def test_jsonl_and_txt_formats_and_zero_reverse_map_leakage(tmp_path: Path) -> None:
    store, box = _seed_export_store(tmp_path)

    res_jsonl = export_memories(
        store,
        date="2026-12-20",
        output_format="jsonl",
        redact=True,
        alias_speakers=True,
        summary_only=True,
        reference_date=date(2026, 12, 20),
    )
    rows = [json.loads(line) for line in res_jsonl.rendered_text.strip().splitlines()]
    assert rows[0]["record_type"] == "meta"
    assert rows[0]["withheld_private_memories"] == 1
    assert "PHONE" in rows[0]["redaction_counts"]

    # 确认没有宿主机路径字段，没有逆向明文映射表，summary_only=True 时 transcript 为空
    ep_rows = [r for r in rows if r["record_type"] == "episode"]
    assert len(ep_rows) == 1
    assert "markdown_path" not in ep_rows[0]
    assert ep_rows[0]["transcript"] == ""
    assert str(box) not in res_jsonl.rendered_text
    assert "13800138000" not in res_jsonl.rendered_text

    res_txt = export_memories(
        store,
        date="2026-12-20",
        output_format="txt",
        redact=True,
        alias_speakers=False,
        reference_date=date(2026, 12, 20),
    )
    assert "=== 2026-12-20" in res_txt.rendered_text
    assert "[EMAIL_1]" in res_txt.rendered_text
    assert "[SECRET_1]" in res_txt.rendered_text


def test_cli_export_and_path_overwrite_guardrails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _, box = _seed_export_store(tmp_path)
    cfg = build_demo_config(box)
    monkeypatch.setattr("core.cli.load_config", lambda: cfg)

    # 1. 安全拦截：禁止覆盖 memory.db / .env / 目录
    with pytest.raises(ValueError, match="安全拦截"):
        validate_export_output_path(cfg.paths.memory_db, protected_paths=(cfg.paths.memory_db,))
    with pytest.raises(ValueError, match="安全拦截"):
        validate_export_output_path(tmp_path / ".env")
    with pytest.raises(ValueError, match="目录"):
        validate_export_output_path(tmp_path)

    rc_blocked = cli_main(["export", "--date", "2026-12-20", "-o", str(cfg.paths.memory_db)])
    assert rc_blocked != 0
    _ = capsys.readouterr()

    # 2. 正常导出到文件（含 --redact --alias-speakers --json）
    out_md = tmp_path / "share_out.md"
    rc_ok = cli_main(
        [
            "export",
            "--date",
            "2026-12-20",
            "--redact",
            "--alias-speakers",
            "-o",
            str(out_md),
            "--json",
        ]
    )
    assert rc_ok == 0
    meta = json.loads(capsys.readouterr().out)
    assert meta["episodes_count"] == 1
    assert meta["withheld_private_memories"] == 1
    assert "rendered_text" not in meta  # 写入文件时 --json 仅返回精简元信息
    written = out_md.read_text(encoding="utf-8")
    assert "林溪" not in written
    assert "13800138000" not in written
    assert "[PHONE_1]" in written


def test_web_api_export_preview_download_and_privacy_lock(tmp_path: Path) -> None:
    store, box = _seed_export_store(tmp_path)
    cfg = build_demo_config(box)
    server = create_web_server(store, cfg, host="127.0.0.1", port=0, demo_mode=True)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    opener = _direct_opener()
    try:
        # 1. JSON 预览模式（即使 URL 传入 include_private=true 也必须被硬锁拦截）
        url = (
            f"http://127.0.0.1:{port}/api/export"
            "?date=2026-12-20&format=markdown&redact=1&alias_speakers=1&include_private=true"
        )
        with opener.open(url) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
        assert data["withheld_private_memories"] == 1
        assert "PRIVATE_EXPORT_SECRET_SUMMARY" not in data["rendered_text"]
        assert "林溪" not in data["rendered_text"]
        assert "[PERSON_A]" in data["rendered_text"]

        # 2. download=1 附件下载响应头校验
        dl_url = (
            f"http://127.0.0.1:{port}/api/export"
            "?date=2026-12-20&format=jsonl&redact=1&download=1"
        )
        with opener.open(dl_url) as resp:
            assert resp.status == 200
            cd = resp.headers.get("Content-Disposition", "")
            assert "attachment;" in cd and ".jsonl" in cd
            body = resp.read().decode("utf-8")
        assert "PRIVATE_EXPORT_SECRET_SUMMARY" not in body
        assert "sk-test-99887766554433221100aabb" not in body
    finally:
        server.shutdown()
        server.server_close()
