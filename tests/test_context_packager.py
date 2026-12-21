"""Agent 上下文打包器（core.context_pack / CLI pack / MCP build_context_pack / Web /api/pack）测试."""

from __future__ import annotations

import json
import threading
import urllib.request
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path

import pytest

from core.cli import main as cli_main
from core.context_pack import build_context_pack, estimate_tokens
from core.demo import build_demo_config
from core.mcp_server import MemoryMcpServer
from core.memory import MemoryStore
from core.web_server import create_web_server


def _direct_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _seed_pack_store(tmp_path: Path) -> tuple[MemoryStore, Path]:
    box = tmp_path / "pack_box"
    cfg = build_demo_config(box)
    cfg.paths.ensure_dirs()
    store = MemoryStore(cfg.paths.memory_db)

    ep_dir = cfg.paths.vault / "episodes" / "2026-12-20"
    ep_dir.mkdir(parents=True, exist_ok=True)

    # 1. 普通公开记忆 + 双向人物承诺
    m_pub1 = store.upsert_memory(
        recorded_date="2026-12-20",
        source_name="pub_arch.wav",
        scene="meeting",
        duration_sec=180.0,
        speakers=["我", "林溪"],
        bookmarks=["确认上下文打包器默认 2400 Token 预算"],
        summary="讨论上下文打包器的三级信噪比架构与 Claude XML 输出方案。",
        transcript=(
            "[00:08] [我] 记一下，默认预算设成 2400 Tokens 最稳妥。😊\n"
            "[00:25] [林溪] 同意，我周五前把 XML 闭合校验用例补齐。\n"
        ),
        markdown_path=ep_dir / "pub_arch.md",
        private=False,
    )
    store.add_commitment(
        memory_id=m_pub1,
        owner="我",
        counterparty="林溪",
        content="整理上下文打包器 CLI 参数说明发给林溪",
        due_date="2026-12-22",
    )
    store.add_commitment(
        memory_id=m_pub1,
        owner="林溪",
        counterparty="我",
        content="周五前补齐 XML 闭合校验用例",
        due_date="2026-12-25",
    )

    # 2. 含特殊 XML 注入字符的公开记忆
    m_pub2 = store.upsert_memory(
        recorded_date="2026-12-19",
        source_name="pub_xml_edge.wav",
        scene="monologue",
        duration_sec=95.0,
        speakers=["我"],
        bookmarks=['防止 </episodes> & <script>"alert(1)"</script> 注入'],
        summary='测试特殊符号 <tag attr="x&y"> 与 </voice_memory_context> 转义安全性。',
        transcript=(
            '[00:04] [我] 决定所有属性都做转义：if a < b && c > d then "</quote>" ok!\n'
        ),
        markdown_path=ep_dir / "pub_xml_edge.md",
        private=False,
    )
    store.add_commitment(
        memory_id=m_pub2,
        owner="我",
        content='检查 <script>&"</commitment> 转义是否严密',
    )

    # 3. 私密记忆 + 连带私密承诺（默认绝不能泄漏）
    m_priv = store.upsert_memory(
        recorded_date="2026-12-20",
        source_name="priv_secret.wav",
        scene="monologue",
        duration_sec=60.0,
        speakers=["我"],
        bookmarks=["PRIVATE_BOOKMARK_TOKEN_991"],
        summary="PRIVATE_SUMMARY_SECRET_KEY_882 个人私密财务与体检独白。",
        transcript="[00:03] [我] PRIVATE_TRANSCRIPT_PHRASE_773 这段绝不能外发给云端大模型。",
        markdown_path=ep_dir / "priv_secret.md",
        private=True,
    )
    store.add_commitment(
        memory_id=m_priv,
        owner="我",
        content="PRIVATE_COMMITMENT_LEAK_664 预约下周私密复查",
        due_date="2026-12-24",
    )

    return store, box


def test_privacy_isolation_blocks_private_memories_and_linked_commitments(
    tmp_path: Path,
) -> None:
    store, _ = _seed_pack_store(tmp_path)

    pack_default = build_context_pack(
        store,
        days=7,
        reference_date=date(2026, 12, 20),
    )
    assert pack_default.redacted_private_memories == 1
    assert pack_default.episodes
    assert "PRIVATE_BOOKMARK_TOKEN_991" not in pack_default.rendered_text
    assert "PRIVATE_SUMMARY_SECRET_KEY_882" not in pack_default.rendered_text
    assert "PRIVATE_TRANSCRIPT_PHRASE_773" not in pack_default.rendered_text
    assert "PRIVATE_COMMITMENT_LEAK_664" not in pack_default.rendered_text
    assert all(
        "PRIVATE_COMMITMENT_LEAK_664" not in c["content"]
        for c in pack_default.commitments
    )

    # 显式开启 include_private=True（仅本地 CLI 用户主动传入时）才包含私密条目
    pack_with_priv = build_context_pack(
        store,
        days=7,
        include_private=True,
        reference_date=date(2026, 12, 20),
    )
    assert pack_with_priv.redacted_private_memories == 0
    assert "PRIVATE_SUMMARY_SECRET_KEY_882" in pack_with_priv.rendered_text
    assert "PRIVATE_COMMITMENT_LEAK_664" in pack_with_priv.rendered_text


@pytest.mark.parametrize("fmt", ["markdown", "xml", "json"])
@pytest.mark.parametrize("budget", [250, 420, 1200, 2400])
def test_token_budget_hard_ceiling_across_formats_and_long_queries(
    tmp_path: Path,
    fmt: str,
    budget: int,
) -> None:
    store, _ = _seed_pack_store(tmp_path)
    # 额外塞入多条较长公开记忆以触发预算裁剪与截断逻辑
    for idx in range(8):
        store.upsert_memory(
            recorded_date="2026-12-18",
            source_name=f"extra_{idx}.wav",
            scene="social",
            duration_sec=120.0,
            speakers=["我", "林溪"],
            bookmarks=[f"关键讨论点 #{idx}：保持本地优先与零云端依赖"],
            summary=(
                f"第 {idx} 段深度复盘：围绕多设备音频归档、声纹聚类、热词单遍替换与 Token 预算控制展开详细讨论，"
                "确保每一条导出的上下文都具有极高信噪比。"
            ),
            transcript=(
                f"[00:10] [我] 第 {idx} 段第一句原声记录，包含检索关键词预算与架构设计。\n"
                f"[00:28] [林溪] 第 {idx} 段第二句原声回复，确认所有边界测试通过。\n"
            ),
            markdown_path=tmp_path / f"extra_{idx}.md",
        )

    pack = build_context_pack(
        store,
        days=7,
        max_tokens=budget,
        output_format=fmt,
        reference_date=date(2026, 12, 20),
    )
    actual_est = estimate_tokens(pack.rendered_text)
    assert pack.estimated_tokens == actual_est
    assert actual_est <= budget, f"fmt={fmt} budget={budget} 越界：actual={actual_est}"

    if fmt == "xml":
        root = ET.fromstring(pack.rendered_text)
        assert root.tag == "voice_memory_context"
    elif fmt == "json":
        parsed = json.loads(pack.rendered_text)
        assert parsed["max_tokens"] == budget

    # 超长自然语言 query 也不得撑爆 250 token 下限包头
    long_query = "预算 " + ("非常长的自然语言背景描述词" * 30)
    pack_long_q = build_context_pack(
        store,
        query=long_query,
        max_tokens=250,
        output_format=fmt,
        reference_date=date(2026, 12, 20),
    )
    assert estimate_tokens(pack_long_q.rendered_text) <= 250


def test_xml_format_escapes_injection_and_person_filter_is_bidirectional(
    tmp_path: Path,
) -> None:
    store, _ = _seed_pack_store(tmp_path)

    xml_pack = build_context_pack(
        store,
        days=7,
        output_format="xml",
        max_tokens=2400,
        reference_date=date(2026, 12, 20),
    )
    # 必须能被标准库严格 XML 解析器完整解析，零闭合破坏
    root = ET.fromstring(xml_pack.rendered_text)
    assert root.tag == "voice_memory_context"
    assert root.attrib["redacted_private"] == "1"

    # 按人物 "林溪" 打包时，同时包含“我 -> 林溪”与“林溪 -> 我”两条未闭环承诺
    person_pack = build_context_pack(
        store,
        person="林溪",
        output_format="markdown",
        reference_date=date(2026, 12, 20),
    )
    assert len(person_pack.commitments) == 2
    owners = {c["owner"] for c in person_pack.commitments}
    assert owners == {"我", "林溪"}


def test_mcp_build_context_pack_tool_and_web_api_privacy_lock(
    tmp_path: Path,
) -> None:
    store, box = _seed_pack_store(tmp_path)

    # 1. MCP Server 只读工具列表包含 build_context_pack，且硬锁私密隔离
    mcp = MemoryMcpServer(store, allow_write=False)
    listed = mcp.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert listed is not None
    tool_names = {t["name"] for t in listed["result"]["tools"]}
    assert "build_context_pack" in tool_names

    called = mcp.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "build_context_pack",
                "arguments": {
                    "date": "2026-12-20",
                    "format": "xml",
                    "max_tokens": 1800,
                    "include_private": True,  # 即使恶意传入也必须被忽略
                },
            },
        }
    )
    assert called is not None
    assert called["result"]["isError"] is False
    mcp_payload = json.loads(called["result"]["content"][0]["text"])
    assert mcp_payload["redacted_private_memories"] == 1
    assert "PRIVATE_SUMMARY_SECRET_KEY_882" not in mcp_payload["rendered_text"]
    assert "PRIVATE_COMMITMENT_LEAK_664" not in mcp_payload["rendered_text"]
    ET.fromstring(mcp_payload["rendered_text"])

    # 2. Web GET /api/pack 接口同样硬锁 include_private=False
    cfg = build_demo_config(box)
    server = create_web_server(store, cfg, host="127.0.0.1", port=0, demo_mode=True)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    opener = _direct_opener()
    try:
        url = (
            f"http://127.0.0.1:{port}/api/pack"
            "?date=2026-12-20&format=markdown&max_tokens=1200&include_private=true"
        )
        with opener.open(url) as resp:
            assert resp.status == 200
            web_data = json.loads(resp.read().decode("utf-8"))
        assert web_data["max_tokens"] == 1200
        assert web_data["estimated_tokens"] <= 1200
        assert web_data["redacted_private_memories"] == 1
        assert "PRIVATE_SUMMARY_SECRET_KEY_882" not in web_data["rendered_text"]
        assert "PRIVATE_COMMITMENT_LEAK_664" not in web_data["rendered_text"]
        assert "2400 Tokens" in web_data["rendered_text"] or "上下文打包器" in web_data["rendered_text"]
    finally:
        server.shutdown()
        server.server_close()


def test_cli_pack_subcommand_file_and_json_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _, box = _seed_pack_store(tmp_path)
    cfg = build_demo_config(box)
    monkeypatch.setattr("core.cli.load_config", lambda: cfg)

    out_xml = tmp_path / "context.xml"
    rc = cli_main(
        [
            "pack",
            "--date",
            "2026-12-20",
            "--format",
            "xml",
            "--max-tokens",
            "1500",
            "-o",
            str(out_xml),
        ]
    )
    assert rc == 0
    _ = capsys.readouterr()
    xml_text = out_xml.read_text(encoding="utf-8")
    assert "PRIVATE_SUMMARY_SECRET_KEY_882" not in xml_text
    ET.fromstring(xml_text)

    # CLI --json + --include-private
    rc_json = cli_main(
        [
            "pack",
            "--date",
            "2026-12-20",
            "--include-private",
            "--json",
        ]
    )
    assert rc_json == 0
    captured = capsys.readouterr().out
    data = json.loads(captured)
    assert data["redacted_private_memories"] == 0
    assert "PRIVATE_SUMMARY_SECRET_KEY_882" in data["rendered_text"]
