"""个人记忆 FTS5 索引、每日语音日记与本地 MCP Server 测试."""

from __future__ import annotations

import io
import json
from pathlib import Path

from core.mcp_server import MemoryMcpServer, serve_stdio
from core.memory import MemoryStore, generate_daily_journal
from core.settings import (
    AsrConfig,
    AudioConfig,
    Config,
    LlmConfig,
    NotifyConfig,
    PathsConfig,
    StorageConfig,
    UsbConfig,
    VadConfig,
)


def _make_config(tmp_path: Path) -> Config:
    paths = PathsConfig(
        inbox=tmp_path / "inbox",
        archive=tmp_path / "archive",
        vault=tmp_path / "vault",
        db=tmp_path / "tasks.db",
        models=tmp_path / "models",
    )
    paths.ensure_dirs()
    return Config(
        paths=paths,
        storage=StorageConfig(hot_retention_days=30, archive_format="opus", opus_bitrate=32),
        audio=AudioConfig(highpass_hz=85, loudness_mode="loudnorm", loudness_target_lufs=-16.0),
        vad=VadConfig(
            threshold=0.5,
            min_silence_sec=0.5,
            min_speech_sec=0.25,
            padding_ms=250,
            max_chunk_sec=30,
        ),
        asr=AsrConfig(
            device="cpu",
            asr_model="FunAudioLLM/SenseVoiceSmall",
            asr_use_vad=False,
            voiceprint_path=paths.models / "owner.npy",
            voiceprint_threshold=0.72,
            voiceprint_unknown_floor=0.55,
            model_idle_unload_sec=300,
        ),
        llm=LlmConfig(
            provider="cloud",
            cloud_base_url="https://api.example.com/v1",
            cloud_api_key="",
            cloud_model="deepseek-chat",
            ollama_base_url="http://127.0.0.1:11434",
            ollama_model="qwen2.5:7b",
            private_keywords=["私密"],
            map_chunk_chars=8000,
        ),
        notify=NotifyConfig(
            channel="none",
            feishu_webhook="",
            bark_url="",
            telegram_bot_token="",
            telegram_chat_id="",
        ),
        usb=UsbConfig(volume_labels=["DJI"], poll_interval_sec=3, notify_on_complete=True),
        daily_summary_time="22:30",
        encrypt_sensitive=False,
        trace_audio_source=True,
    )


def _seed_store(tmp_path: Path) -> MemoryStore:
    store = MemoryStore(tmp_path / "memory.db")
    store.upsert_memory(
        recorded_date="2026-12-08",
        source_name="walk_morning.wav",
        scene="monologue",
        duration_sec=180.0,
        speakers=["我"],
        bookmarks=["[00:12] [我] 记一下：语言输入是最高效的日记方式"],
        summary="散步时思考个人 AI 记忆库的设计方向。",
        transcript="[00:12] [我] 记一下：语言输入是最高效的日记方式。",
        markdown_path=tmp_path / "vault" / "episodes" / "monologue" / "walk.md",
        created_at=1796700000.0,
    )
    store.upsert_memory(
        recorded_date="2026-12-08",
        source_name="dinner_friends.wav",
        scene="social",
        duration_sec=1200.0,
        speakers=["我", "老王"],
        bookmarks=[],
        summary="和老王去吃了重庆火锅，聊到周末去爬山。",
        transcript="[00:05] [老王] 这家火锅底料很香，周末一起去爬山吧。",
        markdown_path=tmp_path / "vault" / "episodes" / "social" / "dinner.md",
        created_at=1796720000.0,
    )
    return store


def test_memory_store_chinese_search_and_filters(tmp_path: Path) -> None:
    store = _seed_store(tmp_path)

    # 2 字中文短词（走 LIKE 兜底）
    r_short = store.search("火锅")
    assert len(r_short) == 1
    assert r_short[0].source_name == "dinner_friends.wav"

    # >= 3 字中文词（走 FTS5 trigram）
    r_long = store.search("语言输入")
    assert len(r_long) == 1
    assert r_long[0].scene == "monologue"

    # 按说话人过滤
    r_spk = store.search("", speaker="老王")
    assert len(r_spk) == 1
    assert "老王" in r_spk[0].speakers

    # 统计
    st = store.stats()
    assert st["total_memories"] == 2
    assert st["by_scene"]["monologue"] == 1
    assert st["by_scene"]["social"] == 1


def test_generate_offline_daily_journal(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    store = _seed_store(tmp_path)
    out = generate_daily_journal(
        "2026-12-08", memory_store=store, config=cfg, use_llm=False
    )
    assert out.is_file()
    assert out.parent.name == "daily"
    text = out.read_text(encoding="utf-8")
    assert "type: daily-journal" in text
    assert "# 2026-12-08 语音日记" in text
    assert "今日口头标记" in text
    assert "重庆火锅" in text
    assert "[[walk]]" in text
    assert "[[dinner]]" in text


def test_mcp_server_protocol_and_tools(tmp_path: Path) -> None:
    store = _seed_store(tmp_path)
    server = MemoryMcpServer(store)

    init_resp = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["name"] == "home-audio-brain-memory"

    # 通知无 id，不回包
    assert server.handle_request({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

    list_resp = server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert list_resp is not None
    tool_names = {t["name"] for t in list_resp["result"]["tools"]}
    assert {
        "search_voice_memory",
        "get_day_memories",
        "list_recent_memories",
        "get_memory_stats",
        "list_open_commitments",
        "get_person_history",
    }.issubset(tool_names)

    call_resp = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "search_voice_memory",
                "arguments": {"query": "火锅", "include_transcript": True},
            },
        }
    )
    assert call_resp is not None
    assert call_resp["result"]["isError"] is False
    payload = json.loads(call_resp["result"]["content"][0]["text"])
    assert payload["count"] == 1
    assert payload["results"][0]["source_name"] == "dinner_friends.wav"

    # stdio 端到端冒烟
    in_buf = io.StringIO(
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 9,
                "method": "tools/call",
                "params": {"name": "get_memory_stats", "arguments": {}},
            }
        )
        + "\n"
    )
    out_buf = io.StringIO()
    serve_stdio(store, stdin=in_buf, stdout=out_buf)
    stdio_resp = json.loads(out_buf.getvalue().strip())
    assert stdio_resp["id"] == 9
    stats_payload = json.loads(stdio_resp["result"]["content"][0]["text"])
    assert stats_payload["total_memories"] == 2
