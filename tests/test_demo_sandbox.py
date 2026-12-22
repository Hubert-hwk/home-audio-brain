"""零硬件交互式 Demo 沙盒（core/demo.py & `audio-brain demo`）全链路测试."""

from __future__ import annotations

import json
import threading
import urllib.request
import wave
from datetime import date
from pathlib import Path

import pytest

from core.cli import main as cli_main
from core.demo import (
    DEMO_MARKER_FILENAME,
    DemoSandboxError,
    build_demo_config,
    seed_demo_sandbox,
    validate_sandbox_dir,
)
from core.memory import MemoryStore
from core.settings import PROJECT_ROOT
from core.web_server import create_web_server


def _direct_opener() -> urllib.request.OpenerDirector:
    """绕过系统 HTTP 代理直连 127.0.0.1."""
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def test_seed_demo_sandbox_creates_complete_playable_dataset(tmp_path: Path) -> None:
    sandbox = tmp_path / "demo_box"
    # 故意选择周一（2026-12-21）验证周一场景下本周依然丰满
    ref = date(2026, 12, 21)
    report = seed_demo_sandbox(sandbox, reference_date=ref)

    assert report.memories_count == 7
    assert report.audio_files_count == 7
    assert report.commitments_count == 5
    assert report.unknown_clusters_expected == 2
    assert report.daily_journals_count == 2
    assert (sandbox / DEMO_MARKER_FILENAME).is_file()

    cfg = build_demo_config(sandbox)
    assert cfg.asr.voiceprint_path.is_file()
    assert (cfg.paths.voiceprints_dir / "林溪.npy").is_file()
    assert cfg.paths.effective_hotwords_path.is_file()

    store = MemoryStore(cfg.paths.memory_db)
    memories = store.list_recent(limit=20)
    assert len(memories) == 7

    # 校验每个合成 WAV 均可被 wave 打开且时长 >= duration_sec - 0.2
    for mem in memories:
        wav_path = cfg.paths.archive / mem.source_name
        assert wav_path.is_file(), f"缺少合成 WAV：{wav_path}"
        with wave.open(str(wav_path), "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2
            assert wf.getframerate() == 16000
            actual_sec = wf.getnframes() / float(wf.getframerate())
            assert actual_sec >= mem.duration_sec - 0.2
        # 每段记忆都预缓存了逐句 192 维向量
        uvps = store.get_utterance_voiceprints(mem.id)
        assert len(uvps) == len([line for line in mem.transcript.splitlines() if line.strip()])


def test_seed_demo_sandbox_is_idempotent_on_same_keep_dir(tmp_path: Path) -> None:
    sandbox = tmp_path / "demo_repeat"
    ref = date(2026, 12, 21)
    seed_demo_sandbox(sandbox, reference_date=ref)
    seed_demo_sandbox(sandbox, reference_date=ref)

    cfg = build_demo_config(sandbox)
    store = MemoryStore(cfg.paths.memory_db)
    assert len(store.list_recent(limit=50)) == 7
    assert len(store.list_commitments(status="all", limit=50)) == 5


def test_validate_sandbox_dir_blocks_real_data_and_unmarked_dirs(tmp_path: Path) -> None:
    # 严禁触碰真实 data/ 或 models/
    with pytest.raises(DemoSandboxError):
        validate_sandbox_dir(PROJECT_ROOT / "data")
    with pytest.raises(DemoSandboxError):
        validate_sandbox_dir(PROJECT_ROOT / "data" / "sub_demo")
    with pytest.raises(DemoSandboxError):
        validate_sandbox_dir(PROJECT_ROOT / "models")

    # 非空但缺少沙盒标记的自定义目录也必须拦截
    foreign = tmp_path / "user_important_dir"
    foreign.mkdir()
    (foreign / "memory.db").write_bytes(b"precious")
    with pytest.raises(DemoSandboxError):
        validate_sandbox_dir(foreign)


def test_build_demo_config_ignores_real_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("WEB_AUTH_TOKEN", "secret-prod-token")
    monkeypatch.setenv("CLOUD_API_KEY", "sk-prod-key")
    monkeypatch.setenv("INBOX_DIR", str(tmp_path / "real_inbox"))

    sandbox = tmp_path / "isolated_demo"
    cfg = build_demo_config(sandbox)
    assert cfg.web_auth_token == ""
    assert cfg.llm.cloud_api_key == ""
    assert cfg.paths.inbox == (sandbox / "inbox").resolve()
    assert cfg.embedding.provider == "none"


def test_demo_web_server_e2e_audio_discovery_digest_and_delete(tmp_path: Path) -> None:
    sandbox = tmp_path / "e2e_demo"
    # 使用真实今天，确保 /api/digest?week=current 与 /api/speakers/discover?days=14 命中当前窗口
    seed_demo_sandbox(sandbox)
    cfg = build_demo_config(sandbox)
    store = MemoryStore(cfg.paths.memory_db)

    server = create_web_server(store, cfg, host="127.0.0.1", port=0, demo_mode=True)
    port = server.server_address[1]
    base = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    opener = _direct_opener()

    try:
        # 1. /api/stats 返回 demo_mode=True
        with opener.open(f"{base}/api/stats") as resp:
            stats = json.loads(resp.read().decode("utf-8"))
        assert stats["demo_mode"] is True
        assert stats["total_memories"] == 7
        assert "我" in stats["registered_voiceprints"]
        assert "林溪" in stats["registered_voiceprints"]

        # 2. HTTP 206 Range 播放所有 7 段 WAV 音频
        all_mems = store.list_recent(limit=20)
        for mem in all_mems:
            req = urllib.request.Request(
                f"{base}/api/audio/{mem.id}",
                headers={"Range": "bytes=0-4095"},
            )
            with opener.open(req) as resp:
                assert resp.status == 206
                assert resp.headers.get("Content-Type") == "audio/wav"
                chunk = resp.read()
                assert chunk[:4] == b"RIFF"
                assert b"WAVE" in chunk[:16]

        # 3. 未知声纹发现返回 2 个候选簇，一键认人后秒级回刷且剩余 1 簇
        with opener.open(f"{base}/api/speakers/discover?days=14&min_samples=3") as resp:
            disc = json.loads(resp.read().decode("utf-8"))
        assert disc["count"] == 2
        first_cluster = disc["clusters"][0]
        assert first_cluster["consistency"] >= 0.80

        enroll_req = urllib.request.Request(
            f"{base}/api/speakers/discover/enroll",
            data=json.dumps(
                {
                    "name": "陈默",
                    "sample_ids": first_cluster["sample_ids"],
                    "relabel": True,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(enroll_req) as resp:
            enroll_res = json.loads(resp.read().decode("utf-8"))
        assert enroll_res["speaker"] == "陈默"
        assert enroll_res["relabeled_memories"] >= 1
        assert (cfg.paths.voiceprints_dir / "陈默.npy").is_file()

        with opener.open(f"{base}/api/speakers/discover?days=14&min_samples=3") as resp:
            disc_after = json.loads(resp.read().decode("utf-8"))
        assert disc_after["count"] == 1

        # 4. 周度复盘包含本周记录、情绪光谱、高光、逾期与拖延承诺
        with opener.open(f"{base}/api/digest?week=current") as resp:
            digest = json.loads(resp.read().decode("utf-8"))
        assert digest["overview"]["total_memories"] >= 3
        assert digest["mood"]["overall"]["total_utterances"] >= 8
        assert len(digest["mood"]["highlights"]) >= 1
        assert digest["commitment_radar"]["overdue_count"] >= 1
        assert digest["commitment_radar"]["aging_count"] >= 1
        assert digest["commitment_radar"]["done_in_period"] >= 1

        # 5. 沙盒内隐私抹除安全生效
        victim_id = all_mems[-1].id
        del_req = urllib.request.Request(
            f"{base}/api/memory/{victim_id}?delete_audio=true",
            method="DELETE",
        )
        with opener.open(del_req) as resp:
            del_res = json.loads(resp.read().decode("utf-8"))
        assert del_res["deleted_id"] == victim_id
        assert store.get_memory(victim_id) is None
    finally:
        server.shutdown()
        server.server_close()


def test_cli_demo_seed_only_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    target = tmp_path / "cli_demo_box"
    rc = cli_main(["demo", "--seed-only", "--keep-dir", str(target), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert Path(payload["sandbox_dir"]) == target.resolve()
    assert payload["memories_count"] == 7
    assert payload["audio_files_count"] == 7
    assert payload["unknown_clusters_expected"] == 2


def test_demo_read_only_blocks_writes_but_allows_audio(tmp_path: Path) -> None:
    import urllib.error

    sandbox = tmp_path / "demo_ro"
    seed_demo_sandbox(sandbox, reference_date=date(2026, 12, 21))
    cfg = build_demo_config(sandbox)
    store = MemoryStore(cfg.paths.memory_db)
    server = create_web_server(store, cfg, host="127.0.0.1", port=0, demo_mode=True, read_only=True)
    port = server.server_address[1]
    base = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    opener = _direct_opener()
    try:
        # 音频试听与只读 API 正常开放
        mem_id = store.list_recent(limit=1)[0].id
        with opener.open(f"{base}/api/audio/{mem_id}") as resp:
            assert resp.status == 200
            assert resp.read(4) == b"RIFF"

        # 写操作与删除接口返回 403
        del_req = urllib.request.Request(f"{base}/api/memory/{mem_id}", method="DELETE")
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            opener.open(del_req)
        assert exc_info.value.code == 403
    finally:
        server.shutdown()
        server.server_close()


def test_trilingual_demo_sandbox_routes_zh_en_ja_content(tmp_path: Path) -> None:
    from core.demo import seed_trilingual_demo_sandbox

    ref = date(2026, 12, 22)
    sandbox = tmp_path / "demo_tri"
    _, locales = seed_trilingual_demo_sandbox(sandbox, reference_date=ref)
    cfg_zh, store_zh = locales["zh"]
    server = create_web_server(
        store_zh,
        cfg_zh,
        host="127.0.0.1",
        port=0,
        demo_mode=True,
        read_only=True,
        demo_locales=locales,
    )
    port = server.server_address[1]
    base = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    opener = _direct_opener()
    try:
        # EN 数据完全英文，不含中文日记标题
        req_en = urllib.request.Request(
            f"{base}/api/day/{ref.isoformat()}",
            headers={"X-Lang": "en"},
        )
        with opener.open(req_en) as resp:
            day_en = json.loads(resp.read().decode("utf-8"))
        assert "Today's Overview" in day_en["daily_journal"]
        assert "今日概览" not in day_en["daily_journal"]
        assert "Maya" in day_en["speakers"]

        # JA 数据完全日文
        req_ja = urllib.request.Request(
            f"{base}/api/day/{ref.isoformat()}",
            headers={"X-Lang": "ja"},
        )
        with opener.open(req_ja) as resp:
            day_ja = json.loads(resp.read().decode("utf-8"))
        assert "今日の概要" in day_ja["daily_journal"]
        assert "今日概览" not in day_ja["daily_journal"]
        assert "佐藤" in day_ja["speakers"]
    finally:
        server.shutdown()
        server.server_close()
