"""测试 HTTP Range 音频流（鉴权/200/206/416/路径安全）与未知声纹聚类一键认人."""

from __future__ import annotations

import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from core.asr_diarize import save_owner_voiceprint
from core.memory import MemoryStore
from core.settings import load_config
from core.voiceprint_discovery import discover_unknown_speakers, enroll_discovered_cluster
from core.web_server import create_web_server


def _seed_audio_memory(store: MemoryStore, config, *, source_name: str = "talk.wav", date_str: str = "2026-12-20") -> int:
    config.paths.ensure_dirs()
    md = config.paths.vault / "episodes" / "social" / f"{date_str}-{source_name}.md"
    md.parent.mkdir(parents=True, exist_ok=True)
    tr = "\n".join(
        [
            "[00:01] [UNKNOWN] 第一句测试对话",
            "[00:05] [UNKNOWN] 第二句测试对话",
            "[00:10] [UNKNOWN] 第三句测试对话",
            "[00:15] [他人] 另一个人第一句",
            "[00:20] [他人] 另一个人第二句",
            "[00:25] [他人] 另一个人第三句",
            "[00:30] [UNKNOWN] 随机背景噪音",
        ]
    )
    md.write_text(f"# {source_name}\n\n```text\n{tr}\n```\n", encoding="utf-8")
    return store.upsert_memory(
        recorded_date=date_str,
        source_name=source_name,
        scene="social",
        duration_sec=40.0,
        speakers=[],
        bookmarks=[],
        summary="",
        transcript=tr,
        markdown_path=md,
    )


def _http_req(url: str, *, method: str = "GET", headers: dict[str, str] | None = None):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(url, method=method, headers=headers or {})
    try:
        with opener.open(req, timeout=5) as resp:
            return resp.status, dict(resp.headers.items()), resp.read()
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers.items()), err.read()


def test_audio_range_stream_and_auth_enforcement(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("INBOX_DIR", str(tmp_path / "inbox"))
    monkeypatch.setenv("ARCHIVE_DIR", str(tmp_path / "archive"))
    monkeypatch.setenv("VAULT_DIR", str(tmp_path / "vault"))
    monkeypatch.setenv("DB_PATH", str(tmp_path / "tasks.db"))
    monkeypatch.setenv("WEB_AUTH_TOKEN", "secret-tok-123")
    config = load_config()
    store = MemoryStore(config.paths.memory_db)
    mem_id = _seed_audio_memory(store, config)

    opus_path = config.paths.archive / "talk.opus"
    payload = b"OggS" + bytes(range(256)) * 8  # 2052 bytes
    opus_path.write_bytes(payload)

    server = create_web_server(store, config, host="127.0.0.1", port=0)
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        base = f"http://127.0.0.1:{port}"

        # 无 token 时被拒绝（401）
        st, _, _ = _http_req(f"{base}/api/audio/{mem_id}")
        assert st == 401

        # HEAD + ?token= 正常返回 200 与 Accept-Ranges
        st, hdrs, body = _http_req(f"{base}/api/audio/{mem_id}?token=secret-tok-123", method="HEAD")
        assert st == 200
        assert hdrs.get("Accept-Ranges") == "bytes"
        assert hdrs.get("Content-Length") == str(len(payload))
        assert body == b""

        # GET 全量返回 200
        st, hdrs, body = _http_req(f"{base}/api/audio/{mem_id}?token=secret-tok-123")
        assert st == 200
        assert hdrs.get("Content-Type") == "audio/ogg"
        assert body == payload

        # GET Range 返回 206 Partial Content
        st, hdrs, body = _http_req(
            f"{base}/api/audio/{mem_id}",
            headers={"X-Token": "secret-tok-123", "Range": "bytes=100-199"},
        )
        assert st == 206
        assert hdrs.get("Content-Range") == f"bytes 100-199/{len(payload)}"
        assert body == payload[100:200]

        # 越界 Range 返回 416
        st, hdrs, _ = _http_req(
            f"{base}/api/audio/{mem_id}?token=secret-tok-123",
            headers={"Range": "bytes=99999-100000"},
        )
        assert st == 416
        assert hdrs.get("Content-Range") == f"bytes */{len(payload)}"

        # 不存在的 memory_id 返回 404
        st, _, _ = _http_req(f"{base}/api/audio/99999?token=secret-tok-123")
        assert st == 404
    finally:
        server.shutdown()
        server.server_close()


def test_voiceprint_discovery_clustering_and_one_click_enroll(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("INBOX_DIR", str(tmp_path / "inbox"))
    monkeypatch.setenv("ARCHIVE_DIR", str(tmp_path / "archive"))
    monkeypatch.setenv("VAULT_DIR", str(tmp_path / "vault"))
    monkeypatch.setenv("DB_PATH", str(tmp_path / "tasks.db"))
    monkeypatch.setenv("OWNER_VOICEPRINT", str(tmp_path / "models" / "owner_voiceprint.npy"))
    config = load_config()
    store = MemoryStore(config.paths.memory_db)
    mem_id = _seed_audio_memory(store, config)

    # 注册一个已知的本人声纹（维度 0）
    v_owner = np.zeros(192, dtype=np.float32)
    v_owner[0] = 1.0
    save_owner_voiceprint(config.asr.voiceprint_path, v_owner)

    # 构造两个未知说话人簇（维度 1 和维度 2）+ 1 个孤立噪音（维度 3）
    def _v(dim: int, jitter: float = 0.0) -> bytes:
        arr = np.zeros(192, dtype=np.float32)
        arr[dim] = 1.0
        arr[10] = jitter
        arr /= np.linalg.norm(arr)
        return arr.tobytes()

    store.save_utterance_voiceprints(
        mem_id,
        [
            (0, 1.0, 4.0, _v(1, 0.02)),
            (1, 5.0, 8.0, _v(1, 0.04)),
            (2, 10.0, 13.0, _v(1, -0.02)),
            (3, 15.0, 18.0, _v(2, 0.01)),
            (4, 20.0, 23.0, _v(2, -0.03)),
            (5, 25.0, 28.0, _v(2, 0.03)),
            (6, 30.0, 32.0, _v(3, 0.0)),
        ],
    )

    clusters = discover_unknown_speakers(store, config, days=0, min_cluster_size=3)
    assert len(clusters) == 2
    assert all(c.sample_count == 3 for c in clusters)
    assert all(c.consistency > 0.95 for c in clusters)
    assert all(len(c.representatives) == 3 for c in clusters)

    # 一键认人第一个簇为“严沁”并自动秒级重标历史
    target_cluster = next(c for c in clusters if "第一句测试对话" in c.representatives[0].text or any("第一句测试对话" in r.text for r in c.representatives))
    enroll_res = enroll_discovered_cluster(
        store,
        config,
        name="严沁",
        sample_ids=target_cluster.sample_ids,
        relabel_after=True,
    )
    assert enroll_res["speaker"] == "严沁"
    assert enroll_res["used_samples"] == 3
    assert enroll_res["relabeled_memories"] == 1
    assert Path(enroll_res["voiceprint_path"]).is_file()

    # 重标后 memory.db 中已更新为 [严沁]，且再次发现只剩 1 个未知簇
    updated = store.get_memory(mem_id)
    assert updated is not None
    assert "[严沁] 第一句测试对话" in updated.transcript
    remaining = discover_unknown_speakers(store, config, days=0, min_cluster_size=3)
    assert len(remaining) == 1
