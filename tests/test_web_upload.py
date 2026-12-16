"""M9 局域网音频上传与手机补位测试."""

from __future__ import annotations

import json
import threading
from dataclasses import replace
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

import pytest

from core.audio_source import SourceKind, read_source_meta
from core.memory import MemoryStore
from core.settings import load_config
from core.web_server import create_web_server


def test_web_upload_raw_multipart_and_dedup(tmp_path: Path) -> None:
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

    server = create_web_server(store, cfg, host="127.0.0.1", port=0)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    opener = build_opener(ProxyHandler({}))
    try:
        # 1. 原始二进制上传（适配 iOS 快捷指令 / curl）
        payload1 = b"RIFF-phone-voice-note-1"
        req1 = Request(
            f"http://127.0.0.1:{port}/api/upload?filename=walk_note.wav",
            data=payload1,
            headers={"Content-Type": "application/octet-stream"},
            method="POST",
        )
        with opener.open(req1, timeout=5) as resp:
            r1 = json.loads(resp.read().decode("utf-8"))
            assert r1["deduplicated"] is False
            assert r1["filename"] == "walk_note.wav"
            assert r1["task_id"] is not None

        saved_path = paths.inbox / "walk_note.wav"
        assert saved_path.read_bytes() == payload1
        assert list(paths.inbox.glob("*.part")) == []
        assert read_source_meta(saved_path).source_kind == SourceKind.PHONE_UPLOAD.value

        # 2. 相同内容重复上传自动 MD5 去重
        req_dup = Request(
            f"http://127.0.0.1:{port}/api/upload?filename=renamed.wav",
            data=payload1,
            headers={"Content-Type": "application/octet-stream"},
            method="POST",
        )
        with opener.open(req_dup, timeout=5) as resp:
            r_dup = json.loads(resp.read().decode("utf-8"))
            assert r_dup["deduplicated"] is True

        # 3. multipart/form-data 表单上传（适配浏览器）
        boundary = "----HabBoundary7788"
        mp_body = (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="file"; filename="ios_clip.m4a"\r\n'
            "Content-Type: audio/mp4\r\n\r\n"
        ).encode("utf-8") + b"M4A-FAKE-DATA" + f"\r\n--{boundary}--\r\n".encode("utf-8")
        req_mp = Request(
            f"http://127.0.0.1:{port}/api/upload",
            data=mp_body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        with opener.open(req_mp, timeout=5) as resp:
            r_mp = json.loads(resp.read().decode("utf-8"))
            assert r_mp["filename"] == "ios_clip.m4a"
            assert r_mp["deduplicated"] is False

        # 4. 非法扩展名拒绝
        req_bad = Request(
            f"http://127.0.0.1:{port}/api/upload?filename=evil.exe",
            data=b"MZ",
            headers={"Content-Type": "application/octet-stream"},
            method="POST",
        )
        with pytest.raises(HTTPError) as exc_info:
            opener.open(req_bad, timeout=5)
        assert exc_info.value.code == 400

        # 5. 缺少 memory_id 返回 400 而非 404
        req_missing = Request(
            f"http://127.0.0.1:{port}/api/speakers/assign",
            data=json.dumps({"old_label": "UNKNOWN", "new_name": "老王"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(HTTPError) as exc_missing:
            opener.open(req_missing, timeout=5)
        assert exc_missing.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=3)


def test_web_write_auth_token_enforcement(tmp_path: Path) -> None:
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
    cfg = replace(cfg, paths=paths, web_auth_token="secret-lan-token")
    store = MemoryStore(paths.memory_db)

    server = create_web_server(store, cfg, host="127.0.0.1", port=0)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    opener = build_opener(ProxyHandler({}))
    try:
        # GET 只读接口免鉴权
        with opener.open(f"http://127.0.0.1:{port}/api/health", timeout=5) as resp:
            assert resp.status == 200

        # POST 写接口无 Token 返回 401
        req_unauth = Request(
            f"http://127.0.0.1:{port}/api/upload?filename=a.wav",
            data=b"RIFF",
            headers={"Content-Type": "application/octet-stream"},
            method="POST",
        )
        with pytest.raises(HTTPError) as exc_auth:
            opener.open(req_unauth, timeout=5)
        assert exc_auth.value.code == 401

        # 携带 Bearer Token 通过
        req_ok = Request(
            f"http://127.0.0.1:{port}/api/upload?filename=a.wav",
            data=b"RIFF",
            headers={
                "Content-Type": "application/octet-stream",
                "Authorization": "Bearer secret-lan-token",
            },
            method="POST",
        )
        with opener.open(req_ok, timeout=5) as resp:
            assert resp.status == 200
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=3)
