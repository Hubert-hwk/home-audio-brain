"""M5 系统健康状态栏与一键彻底隐私抹除测试."""

from __future__ import annotations

import json
import threading
from dataclasses import replace
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

import numpy as np

from core.memory import MemoryStore
from core.settings import load_config
from core.state import TaskStore
from core.web_server import MemoryWebApp, create_web_server


def test_health_endpoint_and_privacy_delete(tmp_path: Path) -> None:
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

    from core.audio_source import SourceMeta, write_source_meta

    task_store = TaskStore(paths.db)
    store = MemoryStore(paths.memory_db)

    raw_audio = paths.inbox / "secret.wav"
    raw_audio.write_bytes(b"RIFF")
    sidecar = write_source_meta(raw_audio, SourceMeta(source_id="pc_mic", source_kind="pc_mic"))
    task = task_store.enqueue(raw_audio)
    assert task is not None
    arch_audio = paths.archive / "secret.opus"
    arch_audio.write_bytes(b"OggS")
    md_path = paths.vault / "episodes" / "monologue" / "secret.md"
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("# secret", encoding="utf-8")
    task_store.mark_done(
        task.id,
        duration_sec=45.0,
        transcript="[00:01] [我] 银行卡密码不要保留",
        summary_path=md_path,
    )

    mid = store.upsert_memory(
        recorded_date="2026-12-16",
        source_name="secret.wav",
        scene="monologue",
        duration_sec=45.0,
        speakers=["我"],
        bookmarks=[],
        summary="银行卡密码和私人想法",
        transcript="[00:01] [我] 银行卡密码不要保留",
        markdown_path=md_path,
        private=True,
    )
    store.upsert_embedding(mid, np.array([1.0, 0.0], dtype=np.float32), "test-emb")
    store.add_commitment(memory_id=mid, owner="我", content="销毁录音")

    app = MemoryWebApp(store, cfg)
    health = app.get_health()
    assert health["status"] == "healthy"
    assert health["memories"]["total"] == 1
    assert health["memories"]["embedded"] == 1

    # HTTP 端到端 GET /api/health & DELETE /api/memory/<id>
    server = create_web_server(store, cfg, host="127.0.0.1", port=0)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    opener = build_opener(ProxyHandler({}))
    try:
        with opener.open(f"http://127.0.0.1:{port}/api/health", timeout=5) as resp:
            h_json = json.loads(resp.read().decode("utf-8"))
            assert h_json["memories"]["total"] == 1

        req = Request(f"http://127.0.0.1:{port}/api/memory/{mid}", method="DELETE")
        with opener.open(req, timeout=5) as resp:
            del_json = json.loads(resp.read().decode("utf-8"))
            assert del_json["deleted_id"] == mid
            assert len(del_json["removed_files"]) >= 3
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=3)

    # 确认 SQLite（含 FTS5/向量/承诺）、Markdown、音频全部彻底消失
    assert store.get_memory(mid) is None
    assert store.search("银行卡") == []
    assert store.list_commitments(status="all") == []
    assert store.embedding_coverage() == (0, 0)
    assert not md_path.exists()
    assert not raw_audio.exists()
    assert not sidecar.exists()
    assert not arch_audio.exists()
    assert task_store.get(task.id) is None
    assert paths.db.with_name("privacy_delete.log").is_file()
