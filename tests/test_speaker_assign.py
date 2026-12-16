"""M4 Web 看板一键认人与声纹增量融合测试."""

from __future__ import annotations

import json
import threading
from dataclasses import replace
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

import numpy as np
import soundfile as sf

from core.asr_diarize import enroll_from_segment, load_owner_voiceprint
from core.memory import MemoryStore
from core.settings import load_config
from core.web_server import MemoryWebApp, create_web_server


def _make_app(tmp_path: Path):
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
    asr = replace(cfg.asr, voiceprint_path=paths.models / "owner_voiceprint.npy")
    cfg = replace(cfg, paths=paths, asr=asr)
    store = MemoryStore(paths.memory_db)
    return store, cfg, MemoryWebApp(store, cfg)


def test_rename_speaker_syncs_memory_markdown_and_commitments(tmp_path: Path) -> None:
    store, cfg, app = _make_app(tmp_path)
    md = cfg.paths.vault / "episodes" / "social" / "2026-12-16-chat.md"
    md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text(
        "# chat\n\n[00:02] [UNKNOWN] 下周三把文档发我\n[00:15] [我] 好的\n",
        encoding="utf-8",
    )
    mid = store.upsert_memory(
        recorded_date="2026-12-16",
        source_name="chat.wav",
        scene="social",
        duration_sec=30.0,
        speakers=["我", "UNKNOWN"],
        bookmarks=["[00:02] [UNKNOWN] 记一下：文档"],
        summary="和 [UNKNOWN] 聊了文档",
        transcript="[00:02] [UNKNOWN] 下周三把文档发我\n[00:15] [我] 好的",
        markdown_path=md,
    )
    store.add_commitment(memory_id=mid, owner="我", counterparty="UNKNOWN", content="发文档")

    res = app.assign_speaker(memory_id=mid, old_label="UNKNOWN", new_name="老王", update_voiceprint=False)
    mem = res["memory"]
    assert "老王" in mem["speakers"]
    assert "UNKNOWN" not in mem["speakers"]
    assert "[老王]" in mem["transcript"]
    assert "[老王]" in md.read_text(encoding="utf-8")

    comm = store.list_commitments(status="open", person="老王")
    assert len(comm) == 1
    assert comm[0].counterparty == "老王"


def test_enroll_from_segment_merges_voiceprint_and_http_assign(tmp_path: Path) -> None:
    store, cfg, app = _make_app(tmp_path)
    wav_path = cfg.paths.inbox / "clip.wav"
    sr = 16000
    sf.write(str(wav_path), np.zeros(sr * 6, dtype=np.float32), sr)

    md = cfg.paths.vault / "clip.md"
    md.write_text("[00:01] [UNKNOWN] 测试声音", encoding="utf-8")
    mid = store.upsert_memory(
        recorded_date="2026-12-16",
        source_name="clip.wav",
        scene="social",
        duration_sec=6.0,
        speakers=["UNKNOWN"],
        bookmarks=[],
        summary="",
        transcript="[00:01] [UNKNOWN] 测试声音",
        markdown_path=md,
    )

    # 先写一个已有老王声纹（样本数=1）
    v1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    v2 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    vp_path, cnt1 = enroll_from_segment(
        wav_path,
        start_sec=0.0,
        end_sec=4.0,
        speaker_name="老王",
        vad_config=cfg.vad,
        asr_config=cfg.asr,
        merge=True,
        extract_fn=lambda _clip, _sr: v1,
    )
    assert cnt1 == 1
    assert vp_path.is_file()

    res = app.assign_speaker(
        memory_id=mid,
        old_label="UNKNOWN",
        new_name="老王",
        update_voiceprint=True,
        enroll_fn=lambda *a, **kw: enroll_from_segment(*a, **kw, extract_fn=lambda _c, _s: v2),
    )
    assert res["voiceprint_updated"] is True
    merged = load_owner_voiceprint(vp_path)
    assert merged is not None
    # [1,0,0] 与 [0,1,0] 等权融合归一化后约为 [0.707, 0.707, 0]
    assert abs(float(merged[0]) - float(merged[1])) < 1e-5

    # HTTP POST /api/speakers/assign 往返
    server = create_web_server(store, cfg, host="127.0.0.1", port=0)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    opener = build_opener(ProxyHandler({}))
    try:
        req = Request(
            f"http://127.0.0.1:{port}/api/speakers/assign",
            data=json.dumps(
                {
                    "memory_id": mid,
                    "old_label": "老王",
                    "new_name": "王总",
                    "update_voiceprint": False,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req, timeout=5) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
            assert "王总" in payload["memory"]["speakers"]
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=3)
