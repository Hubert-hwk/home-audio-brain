"""本地电子日记日历 Web 看板与 REST API 测试."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

from core.memory import MemoryStore
from core.settings import load_config
from core.web_server import MemoryWebApp, create_web_server


def _seed_store(tmp_path: Path):
    cfg = load_config()
    # 使用临时目录隔离测试数据
    from dataclasses import replace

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
    ep1 = paths.vault / "episodes" / "social" / "2026-12-11-lunch.md"
    ep1.parent.mkdir(parents=True, exist_ok=True)
    ep1.write_text("# 午饭聊天", encoding="utf-8")

    store.upsert_memory(
        recorded_date="2026-12-11",
        source_name="TX02_MIC006_20261211_120424_orig.wav",
        scene="social",
        duration_sec=485.0,
        speakers=["我本人", "曹昕宇"],
        bookmarks=["最近在做自己的APP"],
        summary="和曹昕宇见面吃饭，聊了离职、公司电脑和自己正在做的录音 App。",
        transcript="[12:04] [我本人] 最近在做自己的APP\n[12:13] [曹昕宇] 你要一直戴着它吗",
        markdown_path=ep1,
    )

    daily_dir = paths.vault / "daily"
    daily_dir.mkdir(parents=True, exist_ok=True)
    (daily_dir / "2026-12-11.md").write_text(
        "---\ndate: 2026-12-11\n---\n# 2026-12-11 语音日记\n\n今天和曹昕宇一起吃了午饭。",
        encoding="utf-8",
    )
    return store, cfg


def test_web_app_calendar_day_and_search(tmp_path: Path) -> None:
    store, cfg = _seed_store(tmp_path)
    app = MemoryWebApp(store, cfg)

    stats = app.get_stats()
    assert stats["total_memories"] == 1
    assert stats["latest_date"] == "2026-12-11"
    assert "曹昕宇" in stats["known_speakers"]

    cal = app.get_calendar("2026-12")
    assert cal["active_days_count"] == 1
    assert "2026-12-11" in cal["days"]
    assert cal["days"]["2026-12-11"]["has_daily_journal"] is True

    day = app.get_day("2026-12-11")
    assert day["count"] == 1
    assert "今天和曹昕宇一起吃了午饭" in day["daily_journal"]
    assert day["memories"][0]["scene"] == "social"

    found = app.search(query="曹昕宇")
    assert found["count"] == 1
    assert found["results"][0]["date"] == "2026-12-11"


def test_web_server_http_roundtrip(tmp_path: Path) -> None:
    store, cfg = _seed_store(tmp_path)
    server = create_web_server(store, cfg, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    opener = build_opener(ProxyHandler({}))
    try:
        with opener.open(f"http://127.0.0.1:{port}/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
            assert resp.status == 200
            assert "Home Audio Brain" in html

        with opener.open(f"http://127.0.0.1:{port}/api/calendar?month=2026-12", timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            assert data["active_days_count"] == 1

        with opener.open(f"http://127.0.0.1:{port}/api/day/2026-12-11", timeout=5) as resp:
            day = json.loads(resp.read().decode("utf-8"))
            assert day["count"] == 1
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)
