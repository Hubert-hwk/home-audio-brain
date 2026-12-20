"""测试语音情绪光谱（含音乐/广播过滤）、跨年 ISO 周报、承诺拖延雷达与 Web API."""

from __future__ import annotations

import time
from dataclasses import replace
from datetime import date, datetime, timedelta
from pathlib import Path

from core.digest import build_digest, resolve_digest_range, save_digest_markdown
from core.emotions import analyze_mood_for_memories, classify_line_emotion
from core.memory import MemoryStore
from core.settings import load_config
from core.web_server import MemoryWebApp


def _cfg(tmp_path: Path):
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
    return replace(cfg, paths=paths)


def test_emotion_parsing_filters_music_and_broadcast() -> None:
    assert classify_line_emotion("今天写完代码超开心 😊") == "happy"
    assert classify_line_emotion("This bug is driving me crazy 😡") == "tense"
    assert classify_line_emotion("有点累了 😔") == "sad"
    assert classify_line_emotion("Normal calm sentence.") == "calm"
    # 含音乐符的歌词行必须跳过，不污染个人情绪
    assert classify_line_emotion("🎼坠落一片选择是逃脱。😔") is None


def test_cross_year_iso_week_and_empty_digest(tmp_path: Path) -> None:
    lbl, start_d, end_d = resolve_digest_range(week="2026-W53")
    assert lbl == "2026-W53"
    assert start_d == date(2026, 12, 28)
    assert end_d == date(2027, 1, 3)

    cfg = _cfg(tmp_path)
    store = MemoryStore(cfg.paths.memory_db)
    empty = build_digest(store, cfg, week="2026-W53", reference_date=date(2026, 12, 30))
    assert empty["overview"]["total_memories"] == 0
    assert empty["overview"]["peak_hour"] is None
    assert empty["mood"]["overall"]["dominant"] == "calm"


def test_weekly_digest_mood_highlights_and_commitment_radar(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    store = MemoryStore(cfg.paths.memory_db)

    ref_today = date(2026, 12, 20)
    md = cfg.paths.vault / "episodes" / "social" / "2026-12-18-gym.wav.md"
    md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text("# gym\n", encoding="utf-8")

    ts_18 = datetime(2026, 12, 18, 20, 30).timestamp()
    mem_id = store.upsert_memory(
        recorded_date="2026-12-18",
        source_name="gym.wav",
        scene="social",
        duration_sec=1200.0,
        speakers=["我", "Alex", "公交中文报站"],
        bookmarks=[],
        summary="和 Alex 聊天",
        transcript="\n".join(
            [
                "[00:10] [我] 今天模型终于跑通了太爽了 😊",
                "[00:25] [Alex] 确实牛逼，下周继续 😊",
                "[00:40] [我] 刚才那个报错真让人头大 😡",
                "[01:00] [他人] 🎼北风毫不留情 😔",
                "[01:10] [公交中文报站] 下一站市民中心 😔",
            ]
        ),
        markdown_path=md,
        created_at=ts_18,
    )

    # 制造 1 条明确逾期承诺 + 1 条挂起 10 天拖延承诺 + 1 条本周已完成承诺
    store.add_commitment(
        memory_id=mem_id,
        owner="我",
        content="发给 Alex 架构图",
        due_date="2026-12-17",
        status="open",
    )
    aging_id = store.add_commitment(
        memory_id=mem_id,
        owner="我",
        content="整理旧笔记",
        due_date=None,
        status="open",
    )
    old_created = (datetime(2026, 12, 20) - timedelta(days=10)).timestamp()
    with store._connect() as conn:  # noqa: SLF001
        conn.execute("UPDATE commitments SET created_at = ? WHERE id = ?", (old_created, aging_id))

    done_id = store.add_commitment(
        memory_id=mem_id,
        owner="我",
        content="注册声纹",
        status="done",
    )
    with store._connect() as conn:  # noqa: SLF001
        conn.execute("UPDATE commitments SET updated_at = ? WHERE id = ?", (ts_18, done_id))

    digest = build_digest(store, cfg, week="2026-W51", stale_days=7, reference_date=ref_today)
    assert digest["overview"]["total_memories"] == 1
    assert digest["overview"]["peak_hour"] == 20
    # 情绪统计已过滤 🎼 与 公交中文报站 -> 仅剩 2 happy + 1 tense
    mood_ov = digest["mood"]["overall"]
    assert mood_ov["counts"]["happy"] == 2
    assert mood_ov["counts"]["tense"] == 1
    assert mood_ov["counts"]["sad"] == 0
    assert mood_ov["dominant"] == "happy"
    assert len(digest["mood"]["highlights"]) == 3

    radar = digest["commitment_radar"]
    assert radar["overdue_count"] == 1
    assert radar["overdue"][0]["overdue_days"] == 3
    assert radar["aging_count"] == 1
    assert radar["aging"][0]["age_days"] == 10
    assert radar["done_in_period"] == 1

    # 写入周报 Markdown
    saved = save_digest_markdown(digest, cfg.paths.vault)
    assert saved.is_file()
    md_text = saved.read_text(encoding="utf-8")
    assert "承诺拖延雷达" in md_text
    assert "发给 Alex 架构图" in md_text

    # Web API get_day 与 get_digest 附带 mood
    app = MemoryWebApp(store, cfg)
    day_data = app.get_day("2026-12-18")
    assert day_data["mood"]["overall"]["dominant"] == "happy"
    api_digest = app.get_digest(days=14)
    assert "commitment_radar" in api_digest
    assert "mood" in api_digest
