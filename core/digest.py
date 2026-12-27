"""周度复盘与承诺拖延雷达（纯客观跨天聚合，零个人主题硬编码）.

输出：
- 周期总览（总条数、总时长、活跃天数、场景分布）
- 24 小时语音活跃节律（0..23h）
- 人物互动脉搏（Top 交流人物、频次与活跃天数）
- 承诺拖延雷达（overdue 逾期 / aging 超过 N 天未闭环 / upcoming 近期 + 本周闭环数）
- 每日与每周语音情绪光谱 + 可试听情绪高光时刻（复用 core.emotions）
"""

from __future__ import annotations

import re
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Final

from core.asr_diarize import load_effective_ignored_speakers
from core.emotions import analyze_mood_for_memories
from core.memory import MemoryItem, MemoryStore, _format_duration_human
from core.scenes import SCENE_LABELS_ZH, SceneType
from core.settings import Config

_ISO_WEEK_RE: Final[re.Pattern[str]] = re.compile(r"^(\d{4})-W(\d{2})$", re.IGNORECASE)
_WEEKDAYS_ZH: Final[tuple[str, ...]] = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")


def resolve_digest_range(
    *,
    week: str | None = None,
    days: int | None = None,
    reference_date: date | None = None,
) -> tuple[str, date, date]:
    """解析周报时间范围，返回 (period_label, start_date, end_date)（两端闭区间）."""
    today = reference_date or date.today()
    if days is not None:
        n = max(1, min(365, int(days)))
        start = today - timedelta(days=n - 1)
        return f"近 {n} 天", start, today

    raw = (week or "current").strip().lower()
    iso_year, iso_week, _ = today.isocalendar()
    if raw == "current":
        start = date.fromisocalendar(iso_year, iso_week, 1)
        end = date.fromisocalendar(iso_year, iso_week, 7)
        return f"{iso_year}-W{iso_week:02d}", start, end
    if raw == "last":
        prev_day = today - timedelta(days=7)
        py, pw, _ = prev_day.isocalendar()
        start = date.fromisocalendar(py, pw, 1)
        end = date.fromisocalendar(py, pw, 7)
        return f"{py}-W{pw:02d}", start, end

    m = _ISO_WEEK_RE.match(raw)
    if not m:
        raise ValueError(f"非法周标识：{week!r}（请使用 current / last / YYYY-Www，如 2026-W51）")
    y, w = int(m.group(1)), int(m.group(2))
    try:
        start = date.fromisocalendar(y, w, 1)
        end = date.fromisocalendar(y, w, 7)
    except ValueError as exc:
        raise ValueError(f"不存在的 ISO 周：{week!r}") from exc
    return f"{y}-W{w:02d}", start, end


def build_digest(
    store: MemoryStore,
    config: Config,
    *,
    week: str | None = None,
    days: int | None = None,
    stale_days: int = 7,
    reference_date: date | None = None,
) -> dict[str, Any]:
    """聚合指定周期的全部记忆、人物脉搏、承诺拖延雷达与语音情绪光谱."""
    today = reference_date or date.today()
    label, start_d, end_d = resolve_digest_range(
        week=week, days=days, reference_date=today
    )
    start_iso = start_d.isoformat()
    end_iso = end_d.isoformat()

    # 拉取时间范围内的全部记忆
    all_recent = store.list_recent(limit=2000)
    items: list[MemoryItem] = sorted(
        [m for m in all_recent if start_iso <= m.recorded_date <= end_iso],
        key=lambda m: m.created_at,
    )

    total_duration = round(sum(m.duration_sec for m in items), 1)
    by_day: dict[str, list[MemoryItem]] = {}
    scene_counts: Counter[str] = Counter()
    hourly_counts = [0] * 24
    hourly_minutes = [0.0] * 24
    people_mentions: Counter[str] = Counter()
    people_days: dict[str, set[str]] = {}
    ignored = load_effective_ignored_speakers(config.asr)

    for m in items:
        by_day.setdefault(m.recorded_date, []).append(m)
        scene_counts[m.scene] += 1
        hr = datetime.fromtimestamp(m.created_at).hour
        hourly_counts[hr] += 1
        hourly_minutes[hr] += m.duration_sec / 60.0
        for spk in m.speakers:
            if not spk or spk in ignored or spk.startswith(("Speaker_", "Misc_", "Ambient_")):
                continue
            people_mentions[spk] += 1
            people_days.setdefault(spk, set()).add(m.recorded_date)

    # 逐日卡片（含每日主导情绪）
    daily_breakdown: list[dict[str, Any]] = []
    cur = start_d
    while cur <= end_d:
        ds = cur.isoformat()
        day_items = by_day.get(ds, [])
        day_mood = analyze_mood_for_memories(
            day_items, ignored_speakers=ignored, max_highlights=0
        )
        daily_breakdown.append(
            {
                "date": ds,
                "weekday": _WEEKDAYS_ZH[cur.weekday()],
                "count": len(day_items),
                "duration_sec": round(sum(x.duration_sec for x in day_items), 1),
                "mood": day_mood["overall"],
            }
        )
        cur += timedelta(days=1)

    # 周期情绪光谱 + 高光时刻
    mood_summary = analyze_mood_for_memories(
        items, ignored_speakers=ignored, max_highlights=6
    )

    # 人物互动脉搏
    people_pulse = [
        {
            "name": name,
            "episodes": count,
            "active_days": len(people_days.get(name, set())),
        }
        for name, count in people_mentions.most_common(10)
    ]

    # 承诺拖延雷达（全库未闭环 + 本周期已闭环）
    open_comms = store.list_commitments(status="open", limit=200)
    done_comms = store.list_commitments(status="done", limit=200)
    dismissed_comms = store.list_commitments(status="dismissed", limit=200)

    overdue: list[dict[str, Any]] = []
    aging: list[dict[str, Any]] = []
    upcoming: list[dict[str, Any]] = []

    for c in open_comms:
        created_d = datetime.fromtimestamp(c.created_at).date()
        age_days = max(0, (today - created_d).days)
        entry = {**c.to_dict(), "age_days": age_days, "overdue_days": 0}
        if c.due_date:
            try:
                due_d = date.fromisoformat(c.due_date)
                if due_d < today:
                    entry["overdue_days"] = (today - due_d).days
                    overdue.append(entry)
                    continue
            except ValueError:
                pass
        if age_days >= max(1, int(stale_days)):
            aging.append(entry)
        else:
            upcoming.append(entry)

    overdue.sort(key=lambda x: x["overdue_days"], reverse=True)
    aging.sort(key=lambda x: x["age_days"], reverse=True)

    done_in_period = sum(
        1
        for c in done_comms
        if start_iso <= datetime.fromtimestamp(c.updated_at).date().isoformat() <= end_iso
    )
    dismissed_in_period = sum(
        1
        for c in dismissed_comms
        if start_iso <= datetime.fromtimestamp(c.updated_at).date().isoformat() <= end_iso
    )

    peak_hour = max(range(24), key=lambda h: (hourly_minutes[h], hourly_counts[h])) if items else None

    return {
        "period": {
            "label": label,
            "start_date": start_iso,
            "end_date": end_iso,
            "span_days": (end_d - start_d).days + 1,
        },
        "overview": {
            "total_memories": len(items),
            "active_days": len(by_day),
            "total_duration_sec": total_duration,
            "total_duration_human": _format_duration_human(total_duration),
            "by_scene": {
                k: {
                    "label": SCENE_LABELS_ZH.get(SceneType(k), k),
                    "count": v,
                }
                for k, v in scene_counts.items()
            },
            "peak_hour": peak_hour,
        },
        "hourly_rhythm": [
            {"hour": h, "count": hourly_counts[h], "minutes": round(hourly_minutes[h], 1)}
            for h in range(24)
        ],
        "people_pulse": people_pulse,
        "mood": mood_summary,
        "daily_breakdown": daily_breakdown,
        "commitment_radar": {
            "stale_threshold_days": stale_days,
            "open_total": len(open_comms),
            "overdue_count": len(overdue),
            "aging_count": len(aging),
            "done_in_period": done_in_period,
            "dismissed_in_period": dismissed_in_period,
            "overdue": overdue,
            "aging": aging,
            "upcoming": upcoming,
        },
    }


def render_digest_markdown(digest: dict[str, Any]) -> str:
    """将结构化周报渲染为 Obsidian 友好的 Markdown 文档."""
    p = digest["period"]
    ov = digest["overview"]
    mood = digest["mood"]["overall"]
    radar = digest["commitment_radar"]

    lines = [
        "---",
        "type: weekly-digest",
        f"period: {p['label']}",
        f"start_date: {p['start_date']}",
        f"end_date: {p['end_date']}",
        f"total_memories: {ov['total_memories']}",
        f"dominant_mood: {mood['dominant']}",
        "tags:",
        "  - audio-brain",
        "  - weekly-digest",
        "---",
        "",
        f"# 语音记忆复盘：{p['label']}（{p['start_date']} ~ {p['end_date']}）",
        "",
        (
            f"> 共记录 **{ov['total_memories']}** 段语音 · 活跃 **{ov['active_days']}** 天 · "
            f"有效时长 **{ov['total_duration_human']}** · 主导氛围 **{mood['dominant_emoji']} {mood['dominant_label']}**"
        ),
        "",
        "## 本周情绪光谱",
        "",
    ]
    ratios = mood["ratios"]
    lines.append(
        f"- 愉悦 {ratios['happy']*100:.0f}% · 平静 {ratios['calm']*100:.0f}% · "
        f"低落 {ratios['sad']*100:.0f}% · 紧绷 {ratios['tense']*100:.0f}%（{digest['mood']['note']}）"
    )
    highlights = digest["mood"].get("highlights") or []
    if highlights:
        lines.append("")
        lines.append("### 情绪高光时刻")
        lines.append("")
        for h in highlights:
            lines.append(
                f"- `{h['recorded_date']} {h['timestamp']}` **[{h['mood_label']}]** [{h['speaker']}] {h['text']}"
            )

    lines.extend(["", "## 承诺拖延雷达", ""])
    lines.append(
        f"- 当前未闭环：**{radar['open_total']}** 条（逾期 **{radar['overdue_count']}** 条 · "
        f"拖延 ≥{radar['stale_threshold_days']} 天 **{radar['aging_count']}** 条）｜"
        f"本周期已完成 **{radar['done_in_period']}** 条"
    )
    if radar["overdue"]:
        lines.append("")
        lines.append("### 逾期未闭环")
        for c in radar["overdue"]:
            lines.append(f"- [ ] **[{c['owner']}]** {c['content']}（已逾期 {c['overdue_days']} 天，截止 {c['due_date']}）")
    if radar["aging"]:
        lines.append("")
        lines.append(f"### 拖延 ≥ {radar['stale_threshold_days']} 天")
        for c in radar["aging"]:
            lines.append(f"- [ ] **[{c['owner']}]** {c['content']}（已挂起 {c['age_days']} 天）")

    if digest["people_pulse"]:
        lines.extend(["", "## 人物互动脉搏", ""])
        for person in digest["people_pulse"]:
            lines.append(
                f"- **{person['name']}**：{person['episodes']} 段对话（覆盖 {person['active_days']} 天）"
            )
    lines.append("")
    return "\n".join(lines)


def save_digest_markdown(digest: dict[str, Any], vault_dir: Path) -> Path:
    """保存周报 Markdown 到 vault/weekly/<label>.md."""
    safe_label = re.sub(r"[^0-9A-Za-z_-]+", "_", digest["period"]["label"]).strip("_") or "digest"
    out_dir = vault_dir / "weekly"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{safe_label}.md"
    out_path.write_text(render_digest_markdown(digest), encoding="utf-8")
    return out_path
