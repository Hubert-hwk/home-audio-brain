"""外部 Agent 结构化分析结果回写模块（import-analysis 单一真源）.

供 CLI (`python -m core.cli import-analysis`) 与 MCP 写工具共用：
1. 严格 Schema v1 全量预校验（Pre-flight Validation），拒绝部分写入；
2. 默认保护已有摘要与已有每日日记（需 overwrite/force 显式覆盖）；
3. 绝不篡改原始转写 memories.transcript，仅允许 speakers_remap；
4. 单 SQLite 事务提交 + 同目录临时文件 os.replace 原子更新 Markdown；
5. 每日日记自动继承当天私密标记（任一片段 private=1 -> frontmatter private: true）；
6. 严格防止 date 路径穿越，且绝不自动触发外部推送（Notifier）。
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
from dataclasses import dataclass, field
from datetime import date as _date
from datetime import datetime
from pathlib import Path
from typing import Any, Final

from core.memory import MemoryItem, MemoryStore, _format_duration_human, normalize_owner_alias
from core.scenes import SCENE_LABELS_ZH, SceneType

logger = logging.getLogger(__name__)

SCHEMA_VERSION: Final[int] = 1
_DATE_RE: Final[re.Pattern[str]] = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_CTRL_CHAR_RE: Final[re.Pattern[str]] = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_VALID_COMMITMENTS_MODES: Final[frozenset[str]] = frozenset({"replace_open", "merge"})
_VALID_SCENES: Final[frozenset[str]] = frozenset(s.value for s in SceneType)
_OWNER_ALIASES: Final[dict[str, str]] = {"我本人": "我"}


class AnalysisImportError(ValueError):
    """结构化分析载荷校验或导入失败."""


@dataclass(slots=True)
class AnalysisImportReport:
    """导入结果明细."""

    dry_run: bool
    provider: str
    model: str
    updated_episodes: list[int] = field(default_factory=list)
    skipped_episodes: list[dict[str, Any]] = field(default_factory=list)
    commitments_written: int = 0
    commitments_dismissed: int = 0
    speakers_remapped: int = 0
    daily_journal_path: str | None = None
    daily_journal_status: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "dry_run": self.dry_run,
            "provider": self.provider,
            "model": self.model,
            "updated_episodes": self.updated_episodes,
            "skipped_episodes": self.skipped_episodes,
            "commitments_written": self.commitments_written,
            "commitments_dismissed": self.commitments_dismissed,
            "speakers_remapped": self.speakers_remapped,
            "daily_journal_path": self.daily_journal_path,
            "daily_journal_status": self.daily_journal_status,
        }


def _normalize_person(name: str) -> str:
    clean = _CTRL_CHAR_RE.sub("", str(name or "")).strip()
    return normalize_owner_alias(clean)


def _validate_iso_date(value: str, field_name: str) -> str:
    s = str(value or "").strip()
    if not _DATE_RE.match(s):
        raise AnalysisImportError(f"{field_name} 必须是 YYYY-MM-DD 格式，当前值：{value!r}")
    try:
        _date.fromisoformat(s)
    except ValueError as exc:
        raise AnalysisImportError(f"{field_name} 不是合法日历日期：{value!r}") from exc
    return s


def _atomic_write_text(path: Path, content: str) -> None:
    """同目录临时文件 + os.replace 原子写入 UTF-8 文本."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp_path), str(path))
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _sync_episode_markdown(
    md_path: Path,
    *,
    summary: str | None,
    speakers_remap: dict[str, str] | None = None,
    provider: str,
    model: str,
) -> bool:
    """一次性原子同步 Episode Markdown（说话人标签替换 + `## 摘要` 写入），完整保留 `## 原始转写`."""
    if not md_path.is_file():
        return False
    text = md_path.read_text(encoding="utf-8")
    new_text = text

    for old_lbl, new_lbl in (speakers_remap or {}).items():
        new_text = new_text.replace(f"[{old_lbl}]", f"[{new_lbl}]")

    if summary is not None:
        # 更新 frontmatter 中的 provider / model（如存在）
        if new_text.startswith("---"):
            end_idx = new_text.find("\n---", 3)
            if end_idx != -1:
                fm = new_text[:end_idx]
                rest = new_text[end_idx:]
                fm = re.sub(r"(?m)^provider:\s*.*$", lambda _: f"provider: {provider}", fm)
                fm = re.sub(r"(?m)^model:\s*.*$", lambda _: f"model: {model}", fm)
                new_text = fm + rest

        summary_block = f"## 摘要\n\n{summary.strip()}\n"
        if re.search(r"(?m)^##\s+摘要\s*$", new_text):
            new_text = re.sub(
                r"(?ms)^##\s+摘要\s*\n.*?(?=^##\s+|\Z)",
                lambda _: summary_block + "\n",
                new_text,
                count=1,
            )
        elif re.search(r"(?m)^##\s+原始转写\s*$", new_text):
            new_text = re.sub(
                r"(?m)^##\s+原始转写\s*$",
                lambda _: f"{summary_block}\n## 原始转写",
                new_text,
                count=1,
            )
        else:
            new_text = new_text.rstrip() + f"\n\n{summary_block}"

    if new_text != text:
        _atomic_write_text(md_path, new_text)
    return True


def _build_daily_journal_markdown(
    date_str: str,
    body_markdown: str,
    items: list[MemoryItem],
    *,
    provider: str,
    model: str,
) -> str:
    """生成带标准 YAML frontmatter、私密标记传染与片段溯源链接的每日日记."""
    total_duration = sum(item.duration_sec for item in items)
    any_private = any(item.private for item in items)
    scene_counts: dict[str, int] = {}
    for item in items:
        scene_counts[item.scene] = scene_counts.get(item.scene, 0) + 1
    scene_summary = " / ".join(
        f"{SCENE_LABELS_ZH.get(SceneType(k), k)}×{v}" for k, v in scene_counts.items()
    )

    frontmatter = "\n".join(
        [
            "---",
            "type: daily-journal",
            f"date: {date_str}",
            f"created: {datetime.now().isoformat(timespec='seconds')}",
            f"episode_count: {len(items)}",
            f"total_duration_sec: {total_duration:.1f}",
            f"provider: {provider}",
            f"model: {model}",
            f"private: {'true' if any_private else 'false'}",
            "tags:",
            "  - audio-brain",
            "  - daily-journal",
            f"  - {date_str}",
            "---",
        ]
    )

    parts = [
        frontmatter,
        "",
        f"# {date_str} 语音日记",
        "",
    ]
    if items:
        parts.append(
            f"> 共记录 {len(items)} 段语音（总时长 {_format_duration_human(total_duration)}）｜{scene_summary}"
        )
        parts.append("")
    parts.append(body_markdown.strip())

    if items:
        parts.extend(["", "---", "", "## 当日语音片段索引", ""])
        for item in items:
            t_str = datetime.fromtimestamp(item.created_at).strftime("%H:%M")
            scene_label = SCENE_LABELS_ZH.get(SceneType(item.scene), item.scene)
            rel_name = item.markdown_path.stem
            parts.append(
                f"- {t_str} `[{scene_label}]` [[{rel_name}]]（{_format_duration_human(item.duration_sec)}）"
            )
    parts.append("")
    return "\n".join(parts)


def _resolve_daily_path(vault_dir: Path, date_str: str) -> Path:
    """锚定在 vault/daily 目录下并防止路径穿越."""
    clean_date = _validate_iso_date(date_str, "daily_journal.date")
    daily_dir = (vault_dir / "daily").resolve()
    target = (daily_dir / f"{clean_date}.md").resolve()
    if not target.is_relative_to(daily_dir):
        raise AnalysisImportError(f"非法日记路径（禁止路径穿越）：{date_str!r}")
    return target


def _validate_and_normalize_payload(
    payload: dict[str, Any],
    store: MemoryStore,
    *,
    vault_dir: Path | None,
    force: bool = False,
    dry_run_override: bool | None = None,
) -> dict[str, Any]:
    """执行全量 Pre-flight 校验，返回规范化结构."""
    if not isinstance(payload, dict):
        raise AnalysisImportError("导入载荷必须是 JSON 对象")

    version = payload.get("schema_version", SCHEMA_VERSION)
    if version != SCHEMA_VERSION:
        raise AnalysisImportError(f"不支持的 schema_version：{version!r}（当前仅支持 {SCHEMA_VERSION}）")

    provider = _CTRL_CHAR_RE.sub("", str(payload.get("provider") or "agent")).strip() or "agent"
    model = _CTRL_CHAR_RE.sub("", str(payload.get("model") or "agent-manual")).strip() or "agent-manual"
    overwrite = bool(payload.get("overwrite", False)) or force
    dry_run = bool(payload.get("dry_run", False)) if dry_run_override is None else dry_run_override

    commitments_mode = str(payload.get("commitments_mode") or "replace_open").strip()
    if commitments_mode not in _VALID_COMMITMENTS_MODES:
        raise AnalysisImportError(
            f"commitments_mode 非法：{commitments_mode!r}，允许值：{sorted(_VALID_COMMITMENTS_MODES)}"
        )

    raw_episodes = payload.get("episodes") or []
    if not isinstance(raw_episodes, list):
        raise AnalysisImportError("episodes 必须是数组")

    normalized_episodes: list[dict[str, Any]] = []
    seen_mem_ids: set[int] = set()
    for idx, ep in enumerate(raw_episodes):
        if not isinstance(ep, dict):
            raise AnalysisImportError(f"episodes[{idx}] 必须是对象")
        if "memory_id" not in ep:
            raise AnalysisImportError(f"episodes[{idx}] 缺少必填字段 memory_id")
        try:
            mem_id = int(ep["memory_id"])
        except (TypeError, ValueError) as exc:
            raise AnalysisImportError(f"episodes[{idx}].memory_id 必须是整数") from exc
        if mem_id in seen_mem_ids:
            raise AnalysisImportError(f"episodes 中存在重复的 memory_id：{mem_id}")
        seen_mem_ids.add(mem_id)

        item = store.get_memory(mem_id)
        if item is None:
            raise AnalysisImportError(f"找不到 memory_id={mem_id} 对应的语音记忆")

        summary = ep.get("summary")
        if summary is not None:
            summary = str(summary).strip()

        scene = ep.get("scene")
        if scene is not None:
            scene = str(scene).strip()
            if scene not in _VALID_SCENES:
                raise AnalysisImportError(
                    f"episodes[{idx}].scene 非法：{scene!r}，允许值：{sorted(_VALID_SCENES)}"
                )

        remap_raw = ep.get("speakers_remap") or {}
        if not isinstance(remap_raw, dict):
            raise AnalysisImportError(f"episodes[{idx}].speakers_remap 必须是对象")
        speakers_remap: dict[str, str] = {}
        for old_lbl, new_lbl in remap_raw.items():
            old_c = _CTRL_CHAR_RE.sub("", str(old_lbl)).strip()
            new_c = _normalize_person(str(new_lbl))
            if not old_c or not new_c:
                raise AnalysisImportError(f"episodes[{idx}].speakers_remap 包含空说话人标签")
            speakers_remap[old_c] = new_c

        raw_comms = ep.get("commitments")
        commitments: list[dict[str, Any]] | None = None
        if raw_comms is not None:
            if not isinstance(raw_comms, list):
                raise AnalysisImportError(f"episodes[{idx}].commitments 必须是数组")
            commitments = []
            for c_idx, c in enumerate(raw_comms):
                if not isinstance(c, dict):
                    raise AnalysisImportError(f"episodes[{idx}].commitments[{c_idx}] 必须是对象")
                content = str(c.get("content") or "").strip()
                if not content:
                    raise AnalysisImportError(
                        f"episodes[{idx}].commitments[{c_idx}].content 不能为空"
                    )
                owner = _normalize_person(str(c.get("owner") or "未识别")) or "未识别"
                counterparty = _normalize_person(str(c.get("counterparty") or ""))
                due_hint = str(c.get("due_hint") or "").strip()
                raw_due = c.get("due_date")
                due_date = _validate_iso_date(str(raw_due), f"episodes[{idx}].commitments[{c_idx}].due_date") if raw_due else None
                commitments.append(
                    {
                        "owner": owner,
                        "counterparty": counterparty,
                        "content": content,
                        "due_hint": due_hint,
                        "due_date": due_date,
                    }
                )

        raw_dismiss = ep.get("dismiss_commitment_ids") or []
        if not isinstance(raw_dismiss, list):
            raise AnalysisImportError(f"episodes[{idx}].dismiss_commitment_ids 必须是数组")
        dismiss_ids: list[int] = []
        if raw_dismiss:
            owned_ids = {c.id for c in store.list_commitments_for_memory(mem_id)}
            for raw_id in raw_dismiss:
                try:
                    cid = int(raw_id)
                except (TypeError, ValueError) as exc:
                    raise AnalysisImportError(f"dismiss_commitment_ids 包含非法整数：{raw_id!r}") from exc
                if cid not in owned_ids:
                    raise AnalysisImportError(
                        f"承诺 id={cid} 不属于 memory_id={mem_id}，拒绝跨记忆修改"
                    )
                dismiss_ids.append(cid)

        normalized_episodes.append(
            {
                "item": item,
                "memory_id": mem_id,
                "summary": summary,
                "scene": scene,
                "speakers_remap": speakers_remap,
                "commitments": commitments,
                "dismiss_commitment_ids": dismiss_ids,
                "overwrite": bool(ep.get("overwrite", overwrite)) or force,
            }
        )

    raw_daily = payload.get("daily_journal")
    daily_norm: dict[str, Any] | None = None
    if raw_daily is not None:
        if not isinstance(raw_daily, dict):
            raise AnalysisImportError("daily_journal 必须是对象")
        if vault_dir is None:
            raise AnalysisImportError("未配置 vault_dir，无法写入 daily_journal")
        date_str = _validate_iso_date(str(raw_daily.get("date") or ""), "daily_journal.date")
        body_md = str(raw_daily.get("body_markdown") or "").strip()
        if not body_md:
            raise AnalysisImportError("daily_journal.body_markdown 不能为空")
        target_path = _resolve_daily_path(vault_dir, date_str)
        daily_norm = {
            "date": date_str,
            "body_markdown": body_md,
            "target_path": target_path,
            "overwrite": bool(raw_daily.get("overwrite", overwrite)) or force,
        }

    return {
        "provider": provider,
        "model": model,
        "dry_run": dry_run,
        "commitments_mode": commitments_mode,
        "episodes": normalized_episodes,
        "daily_journal": daily_norm,
    }


def apply_analysis_payload(
    payload: dict[str, Any],
    *,
    store: MemoryStore,
    vault_dir: Path | None = None,
    force: bool = False,
    dry_run: bool | None = None,
) -> AnalysisImportReport:
    """校验并原子应用结构化分析载荷到 memory.db 与 Markdown 文件."""
    spec = _validate_and_normalize_payload(
        payload,
        store,
        vault_dir=vault_dir,
        force=force,
        dry_run_override=dry_run,
    )

    report = AnalysisImportReport(
        dry_run=spec["dry_run"],
        provider=spec["provider"],
        model=spec["model"],
    )

    # 1. Episode 级处理（单 SQLite 事务提交 + 原子更新 Episode Markdown）
    batch_ops: list[dict[str, Any]] = []
    for ep in spec["episodes"]:
        item: MemoryItem = ep["item"]
        mem_id: int = ep["memory_id"]
        summary: str | None = ep["summary"]
        scene: str | None = ep["scene"]
        ep_overwrite: bool = ep["overwrite"]

        will_skip_summary = summary is not None and bool(item.summary.strip()) and not ep_overwrite
        effective_summary = None if will_skip_summary else summary
        if will_skip_summary:
            report.skipped_episodes.append(
                {"memory_id": mem_id, "reason": "summary_exists"}
            )

        report.speakers_remapped += len(ep["speakers_remap"])
        has_work = (
            effective_summary is not None
            or scene is not None
            or ep["commitments"] is not None
            or bool(ep["dismiss_commitment_ids"])
            or bool(ep["speakers_remap"])
        )
        if has_work:
            report.updated_episodes.append(mem_id)
            if spec["dry_run"]:
                report.commitments_dismissed += len(ep["dismiss_commitment_ids"])
                if ep["commitments"] is not None:
                    report.commitments_written += len(ep["commitments"])
            else:
                batch_ops.append(
                    {
                        "memory_id": mem_id,
                        "effective_summary": effective_summary,
                        "scene": scene,
                        "speakers_remap": ep["speakers_remap"],
                        "commitments": ep["commitments"],
                        "dismiss_commitment_ids": ep["dismiss_commitment_ids"],
                    }
                )

    if not spec["dry_run"] and batch_ops:
        written, dismissed, md_tasks = store.apply_episode_analysis_batch(
            batch_ops,
            commitments_mode=spec["commitments_mode"],
        )
        report.commitments_written += written
        report.commitments_dismissed += dismissed
        for md_path, eff_summary, remap in md_tasks:
            _sync_episode_markdown(
                md_path,
                summary=eff_summary,
                speakers_remap=remap,
                provider=spec["provider"],
                model=spec["model"],
            )

    # 2. 每日日记处理
    daily = spec["daily_journal"]
    if daily is not None:
        target_path: Path = daily["target_path"]
        report.daily_journal_path = str(target_path)
        if target_path.exists() and not daily["overwrite"]:
            report.daily_journal_status = "skipped_existing"
        elif spec["dry_run"]:
            report.daily_journal_status = "would_overwrite" if target_path.exists() else "would_create"
        else:
            existed = target_path.exists()
            day_items = store.list_by_date(daily["date"])
            md_content = _build_daily_journal_markdown(
                daily["date"],
                daily["body_markdown"],
                day_items,
                provider=spec["provider"],
                model=spec["model"],
            )
            _atomic_write_text(target_path, md_content)
            report.daily_journal_status = "overwritten" if existed else "created"

    return report


def load_analysis_payload_from_source(source: str) -> dict[str, Any]:
    """从文件路径或 `-`（stdin）读取并解析 JSON 载荷."""
    if source == "-":
        import sys

        raw = sys.stdin.read()
    else:
        path = Path(source)
        if not path.is_file():
            raise AnalysisImportError(f"找不到分析文件：{path}")
        raw = path.read_text(encoding="utf-8")
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise AnalysisImportError(f"JSON 解析失败：{exc}") from exc
    if not isinstance(parsed, dict):
        raise AnalysisImportError("分析文件顶层必须是 JSON 对象")
    return parsed
