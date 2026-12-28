"""本地个人语音记忆 Web 看板与 REST API（零外部依赖，基于标准库 ThreadingHTTPServer）.

提供：
1. 电子日记日历看板（GET /）：按月展示日历卡片，点击某天查看当日语音日记、时间线、口头标记与原文。
2. 轻量本地 REST API（供前端、快捷指令、局域网设备或任意外部 Agent 调用）：
   - GET /api/stats
   - GET /api/calendar?month=YYYY-MM
   - GET /api/day/YYYY-MM-DD
   - GET /api/search?q=...&scene=...&speaker=...&date=...&limit=...
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import re
import shutil
from collections import Counter
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from core import __version__
from core.asr_diarize import (
    enroll_from_segment,
    load_effective_ignored_speakers,
    load_ignored_voiceprint_profiles,
    load_voiceprint_gallery,
)
from core.audio_source import (
    SourceKind,
    SourceMeta,
    meta_sidecar_path,
    parse_recorded_timestamp,
    write_source_meta,
)
from core.context_pack import build_context_pack
from core.digest import build_digest
from core.emotions import analyze_mood_for_memories
from core.exporter import EXPORT_MIME_TYPES, ExportResult, export_memories
from core.hotwords import (
    HotwordGlossary,
    apply_hotwords_to_history,
    parse_aliases_input,
    remove_hotword,
    upsert_hotword,
)
from core.memory import MemoryItem, MemoryStore
from core.settings import Config, load_config
from core.state import TaskState, TaskStore
from core.voiceprint_discovery import (
    discover_unknown_speakers,
    enroll_discovered_cluster,
    ignore_discovered_cluster,
    unignore_voiceprint_profile,
)
from core.watcher import AUDIO_EXTENSIONS

logger = logging.getLogger(__name__)

_UI_HTML_PATH = Path(__file__).with_name("web_ui.html")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_MONTH_RE = re.compile(r"^\d{4}-\d{2}$")
_AUDIO_MIME_MAP: dict[str, str] = {
    ".opus": "audio/ogg",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
    ".mp3": "audio/mpeg",
}
_AUDIO_CHUNK_BYTES = 64 * 1024
_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")


def _extract_preview(item: MemoryItem, max_len: int = 90) -> str:
    """从摘要或转写中提取一句干净的日历预览文案."""
    raw = (item.summary or item.transcript or "").strip()
    for line in raw.splitlines():
        clean = line.strip().lstrip("#>-* ").strip()
        if not clean or clean.startswith("```") or clean.startswith("---"):
            continue
        return clean[:max_len] + ("…" if len(clean) > max_len else "")
    return item.source_name


class MemoryWebApp:
    """可脱离 HTTP Server 直接单测的 Web API 业务处理器."""

    def __init__(self, store: MemoryStore, config: Config, *, demo_mode: bool = False) -> None:
        self._store = store
        self._config = config
        self._demo_mode = bool(demo_mode)

    def get_stats(self) -> dict[str, Any]:
        stats = self._store.stats()
        gallery = load_voiceprint_gallery(self._config.asr.voiceprint_path)
        ignored_profiles = load_ignored_voiceprint_profiles(self._config.asr.voiceprint_path)
        ignored_set = load_effective_ignored_speakers(self._config.asr)
        all_items = self._store.list_recent(limit=500)
        months = sorted({item.recorded_date[:7] for item in all_items}, reverse=True)
        speakers_counter: Counter[str] = Counter()
        for item in all_items:
            for spk in item.speakers:
                if spk not in ignored_set:
                    speakers_counter[spk] += 1
        return {
            **stats,
            "version": __version__,
            "demo_mode": self._demo_mode,
            "registered_voiceprints": sorted(k for k in gallery if k not in ignored_set),
            "ignored_speakers": sorted(ignored_set),
            "ignored_profiles": ignored_profiles,
            "known_speakers": [spk for spk, _ in speakers_counter.most_common(30)],
            "available_months": months,
            "latest_date": all_items[0].recorded_date if all_items else None,
        }

    def get_calendar(self, month: str | None = None) -> dict[str, Any]:
        target_month = month if (month and _MONTH_RE.match(month)) else datetime.now().strftime("%Y-%m")
        all_items = self._store.list_recent(limit=1000)
        month_items = [it for it in all_items if it.recorded_date.startswith(target_month)]
        ignored_set = load_effective_ignored_speakers(self._config.asr)

        by_day: dict[str, list[MemoryItem]] = {}
        for item in month_items:
            by_day.setdefault(item.recorded_date, []).append(item)

        days: dict[str, dict[str, Any]] = {}
        for date_str, items in sorted(by_day.items()):
            items_sorted = sorted(items, key=lambda x: x.created_at)
            scenes = Counter(it.scene for it in items_sorted)
            speakers = []
            seen_spk: set[str] = set()
            for it in items_sorted:
                for spk in it.speakers:
                    if spk not in seen_spk and spk not in ignored_set:
                        seen_spk.add(spk)
                        speakers.append(spk)
            bookmarks = [bm for it in items_sorted for bm in it.bookmarks][:4]
            daily_md = self._config.paths.vault / "daily" / f"{date_str}.md"
            day_mood = analyze_mood_for_memories(
                items_sorted,
                ignored_speakers=ignored_set,
                max_highlights=0,
            )["overall"]
            days[date_str] = {
                "date": date_str,
                "count": len(items_sorted),
                "total_duration_sec": round(sum(it.duration_sec for it in items_sorted), 1),
                "scenes": dict(scenes),
                "speakers": speakers[:6],
                "bookmarks": bookmarks,
                "preview": _extract_preview(items_sorted[0]),
                "has_daily_journal": daily_md.is_file(),
                "mood": day_mood,
            }

        return {
            "month": target_month,
            "days": days,
            "active_days_count": len(days),
        }

    def get_day(self, date_str: str) -> dict[str, Any]:
        if not _DATE_RE.match(date_str):
            raise ValueError(f"日期格式非法，应为 YYYY-MM-DD：{date_str}")

        items = self._store.list_by_date(date_str)
        daily_md_path = self._config.paths.vault / "daily" / f"{date_str}.md"
        daily_journal_text = ""
        if daily_md_path.is_file():
            try:
                raw = daily_md_path.read_text(encoding="utf-8")
                # 剥离 YAML frontmatter 以便前端干净展示
                if raw.startswith("---"):
                    parts = raw.split("---", 2)
                    daily_journal_text = parts[2].strip() if len(parts) >= 3 else raw.strip()
                else:
                    daily_journal_text = raw.strip()
            except OSError:
                daily_journal_text = ""

        ignored_set = load_effective_ignored_speakers(self._config.asr)
        speakers: list[str] = []
        seen_spk: set[str] = set()
        bookmarks: list[str] = []
        for it in items:
            for spk in it.speakers:
                if spk not in seen_spk and spk not in ignored_set:
                    seen_spk.add(spk)
                    speakers.append(spk)
            bookmarks.extend(it.bookmarks)

        day_mood = analyze_mood_for_memories(
            items,
            ignored_speakers=ignored_set,
            max_highlights=4,
        )
        return {
            "date": date_str,
            "count": len(items),
            "total_duration_sec": round(sum(it.duration_sec for it in items), 1),
            "speakers": speakers,
            "bookmarks": bookmarks,
            "mood": day_mood,
            "daily_journal": daily_journal_text,
            "memories": [it.to_dict(include_transcript=True) for it in items],
        }

    def get_digest(
        self,
        *,
        week: str | None = None,
        days: int | None = None,
        stale_days: int = 7,
    ) -> dict[str, Any]:
        return build_digest(
            self._store,
            self._config,
            week=week,
            days=days,
            stale_days=max(1, min(90, int(stale_days))),
        )

    def search(
        self,
        *,
        query: str = "",
        scene: str | None = None,
        speaker: str | None = None,
        date: str | None = None,
        limit: int = 20,
    ) -> dict[str, Any]:
        safe_limit = max(1, min(50, int(limit)))
        items, parsed = self._store.search_with_parsed(
            query,
            scene=scene or None,
            speaker=speaker or None,
            date=date or None,
            limit=safe_limit,
        )
        return {
            "query": query,
            "parsed_filters": parsed.to_filter_dict(),
            "count": len(items),
            "results": [it.to_dict(include_transcript=True) for it in items],
        }

    def list_commitments(
        self,
        *,
        status: str | None = "open",
        person: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        safe_limit = max(1, min(100, int(limit)))
        items = self._store.list_commitments(
            status=status or "open",
            person=person or None,
            limit=safe_limit,
        )
        return {
            "count": len(items),
            "commitments": [c.to_dict() for c in items],
        }

    def update_commitment_status(self, commitment_id: int, status: str) -> dict[str, Any]:
        updated = self._store.update_commitment_status(commitment_id, status)
        if updated is None:
            raise KeyError(f"未找到承诺 #{commitment_id}")
        return {"commitment": updated.to_dict()}

    def list_people(self, *, limit: int = 30) -> dict[str, Any]:
        people = self._store.list_people(limit=max(1, min(100, int(limit))))
        return {"count": len(people), "people": people}

    def get_person(self, name: str, *, limit: int = 20) -> dict[str, Any]:
        return self._store.get_person_profile(name, limit=max(1, min(50, int(limit))))

    def _locate_audio_file(self, source_name: str) -> Path | None:
        """按文件名在 inbox 或 archive 中定位可用音频."""
        stem = Path(source_name).stem
        candidates = [
            self._config.paths.inbox / source_name,
            self._config.paths.archive / f"{stem}.{self._config.storage.archive_format}",
            self._config.paths.archive / f"{stem}.opus",
            self._config.paths.archive / f"{stem}.flac",
            self._config.paths.archive / f"{stem}.wav",
        ]
        for cand in candidates:
            if cand.is_file():
                return cand
        return None

    def assign_speaker(
        self,
        *,
        memory_id: int,
        old_label: str,
        new_name: str,
        update_voiceprint: bool = False,
        start_sec: float | None = None,
        end_sec: float | None = None,
        enroll_fn: Any = None,
    ) -> dict[str, Any]:
        """将某条记忆中的说话人回填为真实姓名，并可选增量更新声纹."""
        before = self._store.get_memory(memory_id)
        if before is None:
            raise KeyError(f"未找到记忆 #{memory_id}")
        updated = self._store.rename_speaker_in_memory(memory_id, old_label, new_name)
        if updated is None:
            raise KeyError(f"未找到记忆 #{memory_id}")

        voiceprint_updated = False
        voiceprint_note = ""
        if update_voiceprint:
            audio_path = self._locate_audio_file(before.source_name)
            if audio_path is None:
                voiceprint_note = f"未找到 {before.source_name} 对应音频文件，仅更新文本标签"
            else:
                spans = MemoryStore.find_speaker_time_spans(before.transcript, old_label)
                if start_sec is not None and end_sec is not None:
                    s_sec, e_sec = float(start_sec), float(end_sec)
                elif spans:
                    # 选最长一段作为干净样本
                    s_sec, e_sec = max(spans, key=lambda sp: sp[1] - sp[0])
                else:
                    s_sec, e_sec = 0.0, min(30.0, max(5.0, before.duration_sec))
                runner = enroll_fn or enroll_from_segment
                try:
                    saved_path, sample_cnt = runner(
                        audio_path,
                        start_sec=s_sec,
                        end_sec=e_sec,
                        speaker_name=new_name,
                        vad_config=self._config.vad,
                        asr_config=self._config.asr,
                        merge=True,
                    )
                    voiceprint_updated = True
                    voiceprint_note = f"已增量融合声纹（{saved_path.name}，累计样本 {sample_cnt}）"
                except Exception as exc:  # noqa: BLE001 — 声纹提取失败不影响标签回填
                    voiceprint_note = f"文本已更新，声纹融合跳过：{exc}"

        return {
            "memory": updated.to_dict(include_transcript=True),
            "voiceprint_updated": voiceprint_updated,
            "voiceprint_note": voiceprint_note,
        }

    def resolve_audio_file(self, memory_id: int) -> tuple[Path, str]:
        """定位某条记忆的可回放音频文件（优先冷归档 .opus，严格防路径穿越）."""
        item = self._store.get_memory(memory_id)
        if item is None:
            raise KeyError(f"未找到记忆 #{memory_id}")

        stem = Path(item.source_name).stem
        archive_dir = self._config.paths.archive
        inbox_dir = self._config.paths.inbox
        allowed_roots = [
            r.resolve()
            for r in (archive_dir, inbox_dir)
            if r.exists()
        ]

        candidates = [
            archive_dir / f"{stem}.opus",
            archive_dir / f"{stem}.{self._config.storage.archive_format}",
            archive_dir / f"{stem}.flac",
            archive_dir / f"{stem}.wav",
            archive_dir / f"{stem}.m4a",
            archive_dir / f"{stem}.mp3",
            inbox_dir / Path(item.source_name).name,
        ]
        for cand in candidates:
            if not cand.is_file() or cand.is_symlink():
                continue
            resolved = cand.resolve()
            if not any(resolved.is_relative_to(root) for root in allowed_roots):
                continue
            mime = _AUDIO_MIME_MAP.get(resolved.suffix.lower(), "application/octet-stream")
            return resolved, mime
        raise KeyError(f"未找到记忆 #{memory_id} 对应的归档或原始音频文件")

    def discover_speakers(
        self,
        *,
        days: int = 14,
        min_samples: int = 3,
    ) -> dict[str, Any]:
        """聚类发现近期高频未命名说话人候选簇（同时附带已屏蔽的环境音档案列表）."""
        clusters = discover_unknown_speakers(
            self._store,
            self._config,
            days=max(0, min(365, int(days))),
            min_cluster_size=max(2, min(20, int(min_samples))),
        )
        ignored_profiles = load_ignored_voiceprint_profiles(self._config.asr.voiceprint_path)
        ignored_set = load_effective_ignored_speakers(self._config.asr)
        return {
            "days": days,
            "count": len(clusters),
            "clusters": [c.to_dict() for c in clusters],
            "ignored_profiles": ignored_profiles,
            "ignored_speakers": sorted(ignored_set),
        }

    def enroll_discovered_speaker(
        self,
        *,
        name: str,
        sample_ids: list[int],
        relabel: bool = True,
    ) -> dict[str, Any]:
        """将发现的未知声纹簇一键注册为真实说话人并可选秒级重标历史."""
        return enroll_discovered_cluster(
            self._store,
            self._config,
            name=name,
            sample_ids=sample_ids,
            relabel_after=relabel,
        )

    def ignore_discovered_speaker(
        self,
        *,
        sample_ids: list[int],
        name: str | None = None,
        cluster_id: str | None = None,
        relabel: bool = True,
    ) -> dict[str, Any]:
        """将发现的未知声纹簇标记为环境音/广播屏蔽档案并可选秒级重标历史."""
        return ignore_discovered_cluster(
            self._store,
            self._config,
            sample_ids=sample_ids,
            name=name,
            cluster_id=cluster_id,
            relabel_after=relabel,
        )

    def unignore_speaker_profile(
        self,
        *,
        name: str,
        relabel: bool = True,
    ) -> dict[str, Any]:
        """解除一条环境音/广播屏蔽档案并按需秒级重标恢复."""
        return unignore_voiceprint_profile(
            self._store,
            self._config,
            name=name,
            relabel_after=relabel,
        )

    @staticmethod
    def _disk_free_gb(path: Path) -> float | None:
        target = path if path.exists() else path.parent
        if not target.exists():
            return None
        try:
            usage = shutil.disk_usage(target)
            return round(usage.free / (1024**3), 2)
        except OSError:
            return None

    def get_health(self) -> dict[str, Any]:
        """返回队列、磁盘、声纹与向量覆盖率健康状态."""
        task_counts = {s.value: 0 for s in TaskState}
        if self._config.paths.db.is_file():
            task_store = TaskStore(self._config.paths.db)
            raw_counts = task_store.count_by_state()
            task_counts = {k.value: v for k, v in raw_counts.items()}

        mem_stats = self._store.stats()
        embedded, total = self._store.embedding_coverage()
        gallery = load_voiceprint_gallery(self._config.asr.voiceprint_path)
        latest = self._store.list_recent(limit=1)
        last_ingest_at = (
            datetime.fromtimestamp(latest[0].created_at).isoformat(timespec="seconds")
            if latest
            else None
        )

        inbox_free = self._disk_free_gb(self._config.paths.inbox)
        archive_free = self._disk_free_gb(self._config.paths.archive)
        min_free = min(
            [v for v in (inbox_free, archive_free) if v is not None],
            default=999.0,
        )

        warnings: list[str] = []
        status = "healthy"
        if task_counts.get(TaskState.FAILED.value, 0) > 0:
            status = "warn"
            warnings.append(f"有 {task_counts[TaskState.FAILED.value]} 个失败任务待重试")
        if min_free < 0.5:
            status = "error"
            warnings.append(f"磁盘剩余空间不足（{min_free:.2f} GB）")
        elif min_free < 2.0:
            status = "warn"
            warnings.append(f"磁盘空间偏低（{min_free:.2f} GB）")

        return {
            "status": status,
            "warnings": warnings,
            "queue": task_counts,
            "memories": {
                "total": total,
                "open_commitments": mem_stats.get("open_commitments", 0),
                "embedded": embedded,
                "embedding_coverage": round((embedded / total), 3) if total else 1.0,
                "last_ingest_at": last_ingest_at,
            },
            "voiceprints_count": len(gallery),
            "disk_free_gb": {
                "inbox": inbox_free,
                "archive": archive_free,
            },
        }

    def delete_memory(self, memory_id: int, *, delete_audio: bool = True) -> dict[str, Any]:
        """一键彻底隐私抹除：删除 SQLite 索引/向量/承诺、Markdown 文件及归档音频."""
        deleted = self._store.delete_memory(memory_id)
        if deleted is None:
            raise KeyError(f"未找到记忆 #{memory_id}")

        removed_files: list[str] = []
        if deleted.markdown_path.is_file():
            try:
                deleted.markdown_path.unlink()
                removed_files.append(str(deleted.markdown_path))
            except OSError as exc:
                logger.warning("删除 Markdown 失败 %s：%s", deleted.markdown_path, exc)

        if delete_audio:
            stem = Path(deleted.source_name).stem
            inbox_raw = self._config.paths.inbox / deleted.source_name
            candidates = [
                inbox_raw,
                meta_sidecar_path(inbox_raw),
                self._config.paths.inbox / f"{stem}.asr.wav",
                self._config.paths.archive / f"{stem}.{self._config.storage.archive_format}",
                self._config.paths.archive / f"{stem}.opus",
                self._config.paths.archive / f"{stem}.flac",
                self._config.paths.archive / f"{stem}.wav",
            ]
            for audio_file in candidates:
                if audio_file.is_file():
                    try:
                        audio_file.unlink()
                        removed_files.append(str(audio_file))
                    except OSError as exc:
                        logger.warning("删除音频文件失败 %s：%s", audio_file, exc)

        # 同步清理 tasks.db 里的原始转写与 MD5 去重记录，防止原文残留
        if self._config.paths.db.is_file():
            try:
                TaskStore(self._config.paths.db).delete_by_summary_or_source(
                    summary_path=deleted.markdown_path,
                    source_name=deleted.source_name,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("清理任务状态库记录失败：%s", exc)

        # 操作留痕（不记录敏感文本内容，仅记录删除元数据）
        audit_log = self._config.paths.db.with_name("privacy_delete.log")
        try:
            audit_log.parent.mkdir(parents=True, exist_ok=True)
            with audit_log.open("a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {
                            "at": datetime.now().isoformat(timespec="seconds"),
                            "memory_id": memory_id,
                            "source_name": deleted.source_name,
                            "recorded_date": deleted.recorded_date,
                            "removed_files": removed_files,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        except OSError:
            pass

        return {
            "deleted_id": memory_id,
            "source_name": deleted.source_name,
            "removed_files": removed_files,
        }

    def list_hotwords(self) -> dict[str, Any]:
        """列出当前生效的个人热词表."""
        hw_path = self._config.paths.effective_hotwords_path
        glossary = HotwordGlossary.from_file(hw_path)
        entries = [e.to_dict() for e in glossary.entries]
        return {
            "count": len(entries),
            "entries": entries,
        }

    def save_hotword(
        self,
        *,
        canonical: str,
        aliases: str | list[str] | tuple[str, ...] | None = None,
        replace_aliases: bool = False,
        apply_history: bool = False,
    ) -> dict[str, Any]:
        """新增或更新一条热词，并可选同步回刷历史记忆."""
        hw_path = self._config.paths.effective_hotwords_path
        parsed_aliases = parse_aliases_input(aliases)
        entry = upsert_hotword(
            hw_path,
            canonical,
            parsed_aliases,
            replace_aliases=bool(replace_aliases),
        )
        result: dict[str, Any] = {"entry": entry.to_dict()}
        if apply_history:
            report = apply_hotwords_to_history(self._store, self._config, dry_run=False)
            result["backfill"] = report.to_dict()
        return result

    def delete_hotword(self, canonical: str) -> dict[str, Any]:
        """删除指定规范词的热词记录."""
        hw_path = self._config.paths.effective_hotwords_path
        removed = remove_hotword(hw_path, canonical)
        if not removed:
            raise KeyError(f"未找到热词：{canonical}")
        return {"deleted": canonical.strip()}

    def apply_hotwords_history(
        self,
        *,
        dry_run: bool = True,
        days: int = 0,
    ) -> dict[str, Any]:
        """预览或执行历史记忆热词纠偏回刷."""
        safe_days = max(0, min(3650, int(days)))
        report = apply_hotwords_to_history(
            self._store,
            self._config,
            dry_run=bool(dry_run),
            days=safe_days,
        )
        return report.to_dict()

    def get_context_pack(
        self,
        *,
        query: str = "",
        person: str | None = None,
        scene: str | None = None,
        date: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        days: int | None = None,
        max_tokens: int = 2400,
        output_format: str = "markdown",
    ) -> dict[str, Any]:
        """构建只读 AI 上下文包（Web 接口硬性锁定 include_private=False 防局域网私密外泄）."""
        pack = build_context_pack(
            self._store,
            query=query,
            person=person,
            scene=scene,
            date=date,
            date_from=date_from,
            date_to=date_to,
            days=days,
            max_tokens=max_tokens,
            output_format=output_format,
            include_private=False,
            ignored_speakers=load_effective_ignored_speakers(self._config.asr),
        )
        return pack.to_dict()

    def get_export(
        self,
        *,
        query: str = "",
        person: str | None = None,
        scene: str | None = None,
        date: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        days: int | None = None,
        output_format: str = "markdown",
        redact: bool = True,
        alias_speakers: bool = False,
        redact_terms: str = "",
        summary_only: bool = False,
    ) -> ExportResult:
        """构建隐私脱敏导出结果（Web 接口硬性锁定 include_private=False）."""
        return export_memories(
            self._store,
            query=query,
            person=person,
            scene=scene,
            date=date,
            date_from=date_from,
            date_to=date_to,
            days=days,
            output_format=output_format,
            redact=redact,
            alias_speakers=alias_speakers,
            redact_terms=redact_terms,
            summary_only=summary_only,
            include_private=False,
        )

    def upload_audio(
        self,
        *,
        filename: str,
        payload: bytes,
        source_kind: str = SourceKind.PHONE_UPLOAD.value,
        recorded_at: float | None = None,
        device_name: str = "Phone Upload",
    ) -> dict[str, Any]:
        """接收手机/局域网上传的音频，原子写入 inbox 并幂等入队."""
        if not payload:
            raise ValueError("上传音频内容为空")
        clean_name = Path(filename or "voice_note.m4a").name
        clean_name = re.sub(r'[\\/:*?"<>|\s]+', "_", clean_name).strip("_.") or "voice_note.m4a"
        suffix = Path(clean_name).suffix.lower()
        if suffix not in AUDIO_EXTENSIONS:
            raise ValueError(
                f"不支持的音频格式 {suffix or '无扩展名'}，支持：{sorted(AUDIO_EXTENSIONS)}"
            )

        self._config.paths.ensure_dirs()
        md5 = hashlib.md5(payload).hexdigest()  # noqa: S324 — 非密码学去重标识
        task_store = TaskStore(self._config.paths.db)
        existing = task_store.get_by_md5(md5)
        if existing is not None:
            return {
                "filename": existing.source_path.name,
                "path": str(existing.source_path),
                "md5": md5,
                "deduplicated": True,
                "task_id": existing.id,
            }

        target = self._config.paths.inbox / clean_name
        if target.exists():
            try:
                existing_md5 = hashlib.md5(target.read_bytes()).hexdigest()  # noqa: S324
                if existing_md5 == md5:
                    task = task_store.enqueue(target)
                    return {
                        "filename": target.name,
                        "path": str(target),
                        "md5": md5,
                        "deduplicated": True,
                        "task_id": task.id if task else None,
                    }
            except OSError:
                pass
            target = self._config.paths.inbox / f"{target.stem}_{md5[:8]}{target.suffix}"

        part_path = self._config.paths.inbox / f".{target.name}.{md5[:8]}.part"
        try:
            part_path.write_bytes(payload)
            part_path.replace(target)
        except Exception:
            part_path.unlink(missing_ok=True)
            raise

        ts = recorded_at if recorded_at is not None else parse_recorded_timestamp(target)
        if ts is None:
            ts = datetime.now().timestamp()
        write_source_meta(
            target,
            SourceMeta(
                source_id=source_kind,
                source_kind=source_kind,
                device_name=device_name,
                recorded_at=ts,
            ),
        )
        task = task_store.enqueue(target)
        return {
            "filename": target.name,
            "path": str(target),
            "md5": md5,
            "deduplicated": task is None,
            "task_id": task.id if task else None,
        }


def _parse_multipart_file(content_type: str, body: bytes) -> tuple[str, bytes]:
    """零废弃警告的轻量 multipart/form-data 单文件解析."""
    m = re.search(r'boundary=([^;\s"]+)|boundary="([^"]+)"', content_type, re.IGNORECASE)
    if not m:
        raise ValueError("multipart 请求缺少 boundary")
    boundary = (m.group(1) or m.group(2)).encode("latin-1")
    delim = b"--" + boundary
    for part in body.split(delim):
        if b"Content-Disposition" not in part:
            continue
        header_end = part.find(b"\r\n\r\n")
        sep_len = 4
        if header_end == -1:
            header_end = part.find(b"\n\n")
            sep_len = 2
        if header_end == -1:
            continue
        headers_raw = part[:header_end].decode("utf-8", errors="replace")
        file_match = re.search(r'filename="([^"]+)"', headers_raw)
        if not file_match:
            continue
        content = part[header_end + sep_len :]
        if content.endswith(b"\r\n"):
            content = content[:-2]
        elif content.endswith(b"\n"):
            content = content[:-1]
        return file_match.group(1), content
    raise ValueError("multipart 表单中未找到文件字段")


def make_handler(
    app: MemoryWebApp,
    *,
    read_only: bool = False,
    demo_apps: dict[str, MemoryWebApp] | None = None,
) -> type[BaseHTTPRequestHandler]:
    """构造绑定 MemoryWebApp 的 HTTP 请求处理器类."""

    class Handler(BaseHTTPRequestHandler):
        def _active_app(self, qs: dict[str, list[str]]) -> MemoryWebApp:
            if demo_apps:
                lang = (qs.get("lang", [""])[0] or self.headers.get("X-Lang", "")).strip().lower()
                if lang in demo_apps:
                    return demo_apps[lang]
            return app
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            logger.debug("HTTP %s - " + format, self.address_string(), *args)

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, html_bytes: bytes) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html_bytes)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(html_bytes)

        def _send_audio_stream(
            self,
            audio_path: Path,
            content_type: str,
            *,
            head_only: bool = False,
        ) -> None:
            total = audio_path.stat().st_size
            range_hdr = (self.headers.get("Range") or "").strip()
            start = 0
            end = total - 1
            status = HTTPStatus.OK

            if range_hdr:
                m = _RANGE_RE.match(range_hdr)
                if not m or total == 0:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{total}")
                    self.end_headers()
                    return
                start_s, end_s = m.groups()
                if start_s == "" and end_s == "":
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{total}")
                    self.end_headers()
                    return
                if start_s == "":
                    suffix_len = int(end_s)
                    if suffix_len <= 0:
                        self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                        self.send_header("Content-Range", f"bytes */{total}")
                        self.end_headers()
                        return
                    start = max(0, total - suffix_len)
                    end = total - 1
                else:
                    start = int(start_s)
                    end = int(end_s) if end_s else total - 1
                if start >= total or start > end:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{total}")
                    self.end_headers()
                    return
                end = min(end, total - 1)
                status = HTTPStatus.PARTIAL_CONTENT

            length = max(0, end - start + 1) if total > 0 else 0
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            self.send_header("Cache-Control", "private, max-age=300")
            if status == HTTPStatus.PARTIAL_CONTENT:
                self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
            self.end_headers()
            if head_only or length == 0:
                return

            remaining = length
            try:
                with audio_path.open("rb") as fh:
                    fh.seek(start)
                    while remaining > 0:
                        chunk = fh.read(min(_AUDIO_CHUNK_BYTES, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def do_HEAD(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            qs = parse_qs(parsed.query)
            target_app = self._active_app(qs)
            m_audio = re.fullmatch(r"/api/audio/(\d+)", path)
            if m_audio:
                if not self._require_write_auth(qs, is_write=False):
                    return
                try:
                    audio_path, mime = target_app.resolve_audio_file(int(m_audio.group(1)))
                    self._send_audio_stream(audio_path, mime, head_only=True)
                except KeyError:
                    self.send_response(HTTPStatus.NOT_FOUND)
                    self.end_headers()
                return
            self.send_response(HTTPStatus.NOT_FOUND)
            self.end_headers()

        def _read_json_body(self) -> dict[str, Any]:
            length_raw = self.headers.get("Content-Length", "0")
            try:
                length = int(length_raw)
            except ValueError as exc:
                raise ValueError("非法的 Content-Length") from exc
            if length <= 0:
                return {}
            raw = self.rfile.read(min(length, 2 * 1024 * 1024))
            try:
                data = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"JSON 请求体解析失败：{exc}") from exc
            if not isinstance(data, dict):
                raise ValueError("JSON 请求体必须是对象")
            return data

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            qs = parse_qs(parsed.query)
            cur_app = self._active_app(qs)

            try:
                if path == "/":
                    if not _UI_HTML_PATH.is_file():
                        self._send_json({"error": "UI HTML missing"}, HTTPStatus.INTERNAL_SERVER_ERROR)
                        return
                    self._send_html(_UI_HTML_PATH.read_bytes())
                    return

                if (
                    app._config.web_require_auth_for_reads
                    and path.startswith("/api/")
                    and path != "/api/health"
                ):
                    if not self._require_write_auth(qs, is_write=False):
                        return

                if path == "/api/stats":
                    self._send_json(cur_app.get_stats())
                    return

                if path == "/api/calendar":
                    month = qs.get("month", [None])[0]
                    self._send_json(cur_app.get_calendar(month))
                    return

                if path.startswith("/api/day/"):
                    date_str = path[len("/api/day/") :]
                    self._send_json(cur_app.get_day(date_str))
                    return

                if path == "/api/search":
                    q = qs.get("q", [""])[0]
                    scene = qs.get("scene", [None])[0]
                    speaker = qs.get("speaker", [None])[0]
                    date = qs.get("date", [None])[0]
                    limit_raw = qs.get("limit", ["20"])[0]
                    limit = int(limit_raw) if limit_raw.isdigit() else 20
                    self._send_json(
                        cur_app.search(query=q, scene=scene, speaker=speaker, date=date, limit=limit)
                    )
                    return

                if path == "/api/commitments":
                    status = qs.get("status", ["open"])[0]
                    person = qs.get("person", [None])[0]
                    limit_raw = qs.get("limit", ["50"])[0]
                    limit = int(limit_raw) if limit_raw.isdigit() else 50
                    self._send_json(cur_app.list_commitments(status=status, person=person, limit=limit))
                    return

                if path == "/api/people":
                    limit_raw = qs.get("limit", ["30"])[0]
                    limit = int(limit_raw) if limit_raw.isdigit() else 30
                    self._send_json(cur_app.list_people(limit=limit))
                    return

                if path.startswith("/api/person/"):
                    person_name = unquote(path[len("/api/person/") :]).strip()
                    limit_raw = qs.get("limit", ["20"])[0]
                    limit = int(limit_raw) if limit_raw.isdigit() else 20
                    self._send_json(cur_app.get_person(person_name, limit=limit))
                    return

                if path == "/api/health":
                    self._send_json(cur_app.get_health())
                    return

                m_audio = re.fullmatch(r"/api/audio/(\d+)", path)
                if m_audio:
                    if not self._require_write_auth(qs, is_write=False):
                        return
                    audio_path, mime = cur_app.resolve_audio_file(int(m_audio.group(1)))
                    self._send_audio_stream(audio_path, mime)
                    return

                if path == "/api/speakers/discover":
                    days_raw = qs.get("days", ["14"])[0]
                    min_raw = qs.get("min_samples", ["3"])[0]
                    days = int(days_raw) if days_raw.isdigit() else 14
                    min_samples = int(min_raw) if min_raw.isdigit() else 3
                    self._send_json(cur_app.discover_speakers(days=days, min_samples=min_samples))
                    return

                if path == "/api/digest":
                    week = qs.get("week", [None])[0]
                    days_raw = qs.get("days", [None])[0]
                    stale_raw = qs.get("stale_days", ["7"])[0]
                    days_val = int(days_raw) if (days_raw and days_raw.isdigit()) else None
                    stale_val = int(stale_raw) if stale_raw.isdigit() else 7
                    self._send_json(
                        cur_app.get_digest(week=week, days=days_val, stale_days=stale_val)
                    )
                    return

                if path == "/api/hotwords":
                    self._send_json(cur_app.list_hotwords())
                    return

                if path == "/api/pack":
                    q = qs.get("q", [""])[0]
                    person = qs.get("person", [None])[0]
                    scene = qs.get("scene", [None])[0]
                    date = qs.get("date", [None])[0]
                    date_from = qs.get("date_from", [None])[0]
                    date_to = qs.get("date_to", [None])[0]
                    days_raw = qs.get("days", [None])[0]
                    tok_raw = qs.get("max_tokens", ["2400"])[0]
                    fmt = qs.get("format", ["markdown"])[0]
                    days_val = int(days_raw) if (days_raw and days_raw.isdigit()) else None
                    max_tok = int(tok_raw) if tok_raw.isdigit() else 2400
                    self._send_json(
                        cur_app.get_context_pack(
                            query=q,
                            person=person,
                            scene=scene,
                            date=date,
                            date_from=date_from,
                            date_to=date_to,
                            days=days_val,
                            max_tokens=max_tok,
                            output_format=fmt,
                        )
                    )
                    return

                if path == "/api/export":
                    def _qbool(key: str, default: bool) -> bool:
                        raw = qs.get(key, [None])[0]
                        if raw is None:
                            return default
                        low = raw.strip().lower()
                        if low in ("1", "true", "yes", "on"):
                            return True
                        if low in ("0", "false", "no", "off"):
                            return False
                        return default

                    q = qs.get("q", [""])[0]
                    person = qs.get("person", [None])[0]
                    scene = qs.get("scene", [None])[0]
                    date = qs.get("date", [None])[0]
                    date_from = qs.get("date_from", [None])[0]
                    date_to = qs.get("date_to", [None])[0]
                    days_raw = qs.get("days", [None])[0]
                    days_val = int(days_raw) if (days_raw and days_raw.isdigit()) else None
                    fmt = qs.get("format", ["markdown"])[0]
                    redact_flag = _qbool("redact", True)
                    alias_flag = _qbool("alias_speakers", False)
                    summary_only_flag = _qbool("summary_only", False)
                    download_flag = _qbool("download", False)
                    redact_terms = qs.get("redact_terms", [""])[0]

                    res = cur_app.get_export(
                        query=q,
                        person=person,
                        scene=scene,
                        date=date,
                        date_from=date_from,
                        date_to=date_to,
                        days=days_val,
                        output_format=fmt,
                        redact=redact_flag,
                        alias_speakers=alias_flag,
                        redact_terms=redact_terms,
                        summary_only=summary_only_flag,
                    )
                    if download_flag:
                        raw_bytes = res.rendered_text.encode("utf-8")
                        self.send_response(HTTPStatus.OK)
                        self.send_header(
                            "Content-Type",
                            EXPORT_MIME_TYPES.get(res.format, "text/plain; charset=utf-8"),
                        )
                        self.send_header(
                            "Content-Disposition",
                            f'attachment; filename="{res.suggested_filename}"',
                        )
                        self.send_header("Content-Length", str(len(raw_bytes)))
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                        self.wfile.write(raw_bytes)
                    else:
                        self._send_json(res.to_dict(include_text=True))
                    return

                self._send_json({"error": f"Not found: {path}"}, HTTPStatus.NOT_FOUND)
            except KeyError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            except Exception as exc:  # noqa: BLE001
                logger.exception("Web API 异常")
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

        def _require_write_auth(self, qs: dict[str, list[str]], *, is_write: bool = True) -> bool:
            if is_write and read_only:
                self._send_json(
                    {"error": "Public demo is read-only. Run `python -m core.cli demo --open` locally to edit."},
                    HTTPStatus.FORBIDDEN,
                )
                return False
            expected = app._config.web_auth_token
            if not expected:
                return True
            auth_hdr = self.headers.get("Authorization", "")
            bearer = auth_hdr[7:].strip() if auth_hdr.lower().startswith("bearer ") else ""
            token = self.headers.get("X-Token", "").strip() or bearer or (qs.get("token", [""])[0].strip())
            if token and hmac.compare_digest(token, expected):
                return True
            self._send_json(
                {"error": "Unauthorized: missing or invalid WEB_AUTH_TOKEN"},
                HTTPStatus.UNAUTHORIZED,
            )
            return False

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            qs = parse_qs(parsed.query)
            if not self._require_write_auth(qs):
                return
            try:
                if path == "/api/upload":
                    length_raw = self.headers.get("Content-Length", "0")
                    length = int(length_raw) if length_raw.isdigit() else 0
                    if length <= 0 or length > 200 * 1024 * 1024:
                        raise ValueError("上传文件大小非法（需在 1B ~ 200MB 之间）")
                    raw_body = self.rfile.read(length)
                    ctype = self.headers.get("Content-Type", "")
                    if "multipart/form-data" in ctype.lower():
                        filename, file_bytes = _parse_multipart_file(ctype, raw_body)
                    else:
                        raw_hdr = self.headers.get("X-Filename", "")
                        filename = qs.get("filename", [unquote(raw_hdr) if raw_hdr else "voice_note.m4a"])[0]
                        file_bytes = raw_body
                    kind = qs.get("source_kind", [SourceKind.PHONE_UPLOAD.value])[0]
                    rec_raw = qs.get("recorded_at", [None])[0]
                    rec_at = float(rec_raw) if rec_raw else None
                    self._send_json(
                        app.upload_audio(
                            filename=filename,
                            payload=file_bytes,
                            source_kind=kind,
                            recorded_at=rec_at,
                        )
                    )
                    return

                m_comm = re.fullmatch(r"/api/commitments/(\d+)/status", path)
                if m_comm:
                    body = self._read_json_body()
                    status = str(body.get("status", "")).strip()
                    self._send_json(app.update_commitment_status(int(m_comm.group(1)), status))
                    return

                if path == "/api/speakers/discover/enroll":
                    body = self._read_json_body()
                    name = str(body.get("name", "")).strip()
                    raw_ids = body.get("sample_ids") or []
                    if not isinstance(raw_ids, list):
                        raise ValueError("sample_ids 必须是整数数组")
                    sample_ids = [int(x) for x in raw_ids]
                    relabel = bool(body.get("relabel", True))
                    self._send_json(
                        app.enroll_discovered_speaker(
                            name=name,
                            sample_ids=sample_ids,
                            relabel=relabel,
                        )
                    )
                    return

                if path == "/api/speakers/discover/ignore":
                    body = self._read_json_body()
                    raw_name = str(body.get("name", "")).strip() or None
                    cluster_id = str(body.get("cluster_id", "")).strip() or None
                    raw_ids = body.get("sample_ids") or []
                    if not isinstance(raw_ids, list):
                        raise ValueError("sample_ids 必须是整数数组")
                    sample_ids = [int(x) for x in raw_ids]
                    relabel = bool(body.get("relabel", True))
                    self._send_json(
                        app.ignore_discovered_speaker(
                            sample_ids=sample_ids,
                            name=raw_name,
                            cluster_id=cluster_id,
                            relabel=relabel,
                        )
                    )
                    return

                if path == "/api/speakers/assign":
                    body = self._read_json_body()
                    raw_id = body.get("memory_id")
                    if raw_id is None:
                        raise ValueError("缺少必填字段 memory_id")
                    try:
                        mem_id = int(raw_id)
                    except (TypeError, ValueError) as exc:
                        raise ValueError(f"非法的 memory_id：{raw_id!r}") from exc
                    old_label = str(body.get("old_label", "")).strip()
                    new_name = str(body.get("new_name", "")).strip()
                    update_vp = bool(body.get("update_voiceprint", False))
                    start_sec = body.get("start_sec")
                    end_sec = body.get("end_sec")
                    self._send_json(
                        app.assign_speaker(
                            memory_id=mem_id,
                            old_label=old_label,
                            new_name=new_name,
                            update_voiceprint=update_vp,
                            start_sec=float(start_sec) if start_sec is not None else None,
                            end_sec=float(end_sec) if end_sec is not None else None,
                        )
                    )
                    return

                if path == "/api/hotwords":
                    body = self._read_json_body()
                    canonical = str(body.get("canonical", "")).strip()
                    aliases = body.get("aliases")
                    replace_aliases = bool(body.get("replace_aliases", False))
                    apply_hist = bool(body.get("apply_history", False))
                    self._send_json(
                        app.save_hotword(
                            canonical=canonical,
                            aliases=aliases,
                            replace_aliases=replace_aliases,
                            apply_history=apply_hist,
                        )
                    )
                    return

                if path == "/api/hotwords/apply-history":
                    body = self._read_json_body()
                    dry_run = bool(body.get("dry_run", True))
                    days_raw = body.get("days", 0)
                    days = int(days_raw) if str(days_raw).isdigit() else 0
                    self._send_json(app.apply_hotwords_history(dry_run=dry_run, days=days))
                    return

                self._send_json({"error": f"Not found: {path}"}, HTTPStatus.NOT_FOUND)
            except KeyError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            except Exception as exc:  # noqa: BLE001
                logger.exception("Web POST API 异常")
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

        def do_DELETE(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            qs = parse_qs(parsed.query)
            if not self._require_write_auth(qs):
                return
            try:
                m_mem = re.fullmatch(r"/api/memory/(\d+)", path)
                if m_mem:
                    delete_audio = qs.get("delete_audio", ["true"])[0].lower() not in {"0", "false", "no"}
                    self._send_json(app.delete_memory(int(m_mem.group(1)), delete_audio=delete_audio))
                    return

                if path == "/api/hotwords":
                    canon = unquote(qs.get("canonical", [""])[0]).strip()
                    if not canon:
                        raise ValueError("缺少必填参数 canonical")
                    self._send_json(app.delete_hotword(canon))
                    return

                m_ign = re.fullmatch(r"/api/speakers/ignored(?:/([^/]+))?", path)
                if m_ign:
                    raw_target = m_ign.group(1)
                    target_name = (
                        unquote(raw_target).strip()
                        if raw_target
                        else unquote(qs.get("name", [""])[0]).strip()
                    )
                    if not target_name:
                        raise ValueError("缺少必填参数 name")
                    relabel = qs.get("relabel", ["true"])[0].lower() not in {"0", "false", "no"}
                    self._send_json(app.unignore_speaker_profile(name=target_name, relabel=relabel))
                    return

                self._send_json({"error": f"Not found: {path}"}, HTTPStatus.NOT_FOUND)
            except (KeyError, FileNotFoundError) as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
            except PermissionError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.FORBIDDEN)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            except Exception as exc:  # noqa: BLE001
                logger.exception("Web DELETE API 异常")
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    return Handler


def create_web_server(
    store: MemoryStore,
    config: Config,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    demo_mode: bool = False,
    read_only: bool = False,
    demo_locales: dict[str, tuple[Config, MemoryStore]] | None = None,
) -> ThreadingHTTPServer:
    """创建本地 Web 看板服务器实例."""
    app = MemoryWebApp(store, config, demo_mode=demo_mode)
    demo_apps: dict[str, MemoryWebApp] | None = None
    if demo_locales:
        demo_apps = {
            code: MemoryWebApp(loc_store, loc_cfg, demo_mode=True)
            for code, (loc_cfg, loc_store) in demo_locales.items()
        }
    return ThreadingHTTPServer(
        (host, port),
        make_handler(app, read_only=read_only, demo_apps=demo_apps),
    )


def serve_web(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    config: Config | None = None,
) -> None:
    """阻塞启动本地 Web 看板."""
    from core.memory import open_memory_store

    cfg = config or load_config()
    store = open_memory_store(cfg)
    server = create_web_server(store, cfg, host=host, port=port)
    logger.info("Home Audio Brain Web 看板已启动：http://%s:%d", host, port)
    try:
        server.serve_forever()
    finally:
        server.server_close()
