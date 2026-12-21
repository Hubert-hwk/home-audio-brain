"""个人热词表（Hotwords）、单遍幂等同音纠偏与历史记忆安全回刷.

核心特性：
1. 单遍最长优先联合正则（100% 数学幂等）：
   - `规范词` 自身作为最高优先级保护分支参与匹配，彻底解决包含型词条（如 `任务TODO表=TODO表,图度表`）
     在多次执行或回刷历史时的二次膨胀问题；
   - 统一采用函数回调替换，100% 免疫规范词中包含 `\\1` / `\\g` 等反斜杠转义符导致的 `re.error`；
   - 纯英文/数字词条自动加词边界保护，避免短词误伤长单词内部。
2. 原子持久化 CRUD（`upsert_hotword` / `remove_hotword` / `add_hotword`）：
   - 拦截换行符、`=` 格式注入及单字符纯 ASCII 高危别名，使用同目录临时文件 + `os.replace` 原子落盘。
3. 历史记忆与 Markdown 安全回刷（`apply_hotwords_to_history`）：
   - 默认 `dry_run=True` 预览对比；
   - 严格保护转写 `[MM:SS] [说话人]` 前缀与 Markdown 顶部 YAML Frontmatter，仅纠偏正文、摘要、口头标记与待办承诺，
     单事务同步更新 SQLite（自动触发 FTS5 索引更新）与磁盘 Markdown。
"""

from __future__ import annotations

import json
import os
import re
import threading
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

if TYPE_CHECKING:
    from core.memory import MemoryStore
    from core.settings import Config

_FILE_LOCK = threading.RLock()
_ALIAS_SPLIT_RE: Final[re.Pattern[str]] = re.compile(r"[,，;；]")
_TRANSCRIPT_LINE_RE: Final[re.Pattern[str]] = re.compile(
    r"^(\[(?:\d{2}:)?\d{2}:\d{2}\]\s*\[[^\]]+\]\s*)(.*)$"
)
_FRONTMATTER_RE: Final[re.Pattern[str]] = re.compile(
    r"^(---\r?\n.*?\r?\n---\r?\n)(.*)$",
    re.DOTALL,
)


@dataclass(frozen=True, slots=True)
class HotwordEntry:
    """单条热词配置."""

    canonical: str
    aliases: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "canonical": self.canonical,
            "aliases": list(self.aliases),
        }


@dataclass(frozen=True, slots=True)
class HotwordPreviewItem:
    """单条历史记忆的纠偏预览样本."""

    memory_id: int
    recorded_date: str
    source_name: str
    replacements: int
    sample_before: str
    sample_after: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "memory_id": self.memory_id,
            "recorded_date": self.recorded_date,
            "source_name": self.source_name,
            "replacements": self.replacements,
            "sample_before": self.sample_before,
            "sample_after": self.sample_after,
        }


@dataclass(frozen=True, slots=True)
class HotwordBackfillReport:
    """历史记忆与 Markdown 热词回刷报告."""

    dry_run: bool
    hotwords_count: int
    scanned_memories: int
    affected_memories: int
    total_replacements: int
    commitments_updated: int
    episode_files_updated: int
    daily_files_updated: int
    previews: list[HotwordPreviewItem] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dry_run": self.dry_run,
            "hotwords_count": self.hotwords_count,
            "scanned_memories": self.scanned_memories,
            "affected_memories": self.affected_memories,
            "total_replacements": self.total_replacements,
            "commitments_updated": self.commitments_updated,
            "episode_files_updated": self.episode_files_updated,
            "daily_files_updated": self.daily_files_updated,
            "previews": [p.to_dict() for p in self.previews],
        }


def _validate_term(term: str, *, is_alias: bool) -> str:
    clean = term.strip()
    if not clean:
        raise ValueError("热词名称不能为空")
    if any(ch in clean for ch in ("\r", "\n", "=")):
        raise ValueError(f"热词不能包含换行符或 '='：{clean!r}")
    if is_alias and len(clean) < 2 and clean.isascii() and clean.isalnum():
        raise ValueError(f"纯英文或数字别名长度至少为 2 个字符（当前：{clean!r}）")
    return clean


def parse_aliases_input(raw: str | list[str] | tuple[str, ...] | None) -> list[str]:
    """兼容逗号分隔字符串或字符串数组，解析去重后的别名列表."""
    if raw is None:
        return []
    parts: list[str] = []
    if isinstance(raw, str):
        parts = [p.strip() for p in _ALIAS_SPLIT_RE.split(raw) if p.strip()]
    else:
        for item in raw:
            for sub in _ALIAS_SPLIT_RE.split(str(item)):
                if sub.strip():
                    parts.append(sub.strip())
    dedup: list[str] = []
    seen: set[str] = set()
    for p in parts:
        if p not in seen:
            seen.add(p)
            dedup.append(p)
    return dedup


def _token_to_regex(token: str, *, case_insensitive: bool) -> str:
    escaped = re.escape(token)
    body = f"(?i:{escaped})" if case_insensitive else escaped
    if token.isascii():
        lead = r"(?<![A-Za-z0-9_])" if (token[0].isalnum() or token[0] == "_") else ""
        trail = r"(?![A-Za-z0-9_])" if (token[-1].isalnum() or token[-1] == "_") else ""
        return f"{lead}{body}{trail}"
    return body


class HotwordGlossary:
    """个人热词表（单遍最长优先联合正则，保证 100% 幂等）."""

    def __init__(self, entries: list[HotwordEntry] | tuple[HotwordEntry, ...] = ()) -> None:
        self._entries = tuple(entries)
        terms: list[str] = []
        seen_terms: set[str] = set()

        # 规则项：(token_len, is_alias_priority, regex_branch)
        # lookup_ci: token.casefold() -> canonical
        # lookup_exact: token -> canonical（用于短 ASCII 规范词精确保护）
        rule_specs: list[tuple[int, int, str]] = []
        lookup_ci: dict[str, str] = {}
        lookup_exact: dict[str, str] = {}

        for entry in self._entries:
            canon = entry.canonical.strip()
            if not canon:
                continue
            if canon not in seen_terms:
                seen_terms.add(canon)
                terms.append(canon)
                if not canon.isascii() or len(canon) >= 3:
                    lookup_ci.setdefault(canon.casefold(), canon)
                    rule_specs.append((len(canon), 0, _token_to_regex(canon, case_insensitive=True)))
                else:
                    lookup_exact.setdefault(canon, canon)
                    rule_specs.append((len(canon), 0, _token_to_regex(canon, case_insensitive=False)))

            for alias in entry.aliases:
                al = alias.strip()
                if not al or al == canon:
                    continue
                ci_key = al.casefold()
                if ci_key not in lookup_ci:
                    lookup_ci[ci_key] = canon
                    rule_specs.append((len(al), 1, _token_to_regex(al, case_insensitive=True)))

        # 按词长降序，同长度时规范词自身优先于别名
        rule_specs.sort(key=lambda item: (-item[0], item[1]))
        self._terms = tuple(terms)
        self._lookup_ci = lookup_ci
        self._lookup_exact = lookup_exact
        self._combined_re: re.Pattern[str] | None = (
            re.compile("|".join(branch for _, _, branch in rule_specs))
            if rule_specs
            else None
        )

    @property
    def entries(self) -> tuple[HotwordEntry, ...]:
        return self._entries

    @property
    def terms(self) -> tuple[str, ...]:
        return self._terms

    @classmethod
    def from_text(cls, raw: str) -> "HotwordGlossary":
        entries: list[HotwordEntry] = []
        for raw_line in raw.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                canon_part, alias_part = line.split("=", 1)
                canon = canon_part.strip()
                aliases = tuple(
                    a.strip() for a in _ALIAS_SPLIT_RE.split(alias_part) if a.strip()
                )
                if canon:
                    entries.append(HotwordEntry(canonical=canon, aliases=aliases))
            else:
                entries.append(HotwordEntry(canonical=line))
        return cls(entries)

    @classmethod
    def from_file(cls, path: Path) -> "HotwordGlossary":
        if not path.is_file():
            return cls(())
        return cls.from_text(path.read_text(encoding="utf-8"))

    def apply(self, text: str) -> tuple[str, int]:
        """对任意自由文本做确定性幂等纠偏，返回 (纠偏后文本, 实际替换次数)."""
        if not text or self._combined_re is None:
            return text, 0

        hits = 0
        lookup_exact = self._lookup_exact
        lookup_ci = self._lookup_ci

        def _repl(match: re.Match[str]) -> str:
            nonlocal hits
            matched = match.group(0)
            target = lookup_exact.get(matched)
            if target is None:
                target = lookup_ci.get(matched.casefold(), matched)
            if matched != target:
                hits += 1
            return target

        updated = self._combined_re.sub(_repl, text)
        return updated, hits

    def apply_to_transcript(self, transcript: str) -> tuple[str, int]:
        """对转写文本逐行纠偏，严格保留 `[MM:SS] [说话人]` 前缀不被误改."""
        if not transcript or self._combined_re is None:
            return transcript, 0

        out_lines: list[str] = []
        total_hits = 0
        for line in transcript.splitlines():
            m = _TRANSCRIPT_LINE_RE.match(line)
            if m:
                prefix, body = m.group(1), m.group(2)
                new_body, h = self.apply(body)
                out_lines.append(f"{prefix}{new_body}")
                total_hits += h
            else:
                new_line, h = self.apply(line)
                out_lines.append(new_line)
                total_hits += h
        return "\n".join(out_lines), total_hits

    def apply_to_markdown_document(self, md_text: str) -> tuple[str, int]:
        """对 Markdown 文档纠偏：原样保留顶部 YAML Frontmatter 及内嵌转写行的时间戳/说话人前缀."""
        if not md_text or self._combined_re is None:
            return md_text, 0

        fm = _FRONTMATTER_RE.match(md_text)
        if fm:
            frontmatter, body = fm.group(1), fm.group(2)
        else:
            frontmatter, body = "", md_text

        trailing_nl = "\n" if body.endswith("\n") else ""
        fixed_body, hits = self.apply_to_transcript(body)
        if trailing_nl and not fixed_body.endswith("\n"):
            fixed_body += "\n"
        return f"{frontmatter}{fixed_body}", hits

    def prompt_hint(self, *, limit: int = 80) -> str:
        """生成可注入 LLM 提示词的专有名词参考列表."""
        if not self._terms:
            return ""
        return "、".join(self._terms[:limit])


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    tmp_path.write_text(content, encoding="utf-8")
    os.replace(tmp_path, path)


def upsert_hotword(
    path: Path,
    canonical: str,
    aliases: list[str] | tuple[str, ...] = (),
    *,
    replace_aliases: bool = False,
) -> HotwordEntry:
    """原子新增或更新一条热词（replace_aliases=True 时覆盖旧别名，否则合并）."""
    canon = _validate_term(canonical, is_alias=False)
    clean_aliases: list[str] = []
    for raw_al in aliases:
        if not str(raw_al).strip():
            continue
        al = _validate_term(str(raw_al), is_alias=True)
        if al != canon and al not in clean_aliases:
            clean_aliases.append(al)

    with _FILE_LOCK:
        lines = (
            path.read_text(encoding="utf-8").splitlines()
            if path.is_file()
            else ["# Home Audio Brain 个人热词表（格式：规范词 或 规范词=错词1,错词2）"]
        )

        merged_aliases: list[str] = list(clean_aliases)
        replaced = False
        new_lines: list[str] = []
        for raw_line in lines:
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("#"):
                new_lines.append(raw_line)
                continue
            existing_canon = stripped.split("=", 1)[0].strip()
            if existing_canon == canon:
                replaced = True
                if not replace_aliases and "=" in stripped:
                    old_aliases = [
                        a.strip()
                        for a in _ALIAS_SPLIT_RE.split(stripped.split("=", 1)[1])
                        if a.strip()
                    ]
                    for oa in old_aliases:
                        if oa != canon and oa not in merged_aliases:
                            merged_aliases.append(oa)
                entry_line = f"{canon}={','.join(merged_aliases)}" if merged_aliases else canon
                new_lines.append(entry_line)
            else:
                new_lines.append(raw_line)

        if not replaced:
            entry_line = f"{canon}={','.join(merged_aliases)}" if merged_aliases else canon
            new_lines.append(entry_line)

        _atomic_write_text(path, "\n".join(new_lines) + "\n")
    return HotwordEntry(canonical=canon, aliases=tuple(merged_aliases))


def add_hotword(
    path: Path,
    canonical: str,
    aliases: list[str] | tuple[str, ...] = (),
) -> HotwordEntry:
    """向热词文件追加或合并一条热词记录（保留向后兼容签名）."""
    return upsert_hotword(path, canonical, aliases, replace_aliases=False)


def remove_hotword(path: Path, canonical: str) -> bool:
    """从热词文件中删除指定规范词，返回是否找到并删除."""
    canon = canonical.strip()
    if not canon:
        raise ValueError("热词名称不能为空")

    with _FILE_LOCK:
        if not path.is_file():
            return False
        lines = path.read_text(encoding="utf-8").splitlines()
        new_lines: list[str] = []
        removed = False
        for raw_line in lines:
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("#"):
                new_lines.append(raw_line)
                continue
            existing_canon = stripped.split("=", 1)[0].strip()
            if existing_canon == canon:
                removed = True
                continue
            new_lines.append(raw_line)

        if removed:
            _atomic_write_text(path, "\n".join(new_lines) + "\n")
        return removed


def _extract_changed_line_pair(before: str, after: str) -> tuple[str, str]:
    for b_line, a_line in zip(before.splitlines(), after.splitlines(), strict=False):
        if b_line != a_line:
            return b_line.strip()[:140], a_line.strip()[:140]
    return before.strip()[:140], after.strip()[:140]


def apply_hotwords_to_history(
    store: "MemoryStore",
    config: "Config",
    *,
    dry_run: bool = True,
    days: int = 0,
    include_daily: bool = True,
    max_previews: int = 20,
) -> HotwordBackfillReport:
    """将当前热词表安全回刷到历史记忆、待办承诺与 Markdown 日记（默认 dry_run=True）."""
    hw_path = config.paths.effective_hotwords_path
    glossary = HotwordGlossary.from_file(hw_path)
    if not glossary.entries:
        return HotwordBackfillReport(
            dry_run=bool(dry_run),
            hotwords_count=0,
            scanned_memories=0,
            affected_memories=0,
            total_replacements=0,
            commitments_updated=0,
            episode_files_updated=0,
            daily_files_updated=0,
            previews=[],
        )

    date_from: str | None = None
    if days and int(days) > 0:
        date_from = (date.today() - timedelta(days=int(days))).isoformat()

    memories = store.list_recent(limit=10000, date_from=date_from)
    mem_updates: list[tuple[int, str, str, str]] = []  # (id, summary, transcript, bookmarks_json)
    comm_updates: list[tuple[int, str]] = []  # (commitment_id, new_content)
    episode_md_writes: list[tuple[Path, str]] = []
    daily_md_writes: list[tuple[Path, str]] = []
    previews: list[HotwordPreviewItem] = []

    total_replacements = 0

    for item in memories:
        new_transcript, h_tr = glossary.apply_to_transcript(item.transcript)
        new_summary, h_sum = glossary.apply(item.summary)
        new_bookmarks: list[str] = []
        h_bm = 0
        for bm in item.bookmarks:
            nb, hb = glossary.apply(bm)
            new_bookmarks.append(nb)
            h_bm += hb

        item_hits = h_tr + h_sum + h_bm

        # 扫描该记忆关联的承诺内容
        for comm in store.list_commitments_for_memory(item.id):
            new_c, hc = glossary.apply(comm.content)
            if hc > 0 and new_c != comm.content:
                comm_updates.append((comm.id, new_c))
                item_hits += hc

        if (h_tr + h_sum + h_bm) > 0:
            mem_updates.append(
                (
                    item.id,
                    new_summary,
                    new_transcript,
                    json.dumps(new_bookmarks, ensure_ascii=False),
                )
            )

        if item.markdown_path.is_file():
            try:
                raw_md = item.markdown_path.read_text(encoding="utf-8")
                fixed_md, h_md = glossary.apply_to_markdown_document(raw_md)
                if h_md > 0 and fixed_md != raw_md:
                    episode_md_writes.append((item.markdown_path, fixed_md))
            except OSError:
                pass

        if item_hits > 0:
            total_replacements += item_hits
            if len(previews) < max_previews:
                if h_tr > 0:
                    sb, sa = _extract_changed_line_pair(item.transcript, new_transcript)
                elif h_sum > 0:
                    sb, sa = _extract_changed_line_pair(item.summary, new_summary)
                else:
                    sb, sa = "(commitment / bookmark)", "(updated)"
                previews.append(
                    HotwordPreviewItem(
                        memory_id=item.id,
                        recorded_date=item.recorded_date,
                        source_name=item.source_name,
                        replacements=item_hits,
                        sample_before=sb,
                        sample_after=sa,
                    )
                )

    if include_daily:
        daily_dir = config.paths.vault / "daily"
        if daily_dir.is_dir():
            for md_file in sorted(daily_dir.glob("*.md")):
                if date_from and md_file.stem < date_from:
                    continue
                try:
                    raw_daily = md_file.read_text(encoding="utf-8")
                    fixed_daily, h_daily = glossary.apply_to_markdown_document(raw_daily)
                    if h_daily > 0 and fixed_daily != raw_daily:
                        daily_md_writes.append((md_file, fixed_daily))
                except OSError:
                    pass

    affected_ids = {m[0] for m in mem_updates}
    if not dry_run:
        if mem_updates or comm_updates:
            store.apply_hotword_updates_batch(mem_updates, comm_updates)
        for md_path, content in episode_md_writes:
            _atomic_write_text(md_path, content)
        for md_path, content in daily_md_writes:
            _atomic_write_text(md_path, content)

    return HotwordBackfillReport(
        dry_run=bool(dry_run),
        hotwords_count=len(glossary.entries),
        scanned_memories=len(memories),
        affected_memories=max(len(affected_ids), len(previews)),
        total_replacements=total_replacements,
        commitments_updated=len(comm_updates),
        episode_files_updated=len(episode_md_writes),
        daily_files_updated=len(daily_md_writes),
        previews=previews,
    )
