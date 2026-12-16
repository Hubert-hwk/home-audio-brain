"""个人热词表（Hotwords）与同音错词确定性纠正.

发挥桌面/家庭主机算力与个人知识库优势：
1. 在 LLM 提炼前执行确定性同音词/别名纠偏（保留原始时间戳与说话人标签）；
2. 将个人专有名词清单注入 LLM 上下文提示，辅助二次语义精校；
3. 支持 `规范词=错词1,错词2` 与纯 `规范词`（英文/混写大小写归一化）两种写法。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class HotwordEntry:
    """单条热词配置."""

    canonical: str
    aliases: tuple[str, ...] = ()


class HotwordGlossary:
    """个人热词表."""

    def __init__(self, entries: list[HotwordEntry] | tuple[HotwordEntry, ...] = ()) -> None:
        self._entries = tuple(entries)
        pairs: list[tuple[str, str]] = []
        terms: list[str] = []
        seen_terms: set[str] = set()
        for entry in self._entries:
            canon = entry.canonical.strip()
            if not canon:
                continue
            if canon not in seen_terms:
                seen_terms.add(canon)
                terms.append(canon)
            for alias in entry.aliases:
                al = alias.strip()
                if al and al != canon:
                    pairs.append((al, canon))
        # 长词优先匹配，防止短别名抢先部分替换
        pairs.sort(key=lambda item: len(item[0]), reverse=True)
        self._terms = tuple(terms)
        self._replacements = tuple(pairs)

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
                    a.strip() for a in re.split(r"[,，;；]", alias_part) if a.strip()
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
        """对转写文本做确定性纠偏，返回 (纠偏后文本, 命中替换次数)."""
        if not text:
            return text, 0
        updated = text
        hits = 0

        # 1. 显式别名替换
        for alias, canon in self._replacements:
            if alias.isascii():
                pattern = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(alias)}(?![A-Za-z0-9_])", re.IGNORECASE)
            else:
                pattern = re.compile(re.escape(alias))
            updated, count = pattern.subn(canon, updated)
            hits += count

        # 2. ASCII/混写专有名词大小写规范化（如 antigravity -> Antigravity）
        for canon in self._terms:
            if not canon.isascii() or len(canon) < 3:
                continue
            pattern = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(canon)}(?![A-Za-z0-9_])", re.IGNORECASE)

            def _replace_if_diff(match: re.Match[str], target: str = canon) -> str:
                nonlocal hits
                if match.group(0) != target:
                    hits += 1
                return target

            updated = pattern.sub(_replace_if_diff, updated)

        return updated, hits

    def prompt_hint(self, *, limit: int = 80) -> str:
        """生成可注入 LLM 提示词的专有名词参考列表."""
        if not self._terms:
            return ""
        return "、".join(self._terms[:limit])


def add_hotword(
    path: Path,
    canonical: str,
    aliases: list[str] | tuple[str, ...] = (),
) -> HotwordEntry:
    """向热词文件追加或合并一条热词记录."""
    canon = canonical.strip()
    if not canon:
        raise ValueError("热词规范名称不能为空")
    clean_aliases = [a.strip() for a in aliases if a.strip() and a.strip() != canon]

    path.parent.mkdir(parents=True, exist_ok=True)
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else [
        "# Home Audio Brain 个人热词表（格式：规范词 或 规范词=错词1,错词2）"
    ]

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
            if "=" in stripped:
                old_aliases = [
                    a.strip() for a in re.split(r"[,，;；]", stripped.split("=", 1)[1]) if a.strip()
                ]
                for oa in old_aliases:
                    if oa not in merged_aliases:
                        merged_aliases.append(oa)
            entry_line = f"{canon}={','.join(merged_aliases)}" if merged_aliases else canon
            new_lines.append(entry_line)
        else:
            new_lines.append(raw_line)

    if not replaced:
        entry_line = f"{canon}={','.join(merged_aliases)}" if merged_aliases else canon
        new_lines.append(entry_line)

    path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    return HotwordEntry(canonical=canon, aliases=tuple(merged_aliases))
