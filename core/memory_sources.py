"""可插拔多源个人记忆契约（MemorySource）.

参考多源问问（AskSourceProvider）设计：
- 检索层不绑死单一表结构，通过统一 `MemorySource` 协议接入多种个人记忆源；
- 当前内置 `VoiceMemorySource`（封装 `MemoryStore` 的语音记忆检索），
  后续接入 Obsidian 手写笔记、Git 提交记录或日程文档时只需实现同一协议即可并入统一检索。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from core.query_parser import ParsedQuery, parse_query

if TYPE_CHECKING:
    from core.memory import MemoryItem, MemoryStore


@dataclass(frozen=True, slots=True)
class MemoryHit:
    """统一的多源记忆检索命中项."""

    source_type: str
    title: str
    date: str
    snippet: str
    uri: str
    score: float = 0.0
    speakers: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    memory_item: "MemoryItem | None" = None

    def to_dict(self, *, include_transcript: bool = False) -> dict[str, Any]:
        if self.memory_item is not None:
            payload = self.memory_item.to_dict(include_transcript=include_transcript)
            payload["source_type"] = self.source_type
            return payload
        return {
            "source_type": self.source_type,
            "title": self.title,
            "date": self.date,
            "snippet": self.snippet,
            "uri": self.uri,
            "score": round(self.score, 4),
            "speakers": list(self.speakers),
            "metadata": self.metadata,
        }


@runtime_checkable
class MemorySource(Protocol):
    """个人记忆源插件契约."""

    @property
    def source_type(self) -> str:
        """记忆源类型标识，如 'voice'、'obsidian_note'、'git_log'."""

    def search(self, parsed: ParsedQuery, *, limit: int = 10) -> list[MemoryHit]:
        """根据解析后的结构化查询返回匹配条目."""


class VoiceMemorySource:
    """语音记忆库适配器（包装 MemoryStore）."""

    source_type: str = "voice"

    def __init__(self, store: "MemoryStore") -> None:
        self._store = store

    def search(self, parsed: ParsedQuery, *, limit: int = 10) -> list[MemoryHit]:
        items = self._store.search_parsed(parsed, limit=limit)
        hits: list[MemoryHit] = []
        total = max(1, len(items))
        for rank, item in enumerate(items):
            snippet = (item.summary or item.transcript or "").strip()[:240]
            hits.append(
                MemoryHit(
                    source_type=self.source_type,
                    title=item.source_name,
                    date=item.recorded_date,
                    snippet=snippet,
                    uri=str(item.markdown_path),
                    score=1.0 - (rank / (total + 1)),
                    speakers=item.speakers,
                    metadata={"scene": item.scene, "id": item.id},
                    memory_item=item,
                )
            )
        return hits


class MemorySourceRegistry:
    """多源记忆联合检索注册表."""

    def __init__(self, sources: list[MemorySource] | None = None) -> None:
        self._sources: dict[str, MemorySource] = {}
        for src in sources or []:
            self.register(src)

    def register(self, source: MemorySource) -> None:
        self._sources[source.source_type] = source

    @property
    def source_types(self) -> list[str]:
        return list(self._sources.keys())

    def search(
        self,
        query: str,
        *,
        limit: int = 10,
        source_types: list[str] | None = None,
        known_speakers: list[str] | None = None,
    ) -> tuple[ParsedQuery, list[MemoryHit]]:
        parsed = parse_query(query, known_speakers=known_speakers or ())
        targets = (
            [self._sources[st] for st in source_types if st in self._sources]
            if source_types
            else list(self._sources.values())
        )
        hits: list[MemoryHit] = []
        for source in targets:
            hits.extend(source.search(parsed, limit=limit))
        hits.sort(key=lambda h: (h.score, h.date), reverse=True)
        return parsed, hits[:limit]
