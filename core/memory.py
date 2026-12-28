"""个人语音记忆索引（SQLite FTS5）与每日语音日记合成.

解决「只写进去却翻不出来」和「不写日记」两个核心痛点：
1. MemoryStore：基于 SQLite FTS5（trigram 分词 + 短词 LIKE 兜底），
   支持中英文关键词、场景、日期、说话人多维检索，零外部向量库依赖。
2. generate_daily_journal：把某一天的全部语音片段（独白闪念、朋友交流、
   深度讨论、零碎留档）合成为一篇温暖、可回溯的《每日语音日记》
   （data/vault/daily/YYYY-MM-DD.md），支持 LLM 润色与离线 --no-llm 两种模式。
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import threading
import time
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from core.audio_source import SOURCE_KIND_LABELS, SourceKind
from core.embeddings import EmbeddingConfig, LocalEmbedder, blob_to_vector, vector_to_blob
from core.query_parser import ParsedQuery, parse_query
from core.scenes import SCENE_LABELS_ZH, SceneType
from core.settings import Config
from core.summarizer import SummarizeError, _chat, _make_client, _make_cloud_fallback_client

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

# 通用的“本人”说话人别名（中英双语，大小写不敏感）
DEFAULT_OWNER_ALIASES: Final[frozenset[str]] = frozenset(
    {"我", "我本人", "me", "self", "owner"}
)


def normalize_owner_alias(
    name: str,
    *,
    extra_aliases: list[str] | tuple[str, ...] | set[str] = (),
) -> str:
    """将常见的本人别名（如 我本人 / me / self / owner）统一归一化为 '我'."""
    clean = str(name or "").strip()
    if not clean:
        return ""
    lowered = clean.casefold()
    if lowered in DEFAULT_OWNER_ALIASES:
        return "我"
    if extra_aliases and lowered in {a.strip().casefold() for a in extra_aliases if a.strip()}:
        return "我"
    return clean

_MEMORY_SCHEMA: Final[str] = """
CREATE TABLE IF NOT EXISTS memories (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    recorded_date  TEXT    NOT NULL,
    created_at     REAL    NOT NULL,
    source_name    TEXT    NOT NULL,
    scene          TEXT    NOT NULL,
    duration_sec   REAL    NOT NULL DEFAULT 0.0,
    speakers_json  TEXT    NOT NULL DEFAULT '[]',
    bookmarks_json TEXT    NOT NULL DEFAULT '[]',
    summary        TEXT    NOT NULL DEFAULT '',
    transcript     TEXT    NOT NULL DEFAULT '',
    markdown_path  TEXT    NOT NULL UNIQUE,
    private        INTEGER NOT NULL DEFAULT 0,
    source_id      TEXT    NOT NULL DEFAULT '',
    source_kind    TEXT    NOT NULL DEFAULT 'file_import'
);

CREATE INDEX IF NOT EXISTS idx_memories_date ON memories(recorded_date);
CREATE INDEX IF NOT EXISTS idx_memories_scene ON memories(scene);
CREATE INDEX IF NOT EXISTS idx_memories_created ON memories(created_at);

CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
    source_name,
    summary,
    transcript,
    bookmarks,
    speakers,
    content='memories',
    content_rowid='id',
    tokenize='trigram'
);

CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
    INSERT INTO memories_fts(rowid, source_name, summary, transcript, bookmarks, speakers)
    VALUES (new.id, new.source_name, new.summary, new.transcript, new.bookmarks_json, new.speakers_json);
END;

CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, source_name, summary, transcript, bookmarks, speakers)
    VALUES ('delete', old.id, old.source_name, old.summary, old.transcript, old.bookmarks_json, old.speakers_json);
END;

CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, source_name, summary, transcript, bookmarks, speakers)
    VALUES ('delete', old.id, old.source_name, old.summary, old.transcript, old.bookmarks_json, old.speakers_json);
    INSERT INTO memories_fts(rowid, source_name, summary, transcript, bookmarks, speakers)
    VALUES (new.id, new.source_name, new.summary, new.transcript, new.bookmarks_json, new.speakers_json);
END;

CREATE TABLE IF NOT EXISTS memory_embeddings (
    memory_id   INTEGER PRIMARY KEY REFERENCES memories(id) ON DELETE CASCADE,
    model_name  TEXT    NOT NULL,
    dim         INTEGER NOT NULL,
    vector_blob BLOB    NOT NULL,
    updated_at  REAL    NOT NULL
);

CREATE TABLE IF NOT EXISTS commitments (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    memory_id     INTEGER REFERENCES memories(id) ON DELETE CASCADE,
    owner         TEXT    NOT NULL DEFAULT '我',
    counterparty  TEXT    NOT NULL DEFAULT '',
    content       TEXT    NOT NULL,
    due_hint      TEXT    NOT NULL DEFAULT '',
    due_date      TEXT,
    status        TEXT    NOT NULL DEFAULT 'open',
    created_at    REAL    NOT NULL,
    updated_at    REAL    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_commitments_status ON commitments(status);
CREATE INDEX IF NOT EXISTS idx_commitments_memory ON commitments(memory_id);

CREATE TABLE IF NOT EXISTS utterance_voiceprints (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    memory_id   INTEGER NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
    line_index  INTEGER NOT NULL,
    start_sec   REAL    NOT NULL,
    end_sec     REAL    NOT NULL,
    embedding   BLOB    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_uvp_memory ON utterance_voiceprints(memory_id);
"""

_DAILY_DIARY_PROMPT: Final[str] = """你是一个懂生活、有洞察力的个人语音日记整理助手。
用户平时不爱打字写日记，而是通过全天候语音记录散步自言自语、朋友吃饭聊天、工作交流和零碎片段。

下面是用户某一天的全部语音记录摘要与片段，请你把它们合成为一篇自然、真实、有条理的《每日语音日记》，按以下 Markdown 结构输出：

## 今日概览
（2-4 句，像写给未来的自己一样，概括今天经历了什么、整体节奏和心情）

## 思考与闪念沉淀
（整理今天独白/散步时的有价值想法、灵感或问题，合并重复点；若无写"- 今日暂无独白灵感"）

## 人际与生活片段
（今天和谁聊了什么有趣的事、去了哪、吃了什么、值得记住的生活细节；若无写"- 无"）

## 推进事项与待办承诺
（把今天所有场合提到要做的事汇总去重：- [ ] 事项 — 背景/对象；若无写"- 无"）

## 今日一句话
（不超过 40 字，最能代表今天的一句话）
"""


VALID_COMMITMENT_STATUSES: Final[frozenset[str]] = frozenset({"open", "done", "dismissed"})


@dataclass(frozen=True, slots=True)
class CommitmentItem:
    """一条可追踪的口头承诺/待办."""

    id: int
    memory_id: int | None
    owner: str
    counterparty: str
    content: str
    due_hint: str
    due_date: str | None
    status: str
    created_at: float
    updated_at: float
    recorded_date: str | None = None
    source_name: str | None = None

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> CommitmentItem:
        keys = set(row.keys())
        return cls(
            id=int(row["id"]),
            memory_id=int(row["memory_id"]) if row["memory_id"] is not None else None,
            owner=row["owner"],
            counterparty=row["counterparty"],
            content=row["content"],
            due_hint=row["due_hint"],
            due_date=row["due_date"],
            status=row["status"],
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
            recorded_date=row["recorded_date"] if "recorded_date" in keys else None,
            source_name=row["source_name"] if "source_name" in keys else None,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "memory_id": self.memory_id,
            "owner": self.owner,
            "counterparty": self.counterparty,
            "content": self.content,
            "due_hint": self.due_hint,
            "due_date": self.due_date,
            "status": self.status,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "recorded_date": self.recorded_date,
            "source_name": self.source_name,
        }


@dataclass(frozen=True, slots=True)
class MemoryItem:
    """一条已入库的语音记忆."""

    id: int
    recorded_date: str
    created_at: float
    source_name: str
    scene: str
    duration_sec: float
    speakers: tuple[str, ...]
    bookmarks: tuple[str, ...]
    summary: str
    transcript: str
    markdown_path: Path
    private: bool
    source_id: str = ""
    source_kind: str = SourceKind.FILE_IMPORT.value

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> MemoryItem:
        keys = set(row.keys())
        return cls(
            id=row["id"],
            recorded_date=row["recorded_date"],
            created_at=row["created_at"],
            source_name=row["source_name"],
            scene=row["scene"],
            duration_sec=row["duration_sec"],
            speakers=tuple(json.loads(row["speakers_json"] or "[]")),
            bookmarks=tuple(json.loads(row["bookmarks_json"] or "[]")),
            summary=row["summary"],
            transcript=row["transcript"],
            markdown_path=Path(row["markdown_path"]),
            private=bool(row["private"]),
            source_id=str(row["source_id"]) if "source_id" in keys and row["source_id"] else "",
            source_kind=(
                str(row["source_kind"])
                if "source_kind" in keys and row["source_kind"]
                else SourceKind.FILE_IMPORT.value
            ),
        )

    def to_dict(self, *, include_transcript: bool = False) -> dict[str, Any]:
        """转为 JSON 友好字典（供 MCP / CLI 输出）."""
        data: dict[str, Any] = {
            "id": self.id,
            "date": self.recorded_date,
            "time": datetime.fromtimestamp(self.created_at).strftime("%H:%M:%S"),
            "source_name": self.source_name,
            "source_id": self.source_id,
            "source_kind": self.source_kind,
            "source_kind_label": SOURCE_KIND_LABELS.get(self.source_kind, self.source_kind),
            "scene": self.scene,
            "scene_label": SCENE_LABELS_ZH.get(SceneType(self.scene), self.scene)
            if self.scene in {s.value for s in SceneType}
            else self.scene,
            "duration_sec": round(self.duration_sec, 1),
            "speakers": list(self.speakers),
            "bookmarks": list(self.bookmarks),
            "summary": self.summary,
            "markdown_path": str(self.markdown_path),
            "private": self.private,
        }
        if include_transcript:
            data["transcript"] = self.transcript
        return data


class MemoryStore:
    """个人语音记忆 SQLite FTS5 存储（线程安全）."""

    def __init__(
        self,
        db_path: Path,
        *,
        embedder: LocalEmbedder | None = None,
        min_semantic_score: float = 0.42,
    ) -> None:
        self._db_path = db_path
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._embedder = embedder
        self._min_semantic_score = min_semantic_score
        self._init_schema()

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection, None, None]:
        conn = sqlite3.connect(self._db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(_MEMORY_SCHEMA)
            cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(memories)").fetchall()
            }
            if "source_id" not in cols:
                conn.execute(
                    "ALTER TABLE memories ADD COLUMN source_id TEXT NOT NULL DEFAULT ''"
                )
            if "source_kind" not in cols:
                conn.execute(
                    "ALTER TABLE memories ADD COLUMN source_kind TEXT NOT NULL DEFAULT 'file_import'"
                )
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")

    def upsert_memory(
        self,
        *,
        recorded_date: str,
        source_name: str,
        scene: str,
        duration_sec: float,
        speakers: list[str] | tuple[str, ...],
        bookmarks: list[str] | tuple[str, ...],
        summary: str,
        transcript: str,
        markdown_path: Path,
        private: bool = False,
        created_at: float | None = None,
        source_id: str = "",
        source_kind: str = SourceKind.FILE_IMPORT.value,
    ) -> int:
        """写入或更新一条语音记忆（按 markdown_path 幂等）."""
        ts = time.time() if created_at is None else created_at
        norm_speakers: list[str] = []
        for s in speakers:
            canon = normalize_owner_alias(s)
            if canon and canon not in norm_speakers:
                norm_speakers.append(canon)
        spk_json = json.dumps(norm_speakers, ensure_ascii=False)
        bm_json = json.dumps(list(bookmarks), ensure_ascii=False)
        md_str = str(markdown_path)

        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO memories (
                    recorded_date, created_at, source_name, scene, duration_sec,
                    speakers_json, bookmarks_json, summary, transcript, markdown_path, private,
                    source_id, source_kind
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(markdown_path) DO UPDATE SET
                    recorded_date = excluded.recorded_date,
                    scene = excluded.scene,
                    duration_sec = excluded.duration_sec,
                    speakers_json = excluded.speakers_json,
                    bookmarks_json = excluded.bookmarks_json,
                    summary = excluded.summary,
                    transcript = excluded.transcript,
                    private = excluded.private,
                    source_id = excluded.source_id,
                    source_kind = excluded.source_kind
                """,
                (
                    recorded_date,
                    ts,
                    source_name,
                    scene,
                    float(duration_sec),
                    spk_json,
                    bm_json,
                    summary,
                    transcript,
                    md_str,
                    1 if private else 0,
                    source_id,
                    source_kind,
                ),
            )
            row = conn.execute(
                "SELECT id FROM memories WHERE markdown_path = ?", (md_str,)
            ).fetchone()
            mem_id = int(row["id"])

        if self._embedder is not None and self._embedder.enabled:
            doc_text = self._build_embedding_text(
                source_name=source_name,
                speakers=speakers,
                bookmarks=bookmarks,
                summary=summary,
                transcript=transcript,
            )
            if doc_text:
                try:
                    vec = self._embedder.embed(doc_text)
                    self.upsert_embedding(mem_id, vec, self._embedder.model_name)
                except Exception as exc:  # noqa: BLE001 — 向量失败不阻塞主入库
                    logger.warning("记忆 #%d 语义向量计算失败，已跳过：%s", mem_id, exc)
        return mem_id

    @staticmethod
    def _build_embedding_text(
        *,
        source_name: str,
        speakers: list[str] | tuple[str, ...],
        bookmarks: list[str] | tuple[str, ...],
        summary: str,
        transcript: str,
    ) -> str:
        parts: list[str] = []
        if speakers:
            parts.append("人物：" + "、".join(speakers))
        if bookmarks:
            parts.append("标记：" + "；".join(bookmarks))
        if summary.strip():
            parts.append(summary.strip())
        if transcript.strip():
            parts.append(transcript.strip()[:1200])
        if not parts:
            parts.append(source_name)
        return "\n".join(parts)

    def upsert_embedding(self, memory_id: int, vector: np.ndarray, model_name: str) -> None:
        """写入或更新单条记忆的语义向量 BLOB."""
        blob = vector_to_blob(vector)
        dim = int(np.asarray(vector).reshape(-1).size)
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO memory_embeddings (memory_id, model_name, dim, vector_blob, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(memory_id) DO UPDATE SET
                    model_name = excluded.model_name,
                    dim = excluded.dim,
                    vector_blob = excluded.vector_blob,
                    updated_at = excluded.updated_at
                """,
                (memory_id, model_name, dim, blob, time.time()),
            )

    def reindex_embeddings(self, embedder: LocalEmbedder | None = None) -> int:
        """为库中所有记忆重建语义向量索引，返回成功编码条数."""
        active = embedder or self._embedder
        if active is None or not active.enabled:
            raise ValueError("未启用语义向量编码器（请在 .env 设置 EMBEDDING_PROVIDER=local/ollama/openai）")
        items = self.list_recent(limit=10000)
        count = 0
        for item in items:
            doc = self._build_embedding_text(
                source_name=item.source_name,
                speakers=item.speakers,
                bookmarks=item.bookmarks,
                summary=item.summary,
                transcript=item.transcript,
            )
            if not doc:
                continue
            vec = active.embed(doc)
            self.upsert_embedding(item.id, vec, active.model_name)
            count += 1
        return count

    @staticmethod
    def _build_filter_clauses(
        *,
        scene: str | None = None,
        date: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        speaker: str | None = None,
        speaker_loose: bool = False,
        alias: str = "m.",
    ) -> tuple[list[str], list[Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if scene:
            clauses.append(f"{alias}scene = ?")
            params.append(scene)
        eff_from = date or date_from
        eff_to = date or date_to
        if eff_from and eff_to and eff_from == eff_to:
            clauses.append(f"{alias}recorded_date = ?")
            params.append(eff_from)
        else:
            if eff_from:
                clauses.append(f"{alias}recorded_date >= ?")
                params.append(eff_from)
            if eff_to:
                clauses.append(f"{alias}recorded_date <= ?")
                params.append(eff_to)
        if speaker:
            pat = f"%{speaker}%"
            if speaker_loose:
                clauses.append(
                    f"({alias}speakers_json LIKE ? OR {alias}summary LIKE ? OR {alias}transcript LIKE ?)"
                )
                params.extend([pat, pat, pat])
            else:
                clauses.append(f"{alias}speakers_json LIKE ?")
                params.append(pat)
        return clauses, params

    def known_speakers(self) -> list[str]:
        """返回库中出现过的所有去重说话人名称（不含 UNKNOWN）."""
        seen: list[str] = []
        seen_set: set[str] = set()
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT speakers_json FROM memories").fetchall()
        for row in rows:
            try:
                speakers = json.loads(row["speakers_json"] or "[]")
            except ValueError:
                continue
            for spk in speakers:
                name = str(spk).strip()
                if name and name != "UNKNOWN" and name not in seen_set:
                    seen_set.add(name)
                    seen.append(name)
        return seen

    def _search_keyword(
        self,
        clean_q: str,
        *,
        scene: str | None = None,
        date: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        speaker: str | None = None,
        speaker_loose: bool = False,
        limit: int = 10,
    ) -> list[MemoryItem]:
        """纯关键词检索（FTS5 trigram + 1-2 字中文 LIKE 兜底）."""
        filters, params = self._build_filter_clauses(
            scene=scene,
            date=date,
            date_from=date_from,
            date_to=date_to,
            speaker=speaker,
            speaker_loose=speaker_loose,
            alias="m.",
        )

        where_extra = (" AND " + " AND ".join(filters)) if filters else ""

        use_fts = len(clean_q) >= 3 and '"' not in clean_q
        with self._lock, self._connect() as conn:
            if use_fts:
                fts_query = f'"{clean_q}"'
                sql = (
                    "SELECT m.* FROM memories m "
                    "JOIN memories_fts f ON m.id = f.rowid "
                    f"WHERE memories_fts MATCH ? {where_extra} "
                    "ORDER BY bm25(memories_fts), m.created_at DESC "
                    "LIMIT ?"
                )
                try:
                    rows = conn.execute(sql, [fts_query, *params, limit]).fetchall()
                    if rows:
                        return [MemoryItem.from_row(r) for r in rows]
                except sqlite3.OperationalError:
                    pass

            like_pat = f"%{clean_q}%"
            sql = (
                "SELECT m.* FROM memories m "
                "WHERE (m.summary LIKE ? OR m.transcript LIKE ? "
                "OR m.bookmarks_json LIKE ? OR m.source_name LIKE ? OR m.speakers_json LIKE ?) "
                f"{where_extra} "
                "ORDER BY m.created_at DESC LIMIT ?"
            )
            rows = conn.execute(
                sql,
                [like_pat, like_pat, like_pat, like_pat, like_pat, *params, limit],
            ).fetchall()
            return [MemoryItem.from_row(r) for r in rows]

    def search_semantic(
        self,
        query: str,
        *,
        embedder: LocalEmbedder | None = None,
        scene: str | None = None,
        date: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        speaker: str | None = None,
        speaker_loose: bool = False,
        limit: int = 10,
        min_score: float | None = None,
    ) -> list[tuple[MemoryItem, float]]:
        """纯语义向量检索（余弦相似度，单文件 SQLite + NumPy 矩阵点积）."""
        active = embedder or self._embedder
        if active is None or not active.enabled or not query.strip():
            return []

        q_vec = active.embed(query.strip())
        threshold = self._min_semantic_score if min_score is None else min_score

        extra_clauses, extra_params = self._build_filter_clauses(
            scene=scene,
            date=date,
            date_from=date_from,
            date_to=date_to,
            speaker=speaker,
            speaker_loose=speaker_loose,
            alias="m.",
        )
        clauses: list[str] = ["e.dim = ?", *extra_clauses]
        params: list[Any] = [int(q_vec.size), *extra_params]

        where_sql = " AND ".join(clauses)
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"SELECT m.*, e.vector_blob FROM memories m "
                f"JOIN memory_embeddings e ON m.id = e.memory_id "
                f"WHERE {where_sql}",
                params,
            ).fetchall()

        if not rows:
            return []

        mat = np.vstack([blob_to_vector(r["vector_blob"]) for r in rows])
        scores = mat @ q_vec
        ranked_idx = np.argsort(scores)[::-1]

        results: list[tuple[MemoryItem, float]] = []
        for idx in ranked_idx:
            score = float(scores[int(idx)])
            if score < threshold:
                break
            results.append((MemoryItem.from_row(rows[int(idx)]), score))
            if len(results) >= limit:
                break
        return results

    def search_parsed(
        self,
        parsed: ParsedQuery,
        *,
        scene: str | None = None,
        date: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        speaker: str | None = None,
        limit: int = 10,
    ) -> list[MemoryItem]:
        """按已解析的结构化查询执行混合检索（显式参数优先覆盖解析结果）."""
        eff_scene = scene or parsed.scene
        eff_from = date or date_from or parsed.date_from
        eff_to = date or date_to or parsed.date_to
        eff_speaker = speaker or parsed.speaker
        speaker_loose = bool(speaker is None and parsed.speaker and not parsed.speaker_from_known)
        clean_q = parsed.clean_query.strip()

        if not clean_q:
            return self.list_recent(
                limit=limit,
                scene=eff_scene,
                date_from=eff_from,
                date_to=eff_to,
                speaker=eff_speaker,
                speaker_loose=speaker_loose,
            )

        kw_items = self._search_keyword(
            clean_q,
            scene=eff_scene,
            date_from=eff_from,
            date_to=eff_to,
            speaker=eff_speaker,
            speaker_loose=speaker_loose,
            limit=limit * 2,
        )
        if self._embedder is None or not self._embedder.enabled:
            return kw_items[:limit]

        try:
            sem_hits = self.search_semantic(
                clean_q,
                embedder=self._embedder,
                scene=eff_scene,
                date_from=eff_from,
                date_to=eff_to,
                speaker=eff_speaker,
                speaker_loose=speaker_loose,
                limit=limit * 2,
            )
        except Exception as exc:  # noqa: BLE001 — 语义向量失败自动降级为关键词检索
            logger.warning("语义检索失败，自动降级为 FTS5 关键词检索：%s", exc)
            return kw_items[:limit]

        if not sem_hits:
            return kw_items[:limit]

        # Reciprocal Rank Fusion (RRF): 兼顾精确词命中与语义相似召回
        rrf_scores: dict[int, float] = {}
        item_map: dict[int, MemoryItem] = {}
        for rank, item in enumerate(kw_items, start=1):
            item_map[item.id] = item
            rrf_scores[item.id] = rrf_scores.get(item.id, 0.0) + 1.0 / (60.0 + rank)
        for rank, (item, _sim) in enumerate(sem_hits, start=1):
            item_map[item.id] = item
            rrf_scores[item.id] = rrf_scores.get(item.id, 0.0) + 1.0 / (60.0 + rank)

        ordered_ids = sorted(rrf_scores.keys(), key=lambda mid: rrf_scores[mid], reverse=True)
        return [item_map[mid] for mid in ordered_ids[:limit]]

    def search_with_parsed(
        self,
        query: str,
        *,
        scene: str | None = None,
        date: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        speaker: str | None = None,
        limit: int = 10,
        use_query_parser: bool = True,
    ) -> tuple[list[MemoryItem], ParsedQuery]:
        """执行混合检索并同时返回确定性解析结果."""
        clean_q = query.strip()
        if not clean_q:
            parsed = ParsedQuery(raw_query=query, clean_query="")
            items = self.list_recent(
                limit=limit,
                scene=scene,
                date=date,
                date_from=date_from,
                date_to=date_to,
                speaker=speaker,
            )
            return items, parsed

        if use_query_parser:
            parsed = parse_query(clean_q, known_speakers=self.known_speakers())
        else:
            parsed = ParsedQuery(raw_query=query, clean_query=clean_q)

        items = self.search_parsed(
            parsed,
            scene=scene,
            date=date,
            date_from=date_from,
            date_to=date_to,
            speaker=speaker,
            limit=limit,
        )
        return items, parsed

    def search(
        self,
        query: str,
        *,
        scene: str | None = None,
        date: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        speaker: str | None = None,
        limit: int = 10,
        use_query_parser: bool = True,
    ) -> list[MemoryItem]:
        """混合检索（确定性查询解析 + FTS5 关键词 + 本地语义向量 RRF 融合）."""
        items, _parsed = self.search_with_parsed(
            query,
            scene=scene,
            date=date,
            date_from=date_from,
            date_to=date_to,
            speaker=speaker,
            limit=limit,
            use_query_parser=use_query_parser,
        )
        return items

    def get_memory(self, memory_id: int) -> MemoryItem | None:
        """按 ID 查询单条语音记忆."""
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM memories WHERE id = ?", (memory_id,)
            ).fetchone()
        return MemoryItem.from_row(row) if row else None

    def delete_memory(self, memory_id: int) -> MemoryItem | None:
        """从记忆库彻底删除指定记录（级联清理向量、承诺与 FTS5 索引）."""
        item = self.get_memory(memory_id)
        if item is None:
            return None
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM memory_embeddings WHERE memory_id = ?", (memory_id,))
            conn.execute("DELETE FROM commitments WHERE memory_id = ?", (memory_id,))
            conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        return item

    def embedding_coverage(self) -> tuple[int, int]:
        """返回 (已建语义向量条数, 记忆总条数)."""
        with self._lock, self._connect() as conn:
            total = int(conn.execute("SELECT COUNT(*) AS c FROM memories").fetchone()["c"])
            embedded = int(
                conn.execute("SELECT COUNT(*) AS c FROM memory_embeddings").fetchone()["c"]
            )
        return embedded, total

    def rename_speaker_in_memory(
        self,
        memory_id: int,
        old_label: str,
        new_name: str,
    ) -> MemoryItem | None:
        """把单条记忆中的说话人标签（如 UNKNOWN / Speaker_1）回填为真实姓名并同步 Markdown."""
        old_clean = old_label.strip()
        new_clean = new_name.strip()
        if not old_clean or not new_clean:
            raise ValueError("原说话人标签与新名称均不能为空")

        item = self.get_memory(memory_id)
        if item is None:
            return None

        old_tag = f"[{old_clean}]"
        new_tag = f"[{new_clean}]"
        updated_transcript = item.transcript.replace(old_tag, new_tag)
        updated_bookmarks = [bm.replace(old_tag, new_tag) for bm in item.bookmarks]

        new_speakers: list[str] = []
        seen_spk: set[str] = set()
        replaced_in_list = False
        for spk in item.speakers:
            target = new_clean if spk == old_clean else spk
            if spk == old_clean:
                replaced_in_list = True
            if target and target != "UNKNOWN" and target not in seen_spk:
                seen_spk.add(target)
                new_speakers.append(target)
        if not replaced_in_list and new_clean not in seen_spk:
            new_speakers.append(new_clean)

        updated_summary = item.summary.replace(old_tag, new_tag)
        if old_clean.startswith(("UNKNOWN", "Speaker_", "Misc_")):
            updated_summary = updated_summary.replace(old_clean, new_clean)

        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE memories
                SET speakers_json = ?, bookmarks_json = ?, summary = ?, transcript = ?
                WHERE id = ?
                """,
                (
                    json.dumps(new_speakers, ensure_ascii=False),
                    json.dumps(updated_bookmarks, ensure_ascii=False),
                    updated_summary,
                    updated_transcript,
                    memory_id,
                ),
            )
            now = time.time()
            conn.execute(
                "UPDATE commitments SET owner = ?, updated_at = ? WHERE memory_id = ? AND owner = ?",
                (new_clean, now, memory_id, old_clean),
            )
            conn.execute(
                "UPDATE commitments SET counterparty = ?, updated_at = ? WHERE memory_id = ? AND counterparty = ?",
                (new_clean, now, memory_id, old_clean),
            )

        if item.markdown_path.is_file():
            try:
                md_text = item.markdown_path.read_text(encoding="utf-8")
                md_updated = md_text.replace(old_tag, new_tag)
                if old_clean.startswith(("UNKNOWN", "Speaker_", "Misc_")):
                    md_updated = md_updated.replace(old_clean, new_clean)
                if md_updated != md_text:
                    item.markdown_path.write_text(md_updated, encoding="utf-8")
            except OSError as exc:
                logger.warning("同步更新 Markdown 说话人失败 %s：%s", item.markdown_path, exc)

        refreshed = self.get_memory(memory_id)
        if refreshed is not None and self._embedder is not None and self._embedder.enabled:
            doc = self._build_embedding_text(
                source_name=refreshed.source_name,
                speakers=refreshed.speakers,
                bookmarks=refreshed.bookmarks,
                summary=refreshed.summary,
                transcript=refreshed.transcript,
            )
            if doc:
                try:
                    vec = self._embedder.embed(doc)
                    self.upsert_embedding(memory_id, vec, self._embedder.model_name)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("说话人更新后重建向量失败：%s", exc)
        return refreshed

    @staticmethod
    def find_speaker_time_spans(transcript: str, speaker_label: str) -> list[tuple[float, float]]:
        """从带时间戳的转写文本提取指定说话人对应的起止秒数区间."""
        ts_re = re.compile(r"^\[(?:(\d{2}):)?(\d{2}):(\d{2})\]\s*\[([^\]]+)\]")
        entries: list[tuple[float, str]] = []
        for raw_line in transcript.splitlines():
            m = ts_re.match(raw_line.strip())
            if not m:
                continue
            hh, mm, ss, spk = m.groups()
            sec = int(hh or 0) * 3600 + int(mm) * 60 + int(ss)
            entries.append((float(sec), spk.strip()))

        spans: list[tuple[float, float]] = []
        for idx, (start_s, spk) in enumerate(entries):
            if spk != speaker_label.strip():
                continue
            next_s = entries[idx + 1][0] if idx + 1 < len(entries) else start_s + 15.0
            end_s = max(start_s + 3.0, min(next_s, start_s + 30.0))
            spans.append((start_s, end_s))
        return spans

    def list_by_date(self, date_str: str) -> list[MemoryItem]:
        """按时间正序列出某一天的全部记忆片段."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM memories WHERE recorded_date = ? ORDER BY created_at ASC",
                (date_str,),
            ).fetchall()
        return [MemoryItem.from_row(r) for r in rows]

    def list_recent(
        self,
        *,
        limit: int = 20,
        scene: str | None = None,
        date: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        speaker: str | None = None,
        speaker_loose: bool = False,
    ) -> list[MemoryItem]:
        """列出最近的记忆片段."""
        clauses, params = self._build_filter_clauses(
            scene=scene,
            date=date,
            date_from=date_from,
            date_to=date_to,
            speaker=speaker,
            speaker_loose=speaker_loose,
            alias="",
        )
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM memories {where} ORDER BY created_at DESC LIMIT ?",
                [*params, limit],
            ).fetchall()
        return [MemoryItem.from_row(r) for r in rows]

    def stats(self) -> dict[str, Any]:
        """返回个人记忆库整体统计."""
        with self._lock, self._connect() as conn:
            total_row = conn.execute(
                "SELECT COUNT(*) AS cnt, COALESCE(SUM(duration_sec), 0.0) AS dur FROM memories"
            ).fetchone()
            scene_rows = conn.execute(
                "SELECT scene, COUNT(*) AS cnt FROM memories GROUP BY scene"
            ).fetchall()
            date_rows = conn.execute(
                "SELECT recorded_date, COUNT(*) AS cnt FROM memories "
                "GROUP BY recorded_date ORDER BY recorded_date DESC LIMIT 14"
            ).fetchall()
            open_commitments = int(
                conn.execute(
                    "SELECT COUNT(*) AS cnt FROM commitments WHERE status = 'open'"
                ).fetchone()["cnt"]
            )
            pending_summary_count = int(
                conn.execute(
                    "SELECT COUNT(*) AS cnt FROM memories WHERE TRIM(COALESCE(summary, '')) = ''"
                ).fetchone()["cnt"]
            )
        return {
            "total_memories": int(total_row["cnt"]),
            "total_duration_sec": round(float(total_row["dur"]), 1),
            "by_scene": {row["scene"]: int(row["cnt"]) for row in scene_rows},
            "recent_dates": [
                {"date": row["recorded_date"], "count": int(row["cnt"])}
                for row in date_rows
            ],
            "open_commitments": open_commitments,
            "pending_summary_count": pending_summary_count,
        }

    def update_memory_analysis(
        self,
        memory_id: int,
        *,
        summary: str | None = None,
        scene: str | None = None,
    ) -> MemoryItem | None:
        """在不改动 transcript 的前提下原子更新摘要/场景（供 import-analysis 使用）."""
        updates: list[str] = []
        params: list[Any] = []
        if summary is not None:
            updates.append("summary = ?")
            params.append(summary.strip())
        if scene is not None:
            updates.append("scene = ?")
            params.append(scene.strip())
        if not updates:
            return self.get_memory(memory_id)
        params.append(memory_id)
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                f"UPDATE memories SET {', '.join(updates)} WHERE id = ?",
                params,
            )
            if cursor.rowcount == 0:
                return None
            row = conn.execute(
                "SELECT * FROM memories WHERE id = ?",
                (memory_id,),
            ).fetchone()
        return MemoryItem.from_row(row) if row is not None else None

    def apply_hotword_updates_batch(
        self,
        memory_updates: list[tuple[int, str, str, str]],
        commitment_updates: list[tuple[int, str]],
    ) -> None:
        """在单个 SQLite 事务中批量回刷记忆正文/摘要/口头标记与承诺内容（自动触发 FTS5 同步）."""
        now = time.time()
        with self._lock, self._connect() as conn:
            if memory_updates:
                conn.executemany(
                    """
                    UPDATE memories
                    SET summary = ?, transcript = ?, bookmarks_json = ?
                    WHERE id = ?
                    """,
                    [(s, t, b, mid) for mid, s, t, b in memory_updates],
                )
            if commitment_updates:
                conn.executemany(
                    """
                    UPDATE commitments
                    SET content = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    [(content, now, cid) for cid, content in commitment_updates],
                )
        if memory_updates and self._embedder is not None and self._embedder.enabled:
            for mid, _, _, _ in memory_updates:
                refreshed = self.get_memory(mid)
                if refreshed is None:
                    continue
                doc = self._build_embedding_text(
                    source_name=refreshed.source_name,
                    speakers=refreshed.speakers,
                    bookmarks=refreshed.bookmarks,
                    summary=refreshed.summary,
                    transcript=refreshed.transcript,
                )
                if doc:
                    try:
                        vec = self._embedder.embed(doc)
                        self.upsert_embedding(mid, vec, self._embedder.model_name)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("热词回刷后重建记忆 #%d 向量跳过：%s", mid, exc)

    def list_commitments_for_memory(self, memory_id: int) -> list[CommitmentItem]:
        """按 memory_id 精确查询该条记忆下的全部承诺（无全局条数上限）."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT c.*, m.recorded_date, m.source_name, m.private
                FROM commitments c
                LEFT JOIN memories m ON m.id = c.memory_id
                WHERE c.memory_id = ?
                ORDER BY c.id ASC
                """,
                (memory_id,),
            ).fetchall()
        return [CommitmentItem.from_row(r) for r in rows]

    def apply_episode_analysis_batch(
        self,
        operations: list[dict[str, Any]],
        *,
        commitments_mode: str = "replace_open",
    ) -> tuple[int, int, list[tuple[Path, str | None, dict[str, str]]]]:
        """在单个 SQLite 事务中原子执行多条 Episode 的分析回写（说话人重映射、摘要、场景、承诺）.

        返回 (commitments_written, commitments_dismissed, md_sync_tasks)。
        """
        now = time.time()
        commitments_written = 0
        commitments_dismissed = 0
        md_sync_tasks: list[tuple[Path, str | None, dict[str, str]]] = []

        with self._lock, self._connect() as conn:
            for op in operations:
                mem_id = int(op["memory_id"])
                row = conn.execute(
                    "SELECT * FROM memories WHERE id = ?", (mem_id,)
                ).fetchone()
                if row is None:
                    raise ValueError(f"找不到 memory_id={mem_id} 对应的语音记忆")
                item = MemoryItem.from_row(row)

                transcript = item.transcript
                bookmarks = list(item.bookmarks)
                speakers = list(item.speakers)
                summary = item.summary
                scene = item.scene
                changed_memory = False

                remap: dict[str, str] = op.get("speakers_remap") or {}
                for old_clean, new_clean in remap.items():
                    old_tag = f"[{old_clean}]"
                    new_tag = f"[{new_clean}]"
                    transcript = transcript.replace(old_tag, new_tag)
                    bookmarks = [bm.replace(old_tag, new_tag) for bm in bookmarks]
                    summary = summary.replace(old_tag, new_tag)
                    if old_clean.startswith(("UNKNOWN", "Speaker_", "Misc_")):
                        summary = summary.replace(old_clean, new_clean)
                    new_speakers: list[str] = []
                    seen_spk: set[str] = set()
                    replaced = False
                    for spk in speakers:
                        target = new_clean if spk == old_clean else spk
                        if spk == old_clean:
                            replaced = True
                        if target and target != "UNKNOWN" and target not in seen_spk:
                            seen_spk.add(target)
                            new_speakers.append(target)
                    if not replaced and new_clean not in seen_spk:
                        new_speakers.append(new_clean)
                    speakers = new_speakers
                    conn.execute(
                        "UPDATE commitments SET owner = ?, updated_at = ? WHERE memory_id = ? AND owner = ?",
                        (new_clean, now, mem_id, old_clean),
                    )
                    conn.execute(
                        "UPDATE commitments SET counterparty = ?, updated_at = ? WHERE memory_id = ? AND counterparty = ?",
                        (new_clean, now, mem_id, old_clean),
                    )
                    changed_memory = True

                eff_summary: str | None = op.get("effective_summary")
                if eff_summary is not None:
                    summary = eff_summary.strip()
                    changed_memory = True
                new_scene: str | None = op.get("scene")
                if new_scene is not None:
                    scene = new_scene.strip()
                    changed_memory = True

                if changed_memory:
                    conn.execute(
                        """
                        UPDATE memories
                        SET speakers_json = ?, bookmarks_json = ?, summary = ?, transcript = ?, scene = ?
                        WHERE id = ?
                        """,
                        (
                            json.dumps(speakers, ensure_ascii=False),
                            json.dumps(bookmarks, ensure_ascii=False),
                            summary,
                            transcript,
                            scene,
                            mem_id,
                        ),
                    )

                for cid in op.get("dismiss_commitment_ids") or []:
                    cur = conn.execute(
                        "UPDATE commitments SET status = 'dismissed', updated_at = ? WHERE id = ? AND memory_id = ?",
                        (now, int(cid), mem_id),
                    )
                    if cur.rowcount == 0:
                        raise ValueError(f"承诺 id={cid} 不属于 memory_id={mem_id}")
                    commitments_dismissed += 1

                drafts = op.get("commitments")
                if drafts is not None:
                    existing_rows = conn.execute(
                        "SELECT owner, content, status FROM commitments WHERE memory_id = ?",
                        (mem_id,),
                    ).fetchall()
                    if commitments_mode == "replace_open":
                        seen_keys = {
                            (r["owner"], r["content"])
                            for r in existing_rows
                            if r["status"] in {"done", "dismissed"}
                        }
                        conn.execute(
                            "DELETE FROM commitments WHERE memory_id = ? AND status = 'open'",
                            (mem_id,),
                        )
                    else:
                        seen_keys = {(r["owner"], r["content"]) for r in existing_rows}

                    for d in drafts:
                        owner = str(d.get("owner") or "我").strip() or "我"
                        content = str(d.get("content") or "").strip()
                        if not content or (owner, content) in seen_keys:
                            continue
                        seen_keys.add((owner, content))
                        conn.execute(
                            """
                            INSERT INTO commitments (
                                memory_id, owner, counterparty, content, due_hint, due_date, status, created_at, updated_at
                            )
                            VALUES (?, ?, ?, ?, ?, ?, 'open', ?, ?)
                            """,
                            (
                                mem_id,
                                owner,
                                str(d.get("counterparty") or "").strip(),
                                content,
                                str(d.get("due_hint") or "").strip(),
                                d.get("due_date"),
                                now,
                                now,
                            ),
                        )
                        commitments_written += 1

                if eff_summary is not None or remap:
                    md_sync_tasks.append((item.markdown_path, eff_summary, remap))

        return commitments_written, commitments_dismissed, md_sync_tasks

    # ---------- 口头承诺追踪（Commitments）与人物关系档案（People Graph） ----------

    def add_commitment(
        self,
        *,
        memory_id: int | None = None,
        owner: str = "我",
        counterparty: str = "",
        content: str,
        due_hint: str = "",
        due_date: str | None = None,
        status: str = "open",
        created_at: float | None = None,
        updated_at: float | None = None,
    ) -> int:
        """新增一条口头承诺/待办."""
        clean_content = content.strip()
        if not clean_content:
            raise ValueError("承诺内容不能为空")
        if status not in VALID_COMMITMENT_STATUSES:
            raise ValueError(f"非法承诺状态：{status!r}")
        now = time.time()
        ts_created = now if created_at is None else float(created_at)
        ts_updated = ts_created if updated_at is None else float(updated_at)
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO commitments (
                    memory_id, owner, counterparty, content, due_hint, due_date, status, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    memory_id,
                    owner.strip() or "我",
                    counterparty.strip(),
                    clean_content,
                    due_hint.strip(),
                    due_date,
                    status,
                    ts_created,
                    ts_updated,
                ),
            )
            last_id = cursor.lastrowid
            assert last_id is not None
            return int(last_id)

    def replace_commitments_for_memory(
        self,
        memory_id: int,
        drafts: list[dict[str, Any]],
    ) -> list[int]:
        """按 memory_id 幂等同步提取出的口头承诺，保留已人工完成/忽略的条目状态."""
        now = time.time()
        inserted_ids: list[int] = []
        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT id, owner, content, status FROM commitments WHERE memory_id = ?",
                (memory_id,),
            ).fetchall()
            preserved_keys = {
                (r["owner"], r["content"])
                for r in existing
                if r["status"] in {"done", "dismissed"}
            }
            conn.execute(
                "DELETE FROM commitments WHERE memory_id = ? AND status = 'open'",
                (memory_id,),
            )
            seen_keys = set(preserved_keys)
            for item in drafts:
                content = str(item.get("content", "")).strip()
                if not content:
                    continue
                owner = str(item.get("owner") or "我").strip() or "我"
                key = (owner, content)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                cursor = conn.execute(
                    """
                    INSERT INTO commitments (
                        memory_id, owner, counterparty, content, due_hint, due_date, status, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, 'open', ?, ?)
                    """,
                    (
                        memory_id,
                        owner,
                        str(item.get("counterparty") or "").strip(),
                        content,
                        str(item.get("due_hint") or "").strip(),
                        item.get("due_date"),
                        now,
                        now,
                    ),
                )
                last_id = cursor.lastrowid
                if last_id is not None:
                    inserted_ids.append(int(last_id))
        return inserted_ids

    def save_utterance_voiceprints(
        self,
        memory_id: int,
        items: list[tuple[int, float, float, bytes]],
    ) -> None:
        """缓存每句话的 (line_index, start_sec, end_sec, float32_embedding_bytes)，供秒级声纹重标注."""
        with self._lock, self._connect() as conn:
            conn.execute(
                "DELETE FROM utterance_voiceprints WHERE memory_id = ?",
                (memory_id,),
            )
            if items:
                conn.executemany(
                    """
                    INSERT INTO utterance_voiceprints (memory_id, line_index, start_sec, end_sec, embedding)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    [(memory_id, idx, s, e, blob) for idx, s, e, blob in items],
                )

    def get_utterance_voiceprints(
        self,
        memory_id: int,
    ) -> list[tuple[int, float, float, bytes]]:
        """读取已缓存的逐句声纹向量."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT line_index, start_sec, end_sec, embedding
                FROM utterance_voiceprints
                WHERE memory_id = ?
                ORDER BY line_index ASC
                """,
                (memory_id,),
            ).fetchall()
            return [
                (int(r["line_index"]), float(r["start_sec"]), float(r["end_sec"]), bytes(r["embedding"]))
                for r in rows
            ]

    def list_recent_utterance_voiceprints(
        self,
        *,
        days: int = 14,
        limit: int = 1500,
    ) -> list[dict[str, Any]]:
        """按时间倒序读取最近 N 天缓存的逐句 192 维声纹记录（供未知声纹聚类发现）."""
        from datetime import date as _date
        from datetime import timedelta as _timedelta

        params: list[Any] = []
        where = ""
        if days > 0:
            cutoff = (_date.today() - _timedelta(days=days)).isoformat()
            where = "WHERE m.recorded_date >= ?"
            params.append(cutoff)
        params.append(max(1, min(5000, int(limit))))
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT
                    u.id AS sample_id,
                    u.memory_id,
                    u.line_index,
                    u.start_sec,
                    u.end_sec,
                    u.embedding,
                    m.recorded_date,
                    m.source_name,
                    m.transcript
                FROM utterance_voiceprints u
                JOIN memories m ON m.id = u.memory_id
                {where}
                ORDER BY m.created_at DESC, u.line_index ASC
                LIMIT ?
                """,
                params,
            ).fetchall()
        return [
            {
                "sample_id": int(r["sample_id"]),
                "memory_id": int(r["memory_id"]),
                "line_index": int(r["line_index"]),
                "start_sec": float(r["start_sec"]),
                "end_sec": float(r["end_sec"]),
                "embedding": bytes(r["embedding"]),
                "recorded_date": str(r["recorded_date"]),
                "source_name": str(r["source_name"]),
                "transcript": str(r["transcript"] or ""),
            }
            for r in rows
        ]

    def get_utterance_voiceprints_by_ids(
        self,
        sample_ids: list[int],
    ) -> list[dict[str, Any]]:
        """按 sample_id 列表批量读取缓存的 192 维声纹向量."""
        clean_ids = sorted({int(x) for x in sample_ids})
        if not clean_ids:
            return []
        placeholders = ",".join("?" for _ in clean_ids)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT id AS sample_id, memory_id, line_index, start_sec, end_sec, embedding
                FROM utterance_voiceprints
                WHERE id IN ({placeholders})
                """,
                clean_ids,
            ).fetchall()
        return [
            {
                "sample_id": int(r["sample_id"]),
                "memory_id": int(r["memory_id"]),
                "line_index": int(r["line_index"]),
                "start_sec": float(r["start_sec"]),
                "end_sec": float(r["end_sec"]),
                "embedding": bytes(r["embedding"]),
            }
            for r in rows
        ]

    def list_commitments(
        self,
        *,
        status: str | None = "open",
        person: str | None = None,
        exclude_private: bool = False,
        limit: int = 50,
    ) -> list[CommitmentItem]:
        """查询口头承诺列表（支持按状态、相关人及隐私过滤）."""
        clauses: list[str] = []
        params: list[Any] = []
        if status and status != "all":
            if status not in VALID_COMMITMENT_STATUSES:
                raise ValueError(f"非法承诺状态：{status!r}")
            clauses.append("c.status = ?")
            params.append(status)
        if exclude_private:
            clauses.append("COALESCE(m.private, 0) = 0")
        if person and person.strip():
            pat = f"%{person.strip()}%"
            clauses.append(
                "(c.owner LIKE ? OR c.counterparty LIKE ? OR COALESCE(m.speakers_json, '') LIKE ?)"
            )
            params.extend([pat, pat, pat])
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = (
            "SELECT c.*, m.recorded_date, m.source_name "
            "FROM commitments c "
            "LEFT JOIN memories m ON c.memory_id = m.id "
            f"{where} "
            "ORDER BY CASE c.status WHEN 'open' THEN 0 WHEN 'done' THEN 1 ELSE 2 END, "
            "c.created_at DESC LIMIT ?"
        )
        with self._lock, self._connect() as conn:
            rows = conn.execute(sql, [*params, limit]).fetchall()
        return [CommitmentItem.from_row(r) for r in rows]

    def update_commitment_status(self, commitment_id: int, status: str) -> CommitmentItem | None:
        """更新口头承诺状态（open / done / dismissed）."""
        if status not in VALID_COMMITMENT_STATUSES:
            raise ValueError(f"非法承诺状态：{status!r}，允许：{sorted(VALID_COMMITMENT_STATUSES)}")
        now = time.time()
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                "UPDATE commitments SET status = ?, updated_at = ? WHERE id = ?",
                (status, now, commitment_id),
            )
            if cursor.rowcount == 0:
                return None
            row = conn.execute(
                "SELECT c.*, m.recorded_date, m.source_name "
                "FROM commitments c LEFT JOIN memories m ON c.memory_id = m.id "
                "WHERE c.id = ?",
                (commitment_id,),
            ).fetchone()
            return CommitmentItem.from_row(row) if row else None

    def get_person_profile(self, name: str, *, limit: int = 20) -> dict[str, Any]:
        """聚合某个联系人/说话人的互动档案、相关记忆与未闭环承诺."""
        target = name.strip()
        if not target:
            raise ValueError("人物姓名不能为空")
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM memories WHERE speakers_json LIKE ? ORDER BY created_at DESC",
                (f"%{target}%",),
            ).fetchall()
        all_items = [MemoryItem.from_row(r) for r in rows]
        matched = [it for it in all_items if target in it.speakers]
        if not matched:
            matched = all_items

        scene_counts: dict[str, int] = {}
        total_dur = 0.0
        for item in matched:
            scene_counts[item.scene] = scene_counts.get(item.scene, 0) + 1
            total_dur += item.duration_sec

        dates = sorted(it.recorded_date for it in matched)
        open_commitments = self.list_commitments(status="open", person=target, limit=30)
        return {
            "name": target,
            "interaction_count": len(matched),
            "total_duration_sec": round(total_dur, 1),
            "first_seen": dates[0] if dates else None,
            "last_seen": dates[-1] if dates else None,
            "top_scenes": scene_counts,
            "open_commitments": [c.to_dict() for c in open_commitments],
            "recent_memories": [it.to_dict(include_transcript=False) for it in matched[:limit]],
        }

    def list_people(self, *, limit: int = 30) -> list[dict[str, Any]]:
        """列出常遇人物及互动次数、未完成承诺数."""
        with self._lock, self._connect() as conn:
            mem_rows = conn.execute(
                "SELECT recorded_date, duration_sec, speakers_json FROM memories"
            ).fetchall()
            comm_rows = conn.execute(
                "SELECT owner, counterparty FROM commitments WHERE status = 'open'"
            ).fetchall()

        agg: dict[str, dict[str, Any]] = {}
        for row in mem_rows:
            try:
                speakers = json.loads(row["speakers_json"] or "[]")
            except ValueError:
                continue
            d = str(row["recorded_date"])
            dur = float(row["duration_sec"] or 0.0)
            for raw in speakers:
                name = str(raw).strip()
                if not name or name == "UNKNOWN":
                    continue
                entry = agg.setdefault(
                    name,
                    {
                        "name": name,
                        "is_owner": name in {"我", "我本人"},
                        "interaction_count": 0,
                        "total_duration_sec": 0.0,
                        "last_seen": d,
                        "open_commitments": 0,
                    },
                )
                entry["interaction_count"] += 1
                entry["total_duration_sec"] = round(entry["total_duration_sec"] + dur, 1)
                if d > entry["last_seen"]:
                    entry["last_seen"] = d

        for crow in comm_rows:
            for person_col in (crow["owner"], crow["counterparty"]):
                p = str(person_col or "").strip()
                if p and p in agg:
                    agg[p]["open_commitments"] += 1

        people = sorted(
            agg.values(),
            key=lambda x: (x["is_owner"], -x["interaction_count"], x["name"]),
        )
        return people[:limit]


def open_memory_store(config: Config) -> MemoryStore:
    """按配置打开 MemoryStore，若启用了 EMBEDDING_PROVIDER 则自动挂载语义向量编码器."""
    embedder: LocalEmbedder | None = None
    if config.embedding.provider != "none":
        embedder = LocalEmbedder(
            EmbeddingConfig(
                provider=config.embedding.provider,
                model=config.embedding.model,
                ollama_base_url=config.llm.ollama_base_url,
                openai_base_url=config.llm.cloud_base_url,
                openai_api_key=config.llm.cloud_api_key,
                min_score=config.embedding.min_score,
            )
        )
    return MemoryStore(
        config.paths.memory_db,
        embedder=embedder,
        min_semantic_score=config.embedding.min_score,
    )


# ---------- 每日语音日记生成 ----------


def _format_duration_human(seconds: float) -> str:
    total = int(round(max(0.0, seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours} 小时 {minutes} 分"
    if minutes > 0:
        return f"{minutes} 分 {secs} 秒"
    return f"{secs} 秒"


def _build_offline_daily_body(items: list[MemoryItem]) -> str:
    """无 LLM 时的离线每日语音日记正文（时间线 + 口头标记 + 场景汇总）."""
    lines: list[str] = []

    all_bookmarks = [bm for item in items for bm in item.bookmarks]
    if all_bookmarks:
        lines.append("## 今日口头标记（Voice Bookmarks）")
        lines.append("")
        for bm in all_bookmarks:
            lines.append(f"- {bm}")
        lines.append("")

    lines.append("## 今日语音时间线")
    lines.append("")
    for item in items:
        t_str = datetime.fromtimestamp(item.created_at).strftime("%H:%M")
        scene_label = SCENE_LABELS_ZH.get(SceneType(item.scene), item.scene)
        spk = "、".join(item.speakers) if item.speakers else "未标注说话人"
        lines.append(
            f"### {t_str} · [{scene_label}] {item.source_name}（{_format_duration_human(item.duration_sec)}，{spk}）"
        )
        lines.append("")
        if item.summary.strip():
            lines.append(item.summary.strip())
        elif item.transcript.strip():
            lines.append("```text")
            lines.append(item.transcript.strip())
            lines.append("```")
        lines.append("")

    return "\n".join(lines).strip()


def generate_daily_journal(
    date_str: str,
    *,
    memory_store: MemoryStore,
    config: Config,
    use_llm: bool = True,
) -> Path:
    """汇总某一天全部语音片段，写入 data/vault/daily/YYYY-MM-DD.md."""
    items = memory_store.list_by_date(date_str)
    if not items:
        raise ValueError(f"{date_str} 没有任何已入库的语音记忆")

    total_duration = sum(item.duration_sec for item in items)
    any_private = any(item.private for item in items)
    scene_counts: dict[str, int] = {}
    for item in items:
        scene_counts[item.scene] = scene_counts.get(item.scene, 0) + 1

    provider_used = "none"
    model_used = "none"

    if use_llm:
        # 只要当天有任意私密片段，或配置为 local，就强制走本地 Ollama
        provider = "local" if (any_private or config.llm.provider == "local") else "cloud"
        model = (
            config.llm.ollama_model if provider == "local" else config.llm.cloud_model
        )
        client = _make_client(config.llm, provider)

        material_parts: list[str] = []
        for idx, item in enumerate(items, start=1):
            t_str = datetime.fromtimestamp(item.created_at).strftime("%H:%M")
            scene_label = SCENE_LABELS_ZH.get(SceneType(item.scene), item.scene)
            body = item.summary.strip() or item.transcript.strip()
            material_parts.append(
                f"### 片段 {idx}（{t_str} | {scene_label} | {item.source_name}）\n{body}"
            )
        user_prompt = (
            f"日期：{date_str}，共 {len(items)} 段语音，"
            f"总时长 {_format_duration_human(total_duration)}。\n\n"
            + "\n\n".join(material_parts)
        )
        try:
            diary_body = _chat(client, model, _DAILY_DIARY_PROMPT, user_prompt, temperature=0.4)
            model_used = model
        except SummarizeError as primary_exc:
            if provider != "cloud":
                raise
            fb = _make_cloud_fallback_client(config.llm)
            if fb is None:
                raise
            fb_client, fb_model = fb
            logger.warning(
                "每日日记主模型 %s 请求失败（%s），自动切换兜底模型 %s",
                model,
                primary_exc,
                fb_model,
            )
            diary_body = _chat(fb_client, fb_model, _DAILY_DIARY_PROMPT, user_prompt, temperature=0.4)
            model_used = fb_model
        provider_used = provider
    else:
        diary_body = _build_offline_daily_body(items)

    # 底部附上当天所有原始 Episode 链接，便于在 Obsidian 跳转溯源
    episode_links = ["", "---", "", "## 当日语音片段索引", ""]
    for item in items:
        t_str = datetime.fromtimestamp(item.created_at).strftime("%H:%M")
        scene_label = SCENE_LABELS_ZH.get(SceneType(item.scene), item.scene)
        rel_name = item.markdown_path.stem
        episode_links.append(
            f"- {t_str} `[{scene_label}]` [[{rel_name}]]（{_format_duration_human(item.duration_sec)}）"
        )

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
            f"provider: {provider_used}",
            f"model: {model_used}",
            f"private: {'true' if any_private else 'false'}",
            "tags:",
            "  - audio-brain",
            "  - daily-journal",
            f"  - {date_str}",
            "---",
        ]
    )

    content = "\n".join(
        [
            frontmatter,
            "",
            f"# {date_str} 语音日记",
            "",
            f"> 共记录 {len(items)} 段语音（总时长 {_format_duration_human(total_duration)}）｜{scene_summary}",
            "",
            diary_body,
            *episode_links,
            "",
        ]
    )

    daily_dir = config.paths.vault / "daily"
    daily_dir.mkdir(parents=True, exist_ok=True)
    out_path = daily_dir / f"{date_str}.md"
    out_path.write_text(content, encoding="utf-8")
    logger.info("已生成每日语音日记：%s", out_path)
    return out_path
