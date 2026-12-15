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
import sqlite3
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Iterator

import numpy as np

from core.embeddings import EmbeddingConfig, LocalEmbedder, blob_to_vector, vector_to_blob
from core.scenes import SCENE_LABELS_ZH, SceneType
from core.settings import Config
from core.summarizer import _chat, _make_client

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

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
    private        INTEGER NOT NULL DEFAULT 0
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

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "MemoryItem":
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
        )

    def to_dict(self, *, include_transcript: bool = False) -> dict[str, Any]:
        """转为 JSON 友好字典（供 MCP / CLI 输出）."""
        data: dict[str, Any] = {
            "id": self.id,
            "date": self.recorded_date,
            "time": datetime.fromtimestamp(self.created_at).strftime("%H:%M:%S"),
            "source_name": self.source_name,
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
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self._db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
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
    ) -> int:
        """写入或更新一条语音记忆（按 markdown_path 幂等）."""
        ts = time.time() if created_at is None else created_at
        spk_json = json.dumps(list(speakers), ensure_ascii=False)
        bm_json = json.dumps(list(bookmarks), ensure_ascii=False)
        md_str = str(markdown_path)

        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO memories (
                    recorded_date, created_at, source_name, scene, duration_sec,
                    speakers_json, bookmarks_json, summary, transcript, markdown_path, private
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(markdown_path) DO UPDATE SET
                    recorded_date = excluded.recorded_date,
                    scene = excluded.scene,
                    duration_sec = excluded.duration_sec,
                    speakers_json = excluded.speakers_json,
                    bookmarks_json = excluded.bookmarks_json,
                    summary = excluded.summary,
                    transcript = excluded.transcript,
                    private = excluded.private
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

    def _search_keyword(
        self,
        clean_q: str,
        *,
        scene: str | None = None,
        date: str | None = None,
        speaker: str | None = None,
        limit: int = 10,
    ) -> list[MemoryItem]:
        """纯关键词检索（FTS5 trigram + 1-2 字中文 LIKE 兜底）."""
        filters: list[str] = []
        params: list[Any] = []
        if scene:
            filters.append("m.scene = ?")
            params.append(scene)
        if date:
            filters.append("m.recorded_date = ?")
            params.append(date)
        if speaker:
            filters.append("m.speakers_json LIKE ?")
            params.append(f"%{speaker}%")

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
        speaker: str | None = None,
        limit: int = 10,
        min_score: float | None = None,
    ) -> list[tuple[MemoryItem, float]]:
        """纯语义向量检索（余弦相似度，单文件 SQLite + NumPy 矩阵点积）."""
        active = embedder or self._embedder
        if active is None or not active.enabled or not query.strip():
            return []

        q_vec = active.embed(query.strip())
        threshold = self._min_semantic_score if min_score is None else min_score

        clauses: list[str] = ["e.dim = ?"]
        params: list[Any] = [int(q_vec.size)]
        if scene:
            clauses.append("m.scene = ?")
            params.append(scene)
        if date:
            clauses.append("m.recorded_date = ?")
            params.append(date)
        if speaker:
            clauses.append("m.speakers_json LIKE ?")
            params.append(f"%{speaker}%")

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

    def search(
        self,
        query: str,
        *,
        scene: str | None = None,
        date: str | None = None,
        speaker: str | None = None,
        limit: int = 10,
    ) -> list[MemoryItem]:
        """混合检索（FTS5 关键词 + 本地语义向量 RRF 融合；未启用向量时无缝回退 FTS5）."""
        clean_q = query.strip()
        if not clean_q:
            return self.list_recent(limit=limit, scene=scene, date=date, speaker=speaker)

        kw_items = self._search_keyword(
            clean_q, scene=scene, date=date, speaker=speaker, limit=limit * 2
        )
        if self._embedder is None or not self._embedder.enabled:
            return kw_items[:limit]

        try:
            sem_hits = self.search_semantic(
                clean_q,
                embedder=self._embedder,
                scene=scene,
                date=date,
                speaker=speaker,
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
        speaker: str | None = None,
    ) -> list[MemoryItem]:
        """列出最近的记忆片段."""
        clauses: list[str] = []
        params: list[Any] = []
        if scene:
            clauses.append("scene = ?")
            params.append(scene)
        if date:
            clauses.append("recorded_date = ?")
            params.append(date)
        if speaker:
            clauses.append("speakers_json LIKE ?")
            params.append(f"%{speaker}%")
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
        return {
            "total_memories": int(total_row["cnt"]),
            "total_duration_sec": round(float(total_row["dur"]), 1),
            "by_scene": {row["scene"]: int(row["cnt"]) for row in scene_rows},
            "recent_dates": [
                {"date": row["recorded_date"], "count": int(row["cnt"])}
                for row in date_rows
            ],
        }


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
        diary_body = _chat(client, model, _DAILY_DIARY_PROMPT, user_prompt, temperature=0.4)
        provider_used = provider
        model_used = model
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
