"""增量声纹重标注：优先复用缓存的 192 维 CAM++ 向量（毫秒级），无缓存时仅重跑声纹比对并写入缓存."""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from core.asr_diarize import (
    SpeakerLabel,
    extract_embedding,
    load_effective_ignored_speakers,
    load_voiceprint_gallery,
    match_speaker,
    normalize_embedding,
)
from core.memory import MemoryStore
from core.model_manager import ModelManager
from core.settings import Config

logger = logging.getLogger(__name__)

_LINE_RE = re.compile(r"^\[(\d+):(\d+)\]\s+\[([^\]]+)\]\s*(.*)$")


@dataclass(frozen=True, slots=True)
class RelabelItemResult:
    memory_id: int
    source_name: str
    used_cache: bool
    speaker_counts: dict[str, int]


def _decode_audio_16k_mono(audio_path: Path) -> np.ndarray:
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(audio_path),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "f32le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    return np.frombuffer(proc.stdout, dtype=np.float32)


def _find_audio_file(source_name: str, inbox_dir: Path, archive_dir: Path) -> Path | None:
    wav_path = inbox_dir / source_name
    if wav_path.is_file():
        return wav_path
    stem = Path(source_name).stem
    for ext in (".opus", ".flac", ".wav", ".m4a"):
        cand = archive_dir / f"{stem}{ext}"
        if cand.is_file():
            return cand
    return None


def relabel_memories(
    config: Config,
    mem_store: MemoryStore,
    *,
    date_str: str | None = None,
    all_dates: bool = False,
) -> list[RelabelItemResult]:
    """按当前声纹库重标历史记忆（优先走缓存向量，无缓存时按音轨补算并缓存）."""
    gallery = load_voiceprint_gallery(config.asr.voiceprint_path)
    if not gallery:
        raise RuntimeError("声纹库为空，请先使用 register-voice 注册声纹。")
    ignored_speakers = load_effective_ignored_speakers(config.asr)

    db_path = config.paths.memory_db
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        if all_dates:
            rows = conn.execute(
                "SELECT id, source_name, transcript, bookmarks_json, markdown_path FROM memories ORDER BY created_at ASC"
            ).fetchall()
        else:
            target = date_str or ""
            rows = conn.execute(
                "SELECT id, source_name, transcript, bookmarks_json, markdown_path FROM memories WHERE recorded_date = ? ORDER BY created_at ASC",
                (target,),
            ).fetchall()
    finally:
        conn.close()

    manager: ModelManager | None = None
    results: list[RelabelItemResult] = []
    sr = 16000

    try:
            for row in rows:
                mem_id = int(row["id"])
                source_name = str(row["source_name"])
                old_transcript = str(row["transcript"] or "")
                if not old_transcript.strip():
                    continue

                lines = old_transcript.splitlines()
                cached = mem_store.get_utterance_voiceprints(mem_id)
                cached_by_idx = {idx: np.frombuffer(blob, dtype=np.float32) for idx, _, _, blob in cached}
                cached_by_sec = [
                    (start_s, np.frombuffer(blob, dtype=np.float32))
                    for _, start_s, _, blob in cached
                ]

                parsed: list[tuple[int, float | None, str, str]] = []
                for idx, line in enumerate(lines):
                    m = _LINE_RE.match(line.strip())
                    if m:
                        mm, ss, old_spk, text = int(m.group(1)), int(m.group(2)), m.group(3), m.group(4)
                        parsed.append((idx, mm * 60.0 + ss, old_spk, text))
                    else:
                        parsed.append((idx, None, "", line))

                speaker_lines = [p for p in parsed if p[1] is not None]
                use_cache = bool(cached_by_idx) and len(cached_by_idx) >= max(1, len(speaker_lines) // 2)

                audio: np.ndarray | None = None
                duration_sec = 0.0
                new_cache_items: list[tuple[int, float, float, bytes]] = []

                if not use_cache:
                    audio_path = _find_audio_file(source_name, config.paths.inbox, config.paths.archive)
                    if audio_path is None:
                        logger.warning("跳过 id=%d（找不到音频且无向量缓存）：%s", mem_id, source_name)
                        continue
                    audio = _decode_audio_16k_mono(audio_path)
                    duration_sec = audio.size / sr
                    if manager is None:
                        manager = ModelManager(config.asr)

                new_lines: list[str] = []
                speaker_counts: dict[str, int] = {}
                found_speakers: set[str] = set()

                for i, (idx, t_sec, old_spk, text) in enumerate(parsed):
                    if t_sec is None:
                        new_lines.append(text)
                        continue

                    new_spk = "我" if old_spk == "我本人" else old_spk
                    emb: np.ndarray | None = None

                    if use_cache:
                        raw_emb = cached_by_idx.get(idx)
                        if raw_emb is None and cached_by_sec:
                            # 兜底：若人工编辑过空行导致 line_index 漂移，按起始时间戳 ±1.0s 对齐
                            nearest = min(cached_by_sec, key=lambda pair: abs(pair[0] - t_sec))
                            if abs(nearest[0] - t_sec) <= 1.0:
                                raw_emb = nearest[1]
                        if raw_emb is not None and raw_emb.size > 0:
                            emb = normalize_embedding(raw_emb)
                    elif audio is not None and manager is not None:
                        next_t: float = duration_sec
                        for j in range(i + 1, len(parsed)):
                            cand_t = parsed[j][1]
                            if cand_t is not None:
                                next_t = float(cand_t)
                                break
                        seg_start = max(0.0, t_sec)
                        seg_end = min(duration_sec, max(seg_start + 1.5, min(next_t, seg_start + 8.0)))
                        chunk = audio[int(seg_start * sr) : int(seg_end * sr)]
                        if chunk.size >= int(0.8 * sr):
                            emb = extract_embedding(chunk, manager=manager)
                            if emb is not None:
                                new_cache_items.append(
                                    (idx, seg_start, seg_end, np.asarray(emb, dtype=np.float32).tobytes())
                                )

                    if emb is not None:
                        label, _ = match_speaker(
                            emb,
                            gallery,
                            threshold=config.asr.voiceprint_threshold,
                            unknown_floor=config.asr.voiceprint_unknown_floor,
                        )
                        new_spk = label.value if isinstance(label, SpeakerLabel) else str(label)

                    speaker_counts[new_spk] = speaker_counts.get(new_spk, 0) + 1
                    if (
                        new_spk not in (SpeakerLabel.UNKNOWN.value, SpeakerLabel.OTHER.value)
                        and new_spk not in ignored_speakers
                    ):
                        found_speakers.add(new_spk)

                    mm = int(t_sec // 60)
                    ss = int(t_sec % 60)
                    new_lines.append(f"[{mm:02d}:{ss:02d}] [{new_spk}] {text}")

                if new_cache_items:
                    mem_store.save_utterance_voiceprints(mem_id, new_cache_items)

                new_transcript = "\n".join(new_lines)
                old_bookmarks = json.loads(row["bookmarks_json"] or "[]")
                new_bookmarks: list[str] = []
                for bm in old_bookmarks:
                    m = _LINE_RE.match(bm.strip())
                    if m:
                        mm, ss = int(m.group(1)), int(m.group(2))
                        prefix = f"[{mm:02d}:{ss:02d}] "
                        matched = next((nl for nl in new_lines if nl.startswith(prefix)), bm)
                        new_bookmarks.append(matched)
                    else:
                        new_bookmarks.append(bm)

                uconn = sqlite3.connect(str(db_path))
                try:
                    uconn.execute(
                        "UPDATE memories SET transcript = ?, speakers_json = ?, bookmarks_json = ? WHERE id = ?",
                        (
                            new_transcript,
                            json.dumps(sorted(found_speakers), ensure_ascii=False),
                            json.dumps(new_bookmarks, ensure_ascii=False),
                            mem_id,
                        ),
                    )
                    uconn.commit()
                finally:
                    uconn.close()

                md_path = Path(str(row["markdown_path"]))
                if md_path.is_file():
                    md_text = md_path.read_text(encoding="utf-8")
                    if old_transcript in md_text:
                        md_path.write_text(md_text.replace(old_transcript, new_transcript, 1), encoding="utf-8")

                results.append(
                    RelabelItemResult(
                        memory_id=mem_id,
                        source_name=source_name,
                        used_cache=use_cache,
                        speaker_counts=speaker_counts,
                    )
                )
    finally:
        if manager is not None:
            manager.unload()
    return results
