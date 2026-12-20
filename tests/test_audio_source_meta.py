"""M6 统一 AudioSource 契约、多源时间轴元数据与旧库迁移测试."""

from __future__ import annotations

import sqlite3
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from core.asr_diarize import DiarizeResult, Utterance
from core.audio_source import (
    FRAME_SAMPLES,
    SAMPLE_RATE,
    AudioFrame,
    AudioSource,
    SourceKind,
    SourceMeta,
    infer_source_meta,
    read_source_meta,
    write_source_meta,
)
from core.memory import MemoryStore
from core.pipeline import process_audio_file
from core.preprocessor import PreprocessResult
from core.settings import load_config


def test_legacy_memory_db_migrates_source_columns(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_memory.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            recorded_date TEXT NOT NULL,
            created_at REAL NOT NULL,
            source_name TEXT NOT NULL,
            scene TEXT NOT NULL,
            duration_sec REAL NOT NULL DEFAULT 0.0,
            speakers_json TEXT NOT NULL DEFAULT '[]',
            bookmarks_json TEXT NOT NULL DEFAULT '[]',
            summary TEXT NOT NULL DEFAULT '',
            transcript TEXT NOT NULL DEFAULT '',
            markdown_path TEXT NOT NULL UNIQUE,
            private INTEGER NOT NULL DEFAULT 0
        );
        INSERT INTO memories (recorded_date, created_at, source_name, scene, markdown_path)
        VALUES ('2026-12-01', 1796100000.0, 'old.wav', 'monologue', 'old.md');
        """
    )
    conn.commit()
    conn.close()

    store = MemoryStore(db_path)
    items = store.list_by_date("2026-12-01")
    assert len(items) == 1
    assert items[0].source_kind == SourceKind.FILE_IMPORT.value


def test_source_meta_sidecar_and_chronological_timeline(tmp_path: Path) -> None:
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
    cfg = replace(cfg, paths=paths)
    store = MemoryStore(paths.memory_db)

    # 模拟同一天（2026-12-16）不同设备录制的音频：先 14:00 入库，后 09:00 补传
    f_afternoon = paths.inbox / "PC_MIC_20261216_140000.wav"
    f_afternoon.write_bytes(b"RIFF")
    write_source_meta(
        f_afternoon,
        SourceMeta(
            source_id="pc_mic",
            source_kind=SourceKind.PC_MIC.value,
            device_name="USB Mic",
            recorded_at=datetime(2026, 12, 16, 14, 0, 0).timestamp(),  # 晚于同日当地 09:00
        ),
    )

    f_morning = paths.inbox / "TX02_MIC001_20261216_090000_orig.wav"
    f_morning.write_bytes(b"RIFF")
    inferred = infer_source_meta(f_morning)
    assert inferred.source_kind == SourceKind.DJI_USB.value
    assert inferred.recorded_at is not None

    def fake_prep(src: Path, **_kw):
        wav = tmp_path / f"{src.stem}.asr.wav"
        wav.write_bytes(b"WAV")
        return PreprocessResult(asr_wav=wav, archive_file=tmp_path / f"{src.stem}.opus", duration_sec=20.0)

    def fake_diarize(*_a, **_kw):
        return DiarizeResult(
            utterances=[Utterance(0.0, 2.0, "测试多源时间线。", "我", 0.9)],
            duration_sec=20.0,
            voiceprint_enabled=True,
        )

    process_audio_file(
        f_afternoon, config=cfg, memory_store=store, skip_summary=True, preprocess_fn=fake_prep, diarize_fn=fake_diarize
    )
    process_audio_file(
        f_morning, config=cfg, memory_store=store, skip_summary=True, preprocess_fn=fake_prep, diarize_fn=fake_diarize
    )

    day_items = store.list_by_date("2026-12-16")
    assert len(day_items) == 2
    assert day_items[0].source_kind == SourceKind.DJI_USB.value
    assert day_items[1].source_kind == SourceKind.PC_MIC.value
    assert day_items[0].created_at < day_items[1].created_at


def test_audio_source_protocol_conformance() -> None:
    import numpy as np

    class _DummySource:
        source_id = "dummy"
        source_kind = SourceKind.PC_MIC.value
        display_name = "Dummy Mic"

        def events(self):
            yield AudioFrame(samples=np.zeros(FRAME_SAMPLES, dtype=np.int16))

    src = _DummySource()
    assert isinstance(src, AudioSource)
    assert SAMPLE_RATE == 16_000
    assert FRAME_SAMPLES == 480
    assert read_source_meta(Path("MEETING_20261216_100000.wav")).source_kind == SourceKind.PC_MEETING.value
