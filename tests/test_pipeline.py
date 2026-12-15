"""端到端流水线与 Worker 状态机闭环测试."""

from __future__ import annotations

from pathlib import Path

from core.asr_diarize import DiarizeResult, SpeakerLabel, Utterance
from core.pipeline import AudioWorker, process_audio_file
from core.preprocessor import PreprocessResult
from core.settings import (
    AsrConfig,
    AudioConfig,
    Config,
    LlmConfig,
    NotifyConfig,
    PathsConfig,
    StorageConfig,
    UsbConfig,
    VadConfig,
)
from core.state import TaskState, TaskStore
from core.summarizer import SummaryResult


def _make_config(tmp_path: Path) -> Config:
    paths = PathsConfig(
        inbox=tmp_path / "inbox",
        archive=tmp_path / "archive",
        vault=tmp_path / "vault",
        db=tmp_path / "tasks.db",
        models=tmp_path / "models",
    )
    paths.ensure_dirs()
    return Config(
        paths=paths,
        storage=StorageConfig(hot_retention_days=30, archive_format="opus", opus_bitrate=32),
        audio=AudioConfig(highpass_hz=85, loudness_mode="loudnorm", loudness_target_lufs=-16.0),
        vad=VadConfig(
            threshold=0.5,
            min_silence_sec=0.5,
            min_speech_sec=0.25,
            padding_ms=250,
            max_chunk_sec=30,
        ),
        asr=AsrConfig(
            device="cpu",
            asr_model="FunAudioLLM/SenseVoiceSmall",
            asr_use_vad=False,
            voiceprint_path=paths.models / "owner.npy",
            voiceprint_threshold=0.72,
            voiceprint_unknown_floor=0.55,
            model_idle_unload_sec=300,
        ),
        llm=LlmConfig(
            provider="cloud",
            cloud_base_url="https://api.example.com/v1",
            cloud_api_key="sk-test",
            cloud_model="deepseek-chat",
            ollama_base_url="http://127.0.0.1:11434",
            ollama_model="qwen2.5:7b",
            private_keywords=["私密"],
            map_chunk_chars=8000,
        ),
        notify=NotifyConfig(
            channel="none",
            feishu_webhook="",
            bark_url="",
            telegram_bot_token="",
            telegram_chat_id="",
        ),
        usb=UsbConfig(volume_labels=["DJI"], poll_interval_sec=3, notify_on_complete=True),
        daily_summary_time="22:30",
        encrypt_sensitive=False,
        trace_audio_source=True,
    )


def test_process_audio_file_full_and_cleans_temp_wav(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    src = cfg.paths.inbox / "meeting.wav"
    src.write_bytes(b"fake-audio")

    temp_wav = cfg.paths.inbox / "meeting.asr.wav"
    archive = cfg.paths.archive / "meeting.opus"

    def fake_preprocess(source: Path, **_kwargs) -> PreprocessResult:
        temp_wav.write_bytes(b"wav")
        archive.write_bytes(b"opus")
        return PreprocessResult(asr_wav=temp_wav, archive_file=archive, duration_sec=45.0)

    def fake_diarize(_wav: Path, **_kwargs) -> DiarizeResult:
        return DiarizeResult(
            utterances=[
                Utterance(0.0, 5.0, "决定下周上线。", SpeakerLabel.OWNER, 0.88),
            ],
            duration_sec=45.0,
            voiceprint_enabled=True,
        )

    def fake_summarize(_transcript: str, **_kwargs) -> SummaryResult:
        return SummaryResult(
            markdown="## 核心共识\n- 下周上线",
            provider="cloud",
            model="deepseek-chat",
            private_triggered=False,
        )

    result = process_audio_file(
        src,
        config=cfg,
        preprocess_fn=fake_preprocess,
        diarize_fn=fake_diarize,
        summarize_fn=fake_summarize,
    )
    assert result.summary_path.is_file()
    assert result.summary_skipped is False
    assert not temp_wav.exists()  # 中间 ASR WAV 已被自动清理
    text = result.summary_path.read_text(encoding="utf-8")
    assert "## 核心共识" in text
    assert "[00:00] [我] 决定下周上线。" in text


def test_process_audio_file_skip_summary(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    src = cfg.paths.inbox / "memo.wav"
    src.write_bytes(b"fake-audio")
    temp_wav = cfg.paths.inbox / "memo.asr.wav"
    archive = cfg.paths.archive / "memo.opus"

    def fake_preprocess(source: Path, **_kwargs) -> PreprocessResult:
        temp_wav.write_bytes(b"wav")
        archive.write_bytes(b"opus")
        return PreprocessResult(asr_wav=temp_wav, archive_file=archive, duration_sec=12.0)

    def fake_diarize(_wav: Path, **_kwargs) -> DiarizeResult:
        return DiarizeResult(
            utterances=[Utterance(1.0, 4.0, "随手记一条灵感", SpeakerLabel.UNKNOWN)],
            duration_sec=12.0,
            voiceprint_enabled=False,
        )

    result = process_audio_file(
        src,
        config=cfg,
        skip_summary=True,
        keep_wav=True,
        preprocess_fn=fake_preprocess,
        diarize_fn=fake_diarize,
    )
    assert result.summary_skipped is True
    assert temp_wav.exists()
    content = result.summary_path.read_text(encoding="utf-8")
    assert "transcript-only" in content
    assert "随手记一条灵感" in content


def test_worker_drain_handles_success_and_failure(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    store = TaskStore(cfg.paths.db)
    good = cfg.paths.inbox / "good.wav"
    bad = cfg.paths.inbox / "bad.wav"
    good.write_bytes(b"good-bytes")
    bad.write_bytes(b"bad-bytes")
    store.enqueue(good)
    store.enqueue(bad)

    out_md = cfg.paths.vault / "good.md"
    out_md.write_text("# good", encoding="utf-8")

    def fake_process(source: Path, **_kwargs):
        if source.name == "bad.wav":
            raise RuntimeError("模拟转写失败")
        from core.pipeline import PipelineResult

        return PipelineResult(
            source_path=source,
            duration_sec=10.0,
            archive_file=cfg.paths.archive / "good.opus",
            transcript="[00:00] [我] ok",
            utterance_count=1,
            voiceprint_enabled=True,
            summary_path=out_md,
            provider="cloud",
            model="deepseek-chat",
            private_triggered=False,
        )

    worker = AudioWorker(cfg, store, process_fn=fake_process)
    records = worker.drain()
    assert len(records) == 2
    by_name = {r.source_path.name: r for r in records}
    assert by_name["good.wav"].state is TaskState.DONE
    assert by_name["good.wav"].summary_path == out_md
    assert by_name["bad.wav"].state is TaskState.FAILED
    assert "模拟转写失败" in (by_name["bad.wav"].last_error or "")


def test_extract_recorded_date_from_filename() -> None:
    from core.pipeline import extract_recorded_date

    assert extract_recorded_date(Path("TX02_MIC006_20261211_120424_orig.wav")) == "2026-12-11"
    assert extract_recorded_date(Path("DJI_01_20261208.wav")) == "2026-12-08"
    assert extract_recorded_date(Path("2026-12-05_meeting.wav")) == "2026-12-05"
