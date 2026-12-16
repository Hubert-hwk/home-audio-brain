"""M3 个人热词表与二次语义精校测试."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from core.asr_diarize import DiarizeResult, Utterance
from core.cli import main as cli_main
from core.hotwords import HotwordGlossary, add_hotword
from core.memory import MemoryStore
from core.pipeline import process_audio_file
from core.preprocessor import PreprocessResult
from core.settings import load_config
from core.summarizer import SummaryResult


def test_hotword_glossary_apply_and_prompt_hint(tmp_path: Path) -> None:
    hw_file = tmp_path / "hotwords.txt"
    hw_file.write_text(
        "# 注释行\nAntigravity\n王建国=网建国,王见国\nHome Audio Brain=home audio brain\n",
        encoding="utf-8",
    )
    glossary = HotwordGlossary.from_file(hw_file)
    raw = "[00:05] [我] 今天和网建国用 antigravity 聊了 home audio brain。"
    fixed, hits = glossary.apply(raw)
    assert hits == 3
    assert "[00:05] [我]" in fixed
    assert "王建国" in fixed
    assert "Antigravity" in fixed
    assert "Home Audio Brain" in fixed
    assert "王建国" in glossary.prompt_hint()


def test_pipeline_applies_hotwords_and_passes_hint(tmp_path: Path) -> None:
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
    add_hotword(paths.effective_hotwords_path, "涛声", ["陶生"])
    add_hotword(paths.effective_hotwords_path, "SenseVoice", ["sensevoice"])

    src = tmp_path / "2026-12-16_hw.wav"
    src.write_bytes(b"RIFF")

    def fake_preprocess(source: Path, **_kw):
        wav = tmp_path / "temp.asr.wav"
        wav.write_bytes(b"WAV")
        return PreprocessResult(asr_wav=wav, archive_file=tmp_path / "a.opus", duration_sec=30.0)

    def fake_diarize(*_args, **_kwargs):
        return DiarizeResult(
            utterances=[Utterance(0.0, 4.0, "参考陶生的 sensevoice 实现。", "我", 0.9)],
            duration_sec=30.0,
            voiceprint_enabled=True,
        )

    captured_hints: list[str] = []

    def fake_summary(transcript: str, *, hotwords_hint: str = "", **_kw):
        captured_hints.append(hotwords_hint)
        assert "涛声" in transcript
        assert "SenseVoice" in transcript
        return SummaryResult(markdown="## 一句话摘要\n完成热词测试。", provider="cloud", model="test", private_triggered=False)

    store = MemoryStore(paths.memory_db)
    res = process_audio_file(
        src,
        config=cfg,
        memory_store=store,
        preprocess_fn=fake_preprocess,
        diarize_fn=fake_diarize,
        summarize_fn=fake_summary,
    )
    assert "涛声" in res.transcript
    assert "SenseVoice" in res.transcript
    assert captured_hints and "涛声" in captured_hints[0]


def test_hotwords_cli_list_and_add(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("DB_PATH", str(tmp_path / "tasks.db"))
    monkeypatch.setenv("INBOX_DIR", str(tmp_path / "inbox"))
    monkeypatch.setenv("ARCHIVE_DIR", str(tmp_path / "archive"))
    monkeypatch.setenv("VAULT_DIR", str(tmp_path / "vault"))
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("OWNER_VOICEPRINT", str(tmp_path / "models" / "owner.npy"))

    assert cli_main(["hotwords", "add", "王建国", "--alias", "网建国", "--json"]) == 0
    added = json.loads(capsys.readouterr().out)
    assert added["canonical"] == "王建国"

    assert cli_main(["hotwords", "list", "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["count"] == 1
    assert listed["entries"][0]["aliases"] == ["网建国"]
