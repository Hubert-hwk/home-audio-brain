"""测试加密快照备份、SQLite WAL 热备、Tar Slip 防护、SHA-256 校验与异机路径重定位."""

from __future__ import annotations

import io
import tarfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from core.asr_diarize import save_owner_voiceprint
from core.backup import BackupError, create_backup, restore_backup
from core.memory import MemoryStore
from core.settings import load_config
from core.state import TaskStore


def _make_config(root: Path):
    cfg = load_config()
    paths = replace(
        cfg.paths,
        inbox=root / "inbox",
        archive=root / "archive",
        vault=root / "vault",
        db=root / "data" / "tasks.db",
        models=root / "models",
        hotwords_file=root / "data" / "hotwords.txt",
    )
    paths.ensure_dirs()
    asr = replace(cfg.asr, voiceprint_path=root / "models" / "owner_voiceprint.npy")
    return replace(cfg, paths=paths, asr=asr)


def _populate_machine_a(cfg) -> None:
    store = MemoryStore(cfg.paths.memory_db)
    tasks = TaskStore(cfg.paths.db)
    ep = cfg.paths.vault / "episodes" / "social" / "2026-12-20-chat.wav.md"
    ep.parent.mkdir(parents=True, exist_ok=True)
    ep.write_text("# chat\n", encoding="utf-8")
    store.upsert_memory(
        recorded_date="2026-12-20",
        source_name="chat.wav",
        scene="social",
        duration_sec=60.0,
        speakers=["我", "Alex"],
        bookmarks=[],
        summary="聊了架构设计",
        transcript="[00:05] [我] 今天不错 😊",
        markdown_path=ep,
    )
    raw_wav = cfg.paths.inbox / "chat.wav"
    raw_wav.write_bytes(b"RIFF" + b"0" * 2048)
    tasks.enqueue(raw_wav)
    (cfg.paths.archive / "chat.opus").write_bytes(b"OggS" + b"1" * 2048)
    cfg.paths.effective_hotwords_path.write_text("Codex=Qdex\n", encoding="utf-8")
    v = np.ones(192, dtype=np.float32)
    save_owner_voiceprint(cfg.asr.voiceprint_path, v)
    save_owner_voiceprint(cfg.paths.voiceprints_dir / "Alex.npy", v)
    # 故意在旁边放一个 .env，验证绝不会被打包
    (cfg.paths.db.parent / ".env").write_text("CLOUD_API_KEY=secret", encoding="utf-8")


def test_backup_and_cross_machine_restore_with_path_relocation(tmp_path: Path) -> None:
    cfg_a = _make_config(tmp_path / "machine_a")
    _populate_machine_a(cfg_a)

    # 默认备份不含 archive 与 .env/inbox
    tar_path = tmp_path / "brain.tar.gz"
    rep = create_backup(cfg_a, tar_path, include_archive=False, encrypt=False)
    assert rep.encrypted is False
    assert "db/memory.db" in rep.files
    assert "hotwords.txt" in rep.files
    assert "models/owner_voiceprint.npy" in rep.files
    assert "models/voiceprints/Alex.npy" in rep.files
    assert all(not f.startswith("archive/") for f in rep.files)
    assert all(".env" not in f and "inbox/" not in f for f in rep.files)

    # 恢复到全新机器 B（路径完全不同）
    cfg_b = _make_config(tmp_path / "machine_b")
    # dry-run 不写入任何文件
    dry = restore_backup(tar_path, cfg_b, dry_run=True)
    assert dry.verified_sha256 is True
    assert not cfg_b.paths.memory_db.exists()

    res = restore_backup(tar_path, cfg_b, force=False)
    assert res.verified_sha256 is True
    assert res.relocated_markdown_paths == 1
    assert cfg_b.paths.effective_hotwords_path.read_text(encoding="utf-8") == "Codex=Qdex\n"
    assert (cfg_b.paths.voiceprints_dir / "Alex.npy").is_file()

    # 验证异机恢复后 markdown_path 已自动重定位到 machine_b 的 vault
    store_b = MemoryStore(cfg_b.paths.memory_db)
    items_b = store_b.list_by_date("2026-12-20")
    assert len(items_b) == 1
    assert items_b[0].markdown_path.is_file()
    assert str(cfg_b.paths.vault.resolve()) in str(items_b[0].markdown_path.resolve())

    # 目标已有数据时，不加 --force 拒绝覆盖
    with pytest.raises(BackupError, match="force"):
        restore_backup(tar_path, cfg_b, force=False)


def test_encrypted_backup_wrong_password_and_tamper_rejected(tmp_path: Path) -> None:
    cfg_a = _make_config(tmp_path / "enc_a")
    _populate_machine_a(cfg_a)

    enc_path = tmp_path / "brain.hab.enc"
    rep = create_backup(
        cfg_a, enc_path, include_archive=True, encrypt=True, password="correct-horse-battery"
    )
    assert rep.encrypted is True
    assert "archive/chat.opus" in rep.files

    cfg_b = _make_config(tmp_path / "enc_b")
    # 错误密码拒绝
    with pytest.raises(BackupError, match="解密失败"):
        restore_backup(enc_path, cfg_b, password="wrong-password")

    # 篡改单个密文字节拒绝
    tampered = tmp_path / "tampered.hab.enc"
    raw = bytearray(enc_path.read_bytes())
    raw[-5] ^= 0xFF
    tampered.write_bytes(bytes(raw))
    with pytest.raises(BackupError, match="解密失败"):
        restore_backup(tampered, cfg_b, password="correct-horse-battery")

    # 正确密码恢复成功（含 archive/chat.opus）
    res = restore_backup(enc_path, cfg_b, password="correct-horse-battery")
    assert res.encrypted is True
    assert (cfg_b.paths.archive / "chat.opus").is_file()


def test_restore_blocks_tar_slip_and_symlinks(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path / "target")

    # 构造含路径穿越成员的恶意 tar.gz
    evil_tar = tmp_path / "evil_slip.tar.gz"
    with tarfile.open(evil_tar, "w:gz") as tf:
        info = tarfile.TarInfo(name="../../pwned.txt")
        data = b"evil"
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    with pytest.raises(BackupError, match="Tar Slip"):
        restore_backup(evil_tar, cfg, force=True)

    # 构造含软链接成员的恶意 tar.gz
    sym_tar = tmp_path / "evil_sym.tar.gz"
    with tarfile.open(sym_tar, "w:gz") as tf:
        info = tarfile.TarInfo(name="vault/link.md")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        tf.addfile(info)
    with pytest.raises(BackupError, match="非普通文件"):
        restore_backup(sym_tar, cfg, force=True)
