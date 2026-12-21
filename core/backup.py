"""本地优先一键加密快照备份与异机安全恢复（零云盘绑定）.

特性：
1. SQLite 在线热备（sqlite3.Connection.backup）：即使 Web/Worker 正在运行也能获得 WAL 一致性快照；
2. 开放标准格式（.tar.gz + manifest.json 每文件 SHA-256 校验）；
3. 可选强加密（--encrypt）：HAB1 魔数 + 16B 盐 + 12B nonce + PBKDF2-HMAC-SHA256(600k) + AES-256-GCM；
4. 永不默认打包 .env（防 API Key 泄露）与大体积 inbox/ 原始 WAV；
5. 恢复阶段防 Tar Slip / 拒绝软链 / 全量 SHA-256 校验 / 防覆盖（需 --force）/ 跨机自动重定位 markdown_path。
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import shutil
import sqlite3
import tarfile
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Final

from core import __version__
from core.settings import Config

logger = logging.getLogger(__name__)

BACKUP_SCHEMA_VERSION: Final[int] = 1
_ENC_MAGIC: Final[bytes] = b"HAB1"
_SALT_LEN: Final[int] = 16
_NONCE_LEN: Final[int] = 12
_PBKDF2_ITERATIONS: Final[int] = 600_000


class BackupError(RuntimeError):
    """备份或恢复失败."""


@dataclass(slots=True)
class BackupReport:
    output_path: Path
    encrypted: bool
    includes_archive: bool
    file_count: int
    total_bytes: int
    archive_bytes: int
    files: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_path": str(self.output_path),
            "encrypted": self.encrypted,
            "includes_archive": self.includes_archive,
            "file_count": self.file_count,
            "total_bytes": self.total_bytes,
            "archive_bytes": self.archive_bytes,
            "files": self.files,
        }


@dataclass(slots=True)
class RestoreReport:
    source_path: Path
    encrypted: bool
    dry_run: bool
    file_count: int
    verified_sha256: bool
    relocated_markdown_paths: int = 0
    restored_files: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_path": str(self.source_path),
            "encrypted": self.encrypted,
            "dry_run": self.dry_run,
            "file_count": self.file_count,
            "verified_sha256": self.verified_sha256,
            "relocated_markdown_paths": self.relocated_markdown_paths,
            "restored_files": self.restored_files,
        }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _sqlite_hot_backup(src_db: Path, dst_db: Path) -> None:
    """使用 SQLite 在线备份 API 生成独立一致性快照（合并 WAL 事务）."""
    dst_db.parent.mkdir(parents=True, exist_ok=True)
    src_conn = sqlite3.connect(str(src_db))
    dst_conn = sqlite3.connect(str(dst_db))
    try:
        src_conn.backup(dst_conn)
    finally:
        dst_conn.close()
        src_conn.close()


def _require_crypto():
    try:
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
    except ImportError as exc:
        raise BackupError(
            "加密/解密需要 cryptography 库，请执行：pip install cryptography"
        ) from exc
    return hashes, AESGCM, PBKDF2HMAC


def _derive_key(password: str, salt: bytes) -> bytes:
    hashes, _, PBKDF2HMAC = _require_crypto()
    kdf = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        iterations=_PBKDF2_ITERATIONS,
    )
    return kdf.derive(password.encode("utf-8"))


def _encrypt_bytes(plaintext: bytes, password: str) -> bytes:
    if not password:
        raise BackupError("加密密码不能为空")
    _, AESGCM, _ = _require_crypto()
    salt = os.urandom(_SALT_LEN)
    nonce = os.urandom(_NONCE_LEN)
    key = _derive_key(password, salt)
    ct = AESGCM(key).encrypt(nonce, plaintext, _ENC_MAGIC)
    return _ENC_MAGIC + salt + nonce + ct


def _decrypt_bytes(blob: bytes, password: str) -> bytes:
    if not password:
        raise BackupError("该备份已加密，请提供解密密码")
    min_len = len(_ENC_MAGIC) + _SALT_LEN + _NONCE_LEN + 16
    if len(blob) < min_len or not blob.startswith(_ENC_MAGIC):
        raise BackupError("不是有效的 HAB1 加密备份文件")
    _, AESGCM, _ = _require_crypto()
    off = len(_ENC_MAGIC)
    salt = blob[off : off + _SALT_LEN]
    nonce = blob[off + _SALT_LEN : off + _SALT_LEN + _NONCE_LEN]
    ct = blob[off + _SALT_LEN + _NONCE_LEN :]
    key = _derive_key(password, salt)
    try:
        return AESGCM(key).decrypt(nonce, ct, _ENC_MAGIC)
    except Exception as exc:  # noqa: BLE001 — InvalidTag 等解密失败统一转为明确提示
        raise BackupError("解密失败：密码错误或备份文件已被篡改") from exc


def _is_encrypted_blob(path: Path) -> bool:
    with path.open("rb") as fh:
        return fh.read(len(_ENC_MAGIC)) == _ENC_MAGIC


def _add_directory_files(
    base_dir: Path,
    arc_prefix: str,
    staging_root: Path,
    entries: dict[str, Path],
) -> None:
    if not base_dir.is_dir():
        return
    base_resolved = base_dir.resolve()
    for path in sorted(base_dir.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        try:
            rel = path.resolve().relative_to(base_resolved)
        except ValueError:
            continue
        arc_name = f"{arc_prefix}/{rel.as_posix()}"
        dst = staging_root / arc_name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dst)
        entries[arc_name] = dst


def create_backup(
    config: Config,
    output_path: Path,
    *,
    include_archive: bool = False,
    encrypt: bool = False,
    password: str | None = None,
) -> BackupReport:
    """创建本地完整大脑快照（支持可选 AES-256-GCM 加密）."""
    if encrypt and not password:
        raise BackupError("启用 --encrypt 时必须提供密码")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="hab_backup_") as tmp_str:
        staging = Path(tmp_str) / "stage"
        staging.mkdir(parents=True, exist_ok=True)
        entries: dict[str, Path] = {}

        # 1. SQLite 在线热备（memory.db & tasks.db）
        if config.paths.memory_db.is_file():
            dst = staging / "db" / "memory.db"
            _sqlite_hot_backup(config.paths.memory_db, dst)
            entries["db/memory.db"] = dst
        if config.paths.db.is_file():
            dst = staging / "db" / "tasks.db"
            _sqlite_hot_backup(config.paths.db, dst)
            entries["db/tasks.db"] = dst

        # 2. Markdown 知识库（vault/）
        _add_directory_files(config.paths.vault, "vault", staging, entries)

        # 3. 声纹文件（owner_voiceprint.npy + .meta.json + voiceprints/）
        owner_vp = config.asr.voiceprint_path
        if owner_vp.is_file() and not owner_vp.is_symlink():
            dst = staging / "models" / owner_vp.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(owner_vp, dst)
            entries[f"models/{owner_vp.name}"] = dst
            owner_meta = owner_vp.with_suffix(".meta.json")
            if owner_meta.is_file() and not owner_meta.is_symlink():
                dst_m = staging / "models" / owner_meta.name
                shutil.copy2(owner_meta, dst_m)
                entries[f"models/{owner_meta.name}"] = dst_m
        _add_directory_files(config.paths.voiceprints_dir, "models/voiceprints", staging, entries)

        # 4. 个人热词表
        hw_path = config.paths.effective_hotwords_path
        if hw_path.is_file() and not hw_path.is_symlink():
            dst = staging / "hotwords.txt"
            shutil.copy2(hw_path, dst)
            entries["hotwords.txt"] = dst

        # 5. 可选冷归档音频（archive/）
        if include_archive:
            _add_directory_files(config.paths.archive, "archive", staging, entries)

        # 构建 manifest.json（逐文件 SHA-256）
        manifest_files: dict[str, dict[str, Any]] = {}
        total_bytes = 0
        for arc_name, fpath in sorted(entries.items()):
            size = fpath.stat().st_size
            total_bytes += size
            manifest_files[arc_name] = {
                "size": size,
                "sha256": _sha256_file(fpath),
            }

        manifest = {
            "schema_version": BACKUP_SCHEMA_VERSION,
            "app_version": __version__,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "includes_archive": include_archive,
            "excludes_env_by_design": True,
            "file_count": len(manifest_files),
            "files": manifest_files,
        }
        manifest_path = staging / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        # 打包为标准 .tar.gz（先落内存/临时文件再原子写入目标）
        tar_buf = io.BytesIO()
        with tarfile.open(fileobj=tar_buf, mode="w:gz") as tf:
            tf.add(manifest_path, arcname="manifest.json")
            for arc_name, fpath in sorted(entries.items()):
                tf.add(fpath, arcname=arc_name)
        raw_tar_bytes = tar_buf.getvalue()

        final_bytes = _encrypt_bytes(raw_tar_bytes, password) if (encrypt and password) else raw_tar_bytes

        fd, tmp_out = tempfile.mkstemp(prefix=f".{out.name}.", suffix=".tmp", dir=str(out.parent))
        tmp_out_path = Path(tmp_out)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(final_bytes)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(str(tmp_out_path), str(out))
        except Exception:
            tmp_out_path.unlink(missing_ok=True)
            raise

    return BackupReport(
        output_path=out,
        encrypted=encrypt,
        includes_archive=include_archive,
        file_count=len(manifest_files),
        total_bytes=total_bytes,
        archive_bytes=len(final_bytes),
        files=sorted(manifest_files.keys()),
    )


def _safe_extract_tar_bytes(tar_bytes: bytes, staging_dir: Path) -> None:
    """防 Tar Slip 安全解包：仅允许普通文件，拒绝软链/硬链/绝对路径/路径穿越."""
    staging_resolved = staging_dir.resolve()
    try:
        with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    raise BackupError(f"备份包包含非法非普通文件成员（已拦截）：{member.name!r}")
                raw_name = member.name.replace("\\", "/")
                if raw_name.startswith("/") or ".." in Path(raw_name).parts:
                    raise BackupError(f"备份包包含危险路径（防 Tar Slip 已拦截）：{member.name!r}")
                target = (staging_resolved / raw_name).resolve()
                if not target.is_relative_to(staging_resolved):
                    raise BackupError(f"备份包成员越界（防 Tar Slip 已拦截）：{member.name!r}")
                target.parent.mkdir(parents=True, exist_ok=True)
                src_fh = tf.extractfile(member)
                if src_fh is None:
                    continue
                with src_fh, target.open("wb") as out_fh:
                    shutil.copyfileobj(src_fh, out_fh)
    except tarfile.TarError as exc:
        raise BackupError(f"归档格式损坏或无法解压：{exc}") from exc


def _relocate_markdown_paths(memory_db: Path, vault_dir: Path) -> int:
    """异机恢复后，把指向旧机器绝对路径的 memories.markdown_path 重定位到新 vault 目录."""
    if not memory_db.is_file() or not vault_dir.is_dir():
        return 0
    # 建立新 vault 内按文件名与相对后缀索引
    by_name: dict[str, Path] = {}
    for md in vault_dir.rglob("*.md"):
        if md.is_file():
            by_name[md.name] = md.resolve()

    vault_resolved = vault_dir.resolve()
    relocated = 0
    with sqlite3.connect(str(memory_db)) as conn:
        rows = conn.execute("SELECT id, markdown_path FROM memories").fetchall()
        for mem_id, raw_md in rows:
            p = Path(str(raw_md))
            try:
                if p.is_file() and p.resolve().is_relative_to(vault_resolved):
                    continue
            except OSError:
                pass
            # 尝试提取 episodes/... 相对路径或按文件名匹配
            norm_str = str(raw_md).replace("\\", "/")
            candidate: Path | None = None
            marker = "/episodes/"
            if marker in norm_str:
                rel_part = "episodes/" + norm_str.split(marker, 1)[1]
                cand = (vault_dir / rel_part).resolve()
                if cand.is_file():
                    candidate = cand
            if candidate is None:
                candidate = by_name.get(Path(norm_str).name)
            if candidate is not None:
                conn.execute(
                    "UPDATE memories SET markdown_path = ? WHERE id = ?",
                    (str(candidate), mem_id),
                )
                relocated += 1
        conn.commit()
    return relocated


def _map_archive_member_to_target(arc_name: str, config: Config) -> Path | None:
    if arc_name == "db/memory.db":
        return config.paths.memory_db
    if arc_name == "db/tasks.db":
        return config.paths.db
    if arc_name == "hotwords.txt":
        return config.paths.effective_hotwords_path
    if arc_name.startswith("vault/"):
        return config.paths.vault / arc_name[len("vault/") :]
    if arc_name.startswith("archive/"):
        return config.paths.archive / arc_name[len("archive/") :]
    if arc_name.startswith("models/voiceprints/"):
        return config.paths.voiceprints_dir / arc_name[len("models/voiceprints/") :]
    if arc_name.startswith("models/"):
        fname = arc_name[len("models/") :]
        if fname == config.asr.voiceprint_path.name:
            return config.asr.voiceprint_path
        if fname == config.asr.voiceprint_path.with_suffix(".meta.json").name:
            return config.asr.voiceprint_path.with_suffix(".meta.json")
        return config.paths.models / fname
    return None


def restore_backup(
    backup_path: Path,
    config: Config,
    *,
    password: str | None = None,
    force: bool = False,
    dry_run: bool = False,
) -> RestoreReport:
    """校验并安全恢复本地快照（全量 SHA-256 校验 + 防覆盖 + 异机路径重定位）."""
    src = Path(backup_path)
    if not src.is_file():
        raise BackupError(f"找不到备份文件：{src}")

    encrypted = _is_encrypted_blob(src)
    raw_bytes = src.read_bytes()
    tar_bytes = _decrypt_bytes(raw_bytes, password or "") if encrypted else raw_bytes

    with tempfile.TemporaryDirectory(prefix="hab_restore_") as tmp_str:
        staging = Path(tmp_str) / "unpacked"
        staging.mkdir(parents=True, exist_ok=True)
        _safe_extract_tar_bytes(tar_bytes, staging)

        manifest_file = staging / "manifest.json"
        if not manifest_file.is_file():
            raise BackupError("备份包缺少 manifest.json，拒绝恢复")
        try:
            manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise BackupError(f"manifest.json 解析失败：{exc}") from exc

        files_meta = manifest.get("files")
        if not isinstance(files_meta, dict):
            raise BackupError("manifest.json 缺少合法 files 清单")

        # 全量 SHA-256 核验
        verified_pairs: list[tuple[str, Path, Path]] = []
        for arc_name, meta in sorted(files_meta.items()):
            staged_file = (staging / arc_name).resolve()
            if not staged_file.is_relative_to(staging.resolve()) or not staged_file.is_file():
                raise BackupError(f"备份包缺少清单文件：{arc_name}")
            actual_sha = _sha256_file(staged_file)
            expected_sha = str(meta.get("sha256") or "")
            if not expected_sha or actual_sha != expected_sha:
                raise BackupError(
                    f"SHA-256 校验失败（文件可能已损坏或被篡改）：{arc_name}"
                )
            dst_path = _map_archive_member_to_target(arc_name, config)
            if dst_path is not None:
                verified_pairs.append((arc_name, staged_file, dst_path))

        # 防误覆盖检查（目标已有核心数据时必须显式 --force）
        has_existing = config.paths.memory_db.is_file() or (
            config.paths.vault.is_dir() and any(config.paths.vault.rglob("*.md"))
        )
        if has_existing and not force and not dry_run:
            raise BackupError(
                "目标目录已存在 memory.db 或 vault 日记，请先确认后加 --force 覆盖恢复（或先用 --dry-run 预览）"
            )

        relocated = 0
        if not dry_run:
            config.paths.ensure_dirs()
            # 清理可能残留的 SQLite WAL/SHM 避免与恢复后的 .db 冲突
            for db_target in (config.paths.memory_db, config.paths.db):
                for suffix in ("-wal", "-shm", "-journal"):
                    side = Path(f"{db_target}{suffix}")
                    if side.is_file():
                        side.unlink(missing_ok=True)

            for _, staged_file, dst_path in verified_pairs:
                dst_path.parent.mkdir(parents=True, exist_ok=True)
                fd, tmp_dst = tempfile.mkstemp(
                    prefix=f".{dst_path.name}.", suffix=".tmp", dir=str(dst_path.parent)
                )
                os.close(fd)
                tmp_dst_p = Path(tmp_dst)
                try:
                    shutil.copy2(staged_file, tmp_dst_p)
                    os.replace(str(tmp_dst_p), str(dst_path))
                except Exception:
                    tmp_dst_p.unlink(missing_ok=True)
                    raise

            relocated = _relocate_markdown_paths(config.paths.memory_db, config.paths.vault)

    return RestoreReport(
        source_path=src,
        encrypted=encrypted,
        dry_run=dry_run,
        file_count=len(verified_pairs),
        verified_sha256=True,
        relocated_markdown_paths=relocated,
        restored_files=[arc for arc, _, _ in verified_pairs],
    )
