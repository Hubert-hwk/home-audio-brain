"""USB 录音设备自动拉取（适配 DJI Mic Mini 2S 等 U 盘模式录音器）.

设计原则（ADR-005 + 零丢数据策略）：
1. 只拷不删：绝不自动删除发射器内的原始录音（设备支持循环覆盖），
   借助 SQLite MD5 去重自动跳过已拷文件，零丢数据风险。
2. 原子落盘：先拷贝到 inbox 下的 .part 临时文件，完整落盘并校验后
   rename 为目标音频文件名，防止 InboxWatcher 读到半成品。
3. 跨平台发现：Windows 通过 psutil + Win32 GetVolumeInformationW 读取卷标；
   Linux 优先 pyudev 事件，缺省回退 psutil 挂载点扫描。
"""

from __future__ import annotations

import ctypes
import logging
import shutil
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from core.audio_source import SourceKind, SourceMeta, parse_recorded_timestamp, write_source_meta
from core.settings import Config, UsbConfig
from core.state import TaskStore, compute_md5
from core.watcher import AUDIO_EXTENSIONS

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class UsbVolume:
    """发现的移动存储卷."""

    mount_point: Path
    label: str
    device: str = ""


@dataclass(frozen=True, slots=True)
class PullResult:
    """一次扫描拷贝的统计."""

    volume: UsbVolume
    copied: list[Path]
    skipped: int
    failed: int


def _windows_volume_label(mount_point: str) -> str:
    """在 Windows 上调用 GetVolumeInformationW 获取盘符真实卷标."""
    if sys.platform != "win32":
        return ""
    try:
        buf = ctypes.create_unicode_buffer(261)
        ok = ctypes.windll.kernel32.GetVolumeInformationW(  # type: ignore[attr-defined]
            ctypes.c_wchar_p(mount_point),
            buf,
            ctypes.sizeof(buf),
            None,
            None,
            None,
            None,
            0,
        )
        return buf.value.strip() if ok else ""
    except Exception:  # noqa: BLE001
        return ""


def _linux_volume_label(device: str) -> str:
    """在 Linux/Ubuntu 上通过 /dev/disk/by-label 反查块设备的真实卷标."""
    if not sys.platform.startswith("linux") or not device:
        return ""
    by_label = Path("/dev/disk/by-label")
    if not by_label.is_dir():
        return ""
    try:
        target = Path(device).resolve()
        for entry in by_label.iterdir():
            try:
                if entry.resolve() == target:
                    # udev 对空格等字符按 \x20 转义
                    return entry.name.replace("\\x20", " ").strip()
            except OSError:
                continue
    except OSError:
        return ""
    return ""


def discover_removable_volumes() -> list[UsbVolume]:
    """扫描当前已挂载的可移动存储卷（Windows/Ubuntu 通用）."""
    try:
        import psutil
    except ImportError:
        logger.warning("未安装 psutil，无法扫描 USB 卷")
        return []

    volumes: list[UsbVolume] = []
    for part in psutil.disk_partitions(all=False):
        opts = part.opts.lower()
        mount = Path(part.mountpoint)
        if sys.platform == "win32":
            if "removable" not in opts:
                continue
            label = _windows_volume_label(part.mountpoint)
        else:
            # Linux/Ubuntu/macOS：常见外接盘挂载路径或 removable 标志
            mount_str = str(mount)
            is_external = (
                "removable" in opts
                or mount_str.startswith(("/media/", "/run/media/", "/mnt/", "/Volumes/"))
            )
            if not is_external:
                continue
            label = _linux_volume_label(part.device) or mount.name
        volumes.append(UsbVolume(mount_point=mount, label=label, device=part.device))
    return volumes


def is_matching_volume(volume: UsbVolume, labels: list[str]) -> bool:
    """判断卷标或挂载名是否匹配配置的 USB_VOLUME_LABELS."""
    if not labels:
        return True
    haystacks = (volume.label.casefold(), volume.mount_point.name.casefold())
    for expected in labels:
        needle = expected.strip().casefold()
        if not needle:
            continue
        if any(needle in h for h in haystacks):
            return True
    # 即使卷标为空（DJI / Mic Mini 2S 部分固件为无卷标 FAT32），
    # 若存在 DJI* 或 TX_MIC* 录音目录也视为匹配
    if any(volume.mount_point.glob("DJI*")) or any(volume.mount_point.glob("TX_MIC*")):
        return True
    return False


def find_audio_files(root: Path) -> list[Path]:
    """递归查找设备中的音频文件（跳过隐藏目录与回收站）."""
    files: list[Path] = []
    if not root.exists():
        return files
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if any(part.startswith(".") or part.startswith("$") for part in path.parts):
            continue
        if path.suffix.lower() in AUDIO_EXTENSIONS and not path.name.endswith(".asr.wav"):
            files.append(path)
    return files


def _safe_target_path(inbox: Path, source: Path, file_md5: str) -> Path:
    """构造 inbox 里的目标路径，若重名但内容不同则附带短 MD5 避免覆盖."""
    candidate = inbox / source.name
    if not candidate.exists():
        return candidate
    try:
        if compute_md5(candidate) == file_md5:
            return candidate
    except OSError:
        pass
    return inbox / f"{source.stem}_{file_md5[:8]}{source.suffix}"


def pull_from_volume(
    volume: UsbVolume,
    *,
    inbox: Path,
    store: TaskStore | None = None,
    raw_archive_dir: Path | None = None,
    delete_source: bool = False,
) -> PullResult:
    """把指定卷中的新音频原子拷贝到 inbox（MD5 去重，可选冷归档 + 校验后安全清理源文件）."""
    inbox.mkdir(parents=True, exist_ok=True)
    if raw_archive_dir is not None:
        raw_archive_dir.mkdir(parents=True, exist_ok=True)
    copied: list[Path] = []
    skipped = 0
    failed = 0
    touched_dirs: set[Path] = set()

    for src in find_audio_files(volume.mount_point):
        try:
            src_md5 = compute_md5(src)
        except OSError as exc:
            logger.warning("读取源音频失败 %s：%s", src, exc)
            failed += 1
            continue

        # 0. 可选：先同步一份无损原件到机械硬盘冷归档目录并做 MD5 校验
        archive_verified = True
        if raw_archive_dir is not None:
            rel_parent = src.parent.relative_to(volume.mount_point)
            arch_dir = raw_archive_dir / rel_parent if str(rel_parent) != "." else raw_archive_dir
            arch_dir.mkdir(parents=True, exist_ok=True)
            arch_target = arch_dir / src.name
            try:
                if not (arch_target.exists() and compute_md5(arch_target) == src_md5):
                    arch_part = arch_dir / f".{src.name}.{src_md5[:8]}.part"
                    shutil.copy2(src, arch_part)
                    arch_part.replace(arch_target)
                archive_verified = compute_md5(arch_target) == src_md5
            except OSError as exc:
                logger.warning("冷归档失败 %s：%s", src, exc)
                archive_verified = False
                failed += 1
                continue

        # 1. 状态机已记录同 MD5 → 幂等跳过拷贝到 inbox
        already_in_store = store is not None and store.get_by_md5(src_md5) is not None
        target = _safe_target_path(inbox, src, src_md5)
        already_in_inbox = target.exists()

        if already_in_store or already_in_inbox:
            skipped += 1
            if delete_source and archive_verified:
                # 仅在已入库/已归档且校验一致时才清理重复源件
                try:
                    src.unlink()
                    touched_dirs.add(src.parent)
                except OSError as exc:
                    logger.warning("清理重复源文件失败 %s：%s", src, exc)
            continue

        part_path = inbox / f".{target.name}.{src_md5[:8]}.part"
        try:
            shutil.copy2(src, part_path)
            part_path.replace(target)
            inbox_verified = compute_md5(target) == src_md5
            if not inbox_verified:
                logger.warning("MD5 校验不一致，保留源文件：%s", src.name)
                failed += 1
                continue
            copied.append(target)
            try:
                write_source_meta(
                    target,
                    SourceMeta(
                        source_id=f"dji:{volume.label or 'usb'}",
                        source_kind=SourceKind.DJI_USB.value,
                        device_name=volume.label or "DJI Mic",
                        recorded_at=parse_recorded_timestamp(src),
                    ),
                )
            except OSError:
                pass
            logger.info("已从 USB 拷贝：%s -> %s", src.name, target.name)
            if delete_source and archive_verified and inbox_verified:
                src.unlink()
                touched_dirs.add(src.parent)
                logger.info("校验通过，已清理 USB 源文件：%s", src.name)
        except OSError as exc:
            logger.warning("拷贝失败 %s：%s", src, exc)
            part_path.unlink(missing_ok=True)
            failed += 1

    if delete_source:
        for d in sorted(touched_dirs, key=lambda p: len(p.parts), reverse=True):
            if d != volume.mount_point and d.exists():
                try:
                    if not any(d.iterdir()):
                        d.rmdir()
                except OSError:
                    pass

    return PullResult(volume=volume, copied=copied, skipped=skipped, failed=failed)


class UsbPuller:
    """USB 自动拉取器（支持单次扫描或轮询常驻）."""

    def __init__(
        self,
        config: Config,
        store: TaskStore | None = None,
        *,
        discover_fn: Callable[[], list[UsbVolume]] = discover_removable_volumes,
    ) -> None:
        self._config = config
        self._usb: UsbConfig = config.usb
        self._store = store
        self._discover_fn = discover_fn

    def pull_once(self) -> list[PullResult]:
        """扫描一次匹配卷并拉取所有新音频."""
        results: list[PullResult] = []
        for volume in self._discover_fn():
            if not is_matching_volume(volume, self._usb.volume_labels):
                continue
            res = pull_from_volume(
                volume,
                inbox=self._config.paths.inbox,
                store=self._store,
                raw_archive_dir=self._usb.raw_archive_dir,
                delete_source=self._usb.delete_after_verify,
            )
            results.append(res)
            if res.copied and self._usb.notify_on_complete:
                logger.info(
                    "USB 同步完成（%s）：新增 %d 个，跳过 %d 个，可安全拔出设备",
                    volume.label or volume.mount_point,
                    len(res.copied),
                    res.skipped,
                )
        return results

    def watch_forever(self, *, stop_event: threading.Event | None = None) -> None:
        """持续监听 USB 插入并自动拉取.

        - Linux/Ubuntu：若安装了 pyudev，优先用 udev 块设备事件触发，同时保留轮询兜底
        - Windows / 无 pyudev：按 poll_interval_sec 轮询可移动盘符
        """
        stopper = stop_event or threading.Event()
        interval = max(1, self._usb.poll_interval_sec)

        udev_observer = None
        if sys.platform.startswith("linux"):
            try:
                import pyudev  # type: ignore[import-not-found]

                context = pyudev.Context()
                monitor = pyudev.Monitor.from_netlink(context)
                monitor.filter_by(subsystem="block")

                def _on_udev_event(action: str, _device: object) -> None:
                    if action == "add":
                        # 给系统自动挂载留 1.5s 缓冲
                        if not stopper.wait(timeout=1.5):
                            try:
                                self.pull_once()
                            except Exception:  # noqa: BLE001
                                logger.exception("udev 触发 USB 拉取异常")

                udev_observer = pyudev.MonitorObserver(monitor, _on_udev_event)
                udev_observer.start()
                logger.info("Linux pyudev 块设备监听已启动（附带轮询兜底）")
            except ImportError:
                logger.info("未安装 pyudev，Linux 下使用 psutil 轮询模式（可选 pip install pyudev）")
            except Exception as exc:  # noqa: BLE001
                logger.warning("pyudev 初始化失败，回退轮询模式：%s", exc)

        try:
            while not stopper.is_set():
                try:
                    self.pull_once()
                except Exception:  # noqa: BLE001
                    logger.exception("USB 轮询异常")
                stopper.wait(timeout=interval)
        finally:
            if udev_observer is not None:
                udev_observer.stop()
