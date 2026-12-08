"""USB 自动拉取测试（只拷不删 + MD5 幂等去重 + 原子落盘）."""

from __future__ import annotations

from pathlib import Path

from core.state import TaskStore
from core.usb_auto_pull import UsbVolume, is_matching_volume, pull_from_volume


def test_is_matching_volume(tmp_path: Path) -> None:
    vol = UsbVolume(mount_point=tmp_path, label="DJI_MIC_2S")
    assert is_matching_volume(vol, ["DJI", "NO NAME"]) is True
    assert is_matching_volume(vol, ["SONY"]) is False

    # 无卷标但包含 DJI_Audio 目录也应命中
    dji_dir = tmp_path / "DJI_Audio_001"
    dji_dir.mkdir()
    unlabeled = UsbVolume(mount_point=tmp_path, label="")
    assert is_matching_volume(unlabeled, ["OTHER"]) is True


def test_pull_from_volume_copy_only_and_dedup(tmp_path: Path) -> None:
    usb_root = tmp_path / "usb"
    inbox = tmp_path / "inbox"
    store = TaskStore(tmp_path / "tasks.db")

    rec_dir = usb_root / "DJI_Audio_001"
    rec_dir.mkdir(parents=True)
    wav1 = rec_dir / "DJI_01_20261208.wav"
    wav1.write_bytes(b"RIFF-audio-1")
    # 隐藏文件与非音频文件应被忽略
    (rec_dir / ".hidden.wav").write_bytes(b"ignore")
    (rec_dir / "readme.txt").write_text("ignore", encoding="utf-8")

    vol = UsbVolume(mount_point=usb_root, label="DJI")
    first = pull_from_volume(vol, inbox=inbox, store=store)
    assert len(first.copied) == 1
    assert first.skipped == 0
    assert first.failed == 0
    # 源文件必须保留（只拷不删）
    assert wav1.exists()
    # 不留 .part 临时文件
    assert list(inbox.glob("*.part")) == []

    # 再次拉取同一设备：自动跳过
    second = pull_from_volume(vol, inbox=inbox, store=store)
    assert len(second.copied) == 0
    assert second.skipped == 1

    # 即使从 inbox 删除了本地文件，只要状态机有同 MD5 记录也应幂等跳过
    store.enqueue(first.copied[0])
    first.copied[0].unlink()
    third = pull_from_volume(vol, inbox=inbox, store=store)
    assert len(third.copied) == 0
    assert third.skipped == 1
