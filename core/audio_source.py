"""统一音频输入抽象（AudioSource）与多源时间轴元数据（SourceMeta）.

借鉴涛声 `AudioSource` / `AudioTimeline` 架构：
- 所有实时采集来源统一输出 16kHz、单声道、16-bit PCM（每帧 480 采样 = 30ms），
  并通过 `Frame` / `Busy` / `Available` 事件描述设备状态；
- 所有落盘音频支持 `.meta.json` 伴随元信息（来源类型、设备标识、真实录制时间戳），
  让 DJI 录音笔、桌面伴随收音、线上会议双轨、手机同步/上传在同一天时间轴里按真实时间拼合。
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Final, Protocol, runtime_checkable

import numpy as np

SAMPLE_RATE: Final[int] = 16_000
FRAME_SAMPLES: Final[int] = 480  # 30ms @ 16kHz


class SourceKind(StrEnum):
    """音频输入来源分类."""

    DJI_USB = "dji_usb"
    PC_MIC = "pc_mic"
    PC_MEETING = "pc_meeting"
    PHONE_SYNC = "phone_sync"
    PHONE_UPLOAD = "phone_upload"
    FILE_IMPORT = "file_import"


SOURCE_KIND_LABELS: Final[dict[str, str]] = {
    SourceKind.DJI_USB.value: "DJI 录音笔",
    SourceKind.PC_MIC.value: "桌面独白",
    SourceKind.PC_MEETING.value: "线上会议",
    SourceKind.PHONE_SYNC.value: "手机同步",
    SourceKind.PHONE_UPLOAD.value: "手机上传",
    SourceKind.FILE_IMPORT.value: "文件导入",
}

_FILENAME_DATETIME_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<!\d)(20\d{2})[-_]?(\d{2})[-_]?(\d{2})[-_T](\d{2})[-_]?(\d{2})[-_]?(\d{2})(?!\d)"
)


@dataclass(frozen=True, slots=True)
class SourceMeta:
    """单段音频的物理来源与真实录制时间元数据."""

    source_id: str
    source_kind: str = SourceKind.FILE_IMPORT.value
    device_name: str = ""
    recorded_at: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "source_kind": self.source_kind,
            "device_name": self.device_name,
            "recorded_at": self.recorded_at,
        }


@dataclass(frozen=True, slots=True)
class AudioFrame:
    """一帧标准 16kHz 单声道 int16 PCM 音频."""

    samples: np.ndarray
    is_playback: bool = False
    speaker_hint: str = ""


@dataclass(frozen=True, slots=True)
class AudioBusy:
    """输入源暂时不可用或被系统静音."""

    reason: str


@dataclass(frozen=True, slots=True)
class AudioAvailable:
    """输入源从 Busy 恢复正常."""


AudioEvent = AudioFrame | AudioBusy | AudioAvailable


@runtime_checkable
class AudioSource(Protocol):
    """统一实时音频输入接口."""

    @property
    def source_id(self) -> str:
        """稳定来源标识，例如 'pc_mic' / 'wasapi_meeting'."""

    @property
    def source_kind(self) -> str:
        """来源类型（SourceKind 枚举值）."""

    @property
    def display_name(self) -> str:
        """给人看的设备名称."""

    def events(self) -> Iterator[AudioEvent]:
        """持续产出标准音频帧或忙/闲状态事件."""


def meta_sidecar_path(audio_path: Path) -> Path:
    """返回音频文件对应的伴随元数据文件路径（<audio>.meta.json）."""
    return audio_path.with_name(audio_path.name + ".meta.json")


def parse_recorded_timestamp(path: Path) -> float | None:
    """从文件名（如 TX02_MIC006_20261211_120424_orig.wav）解析真实录制 UNIX 时间戳."""
    m = _FILENAME_DATETIME_RE.search(path.name)
    if not m:
        return None
    y, mo, d, hh, mm, ss = (int(g) for g in m.groups())
    try:
        return datetime(y, mo, d, hh, mm, ss).timestamp()
    except ValueError:
        return None


def infer_source_meta(audio_path: Path) -> SourceMeta:
    """根据文件名特征与时间线索推断音频来源元数据."""
    name_upper = audio_path.name.upper()
    recorded_at = parse_recorded_timestamp(audio_path)

    if name_upper.startswith(("TX", "DJI")):
        return SourceMeta(
            source_id="dji_usb",
            source_kind=SourceKind.DJI_USB.value,
            device_name="DJI Mic",
            recorded_at=recorded_at,
        )
    if name_upper.startswith(("MEETING_", "PC_MEETING_")):
        return SourceMeta(
            source_id="pc_meeting",
            source_kind=SourceKind.PC_MEETING.value,
            device_name="PC Meeting Dual-Track",
            recorded_at=recorded_at,
        )
    if name_upper.startswith(("PC_MIC_", "DESKTOP_")):
        return SourceMeta(
            source_id="pc_mic",
            source_kind=SourceKind.PC_MIC.value,
            device_name="PC Microphone",
            recorded_at=recorded_at,
        )
    if name_upper.startswith(("PHONE_UPLOAD_", "UPLOAD_")):
        return SourceMeta(
            source_id="phone_upload",
            source_kind=SourceKind.PHONE_UPLOAD.value,
            device_name="Phone Upload",
            recorded_at=recorded_at,
        )
    if name_upper.startswith(("PHONE_", "SYNCTHING_")):
        return SourceMeta(
            source_id="phone_sync",
            source_kind=SourceKind.PHONE_SYNC.value,
            device_name="Phone Sync",
            recorded_at=recorded_at,
        )
    return SourceMeta(
        source_id="file_import",
        source_kind=SourceKind.FILE_IMPORT.value,
        device_name=audio_path.name,
        recorded_at=recorded_at,
    )


def write_source_meta(audio_path: Path, meta: SourceMeta) -> Path:
    """写入音频伴随元数据文件."""
    sidecar = meta_sidecar_path(audio_path)
    sidecar.write_text(
        json.dumps(meta.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return sidecar


def read_source_meta(audio_path: Path) -> SourceMeta:
    """读取伴随元数据；若不存在则按文件名规则自动推断."""
    sidecar = meta_sidecar_path(audio_path)
    if sidecar.is_file():
        try:
            data = json.loads(sidecar.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return SourceMeta(
                    source_id=str(data.get("source_id") or "file_import"),
                    source_kind=str(data.get("source_kind") or SourceKind.FILE_IMPORT.value),
                    device_name=str(data.get("device_name") or ""),
                    recorded_at=(
                        float(data["recorded_at"])
                        if data.get("recorded_at") is not None
                        else parse_recorded_timestamp(audio_path)
                    ),
                )
        except (OSError, ValueError, TypeError):
            pass
    return infer_source_meta(audio_path)
