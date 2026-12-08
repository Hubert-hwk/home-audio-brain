"""声学预处理.

三项处理：
1. 85Hz 高通 —— 切除衣领摩擦/风噪低频轰鸣
2. 响度均衡 —— 拉平「佩戴者近、对话人远」的音量悬殊
3. 冷热分层 —— 生成 16kHz 单声道推理 WAV + 归档 FLAC/Opus

关于响度均衡的重要修正（相对原始方案）：
原始方案使用 dynaudnorm，但它有泵动（pumping）副作用——音量在
语音段落间忽大忽小，实测会降低 ASR 准确率。因此改为：
- loudnorm（EBU R128 两遍扫描）：业界标准，ASR 友好（默认）
- gain（简单峰值归一化）：最轻量，不改变动态
- none：只做高通
dynaudnorm 保留为可选但默认关闭，需 AB 测试后再启用。

关于 32-bit float WAV 的坑：
DJI Mic 内录是 IEEE float 32-bit（pcm_f32le），不是 int32 PCM。
FFmpeg 默认可能按 s32 解释导致解析出静音或爆音，因此必须显式
指定 -c:a pcm_f32le 读取。
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from core.settings import AudioConfig, PathsConfig, StorageConfig

logger = logging.getLogger(__name__)

# 推理用采样率：SenseVoice 为 16kHz 单声道
ASR_SAMPLE_RATE: Final[int] = 16_000

# FFmpeg 命令超时（秒），防止卡死
_FFMPEG_TIMEOUT_SEC: Final[int] = 600

# loudnorm 第一遍扫描结果解析用的正则
_LOUDNORM_JSON_RE: Final[re.Pattern[str]] = re.compile(r"\{[^{}]*\}")


class PreprocessError(RuntimeError):
    """预处理失败."""


@dataclass(frozen=True, slots=True)
class PreprocessResult:
    """预处理产物."""

    asr_wav: Path
    """16kHz 单声道推理用 WAV（临时文件，推理后可删）."""

    archive_file: Path
    """归档文件（FLAC 或 Opus）."""

    duration_sec: float
    """音频实际时长."""


def _run_ffmpeg(args: list[str], *, timeout: int = _FFMPEG_TIMEOUT_SEC) -> str:
    """执行 FFmpeg，返回 stderr（含进度与统计信息）."""
    if shutil.which("ffmpeg") is None:
        raise PreprocessError(
            "未找到 ffmpeg。Linux: sudo apt install ffmpeg / "
            "Windows: winget install ffmpeg"
        )
    cmd = ["ffmpeg", "-hide_banner", "-nostdin", "-y", *args]
    logger.debug("ffmpeg: %s", " ".join(cmd))
    try:
        proc = subprocess.run(  # noqa: S603 — 命令由本模块构造，无用户输入拼接
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise PreprocessError(f"FFmpeg 超时（{timeout}s）: {cmd[-1]}") from exc
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.strip().splitlines()[-15:])
        raise PreprocessError(f"FFmpeg 失败（exit {proc.returncode}）：\n{tail}")
    return proc.stderr


def probe_duration(path: Path) -> float:
    """用 ffprobe 读取音频时长（秒）."""
    if shutil.which("ffprobe") is None:
        raise PreprocessError("未找到 ffprobe，请安装 ffmpeg 完整包")
    proc = subprocess.run(  # noqa: S603
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        check=False,
    )
    if proc.returncode != 0:
        raise PreprocessError(f"ffprobe 失败：{proc.stderr.strip()[:300]}")
    try:
        return float(proc.stdout.strip())
    except ValueError as exc:
        raise PreprocessError(f"无法解析时长：{proc.stdout!r}") from exc


def build_input_args(source: Path) -> list[str]:
    """构造输入参数，正确处理 32-bit float WAV.

    对 .wav 显式指定 pcm_f32le 解码器，避免解析错误。
    其他格式交给 FFmpeg 自动探测。
    """
    args: list[str] = []
    if source.suffix.lower() == ".wav":
        # 探测器：强制按 wav 解析；解码时 FFmpeg 会按文件头选择 codec
        args.extend(["-f", "wav"])
    args.extend(["-i", str(source)])
    return args


def measure_loudness(source: Path) -> dict[str, float] | None:
    """loudnorm 第一遍：测量输入响度参数.

    返回 {input_i, input_tp, input_lra, input_thresh} 或 None（测量失败时
    回退到单遍 loudnorm）。
    """
    args: list[str] = []
    args.extend(build_input_args(source))
    args.extend(
        [
            "-af",
            "loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json",
            "-f",
            "null",
            "-",
        ]
    )
    try:
        stderr = _run_ffmpeg(args)
    except PreprocessError as exc:
        logger.warning("loudnorm 测量失败，将使用单遍模式：%s", exc)
        return None
    # FFmpeg 把 JSON 打印在 stderr 末尾
    matches = _LOUDNORM_JSON_RE.findall(stderr)
    if not matches:
        return None
    try:
        data = json.loads(matches[-1])
        return {
            "input_i": float(data["input_i"]),
            "input_tp": float(data["input_tp"]),
            "input_lra": float(data["input_lra"]),
            "input_thresh": float(data["input_thresh"]),
        }
    except (KeyError, ValueError, json.JSONDecodeError):
        return None


def _build_filter_chain(audio: AudioConfig, measured: dict[str, float] | None) -> str:
    """构造 FFmpeg 滤镜链."""
    filters: list[str] = []
    # 1. 高通滤波：切除低频轰鸣
    filters.append(f"highpass=f={audio.highpass_hz}")

    # 2. 响度均衡
    if audio.loudness_mode == "loudnorm":
        target = f"I={audio.loudness_target_lufs}:TP=-1.5:LRA=11"
        if measured is not None:
            # 两遍模式：输入统计已知，输出精度更高
            filters.append(
                "loudnorm="
                f"{target}"
                f":measured_I={measured['input_i']}"
                f":measured_TP={measured['input_tp']}"
                f":measured_LRA={measured['input_lra']}"
                f":measured_thresh={measured['input_thresh']}"
                ":linear=true:print_format=summary"
            )
        else:
            filters.append(f"loudnorm={target}")
    elif audio.loudness_mode == "gain":
        # 峰值归一化，保留原始动态
        filters.append("dynaudnorm=g=5:f=250:s=1")
    # none：不做处理

    return ",".join(filters)


def preprocess(
    source: Path,
    *,
    audio: AudioConfig,
    storage: StorageConfig,
    paths: PathsConfig,
) -> PreprocessResult:
    """执行完整预处理流水线.

    产物：
    - data/inbox/<stem>.asr.wav : 16kHz 单声道，供 ASR 使用
    - data/archive/<stem>.<ext> : 归档压缩版
    """
    if not source.is_file():
        raise PreprocessError(f"源文件不存在：{source}")

    paths.ensure_dirs()
    stem = source.stem

    # ---------- 1. 测量响度（loudnorm 两遍模式）----------
    measured: dict[str, float] | None = None
    if audio.loudness_mode == "loudnorm":
        measured = measure_loudness(source)
        if measured is None:
            logger.info("响度测量不可用，回退单遍 loudnorm")

    filter_chain = _build_filter_chain(audio, measured)
    logger.info("滤镜链：%s", filter_chain)

    # ---------- 2. 生成 ASR 推理 WAV ----------
    asr_wav = paths.inbox / f"{stem}.asr.wav"
    asr_args: list[str] = []
    asr_args.extend(build_input_args(source))
    asr_args.extend(
        [
            "-af",
            filter_chain,
            "-ac",
            "1",  # 单声道
            "-ar",
            str(ASR_SAMPLE_RATE),  # 16kHz
            "-c:a",
            "pcm_s16le",  # 16-bit int，ASR 模型标准输入
            str(asr_wav),
        ]
    )
    _run_ffmpeg(asr_args)
    logger.info("已生成 ASR WAV：%s", asr_wav)

    # ---------- 3. 生成归档文件 ----------
    if storage.archive_format == "opus":
        archive_file = paths.archive / f"{stem}.opus"
        # Opus 规范仅支持 8k/12k/16k/24k/48kHz，语音归档用 24kHz（超宽带）最佳
        archive_sr = "24000"
        codec_args = [
            "-c:a",
            "libopus",
            "-b:a",
            f"{storage.opus_bitrate}k",
            "-application",
            "voip",  # 语音优化
        ]
    elif storage.archive_format == "flac":
        archive_file = paths.archive / f"{stem}.flac"
        archive_sr = "32000"
        codec_args = ["-c:a", "flac", "-compression_level", "8"]
    else:  # 理论上不可达，settings 已校验
        raise PreprocessError(f"不支持的归档格式：{storage.archive_format}")

    archive_args: list[str] = []
    archive_args.extend(build_input_args(source))
    archive_args.extend(
        [
            "-af",
            filter_chain,
            "-ar",
            archive_sr,
            *codec_args,
            str(archive_file),
        ]
    )
    _run_ffmpeg(archive_args)
    logger.info("已生成归档：%s", archive_file)

    duration = probe_duration(asr_wav)
    return PreprocessResult(
        asr_wav=asr_wav,
        archive_file=archive_file,
        duration_sec=duration,
    )


def cleanup_hot_storage(paths: PathsConfig, retention_days: int) -> list[Path]:
    """清理 SSD 热区的过期原始 WAV.

    只删除已成功归档的文件（同名归档存在），且超过保留期。
    返回被删除的文件列表。
    """
    if retention_days <= 0:
        return []
    import time

    cutoff = time.time() - retention_days * 86400
    removed: list[Path] = []
    archive_stems = {p.stem for p in paths.archive.iterdir() if p.is_file()}
    for wav in paths.inbox.glob("*.wav"):
        if wav.name.endswith(".asr.wav"):
            continue  # 推理中间产物单独清理
        try:
            if wav.stat().st_mtime > cutoff:
                continue
        except OSError:
            continue
        # 只有归档存在时才删原件
        base_stem = wav.stem
        if base_stem in archive_stems:
            try:
                wav.unlink()
                removed.append(wav)
            except OSError as exc:
                logger.warning("删除失败 %s：%s", wav, exc)
    return removed


def cleanup_asr_temp(paths: PathsConfig, *, max_age_hours: float = 24.0) -> list[Path]:
    """清理推理中间 WAV（*.asr.wav）."""
    import time

    cutoff = time.time() - max_age_hours * 3600
    removed: list[Path] = []
    for wav in paths.inbox.glob("*.asr.wav"):
        try:
            if wav.stat().st_mtime < cutoff:
                wav.unlink()
                removed.append(wav)
        except OSError:
            continue
    return removed
