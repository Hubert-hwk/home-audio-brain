"""模型懒加载与显存闲置回收管理.

职责：
1. 懒加载 VAD / ASR (SenseVoice) / 声纹 (CAM++) 模型，避免启动或纯预处理时占内存
2. 记录最近调用时间，闲置超时自动卸载并释放 CUDA 显存
3. 支持依赖注入自定义 factory，便于纯 CPU 单元测试无权重验证
"""

from __future__ import annotations

import gc
import logging
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

from core.settings import AsrConfig, resolve_device

logger = logging.getLogger(__name__)

ModelKind = Literal["vad", "asr", "speaker"]

# ModelScope 上 SenseVoiceSmall 的官方仓库名映射（.env 默认值兼容 HuggingFace 命名）
_MODELSCOPE_ALIASES: Final[dict[str, str]] = {
    "FunAudioLLM/SenseVoiceSmall": "iic/SenseVoiceSmall",
}


class ModelLoadError(RuntimeError):
    """模型加载或依赖缺失时抛出."""


@dataclass(slots=True)
class _LoadedEntry:
    """已加载模型条目."""

    model: Any
    backend: str
    last_used: float


def _prepare_cache_env(model_dir: Path | None) -> None:
    """把 ModelScope / Torch 缓存引导到项目 models/ 目录（未显式配置时）."""
    if model_dir is None:
        return
    model_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MODELSCOPE_CACHE", str(model_dir / "modelscope"))
    os.environ.setdefault("TORCH_HOME", str(model_dir / "torch"))


def _default_load_vad(device: str, model_dir: Path | None) -> tuple[Any, str]:
    """加载 VAD 模型：优先使用内置权重的 silero-vad，其次回退 FunASR fsmn-vad."""
    _prepare_cache_env(model_dir)
    try:
        from silero_vad import load_silero_vad  # type: ignore[import-not-found]

        logger.info("加载 Silero VAD（内置本地权重）")
        try:
            return load_silero_vad(), "silero"
        except (AttributeError, RuntimeError) as exc:
            logger.warning("Silero VAD TorchScript 加载失败（%s），尝试 ONNX 模式", exc)
            try:
                return load_silero_vad(onnx=True), "silero"
            except Exception as onnx_exc:  # noqa: BLE001 — 缺少 onnxruntime 时回退 FunASR fsmn-vad
                logger.warning("Silero VAD ONNX 回退失败（%s），将自动回退至 FunASR fsmn-vad", onnx_exc)
    except ImportError:
        pass

    try:
        from funasr import AutoModel  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ModelLoadError(
            "未安装 VAD 依赖。请运行：pip install -e \".[asr]\" 或 pip install silero-vad"
        ) from exc

    logger.info("加载 FunASR fsmn-vad（device=%s）", device)
    model = AutoModel(
        model="fsmn-vad",
        device=device,
        disable_update=True,
        disable_pbar=True,
    )
    return model, "funasr_fsmn"


def _default_load_asr(
    model_name: str, device: str, model_dir: Path | None
) -> tuple[Any, str]:
    """加载 SenseVoice / FunASR 语音识别模型."""
    _prepare_cache_env(model_dir)
    try:
        from funasr import AutoModel  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ModelLoadError(
            "未安装 ASR 依赖（funasr / torch）。请运行：pip install -e \".[asr]\""
        ) from exc

    resolved_name = _MODELSCOPE_ALIASES.get(model_name, model_name)
    logger.info("加载 ASR 模型：%s（device=%s）", resolved_name, device)
    try:
        model = AutoModel(
            model=resolved_name,
            device=device,
            disable_update=True,
            disable_pbar=True,
        )
    except Exception as exc:  # noqa: BLE001 — 统一包装下载/初始化失败
        if resolved_name != model_name:
            logger.warning("ModelScope 别名 %s 加载失败，尝试原名 %s", resolved_name, model_name)
            try:
                model = AutoModel(
                    model=model_name,
                    device=device,
                    disable_update=True,
                    disable_pbar=True,
                )
            except Exception as inner_exc:  # noqa: BLE001
                raise ModelLoadError(f"ASR 模型加载失败：{inner_exc}") from inner_exc
        else:
            raise ModelLoadError(f"ASR 模型加载失败：{exc}") from exc
    return model, "funasr"


def _default_load_speaker(device: str, model_dir: Path | None) -> tuple[Any, str]:
    """加载 CAM++ 声纹特征提取模型."""
    _prepare_cache_env(model_dir)
    try:
        from funasr import AutoModel  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ModelLoadError(
            "未安装声纹依赖（funasr / torch）。请运行：pip install -e \".[asr]\""
        ) from exc

    logger.info("加载 CAM++ 声纹模型（device=%s）", device)
    try:
        model = AutoModel(
            model="cam++",
            device=device,
            disable_update=True,
            disable_pbar=True,
        )
    except Exception as exc:  # noqa: BLE001
        raise ModelLoadError(f"CAM++ 声纹模型加载失败：{exc}") from exc
    return model, "funasr_campplus"


def _clear_cuda_cache() -> None:
    """若当前环境有 CUDA，主动释放空闲显存块."""
    try:
        import torch  # noqa: PLC0415

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


class ModelManager:
    """线程安全的模型生命周期管理器（懒加载 + 闲置卸载）."""

    def __init__(
        self,
        asr_config: AsrConfig,
        *,
        model_dir: Path | None = None,
        vad_factory: Callable[[str], tuple[Any, str]] | None = None,
        asr_factory: Callable[[str, str], tuple[Any, str]] | None = None,
        speaker_factory: Callable[[str], tuple[Any, str]] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._config = asr_config
        self._model_dir = model_dir
        self._device = resolve_device(asr_config.device)
        self._vad_factory = vad_factory
        self._asr_factory = asr_factory
        self._speaker_factory = speaker_factory
        self._clock = clock
        self._lock = threading.RLock()
        self._entries: dict[ModelKind, _LoadedEntry] = {}

    @property
    def device(self) -> str:
        """实际推理设备（cpu / cuda:0）."""
        return self._device

    @property
    def loaded_models(self) -> tuple[ModelKind, ...]:
        """当前常驻内存/显存中的模型列表."""
        with self._lock:
            return tuple(self._entries.keys())

    def get_vad(self) -> tuple[Any, str]:
        """获取 (vad_model, backend_name)."""
        return self._get_or_load("vad")

    def get_asr(self) -> tuple[Any, str]:
        """获取 (asr_model, backend_name)."""
        return self._get_or_load("asr")

    def get_speaker(self) -> tuple[Any, str]:
        """获取 (speaker_model, backend_name)."""
        return self._get_or_load("speaker")

    def _get_or_load(self, kind: ModelKind) -> tuple[Any, str]:
        with self._lock:
            entry = self._entries.get(kind)
            if entry is not None:
                entry.last_used = self._clock()
                return entry.model, entry.backend

            if kind == "vad":
                model, backend = (
                    self._vad_factory(self._device)
                    if self._vad_factory is not None
                    else _default_load_vad(self._device, self._model_dir)
                )
            elif kind == "asr":
                model, backend = (
                    self._asr_factory(self._config.asr_model, self._device)
                    if self._asr_factory is not None
                    else _default_load_asr(
                        self._config.asr_model, self._device, self._model_dir
                    )
                )
            elif kind == "speaker":
                model, backend = (
                    self._speaker_factory(self._device)
                    if self._speaker_factory is not None
                    else _default_load_speaker(self._device, self._model_dir)
                )
            else:
                raise ValueError(f"未知模型类型：{kind}")

            self._entries[kind] = _LoadedEntry(
                model=model, backend=backend, last_used=self._clock()
            )
            return model, backend

    def unload(self, kind: ModelKind | None = None) -> list[ModelKind]:
        """手动卸载指定模型或全部模型，并触发 GC 与显存回收."""
        with self._lock:
            if kind is not None:
                if kind not in self._entries:
                    return []
                del self._entries[kind]
                removed: list[ModelKind] = [kind]
            else:
                removed = list(self._entries.keys())
                self._entries.clear()

        if removed:
            gc.collect()
            if self._device.startswith("cuda"):
                _clear_cuda_cache()
            logger.info("已卸载模型：%s", ", ".join(removed))
        return removed

    def unload_if_idle(self) -> list[ModelKind]:
        """卸载超过 MODEL_IDLE_UNLOAD_SEC 未使用的模型."""
        timeout = self._config.model_idle_unload_sec
        if timeout <= 0:
            return []
        now = self._clock()
        expired: list[ModelKind] = []
        with self._lock:
            for kind, entry in list(self._entries.items()):
                if now - entry.last_used >= timeout:
                    del self._entries[kind]
                    expired.append(kind)
        if expired:
            gc.collect()
            if self._device.startswith("cuda"):
                _clear_cuda_cache()
            logger.info("闲置超时，已释放模型：%s", ", ".join(expired))
        return expired

    def __enter__(self) -> ModelManager:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.unload()
