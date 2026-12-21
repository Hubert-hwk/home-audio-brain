"""本地语义向量编码器（支持 HuggingFace 本地模型 / Ollama / OpenAI 兼容 / 关闭）.

用于为个人语音记忆库提供中英文语义检索能力（例如搜“换工作”可召回“离职/升职”对话），
向量以 float32 BLOB 存入单文件 SQLite（memory.db），零外部向量库依赖，全平台免编译。
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from urllib.request import ProxyHandler, Request, build_opener

import numpy as np

logger = logging.getLogger(__name__)


class EmbeddingError(RuntimeError):
    """语义向量计算失败."""


@dataclass(frozen=True, slots=True)
class EmbeddingConfig:
    """语义向量检索配置."""

    provider: str = "none"  # none | local | ollama | openai
    model: str = "BAAI/bge-small-zh-v1.5"
    ollama_base_url: str = "http://127.0.0.1:11434"
    openai_base_url: str = ""
    openai_api_key: str = ""
    min_score: float = 0.42


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        return arr
    return arr / norm


def vector_to_blob(vec: np.ndarray) -> bytes:
    """将归一化 float32 向量编码为 SQLite BLOB."""
    return _l2_normalize(vec).astype(np.float32, copy=False).tobytes()


def blob_to_vector(blob: bytes) -> np.ndarray:
    """从 SQLite BLOB 解码为 float32 一维数组."""
    return np.frombuffer(blob, dtype=np.float32).copy()


class LocalEmbedder:
    """懒加载语义向量编码器（支持单元测试注入 embed_fn）."""

    def __init__(
        self,
        config: EmbeddingConfig,
        *,
        embed_fn: Callable[[str], np.ndarray] | None = None,
    ) -> None:
        self._config = config
        self._embed_fn = embed_fn
        self._tokenizer: Any = None
        self._model: Any = None

    @property
    def enabled(self) -> bool:
        return self._embed_fn is not None or self._config.provider != "none"

    @property
    def model_name(self) -> str:
        return "custom" if self._embed_fn is not None else f"{self._config.provider}:{self._config.model}"

    def embed(self, text: str) -> np.ndarray:
        """将文本编码为 L2 归一化 float32 向量."""
        clean = text.strip()
        if not clean:
            raise EmbeddingError("待编码文本为空")
        if self._embed_fn is not None:
            return _l2_normalize(self._embed_fn(clean))

        provider = self._config.provider
        if provider == "none":
            raise EmbeddingError("语义向量检索未启用（EMBEDDING_PROVIDER=none）")
        if provider == "local":
            return self._embed_local_hf(clean)
        if provider == "ollama":
            return self._embed_ollama(clean)
        if provider == "openai":
            return self._embed_openai(clean)
        raise EmbeddingError(f"不支持的 EMBEDDING_PROVIDER：{provider}")

    def _embed_local_hf(self, text: str) -> np.ndarray:
        try:
            import torch  # noqa: PLC0415
            from transformers import AutoModel, AutoTokenizer  # noqa: PLC0415
        except ImportError as exc:
            raise EmbeddingError("本地向量模型需要安装 torch 与 transformers") from exc

        if self._model is None or self._tokenizer is None:
            logger.info("正在加载本地语义向量模型：%s", self._config.model)
            self._tokenizer = AutoTokenizer.from_pretrained(self._config.model)
            self._model = AutoModel.from_pretrained(self._config.model)
            self._model.eval()

        tokenizer = self._tokenizer
        model = self._model
        assert tokenizer is not None and model is not None
        inputs = tokenizer(
            text[:1024],
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        with torch.no_grad():
            outputs = model(**inputs)
            # BGE / BERT 标准：取 CLS 池化向量并做 L2 归一化
            cls_vec = outputs.last_hidden_state[:, 0].squeeze(0).cpu().numpy()
        return _l2_normalize(cls_vec)

    def _embed_ollama(self, text: str) -> np.ndarray:
        url = self._config.ollama_base_url.rstrip("/") + "/api/embeddings"
        payload = json.dumps({"model": self._config.model, "prompt": text[:2048]}).encode("utf-8")
        req = Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        opener = build_opener(ProxyHandler({}))
        try:
            with opener.open(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            raise EmbeddingError(f"Ollama 向量接口调用失败：{exc}") from exc
        emb = data.get("embedding")
        if not emb:
            raise EmbeddingError(f"Ollama 未返回有效 embedding：{data}")
        return _l2_normalize(np.asarray(emb, dtype=np.float32))

    def _embed_openai(self, text: str) -> np.ndarray:
        try:
            from openai import OpenAI  # noqa: PLC0415
        except ImportError as exc:
            raise EmbeddingError("OpenAI 向量接口需要安装 openai 包") from exc

        client = OpenAI(
            base_url=self._config.openai_base_url or None,
            api_key=self._config.openai_api_key or "none",
        )
        resp = client.embeddings.create(model=self._config.model, input=text[:2048])
        return _l2_normalize(np.asarray(resp.data[0].embedding, dtype=np.float32))
