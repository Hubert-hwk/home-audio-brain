# Home Audio Brain — 双目标生产镜像（lite / full）
#
# 构建方式：
#   完整版（默认，含 CPU 版 PyTorch + SenseVoice + CAM++ + 加密备份）：
#     docker build -t home-audio-brain:latest .
#   轻量版（~220MB，无 PyTorch，适合纯 Web 看板 / MCP / 备份 / 周报 / ARM64 NAS）：
#     docker build --target lite -t home-audio-brain:lite .
#
# 注：如需 NVIDIA GPU 推理，可将 base 镜像替换为 nvidia/cuda:12.1-runtime-ubuntu22.04
# 并在 docker-compose.yml 中开启 deploy.resources.reservations.devices。

FROM python:3.11-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MODELSCOPE_CACHE=/app/models/modelscope \
    HF_HOME=/app/models/hf \
    TORCH_HOME=/app/models/torch

# 系统依赖：ffmpeg（声学预处理/Opus归档/切片）、libsndfile1（soundfile）、tzdata（时区）
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        libsndfile1 \
        tzdata \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 仅拷贝构建所需白名单文件（私有数据/密钥已由 .dockerignore 隔离）
COPY pyproject.toml README.md ./
COPY core ./core
COPY scripts ./scripts

# 非 root 运行用户（UID 1000，便于与宿主机/Syncthing 共享 ./data 与 ./models 挂载卷）
RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p /app/data /app/models/modelscope /app/models/hf /app/models/torch \
    && chown -R appuser:appuser /app

# ---------- 目标 1：lite 轻量镜像（无 torch/funasr，支持 amd64 + arm64）----------
FROM base AS lite

RUN pip install --no-cache-dir ".[crypto]"

USER appuser

HEALTHCHECK --interval=60s --timeout=10s --start-period=20s --retries=3 \
    CMD python -m core.cli --version || exit 1

ENTRYPOINT ["python", "-m", "core.cli"]
CMD ["web", "--host", "0.0.0.0", "--port", "8765"]

# ---------- 目标 2：full 完整推理镜像（默认，含 CPU 版 torch + SenseVoice + CAM++）----------
FROM base AS full

RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
        "torch>=2.2.0" \
    && pip install --no-cache-dir ".[asr,crypto]"

USER appuser

HEALTHCHECK --interval=60s --timeout=15s --start-period=30s --retries=3 \
    CMD python -m core.cli doctor || exit 1

ENTRYPOINT ["python", "-m", "core.cli"]
CMD ["watch", "--with-worker"]
