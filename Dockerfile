# 多阶段构建：减小最终镜像体积
# 注意：基础镜像不预装 CUDA。若部署机有 NVIDIA 显卡，
# 把 FROM 改为 nvidia/cuda:12.1-runtime-ubuntu22.04 并在
# docker-compose 里声明 runtime: nvidia。
FROM python:3.11-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# 系统依赖：ffmpeg 是硬需求；libsndfile 供 soundfile 使用
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        libsndfile1 \
        tzdata \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 先装依赖以利用层缓存
COPY pyproject.toml README.md ./
COPY requirements.txt ./

# 安装核心 + ASR 依赖
# CPU 版 torch 体积远小于 CUDA 版，通过 extra-index 指定
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu \
        -e ".[asr]" 2>/dev/null || pip install . 

# 再复制业务代码（代码变更不会击穿依赖层）
COPY core ./core
COPY scripts ./scripts

# 非 root 运行
RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p /app/data /app/models \
    && chown -R appuser:appuser /app
USER appuser

# 健康检查：能读到配置即视为健康
HEALTHCHECK --interval=60s --timeout=10s --start-period=30s --retries=3 \
    CMD python -m core.cli doctor || exit 1

ENTRYPOINT ["python", "-m", "core.cli"]
CMD ["watch", "--with-worker"]
