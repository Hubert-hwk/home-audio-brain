# Docker & HomeLab 部署指南

Home Audio Brain 提供开箱即用的双目标 Docker 镜像（`full` 完整本地推理 / `lite` 轻量看板与备份），支持 **N100 小主机、群晖/威联通 NAS、树莓派（ARM64 轻量版）及 Linux 服务器** 7×24 运行。

## 1. 一键启动（Worker + Web 看板）

```bash
git clone https://github.com/Hubert-hwk/home-audio-brain.git
cd home-audio-brain
cp .env.example .env   # 可选：填写 API Key 或 WEB_AUTH_TOKEN；不填也可离线运行

# 拉取预构建镜像或本地构建并后台启动
docker compose up -d
```

启动后访问 `http://127.0.0.1:8765/` 即可打开电子日记看板，查看日志：

```bash
docker compose logs -f audio-worker audio-web
```

> **安全提示**：`audio-web` 默认仅绑定 `127.0.0.1:8765`。如需在局域网或 Tailscale 访问，请在 `.env` 中配置强随机 `WEB_AUTH_TOKEN`（将同时保护写接口与 `/api/audio/{id}` 原声流），再以 `HAB_WEB_BIND=0.0.0.0 docker compose up -d` 启动。

## 2. 按需启用可选组件（Profiles）

```bash
# 启用每日定时汇总与推送
docker compose --profile schedule up -d

# 启用 Syncthing 接收手机录音静默同步
docker compose --profile sync up -d

# 启用本地 Ollama（私密内容全离线；请同步在 .env 设置 OLLAMA_BASE_URL=http://ollama:11434）
docker compose --profile local up -d
docker compose exec ollama ollama pull qwen2.5:7b
```

## 3. 模型缓存与卷挂载

镜像已显式将以下缓存路径固定到 `/app/models` 挂载卷，**重建或升级容器不会重复下载模型权重**：
- `MODELSCOPE_CACHE=/app/models/modelscope`
- `HF_HOME=/app/models/hf`
- `TORCH_HOME=/app/models/torch`

容器以非 root 用户 `appuser`（UID `1000`）运行；Linux 宿主机如遇权限问题，执行：

```bash
mkdir -p data models && sudo chown -R 1000:1000 data models
```

## 4. 版本升级与一键回滚

所有正式 Release 会自动推送至 GitHub Container Registry（GHCR）：
- 完整版（CPU `linux/amd64`）：`ghcr.io/hubert-hwk/home-audio-brain:v0.2.0` / `:latest`
- 轻量版（`linux/amd64` + `linux/arm64`，无 PyTorch）：`ghcr.io/hubert-hwk/home-audio-brain:v0.2.0-lite` / `:lite`

```bash
# 升级到指定版本
HAB_IMAGE=ghcr.io/hubert-hwk/home-audio-brain:v0.2.0 docker compose pull
HAB_IMAGE=ghcr.io/hubert-hwk/home-audio-brain:v0.2.0 docker compose up -d

# 升级前建议先打一份本地加密快照
docker compose exec audio-web python -m core.cli backup -o /app/data/pre-upgrade.hab.enc --encrypt
```
