# Home Audio Brain

**语音优先的个人全天候记忆与 AI 自动化分析管线（Ubuntu / Windows 双平台开源架构）**

> 人的信息输出方式，第一是思想，第二就是说话；靠打字和写日记的摩擦成本太高。
> 本项目用「**轻量物理录音硬件（如 DJI Mic Mini 2S） + 零商业订阅的自建开源后端**」，把你日常散步时的自言自语、与朋友吃饭聚会的闲聊、工作讨论乃至零碎生活片段，自动沉淀为**分场景 Markdown 笔记、每日语音日记、本地可检索记忆库**，并通过 **本地 MCP Server** 让电脑上所有 AI Agent 随时调用你的长期记忆。

---

## 核心特性

- **全量留存 + 智能场景分流**（[`core/scenes.py`](core/scenes.py)）：不丢弃任何日常声音，自动区分 4 类场景并用各自最合适的模板整理：
  - `monologue`（**独白闪念** → `vault/episodes/monologue/`）：散步/运动自言自语 → 核心想法、情绪状态、行动念头、一句话日记
  - `social`（**生活交流** → `vault/episodes/social/`）：朋友吃饭、出去玩、闲聊 → 场景氛围、有趣话题/推荐、人物细节、一句话日记
  - `meeting`（**深度讨论** → `vault/episodes/meeting/`）：工作/学习讨论 → 核心共识、承诺待办、关键事实、人脉信息
  - `ambient`（**零碎留档** → `vault/episodes/ambient/`）：短碎环境音/对话 → 极简留档，不强行编造待办，依然可全文搜索
- **口头打标（Voice Bookmarks）**：散步或聊天时随口说「记一下 / 灵感 / 待办 / 别忘了 / 重点是」，自动置顶高亮并写入记忆库。
- **多人声纹分离（CAM++ 三态判定）**（[`core/asr_diarize.py`](core/asr_diarize.py)）：支持注册本人 `[我]` 以及家人、朋友、同事（`models/voiceprints/<姓名>.npy`）；模糊区间标 `[UNKNOWN]` 拒绝硬猜误标。
- **每日语音日记自动合成**（[`core/memory.py`](core/memory.py)）：解决「不写日记」的痛点——一键把当天所有零散语音合成为《每日语音日记》（`vault/daily/YYYY-MM-DD.md`，含 Obsidian `[[双链]]` 溯源），支持 LLM 润色或无 Key 离线时间线。
- **本地全文检索 + 零依赖 MCP Server**（[`core/mcp_server.py`](core/mcp_server.py)）：基于 SQLite FTS5（`trigram` 中文分词 + 短词兜底），通过 `python -m core.cli mcp` 暴露标准 MCP 工具，让 Antigravity、Codex、Claude Code、Hermes 等本机 Agent 直接检索你的个人记忆。
- **隐私前置 + 跨平台工程化**：私密关键词命中强制路由本地 Ollama；FFmpeg 32-bit float 兼容与 24kHz Opus 归档；SQLite MD5 幂等去重与断点恢复；**Ubuntu & Windows 原生双平台适配**（含 `systemd` / `SIGTERM` 优雅退出与 `pyudev` / `psutil` USB 自动拉取）。

---

## 系统架构与数据流

```text
[采集端]
  ├── 路径 A（日常无感）：DJI Mic Mini 2S 发射器 32-bit float 内录 ──▶ USB 自动拉取（只拷不删 + MD5 去重）
  └── 路径 B（桌面/应急）：接收器 USB 声卡 / 手机录音 ──────────────▶ Syncthing 同步 / 手动放入
                                  │
                                  ▼
                          data/inbox/ (SSD 热区)
                                  │  watchdog + SQLite 状态机（MD5 幂等 + 崩溃恢复）
                                  ▼
[1] 声学预处理 (preprocessor.py)   ：85Hz 高通 → loudnorm 两遍 → 16kHz ASR WAV + 24kHz Opus 归档
                                  ▼
[2] 切片 + 识别 + 声纹 (asr_diarize.py)：Silero VAD (250ms padding) → SenseVoiceSmall → CAM++ 多人声纹
                                  ▼
[3] 场景分流与提炼 (scenes.py + summarizer.py)：4 场景自动路由 + 口头标记 + 双模隐私 LLM (云端 / Ollama)
                                  ▼
[4] 个人记忆沉淀 (memory.py + mcp_server.py)：
      ├── data/vault/episodes/<scene>/  ──▶ Obsidian / Logseq 长期可读 Markdown
      ├── data/vault/daily/YYYY-MM-DD.md ──▶ 每日语音日记（自动汇总当天片段）
      └── data/memory.db (SQLite FTS5)   ──▶ CLI search / 本地 MCP Server（供所有 Agent 召回）
```

---

## 快速开始（Ubuntu & Windows 双平台）

要求：**Python >= 3.11**、**FFmpeg**（含 `ffprobe`）。纯 CPU 即可高效运行（实测 SenseVoiceSmall + CAM++ 在普通 CPU 上约 15–20× 实时）；若有 NVIDIA GPU + CUDA 版 PyTorch 会自动启用 `cuda:0`。

### 方式 A：Ubuntu / Debian（22.04 / 24.04）

```bash
# 1. 安装系统依赖
sudo apt update && sudo apt install -y ffmpeg libsndfile1 python3-venv python3-pip

# 2. 克隆并创建虚拟环境
git clone https://github.com/Hubert-hwk/home-audio-brain.git
cd home-audio-brain
python3 -m venv .venv
source .venv/bin/activate

# 3. 安装核心 + ASR 推理 + Linux USB 事件监听依赖
pip install -e ".[asr,linux]"
# （国内网络建议加清华镜像：-i https://pypi.tuna.tsinghua.edu.cn/simple）

# 4. 复制配置并自检
cp .env.example .env
python -m core.cli doctor
```

### 方式 B：Windows 10 / 11（PowerShell）

```powershell
# 1. 安装 FFmpeg（安装后新开一个 PowerShell 窗口让 PATH 生效）
winget install --id Gyan.FFmpeg -e

# 2. 克隆并创建虚拟环境
git clone https://github.com/Hubert-hwk/home-audio-brain.git
cd home-audio-brain
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. 安装核心 + ASR 推理依赖
pip install -e ".[asr]"
# （国内网络建议加：-i https://pypi.tuna.tsinghua.edu.cn/simple）

# 4. 复制配置并自检
Copy-Item .env.example .env
python -m core.cli doctor
```

> 仅做开发/跑单元测试（不装 torch）：`pip install -e ".[dev]"` 即可运行全部 80 个纯 CPU 单元测试（`pytest -q`）。

---

## 日常使用与 CLI 命令速查

```bash
# 1. 环境、声纹库与记忆库自检
python -m core.cli doctor

# 2. 注册或增量校准本人与常用联系人声纹（各录 15-30 秒安静干声即可）
python -m core.cli register-voice ./my_voice_20s.wav
python -m core.cli register-voice ./friend_wang.m4a --name 老王
python -m core.cli register-voice ./new_clip.wav --name 老王 --merge  # 增量加权融合，越用越准

# 3. 处理单个音频文件
python -m core.cli process ./walk.wav --no-summary           # 免 API Key：测预处理 + 转写 + 声纹 + 入库
python -m core.cli process ./dinner.wav                      # 全链路：含分场景 AI 总结（需配置 .env）
python -m core.cli process ./note.wav --scene monologue      # 手动指定场景（auto/monologue/social/meeting/ambient）

# 4. 全自动常驻运行（监听 inbox + 后台 Worker 消费 + USB 自动拉取）
python -m core.cli watch --with-worker --with-usb

# 5. 检索个人语音记忆（支持中文关键词 / 场景 / 日期 / 说话人）
python -m core.cli search "灵感"
python -m core.cli search "火锅" --scene social --speaker 老王 --full

# 6. 生成《每日语音日记》（写入 data/vault/daily/YYYY-MM-DD.md）
python -m core.cli daily                      # 使用 LLM 润色合成（含私密片段自动强制本地 Ollama）
python -m core.cli daily --no-llm             # 离线版：按时间线 + 口头标记生成
python -m core.cli daily --date 2026-12-08    # 指定日期

# 7. 启动本地电子日记日历 Web 看板与 REST API（浏览器查看日历卡片、当日记忆与全文搜索）
python -m core.cli web --open                 # 默认 http://127.0.0.1:8765

# 8. 可选：启用本地语义向量混合检索（单文件 SQLite，搜“换工作”可召回“离职”）
python -m core.cli reindex-vectors --provider local --model BAAI/bge-small-zh-v1.5

# 9. 其他辅助命令
python -m core.cli scan                       # 手动扫描一次 inbox 入队
python -m core.cli worker --once              # 消费完当前所有 PENDING 任务后退出
python -m core.cli pull-usb --once                                               # 手动拉取一次（只拷不删）
python -m core.cli pull-usb --once --raw-archive D:\VoiceArchive\raw --delete-source  # 无损冷归档 + MD5校验后释放录音笔空间
python -m core.cli status                     # 查看任务状态统计
```

---

## 接入本机所有 AI Agent（三栖协议：MCP + CLI `--json` + `SKILL.md`）

无论你使用 **Claude Code、Codex CLI、Cursor、Antigravity** 还是极简 Bash 风格的 **Pi (`pi-coding-agent`)**，都无需被任何单一生态锁死：

```bash
# 一键生成任意 Agent 的本机配置（自动填入当前 Python 与项目路径）
python -m core.cli setup-agent all
python -m core.cli setup-agent claude-code
python -m core.cli setup-agent codex
python -m core.cli setup-agent pi --install-skill   # 安装通用 SKILL.md 到 ~/.agents/skills/home-audio-brain/

# Pi / 极简 Shell Agent 直接零插件调用机器可读 JSON：
python -m core.cli search "实验室" --json
python -m core.cli day 2026-12-11 --json
python -m core.cli status --json
```

同时内置零外部依赖的标准 stdio MCP Server，暴露 4 个只读工具：
- `search_voice_memory`（按关键词、场景、日期、说话人全文检索）
- `get_day_memories`（拉取某一天的完整语音时间线与原文）
- `list_recent_memories`（浏览最近记录）
- `get_memory_stats`（查看累计记忆条数、总时长与场景分布）

在支持 MCP 的客户端（Antigravity、Claude Code、Codex、Cursor 等）中加入如下配置即可让 Agent 随时检索你的个人记忆：

**Windows 示例**：
```json
{
  "mcpServers": {
    "home-audio-brain": {
      "command": "C:/path/to/home-audio-brain/.venv/Scripts/python.exe",
      "args": ["-m", "core.cli", "mcp"]
    }
  }
}
```

**Ubuntu 示例**：
```json
{
  "mcpServers": {
    "home-audio-brain": {
      "command": "/path/to/home-audio-brain/.venv/bin/python",
      "args": ["-m", "core.cli", "mcp"]
    }
  }
}
```

---

## 常驻部署指南

### 1. Ubuntu `systemd` 常驻服务（推荐用于 N100/N305 小主机或 Ubuntu 服务器）

创建 `/etc/systemd/system/home-audio-brain.service`（已原生支持 `SIGTERM` 优雅退出与 `PROCESSING` 崩溃恢复）：

```ini
[Unit]
Description=Home Audio Brain - Personal Voice Memory Pipeline
After=network.target

[Service]
Type=simple
User=youruser
WorkingDirectory=/home/youruser/home-audio-brain
ExecStart=/home/youruser/home-audio-brain/.venv/bin/python -m core.cli watch --with-worker --with-usb
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
```

启用服务与每日 22:30 自动生成语音日记（crontab）：
```bash
sudo systemctl daemon-reload && sudo systemctl enable --now home-audio-brain
# crontab -e 加入：
30 22 * * * /home/youruser/home-audio-brain/.venv/bin/python -m core.cli daily >> /home/youruser/home-audio-brain/data/daily.log 2>&1
```

### 2. Docker Compose 一键编排

```bash
cp .env.example .env
docker compose up -d                                # 仅主处理引擎（watch --with-worker）
docker compose --profile sync --profile local up -d # 同时启用 Syncthing 手机同步 + 本地 Ollama
```

### 3. Windows 日常自启

使用 Windows「任务计划程序」在用户登录时运行 `.venv\Scripts\python.exe -m core.cli watch --with-worker --with-usb`，并在每晚 22:30 定时运行 `python -m core.cli daily`。

---

## 硬件建议（以 DJI Mic Mini 2S 为例）

- **外出/全天候佩戴**：单独佩戴 TX 发射器并开启机内录音（约 11g 极轻、14.5GB 内置存储、循环覆盖）。
- **DJI Mimo 推荐设置**：
  - 开启 **32-bit float 内录**（防止近讲爆音、远讲听不清）。
  - **关闭内录密码保护**（否则插电脑 U 盘模式被锁，无法自动拉取）。
  - **关闭硬件强降噪**（强降噪易吞掉远端对话人声，交由后端 `highpass + loudnorm` 统一处理对 ASR 更友好）。
- **声纹校准**：设备到货后，建议用实际夹在衣领上的发射器重录 15–30 秒干声重新运行 `register-voice`，避免跨麦克风声纹漂移。
- **零丢数据同步**：`pull-usb` 采用「**只拷不删 + `.part` 原子重命名 + MD5 幂等跳过**」，绝不擅自删除发射器原文件。

---

## 项目结构

```text
home-audio-brain/
├── core/
│   ├── settings.py        # .env 配置集中加载与强校验（全 pathlib 跨平台）
│   ├── state.py           # SQLite 任务状态机（MD5 幂等、原子领取、卡死恢复）
│   ├── preprocessor.py    # FFmpeg 预处理（85Hz 高通 + 两遍 loudnorm + 24kHz Opus 归档）
│   ├── audio_utils.py     # VAD 切片、250ms padding 保护、重叠合并、超长等分
│   ├── model_manager.py   # 模型懒加载与显存闲置回收
│   ├── asr_diarize.py     # Silero VAD + SenseVoiceSmall + CAM++ 多人声纹三态分离
│   ├── scenes.py          # 4 场景自动分流、口头打标提取与分场景 Prompt
│   ├── summarizer.py      # 双模隐私 LLM 路由 + Map-Reduce + Markdown 生成
│   ├── memory.py          # SQLite FTS5 中文记忆索引 + 每日语音日记生成
│   ├── pipeline.py        # 端到端编排与 AudioWorker 调度器
│   ├── watcher.py         # inbox 目录监听（watchdog + 轮询兜底 + 稳定性检测）
│   ├── usb_auto_pull.py   # USB 自动拉取（Windows psutil/Win32 + Ubuntu pyudev/by-label）
│   ├── mcp_server.py      # 零依赖本地 stdio MCP Server
│   └── cli.py             # 统一 CLI 入口（audio-brain）
├── scripts/
│   └── register_voiceprint.py  # 独立声纹注册脚本
├── tests/                 # 68 个纯 CPU 单元测试（无需下载模型或 GPU）
├── docs/                  # 架构决策记录（ADR）与路线图
├── Dockerfile & docker-compose.yml
├── .env.example
└── pyproject.toml
```

---

## 技术决策与测试

关键设计取舍（如 `loudnorm` 替代 `dynaudnorm`、32-bit float 显式解码、三态声纹判定、VAD 250ms padding 等）均记录在 [`docs/decisions.md`](docs/decisions.md)。

```bash
pytest -q             # 运行全部 68 个单元测试
pytest --cov=core -q  # 查看测试覆盖率
```

---

## 隐私与合规说明

- 录音涉及他人对话，请遵守当地法律法规（中国为「一方同意」原则，但仍建议尊重他人知情权）。
- 默认策略：`PRIVATE_KEYWORDS` 命中即强制走本地 Ollama，数据不出本机；每日日记只要当天包含任意私密片段也会自动强制走本地模型。
- `.env`、`data/`、`models/`、`*.db`、`*.npy` 及所有音频文件均在 `.gitignore` 中，绝不会意外提交到 Git。

## License

MIT
