<div align="center">

# 🎙️ Home Audio Brain

**把你每天随口说出的想法、对话与生活片段，沉淀为私密、可检索、所有 AI Agent 都能调用的「个人语音第二大脑」。**

*随身硬件无感采集 · 本地 ASR 与多人声纹增量校准 · 杂志风电子日记看板 · 单文件混合语义检索 · 全 Agent 通用记忆层（MCP + CLI JSON + Skill）*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg?logo=python&logoColor=white)](pyproject.toml)
[![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20Ubuntu%20%7C%20Docker-lightgrey.svg)](#快速开始)
[![Tests](https://img.shields.io/badge/Tests-80%20passed-2ea44f.svg)](#测试与架构文档)
[![Zero Cloud Lock-in](https://img.shields.io/badge/Privacy-100%25%20Local--First-b85d43.svg)](#隐私与数据主权)

**[English](README.md)** · **[简体中文](README.zh-CN.md)** · **[日本語](README.ja.md)**

</div>

---

## ✨ 为什么做 Home Audio Brain？

人的信息输出方式，第一是思想，第二就是说话；靠打字和写日记的摩擦成本太高——我们最好的灵感、口头约定和珍贵的生活瞬间，大多发生在**散步、通勤、和朋友吃饭聊天**的时候。

商业 AI 录音吊坠普遍受限于蓝牙低码率、云端隐私隐患和按月付费。**Home Audio Brain** 提供了一条更自由的开源路径：

- **高保真硬件自由**：直接搭配 **DJI Mic Mini 2S**（11g 超轻、48kHz / 32-bit float 机内无损录制）或任意手机/桌面麦克风。
- **零商业订阅、永不锁死**：纯本地 CPU/GPU 即可运行，所有记忆以**纯 Markdown** + **单文件 SQLite** 永久保存在你自己的硬盘上。
- **人机双端皆好用**：人可以通过极简暖纸风 **电子日记日历 Web 看板** 回顾每一天；你的 **Claude Code、Codex、Cursor、Antigravity、Pi** 等任意 Agent 都能随时召回你的长期记忆。

---

## 🚀 核心特性

| 核心模块 | 能力说明 |
| :--- | :--- |
| **📅 电子日记日历 Web 看板** | 零外部依赖本地 Web 服务（`python -m core.cli web`），借鉴 Craft / Day One / Notion Calendar 极简暖纸排版：月度日历卡片、当日语音日记、场景视角、常遇人物筛选与剧本式对话原文展开。 |
| **🧠 单文件混合语义检索** | 在单个 `memory.db` 中融合 **FTS5 中文 trigram 精确检索** + **本地语义向量（BGE / Ollama / OpenAI）** + **RRF 融合排序**。就算忘了原词，搜「换工作」也能精准召回聊「离职」的对话。 |
| **🤖 跨 Agent 三栖适配层** | 彻底打破生态壁垒：**stdio MCP Server**（Claude Code / Codex / Cursor / Antigravity）、**CLI `--json` + 标准 `SKILL.md`**（零插件完美适配极简 **Pi**）、**本地 REST API**（`localhost:8765/api/*`），内置 `setup-agent` 一键生成配置。 |
| **🗣️ 多人声纹与增量校准（CAM++）** | 支持注册本人 `[我]` 及家人/朋友/同事；支持 **`--merge` 加权增量融合**（防长期声纹漂移，越用越准），并支持 `IGNORED_SPEAKERS` 自动屏蔽公交/地铁报站等环境广播。 |
| **🎯 4 场景自动分流 + 口头打标** | 自动区分 `monologue`（独白闪念）、`social`（生活交流）、`meeting`（深度讨论）、`ambient`（零碎留档）；识别「记一下 / 灵感 / 待办 / 别忘了」自动置顶高亮。 |
| **💾 录音笔无损归档与安全清理** | 深度适配 DJI Mic Mini 2S（识别 `TX_MIC*` 与 `DJI*` 无卷标目录），支持按文件名提取真实录制日期、MD5 幂等去重、机械硬盘无损冷归档，以及 **100% 校验通过后才释放录音笔空间**（`--delete-source`）。 |
| **🔒 隐私前置双模 LLM** | 命中 `PRIVATE_KEYWORDS` 强制路由本地 **Ollama**，私密对话绝不离开本机。 |

---

## 🏗️ 系统架构与数据流

```text
[采集端]  DJI Mic Mini 2S (48kHz / 32-bit float 内录) 或 手机/桌面录音
               │  USB 自动拉取（TX_MIC* / DJI*，MD5 去重，可选机械硬盘冷归档 + 校验后清理）
               ▼
[1] 声学预处理  FFmpeg 85Hz 高通 → EBU R128 loudnorm → 16kHz ASR WAV + 24kHz Opus 归档
               ▼
[2] 转写与声纹  Silero VAD (250ms padding) → SenseVoiceSmall → CAM++ 多人声纹（支持 --merge）
               ▼
[3] 场景与提炼  4 场景分流 + 口头标记提取 + 双模隐私 LLM（云端 / 本地 Ollama）
               ▼
[4] 个人记忆库  单文件 SQLite（FTS5 + 本地语义向量）+ Obsidian 兼容 Markdown Vault
               ├── 📅 电子日记 Web 看板 & REST API （http://127.0.0.1:8765）
               ├── 🤖 本地 MCP Server (stdio)       （Claude Code / Codex / Cursor / Antigravity）
               ├── ⚡ CLI --json + 通用 SKILL.md     （Pi / 极简 Bash Agent 零插件调用）
               └── 📖 Obsidian / Logseq 双链日记     （data/vault/daily/YYYY-MM-DD.md）
```

---

## ⚡ 快速开始

环境要求：**Python >= 3.11**、**FFmpeg**（含 `ffprobe`）。纯 CPU 即可运行，有 NVIDIA GPU 时自动启用 CUDA。

### Windows 10 / 11（PowerShell）

```powershell
winget install --id Gyan.FFmpeg -e
git clone https://github.com/Hubert-hwk/home-audio-brain.git
cd home-audio-brain
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[asr]"
Copy-Item .env.example .env
python -m core.cli doctor
```

### Ubuntu / Debian（22.04 / 24.04）

```bash
sudo apt update && sudo apt install -y ffmpeg libsndfile1 python3-venv python3-pip
git clone https://github.com/Hubert-hwk/home-audio-brain.git
cd home-audio-brain
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[asr,linux]"
cp .env.example .env
python -m core.cli doctor
```

> 仅开发或跑单测（免装 PyTorch）：`pip install -e ".[dev]"` 即可运行全部 **80 个纯 CPU 单元测试**（`pytest -q`）。

---

## 🛠️ 日常使用速查

```bash
# 1. 注册或增量校准声纹（15–30 秒干净单人声）
python -m core.cli register-voice ./my_voice.wav
python -m core.cli register-voice ./friend.wav --name 老王
python -m core.cli register-voice ./friend_new.wav --name 老王 --merge  # 增量加权融合，越用越准

# 2. 从 DJI Mic Mini 2S 拉取录音（MD5 去重 + 可选机械硬盘冷归档与校验后清理）
python -m core.cli pull-usb --once
python -m core.cli pull-usb --once --raw-archive D:\VoiceArchive\raw --delete-source

# 3. 处理音频并生成《每日语音日记》
python -m core.cli process ./walk.wav --no-summary      # 免 API Key：离线转写 + 声纹 + 入库
python -m core.cli daily --date 2026-12-11              # 合成当日语音日记

# 4. 启动本地电子日记日历 Web 看板与 REST API
python -m core.cli web --open                           # http://127.0.0.1:8765

# 5. 开启本地混合语义向量检索（单文件 SQLite）
python -m core.cli reindex-vectors --provider local --model BAAI/bge-small-zh-v1.5
python -m core.cli search "换工作" --json
```

---

## 🤖 一键接入任意 AI Agent

不同人、不同场景用的 Agent 不一样——**Home Audio Brain** 用一条命令帮你生成带本机真实路径的配置：

```bash
python -m core.cli setup-agent claude-code
python -m core.cli setup-agent codex
python -m core.cli setup-agent cursor
python -m core.cli setup-agent antigravity
python -m core.cli setup-agent pi --install-skill   # 安装通用 SKILL.md 到 ~/.agents/skills/home-audio-brain/
```

| Agent 生态 | 推荐接入方式 | 优势 |
| :--- | :--- | :--- |
| **Claude Code / Codex / Cursor / Antigravity** | **MCP Server**（`python -m core.cli mcp`） | 原生暴露 4 个只读工具（`search_voice_memory`、`get_day_memories`、`list_recent_memories`、`get_memory_stats`） |
| **Pi (`pi-coding-agent`) 等极简 Agent** | **CLI `--json` + `SKILL.md`** | 零插件、最省上下文 Token（`search ... --json`、`day YYYY-MM-DD --json`、`status --json`） |
| **手机快捷指令 / n8n / 其他软件** | **本地 REST API**（`localhost:8765`） | `/api/stats`、`/api/calendar`、`/api/day/{date}`、`/api/search` |

---

## 🔒 隐私与数据主权

- `.env`、`data/`、`models/`、`*.db`、`*.npy` 及所有音频文件均在 `.gitignore` 中，绝不会意外上传。
- 命中 `PRIVATE_KEYWORDS` 自动强制切换本地 **Ollama** 处理。
- 所有记忆永久沉淀为可读 Markdown（`data/vault/`）+ 单文件 SQLite（`data/memory.db`），随时一键带走。

## 🧪 测试与架构文档

设计决策详见 [`docs/decisions.md`](docs/decisions.md)，路线图详见 [`docs/roadmap.md`](docs/roadmap.md)。

```bash
pytest -q             # 运行全部 80 个纯 CPU 单元测试
pytest --cov=core -q  # 查看测试覆盖率
```

## 📄 开源协议

[MIT](LICENSE)
