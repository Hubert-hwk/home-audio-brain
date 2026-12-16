<div align="center">

# 🎙️ Home Audio Brain

**把你每天随口说出的想法、对话与口头承诺，沉淀为私密、可检索、所有 AI Agent 都能直接行动的「个人语音第二大脑」。**

*多源无感采集（DJI 录音笔 / 桌面会议双轨 / 手机一键传）· 本地 ASR 与一键认人声纹进化 · 承诺闭环与人物档案 · 杂志风电子日记看板 · 混合语义检索 · 全 Agent 通用记忆层（MCP + CLI JSON + Skill）*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg?logo=python&logoColor=white)](pyproject.toml)
[![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20Ubuntu%20%7C%20Docker-lightgrey.svg)](#快速开始)
[![Tests](https://img.shields.io/badge/Tests-111%20passed-2ea44f.svg)](#测试与架构文档)
[![Zero Cloud Lock-in](https://img.shields.io/badge/Privacy-100%25%20Local--First-b85d43.svg)](#隐私与数据主权)

**[English](README.md)** · **[简体中文](README.zh-CN.md)** · **[日本語](README.ja.md)**

</div>

---

## ✨ 为什么做 Home Audio Brain？

人的信息输出方式，第一是思想，第二就是说话；靠打字和写日记的摩擦成本太高——我们最好的灵感、口头约定和珍贵的生活瞬间，大多发生在**散步、通勤、开线上会议、和朋友吃饭聊天**的时候。

商业 AI 录音吊坠普遍受限于蓝牙低码率、云端隐私隐患和按月付费。**Home Audio Brain** 提供了一条更自由的开源路径：

- **多源高保真硬件自由**：主力搭配 **DJI Mic Mini 2S**（11g 超轻、48kHz / 32-bit float 机内无损录制），桌面端支持 **PC 伴随收音（防外放污染）与 Windows WASAPI 线上会议双轨收音**，手机端免装重型 App 支持 **局域网/iOS 快捷指令一键上传** 与 Syncthing 同步。
- **从“能搜”升级到“能行动”**：自动沉淀**口头承诺待办（Commitments）**与**人物关系档案（People Graph）**，不仅人在 Web 看板里可勾选闭环，你的 **Claude Code、Codex、Cursor、Antigravity、Pi** 在写代码或处理日程时也能直接调用。
- **零商业订阅、永不锁死**：纯本地 CPU/GPU 即可运行，所有记忆以**纯 Markdown** + **单文件 SQLite** 永久保存在你自己的硬盘上，支持**一键彻底隐私抹除**。

---

## 🚀 核心特性

| 核心模块 | 能力说明 |
| :--- | :--- |
| **📅 电子日记日历 Web 看板** | 零外部依赖本地 Web 服务（`python -m core.cli web`），借鉴 Craft / Day One / Notion Calendar 极简暖纸排版：月度日历、当日语音日记、待办承诺视图、人物档案页、系统健康状态灯与一键隐私抹除。 |
| **✅ 口头承诺闭环 + 人物档案** | 自动从对话中提取「谁答应了谁什么事 + 截止时间」，按录音真实日期解析相对时间；点击人物即可回顾历次对话脉络、累计时长与未闭环约定，并通过 MCP / CLI 直接暴露给外部 Agent。 |
| **🗣️ 一键认人 + 声纹增量进化（CAM++）** | 在 Web 看板剧本原文里**点击 `[UNKNOWN]` 即可一键指定姓名并同步 `--merge` 增量融合声纹**（同时回填数据库、Markdown 与承诺关联）；支持 `IGNORED_SPEAKERS` 自动屏蔽公交/地铁报站。 |
| **🧠 确定性时间/人物解析 + 混合语义检索** | 先在代码中确定性拆解「上周五和老王聊的方案」「最近3天」等过滤条件，再在单文件 `memory.db` 中融合 **FTS5 中文 trigram** + **本地语义向量（BGE / Ollama / OpenAI）** + **RRF 融合排序**；预留可插拔 `MemorySource` 契约。 |
| **💻 桌面伴随收音 & 会议双轨模式** | 内置纯 Python 流式切段器（**1 秒环形前滚 PreRoll + 5 分钟 1 秒重叠硬切**）；`solo` 模式利用 WASAPI 自动过滤电脑刷视频/听歌外放，`meeting` 模式双线程并发混录麦克风 `[我]` 与系统回采 `[对方]`。 |
| **📱 局域网一键上传 + 手机轻量补位** | 内置 `POST /api/upload`（兼容网页表单、curl 与 iOS 快捷指令），`.part` 原子落盘 + MD5 去重自动入队；支持可选 `WEB_AUTH_TOKEN` 保护写接口（详见 [`docs/mobile-sync-guide.md`](docs/mobile-sync-guide.md)）。 |
| **🏷️ 个人热词表（Hotwords）+ 4 场景分流** | 配置个人专有名词/人名热词表（`hotwords.txt`）自动纠偏同音错字并注入 LLM 精校提示；自动区分 `monologue`、`social`、`meeting`、`ambient` 四类场景与口头标记。 |
| **🔔 定时每日简报 + 多渠道脱敏推送** | 每天固定时间（如 `22:30`）自动合成《每日语音日记》与未闭环承诺，推送到 **飞书 / 企业微信 / Telegram / Bark / 通用 Webhook**，自动剥离原文并屏蔽私密记忆与私密承诺。 |
| **🤖 跨 Agent 三栖适配层** | **stdio MCP Server**（6 个原生工具，适配 Claude Code / Codex / Cursor / Antigravity）、**CLI `--json` + `SKILL.md`**（零插件适配 **Pi**）、**本地 REST API**，内置 `setup-agent` 一键生成配置。 |

---

## 🏗️ 系统架构与数据流

```text
[多源采集]  DJI Mic Mini 2S (USB 自动拉取) | 桌面伴随/WASAPI 会议双轨 | 手机快捷上传/Syncthing
                 │  统一 AudioSource 契约 + .meta.json 真实时间轴 + 流式前滚切段 (PreRoll)
                 ▼
[1] 声学预处理   FFmpeg 85Hz 高通 → EBU R128 loudnorm → 16kHz ASR WAV + 24kHz Opus 归档
                 ▼
[2] 转写与声纹   Silero VAD → SenseVoiceSmall → 热词纠偏 (Hotwords) → CAM++ 多人声纹
                 ▼
[3] 认知与闭环   4 场景分流 + 口头标记 + 承诺抽取 (Commitments) + 双模隐私 LLM (云端 / Ollama)
                 ▼
[4] 个人记忆库   单文件 SQLite（FTS5 + 本地向量 + 承诺/人物图谱）+ Obsidian Markdown Vault
                 ├── 📅 暖纸风 Web 看板 & REST API （一键认人 / 健康诊断 / 隐私抹除 / 手机上传）
                 ├── 🤖 本地 MCP Server (stdio)    （6 大工具：检索 / 日记 / 承诺 / 人物档案）
                 ├── ⚡ CLI --json + SKILL.md      （Pi / 极简 Bash Agent 零插件调用）
                 └── 🔔 多渠道定时简报推送          （飞书 / 企微 / Telegram / Bark / Webhook）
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
pip install -e ".[asr]"              # 如需桌面实时收音/WASAPI 会议双轨：pip install -e ".[asr,desktop]"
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

> 仅开发或跑单测（免装 PyTorch）：`pip install -e ".[dev]"` 即可运行全部 **111 个纯 CPU 单元测试**（`pytest -q`）。

---

## 🛠️ 日常使用速查

```bash
# 1. 注册或增量校准声纹（也可在 Web 看板里点击说话人一键学习）
python -m core.cli register-voice ./my_voice.wav
python -m core.cli register-voice ./friend.wav --name 老王 --merge

# 2. 多源采集：DJI USB 拉取 / 桌面独白防外放 / 线上会议双轨
python -m core.cli pull-usb --once --raw-archive D:\VoiceArchive\raw --delete-source
python -m core.cli listen --mode solo                   # 桌面伴随收音（自动过滤电脑外放）
python -m core.cli listen --mode meeting                # Windows WASAPI 会议双轨收音

# 3. 个人热词表与自然语言检索（确定性拆解时间/人物/场景 + 混合语义召回）
python -m core.cli hotwords add 王建国 --alias 网建国,王见国
python -m core.cli search "上周五和老王聊的方案" --json

# 4. 承诺闭环与人物档案
python -m core.cli commitments list --status open --json
python -m core.cli commitments done 12
python -m core.cli person 老王 --json

# 5. 启动本地 Web 看板（含一键认人 / 手机上传 / 健康诊断 / 隐私抹除）
python -m core.cli web --open                           # http://127.0.0.1:8765

# 6. 每日语音日记生成与定时推送（飞书 / 企微 / Telegram / Bark / Webhook）
python -m core.cli daily --date today --push
python -m core.cli daily --schedule                     # 每天 22:30 自动汇总推送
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

| Agent 生态 | 推荐接入方式 | 能力一览 |
| :--- | :--- | :--- |
| **Claude Code / Codex / Cursor / Antigravity** | **MCP Server**（`python -m core.cli mcp`） | 6 个原生工具：`search_voice_memory`、`get_day_memories`、`list_recent_memories`、`get_memory_stats`、`list_open_commitments`、`get_person_history` |
| **Pi (`pi-coding-agent`) 等极简 Agent** | **CLI `--json` + `SKILL.md`** | 零插件、极低 Token 消耗（`search`、`day`、`commitments`、`person`、`hotwords`、`status` 均支持 `--json`） |
| **手机快捷指令 / n8n / 其他软件** | **本地 REST API**（`localhost:8765`） | `/api/stats`、`/api/health`、`/api/calendar`、`/api/day/{date}`、`/api/search`、`/api/commitments`、`/api/people`、`/api/person/{name}`、`/api/upload` |

---

## 🔒 隐私与数据主权

- `.env`、`data/`、`models/`、`*.db`、`*.npy` 及所有音频文件均在 `.gitignore` 中，绝不会意外上传。
- 命中 `PRIVATE_KEYWORDS` 自动强制切换本地 **Ollama** 处理；每日推送自动屏蔽私密记忆与关联私密承诺。
- 支持 **一键彻底隐私抹除**（同步清理 `memory.db`、`tasks.db` 原文、Markdown、归档音频及伴随元数据并写审计日志）；局域网暴露时可配置 `WEB_AUTH_TOKEN` 保护全部写接口。
- 所有记忆永久沉淀为可读 Markdown（`data/vault/`）+ 单文件 SQLite（`data/memory.db`），随时一键带走。

## 🧪 测试与架构文档

设计决策详见 [`docs/decisions.md`](docs/decisions.md)，路线图详见 [`docs/roadmap.md`](docs/roadmap.md)，手机补位配置详见 [`docs/mobile-sync-guide.md`](docs/mobile-sync-guide.md)。

```bash
pytest -q             # 运行全部 111 个纯 CPU 单元测试
pytest --cov=core -q  # 查看测试覆盖率
```

## 📄 开源协议

[MIT](LICENSE)
