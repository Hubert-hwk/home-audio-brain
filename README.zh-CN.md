<div align="center">

<img src="assets/logo.svg" alt="Home Audio Brain Logo" width="84" />

# Home Audio Brain

**给你的 Claude Code / Cursor / Pi 装上「现实世界的耳朵与长期记忆」——100% 本地、零订阅、不绑死硬件。**

[![GitHub Stars](https://img.shields.io/github/stars/Hubert-hwk/home-audio-brain?style=flat-square&color=b85d43)](https://github.com/Hubert-hwk/home-audio-brain/stargazers)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![Tests](https://img.shields.io/badge/Tests-185%20passed-2ea44f.svg?style=flat-square)](#测试与架构文档)
[![Local-First](https://img.shields.io/badge/Privacy-100%25%20Local--First-5c7566.svg?style=flat-square)](#隐私与数据主权)
[![Live Demo](https://img.shields.io/badge/在线体验-Cloud%20Run%20Demo-b85d43.svg?style=flat-square)](https://home-audio-brain-demo-qyr4rkyd4q-de.a.run.app)

**[English](README.md)** · **[简体中文](README.zh-CN.md)** · **[日本語](README.ja.md)**

<p>
  <a href="#-实机效果一览">实机效果</a> •
  <a href="#-顿悟时刻-aha-moment">使用场景</a> •
  <a href="#-为什么选-home-audio-brain">横向对比</a> •
  <a href="#-快速开始">快速开始</a> •
  <a href="#-一键接入任意-ai-agent">接入 Agent</a>
</p>

</div>

---

## 🎬 实机效果一览

> **[立即在线体验只读 Demo 沙盒 →](https://home-audio-brain-demo-qyr4rkyd4q-de.a.run.app)** *（免登录、纯合成示例数据、支持点句听原声与三语切换）*  
> 借鉴 Craft / Day One 的**极简暖纸风《每日语音日记》**（浅色模式），叠加**周度复盘、语音情绪光谱与承诺拖延雷达**（深色模式）——纯标准库本地运行，零前端构建依赖，原生支持**中 / 英 / 日三语无刷新切换**与**手机端侧滑抽屉导航**。

<p align="center">
  <img src="assets/demo-light.png" alt="Home Audio Brain — 浅色模式电子日记与月度日历看板" width="100%" />
</p>

<p align="center">
  <img src="assets/demo-dark-people.png" alt="Home Audio Brain — 深色模式人物档案与待闭环口头承诺" width="100%" />
</p>

---

## ⚡ 顿悟时刻（Aha Moment）

最好的灵感、口头约定和真诚交流，从来不发生在文档编辑器里——它们发生在**散步、吃火锅、通勤和线上会议**时。

用 **Home Audio Brain**，出门别上一颗 11g 录音麦（或在电脑前开会议双轨模式），完全不用操心。第二天你在 **Claude Code / Cursor / Codex / Antigravity / Pi** 里写代码时，随口问一句：

```text
你：   「上周五和老王吃火锅时，我答应他发什么来着？」

Agent：→ 自动调用 list_open_commitments(person="老王")
       → 自动调用 search_voice_memory(query="上周五和老王")

Agent：「12 月 16 日 12:20（和老王吃重庆火锅），你答应下周三（2026-12-23）前
        把接口报价单和架构图发给他。当前状态：未闭环。要我现在帮你起草邮件吗？」
```

不用手动记笔记，不用按月给商业硬件交订阅费，隐私原声永远留在你自己的硬盘里。

---

## 🥊 为什么选 Home Audio Brain？

| 维度 | **Home Audio Brain** | 商业 AI 录音吊坠 *（Plaud / Limitless / Omi）* | 纯手机录音 App |
| :--- | :---: | :---: | :---: |
| **订阅费用** | **¥0 永久开源（MIT）** | ¥140 – ¥210 / 月 | 免费 / 按量计费 |
| **收音音质与场景** | **32-bit float / 48kHz** *（DJI Mic）* + **PC 会议双轨** | 蓝牙低码率压缩 | 仅手机麦克风 |
| **AI Agent 原生记忆** | **MCP 7 大工具 + CLI `--json` + `SKILL.md`** | 数据锁在厂商 App 内 | 仅单向 Webhook 推送 |
| **电脑线上会议** | **WASAPI 双轨 `[我]` + `[对方]`** & 自动防外放污染 | 非桌面场景 | 外放回声 / 易被抢麦 |
| **认人与声纹进化** | **看板点击一键认人 + `--merge` 增量融合** | 云端托管 / 受限 | 仅手机端局部生效 |
| **数据主权与隐私** | **纯 Markdown + 单文件 SQLite + 一键级联抹除** | 依赖厂商云端 | 手机沙盒内 |

---

## 🔥 五大核心能力

1. **多源采集，自动拼入同一条人生时间轴**
   - **随身主力**：深度适配 **DJI Mic Mini 2S**（识别 `TX_MIC*` / `DJI*` 无卷标目录，MD5 去重、可选机械硬盘冷归档 + 100% 校验后清理）。
   - **桌面办公**：内置纯 Python 流式 `SpeechSegmenter`（**1 秒环形前滚 PreRoll + 5 分钟 1 秒重叠硬切**）；`solo` 模式自动过滤刷视频/听歌外放，`meeting` 模式双线程并发混录麦克风与 Windows WASAPI 系统回采。
   - **手机轻量补位**：内置 `POST /api/upload` 适配 **iOS 快捷指令 / 局域网网页一键上传** + Syncthing 目录同步，免装重型手机 App。
2. **口头承诺闭环 + 人物关系档案（People Graph）**
   - 自动抽取「谁答应了谁什么事 + 按录音真实日期解析的截止日」，点击人物即见历次对话脉络与未完成约定，并直接开放给外部 AI Agent。
3. **多姿态声纹进化、环境广播一键折叠 + 个人热词表**
   - 点击原文 `[UNKNOWN]` 或在「发现常客」中一键认人，自动维护**多姿态声纹子原型**（`K <= 3`，自动适应安静室内、餐厅聚餐、远讲等不同声学环境，不被单质心均值稀释）；亦可将通勤地铁报站、背景播音一键标记为**环境音屏蔽**（原文连续片段自动折叠、不入人物图谱/情绪统计/AI 上下文包，随时可无损解除恢复）。
   - 通过 Web 看板「个人热词」或 CLI 配置专有名词表，支持单遍幂等同音纠偏、对话原文行快捷 `+ 热词` 以及 `hotwords apply-history` 预览/一键回刷历史记忆、承诺与 Markdown 日记。
4. **确定性查询解析 + 单文件混合语义检索**
   - 先用确定性代码解析「上周五」「最近 3 天」「和老王」等条件，再在单文件 `memory.db` 内融合 **FTS5 中文 trigram + 本地语义向量（BGE / Ollama / OpenAI）+ RRF 排序**；内置可插拔 `MemorySource` 契约。
5. **隐私前置 + 多渠道定时简报**
   - 命中 `PRIVATE_KEYWORDS` 强制走本地 **Ollama**；每晚定时合成《每日语音日记》与未闭环承诺推送到 **飞书 / 企业微信 / Telegram / Bark / 通用 Webhook**，自动脱敏原文并屏蔽私密记忆与私密承诺。

<details>
<summary><b>📄 展开查看真实产出样例（Obsidian 每日语音日记 + MCP 返回 JSON）</b></summary>

```markdown
---
type: daily-journal
date: 2026-12-16
episode_count: 3
total_duration_sec: 3665.0
---
# 2026-12-16 语音日记

## 今日概览
早上散步把语音第二大脑的「承诺闭环」想透了，中午和老王吃火锅聊完开源路线，下午开线上架构同步会定了发布节奏。

## 推进事项与待办承诺
- [ ] 下周三前把接口报价单和架构图发给老王 — 我 — 2026-12-23
- [ ] 本周五前在 GitHub 发布亮暗双色看板截图 — 我 — 2026-12-18
```

```json
{
  "tool": "list_open_commitments",
  "count": 1,
  "commitments": [
    {
      "id": 1,
      "owner": "我",
      "counterparty": "老王",
      "content": "下周三前把接口报价单和架构图发给老王",
      "due_date": "2026-12-23",
      "status": "open",
      "recorded_date": "2026-12-16"
    }
  ]
}
```

</details>

---

## 🚀 快速开始

### 方式一：30 秒零硬件交互式 Demo 沙盒（免录音笔 / 免 FFmpeg / 免 PyTorch / 免 API Key）

```bash
git clone https://github.com/Hubert-hwk/home-audio-brain.git
cd home-audio-brain
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1  |  Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
python -m core.cli demo --open   # 启动隔离交互沙盒 http://127.0.0.1:8766（退出自动清理）
pytest -q                        # 验证全部 185 个纯 CPU 单元测试
```

> Demo 沙盒运行在独立临时目录中（严禁且绝不触碰真实 `data/` 或 `models/`），内置中英双语示例记忆、可拖动播放的合成 WAV 原声（HTTP 206 Range 流）、2 个可「一键认人」的未知声纹簇、语音情绪光谱与承诺拖延雷达；如需持久化体验可加 `--keep-dir ./my-demo`。

### 方式二：完整本地 ASR + 桌面会议双轨收音

环境要求：**Python >= 3.11** 与 **FFmpeg**（Windows：`winget install Gyan.FFmpeg`；Ubuntu：`sudo apt install ffmpeg`）。

```bash
pip install -e ".[asr,desktop]"   # Linux USB 事件驱动可追加 ",linux"
cp .env.example .env
python -m core.cli doctor
```

<details>
<summary><b>🛠️ 日常高频命令速查</b></summary>

```bash
# 声纹注册、增量校准与秒级重标注（复用缓存的 192 维向量，跳过 ASR 重跑）
python -m core.cli register-voice ./my_voice.wav
python -m core.cli register-voice ./friend.wav --name 老王 --merge
python -m core.cli discover-speakers --days 14   # 聚类发现高频未命名熟人
python -m core.cli relabel --date today

# 多源采集：DJI USB / PC 独白防外放 / Windows WASAPI 会议双轨
python -m core.cli pull-usb --once --raw-archive D:\VoiceArchive\raw --delete-source
python -m core.cli listen --mode solo
python -m core.cli listen --mode meeting

# 热词词典、历史同音错字回刷、自然语言混合检索、承诺闭环与人物档案
python -m core.cli hotwords add 任务TODO表 --alias TODO表,图度表 --apply-history
python -m core.cli hotwords apply-history --apply   # 不加 --apply 为只读预览
python -m core.cli search "上周五和老王聊的方案" --json
python -m core.cli pack "老王" --format xml --max-tokens 2400   # 遵守 Token 预算且隔离私密记忆的 AI 上下文打包
python -m core.cli export --days 7 --redact --alias-speakers -o ./share.md   # 隐私脱敏导出（手机号/邮箱/证件/卡号/密钥 + 说话人匿名代号）
python -m core.cli commitments list --status open --json
python -m core.cli commitments done 12
python -m core.cli person 老王 --json

# 每日语音日记、外部 Agent 结构化回写（免独立 API Key）与定时推送
python -m core.cli daily --date today --push
python -m core.cli daily --schedule
python -m core.cli import-analysis ./analysis.json --dry-run --json
python -m core.cli mcp --allow-write   # 显式开启 MCP 写工具（默认只读）
python -m core.cli maintain            # 冷热分层清理预览（四重安全互锁，加 --apply 执行）
python -m core.cli digest --week current --save   # 周度复盘、语音情绪光谱与承诺拖延雷达
python -m core.cli backup -o ./brain.hab.enc --encrypt   # 一键加密快照备份（SQLite 热备 + AES-256-GCM）
python -m core.cli restore ./brain.hab.enc --dry-run     # SHA-256 校验与异机恢复预览

# Docker / HomeLab 一键部署（Worker + Web 看板，详见 docs/docker-guide.md 与 CHANGELOG.md）
docker compose up -d
docker compose --profile sync --profile schedule up -d
```

</details>

---

## 🤖 一键接入任意 AI Agent

```bash
python -m core.cli setup-agent claude-code
python -m core.cli setup-agent codex
python -m core.cli setup-agent cursor
python -m core.cli setup-agent antigravity
python -m core.cli setup-agent pi --install-skill   # 安装通用 SKILL.md 到 ~/.agents/skills/home-audio-brain/
```

| Agent 生态 | 接入方式 | 能力一览 |
| :--- | :--- | :--- |
| **Claude Code / Codex / Cursor / Antigravity** | **MCP Server**（`python -m core.cli mcp`） | 7 个原生工具：`search_voice_memory`、`get_day_memories`、`list_recent_memories`、`get_memory_stats`、`list_open_commitments`、`get_person_history`、`build_context_pack` |
| **Pi (`pi-coding-agent`) 等极简 Agent** | **CLI `--json` + `SKILL.md`** | 零插件、极低 Token 消耗（`search`、`day`、`pack`、`export`、`commitments`、`person`、`hotwords`、`status` 均支持 `--json`） |
| **iOS 快捷指令 / n8n / 手机浏览器** | **本地 REST API**（`localhost:8765`） | `/api/stats`、`/api/health`、`/api/calendar`、`/api/day/{date}`、`/api/search`、`/api/pack`、`/api/export`、`/api/commitments`、`/api/people`、`/api/upload` |

---

## 🏗️ 架构与目录速览

```text
home-audio-brain/
├── core/
│   ├── audio_source.py      # 统一 16kHz PCM 输入契约 + .meta.json 真实时间轴
│   ├── speech_segmenter.py  # 纯 Python 1s 前滚 + 5min 重叠硬切 + 外放抑制
│   ├── desktop_capture.py   # 桌面 solo 外放过滤 + 并发 WASAPI 会议双轨
│   ├── usb_auto_pull.py     # DJI Mic Mini 2S 自动拉取 + 冷归档 + 校验清理
│   ├── asr_diarize.py       # Silero VAD + SenseVoiceSmall + CAM++ 多人声纹
│   ├── hotwords.py          # 个人热词表确定性纠偏 + LLM 精校上下文
│   ├── query_parser.py      # 确定性自然语言时间/人物/场景解析器
│   ├── memory.py            # 单文件 SQLite（FTS5 + 本地向量 + 承诺/人物图谱）
│   ├── memory_sources.py    # 可插拔多源记忆契约（MemorySource）
│   ├── context_pack.py      # 遵守 Token 预算且隔离私密记忆的上下文打包器（Markdown / XML / JSON）
│   ├── exporter.py          # 隐私脱敏导出器（确定性 PII / 说话人代号脱敏，支持 Markdown / JSONL / TXT）
│   ├── mcp_server.py        # 零依赖 stdio MCP Server（7 只读 + 3 可选写工具）
│   ├── web_server.py        # 零依赖 REST API + 局域网上传 + WEB_AUTH_TOKEN + 健康诊断
│   ├── web_ui.html          # 暖纸风电子日记、承诺闭环、人物档案、一键认人
│   └── notifier.py          # 隐私脱敏定时推送（飞书 / 企微 / Telegram / Bark / Webhook）
├── docs/                    # 架构决策、路线图、手机轻量补位指南
├── skills/                  # 跨 Agent 通用 SKILL.md
└── tests/                   # 185 个纯 CPU 单元与端到端测试
```

---

## 🔒 隐私与数据主权

- **100% 本地优先**：`.env`、`data/`、`models/`、`*.db`、`*.npy` 与全部音频默认在 `.gitignore` 中隔离。
- **私密离线路由与脱敏推送**：命中 `PRIVATE_KEYWORDS` 强制走本地 **Ollama**；每日推送自动屏蔽私密记忆与私密承诺。
- **级联彻底隐私抹除**：`DELETE /api/memory/{id}` 同步清除 `memory.db`、`tasks.db` 转写原文、Markdown、归档音频与伴随元数据并写审计日志；局域网暴露时可配 `WEB_AUTH_TOKEN` 保护全部写接口。

## 🧪 测试与架构文档

设计决策见 [`docs/decisions.md`](docs/decisions.md)，路线图见 [`docs/roadmap.md`](docs/roadmap.md)，手机补位配置见 [`docs/mobile-sync-guide.md`](docs/mobile-sync-guide.md)。

```bash
pytest -q             # 运行全部 185 个纯 CPU 单元测试（约 22 秒）
pytest --cov=core -q
```

---

## 🌟 Star History

如果 **Home Audio Brain** 帮你的 AI Agent 拥有了现实世界的长期记忆、或者帮你省下了昂贵的商业录音硬件月费，欢迎点一颗 ⭐ 支持！

[![Star History Chart](https://api.star-history.com/svg?repos=Hubert-hwk/home-audio-brain&type=Date)](https://star-history.com/#Hubert-hwk/home-audio-brain&Date)

## 📄 开源协议

[MIT](LICENSE)
