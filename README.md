<div align="center">

# 🎙️ Home Audio Brain

**Turn your everyday spoken thoughts and conversations into a private, searchable, AI-ready Second Brain.**

*Always-on wearable audio capture · Local ASR & Multi-Speaker Voiceprints · Editorial Calendar Diary UI · Hybrid Semantic Search · Universal Multi-Agent Memory (MCP + CLI JSON + Skill)*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg?logo=python&logoColor=white)](pyproject.toml)
[![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20Ubuntu%20%7C%20Docker-lightgrey.svg)](#quick-start)
[![Tests](https://img.shields.io/badge/Tests-80%20passed-2ea44f.svg)](#testing)
[![Zero Cloud Lock-in](https://img.shields.io/badge/Privacy-100%25%20Local--First-b85d43.svg)](#privacy--data-ownership)

**[English](README.md)** · **[简体中文](README.zh-CN.md)** · **[日本語](README.ja.md)**

</div>

---

## ✨ Why Home Audio Brain?

Typing notes and writing daily journals has too much friction — most of our best ideas, commitments, and life moments happen **while walking, commuting, or talking with friends**.

Commercial AI pendants lock your voice in proprietary clouds with monthly subscriptions and low-bitrate Bluetooth audio. **Home Audio Brain** gives you a better path:

- **High-fidelity hardware freedom**: Pair with an off-the-shelf 11g recorder like **DJI Mic Mini 2S** (32-bit float / 48kHz onboard recording) or any phone/mic.
- **Zero subscriptions, zero lock-in**: Runs 100% locally on CPU or GPU. Your memories live forever in plain **Markdown** + a single-file **SQLite** database.
- **Built for both Humans and Every AI Agent**: Browse your life in a calm **Electronic Diary Calendar Web UI**, or let **Claude Code, Codex CLI, Cursor, Antigravity, and Pi (`pi-coding-agent`)** recall your past conversations on demand.

---

## 🚀 Key Features

| Capability | What It Does |
| :--- | :--- |
| **📅 Editorial Diary Calendar UI** | Zero-dependency local Web dashboard (`python -m core.cli web`) inspired by Craft & Day One. Browse monthly calendar cards, daily voice journals, scene filters, people met, and clean script-style transcripts. |
| **🧠 Hybrid Semantic + Keyword Search** | Single-file SQLite (`memory.db`) combining **FTS5 trigram** (exact CJK/English matching) + **local semantic vectors** (`BAAI/bge-small-zh-v1.5`, Ollama, or OpenAI-compatible) fused via **RRF**. Search *"switch jobs"* and recall conversations about *"resignation"*. |
| **🤖 Universal Multi-Agent Memory** | Works seamlessly across **every** agent paradigm: **stdio MCP Server** (Claude Code, Codex, Cursor, Antigravity), **CLI `--json` + `SKILL.md`** (zero-plugin native fit for **Pi**), and **Local REST API** (`http://127.0.0.1:8765/api/*`). |
| **🗣️ Multi-Speaker Voiceprints (`CAM++`)** | Register yourself `[Me]` and frequent contacts (`--name`). Supports **incremental weighted calibration (`--merge`)** to prevent voiceprint drift over time, plus `IGNORED_SPEAKERS` to automatically filter out bus/subway announcements. |
| **🎯 Smart 4-Scene Routing & Bookmarks** | Automatically classifies recordings into `monologue` (ideas), `social` (hangouts), `meeting` (deep discussions), and `ambient` (light archive), while highlighting verbal bookmarks (*"remember this"*, *"todo"*, *"idea"*). |
| **💾 Safe Mic-to-HDD Archiving** | Native support for DJI Mic Mini 2S (`DJI*` & `TX_MIC*` folders). Atomic `.part` copy, MD5 deduplication, recording-date extraction from filenames, optional raw HDD cold archive, and **100% checksum-verified** mic cleanup (`--delete-source`). |
| **🔒 Privacy-First Dual-Mode LLM** | Sensitive keywords (`PRIVATE_KEYWORDS`) automatically force routing to local **Ollama** — private conversations never leave your machine. |

---

## 🏗️ Architecture

```text
[Capture]  DJI Mic Mini 2S (48kHz / 32-bit float) or Phone / Desktop Mic
                 │  USB Auto-Pull (TX_MIC* / DJI*, MD5 dedup, optional HDD cold archive)
                 ▼
[1] Preprocess   FFmpeg 85Hz highpass → EBU R128 loudnorm → 16kHz ASR WAV + 24kHz Opus
                 ▼
[2] Transcribe   Silero VAD (250ms padding) → SenseVoiceSmall → CAM++ Voiceprints (+ --merge)
                 ▼
[3] Structure    4-Scene Router + Voice Bookmarks + Dual-Mode Privacy LLM (Cloud / Ollama)
                 ▼
[4] Memory Hub   Single-file SQLite (FTS5 + Local Vectors) + Obsidian-ready Markdown Vault
                 ├── 📅 Editorial Web Diary & REST API  (http://127.0.0.1:8765)
                 ├── 🤖 MCP Server (stdio)              (Claude Code / Codex / Cursor / Antigravity)
                 ├── ⚡ CLI --json + SKILL.md           (Pi / Bash-first Agents)
                 └── 📖 Obsidian / Logseq Vault         (data/vault/daily/YYYY-MM-DD.md)
```

---

## ⚡ Quick Start

Requirements: **Python >= 3.11** and **FFmpeg** (`ffprobe` included). Runs smoothly on CPU; automatically uses CUDA GPU when available.

### Windows (PowerShell)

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

### Ubuntu / Debian (22.04 / 24.04)

```bash
sudo apt update && sudo apt install -y ffmpeg libsndfile1 python3-venv python3-pip
git clone https://github.com/Hubert-hwk/home-audio-brain.git
cd home-audio-brain
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[asr,linux]"
cp .env.example .env
python -m core.cli doctor
```

> Dev / CI without PyTorch: `pip install -e ".[dev]"` runs all **80 pure-CPU unit tests** (`pytest -q`).

---

## 🛠️ Daily Workflow

```bash
# 1. Register or incrementally calibrate voiceprints (15–30s clean speech)
python -m core.cli register-voice ./my_voice.wav
python -m core.cli register-voice ./alex.wav --name Alex
python -m core.cli register-voice ./alex_new.wav --name Alex --merge   # weighted merge

# 2. Pull recordings from DJI Mic Mini 2S (dedup + optional HDD raw archive & verified cleanup)
python -m core.cli pull-usb --once
python -m core.cli pull-usb --once --raw-archive D:/VoiceArchive/raw --delete-source

# 3. Process audio & generate Daily Voice Journal
python -m core.cli process ./walk.wav --no-summary      # offline ASR + voiceprint + index
python -m core.cli daily --date 2026-12-11              # synthesize daily journal

# 4. Launch the Editorial Calendar Diary Web UI + REST API
python -m core.cli web --open                           # http://127.0.0.1:8765

# 5. Optional: Enable local hybrid semantic search (FTS5 + BGE vectors)
python -m core.cli reindex-vectors --provider local --model BAAI/bge-small-zh-v1.5
python -m core.cli search "switch jobs" --json
```

---

## 🤖 Connect Any AI Agent (One Command)

Different people use different agents — **Home Audio Brain** adapts to all of them out of the box:

```bash
# Auto-generate ready-to-paste configs with your exact local Python & repo paths:
python -m core.cli setup-agent claude-code
python -m core.cli setup-agent codex
python -m core.cli setup-agent cursor
python -m core.cli setup-agent antigravity
python -m core.cli setup-agent pi --install-skill   # installs ~/.agents/skills/home-audio-brain/SKILL.md
```

| Agent | Integration Mode | Why It Fits |
| :--- | :--- | :--- |
| **Claude Code / Codex / Cursor / Antigravity** | **MCP Server** (`python -m core.cli mcp`) | 4 native read-only tools (`search_voice_memory`, `get_day_memories`, `list_recent_memories`, `get_memory_stats`) |
| **Pi (`pi-coding-agent`) & Shell Agents** | **CLI `--json` + `SKILL.md`** | Zero plugins, minimal token overhead (`search ... --json`, `day YYYY-MM-DD --json`, `status --json`) |
| **Apps / Shortcuts / n8n / Mobile** | **Local REST API** (`localhost:8765`) | `/api/stats`, `/api/calendar`, `/api/day/{date}`, `/api/search` |

---

## 🔒 Privacy & Data Ownership

- All `.env`, `data/`, `models/`, `*.db`, `*.npy`, and audio files are gitignored by default.
- Hits on `PRIVATE_KEYWORDS` automatically force local **Ollama** inference.
- Your entire memory archive lives in portable Markdown (`data/vault/`) + a single SQLite file (`data/memory.db`).

## 🧪 Testing

```bash
pytest -q             # Run all 80 pure-CPU unit tests
pytest --cov=core -q  # Check coverage
```

## 📄 License

[MIT](LICENSE)
