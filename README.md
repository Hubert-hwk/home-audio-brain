<div align="center">

# 🎙️ Home Audio Brain

**Turn your everyday spoken thoughts, meetings, and verbal commitments into a private, searchable, actionable Second Brain for every AI Agent.**

*Multi-Source Capture (DJI Mic / Desktop Dual-Track Meeting / Phone Upload) · Local ASR & One-Click Voiceprint Learning · Commitments & People Graph · Editorial Diary UI · Hybrid Semantic Search · Universal Multi-Agent Memory (MCP + CLI JSON + Skill)*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg?logo=python&logoColor=white)](pyproject.toml)
[![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20Ubuntu%20%7C%20Docker-lightgrey.svg)](#quick-start)
[![Tests](https://img.shields.io/badge/Tests-111%20passed-2ea44f.svg)](#testing)
[![Zero Cloud Lock-in](https://img.shields.io/badge/Privacy-100%25%20Local--First-b85d43.svg)](#privacy--data-ownership)

**[English](README.md)** · **[简体中文](README.zh-CN.md)** · **[日本語](README.ja.md)**

</div>

---

## ✨ Why Home Audio Brain?

Typing notes and writing daily journals has too much friction — most of our best ideas, verbal commitments, and life moments happen **while walking, commuting, in online meetings, or talking with friends**.

Commercial AI pendants lock your voice in proprietary clouds with monthly subscriptions and low-bitrate Bluetooth audio. **Home Audio Brain** gives you a sovereign, open-source alternative:

- **Multi-source, high-fidelity capture freedom**: Pair with an 11g **DJI Mic Mini 2S** (32-bit float / 48kHz onboard recording), run **desktop companion capture** (solo anti-playback filter + Windows WASAPI dual-track online meeting recording), or send quick voice notes from your phone via **LAN / iOS Shortcuts upload** (`POST /api/upload`) or Syncthing.
- **From passive archive to actionable memory**: Automatically tracks **verbal commitments** (who promised what to whom, with resolved due dates) and builds a **People Graph** — directly callable by **Claude Code, Codex CLI, Cursor, Antigravity, and Pi (`pi-coding-agent`)**.
- **Zero subscriptions, zero lock-in**: Runs 100% locally on CPU or GPU. Memories live forever in plain **Markdown** + a single-file **SQLite** database, complete with **one-click cascading privacy wipe**.

---

## 🚀 Key Features

| Capability | What It Does |
| :--- | :--- |
| **📅 Editorial Diary Calendar UI** | Zero-dependency local Web dashboard (`python -m core.cli web`) inspired by Craft & Day One: monthly calendar, daily journals, **Commitments view**, **People Profile view**, live **system health indicator**, and **one-click privacy wipe**. |
| **✅ Actionable Commitments & People Graph** | Extracts verbal promises & action items from both LLM summaries and offline transcripts (resolving relative dates against recording date), aggregates per-person interaction timelines, and exposes them to Agents via MCP & CLI. |
| **🗣️ One-Click Web Speaker Enroll (`CAM++`)** | Click any `[UNKNOWN]` speaker badge in the Web transcript to assign a real name and **incrementally fuse their voiceprint (`--merge`)** while syncing SQLite, Markdown, and commitments; supports `IGNORED_SPEAKERS` for transit announcements. |
| **🧠 Deterministic NL Query Parser + Hybrid Search** | Deterministically parses relative dates (*"last Friday"*, *"past 3 days"*), speakers, and scenes in code before running single-file SQLite **FTS5 trigram + local semantic vectors (BGE / Ollama / OpenAI) + RRF**; extensible via the `MemorySource` protocol. |
| **💻 Desktop Companion & Dual-Track Meetings** | Pure-Python streaming `SpeechSegmenter` (**1s circular PreRoll + 5-min 1s-overlap hard cut**). `solo` mode suppresses computer speaker playback via WASAPI loopback; `meeting` mode concurrently captures mic `[Me]` + system loopback `[Remote]`. |
| **📱 LAN / iOS Shortcuts Upload** | Built-in `POST /api/upload` (multipart form & raw binary), atomic `.part` writes, MD5 dedup, and optional `WEB_AUTH_TOKEN` write-route protection (see [`docs/mobile-sync-guide.md`](docs/mobile-sync-guide.md)). |
| **🏷️ Personal Hotwords & 4-Scene Routing** | Maintain a custom `hotwords.txt` glossary for deterministic ASR typo correction + LLM context hints, paired with automatic `monologue` / `social` / `meeting` / `ambient` classification and verbal bookmarks. |
| **🔔 Scheduled Daily Digest Push** | Automatically generates and pushes your Daily Voice Journal + open commitments via **Feishu / WeCom / Telegram / Bark / Generic Webhook**, stripping raw transcripts and redacting private memories & private commitments. |
| **🤖 Universal Multi-Agent Memory** | **stdio MCP Server** (6 native tools for Claude Code, Codex, Cursor, Antigravity), **CLI `--json` + `SKILL.md`** (zero-plugin native fit for **Pi**), and **Local REST API** (`http://127.0.0.1:8765/api/*`). |

---

## 🏗️ Architecture

```text
[Capture]     DJI Mic Mini 2S (USB Auto-Pull) | Desktop Solo / WASAPI Dual-Track | Phone Upload / Syncthing
                   │  Unified AudioSource Contract + .meta.json Timeline + Streaming SpeechSegmenter (PreRoll)
                   ▼
[1] Preprocess     FFmpeg 85Hz highpass → EBU R128 loudnorm → 16kHz ASR WAV + 24kHz Opus
                   ▼
[2] Transcribe     Silero VAD → SenseVoiceSmall → Hotword Refinement → CAM++ Multi-Speaker Voiceprints
                   ▼
[3] Structure      4-Scene Router + Voice Bookmarks + Commitment Extractor + Dual-Mode Privacy LLM (Cloud / Ollama)
                   ▼
[4] Memory Hub     Single-file SQLite (FTS5 + Local Vectors + Commitments/People) + Obsidian Markdown Vault
                   ├── 📅 Editorial Web Diary & REST API  (One-Click Enroll / Health / Privacy Wipe / Upload)
                   ├── 🤖 MCP Server (stdio)              (6 Tools: Search / Day / Commitments / People)
                   ├── ⚡ CLI --json + SKILL.md           (Pi / Bash-first Agents)
                   └── 🔔 Scheduled Webhook Notifier      (Feishu / WeCom / Telegram / Bark / Webhook)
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
pip install -e ".[asr]"              # Optional desktop/WASAPI capture: pip install -e ".[asr,desktop]"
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

> Dev / CI without PyTorch: `pip install -e ".[dev]"` runs all **111 pure-CPU unit tests** (`pytest -q`).

---

## 🛠️ Daily Workflow

```bash
# 1. Register or incrementally calibrate voiceprints (or click any speaker directly in Web UI)
python -m core.cli register-voice ./my_voice.wav
python -m core.cli register-voice ./alex.wav --name Alex --merge

# 2. Multi-source capture: DJI USB pull / desktop solo / online dual-track meeting
python -m core.cli pull-usb --once --raw-archive D:/VoiceArchive/raw --delete-source
python -m core.cli listen --mode solo                   # PC mic with speaker-playback suppression
python -m core.cli listen --mode meeting                # Windows WASAPI dual-track meeting capture

# 3. Personal hotwords & deterministic natural-language hybrid search
python -m core.cli hotwords add Antigravity --alias anti-gravity
python -m core.cli search "last Friday architecture" --json

# 4. Track verbal commitments & inspect People Graph
python -m core.cli commitments list --status open --json
python -m core.cli commitments done 12
python -m core.cli person Alex --json

# 5. Launch the Editorial Web UI + REST API (speaker enroll / phone upload / health / wipe)
python -m core.cli web --open                           # http://127.0.0.1:8765

# 6. Synthesize & push Daily Voice Journal
python -m core.cli daily --date today --push
python -m core.cli daily --schedule                     # Auto-push daily at DAILY_SUMMARY_TIME
```

---

## 🤖 Connect Any AI Agent (One Command)

Different people use different agents — **Home Audio Brain** adapts to all of them out of the box:

```bash
python -m core.cli setup-agent claude-code
python -m core.cli setup-agent codex
python -m core.cli setup-agent cursor
python -m core.cli setup-agent antigravity
python -m core.cli setup-agent pi --install-skill   # installs ~/.agents/skills/home-audio-brain/SKILL.md
```

| Agent | Integration Mode | Capabilities |
| :--- | :--- | :--- |
| **Claude Code / Codex / Cursor / Antigravity** | **MCP Server** (`python -m core.cli mcp`) | 6 native tools: `search_voice_memory`, `get_day_memories`, `list_recent_memories`, `get_memory_stats`, `list_open_commitments`, `get_person_history` |
| **Pi (`pi-coding-agent`) & Shell Agents** | **CLI `--json` + `SKILL.md`** | Zero plugins, minimal token overhead (`search`, `day`, `commitments`, `person`, `hotwords`, `status` with `--json`) |
| **Apps / iOS Shortcuts / n8n / Mobile** | **Local REST API** (`localhost:8765`) | `/api/stats`, `/api/health`, `/api/calendar`, `/api/day/{date}`, `/api/search`, `/api/commitments`, `/api/people`, `/api/person/{name}`, `/api/upload` |

---

## 🔒 Privacy & Data Ownership

- All `.env`, `data/`, `models/`, `*.db`, `*.npy`, and audio files are gitignored by default.
- Hits on `PRIVATE_KEYWORDS` automatically force local **Ollama** inference; daily webhook pushes automatically redact private memories and private commitments.
- **One-click cascading privacy wipe** (`DELETE /api/memory/{id}`) removes SQLite indices, vectors, commitments, `tasks.db` transcripts, Markdown files, archived audio, and sidecar metadata with an audit trail. Set `WEB_AUTH_TOKEN` when exposing on LAN/Tailscale.
- Your entire memory archive lives in portable Markdown (`data/vault/`) + a single SQLite file (`data/memory.db`).

## 🧪 Testing

See [`docs/decisions.md`](docs/decisions.md), [`docs/roadmap.md`](docs/roadmap.md), and [`docs/mobile-sync-guide.md`](docs/mobile-sync-guide.md).

```bash
pytest -q             # Run all 111 pure-CPU unit tests
pytest --cov=core -q  # Check coverage
```

## 📄 License

[MIT](LICENSE)
