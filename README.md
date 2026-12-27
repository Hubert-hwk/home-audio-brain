<div align="center">

<img src="assets/logo.svg" alt="Home Audio Brain Logo" width="84" />

# Home Audio Brain

**Give your AI Agents a real-world voice memory — 100% local, zero subscriptions, works with any mic.**

[![GitHub Stars](https://img.shields.io/github/stars/Hubert-hwk/home-audio-brain?style=flat-square&color=b85d43)](https://github.com/Hubert-hwk/home-audio-brain/stargazers)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![Tests](https://img.shields.io/badge/Tests-185%20passed-2ea44f.svg?style=flat-square)](#testing)
[![Local-First](https://img.shields.io/badge/Privacy-100%25%20Local--First-5c7566.svg?style=flat-square)](#privacy--data-sovereignty)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Cloud%20Run-b85d43.svg?style=flat-square)](https://home-audio-brain-demo-qyr4rkyd4q-de.a.run.app)

**[English](README.md)** · **[简体中文](README.zh-CN.md)** · **[日本語](README.ja.md)**

<p>
  <a href="#-see-it-in-action">Demo</a> •
  <a href="#-the-aha-moment">Aha Moment</a> •
  <a href="#-why-home-audio-brain">Comparison</a> •
  <a href="#-quick-start">Quick Start</a> •
  <a href="#-connect-any-ai-agent">Connect Agents</a>
</p>

</div>

---

## 🎬 See It in Action

> **[Try the Live Read-Only Demo →](https://home-audio-brain-demo-qyr4rkyd4q-de.a.run.app)** *(zero login, synthetic bilingual data, real playable audio)*  
> A calm, Craft/Day One–inspired **Editorial Voice Diary** (Light Mode) paired with a **Weekly Digest, Voice Mood Spectrum & Commitment Radar** (Dark Mode) — served locally with zero frontend build tools, native **trilingual UI (`English` / `简体中文` / `日本語`)**, and a **touch-friendly mobile navigation drawer**.

<p align="center">
  <img src="assets/demo-light.png" alt="Home Audio Brain — Light Mode Editorial Daily Voice Journal & Calendar" width="100%" />
</p>

<p align="center">
  <img src="assets/demo-dark-people.png" alt="Home Audio Brain — Dark Mode People Graph & Open Commitments" width="100%" />
</p>

---

## ⚡ The "Aha Moment"

Your best ideas, verbal promises, and honest conversations don't happen in a Markdown editor — they happen **on walks, over lunch, and in online meetings**.

With **Home Audio Brain**, you clip on an 11g recorder (or run desktop meeting mode) and forget about it. The next day, while coding in **Claude Code, Cursor, Codex, Antigravity, or Pi**, you simply ask:

```text
You:   "What did I promise Alex at hotpot last Friday?"

Agent: → calls list_open_commitments(person="Alex")
       → calls search_voice_memory(query="last Friday Alex")

Agent: "On 2026-12-16 at 12:20 (Lunch with Alex), you promised to send him
        the API pricing sheet & architecture diagram by next Wednesday (2026-12-23).
        Status: OPEN. Want me to draft the email now?"
```

No manual note-taking. No cloud vendor holding your private conversations hostage.

---

## 🥊 Why Home Audio Brain?

| Dimension | **Home Audio Brain** | Commercial AI Pendants *(Plaud / Limitless / Omi)* | Phone-Only Recording Apps |
| :--- | :---: | :---: | :---: |
| **Monthly Subscription** | **\$0 forever (MIT)** | \$19 – \$29 / month | Free / Paid Credits |
| **Audio Fidelity** | **32-bit float / 48kHz** *(DJI Mic)* + **WASAPI Dual-Track** | Low-bitrate Bluetooth | Phone mic only |
| **Native Multi-Agent Memory** | **MCP (7 tools) + CLI `--json` + `SKILL.md`** | Locked inside vendor app | Manual webhook push |
| **Online PC Meetings** | **Dual-track `[Me]` + `[Remote]`** & anti-playback filter | Not designed for desktop | Speaker echo / muted |
| **Speaker Learning** | **1-Click Web Enroll + `--merge`** *(no drift)* | Cloud-only / Limited | Phone-side only |
| **Data Sovereignty** | **Plain Markdown + 1 SQLite file + 1-Click Wipe** | Proprietary cloud | Mobile sandbox |

---

## 🔥 Core Capabilities

1. **Multi-Source Capture, One Unified Timeline**
   - **Wearable**: Native USB auto-pull for **DJI Mic Mini 2S** (`TX_MIC*` / `DJI*`, MD5 dedup, optional HDD raw cold archive + 100% checksum-verified mic cleanup).
   - **Desktop**: Pure-Python streaming `SpeechSegmenter` (**1s circular PreRoll + 5-min 1s-overlap hard cut**). `solo` mode suppresses YouTube/music speaker playback; `meeting` mode concurrently records mic + Windows WASAPI loopback.
   - **Mobile Lightweight**: Built-in `POST /api/upload` for **iOS Shortcuts / LAN browser** + Syncthing folder sync — no heavy mobile app required.
2. **Actionable Commitments & People Graph**
   - Extracts verbal promises with resolved due dates (anchored to recording date, not today) and builds per-person timelines, directly queryable via MCP, CLI, and Web UI.
3. **Multi-Prototype Speaker Learning, Ambient Muting & Personal Hotwords**
   - Click any `[UNKNOWN]` label or discovered voice cluster to enroll a person with **Multi-Prototype Voiceprints** (`K <= 3` acoustic sub-centroids across quiet desk, noisy dining, and distant mic regimes — no single-centroid dilution), or mute recurring transit PA / background broadcasts so consecutive ambient lines auto-fold in transcripts and stay out of People Graph, mood stats, and AI context budgets (100% reversible).
   - Maintain `hotwords.txt` via Web UI or CLI (`hotwords apply-history`) for deterministic idempotent ASR typo correction, instant historical backfill across SQLite FTS5 & Markdown journals, and LLM context hints.
4. **Deterministic Query Parser + Single-File Hybrid Search**
   - Deterministically parses relative dates (*"last Friday"*, *"past 3 days"*), speakers, and scenes in code before running **SQLite FTS5 trigram + local semantic vectors (`BGE` / `Ollama` / `OpenAI`) + RRF** — extensible via `MemorySource`.
5. **Privacy-First Automation & Scheduled Digest**
   - Sensitive keywords (`PRIVATE_KEYWORDS`) force local **Ollama** inference; scheduled daily digests push to **Feishu / WeCom / Telegram / Bark / Generic Webhook** with automatic redaction of private memories and private commitments.

<details>
<summary><b>📄 Peek at Real Outputs (Obsidian Daily Journal + MCP JSON)</b></summary>

```markdown
---
type: daily-journal
date: 2026-12-16
episode_count: 3
total_duration_sec: 3665.0
---
# 2026-12-16 Voice Journal

## Highlights
- Morning walk: designed the Commitments + People Graph MCP loop for coding agents.
- Lunch with Alex: reviewed one-click speaker enrollment and open-source launch plan.

## Open Commitments
- [ ] Send API pricing sheet & architecture diagram to Alex — Me — 2026-12-23
```

```json
{
  "tool": "list_open_commitments",
  "count": 1,
  "commitments": [
    {
      "id": 1,
      "owner": "Me",
      "counterparty": "Alex",
      "content": "Send API pricing sheet & architecture diagram",
      "due_date": "2026-12-23",
      "status": "open",
      "recorded_date": "2026-12-16"
    }
  ]
}
```

</details>

---

## 🚀 Quick Start

### Option A: 30-Second Zero-Hardware Interactive Demo (No Mic / FFmpeg / PyTorch / API Key)

```bash
git clone https://github.com/Hubert-hwk/home-audio-brain.git
cd home-audio-brain
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1  |  Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
python -m core.cli demo --open   # Isolated sandbox on http://127.0.0.1:8766 (auto-cleaned on exit)
pytest -q                        # Verify all 185 pure-CPU tests pass
```

> The demo sandbox runs in an isolated temporary directory (never touching real `data/` or `models/`), seeded with bilingual memories, playable synthesized WAV clips (HTTP 206 Range streaming), 2 discoverable unknown speaker clusters for 1-click enrollment, mood spectrum, and overdue commitment radar. Use `--keep-dir ./my-demo` to persist it.

### Option B: Full Local ASR + Desktop Dual-Track Capture

Requirements: **Python >= 3.11** and **FFmpeg** (`winget install Gyan.FFmpeg` / `sudo apt install ffmpeg`).

```bash
pip install -e ".[asr,desktop]"   # Linux USB events: add ",linux"
cp .env.example .env
python -m core.cli doctor
```

<details>
<summary><b>🛠️ Essential Daily Commands</b></summary>

```bash
# Voiceprints & fast speaker relabeling (reuses cached 192-dim embeddings, skips ASR)
python -m core.cli register-voice ./my_voice.wav
python -m core.cli register-voice ./alex.wav --name Alex --merge
python -m core.cli discover-speakers --days 14   # cluster unknown speakers from cached embeddings
python -m core.cli relabel --date today

# Multi-source capture
python -m core.cli pull-usb --once --raw-archive D:/VoiceArchive/raw --delete-source
python -m core.cli listen --mode solo      # PC mic + speaker playback suppression
python -m core.cli listen --mode meeting   # Windows WASAPI dual-track meeting capture

# Hotwords dictionary, historical typo backfill, NL search, commitments & people
python -m core.cli hotwords add Antigravity --alias anti-gravity --apply-history
python -m core.cli hotwords apply-history --apply   # preview without --apply
python -m core.cli search "last Friday Alex" --json
python -m core.cli pack "Alex" --format xml --max-tokens 2400   # token-budgeted, privacy-filtered AI context pack
python -m core.cli export --days 7 --redact --alias-speakers -o ./share.md   # deterministic PII & speaker-redacted export
python -m core.cli commitments list --status open --json
python -m core.cli person Alex --json

# Daily journal, Agent write-back (LLM-less mode) & scheduled digest
python -m core.cli daily --date today --push
python -m core.cli daily --schedule
python -m core.cli import-analysis ./analysis.json --dry-run --json
python -m core.cli mcp --allow-write   # opt-in MCP write tools for local Agents
python -m core.cli maintain            # hot-to-cold WAV cleanup preview (add --apply to delete)
python -m core.cli digest --week current --save   # weekly review, mood spectrum & overdue commitment radar
python -m core.cli backup -o ./brain.hab.enc --encrypt   # encrypted snapshot (PBKDF2 + AES-256-GCM + SHA-256)
python -m core.cli restore ./brain.hab.enc --dry-run     # verify & restore onto any machine

# Docker HomeLab deployment (Worker + Web Dashboard) — see docs/docker-guide.md & CHANGELOG.md
docker compose up -d
docker compose --profile sync --profile schedule up -d
```

</details>

---

## 🤖 Connect Any AI Agent (One Command)

```bash
python -m core.cli setup-agent claude-code
python -m core.cli setup-agent codex
python -m core.cli setup-agent cursor
python -m core.cli setup-agent antigravity
python -m core.cli setup-agent pi --install-skill   # Installs ~/.agents/skills/home-audio-brain/SKILL.md
```

| Agent Ecosystem | Integration | What It Gets |
| :--- | :--- | :--- |
| **Claude Code / Codex / Cursor / Antigravity** | **MCP Server** (`python -m core.cli mcp`) | 7 tools: `search_voice_memory`, `get_day_memories`, `list_recent_memories`, `get_memory_stats`, `list_open_commitments`, `get_person_history`, `build_context_pack` |
| **Pi (`pi-coding-agent`) & Shell Agents** | **CLI `--json` + `SKILL.md`** | Zero plugins, minimal token footprint (`search`, `day`, `pack`, `export`, `commitments`, `person`, `hotwords`, `status`) |
| **iOS Shortcuts / n8n / Mobile** | **REST API** (`localhost:8765`) | `/api/stats`, `/api/health`, `/api/calendar`, `/api/day/{date}`, `/api/search`, `/api/pack`, `/api/export`, `/api/commitments`, `/api/people`, `/api/upload` |

---

## 🏗️ Architecture & Project Map

```text
home-audio-brain/
├── core/
│   ├── audio_source.py      # Unified 16kHz PCM AudioSource contract + .meta.json timeline
│   ├── speech_segmenter.py  # Pure-Python 1s PreRoll + 5-min overlap segmenter + playback guard
│   ├── desktop_capture.py   # PC mic solo anti-playback + concurrent WASAPI dual-track meeting
│   ├── usb_auto_pull.py     # DJI Mic Mini 2S auto-pull + HDD cold archive + verified cleanup
│   ├── asr_diarize.py       # Silero VAD + SenseVoiceSmall + CAM++ multi-speaker voiceprints
│   ├── hotwords.py          # Personal glossary deterministic correction + LLM hint injection
│   ├── query_parser.py      # Deterministic NL date/speaker/scene parser
│   ├── memory.py            # Single-file SQLite (FTS5 + local vectors + commitments + people)
│   ├── memory_sources.py    # Pluggable MemorySource registry (voice, notes, future sources)
│   ├── context_pack.py      # Token-budgeted, privacy-filtered AI context packager (Markdown / XML / JSON)
│   ├── exporter.py          # Deterministic PII & speaker-alias redacted exporter (Markdown / JSONL / TXT)
│   ├── mcp_server.py        # Zero-dependency stdio MCP Server (7 read-only + 3 opt-in write tools)
│   ├── web_server.py        # Zero-dependency REST API + LAN upload + WEB_AUTH_TOKEN + health
│   ├── web_ui.html          # Editorial Diary Calendar, Commitments, People Graph, 1-Click Enroll
│   └── notifier.py          # Privacy-safe daily digest push (Feishu/WeCom/Telegram/Bark/Webhook)
├── docs/                    # Architecture decisions, roadmap, mobile sync guide
├── skills/                  # Portable SKILL.md for CLI/Bash-first Agents
└── tests/                   # 185 fast pure-CPU unit & integration tests
```

---

## 🔒 Privacy & Data Sovereignty

- **100% Local-First**: `.env`, `data/`, `models/`, `*.db`, `*.npy`, and audio files are gitignored by default.
- **Private Routing & Push Redaction**: Hitting `PRIVATE_KEYWORDS` forces local **Ollama**; daily digests automatically redact private memories and private commitments.
- **Cascading Privacy Wipe**: `DELETE /api/memory/{id}` purges SQLite indices, vectors, commitments, `tasks.db` transcripts, Markdown, audio, and sidecar metadata. Set `WEB_AUTH_TOKEN` when exposing on LAN/Tailscale.

## 🧪 Testing

```bash
pytest -q             # 185 pure-CPU tests (~22s, zero GPU required)
pytest --cov=core -q
```

---

## 🌟 Star History

If **Home Audio Brain** gives your AI Agents a superpower or saves you from paying monthly pendant subscriptions, consider leaving a ⭐!

[![Star History Chart](https://api.star-history.com/svg?repos=Hubert-hwk/home-audio-brain&type=Date)](https://star-history.com/#Hubert-hwk/home-audio-brain&Date)

## 📄 License

[MIT](LICENSE)
