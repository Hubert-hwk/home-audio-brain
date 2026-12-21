# Changelog

All notable changes to **Home Audio Brain** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.0] - 2026-12-21

### Added
- **Zero-Hardware Interactive Demo Sandbox (`audio-brain demo --open`)**: Launches a 100% isolated temporary sandbox seeded with bilingual voice memories, playable synthesized WAV clips (HTTP 206 Range streaming), 2 discoverable unknown speaker clusters, voice mood spectrum, and overdue commitment radar — zero mic, FFmpeg, PyTorch, or API keys required.
- **Trilingual Web UI (`zh` / `en` / `ja`) & Responsive Mobile Off-Canvas Drawer**: Instant zero-reload language switching with strict 3-language dictionary & placeholder parity, localized scene/source/mood enums, mobile sticky topbar, accessible off-canvas sidebar drawer (`inert`, `Escape`, WCAG 44px touch targets, `safe-area-inset-*`), and responsive floating audio player.
- **Web Hotword Dictionary & Single-Pass Idempotent Historical Backfill (`hotwords apply-history`)**: Longest-first single-pass regex engine immune to nested expansion and backslash escapes, inline transcript `✎` quick-correction modal, dry-run preview + atomic historical backfill across SQLite FTS5, commitments, and Markdown journals (preserving timestamps, speaker tags, and YAML frontmatter).
- **Agent Context Packager (`audio-brain pack` + MCP `build_context_pack` + Web `GET /api/pack`)**: Tiered token-budgeted context assembly (open commitments → episode summaries/bookmarks → key timestamped quotes) with hard token ceiling enforcement across `markdown`, Claude `xml` (strictly escaped), and `json`, automatic private memory & linked-commitment isolation, and a Web UI one-click copy modal with non-HTTPS LAN clipboard fallback.
- **Privacy-Redacted Exporter (`audio-brain export --redact` + Web `GET /api/export`)**: Deterministic session-consistent PII redaction (`SECRET`, `EMAIL`, `ID`, Luhn-verified `CARD`, `PHONE`, `IP`, custom `--redact-terms`), full-field speaker aliasing (`[ME]` / `[PERSON_A]`…) protecting Chinese prose, host path stripping, private memory isolation, `markdown` / `jsonl` / `txt` formats, and a native `<dialog>` trilingual export modal in the Web UI.

### Changed
- Upgraded GitHub Actions CI toolchain to **`uv` + `Ruff` + `ty`** static analysis across `core/`, `tests/`, and `scripts/` (with 179 passing pure-CPU tests).

### Fixed
- Fixed a missing `open_memory_store` import in `core/cli.py` (`cmd_relabel`) and tightened static type safety across `core/memory.py`, `core/state.py`, `core/relabeler.py`, `core/embeddings.py`, and `core/mcp_server.py`.

## [0.2.0] - 2026-12-21

### Added
- **Sliding-Window Speaker Change-Point Detection (SCD)**: Detects rapid multi-speaker turn-taking (<0.5s pause) on long VAD segments via 2-window consensus cosine similarity and 30ms RMS energy-valley snapping (`SPEAKER_SPLIT_*` settings).
- **192-Dim Voiceprint Embedding Cache & Fast Relabeling (`relabel`)**: Caches per-utterance CAM++ embeddings in SQLite (`utterance_voiceprints`), enabling millisecond-level historical speaker relabeling (`python -m core.cli relabel --date today | --all`) without re-running ASR.
- **Click-to-Play Audio Streaming (`GET/HEAD /api/audio/{id}`)**: RFC 9110 HTTP Byte-Range streaming (`200`/`206`/`416`) from compressed `.opus` archives with `WEB_AUTH_TOKEN` protection and a singleton floating mini-player in the Web UI.
- **Unsupervised Unknown Speaker Discovery (`discover-speakers` & Web UI)**: Pure-NumPy centroid-guarded clustering over cached 192-dim embeddings to surface recurring unnamed speakers with playable sample quotes and one-click voiceprint enrollment + relabeling.
- **Structured Agent Write-Back (`import-analysis` CLI & Opt-in MCP Write Tools)**: Single-transaction SQLite + atomic Markdown write-back for LLM-less / Agent-assisted workflows (`import-analysis <file.json | ->`), plus opt-in MCP write tools (`--allow-write` / `MCP_ALLOW_WRITE=true`).
- **Hot-to-Cold Storage Maintenance (`maintain`)**: Four-key safety interlock (`inbox` path anchor + retention age + `DONE` task state + non-empty cold archive) with safe `dry-run` default (`--apply` to delete).
- **Encrypted Snapshot Backup & Cross-Machine Restore (`backup` / `restore`)**: SQLite online hot backup + SHA-256 `manifest.json` + optional PBKDF2-HMAC-SHA256 / AES-256-GCM encryption (`HAB1`), Tar Slip protection, and automatic `markdown_path` relocation on restore.
- **Voice-Grounded Mood Spectrum & Weekly Digest (`digest` & Web UI)**: Reuses SenseVoice native vocal emotion cues (filtering music `🎼` and broadcast speakers) to render daily mood pills, weekly mood spectra, clickable emotional highlights, 24h speech rhythm, and an overdue commitment procrastination radar.
- **Production Docker & Automated Release Pipeline**: Added `.dockerignore`, multi-target `Dockerfile` (`lite` & `full`) with persistent model cache env vars, upgraded `docker-compose.yml` (`audio-worker`, `audio-web`, optional `daily-scheduler`/`syncthing`/`ollama`), `scripts/release.py`, and GitHub Actions CI + GHCR/Release workflows.

### Changed
- Generalized owner speaker alias normalization (`我 / 我本人 / me / self / owner` + configurable `OWNER_ALIASES`) and expanded offline commitment extraction/filtering to support both Chinese and English.
- Enhanced Web UI Markdown rendering for blockquotes, horizontal rules, numbered lists, wikilinks, and auto-collapsible long transcript blocks.

### Fixed
- Fixed `core/relabeler.py` database path resolution when `VAULT_DIR` and `DB_PATH` reside in separate directories.
- Fixed regex backreference escaping when syncing summaries containing Windows paths into Episode Markdown files.
- Fixed high-contrast styling on active Weekly Digest tabs across light and dark themes.

## [0.1.0] - 2026-12-11

### Added
- Initial local-first personal voice memory pipeline: FFmpeg high-pass + EBU R128 loudnorm preprocessing, Opus/FLAC archiving, Silero VAD, SenseVoiceSmall ASR, CAM++ 3-state speaker diarization, and dual-mode LLM routing (Cloud + local Ollama privacy fallback).
- Single-file SQLite FTS5 + optional local semantic vector hybrid search (`memory.db`), personal hotword glossary (`hotwords`), verbal commitment tracking (`commitments`), and people profiles (`person`).
- Multi-source capture: DJI USB auto-pull (`pull-usb`), desktop solo/WASAPI dual-track meeting capture (`listen`), and LAN audio upload (`POST /api/upload`).
- Craft/Day One–inspired zero-build local Web Diary & Calendar UI (`web`) and local stdio MCP Server (`mcp`) + multi-agent setup generator (`setup-agent`).
