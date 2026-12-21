---
name: home-audio-brain
description: Query and recall the user's personal voice memory archive, daily voice journals, conversation timelines, and speaker history. Use whenever the user asks about past conversations, what they did on a specific day, verbal ideas/bookmarks, or commitments made to people. Works across Pi, Claude Code, Codex, Cursor, and Antigravity via CLI JSON, MCP, or local REST API.
---

# Home Audio Brain — Personal Voice Memory Skill

Use this skill to retrieve the user's personal spoken memories, daily journals, and conversation transcripts stored locally by **Home Audio Brain**.

## Access Channels (Pick the Simplest Available)

### Option 1: CLI with `--json` (Recommended for Pi / Bash-first Agents — Zero Plugins, Lowest Token Cost)

Run from the `home-audio-brain` directory (or using its virtualenv Python):

```bash
# 1. Search memories by keyword, speaker, scene, or natural-language date (e.g. "上周五和老王聊的方案")
python -m core.cli search "关键词" --json
python -m core.cli search "实验室" --speaker 我本人 --full --json

# 2. Fetch a specific day's full timeline and daily journal
python -m core.cli day 2026-12-11 --json

# 3. Query or close verbal commitments & inspect a person's interaction profile
python -m core.cli commitments list --status open --json
python -m core.cli commitments done 12 --json
python -m core.cli person 老王 --json

# 4. Assemble a single-call token-budgeted context briefing (auto-redacts private memories)
python -m core.cli pack "关键词" --max-tokens 2400 --json
python -m core.cli pack --person 老王 --format xml

# 5. Export shareable Markdown/JSONL/TXT archive with deterministic PII & speaker redaction
python -m core.cli export --days 7 --redact --alias-speakers -o ./share.md

# 6. Check overall archive stats, hotwords, and registered speakers
python -m core.cli status --json
python -m core.cli hotwords list --json
```

### Option 2: MCP Tools (Recommended for Claude Code, Codex, Cursor, Antigravity)

If the `home-audio-brain` MCP server is connected, call these tools directly:
- `search_voice_memory(query, scene?, date?, date_from?, date_to?, speaker?, limit?, include_transcript?)`
- `get_day_memories(date?)`
- `list_recent_memories(limit?, scene?)`
- `get_memory_stats()`
- `list_open_commitments(person?, status?, limit?)`
- `get_person_history(name, limit?)`
- `build_context_pack(query?, person?, scene?, date?, date_from?, date_to?, days?, max_tokens=2400, format="markdown")`

### Option 3: Local HTTP REST API (When `python -m core.cli web` is Running)

- `GET http://127.0.0.1:8765/api/stats`
- `GET http://127.0.0.1:8765/api/health`
- `GET http://127.0.0.1:8765/api/calendar?month=YYYY-MM`
- `GET http://127.0.0.1:8765/api/day/YYYY-MM-DD`
- `GET http://127.0.0.1:8765/api/search?q=<keyword>&speaker=<name>&scene=<scene>`
- `GET http://127.0.0.1:8765/api/commitments?status=open&person=<name>`
- `GET http://127.0.0.1:8765/api/people` / `GET http://127.0.0.1:8765/api/person/<name>`
- `GET http://127.0.0.1:8765/api/pack?q=<keyword>&person=<name>&days=7&max_tokens=2400&format=markdown`
- `GET http://127.0.0.1:8765/api/export?date=YYYY-MM-DD&format=markdown&redact=1&alias_speakers=1`

## Guidelines

1. Prefer `--json` or MCP tool outputs over reading raw SQLite files directly.
2. When summarizing past conversations, always cite the **date**, **approximate time**, and **speaker** so the user can trace back to the exact moment.
3. Never exfiltrate private voice transcripts to external services unless the user explicitly asks.
