<div align="center">

# 🎙️ Home Audio Brain

**日々のつぶやきや会話を、プライベートで検索可能、あらゆる AI エージェントから呼び出せる「音声セカンドブレイン」へ。**

*ウェアラブル録音 · ローカル ASR ＆ 話者声紋キャリブレーション · カレンダー電子日記 UI · ハイブリッド意味検索 · マルチエージェント対応（MCP + CLI JSON + Skill）*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg?logo=python&logoColor=white)](pyproject.toml)
[![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20Ubuntu%20%7C%20Docker-lightgrey.svg)](#クイックスタート)
[![Tests](https://img.shields.io/badge/Tests-80%20passed-2ea44f.svg)](#テスト)
[![Zero Cloud Lock-in](https://img.shields.io/badge/Privacy-100%25%20Local--First-b85d43.svg)](#プライバシーとデータ所有権)

**[English](README.md)** · **[简体中文](README.zh-CN.md)** · **[日本語](README.ja.md)**

</div>

---

## ✨ なぜ Home Audio Brain なのか？

日記を書くことやメモをタイピングする摩擦は大きく、優れたアイデアや約束の多くは**散歩中・通勤中・友人との会話の中**で生まれます。

**Home Audio Brain** は、月額課金やクラウド依存を排し、手元の軽量レコーダー（**DJI Mic Mini 2S** など）とローカル PC だけで完結するオープンソースの音声記憶パイプラインです。

- **📅 落ち着いた電子日記カレンダー UI**：外部 Web フレームワーク不要のローカルダッシュボード（`python -m core.cli web`）。月別カレンダー、1日の音声日記、シーン・話者フィルター、会話ログを美しく閲覧できます。
- **🧠 単一ファイル SQLite ハイブリッド検索**：`FTS5 trigram`（日本語・中国語・英語の完全一致）とローカル意味ベクトル（`BGE` / `Ollama` / `OpenAI` 互換）を **RRF** で統合。言い換え表現でも過去の会話を的確に想起します。
- **🤖 あらゆる AI エージェントに対応**：**Claude Code / Codex / Cursor / Antigravity** 向けの **MCP Server**、**Pi (`pi-coding-agent`)** 向けの **CLI `--json` + `SKILL.md`**、さらに **ローカル REST API** をすべて標準装備。
- **🗣️ 話者声紋の継続キャリブレーション（CAM++）**：`--merge` による重み付き増分更新で声紋ドリフトを抑制し、`IGNORED_SPEAKERS` で車内アナウンス等の環境音声を自動除外します。
- **💾 安全な USB 自動取り込み＆検証済み削除**：`TX_MIC*` / `DJI*` フォルダを自動検出し、MD5 重複排除・HDD コールドアーカイブ・100% ハッシュ検証後の安全な元ファイル削除（`--delete-source`）に対応。

---

## ⚡ クイックスタート

必要環境：**Python >= 3.11**、**FFmpeg**（`ffprobe` 含む）。CPU のみでも動作し、CUDA GPU があれば自動活用します。

```bash
git clone https://github.com/Hubert-hwk/home-audio-brain.git
cd home-audio-brain
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1  |  Linux/macOS: source .venv/bin/activate
pip install -e ".[asr]"
cp .env.example .env
python -m core.cli doctor
```

---

## 🛠️ 主なコマンド

```bash
# 声紋の登録および増分キャリブレーション
python -m core.cli register-voice ./my_voice.wav
python -m core.cli register-voice ./friend.wav --name Tanaka --merge

# DJI Mic Mini 2S から取り込み（オプションで HDD アーカイブ＆検証後削除）
python -m core.cli pull-usb --once --raw-archive D:/VoiceArchive/raw --delete-source

# カレンダー電子日記 Web UI + REST API を起動
python -m core.cli web --open

# ローカル意味ベクトル検索のインデックス作成＆検索
python -m core.cli reindex-vectors --provider local --model BAAI/bge-small-zh-v1.5
python -m core.cli search "転職" --json

# 各 AI エージェント向け設定を一括生成（Claude Code / Codex / Cursor / Antigravity / Pi）
python -m core.cli setup-agent all
python -m core.cli setup-agent pi --install-skill
```

---

## 🔒 プライバシーとデータ所有権

- `.env`、`data/`、`models/`、`*.db`、`*.npy` および全音声ファイルは `.gitignore` で保護されています。
- `PRIVATE_KEYWORDS` に一致する内容は自動的にローカル **Ollama** へ強制ルーティングされます。
- 記憶はすべて Markdown（`data/vault/`）と単一 SQLite（`data/memory.db`）に保存され、ベンダーロックインは一切ありません。

## 🧪 テスト

```bash
pytest -q   # 80 件の純粋 CPU ユニットテストを実行
```

## 📄 ライセンス

[MIT](LICENSE)
