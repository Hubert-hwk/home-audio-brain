<div align="center">

# 🎙️ Home Audio Brain

**日々のつぶやき・会議・口頭の約束を、プライベートで検索可能、あらゆる AI エージェントが活用できる「音声セカンドブレイン」へ。**

*マルチソース録音（DJI マイク / PC 会議デュアルトラック / スマホ送信）· ローカル ASR ＆ ワンクリック話者学習 · 約束トラッカー＆人物グラフ · 電子日記 UI · ハイブリッド検索 · マルチエージェント対応（MCP + CLI JSON + Skill）*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg?logo=python&logoColor=white)](pyproject.toml)
[![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20Ubuntu%20%7C%20Docker-lightgrey.svg)](#クイックスタート)
[![Tests](https://img.shields.io/badge/Tests-111%20passed-2ea44f.svg)](#テスト)
[![Zero Cloud Lock-in](https://img.shields.io/badge/Privacy-100%25%20Local--First-b85d43.svg)](#プライバシーとデータ所有権)

**[English](README.md)** · **[简体中文](README.zh-CN.md)** · **[日本語](README.ja.md)**

</div>

---

## ✨ なぜ Home Audio Brain なのか？

日記を書くことやメモをタイピングする摩擦は大きく、優れたアイデアや口頭の約束の多くは**散歩中・通勤中・オンライン会議・友人との会話の中**で生まれます。

**Home Audio Brain** は、月額課金やクラウド依存を排し、手元の軽量レコーダー（**DJI Mic Mini 2S** など）とローカル PC だけで完結するオープンソースの音声記憶パイプラインです。

- **📅 落ち着いた電子日記カレンダー UI**：外部フレームワーク不要のローカルダッシュボード（`python -m core.cli web`）。月別カレンダー、1日の音声日記、**約束トラッカー**、**人物プロフィール**、システムヘルス診断、**ワンクリック完全プライバシー削除**を備えます。
- **✅ 口頭の約束トラッカー＆人物グラフ**：会話から「誰が誰に何を約束したか」を自動抽出し、人物ごとの会話履歴と未完了の約束を集約。MCP / CLI 経由で AI エージェントが直接参照できます。
- **🗣️ Web UI ワンクリック話者割り当て＆声紋増分学習（CAM++）**：文字起こし上の `[UNKNOWN]` をクリックするだけで実名を割り当て、`--merge` で声紋を自動増分更新（Markdown・DB・約束も同期更新）。
- **🧠 決定的クエリ解析＋単一ファイル SQLite ハイブリッド検索**：相対日付や話者条件をコード側で確実に解析した上で、`FTS5 trigram` とローカル意味ベクトル（`BGE` / `Ollama` / `OpenAI` 互換）を **RRF** で統合。`MemorySource` プロトコルで将来の外部記憶ソース拡張にも対応。
- **💻 デスクトップ常駐録音＆オンライン会議デュアルトラック**：1 秒プリロール付きストリーミング切分器（`SpeechSegmenter`）を搭載。`solo` モードでは PC スピーカー再生音を自動抑制し、`meeting` モードではマイク＋Windows WASAPI ループバックを並列収録します。
- **📱 スマホ軽量連携＆定時ダイジェスト通知**：`POST /api/upload`（iOS ショートカット / ブラウザ / Syncthing 対応、`WEB_AUTH_TOKEN` 認証可）、個人ホットワード補正（`hotwords.txt`）、さらに **Feishu / WeCom / Telegram / Bark / 汎用 Webhook** へのプライバシー保護付き日次通知に対応。
- **🤖 あらゆる AI エージェントに対応**：**Claude Code / Codex / Cursor / Antigravity** 向けの **MCP Server（6 ツール）**、**Pi (`pi-coding-agent`)** 向けの **CLI `--json` + `SKILL.md`**、さらに **ローカル REST API** を標準装備。

---

## ⚡ クイックスタート

必要環境：**Python >= 3.11**、**FFmpeg**（`ffprobe` 含む）。CPU のみでも動作し、CUDA GPU があれば自動活用します。

```bash
git clone https://github.com/Hubert-hwk/home-audio-brain.git
cd home-audio-brain
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1  |  Linux/macOS: source .venv/bin/activate
pip install -e ".[asr]"              # デスクトップ/WASAPI 録音を使う場合: pip install -e ".[asr,desktop]"
cp .env.example .env
python -m core.cli doctor
```

---

## 🛠️ 主なコマンド

```bash
# 声紋の登録・増分キャリブレーション（Web UI からワンクリック学習も可能）
python -m core.cli register-voice ./my_voice.wav
python -m core.cli register-voice ./friend.wav --name Tanaka --merge

# マルチソース取り込み：DJI USB / PC 独白（再生音抑制）/ 会議デュアルトラック
python -m core.cli pull-usb --once --raw-archive D:/VoiceArchive/raw --delete-source
python -m core.cli listen --mode solo
python -m core.cli listen --mode meeting

# ホットワード登録・自然言語検索・約束＆人物履歴
python -m core.cli hotwords add Antigravity --alias anti-gravity
python -m core.cli search "転職" --json
python -m core.cli commitments list --status open --json
python -m core.cli person Tanaka --json

# カレンダー電子日記 Web UI + REST API を起動（話者割り当て・スマホ送信・ヘルス診断）
python -m core.cli web --open

# 日次ダイジェスト生成＆ Webhook 定時配信
python -m core.cli daily --date today --push
python -m core.cli daily --schedule

# 各 AI エージェント向け設定を一括生成（Claude Code / Codex / Cursor / Antigravity / Pi）
python -m core.cli setup-agent all
python -m core.cli setup-agent pi --install-skill
```

---

## 🔒 プライバシーとデータ所有権

- `.env`、`data/`、`models/`、`*.db`、`*.npy` および全音声ファイルは `.gitignore` で保護されています。
- `PRIVATE_KEYWORDS` に一致する内容は自動的にローカル **Ollama** へ強制ルーティングされ、日次通知ではプライベート記憶と関連約束を自動マスクします。
- ワンクリック完全プライバシー削除（`DELETE /api/memory/{id}`）は `memory.db`、`tasks.db` 原文、Markdown、音声ファイル、メタデータを一括消去します。LAN 公開時は `WEB_AUTH_TOKEN` で書き込み API を保護できます。

## 🧪 テスト

```bash
pytest -q   # 111 件の純粋 CPU ユニットテストを実行
```

## 📄 ライセンス

[MIT](LICENSE)
