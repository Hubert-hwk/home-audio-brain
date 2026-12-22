<div align="center">

<img src="assets/logo.svg" alt="Home Audio Brain Logo" width="84" />

# Home Audio Brain

**あなたの AI エージェントに「現実世界の耳と長期記憶」を——100% ローカル・月額無料・ハードウェア自由。**

[![GitHub Stars](https://img.shields.io/github/stars/Hubert-hwk/home-audio-brain?style=flat-square&color=b85d43)](https://github.com/Hubert-hwk/home-audio-brain/stargazers)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![Tests](https://img.shields.io/badge/Tests-179%20passed-2ea44f.svg?style=flat-square)](#テスト)
[![Local-First](https://img.shields.io/badge/Privacy-100%25%20Local--First-5c7566.svg?style=flat-square)](#プライバシーとデータ所有権)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Cloud%20Run-b85d43.svg?style=flat-square)](https://home-audio-brain-demo-qyr4rkyd4q-de.a.run.app)

**[English](README.md)** · **[简体中文](README.zh-CN.md)** · **[日本語](README.ja.md)**

</div>

---

## 🎬 画面イメージ

> **[オンライン・デモを体験 →](https://home-audio-brain-demo-qyr4rkyd4q-de.a.run.app)** *（ログイン不要・合成サンプルデータ・音声試聴対応）*  
> 落ち着いた電子日記カレンダー UI（ライトモード）と、週次レビュー・音声感情スペクトル＆約束遅延レーダー（ダークモード）。外部フロントエンド依存ゼロでローカル起動でき、**日本語 / 英語 / 中国語の即座切替**と**スマホ向けスライドドロワー UI** に標準対応しています。

<p align="center">
  <img src="assets/demo-light.png" alt="Home Audio Brain — Light Mode Daily Voice Journal" width="100%" />
</p>

<p align="center">
  <img src="assets/demo-dark-people.png" alt="Home Audio Brain — Dark Mode People Graph & Commitments" width="100%" />
</p>

---

## ⚡ 体験イメージ（Aha Moment）

散歩中のひらめき、友人との食事、オンライン会議での口約束を自動で記憶化。翌日 **Claude Code / Cursor / Codex / Antigravity / Pi** で作業中にこう聞くだけです：

```text
You:   「先週の金曜に田中さんと話した約束って何だったっけ？」

Agent: → list_open_commitments(person="田中") / search_voice_memory を自動実行
       「12月16日 12:20 の会話で、来週水曜（12/23）までに API 見積もりと
        構成図を送る約束をしています（ステータス：未完了）。メール下書きを作りますか？」
```

---

## 🥊 なぜ Home Audio Brain なのか？

| 比較項目 | **Home Audio Brain** | 商用 AI 録音ペンダント *(Plaud / Omi 等)* | スマホ録音アプリ単体 |
| :--- | :---: | :---: | :---: |
| **月額課金** | **¥0（MIT オープンソース）** | 月額 \$19–\$29 | 無料 / 従量課金 |
| **録音品質** | **32-bit float / 48kHz** + **WASAPI 会議デュアルトラック** | Bluetooth 低ビットレート | スマホマイクのみ |
| **AI エージェント連携** | **MCP 7 ツール + CLI `--json` + `SKILL.md`** | 専用アプリ内に閉鎖 | 手動 Webhook |
| **話者声紋学習** | **Web UI ワンクリック割り当て + `--merge`** | クラウド依存 | 端末ローカル限定 |
| **データ所有権** | **Markdown + 単一 SQLite + ワンクリック完全消去** | クラウドロックイン | モバイルサンドボックス |

---

## 🚀 クイックスタート

```bash
git clone https://github.com/Hubert-hwk/home-audio-brain.git
cd home-audio-brain
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1  |  Linux/macOS: source .venv/bin/activate

# 30秒ゼロハードウェア・デモ体験（マイク / FFmpeg / PyTorch / API Key 不要・完全隔離）
pip install -e ".[dev]"
python -m core.cli demo --open   # 隔離サンドボックスを http://127.0.0.1:8766 で起動
pytest -q                        # 179 件の純粋 CPU テストを実行

# フル構成（ローカル ASR + デスクトップ WASAPI デュアルトラック録音）
pip install -e ".[asr,desktop]"
cp .env.example .env
python -m core.cli doctor
```

---

## 🤖 AI エージェント連携（1 コマンド）

```bash
python -m core.cli setup-agent claude-code
python -m core.cli setup-agent codex
python -m core.cli setup-agent cursor
python -m core.cli setup-agent antigravity
python -m core.cli setup-agent pi --install-skill

# 声紋クラスタ発見・高速再ラベリング・外部 Agent 書き戻し・コールド階層メンテナンス
python -m core.cli discover-speakers --days 14
python -m core.cli relabel --date today
python -m core.cli import-analysis ./analysis.json --dry-run --json
python -m core.cli mcp --allow-write
python -m core.cli maintain            # プレビューのみ（--apply で実行）
python -m core.cli digest --week current --save   # 週次レビュー・音声感情スペクトル・約束遅延レーダー
python -m core.cli backup -o ./brain.hab.enc --encrypt   # AES-256-GCM 暗号化スナップショット作成
python -m core.cli restore ./brain.hab.enc --dry-run     # SHA-256 検証＆復元プレビュー
python -m core.cli hotwords apply-history --apply   # ホットワード辞書を過去ログ・日記へ一括反映
python -m core.cli pack "田中" --format xml --max-tokens 2400   # トークン予算厳守・非公開自動除外の AI コンテキストパック
python -m core.cli export --days 7 --redact --alias-speakers -o ./share.md   # 個人情報・話者名を匿名化して Markdown/JSONL/TXT 出力
docker compose up -d   # Docker / HomeLab 一括起動（詳細は docs/docker-guide.md・CHANGELOG.md）
```

## 🔒 プライバシーとデータ所有権

- `.env`、`data/`、`models/`、`*.db`、`*.npy` および音声ファイルはすべて `.gitignore` で保護されます。
- `PRIVATE_KEYWORDS` 検出時は自動的にローカル **Ollama** へ切り替え、日次通知（Feishu / WeCom / Telegram / Bark / Webhook）でもプライベート記憶と約束を自動マスクします。
- `DELETE /api/memory/{id}` で SQLite・`tasks.db` 原文・Markdown・音声・メタデータを一括消去でき、LAN 公開時は `WEB_AUTH_TOKEN` で書き込み API を保護できます。

## 🧪 テスト

```bash
pytest -q   # 179 件の純粋 CPU ユニットテストを実行
```

## 🌟 Star History

[![Star History Chart](https://api.star-history.com/svg?repos=Hubert-hwk/home-audio-brain&type=Date)](https://star-history.com/#Hubert-hwk/home-audio-brain&Date)

## 📄 ライセンス

[MIT](LICENSE)
