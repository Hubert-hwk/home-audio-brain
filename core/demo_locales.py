"""英文 (`en`) 与日文 (`ja`) Demo 沙盒示例剧本、日记与承诺数据."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from datetime import time as dt_time
from typing import Any

from core.audio_source import SourceKind
from core.scenes import SceneType


def get_en_episode_specs() -> list[dict[str, Any]]:
    return [
        {
            "day_offset": 0,
            "hour": 8,
            "minute": 35,
            "source_stem": "DEMO_01_morning_walk",
            "scene": SceneType.MONOLOGUE,
            "source_kind": SourceKind.DJI_USB,
            "bookmarks": ("Document search shortcuts and context export templates in the next release",),
            "summary": (
                "## Key Reflections\n"
                "- Mapped out the daily rhythm for local-first voice memory during a morning walk: the less manual sorting, the easier it sticks.\n"
                "- Idea: add a one-click AI Context Packager modal in the Web UI so users can paste clean, token-budgeted briefings into any web LLM.\n\n"
                "## Next Actions\n"
                "- [ ] Add search syntax & context export examples to the user guide"
            ),
            "utterances": (
                (1.0, 6.5, "Me", "owner", "Took a twenty-minute walk along the river this morning; crisp air, completely cleared my head. 😊"),
                (7.5, 14.0, "Me", "owner", "Note to self: document search shortcuts and context export templates in the next release so newcomers onboard in five minutes."),
                (15.0, 21.0, "Me", "owner", "Keep all audio indexing strictly local-first with zero mandatory cloud lock-in."),
            ),
        },
        {
            "day_offset": 0,
            "hour": 14,
            "minute": 15,
            "source_stem": "DEMO_02_product_sync",
            "scene": SceneType.MEETING,
            "source_kind": SourceKind.PC_MEETING,
            "bookmarks": ("Add edge-case unit tests for HTTP Range audio streaming before Thursday",),
            "summary": (
                "## Meeting Decisions\n"
                "- Verified first-paint dashboard load stays under 200ms and click-to-play transcript lines seek smoothly via HTTP 206 Range.\n"
                "- Aligned the release checklist with an unnamed teammate (enroll in 'Discover Voices' in 1 click, e.g. Alex).\n\n"
                "## Action Items\n"
                "- [ ] Complete mobile drawer navigation QA before Thursday"
            ),
            "utterances": (
                (1.0, 6.0, "Me", "owner", "Let's quickly run through this week's release checklist, focusing on audio scrubbing and offline backup."),
                (6.8, 12.8, "UNKNOWN", "cluster_a", "I tested HTTP Range scrubbing on both Safari and Chrome—jumping to any timestamp plays instantly. 😊"),
                (13.5, 19.2, "UNKNOWN", "cluster_a", "One small concern: the build queue timed out twice on flaky network retries, which was frustrating. 😡"),
                (20.0, 25.5, "Me", "owner", "Got it. I'll wrap up the retry logic and mobile drawer QA before Thursday, then ship a preview build."),
                (26.2, 31.8, "UNKNOWN", "cluster_a", "Perfect, let's also add a one-command sandbox demo so contributors can test without hardware."),
            ),
        },
        {
            "day_offset": 0,
            "hour": 19,
            "minute": 40,
            "source_stem": "DEMO_03_dinner_chat",
            "scene": SceneType.SOCIAL,
            "source_kind": SourceKind.PHONE_UPLOAD,
            "bookmarks": (),
            "summary": (
                "## Moments & People\n"
                "- Caught up over dinner with Maya and a regular hiking friend (enroll in 'Discover Voices', e.g. Leo).\n"
                "- Planned an 8 km forest loop hike for the weekend if the forecast stays sunny.\n\n"
                "## Plans\n"
                "- [ ] Confirm the weekend trailhead meetup time in the group chat Friday night"
            ),
            "utterances": (
                (1.0, 5.5, "Maya", "linxi", "The tomato brisket hotpot broth here is incredible tonight—dig in while it's hot! 😊"),
                (6.2, 11.8, "UNKNOWN", "cluster_b", "The weekend forecast looks sunny. Want to do that 8-kilometer forest loop trail outside town?"),
                (12.5, 17.5, "Me", "owner", "Sounds great! I'll drop the trail map and meetup time in our chat on Friday evening."),
                (18.2, 23.8, "UNKNOWN", "cluster_b", "Awesome, I'll bring a thermos of pour-over Yirgacheffe for the summit break. 😊"),
                (24.4, 28.0, "Maya", "linxi", "🎼 They're playing my favorite ambient acoustic track in the restaurant—such a cozy vibe."),
            ),
        },
        {
            "day_offset": -1,
            "hour": 11,
            "minute": 10,
            "source_stem": "DEMO_04_arch_review",
            "scene": SceneType.MEETING,
            "source_kind": SourceKind.PC_MEETING,
            "bookmarks": (),
            "summary": (
                "## Architecture Review\n"
                "- Compared single-file SQLite FTS5 against external vector DBs and confirmed zero-ops SQLite is ideal for personal archives.\n"
                "- Finalized the `HAB1` encrypted snapshot spec (PBKDF2 + AES-256-GCM) with automatic cross-machine path relocation."
            ),
            "utterances": (
                (1.0, 6.8, "UNKNOWN", "cluster_a", "Bundling SQLite, voiceprints, and Markdown into a standard tar.gz makes switching machines effortless."),
                (7.5, 13.5, "Me", "owner", "Right, and SenseVoice offline transcription verified cleanly—restore checks SHA-256 first and relocates vault paths."),
                (14.2, 20.0, "UNKNOWN", "cluster_a", "Sounds rock solid. Zero vendor lock-in is exactly what local-first users care about. 😊"),
            ),
        },
        {
            "day_offset": -1,
            "hour": 22,
            "minute": 20,
            "source_stem": "DEMO_05_evening_reflection",
            "scene": SceneType.MONOLOGUE,
            "source_kind": SourceKind.PC_MIC,
            "bookmarks": ("Set aside one hour this weekend to organize reading notes",),
            "summary": (
                "## Evening Reflection\n"
                "- Noticed afternoon focus dipped after sleeping late this week; deciding to turn in thirty minutes earlier tonight.\n"
                "- Steady daily pacing beats late-night sprints."
            ),
            "utterances": (
                (1.0, 7.2, "Me", "owner", "Felt noticeably tired this afternoon—focus dropped compared to the morning because I stayed up too late. 😔"),
                (8.0, 14.5, "Me", "owner", "Quick reminder: spend an hour organizing reading notes this weekend, and lights out before 11:30 tonight."),
                (15.2, 21.0, "Me", "owner", "Still feels great seeing encrypted backup & restore pass end-to-end. Slow and steady wins. 😊"),
            ),
        },
        {
            "day_offset": -2,
            "hour": 16,
            "minute": 10,
            "source_stem": "DEMO_06_weekend_coffee",
            "scene": SceneType.SOCIAL,
            "source_kind": SourceKind.DJI_USB,
            "bookmarks": (),
            "summary": (
                "## Coffee Chat\n"
                "- Afternoon coffee with Maya and our outdoor crew talking photography and trail gear.\n"
                "- Shared lightweight ways to capture fleeting ideas without breaking conversation flow."
            ),
            "utterances": (
                (1.0, 6.2, "Maya", "linxi", "I've been cutting back on short-form feeds lately to leave bigger blocks of time for reading and walks."),
                (7.0, 13.0, "UNKNOWN", "cluster_b", "Same here. The film photos from our last hike just came back—I'll share the album link shortly. 😊"),
                (13.8, 19.6, "UNKNOWN", "cluster_b", "By the way, pack an extra windbreaker next camping trip; the ridge cools down fast at dusk."),
                (20.4, 25.5, "Me", "owner", "Noted! I'll write down the gear checklist ahead of time so I don't forget my headlamp again."),
            ),
        },
        {
            "day_offset": -9,
            "hour": 15,
            "minute": 0,
            "source_stem": "DEMO_07_sprint_retro",
            "scene": SceneType.MEETING,
            "source_kind": SourceKind.PC_MEETING,
            "bookmarks": ("Clean up last quarter's archive checklist and temporary scratch files",),
            "summary": (
                "## Sprint Retrospective\n"
                "- Reviewed last sprint's milestones and agreed to wrap up quarterly archive cleanup and annual checkup booking.\n"
                "- These two older verbal promises showcase overdue & aging alerts inside the Weekly Digest Commitment Radar."
            ),
            "utterances": (
                (1.0, 7.0, "Me", "owner", "Don't forget to book this year's annual health checkup and finish last quarter's project archive list."),
                (7.8, 13.5, "Maya", "linxi", "Good call—book early so you can still grab a weekend slot instead of letting it slip past the deadline."),
                (14.2, 19.5, "Me", "owner", "Deal. Adding it to my list and aiming to wrap it up by mid-next week."),
            ),
        },
    ]


def get_en_daily_journals(ref_date: date) -> dict[str, str]:
    today_str = ref_date.isoformat()
    yest_str = (ref_date - timedelta(days=1)).isoformat()
    return {
        today_str: (
            f"---\ndate: {today_str}\ndemo: true\n---\n\n"
            "## Today's Overview\n"
            "Started the day with a refreshing riverside walk, wrapped up a crisp product sync in the afternoon, and caught up with Maya over hotpot to plan a weekend hike.\n\n"
            "## Reflections & Ideas\n"
            "- Local-first tools succeed when capture is effortless: one-click AI Context Packager turns raw voice logs into clean LLM prompts.\n"
            "- Keep all audio indexing strictly local-first with zero mandatory cloud lock-in.\n\n"
            "## People & Moments\n"
            "- Verified sub-200ms dashboard load and instant HTTP 206 Range audio scrubbing across Safari and Chrome.\n"
            "- Dinner with Maya and a hiking friend—penciled in an 8 km forest loop with pour-over coffee.\n\n"
            "## Open Commitments\n"
            "- [ ] Complete mobile drawer QA and build-retry fix before Thursday\n"
            "- [ ] Confirm weekend hike meetup time in group chat Friday night\n\n"
            "## Daily Takeaway\n"
            "Keep the tools quiet and reliable, and save your energy for sunshine, friends, and trails.\n"
        ),
        yest_str: (
            f"---\ndate: {yest_str}\ndemo: true\n---\n\n"
            "## Today's Overview\n"
            "Reviewed the encrypted backup architecture in the morning; noticed afternoon fatigue from late nights and committed to turning in earlier.\n\n"
            "## Reflections & Ideas\n"
            "- SQLite FTS5 + standard `tar.gz` / AES-256-GCM snapshots balance rock-solid reliability with zero vendor lock-in.\n"
            "- Steady daily pacing beats late-night sprints.\n\n"
            "## Daily Takeaway\n"
            "Slow and steady builds a stronger foundation than rushing.\n"
        ),
    }


def get_en_commitments(ref_date: date, episode_id_by_stem: dict[str, int]) -> list[dict[str, Any]]:
    today_ts = datetime.combine(ref_date, dt_time(14, 20, 0)).timestamp()
    nine_days_ago_ts = datetime.combine(ref_date - timedelta(days=9), dt_time(15, 5, 0)).timestamp()
    return [
        {
            "memory_id": episode_id_by_stem["DEMO_07_sprint_retro"],
            "owner": "Me",
            "counterparty": "Maya",
            "content": "Book annual health checkup and pick a weekend slot",
            "due_hint": "Mid-last week",
            "due_date": (ref_date - timedelta(days=2)).isoformat(),
            "status": "open",
            "created_at": nine_days_ago_ts,
        },
        {
            "memory_id": episode_id_by_stem["DEMO_07_sprint_retro"],
            "owner": "Me",
            "counterparty": "",
            "content": "Finish last quarter's project archive checklist and clean temp files",
            "due_hint": "ASAP",
            "due_date": None,
            "status": "open",
            "created_at": nine_days_ago_ts,
        },
        {
            "memory_id": episode_id_by_stem["DEMO_02_product_sync"],
            "owner": "Me",
            "counterparty": "",
            "content": "Complete mobile drawer QA and fix build-retry timeout",
            "due_hint": "By Thursday",
            "due_date": (ref_date + timedelta(days=3)).isoformat(),
            "status": "open",
            "created_at": today_ts,
        },
        {
            "memory_id": episode_id_by_stem["DEMO_03_dinner_chat"],
            "owner": "Me",
            "counterparty": "Maya",
            "content": "Share weekend 8km trail map and meetup time in group chat",
            "due_hint": "Friday evening",
            "due_date": (ref_date + timedelta(days=4)).isoformat(),
            "status": "open",
            "created_at": today_ts,
        },
        {
            "memory_id": episode_id_by_stem["DEMO_01_morning_walk"],
            "owner": "Me",
            "counterparty": "",
            "content": "Verify HTTP 206 Range audio scrubbing in the local dashboard",
            "due_hint": "Today",
            "due_date": ref_date.isoformat(),
            "status": "done",
            "created_at": today_ts - 3600,
            "updated_at": today_ts,
        },
    ]


def get_ja_episode_specs() -> list[dict[str, Any]]:
    return [
        {
            "day_offset": 0,
            "hour": 8,
            "minute": 35,
            "source_stem": "DEMO_01_morning_walk",
            "scene": SceneType.MONOLOGUE,
            "source_kind": SourceKind.DJI_USB,
            "bookmarks": ("次期リリースに検索ショートカットとコンテキスト出力例を追記する",),
            "summary": (
                "## コアアイデア\n"
                "- 朝の散歩中にローカル音声知識ベースのリズムを整理：手動整理が少ないほど長く続けられる。\n"
                "- Web ダッシュボードにワンクリックの「AIコンテキストコピー」を載せれば、そのまま外部 Agent に渡せて便利。\n\n"
                "## ネクストアクション\n"
                "- [ ] ユーザーガイドに検索構文と出力サンプルを追加する"
            ),
            "utterances": (
                (1.0, 6.5, "自分", "owner", "今朝は川沿いを20分ほど散歩した。空気が澄んでいて、頭がすっきりした。😊"),
                (7.5, 14.0, "自分", "owner", "メモ：次期ドキュメントに検索ショートカットと出力テンプレートを入れて、5分で使い始められるようにしよう。"),
                (15.0, 21.0, "自分", "owner", "音声インデックスは完全にローカル完結を徹底し、クラウド依存をゼロに保つ。"),
            ),
        },
        {
            "day_offset": 0,
            "hour": 14,
            "minute": 15,
            "source_stem": "DEMO_02_product_sync",
            "scene": SceneType.MEETING,
            "source_kind": SourceKind.PC_MEETING,
            "bookmarks": ("木曜日までに HTTP Range 再生の境界テストを追加する",),
            "summary": (
                "## 会議の決定事項\n"
                "- Web ダッシュボードの初期表示が 200ms 未満であること、HTTP 206 Range で任意の秒数に即シークできることを確認。\n"
                "- 未登録の開発パートナー（「未登録の声を発見」からワンクリック登録可能、例：高橋）とリリースチェックリストを同期。\n\n"
                "## タスク\n"
                "- [ ] 木曜日までにモバイル版ドロワーメニューの操作検証を完了する"
            ),
            "utterances": (
                (1.0, 6.0, "自分", "owner", "今週のリリース項目を手短に確認しよう。特に音声シーク再生とオフラインバックアップ。"),
                (6.8, 12.8, "UNKNOWN", "cluster_a", "Safari と Chrome の両方で HTTP Range 再生をテストしました。どの行をクリックしても即再生されて滑らかです。😊"),
                (13.5, 19.2, "UNKNOWN", "cluster_a", "一点だけ懸念があり、ネットワーク不安定時にビルドキューが2回タイムアウトしました。😡"),
                (20.0, 25.5, "自分", "owner", "了解。木曜日までにリトライ処理とモバイル版ドロワーの検証を仕上げてプレビュー版を出します。"),
                (26.2, 31.8, "UNKNOWN", "cluster_a", "いいですね。ハードウェア不要で試せるワンコマンドのデモモードも入れましょう。"),
            ),
        },
        {
            "day_offset": 0,
            "hour": 19,
            "minute": 40,
            "source_stem": "DEMO_03_dinner_chat",
            "scene": SceneType.SOCIAL,
            "source_kind": SourceKind.PHONE_UPLOAD,
            "bookmarks": (),
            "summary": (
                "## 日常ログ\n"
                "- 夜は佐藤とハイキング仲間（「未登録の声を発見」で登録可能、例：鈴木）と夕食を囲んで近況報告。\n"
                "- 週末が晴れれば、郊外の 8km 森のトレイルを軽く歩く約束をした。\n\n"
                "## 約束\n"
                "- [ ] 金曜夜にグループチャットで週末ハイキングの集合時間を確認する"
            ),
            "utterances": (
                (1.0, 5.5, "佐藤", "linxi", "ここのトマト牛すじ鍋スープ、今日は一段と美味しいですね。熱いうちにどうぞ！😊"),
                (6.2, 11.8, "UNKNOWN", "cluster_b", "週末の天気予報は晴れみたいですよ。郊外の8キロ森のトレイルを歩きませんか？"),
                (12.5, 17.5, "自分", "owner", "いいね！金曜日の夜にルート図と集合時間をグループに送っておくよ。"),
                (18.2, 23.8, "UNKNOWN", "cluster_b", "最高です。山頂で飲めるようにハンドドリップのイルガチェフェをポットで持っていきます。😊"),
                (24.4, 28.0, "佐藤", "linxi", "🎼 店内でちょうど一番好きなアコースティック曲が流れてて、すごく落ち着く雰囲気ですね。"),
            ),
        },
        {
            "day_offset": -1,
            "hour": 11,
            "minute": 10,
            "source_stem": "DEMO_04_arch_review",
            "scene": SceneType.MEETING,
            "source_kind": SourceKind.PC_MEETING,
            "bookmarks": (),
            "summary": (
                "## アーキテクチャレビュー\n"
                "- 単一ファイル SQLite FTS5 と外部ベクトルDBを比較し、個人ローカル環境では運用ゼロの SQLite が最適と合意。\n"
                "- 暗号化スナップショット形式 `HAB1`（PBKDF2 + AES-256-GCM）と復元時の自動パス再配置を確認。"
            ),
            "utterances": (
                (1.0, 6.8, "UNKNOWN", "cluster_a", "DB・声紋・Markdown を標準 tar.gz にまとめて暗号化できれば、PC 乗り換えの手間がほぼゼロになります。"),
                (7.5, 13.5, "自分", "owner", "その通り。SenseVoice のローカル文字起こしも問題なく動作し、復元時は SHA-256 検証後にパスを自動更新します。"),
                (14.2, 20.0, "UNKNOWN", "cluster_a", "堅牢ですね。ベンダーロックインなしこそローカルファーストの最大の魅力です。😊"),
            ),
        },
        {
            "day_offset": -1,
            "hour": 22,
            "minute": 20,
            "source_stem": "DEMO_05_evening_reflection",
            "scene": SceneType.MONOLOGUE,
            "source_kind": SourceKind.PC_MIC,
            "bookmarks": ("週末に1時間確保して読書メモを整理する",),
            "summary": (
                "## 夜の振り返り\n"
                "- 今週は少し寝不足で午後の集中力が落ちていたため、今夜は30分早く休むことにした。\n"
                "- 夜更かしで追い込むより、安定したペースを保つ方が長続きする。"
            ),
            "utterances": (
                (1.0, 7.2, "自分", "owner", "今日の午後は少し疲れが出たな。昨日遅くまで起きていたせいで午前より効率が落ちた。😔"),
                (8.0, 14.5, "自分", "owner", "小さなメモ：週末に1時間だけ読書メモを整理して、今夜は11時半前に必ず消灯しよう。"),
                (15.2, 21.0, "自分", "owner", "それでも暗号化バックアップが通った瞬間は安心感があった。焦らず着実に進めよう。😊"),
            ),
        },
        {
            "day_offset": -2,
            "hour": 16,
            "minute": 10,
            "source_stem": "DEMO_06_weekend_coffee",
            "scene": SceneType.SOCIAL,
            "source_kind": SourceKind.DJI_USB,
            "bookmarks": (),
            "summary": (
                "## カフェ雑談\n"
                "- 午後は佐藤やアウトドア仲間と街角のカフェで写真やトレイル装備について雑談。\n"
                "- 会話を止めずにふとしたアイデアを残す軽量な録音運用について意見を交わした。"
            ),
            "utterances": (
                (1.0, 6.2, "佐藤", "linxi", "最近はショート動画を控えて、読書や散歩にまとまった時間を残すようにしています。"),
                (7.0, 13.0, "UNKNOWN", "cluster_b", "前回のハイキングで撮ったフィルム写真が現像できたので、あとで共有リンクを送りますね。😊"),
                (13.8, 19.6, "UNKNOWN", "cluster_b", "そういえば次回のキャンプは防風ジャケットを1枚余分に持った方がいいですよ、夕方の稜線は冷えます。"),
                (20.4, 25.5, "自分", "owner", "メモした！今回は事前に装備リストを書き出して、ヘッドライトを忘れないようにするよ。"),
            ),
        },
        {
            "day_offset": -9,
            "hour": 15,
            "minute": 0,
            "source_stem": "DEMO_07_sprint_retro",
            "scene": SceneType.MEETING,
            "source_kind": SourceKind.PC_MEETING,
            "bookmarks": ("前四半期のアーカイブ一覧を補完し一時ファイルを整理する",),
            "summary": (
                "## スプリント振り返り\n"
                "- 前フェーズの成果を振り返り、四半期アーカイブ整理と今年の健康診断予約を進めることで合意。\n"
                "- 「週次レビュー・約束遅延レーダー」で期限超過と7日以上停滞のアラートを実演するための履歴データ。"
            ),
            "utterances": (
                (1.0, 7.0, "自分", "owner", "今年の定期健康診断の予約を忘れないようにして、前四半期のプロジェクト整理リストも埋めよう。"),
                (7.8, 13.5, "佐藤", "linxi", "早めに予約した方が週末の枠も取りやすいですし、忙しくて期限を過ぎないよう気をつけましょう。"),
                (14.2, 19.5, "自分", "owner", "わかった、リストに入れて来週半ばまでに必ず片付けるよ。"),
            ),
        },
    ]


def get_ja_daily_journals(ref_date: date) -> dict[str, str]:
    today_str = ref_date.isoformat()
    yest_str = (ref_date - timedelta(days=1)).isoformat()
    return {
        today_str: (
            f"---\ndate: {today_str}\ndemo: true\n---\n\n"
            "## 今日の概要\n"
            "爽やかな川沿いの朝散歩からスタートし、午後は製品リリース同期を完了。夜は佐藤とハイキング仲間で鍋を囲み週末の山行計画を立てた。\n\n"
            "## 思考とひらめき\n"
            "- ローカルファーストツールの核は「負担ゼロの蓄積」。ワンクリックで外部 Agent 用コンテキストに整形できる体験が効く。\n"
            "- 音声インデックスは完全にローカル完結を徹底し、クラウド依存をゼロに保つ。\n\n"
            "## 人との会話・生活ログ\n"
            "- Safari / Chrome 両方で 200ms 未満の初期表示と HTTP 206 Range 音声シークを確認。\n"
            "- トマト牛すじ鍋を囲みながら、週末の 8km 森のトレイル＆ハンドドリップ珈琲を計画。\n\n"
            "## 未完了の約束\n"
            "- [ ] 木曜日までにモバイル版ドロワー検証とリトライ修正を完了する\n"
            "- [ ] 金曜夜にグループで週末ハイキングの集合時間を確認する\n\n"
            "## 今日の一言\n"
            "ツールは静かで頼もしく、時間は太陽と友人、そしてトレイルのために。\n"
        ),
        yest_str: (
            f"---\ndate: {yest_str}\ndemo: true\n---\n\n"
            "## 今日の概要\n"
            "午前中に暗号化バックアップ設計をレビュー。夜は少し寝不足を感じたため早めに就寝することにした。\n\n"
            "## 思考とひらめき\n"
            "- SQLite FTS5 + 標準 `tar.gz` / AES-256-GCM により、信頼性とロックイン回避を両立できる。\n"
            "- 夜更かしより安定した生活リズムの方が持続可能。\n\n"
            "## 今日の一言\n"
            "焦らず土台を固める方が、結果的に一番速い。\n"
        ),
    }


def get_ja_commitments(ref_date: date, episode_id_by_stem: dict[str, int]) -> list[dict[str, Any]]:
    today_ts = datetime.combine(ref_date, dt_time(14, 20, 0)).timestamp()
    nine_days_ago_ts = datetime.combine(ref_date - timedelta(days=9), dt_time(15, 5, 0)).timestamp()
    return [
        {
            "memory_id": episode_id_by_stem["DEMO_07_sprint_retro"],
            "owner": "自分",
            "counterparty": "佐藤",
            "content": "今年の定期健康診断を予約して週末の枠を確保する",
            "due_hint": "先週半ば",
            "due_date": (ref_date - timedelta(days=2)).isoformat(),
            "status": "open",
            "created_at": nine_days_ago_ts,
        },
        {
            "memory_id": episode_id_by_stem["DEMO_07_sprint_retro"],
            "owner": "自分",
            "counterparty": "",
            "content": "前四半期のアーカイブ一覧を補完し一時ファイルを整理する",
            "due_hint": "なるべく早く",
            "due_date": None,
            "status": "open",
            "created_at": nine_days_ago_ts,
        },
        {
            "memory_id": episode_id_by_stem["DEMO_02_product_sync"],
            "owner": "自分",
            "counterparty": "",
            "content": "モバイル版ドロワー検証とビルド再試行タイムアウト修正を完了する",
            "due_hint": "木曜まで",
            "due_date": (ref_date + timedelta(days=3)).isoformat(),
            "status": "open",
            "created_at": today_ts,
        },
        {
            "memory_id": episode_id_by_stem["DEMO_03_dinner_chat"],
            "owner": "自分",
            "counterparty": "佐藤",
            "content": "金曜夜にグループへ週末 8km トレイルの地図と集合時間を送る",
            "due_hint": "金曜夜",
            "due_date": (ref_date + timedelta(days=4)).isoformat(),
            "status": "open",
            "created_at": today_ts,
        },
        {
            "memory_id": episode_id_by_stem["DEMO_01_morning_walk"],
            "owner": "自分",
            "counterparty": "",
            "content": "ローカルダッシュボードで HTTP 206 Range 音声シークを検証する",
            "due_hint": "今日",
            "due_date": ref_date.isoformat(),
            "status": "done",
            "created_at": today_ts - 3600,
            "updated_at": today_ts,
        },
    ]
