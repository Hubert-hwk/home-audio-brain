"""零硬件交互式 Demo 沙盒（`audio-brain demo --open`）.

设计原则：
1. 100% 物理隔离：绝不读取用户 `.env`，绝不写入真实 `data/` 或 `models/`；
2. 零重型依赖：仅用 Python 标准库 (`wave` / `sqlite3` / `json` / `tempfile`) + `numpy`，
   无需录音硬件、无需 ffmpeg / torch / funasr / LLM API Key；
3. 全链路真实交互：生成可拖动播放的柔和合成 WAV 音频（支持 HTTP 206 Range 流）、
   2 个高一致性 192 维未知声纹候选簇（支持点句试听与一键认人秒级回刷）、
   SenseVoice 情绪光谱与 BGM 剔除演示、以及同时含逾期与拖延项的承诺雷达。
"""

from __future__ import annotations

import json
import wave
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from datetime import time as dt_time
from pathlib import Path
from typing import Any, Final

import numpy as np

from core import __version__
from core.asr_diarize import normalize_embedding, save_owner_voiceprint
from core.audio_source import SourceKind
from core.demo_locales import (
    get_en_commitments,
    get_en_daily_journals,
    get_en_episode_specs,
    get_ja_commitments,
    get_ja_daily_journals,
    get_ja_episode_specs,
)
from core.memory import MemoryStore
from core.scenes import SCENE_LABELS_ZH, SceneType
from core.settings import (
    PROJECT_ROOT,
    AsrConfig,
    AudioConfig,
    Config,
    EmbeddingSettings,
    LlmConfig,
    NotifyConfig,
    PathsConfig,
    StorageConfig,
    UsbConfig,
    VadConfig,
)

DEMO_MARKER_FILENAME: Final[str] = ".hab_demo_sandbox"
_EMBEDDING_DIM: Final[int] = 192
_WAV_SAMPLE_RATE: Final[int] = 16000
_RNG_SEED: Final[int] = 20260301


class DemoSandboxError(ValueError):
    """Demo 沙盒目录不安全或初始化失败时抛出."""


@dataclass(frozen=True, slots=True)
class DemoSeedReport:
    """Demo 沙盒初始化摘要."""

    sandbox_dir: Path
    reference_date: str
    memories_count: int
    audio_files_count: int
    commitments_count: int
    registered_voiceprints: list[str]
    unknown_clusters_expected: int
    daily_journals_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "sandbox_dir": str(self.sandbox_dir),
            "reference_date": self.reference_date,
            "memories_count": self.memories_count,
            "audio_files_count": self.audio_files_count,
            "commitments_count": self.commitments_count,
            "registered_voiceprints": list(self.registered_voiceprints),
            "unknown_clusters_expected": self.unknown_clusters_expected,
            "daily_journals_count": self.daily_journals_count,
        }


@dataclass(frozen=True, slots=True)
class _DemoUtteranceSpec:
    start_sec: float
    end_sec: float
    display_speaker: str
    voice_key: str  # "owner" | "linxi" | "cluster_a" | "cluster_b"
    text: str


@dataclass(frozen=True, slots=True)
class _DemoEpisodeSpec:
    day_offset: int  # 0 = today, -1 = yesterday, -2 = 2 days ago, -9 = 9 days ago
    hour: int
    minute: int
    source_stem: str
    scene: SceneType
    source_kind: SourceKind
    bookmarks: tuple[str, ...]
    summary: str
    utterances: tuple[_DemoUtteranceSpec, ...]


def _is_overlapping(a: Path, b: Path) -> bool:
    """判断两个路径是否相等或存在父子包含关系."""
    ra = a.resolve()
    rb = b.resolve()
    return ra == rb or ra.is_relative_to(rb) or rb.is_relative_to(ra)


def validate_sandbox_dir(target: Path, *, allow_existing_demo: bool = True) -> Path:
    """安全校验沙盒目录：严禁覆盖真实 data/models，也不允许覆盖未标记的非空目录."""
    resolved = target.expanduser().resolve()
    protected_dirs = (
        (PROJECT_ROOT / "data").resolve(),
        (PROJECT_ROOT / "models").resolve(),
    )
    for protected in protected_dirs:
        if _is_overlapping(resolved, protected):
            raise DemoSandboxError(
                f"安全拦截：沙盒目录不能与真实数据/模型目录重叠（{resolved} <-> {protected}）"
            )

    marker = resolved / DEMO_MARKER_FILENAME
    if resolved.exists():
        if not resolved.is_dir():
            raise DemoSandboxError(f"沙盒路径不是目录：{resolved}")
        existing_entries = list(resolved.iterdir())
        if existing_entries and not marker.is_file():
            raise DemoSandboxError(
                f"安全拦截：目标目录非空且缺少 Demo 沙盒标记（{DEMO_MARKER_FILENAME}），"
                f"为保护已有数据已拒绝写入：{resolved}"
            )
        if marker.is_file() and not allow_existing_demo:
            raise DemoSandboxError(f"沙盒目录已存在：{resolved}")
    return resolved


def build_demo_config(sandbox_dir: Path) -> Config:
    """构建完全物理隔离的 Demo 配置（不读取 .env，不依赖任何真实路径）."""
    root = sandbox_dir.expanduser().resolve()
    paths = PathsConfig(
        inbox=root / "inbox",
        archive=root / "archive",
        vault=root / "vault",
        db=root / "tasks.db",
        models=root / "models",
        hotwords_file=root / "hotwords.txt",
    )
    return Config(
        paths=paths,
        storage=StorageConfig(
            hot_retention_days=30,
            archive_format="opus",
            opus_bitrate=32,
        ),
        audio=AudioConfig(
            highpass_hz=85,
            loudness_mode="loudnorm",
            loudness_target_lufs=-16.0,
        ),
        vad=VadConfig(
            threshold=0.5,
            min_silence_sec=0.5,
            min_speech_sec=0.25,
            padding_ms=250,
            max_chunk_sec=30,
        ),
        asr=AsrConfig(
            device="cpu",
            asr_model="FunAudioLLM/SenseVoiceSmall",
            asr_use_vad=False,
            voiceprint_path=root / "models" / "owner_voiceprint.npy",
            voiceprint_threshold=0.72,
            voiceprint_unknown_floor=0.55,
            model_idle_unload_sec=300,
            ignored_speakers=[],
            speaker_split_enabled=True,
            cache_embeddings_without_gallery=True,
            owner_aliases=[],
        ),
        llm=LlmConfig(
            provider="cloud",
            cloud_base_url="https://api.deepseek.com/v1",
            cloud_api_key="",
            cloud_model="deepseek-chat",
            ollama_base_url="http://127.0.0.1:11434",
            ollama_model="qwen2.5:7b",
            private_keywords=[],
        ),
        notify=NotifyConfig(
            channel="none",
            feishu_webhook="",
            bark_url="",
            telegram_bot_token="",
            telegram_chat_id="",
        ),
        usb=UsbConfig(),
        daily_summary_time="22:30",
        encrypt_sensitive=False,
        trace_audio_source=True,
        embedding=EmbeddingSettings(provider="none"),
        web_auth_token="",
        mcp_allow_write=False,
    )


def _format_ts(sec: float) -> str:
    total = max(0, int(round(sec)))
    mm, ss = divmod(total, 60)
    return f"{mm:02d}:{ss:02d}"


def _build_orthogonal_prototypes(rng: np.random.Generator) -> dict[str, np.ndarray]:
    """用 Gram-Schmidt 正交化构造 4 个 192 维单位原型向量（两两余弦 ≈ 0）."""
    keys = ("owner", "linxi", "cluster_a", "cluster_b")
    basis: list[np.ndarray] = []
    for _ in keys:
        vec = rng.standard_normal(_EMBEDDING_DIM).astype(np.float64)
        for prev in basis:
            vec = vec - np.dot(vec, prev) * prev
        norm = float(np.linalg.norm(vec))
        vec = vec / max(norm, 1e-12)
        basis.append(vec)
    return {k: normalize_embedding(v.astype(np.float32)) for k, v in zip(keys, basis, strict=True)}


def _sample_near_prototype(
    proto: np.ndarray,
    rng: np.random.Generator,
    noise_scale: float = 0.024,
) -> np.ndarray:
    """在原型附近添加受控小扰动，保持簇内余弦相似度约 0.90~0.95."""
    noisy = proto.astype(np.float32) + rng.normal(0.0, noise_scale, size=proto.shape).astype(np.float32)
    return normalize_embedding(noisy)


# 不同虚拟说话人使用不同柔和五声音阶基频，便于在试听时直观区分不同声音段落
_VOICE_MOTIFS_HZ: Final[dict[str, tuple[float, float, float]]] = {
    "owner": (261.63, 329.63, 392.00),      # C4 - E4 - G4
    "linxi": (293.66, 369.99, 440.00),      # D4 - F#4 - A4
    "cluster_a": (220.00, 277.18, 329.63),  # A3 - C#4 - E4
    "cluster_b": (329.63, 392.00, 493.88),  # E4 - G4 - B4
}


def _synthesize_demo_wav(
    dest_path: Path,
    utterances: tuple[_DemoUtteranceSpec, ...],
    total_duration_sec: float,
) -> None:
    """用纯标准库 wave + numpy 合成柔和、带说话人区分度且可 Range 拖动回放的 16kHz WAV."""
    sr = _WAV_SAMPLE_RATE
    n_samples = max(sr * 6, int(round(total_duration_sec * sr)))
    signal = np.zeros(n_samples, dtype=np.float32)

    # 极轻的环境底噪（避免完全数字静音时播放器电平条无变化）
    rng = np.random.default_rng(abs(hash(dest_path.name)) % (2**31))
    signal += rng.normal(0.0, 0.0018, size=n_samples).astype(np.float32)

    for idx, utt in enumerate(utterances):
        s_idx = max(0, min(n_samples - 1, int(round(utt.start_sec * sr))))
        e_idx = max(s_idx + int(0.4 * sr), min(n_samples, int(round(utt.end_sec * sr))))
        seg_len = e_idx - s_idx
        if seg_len <= 0:
            continue

        t = np.arange(seg_len, dtype=np.float32) / float(sr)
        freqs = _VOICE_MOTIFS_HZ.get(utt.voice_key, _VOICE_MOTIFS_HZ["owner"])
        f0 = freqs[idx % len(freqs)]
        f1 = freqs[(idx + 1) % len(freqs)]

        # 温和的语音节奏调制包络（模拟句内音节起伏）+ 淡入淡出防爆音
        syllable_mod = 0.55 + 0.45 * np.sin(2.0 * np.pi * 2.8 * t)
        tone = (
            0.14 * np.sin(2.0 * np.pi * f0 * t)
            + 0.06 * np.sin(2.0 * np.pi * f1 * t)
            + 0.03 * np.sin(2.0 * np.pi * (f0 * 2.0) * t)
        ) * syllable_mod

        fade = min(int(0.08 * sr), seg_len // 4)
        if fade > 1:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            tone[:fade] *= ramp
            tone[-fade:] *= ramp[::-1]

        signal[s_idx:e_idx] += tone.astype(np.float32)

    clipped = np.clip(signal, -0.92, 0.92)
    pcm16 = (clipped * 32767.0).astype("<i2")

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(dest_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())


def _demo_episode_specs() -> list[_DemoEpisodeSpec]:
    """返回 7 段完全虚构、通用双语（中+英）的示例语音记忆剧本."""
    return [
        # --- Today (3 episodes: 覆盖全场景、双未知簇与正负情绪，周一/月初亦丰满) ---
        _DemoEpisodeSpec(
            day_offset=0,
            hour=8,
            minute=35,
            source_stem="DEMO_01_morning_walk",
            scene=SceneType.MONOLOGUE,
            source_kind=SourceKind.DJI_USB,
            bookmarks=("把搜索快捷键和导出模板写进下一版文档",),
            summary=(
                "## 核心灵感\n"
                "- 晨间散步时梳理了本地知识库的使用节奏：越少手动整理，越容易长期坚持。\n"
                "- 想到可以在 Web 看板里加入一键复制上下文包，方便直接贴给外部 Agent 复盘。\n\n"
                "## 下一步行动\n"
                "- [ ] 把检索语法和上下文导出示例补进用户手册"
            ),
            utterances=(
                _DemoUtteranceSpec(
                    1.0, 6.5, "我", "owner",
                    "早上沿着河边走了二十分钟，空气很清新，整个人都清醒了。😊",
                ),
                _DemoUtteranceSpec(
                    7.5, 14.0, "我", "owner",
                    "记一下：把搜索快捷键和导出模板写进下一版文档，这样新用户五分钟就能上手。",
                ),
                _DemoUtteranceSpec(
                    15.0, 21.0, "我", "owner",
                    "Quick English memo: keep all audio indexing strictly local-first with zero mandatory cloud lock-in.",
                ),
            ),
        ),
        _DemoEpisodeSpec(
            day_offset=0,
            hour=14,
            minute=15,
            source_stem="DEMO_02_product_sync",
            scene=SceneType.MEETING,
            source_kind=SourceKind.PC_MEETING,
            bookmarks=("周四前补齐 Range 流媒体的边界单测",),
            summary=(
                "## 会议结论\n"
                "- 确认 Web 看板首屏加载耗时已经控制在 200ms 内，音频点句播放支持 HTTP 206 Range 拖动。\n"
                "- 与未命名技术搭档（可在「发现常客」一键认人，如命名为陈默 / Maya）对齐了发版检查清单。\n\n"
                "## 待办事项\n"
                "- [ ] 周四前补齐移动端抽屉导航的交互走查"
            ),
            utterances=(
                _DemoUtteranceSpec(
                    1.0, 6.0, "我", "owner",
                    "我们快速过一下这周的发布清单，重点看音频拖动播放和离线备份。",
                ),
                _DemoUtteranceSpec(
                    6.8, 12.8, "UNKNOWN", "cluster_a",
                    "我刚在 Safari 和 Chrome 都测了 HTTP Range 拖动，切到任意时间戳都能秒播，非常顺滑。😊",
                ),
                _DemoUtteranceSpec(
                    13.5, 19.2, "UNKNOWN", "cluster_a",
                    "One small concern: the build queue timed out twice on flaky network retries, which was frustrating. 😡",
                ),
                _DemoUtteranceSpec(
                    20.0, 25.5, "我", "owner",
                    "收到，那我周四前把重试逻辑和移动端抽屉导航一起收尾，然后推一个预览版。",
                ),
                _DemoUtteranceSpec(
                    26.2, 31.8, "UNKNOWN", "cluster_a",
                    "Perfect, let's also add a one-command sandbox demo so contributors can test without hardware.",
                ),
            ),
        ),
        _DemoEpisodeSpec(
            day_offset=0,
            hour=19,
            minute=40,
            source_stem="DEMO_03_dinner_chat",
            scene=SceneType.SOCIAL,
            source_kind=SourceKind.PHONE_UPLOAD,
            bookmarks=(),
            summary=(
                "## 生活片段\n"
                "- 晚上和林溪以及另一位常一起徒步的朋友（可在「发现常客」中认人，如周航 / Leo）吃晚饭聊近况。\n"
                "- 大家约好周末如果天气放晴，就去城郊步道走一条 8 公里的轻徒步环线。\n\n"
                "## 约定\n"
                "- [ ] 周五晚上在群里确认周末徒步集合时间"
            ),
            utterances=(
                _DemoUtteranceSpec(
                    1.0, 5.5, "林溪", "linxi",
                    "这家店的番茄牛腩锅底今天味道超棒，大家赶紧趁热吃！😊",
                ),
                _DemoUtteranceSpec(
                    6.2, 11.8, "UNKNOWN", "cluster_b",
                    "我看周末天气预报是大晴天，咱们要不要去城郊那条八公里森林步道走一圈？",
                ),
                _DemoUtteranceSpec(
                    12.5, 17.5, "我", "owner",
                    "好啊，我周五晚上在群里把路线图和集合时间发给大家。",
                ),
                _DemoUtteranceSpec(
                    18.2, 23.8, "UNKNOWN", "cluster_b",
                    "太棒了，我顺便带一壶手冲耶加雪菲，到山顶正好配着晒太阳喝。😊",
                ),
                _DemoUtteranceSpec(
                    24.4, 28.0, "林溪", "linxi",
                    "🎼 店里正好放到我最喜欢的那首轻音乐，氛围太舒服了。",
                ),
            ),
        ),
        # --- Yesterday (2 episodes) ---
        _DemoEpisodeSpec(
            day_offset=-1,
            hour=11,
            minute=10,
            source_stem="DEMO_04_arch_review",
            scene=SceneType.MEETING,
            source_kind=SourceKind.PC_MEETING,
            bookmarks=(),
            summary=(
                "## 架构评审要点\n"
                "- 对比了单文件 SQLite FTS5 与外置向量数据库的运维复杂度，确认个人本地场景下 SQLite 零运维最可靠。\n"
                "- 与未命名技术搭档确认了快照加密格式 `HAB1`（PBKDF2 + AES-256-GCM）及异机路径自动重定位方案。"
            ),
            utterances=(
                _DemoUtteranceSpec(
                    1.0, 6.8, "UNKNOWN", "cluster_a",
                    "把数据库、声纹和 Markdown 统一打进标准 tar.gz 再可选加密，换电脑迁移成本几乎为零。",
                ),
                _DemoUtteranceSpec(
                    7.5, 13.5, "我", "owner",
                    "对，顺便实测了森思沃斯离线转写，恢复时先做 SHA-256 校验，再自动把旧路径重定位到新 Vault。",
                ),
                _DemoUtteranceSpec(
                    14.2, 20.0, "UNKNOWN", "cluster_a",
                    "Sounds rock solid. Zero vendor lock-in is exactly what local-first users care about. 😊",
                ),
            ),
        ),
        _DemoEpisodeSpec(
            day_offset=-1,
            hour=22,
            minute=20,
            source_stem="DEMO_05_evening_reflection",
            scene=SceneType.MONOLOGUE,
            source_kind=SourceKind.PC_MIC,
            bookmarks=("周末抽一小时整理书单笔记",),
            summary=(
                "## 晚间独白与情绪复盘\n"
                "- 晚间复盘觉得这周睡眠略微不足，下午专注力有些下滑，决定今晚早半小时休息。\n"
                "- 提醒自己保持稳定节奏，比连续熬夜突击更可持续。"
            ),
            utterances=(
                _DemoUtteranceSpec(
                    1.0, 7.2, "我", "owner",
                    "今天下午明显觉得有点累，效率不如上午，还是昨晚睡太晚了。😔",
                ),
                _DemoUtteranceSpec(
                    8.0, 14.5, "我", "owner",
                    "记个小提醒：周末抽一小时整理书单笔记，今晚十一点半前一定关灯睡觉。",
                ),
                _DemoUtteranceSpec(
                    15.2, 21.0, "我", "owner",
                    "不过把加密备份跑通那一刻还是很踏实的，慢慢来比较快。😊",
                ),
            ),
        ),
        # --- 2 days ago (1 episode) ---
        _DemoEpisodeSpec(
            day_offset=-2,
            hour=16,
            minute=10,
            source_stem="DEMO_06_weekend_coffee",
            scene=SceneType.SOCIAL,
            source_kind=SourceKind.DJI_USB,
            bookmarks=(),
            summary=(
                "## 咖啡馆闲聊\n"
                "- 下午和林溪及户外朋友在街角咖啡馆聊摄影与路线攻略。\n"
                "- 交流了如何用轻量化工具记录日常灵感，避免碎片想法转头就忘。"
            ),
            utterances=(
                _DemoUtteranceSpec(
                    1.0, 6.2, "林溪", "linxi",
                    "我最近也在试着少刷短视频，多留一点整块时间看书和散步。",
                ),
                _DemoUtteranceSpec(
                    7.0, 13.0, "UNKNOWN", "cluster_b",
                    "确实，上次徒步拍的胶片已经洗出来了，等会儿我把网盘链接发你们。😊",
                ),
                _DemoUtteranceSpec(
                    13.8, 19.6, "UNKNOWN", "cluster_b",
                    "对了，下回露营记得多带一件防风外套，山顶傍晚降温挺快的。",
                ),
                _DemoUtteranceSpec(
                    20.4, 25.5, "我", "owner",
                    "记下了，这回把装备清单提前列清楚，不会再漏带头灯了。",
                ),
            ),
        ),
        # --- 9 days ago (1 episode: 为承诺拖延雷达提供真实逾期 + 超 7 天挂起案例) ---
        _DemoEpisodeSpec(
            day_offset=-9,
            hour=15,
            minute=0,
            source_stem="DEMO_07_sprint_retro",
            scene=SceneType.MEETING,
            source_kind=SourceKind.PC_MEETING,
            bookmarks=("整理季度归档并清理冗余临时文件",),
            summary=(
                "## 周期复盘记录\n"
                "- 回顾了上一阶段的工作沉淀，约定在两周内完成历史归档梳理与年度体检预约。\n"
                "- 这两条历史口头约定用于在「周度复盘 · 承诺拖延雷达」中直观展示逾期与超 7 天未闭环提醒。"
            ),
            utterances=(
                _DemoUtteranceSpec(
                    1.0, 7.0, "我", "owner",
                    "回头别忘了预约今年的年度体检，另外把上个季度的项目归档清单补全。",
                ),
                _DemoUtteranceSpec(
                    7.8, 13.5, "林溪", "linxi",
                    "好呀，体检早点约还能选到周末号源，别一忙又拖过截止日期了。",
                ),
                _DemoUtteranceSpec(
                    14.2, 19.5, "我", "owner",
                    "没问题，我先记下来，下周中之前一定搞定。",
                ),
            ),
        ),
    ]


def _write_episode_markdown(
    vault_dir: Path,
    date_str: str,
    spec: _DemoEpisodeSpec,
    speakers: list[str],
    transcript: str,
) -> Path:
    ep_dir = vault_dir / "episodes" / date_str
    ep_dir.mkdir(parents=True, exist_ok=True)
    md_path = ep_dir / f"{spec.source_stem}.md"
    scene_zh = SCENE_LABELS_ZH.get(spec.scene, spec.scene.value)
    lines = [
        "---",
        f"date: {date_str}",
        f"source: {spec.source_stem}.wav",
        f"scene: {spec.scene.value}",
        f"scene_label: {scene_zh}",
        f"speakers: {json.dumps(speakers, ensure_ascii=False)}",
        "demo: true",
        "---",
        "",
        f"# {date_str} · {scene_zh}（{spec.source_stem}）",
        "",
        spec.summary.strip(),
        "",
        "## 原始转写",
        "",
        transcript.strip(),
        "",
    ]
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path


def _specs_for_lang(lang: str) -> list[_DemoEpisodeSpec]:
    if lang == "zh":
        return _demo_episode_specs()
    raw_list = get_en_episode_specs() if lang == "en" else get_ja_episode_specs()
    out: list[_DemoEpisodeSpec] = []
    for raw in raw_list:
        utts = tuple(_DemoUtteranceSpec(*u) for u in raw["utterances"])
        out.append(
            _DemoEpisodeSpec(
                day_offset=raw["day_offset"],
                hour=raw["hour"],
                minute=raw["minute"],
                source_stem=raw["source_stem"],
                scene=raw["scene"],
                source_kind=raw["source_kind"],
                bookmarks=tuple(raw["bookmarks"]),
                summary=raw["summary"],
                utterances=utts,
            )
        )
    return out


def _write_daily_journals(vault_dir: Path, ref_date: date, *, lang: str = "zh") -> int:
    daily_dir = vault_dir / "daily"
    daily_dir.mkdir(parents=True, exist_ok=True)

    today_str = ref_date.isoformat()
    yest_str = (ref_date - timedelta(days=1)).isoformat()

    if lang == "en":
        journals = get_en_daily_journals(ref_date)
    elif lang == "ja":
        journals = get_ja_daily_journals(ref_date)
    else:
        journals = {
            today_str: (
                f"---\ndate: {today_str}\ndemo: true\n---\n\n"
                "## 今日概览\n"
                "从清爽的河边晨走开启今天，中午高效完成了双语产品同步，晚上和林溪与徒步好友一起吃晚饭约好周末进山，张弛有度。\n\n"
                "## 思考与闪念沉淀\n"
                "- 本地优先工具的核心是“零负担沉淀”，把快捷键与上下文导出做成一键交互。\n"
                "- 坚持全部音频索引纯本地运行，绝不强制绑定任何云厂商。\n\n"
                "## 人际与生活片段\n"
                "- 和未命名技术搭档确认 HTTP Range 音频拖动流在双浏览器下均秒播，准备发布零硬件 Demo 沙盒。\n"
                "- 晚上吃番茄牛腩锅，约定周末去 8 公里森林步道轻徒步并自带手冲咖啡。\n\n"
                "## 推进事项与待办承诺\n"
                "- [ ] 周四前补齐移动端抽屉导航走查与重试修复\n"
                "- [ ] 周五晚上在群里确认周末徒步集合时间\n\n"
                "## 今日一句话\n"
                "把技术打磨得安静可靠，把生活留给阳光、朋友与徒步。\n"
            ),
            yest_str: (
                f"---\ndate: {yest_str}\ndemo: true\n---\n\n"
                "## 今日概览\n"
                "上午完成了本地备份与加密架构评审，晚间觉察到睡眠偏少导致下午疲惫，决定回归早睡节奏。\n\n"
                "## 思考与闪念沉淀\n"
                "- SQLite FTS5 + 标准 `tar.gz` / AES-256-GCM 加密快照兼顾了可靠性与零厂商锁定。\n"
                "- 保持稳定作息比熬夜突击更可持续。\n\n"
                "## 今日一句话\n"
                "慢慢来比较快，把地基打牢比赶进度更重要。\n"
            ),
        }

    for ds, content in journals.items():
        (daily_dir / f"{ds}.md").write_text(content, encoding="utf-8")
    return len(journals)


def seed_demo_sandbox(
    sandbox_dir: Path,
    *,
    reference_date: date | None = None,
    lang: str = "zh",
) -> DemoSeedReport:
    """在指定隔离目录中确定性地生成完整的 Demo 沙盒数据与可播放 WAV 音频."""
    eff_lang = lang if lang in ("zh", "en", "ja") else "zh"
    root = validate_sandbox_dir(sandbox_dir, allow_existing_demo=True)
    ref_date = reference_date or date.today()

    config = build_demo_config(root)
    config.paths.ensure_dirs()

    # 写入沙盒标记文件，防止误操作真实数据目录
    marker_path = root / DEMO_MARKER_FILENAME
    marker_path.write_text(
        json.dumps(
            {
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "version": __version__,
                "reference_date": ref_date.isoformat(),
                "lang": eff_lang,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    owner_name = {"zh": "我", "en": "Me", "ja": "自分"}[eff_lang]
    friend_name = {"zh": "林溪", "en": "Maya", "ja": "佐藤"}[eff_lang]

    # 1. 构造 4 个正交 192 维声纹原型，并预先注册本人与常遇好友
    rng = np.random.default_rng(_RNG_SEED)
    prototypes = _build_orthogonal_prototypes(rng)
    save_owner_voiceprint(config.asr.voiceprint_path, prototypes["owner"])
    save_owner_voiceprint(config.paths.voiceprints_dir / f"{friend_name}.npy", prototypes["linxi"])

    # 2. 写入示例热词表
    if eff_lang == "en":
        hw_text = (
            "# Home Audio Brain Demo Hotwords\n"
            "SenseVoice=sense voice,sensvoice\n"
            "Home Audio Brain=audio brain,home audio\n"
            "Maya=miah,maia\n"
        )
    elif eff_lang == "ja":
        hw_text = (
            "# Home Audio Brain デモ用ホットワード\n"
            "SenseVoice=センスボイス,せんすぼいす\n"
            "Home Audio Brain=オーディオ脳\n"
            "佐藤=さとう\n"
        )
    else:
        hw_text = (
            "# Home Audio Brain Demo 热词表（规范词=常见同音误识别别名）\n"
            "SenseVoice=森思沃斯,声思沃斯\n"
            "Home Audio Brain=音频大脑,家庭音频大脑\n"
            "林溪=林西,临溪\n"
        )
    config.paths.effective_hotwords_path.write_text(hw_text, encoding="utf-8")

    # 3. 写入记忆、合成 WAV 音频与逐句 192 维缓存向量
    store = MemoryStore(config.paths.memory_db)
    episode_id_by_stem: dict[str, int] = {}
    audio_count = 0

    for spec in _specs_for_lang(eff_lang):
        ep_date = ref_date + timedelta(days=spec.day_offset)
        date_str = ep_date.isoformat()
        created_ts = datetime.combine(ep_date, dt_time(spec.hour, spec.minute, 0)).timestamp()

        transcript_lines = [
            f"[{_format_ts(u.start_sec)}] [{u.display_speaker}] {u.text}"
            for u in spec.utterances
        ]
        transcript = "\n".join(transcript_lines)

        speakers: list[str] = []
        for u in spec.utterances:
            if u.display_speaker not in speakers:
                speakers.append(u.display_speaker)

        max_end = max((u.end_sec for u in spec.utterances), default=15.0)
        duration_sec = round(max(max_end + 4.5, 22.0), 1)

        wav_path = config.paths.archive / f"{spec.source_stem}.wav"
        _synthesize_demo_wav(wav_path, spec.utterances, duration_sec)
        audio_count += 1

        md_path = _write_episode_markdown(
            config.paths.vault, date_str, spec, speakers, transcript
        )

        mem_id = store.upsert_memory(
            recorded_date=date_str,
            source_name=f"{spec.source_stem}.wav",
            scene=spec.scene.value,
            duration_sec=duration_sec,
            speakers=speakers,
            bookmarks=list(spec.bookmarks),
            summary=spec.summary,
            transcript=transcript,
            markdown_path=md_path,
            private=False,
            created_at=created_ts,
            source_id=f"demo:{spec.source_stem}",
            source_kind=spec.source_kind.value,
        )
        episode_id_by_stem[spec.source_stem] = mem_id

        uvp_rows: list[tuple[int, float, float, bytes]] = []
        for line_idx, u in enumerate(spec.utterances):
            vec = _sample_near_prototype(prototypes[u.voice_key], rng)
            uvp_rows.append((line_idx, u.start_sec, u.end_sec, vec.astype(np.float32).tobytes()))
        store.save_utterance_voiceprints(mem_id, uvp_rows)

    # 4. 写入覆盖全部状态的承诺
    commitments_payload: list[dict[str, Any]]
    if eff_lang == "en":
        commitments_payload = get_en_commitments(ref_date, episode_id_by_stem)
    elif eff_lang == "ja":
        commitments_payload = get_ja_commitments(ref_date, episode_id_by_stem)
    else:
        today_ts = datetime.combine(ref_date, dt_time(14, 20, 0)).timestamp()
        nine_days_ago_ts = datetime.combine(ref_date - timedelta(days=9), dt_time(15, 5, 0)).timestamp()
        commitments_payload = [
            {
                "memory_id": episode_id_by_stem["DEMO_07_sprint_retro"],
                "owner": "我",
                "counterparty": "林溪",
                "content": "预约今年年度体检并选好周末号源",
                "due_hint": "上周中前",
                "due_date": (ref_date - timedelta(days=2)).isoformat(),
                "status": "open",
                "created_at": nine_days_ago_ts,
            },
            {
                "memory_id": episode_id_by_stem["DEMO_07_sprint_retro"],
                "owner": "我",
                "counterparty": "",
                "content": "补全上一季度项目归档清单并清理临时文件",
                "due_hint": "尽快",
                "due_date": None,
                "status": "open",
                "created_at": nine_days_ago_ts,
            },
            {
                "memory_id": episode_id_by_stem["DEMO_02_product_sync"],
                "owner": "我",
                "counterparty": "",
                "content": "补齐移动端抽屉导航走查并修复构建重试超时",
                "due_hint": "本周四前",
                "due_date": (ref_date + timedelta(days=3)).isoformat(),
                "status": "open",
                "created_at": today_ts,
            },
            {
                "memory_id": episode_id_by_stem["DEMO_03_dinner_chat"],
                "owner": "我",
                "counterparty": "林溪",
                "content": "周五晚上在群里发周末 8 公里徒步路线图与集合时间",
                "due_hint": "周五晚",
                "due_date": (ref_date + timedelta(days=4)).isoformat(),
                "status": "open",
                "created_at": today_ts,
            },
            {
                "memory_id": episode_id_by_stem["DEMO_01_morning_walk"],
                "owner": "我",
                "counterparty": "",
                "content": "验证 HTTP 206 Range 音频拖动流在本地看板的表现",
                "due_hint": "今天",
                "due_date": ref_date.isoformat(),
                "status": "done",
                "created_at": today_ts - 3600,
                "updated_at": today_ts,
            },
        ]

    existing_keys: set[tuple[int | None, str]] = set()
    for mid in episode_id_by_stem.values():
        for existing in store.list_commitments_for_memory(mid):
            existing_keys.add((existing.memory_id, existing.content))

    for comm in commitments_payload:
        key = (comm["memory_id"], comm["content"])
        if key in existing_keys:
            continue
        store.add_commitment(**comm)
        existing_keys.add(key)

    # 5. 生成每日语音日记
    journals_count = _write_daily_journals(config.paths.vault, ref_date, lang=eff_lang)

    return DemoSeedReport(
        sandbox_dir=root,
        reference_date=ref_date.isoformat(),
        memories_count=len(episode_id_by_stem),
        audio_files_count=audio_count,
        commitments_count=len(commitments_payload),
        registered_voiceprints=[owner_name, friend_name],
        unknown_clusters_expected=2,
        daily_journals_count=journals_count,
    )


def seed_trilingual_demo_sandbox(
    sandbox_dir: Path,
    *,
    reference_date: date | None = None,
) -> tuple[DemoSeedReport, dict[str, tuple[Config, MemoryStore]]]:
    """生成 zh / en / ja 三语隔离 Demo 沙盒（供 Web 看板切换语言时同步切换示例记忆内容）."""
    ref = reference_date or date.today()
    zh_report = seed_demo_sandbox(sandbox_dir, reference_date=ref, lang="zh")
    locales: dict[str, tuple[Config, MemoryStore]] = {
        "zh": (build_demo_config(sandbox_dir), MemoryStore(build_demo_config(sandbox_dir).paths.memory_db))
    }
    for code in ("en", "ja"):
        sub_dir = sandbox_dir / "locales" / code
        seed_demo_sandbox(sub_dir, reference_date=ref, lang=code)
        sub_cfg = build_demo_config(sub_dir)
        locales[code] = (sub_cfg, MemoryStore(sub_cfg.paths.memory_db))
    return zh_report, locales
