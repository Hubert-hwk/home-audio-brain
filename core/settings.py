"""统一配置加载.

设计原则（对应工程铁律第 2 条）：
- 禁止在任何业务代码中硬编码路径或分隔符
- 所有路径从 .env 读取，统一用 pathlib.Path 处理
- 缺省值集中在此处，业务代码不写 magic number
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

try:
    from dotenv import load_dotenv
except ImportError:  # 允许在未装依赖时 import 本模块做静态检查
    def load_dotenv(*_args, **_kwargs):  # type: ignore[misc]
        """dotenv 缺失时的空实现."""
        return False


# 项目根目录：core/ 的上一级
PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent.parent

# 支持的归档格式
VALID_ARCHIVE_FORMATS: Final[frozenset[str]] = frozenset({"opus", "flac"})

# 支持的响度模式
VALID_LOUDNESS_MODES: Final[frozenset[str]] = frozenset({"loudnorm", "gain", "none"})

# 支持的推理设备
VALID_DEVICES: Final[frozenset[str]] = frozenset({"auto", "cpu", "cuda:0"})

# 支持的推送渠道
VALID_NOTIFY_CHANNELS: Final[frozenset[str]] = frozenset(
    {"none", "feishu", "bark", "telegram", "wecom", "webhook"}
)

# 支持的 LLM 提供商
VALID_LLM_PROVIDERS: Final[frozenset[str]] = frozenset({"cloud", "local"})

# 支持的语义向量提供方
VALID_EMBEDDING_PROVIDERS: Final[frozenset[str]] = frozenset(
    {"none", "local", "ollama", "openai"}
)


class ConfigError(ValueError):
    """配置项非法时抛出."""


def _resolve_path(raw: str) -> Path:
    """把 .env 中的路径字符串解析为绝对 Path.

    相对路径以项目根目录为基准，而不是当前工作目录，
    这样无论从哪个目录启动脚本都能定位到同一份数据。
    """
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def _get_str(key: str, default: str = "") -> str:
    value = os.getenv(key)
    return default if value is None else value.strip()


def _get_int(key: str, default: int) -> int:
    raw = os.getenv(key)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ConfigError(f"{key} 必须是整数，当前值：{raw!r}") from exc


def _get_float(key: str, default: float) -> float:
    raw = os.getenv(key)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise ConfigError(f"{key} 必须是浮点数，当前值：{raw!r}") from exc


def _get_bool(key: str, default: bool) -> bool:
    raw = os.getenv(key)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _get_choice(key: str, default: str, allowed: frozenset[str]) -> str:
    value = _get_str(key, default).lower()
    if value not in allowed:
        raise ConfigError(
            f"{key} 取值非法：{value!r}，允许值：{sorted(allowed)}"
        )
    return value


def _get_list(key: str, default: str = "") -> list[str]:
    raw = _get_str(key, default)
    return [item.strip() for item in raw.split(",") if item.strip()]


@dataclass(frozen=True, slots=True)
class PathsConfig:
    """所有数据路径."""

    inbox: Path
    archive: Path
    vault: Path
    db: Path
    models: Path
    hotwords_file: Path | None = None

    @property
    def memory_db(self) -> Path:
        """个人记忆 FTS5 索引库路径（与任务状态库同目录）."""
        return self.db.with_name("memory.db")

    @property
    def effective_hotwords_path(self) -> Path:
        """个人热词表路径（默认与任务状态库同目录下的 hotwords.txt）."""
        return self.hotwords_file or self.db.with_name("hotwords.txt")

    @property
    def voiceprints_dir(self) -> Path:
        """多人声纹库目录（存放家人/朋友/同事声纹 .npy）."""
        return self.models / "voiceprints"

    def ensure_dirs(self) -> None:
        """创建所有必需目录（幂等）."""
        for directory in (
            self.inbox,
            self.archive,
            self.vault,
            self.models,
            self.voiceprints_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)
        self.db.parent.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True, slots=True)
class StorageConfig:
    """冷热分层存储策略."""

    hot_retention_days: int
    archive_format: str
    opus_bitrate: int


@dataclass(frozen=True, slots=True)
class AudioConfig:
    """声学预处理参数."""

    highpass_hz: int
    loudness_mode: str
    loudness_target_lufs: float


@dataclass(frozen=True, slots=True)
class VadConfig:
    """语音切片参数."""

    threshold: float
    min_silence_sec: float
    min_speech_sec: float
    padding_ms: int
    max_chunk_sec: int


@dataclass(frozen=True, slots=True)
class AsrConfig:
    """ASR 与声纹."""

    device: str
    asr_model: str
    asr_use_vad: bool
    voiceprint_path: Path
    voiceprint_threshold: float
    voiceprint_unknown_floor: float
    model_idle_unload_sec: int
    ignored_speakers: list[str] = field(default_factory=list)
    speaker_split_enabled: bool = True
    speaker_split_min_sec: float = 5.0
    speaker_split_window_sec: float = 1.8
    speaker_split_hop_sec: float = 0.75
    speaker_split_threshold: float = 0.55
    speaker_split_min_subseg_sec: float = 1.2
    cache_embeddings_without_gallery: bool = True
    owner_aliases: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class LlmConfig:
    """LLM 双模路由."""

    provider: str
    cloud_base_url: str
    cloud_api_key: str
    cloud_model: str
    ollama_base_url: str
    ollama_model: str
    private_keywords: list[str] = field(default_factory=list)
    map_chunk_chars: int = 8000
    cloud_fallback_base_url: str = ""
    cloud_fallback_api_key: str = ""
    cloud_fallback_model: str = ""


@dataclass(frozen=True, slots=True)
class NotifyConfig:
    """消息推送."""

    channel: str
    feishu_webhook: str
    bark_url: str
    telegram_bot_token: str
    telegram_chat_id: str
    wecom_webhook: str = ""
    generic_webhook: str = ""
    summary_only: bool = True


@dataclass(frozen=True, slots=True)
class UsbConfig:
    """USB 设备自动拉取."""

    volume_labels: list[str] = field(default_factory=list)
    poll_interval_sec: int = 3
    notify_on_complete: bool = True
    raw_archive_dir: Path | None = None
    delete_after_verify: bool = False


@dataclass(frozen=True, slots=True)
class EmbeddingSettings:
    """本地语义向量检索配置."""

    provider: str = "none"
    model: str = "BAAI/bge-small-zh-v1.5"
    min_score: float = 0.42


@dataclass(frozen=True, slots=True)
class Config:
    """聚合配置."""

    paths: PathsConfig
    storage: StorageConfig
    audio: AudioConfig
    vad: VadConfig
    asr: AsrConfig
    llm: LlmConfig
    notify: NotifyConfig
    usb: UsbConfig
    daily_summary_time: str
    encrypt_sensitive: bool
    trace_audio_source: bool
    embedding: EmbeddingSettings = field(default_factory=EmbeddingSettings)
    web_auth_token: str = ""
    web_require_auth_for_reads: bool = False
    mcp_allow_write: bool = False


def load_config(env_file: Path | str | None = None) -> Config:
    """从 .env 加载并校验配置."""
    if env_file is None:
        env_file = PROJECT_ROOT / ".env"
    env_path = Path(env_file)
    if env_path.exists():
        load_dotenv(env_path, override=False)

    hotwords_raw = _get_str("HOTWORDS_FILE")
    paths = PathsConfig(
        inbox=_resolve_path(_get_str("INBOX_DIR", "./data/inbox")),
        archive=_resolve_path(_get_str("ARCHIVE_DIR", "./data/archive")),
        vault=_resolve_path(_get_str("VAULT_DIR", "./data/vault")),
        db=_resolve_path(_get_str("DB_PATH", "./data/tasks.db")),
        models=_resolve_path(_get_str("MODEL_DIR", "./models")),
        hotwords_file=_resolve_path(hotwords_raw) if hotwords_raw else None,
    )

    voiceprint_raw = _get_str("OWNER_VOICEPRINT", "./models/owner_voiceprint.npy")
    voiceprint_path = _resolve_path(voiceprint_raw)

    threshold = _get_float("VOICEPRINT_THRESHOLD", 0.72)
    unknown_floor = _get_float("VOICEPRINT_UNKNOWN_FLOOR", 0.55)
    if not 0.0 <= unknown_floor <= threshold <= 1.0:
        raise ConfigError(
            "声纹阈值需满足 0 <= VOICEPRINT_UNKNOWN_FLOOR "
            f"<= VOICEPRINT_THRESHOLD <= 1，当前 "
            f"floor={unknown_floor}, threshold={threshold}"
        )

    split_min_sec = _get_float("SPEAKER_SPLIT_MIN_SEC", 5.0)
    split_window_sec = _get_float("SPEAKER_SPLIT_WINDOW_SEC", 1.8)
    split_hop_sec = _get_float("SPEAKER_SPLIT_HOP_SEC", 0.75)
    split_threshold = _get_float("SPEAKER_SPLIT_THRESHOLD", 0.55)
    split_min_subseg_sec = _get_float("SPEAKER_SPLIT_MIN_SUBSEG_SEC", 1.2)
    if split_window_sec <= 0.0 or split_hop_sec <= 0.0:
        raise ConfigError(
            f"SCD 滑窗参数必须为正数，当前 window={split_window_sec}, hop={split_hop_sec}"
        )
    if split_min_sec <= 0.0 or split_min_subseg_sec <= 0.0:
        raise ConfigError(
            f"SCD 时长参数必须为正数，当前 min_sec={split_min_sec}, min_subseg={split_min_subseg_sec}"
        )
    if not 0.0 < split_threshold < 1.0:
        raise ConfigError(
            f"SPEAKER_SPLIT_THRESHOLD 必须位于 (0, 1)，当前 {split_threshold}"
        )

    daily_time = _get_str("DAILY_SUMMARY_TIME", "22:30")

    return Config(
        paths=paths,
        storage=StorageConfig(
            hot_retention_days=_get_int("HOT_RETENTION_DAYS", 30),
            archive_format=_get_choice(
                "ARCHIVE_FORMAT", "opus", VALID_ARCHIVE_FORMATS
            ),
            opus_bitrate=_get_int("ARCHIVE_OPUS_BITRATE", 32),
        ),
        audio=AudioConfig(
            highpass_hz=_get_int("HIGHPASS_HZ", 85),
            loudness_mode=_get_choice("LOUDNESS_MODE", "loudnorm", VALID_LOUDNESS_MODES),
            loudness_target_lufs=_get_float("LOUDNESS_TARGET_LUFS", -16.0),
        ),
        vad=VadConfig(
            threshold=_get_float("VAD_THRESHOLD", 0.5),
            min_silence_sec=_get_float("VAD_MIN_SILENCE_SEC", 0.5),
            min_speech_sec=_get_float("VAD_MIN_SPEECH_SEC", 0.25),
            padding_ms=_get_int("VAD_PADDING_MS", 250),
            max_chunk_sec=_get_int("VAD_MAX_CHUNK_SEC", 30),
        ),
        asr=AsrConfig(
            device=_get_choice("INFER_DEVICE", "auto", VALID_DEVICES),
            asr_model=_get_str("ASR_MODEL", "FunAudioLLM/SenseVoiceSmall"),
            asr_use_vad=_get_bool("ASR_USE_VAD", False),
            voiceprint_path=voiceprint_path,
            voiceprint_threshold=threshold,
            voiceprint_unknown_floor=unknown_floor,
            model_idle_unload_sec=_get_int("MODEL_IDLE_UNLOAD_SEC", 300),
            ignored_speakers=_get_list("IGNORED_SPEAKERS"),
            speaker_split_enabled=_get_bool("SPEAKER_SPLIT_ENABLED", True),
            speaker_split_min_sec=split_min_sec,
            speaker_split_window_sec=split_window_sec,
            speaker_split_hop_sec=split_hop_sec,
            speaker_split_threshold=split_threshold,
            speaker_split_min_subseg_sec=split_min_subseg_sec,
            cache_embeddings_without_gallery=_get_bool("CACHE_EMBEDDINGS_WITHOUT_GALLERY", True),
            owner_aliases=_get_list("OWNER_ALIASES"),
        ),
        llm=LlmConfig(
            provider=_get_choice("LLM_PROVIDER", "cloud", VALID_LLM_PROVIDERS),
            cloud_base_url=_get_str("CLOUD_BASE_URL", "https://api.deepseek.com/v1"),
            cloud_api_key=_get_str("CLOUD_API_KEY"),
            cloud_model=_get_str("CLOUD_MODEL", "deepseek-chat"),
            ollama_base_url=_get_str("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
            ollama_model=_get_str("OLLAMA_MODEL", "qwen2.5:7b"),
            private_keywords=_get_list("PRIVATE_KEYWORDS"),
            map_chunk_chars=_get_int("MAP_CHUNK_CHARS", 8000),
            cloud_fallback_base_url=_get_str("CLOUD_FALLBACK_BASE_URL"),
            cloud_fallback_api_key=_get_str("CLOUD_FALLBACK_API_KEY"),
            cloud_fallback_model=_get_str("CLOUD_FALLBACK_MODEL"),
        ),
        notify=NotifyConfig(
            channel=_get_choice("NOTIFY_CHANNEL", "none", VALID_NOTIFY_CHANNELS),
            feishu_webhook=_get_str("FEISHU_WEBHOOK"),
            bark_url=_get_str("BARK_URL"),
            telegram_bot_token=_get_str("TELEGRAM_BOT_TOKEN"),
            telegram_chat_id=_get_str("TELEGRAM_CHAT_ID"),
            wecom_webhook=_get_str("WECOM_WEBHOOK"),
            generic_webhook=_get_str("GENERIC_WEBHOOK"),
            summary_only=_get_bool("NOTIFY_SUMMARY_ONLY", True),
        ),
        usb=UsbConfig(
            volume_labels=_get_list("USB_VOLUME_LABELS"),
            poll_interval_sec=_get_int("USB_POLL_INTERVAL_SEC", 3),
            notify_on_complete=_get_bool("USB_NOTIFY_ON_COMPLETE", True),
            raw_archive_dir=(
                _resolve_path(_get_str("USB_RAW_ARCHIVE_DIR"))
                if _get_str("USB_RAW_ARCHIVE_DIR")
                else None
            ),
            delete_after_verify=_get_bool("USB_DELETE_AFTER_VERIFY", False),
        ),
        daily_summary_time=daily_time,
        encrypt_sensitive=_get_bool("ENCRYPT_SENSITIVE", False),
        trace_audio_source=_get_bool("TRACE_AUDIO_SOURCE", True),
        embedding=EmbeddingSettings(
            provider=_get_choice("EMBEDDING_PROVIDER", "none", VALID_EMBEDDING_PROVIDERS),
            model=_get_str("EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5"),
            min_score=_get_float("EMBEDDING_MIN_SCORE", 0.42),
        ),
        web_auth_token=_get_str("WEB_AUTH_TOKEN"),
        web_require_auth_for_reads=_get_bool("WEB_REQUIRE_AUTH_FOR_READS", False),
        mcp_allow_write=_get_bool("MCP_ALLOW_WRITE", False),
    )


def resolve_device(preference: str) -> str:
    """把 auto 解析为实际可用设备（工程铁律第 4 条：自动降级）.

    无 torch 或无 CUDA 时一律回落 CPU，保证跨平台可跑。
    """
    if preference != "auto":
        return preference
    try:
        import torch  # noqa: PLC0415 — 延迟导入避免拖慢启动

        if torch.cuda.is_available():
            return "cuda:0"
    except ImportError:
        pass
    return "cpu"
