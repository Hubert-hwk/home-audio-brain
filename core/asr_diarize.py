"""VAD 切片、ASR 转写与三态声纹分离.

流水线：
1. 读取 16kHz 单声道 WAV
2. VAD 切分（Silero VAD 或 FunASR fsmn-vad）
3. 边界保护：前后 250ms padding + 重叠合并 + 超长段等分（复用 audio_utils）
4. 逐段 ASR 识别（SenseVoiceSmall）+ 标签清理
5. 声纹特征提取（CAM++）+ 余弦相似度三态判定（ADR-003）：
   - sim >= VOICEPRINT_THRESHOLD       -> [我]
   - UNKNOWN_FLOOR <= sim < THRESHOLD  -> [UNKNOWN]
   - sim < VOICEPRINT_UNKNOWN_FLOOR    -> [他人]
   未注册个人声纹时，全部标记为 [UNKNOWN]，不阻塞转写主流程。
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

import numpy as np

from core.audio_utils import (
    SpeechSegment,
    apply_padding,
    load_mono,
    merge_overlapping,
    slice_audio,
    split_long_segments,
)
from core.model_manager import ModelManager
from core.settings import AsrConfig, VadConfig

logger = logging.getLogger(__name__)

# SenseVoice 输出的语言/情感/事件控制标签，例如 <|zh|><|NEUTRAL|><|Speech|><|woitn|>
_SENSEVOICE_TAG_RE: Final[re.Pattern[str]] = re.compile(r"<\|[^|]+?\|>")

# 提取声纹的最短有效语音时长（秒），太短的拟声词声纹特征不可靠
_MIN_VOICEPRINT_SEC: Final[float] = 0.6

# 滑窗 RMS 静音门控（dBFS），低于此值跳过 CAM++，避免放大底噪诱发假变点
_SCD_MIN_RMS_DB: Final[float] = -45.0

# SCD 变点吸附能量谷时的搜索半径与短帧长度
_SCD_VALLEY_RADIUS_SEC: Final[float] = 0.35
_SCD_VALLEY_FRAME_MS: Final[float] = 30.0

# 默认 ASR 采样率
_ASR_SAMPLE_RATE: Final[int] = 16_000

# 多姿态声纹原型默认超参（最多保留 3 个代表性声学姿态：如安静近讲 / 嘈杂社交 / 远讲）
MAX_VOICEPRINT_PROTOTYPES: Final[int] = 3
PROTOTYPE_MERGE_SIM: Final[float] = 0.78
MAX_PROTOTYPE_PRIOR_WEIGHT: Final[int] = 100


class DiarizeError(RuntimeError):
    """ASR 或声纹推理失败."""


class SpeakerLabel(StrEnum):
    """三态说话人标签（ADR-003）."""

    OWNER = "我"
    UNKNOWN = "UNKNOWN"
    OTHER = "他人"


@dataclass(frozen=True, slots=True)
class Utterance:
    """带时间戳与说话人标签的一句转写."""

    start_sec: float
    end_sec: float
    text: str
    speaker: SpeakerLabel | str
    similarity: float | None = None
    embedding: np.ndarray | None = None

    @property
    def speaker_name(self) -> str:
        return self.speaker.value if isinstance(self.speaker, SpeakerLabel) else str(self.speaker)

    def format_line(self) -> str:
        """格式化为 Markdown / LLM 友好的单行文本."""
        ts = format_timestamp(self.start_sec)
        return f"[{ts}] [{self.speaker_name}] {self.text}"


@dataclass(frozen=True, slots=True)
class DiarizeResult:
    """整段音频的转写与声纹结果."""

    utterances: list[Utterance]
    duration_sec: float
    voiceprint_enabled: bool

    def to_transcript(
        self,
        *,
        ignored_speakers: list[str] | tuple[str, ...] | set[str] | None = None,
    ) -> str:
        """拼接完整转写文本（可按 ignored_speakers 过滤公交报站等环境广播）."""
        ignore_set = {s.strip() for s in (ignored_speakers or ()) if s.strip()}
        return "\n".join(
            u.format_line()
            for u in self.utterances
            if u.text.strip() and u.speaker_name not in ignore_set
        )


# ---------- 纯函数工具（不依赖模型，纯 CPU 可测）----------


def format_timestamp(seconds: float) -> str:
    """把秒数格式化为 MM:SS（满 1 小时为 HH:MM:SS）."""
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def strip_sensevoice_tags(raw_text: str) -> str:
    """清理 SenseVoice 控制标签，保留可读文本."""
    if not raw_text:
        return ""
    try:
        from funasr.utils.postprocess_utils import (  # type: ignore[import-not-found]
            rich_transcription_postprocess,
        )

        cleaned = str(rich_transcription_postprocess(raw_text))
    except Exception:  # noqa: BLE001 — 未装 funasr 时走正则兜底
        cleaned = raw_text
    cleaned = _SENSEVOICE_TAG_RE.sub("", cleaned)
    return " ".join(cleaned.split()).strip()


def normalize_embedding(vector: np.ndarray) -> np.ndarray:
    """将声纹向量展平并 L2 归一化为 float32 一维数组."""
    arr = np.asarray(vector, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        raise ValueError("声纹向量为空")
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        raise ValueError("声纹向量全零，无法归一化")
    return arr / norm


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """计算两个向量的余弦相似度，范围 [-1.0, 1.0]."""
    va = np.asarray(a, dtype=np.float32).reshape(-1)
    vb = np.asarray(b, dtype=np.float32).reshape(-1)
    if va.shape != vb.shape or va.size == 0:
        raise ValueError(f"向量维度不匹配：{va.shape} vs {vb.shape}")
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom <= 1e-12:
        return 0.0
    score = float(np.dot(va, vb) / denom)
    return max(-1.0, min(1.0, score))


def classify_speaker(
    similarity: float | None,
    *,
    threshold: float,
    unknown_floor: float,
) -> SpeakerLabel:
    """三态声纹判定（ADR-003）."""
    if similarity is None:
        return SpeakerLabel.UNKNOWN
    if similarity >= threshold:
        return SpeakerLabel.OWNER
    if similarity >= unknown_floor:
        return SpeakerLabel.UNKNOWN
    return SpeakerLabel.OTHER


def speaker_similarity(embedding: np.ndarray, ref: np.ndarray) -> float:
    """计算待测声纹与单个原型 (D,) 或多姿态原型矩阵 (K, D) 的最大余弦相似度."""
    va = normalize_embedding(embedding)
    arr = np.asarray(ref, dtype=np.float32)
    if arr.ndim == 1:
        return cosine_similarity(va, arr)
    if arr.ndim == 2:
        if arr.shape[0] == 0 or arr.shape[1] != va.size:
            raise ValueError(f"多原型矩阵维度不匹配：{arr.shape} vs ({va.size},)")
        scores = arr @ va
        return max(-1.0, min(1.0, float(np.max(scores))))
    raise ValueError(f"不支持的声纹张量维度：{arr.shape}")


def load_owner_voiceprint(path: Path) -> np.ndarray | None:
    """加载已注册的个人声纹主向量（1D 全局质心，不存在返回 None）."""
    if not path.is_file():
        return None
    raw = np.load(str(path))
    if raw.ndim == 2 and raw.shape[0] >= 1:
        return normalize_embedding(raw[0])
    return normalize_embedding(raw)


def load_voiceprint_prototypes(path: Path) -> tuple[np.ndarray | None, list[int], bool]:
    """加载声纹的多姿态子原型矩阵 (K, D)、各原型样本数与 ignored 标记.

    100% 向后兼容旧版单向量 .npy（无 prototypes 元数据时自动退化为 K=1）。
    """
    base_vec = load_owner_voiceprint(path)
    if base_vec is None:
        return None, [], False

    meta_path = path.with_suffix(".meta.json")
    ignored = False
    fallback_count = 1
    protos: list[np.ndarray] = []
    counts: list[int] = []

    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            ignored = bool(meta.get("ignored", False))
            fallback_count = max(1, int(meta.get("sample_count", 1)))
            raw_protos = meta.get("prototypes")
            if isinstance(raw_protos, list):
                for item in raw_protos[:MAX_VOICEPRINT_PROTOTYPES]:
                    if not isinstance(item, dict):
                        continue
                    vec_raw = item.get("vector")
                    if not isinstance(vec_raw, list) or len(vec_raw) != base_vec.size:
                        continue
                    try:
                        p_vec = normalize_embedding(np.asarray(vec_raw, dtype=np.float32))
                    except ValueError:
                        continue
                    p_cnt = max(1, int(item.get("count", 1)))
                    protos.append(p_vec)
                    counts.append(p_cnt)
        except (OSError, ValueError, TypeError):
            protos = []
            counts = []

    if not protos:
        return base_vec[None, :], [fallback_count], ignored
    return np.stack(protos, axis=0), counts, ignored


def update_prototypes(
    existing_protos: np.ndarray | None,
    existing_counts: list[int],
    new_embeddings: list[np.ndarray],
    *,
    max_prototypes: int = MAX_VOICEPRINT_PROTOTYPES,
    merge_sim_threshold: float = PROTOTYPE_MERGE_SIM,
    max_prior_weight: int = MAX_PROTOTYPE_PRIOR_WEIGHT,
) -> tuple[np.ndarray, list[int]]:
    """在线更新多姿态声纹子原型（同姿态阻尼融合、异姿态自动分裂、满载合并最相近对）."""
    if not new_embeddings:
        raise ValueError("new_embeddings 不能为空")
    cap = max(1, int(max_prototypes))
    normed_new = [normalize_embedding(e) for e in new_embeddings]

    # 1. 批次内预提取子模态（支持单次传入多段不同声学环境的干声）
    batch_modes: list[tuple[int, np.ndarray]] = []
    for vec in normed_new:
        if not batch_modes:
            batch_modes.append((1, vec))
            continue
        best_idx = max(
            range(len(batch_modes)),
            key=lambda i: cosine_similarity(batch_modes[i][1], vec),
        )
        if cosine_similarity(batch_modes[best_idx][1], vec) >= merge_sim_threshold:
            c_old, v_old = batch_modes[best_idx]
            v_merged = normalize_embedding(v_old * float(c_old) + vec)
            batch_modes[best_idx] = (c_old + 1, v_merged)
        else:
            batch_modes.append((1, vec))

    def _compress_modes(modes: list[tuple[int, np.ndarray]]) -> list[tuple[int, np.ndarray]]:
        out = list(modes)
        while len(out) > cap:
            best_pair = (0, 1)
            best_pair_sim = -2.0
            for i in range(len(out)):
                for j in range(i + 1, len(out)):
                    s = cosine_similarity(out[i][1], out[j][1])
                    if s > best_pair_sim:
                        best_pair_sim = s
                        best_pair = (i, j)
            ia, ib = best_pair
            ca, va = out[ia]
            cb, vb = out[ib]
            wa = float(min(max(1, ca), max_prior_weight))
            wb = float(min(max(1, cb), max_prior_weight))
            v_ab = normalize_embedding(va * wa + vb * wb)
            out[ia] = (ca + cb, v_ab)
            out.pop(ib)
        return out

    batch_modes = _compress_modes(batch_modes)

    # 2. 与既有子原型池融合或分裂
    pool: list[tuple[int, np.ndarray]] = []
    if existing_protos is not None and existing_protos.size > 0:
        arr = (
            existing_protos[None, :]
            if existing_protos.ndim == 1
            else np.asarray(existing_protos, dtype=np.float32)
        )
        for idx in range(arr.shape[0]):
            cnt = existing_counts[idx] if idx < len(existing_counts) else 1
            try:
                pool.append((max(1, int(cnt)), normalize_embedding(arr[idx])))
            except ValueError:
                continue

    for m_cnt, m_vec in batch_modes:
        if not pool or pool[0][1].size != m_vec.size:
            if pool and pool[0][1].size != m_vec.size:
                pool.clear()
            pool.append((m_cnt, m_vec))
            continue
        best_j = max(
            range(len(pool)),
            key=lambda j: cosine_similarity(pool[j][1], m_vec),
        )
        if cosine_similarity(pool[best_j][1], m_vec) >= merge_sim_threshold:
            old_c, old_v = pool[best_j]
            eff_old_w = float(min(max(1, old_c), max_prior_weight))
            merged_v = normalize_embedding(old_v * eff_old_w + m_vec * float(m_cnt))
            pool[best_j] = (old_c + m_cnt, merged_v)
        else:
            pool.append((m_cnt, m_vec))
            pool = _compress_modes(pool)

    pool.sort(key=lambda item: item[0], reverse=True)
    return np.stack([v for _, v in pool], axis=0), [int(c) for c, _ in pool]


def load_voiceprint_gallery(
    owner_path: Path,
    gallery_dir: Path | None = None,
) -> dict[str, np.ndarray]:
    """加载完整声纹库：{说话人名称: 多姿态原型矩阵 (K, D)}.

    - owner_path（如 models/owner_voiceprint.npy）映射为 "我"
    - gallery_dir（默认 owner_path 同级 voiceprints/）下每个 <姓名>.npy 映射为 <姓名>
    """
    gallery: dict[str, np.ndarray] = {}
    owner_protos, _, _ = load_voiceprint_prototypes(owner_path)
    if owner_protos is not None:
        gallery[SpeakerLabel.OWNER.value] = owner_protos

    target_dir = gallery_dir or (owner_path.parent / "voiceprints")
    if target_dir.is_dir():
        for npy_file in sorted(target_dir.glob("*.npy")):
            name = npy_file.stem.strip()
            if not name or name in gallery:
                continue
            try:
                protos, _, _ = load_voiceprint_prototypes(npy_file)
                if protos is not None:
                    gallery[name] = protos
            except Exception as exc:  # noqa: BLE001 — 损坏的单个声纹不影响整体
                logger.warning("跳过无效声纹文件 %s：%s", npy_file.name, exc)
    return gallery


def load_ignored_voiceprint_profiles(
    owner_path: Path,
    gallery_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """列出所有标记为环境音/广播屏蔽（ignored=True）的声纹档案元数据."""
    target_dir = gallery_dir or (owner_path.parent / "voiceprints")
    if not target_dir.is_dir():
        return []
    profiles: list[dict[str, Any]] = []
    for npy_file in sorted(target_dir.glob("*.npy")):
        if npy_file.is_symlink():
            continue
        name = npy_file.stem.strip()
        if not name or name == SpeakerLabel.OWNER.value:
            continue
        try:
            protos, counts, ignored = load_voiceprint_prototypes(npy_file)
        except Exception:  # noqa: BLE001
            continue
        if protos is None or not ignored:
            continue
        profiles.append(
            {
                "name": name,
                "sample_count": int(sum(counts)),
                "prototype_count": int(protos.shape[0]),
            }
        )
    return profiles


def load_effective_ignored_speakers(
    asr_config: AsrConfig,
    gallery_dir: Path | None = None,
) -> set[str]:
    """合并配置项 IGNORED_SPEAKERS 与声纹库中标记为 ignored=True 的环境声纹名."""
    names = {s.strip() for s in asr_config.ignored_speakers if s.strip()}
    for prof in load_ignored_voiceprint_profiles(asr_config.voiceprint_path, gallery_dir):
        names.add(str(prof["name"]))
    names.discard(SpeakerLabel.OWNER.value)
    return names


def remove_ignored_voiceprint_profile(
    name: str,
    asr_config: AsrConfig,
    gallery_dir: Path | None = None,
) -> bool:
    """安全移除一条环境音/广播屏蔽声纹（严格校验路径锚定与 ignored=True 标志，绝不误删真人声纹）."""
    clean = (name or "").strip()
    if not clean or clean in {SpeakerLabel.OWNER.value, "我本人"}:
        raise ValueError("非法的环境声纹名称")
    vp_dir = (gallery_dir or (asr_config.voiceprint_path.parent / "voiceprints")).resolve()
    if not vp_dir.is_dir():
        return False

    safe_name = re.sub(r'[\\/:*?"<>|\s]+', "_", clean).strip("_")
    if not safe_name:
        raise ValueError("非法的环境声纹名称")
    npy_path = (vp_dir / f"{safe_name}.npy").resolve()
    if not npy_path.is_relative_to(vp_dir) or npy_path.is_symlink():
        raise PermissionError("拒绝访问越界或符号链接声纹路径")
    if not npy_path.is_file():
        return False

    meta_path = npy_path.with_suffix(".meta.json")
    is_ignored = False
    if meta_path.is_file() and not meta_path.is_symlink():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            is_ignored = bool(meta.get("ignored", False))
        except (OSError, ValueError, TypeError):
            is_ignored = False
    if not is_ignored:
        raise PermissionError(f"声纹 {clean!r} 不是环境音屏蔽档案，禁止通过解除屏蔽接口删除真人声纹")

    npy_path.unlink(missing_ok=True)
    if meta_path.is_file() and not meta_path.is_symlink():
        meta_path.unlink(missing_ok=True)
    return True


def match_speaker(
    embedding: np.ndarray | None,
    gallery: dict[str, np.ndarray],
    *,
    threshold: float,
    unknown_floor: float,
) -> tuple[SpeakerLabel | str, float | None]:
    """在多人（多姿态原型）声纹库中执行三态匹配.

    兼容 gallery 值为 1D 单向量 (D,) 或 2D 多原型矩阵 (K, D)，返回 (SpeakerLabel 或姓名, 最高余弦相似度)。
    """
    if embedding is None or not gallery:
        return SpeakerLabel.UNKNOWN, None

    best_name: str | None = None
    best_sim = -1.0
    for name, ref_vec in gallery.items():
        sim = speaker_similarity(embedding, ref_vec)
        if sim > best_sim:
            best_sim = sim
            best_name = name

    if best_name is not None and best_sim >= threshold:
        if best_name == SpeakerLabel.OWNER.value:
            return SpeakerLabel.OWNER, best_sim
        return best_name, best_sim
    if best_sim >= unknown_floor:
        return SpeakerLabel.UNKNOWN, best_sim
    return SpeakerLabel.OTHER, best_sim


def save_owner_voiceprint(path: Path, embedding: np.ndarray) -> Path:
    """归一化并保存个人声纹向量（.npy）."""
    normed = normalize_embedding(embedding)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(path), normed)
    logger.info("已保存个人声纹：%s（维度=%d）", path, normed.size)
    return path


def average_embeddings(embeddings: list[np.ndarray]) -> tuple[np.ndarray, float]:
    """合并多段语音的声纹向量，返回 (均值归一化向量, 内部平均一致性余弦分)."""
    if not embeddings:
        raise ValueError("没有可用于合成声纹的有效片段")
    normed = [normalize_embedding(emb) for emb in embeddings]
    mean_vec = normalize_embedding(np.mean(np.stack(normed, axis=0), axis=0))
    consistency = float(
        np.mean([cosine_similarity(vec, mean_vec) for vec in normed])
    )
    return mean_vec, consistency


def _window_rms_db(chunk: np.ndarray) -> float:
    """计算音频短窗的 RMS 响度（dBFS），空窗或静音返回 -120.0."""
    if chunk.size == 0:
        return -120.0
    arr = np.asarray(chunk, dtype=np.float32)
    rms = float(np.sqrt(np.mean(arr * arr)))
    if rms <= 1e-6:
        return -120.0
    return float(20.0 * np.log10(rms))


def snap_to_energy_valley(
    audio: np.ndarray,
    approx_sec: float,
    *,
    sample_rate: int,
    search_radius_sec: float = _SCD_VALLEY_RADIUS_SEC,
    frame_ms: float = _SCD_VALLEY_FRAME_MS,
) -> float:
    """在近似切点附近寻找 30ms 短帧 RMS 最低点（能量谷），避免截断字词."""
    total_sec = len(audio) / float(sample_rate) if len(audio) else 0.0
    if total_sec <= 0.0:
        return 0.0
    center = max(0.0, min(total_sec, approx_sec))
    lo = max(0.0, center - search_radius_sec)
    hi = min(total_sec, center + search_radius_sec)
    frame_samples = max(1, int(round(sample_rate * frame_ms / 1000.0)))
    step_samples = max(1, frame_samples // 2)
    s_idx = int(round(lo * sample_rate))
    e_idx = int(round(hi * sample_rate))
    if e_idx - s_idx < frame_samples:
        return center

    best_pos = s_idx + (e_idx - s_idx) // 2
    best_energy = float("inf")
    for pos in range(s_idx, e_idx - frame_samples + 1, step_samples):
        frame = audio[pos : pos + frame_samples]
        energy = float(np.mean(frame * frame))
        if energy < best_energy:
            best_energy = energy
            best_pos = pos + frame_samples // 2
    return best_pos / float(sample_rate)


def find_speaker_change_points(
    window_times: list[float],
    window_embeddings: list[np.ndarray],
    window_labels: list[str] | None = None,
    *,
    gallery: dict[str, np.ndarray] | None = None,
    voiceprint_threshold: float = 0.72,
    voiceprint_unknown_floor: float = 0.55,
    threshold: float = 0.55,
    min_subseg_sec: float = 1.2,
    total_duration_sec: float = 0.0,
) -> list[float]:
    """根据滑窗声纹序列检测说话人变点（双侧 2 窗共识 + 迟滞极小值 + 共识标签佐证）.

    返回相对于片段起点的候选切点秒数列表（严格递增）。
    """
    n = min(len(window_times), len(window_embeddings))
    if n < 2:
        return []

    normed = [normalize_embedding(v) for v in window_embeddings[:n]]
    scores: list[tuple[int, float]] = []
    edge_boost = min(0.95, threshold + 0.08)

    for i in range(n - 1):
        left_slice = normed[max(0, i - 1) : i + 1]
        right_slice = normed[i + 1 : min(n, i + 3)]
        left_mean = normalize_embedding(np.mean(np.stack(left_slice, axis=0), axis=0))
        right_mean = normalize_embedding(np.mean(np.stack(right_slice, axis=0), axis=0))
        sim = cosine_similarity(left_mean, right_mean)

        is_change = sim < threshold
        lbl_l: str | None = None
        lbl_r: str | None = None
        if gallery:
            ml, _ = match_speaker(
                left_mean,
                gallery,
                threshold=voiceprint_threshold,
                unknown_floor=voiceprint_unknown_floor,
            )
            mr, _ = match_speaker(
                right_mean,
                gallery,
                threshold=voiceprint_threshold,
                unknown_floor=voiceprint_unknown_floor,
            )
            lbl_l = ml.value if isinstance(ml, SpeakerLabel) else str(ml)
            lbl_r = mr.value if isinstance(mr, SpeakerLabel) else str(mr)
        elif window_labels is not None and len(window_labels) >= n:
            lbl_l = window_labels[i]
            lbl_r = window_labels[i + 1]

        if lbl_l is not None and lbl_r is not None:
            known_l = lbl_l not in {"", SpeakerLabel.UNKNOWN.value, SpeakerLabel.OTHER.value}
            known_r = lbl_r not in {"", SpeakerLabel.UNKNOWN.value, SpeakerLabel.OTHER.value}
            if known_l and known_r:
                if lbl_l == lbl_r:
                    # 两侧共识均值均高置信度指向同一已知说话人时抑制误切（平滑单窗笑声/停顿抖动）
                    is_change = False
                elif sim < edge_boost:
                    # 两侧共识均值高置信度指向不同已知说话人且在边缘阈值带，允许切分
                    is_change = True

        if is_change:
            scores.append((i, sim))

    if not scores:
        return []

    # 迟滞聚合：把连续的低分变点簇合并，仅取每簇相似度最低的边界
    clusters: list[list[tuple[int, float]]] = [[scores[0]]]
    for item in scores[1:]:
        if item[0] == clusters[-1][-1][0] + 1:
            clusters[-1].append(item)
        else:
            clusters.append([item])

    raw_cuts: list[float] = []
    for cluster in clusters:
        best_idx, _ = min(cluster, key=lambda pair: pair[1])
        cut_t = 0.5 * (window_times[best_idx] + window_times[best_idx + 1])
        raw_cuts.append(cut_t)

    # 强制最小子段时长
    accepted: list[float] = []
    prev = 0.0
    end_bound = total_duration_sec if total_duration_sec > 0.0 else (window_times[-1] + min_subseg_sec)
    for cut in sorted(raw_cuts):
        if cut - prev < min_subseg_sec:
            continue
        if end_bound - cut < min_subseg_sec:
            continue
        accepted.append(cut)
        prev = cut
    return accepted


# ---------- 模型调用适配层 ----------


def detect_speech_segments(
    audio: np.ndarray,
    *,
    sample_rate: int,
    vad_config: VadConfig,
    manager: ModelManager,
) -> list[SpeechSegment]:
    """运行 VAD 并做 padding / 合并 / 超长等分."""
    duration_sec = len(audio) / float(sample_rate) if len(audio) else 0.0
    if duration_sec <= 0.0:
        return []

    vad_model, backend = manager.get_vad()
    raw_segments: list[SpeechSegment] = []

    if backend == "silero":
        import torch  # noqa: PLC0415
        from silero_vad import (  # type: ignore[import-not-found]  # noqa: PLC0415
            get_speech_timestamps,
        )

        tensor = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))
        stamps = get_speech_timestamps(
            tensor,
            vad_model,
            sampling_rate=sample_rate,
            threshold=vad_config.threshold,
            min_speech_duration_ms=int(vad_config.min_speech_sec * 1000),
            min_silence_duration_ms=int(vad_config.min_silence_sec * 1000),
        )
        for item in stamps:
            raw_segments.append(
                SpeechSegment(
                    start_sec=float(item["start"]) / sample_rate,
                    end_sec=float(item["end"]) / sample_rate,
                )
            )
    elif backend == "funasr_fsmn":
        result = vad_model.generate(input=audio)
        pairs = _extract_fsmn_pairs(result)
        for start_ms, end_ms in pairs:
            seg = SpeechSegment(start_sec=start_ms / 1000.0, end_sec=end_ms / 1000.0)
            if seg.duration_sec >= vad_config.min_speech_sec:
                raw_segments.append(seg)
    elif backend == "callable":
        # 供单元测试直接注入自定义 VAD 函数
        raw_segments = list(vad_model(audio, sample_rate))
    else:
        raise DiarizeError(f"不支持的 VAD 后端：{backend}")

    if not raw_segments:
        return []

    # 合并间隔小于 min_silence_sec 的近邻语音段
    raw_segments = _merge_short_gaps(raw_segments, vad_config.min_silence_sec)
    # 边界保护（ADR-004）：前后加 padding 并合并新重叠
    padded = apply_padding(
        raw_segments,
        padding_ms=vad_config.padding_ms,
        total_duration_sec=duration_sec,
    )
    # 超长段等分，防显存/内存溢出
    return split_long_segments(padded, max_chunk_sec=float(vad_config.max_chunk_sec))


def _extract_fsmn_pairs(result: Any) -> list[tuple[float, float]]:
    """从 FunASR fsmn-vad 输出中提取 [(start_ms, end_ms), ...]."""
    if not result:
        return []
    first = result[0]
    raw_val = first.get("value", []) if isinstance(first, dict) else []
    pairs: list[tuple[float, float]] = []
    for item in raw_val:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            pairs.append((float(item[0]), float(item[1])))
    return pairs


def _merge_short_gaps(
    segments: list[SpeechSegment], min_silence_sec: float
) -> list[SpeechSegment]:
    """合并静音间隔小于 min_silence_sec 的相邻段."""
    ordered = merge_overlapping(segments)
    if not ordered or min_silence_sec <= 0:
        return ordered
    merged = [ordered[0]]
    for seg in ordered[1:]:
        prev = merged[-1]
        if seg.start_sec - prev.end_sec < min_silence_sec:
            merged[-1] = SpeechSegment(start_sec=prev.start_sec, end_sec=seg.end_sec)
        else:
            merged.append(seg)
    return merged


def recognize_chunk(
    chunk: np.ndarray,
    *,
    manager: ModelManager,
    language: str = "auto",
) -> str:
    """对单个 16kHz 音频片段做 ASR 识别，返回清理后的文本."""
    if chunk.size == 0:
        return ""
    asr_model, backend = manager.get_asr()
    if backend == "callable":
        return strip_sensevoice_tags(str(asr_model(chunk)))
    if backend != "funasr":
        raise DiarizeError(f"不支持的 ASR 后端：{backend}")

    result = asr_model.generate(
        input=chunk,
        cache={},
        language=language,
        use_itn=True,
        batch_size_s=60,
    )
    if not result:
        return ""
    first = result[0]
    raw_text = first.get("text", "") if isinstance(first, dict) else str(first)
    return strip_sensevoice_tags(raw_text)


def extract_embedding(
    chunk: np.ndarray,
    *,
    manager: ModelManager,
) -> np.ndarray | None:
    """提取单段音频的声纹向量（CAM++），过短或异常返回 None."""
    if chunk.size == 0:
        return None
    speaker_model, backend = manager.get_speaker()
    if backend == "callable":
        vec = speaker_model(chunk)
        return None if vec is None else normalize_embedding(np.asarray(vec))
    if backend != "funasr_campplus":
        raise DiarizeError(f"不支持的声纹后端：{backend}")

    result = speaker_model.generate(input=chunk)
    if not result:
        return None
    first = result[0]
    emb = first.get("spk_embedding") if isinstance(first, dict) else None
    if emb is None:
        return None
    if hasattr(emb, "detach"):
        emb = emb.detach().cpu().numpy()
    try:
        return normalize_embedding(np.asarray(emb))
    except ValueError:
        return None


def split_segment_by_speaker(
    audio: np.ndarray,
    seg: SpeechSegment,
    *,
    sample_rate: int,
    asr_config: AsrConfig,
    gallery: dict[str, np.ndarray],
    manager: ModelManager,
) -> list[SpeechSegment]:
    """对长 VAD 片段执行滑窗声纹变点检测并吸附 RMS 能量谷二次切分."""
    if not asr_config.speaker_split_enabled or seg.duration_sec < asr_config.speaker_split_min_sec:
        return [seg]

    win_sec = max(0.8, asr_config.speaker_split_window_sec)
    hop_sec = max(0.25, asr_config.speaker_split_hop_sec)
    min_subseg = max(0.6, asr_config.speaker_split_min_subseg_sec)

    seg_audio = slice_audio(audio, seg, sample_rate=sample_rate)
    seg_dur = len(seg_audio) / float(sample_rate) if len(seg_audio) else 0.0
    if seg_dur < asr_config.speaker_split_min_sec:
        return [seg]

    starts: list[float] = []
    t = 0.0
    while t + win_sec <= seg_dur + 1e-6:
        starts.append(t)
        t += hop_sec
    if starts and seg_dur - (starts[-1] + win_sec) >= 0.8:
        starts.append(max(0.0, seg_dur - win_sec))
    if len(starts) < 2:
        return [seg]

    window_times: list[float] = []
    window_embs: list[np.ndarray] = []

    for ws in starts:
        we = min(seg_dur, ws + win_sec)
        w_chunk = seg_audio[int(round(ws * sample_rate)) : int(round(we * sample_rate))]
        if w_chunk.size < int(_MIN_VOICEPRINT_SEC * sample_rate):
            continue
        if _window_rms_db(w_chunk) < _SCD_MIN_RMS_DB:
            continue
        try:
            emb = extract_embedding(w_chunk, manager=manager)
        except Exception as exc:  # noqa: BLE001 — 单测未注入 speaker 模型时降级并记录
            if gallery:
                logger.warning("SCD 滑窗声纹提取异常，降级为整段处理：%s", exc)
            return [seg]
        if emb is None:
            continue
        window_times.append(0.5 * (ws + we))
        window_embs.append(emb)

    if len(window_embs) < 2:
        return [seg]

    cuts = find_speaker_change_points(
        window_times,
        window_embs,
        gallery=gallery or None,
        voiceprint_threshold=asr_config.voiceprint_threshold,
        voiceprint_unknown_floor=asr_config.voiceprint_unknown_floor,
        threshold=asr_config.speaker_split_threshold,
        min_subseg_sec=min_subseg,
        total_duration_sec=seg_dur,
    )
    if not cuts:
        return [seg]

    # 吸附到 ±0.35s 能量谷（不加内部 250ms 重叠 padding，避免串音与重复字）
    snapped: list[float] = []
    prev = 0.0
    for c in cuts:
        v = snap_to_energy_valley(seg_audio, c, sample_rate=sample_rate)
        if v - prev < min_subseg or seg_dur - v < min_subseg:
            continue
        snapped.append(v)
        prev = v
    if not snapped:
        return [seg]

    result: list[SpeechSegment] = []
    cursor = 0.0
    for c in snapped:
        result.append(SpeechSegment(start_sec=seg.start_sec + cursor, end_sec=seg.start_sec + c))
        cursor = c
    result.append(SpeechSegment(start_sec=seg.start_sec + cursor, end_sec=seg.end_sec))
    return result


# ---------- 主入口 ----------


def transcribe_and_diarize(
    wav_path: Path,
    *,
    vad_config: VadConfig,
    asr_config: AsrConfig,
    manager: ModelManager | None = None,
    language: str = "auto",
) -> DiarizeResult:
    """对预处理后的 16kHz WAV 执行完整 VAD → ASR → 声纹三态标注."""
    if not wav_path.is_file():
        raise DiarizeError(f"ASR 输入文件不存在：{wav_path}")

    audio, sr = load_mono(wav_path, sample_rate=_ASR_SAMPLE_RATE)
    duration_sec = len(audio) / float(sr) if len(audio) else 0.0
    if duration_sec <= 0.0:
        return DiarizeResult(utterances=[], duration_sec=0.0, voiceprint_enabled=False)

    owned_manager = manager is None
    active_manager = manager or ModelManager(asr_config)
    try:
        segments = detect_speech_segments(
            audio, sample_rate=sr, vad_config=vad_config, manager=active_manager
        )
        if not segments:
            logger.info("未检测到人声片段：%s", wav_path.name)
            return DiarizeResult(
                utterances=[],
                duration_sec=duration_sec,
                voiceprint_enabled=False,
            )

        gallery = load_voiceprint_gallery(asr_config.voiceprint_path)
        voiceprint_enabled = bool(gallery)
        if not voiceprint_enabled:
            logger.info(
                "未找到声纹文件 %s（及 voiceprints/），所有片段标记为 [UNKNOWN]",
                asr_config.voiceprint_path,
            )
        else:
            logger.info("已加载 %d 个声纹：%s", len(gallery), ", ".join(gallery))

        utterances: list[Utterance] = []
        scd_start = time.monotonic()
        scd_splits = 0
        sub_segments: list[SpeechSegment] = []
        for seg in segments:
            pieces = split_segment_by_speaker(
                audio,
                seg,
                sample_rate=sr,
                asr_config=asr_config,
                gallery=gallery,
                manager=active_manager,
            )
            if len(pieces) > 1:
                scd_splits += len(pieces) - 1
            sub_segments.extend(pieces)
        scd_elapsed = time.monotonic() - scd_start

        extract_without_gallery = asr_config.cache_embeddings_without_gallery
        for seg in sub_segments:
            chunk = slice_audio(audio, seg, sample_rate=sr)
            if chunk.size == 0:
                continue

            text = recognize_chunk(chunk, manager=active_manager, language=language)
            if not text:
                continue

            speaker: SpeakerLabel | str = SpeakerLabel.UNKNOWN
            similarity: float | None = None
            emb: np.ndarray | None = None
            if seg.duration_sec >= _MIN_VOICEPRINT_SEC and (voiceprint_enabled or extract_without_gallery):
                try:
                    emb = extract_embedding(chunk, manager=active_manager)
                except Exception:  # noqa: BLE001 — 无声纹库且未配置 speaker 模型时不阻塞转写
                    if voiceprint_enabled:
                        raise
                    emb = None
                    extract_without_gallery = False
                if voiceprint_enabled and emb is not None:
                    speaker, similarity = match_speaker(
                        emb,
                        gallery,
                        threshold=asr_config.voiceprint_threshold,
                        unknown_floor=asr_config.voiceprint_unknown_floor,
                    )
            utterances.append(
                Utterance(
                    start_sec=seg.start_sec,
                    end_sec=seg.end_sec,
                    text=text,
                    speaker=speaker,
                    similarity=similarity,
                    embedding=emb,
                )
            )

        logger.info(
            "转写完成：%s（%.1fs，%d 段人声，SCD切分=%d，SCD耗时=%.2fs，声纹=%s）",
            wav_path.name,
            duration_sec,
            len(utterances),
            scd_splits,
            scd_elapsed,
            "开" if voiceprint_enabled else "关",
        )
        return DiarizeResult(
            utterances=utterances,
            duration_sec=duration_sec,
            voiceprint_enabled=voiceprint_enabled,
        )
    finally:
        if owned_manager:
            active_manager.unload()


def _resolve_voiceprint_target(
    speaker_name: str | None,
    asr_config: AsrConfig,
    output_path: Path | None = None,
) -> Path:
    """解析说话人对应的声纹 .npy 目标路径."""
    if output_path is not None:
        return output_path
    if (
        speaker_name
        and speaker_name.strip()
        and speaker_name.strip() not in {SpeakerLabel.OWNER.value, "我本人"}
    ):
        safe_name = re.sub(r'[\\/:*?"<>|\s]+', "_", speaker_name.strip()).strip("_")
        if not safe_name:
            raise ValueError(f"非法的说话人名称：{speaker_name!r}")
        return asr_config.voiceprint_path.parent / "voiceprints" / f"{safe_name}.npy"
    return asr_config.voiceprint_path


def _save_merged_voiceprint(
    target_path: Path,
    embeddings: list[np.ndarray],
    *,
    merge_existing: bool,
    ignored: bool | None = None,
) -> tuple[Path, int, float]:
    """合并多段嵌入向量并维护多姿态子原型（K<=3），同时在 .npy 保持 1D 全局均值兼容."""
    mean_vec, consistency = average_embeddings(embeddings)
    batch_count = len(embeddings)
    meta_path = target_path.with_suffix(".meta.json")

    old_protos: np.ndarray | None = None
    old_counts: list[int] = []
    old_ignored = False

    if merge_existing and target_path.is_file():
        old_vec = load_owner_voiceprint(target_path)
        loaded_protos, loaded_counts, loaded_ignored = load_voiceprint_prototypes(target_path)
        old_ignored = loaded_ignored
        if old_vec is not None and old_vec.shape == mean_vec.shape:
            old_count = max(1, sum(loaded_counts)) if loaded_counts else 1
            blended = old_vec * float(old_count) + mean_vec * float(batch_count)
            mean_vec = normalize_embedding(blended)
            old_protos = loaded_protos
            old_counts = loaded_counts
            logger.info(
                "已增量融合已有声纹（旧样本=%d + 新样本=%d = %d）",
                old_count,
                batch_count,
                old_count + batch_count,
            )

    new_protos, new_counts = update_prototypes(
        old_protos if merge_existing else None,
        old_counts if merge_existing else [],
        embeddings,
    )
    total_count = int(sum(new_counts))
    eff_ignored = old_ignored if (ignored is None and merge_existing) else bool(ignored or False)

    saved = save_owner_voiceprint(target_path, mean_vec)
    try:
        meta_payload = {
            "version": 2,
            "sample_count": total_count,
            "ignored": eff_ignored,
            "prototypes": [
                {
                    "count": int(cnt),
                    "vector": [round(float(x), 6) for x in vec.tolist()],
                }
                for cnt, vec in zip(new_counts, new_protos)
            ],
        }
        meta_path.write_text(
            json.dumps(meta_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except OSError:
        pass
    return saved, total_count, consistency


def enroll_from_segment(
    audio_path: Path,
    *,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    speaker_name: str,
    vad_config: VadConfig,
    asr_config: AsrConfig,
    manager: ModelManager | None = None,
    merge: bool = True,
    extract_fn: Any = None,
) -> tuple[Path, int]:
    """从归档音频的指定时间段抽取声纹并增量融合保存到声纹库."""
    src = audio_path.expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"音频文件不存在：{src}")
    target_path = _resolve_voiceprint_target(speaker_name, asr_config)

    audio, sr = load_mono(src, sample_rate=_ASR_SAMPLE_RATE)
    total_sec = len(audio) / float(sr)
    s_sec = max(0.0, float(start_sec))
    e_sec = total_sec if end_sec is None else min(total_sec, max(s_sec, float(end_sec)))
    # 若指定区间过短而整体不长，适度扩宽到整段兜底
    if e_sec - s_sec < 1.5 and total_sec > 1.5:
        s_sec = 0.0
        e_sec = min(total_sec, 30.0)
    s_idx = int(round(s_sec * sr))
    e_idx = int(round(e_sec * sr))
    clip = audio[s_idx:e_idx]
    if len(clip) < int(1.0 * sr):
        raise DiarizeError("选中片段有效音频不足 1 秒，无法提取声纹")

    if extract_fn is not None:
        emb = extract_fn(clip, sr)
        embeddings = [emb] if emb is not None else []
    else:
        owned_manager = manager is None
        active_manager = manager or ModelManager(asr_config)
        try:
            segments = detect_speech_segments(
                clip, sample_rate=sr, vad_config=vad_config, manager=active_manager
            )
            embeddings = []
            if segments:
                for seg in segments:
                    if seg.duration_sec < 1.0:
                        continue
                    chunk = slice_audio(clip, seg, sample_rate=sr)
                    emb = extract_embedding(chunk, manager=active_manager)
                    if emb is not None:
                        embeddings.append(emb)
            if not embeddings:
                emb = extract_embedding(clip, manager=active_manager)
                if emb is not None:
                    embeddings.append(emb)
        finally:
            if owned_manager:
                active_manager.unload()

    if not embeddings:
        raise DiarizeError("未能从该片段提取有效声纹向量")
    saved, total_count, _consistency = _save_merged_voiceprint(
        target_path, embeddings, merge_existing=merge
    )
    return saved, total_count


def register_owner_voiceprint(
    audio_files: list[Path],
    *,
    vad_config: VadConfig,
    asr_config: AsrConfig,
    output_path: Path | None = None,
    speaker_name: str | None = None,
    manager: ModelManager | None = None,
    preprocess_fn: Any = None,
    merge_existing: bool = False,
    ignored: bool = False,
) -> tuple[Path, int, float]:
    """从一段或多段个人/熟人/环境音干声提取 CAM++ 声纹并保存为 .npy（含多姿态子原型）.

    - 未传 speaker_name：保存到 owner_voiceprint.npy（识别为 [我]）
    - 传入 speaker_name（如 "老王"）：保存到 voiceprints/老王.npy（识别为 [老王]）
    - merge_existing=True：若目标声纹已存在，按多姿态原型融合（防声纹漂移、跨场景自适应）
    - ignored=True：将该声纹标记为环境音/广播屏蔽档案（不可用于本人声纹）
    返回 (保存路径, 参与合成的有效语音段数, 内部平均一致性余弦分)。
    """
    if not audio_files:
        raise ValueError("请至少提供一个干声音频文件")
    if ignored and (
        not speaker_name
        or not speaker_name.strip()
        or speaker_name.strip() in {SpeakerLabel.OWNER.value, "我本人"}
    ):
        raise ValueError("注册环境音/广播屏蔽声纹时必须指定非本人的档案名称（--name）")

    target_path = _resolve_voiceprint_target(speaker_name, asr_config, output_path=output_path)
    owned_manager = manager is None
    active_manager = manager or ModelManager(asr_config)
    embeddings: list[np.ndarray] = []

    try:
        for audio_file in audio_files:
            src = audio_file.expanduser().resolve()
            if not src.is_file():
                raise FileNotFoundError(f"音频文件不存在：{src}")

            wav_path = preprocess_fn(src) if preprocess_fn is not None else src
            audio, sr = load_mono(wav_path, sample_rate=_ASR_SAMPLE_RATE)
            segments = detect_speech_segments(
                audio,
                sample_rate=sr,
                vad_config=vad_config,
                manager=active_manager,
            )
            if not segments:
                emb = extract_embedding(audio, manager=active_manager)
                if emb is not None:
                    embeddings.append(emb)
                continue

            for seg in segments:
                if seg.duration_sec < _MIN_VOICEPRINT_SEC:
                    continue
                chunk = slice_audio(audio, seg, sample_rate=sr)
                emb = extract_embedding(chunk, manager=active_manager)
                if emb is not None:
                    embeddings.append(emb)

        if not embeddings:
            raise DiarizeError(
                "未能从提供的音频中提取到有效声纹，请检查录音是否清晰且时长 >= 5 秒"
            )

        return _save_merged_voiceprint(
            target_path,
            embeddings,
            merge_existing=merge_existing,
            ignored=True if ignored else None,
        )
    finally:
        if owned_manager:
            active_manager.unload()
