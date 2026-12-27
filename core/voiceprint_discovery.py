"""未知声纹聚类发现与一键认人（纯 NumPy，零重型 ML 依赖）.

工作流：
1. 读取最近 N 天缓存于 `utterance_voiceprints` 的 192 维 CAM++ 向量（上限 1500 条）；
2. 过滤掉已归属已知说话人或与当前声纹库匹配 >= threshold 的片段；
3. 纯 NumPy 质心保护聚类（防止链式漂移）+ 簇内一致性门控（过滤音乐/电视噪声）；
4. 为每个候选簇挑选 3 条离质心最近的代表样本（带 memory_id / start_sec / 文本，供前端点句试听）；
5. 用户确认姓名后，直接复用缓存的核心向量增量融合进声纹库并触发毫秒级 relabel 回刷历史。
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np

from core.asr_diarize import (
    SpeakerLabel,
    _resolve_voiceprint_target,
    _save_merged_voiceprint,
    average_embeddings,
    cosine_similarity,
    load_effective_ignored_speakers,
    load_voiceprint_gallery,
    load_voiceprint_prototypes,
    normalize_embedding,
    remove_ignored_voiceprint_profile,
)
from core.memory import MemoryStore, normalize_owner_alias
from core.relabeler import relabel_memories
from core.settings import Config

logger = logging.getLogger(__name__)

_LINE_RE: Final[re.Pattern[str]] = re.compile(
    r"^\[(?:\d{2}:)?\d{2}:\d{2}\]\s*\[([^\]]+)\]\s*(.*)$"
)
_UNIDENTIFIED_LABELS: Final[frozenset[str]] = frozenset(
    {SpeakerLabel.UNKNOWN.value, SpeakerLabel.OTHER.value, "Misc_Other", ""}
)


@dataclass(frozen=True, slots=True)
class ClusterSample:
    """未知声纹簇中的一条代表语音样本."""

    sample_id: int
    memory_id: int
    recorded_date: str
    source_name: str
    start_sec: float
    end_sec: float
    text: str
    centroid_sim: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "memory_id": self.memory_id,
            "recorded_date": self.recorded_date,
            "source_name": self.source_name,
            "start_sec": round(self.start_sec, 2),
            "end_sec": round(self.end_sec, 2),
            "text": self.text,
            "centroid_sim": round(self.centroid_sim, 3),
        }


@dataclass(frozen=True, slots=True)
class DiscoveredSpeakerCluster:
    """发现的一个高频未命名说话人候选簇."""

    cluster_id: str
    sample_count: int
    consistency: float
    sample_ids: list[int] = field(default_factory=list)
    representatives: list[ClusterSample] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cluster_id": self.cluster_id,
            "sample_count": self.sample_count,
            "consistency": round(self.consistency, 3),
            "sample_ids": self.sample_ids,
            "representatives": [r.to_dict() for r in self.representatives],
        }


def _extract_line_speaker_and_text(transcript: str, line_index: int) -> tuple[str, str]:
    lines = [line for line in transcript.splitlines() if line.strip()]
    if 0 <= line_index < len(lines):
        m = _LINE_RE.match(lines[line_index].strip())
        if m:
            return m.group(1).strip(), m.group(2).strip()
        return "", lines[line_index].strip()
    return "", ""


def _is_unidentified(label: str) -> bool:
    if label in _UNIDENTIFIED_LABELS:
        return True
    return label.startswith("Speaker_")


def _cluster_embeddings_centroid_guarded(
    vectors: np.ndarray,
    *,
    sim_threshold: float = 0.70,
) -> list[list[int]]:
    """纯 NumPy 质心保护聚类（向量化相似度 + 防链式漂移）."""
    n = int(vectors.shape[0])
    if n == 0:
        return []

    # 预先按邻近度排序：高度密集的核心点优先成簇，降低遍历顺序敏感度
    sim_mat = vectors @ vectors.T
    neighbor_counts = np.sum(sim_mat >= sim_threshold, axis=1)
    order = np.argsort(-neighbor_counts, kind="stable")

    clusters: list[list[int]] = []
    centroids: list[np.ndarray] = []

    for idx_np in order:
        idx = int(idx_np)
        vec = vectors[idx]
        best_c = -1
        best_sim = -1.0
        for c_idx, cent in enumerate(centroids):
            s = float(np.dot(vec, cent))
            if s > best_sim:
                best_sim = s
                best_c = c_idx
        if best_c >= 0 and best_sim >= sim_threshold:
            clusters[best_c].append(idx)
            # 更新归一化质心
            c_vecs = vectors[clusters[best_c]]
            mean_v = np.mean(c_vecs, axis=0)
            norm = float(np.linalg.norm(mean_v))
            if norm > 1e-12:
                centroids[best_c] = mean_v / norm
        else:
            clusters.append([idx])
            centroids.append(vec.copy())

    return clusters


def discover_unknown_speakers(
    store: MemoryStore,
    config: Config,
    *,
    days: int = 14,
    min_cluster_size: int = 3,
    sim_threshold: float = 0.70,
    min_consistency: float = 0.62,
    max_clusters: int = 10,
    max_vectors: int = 1500,
) -> list[DiscoveredSpeakerCluster]:
    """扫描最近缓存的未知说话人向量，聚出高频未命名熟人候选簇."""
    raw_rows = store.list_recent_utterance_voiceprints(days=days, limit=max_vectors)
    if not raw_rows:
        return []

    gallery = load_voiceprint_gallery(config.asr.voiceprint_path)
    gallery_vecs = (
        np.vstack([v if v.ndim == 2 else v[None, :] for v in gallery.values()])
        if gallery
        else None
    )
    ignored = load_effective_ignored_speakers(config.asr)

    candidates: list[dict[str, Any]] = []
    vec_list: list[np.ndarray] = []

    for row in raw_rows:
        lbl, text = _extract_line_speaker_and_text(row["transcript"], row["line_index"])
        if lbl in ignored or not _is_unidentified(lbl):
            continue
        raw_arr = np.frombuffer(row["embedding"], dtype=np.float32)
        if raw_arr.size == 0:
            continue
        try:
            vec = normalize_embedding(raw_arr)
        except ValueError:
            continue

        # 已与现有声纹库高置信匹配者不再重复推荐
        if gallery_vecs is not None and gallery_vecs.shape[1] == vec.size:
            max_known_sim = float(np.max(gallery_vecs @ vec))
            if max_known_sim >= config.asr.voiceprint_threshold:
                continue

        candidates.append({**row, "text": text})
        vec_list.append(vec)

    if len(vec_list) < min_cluster_size:
        return []

    vectors = np.stack(vec_list, axis=0)
    raw_clusters = _cluster_embeddings_centroid_guarded(
        vectors, sim_threshold=sim_threshold
    )

    discovered: list[DiscoveredSpeakerCluster] = []
    for member_indices in raw_clusters:
        if len(member_indices) < min_cluster_size:
            continue
        c_vecs = [vec_list[i] for i in member_indices]
        centroid, consistency = average_embeddings(c_vecs)
        if consistency < min_consistency:
            continue

        scored: list[tuple[float, dict[str, Any]]] = []
        for i in member_indices:
            sim_c = cosine_similarity(vec_list[i], centroid)
            scored.append((sim_c, candidates[i]))
        scored.sort(key=lambda pair: pair[0], reverse=True)

        # 挑选最多 3 条代表样本（优先选文本有内容且离质心最近的）
        reps: list[ClusterSample] = []
        for sim_c, item in scored:
            if len(reps) >= 3:
                break
            if len(item["text"]) < 2 and len(scored) > 3:
                continue
            reps.append(
                ClusterSample(
                    sample_id=item["sample_id"],
                    memory_id=item["memory_id"],
                    recorded_date=item["recorded_date"],
                    source_name=item["source_name"],
                    start_sec=item["start_sec"],
                    end_sec=item["end_sec"],
                    text=item["text"] or "（无文本）",
                    centroid_sim=sim_c,
                )
            )
        if not reps:
            for sim_c, item in scored[:3]:
                reps.append(
                    ClusterSample(
                        sample_id=item["sample_id"],
                        memory_id=item["memory_id"],
                        recorded_date=item["recorded_date"],
                        source_name=item["source_name"],
                        start_sec=item["start_sec"],
                        end_sec=item["end_sec"],
                        text=item["text"] or "（无文本）",
                        centroid_sim=sim_c,
                    )
                )

        s_ids = sorted(item["sample_id"] for _, item in scored)
        cid_hash = hashlib.sha1(",".join(map(str, s_ids)).encode("utf-8")).hexdigest()[:10]
        discovered.append(
            DiscoveredSpeakerCluster(
                cluster_id=f"spk_{cid_hash}",
                sample_count=len(member_indices),
                consistency=consistency,
                sample_ids=s_ids,
                representatives=reps,
            )
        )

    discovered.sort(key=lambda c: (c.sample_count, c.consistency), reverse=True)
    return discovered[:max_clusters]


def _extract_core_vectors(
    store: MemoryStore,
    sample_ids: list[int],
    *,
    core_sim_floor: float = 0.68,
    max_core_samples: int = 25,
) -> list[np.ndarray]:
    """从缓存样本 ID 列表中提取高纯度核心归一化向量."""
    if not sample_ids:
        raise ValueError("sample_ids 不能为空")
    rows = store.get_utterance_voiceprints_by_ids(sample_ids)
    vectors: list[np.ndarray] = []
    for r in rows:
        arr = np.frombuffer(r["embedding"], dtype=np.float32)
        if arr.size == 0:
            continue
        try:
            vectors.append(normalize_embedding(arr))
        except ValueError:
            continue

    if not vectors:
        raise ValueError("未找到对应的缓存声纹向量")

    prelim_centroid, _ = average_embeddings(vectors)
    scored = sorted(
        ((cosine_similarity(v, prelim_centroid), v) for v in vectors),
        key=lambda p: p[0],
        reverse=True,
    )
    core_vecs = [v for s, v in scored if s >= core_sim_floor][:max_core_samples]
    if not core_vecs:
        core_vecs = [v for _, v in scored[: min(len(scored), max_core_samples)]]
    return core_vecs


def enroll_discovered_cluster(
    store: MemoryStore,
    config: Config,
    *,
    name: str,
    sample_ids: list[int],
    relabel_after: bool = True,
    core_sim_floor: float = 0.68,
    max_core_samples: int = 25,
) -> dict[str, Any]:
    """用缓存向量一键注册未知簇为真实说话人（支持多姿态子原型分裂），并可选秒级重标历史."""
    canon_name = normalize_owner_alias(name, extra_aliases=config.asr.owner_aliases)
    if not canon_name or canon_name in _UNIDENTIFIED_LABELS:
        raise ValueError("请提供有效的说话人姓名")

    core_vecs = _extract_core_vectors(
        store,
        sample_ids,
        core_sim_floor=core_sim_floor,
        max_core_samples=max_core_samples,
    )
    target_path = _resolve_voiceprint_target(
        None if canon_name == SpeakerLabel.OWNER.value else canon_name,
        config.asr,
    )
    # 若同名档案此前被标为环境音，现被用户明确认领为真实姓名，则自动解除 ignored
    saved_path, total_samples, consistency = _save_merged_voiceprint(
        target_path,
        core_vecs,
        merge_existing=True,
        ignored=False,
    )

    relabeled_count = 0
    if relabel_after:
        relabel_results = relabel_memories(config, store, all_dates=True)
        relabeled_count = len(relabel_results)

    return {
        "speaker": canon_name,
        "voiceprint_path": str(saved_path),
        "used_samples": len(core_vecs),
        "total_samples": total_samples,
        "consistency": round(consistency, 3),
        "relabeled_memories": relabeled_count,
    }


def ignore_discovered_cluster(
    store: MemoryStore,
    config: Config,
    *,
    sample_ids: list[int],
    name: str | None = None,
    cluster_id: str | None = None,
    relabel_after: bool = True,
    core_sim_floor: float = 0.68,
    max_core_samples: int = 25,
) -> dict[str, Any]:
    """将发现的未知簇标记为环境音/广播屏蔽档案（自动折叠且不污染人物图谱）."""
    raw_name = (name or "").strip()
    if raw_name:
        canon = normalize_owner_alias(raw_name, extra_aliases=config.asr.owner_aliases)
        if canon == SpeakerLabel.OWNER.value or canon in _UNIDENTIFIED_LABELS:
            raise ValueError("不能将本人或保留占位标签设为环境音黑名单")
        profile_name = raw_name
    else:
        clean_cid = re.sub(r"[^a-zA-Z0-9]", "", (cluster_id or ""))
        suffix = (
            clean_cid[-4:]
            if len(clean_cid) >= 4
            else hashlib.sha1(",".join(map(str, sorted(sample_ids))).encode("utf-8")).hexdigest()[:4]
        )
        profile_name = f"Ambient_{suffix}"

    target_path = _resolve_voiceprint_target(profile_name, config.asr)
    if target_path.is_file():
        _, _, existing_ignored = load_voiceprint_prototypes(target_path)
        if not existing_ignored:
            raise ValueError(
                f"名称 {profile_name!r} 已被注册为真实联系人声纹，请换用其他环境音标签名"
            )

    core_vecs = _extract_core_vectors(
        store,
        sample_ids,
        core_sim_floor=core_sim_floor,
        max_core_samples=max_core_samples,
    )
    saved_path, total_samples, consistency = _save_merged_voiceprint(
        target_path,
        core_vecs,
        merge_existing=True,
        ignored=True,
    )

    relabeled_count = 0
    if relabel_after:
        relabel_results = relabel_memories(config, store, all_dates=True)
        relabeled_count = len(relabel_results)

    return {
        "speaker": target_path.stem,
        "ignored": True,
        "voiceprint_path": str(saved_path),
        "used_samples": len(core_vecs),
        "total_samples": total_samples,
        "consistency": round(consistency, 3),
        "relabeled_memories": relabeled_count,
    }


def unignore_voiceprint_profile(
    store: MemoryStore,
    config: Config,
    *,
    name: str,
    relabel_after: bool = True,
) -> dict[str, Any]:
    """解除一条环境音/广播屏蔽档案，并按需秒级重标历史恢复台词标签."""
    removed = remove_ignored_voiceprint_profile(name, config.asr)
    if not removed:
        raise FileNotFoundError(f"未找到环境音屏蔽档案：{name}")

    relabeled_count = 0
    if relabel_after:
        gallery = load_voiceprint_gallery(config.asr.voiceprint_path)
        if gallery:
            relabel_results = relabel_memories(config, store, all_dates=True)
            relabeled_count = len(relabel_results)
        else:
            # 当声纹库移除最后一条档案变为空时，将历史中该环境标签安全退回 UNKNOWN
            tag = f"[{name.strip()}]"
            for item in store.list_recent(limit=5000):
                if tag in item.transcript:
                    store.rename_speaker_in_memory(item.id, name.strip(), SpeakerLabel.UNKNOWN.value)
                    relabeled_count += 1

    return {
        "removed": name.strip(),
        "relabeled_memories": relabeled_count,
    }
