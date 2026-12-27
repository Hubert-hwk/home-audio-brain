"""测试多姿态声纹原型（Multi-Prototype Voiceprint）与环境音/广播声纹屏蔽闭环."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from core.asr_diarize import (
    MAX_VOICEPRINT_PROTOTYPES,
    SpeakerLabel,
    _save_merged_voiceprint,
    load_effective_ignored_speakers,
    load_owner_voiceprint,
    load_voiceprint_gallery,
    load_voiceprint_prototypes,
    match_speaker,
    register_owner_voiceprint,
    save_owner_voiceprint,
)
from core.cli import main as cli_main
from core.context_pack import build_context_pack
from core.digest import build_digest
from core.memory import MemoryStore
from core.settings import load_config
from core.summarizer import extract_commitments
from core.voiceprint_discovery import discover_unknown_speakers
from core.web_server import create_web_server


def _unit_vec(dim: int, idx: int, *, second_idx: int | None = None, second_w: float = 0.0) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    v[idx] = 1.0
    if second_idx is not None:
        v[second_idx] = second_w
    v /= np.linalg.norm(v)
    return v


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict | None = None,
) -> tuple[int, dict]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    body_bytes = None
    headers: dict[str, str] = {}
    if payload is not None:
        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=body_bytes, method=method, headers=headers)
    try:
        with opener.open(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def test_multiprototype_split_damping_and_capacity_cap(tmp_path: Path) -> None:
    """安静大样本不应淹没嘈杂外勤新姿态，且子原型总数严格限制 <= 3、1D .npy 保持兼容."""
    owner_path = tmp_path / "models" / "owner_voiceprint.npy"

    # 姿态 1：安静近讲（模拟已有 150 条样本）
    quiet_samples = [_unit_vec(192, 0, second_idx=10, second_w=0.01 * (i % 3)) for i in range(150)]
    _save_merged_voiceprint(owner_path, quiet_samples, merge_existing=False)

    # 姿态 2：餐厅嘈杂高声交谈（仅新增 8 条样本，与姿态 1 正交）
    social_samples = [_unit_vec(192, 1, second_idx=11, second_w=0.01 * (i % 3)) for i in range(8)]
    _save_merged_voiceprint(owner_path, social_samples, merge_existing=True)

    # 1D 主 .npy 仍可被旧接口正常读取
    legacy_1d = load_owner_voiceprint(owner_path)
    assert legacy_1d is not None
    assert legacy_1d.ndim == 1
    assert legacy_1d.shape == (192,)

    # 多原型应自动分裂为 2 个子原型，而非被 150:8 加权稀释
    protos, counts, ignored = load_voiceprint_prototypes(owner_path)
    assert protos is not None
    assert not ignored
    assert protos.shape == (2, 192)
    assert counts == [150, 8]

    gallery = load_voiceprint_gallery(owner_path)
    spk_quiet, sim_quiet = match_speaker(
        _unit_vec(192, 0, second_idx=10, second_w=0.02),
        gallery,
        threshold=0.72,
        unknown_floor=0.55,
    )
    spk_social, sim_social = match_speaker(
        _unit_vec(192, 1, second_idx=11, second_w=0.02),
        gallery,
        threshold=0.72,
        unknown_floor=0.55,
    )
    assert spk_quiet is SpeakerLabel.OWNER
    assert sim_quiet is not None and sim_quiet > 0.99
    assert spk_social is SpeakerLabel.OWNER
    assert sim_social is not None and sim_social > 0.99

    # 姿态 3 与 姿态 4：超出容量 3 时自动合并最相近的一对（姿态 3 与姿态 4 夹角较近）
    far_samples = [_unit_vec(192, 2) for _ in range(5)]
    _save_merged_voiceprint(owner_path, far_samples, merge_existing=True)
    near_far_samples = [_unit_vec(192, 2, second_idx=3, second_w=0.9) for _ in range(4)]
    _save_merged_voiceprint(owner_path, near_far_samples, merge_existing=True)

    protos_after, counts_after, _ = load_voiceprint_prototypes(owner_path)
    assert protos_after is not None
    assert protos_after.shape[0] == MAX_VOICEPRINT_PROTOTYPES
    assert sum(counts_after) == 150 + 8 + 5 + 4


def test_ambient_ignore_end_to_end_isolation_and_reversible_unignore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """屏蔽环境广播后应从人物图谱/情绪周报/待办/上下文包剔除，禁止误删真人声纹，且支持无损解除."""
    monkeypatch.setenv("INBOX_DIR", str(tmp_path / "inbox"))
    monkeypatch.setenv("ARCHIVE_DIR", str(tmp_path / "archive"))
    monkeypatch.setenv("VAULT_DIR", str(tmp_path / "vault"))
    monkeypatch.setenv("DB_PATH", str(tmp_path / "tasks.db"))
    monkeypatch.setenv("OWNER_VOICEPRINT", str(tmp_path / "models" / "owner_voiceprint.npy"))
    config = load_config()
    config.paths.ensure_dirs()
    store = MemoryStore(config.paths.memory_db)

    # 先注册本人声纹（dim=0）与一位真实联系人 Maya（dim=1）
    save_owner_voiceprint(config.asr.voiceprint_path, _unit_vec(192, 0))
    maya_path = config.asr.voiceprint_path.parent / "voiceprints" / "Maya.npy"
    _save_merged_voiceprint(maya_path, [_unit_vec(192, 1)], merge_existing=False, ignored=False)

    rec_date = "2026-12-26"
    md_path = config.paths.vault / "episodes" / "social" / f"{rec_date}-commute.md"
    md_path.parent.mkdir(parents=True, exist_ok=True)
    transcript = "\n".join(
        [
            "[00:02] [我] Let's review the release plan.",
            "[00:06] [Maya] Sounds good to me! 😊",
            "[00:12] [他人] Next station Central Park, please mind the gap.",
            "[00:18] [他人] Don't forget to check your belongings tomorrow.",
            "[00:24] [他人] Doors closing, stand clear. 😡",
        ]
    )
    md_path.write_text(f"# commute\n\n```text\n{transcript}\n```\n", encoding="utf-8")
    mem_id = store.upsert_memory(
        recorded_date=rec_date,
        source_name="commute.wav",
        scene="social",
        duration_sec=30.0,
        speakers=["我", "Maya"],
        bookmarks=[],
        summary="",
        transcript=transcript,
        markdown_path=md_path,
    )

    store.save_utterance_voiceprints(
        mem_id,
        [
            (0, 2.0, 5.0, _unit_vec(192, 0).tobytes()),
            (1, 6.0, 10.0, _unit_vec(192, 1).tobytes()),
            (2, 12.0, 16.0, _unit_vec(192, 5, second_idx=20, second_w=0.02).tobytes()),
            (3, 18.0, 22.0, _unit_vec(192, 5, second_idx=20, second_w=-0.02).tobytes()),
            (4, 24.0, 28.0, _unit_vec(192, 5, second_idx=20, second_w=0.01).tobytes()),
        ],
    )

    clusters = discover_unknown_speakers(store, config, days=0, min_cluster_size=3)
    assert len(clusters) == 1
    pa_cluster = clusters[0]

    server = create_web_server(store, config, host="127.0.0.1", port=0)
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        base = f"http://127.0.0.1:{port}"

        # 1. 不能将已注册真人声纹名 Maya 覆盖为环境音黑名单
        st_conflict, _ = _http_json(
            f"{base}/api/speakers/discover/ignore",
            method="POST",
            payload={"name": "Maya", "sample_ids": pa_cluster.sample_ids},
        )
        assert st_conflict == 400

        # 2. 正常屏蔽为 Transit_PA 并自动秒级重标
        st_ign, ign_res = _http_json(
            f"{base}/api/speakers/discover/ignore",
            method="POST",
            payload={
                "name": "Transit_PA",
                "cluster_id": pa_cluster.cluster_id,
                "sample_ids": pa_cluster.sample_ids,
                "relabel": True,
            },
        )
        assert st_ign == 200
        assert ign_res["speaker"] == "Transit_PA"
        assert ign_res["ignored"] is True
        assert ign_res["relabeled_memories"] == 1

        # 3. 验证转写原行完全保留（仅打标 [Transit_PA]），但 speakers_json 不含 Transit_PA
        updated = store.get_memory(mem_id)
        assert updated is not None
        assert len(updated.transcript.splitlines()) == 5
        assert "[Transit_PA] Next station Central Park" in updated.transcript
        assert "Transit_PA" not in updated.speakers
        assert set(updated.speakers) == {"我", "Maya"}

        # 4. /api/stats 与 /api/speakers/discover 正确区分真人与屏蔽环境声纹
        _, stats_data = _http_json(f"{base}/api/stats")
        assert "Transit_PA" in stats_data["ignored_speakers"]
        assert "Transit_PA" not in stats_data["registered_voiceprints"]
        assert "Maya" in stats_data["registered_voiceprints"]

        _, disc_after = _http_json(f"{base}/api/speakers/discover?days=0&min_samples=3")
        assert disc_after["count"] == 0
        assert [p["name"] for p in disc_after["ignored_profiles"]] == ["Transit_PA"]

        # 5. 下游净室隔离：待办提取、周报情绪/人物脉搏、AI 上下文包均剔除 Transit_PA
        eff_ignored = load_effective_ignored_speakers(config.asr)
        drafts = extract_commitments(
            "",
            updated.transcript,
            speakers=updated.speakers,
            reference_date=date(2026, 12, 26),
            ignored_speakers=eff_ignored,
        )
        assert drafts == []

        digest = build_digest(
            store, config, days=7, reference_date=date(2026, 12, 26)
        )
        pulse_names = {p["name"] for p in digest["people_pulse"]}
        assert "Transit_PA" not in pulse_names
        assert all(h["speaker"] != "Transit_PA" for h in digest["mood"]["highlights"])

        pack = build_context_pack(
            store,
            date=rec_date,
            max_tokens=1200,
            ignored_speakers=eff_ignored,
        )
        assert "Central Park" not in pack.rendered_text
        assert "release plan" in pack.rendered_text

        # 6. 安全校验：绝不允许通过解除屏蔽接口删除真人声纹 Maya（必须返回 403）
        st_forbid, _ = _http_json(
            f"{base}/api/speakers/ignored?name=Maya",
            method="DELETE",
        )
        assert st_forbid == 403
        assert maya_path.is_file()

        # 7. 可逆解除屏蔽：删除 Transit_PA 后自动重标恢复为未识别标签，文本零丢失
        q_name = urllib.parse.quote("Transit_PA")
        st_un, un_res = _http_json(
            f"{base}/api/speakers/ignored?name={q_name}&relabel=true",
            method="DELETE",
        )
        assert st_un == 200
        assert un_res["removed"] == "Transit_PA"
        restored = store.get_memory(mem_id)
        assert restored is not None
        assert "[Transit_PA]" not in restored.transcript
        assert "Next station Central Park" in restored.transcript
        assert len(restored.transcript.splitlines()) == 5
    finally:
        server.shutdown()
        server.server_close()


def test_cli_root_help_exits_zero_and_register_ignore_guard(tmp_path: Path) -> None:
    """回归验证 python -m core.cli --help 不再因未转义 % 崩溃，且禁止屏蔽本人声纹."""
    with pytest.raises(SystemExit) as exc_info:
        cli_main(["--help"])
    assert exc_info.value.code == 0

    config = load_config()
    dummy_wav = tmp_path / "dummy.wav"
    dummy_wav.write_bytes(b"RIFF")
    with pytest.raises(ValueError, match="必须指定非本人的档案名称"):
        register_owner_voiceprint(
            [dummy_wav],
            vad_config=config.vad,
            asr_config=config.asr,
            speaker_name=None,
            ignored=True,
        )


def test_compiled_web_ui_has_ambient_fold_and_no_legacy_bus_hardcode() -> None:
    """编译后的单文件 web_ui.html 包含三语环境音折叠键且移除了旧版 '公交' 硬编码."""
    ui_html = (Path(__file__).resolve().parents[1] / "core" / "web_ui.html").read_text(
        encoding="utf-8"
    )
    assert "d-ambient-fold" in ui_html
    assert "moment.ambient_folded" in ui_html
    assert "discover.ignore_btn" in ui_html
    assert "discover.unignore_btn" in ui_html
    assert "includes('公交')" not in ui_html
    assert 'includes("公交")' not in ui_html
