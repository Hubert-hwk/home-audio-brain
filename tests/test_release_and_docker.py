"""测试 SemVer 版本一致性、release.py 发版工具及 Docker / CI/CD 配置护栏."""

from __future__ import annotations

from pathlib import Path

import yaml

from core import __version__
from scripts.release import (
    bump_version,
    check_release,
    extract_changelog_notes,
    read_init_version,
    read_pyproject_version,
)

ROOT = Path(__file__).resolve().parent.parent


def test_version_single_source_and_changelog_consistency() -> None:
    py_v = read_pyproject_version(ROOT / "pyproject.toml")
    init_v = read_init_version(ROOT / "core" / "__init__.py")
    assert py_v == init_v == __version__

    notes = extract_changelog_notes(py_v, ROOT / "CHANGELOG.md")
    assert len(notes) > 50
    assert check_release(allow_dirty=True, expected_tag=f"v{py_v}", project_root=ROOT) == []


def test_release_bump_updates_sandbox_project(tmp_path: Path) -> None:
    (tmp_path / "core").mkdir()
    (tmp_path / "pyproject.toml").write_text('[project]\nversion = "0.2.0"\n', encoding="utf-8")
    (tmp_path / "core" / "__init__.py").write_text('__version__ = "0.2.0"\n', encoding="utf-8")
    (tmp_path / "CHANGELOG.md").write_text("# Changelog\n\n## [0.2.0] - 2026-12-21\n\n### Added\n- x\n", encoding="utf-8")
    (tmp_path / ".gitignore").write_text(".env\n.local-dev/\ndata/\nmodels/\n", encoding="utf-8")

    new_v = bump_version("v0.2.1", project_root=tmp_path)
    assert new_v == "0.2.1"
    assert read_pyproject_version(tmp_path / "pyproject.toml") == "0.2.1"
    assert read_init_version(tmp_path / "core" / "__init__.py") == "0.2.1"
    assert "## [0.2.1]" in (tmp_path / "CHANGELOG.md").read_text(encoding="utf-8")
    assert check_release(allow_dirty=True, expected_tag="v0.2.1", project_root=tmp_path) == []

    # Tag 不一致时必须报错
    mismatch = check_release(allow_dirty=True, expected_tag="v9.9.9", project_root=tmp_path)
    assert any("Tag" in e for e in mismatch)


def test_docker_files_security_and_structure() -> None:
    dockerignore = (ROOT / ".dockerignore").read_text(encoding="utf-8")
    for secret_path in (".env", ".local-dev/", "data/", "models/", ".venv/"):
        assert secret_path in dockerignore

    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "AS lite" in dockerfile
    assert "AS full" in dockerfile
    assert "MODELSCOPE_CACHE=/app/models/modelscope" in dockerfile
    assert "HF_HOME=/app/models/hf" in dockerfile
    assert "2>/dev/null" not in dockerfile

    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    services = compose["services"]
    assert {"audio-worker", "audio-web", "daily-scheduler", "syncthing", "ollama"}.issubset(services)
    web_ports = services["audio-web"]["ports"]
    assert any("127.0.0.1" in str(p) and "8765" in str(p) for p in web_ports)
    assert services["audio-worker"]["env_file"][0]["required"] is False


def test_github_workflows_are_valid_yaml_with_safety_guards() -> None:
    ci = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    assert "test" in ci["jobs"]
    assert "docker-smoke" in ci["jobs"]

    rel_text = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    rel = yaml.safe_load(rel_text)
    assert {"verify-and-build-pkg", "github-release", "docker-ghcr"}.issubset(rel["jobs"])
    assert "tr '[:upper:]' '[:lower:]'" in rel_text
    assert "is_prerelease" in rel_text
