"""本地 SemVer 版本校验、版本号同步与 CHANGELOG Release Notes 提取脚本（纯标准库）.

用法：
  python scripts/release.py check [--allow-dirty] [--tag v0.2.0]
  python scripts/release.py bump 0.2.1
  python scripts/release.py notes 0.2.0
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PYPROJECT_PATH = PROJECT_ROOT / "pyproject.toml"
INIT_PATH = PROJECT_ROOT / "core" / "__init__.py"
CHANGELOG_PATH = PROJECT_ROOT / "CHANGELOG.md"
GITIGNORE_PATH = PROJECT_ROOT / ".gitignore"

_SEMVER_RE = re.compile(
    r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$"
)


def read_pyproject_version(path: Path = PYPROJECT_PATH) -> str:
    text = path.read_text(encoding="utf-8")
    m = re.search(r'(?m)^version\s*=\s*"([^"]+)"\s*$', text)
    if not m:
        raise RuntimeError(f"在 {path} 中找不到 version 字段")
    return m.group(1).strip()


def read_init_version(path: Path = INIT_PATH) -> str:
    text = path.read_text(encoding="utf-8")
    m = re.search(r'(?m)^__version__\s*=\s*"([^"]+)"\s*$', text)
    if not m:
        raise RuntimeError(f"在 {path} 中找不到 __version__ 字段")
    return m.group(1).strip()


def extract_changelog_notes(version: str, path: Path = CHANGELOG_PATH) -> str:
    """从 CHANGELOG.md 中提取 `## [X.Y.Z]` 对应的 Release Notes 正文."""
    clean_v = version.lstrip("vV").strip()
    if not path.is_file():
        raise FileNotFoundError(f"找不到 {path}")
    text = path.read_text(encoding="utf-8")
    header_pat = re.compile(
        rf"(?m)^##\s+\[{re.escape(clean_v)}\](?:\s+-\s+.*)?\s*$"
    )
    m = header_pat.search(text)
    if not m:
        raise ValueError(f"CHANGELOG.md 中未找到版本 [{clean_v}] 的发布说明")
    start = m.end()
    next_h = re.search(r"(?m)^##\s+\[", text[start:])
    body = text[start : start + next_h.start()] if next_h else text[start:]
    return body.strip()


def check_release(
    *,
    allow_dirty: bool = False,
    expected_tag: str | None = None,
    project_root: Path = PROJECT_ROOT,
) -> list[str]:
    """执行发版前检查，返回错误列表（为空表示全部通过）."""
    errors: list[str] = []
    py_v = read_pyproject_version(project_root / "pyproject.toml")
    init_v = read_init_version(project_root / "core" / "__init__.py")

    if not _SEMVER_RE.match(py_v):
        errors.append(f"pyproject.toml 版本号不符合 SemVer：{py_v!r}")
    if py_v != init_v:
        errors.append(f"版本号不一致：pyproject.toml={py_v} vs core/__init__.py={init_v}")

    if expected_tag:
        tag_clean = expected_tag.lstrip("vV").strip()
        if tag_clean != py_v:
            errors.append(f"Git Tag ({expected_tag}) 与代码版本 ({py_v}) 不一致")

    try:
        notes = extract_changelog_notes(py_v, project_root / "CHANGELOG.md")
        if not notes:
            errors.append(f"CHANGELOG.md 中 [{py_v}] 正文为空")
    except Exception as exc:  # noqa: BLE001
        errors.append(str(exc))

    gi = project_root / ".gitignore"
    if gi.is_file():
        gi_text = gi.read_text(encoding="utf-8")
        for must_ignore in (".env", ".local-dev/", "data/", "models/"):
            if must_ignore not in gi_text:
                errors.append(f".gitignore 缺少关键隐私保护条目：{must_ignore}")
    else:
        errors.append("缺少 .gitignore 文件")

    if not allow_dirty:
        try:
            proc = subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=str(project_root),
                capture_output=True,
                text=True,
                check=True,
            )
            if proc.stdout.strip():
                errors.append("Git 工作区存在未提交改动（如需跳过请传 --allow-dirty）")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"无法检查 Git 工作区状态：{exc}")

    return errors


def bump_version(
    new_version: str,
    *,
    project_root: Path = PROJECT_ROOT,
) -> str:
    """同步更新 pyproject.toml、core/__init__.py 并在 CHANGELOG.md 插入新版本节."""
    clean = new_version.lstrip("vV").strip()
    if not _SEMVER_RE.match(clean):
        raise ValueError(f"非法 SemVer 版本号：{new_version!r}")

    py_path = project_root / "pyproject.toml"
    py_text = py_path.read_text(encoding="utf-8")
    py_new = re.sub(
        r'(?m)^version\s*=\s*"[^"]+"\s*$',
        lambda _: f'version = "{clean}"',
        py_text,
        count=1,
    )
    py_path.write_text(py_new, encoding="utf-8")

    init_path = project_root / "core" / "__init__.py"
    init_text = init_path.read_text(encoding="utf-8")
    init_new = re.sub(
        r'(?m)^__version__\s*=\s*"[^"]+"\s*$',
        lambda _: f'__version__ = "{clean}"',
        init_text,
        count=1,
    )
    init_path.write_text(init_new, encoding="utf-8")

    cl_path = project_root / "CHANGELOG.md"
    if cl_path.is_file():
        cl_text = cl_path.read_text(encoding="utf-8")
        if f"## [{clean}]" not in cl_text:
            stub = (
                f"## [{clean}] - {date.today().isoformat()}\n\n"
                "### Added\n- TBD\n\n"
            )
            m = re.search(r"(?m)^##\s+\[", cl_text)
            if m:
                cl_new = cl_text[: m.start()] + stub + cl_text[m.start() :]
            else:
                cl_new = cl_text.rstrip() + "\n\n" + stub
            cl_path.write_text(cl_new, encoding="utf-8")
    return clean


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="release", description="Home Audio Brain 发版管理工具")
    sub = parser.add_subparsers(dest="action", required=True)

    p_check = sub.add_parser("check", help="发版前一致性与隐私护栏校验")
    p_check.add_argument("--allow-dirty", action="store_true", help="允许 Git 工作区有未提交改动")
    p_check.add_argument("--tag", default=None, help="校验期望的 Git Tag（如 v0.2.0）")

    p_bump = sub.add_parser("bump", help="同步升级 pyproject.toml / core/__init__.py / CHANGELOG.md")
    p_bump.add_argument("version", help="目标 SemVer 版本号（如 0.2.1）")

    p_notes = sub.add_parser("notes", help="从 CHANGELOG.md 提取指定版本 Release Notes")
    p_notes.add_argument("version", help="版本号或 Tag（如 0.2.0 或 v0.2.0）")

    args = parser.parse_args(argv)
    if args.action == "check":
        errs = check_release(allow_dirty=args.allow_dirty, expected_tag=args.tag)
        if errs:
            for e in errs:
                print(f"[FAIL] {e}", file=sys.stderr)
            return 1
        print(f"[OK] Release check passed (version={read_pyproject_version()})")
        return 0

    if args.action == "bump":
        ver = bump_version(args.version)
        print(f"[OK] 已同步升级版本号至 {ver}")
        print(f"下一步建议：\n  1. 完善 CHANGELOG.md 中 [{ver}] 条目\n  2. pytest -q\n  3. git commit -am \"chore: release v{ver}\"\n  4. git tag -a v{ver} -m \"Release v{ver}\"\n  5. git push origin master && git push origin v{ver}")
        return 0

    if args.action == "notes":
        print(extract_changelog_notes(args.version))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
