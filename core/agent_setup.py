"""跨 Agent 迁移与一键配置生成（适配 Claude Code / Codex / Cursor / Antigravity / Pi）.

解决不同用户使用不同 AI Agent 时的接入摩擦：
- Claude Code / Codex / Cursor / Antigravity：生成即拷即用的 MCP 配置（自动填入本机 Python 与项目路径）
- Pi (`pi-coding-agent`) 等极简 Bash Agent：生成 CLI `--json` 调用方式并支持一键安装标准 `SKILL.md`
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Final

from core.settings import PROJECT_ROOT

SUPPORTED_AGENTS: Final[tuple[str, ...]] = (
    "claude-code",
    "codex",
    "cursor",
    "antigravity",
    "pi",
    "all",
)

SKILL_TEMPLATE_PATH: Final[Path] = PROJECT_ROOT / "skills" / "home-audio-brain" / "SKILL.md"


def _posix_path(path: Path) -> str:
    return path.resolve().as_posix()


def render_agent_snippet(
    agent: str,
    *,
    python_exe: Path | None = None,
    project_root: Path | None = None,
) -> str:
    """生成指定 Agent 的即用接入配置片段."""
    py = _posix_path(python_exe or Path(sys.executable))
    root = _posix_path(project_root or PROJECT_ROOT)
    key = agent.strip().lower()

    if key == "claude-code":
        return (
            "### Claude Code（MCP 接入）\n"
            "在终端运行以下一行命令即可注册全局个人记忆 MCP：\n"
            "```bash\n"
            f'claude mcp add --scope user home-audio-brain -- "{py}" -m core.cli mcp\n'
            "```\n"
            "或写入 `~/.claude.json` 的 `mcpServers`：\n"
            "```json\n"
            + json.dumps(
                {
                    "home-audio-brain": {
                        "command": py,
                        "args": ["-m", "core.cli", "mcp"],
                        "cwd": root,
                    }
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n```"
        )

    if key == "codex":
        return (
            "### Codex CLI（`~/.codex/config.toml`）\n"
            "将以下片段加入 `~/.codex/config.toml`：\n"
            "```toml\n"
            "[mcp_servers.home-audio-brain]\n"
            f'command = "{py}"\n'
            'args = ["-m", "core.cli", "mcp"]\n'
            f'cwd = "{root}"\n'
            "```"
        )

    if key in ("cursor", "antigravity"):
        title = "Cursor（`~/.cursor/mcp.json`）" if key == "cursor" else "Antigravity（MCP 配置）"
        return (
            f"### {title}\n"
            "```json\n"
            + json.dumps(
                {
                    "mcpServers": {
                        "home-audio-brain": {
                            "command": py,
                            "args": ["-m", "core.cli", "mcp"],
                            "cwd": root,
                        }
                    }
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n```"
        )

    if key == "pi":
        return (
            "### Pi (`pi-coding-agent`) — 零插件 CLI + SKILL.md 接入\n"
            "Pi 推崇极简 4 工具（`read/write/edit/bash`），无需挂重型 MCP 即可直接通过标准 Skill 调用：\n"
            "1. 一键安装 Skill（运行 `python -m core.cli setup-agent pi --install-skill`），写入 `~/.agents/skills/home-audio-brain/SKILL.md`；\n"
            "2. Pi 会自动通过 `bash` 调用机器可读 JSON 接口：\n"
            "```bash\n"
            f'"{py}" -m core.cli search "关键词" --json\n'
            f'"{py}" -m core.cli day 2026-12-11 --json\n'
            "```"
        )

    if key == "all":
        parts = [
            render_agent_snippet(name, python_exe=python_exe, project_root=project_root)
            for name in ("claude-code", "codex", "cursor", "antigravity", "pi")
        ]
        return "\n\n".join(parts)

    raise ValueError(f"不支持的 Agent 类型：{agent!r}，可选：{', '.join(SUPPORTED_AGENTS)}")


def install_agent_skill(
    *,
    target_dir: Path | None = None,
    python_exe: Path | None = None,
    project_root: Path | None = None,
) -> Path:
    """将带本机真实路径的 SKILL.md 安装到通用 ~/.agents/skills/home-audio-brain/."""
    dest_root = target_dir or (Path.home() / ".agents" / "skills" / "home-audio-brain")
    dest_root.mkdir(parents=True, exist_ok=True)
    dest_file = dest_root / "SKILL.md"

    py = _posix_path(python_exe or Path(sys.executable))
    root = _posix_path(project_root or PROJECT_ROOT)

    base_text = (
        SKILL_TEMPLATE_PATH.read_text(encoding="utf-8")
        if SKILL_TEMPLATE_PATH.is_file()
        else "---\nname: home-audio-brain\ndescription: Query personal voice memory.\n---\n"
    )
    local_env_block = (
        "\n\n## Local Machine Paths (Auto-Configured)\n\n"
        f"- **Project Root**: `{root}`\n"
        f"- **Python Executable**: `{py}`\n"
        f"- **Quick Search Command**: `\"{py}\" -m core.cli search \"<query>\" --json`\n"
        f"- **Quick Day Command**: `\"{py}\" -m core.cli day YYYY-MM-DD --json`\n"
    )
    dest_file.write_text(base_text.rstrip() + local_env_block, encoding="utf-8")
    return dest_file
