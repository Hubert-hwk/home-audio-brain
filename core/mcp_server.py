"""本地个人语音记忆 MCP Server（零外部依赖，标准 stdio JSON-RPC 2.0）.

让本机任意支持 MCP 的 Agent（Antigravity、Codex、Claude Code、Hermes 等）
都能直接检索与调用你的个人语音记忆库，而不必人工翻文件夹。

暴露 4 个只读工具：
- search_voice_memory : 按关键词/场景/日期/人物全文搜索语音记忆
- get_day_memories    : 获取某一天的全部语音记忆时间线（含原文）
- list_recent_memories: 列出最近的语音记忆片段
- get_memory_stats    : 查看记忆库总量、总时长与场景分布

启动方式：
  python -m core.cli mcp
  或 python -m core.mcp_server
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from typing import Any, Final, TextIO

from core import __version__
from core.memory import MemoryStore
from core.settings import load_config

_PROTOCOL_VERSION: Final[str] = "2024-11-05"

_TOOLS: Final[list[dict[str, Any]]] = [
    {
        "name": "search_voice_memory",
        "description": (
            "Search the user's personal voice memory archive (monologue ideas, "
            "social conversations, work meetings, ambient logs) by keyword, scene, date, or speaker."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search keywords in Chinese or English (leave empty to filter only).",
                },
                "scene": {
                    "type": "string",
                    "enum": ["monologue", "social", "meeting", "ambient"],
                    "description": "Optional scene filter.",
                },
                "date": {
                    "type": "string",
                    "description": "Optional date filter in YYYY-MM-DD format.",
                },
                "date_from": {
                    "type": "string",
                    "description": "Optional start date filter (inclusive, YYYY-MM-DD).",
                },
                "date_to": {
                    "type": "string",
                    "description": "Optional end date filter (inclusive, YYYY-MM-DD).",
                },
                "speaker": {
                    "type": "string",
                    "description": "Optional speaker filter (e.g. '我', '老王').",
                },
                "limit": {
                    "type": "integer",
                    "default": 8,
                    "description": "Maximum number of results to return (1-30).",
                },
                "include_transcript": {
                    "type": "boolean",
                    "default": False,
                    "description": "Whether to include full raw transcripts.",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_day_memories",
        "description": (
            "Get all personal voice memories recorded on a specific date (YYYY-MM-DD), "
            "ordered chronologically, including transcripts and voice bookmarks."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "date": {
                    "type": "string",
                    "description": "Target date in YYYY-MM-DD format (defaults to today if omitted).",
                },
            },
        },
    },
    {
        "name": "list_recent_memories",
        "description": "List the most recently recorded personal voice memories.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "limit": {
                    "type": "integer",
                    "default": 10,
                    "description": "Maximum number of items (1-30).",
                },
                "scene": {
                    "type": "string",
                    "enum": ["monologue", "social", "meeting", "ambient"],
                    "description": "Optional scene filter.",
                },
            },
        },
    },
    {
        "name": "get_memory_stats",
        "description": "Return summary statistics of the user's personal voice memory archive.",
        "inputSchema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "list_open_commitments",
        "description": "List open (or done/dismissed) verbal commitments and action items extracted from past conversations.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "person": {
                    "type": "string",
                    "description": "Optional person/speaker filter (e.g. '我', '老王').",
                },
                "status": {
                    "type": "string",
                    "enum": ["open", "done", "dismissed", "all"],
                    "default": "open",
                    "description": "Commitment status filter (default 'open').",
                },
                "limit": {
                    "type": "integer",
                    "default": 20,
                    "description": "Maximum number of items (1-50).",
                },
            },
        },
    },
    {
        "name": "get_person_history",
        "description": "Get interaction profile, recent conversations, and open commitments for a specific person/speaker.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Person or speaker name (e.g. '老王').",
                },
                "limit": {
                    "type": "integer",
                    "default": 15,
                    "description": "Maximum number of recent conversations (1-30).",
                },
            },
            "required": ["name"],
        },
    },
]


class MemoryMcpServer:
    """个人语音记忆 MCP 协议处理器（可脱离 stdio 直接单测）."""

    def __init__(self, store: MemoryStore) -> None:
        self._store = store

    def handle_request(self, message: dict[str, Any]) -> dict[str, Any] | None:
        """处理单条 JSON-RPC 2.0 消息；通知类消息返回 None."""
        method = message.get("method")
        req_id = message.get("id")
        params = message.get("params") or {}

        # JSON-RPC 通知没有 id，无需返回响应
        if req_id is None:
            return None

        if method == "initialize":
            return self._ok(
                req_id,
                {
                    "protocolVersion": _PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {
                        "name": "home-audio-brain-memory",
                        "version": __version__,
                    },
                },
            )

        if method == "ping":
            return self._ok(req_id, {})

        if method == "tools/list":
            return self._ok(req_id, {"tools": _TOOLS})

        if method == "tools/call":
            tool_name = params.get("name", "")
            args = params.get("arguments") or {}
            try:
                payload = self._call_tool(tool_name, args)
            except Exception as exc:  # noqa: BLE001
                return self._ok(
                    req_id,
                    {
                        "content": [{"type": "text", "text": f"Error: {exc}"}],
                        "isError": True,
                    },
                )
            return self._ok(
                req_id,
                {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(payload, ensure_ascii=False, indent=2),
                        }
                    ],
                    "isError": False,
                },
            )

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def _call_tool(self, name: str, args: dict[str, Any]) -> Any:
        if name == "search_voice_memory":
            limit = max(1, min(30, int(args.get("limit", 8))))
            include_tr = bool(args.get("include_transcript", False))
            items, parsed = self._store.search_with_parsed(
                str(args.get("query", "")),
                scene=args.get("scene"),
                date=args.get("date"),
                date_from=args.get("date_from"),
                date_to=args.get("date_to"),
                speaker=args.get("speaker"),
                limit=limit,
            )
            return {
                "count": len(items),
                "parsed_filters": parsed.to_filter_dict(),
                "results": [item.to_dict(include_transcript=include_tr) for item in items],
            }

        if name == "get_day_memories":
            date_str = str(args.get("date") or datetime.now().strftime("%Y-%m-%d"))
            items = self._store.list_by_date(date_str)
            return {
                "date": date_str,
                "count": len(items),
                "memories": [item.to_dict(include_transcript=True) for item in items],
            }

        if name == "list_recent_memories":
            limit = max(1, min(30, int(args.get("limit", 10))))
            items = self._store.list_recent(limit=limit, scene=args.get("scene"))
            return {
                "count": len(items),
                "memories": [item.to_dict(include_transcript=False) for item in items],
            }

        if name == "get_memory_stats":
            return self._store.stats()

        if name == "list_open_commitments":
            limit = max(1, min(50, int(args.get("limit", 20))))
            status = str(args.get("status") or "open")
            items = self._store.list_commitments(
                status=status,
                person=args.get("person"),
                limit=limit,
            )
            return {
                "count": len(items),
                "commitments": [c.to_dict() for c in items],
            }

        if name == "get_person_history":
            person_name = str(args.get("name", "")).strip()
            limit = max(1, min(30, int(args.get("limit", 15))))
            return self._store.get_person_profile(person_name, limit=limit)

        raise ValueError(f"Unknown tool: {name}")

    @staticmethod
    def _ok(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}


def serve_stdio(
    store: MemoryStore,
    *,
    stdin: TextIO = sys.stdin,
    stdout: TextIO = sys.stdout,
) -> None:
    """运行基于换行分隔 JSON-RPC 的 stdio MCP 服务."""
    if stdin is sys.stdin and hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8-sig")
    if stdout is sys.stdout and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    server = MemoryMcpServer(store)
    for raw_line in stdin:
        line = raw_line.lstrip("\ufeff").strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError as exc:
            err = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
            stdout.write(json.dumps(err, ensure_ascii=False) + "\n")
            stdout.flush()
            continue

        response = server.handle_request(message)
        if response is not None:
            stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
            stdout.flush()


def main() -> int:
    from core.memory import open_memory_store

    config = load_config()
    store = open_memory_store(config)
    serve_stdio(store)
    return 0


if __name__ == "__main__":
    sys.exit(main())
