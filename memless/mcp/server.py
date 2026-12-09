from __future__ import annotations

import json
import sys
from datetime import datetime
from typing import Any

from memless.core.db import MemlessDB
from memless.models import AgentContext, QueryStrategy, Visibility


MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "memless_remember",
        "description": "Store an episodic memory in Memless, automatically extracting entities/facts and resolving bi-temporal contradictions.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Natural language text (Arabic or English) to remember."},
                "agent_id": {"type": "string", "default": "default"},
                "namespace": {"type": "string", "default": "default"},
                "branch_id": {"type": "string", "default": "main"},
                "visibility": {"type": "string", "enum": ["private", "team", "global"], "default": "team"},
            },
            "required": ["text"],
        },
    },
    {
        "name": "memless_ask",
        "description": "Query the Memless Agentic Graph Database using natural language (Arabic or English) with hybrid, DSL, or multi-hop routing.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "question": {"type": "string", "description": "Natural language question."},
                "strategy": {"type": "string", "enum": ["auto", "hybrid", "dsl", "multihop"], "default": "auto"},
                "agent_id": {"type": "string", "default": "default"},
                "namespaces": {"type": "array", "items": {"type": "string"}, "default": ["default"]},
                "branch_id": {"type": "string", "default": "main"},
                "as_of": {"type": "string", "description": "Optional ISO-8601 timestamp for bi-temporal time-travel."},
                "include_superseded": {"type": "boolean", "default": False},
            },
            "required": ["question"],
        },
    },
    {
        "name": "memless_fork_branch",
        "description": "Fork an isolated memory branch for agent experimentation or planning.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "branch_id": {"type": "string"},
                "from_branch": {"type": "string", "default": "main"},
                "description": {"type": "string", "default": ""},
                "agent_id": {"type": "string", "default": "default"},
            },
            "required": ["branch_id"],
        },
    },
    {
        "name": "memless_merge_branch",
        "description": "Merge an experimental memory branch back into a target branch.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "branch_id": {"type": "string"},
                "into": {"type": "string", "default": "main"},
            },
            "required": ["branch_id"],
        },
    },
    {
        "name": "memless_stats",
        "description": "Return node, edge, and branch counts for the Memless graph database.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


class MemlessMCPServer:
    """JSON-RPC 2.0 Model Context Protocol (MCP) server over stdio."""

    def __init__(self, db: MemlessDB) -> None:
        self.db = db

    def handle_request(self, req: dict[str, Any]) -> dict[str, Any] | None:
        req_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params") or {}

        if method == "notifications/initialized":
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "serverInfo": {"name": "memless", "version": "0.1.0"},
                    "capabilities": {"tools": {}},
                },
            }

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}}

        if method == "tools/call":
            name = params.get("name", "")
            args = params.get("arguments") or {}
            try:
                result_payload = self._dispatch_tool(name, args)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [
                            {"type": "text", "text": json.dumps(result_payload, ensure_ascii=False, indent=2)}
                        ]
                    },
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "isError": True,
                        "content": [{"type": "text", "text": f"Error executing {name}: {exc}"}],
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def _dispatch_tool(self, name: str, args: dict[str, Any]) -> Any:
        if name == "memless_remember":
            ctx = AgentContext(
                agent_id=args.get("agent_id", "default"),
                namespaces=[args.get("namespace", "default")],
                branch_id=args.get("branch_id", "main"),
            )
            res = self.db.remember(
                text=args["text"],
                context=ctx,
                visibility=Visibility(args.get("visibility", "team")),
            )
            return {
                "episode_id": res.episode_node.id,
                "nodes_created": [n.name for n in res.nodes_created],
                "edges_created": len(res.edges_created),
                "edges_superseded": len(res.edges_superseded),
            }

        if name == "memless_ask":
            as_of_raw = args.get("as_of")
            as_of = datetime.fromisoformat(as_of_raw) if as_of_raw else None
            ctx = AgentContext(
                agent_id=args.get("agent_id", "default"),
                namespaces=args.get("namespaces", ["default"]),
                branch_id=args.get("branch_id", "main"),
                as_of=as_of,
                include_superseded=bool(args.get("include_superseded", False)),
            )
            res = self.db.ask(
                question=args["question"],
                context=ctx,
                strategy=QueryStrategy(args.get("strategy", "auto")),
            )
            return {
                "answer": res.answer,
                "strategy_used": res.strategy_used,
                "reasoning_trace": res.reasoning_trace,
                "nodes_count": len(res.subgraph.nodes),
                "edges_count": len(res.subgraph.edges),
                "provenance": [p.model_dump(mode="json") for p in res.provenance],
            }

        if name == "memless_fork_branch":
            branch = self.db.fork_branch(
                branch_id=args["branch_id"],
                from_branch=args.get("from_branch", "main"),
                description=args.get("description", ""),
                context=AgentContext(agent_id=args.get("agent_id", "default")),
            )
            return branch.model_dump(mode="json")

        if name == "memless_merge_branch":
            return self.db.merge_branch(args["branch_id"], into=args.get("into", "main"))

        if name == "memless_stats":
            return self.db.stats()

        raise ValueError(f"Unknown tool: {name}")

    def serve_stdio(self) -> None:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError:
                continue
            resp = self.handle_request(req)
            if resp is not None:
                sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                sys.stdout.flush()
