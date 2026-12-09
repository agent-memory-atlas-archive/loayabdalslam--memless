from __future__ import annotations

import argparse
import functools
import http.server
import json
import socketserver
import sys
from datetime import datetime, timezone
from pathlib import Path

import uvicorn

from memless.core.db import MemlessDB
from memless.mcp.server import MemlessMCPServer
from memless.models import AgentContext, QueryStrategy
from memless.providers.openai_compat import OpenAICompatEmbeddingProvider, OpenAICompatLLMProvider
from memless.server.api import create_app


def _build_db(args: argparse.Namespace) -> MemlessDB:
    embedder = None
    llm = None
    if getattr(args, "openai_model", None):
        llm = OpenAICompatLLMProvider(model=args.openai_model, base_url=args.openai_base_url)
    if getattr(args, "embed_model", None):
        embedder = OpenAICompatEmbeddingProvider(model=args.embed_model, base_url=args.openai_base_url)
    return MemlessDB(db_path=args.db, embedder=embedder, llm=llm)


def _run_quick_demo() -> None:
    print("Memless Rust-Powered Agentic Graph Database — One-Command Quick Demo\n")
    with MemlessDB(":memory:") as db:
        t1 = datetime(2026, 1, 10, tzinfo=timezone.utc)
        t2 = datetime(2026, 4, 20, tzinfo=timezone.utc)
        db.remember("OrderService uses Redis.", valid_from=t1)
        db.remember("OrderService depends on AuthService.", valid_from=t1)
        db.remember("AuthService uses Postgres.", valid_from=t1)
        db.remember("OrderService switched from Redis to Dragonfly because of memory overhead.", valid_from=t2)
        db.remember("أحمد يعمل في شركة النيل.", valid_from=t1)
        db.remember("أحمد يعمل في شركة المستقبل.", valid_from=t2)

        for q in [
            "What changed for OrderService and why?",
            "أحمد يعمل في أي شركة؟",
        ]:
            res = db.ask(q)
            print(f"Q: {q}\nStrategy: {res.strategy_used}\n{res.answer}\n")

        past = db.ask("What does OrderService use?", as_of=datetime(2026, 2, 1, tzinfo=timezone.utc))
        print(f"Time-Travel (Feb 2026):\n{past.answer}\n")
        print("Stats:", json.dumps(db.stats(), ensure_ascii=False))


def _serve_docs(port: int) -> None:
    root = Path(__file__).resolve().parent.parent
    docs_dir = root / "landing" if (root / "landing").exists() else root / "docs"
    if not docs_dir.exists():
        print(f"Docs directory not found at {docs_dir}")
        return
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(docs_dir))
    with socketserver.TCPServer(("127.0.0.1", port), handler) as httpd:
        print(f"Memless Landing & /docs running at http://127.0.0.1:{port} (Ctrl+C to stop)")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="memless", description="Memless Agentic Graph Database CLI")
    parser.add_argument("--db", default="memless.wal", help="Path to Memless WAL database file")
    parser.add_argument("--openai-model", default=None, help="Optional OpenAI-compatible chat model")
    parser.add_argument("--embed-model", default=None, help="Optional OpenAI-compatible embedding model")
    parser.add_argument("--openai-base-url", default=None, help="Optional OpenAI-compatible base URL")

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run a one-command interactive demonstration")

    p_docs = sub.add_parser("docs", help="Serve the Memless Landing Page & Docs website locally")
    p_docs.add_argument("--port", type=int, default=8000)

    p_rem = sub.add_parser("remember", help="Ingest a natural language memory")
    p_rem.add_argument("text", help="Memory text to ingest")
    p_rem.add_argument("--agent", default="default")
    p_rem.add_argument("--namespace", default="default")
    p_rem.add_argument("--branch", default="main")

    p_ask = sub.add_parser("ask", help="Query the graph using natural language")
    p_ask.add_argument("question", help="Natural language question")
    p_ask.add_argument("--strategy", default="auto", choices=["auto", "hybrid", "dsl", "multihop"])
    p_ask.add_argument("--agent", default="default")
    p_ask.add_argument("--namespace", default="default")
    p_ask.add_argument("--branch", default="main")
    p_ask.add_argument("--include-superseded", action="store_true")

    sub.add_parser("stats", help="Show graph statistics")
    sub.add_parser("version", help="Show Memless version and Rust core status")

    p_srv = sub.add_parser("serve", help="Run FastAPI HTTP server")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8080)

    p_studio = sub.add_parser("studio", help="Launch Memless Studio IDE + FastAPI server")
    p_studio.add_argument("--host", default="127.0.0.1")
    p_studio.add_argument("--port", type=int, default=8080)

    sub.add_parser("mcp", help="Run MCP server over stdio")

    args = parser.parse_args(argv)

    if args.command == "demo":
        _run_quick_demo()
        return 0

    if args.command == "docs":
        _serve_docs(args.port)
        return 0

    if args.command == "version":
        print(json.dumps({"memless": "0.2.0", "core": "rust_abi3", "python": sys.version.split()[0]}, indent=2))
        return 0

    db = _build_db(args)

    if args.command == "remember":
        ctx = AgentContext(agent_id=args.agent, namespaces=[args.namespace], branch_id=args.branch)
        res = db.remember(args.text, context=ctx)
        print(
            json.dumps(
                {
                    "episode_id": res.episode_node.id,
                    "nodes_created": [n.name for n in res.nodes_created],
                    "edges_created": len(res.edges_created),
                    "edges_superseded": len(res.edges_superseded),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if args.command == "ask":
        ctx = AgentContext(
            agent_id=args.agent,
            namespaces=[args.namespace],
            branch_id=args.branch,
            include_superseded=args.include_superseded,
        )
        res = db.ask(args.question, context=ctx, strategy=QueryStrategy(args.strategy))
        print(f"[{res.strategy_used}] {res.answer}")
        if res.reasoning_trace:
            print("\nTrace:")
            for line in res.reasoning_trace:
                print(f"  - {line}")
        return 0

    if args.command == "stats":
        print(json.dumps(db.stats(), ensure_ascii=False, indent=2))
        return 0

    if args.command in ("serve", "studio"):
        app = create_app(db=db)
        if args.command == "studio":
            print(f"Memless Studio running at http://{args.host}:{args.port}/studio")
        uvicorn.run(app, host=args.host, port=args.port)
        return 0

    if args.command == "mcp":
        MemlessMCPServer(db).serve_stdio()
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
