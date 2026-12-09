from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from memless._core import RustGraphEngine
from memless.models import AgentContext, Branch, Edge, Node, NodeType, utc_now


def _iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def _ctx_json(ctx: AgentContext) -> str:
    return json.dumps(
        {
            "agent_id": ctx.agent_id,
            "namespaces": ctx.namespaces,
            "branch_id": ctx.branch_id,
            "as_of": _iso(ctx.as_of),
            "include_superseded": ctx.include_superseded,
            "include_global": ctx.include_global,
        }
    )


class RustGraphStore:
    """High-performance Rust-backed Graph Store (PyO3) with durable WAL, FTS, SIMD vectors, and BFS."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        self._engine = RustGraphEngine(self.db_path, _iso(utc_now()) or "")

    def flush(self) -> None:
        self._engine.flush()

    def close(self) -> None:
        self._engine.close()

    # ------------------------------------------------------------------
    # Branch management
    # ------------------------------------------------------------------

    def create_branch(
        self,
        branch_id: str,
        parent_branch_id: str = "main",
        description: str = "",
        created_by: str = "default",
        fork_timestamp: datetime | None = None,
    ) -> Branch:
        ts = fork_timestamp or utc_now()
        branch = Branch(
            id=branch_id,
            parent_branch_id=parent_branch_id,
            fork_timestamp=ts,
            status="active",
            description=description,
            created_by=created_by,
            created_at=utc_now(),
        )
        raw = self._engine.create_branch(branch.model_dump_json())
        return Branch.model_validate_json(raw)

    def get_branch(self, branch_id: str) -> Branch | None:
        raw = self._engine.get_branch(branch_id)
        return Branch.model_validate_json(raw) if raw else None

    def list_branches(self) -> list[Branch]:
        raw = self._engine.list_branches()
        return [Branch.model_validate(item) for item in json.loads(raw)]

    def merge_branch(self, branch_id: str, target_branch_id: str = "main") -> dict[str, int]:
        n, e = self._engine.merge_branch(branch_id, target_branch_id, _iso(utc_now()) or "")
        return {"nodes_merged": n, "edges_merged": e}

    def discard_branch(self, branch_id: str, purge_data: bool = True) -> dict[str, int]:
        n, e = self._engine.discard_branch(branch_id, purge_data)
        return {"nodes_removed": n, "edges_removed": e}

    # ------------------------------------------------------------------
    # Node operations
    # ------------------------------------------------------------------

    def upsert_node(self, node: Node) -> Node:
        self._engine.upsert_node(node.model_dump_json())
        return node

    def get_node(self, node_id: str, ctx: AgentContext | None = None) -> Node | None:
        raw = self._engine.get_node(node_id, _ctx_json(ctx) if ctx else None)
        return Node.model_validate_json(raw) if raw else None

    def find_node_by_name(
        self,
        name: str,
        ctx: AgentContext,
        node_type: NodeType | None = None,
    ) -> Node | None:
        raw = self._engine.find_node_by_name(name, _ctx_json(ctx), node_type.value if node_type else None)
        return Node.model_validate_json(raw) if raw else None

    def list_nodes(
        self,
        ctx: AgentContext,
        node_type: NodeType | None = None,
        limit: int = 100,
    ) -> list[Node]:
        raw = self._engine.list_nodes(_ctx_json(ctx), node_type.value if node_type else None, limit)
        return [Node.model_validate(item) for item in json.loads(raw)]

    # ------------------------------------------------------------------
    # Edge operations
    # ------------------------------------------------------------------

    def add_edge(self, edge: Edge) -> Edge:
        self._engine.add_edge(edge.model_dump_json())
        return edge

    def invalidate_edge(
        self,
        edge_id: str,
        valid_to: datetime | None = None,
        superseded_by: str | None = None,
    ) -> Edge | None:
        now = utc_now()
        vt = valid_to or now
        raw = self._engine.invalidate_edge(edge_id, _iso(vt) or "", _iso(now) or "", superseded_by)
        return Edge.model_validate_json(raw) if raw else None

    def resolve_and_insert_edge(
        self,
        new_edge: Edge,
        ctx: AgentContext,
        exclusive: bool = False,
        replaces_target_name: str | None = None,
    ) -> tuple[Edge, list[Edge]]:
        ins_raw, sup_raw = self._engine.resolve_and_insert_edge(
            new_edge.model_dump_json(),
            _ctx_json(ctx),
            exclusive,
            replaces_target_name,
            _iso(utc_now()) or "",
        )
        inserted = Edge.model_validate_json(ins_raw)
        superseded = [Edge.model_validate(item) for item in json.loads(sup_raw)]
        return inserted, superseded

    def get_edges(
        self,
        ctx: AgentContext,
        source_id: str | None = None,
        target_id: str | None = None,
        node_id: str | None = None,
        relation: str | None = None,
        limit: int = 200,
    ) -> list[Edge]:
        raw = self._engine.get_edges(_ctx_json(ctx), source_id, target_id, node_id, relation, limit)
        return [Edge.model_validate(item) for item in json.loads(raw)]

    # ------------------------------------------------------------------
    # Search & Traversal
    # ------------------------------------------------------------------

    def search_nodes_fts(self, query: str, ctx: AgentContext, limit: int = 20) -> list[Node]:
        raw = self._engine.search_nodes_fts(query, _ctx_json(ctx), limit)
        return [Node.model_validate(item) for item in json.loads(raw)]

    def search_edges_fts(self, query: str, ctx: AgentContext, limit: int = 20) -> list[Edge]:
        raw = self._engine.search_edges_fts(query, _ctx_json(ctx), limit)
        return [Edge.model_validate(item) for item in json.loads(raw)]

    def search_nodes_vector(
        self,
        query_vec: list[float],
        ctx: AgentContext,
        limit: int = 20,
        node_type: NodeType | None = None,
    ) -> list[tuple[Node, float]]:
        raw = self._engine.search_nodes_vector(
            query_vec, _ctx_json(ctx), limit, node_type.value if node_type else None
        )
        return [(Node.model_validate(n), float(score)) for n, score in json.loads(raw)]

    def expand_subgraph(
        self,
        seed_node_ids: list[str],
        ctx: AgentContext,
        max_hops: int = 2,
        relation: str | None = None,
        max_nodes: int = 50,
    ) -> tuple[list[Node], list[Edge]]:
        n_raw, e_raw = self._engine.expand_subgraph(seed_node_ids, _ctx_json(ctx), max_hops, relation, max_nodes)
        nodes = [Node.model_validate(item) for item in json.loads(n_raw)]
        edges = [Edge.model_validate(item) for item in json.loads(e_raw)]
        return nodes, edges

    def shortest_path(
        self,
        start_node_id: str,
        end_node_id: str,
        ctx: AgentContext,
        max_hops: int = 5,
    ) -> tuple[list[Node], list[Edge]]:
        n_raw, e_raw = self._engine.shortest_path(start_node_id, end_node_id, _ctx_json(ctx), max_hops)
        nodes = [Node.model_validate(item) for item in json.loads(n_raw)]
        edges = [Edge.model_validate(item) for item in json.loads(e_raw)]
        return nodes, edges

    def get_schema_hint(self, ctx: AgentContext) -> dict[str, Any]:
        nodes = self.list_nodes(ctx, limit=200)
        edges = self.get_edges(ctx, limit=200)
        return {
            "node_types": sorted({n.node_type.value for n in nodes}),
            "relations": sorted({e.relation for e in edges}),
            "sample_node_names": [n.name for n in nodes if n.node_type != NodeType.EPISODE][:60],
        }

    def stats(self, ctx: AgentContext | None = None) -> dict[str, Any]:
        raw = self._engine.stats(_ctx_json(ctx) if ctx else None)
        return json.loads(raw)
