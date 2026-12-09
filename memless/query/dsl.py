from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from memless.core.provenance import ProvenanceTracker
from memless.models import (
    AgentContext,
    Edge,
    Node,
    NodeType,
    ProvenanceRef,
    Subgraph,
)
from memless.providers.base import EmbeddingProvider
from memless.storage.rust_store import RustGraphStore


class GraphQueryPlan(BaseModel):
    """Deterministic GraphDSL AST executed against RustGraphStore."""

    operation: Literal["traverse", "aggregate", "shortest_path", "trace_provenance"] = "traverse"
    seed_entities: list[str] = Field(default_factory=list)
    search_text: str = ""
    node_type: str | None = None
    relation: str | None = None
    max_hops: int = Field(default=2, ge=1, le=5)
    include_superseded: bool = False
    limit: int = Field(default=25, ge=1, le=200)


class GraphDSLExecutor:
    def __init__(
        self,
        store: RustGraphStore,
        embedder: EmbeddingProvider,
        provenance: ProvenanceTracker,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.provenance = provenance

    def _resolve_seeds(self, plan: GraphQueryPlan, ctx: AgentContext) -> list[Node]:
        seeds: dict[str, Node] = {}
        for name in plan.seed_entities:
            node = self.store.find_node_by_name(name, ctx)
            if node:
                seeds[node.id] = node

        if not seeds and plan.search_text:
            for n in self.store.search_nodes_fts(plan.search_text, ctx, limit=5):
                seeds[n.id] = n
            if not seeds:
                vec = self.embedder.embed(plan.search_text)
                for n, _ in self.store.search_nodes_vector(vec, ctx, limit=5):
                    seeds[n.id] = n
        return list(seeds.values())

    def execute(
        self,
        plan: GraphQueryPlan,
        ctx: AgentContext,
    ) -> tuple[Subgraph, list[ProvenanceRef], dict[str, Any], list[str]]:
        exec_ctx = ctx.model_copy(
            update={"include_superseded": ctx.include_superseded or plan.include_superseded}
        )
        trace: list[str] = [f"DSL execute: operation={plan.operation}, include_superseded={exec_ctx.include_superseded}"]
        metadata: dict[str, Any] = {"operation": plan.operation}
        provenance_refs: list[ProvenanceRef] = []

        if plan.operation == "aggregate":
            nt = NodeType(plan.node_type) if plan.node_type in {t.value for t in NodeType} else None
            nodes = self.store.list_nodes(exec_ctx, node_type=nt, limit=plan.limit)
            edges = self.store.get_edges(exec_ctx, relation=plan.relation, limit=plan.limit)
            if plan.seed_entities:
                seed_nodes = self._resolve_seeds(plan, exec_ctx)
                seed_ids = [n.id for n in seed_nodes]
                if seed_ids:
                    sub_nodes, sub_edges = self.store.expand_subgraph(
                        seed_ids, exec_ctx, max_hops=plan.max_hops, relation=plan.relation
                    )
                    if nt:
                        sub_nodes = [n for n in sub_nodes if n.node_type == nt]
                    nodes, edges = sub_nodes, sub_edges
            metadata["node_count"] = len(nodes)
            metadata["edge_count"] = len(edges)
            trace.append(f"Aggregated {len(nodes)} nodes and {len(edges)} edges (node_type={plan.node_type})")
            return Subgraph(nodes=nodes, edges=edges), provenance_refs, metadata, trace

        if plan.operation == "shortest_path":
            seeds = self._resolve_seeds(plan, exec_ctx)
            if len(seeds) >= 2:
                path_nodes, path_edges = self.store.shortest_path(
                    seeds[0].id, seeds[1].id, exec_ctx, max_hops=max(plan.max_hops, 4)
                )
                trace.append(
                    f"Shortest path from '{seeds[0].name}' to '{seeds[1].name}': {len(path_edges)} hops"
                )
                metadata["path_length"] = len(path_edges)
                return Subgraph(nodes=path_nodes, edges=path_edges), provenance_refs, metadata, trace
            trace.append("Shortest path requires 2 resolved entities; falling back to traverse.")

        if plan.operation == "trace_provenance":
            seeds = self._resolve_seeds(plan, exec_ctx)
            if not seeds and plan.node_type:
                nt = NodeType(plan.node_type) if plan.node_type in {t.value for t in NodeType} else None
                seeds = self.store.list_nodes(exec_ctx, node_type=nt, limit=5)
            seed_ids = [n.id for n in seeds]
            if seed_ids:
                sub, refs = self.provenance.trace_provenance(seed_ids, exec_ctx, max_hops=max(plan.max_hops, 3))
                trace.append(f"Traced provenance from {len(seed_ids)} seed(s): found {len(refs)} provenance items")
                return sub, refs, metadata, trace

        # Default: traverse
        seeds = self._resolve_seeds(plan, exec_ctx)
        if not seeds:
            nt = NodeType(plan.node_type) if plan.node_type in {t.value for t in NodeType} else None
            nodes = self.store.list_nodes(exec_ctx, node_type=nt, limit=plan.limit)
            edges = self.store.get_edges(exec_ctx, relation=plan.relation, limit=plan.limit)
            trace.append(f"No specific seeds matched; returned top {len(nodes)} nodes and {len(edges)} edges")
            return Subgraph(nodes=nodes, edges=edges), provenance_refs, metadata, trace

        nodes, edges = self.store.expand_subgraph(
            [n.id for n in seeds],
            exec_ctx,
            max_hops=plan.max_hops,
            relation=plan.relation,
            max_nodes=plan.limit,
        )
        # Filter out pure MENTIONS noise if semantic edges exist
        non_mention_edges = [e for e in edges if e.relation != "MENTIONS"]
        if non_mention_edges:
            edges = non_mention_edges
        trace.append(f"Traversed {plan.max_hops} hops from {[s.name for s in seeds]} -> {len(nodes)} nodes, {len(edges)} edges")
        provenance_refs = self._collect_provenance(edges, exec_ctx)
        return Subgraph(nodes=nodes, edges=edges), provenance_refs, metadata, trace

    def _collect_provenance(self, edges: list[Edge], ctx: AgentContext) -> list[ProvenanceRef]:
        refs: list[ProvenanceRef] = []
        seen: set[str] = set()
        for e in edges:
            if e.source_episode_id and e.source_episode_id not in seen:
                seen.add(e.source_episode_id)
                ep = self.store.get_node(e.source_episode_id, ctx)
                if ep:
                    refs.append(
                        ProvenanceRef(
                            episode_id=ep.id,
                            edge_id=e.id,
                            summary=ep.summary[:200],
                            timestamp=ep.created_at,
                        )
                    )
        return refs
