from __future__ import annotations

from typing import Any

from memless.models import (
    AgentContext,
    Edge,
    Node,
    NodeType,
    ProvenanceRef,
    Subgraph,
    Visibility,
    new_id,
)
from memless.providers.base import EmbeddingProvider
from memless.storage.rust_store import RustGraphStore


class ProvenanceTracker:
    """First-class execution & provenance graph manager for Agentic Workflows."""

    def __init__(self, store: RustGraphStore, embedder: EmbeddingProvider) -> None:
        self.store = store
        self.embedder = embedder

    def start_run(
        self,
        goal: str,
        ctx: AgentContext,
        metadata: dict[str, Any] | None = None,
        visibility: Visibility = Visibility.TEAM,
    ) -> Node:
        run_node = Node(
            id=new_id("run"),
            node_type=NodeType.RUN,
            name=f"Run: {goal[:60]}",
            summary=goal,
            properties={"goal": goal, **(metadata or {})},
            embedding=self.embedder.embed(goal),
            namespace=ctx.namespaces[0],
            owner_agent_id=ctx.agent_id,
            visibility=visibility,
            branch_id=ctx.branch_id,
        )
        self.store.upsert_node(run_node)

        # Ensure agent node exists and link EXECUTED_RUN
        agent_node = self.store.find_node_by_name(ctx.agent_id, ctx, node_type=NodeType.AGENT)
        if not agent_node:
            agent_node = Node(
                id=new_id("ag"),
                node_type=NodeType.AGENT,
                name=ctx.agent_id,
                summary=f"Agent {ctx.agent_id}",
                embedding=self.embedder.embed(f"agent {ctx.agent_id}"),
                namespace=ctx.namespaces[0],
                owner_agent_id=ctx.agent_id,
                visibility=visibility,
                branch_id=ctx.branch_id,
            )
            self.store.upsert_node(agent_node)

        self.store.add_edge(
            Edge(
                source_id=agent_node.id,
                target_id=run_node.id,
                relation="EXECUTED_RUN",
                fact_text=f"Agent {ctx.agent_id} started run for goal: {goal}",
                namespace=ctx.namespaces[0],
                owner_agent_id=ctx.agent_id,
                visibility=visibility,
                branch_id=ctx.branch_id,
            )
        )
        return run_node

    def record_step(
        self,
        run_id: str,
        name: str,
        summary: str,
        ctx: AgentContext,
        parent_step_id: str | None = None,
        properties: dict[str, Any] | None = None,
        visibility: Visibility = Visibility.TEAM,
    ) -> Node:
        step_node = Node(
            id=new_id("stp"),
            node_type=NodeType.STEP,
            name=name,
            summary=summary,
            properties={"run_id": run_id, **(properties or {})},
            embedding=self.embedder.embed(f"{name} {summary}"),
            namespace=ctx.namespaces[0],
            owner_agent_id=ctx.agent_id,
            visibility=visibility,
            branch_id=ctx.branch_id,
        )
        self.store.upsert_node(step_node)

        src_id = parent_step_id or run_id
        rel = "NEXT_STEP" if parent_step_id else "HAS_STEP"
        self.store.add_edge(
            Edge(
                source_id=src_id,
                target_id=step_node.id,
                relation=rel,
                fact_text=f"Step '{name}': {summary}",
                namespace=ctx.namespaces[0],
                owner_agent_id=ctx.agent_id,
                visibility=visibility,
                branch_id=ctx.branch_id,
            )
        )
        return step_node

    def record_tool_call(
        self,
        step_id: str,
        tool_name: str,
        tool_input: dict[str, Any],
        tool_output: Any,
        ctx: AgentContext,
        visibility: Visibility = Visibility.TEAM,
    ) -> Node:
        summary = f"Tool {tool_name} called with {tool_input} -> {str(tool_output)[:200]}"
        tool_node = Node(
            id=new_id("tl"),
            node_type=NodeType.TOOL_CALL,
            name=tool_name,
            summary=summary,
            properties={"tool_name": tool_name, "input": tool_input, "output": tool_output},
            embedding=self.embedder.embed(summary),
            namespace=ctx.namespaces[0],
            owner_agent_id=ctx.agent_id,
            visibility=visibility,
            branch_id=ctx.branch_id,
        )
        self.store.upsert_node(tool_node)
        self.store.add_edge(
            Edge(
                source_id=step_id,
                target_id=tool_node.id,
                relation="CALLED_TOOL",
                fact_text=summary,
                namespace=ctx.namespaces[0],
                owner_agent_id=ctx.agent_id,
                visibility=visibility,
                branch_id=ctx.branch_id,
            )
        )
        return tool_node

    def record_decision(
        self,
        step_id: str,
        decision: str,
        rationale: str,
        ctx: AgentContext,
        influenced_by_node_ids: list[str] | None = None,
        visibility: Visibility = Visibility.TEAM,
    ) -> Node:
        dec_node = Node(
            id=new_id("dec"),
            node_type=NodeType.DECISION,
            name=decision,
            summary=rationale,
            properties={"decision": decision, "rationale": rationale},
            embedding=self.embedder.embed(f"{decision} {rationale}"),
            namespace=ctx.namespaces[0],
            owner_agent_id=ctx.agent_id,
            visibility=visibility,
            branch_id=ctx.branch_id,
        )
        self.store.upsert_node(dec_node)
        self.store.add_edge(
            Edge(
                source_id=step_id,
                target_id=dec_node.id,
                relation="MADE_DECISION",
                fact_text=f"Decision: {decision} (Rationale: {rationale})",
                namespace=ctx.namespaces[0],
                owner_agent_id=ctx.agent_id,
                visibility=visibility,
                branch_id=ctx.branch_id,
            )
        )
        for dep_id in influenced_by_node_ids or []:
            self.store.add_edge(
                Edge(
                    source_id=dec_node.id,
                    target_id=dep_id,
                    relation="INFLUENCED_BY",
                    fact_text=f"Decision '{decision}' was influenced by {dep_id}",
                    namespace=ctx.namespaces[0],
                    owner_agent_id=ctx.agent_id,
                    visibility=visibility,
                    branch_id=ctx.branch_id,
                )
            )
        return dec_node

    def trace_provenance(
        self,
        node_ids: list[str],
        ctx: AgentContext,
        max_hops: int = 3,
    ) -> tuple[Subgraph, list[ProvenanceRef]]:
        """Walk provenance edges (episodes, runs, steps, tool calls, decisions) around target nodes."""
        hist_ctx = ctx.model_copy(update={"include_superseded": True})
        nodes, edges = self.store.expand_subgraph(node_ids, hist_ctx, max_hops=max_hops, max_nodes=60)

        node_map = {n.id: n for n in nodes}
        # Also pull source_episode_id nodes directly
        for edge in list(edges):
            if edge.source_episode_id and edge.source_episode_id not in node_map:
                ep = self.store.get_node(edge.source_episode_id, hist_ctx)
                if ep:
                    node_map[ep.id] = ep

        prov_types = {NodeType.EPISODE, NodeType.RUN, NodeType.STEP, NodeType.TOOL_CALL, NodeType.DECISION}
        refs: list[ProvenanceRef] = []
        for n in node_map.values():
            if n.node_type in prov_types:
                refs.append(
                    ProvenanceRef(
                        episode_id=n.id if n.node_type == NodeType.EPISODE else None,
                        node_id=n.id,
                        summary=f"[{n.node_type.value}] {n.name}: {n.summary}"[:240],
                        timestamp=n.created_at,
                    )
                )

        return Subgraph(nodes=list(node_map.values()), edges=edges), refs
