from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from memless.core.provenance import ProvenanceTracker
from memless.core.temporal import resolve_and_insert_edge
from memless.ingest.pipeline import IngestionPipeline
from memless.models import (
    AgentContext,
    Branch,
    Edge,
    ExtractedFact,
    Node,
    NodeType,
    ProvenanceRef,
    QueryResult,
    QueryStrategy,
    RememberResult,
    Subgraph,
    Visibility,
    utc_now,
)
from memless.providers.base import EmbeddingProvider, LLMProvider
from memless.providers.local import LocalHashEmbeddingProvider, LocalHeuristicLLMProvider
from memless.query.compiler import NLQueryCompiler
from memless.query.dsl import GraphDSLExecutor, GraphQueryPlan
from memless.query.multihop import MultiHopPlanner
from memless.query.router import QueryRouter
from memless.query.semantic import HybridSemanticRetriever
from memless.storage.rust_store import RustGraphStore


class MemlessDB:
    """
    Embedded-first Rust-powered Agentic Graph Database with bi-temporal memory,
    branching, execution provenance, multi-agent scopes, and natural language querying.
    """

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        embedder: EmbeddingProvider | None = None,
        llm: LLMProvider | None = None,
    ) -> None:
        self.store = RustGraphStore(db_path=db_path)
        self.backend = "rust"
        self.embedder: EmbeddingProvider = embedder or LocalHashEmbeddingProvider()
        self.llm: LLMProvider = llm or LocalHeuristicLLMProvider()

        self.provenance = ProvenanceTracker(self.store, self.embedder)
        self.ingestion = IngestionPipeline(self.store, self.embedder, self.llm)

        self.dsl_executor = GraphDSLExecutor(self.store, self.embedder, self.provenance)
        self.hybrid_retriever = HybridSemanticRetriever(self.store, self.embedder, self.llm)
        self.nl_compiler = NLQueryCompiler(self.store, self.llm, self.dsl_executor)
        self.multihop_planner = MultiHopPlanner(
            self.store, self.embedder, self.llm, self.provenance, self.hybrid_retriever
        )
        self.router = QueryRouter(self.hybrid_retriever, self.nl_compiler, self.multihop_planner)

    def __enter__(self) -> MemlessDB:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        self.store.close()

    def _ctx(
        self,
        context: AgentContext | None = None,
        agent_id: str | None = None,
        namespace: str | None = None,
        branch_id: str | None = None,
        as_of: datetime | None = None,
        include_superseded: bool | None = None,
    ) -> AgentContext:
        ctx = context.model_copy(deep=True) if context else AgentContext()
        if agent_id is not None:
            ctx.agent_id = agent_id
        if namespace is not None:
            ctx.namespaces = [namespace]
        if branch_id is not None:
            ctx.branch_id = branch_id
        if as_of is not None:
            ctx.as_of = as_of
        if include_superseded is not None:
            ctx.include_superseded = include_superseded
        return ctx

    # ------------------------------------------------------------------
    # Direct Graph API
    # ------------------------------------------------------------------

    def add_node(
        self,
        name: str,
        node_type: NodeType = NodeType.ENTITY,
        summary: str = "",
        properties: dict[str, Any] | None = None,
        visibility: Visibility = Visibility.TEAM,
        context: AgentContext | None = None,
        created_at: datetime | None = None,
    ) -> Node:
        ctx = self._ctx(context)
        now = created_at or utc_now()
        node = Node(
            node_type=node_type,
            name=name,
            summary=summary,
            properties=properties or {},
            embedding=self.embedder.embed(f"{name} {summary}".strip()),
            namespace=ctx.namespaces[0],
            owner_agent_id=ctx.agent_id,
            visibility=visibility,
            branch_id=ctx.branch_id,
            created_at=now,
            updated_at=now,
        )
        return self.store.upsert_node(node)

    def add_edge(
        self,
        source_id: str,
        target_id: str,
        relation: str,
        fact_text: str = "",
        properties: dict[str, Any] | None = None,
        confidence: float = 1.0,
        valid_from: datetime | None = None,
        exclusive: bool = False,
        visibility: Visibility = Visibility.TEAM,
        context: AgentContext | None = None,
        source_episode_id: str | None = None,
    ) -> tuple[Edge, list[Edge]]:
        ctx = self._ctx(context)
        vf = valid_from or utc_now()
        edge = Edge(
            source_id=source_id,
            target_id=target_id,
            relation=relation.upper().replace(" ", "_"),
            fact_text=fact_text,
            properties=properties or {},
            confidence=confidence,
            embedding=self.embedder.embed(fact_text or relation),
            namespace=ctx.namespaces[0],
            owner_agent_id=ctx.agent_id,
            visibility=visibility,
            branch_id=ctx.branch_id,
            valid_from=vf,
            recorded_at=utc_now(),
            source_episode_id=source_episode_id,
        )
        return resolve_and_insert_edge(self.store, edge, ctx=ctx, exclusive=exclusive)

    def invalidate_edge(self, edge_id: str, valid_to: datetime | None = None) -> Edge | None:
        return self.store.invalidate_edge(edge_id, valid_to=valid_to)

    def get_node(self, node_id: str, context: AgentContext | None = None) -> Node | None:
        return self.store.get_node(node_id, ctx=context)

    def list_nodes(
        self,
        context: AgentContext | None = None,
        node_type: NodeType | None = None,
        limit: int = 100,
    ) -> list[Node]:
        return self.store.list_nodes(self._ctx(context), node_type=node_type, limit=limit)

    def get_edges(
        self,
        context: AgentContext | None = None,
        source_id: str | None = None,
        target_id: str | None = None,
        node_id: str | None = None,
        relation: str | None = None,
        limit: int = 200,
    ) -> list[Edge]:
        return self.store.get_edges(
            self._ctx(context),
            source_id=source_id,
            target_id=target_id,
            node_id=node_id,
            relation=relation,
            limit=limit,
        )

    # ------------------------------------------------------------------
    # Episodic & Semantic Ingestion
    # ------------------------------------------------------------------

    def remember(
        self,
        text: str,
        context: AgentContext | None = None,
        agent_id: str | None = None,
        namespace: str | None = None,
        branch_id: str | None = None,
        valid_from: datetime | None = None,
        visibility: Visibility = Visibility.TEAM,
        metadata: dict[str, Any] | None = None,
        explicit_facts: list[ExtractedFact] | None = None,
    ) -> RememberResult:
        ctx = self._ctx(context, agent_id=agent_id, namespace=namespace, branch_id=branch_id)
        return self.ingestion.remember(
            text=text,
            ctx=ctx,
            valid_from=valid_from,
            visibility=visibility,
            metadata=metadata,
            explicit_facts=explicit_facts,
        )

    # ------------------------------------------------------------------
    # Natural Language & DSL Querying
    # ------------------------------------------------------------------

    def ask(
        self,
        question: str,
        context: AgentContext | None = None,
        strategy: QueryStrategy | str = QueryStrategy.AUTO,
        agent_id: str | None = None,
        namespace: str | None = None,
        branch_id: str | None = None,
        as_of: datetime | None = None,
        include_superseded: bool | None = None,
    ) -> QueryResult:
        ctx = self._ctx(
            context,
            agent_id=agent_id,
            namespace=namespace,
            branch_id=branch_id,
            as_of=as_of,
            include_superseded=include_superseded,
        )
        strat = QueryStrategy(strategy) if isinstance(strategy, str) else strategy
        return self.router.ask(question, ctx, strategy=strat)

    def query_dsl(
        self,
        plan: GraphQueryPlan | dict[str, Any],
        context: AgentContext | None = None,
    ) -> QueryResult:
        ctx = self._ctx(context)
        parsed = plan if isinstance(plan, GraphQueryPlan) else GraphQueryPlan.model_validate(plan)
        subgraph, provenance, metadata, trace = self.dsl_executor.execute(parsed, ctx)
        answer = self.llm.synthesize_answer(parsed.search_text or parsed.operation, subgraph, trace)
        return QueryResult(
            question=parsed.search_text or parsed.operation,
            answer=answer,
            strategy_used="dsl",
            compiled_plan=parsed.model_dump(),
            subgraph=subgraph,
            provenance=provenance,
            reasoning_trace=trace,
            metadata=metadata,
        )

    # ------------------------------------------------------------------
    # Execution & Provenance Graph API
    # ------------------------------------------------------------------

    def start_run(
        self,
        goal: str,
        context: AgentContext | None = None,
        metadata: dict[str, Any] | None = None,
        visibility: Visibility = Visibility.TEAM,
    ) -> Node:
        return self.provenance.start_run(goal, self._ctx(context), metadata=metadata, visibility=visibility)

    def record_step(
        self,
        run_id: str,
        name: str,
        summary: str,
        context: AgentContext | None = None,
        parent_step_id: str | None = None,
        properties: dict[str, Any] | None = None,
        visibility: Visibility = Visibility.TEAM,
    ) -> Node:
        return self.provenance.record_step(
            run_id,
            name,
            summary,
            self._ctx(context),
            parent_step_id=parent_step_id,
            properties=properties,
            visibility=visibility,
        )

    def record_tool_call(
        self,
        step_id: str,
        tool_name: str,
        tool_input: dict[str, Any],
        tool_output: Any,
        context: AgentContext | None = None,
        visibility: Visibility = Visibility.TEAM,
    ) -> Node:
        return self.provenance.record_tool_call(
            step_id, tool_name, tool_input, tool_output, self._ctx(context), visibility=visibility
        )

    def record_decision(
        self,
        step_id: str,
        decision: str,
        rationale: str,
        context: AgentContext | None = None,
        influenced_by_node_ids: list[str] | None = None,
        visibility: Visibility = Visibility.TEAM,
    ) -> Node:
        return self.provenance.record_decision(
            step_id,
            decision,
            rationale,
            self._ctx(context),
            influenced_by_node_ids=influenced_by_node_ids,
            visibility=visibility,
        )

    def trace_provenance(
        self,
        node_ids: list[str],
        context: AgentContext | None = None,
        max_hops: int = 3,
    ) -> tuple[Subgraph, list[ProvenanceRef]]:
        return self.provenance.trace_provenance(node_ids, self._ctx(context), max_hops=max_hops)

    # ------------------------------------------------------------------
    # Branching API
    # ------------------------------------------------------------------

    def fork_branch(
        self,
        branch_id: str,
        from_branch: str = "main",
        description: str = "",
        context: AgentContext | None = None,
        fork_timestamp: datetime | None = None,
    ) -> Branch:
        ctx = self._ctx(context)
        return self.store.create_branch(
            branch_id=branch_id,
            parent_branch_id=from_branch,
            description=description,
            created_by=ctx.agent_id,
            fork_timestamp=fork_timestamp,
        )

    def merge_branch(self, branch_id: str, into: str = "main") -> dict[str, int]:
        return self.store.merge_branch(branch_id, target_branch_id=into)

    def discard_branch(self, branch_id: str, purge_data: bool = True) -> dict[str, int]:
        return self.store.discard_branch(branch_id, purge_data=purge_data)

    def list_branches(self) -> list[Branch]:
        return self.store.list_branches()

    def stats(self, context: AgentContext | None = None) -> dict[str, Any]:
        return self.store.stats(ctx=context)
