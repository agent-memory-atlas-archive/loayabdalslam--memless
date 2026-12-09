from __future__ import annotations

from memless.core.provenance import ProvenanceTracker
from memless.models import (
    AgentContext,
    Edge,
    Node,
    ProvenanceRef,
    QueryResult,
    Subgraph,
)
from memless.providers.base import EmbeddingProvider, LLMProvider
from memless.query.semantic import HybridSemanticRetriever
from memless.storage.rust_store import RustGraphStore


class MultiHopPlanner:
    """Iterative agentic planner that explores the graph hop-by-hop until enough evidence is gathered."""

    def __init__(
        self,
        store: RustGraphStore,
        embedder: EmbeddingProvider,
        llm: LLMProvider,
        provenance: ProvenanceTracker,
        hybrid: HybridSemanticRetriever,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.llm = llm
        self.provenance = provenance
        self.hybrid = hybrid

    def query(self, question: str, ctx: AgentContext, max_steps: int = 4) -> QueryResult:
        nodes_acc: dict[str, Node] = {}
        edges_acc: dict[str, Edge] = {}
        prov_acc: dict[str, ProvenanceRef] = {}
        trace: list[str] = []
        history: list[str] = []

        for step in range(max_steps):
            current_sub = Subgraph(nodes=list(nodes_acc.values()), edges=list(edges_acc.values()))
            decision = self.llm.plan_multihop_step(question, current_sub, step, history)
            action = decision.get("action", "finish")
            history.append(action)

            if action == "seed_search":
                q = decision.get("query") or question
                res = self.hybrid.query(q, ctx, top_k_seeds=4, max_hops=1)
                for n in res.subgraph.nodes:
                    nodes_acc[n.id] = n
                for e in res.subgraph.edges:
                    edges_acc[e.id] = e
                for p in res.provenance:
                    key = p.node_id or p.episode_id or p.summary
                    prov_acc[key] = p
                trace.append(f"Step {step+1} [seed_search]: found {len(res.subgraph.nodes)} nodes, {len(res.subgraph.edges)} edges")

            elif action == "expand_neighbors":
                target_ids = decision.get("node_ids") or list(nodes_acc.keys())[:5]
                ns, es = self.store.expand_subgraph(target_ids, ctx, max_hops=1, max_nodes=35)
                for n in ns:
                    nodes_acc[n.id] = n
                for e in es:
                    if e.relation != "MENTIONS":
                        edges_acc[e.id] = e
                trace.append(f"Step {step+1} [expand_neighbors]: graph now has {len(nodes_acc)} nodes, {len(edges_acc)} edges")

            elif action == "expand_history":
                target_ids = decision.get("node_ids") or list(nodes_acc.keys())[:5]
                hist_ctx = ctx.model_copy(update={"include_superseded": True, "as_of": None})
                ns, es = self.store.expand_subgraph(target_ids, hist_ctx, max_hops=1, max_nodes=35)
                for n in ns:
                    nodes_acc[n.id] = n
                for e in es:
                    if e.relation != "MENTIONS":
                        edges_acc[e.id] = e
                trace.append(f"Step {step+1} [expand_history]: pulled historical/superseded edges -> total {len(edges_acc)} edges")

            elif action == "trace_provenance":
                target_ids = decision.get("node_ids") or list(nodes_acc.keys())[:5]
                sub, refs = self.provenance.trace_provenance(target_ids, ctx, max_hops=2)
                for n in sub.nodes:
                    nodes_acc[n.id] = n
                for e in sub.edges:
                    if e.relation != "MENTIONS":
                        edges_acc[e.id] = e
                for p in refs:
                    key = p.node_id or p.episode_id or p.summary
                    prov_acc[key] = p
                trace.append(f"Step {step+1} [trace_provenance]: attached {len(refs)} provenance references")

            else:
                trace.append(f"Step {step+1} [finish]: sufficient evidence collected.")
                break

        final_sub = Subgraph(nodes=list(nodes_acc.values()), edges=list(edges_acc.values()))
        answer = self.llm.synthesize_answer(question, final_sub, trace)

        return QueryResult(
            question=question,
            answer=answer,
            strategy_used="multihop",
            subgraph=final_sub,
            provenance=list(prov_acc.values()),
            reasoning_trace=trace,
            metadata={"steps_executed": len(history), "actions": history},
        )
