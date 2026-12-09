from __future__ import annotations

from memless.models import AgentContext, QueryResult
from memless.providers.base import LLMProvider
from memless.providers.local import is_arabic
from memless.query.dsl import GraphDSLExecutor, GraphQueryPlan
from memless.storage.rust_store import RustGraphStore


class NLQueryCompiler:
    """Compiles natural language into deterministic GraphDSL plans and executes them."""

    def __init__(
        self,
        store: RustGraphStore,
        llm: LLMProvider,
        executor: GraphDSLExecutor,
    ) -> None:
        self.store = store
        self.llm = llm
        self.executor = executor

    def query(self, question: str, ctx: AgentContext) -> QueryResult:
        schema_hint = self.store.get_schema_hint(ctx)
        raw_plan = self.llm.compile_dsl(question, schema_hint)
        plan = GraphQueryPlan.model_validate(raw_plan)

        subgraph, provenance, metadata, trace = self.executor.execute(plan, ctx)

        if plan.operation == "aggregate":
            arabic = is_arabic(question)
            n_cnt = metadata.get("node_count", len(subgraph.nodes))
            e_cnt = metadata.get("edge_count", len(subgraph.edges))
            if arabic:
                answer = f"الإحصاء من الـ Graph: يوجد {n_cnt} عقدة (Nodes) و {e_cnt} علاقة (Edges) مطابقة للاستعلام."
            else:
                answer = f"Graph aggregation result: {n_cnt} matching nodes and {e_cnt} matching edges."
            if subgraph.nodes:
                names = ", ".join(n.name for n in subgraph.nodes[:10])
                answer += f"\n({names})"
        else:
            answer = self.llm.synthesize_answer(question, subgraph, trace)

        return QueryResult(
            question=question,
            answer=answer,
            strategy_used="dsl",
            compiled_plan=plan.model_dump(),
            subgraph=subgraph,
            provenance=provenance,
            reasoning_trace=trace,
            metadata=metadata,
        )
