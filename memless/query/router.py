from __future__ import annotations

from memless.models import AgentContext, QueryResult, QueryStrategy
from memless.providers.local import normalize_arabic
from memless.query.compiler import NLQueryCompiler
from memless.query.multihop import MultiHopPlanner
from memless.query.semantic import HybridSemanticRetriever


class QueryRouter:
    """Routes natural language questions to Hybrid, DSL Compiler, or Agentic Multi-Hop Planner."""

    DSL_KEYWORDS = [
        "how many",
        "count",
        "total",
        "number of",
        "path between",
        "connected to",
        "connection between",
        "كم",
        "عدد",
        "اجمالي",
        "مسار بين",
        "علاقه بين",
    ]

    MULTIHOP_KEYWORDS = [
        "why",
        "how did",
        "who changed",
        "what changed",
        "explain",
        "because",
        "decision",
        "previously",
        "history",
        "evolution",
        "ليه",
        "لماذا",
        "مين غير",
        "اتغير",
        "تغير",
        "سبب",
        "قرار",
        "تاريخ",
    ]

    def __init__(
        self,
        hybrid: HybridSemanticRetriever,
        compiler: NLQueryCompiler,
        multihop: MultiHopPlanner,
    ) -> None:
        self.hybrid = hybrid
        self.compiler = compiler
        self.multihop = multihop

    def choose_strategy(self, question: str) -> QueryStrategy:
        q_norm = normalize_arabic(question.lower())
        if any(kw in q_norm for kw in self.DSL_KEYWORDS):
            return QueryStrategy.DSL
        if any(kw in q_norm for kw in self.MULTIHOP_KEYWORDS):
            return QueryStrategy.MULTIHOP
        return QueryStrategy.HYBRID

    def ask(
        self,
        question: str,
        ctx: AgentContext,
        strategy: QueryStrategy = QueryStrategy.AUTO,
    ) -> QueryResult:
        chosen = self.choose_strategy(question) if strategy == QueryStrategy.AUTO else strategy
        if chosen == QueryStrategy.DSL:
            return self.compiler.query(question, ctx)
        if chosen == QueryStrategy.MULTIHOP:
            return self.multihop.query(question, ctx)
        return self.hybrid.query(question, ctx)
