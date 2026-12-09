from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from memless.models import ExtractedFact, Subgraph


@runtime_checkable
class EmbeddingProvider(Protocol):
    dimension: int

    def embed(self, text: str) -> list[float]:
        """Return a dense float vector for the given text."""
        ...

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Return dense float vectors for a batch of texts."""
        ...


@runtime_checkable
class LLMProvider(Protocol):
    def extract_facts(self, text: str) -> list[ExtractedFact]:
        """Extract structured subject-relation-object facts from raw text."""
        ...

    def compile_dsl(self, question: str, schema_hint: dict[str, Any]) -> dict[str, Any]:
        """Translate a natural language question into a GraphDSL plan dict."""
        ...

    def plan_multihop_step(
        self,
        question: str,
        current_subgraph: Subgraph,
        step_index: int,
        history: list[str],
    ) -> dict[str, Any]:
        """Decide the next hop action: expand, time_travel, trace_provenance, or finish."""
        ...

    def synthesize_answer(
        self,
        question: str,
        subgraph: Subgraph,
        reasoning_trace: list[str],
    ) -> str:
        """Synthesize a grounded natural language answer from the retrieved subgraph."""
        ...
