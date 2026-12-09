from __future__ import annotations

import json
import os
from typing import Any

import httpx

from memless.models import ExtractedFact, NodeType, Subgraph


class OpenAICompatEmbeddingProvider:
    """OpenAI-compatible embedding provider (OpenAI, OpenRouter, Ollama, vLLM, Gemini compat)."""

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        api_key: str | None = None,
        base_url: str | None = None,
        dimension: int = 1536,
        timeout: float = 30.0,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.dimension = dimension
        self.timeout = timeout

    def embed(self, text: str) -> list[float]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        resp = httpx.post(
            f"{self.base_url}/embeddings",
            headers=headers,
            json={"model": self.model, "input": texts},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()["data"]
        data.sort(key=lambda item: item["index"])
        vectors = [item["embedding"] for item in data]
        if vectors:
            self.dimension = len(vectors[0])
        return vectors


class OpenAICompatLLMProvider:
    """OpenAI-compatible LLM provider for extraction, NL-to-DSL compilation, multi-hop, and synthesis."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 45.0,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.timeout = timeout

    def _chat(self, system: str, user: str, json_mode: bool = False) -> str:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0.0,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        resp = httpx.post(
            f"{self.base_url}/chat/completions",
            headers=headers,
            json=payload,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]

    def extract_facts(self, text: str) -> list[ExtractedFact]:
        system = (
            "Extract atomic knowledge graph facts from the text as JSON: "
            '{"facts": [{"subject": str, "subject_type": "entity|concept|agent|decision|artifact", '
            '"relation": "UPPER_SNAKE_CASE", "object": str, "object_type": "entity|concept|agent|decision|artifact", '
            '"fact_text": str, "confidence": 0.0-1.0, "exclusive_relation": bool, "properties": {}}]}'
        )
        raw = self._chat(system, text, json_mode=True)
        parsed = json.loads(raw)
        facts: list[ExtractedFact] = []
        for item in parsed.get("facts", []):
            try:
                facts.append(
                    ExtractedFact(
                        subject=item["subject"],
                        subject_type=NodeType(item.get("subject_type", "entity")),
                        relation=item["relation"].upper().replace(" ", "_"),
                        object=item["object"],
                        object_type=NodeType(item.get("object_type", "entity")),
                        fact_text=item.get("fact_text", ""),
                        confidence=float(item.get("confidence", 0.9)),
                        exclusive_relation=bool(item.get("exclusive_relation", False)),
                        properties=item.get("properties", {}),
                    )
                )
            except Exception:
                continue
        return facts

    def compile_dsl(self, question: str, schema_hint: dict[str, Any]) -> dict[str, Any]:
        system = (
            "Compile the user's natural language question into a Memless GraphDSL JSON plan with keys: "
            "operation ('traverse'|'aggregate'|'shortest_path'|'trace_provenance'), "
            "seed_entities (list[str]), search_text (str), node_type (str|null), relation (str|null), "
            "max_hops (int 1-4), include_superseded (bool), limit (int)."
        )
        raw = self._chat(
            system,
            json.dumps({"question": question, "schema": schema_hint}, ensure_ascii=False),
            json_mode=True,
        )
        return json.loads(raw)

    def plan_multihop_step(
        self,
        question: str,
        current_subgraph: Subgraph,
        step_index: int,
        history: list[str],
    ) -> dict[str, Any]:
        system = (
            "You are a graph query planner. Choose next action as JSON: "
            '{"action": "seed_search"|"expand_neighbors"|"expand_history"|"trace_provenance"|"finish", '
            '"query": str (optional), "node_ids": list[str] (optional)}.'
        )
        summary = {
            "question": question,
            "step_index": step_index,
            "history": history,
            "nodes": [{"id": n.id, "type": n.node_type.value, "name": n.name} for n in current_subgraph.nodes[:15]],
            "edges": [
                {
                    "source": e.source_id,
                    "relation": e.relation,
                    "target": e.target_id,
                    "historical": bool(e.superseded_by or e.valid_to),
                }
                for e in current_subgraph.edges[:20]
            ],
        }
        raw = self._chat(system, json.dumps(summary, ensure_ascii=False), json_mode=True)
        return json.loads(raw)

    def synthesize_answer(
        self,
        question: str,
        subgraph: Subgraph,
        reasoning_trace: list[str],
    ) -> str:
        system = (
            "Answer the user's question concisely using ONLY the provided graph evidence. "
            "Respond in the same language as the question (Arabic or English). "
            "Distinguish clearly between current facts and historical/superseded facts."
        )
        node_map = {n.id: n.name for n in subgraph.nodes}
        evidence = {
            "nodes": [{"name": n.name, "type": n.node_type.value, "summary": n.summary} for n in subgraph.nodes[:20]],
            "edges": [
                {
                    "source": node_map.get(e.source_id, e.source_id),
                    "relation": e.relation,
                    "target": node_map.get(e.target_id, e.target_id),
                    "fact": e.fact_text,
                    "valid_from": e.valid_from.isoformat(),
                    "valid_to": e.valid_to.isoformat() if e.valid_to else None,
                    "superseded": bool(e.superseded_by),
                }
                for e in subgraph.edges[:30]
            ],
            "trace": reasoning_trace,
        }
        return self._chat(
            system,
            json.dumps({"question": question, "evidence": evidence}, ensure_ascii=False),
            json_mode=False,
        )
