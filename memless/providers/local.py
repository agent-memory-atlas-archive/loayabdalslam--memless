from __future__ import annotations

import hashlib
import math
import re
from typing import Any

from memless.models import ExtractedFact, NodeType, Subgraph

ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
TOKEN_RE = re.compile(r"[\w\u0600-\u06FF]+", re.UNICODE)

# Relations where a new fact typically supersedes an older active fact for the same subject
EXCLUSIVE_RELATIONS = {
    "WORKS_AT",
    "LIVES_IN",
    "USES_DATABASE",
    "USES_CACHE",
    "USES_MODEL",
    "STATUS_IS",
    "ASSIGNED_TO",
    "REPORTS_TO",
    "ROLE_IS",
    "DECIDED_TO_USE",
    "CURRENT_PHASE",
}


def is_arabic(text: str) -> bool:
    return bool(ARABIC_RE.search(text))


def normalize_arabic(text: str) -> str:
    text = re.sub(r"[إأآا]", "ا", text)
    text = re.sub(r"ى", "ي", text)
    text = re.sub(r"ة", "ه", text)
    text = re.sub(r"[\u064B-\u0652]", "", text)
    return text


def tokenize(text: str) -> list[str]:
    norm = normalize_arabic(text.lower())
    return TOKEN_RE.findall(norm)


class LocalHashEmbeddingProvider:
    """Zero-dependency multilingual (English + Arabic) hashed n-gram embedding provider (Rust-accelerated when available)."""

    def __init__(self, dimension: int = 256) -> None:
        self.dimension = dimension
        try:
            from memless._core import embed_local_rs

            self._rs_embed = embed_local_rs
        except ImportError:
            self._rs_embed = None

    def embed(self, text: str) -> list[float]:
        if self._rs_embed is not None:
            return self._rs_embed(text, self.dimension)
        vec = [0.0] * self.dimension
        tokens = tokenize(text)
        if not tokens:
            return vec

        features: list[tuple[str, float]] = []
        for tok in tokens:
            features.append((f"w:{tok}", 2.0))
            if len(tok) >= 3:
                padded = f"<{tok}>"
                for i in range(len(padded) - 2):
                    features.append((f"c3:{padded[i:i+3]}", 0.6))
        for i in range(len(tokens) - 1):
            features.append((f"b:{tokens[i]}_{tokens[i+1]}", 1.2))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dimension
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign * weight

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [self.embed(t) for t in texts]


class LocalHeuristicLLMProvider:
    """Offline heuristic provider for extraction, NL-to-DSL compilation, multi-hop, and synthesis."""

    # (regex, relation, exclusive, subj_type, obj_type)
    EN_PATTERNS: list[tuple[re.Pattern[str], str, bool, NodeType, NodeType]] = [
        (
            re.compile(
                r"(?P<subj>[A-Za-z0-9_\- ]{2,40}?)\s+(?:switched|migrated|moved)\s+(?:from\s+(?P<old>[A-Za-z0-9_\- .]{2,40}?)\s+)?to\s+(?P<obj>[A-Za-z0-9_\- .]{2,40}?)(?:\s+(?:because|for|due to)\s+(?P<reason>[^.;]+))?(?:[.;]|$)",
                re.IGNORECASE,
            ),
            "USES",
            True,
            NodeType.ENTITY,
            NodeType.ENTITY,
        ),
        (
            re.compile(
                r"(?P<subj>[A-Za-z0-9_\- ]{2,40}?)\s+(?:works at|joined|is employed at)\s+(?P<obj>[A-Za-z0-9_\- .]{2,40}?)(?:[.;,]|$)",
                re.IGNORECASE,
            ),
            "WORKS_AT",
            True,
            NodeType.ENTITY,
            NodeType.ENTITY,
        ),
        (
            re.compile(
                r"(?P<subj>[A-Za-z0-9_\- ]{2,40}?)\s+(?:lives in|moved to|is based in)\s+(?P<obj>[A-Za-z0-9_\- .]{2,40}?)(?:[.;,]|$)",
                re.IGNORECASE,
            ),
            "LIVES_IN",
            True,
            NodeType.ENTITY,
            NodeType.ENTITY,
        ),
        (
            re.compile(
                r"(?P<subj>[A-Za-z0-9_\- ]{2,40}?)\s+(?:uses|adopted|chose|selected|runs on)\s+(?P<obj>[A-Za-z0-9_\- .]{2,40}?)(?:\s+(?:for|as)\s+(?P<role>[A-Za-z0-9_\- ]{2,30}))?(?:[.;,]|$)",
                re.IGNORECASE,
            ),
            "USES",
            False,
            NodeType.ENTITY,
            NodeType.ENTITY,
        ),
        (
            re.compile(
                r"(?P<subj>[A-Za-z0-9_\- ]{2,40}?)\s+(?:decided to|approved)\s+(?P<obj>[^.;]+?)(?:[.;]|$)",
                re.IGNORECASE,
            ),
            "DECIDED",
            False,
            NodeType.ENTITY,
            NodeType.DECISION,
        ),
        (
            re.compile(
                r"(?P<subj>[A-Za-z0-9_\- ]{2,40}?)\s+(?:depends on|requires|calls)\s+(?P<obj>[A-Za-z0-9_\- .]{2,40}?)(?:[.;,]|$)",
                re.IGNORECASE,
            ),
            "DEPENDS_ON",
            False,
            NodeType.ENTITY,
            NodeType.ENTITY,
        ),
        (
            re.compile(
                r"(?P<subj>[A-Za-z0-9_\- ]{2,40}?)\s+(?:owns|maintains|leads|created|built)\s+(?P<obj>[A-Za-z0-9_\- .]{2,40}?)(?:[.;,]|$)",
                re.IGNORECASE,
            ),
            "OWNS",
            False,
            NodeType.ENTITY,
            NodeType.ENTITY,
        ),
    ]

    AR_PATTERNS: list[tuple[re.Pattern[str], str, bool, NodeType, NodeType]] = [
        (
            re.compile(
                r"(?P<subj>[\u0600-\u06FFa-zA-Z0-9_\- ]{2,40}?)\s+(?:يعمل في|شغال في|انضم إلى|انضم الى)\s+(?P<obj>[\u0600-\u06FFa-zA-Z0-9_\- .]{2,40}?)(?:[.;،]|$)"
            ),
            "WORKS_AT",
            True,
            NodeType.ENTITY,
            NodeType.ENTITY,
        ),
        (
            re.compile(
                r"(?P<subj>[\u0600-\u06FFa-zA-Z0-9_\- ]{2,40}?)\s+(?:يستخدم|بيستخدم|اعتمد|اختار)\s+(?P<obj>[\u0600-\u06FFa-zA-Z0-9_\- .]{2,40}?)(?:\s+(?:بدل|بدلاً من|بدلا من)\s+(?P<old>[\u0600-\u06FFa-zA-Z0-9_\- .]{2,40}?))?(?:[.;،]|$)"
            ),
            "USES",
            False,
            NodeType.ENTITY,
            NodeType.ENTITY,
        ),
        (
            re.compile(
                r"(?P<subj>[\u0600-\u06FFa-zA-Z0-9_\- ]{2,40}?)\s+(?:قرر|اتخذ قرار)\s+(?P<obj>[^.;،]+?)(?:[.;،]|$)"
            ),
            "DECIDED",
            False,
            NodeType.ENTITY,
            NodeType.DECISION,
        ),
        (
            re.compile(
                r"(?P<subj>[\u0600-\u06FFa-zA-Z0-9_\- ]{2,40}?)\s+(?:يدير|مسؤول عن|بنى|طور)\s+(?P<obj>[\u0600-\u06FFa-zA-Z0-9_\- .]{2,40}?)(?:[.;،]|$)"
            ),
            "OWNS",
            False,
            NodeType.ENTITY,
            NodeType.ENTITY,
        ),
    ]

    def extract_facts(self, text: str) -> list[ExtractedFact]:
        facts: list[ExtractedFact] = []
        sentences = [s.strip() for s in re.split(r"[.\n!?؟]+", text) if s.strip()]
        patterns = self.AR_PATTERNS + self.EN_PATTERNS

        for sentence in sentences:
            matched = False
            for pattern, relation, exclusive, subj_type, obj_type in patterns:
                m = pattern.search(sentence)
                if not m:
                    continue
                subj = m.group("subj").strip(" ,:-")
                obj = m.group("obj").strip(" ,:-")
                if not subj or not obj or subj.lower() == obj.lower():
                    continue
                props: dict[str, Any] = {}
                rel = relation
                is_exclusive = exclusive or (rel in EXCLUSIVE_RELATIONS)

                if "role" in m.groupdict() and m.group("role"):
                    role = m.group("role").strip().upper().replace(" ", "_")
                    rel = f"USES_{role}"
                    is_exclusive = True
                if "old" in m.groupdict() and m.group("old"):
                    props["replaced"] = m.group("old").strip()
                    is_exclusive = True
                if "reason" in m.groupdict() and m.group("reason"):
                    props["reason"] = m.group("reason").strip()

                facts.append(
                    ExtractedFact(
                        subject=subj,
                        subject_type=subj_type,
                        relation=rel,
                        object=obj,
                        object_type=obj_type,
                        fact_text=sentence,
                        confidence=0.9,
                        exclusive_relation=is_exclusive,
                        properties=props,
                    )
                )
                matched = True
                break
            if not matched:
                # Fallback: still attach key capitalized/named terms as mentions if available
                pass
        return facts

    def compile_dsl(self, question: str, schema_hint: dict[str, Any]) -> dict[str, Any]:
        """Rule-based compiler from natural language (AR/EN) to GraphDSL AST."""
        q_lower = question.lower()
        q_norm = normalize_arabic(q_lower)

        # Detect temporal flags
        include_superseded = any(
            kw in q_norm
            for kw in [
                "history",
                "changed",
                "previously",
                "before",
                "used to",
                "old",
                "evolution",
                "تاريخ",
                "اتغير",
                "تغير",
                "قبل",
                "سابقا",
                "قديم",
            ]
        )

        # Detect aggregation / counting intent first (e.g., "How many tools were called?")
        if any(
            kw in q_norm
            for kw in [
                "how many",
                "count",
                "total",
                "number of",
                "كم",
                "عدد",
                "اجمالي",
            ]
        ):
            op = "aggregate"
        # Detect shortest path / connection intent
        elif any(
            kw in q_norm
            for kw in [
                "path between",
                "connected to",
                "connection between",
                "how is",
                "related to",
                "علاقه بين",
                "مسار بين",
                "يربط",
            ]
        ):
            op = "shortest_path"
        # Detect provenance / execution trace intent
        elif any(
            kw in q_norm
            for kw in [
                "why",
                "provenance",
                "trace",
                "tool",
                "decision",
                "step",
                "run",
                "ليه",
                "سبب",
                "اداه",
                "ادوات",
                "قرار",
                "خطوات",
                "تتبع",
            ]
        ):
            op = "trace_provenance"
        else:
            op = "traverse"

        # Detect optional node_type filter
        node_type: str | None = None
        type_keywords = {
            "tool_call": ["tool", "tools", "اداه", "ادوات"],
            "decision": ["decision", "decisions", "قرار", "قرارات"],
            "run": ["run", "runs", "تشغيل"],
            "step": ["step", "steps", "خطوه", "خطوات"],
            "episode": ["episode", "conversation", "محادثه", "حدث"],
            "agent": ["agent", "agents", "وكيل"],
        }
        for nt, kws in type_keywords.items():
            if any(k in q_norm for k in kws):
                node_type = nt
                break

        # Extract candidate entity terms from known node names in schema_hint
        known_names: list[str] = schema_hint.get("sample_node_names", [])
        matched_entities: list[str] = []
        for name in sorted(known_names, key=len, reverse=True):
            if len(name) >= 2 and normalize_arabic(name.lower()) in q_norm:
                matched_entities.append(name)

        # Detect relation filter
        relation_filter: str | None = None
        known_relations: list[str] = schema_hint.get("relations", [])
        for rel in known_relations:
            rel_words = rel.lower().replace("_", " ")
            if rel_words in q_lower or rel.lower() in q_lower:
                relation_filter = rel
                break

        return {
            "operation": op,
            "seed_entities": matched_entities[:3],
            "search_text": question,
            "node_type": node_type,
            "relation": relation_filter,
            "max_hops": 2,
            "include_superseded": include_superseded,
            "limit": 25,
        }

    def plan_multihop_step(
        self,
        question: str,
        current_subgraph: Subgraph,
        step_index: int,
        history: list[str],
    ) -> dict[str, Any]:
        if step_index == 0 and not current_subgraph.nodes:
            return {"action": "seed_search", "query": question}

        q_norm = normalize_arabic(question.lower())
        wants_history = any(
            k in q_norm
            for k in ["changed", "before", "history", "previously", "تغير", "اتغير", "قبل", "ليه", "why"]
        )
        wants_provenance = any(
            k in q_norm
            for k in ["why", "who", "tool", "decision", "source", "ليه", "مين", "سبب", "قرار", "اداه"]
        )

        if step_index == 1 and wants_provenance and "trace_provenance" not in history:
            return {
                "action": "trace_provenance",
                "node_ids": [n.id for n in current_subgraph.nodes[:5]],
            }
        if step_index <= 2 and wants_history and "expand_history" not in history:
            return {
                "action": "expand_history",
                "node_ids": [n.id for n in current_subgraph.nodes[:5]],
            }
        if step_index < 2 and len(current_subgraph.nodes) < 12 and "expand_neighbors" not in history:
            return {
                "action": "expand_neighbors",
                "node_ids": [n.id for n in current_subgraph.nodes[:5]],
            }
        return {"action": "finish"}

    def synthesize_answer(
        self,
        question: str,
        subgraph: Subgraph,
        reasoning_trace: list[str],
    ) -> str:
        arabic = is_arabic(question)
        if not subgraph.nodes and not subgraph.edges:
            return (
                "لم أجد معلومات مطابقة في الـ Graph لهذا الاستعلام."
                if arabic
                else "No matching facts or entities were found in the graph for this query."
            )

        node_map = {n.id: n for n in subgraph.nodes}
        lines: list[str] = []

        if subgraph.edges:
            header = "النتائج المستخرجة من الـ Graph:" if arabic else "Grounded findings from the graph:"
            lines.append(header)
            for edge in subgraph.edges[:10]:
                src = node_map.get(edge.source_id)
                tgt = node_map.get(edge.target_id)
                src_name = src.name if src else edge.source_id
                tgt_name = tgt.name if tgt else edge.target_id
                status = ""
                if edge.superseded_by or edge.valid_to is not None:
                    status = " [تاريخي/مُستبدل]" if arabic else " [historical/superseded]"
                detail = f" — {edge.fact_text}" if edge.fact_text else ""
                lines.append(f"- {src_name} --[{edge.relation}]--> {tgt_name}{status}{detail}")
        else:
            header = "الكيانات المطابقة في الـ Graph:" if arabic else "Matching nodes in the graph:"
            lines.append(header)
            for node in subgraph.nodes[:10]:
                summary = f": {node.summary}" if node.summary else ""
                lines.append(f"- [{node.node_type.value}] {node.name}{summary}")

        return "\n".join(lines)
