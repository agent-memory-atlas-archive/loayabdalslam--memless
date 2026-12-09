from __future__ import annotations

from datetime import datetime
from typing import Any

from memless.core.temporal import resolve_and_insert_edge
from memless.models import (
    AgentContext,
    Edge,
    ExtractedFact,
    Node,
    NodeType,
    RememberResult,
    Visibility,
    new_id,
    utc_now,
)
from memless.providers.base import EmbeddingProvider, LLMProvider
from memless.storage.rust_store import RustGraphStore


class IngestionPipeline:
    """Ingests episodic text into Memless, extracts semantic facts, and resolves temporal contradictions."""

    def __init__(
        self,
        store: RustGraphStore,
        embedder: EmbeddingProvider,
        llm: LLMProvider,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.llm = llm

    def remember(
        self,
        text: str,
        ctx: AgentContext,
        valid_from: datetime | None = None,
        visibility: Visibility = Visibility.TEAM,
        metadata: dict[str, Any] | None = None,
        explicit_facts: list[ExtractedFact] | None = None,
    ) -> RememberResult:
        now = valid_from or utc_now()
        ns = ctx.namespaces[0] if ctx.namespaces else "default"

        episode_node = Node(
            id=new_id("ep"),
            node_type=NodeType.EPISODE,
            name=f"Episode {now.strftime('%Y-%m-%d %H:%M:%S')}",
            summary=text,
            properties={"raw_text": text, **(metadata or {})},
            embedding=self.embedder.embed(text),
            namespace=ns,
            owner_agent_id=ctx.agent_id,
            visibility=visibility,
            branch_id=ctx.branch_id,
            created_at=now,
            updated_at=now,
        )
        self.store.upsert_node(episode_node)

        facts = explicit_facts if explicit_facts is not None else self.llm.extract_facts(text)
        nodes_created: list[Node] = []
        edges_created: list[Edge] = []
        edges_superseded: list[Edge] = []

        for fact in facts:
            subj_node, subj_is_new = self._get_or_create_entity(
                name=fact.subject,
                node_type=fact.subject_type,
                ctx=ctx,
                visibility=visibility,
                timestamp=now,
            )
            if subj_is_new:
                nodes_created.append(subj_node)

            obj_node, obj_is_new = self._get_or_create_entity(
                name=fact.object,
                node_type=fact.object_type,
                ctx=ctx,
                visibility=visibility,
                timestamp=now,
            )
            if obj_is_new:
                nodes_created.append(obj_node)

            fact_text = fact.fact_text or f"{fact.subject} {fact.relation} {fact.object}"
            edge = Edge(
                source_id=subj_node.id,
                target_id=obj_node.id,
                relation=fact.relation.upper().replace(" ", "_"),
                fact_text=fact_text,
                properties=fact.properties,
                confidence=fact.confidence,
                embedding=self.embedder.embed(fact_text),
                namespace=ns,
                owner_agent_id=ctx.agent_id,
                visibility=visibility,
                branch_id=ctx.branch_id,
                valid_from=now,
                recorded_at=utc_now(),
                source_episode_id=episode_node.id,
            )

            replaces_name = fact.properties.get("replaced") if isinstance(fact.properties, dict) else None
            inserted, superseded = resolve_and_insert_edge(
                self.store,
                edge,
                ctx=ctx,
                exclusive=fact.exclusive_relation,
                replaces_target_name=replaces_name,
            )
            edges_created.append(inserted)
            edges_superseded.extend(superseded)

            # Link episode provenance to subject
            self.store.add_edge(
                Edge(
                    source_id=episode_node.id,
                    target_id=subj_node.id,
                    relation="MENTIONS",
                    fact_text=f"Episode mentions {subj_node.name}",
                    namespace=ns,
                    owner_agent_id=ctx.agent_id,
                    visibility=visibility,
                    branch_id=ctx.branch_id,
                    valid_from=now,
                    source_episode_id=episode_node.id,
                )
            )

        return RememberResult(
            episode_node=episode_node,
            nodes_created=nodes_created,
            edges_created=edges_created,
            edges_superseded=edges_superseded,
        )

    def _get_or_create_entity(
        self,
        name: str,
        node_type: NodeType,
        ctx: AgentContext,
        visibility: Visibility,
        timestamp: datetime,
    ) -> tuple[Node, bool]:
        existing = self.store.find_node_by_name(name, ctx)
        if existing:
            return existing, False

        ns = ctx.namespaces[0] if ctx.namespaces else "default"
        node = Node(
            id=new_id("nd"),
            node_type=node_type,
            name=name,
            summary="",
            embedding=self.embedder.embed(name),
            namespace=ns,
            owner_agent_id=ctx.agent_id,
            visibility=visibility,
            branch_id=ctx.branch_id,
            created_at=timestamp,
            updated_at=timestamp,
        )
        self.store.upsert_node(node)
        return node, True
