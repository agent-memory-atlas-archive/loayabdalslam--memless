from __future__ import annotations

from memless.models import (
    AgentContext,
    Node,
    NodeType,
    ProvenanceRef,
    QueryResult,
    Subgraph,
)
from memless.providers.base import EmbeddingProvider, LLMProvider
from memless.storage.rust_store import RustGraphStore
from memless.storage.vector_index import cosine_similarity, reciprocal_rank_fusion


class HybridSemanticRetriever:
    """Combines Vector Similarity + Rust BM25 FTS via RRF, then expands k-hop graph neighborhoods."""

    def __init__(
        self,
        store: RustGraphStore,
        embedder: EmbeddingProvider,
        llm: LLMProvider,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.llm = llm

    def query(
        self,
        question: str,
        ctx: AgentContext,
        top_k_seeds: int = 5,
        max_hops: int = 2,
    ) -> QueryResult:
        trace: list[str] = []
        q_vec = self.embedder.embed(question)

        # 1. Dual retrieval: FTS5 + Vector on nodes
        fts_nodes = self.store.search_nodes_fts(question, ctx, limit=15)
        vec_nodes_scored = self.store.search_nodes_vector(q_vec, ctx, limit=15)
        vec_nodes = [n for n, _ in vec_nodes_scored]

        # Also check edge FTS to pull directly mentioned fact endpoints
        fts_edges = self.store.search_edges_fts(question, ctx, limit=10)
        edge_seed_ids: list[str] = []
        for e in fts_edges:
            edge_seed_ids.extend([e.source_id, e.target_id])

        fused = reciprocal_rank_fusion(
            [
                [n.id for n in fts_nodes if n.node_type != NodeType.EPISODE],
                [n.id for n in vec_nodes if n.node_type != NodeType.EPISODE],
                edge_seed_ids,
            ]
        )
        # Fallback to episodes if only episodes matched
        if not fused:
            fused = reciprocal_rank_fusion([[n.id for n in fts_nodes], [n.id for n in vec_nodes]])

        seed_ids = [nid for nid, _ in fused[:top_k_seeds]]
        trace.append(
            f"Hybrid RRF retrieval: {len(fts_nodes)} FTS hits, {len(vec_nodes)} vector hits, selected {len(seed_ids)} seeds."
        )

        # 2. Expand k-hop neighborhood
        nodes, edges = self.store.expand_subgraph(seed_ids, ctx, max_hops=max_hops, max_nodes=40)

        # 3. Rank edges by semantic similarity * confidence
        non_mention = [e for e in edges if e.relation != "MENTIONS"]
        if non_mention:
            edges = non_mention

        def edge_score(edge_item):
            sim = cosine_similarity(q_vec, edge_item.embedding) if edge_item.embedding else 0.1
            return (sim + 0.2) * edge_item.confidence

        edges.sort(key=edge_score, reverse=True)
        edges = edges[:25]

        # Keep only connected or seed nodes
        relevant_node_ids = set(seed_ids)
        for e in edges:
            relevant_node_ids.add(e.source_id)
            relevant_node_ids.add(e.target_id)
        node_map: dict[str, Node] = {n.id: n for n in nodes if n.id in relevant_node_ids}
        for nid in relevant_node_ids:
            if nid not in node_map:
                n = self.store.get_node(nid, ctx)
                if n:
                    node_map[nid] = n

        subgraph = Subgraph(nodes=list(node_map.values()), edges=edges)
        trace.append(f"Expanded {max_hops}-hop subgraph: {len(subgraph.nodes)} nodes, {len(subgraph.edges)} edges.")

        # 4. Collect provenance
        provenance: list[ProvenanceRef] = []
        seen_ep: set[str] = set()
        for e in edges:
            if e.source_episode_id and e.source_episode_id not in seen_ep:
                seen_ep.add(e.source_episode_id)
                ep = self.store.get_node(e.source_episode_id, ctx)
                if ep:
                    provenance.append(
                        ProvenanceRef(
                            episode_id=ep.id,
                            edge_id=e.id,
                            summary=ep.summary[:200],
                            timestamp=ep.created_at,
                        )
                    )

        answer = self.llm.synthesize_answer(question, subgraph, trace)
        return QueryResult(
            question=question,
            answer=answer,
            strategy_used="hybrid",
            subgraph=subgraph,
            provenance=provenance,
            reasoning_trace=trace,
        )
