"""
Real-World Hugging Face Agent Memory Benchmark: xiaowu0162/longmemeval (ICLR 2025 — ALL 479 Answerable Questions)

Evaluates Memless RustMemoryPalace (Root & Consonant-Skeleton BM25+ + Bigram Phrases + Temporal Traces
+ Method-of-Loci Rare-Entity Bridges, 100% in-Rust zero-JSON FFI) head-to-head against Pure Vector RAG.
"""

from __future__ import annotations

import json
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from memless._core import RustMemoryPalace, embed_local_rs
from memless.storage.vector_index import cosine_similarity

LME_PATH = Path("benchmarks/data/longmemeval/longmemeval_oracle.json")


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, int(round((p / 100.0) * (len(s) - 1))))
    return s[idx]


def run_longmemeval_benchmark() -> dict[str, Any]:
    data = json.loads(LME_PATH.read_text(encoding="utf-8"))

    total_turns_ingested = 0
    total_ingest_s = 0.0

    m_r5, m_r10, m_hit5, m_hit10 = [], [], [], []
    v_r5, v_r10, v_hit5, v_hit10 = [], [], [], []
    m_lat_ms, v_lat_ms = [], []
    cat_memless_r5: dict[str, list[float]] = defaultdict(list)
    cat_vector_r5: dict[str, list[float]] = defaultdict(list)

    for item in data:
        q_type: str = item["question_type"]
        question: str = item["question"]
        sessions: list[list[dict[str, Any]]] = item["haystack_sessions"]
        dates: list[str] = item["haystack_dates"]

        palace = RustMemoryPalace()
        gold_ids: set[int] = set()
        turn_vectors: list[tuple[int, list[float]]] = []

        t_ing = time.perf_counter()
        order = 0.0
        for sess_turns, raw_date in zip(sessions, dates):
            prev_id: int | None = None
            for turn in sess_turns:
                content = turn.get("content", "")
                role = turn.get("role", "user")
                order += 1.0
                doc_id = palace.add_locus(
                    title=raw_date,
                    content=content,
                    timestamp_order=order,
                    role_is_user=(role == "user"),
                )
                if prev_id is not None:
                    palace.add_bridge(prev_id, doc_id, weight=0.12)
                prev_id = doc_id

                if turn.get("has_answer"):
                    gold_ids.add(doc_id)
                turn_vectors.append((doc_id, embed_local_rs(content, 256)))
                total_turns_ingested += 1
        total_ingest_s += time.perf_counter() - t_ing

        if not gold_ids:
            continue

        # 1. Memless RustMemoryPalace (100% in-Rust, zero JSON overhead!)
        t0 = time.perf_counter()
        hits = palace.query(question, top_k=10, enable_spreading=True, temporal_bias=True)
        ranked_m = [doc_id for doc_id, _ in hits]
        m_lat_ms.append((time.perf_counter() - t0) * 1000)

        # 2. Pure Vector RAG Baseline
        t0 = time.perf_counter()
        q_vec = embed_local_rs(question, 256)
        v_scored = sorted(
            [(doc_id, cosine_similarity(q_vec, vec)) for doc_id, vec in turn_vectors],
            key=lambda x: x[1],
            reverse=True,
        )
        ranked_v = [doc_id for doc_id, _ in v_scored]
        v_lat_ms.append((time.perf_counter() - t0) * 1000)

        mr5 = len(gold_ids.intersection(ranked_m[:5])) / len(gold_ids)
        mr10 = len(gold_ids.intersection(ranked_m[:10])) / len(gold_ids)
        vr5 = len(gold_ids.intersection(ranked_v[:5])) / len(gold_ids)
        vr10 = len(gold_ids.intersection(ranked_v[:10])) / len(gold_ids)

        m_r5.append(mr5)
        m_r10.append(mr10)
        m_hit5.append(1.0 if gold_ids.intersection(ranked_m[:5]) else 0.0)
        m_hit10.append(1.0 if gold_ids.intersection(ranked_m[:10]) else 0.0)

        v_r5.append(vr5)
        v_r10.append(vr10)
        v_hit5.append(1.0 if gold_ids.intersection(ranked_v[:5]) else 0.0)
        v_hit10.append(1.0 if gold_ids.intersection(ranked_v[:10]) else 0.0)

        cat_memless_r5[q_type].append(mr5)
        cat_vector_r5[q_type].append(vr5)

    per_category = {}
    for cat in sorted(cat_memless_r5.keys()):
        per_category[cat] = {
            "count": len(cat_memless_r5[cat]),
            "memless_recall_at_5_pct": round(100 * statistics.mean(cat_memless_r5[cat]), 1),
            "vector_rag_recall_at_5_pct": round(100 * statistics.mean(cat_vector_r5[cat]), 1),
        }

    results = {
        "dataset": {
            "source": "Hugging Face — xiaowu0162/longmemeval (ICLR 2025 longmemeval_oracle)",
            "url": "https://huggingface.co/datasets/xiaowu0162/longmemeval",
            "questions_evaluated": len(m_r5),
            "total_conversation_turns_ingested": total_turns_ingested,
            "ingestion_turns_per_sec": round(total_turns_ingested / max(total_ingest_s, 1e-6), 1),
        },
        "memless_rust_palace": {
            "turn_recall_at_5_pct": round(100 * statistics.mean(m_r5), 1),
            "turn_recall_at_10_pct": round(100 * statistics.mean(m_r10), 1),
            "evidence_hit_at_5_pct": round(100 * statistics.mean(m_hit5), 1),
            "evidence_hit_at_10_pct": round(100 * statistics.mean(m_hit10), 1),
            "retrieval_latency_p50_ms": round(percentile(m_lat_ms, 50), 4),
            "retrieval_latency_p95_ms": round(percentile(m_lat_ms, 95), 4),
        },
        "pure_vector_rag_baseline": {
            "turn_recall_at_5_pct": round(100 * statistics.mean(v_r5), 1),
            "turn_recall_at_10_pct": round(100 * statistics.mean(v_r10), 1),
            "evidence_hit_at_5_pct": round(100 * statistics.mean(v_hit5), 1),
            "evidence_hit_at_10_pct": round(100 * statistics.mean(v_hit10), 1),
            "retrieval_latency_p50_ms": round(percentile(v_lat_ms, 50), 4),
            "retrieval_latency_p95_ms": round(percentile(v_lat_ms, 95), 4),
        },
        "per_category_recall_at_5": per_category,
    }

    out = Path("benchmarks/hf_longmemeval_results.json")
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return results


if __name__ == "__main__":
    run_longmemeval_benchmark()
