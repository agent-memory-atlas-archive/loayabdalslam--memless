"""
Real-World Hugging Face Multi-Hop RAG Benchmark: hotpotqa/hotpot_qa (1,000 validation questions)

Evaluates Memless RustMemoryPalace (Root & Consonant-Skeleton BM25+ + Title Entity Boost
+ Automatic Rare-Entity Bridge Graph + Spreading Activation, 100% in-Rust zero-JSON FFI)
head-to-head against a Pure Vector RAG Baseline.
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Any

from memless._core import RustMemoryPalace, embed_local_rs
from memless.storage.vector_index import cosine_similarity

HOTPOT_PATH = Path("benchmarks/data/hotpotqa/validation_1000.json")


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, int(round((p / 100.0) * (len(s) - 1))))
    return s[idx]


def run_hotpotqa_benchmark() -> dict[str, Any]:
    raw = json.loads(HOTPOT_PATH.read_text(encoding="utf-8-sig"))
    rows = [r["row"] for r in raw["rows"]]

    memless_r2, memless_r5, memless_bridge2, memless_bridge5 = [], [], [], []
    vector_r2, vector_r5, vector_bridge2, vector_bridge5 = [], [], [], []
    memless_ms, vector_ms = [], []

    for item in rows:
        question: str = item["question"]
        gold_titles = set(item["supporting_facts"]["title"])
        titles: list[str] = item["context"]["title"]
        sentences_list: list[list[str]] = item["context"]["sentences"]
        passages = [(t, " ".join(sents)) for t, sents in zip(titles, sentences_list)]

        palace = RustMemoryPalace()
        passage_vecs: list[tuple[str, list[float]]] = []
        for idx, (title, text) in enumerate(passages):
            palace.add_locus(title=title, content=text, timestamp_order=float(idx), role_is_user=False)
            passage_vecs.append((title, embed_local_rs(f"{title} {text}", 256)))

        # Auto-discover entity bridges in Rust (O(V) rare-entity title/bigram links!)
        palace.build_entity_bridges()

        # 1. Memless RustMemoryPalace (100% in-Rust, zero JSON overhead!)
        t0 = time.perf_counter()
        hits = palace.query(question, top_k=5, enable_spreading=True, temporal_bias=False)
        m_titles = [titles[doc_id] for doc_id, _ in hits]
        memless_ms.append((time.perf_counter() - t0) * 1000)

        # 2. Pure Vector RAG Baseline
        t0 = time.perf_counter()
        q_vec = embed_local_rs(question, 256)
        vec_scored = sorted(
            [(t, cosine_similarity(q_vec, vec)) for t, vec in passage_vecs],
            key=lambda x: x[1],
            reverse=True,
        )
        v_titles = [t for t, _ in vec_scored]
        vector_ms.append((time.perf_counter() - t0) * 1000)

        if gold_titles:
            memless_r2.append(len(gold_titles.intersection(m_titles[:2])) / len(gold_titles))
            memless_r5.append(len(gold_titles.intersection(m_titles[:5])) / len(gold_titles))
            memless_bridge2.append(1.0 if gold_titles.issubset(set(m_titles[:2])) else 0.0)
            memless_bridge5.append(1.0 if gold_titles.issubset(set(m_titles[:5])) else 0.0)

            vector_r2.append(len(gold_titles.intersection(v_titles[:2])) / len(gold_titles))
            vector_r5.append(len(gold_titles.intersection(v_titles[:5])) / len(gold_titles))
            vector_bridge2.append(1.0 if gold_titles.issubset(set(v_titles[:2])) else 0.0)
            vector_bridge5.append(1.0 if gold_titles.issubset(set(v_titles[:5])) else 0.0)

    results = {
        "dataset": {
            "source": "Hugging Face — hotpotqa/hotpot_qa (distractor validation)",
            "url": "https://huggingface.co/datasets/hotpotqa/hotpot_qa",
            "questions_evaluated": len(rows),
        },
        "memless_rust_palace_rag": {
            "recall_at_2_pct": round(100 * statistics.mean(memless_r2), 1),
            "recall_at_5_pct": round(100 * statistics.mean(memless_r5), 1),
            "full_multihop_bridge_hit_at_2_pct": round(100 * statistics.mean(memless_bridge2), 1),
            "full_multihop_bridge_hit_at_5_pct": round(100 * statistics.mean(memless_bridge5), 1),
            "latency_p50_ms": round(percentile(memless_ms, 50), 4),
            "latency_p95_ms": round(percentile(memless_ms, 95), 4),
        },
        "pure_vector_rag_baseline": {
            "recall_at_2_pct": round(100 * statistics.mean(vector_r2), 1),
            "recall_at_5_pct": round(100 * statistics.mean(vector_r5), 1),
            "full_multihop_bridge_hit_at_2_pct": round(100 * statistics.mean(vector_bridge2), 1),
            "full_multihop_bridge_hit_at_5_pct": round(100 * statistics.mean(vector_bridge5), 1),
            "latency_p50_ms": round(percentile(vector_ms, 50), 4),
            "latency_p95_ms": round(percentile(vector_ms, 95), 4),
        },
    }

    out = Path("benchmarks/hf_hotpotqa_results.json")
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return results


if __name__ == "__main__":
    run_hotpotqa_benchmark()
