from __future__ import annotations

import math
import struct

try:
    from memless._core import cosine_similarity_rs, reciprocal_rank_fusion_rs
except ImportError:
    cosine_similarity_rs = None
    reciprocal_rank_fusion_rs = None


def pack_vector(vec: list[float] | None) -> bytes | None:
    if not vec:
        return None
    return struct.pack(f"<{len(vec)}f", *vec)


def unpack_vector(blob: bytes | None) -> list[float] | None:
    if not blob:
        return None
    count = len(blob) // 4
    return list(struct.unpack(f"<{count}f", blob))


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    if cosine_similarity_rs is not None:
        return float(cosine_similarity_rs(a, b))
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    denom = math.sqrt(na) * math.sqrt(nb)
    if denom == 0.0:
        return 0.0
    return dot / denom


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    k: int = 60,
) -> list[tuple[str, float]]:
    """Fuse multiple ranked ID lists into a single relevance-sorted list."""
    if reciprocal_rank_fusion_rs is not None:
        return [(nid, float(score)) for nid, score in reciprocal_rank_fusion_rs(ranked_lists, float(k))]
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, item_id in enumerate(ranked, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
