"""
Level 2 — Multi-Hop GraphRAG with `RustMemoryPalace` (Sub-Millisecond Spreading Activation).

Shows how Memless solves multi-hop questions where Pure Vector RAG fails:
  - Automatically discovers cross-document entity bridges in Rust
  - Uses Root-Skeleton BM25+ + Spreading Activation to retrieve BOTH bridge documents in ~0.02 ms
"""

import time

from memless._core import RustMemoryPalace


def main() -> None:
    palace = RustMemoryPalace()
    docs = [
        ("American History X", "American History X is a 1998 American crime drama film directed by Tony Kaye."),
        ("Tony Kaye", "Tony Kaye is a British film director born in London, United Kingdom."),
        ("The Matrix", "The Matrix is a 1999 science fiction film directed by the Wachowskis."),
        ("London", "London is the capital and largest city of England and the United Kingdom."),
    ]
    for i, (title, text) in enumerate(docs):
        palace.add_locus(title=title, content=text, timestamp_order=float(i), role_is_user=False)

    palace.build_entity_bridges()

    question = "Where was the director of American History X born?"
    t0 = time.perf_counter()
    hits = palace.query(question, top_k=2, enable_spreading=True)
    ms = (time.perf_counter() - t0) * 1000

    print(f"Question: {question}")
    print(f"Retrieved in {ms:.4f} ms:")
    for doc_id, score in hits:
        print(f"  - [{docs[doc_id][0]}] (score={score:.2f}): {docs[doc_id][1]}")


if __name__ == "__main__":
    main()
