from memless._core import RustMemoryPalace


def test_memory_palace_root_skeleton_and_spreading_activation():
    p = RustMemoryPalace()
    # Morphological root + consonant skeleton + Arabic + Multi-hop bridge
    d0 = p.add_locus("American History X", "American History X is a 1998 film directed by Tony Kaye.", 1.0, False)
    d1 = p.add_locus("Tony Kaye", "Tony Kaye is a British director born in London.", 2.0, False)
    d2 = p.add_locus("Unrelated", "Banana pancakes are served with maple syrup.", 3.0, False)
    d3 = p.add_locus("Arabic Note", "أحمد يكتب الكود بلغة Rust في مشروع Memless.", 4.0, True)

    p.build_entity_bridges()

    # Multi-hop query: asks about director of American History X -> should retrieve BOTH d0 and d1!
    hits = p.query("Where was the director of American History X born?", top_k=3, enable_spreading=True)
    top_ids = [doc_id for doc_id, _ in hits]
    assert d0 in top_ids[:2]
    assert d1 in top_ids[:2]
    assert d2 not in top_ids[:2]

    # Arabic root/stem match ("المكتوب" / "كتب" -> "يكتب")
    ar_hits = p.query("مشروع Memless لغة Rust", top_k=2)
    assert ar_hits[0][0] == d3
