import json
import tempfile

from memless._core import RustShardedEngine, embed_local_rs


def test_sharded_billion_scale_engine_end_to_end():
    eng = RustShardedEngine(num_shards=4, vec_dim=64)
    base_us = 1_767_225_600_000_000  # 2026-01-01 UTC
    day_us = 86_400_000_000
    active = (1 << 63) - 1

    # Explicit edges with temporal validity
    eng.ingest_edges_batch(
        [
            (0, 1, 0, base_us, active),
            (1, 2, 0, base_us, active),
            (2, 3, 0, base_us, active),
            (0, 9, 0, base_us, base_us + 10 * day_us),  # historical only
        ]
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        written = eng.compact_all(tmpdir)
        assert written > 0

        # Active shortest path 0 -> 1 -> 2 -> 3
        path = eng.shortest_path(0, 3, max_hops=5)
        assert path == [0, 1, 2, 3]

        # 2-hop BFS from 0 sees 0, 1, 2 (not historical 9)
        bfs = set(eng.k_hop_bfs(0, max_hops=2, max_nodes=20))
        assert {0, 1, 2}.issubset(bfs)
        assert 9 not in bfs

        # Time-travel at day +5 sees historical edge 0 -> 9 (both in RAM and direct from disk CSR!)
        day5 = base_us + 5 * day_us
        tt_ram = eng.time_travel_neighbors(0, day5)
        tt_disk = eng.disk_time_travel_neighbors(0, day5)
        assert 9 in tt_ram
        assert set(tt_ram) == set(tt_disk)

        # Quantized int8 parallel vector search
        eng.bulk_generate_vectors(1000, seed=7)
        q = embed_local_rs("test query", 64)
        hits = eng.search_vectors_parallel(q, top_k=5)
        assert len(hits) <= 5

        stats = json.loads(eng.stats())
        assert stats["total_edges"] == 4
        assert stats["quantized_vectors"] == 1000
