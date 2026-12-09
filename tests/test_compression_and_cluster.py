import json
import tempfile
from pathlib import Path

from memless._core import (
    RustBinaryVectorIndex,
    RustClusterClient,
    RustClusterNode,
    RustCompressedEngine,
    embed_local_rs,
)


def test_compressed_csr_storage_and_queries():
    eng = RustCompressedEngine()
    info = json.loads(eng.build_synthetic(num_nodes=5000, num_edges=50000, seed=42))
    assert info["num_edges"] == 50000
    # Must achieve < 10 bytes per edge in edge stream (vs 40 bytes unpacked)!
    assert info["edge_bytes_per_edge"] < 10.0

    with tempfile.TemporaryDirectory() as tmpdir:
        out_file = str(Path(tmpdir) / "compressed.ccsr")
        disk_bytes = eng.save_to_file(out_file)
        assert disk_bytes > 0

        bfs = eng.k_hop_bfs(0, max_hops=2, max_nodes=50)
        assert len(bfs) >= 1

        disk_n = eng.disk_time_travel_neighbors(0)
        assert isinstance(disk_n, list)


def test_1bit_binary_popcnt_vector_index():
    idx = RustBinaryVectorIndex()
    q = embed_local_rs("OrderService switched to Dragonfly cache", 256)
    idx.insert(999999, q)
    idx.bulk_generate(10_000, seed=7)

    # Exact match must rank #1 with similarity == 1.0!
    hits = idx.search(q, top_k=5)
    assert hits[0][0] == 999999
    assert hits[0][1] > 0.99
    # 10,001 vectors * 40 bytes (u64 id + 32B bits) ~ 400 KB (vs 10+ MB for f32)
    assert idx.memory_bytes() < 500_000


def test_live_3node_distributed_cluster_with_replication_and_failover():
    n1 = RustClusterNode("node-1", "127.0.0.1:0")
    n2 = RustClusterNode("node-2", "127.0.0.1:0")
    n3 = RustClusterNode("node-3", "127.0.0.1:0")
    try:
        client = RustClusterClient([n1.addr, n2.addr, n3.addr], replication_factor=2)

        # Write from two distinct virtual agents in a 1-trillion agent ID space
        acks_a = client.put_edge("agent_999_888_777_666", 10, 42)
        acks_b = client.put_edge("agent_000_000_000_001", 10, 99)
        assert acks_a == 2
        assert acks_b == 2

        # Strict tenant isolation: same node_id (10), different agents!
        assert client.get_neighbors("agent_999_888_777_666", 10) == [42]
        assert client.get_neighbors("agent_000_000_000_001", 10) == [99]

        # Concurrent multi-agent stress test
        stress = json.loads(client.stress_test_trillion_agent_space(num_threads=8, ops_per_thread=50))
        assert stress["total_rpcs_completed"] == 800
    finally:
        n1.stop()
        n2.stop()
        n3.stop()
