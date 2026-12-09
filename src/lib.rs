mod cluster;
mod compressed_csr;
mod csr;
mod engine;
mod palace;
mod quant_vec;
mod sharded;
mod text;

use std::path::Path;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::cluster::{ClusterClient, ClusterNodeServer};
use crate::compressed_csr::{BinaryVectorIndex, CompressedCsrSegment};
use crate::csr::{PackedEdge, ACTIVE_VALID_TO, VIS_TEAM};
use crate::engine::{GraphEngine, QueryCtx, RustBranch, RustEdge, RustNode};
use crate::palace::MemoryPalace;
use crate::sharded::ShardedGraphEngine;
use crate::text::{cosine_f32, embed_local, rrf_fuse};

fn parse_ctx(ctx_json: &str) -> PyResult<QueryCtx> {
    serde_json::from_str(ctx_json).map_err(|e| PyValueError::new_err(e.to_string()))
}

fn to_json<T: serde::Serialize>(val: &T) -> PyResult<String> {
    serde_json::to_string(val).map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Strip heavy embeddings when returning traversal/BFS payloads to Python for maximum speed.
fn strip_node_embeddings(mut nodes: Vec<RustNode>) -> Vec<RustNode> {
    for n in &mut nodes {
        n.embedding = None;
    }
    nodes
}

fn strip_edge_embeddings(mut edges: Vec<RustEdge>) -> Vec<RustEdge> {
    for e in &mut edges {
        e.embedding = None;
    }
    edges
}

#[pyclass]
pub struct RustGraphEngine {
    inner: GraphEngine,
}

#[pymethods]
impl RustGraphEngine {
    #[new]
    fn new(db_path: &str, now_iso: &str) -> PyResult<Self> {
        let inner = GraphEngine::open(db_path, now_iso).map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    fn flush(&mut self) -> PyResult<()> {
        self.inner.flush().map_err(PyValueError::new_err)
    }

    fn close(&mut self) -> PyResult<()> {
        self.inner.close().map_err(PyValueError::new_err)
    }

    fn create_branch(&mut self, branch_json: &str) -> PyResult<String> {
        let b: RustBranch =
            serde_json::from_str(branch_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let out = self.inner.create_branch(b).map_err(PyValueError::new_err)?;
        to_json(&out)
    }

    fn get_branch(&self, branch_id: &str) -> PyResult<Option<String>> {
        match self.inner.get_branch(branch_id) {
            Some(b) => Ok(Some(to_json(&b)?)),
            None => Ok(None),
        }
    }

    fn list_branches(&self) -> PyResult<String> {
        to_json(&self.inner.list_branches())
    }

    fn merge_branch(
        &mut self,
        branch_id: &str,
        target_branch_id: &str,
        updated_at: &str,
    ) -> PyResult<(usize, usize)> {
        self.inner
            .merge_branch(branch_id, target_branch_id, updated_at)
            .map_err(PyValueError::new_err)
    }

    fn discard_branch(&mut self, branch_id: &str, purge_data: bool) -> PyResult<(usize, usize)> {
        self.inner
            .discard_branch(branch_id, purge_data)
            .map_err(PyValueError::new_err)
    }

    fn upsert_node(&mut self, node_json: &str) -> PyResult<String> {
        let n: RustNode =
            serde_json::from_str(node_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let out = self.inner.upsert_node(n).map_err(PyValueError::new_err)?;
        to_json(&out)
    }

    #[pyo3(signature = (node_id, ctx_json=None))]
    fn get_node(&self, node_id: &str, ctx_json: Option<&str>) -> PyResult<Option<String>> {
        let ctx = match ctx_json {
            Some(j) => Some(parse_ctx(j)?),
            None => None,
        };
        match self.inner.get_node(node_id, ctx.as_ref()) {
            Some(mut n) => {
                n.embedding = None;
                Ok(Some(to_json(&n)?))
            }
            None => Ok(None),
        }
    }

    #[pyo3(signature = (name, ctx_json, node_type=None))]
    fn find_node_by_name(
        &self,
        name: &str,
        ctx_json: &str,
        node_type: Option<&str>,
    ) -> PyResult<Option<String>> {
        let ctx = parse_ctx(ctx_json)?;
        match self.inner.find_node_by_name(name, &ctx, node_type) {
            Some(mut n) => {
                n.embedding = None;
                Ok(Some(to_json(&n)?))
            }
            None => Ok(None),
        }
    }

    #[pyo3(signature = (ctx_json, node_type=None, limit=100))]
    fn list_nodes(
        &self,
        ctx_json: &str,
        node_type: Option<&str>,
        limit: usize,
    ) -> PyResult<String> {
        let ctx = parse_ctx(ctx_json)?;
        let nodes = strip_node_embeddings(self.inner.list_nodes(&ctx, node_type, limit));
        to_json(&nodes)
    }

    fn add_edge(&mut self, edge_json: &str) -> PyResult<String> {
        let e: RustEdge =
            serde_json::from_str(edge_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let out = self.inner.add_edge(e).map_err(PyValueError::new_err)?;
        to_json(&out)
    }

    #[pyo3(signature = (edge_id, valid_to, invalidated_at, superseded_by=None))]
    fn invalidate_edge(
        &mut self,
        edge_id: &str,
        valid_to: &str,
        invalidated_at: &str,
        superseded_by: Option<String>,
    ) -> PyResult<Option<String>> {
        match self
            .inner
            .invalidate_edge(edge_id, valid_to, invalidated_at, superseded_by)
            .map_err(PyValueError::new_err)?
        {
            Some(mut e) => {
                e.embedding = None;
                Ok(Some(to_json(&e)?))
            }
            None => Ok(None),
        }
    }

    #[pyo3(signature = (edge_json, ctx_json, exclusive, replaces_target_name, now_iso))]
    fn resolve_and_insert_edge(
        &mut self,
        edge_json: &str,
        ctx_json: &str,
        exclusive: bool,
        replaces_target_name: Option<&str>,
        now_iso: &str,
    ) -> PyResult<(String, String)> {
        let e: RustEdge =
            serde_json::from_str(edge_json).map_err(|err| PyValueError::new_err(err.to_string()))?;
        let ctx = parse_ctx(ctx_json)?;
        let (mut inserted, superseded) = self
            .inner
            .resolve_and_insert_edge(e, &ctx, exclusive, replaces_target_name, now_iso)
            .map_err(PyValueError::new_err)?;
        inserted.embedding = None;
        let superseded = strip_edge_embeddings(superseded);
        Ok((to_json(&inserted)?, to_json(&superseded)?))
    }

    #[pyo3(signature = (ctx_json, source_id=None, target_id=None, node_id=None, relation=None, limit=200))]
    fn get_edges(
        &self,
        ctx_json: &str,
        source_id: Option<&str>,
        target_id: Option<&str>,
        node_id: Option<&str>,
        relation: Option<&str>,
        limit: usize,
    ) -> PyResult<String> {
        let ctx = parse_ctx(ctx_json)?;
        let edges = strip_edge_embeddings(
            self.inner
                .get_edges(&ctx, source_id, target_id, node_id, relation, limit),
        );
        to_json(&edges)
    }

    fn search_nodes_fts(&self, query: &str, ctx_json: &str, limit: usize) -> PyResult<String> {
        let ctx = parse_ctx(ctx_json)?;
        let nodes = strip_node_embeddings(self.inner.search_nodes_fts(query, &ctx, limit));
        to_json(&nodes)
    }

    fn search_edges_fts(&self, query: &str, ctx_json: &str, limit: usize) -> PyResult<String> {
        let ctx = parse_ctx(ctx_json)?;
        let edges = strip_edge_embeddings(self.inner.search_edges_fts(query, &ctx, limit));
        to_json(&edges)
    }

    #[pyo3(signature = (query_vec, ctx_json, limit=20, node_type=None))]
    fn search_nodes_vector(
        &self,
        query_vec: Vec<f32>,
        ctx_json: &str,
        limit: usize,
        node_type: Option<&str>,
    ) -> PyResult<String> {
        let ctx = parse_ctx(ctx_json)?;
        let pairs: Vec<(RustNode, f32)> = self
            .inner
            .search_nodes_vector(&query_vec, &ctx, limit, node_type)
            .into_iter()
            .map(|(mut n, s)| {
                n.embedding = None;
                (n, s)
            })
            .collect();
        to_json(&pairs)
    }

    #[pyo3(signature = (seed_node_ids, ctx_json, max_hops=2, relation=None, max_nodes=50))]
    fn expand_subgraph(
        &self,
        seed_node_ids: Vec<String>,
        ctx_json: &str,
        max_hops: usize,
        relation: Option<&str>,
        max_nodes: usize,
    ) -> PyResult<(String, String)> {
        let ctx = parse_ctx(ctx_json)?;
        let (nodes, edges) =
            self.inner
                .expand_subgraph(&seed_node_ids, &ctx, max_hops, relation, max_nodes);
        Ok((
            to_json(&strip_node_embeddings(nodes))?,
            to_json(&strip_edge_embeddings(edges))?,
        ))
    }

    fn shortest_path(
        &self,
        start_id: &str,
        end_id: &str,
        ctx_json: &str,
        max_hops: usize,
    ) -> PyResult<(String, String)> {
        let ctx = parse_ctx(ctx_json)?;
        let (nodes, edges) = self.inner.shortest_path(start_id, end_id, &ctx, max_hops);
        Ok((
            to_json(&strip_node_embeddings(nodes))?,
            to_json(&strip_edge_embeddings(edges))?,
        ))
    }

    #[pyo3(signature = (ctx_json=None))]
    fn stats(&self, ctx_json: Option<&str>) -> PyResult<String> {
        let ctx = match ctx_json {
            Some(j) => Some(parse_ctx(j)?),
            None => None,
        };
        to_json(&self.inner.stats(ctx.as_ref()))
    }
}

#[pyfunction]
fn embed_local_rs(text: &str, dim: usize) -> Vec<f32> {
    embed_local(text, dim)
}

#[pyfunction]
fn cosine_similarity_rs(a: Vec<f32>, b: Vec<f32>) -> f32 {
    cosine_f32(&a, &b)
}

#[pyfunction]
fn reciprocal_rank_fusion_rs(ranked_lists: Vec<Vec<String>>, k: f32) -> Vec<(String, f32)> {
    rrf_fuse(&ranked_lists, k)
}

#[pyclass]
pub struct RustShardedEngine {
    inner: ShardedGraphEngine,
}

#[pymethods]
impl RustShardedEngine {
    #[new]
    #[pyo3(signature = (num_shards=8, vec_dim=256))]
    fn new(num_shards: usize, vec_dim: usize) -> Self {
        Self {
            inner: ShardedGraphEngine::new(num_shards, vec_dim),
        }
    }

    fn ingest_edges_batch(&mut self, edges: Vec<(u64, u64, u16, i64, i64)>) -> usize {
        self.inner.ingest_edges_batch(edges)
    }

    #[pyo3(signature = (num_nodes, num_edges, base_epoch_us=1767225600000000, seed=42))]
    fn bulk_generate_and_ingest(
        &mut self,
        num_nodes: usize,
        num_edges: usize,
        base_epoch_us: i64,
        seed: u64,
    ) -> usize {
        self.inner
            .bulk_generate_and_ingest(num_nodes, num_edges, base_epoch_us, seed)
    }

    #[pyo3(signature = (dir_path=None))]
    fn compact_all(&mut self, dir_path: Option<&str>) -> PyResult<u64> {
        let p = dir_path.map(Path::new);
        self.inner.compact_all(p).map_err(PyValueError::new_err)
    }

    #[pyo3(signature = (num_vectors, seed=42))]
    fn bulk_generate_vectors(&mut self, num_vectors: usize, seed: u64) -> usize {
        self.inner.bulk_generate_vectors(num_vectors, seed)
    }

    #[pyo3(signature = (query, top_k=10))]
    fn search_vectors_parallel(&self, query: Vec<f32>, top_k: usize) -> Vec<(u64, f32)> {
        self.inner.search_vectors_parallel(&query, top_k)
    }

    #[pyo3(signature = (seed, max_hops=2, max_nodes=50, as_of_us=None))]
    fn k_hop_bfs(
        &self,
        seed: u64,
        max_hops: usize,
        max_nodes: usize,
        as_of_us: Option<i64>,
    ) -> Vec<u64> {
        self.inner.k_hop_bfs(seed, max_hops, max_nodes, as_of_us)
    }

    #[pyo3(signature = (start, goal, max_hops=4, as_of_us=None))]
    fn shortest_path(
        &self,
        start: u64,
        goal: u64,
        max_hops: usize,
        as_of_us: Option<i64>,
    ) -> Option<Vec<u64>> {
        self.inner.shortest_path(start, goal, max_hops, as_of_us)
    }

    fn time_travel_neighbors(&self, node: u64, as_of_us: i64) -> Vec<u64> {
        self.inner.time_travel_neighbors(node, as_of_us)
    }

    #[pyo3(signature = (node, as_of_us=None))]
    fn disk_time_travel_neighbors(&self, node: u64, as_of_us: Option<i64>) -> PyResult<Vec<u64>> {
        self.inner
            .disk_time_travel_neighbors(node, as_of_us)
            .map_err(PyValueError::new_err)
    }

    fn stats(&self) -> PyResult<String> {
        to_json(&self.inner.stats_json())
    }
}

#[pyclass]
pub struct RustCompressedEngine {
    segment: Option<CompressedCsrSegment>,
    disk_path: Option<String>,
}

#[pymethods]
impl RustCompressedEngine {
    #[new]
    fn new() -> Self {
        Self {
            segment: None,
            disk_path: None,
        }
    }

    fn build_from_edges(
        &mut self,
        num_nodes: usize,
        edges: Vec<(u64, u64, u16, i64, i64)>,
    ) -> PyResult<String> {
        let raw: Vec<PackedEdge> = edges
            .into_iter()
            .map(|(src, tgt, rel_id, vf, vt)| PackedEdge {
                src,
                tgt,
                valid_from_us: vf,
                valid_to_us: vt,
                rel_id,
                branch_id: 0,
                ns_id: 0,
                flags: VIS_TEAM,
            })
            .collect();
        let seg = CompressedCsrSegment::from_packed_edges(num_nodes, &raw);
        let info = serde_json::json!({
            "num_nodes": seg.num_nodes,
            "num_edges": seg.num_edges,
            "edge_stream_bytes": seg.edge_stream_bytes(),
            "total_bytes": seg.total_bytes(),
            "edge_bytes_per_edge": (seg.edge_stream_bytes() as f64) / (seg.num_edges.max(1) as f64),
            "total_bytes_per_edge": (seg.total_bytes() as f64) / (seg.num_edges.max(1) as f64),
        });
        self.segment = Some(seg);
        to_json(&info)
    }

    #[pyo3(signature = (num_nodes, num_edges, base_epoch_us=1767225600000000, seed=42))]
    fn build_synthetic(
        &mut self,
        num_nodes: usize,
        num_edges: usize,
        base_epoch_us: i64,
        seed: u64,
    ) -> PyResult<String> {
        let mut raw = Vec::with_capacity(num_edges);
        let mut state = seed;
        let day_us: i64 = 86_400_000_000;
        for i in 0..num_edges {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let r1 = state.wrapping_mul(0x2545F4914F6CDD1D);

            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let r2 = state.wrapping_mul(0x2545F4914F6CDD1D);

            let src = r1 % (num_nodes as u64);
            let mut tgt = r2 % (num_nodes as u64);
            if tgt == src {
                tgt = (tgt + 1) % (num_nodes as u64);
            }
            let vf = base_epoch_us + ((r1 % 120) as i64) * day_us;
            let vt = if (i & 3) == 0 {
                vf + (5 + (r2 % 35) as i64) * day_us
            } else {
                ACTIVE_VALID_TO
            };
            raw.push(PackedEdge {
                src,
                tgt,
                valid_from_us: vf,
                valid_to_us: vt,
                rel_id: (i % 5) as u16,
                branch_id: 0,
                ns_id: 0,
                flags: VIS_TEAM,
            });
        }
        let seg = CompressedCsrSegment::from_packed_edges(num_nodes, &raw);
        let info = serde_json::json!({
            "num_nodes": seg.num_nodes,
            "num_edges": seg.num_edges,
            "edge_stream_bytes": seg.edge_stream_bytes(),
            "total_bytes": seg.total_bytes(),
            "edge_bytes_per_edge": (seg.edge_stream_bytes() as f64) / (seg.num_edges.max(1) as f64),
            "total_bytes_per_edge": (seg.total_bytes() as f64) / (seg.num_edges.max(1) as f64),
        });
        self.segment = Some(seg);
        to_json(&info)
    }

    fn save_to_file(&mut self, path: &str) -> PyResult<u64> {
        let seg = self
            .segment
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("No compressed segment built yet"))?;
        let bytes = seg
            .save_to_file(Path::new(path))
            .map_err(PyValueError::new_err)?;
        self.disk_path = Some(path.to_string());
        Ok(bytes)
    }

    #[pyo3(signature = (seed, max_hops=2, max_nodes=100, as_of_sec=None))]
    fn k_hop_bfs(
        &self,
        seed: u64,
        max_hops: usize,
        max_nodes: usize,
        as_of_sec: Option<i64>,
    ) -> PyResult<Vec<u64>> {
        let seg = self
            .segment
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("No compressed segment built yet"))?;
        Ok(seg.k_hop_bfs(seed, max_hops, max_nodes, as_of_sec))
    }

    #[pyo3(signature = (start, goal, max_hops=4, as_of_sec=None))]
    fn shortest_path(
        &self,
        start: u64,
        goal: u64,
        max_hops: usize,
        as_of_sec: Option<i64>,
    ) -> PyResult<Option<Vec<u64>>> {
        let seg = self
            .segment
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("No compressed segment built yet"))?;
        Ok(seg.shortest_path(start, goal, max_hops, as_of_sec))
    }

    #[pyo3(signature = (node, as_of_sec=None))]
    fn disk_time_travel_neighbors(
        &self,
        node: u64,
        as_of_sec: Option<i64>,
    ) -> PyResult<Vec<u64>> {
        let p = self
            .disk_path
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("Segment not saved to disk"))?;
        let edges = CompressedCsrSegment::disk_point_neighbors(Path::new(p), node, as_of_sec)
            .map_err(PyValueError::new_err)?;
        Ok(edges.into_iter().map(|e| e.tgt).collect())
    }
}

#[pyclass]
pub struct RustBinaryVectorIndex {
    inner: BinaryVectorIndex,
}

#[pymethods]
impl RustBinaryVectorIndex {
    #[new]
    fn new() -> Self {
        Self {
            inner: BinaryVectorIndex::new(),
        }
    }

    fn insert(&mut self, id: u64, vec: Vec<f32>) {
        self.inner.insert(id, &vec);
    }

    #[pyo3(signature = (count, seed=42))]
    fn bulk_generate(&mut self, count: usize, seed: u64) {
        self.inner.bulk_generate(count, seed);
    }

    #[pyo3(signature = (query, top_k=10))]
    fn search(&self, query: Vec<f32>, top_k: usize) -> Vec<(u64, f32)> {
        self.inner.search(&query, top_k)
    }

    fn memory_bytes(&self) -> usize {
        self.inner.memory_bytes()
    }

    fn len(&self) -> usize {
        self.inner.len()
    }
}

#[pyclass]
pub struct RustClusterNode {
    server: ClusterNodeServer,
}

#[pymethods]
impl RustClusterNode {
    #[new]
    #[pyo3(signature = (node_id, bind_addr="127.0.0.1:0"))]
    fn new(node_id: String, bind_addr: &str) -> PyResult<Self> {
        let server =
            ClusterNodeServer::start(node_id, bind_addr.to_string()).map_err(PyValueError::new_err)?;
        Ok(Self { server })
    }

    #[getter]
    fn addr(&self) -> String {
        self.server.bind_addr.clone()
    }

    fn stats(&self) -> PyResult<String> {
        to_json(&self.server.stats_json())
    }

    fn stop(&self) {
        self.server.stop();
    }
}

#[pyclass]
pub struct RustClusterClient {
    client: ClusterClient,
}

#[pymethods]
impl RustClusterClient {
    #[new]
    #[pyo3(signature = (node_addrs, replication_factor=2))]
    fn new(node_addrs: Vec<String>, replication_factor: usize) -> Self {
        Self {
            client: ClusterClient::new(node_addrs, replication_factor),
        }
    }

    #[pyo3(signature = (agent_id, src, tgt, rel_id=1, valid_from_us=1767225600000000, valid_to_us=9223372036854775807))]
    fn put_edge(
        &self,
        agent_id: &str,
        src: u64,
        tgt: u64,
        rel_id: u16,
        valid_from_us: i64,
        valid_to_us: i64,
    ) -> PyResult<usize> {
        self.client
            .put_edge(agent_id, src, tgt, rel_id, valid_from_us, valid_to_us)
            .map_err(PyValueError::new_err)
    }

    #[pyo3(signature = (agent_id, node_id, as_of_us=None))]
    fn get_neighbors(
        &self,
        agent_id: &str,
        node_id: u64,
        as_of_us: Option<i64>,
    ) -> PyResult<Vec<u64>> {
        self.client
            .get_neighbors(agent_id, node_id, as_of_us)
            .map_err(PyValueError::new_err)
    }

    fn cluster_stats(&self) -> PyResult<String> {
        to_json(&self.client.cluster_stats())
    }

    #[pyo3(signature = (num_threads=16, ops_per_thread=500))]
    fn stress_test_trillion_agent_space(
        &self,
        num_threads: usize,
        ops_per_thread: usize,
    ) -> PyResult<String> {
        to_json(
            &self
                .client
                .stress_test_trillion_agent_space(num_threads, ops_per_thread),
        )
    }
}

#[pyclass]
pub struct RustMemoryPalace {
    inner: MemoryPalace,
}

#[pymethods]
impl RustMemoryPalace {
    #[new]
    fn new() -> Self {
        Self {
            inner: MemoryPalace::new(),
        }
    }

    #[pyo3(signature = (title, content, timestamp_order=0.0, role_is_user=true, session_id=0))]
    fn add_locus(
        &mut self,
        title: &str,
        content: &str,
        timestamp_order: f32,
        role_is_user: bool,
        session_id: u32,
    ) -> usize {
        self.inner
            .add_locus(title, content, timestamp_order, role_is_user, session_id)
    }

    #[pyo3(signature = (src, tgt, weight=0.4))]
    fn add_bridge(&mut self, src: usize, tgt: usize, weight: f32) {
        self.inner.add_bridge(src, tgt, weight);
    }

    fn build_entity_bridges(&mut self) {
        self.inner.build_entity_bridges();
    }

    #[pyo3(signature = (question, top_k=10, enable_spreading=true, temporal_bias=true, max_per_session=0))]
    fn query(
        &self,
        question: &str,
        top_k: usize,
        enable_spreading: bool,
        temporal_bias: bool,
        max_per_session: usize,
    ) -> Vec<(usize, f32)> {
        if max_per_session > 0 {
            self.inner
                .query_diverse(question, top_k, enable_spreading, temporal_bias, max_per_session)
        } else {
            self.inner
                .query(question, top_k, enable_spreading, temporal_bias)
        }
    }

    fn len(&self) -> usize {
        self.inner.len()
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RustGraphEngine>()?;
    m.add_class::<RustShardedEngine>()?;
    m.add_class::<RustCompressedEngine>()?;
    m.add_class::<RustBinaryVectorIndex>()?;
    m.add_class::<RustClusterNode>()?;
    m.add_class::<RustClusterClient>()?;
    m.add_class::<RustMemoryPalace>()?;
    m.add_function(wrap_pyfunction!(embed_local_rs, m)?)?;
    m.add_function(wrap_pyfunction!(cosine_similarity_rs, m)?)?;
    m.add_function(wrap_pyfunction!(reciprocal_rank_fusion_rs, m)?)?;
    Ok(())
}
