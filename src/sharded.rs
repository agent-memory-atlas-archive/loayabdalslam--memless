//! Sharded Parallel Billion-Scale Graph Engine.
//!
//! Architecture:
//! - Horizontal consistent hash partitioning across `N` shards (`node_id % num_shards`).
//! - Each shard holds an independent write buffer (MemTable) + compacted binary CSR segment
//!   + partitioned int8 vector index.
//! - Multi-threaded parallel ingestion, compaction, and scatter-gather search via `std::thread::scope`.
//! - Supports both in-RAM CSR and Out-of-Core on-disk CSR point lookups (zero RAM load for 100B+ scale).

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::thread;

use crate::csr::{CsrSegment, PackedEdge, StringInterner, ACTIVE_VALID_TO, VIS_TEAM};
use crate::quant_vec::PartitionedQuantIndex;

#[derive(Debug)]
pub struct GraphShard {
    pub shard_id: usize,
    pub num_nodes_global: usize,
    pub memtable: Vec<PackedEdge>,
    pub csr: Option<CsrSegment>,
    pub disk_csr_path: Option<PathBuf>,
    pub vec_index: PartitionedQuantIndex,
}

impl GraphShard {
    pub fn new(shard_id: usize, vec_dim: usize) -> Self {
        Self {
            shard_id,
            num_nodes_global: 0,
            memtable: Vec::new(),
            csr: None,
            disk_csr_path: None,
            vec_index: PartitionedQuantIndex::new(vec_dim, 10),
        }
    }

    pub fn compact(&mut self, num_nodes_global: usize, num_shards: usize, dir: Option<&Path>) -> Result<u64, String> {
        self.num_nodes_global = num_nodes_global;
        let mut combined = Vec::new();
        if let Some(ref existing) = self.csr {
            combined.extend_from_slice(&existing.edges);
        }
        combined.append(&mut self.memtable);

        // Map global src -> compact local slot (src / num_shards) so offsets never duplicate across shards!
        let local_nodes = (num_nodes_global / num_shards) + 2;
        let mut counts = vec![0u64; local_nodes + 1];
        for e in &combined {
            let ls = (e.src as usize) / num_shards;
            if ls < local_nodes {
                counts[ls + 1] += 1;
            }
        }
        for i in 1..=local_nodes {
            counts[i] += counts[i - 1];
        }
        let total = counts[local_nodes] as usize;
        let mut sorted = vec![
            PackedEdge {
                src: 0,
                tgt: 0,
                valid_from_us: 0,
                valid_to_us: ACTIVE_VALID_TO,
                rel_id: 0,
                branch_id: 0,
                ns_id: 0,
                flags: VIS_TEAM,
            };
            total
        ];
        let mut cursor = counts.clone();
        for &e in &combined {
            let ls = (e.src as usize) / num_shards;
            if ls < local_nodes {
                let pos = cursor[ls] as usize;
                sorted[pos] = e;
                cursor[ls] += 1;
            }
        }
        let csr = CsrSegment {
            num_nodes: local_nodes,
            offsets: counts,
            edges: sorted,
        };
        let mut bytes_written = csr.memory_bytes() as u64;
        if let Some(d) = dir {
            let p = CsrSegment::disk_path_for(d, self.shard_id);
            bytes_written = csr.save_to_file(&p)?;
            self.disk_csr_path = Some(p);
        }
        self.csr = Some(csr);
        Ok(bytes_written)
    }

    #[inline]
    pub fn neighbors(&self, global_node: u64, num_shards: usize) -> &[PackedEdge] {
        if let Some(ref csr) = self.csr {
            csr.neighbors(global_node / (num_shards as u64))
        } else {
            &[]
        }
    }
}

pub struct ShardedGraphEngine {
    pub num_shards: usize,
    pub num_nodes: usize,
    pub vec_dim: usize,
    pub shards: Vec<GraphShard>,
    pub rel_interner: StringInterner,
}

impl ShardedGraphEngine {
    pub fn new(num_shards: usize, vec_dim: usize) -> Self {
        let n = num_shards.max(1);
        let shards = (0..n).map(|i| GraphShard::new(i, vec_dim)).collect();
        Self {
            num_shards: n,
            num_nodes: 0,
            vec_dim,
            shards,
            rel_interner: StringInterner::default(),
        }
    }

    #[inline]
    pub fn shard_of(&self, node_id: u64) -> usize {
        (node_id as usize) % self.num_shards
    }

    /// Ingest a batch of raw tuples `(src, tgt, rel_id, valid_from_us, valid_to_us)` directly in Rust.
    pub fn ingest_edges_batch(&mut self, edges: Vec<(u64, u64, u16, i64, i64)>) -> usize {
        let mut max_node = self.num_nodes as u64;
        for &(src, tgt, rel_id, vf, vt) in &edges {
            if src >= max_node {
                max_node = src + 1;
            }
            if tgt >= max_node {
                max_node = tgt + 1;
            }
            let sid = self.shard_of(src);
            self.shards[sid].memtable.push(PackedEdge {
                src,
                tgt,
                valid_from_us: vf,
                valid_to_us: vt,
                rel_id,
                branch_id: 0,
                ns_id: 0,
                flags: VIS_TEAM,
            });
        }
        self.num_nodes = max_node as usize;
        edges.len()
    }

    /// Generate & ingest a synthetic billion-scale-style graph in parallel across all shards!
    /// Uses fast deterministic xorshift64 PRNG so we can benchmark 1,000,000+ edges in milliseconds.
    pub fn bulk_generate_and_ingest(
        &mut self,
        num_nodes: usize,
        num_edges: usize,
        base_epoch_us: i64,
        seed: u64,
    ) -> usize {
        self.num_nodes = num_nodes;
        let num_shards = self.num_shards;
        let edges_per_shard = num_edges / num_shards;
        let remainder = num_edges % num_shards;

        thread::scope(|s| {
            for (sid, shard) in self.shards.iter_mut().enumerate() {
                let count = edges_per_shard + if sid < remainder { 1 } else { 0 };
                s.spawn(move || {
                    shard.memtable.reserve(count);
                    let mut state = seed ^ ((sid as u64 + 1).wrapping_mul(0x9E3779B97F4A7C15));
                    let day_us: i64 = 86_400_000_000;
                    for i in 0..count {
                        // xorshift64*
                        state ^= state >> 12;
                        state ^= state << 25;
                        state ^= state >> 27;
                        let r1 = state.wrapping_mul(0x2545F4914F6CDD1D);

                        state ^= state >> 12;
                        state ^= state << 25;
                        state ^= state >> 27;
                        let r2 = state.wrapping_mul(0x2545F4914F6CDD1D);

                        // Ensure src maps to this shard!
                        let max_k = (num_nodes / num_shards).max(1) as u64;
                        let src = ((r1 % max_k) * (num_shards as u64) + (sid as u64)).min((num_nodes - 1) as u64);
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
                        shard.memtable.push(PackedEdge {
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
                });
            }
        });
        num_edges
    }

    /// Parallel multi-threaded compaction of all shards into binary CSR segments (and optionally to disk).
    pub fn compact_all(&mut self, dir: Option<&Path>) -> Result<u64, String> {
        let num_nodes = self.num_nodes;
        let num_shards = self.num_shards;
        let total_bytes: Result<Vec<u64>, String> = thread::scope(|s| {
            let handles: Vec<_> = self
                .shards
                .iter_mut()
                .map(|shard| s.spawn(move || shard.compact(num_nodes, num_shards, dir)))
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        Ok(total_bytes?.into_iter().sum())
    }

    /// Parallel ingestion of N quantized int8 vectors across shards.
    pub fn bulk_generate_vectors(&mut self, num_vectors: usize, seed: u64) -> usize {
        let num_shards = self.num_shards;
        let dim = self.vec_dim;
        let per_shard = num_vectors / num_shards;
        let rem = num_vectors % num_shards;

        thread::scope(|s| {
            for (sid, shard) in self.shards.iter_mut().enumerate() {
                let count = per_shard + if sid < rem { 1 } else { 0 };
                s.spawn(move || {
                    let mut state = seed ^ ((sid as u64 + 7).wrapping_mul(0xBF58476D1CE4E5B9));
                    let mut buf = vec![0.0_f32; dim];
                    for i in 0..count {
                        let node_id = (i * num_shards + sid) as u64;
                        let mut norm_sq = 0.0_f32;
                        for slot in &mut buf {
                            state ^= state >> 12;
                            state ^= state << 25;
                            state ^= state >> 27;
                            let val = (((state >> 40) as i32) - (1 << 23)) as f32 / (1 << 23) as f32;
                            *slot = val;
                            norm_sq += val * val;
                        }
                        let inv = 1.0 / norm_sq.sqrt().max(1e-6);
                        for slot in &mut buf {
                            *slot *= inv;
                        }
                        shard.vec_index.insert(node_id, &buf);
                    }
                });
            }
        });
        num_vectors
    }

    /// Parallel scatter-gather ANN search across all shards' quantized int8 IVF indexes!
    pub fn search_vectors_parallel(&self, query: &[f32], top_k: usize) -> Vec<(u64, f32)> {
        let partial: Vec<Vec<(u64, f32)>> = thread::scope(|s| {
            let handles: Vec<_> = self
                .shards
                .iter()
                .map(|shard| s.spawn(move || shard.vec_index.search(query, top_k, true)))
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut merged: Vec<(u64, f32)> = partial.into_iter().flatten().collect();
        merged.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        merged.truncate(top_k);
        merged
    }

    /// Cross-shard k-hop BFS traversal directly over compacted CSR segments.
    pub fn k_hop_bfs(
        &self,
        seed: u64,
        max_hops: usize,
        max_nodes: usize,
        as_of_us: Option<i64>,
    ) -> Vec<u64> {
        let mut visited: HashSet<u64> = HashSet::with_capacity(max_nodes.min(256));
        let mut queue: VecDeque<(u64, usize)> = VecDeque::new();
        visited.insert(seed);
        queue.push_back((seed, 0));

        while let Some((curr, depth)) = queue.pop_front() {
            if depth >= max_hops || visited.len() >= max_nodes {
                continue;
            }
            let sid = self.shard_of(curr);
            for e in self.shards[sid].neighbors(curr, self.num_shards) {
                if !e.is_visible_at(as_of_us, false) {
                    continue;
                }
                if visited.insert(e.tgt) {
                    if visited.len() >= max_nodes {
                        break;
                    }
                    queue.push_back((e.tgt, depth + 1));
                }
            }
        }
        visited.into_iter().collect()
    }

    /// Cross-shard shortest path BFS over compacted CSR segments.
    pub fn shortest_path(
        &self,
        start: u64,
        goal: u64,
        max_hops: usize,
        as_of_us: Option<i64>,
    ) -> Option<Vec<u64>> {
        if start == goal {
            return Some(vec![start]);
        }
        let mut seen: HashSet<u64> = HashSet::with_capacity(512);
        let mut parent: HashMap<u64, u64> = HashMap::with_capacity(512);
        let mut queue: VecDeque<(u64, usize)> = VecDeque::new();
        seen.insert(start);
        queue.push_back((start, 0));

        while let Some((curr, depth)) = queue.pop_front() {
            if depth >= max_hops {
                continue;
            }
            let sid = self.shard_of(curr);
            for e in self.shards[sid].neighbors(curr, self.num_shards) {
                if !e.is_visible_at(as_of_us, false) {
                    continue;
                }
                if seen.insert(e.tgt) {
                    parent.insert(e.tgt, curr);
                    if e.tgt == goal {
                        let mut path = vec![goal];
                        let mut cur = goal;
                        while cur != start {
                            cur = parent[&cur];
                            path.push(cur);
                        }
                        path.reverse();
                        return Some(path);
                    }
                    queue.push_back((e.tgt, depth + 1));
                }
            }
        }
        None
    }

    /// Bi-temporal point-in-time neighbor lookup for a single node.
    pub fn time_travel_neighbors(&self, node: u64, as_of_us: i64) -> Vec<u64> {
        let sid = self.shard_of(node);
        self.shards[sid]
            .neighbors(node, self.num_shards)
            .iter()
            .filter(|e| e.is_visible_at(Some(as_of_us), false))
            .map(|e| e.tgt)
            .collect()
    }

    /// Out-of-core disk-backed point lookup directly on the shard's .csr file (zero RAM load!).
    pub fn disk_time_travel_neighbors(&self, node: u64, as_of_us: Option<i64>) -> Result<Vec<u64>, String> {
        let sid = self.shard_of(node);
        let path = self.shards[sid]
            .disk_csr_path
            .as_ref()
            .ok_or_else(|| "Shard has not been compacted to disk yet.".to_string())?;
        let local_node = node / (self.num_shards as u64);
        let edges = CsrSegment::disk_point_neighbors(path, local_node, as_of_us)?;
        Ok(edges.into_iter().map(|e| e.tgt).collect())
    }

    pub fn stats_json(&self) -> serde_json::Value {
        let total_edges: usize = self
            .shards
            .iter()
            .map(|s| s.csr.as_ref().map_or(0, |c| c.edges.len()) + s.memtable.len())
            .sum();
        let csr_bytes: usize = self
            .shards
            .iter()
            .map(|s| s.csr.as_ref().map_or(0, |c| c.memory_bytes()))
            .sum();
        let vec_count: usize = self.shards.iter().map(|s| s.vec_index.len()).sum();
        let vec_bytes: usize = self.shards.iter().map(|s| s.vec_index.memory_bytes()).sum();
        serde_json::json!({
            "num_shards": self.num_shards,
            "num_nodes": self.num_nodes,
            "total_edges": total_edges,
            "csr_memory_mb": (csr_bytes as f64) / (1024.0 * 1024.0),
            "bytes_per_edge": if total_edges > 0 { (csr_bytes as f64) / (total_edges as f64) } else { 0.0 },
            "quantized_vectors": vec_count,
            "vector_memory_mb": (vec_bytes as f64) / (1024.0 * 1024.0),
        })
    }
}
