//! Compact Disk-Backed Compressed Sparse Row (CSR) Graph Segment for Billion-Scale Storage.
//!
//! Layout on disk (little-endian binary, zero JSON parsing):
//!   Header (32 bytes):
//!     magic: [u8; 8] = b"MEMCSR01"
//!     num_nodes: u64
//!     num_edges: u64
//!     reserved:  u64
//!   Offsets array: (num_nodes + 1) * 8 bytes (u64)
//!   Edges array:   num_edges * 40 bytes (PackedEdge, #[repr(C)])
//!
//! Memory footprint: exactly 40 bytes per edge + 8 bytes per node!
//! At 1 Billion edges -> ~40 GB contiguous binary CSR (mmap-able on a single NVMe node).
//! At 100 Billion edges -> ~4 TB across 32-64 sharded NVMe nodes.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

pub const CSR_MAGIC: &[u8; 8] = b"MEMCSR01";
pub const PACKED_EDGE_SIZE: usize = 40;
pub const ACTIVE_VALID_TO: i64 = i64::MAX;

/// Visibility bits packed into `flags`
pub const VIS_PRIVATE: u16 = 0;
pub const VIS_TEAM: u16 = 1;
pub const VIS_GLOBAL: u16 = 2;
pub const FLAG_SUPERSEDED: u16 = 1 << 8;

/// Fixed 40-byte cache-line-friendly bi-temporal edge.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PackedEdge {
    pub src: u64,           // 8 bytes (internal compact node ID)
    pub tgt: u64,           // 8 bytes (internal compact node ID)
    pub valid_from_us: i64, // 8 bytes (UTC epoch microseconds)
    pub valid_to_us: i64,   // 8 bytes (i64::MAX = currently active)
    pub rel_id: u16,        // 2 bytes (interned relation dictionary ID)
    pub branch_id: u16,     // 2 bytes (interned branch ID)
    pub ns_id: u16,         // 2 bytes (interned namespace ID)
    pub flags: u16,         // 2 bytes (low 2 bits = visibility, bit 8 = superseded)
}

impl PackedEdge {
    #[inline]
    pub fn to_bytes(&self) -> [u8; PACKED_EDGE_SIZE] {
        let mut buf = [0u8; PACKED_EDGE_SIZE];
        buf[0..8].copy_from_slice(&self.src.to_le_bytes());
        buf[8..16].copy_from_slice(&self.tgt.to_le_bytes());
        buf[16..24].copy_from_slice(&self.valid_from_us.to_le_bytes());
        buf[24..32].copy_from_slice(&self.valid_to_us.to_le_bytes());
        buf[32..34].copy_from_slice(&self.rel_id.to_le_bytes());
        buf[34..36].copy_from_slice(&self.branch_id.to_le_bytes());
        buf[36..38].copy_from_slice(&self.ns_id.to_le_bytes());
        buf[38..40].copy_from_slice(&self.flags.to_le_bytes());
        buf
    }

    #[inline]
    pub fn from_bytes(buf: &[u8; PACKED_EDGE_SIZE]) -> Self {
        Self {
            src: u64::from_le_bytes(buf[0..8].try_into().unwrap()),
            tgt: u64::from_le_bytes(buf[8..16].try_into().unwrap()),
            valid_from_us: i64::from_le_bytes(buf[16..24].try_into().unwrap()),
            valid_to_us: i64::from_le_bytes(buf[24..32].try_into().unwrap()),
            rel_id: u16::from_le_bytes(buf[32..34].try_into().unwrap()),
            branch_id: u16::from_le_bytes(buf[34..36].try_into().unwrap()),
            ns_id: u16::from_le_bytes(buf[36..38].try_into().unwrap()),
            flags: u16::from_le_bytes(buf[38..40].try_into().unwrap()),
        }
    }

    #[inline]
    pub fn is_visible_at(&self, as_of_us: Option<i64>, include_superseded: bool) -> bool {
        if let Some(ts) = as_of_us {
            return self.valid_from_us <= ts && self.valid_to_us > ts;
        }
        if include_superseded {
            return true;
        }
        self.valid_to_us == ACTIVE_VALID_TO && (self.flags & FLAG_SUPERSEDED) == 0
    }
}

/// String interner mapping repeated strings (relations, namespaces, branches) to compact u16 IDs.
#[derive(Debug, Default, Clone)]
pub struct StringInterner {
    to_id: HashMap<String, u16>,
    to_str: Vec<String>,
}

impl StringInterner {
    pub fn intern(&mut self, s: &str) -> u16 {
        if let Some(&id) = self.to_id.get(s) {
            return id;
        }
        let id = self.to_str.len() as u16;
        self.to_str.push(s.to_string());
        self.to_id.insert(s.to_string(), id);
        id
    }

    pub fn resolve(&self, id: u16) -> Option<&str> {
        self.to_str.get(id as usize).map(|s| s.as_str())
    }
}

/// Immutable Compressed Sparse Row (CSR) segment with O(1) neighbor slice lookup and binary disk persistence.
#[derive(Debug, Clone)]
pub struct CsrSegment {
    pub num_nodes: usize,
    pub offsets: Vec<u64>,     // len = num_nodes + 1
    pub edges: Vec<PackedEdge>, // len = num_edges, sorted by src
}

impl CsrSegment {
    /// Build a CSR segment from a raw edge buffer in O(V + E) counting sort!
    pub fn from_edges(num_nodes: usize, raw_edges: &[PackedEdge]) -> Self {
        let mut counts = vec![0u64; num_nodes + 1];
        for e in raw_edges {
            let s = e.src as usize;
            if s < num_nodes {
                counts[s + 1] += 1;
            }
        }
        for i in 1..=num_nodes {
            counts[i] += counts[i - 1];
        }
        let total = counts[num_nodes] as usize;
        let mut edges = vec![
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
        for &e in raw_edges {
            let s = e.src as usize;
            if s < num_nodes {
                let pos = cursor[s] as usize;
                edges[pos] = e;
                cursor[s] += 1;
            }
        }
        Self {
            num_nodes,
            offsets: counts,
            edges,
        }
    }

    #[inline]
    pub fn neighbors(&self, node: u64) -> &[PackedEdge] {
        let u = node as usize;
        if u >= self.num_nodes {
            return &[];
        }
        let start = self.offsets[u] as usize;
        let end = self.offsets[u + 1] as usize;
        &self.edges[start..end]
    }

    /// Save binary CSR to disk (zero JSON overhead).
    pub fn save_to_file(&self, path: &Path) -> Result<u64, String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
        }
        let file = File::create(path).map_err(|e| e.to_string())?;
        let mut w = BufWriter::with_capacity(256 * 1024, file);

        w.write_all(CSR_MAGIC).map_err(|e| e.to_string())?;
        w.write_all(&(self.num_nodes as u64).to_le_bytes())
            .map_err(|e| e.to_string())?;
        w.write_all(&(self.edges.len() as u64).to_le_bytes())
            .map_err(|e| e.to_string())?;
        w.write_all(&0u64.to_le_bytes()).map_err(|e| e.to_string())?;

        for &off in &self.offsets {
            w.write_all(&off.to_le_bytes()).map_err(|e| e.to_string())?;
        }
        for e in &self.edges {
            w.write_all(&e.to_bytes()).map_err(|e| e.to_string())?;
        }
        w.flush().map_err(|e| e.to_string())?;
        let meta = fs::metadata(path).map_err(|e| e.to_string())?;
        Ok(meta.len())
    }

    /// Load binary CSR from disk into RAM.
    pub fn load_from_file(path: &Path) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| e.to_string())?;
        let mut r = BufReader::with_capacity(256 * 1024, file);

        let mut header = [0u8; 32];
        r.read_exact(&mut header).map_err(|e| e.to_string())?;
        if &header[0..8] != CSR_MAGIC {
            return Err("Invalid CSR segment magic header".to_string());
        }
        let num_nodes = u64::from_le_bytes(header[8..16].try_into().unwrap()) as usize;
        let num_edges = u64::from_le_bytes(header[16..24].try_into().unwrap()) as usize;

        let mut offsets = vec![0u64; num_nodes + 1];
        let mut off_buf = [0u8; 8];
        for slot in &mut offsets {
            r.read_exact(&mut off_buf).map_err(|e| e.to_string())?;
            *slot = u64::from_le_bytes(off_buf);
        }

        let mut edges = Vec::with_capacity(num_edges);
        let mut e_buf = [0u8; PACKED_EDGE_SIZE];
        for _ in 0..num_edges {
            r.read_exact(&mut e_buf).map_err(|e| e.to_string())?;
            edges.push(PackedEdge::from_bytes(&e_buf));
        }

        Ok(Self {
            num_nodes,
            offsets,
            edges,
        })
    }

    /// Ultra-fast k-hop traversal directly over contiguous CSR slices.
    pub fn k_hop_bfs(
        &self,
        seed: u64,
        max_hops: usize,
        max_nodes: usize,
        as_of_us: Option<i64>,
        include_superseded: bool,
    ) -> Vec<u64> {
        let mut visited: HashSet<u64> = HashSet::with_capacity(max_nodes.min(256));
        let mut queue: VecDeque<(u64, usize)> = VecDeque::new();
        visited.insert(seed);
        queue.push_back((seed, 0));

        while let Some((curr, depth)) = queue.pop_front() {
            if depth >= max_hops || visited.len() >= max_nodes {
                continue;
            }
            for e in self.neighbors(curr) {
                if !e.is_visible_at(as_of_us, include_superseded) {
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

    /// Ultra-fast shortest path BFS directly over contiguous CSR slices.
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
        let mut seen: HashSet<u64> = HashSet::with_capacity(256);
        let mut parent: HashMap<u64, u64> = HashMap::with_capacity(256);
        let mut queue: VecDeque<(u64, usize)> = VecDeque::new();

        seen.insert(start);
        queue.push_back((start, 0));

        while let Some((curr, depth)) = queue.pop_front() {
            if depth >= max_hops {
                continue;
            }
            for e in self.neighbors(curr) {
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

    /// Out-of-core disk-backed point lookup (O(1) seek without loading full graph into RAM!).
    /// Demonstrates how 100B+ edge CSR segments are queried directly from NVMe with zero RAM load.
    pub fn disk_point_neighbors(
        path: &Path,
        node: u64,
        as_of_us: Option<i64>,
    ) -> Result<Vec<PackedEdge>, String> {
        let mut f = File::open(path).map_err(|e| e.to_string())?;
        let mut header = [0u8; 32];
        f.read_exact(&mut header).map_err(|e| e.to_string())?;
        let num_nodes = u64::from_le_bytes(header[8..16].try_into().unwrap());
        if node >= num_nodes {
            return Ok(Vec::new());
        }
        // Seek directly to offsets[node] and offsets[node + 1]
        let off_pos = 32 + node * 8;
        f.seek(SeekFrom::Start(off_pos)).map_err(|e| e.to_string())?;
        let mut pair_buf = [0u8; 16];
        f.read_exact(&mut pair_buf).map_err(|e| e.to_string())?;
        let start_idx = u64::from_le_bytes(pair_buf[0..8].try_into().unwrap());
        let end_idx = u64::from_le_bytes(pair_buf[8..16].try_into().unwrap());
        if end_idx <= start_idx {
            return Ok(Vec::new());
        }
        let edges_base = 32 + (num_nodes + 1) * 8;
        f.seek(SeekFrom::Start(edges_base + start_idx * (PACKED_EDGE_SIZE as u64)))
            .map_err(|e| e.to_string())?;
        let count = (end_idx - start_idx) as usize;
        let mut raw = vec![0u8; count * PACKED_EDGE_SIZE];
        f.read_exact(&mut raw).map_err(|e| e.to_string())?;

        let mut out = Vec::with_capacity(count);
        for chunk in raw.chunks_exact(PACKED_EDGE_SIZE) {
            let edge = PackedEdge::from_bytes(chunk.try_into().unwrap());
            if edge.is_visible_at(as_of_us, false) {
                out.push(edge);
            }
        }
        Ok(out)
    }

    pub fn memory_bytes(&self) -> usize {
        self.offsets.len() * 8 + self.edges.len() * PACKED_EDGE_SIZE
    }

    pub fn disk_path_for(dir: &Path, shard_id: usize) -> PathBuf {
        dir.join(format!("shard_{:04}.csr", shard_id))
    }
}
