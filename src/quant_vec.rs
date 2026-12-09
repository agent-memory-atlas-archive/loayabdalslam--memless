//! Scalar-Quantized (int8) + SimHash/IVF Partitioned Vector Index for Billion-Scale Semantic Search.
//!
//! - 4x memory reduction compared to float32 (1 byte/dim vs 4 bytes/dim).
//! - Partitioned into 2^B SimHash buckets so queries probe only nearby Hamming buckets
//!   instead of scanning all N vectors linearly!

use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct QuantizedVec {
    pub id: u64,
    pub scale: f32,
    pub data: Vec<i8>,
}

impl QuantizedVec {
    #[inline]
    pub fn from_f32(id: u64, vec: &[f32]) -> Self {
        let mut max_abs = 0.0_f32;
        for &v in vec {
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
        let inv = if max_abs > 0.0 { 127.0 / max_abs } else { 0.0 };
        let data: Vec<i8> = vec
            .iter()
            .map(|&v| (v * inv).round().clamp(-127.0, 127.0) as i8)
            .collect();
        Self { id, scale, data }
    }

    /// Tight integer dot product (LLVM auto-vectorizes into AVX2/SSE SIMD!).
    #[inline]
    pub fn approx_cosine(&self, query_q: &[i8], query_scale: f32) -> f32 {
        let mut acc: i32 = 0;
        for (&a, &b) in self.data.iter().zip(query_q.iter()) {
            acc += (a as i32) * (b as i32);
        }
        (acc as f32) * self.scale * query_scale
    }
}

/// Partitioned int8 vector index using 10-bit SimHash (1,024 coarse buckets).
#[derive(Debug, Clone)]
pub struct PartitionedQuantIndex {
    pub dim: usize,
    pub num_bits: usize,
    buckets: HashMap<u16, Vec<QuantizedVec>>,
    total_vectors: usize,
}

impl PartitionedQuantIndex {
    pub fn new(dim: usize, num_bits: usize) -> Self {
        Self {
            dim,
            num_bits: num_bits.min(12),
            buckets: HashMap::new(),
            total_vectors: 0,
        }
    }

    #[inline]
    fn bucket_key(&self, vec: &[f32]) -> u16 {
        // Deterministic orthogonal-like sign projections across fixed strides
        let mut key: u16 = 0;
        let len = vec.len().max(1);
        for bit in 0..self.num_bits {
            let mut sum = 0.0_f32;
            let stride = bit + 1;
            let mut idx = (bit * 17) % len;
            for step in 0..8 {
                let sign = if ((step + bit) & 1) == 0 { 1.0 } else { -1.0 };
                sum += sign * vec[idx];
                idx = (idx + stride * 7 + 3) % len;
            }
            if sum >= 0.0 {
                key |= 1 << bit;
            }
        }
        key
    }

    pub fn insert(&mut self, id: u64, vec: &[f32]) {
        let key = self.bucket_key(vec);
        let qv = QuantizedVec::from_f32(id, vec);
        self.buckets.entry(key).or_default().push(qv);
        self.total_vectors += 1;
    }

    /// Sub-linear ANN search: probes exact bucket + 1-bit Hamming neighbor buckets!
    pub fn search(&self, query: &[f32], top_k: usize, probe_hamming_1: bool) -> Vec<(u64, f32)> {
        let q = QuantizedVec::from_f32(0, query);
        let base_key = self.bucket_key(query);

        let mut probe_keys = Vec::with_capacity(1 + self.num_bits);
        probe_keys.push(base_key);
        if probe_hamming_1 {
            for bit in 0..self.num_bits {
                probe_keys.push(base_key ^ (1 << bit));
            }
        }

        let mut scored: Vec<(u64, f32)> = Vec::new();
        for key in probe_keys {
            if let Some(bucket) = self.buckets.get(&key) {
                for item in bucket {
                    let sim = item.approx_cosine(&q.data, q.scale);
                    if sim > 0.0 {
                        scored.push((item.id, sim));
                    }
                }
            }
        }
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(top_k);
        scored
    }

    pub fn len(&self) -> usize {
        self.total_vectors
    }

    pub fn memory_bytes(&self) -> usize {
        self.total_vectors * (self.dim + 12)
    }
}
