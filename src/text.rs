use std::collections::HashMap;

pub fn normalize_arabic(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            'إ' | 'أ' | 'آ' | 'ا' => out.push('ا'),
            'ى' => out.push('ي'),
            'ة' => out.push('ه'),
            '\u{064B}'..='\u{0652}' => {} // strip tashkeel diacritics
            _ => {
                for lc in ch.to_lowercase() {
                    out.push(lc);
                }
            }
        }
    }
    out
}

pub fn norm_name(name: &str) -> String {
    normalize_arabic(name.trim())
}

pub fn tokenize(text: &str) -> Vec<String> {
    let norm = normalize_arabic(text);
    let mut tokens = Vec::new();
    let mut current = String::new();
    for ch in norm.chars() {
        if ch.is_alphanumeric() || ch == '_' || ('\u{0600}'..='\u{06FF}').contains(&ch) {
            current.push(ch);
        } else if !current.is_empty() {
            tokens.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    tokens
}

#[inline]
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

pub fn embed_local(text: &str, dim: usize) -> Vec<f32> {
    let mut vec = vec![0.0_f32; dim];
    let tokens = tokenize(text);
    if tokens.is_empty() || dim == 0 {
        return vec;
    }

    let mut add_feat = |prefix: &str, feat: &str, weight: f32| {
        let mut h: u64 = 0xcbf29ce484222325;
        for &b in prefix.as_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        for &b in feat.as_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        let idx = (h as usize) % dim;
        let sign = if ((h >> 32) & 1) == 0 { 1.0_f32 } else { -1.0_f32 };
        vec[idx] += sign * weight;
    };

    for tok in &tokens {
        add_feat("w:", tok, 2.0);
        let chars: Vec<char> = tok.chars().collect();
        if chars.len() >= 3 {
            let mut padded = Vec::with_capacity(chars.len() + 2);
            padded.push('<');
            padded.extend_from_slice(&chars);
            padded.push('>');
            for win in padded.windows(3) {
                let s: String = win.iter().collect();
                add_feat("c3:", &s, 0.6);
            }
        }
    }
    for pair in tokens.windows(2) {
        let bi = format!("{}_{}", pair[0], pair[1]);
        add_feat("b:", &bi, 1.2);
    }

    // Suppress unused helper warning if optimized
    let _ = fnv1a_64(&[]);

    let norm_sq: f32 = vec.iter().map(|v| v * v).sum();
    if norm_sq > 0.0 {
        let inv = 1.0 / norm_sq.sqrt();
        for v in &mut vec {
            *v *= inv;
        }
    }
    vec
}

#[inline]
pub fn cosine_f32(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let mut dot = 0.0_f32;
    let mut na = 0.0_f32;
    let mut nb = 0.0_f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = (na * nb).sqrt();
    if denom == 0.0 {
        0.0
    } else {
        dot / denom
    }
}

pub fn rrf_fuse(ranked_lists: &[Vec<String>], k: f32) -> Vec<(String, f32)> {
    let mut scores: HashMap<String, f32> = HashMap::new();
    for list in ranked_lists {
        for (rank, id) in list.iter().enumerate() {
            let entry = scores.entry(id.clone()).or_insert(0.0);
            *entry += 1.0 / (k + (rank as f32) + 1.0);
        }
    }
    let mut out: Vec<(String, f32)> = scores.into_iter().collect();
    out.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    out
}
