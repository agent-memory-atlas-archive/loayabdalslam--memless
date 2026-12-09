//! Memless Memory Palace Core (`RustMemoryPalace`)
//!
//! Combines ancient linguistic & mnemonic principles with modern zero-allocation Rust systems engineering:
//! 1. **Root & Consonant-Skeleton Indexing (علم الاشتقاق وهيكل الحروف)**:
//!    - Strips Arabic diacritics/prefixes/suffixes & English inflectional suffixes to extract core stems.
//!    - Extracts Consonant Skeletons (Abjad-style vowel-stripped roots for >= 4-char words) so
//!      morphological variants match in O(1) hash lookup without neural inference!
//! 2. **Bigram Entity Phrase & Stopword-Filtered BM25+**:
//!    - High-IDF exact words + root stems + adjacent entity bigrams ("stanford_university").
//! 3. **Method of Loci (قصر الذاكرة) & Spreading Activation Traces**:
//!    - Automatically builds a sparse Rare-Entity Bridge Graph connecting loci (sessions/documents)
//!      that share high-IDF rare entities/titles, enabling instant 1-hop & 2-hop multi-hop activation!
//! 4. **Chronological Trace Boost**:
//!    - Detects temporal/update intent ("now", "latest", "current", "recently", "updated", "الان", "حاليا")
//!      and applies a smooth recency trace bias across session timestamps.
//! 5. **Zero-JSON FFI**: Returns `Vec<(usize, f32)>` directly to Python in microseconds!

use std::collections::{HashMap, HashSet};

use crate::text::normalize_arabic;

const EN_STOPWORDS: &[&str] = &[
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by",
    "from", "as", "is", "was", "are", "were", "be", "been", "being", "have", "has", "had",
    "do", "does", "did", "will", "would", "could", "should", "may", "might", "can", "this",
    "that", "these", "those", "it", "its", "i", "me", "my", "you", "your", "we", "our", "they",
    "their", "he", "him", "his", "she", "her", "who", "what", "which", "when", "where", "why",
    "how", "not", "no", "yes", "so", "if", "then", "than", "about", "into", "over", "after",
    "before", "between", "through", "during", "up", "down", "out", "off", "just", "very",
    "also", "some", "any", "all", "more", "most", "other", "such", "there", "here", "one",
    "two", "been", "tell", "know", "like", "get", "got", "make", "made", "think", "going",
    "really", "please", "thanks", "thank", "sure", "okay", "well", "much", "many",
];

const AR_STOPWORDS: &[&str] = &[
    "في", "من", "الي", "علي", "عن", "مع", "هذا", "هذه", "ذلك", "تلك", "التي", "الذي", "كان",
    "كانت", "يكون", "هو", "هي", "هم", "انا", "نحن", "انت", "ما", "ماذا", "هل", "كيف", "متي",
    "اين", "لماذا", "او", "و", "ثم", "ان", "لا", "لم", "لن", "قد", "كل", "بعض", "اي",
];

#[inline]
fn is_stopword(tok: &str) -> bool {
    tok.len() <= 1 || EN_STOPWORDS.binary_search(&tok).is_ok() || AR_STOPWORDS.contains(&tok)
}

/// Fast lightweight morphological stemmer (English + Arabic prefix/suffix stripping).
fn stem_token(tok: &str) -> String {
    // Arabic light stemming (strip ال, وال, بال, كال, فال + common suffixes)
    if tok.chars().any(|c| ('\u{0600}'..='\u{06FF}').contains(&c)) {
        let mut s = tok;
        for pref in &["وال", "بال", "كال", "فال", "ال"] {
            if let Some(rest) = s.strip_prefix(pref) {
                if rest.chars().count() >= 3 {
                    s = rest;
                    break;
                }
            }
        }
        for suf in &["ون", "ين", "ات", "ها", "هم", "هن", "كم", "يه", "ه"] {
            if let Some(rest) = s.strip_suffix(suf) {
                if rest.chars().count() >= 3 {
                    s = rest;
                    break;
                }
            }
        }
        return s.to_string();
    }

    // English light stemmer
    let mut s = tok;
    if s.len() > 5 {
        for suf in &["ational", "ization", "fulness", "iveness", "ements", "ments", "ings", "ions", "ities", "ally", "able", "ible", "ment", "ness", "less", "ing", "ied", "ies", "ers", "est", "ed", "ly", "es"] {
            if let Some(rest) = s.strip_suffix(suf) {
                if rest.len() >= 3 {
                    s = rest;
                    break;
                }
            }
        }
    } else if s.len() > 3 {
        if let Some(rest) = s.strip_suffix('s') {
            if !rest.ends_with('s') {
                s = rest;
            }
        }
    }
    s.to_string()
}

/// Abjad / Consonant-Skeleton extractor (ancient letter-root principle!):
/// Strips internal vowels & doubled letters to capture consonant root resonance (e.g. "directed"/"director" -> "drct").
fn consonant_skeleton(stem: &str) -> Option<String> {
    if stem.len() < 4 || !stem.is_ascii() {
        return None;
    }
    let mut out = String::with_capacity(stem.len());
    let mut prev = '\0';
    for (i, ch) in stem.chars().enumerate() {
        if !ch.is_ascii_alphabetic() {
            continue;
        }
        let is_vowel = matches!(ch, 'a' | 'e' | 'i' | 'o' | 'u');
        if i == 0 || !is_vowel {
            if ch != prev {
                out.push(ch);
                prev = ch;
            }
        }
    }
    if out.len() >= 3 {
        Some(out)
    } else {
        None
    }
}

fn tokenize_clean(text: &str) -> Vec<String> {
    let norm = normalize_arabic(text);
    let mut tokens = Vec::new();
    let mut cur = String::new();
    for ch in norm.chars() {
        if ch.is_alphanumeric() || ('\u{0600}'..='\u{06FF}').contains(&ch) {
            cur.push(ch);
        } else if !cur.is_empty() {
            tokens.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    tokens
}

#[derive(Debug, Clone)]
struct LocusDoc {
    id: usize,
    title: String,
    title_norm: String,
    session_id: u32,
    len: f32,
    timestamp_order: f32,
    role_is_user: bool,
}

/// Fast in-Rust Memory Palace with Root-Skeleton BM25+, Bigram Phrases, Temporal Traces, and Bridge Graph.
pub struct MemoryPalace {
    docs: Vec<LocusDoc>,
    avg_doc_len: f32,
    total_len: f32,
    max_order: f32,

    // Inverted indexes: term -> Vec<(doc_id, tf)>
    exact_idx: HashMap<String, Vec<(u32, u16)>>,
    stem_idx: HashMap<String, Vec<(u32, u16)>>,
    skel_idx: HashMap<String, Vec<(u32, u16)>>,
    bigram_idx: HashMap<String, Vec<(u32, u16)>>,
    title_idx: HashMap<String, Vec<u32>>,

    // Explicit & auto-discovered bridge graph: doc_id -> Vec<(neighbor_doc_id, weight)>
    bridges: HashMap<u32, Vec<(u32, f32)>>,
}

impl MemoryPalace {
    pub fn new() -> Self {
        Self {
            docs: Vec::new(),
            avg_doc_len: 1.0,
            total_len: 0.0,
            max_order: 1.0,
            exact_idx: HashMap::new(),
            stem_idx: HashMap::new(),
            skel_idx: HashMap::new(),
            bigram_idx: HashMap::new(),
            title_idx: HashMap::new(),
            bridges: HashMap::new(),
        }
    }

    /// Add a Locus (memory turn or document paragraph) to the Memory Palace.
    pub fn add_locus(
        &mut self,
        title: &str,
        content: &str,
        timestamp_order: f32,
        role_is_user: bool,
        session_id: u32,
    ) -> usize {
        let doc_id = self.docs.len();
        let doc_u32 = doc_id as u32;
        if timestamp_order > self.max_order {
            self.max_order = timestamp_order;
        }

        let title_norm = normalize_arabic(title.trim());
        let title_toks = tokenize_clean(title);
        for t in &title_toks {
            if !is_stopword(t) {
                self.title_idx.entry(t.clone()).or_default().push(doc_u32);
                let st = stem_token(t);
                if st != *t {
                    self.title_idx.entry(st).or_default().push(doc_u32);
                }
            }
        }

        let full_text = if title.is_empty() {
            content.to_string()
        } else {
            format!("{} {}", title, content)
        };
        let raw_tokens = tokenize_clean(&full_text);
        let filtered: Vec<String> = raw_tokens
            .into_iter()
            .filter(|t| !is_stopword(t))
            .collect();

        let doc_len = (filtered.len().max(1)) as f32;
        self.total_len += doc_len;
        self.docs.push(LocusDoc {
            id: doc_id,
            title: title.to_string(),
            title_norm,
            session_id,
            len: doc_len,
            timestamp_order,
            role_is_user,
        });
        self.avg_doc_len = self.total_len / (self.docs.len() as f32);

        // Term frequencies per index layer
        let mut exact_tf: HashMap<String, u16> = HashMap::new();
        let mut stem_tf: HashMap<String, u16> = HashMap::new();
        let mut skel_tf: HashMap<String, u16> = HashMap::new();
        let mut bigram_tf: HashMap<String, u16> = HashMap::new();

        for tok in &filtered {
            *exact_tf.entry(tok.clone()).or_insert(0) += 1;
            let st = stem_token(tok);
            *stem_tf.entry(st.clone()).or_insert(0) += 1;
            if let Some(sk) = consonant_skeleton(&st) {
                *skel_tf.entry(sk).or_insert(0) += 1;
            }
        }
        for pair in filtered.windows(2) {
            let bg = format!("{}_{}", pair[0], pair[1]);
            *bigram_tf.entry(bg).or_insert(0) += 1;
        }

        for (term, tf) in exact_tf {
            self.exact_idx.entry(term).or_default().push((doc_u32, tf));
        }
        for (term, tf) in stem_tf {
            self.stem_idx.entry(term).or_default().push((doc_u32, tf));
        }
        for (term, tf) in skel_tf {
            self.skel_idx.entry(term).or_default().push((doc_u32, tf));
        }
        for (term, tf) in bigram_tf {
            self.bigram_idx.entry(term).or_default().push((doc_u32, tf));
        }

        doc_id
    }

    /// Add an explicit graph bridge edge between two loci (e.g. NEXT_TURN or entity reference).
    pub fn add_bridge(&mut self, src: usize, tgt: usize, weight: f32) {
        if src == tgt {
            return;
        }
        self.bridges
            .entry(src as u32)
            .or_default()
            .push((tgt as u32, weight));
        self.bridges
            .entry(tgt as u32)
            .or_default()
            .push((src as u32, weight * 0.85));
    }

    /// Automatically discover cross-locus entity bridges (e.g. paragraph A mentions paragraph B's title,
    /// or two documents share rare high-IDF bigrams). Runs in microseconds in Rust!
    pub fn build_entity_bridges(&mut self) {
        let n = self.docs.len();
        if n < 2 {
            return;
        }
        // 1. Title-mention bridges (crucial for Multi-Hop QA like HotpotQA!)
        // Check if any doc's normalized title appears as an exact token/bigram match in another doc
        let mut title_pairs: Vec<(u32, u32, f32)> = Vec::new();
        for (tgt_idx, tgt_doc) in self.docs.iter().enumerate() {
            let t_toks: Vec<String> = tokenize_clean(&tgt_doc.title)
                .into_iter()
                .filter(|t| !is_stopword(t))
                .collect();
            if t_toks.is_empty() {
                continue;
            }
            // Find candidate docs containing the rarest token of tgt_doc's title
            let rarest = t_toks
                .iter()
                .min_by_key(|t| self.exact_idx.get(*t).map_or(usize::MAX, |p| p.len()));
            if let Some(rare_tok) = rarest {
                if let Some(postings) = self.exact_idx.get(rare_tok) {
                    if postings.len() <= (n / 2).max(4) {
                        for &(src_u32, _) in postings {
                            if src_u32 as usize == tgt_idx {
                                continue;
                            }
                            // Verify full title match (or bigram match)
                            if t_toks.len() == 1 {
                                title_pairs.push((src_u32, tgt_idx as u32, 1.0));
                            } else {
                                let bg = format!("{}_{}", t_toks[0], t_toks[1]);
                                if let Some(bp) = self.bigram_idx.get(&bg) {
                                    if bp.iter().any(|&(d, _)| d == src_u32) {
                                        title_pairs.push((src_u32, tgt_idx as u32, 1.25));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        for (s, t, w) in title_pairs {
            self.add_bridge(s as usize, t as usize, w);
        }

        // 2. Shared rare-bigram bridges (connects multi-session turns discussing the same named entity!)
        let max_df = (n / 5).max(3).min(8);
        let mut rare_edges: Vec<(u32, u32, f32)> = Vec::new();
        for postings in self.bigram_idx.values() {
            if postings.len() >= 2 && postings.len() <= max_df {
                for i in 0..postings.len() {
                    for j in (i + 1)..postings.len() {
                        rare_edges.push((postings[i].0, postings[j].0, 0.35));
                    }
                }
            }
        }
        for (a, b, w) in rare_edges {
            self.add_bridge(a as usize, b as usize, w);
        }
    }

    /// Ultra-fast Memory Palace Retrieval (Root+Skeleton BM25+ + Title Boost + Spreading Activation + Temporal Trace).
    pub fn query(
        &self,
        question: &str,
        top_k: usize,
        enable_spreading: bool,
        temporal_bias: bool,
    ) -> Vec<(usize, f32)> {
        let n_docs = self.docs.len();
        if n_docs == 0 {
            return Vec::new();
        }
        let n_f = n_docs as f32;
        let q_raw = tokenize_clean(question);
        let q_tokens: Vec<String> = q_raw.into_iter().filter(|t| !is_stopword(t)).collect();
        if q_tokens.is_empty() {
            return Vec::new();
        }

        let k1 = 1.5_f32;
        let b = 0.75_f32;
        let mut scores: HashMap<u32, f32> = HashMap::with_capacity(64);
        let mut matched_terms: HashMap<u32, u16> = HashMap::with_capacity(64);

        let mut seen_q = HashSet::new();
        let mut title_hits_to_add: Vec<(u32, f32)> = Vec::new();
        {
            let mut score_postings = |postings: &[(u32, u16)], weight: f32, count_coverage: bool| {
                let df = postings.len() as f32;
                let idf = ((n_f - df + 0.5) / (df + 0.5) + 1.0).ln().max(0.2);
                for &(doc_id, tf_u16) in postings {
                    let tf = tf_u16 as f32;
                    let dl = self.docs[doc_id as usize].len;
                    let bm25 = idf
                        * ((tf * (k1 + 1.0))
                            / (tf + k1 * (1.0 - b + b * (dl / self.avg_doc_len)))
                            + 0.5);
                    *scores.entry(doc_id).or_insert(0.0) += bm25 * weight;
                    if count_coverage {
                        *matched_terms.entry(doc_id).or_insert(0) += 1;
                    }
                }
            };

            for tok in &q_tokens {
                if !seen_q.insert(tok.clone()) {
                    continue;
                }
                if let Some(p) = self.exact_idx.get(tok) {
                    score_postings(p, 2.2, true);
                }
                let st = stem_token(tok);
                if st != *tok {
                    if let Some(p) = self.stem_idx.get(&st) {
                        score_postings(p, 1.35, true);
                    }
                }
                if let Some(sk) = consonant_skeleton(&st) {
                    if let Some(p) = self.skel_idx.get(&sk) {
                        score_postings(p, 0.45, false);
                    }
                }
                if let Some(t_docs) = self.title_idx.get(tok) {
                    let idf = ((n_f + 1.0) / (t_docs.len() as f32 + 1.0)).ln() + 1.0;
                    for &d in t_docs {
                        title_hits_to_add.push((d, 3.2 * idf));
                    }
                }
            }

            // Entity Bigram Phrase boost (captures exact multi-word entities!)
            for pair in q_tokens.windows(2) {
                let bg = format!("{}_{}", pair[0], pair[1]);
                if let Some(p) = self.bigram_idx.get(&bg) {
                    score_postings(p, 3.0, false);
                }
            }
        }
        for (d, bonus) in title_hits_to_add {
            *scores.entry(d).or_insert(0.0) += bonus;
        }

        // Coverage bonus: documents matching MORE distinct query terms get a multiplier
        let q_uniq = (seen_q.len().max(1)) as f32;
        for (doc_id, score) in &mut scores {
            let cov = (*matched_terms.get(doc_id).unwrap_or(&0) as f32) / q_uniq;
            *score *= 1.0 + 0.45 * cov;
        }

        // Temporal Trace Recency Boost (when question asks about latest/current/updated state)
        if temporal_bias && self.max_order > 0.0 {
            let q_low = question.to_lowercase();
            let wants_latest = q_low.contains("current")
                || q_low.contains("now")
                || q_low.contains("latest")
                || q_low.contains("recent")
                || q_low.contains("new ")
                || q_low.contains("last ")
                || q_low.contains("updated")
                || q_low.contains("حاليا")
                || q_low.contains("الان");
            if wants_latest {
                for (doc_id, score) in &mut scores {
                    let recency = self.docs[*doc_id as usize].timestamp_order / self.max_order;
                    *score *= 1.0 + 0.18 * recency;
                }
            }
        }

        // Spreading Activation across Method-of-Loci Bridge Graph (Multi-Hop Discovery!)
        if enable_spreading && !self.bridges.is_empty() {
            let mut top_anchors: Vec<(u32, f32)> = scores.iter().map(|(&d, &s)| (d, s)).collect();
            top_anchors.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            top_anchors.truncate(3);

            let mut spread_add: HashMap<u32, f32> = HashMap::new();
            for (rank, (anchor_id, anchor_score)) in top_anchors.iter().enumerate() {
                let decay = if rank == 0 { 0.55 } else { 0.30 };
                if let Some(neighbors) = self.bridges.get(anchor_id) {
                    for &(nb_id, w) in neighbors {
                        *spread_add.entry(nb_id).or_insert(0.0) += anchor_score * decay * w;
                    }
                }
            }
            for (nb_id, add_s) in spread_add {
                *scores.entry(nb_id).or_insert(0.0) += add_s;
            }
        }

        let mut ranked: Vec<(usize, f32)> = scores.into_iter().map(|(d, s)| (d as usize, s)).collect();
        ranked.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        ranked.truncate(top_k);
        ranked
    }

    /// Ultra-fast Memory Palace Retrieval with optional Session-Diverse round-robin cap
    /// (`max_per_session > 0` guarantees cross-session coverage for multi-session reasoning!).
    pub fn query_diverse(
        &self,
        question: &str,
        top_k: usize,
        enable_spreading: bool,
        temporal_bias: bool,
        max_per_session: usize,
    ) -> Vec<(usize, f32)> {
        let mut ranked = self.query(question, self.docs.len(), enable_spreading, temporal_bias);
        if max_per_session == 0 || ranked.len() <= top_k {
            ranked.truncate(top_k);
            return ranked;
        }
        let mut selected: Vec<(usize, f32)> = Vec::with_capacity(top_k);
        let mut overflow: Vec<(usize, f32)> = Vec::new();
        let mut per_sess: HashMap<u32, usize> = HashMap::new();

        for (doc_id, score) in ranked {
            let sid = self.docs[doc_id].session_id;
            let cnt = per_sess.entry(sid).or_insert(0);
            if *cnt < max_per_session {
                *cnt += 1;
                selected.push((doc_id, score));
                if selected.len() >= top_k {
                    break;
                }
            } else {
                overflow.push((doc_id, score));
            }
        }
        // Fill remaining slots from overflow if fewer than top_k sessions existed
        for item in overflow {
            if selected.len() >= top_k {
                break;
            }
            selected.push(item);
        }
        selected
    }

    pub fn len(&self) -> usize {
        self.docs.len()
    }
}
