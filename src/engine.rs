use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::text::{cosine_f32, norm_name, tokenize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryCtx {
    pub agent_id: String,
    pub namespaces: Vec<String>,
    pub branch_id: String,
    pub as_of: Option<String>,
    pub include_superseded: bool,
    pub include_global: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RustBranch {
    pub id: String,
    pub parent_branch_id: Option<String>,
    pub fork_timestamp: String,
    pub status: String,
    pub description: String,
    pub created_by: String,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RustNode {
    pub id: String,
    pub node_type: String,
    pub name: String,
    pub summary: String,
    pub properties: serde_json::Value,
    #[serde(default)]
    pub embedding: Option<Vec<f32>>,
    pub namespace: String,
    pub owner_agent_id: String,
    pub visibility: String,
    pub branch_id: String,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RustEdge {
    pub id: String,
    pub source_id: String,
    pub target_id: String,
    pub relation: String,
    pub fact_text: String,
    pub properties: serde_json::Value,
    pub confidence: f32,
    #[serde(default)]
    pub embedding: Option<Vec<f32>>,
    pub namespace: String,
    pub owner_agent_id: String,
    pub visibility: String,
    pub branch_id: String,
    pub valid_from: String,
    pub valid_to: Option<String>,
    pub recorded_at: String,
    pub invalidated_at: Option<String>,
    pub superseded_by: Option<String>,
    pub source_episode_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op")]
enum WalOp {
    CreateBranch { branch: RustBranch },
    MergeBranch { branch_id: String, target_branch_id: String, updated_at: String },
    DiscardBranch { branch_id: String, purge_data: bool },
    UpsertNode { node: RustNode },
    AddEdge { edge: RustEdge },
    InvalidateEdge {
        edge_id: String,
        valid_to: String,
        invalidated_at: String,
        superseded_by: Option<String>,
    },
}

const EXCLUSIVE_RELATIONS: &[&str] = &[
    "WORKS_AT",
    "LIVES_IN",
    "USES_DATABASE",
    "USES_CACHE",
    "USES_MODEL",
    "STATUS_IS",
    "ASSIGNED_TO",
    "REPORTS_TO",
    "ROLE_IS",
    "DECIDED_TO_USE",
    "CURRENT_PHASE",
];

pub struct GraphEngine {
    db_path: Option<PathBuf>,
    wal: Option<BufWriter<File>>,
    branches: HashMap<String, RustBranch>,

    nodes: Vec<Option<RustNode>>,
    node_idx: HashMap<String, usize>,
    name_index: HashMap<String, Vec<usize>>,
    node_fts: HashMap<String, Vec<usize>>,

    edges: Vec<Option<RustEdge>>,
    edge_idx: HashMap<String, usize>,
    out_adj: HashMap<usize, Vec<usize>>,
    in_adj: HashMap<usize, Vec<usize>>,
    edge_fts: HashMap<String, Vec<usize>>,
}

impl GraphEngine {
    pub fn open(db_path: &str, now_iso: &str) -> Result<Self, String> {
        let mut engine = Self {
            db_path: if db_path == ":memory:" {
                None
            } else {
                Some(PathBuf::from(db_path))
            },
            wal: None,
            branches: HashMap::new(),
            nodes: Vec::new(),
            node_idx: HashMap::new(),
            name_index: HashMap::new(),
            node_fts: HashMap::new(),
            edges: Vec::new(),
            edge_idx: HashMap::new(),
            out_adj: HashMap::new(),
            in_adj: HashMap::new(),
            edge_fts: HashMap::new(),
        };

        // Default main branch
        engine.branches.insert(
            "main".to_string(),
            RustBranch {
                id: "main".to_string(),
                parent_branch_id: None,
                fork_timestamp: now_iso.to_string(),
                status: "active".to_string(),
                description: "Default main memory branch".to_string(),
                created_by: "system".to_string(),
                created_at: now_iso.to_string(),
            },
        );

        if let Some(ref path) = engine.db_path.clone() {
            if let Some(parent) = path.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                }
            }
            if path.exists() {
                let file = File::open(path).map_err(|e| e.to_string())?;
                let reader = BufReader::new(file);
                for line in reader.lines() {
                    let line = line.map_err(|e| e.to_string())?;
                    if line.trim().is_empty() {
                        continue;
                    }
                    if let Ok(op) = serde_json::from_str::<WalOp>(&line) {
                        engine.apply_op(op, false)?;
                    }
                }
            }
            let append_file = OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .map_err(|e| e.to_string())?;
            engine.wal = Some(BufWriter::with_capacity(64 * 1024, append_file));
        }

        Ok(engine)
    }

    pub fn flush(&mut self) -> Result<(), String> {
        if let Some(ref mut w) = self.wal {
            w.flush().map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    pub fn close(&mut self) -> Result<(), String> {
        self.flush()?;
        self.wal = None;
        Ok(())
    }

    fn persist_op(&mut self, op: &WalOp) -> Result<(), String> {
        if let Some(ref mut w) = self.wal {
            let line = serde_json::to_string(op).map_err(|e| e.to_string())?;
            w.write_all(line.as_bytes()).map_err(|e| e.to_string())?;
            w.write_all(b"\n").map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    fn apply_op(&mut self, op: WalOp, persist: bool) -> Result<(), String> {
        if persist {
            self.persist_op(&op)?;
        }
        match op {
            WalOp::CreateBranch { branch } => {
                self.branches.insert(branch.id.clone(), branch);
            }
            WalOp::MergeBranch {
                branch_id,
                target_branch_id,
                updated_at,
            } => {
                for n_opt in &mut self.nodes {
                    if let Some(n) = n_opt {
                        if n.branch_id == branch_id {
                            n.branch_id = target_branch_id.clone();
                            n.updated_at = updated_at.clone();
                        }
                    }
                }
                for e_opt in &mut self.edges {
                    if let Some(e) = e_opt {
                        if e.branch_id == branch_id {
                            e.branch_id = target_branch_id.clone();
                        }
                    }
                }
                if let Some(b) = self.branches.get_mut(&branch_id) {
                    b.status = "merged".to_string();
                }
            }
            WalOp::DiscardBranch {
                branch_id,
                purge_data,
            } => {
                if purge_data {
                    for n_opt in &mut self.nodes {
                        if let Some(n) = n_opt {
                            if n.branch_id == branch_id {
                                self.node_idx.remove(&n.id);
                                *n_opt = None;
                            }
                        }
                    }
                    for e_opt in &mut self.edges {
                        if let Some(e) = e_opt {
                            if e.branch_id == branch_id {
                                self.edge_idx.remove(&e.id);
                                *e_opt = None;
                            }
                        }
                    }
                }
                if let Some(b) = self.branches.get_mut(&branch_id) {
                    b.status = "discarded".to_string();
                }
            }
            WalOp::UpsertNode { node } => {
                let idx = if let Some(&existing_idx) = self.node_idx.get(&node.id) {
                    self.nodes[existing_idx] = Some(node.clone());
                    existing_idx
                } else {
                    let idx = self.nodes.len();
                    self.node_idx.insert(node.id.clone(), idx);
                    self.nodes.push(Some(node.clone()));
                    idx
                };
                let nn = norm_name(&node.name);
                let list = self.name_index.entry(nn).or_default();
                if !list.contains(&idx) {
                    list.push(idx);
                }
                // Index tokens for FTS
                let mut text = format!("{} {}", node.name, node.summary);
                if let Some(obj) = node.properties.as_object() {
                    for (k, v) in obj {
                        text.push(' ');
                        text.push_str(k);
                        text.push(' ');
                        text.push_str(&v.to_string());
                    }
                }
                let mut seen_toks = HashSet::new();
                for tok in tokenize(&text) {
                    if seen_toks.insert(tok.clone()) {
                        let posting = self.node_fts.entry(tok).or_default();
                        if !posting.contains(&idx) {
                            posting.push(idx);
                        }
                    }
                }
            }
            WalOp::AddEdge { edge } => {
                let e_idx = self.edges.len();
                self.edge_idx.insert(edge.id.clone(), e_idx);
                if let Some(&src_i) = self.node_idx.get(&edge.source_id) {
                    self.out_adj.entry(src_i).or_default().push(e_idx);
                }
                if let Some(&tgt_i) = self.node_idx.get(&edge.target_id) {
                    self.in_adj.entry(tgt_i).or_default().push(e_idx);
                }
                let text = format!("{} {}", edge.relation, edge.fact_text);
                let mut seen_toks = HashSet::new();
                for tok in tokenize(&text) {
                    if seen_toks.insert(tok.clone()) {
                        self.edge_fts.entry(tok).or_default().push(e_idx);
                    }
                }
                self.edges.push(Some(edge));
            }
            WalOp::InvalidateEdge {
                edge_id,
                valid_to,
                invalidated_at,
                superseded_by,
            } => {
                if let Some(&e_idx) = self.edge_idx.get(&edge_id) {
                    if let Some(Some(edge)) = self.edges.get_mut(e_idx) {
                        edge.valid_to = Some(valid_to);
                        edge.invalidated_at = Some(invalidated_at);
                        edge.superseded_by = superseded_by;
                    }
                }
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------------
    // Visibility, Branch Lineage, and Bi-Temporal Predicates
    // ------------------------------------------------------------------

    pub fn get_branch_lineage(&self, branch_id: &str) -> Vec<(String, Option<String>)> {
        let mut lineage = Vec::new();
        let mut current = branch_id.to_string();
        let mut cutoff: Option<String> = None;
        let mut seen = HashSet::new();

        while seen.insert(current.clone()) {
            lineage.push((current.clone(), cutoff.clone()));
            if let Some(b) = self.branches.get(&current) {
                if let Some(ref parent) = b.parent_branch_id {
                    let next_cutoff = b.fork_timestamp.clone();
                    cutoff = match cutoff {
                        None => Some(next_cutoff),
                        Some(prev) => Some(if next_cutoff < prev { next_cutoff } else { prev }),
                    };
                    current = parent.clone();
                    continue;
                }
            }
            break;
        }
        lineage
    }

    #[inline]
    fn matches_branch(
        lineage: &[(String, Option<String>)],
        item_branch: &str,
        item_ts: &str,
    ) -> bool {
        for (bid, cutoff) in lineage {
            if bid == item_branch {
                return match cutoff {
                    None => true,
                    Some(c) => item_ts <= c.as_str(),
                };
            }
        }
        false
    }

    #[inline]
    fn matches_scope(
        ctx: &QueryCtx,
        visibility: &str,
        namespace: &str,
        owner_agent_id: &str,
    ) -> bool {
        if visibility == "global" && ctx.include_global {
            return true;
        }
        let in_ns = ctx.namespaces.iter().any(|ns| ns == namespace);
        if visibility == "team" && in_ns {
            return true;
        }
        if visibility == "private" && owner_agent_id == ctx.agent_id && in_ns {
            return true;
        }
        false
    }

    #[inline]
    fn matches_temporal(ctx: &QueryCtx, edge: &RustEdge) -> bool {
        if let Some(ref as_of) = ctx.as_of {
            let vf_ok = edge.valid_from.as_str() <= as_of.as_str();
            let vt_ok = match edge.valid_to {
                None => true,
                Some(ref vt) => vt.as_str() > as_of.as_str(),
            };
            return vf_ok && vt_ok;
        }
        if ctx.include_superseded {
            return true;
        }
        edge.valid_to.is_none() && edge.invalidated_at.is_none() && edge.superseded_by.is_none()
    }

    fn node_visible(&self, node: &RustNode, ctx: &QueryCtx, lineage: &[(String, Option<String>)]) -> bool {
        Self::matches_branch(lineage, &node.branch_id, &node.created_at)
            && Self::matches_scope(ctx, &node.visibility, &node.namespace, &node.owner_agent_id)
    }

    fn edge_visible(&self, edge: &RustEdge, ctx: &QueryCtx, lineage: &[(String, Option<String>)]) -> bool {
        Self::matches_branch(lineage, &edge.branch_id, &edge.recorded_at)
            && Self::matches_scope(ctx, &edge.visibility, &edge.namespace, &edge.owner_agent_id)
            && Self::matches_temporal(ctx, edge)
    }

    // ------------------------------------------------------------------
    // Public Operations
    // ------------------------------------------------------------------

    pub fn create_branch(&mut self, branch: RustBranch) -> Result<RustBranch, String> {
        if self.branches.contains_key(&branch.id) {
            return Err(format!("Branch '{}' already exists", branch.id));
        }
        self.apply_op(WalOp::CreateBranch { branch: branch.clone() }, true)?;
        Ok(branch)
    }

    pub fn get_branch(&self, branch_id: &str) -> Option<RustBranch> {
        self.branches.get(branch_id).cloned()
    }

    pub fn list_branches(&self) -> Vec<RustBranch> {
        let mut out: Vec<RustBranch> = self.branches.values().cloned().collect();
        out.sort_by(|a, b| a.created_at.cmp(&b.created_at));
        out
    }

    pub fn merge_branch(
        &mut self,
        branch_id: &str,
        target_branch_id: &str,
        updated_at: &str,
    ) -> Result<(usize, usize), String> {
        if branch_id == target_branch_id {
            return Ok((0, 0));
        }
        let nodes_merged = self
            .nodes
            .iter()
            .filter_map(|n| n.as_ref())
            .filter(|n| n.branch_id == branch_id)
            .count();
        let edges_merged = self
            .edges
            .iter()
            .filter_map(|e| e.as_ref())
            .filter(|e| e.branch_id == branch_id)
            .count();
        self.apply_op(
            WalOp::MergeBranch {
                branch_id: branch_id.to_string(),
                target_branch_id: target_branch_id.to_string(),
                updated_at: updated_at.to_string(),
            },
            true,
        )?;
        Ok((nodes_merged, edges_merged))
    }

    pub fn discard_branch(&mut self, branch_id: &str, purge_data: bool) -> Result<(usize, usize), String> {
        if branch_id == "main" {
            return Err("Cannot discard the main branch.".to_string());
        }
        let nodes_removed = if purge_data {
            self.nodes
                .iter()
                .filter_map(|n| n.as_ref())
                .filter(|n| n.branch_id == branch_id)
                .count()
        } else {
            0
        };
        let edges_removed = if purge_data {
            self.edges
                .iter()
                .filter_map(|e| e.as_ref())
                .filter(|e| e.branch_id == branch_id)
                .count()
        } else {
            0
        };
        self.apply_op(
            WalOp::DiscardBranch {
                branch_id: branch_id.to_string(),
                purge_data,
            },
            true,
        )?;
        Ok((nodes_removed, edges_removed))
    }

    pub fn upsert_node(&mut self, node: RustNode) -> Result<RustNode, String> {
        self.apply_op(WalOp::UpsertNode { node: node.clone() }, true)?;
        Ok(node)
    }

    pub fn get_node(&self, node_id: &str, ctx: Option<&QueryCtx>) -> Option<RustNode> {
        let &idx = self.node_idx.get(node_id)?;
        let node = self.nodes.get(idx)?.as_ref()?;
        if let Some(c) = ctx {
            let lineage = self.get_branch_lineage(&c.branch_id);
            if !self.node_visible(node, c, &lineage) {
                return None;
            }
        }
        Some(node.clone())
    }

    pub fn find_node_by_name(
        &self,
        name: &str,
        ctx: &QueryCtx,
        node_type: Option<&str>,
    ) -> Option<RustNode> {
        let nn = norm_name(name);
        let indices = self.name_index.get(&nn)?;
        let lineage = self.get_branch_lineage(&ctx.branch_id);
        let mut best: Option<&RustNode> = None;
        for &idx in indices {
            if let Some(Some(n)) = self.nodes.get(idx) {
                if let Some(nt) = node_type {
                    if n.node_type != nt {
                        continue;
                    }
                }
                if self.node_visible(n, ctx, &lineage) {
                    if best.map_or(true, |b| n.created_at > b.created_at) {
                        best = Some(n);
                    }
                }
            }
        }
        best.cloned()
    }

    pub fn list_nodes(
        &self,
        ctx: &QueryCtx,
        node_type: Option<&str>,
        limit: usize,
    ) -> Vec<RustNode> {
        let lineage = self.get_branch_lineage(&ctx.branch_id);
        let mut matched: Vec<&RustNode> = self
            .nodes
            .iter()
            .filter_map(|n| n.as_ref())
            .filter(|n| {
                node_type.map_or(true, |nt| n.node_type == nt) && self.node_visible(n, ctx, &lineage)
            })
            .collect();
        matched.sort_by(|a, b| b.updated_at.cmp(&a.updated_at));
        matched.into_iter().take(limit).cloned().collect()
    }

    pub fn add_edge(&mut self, edge: RustEdge) -> Result<RustEdge, String> {
        self.apply_op(WalOp::AddEdge { edge: edge.clone() }, true)?;
        Ok(edge)
    }

    pub fn invalidate_edge(
        &mut self,
        edge_id: &str,
        valid_to: &str,
        invalidated_at: &str,
        superseded_by: Option<String>,
    ) -> Result<Option<RustEdge>, String> {
        if !self.edge_idx.contains_key(edge_id) {
            return Ok(None);
        }
        self.apply_op(
            WalOp::InvalidateEdge {
                edge_id: edge_id.to_string(),
                valid_to: valid_to.to_string(),
                invalidated_at: invalidated_at.to_string(),
                superseded_by,
            },
            true,
        )?;
        let &idx = self.edge_idx.get(edge_id).unwrap();
        Ok(self.edges[idx].clone())
    }

    pub fn resolve_and_insert_edge(
        &mut self,
        new_edge: RustEdge,
        ctx: &QueryCtx,
        exclusive: bool,
        replaces_target_name: Option<&str>,
        now_iso: &str,
    ) -> Result<(RustEdge, Vec<RustEdge>), String> {
        let rel_upper = new_edge.relation.to_uppercase();
        let is_exclusive = exclusive || EXCLUSIVE_RELATIONS.contains(&rel_upper.as_str());

        let mut active_ctx = ctx.clone();
        active_ctx.as_of = None;
        active_ctx.include_superseded = false;

        let existing = self.get_edges(
            &active_ctx,
            Some(&new_edge.source_id),
            None,
            None,
            Some(&new_edge.relation),
            100,
        );

        for ex in &existing {
            if ex.target_id == new_edge.target_id
                && ex.branch_id == new_edge.branch_id
                && ex.fact_text == new_edge.fact_text
            {
                return Ok((ex.clone(), Vec::new()));
            }
        }

        let inserted = self.add_edge(new_edge.clone())?;
        let cutoff = inserted.valid_from.clone();
        let mut superseded = Vec::new();

        for ex in existing {
            if ex.target_id == inserted.target_id {
                continue;
            }
            let mut should_supersede = is_exclusive;
            if !should_supersede {
                if let Some(rep_name) = replaces_target_name {
                    if let Some(tgt_node) = self.get_node(&ex.target_id, None) {
                        if norm_name(&tgt_node.name) == norm_name(rep_name) {
                            should_supersede = true;
                        }
                    }
                }
            }
            if should_supersede {
                if let Some(updated) =
                    self.invalidate_edge(&ex.id, &cutoff, now_iso, Some(inserted.id.clone()))?
                {
                    superseded.push(updated);
                }
            }
        }

        Ok((inserted, superseded))
    }

    pub fn get_edges(
        &self,
        ctx: &QueryCtx,
        source_id: Option<&str>,
        target_id: Option<&str>,
        node_id: Option<&str>,
        relation: Option<&str>,
        limit: usize,
    ) -> Vec<RustEdge> {
        let lineage = self.get_branch_lineage(&ctx.branch_id);
        let rel_upper = relation.map(|r| r.to_uppercase());

        // Fast indexed path when source_id, target_id, or node_id is provided!
        let mut candidate_indices: Vec<usize> = Vec::new();
        if let Some(nid) = node_id {
            if let Some(&n_idx) = self.node_idx.get(nid) {
                if let Some(out) = self.out_adj.get(&n_idx) {
                    candidate_indices.extend_from_slice(out);
                }
                if let Some(inc) = self.in_adj.get(&n_idx) {
                    candidate_indices.extend_from_slice(inc);
                }
            } else {
                return Vec::new();
            }
        } else if let Some(sid) = source_id {
            if let Some(&n_idx) = self.node_idx.get(sid) {
                if let Some(out) = self.out_adj.get(&n_idx) {
                    candidate_indices.extend_from_slice(out);
                }
            } else {
                return Vec::new();
            }
        } else if let Some(tid) = target_id {
            if let Some(&n_idx) = self.node_idx.get(tid) {
                if let Some(inc) = self.in_adj.get(&n_idx) {
                    candidate_indices.extend_from_slice(inc);
                }
            } else {
                return Vec::new();
            }
        } else {
            candidate_indices = (0..self.edges.len()).collect();
        }

        let mut seen = HashSet::new();
        let mut matched: Vec<&RustEdge> = Vec::new();
        for e_idx in candidate_indices {
            if !seen.insert(e_idx) {
                continue;
            }
            if let Some(Some(e)) = self.edges.get(e_idx) {
                if let Some(sid) = source_id {
                    if e.source_id != sid {
                        continue;
                    }
                }
                if let Some(tid) = target_id {
                    if e.target_id != tid {
                        continue;
                    }
                }
                if let Some(ref ru) = rel_upper {
                    if e.relation.to_uppercase() != *ru {
                        continue;
                    }
                }
                if self.edge_visible(e, ctx, &lineage) {
                    matched.push(e);
                }
            }
        }
        matched.sort_by(|a, b| b.recorded_at.cmp(&a.recorded_at));
        matched.into_iter().take(limit).cloned().collect()
    }

    // ------------------------------------------------------------------
    // Search (BM25 FTS + SIMD Vector Cosine)
    // ------------------------------------------------------------------

    pub fn search_nodes_fts(&self, query: &str, ctx: &QueryCtx, limit: usize) -> Vec<RustNode> {
        let tokens = tokenize(query);
        if tokens.is_empty() {
            return Vec::new();
        }
        let lineage = self.get_branch_lineage(&ctx.branch_id);
        let total_docs = (self.node_idx.len().max(1)) as f32;
        let mut scores: HashMap<usize, f32> = HashMap::new();

        for tok in &tokens {
            if let Some(postings) = self.node_fts.get(tok) {
                let idf = ((total_docs + 1.0) / (postings.len() as f32 + 1.0)).ln() + 1.0;
                for &idx in postings {
                    *scores.entry(idx).or_insert(0.0) += idf;
                }
            }
        }

        let mut scored: Vec<(usize, f32)> = scores
            .into_iter()
            .filter(|(idx, _)| {
                self.nodes
                    .get(*idx)
                    .and_then(|n| n.as_ref())
                    .map_or(false, |n| self.node_visible(n, ctx, &lineage))
            })
            .collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        scored
            .into_iter()
            .take(limit)
            .filter_map(|(idx, _)| self.nodes[idx].clone())
            .collect()
    }

    pub fn search_edges_fts(&self, query: &str, ctx: &QueryCtx, limit: usize) -> Vec<RustEdge> {
        let tokens = tokenize(query);
        if tokens.is_empty() {
            return Vec::new();
        }
        let lineage = self.get_branch_lineage(&ctx.branch_id);
        let total_docs = (self.edge_idx.len().max(1)) as f32;
        let mut scores: HashMap<usize, f32> = HashMap::new();

        for tok in &tokens {
            if let Some(postings) = self.edge_fts.get(tok) {
                let idf = ((total_docs + 1.0) / (postings.len() as f32 + 1.0)).ln() + 1.0;
                for &idx in postings {
                    *scores.entry(idx).or_insert(0.0) += idf;
                }
            }
        }

        let mut scored: Vec<(usize, f32)> = scores
            .into_iter()
            .filter(|(idx, _)| {
                self.edges
                    .get(*idx)
                    .and_then(|e| e.as_ref())
                    .map_or(false, |e| self.edge_visible(e, ctx, &lineage))
            })
            .collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        scored
            .into_iter()
            .take(limit)
            .filter_map(|(idx, _)| self.edges[idx].clone())
            .collect()
    }

    pub fn search_nodes_vector(
        &self,
        query_vec: &[f32],
        ctx: &QueryCtx,
        limit: usize,
        node_type: Option<&str>,
    ) -> Vec<(RustNode, f32)> {
        let lineage = self.get_branch_lineage(&ctx.branch_id);
        let mut scored: Vec<(usize, f32)> = Vec::new();
        for (idx, n_opt) in self.nodes.iter().enumerate() {
            if let Some(n) = n_opt {
                if let Some(nt) = node_type {
                    if n.node_type != nt {
                        continue;
                    }
                }
                if !self.node_visible(n, ctx, &lineage) {
                    continue;
                }
                if let Some(ref emb) = n.embedding {
                    let sim = cosine_f32(query_vec, emb);
                    if sim > 0.0 {
                        scored.push((idx, sim));
                    }
                }
            }
        }
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored
            .into_iter()
            .take(limit)
            .filter_map(|(idx, sim)| self.nodes[idx].clone().map(|n| (n, sim)))
            .collect()
    }

    // ------------------------------------------------------------------
    // Pure-Rust Graph Traversal & Shortest Path (Zero N+1 Overhead!)
    // ------------------------------------------------------------------

    pub fn expand_subgraph(
        &self,
        seed_node_ids: &[String],
        ctx: &QueryCtx,
        max_hops: usize,
        relation: Option<&str>,
        max_nodes: usize,
    ) -> (Vec<RustNode>, Vec<RustEdge>) {
        let lineage = self.get_branch_lineage(&ctx.branch_id);
        let rel_upper = relation.map(|r| r.to_uppercase());

        let mut visited_nodes: HashMap<usize, bool> = HashMap::new();
        let mut visited_edges: HashSet<usize> = HashSet::new();
        let mut frontier: VecDeque<(usize, usize)> = VecDeque::new();

        for sid in seed_node_ids {
            if let Some(&n_idx) = self.node_idx.get(sid) {
                if let Some(Some(n)) = self.nodes.get(n_idx) {
                    if self.node_visible(n, ctx, &lineage) && visited_nodes.insert(n_idx, true).is_none() {
                        frontier.push_back((n_idx, 0));
                    }
                }
            }
        }

        while let Some((curr_idx, depth)) = frontier.pop_front() {
            if depth >= max_hops || visited_nodes.len() >= max_nodes {
                continue;
            }
            let curr_id = match self.nodes[curr_idx].as_ref() {
                Some(n) => n.id.as_str(),
                None => continue,
            };

            let adj_iter = self
                .out_adj
                .get(&curr_idx)
                .into_iter()
                .flatten()
                .chain(self.in_adj.get(&curr_idx).into_iter().flatten());

            for &e_idx in adj_iter {
                let edge = match self.edges.get(e_idx).and_then(|e| e.as_ref()) {
                    Some(e) => e,
                    None => continue,
                };
                if let Some(ref ru) = rel_upper {
                    if edge.relation.to_uppercase() != *ru {
                        continue;
                    }
                }
                if !self.edge_visible(edge, ctx, &lineage) {
                    continue;
                }
                let neighbor_id = if edge.source_id == curr_id {
                    edge.target_id.as_str()
                } else {
                    edge.source_id.as_str()
                };
                let neighbor_idx = match self.node_idx.get(neighbor_id) {
                    Some(&ni) => ni,
                    None => continue,
                };
                let neighbor_vis = self
                    .nodes
                    .get(neighbor_idx)
                    .and_then(|n| n.as_ref())
                    .map_or(false, |n| self.node_visible(n, ctx, &lineage));
                if !neighbor_vis {
                    continue;
                }
                visited_edges.insert(e_idx);
                if !visited_nodes.contains_key(&neighbor_idx) && visited_nodes.len() < max_nodes {
                    visited_nodes.insert(neighbor_idx, true);
                    frontier.push_back((neighbor_idx, depth + 1));
                }
            }
        }

        let out_nodes: Vec<RustNode> = visited_nodes
            .keys()
            .filter_map(|&idx| self.nodes[idx].clone())
            .collect();
        let out_edges: Vec<RustEdge> = visited_edges
            .into_iter()
            .filter_map(|idx| self.edges[idx].clone())
            .collect();
        (out_nodes, out_edges)
    }

    pub fn shortest_path(
        &self,
        start_id: &str,
        end_id: &str,
        ctx: &QueryCtx,
        max_hops: usize,
    ) -> (Vec<RustNode>, Vec<RustEdge>) {
        let lineage = self.get_branch_lineage(&ctx.branch_id);
        let start_idx = match self.node_idx.get(start_id) {
            Some(&i) => i,
            None => return (Vec::new(), Vec::new()),
        };
        let end_idx = match self.node_idx.get(end_id) {
            Some(&i) => i,
            None => return (Vec::new(), Vec::new()),
        };

        if start_idx == end_idx {
            let n = self.nodes[start_idx].clone().into_iter().collect();
            return (n, Vec::new());
        }

        let mut queue: VecDeque<(usize, usize)> = VecDeque::new();
        let mut seen: HashSet<usize> = HashSet::new();
        let mut parent: HashMap<usize, (usize, usize)> = HashMap::new(); // child -> (parent_node, edge_idx)

        seen.insert(start_idx);
        queue.push_back((start_idx, 0));

        let mut found = false;
        'bfs: while let Some((curr_idx, depth)) = queue.pop_front() {
            if depth >= max_hops {
                continue;
            }
            let curr_id = match self.nodes[curr_idx].as_ref() {
                Some(n) => n.id.as_str(),
                None => continue,
            };

            let adj_iter = self
                .out_adj
                .get(&curr_idx)
                .into_iter()
                .flatten()
                .chain(self.in_adj.get(&curr_idx).into_iter().flatten());

            for &e_idx in adj_iter {
                let edge = match self.edges.get(e_idx).and_then(|e| e.as_ref()) {
                    Some(e) => e,
                    None => continue,
                };
                if !self.edge_visible(edge, ctx, &lineage) {
                    continue;
                }
                let neighbor_id = if edge.source_id == curr_id {
                    edge.target_id.as_str()
                } else {
                    edge.source_id.as_str()
                };
                let nxt_idx = match self.node_idx.get(neighbor_id) {
                    Some(&ni) => ni,
                    None => continue,
                };
                if seen.contains(&nxt_idx) {
                    continue;
                }
                let visible = self
                    .nodes
                    .get(nxt_idx)
                    .and_then(|n| n.as_ref())
                    .map_or(false, |n| self.node_visible(n, ctx, &lineage));
                if !visible {
                    continue;
                }
                seen.insert(nxt_idx);
                parent.insert(nxt_idx, (curr_idx, e_idx));
                if nxt_idx == end_idx {
                    found = true;
                    break 'bfs;
                }
                queue.push_back((nxt_idx, depth + 1));
            }
        }

        if !found {
            return (Vec::new(), Vec::new());
        }

        let mut node_indices = vec![end_idx];
        let mut edge_indices = Vec::new();
        let mut cur = end_idx;
        while cur != start_idx {
            let (p_node, e_idx) = parent[&cur];
            edge_indices.push(e_idx);
            node_indices.push(p_node);
            cur = p_node;
        }
        node_indices.reverse();
        edge_indices.reverse();

        let out_nodes = node_indices
            .into_iter()
            .filter_map(|i| self.nodes[i].clone())
            .collect();
        let out_edges = edge_indices
            .into_iter()
            .filter_map(|i| self.edges[i].clone())
            .collect();
        (out_nodes, out_edges)
    }

    pub fn stats(&self, ctx: Option<&QueryCtx>) -> serde_json::Value {
        if let Some(c) = ctx {
            let nodes = self.list_nodes(c, None, 100_000).len();
            let edges = self.get_edges(c, None, None, None, None, 100_000).len();
            serde_json::json!({
                "nodes": nodes,
                "edges": edges,
                "branch": c.branch_id,
                "namespaces": c.namespaces,
                "engine": "rust"
            })
        } else {
            serde_json::json!({
                "nodes": self.node_idx.len(),
                "edges": self.edge_idx.len(),
                "branches": self.branches.len(),
                "engine": "rust"
            })
        }
    }
}
