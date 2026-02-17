use crate::errors::ComplixError;
use crate::types::{BuildStore, Chunk, ChunkKind};
use petgraph::graph::{DiGraph, NodeIndex};
use petgraph::Direction;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::path::Path;

/// Compute the SHA-256 hex digest of the provided bytes.
pub fn sha256_bytes(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    let result = hasher.finalize();
    // Convert to lowercase hex
    result.iter().map(|b| format!("{:02x}", b)).collect::<String>()
}

/// Compute the SHA-256 hex digest of the file at `path`.
/// Returns a ComplixError if reading the file fails (converted via From).
pub fn sha256_file(path: &Path) -> Result<String, ComplixError> {
    let bytes = std::fs::read(path).map_err(|e| e.into())?;
    Ok(sha256_bytes(&bytes))
}

/// Load a simple tab-separated key/value store from `path`.
/// Format: each non-empty line is "key<TAB>value\n".
/// Returns a map of key -> value. IO and string errors are converted into ComplixError.
pub fn load_store(path: &Path) -> Result<HashMap<String, String>, ComplixError> {
    let s = std::fs::read_to_string(path).map_err(|e| e.into())?;
    let mut map = HashMap::new();
    for (i, line) in s.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(tab_idx) = line.find('\t') {
            let key = line[..tab_idx].to_string();
            let val = line[tab_idx + 1..].to_string();
            map.insert(key, val);
        } else {
            // If a line doesn't contain a tab, skip it (lenient).
            // Could also treat as error, but keep tolerant format.
            let _ = i; // explicit use to avoid unused-variable warnings in some configurations
            continue;
        }
    }
    Ok(map)
}

/// Save a simple tab-separated key/value store to `path`.
/// Overwrites the file if it exists. IO errors are converted into ComplixError.
pub fn save_store(path: &Path, map: &HashMap<String, String>) -> Result<(), ComplixError> {
    let mut out = String::with_capacity(map.len() * 64);
    for (k, v) in map {
        out.push_str(k);
        out.push('\t');
        out.push_str(v);
        out.push('\n');
    }
    std::fs::write(path, out).map_err(|e| e.into())
}

/// Detect dirty nodes in `graph`.
///
/// - `get_id` should return a stable string identifier for a chunk (used to look up stored hash).
/// - `compute_hash` should compute the current hash for the given chunk (may perform IO).
/// - `stored` is a mapping of chunk-id -> stored hash (the persisted build/store state).
///
/// The function returns the set of NodeIndex values that are considered dirty:
/// a node is dirty if its current hash differs from the stored hash or there is no stored hash,
/// and any node that (transitively) depends on a dirty node is also marked dirty.
///
/// Note: this function does not mutate the graph or the stored map; it only computes the set
/// of nodes that need rebuilding.
pub fn detect_dirty<FId, FHash>(
    graph: &DiGraph<Chunk, ()>,
    stored: &HashMap<String, String>,
    get_id: FId,
    compute_hash: FHash,
) -> Result<HashSet<NodeIndex>, ComplixError>
where
    FId: Fn(&Chunk) -> String,
    FHash: Fn(&Chunk) -> Result<String, ComplixError>,
{
    let mut direct_dirty = Vec::new();
    // First pass: compute current hashes and compare against stored map.
    for node_idx in graph.node_indices() {
        if let Some(chunk) = graph.node_weight(node_idx) {
            let id = get_id(chunk);
            let current_hash = compute_hash(chunk)?;
            let stored_hash = stored.get(&id);
            if stored_hash.map_or(true, |h| h != &current_hash) {
                direct_dirty.push(node_idx);
            }
        }
    }

    // Propagate: any node that depends on a dirty node (i.e., has an edge incoming from that dirty)
    // should also be marked dirty. We'll walk upwards (incoming edges).
    let mut result = HashSet::new();
    let mut stack = direct_dirty;
    while let Some(n) = stack.pop() {
        if !result.insert(n) {
            continue; // already visited
        }
        // For each parent (incoming edge), mark parent dirty too
        for neighbor in graph.neighbors_directed(n, Direction::Incoming) {
            if !result.contains(&neighbor) {
                stack.push(neighbor);
            }
        }
    }

    Ok(result)
}

/// Helper that returns the Rust type name for ChunkKind.
/// This exists to make use of the imported ChunkKind type without requiring knowledge
/// of its variants in this module.
pub fn chunk_kind_type_name() -> &'static str {
    std::any::type_name::<ChunkKind>()
}

/// Helper that returns the Rust type name for BuildStore.
/// This exists so the BuildStore import is referenced meaningfully.
pub fn build_store_type_name() -> &'static str {
    std::any::type_name::<BuildStore>()
}