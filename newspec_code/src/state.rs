// SHA-256 hashing, dirty node detection, and store persistence

use crate::errors::ComplixError;
use crate::types::{BuildStore, Chunk, ChunkKind};
use petgraph::graph::{DiGraph, NodeIndex};
use petgraph::Direction;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::path::Path;

// ---------------------------------------------------------------------------
// 4.1 — SHA-256 hashing for nodes
// ---------------------------------------------------------------------------

/// Compute a SHA-256 hash for every node in the graph using a Merkle-tree approach.
///
/// Each node's hash is:
///   `SHA-256(raw_template + model_config_if_prompt + sorted_dependency_hashes)`
///
/// Nodes must be processed in topological order so that all upstream hashes are
/// available when computing a node's hash.
///
/// Returns a map of chunk_id -> hex-encoded SHA-256 hash.
pub fn compute_node_hashes(
    graph: &DiGraph<Chunk, ()>,
    topo_order: &[NodeIndex],
) -> HashMap<String, String> {
    let mut hashes: HashMap<String, String> = HashMap::new();

    for &node_idx in topo_order {
        let chunk = &graph[node_idx];
        let mut hasher = Sha256::new();

        // Feed the raw template content.
        hasher.update(chunk.raw_template.as_bytes());

        // For prompt chunks, include model configuration in the hash.
        if chunk.kind == ChunkKind::Prompt {
            let model = chunk.config.model.as_deref().unwrap_or("");
            let temp = chunk
                .config
                .temperature
                .map(|t| t.to_string())
                .unwrap_or_default();
            hasher.update(b"|model:");
            hasher.update(model.as_bytes());
            hasher.update(b"|temp:");
            hasher.update(temp.as_bytes());
        }

        // Collect and sort upstream dependency hashes (Merkle-tree propagation).
        let mut dep_hashes: Vec<&str> = graph
            .neighbors_directed(node_idx, Direction::Incoming)
            .map(|pred| {
                let pred_id = &graph[pred].id;
                hashes
                    .get(pred_id.as_str())
                    .expect("predecessor must be hashed before dependent in topo order")
                    .as_str()
            })
            .collect();
        dep_hashes.sort();

        for dep_hash in &dep_hashes {
            hasher.update(b"|dep:");
            hasher.update(dep_hash.as_bytes());
        }

        let hash_bytes = hasher.finalize();
        let hex_hash = format!("{:x}", hash_bytes);
        hashes.insert(chunk.id.clone(), hex_hash);
    }

    hashes
}

// ---------------------------------------------------------------------------
// 4.2 — Dirty node detection
// ---------------------------------------------------------------------------

/// Determine which nodes need to be (re-)executed.
///
/// A node is "dirty" if:
/// - `force` is true (rebuild everything), OR
/// - Its current hash differs from the stored hash, OR
/// - It has no entry in the store (first build for this node), OR
/// - Any of its predecessors is dirty (cascade).
///
/// Nodes are processed in topological order to correctly propagate dirtiness
/// downstream.
///
/// Returns a set of node indices that need execution.
pub fn find_dirty_nodes(
    graph: &DiGraph<Chunk, ()>,
    topo_order: &[NodeIndex],
    current_hashes: &HashMap<String, String>,
    store: &BuildStore,
    force: bool,
) -> HashSet<NodeIndex> {
    if force {
        return topo_order.iter().copied().collect();
    }

    let mut dirty: HashSet<NodeIndex> = HashSet::new();

    for &node_idx in topo_order {
        let chunk = &graph[node_idx];
        let chunk_id = &chunk.id;

        // Check if any predecessor is dirty (cascade).
        let parent_dirty = graph
            .neighbors_directed(node_idx, Direction::Incoming)
            .any(|pred| dirty.contains(&pred));

        if parent_dirty {
            dirty.insert(node_idx);
            continue;
        }

        // Compare current hash vs stored hash.
        let current_hash = current_hashes
            .get(chunk_id.as_str())
            .expect("all nodes must have a computed hash");

        let is_dirty = match store.get(chunk_id) {
            Some(node_state) => node_state.input_hash != *current_hash,
            None => true, // No cached state -> must execute.
        };

        if is_dirty {
            dirty.insert(node_idx);
        }
    }

    dirty
}

// ---------------------------------------------------------------------------
// 4.3 — Store persistence
// ---------------------------------------------------------------------------

impl BuildStore {
    /// Load a build store from `{cache_dir}/store.json`.
    ///
    /// If the file does not exist, returns an empty store.
    /// If the file is corrupted (invalid JSON), logs a warning and returns an
    /// empty store to trigger a full rebuild.
    pub fn load(cache_dir: &Path) -> Result<BuildStore, ComplixError> {
        let store_path = cache_dir.join("store.json");

        if !store_path.exists() {
            tracing::debug!("no store file at {}, starting fresh", store_path.display());
            return Ok(BuildStore::new());
        }

        let content = std::fs::read_to_string(&store_path).map_err(|e| {
            ComplixError::StoreError {
                message: format!("failed to read {}: {e}", store_path.display()),
            }
        })?;

        match serde_json::from_str::<BuildStore>(&content) {
            Ok(store) => {
                tracing::debug!(
                    "loaded store with {} entries from {}",
                    store.nodes.len(),
                    store_path.display()
                );
                Ok(store)
            }
            Err(e) => {
                tracing::warn!(
                    "store file {} is corrupted ({e}), treating as empty (full rebuild)",
                    store_path.display()
                );
                Ok(BuildStore::new())
            }
        }
    }

    /// Persist the build store to `{cache_dir}/store.json`.
    ///
    /// Creates the cache directory if it does not exist.
    pub fn save(&self, cache_dir: &Path) -> Result<(), ComplixError> {
        // Ensure the cache directory exists.
        std::fs::create_dir_all(cache_dir).map_err(|e| ComplixError::StoreError {
            message: format!(
                "failed to create cache directory {}: {e}",
                cache_dir.display()
            ),
        })?;

        let store_path = cache_dir.join("store.json");
        let content = serde_json::to_string_pretty(self).map_err(|e| {
            ComplixError::StoreError {
                message: format!("failed to serialize store: {e}"),
            }
        })?;

        std::fs::write(&store_path, content).map_err(|e| ComplixError::StoreError {
            message: format!("failed to write {}: {e}", store_path.display()),
        })?;

        tracing::debug!(
            "saved store with {} entries to {}",
            self.nodes.len(),
            store_path.display()
        );

        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{build_graph, validate_graph};
    use crate::types::{ChunkConfig, ChunkKind, NodeState};
    use chrono::Utc;

    /// Helper: create a minimal Chunk with the given id, kind, and dependencies.
    fn make_chunk(id: &str, kind: ChunkKind, deps: &[&str]) -> Chunk {
        Chunk {
            id: id.to_string(),
            kind,
            target: None,
            raw_template: format!("content of {id}"),
            config: ChunkConfig::default(),
            dependencies: deps.iter().map(|s| s.to_string()).collect(),
        }
    }

    /// Helper: create a literal chunk.
    fn literal(id: &str, deps: &[&str]) -> Chunk {
        make_chunk(id, ChunkKind::Literal, deps)
    }

    /// Helper: create a prompt chunk with optional model/temp config.
    fn prompt(id: &str, deps: &[&str], model: Option<&str>, temp: Option<f32>) -> Chunk {
        let mut c = make_chunk(id, ChunkKind::Prompt, deps);
        c.config.model = model.map(String::from);
        c.config.temperature = temp;
        c
    }

    /// Helper: build graph, validate, and compute hashes in one step.
    fn build_and_hash(
        chunks: Vec<Chunk>,
    ) -> (
        DiGraph<Chunk, ()>,
        HashMap<String, NodeIndex>,
        Vec<NodeIndex>,
        HashMap<String, String>,
    ) {
        let (graph, id_map) = build_graph(chunks).unwrap();
        let topo = validate_graph(&graph).unwrap();
        let hashes = compute_node_hashes(&graph, &topo);
        (graph, id_map, topo, hashes)
    }

    // --- 4.1 tests: compute_node_hashes ---

    #[test]
    fn test_hash_determinism() {
        // Same input should always produce the same hash.
        let chunks1 = vec![literal("a", &[])];
        let chunks2 = vec![literal("a", &[])];
        let (_, _, _, hashes1) = build_and_hash(chunks1);
        let (_, _, _, hashes2) = build_and_hash(chunks2);
        assert_eq!(hashes1["a"], hashes2["a"]);
    }

    #[test]
    fn test_hash_changes_with_content() {
        // Different content -> different hash.
        let mut c1 = literal("a", &[]);
        c1.raw_template = "version 1".to_string();
        let mut c2 = literal("a", &[]);
        c2.raw_template = "version 2".to_string();

        let (g1, _, t1, h1) = {
            let (g, _m, t, h) = build_and_hash(vec![c1]);
            (g, _m, t, h)
        };
        let (g2, _, t2, h2) = {
            let (g, _m, t, h) = build_and_hash(vec![c2]);
            (g, _m, t, h)
        };

        let _ = (g1, t1, g2, t2); // suppress unused warnings
        assert_ne!(h1["a"], h2["a"]);
    }

    #[test]
    fn test_hash_propagates_downstream() {
        // If upstream content changes, downstream hash should also change.
        let mut a1 = literal("a", &[]);
        a1.raw_template = "v1".to_string();
        let b1 = literal("b", &["a"]);

        let mut a2 = literal("a", &[]);
        a2.raw_template = "v2".to_string();
        let b2 = literal("b", &["a"]);

        let (_, _, _, hashes1) = build_and_hash(vec![a1, b1]);
        let (_, _, _, hashes2) = build_and_hash(vec![a2, b2]);

        // a changed -> b's hash should also differ (Merkle propagation).
        assert_ne!(hashes1["a"], hashes2["a"]);
        assert_ne!(hashes1["b"], hashes2["b"]);
    }

    #[test]
    fn test_prompt_hash_includes_model_config() {
        // Same template but different model -> different hash.
        let p1 = prompt("x", &[], Some("gpt-4o"), Some(0.2));
        let p2 = prompt("x", &[], Some("gpt-3.5-turbo"), Some(0.2));

        let (_, _, _, h1) = build_and_hash(vec![p1]);
        let (_, _, _, h2) = build_and_hash(vec![p2]);
        assert_ne!(h1["x"], h2["x"]);
    }

    #[test]
    fn test_prompt_hash_includes_temperature() {
        // Same template and model but different temp -> different hash.
        let p1 = prompt("x", &[], Some("gpt-4o"), Some(0.2));
        let p2 = prompt("x", &[], Some("gpt-4o"), Some(0.8));

        let (_, _, _, h1) = build_and_hash(vec![p1]);
        let (_, _, _, h2) = build_and_hash(vec![p2]);
        assert_ne!(h1["x"], h2["x"]);
    }

    #[test]
    fn test_literal_hash_excludes_model_config() {
        // Literal chunks don't include model config, so changing it shouldn't matter.
        // (Literals don't have model config by design, but verify the hashing path.)
        let l1 = literal("a", &[]);
        let mut l2 = literal("a", &[]);
        l2.config.model = Some("gpt-4o".to_string()); // shouldn't affect literal hash

        let (_, _, _, h1) = build_and_hash(vec![l1]);
        let (_, _, _, h2) = build_and_hash(vec![l2]);
        // Literal path doesn't hash model config, so hashes should be identical.
        assert_eq!(h1["a"], h2["a"]);
    }

    #[test]
    fn test_hash_diamond_graph() {
        // A -> B, A -> C, B -> D, C -> D
        // All hashes should be deterministic and D should depend on both B and C.
        let chunks = vec![
            literal("a", &[]),
            literal("b", &["a"]),
            literal("c", &["a"]),
            literal("d", &["b", "c"]),
        ];
        let (_, _, _, hashes) = build_and_hash(chunks);
        assert_eq!(hashes.len(), 4);

        // All hashes should be valid hex strings of length 64 (SHA-256).
        for (_id, hash) in &hashes {
            assert_eq!(hash.len(), 64);
            assert!(hash.chars().all(|c| c.is_ascii_hexdigit()));
        }
    }

    // --- 4.2 tests: find_dirty_nodes ---

    #[test]
    fn test_dirty_all_on_first_build() {
        // Empty store -> all nodes should be dirty.
        let chunks = vec![literal("a", &[]), literal("b", &["a"])];
        let (graph, _, topo, hashes) = build_and_hash(chunks);
        let store = BuildStore::new();

        let dirty = find_dirty_nodes(&graph, &topo, &hashes, &store, false);
        assert_eq!(dirty.len(), 2);
    }

    #[test]
    fn test_dirty_none_when_cached() {
        // Store has matching hashes -> nothing dirty.
        let chunks = vec![literal("a", &[]), literal("b", &["a"])];
        let (graph, id_map, topo, hashes) = build_and_hash(chunks);

        let mut store = BuildStore::new();
        store.set(
            "a".to_string(),
            NodeState {
                input_hash: hashes["a"].clone(),
                output_content: "output a".to_string(),
                last_updated: Utc::now(),
            },
        );
        store.set(
            "b".to_string(),
            NodeState {
                input_hash: hashes["b"].clone(),
                output_content: "output b".to_string(),
                last_updated: Utc::now(),
            },
        );

        let dirty = find_dirty_nodes(&graph, &topo, &hashes, &store, false);
        assert!(dirty.is_empty());
        let _ = id_map; // suppress warning
    }

    #[test]
    fn test_dirty_cascade_from_parent() {
        // If 'a' changes, 'b' (which depends on 'a') should also be dirty,
        // even if 'b's own content hasn't changed — because 'a's hash changed,
        // 'b's hash will also change (Merkle propagation).
        let chunks = vec![literal("a", &[]), literal("b", &["a"])];
        let (graph, _, topo, hashes) = build_and_hash(chunks);

        // Simulate a store where 'a' has a stale hash but 'b' is "up to date"
        // with the OLD hash.
        let mut store = BuildStore::new();
        store.set(
            "a".to_string(),
            NodeState {
                input_hash: "stale_hash".to_string(),
                output_content: "old output a".to_string(),
                last_updated: Utc::now(),
            },
        );
        store.set(
            "b".to_string(),
            NodeState {
                input_hash: hashes["b"].clone(), // even matching current hash
                output_content: "old output b".to_string(),
                last_updated: Utc::now(),
            },
        );

        let dirty = find_dirty_nodes(&graph, &topo, &hashes, &store, false);
        // 'a' is dirty because its hash changed. 'b' is dirty because its parent is dirty.
        assert_eq!(dirty.len(), 2);
    }

    #[test]
    fn test_dirty_force_mode() {
        // Force mode -> everything dirty regardless of cache.
        let chunks = vec![literal("a", &[]), literal("b", &["a"])];
        let (graph, _, topo, hashes) = build_and_hash(chunks);

        let mut store = BuildStore::new();
        // Even with perfect cache:
        store.set(
            "a".to_string(),
            NodeState {
                input_hash: hashes["a"].clone(),
                output_content: "output a".to_string(),
                last_updated: Utc::now(),
            },
        );
        store.set(
            "b".to_string(),
            NodeState {
                input_hash: hashes["b"].clone(),
                output_content: "output b".to_string(),
                last_updated: Utc::now(),
            },
        );

        let dirty = find_dirty_nodes(&graph, &topo, &hashes, &store, true);
        assert_eq!(dirty.len(), 2);
    }

    #[test]
    fn test_dirty_partial_cache() {
        // 'a' is cached, 'b' is not -> only 'b' is dirty (and any downstream).
        let chunks = vec![
            literal("a", &[]),
            literal("b", &["a"]),
            literal("c", &["b"]),
        ];
        let (graph, _, topo, hashes) = build_and_hash(chunks);

        let mut store = BuildStore::new();
        store.set(
            "a".to_string(),
            NodeState {
                input_hash: hashes["a"].clone(),
                output_content: "output a".to_string(),
                last_updated: Utc::now(),
            },
        );
        // 'b' and 'c' not in store.

        let dirty = find_dirty_nodes(&graph, &topo, &hashes, &store, false);
        // 'b' missing from store -> dirty. 'c' cascades from 'b'.
        assert_eq!(dirty.len(), 2);
        // 'a' should not be dirty.
        let a_idx = topo
            .iter()
            .find(|&&idx| graph[idx].id == "a")
            .copied()
            .unwrap();
        assert!(!dirty.contains(&a_idx));
    }

    // --- 4.3 tests: store persistence ---

    #[test]
    fn test_store_save_and_load() {
        let dir = tempfile::tempdir().expect("create temp dir");

        let mut store = BuildStore::new();
        store.set(
            "chunk_a".to_string(),
            NodeState {
                input_hash: "abc123".to_string(),
                output_content: "hello world".to_string(),
                last_updated: Utc::now(),
            },
        );
        store.set(
            "chunk_b".to_string(),
            NodeState {
                input_hash: "def456".to_string(),
                output_content: "goodbye world".to_string(),
                last_updated: Utc::now(),
            },
        );

        store.save(dir.path()).unwrap();

        // Verify the file was created.
        let store_path = dir.path().join("store.json");
        assert!(store_path.exists());

        // Load it back and verify contents.
        let loaded = BuildStore::load(dir.path()).unwrap();
        assert_eq!(loaded.nodes.len(), 2);
        assert_eq!(loaded.get("chunk_a").unwrap().input_hash, "abc123");
        assert_eq!(
            loaded.get("chunk_a").unwrap().output_content,
            "hello world"
        );
        assert_eq!(loaded.get("chunk_b").unwrap().input_hash, "def456");
    }

    #[test]
    fn test_store_load_nonexistent() {
        let dir = tempfile::tempdir().expect("create temp dir");
        let store = BuildStore::load(dir.path()).unwrap();
        assert!(store.nodes.is_empty());
    }

    #[test]
    fn test_store_load_corrupted() {
        let dir = tempfile::tempdir().expect("create temp dir");
        let store_path = dir.path().join("store.json");
        std::fs::write(&store_path, "this is not valid json {{{").unwrap();

        // Should return an empty store (not an error).
        let store = BuildStore::load(dir.path()).unwrap();
        assert!(store.nodes.is_empty());
    }

    #[test]
    fn test_store_creates_cache_dir() {
        let dir = tempfile::tempdir().expect("create temp dir");
        let cache_dir = dir.path().join("nested").join(".complix");

        let store = BuildStore::new();
        store.save(&cache_dir).unwrap();

        assert!(cache_dir.join("store.json").exists());
    }

    #[test]
    fn test_store_roundtrip_preserves_timestamps() {
        let dir = tempfile::tempdir().expect("create temp dir");
        let now = Utc::now();

        let mut store = BuildStore::new();
        store.set(
            "x".to_string(),
            NodeState {
                input_hash: "hash".to_string(),
                output_content: "content".to_string(),
                last_updated: now,
            },
        );

        store.save(dir.path()).unwrap();
        let loaded = BuildStore::load(dir.path()).unwrap();

        // chrono serialization rounds to milliseconds, so check approximate equality.
        let original_ts = store.get("x").unwrap().last_updated.timestamp_millis();
        let loaded_ts = loaded.get("x").unwrap().last_updated.timestamp_millis();
        assert_eq!(original_ts, loaded_ts);
    }

    #[test]
    fn test_store_overwrite_on_save() {
        let dir = tempfile::tempdir().expect("create temp dir");

        // Save first version.
        let mut store1 = BuildStore::new();
        store1.set(
            "a".to_string(),
            NodeState {
                input_hash: "h1".to_string(),
                output_content: "v1".to_string(),
                last_updated: Utc::now(),
            },
        );
        store1.save(dir.path()).unwrap();

        // Save second version (overwrites).
        let mut store2 = BuildStore::new();
        store2.set(
            "b".to_string(),
            NodeState {
                input_hash: "h2".to_string(),
                output_content: "v2".to_string(),
                last_updated: Utc::now(),
            },
        );
        store2.save(dir.path()).unwrap();

        // Load should reflect second save only.
        let loaded = BuildStore::load(dir.path()).unwrap();
        assert_eq!(loaded.nodes.len(), 1);
        assert!(loaded.get("a").is_none());
        assert!(loaded.get("b").is_some());
    }
}
