// DAG construction, cycle detection, validation, and depth-level computation

use crate::errors::ComplixError;
use crate::types::Chunk;
use petgraph::algo::toposort;
use petgraph::graph::{DiGraph, NodeIndex};
use std::collections::HashMap;

// ---------------------------------------------------------------------------
// 3.1 — Build the dependency graph
// ---------------------------------------------------------------------------

/// Construct a directed graph from a list of chunks.
///
/// Each chunk becomes a node. For each chunk dependency `{{chunk:dep_id}}`,
/// an edge is added **from** the dependency **to** the dependent chunk
/// (i.e., dep → chunk). This means edges point in the direction of data flow:
/// a node's predecessors are the nodes whose output it consumes.
///
/// Returns the graph and a mapping from chunk ID to node index.
///
/// # Errors
/// Returns `DanglingReference` if a chunk references a dependency ID that
/// doesn't exist in the chunk set.
pub fn build_graph(
    chunks: Vec<Chunk>,
) -> Result<(DiGraph<Chunk, ()>, HashMap<String, NodeIndex>), ComplixError> {
    let mut graph = DiGraph::new();
    let mut id_to_node: HashMap<String, NodeIndex> = HashMap::new();

    // First pass: add all chunks as nodes.
    for chunk in chunks {
        let id = chunk.id.clone();
        let idx = graph.add_node(chunk);
        id_to_node.insert(id, idx);
    }

    // Second pass: add edges from dependency -> dependent.
    let mut edges_to_add: Vec<(NodeIndex, NodeIndex)> = Vec::new();

    for (chunk_id, &chunk_idx) in &id_to_node {
        let chunk = &graph[chunk_idx];
        for dep_id in &chunk.dependencies {
            let &dep_idx = id_to_node.get(dep_id).ok_or_else(|| {
                ComplixError::DanglingReference {
                    from: chunk_id.clone(),
                    to: dep_id.clone(),
                }
            })?;
            edges_to_add.push((dep_idx, chunk_idx));
        }
    }

    for (dep_idx, chunk_idx) in edges_to_add {
        graph.add_edge(dep_idx, chunk_idx, ());
    }

    Ok((graph, id_to_node))
}

// ---------------------------------------------------------------------------
// 3.2 — Validate the graph (cycle detection)
// ---------------------------------------------------------------------------

/// Validate that the dependency graph is a DAG (has no cycles).
///
/// Uses `petgraph::algo::toposort` under the hood. If a cycle is detected,
/// returns a `GraphCycle` error with the ID of one node involved in the cycle.
pub fn validate_graph(graph: &DiGraph<Chunk, ()>) -> Result<Vec<NodeIndex>, ComplixError> {
    toposort(graph, None).map_err(|cycle| {
        let node_idx = cycle.node_id();
        let chunk_id = graph[node_idx].id.clone();
        ComplixError::GraphCycle {
            chunk_id,
        }
    })
}

// ---------------------------------------------------------------------------
// 3.3 — Compute topological depth levels
// ---------------------------------------------------------------------------

/// Group nodes by topological depth for parallel execution.
///
/// A node's depth is `max(depth of all predecessors) + 1`, with root nodes
/// (no incoming edges) at depth 0. Nodes at the same depth level have no
/// dependencies on each other and can be executed concurrently.
///
/// The `topo_order` parameter should come from a successful `validate_graph` call.
///
/// Returns a `Vec<Vec<NodeIndex>>` where `result[i]` contains all nodes at depth `i`.
pub fn compute_depth_levels(
    graph: &DiGraph<Chunk, ()>,
    topo_order: &[NodeIndex],
) -> Vec<Vec<NodeIndex>> {
    use petgraph::Direction;

    // Compute depth for each node.
    let mut depth_map: HashMap<NodeIndex, usize> = HashMap::new();
    let mut max_depth: usize = 0;

    for &node in topo_order {
        // Depth = max depth of all predecessors + 1, or 0 if no predecessors.
        let predecessors = graph.neighbors_directed(node, Direction::Incoming);
        let depth = predecessors
            .map(|pred| {
                depth_map
                    .get(&pred)
                    .expect("predecessor must be processed before dependent in topo order")
                    + 1
            })
            .max()
            .unwrap_or(0);

        depth_map.insert(node, depth);
        if depth > max_depth {
            max_depth = depth;
        }
    }

    // Group by depth.
    if depth_map.is_empty() {
        return Vec::new();
    }

    let mut levels: Vec<Vec<NodeIndex>> = vec![Vec::new(); max_depth + 1];
    for &node in topo_order {
        let depth = depth_map[&node];
        levels[depth].push(node);
    }

    levels
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{ChunkConfig, ChunkKind};
    use std::path::PathBuf;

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

    /// Helper: create a literal chunk with the given id and dependencies.
    fn literal(id: &str, deps: &[&str]) -> Chunk {
        make_chunk(id, ChunkKind::Literal, deps)
    }

    /// Helper: create a prompt chunk with the given id, dependencies, and target.
    fn prompt(id: &str, deps: &[&str], target: Option<&str>) -> Chunk {
        let mut c = make_chunk(id, ChunkKind::Prompt, deps);
        c.target = target.map(PathBuf::from);
        c
    }

    // --- 3.1 tests: build_graph ---

    #[test]
    fn test_build_graph_simple_linear() {
        // A -> B -> C
        let chunks = vec![
            literal("a", &[]),
            literal("b", &["a"]),
            literal("c", &["b"]),
        ];
        let (graph, id_map) = build_graph(chunks).unwrap();
        assert_eq!(graph.node_count(), 3);
        assert_eq!(graph.edge_count(), 2);
        // Edge from a -> b
        assert!(graph.contains_edge(id_map["a"], id_map["b"]));
        // Edge from b -> c
        assert!(graph.contains_edge(id_map["b"], id_map["c"]));
    }

    #[test]
    fn test_build_graph_diamond() {
        // A -> B, A -> C, B -> D, C -> D
        let chunks = vec![
            literal("a", &[]),
            literal("b", &["a"]),
            literal("c", &["a"]),
            literal("d", &["b", "c"]),
        ];
        let (graph, id_map) = build_graph(chunks).unwrap();
        assert_eq!(graph.node_count(), 4);
        assert_eq!(graph.edge_count(), 4);
        assert!(graph.contains_edge(id_map["a"], id_map["b"]));
        assert!(graph.contains_edge(id_map["a"], id_map["c"]));
        assert!(graph.contains_edge(id_map["b"], id_map["d"]));
        assert!(graph.contains_edge(id_map["c"], id_map["d"]));
    }

    #[test]
    fn test_build_graph_no_dependencies() {
        let chunks = vec![literal("a", &[]), literal("b", &[])];
        let (graph, _) = build_graph(chunks).unwrap();
        assert_eq!(graph.node_count(), 2);
        assert_eq!(graph.edge_count(), 0);
    }

    #[test]
    fn test_build_graph_dangling_reference() {
        let chunks = vec![literal("a", &["nonexistent"])];
        let err = build_graph(chunks).unwrap_err();
        match err {
            ComplixError::DanglingReference { from, to } => {
                assert_eq!(from, "a");
                assert_eq!(to, "nonexistent");
            }
            other => panic!("expected DanglingReference, got: {other:?}"),
        }
    }

    // --- 3.2 tests: validate_graph (cycle detection) ---

    #[test]
    fn test_validate_graph_acyclic() {
        let chunks = vec![
            literal("a", &[]),
            literal("b", &["a"]),
            literal("c", &["b"]),
        ];
        let (graph, _) = build_graph(chunks).unwrap();
        let topo = validate_graph(&graph);
        assert!(topo.is_ok());
        // Topological order should have 3 nodes
        assert_eq!(topo.unwrap().len(), 3);
    }

    #[test]
    fn test_validate_graph_cycle() {
        // Manually construct a cycle: a -> b -> a
        let mut graph = DiGraph::new();
        let a = graph.add_node(literal("a", &["b"]));
        let b = graph.add_node(literal("b", &["a"]));
        graph.add_edge(a, b, ());
        graph.add_edge(b, a, ());

        let err = validate_graph(&graph).unwrap_err();
        match err {
            ComplixError::GraphCycle { chunk_id } => {
                assert!(chunk_id == "a" || chunk_id == "b");
            }
            other => panic!("expected GraphCycle, got: {other:?}"),
        }
    }

    #[test]
    fn test_validate_graph_self_loop() {
        // Node depends on itself
        let mut graph = DiGraph::new();
        let a = graph.add_node(literal("a", &["a"]));
        graph.add_edge(a, a, ());

        let err = validate_graph(&graph).unwrap_err();
        assert!(matches!(err, ComplixError::GraphCycle { .. }));
    }

    // --- 3.3 tests: compute_depth_levels ---

    #[test]
    fn test_depth_levels_linear() {
        // A -> B -> C  => depths: A=0, B=1, C=2
        let chunks = vec![
            literal("a", &[]),
            literal("b", &["a"]),
            literal("c", &["b"]),
        ];
        let (graph, id_map) = build_graph(chunks).unwrap();
        let topo = validate_graph(&graph).unwrap();
        let levels = compute_depth_levels(&graph, &topo);

        assert_eq!(levels.len(), 3);
        assert_eq!(levels[0], vec![id_map["a"]]);
        assert_eq!(levels[1], vec![id_map["b"]]);
        assert_eq!(levels[2], vec![id_map["c"]]);
    }

    #[test]
    fn test_depth_levels_diamond() {
        // A -> B, A -> C, B -> D, C -> D
        // Depths: A=0, B=1, C=1, D=2
        let chunks = vec![
            literal("a", &[]),
            literal("b", &["a"]),
            literal("c", &["a"]),
            literal("d", &["b", "c"]),
        ];
        let (graph, id_map) = build_graph(chunks).unwrap();
        let topo = validate_graph(&graph).unwrap();
        let levels = compute_depth_levels(&graph, &topo);

        assert_eq!(levels.len(), 3);
        // Level 0: just A
        assert_eq!(levels[0], vec![id_map["a"]]);
        // Level 1: B and C (order may vary)
        assert_eq!(levels[1].len(), 2);
        assert!(levels[1].contains(&id_map["b"]));
        assert!(levels[1].contains(&id_map["c"]));
        // Level 2: just D
        assert_eq!(levels[2], vec![id_map["d"]]);
    }

    #[test]
    fn test_depth_levels_independent_roots() {
        // A and B are independent roots, C depends on both
        let chunks = vec![
            literal("a", &[]),
            literal("b", &[]),
            literal("c", &["a", "b"]),
        ];
        let (graph, id_map) = build_graph(chunks).unwrap();
        let topo = validate_graph(&graph).unwrap();
        let levels = compute_depth_levels(&graph, &topo);

        assert_eq!(levels.len(), 2);
        // Level 0: A and B
        assert_eq!(levels[0].len(), 2);
        assert!(levels[0].contains(&id_map["a"]));
        assert!(levels[0].contains(&id_map["b"]));
        // Level 1: C
        assert_eq!(levels[1], vec![id_map["c"]]);
    }

    #[test]
    fn test_depth_levels_empty_graph() {
        let chunks: Vec<Chunk> = vec![];
        let (graph, _) = build_graph(chunks).unwrap();
        let topo = validate_graph(&graph).unwrap();
        let levels = compute_depth_levels(&graph, &topo);
        assert!(levels.is_empty());
    }

    #[test]
    fn test_depth_levels_single_node() {
        let chunks = vec![literal("a", &[])];
        let (graph, id_map) = build_graph(chunks).unwrap();
        let topo = validate_graph(&graph).unwrap();
        let levels = compute_depth_levels(&graph, &topo);

        assert_eq!(levels.len(), 1);
        assert_eq!(levels[0], vec![id_map["a"]]);
    }

    #[test]
    fn test_depth_levels_wide_tree() {
        // Root -> [A, B, C, D] (all at depth 1)
        let chunks = vec![
            literal("root", &[]),
            literal("a", &["root"]),
            literal("b", &["root"]),
            literal("c", &["root"]),
            literal("d", &["root"]),
        ];
        let (graph, id_map) = build_graph(chunks).unwrap();
        let topo = validate_graph(&graph).unwrap();
        let levels = compute_depth_levels(&graph, &topo);

        assert_eq!(levels.len(), 2);
        assert_eq!(levels[0], vec![id_map["root"]]);
        assert_eq!(levels[1].len(), 4);
    }

    // --- Integration test: build + validate + depth levels ---

    #[test]
    fn test_full_pipeline_with_prompt_chunks() {
        let chunks = vec![
            literal("schema", &[]),
            prompt("model_code", &["schema"], Some("src/models.rs")),
            prompt("api_code", &["model_code", "schema"], Some("src/api.rs")),
        ];
        let (graph, id_map) = build_graph(chunks).unwrap();
        let topo = validate_graph(&graph).unwrap();
        let levels = compute_depth_levels(&graph, &topo);

        // schema(0) -> model_code(1) -> api_code(2)
        // But api_code also depends on schema, so its depth is
        // max(depth(model_code), depth(schema)) + 1 = max(1, 0) + 1 = 2
        assert_eq!(levels.len(), 3);
        assert_eq!(levels[0], vec![id_map["schema"]]);
        assert_eq!(levels[1], vec![id_map["model_code"]]);
        assert_eq!(levels[2], vec![id_map["api_code"]]);
    }
}
