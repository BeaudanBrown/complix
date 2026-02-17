use crate::errors::ComplixError;
use crate::types::Chunk;
use petgraph::algo::toposort;
use petgraph::graph::{DiGraph, NodeIndex};
use std::collections::HashMap;

/// BuildGraph is a thin wrapper around a directed acyclic graph (DAG) constructed
/// from a collection of `Chunk`s. Nodes are chunk identifiers (String); edges point
/// from a dependency -> dependent so that a topological sort gives a valid build order.
pub struct BuildGraph {
    graph: DiGraph<String, ()>,
    index_map: HashMap<String, NodeIndex>,
}

impl BuildGraph {
    /// Construct a BuildGraph from a slice of chunks.
    ///
    /// The caller must provide two closures:
    /// - `id_fn` maps a &Chunk to an owned String identifier (must be unique per chunk).
    /// - `deps_fn` maps a &Chunk to a Vec<String> of identifiers it depends on.
    ///
    /// Returns an error if there are duplicate chunk ids, if a chunk depends on an
    /// unknown id, or if a cycle is present in the constructed graph.
    pub fn from_chunks<F, G>(
        chunks: &[Chunk],
        id_fn: F,
        deps_fn: G,
    ) -> Result<Self, ComplixError>
    where
        F: Fn(&Chunk) -> String,
        G: Fn(&Chunk) -> Vec<String>,
    {
        // First, collect node ids and ensure uniqueness.
        let mut index_map: HashMap<String, NodeIndex> = HashMap::new();
        let mut graph = DiGraph::<String, ()>::new();

        for chunk in chunks {
            let id = id_fn(chunk);
            if index_map.contains_key(&id) {
                return Err(format!("duplicate chunk id found: {}", id).into());
            }
            let idx = graph.add_node(id.clone());
            index_map.insert(id, idx);
        }

        // Add edges according to dependencies.
        for chunk in chunks {
            let node_id = id_fn(chunk);
            let &node_idx = index_map
                .get(&node_id)
                .expect("node must exist after insertion");

            for dep in deps_fn(chunk) {
                match index_map.get(&dep) {
                    Some(&dep_idx) => {
                        // edge: dep -> node (so dep comes before node in topo order)
                        graph.add_edge(dep_idx, node_idx, ());
                    }
                    None => {
                        return Err(format!(
                            "missing dependency: chunk '{}' depends on unknown '{}'",
                            node_id, dep
                        )
                        .into());
                    }
                }
            }
        }

        // Detect cycles by attempting a topological sort.
        if let Err(cycle_error) = toposort(&graph, None) {
            // petgraph provides the node index involved in a cycle; produce a readable message.
            let node = cycle_error.node_id();
            let name = graph
                .node_weight(node)
                .cloned()
                .unwrap_or_else(|| format!("node({:?})", node.index()));
            return Err(format!("cycle detected involving node '{}'", name).into());
        }

        Ok(BuildGraph { graph, index_map })
    }

    /// Return a topological order of node ids (dependencies before dependents).
    ///
    /// If the graph contains a cycle this returns an error.
    pub fn topo_order(&self) -> Result<Vec<String>, ComplixError> {
        let order = toposort(&self.graph, None).map_err(|cycle_error| {
            let node = cycle_error.node_id();
            let name = self
                .graph
                .node_weight(node)
                .cloned()
                .unwrap_or_else(|| format!("node({:?})", node.index()));
            format!("cycle detected involving node '{}'", name)
        })?;

        let mut result = Vec::with_capacity(order.len());
        for idx in order {
            if let Some(name) = self.graph.node_weight(idx) {
                result.push(name.clone());
            } else {
                result.push(format!("node({:?})", idx.index()));
            }
        }
        Ok(result)
    }

    /// Compute depth/level for every node. Depth is defined as the length of the longest
    /// path from any root (node with no incoming edges) to the node. Roots have depth 0.
    ///
    /// Returns a map from node id -> depth.
    pub fn compute_depths(&self) -> Result<HashMap<String, usize>, ComplixError> {
        // Start from topological order so we can propagate depths easily.
        let topo = toposort(&self.graph, None).map_err(|cycle_error| {
            let node = cycle_error.node_id();
            let name = self
                .graph
                .node_weight(node)
                .cloned()
                .unwrap_or_else(|| format!("node({:?})", node.index()));
            format!("cycle detected involving node '{}'", name)
        })?;

        // Map NodeIndex -> depth
        let mut depths_idx: HashMap<NodeIndex, usize> = HashMap::new();

        for &node in &topo {
            // incoming neighbors determine current node's depth: depth = max(parent_depth + 1)
            let mut max_parent_depth = None;
            for neighbor_edge in self.graph.edges_directed(node, petgraph::Incoming) {
                let parent = neighbor_edge.source();
                let pd = *depths_idx.get(&parent).unwrap_or(&0);
                match max_parent_depth {
                    Some(current) => {
                        if pd + 1 > current {
                            max_parent_depth = Some(pd + 1);
                        }
                    }
                    None => {
                        max_parent_depth = Some(pd + 1);
                    }
                }
            }
            let depth = max_parent_depth.unwrap_or(0);
            depths_idx.insert(node, depth);
        }

        // Convert to HashMap<String, usize>
        let mut result: HashMap<String, usize> = HashMap::new();
        for (node_idx, depth) in depths_idx {
            if let Some(name) = self.graph.node_weight(node_idx) {
                result.insert(name.clone(), depth);
            } else {
                result.insert(format!("node({:?})", node_idx.index()), depth);
            }
        }

        Ok(result)
    }

    /// Validate the graph for common problems: duplicate ids (handled at construction),
    /// missing dependencies (handled at construction), and cycles. This is mainly a convenience
    /// wrapper that re-checks for cycles.
    pub fn validate(&self) -> Result<(), ComplixError> {
        toposort(&self.graph, None).map(|_| ()).map_err(|cycle_error| {
            let node = cycle_error.node_id();
            let name = self
                .graph
                .node_weight(node)
                .cloned()
                .unwrap_or_else(|| format!("node({:?})", node.index()));
            format!("cycle detected involving node '{}'", name)
        })
    }
}