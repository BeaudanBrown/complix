// Core data types for Complix: Chunk, ChunkKind, ChunkConfig, NodeState, BuildStore, ProjectConfig

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;

/// The kind of a chunk: either hand-written code or a prompt for an LLM.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChunkKind {
    Literal,
    Prompt,
}

/// Per-chunk configuration that can override project defaults.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ChunkConfig {
    /// LLM model override (e.g., "gpt-4o").
    pub model: Option<String>,
    /// Temperature override (0.0-2.0).
    pub temperature: Option<f32>,
}

/// A discrete unit of content extracted from a .cplx file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Chunk {
    /// Globally unique identifier for this chunk.
    pub id: String,
    /// Whether this is a literal or prompt chunk.
    pub kind: ChunkKind,
    /// Optional output file path relative to `out/`.
    pub target: Option<PathBuf>,
    /// The raw template content (may contain chunk reference placeholders).
    pub raw_template: String,
    /// Per-chunk config overrides.
    pub config: ChunkConfig,
    /// IDs of chunks this chunk depends on (extracted from template references).
    pub dependencies: Vec<String>,
}

/// Cached state for a single node from a previous build.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeState {
    /// SHA-256 hash of the node's inputs (template + config + upstream hashes).
    pub input_hash: String,
    /// The resolved/generated output content.
    pub output_content: String,
    /// Timestamp of last successful execution.
    pub last_updated: DateTime<Utc>,
}

/// Persistent build cache mapping chunk IDs to their cached state.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BuildStore {
    /// Map of chunk ID -> cached node state.
    pub nodes: HashMap<String, NodeState>,
}

impl BuildStore {
    /// Create a new empty store.
    pub fn new() -> Self {
        Self {
            nodes: HashMap::new(),
        }
    }

    /// Get the cached state for a chunk by ID.
    pub fn get(&self, id: &str) -> Option<&NodeState> {
        self.nodes.get(id)
    }

    /// Set (insert or update) the cached state for a chunk.
    pub fn set(&mut self, id: String, state: NodeState) {
        self.nodes.insert(id, state);
    }
}

/// Global project configuration assembled from CLI args and environment variables.
#[derive(Debug, Clone)]
pub struct ProjectConfig {
    /// Bearer token for the LLM API.
    pub api_key: String,
    /// Base URL for the LLM API (e.g., "http://localhost:4000").
    pub api_base: String,
    /// Default model name (e.g., "gpt-4o").
    pub default_model: String,
    /// Default temperature for LLM calls.
    pub default_temperature: f32,
    /// Path to the specs directory.
    pub specs_dir: PathBuf,
    /// Path to the output directory.
    pub out_dir: PathBuf,
    /// Path to the cache directory (.complix/).
    pub cache_dir: PathBuf,
}
