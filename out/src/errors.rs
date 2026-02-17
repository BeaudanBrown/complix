// Typed error definitions for Complix using thiserror

use std::path::PathBuf;

/// All error types that can occur within the Complix build system.
#[derive(Debug, thiserror::Error)]
pub enum ComplixError {
    /// Malformed .cplx file (bad syntax, unparseable info string, etc.)
    #[error("parse error in {file}: {message}")]
    ParseError { file: PathBuf, message: String },

    /// Two chunks across different files share the same ID.
    #[error("duplicate chunk ID '{id}' found in '{file1}' and '{file2}'")]
    DuplicateChunkId {
        id: String,
        file1: String,
        file2: String,
    },

    /// A required attribute is missing from a chunk's info string.
    #[error("chunk '{chunk_id}' is missing required attribute '{attribute}'")]
    MissingAttribute { chunk_id: String, attribute: String },

    /// A cycle was detected in the dependency graph.
    #[error("dependency cycle detected involving chunk '{chunk_id}'")]
    GraphCycle { chunk_id: String },

    /// A chunk references a dependency ID that doesn't exist.
    #[error("chunk '{from}' references non-existent chunk '{to}'")]
    DanglingReference { from: String, to: String },

    /// The LLM API returned an error.
    #[error("LLM API error (HTTP {status}): {body}")]
    LlmError { status: u16, body: String },

    /// Error reading or writing the build store cache.
    #[error("store error: {message}")]
    StoreError { message: String },

    /// Filesystem I/O error (propagated from std::io::Error).
    #[error(transparent)]
    IoError(#[from] std::io::Error),
}
