// Output file materialization, stale file cleanup, and clean command logic

use crate::errors::ComplixError;
use crate::types::{BuildStore, Chunk};
use petgraph::graph::DiGraph;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use walkdir::WalkDir;

// ---------------------------------------------------------------------------
// 6.1 — Output writing
// ---------------------------------------------------------------------------

/// Write all chunks with a `target` attribute to the output directory.
///
/// For each chunk in the graph that has a `target`, the resolved output content
/// is read from the build store and written to `out_dir.join(target)`. Parent
/// directories are created as needed.
///
/// Returns the set of absolute file paths that were written.
///
/// # Errors
/// Returns `StoreError` if a targeted chunk has no output in the store.
/// Returns `IoError` on filesystem failures.
pub fn write_outputs(
    graph: &DiGraph<Chunk, ()>,
    store: &BuildStore,
    out_dir: &Path,
) -> Result<HashSet<PathBuf>, ComplixError> {
    let mut written_files: HashSet<PathBuf> = HashSet::new();

    // Ensure the output directory exists.
    std::fs::create_dir_all(out_dir)?;

    for node_idx in graph.node_indices() {
        let chunk = &graph[node_idx];

        if let Some(ref target) = chunk.target {
            let full_path = out_dir.join(target);

            // Get the resolved output from the store.
            let node_state = store.get(&chunk.id).ok_or_else(|| {
                ComplixError::StoreError {
                    message: format!(
                        "chunk '{}' has target '{}' but no output in the store",
                        chunk.id,
                        target.display()
                    ),
                }
            })?;

            // Create parent directories if needed.
            if let Some(parent) = full_path.parent() {
                std::fs::create_dir_all(parent)?;
            }

            // Write the file.
            std::fs::write(&full_path, &node_state.output_content)?;
            tracing::info!("writing {}", full_path.display());

            written_files.insert(full_path);
        }
    }

    Ok(written_files)
}

// ---------------------------------------------------------------------------
// 6.2 — Stale file cleanup
// ---------------------------------------------------------------------------

/// Remove files from `out_dir` that were not generated in this build run.
///
/// Recursively walks the output directory. Any file that is NOT in the
/// `written_files` set is deleted. After deleting files, any empty directories
/// are removed (bottom-up).
///
/// # Errors
/// Returns `IoError` on filesystem failures.
pub fn clean_stale_files(
    out_dir: &Path,
    written_files: &HashSet<PathBuf>,
) -> Result<(), ComplixError> {
    if !out_dir.exists() {
        return Ok(());
    }

    // Phase 1: Collect and delete stale files.
    let mut stale_files: Vec<PathBuf> = Vec::new();

    for entry in WalkDir::new(out_dir).into_iter() {
        let entry = entry.map_err(|e| ComplixError::IoError(e.into()))?;
        let path = entry.path().to_path_buf();

        if path.is_file() && !written_files.contains(&path) {
            stale_files.push(path);
        }
    }

    for stale in &stale_files {
        tracing::info!("removing stale file: {}", stale.display());
        std::fs::remove_file(stale)?;
    }

    // Phase 2: Remove empty directories (bottom-up).
    // Walk in reverse depth order so deeper directories are checked first.
    let mut dirs: Vec<PathBuf> = Vec::new();
    for entry in WalkDir::new(out_dir).into_iter() {
        let entry = entry.map_err(|e| ComplixError::IoError(e.into()))?;
        let path = entry.path().to_path_buf();
        if path.is_dir() && path != out_dir {
            dirs.push(path);
        }
    }

    // Sort by path length descending (deepest directories first).
    dirs.sort_by(|a, b| b.as_os_str().len().cmp(&a.as_os_str().len()));

    for dir in dirs {
        // Try to remove; will only succeed if empty.
        if let Ok(mut entries) = std::fs::read_dir(&dir) {
            if entries.next().is_none() {
                tracing::debug!("removing empty directory: {}", dir.display());
                std::fs::remove_dir(&dir)?;
            }
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// 6.3 — Clean command logic
// ---------------------------------------------------------------------------

/// Execute the `clean` command.
///
/// - Always removes the `out/` directory and `.complix/store.json`.
/// - If `all` is true, removes the entire `.complix/` directory instead of
///   just the store file.
///
/// Non-existent paths are silently ignored.
///
/// # Errors
/// Returns `IoError` on filesystem failures.
pub fn clean(out_dir: &Path, cache_dir: &Path, all: bool) -> Result<(), ComplixError> {
    // Remove the output directory.
    if out_dir.exists() {
        tracing::info!("removing output directory: {}", out_dir.display());
        std::fs::remove_dir_all(out_dir)?;
    }

    if all {
        // Remove the entire cache directory.
        if cache_dir.exists() {
            tracing::info!("removing cache directory: {}", cache_dir.display());
            std::fs::remove_dir_all(cache_dir)?;
        }
    } else {
        // Remove just the store file.
        let store_path = cache_dir.join("store.json");
        if store_path.exists() {
            tracing::info!("removing store file: {}", store_path.display());
            std::fs::remove_file(&store_path)?;
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::build_graph;
    use crate::types::{BuildStore, Chunk, ChunkConfig, ChunkKind, NodeState};
    use chrono::Utc;
    use std::fs;

    /// Helper: create a literal chunk with an optional target.
    fn literal(id: &str, deps: &[&str], template: &str, target: Option<&str>) -> Chunk {
        Chunk {
            id: id.to_string(),
            kind: ChunkKind::Literal,
            target: target.map(PathBuf::from),
            raw_template: template.to_string(),
            config: ChunkConfig::default(),
            dependencies: deps.iter().map(|s| s.to_string()).collect(),
        }
    }

    /// Helper: populate the store with a chunk's output.
    fn store_with(entries: &[(&str, &str, &str)]) -> BuildStore {
        let mut store = BuildStore::new();
        for &(id, hash, content) in entries {
            store.set(
                id.to_string(),
                NodeState {
                    input_hash: hash.to_string(),
                    output_content: content.to_string(),
                    last_updated: Utc::now(),
                },
            );
        }
        store
    }

    // --- 6.1 tests: write_outputs ---

    #[test]
    fn test_write_outputs_single_file() {
        let dir = tempfile::tempdir().expect("create temp dir");
        let out_dir = dir.path().join("out");

        let chunks = vec![literal("a", &[], "hello", Some("main.txt"))];
        let (graph, _) = build_graph(chunks).unwrap();
        let store = store_with(&[("a", "h1", "hello world")]);

        let written = write_outputs(&graph, &store, &out_dir).unwrap();

        assert_eq!(written.len(), 1);
        let expected_path = out_dir.join("main.txt");
        assert!(written.contains(&expected_path));
        assert_eq!(fs::read_to_string(&expected_path).unwrap(), "hello world");
    }

    #[test]
    fn test_write_outputs_nested_target() {
        let dir = tempfile::tempdir().expect("create temp dir");
        let out_dir = dir.path().join("out");

        let chunks = vec![literal(
            "a",
            &[],
            "code",
            Some("src/models/user.rs"),
        )];
        let (graph, _) = build_graph(chunks).unwrap();
        let store = store_with(&[("a", "h1", "struct User {}")]);

        let written = write_outputs(&graph, &store, &out_dir).unwrap();

        let expected_path = out_dir.join("src/models/user.rs");
        assert!(written.contains(&expected_path));
        assert_eq!(
            fs::read_to_string(&expected_path).unwrap(),
            "struct User {}"
        );
    }

    #[test]
    fn test_write_outputs_multiple_files() {
        let dir = tempfile::tempdir().expect("create temp dir");
        let out_dir = dir.path().join("out");

        let chunks = vec![
            literal("a", &[], "aaa", Some("a.txt")),
            literal("b", &[], "bbb", Some("b.txt")),
        ];
        let (graph, _) = build_graph(chunks).unwrap();
        let store = store_with(&[("a", "h1", "content_a"), ("b", "h2", "content_b")]);

        let written = write_outputs(&graph, &store, &out_dir).unwrap();

        assert_eq!(written.len(), 2);
        assert_eq!(
            fs::read_to_string(out_dir.join("a.txt")).unwrap(),
            "content_a"
        );
        assert_eq!(
            fs::read_to_string(out_dir.join("b.txt")).unwrap(),
            "content_b"
        );
    }

    #[test]
    fn test_write_outputs_skips_no_target() {
        let dir = tempfile::tempdir().expect("create temp dir");
        let out_dir = dir.path().join("out");

        // Chunk without a target should not be written.
        let chunks = vec![
            literal("a", &[], "no target", None),
            literal("b", &[], "has target", Some("out.txt")),
        ];
        let (graph, _) = build_graph(chunks).unwrap();
        let store = store_with(&[("a", "h1", "aaa"), ("b", "h2", "bbb")]);

        let written = write_outputs(&graph, &store, &out_dir).unwrap();

        assert_eq!(written.len(), 1);
        assert!(written.contains(&out_dir.join("out.txt")));
    }

    #[test]
    fn test_write_outputs_missing_store_entry() {
        let dir = tempfile::tempdir().expect("create temp dir");
        let out_dir = dir.path().join("out");

        let chunks = vec![literal("a", &[], "template", Some("file.txt"))];
        let (graph, _) = build_graph(chunks).unwrap();
        let store = BuildStore::new(); // Empty store.

        let err = write_outputs(&graph, &store, &out_dir).unwrap_err();
        assert!(matches!(err, ComplixError::StoreError { .. }));
    }

    // --- 6.2 tests: clean_stale_files ---

    #[test]
    fn test_clean_stale_files_removes_unlisted() {
        let dir = tempfile::tempdir().expect("create temp dir");
        let out_dir = dir.path().join("out");
        fs::create_dir_all(&out_dir).unwrap();

        // Create two files in the output directory.
        let keep = out_dir.join("keep.txt");
        let stale = out_dir.join("stale.txt");
        fs::write(&keep, "keep me").unwrap();
        fs::write(&stale, "delete me").unwrap();

        let mut written = HashSet::new();
        written.insert(keep.clone());

        clean_stale_files(&out_dir, &written).unwrap();

        assert!(keep.exists());
        assert!(!stale.exists());
    }

    #[test]
    fn test_clean_stale_files_removes_empty_dirs() {
        let dir = tempfile::tempdir().expect("create temp dir");
        let out_dir = dir.path().join("out");
        let sub_dir = out_dir.join("sub");
        fs::create_dir_all(&sub_dir).unwrap();

        // Create a file in the sub-directory.
        let stale = sub_dir.join("old.txt");
        fs::write(&stale, "stale").unwrap();

        let written = HashSet::new(); // Nothing was written this build.

        clean_stale_files(&out_dir, &written).unwrap();

        assert!(!stale.exists());
        // The sub-directory should have been removed since it's now empty.
        assert!(!sub_dir.exists());
    }

    #[test]
    fn test_clean_stale_files_preserves_nonempty_dirs() {
        let dir = tempfile::tempdir().expect("create temp dir");
        let out_dir = dir.path().join("out");
        let sub_dir = out_dir.join("sub");
        fs::create_dir_all(&sub_dir).unwrap();

        let keep = sub_dir.join("keep.txt");
        let stale = sub_dir.join("stale.txt");
        fs::write(&keep, "keep me").unwrap();
        fs::write(&stale, "delete me").unwrap();

        let mut written = HashSet::new();
        written.insert(keep.clone());

        clean_stale_files(&out_dir, &written).unwrap();

        assert!(keep.exists());
        assert!(!stale.exists());
        // sub_dir should still exist because keep.txt is there.
        assert!(sub_dir.exists());
    }

    #[test]
    fn test_clean_stale_files_nonexistent_dir() {
        let dir = tempfile::tempdir().expect("create temp dir");
        let out_dir = dir.path().join("nonexistent");

        // Should be a no-op, not an error.
        clean_stale_files(&out_dir, &HashSet::new()).unwrap();
    }

    #[test]
    fn test_clean_stale_files_deeply_nested() {
        let dir = tempfile::tempdir().expect("create temp dir");
        let out_dir = dir.path().join("out");
        let deep = out_dir.join("a").join("b").join("c");
        fs::create_dir_all(&deep).unwrap();

        let stale = deep.join("file.txt");
        fs::write(&stale, "stale").unwrap();

        clean_stale_files(&out_dir, &HashSet::new()).unwrap();

        assert!(!stale.exists());
        // All intermediate empty dirs should be removed.
        assert!(!deep.exists());
        assert!(!out_dir.join("a").join("b").exists());
        assert!(!out_dir.join("a").exists());
    }

    // --- 6.3 tests: clean command ---

    #[test]
    fn test_clean_removes_out_dir_and_store() {
        let dir = tempfile::tempdir().expect("create temp dir");
        let out_dir = dir.path().join("out");
        let cache_dir = dir.path().join(".complix");

        // Create output files and store.
        fs::create_dir_all(&out_dir).unwrap();
        fs::write(out_dir.join("file.txt"), "content").unwrap();
        fs::create_dir_all(&cache_dir).unwrap();
        fs::write(cache_dir.join("store.json"), "{}").unwrap();
        // Also create an extra file in cache dir.
        fs::write(cache_dir.join("other.json"), "extra").unwrap();

        clean(&out_dir, &cache_dir, false).unwrap();

        assert!(!out_dir.exists());
        assert!(!cache_dir.join("store.json").exists());
        // Other files in the cache dir should survive.
        assert!(cache_dir.join("other.json").exists());
    }

    #[test]
    fn test_clean_all_removes_everything() {
        let dir = tempfile::tempdir().expect("create temp dir");
        let out_dir = dir.path().join("out");
        let cache_dir = dir.path().join(".complix");

        // Create output files and store.
        fs::create_dir_all(&out_dir).unwrap();
        fs::write(out_dir.join("file.txt"), "content").unwrap();
        fs::create_dir_all(&cache_dir).unwrap();
        fs::write(cache_dir.join("store.json"), "{}").unwrap();
        fs::write(cache_dir.join("other.json"), "extra").unwrap();

        clean(&out_dir, &cache_dir, true).unwrap();

        assert!(!out_dir.exists());
        assert!(!cache_dir.exists());
    }

    #[test]
    fn test_clean_nonexistent_dirs() {
        let dir = tempfile::tempdir().expect("create temp dir");
        let out_dir = dir.path().join("nonexistent_out");
        let cache_dir = dir.path().join("nonexistent_cache");

        // Should not error when paths don't exist.
        clean(&out_dir, &cache_dir, false).unwrap();
        clean(&out_dir, &cache_dir, true).unwrap();
    }
}
