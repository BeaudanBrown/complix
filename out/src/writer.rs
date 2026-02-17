use crate::errors::ComplixError;
use crate::types::{BuildStore, Chunk};
use petgraph::graph::DiGraph;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use walkdir::WalkDir;

/// Materialize a set of output files under `output_root`.
///
/// Each tuple in `files` is a relative path (from `output_root`) and the bytes to write.
/// Parent directories will be created as necessary.
///
/// This function is intentionally generic: it doesn't assume how the build store or chunk
/// keep artifact bytes. Callers should extract bytes from their cache/store and call this.
pub fn materialize_outputs(output_root: &Path, files: &[(PathBuf, Vec<u8>)]) -> Result<(), ComplixError> {
    for (rel_path, data) in files {
        let dest = normalize_join(output_root, rel_path);
        if let Some(parent) = dest.parent() {
            std::fs::create_dir_all(parent).map_err(ComplixError::from)?;
        }
        std::fs::write(&dest, data).map_err(ComplixError::from)?;
    }
    Ok(())
}

/// Remove files under `output_root` that are not referenced by the build graph.
///
/// This function takes a closure `get_outputs` which must return the list of output paths
/// (relative paths from `output_root`) for each Chunk in the graph. The function will:
/// - compute the set of all expected artifact paths,
/// - walk the filesystem under `output_root`, and delete any file that is not in that set,
/// - attempt to remove empty directories after deleting stale files.
///
/// Returns the list of removed paths (absolute) for logging or testing purposes.
pub fn cleanup_stale_outputs<F>(
    output_root: &Path,
    graph: &DiGraph<Chunk, ()>,
    get_outputs: F,
) -> Result<Vec<PathBuf>, ComplixError>
where
    F: Fn(&Chunk) -> Vec<PathBuf>,
{
    // Collect expected output absolute-normalized paths.
    let mut expected: HashSet<PathBuf> = HashSet::new();
    for node_idx in graph.node_indices() {
        let chunk = &graph[node_idx];
        for rel in get_outputs(chunk) {
            expected.insert(normalize_join(output_root, &rel));
        }
    }

    let mut removed: Vec<PathBuf> = Vec::new();

    // Walk the output directory and remove anything not expected.
    if output_root.exists() {
        for entry in WalkDir::new(output_root).into_iter().filter_map(Result::ok) {
            let p = entry.path().to_path_buf();

            // Skip the root directory itself.
            if p == output_root {
                continue;
            }

            // If it's a file and not expected, remove it.
            if entry.file_type().is_file() {
                if !expected.contains(&normalize_path(&p)) {
                    std::fs::remove_file(&p).map_err(ComplixError::from)?;
                    removed.push(p.clone());
                }
            }
        }

        // After removing files, attempt to clean up any empty directories (bottom-up).
        // Walk again in reverse depth order to remove empty dirs.
        let mut dirs: Vec<PathBuf> = WalkDir::new(output_root)
            .into_iter()
            .filter_map(Result::ok)
            .filter(|e| e.file_type().is_dir())
            .map(|e| e.path().to_path_buf())
            .collect();

        // Sort by path length (deepest first) to remove children before parents.
        dirs.sort_by_key(|p| std::cmp::Reverse(p.as_os_str().len()));
        for dir in dirs {
            if dir == output_root {
                // Do not remove the output root itself.
                continue;
            }
            match std::fs::read_dir(&dir) {
                Ok(mut it) => {
                    if it.next().is_none() {
                        if let Err(e) = std::fs::remove_dir(&dir) {
                            // Non-fatal: if removing fails because not empty or permission, continue.
                            // Convert to ComplixError only for IO-critical failures during pruning?
                            // For now, map error to ComplixError to let caller decide.
                            return Err(ComplixError::from(e));
                        } else {
                            removed.push(dir.clone());
                        }
                    }
                }
                Err(e) => return Err(ComplixError::from(e)),
            }
        }
    }

    Ok(removed)
}

/// Remove everything under `output_root`, optionally excluding some relative paths.
///
/// `excludes` are relative paths (from `output_root`) that should not be removed.
/// The function returns the list of removed absolute paths.
pub fn clean_all_outputs(
    output_root: &Path,
    excludes: Option<&HashSet<PathBuf>>,
) -> Result<Vec<PathBuf>, ComplixError> {
    let mut removed: Vec<PathBuf> = Vec::new();
    let normalized_excludes: HashSet<PathBuf> = match excludes {
        Some(set) => set.iter().map(|p| normalize_join(output_root, p)).collect(),
        None => HashSet::new(),
    };

    if !output_root.exists() {
        return Ok(removed);
    }

    // First remove files (excluding excluded trees).
    for entry in WalkDir::new(output_root).into_iter().filter_map(Result::ok) {
        let p = entry.path().to_path_buf();

        // Skip root itself (we don't remove the top-level directory, only its contents).
        if p == output_root {
            continue;
        }

        // If this path is inside any excluded path, skip it.
        if is_under_any(&p, &normalized_excludes) {
            continue;
        }

        if entry.file_type().is_file() || entry.file_type().is_symlink() {
            std::fs::remove_file(&p).map_err(ComplixError::from)?;
            removed.push(p);
        }
    }

    // Now try to remove directories bottom-up, skipping excluded trees and the root.
    let mut dirs: Vec<PathBuf> = WalkDir::new(output_root)
        .into_iter()
        .filter_map(Result::ok)
        .filter(|e| e.file_type().is_dir())
        .map(|e| e.path().to_path_buf())
        .collect();

    // Deepest-first
    dirs.sort_by_key(|p| std::cmp::Reverse(p.as_os_str().len()));

    for dir in dirs {
        if dir == output_root {
            continue;
        }
        if is_under_any(&dir, &normalized_excludes) {
            continue;
        }

        match std::fs::read_dir(&dir) {
            Ok(mut it) => {
                if it.next().is_none() {
                    std::fs::remove_dir(&dir).map_err(ComplixError::from)?;
                    removed.push(dir);
                }
            }
            Err(e) => return Err(ComplixError::from(e)),
        }
    }

    Ok(removed)
}

/// Helper: join root and relative path then normalize components (removing "." and resolving ".." where possible)
fn normalize_join(root: &Path, rel: &Path) -> PathBuf {
    let joined = root.join(rel);
    normalize_path(&joined)
}

/// Helper: normalize a PathBuf by processing components (remove "." and apply ".." by popping).
fn normalize_path(p: &Path) -> PathBuf {
    let mut components = p.components().peekable();
    let mut stack: Vec<std::path::Component> = Vec::new();

    for comp in components {
        use std::path::Component;
        match comp {
            Component::CurDir => {
                // skip
            }
            Component::ParentDir => {
                // pop if possible and not crossing root prefix (preserve ParentDir if at start)
                if let Some(last) = stack.last() {
                    match last {
                        Component::Normal(_) => {
                            stack.pop();
                        }
                        // If last is a RootDir or Prefix, don't pop; keep ParentDir semantics by ignoring.
                        _ => {}
                    }
                }
            }
            _ => stack.push(comp),
        }
    }

    let mut out = PathBuf::new();
    for c in stack {
        out.push(c.as_os_str());
    }
    out
}

/// Helper: return true if path is equal to or is nested under any of the candidates in set
fn is_under_any(path: &Path, set: &HashSet<PathBuf>) -> bool {
    for base in set {
        if path == base {
            return true;
        }
        if let Ok(rel) = path.strip_prefix(base) {
            if !rel.as_os_str().is_empty() {
                return true;
            }
        }
    }
    false
}