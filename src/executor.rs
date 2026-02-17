// Template resolution, LLM API calls, response sanitization, and parallel execution

use crate::errors::ComplixError;
use crate::types::{BuildStore, Chunk, ChunkKind, NodeState, ProjectConfig};
use chrono::Utc;
use petgraph::graph::{DiGraph, NodeIndex};
use regex::Regex;
use std::collections::{HashMap, HashSet};

// ---------------------------------------------------------------------------
// 5.1 — Template resolution
// ---------------------------------------------------------------------------

/// Resolve all `{{chunk:ID}}` placeholders in a template by looking up the
/// output content of the referenced chunks in the build store.
///
/// # Errors
/// Returns `StoreError` if a referenced chunk ID is not found in the store.
/// (This should not happen if execution order is correct.)
pub fn resolve_template(template: &str, store: &BuildStore) -> Result<String, ComplixError> {
    let re =
        Regex::new(r"\{\{chunk:([a-zA-Z0-9_.:-]+)\}\}").expect("template reference regex is valid");

    let mut result = template.to_string();

    // Collect all matches first to avoid issues with overlapping replacements.
    let matches: Vec<(String, String)> = re
        .captures_iter(template)
        .map(|cap| {
            let full_match = cap[0].to_string();
            let chunk_id = cap[1].to_string();
            (full_match, chunk_id)
        })
        .collect();

    for (placeholder, chunk_id) in matches {
        let node_state = store.get(&chunk_id).ok_or_else(|| ComplixError::StoreError {
            message: format!(
                "template references chunk '{}' but it has no output in the store",
                chunk_id
            ),
        })?;
        result = result.replace(&placeholder, &node_state.output_content);
    }

    Ok(result)
}

// ---------------------------------------------------------------------------
// 5.2 — LLM response sanitization
// ---------------------------------------------------------------------------

/// Strip outermost markdown code fences from an LLM response.
///
/// If the response starts with a line matching `` ```{optional_lang} `` and ends
/// with a line matching `` ``` ``, those two fence lines are removed.
///
/// Leading/trailing whitespace is trimmed before and after fence detection.
pub fn sanitize_llm_response(response: &str) -> String {
    let trimmed = response.trim();

    let lines: Vec<&str> = trimmed.lines().collect();
    if lines.len() < 2 {
        return trimmed.to_string();
    }

    let first_line = lines[0].trim();
    let last_line = lines[lines.len() - 1].trim();

    // Check if first line is an opening fence: starts with ``` optionally followed
    // by a language tag (word chars only, no spaces after the backticks).
    let is_opening_fence = first_line.starts_with("```")
        && first_line[3..].chars().all(|c| c.is_alphanumeric() || c == '_' || c == '-');

    // Check if last line is a closing fence: exactly ```
    let is_closing_fence = last_line == "```";

    if is_opening_fence && is_closing_fence {
        // Strip both fence lines and join the inner content.
        lines[1..lines.len() - 1].join("\n")
    } else {
        trimmed.to_string()
    }
}

// ---------------------------------------------------------------------------
// 5.3 — LLM API call
// ---------------------------------------------------------------------------

/// Call an OpenAI-compatible LLM API endpoint and return the sanitized response.
///
/// Builds the request body per the OpenAI `/v1/chat/completions` format:
/// - `model`: chunk config override or project default
/// - `temperature`: chunk config override or project default
/// - `messages`: `[{"role": "user", "content": prompt}]`
///
/// POSTs to `{api_base}/v1/chat/completions` with bearer token.
///
/// # Errors
/// Returns `LlmError` on HTTP errors or response parsing failures.
pub async fn call_llm(
    prompt: &str,
    config: &crate::types::ChunkConfig,
    project: &ProjectConfig,
) -> Result<String, ComplixError> {
    let model = config
        .model
        .as_deref()
        .unwrap_or(&project.default_model);
    let temperature = config.temperature.unwrap_or(project.default_temperature);

    let url = format!("{}/v1/chat/completions", project.api_base.trim_end_matches('/'));

    let body = serde_json::json!({
        "model": model,
        "temperature": temperature,
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ]
    });

    tracing::debug!("LLM request to {url} with model={model}, temp={temperature}");
    tracing::trace!("LLM request body: {}", serde_json::to_string_pretty(&body).unwrap_or_default());

    let client = reqwest::Client::new();
    let response = client
        .post(&url)
        .header("Content-Type", "application/json")
        .header("Authorization", format!("Bearer {}", project.api_key))
        .json(&body)
        .send()
        .await
        .map_err(|e| ComplixError::LlmError {
            status: e.status().map(|s| s.as_u16()).unwrap_or(0),
            body: format!("request failed: {e}"),
        })?;

    let status = response.status();
    if !status.is_success() {
        let error_body = response.text().await.unwrap_or_else(|_| "<unreadable>".to_string());
        tracing::error!("LLM API error (HTTP {status}): {error_body}");
        return Err(ComplixError::LlmError {
            status: status.as_u16(),
            body: error_body,
        });
    }

    let resp_json: serde_json::Value = response.json().await.map_err(|e| ComplixError::LlmError {
        status: status.as_u16(),
        body: format!("failed to parse response JSON: {e}"),
    })?;

    tracing::trace!("LLM response: {}", serde_json::to_string_pretty(&resp_json).unwrap_or_default());

    let content = resp_json["choices"][0]["message"]["content"]
        .as_str()
        .ok_or_else(|| ComplixError::LlmError {
            status: status.as_u16(),
            body: format!(
                "unexpected response structure: missing choices[0].message.content in: {}",
                serde_json::to_string(&resp_json).unwrap_or_default()
            ),
        })?;

    let sanitized = sanitize_llm_response(content);
    tracing::debug!("LLM response sanitized ({} bytes)", sanitized.len());

    Ok(sanitized)
}

// ---------------------------------------------------------------------------
// 5.4 — Parallel depth-level executor
// ---------------------------------------------------------------------------

/// Execute the build by processing dirty nodes level-by-level.
///
/// For each depth level (in order):
/// - Collect all dirty nodes at this level.
/// - For each dirty node, spawn a concurrent task:
///   - **Literal**: resolve template -> output is the resolved string.
///   - **Prompt**: resolve template -> call LLM -> output is sanitized response.
/// - Use `tokio::JoinSet` to run them concurrently.
/// - Await all tasks in the level.
/// - Update the store with each node's new `NodeState` (hash + output + timestamp).
/// - For non-dirty nodes: their cached output remains in the store from a previous run.
///
/// Returns the updated store.
pub async fn execute_build(
    graph: &DiGraph<Chunk, ()>,
    depth_levels: &[Vec<NodeIndex>],
    dirty_nodes: &HashSet<NodeIndex>,
    mut store: BuildStore,
    current_hashes: &HashMap<String, String>,
    project_config: &ProjectConfig,
) -> Result<BuildStore, ComplixError> {
    for (depth, level) in depth_levels.iter().enumerate() {
        // Partition this level into dirty and clean nodes.
        let dirty_at_level: Vec<&NodeIndex> = level.iter().filter(|n| dirty_nodes.contains(n)).collect();

        if dirty_at_level.is_empty() {
            tracing::debug!("depth {depth}: all {} nodes cached", level.len());
            continue;
        }

        let dirty_ids: Vec<&str> = dirty_at_level
            .iter()
            .map(|&&idx| graph[idx].id.as_str())
            .collect();
        tracing::info!("executing depth {depth}: {:?}", dirty_ids);

        // Build tasks for all dirty nodes at this level.
        let mut join_set = tokio::task::JoinSet::new();

        for &&node_idx in &dirty_at_level {
            let chunk = graph[node_idx].clone();
            let store_snapshot = store.clone();
            let project = project_config.clone();

            join_set.spawn(async move {
                let resolved = resolve_template(&chunk.raw_template, &store_snapshot)?;

                let output = match chunk.kind {
                    ChunkKind::Literal => {
                        tracing::debug!("resolved literal chunk '{}'", chunk.id);
                        resolved
                    }
                    ChunkKind::Prompt => {
                        tracing::info!("calling LLM for chunk '{}' (model: {})", chunk.id,
                            chunk.config.model.as_deref().unwrap_or(&project.default_model));
                        call_llm(&resolved, &chunk.config, &project).await?
                    }
                };

                Ok::<(String, String), ComplixError>((chunk.id.clone(), output))
            });
        }

        // Await all tasks at this level.
        while let Some(result) = join_set.join_next().await {
            let (chunk_id, output) = result
                .map_err(|e| ComplixError::StoreError {
                    message: format!("task join error: {e}"),
                })?
                .map_err(|e: ComplixError| e)?;

            let input_hash = current_hashes
                .get(&chunk_id)
                .cloned()
                .unwrap_or_default();

            store.set(
                chunk_id,
                NodeState {
                    input_hash,
                    output_content: output,
                    last_updated: Utc::now(),
                },
            );
        }
    }

    Ok(store)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{build_graph, compute_depth_levels, validate_graph};
    use crate::state::compute_node_hashes;
    use crate::types::{ChunkConfig, ChunkKind, NodeState};
    use chrono::Utc;

    /// Helper: create a minimal Chunk with the given id, kind, dependencies, and template.
    fn make_chunk(id: &str, kind: ChunkKind, deps: &[&str], template: &str) -> Chunk {
        Chunk {
            id: id.to_string(),
            kind,
            target: None,
            raw_template: template.to_string(),
            config: ChunkConfig::default(),
            dependencies: deps.iter().map(|s| s.to_string()).collect(),
        }
    }

    /// Helper: create a literal chunk.
    fn literal(id: &str, deps: &[&str], template: &str) -> Chunk {
        make_chunk(id, ChunkKind::Literal, deps, template)
    }

    // --- 5.1 tests: resolve_template ---

    #[test]
    fn test_resolve_template_no_references() {
        let store = BuildStore::new();
        let result = resolve_template("hello world", &store).unwrap();
        assert_eq!(result, "hello world");
    }

    #[test]
    fn test_resolve_template_single_reference() {
        let mut store = BuildStore::new();
        store.set(
            "schema".to_string(),
            NodeState {
                input_hash: "h".to_string(),
                output_content: "CREATE TABLE users (id INT);".to_string(),
                last_updated: Utc::now(),
            },
        );

        let result = resolve_template("Use this: {{chunk:schema}}", &store).unwrap();
        assert_eq!(result, "Use this: CREATE TABLE users (id INT);");
    }

    #[test]
    fn test_resolve_template_multiple_references() {
        let mut store = BuildStore::new();
        store.set(
            "a".to_string(),
            NodeState {
                input_hash: "h1".to_string(),
                output_content: "AAA".to_string(),
                last_updated: Utc::now(),
            },
        );
        store.set(
            "b".to_string(),
            NodeState {
                input_hash: "h2".to_string(),
                output_content: "BBB".to_string(),
                last_updated: Utc::now(),
            },
        );

        let result =
            resolve_template("First: {{chunk:a}} then {{chunk:b}} done", &store).unwrap();
        assert_eq!(result, "First: AAA then BBB done");
    }

    #[test]
    fn test_resolve_template_repeated_reference() {
        let mut store = BuildStore::new();
        store.set(
            "x".to_string(),
            NodeState {
                input_hash: "h".to_string(),
                output_content: "XYZ".to_string(),
                last_updated: Utc::now(),
            },
        );

        let result =
            resolve_template("{{chunk:x}} and {{chunk:x}} again", &store).unwrap();
        assert_eq!(result, "XYZ and XYZ again");
    }

    #[test]
    fn test_resolve_template_missing_reference() {
        let store = BuildStore::new();
        let err = resolve_template("{{chunk:nonexistent}}", &store).unwrap_err();
        assert!(matches!(err, ComplixError::StoreError { .. }));
    }

    // --- 5.2 tests: sanitize_llm_response ---

    #[test]
    fn test_sanitize_no_fences() {
        let input = "fn main() { println!(\"hello\"); }";
        assert_eq!(sanitize_llm_response(input), input);
    }

    #[test]
    fn test_sanitize_with_language_fence() {
        let input = "```rust\nfn main() {\n    println!(\"hello\");\n}\n```";
        let expected = "fn main() {\n    println!(\"hello\");\n}";
        assert_eq!(sanitize_llm_response(input), expected);
    }

    #[test]
    fn test_sanitize_with_bare_fence() {
        let input = "```\nsome content\nmore lines\n```";
        let expected = "some content\nmore lines";
        assert_eq!(sanitize_llm_response(input), expected);
    }

    #[test]
    fn test_sanitize_preserves_inner_fences() {
        // If there are nested fences inside, only the outermost are stripped.
        let input = "```markdown\nHere is code:\n```rust\nfn foo() {}\n```\nEnd\n```";
        let result = sanitize_llm_response(input);
        // The outermost fences are stripped; inner content preserved.
        assert!(result.contains("```rust"));
        assert!(result.starts_with("Here is code:"));
    }

    #[test]
    fn test_sanitize_trims_whitespace() {
        let input = "  \n\n  ```python\nprint('hi')\n```  \n\n  ";
        let expected = "print('hi')";
        assert_eq!(sanitize_llm_response(input), expected);
    }

    #[test]
    fn test_sanitize_non_matching_fences() {
        // Opening fence but no closing fence -> no stripping.
        let input = "```rust\nfn main() {}";
        assert_eq!(sanitize_llm_response(input), input);
    }

    #[test]
    fn test_sanitize_single_line() {
        let input = "just a single line";
        assert_eq!(sanitize_llm_response(input), input);
    }

    #[test]
    fn test_sanitize_empty() {
        assert_eq!(sanitize_llm_response(""), "");
        assert_eq!(sanitize_llm_response("   "), "");
    }

    // --- 5.4 tests: execute_build (literal-only, no LLM needed) ---

    #[tokio::test]
    async fn test_execute_build_single_literal() {
        let chunks = vec![literal("a", &[], "hello world")];
        let (graph, _id_map) = build_graph(chunks).unwrap();
        let topo = validate_graph(&graph).unwrap();
        let levels = compute_depth_levels(&graph, &topo);
        let hashes = compute_node_hashes(&graph, &topo);
        let dirty: HashSet<NodeIndex> = topo.iter().copied().collect();
        let store = BuildStore::new();

        let project = ProjectConfig {
            api_key: String::new(),
            api_base: String::new(),
            default_model: String::new(),
            default_temperature: 0.0,
            specs_dir: std::path::PathBuf::new(),
            out_dir: std::path::PathBuf::new(),
            cache_dir: std::path::PathBuf::new(),
        };

        let result = execute_build(&graph, &levels, &dirty, store, &hashes, &project)
            .await
            .unwrap();

        assert_eq!(result.get("a").unwrap().output_content, "hello world");
    }

    #[tokio::test]
    async fn test_execute_build_literal_chain_with_templates() {
        // a is a literal, b depends on a and references it via template.
        let chunks = vec![
            literal("a", &[], "BASE"),
            literal("b", &["a"], "prefix-{{chunk:a}}-suffix"),
        ];
        let (graph, _id_map) = build_graph(chunks).unwrap();
        let topo = validate_graph(&graph).unwrap();
        let levels = compute_depth_levels(&graph, &topo);
        let hashes = compute_node_hashes(&graph, &topo);
        let dirty: HashSet<NodeIndex> = topo.iter().copied().collect();
        let store = BuildStore::new();

        let project = ProjectConfig {
            api_key: String::new(),
            api_base: String::new(),
            default_model: String::new(),
            default_temperature: 0.0,
            specs_dir: std::path::PathBuf::new(),
            out_dir: std::path::PathBuf::new(),
            cache_dir: std::path::PathBuf::new(),
        };

        let result = execute_build(&graph, &levels, &dirty, store, &hashes, &project)
            .await
            .unwrap();

        assert_eq!(result.get("a").unwrap().output_content, "BASE");
        assert_eq!(
            result.get("b").unwrap().output_content,
            "prefix-BASE-suffix"
        );
    }

    #[tokio::test]
    async fn test_execute_build_diamond_literal() {
        // a -> b, a -> c, b+c -> d
        let chunks = vec![
            literal("a", &[], "ROOT"),
            literal("b", &["a"], "B({{chunk:a}})"),
            literal("c", &["a"], "C({{chunk:a}})"),
            literal("d", &["b", "c"], "D({{chunk:b}},{{chunk:c}})"),
        ];
        let (graph, _id_map) = build_graph(chunks).unwrap();
        let topo = validate_graph(&graph).unwrap();
        let levels = compute_depth_levels(&graph, &topo);
        let hashes = compute_node_hashes(&graph, &topo);
        let dirty: HashSet<NodeIndex> = topo.iter().copied().collect();
        let store = BuildStore::new();

        let project = ProjectConfig {
            api_key: String::new(),
            api_base: String::new(),
            default_model: String::new(),
            default_temperature: 0.0,
            specs_dir: std::path::PathBuf::new(),
            out_dir: std::path::PathBuf::new(),
            cache_dir: std::path::PathBuf::new(),
        };

        let result = execute_build(&graph, &levels, &dirty, store, &hashes, &project)
            .await
            .unwrap();

        assert_eq!(result.get("a").unwrap().output_content, "ROOT");
        assert_eq!(result.get("b").unwrap().output_content, "B(ROOT)");
        assert_eq!(result.get("c").unwrap().output_content, "C(ROOT)");
        assert_eq!(
            result.get("d").unwrap().output_content,
            "D(B(ROOT),C(ROOT))"
        );
    }

    #[tokio::test]
    async fn test_execute_build_skips_clean_nodes() {
        // If 'a' is cached and not dirty, it should keep its cached output.
        let chunks = vec![
            literal("a", &[], "NEW_A"),
            literal("b", &["a"], "B({{chunk:a}})"),
        ];
        let (graph, id_map) = build_graph(chunks).unwrap();
        let topo = validate_graph(&graph).unwrap();
        let levels = compute_depth_levels(&graph, &topo);
        let hashes = compute_node_hashes(&graph, &topo);

        // Only 'b' is dirty.
        let mut dirty = HashSet::new();
        dirty.insert(id_map["b"]);

        // Pre-populate store with cached 'a'.
        let mut store = BuildStore::new();
        store.set(
            "a".to_string(),
            NodeState {
                input_hash: hashes["a"].clone(),
                output_content: "CACHED_A".to_string(),
                last_updated: Utc::now(),
            },
        );

        let project = ProjectConfig {
            api_key: String::new(),
            api_base: String::new(),
            default_model: String::new(),
            default_temperature: 0.0,
            specs_dir: std::path::PathBuf::new(),
            out_dir: std::path::PathBuf::new(),
            cache_dir: std::path::PathBuf::new(),
        };

        let result = execute_build(&graph, &levels, &dirty, store, &hashes, &project)
            .await
            .unwrap();

        // 'a' should still have its cached output (not re-executed).
        assert_eq!(result.get("a").unwrap().output_content, "CACHED_A");
        // 'b' was dirty and resolved using the cached 'a' output.
        assert_eq!(
            result.get("b").unwrap().output_content,
            "B(CACHED_A)"
        );
    }

    #[tokio::test]
    async fn test_execute_build_stores_correct_hashes() {
        let chunks = vec![literal("a", &[], "content")];
        let (graph, _id_map) = build_graph(chunks).unwrap();
        let topo = validate_graph(&graph).unwrap();
        let levels = compute_depth_levels(&graph, &topo);
        let hashes = compute_node_hashes(&graph, &topo);
        let dirty: HashSet<NodeIndex> = topo.iter().copied().collect();
        let store = BuildStore::new();

        let project = ProjectConfig {
            api_key: String::new(),
            api_base: String::new(),
            default_model: String::new(),
            default_temperature: 0.0,
            specs_dir: std::path::PathBuf::new(),
            out_dir: std::path::PathBuf::new(),
            cache_dir: std::path::PathBuf::new(),
        };

        let result = execute_build(&graph, &levels, &dirty, store, &hashes, &project)
            .await
            .unwrap();

        // The stored hash should match the computed hash.
        assert_eq!(result.get("a").unwrap().input_hash, hashes["a"]);
    }

    #[tokio::test]
    async fn test_execute_build_empty_graph() {
        let chunks: Vec<Chunk> = vec![];
        let (graph, _id_map) = build_graph(chunks).unwrap();
        let topo = validate_graph(&graph).unwrap();
        let levels = compute_depth_levels(&graph, &topo);
        let hashes = compute_node_hashes(&graph, &topo);
        let dirty = HashSet::new();
        let store = BuildStore::new();

        let project = ProjectConfig {
            api_key: String::new(),
            api_base: String::new(),
            default_model: String::new(),
            default_temperature: 0.0,
            specs_dir: std::path::PathBuf::new(),
            out_dir: std::path::PathBuf::new(),
            cache_dir: std::path::PathBuf::new(),
        };

        let result = execute_build(&graph, &levels, &dirty, store, &hashes, &project)
            .await
            .unwrap();

        assert!(result.nodes.is_empty());
    }
}
