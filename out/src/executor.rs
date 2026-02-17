use crate::errors::ComplixError;
use crate::types::{BuildStore, Chunk, ChunkKind, NodeState, ProjectConfig};
use chrono::Utc;
use petgraph::graph::{DiGraph, NodeIndex};
use regex::Regex;
use std::collections::{HashMap, HashSet};

pub fn resolve_template(template: &str, store: &BuildStore) -> Result<String, ComplixError> {
    let re = Regex::new(r"\{\{chunk:([a-zA-Z0-9_.:-]+)\}\}").map_err(|e| {
        ComplixError::StoreError {
            message: format!("internal regex error: {}", e),
        }
    })?;

    // Collect matches as (full_match, chunk_id)
    let mut matches: Vec<(String, String)> = Vec::new();
    for cap in re.captures_iter(template) {
        if let Some(mat) = cap.get(0) {
            let full = mat.as_str().to_string();
            let id = cap.get(1).map(|m| m.as_str().to_string()).unwrap_or_default();
            matches.push((full, id));
        }
    }

    let mut result = template.to_string();
    for (placeholder, chunk_id) in matches {
        if let Some(node_state) = store.get(&chunk_id) {
            result = result.replace(&placeholder, &node_state.output_content);
        } else {
            return Err(ComplixError::StoreError {
                message: format!("template references chunk '{}' but it has no output in the store", chunk_id),
            });
        }
    }

    Ok(result)
}

pub fn sanitize_llm_response(response: &str) -> String {
    let trimmed = response.trim();
    let lines: Vec<&str> = trimmed.lines().collect();
    if lines.len() < 2 {
        return trimmed.to_string();
    }

    let first = lines.first().unwrap().trim();
    let last = lines.last().unwrap().trim();

    let is_opening = if first.starts_with("```") {
        let rest = &first["```".len()..];
        rest.chars().all(|c| c.is_alphanumeric() || c == '_' || c == '-')
    } else {
        false
    };

    let is_closing = last == "```";

    if is_opening && is_closing && lines.len() >= 2 {
        let middle = &lines[1..lines.len() - 1];
        return middle.join("\n");
    }

    trimmed.to_string()
}

pub async fn call_llm(
    prompt: &str,
    config: &crate::types::ChunkConfig,
    project: &ProjectConfig,
) -> Result<String, ComplixError> {
    let model = config.model.as_deref().unwrap_or(&project.default_model);
    let temperature = config.temperature.unwrap_or(project.default_temperature);
    let url = format!("{}/v1/chat/completions", project.api_base.trim_end_matches('/'));

    let body = serde_json::json!({
        "model": model,
        "temperature": temperature,
        "messages": [
            { "role": "user", "content": prompt }
        ]
    });

    tracing::debug!("LLM request: url={} model={} temperature={}", url, model, temperature);
    let pretty_body = serde_json::to_string_pretty(&body).unwrap_or_default();
    tracing::trace!("LLM request body: {}", pretty_body);

    let client = reqwest::Client::new();
    let resp = client
        .post(&url)
        .header("Content-Type", "application/json")
        .header("Authorization", format!("Bearer {}", project.api_key))
        .json(&body)
        .send()
        .await
        .map_err(|e| {
            let status = e.status().map(|s| s.as_u16()).unwrap_or(0);
            ComplixError::LlmError {
                status,
                body: format!("reqwest send error: {}", e),
            }
        })?;

    if !resp.status().is_success() {
        let status_u = resp.status().as_u16();
        let text = resp.text().await.unwrap_or_else(|_| "<unreadable>".to_string());
        tracing::error!("LLM non-success status {}: {}", status_u, text);
        return Err(ComplixError::LlmError {
            status: status_u,
            body: text,
        });
    }

    let json: serde_json::Value = resp.json().await.map_err(|e| ComplixError::LlmError {
        status: 0,
        body: format!("failed to parse LLM response JSON: {}", e),
    })?;

    tracing::trace!("LLM response JSON: {}", serde_json::to_string_pretty(&json).unwrap_or_default());

    let content_opt = json
        .get("choices")
        .and_then(|c| c.get(0))
        .and_then(|ch| ch.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(|ct| ct.as_str());

    let content = if let Some(s) = content_opt {
        s.to_string()
    } else {
        let resp_str = serde_json::to_string(&json).unwrap_or_default();
        let truncated = if resp_str.len() > 1000 {
            format!("{}...", &resp_str[..1000])
        } else {
            resp_str
        };
        return Err(ComplixError::LlmError {
            status: 0,
            body: format!("LLM response missing content field: {}", truncated),
        });
    };

    let sanitized = sanitize_llm_response(&content);
    tracing::debug!("LLM returned {} bytes", sanitized.as_bytes().len());
    Ok(sanitized)
}

pub async fn execute_build(
    graph: &DiGraph<Chunk, ()>,
    depth_levels: &[Vec<NodeIndex>],
    dirty_nodes: &HashSet<NodeIndex>,
    mut store: BuildStore,
    current_hashes: &HashMap<String, String>,
    project_config: &ProjectConfig,
) -> Result<BuildStore, ComplixError> {
    for (depth, level) in depth_levels.iter().enumerate() {
        let dirty_at_level = level.iter().filter(|n| dirty_nodes.contains(n)).cloned().collect::<Vec<_>>();
        if dirty_at_level.is_empty() {
            tracing::debug!("depth {}: all {} nodes cached", depth, level.len());
            continue;
        }

        let dirty_ids: Vec<String> = dirty_at_level
            .iter()
            .map(|idx| graph[*idx].id.clone())
            .collect();
        tracing::info!("executing depth {}: {:?}", depth, dirty_ids);

        let mut join_set = tokio::task::JoinSet::new();

        for node_idx in dirty_at_level {
            let chunk = graph[node_idx].clone();
            let store_snapshot = store.clone();
            let project = project_config.clone();
            join_set.spawn(async move {
                let resolved = resolve_template(&chunk.raw_template, &store_snapshot)?;
                match chunk.kind {
                    ChunkKind::Literal => {
                        tracing::debug!("resolved literal chunk '{}'", chunk.id);
                        Ok((chunk.id.clone(), resolved))
                    }
                    ChunkKind::Prompt => {
                        tracing::info!("calling LLM for chunk '{}' (model: {:?})", chunk.id, chunk.config.model.as_deref().unwrap_or(""));

                        let out = call_llm(&resolved, &chunk.config, &project).await?;
                        Ok((chunk.id.clone(), out))
                    }
                }
            });
        }

        while let Some(join_res) = join_set.join_next().await {
            let task_output = join_res.map_err(|e| ComplixError::StoreError {
                message: format!("task join error: {}", e),
            })?;
            let (chunk_id, output) = task_output.map_err(|e: ComplixError| e)?;
            let input_hash = current_hashes.get(&chunk_id).cloned().unwrap_or_default();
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{build_graph, compute_depth_levels, validate_graph};
    use crate::state::compute_node_hashes;
    use crate::types::{ChunkConfig, ChunkKind, NodeState};
    use chrono::Utc;

    fn make_chunk(id: &str, kind: ChunkKind, deps: &[&str], template: &str) -> Chunk {
        Chunk {
            id: id.to_string(),
            kind,
            target: None,
            raw_template: template.to_string(),
            config: ChunkConfig { model: None, temperature: None },
            dependencies: deps.iter().map(|s| s.to_string()).collect(),
        }
    }

    fn literal(id: &str, deps: &[&str], template: &str) -> Chunk {
        make_chunk(id, ChunkKind::Literal, deps, template)
    }

    #[test]
    fn test_resolve_template_no_references() {
        let store = BuildStore::new();
        let res = resolve_template("hello world", &store).unwrap();
        assert_eq!(res, "hello world");
    }

    #[test]
    fn test_resolve_template_single_reference() {
        let mut store = BuildStore::new();
        store.set("schema".to_string(), NodeState {
            input_hash: "".to_string(),
            output_content: "CREATE TABLE users (id INT);".to_string(),
            last_updated: Utc::now(),
        });

        let tmpl = "Use this: {{chunk:schema}}";
        let res = resolve_template(tmpl, &store).unwrap();
        assert_eq!(res, "Use this: CREATE TABLE users (id INT);");
    }

    #[test]
    fn test_resolve_template_multiple_references() {
        let mut store = BuildStore::new();
        store.set("a".to_string(), NodeState {
            input_hash: "".to_string(),
            output_content: "AAA".to_string(),
            last_updated: Utc::now(),
        });
        store.set("b".to_string(), NodeState {
            input_hash: "".to_string(),
            output_content: "BBB".to_string(),
            last_updated: Utc::now(),
        });

        let tmpl = "first: {{chunk:a}} middle {{chunk:b}} end";
        let res = resolve_template(tmpl, &store).unwrap();
        assert_eq!(res, "first: AAA middle BBB end");
    }

    #[test]
    fn test_resolve_template_repeated_reference() {
        let mut store = BuildStore::new();
        store.set("x".to_string(), NodeState {
            input_hash: "".to_string(),
            output_content: "XYZ".to_string(),
            last_updated: Utc::now(),
        });

        let tmpl = "one {{chunk:x}} two {{chunk:x}}";
        let res = resolve_template(tmpl, &store).unwrap();
        assert_eq!(res, "one XYZ two XYZ");
    }

    #[test]
    fn test_resolve_template_missing_reference() {
        let store = BuildStore::new();
        let tmpl = "missing {{chunk:nonexistent}} here";
        let err = resolve_template(tmpl, &store).err().unwrap();
        match err {
            ComplixError::StoreError { message } => {
                assert!(message.contains("nonexistent"));
            }
            _ => panic!("expected StoreError"),
        }
    }

    #[test]
    fn test_sanitize_no_fences() {
        let s = "fn main() { println!(\"hello\"); }";
        assert_eq!(sanitize_llm_response(s), s);
    }

    #[test]
    fn test_sanitize_with_language_fence() {
        let s = "```rust\nfn main() {}\nprintln!(\"x\");\n```";
        let expected = "fn main() {}\nprintln!(\"x\");";
        assert_eq!(sanitize_llm_response(s), expected);
    }

    #[test]
    fn test_sanitize_with_bare_fence() {
        let s = "```\nline1\nline2\n```";
        let expected = "line1\nline2";
        assert_eq!(sanitize_llm_response(s), expected);
    }

    #[test]
    fn test_sanitize_preserves_inner_fences() {
        let s = "```text\nouter\n```\n```rust\nfn main(){}\n```\n```";
        let expected = "outer\n```\n```rust\nfn main(){}\n```";
        assert_eq!(sanitize_llm_response(s), expected);
    }

    #[test]
    fn test_sanitize_trims_whitespace() {
        let s = "  ```\nline\n```\n  ";
        let expected = "line";
        assert_eq!(sanitize_llm_response(s), expected);
    }

    #[test]
    fn test_sanitize_non_matching_fences() {
        let s = "```lang\nonly opening\nno closing";
        assert_eq!(sanitize_llm_response(s), s.trim());
    }

    #[test]
    fn test_sanitize_single_line() {
        let s = "just a single line";
        assert_eq!(sanitize_llm_response(s), s);
    }

    #[test]
    fn test_sanitize_empty() {
        assert_eq!(sanitize_llm_response(""), "");
        assert_eq!(sanitize_llm_response("   "), "");
    }

    #[tokio::test]
    async fn test_execute_build_single_literal() {
        let chunks: Vec<Chunk> = vec![
            literal("a", &[], "hello world"),
        ];
        let graph = build_graph(&chunks).unwrap();
        validate_graph(&graph).unwrap();
        let depth = compute_depth_levels(&graph);

        let dirty: HashSet<NodeIndex> = graph.node_indices().collect();
        let store = BuildStore::new();
        let hashes = compute_node_hashes(&chunks);

        let project = ProjectConfig {
            api_key: "".to_string(),
            api_base: "".to_string(),
            default_model: "".to_string(),
            default_temperature: 0.0,
            specs_dir: std::path::PathBuf::new(),
            out_dir: std::path::PathBuf::new(),
            cache_dir: std::path::PathBuf::new(),
        };

        let result = execute_build(&graph, &depth, &dirty, store, &hashes, &project).await.unwrap();
        let node = result.get("a").unwrap();
        assert_eq!(node.output_content, "hello world");
    }

    #[tokio::test]
    async fn test_execute_build_literal_chain_with_templates() {
        let chunks: Vec<Chunk> = vec![
            literal("a", &[], "BASE"),
            literal("b", &["a"], "prefix-{{chunk:a}}-suffix"),
        ];
        let graph = build_graph(&chunks).unwrap();
        validate_graph(&graph).unwrap();
        let depth = compute_depth_levels(&graph);

        let dirty: HashSet<NodeIndex> = graph.node_indices().collect();
        let store = BuildStore::new();
        let hashes = compute_node_hashes(&chunks);

        let project = ProjectConfig {
            api_key: "".to_string(),
            api_base: "".to_string(),
            default_model: "".to_string(),
            default_temperature: 0.0,
            specs_dir: std::path::PathBuf::new(),
            out_dir: std::path::PathBuf::new(),
            cache_dir: std::path::PathBuf::new(),
        };

        let result = execute_build(&graph, &depth, &dirty, store, &hashes, &project).await.unwrap();
        assert_eq!(result.get("a").unwrap().output_content, "BASE");
        assert_eq!(result.get("b").unwrap().output_content, "prefix-BASE-suffix");
    }

    #[tokio::test]
    async fn test_execute_build_diamond_literal() {
        let chunks: Vec<Chunk> = vec![
            literal("a", &[], "ROOT"),
            literal("b", &["a"], "B({{chunk:a}})"),
            literal("c", &["a"], "C({{chunk:a}})"),
            literal("d", &["b", "c"], "D({{chunk:b}},{{chunk:c}})"),
        ];
        let graph = build_graph(&chunks).unwrap();
        validate_graph(&graph).unwrap();
        let depth = compute_depth_levels(&graph);

        let dirty: HashSet<NodeIndex> = graph.node_indices().collect();
        let store = BuildStore::new();
        let hashes = compute_node_hashes(&chunks);

        let project = ProjectConfig {
            api_key: "".to_string(),
            api_base: "".to_string(),
            default_model: "".to_string(),
            default_temperature: 0.0,
            specs_dir: std::path::PathBuf::new(),
            out_dir: std::path::PathBuf::new(),
            cache_dir: std::path::PathBuf::new(),
        };

        let result = execute_build(&graph, &depth, &dirty, store, &hashes, &project).await.unwrap();
        assert_eq!(result.get("a").unwrap().output_content, "ROOT");
        assert_eq!(result.get("b").unwrap().output_content, "B(ROOT)");
        assert_eq!(result.get("c").unwrap().output_content, "C(ROOT)");
        assert_eq!(result.get("d").unwrap().output_content, "D(B(ROOT),C(ROOT))");
    }

    #[tokio::test]
    async fn test_execute_build_skips_clean_nodes() {
        let chunks: Vec<Chunk> = vec![
            literal("a", &[], "A"),
            literal("b", &["a"], "B({{chunk:a}})"),
        ];
        let graph = build_graph(&chunks).unwrap();
        validate_graph(&graph).unwrap();
        let depth = compute_depth_levels(&graph);

        let mut store = BuildStore::new();
        store.set("a".to_string(), NodeState {
            input_hash: "".to_string(),
            output_content: "CACHED_A".to_string(),
            last_updated: Utc::now(),
        });

        // dirty only includes b
        let mut dirty: HashSet<NodeIndex> = HashSet::new();
        for idx in graph.node_indices() {
            if graph[idx].id == "b" {
                dirty.insert(idx);
            }
        }

        let hashes = compute_node_hashes(&chunks);

        let project = ProjectConfig {
            api_key: "".to_string(),
            api_base: "".to_string(),
            default_model: "".to_string(),
            default_temperature: 0.0,
            specs_dir: std::path::PathBuf::new(),
            out_dir: std::path::PathBuf::new(),
            cache_dir: std::path::PathBuf::new(),
        };

        let result = execute_build(&graph, &depth, &dirty, store, &hashes, &project).await.unwrap();
        assert_eq!(result.get("a").unwrap().output_content, "CACHED_A");
        assert_eq!(result.get("b").unwrap().output_content, "B(CACHED_A)");
    }

    #[tokio::test]
    async fn test_execute_build_stores_correct_hashes() {
        let chunks: Vec<Chunk> = vec![
            literal("a", &[], "hello"),
        ];
        let graph = build_graph(&chunks).unwrap();
        validate_graph(&graph).unwrap();
        let depth = compute_depth_levels(&graph);

        let dirty: HashSet<NodeIndex> = graph.node_indices().collect();
        let store = BuildStore::new();
        let hashes = compute_node_hashes(&chunks);

        let project = ProjectConfig {
            api_key: "".to_string(),
            api_base: "".to_string(),
            default_model: "".to_string(),
            default_temperature: 0.0,
            specs_dir: std::path::PathBuf::new(),
            out_dir: std::path::PathBuf::new(),
            cache_dir: std::path::PathBuf::new(),
        };

        let result = execute_build(&graph, &depth, &dirty, store, &hashes, &project).await.unwrap();
        assert_eq!(result.get("a").unwrap().input_hash, hashes.get("a").unwrap().to_string());
    }

    #[tokio::test]
    async fn test_execute_build_empty_graph() {
        let chunks: Vec<Chunk> = vec![];
        let graph = build_graph(&chunks).unwrap();
        validate_graph(&graph).unwrap();
        let depth = compute_depth_levels(&graph);

        let dirty: HashSet<NodeIndex> = HashSet::new();
        let store = BuildStore::new();
        let hashes = compute_node_hashes(&chunks);

        let project = ProjectConfig {
            api_key: "".to_string(),
            api_base: "".to_string(),
            default_model: "".to_string(),
            default_temperature: 0.0,
            specs_dir: std::path::PathBuf::new(),
            out_dir: std::path::PathBuf::new(),
            cache_dir: std::path::PathBuf::new(),
        };

        let result = execute_build(&graph, &depth, &dirty, store, &hashes, &project).await.unwrap();
        // empty store
        assert!(result.nodes.is_empty());
    }
}