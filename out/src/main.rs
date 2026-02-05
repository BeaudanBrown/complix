use clap::Parser;
use petgraph::algo::toposort;
use petgraph::graph::{DiGraph, NodeIndex};
use petgraph::Direction;
use pulldown_cmark::{CodeBlockKind, Event, Parser as MarkdownParser, Tag, TagEnd};
use regex::Regex;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::{HashMap, HashSet};
use std::env;
use std::error::Error;
use std::fs::{create_dir_all, read_dir, read_to_string, File, write};
use std::hash::{Hash, Hasher};
use std::io::{BufReader, BufWriter};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio;

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub enum ChunkKind {
    Literal,
    Prompt,
    Stitch,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct PromptConfig {
    pub model: String,
    pub temperature: f32,
    pub max_tokens: Option<u32>,
    pub system_message: Option<String>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Chunk {
    pub id: String,
    pub kind: ChunkKind,
    pub content: String,
    pub target: Option<std::path::PathBuf>,
    pub config: Option<PromptConfig>,
    pub dependencies: Vec<String>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ProjectConfig {
    pub api_key: String,
    pub api_base_url: String,
    pub default_model: String,
    pub default_temperature: f32,
    pub specs_dir: std::path::PathBuf,
    pub out_dir: std::path::PathBuf,
    pub cache_dir: std::path::PathBuf,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CachedOutput {
    pub hash: String,
    pub content: String,
    pub timestamp: u64,
}

#[derive(Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct RunStore {
    pub entries: std::collections::HashMap<String, CachedOutput>,
}

pub struct BuildContext {
    pub config: ProjectConfig,
    pub graph: petgraph::graph::DiGraph<Chunk, ()>,
    pub id_to_node: std::collections::HashMap<String, petgraph::graph::NodeIndex>,
    pub store: RunStore,
}

#[derive(clap::Parser)]
#[command(name = "complix")]
#[command(about = "LLM-assisted build system", long_about = None)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Commands,
}

#[derive(clap::Subcommand)]
pub enum Commands {
    Build(BuildArgs),
    Clean(CleanArgs),
    Watch(WatchArgs),
}

#[derive(clap::Args)]
pub struct BuildArgs {
    #[arg(short, long)]
    pub force: bool,
    #[arg(short, long, default_value = "specs")]
    pub specs: String,
    #[arg(short, long, default_value = "out")]
    pub out: String,
}

#[derive(clap::Args)]
pub struct CleanArgs {
    #[arg(short, long)]
    pub all: bool,
}

#[derive(clap::Args)]
pub struct WatchArgs {
    #[arg(short, long, default_value = "specs")]
    pub specs: String,
}

async fn handle_build(args: BuildArgs) -> Result<(), Box<dyn std::error::Error>> {
    // 1. Configuration & Environment Setup
    // fn load_project_config(args: &BuildArgs) -> Result<ProjectConfig, Box<dyn std::error::Error>>
    let config = load_project_config(&args)?;
    
    if !config.specs_dir.exists() {
        return Err(format!("Specs directory not found: {:?}", config.specs_dir).into());
    }
    std::fs::create_dir_all(&config.out_dir)?;
    std::fs::create_dir_all(&config.cache_dir)?;

    // 2. Parsing & Graph Construction
    // fn scan_and_parse_specs(dir: &std::path::Path) -> Result<Vec<Chunk>, Box<dyn std::error::Error>>
    let chunks = scan_and_parse_specs(&config.specs_dir)?;
    
    // fn build_dependency_graph(chunks: Vec<Chunk>) -> Result<(petgraph::graph::DiGraph<Chunk, ()>, std::collections::HashMap<String, petgraph::graph::NodeIndex>), Box<dyn std::error::Error>>
    let (graph, id_to_node) = build_dependency_graph(chunks)?;

    // 3. Graph Validation
    // fn validate_graph_topology(graph: &petgraph::graph::DiGraph<Chunk, ()>) -> Result<(), Box<dyn std::error::Error>>
    validate_graph_topology(&graph)?;

    // 4. State Loading & Hashing
    // fn load_persistent_store(cache_dir: &std::path::Path) -> Result<RunStore, Box<dyn std::error::Error>>
    let mut store = if args.force {
        RunStore::default()
    } else {
        load_persistent_store(&config.cache_dir).unwrap_or_default()
    };

    // fn compute_node_hashes(graph: &petgraph::graph::DiGraph<Chunk, ()>, id_to_node: &std::collections::HashMap<String, petgraph::graph::NodeIndex>) -> std::collections::HashMap<String, String>
    let current_hashes = compute_node_hashes(&graph, &id_to_node);

    // 5. Differential Analysis (The Dirty Frontier)
    // fn identify_dirty_nodes(graph: &petgraph::graph::DiGraph<Chunk, ()>, current_hashes: &std::collections::HashMap<String, String>, store: &RunStore, force: bool) -> Vec<petgraph::graph::NodeIndex>
    let dirty_nodes = identify_dirty_nodes(&graph, &current_hashes, &store, args.force);

    // 6. Parallel Execution
    let mut context = BuildContext {
        config,
        graph,
        id_to_node,
        store,
    };

    // fn execute_graph_nodes(context: &mut BuildContext, dirty_nodes: Vec<petgraph::graph::NodeIndex>, current_hashes: std::collections::HashMap<String, String>) -> Result<(), Box<dyn std::error::Error>>
    execute_graph_nodes(&mut context, dirty_nodes, current_hashes).await?;

    // 7. Artifact Materialization
    // fn write_output_artifacts(context: &BuildContext) -> Result<(), Box<dyn std::error::Error>>
    write_output_artifacts(&context)?;

    // 8. State Persistence
    // fn save_persistent_store(cache_dir: &std::path::Path, store: &RunStore) -> Result<(), Box<dyn std::error::Error>>
    save_persistent_store(&context.config.cache_dir, &context.store)?;

    Ok(())
}

async fn handle_watch(_args: WatchArgs) -> Result<(), Box<dyn std::error::Error>> {
    println!("Watch command initiated. Monitoring for changes...");
    Ok(())
}

async fn handle_clean(_args: CleanArgs) -> Result<(), Box<dyn std::error::Error>> {
    println!("Cleaning build artifacts and run store...");
    Ok(())
}

fn load_project_config(args: &BuildArgs) -> Result<ProjectConfig, Box<dyn std::error::Error>> {
    let api_key = std::env::var("COMPLIX_API_KEY")
        .map_err(|_| "Environment variable COMPLIX_API_KEY not set")?;
    
    let api_base_url = std::env::var("COMPLIX_API_URL")
        .unwrap_or_else(|_| "https://api.anthropic.com/v1".to_string());

    let specs_dir = std::path::PathBuf::from(&args.specs);
    let out_dir = std::path::PathBuf::from(&args.out);
    let cache_dir = std::path::PathBuf::from(".complix");

    Ok(ProjectConfig {
        api_key,
        api_base_url,
        default_model: "gemini-3-flash-preview".to_string(),
        default_temperature: 0.7,
        specs_dir,
        out_dir,
        cache_dir,
    })
}

fn scan_and_parse_specs(dir: &std::path::Path) -> Result<Vec<Chunk>, Box<dyn std::error::Error>> {
    let mut chunks = Vec::new();
    if !dir.is_dir() {
        return Ok(chunks);
    }

    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) == Some("cplx") {
            let content = std::fs::read_to_string(&path)?;
            let mut file_chunks = parse_cplx_content(&content)?;
            chunks.append(&mut file_chunks);
        }
    }
    Ok(chunks)
}

fn parse_cplx_content(content: &str) -> Result<Vec<Chunk>, Box<dyn std::error::Error>> {
    let mut chunks = Vec::new();
    let parser = pulldown_cmark::Parser::new(content);
    let mut in_code_block = false;
    let mut current_metadata: Option<ChunkMetadata> = None;

    for event in parser {
        match event {
            pulldown_cmark::Event::Start(pulldown_cmark::Tag::CodeBlock(pulldown_cmark::CodeBlockKind::Fenced(info))) => {
                if info.starts_with("StartChunk") {
                    in_code_block = true;
                    current_metadata = Some(parse_chunk_info(&info)?);
                }
            }
            pulldown_cmark::Event::Text(text) => {
                if in_code_block {
                    if let Some(ref mut meta) = current_metadata {
                        meta.content.push_str(&text);
                    }
                }
            }
            pulldown_cmark::Event::End(pulldown_cmark::TagEnd::CodeBlock) => {
                if in_code_block {
                    if let Some(meta) = current_metadata.take() {
                        let dependencies = extract_dependencies(&meta.content);
                        chunks.push(Chunk {
                            id: meta.id,
                            kind: meta.kind,
                            content: meta.content,
                            target: meta.target,
                            config: meta.config,
                            dependencies,
                        });
                    }
                    in_code_block = false;
                }
            }
            _ => {}
        }
    }
    Ok(chunks)
}

struct ChunkMetadata {
    id: String,
    kind: ChunkKind,
    content: String,
    target: Option<std::path::PathBuf>,
    config: Option<PromptConfig>,
}

fn parse_chunk_info(info: &str) -> Result<ChunkMetadata, Box<dyn std::error::Error>> {
    let parts: Vec<&str> = info.split_whitespace().collect();
    let mut id = String::new();
    let mut kind = ChunkKind::Literal;
    let mut target = None;
    let mut model = None;
    let mut temp = 0.7;

    for part in parts {
        if let Some(val) = part.strip_prefix("id=") {
            id = val.to_string();
        } else if let Some(val) = part.strip_prefix("kind=") {
            kind = match val {
                "prompt" => ChunkKind::Prompt,
                "stitch" => ChunkKind::Stitch,
                _ => ChunkKind::Literal,
            };
        } else if let Some(val) = part.strip_prefix("target=") {
            target = Some(std::path::PathBuf::from(val));
        } else if let Some(val) = part.strip_prefix("model=") {
            model = Some(val.to_string());
        } else if let Some(val) = part.strip_prefix("temp=") {
            temp = val.parse().unwrap_or(0.7);
        }
    }

    if id.is_empty() {
        return Err("Chunk missing id attribute".into());
    }

    let config = if matches!(kind, ChunkKind::Prompt) {
        Some(PromptConfig {
            model: model.unwrap_or_else(|| "gpt-4".to_string()),
            temperature: temp,
            max_tokens: None,
            system_message: None,
        })
    } else {
        None
    };

    Ok(ChunkMetadata {
        id,
        kind,
        content: String::new(),
        target,
        config,
    })
}

fn extract_dependencies(content: &str) -> Vec<String> {
    let mut deps = std::collections::HashSet::new();
    let mut cursor = content;
    while let Some(start_idx) = cursor.find("{{chunk:") {
        let remaining = &cursor[start_idx + 8..];
        if let Some(end_idx) = remaining.find("}}") {
            let raw_id = &remaining[..end_idx];
            let id = raw_id.split(':').next().unwrap_or(raw_id);
            deps.insert(id.trim().to_string());
            cursor = &remaining[end_idx + 2..];
        } else {
            break;
        }
    }
    deps.into_iter().collect()
}

fn build_dependency_graph(
    chunks: Vec<Chunk>,
) -> Result<
    (
        petgraph::graph::DiGraph<Chunk, ()>,
        std::collections::HashMap<String, petgraph::graph::NodeIndex>,
    ),
    Box<dyn std::error::Error>,
> {
    let mut graph = petgraph::graph::DiGraph::<Chunk, ()>::new();
    let mut id_to_node = std::collections::HashMap::new();

    for chunk in chunks {
        let id = chunk.id.clone();
        let node_index = graph.add_node(chunk);
        id_to_node.insert(id, node_index);
    }

    let mut edges_to_add = Vec::new();

    for (id, &node_index) in &id_to_node {
        let chunk = &graph[node_index];
        
        for dep_id in &chunk.dependencies {
            if let Some(&dep_index) = id_to_node.get(dep_id) {
                edges_to_add.push((dep_index, node_index));
            } else {
                return Err(format!(
                    "Chunk '{}' references missing dependency '{}'",
                    id, dep_id
                )
                .into());
            }
        }
    }

    for (source, target) in edges_to_add {
        graph.add_edge(source, target, ());
    }

    Ok((graph, id_to_node))
}

pub fn validate_graph_topology(graph: &petgraph::graph::DiGraph<Chunk, ()>) -> Result<(), Box<dyn std::error::Error>> {
    match petgraph::algo::toposort(graph, None) {
        Ok(_) => Ok(()),
        Err(cycle) => {
            let node_index = cycle.node_id();
            let chunk = &graph[node_index];
            Err(format!("Circular dependency detected involving chunk: {}", chunk.id).into())
        }
    }
}

fn load_persistent_store(cache_dir: &std::path::Path) -> Result<RunStore, Box<dyn std::error::Error>> {
    let store_path = cache_dir.join("run_store.json");
    if !store_path.exists() {
        return Ok(RunStore::default());
    }
    let file = std::fs::File::open(store_path)?;
    let reader = std::io::BufReader::new(file);
    let store = serde_json::from_reader(reader)?;
    Ok(store)
}

fn compute_node_hashes(
    graph: &petgraph::graph::DiGraph<Chunk, ()>,
    id_to_node: &std::collections::HashMap<String, petgraph::graph::NodeIndex>,
) -> std::collections::HashMap<String, String> {
    let mut hashes: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    let mut topo = petgraph::algo::toposort(&graph, None).expect("Circular dependency detected during hashing");

    for node_idx in topo {
        if let Some(chunk) = graph.node_weight(node_idx) {
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            use std::hash::{Hash, Hasher};

            // Hash the chunk's own content and metadata
            chunk.id.hash(&mut hasher);
            chunk.content.hash(&mut hasher);
            
            if let Some(target) = &chunk.target {
                target.hash(&mut hasher);
            }

            if let Some(config) = &chunk.config {
                config.model.hash(&mut hasher);
                ((config.temperature * 1000.0) as i32).hash(&mut hasher);
                config.max_tokens.hash(&mut hasher);
                config.system_message.hash(&mut hasher);
            }

            // Hash the hashes of all upstream dependencies to ensure Merkle-tree property
            let mut dep_hashes: Vec<String> = graph
                .neighbors_directed(node_idx, petgraph::Direction::Incoming)
                .filter_map(|parent_idx| {
                    graph.node_weight(parent_idx).and_then(|parent_chunk| {
                        hashes.get(&parent_chunk.id).cloned()
                    })
                })
                .collect();
            
            // Sort dependency hashes to ensure deterministic output regardless of graph edge order
            dep_hashes.sort();
            for dep_hash in dep_hashes {
                dep_hash.hash(&mut hasher);
            }

            let final_hash = format!("{:x}", hasher.finish());
            hashes.insert(chunk.id.clone(), final_hash);
        }
    }

    hashes
}

fn identify_dirty_nodes(
    graph: &petgraph::graph::DiGraph<Chunk, ()>,
    current_hashes: &std::collections::HashMap<String, String>,
    store: &RunStore,
    force: bool,
) -> Vec<petgraph::graph::NodeIndex> {
    if force {
        return graph.node_indices().collect();
    }

    let mut dirty = std::collections::HashSet::new();
    let mut topo = petgraph::algo::toposort(&graph, None).unwrap_or_default();

    for node_idx in topo {
        let chunk = &graph[node_idx];
        let current_hash = current_hashes.get(&chunk.id);
        let cached = store.entries.get(&chunk.id);

        let mut is_dirty = match (current_hash, cached) {
            (Some(h), Some(c)) => h != &c.hash,
            _ => true,
        };

        if !is_dirty {
            let mut incoming = graph.neighbors_directed(node_idx, petgraph::Direction::Incoming);
            while let Some(parent_idx) = incoming.next() {
                if dirty.contains(&parent_idx) {
                    is_dirty = true;
                    break;
                }
            }
        }

        if is_dirty {
            dirty.insert(node_idx);
        }
    }

    dirty.into_iter().collect()
}

async fn execute_graph_nodes(
    context: &mut BuildContext,
    dirty_nodes: Vec<petgraph::graph::NodeIndex>,
    current_hashes: std::collections::HashMap<String, String>,
) -> Result<(), Box<dyn std::error::Error>> {
    let sorted_indices = petgraph::algo::toposort(&context.graph, None)
        .map_err(|_| "Circular dependency detected during execution")?;

    let dirty_set: std::collections::HashSet<_> = dirty_nodes.into_iter().collect();

    for node_idx in sorted_indices {
        let chunk = &context.graph[node_idx];
        let chunk_id = chunk.id.clone();
        let current_hash = current_hashes.get(&chunk_id).cloned().unwrap_or_default();

        if !dirty_set.contains(&node_idx) {
            continue;
        }

        let resolved_content = match chunk.kind {
            ChunkKind::Literal => chunk.content.clone(),
            ChunkKind::Stitch => {
                resolve_interpolation(&chunk.content, &context.store, &context.graph, &context.id_to_node)?
            }
            ChunkKind::Prompt => {
                let prompt_text = resolve_interpolation(&chunk.content, &context.store, &context.graph, &context.id_to_node)?;
                call_llm_provider(&prompt_text, chunk.config.as_ref(), &context.config).await?
            }
        };

        context.store.entries.insert(
            chunk_id,
            CachedOutput {
                hash: current_hash,
                content: resolved_content,
                timestamp: std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)?
                    .as_secs(),
            },
        );
    }

    Ok(())
}

fn resolve_interpolation(
    template: &str,
    store: &RunStore,
    graph: &petgraph::graph::DiGraph<Chunk, ()>,
    id_to_node: &std::collections::HashMap<String, petgraph::graph::NodeIndex>,
) -> Result<String, Box<dyn std::error::Error>> {
    let mut result = template.to_string();
    let re = regex::Regex::new(r"\{\{chunk:([^}]+)\}\}")?;

    for cap in re.captures_iter(template) {
        let full_match = &cap[0];
        let target_id = &cap[1];

        if let Some(output) = store.entries.get(target_id) {
            result = result.replace(full_match, &output.content);
        } else {
            return Err(format!("Dependency chunk '{}' not found in store", target_id).into());
        }
    }

    Ok(result)
}

async fn call_llm_provider(
    prompt: &str,
    chunk_config: Option<&PromptConfig>,
    project_config: &ProjectConfig,
) -> Result<String, Box<dyn std::error::Error>> {
    let client = reqwest::Client::new();
    
    let model = chunk_config
        .map(|c| c.model.clone())
        .unwrap_or_else(|| project_config.default_model.clone());
    
    let temp = chunk_config
        .map(|c| c.temperature)
        .unwrap_or(project_config.default_temperature);

    let mut messages = Vec::new();
    if let Some(ref sys) = chunk_config.and_then(|c| c.system_message.as_ref()) {
        messages.push(serde_json::json!({
            "role": "system",
            "content": sys
        }));
    }
    messages.push(serde_json::json!({
        "role": "user",
        "content": prompt
    }));

    let mut body = serde_json::json!({
        "model": model,
        "messages": messages,
        "temperature": temp,
    });

    if let Some(max) = chunk_config.and_then(|c| c.max_tokens) {
        body.as_object_mut().unwrap().insert("max_tokens".to_string(), serde_json::json!(max));
    }

    let res = client
        .post(format!("{}/chat/completions", project_config.api_base_url))
        .header("Authorization", format!("Bearer {}", project_config.api_key))
        .json(&body)
        .send()
        .await?;

    if !res.status().is_success() {
        let err_text = res.text().await?;
        return Err(format!("LLM API error: {}", err_text).into());
    }

    let response_json: serde_json::Value = res.json().await?;
    let content = response_json["choices"][0]["message"]["content"]
        .as_str()
        .ok_or("Failed to parse LLM response content")?;

    Ok(content.to_string())
}

fn write_output_artifacts(context: &BuildContext) -> Result<(), Box<dyn std::error::Error>> {
    for node_index in context.graph.node_indices() {
        let chunk = &context.graph[node_index];
        
        if let Some(ref target_path) = chunk.target {
            if let Some(cached_output) = context.store.entries.get(&chunk.id) {
                let full_path = if target_path.is_absolute() {
                    target_path.to_path_buf()
                } else {
                    context.config.out_dir.join(target_path)
                };

                if let Some(parent) = full_path.parent() {
                    std::fs::create_dir_all(parent)?;
                }

                std::fs::write(&full_path, &cached_output.content)?;
            }
        }
    }
    Ok(())
}

fn save_persistent_store(
    cache_dir: &std::path::Path,
    store: &RunStore,
) -> Result<(), Box<dyn std::error::Error>> {
    let store_path = cache_dir.join("run_store.json");
    let file = std::fs::File::create(store_path)?;
    let writer = std::io::BufWriter::new(file);
    serde_json::to_writer_pretty(writer, store)?;
    Ok(())
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Build(args) => {
            handle_build(args).await?;
        }
        Commands::Clean(args) => {
            handle_clean(args).await?;
        }
        Commands::Watch(args) => {
            handle_watch(args).await?;
        }
    }

    Ok(())
}
