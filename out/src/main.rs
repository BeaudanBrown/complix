use std::path::PathBuf;
use std::collections::HashMap;
use std::fs;
use std::io;
use serde::{Serialize, Deserialize};
use petgraph::graph::{DiGraph, NodeIndex};
use petgraph::algo::toposort;
use pulldown_cmark::{Parser, Event, Tag, CodeBlockKind};
use tokio::runtime::Runtime;
use reqwest::Client;
use sha2::{Sha256, Digest};
use clap::{Command, Arg, ArgAction};

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq)]
pub enum ChunkKind {
    Literal,
    Prompt,
    Stitch,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ChunkConfig {
    pub model: Option<String>,
    pub temperature: Option<f32>,
    pub max_tokens: Option<u32>,
    pub system_prompt: Option<String>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Chunk {
    pub id: String,
    pub kind: ChunkKind,
    pub content: String,
    pub target: Option<std::path::PathBuf>,
    pub config: ChunkConfig,
    pub dependencies: Vec<String>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ProjectConfig {
    pub api_key: Option<String>,
    pub default_model: String,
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

#[derive(Debug, Clone)]
pub struct BuildOptions {
    pub force: bool,
    pub verbose: bool,
}

pub struct BuildArgs {
    pub specs_dir: String,
    pub out_dir: String,
    pub force: bool,
}

pub fn handle_build(args: BuildArgs) -> Result<(), Box<dyn std::error::Error>> {
    // 1. Configuration & Environment Setup
    // fn load_project_config(args: &BuildArgs) -> Result<ProjectConfig, Box<dyn std::error::Error>>
    let config = load_project_config(&args)?;

    if !config.specs_dir.exists() {
        return Err(format!("Specs directory not found: {:?}", config.specs_dir).into());
    }
    std::fs::create_dir_all(&config.out_dir)?;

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

    // 5. Differential Analysis (The Dirty Frontier)
    // fn compute_node_hashes(graph: &petgraph::graph::DiGraph<Chunk, ()>, id_to_node: &std::collections::HashMap<String, petgraph::graph::NodeIndex>) -> std::collections::HashMap<String, String>
    let current_hashes = compute_node_hashes(&graph, &id_to_node);

    // fn identify_dirty_nodes(graph: &petgraph::graph::DiGraph<Chunk, ()>, current_hashes: &std::collections::HashMap<String, String>, store: &RunStore, force: bool) -> Vec<petgraph::graph::NodeIndex>
    let dirty_nodes = identify_dirty_nodes(&graph, &current_hashes, &store, args.force);

    // 6. Parallel Execution
    let mut context = BuildContext {
        config: config.clone(),
        graph,
        id_to_node,
        store,
    };

    // fn execute_graph_nodes(ctx: &mut BuildContext, dirty_nodes: Vec<petgraph::graph::NodeIndex>, hashes: std::collections::HashMap<String, String>) -> Result<(), Box<dyn std::error::Error>>
    execute_graph_nodes(&mut context, dirty_nodes, current_hashes)?;

    // 7. Artifact Materialization
    // fn write_output_artifacts(ctx: &BuildContext) -> Result<(), Box<dyn std::error::Error>>
    write_output_artifacts(&context)?;

    // 8. State Persistence
    // fn save_persistent_store(cache_dir: &std::path::Path, store: &RunStore) -> Result<(), Box<dyn std::error::Error>>
    save_persistent_store(&config.cache_dir, &context.store)?;

    Ok(())
}

struct WatchArgs {
    specs_dir: String,
}

fn handle_watch(args: WatchArgs) -> Result<(), Box<dyn std::error::Error>> {
    println!("Watching for changes in: {}", args.specs_dir);
    Ok(())
}

fn handle_clean() -> Result<(), Box<dyn std::error::Error>> {
    println!("Cleaning .complix run store and generated artifacts...");
    Ok(())
}

pub fn load_project_config(args: &BuildArgs) -> Result<ProjectConfig, Box<dyn std::error::Error>> {
    let specs_path = std::path::PathBuf::from(&args.specs_dir);
    let out_path = std::path::PathBuf::from(&args.out_dir);
    
    let root_dir = specs_path
        .parent()
        .unwrap_or_else(|| std::path::Path::new("."));
    
    let cache_path = root_dir.join(".complix");
    
    let api_key = std::env::var("COMPLIX_API_KEY")
        .or_else(|_| std::env::var("OPENAI_API_KEY"))
        .ok();

    let default_model = std::env::var("COMPLIX_DEFAULT_MODEL")
        .unwrap_or_else(|_| "gpt-4".to_string());

    let config = ProjectConfig {
        api_key,
        default_model,
        specs_dir: specs_path,
        out_dir: out_path,
        cache_dir: cache_path,
    };

    Ok(config)
}

pub fn scan_and_parse_specs(dir: &std::path::Path) -> Result<Vec<Chunk>, Box<dyn std::error::Error>> {
    let mut chunks = Vec::new();
    let entries = std::fs::read_dir(dir)?;

    for entry in entries {
        let entry = entry?;
        let path = entry.path();

        if path.is_file() && path.extension().and_then(|s| s.to_str()) == Some("cplx") {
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

    for event in parser {
        match event {
            pulldown_cmark::Event::Start(pulldown_cmark::Tag::CodeBlock(pulldown_cmark::CodeBlockKind::Fenced(info))) => {
                if info.starts_with("StartChunk") {
                    in_code_block = true;
                    let metadata = parse_chunk_metadata(&info)?;
                    chunks.push(metadata);
                }
            }
            pulldown_cmark::Event::Text(text) => {
                if in_code_block {
                    if let Some(chunk) = chunks.last_mut() {
                        chunk.content.push_str(&text);
                    }
                }
            }
            pulldown_cmark::Event::End(pulldown_cmark::TagEnd::CodeBlock) => {
                if in_code_block {
                    if let Some(chunk) = chunks.last_mut() {
                        chunk.dependencies = extract_dependencies(&chunk.content);
                    }
                    in_code_block = false;
                }
            }
            _ => {}
        }
    }

    Ok(chunks)
}

fn parse_chunk_metadata(info: &str) -> Result<Chunk, Box<dyn std::error::Error>> {
    let parts: Vec<&str> = info.split_whitespace().collect();
    let mut id = String::new();
    let mut kind = ChunkKind::Literal;
    let mut target = None;
    let mut model = None;
    let mut temperature = None;
    let mut max_tokens = None;

    for part in parts.iter().skip(1) {
        let kv: Vec<&str> = part.splitn(2, '=').collect();
        if kv.len() != 2 { continue; }
        let key = kv[0];
        let val = kv[1].trim_matches('"');

        match key {
            "id" => id = val.to_string(),
            "kind" => {
                kind = match val {
                    "prompt" => ChunkKind::Prompt,
                    "stitch" => ChunkKind::Stitch,
                    _ => ChunkKind::Literal,
                };
            }
            "target" => target = Some(std::path::PathBuf::from(val)),
            "model" => model = Some(val.to_string()),
            "temperature" => temperature = val.parse().ok(),
            "max_tokens" => max_tokens = val.parse().ok(),
            _ => {}
        }
    }

    if id.is_empty() {
        return Err("Chunk missing id attribute".into());
    }

    Ok(Chunk {
        id,
        kind,
        content: String::new(),
        target,
        config: ChunkConfig {
            model,
            temperature,
            max_tokens,
            system_prompt: None,
        },
        dependencies: Vec::new(),
    })
}

fn extract_dependencies(content: &str) -> Vec<String> {
    let mut deps = std::collections::HashSet::new();
    let mut cursor = 0;
    
    while let Some(start) = content[cursor..].find("{{") {
        let absolute_start = cursor + start + 2;
        if let Some(end) = content[absolute_start..].find("}}") {
            let inner = &content[absolute_start..absolute_start + end].trim();
            if inner.starts_with("chunk:") {
                let parts: Vec<&str> = inner.split(':').collect();
                if parts.len() >= 2 {
                    deps.insert(parts[1].to_string());
                }
            }
            cursor = absolute_start + end + 2;
        } else {
            break;
        }
    }
    
    deps.into_iter().collect()
}

pub fn build_dependency_graph(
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

    let ids: Vec<String> = id_to_node.keys().cloned().collect();
    for id in ids {
        let node_index = id_to_node[&id];
        let dependencies = graph[node_index].dependencies.clone();

        for dep_id in dependencies {
            if let Some(&dep_index) = id_to_node.get(&dep_id) {
                graph.add_edge(dep_index, node_index, ());
            } else {
                return Err(format!(
                    "Dependency error: chunk '{}' references non-existent chunk '{}'",
                    id, dep_id
                )
                .into());
            }
        }
    }

    Ok((graph, id_to_node))
}

pub fn validate_graph_topology(
    graph: &petgraph::graph::DiGraph<Chunk, ()>,
) -> Result<(), Box<dyn std::error::Error>> {
    match petgraph::algo::toposort(graph, None) {
        Ok(_) => Ok(()),
        Err(cycle) => {
            let node_idx = cycle.node_id();
            let chunk_id = &graph[node_idx].id;
            Err(format!("Circular dependency detected involving chunk: {}", chunk_id).into())
        }
    }
}

pub fn load_persistent_store(cache_dir: &std::path::Path) -> Result<RunStore, Box<dyn std::error::Error>> {
    let store_path = cache_dir.join("run_store.json");
    
    if !store_path.exists() {
        return Ok(RunStore::default());
    }

    let file = std::fs::File::open(&store_path)?;
    let reader = std::io::BufReader::new(file);
    let store: RunStore = serde_json::from_reader(reader)?;

    Ok(store)
}

pub fn compute_node_hashes(
    graph: &petgraph::graph::DiGraph<Chunk, ()>,
    id_to_node: &std::collections::HashMap<String, petgraph::graph::NodeIndex>,
) -> std::collections::HashMap<String, String> {
    let mut hashes = std::collections::HashMap::new();
    let mut topo = petgraph::algo::toposort(&graph, None).unwrap_or_default();

    for node_idx in topo {
        if let Some(chunk) = graph.node_weight(node_idx) {
            let hash = calculate_chunk_hash(chunk, graph, node_idx, &hashes);
            hashes.insert(chunk.id.clone(), hash);
        }
    }

    hashes
}

fn calculate_chunk_hash(
    chunk: &Chunk,
    graph: &petgraph::graph::DiGraph<Chunk, ()>,
    node_idx: petgraph::graph::NodeIndex,
    computed_hashes: &std::collections::HashMap<String, String>,
) -> String {
    use std::hash::{Hash, Hasher};
    let mut s = std::collections::hash_map::DefaultHasher::new();

    // Hash the chunk's own content and identity
    chunk.id.hash(&mut s);
    chunk.content.hash(&mut s);
    
    // Hash the configuration parameters
    if let Ok(config_json) = serde_json::to_string(&chunk.config) {
        config_json.hash(&mut s);
    }

    // Hash the kind to ensure changes in logic trigger re-runs
    match chunk.kind {
        ChunkKind::Literal => 0.hash(&mut s),
        ChunkKind::Prompt => 1.hash(&mut s),
        ChunkKind::Stitch => 2.hash(&mut s),
    }

    // Hash the target path if it exists
    if let Some(ref path) = chunk.target {
        path.hash(&mut s);
    }

    // Hash the hashes of all upstream dependencies to form the Merkle-tree link
    // We use the graph edges to ensure we only hash direct dependencies
    let mut dep_hashes: Vec<&String> = graph
        .neighbors_directed(node_idx, petgraph::Direction::Incoming)
        .filter_map(|parent_idx| graph.node_weight(parent_idx))
        .filter_map(|parent_chunk| computed_hashes.get(&parent_chunk.id))
        .collect();

    // Sort dependency hashes to ensure deterministic hashing regardless of graph traversal order
    dep_hashes.sort();
    for dep_hash in dep_hashes {
        dep_hash.hash(&mut s);
    }

    format!("{:x}", s.finish())
}

pub fn identify_dirty_nodes(
    graph: &petgraph::graph::DiGraph<Chunk, ()>,
    current_hashes: &std::collections::HashMap<String, String>,
    store: &RunStore,
    force: bool,
) -> Vec<petgraph::graph::NodeIndex> {
    if force {
        return graph.node_indices().collect();
    }

    let mut dirty = std::collections::HashSet::new();
    let mut topo = petgraph::algo::toposort(graph, None).unwrap_or_default();

    for node_idx in topo {
        let chunk = &graph[node_idx];
        let current_hash = current_hashes.get(&chunk.id);

        let is_self_dirty = match (current_hash, store.entries.get(&chunk.id)) {
            (Some(h), Some(cached)) => h != &cached.hash,
            _ => true,
        };

        let has_dirty_parent = graph
            .neighbors_directed(node_idx, petgraph::Direction::Incoming)
            .any(|parent| dirty.contains(&parent));

        if is_self_dirty || has_dirty_parent {
            dirty.insert(node_idx);
        }
    }

    dirty.into_iter().collect()
}

pub fn execute_graph_nodes(
    ctx: &mut BuildContext,
    dirty_nodes: Vec<petgraph::graph::NodeIndex>,
    hashes: std::collections::HashMap<String, String>,
) -> Result<(), Box<dyn std::error::Error>> {
    let rt = tokio::runtime::Runtime::new()?;
    
    let sorted_indices = petgraph::algo::toposort(&ctx.graph, None)
        .map_err(|_| "Circular dependency detected during execution")?;

    for node_idx in sorted_indices {
        if !dirty_nodes.contains(&node_idx) {
            continue;
        }

        let chunk = ctx.graph[node_idx].clone();
        let chunk_hash = hashes.get(&chunk.id).cloned().unwrap_or_default();
        
        let resolved_content = match chunk.kind {
            ChunkKind::Literal => chunk.content.clone(),
            ChunkKind::Stitch => resolve_stitch_chunk(ctx, &chunk)?,
            ChunkKind::Prompt => {
                rt.block_on(execute_prompt_chunk(ctx, &chunk))?
            }
        };

        ctx.store.entries.insert(
            chunk.id.clone(),
            CachedOutput {
                hash: chunk_hash,
                content: resolved_content,
                timestamp: std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)?
                    .as_secs(),
            },
        );
    }

    Ok(())
}

fn resolve_stitch_chunk(
    ctx: &BuildContext,
    chunk: &Chunk,
) -> Result<String, Box<dyn std::error::Error>> {
    let mut output = chunk.content.clone();
    
    for dep_id in &chunk.dependencies {
        let dep_content = ctx.store.entries.get(dep_id)
            .map(|c| c.content.as_str())
            .ok_or_else(|| format!("Dependency output not found for: {}", dep_id))?;
        
        let pattern = format!("{{{{chunk:{}}}}}", dep_id);
        output = output.replace(&pattern, dep_content);
    }
    
    Ok(output)
}

async fn execute_prompt_chunk(
    ctx: &BuildContext,
    chunk: &Chunk,
) -> Result<String, Box<dyn std::error::Error>> {
    let client = reqwest::Client::new();
    
    let mut prompt_body = chunk.content.clone();
    for dep_id in &chunk.dependencies {
        let dep_content = ctx.store.entries.get(dep_id)
            .map(|c| c.content.as_str())
            .unwrap_or("");
        let pattern = format!("{{{{chunk:{}}}}}", dep_id);
        prompt_body = prompt_body.replace(&pattern, dep_content);
    }

    let model = chunk.config.model.as_ref().unwrap_or(&ctx.config.default_model);
    let api_key = ctx.config.api_key.as_ref().ok_or("API key missing for prompt chunk")?;

    let response = client
        .post("https://api.openai.com/v1/chat/completions")
        .header("Authorization", format!("Bearer {}", api_key))
        .json(&serde_json::json!({
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": chunk.config.system_prompt.as_deref().unwrap_or("You are a helpful coding assistant.")
                },
                {
                    "role": "user",
                    "content": prompt_body
                }
            ],
            "temperature": chunk.config.temperature.unwrap_or(0.7),
            "max_tokens": chunk.config.max_tokens
        }))
        .send()
        .await?;

    if !response.status().is_success() {
        return Err(format!("LLM API error: {}", response.status()).into());
    }

    let res_json: serde_json::Value = response.json().await?;
    let content = res_json["choices"][0]["message"]["content"]
        .as_str()
        .ok_or("Failed to parse LLM response content")?;

    Ok(content.to_string())
}

pub fn write_output_artifacts(ctx: &BuildContext) -> Result<(), Box<dyn std::error::Error>> {
    for node_index in ctx.graph.node_indices() {
        let chunk = &ctx.graph[node_index];
        
        if let Some(ref target_path) = chunk.target {
            let output = ctx.store.entries.get(&chunk.id)
                .ok_or_else(|| format!("No cached output found for chunk '{}' with target path", chunk.id))?;

            let full_path = if target_path.is_absolute() {
                target_path.to_path_buf()
            } else {
                ctx.config.out_dir.join(target_path)
            };

            if let Some(parent) = full_path.parent() {
                std::fs::create_dir_all(parent)?;
            }

            std::fs::write(&full_path, &output.content)?;
        }
    }
    Ok(())
}

pub fn save_persistent_store(
    cache_dir: &std::path::Path,
    store: &RunStore,
) -> Result<(), Box<dyn std::error::Error>> {
    if !cache_dir.exists() {
        std::fs::create_dir_all(cache_dir)?;
    }

    let store_path = cache_dir.join("run_store.json");
    let file = std::fs::File::create(store_path)?;
    let writer = std::io::BufWriter::new(file);

    serde_json::to_writer_pretty(writer, store)?;

    Ok(())
}

fn main() {
    let matches = clap::Command::new("complix")
        .version("0.1.0")
        .about("A build system and compiler for LLM-assisted software development")
        .subcommand_required(true)
        .arg_required_else_help(true)
        .subcommand(
            clap::Command::new("build")
                .about("Compiles .cplx specifications into source code")
                .arg(
                    clap::Arg::new("specs")
                        .short('s')
                        .long("specs")
                        .default_value("specs/")
                        .help("Directory containing .cplx files"),
                )
                .arg(
                    clap::Arg::new("out")
                        .short('o')
                        .long("out")
                        .default_value("out/")
                        .help("Directory for generated source code"),
                )
                .arg(
                    clap::Arg::new("force")
                        .short('f')
                        .long("force")
                        .action(clap::ArgAction::SetTrue)
                        .help("Ignore cache and rebuild all chunks"),
                ),
        )
        .subcommand(
            clap::Command::new("clean")
                .about("Removes the .complix run store and generated artifacts"),
        )
        .subcommand(
            clap::Command::new("watch")
                .about("Watches for changes in .cplx files and triggers incremental builds")
                .arg(
                    clap::Arg::new("specs")
                        .short('s')
                        .long("specs")
                        .default_value("specs/")
                        .help("Directory to watch"),
                ),
        )
        .get_matches();

    match matches.subcommand() {
        Some(("build", sub_m)) => {
            let args = BuildArgs {
                specs_dir: sub_m.get_one::<String>("specs").unwrap().to_string(),
                out_dir: sub_m.get_one::<String>("out").unwrap().to_string(),
                force: sub_m.get_flag("force"),
            };
            if let Err(e) = handle_build(args) {
                eprintln!("Build failed: {}", e);
                std::process::exit(1);
            }
        }
        Some(("clean", _)) => {
            if let Err(e) = handle_clean() {
                eprintln!("Clean failed: {}", e);
                std::process::exit(1);
            }
        }
        Some(("watch", sub_m)) => {
            let args = WatchArgs {
                specs_dir: sub_m.get_one::<String>("specs").unwrap().to_string(),
            };
            if let Err(e) = handle_watch(args) {
                eprintln!("Watch failed: {}", e);
                std::process::exit(1);
            }
        }
        _ => unreachable!(),
    }
}
