//! A command-line interface tool for managing project builds and dependency visualizations.
//!
//! This CLI provides a suite of tools to:
//! * Execute project build pipelines.
//! * Generate and inspect dependency graphs.
//! * Retrieve version information for the tool and its components.

use clap::{Parser, Subcommand, Args};
use std::process;
use std::path::PathBuf;
use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};
use std::collections::HashMap;
use std::hash::{Hash, Hasher};

#[derive(clap::Parser)]
#[command(name = "complix", version, about = "A command-line interface tool for managing project builds and dependency visualizations.")]
pub struct Cli {
    #[command(subcommand)]
    pub command: Commands,
}

#[derive(clap::Subcommand)]
pub enum Commands {
    /// Execute project build pipelines.
    Build(BuildOptions),
    /// Generate and inspect dependency graphs.
    Graph(GraphOptions),
    /// Retrieve version information for the tool and its components.
    Version(VersionOptions),
}

#[derive(clap::Args)]
pub struct BuildOptions {
    /// Directory containing build specifications.
    #[arg(long, default_value = "specs")]
    pub specs_dir: std::path::PathBuf,

    /// Directory for build output.
    #[arg(long, default_value = "./out")]
    pub out_dir: std::path::PathBuf,

    /// Directory for persistent storage.
    #[arg(long, default_value = ".complix")]
    pub store_dir: std::path::PathBuf,

    /// Enable verbose logging.
    #[arg(short, long)]
    pub verbose: bool,

    /// The LLM model to use for the build process.
    #[arg(long, default_value = "gemini-3-flash-preview")]
    pub model: String,

    /// Base URL for the LLM API.
    #[arg(long, default_value = "https://litellm.bepis.lol")]
    pub api_base: String,

    /// Sampling temperature for the model.
    #[arg(long, default_value_t = 0.0)]
    pub temperature: f32,

    /// Maximum number of tokens to generate.
    #[arg(long, default_value_t = 10000)]
    pub max_tokens: u32,
}

#[derive(clap::Args)]
pub struct GraphOptions {
    /// Output format for the graph (e.g., dot, mermaid).
    #[arg(long)]
    pub format: Option<String>,

    /// Whether to include external dependencies in the graph.
    #[arg(long)]
    pub include_external: bool,
}

#[derive(clap::Args)]
pub struct VersionOptions {
    /// Show detailed version information.
    #[arg(long)]
    pub long: bool,
}

pub fn handle_build(opts: &BuildOptions) -> Result<(), Box<dyn std::error::Error>> {
    if !opts.specs_dir.exists() {
        return Err(format!("Specs directory does not exist: {:?}", opts.specs_dir).into());
    }

    load_dotenv(&std::path::PathBuf::from(".env"))?;
    load_dotenv(&opts.specs_dir.join(".env"))?;

    let (specs_dir, out_dir, store_dir) = resolve_build_paths(opts);
    ensure_output_dirs(&out_dir, &store_dir)?;

    let files = discover_cplx_files(&specs_dir)?;
    let mut all_chunks = Vec::new();
    for file in &files {
        all_chunks.extend(parse_cplx_file(file)?);
    }
    validate_unique_ids(&all_chunks)?;

    let graph = build_chunk_graph(&all_chunks)?;
    let topo_order = topological_sort(&graph)?;

    let (execution_order, changed_ids) = compute_impacted_execution_order(
        &all_chunks,
        &store_dir,
        &graph,
        &topo_order,
    )?;

    let mut outputs = collect_literal_outputs(&all_chunks);
    let cached_outputs = load_output_cache(&store_dir)?;
    for (id, val) in cached_outputs {
        if !outputs.contains_key(&id) {
            outputs.insert(id, val);
        }
    }

    let (new_outputs, prompts) = execute_prompt_chunks(
        &all_chunks,
        &execution_order,
        &outputs,
        &opts.api_base,
        &opts.model,
        opts.temperature,
        opts.max_tokens,
    )?;

    for (id, val) in new_outputs {
        outputs.insert(id, val);
    }

    evaluate_stitch_chunks(&all_chunks, &mut outputs)?;
    save_output_cache(&store_dir, &outputs)?;

    let written_targets = write_target_outputs(&all_chunks, &outputs, &out_dir)?;

    let run_store = RunStore::new(&store_dir)?;
    write_run_store_outputs(&run_store, &outputs, &prompts)?;

    let updated_chunks = apply_outputs_to_chunks(&all_chunks, &outputs);
    let build_txt_content = stitch_output_chunks(&updated_chunks)?;
    run_store.write_rendered("build", &build_txt_content)?;

    export_yaml_pipeline(&all_chunks, &out_dir, &store_dir)?;

    println!("Build Summary:");
    println!("  Specs Dir: {:?}", specs_dir);
    println!("  Out Dir:   {:?}", out_dir);
    println!("  Store Dir: {:?}", store_dir);
    println!("  Files:     {}", files.len());
    println!("  Chunks:    {}", all_chunks.len());
    println!("  Changed:   {}", changed_ids.len());
    println!("  Targets:   {}", written_targets.len());
    for path in written_targets {
        println!("    - {:?}", path);
    }

    Ok(())
}

pub fn handle_graph(opts: &GraphOptions) -> Result<(), Box<dyn std::error::Error>> {
    println!("Graph generation is not yet implemented.");
    Ok(())
}

pub fn handle_version(opts: &VersionOptions) -> Result<(), Box<dyn std::error::Error>> {
    let version = std::env::var("CARGO_PKG_VERSION").unwrap_or_else(|_| "unknown".to_string());

    if opts.long {
        println!("complix version: {}", version);
        println!("binary: {}", std::env::current_exe()?.display());
    } else {
        println!("complix {}", version);
    }

    Ok(())
}

pub fn resolve_build_paths(opts: &BuildOptions) -> (std::path::PathBuf, std::path::PathBuf, std::path::PathBuf) {
    (
        opts.specs_dir.clone(),
        opts.out_dir.clone(),
        opts.store_dir.clone(),
    )
}

pub fn ensure_output_dirs(out_dir: &std::path::PathBuf, store_dir: &std::path::PathBuf) -> Result<(), Box<dyn std::error::Error>> {
    if !out_dir.exists() {
        std::fs::create_dir_all(out_dir)?;
    }
    if !store_dir.exists() {
        std::fs::create_dir_all(store_dir)?;
    }
    Ok(())
}

#[derive(Clone)]
pub struct CplxChunk {
    pub id: String,
    pub kind: String,
    pub body: String,
    pub source: std::path::PathBuf,
    pub target: Option<std::path::PathBuf>,
}

pub fn discover_cplx_files(specs_dir: &std::path::PathBuf) -> Result<Vec<std::path::PathBuf>, Box<dyn std::error::Error>> {
    let mut files = Vec::new();
    if specs_dir.is_dir() {
        for entry in std::fs::read_dir(specs_dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.is_dir() {
                files.extend(discover_cplx_files(&path)?);
            } else if path.extension().and_then(|s| s.to_str()) == Some("cplx") {
                files.push(path);
            }
        }
    }
    files.sort();
    Ok(files)
}

pub fn parse_cplx_file(path: &std::path::PathBuf) -> Result<Vec<CplxChunk>, Box<dyn std::error::Error>> {
    let contents = std::fs::read_to_string(path)?;
    parse_cplx_blocks(&contents, path)
}

pub fn parse_cplx_blocks(contents: &str, source: &std::path::PathBuf) -> Result<Vec<CplxChunk>, Box<dyn std::error::Error>> {
    let mut chunks = Vec::new();
    let lines: Vec<&str> = contents.lines().collect();
    let mut i = 0;

    while i < lines.len() {
        let line = lines[i].trim();
        if line.starts_with("```") {
            if line.starts_with("```cplx") {
                let attr_line = &line[7..].trim();
                let mut id = None;
                let mut kind = None;
                let mut target = None;

                for part in attr_line.split_whitespace() {
                    if let Some((k, v)) = part.split_once('=') {
                        match k {
                            "id" => id = Some(v.to_string()),
                            "kind" => kind = Some(v.to_string()),
                            "target" => target = Some(std::path::PathBuf::from(v)),
                            _ => {}
                        }
                    }
                }

                let id = id.ok_or("Missing id attribute in cplx block")?;
                let kind = kind.ok_or("Missing kind attribute in cplx block")?;

                let mut body = String::new();
                i += 1;
                while i < lines.len() && !lines[i].trim().starts_with("```") {
                    body.push_str(lines[i]);
                    body.push('\n');
                    i += 1;
                }

                chunks.push(CplxChunk {
                    id,
                    kind,
                    body: body.trim_end().to_string(),
                    source: source.clone(),
                    target,
                });
            } else {
                i += 1;
                while i < lines.len() && !lines[i].trim().starts_with("```") {
                    i += 1;
                }
            }
        }
        i += 1;
    }
    Ok(chunks)
}

pub fn validate_unique_ids(chunks: &[CplxChunk]) -> Result<(), Box<dyn std::error::Error>> {
    let mut ids = std::collections::HashSet::new();
    for chunk in chunks {
        if !ids.insert(&chunk.id) {
            return Err(format!("Duplicate chunk id found: {}", chunk.id).into());
        }
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SelectorKind {
    ChunkOutput { id: String },
    ChunkInput { id: String },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SelectorRef {
    pub raw: String,
    pub kind: SelectorKind,
    pub start: usize,
    pub end: usize,
}

pub fn parse_selectors(body: &str) -> Vec<SelectorRef> {
    let mut selectors = Vec::new();
    let mut start_idx = 0;

    while let Some(open_pos) = body[start_idx..].find("{{") {
        let absolute_open = start_idx + open_pos;
        if let Some(close_pos) = body[absolute_open..].find("}}") {
            let absolute_close = absolute_open + close_pos + 2;
            let inner = body[absolute_open + 2..absolute_close - 2].trim();
            let raw = body[absolute_open..absolute_close].to_string();

            if inner.starts_with("chunk:") {
                let parts: Vec<&str> = inner.split(':').collect();
                let kind = match parts.len() {
                    2 => Some(SelectorKind::ChunkOutput { id: parts[1].to_string() }),
                    3 if parts[2] == "input" => Some(SelectorKind::ChunkInput { id: parts[1].to_string() }),
                    _ => None,
                };

                if let Some(k) = kind {
                    selectors.push(SelectorRef {
                        raw,
                        kind: k,
                        start: absolute_open,
                        end: absolute_close,
                    });
                }
            }
            start_idx = absolute_close;
        } else {
            break;
        }
    }
    selectors
}

pub fn selector_dependencies(selectors: &[SelectorRef]) -> std::collections::HashSet<String> {
    let mut deps = std::collections::HashSet::new();
    for selector in selectors {
        match &selector.kind {
            SelectorKind::ChunkOutput { id } => {
                deps.insert(id.clone());
            }
            SelectorKind::ChunkInput { id } => {
                deps.insert(id.clone());
            }
        }
    }
    deps
}

pub fn strip_selectors(body: &str) -> String {
    let mut result = String::new();
    let mut last_end = 0;
    let selectors = parse_selectors(body);

    for selector in selectors {
        result.push_str(&body[last_end..selector.start]);
        last_end = selector.end;
    }
    result.push_str(&body[last_end..]);
    result
}

pub struct ChunkGraph {
    pub nodes: std::collections::HashMap<String, CplxChunk>,
    pub deps: std::collections::HashMap<String, Vec<String>>,
    pub reverse_deps: std::collections::HashMap<String, Vec<String>>,
}

pub fn build_chunk_graph(chunks: &[CplxChunk]) -> Result<ChunkGraph, Box<dyn std::error::Error>> {
    let mut nodes = std::collections::HashMap::new();
    for chunk in chunks {
        nodes.insert(chunk.id.clone(), chunk.clone());
    }

    let mut deps = std::collections::HashMap::new();
    let mut reverse_deps = std::collections::HashMap::new();

    for id in nodes.keys() {
        deps.insert(id.clone(), Vec::new());
        reverse_deps.insert(id.clone(), Vec::new());
    }

    for chunk in chunks {
        let selectors = parse_selectors(&chunk.body);
        let mut chunk_deps = selector_dependencies(&selectors)
            .into_iter()
            .collect::<Vec<String>>();
        chunk_deps.sort();

        for dep_id in &chunk_deps {
            if !nodes.contains_key(dep_id) {
                return Err(format!("Chunk '{}' references non-existent chunk '{}'", chunk.id, dep_id).into());
            }
            reverse_deps.get_mut(dep_id).unwrap().push(chunk.id.clone());
        }
        deps.insert(chunk.id.clone(), chunk_deps);
    }

    for list in reverse_deps.values_mut() {
        list.sort();
    }

    Ok(ChunkGraph {
        nodes,
        deps,
        reverse_deps,
    })
}

pub fn topological_sort(graph: &ChunkGraph) -> Result<Vec<String>, Box<dyn std::error::Error>> {
    let mut indegree = std::collections::HashMap::new();
    for (id, d) in &graph.deps {
        indegree.insert(id.clone(), d.len());
    }

    let mut queue = std::collections::BinaryHeap::new();
    for (id, &count) in &indegree {
        if count == 0 {
            queue.push(std::cmp::Reverse(id.clone()));
        }
    }

    let mut result = Vec::new();
    while let Some(std::cmp::Reverse(u)) = queue.pop() {
        result.push(u.clone());
        if let Some(dependents) = graph.reverse_deps.get(&u) {
            for v in dependents {
                let count = indegree.get_mut(v).unwrap();
                *count -= 1;
                if *count == 0 {
                    queue.push(std::cmp::Reverse(v.clone()));
                }
            }
        }
    }

    if result.len() != graph.nodes.len() {
        return Err("Cycle detected in dependency graph".into());
    }

    Ok(result)
}

pub fn topological_layers(graph: &ChunkGraph) -> Result<Vec<Vec<String>>, Box<dyn std::error::Error>> {
    let mut indegree = std::collections::HashMap::new();
    for (id, d) in &graph.deps {
        indegree.insert(id.clone(), d.len());
    }

    let mut layers = Vec::new();
    let mut processed_count = 0;

    loop {
        let mut current_layer = Vec::new();
        for (id, &count) in &indegree {
            if count == 0 {
                current_layer.push(id.clone());
            }
        }

        if current_layer.is_empty() {
            break;
        }

        current_layer.sort();
        for id in &current_layer {
            indegree.remove(id);
            if let Some(dependents) = graph.reverse_deps.get(id) {
                for v in dependents {
                    if let Some(count) = indegree.get_mut(v) {
                        *count -= 1;
                    }
                }
            }
        }

        processed_count += current_layer.size_hint().1.unwrap_or(current_layer.len());
        layers.push(current_layer);
    }

    if processed_count != graph.nodes.len() {
        return Err("Cycle detected in dependency graph".into());
    }

    Ok(layers)
}

pub fn downstream_of(changed: &std::collections::HashSet<String>, graph: &ChunkGraph) -> std::collections::HashSet<String> {
    let mut impacted = changed.clone();
    let mut stack: Vec<String> = changed.iter().cloned().collect();

    while let Some(id) = stack.pop() {
        if let Some(dependents) = graph.reverse_deps.get(&id) {
            for dep in dependents {
                if impacted.insert(dep.clone()) {
                    stack.push(dep.clone());
                }
            }
        }
    }
    impacted
}

pub fn upstream_of(changed: &std::collections::HashSet<String>, graph: &ChunkGraph) -> std::collections::HashSet<String> {
    let mut dependencies = changed.clone();
    let mut stack: Vec<String> = changed.iter().cloned().collect();

    while let Some(id) = stack.pop() {
        if let Some(parents) = graph.deps.get(&id) {
            for parent in parents {
                if dependencies.insert(parent.clone()) {
                    stack.push(parent.clone());
                }
            }
        }
    }
    dependencies
}

pub fn execution_plan_for_changed(changed_ids: &[String], graph: &ChunkGraph) -> Result<Vec<String>, Box<dyn std::error::Error>> {
    let changed_set: std::collections::HashSet<String> = changed_ids.iter().cloned().collect();
    let impacted = downstream_of(&changed_set, graph);
    let topo_order = topological_sort(graph)?;
    
    Ok(topo_order.into_iter().filter(|id| impacted.contains(id)).collect())
}

pub fn assemble_prompt(
    chunk: &CplxChunk,
    chunk_map: &std::collections::HashMap<String, &CplxChunk>,
    outputs: &std::collections::HashMap<String, String>,
) -> Result<String, Box<dyn std::error::Error>> {
    if chunk.kind != "prompt" {
        return Err(format!("Chunk {} is not a prompt kind", chunk.id).into());
    }

    debug_log(&format!("Assembling prompt for chunk: {}", chunk.id));

    let selectors = parse_selectors(&chunk.body);
    debug_log(&format!("Found {} selectors in chunk {}", selectors.len(), chunk.id));

    let mut prompt_parts = Vec::new();

    for selector in &selectors {
        match &selector.kind {
            SelectorKind::ChunkOutput { id } => {
                if let Some(output) = outputs.get(id) {
                    prompt_parts.push(output.clone());
                } else {
                    debug_log(&format!("Missing output for chunk id: {}", id));
                    return Err(format!("Missing output for chunk id: {}", id).into());
                }
            }
            SelectorKind::ChunkInput { id } => {
                if let Some(ref_chunk) = chunk_map.get(id) {
                    prompt_parts.push(ref_chunk.body.clone());
                } else {
                    debug_log(&format!("Missing input chunk for id: {}", id));
                    return Err(format!("Missing input chunk for id: {}", id).into());
                }
            }
        }
    }

    let stripped_body = strip_selectors(&chunk.body);
    prompt_parts.push(stripped_body);

    let result = prompt_parts.join("\n\n").trim().to_string();
    Ok(result)
}

pub fn collect_literal_outputs(chunks: &[CplxChunk]) -> std::collections::HashMap<String, String> {
    let mut literals = std::collections::HashMap::new();
    let mut sorted_chunks: Vec<&CplxChunk> = chunks
        .iter()
        .filter(|c| c.kind == "literal")
        .collect();
    
    sorted_chunks.sort_by(|a, b| a.id.cmp(&b.id));

    for chunk in sorted_chunks {
        literals.insert(chunk.id.clone(), chunk.body.clone());
    }
    literals
}

pub fn compute_impacted_execution_order(
    chunks: &[CplxChunk],
    store_dir: &std::path::PathBuf,
    graph: &ChunkGraph,
    topo_order: &[String],
) -> Result<(Vec<String>, Vec<String>), Box<dyn std::error::Error>> {
    let current_hashes = compute_chunk_hashes(chunks);
    let previous_hashes = load_chunk_hashes(store_dir)?;
    let mut changed_ids = changed_chunk_ids(&current_hashes, &previous_hashes);
    save_chunk_hashes(store_dir, &current_hashes)?;

    debug_log(&format!("Changed IDs based on hashes: {:?}", changed_ids));

    let output_cache = load_output_cache(store_dir)?;
    let mut missing_output_ids = Vec::new();
    for chunk in chunks {
        if chunk.kind != "literal" && !output_cache.contains_key(&chunk.id) {
            if !changed_ids.contains(&chunk.id) {
                missing_output_ids.push(chunk.id.clone());
            }
        }
    }

    if !missing_output_ids.is_empty() {
        debug_log(&format!("IDs missing from output cache: {:?}", missing_output_ids));
        changed_ids.extend(missing_output_ids);
        changed_ids.sort();
        changed_ids.dedup();
    }

    let changed_set: std::collections::HashSet<String> = changed_ids.iter().cloned().collect();
    let downstream = downstream_of(&changed_set, graph);
    let impacted = upstream_of(&downstream, graph);

    let mut impacted_list: Vec<String> = impacted.iter().cloned().collect();
    impacted_list.sort();
    debug_log(&format!("Total impacted IDs (downstream + upstream deps): {:?}", impacted_list));

    let filtered_execution_order: Vec<String> = topo_order
        .iter()
        .filter(|id| impacted.contains(*id))
        .cloned()
        .collect();

    debug_log(&format!("Final execution order: {:?}", filtered_execution_order));

    Ok((filtered_execution_order, changed_ids))
}

pub fn apply_outputs_to_chunks(
    chunks: &[CplxChunk],
    outputs: &std::collections::HashMap<String, String>,
) -> Vec<CplxChunk> {
    chunks
        .iter()
        .map(|chunk| {
            let mut new_chunk = chunk.clone();
            if let Some(output_body) = outputs.get(&chunk.id) {
                new_chunk.body = output_body.clone();
            }
            new_chunk
        })
        .collect()
}

pub fn write_run_store_outputs(
    run_store: &RunStore,
    outputs: &std::collections::HashMap<String, String>,
    prompts: &std::collections::HashMap<String, String>,
) -> Result<(), Box<dyn std::error::Error>> {
    for (chunk_id, output) in outputs {
        run_store.write_chunk_output(chunk_id, output)?;
    }
    for (chunk_id, prompt) in prompts {
        run_store.write_prompt(chunk_id, prompt)?;
    }
    Ok(())
}

pub fn debug_enabled() -> bool {
    match std::env::var("COMPLIX_DEBUG") {
        Ok(val) => {
            let lower = val.to_lowercase();
            lower == "1" || lower == "true"
        }
        Err(_) => false,
    }
}

pub fn debug_log(message: &str) {
    if debug_enabled() {
        eprintln!("[complix][debug] {}", message);
    }
}

pub fn load_dotenv(path: &std::path::PathBuf) -> std::result::Result<(), std::boxed::Box<dyn std::error::Error>> {
    if !path.exists() {
        return std::result::Result::Ok(());
    }

    let content = std::fs::read_to_string(path)?;
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }

        let mut entry = trimmed;
        if entry.starts_with("export ") {
            entry = &entry[7..].trim_start();
        }

        if let Some(pos) = entry.find('=') {
            let key = entry[..pos].trim();
            let mut value = entry[pos + 1..].trim();

            if (value.starts_with('"') && value.ends_with('"')) || (value.starts_with('\'') && value.ends_with('\'')) {
                if value.len() >= 2 {
                    value = &value[1..value.len() - 1];
                }
            }

            if std::env::var(key).is_err() {
                std::env::set_var(key, value);
            }
        }
    }

    std::result::Result::Ok(())
}

pub fn load_output_cache(
    store_dir: &std::path::PathBuf,
) -> Result<std::collections::HashMap<String, String>, Box<dyn std::error::Error>> {
    let cache_path = store_dir.join("outputs.json");
    if !cache_path.exists() {
        return Ok(std::collections::HashMap::new());
    }
    let file = std::fs::File::open(cache_path)?;
    let reader = std::io::BufReader::new(file);
    let outputs = serde_json::from_reader(reader)?;
    Ok(outputs)
}

pub fn save_output_cache(
    store_dir: &std::path::PathBuf,
    outputs: &std::collections::HashMap<String, String>,
) -> Result<(), Box<dyn std::error::Error>> {
    if !store_dir.exists() {
        std::fs::create_dir_all(store_dir)?;
    }
    let cache_path = store_dir.join("outputs.json");
    let file = std::fs::File::create(cache_path)?;
    let writer = std::io::BufWriter::new(file);
    serde_json::to_writer_pretty(writer, outputs)?;
    Ok(())
}

pub fn evaluate_stitch_chunks(
    chunks: &[CplxChunk],
    outputs: &mut std::collections::HashMap<String, String>,
) -> Result<(), Box<dyn std::error::Error>> {
    let chunk_map: std::collections::HashMap<String, &CplxChunk> =
        chunks.iter().map(|c| (c.id.clone(), c)).collect();

    for chunk in chunks {
        if chunk.kind == "stitch" {
            let selectors = parse_selectors(&chunk.body);
            let mut resolved_parts = Vec::new();

            for selector in selectors {
                match &selector.kind {
                    SelectorKind::ChunkOutput { id } => {
                        let val = outputs.get(id).ok_or_else(|| {
                            format!("Stitch error: Output for chunk '{}' not found", id)
                        })?;
                        resolved_parts.push(val.trim());
                    }
                    SelectorKind::ChunkInput { id } => {
                        let ref_chunk = chunk_map.get(id).ok_or_else(|| {
                            format!("Stitch error: Chunk '{}' not found for input", id)
                        })?;
                        resolved_parts.push(ref_chunk.body.trim());
                    }
                }
            }

            let mut result = resolved_parts.join("\n\n");
            if !result.is_empty() {
                result.push('\n');
            }
            outputs.insert(chunk.id.clone(), result);
        }
    }
    Ok(())
}

pub fn write_target_outputs(
    chunks: &[CplxChunk],
    outputs: &std::collections::HashMap<String, String>,
    out_dir: &std::path::PathBuf,
) -> Result<Vec<std::path::PathBuf>, Box<dyn std::error::Error>> {
    let mut written_paths = Vec::new();

    for chunk in chunks {
        if let Some(ref target_rel_path) = chunk.target {
            let content = outputs
                .get(&chunk.id)
                .ok_or_else(|| format!("Missing output for chunk id: {}", chunk.id))?;

            let full_path = out_dir.join(target_rel_path);
            write_output_file(&full_path, content)?;
            written_paths.push(full_path);
        }
    }

    written_paths.sort();
    Ok(written_paths)
}

pub fn stitch_output_chunks(chunks: &[CplxChunk]) -> Result<String, Box<dyn std::error::Error>> {
    if chunks.is_empty() {
        return Err("No chunks provided for stitching".into());
    }

    let mut parts = Vec::new();
    for chunk in chunks {
        parts.push(chunk.body.trim());
    }

    let mut stitched = parts.join("\n\n").trim().to_string();
    stitched.push('\n');

    Ok(stitched)
}

fn default_output_path(out_dir: &PathBuf) -> PathBuf {
    out_dir.join("output.txt")
}

fn write_output_file(path: &PathBuf, contents: &str) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, contents)?;
    Ok(())
}

struct RunStore {
    root: PathBuf,
    run_id: String,
}

impl RunStore {
    fn new(root: &PathBuf) -> Result<RunStore, Box<dyn std::error::Error>> {
        let run_id = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_secs()
            .to_string();

        let store = RunStore {
            root: root.to_path_buf(),
            run_id,
        };

        std::fs::create_dir_all(store.outputs_dir())?;
        std::fs::create_dir_all(store.rendered_dir())?;
        std::fs::create_dir_all(store.prompts_dir())?;

        Ok(store)
    }

    fn outputs_dir(&self) -> PathBuf {
        self.root.join("runs").join(&self.run_id).join("outputs")
    }

    fn rendered_dir(&self) -> PathBuf {
        self.root.join("runs").join(&self.run_id).join("rendered")
    }

    fn prompts_dir(&self) -> PathBuf {
        self.root.join("runs").join(&self.run_id).join("prompts")
    }

    fn write_chunk_output(&self, chunk_id: &str, output: &str) -> Result<(), Box<dyn std::error::Error>> {
        let path = self.outputs_dir().join(format!("{}.txt", chunk_id));
        std::fs::write(path, output)?;
        Ok(())
    }

    fn write_rendered(&self, node_id: &str, rendered: &str) -> Result<(), Box<dyn std::error::Error>> {
        let path = self.rendered_dir().join(format!("{}.txt", node_id));
        std::fs::write(path, rendered)?;
        Ok(())
    }

    fn write_prompt(&self, chunk_id: &str, prompt: &str) -> Result<(), Box<dyn std::error::Error>> {
        let path = self.prompts_dir().join(format!("{}.txt", chunk_id));
        std::fs::write(path, prompt)?;
        Ok(())
    }
}

pub fn export_yaml_pipeline(
    chunks: &[CplxChunk],
    out_dir: &std::path::PathBuf,
    store_dir: &std::path::PathBuf,
) -> Result<std::path::PathBuf, Box<dyn std::error::Error>> {
    let yaml_path = store_dir.join("bridge.yaml");
    if let Some(parent) = yaml_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut yaml = String::new();
    yaml.push_str("defaults:\n");
    yaml.push_str(&format!("  out_dir: \"{}\"\n", out_dir.display()));
    yaml.push_str(&format!("  store_dir: \"{}\"\n", store_dir.display()));
    yaml.push_str("  strip_code_fences: true\n");
    yaml.push_str("pipeline:\n");
    yaml.push_str("  - id: main\n");
    yaml.push_str("    target: output.txt\n");
    yaml.push_str("    chunks:\n");
    for chunk in chunks {
        yaml.push_str(&format!("      - id: {}\n", chunk.id));
        yaml.push_str(&format!("        type: {}\n", chunk.kind));
        if let Some(ref target) = chunk.target {
            yaml.push_str(&format!("        target: \"{}\"\n", target.display()));
        }
        let key = match chunk.kind.as_str() {
            "literal" => "content",
            "prompt" => "prompt",
            _ => "content",
        };
        yaml.push_str(&format!("        {}: |\n", key));
        for line in chunk.body.lines() {
            yaml.push_str("          ");
            yaml.push_str(line);
            yaml.push('\n');
        }
    }
    std::fs::write(&yaml_path, yaml)?;
    Ok(yaml_path)
}

pub fn compute_chunk_hashes(chunks: &[CplxChunk]) -> std::collections::HashMap<String, String> {
    let mut hashes = std::collections::HashMap::new();
    for chunk in chunks {
        let mut hasher = <sha2::Sha256 as sha2::Digest>::new();
        
        sha2::Digest::update(&mut hasher, chunk.id.as_bytes());
        sha2::Digest::update(&mut hasher, chunk.kind.as_bytes());
        
        match &chunk.target {
            Some(path) => {
                sha2::Digest::update(&mut hasher, b"T");
                sha2::Digest::update(&mut hasher, path.to_string_lossy().as_bytes());
            }
            None => {
                sha2::Digest::update(&mut hasher, b"N");
            }
        }

        let selectors = parse_selectors(&chunk.body);
        let mut deps: Vec<String> = selector_dependencies(&selectors).into_iter().collect();
        deps.sort();
        for dep in deps {
            sha2::Digest::update(&mut hasher, dep.as_bytes());
            sha2::Digest::update(&mut hasher, b"\n");
        }

        sha2::Digest::update(&mut hasher, chunk.body.as_bytes());
        
        let result = hasher.finalize();
        hashes.insert(chunk.id.clone(), format!("{:x}", result));
    }
    hashes
}

pub fn load_chunk_hashes(store_dir: &std::path::PathBuf) -> Result<std::collections::HashMap<String, String>, Box<dyn std::error::Error>> {
    let path = store_dir.join("chunk_hashes.json");
    if !path.exists() {
        return Ok(std::collections::HashMap::new());
    }
    let file = std::fs::File::open(path)?;
    let hashes = serde_json::from_reader(file)?;
    Ok(hashes)
}

pub fn save_chunk_hashes(store_dir: &std::path::PathBuf, hashes: &std::collections::HashMap<String, String>) -> Result<(), Box<dyn std::error::Error>> {
    std::fs::create_dir_all(store_dir)?;
    let path = store_dir.join("chunk_hashes.json");
    let file = std::fs::File::create(path)?;
    serde_json::to_writer_pretty(file, hashes)?;
    Ok(())
}

pub fn changed_chunk_ids(hashes: &std::collections::HashMap<String, String>, previous: &std::collections::HashMap<String, String>) -> Vec<String> {
    let mut changed = Vec::new();
    for (id, hash) in hashes {
        match previous.get(id) {
            Some(prev_hash) if prev_hash == hash => continue,
            _ => changed.push(id.clone()),
        }
    }
    changed.sort();
    changed
}

pub fn execute_prompt_chunks(
    chunks: &[CplxChunk],
    execution_order: &[String],
    initial_outputs: &std::collections::HashMap<String, String>,
    api_base: &str,
    model: &str,
    temperature: f32,
    max_tokens: u32,
) -> Result<(std::collections::HashMap<String, String>, std::collections::HashMap<String, String>), Box<dyn std::error::Error>> {
    let mut chunk_map = std::collections::HashMap::new();
    for chunk in chunks {
        chunk_map.insert(chunk.id.clone(), chunk);
    }

    let mut outputs = initial_outputs.clone();
    let mut prompts = std::collections::HashMap::new();
    let client = reqwest::blocking::Client::new();

    for id in execution_order {
        let chunk = chunk_map.get(id).ok_or_else(|| format!("Chunk not found: {}", id))?;
        
        debug_log(&format!("Processing chunk: {} (kind: {})", id, chunk.kind));

        if chunk.kind == "prompt" {
            let assembled = assemble_prompt(chunk, &chunk_map, &outputs)?;
            prompts.insert(id.clone(), assembled.clone());

            if !api_base.is_empty() {
                let api_key = std::env::var("LITELLM_API_KEY")
                    .map_err(|_| "LITELLM_API_KEY environment variable is required when api_base is set")?;

                if outputs.contains_key(id) {
                    debug_log(&format!("Output for {} already exists, overwriting via API call", id));
                }

                let url = format!("{}/v1/chat/completions", api_base.trim_end_matches('/'));
                let body = serde_json::json!({
                    "model": model,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "messages": [{"role": "user", "content": assembled}]
                });

                let response = client.post(url)
                    .header("Authorization", format!("Bearer {}", api_key))
                    .json(&body)
                    .send()?;

                if !response.status().is_success() {
                    return Err(format!("API request failed with status: {}", response.status()).into());
                }

                let res_json: serde_json::Value = response.json()?;
                let content = res_json["choices"][0]["message"]["content"]
                    .as_str()
                    .ok_or_else(|| format!("Failed to extract content from API response for chunk {}", id))?;

                outputs.insert(id.clone(), content.to_string());
            }
        }
    }

    Ok((outputs, prompts))
}

fn main() {
    let cli = <Cli as clap::Parser>::parse();

    let result = match cli.command {
        Commands::Build(opts) => handle_build(&opts),
        Commands::Graph(opts) => handle_graph(&opts),
        Commands::Version(opts) => handle_version(&opts),
    };

    if let Err(e) = result {
        eprintln!("Error: {}", e);
        std::process::exit(1);
    }
}
