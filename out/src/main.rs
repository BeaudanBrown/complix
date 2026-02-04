//! A command-line interface for managing project builds and dependency visualizations.
//!
//! This tool provides a suite of commands to execute build processes, generate
//! dependency graphs, and retrieve version information. It is designed to be
//! integrated into automated workflows and developer environments.

use clap::{Parser, Subcommand, Args};
use std::process;
use std::path::PathBuf;
use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};
use std::collections::HashMap;
use std::hash::{Hash, Hasher};

#[derive(Parser)]
#[command(name = "complix", version, about = "A command-line interface for managing project builds and dependency visualizations.")]
pub struct Cli {
    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Subcommand)]
pub enum Commands {
    /// Execute the build process based on specifications.
    Build(BuildOptions),
    /// Generate a dependency graph of the project.
    Graph(GraphOptions),
    /// Display version information.
    Version(VersionOptions),
}

#[derive(Args)]
pub struct BuildOptions {
    /// Directory containing build specifications.
    #[arg(long, default_value = "specs")]
    pub specs_dir: PathBuf,

    /// Directory where build artifacts will be saved.
    #[arg(long, default_value = "./out")]
    pub out_dir: PathBuf,

    /// Directory for internal state and caching.
    #[arg(long, default_value = ".complix")]
    pub store_dir: PathBuf,

    /// Enable verbose logging output.
    #[arg(short, long)]
    pub verbose: bool,

    /// The LLM model to use for the build process.
    #[arg(long, default_value = "gemini-3-flash-preview")]
    pub model: String,

    /// Base URL for the API endpoint.
    #[arg(long, default_value = "https://litellm.bepis.lol")]
    pub api_base: String,

    /// Sampling temperature for the model.
    #[arg(long, default_value_t = 0.0)]
    pub temperature: f32,

    /// Maximum number of tokens to generate.
    #[arg(long, default_value_t = 10000)]
    pub max_tokens: u32,
}

#[derive(Args)]
pub struct GraphOptions {
    /// The output format for the graph (e.g., dot, svg).
    #[arg(short, long)]
    pub format: Option<String>,

    /// Whether to include external dependencies in the graph.
    #[arg(long)]
    pub include_external: bool,
}

#[derive(Args)]
pub struct VersionOptions {
    /// Display detailed version and build information.
    #[arg(long)]
    pub long: bool,
}

pub fn handle_build(opts: &BuildOptions) -> Result<(), Box<dyn std::error::Error>> {
    if !opts.specs_dir.exists() {
        return Err(format!("Specs directory does not exist: {}", opts.specs_dir.display()).into());
    }

    load_dotenv(&std::env::current_dir()?.join(".env"))?;
    load_dotenv(&opts.specs_dir.join(".env"))?;

    let (specs_dir, out_dir, store_dir) = resolve_build_paths(opts);
    ensure_output_dirs(&out_dir, &store_dir)?;

    let cplx_files = discover_cplx_files(&specs_dir)?;
    let mut all_chunks = Vec::new();
    for file in &cplx_files {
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
        outputs.entry(id).or_insert(val);
    }

    let (updated_outputs, prompts) = execute_prompt_chunks(
        &all_chunks,
        &execution_order,
        &outputs,
        &opts.api_base,
        &opts.model,
        opts.temperature,
        opts.max_tokens,
    )?;
    outputs.extend(updated_outputs);

    evaluate_stitch_chunks(&all_chunks, &mut outputs)?;
    save_output_cache(&store_dir, &outputs)?;

    let written_targets = write_target_outputs(&all_chunks, &outputs, &out_dir)?;

    let run_store = RunStore::new(&store_dir)?;
    write_run_store_outputs(&run_store, &outputs, &prompts)?;

    let applied_chunks = apply_outputs_to_chunks(&all_chunks, &outputs);
    let stitched_content = stitch_output_chunks(&applied_chunks)?;
    run_store.write_rendered("build", &stitched_content)?;

    export_yaml_pipeline(&all_chunks, &out_dir, &store_dir)?;

    println!("Build complete.");
    println!("Specs: {} ({} files, {} chunks)", specs_dir.display(), cplx_files.len(), all_chunks.len());
    println!("Output: {}", out_dir.display());
    println!("Store: {}", store_dir.display());
    println!("Changed chunks: {}", changed_ids.len());
    println!("Target files written: {}", written_targets.len());
    for path in written_targets {
        println!("  - {}", path.display());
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

pub fn resolve_build_paths(opts: &BuildOptions) -> (PathBuf, PathBuf, PathBuf) {
    (
        opts.specs_dir.clone(),
        opts.out_dir.clone(),
        opts.store_dir.clone(),
    )
}

pub fn ensure_output_dirs(out_dir: &PathBuf, store_dir: &PathBuf) -> Result<(), Box<dyn std::error::Error>> {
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
    pub source: PathBuf,
    pub target: Option<PathBuf>,
}

pub fn discover_cplx_files(specs_dir: &PathBuf) -> Result<Vec<PathBuf>, Box<dyn std::error::Error>> {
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

pub fn parse_cplx_file(path: &PathBuf) -> Result<Vec<CplxChunk>, Box<dyn std::error::Error>> {
    let contents = std::fs::read_to_string(path)?;
    parse_cplx_blocks(&contents, path)
}

pub fn parse_cplx_blocks(contents: &str, source: &PathBuf) -> Result<Vec<CplxChunk>, Box<dyn std::error::Error>> {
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
                            "target" => target = Some(PathBuf::from(v)),
                            _ => {}
                        }
                    }
                }

                let id = id.ok_or("Missing id in cplx block")?;
                let kind = kind.ok_or("Missing kind in cplx block")?;

                let mut body = String::new();
                i += 1;
                let mut found_end = false;
                while i < lines.len() {
                    if lines[i].trim() == "```" {
                        found_end = true;
                        break;
                    }
                    if !body.is_empty() {
                        body.push('\n');
                    }
                    body.push_str(lines[i]);
                    i += 1;
                }
                if !found_end {
                    return Err("Unclosed cplx block".into());
                }

                chunks.push(CplxChunk {
                    id,
                    kind,
                    body,
                    source: source.clone(),
                    target,
                });
            } else {
                i += 1;
                while i < lines.len() && lines[i].trim() != "```" {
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

            let kind = if inner.starts_with("chunk:") {
                let parts: Vec<&str> = inner.split(':').collect();
                match parts.len() {
                    2 => Some(SelectorKind::ChunkOutput { id: parts[1].to_string() }),
                    3 if parts[2] == "input" => Some(SelectorKind::ChunkInput { id: parts[1].to_string() }),
                    _ => None,
                }
            } else {
                None
            };

            if let Some(k) = kind {
                selectors.push(SelectorRef {
                    raw,
                    kind: k,
                    start: absolute_open,
                    end: absolute_close,
                });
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
    let mut result = String::with_capacity(body.len());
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
    let mut deps = std::collections::HashMap::new();
    let mut reverse_deps = std::collections::HashMap::new();

    for chunk in chunks {
        nodes.insert(chunk.id.clone(), chunk.clone());
        deps.insert(chunk.id.clone(), Vec::new());
        reverse_deps.insert(chunk.id.clone(), Vec::new());
    }

    for chunk in chunks {
        let selectors = parse_selectors(&chunk.body);
        let mut chunk_deps = selector_dependencies(&selectors)
            .into_iter()
            .collect::<Vec<String>>();
        
        for dep_id in &chunk_deps {
            if !nodes.contains_key(dep_id) {
                return Err(format!("Chunk '{}' references non-existent chunk '{}'", chunk.id, dep_id).into());
            }
        }
        
        chunk_deps.sort();
        for dep_id in &chunk_deps {
            reverse_deps.get_mut(dep_id).unwrap().push(chunk.id.clone());
        }
        deps.insert(chunk.id.clone(), chunk_deps);
    }

    for list in reverse_deps.values_mut() {
        list.sort();
    }

    Ok(ChunkGraph { nodes, deps, reverse_deps })
}

pub fn topological_sort(graph: &ChunkGraph) -> Result<Vec<String>, Box<dyn std::error::Error>> {
    let mut result = Vec::new();
    let mut indegree = std::collections::HashMap::new();
    let mut queue = std::collections::BinaryHeap::new();

    for id in graph.nodes.keys() {
        let count = graph.deps.get(id).map_or(0, |d| d.len());
        indegree.insert(id.clone(), count);
        if count == 0 {
            queue.push(std::cmp::Reverse(id.clone()));
        }
    }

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
    let mut layers = Vec::new();
    let mut indegree = std::collections::HashMap::new();
    let mut current_layer = Vec::new();

    for id in graph.nodes.keys() {
        let count = graph.deps.get(id).map_or(0, |d| d.len());
        indegree.insert(id.clone(), count);
        if count == 0 {
            current_layer.push(id.clone());
        }
    }

    let mut processed_count = 0;
    while !current_layer.is_empty() {
        current_layer.sort();
        processed_count += current_layer.len();
        let mut next_layer = Vec::new();
        
        for u in &current_layer {
            if let Some(dependents) = graph.reverse_deps.get(u) {
                for v in dependents {
                    let count = indegree.get_mut(v).unwrap();
                    *count -= 1;
                    if *count == 0 {
                        next_layer.push(v.clone());
                    }
                }
            }
        }
        layers.push(std::mem::replace(&mut current_layer, next_layer));
    }

    if processed_count != graph.nodes.len() {
        return Err("Cycle detected in dependency graph".into());
    }

    Ok(layers)
}

pub fn downstream_of(changed: &std::collections::HashSet<String>, graph: &ChunkGraph) -> std::collections::HashSet<String> {
    let mut impacted = changed.clone();
    let mut stack: Vec<String> = changed.iter().cloned().collect();

    while let Some(u) = stack.pop() {
        if let Some(dependents) = graph.reverse_deps.get(&u) {
            for v in dependents {
                if impacted.insert(v.clone()) {
                    stack.push(v.clone());
                }
            }
        }
    }
    impacted
}

pub fn upstream_of(changed: &std::collections::HashSet<String>, graph: &ChunkGraph) -> std::collections::HashSet<String> {
    let mut dependencies = changed.clone();
    let mut stack: Vec<String> = changed.iter().cloned().collect();

    while let Some(u) = stack.pop() {
        if let Some(deps) = graph.deps.get(&u) {
            for v in deps {
                if dependencies.insert(v.clone()) {
                    stack.push(v.clone());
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

    let selectors = parse_selectors(&chunk.body);
    debug_log(&format!(
        "Assembling prompt for chunk: {}, selectors found: {}",
        chunk.id,
        selectors.len()
    ));

    let mut prompt_parts = Vec::new();

    for selector in &selectors {
        match &selector.kind {
            SelectorKind::ChunkOutput { id } => {
                if let Some(output) = outputs.get(id) {
                    prompt_parts.push(output.clone());
                } else {
                    debug_log(&format!("Missing output for id: {}", id));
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

    let mut final_prompt = String::new();
    for (i, part) in prompt_parts.iter().enumerate() {
        final_prompt.push_str(part.trim());
        if i < prompt_parts.len() - 1 && !part.trim().is_empty() {
            final_prompt.push_str("\n\n");
        }
    }

    Ok(final_prompt)
}

pub fn collect_literal_outputs(chunks: &[CplxChunk]) -> std::collections::HashMap<String, String> {
    let mut literal_map = std::collections::HashMap::new();
    let mut literal_chunks: Vec<&CplxChunk> = chunks
        .iter()
        .filter(|c| c.kind == "literal")
        .collect();

    literal_chunks.sort_by(|a, b| a.id.cmp(&b.id));

    for chunk in literal_chunks {
        literal_map.insert(chunk.id.clone(), chunk.body.clone());
    }

    literal_map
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

    if !changed_ids.is_empty() {
        debug_log(&format!("Detected changed chunks: {}", changed_ids.join(", ")));
    }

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
        debug_log(&format!("Chunks missing output cache: {}", missing_output_ids.join(", ")));
        changed_ids.extend(missing_output_ids);
        changed_ids.sort();
        changed_ids.dedup();
    }

    let changed_set: std::collections::HashSet<String> = changed_ids.iter().cloned().collect();
    let downstream = downstream_of(&changed_set, graph);
    let impacted_set = upstream_of(&downstream, graph);

    let mut impacted_ids: Vec<String> = impacted_set.iter().cloned().collect();
    impacted_ids.sort();
    debug_log(&format!("Total impacted chunks: {}", impacted_ids.join(", ")));

    let filtered_execution_order: Vec<String> = topo_order
        .iter()
        .filter(|id| impacted_set.contains(*id))
        .cloned()
        .collect();

    debug_log(&format!("Final execution order: {}", filtered_execution_order.join(", ")));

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

pub fn load_dotenv(path: &std::path::PathBuf) -> std::result::Result<(), Box<dyn std::error::Error>> {
    if !path.exists() {
        return Ok(());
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

        if let Some((key, value)) = entry.split_once('=') {
            let key = key.trim();
            let mut value = value.trim();

            if (value.starts_with('"') && value.ends_with('"')) || (value.starts_with('\'') && value.ends_with('\'')) {
                if value.len() >= 2 {
                    value = &value[1..value.len() - 1];
                }
            }

            if !key.is_empty() && std::env::var_os(key).is_none() {
                std::env::set_var(key, value);
            }
        }
    }

    Ok(())
}

pub fn load_output_cache(store_dir: &std::path::PathBuf) -> Result<std::collections::HashMap<String, String>, Box<dyn std::error::Error>> {
    let cache_path = store_dir.join("outputs.json");
    if !cache_path.exists() {
        return Ok(std::collections::HashMap::new());
    }
    let file = std::fs::File::open(cache_path)?;
    let reader = std::io::BufReader::new(file);
    let cache = serde_json::from_reader(reader)?;
    Ok(cache)
}

pub fn save_output_cache(store_dir: &std::path::PathBuf, outputs: &std::collections::HashMap<String, String>) -> Result<(), Box<dyn std::error::Error>> {
    std::fs::create_dir_all(store_dir)?;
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
    for chunk in chunks {
        if chunk.kind == "stitch" {
            let selectors = parse_selectors(&chunk.body);
            let mut resolved_parts = Vec::new();

            for selector in selectors {
                match &selector.kind {
                    SelectorKind::ChunkOutput { id } => {
                        let val = outputs.get(id).ok_or_else(|| {
                            format!("Missing output for chunk id: {} referenced in stitch: {}", id, chunk.id)
                        })?;
                        resolved_parts.push(val.as_str());
                    }
                    SelectorKind::ChunkInput { id } => {
                        let source_chunk = chunks.iter().find(|c| &c.id == id).ok_or_else(|| {
                            format!("Missing source chunk id: {} referenced in stitch: {}", id, chunk.id)
                        })?;
                        resolved_parts.push(source_chunk.body.as_str());
                    }
                }
            }

            let mut stitched = resolved_parts.join("\n\n").trim().to_string();
            if !stitched.is_empty() {
                stitched.push('\n');
            }
            outputs.insert(chunk.id.clone(), stitched);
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
        let trimmed_body = chunk.body.trim();
        if !trimmed_body.is_empty() {
            parts.push(trimmed_body);
        }
    }

    let mut result = parts.join("\n\n");
    result = result.trim().to_string();
    
    if !result.is_empty() {
        result.push('\n');
    }

    Ok(result)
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
    out_dir: &PathBuf,
    store_dir: &PathBuf,
) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let bridge_path = store_dir.join("bridge.yaml");
    let mut yaml = String::new();

    yaml.push_str("defaults:\n");
    yaml.push_str(&format!("  out_dir: \"{}\"\n", out_dir.display()));
    yaml.push_str(&format!("  store_dir: \"{}\"\n", store_dir.display()));
    yaml.push_str("  strip_code_fences: true\n");

    yaml.push_str("nodes:\n");
    yaml.push_str("  - id: \"main\"\n");
    yaml.push_str("    target: \"output.txt\"\n");
    yaml.push_str("    chunks:\n");

    for chunk in chunks {
        yaml.push_str(&format!("      - id: \"{}\"\n", chunk.id));
        yaml.push_str(&format!("        type: \"{}\"\n", chunk.kind));
        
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
            if line.is_empty() {
                yaml.push_str("          \n");
            } else {
                yaml.push_str("          ");
                yaml.push_str(line);
                yaml.push_str("\n");
            }
        }
    }

    write_output_file(&bridge_path, &yaml)?;
    Ok(bridge_path)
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
        
        let result = sha2::Digest::finalize(hasher);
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
    if !store_dir.exists() {
        std::fs::create_dir_all(store_dir)?;
    }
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
) -> Result<
    (
        std::collections::HashMap<String, String>,
        std::collections::HashMap<String, String>,
    ),
    Box<dyn std::error::Error>,
> {
    let mut chunk_map = std::collections::HashMap::new();
    for chunk in chunks {
        chunk_map.insert(chunk.id.clone(), chunk);
    }

    let mut outputs = initial_outputs.clone();
    let mut prompts = std::collections::HashMap::new();

    let client = reqwest::blocking::Client::new();

    for id in execution_order {
        let chunk = chunk_map
            .get(id)
            .ok_or_else(|| format!("Chunk {} not found in map", id))?;

        debug_log(&format!(
            "Processing chunk: {} (kind: {}), existing output: {}",
            id,
            chunk.kind,
            outputs.contains_key(id)
        ));

        if chunk.kind == "prompt" {
            let assembled = assemble_prompt(chunk, &chunk_map, &outputs)?;
            prompts.insert(id.clone(), assembled.clone());

            if !api_base.is_empty() {
                let api_key = std::env::var("LITELLM_API_KEY")
                    .map_err(|_| "LITELLM_API_KEY environment variable is required when api_base is set")?;

                let url = format!("{}/v1/chat/completions", api_base.trim_end_matches('/'));
                
                let body = serde_json::json!({
                    "model": model,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "messages": [{"role": "user", "content": assembled}]
                });

                let response = client
                    .post(url)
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
    let cli = Cli::parse();

    let result = match cli.command {
        Commands::Build(opts) => handle_build(&opts),
        Commands::Graph(opts) => handle_graph(&opts),
        Commands::Version(opts) => handle_version(&opts),
    };

    if let Err(err) = result {
        eprintln!("Error: {}", err);
        process::exit(1);
    }
}
