// Complix CLI driver — entry point, argument parsing, and command orchestration

pub mod errors;
pub mod executor;
pub mod graph;
pub mod parser;
pub mod state;
pub mod types;
pub mod writer;

use crate::types::ProjectConfig;
use clap::{Parser, Subcommand};
use std::path::PathBuf;
use std::time::Instant;

// ---------------------------------------------------------------------------
// 7.1 — CLI structure with clap
// ---------------------------------------------------------------------------

/// Complix: a deterministic build system for LLM-assisted software development.
#[derive(Parser, Debug)]
#[command(name = "complix", version, about)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Compile .cplx specs into source code files.
    Build(BuildArgs),
    /// Remove generated output and build cache.
    Clean(CleanArgs),
}

#[derive(clap::Args, Debug)]
struct BuildArgs {
    /// Default LLM model name (e.g., "gpt-4o").
    #[arg(long, default_value = "gpt-4o")]
    model: String,

    /// Default temperature for LLM calls (0.0-2.0).
    #[arg(long, default_value_t = 0.2)]
    temp: f32,

    /// Specs input directory.
    #[arg(long, default_value = "specs")]
    specs_dir: PathBuf,

    /// Output directory.
    #[arg(long, default_value = "out")]
    out_dir: PathBuf,

    /// LLM API base URL override.
    #[arg(long)]
    api_base: Option<String>,

    /// Ignore cache, rebuild everything.
    #[arg(long)]
    force: bool,
}

#[derive(clap::Args, Debug)]
struct CleanArgs {
    /// Wipe entire .complix/ directory and out/ (not just store.json).
    #[arg(long)]
    all: bool,

    /// Output directory.
    #[arg(long, default_value = "out")]
    out_dir: PathBuf,
}

// ---------------------------------------------------------------------------
// 7.2 — main() entry point
// ---------------------------------------------------------------------------

#[tokio::main]
async fn main() {
    // Load .env file (non-fatal if missing).
    dotenvy::dotenv().ok();

    // Initialize tracing subscriber.
    // Verbosity controlled by COMPLIX_LOG env var (default: info).
    let env_filter = tracing_subscriber::EnvFilter::try_from_env("COMPLIX_LOG")
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"));

    tracing_subscriber::fmt()
        .with_env_filter(env_filter)
        .with_target(false)
        .init();

    // Parse CLI args.
    let cli = Cli::parse();

    // Dispatch to the appropriate handler.
    let result = match cli.command {
        Commands::Build(args) => handle_build(args).await,
        Commands::Clean(args) => handle_clean(args),
    };

    if let Err(e) = result {
        tracing::error!("{e}");
        std::process::exit(1);
    }
}

// ---------------------------------------------------------------------------
// 7.3 — handle_build orchestration
// ---------------------------------------------------------------------------

async fn handle_build(args: BuildArgs) -> anyhow::Result<()> {
    let start = Instant::now();

    // Step 1: Build ProjectConfig from CLI args + env vars.
    let api_key = std::env::var("COMPLIX_API_KEY").unwrap_or_default();
    let api_base = args
        .api_base
        .or_else(|| std::env::var("COMPLIX_API_BASE").ok())
        .unwrap_or_else(|| "http://localhost:4000".to_string());

    let cache_dir = PathBuf::from(".complix");

    let project_config = ProjectConfig {
        api_key,
        api_base,
        default_model: args.model,
        default_temperature: args.temp,
        specs_dir: args.specs_dir.clone(),
        out_dir: args.out_dir.clone(),
        cache_dir: cache_dir.clone(),
    };

    // Step 2: Validate specs dir exists.
    if !args.specs_dir.exists() {
        anyhow::bail!(
            "specs directory '{}' does not exist",
            args.specs_dir.display()
        );
    }

    // Step 3: Create out dir and cache dir.
    std::fs::create_dir_all(&args.out_dir)?;
    std::fs::create_dir_all(&cache_dir)?;

    // Step 4: Parse all .cplx specs.
    tracing::info!("parsing specs from {}...", args.specs_dir.display());
    let chunks = parser::parse_all_specs(&args.specs_dir)?;

    if chunks.is_empty() {
        tracing::warn!("no chunks found in specs directory — nothing to build");
        return Ok(());
    }

    let num_chunks = chunks.len();
    tracing::info!("found {} chunks", num_chunks);

    // Step 5: Build the dependency graph.
    tracing::info!("building dependency graph...");
    let (graph, _id_to_node) = graph::build_graph(chunks)?;

    // Step 6: Validate the graph (cycle detection) — returns topological order.
    let topo_order = graph::validate_graph(&graph)?;

    // Step 7: Compute depth levels for parallel execution.
    let depth_levels = graph::compute_depth_levels(&graph, &topo_order);

    // Step 8: Load the build store (or empty if --force).
    let store = if args.force {
        tracing::info!("--force: ignoring cache, rebuilding everything");
        types::BuildStore::new()
    } else {
        types::BuildStore::load(&cache_dir)?
    };

    // Step 9: Compute content hashes for all nodes.
    let current_hashes = state::compute_node_hashes(&graph, &topo_order);

    // Step 10: Determine dirty nodes.
    let dirty_nodes =
        state::find_dirty_nodes(&graph, &topo_order, &current_hashes, &store, args.force);

    let num_dirty = dirty_nodes.len();
    let num_cached = num_chunks - num_dirty;
    tracing::info!(
        "{num_chunks} chunks parsed, {num_dirty} dirty, {num_cached} cached"
    );

    // Step 11: Execute dirty nodes.
    let updated_store = executor::execute_build(
        &graph,
        &depth_levels,
        &dirty_nodes,
        store,
        &current_hashes,
        &project_config,
    )
    .await?;

    // Step 12: Write output files.
    let written_files = writer::write_outputs(&graph, &updated_store, &args.out_dir)?;

    // Step 13: Clean stale files from the output directory.
    writer::clean_stale_files(&args.out_dir, &written_files)?;

    // Step 14: Persist the updated store.
    updated_store.save(&cache_dir)?;

    // Step 15: Log completion.
    let duration = start.elapsed();
    tracing::info!(
        "build complete. {} files written in {:.2}s",
        written_files.len(),
        duration.as_secs_f64()
    );

    Ok(())
}

// ---------------------------------------------------------------------------
// 7.4 — handle_clean
// ---------------------------------------------------------------------------

fn handle_clean(args: CleanArgs) -> anyhow::Result<()> {
    let cache_dir = PathBuf::from(".complix");

    tracing::info!("cleaning build artifacts...");
    writer::clean(&args.out_dir, &cache_dir, args.all)?;
    tracing::info!("clean complete");

    Ok(())
}
