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

use std::error::Error;
use std::fmt::Display;
use std::process;

#[derive(Parser, Debug)]
#[clap(name = "complix", about = "Complix — a simple build system CLI driver")]
struct Cli {
    /// Path to the project configuration file
    #[clap(short, long, parse(from_os_str))]
    config: Option<PathBuf>,

    /// Increase verbosity
    #[clap(short, long, parse(from_occurrences))]
    verbose: u8,

    #[clap(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Run a build
    Build {
        /// Optional named target to build
        target: Option<String>,

        /// Number of parallel jobs to use
        #[clap(short, long)]
        jobs: Option<usize>,

        /// Do not actually run commands, just show what would be executed
        #[clap(long)]
        dry_run: bool,
    },

    /// Initialize a new project (create example config, directories)
    Init {
        /// Where to create the project; defaults to current directory
        #[clap(parse(from_os_str))]
        path: Option<PathBuf>,
    },

    /// Clean build artifacts
    Clean {
        /// Perform a deep clean (remove caches, state, etc.)
        #[clap(long)]
        deep: bool,
    },

    /// Validate the project configuration / build files without executing
    Check,

    /// Emit the resolved build graph (for inspection)
    Graph {
        /// Output file for the graph (defaults to stdout)
        #[clap(parse(from_os_str))]
        output: Option<PathBuf>,

        /// Format of the graph: dot | json
        #[clap(short, long, default_value = "dot")]
        format: String,
    },

    /// Inspect or manipulate internal state
    State {
        /// Dump the saved state to stdout
        #[clap(long)]
        dump: bool,
    },
}

fn main() {
    let cli = Cli::parse();

    // Determine config path (default to `complix.toml` if none provided)
    let config_path = cli
        .config
        .clone()
        .unwrap_or_else(|| PathBuf::from("complix.toml"));

    // Dispatch command
    let exit_code = match &cli.command {
        Commands::Build {
            target,
            jobs,
            dry_run,
        } => run_build(&config_path, target.as_deref(), *jobs, *dry_run, cli.verbose),

        Commands::Init { path } => run_init(path.as_ref()),

        Commands::Clean { deep } => run_clean(&config_path, *deep),

        Commands::Check => run_check(&config_path),

        Commands::Graph { output, format } => run_graph(&config_path, output.as_ref(), format),

        Commands::State { dump } => run_state(&config_path, *dump),
    };

    process::exit(exit_code);
}

fn print_err_and_exit<E: Display>(context: &str, err: E, code: i32) -> i32 {
    eprintln!("{}: {}", context, err);
    code
}

fn run_build(
    config_path: &PathBuf,
    target: Option<&str>,
    jobs: Option<usize>,
    dry_run: bool,
    verbosity: u8,
) -> i32 {
    println!("Loading project config from {}", config_path.display());
    let project: ProjectConfig = match parser::load_project_config(config_path) {
        Ok(p) => p,
        Err(e) => {
            return print_err_and_exit(
                "Failed to load project configuration",
                format!("{} (from {})", e, config_path.display()),
                2,
            )
        }
    };

    if verbosity > 0 {
        println!("Parsed project configuration: {:?}", project);
    }

    println!("Resolving build graph...");
    let build_graph = match graph::resolve_project_graph(&project) {
        Ok(g) => g,
        Err(e) => {
            return print_err_and_exit("Failed to resolve build graph", e, 3);
        }
    };

    if verbosity > 0 {
        println!("Resolved graph with {} nodes", build_graph.node_count());
    }

    println!("Loading build state...");
    let mut state = match state::load_state_for(&project) {
        Ok(s) => s,
        Err(e) => {
            return print_err_and_exit("Failed to load state", e, 4);
        }
    };

    let start = Instant::now();
    println!(
        "Starting build{}{}...",
        match target {
            Some(t) => format!(" target '{}'", t),
            None => String::new(),
        },
        if dry_run { " (dry run)" } else { "" }
    );

    let exec_result = executor::execute_build(&project, &build_graph, &mut state, executor::ExecuteOptions {
        target: target.map(|s| s.to_string()),
        jobs,
        dry_run,
        verbosity,
    });

    if let Err(e) = exec_result {
        return print_err_and_exit("Build failed", e, 5);
    }

    let duration = Instant::now() - start;
    println!("Build finished in {:.2?}", duration);

    if verbosity > 0 {
        println!("Persisting build state...");
    }

    if let Err(e) = state::save(&state) {
        return print_err_and_exit("Failed to save state", e, 6);
    }

    // Optionally write outputs (artifact manifests, summaries, etc.)
    if let Err(e) = writer::write_build_outputs(&project, &build_graph) {
        return print_err_and_exit("Failed to write build outputs", e, 7);
    }

    0
}

fn run_init(path: Option<&PathBuf>) -> i32 {
    let target_dir = path.cloned().unwrap_or_else(|| PathBuf::from("."));
    println!("Initializing Complix project in {}", target_dir.display());

    match parser::init_project_at(&target_dir) {
        Ok(_) => {
            println!("Project initialized at {}", target_dir.display());
            0
        }
        Err(e) => print_err_and_exit("Failed to initialize project", e, 10),
    }
}

fn run_clean(config_path: &PathBuf, deep: bool) -> i32 {
    println!("Loading project config from {}", config_path.display());
    let project = match parser::load_project_config(config_path) {
        Ok(p) => p,
        Err(e) => return print_err_and_exit("Failed to load project configuration", e, 12),
    };

    println!("Cleaning artifacts (deep = {})...", deep);
    match executor::clean_project(&project, deep) {
        Ok(summary) => {
            println!("Clean complete: {}", summary);
            0
        }
        Err(e) => print_err_and_exit("Clean failed", e, 13),
    }
}

fn run_check(config_path: &PathBuf) -> i32 {
    println!("Checking project configuration and build files...");

    match parser::load_project_config(config_path) {
        Ok(project) => {
            if let Err(e) = parser::validate_project(&project) {
                return print_err_and_exit("Project validation failed", e, 20);
            }

            if let Err(e) = graph::validate_project_graph(&project) {
                return print_err_and_exit("Graph validation failed", e, 21);
            }

            println!("Configuration and build files look good.");
            0
        }
        Err(e) => print_err_and_exit("Failed to load project configuration", e, 22),
    }
}

fn run_graph(config_path: &PathBuf, output: Option<&PathBuf>, format: &str) -> i32 {
    println!("Loading project config from {}", config_path.display());
    let project = match parser::load_project_config(config_path) {
        Ok(p) => p,
        Err(e) => return print_err_and_exit("Failed to load project configuration", e, 30),
    };

    println!("Resolving build graph...");
    let build_graph = match graph::resolve_project_graph(&project) {
        Ok(g) => g,
        Err(e) => return print_err_and_exit("Failed to resolve build graph", e, 31),
    };

    if let Some(path) = output {
        println!("Writing graph to {} as {}", path.display(), format);
        if let Err(e) = writer::write_graph(&build_graph, format, Some(path)) {
            return print_err_and_exit("Failed to write graph", e, 32);
        }
    } else {
        println!("Emitting graph to stdout as {}", format);
        if let Err(e) = writer::write_graph(&build_graph, format, None) {
            return print_err_and_exit("Failed to write graph to stdout", e, 33);
        }
    }

    0
}

fn run_state(config_path: &PathBuf, dump: bool) -> i32 {
    println!("Loading project config from {}", config_path.display());
    let project = match parser::load_project_config(config_path) {
        Ok(p) => p,
        Err(e) => return print_err_and_exit("Failed to load project configuration", e, 40),
    };

    let state = match state::load_state_for(&project) {
        Ok(s) => s,
        Err(e) => return print_err_and_exit("Failed to load state", e, 41),
    };

    if dump {
        println!("State dump:\n{}", state::format_state_for_display(&state));
    } else {
        println!("State loaded. Use --dump to print it.");
    }

    0
}

// The code above calls into the other crate modules (parser, graph, executor, state, writer).
// The functions used (names and signatures) are the expected public entry points for those
// modules. If you change the function names in those modules, update the calls here accordingly.
//
// This main file focuses on:
// - argument parsing and help text (clap)
// - top-level orchestration and simple error reporting
// - timing and verbosity
//
// Exit codes are small integers chosen to help callers and CI detect the failure category.