//! CLI entry point for `soundex-server`.

use std::net::SocketAddr;
use std::path::PathBuf;

use anyhow::Context;
use clap::Parser;
use soundex_server::{create_app, ServerConfig};

#[derive(Parser, Debug)]
#[command(name = "soundex-server", version, about)]
struct Args {
    /// Socket bind address (or set SOUNDEX_SERVER_BIND)
    #[arg(long)]
    bind: Option<SocketAddr>,

    /// Repository root directory containing `data/preserved` and `data/runs` (or SOUNDEX_REPO_ROOT)
    #[arg(long)]
    repo_root: Option<PathBuf>,

    /// Optional ABX packs root override (defaults to `<repo_root>/data/runs`, or SOUNDEX_ABX_ROOT)
    #[arg(long)]
    abx_root: Option<PathBuf>,

    /// Optional pre-built SvelteKit static directory to serve alongside `/api/*` (or SOUNDEX_STATIC_DIR)
    #[arg(long)]
    static_dir: Option<PathBuf>,
}

fn default_repo_root() -> PathBuf {
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    if cwd.join("Cargo.toml").is_file() && cwd.join("crates").is_dir() {
        return cwd;
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap_or(cwd)
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let args = Args::parse();
    let bind: SocketAddr = args
        .bind
        .or_else(|| {
            std::env::var("SOUNDEX_SERVER_BIND")
                .ok()
                .and_then(|s| s.parse().ok())
        })
        .unwrap_or_else(|| "127.0.0.1:4780".parse().expect("valid default socket"));
    let repo_root = args
        .repo_root
        .or_else(|| std::env::var_os("SOUNDEX_REPO_ROOT").map(PathBuf::from))
        .unwrap_or_else(default_repo_root);
    let abx_root = args
        .abx_root
        .or_else(|| std::env::var_os("SOUNDEX_ABX_ROOT").map(PathBuf::from))
        .unwrap_or_else(|| repo_root.join("data/runs"));
    let static_dir = args
        .static_dir
        .or_else(|| std::env::var_os("SOUNDEX_STATIC_DIR").map(PathBuf::from));

    let (_, app) = create_app(ServerConfig {
        repo_root: repo_root.clone(),
        abx_root: abx_root.clone(),
        static_dir,
    });

    let listener = tokio::net::TcpListener::bind(bind)
        .await
        .with_context(|| format!("Failed to bind {bind}"))?;
    log::info!(
        "soundex-server listening on http://{} (repo={}, abx={})",
        bind,
        repo_root.display(),
        abx_root.display()
    );

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .context("Server error")?;
    Ok(())
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
    log::info!("Shutdown signal received, closing soundex-server.");
}
