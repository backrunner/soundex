//! Local HTTP/WebSocket API server for SoundEx Audio Lab and blinded ABX evaluation.

pub mod abx;
pub mod analysis;
pub mod error;
pub mod presets;
pub mod routes;
pub mod samples;
pub mod state;

use std::path::PathBuf;
use std::sync::Arc;

use axum::Router;

pub use state::AppState;

/// Configuration for building the workbench router and server instance.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub repo_root: PathBuf,
    pub abx_root: PathBuf,
    pub static_dir: Option<PathBuf>,
}

/// Build shared state and configured Axum router.
pub fn create_app(config: ServerConfig) -> (Arc<AppState>, Router) {
    let state = Arc::new(AppState::new(config.repo_root, config.abx_root));
    let router = routes::build_router(Arc::clone(&state), config.static_dir);
    (state, router)
}
