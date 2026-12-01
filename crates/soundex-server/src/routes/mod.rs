//! Router assembly and health check handler.

pub mod abx;
pub mod audio;
pub mod batch;
pub mod stream;

use std::path::PathBuf;
use std::sync::Arc;

use axum::{
    extract::{DefaultBodyLimit, State},
    routing::{get, post},
    Json, Router,
};
use serde::Serialize;
use tower_http::{
    cors::{Any, CorsLayer},
    services::{ServeDir, ServeFile},
    trace::TraceLayer,
};

use crate::presets;
use crate::state::AppState;

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    version: &'static str,
    default_preset: String,
    abx_pack_count: usize,
}

async fn health(State(state): State<Arc<AppState>>) -> Json<HealthResponse> {
    let abx_pack_count = crate::abx::list_blind_packs(&state.abx_root)
        .map(|p| p.len())
        .unwrap_or(0);
    Json(HealthResponse {
        status: "ok",
        version: env!("CARGO_PKG_VERSION"),
        default_preset: presets::default_preset_id(&state.repo_root),
        abx_pack_count,
    })
}

/// Build the complete Axum router with CORS, multipart body limit, API routes, and optional static SPA fallback.
pub fn build_router(state: Arc<AppState>, static_dir: Option<PathBuf>) -> Router {
    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods(Any)
        .allow_headers(Any);

    let api = Router::new()
        .route("/api/health", get(health))
        .route("/api/presets", get(audio::list_presets))
        .route("/api/audio/samples", get(audio::list_samples))
        .route("/api/audio/upload", post(audio::upload_audio))
        .route("/api/audio/load-sample", post(audio::load_sample))
        .route("/api/stream/ws", get(stream::ws_handler))
        .route("/api/batch/process", post(batch::process_batch))
        .route(
            "/api/batch/audio/{job_id}/{kind}",
            get(batch::get_batch_audio),
        )
        .route("/api/abx/packs", get(abx::get_packs))
        .route(
            "/api/abx/packs/{id}/audio/{trial}/{file}",
            get(abx::get_trial_audio),
        )
        .route(
            "/api/abx/packs/{id}/session",
            get(abx::get_session).put(abx::put_session),
        )
        .route("/api/abx/packs/{id}/submit", post(abx::submit_session))
        .layer(DefaultBodyLimit::max(256 * 1024 * 1024))
        .with_state(state);

    let router = if let Some(dir) = static_dir {
        let index = dir.join("index.html");
        api.fallback_service(ServeDir::new(dir).not_found_service(ServeFile::new(index)))
    } else {
        api
    };

    router.layer(cors).layer(TraceLayer::new_for_http())
}
