//! Blinded ABX listening pack endpoints preserving strict server-side blinding.

use std::sync::Arc;

use axum::{
    extract::{Path, State},
    http::{header, StatusCode},
    response::IntoResponse,
    Json,
};

use crate::abx::{
    list_blind_packs, load_session_draft, resolve_trial_audio_path, save_session_draft,
    submit_and_optionally_unblind, AbxSessionDraft, AbxSubmitRequest, AbxSubmitResponse,
    BlindPackSummary,
};
use crate::error::ApiError;
use crate::state::AppState;

pub async fn get_packs(
    State(state): State<Arc<AppState>>,
) -> Result<Json<Vec<BlindPackSummary>>, ApiError> {
    let abx_root = state.abx_root.clone();
    let packs = tokio::task::spawn_blocking(move || list_blind_packs(&abx_root))
        .await
        .map_err(|e| ApiError::internal(format!("ABX pack scan failed: {e}")))??;
    Ok(Json(packs))
}

pub async fn get_trial_audio(
    State(state): State<Arc<AppState>>,
    Path((pack_id, trial_id, file)): Path<(String, String, String)>,
) -> Result<impl IntoResponse, ApiError> {
    let path = resolve_trial_audio_path(&state.abx_root, &pack_id, &trial_id, &file)?;
    let bytes = tokio::fs::read(&path)
        .await
        .map_err(|e| ApiError::internal(format!("Failed reading {}: {e}", path.display())))?;
    Ok((
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, "audio/wav"),
            (header::CACHE_CONTROL, "private, max-age=3600"),
        ],
        bytes,
    ))
}

pub async fn get_session(
    State(state): State<Arc<AppState>>,
    Path(pack_id): Path<String>,
) -> Result<Json<AbxSessionDraft>, ApiError> {
    let abx_root = state.abx_root.clone();
    let draft = tokio::task::spawn_blocking(move || load_session_draft(&abx_root, &pack_id))
        .await
        .map_err(|e| ApiError::internal(format!("Session read failed: {e}")))??;
    Ok(Json(draft))
}

pub async fn put_session(
    State(state): State<Arc<AppState>>,
    Path(pack_id): Path<String>,
    Json(draft): Json<AbxSessionDraft>,
) -> Result<Json<AbxSessionDraft>, ApiError> {
    let abx_root = state.abx_root.clone();
    let saved = tokio::task::spawn_blocking(move || save_session_draft(&abx_root, &pack_id, draft))
        .await
        .map_err(|e| ApiError::internal(format!("Session save failed: {e}")))??;
    Ok(Json(saved))
}

pub async fn submit_session(
    State(state): State<Arc<AppState>>,
    Path(pack_id): Path<String>,
    Json(req): Json<AbxSubmitRequest>,
) -> Result<Json<AbxSubmitResponse>, ApiError> {
    let abx_root = state.abx_root.clone();
    let resp = tokio::task::spawn_blocking(move || {
        submit_and_optionally_unblind(&abx_root, &pack_id, &req)
    })
    .await
    .map_err(|e| ApiError::internal(format!("ABX submission failed: {e}")))??;
    Ok(Json(resp))
}
