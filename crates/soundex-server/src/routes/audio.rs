//! Audio preset, upload, and built-in/local sample endpoints.

use std::sync::Arc;

use axum::{
    extract::{Multipart, State},
    Json,
};
use serde::{Deserialize, Serialize};
use soundex_core::SoundExConfig;
use soundex_io::{decode_bytes, decode_file, ensure_supported_rate, DecodedAudio};

use crate::error::ApiError;
use crate::presets;
use crate::samples;
use crate::state::{AppState, LoadedTrack};

#[derive(Serialize)]
pub struct TrackSummaryResponse {
    pub track_id: String,
    pub name: String,
    pub codec: String,
    pub sample_rate: u32,
    pub channels: u16,
    pub source_sample_rate: u32,
    pub source_channels: u16,
    pub total_frames: usize,
    pub duration_secs: f32,
    pub detected_bandwidth_hz: f32,
    pub enhancement_ratio: f32,
    pub resampled: bool,
}

#[derive(Deserialize)]
pub struct LoadSampleRequest {
    pub sample_id: String,
}

pub async fn list_presets(State(state): State<Arc<AppState>>) -> Json<Vec<presets::PresetInfo>> {
    Json(presets::list_presets(&state.repo_root))
}

pub async fn list_samples(State(state): State<Arc<AppState>>) -> Json<Vec<samples::SampleEntry>> {
    let guard = state.samples.read().expect("samples lock poisoned");
    Json(guard.iter().map(|s| (**s).clone()).collect())
}

pub async fn upload_audio(
    State(state): State<Arc<AppState>>,
    mut multipart: Multipart,
) -> Result<Json<TrackSummaryResponse>, ApiError> {
    let mut file_bytes: Option<Vec<u8>> = None;
    let mut filename = String::from("uploaded-audio");

    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|e| ApiError::bad_request(format!("Multipart error: {e}")))?
    {
        let field_name = field.name().unwrap_or("");
        if field_name == "file" || file_bytes.is_none() {
            if let Some(fname) = field.file_name() {
                filename = fname.to_string();
            }
            let bytes = field
                .bytes()
                .await
                .map_err(|e| ApiError::bad_request(format!("Failed reading uploaded file: {e}")))?;
            if !bytes.is_empty() {
                file_bytes = Some(bytes.to_vec());
            }
        }
    }

    let bytes = file_bytes.ok_or_else(|| ApiError::bad_request("No audio file uploaded"))?;
    let ext = std::path::Path::new(&filename)
        .extension()
        .and_then(|e| e.to_str())
        .map(ToString::to_string);

    let loaded = tokio::task::spawn_blocking(move || -> anyhow::Result<DecodedAudio> {
        let decoded = decode_bytes(&bytes, ext.as_deref())?;
        ensure_supported_rate(decoded, 48_000)
    })
    .await
    .map_err(|e| ApiError::internal(format!("Upload decode task aborted: {e}")))??;

    Ok(Json(register_track(&state, filename, loaded).await?))
}

pub async fn load_sample(
    State(state): State<Arc<AppState>>,
    Json(req): Json<LoadSampleRequest>,
) -> Result<Json<TrackSummaryResponse>, ApiError> {
    let entry = {
        let guard = state.samples.read().expect("samples lock poisoned");
        guard.iter().find(|s| s.id == req.sample_id).cloned()
    }
    .ok_or_else(|| ApiError::not_found(format!("Unknown sample_id: {}", req.sample_id)))?;

    let (name, decoded) = if let Some(path) = entry.disk_path.clone() {
        let label = entry.label.clone();
        let audio = tokio::task::spawn_blocking(move || -> anyhow::Result<DecodedAudio> {
            let decoded = decode_file(&path)?;
            ensure_supported_rate(decoded, 48_000)
        })
        .await
        .map_err(|e| ApiError::internal(format!("Sample decode task aborted: {e}")))??;
        (label, audio)
    } else {
        let sid = entry.id.clone();
        let (samples_vec, sr, ch, label) = samples::synthesize_diagnostic_clip(&sid)
            .ok_or_else(|| ApiError::not_found(format!("Synthetic sample missing: {sid}")))?;
        (
            label,
            DecodedAudio {
                samples: samples_vec,
                sample_rate: sr,
                channels: ch,
                source_sample_rate: sr,
                source_channels: ch,
                codec: "pcm_f32".to_string(),
            },
        )
    };

    Ok(Json(register_track(&state, name, decoded).await?))
}

async fn register_track(
    state: &Arc<AppState>,
    name: String,
    decoded: DecodedAudio,
) -> Result<TrackSummaryResponse, ApiError> {
    let track_id = state.next_id("trk");
    let resampled = decoded.sample_rate != decoded.source_sample_rate;
    let total_frames = decoded.samples.len() / decoded.channels as usize;
    let duration_secs = total_frames as f32 / decoded.sample_rate as f32;

    let samples_arc = Arc::new(decoded.samples);
    let sr = decoded.sample_rate;
    let ch = decoded.channels;
    let samples_for_analyze = Arc::clone(&samples_arc);

    let analysis = tokio::task::spawn_blocking(move || {
        let mut cfg = SoundExConfig::default()
            .sample_rate(sr)
            .channels(ch)
            .fft_size(256)
            .hop_size(128)
            .bypass_threshold_db(-60.0);
        cfg.min_bandwidth_ratio = 0.85;
        soundex_core::analyze_buffer(&cfg, &samples_for_analyze)
    })
    .await
    .map_err(|e| ApiError::internal(format!("Analyze task aborted: {e}")))??;

    let track = state.store_track(LoadedTrack {
        id: track_id.clone(),
        name: name.clone(),
        codec: decoded.codec.clone(),
        sample_rate: sr,
        channels: ch,
        source_sample_rate: decoded.source_sample_rate,
        source_channels: decoded.source_channels,
        samples: samples_arc,
        detected_bandwidth_hz: analysis.detected_bandwidth_hz,
        enhancement_ratio: analysis.enhancement_ratio(),
    });

    Ok(TrackSummaryResponse {
        track_id: track.id.clone(),
        name: track.name.clone(),
        codec: track.codec.clone(),
        sample_rate: track.sample_rate,
        channels: track.channels,
        source_sample_rate: track.source_sample_rate,
        source_channels: track.source_channels,
        total_frames,
        duration_secs,
        detected_bandwidth_hz: track.detected_bandwidth_hz,
        enhancement_ratio: track.enhancement_ratio,
        resampled,
    })
}
