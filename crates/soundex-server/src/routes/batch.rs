//! One-shot Batch processing endpoints and WAV export.

use std::sync::Arc;
use std::time::Instant;

use axum::{
    extract::{Path, Query, State},
    http::{header, StatusCode},
    response::IntoResponse,
    Json,
};
use serde::{Deserialize, Serialize};
use soundex_core::SoundExProcessor;
use soundex_io::{encode_wav_bytes, WavBitDepth};

use crate::analysis::{analyze_batch_pair, BatchAnalysisReport};
use crate::error::ApiError;
use crate::presets;
use crate::state::{AppState, BatchJob};

#[derive(Deserialize)]
pub struct BatchProcessRequest {
    pub track_id: String,
    pub preset_id: String,
}

#[derive(Serialize)]
pub struct BatchProcessResponse {
    pub job_id: String,
    pub track_id: String,
    pub track_name: String,
    pub preset: presets::PresetInfo,
    pub sample_rate: u32,
    pub channels: u16,
    pub total_frames: usize,
    pub duration_secs: f64,
    pub elapsed_ms: f64,
    pub rtf: f64,
    pub ms_per_hop_mean: f64,
    pub detected_bandwidth_hz: f32,
    pub enhancement_ratio: f32,
    pub report: BatchAnalysisReport,
}

#[derive(Deserialize)]
pub struct AudioDownloadQuery {
    #[serde(default)]
    pub depth: Option<String>,
    #[serde(default)]
    pub download: Option<u8>,
}

pub async fn process_batch(
    State(state): State<Arc<AppState>>,
    Json(req): Json<BatchProcessRequest>,
) -> Result<Json<BatchProcessResponse>, ApiError> {
    let track = state
        .get_track(&req.track_id)
        .ok_or_else(|| ApiError::not_found(format!("Unknown track_id: {}", req.track_id)))?;
    let (config, preset) = presets::build_config(
        &state.repo_root,
        &req.preset_id,
        track.sample_rate,
        track.channels,
    )?;

    let dry_arc = Arc::clone(&track.samples);
    let sr = track.sample_rate;
    let ch = track.channels as usize;
    let total_frames = dry_arc.len() / ch;
    let hop_count = total_frames.div_ceil(128).max(1);

    let (wet_vec, elapsed_ms) =
        tokio::task::spawn_blocking(move || -> anyhow::Result<(Vec<f32>, f64)> {
            let mut processor = SoundExProcessor::new(config)?;
            let started = Instant::now();
            let wet = processor.process_buffer(&dry_arc)?;
            let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
            Ok((wet, elapsed_ms))
        })
        .await
        .map_err(|e| ApiError::internal(format!("Batch processing task aborted: {e}")))??;

    let wet_arc = Arc::new(wet_vec);
    let dry_for_report = Arc::clone(&track.samples);
    let wet_for_report = Arc::clone(&wet_arc);

    let (delta_arc, report) = tokio::task::spawn_blocking(move || {
        let delta: Vec<f32> = wet_for_report
            .iter()
            .zip(dry_for_report.iter())
            .map(|(w, d)| (w - d).clamp(-1.0, 1.0))
            .collect();
        let report = analyze_batch_pair(&dry_for_report, &wet_for_report, sr, ch);
        (Arc::new(delta), report)
    })
    .await
    .map_err(|e| ApiError::internal(format!("Batch analysis task aborted: {e}")))?;

    let duration_secs = total_frames as f64 / sr as f64;
    let rtf = if duration_secs > 0.0 {
        (elapsed_ms / 1000.0) / duration_secs
    } else {
        0.0
    };
    let ms_per_hop_mean = elapsed_ms / hop_count as f64;

    let job_id = state.next_id("job");
    state.store_batch_job(BatchJob {
        job_id: job_id.clone(),
        track_id: track.id.clone(),
        preset_id: preset.id.clone(),
        sample_rate: sr,
        channels: track.channels,
        dry: Arc::clone(&track.samples),
        wet: wet_arc,
        delta: delta_arc,
        report: report.clone(),
    });

    Ok(Json(BatchProcessResponse {
        job_id,
        track_id: track.id.clone(),
        track_name: track.name.clone(),
        preset,
        sample_rate: sr,
        channels: track.channels,
        total_frames,
        duration_secs,
        elapsed_ms,
        rtf,
        ms_per_hop_mean,
        detected_bandwidth_hz: track.detected_bandwidth_hz,
        enhancement_ratio: track.enhancement_ratio,
        report,
    }))
}

pub async fn get_batch_audio(
    State(state): State<Arc<AppState>>,
    Path((job_id, kind)): Path<(String, String)>,
    Query(query): Query<AudioDownloadQuery>,
) -> Result<impl IntoResponse, ApiError> {
    let job = state
        .get_batch_job(&job_id)
        .ok_or_else(|| ApiError::not_found(format!("Unknown batch job: {job_id}")))?;

    let depth: WavBitDepth = match query.depth.as_deref() {
        Some(raw) => raw
            .parse()
            .map_err(|e: anyhow::Error| ApiError::bad_request(e.to_string()))?,
        None => WavBitDepth::Bits16,
    };

    let samples = match kind.as_str() {
        "dry" => Arc::clone(&job.dry),
        "wet" => Arc::clone(&job.wet),
        "delta" => Arc::clone(&job.delta),
        other => {
            return Err(ApiError::bad_request(format!(
                "Invalid batch audio kind `{other}` (expected dry, wet, or delta)"
            )))
        }
    };

    let sr = job.sample_rate;
    let ch = job.channels;
    let wav_bytes = tokio::task::spawn_blocking(move || encode_wav_bytes(&samples, sr, ch, depth))
        .await
        .map_err(|e| ApiError::internal(format!("WAV encode task failed: {e}")))??;

    let disposition = if query.download.unwrap_or(0) == 1 {
        format!(
            "attachment; filename=\"soundex-{}-{}-{}.wav\"",
            job.preset_id,
            kind,
            depth.as_str()
        )
    } else {
        "inline".to_string()
    };

    Ok((
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, "audio/wav".to_string()),
            (header::CONTENT_DISPOSITION, disposition),
            (header::CACHE_CONTROL, "private, max-age=300".to_string()),
        ],
        wav_bytes,
    ))
}
