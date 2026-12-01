//! Shared server state storing uploaded tracks, batch results, and directory paths.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use crate::analysis::BatchAnalysisReport;
use crate::samples::SampleEntry;

/// Loaded and sample-rate normalized audio track kept in memory for Stream/Batch inspection.
#[derive(Debug, Clone)]
pub struct LoadedTrack {
    pub id: String,
    pub name: String,
    pub codec: String,
    pub sample_rate: u32,
    pub channels: u16,
    pub source_sample_rate: u32,
    pub source_channels: u16,
    pub samples: Arc<Vec<f32>>,
    pub detected_bandwidth_hz: f32,
    pub enhancement_ratio: f32,
}

/// Cached Batch Mode output buffers for playback and WAV download.
#[derive(Debug, Clone)]
pub struct BatchJob {
    pub job_id: String,
    pub track_id: String,
    pub preset_id: String,
    pub sample_rate: u32,
    pub channels: u16,
    pub dry: Arc<Vec<f32>>,
    pub wet: Arc<Vec<f32>>,
    pub delta: Arc<Vec<f32>>,
    pub report: BatchAnalysisReport,
}

/// Shared application state injected into Axum handlers.
pub struct AppState {
    pub repo_root: PathBuf,
    pub abx_root: PathBuf,
    pub tracks: RwLock<HashMap<String, Arc<LoadedTrack>>>,
    pub batch_jobs: RwLock<HashMap<String, Arc<BatchJob>>>,
    pub samples: RwLock<Vec<Arc<SampleEntry>>>,
    seq: AtomicU64,
}

impl AppState {
    pub fn new(repo_root: PathBuf, abx_root: PathBuf) -> Self {
        let sample_map = crate::samples::discover_samples(&repo_root);
        let samples = sample_map.into_values().collect();
        Self {
            repo_root,
            abx_root,
            tracks: RwLock::new(HashMap::new()),
            batch_jobs: RwLock::new(HashMap::new()),
            samples: RwLock::new(samples),
            seq: AtomicU64::new(1),
        }
    }

    pub fn next_id(&self, prefix: &str) -> String {
        let id = self.seq.fetch_add(1, Ordering::Relaxed);
        format!("{prefix}-{id:04}")
    }

    pub fn store_track(&self, track: LoadedTrack) -> Arc<LoadedTrack> {
        let arc = Arc::new(track);
        let mut guard = self.tracks.write().expect("tracks lock poisoned");
        // Bound memory cleanly in long sessions.
        if guard.len() >= 24 {
            if let Some(oldest) = guard.keys().min().cloned() {
                guard.remove(&oldest);
            }
        }
        guard.insert(arc.id.clone(), Arc::clone(&arc));
        arc
    }

    pub fn get_track(&self, id: &str) -> Option<Arc<LoadedTrack>> {
        self.tracks
            .read()
            .expect("tracks lock poisoned")
            .get(id)
            .cloned()
    }

    pub fn store_batch_job(&self, job: BatchJob) -> Arc<BatchJob> {
        let arc = Arc::new(job);
        let mut guard = self.batch_jobs.write().expect("batch lock poisoned");
        if guard.len() >= 16 {
            if let Some(oldest) = guard.keys().min().cloned() {
                guard.remove(&oldest);
            }
        }
        guard.insert(arc.job_id.clone(), Arc::clone(&arc));
        arc
    }

    pub fn get_batch_job(&self, id: &str) -> Option<Arc<BatchJob>> {
        self.batch_jobs
            .read()
            .expect("batch lock poisoned")
            .get(id)
            .cloned()
    }
}
