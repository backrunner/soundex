//! Model/DSP preset definitions for Stream and Batch processing.

use std::path::{Path, PathBuf};

use serde::Serialize;
use soundex_core::{EnhancementMode, LimiterMode, SoundExConfig};

use crate::error::ApiError;

/// UI-facing metadata for an available enhancement preset.
#[derive(Debug, Clone, Serialize)]
pub struct PresetInfo {
    pub id: String,
    pub label: String,
    pub description: String,
    pub enhancement_mode: String,
    pub experimental: bool,
    pub has_stereo_stage: bool,
    pub has_hole_fill: bool,
    pub param_count: usize,
    pub model_rel_path: Option<String>,
    pub available: bool,
}

#[derive(Debug, Clone)]
struct PresetDef {
    id: &'static str,
    label: &'static str,
    description: &'static str,
    mode: EnhancementMode,
    experimental: bool,
    has_stereo_stage: bool,
    has_hole_fill: bool,
    param_count: usize,
    rel_path: Option<&'static str>,
}

const PRESETS: &[PresetDef] = &[
    PresetDef {
        id: "p123-full",
        label: "P123 Full Chain (Envelope + Holes + Stereo)",
        description: "Bounded P115-A GRU envelope + PCG32 retained-band hole fill + P121 learned 9-hop delayed-mid treble stereo restoration with SmoothKnee limiting.",
        mode: EnhancementMode::Envelope,
        experimental: true,
        has_stereo_stage: true,
        has_hole_fill: true,
        param_count: 455_106,
        rel_path: Some("data/preserved/p123-envelope-holes-stereo/p123-full-chain-s1.sxenv"),
    },
    PresetDef {
        id: "p122-holes",
        label: "P122 Bounded Envelope + Hole Fill",
        description: "Bounded P115-A GRU envelope + PCG32 retained-band hole fill without the P121 stereo predictor.",
        mode: EnhancementMode::Envelope,
        experimental: true,
        has_stereo_stage: false,
        has_hole_fill: true,
        param_count: 219_297,
        rel_path: Some("data/preserved/p123-envelope-holes-stereo/p122-bounded-holes-s1.sxenv"),
    },
    PresetDef {
        id: "p119-envelope",
        label: "P119 Confirmed Bounded Envelope",
        description: "Confirmed experimental bounded-context (256/32) P115-A envelope candidate with SmoothKnee limiting.",
        mode: EnhancementMode::Envelope,
        experimental: true,
        has_stereo_stage: false,
        has_hole_fill: false,
        param_count: 219_297,
        rel_path: Some("data/preserved/p123-envelope-holes-stereo/p115-A-1-bounded.sxenv"),
    },
    PresetDef {
        id: "spectral-dsp",
        label: "Heuristic Spectral Extension (DSP Only)",
        description: "Built-in model-free harmonic/noise spectral extension fallback; always available without `.sxenv` weights.",
        mode: EnhancementMode::Spectral,
        experimental: true,
        has_stereo_stage: false,
        has_hole_fill: false,
        param_count: 0,
        rel_path: None,
    },
];

/// List all registered presets, checking local weight availability under `repo_root`.
pub fn list_presets(repo_root: &Path) -> Vec<PresetInfo> {
    PRESETS
        .iter()
        .map(|def| {
            let available = def
                .rel_path
                .map(|p| repo_root.join(p).is_file())
                .unwrap_or(true);
            PresetInfo {
                id: def.id.to_string(),
                label: def.label.to_string(),
                description: def.description.to_string(),
                enhancement_mode: def.mode.as_str().to_string(),
                experimental: def.experimental,
                has_stereo_stage: def.has_stereo_stage,
                has_hole_fill: def.has_hole_fill,
                param_count: def.param_count,
                model_rel_path: def.rel_path.map(ToString::to_string),
                available,
            }
        })
        .collect()
}

/// Resolve the default preset ID (`p123-full` if present, otherwise `spectral-dsp`).
pub fn default_preset_id(repo_root: &Path) -> String {
    list_presets(repo_root)
        .into_iter()
        .find(|p| p.available)
        .map(|p| p.id)
        .unwrap_or_else(|| "spectral-dsp".to_string())
}

/// Build a `SoundExConfig` for the requested preset, audio rate, and channel count.
pub fn build_config(
    repo_root: &Path,
    preset_id: &str,
    sample_rate: u32,
    channels: u16,
) -> Result<(SoundExConfig, PresetInfo), ApiError> {
    let def = PRESETS
        .iter()
        .find(|p| p.id == preset_id)
        .ok_or_else(|| ApiError::bad_request(format!("Unknown preset: {preset_id}")))?;

    let model_path = match def.rel_path {
        Some(rel) => {
            let full = repo_root.join(rel);
            if !full.is_file() {
                return Err(ApiError::not_found(format!(
                    "Preset `{}` weights not found at {}",
                    def.id,
                    full.display()
                )));
            }
            full
        }
        None => PathBuf::from("spectral-dsp"),
    };

    let mut cfg = SoundExConfig::with_model(model_path)
        .sample_rate(sample_rate)
        .channels(channels)
        .fft_size(256)
        .hop_size(128)
        .crossover_width_hz(1000.0)
        .bypass_threshold_db(-60.0)
        .enhancement_mode(def.mode);
    cfg.min_bandwidth_ratio = 0.85;
    cfg.limiter_mode = LimiterMode::SmoothKnee;

    let info = PresetInfo {
        id: def.id.to_string(),
        label: def.label.to_string(),
        description: def.description.to_string(),
        enhancement_mode: def.mode.as_str().to_string(),
        experimental: def.experimental,
        has_stereo_stage: def.has_stereo_stage,
        has_hole_fill: def.has_hole_fill,
        param_count: def.param_count,
        model_rel_path: def.rel_path.map(ToString::to_string),
        available: true,
    };
    Ok((cfg, info))
}
