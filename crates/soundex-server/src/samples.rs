//! Built-in diagnostic audio clips and non-ABX local sample discovery.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use realfft::RealFftPlanner;
use serde::Serialize;

/// Metadata for a sample clip selectable in the workbench without uploading.
#[derive(Debug, Clone, Serialize)]
pub struct SampleEntry {
    pub id: String,
    pub label: String,
    pub description: String,
    pub source_kind: String,
    pub duration_secs: f32,
    pub sample_rate: u32,
    pub channels: u16,
    #[serde(skip_serializing)]
    pub disk_path: Option<PathBuf>,
}

/// Generate a rich stereo chord + transient fixture with FFT-shaped codec-like deficits.
pub fn synthesize_diagnostic_clip(id: &str) -> Option<(Vec<f32>, u32, u16, String)> {
    let sample_rate = 48_000u32;
    let channels = 2u16;
    let duration_secs = 8usize;
    let total_frames = sample_rate as usize * duration_secs;

    let (label, mode_holes) = match id {
        "synth-lp10k-stereo" => (
            "Synthetic Stereo Chord + Hi-Hat (10.5 kHz LP + Collapsed Treble Side)",
            false,
        ),
        "synth-holes-mp3sim" => (
            "Synthetic Percussive Texture (6-12 kHz Spectral Holes + 12 kHz LP)",
            true,
        ),
        _ => return None,
    };

    // Synthesize rich wideband harmonic + percussive signal at 48 kHz first.
    let mut left = vec![0.0f32; total_frames];
    let mut right = vec![0.0f32; total_frames];
    let chord_roots = [110.0f32, 130.81, 146.83, 164.81];
    let mut rng_state = 0x9E37_79B9_7F4A_7C15u64;

    for i in 0..total_frames {
        let t = i as f32 / sample_rate as f32;
        let chord_idx = (i / (sample_rate as usize * 2)) % chord_roots.len();
        let f0 = chord_roots[chord_idx];

        // Harmonic stack up to 14 harmonics, panned smoothly L/R for real stereo width.
        let mut s_l = 0.0f32;
        let mut s_r = 0.0f32;
        for h in 1..=16usize {
            let freq = f0 * h as f32;
            let amp = 0.16 / (h as f32).powf(0.85);
            let phase_l = 2.0 * std::f32::consts::PI * freq * t + 0.15 * h as f32;
            let phase_r = phase_l + 0.45 * ((h % 3) as f32 - 1.0);
            s_l += amp * phase_l.sin();
            s_r += amp * phase_r.sin();
        }

        // Eighth-note transient bursts for hi-hat/attack evaluation.
        let beat_phase = (t * 4.0).fract();
        let env = (-beat_phase * 28.0).exp();
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 7;
        rng_state ^= rng_state << 17;
        let n1 = ((rng_state & 0xFFFF) as f32 / 32768.0) - 1.0;
        let n2 = (((rng_state >> 16) & 0xFFFF) as f32 / 32768.0) - 1.0;
        s_l += 0.22 * env * n1;
        s_r += 0.22 * env * n2;

        left[i] = s_l;
        right[i] = s_r;
    }

    // Apply overlap-add frequency-domain degradation cleanly to simulate lossy codecs.
    let fft_size = 1024usize;
    let hop_size = 512usize;
    let mut planner = RealFftPlanner::<f32>::new();
    let fwd = planner.plan_fft_forward(fft_size);
    let inv = planner.plan_fft_inverse(fft_size);
    let window: Vec<f32> = (0..fft_size)
        .map(|n| (std::f32::consts::PI * (n as f32 + 0.5) / fft_size as f32).sin())
        .collect();
    let bins = fft_size / 2 + 1;
    let df = sample_rate as f32 / fft_size as f32;

    let mut in_l = fwd.make_input_vec();
    let mut in_r = fwd.make_input_vec();
    let mut spec_l = fwd.make_output_vec();
    let mut spec_r = fwd.make_output_vec();
    let mut scratch_f = fwd.make_scratch_vec();
    let mut scratch_i = inv.make_scratch_vec();
    let mut out_l = vec![0.0f32; total_frames];
    let mut out_r = vec![0.0f32; total_frames];

    let mut pos = 0usize;
    while pos + fft_size <= total_frames {
        for n in 0..fft_size {
            in_l[n] = left[pos + n] * window[n];
            in_r[n] = right[pos + n] * window[n];
        }
        let _ = fwd.process_with_scratch(&mut in_l, &mut spec_l, &mut scratch_f);
        let _ = fwd.process_with_scratch(&mut in_r, &mut spec_r, &mut scratch_f);

        for k in 0..bins {
            let hz = k as f32 * df;
            let mid = (spec_l[k] + spec_r[k]) * 0.5;
            let mut side = (spec_l[k] - spec_r[k]) * 0.5;

            if mode_holes {
                // Notch out alternating 6-12 kHz spectral holes and attenuate above 12 kHz.
                if (6_000.0..=12_000.0).contains(&hz) && ((k / 3) % 2 == 1) {
                    side *= 0.1;
                    let m_att = mid * 0.12;
                    spec_l[k] = m_att + side;
                    spec_r[k] = m_att - side;
                    continue;
                }
                if hz > 12_000.0 {
                    let att = 10f32.powf((-45.0_f32.min((hz - 12_000.0) * 0.03)) / 20.0);
                    spec_l[k] = (mid + side * 0.15) * att;
                    spec_r[k] = (mid - side * 0.15) * att;
                    continue;
                }
            } else {
                // Collapse treble side above 7 kHz and brickwall-attenuate above 10.5 kHz.
                if hz > 7_000.0 {
                    side *= 0.15;
                }
                if hz > 10_500.0 {
                    let att = 10f32.powf((-55.0_f32.min((hz - 10_500.0) * 0.04)) / 20.0);
                    spec_l[k] = (mid + side) * att;
                    spec_r[k] = (mid - side) * att;
                    continue;
                }
            }
            spec_l[k] = mid + side;
            spec_r[k] = mid - side;
        }
        // Keep DC and Nyquist purely real for real inverse FFT.
        spec_l[0].im = 0.0;
        spec_r[0].im = 0.0;
        spec_l[bins - 1].im = 0.0;
        spec_r[bins - 1].im = 0.0;

        let _ = inv.process_with_scratch(&mut spec_l, &mut in_l, &mut scratch_i);
        let _ = inv.process_with_scratch(&mut spec_r, &mut in_r, &mut scratch_i);
        let norm = 1.0 / fft_size as f32;
        for n in 0..fft_size {
            out_l[pos + n] += in_l[n] * norm * window[n];
            out_r[pos + n] += in_r[n] * norm * window[n];
        }
        pos += hop_size;
    }

    let mut interleaved = Vec::with_capacity(total_frames * 2);
    for (l, r) in out_l.into_iter().zip(out_r) {
        interleaved.push(l.clamp(-0.92, 0.92));
        interleaved.push(r.clamp(-0.92, 0.92));
    }
    Some((interleaved, sample_rate, channels, label.to_string()))
}

/// Discover synthetic diagnostic clips plus up to 8 non-ABX audio files under `data/runs/`.
pub fn discover_samples(repo_root: &Path) -> BTreeMap<String, Arc<SampleEntry>> {
    let mut map = BTreeMap::new();
    for (id, label, desc) in [
        (
            "synth-lp10k-stereo",
            "Synthetic 10.5 kHz Lowpass + Narrow Treble Stereo",
            "8s 48 kHz stereo chord progression + transients with collapsed >7 kHz side and >10.5 kHz loss.",
        ),
        (
            "synth-holes-mp3sim",
            "Synthetic MP3-Style Spectral Holes + 12 kHz Lowpass",
            "8s 48 kHz stereo percussive harmonic fixture with notched 6-12 kHz spectral holes.",
        ),
    ] {
        map.insert(
            id.to_string(),
            Arc::new(SampleEntry {
                id: id.to_string(),
                label: label.to_string(),
                description: desc.to_string(),
                source_kind: "synthetic".to_string(),
                duration_secs: 8.0,
                sample_rate: 48_000,
                channels: 2,
                disk_path: None,
            }),
        );
    }

    let runs_dir = repo_root.join("data/runs");
    if runs_dir.is_dir() {
        let mut found = Vec::new();
        collect_non_abx_audio(&runs_dir, &mut found, 8);
        for (idx, path) in found.into_iter().enumerate() {
            let rel = path
                .strip_prefix(repo_root)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            let id = format!("local-{:02}", idx + 1);
            let label = path
                .file_name()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| id.clone());
            map.insert(
                id.clone(),
                Arc::new(SampleEntry {
                    id,
                    label: format!("Local Run Sample: {label} ({rel})"),
                    description: format!("Non-ABX local audio fixture at {rel}"),
                    source_kind: "local".to_string(),
                    duration_secs: 0.0,
                    sample_rate: 48_000,
                    channels: 2,
                    disk_path: Some(path),
                }),
            );
        }
    }
    map
}

fn collect_non_abx_audio(dir: &Path, out: &mut Vec<PathBuf>, limit: usize) {
    if out.len() >= limit {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|x| x.path())).collect();
    paths.sort();
    for path in paths {
        if out.len() >= limit {
            break;
        }
        let name_lower = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if name_lower.contains("abx") {
            continue;
        }
        if path.is_dir() {
            collect_non_abx_audio(&path, out, limit);
        } else if matches!(
            path.extension()
                .and_then(|e| e.to_str())
                .map(|s| s.to_ascii_lowercase())
                .as_deref(),
            Some("wav" | "flac" | "mp3" | "ogg" | "m4a")
        ) {
            out.push(path);
        }
    }
}
