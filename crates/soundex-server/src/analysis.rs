//! Calibrated PCM dBFS spectral, LTAS, spectrogram, and stereo metrics helpers.

use std::sync::Arc;

use realfft::{num_complex::Complex, RealFftPlanner, RealToComplex};
use serde::Serialize;
use soundex_dsp::bandwidth::{BandwidthDetector, BandwidthDetectorConfig};
use soundex_dsp::stft::{SpectralFrame, StftAnalyzer};

const FLOOR_DB: f32 = -120.0;

/// Calibrated Hann-window real FFT analyzer returning exact PCM dBFS magnitude bins.
pub struct CalibratedSpectrumAnalyzer {
    fft_size: usize,
    window: Vec<f32>,
    window_sum: f32,
    fft: Arc<dyn RealToComplex<f32>>,
    input: Vec<f32>,
    spectrum: Vec<Complex<f32>>,
    scratch: Vec<Complex<f32>>,
}

impl CalibratedSpectrumAnalyzer {
    /// Create a reusable calibrated real-FFT analyzer of size `fft_size`.
    pub fn new(fft_size: usize) -> Self {
        let mut planner = RealFftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(fft_size);
        let input = fft.make_input_vec();
        let spectrum = fft.make_output_vec();
        let scratch = fft.make_scratch_vec();
        let window: Vec<f32> = (0..fft_size)
            .map(|n| 0.5 * (1.0 - (2.0 * std::f32::consts::PI * n as f32 / fft_size as f32).cos()))
            .collect();
        let window_sum: f32 = window.iter().sum::<f32>().max(1.0);
        Self {
            fft_size,
            window,
            window_sum,
            fft,
            input,
            spectrum,
            scratch,
        }
    }

    pub fn num_bins(&self) -> usize {
        self.fft_size / 2 + 1
    }

    /// Analyze a mono frame of length `fft_size` into calibrated dBFS magnitude and squared amplitude.
    pub fn analyze_dbfs_and_power(
        &mut self,
        frame: &[f32],
        out_db: &mut [f32],
        out_power: &mut [f32],
    ) {
        debug_assert_eq!(frame.len(), self.fft_size);
        let bins = self.num_bins();
        debug_assert_eq!(out_db.len(), bins);
        debug_assert_eq!(out_power.len(), bins);

        for ((dst, &s), &w) in self.input.iter_mut().zip(frame).zip(&self.window) {
            *dst = s * w;
        }
        self.fft
            .process_with_scratch(&mut self.input, &mut self.spectrum, &mut self.scratch)
            .expect("FFT processing failed");

        let inv_w = 1.0 / self.window_sum;
        for (k, val) in self.spectrum.iter().enumerate() {
            let scale = if k == 0 || k + 1 == bins {
                inv_w
            } else {
                2.0 * inv_w
            };
            let amp = (val.norm() * scale).max(1e-6);
            out_power[k] = amp * amp;
            out_db[k] = (20.0 * amp.log10()).clamp(FLOOR_DB, 6.0);
        }
    }

    /// Compute complex FFT coefficients without clamping, for stereo mid/side ratios.
    fn analyze_complex(&mut self, frame: &[f32], out_c: &mut [Complex<f32>]) {
        debug_assert_eq!(frame.len(), self.fft_size);
        for ((dst, &s), &w) in self.input.iter_mut().zip(frame).zip(&self.window) {
            *dst = s * w;
        }
        self.fft
            .process_with_scratch(&mut self.input, &mut self.spectrum, &mut self.scratch)
            .expect("FFT processing failed");
        out_c.copy_from_slice(&self.spectrum);
    }
}

/// Mix interleaved frame `[frames * channels]` to mono vector of length `frames`.
pub fn to_mono(samples: &[f32], channels: usize) -> Vec<f32> {
    if channels == 1 {
        return samples.to_vec();
    }
    let inv = 1.0 / channels as f32;
    samples
        .chunks_exact(channels)
        .map(|f| f.iter().sum::<f32>() * inv)
        .collect()
}

/// Live stream telemetry helper tracking aligned Dry/Wet rings, spectrum, cutoff, and S/M width.
pub struct LiveTelemetryAnalyzer {
    fft_size: usize,
    channels: usize,
    sample_rate: u32,
    spec_analyzer: CalibratedSpectrumAnalyzer,
    stft_analyzer: StftAnalyzer,
    stft_frame: SpectralFrame,
    bw_detector: BandwidthDetector,
    dry_ring: Vec<f32>,
    wet_ring: Vec<f32>,
    mono_buf: Vec<f32>,
    left_buf: Vec<f32>,
    right_buf: Vec<f32>,
    spec_l: Vec<Complex<f32>>,
    spec_r: Vec<Complex<f32>>,
    power_scratch: Vec<f32>,
}

impl LiveTelemetryAnalyzer {
    pub fn new(sample_rate: u32, channels: usize) -> Self {
        let fft_size = 256;
        let bins = fft_size / 2 + 1;
        let detector_cfg = BandwidthDetectorConfig {
            threshold_db: -60.0,
            min_bandwidth_ratio: 0.85,
            ..Default::default()
        };
        Self {
            fft_size,
            channels,
            sample_rate,
            spec_analyzer: CalibratedSpectrumAnalyzer::new(fft_size),
            stft_analyzer: StftAnalyzer::new(fft_size, 128),
            stft_frame: SpectralFrame::zeros(bins),
            bw_detector: BandwidthDetector::new(detector_cfg),
            dry_ring: vec![0.0; fft_size * channels],
            wet_ring: vec![0.0; fft_size * channels],
            mono_buf: vec![0.0; fft_size],
            left_buf: vec![0.0; fft_size],
            right_buf: vec![0.0; fft_size],
            spec_l: vec![Complex::new(0.0, 0.0); bins],
            spec_r: vec![Complex::new(0.0, 0.0); bins],
            power_scratch: vec![0.0; bins],
        }
    }

    pub fn push_hop(&mut self, aligned_dry_hop: &[f32], wet_hop: &[f32]) {
        let n = aligned_dry_hop.len();
        self.dry_ring.rotate_left(n);
        let tail = self.dry_ring.len() - n;
        self.dry_ring[tail..].copy_from_slice(aligned_dry_hop);

        self.wet_ring.rotate_left(n);
        self.wet_ring[tail..].copy_from_slice(wet_hop);
    }

    pub fn reset(&mut self) {
        self.dry_ring.fill(0.0);
        self.wet_ring.fill(0.0);
        self.bw_detector.reset();
    }

    /// Snapshot calibrated Dry & Wet 129-bin dBFS spectra, cutoff Hz, and 8–14 kHz S/M dB.
    pub fn snapshot(&mut self) -> (Vec<f32>, Vec<f32>, f32, Option<f32>, Option<f32>) {
        let bins = self.fft_size / 2 + 1;
        let mut dry_db = vec![FLOOR_DB; bins];
        let mut wet_db = vec![FLOOR_DB; bins];

        fill_mono_from_interleaved(&self.dry_ring, self.channels, &mut self.mono_buf);
        self.spec_analyzer.analyze_dbfs_and_power(
            &self.mono_buf,
            &mut dry_db,
            &mut self.power_scratch,
        );
        self.stft_analyzer
            .analyze_into(&self.mono_buf, &mut self.stft_frame);
        let cutoff_hz = self
            .bw_detector
            .detect(&self.stft_frame.log_magnitude, self.sample_rate);

        fill_mono_from_interleaved(&self.wet_ring, self.channels, &mut self.mono_buf);
        self.spec_analyzer.analyze_dbfs_and_power(
            &self.mono_buf,
            &mut wet_db,
            &mut self.power_scratch,
        );

        let (dry_sm, wet_sm) = if self.channels == 2 {
            let d = side_mid_ratio_frame(
                &mut self.spec_analyzer,
                &self.dry_ring,
                self.sample_rate,
                &mut self.left_buf,
                &mut self.right_buf,
                &mut self.spec_l,
                &mut self.spec_r,
            );
            let w = side_mid_ratio_frame(
                &mut self.spec_analyzer,
                &self.wet_ring,
                self.sample_rate,
                &mut self.left_buf,
                &mut self.right_buf,
                &mut self.spec_l,
                &mut self.spec_r,
            );
            (Some(d), Some(w))
        } else {
            (None, None)
        };

        (dry_db, wet_db, cutoff_hz, dry_sm, wet_sm)
    }
}

fn fill_mono_from_interleaved(interleaved: &[f32], channels: usize, mono: &mut [f32]) {
    if channels == 1 {
        mono.copy_from_slice(interleaved);
        return;
    }
    let inv = 1.0 / channels as f32;
    for (dst, chunk) in mono.iter_mut().zip(interleaved.chunks_exact(channels)) {
        *dst = chunk.iter().sum::<f32>() * inv;
    }
}

fn side_mid_ratio_frame(
    analyzer: &mut CalibratedSpectrumAnalyzer,
    interleaved: &[f32],
    sample_rate: u32,
    left: &mut [f32],
    right: &mut [f32],
    spec_l: &mut [Complex<f32>],
    spec_r: &mut [Complex<f32>],
) -> f32 {
    let (frames, _) = interleaved.as_chunks::<2>();
    for (i, frame) in frames.iter().enumerate() {
        left[i] = frame[0];
        right[i] = frame[1];
    }
    analyzer.analyze_complex(left, spec_l);
    analyzer.analyze_complex(right, spec_r);
    accumulate_side_mid_8_14k(spec_l, spec_r, analyzer.fft_size, sample_rate)
}

fn accumulate_side_mid_8_14k(
    spec_l: &[Complex<f32>],
    spec_r: &[Complex<f32>],
    fft_size: usize,
    sample_rate: u32,
) -> f32 {
    let df = sample_rate as f32 / fft_size as f32;
    let k_lo = (8_000.0 / df).ceil() as usize;
    let k_hi = ((14_000.0 / df).floor() as usize).min(spec_l.len().saturating_sub(1));
    if k_lo > k_hi {
        return 0.0;
    }
    let mut mid_p = 0.0f64;
    let mut side_p = 0.0f64;
    for k in k_lo..=k_hi {
        let mid = (spec_l[k] + spec_r[k]) * 0.5;
        let side = (spec_l[k] - spec_r[k]) * 0.5;
        mid_p += f64::from(mid.norm_sqr());
        side_p += f64::from(side.norm_sqr());
    }
    (10.0 * ((side_p + 1e-18) / (mid_p + 1e-18)).log10()) as f32
}

/// Complete batch evaluation summary for UI rendering.
#[derive(Debug, Clone, Serialize)]
pub struct BatchAnalysisReport {
    pub rms_dbfs_dry: f32,
    pub rms_dbfs_wet: f32,
    pub peak_dbfs_dry: f32,
    pub peak_dbfs_wet: f32,
    pub preserved_low_band_lsd_db: f32,
    pub high_band_energy_delta_db: f32,
    pub stereo_side_mid_8_14k_dry_db: Option<f32>,
    pub stereo_side_mid_8_14k_wet_db: Option<f32>,
    pub ltas_bins: usize,
    pub ltas_freq_step_hz: f32,
    pub dry_ltas_db: Vec<f32>,
    pub wet_ltas_db: Vec<f32>,
    pub spectrogram_cols: usize,
    pub spectrogram_rows: usize,
    pub dry_spectrogram_db: Vec<f32>,
    pub wet_spectrogram_db: Vec<f32>,
}

/// Compute calibrated LTAS (512-pt FFT, 257 bins), 160x96 spectrograms, energy & stereo metrics.
pub fn analyze_batch_pair(
    dry: &[f32],
    wet: &[f32],
    sample_rate: u32,
    channels: usize,
) -> BatchAnalysisReport {
    let (rms_dry, peak_dry) = rms_and_peak_dbfs(dry);
    let (rms_wet, peak_wet) = rms_and_peak_dbfs(wet);

    let fft_size = 512usize;
    let hop_size = 256usize;
    let bins = fft_size / 2 + 1;
    let mut analyzer = CalibratedSpectrumAnalyzer::new(fft_size);

    let dry_mono = to_mono(dry, channels);
    let wet_mono = to_mono(wet, channels);

    let (dry_ltas_p, dry_frames_db) = compute_frames(&mut analyzer, &dry_mono, hop_size);
    let (wet_ltas_p, wet_frames_db) = compute_frames(&mut analyzer, &wet_mono, hop_size);

    let dry_ltas_db: Vec<f32> = dry_ltas_p
        .iter()
        .map(|&p| (10.0 * p.max(1e-12).log10()).clamp(FLOOR_DB, 6.0))
        .collect();
    let wet_ltas_db: Vec<f32> = wet_ltas_p
        .iter()
        .map(|&p| (10.0 * p.max(1e-12).log10()).clamp(FLOOR_DB, 6.0))
        .collect();

    let df = sample_rate as f32 / fft_size as f32;
    let k_4k = ((4_000.0 / df).floor() as usize).min(bins - 1);
    let preserved_low_band_lsd_db = if k_4k > 0 {
        let mse = (1..=k_4k)
            .map(|k| {
                let d = wet_ltas_db[k] - dry_ltas_db[k];
                d * d
            })
            .sum::<f32>()
            / k_4k as f32;
        mse.sqrt()
    } else {
        0.0
    };

    let k_8k = ((8_000.0 / df).ceil() as usize).min(bins - 1);
    let k_16k = ((16_000.0 / df).floor() as usize).min(bins - 1);
    let high_band_energy_delta_db = if k_8k <= k_16k {
        let p_dry: f64 = dry_ltas_p[k_8k..=k_16k].iter().map(|&v| f64::from(v)).sum();
        let p_wet: f64 = wet_ltas_p[k_8k..=k_16k].iter().map(|&v| f64::from(v)).sum();
        (10.0 * ((p_wet + 1e-15) / (p_dry + 1e-15)).log10()) as f32
    } else {
        0.0
    };

    let (sm_dry, sm_wet) = if channels == 2 {
        (
            Some(batch_side_mid_8_14k(dry, sample_rate)),
            Some(batch_side_mid_8_14k(wet, sample_rate)),
        )
    } else {
        (None, None)
    };

    let cols = 160usize;
    let rows = 96usize;
    let dry_spectrogram_db = downsample_spectrogram(&dry_frames_db, bins, cols, rows, sample_rate);
    let wet_spectrogram_db = downsample_spectrogram(&wet_frames_db, bins, cols, rows, sample_rate);

    BatchAnalysisReport {
        rms_dbfs_dry: rms_dry,
        rms_dbfs_wet: rms_wet,
        peak_dbfs_dry: peak_dry,
        peak_dbfs_wet: peak_wet,
        preserved_low_band_lsd_db,
        high_band_energy_delta_db,
        stereo_side_mid_8_14k_dry_db: sm_dry,
        stereo_side_mid_8_14k_wet_db: sm_wet,
        ltas_bins: bins,
        ltas_freq_step_hz: df,
        dry_ltas_db,
        wet_ltas_db,
        spectrogram_cols: cols,
        spectrogram_rows: rows,
        dry_spectrogram_db,
        wet_spectrogram_db,
    }
}

fn rms_and_peak_dbfs(samples: &[f32]) -> (f32, f32) {
    if samples.is_empty() {
        return (FLOOR_DB, FLOOR_DB);
    }
    let mut sum_sq = 0.0f64;
    let mut peak = 0.0f32;
    for &s in samples {
        let a = s.abs();
        peak = peak.max(a);
        sum_sq += f64::from(s) * f64::from(s);
    }
    let rms = (sum_sq / samples.len() as f64).sqrt().max(1e-6);
    let rms_db = (20.0 * rms.log10()) as f32;
    let peak_db = 20.0 * peak.max(1e-6).log10();
    (rms_db.max(FLOOR_DB), peak_db.max(FLOOR_DB))
}

fn compute_frames(
    analyzer: &mut CalibratedSpectrumAnalyzer,
    mono: &[f32],
    hop: usize,
) -> (Vec<f32>, Vec<Vec<f32>>) {
    let n = analyzer.fft_size;
    let bins = analyzer.num_bins();
    if mono.len() < n {
        let mut padded = vec![0.0f32; n];
        padded[..mono.len()].copy_from_slice(mono);
        let mut db = vec![0.0f32; bins];
        let mut p = vec![0.0f32; bins];
        analyzer.analyze_dbfs_and_power(&padded, &mut db, &mut p);
        return (p, vec![db]);
    }

    let mut mean_p = vec![0.0f64; bins];
    let mut frames_db = Vec::new();
    let mut db = vec![0.0f32; bins];
    let mut p = vec![0.0f32; bins];
    let mut pos = 0usize;
    while pos + n <= mono.len() {
        analyzer.analyze_dbfs_and_power(&mono[pos..pos + n], &mut db, &mut p);
        for (acc, &v) in mean_p.iter_mut().zip(&p) {
            *acc += f64::from(v);
        }
        frames_db.push(db.clone());
        pos += hop;
    }
    let count = frames_db.len().max(1) as f64;
    let out_p = mean_p.into_iter().map(|v| (v / count) as f32).collect();
    (out_p, frames_db)
}

fn batch_side_mid_8_14k(stereo: &[f32], sample_rate: u32) -> f32 {
    let fft_size = 512usize;
    let hop = 256usize;
    let bins = fft_size / 2 + 1;
    let mut analyzer = CalibratedSpectrumAnalyzer::new(fft_size);
    let mut left = vec![0.0f32; fft_size];
    let mut right = vec![0.0f32; fft_size];
    let mut spec_l = vec![Complex::new(0.0, 0.0); bins];
    let mut spec_r = vec![Complex::new(0.0, 0.0); bins];
    let total_frames = stereo.len() / 2;
    let df = sample_rate as f32 / fft_size as f32;
    let k_lo = (8_000.0 / df).ceil() as usize;
    let k_hi = ((14_000.0 / df).floor() as usize).min(bins - 1);
    if total_frames < fft_size || k_lo > k_hi {
        return 0.0;
    }

    let mut mid_p = 0.0f64;
    let mut side_p = 0.0f64;
    let mut pos = 0usize;
    while pos + fft_size <= total_frames {
        for i in 0..fft_size {
            let base = (pos + i) * 2;
            left[i] = stereo[base];
            right[i] = stereo[base + 1];
        }
        analyzer.analyze_complex(&left, &mut spec_l);
        analyzer.analyze_complex(&right, &mut spec_r);
        for k in k_lo..=k_hi {
            let mid = (spec_l[k] + spec_r[k]) * 0.5;
            let side = (spec_l[k] - spec_r[k]) * 0.5;
            mid_p += f64::from(mid.norm_sqr());
            side_p += f64::from(side.norm_sqr());
        }
        pos += hop;
    }
    (10.0 * ((side_p + 1e-18) / (mid_p + 1e-18)).log10()) as f32
}

fn downsample_spectrogram(
    frames: &[Vec<f32>],
    bins: usize,
    cols: usize,
    rows: usize,
    sample_rate: u32,
) -> Vec<f32> {
    let mut out = vec![FLOOR_DB; rows * cols];
    if frames.is_empty() || cols == 0 || rows == 0 {
        return out;
    }
    let nyquist = (sample_rate as f32 * 0.5).max(1.0);
    let min_hz = 40.0f32;
    let ratio = (nyquist / min_hz).max(2.0);
    // Log-frequency mapping from bottom row (low freq) to top row (Nyquist).
    // Row 0 = lowest frequency, row (rows - 1) = highest frequency.
    for r in 0..rows {
        let frac = r as f32 / (rows - 1).max(1) as f32;
        let hz = min_hz * ratio.powf(frac);
        let bin = ((hz / nyquist) * (bins - 1) as f32).round() as usize;
        let bin = bin.min(bins - 1);
        for c in 0..cols {
            let f0 = c * frames.len() / cols;
            let f1 = ((c + 1) * frames.len() / cols)
                .max(f0 + 1)
                .min(frames.len());
            let mut max_db = FLOOR_DB;
            for frame in &frames[f0..f1] {
                max_db = max_db.max(frame[bin]);
            }
            out[r * cols + c] = max_db;
        }
    }
    out
}
