//! P120/P121 treble stereo-width restoration on the deployment STFT grid.
//!
//! Codec channel coupling collapses the side signal `(L - R) / 2` in retained
//! treble while keeping mid `(L + R) / 2` intact. A causal GRU predicts the
//! per-band log10 side *deficit* from original mid/side spectra; missing side
//! energy is synthesized from delayed post-envelope mid (`2..=8` hops per
//! half-ERB band, fixed seeded delays matching `evaluation/stereo_fill.py`)
//! without modifying mid. All buffers are preallocated up front.

use crate::envelope::{EnvelopeLayout, LOG_FLOOR};
use crate::stft::SpectralFrame;

/// Maximum per-band decorrelation delay in hops.
pub const MAX_DELAY_HOPS: usize = 8;
const RING_LEN: usize = MAX_DELAY_HOPS + 1;
/// Side fill gain never exceeds delayed mid amplitude (`MAX_GAIN = 1.0`).
pub const MAX_STEREO_GAIN: f32 = 1.0;

/// Fixed per-band hop delays (`np.random.default_rng(120).integers(2, 9, 33)`).
pub const DELAY_HOPS: [usize; 33] = [
    4, 7, 3, 2, 6, 3, 2, 6, 4, 6, 4, 5, 4, 5, 8, 4, 4, 8, 4, 6, 6, 2, 8, 5, 7, 4, 6, 3, 3, 5, 7, 4,
    6,
];

/// Feature extractor and STFT layout wrapper for the P121 mid/side predictor.
#[derive(Debug, Clone)]
pub struct StereoLayout {
    envelope: EnvelopeLayout,
}

impl StereoLayout {
    pub fn new(fft_size: usize, sample_rate: u32) -> Self {
        Self {
            envelope: EnvelopeLayout::new(fft_size, sample_rate),
        }
    }

    pub fn feature_count(&self) -> usize {
        2 * self.envelope.band_of_bin().len() + 2
    }

    pub fn envelope(&self) -> &EnvelopeLayout {
        &self.envelope
    }

    /// Write `[2 * bins + 2]` P121 mid/side features into `out`; returns mid log10 reference.
    pub fn ms_features_into(
        &self,
        orig_left: &SpectralFrame,
        orig_right: &SpectralFrame,
        out: &mut [f32],
    ) -> f32 {
        let bins = self.envelope.band_of_bin().len();
        debug_assert_eq!(orig_left.log_magnitude.len(), bins);
        debug_assert_eq!(orig_right.log_magnitude.len(), bins);
        debug_assert_eq!(out.len(), 2 * bins + 2);

        let cal = self.envelope.calibration();
        let low_bins = self.envelope.low_bins().max(1);
        let mut low_power = 0.0f64;

        for k in 0..bins {
            let (l_re, l_im) = polar_to_cartesian(orig_left.log_magnitude[k], orig_left.phase[k]);
            let (r_re, r_im) = polar_to_cartesian(orig_right.log_magnitude[k], orig_right.phase[k]);
            let m_re = 0.5 * (l_re + r_re);
            let m_im = 0.5 * (l_im + r_im);
            let s_re = 0.5 * (l_re - r_re);
            let s_im = 0.5 * (l_im - r_im);

            let p_mid = (m_re * m_re + m_im * m_im) * cal;
            let p_side = (s_re * s_re + s_im * s_im) * cal;
            if k < low_bins {
                low_power += p_mid as f64;
            }
            out[k] = (p_mid + LOG_FLOOR).log10();
            out[bins + k] = (p_side + LOG_FLOOR).log10();
        }

        let reference = ((low_power / low_bins as f64) as f32 + LOG_FLOOR).log10();
        for value in &mut out[..2 * bins] {
            *value -= reference;
        }
        out[2 * bins] = reference / 10.0;
        out[2 * bins + 1] = self.envelope.rate_flag();
        reference
    }
}

/// Applies P121 learned side deficits to post-envelope/post-hole-fill stereo spectra.
pub struct StereoFill {
    layout: StereoLayout,
    bins: usize,
    bands: usize,
    ring_re: Vec<f32>,
    ring_im: Vec<f32>,
    mid_re: Vec<f32>,
    mid_im: Vec<f32>,
    side_re: Vec<f32>,
    side_im: Vec<f32>,
    del_re: Vec<f32>,
    del_im: Vec<f32>,
    side_in_power: Vec<f32>,
    present_side_power: Vec<f32>,
    delayed_mid_power: Vec<f32>,
    gain: Vec<f32>,
    hop_count: usize,
}

impl StereoFill {
    pub fn new(fft_size: usize, sample_rate: u32) -> Self {
        let layout = StereoLayout::new(fft_size, sample_rate);
        let bins = fft_size / 2 + 1;
        let bands = EnvelopeLayout::band_count();
        assert_eq!(bands, DELAY_HOPS.len());
        Self {
            layout,
            bins,
            bands,
            ring_re: vec![0.0; RING_LEN * bins],
            ring_im: vec![0.0; RING_LEN * bins],
            mid_re: vec![0.0; bins],
            mid_im: vec![0.0; bins],
            side_re: vec![0.0; bins],
            side_im: vec![0.0; bins],
            del_re: vec![0.0; bins],
            del_im: vec![0.0; bins],
            side_in_power: vec![0.0; bands],
            present_side_power: vec![0.0; bands],
            delayed_mid_power: vec![0.0; bands],
            gain: vec![0.0; bands],
            hop_count: 0,
        }
    }

    pub fn layout(&self) -> &StereoLayout {
        &self.layout
    }

    pub fn reset(&mut self) {
        self.ring_re.fill(0.0);
        self.ring_im.fill(0.0);
        self.hop_count = 0;
    }

    /// Synthesize missing treble side energy in bands wholly below the mid cutoff.
    ///
    /// Advances the delayed-mid ring buffer on every hop (including warmup and bypass)
    /// to stay synchronized with offline `delayed_mid`. Returns `true` when any band
    /// applies non-zero side synthesis.
    #[allow(clippy::too_many_arguments)]
    pub fn apply(
        &mut self,
        orig_left: &SpectralFrame,
        orig_right: &SpectralFrame,
        synth_left: &mut SpectralFrame,
        synth_right: &mut SpectralFrame,
        deficit_log10: &[f32],
        detected_mid_bw_hz: f32,
        needs_mid: bool,
        warmup_frames: usize,
        gate_db: (f32, f32),
    ) -> bool {
        let bins = self.bins;
        debug_assert_eq!(orig_left.log_magnitude.len(), bins);
        debug_assert_eq!(orig_right.log_magnitude.len(), bins);
        debug_assert_eq!(synth_left.log_magnitude.len(), bins);
        debug_assert_eq!(synth_right.log_magnitude.len(), bins);
        debug_assert_eq!(deficit_log10.len(), self.bands);

        let cur_slot = self.hop_count % RING_LEN;
        let slot_off = cur_slot * bins;
        let cal = self.layout.envelope.calibration();
        self.side_in_power.fill(0.0);
        self.present_side_power.fill(0.0);
        self.delayed_mid_power.fill(0.0);
        self.gain.fill(0.0);

        let band_of_bin = self.layout.envelope.band_of_bin();
        for k in 0..bins {
            let (sl_re, sl_im) =
                polar_to_cartesian(synth_left.log_magnitude[k], synth_left.phase[k]);
            let (sr_re, sr_im) =
                polar_to_cartesian(synth_right.log_magnitude[k], synth_right.phase[k]);
            let m_re = 0.5 * (sl_re + sr_re);
            let m_im = 0.5 * (sl_im + sr_im);
            let s_re = 0.5 * (sl_re - sr_re);
            let s_im = 0.5 * (sl_im - sr_im);

            self.mid_re[k] = m_re;
            self.mid_im[k] = m_im;
            self.side_re[k] = s_re;
            self.side_im[k] = s_im;
            self.ring_re[slot_off + k] = m_re;
            self.ring_im[slot_off + k] = m_im;

            let band = band_of_bin[k];
            if band >= 0 {
                let b = band as usize;
                let (ol_re, ol_im) =
                    polar_to_cartesian(orig_left.log_magnitude[k], orig_left.phase[k]);
                let (or_re, or_im) =
                    polar_to_cartesian(orig_right.log_magnitude[k], orig_right.phase[k]);
                let os_re = 0.5 * (ol_re - or_re);
                let os_im = 0.5 * (ol_im - or_im);
                self.side_in_power[b] += (os_re * os_re + os_im * os_im) * cal;
                self.present_side_power[b] += (s_re * s_re + s_im * s_im) * cal;

                let d = DELAY_HOPS[b];
                if self.hop_count >= d {
                    let del_slot = (self.hop_count + RING_LEN - d) % RING_LEN;
                    let del_idx = del_slot * bins + k;
                    let d_re = self.ring_re[del_idx];
                    let d_im = self.ring_im[del_idx];
                    self.del_re[k] = d_re;
                    self.del_im[k] = d_im;
                    self.delayed_mid_power[b] += (d_re * d_re + d_im * d_im) * cal;
                } else {
                    self.del_re[k] = 0.0;
                    self.del_im[k] = 0.0;
                }
            }
        }

        let mut applied = false;
        if needs_mid && self.hop_count >= warmup_frames {
            let cut = ((detected_mid_bw_hz / self.layout.envelope.bin_resolution()).round()
                as usize)
                .clamp(1, bins.saturating_sub(1));
            let band_bins = self.layout.envelope.band_bins();
            let band_last = self.layout.envelope.band_last();
            let gate_span = gate_db.1 - gate_db.0;

            for b in 0..self.bands {
                if band_bins[b] == 0 || band_last[b] > cut {
                    continue;
                }
                let es = self.present_side_power[b];
                let want_raw = (self.side_in_power[b] + 10f32.powf(deficit_log10[b]) - es).max(0.0);
                let ratio_db = 10.0 * ((want_raw + 1e-30) / (es + 1e-30)).log10();
                let gate = ((ratio_db - gate_db.0) / gate_span).clamp(0.0, 1.0);
                let want = want_raw * gate;
                let ed = self.delayed_mid_power[b];
                let g = if ed > 1e-20 && want > 0.0 {
                    (want / (ed + 1e-30)).sqrt().min(MAX_STEREO_GAIN)
                } else {
                    0.0
                };
                if g > 0.0 {
                    self.gain[b] = g;
                    applied = true;
                }
            }

            if applied {
                for k in 0..bins {
                    let band = band_of_bin[k];
                    if band < 0 {
                        continue;
                    }
                    let g = self.gain[band as usize];
                    if g == 0.0 {
                        continue;
                    }
                    let s_re = self.side_re[k] + g * self.del_re[k];
                    let s_im = self.side_im[k] + g * self.del_im[k];
                    let l_re = self.mid_re[k] + s_re;
                    let l_im = self.mid_im[k] + s_im;
                    let r_re = self.mid_re[k] - s_re;
                    let r_im = self.mid_im[k] - s_im;
                    synth_left.log_magnitude[k] =
                        20.0 * (l_re * l_re + l_im * l_im).sqrt().max(1e-10).log10();
                    synth_left.phase[k] = l_im.atan2(l_re);
                    synth_right.log_magnitude[k] =
                        20.0 * (r_re * r_re + r_im * r_im).sqrt().max(1e-10).log10();
                    synth_right.phase[k] = r_im.atan2(r_re);
                }
            }
        }

        self.hop_count += 1;
        applied
    }
}

#[inline]
fn polar_to_cartesian(log_magnitude_db: f32, phase: f32) -> (f32, f32) {
    let mag = 10f32.powf(log_magnitude_db / 20.0);
    let (sin, cos) = phase.sin_cos();
    (mag * cos, mag * sin)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_frame(log_mag: f32, phase: f32) -> SpectralFrame {
        let mut frame = SpectralFrame::zeros(129);
        frame.log_magnitude.fill(log_mag);
        frame.phase.fill(phase);
        frame
    }

    #[test]
    fn ms_features_are_gain_relative_and_mono_collapsed_side_is_floor() {
        let layout = StereoLayout::new(256, 48_000);
        let l1 = make_frame(-20.0, 0.25);
        let r1 = make_frame(-20.0, 0.25);
        let l2 = make_frame(-8.0, 0.25);
        let r2 = make_frame(-8.0, 0.25);
        let (mut f1, mut f2) = (vec![0.0; 260], vec![0.0; 260]);
        let ref1 = layout.ms_features_into(&l1, &r1, &mut f1);
        let ref2 = layout.ms_features_into(&l2, &r2, &mut f2);
        assert!((ref2 - ref1 - 1.2).abs() < 1e-4);
        for k in 0..129 {
            assert!((f1[k] - f2[k]).abs() < 1e-4);
        }
        // Identical L and R => side power is 0 => side feature equals log10(1e-12) - ref.
        assert!((f1[129] - (LOG_FLOOR.log10() - ref1)).abs() < 1e-4);
        assert_eq!(f1[259], 1.0);
    }

    #[test]
    fn stereo_fill_preserves_mid_and_gates_clean_and_warmup_frames() {
        let mut fill = StereoFill::new(256, 48_000);
        let orig_l = make_frame(-20.0, 0.4);
        let orig_r = make_frame(-20.0, 0.4);
        let mut synth_l = orig_l.clone();
        let mut synth_r = orig_r.clone();
        // During warmup (< 32 hops), output stays untouched even with huge deficit.
        for _ in 0..12 {
            assert!(!fill.apply(
                &orig_l,
                &orig_r,
                &mut synth_l,
                &mut synth_r,
                &[0.0; 33],
                12_000.0,
                true,
                32,
                (0.0, 6.0),
            ));
            assert_eq!(synth_l.log_magnitude, orig_l.log_magnitude);
        }

        // Advance past warmup (total 32 hops).
        for _ in 12..32 {
            fill.apply(
                &orig_l,
                &orig_r,
                &mut synth_l,
                &mut synth_r,
                &[-30.0; 33],
                12_000.0,
                true,
                32,
                (0.0, 6.0),
            );
        }

        // Now apply significant predicted side deficit below 12 kHz cutoff.
        let deficit = [-4.0; 33];
        let applied = fill.apply(
            &orig_l,
            &orig_r,
            &mut synth_l,
            &mut synth_r,
            &deficit,
            12_000.0,
            true,
            32,
            (0.0, 6.0),
        );
        assert!(applied);

        // Low bins (< 4 kHz) and above-cutoff bins stay identical; mid is preserved everywhere.
        let band_of_bin = fill.layout().envelope().band_of_bin();
        for k in 0..129 {
            if band_of_bin[k] < 0 || k > 64 {
                assert_eq!(synth_l.log_magnitude[k], orig_l.log_magnitude[k]);
                assert_eq!(synth_r.log_magnitude[k], orig_r.log_magnitude[k]);
            } else {
                let (ol_re, ol_im) = polar_to_cartesian(orig_l.log_magnitude[k], orig_l.phase[k]);
                let (or_re, or_im) = polar_to_cartesian(orig_r.log_magnitude[k], orig_r.phase[k]);
                let (sl_re, sl_im) = polar_to_cartesian(synth_l.log_magnitude[k], synth_l.phase[k]);
                let (sr_re, sr_im) = polar_to_cartesian(
                    synth_right_val(&synth_r, k).0,
                    synth_right_val(&synth_r, k).1,
                );
                let orig_mid_re = 0.5 * (ol_re + or_re);
                let orig_mid_im = 0.5 * (ol_im + or_im);
                let new_mid_re = 0.5 * (sl_re + sr_re);
                let new_mid_im = 0.5 * (sl_im + sr_im);
                assert!((orig_mid_re - new_mid_re).abs() < 1e-5);
                assert!((orig_mid_im - new_mid_im).abs() < 1e-5);
            }
        }
    }

    fn synth_right_val(frame: &SpectralFrame, k: usize) -> (f32, f32) {
        (frame.log_magnitude[k], frame.phase[k])
    }
}
