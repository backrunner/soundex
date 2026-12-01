//! Per-channel streaming DSP around one shared batched inference call.

use ndarray::{s, Array3, Array4, ArrayView3};
use soundex_dsp::bandwidth::{BandwidthDetector, BandwidthDetectorConfig};
use soundex_dsp::crossover::CrossoverBlend;
use soundex_dsp::envelope::EnvelopeFill;
use soundex_dsp::extension::SpectralExtension;
use soundex_dsp::limiter::Limiter;
use soundex_dsp::loudness::{rms, LoudnessMatcher};
use soundex_dsp::phase::PhaseSmoother;
use soundex_dsp::stft::{SpectralFrame, StftAnalyzer, StftSynthesizer};

use crate::config::{EnhancementMode, HighBandGain, PhasePolicy, SoundExConfig};
use crate::envelope::{context_ages, context_weight, EnvelopeModel, EnvelopeScratch};
use crate::error::{Result, SoundExError};
use crate::processor::ProcessInfo;
use crate::stream::StreamBuffer;

pub(crate) struct ChannelProcessor {
    analyzer: StftAnalyzer,
    synthesizer: StftSynthesizer,
    detector: BandwidthDetector,
    loudness: LoudnessMatcher,
    phase_smoother: PhaseSmoother,
    crossover: CrossoverBlend,
    extension: Option<(SpectralExtension, SpectralFrame)>,
    envelope: Option<EnvelopeChannel>,
    limiter: Limiter,
    input: StreamBuffer,
    original: SpectralFrame,
    history: Array3<f32>,
    history_observed: usize,
    synthesis: SpectralFrame,
    original_magnitude: Vec<f32>,
    generated_magnitude: Vec<f32>,
    blended_magnitude: Vec<f32>,
    predicted_phase: Vec<f32>,
    crossover_weights: Vec<f32>,
    phase_weights: Vec<f32>,
    dry: Vec<f32>,
    wet: Vec<f32>,
    needs_enhancement: bool,
    detected_bandwidth_hz: f32,
    enhancement_gain_db: f32,
}

impl ChannelProcessor {
    pub(crate) fn new(config: &SoundExConfig, context_frames: usize) -> Self {
        let detector = BandwidthDetector::new(BandwidthDetectorConfig {
            threshold_db: config.bypass_threshold_db,
            min_bandwidth_ratio: config.min_bandwidth_ratio,
            ..Default::default()
        });
        let bins = config.fft_size / 2 + 1;
        let mut history = Array3::zeros((2, context_frames, bins));
        history.slice_mut(s![0, .., ..]).fill(-200.0);
        Self {
            analyzer: StftAnalyzer::new(config.fft_size, config.hop_size),
            synthesizer: StftSynthesizer::new(config.fft_size, config.hop_size),
            detector,
            loudness: LoudnessMatcher::new(-6.0, 0.1),
            phase_smoother: PhaseSmoother::new(),
            crossover: CrossoverBlend::new(config.crossover_width_hz),
            extension: matches!(
                config.enhancement_mode,
                EnhancementMode::Spectral | EnhancementMode::Hybrid
            )
            .then(|| {
                (
                    SpectralExtension::new(config.fft_size, config.hop_size),
                    SpectralFrame::zeros(bins),
                )
            }),
            envelope: None,
            limiter: Limiter::with_mode(config.limiter_ceiling, 10.0, config.limiter_mode),
            input: StreamBuffer::with_latency_padding(config.fft_size, config.hop_size),
            original: SpectralFrame::zeros(bins),
            history,
            history_observed: 0,
            synthesis: SpectralFrame::zeros(bins),
            original_magnitude: vec![0.0; bins],
            generated_magnitude: vec![0.0; bins],
            blended_magnitude: vec![0.0; bins],
            predicted_phase: vec![0.0; bins],
            crossover_weights: vec![0.0; bins],
            phase_weights: vec![0.0; bins],
            dry: vec![0.0; config.hop_size],
            wet: vec![0.0; config.hop_size],
            needs_enhancement: false,
            detected_bandwidth_hz: 0.0,
            enhancement_gain_db: 0.0,
        }
    }

    pub(crate) fn analyze_hop(&mut self, input: &[f32], config: &SoundExConfig) -> Result<()> {
        self.input.push(input)?;
        if let Some((extension, _)) = &mut self.extension {
            extension.advance();
        }
        if !self.input.is_frame_ready() {
            return Err(SoundExError::InvalidInput(
                "internal stream did not receive a complete hop".into(),
            ));
        }

        let frame = self.input.current_frame();
        self.dry.copy_from_slice(&frame[..config.hop_size]);
        self.analyzer.analyze_into(frame, &mut self.original);
        // Advance for every observed hop, even when enhancement is bypassed.
        // History belongs to the physical channel, never to an active batch row.
        let bins = self.original.log_magnitude.len();
        for feature in 0..2 {
            let mut plane = self.history.slice_mut(s![feature, .., ..]);
            let values = plane.as_slice_mut().expect("history plane is contiguous");
            values.copy_within(bins.., 0);
            let last = values.len() - bins;
            values[last..].copy_from_slice(if feature == 0 {
                &self.original.log_magnitude
            } else {
                &self.original.phase
            });
        }
        self.history_observed = (self.history_observed + 1).min(self.history.shape()[1]);
        self.detected_bandwidth_hz = self
            .detector
            .detect(&self.original.log_magnitude, config.sample_rate);
        if frame.iter().all(|sample| sample.abs() <= 1e-10) {
            // Silence is not missing high frequencies. Clear hangover so the
            // generator cannot invent noise after music stops or in a silent
            // channel of an otherwise active stereo stream.
            self.detector.reset();
            self.needs_enhancement = false;
        } else {
            self.needs_enhancement = self
                .detector
                .needs_enhancement(self.detected_bandwidth_hz, config.sample_rate as f32 / 2.0)
                && self.history_observed == self.history.shape()[1];
        }
        self.enhancement_gain_db = 0.0;
        self.input.advance();
        Ok(())
    }

    pub(crate) fn write_model_input(&self, input: &mut Array4<f32>, batch_index: usize) {
        input
            .slice_mut(s![batch_index, .., .., ..])
            .assign(&self.history);
    }

    pub(crate) fn finish_hop(
        &mut self,
        prediction: Option<ArrayView3<'_, f32>>,
        config: &SoundExConfig,
    ) -> Result<ProcessInfo> {
        if self.needs_enhancement {
            if let Some(envelope) = &mut self.envelope {
                envelope.fill.apply(
                    &self.original,
                    &envelope.prediction,
                    self.detected_bandwidth_hz,
                    envelope.current_hop,
                    &mut self.synthesis,
                );
            } else {
                self.enhance(prediction, config)?;
            }
        } else {
            self.synthesis
                .log_magnitude
                .copy_from_slice(&self.original.log_magnitude);
            self.synthesis.phase.copy_from_slice(&self.original.phase);
        }
        self.synthesizer
            .synthesize_into(&self.synthesis, &mut self.wet);
        self.limiter.process_buffer(&mut self.wet);
        Ok(self.info())
    }

    fn enhance(
        &mut self,
        prediction: Option<ArrayView3<'_, f32>>,
        config: &SoundExConfig,
    ) -> Result<()> {
        let bins = self.original.log_magnitude.len();
        if config.enhancement_mode != EnhancementMode::Spectral && prediction.is_none() {
            return Err(SoundExError::Inference(
                "active channel has no batched model output".into(),
            ));
        }
        if let Some(prediction) = prediction
            .as_ref()
            .filter(|prediction| prediction.shape() != [2, 1, bins])
        {
            return Err(SoundExError::Inference(format!(
                "channel prediction must have shape [2, 1, {bins}], got {:?}",
                prediction.shape()
            )));
        }
        for bin in 0..bins {
            self.original_magnitude[bin] = 10.0f32.powf(self.original.log_magnitude[bin] / 20.0);
            if let Some(prediction) = &prediction {
                self.generated_magnitude[bin] =
                    10.0f32.powf(prediction[[0, 0, bin]].clamp(-200.0, 100.0) / 20.0);
                self.predicted_phase[bin] = prediction[[1, 0, bin]];
            } else {
                self.generated_magnitude[bin] = self.original_magnitude[bin];
                self.predicted_phase[bin] = self.original.phase[bin];
            }
        }

        let bin_resolution = config.sample_rate as f32 / config.fft_size as f32;
        let cutoff_bin = ((self.detected_bandwidth_hz / bin_resolution).round() as usize)
            .clamp(1, bins.saturating_sub(1));
        let reference_bins = ((config.crossover_width_hz / bin_resolution).round() as usize)
            .max(1)
            .min(cutoff_bin);
        let low_rms = rms(&self.original_magnitude[cutoff_bin - reference_bins..cutoff_bin]);
        let high_rms = rms(&self.generated_magnitude[cutoff_bin..]);
        let gain = if config.enhancement_mode == EnhancementMode::Spectral
            || config.high_band_gain == HighBandGain::Model
        {
            1.0
        } else {
            if let Some(calibration) = &config.gain_calibration {
                let features = soundex_dsp::gain_calibration::gain_features(
                    &self.original_magnitude,
                    cutoff_bin,
                    reference_bins,
                    config.sample_rate,
                );
                self.loudness.compute_gain_with_ratio(
                    low_rms,
                    high_rms,
                    calibration.target_ratio_db(&features),
                )
            } else {
                self.loudness.compute_gain(low_rms, high_rms)
            }
        };
        self.crossover.compute_weights_into(
            self.detected_bandwidth_hz,
            bin_resolution,
            &mut self.crossover_weights,
        );
        apply_generated_gain(&mut self.generated_magnitude, &self.crossover_weights, gain);
        if let Some((extension, candidate)) = &mut self.extension {
            let confidence = extension.generate_into(
                &self.original,
                self.detected_bandwidth_hz,
                config.sample_rate,
                candidate,
            );
            if config.enhancement_mode == EnhancementMode::Hybrid {
                blend_texture(
                    &mut self.generated_magnitude,
                    &self.crossover_weights,
                    candidate,
                    0.25 * confidence,
                    (750.0 / bin_resolution).round().max(1.0) as usize,
                );
            }
            for bin in 0..bins {
                if self.crossover_weights[bin] == 0.0 {
                    continue;
                }
                let dsp_magnitude = 10.0_f32.powf(candidate.log_magnitude[bin] / 20.0);
                if config.enhancement_mode == EnhancementMode::Spectral {
                    // Preserve surviving detail rather than replacing it with
                    // the DSP floor or attenuating the crossover region.
                    if dsp_magnitude > self.original_magnitude[bin] {
                        self.generated_magnitude[bin] = dsp_magnitude;
                        self.predicted_phase[bin] = candidate.phase[bin];
                    }
                }
            }
        }
        self.crossover
            .apply_into(
                &self.original_magnitude,
                &self.generated_magnitude,
                &self.crossover_weights,
                &mut self.blended_magnitude,
            )
            .map_err(|error| SoundExError::Dsp(error.to_string()))?;
        match config.phase_policy {
            PhasePolicy::Model => self.phase_weights.copy_from_slice(&self.crossover_weights),
            PhasePolicy::Observed => self.phase_weights.fill(0.0),
            PhasePolicy::SurvivingPower => {
                for (bin, weight) in self.phase_weights.iter_mut().enumerate() {
                    *weight = soundex_dsp::phase::surviving_power_weight(
                        self.crossover_weights[bin],
                        self.original_magnitude[bin],
                        self.generated_magnitude[bin],
                    );
                }
            }
        }
        self.phase_smoother
            .smooth_into(
                &self.original.phase,
                &self.predicted_phase,
                &self.phase_weights,
                &mut self.synthesis.phase,
            )
            .map_err(|error| SoundExError::Dsp(error.to_string()))?;
        for bin in 0..bins {
            self.synthesis.log_magnitude[bin] = if self.crossover_weights[bin] == 0.0 {
                self.original.log_magnitude[bin]
            } else {
                20.0 * self.blended_magnitude[bin].max(1e-10).log10()
            };
        }
        self.enhancement_gain_db = 20.0 * gain.max(1e-10).log10();
        Ok(())
    }

    /// Explicit offline intervention. The production finish_hop never calls this.
    #[cfg(any(feature = "ort-backend", test))]
    pub(crate) fn finish_hop_ablation(
        &mut self,
        prediction: ArrayView3<'_, f32>,
        config: &SoundExConfig,
        mode: crate::diagnostics::ablation::FusionAblation,
    ) -> Result<ProcessInfo> {
        use crate::diagnostics::ablation::FusionAblation;
        if mode == FusionAblation::Current {
            return self.finish_hop(Some(prediction), config);
        }
        if config.high_band_gain != HighBandGain::Model
            || config.enhancement_mode != EnhancementMode::Neural
            || config.phase_policy != PhasePolicy::Model
        {
            return Err(SoundExError::InvalidInput(
                "ablation requires neural model gain/phase".into(),
            ));
        }
        if mode == FusionAblation::SafetyOnly {
            // Called only after context warmup. Does not alter the input condition,
            // which was captured before this output-side intervention.
            self.needs_enhancement = true;
        }
        if !self.needs_enhancement {
            return self.finish_hop(Some(prediction), config);
        }
        self.enhance(Some(prediction), config)?;
        for bin in 0..self.synthesis.phase.len() {
            if mode.uses_model_magnitude(
                bin,
                config.sample_rate,
                config.fft_size,
                self.crossover_weights[bin],
            ) {
                self.synthesis.log_magnitude[bin] = prediction[[0, 0, bin]].clamp(-200.0, 100.0);
            }
            if !mode.retains_phase_fusion() {
                self.synthesis.phase[bin] = prediction[[1, 0, bin]];
            }
        }
        self.synthesizer
            .synthesize_into(&self.synthesis, &mut self.wet);
        self.limiter.process_buffer(&mut self.wet);
        Ok(self.info())
    }

    /// Frozen neural/model-phase diagnostic, evaluated before the magnitude choice.
    #[cfg(feature = "ort-backend")]
    pub(crate) fn prior_synthesis<'a>(
        &'a self,
        config: &SoundExConfig,
        proposed_phase: &[f32],
        weights: &mut [f32],
        phase: &mut [f32],
    ) -> Result<&'a [f32]> {
        if config.phase_policy != PhasePolicy::Model || config.high_band_gain != HighBandGain::Model
        {
            return Err(SoundExError::InvalidInput(
                "prior synthesis requires model gain and phase".into(),
            ));
        }
        self.crossover.compute_weights_into(
            self.detected_bandwidth_hz,
            config.sample_rate as f32 / config.fft_size as f32,
            weights,
        );
        self.phase_smoother
            .smooth_into(&self.original.phase, proposed_phase, weights, phase)
            .map_err(|e| SoundExError::Dsp(e.to_string()))?;
        Ok(self.synthesizer.pending_hop())
    }

    /// Offline diagnostic access to the exact observed frame, not a second detector.
    pub(crate) fn observed_spectrum(&self) -> &SpectralFrame {
        &self.original
    }

    /// Borrow actual synthesis and weights for offline diagnostics only.
    /// Weight storage can be stale during bypass; callers must report zeros then.
    #[cfg(feature = "ort-backend")]
    pub(crate) fn synthesis_trace(&self) -> (&SpectralFrame, &[f32], &[f32]) {
        (
            &self.synthesis,
            &self.crossover_weights,
            &self.phase_weights,
        )
    }

    pub(crate) fn needs_enhancement(&self) -> bool {
        self.needs_enhancement
    }

    pub(crate) fn suppress_enhancement(&mut self) {
        self.needs_enhancement = false;
    }

    /// Allocate envelope state for this physical channel (construction time only).
    pub(crate) fn attach_envelope(
        &mut self,
        model: &EnvelopeModel,
        config: &SoundExConfig,
        channel_index: u64,
    ) {
        let mut fill = EnvelopeFill::new(config.fft_size, config.sample_rate, model.target());
        if let Some((low, high)) = model.fill_gate_db() {
            fill = fill.with_gate_db(low, high);
        }
        if let Some(holes) = model.hole_fill() {
            // P122: the channel index is the noise stream, so channels fill independently.
            fill = fill.with_hole_fill(
                holes.gate_db.0,
                holes.gate_db.1,
                holes.hole_db,
                holes.seed,
                channel_index,
            );
        }
        self.envelope = Some(EnvelopeChannel {
            fill,
            features: vec![0.0; model.input_len()],
            prediction: vec![0.0; model.output_len()],
            state: vec![0.0; model.state_len()],
            scratch: model.scratch(),
            second: model.context_period_frames().map(|period| BoundedContext {
                period: period as u64,
                state: vec![0.0; model.state_len()],
                prediction: vec![0.0; model.output_len()],
            }),
            hop: 0,
            current_hop: 0,
        });
    }

    /// Advance the causal envelope model on the analyzed frame. Runs on every
    /// hop, including bypass and silence, so history follows the stream.
    /// Enhancement stays suppressed until the declared warmup has elapsed.
    pub(crate) fn envelope_step(&mut self, model: &EnvelopeModel) {
        let Some(envelope) = &mut self.envelope else {
            return;
        };
        let reference = envelope
            .fill
            .layout()
            .features_into(&self.original.log_magnitude, &mut envelope.features);
        let weights = envelope.second.as_mut().map(|second| {
            // P116 bounded context: scheduled zero-state restarts, then a crossfade.
            let (age0, age1) = context_ages(envelope.hop, second.period);
            if age0 == 0 {
                envelope.state.fill(0.0);
            }
            if age1 == 0 {
                second.state.fill(0.0);
            }
            model.step(
                &envelope.features,
                &mut second.state,
                &mut envelope.scratch,
                &mut second.prediction,
            );
            if envelope.hop < second.period / 2 {
                (1.0, 0.0) // Both instances are identical before the first stagger.
            } else {
                let warmup = model.warmup_frames() as u64;
                (
                    context_weight(age0, second.period, warmup),
                    context_weight(age1, second.period, warmup),
                )
            }
        });
        model.step(
            &envelope.features,
            &mut envelope.state,
            &mut envelope.scratch,
            &mut envelope.prediction,
        );
        match (weights, &envelope.second) {
            (Some((w0, w1)), Some(second)) => {
                for (value, other) in envelope.prediction.iter_mut().zip(&second.prediction) {
                    *value = w0 * *value + w1 * other + reference;
                }
            }
            _ => {
                for value in &mut envelope.prediction {
                    *value += reference;
                }
            }
        }
        envelope.current_hop = envelope.hop;
        envelope.hop += 1;
        if envelope.current_hop < model.warmup_frames() as u64 {
            self.needs_enhancement = false;
        }
    }

    pub(crate) fn dry(&self) -> &[f32] {
        &self.dry
    }

    pub(crate) fn wet(&self) -> &[f32] {
        &self.wet
    }

    pub(crate) fn info(&self) -> ProcessInfo {
        ProcessInfo {
            bypassed: !self.needs_enhancement,
            detected_bandwidth_hz: self.detected_bandwidth_hz,
            enhancement_gain_db: self.enhancement_gain_db,
        }
    }

    pub(crate) fn reset(&mut self) {
        self.synthesizer.reset();
        self.detector.reset();
        self.loudness.reset();
        if let Some((extension, _)) = &mut self.extension {
            extension.reset();
        }
        if let Some(envelope) = &mut self.envelope {
            envelope.fill.reset();
            envelope.state.fill(0.0);
            envelope.prediction.fill(0.0);
            if let Some(second) = &mut envelope.second {
                second.state.fill(0.0);
                second.prediction.fill(0.0);
            }
            envelope.hop = 0;
            envelope.current_hop = 0;
        }
        self.input.reset_with_latency_padding();
        self.history.fill(0.0);
        self.history_observed = 0;
        self.history.slice_mut(s![0, .., ..]).fill(-200.0);
        self.needs_enhancement = false;
        self.detected_bandwidth_hz = 0.0;
        self.enhancement_gain_db = 0.0;
        self.dry.fill(0.0);
        self.wet.fill(0.0);
    }
}

struct EnvelopeChannel {
    fill: EnvelopeFill,
    features: Vec<f32>,
    prediction: Vec<f32>,
    state: Vec<f32>,
    scratch: EnvelopeScratch,
    /// Second, staggered instance for bounded GRU context (P116); `None` streams.
    second: Option<BoundedContext>,
    hop: u64,
    current_hop: u64,
}

struct BoundedContext {
    period: u64,
    state: Vec<f32>,
    prediction: Vec<f32>,
}

fn blend_texture(
    model: &mut [f32],
    weights: &[f32],
    dsp: &SpectralFrame,
    mix: f32,
    band_bins: usize,
) {
    if mix <= 0.0 {
        return;
    }
    // Model phase and coarse (~750 Hz) energy envelopes remain authoritative.
    // DSP supplies only within-band texture. Limit blind energy before power
    // interpolation; never touch retained/crossover bins or the Nyquist bin.
    let Some(start) = weights.iter().position(|&weight| weight == 1.0) else {
        return;
    };
    let end = model.len() - 1;
    for first in (start..end).step_by(band_bins) {
        let last = (first + band_bins).min(end);
        let model_power: f32 = model[first..last].iter().map(|m| m * m).sum();
        let dsp_power: f32 = dsp.log_magnitude[first..last]
            .iter()
            .map(|db| 10.0_f32.powf(*db / 10.0))
            .sum();
        if model_power <= 1e-18 || dsp_power <= 1e-18 {
            continue;
        }
        let scale_squared = (model_power / dsp_power).min(1.0);
        for (bin, magnitude) in model.iter_mut().enumerate().take(last).skip(first) {
            let power = 10.0_f32.powf(dsp.log_magnitude[bin] / 10.0) * scale_squared;
            *magnitude = ((1.0 - mix) * *magnitude * *magnitude + mix * power).sqrt();
        }
    }
}

fn apply_generated_gain(generated_magnitude: &mut [f32], weights: &[f32], gain: f32) {
    debug_assert_eq!(generated_magnitude.len(), weights.len());
    for (value, &weight) in generated_magnitude.iter_mut().zip(weights) {
        if weight > 0.0 {
            *value *= gain;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diagnostic_fusion_separates_magnitude_phase_and_input_bypass() {
        use crate::diagnostics::ablation::FusionAblation as F;
        let config = SoundExConfig {
            high_band_gain: HighBandGain::Model,
            ..Default::default()
        };
        let prediction = Array3::from_shape_fn((2, 1, 129), |(feature, _, bin)| {
            if feature == 0 {
                -40.0
            } else {
                0.4 + bin as f32 * 0.002
            }
        });
        let mut frames = Vec::new();
        for mode in [
            F::Current,
            F::MagnitudeOnly,
            F::PhaseOnly,
            F::Unfused,
            F::SafetyOnly,
        ] {
            let mut channel = ChannelProcessor::new(&config, 1);
            for hop in 0..12 {
                let input: Vec<_> = (0..128)
                    .map(|i| 0.1 * ((hop * 128 + i) as f32 * 0.13).sin())
                    .collect();
                channel.analyze_hop(&input, &config).unwrap();
                // Exercise moving crossover and active/inactive frames explicitly.
                channel.detected_bandwidth_hz = 7000.0 + hop as f32 * 53.0;
                channel.needs_enhancement = hop != 10;
                channel
                    .finish_hop_ablation(prediction.view(), &config, mode)
                    .unwrap();
                assert!(channel.wet.iter().all(|x| x.is_finite() && x.abs() <= 0.95));
                if hop == 10 && mode != F::SafetyOnly {
                    assert_eq!(channel.synthesis.phase, channel.original.phase);
                    assert_eq!(
                        channel.synthesis.log_magnitude,
                        channel.original.log_magnitude
                    );
                }
            }
            frames.push(channel.synthesis.clone());
        }
        assert_eq!(frames[0].log_magnitude, frames[1].log_magnitude);
        assert_eq!(frames[0].phase, frames[2].phase);
        for bin in 0..129 {
            for index in [2, 3, 4] {
                assert_eq!(frames[index].log_magnitude[bin], prediction[[0, 0, bin]]);
            }
            for index in [1, 3, 4] {
                assert_eq!(frames[index].phase[bin], prediction[[1, 0, bin]]);
            }
        }
    }

    #[test]
    fn phase_ablation_preserves_candidate_magnitude_gain_and_retained_bins() {
        let mut spectra = Vec::new();
        for phase_policy in [
            PhasePolicy::Model,
            PhasePolicy::Observed,
            PhasePolicy::SurvivingPower,
        ] {
            let config = SoundExConfig {
                phase_policy,
                min_bandwidth_ratio: 1.0,
                ..Default::default()
            };
            let mut channel = ChannelProcessor::new(&config, 1);
            let prediction = Array3::from_shape_fn((2, 1, 129), |(feature, _, bin)| {
                if feature == 0 {
                    -25.0
                } else {
                    (bin as f32 * 0.13).sin()
                }
            });
            for hop in 0..20 {
                let input: Vec<_> = (0..128)
                    .map(|i| 0.2 * (((hop * 128 + i) as f32) * 0.14).sin())
                    .collect();
                channel.analyze_hop(&input, &config).unwrap();
                if hop == 19 {
                    assert!(channel.needs_enhancement());
                }
                channel
                    .finish_hop(Some(prediction.view()), &config)
                    .unwrap();
            }
            for bin in 0..129 {
                if channel.crossover_weights[bin] == 0.0 {
                    assert_eq!(channel.original.phase[bin], channel.synthesis.phase[bin]);
                }
                if phase_policy == PhasePolicy::Observed {
                    assert_eq!(channel.original.phase[bin], channel.synthesis.phase[bin]);
                }
            }
            spectra.push((channel.synthesis.clone(), channel.enhancement_gain_db));
        }
        for (frame, gain) in &spectra[1..] {
            assert_eq!(frame.log_magnitude, spectra[0].0.log_magnitude);
            assert_eq!(*gain, spectra[0].1);
            assert_ne!(frame.phase, spectra[0].0.phase);
        }
    }

    #[test]
    fn observed_history_advances_during_bypass_and_reset_clears_it() {
        let config = SoundExConfig {
            min_bandwidth_ratio: 0.0,
            ..Default::default()
        };
        let mut channel = ChannelProcessor::new(&config, 9);
        let mut expected = Vec::new();
        for n in 0..12 {
            channel
                .analyze_hop(&vec![0.01 * (n + 1) as f32; 128], &config)
                .unwrap();
            assert!(!channel.needs_enhancement());
            expected.push(channel.original.log_magnitude.clone());
        }
        let mut input = Array4::zeros((1, 2, 9, 129));
        channel.write_model_input(&mut input, 0);
        for t in 0..9 {
            assert_eq!(
                input.slice(s![0, 0, t, ..]).as_slice().unwrap(),
                expected[t + 3]
            );
        }
        channel.reset();
        channel.write_model_input(&mut input, 0);
        assert!(input.slice(s![0, 0, .., ..]).iter().all(|&v| v == -200.0));
        assert!(input.slice(s![0, 1, .., ..]).iter().all(|&v| v == 0.0));
        assert_eq!(channel.history_observed, 0);
    }

    #[test]
    fn hybrid_texture_preserves_coarse_energy_budget_and_retained_bins() {
        let mut model = vec![1.0; 9];
        let weights = [0.0, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        let mut dsp = SpectralFrame::zeros(9);
        dsp.log_magnitude[2] = 100.0;
        blend_texture(&mut model, &weights, &dsp, 0.25, 3);
        assert_eq!(model[0], 1.0);
        assert_eq!(model[1], 1.0);
        assert_eq!(model[8], 1.0);
        for band in model[2..8].chunks(3) {
            assert!(band.iter().map(|v| v * v).sum::<f32>() <= band.len() as f32 + 1e-5);
        }
        model.fill(0.0);
        blend_texture(&mut model, &weights, &dsp, 0.25, 3);
        assert!(model.iter().all(|&value| value == 0.0));
    }

    #[test]
    fn generated_gain_covers_every_nonzero_crossover_weight() {
        let mut generated = vec![2.0; 4];
        let weights = vec![0.0, 0.1, 0.5, 1.0];

        apply_generated_gain(&mut generated, &weights, 3.0);

        assert_eq!(generated, vec![2.0, 6.0, 6.0, 6.0]);
        let blended = CrossoverBlend::new(1000.0)
            .apply(&[1.0; 4], &generated, &weights)
            .unwrap();
        assert_eq!(blended, vec![1.0, 1.5, 3.5, 6.0]);
    }

    #[test]
    fn zero_weight_db_bins_are_copied_without_round_trip_error() {
        let original_db = [-17.123_457, -9.75];
        let blended = [10.0f32.powf(original_db[0] / 20.0), 1.0];
        let weights = [0.0, 1.0];
        let result: Vec<f32> = original_db
            .iter()
            .zip(blended)
            .zip(weights)
            .map(|((&original, magnitude), weight)| {
                if weight == 0.0 {
                    original
                } else {
                    20.0 * magnitude.max(1e-10).log10()
                }
            })
            .collect();

        assert_eq!(result[0].to_bits(), original_db[0].to_bits());
    }
}
