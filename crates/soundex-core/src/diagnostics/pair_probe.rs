//! Offline diagnostic. Each record is measured before applying either current edit.
use crate::{channel::ChannelProcessor, SoundExConfig};
use rustfft::{num_complex::Complex, Fft, FftPlanner};
use std::{error::Error, path::Path, sync::Arc};

type Entry = (usize, usize, f32, f32, f64);
type Plan = Vec<Vec<Vec<Entry>>>;
type Result<T> = std::result::Result<T, Box<dyn Error>>;

pub(super) struct PairProbe {
    edit: bool,
    slope: [f64; 3],
    plan: Plan,
    fft: Arc<dyn Fft<f64>>,
    pub records: Vec<[f64; 11]>,
}

impl PairProbe {
    pub fn load(path: &Path, hops: usize, channels: usize) -> Result<Self> {
        let (edit, slope, plan): (bool, [f64; 3], Plan) =
            serde_json::from_slice(&std::fs::read(path)?)?;
        if plan.len() != hops
            || plan.iter().any(|h| h.len() != channels)
            || !slope.iter().all(|x| x.is_finite())
        {
            return Err("invalid pair plan geometry or coefficients".into());
        }
        for row in plan.iter().flatten() {
            let mut used = [false; 129];
            for &(a, b, ra, rb, m) in row {
                if a >= 129
                    || b >= 129
                    || a == b
                    || used[a]
                    || used[b]
                    || !ra.is_finite()
                    || !rb.is_finite()
                    || !m.is_finite()
                {
                    return Err("invalid or repeated pair member".into());
                }
                used[a] = true;
                used[b] = true;
            }
        }
        Ok(Self {
            edit,
            slope,
            plan,
            fft: FftPlanner::new().plan_fft_forward(256),
            records: Vec::new(),
        })
    }

    pub fn apply(
        &mut self,
        hop: usize,
        ch: usize,
        channel: &ChannelProcessor,
        config: &SoundExConfig,
        prediction: &mut [f32],
    ) -> Result<()> {
        let entries = self
            .plan
            .get(hop)
            .ok_or("pair plan exhausted")?
            .get(ch)
            .ok_or("missing pair channel")?;
        if entries.is_empty() {
            return Ok(());
        }
        if !channel.needs_enhancement() {
            return Err("pair plan activated a bypassed channel".into());
        }
        let (mut weights, mut phase) = ([0.; 129], [0.; 129]);
        let tail = channel.prior_synthesis(config, &prediction[129..], &mut weights, &mut phase)?;
        let mut spectrum = [Complex::default(); 256];
        for (bin, sample) in spectrum.iter_mut().zip(tail) {
            bin.re = f64::from(*sample);
        }
        self.fft.process(&mut spectrum);
        for &(a, b, ra, rb, margin) in entries {
            let features = |k: usize| {
                let aligned = spectrum[k] * Complex::from_polar(1., -f64::from(phase[k]))
                    / (spectrum[k].norm() + 1e-10);
                [f64::from(weights[k]), aligned.re, aligned.im]
            };
            let (x, y) = (features(a), features(b));
            if [a, b]
                .iter()
                .any(|&k| k * (config.sample_rate as usize) < 8000 * 256 || weights[k] >= 1.)
            {
                return Err("pair falls outside localized reversal support".into());
            }
            let score = (0..3).fold(margin, |v, i| v + self.slope[i] * (y[i] - x[i]));
            if !score.is_finite() {
                return Err("nonfinite pair score".into());
            }
            let right = score > 0.;
            let action = if self.edit {
                if right {
                    prediction[b] = rb;
                    2.
                } else {
                    prediction[a] = ra;
                    1.
                }
            } else {
                0.
            };
            self.records.push([
                hop as f64, ch as f64, a as f64, b as f64, x[0], x[1], x[2], y[0], y[1], y[2],
                action,
            ]);
        }
        Ok(())
    }
}
