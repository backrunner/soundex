//! Experimental native envelope predictor (P108/P109 causal GRU).
//!
//! Artifact `.sxenv`: magic `SXENV001`, little-endian u32 header length, a JSON
//! header, then little-endian f32 tensors in PyTorch order:
//! `inp.0.weight [H,I]`, `inp.0.bias [H]`, per layer `weight_ih [3H,in]`,
//! `weight_hh [3H,H]`, `bias_ih [3H]`, `bias_hh [3H]`, then `out.weight [O,H]`,
//! `out.bias [O]`. GRU gates are ordered r, z, n as in `torch.nn.GRU`. This is
//! an experimental opt-in format, not the production ONNX artifact contract.
//!
//! Optional header `context_period_frames` (P116) bounds GRU state age to the
//! training segment length: two instances restart from a zero state every
//! `period` hops, staggered by `period / 2`, and their outputs are crossfaded
//! with [`context_weight`] so only states aged `[warmup, period)` contribute.
//! Absent means one unbounded stream (P110-P113 behavior).

use std::path::Path;

use sha2::{Digest, Sha256};
use soundex_dsp::envelope::{EnvelopeLayout, FillTarget};

use crate::error::{Result, SoundExError};

const MAGIC: &[u8; 8] = b"SXENV001";
const MAX_PARAMETERS: usize = 2_000_000;
const MAX_CONTEXT_PERIOD: usize = 1 << 20;

fn invalid(message: impl Into<String>) -> SoundExError {
    SoundExError::ModelContract(message.into())
}

/// Loaded, validated envelope predictor weights.
#[derive(Debug)]
pub struct EnvelopeModel {
    input: usize,
    hidden: usize,
    layers: usize,
    output: usize,
    target: FillTarget,
    warmup_frames: usize,
    fill_gate_db: Option<(f32, f32)>,
    context_period_frames: Option<usize>,
    hole_fill: Option<HoleFillConfig>,
    w_in: Vec<f32>,
    b_in: Vec<f32>,
    w_ih: Vec<Vec<f32>>,
    w_hh: Vec<Vec<f32>>,
    b_ih: Vec<Vec<f32>>,
    b_hh: Vec<Vec<f32>>,
    w_out: Vec<f32>,
    b_out: Vec<f32>,
    payload_sha256: String,
}

/// P122 retained-band hole filling declared by the artifact.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HoleFillConfig {
    pub gate_db: (f32, f32),
    pub hole_db: f32,
    pub seed: u64,
}

/// Preallocated per-call buffers; one per physical channel.
#[derive(Debug, Clone)]
pub struct EnvelopeScratch {
    hidden_in: Vec<f32>,
    gates_x: Vec<f32>,
    gates_h: Vec<f32>,
}

fn take(values: &mut std::slice::Iter<'_, f32>, count: usize, name: &str) -> Result<Vec<f32>> {
    let out: Vec<f32> = values.by_ref().take(count).copied().collect();
    if out.len() != count {
        return Err(invalid(format!("truncated tensor {name}")));
    }
    Ok(out)
}

impl EnvelopeModel {
    /// Load and validate an `.sxenv` artifact for one FFT/hop and sample rate.
    pub fn load(path: &Path, fft_size: usize, hop_size: usize) -> Result<Self> {
        let bytes = std::fs::read(path)
            .map_err(|e| SoundExError::ModelNotFound(format!("{}: {e}", path.display())))?;
        Self::from_bytes(&bytes, fft_size, hop_size)
    }

    pub fn from_bytes(bytes: &[u8], fft_size: usize, hop_size: usize) -> Result<Self> {
        if bytes.len() < 12 || &bytes[..8] != MAGIC {
            return Err(invalid("not an SXENV001 envelope artifact"));
        }
        let header_len = u32::from_le_bytes(bytes[8..12].try_into().expect("4 bytes")) as usize;
        let header_end = 12usize
            .checked_add(header_len)
            .filter(|&end| end <= bytes.len())
            .ok_or_else(|| invalid("truncated envelope header"))?;
        let header: serde_json::Value = serde_json::from_slice(&bytes[12..header_end])
            .map_err(|e| invalid(format!("envelope header: {e}")))?;
        let payload = &bytes[header_end..];
        let digest = Sha256::digest(payload);
        let payload_sha256: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        let field = |key: &str| {
            header
                .get(key)
                .ok_or_else(|| invalid(format!("missing header {key}")))
        };
        let number = |key: &str| -> Result<usize> {
            field(key)?
                .as_u64()
                .map(|v| v as usize)
                .ok_or_else(|| invalid(format!("header {key} must be an integer")))
        };
        let text = |key: &str| -> Result<String> {
            field(key)?
                .as_str()
                .map(str::to_owned)
                .ok_or_else(|| invalid(format!("header {key} must be a string")))
        };
        if text("format")? != "soundex-envelope" || number("version")? != 1 {
            return Err(invalid("unsupported envelope format/version"));
        }
        if text("payload_sha256")? != payload_sha256 {
            return Err(invalid("envelope payload SHA-256 mismatch"));
        }
        if number("fft_size")? != fft_size || number("hop_size")? != hop_size {
            return Err(invalid("envelope artifact FFT/hop differs from the stream"));
        }
        if text("activation")? != "gelu-erf" || text("band_layout")? != "half-erb-4k-24k" {
            return Err(invalid("unsupported envelope activation or band layout"));
        }
        let target = match text("target")?.as_str() {
            "deficit" => FillTarget::Deficit,
            "level" => FillTarget::Level,
            _ => return Err(invalid("envelope target must be deficit or level")),
        };
        // Optional soft gate [low_db, high_db]; absent means no gate (P110 artifacts).
        let fill_gate_db = match header.get("fill_gate_db") {
            None | Some(serde_json::Value::Null) => None,
            Some(value) => {
                let pair = value
                    .as_array()
                    .filter(|v| v.len() == 2)
                    .and_then(|v| Some((v[0].as_f64()? as f32, v[1].as_f64()? as f32)))
                    .ok_or_else(|| invalid("fill_gate_db must be [low_db, high_db]"))?;
                if !pair.0.is_finite() || !pair.1.is_finite() || pair.1 <= pair.0 {
                    return Err(invalid("fill_gate_db requires finite low < high"));
                }
                Some(pair)
            }
        };
        let warmup_frames = number("warmup_frames")?;
        // Optional bounded GRU context (P116); absent means one unbounded stream.
        let context_period_frames = match header.get("context_period_frames") {
            None | Some(serde_json::Value::Null) => None,
            Some(value) => {
                let period = value
                    .as_u64()
                    .map(|v| v as usize)
                    .ok_or_else(|| invalid("context_period_frames must be an integer"))?;
                if period % 2 != 0 || period / 2 <= warmup_frames || period > MAX_CONTEXT_PERIOD {
                    return Err(invalid(
                        "context_period_frames must be even, above twice the warmup and bounded",
                    ));
                }
                Some(period)
            }
        };
        // Optional retained-band hole filling (P122); absent means none.
        let hole_fill =
            match header.get("hole_fill") {
                None | Some(serde_json::Value::Null) => None,
                Some(value) => {
                    let gate = value
                        .get("gate_db")
                        .and_then(|g| g.as_array())
                        .filter(|g| g.len() == 2)
                        .and_then(|g| Some((g[0].as_f64()? as f32, g[1].as_f64()? as f32)));
                    let hole_db = value
                        .get("hole_db")
                        .and_then(|v| v.as_f64())
                        .map(|v| v as f32);
                    let seed = value.get("seed").and_then(|v| v.as_u64());
                    match (gate, hole_db, seed) {
                        (Some(gate), Some(hole_db), Some(seed))
                            if gate.0.is_finite() && gate.1 > gate.0 && hole_db > 0.0 =>
                        {
                            Some(HoleFillConfig {
                                gate_db: gate,
                                hole_db,
                                seed,
                            })
                        }
                        _ => return Err(invalid(
                            "hole_fill needs gate_db [low, high], hole_db > 0 and an integer seed",
                        )),
                    }
                }
            };
        let (input, hidden, layers, output) = (
            number("input")?,
            number("hidden")?,
            number("layers")?,
            number("output")?,
        );
        if input != fft_size / 2 + 3
            || output != EnvelopeLayout::band_count()
            || !(1..=1024).contains(&hidden)
            || !(1..=4).contains(&layers)
        {
            return Err(invalid(
                "envelope tensor geometry differs from the stream layout",
            ));
        }
        let mut expected = hidden * input + hidden + output * hidden + output;
        // The input projection maps to `hidden`, so every GRU layer has width `hidden`.
        expected += layers * (6 * hidden * hidden + 6 * hidden);
        if expected > MAX_PARAMETERS || payload.len() != expected * 4 {
            return Err(invalid(format!(
                "envelope payload has {} bytes, expected {}",
                payload.len(),
                expected * 4
            )));
        }
        let values: Vec<f32> = payload
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        if values.iter().any(|v| !v.is_finite()) {
            return Err(invalid("envelope weights must be finite"));
        }
        let mut it = values.iter();
        let w_in = take(&mut it, hidden * input, "inp.weight")?;
        let b_in = take(&mut it, hidden, "inp.bias")?;
        let (mut w_ih, mut w_hh, mut b_ih, mut b_hh) = (vec![], vec![], vec![], vec![]);
        for _ in 0..layers {
            w_ih.push(take(&mut it, 3 * hidden * hidden, "weight_ih")?);
            w_hh.push(take(&mut it, 3 * hidden * hidden, "weight_hh")?);
            b_ih.push(take(&mut it, 3 * hidden, "bias_ih")?);
            b_hh.push(take(&mut it, 3 * hidden, "bias_hh")?);
        }
        let w_out = take(&mut it, output * hidden, "out.weight")?;
        let b_out = take(&mut it, output, "out.bias")?;
        Ok(Self {
            input,
            hidden,
            layers,
            output,
            target,
            warmup_frames,
            fill_gate_db,
            context_period_frames,
            hole_fill,
            w_in,
            b_in,
            w_ih,
            w_hh,
            b_ih,
            b_hh,
            w_out,
            b_out,
            payload_sha256,
        })
    }

    pub fn input_len(&self) -> usize {
        self.input
    }
    pub fn output_len(&self) -> usize {
        self.output
    }
    pub fn state_len(&self) -> usize {
        self.hidden * self.layers
    }
    pub fn target(&self) -> FillTarget {
        self.target
    }
    pub fn warmup_frames(&self) -> usize {
        self.warmup_frames
    }
    pub fn fill_gate_db(&self) -> Option<(f32, f32)> {
        self.fill_gate_db
    }
    /// Retained-band hole filling (P122), or `None`.
    pub fn hole_fill(&self) -> Option<HoleFillConfig> {
        self.hole_fill
    }
    /// Bounded GRU context period in hops (P116), or `None` for one unbounded stream.
    pub fn context_period_frames(&self) -> Option<usize> {
        self.context_period_frames
    }
    pub fn payload_sha256(&self) -> &str {
        &self.payload_sha256
    }

    pub fn scratch(&self) -> EnvelopeScratch {
        EnvelopeScratch {
            hidden_in: vec![0.0; self.hidden],
            gates_x: vec![0.0; 3 * self.hidden],
            gates_h: vec![0.0; 3 * self.hidden],
        }
    }

    /// One causal frame: `x` -> `out` (log10 energies relative to the loudness
    /// reference), updating `state` ([layer][hidden]) in place. No allocation.
    pub fn step(
        &self,
        x: &[f32],
        state: &mut [f32],
        scratch: &mut EnvelopeScratch,
        out: &mut [f32],
    ) {
        let h = self.hidden;
        debug_assert_eq!(x.len(), self.input);
        debug_assert_eq!(state.len(), self.state_len());
        debug_assert_eq!(out.len(), self.output);
        affine(&self.w_in, &self.b_in, x, &mut scratch.hidden_in);
        for value in &mut scratch.hidden_in {
            *value = gelu(*value);
        }
        for layer in 0..self.layers {
            let hidden = &mut state[layer * h..(layer + 1) * h];
            affine(
                &self.w_ih[layer],
                &self.b_ih[layer],
                &scratch.hidden_in,
                &mut scratch.gates_x,
            );
            affine(
                &self.w_hh[layer],
                &self.b_hh[layer],
                hidden,
                &mut scratch.gates_h,
            );
            let (xr, rest) = scratch.gates_x.split_at(h);
            let (xz, xn) = rest.split_at(h);
            let (hr, rest) = scratch.gates_h.split_at(h);
            let (hz, hn) = rest.split_at(h);
            for (j, value) in hidden.iter_mut().enumerate() {
                let r = sigmoid(xr[j] + hr[j]);
                let z = sigmoid(xz[j] + hz[j]);
                let n = (xn[j] + r * hn[j]).tanh();
                *value = (1.0 - z) * n + z * *value;
            }
            scratch.hidden_in.copy_from_slice(hidden);
        }
        affine(&self.w_out, &self.b_out, &scratch.hidden_in, out);
    }
}

/// State ages `(instance 0, instance 1)` at stream hop `hop` under bounded context.
///
/// Instance 0 restarts at hops 0, P, 2P, ...; instance 1 at P/2, 3P/2, ... and
/// before its first restart runs from hop 0 (identical to instance 0).
pub fn context_ages(hop: u64, period: u64) -> (u64, u64) {
    let half = period / 2;
    let second = if hop < half {
        hop
    } else {
        (hop - half) % period
    };
    (hop % period, second)
}

/// Crossfade weight of a state `age` hops old: zero during warmup, a linear ramp
/// to one at P/2, one for `warmup` hops, then a linear ramp to zero at P. Two
/// instances staggered by P/2 sum to one (matches `envelope_fill.context_weight`).
pub fn context_weight(age: u64, period: u64, warmup: u64) -> f32 {
    let half = period / 2;
    let ramp = (half - warmup) as f32;
    if age < warmup {
        0.0
    } else if age < half {
        (age - warmup) as f32 / ramp
    } else if age < half + warmup {
        1.0
    } else {
        (1.0 - (age - half - warmup) as f32 / ramp).max(0.0)
    }
}

fn affine(weight: &[f32], bias: &[f32], x: &[f32], out: &mut [f32]) {
    let cols = x.len();
    for ((row, &b), value) in weight.chunks_exact(cols).zip(bias).zip(out.iter_mut()) {
        *value = b + row.iter().zip(x).map(|(w, v)| w * v).sum::<f32>();
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Exact-form GELU 0.5 x (1 + erf(x / sqrt 2)), as `torch.nn.GELU()`.
fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + erf(x as f64 * std::f64::consts::FRAC_1_SQRT_2) as f32)
}

/// erf via the Numerical Recipes erfc Chebyshev fit (|error| < 1.2e-7).
fn erf(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let poly = -z * z - 1.265_512_23
        + t * (1.000_023_68
            + t * (0.374_091_96
                + t * (0.096_784_18
                    + t * (-0.186_288_06
                        + t * (0.278_868_07
                            + t * (-1.135_203_98
                                + t * (1.488_515_87 + t * (-0.822_152_23 + t * 0.170_872_77))))))));
    let erfc = t * poly.exp();
    if x >= 0.0 {
        1.0 - erfc
    } else {
        erfc - 1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn erf_matches_reference_values() {
        for (x, want) in [
            (0.0, 0.0),
            (0.5, 0.520_499_877_8),
            (1.0, 0.842_700_792_9),
            (-2.0, -0.995_322_265),
        ] {
            assert!((erf(x) - want).abs() < 2e-7, "erf({x})");
        }
    }

    #[test]
    fn rejects_bad_magic_and_truncation() {
        assert!(EnvelopeModel::from_bytes(b"NOTSXENV0000", 256, 128).is_err());
        let mut bytes = MAGIC.to_vec();
        bytes.extend_from_slice(&100u32.to_le_bytes());
        assert!(EnvelopeModel::from_bytes(&bytes, 256, 128).is_err());
    }
}
