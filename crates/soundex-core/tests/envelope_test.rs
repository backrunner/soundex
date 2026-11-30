//! Native envelope predictor parity and Envelope-mode stream behavior.

use std::path::PathBuf;

use soundex_core::envelope::EnvelopeModel;
use soundex_core::{EnhancementMode, SoundExConfig, SoundExProcessor};

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures")
        .join(name)
}

fn config(channels: u16, rate: u32) -> SoundExConfig {
    SoundExConfig::with_model(fixture("envelope-probe.sxenv"))
        .sample_rate(rate)
        .channels(channels)
        .enhancement_mode(EnhancementMode::Envelope)
}

/// Band-limited harmonic signal on channel 0 (as a 64 kbps codec would leave it).
fn lowpassed(frames: usize, channels: usize, rate: u32) -> Vec<f32> {
    (0..frames)
        .flat_map(|i| {
            let t = i as f32 / rate as f32;
            let value: f32 = (1..60)
                .map(|k| 200.0 * k as f32)
                .filter(|&hz| hz < 11_000.0)
                .map(|hz| 0.004 * (std::f32::consts::TAU * hz * t + hz).sin())
                .sum();
            (0..channels).map(move |c| if c == 0 { value } else { 0.0 })
        })
        .collect()
}

#[test]
fn native_gru_matches_pytorch_reference() {
    let model = EnvelopeModel::load(&fixture("envelope-probe.sxenv"), 256, 128).unwrap();
    let reference: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixture("envelope-probe.json")).unwrap())
            .unwrap();
    let as_vec = |v: &serde_json::Value| -> Vec<f32> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap() as f32)
            .collect()
    };
    let inputs = reference["inputs"].as_array().unwrap();
    let outputs = reference["outputs"].as_array().unwrap();
    let mut state = vec![0.0; model.state_len()];
    let mut scratch = model.scratch();
    let mut out = vec![0.0; model.output_len()];
    let mut worst = 0.0f32;
    for (x, y) in inputs.iter().zip(outputs) {
        model.step(&as_vec(x), &mut state, &mut scratch, &mut out);
        for (a, b) in out.iter().zip(as_vec(y)) {
            worst = worst.max((a - b).abs());
        }
    }
    assert!(worst < 2e-5, "max |native - torch| = {worst}");
    for (a, b) in state.iter().zip(as_vec(&reference["final_state"])) {
        assert!((a - b).abs() < 2e-5);
    }
    assert_eq!(model.warmup_frames(), 4);
}

#[test]
fn tampered_or_mismatched_artifacts_are_rejected() {
    let mut bytes = std::fs::read(fixture("envelope-probe.sxenv")).unwrap();
    assert!(EnvelopeModel::from_bytes(&bytes, 512, 256).is_err());
    let last = bytes.len() - 1;
    bytes[last] ^= 0x40;
    let error = EnvelopeModel::from_bytes(&bytes, 256, 128).unwrap_err();
    assert!(error.to_string().contains("SHA-256"), "{error}");
    let missing = config(1, 48_000);
    let mut missing = missing.clone();
    missing.model_path = "does-not-exist.sxenv".into();
    assert!(SoundExProcessor::new(missing).is_err());
}

#[test]
fn warmup_is_dry_then_envelope_adds_high_band() {
    let rate = 48_000;
    let input = lowpassed(rate as usize, 1, rate);
    let mut envelope = SoundExProcessor::new(config(1, rate)).unwrap();
    let mut bypass_config = config(1, rate);
    bypass_config.min_bandwidth_ratio = 0.0; // Detector never requests enhancement.
    let mut bypass = SoundExProcessor::new(bypass_config).unwrap();
    let wet = envelope.process_buffer(&input).unwrap();
    let dry = bypass.process_buffer(&input).unwrap();
    assert_eq!(wet.len(), input.len());
    assert!(wet.iter().all(|v| v.is_finite()));
    // Warmup (4 hops) plus analysis latency: identical to the dry path.
    assert_eq!(wet[..4 * 128 - 128], dry[..4 * 128 - 128]);
    let energy = |x: &[f32]| x.iter().map(|v| v * v).sum::<f32>();
    let difference: Vec<f32> = wet.iter().zip(&dry).map(|(a, b)| a - b).collect();
    assert!(
        energy(&difference[rate as usize / 2..]) > 0.0,
        "fill must add energy"
    );
    assert_eq!(
        envelope.inference_run_count(),
        0,
        "no ONNX engine in envelope mode"
    );
}

#[test]
fn silence_isolation_and_reset_are_deterministic() {
    let rate = 44_100;
    let mut processor = SoundExProcessor::new(config(2, rate)).unwrap();
    let silent = vec![0.0; 2 * 8192];
    assert!(processor
        .process_buffer(&silent)
        .unwrap()
        .iter()
        .all(|&v| v == 0.0));
    processor.reset();
    let input = lowpassed(20_000, 2, rate);
    let first = processor.process_buffer(&input).unwrap();
    assert!(
        first.iter().skip(1).step_by(2).all(|&v| v == 0.0),
        "silent right channel"
    );
    processor.reset();
    let second = processor.process_buffer(&input).unwrap();
    assert_eq!(first, second);
}

fn with_header_field(key: &str, value: serde_json::Value) -> Vec<u8> {
    let bytes = std::fs::read(fixture("envelope-probe.sxenv")).unwrap();
    let length = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    let mut header: serde_json::Value = serde_json::from_slice(&bytes[12..12 + length]).unwrap();
    header[key] = value;
    let blob = serde_json::to_vec(&header).unwrap();
    let mut out = bytes[..8].to_vec();
    out.extend_from_slice(&(blob.len() as u32).to_le_bytes());
    out.extend_from_slice(&blob);
    out.extend_from_slice(&bytes[12 + length..]);
    out
}

#[test]
fn fill_gate_is_optional_and_validated() {
    let plain = EnvelopeModel::load(&fixture("envelope-probe.sxenv"), 256, 128).unwrap();
    assert_eq!(plain.fill_gate_db(), None);
    let gated = EnvelopeModel::from_bytes(
        &with_header_field("fill_gate_db", serde_json::json!([0.0, 6.0])),
        256,
        128,
    )
    .unwrap();
    assert_eq!(gated.fill_gate_db(), Some((0.0, 6.0)));
    for bad in [
        serde_json::json!([6.0, 0.0]),
        serde_json::json!([0.0]),
        serde_json::json!("x"),
    ] {
        assert!(
            EnvelopeModel::from_bytes(&with_header_field("fill_gate_db", bad), 256, 128).is_err()
        );
    }
}

fn bounded_probe(period: u64) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "soundex-envelope-bounded-{period}-{}.sxenv",
        std::process::id()
    ));
    std::fs::write(
        &path,
        with_header_field("context_period_frames", serde_json::json!(period)),
    )
    .unwrap();
    path
}

#[test]
fn bounded_context_header_is_optional_and_validated() {
    let plain = EnvelopeModel::load(&fixture("envelope-probe.sxenv"), 256, 128).unwrap();
    assert_eq!(plain.context_period_frames(), None);
    let null = with_header_field("context_period_frames", serde_json::Value::Null);
    assert_eq!(
        EnvelopeModel::from_bytes(&null, 256, 128)
            .unwrap()
            .context_period_frames(),
        None
    );
    let bounded = with_header_field("context_period_frames", serde_json::json!(16));
    assert_eq!(
        EnvelopeModel::from_bytes(&bounded, 256, 128)
            .unwrap()
            .context_period_frames(),
        Some(16)
    );
    // Probe warmup is 4 hops: the period must be even and above twice the warmup.
    for bad in [
        serde_json::json!(15),
        serde_json::json!(8),
        serde_json::json!(0),
        serde_json::json!("256"),
    ] {
        assert!(EnvelopeModel::from_bytes(
            &with_header_field("context_period_frames", bad),
            256,
            128
        )
        .is_err());
    }
}

#[test]
fn bounded_context_weights_cover_supervised_ages_and_sum_to_one() {
    use soundex_core::envelope::{context_ages, context_weight};
    let (period, warmup) = (256u64, 32u64);
    for age in 0..warmup {
        assert_eq!(context_weight(age, period, warmup), 0.0);
    }
    assert_eq!(context_weight(period / 2, period, warmup), 1.0);
    for hop in 0..5 * period {
        let (a0, a1) = context_ages(hop, period);
        assert!(a0 < period && a1 < period);
        if hop < period / 2 {
            assert_eq!(a0, a1, "identical before the first stagger");
        } else {
            let total = context_weight(a0, period, warmup) + context_weight(a1, period, warmup);
            assert!((total - 1.0).abs() < 1e-6, "hop {hop}: {total}");
        }
    }
    assert_eq!(context_ages(period / 2, period), (period / 2, 0));
    assert_eq!(context_ages(period, period), (0, period / 2));
}

#[test]
fn bounded_stream_is_finite_dry_in_warmup_and_deterministic() {
    let rate = 48_000;
    let input = lowpassed(rate as usize, 2, rate);
    let mut bounded_config = config(2, rate);
    bounded_config.model_path = bounded_probe(16);
    let mut bounded = SoundExProcessor::new(bounded_config).unwrap();
    let mut streamed = SoundExProcessor::new(config(2, rate)).unwrap();
    let first = bounded.process_buffer(&input).unwrap();
    let plain = streamed.process_buffer(&input).unwrap();
    assert!(first.iter().all(|v| v.is_finite()));
    // Before the first stagger (8 hops) both instances equal the unbounded stream.
    assert_eq!(first[..2 * (8 * 128 - 128)], plain[..2 * (8 * 128 - 128)]);
    assert_ne!(
        first, plain,
        "bounded context must change later predictions"
    );
    bounded.reset();
    assert_eq!(bounded.process_buffer(&input).unwrap(), first);
}

#[test]
fn hole_fill_header_is_optional_and_validated() {
    let plain = EnvelopeModel::load(&fixture("envelope-probe.sxenv"), 256, 128).unwrap();
    assert_eq!(plain.hole_fill(), None);
    let good = serde_json::json!({"gate_db": [0.0, 6.0], "hole_db": 10.0, "seed": 122});
    let model = EnvelopeModel::from_bytes(&with_header_field("hole_fill", good), 256, 128).unwrap();
    let holes = model.hole_fill().unwrap();
    assert_eq!(
        (holes.gate_db, holes.hole_db, holes.seed),
        ((0.0, 6.0), 10.0, 122)
    );
    for bad in [
        serde_json::json!({"gate_db": [6.0, 0.0], "hole_db": 10.0, "seed": 1}),
        serde_json::json!({"gate_db": [0.0, 6.0], "hole_db": 0.0, "seed": 1}),
        serde_json::json!({"gate_db": [0.0, 6.0], "hole_db": 10.0}),
        serde_json::json!("on"),
    ] {
        assert!(EnvelopeModel::from_bytes(&with_header_field("hole_fill", bad), 256, 128).is_err());
    }
}
