#![cfg(feature = "ort-backend")]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    path::PathBuf,
};

use soundex_core::{EnhancementMode, RealtimeProcessor, SoundExConfig, SoundExProcessor};

struct CountingAllocator;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL_ALLOCATOR: CountingAllocator = CountingAllocator;

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_allocation();
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_allocation();
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_allocation();
        unsafe { System.realloc(pointer, layout, new_size) }
    }
}

fn record_allocation() {
    let tracking = TRACKING.try_with(Cell::get).unwrap_or(false);
    if tracking {
        let _ = ALLOCATIONS.try_with(|count| count.set(count.get() + 1));
    }
}

fn count_allocations<T>(operation: impl FnOnce() -> T) -> (T, usize) {
    ALLOCATIONS.with(|count| count.set(0));
    TRACKING.with(|tracking| tracking.set(true));
    let result = operation();
    TRACKING.with(|tracking| tracking.set(false));
    let allocations = ALLOCATIONS.with(Cell::get);
    (result, allocations)
}

fn model_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures")
        .join(name)
}

fn stereo_tone(length: usize) -> Vec<f32> {
    (0..length)
        .flat_map(|sample| {
            let time = sample as f32 / 44_100.0;
            let left = 0.5 * (2.0 * std::f32::consts::PI * 440.0 * time).sin();
            let right = 0.5 * (2.0 * std::f32::consts::PI * 880.0 * time).sin();
            [left, right]
        })
        .collect()
}

fn processor(enhance: bool, name: &str, fft_size: usize, hop_size: usize) -> SoundExProcessor {
    let mut config = SoundExConfig::with_model(model_path(name))
        .fft_size(fft_size)
        .hop_size(hop_size)
        .channels(2);
    if name == "stateful-probe.onnx" {
        config.high_band_gain = soundex_core::HighBandGain::Model;
    }
    config.min_bandwidth_ratio = if enhance { 1.0 } else { 0.0 };
    SoundExProcessor::new(config).unwrap()
}

#[test]
fn warmed_process_frame_has_no_rust_heap_allocations() {
    for (name, fft_size, hop_size) in [
        ("identity.onnx", 1024, 512),
        ("low-latency-identity.onnx", 256, 128),
        ("temporal-probe.onnx", 256, 128),
        ("stateful-probe.onnx", 256, 128),
    ] {
        let input = stereo_tone(hop_size);
        let mut output = vec![0.0; input.len()];
        for enhance in [true, false] {
            let mut processor = processor(enhance, name, fft_size, hop_size);
            for _ in 0..72 {
                processor.process_frame(&input, &mut output).unwrap();
            }
            // Rust allocator only; ORT C/C++ allocations require the RSS stress run.
            let (result, allocations) =
                count_allocations(|| processor.process_frame(&input, &mut output));
            result.unwrap();
            assert_eq!(allocations, 0, "{fft_size}/{hop_size} enhance={enhance}");
        }
    }
}

#[test]
fn realtime_callback_allocates_nothing_including_startup_and_saturated_fallback() {
    for name in [
        "low-latency-identity.onnx",
        "temporal-probe.onnx",
        "stateful-probe.onnx",
    ] {
        for mode in [
            EnhancementMode::Neural,
            EnhancementMode::Spectral,
            EnhancementMode::Hybrid,
        ] {
            let mut config = SoundExConfig::with_model(model_path(name))
                .channels(2)
                .enhancement_mode(mode);
            if name == "stateful-probe.onnx" {
                config.high_band_gain = soundex_core::HighBandGain::Model;
            }
            let mut processor = RealtimeProcessor::new(config).unwrap();
            let mut output = [0.0; 256];
            let mut input = [0.125; 256];
            input[9] = f32::NAN;
            input[12] = f32::INFINITY;
            let (result, allocations) = count_allocations(|| {
                for _ in 0..1000 {
                    processor.process(&input, &mut output)?;
                }
                Ok::<_, soundex_core::SoundExError>(())
            });
            result.unwrap();
            assert_eq!(allocations, 0, "{mode:?}");
            assert!(output.iter().all(|sample| sample.is_finite()));
            processor.shutdown();
        }
    }
}

#[test]
fn extension_paths_allocate_nothing_in_fixed_hop_processing() {
    for mode in [EnhancementMode::Spectral, EnhancementMode::Hybrid] {
        let mut config = SoundExConfig::with_model(model_path("low-latency-identity.onnx"))
            .channels(2)
            .enhancement_mode(mode);
        config.min_bandwidth_ratio = 1.0;
        let mut processor = SoundExProcessor::new(config).unwrap();
        let input = stereo_tone(128);
        let mut output = [0.0; 256];
        for _ in 0..4 {
            processor.process_frame(&input, &mut output).unwrap();
        }
        let (result, allocations) =
            count_allocations(|| processor.process_frame(&input, &mut output));
        result.unwrap();
        assert_eq!(allocations, 0, "{mode:?}");
    }
}

#[test]
fn phase_policies_allocate_nothing_in_active_worker_hops() {
    use soundex_core::PhasePolicy;
    for policy in [PhasePolicy::Observed, PhasePolicy::SurvivingPower] {
        let mut config =
            SoundExConfig::with_model(model_path("low-latency-identity.onnx")).channels(2);
        config.phase_policy = policy;
        config.min_bandwidth_ratio = 1.0;
        let mut processor = SoundExProcessor::new(config).unwrap();
        let input = stereo_tone(128);
        let mut output = [0.0; 256];
        for _ in 0..72 {
            processor.process_frame(&input, &mut output).unwrap();
        }
        let previous_runs = processor.inference_run_count();
        let (result, allocations) =
            count_allocations(|| processor.process_frame(&input, &mut output));
        result.unwrap();
        assert_eq!(processor.inference_run_count(), previous_runs + 1);
        assert_eq!(allocations, 0, "{policy:?}");
    }
}

#[test]
fn smooth_protection_allocates_nothing_in_worker_or_callback() {
    let mut config = SoundExConfig::with_model(model_path("low-latency-identity.onnx")).channels(2);
    config.limiter_mode = soundex_core::LimiterMode::SmoothKnee;
    let mut worker = SoundExProcessor::new(config.clone()).unwrap();
    let mut realtime = RealtimeProcessor::new(config).unwrap();
    let mut input = [0.93; 256];
    input[1] = -1.2;
    let mut output = [0.0; 256];
    for _ in 0..72 {
        worker.process_frame(&input, &mut output).unwrap();
    }
    let (result, allocations) = count_allocations(|| worker.process_frame(&input, &mut output));
    result.unwrap();
    assert_eq!(allocations, 0);
    let (result, allocations) = count_allocations(|| {
        for _ in 0..1000 {
            realtime.process(&input, &mut output)?;
        }
        Ok::<_, soundex_core::SoundExError>(())
    });
    result.unwrap();
    assert_eq!(allocations, 0);
    assert!(output.iter().all(|s| s.is_finite() && s.abs() <= 0.95));
    realtime.shutdown();
}

#[cfg(feature = "diagnostic-worker")]
#[test]
fn bounded_worker_trace_never_allocates_or_grows_in_callback() {
    let (mut processor, _) = soundex_core::diagnostics::realtime_context_head_traced(
        &model_path("context-worker-probe.onnx"),
        SoundExConfig::default().channels(2),
        8,
    )
    .unwrap();
    let mut output = [0.0; 256];
    let input = [0.125; 256];
    let (result, allocations) = count_allocations(|| {
        for _ in 0..1000 {
            processor.process(&input, &mut output)?;
        }
        Ok::<_, soundex_core::SoundExError>(())
    });
    result.unwrap();
    assert_eq!(allocations, 0);
    assert!(output.iter().all(|s| s.is_finite()));
    let (_, _, trace) = processor.shutdown_with_trace();
    assert_eq!(trace["events"].as_array().unwrap().len(), 8);
    assert!(trace["ignored_writes"].as_u64().unwrap() > 0);
}

#[test]
fn envelope_mode_allocates_nothing_in_worker_or_realtime_callback() {
    let path = model_path("envelope-probe.sxenv");
    let mut config = SoundExConfig::with_model(path)
        .channels(2)
        .enhancement_mode(EnhancementMode::Envelope);
    config.min_bandwidth_ratio = 1.0; // Keep the fill active after warmup.
    let mut processor = SoundExProcessor::new(config.clone()).unwrap();
    let input = stereo_tone(128);
    let mut output = [0.0; 256];
    for _ in 0..8 {
        processor.process_frame(&input, &mut output).unwrap();
    }
    let (result, allocations) = count_allocations(|| processor.process_frame(&input, &mut output));
    result.unwrap();
    assert_eq!(allocations, 0, "envelope worker hop");
    let mut realtime = RealtimeProcessor::new(config).unwrap();
    let (result, allocations) = count_allocations(|| {
        for _ in 0..1000 {
            realtime.process(&input, &mut output)?;
        }
        Ok::<_, soundex_core::SoundExError>(())
    });
    result.unwrap();
    assert_eq!(allocations, 0, "envelope realtime callback");
    assert!(output.iter().all(|sample| sample.is_finite()));
    realtime.shutdown();
}

#[test]
fn bounded_envelope_context_allocates_nothing_in_worker_hops() {
    let bytes = std::fs::read(model_path("envelope-probe.sxenv")).unwrap();
    let length = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    let mut header: serde_json::Value = serde_json::from_slice(&bytes[12..12 + length]).unwrap();
    header["context_period_frames"] = serde_json::json!(16);
    let blob = serde_json::to_vec(&header).unwrap();
    let mut artifact = bytes[..8].to_vec();
    artifact.extend_from_slice(&(blob.len() as u32).to_le_bytes());
    artifact.extend_from_slice(&blob);
    artifact.extend_from_slice(&bytes[12 + length..]);
    let path = std::env::temp_dir().join(format!(
        "soundex-alloc-bounded-{}.sxenv",
        std::process::id()
    ));
    std::fs::write(&path, artifact).unwrap();
    let mut config = SoundExConfig::with_model(path)
        .channels(2)
        .enhancement_mode(EnhancementMode::Envelope);
    config.min_bandwidth_ratio = 1.0;
    let mut processor = SoundExProcessor::new(config).unwrap();
    let input = stereo_tone(128);
    let mut output = [0.0; 256];
    for _ in 0..8 {
        processor.process_frame(&input, &mut output).unwrap();
    }
    // Cover restarts of both instances and the crossfade (period 16).
    let (result, allocations) = count_allocations(|| {
        for _ in 0..64 {
            processor.process_frame(&input, &mut output)?;
        }
        Ok::<_, soundex_core::SoundExError>(())
    });
    result.unwrap();
    assert_eq!(allocations, 0, "bounded envelope worker hops");
    assert!(output.iter().all(|sample| sample.is_finite()));
}
