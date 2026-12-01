//! Experimental end-to-end CPU replay; not the realtime callback/device adapter.
#[cfg(feature = "ort-backend")]
mod audio_io;
#[cfg(feature = "ort-backend")]
mod diagnostic_timing;

/// Diagnostic opt-in matching the worker's scheduling request. Always restore
/// priority before filesystem writes; accepting a request is not device evidence.
#[cfg(feature = "ort-backend")]
struct DiagnosticScheduling {
    #[cfg(target_os = "macos")]
    handle: Option<audio_thread_priority::RtPriorityHandle>,
}

#[cfg(feature = "ort-backend")]
impl DiagnosticScheduling {
    fn new(sample_rate: u32, requested: bool) -> Self {
        #[cfg(target_os = "macos")]
        {
            Self {
                handle: requested
                    .then(|| {
                        audio_thread_priority::promote_current_thread_to_real_time(128, sample_rate)
                            .ok()
                    })
                    .flatten(),
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (sample_rate, requested);
            Self {}
        }
    }

    fn accepted(&self) -> bool {
        #[cfg(target_os = "macos")]
        {
            self.handle.is_some()
        }
        #[cfg(not(target_os = "macos"))]
        {
            false
        }
    }
}

#[cfg(feature = "ort-backend")]
impl Drop for DiagnosticScheduling {
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        if let Some(handle) = self.handle.take() {
            let _ = audio_thread_priority::demote_current_thread_from_real_time(handle);
        }
    }
}

#[cfg(feature = "ort-backend")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use soundex_core::{
        diagnostics::{
            ablation::{ConditionAblation, FusionAblation},
            context_head::ContextHeadStream,
        },
        SoundExConfig,
    };
    use std::{
        path::Path,
        time::{Duration, Instant},
    };
    let args: Vec<_> = std::env::args().collect();
    if args.len() < 5 || args.len() > 7 {
        return Err("usage: soundex-context-replay MODEL INPUT.sxa OUTPUT.sxa REPORT.json [REPEATS] [trace|stages]".into());
    }
    let input = audio_io::read_audio(Path::new(&args[2]))?;
    let repeats: usize = args.get(5).map(|x| x.parse()).transpose()?.unwrap_or(1);
    let stages = args.get(6).map(String::as_str) == Some("stages");
    let trace = stages || args.get(6).map(String::as_str) == Some("trace");
    let thread_cpu_requested = std::env::var("SOUNDEX_DIAGNOSTIC_THREAD_CPU").as_deref() == Ok("1");
    let cpu_clock_calibration = if thread_cpu_requested {
        diagnostic_timing::calibrate()?
    } else {
        Vec::new()
    };
    let paced = std::env::var("SOUNDEX_DIAGNOSTIC_PACED").as_deref() == Ok("1");
    let qos_requested = std::env::var("SOUNDEX_DIAGNOSTIC_QOS").as_deref() == Ok("1");
    let time_constraint_requested =
        std::env::var("SOUNDEX_DIAGNOSTIC_TIME_CONSTRAINT").as_deref() == Ok("1");
    #[cfg(target_os = "macos")]
    let qos_applied =
        qos_requested && qos_threads::set_current_thread(qos_threads::Qos::High).is_ok();
    #[cfg(not(target_os = "macos"))]
    let qos_applied = false;
    if repeats == 0
        || (trace && (repeats != 1 || paced))
        || (time_constraint_requested && !paced)
        || input.frames == 0
        || !input.frames.is_multiple_of(128)
        || input.samples.iter().any(|x| !x.is_finite())
    {
        return Err("expected nonempty finite whole hops; traces require one repeat; time-constraint scheduling requires pacing".into());
    }
    let config = SoundExConfig::default()
        .sample_rate(input.sample_rate)
        .channels(input.channels);
    let load = Instant::now();
    let fusion: FusionAblation = std::env::var("SOUNDEX_DIAGNOSTIC_FUSION")
        .unwrap_or_else(|_| "current".into())
        .parse()?;
    let condition: ConditionAblation = std::env::var("SOUNDEX_DIAGNOSTIC_CONDITION")
        .unwrap_or_else(|_| "native".into())
        .parse()?;
    let mut stream =
        ContextHeadStream::with_ablation(Path::new(&args[1]), config, fusion, condition)?;
    if let Some(path) = std::env::var_os("SOUNDEX_DIAGNOSTIC_PAIR_PLAN") {
        if repeats != 1 || paced {
            return Err("pair plans require one unpaced offline replay".into());
        }
        stream.load_pair_probe(Path::new(&path), input.frames / 128)?;
    }
    let load_ms = load.elapsed().as_secs_f64() * 1000.0;
    let width = input.channels as usize * 128;
    let mut output = vec![0.0; input.samples.len()];
    let hops = input.frames as usize / 128 * repeats;
    let mut times = Vec::with_capacity(hops);
    let mut cpu_timings = Vec::with_capacity(if thread_cpu_requested { hops } else { 0 });
    let mut wake_lateness_ms = Vec::with_capacity(if paced { hops } else { 0 });
    let mut traces = Vec::new();
    let mut active_hops = 0;
    let period = Duration::from_secs_f64(128.0 / input.sample_rate as f64);
    let mut paced_finish_lateness_ms = Vec::with_capacity(if paced { hops } else { 0 });
    let scheduling = DiagnosticScheduling::new(input.sample_rate, time_constraint_requested);
    let time_constraint_applied = scheduling.accepted();
    let started = Instant::now();
    // Repeats preserve context/state; the loop seam is a diagnostic stimulus,
    // never presented as a natural song or a listening-quality measurement.
    for _ in 0..repeats {
        for (pcm, out) in input
            .samples
            .chunks_exact(width)
            .zip(output.chunks_exact_mut(width))
        {
            if paced {
                let arrival = started + period.mul_f64(times.len() as f64);
                if let Some(wait) = arrival.checked_duration_since(Instant::now()) {
                    std::thread::sleep(wait);
                }
            }
            if paced {
                let arrival = started + period.mul_f64(times.len() as f64);
                wake_lateness_ms.push(
                    Instant::now()
                        .saturating_duration_since(arrival)
                        .as_secs_f64()
                        * 1000.0,
                );
            }
            let cpu_sample = thread_cpu_requested
                .then(diagnostic_timing::Sample::start)
                .transpose()?;
            times.push(stream.step(pcm, out)?);
            if let Some(sample) = cpu_sample {
                cpu_timings.push(sample.finish()?);
            }
            active_hops += usize::from(stream.enhancing());
            if paced {
                let deadline = started + period.mul_f64(times.len() as f64);
                paced_finish_lateness_ms.push(
                    Instant::now()
                        .saturating_duration_since(deadline)
                        .as_secs_f64()
                        * 1000.0,
                );
            }
            if trace {
                traces.push(if stages {
                    stream.trace_stages()?
                } else {
                    stream.trace()
                });
            }
        }
    }
    let wall_seconds = started.elapsed().as_secs_f64();
    drop(scheduling);
    let mut report = serde_json::json!({
        "schema_version": 2, "scope": "experimental Rust frontend + CPU ORT + production DSP by default, with explicit optional diagnostic ablations; optional paced scheduling diagnostic; no realtime callback/transport/device qualification",
        "fusion_ablation": fusion.as_str(), "condition_ablation": condition.as_str(),
        "sample_rate": input.sample_rate, "channels": input.channels,
        "hop_samples": 128, "lookahead_samples": 0, "dsp_delay_samples": 128,
        "realtime_fixed_buffer_samples": 256, "warmup_hops": 80,
        "timing_columns": ["frontend_ms", "ort_ms", "dsp_ms", "total_ms"],
        "load_ms": load_ms, "wall_seconds": wall_seconds, "repeats": repeats,
        "paced": paced, "qos_requested": qos_requested, "qos_applied": qos_applied,
        "time_constraint_requested": time_constraint_requested,
        "time_constraint_applied": time_constraint_applied,
        "paced_finish_lateness_ms": paced_finish_lateness_ms,
        "thread_cpu_requested": thread_cpu_requested,
        "cpu_timing_columns": ["enclosing_wall_ms", "thread_cpu_ms", "wall_minus_thread_cpu_ms"],
        "cpu_timings": cpu_timings, "cpu_clock_calibration": cpu_clock_calibration,
        "wake_lateness_ms": wake_lateness_ms,
        "wake_lateness_scope": "all paced hops, independent of CPU probe; start delay versus scheduled arrival includes previous-hop backlog, sleep overshoot and loop overhead; no overhead subtraction or scheduler cause claim",
        "cpu_clock_scope": "calling thread only; wall-minus-CPU includes blocking, descheduling and probe/resolution error; no overhead subtraction; no scheduler cause claim",
        "timings": times, "traces": traces, "output_is_last_repeat": true,
        "finite": output.iter().all(|x| x.is_finite()),
        "active_hops": active_hops, "inference_hops": times.len(),
        "output_peak": output.iter().fold(0.0_f32, |a,x| a.max(x.abs()))
    });
    if let Some(rows) = stream.pair_observations() {
        report["pre_edit_pairs"] = serde_json::to_value(rows)?;
    }
    std::fs::write(&args[4], serde_json::to_vec(&report)?)?;
    audio_io::write_audio(
        Path::new(&args[3]),
        &audio_io::BinaryAudio {
            samples: output,
            ..input
        },
    )?;
    Ok(())
}

#[cfg(not(feature = "ort-backend"))]
fn main() {
    eprintln!("requires ort-backend");
    std::process::exit(1);
}
