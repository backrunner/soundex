//! Independent inference worker; gaps reset history and invalidate warmup output.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{atomic::Ordering, Arc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

#[cfg(feature = "diagnostic-worker")]
use super::trace;
use super::transport::{Control, Packet, WorkerQueues, CAPACITY};
use super::worker_wait::{apply_qos, Scheduling, Wait};
use crate::{Result, SoundExError, SoundExProcessor};

/// Sealed worker-side interface; never called from the audio callback.
pub(super) trait Processor: Send + 'static {
    fn warm_up_inference(&mut self) -> Result<u64>;
    fn reset(&mut self);
    fn state_history_warming(&self) -> bool;
    fn process_frame(&mut self, input: &[f32], output: &mut [f32]) -> Result<()>;
}

impl Processor for SoundExProcessor {
    fn warm_up_inference(&mut self) -> Result<u64> {
        SoundExProcessor::warm_up_inference(self)
    }
    fn reset(&mut self) {
        SoundExProcessor::reset(self);
    }
    fn state_history_warming(&self) -> bool {
        SoundExProcessor::state_history_warming(self)
    }
    fn process_frame(&mut self, input: &[f32], output: &mut [f32]) -> Result<()> {
        SoundExProcessor::process_frame(self, input, output).map(|_| ())
    }
}

pub(super) fn spawn<P: Processor>(
    mut processor: P,
    mut queues: WorkerQueues,
    control: Arc<Control>,
    samples: usize,
    sample_rate: u32,
    time_constraint: bool,
    warmup: bool,
) -> Result<JoinHandle<()>> {
    let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel(1);
    let startup_control = Arc::clone(&control);
    let worker = thread::Builder::new()
        .name("soundex-inference".into())
        .spawn(move || {
            let result = catch_unwind(AssertUnwindSafe(|| {
                control.qos_applied.store(apply_qos(), Ordering::Relaxed);
                if warmup {
                    let started = Instant::now();
                    let runs = processor.warm_up_inference()?;
                    control.warmup_runs.store(runs, Ordering::Relaxed);
                    control
                        .warmup_ns
                        .store(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                let scheduling = Scheduling::new(sample_rate, time_constraint);
                control
                    .realtime_applied
                    .store(scheduling.accepted(), Ordering::Relaxed);
                let period =
                    Duration::from_secs_f64(super::transport::HOP as f64 / sample_rate as f64);
                // Native RT preserves its quota; normal QoS uses bounded idle spin.
                let mut wait = Wait::new(period, !scheduling.accepted());
                let mut expected = Some(0);
                // Control-thread construction rendezvous, never an audio callback wait.
                let _ = ready_tx.send(());
                while !control.stop.load(Ordering::Acquire) {
                    let Ok(mut packet) = queues.input.pop() else {
                        if let Some(overshoot) = wait.idle() {
                            let elapsed = overshoot.as_nanos() as u64;
                            control.idle_sleep_overshoot.record(elapsed);
                            control
                                .max_idle_sleep_overshoot_ns
                                .fetch_max(elapsed, Ordering::Relaxed);
                            control.idle_sleeps.fetch_add(1, Ordering::Relaxed);
                        }
                        continue;
                    };
                    #[cfg(feature = "diagnostic-worker")]
                    if let Some(t) = &control.trace {
                        t.stamp(packet.sequence, trace::TAKEN);
                    }
                    // Bounded backlog: process the latest hop, not accumulated delay.
                    for _ in 1..CAPACITY {
                        if let Ok(newer) = queues.input.pop() {
                            #[cfg(feature = "diagnostic-worker")]
                            if let Some(t) = &control.trace {
                                t.set(packet.sequence, trace::WORKER_OUTCOME, 2);
                                t.stamp(packet.sequence, trace::PUBLICATION);
                                t.stamp(newer.sequence, trace::TAKEN);
                            }
                            control.discarded_inputs.fetch_add(1, Ordering::Relaxed);
                            packet = newer;
                        }
                    }
                    wait.submitted(packet.submitted_at);
                    if expired(packet.sequence, &control) {
                        #[cfg(feature = "diagnostic-worker")]
                        if let Some(t) = &control.trace {
                            t.set(packet.sequence, trace::WORKER_OUTCOME, 3);
                            t.stamp(packet.sequence, trace::PUBLICATION);
                        }
                        control.discarded_inputs.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    let started = Instant::now();
                    #[cfg(feature = "diagnostic-worker")]
                    if let Some(t) = &control.trace {
                        t.set(packet.sequence, trace::STARTED, t.offset(started));
                    }
                    if let Some(at) = packet.submitted_at {
                        let elapsed = started.saturating_duration_since(at).as_nanos() as u64;
                        control.queue_wait.record(elapsed);
                        control.last_queue_wait_ns.store(elapsed, Ordering::Relaxed);
                        control
                            .max_queue_wait_ns
                            .fetch_max(elapsed, Ordering::Relaxed);
                    }
                    let contiguous = expected == Some(packet.sequence);
                    if !contiguous {
                        processor.reset();
                    }
                    let state_warming = processor.state_history_warming();
                    #[cfg(feature = "diagnostic-worker")]
                    if let Some(t) = &control.trace {
                        t.set(
                            packet.sequence,
                            trace::HISTORY_RESET,
                            if contiguous { 2 } else { 1 },
                        );
                        t.set(
                            packet.sequence,
                            trace::HISTORY_WARMING,
                            if state_warming { 1 } else { 2 },
                        );
                    }
                    let mut output = Packet {
                        sequence: packet.sequence,
                        valid: contiguous && packet.sequence != 0,
                        ..Packet::default()
                    };
                    processor.process_frame(
                        &packet.samples[..samples],
                        &mut output.samples[..samples],
                    )?;
                    let finished = Instant::now();
                    let elapsed = finished.duration_since(started);
                    #[cfg(feature = "diagnostic-worker")]
                    if let Some(t) = &control.trace {
                        t.set(packet.sequence, trace::FINISHED, t.offset(finished));
                        t.set(
                            packet.sequence,
                            trace::PRESENTATION_AT_FINISH,
                            control.presentation_sequence.load(Ordering::Acquire),
                        );
                    }
                    let processing_ns = elapsed.as_nanos() as u64;
                    control.processing.record(processing_ns);
                    control.processed.fetch_add(1, Ordering::Relaxed);
                    if state_warming {
                        control.state_warmup.fetch_add(1, Ordering::Relaxed);
                    }
                    control
                        .last_processing_ns
                        .store(processing_ns, Ordering::Relaxed);
                    control
                        .max_processing_ns
                        .fetch_max(processing_ns, Ordering::Relaxed);
                    if elapsed >= period {
                        control.processing_overruns.fetch_add(1, Ordering::Relaxed);
                    }
                    expected = packet.sequence.checked_add(1);
                    // Full result queue means the audio thread has already moved on.
                    // Never wait for it, and never grow the queue.
                    let outcome = if expired(packet.sequence, &control) {
                        4
                    } else if queues.output.push(output).is_err() {
                        5
                    } else {
                        1
                    };
                    if outcome != 1 {
                        control.discarded_outputs.fetch_add(1, Ordering::Relaxed);
                    }
                    #[cfg(feature = "diagnostic-worker")]
                    if let Some(t) = &control.trace {
                        t.set(packet.sequence, trace::WORKER_OUTCOME, outcome);
                        t.stamp(packet.sequence, trace::PUBLICATION);
                    }
                }
                Ok::<(), SoundExError>(())
            }));
            if !matches!(result, Ok(Ok(()))) {
                control.failed.store(true, Ordering::Release);
            }
            // Failed initialization also releases the constructor and leaves dry fallback live.
            let _ = ready_tx.send(());
        })
        .map_err(|error| {
            SoundExError::ModelLoad(format!("cannot start inference worker: {error}"))
        })?;
    if warmup {
        if let Err(error) = ready_rx.recv_timeout(Duration::from_secs(10)) {
            startup_control.stop.store(true, Ordering::Release);
            return Err(SoundExError::ModelLoad(format!(
                "inference worker initialization did not complete: {error}"
            )));
        }
    }
    Ok(worker)
}

fn expired(sequence: u64, control: &Control) -> bool {
    sequence
        .checked_add(1)
        .is_none_or(|deadline| deadline <= control.presentation_sequence.load(Ordering::Acquire))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "ort-backend")]
    #[test]
    fn sequence_gap_clears_model_memory_and_counts_dry_state_warmup() {
        let mut config = crate::SoundExConfig::with_model(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures/stateful-probe.onnx"),
        );
        config.high_band_gain = crate::HighBandGain::Model;
        config.min_bandwidth_ratio = 1.0;
        let mut fresh = SoundExProcessor::new(config.clone()).unwrap();
        let processor = SoundExProcessor::new(config).unwrap();
        let (mut audio, worker_queues) = super::super::transport::queues();
        let control = Arc::clone(&audio.control);
        let handle = spawn(
            processor,
            worker_queues,
            Arc::clone(&control),
            128,
            44100,
            false,
            true,
        )
        .unwrap();
        // Observe one idle sleep before any input; it must not count as audio work.
        let deadline = Instant::now() + Duration::from_secs(5);
        while control.idle_sleeps.load(Ordering::Relaxed) == 0 {
            assert!(Instant::now() < deadline, "worker idle observation missing");
            thread::yield_now();
        }
        assert_eq!(control.processed.load(Ordering::Relaxed), 0);
        for index in 0..140 {
            let sequence = if index < 70 { index } else { index + 10 };
            let mut packet = Packet {
                sequence,
                ..Packet::default()
            };
            for (n, value) in packet.samples[..128].iter_mut().enumerate() {
                *value = 0.1 * ((index * 128 + n as u64) as f32 * 0.13).sin();
            }
            assert!(audio.input.push(packet).is_ok());
            let deadline = Instant::now() + Duration::from_secs(5);
            let result = loop {
                if let Ok(result) = audio.output.pop() {
                    break result;
                }
                assert!(Instant::now() < deadline, "worker did not respond");
                thread::yield_now();
            };
            if index >= 70 {
                let mut expected = [0.0; 128];
                fresh
                    .process_frame(&packet.samples[..128], &mut expected)
                    .unwrap();
                assert_eq!(result.samples[..128], expected);
                assert_eq!(result.valid, index != 70);
            }
        }
        control.stop.store(true, Ordering::Release);
        handle.join().unwrap();
        assert_eq!(control.state_warmup.load(Ordering::Relaxed), 128);
        assert!(control.idle_sleeps.load(Ordering::Relaxed) > 0);
        assert!(
            control.idle_sleep_overshoot.p99_upper_bound_ns()
                <= control.max_idle_sleep_overshoot_ns.load(Ordering::Relaxed)
        );
        assert!(!control.failed.load(Ordering::Relaxed));
    }

    #[test]
    fn deadline_is_presentation_hop_not_age_or_queue_length() {
        let control = Control::default();
        assert!(!expired(0, &control));
        control.presentation_sequence.store(2, Ordering::Release);
        assert!(expired(0, &control));
        assert!(expired(1, &control));
        assert!(!expired(2, &control));
        assert!(!expired(3, &control));
        assert!(expired(u64::MAX, &control));
    }
}
