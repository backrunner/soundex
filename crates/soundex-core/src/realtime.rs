//! Nonblocking real-time output with fixed delay and an independent model worker.
//!
//! Create and destroy this object outside the audio callback. Call `process`
//! with matching interleaved input/output blocks; every valid call writes the
//! entire output. Model lateness/failure causes an aligned dry fallback, never
//! a wait, output-length change, or permanent callback error.

use std::sync::{atomic::Ordering, Arc};
use std::thread::JoinHandle;

use crate::{Result, SoundExConfig, SoundExError, SoundExProcessor};

#[cfg(feature = "diagnostic-worker")]
mod diagnostic;
mod latency;
mod safety;
mod state;
#[cfg(feature = "diagnostic-worker")]
mod trace;
mod transport;
mod worker;
mod worker_wait;

use state::AudioState;
use transport::{AudioQueues, Control, HOP};

/// Cumulative callback health counters. Startup padding is excluded from misses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RealtimeStats {
    /// Output sample frames (one sample per channel), including startup padding.
    pub output_frames: u64,
    /// Valid, on-time worker hops accepted by the callback.
    pub accepted_hops: u64,
    /// Hops that missed their fixed presentation deadline; output still proceeds.
    pub deadline_misses: u64,
    /// Longest missed-deadline sequence, excluding startup padding.
    pub max_consecutive_deadline_misses: u64,
    /// Input hops dropped because the bounded worker queue was full.
    pub queue_overflows: u64,
    /// Results discarded because their timestamp was already obsolete.
    pub stale_results: u64,
    /// Invalid source samples replaced by a decaying held sample.
    pub invalid_samples: u64,
    /// Non-finite or excessive worker output rejected before mixing.
    pub rejected_results: u64,
    /// Worker exited after a processing error or panic; dry output remains live.
    pub worker_failed: bool,
}

/// Worker scheduling diagnostics, read outside the audio callback.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RealtimeWorkerStats {
    /// Input hops processed, including DSP history warmup and late predictions.
    pub processed_hops: u64,
    /// Processed hops suppressed for explicit-state history, including gap recovery.
    /// These can be accepted on time while carrying dry audio; not a deadline miss.
    pub state_history_warmup_hops: u64,
    /// Inference-only initialization runs; excluded from input-hop timing/counters.
    pub warmup_runs: u64,
    /// Initialization inference wall time on the worker before real-time promotion.
    pub warmup_ns: u64,
    /// Obsolete input hops skipped without spending inference time.
    pub discarded_input_hops: u64,
    /// Late predictions or predictions dropped from a full result queue.
    pub discarded_output_hops: u64,
    /// Most recent submission-to-worker-start wall time, in nanoseconds.
    pub last_queue_wait_ns: u64,
    /// Most recent worker processing wall time, in nanoseconds.
    pub last_processing_ns: u64,
    /// Maximum submission-to-worker-start wall time, in nanoseconds.
    pub max_queue_wait_ns: u64,
    /// Maximum worker processing wall time, in nanoseconds.
    pub max_processing_ns: u64,
    /// All worker idle sleeps, including periods without pending audio input.
    pub idle_sleeps: u64,
    /// Excess wall time around idle sleep versus requested duration. Includes
    /// clock/call overhead; not a per-hop queue wait or a scheduler-cause diagnosis.
    pub max_idle_sleep_overshoot_ns: u64,
    /// Approximate idle-sleep overshoot p99 upper bound, with 25us resolution.
    pub idle_sleep_overshoot_p99_upper_bound_ns: u64,
    /// Approximate queue-wait p99 upper bound, with 25us histogram resolution.
    pub queue_wait_p99_upper_bound_ns: u64,
    /// Approximate processing p99 upper bound, with 25us histogram resolution.
    pub processing_p99_upper_bound_ns: u64,
    /// Processing calls exceeding one hop period (not presentation misses).
    pub processing_period_overruns: u64,
    /// macOS accepted the worker's USER_INITIATED QoS request.
    pub macos_qos_applied: bool,
    /// macOS accepted the worker's audio time-constraint request at startup.
    /// The OS may subsequently demote the thread; this is not a live query.
    pub macos_realtime_request_accepted: bool,
}

/// Audio callback adapter for 256-point FFT / 128-sample hop models.
///
/// Its fixed delay is 256 samples per channel: 128 STFT + 128 worker handoff.
/// Valid callback calls allocate no memory, lock no mutex, and never invoke ORT.
/// Arbitrary block sizes are supported without an extra conversion buffer.
pub struct RealtimeProcessor {
    state: AudioState,
    queues: AudioQueues,
    control: Arc<Control>,
    worker: Option<JoinHandle<()>>,
}

impl RealtimeProcessor {
    /// Load and validate the model, prewarm inference and await worker initialization.
    /// All startup waits and allocations occur on this construction thread, outside callbacks.
    ///
    /// Returns an error for incompatible FFT/hop/sample rates, model failures,
    /// invalid configurations, or inability to create the worker thread.
    pub fn new(config: SoundExConfig) -> Result<Self> {
        if config.fft_size != 256
            || config.hop_size != HOP
            || !matches!(config.sample_rate, 44100 | 48000)
        {
            return Err(SoundExError::InvalidInput(
                "real-time adapter requires FFT256/hop128 at 44100 or 48000 Hz".into(),
            ));
        }
        let processor = SoundExProcessor::new(config.clone())?;
        Self::from_worker(config, processor)
    }

    fn from_worker<P: worker::Processor>(config: SoundExConfig, processor: P) -> Result<Self> {
        let (queues, worker_queues) = transport::queues();
        Self::from_transport(config, processor, queues, worker_queues)
    }

    fn from_transport<P: worker::Processor>(
        config: SoundExConfig,
        processor: P,
        queues: AudioQueues,
        worker_queues: transport::WorkerQueues,
    ) -> Result<Self> {
        let control = Arc::clone(&queues.control);
        let worker = worker::spawn(
            processor,
            worker_queues,
            Arc::clone(&control),
            HOP * config.channels as usize,
            config.sample_rate,
            config.worker_time_constraint,
            config.realtime_warmup,
        )?;
        Ok(Self {
            state: AudioState::new(
                config.channels as usize,
                config.limiter_ceiling,
                config.limiter_mode,
            ),
            queues,
            control,
            worker: Some(worker),
        })
    }

    /// Process matching interleaved blocks without waiting for enhancement.
    ///
    /// Non-finite source samples are sanitized; model failures and missed
    /// deadlines remain successful calls. Only caller shape errors return an
    /// error (and clear output). No buffering delay depends on worker speed.
    pub fn process(&mut self, input: &[f32], output: &mut [f32]) -> Result<RealtimeStats> {
        if input.len() != output.len() || !input.len().is_multiple_of(self.state.channels) {
            output.fill(0.0);
            return Err(SoundExError::InvalidInput(
                "real-time input/output lengths must match and contain complete channel frames"
                    .into(),
            ));
        }
        self.state.process(input, output, &mut self.queues);
        Ok(self.stats())
    }

    /// Fixed added delay in samples per channel, including worker handoff.
    pub fn latency_samples_per_channel(&self) -> usize {
        2 * HOP
    }

    /// Read callback counters and worker failure status without locking.
    pub fn stats(&self) -> RealtimeStats {
        RealtimeStats {
            worker_failed: self.control.failed.load(Ordering::Acquire),
            ..self.state.stats
        }
    }

    /// Read worker counters without locking. Not needed by the audio callback.
    /// Concurrent updates may produce a snapshot from slightly different instants.
    pub fn worker_stats(&self) -> RealtimeWorkerStats {
        RealtimeWorkerStats {
            processed_hops: self.control.processed.load(Ordering::Relaxed),
            state_history_warmup_hops: self.control.state_warmup.load(Ordering::Relaxed),
            warmup_runs: self.control.warmup_runs.load(Ordering::Relaxed),
            warmup_ns: self.control.warmup_ns.load(Ordering::Relaxed),
            discarded_input_hops: self.control.discarded_inputs.load(Ordering::Relaxed),
            discarded_output_hops: self.control.discarded_outputs.load(Ordering::Relaxed),
            last_queue_wait_ns: self.control.last_queue_wait_ns.load(Ordering::Relaxed),
            last_processing_ns: self.control.last_processing_ns.load(Ordering::Relaxed),
            max_queue_wait_ns: self.control.max_queue_wait_ns.load(Ordering::Relaxed),
            max_processing_ns: self.control.max_processing_ns.load(Ordering::Relaxed),
            idle_sleeps: self.control.idle_sleeps.load(Ordering::Relaxed),
            max_idle_sleep_overshoot_ns: self
                .control
                .max_idle_sleep_overshoot_ns
                .load(Ordering::Relaxed),
            idle_sleep_overshoot_p99_upper_bound_ns: self
                .control
                .idle_sleep_overshoot
                .p99_upper_bound_ns(),
            queue_wait_p99_upper_bound_ns: self.control.queue_wait.p99_upper_bound_ns(),
            processing_p99_upper_bound_ns: self.control.processing.p99_upper_bound_ns(),
            processing_period_overruns: self.control.processing_overruns.load(Ordering::Relaxed),
            macos_qos_applied: self.control.qos_applied.load(Ordering::Relaxed),
            macos_realtime_request_accepted: self.control.realtime_applied.load(Ordering::Relaxed),
        }
    }

    /// Stop and join the worker on a control thread, never in an audio callback.
    /// An active inference finishes before shutdown returns.
    pub fn shutdown(mut self) {
        self.stop_worker();
    }

    /// Join on the control thread and return final, no-longer-changing counters.
    /// This opt-in diagnostic includes the final in-flight processing call.
    #[cfg(feature = "diagnostic-worker")]
    pub fn shutdown_with_stats(mut self) -> (RealtimeStats, RealtimeWorkerStats) {
        self.stop_worker();
        (self.stats(), self.worker_stats())
    }

    /// Join before allocating/serializing opt-in trace events on the control thread.
    #[cfg(feature = "diagnostic-worker")]
    pub fn shutdown_with_trace(
        mut self,
    ) -> (RealtimeStats, RealtimeWorkerStats, serde_json::Value) {
        self.stop_worker();
        let trace = self
            .control
            .trace
            .as_ref()
            .map(|t| t.snapshot())
            .unwrap_or(serde_json::Value::Null);
        (self.stats(), self.worker_stats(), trace)
    }

    fn stop_worker(&mut self) {
        self.control.stop.store(true, Ordering::Release);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

impl Drop for RealtimeProcessor {
    fn drop(&mut self) {
        self.control.stop.store(true, Ordering::Release);
        // Detach: normal Drop never waits for a slow or hung inference. Explicit
        // shutdown is available to control-thread owners that need to join.
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod stress_tests;
