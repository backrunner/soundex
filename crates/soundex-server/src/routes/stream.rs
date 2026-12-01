//! Real-time WebSocket streamer driving `soundex_core::RealtimeProcessor` on a paced hop thread.

use std::collections::VecDeque;
use std::sync::{
    atomic::{AtomicBool, AtomicUsize, Ordering},
    Arc, Mutex,
};
use std::time::{Duration, Instant};

use axum::{
    extract::{
        ws::{Message, WebSocket, WebSocketUpgrade},
        State,
    },
    response::Response,
};
use serde::{Deserialize, Serialize};
use soundex_core::{realtime_policy, RealtimeProcessor};
use tokio::sync::mpsc;

use crate::analysis::LiveTelemetryAnalyzer;
use crate::presets;
use crate::state::{AppState, LoadedTrack};

const STREAM_MAGIC: u32 = 0x5358_4850; // "SXHP"
const HOP_FRAMES: usize = 128;

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ClientCommand {
    Start {
        track_id: String,
        #[serde(default)]
        preset_id: Option<String>,
        #[serde(default = "default_true")]
        loop_playback: bool,
    },
    Pause,
    Resume,
    Seek {
        frame: usize,
    },
    SetPreset {
        preset_id: String,
    },
    Stop,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Serialize)]
struct TelemetryEvent {
    #[serde(rename = "type")]
    kind: &'static str,
    track_id: String,
    preset_id: String,
    sample_rate: u32,
    channels: u16,
    frame_position: usize,
    total_frames: usize,
    paused: bool,
    loop_playback: bool,
    hop_period_ms: f64,
    fixed_buffer_ms: f64,
    worker_last_ms: f64,
    worker_p99_ms: f64,
    worker_max_ms: f64,
    queue_wait_last_us: f64,
    callback_last_us: f64,
    callback_p99_us: f64,
    callback_max_us: f64,
    accepted_hops: u64,
    deadline_misses: u64,
    overrun_hops: u64,
    worker_failed: bool,
    using_passthrough: bool,
    added_latency_ms: f64,
    latency_target_met: bool,
    latency_limit_met: bool,
    callback_budget_met: bool,
    enhancement_availability_met: bool,
    experimental_compute_ok: bool,
    dry_spectrum_db: Vec<f32>,
    wet_spectrum_db: Vec<f32>,
    detected_cutoff_hz: f32,
    dry_side_mid_db: Option<f32>,
    wet_side_mid_db: Option<f32>,
}

#[derive(Debug, Serialize)]
struct ErrorEvent {
    #[serde(rename = "type")]
    kind: &'static str,
    message: String,
}

#[derive(Debug, Serialize)]
struct StateEvent {
    #[serde(rename = "type")]
    kind: &'static str,
    track_id: String,
    preset_id: String,
    sample_rate: u32,
    channels: u16,
    total_frames: usize,
}

enum OutboundMsg {
    Binary(Vec<u8>),
    Text(String),
}

struct StreamShared {
    paused: AtomicBool,
    loop_playback: AtomicBool,
    stop: AtomicBool,
    seek_requested: AtomicBool,
    seek_frame: AtomicUsize,
    pending_preset: Mutex<Option<String>>,
}

pub async fn ws_handler(State(state): State<Arc<AppState>>, ws: WebSocketUpgrade) -> Response {
    ws.on_upgrade(move |socket| handle_socket(state, socket))
}

async fn handle_socket(state: Arc<AppState>, mut socket: WebSocket) {
    let mut active_control: Option<Arc<StreamShared>> = None;
    let mut active_worker: Option<std::thread::JoinHandle<()>> = None;
    let (out_tx, mut out_rx) = mpsc::channel::<OutboundMsg>(256);

    loop {
        tokio::select! {
            maybe_out = out_rx.recv() => {
                let Some(msg) = maybe_out else {
                    break;
                };
                let ws_msg = match msg {
                    OutboundMsg::Binary(b) => Message::Binary(b.into()),
                    OutboundMsg::Text(t) => Message::Text(t.into()),
                };
                if socket.send(ws_msg).await.is_err() {
                    break;
                }
            }
            maybe_in = socket.recv() => {
                match maybe_in {
                    Some(Ok(Message::Text(text))) => {
                        match serde_json::from_str::<ClientCommand>(&text) {
                            Ok(ClientCommand::Start { track_id, preset_id, loop_playback }) => {
                                stop_active(&mut active_control, &mut active_worker);
                                let Some(track) = state.get_track(&track_id) else {
                                    send_error(&out_tx, format!("Unknown track_id: {track_id}"));
                                    continue;
                                };
                                let resolved_preset = preset_id
                                    .unwrap_or_else(|| presets::default_preset_id(&state.repo_root));
                                match spawn_stream_worker(
                                    Arc::clone(&state),
                                    track,
                                    resolved_preset,
                                    loop_playback,
                                    out_tx.clone(),
                                ) {
                                    Ok((ctrl, handle)) => {
                                        active_control = Some(ctrl);
                                        active_worker = Some(handle);
                                    }
                                    Err(err) => {
                                        send_error(&out_tx, err);
                                    }
                                }
                            }
                            Ok(ClientCommand::Pause) => {
                                if let Some(ctrl) = &active_control {
                                    ctrl.paused.store(true, Ordering::Relaxed);
                                }
                            }
                            Ok(ClientCommand::Resume) => {
                                if let Some(ctrl) = &active_control {
                                    ctrl.paused.store(false, Ordering::Relaxed);
                                }
                            }
                            Ok(ClientCommand::Seek { frame }) => {
                                if let Some(ctrl) = &active_control {
                                    ctrl.seek_frame.store(frame, Ordering::Relaxed);
                                    ctrl.seek_requested.store(true, Ordering::Release);
                                }
                            }
                            Ok(ClientCommand::SetPreset { preset_id }) => {
                                if let Some(ctrl) = &active_control {
                                    if let Ok(mut guard) = ctrl.pending_preset.lock() {
                                        *guard = Some(preset_id);
                                    }
                                }
                            }
                            Ok(ClientCommand::Stop) => {
                                stop_active(&mut active_control, &mut active_worker);
                            }
                            Err(err) => {
                                send_error(&out_tx, format!("Invalid command payload: {err}"));
                            }
                        }
                    }
                    Some(Ok(Message::Close(_))) | None => {
                        break;
                    }
                    Some(Ok(_)) => {}
                    Some(Err(_)) => break,
                }
            }
        }
    }

    stop_active(&mut active_control, &mut active_worker);
}

fn send_error(tx: &mpsc::Sender<OutboundMsg>, message: String) {
    if let Ok(json) = serde_json::to_string(&ErrorEvent {
        kind: "error",
        message,
    }) {
        let _ = tx.try_send(OutboundMsg::Text(json));
    }
}

fn stop_active(
    ctrl: &mut Option<Arc<StreamShared>>,
    worker: &mut Option<std::thread::JoinHandle<()>>,
) {
    if let Some(c) = ctrl.take() {
        c.stop.store(true, Ordering::Release);
    }
    if let Some(h) = worker.take() {
        let _ = h.join();
    }
}

fn spawn_stream_worker(
    state: Arc<AppState>,
    track: Arc<LoadedTrack>,
    preset_id: String,
    loop_playback: bool,
    tx: mpsc::Sender<OutboundMsg>,
) -> Result<(Arc<StreamShared>, std::thread::JoinHandle<()>), String> {
    let (config, _) = presets::build_config(
        &state.repo_root,
        &preset_id,
        track.sample_rate,
        track.channels,
    )
    .map_err(|e| format!("{e:?}"))?;
    let realtime = RealtimeProcessor::new(config).map_err(|e| e.to_string())?;

    let shared = Arc::new(StreamShared {
        paused: AtomicBool::new(false),
        loop_playback: AtomicBool::new(loop_playback),
        stop: AtomicBool::new(false),
        seek_requested: AtomicBool::new(false),
        seek_frame: AtomicUsize::new(0),
        pending_preset: Mutex::new(None),
    });
    let ctrl = Arc::clone(&shared);

    let handle = std::thread::Builder::new()
        .name("soundex-ws-stream".to_string())
        .spawn(move || run_stream_loop(state, track, preset_id, realtime, ctrl, tx))
        .map_err(|e| format!("Failed spawning stream thread: {e}"))?;

    Ok((shared, handle))
}

fn run_stream_loop(
    state: Arc<AppState>,
    track: Arc<LoadedTrack>,
    mut preset_id: String,
    mut realtime: RealtimeProcessor,
    ctrl: Arc<StreamShared>,
    tx: mpsc::Sender<OutboundMsg>,
) {
    let sr = track.sample_rate;
    let ch = track.channels as usize;
    let hop_samples = HOP_FRAMES * ch;
    let total_frames = track.samples.len() / ch;
    let latency_frames = realtime.latency_samples_per_channel();
    let latency_samples = latency_frames * ch;

    if let Ok(started_msg) = serde_json::to_string(&StateEvent {
        kind: "started",
        track_id: track.id.clone(),
        preset_id: preset_id.clone(),
        sample_rate: sr,
        channels: track.channels,
        total_frames,
    }) {
        let _ = tx.blocking_send(OutboundMsg::Text(started_msg));
    }

    let hop_duration = Duration::from_secs_f64(HOP_FRAMES as f64 / sr as f64);
    let hop_period_ms = HOP_FRAMES as f64 / sr as f64 * 1000.0;
    let fixed_buffer_ms = latency_frames as f64 / sr as f64 * 1000.0;

    let mut frame_pos = 0usize;
    let mut seq_hop = 0u32;
    let mut dry_input = vec![0.0f32; hop_samples];
    let mut wet_output = vec![0.0f32; hop_samples];
    let mut dry_delay: VecDeque<f32> = std::iter::repeat_n(0.0f32, latency_samples).collect();
    let mut aligned_dry = vec![0.0f32; hop_samples];
    let mut telemetry_analyzer = LiveTelemetryAnalyzer::new(sr, ch);

    let mut callback_window: VecDeque<f64> = VecDeque::with_capacity(128);
    let mut callback_max_us = 0.0f64;
    let mut next_deadline = Instant::now();

    while !ctrl.stop.load(Ordering::Acquire) {
        if let Some(new_preset) = ctrl.pending_preset.lock().ok().and_then(|mut g| g.take()) {
            match presets::build_config(&state.repo_root, &new_preset, sr, track.channels) {
                Ok((cfg, _)) => match RealtimeProcessor::new(cfg) {
                    Ok(next_rt) => {
                        realtime.shutdown();
                        realtime = next_rt;
                        preset_id = new_preset;
                        dry_delay = std::iter::repeat_n(0.0f32, latency_samples).collect();
                        telemetry_analyzer.reset();
                        callback_window.clear();
                        callback_max_us = 0.0;
                    }
                    Err(err) => {
                        send_error(&tx, format!("Preset reload failed: {err}"));
                    }
                },
                Err(err) => {
                    send_error(&tx, format!("Invalid preset: {err:?}"));
                }
            }
        }

        if ctrl.seek_requested.swap(false, Ordering::AcqRel) {
            frame_pos = ctrl.seek_frame.load(Ordering::Relaxed).min(total_frames);
            next_deadline = Instant::now();
        }

        if ctrl.paused.load(Ordering::Relaxed) {
            std::thread::sleep(Duration::from_millis(12));
            next_deadline = Instant::now();
            continue;
        }

        if total_frames == 0 || frame_pos >= total_frames {
            if ctrl.loop_playback.load(Ordering::Relaxed) && total_frames > 0 {
                frame_pos = 0;
            } else {
                ctrl.paused.store(true, Ordering::Relaxed);
                if let Ok(json) = serde_json::to_string(&StateEvent {
                    kind: "ended",
                    track_id: track.id.clone(),
                    preset_id: preset_id.clone(),
                    sample_rate: sr,
                    channels: track.channels,
                    total_frames,
                }) {
                    let _ = tx.try_send(OutboundMsg::Text(json));
                }
                std::thread::sleep(Duration::from_millis(20));
                continue;
            }
        }

        // Gather HOP_FRAMES interleaved samples (zero-padded cleanly if final partial hop).
        dry_input.fill(0.0);
        let avail_frames = (total_frames - frame_pos).min(HOP_FRAMES);
        let src_start = frame_pos * ch;
        let src_len = avail_frames * ch;
        dry_input[..src_len].copy_from_slice(&track.samples[src_start..src_start + src_len]);
        frame_pos += avail_frames;

        for &s in &dry_input {
            dry_delay.push_back(s);
        }
        for dst in &mut aligned_dry {
            *dst = dry_delay.pop_front().unwrap_or(0.0);
        }

        let cb_start = Instant::now();
        let rt_stats = match realtime.process(&dry_input, &mut wet_output) {
            Ok(s) => s,
            Err(err) => {
                send_error(&tx, err.to_string());
                break;
            }
        };
        let cb_us = cb_start.elapsed().as_secs_f64() * 1_000_000.0;
        callback_max_us = callback_max_us.max(cb_us);
        if callback_window.len() >= 128 {
            callback_window.pop_front();
        }
        callback_window.push_back(cb_us);

        telemetry_analyzer.push_hop(&aligned_dry, &wet_output);

        let packet = encode_binary_hop(
            seq_hop,
            frame_pos.min(total_frames) as u32,
            HOP_FRAMES as u16,
            track.channels,
            &aligned_dry,
            &wet_output,
        );
        if tx.blocking_send(OutboundMsg::Binary(packet)).is_err() {
            break;
        }

        if seq_hop.is_multiple_of(4) {
            let worker_stats = realtime.worker_stats();
            let worker_last_ms = worker_stats.last_processing_ns as f64 / 1_000_000.0;
            let worker_p99_ms = worker_stats.processing_p99_upper_bound_ns as f64 / 1_000_000.0;
            let worker_max_ms = worker_stats.max_processing_ns as f64 / 1_000_000.0;
            let queue_wait_last_us = worker_stats.last_queue_wait_ns as f64 / 1000.0;
            let callback_p99_us = percentile_99(&callback_window).min(callback_max_us);
            let assessment =
                realtime_policy::assess(rt_stats, sr, callback_p99_us, callback_max_us, 0);
            let (
                dry_spectrum_db,
                wet_spectrum_db,
                detected_cutoff_hz,
                dry_side_mid_db,
                wet_side_mid_db,
            ) = telemetry_analyzer.snapshot();
            let using_passthrough =
                seq_hop >= 4 && (rt_stats.accepted_hops == 0 || rt_stats.worker_failed);

            let event = TelemetryEvent {
                kind: "telemetry",
                track_id: track.id.clone(),
                preset_id: preset_id.clone(),
                sample_rate: sr,
                channels: track.channels,
                frame_position: frame_pos.min(total_frames),
                total_frames,
                paused: ctrl.paused.load(Ordering::Relaxed),
                loop_playback: ctrl.loop_playback.load(Ordering::Relaxed),
                hop_period_ms,
                fixed_buffer_ms,
                worker_last_ms,
                worker_p99_ms,
                worker_max_ms,
                queue_wait_last_us,
                callback_last_us: cb_us,
                callback_p99_us,
                callback_max_us,
                accepted_hops: rt_stats.accepted_hops,
                deadline_misses: rt_stats.deadline_misses,
                overrun_hops: worker_stats.processing_period_overruns,
                worker_failed: rt_stats.worker_failed,
                using_passthrough,
                added_latency_ms: assessment
                    .map(|a| a.added_latency_ms)
                    .unwrap_or(fixed_buffer_ms),
                latency_target_met: assessment.is_some_and(|a| a.latency_target_met),
                latency_limit_met: assessment.is_some_and(|a| a.latency_limit_met),
                callback_budget_met: assessment.is_some_and(|a| a.callback_budget_met),
                enhancement_availability_met: assessment
                    .is_some_and(|a| a.enhancement_availability_met),
                experimental_compute_ok: worker_last_ms < 5.0,
                dry_spectrum_db,
                wet_spectrum_db,
                detected_cutoff_hz,
                dry_side_mid_db,
                wet_side_mid_db,
            };
            if let Ok(json) = serde_json::to_string(&event) {
                let _ = tx.try_send(OutboundMsg::Text(json));
            }
        }

        seq_hop = seq_hop.wrapping_add(1);
        next_deadline += hop_duration;
        let now = Instant::now();
        if next_deadline > now {
            std::thread::sleep(next_deadline - now);
        } else if now - next_deadline > hop_duration * 20 {
            next_deadline = now;
        }
    }

    realtime.shutdown();
}

fn encode_binary_hop(
    seq: u32,
    frame_pos: u32,
    hop_frames: u16,
    channels: u16,
    aligned_dry: &[f32],
    wet: &[f32],
) -> Vec<u8> {
    let payload_floats = aligned_dry.len() + wet.len();
    let mut buf = Vec::with_capacity(16 + payload_floats * 4);
    buf.extend_from_slice(&STREAM_MAGIC.to_le_bytes());
    buf.extend_from_slice(&seq.to_le_bytes());
    buf.extend_from_slice(&frame_pos.to_le_bytes());
    buf.extend_from_slice(&hop_frames.to_le_bytes());
    buf.extend_from_slice(&channels.to_le_bytes());
    for &s in aligned_dry {
        buf.extend_from_slice(&s.to_le_bytes());
    }
    for &s in wet {
        buf.extend_from_slice(&s.to_le_bytes());
    }
    buf
}

fn percentile_99(window: &VecDeque<f64>) -> f64 {
    if window.is_empty() {
        return 0.0;
    }
    let mut sorted: Vec<f64> = window.iter().copied().collect();
    sorted.sort_by(f64::total_cmp);
    let idx = ((sorted.len() as f64) * 0.99).ceil() as usize;
    sorted[idx.saturating_sub(1).min(sorted.len() - 1)]
}
