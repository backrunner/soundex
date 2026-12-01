export interface PresetInfo {
  id: string;
  label: string;
  description: string;
  enhancement_mode: string;
  experimental: boolean;
  has_stereo_stage: boolean;
  has_hole_fill: boolean;
  param_count: number;
  model_rel_path: string | null;
  available: boolean;
}

export interface SampleEntry {
  id: string;
  label: string;
  description: string;
  source_kind: string;
  duration_secs: number;
  sample_rate: number;
  channels: number;
}

export interface TrackSummary {
  track_id: string;
  name: string;
  codec: string;
  sample_rate: number;
  channels: number;
  source_sample_rate: number;
  source_channels: number;
  total_frames: number;
  duration_secs: number;
  detected_bandwidth_hz: number;
  enhancement_ratio: number;
  resampled: boolean;
}

export interface StreamTelemetry {
  type: 'telemetry';
  track_id: string;
  preset_id: string;
  sample_rate: number;
  channels: number;
  frame_position: number;
  total_frames: number;
  paused: boolean;
  loop_playback: boolean;
  hop_period_ms: number;
  fixed_buffer_ms: number;
  worker_last_ms: number;
  worker_p99_ms: number;
  worker_max_ms: number;
  queue_wait_last_us: number;
  callback_last_us: number;
  callback_p99_us: number;
  callback_max_us: number;
  accepted_hops: number;
  deadline_misses: number;
  overrun_hops: number;
  worker_failed: boolean;
  using_passthrough: boolean;
  added_latency_ms: number;
  latency_target_met: boolean;
  latency_limit_met: boolean;
  callback_budget_met: boolean;
  enhancement_availability_met: boolean;
  experimental_compute_ok: boolean;
  dry_spectrum_db: number[];
  wet_spectrum_db: number[];
  detected_cutoff_hz: number;
  dry_side_mid_db: number | null;
  wet_side_mid_db: number | null;
}

export interface BatchAnalysisReport {
  rms_dbfs_dry: number;
  rms_dbfs_wet: number;
  peak_dbfs_dry: number;
  peak_dbfs_wet: number;
  preserved_low_band_lsd_db: number;
  high_band_energy_delta_db: number;
  stereo_side_mid_8_14k_dry_db: number | null;
  stereo_side_mid_8_14k_wet_db: number | null;
  ltas_bins: number;
  ltas_freq_step_hz: number;
  dry_ltas_db: number[];
  wet_ltas_db: number[];
  spectrogram_cols: number;
  spectrogram_rows: number;
  dry_spectrogram_db: number[];
  wet_spectrogram_db: number[];
}

export interface BatchProcessResponse {
  job_id: string;
  track_id: string;
  track_name: string;
  preset: PresetInfo;
  sample_rate: number;
  channels: number;
  total_frames: number;
  duration_secs: number;
  elapsed_ms: number;
  rtf: number;
  ms_per_hop_mean: number;
  detected_bandwidth_hz: number;
  enhancement_ratio: number;
  report: BatchAnalysisReport;
}

export interface BlindTrialSummary {
  id: string;
  index: number;
  kind: 'abx' | 'closer';
  stimuli: Array<'A' | 'B' | 'X' | 'R'>;
}

export interface CreditRow {
  title: string;
  author: string;
  source: string;
  license: string;
  changes: string;
}

export interface BlindPackSummary {
  id: string;
  protocol: string;
  trial_count: number;
  has_saved_session: boolean;
  completed_count: number;
  trials: BlindTrialSummary[];
  credits: CreditRow[];
}

export interface TrialAnswer {
  answer: 'A' | 'B' | null;
  confidence: 'low' | 'medium' | 'high' | null;
  notes: string;
}

export interface AbxSessionDraft {
  protocol: string;
  updated_at: string;
  listener: string;
  equipment: string;
  current_index: number;
  answers: Record<string, TrialAnswer>;
}

export interface BinomialBucketStats {
  hits: number;
  total: number;
  rate: number;
  p_value_one_sided: number;
  p_value_two_sided: number;
}

export interface TrialResultRow {
  trial_id: string;
  kind: string;
  category: string;
  case_id: string;
  a_is: string;
  b_is: string;
  target_or_winner: string;
  answer: string;
  confidence: string;
  matched: boolean;
  notes: string;
}

export interface AbxUnblindedReport {
  protocol: string;
  listener: string;
  equipment: string;
  abx_audibility: BinomialBucketStats;
  closer_new_vs_untreated: BinomialBucketStats;
  closer_new_vs_envelope: BinomialBucketStats;
  by_category: Record<string, BinomialBucketStats>;
  by_confidence: Record<string, BinomialBucketStats>;
  trials: TrialResultRow[];
  credits: CreditRow[];
}

export interface AbxSubmitResponse {
  protocol: string;
  saved_file: string;
  completed_trials: number;
  total_trials: number;
  unblinded: boolean;
  report: AbxUnblindedReport | null;
}
