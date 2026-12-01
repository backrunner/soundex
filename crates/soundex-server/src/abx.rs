//! Blinded ABX pack discovery, session persistence, strict blinding, and unblinding scorer.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::ApiError;

pub const PROTOCOL_ID: &str = "soundex-p123-abx-v1";

/// Public blind trial descriptor returned before submission (contains zero system/codec labels).
#[derive(Debug, Clone, Serialize)]
pub struct BlindTrialSummary {
    pub id: String,
    pub index: usize,
    pub kind: String,
    pub stimuli: Vec<String>,
}

/// Public blind pack overview.
#[derive(Debug, Clone, Serialize)]
pub struct BlindPackSummary {
    pub id: String,
    pub protocol: String,
    pub trial_count: usize,
    pub has_saved_session: bool,
    pub completed_count: usize,
    pub trials: Vec<BlindTrialSummary>,
    pub credits: Vec<CreditRow>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct TrialAnswer {
    pub answer: Option<String>,
    pub confidence: Option<String>,
    #[serde(default)]
    pub notes: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AbxSessionDraft {
    pub protocol: String,
    pub updated_at: String,
    #[serde(default)]
    pub listener: String,
    #[serde(default)]
    pub equipment: String,
    #[serde(default)]
    pub current_index: usize,
    #[serde(default)]
    pub answers: BTreeMap<String, TrialAnswer>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AbxSubmitRequest {
    #[serde(default)]
    pub listener: String,
    #[serde(default)]
    pub equipment: String,
    pub answers: BTreeMap<String, TrialAnswer>,
    #[serde(default)]
    pub reveal_report: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct AbxSubmitResponse {
    pub protocol: String,
    pub saved_file: String,
    pub completed_trials: usize,
    pub total_trials: usize,
    pub unblinded: bool,
    pub report: Option<AbxUnblindedReport>,
}

#[derive(Debug, Clone, Serialize)]
pub struct BinomialBucketStats {
    pub hits: usize,
    pub total: usize,
    pub rate: f64,
    pub p_value_one_sided: f64,
    pub p_value_two_sided: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct CategoryBreakdown {
    pub category: String,
    pub stats: BinomialBucketStats,
}

#[derive(Debug, Clone, Serialize)]
pub struct TrialResultRow {
    pub trial_id: String,
    pub kind: String,
    pub category: String,
    pub case_id: String,
    pub a_is: String,
    pub b_is: String,
    pub target_or_winner: String,
    pub answer: String,
    pub confidence: String,
    pub matched: bool,
    pub notes: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct AbxUnblindedReport {
    pub protocol: String,
    pub listener: String,
    pub equipment: String,
    pub abx_audibility: BinomialBucketStats,
    pub closer_new_vs_untreated: BinomialBucketStats,
    pub closer_new_vs_envelope: BinomialBucketStats,
    pub by_category: BTreeMap<String, BinomialBucketStats>,
    pub by_confidence: BTreeMap<String, BinomialBucketStats>,
    pub trials: Vec<TrialResultRow>,
    pub credits: Vec<CreditRow>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CreditRow {
    pub title: String,
    pub author: String,
    pub source: String,
    pub license: String,
    pub changes: String,
}

#[derive(Debug, Deserialize)]
struct AnswerKeyEntry {
    kind: String,
    category: String,
    case: String,
    pair: Vec<String>,
    a_is: String,
    b_is: String,
    #[serde(default)]
    x_is: Option<String>,
}

fn validate_pack_id(pack_id: &str) -> Result<(), ApiError> {
    if pack_id.is_empty()
        || pack_id.contains("..")
        || pack_id.contains('/')
        || pack_id.contains('\\')
        || !pack_id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        return Err(ApiError::bad_request(format!("Invalid pack id: {pack_id}")));
    }
    Ok(())
}

pub fn resolve_pack_dir(abx_root: &Path, pack_id: &str) -> Result<PathBuf, ApiError> {
    validate_pack_id(pack_id)?;
    let dir = abx_root.join(pack_id);
    if !dir.is_dir() || !dir.join("listening").is_dir() {
        return Err(ApiError::not_found(format!(
            "ABX listening pack `{pack_id}` not found"
        )));
    }
    Ok(dir)
}

/// Discover all blind packs under `abx_root` without reading any answer keys.
pub fn list_blind_packs(abx_root: &Path) -> Result<Vec<BlindPackSummary>, ApiError> {
    if !abx_root.is_dir() {
        return Ok(Vec::new());
    }
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(abx_root)
        .map_err(|e| ApiError::internal(format!("Failed to list {}: {e}", abx_root.display())))?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| {
            p.is_dir()
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("abx-"))
                && p.join("listening").is_dir()
        })
        .collect();
    dirs.sort();

    let mut packs = Vec::new();
    for dir in dirs {
        let id = dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default()
            .to_string();
        packs.push(inspect_blind_pack(&dir, &id)?);
    }
    Ok(packs)
}

/// Inspect a single blind pack purely from `listening/trial-*` and `CREDITS.csv` and any saved draft.
pub fn inspect_blind_pack(pack_dir: &Path, pack_id: &str) -> Result<BlindPackSummary, ApiError> {
    let listening = pack_dir.join("listening");
    let mut trial_dirs: Vec<(usize, String, PathBuf)> = Vec::new();
    for entry in std::fs::read_dir(&listening)
        .map_err(|e| ApiError::internal(format!("Failed to scan {}: {e}", listening.display())))?
    {
        let entry = entry.map_err(|e| ApiError::internal(e.to_string()))?;
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if let Some(num_str) = name.strip_prefix("trial-") {
            if let Ok(index) = num_str.parse::<usize>() {
                trial_dirs.push((index, name.to_string(), path));
            }
        }
    }
    trial_dirs.sort_by_key(|(idx, _, _)| *idx);

    let mut trials = Vec::with_capacity(trial_dirs.len());
    for (index, id, path) in trial_dirs {
        let has_x = path.join("X.wav").is_file();
        let has_r = path.join("R.wav").is_file();
        let (kind, stimuli) = if has_x {
            ("abx".to_string(), vec!["A".into(), "B".into(), "X".into()])
        } else if has_r {
            (
                "closer".to_string(),
                vec!["A".into(), "B".into(), "R".into()],
            )
        } else {
            return Err(ApiError::internal(format!(
                "Trial directory {} lacks both X.wav and R.wav",
                path.display()
            )));
        };
        trials.push(BlindTrialSummary {
            id,
            index,
            kind,
            stimuli,
        });
    }

    let draft_path = pack_dir.join("workbench-session-draft.json");
    let (has_saved_session, completed_count) = if draft_path.is_file() {
        let count = std::fs::read_to_string(&draft_path)
            .ok()
            .and_then(|raw| serde_json::from_str::<AbxSessionDraft>(&raw).ok())
            .map(|d| {
                d.answers
                    .values()
                    .filter(|a| matches!(a.answer.as_deref(), Some("A" | "B")))
                    .count()
            })
            .unwrap_or(0);
        (true, count)
    } else {
        (false, 0)
    };

    let credits = read_credits(&listening.join("CREDITS.csv"));

    Ok(BlindPackSummary {
        id: pack_id.to_string(),
        protocol: PROTOCOL_ID.to_string(),
        trial_count: trials.len(),
        has_saved_session,
        completed_count,
        trials,
        credits,
    })
}

/// Resolve and validate an individual trial stimulus WAV path (`A.wav`, `B.wav`, `X.wav`, `R.wav`).
pub fn resolve_trial_audio_path(
    abx_root: &Path,
    pack_id: &str,
    trial_id: &str,
    filename: &str,
) -> Result<PathBuf, ApiError> {
    let pack_dir = resolve_pack_dir(abx_root, pack_id)?;
    let valid_trial = trial_id
        .strip_prefix("trial-")
        .is_some_and(|digits| !digits.is_empty() && digits.chars().all(|c| c.is_ascii_digit()));
    if !valid_trial {
        return Err(ApiError::bad_request(format!(
            "Invalid trial id: {trial_id}"
        )));
    }
    if !matches!(filename, "A.wav" | "B.wav" | "X.wav" | "R.wav") {
        return Err(ApiError::bad_request(format!(
            "Unsupported stimulus file: {filename}"
        )));
    }
    let path = pack_dir.join("listening").join(trial_id).join(filename);
    if !path.is_file() {
        return Err(ApiError::not_found(format!(
            "Stimulus audio not found: {trial_id}/{filename}"
        )));
    }
    Ok(path)
}

pub fn load_session_draft(abx_root: &Path, pack_id: &str) -> Result<AbxSessionDraft, ApiError> {
    let pack_dir = resolve_pack_dir(abx_root, pack_id)?;
    let draft_path = pack_dir.join("workbench-session-draft.json");
    if !draft_path.is_file() {
        return Ok(AbxSessionDraft {
            protocol: PROTOCOL_ID.to_string(),
            updated_at: String::new(),
            listener: String::new(),
            equipment: String::new(),
            current_index: 0,
            answers: BTreeMap::new(),
        });
    }
    let raw = std::fs::read_to_string(&draft_path)
        .map_err(|e| ApiError::internal(format!("Failed to read draft session: {e}")))?;
    serde_json::from_str(&raw)
        .map_err(|e| ApiError::internal(format!("Corrupt draft session JSON: {e}")))
}

pub fn save_session_draft(
    abx_root: &Path,
    pack_id: &str,
    mut draft: AbxSessionDraft,
) -> Result<AbxSessionDraft, ApiError> {
    let pack_dir = resolve_pack_dir(abx_root, pack_id)?;
    draft.protocol = PROTOCOL_ID.to_string();
    draft.updated_at = timestamp_string();
    let draft_path = pack_dir.join("workbench-session-draft.json");
    let json = serde_json::to_string_pretty(&draft)
        .map_err(|e| ApiError::internal(format!("Serialize error: {e}")))?;
    std::fs::write(&draft_path, json)
        .map_err(|e| ApiError::internal(format!("Failed to save draft session: {e}")))?;
    Ok(draft)
}

#[derive(Serialize)]
struct SavedResponsesFile<'a> {
    protocol: &'a str,
    created_at: String,
    listener: &'a str,
    equipment: &'a str,
    answers: &'a BTreeMap<String, TrialAnswer>,
}

/// Validate complete ABX answers, persist `responses-*.json`, and optionally unblind using `answer-key.json`.
pub fn submit_and_optionally_unblind(
    abx_root: &Path,
    pack_id: &str,
    req: &AbxSubmitRequest,
) -> Result<AbxSubmitResponse, ApiError> {
    let pack_dir = resolve_pack_dir(abx_root, pack_id)?;
    let summary = inspect_blind_pack(&pack_dir, pack_id)?;
    let missing: Vec<String> = summary
        .trials
        .iter()
        .filter(|t| {
            !req.answers
                .get(&t.id)
                .and_then(|a| a.answer.as_deref())
                .is_some_and(|ans| ans == "A" || ans == "B")
        })
        .map(|t| t.id.clone())
        .collect();

    if !missing.is_empty() {
        return Err(ApiError::bad_request(format!(
            "All {} trials must be answered before submitting (remaining: {})",
            summary.trial_count,
            missing.join(", ")
        )));
    }

    let stamp = timestamp_compact();
    let rel_name = format!("responses-{stamp}.json");
    let out_path = pack_dir.join(&rel_name);
    let file_payload = SavedResponsesFile {
        protocol: PROTOCOL_ID,
        created_at: timestamp_string(),
        listener: req.listener.trim(),
        equipment: req.equipment.trim(),
        answers: &req.answers,
    };
    let serialized = serde_json::to_string_pretty(&file_payload)
        .map_err(|e| ApiError::internal(format!("Serialize error: {e}")))?;
    std::fs::write(&out_path, serialized)
        .map_err(|e| ApiError::internal(format!("Failed to write {}: {e}", out_path.display())))?;

    let report = if req.reveal_report {
        let key_path = pack_dir.join("answer-key.json");
        let raw_key = std::fs::read_to_string(&key_path).map_err(|e| {
            ApiError::internal(format!("Failed to read {}: {e}", key_path.display()))
        })?;
        let key_map: HashMap<String, AnswerKeyEntry> = serde_json::from_str(&raw_key)
            .map_err(|e| ApiError::internal(format!("Invalid answer-key JSON: {e}")))?;
        Some(score_submission(
            &summary.trials,
            &key_map,
            &req.answers,
            req.listener.trim(),
            req.equipment.trim(),
            summary.credits,
        )?)
    } else {
        None
    };

    Ok(AbxSubmitResponse {
        protocol: PROTOCOL_ID.to_string(),
        saved_file: rel_name,
        completed_trials: summary.trial_count,
        total_trials: summary.trial_count,
        unblinded: req.reveal_report,
        report,
    })
}

fn score_submission(
    trials: &[BlindTrialSummary],
    key: &HashMap<String, AnswerKeyEntry>,
    answers: &BTreeMap<String, TrialAnswer>,
    listener: &str,
    equipment: &str,
    credits: Vec<CreditRow>,
) -> Result<AbxUnblindedReport, ApiError> {
    let mut rows = Vec::with_capacity(trials.len());
    let mut abx_counts = (0usize, 0usize);
    let mut c_untreated = (0usize, 0usize);
    let mut c_envelope = (0usize, 0usize);
    let mut cat_counts: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut conf_counts: BTreeMap<String, (usize, usize)> = BTreeMap::new();

    for t in trials {
        let entry = key
            .get(&t.id)
            .ok_or_else(|| ApiError::internal(format!("Answer key missing entry for {}", t.id)))?;
        let ans = answers
            .get(&t.id)
            .and_then(|a| a.answer.as_deref())
            .ok_or_else(|| ApiError::bad_request(format!("Missing answer for {}", t.id)))?;
        let conf = answers
            .get(&t.id)
            .and_then(|a| a.confidence.as_deref())
            .filter(|c| !c.trim().is_empty())
            .unwrap_or("unspecified")
            .to_string();
        let notes = answers
            .get(&t.id)
            .map(|a| a.notes.clone())
            .unwrap_or_default();

        let chosen_system = if ans == "A" {
            entry.a_is.as_str()
        } else {
            entry.b_is.as_str()
        };

        let (target_or_winner, matched) = if entry.kind == "abx" {
            let x_is = entry.x_is.as_deref().unwrap_or("unknown");
            (x_is.to_string(), chosen_system == x_is)
        } else {
            // Closer trials score preference for `"new"` over comparator.
            ("new".to_string(), chosen_system == "new")
        };

        if entry.kind == "abx" {
            abx_counts.1 += 1;
            if matched {
                abx_counts.0 += 1;
            }
        } else if entry.pair.iter().any(|p| p == "untreated") {
            c_untreated.1 += 1;
            if matched {
                c_untreated.0 += 1;
            }
        } else if entry.pair.iter().any(|p| p == "envelope_only") {
            c_envelope.1 += 1;
            if matched {
                c_envelope.0 += 1;
            }
        }

        let c_entry = cat_counts.entry(entry.category.clone()).or_insert((0, 0));
        c_entry.1 += 1;
        if matched {
            c_entry.0 += 1;
        }

        let cf_entry = conf_counts.entry(conf.clone()).or_insert((0, 0));
        cf_entry.1 += 1;
        if matched {
            cf_entry.0 += 1;
        }

        rows.push(TrialResultRow {
            trial_id: t.id.clone(),
            kind: entry.kind.clone(),
            category: entry.category.clone(),
            case_id: entry.case.clone(),
            a_is: entry.a_is.clone(),
            b_is: entry.b_is.clone(),
            target_or_winner,
            answer: ans.to_string(),
            confidence: conf,
            matched,
            notes,
        });
    }

    let by_category = cat_counts
        .into_iter()
        .map(|(k, (h, n))| (k, binomial_stats(h, n)))
        .collect();
    let by_confidence = conf_counts
        .into_iter()
        .map(|(k, (h, n))| (k, binomial_stats(h, n)))
        .collect();

    Ok(AbxUnblindedReport {
        protocol: PROTOCOL_ID.to_string(),
        listener: listener.to_string(),
        equipment: equipment.to_string(),
        abx_audibility: binomial_stats(abx_counts.0, abx_counts.1),
        closer_new_vs_untreated: binomial_stats(c_untreated.0, c_untreated.1),
        closer_new_vs_envelope: binomial_stats(c_envelope.0, c_envelope.1),
        by_category,
        by_confidence,
        trials: rows,
        credits,
    })
}

/// Exact fair-coin binomial probability statistics (`P(X >= hits)` and two-sided exact test).
pub fn binomial_stats(hits: usize, total: usize) -> BinomialBucketStats {
    if total == 0 {
        return BinomialBucketStats {
            hits: 0,
            total: 0,
            rate: 0.0,
            p_value_one_sided: 1.0,
            p_value_two_sided: 1.0,
        };
    }
    let pmf = |k: usize| -> f64 {
        let log_comb = (1..=k)
            .map(|i| ((total - i + 1) as f64).ln() - (i as f64).ln())
            .sum::<f64>();
        (log_comb - (total as f64) * std::f64::consts::LN_2).exp()
    };
    let p_obs = pmf(hits);
    let p_one_sided: f64 = (hits..=total).map(&pmf).sum::<f64>().min(1.0);
    let p_two_sided: f64 = (0..=total)
        .map(&pmf)
        .filter(|&p| p <= p_obs + 1e-12)
        .sum::<f64>()
        .min(1.0);
    BinomialBucketStats {
        hits,
        total,
        rate: hits as f64 / total as f64,
        p_value_one_sided: p_one_sided,
        p_value_two_sided: p_two_sided,
    }
}

fn read_credits(csv_path: &Path) -> Vec<CreditRow> {
    let Ok(raw) = std::fs::read_to_string(csv_path) else {
        return Vec::new();
    };
    raw.lines()
        .skip(1)
        .filter(|l| !l.trim().is_empty())
        .filter_map(|line| {
            let fields = parse_csv_row(line);
            if fields.len() >= 5 {
                Some(CreditRow {
                    title: fields[0].clone(),
                    author: fields[1].clone(),
                    source: fields[2].clone(),
                    license: fields[3].clone(),
                    changes: fields[4].clone(),
                })
            } else {
                None
            }
        })
        .collect()
}

fn parse_csv_row(line: &str) -> Vec<String> {
    let mut fields = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '"' {
            if in_quotes && chars.peek() == Some(&'"') {
                cur.push('"');
                chars.next();
            } else {
                in_quotes = !in_quotes;
            }
        } else if c == ',' && !in_quotes {
            fields.push(std::mem::take(&mut cur));
        } else {
            cur.push(c);
        }
    }
    fields.push(cur);
    fields
}

fn timestamp_string() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format!("unix-{secs}")
}

fn timestamp_compact() -> String {
    let ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    format!("{ms}")
}
