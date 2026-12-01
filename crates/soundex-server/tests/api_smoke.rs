use std::collections::BTreeMap;
use std::path::Path;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use futures_util::{SinkExt, StreamExt};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use soundex_io::WavBitDepth;
use soundex_server::{create_app, ServerConfig};
use tower::ServiceExt;

fn create_mock_abx_pack(abx_root: &Path, pack_id: &str) {
    let pack = abx_root.join(pack_id);
    let listening = pack.join("listening");
    std::fs::create_dir_all(&listening).unwrap();

    let wav =
        soundex_io::encode_wav_bytes(&vec![0.05f32; 256], 48_000, 2, WavBitDepth::Bits16).unwrap();

    for (id, files) in [
        ("trial-01", &["A.wav", "B.wav", "X.wav"][..]),
        ("trial-02", &["A.wav", "B.wav", "X.wav"][..]),
        ("trial-03", &["A.wav", "B.wav", "R.wav"][..]),
        ("trial-04", &["A.wav", "B.wav", "R.wav"][..]),
    ] {
        let tdir = listening.join(id);
        std::fs::create_dir_all(&tdir).unwrap();
        for f in files {
            std::fs::write(tdir.join(f), &wav).unwrap();
        }
    }

    std::fs::write(
        listening.join("CREDITS.csv"),
        "title,author,source,license,changes\nMock Track,Test Artist,https://example.org,https://creativecommons.org/licenses/by/4.0/,Cropped\n",
    )
    .unwrap();

    let key = json!({
        "trial-01": { "kind": "abx", "category": "stereo", "case": "c1", "pair": ["reference", "untreated"], "a_is": "reference", "b_is": "untreated", "x_is": "reference" },
        "trial-02": { "kind": "abx", "category": "holes", "case": "c2", "pair": ["reference", "untreated"], "a_is": "untreated", "b_is": "reference", "x_is": "reference" },
        "trial-03": { "kind": "closer", "category": "stereo", "case": "c1", "pair": ["new", "untreated"], "a_is": "new", "b_is": "untreated" },
        "trial-04": { "kind": "closer", "category": "hf", "case": "c3", "pair": ["new", "envelope_only"], "a_is": "envelope_only", "b_is": "new" }
    });
    std::fs::write(
        pack.join("answer-key.json"),
        serde_json::to_string_pretty(&key).unwrap(),
    )
    .unwrap();
}

#[tokio::test]
async fn batch_and_sample_routes_work_end_to_end() {
    let dir = tempfile::tempdir().unwrap();
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap();
    let (_, app) = create_app(ServerConfig {
        repo_root,
        abx_root: dir.path().to_path_buf(),
        static_dir: None,
    });

    // Health + Presets
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/health")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/presets")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let presets: Vec<Value> =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert!(presets
        .iter()
        .any(|p| p["id"] == "spectral-dsp" && p["available"] == true));

    // Load synthetic sample
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/audio/load-sample")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"sample_id":"synth-lp10k-stereo"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let track: Value =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    let track_id = track["track_id"].as_str().unwrap().to_string();
    assert_eq!(track["sample_rate"], 48_000);
    assert_eq!(track["channels"], 2);

    // Batch process using spectral-dsp
    let body = json!({ "track_id": track_id, "preset_id": "spectral-dsp" });
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/batch/process")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let batch: Value =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    let job_id = batch["job_id"].as_str().unwrap();
    assert_eq!(batch["report"]["ltas_bins"], 257);
    assert_eq!(batch["report"]["spectrogram_cols"], 160);
    assert_eq!(batch["report"]["spectrogram_rows"], 96);

    // Download processed wet WAV and decode it cleanly
    let resp = app
        .oneshot(
            Request::builder()
                .uri(format!("/api/batch/audio/{job_id}/wet?depth=24&download=1"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let wav_bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let decoded = soundex_io::decode_bytes(&wav_bytes, Some("wav")).unwrap();
    assert_eq!(decoded.sample_rate, 48_000);
    assert_eq!(decoded.channels, 2);
}

#[tokio::test]
async fn websocket_stream_emits_binary_hops_and_latency_telemetry() {
    let dir = tempfile::tempdir().unwrap();
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap();
    let (_, app) = create_app(ServerConfig {
        repo_root,
        abx_root: dir.path().to_path_buf(),
        static_dir: None,
    });

    // Load synthetic track first via HTTP oneshot
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/audio/load-sample")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"sample_id":"synth-lp10k-stereo"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    let track: Value =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    let track_id = track["track_id"].as_str().unwrap().to_string();

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let ws_url = format!("ws://{addr}/api/stream/ws");
    let (mut ws, _) = tokio_tungstenite::connect_async(&ws_url).await.unwrap();
    let start_cmd = json!({
        "type": "start",
        "track_id": track_id,
        "preset_id": "spectral-dsp",
        "loop_playback": true
    });
    ws.send(tokio_tungstenite::tungstenite::Message::Text(
        start_cmd.to_string().into(),
    ))
    .await
    .unwrap();

    let mut saw_binary = false;
    let mut saw_telemetry = false;
    for _ in 0..32 {
        let msg = tokio::time::timeout(std::time::Duration::from_secs(3), ws.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        match msg {
            tokio_tungstenite::tungstenite::Message::Binary(bin) => {
                assert_eq!(&bin[0..4], &0x5358_4850u32.to_le_bytes());
                assert_eq!(bin.len(), 16 + 2 * 128 * 2 * 4);
                saw_binary = true;
            }
            tokio_tungstenite::tungstenite::Message::Text(txt) => {
                let v: Value = serde_json::from_str(&txt).unwrap();
                if v["type"] == "telemetry" {
                    assert_eq!(v["dry_spectrum_db"].as_array().unwrap().len(), 129);
                    assert_eq!(v["wet_spectrum_db"].as_array().unwrap().len(), 129);
                    assert!(v["worker_last_ms"].as_f64().is_some());
                    saw_telemetry = true;
                }
            }
            _ => {}
        }
        if saw_binary && saw_telemetry {
            break;
        }
    }
    assert!(saw_binary && saw_telemetry);
    let _ = ws
        .send(tokio_tungstenite::tungstenite::Message::Text(
            r#"{"type":"stop"}"#.to_string().into(),
        ))
        .await;
    let _ = ws.close(None).await;
    server.abort();
}

#[tokio::test]
async fn abx_pack_preserves_blinding_until_complete_submission() {
    let dir = tempfile::tempdir().unwrap();
    create_mock_abx_pack(dir.path(), "abx-mock-test");
    let (_, app) = create_app(ServerConfig {
        repo_root: dir.path().to_path_buf(),
        abx_root: dir.path().to_path_buf(),
        static_dir: None,
    });

    // Listing must contain zero answer-key strings
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/abx/packs")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let text = String::from_utf8(
        resp.into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    for forbidden in ["a_is", "b_is", "x_is", "untreated", "envelope_only"] {
        assert!(!text.contains(forbidden), "leaked {forbidden} in {text}");
    }
    let packs: Vec<Value> = serde_json::from_str(&text).unwrap();
    assert_eq!(packs.len(), 1);
    assert_eq!(packs[0]["trial_count"], 4);

    // Path traversal / non-stimulus access must be rejected
    let bad = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/abx/packs/abx-mock-test/audio/trial-01/answer-key.json")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bad.status(), StatusCode::BAD_REQUEST);

    // Incomplete submission must fail with 400
    let incomplete = json!({
        "listener": "Tester",
        "equipment": "HD650",
        "answers": { "trial-01": { "answer": "A", "confidence": "high", "notes": "" } },
        "reveal_report": true
    });
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/abx/packs/abx-mock-test/submit")
                .header("content-type", "application/json")
                .body(Body::from(incomplete.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

    // Save draft session and reload
    let draft = json!({
        "protocol": "soundex-p123-abx-v1",
        "updated_at": "",
        "listener": "Tester",
        "equipment": "HD650",
        "current_index": 2,
        "answers": { "trial-01": { "answer": "A", "confidence": "high", "notes": "wider" } }
    });
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("PUT")
                .uri("/api/abx/packs/abx-mock-test/session")
                .header("content-type", "application/json")
                .body(Body::from(draft.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    // Complete submission unblinds and scores 4/4
    let mut answers = BTreeMap::new();
    answers.insert(
        "trial-01",
        json!({"answer": "A", "confidence": "high", "notes": ""}),
    );
    answers.insert(
        "trial-02",
        json!({"answer": "B", "confidence": "medium", "notes": ""}),
    );
    answers.insert(
        "trial-03",
        json!({"answer": "A", "confidence": "high", "notes": ""}),
    );
    answers.insert(
        "trial-04",
        json!({"answer": "B", "confidence": "low", "notes": ""}),
    );

    let submit = json!({
        "listener": "Tester",
        "equipment": "HD650",
        "answers": answers,
        "reveal_report": true
    });
    let resp = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/abx/packs/abx-mock-test/submit")
                .header("content-type", "application/json")
                .body(Body::from(submit.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(body["unblinded"], true);
    assert_eq!(body["report"]["abx_audibility"]["hits"], 2);
    assert_eq!(body["report"]["closer_new_vs_untreated"]["hits"], 1);
    assert_eq!(body["report"]["closer_new_vs_envelope"]["hits"], 1);
    let saved_rel = body["saved_file"].as_str().unwrap();
    assert!(dir.path().join("abx-mock-test").join(saved_rel).is_file());
}
