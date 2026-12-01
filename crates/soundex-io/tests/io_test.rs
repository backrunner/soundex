use soundex_io::{
    decode_bytes, decode_file, downmix_interleaved, encode_wav_bytes, ensure_supported_rate,
    write_wav_file, DecodedAudio, WavBitDepth,
};

#[test]
fn wav_roundtrip_16_24_32f_bytes_and_file() {
    let dir = tempfile::tempdir().unwrap();
    let sample_rate = 48_000u32;
    let channels = 2u16;
    let frames = 2048usize;
    let mut samples = Vec::with_capacity(frames * 2);
    for i in 0..frames {
        let t = i as f32 / sample_rate as f32;
        samples.push(0.4 * (2.0 * std::f32::consts::PI * 440.0 * t).sin());
        samples.push(-0.3 * (2.0 * std::f32::consts::PI * 880.0 * t).sin());
    }

    for (depth, tol) in [
        (WavBitDepth::Bits16, 2e-4f32),
        (WavBitDepth::Bits24, 5e-6f32),
        (WavBitDepth::Bits32Float, 1e-6f32),
    ] {
        let bytes = encode_wav_bytes(&samples, sample_rate, channels, depth).unwrap();
        let decoded = decode_bytes(&bytes, Some("wav")).unwrap();
        assert_eq!(decoded.sample_rate, sample_rate);
        assert_eq!(decoded.channels, channels);
        assert_eq!(decoded.samples.len(), samples.len());
        let max_err = decoded
            .samples
            .iter()
            .zip(&samples)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < tol, "depth {depth:?} max_err={max_err}");

        let path = dir.path().join(format!("out_{}.wav", depth.as_str()));
        write_wav_file(&path, &samples, sample_rate, channels, depth).unwrap();
        let from_file = decode_file(&path).unwrap();
        assert_eq!(from_file.samples.len(), samples.len());
    }
}

#[test]
fn ensure_supported_rate_preserves_44100_and_48000_and_resamples_32000() {
    for native_rate in [44_100u32, 48_000u32] {
        let input = DecodedAudio {
            samples: vec![0.1, -0.1, 0.2, -0.2],
            sample_rate: native_rate,
            channels: 2,
            source_sample_rate: native_rate,
            source_channels: 2,
            codec: "wav".into(),
        };
        let out = ensure_supported_rate(input, 48_000).unwrap();
        assert_eq!(out.sample_rate, native_rate);
        assert_eq!(out.samples, vec![0.1, -0.1, 0.2, -0.2]);
    }

    let src_rate = 32_000u32;
    let frames = 16_000usize;
    let mut samples = Vec::with_capacity(frames * 2);
    for i in 0..frames {
        let t = i as f32 / src_rate as f32;
        let v = 0.5 * (2.0 * std::f32::consts::PI * 1000.0 * t).sin();
        samples.push(v);
        samples.push(v * 0.5);
    }
    let input = DecodedAudio {
        samples,
        sample_rate: src_rate,
        channels: 2,
        source_sample_rate: src_rate,
        source_channels: 2,
        codec: "wav".into(),
    };
    let out = ensure_supported_rate(input, 48_000).unwrap();
    assert_eq!(out.sample_rate, 48_000);
    assert_eq!(out.source_sample_rate, 32_000);
    let expected_frames = frames * 3 / 2;
    let got_frames = out.samples.len() / 2;
    assert!(
        got_frames.abs_diff(expected_frames) <= 8,
        "got={got_frames} expected={expected_frames}"
    );
}

#[test]
fn downmix_interleaved_folds_multichannel_and_keeps_stereo() {
    let stereo = vec![0.25, -0.25, 0.5, -0.5];
    let (kept, ch) = downmix_interleaved(&stereo, 2).unwrap();
    assert_eq!(ch, 2);
    assert_eq!(kept, stereo);

    let five_one = vec![0.4, 0.2, 0.3, 0.1, 0.2, -0.1];
    let (mixed, ch) = downmix_interleaved(&five_one, 6).unwrap();
    assert_eq!(ch, 2);
    assert_eq!(mixed.len(), 2);
    assert!(mixed.iter().all(|v| v.is_finite() && v.abs() <= 1.0));
}
