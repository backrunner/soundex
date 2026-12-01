//! Multi-format audio decoding via Symphonia and sample-rate normalization via Rubato.

use std::io::Cursor;
use std::path::Path;

use anyhow::{Context, Result};
use rubato::{
    Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction,
};
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{
    CodecType, DecoderOptions, CODEC_TYPE_AAC, CODEC_TYPE_FLAC, CODEC_TYPE_MP3, CODEC_TYPE_VORBIS,
};
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

/// Sample rates natively supported by `soundex-core` low-latency processors.
pub const SUPPORTED_SAMPLE_RATES: [u32; 2] = [44_100, 48_000];

/// Decoded interleaved f32 audio along with source stream metadata.
#[derive(Debug, Clone)]
pub struct DecodedAudio {
    /// Interleaved normalized f32 samples (mono or stereo).
    pub samples: Vec<f32>,
    /// Output sample rate in Hz (equals `source_sample_rate` until resampled).
    pub sample_rate: u32,
    /// Output channel count (1 or 2).
    pub channels: u16,
    /// Original container/stream sample rate in Hz before any resampling.
    pub source_sample_rate: u32,
    /// Original stream channel count before stereo downmix.
    pub source_channels: u16,
    /// Concise codec identifier reported by Symphonia.
    pub codec: String,
}

fn codec_label(codec: CodecType) -> String {
    if codec == CODEC_TYPE_MP3 {
        "mp3".to_string()
    } else if codec == CODEC_TYPE_AAC {
        "aac".to_string()
    } else if codec == CODEC_TYPE_FLAC {
        "flac".to_string()
    } else if codec == CODEC_TYPE_VORBIS {
        "vorbis".to_string()
    } else {
        format!("{codec:?}")
    }
}

/// Downmix multi-channel interleaved audio (>2 channels) to stereo, leaving 1 or 2 channels intact.
pub fn downmix_interleaved(samples: &[f32], channels: u16) -> Result<(Vec<f32>, u16)> {
    anyhow::ensure!(channels > 0, "Channel count must be greater than zero");
    anyhow::ensure!(
        samples.len().is_multiple_of(channels as usize),
        "Sample buffer length is not divisible by channel count"
    );
    if channels <= 2 {
        return Ok((samples.to_vec(), channels));
    }
    let ch = channels as usize;
    let frames = samples.len() / ch;
    let mut out = Vec::with_capacity(frames * 2);
    if ch == 6 {
        // 5.1 layout: FL, FR, FC, LFE, SL, SR
        const C: f32 = 0.707_106_77;
        const NORM: f32 = 1.0 / (1.0 + 2.0 * C);
        let (chunks, _) = samples.as_chunks::<6>();
        for frame in chunks {
            out.push((frame[0] + C * frame[2] + C * frame[4]) * NORM);
            out.push((frame[1] + C * frame[2] + C * frame[5]) * NORM);
        }
    } else {
        let left_count = ch.div_ceil(2) as f32;
        let right_count = (ch / 2).max(1) as f32;
        for frame in samples.chunks_exact(ch) {
            let mut l = 0.0f32;
            let mut r = 0.0f32;
            for (idx, &val) in frame.iter().enumerate() {
                if idx % 2 == 0 {
                    l += val;
                } else {
                    r += val;
                }
            }
            out.push(l / left_count);
            out.push(r / right_count);
        }
    }
    Ok((out, 2))
}

fn decode_from_stream(mss: MediaSourceStream, hint: Hint) -> Result<DecodedAudio> {
    let format_opts = FormatOptions::default();
    let metadata_opts = MetadataOptions::default();
    let probe_result = symphonia::default::get_probe()
        .format(&hint, mss, &format_opts, &metadata_opts)
        .context("Failed to probe audio format")?;

    let mut format = probe_result.format;
    let track = format.default_track().context("No audio track found")?;
    let track_id = track.id;
    let sample_rate = track
        .codec_params
        .sample_rate
        .context("Unknown sample rate")?;
    let source_channels = track
        .codec_params
        .channels
        .map(|c| c.count() as u16)
        .unwrap_or(1);
    let codec = codec_label(track.codec_params.codec);

    let decoder_opts = DecoderOptions::default();
    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &decoder_opts)
        .context("Failed to create decoder")?;

    let mut all_samples: Vec<f32> = Vec::new();
    loop {
        let packet = match format.next_packet() {
            Ok(packet) => packet,
            Err(symphonia::core::errors::Error::IoError(error))
                if error.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(e) => return Err(anyhow::anyhow!("Decode error: {e}")),
        };

        if packet.track_id() != track_id {
            continue;
        }

        match decoder.decode(&packet) {
            Ok(decoded) => {
                let spec = *decoded.spec();
                let duration = decoded.capacity() as u64;
                let mut sample_buf = SampleBuffer::<f32>::new(duration, spec);
                sample_buf.copy_interleaved_ref(decoded);
                all_samples.extend_from_slice(sample_buf.samples());
            }
            Err(symphonia::core::errors::Error::DecodeError(_)) => continue,
            Err(e) => return Err(anyhow::anyhow!("Decode error: {e}")),
        }
    }

    anyhow::ensure!(
        !all_samples.is_empty(),
        "Audio file contains no decodable samples"
    );
    let (samples, channels) = downmix_interleaved(&all_samples, source_channels)?;

    Ok(DecodedAudio {
        samples,
        sample_rate,
        channels,
        source_sample_rate: sample_rate,
        source_channels,
        codec,
    })
}

/// Decode an audio file from disk (MP3, AAC/M4A, FLAC, WAV, OGG Vorbis).
pub fn decode_file(path: &Path) -> Result<DecodedAudio> {
    let file =
        std::fs::File::open(path).with_context(|| format!("Failed to open: {}", path.display()))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    decode_from_stream(mss, hint)
}

/// Decode an audio payload from in-memory bytes with an optional extension hint (e.g. `"mp3"`).
pub fn decode_bytes(bytes: &[u8], hint_ext: Option<&str>) -> Result<DecodedAudio> {
    anyhow::ensure!(!bytes.is_empty(), "Empty audio payload");
    let cursor = Cursor::new(bytes.to_vec());
    let mss = MediaSourceStream::new(Box::new(cursor), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = hint_ext.map(str::trim).filter(|s| !s.is_empty()) {
        hint.with_extension(ext);
    }
    decode_from_stream(mss, hint)
}

/// Resample audio to `target_rate` if `audio.sample_rate` is not already 44,100 or 48,000 Hz.
pub fn ensure_supported_rate(mut audio: DecodedAudio, target_rate: u32) -> Result<DecodedAudio> {
    anyhow::ensure!(
        SUPPORTED_SAMPLE_RATES.contains(&target_rate),
        "Unsupported target rate {target_rate} Hz (expected 44100 or 48000 Hz)"
    );
    if SUPPORTED_SAMPLE_RATES.contains(&audio.sample_rate) {
        return Ok(audio);
    }

    let ch = audio.channels as usize;
    let total_frames = audio.samples.len() / ch;
    let mut planes = vec![vec![0.0f32; total_frames]; ch];
    for (idx, chunk) in audio.samples.chunks_exact(ch).enumerate() {
        for (c, &s) in chunk.iter().enumerate() {
            planes[c][idx] = s;
        }
    }

    let ratio = target_rate as f64 / audio.sample_rate as f64;
    let params = SincInterpolationParameters {
        sinc_len: 128,
        f_cutoff: 0.95,
        interpolation: SincInterpolationType::Linear,
        oversampling_factor: 128,
        window: WindowFunction::BlackmanHarris2,
    };
    let chunk_size = 1024;
    let mut resampler = SincFixedIn::<f32>::new(ratio, 2.0, params, chunk_size, ch)
        .context("Failed to initialize resampler")?;

    let mut out_planes = vec![Vec::<f32>::new(); ch];
    let mut pos = 0usize;
    while pos + chunk_size <= total_frames {
        let slice_refs: Vec<&[f32]> = planes.iter().map(|p| &p[pos..pos + chunk_size]).collect();
        let resampled = resampler.process(&slice_refs, None)?;
        for (c, plane) in resampled.into_iter().enumerate() {
            out_planes[c].extend_from_slice(&plane);
        }
        pos += chunk_size;
    }

    if pos < total_frames {
        let slice_refs: Vec<&[f32]> = planes.iter().map(|p| &p[pos..]).collect();
        let resampled = resampler.process_partial(Some(&slice_refs), None)?;
        for (c, plane) in resampled.into_iter().enumerate() {
            out_planes[c].extend_from_slice(&plane);
        }
    }

    // Trim sinc pre-delay and pad/trim cleanly to expected frame count.
    let delay = resampler.output_delay();
    let expected_frames = ((total_frames as f64) * ratio).round() as usize;
    let avail = out_planes[0].len().saturating_sub(delay);
    let out_frames = expected_frames.min(avail);
    let mut interleaved = Vec::with_capacity(out_frames * ch);
    for frame in 0..out_frames {
        for plane in &out_planes {
            interleaved.push(plane[delay + frame]);
        }
    }
    anyhow::ensure!(
        !interleaved.is_empty(),
        "Resampled audio produced zero frames"
    );

    audio.samples = interleaved;
    audio.sample_rate = target_rate;
    Ok(audio)
}
