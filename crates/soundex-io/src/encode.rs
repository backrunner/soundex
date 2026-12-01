//! WAV encoding helpers via `hound`.

use std::io::{Cursor, Seek, Write};
use std::path::Path;
use std::str::FromStr;

use anyhow::{Context, Result};

/// WAV output bit depth options.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WavBitDepth {
    /// 16-bit signed integer PCM.
    Bits16,
    /// 24-bit signed integer PCM.
    Bits24,
    /// 32-bit IEEE float PCM.
    Bits32Float,
}

impl WavBitDepth {
    /// Parse from integer bit count (`16`, `24`, or `32`).
    pub fn from_bits(bits: u16) -> Result<Self> {
        match bits {
            16 => Ok(Self::Bits16),
            24 => Ok(Self::Bits24),
            32 => Ok(Self::Bits32Float),
            _ => anyhow::bail!("Unsupported bit depth: {bits} (use 16, 24, or 32)"),
        }
    }

    /// Return the human-readable depth query identifier (`16`, `24`, `32f`).
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Bits16 => "16",
            Self::Bits24 => "24",
            Self::Bits32Float => "32f",
        }
    }
}

impl FromStr for WavBitDepth {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "16" => Ok(Self::Bits16),
            "24" => Ok(Self::Bits24),
            "32" | "32f" | "f32" => Ok(Self::Bits32Float),
            other => anyhow::bail!("Unsupported WAV depth: {other} (use 16, 24, or 32f)"),
        }
    }
}

fn validate_and_spec(
    samples: &[f32],
    sample_rate: u32,
    channels: u16,
    bit_depth: WavBitDepth,
) -> Result<hound::WavSpec> {
    anyhow::ensure!(channels > 0, "Channel count must be greater than zero");
    anyhow::ensure!(sample_rate > 0, "Sample rate must be greater than zero");
    anyhow::ensure!(
        samples.len().is_multiple_of(channels as usize),
        "Sample count must be divisible by the channel count"
    );
    anyhow::ensure!(
        samples.iter().all(|sample| sample.is_finite()),
        "Samples contain non-finite values"
    );

    Ok(match bit_depth {
        WavBitDepth::Bits16 => hound::WavSpec {
            channels,
            sample_rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        },
        WavBitDepth::Bits24 => hound::WavSpec {
            channels,
            sample_rate,
            bits_per_sample: 24,
            sample_format: hound::SampleFormat::Int,
        },
        WavBitDepth::Bits32Float => hound::WavSpec {
            channels,
            sample_rate,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        },
    })
}

fn write_wav_to_writer<W: Write + Seek>(
    writer: W,
    samples: &[f32],
    sample_rate: u32,
    channels: u16,
    bit_depth: WavBitDepth,
) -> Result<()> {
    let spec = validate_and_spec(samples, sample_rate, channels, bit_depth)?;
    let mut wav = hound::WavWriter::new(writer, spec).context("Failed to initialize WAV writer")?;

    match bit_depth {
        WavBitDepth::Bits16 => {
            for &s in samples {
                let val = (s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
                wav.write_sample(val).context("WAV write error")?;
            }
        }
        WavBitDepth::Bits24 => {
            for &s in samples {
                let val = (s.clamp(-1.0, 1.0) * 8_388_607.0) as i32;
                wav.write_sample(val).context("WAV write error")?;
            }
        }
        WavBitDepth::Bits32Float => {
            for &s in samples {
                wav.write_sample(s).context("WAV write error")?;
            }
        }
    }

    wav.finalize().context("Failed to finalize WAV output")?;
    Ok(())
}

/// Encode interleaved f32 samples directly to a WAV file on disk.
pub fn write_wav_file(
    path: &Path,
    samples: &[f32],
    sample_rate: u32,
    channels: u16,
    bit_depth: WavBitDepth,
) -> Result<()> {
    let file = std::io::BufWriter::new(
        std::fs::File::create(path)
            .with_context(|| format!("Failed to create WAV: {}", path.display()))?,
    );
    write_wav_to_writer(file, samples, sample_rate, channels, bit_depth)
}

/// Encode interleaved f32 samples to an in-memory WAV byte buffer.
pub fn encode_wav_bytes(
    samples: &[f32],
    sample_rate: u32,
    channels: u16,
    bit_depth: WavBitDepth,
) -> Result<Vec<u8>> {
    let mut cursor = Cursor::new(Vec::with_capacity(samples.len() * 2 + 64));
    write_wav_to_writer(&mut cursor, samples, sample_rate, channels, bit_depth)?;
    Ok(cursor.into_inner())
}
