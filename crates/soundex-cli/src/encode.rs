//! WAV encoding wrapper delegating to `soundex-io`.

use std::path::Path;

use anyhow::Result;

pub use soundex_io::WavBitDepth as BitDepth;

/// Encode f32 samples to a WAV file.
pub fn encode_wav(
    path: &Path,
    samples: &[f32],
    sample_rate: u32,
    channels: u16,
    bit_depth: BitDepth,
) -> Result<()> {
    soundex_io::write_wav_file(path, samples, sample_rate, channels, bit_depth)
}
