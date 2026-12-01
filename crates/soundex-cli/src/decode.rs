//! Audio decoding wrapper delegating to `soundex-io`.

use std::path::Path;

use anyhow::Result;

pub use soundex_io::DecodedAudio;

/// Decode an audio file to interleaved f32 PCM samples.
///
/// Supports: MP3, AAC, M4A, FLAC, WAV, OGG Vorbis.
pub fn decode_file(path: &Path) -> Result<DecodedAudio> {
    soundex_io::decode_file(path)
}
