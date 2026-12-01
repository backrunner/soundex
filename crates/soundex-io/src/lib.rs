//! Shared audio file I/O, rate normalization, and WAV encoding for SoundEx CLI and server.

mod decode;
mod encode;

pub use decode::{
    decode_bytes, decode_file, downmix_interleaved, ensure_supported_rate, DecodedAudio,
    SUPPORTED_SAMPLE_RATES,
};
pub use encode::{encode_wav_bytes, write_wav_file, WavBitDepth};
