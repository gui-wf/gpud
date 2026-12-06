//! Models on the core: one module per model (weights layout, program builder, host-side logic).
pub mod align;
pub mod wav2vec2;
pub mod whisper;
pub mod resnet293;
pub mod nemotron;
pub mod parakeet;
pub mod granite;
pub mod granite_lm;
pub mod pyannote;
pub mod qwen_tts;
pub mod qwen_codec;
pub mod qwen_speak;

use crate::Error;

/// 16-bit PCM mono 16 kHz WAV -> f32 (x / 32768, what diarize.py's ffmpeg decode gives).
pub fn read_wav(path: &str) -> Result<Vec<f32>, Error> {
    let b = std::fs::read(path)?;
    if b.len() < 12 || &b[0..4] != b"RIFF" || &b[8..12] != b"WAVE" { return Err(Error::Input(format!("{path}: not a WAV"))); }
    let mut i = 12;
    let mut fmt_ok = false;
    while i + 8 <= b.len() {
        let id = &b[i..i + 4];
        let n = u32::from_le_bytes([b[i + 4], b[i + 5], b[i + 6], b[i + 7]]) as usize;
        let body = &b[i + 8..(i + 8 + n).min(b.len())];
        if id == b"fmt " {
            let (fmt, ch, sr, bits) = (u16::from_le_bytes([body[0], body[1]]), u16::from_le_bytes([body[2], body[3]]), u32::from_le_bytes([body[4], body[5], body[6], body[7]]), u16::from_le_bytes([body[14], body[15]]));
            if fmt != 1 || ch != 1 || sr != 16000 || bits != 16 { return Err(Error::Input(format!("{path}: need PCM16 mono 16 kHz (fmt {fmt}, {ch} ch, {sr} Hz, {bits} bit)"))); }
            fmt_ok = true;
        } else if id == b"data" {
            if !fmt_ok { return Err(Error::Input(format!("{path}: data before fmt"))); }
            return Ok(body.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0).collect());
        }
        i += 8 + n + (n & 1);
    }
    Err(Error::Input(format!("{path}: no data chunk")))
}

