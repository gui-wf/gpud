//! `speak` on Qwen3-TTS: the text front end (chunks and phrase gaps), the built-in voices and the
//! talker + codec pair that turns a batch of sentences into audio, generated together so every weight
//! read serves all of them.
//!
//! Front end: "..." (two or more dots) becomes U+2026, which the model reads as a hesitation instead of
//! a run of full stops, and stays inside its sentence (a hesitation, not a stop); the text splits into
//! sentences after . ! ? followed by white space;
//! a chunk with no letter or digit is never synthesized. An explicit phrase gap, `<break time="600ms"/>`
//! (or "1.2s"), becomes exact silence of that length; every synthesized chunk gets 12 ms linear edge
//! fades, so a join with a gap never clicks.

use crate::models::qwen_codec::{self, Codec};
use crate::models::qwen_tts::{self, Event, Prompt, QwenTts, Sampling, Voice, GROUPS};
use crate::vk::Device;
use crate::Error;
use std::path::Path;

pub const SAMPLE_RATE: u32 = qwen_codec::SR;
/// Edge fade of every synthesized chunk (samples at 24 kHz: 12 ms).
pub const FADE: usize = 288;
/// Longest phrase gap a request may ask for.
pub const MAX_GAP_S: f32 = 10.0;

/// The built-in voices: (name, prompt bytes). p231: VCTK p231 (CC BY 4.0, CSTR VCTK Corpus, Yamagishi,
/// Veaux, MacDonald, University of Edinburgh), utterances 003 and 004.
pub const VOICES: [(&str, &[u8]); 1] = [("p231", include_bytes!("../../voices/p231.prompt.safetensors"))];

pub fn voice(name: &str) -> Result<Voice, Error> {
    let (_, b) = VOICES.iter().find(|(n, _)| *n == name).ok_or_else(|| Error::Input(format!("speak: unknown voice {name} (p231)")))?;
    Voice::from_bytes(b)
}

#[derive(Clone, Debug, PartialEq)]
pub enum Chunk { Say(String), Gap(f32) }

fn parse_time(t: &str) -> Option<f32> {
    let t = t.trim();
    let v = if let Some(x) = t.strip_suffix("ms") { x.trim().parse::<f32>().ok()? / 1000.0 } else { t.strip_suffix('s')?.trim().parse::<f32>().ok()? };
    (v.is_finite() && (0.0..=MAX_GAP_S).contains(&v)).then_some(v)
}

/// The chunks of a request's text, in order.
pub fn chunks(text: &str) -> Result<Vec<Chunk>, Error> {
    let mut out = Vec::new();
    let mut rest = text;
    while !rest.is_empty() {
        let (before, gap, after) = match rest.find("<break") {
            Some(i) => {
                let end = rest[i..].find("/>").ok_or_else(|| Error::Input("speak: <break without />".into()))? + i;
                let tag = &rest[i + 6..end];
                let t = tag.split("time=").nth(1).map(|x| x.trim().trim_matches(|c| c == '"' || c == '\'')).and_then(parse_time)
                    .ok_or_else(|| Error::Input(format!("speak: <break{tag}/> needs time=\"Nms\" or \"Ns\" up to {MAX_GAP_S} s")))?;
                (&rest[..i], Some(t), &rest[end + 2..])
            }
            None => (rest, None, ""),
        };
        for s in sentences(before) { out.push(Chunk::Say(s)); }
        if let Some(t) = gap { out.push(Chunk::Gap(t)); }
        rest = after;
    }
    Ok(out)
}

/// Normalised sentences of a stretch of text (no gaps inside).
pub fn sentences(text: &str) -> Vec<String> {
    let mut t = String::with_capacity(text.len());
    let mut dots = 0;
    for c in text.chars().chain(std::iter::once('\0')) {
        if c == '.' { dots += 1; continue; }
        if dots >= 2 { t.push('\u{2026}'); } else if dots == 1 { t.push('.'); }
        dots = 0;
        if c != '\0' { t.push(c); }
    }
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut it = t.chars().peekable();
    while let Some(c) = it.next() {
        cur.push(c);
        if matches!(c, '.' | '!' | '?') && it.peek().is_some_and(|n| n.is_whitespace()) {
            push_sentence(&mut out, &cur);
            cur.clear();
        }
    }
    push_sentence(&mut out, &cur);
    out
}

fn push_sentence(out: &mut Vec<String>, s: &str) {
    let s = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if s.chars().any(|c| c.is_alphanumeric()) { out.push(s); }
}

/// 12 ms linear fades at both ends.
pub fn fade_edges(v: &mut [f32]) {
    let n = FADE.min(v.len() / 2);
    for i in 0..n {
        let g = i as f32 / n as f32;
        v[i] *= g;
        let j = v.len() - 1 - i;
        v[j] *= g;
    }
}

/// Re-rolls of a sentence that passes its frame bound without EOS (then it ends at the bound).
pub const REROLLS: u32 = 2;

/// The seed of sentence `i` of a request seeded `seed` whose sentence batch starts at chunk `index0`
/// (the ladder every speak path uses, so a request repeats however it is cut into batches).
pub fn sentence_seed(seed: u64, index0: usize, i: usize) -> u32 { (seed.wrapping_add(index0 as u64) as u32).wrapping_add((i as u32).wrapping_mul(0x9E37_79B9)) }

/// The frame bound of a sentence: BOUND_X times the frames the voice's own prompt spends per character
/// of its transcript, times the sentence's characters, plus BOUND_PAD frames (a short sentence's onset
/// and tail), within the cache. Speech at the voice's pace lands near 1x; a sequence past the bound is
/// not reading the text any more (the model's run-on: it never emits EOS).
pub fn max_frames(voice: &Voice, text: &str) -> usize {
    let per_char = voice.ref_code.len() as f64 / voice.ref_text.chars().count().max(1) as f64;
    ((BOUND_X * per_char * text.chars().count() as f64).ceil() as usize + BOUND_PAD).min(qwen_tts::CTX - 200)
}
pub const BOUND_X: f64 = 2.0;
pub const BOUND_PAD: usize = 25;

/// The talker and the codec.
pub struct Speaker { pub tts: QwenTts, pub codec: Codec }

/// Frame buckets of the codec programs (a sentence decodes in pieces of the largest, after LEFT).
pub const CODEC_BUCKETS: [u32; 2] = [64, 160];

impl Speaker {
    pub fn load(dev: &mut Device, model_dir: &Path, tts_blob: &Path, codec_blob: &Path, slice_ms: f64) -> Result<Speaker, Error> {
        let tts = QwenTts::load(dev, model_dir, tts_blob, slice_ms, qwen_tts::SLOTS)?;
        // f32 FMA by default; QWEN_CODEC_SPLIT=1 runs the split GEMM form where the device has the
        // matrix units: MEASURED 22 percent less codec GPU time, but its GEMM keys tune for about 40
        // minutes on the 860M at the first load after every source change (records are keyed by
        // SRC_HASH), a stall the first speak request of a deploy would wait through
        let split = dev.caps().has_k1() && std::env::var_os("QWEN_CODEC_SPLIT").is_some();
        let codec = Codec::load(dev, codec_blob, &CODEC_BUCKETS, slice_ms, split)?;
        Ok(Speaker { tts, codec })
    }
    pub fn gpu_s(&self) -> f64 { self.tts.gpu_s + self.codec.gpu_s }
    pub fn max_slice_ms(&self) -> f64 { self.tts.max_slice_ms.max(self.codec.max_slice_ms) }

    /// Speak up to SLOTS sentences together, sentence i on seeds[i]; `on_audio(i, samples, gpu_s)`
    /// gets sentence i's faded samples in sentence order, each as soon as it and every earlier one are
    /// decoded (gpu_s: the talker's and codec's GPU seconds so far). `halt()` is asked after every
    /// frame: true stops the batch there (the sentences not yet handed over are dropped).
    #[allow(clippy::too_many_arguments)]
    pub fn say(&mut self, dev: &mut Device, voice: &Voice, lang: Option<u32>, texts: &[String], seeds: &[u32], temperature: f32,
        mut halt: impl FnMut() -> bool, mut on_audio: impl FnMut(usize, Vec<f32>, f64) -> Result<(), Error>) -> Result<(), Error> {
        if seeds.len() != texts.len() { return Err(Error::Input("speak: one seed per sentence".into())); }
        let t0 = std::time::Instant::now();
        let prompts: Vec<Prompt> = texts.iter().map(|t| qwen_tts::prompt(&self.tts.weights, &self.tts.tokenizer, voice, t, lang)).collect::<Result<_, _>>()?;
        let prompt_s = t0.elapsed().as_secs_f64();
        let mut codec_s = 0.0;
        let mut nf = 0usize;
        let samp: Vec<Sampling> = texts.iter().zip(seeds).map(|(t, &seed)| Sampling { temperature, seed, max_frames: max_frames(voice, t), rerolls: REROLLS }).collect();
        let mut done: Vec<Option<Vec<[u32; GROUPS]>>> = vec![None; texts.len()];
        let mut next = 0;
        let mut err = None;
        let (tts, codec) = (&mut self.tts, &mut self.codec);
        let ctx = voice.ref_code.clone();
        let trace = std::env::var_os("QWEN_TTS_PROFILE").is_some();
        tts.generate_with(dev, &prompts, &samp, |_, e| {
            if let Event::Frame { .. } = e { nf += 1; }
            if trace { if let Event::Reroll { s, attempt, frames } = e { eprintln!("qwen-tts: sentence {s} passed {frames} frames without EOS: attempt {attempt}"); } }
            !halt()
        }, |dev, s, codes, end, tg| {
            if trace { eprintln!("qwen-tts: sentence {s}: {} frames ({end:?}), cap {}", codes.len(), samp[s].max_frames); }
            done[s] = Some(codes);
            while next < done.len() {
                let Some(c) = done[next].take() else { break };
                let tc = std::time::Instant::now();
                let mut w = match codec.decode(dev, &ctx, &c) { Ok(w) => w, Err(e) => { err = Some(e); return false; } };
                codec_s += tc.elapsed().as_secs_f64();
                fade_edges(&mut w);
                if let Err(e) = on_audio(next, w, tg + codec.gpu_s) { err = Some(e); return false; }
                next += 1;
            }
            true
        })?;
        if trace { eprintln!("qwen-tts: batch of {}: prompt {prompt_s:.3} s, codec {codec_s:.3} s, {nf} frames, total {:.3} s", texts.len(), t0.elapsed().as_secs_f64()); }
        match err { Some(e) => Err(e), None => Ok(()) }
    }

    pub fn backend(&self, dev: &Device) -> crate::backend::Backend {
        let mut pipes: Vec<&crate::vk::Pipeline> = self.tts.prefill.prog.pipelines().iter().collect();
        for f in &self.tts.frames { pipes.extend(f.prog.pipelines()); }
        for p in &self.codec.progs { pipes.extend(p.prog.pipelines()); }
        let addr = blake3::hash(&[self.tts.weights.address, self.codec.weights.address].concat());
        crate::backend::Backend::derive(addr.as_bytes(), &format!("{}+{}", self.tts.weights.quant().precision(), self.codec.weights.precision()), "voice=p231 top_k=50 rep=1.05", &pipes, dev.facts())
    }

    pub fn free(self, dev: &mut Device) { self.tts.free(dev); self.codec.free(dev); }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn front_end() {
        assert_eq!(sentences("Well... that was it. Next up!  Stay."), vec!["Well\u{2026} that was it.", "Next up!", "Stay."]);
        assert_eq!(sentences("A. ... . B"), vec!["A.", "B"]);
        assert_eq!(chunks("One. <break time=\"600ms\"/> Two.").unwrap(), vec![Chunk::Say("One.".into()), Chunk::Gap(0.6), Chunk::Say("Two.".into())]);
        assert_eq!(chunks("x <break time='1.5s'/>").unwrap(), vec![Chunk::Say("x".into()), Chunk::Gap(1.5)]);
        assert!(chunks("x <break time=\"99s\"/>").is_err());
        assert!(chunks("x <break>").is_err());
        let mut v = vec![1f32; 1000];
        fade_edges(&mut v);
        assert_eq!((v[0], v[999], v[500]), (0.0, 0.0, 1.0));
    }
    #[test]
    fn bounds_and_seeds() {
        let v = voice("p231").unwrap();
        // the bound grows with the text and stays inside the cache
        let (a, b) = (max_frames(&v, "Next up."), max_frames(&v, "Coming up next\u{2026} something warm from Lisbon: Carlos Paredes, on the guitarra."));
        assert!(a > BOUND_PAD && b > 2 * a && max_frames(&v, &"x".repeat(5000)) == qwen_tts::CTX - 200, "{a} {b}");
        // a batch's ladder: the daemon's seeds for sentence k of the batch at chunk index0
        assert_eq!(sentence_seed(21, 0, 0), 21);
        assert_eq!(sentence_seed(21, 2, 1), 23u32.wrapping_add(0x9E37_79B9));
        // a re-roll leaves the ladder
        let ladder: Vec<u32> = (0..64).map(|k| sentence_seed(21, 0, k)).collect();
        for a in 1..=REROLLS { for &s in &ladder { assert!(!ladder.contains(&qwen_tts::reroll_seed(s, a))); } }
        assert_eq!(qwen_tts::reroll_seed(77, 0), 77);
    }
}
