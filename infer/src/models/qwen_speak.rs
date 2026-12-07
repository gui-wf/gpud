//! `speak` on Qwen3-TTS: the text front end (chunks and phrase gaps), the built-in voices and the
//! talker + codec pair that turns a batch of sentences into audio, generated together so every weight
//! read serves all of them.
//!
//! Front end: "..." (two or more dots, or U+2026) is a hesitation: the words before it end on a comma
//! and an exact HESITATION_S of silence follows. The model's own U+2026 hesitation fills that pause
//! with 0.1 to 0.3 s of broadband hiss (4 to 12 kHz, MEASURED in int8 and f16), so the pause is never
//! left to it. The text splits into sentences after . ! ? followed by white space;
//! a chunk with no letter or digit is never synthesized. An explicit phrase gap, `<break time="600ms"/>`
//! (or "1.2s"), becomes exact silence of that length; every synthesized chunk gets 12 ms linear edge
//! fades, so a join with a gap never clicks.

use crate::models::qwen_codec::{self, Codec};
use crate::models::qwen_tts::{self, Prompt, QwenTts, Sampling, Voice, GROUPS};
use crate::vk::Device;
use crate::Error;
use std::path::Path;

pub const SAMPLE_RATE: u32 = qwen_codec::SR;
/// Edge fade of every synthesized chunk (samples at 24 kHz: 12 ms).
pub const FADE: usize = 288;
/// Longest phrase gap a request may ask for.
pub const MAX_GAP_S: f32 = 10.0;
/// The silence a "..." hesitation becomes.
pub const HESITATION_S: f32 = 0.35;

/// The built-in voices: (name, prompt bytes). p231: VCTK p231 (CC BY 4.0, CSTR VCTK Corpus, Yamagishi,
/// Veaux, MacDonald, University of Edinburgh), utterances 003 and 004. porto-u: Mozilla Common Voice
/// 17 pt clip common_voice_pt_37116060 (CC0-1.0), a speaker from Porto. Each prompt was made by the
/// reference's create_voice_clone_prompt; its metadata carries the transcript, source and licence.
pub const VOICES: [(&str, &[u8]); 2] = [
    ("p231", include_bytes!("../../voices/p231.prompt.safetensors")),
    ("porto-u", include_bytes!("../../voices/porto-u.prompt.safetensors")),
];

/// `voice` "auto": the voice of the language (codec language id): Portuguese speaks in porto-u,
/// everything else in p231.
pub const AUTO: &str = "auto";
pub fn voice_for(name: &str, lang: Option<u32>) -> &str {
    if name != AUTO { return name; }
    if lang == qwen_tts::language_id("portuguese").ok().flatten() { "porto-u" } else { "p231" }
}

pub fn voice(name: &str) -> Result<Voice, Error> {
    let (_, b) = VOICES.iter().find(|(n, _)| *n == name)
        .ok_or_else(|| Error::Input(format!("speak: unknown voice {name} ({}, or {AUTO}: by language)", VOICES.map(|v| v.0).join(", "))))?;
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
        hesitations(before, &mut out);
        if let Some(t) = gap { out.push(Chunk::Gap(t)); }
        rest = after;
    }
    Ok(out)
}

/// The chunks of a stretch of text without breaks: its sentences, each "..." a comma and a HESITATION_S
/// gap (only between words: none leads or trails).
fn hesitations(text: &str, out: &mut Vec<Chunk>) {
    let mut parts = Vec::new();
    let (mut cur, mut dots) = (String::new(), 0);
    for c in text.chars().chain(std::iter::once('\0')) {
        if c == '.' { dots += 1; continue; }
        if dots >= 2 || c == '\u{2026}' { parts.push(std::mem::take(&mut cur)); } else if dots == 1 { cur.push('.'); }
        dots = 0;
        if c != '\0' && c != '\u{2026}' { cur.push(c); }
    }
    parts.push(cur);
    let words = |p: &String| p.chars().any(|c| c.is_alphanumeric());
    for (k, part) in parts.iter().enumerate() {
        let mut ss = sentences(part);
        let more = parts[k + 1..].iter().any(words);
        // words before a hesitation end on a comma, before a trailing one on a full stop
        if k + 1 < parts.len() { if let Some(l) = ss.last_mut() { if l.ends_with(char::is_alphanumeric) { l.push(if more { ',' } else { '.' }); } } }
        for s in ss { out.push(Chunk::Say(s)); }
        if more && matches!(out.last(), Some(Chunk::Say(_))) { out.push(Chunk::Gap(HESITATION_S)); }
    }
}

/// Normalised sentences of a stretch of text (no gaps or hesitations inside).
pub fn sentences(t: &str) -> Vec<String> {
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

/// Streaming: a sentence's chunk k is decoded once STREAM_PLAN[k] frames are past the one before (the
/// last entry repeats; a fixed plan, so a request's audio does not depend on timing: a paused request
/// resumes on the same samples). The codec halves read LM_LEFT and VOC_LEFT frames before a chunk
/// (qwen_codec::decode_chunk). Why this ladder, from MEASURED warm costs on the 860M: a frame takes
/// about 60 ms of wall for 80 ms of audio and a chunk about 0.14 s of codec, so a chunk adds lead only
/// above about 7 frames, and a 16-frame chunk needs about 1.1 s in hand. 4 then 16 (TTFA 0.65 s) left
/// a 0.5 to 0.6 s underrun after the first chunk on every link; three chunks of 12 build the lead.
pub const STREAM_PLAN: [usize; 4] = [12, 12, 12, 16];
pub fn stream_chunk(k: usize) -> usize { STREAM_PLAN[k.min(STREAM_PLAN.len() - 1)] }
pub const STREAM_MAX: usize = 16;
/// Lead (seconds of audio handed over ahead of the wall clock since the first) above which the next
/// sentence prefills between frames, so its first frame follows the last frame of the one before.
/// Above what a 12-frame chunk needs in hand (about 0.86 s): at 0.5 the prefill ran inside the first
/// chunk's lead and the second chunk came 36 to 68 ms late (MEASURED, two-sentence links).
pub const LOOKAHEAD_S: f64 = 1.0;

pub fn fade_in(v: &mut [f32]) { let n = FADE.min(v.len()); for (i, x) in v[..n].iter_mut().enumerate() { *x *= i as f32 / FADE as f32; } }
pub fn fade_out(v: &mut [f32]) { let n = FADE.min(v.len()); let l = v.len(); for i in 0..n { v[l - 1 - i] *= i as f32 / FADE as f32; } }

impl Speaker {
    pub fn load(dev: &mut Device, model_dir: &Path, tts_blob: &Path, codec_blob: &Path, slice_ms: f64) -> Result<Speaker, Error> {
        let tts = QwenTts::load(dev, model_dir, tts_blob, slice_ms, 1)?;
        // f32 FMA by default; QWEN_CODEC_SPLIT=1 runs the split GEMM form where the device has the
        // matrix units: MEASURED 22 percent less codec GPU time, but its GEMM keys tune for about 40
        // minutes on the 860M at the first load after every source change (records are keyed by
        // SRC_HASH), a stall the first speak request of a deploy would wait through
        let split = dev.caps().has_k1() && std::env::var_os("QWEN_CODEC_SPLIT").is_some();
        let mut codec = Codec::load(dev, codec_blob, &[], slice_ms, split)?;
        let vl = qwen_codec::VOC_LEFT as u32;
        let mut voc: Vec<u32> = STREAM_PLAN.iter().map(|&n| vl + n as u32).collect();
        voc.sort_unstable();
        voc.dedup();
        codec.load_stream(dev, qwen_codec::LM_LEFT as u32, STREAM_MAX as u32, &voc, slice_ms)?;
        Ok(Speaker { tts, codec })
    }
    pub fn gpu_s(&self) -> f64 { self.tts.gpu_s + self.codec.gpu_s }
    pub fn max_slice_ms(&self) -> f64 { self.tts.max_slice_ms.max(self.codec.max_slice_ms) }

    /// Speak sentences one after another, sentence i on seeds[i], streamed: `on_audio(i, samples,
    /// last, gpu_s)` gets each chunk of sentence i as soon as it is decoded (on the STREAM_PLAN
    /// ladder), `last` on the sentence's final chunk (gpu_s: the talker's and codec's
    /// GPU seconds so far). The first `skip` samples of sentence 0 are not handed over (a resumed
    /// request). `halt()` is asked after every frame and prefill run: true stops there.
    /// A sentence's 12 ms edge fades are on its first and last chunk.
    /// A sentence that passes its frame bound ends there: audio already heard cannot be re-rolled.
    #[allow(clippy::too_many_arguments)]
    pub fn say(&mut self, dev: &mut Device, voice: &Voice, lang: Option<u32>, texts: &[String], seeds: &[u32], temperature: f32, skip: usize,
        mut halt: impl FnMut() -> bool, mut on_audio: impl FnMut(usize, Vec<f32>, bool, f64) -> Result<(), Error>) -> Result<(), Error> {
        if seeds.len() != texts.len() { return Err(Error::Input("speak: one seed per sentence".into())); }
        let t0 = std::time::Instant::now();
        let trace = std::env::var_os("QWEN_TTS_PROFILE").is_some();
        let prompts: Vec<Prompt> = texts.iter().map(|t| qwen_tts::prompt(&self.tts.weights, &self.tts.tokenizer, voice, t, lang)).collect::<Result<_, _>>()?;
        if trace { eprintln!("qwen-tts: {} prompts {:.3} s", texts.len(), t0.elapsed().as_secs_f64()); }
        let samp: Vec<Sampling> = texts.iter().zip(seeds).map(|(t, &seed)| Sampling { temperature, seed, max_frames: max_frames(voice, t), rerolls: 0 }).collect();
        let (tts, codec) = (&mut self.tts, &mut self.codec);
        // the wall clock of what was handed over: (first audio, seconds of audio since)
        let mut heard: Option<(std::time::Instant, f64)> = None;
        let lead = |h: &Option<(std::time::Instant, f64)>| h.map_or(f64::NEG_INFINITY, |(t, a)| a - t.elapsed().as_secs_f64());
        let mut ahead: Option<qwen_tts::Seq> = None;
        for i in 0..texts.len() {
            let p = &prompts[i];
            let tp = std::time::Instant::now();
            let mut s = match ahead.take() { Some(s) => s, None => tts.seq(dev, i % 2, p, samp[i])? };
            while !QwenTts::seq_ready(&s, p) {
                tts.seq_prefill(dev, &mut s, p)?;
                if halt() { return Ok(()); }
            }
            let prefill_s = tp.elapsed().as_secs_f64();
            let mut codes: Vec<[u32; GROUPS]> = Vec::new();
            let mut done = 0;
            let mut chunk_k = 0;
            let mut skip_left = if i == 0 { skip } else { 0 };
            let (mut codec_s, tg) = (0.0, std::time::Instant::now());
            loop {
                let o = tts.seq_frame(dev, &mut s, p)?;
                if let Some(c) = o.codes { codes.push(c); }
                let ended = o.end.is_some();
                // decode every chunk the plan has ready (at the end, the rest in chunks of at most STREAM_MAX)
                loop {
                    let want = stream_chunk(chunk_k);
                    let have = codes.len() - done;
                    if !(have > want || (ended && have > 0)) { break; }
                    let to = done + have.min(want);
                    let last = ended && to == codes.len();
                    let tc = std::time::Instant::now();
                    let mut before = voice.ref_code.clone();
                    before.extend_from_slice(&codes[..done]);
                    let mut w = codec.decode_chunk(dev, &before, &codes[done..to], qwen_codec::LM_LEFT, qwen_codec::VOC_LEFT)?;
                    codec_s += tc.elapsed().as_secs_f64();
                    if done == 0 { fade_in(&mut w); }
                    if last { fade_out(&mut w); }
                    done = to;
                    chunk_k += 1;
                    let k = skip_left.min(w.len());
                    skip_left -= k;
                    let w = w.split_off(k);
                    let secs = w.len() as f64 / SAMPLE_RATE as f64;
                    heard = Some(heard.map_or((std::time::Instant::now(), secs), |(t, a)| (t, a + secs)));
                    on_audio(i, w, last, tts.gpu_s + codec.gpu_s)?;
                }
                if ended && done == codes.len() {
                    if codes.is_empty() { on_audio(i, Vec::new(), true, tts.gpu_s + codec.gpu_s)?; }
                    break;
                }
                // the next sentence prefills a run at a time while what was handed over keeps ahead
                if i + 1 < texts.len() && lead(&heard) > LOOKAHEAD_S {
                    let n = match ahead.take() { Some(n) => n, None => tts.seq(dev, (i + 1) % 2, &prompts[i + 1], samp[i + 1])? };
                    let mut n = n;
                    tts.seq_prefill(dev, &mut n, &prompts[i + 1])?;
                    ahead = Some(n);
                }
                if halt() { return Ok(()); }
            }
            if trace { eprintln!("qwen-tts: sentence {i}: prefill {prefill_s:.3} s (prefix {}), {} frames ({:?}) in {:.3} s, codec {codec_s:.3} s, lead {:.3} s", p.prefix, codes.len(), s.end, tg.elapsed().as_secs_f64(), lead(&heard)); }
        }
        Ok(())
    }

    pub fn backend(&self, dev: &Device) -> crate::backend::Backend {
        let mut pipes: Vec<&crate::vk::Pipeline> = self.tts.prefill.prog.pipelines().iter().collect();
        for f in &self.tts.frames { pipes.extend(f.prog.pipelines()); }
        for p in self.codec.progs.iter().chain(&self.codec.lm).chain(&self.codec.voc) { pipes.extend(p.prog.pipelines()); }
        let addr = blake3::hash(&[self.tts.weights.address, self.codec.weights.address].concat());
        crate::backend::Backend::derive(addr.as_bytes(), &format!("{}+{}", self.tts.weights.quant().precision(), self.codec.weights.precision()), "voices=p231,porto-u top_k=50 rep=1.05", &pipes, dev.facts())
    }

    pub fn free(self, dev: &mut Device) { self.tts.free(dev); self.codec.free(dev); }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn front_end() {
        let say = |s: &str| Chunk::Say(s.into());
        let h = Chunk::Gap(HESITATION_S);
        assert_eq!(chunks("Well... that was it. Next up!  Stay.").unwrap(), vec![say("Well,"), h.clone(), say("that was it."), say("Next up!"), say("Stay.")]);
        assert_eq!(chunks("A. ... . B").unwrap(), vec![say("A."), h.clone(), say("B")]);
        assert_eq!(chunks("...So\u{2026} no.... ").unwrap(), vec![say("So,"), h.clone(), say("no.")]);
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
        for n in ["p231", "porto-u"] { let v = voice(n).unwrap(); assert!(v.ref_code.len() > 50 && !v.ref_text.is_empty(), "{n}"); }
        assert_eq!(voice_for(AUTO, qwen_tts::language_id("pt-PT").unwrap()), "porto-u");
        assert_eq!(voice_for(AUTO, qwen_tts::language_id("en").unwrap()), "p231");
        assert_eq!(voice_for("p231", qwen_tts::language_id("pt").unwrap()), "p231");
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
