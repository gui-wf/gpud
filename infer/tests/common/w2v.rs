//! wav2vec2 fixtures from the pinned generator `tools/wav2vec2_ref.py` (directory in
//! SPIRIVIA_INFER_FIXTURES). A fixture whose generator CRC differs from the generator in this tree is
//! refused (stale). Floats from the reference arrive as IEEE bit patterns.
#![allow(dead_code)]
use spirivia_infer::models::align::{self, Aligned, Dict, Emission, SegIn, SegOut, Word};
use std::path::PathBuf;

pub fn crc32(data: &[u8]) -> u32 {
    let mut table = [0u32; 256];
    for i in 0..256u32 {
        let mut c = i;
        for _ in 0..8 { c = if c & 1 != 0 { 0xEDB88320 ^ (c >> 1) } else { c >> 1 }; }
        table[i as usize] = c;
    }
    let mut c = 0xFFFF_FFFFu32;
    for b in data { c = table[((c ^ *b as u32) & 0xFF) as usize] ^ (c >> 8); }
    c ^ 0xFFFF_FFFF
}

pub fn generator_crc() -> u32 {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tools/wav2vec2_ref.py");
    crc32(&std::fs::read(p).expect("generator source"))
}

pub fn split_generator_crc() -> u32 {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tools/wav2vec2_split_ref.py");
    crc32(&std::fs::read(p).expect("split generator source"))
}

pub fn dir() -> PathBuf {
    PathBuf::from(std::env::var("SPIRIVIA_INFER_FIXTURES").expect("SPIRIVIA_INFER_FIXTURES must name the wav2vec2 fixture directory (tools/wav2vec2_ref.py output)"))
}

/// The checkpoint the generator verified against the model whisperx loads.
pub fn checkpoint() -> PathBuf {
    std::env::var("SPIRIVIA_W2V_CHECKPOINT").map(PathBuf::from).unwrap_or_else(|_| {
        PathBuf::from(std::env::var("HOME").unwrap()).join(".cache/huggingface/hub/models--jonatasgrosman--wav2vec2-large-xlsr-53-portuguese/snapshots/66153c537449086b14c100226b65a7cfa32b9bd0/model.safetensors")
    })
}

pub fn f64_bits(v: &serde_json::Value) -> Option<f64> {
    v.as_str().map(|s| f64::from_bits(u64::from_str_radix(s, 16).expect("bits")))
}

pub struct AlignFix {
    pub tag: String,
    pub audio: Vec<f32>,
    pub dict: Dict,
    pub segs: Vec<SegIn>,
    pub spans: Vec<Vec<(usize, usize)>>,
    /// reference emissions, one per segment the model ran on, in order
    pub ems: Vec<Emission>,
    pub expect: Aligned,
}

fn words(v: &serde_json::Value) -> Vec<Word> {
    v.as_array().unwrap().iter().map(|w| Word { word: w["word"].as_str().unwrap().into(), start: f64_bits(&w["start"]), end: f64_bits(&w["end"]), score: f64_bits(&w["score"]) }).collect()
}

pub fn load_align(tag: &str) -> AlignFix {
    let d = dir();
    let doc: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(d.join(format!("align_{tag}.json"))).expect("fixture json")).unwrap();
    assert_eq!(doc["generator_crc32"].as_u64().unwrap() as u32, generator_crc(), "stale fixture align_{tag}: generator CRC differs");
    let raw = std::fs::read(d.join(format!("align_{tag}.f32"))).unwrap();
    let audio: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    assert_eq!(audio.len() as u64, doc["audio_samples"].as_u64().unwrap());
    let dict: Dict = doc["dictionary"].as_object().unwrap().iter().map(|(k, v)| (k.clone(), v.as_i64().unwrap())).collect();
    let segs = doc["segments_in"].as_array().unwrap().iter().map(|s| SegIn { start: f64_bits(&s["start"]).unwrap(), end: f64_bits(&s["end"]).unwrap(), text: s["text"].as_str().unwrap().into() }).collect();
    let spans = doc["sentence_spans"].as_array().unwrap().iter().map(|ss| ss.as_array().unwrap().iter().map(|p| (p[0].as_u64().unwrap() as usize, p[1].as_u64().unwrap() as usize)).collect()).collect();
    let emb = std::fs::read(d.join(format!("align_{tag}.em.safetensors"))).unwrap();
    let st = safetensors::SafeTensors::deserialize(&emb).unwrap();
    let n = doc["emitted"].as_u64().unwrap() as usize;
    let ems = (0..n).map(|i| {
        let t = st.tensor(&format!("em{i}")).unwrap();
        let sh = t.shape();
        Emission { frames: sh[0], vocab: sh[1], data: t.data().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() }
    }).collect();
    let segments = doc["segments_out"].as_array().unwrap().iter().map(|s| SegOut { text: s["text"].as_str().unwrap().into(), start: f64_bits(&s["start"]).unwrap(), end: f64_bits(&s["end"]).unwrap(), words: words(&s["words"]) }).collect();
    let expect = Aligned { segments, word_segments: words(&doc["word_segments"]) };
    AlignFix { tag: tag.into(), audio, dict, segs, spans, ems, expect }
}

/// Every `align_<tag>.json` in the fixture directory with the given thread suffix ("" or ".t4").
pub fn align_tags(suffix: &str) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(dir()).unwrap().filter_map(|e| {
        let n = e.unwrap().file_name().into_string().unwrap();
        let t = n.strip_prefix("align_")?.strip_suffix(".json")?.to_string();
        let base_ok = if suffix.is_empty() { !t.contains('.') } else { t.ends_with(suffix) };
        base_ok.then_some(t)
    }).collect();
    v.sort();
    v
}

/// Reference emissions mapped to segment indices (the model ran on each `Prep::Run` in order).
pub fn ems_by_segment(preps: &[align::Prep], ems: &[Emission]) -> Vec<Option<Emission>> {
    let mut it = ems.iter();
    let out: Vec<Option<Emission>> = preps.iter().map(|p| match p { align::Prep::Run { .. } => Some(it.next().expect("fewer emissions than runnable segments").clone()), align::Prep::Keep => None }).collect();
    assert!(it.next().is_none(), "more emissions than runnable segments");
    out
}

/// Word-level comparison of two alignments: (words, words whose text differs, start/end shift stats).
#[derive(Debug, Default, Clone)]
pub struct WordDiff { pub words: usize, pub text_diff: usize, pub time_diff: usize, pub score_diff: usize, pub max_shift_s: f64, pub mean_shift_s: f64, pub presence_diff: usize }

pub fn diff_words(a: &[Word], b: &[Word]) -> WordDiff {
    let mut d = WordDiff { words: a.len().max(b.len()), ..Default::default() };
    if a.len() != b.len() { d.text_diff = a.len().abs_diff(b.len()); }
    let mut sum = 0.0;
    let mut n = 0usize;
    for (x, y) in a.iter().zip(b) {
        if x.word != y.word { d.text_diff += 1; }
        if x.start.is_some() != y.start.is_some() || x.end.is_some() != y.end.is_some() { d.presence_diff += 1; continue; }
        let mut differs = false;
        for (p, q) in [(x.start, y.start), (x.end, y.end)] {
            if let (Some(p), Some(q)) = (p, q) {
                let s = (p - q).abs();
                if p.to_bits() != q.to_bits() { differs = true; }
                d.max_shift_s = d.max_shift_s.max(s);
                sum += s;
                n += 1;
            }
        }
        if differs { d.time_diff += 1; }
        if x.score.map(f64::to_bits) != y.score.map(f64::to_bits) { d.score_diff += 1; }
    }
    d.mean_shift_s = if n > 0 { sum / n as f64 } else { 0.0 };
    d
}
