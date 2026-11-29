//! Parakeet fixtures: goldens from the pinned generator `tools/parakeet_ref.py` (SPIRIVIA_INFER_FIXTURES;
//! refused when the generator CRC differs from this tree's), the canary WAVs (SPIRIVIA_PARAKEET_DATA),
//! NeMo production outputs from `tools/parakeet_nemo.py` (SPIRIVIA_PARAKEET_NEMO), the packed blob
//! (SPIRIVIA_PARAKEET_BLOB) and the tokenizer of the pinned revision.
#![allow(dead_code)]
use spirivia_infer::blob::Blob;
use std::collections::HashMap;
use std::path::PathBuf;

pub use super::nem_crc::crc32;

pub fn generator_crc() -> u32 { crc32(&std::fs::read(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tools/parakeet_ref.py")).expect("generator source")) }
pub fn dir() -> PathBuf { PathBuf::from(std::env::var("SPIRIVIA_INFER_FIXTURES").expect("SPIRIVIA_INFER_FIXTURES: the tools/parakeet_ref.py output directory")) }
pub fn data() -> PathBuf { PathBuf::from(std::env::var("SPIRIVIA_PARAKEET_DATA").expect("SPIRIVIA_PARAKEET_DATA: the canary WAV directory")) }
pub fn nemo_dir() -> PathBuf { PathBuf::from(std::env::var("SPIRIVIA_PARAKEET_NEMO").expect("SPIRIVIA_PARAKEET_NEMO: the tools/parakeet_nemo.py output directory")) }
pub fn wav(id: &str) -> Vec<f32> { spirivia_infer::models::read_wav(data().join(format!("{id}.wav")).to_str().unwrap()).expect("wav") }
pub fn snapshot() -> PathBuf {
    PathBuf::from(std::env::var("HF_HOME").unwrap_or_else(|_| format!("{}/.cache/huggingface", std::env::var("HOME").unwrap())))
        .join(format!("hub/models--nvidia--parakeet-tdt-0.6b-v3/snapshots/{}", spirivia_infer::models::parakeet::REVISION))
}
pub fn blob() -> Blob { Blob::open(&PathBuf::from(std::env::var("SPIRIVIA_PARAKEET_BLOB").expect("SPIRIVIA_PARAKEET_BLOB: pack-parakeet output"))).expect("blob") }
pub fn vocab() -> spirivia_infer::models::parakeet::Vocab { spirivia_infer::models::parakeet::Vocab::load(&snapshot().join("tokenizer.json")).expect("tokenizer") }

pub struct Golden { pub meta: HashMap<String, String>, pub t: HashMap<String, (Vec<usize>, Vec<f32>)>, pub t64: HashMap<String, Vec<f64>>, pub i64s: HashMap<String, (Vec<usize>, Vec<i64>)> }

impl Golden {
    pub fn load(id: &str) -> Golden {
        let p = dir().join(format!("{id}.st"));
        let bytes = std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
        let (_, md) = safetensors::SafeTensors::read_metadata(&bytes).expect("header");
        let meta: HashMap<String, String> = md.metadata().clone().unwrap_or_default();
        let crc: u32 = meta.get("generator_crc32").expect("generator_crc32").parse().unwrap();
        assert_eq!(crc, generator_crc(), "{}: stale fixture (generator CRC {crc:08x}, tree {:08x})", p.display(), generator_crc());
        let st = safetensors::SafeTensors::deserialize(&bytes).unwrap();
        let (mut t, mut t64, mut i64s) = (HashMap::new(), HashMap::new(), HashMap::new());
        for (n, v) in st.tensors() {
            match v.dtype() {
                safetensors::Dtype::F64 => { t64.insert(n.to_string(), v.data().chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect()); }
                safetensors::Dtype::I64 => { i64s.insert(n.to_string(), (v.shape().to_vec(), v.data().chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect())); }
                _ => { t.insert(n.to_string(), (v.shape().to_vec(), v.data().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())); }
            }
        }
        Golden { meta, t, t64, i64s }
    }
    pub fn get(&self, n: &str) -> &[f32] { &self.t.get(n).unwrap_or_else(|| panic!("golden lacks {n}")).1 }
    pub fn get64(&self, n: &str) -> &[f64] { self.t64.get(n).unwrap_or_else(|| panic!("golden lacks f64 {n}")) }
    pub fn rows(&self, n: &str) -> usize { self.t[n].0[0] }
    /// (frame, token, duration, emitted) per greedy step
    pub fn trace(&self) -> Vec<(u32, u32, u32, bool)> { self.i64s["trace"].1.chunks(4).map(|c| (c[0] as u32, c[1] as u32, c[2] as u32, c[3] != 0)).collect() }
    pub fn enc_len(&self) -> u32 { self.meta["enc_len"].parse().unwrap() }
}

/// (max abs, rms) of a - exact
pub fn err64(a: &[f32], x: &[f64]) -> (f64, f64) {
    assert_eq!(a.len(), x.len());
    let mut m = 0f64; let mut s = 0f64;
    for (v, y) in a.iter().zip(x) { let d = (*v as f64 - y).abs(); m = m.max(d); s += d * d; }
    (m, (s / a.len().max(1) as f64).sqrt())
}

/// NeMo output JSON: tokens [[id, frame, dur]] and words [(word, start, end)].
pub fn nemo(id: &str, att: &str) -> (Vec<(u32, u32, u32)>, Vec<(String, f64, f64)>) {
    let p = nemo_dir().join(format!("{id}.nemo.{att}.json"));
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))).unwrap();
    let t = v["tokens"].as_array().unwrap().iter().map(|x| (x[0].as_u64().unwrap() as u32, x[1].as_u64().unwrap() as u32, x[2].as_u64().unwrap() as u32)).collect();
    let w = v["words"].as_array().unwrap().iter().map(|x| (x["word"].as_str().unwrap().to_string(), x["start"].as_f64().unwrap(), x["end"].as_f64().unwrap())).collect();
    (t, w)
}
