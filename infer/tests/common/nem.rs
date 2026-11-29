//! Nemotron fixtures from the pinned generator `tools/nemotron_ref.py` (directory in
//! SPIRIVIA_INFER_FIXTURES; the canary WAVs in SPIRIVIA_NEMOTRON_DATA). A fixture whose generator CRC
//! differs from the generator in this tree is refused (stale).
#![allow(dead_code)]
use spirivia_infer::blob::Blob;
use std::collections::HashMap;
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
    crc32(&std::fs::read(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tools/nemotron_ref.py")).expect("generator source"))
}

pub fn dir() -> PathBuf { PathBuf::from(std::env::var("SPIRIVIA_INFER_FIXTURES").expect("SPIRIVIA_INFER_FIXTURES: the tools/nemotron_ref.py output directory")) }
pub fn data() -> PathBuf { PathBuf::from(std::env::var("SPIRIVIA_NEMOTRON_DATA").expect("SPIRIVIA_NEMOTRON_DATA: the canary WAV directory")) }
pub fn wav(id: &str) -> Vec<f32> { spirivia_infer::models::read_wav(data().join(format!("{id}.wav")).to_str().unwrap()).expect("wav") }

pub fn checkpoint() -> PathBuf {
    PathBuf::from(std::env::var("HOME").unwrap()).join(format!(".cache/huggingface/hub/models--nvidia--Nemotron-3-Diarization/snapshots/{}/model.safetensors", spirivia_infer::models::nemotron::REVISION))
}

/// The packed blob (packed into the fixture directory on first use).
pub fn blob() -> Blob {
    let p = dir().join("nemotron.blob");
    if !p.exists() { spirivia_infer::models::nemotron::pack(&checkpoint(), &p).expect("pack"); }
    Blob::open(&p).expect("blob")
}

pub struct Golden { pub meta: serde_json::Value, pub t: HashMap<String, (Vec<usize>, Vec<f32>)>, pub t64: HashMap<String, Vec<f64>> }

impl Golden {
    /// `id.cfg.safetensors`; refused when its generator CRC is not this tree's generator.
    pub fn load(id: &str, cfg: &str) -> Golden { Golden::load_path(&dir().join(format!("{id}.{cfg}.safetensors"))) }
    pub fn load_path(p: &std::path::Path) -> Golden {
        let bytes = std::fs::read(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
        let (_, md) = safetensors::SafeTensors::read_metadata(&bytes).expect("header");
        let meta: serde_json::Value = serde_json::from_str(md.metadata().as_ref().and_then(|m| m.get("meta")).expect("meta")).unwrap();
        let crc = meta["generator_crc32"].as_u64().unwrap() as u32;
        let is64 = meta.get("dtype").and_then(|d| d.as_str()) == Some("float64");
        let want = if is64 { crc32(&std::fs::read(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tools/nemotron_f64.py")).unwrap()) } else { generator_crc() };
        assert_eq!(crc, want, "{}: stale fixture (generator CRC {crc:08x}, tree {want:08x})", p.display());
        if is64 { assert_eq!(meta["t1_generator_crc32"].as_u64().unwrap() as u32, generator_crc(), "{}: built on a stale t1 golden", p.display()); }
        let st = safetensors::SafeTensors::deserialize(&bytes).unwrap();
        let mut t = HashMap::new();
        let mut t64 = HashMap::new();
        for (n, v) in st.tensors() {
            if v.dtype() == safetensors::Dtype::F64 {
                t64.insert(n.to_string(), v.data().chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect());
                continue;
            }
            let f: Vec<f32> = v.data().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            t.insert(n.to_string(), (v.shape().to_vec(), f));
        }
        Golden { meta, t, t64 }
    }
    pub fn get(&self, n: &str) -> &[f32] { &self.t.get(n).unwrap_or_else(|| panic!("golden lacks {n}")).1 }
    pub fn get64(&self, n: &str) -> &[f64] { self.t64.get(n).unwrap_or_else(|| panic!("golden lacks f64 {n}")) }
    pub fn has(&self, n: &str) -> bool { self.t.contains_key(n) }
    pub fn rows(&self, n: &str) -> usize { self.t[n].0[0] }
    pub fn steps(&self) -> Vec<(usize, usize)> { self.meta["steps"].as_array().unwrap().iter().map(|s| (s["rows"].as_u64().unwrap() as usize, s["valid_keys"].as_u64().unwrap() as usize)).collect() }
    pub fn segments(&self) -> Vec<(u32, u32, u32)> {
        self.meta["segments"].as_array().unwrap().iter().map(|s| ((s[0].as_f64().unwrap() * 100.0).round() as u32, (s[1].as_f64().unwrap() * 100.0).round() as u32, s[2].as_u64().unwrap() as u32)).collect()
    }
}

/// (max abs, rms) of a - b
pub fn err(a: &[f32], b: &[f32]) -> (f64, f64) {
    assert_eq!(a.len(), b.len());
    let mut m = 0f64; let mut s = 0f64;
    for (x, y) in a.iter().zip(b) { let d = (*x as f64 - *y as f64).abs(); m = m.max(d); s += d * d; }
    (m, (s / a.len().max(1) as f64).sqrt())
}

pub fn sig(x: f32) -> f32 { 1.0 / (1.0 + (-x).exp()) }

/// Frame decisions (sigmoid > 0.5 on valid frames) that differ, and those whose reference margin
/// |logit| exceeds `margin`.
pub fn flips(r: &[f32], d: &[f32], valid: usize, margin: f64) -> (usize, usize) {
    let (mut all, mut outside) = (0, 0);
    for i in 0..(valid * 8).min(r.len()) {
        if (sig(r[i]) > 0.5) != (sig(d[i]) > 0.5) { all += 1; if (r[i] as f64).abs() > margin { outside += 1; } }
    }
    (all, outside)
}

/// (max abs, rms) of a - exact
pub fn err64(a: &[f32], x: &[f64]) -> (f64, f64) {
    assert_eq!(a.len(), x.len());
    let mut m = 0f64; let mut s = 0f64;
    for (v, y) in a.iter().zip(x) { let d = (*v as f64 - y).abs(); m = m.max(d); s += d * d; }
    (m, (s / a.len().max(1) as f64).sqrt())
}
