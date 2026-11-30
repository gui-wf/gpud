//! resnet293 fixtures from the pinned generator `tools/resnet293_ref.py` (directory in
//! SPIRIVIA_INFER_FIXTURES); a fixture whose generator CRC differs from the tree's generator is refused.
#![allow(dead_code)]
use std::path::PathBuf;

pub fn crc32(data: &[u8]) -> u32 {
    let mut table = [0u32; 256];
    for i in 0..256u32 { let mut c = i; for _ in 0..8 { c = if c & 1 != 0 { 0xEDB88320 ^ (c >> 1) } else { c >> 1 }; } table[i as usize] = c; }
    let mut c = 0xFFFF_FFFFu32;
    for b in data { c = table[((c ^ *b as u32) & 0xFF) as usize] ^ (c >> 8); }
    c ^ 0xFFFF_FFFF
}

pub fn generator_crc() -> u32 { crc32(&std::fs::read(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tools/resnet293_ref.py")).unwrap()) }

pub fn dir() -> PathBuf { PathBuf::from(std::env::var("SPIRIVIA_INFER_FIXTURES").expect("SPIRIVIA_INFER_FIXTURES: tools/resnet293_ref.py output")) }

pub fn onnx() -> PathBuf {
    std::env::var("SPIRIVIA_R293_ONNX").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from(std::env::var("HOME").unwrap()).join("familiartools/spirivia-lab/models/wespeaker-resnet293/voxceleb_resnet293_LM.onnx"))
}

pub fn f32file(p: PathBuf) -> Vec<f32> { std::fs::read(&p).unwrap_or_else(|e| panic!("{p:?}: {e}")).chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() }

pub struct Golden { pub tag: String, pub meta: serde_json::Value }

impl Golden {
    pub fn load(tag: &str) -> Golden {
        let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(dir().join(format!("{tag}.json"))).unwrap()).unwrap();
        let crc = meta["generator_crc32"].as_u64().unwrap() as u32;
        assert_eq!(crc, generator_crc(), "fixture {tag} is stale (generator CRC {crc:08x})");
        Golden { tag: tag.into(), meta }
    }
    pub fn get(&self, what: &str) -> Vec<f32> { f32file(dir().join(format!("{}.{what}.f32", self.tag))) }
    pub fn frames(&self) -> u32 { self.meta["frames"].as_u64().unwrap() as u32 }
    pub fn shape(&self, tap: &str) -> Vec<usize> { self.meta["taps"][tap]["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect() }
    /// A [1, C, F, T] tap as [T, F, C] (channels-last, time-major: the device layout).
    pub fn tap_nhwc(&self, tap: &str) -> (Vec<f32>, usize, usize, usize) {
        let s = self.shape(tap.trim_start_matches("emu."));
        let (c, f, t) = (s[1], s[2], s[3]);
        let v = self.get(tap);
        let mut o = vec![0f32; v.len()];
        for ci in 0..c { for fi in 0..f { for ti in 0..t { o[(ti * f + fi) * c + ci] = v[(ci * f + fi) * t + ti]; } } }
        (o, t, f, c)
    }
}

pub fn tags() -> Vec<String> {
    std::env::var("SPIRIVIA_R293_GOLDENS").unwrap_or_else(|_| "g1s,g8s".into()).split(',').map(String::from).collect()
}

/// (relative RMS error, max abs error, ref RMS)
pub fn err(dev: &[f32], r: &[f32]) -> (f64, f64, f64) {
    assert_eq!(dev.len(), r.len());
    let (mut se, mut sr, mut mx) = (0f64, 0f64, 0f64);
    for (a, b) in dev.iter().zip(r) { let d = *a as f64 - *b as f64; se += d * d; sr += (*b as f64).powi(2); mx = mx.max(d.abs()); }
    let n = r.len() as f64;
    ((se / sr.max(1e-300)).sqrt(), mx, (sr / n).sqrt())
}

pub fn cos(a: &[f32], b: &[f32]) -> f64 {
    let (mut d, mut na, mut nb) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) { d += *x as f64 * *y as f64; na += (*x as f64).powi(2); nb += (*y as f64).powi(2); }
    d / (na.sqrt() * nb.sqrt())
}

/// The K1 tilings resnet293 named by hand before schedules (T8 `tile_sweep`), as a `Builder::retile`:
/// `tuned` the per-shape winners (else 2x2 tiles, 1x2 over 4x1 subgroups when N <= 32), `epi8` the
/// 8-wide epilogue where it applies. The variant tests check every tiling gives the same bits.
#[allow(dead_code)]
pub fn variant_retile(epi8: bool, tuned: bool) -> spirivia_infer::plan::Retile {
    use spirivia_infer::ops::key_parts;
    use spirivia_infer::schedule::Schedule;
    use spirivia_infer::vk::Kernel;
    std::rc::Rc::new(move |key: &spirivia_infer::schedule::Key, _rows: u32, s: &Schedule| {
        if s.kernel != Kernel::GemmWmmaBlk { return None; }
        let (c, d) = key_parts(key);
        let flag = |id: u32| c.iter().any(|&(i, v)| i == id && v != 0);
        let (n, k, res, out32) = (d[0], d[1], flag(2), flag(4));
        let tuned_tile = match (n, k, res) {
            (32, 128, false) | (128, 1152, false) | (256, 2304, false) => Some((1, 2, 4, 1, 2)),
            (32, 288, false) | (128, 32, true) | (64, 128, false) | (256, 512, false) | (256, 1024, false) => Some((1, 1, 4, 2, 2)),
            (64, 256, false) | (128, 256, false) | (128, 512, false) => Some((2, 2, 4, 2, 2)),
            (64, 576, false) => Some((2, 2, 4, 1, 2)),
            (256, 64, true) => Some((2, 2, 2, 2, 2)),
            (512, 128, true) => Some((4, 2, 2, 2, 1)),
            (1024, 256, true) => Some((2, 1, 4, 2, 2)),
            _ => None,
        };
        let (wm, wn, sgm, sgn, ks) = tuned.then_some(tuned_tile).flatten().unwrap_or(if n <= 32 { (2, 2, 4, 1, 2) } else { (2, 2, 2, 2, 2) });
        let e8 = epi8 && !out32 && n % 8 == 0;
        Some(Schedule { kernel: s.kernel, order: s.order.clone(), tile: vec![(0, 32 * sgm * sgn), (1, 32), (2, wm), (3, wn), (4, sgm), (5, sgn), (12, ks), (15, 0), (16, e8 as u32)] })
    })
}
