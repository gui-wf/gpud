//! Whisper large-v3-turbo on the shared kernel library: log-mel (K8 + K2), conv stem (K6 im2col + K1),
//! 32 encoder layers (K4, K1, K5a), cross K/V once per window (K1), and a decoder step program per row
//! bucket (K10, K4, K3 or K1, K5c, K5d, K9). The decode loop (CTranslate2's beam search, exactly as
//! whisperx's batched pipeline calls it: beam 5, patience 1, length penalty 1, max_length 448,
//! suppress_tokens [-1], suppress_blank, no timestamps), language detection, temperature fallback
//! (faster-whisper's rule, sampled from Philox keyed by window, temperature and step) and BPE
//! detokenisation run on the host.
//!
//! Invariance by construction: every window's mel, attention and cross K/V are computed by dispatches
//! that read only that window; every GEMM row's summation order is fixed by K and the kernel config;
//! decoder rows read their own token, position, KV indirection row and window. A window's tokens are
//! therefore the same whichever windows share its encoder batch and decoder steps, whichever bucket ran
//! it and whichever row it occupied (T4 checks it, with a slot-swap mutation control).

use crate::backend::Backend;
use crate::blob::{self, Blob, Format};
use crate::ops::{self, GemmKernel};
use crate::plan::{Builder, Kind, Program, RunStats, T};
use crate::vk::*;
use crate::Error;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

pub const SAMPLE_RATE: usize = 16000;
pub const N_SAMPLES: usize = 480_000;
pub const N_FRAMES: usize = 3000;
pub const N_MELS: usize = 128;
pub const N_FFT: usize = 400;
pub const HOP: usize = 160;
pub const N_BINS: usize = N_FFT / 2 + 1;
pub const ENC_T: usize = 1500;
pub const D: usize = 1280;
pub const HEADS: usize = 20;
pub const HD: usize = 64;
pub const FF: usize = 5120;
pub const ENC_LAYERS: usize = 32;
pub const DEC_LAYERS: usize = 4;
pub const VOCAB: usize = 51866;
pub const CTX: usize = 448;

pub const EOT: u32 = 50257;
pub const SOT: u32 = 50258;
pub const LANG0: u32 = 50259;
pub const N_LANGS: u32 = 100;
pub const TRANSLATE: u32 = 50359;
pub const TRANSCRIBE: u32 = 50360;
pub const NO_TIMESTAMPS: u32 = 50364;

/// Windows per encoder batch (the decoder row buckets follow: MAX_WINDOWS x beam rows).
pub const MAX_WINDOWS: usize = 4;
/// Decoder row buckets. Every bucket runs the same pipelines (RMAX = the largest bucket), so a row's
/// bits cannot depend on the bucket.
pub const ROW_BUCKETS: [u32; 4] = [5, 10, 15, 20];
pub const RMAX: u32 = 20;
/// Self-attention KV slots: one per row of the largest bucket, plus a scratch slot for padding rows.
pub const SLOTS: usize = RMAX as usize + 1;
pub const SCRATCH: u32 = RMAX;
/// Top candidates per row: CTranslate2 takes 2 x beam candidates.
pub const TOPK: u32 = 10;

/// Hidden states kept by the T1 taps (HF `hidden_states` indices: 0 = after conv + positions, i = input
/// of layer i, 32 = after the final LayerNorm).
pub const ENC_TAPS: [usize; 9] = [0, 1, 2, 4, 8, 16, 24, 31, 32];

/// Which kernel runs the decoder's row projections (one choice per Backend: never per bucket).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecKernel { Gemv, Blk }

impl DecKernel {
    pub fn name(self) -> &'static str { match self { DecKernel::Gemv => "k3", DecKernel::Blk => "k1blk" } }
}

/// Decode options (whisperx `TranscriptionOptions`, the subset its batched pipeline passes on).
#[derive(Clone, Debug, PartialEq)]
pub struct Decode {
    pub beam_size: usize,
    pub patience: f32,
    pub length_penalty: f32,
    pub max_length: usize,
    pub suppress_blank: bool,
    pub suppress_tokens: Vec<i64>,
    /// faster-whisper's temperature fallback. whisperx's batched pipeline never falls back (it calls
    /// `generate` once with the beam options), so `whisperx_default` leaves it off.
    pub fallback: bool,
    pub temperatures: Vec<f32>,
    pub best_of: usize,
    pub compression_ratio_threshold: Option<f32>,
    pub log_prob_threshold: Option<f32>,
}

impl Decode {
    pub fn whisperx_default() -> Decode {
        Decode {
            beam_size: 5, patience: 1.0, length_penalty: 1.0, max_length: 448, suppress_blank: true, suppress_tokens: vec![-1],
            fallback: false, temperatures: vec![0.0, 0.2, 0.4, 0.6, 0.8, 1.0], best_of: 5,
            compression_ratio_threshold: Some(2.4), log_prob_threshold: Some(-1.0),
        }
    }
    pub fn with_fallback() -> Decode { Decode { fallback: true, ..Decode::whisperx_default() } }
    /// Everything that decides the tokens, for `Backend`.
    pub fn fingerprint(&self) -> String { format!("{self:?}") }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lang { Token(u32), Auto }

#[derive(Clone, Debug, Default)]
pub struct Cost { pub cpu_s: f64, pub gpu_s: f64 }

/// One window's transcript.
#[derive(Clone, Debug)]
pub struct WindowOut {
    pub window: (usize, usize),
    /// Text tokens (EOT excluded), as CTranslate2's `sequences_ids[0]`.
    pub tokens: Vec<u32>,
    /// CTranslate2's final score: cumulative log-prob / length ^ length_penalty.
    pub score: f32,
    pub text: String,
    pub temperature: f32,
    pub avg_logprob: f32,
    pub compression_ratio: f32,
    pub cost: Cost,
}

fn cpu_now() -> f64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
    ts.tv_sec as f64 + ts.tv_nsec as f64 * 1e-9
}

// ------------------------------------------------------------------------------------------ weights

/// The pinned checkpoint layout (openai/whisper-large-v3-turbo, HF transformers names).
fn hf(name: &str) -> String { format!("model.{name}") }

/// Pack specs: (blob name, shape, sources). Sources are concatenated along dim 0 (fused projections);
/// an empty source name stands for zeros of the given length (Whisper's k_proj has no bias).
fn pack_specs() -> Vec<(String, Vec<u64>, Vec<(String, u64)>)> {
    let d = D as u64;
    let mut v: Vec<(String, Vec<u64>, Vec<(String, u64)>)> = Vec::new();
    let one = |v: &mut Vec<(String, Vec<u64>, Vec<(String, u64)>)>, n: &str, shape: Vec<u64>, src: String| { let len = shape.iter().product(); v.push((n.into(), shape, vec![(src, len)])); };
    one(&mut v, "enc.conv1.w", vec![d, 128 * 3], hf("encoder.conv1.weight"));
    one(&mut v, "enc.conv1.b", vec![d], hf("encoder.conv1.bias"));
    one(&mut v, "enc.conv2.w", vec![d, d * 3], hf("encoder.conv2.weight"));
    one(&mut v, "enc.conv2.b", vec![d], hf("encoder.conv2.bias"));
    one(&mut v, "enc.pos", vec![ENC_T as u64, d], hf("encoder.embed_positions.weight"));
    let attn = |v: &mut Vec<(String, Vec<u64>, Vec<(String, u64)>)>, dst: &str, src: &str, fused: bool| {
        if fused {
            v.push((format!("{dst}.qkv.w"), vec![3 * d, d], vec![(format!("{src}.q_proj.weight"), d * d), (format!("{src}.k_proj.weight"), d * d), (format!("{src}.v_proj.weight"), d * d)]));
            v.push((format!("{dst}.qkv.b"), vec![3 * d], vec![(format!("{src}.q_proj.bias"), d), (String::new(), d), (format!("{src}.v_proj.bias"), d)]));
        } else {
            v.push((format!("{dst}.q.w"), vec![d, d], vec![(format!("{src}.q_proj.weight"), d * d)]));
            v.push((format!("{dst}.q.b"), vec![d], vec![(format!("{src}.q_proj.bias"), d)]));
            v.push((format!("{dst}.k.w"), vec![d, d], vec![(format!("{src}.k_proj.weight"), d * d)]));
            v.push((format!("{dst}.v.w"), vec![d, d], vec![(format!("{src}.v_proj.weight"), d * d)]));
            v.push((format!("{dst}.v.b"), vec![d], vec![(format!("{src}.v_proj.bias"), d)]));
        }
        v.push((format!("{dst}.out.w"), vec![d, d], vec![(format!("{src}.out_proj.weight"), d * d)]));
        v.push((format!("{dst}.out.b"), vec![d], vec![(format!("{src}.out_proj.bias"), d)]));
    };
    let ln = |v: &mut Vec<(String, Vec<u64>, Vec<(String, u64)>)>, dst: &str, src: &str| {
        v.push((format!("{dst}.g"), vec![d], vec![(format!("{src}.weight"), d)]));
        v.push((format!("{dst}.b"), vec![d], vec![(format!("{src}.bias"), d)]));
    };
    let ffn = |v: &mut Vec<(String, Vec<u64>, Vec<(String, u64)>)>, dst: &str, src: &str| {
        let f = FF as u64;
        v.push((format!("{dst}.fc1.w"), vec![f, d], vec![(format!("{src}.fc1.weight"), f * d)]));
        v.push((format!("{dst}.fc1.b"), vec![f], vec![(format!("{src}.fc1.bias"), f)]));
        v.push((format!("{dst}.fc2.w"), vec![d, f], vec![(format!("{src}.fc2.weight"), f * d)]));
        v.push((format!("{dst}.fc2.b"), vec![d], vec![(format!("{src}.fc2.bias"), d)]));
    };
    for l in 0..ENC_LAYERS {
        let s = hf(&format!("encoder.layers.{l}"));
        let t = format!("enc.{l}");
        attn(&mut v, &format!("{t}.sa"), &format!("{s}.self_attn"), true);
        ln(&mut v, &format!("{t}.ln1"), &format!("{s}.self_attn_layer_norm"));
        ln(&mut v, &format!("{t}.ln2"), &format!("{s}.final_layer_norm"));
        ffn(&mut v, &t, &s);
    }
    ln(&mut v, "enc.ln", &hf("encoder.layer_norm"));
    one(&mut v, "dec.tok", vec![VOCAB as u64, d], hf("decoder.embed_tokens.weight"));
    one(&mut v, "dec.pos", vec![CTX as u64, d], hf("decoder.embed_positions.weight"));
    for l in 0..DEC_LAYERS {
        let s = hf(&format!("decoder.layers.{l}"));
        let t = format!("dec.{l}");
        attn(&mut v, &format!("{t}.sa"), &format!("{s}.self_attn"), true);
        attn(&mut v, &format!("{t}.xa"), &format!("{s}.encoder_attn"), false);
        ln(&mut v, &format!("{t}.ln1"), &format!("{s}.self_attn_layer_norm"));
        ln(&mut v, &format!("{t}.ln2"), &format!("{s}.encoder_attn_layer_norm"));
        ln(&mut v, &format!("{t}.ln3"), &format!("{s}.final_layer_norm"));
        ffn(&mut v, &t, &s);
    }
    ln(&mut v, "dec.ln", &hf("decoder.layer_norm"));
    v
}

/// Matrices and embedding tables are f16 rows; biases and LayerNorm parameters f32 (the kernels read
/// them as f32). No tensor of this checkpoint comes within 8x of the f16 range (its weights are f16).
fn pack_rule(name: &str, shape: &[u64]) -> Option<Format> {
    if shape.len() == 2 || name.ends_with(".pos") { Some(Format::F16Rows) } else { Some(Format::F32) }
}

/// The checkpoint's identity: HF stores each file under its sha256 (the blob the snapshot links to).
fn checkpoint_id(file: &Path) -> Result<[u8; 32], Error> {
    let real = std::fs::canonicalize(file)?;
    let name = real.file_name().and_then(|s| s.to_str()).unwrap_or_default().to_string();
    if name.len() == 64 && name.chars().all(|c| c.is_ascii_hexdigit()) {
        return Ok(*blake3::hash(format!("sha256:{name}").as_bytes()).as_bytes());
    }
    blob::checkpoint_hash(&[real])
}

/// Pack the checkpoint into a content-addressed blob in `cache` (once), return its path.
pub fn pack(model_dir: &Path, cache: &Path) -> Result<PathBuf, Error> {
    let st = model_dir.join("model.safetensors");
    let id = checkpoint_id(&st)?;
    let addr = blob::address(&id, "whisper-large-v3-turbo f16rows+f32 v1");
    let path = cache.join(format!("whisper-{}.blob", &blake3::Hash::from(addr).to_hex()[..32]));
    if path.exists() { return Ok(path); }
    std::fs::create_dir_all(cache)?;
    let file = std::fs::File::open(&st)?;
    let map = unsafe { memmap2::Mmap::map(&file)? };
    let tensors = safetensors::SafeTensors::deserialize(&map).map_err(|e| Error::Blob(format!("safetensors: {e}")))?;
    let specs = pack_specs();
    let names: Vec<(String, Vec<u64>)> = specs.iter().map(|(n, s, _)| (n.clone(), s.clone())).collect();
    blob::write_with(&path, &names, |i| {
        let mut out = Vec::new();
        for (src, len) in &specs[i].2 {
            if src.is_empty() { out.extend(std::iter::repeat_n(0.0f32, *len as usize)); continue; }
            let t = tensors.tensor(src).map_err(|e| Error::Blob(format!("{src}: {e}")))?;
            let v = blob::tensor_f32(&t)?;
            if v.len() as u64 != *len { return Err(Error::Blob(format!("{src}: {} values, expected {len}", v.len()))); }
            out.extend(v);
        }
        Ok(out)
    }, pack_rule)?;
    Ok(path)
}

pub struct Weights {
    pub blob_index: [u8; 32],
    bufs: HashMap<String, Buffer>,
}

impl Weights {
    pub fn load(dev: &mut Device, blob_path: &Path) -> Result<Weights, Error> {
        let b = Blob::open(blob_path)?;
        let mut bufs = HashMap::new();
        for name in b.entries.keys() { bufs.insert(name.clone(), b.upload(dev, name, Residence::Gtt)?); }
        Ok(Weights { blob_index: b.index_hash, bufs })
    }
    fn get(&self, name: &str) -> Result<BufRef, Error> {
        self.bufs.get(name).map(Device::handle).ok_or_else(|| Error::Blob(format!("no weight {name}")))
    }
    pub fn free(self, dev: &mut Device) { for (_, b) in self.bufs { dev.free(b); } }
}

// --------------------------------------------------------------------------------------- tokenizer

/// Byte-level BPE detokeniser (GPT-2 byte map), from the snapshot's vocab.json.
pub struct Tokens { bytes: Vec<Vec<u8>>, pub lang: HashMap<String, u32> }

impl Tokens {
    pub fn load(model_dir: &Path) -> Result<Tokens, Error> {
        let rd = |f: &str| -> Result<serde_json::Value, Error> { serde_json::from_slice(&std::fs::read(model_dir.join(f))?).map_err(|e| Error::Input(format!("{f}: {e}"))) };
        let vocab = rd("vocab.json")?;
        let added = rd("added_tokens.json")?;
        // GPT-2 bytes_to_unicode, inverted
        let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32).chain(0xA1..=0xAC).chain(0xAE..=0xFF).collect();
        let mut cs = bs.clone();
        let mut n = 0;
        for b in 0..256u32 { if !bs.contains(&b) { bs.push(b); cs.push(256 + n); n += 1; } }
        let dec: HashMap<char, u8> = bs.iter().zip(&cs).map(|(b, c)| (char::from_u32(*c).unwrap(), *b as u8)).collect();
        let mut bytes = vec![Vec::new(); VOCAB];
        for (s, id) in vocab.as_object().ok_or_else(|| Error::Input("vocab.json".into()))? {
            let id = id.as_u64().unwrap_or(u64::MAX) as usize;
            if id < VOCAB { bytes[id] = s.chars().map(|c| dec.get(&c).copied().unwrap_or(b'?')).collect(); }
        }
        let mut lang = HashMap::new();
        for (s, id) in added.as_object().ok_or_else(|| Error::Input("added_tokens.json".into()))? {
            let id = id.as_u64().unwrap_or(0) as u32;
            if (LANG0..LANG0 + N_LANGS).contains(&id) { lang.insert(s.trim_start_matches("<|").trim_end_matches("|>").to_string(), id); }
        }
        if lang.len() != N_LANGS as usize { return Err(Error::Input(format!("{} language tokens, expected {N_LANGS}", lang.len()))); }
        Ok(Tokens { bytes, lang })
    }
    /// The text of the tokens below EOT (whisperx: `[t for t in tk if t < eot]`, HF ByteLevel decode).
    pub fn text(&self, toks: &[u32]) -> String {
        let b: Vec<u8> = toks.iter().filter(|&&t| t < EOT).flat_map(|&t| self.bytes[t as usize].iter().copied()).collect();
        String::from_utf8_lossy(&b).into_owned()
    }
    pub fn lang_code(&self, id: u32) -> Option<&str> { self.lang.iter().find(|(_, v)| **v == id).map(|(k, _)| k.as_str()) }
}

/// faster-whisper `get_compression_ratio`: len(text bytes) / len(zlib.compress(text bytes)).
/// flate2 here is miniz_oxide at level 6 (CPython: zlib level 6); compressed lengths can differ by a
/// few bytes from CPython's. It only matters with `fallback`, which whisperx's batched path never uses.
pub fn compression_ratio(text: &str) -> f32 {
    use std::io::Write;
    let b = text.as_bytes();
    let mut e = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::new(6));
    let _ = e.write_all(b);
    let c = e.finish().unwrap_or_default();
    b.len() as f32 / c.len().max(1) as f32
}

// ------------------------------------------------------------------------------------------ Philox

/// Philox4x32-10 (Salmon et al. 2011): the sampling stream of temperature fallback, keyed by
/// (window key, temperature index, step, hypothesis), so a window samples the same alone or beside.
pub fn philox(ctr: [u32; 4], key: [u32; 2]) -> [u32; 4] {
    let (mut c, mut k) = (ctr, key);
    for _ in 0..10 {
        let p0 = (c[0] as u64) * 0xD251_1F53u64;
        let p1 = (c[2] as u64) * 0xCD9E_8D57u64;
        c = [((p1 >> 32) as u32) ^ c[1] ^ k[0], p1 as u32, ((p0 >> 32) as u32) ^ c[3] ^ k[1], p0 as u32];
        k = [k[0].wrapping_add(0x9E37_79B9), k[1].wrapping_add(0xBB67_AE85)];
    }
    c
}

/// A window's identity for sampling: its sample range in the record (the WindowKey of the design).
fn window_key(w: (usize, usize)) -> [u32; 2] {
    let h = blake3::hash(format!("{}:{}", w.0, w.1).as_bytes());
    let b = h.as_bytes();
    [u32::from_le_bytes(b[0..4].try_into().unwrap()), u32::from_le_bytes(b[4..8].try_into().unwrap())]
}

// ----------------------------------------------------------------------------------------- programs

fn f32b(v: &[f32]) -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() }
fn u32b(v: &[u32]) -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() }
fn as_f32(b: &[u8]) -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() }
fn as_u32(b: &[u8]) -> Vec<u32> { b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect() }

/// The encoder GEMM: K1 blocked, 2x2 tiles per subgroup, 4x2 subgroups (MEASURED best at encoder
/// shapes on the 860M, core bench5: 2.28 TFLOP/s at 1500x1280x1280).
fn enc_gemm(act: u32, bias: bool, res: bool, out32: bool, res32: bool) -> GemmKernel {
    GemmKernel::WmmaBlk(GemmWmmaBlkSpec { WG_X: 32 * 4 * 2, SG: 32, WM: 2, WN: 2, SGM: 4, SGN: 2, ACT: act, HAS_BIAS: bias, HAS_RES: res, RES_FIRST: false, OUT_F32: out32, RES_F32: res32, KSTEPS: 2, A_SPLIT: false, B_SPLIT: false, DIRECT_C: false, EPI8: false, A_CONV: false })
}

fn f32_gemm() -> GemmKernel {
    GemmKernel::Fma(GemmFmaSpec { TM: 4, TN: 4, PARTS: 1, ACT: 0, HAS_BIAS: false, HAS_RES: false, RES_FIRST: false, OUT_F32: true, RES_F32: false, A_F32: true, B_F32: true, GT: 0 })
}

fn push(m: usize, n: usize, k: usize) -> GemmFmaPush {
    GemmFmaPush { M: m as u32, N: n as u32, K: k as u32, lda: k as u32, ldb: k as u32, ldc: n as u32, ldr: n as u32, sa: 0, sb: 0, sc: 0, sr: 0, alpha: 1.0 }
}

struct Ctx<'a> { b: Builder, w: &'a Weights, ext: HashMap<String, T> }

impl<'a> Ctx<'a> {
    fn new(w: &'a Weights) -> Ctx<'a> { Ctx { b: Builder::new(), w, ext: HashMap::new() } }
    fn w(&mut self, name: &str) -> Result<T, Error> {
        if let Some(t) = self.ext.get(name) { return Ok(*t); }
        let t = self.b.external(name, Kind::Weight, self.w.get(name)?);
        self.ext.insert(name.into(), t);
        Ok(t)
    }
    fn inter(&mut self, name: &str, bytes: usize) -> T { self.b.tensor(name, Kind::Intermediate, bytes as u64) }
    fn norm(&mut self, label: &str, x: T, rows: usize, ln: &str, in32: bool) -> Result<T, Error> {
        let (g, bt) = (self.w(&format!("{ln}.g"))?, self.w(&format!("{ln}.b"))?);
        let y = self.inter(&format!("{label}.y"), rows * D * 2);
        ops::norm(&mut self.b, label, NormSpec { WG_X: 256, MODE: 0, IN_F32: in32, OUT_F32: false },
            NormPush { rows: rows as u32, W: D as u32, ldi: D as u32, ldo: D as u32, gridx: 0, eps: 1e-5 }, x, y, Some(g), Some(bt))?;
        Ok(y)
    }
    /// Encoder-side GEMM against a packed weight [n, k] (+ bias), optional residual.
    #[allow(clippy::too_many_arguments)]
    fn mm(&mut self, label: &str, a: T, m: usize, k: usize, wname: &str, n: usize, bias: bool, act: u32, res: Option<(T, bool)>, out32: bool, out: Option<T>) -> Result<T, Error> {
        let wt = self.w(&format!("{wname}.w"))?;
        let bt = if bias { Some(self.w(&format!("{wname}.b"))?) } else { None };
        let c = match out { Some(c) => c, None => self.inter(&format!("{label}.c"), m * n * if out32 { 4 } else { 2 }) };
        let kern = enc_gemm(act, bias, res.is_some(), out32, res.map(|r| r.1).unwrap_or(false));
        ops::gemm(&mut self.b, label, kern, push(m, n, k), 1, a, wt, c, bt, res.map(|r| r.0))?;
        Ok(c)
    }
}

/// Cross K/V (encoder output projected by each decoder layer), [MAX_WINDOWS, 1500, 1280] f16 per layer.
pub struct CrossCache { pub k: Vec<Buffer>, pub v: Vec<Buffer> }
/// Self-attention KV, [SLOTS, 448, 1280] f16 per layer.
pub struct SelfCache { pub k: Vec<Buffer>, pub v: Vec<Buffer> }

pub struct EncProg {
    pub prog: Program,
    pub windows: usize,
    pcm: T,
    pub taps: Vec<(usize, T)>,
    pub mel_tap: Option<T>,
}

/// Host-side f64 constants of the log-mel: periodic Hann(400), the real DFT basis [cos rows; sin rows].
fn hann() -> Vec<f32> { (0..N_FFT).map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / N_FFT as f64).cos()) as f32).collect() }
fn dft_basis() -> Vec<f32> {
    let mut v = vec![0f32; 2 * N_BINS * N_FFT];
    for kk in 0..N_BINS {
        for n in 0..N_FFT {
            let a = 2.0 * std::f64::consts::PI * ((kk * n) % N_FFT) as f64 / N_FFT as f64;
            v[kk * N_FFT + n] = a.cos() as f32;
            v[(N_BINS + kk) * N_FFT + n] = (-a.sin()) as f32;
        }
    }
    v
}

/// Slaney mel filterbank [128, 201] (librosa.filters.mel(sr=16000, n_fft=400, n_mels=128), the matrix
/// whisper ships in mel_filters.npz), in f64, rounded once to f32.
pub fn mel_filters() -> Vec<f32> {
    let hz_to_mel = |f: f64| { let (f_sp, min_log_hz, logstep) = (200.0 / 3.0, 1000.0, (6.4f64).ln() / 27.0); if f >= min_log_hz { min_log_hz / f_sp + (f / min_log_hz).ln() / logstep } else { f / f_sp } };
    let mel_to_hz = |m: f64| { let (f_sp, min_log_hz, logstep) = (200.0 / 3.0, 1000.0, (6.4f64).ln() / 27.0); let min_log_mel = min_log_hz / f_sp; if m >= min_log_mel { min_log_hz * (logstep * (m - min_log_mel)).exp() } else { f_sp * m } };
    let fftfreqs: Vec<f64> = (0..N_BINS).map(|i| i as f64 * SAMPLE_RATE as f64 / N_FFT as f64).collect();
    let (mmin, mmax) = (hz_to_mel(0.0), hz_to_mel(SAMPLE_RATE as f64 / 2.0));
    let mels: Vec<f64> = (0..N_MELS + 2).map(|i| mel_to_hz(mmin + (mmax - mmin) * i as f64 / (N_MELS + 1) as f64)).collect();
    let mut w = vec![0f32; N_MELS * N_BINS];
    for m in 0..N_MELS {
        let enorm = 2.0 / (mels[m + 2] - mels[m]);
        for (j, f) in fftfreqs.iter().enumerate() {
            let lower = (f - mels[m]) / (mels[m + 1] - mels[m]);
            let upper = (mels[m + 2] - f) / (mels[m + 2] - mels[m + 1]);
            w[m * N_BINS + j] = (lower.min(upper).max(0.0) * enorm) as f32;
        }
    }
    w
}

#[allow(clippy::too_many_arguments)]
pub fn build_encoder(dev: &mut Device, w: &Weights, cross: &CrossCache, nb: usize, taps: bool) -> Result<EncProg, Error> {
    if nb == 0 || nb > MAX_WINDOWS { return Err(Error::Plan(format!("encoder bucket {nb}"))); }
    let mut c = Ctx::new(w);
    let pcm = c.b.tensor("pcm", Kind::Input, (nb * N_SAMPLES * 4) as u64);
    let th = c.b.tensor("hann", Kind::Weight, (N_FFT * 4) as u64);
    let tdft = c.b.tensor("dft", Kind::Weight, (2 * N_BINS * N_FFT * 4) as u64);
    let tmel = c.b.tensor("melfb", Kind::Weight, (N_MELS * N_BINS * 4) as u64);
    let mel = c.inter("mel", nb * N_FRAMES * N_MELS * 4);
    // K8 log-mel per window (each window its own global max)
    for wi in 0..nb {
        let x = c.b.view(&format!("pcm{wi}"), pcm, (wi * N_SAMPLES * 4) as u64, (N_SAMPLES * 4) as u64)?;
        let fr = c.inter(&format!("frames{wi}"), N_FRAMES * N_FFT * 4);
        ops::features(&mut c.b, &format!("w{wi}.frame"), FeaturesSpec { MODE: 0, PAD: 1, REMOVE_DC: false, KIND: 0 },
            FeaturesPush { n: N_SAMPLES as u32, F: N_FRAMES as u32, NFFT: N_FFT as u32, L: N_FFT as u32, HOP: HOP as u32, off: (N_FFT / 2) as i32, scale: 1.0, ..Default::default() }, x, Some(th), fr)?;
        let sp = c.inter(&format!("spec{wi}"), N_FRAMES * 2 * N_BINS * 4);
        ops::gemm(&mut c.b, &format!("w{wi}.dft"), f32_gemm(), push(N_FRAMES, 2 * N_BINS, N_FFT), 1, fr, tdft, sp, None, None)?;
        let pw = c.inter(&format!("pow{wi}"), N_FRAMES * N_BINS * 4);
        ops::features(&mut c.b, &format!("w{wi}.power"), FeaturesSpec { MODE: 1, ..Default::default() }, FeaturesPush { F: N_FRAMES as u32, NB: N_BINS as u32, ld: (2 * N_BINS) as u32, ..Default::default() }, sp, None, pw)?;
        let ml = c.inter(&format!("mellin{wi}"), N_FRAMES * N_MELS * 4);
        ops::gemm(&mut c.b, &format!("w{wi}.mel"), f32_gemm(), push(N_FRAMES, N_MELS, N_BINS), 1, pw, tmel, ml, None, None)?;
        let n = (N_FRAMES * N_MELS) as u32;
        let lg = c.inter(&format!("log{wi}"), N_FRAMES * N_MELS * 4);
        ops::features(&mut c.b, &format!("w{wi}.log"), FeaturesSpec { MODE: 2, ..Default::default() }, FeaturesPush { n, guard: 0.0, floor_: 1e-10, mul: std::f32::consts::LOG10_E, ..Default::default() }, ml, None, lg)?;
        let gm = c.inter(&format!("gmax{wi}"), 4);
        ops::features(&mut c.b, &format!("w{wi}.gmax"), FeaturesSpec { MODE: 3, ..Default::default() }, FeaturesPush { n, ..Default::default() }, lg, None, gm)?;
        let mw = c.b.view(&format!("mel{wi}"), mel, (wi * N_FRAMES * N_MELS * 4) as u64, (N_FRAMES * N_MELS * 4) as u64)?;
        ops::features(&mut c.b, &format!("w{wi}.wnorm"), FeaturesSpec { MODE: 4, ..Default::default() }, FeaturesPush { n, ..Default::default() }, lg, Some(gm), mw)?;
    }
    let mut tap_list = Vec::new();
    let mel_tap = if taps {
        let t = c.b.tensor("tap.mel", Kind::Output, (nb * N_FRAMES * N_MELS * 4) as u64);
        let n = (nb * N_FRAMES * N_MELS) as u32;
        ops::eltwise(&mut c.b, "tap.mel", EltwiseSpec { OP: 11, IN_F32: true, OUT_F32: true }, EltwisePush { n, ..Default::default() }, mel, None, t)?;
        Some(t)
    } else { None };
    // conv stem: im2col (K6) + K1, GELU; conv2 adds the positions per window
    let col1 = c.inter("col1", nb * N_FRAMES * 128 * 3 * 2);
    ops::conv1d(&mut c.b, "conv1.im2col", Conv1dSpec { MODE: 1, IN_F32: true, ..Default::default() },
        Conv1dPush { B: nb as u32, Cin: 128, T: N_FRAMES as u32, Cout: D as u32, Tout: N_FRAMES as u32, KS: 3, S: 1, P: 1, DIL: 1, G: 1, i_sc: 1, i_st: N_MELS as u32, i_sb: (N_FRAMES * N_MELS) as u32, ..Default::default() }, mel, None, col1, None, None)?;
    let h1 = c.mm("conv1", col1, nb * N_FRAMES, 384, "enc.conv1", D, true, 1, None, false, None)?;
    let col2 = c.inter("col2", nb * ENC_T * D * 3 * 2);
    ops::conv1d(&mut c.b, "conv2.im2col", Conv1dSpec { MODE: 1, IN_F32: false, ..Default::default() },
        Conv1dPush { B: nb as u32, Cin: D as u32, T: N_FRAMES as u32, Cout: D as u32, Tout: ENC_T as u32, KS: 3, S: 2, P: 1, DIL: 1, G: 1, i_sc: 1, i_st: D as u32, i_sb: (N_FRAMES * D) as u32, ..Default::default() }, h1, None, col2, None, None)?;
    let m = nb * ENC_T;
    let mut x = c.inter("x0", m * D * 4);
    let pos = c.w("enc.pos")?;
    for wi in 0..nb {
        let a = c.b.view(&format!("col2.{wi}"), col2, (wi * ENC_T * 3 * D * 2) as u64, (ENC_T * 3 * D * 2) as u64)?;
        let o = c.b.view(&format!("x0.{wi}"), x, (wi * ENC_T * D * 4) as u64, (ENC_T * D * 4) as u64)?;
        c.mm(&format!("conv2.w{wi}"), a, ENC_T, 3 * D, "enc.conv2", D, true, 1, Some((pos, false)), true, Some(o))?;
    }
    let mut tap = |c: &mut Ctx, idx: usize, x: T, in32: bool| -> Result<(), Error> {
        if !taps || !ENC_TAPS.contains(&idx) { return Ok(()); }
        let t = c.b.tensor(&format!("tap.enc.{idx}"), Kind::Output, (m * D * 4) as u64);
        ops::eltwise(&mut c.b, &format!("tap.enc.{idx}"), EltwiseSpec { OP: 11, IN_F32: in32, OUT_F32: true }, EltwisePush { n: (m * D) as u32, ..Default::default() }, x, None, t)?;
        tap_list.push((idx, t));
        Ok(())
    };
    tap(&mut c, 0, x, true)?;
    for l in 0..ENC_LAYERS {
        let p = format!("enc.{l}");
        let h = c.norm(&format!("{p}.ln1"), x, m, &format!("{p}.ln1"), true)?;
        let qkv = c.mm(&format!("{p}.qkv"), h, m, D, &format!("{p}.sa.qkv"), 3 * D, true, 0, None, false, None)?;
        let kb = c.b.bytes(qkv);
        let kq = c.b.view(&format!("{p}.k"), qkv, (D * 2) as u64, kb - (D * 2) as u64)?;
        let vq = c.b.view(&format!("{p}.v"), qkv, (2 * D * 2) as u64, kb - (2 * D * 2) as u64)?;
        let att = c.inter(&format!("{p}.att"), m * D * 2);
        let (s3, s1) = ((3 * D) as u32, D as u32);
        ops::attn_bidir(&mut c.b, &format!("{p}.attn"), AttnBidirSpec { WG_X: 64, D: HD as u32, KC: 32, OUT_F32: false, HAS_KLEN: false, QKV_F32: false, CHUNK_ACC: false },
            AttnBidirPush { Tq: ENC_T as u32, Tk: ENC_T as u32, q_st: s3, q_sh: HD as u32, q_sb: ENC_T as u32 * s3, k_st: s3, k_sh: HD as u32, k_sb: ENC_T as u32 * s3,
                v_st: s3, v_sh: HD as u32, v_sb: ENC_T as u32 * s3, o_st: s1, o_sh: HD as u32, o_sb: ENC_T as u32 * s1, scale: 0.125 },
            nb as u32, HEADS as u32, qkv, kq, vq, att, None)?;
        let x2 = c.mm(&format!("{p}.out"), att, m, D, &format!("{p}.sa.out"), D, true, 0, Some((x, true)), true, None)?;
        let h2 = c.norm(&format!("{p}.ln2"), x2, m, &format!("{p}.ln2"), true)?;
        let f = c.mm(&format!("{p}.fc1"), h2, m, D, &format!("{p}.fc1"), FF, true, 1, None, false, None)?;
        x = c.mm(&format!("{p}.fc2"), f, m, FF, &format!("{p}.fc2"), D, true, 0, Some((x2, true)), true, None)?;
        if l + 1 < ENC_LAYERS { tap(&mut c, l + 1, x, true)?; }
    }
    let enc = c.norm("enc.ln", x, m, "enc.ln", true)?;
    tap(&mut c, 32, enc, false)?;
    for l in 0..DEC_LAYERS {
        let (kc, vc) = (c.b.external(&format!("xk{l}"), Kind::Cache, Device::handle(&cross.k[l])), c.b.external(&format!("xv{l}"), Kind::Cache, Device::handle(&cross.v[l])));
        let kv = c.b.view(&format!("xk{l}.w"), kc, 0, (m * D * 2) as u64)?;
        let vv = c.b.view(&format!("xv{l}.w"), vc, 0, (m * D * 2) as u64)?;
        c.mm(&format!("dec.{l}.xk"), enc, m, D, &format!("dec.{l}.xa.k"), D, false, 0, None, false, Some(kv))?;
        c.mm(&format!("dec.{l}.xv"), enc, m, D, &format!("dec.{l}.xa.v"), D, true, 0, None, false, Some(vv))?;
    }
    let prog = c.b.finish(dev)?;
    prog.write(dev, th, 0, &f32b(&hann()))?;
    prog.write(dev, tdft, 0, &f32b(&dft_basis()))?;
    prog.write(dev, tmel, 0, &f32b(&mel_filters()))?;
    Ok(EncProg { prog, windows: nb, pcm, taps: tap_list, mel_tap })
}

impl EncProg { pub fn pcm_tensor(&self) -> T { self.pcm } }

pub struct DecProg {
    pub prog: Program,
    pub rows: u32,
    ids: T, pos: T, slot: T, rowlen: T, ind: T, win: T, rowp: T, sup: T,
    out_ids: T, out_lp: T, out_stat: T, out_full: Option<T>,
    pub nsup: usize,
}

#[allow(clippy::too_many_arguments)]
pub fn build_decoder(dev: &mut Device, w: &Weights, cross: &CrossCache, selfc: &SelfCache, rows: u32, kern: DecKernel, full: bool, sup: &[u32]) -> Result<DecProg, Error> {
    if rows == 0 || rows > RMAX { return Err(Error::Plan(format!("decoder bucket {rows}"))); }
    let r = rows as usize;
    let mut c = Ctx::new(w);
    let ti = |c: &mut Ctx, n: &str, b: usize| c.b.tensor(n, Kind::Input, b as u64);
    let ids = ti(&mut c, "ids", r * 4);
    let pos = ti(&mut c, "pos", r * 4);
    let slot = ti(&mut c, "slot", r * 4);
    let rowlen = ti(&mut c, "rowlen", r * 4);
    let ind = ti(&mut c, "ind", r * CTX * 4);
    let win = ti(&mut c, "win", r * 4);
    let rowp = ti(&mut c, "rowp", r * 16);
    let tsup = c.b.tensor("sup", Kind::Weight, (sup.len().max(1) * 4) as u64);
    let lin = |c: &mut Ctx, label: &str, x: T, k: usize, wname: &str, n: usize, bias: bool, act: u32, res: Option<T>, out32: bool| -> Result<T, Error> {
        let wt = c.w(&format!("{wname}.w"))?;
        let bt = if bias { Some(c.w(&format!("{wname}.b"))?) } else { None };
        let y = c.inter(&format!("{label}.y"), r * n * if out32 { 4 } else { 2 });
        match kern {
            DecKernel::Gemv => ops::gemv(&mut c.b, label, GemvRowsSpec { WG_X: 256, SG: 64, RMAX, ACT: act, HAS_BIAS: bias, HAS_RES: res.is_some(), RES_FIRST: false, OUT_F32: out32, RES_F32: true, X_F32: false, W_I8: false, W_F32: false },
                GemvRowsPush { R: rows, N: n as u32, K: k as u32, ldx: k as u32, ldy: n as u32, ldr: n as u32, alpha: 1.0 }, x, wt, y, bt, res, None)?,
            DecKernel::Blk => ops::gemm(&mut c.b, label, GemmKernel::WmmaBlk(GemmWmmaBlkSpec { WG_X: 32 * 4, SG: 32, WM: 1, WN: 2, SGM: 1, SGN: 4, ACT: act, HAS_BIAS: bias, HAS_RES: res.is_some(), RES_FIRST: false, OUT_F32: out32, RES_F32: true, KSTEPS: 2, A_SPLIT: false, B_SPLIT: false, DIRECT_C: false, EPI8: false, A_CONV: false }),
                push(r, n, k), 1, x, wt, y, bt, res)?,
        }
        Ok(y)
    };
    let mut x = c.inter("x", r * D * 4);
    let (tok, ptab) = (c.w("dec.tok.w").or_else(|_| c.w("dec.tok"))?, c.w("dec.pos")?);
    ops::gather(&mut c.b, "embed", GatherSpec { MODE: 0, HAS_POS: true, OUT_F32: true }, GatherPush { R: rows, W: D as u32, CTX: CTX as u32, lds: 0, ldd: D as u32 }, tok, x, ids, Some(pos), None, Some(ptab), VOCAB as u64, 0)?;
    for l in 0..DEC_LAYERS {
        let p = format!("dec.{l}");
        let kc = c.b.external(&format!("kc{l}"), Kind::Cache, Device::handle(&selfc.k[l]));
        let vc = c.b.external(&format!("vc{l}"), Kind::Cache, Device::handle(&selfc.v[l]));
        let xk = c.b.external(&format!("xk{l}"), Kind::Cache, Device::handle(&cross.k[l]));
        let xv = c.b.external(&format!("xv{l}"), Kind::Cache, Device::handle(&cross.v[l]));
        let h = c.norm(&format!("{p}.ln1"), x, r, &format!("{p}.ln1"), true)?;
        let qkv = lin(&mut c, &format!("{p}.qkv"), h, D, &format!("{p}.sa.qkv"), 3 * D, true, 0, None, false)?;
        let qb = c.b.bytes(qkv);
        let ks = c.b.view(&format!("{p}.k"), qkv, (D * 2) as u64, qb - (D * 2) as u64)?;
        let vs = c.b.view(&format!("{p}.v"), qkv, (2 * D * 2) as u64, qb - (2 * D * 2) as u64)?;
        let gp = GatherPush { R: rows, W: D as u32, CTX: CTX as u32, lds: (3 * D) as u32, ldd: 0 };
        ops::gather(&mut c.b, &format!("{p}.kw"), GatherSpec { MODE: 1, ..Default::default() }, gp, ks, kc, slot, Some(pos), None, None, 0, SLOTS as u64)?;
        ops::gather(&mut c.b, &format!("{p}.vw"), GatherSpec { MODE: 1, ..Default::default() }, gp, vs, vc, slot, Some(pos), None, None, 0, SLOTS as u64)?;
        let att = c.inter(&format!("{p}.att"), r * D * 2);
        ops::attn_cached(&mut c.b, &format!("{p}.self"), AttnCachedSpec { WG_X: 64, D: HD as u32, CH: 32, MAXCH: (CTX as u32).div_ceil(32), OUT_F32: false },
            AttnCachedPush { H: HEADS as u32, CTX: CTX as u32, q_st: (3 * D) as u32, o_st: D as u32, scale: 0.125 }, rows, SLOTS as u32, qkv, kc, vc, att, rowlen, ind)?;
        let x2 = lin(&mut c, &format!("{p}.out"), att, D, &format!("{p}.sa.out"), D, true, 0, Some(x), true)?;
        let h2 = c.norm(&format!("{p}.ln2"), x2, r, &format!("{p}.ln2"), true)?;
        let q2 = lin(&mut c, &format!("{p}.xq"), h2, D, &format!("{p}.xa.q"), D, true, 0, None, false)?;
        let ca = c.inter(&format!("{p}.catt"), r * D * 2);
        ops::attn_cross(&mut c.b, &format!("{p}.cross"), AttnCrossSpec { WG_X: 64, D: HD as u32, CH: 32, MAXCH: (ENC_T as u32).div_ceil(32), OUT_F32: false },
            AttnCrossPush { H: HEADS as u32, Tk: ENC_T as u32, q_st: D as u32, o_st: D as u32, scale: 0.125 }, rows, MAX_WINDOWS as u32, q2, xk, xv, ca, win)?;
        let x3 = lin(&mut c, &format!("{p}.xout"), ca, D, &format!("{p}.xa.out"), D, true, 0, Some(x2), true)?;
        let h3 = c.norm(&format!("{p}.ln3"), x3, r, &format!("{p}.ln3"), true)?;
        let f = lin(&mut c, &format!("{p}.fc1"), h3, D, &format!("{p}.fc1"), FF, true, 1, None, false)?;
        x = lin(&mut c, &format!("{p}.fc2"), f, FF, &format!("{p}.fc2"), D, true, 0, Some(x3), true)?;
    }
    let hf = c.norm("dec.ln", x, r, "dec.ln", true)?;
    // logits against the tied embedding table [V, 1280]
    let logits = c.inter("logits", r * VOCAB * 4);
    match kern {
        DecKernel::Gemv => ops::gemv(&mut c.b, "logits", GemvRowsSpec { WG_X: 256, SG: 64, RMAX, ACT: 0, HAS_BIAS: false, HAS_RES: false, RES_FIRST: false, OUT_F32: true, RES_F32: false, X_F32: false, W_I8: false, W_F32: false },
            GemvRowsPush { R: rows, N: VOCAB as u32, K: D as u32, ldx: D as u32, ldy: VOCAB as u32, ldr: 0, alpha: 1.0 }, hf, tok, logits, None, None, None)?,
        DecKernel::Blk => ops::gemm(&mut c.b, "logits", GemmKernel::WmmaBlk(GemmWmmaBlkSpec { WG_X: 32 * 4, SG: 32, WM: 1, WN: 2, SGM: 1, SGN: 4, ACT: 0, HAS_BIAS: false, HAS_RES: false, RES_FIRST: false, OUT_F32: true, RES_F32: false, KSTEPS: 2, A_SPLIT: false, B_SPLIT: false, DIRECT_C: false, EPI8: false, A_CONV: false }),
            push(r, VOCAB, D), 1, hf, tok, logits, None, None)?,
    }
    let out_ids = c.b.tensor("top.ids", Kind::Output, (r * TOPK as usize * 4) as u64);
    let out_lp = c.b.tensor("top.lp", Kind::Output, (r * TOPK as usize * 4) as u64);
    let out_stat = c.b.tensor("stat", Kind::Output, (r * 8) as u64);
    let out_full = if full { Some(c.b.tensor("full", Kind::Output, (r * VOCAB * 4) as u64)) } else { None };
    ops::vocab(&mut c.b, "vocab", VocabSpec { KMAX: TOPK, LOGIT_F32: true, WRITE_FULL: full, TS_RULE: false, BLANK_ROW: true },
        VocabPush { V: VOCAB as u32, ld: VOCAB as u32, off: 0, K: TOPK, nsup: sup.len() as u32, TS: VOCAB as u32, blank0: 220, blank1: EOT, use_blank: 0 },
        rows, logits, tsup, rowp, out_ids, out_lp, out_full, out_stat)?;
    let prog = c.b.finish(dev)?;
    if !sup.is_empty() { prog.write(dev, tsup, 0, &u32b(sup))?; }
    let d = DecProg { prog, rows, ids, pos, slot, rowlen, ind, win, rowp, sup: tsup, out_ids, out_lp, out_stat, out_full, nsup: sup.len() };
    // Every row a padding row until the first step: `calibrate` runs the program on whatever its inputs
    // hold, and zeroed inputs would write slot 0 position 0 of the shared self-KV cache (a live
    // window's prompt, when a bucket is first built mid-decode: found by T4/T5).
    d.write_rows(dev, &[], None)?;
    Ok(d)
}

/// One decoder row for a step.
#[derive(Clone, Debug)]
pub struct Row { pub id: u32, pub slot: u32, /// slots of positions 0..pos (the last is `slot`)
    pub ind: Vec<u32>, pub win: u32, pub blank: bool }

pub struct StepOut { pub ids: Vec<[u32; TOPK as usize]>, pub lps: Vec<[f32; TOPK as usize]>, pub stat: Vec<[f32; 2]>, pub full: Option<Vec<f32>>, pub gpu_s: f64, pub max_slice_ms: f64 }

impl DecProg {
    /// Write the rows (padding rows go to the scratch slot), run, read the top candidates.
    pub fn step(&self, dev: &mut Device, rows: &[Row], swap: Option<(usize, usize)>) -> Result<StepOut, Error> {
        self.write_rows(dev, rows, swap)?;
        self.run_read(dev, rows.len())
    }

    fn write_rows(&self, dev: &mut Device, rows: &[Row], swap: Option<(usize, usize)>) -> Result<(), Error> {
        let r = self.rows as usize;
        if rows.len() > r { return Err(Error::Input(format!("{} rows > bucket {r}", rows.len()))); }
        let mut ids = vec![0u32; r];
        let mut pos = vec![0u32; r];
        let mut slot = vec![SCRATCH; r];
        let mut len = vec![1u32; r];
        let mut ind = vec![0u32; r * CTX];
        let mut win = vec![0u32; r];
        let mut rp = vec![0u32; r * 4];
        for i in 0..r { ind[i * CTX] = SCRATCH; }
        for (i, row) in rows.iter().enumerate() {
            let p = row.ind.len() - 1;
            if p >= CTX || row.ind[p] != row.slot { return Err(Error::Input(format!("row {i}: position {p} / slot table"))); }
            ids[i] = row.id;
            pos[i] = p as u32;
            slot[i] = row.slot;
            len[i] = row.ind.len() as u32;
            ind[i * CTX..i * CTX + row.ind.len()].copy_from_slice(&row.ind);
            win[i] = row.win;
            rp[i * 4 + 1] = if row.blank { 2 } else { 0 };
        }
        if let Some((a, b)) = swap {
            // mutation control: rows a and b read each other's KV history
            let (ra, rb) = (ind[a * CTX..(a + 1) * CTX].to_vec(), ind[b * CTX..(b + 1) * CTX].to_vec());
            ind[a * CTX..(a + 1) * CTX].copy_from_slice(&rb);
            ind[b * CTX..(b + 1) * CTX].copy_from_slice(&ra);
            len.swap(a, b);
        }
        let p = &self.prog;
        p.write(dev, self.ids, 0, &u32b(&ids))?;
        p.write(dev, self.pos, 0, &u32b(&pos))?;
        p.write(dev, self.slot, 0, &u32b(&slot))?;
        p.write(dev, self.rowlen, 0, &u32b(&len))?;
        p.write(dev, self.ind, 0, &u32b(&ind))?;
        p.write(dev, self.win, 0, &u32b(&win))?;
        p.write(dev, self.rowp, 0, &u32b(&rp))?;
        Ok(())
    }

    fn run_read(&self, dev: &mut Device, n: usize) -> Result<StepOut, Error> {
        let p = &self.prog;
        let st: RunStats = p.run(dev)?;
        let k = TOPK as usize;
        let ti = as_u32(&p.read(dev, self.out_ids, 0, (n * k * 4) as u64)?);
        let tl = as_f32(&p.read(dev, self.out_lp, 0, (n * k * 4) as u64)?);
        let ts = as_f32(&p.read(dev, self.out_stat, 0, (n.max(1) * 8) as u64)?);
        let full = match self.out_full { Some(t) => Some(as_f32(&p.read(dev, t, 0, (n * VOCAB * 4) as u64)?)), None => None };
        let mut o = StepOut { ids: Vec::with_capacity(n), lps: Vec::with_capacity(n), stat: Vec::with_capacity(n), full, gpu_s: st.gpu_s, max_slice_ms: st.max_slice_ms() };
        for i in 0..n {
            o.ids.push(ti[i * k..(i + 1) * k].try_into().unwrap());
            o.lps.push(tl[i * k..(i + 1) * k].try_into().unwrap());
            o.stat.push([ts[2 * i], ts[2 * i + 1]]);
        }
        Ok(o)
    }
}

/// Name the ops whose calibrated GPU time exceeds the slice budget (they run as their own slice).
fn report_slow(what: &str, p: &Program, slice_ms: f64) {
    if let Some(m) = &p.measured {
        let labels = p.op_labels();
        let total: f64 = m.iter().sum();
        let slow: Vec<String> = m.iter().zip(&labels).filter(|(t, _)| **t * 1e3 > slice_ms).map(|(t, l)| format!("{l} {:.1} ms", t * 1e3)).collect();
        let mut by: BTreeMap<String, f64> = BTreeMap::new();
        for (t, l) in m.iter().zip(&labels) {
            let k: String = l.split('#').next().unwrap_or("").split('.').filter(|x| !x.chars().all(|c| c.is_ascii_digit()) && !x.starts_with('w')).collect::<Vec<_>>().join(".");
            *by.entry(k).or_default() += t * 1e3;
        }
        let mut v: Vec<(String, f64)> = by.into_iter().collect();
        v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        let top: Vec<String> = v.iter().take(8).map(|(k, t)| format!("{k} {t:.0}")).collect();
        eprintln!("{what}: {} ops, {} slices, calibrated {:.1} ms; over {slice_ms} ms: {slow:?}; by kind (ms): {top:?}", m.len(), p.slices.len(), total * 1e3);
    }
}

// ------------------------------------------------------------------------------------------- engine

pub struct Whisper {
    pub weights: Weights,
    pub tokens: Tokens,
    pub cross: CrossCache,
    pub selfc: SelfCache,
    pub kern: DecKernel,
    pub slice_ms: f64,
    enc: BTreeMap<usize, EncProg>,
    dec: BTreeMap<(u32, bool, usize), DecProg>,
    sup: Vec<u32>,
    lang_sup: Vec<u32>,
    /// Mutation control for T4: in every decode step where both are alive, beam 0 of window a and beam
    /// 0 of window b (encoder-batch positions) read each other's KV histories.
    pub swap_rows: Option<(usize, usize)>,
    pub gpu_s: f64,
    pub max_slice_ms: f64,
}

/// A candidate of the beam step: (score, flat index = beam * V + id, beam, id).
#[derive(Clone, Copy, Debug)]
struct Cand { score: f32, flat: u64, beam: usize, id: u32 }

#[derive(Clone, Debug)]
struct Beam { toks: Vec<u32>, hist: Vec<u32>, score: f32 }

struct WinState { beams: Vec<Beam>, hyps: Vec<(f32, Vec<u32>)>, done: bool, top_finished: bool }

impl Whisper {
    pub fn load(dev: &mut Device, model_dir: &Path, cache: &Path, kern: DecKernel) -> Result<Whisper, Error> {
        let bp = pack(model_dir, cache)?;
        let weights = Weights::load(dev, &bp)?;
        let tokens = Tokens::load(model_dir)?;
        let g: serde_json::Value = serde_json::from_slice(&std::fs::read(model_dir.join("generation_config.json"))?).map_err(|e| Error::Input(e.to_string()))?;
        let sup: Vec<u32> = g["suppress_tokens"].as_array().ok_or_else(|| Error::Input("suppress_tokens".into()))?.iter().filter_map(|x| x.as_u64()).map(|x| x as u32).collect();
        let begin: Vec<u32> = g["begin_suppress_tokens"].as_array().map(|a| a.iter().filter_map(|x| x.as_u64()).map(|x| x as u32).collect()).unwrap_or_default();
        if begin != [220, EOT] { return Err(Error::Input(format!("begin_suppress_tokens {begin:?}: the vocab kernel's blank pair is [220, {EOT}]"))); }
        let lang_sup: Vec<u32> = (0..VOCAB as u32).filter(|t| !(LANG0..LANG0 + N_LANGS).contains(t)).collect();
        let mk = |dev: &mut Device, bytes: usize, n: usize| -> Result<Vec<Buffer>, Error> { (0..n).map(|_| dev.alloc(Residence::Gtt, bytes as u64)).collect() };
        let cross = CrossCache { k: mk(dev, MAX_WINDOWS * ENC_T * D * 2, DEC_LAYERS)?, v: mk(dev, MAX_WINDOWS * ENC_T * D * 2, DEC_LAYERS)? };
        let selfc = SelfCache { k: mk(dev, SLOTS * CTX * D * 2, DEC_LAYERS)?, v: mk(dev, SLOTS * CTX * D * 2, DEC_LAYERS)? };
        // zero the caches once: no read of uninitialised memory anywhere (validation, determinism)
        for b in cross.k.iter().chain(&cross.v).chain(&selfc.k).chain(&selfc.v) { let z = vec![0u8; b.bytes as usize]; dev.upload(b, 0, &z)?; }
        Ok(Whisper { weights, tokens, cross, selfc, kern, slice_ms: 4.0, enc: BTreeMap::new(), dec: BTreeMap::new(), sup, lang_sup, swap_rows: None, gpu_s: 0.0, max_slice_ms: 0.0 })
    }

    fn suppress(&self, opts: &Decode) -> Vec<u32> {
        let mut v = Vec::new();
        for &t in &opts.suppress_tokens { if t == -1 { v.extend(&self.sup); } else if t >= 0 { v.push(t as u32); } }
        v.sort();
        v.dedup();
        v
    }

    pub fn encoder(&mut self, dev: &mut Device, nb: usize) -> Result<&mut EncProg, Error> {
        if !self.enc.contains_key(&nb) {
            let mut e = build_encoder(dev, &self.weights, &self.cross, nb, false)?;
            e.prog.calibrate(dev, self.slice_ms)?;
            report_slow("encoder", &e.prog, self.slice_ms);
            self.enc.insert(nb, e);
        }
        Ok(self.enc.get_mut(&nb).unwrap())
    }

    fn decoder(&mut self, dev: &mut Device, rows: usize, full: bool, sup: &[u32]) -> Result<&DecProg, Error> {
        let b = *ROW_BUCKETS.iter().find(|&&b| b as usize >= rows).ok_or_else(|| Error::Input(format!("{rows} rows > {RMAX}")))?;
        let key = (b, full, sup.len());
        if self.dec.get(&key).map(|d| d.nsup != sup.len()).unwrap_or(true) {
            let mut d = build_decoder(dev, &self.weights, &self.cross, &self.selfc, b, self.kern, full, sup)?;
            d.prog.calibrate(dev, self.slice_ms)?;
            report_slow("decoder", &d.prog, self.slice_ms);
            self.dec.insert(key, d);
        }
        let d = self.dec.get(&key).unwrap();
        d.prog.write(dev, d.sup, 0, &u32b(sup))?;
        Ok(d)
    }

    /// Every pipeline built so far (they enter Backend).
    pub fn backend(&self, dev: &Device, opts: &Decode) -> Backend {
        let mut ps: Vec<&Pipeline> = Vec::new();
        for e in self.enc.values() { ps.extend(e.prog.pipelines()); }
        for d in self.dec.values() { ps.extend(d.prog.pipelines()); }
        Backend::derive(&self.weights.blob_index, &format!("f16 dec={}", self.kern.name()), &opts.fingerprint(), &ps, dev.facts())
    }

    /// Encode up to MAX_WINDOWS windows into cross slots 0..n (pcm per window, right-padded to 30 s).
    pub fn encode(&mut self, dev: &mut Device, pcm: &[&[f32]]) -> Result<f64, Error> {
        let nb = pcm.len();
        let e = self.encoder(dev, nb)?;
        let mut buf = vec![0f32; nb * N_SAMPLES];
        for (i, x) in pcm.iter().enumerate() {
            let n = x.len().min(N_SAMPLES);
            buf[i * N_SAMPLES..i * N_SAMPLES + n].copy_from_slice(&x[..n]);
        }
        e.prog.write(dev, e.pcm, 0, &f32b(&buf))?;
        let st = e.prog.run(dev)?;
        self.gpu_s += st.gpu_s;
        self.max_slice_ms = self.max_slice_ms.max(st.max_slice_ms());
        Ok(st.gpu_s)
    }

    fn run_step(&mut self, dev: &mut Device, rows: &[Row], full: bool, sup: &[u32]) -> Result<StepOut, Error> { self.run_step_swap(dev, rows, full, sup, None) }

    fn run_step_swap(&mut self, dev: &mut Device, rows: &[Row], full: bool, sup: &[u32], swap: Option<(usize, usize)>) -> Result<StepOut, Error> {
        let d = self.decoder(dev, rows.len(), full, sup)?;
        let o = d.step(dev, rows, swap)?;
        self.gpu_s += o.gpu_s;
        self.max_slice_ms = self.max_slice_ms.max(o.max_slice_ms);
        Ok(o)
    }

    /// whisperx / CTranslate2 language detection on cross slot 0 (the encoder must have run on the
    /// record's first 30 s): the language token with the highest logit after SOT.
    pub fn detect_language(&mut self, dev: &mut Device) -> Result<u32, Error> {
        let sup = self.lang_sup.clone();
        let o = self.run_step(dev, &[Row { id: SOT, slot: 0, ind: vec![0], win: 0, blank: false }], false, &sup)?;
        Ok(o.ids[0][0])
    }

    /// Beam search (CTranslate2 BeamSearch::search with whisper's prompt handling) over the windows in
    /// cross slots 0..n. Returns per window (tokens, final score, cumulative log-prob).
    pub fn beam(&mut self, dev: &mut Device, n: usize, prompt: &[u32], opts: &Decode) -> Result<Vec<(Vec<u32>, f32, f32)>, Error> {
        let beam = opts.beam_size;
        if n * beam > RMAX as usize || n * prompt.len() > RMAX as usize { return Err(Error::Input("too many rows".into())); }
        let sup = self.suppress(opts);
        let k = TOPK as usize;
        if 2 * beam > k { return Err(Error::Input(format!("beam {beam} needs {} candidates", 2 * beam))); }
        // CTranslate2: max_length = min(448 / 2, 448 - start_step), start_step = prompt length - 1
        let max_len = (opts.max_length / 2).min(opts.max_length - (prompt.len() - 1));
        let max_cand = (beam as f32 * opts.patience).round() as usize;
        let slot = |w: usize, b: usize| (w * beam + b) as u32;
        // the prompt and the start token in one step: row (w, p) at position p
        let mut rows = Vec::new();
        for w in 0..n {
            for (p, &t) in prompt.iter().enumerate() {
                rows.push(Row { id: t, slot: slot(w, 0), ind: vec![slot(w, 0); p + 1], win: w as u32, blank: opts.suppress_blank && p + 1 == prompt.len() });
            }
        }
        let o = self.run_step(dev, &rows, false, &sup)?;
        let mut st: Vec<WinState> = Vec::with_capacity(n);
        let mut cands: Vec<Vec<Cand>> = Vec::with_capacity(n);
        for w in 0..n {
            let i = w * prompt.len() + prompt.len() - 1;
            // first step not expanded: the candidates of the single row, scores = log-probs
            let c: Vec<Cand> = (0..k).map(|j| Cand { score: o.lps[i][j], flat: o.ids[i][j] as u64, beam: 0, id: o.ids[i][j] }).collect();
            cands.push(c);
            st.push(WinState { beams: vec![Beam { toks: vec![], hist: vec![slot(w, 0); prompt.len()], score: 0.0 }], hyps: vec![], done: false, top_finished: false });
        }
        let mut step = 0usize;
        loop {
            // CT2: register finished candidates, keep beam_size active ones
            for w in 0..n {
                if st[w].done { continue; }
                let last = step + 1 == max_len;
                let c = &cands[w];
                let mut secondary = beam;
                let mut next = Vec::with_capacity(beam);
                for kk in 0..beam {
                    let cand = c[kk];
                    let mut nb = kk;
                    if cand.id == EOT || last {
                        if kk == 0 { st[w].top_finished = true; }
                        let parent = &st[w].beams[cand.beam];
                        let mut toks = parent.toks.clone();
                        if cand.id != EOT { toks.push(cand.id); }
                        st[w].hyps.push((cand.score, toks));
                        for (j, cj) in c.iter().enumerate().take(2 * beam).skip(secondary) {
                            if cj.id != EOT { nb = j; secondary = j + 1; break; }
                        }
                    }
                    next.push(c[nb]);
                }
                let finished = last || st[w].hyps.len() >= max_cand;
                if finished { st[w].done = true; continue; }
                let old = std::mem::take(&mut st[w].beams);
                st[w].beams = next.iter().enumerate().map(|(kk, cd)| {
                    let p = &old[cd.beam];
                    let mut toks = p.toks.clone();
                    toks.push(cd.id);
                    // the parent row's history including the position it just wrote
                    let mut hist = p.hist.clone();
                    if step > 0 { hist.push(slot(w, cd.beam)); }
                    let _ = kk;
                    Beam { toks, hist, score: cd.score }
                }).collect();
            }
            if st.iter().all(|s| s.done) { break; }
            step += 1;
            // rows of the alive windows
            let mut rows = Vec::new();
            let mut owner = Vec::new();
            for w in 0..n {
                if st[w].done { continue; }
                for (b, bm) in st[w].beams.iter().enumerate() {
                    let mut ind = bm.hist.clone();
                    ind.push(slot(w, b));
                    rows.push(Row { id: *bm.toks.last().unwrap(), slot: slot(w, b), ind, win: w as u32, blank: false });
                    owner.push((w, b));
                }
            }
            let swap = self.swap_rows.and_then(|(a, b)| {
                let ra = owner.iter().position(|&o| o == (a, 0))?;
                let rb = owner.iter().position(|&o| o == (b, 0))?;
                Some((ra, rb))
            });
            let o = self.run_step_swap(dev, &rows, false, &sup, swap)?;
            for w in 0..n { cands[w].clear(); }
            for (i, &(w, b)) in owner.iter().enumerate() {
                let base = st[w].beams[b].score;
                for j in 0..k {
                    let s = base + o.lps[i][j];
                    cands[w].push(Cand { score: s, flat: b as u64 * VOCAB as u64 + o.ids[i][j] as u64, beam: b, id: o.ids[i][j] });
                }
            }
            for c in cands.iter_mut() {
                c.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal).then(a.flat.cmp(&b.flat)));
                c.truncate(2 * beam);
            }
            // the beams' histories now include this step's position: done in the next registration
            // pass through `hist.push(slot(w, parent))` (step > 0)
        }
        // finalize: score / length ^ penalty, best first
        Ok(st.into_iter().map(|s| {
            let mut h: Vec<(f32, f32, Vec<u32>)> = s.hyps.into_iter().map(|(sc, t)| (sc / (t.len() as f32).powf(opts.length_penalty), sc, t)).collect();
            h.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            let (f, c, t) = h.into_iter().next().unwrap_or((f32::NEG_INFINITY, f32::NEG_INFINITY, vec![]));
            (t, f, c)
        }).collect())
    }

    /// Sampling at temperature `temp` (CTranslate2 greedy search with a random sampler over the full
    /// vocabulary, `best_of` hypotheses per window), Philox keyed by (window, temperature index, step,
    /// hypothesis). Returns per window and hypothesis (tokens, cumulative log-prob).
    pub fn sample(&mut self, dev: &mut Device, keys: &[(usize, usize)], prompt: &[u32], opts: &Decode, temp: f32, ti: u32) -> Result<Vec<Vec<(Vec<u32>, f32)>>, Error> {
        let n = keys.len();
        let h = opts.best_of;
        if n * h > RMAX as usize { return Err(Error::Input("too many rows".into())); }
        let sup = self.suppress(opts);
        let max_len = (opts.max_length / 2).min(opts.max_length - (prompt.len() - 1));
        let slot = |w: usize, b: usize| (w * h + b) as u32;
        let mut seqs: Vec<Vec<(Vec<u32>, f32, Vec<u32>, bool)>> = (0..n).map(|w| (0..h).map(|b| (vec![], 0.0f32, vec![slot(w, b); prompt.len() - 1], false)).collect()).collect();
        // prompt per hypothesis row (each its own slot: the hypotheses are independent sequences)
        let mut rows = Vec::new();
        for w in 0..n { for b in 0..h { for (p, &t) in prompt.iter().enumerate().take(prompt.len() - 1) { rows.push(Row { id: t, slot: slot(w, b), ind: vec![slot(w, b); p + 1], win: w as u32, blank: false }); } } }
        if rows.len() > RMAX as usize {
            for chunk in rows.chunks(RMAX as usize) { self.run_step(dev, chunk, false, &sup)?; }
        } else { self.run_step(dev, &rows, false, &sup)?; }
        for step in 0..max_len {
            let mut rows = Vec::new();
            let mut owner = Vec::new();
            for w in 0..n {
                for b in 0..h {
                    let s = &seqs[w][b];
                    if s.3 { continue; }
                    let mut ind = s.2.clone();
                    ind.push(slot(w, b));
                    let id = if step == 0 { prompt[prompt.len() - 1] } else { *s.0.last().unwrap() };
                    rows.push(Row { id, slot: slot(w, b), ind, win: w as u32, blank: opts.suppress_blank && step == 0 });
                    owner.push((w, b));
                }
            }
            if rows.is_empty() { break; }
            let o = self.run_step(dev, &rows, true, &sup)?;
            let full = o.full.as_ref().unwrap();
            for (i, &(w, b)) in owner.iter().enumerate() {
                let lp = &full[i * VOCAB..(i + 1) * VOCAB];
                let r = philox([step as u32, b as u32, ti, 0], window_key(keys[w]));
                let u = ((r[0] as u64) << 21 ^ (r[1] as u64 >> 11)) as f64 / (1u64 << 53) as f64;
                // p_j proportional to exp(lp_j / T): inverse CDF in id order, in f64
                let mx = lp.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
                let z: f64 = lp.iter().map(|&l| ((l as f64 - mx) / temp as f64).exp()).sum();
                let mut acc = 0.0;
                let mut pick = (0..VOCAB).rev().find(|&j| lp[j].is_finite()).unwrap_or(0);
                for (j, &l) in lp.iter().enumerate() {
                    if !l.is_finite() { continue; }
                    acc += ((l as f64 - mx) / temp as f64).exp() / z;
                    if u < acc { pick = j; break; }
                }
                let s = &mut seqs[w][b];
                s.1 += lp[pick];
                s.2.push(slot(w, b));
                if pick as u32 == EOT || step + 1 == max_len { s.3 = true; if pick as u32 != EOT { s.0.push(pick as u32); } } else { s.0.push(pick as u32); }
            }
        }
        Ok(seqs.into_iter().map(|v| v.into_iter().map(|(t, sc, _, _)| (t, sc)).collect()).collect())
    }

    /// Transcribe windows (sample ranges into `pcm`), MAX_WINDOWS per encoder batch, in order; each
    /// finished window is handed to `sink` (the resumable journal appends it).
    pub fn transcribe(&mut self, dev: &mut Device, pcm: &[f32], windows: &[(usize, usize)], lang: Lang, opts: &Decode, mut sink: impl FnMut(usize, WindowOut)) -> Result<u32, Error> {
        let lang_id = match lang {
            Lang::Token(t) => t,
            Lang::Auto => {
                let head = &pcm[..pcm.len().min(N_SAMPLES)];
                self.encode(dev, &[head])?;
                self.detect_language(dev)?
            }
        };
        let prompt = [SOT, lang_id, TRANSCRIBE, NO_TIMESTAMPS];
        for (bi, chunk) in windows.chunks(MAX_WINDOWS).enumerate() {
            let c0 = cpu_now();
            let g0 = self.gpu_s;
            let slices: Vec<&[f32]> = chunk.iter().map(|&(a, b)| &pcm[a.min(pcm.len())..b.min(pcm.len())]).collect();
            self.encode(dev, &slices)?;
            let res = self.beam(dev, chunk.len(), &prompt, opts)?;
            let mut outs: Vec<WindowOut> = res.into_iter().zip(chunk).map(|((toks, score, cum), &w)| {
                let text = self.tokens.text(&toks);
                let cr = compression_ratio(&text);
                WindowOut { window: w, avg_logprob: cum / (toks.len() as f32 + 1.0), tokens: toks, score, text, temperature: 0.0, compression_ratio: cr, cost: Cost::default() }
            }).collect();
            if opts.fallback {
                let needs = |o: &WindowOut| opts.compression_ratio_threshold.map(|t| o.compression_ratio > t).unwrap_or(false) || opts.log_prob_threshold.map(|t| o.avg_logprob < t).unwrap_or(false);
                let mut all: Vec<Vec<WindowOut>> = outs.iter().map(|o| vec![o.clone()]).collect();
                let mut pending: Vec<usize> = (0..outs.len()).filter(|&i| needs(&outs[i])).collect();
                for (ti, &t) in opts.temperatures.iter().enumerate().skip(1) {
                    if pending.is_empty() { break; }
                    // re-encode the pending windows into slots 0.. (bits per window are batch-invariant)
                    let ps: Vec<&[f32]> = pending.iter().map(|&i| slices[i]).collect();
                    let keys: Vec<(usize, usize)> = pending.iter().map(|&i| chunk[i]).collect();
                    let mut sampled = Vec::new();
                    for (pc, kc) in ps.chunks(RMAX as usize / opts.best_of).zip(keys.chunks(RMAX as usize / opts.best_of)) {
                        self.encode(dev, pc)?;
                        sampled.extend(self.sample(dev, kc, &prompt, opts, t, ti as u32)?);
                    }
                    let mut still = Vec::new();
                    for (pi, &i) in pending.iter().enumerate() {
                        // faster-whisper: the best of best_of by (final) score, then the fallback test
                        let best = sampled[pi].iter().map(|(toks, cum)| (cum / (toks.len() as f32).powf(opts.length_penalty), toks, *cum))
                            .fold(None::<(f32, &Vec<u32>, f32)>, |a, x| match a { Some(y) if y.0 >= x.0 => Some(y), _ => Some(x) }).unwrap();
                        let text = self.tokens.text(best.1);
                        let o = WindowOut { window: chunk[i], tokens: best.1.clone(), score: best.0, avg_logprob: best.2 / (best.1.len() as f32 + 1.0), compression_ratio: compression_ratio(&text), text, temperature: t, cost: Cost::default() };
                        let bad = needs(&o);
                        all[i].push(o.clone());
                        if bad { still.push(i); } else { outs[i] = o; }
                    }
                    pending = still;
                }
                for i in pending {
                    // every temperature failed: faster-whisper keeps the best avg_logprob among those under
                    // the compression threshold, else among all
                    let under: Vec<&WindowOut> = all[i].iter().filter(|o| opts.compression_ratio_threshold.map(|t| o.compression_ratio <= t).unwrap_or(true)).collect();
                    let pool: Vec<&WindowOut> = if under.is_empty() { all[i].iter().collect() } else { under };
                    outs[i] = pool.into_iter().fold(None::<&WindowOut>, |a, x| match a { Some(y) if y.avg_logprob >= x.avg_logprob => Some(y), _ => Some(x) }).unwrap().clone();
                }
            }
            let (cpu, gpu) = (cpu_now() - c0, self.gpu_s - g0);
            let nw = outs.len() as f64;
            for (i, mut o) in outs.into_iter().enumerate() {
                o.cost = Cost { cpu_s: cpu / nw, gpu_s: gpu / nw };
                sink(bi * MAX_WINDOWS + i, o);
            }
        }
        Ok(lang_id)
    }

    pub fn free(self, dev: &mut Device) {
        for (_, e) in self.enc { e.prog.free(dev); }
        for (_, d) in self.dec { d.prog.free(dev); }
        for b in self.cross.k.into_iter().chain(self.cross.v).chain(self.selfc.k).chain(self.selfc.v) { dev.free(b); }
        self.weights.free(dev);
    }
}

/// The parsed reference windows file (`prod_whisper.py windows`): {"samples", "windows": [[a, b], ..]}.
pub fn read_windows(path: &Path) -> Result<Vec<(usize, usize)>, Error> {
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?).map_err(|e| Error::Input(e.to_string()))?;
    Ok(v["windows"].as_array().ok_or_else(|| Error::Input("windows".into()))?.iter()
        .map(|w| (w[0].as_u64().unwrap_or(0) as usize, w[1].as_u64().unwrap_or(0) as usize)).collect())
}

pub fn read_pcm(path: &Path) -> Result<Vec<f32>, Error> { Ok(as_f32(&std::fs::read(path)?)) }

#[cfg(test)]
mod tests {
    use super::*;
    fn file(n: &str) -> Vec<f32> { as_f32(&std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/whisper").join(n)).unwrap()) }

    /// The host-computed constants against whisperx's own (exported by the lab venv: mel_filters.npz,
    /// torch.hann_window(400)).
    #[test]
    fn mel_constants_match_whisperx() {
        let (m, h) = (mel_filters(), hann());
        let (fm, fh) = (file("mel_filters_128.f32"), file("hann_400.f32"));
        assert_eq!(m.len(), fm.len());
        let dm = m.iter().zip(&fm).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let dh = h.iter().zip(&fh).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(dm < 1e-6 && dh < 1e-6, "mel {dm:e} hann {dh:e}");
    }

    #[test]
    fn philox_known_answer() {
        // Random123 kat_vectors: philox4x32_10, ctr = key = 0
        assert_eq!(philox([0; 4], [0; 2]), [0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8]);
    }
}
