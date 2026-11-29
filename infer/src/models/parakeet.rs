//! Parakeet-TDT-0.6b-v3 (nvidia/parakeet-tdt-0.6b-v3 @ 541d1f9, the HF safetensors export of the
//! .nemo): whole file to tokens with frames and durations, then words with times as NeMo's
//! `transcribe(timestamps=True)` gives them.
//!
//! The checkpoint (MEASURED from config.json and the safetensors):
//! - features: NeMo preprocessor (preemphasis 0.97, hann 400 centred in n_fft 512, hop 160, centre zero
//!   padding, power, 128 slaney mels, log(x + 2^-24), per_feature normalisation over the valid frames
//!   with the unbiased std + 1e-5, frames past the valid length 0);
//! - dw_striding subsampling 8x: conv 3x3 s2 (1 -> 256) + ReLU, 2 x [depthwise 3x3 s2, pointwise,
//!   ReLU], rows past each stage's length 0, flatten (c, f) -> Linear 4096 -> 1024;
//! - 24 FastConformer layers, no linear biases: x += 0.5 FF(LN x); x += MHSA_relpos(LN x) (8 x 128,
//!   Transformer-XL u/v biases, relative_k_proj of the sin/cos table); x += Conv(LN x) (pointwise 2048,
//!   GLU, rows past the length 0, depthwise k9, BatchNorm, SiLU, pointwise); x += 0.5 FF(LN x); LN;
//! - TDT head: encoder_projector 1024 -> 640; predictor = embedding 8193 x 640 + 2-layer LSTM 640 +
//!   projector; joint = Linear(relu(enc + pred)) -> 8192 tokens + blank + 5 durations [0..4].
//!
//! The GPU runs four programs: features (2048 mel frames per run), subsampling (128 encoder frames per
//! run, overlapping windows so every chunk sees its real neighbours), the encoder (B slots x Tb rows,
//! the whole file, full or local attention) and the decode program (S greedy steps of all slots per
//! run, the predictor, joint and NeMo label-looping control resident on the device: K14 tdt). The host
//! does the per-feature statistics, the chunk windows, and the words.
//!
//! Attention: full relative-position attention while the encoder length is at most `FULL_MAX` frames,
//! local [128, 128] (NeMo `rel_pos_local_attn`, the model card's long-form setting) above it.

use crate::blob::{self, Blob, Format};
use crate::ops::{self, GemmKernel, Offs};
use crate::plan::{Builder, Kind, Program, RunStats, T};
use crate::vk::*;
use crate::{Backend, Error};
use std::collections::BTreeMap;
use std::path::Path;

pub const REVISION: &str = "541d1f99c6b0c3cd0b11a95167540bb8edefd82b";
pub const D: u32 = 1024;
pub const HEADS: u32 = 8;
pub const HD: u32 = 128;
pub const FF: u32 = 4096;
pub const LAYERS: usize = 24;
pub const MELS: u32 = 128;
pub const NFFT: u32 = 512;
pub const NB: u32 = NFFT / 2 + 1;
pub const HOP: u32 = 160;
pub const WINLEN: usize = 400;
pub const SUBC: u32 = 256;
pub const PRED: u32 = 640;
pub const VOCAB: u32 = 8193;
pub const BLANK: u32 = 8192;
pub const NDUR: u32 = 5;
pub const JOUT: u32 = VOCAB + NDUR;
pub const MAXSYM: u32 = 10;
pub const KCONV: u32 = 9;
pub const EPS: f32 = 1e-5;
pub const PREEMPH: f32 = 0.97;
pub const LOG_GUARD: f32 = 1.0 / 16777216.0;
pub const NORM_EPS: f32 = 1e-5;
/// local attention context (NeMo att_context_size [128, 128])
pub const LOCAL_W: u32 = 128;
/// full attention up to this many encoder frames (655 s); local above (a stated choice, see report)
pub const FULL_MAX: u32 = 8192;
/// mel frames per features run
pub const FC: u32 = 2048;
pub const FC_SAMPLES: u32 = (FC - 1) * HOP + NFFT;
/// encoder frames per subsampling run, and its mel / stage windows (halo rows included)
pub const SC: u32 = 128;
pub const S0: u32 = 8 * SC + 7;
pub const S1: u32 = 4 * SC + 3;
pub const S2: u32 = 2 * SC + 1;
/// encoder buckets are multiples of this many rows
pub const BUCKET: u32 = 256;
/// rows per block of the FF intermediates
pub const FB: u32 = 2048;
/// decode steps per decode run
pub const STEPS: u32 = 24;
/// lanes per query of the attention kernel (K5b SGQ)
pub const ATT_LPQ: u32 = 4;
/// K5b tile (lanes per query, key chunk): ATT_LPQ / ATT_KC unless PARAKEET_ATT="lpq,kc" (tuning runs)
pub fn att_tile() -> (u32, u32) {
    std::env::var("PARAKEET_ATT").ok().and_then(|v| { let mut it = v.split(',').filter_map(|x| x.parse().ok()); Some((it.next()?, it.next()?)) }).unwrap_or((ATT_LPQ, ATT_KC))
}
pub const ATT_KC: u32 = 32;
/// slice target (ms of GPU time per submission): the wav2vec2 / Nemotron figure (the 860M drives the desktop)
pub const SLICE_MS: f64 = 4.0;
/// seconds per encoder frame (window_stride 0.01 x subsampling 8)
pub const FRAME_S: f64 = 0.08;

fn f32s(b: &[u8]) -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() }
fn u32s(b: &[u8]) -> Vec<u32> { b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() }
fn bytes32(v: &[f32]) -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() }
fn bytesu(v: &[u32]) -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() }

/// hann(400, periodic=False) centred in 512 (torch.stft's window padding), f64 rounded once.
pub fn window() -> Vec<f32> {
    let mut w = vec![0f32; NFFT as usize];
    let off = (NFFT as usize - WINLEN) / 2;
    for i in 0..WINLEN { w[off + i] = (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (WINLEN - 1) as f64).cos()) as f32; }
    w
}

static MEL_BYTES: &[u8] = include_bytes!("../../fixtures/parakeet/mel_128x257.f32");

/// The feature extractor's slaney mel filter bank [128 x 257] as the HF ParakeetFeatureExtractor holds
/// it in f32 (dumped from the pinned revision; the same bytes as the Nemotron fixture).
pub fn mel_filters() -> Vec<f32> { f32s(MEL_BYTES) }

/// The real DFT basis [2 * 257, 512]: rows cos(2 pi b n / N), then -sin, exact argument reduction,
/// as (hi, lo): hi = f32(basis), lo = f32(basis - hi) (f64 differences), so hi + lo carries the basis to
/// ~2^-48 and the DFT's error is its summation's, not the basis rounding's.
pub fn dft_basis_split() -> (Vec<f32>, Vec<f32>) {
    let n = NFFT as usize;
    let mut hi = vec![0f32; 2 * NB as usize * n];
    let mut lo = vec![0f32; 2 * NB as usize * n];
    for b in 0..NB as usize {
        for i in 0..n {
            let a = 2.0 * std::f64::consts::PI * ((b * i) % n) as f64 / n as f64;
            for (row, v) in [(b, a.cos()), (NB as usize + b, -a.sin())] {
                let h = v as f32;
                hi[row * n + i] = h;
                lo[row * n + i] = (v - h as f64) as f32;
            }
        }
    }
    (hi, lo)
}

pub fn dft_basis() -> Vec<f32> {
    let n = NFFT as usize;
    let mut v = vec![0f32; 2 * NB as usize * n];
    for b in 0..NB as usize {
        for i in 0..n {
            let a = 2.0 * std::f64::consts::PI * ((b * i) % n) as f64 / n as f64;
            v[b * n + i] = a.cos() as f32;
            v[(NB as usize + b) * n + i] = (-a.sin()) as f32;
        }
    }
    v
}

/// The relative position table [npos, 1024]: row x holds relative distance `center - x`, interleaved
/// (sin, cos) of distance * inv_freq as the HF ParakeetEncoderRelPositionalEncoding computes it in f32.
pub fn pos_table(npos: u32, center: u32) -> Vec<f32> {
    let h = (D / 2) as usize;
    let inv: Vec<f32> = (0..h).map(|i| { let e = (2 * i) as f32 / D as f32; 1.0f32 / (10000f64.powf(e as f64) as f32) }).collect();
    let mut t = vec![0f32; npos as usize * D as usize];
    for x in 0..npos as usize {
        let r = center as f32 - x as f32;
        for i in 0..h {
            let f = r * inv[i];
            t[x * D as usize + 2 * i] = (f as f64).sin() as f32;
            t[x * D as usize + 2 * i + 1] = (f as f64).cos() as f32;
        }
    }
    t
}

// ------------------------------------------------------------------------------------------- packing

/// Pack the HF safetensors checkpoint into a weight blob. GEMM matrices (`.w`) are stored three ways:
/// f16 hi rows (`.w`), f16 lo rows (`.wl`), f32 rows (`.wf`); decoder matrices (`.m`), conv kernels
/// (`.k`) and vectors f32. q/k/v stay separate; BatchNorm is folded (f64) into the depthwise conv.
pub fn pack(safetensors: &Path, out: &Path) -> Result<Vec<blob::Entry>, Error> {
    let file = std::fs::File::open(safetensors)?;
    let map = unsafe { memmap2::Mmap::map(&file)? };
    let st = safetensors::SafeTensors::deserialize(&map).map_err(|e| Error::Blob(e.to_string()))?;
    let mut used = 0usize;
    let mut counters = 0usize;
    let mut get = |n: &str| -> Result<(Vec<u64>, Vec<f32>), Error> {
        let t = st.tensor(n).map_err(|e| Error::Blob(format!("{n}: {e}")))?;
        used += 1;
        Ok((t.shape().iter().map(|x| *x as u64).collect(), blob::tensor_f32(&t)?))
    };
    let mut ts = Sink(blob::StreamWriter::new(out)?, None);
    let mat = |ts: &mut Sink, name: &str, s: Vec<u64>, v: Vec<f32>| {
        let (r, c) = (s[0], s[1..].iter().product::<u64>());
        let (_, lo) = blob::split_f16(&v);
        ts.push((format!("{name}.w"), vec![r, c], v.clone()));
        ts.push((format!("{name}.wl"), vec![r, c], lo));
        ts.push((format!("{name}.wf"), vec![r, c], v));
    };
    let e = "encoder.subsampling.";
    let (s, v) = get(&format!("{e}layers.0.weight"))?; ts.push(("sub.c1.k".into(), vec![s[0], 9], v));
    let (s, v) = get(&format!("{e}layers.0.bias"))?; ts.push(("sub.c1.b".into(), s, v));
    for (i, (dw, pw)) in [(2, 3), (5, 6)].iter().enumerate() {
        let (s, v) = get(&format!("{e}layers.{dw}.weight"))?; ts.push((format!("sub.dw{}.k", i + 2), vec![s[0], 9], v));
        let (s, v) = get(&format!("{e}layers.{dw}.bias"))?; ts.push((format!("sub.dw{}.b", i + 2), s, v));
        let (s, v) = get(&format!("{e}layers.{pw}.weight"))?; mat(&mut ts, &format!("sub.pw{}", i + 2), s, v);
        let (s, v) = get(&format!("{e}layers.{pw}.bias"))?; ts.push((format!("sub.pw{}.b", i + 2), s, v));
    }
    let (s, v) = get(&format!("{e}linear.weight"))?; mat(&mut ts, "sub.lin", s, v);
    let (s, v) = get(&format!("{e}linear.bias"))?; ts.push(("sub.lin.b".into(), s, v));
    for i in 0..LAYERS {
        let p = format!("encoder.layers.{i}.");
        let l = format!("L{i}.");
        for (a, b) in [("feed_forward1.linear1", "ff1.w1"), ("feed_forward1.linear2", "ff1.w2"), ("feed_forward2.linear1", "ff2.w1"), ("feed_forward2.linear2", "ff2.w2"),
            ("self_attn.q_proj", "q"), ("self_attn.k_proj", "k"), ("self_attn.v_proj", "v"), ("self_attn.o_proj", "o"), ("self_attn.relative_k_proj", "pos"),
            ("conv.pointwise_conv1", "pw1"), ("conv.pointwise_conv2", "pw2")] {
            let (s, v) = get(&format!("{p}{a}.weight"))?;
            mat(&mut ts, &format!("{l}{b}"), s, v);
        }
        for (a, b) in [("norm_feed_forward1", "ln_ff1"), ("norm_self_att", "ln_att"), ("norm_conv", "ln_conv"), ("norm_feed_forward2", "ln_ff2"), ("norm_out", "ln_out")] {
            let (s, v) = get(&format!("{p}{a}.weight"))?; ts.push((format!("{l}{b}.g"), s, v));
            let (s, v) = get(&format!("{p}{a}.bias"))?; ts.push((format!("{l}{b}.b"), s, v));
        }
        let (s, v) = get(&format!("{p}self_attn.bias_u"))?; ts.push((format!("{l}bu"), vec![s.iter().product()], v));
        let (s, v) = get(&format!("{p}self_attn.bias_v"))?; ts.push((format!("{l}bv"), vec![s.iter().product()], v));
        // BatchNorm (eval) folded into the depthwise conv, in f64: w' = w g / sqrt(rv + eps), b' = beta - rm g / sqrt(rv + eps)
        let (_, w) = get(&format!("{p}conv.depthwise_conv.weight"))?;
        let (_, g) = get(&format!("{p}conv.norm.weight"))?;
        let (_, bt) = get(&format!("{p}conv.norm.bias"))?;
        let (_, rm) = get(&format!("{p}conv.norm.running_mean"))?;
        let (_, rv) = get(&format!("{p}conv.norm.running_var"))?;
        st.tensor(&format!("{p}conv.norm.num_batches_tracked")).map_err(|e| Error::Blob(e.to_string()))?;
        counters += 1;
        let mut wk = vec![0f32; (D * KCONV) as usize];
        let mut bk = vec![0f32; D as usize];
        for c in 0..D as usize {
            let sc = g[c] as f64 / (rv[c] as f64 + EPS as f64).sqrt();
            for k in 0..KCONV as usize { wk[c * KCONV as usize + k] = (w[c * KCONV as usize + k] as f64 * sc) as f32; }
            bk[c] = (bt[c] as f64 - rm[c] as f64 * sc) as f32;
        }
        ts.push((format!("{l}dw.k"), vec![D as u64, KCONV as u64], wk));
        ts.push((format!("{l}dw.b"), vec![D as u64], bk));
    }
    let (s, v) = get("encoder_projector.weight")?; mat(&mut ts, "encp", s, v);
    let (s, v) = get("encoder_projector.bias")?; ts.push(("encp.b".into(), s, v));
    let (s, v) = get("decoder.embedding.weight")?; ts.push(("dec.emb".into(), s, v));
    for l in 0..2 {
        let (s, v) = get(&format!("decoder.lstm.weight_ih_l{l}"))?; ts.push((format!("dec.ih{l}.m"), s, v));
        let (s, v) = get(&format!("decoder.lstm.weight_hh_l{l}"))?; ts.push((format!("dec.hh{l}.m"), s, v));
        let (_, bi) = get(&format!("decoder.lstm.bias_ih_l{l}"))?;
        let (_, bh) = get(&format!("decoder.lstm.bias_hh_l{l}"))?;
        let b: Vec<f32> = bi.iter().zip(&bh).map(|(a, b)| (*a as f64 + *b as f64) as f32).collect();
        ts.push((format!("dec.b{l}"), vec![b.len() as u64], b));
    }
    let (s, v) = get("decoder.decoder_projector.weight")?; ts.push(("dec.proj.m".into(), s, v));
    let (s, v) = get("decoder.decoder_projector.bias")?; ts.push(("dec.proj.b".into(), s, v));
    let (s, v) = get("joint.head.weight")?;
    if s != [JOUT as u64, PRED as u64] { return Err(Error::Blob(format!("joint head shape {s:?}"))); }
    ts.push(("joint.m".into(), s, v));
    let (s, v) = get("joint.head.bias")?; ts.push(("joint.b".into(), s, v));
    let n_st = st.names().len();
    let used = used + counters;
    if used != n_st { return Err(Error::Blob(format!("packed {used} checkpoint tensors, the file has {n_st}"))); }
    let (dh, dl) = dft_basis_split();
    mat(&mut ts, "dft", vec![2 * NB as u64, NFFT as u64], dh);
    mat(&mut ts, "dftlo", vec![2 * NB as u64, NFFT as u64], dl);
    mat(&mut ts, "mel", vec![MELS as u64, NB as u64], mel_filters());
    ts.push(("window".into(), vec![NFFT as u64], window()));
    if let Some(e) = ts.1.take() { return Err(e); }
    ts.0.finish()
}

/// Streams packed tensors to the blob (one in memory at a time); the first error is kept.
struct Sink(blob::StreamWriter, Option<Error>);
impl Sink {
    fn push(&mut self, (name, shape, v): (String, Vec<u64>, Vec<f32>)) {
        if self.1.is_some() { return; }
        let f = if (name.ends_with(".w") || name.ends_with(".wl")) && shape.len() == 2 { Format::F16Rows } else { Format::F32 };
        if let Err(e) = self.0.add(&name, &shape, &v, f) { self.1 = Some(e); }
    }
}

/// The precision plan of the GEMMs (its name enters `Backend`). Attention, convs, norms, the
/// predictor and the joint are f32 in every plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Precision {
    /// f32 activations and weights on K2 (packed FMA), one sequential sum over K.
    F32Fma,
    /// F32Fma with every 16-wide k tile summed from zero and the tiles added in order (K2 PARTS = K/16).
    F32FmaTiled,
    /// F32Fma summed in three levels: tiles of 16, groups of 16 tiles, groups in order (K2 GT = 16).
    F32FmaTree,
    /// f32 activations; weights as hi/lo f16 pairs on the matrix units: hi*hi + (hi*lo + lo*hi) 2^-11.
    F32Split,
    /// f32 activations (hi/lo split), weights rounded to f16 once: exact products of f32 A with f16 B.
    F16W,
}
impl Precision {
    pub fn name(self) -> &'static str { match self { Precision::F32Fma => "parakeet-f32fma-v1", Precision::F32FmaTiled => "parakeet-f32fma-tiled-v1", Precision::F32FmaTree => "parakeet-f32fma-tree-v1", Precision::F32Split => "parakeet-f32split-v1", Precision::F16W => "parakeet-f16w-v1" } }
    pub fn parse(s: &str) -> Option<Precision> { match s { "fma" | "f32fma" => Some(Precision::F32Fma), "fmatiled" => Some(Precision::F32FmaTiled), "fmatree" => Some(Precision::F32FmaTree), "split" | "f32split" => Some(Precision::F32Split), "f16w" => Some(Precision::F16W), _ => None } }
}

/// The checkpoint's weights in device memory (GTT), shared by every program.
pub struct Weights { bufs: BTreeMap<String, Buffer>, pub address: [u8; 32], pub precision: Precision }

impl Weights {
    pub fn load(dev: &mut Device, b: &Blob, precision: Precision) -> Result<Weights, Error> {
        let mut bufs = BTreeMap::new();
        for name in b.entries.keys() {
            let fma = matches!(precision, Precision::F32Fma | Precision::F32FmaTiled | Precision::F32FmaTree);
            let used = if name.ends_with(".wf") { fma } else if name.ends_with(".wl") { precision == Precision::F32Split } else if name.ends_with(".w") { !fma } else { true };
            let used = (used || name.starts_with("dft") || name.starts_with("mel.")) && !(name.ends_with(".wl") && precision != Precision::F32Split && (name.starts_with("dft") || name.starts_with("mel.")));
            if used { bufs.insert(name.clone(), b.upload(dev, name, Residence::Gtt)?); }
        }
        if !bufs.contains_key("L23.ln_out.g") || !bufs.contains_key("joint.m") { return Err(Error::Blob("blob is not a Parakeet pack".into())); }
        Ok(Weights { bufs, address: b.index_hash, precision })
    }
    fn t(&self, b: &mut Builder, name: &str) -> Result<T, Error> {
        let buf = self.bufs.get(name).ok_or_else(|| Error::Blob(format!("weights lack {name}")))?;
        Ok(b.external(name, Kind::Weight, Device::handle(buf)))
    }
    pub fn bytes(&self) -> u64 { self.bufs.values().map(|b| b.bytes).sum() }
    pub fn free(self, dev: &mut Device) { for (_, b) in self.bufs { dev.free(b); } }
}

// -------------------------------------------------------------------------------------------- programs

const ACT_NONE: u32 = 0;
const ACT_SILU: u32 = 2;
const ACT_RELU: u32 = 3;

fn gp(m: u32, n: u32, k: u32, lda: u32, ldb: u32, ldc: u32, ldr: u32) -> GemmFmaPush {
    GemmFmaPush { M: m, N: n, K: k, lda, ldb, ldc, ldr, sa: 0, sb: 0, sc: 0, sr: 0, alpha: 1.0 }
}

fn kernel(pr: Precision, act: u32, bias: bool, res: bool, m: u32, n: u32, k: u32) -> GemmKernel {
    let direct = m % 64 == 0 && n % 64 == 0;
    match pr {
        Precision::F32Split | Precision::F16W => GemmKernel::WmmaBlk(GemmWmmaBlkSpec { WG_X: 128, SG: 32, WM: 2, WN: 2, SGM: 2, SGN: 2, ACT: act, HAS_BIAS: bias, HAS_RES: res, RES_FIRST: false,
            OUT_F32: true, RES_F32: true, KSTEPS: 1, A_SPLIT: true, B_SPLIT: pr == Precision::F32Split, DIRECT_C: direct, EPI8: false, A_CONV: false }),
        Precision::F32Fma | Precision::F32FmaTiled | Precision::F32FmaTree => GemmKernel::Fma(GemmFmaSpec { GT: if pr == Precision::F32FmaTree && k > 256 { 16 } else { 0 }, TM: 4, TN: 4, PARTS: if pr != Precision::F32Fma { k.div_ceil(16) } else { 1 }, ACT: act, HAS_BIAS: bias, HAS_RES: res, RES_FIRST: false, OUT_F32: true, RES_F32: true, A_F32: true, B_F32: true }),
    }
}

/// A tensor read back for T1: `rows_per_slot` rows of `cols` f32 per slot.
#[derive(Clone, Debug)]
pub struct Tap { pub name: String, pub t: T, pub rows_per_slot: u32, pub cols: u32 }

struct Ctx<'a> { b: Builder, w: &'a Weights, pr: Precision, taps: Vec<Tap>, want_taps: bool }
impl Ctx<'_> {
    fn wt(&mut self, name: &str) -> Result<T, Error> { self.w.t(&mut self.b, name) }
    fn act(&mut self, name: &str, slots: u32, rows_per_slot: u32, cols: u32, tap: bool) -> T {
        let bytes = (slots as u64 * rows_per_slot as u64 * cols as u64) * 4;
        if self.want_taps && tap {
            let t = self.b.tensor(name, Kind::Output, bytes);
            self.taps.push(Tap { name: name.into(), t, rows_per_slot, cols });
            t
        } else { self.b.tensor(name, Kind::Intermediate, bytes) }
    }
    /// C = act(alpha * A W^T + bias) + res on views (byte offsets).
    #[allow(clippy::too_many_arguments)]
    fn gemm(&mut self, label: &str, wname: &str, bias: Option<&str>, act: u32, alpha: f32, p: GemmFmaPush, a: T, c: T, res: Option<T>, off: Offs) -> Result<(), Error> {
        let (w, wl) = match self.pr {
            Precision::F32Split => (self.wt(&format!("{wname}.w"))?, Some(self.wt(&format!("{wname}.wl"))?)),
            Precision::F16W => (self.wt(&format!("{wname}.w"))?, None),
            Precision::F32Fma | Precision::F32FmaTiled | Precision::F32FmaTree => (self.wt(&format!("{wname}.wf"))?, None),
        };
        let bi = match bias { Some(n) => Some(self.wt(n)?), None => None };
        let k = kernel(self.pr, act, bi.is_some(), res.is_some(), p.M, p.N, p.K);
        let mut p = p;
        p.alpha = alpha;
        ops::gemm_split(&mut self.b, label, k, p, 1, a, w, wl, c, bi, res, off)
    }
    fn ln(&mut self, label: &str, rows: u32, x: T, y: T, g: &str) -> Result<(), Error> {
        let (gg, bt) = (self.wt(&format!("{g}.g"))?, self.wt(&format!("{g}.b"))?);
        ops::norm(&mut self.b, label, NormSpec { WG_X: 256, MODE: 0, IN_F32: true, OUT_F32: true }, NormPush { rows, W: D, ldi: D, ldo: D, gridx: 0, eps: EPS }, x, y, Some(gg), Some(bt))
    }
    fn gemv(&mut self, label: &str, wname: &str, bias: Option<&str>, rows: u32, n: u32, k: u32, x: T, xoff: u64, y: T, res: Option<T>) -> Result<(), Error> {
        let w = self.wt(wname)?;
        let bi = match bias { Some(n) => Some(self.wt(n)?), None => None };
        let s = GemvRowsSpec { WG_X: 256, SG: 64, RMAX: 8, ACT: 0, HAS_BIAS: bi.is_some(), HAS_RES: res.is_some(), RES_FIRST: false, OUT_F32: true, RES_F32: true, X_F32: true, W_I8: false, W_F32: true };
        let p = GemvRowsPush { R: rows, N: n, K: k, ldx: k, ldy: n, ldr: n, alpha: 1.0 };
        if xoff == 0 { return ops::gemv(&mut self.b, label, s, p, x, w, y, bi, res, None); }
        Err(Error::Plan(format!("{label}: gemv input views are separate tensors")))
    }
}

/// Features for `FC` mel frames: samples (preemphasised, centre padding included) in, log-mel [FC, 128] out.
pub struct FeatProgram { pub prog: Program, samples: T, logmel: T }

pub fn build_feat(dev: &mut Device, w: &Weights) -> Result<FeatProgram, Error> {
    // features are f32 in every plan (f16 weights there cost 1000x torch's error, T1): FMA with the
    // three-level sum, the DFT against the basis as hi + lo
    let pr = Precision::F32FmaTree;
    let mut cx = Ctx { b: Builder::new(), w, pr, taps: Vec::new(), want_taps: false };
    let f = FC;
    let samples = cx.b.tensor("samples", Kind::Input, FC_SAMPLES as u64 * 4);
    let win = cx.wt("window")?;
    let fr = cx.act("frames", 1, f, NFFT, false);
    ops::features(&mut cx.b, "frame", FeaturesSpec { MODE: 0, PAD: 0, REMOVE_DC: false, KIND: 0 },
        FeaturesPush { n: FC_SAMPLES, F: f, NFFT, L: NFFT, HOP, off: 0, scale: 1.0, ..Default::default() }, samples, Some(win), fr)?;
    let spec = cx.act("spec", 1, f, 2 * NB, false);
    let spec_hi = cx.act("spec.hi", 1, f, 2 * NB, false);
    cx.gemm("dft", "dft", None, ACT_NONE, 1.0, gp(f, 2 * NB, NFFT, NFFT, NFFT, 2 * NB, 0), fr, spec_hi, None, Offs::default())?;
    cx.gemm("dft.lo", "dftlo", None, ACT_NONE, 1.0, gp(f, 2 * NB, NFFT, NFFT, NFFT, 2 * NB, 2 * NB), fr, spec, Some(spec_hi), Offs::default())?;
    let pw = cx.act("power", 1, f, NB, false);
    ops::features(&mut cx.b, "power", FeaturesSpec { MODE: 1, PAD: 0, REMOVE_DC: false, KIND: 0 }, FeaturesPush { F: f, NB, ld: 2 * NB, ..Default::default() }, spec, None, pw)?;
    let ml = cx.act("mel", 1, f, MELS, false);
    cx.gemm("melfb", "mel", None, ACT_NONE, 1.0, gp(f, MELS, NB, NB, NB, MELS, 0), pw, ml, None, Offs::default())?;
    let logmel = cx.b.tensor("logmel", Kind::Output, (f * MELS) as u64 * 4);
    ops::features(&mut cx.b, "log", FeaturesSpec { MODE: 2, PAD: 0, REMOVE_DC: false, KIND: 0 }, FeaturesPush { n: f * MELS, guard: LOG_GUARD, floor_: 0.0, mul: 1.0, ..Default::default() }, ml, None, logmel)?;
    let prog = cx.b.finish(dev)?;
    Ok(FeatProgram { prog, samples, logmel })
}

impl FeatProgram {
    pub fn run(&mut self, dev: &mut Device, samples: &[f32], calibrated: &mut bool) -> Result<(Vec<f32>, RunStats), Error> {
        if samples.len() != FC_SAMPLES as usize { return Err(Error::Input("features run length".into())); }
        self.prog.write(dev, self.samples, 0, &bytes32(samples))?;
        let st = if *calibrated { self.prog.run(dev)? } else { *calibrated = true; self.prog.calibrate(dev, SLICE_MS)? };
        Ok((f32s(&self.prog.read(dev, self.logmel, 0, (FC * MELS) as u64 * 4)?), st))
    }
    pub fn free(self, dev: &mut Device) { self.prog.free(dev); }
}

/// The subsampling of `SC` encoder frames per slot from a window of `S0` normalised mel rows.
pub struct SubProgram { pub prog: Program, pub slots: u32, mel: T, b0: T, b1: T, b2: T, b3: T, out: T, pub taps: Vec<Tap> }

/// Per slot and chunk: the window's first absolute rows and the valid [lo, hi) per stage (local rows).
#[derive(Clone, Copy, Debug, Default)]
pub struct SubBounds { pub st: [(u32, u32); 4] }

pub fn build_sub(dev: &mut Device, w: &Weights, slots: u32, taps: bool) -> Result<SubProgram, Error> {
    let mut cx = Ctx { b: Builder::new(), w, pr: w.precision, taps: Vec::new(), want_taps: taps };
    let bsz = slots;
    let c = SUBC;
    let mel = cx.b.tensor("mel", Kind::Input, (bsz * S0 * MELS) as u64 * 4);
    let b0 = cx.b.tensor("b0", Kind::Input, bsz as u64 * 8);
    let b1 = cx.b.tensor("b1", Kind::Input, (bsz * c) as u64 * 8);
    let b2 = cx.b.tensor("b2", Kind::Input, (bsz * c) as u64 * 8);
    let b3 = cx.b.tensor("b3", Kind::Input, (bsz * c) as u64 * 8);
    // mel rows outside the valid frames (and outside the file) are exactly 0
    let m0 = cx.act("mel.masked", bsz, S0, MELS, false);
    ops::eltwise(&mut cx.b, "mask0", EltwiseSpec { OP: 35, IN_F32: true, OUT_F32: true }, EltwisePush { n: 0, rows: bsz * S0, cols: MELS, is0: S0, is1: 0, os0: 0, os1: 0 }, mel, Some(b0), m0)?;
    let cs = |m: u32| Conv2dSpec { MODE: 0, ACT: m, HAS_BIAS: true, HAS_RES: false, RES_FIRST: false, IN_F32: true, OUT_F32: true, W_F32: true, VEC8: false };
    // conv1 3x3 s2 (time without padding: the window carries its halo), 1 -> 256, ReLU
    let y1 = cx.act("sub.y1", bsz, c * S1, 64, false);
    let (k1, kb1) = (cx.wt("sub.c1.k")?, cx.wt("sub.c1.b")?);
    conv2d_rows(&mut cx.b, "sub.c1", cs(ACT_RELU), Conv2dPush { B: bsz, Cin: 1, H: S0, W: MELS, Cout: c, Ho: S1, Wo: 64, KH: 3, KW: 3, SY: 2, SX: 2, PY: 0, PX: 1, G: 1, alpha: 1.0, lsh: 0 }, m0, k1, y1, kb1)?;
    let y1m = cx.act("sub.y1m", bsz, c * S1, 64, true);
    ops::eltwise(&mut cx.b, "mask1", EltwiseSpec { OP: 35, IN_F32: true, OUT_F32: true }, EltwisePush { n: 0, rows: bsz * c * S1, cols: 64, is0: S1, is1: 0, os0: 0, os1: 0 }, y1, Some(b1), y1m)?;
    let mut x = y1m;
    let (mut hin, mut win) = (S1, 64u32);
    for (st, (hout, bnd)) in [(2u32, (S2, b2)), (3, (SC, b3))] {
        let wout = win / 2;
        let dw = cx.act(&format!("sub.dw{st}"), bsz, c * hout, wout, false);
        let (k, kb) = (cx.wt(&format!("sub.dw{st}.k"))?, cx.wt(&format!("sub.dw{st}.b"))?);
        conv2d_rows(&mut cx.b, &format!("sub.dw{st}"), cs(ACT_NONE), Conv2dPush { B: bsz, Cin: c, H: hin, W: win, Cout: c, Ho: hout, Wo: wout, KH: 3, KW: 3, SY: 2, SX: 2, PY: 0, PX: 1, G: c, alpha: 1.0, lsh: 0 }, x, k, dw, kb)?;
        // pointwise 1x1 as a GEMM over pixels: NCHW -> [pixels, C], GEMM, back
        let px = hout * wout;
        let tr = cx.act(&format!("sub.t{st}"), bsz, px, c, false);
        let pwo = cx.act(&format!("sub.pw{st}"), bsz, px, c, false);
        let back = cx.act(&format!("sub.y{st}"), bsz, c * hout, wout, false);
        for b in 0..bsz {
            let (io, oo) = ((b * c * px) as u64 * 4, (b * px * c) as u64 * 4);
            ops::eltwise_at(&mut cx.b, &format!("sub.t{st}.{b}"), EltwiseSpec { OP: 30, IN_F32: true, OUT_F32: true }, EltwisePush { n: 0, rows: px, cols: c, is0: 1, is1: px, os0: c, os1: 1 }, dw, io, tr, oo)?;
        }
        cx.gemm(&format!("sub.pw{st}.gemm"), &format!("sub.pw{st}"), Some(&format!("sub.pw{st}.b")), ACT_RELU, 1.0, gp(bsz * px, c, c, c, c, c, 0), tr, pwo, None, Offs::default())?;
        for b in 0..bsz {
            let (io, oo) = ((b * px * c) as u64 * 4, (b * c * px) as u64 * 4);
            ops::eltwise_at(&mut cx.b, &format!("sub.b{st}.{b}"), EltwiseSpec { OP: 30, IN_F32: true, OUT_F32: true }, EltwisePush { n: 0, rows: px, cols: c, is0: c, is1: 1, os0: 1, os1: px }, pwo, io, back, oo)?;
        }
        let ym = cx.act(&format!("sub.y{st}m"), bsz, c * hout, wout, true);
        ops::eltwise(&mut cx.b, &format!("mask{st}"), EltwiseSpec { OP: 35, IN_F32: true, OUT_F32: true }, EltwisePush { n: 0, rows: bsz * c * hout, cols: wout, is0: hout, is1: 0, os0: 0, os1: 0 }, back, Some(bnd), ym)?;
        x = ym;
        hin = hout;
        win = wout;
    }
    // [B, 256, SC, 16] -> [B * SC, 4096] (c, f), then the linear 4096 -> 1024
    let flat = cx.act("sub.flat", bsz, SC, c * 16, false);
    ops::eltwise(&mut cx.b, "sub.flatten", EltwiseSpec { OP: 34, IN_F32: true, OUT_F32: true }, EltwisePush { n: 0, rows: bsz * SC, cols: c * 16, is0: 16, is1: SC, os0: 0, os1: 0 }, x, None, flat)?;
    let out = cx.b.tensor("sub.out", Kind::Output, (bsz * SC * D) as u64 * 4);
    cx.gemm("sub.lin", "sub.lin", Some("sub.lin.b"), ACT_NONE, 1.0, gp(bsz * SC, D, c * 16, c * 16, c * 16, D, 0), flat, out, None, Offs::default())?;
    if cx.want_taps { cx.taps.push(Tap { name: "sub.out".into(), t: out, rows_per_slot: SC, cols: D }); }
    let taps = cx.taps;
    let prog = cx.b.finish(dev)?;
    Ok(SubProgram { prog, slots, mel, b0, b1, b2, b3, out, taps })
}

/// conv2d split along output rows per slot and channel group so each dispatch stays under the
/// pre-flight cap (a row's bits do not depend on the dispatch): the time axis has no padding here.
#[allow(clippy::too_many_arguments)]
fn conv2d_rows(b: &mut Builder, label: &str, s: Conv2dSpec, p: Conv2dPush, x: T, w: T, o: T, bias: T) -> Result<(), Error> {
    ops::conv2d_split(b, label, s, p, x, w, o, bias)
}

impl SubProgram {
    /// Write one chunk per slot: mel windows [S0, 128] (None: empty slot) and bounds.
    pub fn write_inputs(&self, dev: &mut Device, mels: &[Option<(&[f32], SubBounds)>]) -> Result<(), Error> {
        let n = self.slots as usize;
        if mels.len() != n { return Err(Error::Input("sub slots".into())); }
        let mut m = vec![0f32; n * (S0 * MELS) as usize];
        let (mut b0, mut b1, mut b2, mut b3) = (vec![0u32; n * 2], vec![0u32; n * 2 * SUBC as usize], vec![0u32; n * 2 * SUBC as usize], vec![0u32; n * 2 * SUBC as usize]);
        for (i, s) in mels.iter().enumerate() {
            if let Some((x, bd)) = s {
                if x.len() != (S0 * MELS) as usize { return Err(Error::Input("sub window size".into())); }
                m[i * (S0 * MELS) as usize..(i + 1) * (S0 * MELS) as usize].copy_from_slice(x);
                b0[2 * i] = bd.st[0].0; b0[2 * i + 1] = bd.st[0].1;
                for c in 0..SUBC as usize {
                    let j = 2 * (i * SUBC as usize + c);
                    b1[j] = bd.st[1].0; b1[j + 1] = bd.st[1].1;
                    b2[j] = bd.st[2].0; b2[j + 1] = bd.st[2].1;
                    b3[j] = bd.st[3].0; b3[j + 1] = bd.st[3].1;
                }
            }
        }
        self.prog.write(dev, self.mel, 0, &bytes32(&m))?;
        self.prog.write(dev, self.b0, 0, &bytesu(&b0))?;
        self.prog.write(dev, self.b1, 0, &bytesu(&b1))?;
        self.prog.write(dev, self.b2, 0, &bytesu(&b2))?;
        self.prog.write(dev, self.b3, 0, &bytesu(&b3))
    }
    pub fn out(&self, dev: &mut Device, slot: usize) -> Result<Vec<f32>, Error> {
        Ok(f32s(&self.prog.read(dev, self.out, slot as u64 * (SC * D) as u64 * 4, (SC * D) as u64 * 4)?))
    }
    pub fn tap(&self, dev: &mut Device, name: &str, slot: usize) -> Result<Vec<f32>, Error> {
        let t = self.taps.iter().find(|t| t.name == name).ok_or_else(|| Error::Input(format!("no tap {name}")))?;
        let n = t.rows_per_slot as u64 * t.cols as u64 * 4;
        Ok(f32s(&self.prog.read(dev, t.t, slot as u64 * n, n)?))
    }
    pub fn free(self, dev: &mut Device) { self.prog.free(dev); }
}

/// Full or local attention.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Attention { Full, Local }
impl Attention {
    pub fn for_len(frames: u32, forced: Option<Attention>) -> Attention { forced.unwrap_or(if frames <= FULL_MAX { Attention::Full } else { Attention::Local }) }
    pub fn name(self) -> &'static str { match self { Attention::Full => "full", Attention::Local => "local128" } }
}

/// The encoder over `slots` x `tb` rows, writing the joint's encoder projection into `encp` (a buffer
/// shared with the decode program).
pub struct EncProgram { pub prog: Program, pub slots: u32, pub tb: u32, pub att: Attention, x: T, klen: T, pub taps: Vec<Tap> }

pub fn build_encoder(dev: &mut Device, w: &Weights, slots: u32, tb: u32, att: Attention, encp: &Buffer, taps: &[&str]) -> Result<EncProgram, Error> {
    let want = !taps.is_empty();
    let mut cx = Ctx { b: Builder::new(), w, pr: w.precision, taps: Vec::new(), want_taps: want };
    let tapped = |n: &str| taps.iter().any(|t| *t == n || *t == "all");
    let n = slots * tb;
    let x = cx.b.tensor("x", Kind::Input, (n * D) as u64 * 4);
    let klen = cx.b.tensor("klen", Kind::Input, slots as u64 * 4);
    let (npos, center, win) = match att { Attention::Full => (2 * tb - 1, tb - 1, 0), Attention::Local => (2 * LOCAL_W + 1, LOCAL_W, LOCAL_W) };
    let pt = cx.b.tensor("pos.table", Kind::Input, (npos * D) as u64 * 4);
    let (lpq, kc) = att_tile();
    let attn = AttnRelposSpec { WG_X: 64, D: HD, KC: kc, OUT_F32: true, HAS_KLEN: true, SGQ: true, QKV_F32: true, CHUNK_ACC: true, SG: 64, LPQ: lpq };
    let encp_t = cx.b.external("encp", Kind::Cache, Device::handle(encp));
    let mut h = x;
    let rowb = (D as u64) * 4;
    let ff = |cx: &mut Ctx, pre: &str, a: T, res: T, out: T| -> Result<(), Error> {
        let mut r0 = 0u32;
        let mut blk = 0;
        while r0 < n {
            let nb = FB.min(n - r0);
            let f = cx.act(&format!("{pre}.f{blk}"), 1, nb, FF, false);
            let o = Offs { a: r0 as u64 * rowb, c: 0, ..Default::default() };
            cx.gemm(&format!("{pre}.w1.{blk}"), &format!("{pre}.w1"), None, ACT_SILU, 1.0, gp(nb, FF, D, D, D, FF, 0), a, f, None, o)?;
            let o2 = Offs { a: 0, c: r0 as u64 * rowb, res: r0 as u64 * rowb, ..Default::default() };
            cx.gemm(&format!("{pre}.w2.{blk}"), &format!("{pre}.w2"), None, ACT_NONE, 0.5, gp(nb, D, FF, FF, FF, D, D), f, out, Some(res), o2)?;
            r0 += nb;
            blk += 1;
        }
        Ok(())
    };
    for i in 0..LAYERS {
        let p = |s: &str| format!("L{i}.{s}");
        let a = cx.act(&p("a0"), slots, tb, D, false);
        cx.ln(&p("ln_ff1"), n, h, a, &p("ln_ff1"))?;
        let x1 = cx.act(&p("x1"), slots, tb, D, tapped(&p("x1")));
        ff(&mut cx, &p("ff1"), a, h, x1)?;
        let a = cx.act(&p("a1"), slots, tb, D, false);
        cx.ln(&p("ln_att"), n, x1, a, &p("ln_att"))?;
        let mut qkv = [0; 3];
        for (j, nm) in ["q", "k", "v"].iter().enumerate() {
            let t = cx.act(&p(nm), slots, tb, D, false);
            cx.gemm(&p(&format!("{nm}.gemm")), &p(nm), None, ACT_NONE, 1.0, gp(n, D, D, D, D, D, 0), a, t, None, Offs::default())?;
            qkv[j] = t;
        }
        let pe = cx.act(&p("pe"), 1, npos, D, false);
        cx.gemm(&p("pos.gemm"), &p("pos"), None, ACT_NONE, 1.0, gp(npos, D, D, D, D, D, 0), pt, pe, None, Offs::default())?;
        let ao = cx.act(&p("attn"), slots, tb, D, tapped(&p("attn")));
        let (u, vb) = (cx.wt(&p("bu"))?, cx.wt(&p("bv"))?);
        let scale = 1.0f32 / (HD as f32).sqrt();
        ops::attn_relpos(&mut cx.b, &p("attn"), attn, AttnRelposPush { T: tb, q_st: D, q_sh: HD, q_sb: tb * D, k_st: D, k_sh: HD, k_sb: tb * D, v_st: D, v_sh: HD, v_sb: tb * D,
            o_st: D, o_sh: HD, o_sb: tb * D, p_st: D, p_sh: HD, P0: center as i32, PI: -1, PJ: 1, WIN: win, scale, Q0: 0, H0: 0, C0: 0, CN: 0, NH: 0 }, slots, HEADS, npos, qkv[0], qkv[1], qkv[2], pe, ao, u, vb, Some(klen))?;
        let x2 = cx.act(&p("x2"), slots, tb, D, tapped(&p("x2")));
        cx.gemm(&p("o.gemm"), &p("o"), None, ACT_NONE, 1.0, gp(n, D, D, D, D, D, D), ao, x2, Some(x1), Offs::default())?;
        let a = cx.act(&p("a2"), slots, tb, D, false);
        cx.ln(&p("ln_conv"), n, x2, a, &p("ln_conv"))?;
        let pw1 = cx.act(&p("pw1"), slots, tb, 2 * D, false);
        cx.gemm(&p("pw1.gemm"), &p("pw1"), None, ACT_NONE, 1.0, gp(n, 2 * D, D, D, D, 2 * D, 0), a, pw1, None, Offs::default())?;
        let glu = cx.act(&p("glu"), slots, tb, D, false);
        ops::eltwise(&mut cx.b, &p("glu"), EltwiseSpec { OP: 22, IN_F32: true, OUT_F32: true }, EltwisePush { n: 0, rows: n, cols: D, is0: 0, is1: 0, os0: 0, os1: 0 }, pw1, None, glu)?;
        let gm = cx.act(&p("glu.m"), slots, tb, D, false);
        ops::eltwise(&mut cx.b, &p("glu.mask"), EltwiseSpec { OP: 31, IN_F32: true, OUT_F32: true }, EltwisePush { n: 0, rows: n, cols: D, is0: tb, is1: 0, os0: 0, os1: 0 }, glu, Some(klen), gm)?;
        let dw = cx.act(&p("dw"), slots, tb, D, false);
        let (k, kb) = (cx.wt(&p("dw.k"))?, cx.wt(&p("dw.b"))?);
        ops::conv1d(&mut cx.b, &p("dw"), Conv1dSpec { CO_FAST: true, MODE: 0, ACT: ACT_SILU, HAS_BIAS: true, HAS_RES: false, RES_FIRST: false, IN_F32: true, OUT_F32: true, W_F32: true },
            Conv1dPush { B: slots, Cin: D, T: tb, Cout: D, Tout: tb, KS: KCONV, S: 1, P: (KCONV / 2) as i32, DIL: 1, G: D, i_sc: 1, i_st: D, i_sb: tb * D, o_sc: 1, o_st: D, o_sb: tb * D, alpha: 1.0 },
            gm, Some(k), dw, Some(kb), None)?;
        let x3 = cx.act(&p("x3"), slots, tb, D, tapped(&p("x3")));
        cx.gemm(&p("pw2.gemm"), &p("pw2"), None, ACT_NONE, 1.0, gp(n, D, D, D, D, D, D), dw, x3, Some(x2), Offs::default())?;
        let a = cx.act(&p("a3"), slots, tb, D, false);
        cx.ln(&p("ln_ff2"), n, x3, a, &p("ln_ff2"))?;
        let x4 = cx.act(&p("x4"), slots, tb, D, false);
        ff(&mut cx, &p("ff2"), a, x3, x4)?;
        let ho = cx.act(&format!("layer{i}"), slots, tb, D, tapped(&format!("layer{i}")));
        cx.ln(&p("ln_out"), n, x4, ho, &p("ln_out"))?;
        h = ho;
    }
    cx.gemm("encp.gemm", "encp", Some("encp.b"), ACT_NONE, 1.0, gp(n, PRED, D, D, D, PRED, 0), h, encp_t, None, Offs::default())?;
    let taps = cx.taps;
    let prog = cx.b.finish(dev)?;
    prog.write(dev, pt, 0, &bytes32(&pos_table(npos, center)))?;
    Ok(EncProgram { prog, slots, tb, att, x, klen, taps })
}

impl EncProgram {
    /// x0 rows per slot (at most tb; the rest of the slot is written 0) and the valid lengths.
    /// `swap` (T4 mutation control): two slots' lengths written swapped.
    pub fn write_inputs(&self, dev: &mut Device, x0: &[Option<(&[f32], u32)>], swap: Option<(usize, usize)>) -> Result<(), Error> {
        let n = self.slots as usize;
        let per = (self.tb * D) as usize;
        let mut x = vec![0f32; n * per];
        let mut kl = vec![0u32; n];
        for (i, s) in x0.iter().enumerate() {
            if let Some((v, len)) = s {
                if v.len() > per || *len as usize * D as usize > v.len() { return Err(Error::Input("encoder slot input".into())); }
                x[i * per..i * per + v.len()].copy_from_slice(v);
                kl[i] = *len;
            }
        }
        if let Some((a, b)) = swap { kl.swap(a, b); }
        self.prog.write(dev, self.x, 0, &bytes32(&x))?;
        self.prog.write(dev, self.klen, 0, &bytesu(&kl))
    }
    pub fn tap(&self, dev: &mut Device, name: &str, slot: usize, rows: u32) -> Result<Vec<f32>, Error> {
        let t = self.taps.iter().find(|t| t.name == name).ok_or_else(|| Error::Input(format!("no tap {name}")))?;
        let off = slot as u64 * t.rows_per_slot as u64 * t.cols as u64 * 4;
        Ok(f32s(&self.prog.read(dev, t.t, off, (rows * t.cols) as u64 * 4)?))
    }
    pub fn free(self, dev: &mut Device) { self.prog.free(dev); }
}

/// Control record fields (kernels/tdt.comp).
pub const CTL: usize = 16;

/// `STEPS` greedy TDT steps for every slot per run: joint, control, speculative predictor, commit.
pub struct DecProgram { pub prog: Program, pub slots: u32, pub tb: u32, ctl: T, state: T, emit: T, ids: T, pub cap: u32, forced: Option<T>, steplog: Option<T>, pub ldf: u32 }

/// Prime: the predictor on the blank (SOS) from a zero state into the state (the first `g`).
fn predictor(cx: &mut Ctx, r: u32, ids: T, state: T, newst: T, label: &str) -> Result<(), Error> {
    let rw = (r * PRED) as u64 * 4;
    let emb = cx.wt("dec.emb")?;
    let e = cx.act(&format!("{label}.e"), 1, r, PRED, false);
    ops::gather(&mut cx.b, &format!("{label}.emb"), GatherSpec { MODE: 3, HAS_POS: false, OUT_F32: true }, GatherPush { R: r, W: PRED, CTX: 0, lds: PRED, ldd: PRED }, emb, e, ids, None, None, None, VOCAB as u64, 0)?;
    // state planes: g, h1, c1, h2, c2 (each [r, 640]); views through row-plane tensors
    let mut x = e;
    for l in 0..2u32 {
        let za = cx.act(&format!("{label}.z{l}a"), 1, r, 4 * PRED, false);
        cx.gemv(&format!("{label}.ih{l}"), &format!("dec.ih{l}.m"), Some(&format!("dec.b{l}")), r, 4 * PRED, PRED, x, 0, za, None)?;
        let hp = cx.act(&format!("{label}.h{l}p"), 1, r, PRED, false);
        let cp = cx.act(&format!("{label}.c{l}p"), 1, r, PRED, false);
        let (ho, co) = (1 + 2 * l as u64, 2 + 2 * l as u64);
        plane_copy(cx, &format!("{label}.hin{l}"), state, ho * rw, hp, r)?;
        plane_copy(cx, &format!("{label}.cin{l}"), state, co * rw, cp, r)?;
        let zb = cx.act(&format!("{label}.z{l}b"), 1, r, 4 * PRED, false);
        cx.gemv(&format!("{label}.hh{l}"), &format!("dec.hh{l}.m"), None, r, 4 * PRED, PRED, hp, 0, zb, Some(za))?;
        let hn = cx.act(&format!("{label}.h{l}n"), 1, r, PRED, false);
        let cn = cx.act(&format!("{label}.c{l}n"), 1, r, PRED, false);
        ops::lstm_cell(&mut cx.b, &format!("{label}.cell{l}"), LstmCellSpec { H_F32: true }, LstmCellPush { R: r, H: PRED, ldz: 4 * PRED }, zb, cp, hn, cn)?;
        plane_copy_to(cx, &format!("{label}.hout{l}"), hn, newst, ho * rw, r)?;
        plane_copy_to(cx, &format!("{label}.cout{l}"), cn, newst, co * rw, r)?;
        x = hn;
    }
    let g = cx.act(&format!("{label}.g"), 1, r, PRED, false);
    cx.gemv(&format!("{label}.proj"), "dec.proj.m", Some("dec.proj.b"), r, PRED, PRED, x, 0, g, None)?;
    plane_copy_to(cx, &format!("{label}.gout"), g, newst, 0, r)
}

fn plane_copy(cx: &mut Ctx, label: &str, src: T, off: u64, dst: T, r: u32) -> Result<(), Error> {
    ops::eltwise_at(&mut cx.b, label, EltwiseSpec { OP: 30, IN_F32: true, OUT_F32: true }, EltwisePush { n: 0, rows: r, cols: PRED, is0: PRED, is1: 1, os0: PRED, os1: 1 }, src, off, dst, 0)
}
fn plane_copy_to(cx: &mut Ctx, label: &str, src: T, dst: T, off: u64, r: u32) -> Result<(), Error> {
    ops::eltwise_at(&mut cx.b, label, EltwiseSpec { OP: 30, IN_F32: true, OUT_F32: true }, EltwisePush { n: 0, rows: r, cols: PRED, is0: PRED, is1: 1, os0: PRED, os1: 1 }, src, 0, dst, off)
}

/// What a decode program does: greedy steps, the predictor prime, or teacher-forced steps (T2) along
/// a trace of at most `maxf` steps per row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecMode { Step, Prime, Teach { maxf: u32 } }

pub fn build_decoder(dev: &mut Device, w: &Weights, slots: u32, tb: u32, encp: &Buffer, mode: DecMode) -> Result<DecProgram, Error> {
    let prime = mode == DecMode::Prime;
    let teach = matches!(mode, DecMode::Teach { .. });
    let ldf = match mode { DecMode::Teach { maxf } => 1 + 3 * maxf, _ => 1 };
    let mut cx = Ctx { b: Builder::new(), w, pr: w.precision, taps: Vec::new(), want_taps: false };
    let r = slots;
    let cap = STEPS;
    let ctl = cx.b.tensor("ctl", Kind::Output, (r as usize * CTL) as u64 * 4);
    let state = cx.b.tensor("state", Kind::Cache, (5 * r * PRED) as u64 * 4);
    let emit = cx.b.tensor("emit", Kind::Output, (r * cap * 3) as u64 * 4);
    let ids = cx.b.tensor("ids", Kind::Cache, r as u64 * 4);
    let n5 = 5 * r * PRED;
    let ts = |mode: u32| TdtSpec { MODE: mode, BLANK, NDUR, MAXSYM, TEACH: teach };
    let tp = TdtPush { R: r, W: PRED, V: VOCAB, ld: JOUT, Tb: tb, CAP: cap, n: n5, ldf };
    let forced = if teach { Some(cx.b.tensor("forced", Kind::Input, (r * ldf) as u64 * 4)) } else { None };
    let steplog = if teach { Some(cx.b.tensor("steplog", Kind::Output, (STEPS * r * JOUT) as u64 * 4)) } else { None };
    if prime {
        // ids = blank everywhere (host-written), flag = 1: the first predictor output and state
        let newst = cx.act("prime.new", 1, 5 * r, PRED, false);
        predictor(&mut cx, r, ids, state, newst, "prime")?;
        ops::tdt(&mut cx.b, "prime.commit", ts(2), tp, ctl, newst, None, Some(state), None, None, None)?;
    } else {
        let encp_t = cx.b.external("encp", Kind::Cache, Device::handle(encp));
        let joint = cx.wt("joint.m")?;
        let jb = cx.wt("joint.b")?;
        for s in 0..STEPS {
            let l = format!("s{s}");
            let xj = cx.act(&format!("{l}.xj"), 1, r, PRED, false);
            ops::tdt(&mut cx.b, &format!("{l}.jin"), ts(0), tp, ctl, encp_t, Some(state), Some(xj), None, None, None)?;
            let lg = cx.act(&format!("{l}.logits"), 1, r, JOUT, false);
            let gs = GemvRowsSpec { WG_X: 256, SG: 64, RMAX: 8, ACT: 0, HAS_BIAS: true, HAS_RES: false, RES_FIRST: false, OUT_F32: true, RES_F32: true, X_F32: true, W_I8: false, W_F32: true };
            ops::gemv(&mut cx.b, &format!("{l}.joint"), gs, GemvRowsPush { R: r, N: JOUT, K: PRED, ldx: PRED, ldy: JOUT, ldr: JOUT, alpha: 1.0 }, xj, joint, lg, Some(jb), None, None)?;
            if let Some(sl) = steplog {
                ops::eltwise_at(&mut cx.b, &format!("{l}.log"), EltwiseSpec { OP: 30, IN_F32: true, OUT_F32: true }, EltwisePush { n: 0, rows: r, cols: JOUT, is0: JOUT, is1: 1, os0: JOUT, os1: 1 }, lg, 0, sl, (s * r * JOUT) as u64 * 4)?;
            }
            ops::tdt(&mut cx.b, &format!("{l}.adv"), ts(1), tp, ctl, lg, None, None, Some(emit), Some(ids), forced)?;
            let newst = cx.act(&format!("{l}.new"), 1, 5 * r, PRED, false);
            predictor(&mut cx, r, ids, state, newst, &l)?;
            ops::tdt(&mut cx.b, &format!("{l}.commit"), ts(2), tp, ctl, newst, None, Some(state), None, None, None)?;
        }
    }
    let prog = cx.b.finish(dev)?;
    Ok(DecProgram { prog, slots, tb, ctl, state, emit, ids, cap, forced, steplog, ldf })
}

/// One emitted token: id, encoder frame, duration (frames).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tok { pub id: u32, pub frame: u32, pub dur: u32 }

impl DecProgram {
    pub fn read_ctl(&self, dev: &mut Device) -> Result<Vec<u32>, Error> { Ok(u32s(&self.prog.read(dev, self.ctl, 0, (self.slots as usize * CTL) as u64 * 4)?)) }
    pub fn write_ctl(&self, dev: &mut Device, ctl: &[u32]) -> Result<(), Error> { self.prog.write(dev, self.ctl, 0, &bytesu(ctl)) }
    pub fn read_state(&self, dev: &mut Device) -> Result<Vec<f32>, Error> { Ok(f32s(&self.prog.read(dev, self.state, 0, (5 * self.slots * PRED) as u64 * 4)?)) }
    pub fn write_state(&self, dev: &mut Device, s: &[f32]) -> Result<(), Error> { self.prog.write(dev, self.state, 0, &bytes32(s)) }
    pub fn write_forced(&self, dev: &mut Device, f: &[u32]) -> Result<(), Error> { self.prog.write(dev, self.forced.ok_or_else(|| Error::Plan("not a teach program".into()))?, 0, &bytesu(f)) }
    pub fn read_steplog(&self, dev: &mut Device) -> Result<Vec<f32>, Error> { Ok(f32s(&self.prog.read(dev, self.steplog.ok_or_else(|| Error::Plan("not a teach program".into()))?, 0, (STEPS * self.slots * JOUT) as u64 * 4)?)) }
    pub fn read_emit(&self, dev: &mut Device) -> Result<Vec<u32>, Error> { Ok(u32s(&self.prog.read(dev, self.emit, 0, (self.slots * self.cap * 3) as u64 * 4)?)) }
    pub fn free(self, dev: &mut Device) { self.prog.free(dev); }
}

// ------------------------------------------------------------------------------------------- host half

/// y[0] = x[0], y[t] = x[t] - 0.97 x[t-1] (f32, the product rounded first as torch does).
pub fn preemphasis(x: &[f32]) -> Vec<f32> {
    let mut y = Vec::with_capacity(x.len());
    if x.is_empty() { return y; }
    y.push(x[0]);
    for t in 1..x.len() { let p = PREEMPH * x[t - 1]; y.push(x[t] - p); }
    y
}

/// The feature function on the host in f64 (T1: the device's f32 DFT GEMM carried 1.5x torch's FFT
/// error at near-silent bins; an f64 radix-2 FFT costs ~0.1 ms of CPU per second of audio): preemphasis,
/// centre zero padding, the 400-sample hann centred in 512, |rfft|^2, the extractor's f32 slaney filters,
/// ln(x + 2^-24), per_feature normalisation in f64; rounded to f32 once. Returns ([frames, 128], frames, valid).
pub fn features_host(x: &[f32]) -> (Vec<f32>, usize, usize) {
    let n = NFFT as usize;
    let nb = NB as usize;
    let m = MELS as usize;
    let (frames, valid) = mel_frames(x.len());
    let mut y = Vec::with_capacity(x.len());
    for t in 0..x.len() { y.push(if t == 0 { x[0] as f64 } else { x[t] as f64 - PREEMPH as f64 * x[t - 1] as f64 }); }
    let off = (n - WINLEN) / 2;
    let mut win = vec![0f64; n];
    for i in 0..WINLEN { win[off + i] = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (WINLEN - 1) as f64).cos(); }
    let fb = mel_filters();
    let tw: Vec<(f64, f64)> = (0..n / 2).map(|k| { let a = -2.0 * std::f64::consts::PI * k as f64 / n as f64; (a.cos(), a.sin()) }).collect();
    let bits = n.trailing_zeros();
    let mut lm = vec![0f64; frames * m];
    let (mut re, mut im, mut pw) = (vec![0f64; n], vec![0f64; n], vec![0f64; nb]);
    for f in 0..frames {
        for i in 0..n {
            let s = (f * HOP as usize + i) as i64 - (n / 2) as i64;
            let v = if s >= 0 && (s as usize) < y.len() { y[s as usize] * win[i] } else { 0.0 };
            let j = (i as u32).reverse_bits() >> (32 - bits);
            re[j as usize] = v; im[j as usize] = 0.0;
        }
        let mut len = 2;
        while len <= n {
            let step = n / len;
            for st in (0..n).step_by(len) {
                for k in 0..len / 2 {
                    let (c, sn) = tw[k * step];
                    let (a, b) = (st + k, st + k + len / 2);
                    let (xr, xi) = (re[b] * c - im[b] * sn, re[b] * sn + im[b] * c);
                    re[b] = re[a] - xr; im[b] = im[a] - xi;
                    re[a] += xr; im[a] += xi;
                }
            }
            len <<= 1;
        }
        for b in 0..nb { pw[b] = re[b] * re[b] + im[b] * im[b]; }
        for c in 0..m {
            let row = &fb[c * nb..(c + 1) * nb];
            let mut acc = 0f64;
            for b in 0..nb { acc += row[b] as f64 * pw[b]; }
            lm[f * m + c] = (acc + LOG_GUARD as f64).ln();
        }
    }
    let mut out = vec![0f32; frames * m];
    for c in 0..m {
        let mu = (0..valid).map(|t| lm[t * m + c]).sum::<f64>() / valid as f64;
        let sd = if valid > 1 { ((0..valid).map(|t| { let d = lm[t * m + c] - mu; d * d }).sum::<f64>() / (valid as f64 - 1.0)).sqrt() } else { 0.0 } + NORM_EPS as f64;
        for t in 0..valid { out[t * m + c] = ((lm[t * m + c] - mu) / sd) as f32; }
    }
    (out, frames, valid)
}

/// Mel frames (centre padding) and the valid ones.
pub fn mel_frames(samples: usize) -> (usize, usize) { (1 + samples / HOP as usize, samples / HOP as usize) }
/// One stride-2, pad-1, kernel-3 stage: (n - 1) / 2 + 1.
pub fn stage(n: usize) -> usize { if n == 0 { 0 } else { (n - 1) / 2 + 1 } }

/// NeMo per_feature normalisation of [frames, 128] over the first `valid` rows (sums in f64, mean and
/// std rounded to f32, std + 1e-5 in f32, (x - mean) / std in f32); rows at or past `valid` are 0.
pub fn normalize(logmel: &mut [f32], frames: usize, valid: usize) {
    let m = MELS as usize;
    let mut mean = vec![0f32; m];
    let mut sd = vec![0f32; m];
    for c in 0..m {
        let s: f64 = (0..valid).map(|t| logmel[t * m + c] as f64).sum();
        let mu = s / valid as f64;
        let v: f64 = (0..valid).map(|t| { let d = logmel[t * m + c] as f64 - mu; d * d }).sum::<f64>() / (valid as f64 - 1.0);
        mean[c] = mu as f32;
        let s32 = if valid > 1 { v.sqrt() as f32 } else { 0.0 };
        sd[c] = s32 + NORM_EPS;
    }
    for t in 0..frames {
        for c in 0..m {
            let i = t * m + c;
            logmel[i] = if t < valid { let d = logmel[i] - mean[c]; d / sd[c] } else { 0.0 };
        }
    }
}

/// A transcription: tokens with frames and durations, and the words.
#[derive(Clone, Debug, PartialEq)]
pub struct Transcript { pub tokens: Vec<Tok>, pub enc_len: u32, pub words: Vec<Word> }

#[derive(Clone, Debug, PartialEq)]
pub struct Word { pub text: String, pub start: f64, pub end: f64, pub start_frame: u32, pub end_frame: u32 }

/// The SentencePiece vocabulary (tokenizer.json `model.vocab`, id order) for words.
pub struct Vocab { pub pieces: Vec<String> }

impl Vocab {
    pub fn load(tokenizer_json: &Path) -> Result<Vocab, Error> {
        let v: serde_json::Value = serde_json::from_slice(&std::fs::read(tokenizer_json)?).map_err(|e| Error::Blob(e.to_string()))?;
        let voc = v.pointer("/model/vocab").ok_or_else(|| Error::Blob("tokenizer.json lacks model.vocab".into()))?;
        let mut pieces = vec![String::new(); BLANK as usize];
        match voc {
            serde_json::Value::Array(a) => for (i, e) in a.iter().enumerate() { if i < pieces.len() { pieces[i] = e.get(0).and_then(|x| x.as_str()).unwrap_or_default().to_string(); } },
            serde_json::Value::Object(o) => for (k, id) in o { if let Some(i) = id.as_u64() { if (i as usize) < pieces.len() { pieces[i as usize] = k.clone(); } } },
            _ => return Err(Error::Blob("vocab shape".into())),
        }
        Ok(Vocab { pieces })
    }
}

/// NeMo's punctuation set for the word / timestamp refinement (`supported_punctuation` of the
/// tokenizer: the pieces that are a single punctuation character).
fn is_punct(s: &str) -> bool { let mut c = s.chars(); matches!((c.next(), c.next()), (Some(ch), None) if !ch.is_alphanumeric() && !ch.is_whitespace() && ch != '\u{2581}') }

/// Words as NeMo's TDT timestamps produce them (rnnt_decoding `_compute_offsets_tdt`, the TDT
/// punctuation refinement, timestamp_utils `get_words_offsets` for a SentencePiece tokenizer): a word
/// starts at a piece beginning with U+2581 (or a non-punctuation piece after a punctuation-only
/// word boundary), spans its pieces' [start, start + dur), times x 0.08 s.
pub fn words(tokens: &[Tok], vocab: &Vocab) -> Vec<Word> {
    // char offsets with the TDT punctuation refinement
    let mut offs: Vec<(String, u32, u32)> = tokens.iter().map(|t| (vocab.pieces.get(t.id as usize).cloned().unwrap_or_default(), t.frame, t.frame + t.dur)).collect();
    for i in 1..offs.len() {
        let txt = offs[i].0.trim_start_matches('\u{2581}').to_string();
        if is_punct(&offs[i].0) || (txt.len() == offs[i].0.len() && is_punct(&txt)) {
            let e = offs[i - 1].2;
            offs[i].1 = e;
            offs[i].2 = e;
        }
    }
    let mut out: Vec<Word> = Vec::new();
    let mut cur: Option<(String, u32, u32)> = None;
    for (p, s, e) in offs {
        let starts = p.starts_with('\u{2581}');
        let body = p.trim_start_matches('\u{2581}').to_string();
        if starts || cur.is_none() {
            if let Some((t, a, b)) = cur.take() { if !t.is_empty() { out.push(Word { text: t, start: a as f64 * FRAME_S, end: b as f64 * FRAME_S, start_frame: a, end_frame: b }); } }
            cur = Some((body, s, e));
        } else if let Some((t, _, b)) = cur.as_mut() {
            t.push_str(&body);
            *b = e;
        }
    }
    if let Some((t, a, b)) = cur { if !t.is_empty() { out.push(Word { text: t, start: a as f64 * FRAME_S, end: b as f64 * FRAME_S, start_frame: a, end_frame: b }); } }
    out
}

// --------------------------------------------------------------------------------------------- engine

#[derive(Clone, Copy, Debug, Default)]
pub struct Acc { pub gpu_s: f64, pub max_slice_ms: f64, pub submits: usize }
impl Acc { pub fn add(&mut self, st: &RunStats) { self.gpu_s += st.gpu_s; self.max_slice_ms = self.max_slice_ms.max(st.max_slice_ms()); self.submits += st.slices_s.len(); } }

/// Per-file state between programs (what a slot carries).
pub struct FileRun { pub enc_len: u32, pub tokens: Vec<Tok>, consumed: u32, pub done: bool, pub x0: Vec<f32>, pub rows: u32 }

/// Whole files to tokens and words: weights resident, programs built (and calibrated on their first
/// real run) per shape.
pub struct Parakeet {
    pub weights: Weights,
    feat: Option<(FeatProgram, bool)>,
    sub: BTreeMap<u32, (SubProgram, bool)>,
    enc: BTreeMap<(u32, u32, Attention), (EncProgram, bool, Buffer)>,
    dec: BTreeMap<(u32, u32, Attention), (DecProgram, DecProgram, bool, bool)>,
    pub slice_ms: f64,
    /// GPU seconds, longest submission (ms), submissions so far
    pub acc: Acc,
    pub force_att: Option<Attention>,
    /// T4 mutation control: swap these two slots' lengths on every encoder run
    pub swap: Option<(usize, usize)>,
    /// stop the decode after this many decode runs (T5); the decode state is then left in `snapshot`
    pub stop_after: Option<usize>,
    pub snapshot: Option<(Vec<u32>, Vec<f32>)>,
    /// continue a stopped decode from this state (control records, predictor planes) instead of priming
    pub resume_from: Option<(Vec<u32>, Vec<f32>)>,
    /// the shape of the last encoder run (slots, bucket, attention)
    pub last: Option<(u32, u32, Attention)>,
}

impl Parakeet {
    pub fn new(dev: &mut Device, blob: &Blob, precision: Precision) -> Result<Parakeet, Error> {
        let weights = Weights::load(dev, blob, precision)?;
        Ok(Parakeet { weights, feat: None, sub: BTreeMap::new(), enc: BTreeMap::new(), dec: BTreeMap::new(), slice_ms: SLICE_MS, acc: Acc::default(), force_att: None, swap: None, stop_after: None, snapshot: None, resume_from: None, last: None })
    }


    fn run_prog(prog: &mut Program, dev: &mut Device, cal: &mut bool, slice_ms: f64) -> Result<RunStats, Error> {
        if *cal { return prog.run(dev); }
        *cal = true;
        let st = prog.calibrate(dev, slice_ms)?;
        if std::env::var_os("PARAKEET_PROFILE").is_some() {
            if let Some(m) = &prog.measured {
                let labels = prog.op_labels();
                let mut v: Vec<(f64, &str)> = m.iter().copied().zip(labels.iter().copied()).collect();
                v.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
                let total: f64 = m.iter().sum();
                eprintln!("profile: {} ops, {:.1} ms; top: {}", m.len(), total * 1e3, v.iter().take(8).map(|(t, l)| format!("{l} {:.2}", t * 1e3)).collect::<Vec<_>>().join(", "));
                let mut fam: BTreeMap<String, f64> = BTreeMap::new();
                for (t, l) in &v { let k = l.split('.').skip(1).next().unwrap_or(l).split('#').next().unwrap_or("").to_string(); *fam.entry(k).or_default() += t; }
                let mut f: Vec<_> = fam.into_iter().collect();
                f.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
                eprintln!("profile families: {}", f.iter().take(12).map(|(k, t)| format!("{k} {:.1}", t * 1e3)).collect::<Vec<_>>().join(", "));
            }
        }
        Ok(st)
    }

    /// Normalised log-mel of a whole file [frames, 128] and (frames, valid).
    pub fn features(&mut self, _dev: &mut Device, samples: &[f32]) -> Result<(Vec<f32>, usize, usize), Error> {
        Ok(features_host(samples))
    }

    /// Subsampled encoder input of whole files side by side (file i in slot i of a `slots` program).
    pub fn subsample(&mut self, dev: &mut Device, feats: &[(&[f32], usize, usize)], slots: u32) -> Result<Vec<(Vec<f32>, u32, u32)>, Error> {
        if !self.sub.contains_key(&slots) { let p = build_sub(dev, &self.weights, slots, false)?; self.sub.insert(slots, (p, false)); }
        let slice = self.slice_ms;
        let m = MELS as usize;
        let geo: Vec<(usize, usize, usize, usize, usize)> = feats.iter().map(|(_, frames, valid)| {
            let t3 = stage(stage(stage(*frames)));
            (t3, *valid, stage(*valid), stage(stage(*valid)), stage(stage(stage(*valid))))
        }).collect();
        let mut outs: Vec<Vec<f32>> = geo.iter().map(|g| Vec::with_capacity(g.0 * D as usize)).collect();
        let chunks = geo.iter().map(|g| g.0.div_ceil(SC as usize)).max().unwrap_or(0);
        let (p, cal) = self.sub.get_mut(&slots).unwrap();
        let mut wins: Vec<Vec<f32>> = vec![vec![0f32; (S0 * MELS) as usize]; feats.len()];
        for ci in 0..chunks {
            let c0 = (ci * SC as usize) as i64;
            let mut ins: Vec<Option<(&[f32], SubBounds)>> = (0..slots).map(|_| None).collect();
            let mut bds = Vec::new();
            for (i, ((x, frames, _), g)) in feats.iter().zip(&geo).enumerate() {
                if (ci * SC as usize) >= g.0 { bds.push(None); continue; }
                let a0 = 8 * c0 - 7;
                for r in 0..S0 as usize {
                    let t = a0 + r as i64;
                    let dst = &mut wins[i][r * m..(r + 1) * m];
                    if t >= 0 && (t as usize) < *frames { dst.copy_from_slice(&x[t as usize * m..(t as usize + 1) * m]); } else { dst.fill(0.0); }
                }
                let rng = |start: i64, n: u32, len: usize| -> (u32, u32) {
                    let lo = (-start).max(0).min(n as i64) as u32;
                    let hi = (len as i64 - start).max(0).min(n as i64) as u32;
                    (lo, hi.max(lo))
                };
                bds.push(Some(SubBounds { st: [rng(a0, S0, g.1), rng(4 * c0 - 3, S1, g.2), rng(2 * c0 - 1, S2, g.3), rng(c0, SC, g.4)] }));
            }
            for (i, b) in bds.iter().enumerate() { if let Some(b) = b { ins[i] = Some((&wins[i], *b)); } }
            p.write_inputs(dev, &ins)?;
            let st = Self::run_prog(&mut p.prog, dev, cal, slice)?;
            self.acc.add(&st);
            for (i, g) in geo.iter().enumerate() {
                if (ci * SC as usize) >= g.0 { continue; }
                let o = p.out(dev, i)?;
                let take = (g.0 - ci * SC as usize).min(SC as usize);
                outs[i].extend_from_slice(&o[..take * D as usize]);
            }
        }
        Ok(outs.into_iter().zip(geo).map(|(o, g)| (o, g.0 as u32, g.4 as u32)).collect())
    }

    fn enc_prog(&mut self, dev: &mut Device, slots: u32, tb: u32, att: Attention) -> Result<(), Error> {
        let key = (slots, tb, att);
        if !self.enc.contains_key(&key) {
            let encp = dev.alloc(Residence::Gtt, (slots * tb * PRED) as u64 * 4)?;
            let p = build_encoder(dev, &self.weights, slots, tb, att, &encp, &[])?;
            self.enc.insert(key, (p, false, encp));
        }
        Ok(())
    }

    pub fn bucket(rows: u32) -> u32 { rows.div_ceil(BUCKET).max(1) * BUCKET }

    /// Files to transcripts side by side: file i in slot `place[i]` of a `slots` program; the encoder
    /// bucket and the attention are those of the longest file (rows past a file are masked).
    pub fn transcribe_many(&mut self, dev: &mut Device, files: &[&[f32]], slots: u32, place: &[usize], vocab: Option<&Vocab>) -> Result<Vec<Transcript>, Error> {
        if files.len() != place.len() || place.iter().any(|&p| p >= slots as usize) { return Err(Error::Input("placement".into())); }
        let mut feats = Vec::new();
        for f in files {
            if f.len() < NFFT as usize { return Err(Error::Input(format!("{} samples: shorter than one window", f.len()))); }
            feats.push(self.features(dev, f)?);
        }
        let mut by_slot: Vec<Option<(&[f32], usize, usize)>> = (0..slots).map(|_| None).collect();
        for (i, &p) in place.iter().enumerate() { by_slot[p] = Some((&feats[i].0, feats[i].1, feats[i].2)); }
        // subsample with only the filled slots, in slot order (the program is per slot count)
        let filled: Vec<usize> = (0..slots as usize).filter(|i| by_slot[*i].is_some()).collect();
        let mut sub_in: Vec<(&[f32], usize, usize)> = Vec::new();
        for &i in &filled { sub_in.push(by_slot[i].unwrap()); }
        let mut sub_out = self.subsample_slots(dev, &by_slot, slots)?;
        let _ = sub_in;
        let maxrows = sub_out.iter().flatten().map(|s| s.1).max().unwrap_or(1);
        let maxlen = sub_out.iter().flatten().map(|s| s.2).max().unwrap_or(1);
        let tb = Self::bucket(maxrows);
        let att = Attention::for_len(maxlen, self.force_att);
        let mut runs: Vec<Option<FileRun>> = sub_out.iter_mut().map(|s| s.take().map(|(x0, rows, len)| FileRun { enc_len: len, tokens: Vec::new(), consumed: 0, done: len == 0, x0, rows })).collect();
        self.encode(dev, slots, tb, att, &runs)?;
        self.last = Some((slots, tb, att));
        self.decode(dev, slots, tb, att, &mut runs)?;
        let mut out = Vec::new();
        for &p in place {
            let r = runs[p].take().unwrap();
            let words = vocab.map(|v| words(&r.tokens, v)).unwrap_or_default();
            out.push(Transcript { tokens: r.tokens, enc_len: r.enc_len, words });
        }
        Ok(out)
    }

    pub fn transcribe(&mut self, dev: &mut Device, samples: &[f32], vocab: Option<&Vocab>) -> Result<Transcript, Error> {
        Ok(self.transcribe_many(dev, &[samples], 1, &[0], vocab)?.remove(0))
    }

    /// The subsampling over slots (None: empty slot).
    pub fn subsample_slots(&mut self, dev: &mut Device, by_slot: &[Option<(&[f32], usize, usize)>], slots: u32) -> Result<Vec<Option<(Vec<f32>, u32, u32)>>, Error> {
        // empty slots get a one-window silent stand-in whose result is dropped
        let z = vec![0f32; (MELS * 2) as usize];
        let ins: Vec<(&[f32], usize, usize)> = by_slot.iter().map(|s| s.unwrap_or((&z, 1, 0))).collect();
        let outs = self.subsample(dev, &ins, slots)?;
        Ok(outs.into_iter().zip(by_slot).map(|(o, s)| s.map(|_| o)).collect())
    }

    pub fn encode(&mut self, dev: &mut Device, slots: u32, tb: u32, att: Attention, runs: &[Option<FileRun>]) -> Result<(), Error> {
        self.enc_prog(dev, slots, tb, att)?;
        let swap = self.swap;
        let slice = self.slice_ms;
        let (p, cal, _) = self.enc.get_mut(&(slots, tb, att)).unwrap();
        let ins: Vec<Option<(&[f32], u32)>> = runs.iter().map(|r| r.as_ref().map(|r| (&r.x0[..], r.enc_len))).collect();
        p.write_inputs(dev, &ins, swap)?;
        let st = Self::run_prog(&mut p.prog, dev, cal, slice)?;
        self.acc.add(&st);
        Ok(())
    }

    fn dec_progs(&mut self, dev: &mut Device, slots: u32, tb: u32, att: Attention) -> Result<(), Error> {
        if !self.dec.contains_key(&(slots, tb, att)) {
            let encp = &self.enc.get(&(slots, tb, att)).ok_or_else(|| Error::Plan("decode without its encoder".into()))?.2;
            let step = build_decoder(dev, &self.weights, slots, tb, encp, DecMode::Step)?;
            let prime = build_decoder(dev, &self.weights, slots, tb, encp, DecMode::Prime)?;
            self.dec.insert((slots, tb, att), (step, prime, false, false));
        }
        Ok(())
    }

    /// Greedy TDT over the encoder output of the last `encode` (same slots and bucket).
    pub fn decode(&mut self, dev: &mut Device, slots: u32, tb: u32, att: Attention, runs: &mut [Option<FileRun>]) -> Result<(), Error> {
        self.dec_progs(dev, slots, tb, att)?;
        let slice = self.slice_ms;
        let stop = self.stop_after;
        let (step, prime, cal_s, cal_p) = self.dec.get_mut(&(slots, tb, att)).unwrap();
        if let Some((ctl0, st0)) = self.resume_from.take() {
            step.write_state(dev, &st0)?;
            step.write_ctl(dev, &ctl0)?;
            for (i, r) in runs.iter_mut().enumerate() {
                if let Some(r) = r { r.consumed = ctl0[i * CTL + 3]; r.done = ctl0[i * CTL + 2] != 0; }
            }
        } else {
            let mut ctl = Self::fresh_ctl(slots, runs);
            prime.write_ctl(dev, &ctl)?;
            prime.prog.write(dev, prime.ids, 0, &bytesu(&vec![BLANK; slots as usize]))?;
            prime.write_state(dev, &vec![0f32; (5 * slots * PRED) as usize])?;
            let st = Self::run_prog(&mut prime.prog, dev, cal_p, slice)?;
            self.acc.add(&st);
            let s0 = prime.read_state(dev)?;
            step.write_state(dev, &s0)?;
            for c in ctl.chunks_mut(CTL) { c[6] = 0; }
            step.write_ctl(dev, &ctl)?;
        }
        let mut nrun = 0usize;
        loop {
            if runs.iter().all(|r| r.as_ref().map(|r| r.done).unwrap_or(true)) { break; }
            if stop.is_some_and(|k| nrun >= k) { self.snapshot = Some((step.read_ctl(dev)?, step.read_state(dev)?)); break; }
            let st = Self::run_prog(&mut step.prog, dev, cal_s, slice)?;
            self.acc.add(&st);
            nrun += 1;
            Self::collect(step, dev, runs)?;
        }
        Ok(())
    }

    fn fresh_ctl(slots: u32, runs: &[Option<FileRun>]) -> Vec<u32> {
        let mut ctl = vec![0u32; slots as usize * CTL];
        for (i, r) in runs.iter().enumerate() {
            let c = &mut ctl[i * CTL..(i + 1) * CTL];
            c[4] = u32::MAX;
            c[6] = 1;
            match r { Some(r) => { c[1] = r.enc_len; c[2] = r.done as u32; } None => { c[2] = 1; } }
        }
        ctl
    }

    /// The last encoder run's joint projection of one slot, `rows` rows (T4 compares these bits).
    pub fn last_encp(&self, dev: &mut Device, slot: u32, rows: u32) -> Result<Vec<f32>, Error> {
        let (slots, tb, att) = self.last.ok_or_else(|| Error::Plan("no encoder run yet".into()))?;
        if slot >= slots || rows > tb { return Err(Error::Input("slot / rows".into())); }
        let b = &self.enc[&(slots, tb, att)].2;
        Ok(f32s(&dev.download(b, (slot * tb * PRED) as u64 * 4, (rows * PRED) as u64 * 4)?))
    }

    /// T1 taps of one file through the features, the subsampling and a tapped encoder (one slot):
    /// (normalised features [frames, 128], subsampling out [rows, 1024], named encoder taps [len, cols],
    /// encp [len, 640], encoder length).
    pub fn forward_taps(&mut self, dev: &mut Device, samples: &[f32], taps: &[&str]) -> Result<(Vec<f32>, Vec<f32>, BTreeMap<String, Vec<f32>>, Vec<f32>, u32), Error> {
        let (feat, frames, valid) = self.features(dev, samples)?;
        let sub = self.subsample(dev, &[(&feat, frames, valid)], 1)?.remove(0);
        let tb = Self::bucket(sub.1);
        let att = Attention::for_len(sub.2, self.force_att);
        let encp = dev.alloc(Residence::Gtt, (tb * PRED) as u64 * 4)?;
        let mut p = build_encoder(dev, &self.weights, 1, tb, att, &encp, taps)?;
        p.write_inputs(dev, &[Some((&sub.0, sub.2))], None)?;
        let st = p.prog.calibrate(dev, self.slice_ms)?;
        self.acc.add(&st);
        let mut out = BTreeMap::new();
        for t in p.taps.clone() { out.insert(t.name.clone(), p.tap(dev, &t.name, 0, sub.1)?); }
        let e = f32s(&dev.download(&encp, 0, (sub.1 * PRED) as u64 * 4)?);
        p.free(dev);
        dev.free(encp);
        Ok((feat, sub.0, out, e, sub.2))
    }

    /// T2: the decoder forced along a reference trace [(frame, token, duration)] of one file; per step
    /// the device's own (token argmax, duration argmax) and its joint logits [8198].
    pub fn teacher(&mut self, dev: &mut Device, samples: &[f32], trace: &[(u32, u32, u32)]) -> Result<Vec<(u32, u32, Vec<f32>)>, Error> {
        let (feat, frames, valid) = self.features(dev, samples)?;
        let sub = self.subsample(dev, &[(&feat, frames, valid)], 1)?.remove(0);
        let tb = Self::bucket(sub.1);
        let att = Attention::for_len(sub.2, self.force_att);
        let runs = vec![Some(FileRun { enc_len: sub.2, tokens: Vec::new(), consumed: 0, done: false, x0: sub.0, rows: sub.1 })];
        self.encode(dev, 1, tb, att, &runs)?;
        self.dec_progs(dev, 1, tb, att)?;
        let encp = &self.enc[&(1, tb, att)].2;
        let mut tp = build_decoder(dev, &self.weights, 1, tb, encp, DecMode::Teach { maxf: trace.len() as u32 })?;
        let slice = self.slice_ms;
        let (_, prime, _, cal_p) = self.dec.get_mut(&(1, tb, att)).unwrap();
        let ctl = Self::fresh_ctl(1, &runs);
        prime.write_ctl(dev, &ctl)?;
        prime.prog.write(dev, prime.ids, 0, &bytesu(&[BLANK]))?;
        prime.write_state(dev, &vec![0f32; (5 * PRED) as usize])?;
        let st = Self::run_prog(&mut prime.prog, dev, cal_p, slice)?;
        self.acc.add(&st);
        let s0 = prime.read_state(dev)?;
        tp.write_state(dev, &s0)?;
        let mut c = ctl.clone();
        c[6] = 0;
        c[0] = trace.first().map(|t| t.0).unwrap_or(0);
        tp.write_ctl(dev, &c)?;
        let mut f = vec![trace.len() as u32];
        for &(t, k, d) in trace { f.extend_from_slice(&[t, k, d]); }
        tp.write_forced(dev, &f)?;
        let mut out = Vec::new();
        let mut cal = false;
        while out.len() < trace.len() {
            let st = Self::run_prog(&mut tp.prog, dev, &mut cal, slice)?;
            self.acc.add(&st);
            let em = tp.read_emit(dev)?;
            let lg = tp.read_steplog(dev)?;
            for s in 0..STEPS as usize {
                if out.len() >= trace.len() { break; }
                let e = (s * 3) as usize;
                if em[e + 2] as usize != out.len() { return Err(Error::Plan(format!("teacher step {} read as {}", out.len(), em[e + 2]))); }
                out.push((em[e], em[e + 1], lg[s * JOUT as usize..(s + 1) * JOUT as usize].to_vec()));
            }
        }
        tp.free(dev);
        Ok(out)
    }

    fn collect(step: &DecProgram, dev: &mut Device, runs: &mut [Option<FileRun>]) -> Result<(), Error> {
        let ctl = step.read_ctl(dev)?;
        let em = step.read_emit(dev)?;
        for (i, r) in runs.iter_mut().enumerate() {
            let Some(r) = r else { continue };
            let c = &ctl[i * CTL..(i + 1) * CTL];
            if c[10] != 0 { return Err(Error::Plan("emission ring overflow".into())); }
            let total = c[3];
            if total - r.consumed > step.cap { return Err(Error::Plan("emission ring overrun".into())); }
            for n in r.consumed..total {
                let e = ((i as u32 * step.cap + n % step.cap) * 3) as usize;
                r.tokens.push(Tok { id: em[e], frame: em[e + 1], dur: em[e + 2] });
            }
            r.consumed = total;
            r.done = c[2] != 0;
        }
        Ok(())
    }

    /// The identity of every result: weights, precision plan, decode options, every pipeline built.
    pub fn backend(&self, dev: &Device) -> Backend {
        let mut pipes: Vec<&Pipeline> = self.feat.iter().flat_map(|p| p.0.prog.pipelines()).collect();
        pipes.extend(self.sub.values().flat_map(|p| p.0.prog.pipelines()));
        pipes.extend(self.enc.values().flat_map(|p| p.0.prog.pipelines()));
        pipes.extend(self.dec.values().flat_map(|p| p.0.prog.pipelines().iter().chain(p.1.prog.pipelines())));
        let decode = format!("nemo-tdt-greedy-label-looping:maxsym{MAXSYM}/full<={FULL_MAX}/local{LOCAL_W}{}", self.force_att.map(|a| format!("/forced-{}", a.name())).unwrap_or_default());
        Backend::derive(&self.weights.address, self.weights.precision.name(), &decode, &pipes, dev.facts())
    }

    pub fn free(self, dev: &mut Device) {
        if let Some((p, _)) = self.feat { p.free(dev); }
        for (_, (p, _)) in self.sub { p.free(dev); }
        for (_, (a, b, _, _)) in self.dec { a.free(dev); b.free(dev); }
        for (_, (p, _, b)) in self.enc { p.free(dev); dev.free(b); }
        self.weights.free(dev);
    }
}

