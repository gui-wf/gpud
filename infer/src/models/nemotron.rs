//! Nemotron-3-Diarization (nvidia/Nemotron-3-Diarization @ 52a4326, the revision liblab/diarizers.py
//! pins): per-frame speaker activity of up to 8 speakers, whole file, offline chunked mode of the HF
//! reference (`Nemotron3DiarizationForAudioFrameClassification.forward` with no streaming arguments).
//!
//! The checkpoint is a Sortformer head on a plain transformer (MEASURED from the safetensors and
//! config, not the FastConformer the sketch estimated):
//! - features: NeMo-style log-mel (preemphasis 0.97, hann 400 centred in n_fft 512, hop 160, centre
//!   zero padding, power, 128 slaney mels, log(x + 2^-24)); the last frame and everything past the
//!   valid length are 0; no normalisation;
//! - embedder: 8 consecutive mel frames stacked (1024) -> Linear 512, no bias (80 ms frames);
//! - per chunk (340 frames, 40 look-ahead, prefixed by the 264-frame speaker cache and 40-frame FIFO):
//!   input LayerNorm, 31 pre-LN layers [LN, q/k/v (no bias), RoPE (theta 1e4, positions restart per
//!   chunk), 8-head attention with a key mask, o (+bias) + residual, LN, fc1 + GELU(erf), fc2 +
//!   residual], final LN, proj 512 -> 192, sub-pixel upsampler (conv1d k3 p1, 192 -> 1536, viewed as
//!   8 x 192 per frame), classifier relu -> dense 192 -> relu -> 8 logits (10 ms frames);
//! - between chunks the host updates the arrival-order speaker cache exactly as the reference does
//!   (sigmoid, 8:1 average pool, frame scores, boosts, top-k, sort), and assembles the next input.
//!
//! On the GPU: an embed program (features + embedder, 384 encoder frames per run) and an encoder
//! program (B slots x 704 rows: the largest chunk input is 264 + 40 + 340 + 40 = 684). Rows past a
//! slot's input length are computed but never read: every GEMM, norm and pointwise op is per row,
//! attention never visits keys at or past the slot's key length, and the upsampler's conv sees +0.0
//! at the row after the input exactly as the reference's zero padding. So a chunk's logits do not
//! depend on the slot, the batch or the neighbours (T4).
//!
//! Precision: f32 activations everywhere; every GEMM f32-grade. Plans: `F32Fma` (K2, f32 A and B,
//! adopted by T8: fastest per audio-s with T2/T3/T4 passed), `F32FmaTiled` (K2 PARTS = K/16, closest
//! to the exact function in T1), `F32Split` (hi/lo f16 weights on the matrix units, the wav2vec2 plan).
//! Attention uses K5a CHUNK_ACC (per-chunk sums), which T1 measured as the main error source otherwise.

use crate::blob::{self, Blob, Format};
use crate::ops::{self, Offs};
use crate::plan::{Builder, Kind, Program, RunStats, T};
use crate::vk::*;
use crate::{Backend, Error};
use std::collections::BTreeMap;
use std::path::Path;

pub const REVISION: &str = "52a432672732425e4c19765b9fec9b5810e6f4ba";
pub const D: u32 = 512;
pub const HEADS: u32 = 8;
pub const HD: u32 = 64;
pub const FF: u32 = 2048;
pub const LAYERS: usize = 31;
pub const MELS: u32 = 128;
pub const NFFT: u32 = 512;
pub const NB: u32 = NFFT / 2 + 1;
pub const HOP: u32 = 160;
pub const SUB: u32 = 8;
pub const HEAD: u32 = 192;
pub const SPK: usize = 8;
pub const EPS: f32 = 1e-5;
pub const ROPE_THETA: f64 = 10000.0;
pub const PREEMPH: f32 = 0.97;
pub const LOG_GUARD: f32 = 1.0 / 16777216.0;
/// offline chunking (config.json: chunk_length, chunk_right_context, chunk_left_context default 0,
/// fifo_length, speaker_cache_update_period; streaming_config: speaker_cache_length and the policy)
pub const CHUNK: usize = 340;
pub const RIGHT: usize = 40;
pub const LEFT: usize = 0;
pub const FIFO: usize = 40;
pub const UPDATE: usize = 300;
pub const CACHE: usize = 264;
pub const SIL_FRAMES: usize = 1;
pub const SCORE_THRESHOLD: f32 = 0.25;
pub const LATEST_BOOST: f32 = 0.05;
pub const MIN_POS_RATE: f64 = 0.5;
pub const STRONG_RATE: f64 = 0.75;
pub const WEAK_RATE: f64 = 1.5;
/// rows per encoder slot (>= 684, a multiple of 64 for the direct-C GEMM epilogue)
pub const LMAX: u32 = 704;
/// encoder frames per embed run
pub const EMB_ROWS: u32 = 384;
pub const EMB_MEL: u32 = EMB_ROWS * SUB;
pub const EMB_SAMPLES: u32 = (EMB_MEL - 1) * HOP + NFFT;
/// slice target (ms of GPU time per submission): the wav2vec2 figure (the 860M also drives the desktop)
pub const SLICE_MS: f64 = 4.0;
pub const DECODE: &str = "hf-nemotron3-offline:chunk340/right40/left0/fifo40/update300/cache264/thr0.5/topk-introselect";

static MEL_BYTES: &[u8] = include_bytes!("../../fixtures/nemotron/mel_128x257.f32");
static WINDOW_BYTES: &[u8] = include_bytes!("../../fixtures/nemotron/window_512.f32");

fn f32s(b: &[u8]) -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() }
fn bytes32(v: &[f32]) -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() }
fn bytesu(v: &[u32]) -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() }

/// The feature extractor's slaney mel filter bank [128 x 257] (dumped by tools/nemotron_ref.py consts).
pub fn mel_filters() -> Vec<f32> { f32s(MEL_BYTES) }
/// hann(400, periodic=False) zero-padded to 512 as torch.stft centres it.
pub fn window() -> Vec<f32> { f32s(WINDOW_BYTES) }

/// The real DFT basis [2 * 257, 512] in f64 rounded once: rows cos(2 pi b n / N), then -sin.
pub fn dft_basis() -> Vec<f32> {
    let n = NFFT as usize;
    let mut v = vec![0f32; 2 * NB as usize * n];
    for b in 0..NB as usize {
        for i in 0..n {
            // exact argument reduction: (b * i) mod N
            let a = 2.0 * std::f64::consts::PI * ((b * i) % n) as f64 / n as f64;
            v[b * n + i] = a.cos() as f32;
            v[(NB as usize + b) * n + i] = (-a.sin()) as f32;
        }
    }
    v
}

/// RoPE table [LMAX, 64]: cos in [0, 32), sin in [32, 64), computed the way the HF rotary embedding
/// does in f32 (inv_freq = 1 / theta^(2j/64), freqs = pos * inv_freq, then cos / sin).
pub fn rope_table() -> Vec<f32> {
    let h = (HD / 2) as usize;
    let inv: Vec<f32> = (0..h).map(|j| {
        let e = (2 * j) as f32 / HD as f32;
        let p = ROPE_THETA.powf(e as f64) as f32;
        1.0f32 / p
    }).collect();
    let mut t = vec![0f32; LMAX as usize * HD as usize];
    for pos in 0..LMAX as usize {
        for j in 0..h {
            let f = pos as f32 * inv[j];
            t[pos * HD as usize + j] = (f as f64).cos() as f32;
            t[pos * HD as usize + h + j] = (f as f64).sin() as f32;
        }
    }
    t
}

// ------------------------------------------------------------------------------------------- packing

fn layer_names(i: usize) -> Vec<(String, String)> {
    let p = format!("model.audio_tower.layers.{i}.");
    let l = format!("L{i}.");
    [("layer_norm1.weight", "ln1.g"), ("layer_norm1.bias", "ln1.b"), ("self_attn.q_proj.weight", "q.w"), ("self_attn.k_proj.weight", "k.w"),
        ("self_attn.v_proj.weight", "v.w"), ("self_attn.o_proj.weight", "o.w"), ("self_attn.o_proj.bias", "o.b"), ("layer_norm2.weight", "ln2.g"),
        ("layer_norm2.bias", "ln2.b"), ("mlp.fc1.weight", "fc1.w"), ("mlp.fc1.bias", "fc1.b"), ("mlp.fc2.weight", "fc2.w"), ("mlp.fc2.bias", "fc2.b")]
        .iter().map(|(a, b)| (format!("{p}{a}"), format!("{l}{b}"))).collect()
}

/// Pack the HF safetensors checkpoint (and the feature constants) into a weight blob. Every matrix
/// `X.w` is stored three ways: f16 hi rows (`X.w`), f16 lo rows (`X.wl`, the split plan), f32 rows
/// (`X.wf`, the FMA plan); vectors f32. The upsampler conv kernel [1536, 192, 3] is viewed as
/// [1536, 576] (ci * 3 + k, the im2col order).
pub fn pack(safetensors: &Path, out: &Path) -> Result<Vec<blob::Entry>, Error> {
    let file = std::fs::File::open(safetensors)?;
    let map = unsafe { memmap2::Mmap::map(&file)? };
    let st = safetensors::SafeTensors::deserialize(&map).map_err(|e| Error::Blob(e.to_string()))?;
    let get = |n: &str| -> Result<(Vec<u64>, Vec<f32>), Error> {
        let t = st.tensor(n).map_err(|e| Error::Blob(format!("{n}: {e}")))?;
        Ok((t.shape().iter().map(|x| *x as u64).collect(), blob::tensor_f32(&t)?))
    };
    let mut names: Vec<(String, String)> = vec![
        ("model.audio_tower.embedder.projection.weight".into(), "emb.w".into()),
        ("model.audio_tower.input_layer_norm.weight".into(), "in.g".into()), ("model.audio_tower.input_layer_norm.bias".into(), "in.b".into()),
        ("model.audio_tower.layer_norm.weight".into(), "fin.g".into()), ("model.audio_tower.layer_norm.bias".into(), "fin.b".into()),
        ("model.proj.weight".into(), "proj.w".into()), ("model.proj.bias".into(), "proj.b".into()),
        ("model.upsampler.conv.bias".into(), "up.b".into()),
        ("classifier.dense.weight".into(), "dense.w".into()), ("classifier.dense.bias".into(), "dense.b".into()),
        ("classifier.out_proj.weight".into(), "out.w".into()), ("classifier.out_proj.bias".into(), "out.b".into()),
        ("silence_embeds".into(), "silence".into()),
    ];
    for i in 0..LAYERS { names.extend(layer_names(i)); }
    let mut ts: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
    for (a, b) in &names { let (s, v) = get(a)?; ts.push((b.clone(), s, v)); }
    let (s, w) = get("model.upsampler.conv.weight")?;
    if s != [1536, 192, 3] { return Err(Error::Blob(format!("upsampler shape {s:?}"))); }
    ts.push(("up.w".into(), vec![s[0], s[1] * s[2]], w));
    // the feature constants, as matrices of the same three forms
    ts.push(("dft.w".into(), vec![2 * NB as u64, NFFT as u64], dft_basis()));
    ts.push(("mel.w".into(), vec![MELS as u64, NB as u64], mel_filters()));
    ts.push(("window".into(), vec![NFFT as u64], window()));
    let n_ckpt = names.len() + 1;
    let n_st = st.names().len();
    if n_ckpt != n_st { return Err(Error::Blob(format!("packed {n_ckpt} checkpoint tensors, the file has {n_st}"))); }
    let extra: Vec<(String, Vec<u64>, Vec<f32>)> = ts.iter().filter(|(n, s, _)| n.ends_with(".w") && s.len() == 2)
        .flat_map(|(n, s, v)| [(format!("{n}l"), s.clone(), blob::split_f16(v).1), (format!("{n}f"), s.clone(), v.clone())]).collect();
    ts.extend(extra);
    blob::write(out, &ts, |name, shape| Some(if (name.ends_with(".w") || name.ends_with(".wl")) && shape.len() == 2 { Format::F16Rows } else { Format::F32 }))
}

/// The precision plan (its name enters `Backend`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Precision {
    /// f32 activations; weights as hi/lo f16 pairs; GEMMs on the matrix units as hi*hi + (hi*lo + lo*hi) 2^-11.
    F32Split,
    /// f32 activations and weights; GEMMs on K2 (packed FMA, f32 A and B), one sequential sum over K.
    F32Fma,
    /// F32Fma with every 16-wide k tile summed from zero and the tiles added in order (K2 PARTS = K/16):
    /// closer to the exact function (T1), slower.
    F32FmaTiled,
}
impl Precision {
    pub fn name(self) -> &'static str { match self { Precision::F32Split => "nemotron-f32split-v1", Precision::F32Fma => "nemotron-f32fma-v1", Precision::F32FmaTiled => "nemotron-f32fma-tiled-v1" } }
    pub fn parse(s: &str) -> Option<Precision> { match s { "split" | "f32split" => Some(Precision::F32Split), "fma" | "f32fma" => Some(Precision::F32Fma), "fmatiled" | "f32fmatiled" => Some(Precision::F32FmaTiled), _ => None } }
}

/// The plan the product runs. F32FmaTiled since the T3 + measure verdict of 2026-12-01: on 10 records
/// both FMA plans give the same decisions (both differ from torch on INST_044 by the same cache
/// near-tie), and 10 + 10 interleaved INST_023 runs show no cost difference (GPU-s p 0.48, cgroup
/// CPU-s p 0.97), so the plan closer to the exact function wins the tie. Its name enters Backend.
pub const DEFAULT: Precision = Precision::F32FmaTiled;

/// The checkpoint's weights in device memory (GTT), shared by every program.
pub struct Weights { bufs: BTreeMap<String, Buffer>, pub address: [u8; 32], pub precision: Precision }

impl Weights {
    /// Upload what the plan reads.
    pub fn load(dev: &mut Device, b: &Blob, precision: Precision) -> Result<Weights, Error> {
        let mut bufs = BTreeMap::new();
        for name in b.entries.keys() {
            let mat = name.ends_with(".w") || name.ends_with(".wl") || name.ends_with(".wf");
            let used = !mat || match precision { Precision::F32Split => !name.ends_with(".wf"), Precision::F32Fma | Precision::F32FmaTiled => name.ends_with(".wf") };
            if used { bufs.insert(name.clone(), b.upload(dev, name, Residence::Gtt)?); }
        }
        if !bufs.contains_key("L30.fc2.b") || !bufs.contains_key("window") { return Err(Error::Blob("blob is not a Nemotron pack".into())); }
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
const ACT_GELU: u32 = 1;
const ACT_RELU: u32 = 3;

fn gp(m: u32, n: u32, k: u32, lda: u32, ldb: u32, ldc: u32, ldr: u32) -> GemmFmaPush {
    GemmFmaPush { M: m, N: n, K: k, lda, ldb, ldc, ldr, sa: 0, sb: 0, sc: 0, sr: 0, alpha: 1.0 }
}

/// The GEMM contract of a precision: hi/lo f16 splits on the matrix units, or f32 FMA (one sum over K
/// as the device orders it, or the tiled order the precision names).
fn kernel(pr: Precision, act: u32, bias: bool, res: bool) -> ops::Gemm {
    let g = ops::Gemm { act, bias, res, out_f32: true, res_f32: true, ..Default::default() };
    match pr {
        Precision::F32Split => ops::Gemm { a_split: true, b_split: true, ..g },
        Precision::F32Fma => ops::Gemm { a_f32: true, b_f32: true, ..g },
        Precision::F32FmaTiled => ops::Gemm { a_f32: true, b_f32: true, acc: ops::Acc::Tiles16, ..g },
    }
}

/// A tensor read back for T1: rows of `cols` f32 per slot (`rows_per_slot` of them).
#[derive(Clone, Debug)]
pub struct Tap { pub name: String, pub t: T, pub rows_per_slot: u32, pub cols: u32 }

struct Ctx<'a> { b: Builder, w: &'a Weights, pr: Precision, taps: Vec<Tap>, want_taps: bool }
impl Ctx<'_> {
    fn wt(&mut self, name: &str) -> Result<T, Error> { self.w.t(&mut self.b, name) }
    fn act(&mut self, name: &str, slots: u32, rows_per_slot: u32, cols: u32, tap: bool) -> T {
        let bytes = (slots * rows_per_slot * cols) as u64 * 4;
        if self.want_taps && tap {
            let t = self.b.tensor(name, Kind::Output, bytes);
            self.taps.push(Tap { name: name.into(), t, rows_per_slot, cols });
            t
        } else { self.b.tensor(name, Kind::Intermediate, bytes) }
    }
    #[allow(clippy::too_many_arguments)]
    fn gemm(&mut self, label: &str, wname: &str, bias: bool, act: u32, p: GemmFmaPush, a: T, c: T, res: Option<T>) -> Result<(), Error> {
        let (w, wl) = match self.pr {
            Precision::F32Split => (self.wt(&format!("{wname}.w"))?, Some(self.wt(&format!("{wname}.wl"))?)),
            Precision::F32Fma | Precision::F32FmaTiled => (self.wt(&format!("{wname}.wf"))?, None),
        };
        let bi = if bias { Some(self.wt(&format!("{wname}.b"))?) } else { None };
        let k = kernel(self.pr, act, bias, res.is_some());
        ops::gemm_split(&mut self.b, label, k, p, 1, a, w, wl, c, bi, res, Offs::default())
    }
    fn ln(&mut self, label: &str, rows: u32, x: T, y: T, g: &str, bt: &str) -> Result<(), Error> {
        let (g, bt) = (self.wt(g)?, self.wt(bt)?);
        ops::norm(&mut self.b, label, NormContract { MODE: 0, IN_F32: true, OUT_F32: true }, NormPush { rows, W: D, ldi: D, ldo: D, gridx: 0, eps: EPS }, x, y, Some(g), Some(bt))
    }
}

/// Features + embedder for `EMB_ROWS` encoder frames: samples (already preemphasised, centre padding
/// included) in, embeds [EMB_ROWS, 512] out.
pub struct EmbedProgram { pub prog: Program, samples: T, lens: T, emb: T, pub taps: Vec<Tap> }

pub fn build_embed(dev: &mut Device, w: &Weights, taps: bool) -> Result<EmbedProgram, Error> {
    let mut cx = Ctx { b: Builder::for_device(dev), w, pr: w.precision, taps: Vec::new(), want_taps: taps };
    let f = EMB_MEL;
    let samples = cx.b.tensor("samples", Kind::Input, EMB_SAMPLES as u64 * 4);
    let lens = cx.b.tensor("mel.len", Kind::Input, 4);
    let win = cx.wt("window")?;
    let fr = cx.act("frames", 1, f, NFFT, false);
    ops::features(&mut cx.b, "frame", FeaturesContract { MODE: 0, PAD: 0, REMOVE_DC: false, KIND: 0 },
        FeaturesPush { n: EMB_SAMPLES, F: f, NFFT, L: NFFT, HOP, off: 0, scale: 1.0, ..Default::default() }, samples, Some(win), fr)?;
    let spec = cx.act("spec", 1, f, 2 * NB, false);
    cx.gemm("dft", "dft", false, ACT_NONE, gp(f, 2 * NB, NFFT, NFFT, NFFT, 2 * NB, 0), fr, spec, None)?;
    let pw = cx.act("power", 1, f, NB, false);
    ops::features(&mut cx.b, "power", FeaturesContract { MODE: 1, PAD: 0, REMOVE_DC: false, KIND: 0 }, FeaturesPush { F: f, NB, ld: 2 * NB, ..Default::default() }, spec, None, pw)?;
    let ml = cx.act("mel", 1, f, MELS, false);
    cx.gemm("melfb", "mel", false, ACT_NONE, gp(f, MELS, NB, NB, NB, MELS, 0), pw, ml, None)?;
    let lg = cx.act("logmel", 1, f, MELS, false);
    ops::features(&mut cx.b, "log", FeaturesContract { MODE: 2, PAD: 0, REMOVE_DC: false, KIND: 0 }, FeaturesPush { n: f * MELS, guard: LOG_GUARD, floor_: 0.0, mul: 1.0, ..Default::default() }, ml, None, lg)?;
    let feat = cx.act("features", 1, f, MELS, true);
    ops::eltwise(&mut cx.b, "mel.mask", EltwiseContract { OP: 31, IN_F32: true, OUT_F32: true }, EltwisePush { n: 0, rows: f, cols: MELS, is0: f, is1: 0, os0: 0, os1: 0 }, lg, Some(lens), feat)?;
    let emb = cx.b.tensor("embeds", Kind::Output, (EMB_ROWS * D) as u64 * 4);
    cx.gemm("embed", "emb", false, ACT_NONE, gp(EMB_ROWS, D, SUB * MELS, SUB * MELS, SUB * MELS, D, 0), feat, emb, None)?;
    let taps = cx.taps;
    let prog = cx.b.finish(dev)?;
    Ok(EmbedProgram { prog, samples, lens, emb, taps })
}

impl EmbedProgram {
    pub fn write_inputs(&self, dev: &mut Device, samples: &[f32], valid_mel: u32) -> Result<(), Error> {
        if samples.len() != EMB_SAMPLES as usize { return Err(Error::Input(format!("{} samples for an embed run of {EMB_SAMPLES}", samples.len()))); }
        self.prog.write(dev, self.samples, 0, &bytes32(samples))?;
        self.prog.write(dev, self.lens, 0, &bytesu(&[valid_mel.min(EMB_MEL)]))
    }
    pub fn run(&self, dev: &mut Device, samples: &[f32], valid_mel: u32) -> Result<(Vec<f32>, RunStats), Error> {
        self.write_inputs(dev, samples, valid_mel)?;
        let st = self.prog.run(dev)?;
        Ok((f32s(&self.prog.read(dev, self.emb, 0, (EMB_ROWS * D) as u64 * 4)?), st))
    }
    pub fn calibrate(&mut self, dev: &mut Device, slice_ms: f64) -> Result<RunStats, Error> {
        let z = vec![0f32; EMB_SAMPLES as usize];
        self.write_inputs(dev, &z, EMB_MEL)?;
        self.prog.calibrate(dev, slice_ms)
    }
    pub fn tap(&self, dev: &mut Device, name: &str, rows: u32) -> Result<Vec<f32>, Error> {
        let t = self.taps.iter().find(|t| t.name == name).ok_or_else(|| Error::Input(format!("no tap {name}")))?;
        Ok(f32s(&self.prog.read(dev, t.t, 0, (rows * t.cols) as u64 * 4)?))
    }
    pub fn free(self, dev: &mut Device) { self.prog.free(dev); }
}

/// The encoder + heads over `slots` chunk inputs of up to `LMAX` rows each.
pub struct EncProgram { pub prog: Program, pub slots: u32, x: T, klen: T, rlen: T, logits: T, pub taps: Vec<Tap> }

pub fn build_encoder(dev: &mut Device, w: &Weights, slots: u32, taps: bool) -> Result<EncProgram, Error> {
    let mut cx = Ctx { b: Builder::for_device(dev), w, pr: w.precision, taps: Vec::new(), want_taps: taps };
    let rows = slots * LMAX;
    let x = cx.b.tensor("x", Kind::Input, (rows * D) as u64 * 4);
    let klen = cx.b.tensor("klen", Kind::Input, slots as u64 * 4);
    let rlen = cx.b.tensor("rlen", Kind::Input, slots as u64 * 4);
    let rope = cx.b.tensor("rope", Kind::Input, (LMAX * HD) as u64 * 4);
    let mut h = cx.act("in_ln", slots, LMAX, D, true);
    cx.ln("in.ln", rows, x, h, "in.g", "in.b")?;
    let attn = AttnBidirContract { D: HD, OUT_F32: true, HAS_KLEN: true, QKV_F32: true };
    let (st, sh, sb) = (D, HD, LMAX * D);
    for i in 0..LAYERS {
        let p = |s: &str| format!("L{i}.{s}");
        let xa = cx.act(&p("xa"), slots, LMAX, D, false);
        cx.ln(&p("ln1"), rows, h, xa, &p("ln1.g"), &p("ln1.b"))?;
        let mut qkv = [0; 3];
        for (j, n) in ["q", "k", "v"].iter().enumerate() {
            let t = cx.act(&p(n), slots, LMAX, D, false);
            cx.gemm(&p(&format!("{n}.gemm")), &p(n), false, ACT_NONE, gp(rows, D, D, D, D, D, 0), xa, t, None)?;
            qkv[j] = t;
            if j < 2 {
                let r = cx.act(&p(&format!("{n}.rope")), slots, LMAX, D, false);
                ops::eltwise(&mut cx.b, &p(&format!("{n}.rope")), EltwiseContract { OP: 32, IN_F32: true, OUT_F32: true }, EltwisePush { n: 0, rows, cols: D, is0: HD, is1: LMAX, os0: 0, os1: 0 }, t, Some(rope), r)?;
                qkv[j] = r;
            }
        }
        let ao = cx.act(&p("attn"), slots, LMAX, D, false);
        ops::attn_bidir(&mut cx.b, &p("attn"), attn, AttnBidirPush { Tq: LMAX, Tk: LMAX, q_st: st, q_sh: sh, q_sb: sb, k_st: st, k_sh: sh, k_sb: sb, v_st: st, v_sh: sh, v_sb: sb, o_st: st, o_sh: sh, o_sb: sb, scale: 0.125 },
            slots, HEADS, qkv[0], qkv[1], qkv[2], ao, Some(klen))?;
        let hm = cx.act(&p("hmid"), slots, LMAX, D, false);
        cx.gemm(&p("o.gemm"), &p("o"), true, ACT_NONE, gp(rows, D, D, D, D, D, D), ao, hm, Some(h))?;
        let xf = cx.act(&p("xf"), slots, LMAX, D, false);
        cx.ln(&p("ln2"), rows, hm, xf, &p("ln2.g"), &p("ln2.b"))?;
        let f1 = cx.act(&p("fc1"), slots, LMAX, FF, false);
        cx.gemm(&p("fc1.gemm"), &p("fc1"), true, ACT_GELU, gp(rows, FF, D, D, D, FF, 0), xf, f1, None)?;
        let ho = cx.act(&format!("layer{i}"), slots, LMAX, D, true);
        cx.gemm(&p("fc2.gemm"), &p("fc2"), true, ACT_NONE, gp(rows, D, FF, FF, FF, D, D), f1, ho, Some(hm))?;
        h = ho;
    }
    let fin = cx.act("final", slots, LMAX, D, true);
    cx.ln("fin.ln", rows, h, fin, "fin.g", "fin.b")?;
    let pj = cx.act("proj", slots, LMAX, HEAD, true);
    cx.gemm("proj.gemm", "proj", true, ACT_NONE, gp(rows, HEAD, D, D, D, HEAD, 0), fin, pj, None)?;
    // rows at or past the input length to +0.0: the conv's right zero padding
    let pm = cx.act("proj.masked", slots, LMAX, HEAD, false);
    ops::eltwise(&mut cx.b, "proj.mask", EltwiseContract { OP: 31, IN_F32: true, OUT_F32: true }, EltwisePush { n: 0, rows, cols: HEAD, is0: LMAX, is1: 0, os0: 0, os1: 0 }, pj, Some(rlen), pm)?;
    let col = cx.act("up.col", slots, LMAX, HEAD * 3, false);
    ops::conv1d(&mut cx.b, "up.im2col", Conv1dContract { MODE: 1, ACT: 0, HAS_BIAS: false, HAS_RES: false, RES_FIRST: false, IN_F32: true, OUT_F32: true, CO_FAST: false, W_F32: false },
        Conv1dPush { B: slots, Cin: HEAD, T: LMAX, Cout: HEAD, Tout: LMAX, KS: 3, S: 1, P: 1, DIL: 1, G: 1, i_sc: 1, i_st: HEAD, i_sb: LMAX * HEAD, o_sc: 0, o_st: 0, o_sb: 0, alpha: 1.0 },
        pm, None, col, None, None)?;
    // upsampler + the classifier's first ReLU, [rows, 1536] = [rows * 8, 192]
    let up = cx.act("up", slots, LMAX * SUB, HEAD, true);
    cx.gemm("up.gemm", "up", true, ACT_RELU, gp(rows, HEAD * SUB, HEAD * 3, HEAD * 3, HEAD * 3, HEAD * SUB, 0), col, up, None)?;
    let dn = cx.act("dense", slots, LMAX * SUB, HEAD, false);
    cx.gemm("dense.gemm", "dense", true, ACT_RELU, gp(rows * SUB, HEAD, HEAD, HEAD, HEAD, HEAD, 0), up, dn, None)?;
    let logits = cx.b.tensor("logits", Kind::Output, (rows * SUB) as u64 * SPK as u64 * 4);
    cx.gemm("out.gemm", "out", true, ACT_NONE, gp(rows * SUB, SPK as u32, HEAD, HEAD, HEAD, SPK as u32, 0), dn, logits, None)?;
    let taps = cx.taps;
    let prog = cx.b.finish(dev)?;
    prog.write(dev, rope, 0, &bytes32(&rope_table()))?;
    Ok(EncProgram { prog, slots, x, klen, rlen, logits, taps })
}

/// One slot's chunk input: rows [n, 512] (n <= LMAX) and its count of valid keys (a prefix).
pub struct SlotIn<'a> { pub x: &'a [f32], pub rows: u32, pub keys: u32 }

impl EncProgram {
    /// Write inputs. `swap` (T4 mutation control): the key and row lengths of two slots written swapped.
    pub fn write_inputs(&self, dev: &mut Device, slots: &[Option<SlotIn>], swap: Option<(usize, usize)>) -> Result<(), Error> {
        if slots.len() != self.slots as usize { return Err(Error::Input(format!("{} slots for a program of {}", slots.len(), self.slots))); }
        let mut x = vec![0f32; (self.slots * LMAX * D) as usize];
        let mut kl = vec![0u32; self.slots as usize];
        let mut rl = vec![0u32; self.slots as usize];
        for (i, s) in slots.iter().enumerate() {
            if let Some(s) = s {
                if s.rows == 0 || s.rows > LMAX || s.keys > s.rows || s.x.len() != (s.rows * D) as usize { return Err(Error::Input(format!("slot {i}: {} rows, {} keys", s.rows, s.keys))); }
                let o = i * (LMAX * D) as usize;
                x[o..o + s.x.len()].copy_from_slice(s.x);
                kl[i] = s.keys;
                rl[i] = s.rows;
            }
        }
        if let Some((a, b)) = swap { kl.swap(a, b); rl.swap(a, b); }
        self.prog.write(dev, self.x, 0, &bytes32(&x))?;
        self.prog.write(dev, self.klen, 0, &bytesu(&kl))?;
        self.prog.write(dev, self.rlen, 0, &bytesu(&rl))
    }
    /// Run; each filled slot's logits [rows * 8, 8].
    pub fn run(&self, dev: &mut Device, slots: &[Option<SlotIn>], swap: Option<(usize, usize)>) -> Result<(Vec<Option<Vec<f32>>>, RunStats), Error> {
        self.write_inputs(dev, slots, swap)?;
        let st = self.prog.run(dev)?;
        let mut out = Vec::with_capacity(slots.len());
        for (i, s) in slots.iter().enumerate() {
            out.push(match s {
                None => None,
                Some(s) => {
                    let per = (LMAX * SUB) as u64 * SPK as u64 * 4;
                    Some(f32s(&self.prog.read(dev, self.logits, i as u64 * per, (s.rows * SUB) as u64 * SPK as u64 * 4)?))
                }
            });
        }
        Ok((out, st))
    }
    /// Calibrate on the worst case: every slot a full 684-row input with every key valid.
    pub fn calibrate(&mut self, dev: &mut Device, slice_ms: f64) -> Result<RunStats, Error> {
        let n = (CACHE + FIFO + CHUNK + RIGHT) as u32;
        let z = vec![0.1f32; (n * D) as usize];
        let slots: Vec<Option<SlotIn>> = (0..self.slots).map(|_| Some(SlotIn { x: &z, rows: n, keys: n })).collect();
        self.write_inputs(dev, &slots, None)?;
        self.prog.calibrate(dev, slice_ms)
    }
    pub fn tap(&self, dev: &mut Device, name: &str, slot: usize, rows: u32) -> Result<Vec<f32>, Error> {
        let t = self.taps.iter().find(|t| t.name == name).ok_or_else(|| Error::Input(format!("no tap {name}")))?;
        let off = slot as u64 * t.rows_per_slot as u64 * t.cols as u64 * 4;
        Ok(f32s(&self.prog.read(dev, t.t, off, (rows * t.cols) as u64 * 4)?))
    }
    pub fn free(self, dev: &mut Device) { self.prog.free(dev); }
}

// ------------------------------------------------------------------------------------------- host half

/// Preemphasis as the feature extractor computes it in f32: y[0] = x[0], y[t] = x[t] - 0.97 x[t-1].
pub fn preemphasis(x: &[f32]) -> Vec<f32> {
    let mut y = Vec::with_capacity(x.len());
    if x.is_empty() { return y; }
    y.push(x[0]);
    for t in 1..x.len() { let p = PREEMPH * x[t - 1]; y.push(x[t] - p); }
    y
}

/// Mel frames (centre padding) and the valid ones (the attention mask).
pub fn mel_frames(samples: usize) -> (usize, usize) { (1 + samples / HOP as usize, samples / HOP as usize) }

fn sigmoid(x: f32) -> f32 { 1.0 / (1.0 + (-x).exp()) }

/// The arrival-order speaker cache and FIFO of the reference, offline sizes.
#[derive(Clone, Debug, Default)]
pub struct SpeakerCache {
    pub embeds: Vec<f32>,
    pub probs: Vec<f32>,
    pub fifo: Vec<f32>,
    pub compressed: bool,
    min_pos: usize,
    strong: usize,
    weak: usize,
}

impl SpeakerCache {
    pub fn new() -> SpeakerCache {
        let budget = (CACHE / SPK - SIL_FRAMES) as f64;
        SpeakerCache { min_pos: (budget * MIN_POS_RATE).floor() as usize, strong: (budget * STRONG_RATE).floor() as usize, weak: (budget * WEAK_RATE).floor() as usize, ..Default::default() }
    }
    pub fn n_cache(&self) -> usize { self.embeds.len() / D as usize }
    pub fn n_fifo(&self) -> usize { self.fifo.len() / D as usize }

    /// sigmoid, 8:1 average pool, zeroed on masked frames: [rows, 8]
    fn pool(logits: &[f32], rows: usize, mask: &[bool]) -> Vec<f32> {
        let mut p = vec![0f32; rows * SPK];
        for r in 0..rows {
            for s in 0..SPK {
                let mut acc = 0f32;
                for k in 0..SUB as usize { acc += sigmoid(logits[(r * SUB as usize + k) * SPK + s]); }
                let v = acc / SUB as f32;
                p[r * SPK + s] = if mask[r] { v } else { 0.0 };
            }
        }
        p
    }

    /// The reference's `update`: push a processed chunk, move the oldest frames to the cache when the
    /// FIFO overflows, compress the cache when it is over capacity.
    pub fn update(&mut self, input: &[f32], logits: &[f32], silence: &[f32], n_chunk: usize, mask: &[bool], lookback: usize) {
        let d = D as usize;
        let rows = input.len() / d;
        let (nc, nf) = (self.n_cache(), self.n_fifo());
        let probs = Self::pool(logits, rows, mask);
        let cs = nc + nf + lookback;
        let mut fifo = self.fifo.clone();
        fifo.extend_from_slice(&input[cs * d..(cs + n_chunk) * d]);
        let nfifo = fifo.len() / d;
        let popped = if nfifo <= FIFO { 0 } else { UPDATE.max(nfifo - FIFO).min(nfifo) };
        if popped > 0 {
            let mut fprobs = probs[nc * SPK..(nc + nf) * SPK].to_vec();
            fprobs.extend_from_slice(&probs[cs * SPK..(cs + n_chunk) * SPK]);
            let stored = if self.compressed { self.probs[..nc * SPK].to_vec() } else { probs[..nc * SPK].to_vec() };
            let mut ce = self.embeds.clone();
            ce.extend_from_slice(&fifo[..popped * d]);
            let mut cp = stored;
            cp.extend_from_slice(&fprobs[..popped * SPK]);
            fifo.drain(..popped * d);
            if ce.len() / d > CACHE {
                let (e, p) = self.compress(&ce, &cp, silence);
                ce = e;
                cp = p;
                self.compressed = true;
            }
            self.embeds = ce;
            self.probs = cp;
        }
        self.fifo = fifo;
    }

    fn scores(&self, probs: &[f32], n: usize) -> Vec<f32> {
        let thr = SCORE_THRESHOLD;
        let ln05 = (0.5f64).ln() as f32;
        let mut sc = vec![0f32; n * SPK];
        for f in 0..n {
            let lp: Vec<f32> = (0..SPK).map(|s| probs[f * SPK + s].max(thr).ln()).collect();
            let lc: Vec<f32> = (0..SPK).map(|s| (1.0 - probs[f * SPK + s]).max(thr).ln()).collect();
            let sum: f32 = lc.iter().sum();
            for s in 0..SPK {
                let v = lp[s] - lc[s] + sum - ln05;
                sc[f * SPK + s] = if probs[f * SPK + s] > 0.5 { v } else { f32::NEG_INFINITY };
            }
        }
        for s in 0..SPK {
            let pos = (0..n).filter(|&f| sc[f * SPK + s] > 0.0).count();
            if pos >= self.min_pos {
                for f in 0..n {
                    let v = sc[f * SPK + s];
                    // ~is_positive & is_speech & has_enough_positive -> -inf
                    if !(v > 0.0) && probs[f * SPK + s] > 0.5 { sc[f * SPK + s] = f32::NEG_INFINITY; }
                }
            }
        }
        sc
    }

    /// Indices of the k largest in `v`, exactly as the reference's `torch.topk(sorted=False)` picks
    /// them on the CPU, exact ties included: a top-k over f32 scores meets bit-equal values at the
    /// cut (INST_044, compression 20: two frames score 0.6928573846817017 at ranks 263 and 264), and
    /// which one is kept decides every later chunk. torch's CPU kernel (TopKImpl.h) fills
    /// (value, index) pairs in index order and, when k * 64 > n (always here: n <= 604 frames, or
    /// 8 * 605 flat, against k = 24, 48 and 264), runs libstdc++'s `std::nth_element` at k - 1 with
    /// `a > b`. This is that introselect, step for step (median-of-three into first, unguarded
    /// partition, insertion sort below four elements). Checked against torch.topk on 2100 tie-heavy
    /// inputs, as ordered lists.
    fn topk(v: &[f32], k: usize) -> Vec<usize> {
        let n = v.len();
        assert!(k >= 1 && k <= n && k * 64 > n, "topk({n}, {k}): torch takes its partial_sort path");
        let mut q: Vec<(f32, usize)> = v.iter().copied().zip(0..).collect();
        let gt = |a: &(f32, usize), b: &(f32, usize)| a.0 > b.0;
        let nth = k - 1;
        let (mut first, mut last) = (0usize, n);
        let mut depth = 2 * (usize::BITS - 1 - n.leading_zeros()) as usize;
        while last - first > 3 {
            // never reached at these sizes (introselect's heap_select fallback)
            assert!(depth > 0, "topk: introselect depth limit");
            depth -= 1;
            let (a, b, c) = (first + 1, first + (last - first) / 2, last - 1);
            let m = if gt(&q[a], &q[b]) {
                if gt(&q[b], &q[c]) { b } else if gt(&q[a], &q[c]) { c } else { a }
            } else if gt(&q[a], &q[c]) { a } else if gt(&q[b], &q[c]) { c } else { b };
            q.swap(first, m);
            let (mut lo, mut hi) = (first + 1, last);
            loop {
                while gt(&q[lo], &q[first]) { lo += 1; }
                hi -= 1;
                while gt(&q[first], &q[hi]) { hi -= 1; }
                if lo >= hi { break; }
                q.swap(lo, hi);
                lo += 1;
            }
            if lo <= nth { first = lo; } else { last = lo; }
        }
        for i in first + 1..last {
            let x = q[i];
            if gt(&x, &q[first]) {
                q.copy_within(first..i, first + 1);
                q[first] = x;
            } else {
                let mut j = i;
                while gt(&x, &q[j - 1]) { q[j] = q[j - 1]; j -= 1; }
                q[j] = x;
            }
        }
        q[..k].iter().map(|p| p.1).collect()
    }

    fn compress(&self, embeds: &[f32], probs: &[f32], silence: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let d = D as usize;
        let n = embeds.len() / d;
        let mut sc = self.scores(probs, n);
        for f in CACHE..n { for s in 0..SPK { sc[f * SPK + s] += LATEST_BOOST; } }
        let strong = (-2.0 * (0.5f64).ln()) as f32;
        let weak = (-(0.5f64).ln()) as f32;
        for (k, boost) in [(self.strong, strong), (self.weak, weak)] {
            for s in 0..SPK {
                let col: Vec<f32> = (0..n).map(|f| sc[f * SPK + s]).collect();
                for f in Self::topk(&col, k) { sc[f * SPK + s] += boost; }
            }
        }
        let ns = n + SIL_FRAMES;
        // flat over (speaker, frame), silence rows scored +inf
        let mut flat = vec![0f32; SPK * ns];
        for s in 0..SPK { for f in 0..ns { flat[s * ns + f] = if f < n { sc[f * SPK + s] } else { f32::INFINITY }; } }
        let sentinel = ns * SPK;
        let mut sel: Vec<usize> = Self::topk(&flat, CACHE).into_iter().map(|i| if flat[i] == f32::NEG_INFINITY { sentinel } else { i }).collect();
        sel.sort();
        let mut e = Vec::with_capacity(CACHE * d);
        let mut p = Vec::with_capacity(CACHE * SPK);
        for i in sel {
            let f = if i == sentinel { n } else { (i % ns).min(n) };
            if f == n { e.extend_from_slice(silence); p.extend_from_slice(&[0f32; SPK]); } else { e.extend_from_slice(&embeds[f * d..(f + 1) * d]); p.extend_from_slice(&probs[f * SPK..(f + 1) * SPK]); }
        }
        (e, p)
    }
}

/// One speech segment: [start, end) in 10 ms frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Segment { pub start: u32, pub end: u32, pub speaker: u32 }
impl Segment {
    pub fn start_s(&self) -> f64 { self.start as f64 / 100.0 }
    pub fn end_s(&self) -> f64 { self.end as f64 / 100.0 }
}

/// `extract_speaker_dict` at threshold 0.5: runs of sigmoid(logit) > 0.5 within the valid frames,
/// sorted by (start, speaker).
pub fn segments(logits: &[f32], valid: usize) -> Vec<Segment> {
    let frames = logits.len() / SPK;
    let mut out = Vec::new();
    for s in 0..SPK {
        let mut start: Option<u32> = None;
        for f in 0..=frames {
            let on = f < frames && f < valid && sigmoid(logits[f * SPK + s]) > 0.5;
            match (on, start) {
                (true, None) => start = Some(f as u32),
                (false, Some(a)) => { out.push(Segment { start: a, end: f as u32, speaker: s as u32 }); start = None; }
                _ => {}
            }
        }
    }
    out.sort_by_key(|g| (g.start, g.speaker));
    out
}

/// The order nemotron/diarize.py writes: segments with end > start, sorted by (start, end, speaker)
/// (its tuple sort; extract_speaker_dict's own order is (start, speaker)).
pub fn production_order(segs: &[Segment]) -> Vec<Segment> {
    let mut v: Vec<Segment> = segs.iter().copied().filter(|s| s.end > s.start).collect();
    v.sort_by_key(|g| (g.start, g.end, g.speaker));
    v
}

/// A whole-file result.
#[derive(Clone, Debug)]
pub struct Diarization { pub logits: Vec<f32>, pub frames: usize, pub valid: usize, pub segments: Vec<Segment>, pub chunks: usize }

/// The per-file state of the chunk loop (what a slot carries between encoder runs).
pub struct FileRun { embeds: Vec<f32>, n_emb: usize, valid_mel: usize, frames: usize, cache: SpeakerCache, next: usize, logits: Vec<f32>, chunks: usize, pending: Option<(Vec<f32>, usize, usize, usize, Vec<bool>)> }

impl FileRun {
    fn emb_mask(&self, j: usize) -> bool { j * (SUB as usize) < self.valid_mel }
    pub fn done(&self) -> bool { self.next >= self.n_emb && self.pending.is_none() }
    /// Assemble the next chunk input: (input rows, n rows, valid keys).
    fn prepare(&mut self) -> Result<(), Error> {
        let d = D as usize;
        let start = self.next;
        let end = (start + CHUNK).min(self.n_emb);
        let cstart = start.saturating_sub(LEFT);
        let lb = start - cstart;
        let cend = (end + RIGHT).min(self.n_emb);
        let mut x = self.cache.embeds.clone();
        x.extend_from_slice(&self.cache.fifo);
        let cached = x.len() / d;
        x.extend_from_slice(&self.embeds[cstart * d..cend * d]);
        let rows = x.len() / d;
        let mut mask = vec![true; cached];
        mask.extend((cstart..cend).map(|j| self.emb_mask(j)));
        let keys = mask.iter().take_while(|m| **m).count();
        if mask[keys..].iter().any(|m| *m) { return Err(Error::Input("key mask is not a suffix".into())); }
        self.pending = Some((x, rows, keys, cached, mask));
        let _ = (lb, end);
        Ok(())
    }
    fn finish_chunk(&mut self, logits: &[f32], silence: &[f32]) {
        let (x, _rows, _keys, cached, mask) = self.pending.take().expect("pending chunk");
        let start = self.next;
        let end = (start + CHUNK).min(self.n_emb);
        let lb = start - start.saturating_sub(LEFT);
        let n_chunk = end - start;
        self.cache.update(&x, logits, silence, n_chunk, &mask, lb);
        let a = (cached + lb) * SUB as usize * SPK;
        self.logits.extend_from_slice(&logits[a..a + n_chunk * SUB as usize * SPK]);
        self.next = end;
        self.chunks += 1;
    }
    pub fn result(mut self) -> Diarization {
        self.logits.truncate(self.frames * SPK);
        let segments = segments(&self.logits, self.valid_mel);
        Diarization { logits: self.logits, frames: self.frames, valid: self.valid_mel, segments, chunks: self.chunks }
    }
}

/// Whole files to frame logits and segments: weights resident, the embed program and one encoder
/// program per slot count used (built and calibrated on first use).
pub struct Nemotron {
    pub weights: Weights,
    embed: Option<EmbedProgram>,
    enc: BTreeMap<u32, EncProgram>,
    silence: Vec<f32>,
    pub slice_ms: f64,
    pub gpu_s: f64,
    /// T4 mutation control: swap the lengths of these two slots on every encoder run
    pub swap: Option<(usize, usize)>,
}

impl Nemotron {
    pub fn new(dev: &mut Device, blob: &Blob, precision: Precision, slice_ms: f64) -> Result<Nemotron, Error> {
        let weights = Weights::load(dev, blob, precision)?;
        let silence = f32s(blob.bytes("silence")?);
        Ok(Nemotron { weights, embed: None, enc: BTreeMap::new(), silence, slice_ms, gpu_s: 0.0, swap: None })
    }

    pub fn warm(&mut self, dev: &mut Device, slots: &[u32]) -> Result<(), Error> {
        self.embed_prog(dev)?;
        for &s in slots { self.enc_prog(dev, s)?; }
        Ok(())
    }

    fn embed_prog(&mut self, dev: &mut Device) -> Result<&EmbedProgram, Error> {
        if self.embed.is_none() {
            let mut p = build_embed(dev, &self.weights, false)?;
            p.calibrate(dev, self.slice_ms)?;
            self.embed = Some(p);
        }
        Ok(self.embed.as_ref().unwrap())
    }

    fn enc_prog(&mut self, dev: &mut Device, slots: u32) -> Result<&EncProgram, Error> {
        if !self.enc.contains_key(&slots) {
            let mut p = build_encoder(dev, &self.weights, slots, false)?;
            p.calibrate(dev, self.slice_ms)?;
            self.enc.insert(slots, p);
        }
        Ok(&self.enc[&slots])
    }

    /// The embedder output of a whole file [n, 512] (and the mel frame counts).
    pub fn embeds(&mut self, dev: &mut Device, samples: &[f32]) -> Result<(Vec<f32>, usize, usize), Error> {
        let (frames, valid) = mel_frames(samples.len());
        let n = frames.div_ceil(SUB as usize);
        let y = preemphasis(samples);
        let mut out = Vec::with_capacity(n * D as usize);
        let mut gpu = 0.0;
        {
            let p = self.embed_prog(dev)?;
            let mut buf = vec![0f32; EMB_SAMPLES as usize];
            let mut e0 = 0usize;
            while e0 < n {
                let m0 = e0 * SUB as usize;
                let s0 = (m0 * HOP as usize) as i64 - (NFFT / 2) as i64;
                for (i, b) in buf.iter_mut().enumerate() {
                    let s = s0 + i as i64;
                    *b = if s >= 0 && (s as usize) < y.len() { y[s as usize] } else { 0.0 };
                }
                let vm = valid.saturating_sub(m0) as u32;
                let (e, st) = p.run(dev, &buf, vm)?;
                gpu += st.gpu_s;
                let take = (n - e0).min(EMB_ROWS as usize);
                out.extend_from_slice(&e[..take * D as usize]);
                e0 += take;
            }
        }
        self.gpu_s += gpu;
        Ok((out, frames, valid))
    }

    pub fn start(&mut self, dev: &mut Device, samples: &[f32]) -> Result<FileRun, Error> {
        if samples.len() < NFFT as usize { return Err(Error::Input(format!("{} samples: shorter than one window", samples.len()))); }
        let (embeds, frames, valid) = self.embeds(dev, samples)?;
        let n_emb = embeds.len() / D as usize;
        Ok(FileRun { embeds, n_emb, valid_mel: valid, frames, cache: SpeakerCache::new(), next: 0, logits: Vec::new(), chunks: 0, pending: None })
    }

    /// One encoder run over the files' next chunks (`runs[i]` in slot i; None or finished: empty).
    pub fn step(&mut self, dev: &mut Device, slots: u32, runs: &mut [Option<&mut FileRun>]) -> Result<(), Error> {
        for r in runs.iter_mut().flatten() { if !r.done() { r.prepare()?; } }
        let swap = self.swap;
        let p = self.enc_prog(dev, slots)?;
        let ins: Vec<Option<SlotIn>> = (0..slots as usize).map(|i| runs.get(i).and_then(|r| r.as_ref()).and_then(|r| r.pending.as_ref().map(|(x, rows, keys, _, _)| SlotIn { x, rows: *rows as u32, keys: *keys as u32 }))).collect();
        let (outs, st) = p.run(dev, &ins, swap)?;
        drop(ins);
        self.gpu_s += st.gpu_s;
        for (i, o) in outs.into_iter().enumerate() {
            if let Some(l) = o { runs[i].as_mut().unwrap().finish_chunk(&l, &self.silence); }
        }
        Ok(())
    }

    /// Diarize one file alone (slot 0 of a one-slot program).
    pub fn diarize(&mut self, dev: &mut Device, samples: &[f32]) -> Result<Diarization, Error> {
        let mut r = self.start(dev, samples)?;
        while !r.done() { self.step(dev, 1, &mut [Some(&mut r)])?; }
        Ok(r.result())
    }

    /// Diarize files side by side: file i in slot `place[i]` of a `slots`-slot program; files that
    /// finish leave their slot empty.
    pub fn diarize_many(&mut self, dev: &mut Device, files: &[&[f32]], slots: u32, place: &[usize]) -> Result<Vec<Diarization>, Error> {
        if files.len() != place.len() || place.iter().any(|&p| p >= slots as usize) { return Err(Error::Input("placement".into())); }
        let mut runs: Vec<FileRun> = Vec::new();
        for f in files { runs.push(self.start(dev, f)?); }
        loop {
            if runs.iter().all(|r| r.done()) { break; }
            let mut by_slot: Vec<Option<&mut FileRun>> = (0..slots).map(|_| None).collect();
            for (r, &p) in runs.iter_mut().zip(place) { if !r.done() { by_slot[p] = Some(r); } }
            self.step(dev, slots, &mut by_slot)?;
        }
        Ok(runs.into_iter().map(|r| r.result()).collect())
    }

    /// The identity of every result: weights, precision plan, decode options, every pipeline built.
    pub fn backend(&self, dev: &Device) -> Backend {
        let mut pipes: Vec<&Pipeline> = self.embed.iter().flat_map(|p| p.prog.pipelines()).collect();
        pipes.extend(self.enc.values().flat_map(|p| p.prog.pipelines()));
        Backend::derive(&self.weights.address, self.weights.precision.name(), DECODE, &pipes, dev.facts())
    }

    pub fn free(self, dev: &mut Device) {
        if let Some(p) = self.embed { p.free(dev); }
        for (_, p) in self.enc { p.free(dev); }
        self.weights.free(dev);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segments_match_extract_speaker_dict_shape() {
        // speaker 0 on frames 1..3, speaker 1 on 2..5 (end beyond valid is cut)
        let mut l = vec![-5f32; 6 * SPK];
        for f in 1..3 { l[f * SPK] = 3.0; }
        for f in 2..6 { l[f * SPK + 1] = 3.0; }
        let s = segments(&l, 5);
        assert_eq!(s, vec![Segment { start: 1, end: 3, speaker: 0 }, Segment { start: 2, end: 5, speaker: 1 }]);
    }

    #[test]
    fn topk_breaks_ties_as_torch_does() {
        // torch 2.8.0+cpu torch.topk(sorted=False) on these, MEASURED; "lower index first" keeps
        // other sets on both
        let a: Vec<f32> = [2, 1, 1, 0, 2, 2, 2, 3, 3, 0, 2, 2, 0, 1, 1, 2, 1, 2, 2, 0].map(|x| x as f32).to_vec();
        assert_eq!(SpeakerCache::topk(&a, 5), vec![10, 7, 8, 0, 11]);
        let b: Vec<f32> = [1, 3, 3, 2, 0, 2, 0, 3, 3, 1, 3, 3, 1, 3, 1, 0, 2, 3, 2, 1, 3, 1, 1, 0, 0, 2, 3, 1, 2, 3, 0, 1, 2, 2, 1, 1, 0].map(|x| x as f32).to_vec();
        assert_eq!(SpeakerCache::topk(&b, 9), vec![8, 17, 20, 13, 11, 10, 26, 1, 7]);
    }

    #[test]
    fn cache_sizes_follow_the_reference() {
        let c = SpeakerCache::new();
        assert_eq!((c.min_pos, c.strong, c.weak), (16, 24, 48));
    }

    #[test]
    fn chunk_inputs_follow_the_reference_shapes() {
        // INST_032: 1435 encoder frames -> inputs 380, 684, 684, 684, 379 (MEASURED by the generator)
        let mut c = SpeakerCache::new();
        let d = D as usize;
        let n = 1435usize;
        let sil = vec![0f32; d];
        let mut next = 0;
        let mut rows = Vec::new();
        while next < n {
            let end = (next + CHUNK).min(n);
            let cend = (end + RIGHT).min(n);
            let r = c.n_cache() + c.n_fifo() + (cend - next);
            rows.push(r);
            let x = vec![0.5f32; r * d];
            let lg = vec![0.3f32; r * 8 * SPK];
            c.update(&x, &lg, &sil, end - next, &vec![true; r], 0);
            next = end;
        }
        assert_eq!(rows, vec![380, 684, 684, 684, 379]);
    }
}
