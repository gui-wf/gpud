//! wav2vec2 CTC: emissions on the GPU, one static program per bucket (B segments x Tf frames), for the
//! two architectures whisperx aligns with (`Arch`, read from the blob):
//! - pt: jonatasgrosman/wav2vec2-large-xlsr-53-portuguese (HF safetensors): layer-norm extractor with
//!   conv biases, 24 pre-LN layers of 1024, the program below;
//! - en: torchaudio WAV2VEC2_ASR_BASE_960H (fairseq base, LibriSpeech 960 h; `pack_torchaudio`):
//!   group-norm extractor without conv biases (L0 a direct f32 conv written channel-major per slot,
//!   K4 MODE 3 normalising each channel over the slot's own L0 frames, GELU, a 2-D copy to time-major
//!   rows; L1-L6 im2col + K1 and GELU), the encoder LayerNorm after the positional conv, then 12
//!   post-LN layers of 768 (attention + residual, K4; FF + residual, K4), no final LayerNorm. Post-LN
//!   runs on the F32Split plan only.
//!
//! Program (time-major activations, rows = batch-major frames):
//! - extractor: L0 direct K6 conv (k10 s5, f32 waveform in), then K4 LayerNorm over channels (f32) and
//!   GELU to f16; L1-L6 K6 im2col + K1 GEMM (bias, f32 out), LayerNorm, GELU to f16;
//! - feature projection: K4 LayerNorm (f16 out), K1 512 -> 1024 (f32 residual stream);
//! - positional conv (k128, 16 groups, weight norm folded at pack time): padded frames are forced to
//!   exactly +0.0 (row mask), then per group K6 im2col + K1 with GELU and the residual add fused;
//! - 24 pre-LN layers: K4, K1 q/k/v (f16), K5a with key lengths (padded keys never visited), K1 out
//!   + residual, K4, K1 fc1 + GELU (f16), K1 fc2 + residual; final K4 (f16);
//! - K1 lm head (f32 logits), K9 log-softmax rows (full row written).
//!
//! f16 storage, f32 arithmetic; the residual stream, LayerNorm inputs and the logits are f32. The
//! largest |x| at any f16 storage point on the canary set is 212 (MEASURED by the generator), far
//! under 65504 / 8, so no f16 point needs f32 (design 4.3); T1 asserts that record on every golden.
//!
//! Invariance: a frame's receptive field in the extractor stays inside its own segment's samples, rows
//! are independent in every K1/K4/K9, the positional conv sees +0.0 beyond the segment exactly as the
//! unpadded conv sees its zero padding, and attention never visits keys at or beyond the segment's
//! length. So a segment's emissions do not depend on the bucket, the slot or its neighbours (T4).

use crate::blob::{self, Blob, Format};
use crate::ops::{self, Offs};
use crate::plan::{Bucket, Builder, Kind, Program, RunStats, T};
use crate::vk::*;
use crate::{Backend, Error};
use std::collections::BTreeMap;
use std::path::Path;

pub const CONV: [(u32, u32); 7] = [(10, 5), (3, 2), (3, 2), (3, 2), (3, 2), (2, 2), (2, 2)];
pub const C: u32 = 512;
pub const D: u32 = 1024;
pub const HEADS: u32 = 16;
pub const FF: u32 = 4096;
pub const VOCAB: u32 = 46;
pub const LAYERS: usize = 24;
pub const POS_K: u32 = 128;
pub const POS_G: u32 = 16;
pub const EPS: f32 = 1e-5;
/// Largest bucket (frames x batch): 1536 frames = 30.7 s, more than a whisperx segment (<= 30 s).
pub const MAX_ROWS: u32 = 1536;
pub const BUCKET_FRAMES: [u32; 7] = [64, 128, 256, 512, 768, 1024, 1536];
/// Slice target (ms of GPU time per submission), a quarter of the core default: on the shared GPU (the
/// 860M also drives the desktop; other contexts preempt ours and the timestamps include it) packed
/// slices MEASURED up to 7x their calibrated sum, so 4 ms keeps them under the 50 ms ceiling.
pub const SLICE_MS: f64 = 4.0;
pub const BUCKET_BATCH: [u32; 3] = [1, 2, 4];

/// The shape of a checkpoint (read from its blob's entries; see the module doc).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Arch {
    pub d: u32,
    pub heads: u32,
    pub ff: u32,
    pub layers: usize,
    pub vocab: u32,
    /// pre-LN layers and a final encoder LayerNorm (xlsr); else post-LN with the encoder LayerNorm
    /// before the layers (fairseq base)
    pub norm_first: bool,
    /// the first extractor layer's GroupNorm (one group per channel over time), no norm after the
    /// others; else a LayerNorm over channels after every extractor layer
    pub group_norm: bool,
}
pub const XLSR53: Arch = Arch { d: D, heads: HEADS, ff: FF, layers: LAYERS, vocab: VOCAB, norm_first: true, group_norm: false };

/// Frames after each extractor layer for `samples` input samples (0 when too short for one frame).
pub fn layer_frames(samples: u32) -> [u32; 7] {
    let mut t = samples;
    let mut out = [0; 7];
    for (l, (k, s)) in CONV.iter().enumerate() {
        t = if t >= *k { (t - k) / s + 1 } else { 0 };
        out[l] = t;
    }
    out
}
pub fn frames(samples: u32) -> u32 { layer_frames(samples)[6] }
/// Samples of a bucket with `tf` output frames (the smallest input giving exactly `tf` frames).
pub fn bucket_samples(tf: u32) -> u32 { (tf - 1) * 320 + 400 }

pub fn buckets() -> Vec<Bucket> {
    let mut v = Vec::new();
    for &b in &BUCKET_BATCH { for &f in &BUCKET_FRAMES { if b * f <= MAX_ROWS { v.push(Bucket { rows: b, len: f }); } } }
    v
}

// ------------------------------------------------------------------------------------------- packing

fn layer_names(i: usize) -> [(String, String); 16] {
    let p = format!("wav2vec2.encoder.layers.{i}.");
    let l = format!("L{i}.");
    let m = |a: &str, b: &str| (format!("{p}{a}"), format!("{l}{b}"));
    [
        m("layer_norm.weight", "ln.g"), m("layer_norm.bias", "ln.beta"),
        m("attention.q_proj.weight", "q.w"), m("attention.q_proj.bias", "q.b"),
        m("attention.k_proj.weight", "k.w"), m("attention.k_proj.bias", "k.b"),
        m("attention.v_proj.weight", "v.w"), m("attention.v_proj.bias", "v.b"),
        m("attention.out_proj.weight", "o.w"), m("attention.out_proj.bias", "o.b"),
        m("final_layer_norm.weight", "fln.g"), m("final_layer_norm.bias", "fln.beta"),
        m("feed_forward.intermediate_dense.weight", "fc1.w"), m("feed_forward.intermediate_dense.bias", "fc1.b"),
        m("feed_forward.output_dense.weight", "fc2.w"), m("feed_forward.output_dense.bias", "fc2.b"),
    ]
}

/// Pack the HF safetensors checkpoint into a weight blob: matrices (and conv kernels as [Cout, Cin*K])
/// f16 rows for K1 (plus their split low halves), everything else f32; the positional conv's weight
/// norm folded as torch folds it (w = v * (g / |v|), norm over (out, in) per tap, f32 sequential).
/// Returns the blob's entries.
pub fn pack(safetensors: &Path, out: &Path) -> Result<Vec<blob::Entry>, Error> {
    let file = std::fs::File::open(safetensors)?;
    let map = unsafe { memmap2::Mmap::map(&file)? };
    let st = safetensors::SafeTensors::deserialize(&map).map_err(|e| Error::Blob(e.to_string()))?;
    let get = |n: &str| -> Result<(Vec<u64>, Vec<f32>), Error> {
        let t = st.tensor(n).map_err(|e| Error::Blob(format!("{n}: {e}")))?;
        Ok((t.shape().iter().map(|x| *x as u64).collect(), blob::tensor_f32(&t)?))
    };
    let mut ts: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
    for l in 0..7 {
        let p = format!("wav2vec2.feature_extractor.conv_layers.{l}.");
        let (s, w) = get(&format!("{p}conv.weight"))?;
        ts.push((format!("c{l}.w"), vec![s[0], s[1] * s[2]], w));
        for (a, b) in [("conv.bias", "b"), ("layer_norm.weight", "g"), ("layer_norm.bias", "beta")] {
            let (s, v) = get(&format!("{p}{a}"))?;
            ts.push((format!("c{l}.{b}"), s, v));
        }
    }
    for (a, b) in [("wav2vec2.feature_projection.layer_norm.weight", "fp.g"), ("wav2vec2.feature_projection.layer_norm.bias", "fp.beta"),
        ("wav2vec2.feature_projection.projection.weight", "proj.w"), ("wav2vec2.feature_projection.projection.bias", "proj.b"),
        ("wav2vec2.encoder.pos_conv_embed.conv.bias", "pos.b"), ("wav2vec2.encoder.layer_norm.weight", "enc.g"),
        ("wav2vec2.encoder.layer_norm.bias", "enc.beta"), ("lm_head.weight", "lm.w"), ("lm_head.bias", "lm.b")] {
        let (s, v) = get(a)?;
        ts.push((b.into(), s, v));
    }
    let (_, g) = get("wav2vec2.encoder.pos_conv_embed.conv.weight_g")?;
    let (sv, v) = get("wav2vec2.encoder.pos_conv_embed.conv.weight_v")?;
    ts.push(fold_pos(&sv, &g, &v, D)?);
    for i in 0..LAYERS { for (a, b) in layer_names(i) { let (s, v) = get(&a)?; ts.push((b, s, v)); } }
    finish_pack(ts, out)
}

/// Pack torchaudio's WAV2VEC2_ASR_BASE_960H state dict (`wav2vec2_fairseq_base_ls960_asr_ls960.pth`, the
/// model whisperx aligns en with) into a weight blob laid out as `pack`'s, plus `c0.wf` (the first conv
/// in f32 for the direct conv) and the `post_ln` marker. The aux head drops rows 1, 2, 3 as torchaudio's
/// bundle does (`_remove_aux_axis`), leaving its 29 labels.
pub fn pack_torchaudio(pth: &Path, out: &Path) -> Result<Vec<blob::Entry>, Error> {
    let sd = crate::torchzip::state_dict_top(pth)?;
    let get = |n: &str| -> Result<(Vec<u64>, Vec<f32>), Error> {
        let t = sd.get(n).ok_or_else(|| Error::Blob(format!("checkpoint lacks {n}")))?;
        Ok((t.shape.clone(), t.data.clone()))
    };
    let mut ts: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
    for l in 0..7 {
        let (s, w) = get(&format!("feature_extractor.conv_layers.{l}.conv.weight"))?;
        if l == 0 { ts.push(("c0.wf".into(), vec![s[0], s[1] * s[2]], w.clone())); }
        ts.push((format!("c{l}.w"), vec![s[0], s[1] * s[2]], w));
    }
    for (a, b) in [("feature_extractor.conv_layers.0.layer_norm.weight", "c0.g"), ("feature_extractor.conv_layers.0.layer_norm.bias", "c0.beta"),
        ("encoder.feature_projection.layer_norm.weight", "fp.g"), ("encoder.feature_projection.layer_norm.bias", "fp.beta"),
        ("encoder.feature_projection.projection.weight", "proj.w"), ("encoder.feature_projection.projection.bias", "proj.b"),
        ("encoder.transformer.pos_conv_embed.conv.bias", "pos.b"), ("encoder.transformer.layer_norm.weight", "enc.g"),
        ("encoder.transformer.layer_norm.bias", "enc.beta")] {
        let (s, v) = get(a)?;
        ts.push((b.into(), s, v));
    }
    let (sp, _) = get("encoder.feature_projection.projection.weight")?;
    let d = sp[0] as u32;
    let (_, g) = get("encoder.transformer.pos_conv_embed.conv.weight_g")?;
    let (sv, v) = get("encoder.transformer.pos_conv_embed.conv.weight_v")?;
    ts.push(fold_pos(&sv, &g, &v, d)?);
    let mut i = 0;
    while sd.contains_key(&format!("encoder.transformer.layers.{i}.layer_norm.weight")) {
        for (a, b) in layer_names(i) {
            let a = a.replace("wav2vec2.encoder.layers.", "encoder.transformer.layers.");
            let (s, v) = get(&a)?;
            ts.push((b, s, v));
        }
        i += 1;
    }
    if i == 0 { return Err(Error::Blob("checkpoint has no encoder layers".into())); }
    let (sw, w) = get("aux.weight")?;
    let (_, bias) = get("aux.bias")?;
    let (rows, cols) = (sw[0] as usize, sw[1] as usize);
    let keep: Vec<usize> = (0..rows).filter(|r| ![1, 2, 3].contains(r)).collect();
    ts.push(("lm.w".into(), vec![keep.len() as u64, cols as u64], keep.iter().flat_map(|&r| w[r * cols..(r + 1) * cols].iter().copied()).collect()));
    ts.push(("lm.b".into(), vec![keep.len() as u64], keep.iter().map(|&r| bias[r]).collect()));
    ts.push(("post_ln".into(), vec![1], vec![1.0]));
    finish_pack(ts, out)
}

/// The positional conv's weight norm folded as torch folds it (see `pack`).
fn fold_pos(sv: &[u64], g: &[f32], v: &[f32], d: u32) -> Result<(String, Vec<u64>, Vec<f32>), Error> {
    let (co, ci, k) = (sv[0] as usize, sv[1] as usize, sv[2] as usize);
    if (co, ci, k) != (d as usize, (d / POS_G) as usize, POS_K as usize) || g.len() != k { return Err(Error::Blob(format!("pos conv shape {sv:?}"))); }
    // the production model's effective weight is torch's f32 fold: the norm per tap accumulated
    // sequentially in f32 over (out, in) in memory order (MEASURED bit-equal to torch 2.8's
    // norm_except_dim), then w = v * (g / norm) in f32. An exact (f64) fold differs from it by 1e-5
    // relative per tap, which T1 saw as a 10x error at the positional conv.
    let mut norm = vec![0f32; k];
    for o in 0..co { for i in 0..ci { for t in 0..k { let x = v[(o * ci + i) * k + t]; norm[t] += x * x; } } }
    let scale: Vec<f32> = (0..k).map(|t| g[t] / norm[t].sqrt()).collect();
    let w: Vec<f32> = (0..co * ci * k).map(|idx| v[idx] * scale[idx % k]).collect();
    Ok(("pos.w".into(), vec![co as u64, (ci * k) as u64], w))
}

fn finish_pack(mut ts: Vec<(String, Vec<u64>, Vec<f32>)>, out: &Path) -> Result<Vec<blob::Entry>, Error> {
    // the split plan's low halves: lo = f16((w - f16(w)) * 2^11), exact in f16 by construction
    let lows: Vec<(String, Vec<u64>, Vec<f32>)> = ts.iter().filter(|(n, s, _)| n.ends_with(".w") && s.len() == 2)
        .map(|(n, s, v)| (format!("{n}l"), s.clone(), blob::split_f16(v).1)).collect();
    ts.extend(lows);
    blob::write(out, &ts, |name, shape| Some(if (name.ends_with(".w") || name.ends_with(".wl")) && shape.len() == 2 { Format::F16Rows } else { Format::F32 }))
}

/// The checkpoint's weights in device memory (GTT), shared by every bucket's program.
pub struct Weights { bufs: BTreeMap<String, Buffer>, pub address: [u8; 32], pub precision: Precision, pub arch: Arch }

impl Weights {
    /// Upload what the plan reads (the F16Store plan leaves the low halves on disk).
    pub fn load(dev: &mut Device, b: &Blob, precision: Precision) -> Result<Weights, Error> {
        let arch = arch_of(b)?;
        if !arch.norm_first && precision != Precision::F32Split { return Err(Error::Blob("a post-LN checkpoint runs on the split plan only".into())); }
        let mut bufs = BTreeMap::new();
        for name in b.entries.keys() {
            if precision == Precision::F16Store && name.ends_with(".wl") { continue; }
            bufs.insert(name.clone(), b.upload(dev, name, Residence::Gtt)?);
        }
        let w = Weights { bufs, address: b.index_hash, precision, arch };
        if precision == Precision::F32Split && !w.has_split() { return Err(Error::Blob("blob lacks the weight low halves: repack".into())); }
        Ok(w)
    }
    pub fn has_split(&self) -> bool { self.bufs.contains_key("lm.wl") }
    fn has(&self, name: &str) -> bool { self.bufs.contains_key(name) }
    fn t(&self, b: &mut Builder, name: &str) -> Result<T, Error> {
        let buf = self.bufs.get(name).ok_or_else(|| Error::Blob(format!("weights lack {name}")))?;
        Ok(b.external(name, Kind::Weight, Device::handle(buf)))
    }
    pub fn bytes(&self) -> u64 { self.bufs.values().map(|b| b.bytes).sum() }
    pub fn free(self, dev: &mut Device) { for (_, b) in self.bufs { dev.free(b); } }
}

/// The architecture a blob holds: widths from its shapes, layers by count, the extractor by its
/// LayerNorms, the layer order by the `post_ln` marker.
pub fn arch_of(b: &Blob) -> Result<Arch, Error> {
    let shape = |n: &str| b.entries.get(n).map(|e| e.shape.clone()).ok_or_else(|| Error::Blob(format!("blob lacks {n}")));
    let d = shape("proj.w")?[0] as u32;
    let vocab = shape("lm.w")?[0] as u32;
    let ff = shape("L0.fc1.w")?[0] as u32;
    let layers = (0..).take_while(|i| b.entries.contains_key(&format!("L{i}.ln.g"))).count();
    if d % 64 != 0 || d % POS_G != 0 { return Err(Error::Blob(format!("width {d}"))); }
    Ok(Arch { d, heads: d / 64, ff, layers, vocab, norm_first: !b.entries.contains_key("post_ln"), group_norm: !b.entries.contains_key("c1.g") })
}

// -------------------------------------------------------------------------------------------- program

/// A tensor read back for T1 (built with `taps`): rows of `cols`, `f16` or f32.
#[derive(Clone, Debug)]
pub struct Tap { pub name: String, pub t: T, pub rows_per_batch: u32, pub cols: u32, pub f16: bool }

pub struct W2vProgram {
    pub prog: Program,
    pub bucket: Bucket,
    pub samples: u32,
    wave: T,
    lens: T,
    /// group-norm extractor: each slot's L0 frames (K4 MODE 3 normalises over them)
    lens0: Option<T>,
    em: T,
    pub vocab: u32,
    pub taps: Vec<Tap>,
}

/// The precision plan (its name enters `Backend`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Precision {
    /// f16 weights and f16 storage between ops (f32 math, f32 residual stream, LN inputs, logits).
    F16Store,
    /// f32 activations everywhere; weights as packed hi/lo f16 pairs; every GEMM on the matrix units
    /// as hi*hi + (hi*lo + lo*hi) * 2^-11 (K1 A_SPLIT + B_SPLIT): an f32-grade forward.
    F32Split,
}
impl Precision {
    pub fn name(self) -> &'static str { match self { Precision::F16Store => "w2v2-f16store-f32math-v1", Precision::F32Split => "w2v2-f32split-v1" } }
}

/// The GEMM contract: f16 storage, or (the split plan) f32 A and weights as hi/lo f16 pairs on the
/// matrix units with an f32 C. The device's schedule picks the kernel and tile.
fn k1(pr: Precision, act: u32, bias: bool, res: bool, out32: bool) -> ops::Gemm {
    let sp = pr == Precision::F32Split;
    ops::Gemm { act, bias, res, out_f32: out32 || sp, res_f32: true, a_split: sp, b_split: sp, ..Default::default() }
}
const ACT_NONE: u32 = 0;
const ACT_GELU: u32 = 1;

fn gp(m: u32, n: u32, k: u32, lda: u32, ldb: u32, ldc: u32, ldr: u32) -> GemmFmaPush {
    GemmFmaPush { M: m, N: n, K: k, lda, ldb, ldc, ldr, sa: 0, sb: 0, sc: 0, sr: 0, alpha: 1.0 }
}

fn ln(b: &mut Builder, label: &str, rows: u32, w: u32, x: T, y: T, g: T, bt: T, in32: bool, out32: bool) -> Result<(), Error> {
    ops::norm(b, label, NormContract { MODE: 0, IN_F32: in32, OUT_F32: out32 }, NormPush { rows, W: w, ldi: w, ldo: w, gridx: 0, eps: EPS, rpb: 0, rbase: 0 }, x, y, Some(g), Some(bt))
}

fn gelu(b: &mut Builder, label: &str, n: u32, x: T, y: T, out32: bool) -> Result<(), Error> {
    ops::eltwise(b, label, EltwiseContract { OP: 6, IN_F32: true, OUT_F32: out32 }, EltwisePush { n, rows: 0, cols: 0, is0: 0, is1: 0, os0: 0, os1: 0 }, x, None, y)
}

struct Ctx<'a> { b: Builder, w: &'a Weights, pr: Precision }
impl Ctx<'_> {
    fn wt(&mut self, name: &str) -> Result<T, Error> { self.w.t(&mut self.b, name) }
    /// A weight matrix and, in the split plan, its low halves.
    fn mat(&mut self, name: &str) -> Result<(T, Option<T>), Error> {
        let hi = self.wt(&format!("{name}.w"))?;
        let lo = if self.pr == Precision::F32Split { Some(self.wt(&format!("{name}.wl"))?) } else { None };
        Ok((hi, lo))
    }
    #[allow(clippy::too_many_arguments)]
    fn gemm(&mut self, label: &str, wname: &str, act: u32, out32: bool, p: GemmFmaPush, a: T, c: T, res: Option<T>, off: Offs) -> Result<(), Error> {
        let (w, wl) = self.mat(wname)?;
        // the fairseq base extractor's convs have no bias
        let bias = if self.w.has(&format!("{wname}.b")) { Some(self.wt(&format!("{wname}.b"))?) } else { None };
        let k = k1(self.pr, act, bias.is_some(), res.is_some(), out32);
        ops::gemm_split(&mut self.b, label, k, p, 1, a, w, wl, c, bias, res, off)
    }
}

pub fn build(dev: &mut Device, w: &Weights, bucket: Bucket, taps: bool) -> Result<W2vProgram, Error> { build_with(dev, w, bucket, taps, w.precision) }

pub fn build_with(dev: &mut Device, w: &Weights, bucket: Bucket, taps: bool, pr: Precision) -> Result<W2vProgram, Error> {
    if pr == Precision::F32Split && !w.has_split() { return Err(Error::Blob("the split plan needs a blob packed with weight low halves".into())); }
    let f32p = pr == Precision::F32Split;
    let a = w.arch;
    if !a.norm_first && !f32p { return Err(Error::Plan("a post-LN checkpoint runs on the split plan only".into())); }
    let (dm, heads, ff, vocab) = (a.d, a.heads, a.ff, a.vocab);
    let (bsz, tf) = (bucket.rows, bucket.len);
    let samples = bucket_samples(tf);
    let lf = layer_frames(samples);
    if lf[6] != tf { return Err(Error::Plan(format!("bucket {tf}: frame chain gives {}", lf[6]))); }
    let mut cx = Ctx { b: Builder::for_device(dev), w, pr };
    let mut tap_list = Vec::new();
    // activation storage: f16 where the F16Store plan stores f16, else f32
    let mut act = |b: &mut Builder, name: &str, rows_pb: u32, cols: u32, f16: bool, tap: bool| -> T {
        let f16 = f16 && !f32p;
        let bytes = (bsz * rows_pb * cols) as u64 * if f16 { 2 } else { 4 };
        if taps && tap {
            let t = b.tensor(name, Kind::Output, bytes);
            tap_list.push(Tap { name: name.into(), t, rows_per_batch: rows_pb, cols, f16 });
            t
        } else { b.tensor(name, Kind::Intermediate, bytes) }
    };
    let wave = cx.b.tensor("wave", Kind::Input, (bsz * samples) as u64 * 4);
    let lens = cx.b.tensor("lens", Kind::Input, bsz as u64 * 4);
    let lens0 = if a.group_norm { Some(cx.b.tensor("lens0", Kind::Input, bsz as u64 * 4)) } else { None };
    let bt0 = bsz * lf[0];
    let x0 = act(&mut cx.b, "c0.x", lf[0], C, false, false);
    let mut g = 0;
    if let Some(l0) = lens0 {
        // L0 as a direct f32 conv written channel-major per slot ([B, C, T0]), K4 MODE 3 over each
        // slot's own frames (+0.0 beyond), GELU, then a 2-D copy per slot to time-major rows
        let t0 = lf[0];
        let xc = act(&mut cx.b, "c0.xc", t0, C, false, false);
        let cw = cx.wt("c0.wf")?;
        ops::conv1d(&mut cx.b, "c0", Conv1dContract { MODE: 0, ACT: 0, HAS_BIAS: false, HAS_RES: false, RES_FIRST: false, IN_F32: true, OUT_F32: true, CO_FAST: false, W_F32: true },
            Conv1dPush { B: bsz, Cin: 1, T: samples, Cout: C, Tout: t0, KS: 10, S: 5, P: 0, DIL: 1, G: 1, i_sc: samples, i_st: 1, i_sb: samples, o_sc: t0, o_st: 1, o_sb: C * t0, alpha: 1.0 },
            wave, Some(cw), xc, None, None)?;
        let yc = act(&mut cx.b, "c0.gn", t0, C, false, false);
        let (lg, lb) = (cx.wt("c0.g")?, cx.wt("c0.beta")?);
        ops::norm_masked(&mut cx.b, "c0.norm", NormContract { MODE: 3, IN_F32: true, OUT_F32: true },
            NormPush { rows: bsz * C, W: t0, ldi: t0, ldo: t0, gridx: 0, eps: EPS, rpb: C, rbase: 0 }, xc, yc, lg, lb, l0)?;
        let gc = act(&mut cx.b, "c0.gelu", t0, C, false, false);
        gelu(&mut cx.b, "c0.gelu", bsz * t0 * C, yc, gc, true)?;
        g = act(&mut cx.b, "conv0", t0, C, false, true);
        for s in 0..bsz {
            let off = (s * C * t0) as u64 * 4;
            ops::eltwise_at(&mut cx.b, &format!("c0.t{s}"), EltwiseContract { OP: 30, IN_F32: true, OUT_F32: true },
                EltwisePush { n: 0, rows: t0, cols: C, is0: 1, is1: t0, os0: C, os1: 1 }, gc, off, g, off)?;
        }
    } else if f32p {
        // extractor L0 as im2col (f32, K = 10) + split GEMM
        let col = act(&mut cx.b, "c0.col", lf[0], 10, false, false);
        ops::conv1d(&mut cx.b, "c0.im2col", Conv1dContract { MODE: 1, ACT: 0, HAS_BIAS: false, HAS_RES: false, RES_FIRST: false, IN_F32: true, OUT_F32: true, CO_FAST: false, W_F32: false },
            Conv1dPush { B: bsz, Cin: 1, T: samples, Cout: C, Tout: lf[0], KS: 10, S: 5, P: 0, DIL: 1, G: 1, i_sc: samples, i_st: 1, i_sb: samples, o_sc: 0, o_st: 0, o_sb: 0, alpha: 1.0 },
            wave, None, col, None, None)?;
        cx.gemm("c0.gemm", "c0", ACT_NONE, true, gp(bt0, C, 10, 10, 10, C, C), col, x0, None, Offs::default())?;
    } else {
        // extractor L0: direct conv on the f32 waveform, written channel-major ([C, B * T0]: consecutive
        // threads write consecutive frames; time-major output made every store a 2 KiB stride and
        // MEASURED 25 ms at 128 frames), then an exact 2-D copy to time-major rows
        let x0c = act(&mut cx.b, "c0.xc", lf[0], C, false, false);
        let (cw, cb) = (cx.wt("c0.w")?, cx.wt("c0.b")?);
        ops::conv1d(&mut cx.b, "c0", Conv1dContract { MODE: 0, ACT: 0, HAS_BIAS: true, HAS_RES: false, RES_FIRST: false, IN_F32: true, OUT_F32: true, CO_FAST: false, W_F32: false },
            Conv1dPush { B: bsz, Cin: 1, T: samples, Cout: C, Tout: lf[0], KS: 10, S: 5, P: 0, DIL: 1, G: 1, i_sc: samples, i_st: 1, i_sb: samples, o_sc: bt0, o_st: 1, o_sb: lf[0], alpha: 1.0 },
            wave, Some(cw), x0c, Some(cb), None)?;
        ops::eltwise(&mut cx.b, "c0.t", EltwiseContract { OP: 30, IN_F32: true, OUT_F32: true }, EltwisePush { n: 0, rows: bt0, cols: C, is0: 1, is1: bt0, os0: C, os1: 1 }, x0c, None, x0)?;
    }
    let mut x = x0;
    for l in 0..7 {
        let rows = bsz * lf[l];
        if a.group_norm && l == 0 { continue; }
        if l > 0 {
            let (ks, s) = CONV[l];
            let col = act(&mut cx.b, &format!("c{l}.col"), lf[l], C * ks, true, false);
            ops::conv1d(&mut cx.b, &format!("c{l}.im2col"), Conv1dContract { MODE: 1, ACT: 0, HAS_BIAS: false, HAS_RES: false, RES_FIRST: false, IN_F32: f32p, OUT_F32: f32p, CO_FAST: false, W_F32: false },
                Conv1dPush { B: bsz, Cin: C, T: lf[l - 1], Cout: C, Tout: lf[l], KS: ks, S: s, P: 0, DIL: 1, G: 1, i_sc: 1, i_st: C, i_sb: lf[l - 1] * C, o_sc: 0, o_st: 0, o_sb: 0, alpha: 1.0 },
                g, None, col, None, None)?;
            x = act(&mut cx.b, &format!("c{l}.x"), lf[l], C, false, false);
            cx.gemm(&format!("c{l}.gemm"), &format!("c{l}"), ACT_NONE, true, gp(rows, C, C * ks, C * ks, C * ks, C, C), col, x, None, Offs::default())?;
        }
        let y = if a.group_norm { x } else {
            let y = act(&mut cx.b, &format!("c{l}.ln"), lf[l], C, false, false);
            let (lg, lb) = (cx.wt(&format!("c{l}.g"))?, cx.wt(&format!("c{l}.beta"))?);
            ln(&mut cx.b, &format!("c{l}.norm"), rows, C, x, y, lg, lb, true, true)?;
            y
        };
        g = act(&mut cx.b, &format!("conv{l}"), lf[l], C, true, true);
        gelu(&mut cx.b, &format!("c{l}.gelu"), rows * C, y, g, f32p)?;
    }
    let rows = bsz * tf;
    // feature projection
    let fy = act(&mut cx.b, "fp.ln", tf, C, true, false);
    let (fg, fb) = (cx.wt("fp.g")?, cx.wt("fp.beta")?);
    ln(&mut cx.b, "fp.norm", rows, C, g, fy, fg, fb, f32p, f32p)?;
    let h = act(&mut cx.b, "proj", tf, dm, false, true);
    cx.gemm("proj.gemm", "proj", ACT_NONE, true, gp(rows, dm, C, C, C, dm, dm), fy, h, None, Offs::default())?;
    // padded frames to exactly +0.0, then the positional conv per group with GELU and the residual
    let hm = act(&mut cx.b, "pos.in", tf, dm, false, false);
    ops::eltwise(&mut cx.b, "pos.mask", EltwiseContract { OP: 31, IN_F32: true, OUT_F32: true }, EltwisePush { n: 0, rows, cols: dm, is0: tf, is1: 0, os0: 0, os1: 0 }, h, Some(lens), hm)?;
    let mut hcur = act(&mut cx.b, "pos", tf, dm, false, true);
    let cg = dm / POS_G;
    for gi in 0..POS_G {
        let col = act(&mut cx.b, &format!("pos.col{gi}"), tf, cg * POS_K, true, false);
        ops::conv1d_at(&mut cx.b, &format!("pos.im2col{gi}"), Conv1dContract { MODE: 1, ACT: 0, HAS_BIAS: false, HAS_RES: false, RES_FIRST: false, IN_F32: true, OUT_F32: f32p, CO_FAST: false, W_F32: false },
            Conv1dPush { B: bsz, Cin: cg, T: tf, Cout: cg, Tout: tf, KS: POS_K, S: 1, P: (POS_K / 2) as i32, DIL: 1, G: 1, i_sc: 1, i_st: dm, i_sb: tf * dm, o_sc: 0, o_st: 0, o_sb: 0, alpha: 1.0 },
            hm, (gi * cg) as u64 * 4, None, col, None, None)?;
        let k = cg * POS_K;
        cx.gemm(&format!("pos.gemm{gi}"), "pos", ACT_GELU, true, gp(rows, cg, k, k, k, dm, dm), col, hcur, Some(h),
            Offs { a: 0, w: (gi * cg * k) as u64 * 2, c: (gi * cg) as u64 * 4, bias: (gi * cg) as u64 * 4, res: (gi * cg) as u64 * 4 })?;
    }
    // encoder layers
    let attn = AttnBidirContract { D: 64, OUT_F32: f32p, HAS_KLEN: true, QKV_F32: f32p };
    let hd = dm / heads;
    if !a.norm_first {
        // post-LN (fairseq base): the encoder LayerNorm after the positional conv
        let hn = act(&mut cx.b, "enc.ln", tf, dm, false, true);
        let (eg, eb) = (cx.wt("enc.g")?, cx.wt("enc.beta")?);
        ln(&mut cx.b, "enc.ln", rows, dm, hcur, hn, eg, eb, true, true)?;
        hcur = hn;
    }
    for i in 0..a.layers {
        if !a.norm_first {
            let p = |s: &str| format!("L{i}.{s}");
            let mut qkv = [0; 3];
            for (j, n) in ["q", "k", "v"].iter().enumerate() {
                qkv[j] = act(&mut cx.b, &p(n), tf, dm, true, false);
                cx.gemm(&p(&format!("{n}.gemm")), &p(n), ACT_NONE, false, gp(rows, dm, dm, dm, dm, dm, dm), hcur, qkv[j], None, Offs::default())?;
            }
            let ao = act(&mut cx.b, &p("attn"), tf, dm, true, false);
            let (q_st, q_sh, q_sb) = (dm, hd, tf * dm);
            ops::attn_bidir(&mut cx.b, &p("attn"), attn, AttnBidirPush { Tq: tf, Tk: tf, q_st, q_sh, q_sb, k_st: q_st, k_sh: q_sh, k_sb: q_sb, v_st: q_st, v_sh: q_sh, v_sb: q_sb, o_st: q_st, o_sh: q_sh, o_sb: q_sb, scale: 0.125 },
                bsz, heads, qkv[0], qkv[1], qkv[2], ao, Some(lens))?;
            let hmid = act(&mut cx.b, &p("hmid"), tf, dm, false, false);
            cx.gemm(&p("o.gemm"), &p("o"), ACT_NONE, true, gp(rows, dm, dm, dm, dm, dm, dm), ao, hmid, Some(hcur), Offs::default())?;
            let x1 = act(&mut cx.b, &p("x1"), tf, dm, false, false);
            let (g1, b1) = (cx.wt(&p("ln.g"))?, cx.wt(&p("ln.beta"))?);
            ln(&mut cx.b, &p("ln"), rows, dm, hmid, x1, g1, b1, true, true)?;
            let f1 = act(&mut cx.b, &p("fc1"), tf, ff, true, false);
            cx.gemm(&p("fc1.gemm"), &p("fc1"), ACT_GELU, false, gp(rows, ff, dm, dm, dm, ff, ff), x1, f1, None, Offs::default())?;
            let h2 = act(&mut cx.b, &p("h2"), tf, dm, false, false);
            cx.gemm(&p("fc2.gemm"), &p("fc2"), ACT_NONE, true, gp(rows, dm, ff, ff, ff, dm, dm), f1, h2, Some(x1), Offs::default())?;
            let hout = act(&mut cx.b, &format!("layer{i}"), tf, dm, false, true);
            let (g2, b2) = (cx.wt(&p("fln.g"))?, cx.wt(&p("fln.beta"))?);
            ln(&mut cx.b, &p("fln"), rows, dm, h2, hout, g2, b2, true, true)?;
            hcur = hout;
            continue;
        }
        let p = |s: &str| format!("L{i}.{s}");
        let xa = act(&mut cx.b, &p("xa"), tf, dm, true, false);
        let (g1, b1) = (cx.wt(&p("ln.g"))?, cx.wt(&p("ln.beta"))?);
        ln(&mut cx.b, &p("ln"), rows, dm, hcur, xa, g1, b1, true, f32p)?;
        let mut qkv = [0; 3];
        for (j, n) in ["q", "k", "v"].iter().enumerate() {
            qkv[j] = act(&mut cx.b, &p(n), tf, dm, true, false);
            cx.gemm(&p(&format!("{n}.gemm")), &p(n), ACT_NONE, false, gp(rows, dm, dm, dm, dm, dm, dm), xa, qkv[j], None, Offs::default())?;
        }
        let ao = act(&mut cx.b, &p("attn"), tf, dm, true, false);
        let (q_st, q_sh, q_sb) = (dm, hd, tf * dm);
        ops::attn_bidir(&mut cx.b, &p("attn"), attn, AttnBidirPush { Tq: tf, Tk: tf, q_st, q_sh, q_sb, k_st: q_st, k_sh: q_sh, k_sb: q_sb, v_st: q_st, v_sh: q_sh, v_sb: q_sb, o_st: q_st, o_sh: q_sh, o_sb: q_sb, scale: 0.125 },
            bsz, heads, qkv[0], qkv[1], qkv[2], ao, Some(lens))?;
        let hmid = act(&mut cx.b, &p("hmid"), tf, dm, false, false);
        cx.gemm(&p("o.gemm"), &p("o"), ACT_NONE, true, gp(rows, dm, dm, dm, dm, dm, dm), ao, hmid, Some(hcur), Offs::default())?;
        let xf = act(&mut cx.b, &p("xf"), tf, dm, true, false);
        let (g2, b2) = (cx.wt(&p("fln.g"))?, cx.wt(&p("fln.beta"))?);
        ln(&mut cx.b, &p("fln"), rows, dm, hmid, xf, g2, b2, true, f32p)?;
        let f1 = act(&mut cx.b, &p("fc1"), tf, ff, true, false);
        cx.gemm(&p("fc1.gemm"), &p("fc1"), ACT_GELU, false, gp(rows, ff, dm, dm, dm, ff, ff), xf, f1, None, Offs::default())?;
        let hout = act(&mut cx.b, &format!("layer{i}"), tf, dm, false, true);
        cx.gemm(&p("fc2.gemm"), &p("fc2"), ACT_NONE, true, gp(rows, dm, ff, ff, ff, dm, dm), f1, hout, Some(hmid), Offs::default())?;
        hcur = hout;
    }
    let fin = if a.norm_first {
        let fin = act(&mut cx.b, "final", tf, dm, true, true);
        let (eg, eb) = (cx.wt("enc.g")?, cx.wt("enc.beta")?);
        ln(&mut cx.b, "enc.ln", rows, dm, hcur, fin, eg, eb, true, f32p)?;
        fin
    } else { hcur };
    let logits = act(&mut cx.b, "logits", tf, vocab, false, true);
    cx.gemm("lm.gemm", "lm", ACT_NONE, true, gp(rows, vocab, dm, dm, dm, vocab, vocab), fin, logits, None, Offs::default())?;
    let mut b = cx.b;
    let sup = b.tensor("vocab.sup", Kind::Input, 4);
    let rowp = b.tensor("vocab.rowp", Kind::Input, rows as u64 * 16);
    let ids = b.tensor("vocab.ids", Kind::Intermediate, rows as u64 * 4);
    let lp = b.tensor("vocab.lp", Kind::Intermediate, rows as u64 * 4);
    let stat = b.tensor("vocab.stat", Kind::Intermediate, rows as u64 * 8);
    let em = b.tensor("emissions", Kind::Output, rows as u64 * vocab as u64 * 4);
    ops::vocab(&mut b, "logsoftmax", VocabContract { KMAX: 1, LOGIT_F32: true, WRITE_FULL: true, TS_RULE: false, BLANK_ROW: false },
        VocabPush { V: vocab, ld: vocab, off: 0, K: 1, nsup: 0, TS: vocab, blank0: 0, blank1: 0, use_blank: 0 }, rows, logits, sup, rowp, ids, lp, Some(em), stat)?;
    let prog = b.finish(dev)?;
    prog.write(dev, sup, 0, &[0u8; 4])?;
    prog.write(dev, rowp, 0, &vec![0u8; rows as usize * 16])?;
    Ok(W2vProgram { prog, bucket, samples, wave, lens, lens0, em, vocab, taps: tap_list })
}

impl W2vProgram {
    /// Write segments into slots (`slots[i]` = segment for slot i, or None for an empty slot), run,
    /// return each filled slot's emissions [frames x VOCAB].
    pub fn run(&self, dev: &mut Device, slots: &[Option<&[f32]>]) -> Result<(Vec<Option<Vec<f32>>>, RunStats), Error> {
        self.run_mut(dev, slots, None)
    }

    /// `run` with a mutation control for T4: the lengths of two slots written swapped.
    pub fn run_mut(&self, dev: &mut Device, slots: &[Option<&[f32]>], swap_lens: Option<(usize, usize)>) -> Result<(Vec<Option<Vec<f32>>>, RunStats), Error> {
        self.write_inputs(dev, slots, swap_lens)?;
        let st = self.prog.run(dev)?;
        let tf = self.bucket.len as u64;
        let mut out = Vec::with_capacity(slots.len());
        for (i, s) in slots.iter().enumerate() {
            match s {
                None => out.push(None),
                Some(s) => {
                    let f = frames(s.len() as u32) as u64;
                    let v = self.vocab as u64;
                    let bytes = self.prog.read(dev, self.em, i as u64 * tf * v * 4, f * v * 4)?;
                    out.push(Some(bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()));
                }
            }
        }
        Ok((out, st))
    }

    /// Write the waveform and lengths of `slots` (calibration runs on real inputs: op times depend on data).
    pub fn write_inputs(&self, dev: &mut Device, slots: &[Option<&[f32]>], swap_lens: Option<(usize, usize)>) -> Result<(), Error> {
        let bsz = self.bucket.rows as usize;
        if slots.len() != bsz { return Err(Error::Input(format!("{} slots for a batch of {bsz}", slots.len()))); }
        let mut wave = vec![0f32; bsz * self.samples as usize];
        let mut lens = vec![0u32; bsz];
        let mut lens0 = vec![0u32; bsz];
        for (i, s) in slots.iter().enumerate() {
            if let Some(s) = s {
                if s.len() > self.samples as usize { return Err(Error::Input(format!("segment of {} samples in a bucket of {}", s.len(), self.samples))); }
                let f = frames(s.len() as u32);
                if f == 0 { return Err(Error::Input(format!("segment of {} samples gives no frame", s.len()))); }
                wave[i * self.samples as usize..i * self.samples as usize + s.len()].copy_from_slice(s);
                lens[i] = f;
                lens0[i] = layer_frames(s.len() as u32)[0];
            }
        }
        if let Some((a, b)) = swap_lens { lens.swap(a, b); lens0.swap(a, b); }
        let wb: Vec<u8> = wave.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.prog.write(dev, self.wave, 0, &wb)?;
        if let Some(l0) = self.lens0 { self.prog.write(dev, l0, 0, &lens0.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?; }
        self.prog.write(dev, self.lens, 0, &lens.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
    }

    /// Calibrate on the worst case: every slot a full-length segment (attention's time grows with the
    /// key length; calibrating on empty slots MEASURED a packed 16 ms slice at 106 ms).
    pub fn calibrate(&mut self, dev: &mut Device, slice_ms: f64) -> Result<RunStats, Error> {
        let full = vec![0f32; self.samples as usize];
        let slots: Vec<Option<&[f32]>> = (0..self.bucket.rows).map(|_| Some(full.as_slice())).collect();
        self.write_inputs(dev, &slots, None)?;
        self.prog.calibrate(dev, slice_ms)
    }

    /// A tap's rows for slot `slot`, `rows` of them, as f32.
    pub fn tap(&self, dev: &mut Device, name: &str, slot: usize, rows: u32) -> Result<Vec<f32>, Error> {
        let t = self.taps.iter().find(|t| t.name == name).ok_or_else(|| Error::Input(format!("no tap {name}")))?;
        let e = if t.f16 { 2 } else { 4 };
        let off = (slot as u64 * t.rows_per_batch as u64) * t.cols as u64 * e;
        let bytes = self.prog.read(dev, t.t, off, rows as u64 * t.cols as u64 * e)?;
        Ok(if t.f16 { bytes.chunks_exact(2).map(|c| crate::f16_val(u16::from_le_bytes([c[0], c[1]]))).collect() } else { bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() })
    }

    pub fn free(self, dev: &mut Device) { self.prog.free(dev); }
}

// ------------------------------------------------------------------------------------------------ engine

/// Segments to emissions: weights resident, one calibrated program per bucket used (built on first use).
pub struct Wav2Vec2 {
    pub weights: Weights,
    progs: BTreeMap<Bucket, W2vProgram>,
    pub slice_ms: f64,
    /// GPU seconds of every run since creation (timestamps)
    pub gpu_s: f64,
}

impl Wav2Vec2 {
    pub fn new(weights: Weights, slice_ms: f64) -> Wav2Vec2 { Wav2Vec2 { weights, progs: BTreeMap::new(), slice_ms, gpu_s: 0.0 } }

    pub fn program(&mut self, dev: &mut Device, bucket: Bucket) -> Result<&W2vProgram, Error> {
        if !self.progs.contains_key(&bucket) {
            let mut p = build(dev, &self.weights, bucket, false)?;
            p.calibrate(dev, self.slice_ms)?;
            self.progs.insert(bucket, p);
        }
        Ok(&self.progs[&bucket])
    }

    /// The batches `emissions` runs: segments longest first, grouped by bucket length, at most `batch`
    /// per batch (and `MAX_ROWS` frames); each with its bucket and segment indices.
    pub fn schedule(lens: &[usize], batch: u32) -> Result<Vec<(Bucket, Vec<usize>)>, Error> {
        let mut order: Vec<usize> = (0..lens.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(lens[i]));
        let mut out = Vec::new();
        let mut i = 0;
        while i < order.len() {
            let n = lens[order[i]];
            let f = frames(n as u32);
            let tf = *BUCKET_FRAMES.iter().find(|&&b| b >= f && bucket_samples(b) as usize >= n)
                .ok_or_else(|| Error::Input(format!("segment of {n} samples exceeds the largest bucket")))?;
            let bmax = BUCKET_BATCH.iter().copied().filter(|&b| b <= batch.max(1) && b * tf <= MAX_ROWS).max().unwrap_or(1);
            let mut take = vec![order[i]];
            // a batch holds segments of the same bucket length only
            while take.len() < bmax as usize && i + take.len() < order.len() {
                let m = lens[order[i + take.len()]];
                let tf2 = BUCKET_FRAMES.iter().copied().find(|&b| b >= frames(m as u32) && bucket_samples(b) as usize >= m);
                if tf2 != Some(tf) { break; }
                take.push(order[i + take.len()]);
            }
            let bsz = BUCKET_BATCH.iter().copied().find(|&b| b as usize >= take.len()).unwrap_or(bmax);
            i += take.len();
            out.push((Bucket { rows: bsz, len: tf }, take));
        }
        Ok(out)
    }

    /// Build and calibrate every program `buckets` needs (the worker's warm-up).
    pub fn warm(&mut self, dev: &mut Device, buckets: &[Bucket]) -> Result<(), Error> {
        for b in buckets { self.program(dev, *b)?; }
        Ok(())
    }

    /// Emissions of each segment (log-probabilities [frames x VOCAB]), in the batches of `schedule`;
    /// the bits do not depend on the grouping (T4).
    pub fn emissions(&mut self, dev: &mut Device, segs: &[&[f32]], batch: u32) -> Result<Vec<Vec<f32>>, Error> {
        let lens: Vec<usize> = segs.iter().map(|s| s.len()).collect();
        let mut out: Vec<Option<Vec<f32>>> = vec![None; segs.len()];
        for (bucket, take) in Self::schedule(&lens, batch)? {
            let p = self.program(dev, bucket)?;
            let mut slots: Vec<Option<&[f32]>> = take.iter().map(|&j| Some(segs[j])).collect();
            slots.resize(bucket.rows as usize, None);
            let (r, st) = p.run(dev, &slots)?;
            self.gpu_s += st.gpu_s;
            for (k, &j) in take.iter().enumerate() { out[j] = r[k].clone(); }
        }
        Ok(out.into_iter().map(|x| x.unwrap()).collect())
    }

    /// The identity of every result: weights, precision plan, and every pipeline of the programs built.
    pub fn backend(&self, dev: &Device) -> Backend {
        let pipes: Vec<&Pipeline> = self.progs.values().flat_map(|p| p.prog.pipelines()).collect();
        Backend::derive(&self.weights.address, self.weights.precision.name(), "whisperx-3.7.4-align", &pipes, dev.facts())
    }

    pub fn free(self, dev: &mut Device) {
        for (_, p) in self.progs { p.free(dev); }
        self.weights.free(dev);
    }
}
