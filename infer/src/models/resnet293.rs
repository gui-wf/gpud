//! WeSpeaker resnet293-LM speaker embeddings (the ONNX `voxceleb_resnet293_LM.onnx` that the lab's
//! scripts/08_speaker_id.py runs under onnxruntime): window samples -> 80-bin Kaldi fbank with CMN
//! (host, f64) -> ResNet293 on the GPU -> 256-d embedding (raw, and L2-normalised by K12).
//!
//! Program (one per bucket: B windows x Tb frames), activations channels-last [B, H = time, W = freq, C]
//! in f16 with f32 arithmetic:
//! - stem: K7 im2col (3x3, Cin 1) + K1 (bias, ReLU), 1 -> 32 channels;
//! - 97 bottleneck blocks in 4 layers (10, 20, 64, 3 blocks; planes 32, 64, 128, 256; expansion 4;
//!   stride 2 on the first block of layers 2-4, on its 3x3 conv and its 1x1 shortcut): conv1 1x1 = K1
//!   (bias, ReLU); conv2 3x3 = K7 im2col + K1 (bias, ReLU); shortcut 1x1 = K1 (stride 2: K7 im2col 1x1
//!   gather first); conv3 1x1 = K1 with bias, residual add and ReLU fused (relu(conv + shortcut));
//!   BatchNorm is already folded into the ONNX conv weights (taken as they are);
//! - K12 STATSLEN: per (frequency row, channel) mean and unbiased std (+1e-7) over the slot's valid
//!   frames; the embedding GEMM's columns are permuted at pack time to the pool's output order;
//! - K1 seg_1 (bias minus the LM `mean_vec`, folded at pack time in f64), f32 out; K12 L2.
//!
//! Invariance: a slot's valid length (frames) is an input; every 3x3/strided im2col reads time rows at
//! or past the slot's valid height ceil(len / 2^stage) as +0.0, which is exactly what the unpadded conv
//! sees from its zero padding, and the pool reads only valid rows. Rows past the valid height hold
//! values that never reach a valid row (1x1 convs and the epilogues are row-local). So a window's
//! embedding does not depend on its bucket, slot or neighbours (T4).

use crate::blob::{self, Blob, Format};
use crate::ops::{self, GemmKernel};
use crate::plan::{Bucket, Builder, Kind, Program, RunStats, T};
use crate::vk::*;
use crate::{Backend, Error};
use std::collections::BTreeMap;
use std::path::Path;

pub const SR: u32 = 16000;
pub const MELS: u32 = 80;
pub const EMB: u32 = 256;
pub const BLOCKS: [usize; 4] = [10, 20, 64, 3];
pub const PLANES: [u32; 4] = [32, 64, 128, 256];
pub const STRIDES: [u32; 4] = [1, 2, 2, 2];
pub const EXP: u32 = 4;
pub const STEM: u32 = 32;
pub const POOL_DIM: u32 = 2 * PLANES[3] * EXP * (MELS / 8);
pub const STD_EPS: f32 = 1e-7;
/// Frame buckets (multiples of 8, so every stride-2 stage halves exactly). 798 frames = an 8 s window
/// (08's WINDOW_MAX_S); the longer ones take whole transcript segments (08's fallback regions).
pub const BUCKET_FRAMES: [u32; 14] = [96, 200, 296, 400, 504, 600, 704, 800, 1200, 1600, 2000, 2400, 2800, 3200];
pub const BUCKET_BATCH: [u32; 3] = [1, 2, 4];
/// Batches only where they hold at most this many frames (rows of the first layer: B * Tb * 80).
pub const MAX_BATCH_FRAMES: u32 = 800;
/// Slice target in ms of GPU time per submission (see the wav2vec2 note: other contexts preempt ours
/// on the shared GPU and the timestamps include their time).
pub const SLICE_MS: f64 = 4.0;

/// Kaldi frames of `n` samples (25 ms window, 10 ms shift, snip_edges).
pub fn frames(n: usize) -> u32 { if n < 400 { 0 } else { (1 + (n - 400) / 160) as u32 } }

pub fn buckets() -> Vec<Bucket> {
    let mut v = Vec::new();
    for &b in &BUCKET_BATCH { for &f in &BUCKET_FRAMES { if b == 1 || b * f <= MAX_BATCH_FRAMES { v.push(Bucket { rows: b, len: f }); } } }
    v
}

// ---------------------------------------------------------------------------------------------- fbank

/// The Kaldi fbank torchaudio.compliance.kaldi.fbank computes with 08's options (80 mel bins, 25/10 ms,
/// dither 0, hamming, preemphasis 0.97, DC removal, power spectrum, 512-point FFT, low 20 Hz, high
/// Nyquist, log floor f32 eps) on samples * 32768, then CMN (column mean over frames subtracted). In f64
/// (torch runs f32); returned as f32 [frames x 80].
pub fn fbank_cmn(samples: &[f32]) -> Vec<f32> {
    let nf = frames(samples.len()) as usize;
    if nf == 0 { return Vec::new(); }
    let (l, nfft) = (400usize, 512usize);
    let win: Vec<f64> = (0..l).map(|i| 0.54 - 0.46 * (2.0 * std::f64::consts::PI * i as f64 / (l - 1) as f64).cos()).collect();
    let banks = mel_banks();
    let tw = twiddles(nfft);
    let mut out = vec![0f64; nf * MELS as usize];
    let mut fr = vec![0f64; nfft];
    let mut pw = vec![0f64; nfft / 2 + 1];
    for f in 0..nf {
        let s = &samples[f * 160..f * 160 + l];
        let mean = s.iter().map(|x| *x as f64 * 32768.0).sum::<f64>() / l as f64;
        let x: Vec<f64> = s.iter().map(|v| *v as f64 * 32768.0 - mean).collect();
        for i in 0..l { fr[i] = (x[i] - 0.97 * x[if i == 0 { 0 } else { i - 1 }]) * win[i]; }
        for v in fr[l..].iter_mut() { *v = 0.0; }
        let (re, im) = fft(&fr, &tw);
        for (k, p) in pw.iter_mut().enumerate() { *p = re[k] * re[k] + im[k] * im[k]; }
        for m in 0..MELS as usize {
            let e: f64 = banks[m].iter().map(|(k, w)| w * pw[*k]).sum();
            out[f * MELS as usize + m] = e.max(f32::EPSILON as f64).ln();
        }
    }
    for m in 0..MELS as usize {
        let mean = (0..nf).map(|f| out[f * MELS as usize + m]).sum::<f64>() / nf as f64;
        for f in 0..nf { out[f * MELS as usize + m] -= mean; }
    }
    out.into_iter().map(|v| v as f32).collect()
}

fn twiddles(n: usize) -> Vec<(f64, f64)> {
    (0..n / 2).map(|j| { let a = -2.0 * std::f64::consts::PI * j as f64 / n as f64; (a.cos(), a.sin()) }).collect()
}

/// Radix-2 FFT of a real sequence (n a power of two), f64.
fn fft(x: &[f64], tw: &[(f64, f64)]) -> (Vec<f64>, Vec<f64>) {
    let n = x.len();
    let bits = n.trailing_zeros();
    let mut re: Vec<f64> = (0..n).map(|i| x[i.reverse_bits() >> (usize::BITS - bits)]).collect();
    let mut im = vec![0f64; n];
    let mut len = 2;
    while len <= n {
        let step = n / len;
        for s in (0..n).step_by(len) {
            for k in 0..len / 2 {
                let (wr, wi) = tw[k * step];
                let (a, b) = (s + k, s + k + len / 2);
                let (tr, ti) = (re[b] * wr - im[b] * wi, re[b] * wi + im[b] * wr);
                re[b] = re[a] - tr; im[b] = im[a] - ti;
                re[a] += tr; im[a] += ti;
            }
        }
        len <<= 1;
    }
    (re, im)
}

/// Kaldi mel banks (torchaudio get_mel_banks, no VTLN): nonzero (fft bin, weight) per mel bin.
fn mel_banks() -> Vec<Vec<(usize, f64)>> {
    let mel = |f: f64| 1127.0 * (1.0 + f / 700.0).ln();
    let (lo, hi) = (mel(20.0), mel(SR as f64 / 2.0));
    let delta = (hi - lo) / (MELS as f64 + 1.0);
    let bw = SR as f64 / 512.0;
    (0..MELS as usize).map(|m| {
        let (left, center, right) = (lo + m as f64 * delta, lo + (m as f64 + 1.0) * delta, lo + (m as f64 + 2.0) * delta);
        (0..256).filter_map(|k| {
            let z = mel(bw * k as f64);
            let w = ((z - left) / (center - left)).min((right - z) / (right - center));
            (w > 0.0).then_some((k, w))
        }).collect()
    }).collect()
}

// ------------------------------------------------------------------------------------------- packing

/// One conv of the plan, in ONNX node order.
#[derive(Clone, Debug)]
struct ConvDef { name: String, cin: u32, cout: u32, k: u32, stride: u32 }

fn plan_convs() -> Vec<ConvDef> {
    let mut v = vec![ConvDef { name: "stem".into(), cin: 1, cout: STEM, k: 3, stride: 1 }];
    let mut cin = STEM;
    for li in 0..4 {
        let p = PLANES[li];
        for bi in 0..BLOCKS[li] {
            let s = if bi == 0 { STRIDES[li] } else { 1 };
            let n = format!("l{li}b{bi}");
            v.push(ConvDef { name: format!("{n}.c1"), cin, cout: p, k: 1, stride: 1 });
            v.push(ConvDef { name: format!("{n}.c2"), cin: p, cout: p, k: 3, stride: s });
            v.push(ConvDef { name: format!("{n}.c3"), cin: p, cout: p * EXP, k: 1, stride: 1 });
            if bi == 0 { v.push(ConvDef { name: format!("{n}.sc"), cin, cout: p * EXP, k: 1, stride: s }); }
            cin = p * EXP;
        }
    }
    v
}

/// Pack the production ONNX into a weight blob. The graph is checked against this plan (every Conv's
/// shape, kernel, stride and padding in node order, the residual adds, the pooling constants and the
/// head); weights are taken bit for bit: conv kernels reordered to [Cout, time tap, freq tap, Cin] f16 rows,
/// biases f32; seg_1's columns permuted to the pool's (freq, mean|std, channel) order, its bias minus
/// mean_vec in f64.
pub fn pack(onnx_path: &Path, out: &Path) -> Result<Vec<blob::Entry>, Error> {
    let bytes = std::fs::read(onnx_path)?;
    let g = crate::onnx::read(&bytes)?;
    let convs: Vec<&crate::onnx::Node> = g.nodes.iter().filter(|n| n.op == "Conv").collect();
    let plan = plan_convs();
    if convs.len() != plan.len() { return Err(Error::Blob(format!("graph has {} convs, plan {}", convs.len(), plan.len()))); }
    let mut ts: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
    let mut out_of: BTreeMap<String, String> = BTreeMap::new(); // onnx output -> plan conv name
    for (n, d) in convs.iter().zip(&plan) {
        let w = g.init.get(&n.inputs[1]).ok_or_else(|| Error::Blob(format!("{}: weight not an initializer", d.name)))?;
        let b = g.init.get(n.inputs.get(2).ok_or_else(|| Error::Blob(format!("{}: no bias", d.name)))?).ok_or_else(|| Error::Blob(format!("{}: bias not an initializer", d.name)))?;
        let want = vec![d.cout as u64, d.cin as u64, d.k as u64, d.k as u64];
        let pad = (d.k / 2) as i64;
        let ok = w.dims == want && b.dims == vec![d.cout as u64]
            && n.ints.get("strides") == Some(&vec![d.stride as i64; 2])
            && n.ints.get("pads").cloned().unwrap_or(vec![0; 4]) == vec![pad; 4]
            && n.ints.get("group").cloned().unwrap_or(vec![1]) == vec![1]
            && n.ints.get("dilations").cloned().unwrap_or(vec![1, 1]) == vec![1, 1];
        if !ok { return Err(Error::Blob(format!("{}: graph conv {:?} {:?} differs from the plan {d:?}", d.name, w.dims, n.ints))); }
        let (co, ci, k) = (d.cout as usize, d.cin as usize, d.k as usize);
        let mut r = vec![0f32; co * ci * k * k];
        for o in 0..co { for i in 0..ci { for y in 0..k { for x in 0..k {
            // ONNX H is frequency and W time; the device map is [time, freq, C]: kernel rows are time
            r[((o * k + x) * k + y) * ci + i] = w.data[((o * ci + i) * k + y) * k + x];
        } } } }
        ts.push((format!("{}.w", d.name), vec![co as u64, (k * k * ci) as u64], r));
        ts.push((format!("{}.b", d.name), vec![co as u64], b.data.clone()));
        out_of.insert(n.outputs[0].clone(), d.name.clone());
    }
    // the residual adds: each block's Add takes its conv3 output and (first block) the shortcut conv
    let adds: Vec<&crate::onnx::Node> = g.nodes.iter().filter(|n| n.op == "Add" && n.inputs.iter().any(|i| out_of.get(i).is_some_and(|c| c.ends_with(".c3")))).collect();
    if adds.len() != BLOCKS.iter().sum::<usize>() { return Err(Error::Blob(format!("{} residual adds", adds.len()))); }
    for a in &adds {
        let c3 = a.inputs.iter().find_map(|i| out_of.get(i).filter(|c| c.ends_with(".c3"))).unwrap();
        let blk = c3.trim_end_matches(".c3");
        let other = a.inputs.iter().find(|i| out_of.get(*i) != Some(c3)).unwrap();
        let first = blk.ends_with("b0");
        if first != (out_of.get(other).map(|s| s.as_str()) == Some(&format!("{blk}.sc"))) { return Err(Error::Blob(format!("{blk}: residual input {other} not as planned"))); }
    }
    // pooling: the graph's scalar constants are the unbiased-variance 1.0 and the 1e-7 under the sqrt
    let consts: Vec<f32> = g.nodes.iter().filter(|n| n.op == "Constant").filter_map(|n| n.floats.get("value").copied()).collect();
    if !consts.contains(&1.0) || !consts.contains(&STD_EPS) { return Err(Error::Blob(format!("pool constants {consts:?}"))); }
    let gemm = g.nodes.iter().find(|n| n.op == "Gemm").ok_or_else(|| Error::Blob("no Gemm".into()))?;
    if gemm.ints.get("transB") != Some(&vec![1]) { return Err(Error::Blob("seg_1 Gemm not transB".into())); }
    let w = &g.init[&gemm.inputs[1]];
    let b = &g.init[&gemm.inputs[2]];
    let mv = g.init.get("mean_vec").ok_or_else(|| Error::Blob("no mean_vec".into()))?;
    let (c, fr) = ((PLANES[3] * EXP) as usize, (MELS / 8) as usize);
    if w.dims != vec![EMB as u64, POOL_DIM as u64] || mv.dims != vec![EMB as u64] { return Err(Error::Blob(format!("head {:?} {:?}", w.dims, mv.dims))); }
    let half = c * fr;
    let mut wp = vec![0f32; w.data.len()];
    for o in 0..EMB as usize { for f in 0..fr { for s in 0..2 { for ch in 0..c {
        wp[o * POOL_DIM as usize + f * 2 * c + s * c + ch] = w.data[o * POOL_DIM as usize + s * half + ch * fr + f];
    } } } }
    ts.push(("seg.w".into(), vec![EMB as u64, POOL_DIM as u64], wp));
    ts.push(("seg.b".into(), vec![EMB as u64], (0..EMB as usize).map(|i| (b.data[i] as f64 - mv.data[i] as f64) as f32).collect()));
    blob::write(out, &ts, |name, shape| Some(if name.ends_with(".w") && shape.len() == 2 { Format::F16Rows } else { Format::F32 }))
}

/// The pooling constants the plan assumes, read back from the graph (checked by the pack test).
pub fn graph_pool_constants(onnx_path: &Path) -> Result<Vec<f32>, Error> {
    let g = crate::onnx::read(&std::fs::read(onnx_path)?)?;
    Ok(g.nodes.iter().filter(|n| n.op == "Constant").filter_map(|n| n.floats.get("value").copied()).collect())
}

pub struct Weights { bufs: BTreeMap<String, Buffer>, pub address: [u8; 32] }

impl Weights {
    pub fn load(dev: &mut Device, b: &Blob) -> Result<Weights, Error> {
        let mut bufs = BTreeMap::new();
        for name in b.entries.keys() { bufs.insert(name.clone(), b.upload(dev, name, Residence::Gtt)?); }
        Ok(Weights { bufs, address: b.index_hash })
    }
    fn t(&self, b: &mut Builder, name: &str) -> Result<T, Error> {
        let buf = self.bufs.get(name).ok_or_else(|| Error::Blob(format!("weights lack {name}")))?;
        Ok(b.external(name, Kind::Weight, Device::handle(buf)))
    }
    pub fn bytes(&self) -> u64 { self.bufs.values().map(|b| b.bytes).sum() }
    pub fn free(self, dev: &mut Device) { for (_, b) in self.bufs { dev.free(b); } }
}

// -------------------------------------------------------------------------------------------- program

pub const PRECISION: &str = "resnet293-f16store-f32math-v1";

/// Kernel variants of the program, chosen by measurement (T8, `profile_ops`, `tile_sweep`); each
/// enters `Backend` through the pipelines it selects.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Variant {
    /// K1 EPI8 (16-byte residual loads and C stores in the epilogue)
    pub epi8: bool,
    /// K1 tile per GEMM shape from `tile_sweep` (else 2x2 tiles over 2x2 subgroups for every shape)
    pub tuned: bool,
    /// 3x3 and strided convs as K1 A_CONV implicit GEMMs (else K7 im2col + K1); Cin % 8 == 0 only.
    /// Off: MEASURED slower at the 8 s bucket (347 / 365 ms against 311 / 285 ms, interleaved), the
    /// staging decode costs more than the im2col pass it saves.
    pub implicit: bool,
}
impl Default for Variant { fn default() -> Self { Variant { epi8: true, tuned: true, implicit: false } } }

/// (WM, WN, SGM, SGN, KSTEPS) per (N, K, residual): the fastest of 12 candidates at the 8 s window's
/// shapes (MEASURED, tile_sweep, best of 5 round-robin, 2026-11-28; see the report's table).
fn tile(n: u32, k: u32, res: bool) -> Option<(u32, u32, u32, u32, u32)> {
    Some(match (n, k, res) {
        (32, 128, false) | (128, 1152, false) | (256, 2304, false) => (1, 2, 4, 1, 2),
        (32, 288, false) | (128, 32, true) | (64, 128, false) | (256, 512, false) | (256, 1024, false) => (1, 1, 4, 2, 2),
        (64, 256, false) | (128, 256, false) | (128, 512, false) => (2, 2, 4, 2, 2),
        (64, 576, false) => (2, 2, 4, 1, 2),
        (256, 64, true) => (2, 2, 2, 2, 2),
        (512, 128, true) => (4, 2, 2, 2, 1),
        (1024, 256, true) => (2, 1, 4, 2, 2),
        _ => return None,
    })
}

/// K1 blocked WMMA for one conv GEMM: the tuned tile, else 2x2 tiles (1x2 over 4x1 subgroups when
/// N <= 32), 2 k-steps per stage.
pub fn k1(v: Variant, n: u32, k: u32, act: u32, res: bool, out32: bool, a_conv: bool) -> GemmKernel {
    let (wm, wn, sgm, sgn, ks) = v.tuned.then(|| tile(n, k, res)).flatten().unwrap_or(if n <= 32 { (2, 2, 4, 1, 2) } else { (2, 2, 2, 2, 2) });
    GemmKernel::WmmaBlk(GemmWmmaBlkSpec { WG_X: 32 * sgm * sgn, SG: 32, WM: wm, WN: wn, SGM: sgm, SGN: sgn, ACT: act, HAS_BIAS: true, HAS_RES: res, RES_FIRST: true, OUT_F32: out32, RES_F32: false, KSTEPS: ks, A_SPLIT: false, B_SPLIT: false, DIRECT_C: false, EPI8: v.epi8 && !out32 && n % 8 == 0, A_CONV: a_conv })
}
const RELU: u32 = 3;

#[derive(Clone, Debug)]
pub struct Tap { pub name: String, pub t: T, pub h: u32, pub w: u32, pub c: u32 }

pub struct ResProgram {
    pub prog: Program,
    pub bucket: Bucket,
    feats: T,
    lens: T,
    emb: T,
    embn: T,
    pub taps: Vec<Tap>,
}

fn gp(m: u32, n: u32, k: u32) -> GemmFmaPush {
    GemmFmaPush { M: m, N: n, K: k, lda: k, ldb: k, ldc: n, ldr: n, alpha: 1.0, ..Default::default() }
}

struct Cx<'a> { b: Builder, w: &'a Weights, bsz: u32, lens: T, v: Variant }

impl Cx<'_> {
    fn act(&mut self, name: &str, h: u32, w: u32, c: u32) -> T { self.b.tensor(name, Kind::Intermediate, (self.bsz * h * w * c) as u64 * 2) }
    /// conv `name` over x [B, h, w, cin] (valid height shift `lsh`) -> [B, ho, wo, cout]
    #[allow(clippy::too_many_arguments)]
    fn conv(&mut self, name: &str, x: T, h: u32, w: u32, cin: u32, cout: u32, k: u32, s: u32, lsh: u32, act: u32, res: Option<T>, out: Option<T>) -> Result<(T, u32, u32), Error> {
        let (ho, wo) = ((h + 2 * (k / 2) - k) / s + 1, (w + 2 * (k / 2) - k) / s + 1);
        let o = match out { Some(o) => o, None => self.act(name, ho, wo, cout) };
        let (wt, bt) = (self.w.t(&mut self.b, &format!("{name}.w"))?, self.w.t(&mut self.b, &format!("{name}.b"))?);
        let p = gp(self.bsz * ho * wo, cout, k * k * cin);
        if k == 1 && s == 1 {
            ops::gemm(&mut self.b, name, k1(self.v, cout, k * k * cin, act, res.is_some(), false, false), p, 1, x, wt, o, Some(bt), res)?;
        } else if self.v.implicit && cin % 8 == 0 {
            let cv = ops::ConvA { bsz: self.bsz, h, w, cin, ho, wo, k, s, pad: k / 2, lsh, len: self.lens };
            ops::gemm_conv(&mut self.b, name, k1(self.v, cout, k * k * cin, act, res.is_some(), false, true), p, cv, x, wt, o, Some(bt), res)?;
        } else {
            let col = self.b.tensor(&format!("{name}.col"), Kind::Intermediate, (self.bsz * ho * wo * k * k * cin) as u64 * 2);
            let pc = Conv2dPush { B: self.bsz, Cin: cin, H: h, W: w, Cout: cout, Ho: ho, Wo: wo, KH: k, KW: k, SY: s, SX: s, PY: (k / 2) as i32, PX: (k / 2) as i32, G: 1, alpha: 1.0, lsh };
            ops::conv2d_im2col_nhwc(&mut self.b, &format!("{name}.im2col"), pc, x, col, self.lens)?;
            ops::gemm(&mut self.b, name, k1(self.v, cout, k * k * cin, act, res.is_some(), false, false), p, 1, col, wt, o, Some(bt), res)?;
        }
        Ok((o, ho, wo))
    }
}

/// Build the program of one bucket. `taps`: keep the stem and each layer's first and last block
/// outputs readable (T1); off, they live in the arena like every intermediate.
pub fn build(dev: &mut Device, w: &Weights, bucket: Bucket, taps: bool) -> Result<ResProgram, Error> { build_v(dev, w, bucket, taps, Variant::default()) }

pub fn build_v(dev: &mut Device, w: &Weights, bucket: Bucket, taps: bool, v: Variant) -> Result<ResProgram, Error> {
    let (bsz, tb) = (bucket.rows, bucket.len);
    if tb % 8 != 0 { return Err(Error::Plan(format!("bucket frames {tb} not a multiple of 8"))); }
    let mut b = Builder::new();
    let feats = b.tensor("feats", Kind::Input, (bsz * tb * MELS) as u64 * 2);
    let lens = b.tensor("lens", Kind::Input, bsz as u64 * 4);
    let mut cx = Cx { b, w, bsz, lens, v };
    let mut tap_list = Vec::new();
    let mut keep = |cx: &mut Cx, name: &str, h: u32, wd: u32, c: u32| -> Option<T> {
        if !taps { return None; }
        let t = cx.b.tensor(name, Kind::Output, (cx.bsz * h * wd * c) as u64 * 2);
        tap_list.push(Tap { name: name.into(), t, h, w: wd, c });
        Some(t)
    };
    let o = keep(&mut cx, "stem", tb, MELS, STEM);
    let (mut x, mut h, mut wd) = cx.conv("stem", feats, tb, MELS, 1, STEM, 3, 1, 0, RELU, None, o)?;
    let mut cin = STEM;
    let mut lsh = 0;
    for li in 0..4 {
        let p = PLANES[li];
        for bi in 0..BLOCKS[li] {
            let s = if bi == 0 { STRIDES[li] } else { 1 };
            let n = format!("l{li}b{bi}");
            let (h1, _, _) = cx.conv(&format!("{n}.c1"), x, h, wd, cin, p, 1, 1, lsh, RELU, None, None)?;
            let (h2, ho, wo) = cx.conv(&format!("{n}.c2"), h1, h, wd, p, p, 3, s, lsh, RELU, None, None)?;
            let sc = if bi == 0 { cx.conv(&format!("{n}.sc"), x, h, wd, cin, p * EXP, 1, s, lsh, 0, None, None)?.0 } else { x };
            let o = if bi == 0 || bi == BLOCKS[li] - 1 { keep(&mut cx, &n, ho, wo, p * EXP) } else { None };
            let (y, _, _) = cx.conv(&format!("{n}.c3"), h2, ho, wo, p, p * EXP, 1, 1, lsh, RELU, Some(sc), o)?;
            if s == 2 { lsh += 1; }
            x = y; h = ho; wd = wo; cin = p * EXP;
        }
    }
    // stats pool: workgroup (c, slot * 10 + f) over the slot's ceil(len / 8) valid frames
    let pooled = cx.b.tensor("pooled", Kind::Intermediate, (bsz * POOL_DIM) as u64 * 2);
    ops::pool(&mut cx.b, "pool", PoolSpec { MODE: 4, IN_F32: false, OUT_F32: false, UNBIASED: 1 },
        PoolPush { B: bsz * wd, C: cin, T: h, sc: 1, st: wd * cin, sb: cin, n: 0, eps: STD_EPS, lsh, nb2: wd, sb2: h * wd * cin }, x, pooled, Some(lens))?;
    let emb = cx.b.tensor("emb", Kind::Output, (bsz * EMB) as u64 * 4);
    let (sw, sbias) = (cx.w.t(&mut cx.b, "seg.w")?, cx.w.t(&mut cx.b, "seg.b")?);
    ops::gemm(&mut cx.b, "seg", k1(cx.v, EMB, POOL_DIM, 0, false, true, false), gp(bsz, EMB, POOL_DIM), 1, pooled, sw, emb, Some(sbias), None)?;
    let embn = cx.b.tensor("embn", Kind::Output, (bsz * EMB) as u64 * 4);
    ops::pool(&mut cx.b, "l2", PoolSpec { MODE: 2, IN_F32: true, OUT_F32: true, UNBIASED: 0 }, PoolPush { B: bsz, C: EMB, eps: 1e-12, ..Default::default() }, emb, embn, None)?;
    let prog = cx.b.finish(dev)?;
    Ok(ResProgram { prog, bucket, feats, lens, emb, embn, taps: tap_list })
}

/// One window's result.
#[derive(Clone, Debug, PartialEq)]
pub struct Embedding { pub raw: Vec<f32>, pub norm: Vec<f32> }

impl ResProgram {
    /// Write fbank features [frames x 80] per slot (None = empty slot) and their lengths.
    pub fn write_inputs(&self, dev: &mut Device, slots: &[Option<&[f32]>], swap_lens: Option<(usize, usize)>) -> Result<(), Error> {
        let (bsz, tb) = (self.bucket.rows as usize, self.bucket.len as usize);
        if slots.len() != bsz { return Err(Error::Input(format!("{} slots for a batch of {bsz}", slots.len()))); }
        let mut f16 = vec![0u16; bsz * tb * MELS as usize];
        let mut lens = vec![0u32; bsz];
        for (i, s) in slots.iter().enumerate() {
            if let Some(s) = s {
                let nf = s.len() / MELS as usize;
                if nf == 0 || nf > tb || s.len() % MELS as usize != 0 { return Err(Error::Input(format!("{nf} frames in a bucket of {tb}"))); }
                for (j, v) in s.iter().enumerate() { f16[i * tb * MELS as usize + j] = crate::f16_bits(*v); }
                lens[i] = nf as u32;
            }
        }
        if let Some((a, b)) = swap_lens { lens.swap(a, b); }
        self.prog.write(dev, self.feats, 0, &f16.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
        self.prog.write(dev, self.lens, 0, &lens.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
    }

    pub fn run(&self, dev: &mut Device, slots: &[Option<&[f32]>]) -> Result<(Vec<Option<Embedding>>, RunStats), Error> { self.run_mut(dev, slots, None) }

    /// `run` with the T4 mutation control: two slots' lengths written swapped.
    pub fn run_mut(&self, dev: &mut Device, slots: &[Option<&[f32]>], swap: Option<(usize, usize)>) -> Result<(Vec<Option<Embedding>>, RunStats), Error> {
        self.write_inputs(dev, slots, swap)?;
        let st = self.prog.run(dev)?;
        let rd = |dev: &mut Device, t: T| -> Result<Vec<f32>, Error> {
            Ok(self.prog.read(dev, t, 0, (self.bucket.rows * EMB) as u64 * 4)?.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
        };
        let (raw, norm) = (rd(dev, self.emb)?, rd(dev, self.embn)?);
        let e = EMB as usize;
        Ok((slots.iter().enumerate().map(|(i, s)| s.map(|_| Embedding { raw: raw[i * e..(i + 1) * e].to_vec(), norm: norm[i * e..(i + 1) * e].to_vec() })).collect(), st))
    }

    /// Calibrate on full-length slots (a stated worst case: every op's work is fixed by the bucket).
    pub fn calibrate(&mut self, dev: &mut Device, slice_ms: f64) -> Result<RunStats, Error> {
        let full = vec![0.5f32; (self.bucket.len * MELS) as usize];
        let slots: Vec<Option<&[f32]>> = (0..self.bucket.rows).map(|_| Some(full.as_slice())).collect();
        self.write_inputs(dev, &slots, None)?;
        self.prog.calibrate(dev, slice_ms)
    }

    /// A tap's valid rows for `slot` ([valid_h x w x c] channels-last) as f32.
    pub fn tap(&self, dev: &mut Device, name: &str, slot: usize, valid_h: u32) -> Result<Vec<f32>, Error> {
        let t = self.taps.iter().find(|t| t.name == name).ok_or_else(|| Error::Input(format!("no tap {name}")))?;
        let per = (t.h * t.w * t.c) as u64;
        let bytes = self.prog.read(dev, t.t, slot as u64 * per * 2, (valid_h * t.w * t.c) as u64 * 2)?;
        Ok(bytes.chunks_exact(2).map(|c| crate::f16_val(u16::from_le_bytes([c[0], c[1]]))).collect())
    }

    pub fn free(self, dev: &mut Device) { self.prog.free(dev); }
}

// ------------------------------------------------------------------------------------------------ engine

pub struct Resnet293 {
    pub weights: Weights,
    progs: BTreeMap<Bucket, ResProgram>,
    pub slice_ms: f64,
    pub gpu_s: f64,
    /// host CPU seconds spent in the fbank (thread time)
    pub fbank_s: f64,
}

impl Resnet293 {
    pub fn new(weights: Weights, slice_ms: f64) -> Resnet293 { Resnet293 { weights, progs: BTreeMap::new(), slice_ms, gpu_s: 0.0, fbank_s: 0.0 } }

    pub fn program(&mut self, dev: &mut Device, bucket: Bucket) -> Result<&ResProgram, Error> {
        if !self.progs.contains_key(&bucket) {
            let mut p = build(dev, &self.weights, bucket, false)?;
            p.calibrate(dev, self.slice_ms)?;
            self.progs.insert(bucket, p);
        }
        Ok(&self.progs[&bucket])
    }

    pub fn bucket_frames(nf: u32) -> Option<u32> { BUCKET_FRAMES.iter().copied().find(|&b| b >= nf) }

    /// Batches: windows longest first, same bucket length per batch, at most `batch` per batch.
    pub fn schedule(frames: &[u32], batch: u32) -> Result<Vec<(Bucket, Vec<usize>)>, Error> {
        let mut order: Vec<usize> = (0..frames.len()).collect();
        order.sort_by_key(|&i| (std::cmp::Reverse(frames[i]), i));
        let mut out = Vec::new();
        let mut i = 0;
        while i < order.len() {
            let tb = Self::bucket_frames(frames[order[i]]).ok_or_else(|| Error::Input(format!("window of {} frames exceeds the largest bucket", frames[order[i]])))?;
            let bmax = BUCKET_BATCH.iter().copied().filter(|&b| b <= batch.max(1) && (b == 1 || b * tb <= MAX_BATCH_FRAMES)).max().unwrap_or(1);
            let mut take = vec![order[i]];
            while take.len() < bmax as usize && i + take.len() < order.len() && Self::bucket_frames(frames[order[i + take.len()]]) == Some(tb) { take.push(order[i + take.len()]); }
            let bsz = BUCKET_BATCH.iter().copied().find(|&b| b as usize >= take.len()).unwrap_or(bmax);
            i += take.len();
            out.push((Bucket { rows: bsz, len: tb }, take));
        }
        Ok(out)
    }

    /// Embeddings of each window (16 kHz samples, as 08 slices them). Windows under one frame give None
    /// (08 skips windows under 0.25 s before it embeds; ORT would fail on zero frames).
    pub fn embed(&mut self, dev: &mut Device, windows: &[&[f32]], batch: u32) -> Result<Vec<Option<Embedding>>, Error> {
        let t0 = thread_cpu();
        let feats: Vec<Vec<f32>> = windows.iter().map(|w| fbank_cmn(w)).collect();
        self.fbank_s += thread_cpu() - t0;
        self.embed_feats(dev, &feats, batch)
    }

    pub fn embed_feats(&mut self, dev: &mut Device, feats: &[Vec<f32>], batch: u32) -> Result<Vec<Option<Embedding>>, Error> {
        let mut out: Vec<Option<Embedding>> = vec![None; feats.len()];
        let live: Vec<usize> = (0..feats.len()).filter(|&i| !feats[i].is_empty()).collect();
        let fr: Vec<u32> = live.iter().map(|&i| (feats[i].len() / MELS as usize) as u32).collect();
        for (bucket, take) in Self::schedule(&fr, batch)? {
            let p = self.program(dev, bucket)?;
            let mut slots: Vec<Option<&[f32]>> = take.iter().map(|&j| Some(feats[live[j]].as_slice())).collect();
            slots.resize(bucket.rows as usize, None);
            let (r, st) = p.run(dev, &slots)?;
            self.gpu_s += st.gpu_s;
            for (k, &j) in take.iter().enumerate() { out[live[j]] = r[k].clone(); }
        }
        Ok(out)
    }

    pub fn warm(&mut self, dev: &mut Device, buckets: &[Bucket]) -> Result<(), Error> { for b in buckets { self.program(dev, *b)?; } Ok(()) }

    pub fn backend(&self, dev: &Device) -> Backend {
        let pipes: Vec<&Pipeline> = self.progs.values().flat_map(|p| p.prog.pipelines()).collect();
        Backend::derive(&self.weights.address, PRECISION, "08-fbank-cmn-f64host", &pipes, dev.facts())
    }

    pub fn free(self, dev: &mut Device) {
        for (_, p) in self.progs { p.free(dev); }
        self.weights.free(dev);
    }
}

pub fn thread_cpu() -> f64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
    ts.tv_sec as f64 + ts.tv_nsec as f64 * 1e-9
}
