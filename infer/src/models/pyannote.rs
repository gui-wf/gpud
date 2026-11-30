//! whisperx's VAD: the pyannote segmentation model (PyanNet, whisperx/assets/pytorch_model.bin) run as
//! pyannote 3.4's `VoiceActivitySegmentation` runs it, then whisperx's `Binarize` (onset 0.500, offset
//! 0.363, max 30 s) and `merge_chunks(30)`. The output is the ASR windows as sample offsets, the same
//! ones liblab.asr.vad_windows computes on the CPU.
//!
//! Device half (one program per batch of B chunks; 5 s chunks every 0.5 s, f32 throughout):
//! - K12 STATS per chunk (mean, sqrt(var + 1e-5) over its 80000 samples: wav_norm1d's InstanceNorm);
//! - K6 direct conv of the RAW samples with the 80 sinc filters (251 taps, stride 10), ONCE over the
//!   batch's whole span: chunks start every 800 frames, so a chunk's conv is a window of it, and since
//!   conv is linear, conv(InstanceNorm(chunk)) = gamma / std * (conv(x) - mean * S) + beta * S (S the
//!   filter's tap sum). This is the one deviation from the reference's order of operations: it removes
//!   the 10x overlap from the largest layer;
//! - K16 SINCPOOL (that affine, abs, MaxPool(3)), K16 INORM + leaky relu; then twice: K6 im2col + K2
//!   GEMM (Conv1d 5 taps), K16 POOL3, K16 INORM + leaky relu (time-major from here);
//! - 4 bidirectional LSTM layers (H 128): K2 GEMM for the input product (both directions, both biases),
//!   K17 for the recurrence;
//! - K2 linear 256 -> 128, K16 leaky relu, K2 128 -> 128, K16 leaky relu, K2 classifier 128 -> 3 with
//!   the sigmoid epilogue.
//!
//! Host half (exact): the max over the 3 classes (pyannote's pre_aggregation_hook), the overlap-add
//! with a Hamming window (numpy's float semantics, see `aggregate`), the crop, then `binarize` and
//! `merge` in whisperx's code order with its float64 timestamps.
//!
//! Invariance: every op is row-local per chunk (the shared conv's outputs are a function of the samples
//! only), and padding chunks are zeros, so a chunk's scores do not depend on its batch or slot (T4).

use crate::blob::{self, Blob, Format};
use crate::ops::{self, GemmKernel};
use crate::plan::{Builder, Kind, Program, RunStats, T};
use crate::vk::*;
use crate::{Backend, Error};
use std::collections::BTreeMap;
use std::path::Path;

pub const SR: u32 = 16000;
/// pyannote Inference: 5 s chunks (the model's training duration), step 0.1 * 5 s.
pub const CHUNK: u32 = 80000;
pub const STEP: u32 = 8000;
pub const FILTERS: u32 = 80;
pub const K0: u32 = 251;
pub const S0: u32 = 10;
/// frames per chunk after each layer: conv0, pool, conv1, pool, conv2, pool
pub const T0: u32 = (CHUNK - K0) / S0 + 1;
pub const P0: u32 = (T0 - 3) / 3 + 1;
pub const T1: u32 = P0 - 4;
pub const P1: u32 = (T1 - 3) / 3 + 1;
pub const T2: u32 = P1 - 4;
pub const FRAMES: u32 = (T2 - 3) / 3 + 1;
/// conv0 frames between chunk starts
pub const CHUNK_FRAMES: u32 = STEP / S0;
pub const C1: u32 = 60;
pub const H: u32 = 128;
pub const LAYERS: usize = 4;
pub const CLASSES: u32 = 3;
pub const EPS: f32 = 1e-5;
pub const SLOPE: f32 = 0.01;
/// the receptive field of a frame, in samples (pyannote's SincNet.receptive_field_size/step)
pub const RF_SIZE: u32 = 991;
pub const RF_STEP: u32 = 270;
/// whisperx Pyannote(vad_onset, vad_offset, chunk_size)
pub const ONSET: f32 = 0.5;
pub const OFFSET: f32 = 0.363;
pub const MAX_S: f64 = 30.0;
/// Chunks per program (a stated choice: ~160 MiB of arena; the bits do not depend on it).
pub const BATCH: u32 = 32;
pub const SLICE_MS: f64 = 4.0;
/// Sequences per K17 workgroup (they share the gate row's registers). MEASURED per 32-chunk batch
/// (median of 6 runs): SEQ 4 with K2 8x4 tiles 104 ms, SEQ 8 109 ms, SEQ 16 (4x4 tiles) 216 ms.
pub const LSTM_SEQ: u32 = 4;
pub const PRECISION: &str = "pyannote-seg-f32-sharedconv0-v2";
/// The host half that decides the windows (enters the Backend as its decode string).
pub const HOST: &str = "pyannote3.4-aggregate-hamming whisperx-binarize onset0.500 offset0.363 max30 merge30 int(t*16000)";
pub const PACK_OPTIONS: &str = "pyannote segmentation f32 + sinc filters, conv k-major v2";

// ---------------------------------------------------------------------------------------------- pack

fn sinc_filters(low_: &[f32], band_: &[f32], window_: &[f32], n_: &[f32]) -> Result<Vec<f32>, Error> {
    // asteroid ParamSincFB.filters() (min_low_hz 50, min_band_hz 50, sample_rate 16000), in torch's f32
    // operation order; sin/cos in f64 rounded to f32 (torch's are accurate to an ulp)
    let half = (K0 / 2) as usize;
    let nf = (FILTERS / 2) as usize;
    if low_.len() != nf || band_.len() != nf || window_.len() != half || n_.len() != half { return Err(Error::Blob("sinc filter parameter shapes".into())); }
    let mut out = vec![0f32; (FILTERS * K0) as usize];
    for f in 0..nf {
        let low = 50f32 + low_[f].abs();
        let high = (low + 50f32 + band_[f].abs()).clamp(50.0, 8000.0);
        let band = high - low;
        for (kind, base) in [(0, f), (1, nf + f)] {
            let row = &mut out[base * K0 as usize..(base + 1) * K0 as usize];
            for i in 0..half {
                let (fl, fh) = (low * n_[i], high * n_[i]);
                let num = if kind == 0 { ((fh as f64).sin() as f32) - ((fl as f64).sin() as f32) } else { ((fl as f64).cos() as f32) - ((fh as f64).cos() as f32) };
                let left = (num / (n_[i] / 2.0)) * window_[i];
                row[i] = left / (2.0 * band);
                row[K0 as usize - 1 - i] = if kind == 0 { left / (2.0 * band) } else { -left / (2.0 * band) };
            }
            // the centre tap: 2 band / (2 band) = 1 exactly (cos), 0 (sin)
            row[half] = if kind == 0 { 1.0 } else { 0.0 };
        }
    }
    Ok(out)
}

/// The packed tensors from the checkpoint's state_dict.
pub type Packed = Vec<(String, Vec<u64>, Vec<f32>)>;

pub fn pack_tensors(ckpt: &Path) -> Result<Packed, Error> {
    let sd = crate::torchzip::state_dict(ckpt, "state_dict")?;
    let get = |n: &str, shape: &[u64]| -> Result<Vec<f32>, Error> {
        let t = sd.get(n).ok_or_else(|| Error::Blob(format!("checkpoint lacks {n}")))?;
        if t.shape != shape { return Err(Error::Blob(format!("{n}: shape {:?}, the plan needs {shape:?}", t.shape))); }
        Ok(t.data.clone())
    };
    let mut ts: Packed = Vec::new();
    let mut wn = get("sincnet.wav_norm1d.weight", &[1])?;
    wn.extend(get("sincnet.wav_norm1d.bias", &[1])?);
    ts.push(("wn".into(), vec![2], wn));
    let nf = (FILTERS / 2) as u64;
    let f = sinc_filters(&get("sincnet.conv1d.0.filterbank.low_hz_", &[nf, 1])?, &get("sincnet.conv1d.0.filterbank.band_hz_", &[nf, 1])?,
        &get("sincnet.conv1d.0.filterbank.window_", &[(K0 / 2) as u64])?, &get("sincnet.conv1d.0.filterbank.n_", &[1, (K0 / 2) as u64])?)?;
    let sums: Vec<f32> = f.chunks(K0 as usize).map(|r| r.iter().map(|x| *x as f64).sum::<f64>() as f32).collect();
    ts.push(("f0.w".into(), vec![FILTERS as u64, K0 as u64], f));
    ts.push(("f0.s".into(), vec![FILTERS as u64], sums));
    for (i, c) in [(0, FILTERS), (1, C1), (2, C1)] {
        ts.push((format!("n{i}.g"), vec![c as u64], get(&format!("sincnet.norm1d.{i}.weight"), &[c as u64])?));
        ts.push((format!("n{i}.b"), vec![c as u64], get(&format!("sincnet.norm1d.{i}.bias"), &[c as u64])?));
    }
    for (i, cin) in [(1, FILTERS), (2, C1)] {
        // [co, ci, k] -> [co, k, ci]: a GEMM row of the time-major input is 5 consecutive frames
        let w = get(&format!("sincnet.conv1d.{i}.weight"), &[C1 as u64, cin as u64, 5])?;
        let (ci_n, co_n) = (cin as usize, C1 as usize);
        let mut r = vec![0f32; w.len()];
        for co in 0..co_n { for ci in 0..ci_n { for k in 0..5 { r[co * 5 * ci_n + k * ci_n + ci] = w[(co * ci_n + ci) * 5 + k]; } } }
        ts.push((format!("c{i}.w"), vec![C1 as u64, (cin * 5) as u64], r));
        ts.push((format!("c{i}.b"), vec![C1 as u64], get(&format!("sincnet.conv1d.{i}.bias"), &[C1 as u64])?));
    }
    let g4 = 4 * H as u64;
    for l in 0..LAYERS {
        let din = if l == 0 { C1 } else { 2 * H } as u64;
        let (mut wih, mut bias, mut whh) = (Vec::new(), Vec::new(), Vec::new());
        for sfx in ["", "_reverse"] {
            wih.extend(get(&format!("lstm.weight_ih_l{l}{sfx}"), &[g4, din])?);
            let (bi, bh) = (get(&format!("lstm.bias_ih_l{l}{sfx}"), &[g4])?, get(&format!("lstm.bias_hh_l{l}{sfx}"), &[g4])?);
            bias.extend(bi.iter().zip(&bh).map(|(a, b)| a + b));
            whh.extend(get(&format!("lstm.weight_hh_l{l}{sfx}"), &[g4, H as u64])?);
        }
        ts.push((format!("l{l}.wih"), vec![2 * g4, din], wih));
        ts.push((format!("l{l}.b"), vec![2 * g4], bias));
        ts.push((format!("l{l}.whh"), vec![2 * g4, H as u64], whh));
    }
    for (n, k, o, i) in [("lin0", "linear.0", H, 2 * H), ("lin1", "linear.1", H, H), ("cls", "classifier", CLASSES, H)] {
        ts.push((format!("{n}.w"), vec![o as u64, i as u64], get(&format!("{k}.weight"), &[o as u64, i as u64])?));
        ts.push((format!("{n}.b"), vec![o as u64], get(&format!("{k}.bias"), &[o as u64])?));
    }
    Ok(ts)
}

pub fn pack(ckpt: &Path, out: &Path) -> Result<Vec<blob::Entry>, Error> {
    let ts = pack_tensors(ckpt)?;
    blob::write(out, &ts, |_, _| Some(Format::F32))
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

// ------------------------------------------------------------------------------------------- program

const ACT_SIGMOID: u32 = 5;

/// K2 in f32, k summed in order. (Tiled sums, PARTS = K / 16, MEASURED no closer to float64 on either
/// record and 7% slower per batch: 76 against 71 ms.)
fn fma32(act: u32, bias: bool, _k: u32) -> GemmKernel {
    GemmKernel::Fma(GemmFmaSpec { TM: 8, TN: 4, PARTS: 1, ACT: act, HAS_BIAS: bias, HAS_RES: false, RES_FIRST: false, OUT_F32: true, RES_F32: false, A_F32: true, B_F32: true, GT: 0 })
}
fn gp(m: u32, n: u32, k: u32) -> GemmFmaPush { GemmFmaPush { M: m, N: n, K: k, lda: k, ldb: k, ldc: n, ldr: n, alpha: 1.0, ..Default::default() } }

/// Samples of a batch of `b` chunks (chunk i starts at i * STEP).
pub fn span_samples(b: u32) -> u32 { (b - 1) * STEP + CHUNK }

pub struct VadProgram {
    pub prog: Program,
    pub batch: u32,
    audio: T,
    out: T,
    taps: BTreeMap<String, (T, u64)>,
}

pub fn build(dev: &mut Device, w: &Weights, batch: u32, taps: bool) -> Result<VadProgram, Error> {
    let bsz = batch;
    let mut b = Builder::new();
    let ns = span_samples(bsz);
    let tg = (bsz - 1) * CHUNK_FRAMES + T0;
    let audio = b.tensor("audio", Kind::Input, ns as u64 * 4);
    let mut tap_list = BTreeMap::new();
    let mut act = |b: &mut Builder, name: &str, elems: u64, keep: bool| -> T {
        if taps && keep { let t = b.tensor(name, Kind::Output, elems * 4); tap_list.insert(name.to_string(), (t, elems)); t } else { b.tensor(name, Kind::Intermediate, elems * 4) }
    };
    let stats = b.tensor("stats", Kind::Intermediate, bsz as u64 * 8);
    ops::pool(&mut b, "wav_norm.stats", PoolSpec { MODE: 0, IN_F32: true, OUT_F32: true, UNBIASED: 0 },
        PoolPush { B: bsz, C: 1, T: CHUNK, sc: 0, st: 1, sb: STEP, n: 0, eps: EPS, ..Default::default() }, audio, stats, None)?;
    // conv0 of the raw samples as one GEMM: row t of A is samples [10 t, 10 t + 251) (lda 10), so G is
    // time-major [tg, 80]
    let g = b.tensor("conv0", Kind::Intermediate, (FILTERS * tg) as u64 * 4);
    let f0 = w.t(&mut b, "f0.w")?;
    ops::gemm(&mut b, "conv0", fma32(0, false, K0), GemmFmaPush { M: tg, N: FILTERS, K: K0, lda: S0, ldb: K0, ldc: FILTERS, ldr: FILTERS, alpha: 1.0, ..Default::default() }, 1, audio, f0, g, None, None)?;
    let sp = act(&mut b, "sincpool", (bsz * FILTERS * P0) as u64, false);
    let (wn, fs) = (w.t(&mut b, "wn")?, w.t(&mut b, "f0.s")?);
    let sn = |mode: u32| SincnetSpec { MODE: mode };
    ops::sincnet(&mut b, "sincpool", sn(0), SincnetPush { B: bsz, C: FILTERS, Tin: 0, Tout: P0, i_sb: 0, i_sc: 1, i_st: FILTERS, o_sb: FILTERS * P0, o_sc: 1, o_st: FILTERS, n: 0, cs: CHUNK_FRAMES, eps: EPS, slope: SLOPE }, g, sp, Some(stats), Some(wn), Some(fs))?;
    // time-major from here; each norm output carries a tail so the next conv's GEMM (A rows of 5
    // consecutive frames, lda = channels) stays in range on its last rows. Rows t >= T - 4 of a chunk
    // straddle into the next chunk: they are computed and never read (the pools stop short of them).
    let n0 = act(&mut b, "norm0", (bsz * FILTERS * P0 + 5 * FILTERS) as u64, true);
    let (ng, nb) = (w.t(&mut b, "n0.g")?, w.t(&mut b, "n0.b")?);
    let tm = |c: u32, t: u32| (t * c, 1u32, c);
    let (sb0, sc0, st0) = tm(FILTERS, P0);
    ops::sincnet(&mut b, "norm0", sn(2), SincnetPush { B: bsz, C: FILTERS, Tin: P0, Tout: 0, i_sb: sb0, i_sc: sc0, i_st: st0, o_sb: sb0, o_sc: sc0, o_st: st0, n: 0, cs: 0, eps: EPS, slope: SLOPE }, sp, n0, None, Some(ng), Some(nb))?;
    let mut x = n0;
    let (mut cin, mut tin) = (FILTERS, P0);
    for (i, (tc, tp)) in [(T1, P1), (T2, FRAMES)].into_iter().enumerate() {
        let i = i + 1;
        let _ = tc;
        let cv = b.tensor(&format!("conv{i}"), Kind::Intermediate, (bsz * tin * C1) as u64 * 4);
        let (cw, cb) = (w.t(&mut b, &format!("c{i}.w"))?, w.t(&mut b, &format!("c{i}.b"))?);
        ops::gemm(&mut b, &format!("conv{i}"), fma32(0, true, 5 * cin), GemmFmaPush { M: bsz * tin, N: C1, K: 5 * cin, lda: cin, ldb: 5 * cin, ldc: C1, ldr: C1, alpha: 1.0, ..Default::default() }, 1, x, cw, cv, Some(cb), None)?;
        let pl = b.tensor(&format!("pool{i}"), Kind::Intermediate, (bsz * tp * C1) as u64 * 4);
        let (isb, isc, ist) = tm(C1, tin);
        let (osb, osc, ost) = tm(C1, tp);
        ops::sincnet(&mut b, &format!("pool{i}"), sn(1), SincnetPush { B: bsz, C: C1, Tin: tin, Tout: tp, i_sb: isb, i_sc: isc, i_st: ist, o_sb: osb, o_sc: osc, o_st: ost, n: 0, cs: 0, eps: EPS, slope: SLOPE }, cv, pl, None, None, None)?;
        let nm = act(&mut b, &format!("norm{i}"), (bsz * tp * C1 + if i == 1 { 5 * C1 } else { 0 }) as u64, true);
        let (ng, nb) = (w.t(&mut b, &format!("n{i}.g"))?, w.t(&mut b, &format!("n{i}.b"))?);
        ops::sincnet(&mut b, &format!("norm{i}"), sn(2), SincnetPush { B: bsz, C: C1, Tin: tp, Tout: 0, i_sb: osb, i_sc: osc, i_st: ost, o_sb: osb, o_sc: osc, o_st: ost, n: 0, cs: 0, eps: EPS, slope: SLOPE }, pl, nm, None, Some(ng), Some(nb))?;
        x = nm;
        (cin, tin) = (C1, tp);
    }
    let rows = bsz * FRAMES;
    let mut din = C1;
    let hst = b.tensor("lstm.h", Kind::Intermediate, (2 * bsz * H) as u64 * 4);
    let cst = b.tensor("lstm.c", Kind::Intermediate, (2 * bsz * H) as u64 * 4);
    for l in 0..LAYERS {
        let z = b.tensor(&format!("lstm{l}.z"), Kind::Intermediate, (rows * 8 * H) as u64 * 4);
        let (wi, bi, wh) = (w.t(&mut b, &format!("l{l}.wih"))?, w.t(&mut b, &format!("l{l}.b"))?, w.t(&mut b, &format!("l{l}.whh"))?);
        ops::gemm(&mut b, &format!("lstm{l}.x"), fma32(0, true, din), gp(rows, 8 * H, din), 1, x, wi, z, Some(bi), None)?;
        let ho = act(&mut b, &format!("lstm{l}"), (rows * 2 * H) as u64, true);
        ops::lstm_seq(&mut b, &format!("lstm{l}.r"), LstmSeqSpec { H, WG_X: 4 * H, SEQ: LSTM_SEQ }, LstmSeqPush { B: bsz, T: FRAMES, ldz: 8 * H, ldo: 2 * H, s0: 0, ns: 0, init: 1 }, z, wh, hst, cst, ho)?;
        x = ho;
        din = 2 * H;
    }
    for (i, n) in ["lin0", "lin1"].into_iter().enumerate() {
        let y = b.tensor(&format!("{n}.y"), Kind::Intermediate, (rows * H) as u64 * 4);
        let (lw, lb) = (w.t(&mut b, &format!("{n}.w"))?, w.t(&mut b, &format!("{n}.b"))?);
        ops::gemm(&mut b, n, fma32(0, true, if i == 0 { 2 * H } else { H }), gp(rows, H, if i == 0 { 2 * H } else { H }), 1, x, lw, y, Some(lb), None)?;
        let a = act(&mut b, n, (rows * H) as u64, true);
        ops::sincnet(&mut b, &format!("{n}.lrelu"), sn(3), SincnetPush { n: rows * H, eps: EPS, slope: SLOPE, ..Default::default() }, y, a, None, None, None)?;
        x = a;
    }
    let out = b.tensor("scores", Kind::Output, (rows * CLASSES) as u64 * 4);
    let (cw, cb) = (w.t(&mut b, "cls.w")?, w.t(&mut b, "cls.b")?);
    ops::gemm(&mut b, "cls", fma32(ACT_SIGMOID, true, H), gp(rows, CLASSES, H), 1, x, cw, out, Some(cb), None)?;
    let prog = b.finish(dev)?;
    Ok(VadProgram { prog, batch: bsz, audio, out, taps: tap_list })
}

impl VadProgram {
    /// The samples of chunks [c0, c0 + batch) of `audio`, zero past its end (pyannote pads the last chunk).
    pub fn write_inputs(&self, dev: &mut Device, audio: &[f32], c0: u64) -> Result<(), Error> {
        let ns = span_samples(self.batch) as usize;
        let s0 = (c0 * STEP as u64) as usize;
        let mut buf = vec![0f32; ns];
        if s0 < audio.len() { let n = (audio.len() - s0).min(ns); buf[..n].copy_from_slice(&audio[s0..s0 + n]); }
        self.prog.write(dev, self.audio, 0, &buf.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
    }
    /// Class scores [batch, FRAMES, CLASSES] of chunks [c0, c0 + batch).
    pub fn run(&self, dev: &mut Device, audio: &[f32], c0: u64) -> Result<(Vec<f32>, RunStats), Error> {
        self.write_inputs(dev, audio, c0)?;
        let st = self.prog.run(dev)?;
        let n = (self.batch * FRAMES * CLASSES) as u64;
        Ok((f32s(&self.prog.read(dev, self.out, 0, n * 4)?), st))
    }
    pub fn calibrate(&mut self, dev: &mut Device, slice_ms: f64) -> Result<RunStats, Error> {
        let a: Vec<f32> = (0..span_samples(self.batch)).map(|i| ((i as f32) * 0.37).sin() * 0.1).collect();
        self.write_inputs(dev, &a, 0)?;
        self.prog.calibrate(dev, slice_ms)
    }
    pub fn tap(&self, dev: &mut Device, name: &str) -> Result<Vec<f32>, Error> {
        let (t, n) = self.taps.get(name).ok_or_else(|| Error::Input(format!("no tap {name}")))?;
        Ok(f32s(&self.prog.read(dev, *t, 0, n * 4)?))
    }
    pub fn free(self, dev: &mut Device) { self.prog.free(dev); }
}

fn f32s(b: &[u8]) -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() }

// ------------------------------------------------------------------------------------------ the model

pub struct Vad {
    pub weights: Weights,
    prog: VadProgram,
    pub backend: Backend,
    pub gpu_s: f64,
}

impl Vad {
    pub fn load(dev: &mut Device, blob: &Blob) -> Result<Vad, Error> {
        let weights = Weights::load(dev, blob)?;
        let mut prog = build(dev, &weights, BATCH, false)?;
        prog.calibrate(dev, SLICE_MS)?;
        let pipes: Vec<&Pipeline> = prog.prog.pipelines().iter().collect();
        let backend = Backend::derive(&weights.address, PRECISION, HOST, &pipes, dev.facts());
        Ok(Vad { weights, prog, backend, gpu_s: 0.0 })
    }
    /// Chunks of a record: (full chunks, whether a padded last chunk follows), as pyannote's `slide`.
    pub fn chunks(n: usize) -> (u64, bool) {
        let (w, s) = (CHUNK as usize, STEP as usize);
        let full = if n >= w { (n - w) / s + 1 } else { 0 };
        (full as u64, n < w || (n - w) % s > 0)
    }
    /// Chunks of a record (full chunks plus the padded last one).
    pub fn total_chunks(n: usize) -> u64 { let (f, l) = Self::chunks(n); f + l as u64 }
    pub fn batch(&self) -> u32 { self.prog.batch }
    /// Per chunk of [c0, c0 + batch) that exists, per frame: the max over the classes (pyannote's
    /// pre_aggregation_hook). One bounded unit of device work (the worker's scheduling unit).
    pub fn batch_scores(&mut self, dev: &mut Device, audio: &[f32], c0: u64) -> Result<Vec<f32>, Error> {
        let total = Self::total_chunks(audio.len());
        if c0 >= total { return Ok(Vec::new()); }
        let (s, st) = self.prog.run(dev, audio, c0)?;
        self.gpu_s += st.gpu_s;
        let n = (total - c0).min(self.prog.batch as u64);
        Ok(s[..(n * (FRAMES * CLASSES) as u64) as usize].chunks_exact(CLASSES as usize).map(|v| v[0].max(v[1]).max(v[2])).collect())
    }
    /// Every chunk of the record; `on_batch(done, total)` runs between batches.
    pub fn chunk_scores(&mut self, dev: &mut Device, audio: &[f32], mut on_batch: impl FnMut(u64, u64) -> Result<(), Error>) -> Result<Vec<f32>, Error> {
        let total = Self::total_chunks(audio.len());
        let mut out = Vec::with_capacity((total * FRAMES as u64) as usize);
        let mut c0 = 0u64;
        while c0 < total {
            out.extend(self.batch_scores(dev, audio, c0)?);
            c0 = (c0 + self.prog.batch as u64).min(total);
            on_batch(c0, total)?;
        }
        Ok(out)
    }
    /// The record's ASR windows (sample offsets), as liblab.asr.vad_windows.
    pub fn windows(&mut self, dev: &mut Device, audio: &[f32], on_batch: impl FnMut(u64, u64) -> Result<(), Error>) -> Result<Vec<(u64, u64)>, Error> {
        let s = self.chunk_scores(dev, audio, on_batch)?;
        Ok(windows_of(audio.len(), &s))
    }
    pub fn backend(&self) -> &Backend { &self.backend }
    pub fn free(self, dev: &mut Device) { self.prog.free(dev); self.weights.free(dev); }
}

// ----------------------------------------------------------------------------------------- host half

/// The host half end to end: chunk scores (class max) -> windows.
pub fn windows_of(n_samples: usize, chunk_scores: &[f32]) -> Vec<(u64, u64)> { merge(&binarize(&aggregate(n_samples, chunk_scores))) }

fn rf_start() -> f64 { 0.0 }
fn rf_dur() -> f64 { RF_SIZE as f64 / SR as f64 }
fn rf_step() -> f64 { RF_STEP as f64 / SR as f64 }
fn closest_frame(t: f64) -> i64 { ((t - rf_start() - 0.5 * rf_dur()) / rf_step()).round_ties_even() as i64 }

/// np.hamming(M): 0.54 + 0.46 * cos(pi * n / (M - 1)), n = 1 - M, 3 - M, ..., M - 1.
pub fn hamming(m: usize) -> Vec<f64> {
    (0..m).map(|i| { let n = (1 - m as i64 + 2 * i as i64) as f64; 0.54 + 0.46 * (std::f64::consts::PI * n / (m as f64 - 1.0)).cos() }).collect()
}

/// pyannote Inference.aggregate (hamming, no warm-up, missing 0.0) and the crop to the record, with
/// numpy 2's float semantics: per chunk, the f32 accumulators receive an f64 sum (score * hamming in
/// f64, the in-place add computed in f64 and stored as f32); the average is f32 / max(count, f32 1e-12).
pub fn aggregate(n_samples: usize, chunk_scores: &[f32]) -> Vec<f32> {
    let fpc = FRAMES as usize;
    let nchunks = chunk_scores.len() / fpc;
    if nchunks == 0 { return Vec::new(); }
    let (_, last) = Vad::chunks(n_samples);
    let (cdur, cstep) = (CHUNK as f64 / SR as f64, (0.1 * (CHUNK as f64 / SR as f64)));
    let nframes = (closest_frame(0.0 + cdur + (nchunks - 1) as f64 * cstep + 0.5 * rf_dur()) + 1) as usize;
    let ham = hamming(fpc);
    let mut acc = vec![0f32; nframes];
    let mut cnt = vec![0f32; nframes];
    for c in 0..nchunks {
        let sf = closest_frame(0.0 + c as f64 * cstep + 0.5 * rf_dur()) as usize;
        for j in 0..fpc {
            let s = chunk_scores[c * fpc + j] as f64;
            acc[sf + j] = (acc[sf + j] as f64 + s * ham[j]) as f32;
            cnt[sf + j] = (cnt[sf + j] as f64 + ham[j]) as f32;
        }
    }
    let covered: Vec<bool> = {
        let mut v = vec![false; nframes];
        for c in 0..nchunks { let sf = closest_frame(c as f64 * cstep + 0.5 * rf_dur()) as usize; for x in &mut v[sf..sf + fpc] { *x = true; } }
        v
    };
    let mut avg: Vec<f32> = (0..nframes).map(|i| if covered[i] { acc[i] / cnt[i].max(1e-12f32) } else { 0.0 }).collect();
    if last {
        let j = ((n_samples as f64 / SR as f64 - rf_start()) / rf_step()).floor() as i64;
        avg.truncate(((j + 1).max(0) as usize).min(nframes));
    }
    avg
}

/// whisperx's Binarize(onset, offset, max_duration 30 s) over one class, in its code order (including
/// its quirks: the first frame's score stays in the candidate list of the first active region; a min-cut
/// does not test the offset at that frame). Returns the timeline: sorted unique non-empty regions.
pub fn binarize(scores: &[f32]) -> Vec<(f64, f64)> {
    let n = scores.len();
    if n == 0 { return Vec::new(); }
    let ts: Vec<f64> = (0..n).map(|i| { let s = rf_start() + i as f64 * rf_step(); 0.5 * (s + (s + rf_dur())) }).collect();
    let mut regions: Vec<(f64, f64)> = Vec::new();
    let mut start = ts[0];
    let mut active = scores[0] > ONSET;
    let mut cs: Vec<f32> = vec![scores[0]];
    let mut ct: Vec<f64> = vec![start];
    let mut t = start;
    for i in 1..n {
        t = ts[i];
        let y = scores[i];
        if active {
            if t - start > MAX_S {
                let after = cs.len() / 2;
                let mut k = after;
                for q in after..cs.len() { if cs[q] < cs[k] { k = q; } }
                regions.push((start, ct[k]));
                start = ct[k];
                cs.drain(..=k);
                ct.drain(..=k);
            } else if y < OFFSET {
                regions.push((start, t));
                start = t;
                active = false;
                cs.clear();
                ct.clear();
            }
            cs.push(y);
            ct.push(t);
        } else if y > ONSET {
            start = t;
            active = true;
        }
    }
    if active { regions.push((start, t)); }
    // pyannote Annotation drops empty segments (duration <= 1 us); its Timeline is a sorted set
    let mut tl: Vec<(f64, f64)> = regions.into_iter().filter(|(a, b)| b - a > 1e-6).collect();
    tl.sort_by(|a, b| a.partial_cmp(b).unwrap());
    tl.dedup();
    tl
}

/// whisperx Vad.merge_chunks(chunk_size 30) and liblab's sample conversion int(t * 16000).
pub fn merge(segs: &[(f64, f64)]) -> Vec<(u64, u64)> {
    if segs.is_empty() { return Vec::new(); }
    let mut out = Vec::new();
    let (mut cur_start, mut cur_end) = (segs[0].0, 0.0f64);
    for &(s, e) in segs {
        if e - cur_start > MAX_S && cur_end - cur_start > 0.0 {
            out.push((cur_start, cur_end));
            cur_start = s;
        }
        cur_end = e;
    }
    out.push((cur_start, cur_end));
    out.into_iter().map(|(a, b)| ((a * SR as f64) as u64, (b * SR as f64) as u64)).collect()
}
