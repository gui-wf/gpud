//! The Qwen3-TTS 12 Hz codec decoder (speech_tokenizer/ of Qwen3-TTS-12Hz-0.6B-Base,
//! qwen_tts/core/tokenizer_12hz/modeling_qwen3_tts_tokenizer_v2.py `Qwen3TTSTokenizerV2Decoder`):
//! 16 codebooks per 80 ms frame to 1920 samples of 24 kHz audio.
//!
//! - RVQ: codebook rows (embedding_sum / max(cluster_usage, 1e-5)), the first codebook through its
//!   own 1x1 output projection, the other 15 summed then through theirs. Host, f32 with f64 sums.
//! - pre_conv: causal conv k3, 512 -> 1024; pre_transformer: input_proj 1024 -> 512, 8 layers (16
//!   heads of 64, causal sliding window of 72 keys, RoPE theta 1e4, RMSNorm eps 1e-5, LayerScale
//!   folded into o_proj and down_proj rows at pack time), norm, output_proj 512 -> 1024.
//! - two upsamplers: ConvTranspose k2 s2 then a ConvNeXt block (depthwise causal k7, LayerNorm eps
//!   1e-6, 1024 -> 4096 GELU -> 1024, gamma folded into pwconv2 rows and bias).
//! - decoder: causal conv k7 1024 -> 1536; four blocks (SnakeBeta, ConvTranspose k 2r stride r with
//!   the right r trimmed, three residual units of SnakeBeta, causal conv k7 dilation 1/3/9, SnakeBeta,
//!   conv k1) for rates 8, 5, 4, 3 and channels 1536 -> 768 -> 384 -> 192 -> 96; SnakeBeta, conv k7
//!   96 -> 1; clamp to [-1, 1] (host).
//!
//! Every tensor is time-major [time, channels] f32 and every model op is causal, so frames past the
//! live ones (bucket padding) never change a live sample. Convolutions are im2col (K6) + the f32 GEMM,
//! in row chunks that bound the column buffer; a transposed conv of stride r is one GEMM over the two
//! taps x[t - 1], x[t] whose output row [r x Cout] is r consecutive output rows.
//!
//! Streaming: a sentence's codes are decoded after LEFT frames of context (the tail of the voice
//! prompt or of the previous chunk), whose samples are dropped, as the reference's chunked_decode
//! does at its chunk seams.

use crate::blob::{self, Blob, Format};
use crate::ops::{self, Offs};
use crate::plan::{Builder, Kind, Program, RunStats, T};
use crate::vk::*;
use crate::Error;
use std::collections::HashMap;
use std::path::Path;

pub const CB: usize = 2048;
pub const CB_DIM: usize = 256;
pub const Q: usize = 16;
pub const LAT: usize = 1024;
pub const HID: usize = 512;
pub const HEADS: usize = 16;
pub const HDIM: usize = 64;
pub const FFN: usize = 1024;
pub const LAYERS: usize = 8;
pub const WINDOW: usize = 72;
/// Attention width: 16 heads of 64 over the 512-wide stream.
pub const AW: usize = HEADS * HDIM;
pub const DEC: usize = 1536;
pub const RATES: [usize; 4] = [8, 5, 4, 3];
pub const UPSAMPLE: usize = 1920;
pub const SR: u32 = 24000;
/// Frames of left context a chunk is decoded after (the reference's chunked_decode left_context_size).
pub const LEFT: usize = 25;
/// Column buffer bound of one im2col + GEMM piece (bytes).
const COL_BYTES: usize = 48 << 20;
pub const PRECISION: &str = "qwen3-tts-codec-f32-v1";
/// The split form: every GEMM on the matrix units with f32 activations split hi/lo and the weights
/// split hi/lo at load (blob::split_f16), three f16 products summed in f32: close to f32, not its bits.
pub const PRECISION_SPLIT: &str = "qwen3-tts-codec-f32split-v1";

/// Whether the weight `n` is a GEMM matrix (dense layers, and the convolutions that run as im2col +
/// GEMM): the split form holds these as hi/lo f16.
fn gemm_weight(n: &str) -> bool {
    let p: Vec<&str> = n.split('.').collect();
    matches!(n, "pre.w" | "in.w" | "out.w" | "dec0.w")
        || (p.len() == 2 && p[0].starts_with('l') && matches!(p[1], "qkv" | "o" | "gu" | "down"))
        || (p.len() == 2 && p[0].starts_with("up") && matches!(p[1], "t" | "pw1" | "pw2"))
        || (p.len() == 2 && p[0].starts_with('b') && p[1] == "t")
        || (p.len() == 3 && p[0].starts_with('b') && p[1].starts_with('u') && matches!(p[2], "c1" | "c2"))
}
pub const PACK_OPTIONS: &str = "qwen3-tts-12hz codec f32 time-major layerscale-folded v1";

fn f32_of(b: &[u8]) -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() }
fn f32b(v: &[f32]) -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() }
fn u32b(v: &[u32]) -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() }

fn chans(i: usize) -> (usize, usize) { (DEC >> i, DEC >> (i + 1)) }

// ------------------------------------------------------------------------------------------- packing

struct Src<'a> { st: safetensors::SafeTensors<'a> }
impl Src<'_> {
    fn t(&self, n: &str) -> Result<(Vec<f32>, Vec<usize>), Error> {
        let t = self.st.tensor(&format!("decoder.{n}")).map_err(|_| Error::Blob(format!("no tensor decoder.{n}")))?;
        Ok((blob::tensor_f32(&t)?, t.shape().to_vec()))
    }
    fn v(&self, n: &str) -> Result<Vec<f32>, Error> { Ok(self.t(n)?.0) }
}

/// Rows of w [n, k] scaled by s [n].
fn scale_rows(mut w: Vec<f32>, s: &[f32]) -> Vec<f32> { let k = w.len() / s.len(); for (i, r) in w.chunks_mut(k).enumerate() { for x in r { *x *= s[i]; } } w }

/// SnakeBeta parameters as the kernel reads them: exp(alpha) then 1 / (exp(beta) + 1e-9), f32.
fn snake(src: &Src, pre: &str) -> Result<Vec<f32>, Error> {
    let (a, b) = (src.v(&format!("{pre}.alpha"))?, src.v(&format!("{pre}.beta"))?);
    let mut v: Vec<f32> = a.iter().map(|x| x.exp()).collect();
    v.extend(b.iter().map(|x| 1.0f32 / (x.exp() + 1e-9f32)));
    Ok(v)
}

/// ConvTranspose1d weight [cin, cout, 2r] (stride r, right trim r) as the GEMM matrix over the
/// im2col taps (ci * 2 + 0: x[t - 1], ci * 2 + 1: x[t]): row j * cout + co.
fn tconv(w: &[f32], cin: usize, cout: usize, r: usize) -> Vec<f32> {
    let k = 2 * r;
    let mut o = vec![0f32; r * cout * 2 * cin];
    for j in 0..r { for co in 0..cout { for ci in 0..cin {
        let row = (j * cout + co) * 2 * cin;
        o[row + ci * 2] = w[(ci * cout + co) * k + j + r];
        o[row + ci * 2 + 1] = w[(ci * cout + co) * k + j];
    } } }
    o
}

fn specs(src: &Src) -> Result<Vec<(String, Vec<u64>, Vec<f32>)>, Error> {
    let mut v: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
    let mut put = |n: &str, d: Vec<f32>| { let l = d.len() as u64; v.push((n.to_string(), vec![l], d)); };
    // RVQ codebooks (host)
    let cb = |n: &str| -> Result<Vec<f32>, Error> {
        let (s, u) = (src.v(&format!("{n}._codebook.embedding_sum"))?, src.v(&format!("{n}._codebook.cluster_usage"))?);
        Ok(s.chunks(CB_DIM).zip(&u).flat_map(|(r, c)| { let d = c.max(1e-5); r.iter().map(move |x| x / d) }).collect())
    };
    let mut cbs = cb("quantizer.rvq_first.vq.layers.0")?;
    for i in 0..Q - 1 { cbs.extend(cb(&format!("quantizer.rvq_rest.vq.layers.{i}"))?); }
    put("rvq.cb", cbs);
    put("rvq.out0", src.v("quantizer.rvq_first.output_proj.weight")?);
    put("rvq.out1", src.v("quantizer.rvq_rest.output_proj.weight")?);
    put("pre.w", src.v("pre_conv.conv.weight")?);
    put("pre.b", src.v("pre_conv.conv.bias")?);
    put("in.w", src.v("pre_transformer.input_proj.weight")?);
    put("in.b", src.v("pre_transformer.input_proj.bias")?);
    for l in 0..LAYERS {
        let p = |s: &str| format!("pre_transformer.layers.{l}.{s}");
        let mut qkv = src.v(&p("self_attn.q_proj.weight"))?;
        qkv.extend(src.v(&p("self_attn.k_proj.weight"))?);
        qkv.extend(src.v(&p("self_attn.v_proj.weight"))?);
        put(&format!("l{l}.qkv"), qkv);
        put(&format!("l{l}.o"), scale_rows(src.v(&p("self_attn.o_proj.weight"))?, &src.v(&p("self_attn_layer_scale.scale"))?));
        put(&format!("l{l}.n1"), src.v(&p("input_layernorm.weight"))?);
        put(&format!("l{l}.n2"), src.v(&p("post_attention_layernorm.weight"))?);
        let mut gu = src.v(&p("mlp.gate_proj.weight"))?;
        gu.extend(src.v(&p("mlp.up_proj.weight"))?);
        put(&format!("l{l}.gu"), gu);
        put(&format!("l{l}.down"), scale_rows(src.v(&p("mlp.down_proj.weight"))?, &src.v(&p("mlp_layer_scale.scale"))?));
    }
    put("norm", src.v("pre_transformer.norm.weight")?);
    put("out.w", src.v("pre_transformer.output_proj.weight")?);
    put("out.b", src.v("pre_transformer.output_proj.bias")?);
    for u in 0..2 {
        let p = |s: &str| format!("upsample.{u}.{s}");
        let w = src.v(&p("0.conv.weight"))?;
        // k2 s2, no trim: row j * 1024 + co, column ci
        let mut t = vec![0f32; 2 * LAT * LAT];
        for j in 0..2 { for co in 0..LAT { for ci in 0..LAT { t[(j * LAT + co) * LAT + ci] = w[(ci * LAT + co) * 2 + j]; } } }
        put(&format!("up{u}.t"), t);
        let b = src.v(&p("0.conv.bias"))?;
        put(&format!("up{u}.tb"), b.iter().chain(&b).copied().collect());
        put(&format!("up{u}.dw"), src.v(&p("1.dwconv.conv.weight"))?);
        put(&format!("up{u}.dwb"), src.v(&p("1.dwconv.conv.bias"))?);
        put(&format!("up{u}.lng"), src.v(&p("1.norm.weight"))?);
        put(&format!("up{u}.lnb"), src.v(&p("1.norm.bias"))?);
        put(&format!("up{u}.pw1"), src.v(&p("1.pwconv1.weight"))?);
        put(&format!("up{u}.pw1b"), src.v(&p("1.pwconv1.bias"))?);
        let g = src.v(&p("1.gamma"))?;
        put(&format!("up{u}.pw2"), scale_rows(src.v(&p("1.pwconv2.weight"))?, &g));
        put(&format!("up{u}.pw2b"), src.v(&p("1.pwconv2.bias"))?.iter().zip(&g).map(|(b, g)| b * g).collect());
    }
    put("dec0.w", src.v("decoder.0.conv.weight")?);
    put("dec0.b", src.v("decoder.0.conv.bias")?);
    for (i, &r) in RATES.iter().enumerate() {
        let (cin, cout) = chans(i);
        let p = |s: &str| format!("decoder.{}.block.{s}", i + 1);
        put(&format!("b{i}.s"), snake(src, &p("0"))?);
        put(&format!("b{i}.t"), tconv(&src.v(&p("1.conv.weight"))?, cin, cout, r));
        let b = src.v(&p("1.conv.bias"))?;
        put(&format!("b{i}.tb"), (0..r).flat_map(|_| b.iter().copied()).collect());
        for u in 0..3 {
            let q = |s: &str| p(&format!("{}.{s}", u + 2));
            put(&format!("b{i}.u{u}.s1"), snake(src, &q("act1"))?);
            put(&format!("b{i}.u{u}.c1"), src.v(&q("conv1.conv.weight"))?);
            put(&format!("b{i}.u{u}.c1b"), src.v(&q("conv1.conv.bias"))?);
            put(&format!("b{i}.u{u}.s2"), snake(src, &q("act2"))?);
            put(&format!("b{i}.u{u}.c2"), src.v(&q("conv2.conv.weight"))?);
            put(&format!("b{i}.u{u}.c2b"), src.v(&q("conv2.conv.bias"))?);
        }
    }
    put("fin.s", snake(src, "decoder.5")?);
    put("fin.w", src.v("decoder.6.conv.weight")?);
    put("fin.b", src.v("decoder.6.conv.bias")?);
    Ok(v)
}

/// Pack speech_tokenizer/model.safetensors (the decoder half) into the blob at `out`, all f32.
pub fn pack(tokenizer_dir: &Path, out: &Path) -> Result<(), Error> {
    let f = std::fs::File::open(tokenizer_dir.join("model.safetensors"))?;
    let map = unsafe { memmap2::Mmap::map(&f)? };
    let st = safetensors::SafeTensors::deserialize(&map).map_err(|e| Error::Blob(format!("safetensors: {e}")))?;
    let v = specs(&Src { st })?;
    blob::write(out, &v, |_, _| Some(Format::F32))?;
    Ok(())
}

// ------------------------------------------------------------------------------------------- weights

/// `lo`: the split form's low halves (the GEMM weights in `bufs` are then their f16 high halves).
pub struct Weights { pub address: [u8; 32], blob: Blob, bufs: HashMap<String, Buffer>, lo: HashMap<String, Buffer>, cb: Vec<f32>, out0: Vec<f32>, out1: Vec<f32> }

impl Weights {
    pub fn load(dev: &mut Device, path: &Path, split: bool) -> Result<Weights, Error> {
        let b = Blob::open(path)?;
        let mut bufs = HashMap::new();
        let mut lo = HashMap::new();
        for n in b.entries.keys() {
            if n.starts_with("rvq.") { continue; }
            if split && gemm_weight(n) {
                let (h, l) = blob::split_f16(&f32_of(b.bytes(n)?));
                for (map, v) in [(&mut bufs, h), (&mut lo, l)] {
                    let bytes: Vec<u8> = blob::to_f16(&v).iter().flat_map(|x| x.to_le_bytes()).collect();
                    let buf = dev.alloc(Residence::Gtt, bytes.len() as u64)?;
                    dev.upload(&buf, 0, &bytes)?;
                    map.insert(n.clone(), buf);
                }
            } else {
                bufs.insert(n.clone(), b.upload(dev, n, Residence::Gtt)?);
            }
        }
        let (cb, out0, out1) = (f32_of(b.bytes("rvq.cb")?), f32_of(b.bytes("rvq.out0")?), f32_of(b.bytes("rvq.out1")?));
        Ok(Weights { address: b.index_hash, blob: b, bufs, lo, cb, out0, out1 })
    }
    pub fn split(&self) -> bool { !self.lo.is_empty() }
    pub fn precision(&self) -> &'static str { if self.split() { PRECISION_SPLIT } else { PRECISION } }
    fn get(&self, n: &str) -> Result<BufRef, Error> { self.bufs.get(n).map(Device::handle).ok_or_else(|| Error::Blob(format!("no codec weight {n}"))) }
    fn get_lo(&self, n: &str) -> Option<BufRef> { self.lo.get(n).map(Device::handle) }
    /// The RVQ decode of frames [n][16] to [n, 512] f32 (time-major).
    pub fn rvq(&self, codes: &[[u32; Q]]) -> Result<Vec<f32>, Error> {
        let mut out = Vec::with_capacity(codes.len() * HID);
        for f in codes {
            if f.iter().any(|&c| c as usize >= CB) { return Err(Error::Input("codec: a code outside the codebook".into())); }
            let row = |q: usize, c: u32| &self.cb[(q * CB + c as usize) * CB_DIM..(q * CB + c as usize + 1) * CB_DIM];
            let e0 = row(0, f[0]);
            let mut er = vec![0f32; CB_DIM];
            for q in 1..Q { for (a, b) in er.iter_mut().zip(row(q, f[q])) { *a += b; } }
            for o in 0..HID {
                let w0 = &self.out0[o * CB_DIM..(o + 1) * CB_DIM];
                let w1 = &self.out1[o * CB_DIM..(o + 1) * CB_DIM];
                let a: f64 = w0.iter().zip(e0).map(|(w, x)| *w as f64 * *x as f64).sum();
                let b: f64 = w1.iter().zip(&er).map(|(w, x)| *w as f64 * *x as f64).sum();
                out.push((a as f32) + (b as f32));
            }
        }
        Ok(out)
    }
    pub fn free(self, dev: &mut Device) { for (_, b) in self.bufs.into_iter().chain(self.lo) { dev.free(b); } let _ = self.blob; }
}

/// RoPE table [positions, 64] f32, theta 1e4 (cos in [0, 32), sin in [32, 64)).
fn rope_table(n: usize) -> Vec<f32> {
    let inv: Vec<f32> = (0..HDIM / 2).map(|j| { let p = (10000f32 as f64).powf((2 * j) as f32 as f64 / HDIM as f64) as f32; 1.0f32 / p }).collect();
    let mut t = vec![0f32; n * HDIM];
    for pos in 0..n { for j in 0..HDIM / 2 { let a = (pos as f32 * inv[j]) as f64; t[pos * HDIM + j] = a.cos() as f32; t[pos * HDIM + HDIM / 2 + j] = a.sin() as f32; } }
    t
}

// ------------------------------------------------------------------------------------------ program

fn gemm32(act: u32, bias: bool, res: bool) -> ops::Gemm { ops::Gemm { act, bias, res, out_f32: true, res_f32: true, a_f32: true, b_f32: true, ..Default::default() } }
fn push(m: usize, n: usize, k: usize) -> GemmFmaPush {
    GemmFmaPush { M: m as u32, N: n as u32, K: k as u32, lda: k as u32, ldb: k as u32, ldc: n as u32, ldr: n as u32, sa: 0, sb: 0, sc: 0, sr: 0, alpha: 1.0 }
}

struct Ctx<'a> { b: Builder, w: &'a Weights, ext: HashMap<String, T> }

impl<'a> Ctx<'a> {
    fn w(&mut self, n: &str) -> Result<T, Error> {
        if let Some(t) = self.ext.get(n) { return Ok(*t); }
        let t = self.b.external(n, Kind::Weight, self.w.get(n)?);
        self.ext.insert(n.into(), t);
        Ok(t)
    }
    fn inter(&mut self, n: &str, floats: usize) -> T { self.b.tensor(n, Kind::Intermediate, (floats * 4) as u64) }
    /// The GEMM contract and weight low halves of matrix `wn`: f32 FMA, or the split form.
    fn gemm_of(&mut self, wn: &str, act: u32, bias: bool, res: bool) -> Result<(ops::Gemm, Option<T>), Error> {
        let Some(lo) = self.w.get_lo(wn) else {
            if self.w.split() { return Err(Error::Plan(format!("codec: GEMM weight {wn} has no split form (gemm_weight)"))); }
            return Ok((gemm32(act, bias, res), None));
        };
        let key = format!("{wn}#lo");
        let t = match self.ext.get(&key) { Some(t) => *t, None => { let t = self.b.external(&key, Kind::Weight, lo); self.ext.insert(key, t); t } };
        Ok((ops::Gemm { act, bias, res, out_f32: true, res_f32: true, a_split: true, b_split: true, ..Default::default() }, Some(t)))
    }
    /// y [m, n] = x [m, k] . W^T (+ bias) (act) (+ res), f32.
    #[allow(clippy::too_many_arguments)]
    fn mm(&mut self, label: &str, x: T, m: usize, k: usize, wn: &str, n: usize, bias: Option<&str>, act: u32, res: Option<T>, out: Option<T>) -> Result<T, Error> {
        let wt = self.w(wn)?;
        let bt = match bias { Some(b) => Some(self.w(b)?), None => None };
        let y = match out { Some(y) => y, None => self.inter(&format!("{label}.y"), m * n) };
        let (g, lo) = self.gemm_of(wn, act, bt.is_some(), res.is_some())?;
        ops::gemm_split(&mut self.b, label, g, push(m, n, k), 1, x, wt, lo, y, bt, res, Offs::default())?;
        Ok(y)
    }
    /// Causal conv over time-major x [l, cin] (k taps, dilation dil, stride 1) to [l, cout], im2col +
    /// GEMM in row pieces whose column buffer stays under COL_BYTES (+ bias, + res).
    #[allow(clippy::too_many_arguments)]
    fn conv(&mut self, label: &str, x: T, l: usize, cin: usize, cout: usize, k: usize, dil: usize, wn: &str, bn: &str, res: Option<T>) -> Result<T, Error> {
        let y = self.inter(&format!("{label}.y"), l * cout);
        let (wt, bt) = (self.w(wn)?, self.w(bn)?);
        let span = (k - 1) * dil;
        let rows = (COL_BYTES / (cin * k * 4)).clamp(1, l);
        let col = self.inter(&format!("{label}.col"), rows * cin * k);
        let mut t0 = 0;
        let mut part = 0;
        while t0 < l {
            let n = rows.min(l - t0);
            // piece rows t0..t0 + n read x from t0 - span (zero padding only for the first piece)
            let (xoff, tin, pad) = if t0 >= span { ((t0 - span) * cin * 4, l - (t0 - span), 0) } else { (0, l, span - t0) };
            if t0 > 0 && t0 < span { return Err(Error::Plan(format!("{label}: piece of {rows} rows inside the padding {span}"))); }
            ops::conv1d_at(&mut self.b, &format!("{label}.im2col#{part}"), Conv1dContract { MODE: 1, IN_F32: true, OUT_F32: true, ..Default::default() },
                Conv1dPush { B: 1, Cin: cin as u32, T: tin as u32, Cout: cout as u32, Tout: n as u32, KS: k as u32, S: 1, P: pad as i32, DIL: dil as u32, G: 1, i_sc: 1, i_st: cin as u32, i_sb: (l * cin) as u32, ..Default::default() },
                x, xoff as u64, None, col, None, None)?;
            let off = Offs { a: 0, w: 0, c: (t0 * cout * 4) as u64, bias: 0, res: (t0 * cout * 4) as u64 };
            let (g, lo) = self.gemm_of(wn, 0, true, res.is_some())?;
            ops::gemm_split(&mut self.b, &format!("{label}.gemm#{part}"), g, push(n, cout, cin * k), 1, col, wt, lo, y, Some(bt), res, off)?;
            t0 += n;
            part += 1;
        }
        Ok(y)
    }
    fn snake(&mut self, label: &str, x: T, rows: usize, w: usize, g: &str) -> Result<T, Error> {
        let gt = self.w(g)?;
        let y = self.inter(&format!("{label}.y"), rows * w);
        ops::tts_snake(&mut self.b, label, rows as u32, w as u32, x, gt, y)?;
        Ok(y)
    }
}

/// Which half of the decoder a program runs: all of it (RVQ rows to samples), the transformer (RVQ
/// rows to its output [frames, 1024]: long context, cheap) or the vocoder (that output to samples:
/// short receptive field, nearly all the cost). Streaming runs the halves apart so a chunk's vocoder
/// recomputes only a few frames before it while its transformer still sees a long context.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part { Whole, Lm, Voc }

/// The decoder (or a half of it) for a bucket of `frames` frames.
pub struct CodecProg { pub prog: Program, pub frames: u32, pub part: Part, x: T, wav: T, tap: Option<T> }

pub fn build(dev: &mut Device, w: &Weights, frames: u32) -> Result<CodecProg, Error> { build_part(dev, w, frames, Part::Whole) }

pub fn build_part(dev: &mut Device, w: &Weights, frames: u32, part: Part) -> Result<CodecProg, Error> {
    let f = frames as usize;
    let mut c = Ctx { b: Builder::for_device(dev), w, ext: HashMap::new() };
    if part == Part::Voc {
        let y0 = c.b.tensor("y", Kind::Input, (f * LAT * 4) as u64);
        let wav = vocoder(&mut c, y0, f)?;
        let prog = c.b.finish(dev)?;
        let p = CodecProg { prog, frames, part, x: y0, wav, tap: None };
        p.prog.write(dev, y0, 0, &f32b(&vec![0f32; f * LAT]))?;
        return Ok(p);
    }
    let x0 = c.b.tensor("x", Kind::Input, (f * HID * 4) as u64);
    let pos = c.b.tensor("pos", Kind::Input, (2 * f * 4) as u64);
    let len = c.b.tensor("len", Kind::Input, (f * 4) as u64);
    let kbase = c.b.tensor("kbase", Kind::Input, (f * 4) as u64);
    let table = c.b.tensor("rope", Kind::Input, (f * HDIM * 4) as u64);
    let h = c.conv("pre", x0, f, HID, LAT, 3, 1, "pre.w", "pre.b", None)?;
    let mut x = c.mm("in", h, f, LAT, "in.w", HID, Some("in.b"), 0, None, None)?;
    let kc = c.b.tensor("kc", Kind::Intermediate, (f.max(WINDOW) * AW * 4) as u64);
    let vc = c.b.tensor("vc", Kind::Intermediate, (f.max(WINDOW) * AW * 4) as u64);
    let glue = |rows: usize, wd: usize, eps: f32| LmGluePush { rows: rows as u32, W: wd as u32, ldi: wd as u32, ldo: wd as u32, QW: 0, KW: 0, eps };
    let ones = c.b.tensor("qkn.none", Kind::Input, (2 * HDIM * 4) as u64);
    for l in 0..LAYERS {
        let n1 = c.w(&format!("l{l}.n1"))?;
        let hn = c.inter(&format!("l{l}.n1.y"), f * HID);
        ops::rmsnorm(&mut c.b, &format!("l{l}.n1"), true, glue(f, HID, 1e-5), x, hn, n1)?;
        let qkv = c.mm(&format!("l{l}.qkv"), hn, f, HID, &format!("l{l}.qkv"), 3 * AW, None, 0, None, None)?;
        let q = c.b.tensor(&format!("l{l}.q"), Kind::Intermediate, (f * AW * 4) as u64);
        ops::tts_qkn(&mut c.b, &format!("l{l}.rope"), TtsPush { rows: frames, HQ: HEADS as u32, HKV: HEADS as u32, ldi: (3 * AW) as u32, ldo: AW as u32, eps: -1.0, ..Default::default() },
            HDIM as u32, true, f.max(WINDOW) as u64, f as u64, qkv, q, ones, pos, kc, vc, table)?;
        let att = c.inter(&format!("l{l}.att"), f * AW);
        ops::attn_gqa_slotted(&mut c.b, &format!("l{l}.attn"), AttnGqaContract { D: HDIM as u32, MAXCH: (WINDOW as u32).div_ceil(8), OUT_F32: true, G: 1, SLOTTED: true, IN_F32: true },
            AttnGqaPush { HKV: HEADS as u32, CTX: WINDOW as u32, q_st: AW as u32, o_st: AW as u32, scale: 0.125 }, frames, HEADS as u32, q, kc, vc, att, len, Some(kbase))?;
        let x2 = c.mm(&format!("l{l}.o"), att, f, AW, &format!("l{l}.o"), HID, None, 0, Some(x), None)?;
        let n2 = c.w(&format!("l{l}.n2"))?;
        let hn2 = c.inter(&format!("l{l}.n2.y"), f * HID);
        ops::rmsnorm(&mut c.b, &format!("l{l}.n2"), true, glue(f, HID, 1e-5), x2, hn2, n2)?;
        let gu = c.mm(&format!("l{l}.gu"), hn2, f, HID, &format!("l{l}.gu"), 2 * FFN, None, 0, None, None)?;
        let a = c.inter(&format!("l{l}.act"), f * FFN);
        ops::swiglu_to(&mut c.b, &format!("l{l}.swiglu"), true, LmGluePush { rows: frames, W: FFN as u32, ldi: (2 * FFN) as u32, ldo: FFN as u32, QW: 0, KW: 0, eps: 0.0 }, gu, a)?;
        x = c.mm(&format!("l{l}.down"), a, f, FFN, &format!("l{l}.down"), HID, None, 0, Some(x2), None)?;
    }
    let nw = c.w("norm")?;
    let xn = c.inter("norm.y", f * HID);
    ops::rmsnorm(&mut c.b, "norm", true, glue(f, HID, 1e-5), x, xn, nw)?;
    let y = c.mm("out", xn, f, HID, "out.w", LAT, Some("out.b"), 0, None, None)?;
    // QWEN_CODEC_TAP=1: the transformer's output [frames, 1024] as an output (the stage check)
    let tap = if std::env::var_os("QWEN_CODEC_TAP").is_some() {
        let t = c.b.tensor("tap", Kind::Output, (f * LAT * 4) as u64);
        ops::eltwise(&mut c.b, "tap", EltwiseContract { OP: 11, IN_F32: true, OUT_F32: true }, EltwisePush { n: (f * LAT) as u32, ..Default::default() }, y, None, t)?;
        Some(t)
    } else { None };
    let wav = if part == Part::Lm {
        let t = c.b.tensor("lm", Kind::Output, (f * LAT * 4) as u64);
        ops::eltwise(&mut c.b, "lm.out", EltwiseContract { OP: 11, IN_F32: true, OUT_F32: true }, EltwisePush { n: (f * LAT) as u32, ..Default::default() }, y, None, t)?;
        t
    } else { vocoder(&mut c, y, f)? };
    let prog = c.b.finish(dev)?;
    let p = CodecProg { prog, frames, part, x: x0, wav, tap };
    p.prog.write(dev, table, 0, &f32b(&rope_table(f)))?;
    p.prog.write(dev, ones, 0, &f32b(&vec![1f32; 2 * HDIM]))?;
    let pv: Vec<u32> = (0..f as u32).chain(0..f as u32).collect();
    p.prog.write(dev, pos, 0, &u32b(&pv))?;
    let kb: Vec<u32> = (0..f).map(|t| t.saturating_sub(WINDOW - 1) as u32).collect();
    p.prog.write(dev, kbase, 0, &u32b(&kb))?;
    p.prog.write(dev, len, 0, &u32b(&(0..f).map(|t| (t + 1 - kb[t] as usize) as u32).collect::<Vec<_>>()))?;
    p.prog.write(dev, x0, 0, &f32b(&vec![0f32; f * HID]))?;
    Ok(p)
}

/// The vocoder on the transformer output y [f, 1024]: upsamplers, decoder, the samples [f x 1920].
fn vocoder(c: &mut Ctx, mut y: T, f: usize) -> Result<T, Error> {
    let mut l = f;
    for u in 0..2 {
        let t = c.mm(&format!("up{u}.t"), y, l, LAT, &format!("up{u}.t"), 2 * LAT, Some(&format!("up{u}.tb")), 0, None, None)?;
        l *= 2;
        let dw = c.inter(&format!("up{u}.dw.y"), l * LAT);
        let (dww, dwb) = (c.w(&format!("up{u}.dw"))?, c.w(&format!("up{u}.dwb"))?);
        ops::conv1d(&mut c.b, &format!("up{u}.dw"), Conv1dContract { MODE: 0, HAS_BIAS: true, IN_F32: true, OUT_F32: true, W_F32: true, CO_FAST: true, ..Default::default() },
            Conv1dPush { B: 1, Cin: LAT as u32, T: l as u32, Cout: LAT as u32, Tout: l as u32, KS: 7, S: 1, P: 6, DIL: 1, G: LAT as u32, i_sc: 1, i_st: LAT as u32, i_sb: (l * LAT) as u32, o_sc: 1, o_st: LAT as u32, o_sb: (l * LAT) as u32, alpha: 1.0 },
            t, Some(dww), dw, Some(dwb), None)?;
        let ln = c.inter(&format!("up{u}.ln.y"), l * LAT);
        let (g, bt) = (c.w(&format!("up{u}.lng"))?, c.w(&format!("up{u}.lnb"))?);
        ops::norm(&mut c.b, &format!("up{u}.ln"), NormContract { MODE: 0, IN_F32: true, OUT_F32: true }, NormPush { rows: l as u32, W: LAT as u32, ldi: LAT as u32, ldo: LAT as u32, gridx: 0, eps: 1e-6, rpb: 0, rbase: 0 }, dw, ln, Some(g), Some(bt))?;
        let p1 = c.mm(&format!("up{u}.pw1"), ln, l, LAT, &format!("up{u}.pw1"), 4 * LAT, Some(&format!("up{u}.pw1b")), 1, None, None)?;
        y = c.mm(&format!("up{u}.pw2"), p1, l, 4 * LAT, &format!("up{u}.pw2"), LAT, Some(&format!("up{u}.pw2b")), 0, Some(t), None)?;
    }
    let mut z = c.conv("dec0", y, l, LAT, DEC, 7, 1, "dec0.w", "dec0.b", None)?;
    for (i, &r) in RATES.iter().enumerate() {
        let (cin, cout) = chans(i);
        let s = c.snake(&format!("b{i}.s"), z, l, cin, &format!("b{i}.s"))?;
        // the transposed conv: taps x[t - 1], x[t] (im2col k2, pad 1) times [r cout, 2 cin]
        z = c.conv(&format!("b{i}.t"), s, l, cin, r * cout, 2, 1, &format!("b{i}.t"), &format!("b{i}.tb"), None)?;
        l *= r;
        for (u, d) in [1usize, 3, 9].into_iter().enumerate() {
            let p = format!("b{i}.u{u}");
            let s1 = c.snake(&format!("{p}.s1"), z, l, cout, &format!("{p}.s1"))?;
            let c1 = c.conv(&format!("{p}.c1"), s1, l, cout, cout, 7, d, &format!("{p}.c1"), &format!("{p}.c1b"), None)?;
            let s2 = c.snake(&format!("{p}.s2"), c1, l, cout, &format!("{p}.s2"))?;
            z = c.conv(&format!("{p}.c2"), s2, l, cout, cout, 1, 1, &format!("{p}.c2"), &format!("{p}.c2b"), Some(z))?;
        }
    }
    let s = c.snake("fin.s", z, l, DEC >> 4, "fin.s")?;
    let wav = c.b.tensor("wav", Kind::Output, (l * 4) as u64);
    let (fw, fb) = (c.w("fin.w")?, c.w("fin.b")?);
    ops::conv1d(&mut c.b, "fin", Conv1dContract { MODE: 0, HAS_BIAS: true, IN_F32: true, OUT_F32: true, W_F32: true, CO_FAST: true, ..Default::default() },
        Conv1dPush { B: 1, Cin: (DEC >> 4) as u32, T: l as u32, Cout: 1, Tout: l as u32, KS: 7, S: 1, P: 6, DIL: 1, G: 1, i_sc: 1, i_st: (DEC >> 4) as u32, i_sb: (l * (DEC >> 4)) as u32, o_sc: 1, o_st: 1, o_sb: l as u32, alpha: 1.0 },
        s, Some(fw), wav, Some(fb), None)?;
    Ok(wav)
}

impl CodecProg {
    /// Decode the RVQ rows (n <= frames) to n x 1920 samples, clamped to [-1, 1] (Whole); the RVQ rows
    /// to the transformer output [n, 1024] (Lm); that output to the samples (Voc).
    pub fn run(&self, dev: &mut Device, rows: &[f32]) -> Result<(Vec<f32>, RunStats), Error> {
        let (win, wout) = match self.part { Part::Whole => (HID, UPSAMPLE), Part::Lm => (HID, LAT), Part::Voc => (LAT, UPSAMPLE) };
        let n = rows.len() / win;
        if n == 0 || n > self.frames as usize { return Err(Error::Input(format!("codec: {n} frames on a {}-frame program", self.frames))); }
        let mut x = rows.to_vec();
        x.resize(self.frames as usize * win, 0.0);
        self.prog.write(dev, self.x, 0, &f32b(&x))?;
        let st = self.prog.run(dev)?;
        let w = f32_of(&self.prog.read(dev, self.wav, 0, (n * wout * 4) as u64)?);
        if self.part == Part::Lm { return Ok((w, st)); }
        if let (Some(t), Ok(path)) = (self.tap, std::env::var("QWEN_CODEC_TAP")) {
            std::fs::write(path, self.prog.read(dev, t, 0, (n * LAT * 4) as u64)?)?;
        }
        Ok((w.into_iter().map(|s| s.clamp(-1.0, 1.0)).collect(), st))
    }
    pub fn free(self, dev: &mut Device) { self.prog.free(dev); }
}

/// The decoder with its bucket programs.
/// QWEN_TTS_PROFILE=1: a frame bucket's calibrated GPU ms by op kind (the label's first part, without
/// its layer number), and its build and calibration wall time.
fn profile(frames: u32, p: &Program, build_s: f64, total_s: f64) {
    if std::env::var_os("QWEN_TTS_PROFILE").is_none() { return; }
    let Some(m) = &p.measured else { return };
    let mut by: std::collections::BTreeMap<String, (f64, usize)> = Default::default();
    for (t, l) in m.iter().zip(p.op_labels()) {
        let l = l.split('#').next().unwrap_or("");
        let k: String = l.split('.').map(|x| x.trim_end_matches(|c: char| c.is_ascii_digit())).collect::<Vec<_>>().join(".");
        let e = by.entry(k).or_default();
        e.0 += t * 1e3;
        e.1 += 1;
    }
    let mut v: Vec<_> = by.into_iter().collect();
    v.sort_by(|a, b| b.1 .0.total_cmp(&a.1 .0));
    eprintln!("profile codec {frames}: {} ops, {:.1} ms, build {build_s:.1} s, load {total_s:.1} s; {:?}", m.len(), m.iter().sum::<f64>() * 1e3,
        v.iter().take(14).map(|(k, (t, n))| format!("{k} {t:.1}ms/{n}")).collect::<Vec<_>>());
}

/// The frames of the first piece of a decode of `n` frames (from its first context frame) over the
/// buckets `sizes` (ascending): the plan that runs the fewest bucket frames in all, each later piece
/// repeating the LEFT frames before it. 73 frames run as 64 + 64 (39 + 34 new after the context)
/// rather than one 160, half of it padding; a bucket never changes a live sample (every op is causal),
/// a seam is the reference's own chunked_decode seam.
pub fn first_piece(sizes: &[usize], n: usize) -> usize {
    let big = *sizes.last().unwrap_or(&n);
    // cost[r]: bucket frames to decode r frames; take[r]: the first piece's frames
    let mut cost = vec![0usize; n + 1];
    let mut take = vec![0usize; n + 1];
    for r in 1..=n {
        let mut best = (usize::MAX, big.min(r));
        for &b in sizes.iter().filter(|&&b| b > LEFT) {
            let c = if b >= r { b } else { b + cost[r - (b - LEFT)] };
            if c < best.0 || (c == best.0 && b.min(r) > best.1) { best = (c, b.min(r)); }
        }
        cost[r] = best.0;
        take[r] = best.1;
    }
    take[n]
}

pub struct Codec { pub weights: Weights, pub progs: Vec<CodecProg>, pub lm: Vec<CodecProg>, pub voc: Vec<CodecProg>, pub gpu_s: f64, pub max_slice_ms: f64 }

/// Streaming chunks (`Codec::decode_chunk`): the transformer reads LM_LEFT frames before a chunk, the
/// vocoder VOC_LEFT (its receptive field is about 11 frames: the convolutions' taps at each rate).
/// MEASURED against one 288-frame decode with the full voice context (qwen-codec --stream 4,16,L,V):
/// worst seam SNR 24.2 dB at LM_LEFT 72, 70.1 dB at 200 (2.67 vs 2.43 GPU s); VOC_LEFT 4 drops a
/// seam to 14.1 dB, 8 holds. At 260 the LM's first slice overran the 50 ms ceiling.
pub const LM_LEFT: usize = 200;
pub const VOC_LEFT: usize = 8;

impl Codec {
    /// `split`: the split GEMM form (needs the matrix units, caps.has_k1()), else f32 FMA.
    pub fn load(dev: &mut Device, blob_path: &Path, buckets: &[u32], slice_ms: f64, split: bool) -> Result<Codec, Error> {
        let weights = Weights::load(dev, blob_path, split)?;
        let progs = Self::bucket_progs(dev, &weights, buckets, slice_ms, Part::Whole)?;
        Ok(Codec { weights, progs, lm: Vec::new(), voc: Vec::new(), gpu_s: 0.0, max_slice_ms: 0.0 })
    }
    fn bucket_progs(dev: &mut Device, weights: &Weights, buckets: &[u32], slice_ms: f64, part: Part) -> Result<Vec<CodecProg>, Error> {
        let mut progs = Vec::new();
        let mut b = buckets.to_vec();
        b.sort();
        for f in b {
            let t0 = std::time::Instant::now();
            let mut p = build_part(dev, weights, f, part)?;
            let tb = t0.elapsed().as_secs_f64();
            p.prog.calibrate(dev, slice_ms)?;
            profile(f, &p.prog, tb, t0.elapsed().as_secs_f64());
            progs.push(p);
        }
        Ok(progs)
    }
    /// The streaming programs: chunks of up to `max_chunk` frames after up to `lm_left` frames, the
    /// vocoder in buckets `voc`.
    pub fn load_stream(&mut self, dev: &mut Device, lm_left: u32, max_chunk: u32, voc: &[u32], slice_ms: f64) -> Result<(), Error> {
        // the transformer over LM_LEFT + a chunk packs to half the budget: at the full budget its first
        // slice MEASURED 52 and 62 ms (3.3 to 3.9 times its calibration) on 2 of 10 warm requests with
        // nothing else on the GPU, over the 50 ms ceiling, and the request failed busy mid-stream
        self.lm = Self::bucket_progs(dev, &self.weights, &[lm_left + max_chunk], slice_ms * 0.5, Part::Lm)?;
        self.voc = Self::bucket_progs(dev, &self.weights, voc, slice_ms, Part::Voc)?;
        Ok(())
    }
    fn note(&mut self, st: &RunStats) { self.gpu_s += st.gpu_s; self.max_slice_ms = self.max_slice_ms.max(st.max_slice_ms()); }

    /// Samples of `codes` (a streaming chunk) decoded after the frames `before` (the voice prompt's
    /// codes, then the sentence's codes so far): the transformer over `lm_left` frames before it, the
    /// vocoder over `voc_left` of them (their samples dropped).
    pub fn decode_chunk(&mut self, dev: &mut Device, before: &[[u32; Q]], codes: &[[u32; Q]], lm_left: usize, voc_left: usize) -> Result<Vec<f32>, Error> {
        let la = lm_left.min(before.len());
        let mut a: Vec<[u32; Q]> = before[before.len() - la..].to_vec();
        a.extend_from_slice(codes);
        let pa = self.lm.iter().position(|p| p.frames as usize >= a.len()).ok_or_else(|| Error::Plan(format!("codec: no transformer program of {} frames", a.len())))?;
        let rows = self.weights.rvq(&a)?;
        let (y, st) = self.lm[pa].run(dev, &rows)?;
        self.note(&st);
        let lb = voc_left.min(la);
        let nb = lb + codes.len();
        let pb = self.voc.iter().position(|p| p.frames as usize >= nb).ok_or_else(|| Error::Plan(format!("codec: no vocoder program of {nb} frames")))?;
        let (w, st) = self.voc[pb].run(dev, &y[(a.len() - nb) * LAT..])?;
        self.note(&st);
        Ok(w[lb * UPSAMPLE..].to_vec())
    }
    /// Samples of `codes` decoded after `context` frames (their samples dropped), in pieces of at most
    /// the largest bucket, each after LEFT frames of the codes before it.
    pub fn decode(&mut self, dev: &mut Device, context: &[[u32; Q]], codes: &[[u32; Q]]) -> Result<Vec<f32>, Error> { self.decode_left(dev, context, codes, LEFT) }

    /// `decode` with `left` frames of context (the first piece at most `left` of `context`).
    pub fn decode_left(&mut self, dev: &mut Device, context: &[[u32; Q]], codes: &[[u32; Q]], left: usize) -> Result<Vec<f32>, Error> {
        let maxb = self.progs.last().ok_or_else(|| Error::Plan("codec: no programs".into()))?.frames as usize;
        if maxb <= LEFT || maxb <= left.min(context.len()) { return Err(Error::Plan("codec: buckets must exceed the context".into())); }
        let mut all: Vec<[u32; Q]> = context[context.len().saturating_sub(left)..].to_vec();
        let ctx0 = all.len();
        all.extend_from_slice(codes);
        let mut out = Vec::with_capacity(codes.len() * UPSAMPLE);
        let sizes: Vec<usize> = self.progs.iter().map(|p| p.frames as usize).collect();
        let mut start = ctx0;
        while start < all.len() {
            let c0 = if start == ctx0 { 0 } else { start - LEFT };
            let end = (c0 + first_piece(&sizes, all.len() - c0)).min(all.len());
            let rows = self.weights.rvq(&all[c0..end])?;
            let n = end - c0;
            let p = self.progs.iter().find(|p| p.frames as usize >= n).unwrap();
            let (w, st) = p.run(dev, &rows)?;
            self.note(&st);
            out.extend_from_slice(&w[(start - c0) * UPSAMPLE..]);
            start = end;
        }
        Ok(out)
    }
    pub fn free(self, dev: &mut Device) { for p in self.progs.into_iter().chain(self.lm).chain(self.voc) { p.free(dev); } self.weights.free(dev); }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn piece_plan() {
        let b = [64, 160];
        assert_eq!(first_piece(&b, 50), 50);
        assert_eq!(first_piece(&b, 64), 64);
        // 25 + 48 frames: 64 + 64 bucket frames, not one 160
        assert_eq!(first_piece(&b, 73), 64);
        assert_eq!(first_piece(&b, 103), 64);
        assert_eq!(first_piece(&b, 120), 120);
        assert_eq!(first_piece(&b, 300), 160);
        // every plan covers the frames: walk it
        for n in 26..400 {
            let (mut r, mut runs) = (n, 0);
            loop { let p = first_piece(&b, r); runs += 1; if p >= r { break; } r -= p - LEFT; }
            assert!(runs < 20, "{n}");
        }
        for n in ["pre.w", "l0.qkv", "l7.down", "up1.pw2", "b3.t", "b0.u2.c1"] { assert!(gemm_weight(n), "{n}"); }
        for n in ["up0.dw", "fin.w", "b0.s", "b0.u0.s1", "l0.n1", "norm", "pre.b"] { assert!(!gemm_weight(n), "{n}"); }
    }
}
