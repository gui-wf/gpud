//! granite-embedding-107m-multilingual (the model spirivia-embed serves for the library's "by meaning"
//! tier: nix/models.nix `granite-107m`, fp32 ONNX, pooling "cls", max 512 tokens): text embeddings on
//! the GPU, one static program per bucket (B texts x L tokens).
//!
//! The model is XLM-RoBERTa shaped: 6 post-LN layers, width 384, 12 heads of 32, FFN 1536 (erf GELU),
//! LayerNorm eps 1e-12, RoBERTa positions (index + 2). The embedding is the last hidden state of the
//! first token (CLS), L2-normalised, exactly what spirivia-embed's `cls` pooling computes.
//!
//! Program (rows = batch-major tokens):
//! - K10 EMBED: f16 word row + f16 (position + token type 0) row, f32 out;
//! - K4 LayerNorm (f32 in, f32 out: the residual stream), eltwise convert to f16 (the GEMM input);
//! - per layer: K1 fused q|k|v (bias, f16 out), K5a with key lengths (padded keys never visited),
//!   K1 out + bias + residual (f32), K4, convert, K1 fc1 + bias + GELU (f16), K1 fc2 + bias +
//!   residual (f32), K4, convert;
//! - the last layer runs past attention on the CLS rows only (K10 ROWGATHER of their residual rows,
//!   attention with one query per text): nothing else reaches the output;
//! - K12 L2 normalise, f32 out.
//!
//! Invariance: every op is row-independent except attention, which never visits keys at or beyond the
//! text's length, so a text's embedding does not depend on the bucket, its slot or its neighbours (T4).

use crate::blob::{self, Blob, Format};
use crate::ops::{self, GemmKernel};
use crate::plan::{Bucket, Builder, Kind, Program, RunStats, T};
use crate::vk::*;
use crate::{Backend, Error};
use std::collections::BTreeMap;
use std::path::Path;

pub const D: u32 = 384;
pub const HEADS: u32 = 12;
pub const HD: u32 = 32;
pub const FF: u32 = 1536;
pub const LAYERS: usize = 6;
pub const VOCAB: u32 = 250002;
pub const NPOS: u32 = 514;
pub const MAX_TOKENS: u32 = 512;
pub const EPS: f32 = 1e-12;
pub const PAD_ID: u32 = 1;
/// Token lengths of the buckets (a text runs in the smallest that holds it).
pub const BUCKET_LEN: [u32; 6] = [16, 32, 64, 128, 256, 512];
pub const BUCKET_BATCH: [u32; 7] = [1, 2, 4, 8, 16, 32, 64];
/// Most token rows one program holds (arena and slice sizes stay small).
pub const MAX_ROWS: u32 = 4096;
/// Slice target in ms of GPU time per submission (the wav2vec2 track MEASURED packed slices up to 7x
/// their calibrated sum on the shared GPU, so the target sits far under the 50 ms ceiling).
pub const SLICE_MS: f64 = 4.0;

/// The precision plan (its name enters `Backend`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Precision {
    /// f16 weights and f16 storage of every GEMM / attention input (f32 math, f32 residual stream, LN, output).
    F16Store,
    /// f32 weights and activations everywhere: K2 FMA GEMMs on f32, f32 q/k/v, f32 embedding tables.
    F32,
}
impl Precision {
    pub fn name(self) -> &'static str { match self { Precision::F16Store => "granite-f16store-f32math-v1", Precision::F32 => "granite-f32-v1" } }
    pub fn parse(s: &str) -> Option<Precision> { match s { "f16" => Some(Precision::F16Store), "f32" => Some(Precision::F32), _ => None } }
    /// Does this plan read blob entry `name`?
    fn reads(self, name: &str) -> bool {
        let wide = name.ends_with("32");
        let narrow = name == "word" || name == "pos" || name.ends_with(".w");
        match self { Precision::F16Store => !wide, Precision::F32 => !narrow }
    }
}
pub const POOLING: &str = "cls-l2";

pub fn buckets() -> Vec<Bucket> {
    let mut v = Vec::new();
    for &b in &BUCKET_BATCH { for &l in &BUCKET_LEN { if b * l <= MAX_ROWS { v.push(Bucket { rows: b, len: l }); } } }
    v
}

// ------------------------------------------------------------------------------------------- packing

/// Pack the tensors exported from the production ONNX (tools/granite_ref.py `export`, HF names, Linear
/// weights [out, in]) into a weight blob: matrices and the word table f16 rows, q|k|v fused into one
/// [1152, 384] matrix, the position table with token type 0 added in f32 before f16 storage; biases and
/// LayerNorm parameters f32.
pub fn pack(safetensors: &Path, out: &Path) -> Result<Vec<blob::Entry>, Error> {
    let file = std::fs::File::open(safetensors)?;
    let map = unsafe { memmap2::Mmap::map(&file)? };
    let st = safetensors::SafeTensors::deserialize(&map).map_err(|e| Error::Blob(e.to_string()))?;
    pack_from(|n: &str| -> Result<(Vec<u64>, Vec<f32>), Error> {
        let t = st.tensor(n).map_err(|e| Error::Blob(format!("{n}: {e}")))?;
        Ok((t.shape().iter().map(|x| *x as u64).collect(), blob::tensor_f32(&t)?))
    }, out)
}

/// Pack options: they enter the blob's content address.
pub const PACK_OPTIONS: &str = "granite-embedding-107m f16rows+f32 v1";

/// Pack the production ONNX itself (what tools/granite_ref.py `export` writes, taken in process):
/// each MatMul's initializer weight [in, out] transposed to the torch Linear layout [out, in] under its
/// HF name (from the node's output path), every other named initializer as is.
pub fn pack_onnx(onnx_path: &Path, out: &Path) -> Result<Vec<blob::Entry>, Error> {
    let g = crate::onnx::read(&std::fs::read(onnx_path)?)?;
    let mut t: BTreeMap<String, (Vec<u64>, Vec<f32>)> = BTreeMap::new();
    for n in &g.nodes {
        let (Some(w), Some(o)) = (n.inputs.get(1), n.outputs.first()) else { continue };
        let Some(x) = (n.op == "MatMul").then(|| g.init.get(w)).flatten() else { continue };
        let [k, m] = x.dims[..] else { return Err(Error::Blob(format!("{w}: MatMul weight {:?}", x.dims))) };
        let parts: Vec<&str> = o.trim_matches('/').split('/').collect();
        let name = format!("{}.weight", parts[..parts.len().saturating_sub(1)].join("."));
        let (k, m) = (k as usize, m as usize);
        let mut tr = vec![0f32; k * m];
        for i in 0..k { for j in 0..m { tr[j * k + i] = x.data[i * m + j]; } }
        t.insert(name, (vec![m as u64, k as u64], tr));
    }
    for (k, v) in &g.init { if !k.starts_with("onnx::") { t.insert(k.clone(), (v.dims.clone(), v.data.clone())); } }
    pack_from(|n: &str| t.get(n).cloned().ok_or_else(|| Error::Blob(format!("{}: no tensor {n}", onnx_path.display()))), out)
}

fn pack_from(get: impl Fn(&str) -> Result<(Vec<u64>, Vec<f32>), Error>, out: &Path) -> Result<Vec<blob::Entry>, Error> {
    let mut ts: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
    let (ws, w) = get("embeddings.word_embeddings.weight")?;
    if ws != [VOCAB as u64, D as u64] { return Err(Error::Blob(format!("word table {ws:?}"))); }
    ts.push(("word".into(), ws, w));
    let (ps, pos) = get("embeddings.position_embeddings.weight")?;
    let (_, ty) = get("embeddings.token_type_embeddings.weight")?;
    if ps != [NPOS as u64, D as u64] { return Err(Error::Blob(format!("position table {ps:?}"))); }
    let posty: Vec<f32> = pos.iter().enumerate().map(|(i, x)| x + ty[i % D as usize]).collect();
    ts.push(("pos".into(), ps, posty));
    for (a, b) in [("embeddings.LayerNorm.weight", "emb.g"), ("embeddings.LayerNorm.bias", "emb.beta")] { let (s, v) = get(a)?; ts.push((b.into(), s, v)); }
    for i in 0..LAYERS {
        let p = format!("encoder.layer.{i}.");
        let mut qw = Vec::new();
        let mut qb = Vec::new();
        for n in ["query", "key", "value"] {
            let (s, v) = get(&format!("{p}attention.self.{n}.weight"))?;
            if s != [D as u64, D as u64] { return Err(Error::Blob(format!("{n} {s:?}"))); }
            qw.extend(v);
            qb.extend(get(&format!("{p}attention.self.{n}.bias"))?.1);
        }
        ts.push((format!("L{i}.qkv.w"), vec![3 * D as u64, D as u64], qw));
        ts.push((format!("L{i}.qkv.b"), vec![3 * D as u64], qb));
        for (a, b) in [("attention.output.dense", "o"), ("intermediate.dense", "fc1"), ("output.dense", "fc2")] {
            let (s, v) = get(&format!("{p}{a}.weight"))?;
            ts.push((format!("L{i}.{b}.w"), s, v));
            let (s, v) = get(&format!("{p}{a}.bias"))?;
            ts.push((format!("L{i}.{b}.b"), s, v));
        }
        for (a, b) in [("attention.output.LayerNorm", "ln1"), ("output.LayerNorm", "ln2")] {
            let (s, v) = get(&format!("{p}{a}.weight"))?;
            ts.push((format!("L{i}.{b}.g"), s, v));
            let (s, v) = get(&format!("{p}{a}.bias"))?;
            ts.push((format!("L{i}.{b}.beta"), s, v));
        }
    }
    // the F32 plan's copies of every matrix and table, f32
    let wide: Vec<(String, Vec<u64>, Vec<f32>)> = ts.iter().filter(|(_, s, _)| s.len() == 2).map(|(n, s, v)| (format!("{n}32"), s.clone(), v.clone())).collect();
    ts.extend(wide);
    blob::write(out, &ts, |name, shape| Some(if shape.len() == 2 && !name.ends_with("32") { Format::F16Rows } else { Format::F32 }))
}

/// The checkpoint's weights in device memory (GTT), shared by every bucket's program.
pub struct Weights { bufs: BTreeMap<String, Buffer>, pub address: [u8; 32], pub precision: Precision }

impl Weights {
    /// Upload what the plan reads (the other plan's copies stay on disk).
    pub fn load(dev: &mut Device, b: &Blob, precision: Precision) -> Result<Weights, Error> {
        let mut bufs = BTreeMap::new();
        for name in b.entries.keys() { if precision.reads(name) { bufs.insert(name.clone(), b.upload(dev, name, Residence::Gtt)?); } }
        if !bufs.contains_key(if precision == Precision::F32 { "word32" } else { "word" }) { return Err(Error::Blob(format!("blob lacks the {} tables: repack", precision.name()))); }
        Ok(Weights { bufs, address: b.index_hash, precision })
    }
    fn t(&self, b: &mut Builder, name: &str) -> Result<T, Error> {
        let buf = self.bufs.get(name).ok_or_else(|| Error::Blob(format!("weights lack {name}")))?;
        Ok(b.external(name, Kind::Weight, Device::handle(buf)))
    }
    pub fn bytes(&self) -> u64 { self.bufs.values().map(|b| b.bytes).sum() }
    pub fn free(self, dev: &mut Device) { for (_, b) in self.bufs { dev.free(b); } }
}

// -------------------------------------------------------------------------------------------- program

/// A tensor read back for T1 (built with `taps`): f32 rows of D, `rows_per_batch` per slot.
#[derive(Clone, Debug)]
pub struct Tap { pub name: String, pub t: T, pub rows_per_batch: u32 }

pub struct GraniteProgram {
    pub prog: Program,
    pub bucket: Bucket,
    ids: T,
    posn: T,
    klen: T,
    cls: T,
    out: T,
    pub taps: Vec<Tap>,
}

const ACT_NONE: u32 = 0;
const ACT_GELU: u32 = 1;

/// The K1 variant: blocked WMMA 2x2 tiles, 2x2 subgroups, 2 k-steps per stage (MEASURED fastest at
/// encoder shapes in the core bench).
/// The F32 plan's GEMM: K2 scalar FMA on f32 A and B, 4x4 outputs per thread, sequential k.
fn k1(pr: Precision, act: u32, res: bool, out32: bool) -> GemmKernel {
    if pr == Precision::F32 {
        return GemmKernel::Fma(GemmFmaSpec { TM: 4, TN: 4, PARTS: fma_parts(), ACT: act, HAS_BIAS: true, HAS_RES: res, RES_FIRST: false, OUT_F32: true, RES_F32: true, A_F32: true, B_F32: true, GT: 0 });
    }
    GemmKernel::WmmaBlk(GemmWmmaBlkSpec { WG_X: 128, SG: 32, WM: 2, WN: 2, SGM: 2, SGN: 2, ACT: act, HAS_BIAS: true, HAS_RES: res, RES_FIRST: false, OUT_F32: out32, RES_F32: true, KSTEPS: 2, A_SPLIT: false, B_SPLIT: false, DIRECT_C: false, EPI8: false, A_CONV: false })
}

fn gp(m: u32, n: u32, k: u32) -> GemmFmaPush { GemmFmaPush { M: m, N: n, K: k, lda: k, ldb: k, ldc: n, ldr: n, sa: 0, sb: 0, sc: 0, sr: 0, alpha: 1.0 } }

struct Ctx<'a> { b: Builder, w: &'a Weights, pr: Precision }
impl Ctx<'_> {
    fn wt(&mut self, name: &str) -> Result<T, Error> { self.w.t(&mut self.b, name) }
    #[allow(clippy::too_many_arguments)]
    fn gemm(&mut self, label: &str, wname: &str, act: u32, out32: bool, p: GemmFmaPush, a: T, c: T, res: Option<T>) -> Result<(), Error> {
        let w = self.wt(&format!("{wname}.w{}", if self.pr == Precision::F32 { "32" } else { "" }))?;
        let bias = self.wt(&format!("{wname}.b"))?;
        ops::gemm(&mut self.b, label, k1(self.pr, act, res.is_some(), out32), p, 1, a, w, c, Some(bias), res)
    }
    /// LayerNorm of f32 rows into f32 (the residual stream) and its f16 copy (the next GEMM's input).
    fn ln(&mut self, label: &str, rows: u32, x: T, y32: T, y16: Option<T>, g: &str) -> Result<(), Error> {
        let (gm, bt) = (self.wt(&format!("{g}.g"))?, self.wt(&format!("{g}.beta"))?);
        ops::norm(&mut self.b, label, NormSpec { WG_X: 128, MODE: 0, IN_F32: true, OUT_F32: true }, NormPush { rows, W: D, ldi: D, ldo: D, gridx: 0, eps: EPS }, x, y32, Some(gm), Some(bt))?;
        let Some(y16) = y16 else { return Ok(()) };
        ops::eltwise(&mut self.b, &format!("{label}.f16"), EltwiseSpec { OP: 11, IN_F32: true, OUT_F32: false }, EltwisePush { n: rows * D, rows: 0, cols: 0, is0: 0, is1: 0, os0: 0, os1: 0 }, y32, None, y16)
    }
}

pub fn build(dev: &mut Device, w: &Weights, bucket: Bucket, taps: bool) -> Result<GraniteProgram, Error> {
    let pr = w.precision;
    let f32p = pr == Precision::F32;
    let ea: u64 = if f32p { 4 } else { 2 };
    let (bsz, l) = (bucket.rows, bucket.len);
    if l > MAX_TOKENS { return Err(Error::Plan(format!("bucket length {l} > {MAX_TOKENS}"))); }
    let rows = bsz * l;
    let mut cx = Ctx { b: Builder::new(), w, pr };
    let mut tap_list = Vec::new();
    let mut res32 = |b: &mut Builder, name: &str, rpb: u32, tap: bool| -> T {
        let bytes = (bsz * rpb * D) as u64 * 4;
        if taps && tap {
            let t = b.tensor(name, Kind::Output, bytes);
            tap_list.push(Tap { name: name.into(), t, rows_per_batch: rpb });
            t
        } else { b.tensor(name, Kind::Intermediate, bytes) }
    };
    let ids = cx.b.tensor("ids", Kind::Input, rows as u64 * 4);
    let posn = cx.b.tensor("positions", Kind::Input, rows as u64 * 4);
    let klen = cx.b.tensor("klen", Kind::Input, bsz as u64 * 4);
    let cls = cx.b.tensor("cls", Kind::Input, bsz as u64 * 4);
    // GEMM and attention inputs: f16 in the F16Store plan, f32 in the F32 plan
    let a16 = |b: &mut Builder, name: &str, r: u32, c: u32| b.tensor(name, Kind::Intermediate, (r * c) as u64 * ea);
    // embeddings
    let x0 = cx.b.tensor("emb.x", Kind::Intermediate, rows as u64 * D as u64 * 4);
    if f32p {
        // exact row copies of the f32 tables, then word + (position + type 0) in f32
        let (word, pos) = (cx.wt("word32")?, cx.wt("pos32")?);
        let xw = cx.b.tensor("emb.word", Kind::Intermediate, rows as u64 * D as u64 * 4);
        let xp = cx.b.tensor("emb.pos", Kind::Intermediate, rows as u64 * D as u64 * 4);
        let rg = GatherSpec { MODE: 3, HAS_POS: false, OUT_F32: true };
        ops::gather(&mut cx.b, "emb.word", rg, GatherPush { R: rows, W: D, CTX: 0, lds: D, ldd: D }, word, xw, ids, None, None, None, VOCAB as u64, 0)?;
        ops::gather(&mut cx.b, "emb.pos", rg, GatherPush { R: rows, W: D, CTX: 0, lds: D, ldd: D }, pos, xp, posn, None, None, None, NPOS as u64, 0)?;
        ops::eltwise(&mut cx.b, "emb.add", EltwiseSpec { OP: 20, IN_F32: true, OUT_F32: true }, EltwisePush { n: rows * D, rows: 0, cols: 0, is0: 0, is1: 0, os0: 0, os1: 0 }, xw, Some(xp), x0)?;
    } else {
        let (word, pos) = (cx.wt("word")?, cx.wt("pos")?);
        ops::gather(&mut cx.b, "emb.gather", GatherSpec { MODE: 0, HAS_POS: true, OUT_F32: true }, GatherPush { R: rows, W: D, CTX: NPOS, lds: D, ldd: D }, word, x0, ids, Some(posn), None, Some(pos), VOCAB as u64, 0)?;
    }
    let mut h = res32(&mut cx.b, "emb", l, true);
    let mut h16 = if f32p { h } else { a16(&mut cx.b, "emb.h16", rows, D) };
    cx.ln("emb.ln", rows, x0, h, (!f32p).then_some(h16), "emb")?;
    let attn = AttnBidirSpec { WG_X: 64, D: HD, KC: 32, OUT_F32: f32p, HAS_KLEN: true, QKV_F32: f32p, CHUNK_ACC: false };
    let scale = 1.0 / (HD as f32).sqrt();
    let q3 = 3 * D;
    for i in 0..LAYERS {
        let p = |s: &str| format!("L{i}.{s}");
        let last = i == LAYERS - 1;
        let qkv = a16(&mut cx.b, &p("qkv"), rows, q3);
        cx.gemm(&p("qkv.gemm"), &p("qkv"), ACT_NONE, f32p, gp(rows, q3, D), h16, qkv, None)?;
        // rows past attention: every token, or (last layer) the CLS row of each text
        let (r2, tq) = if last { (bsz, 1) } else { (rows, l) };
        let ao = a16(&mut cx.b, &p("attn"), r2, D);
        ops::attn_bidir_at(&mut cx.b, &p("attn"), attn,
            AttnBidirPush { Tq: tq, Tk: l, q_st: q3, q_sh: HD, q_sb: l * q3, k_st: q3, k_sh: HD, k_sb: l * q3, v_st: q3, v_sh: HD, v_sb: l * q3, o_st: D, o_sh: HD, o_sb: tq * D, scale },
            bsz, HEADS, (qkv, 0), (qkv, D as u64), (qkv, 2 * D as u64), (ao, 0), Some(klen))?;
        let hres = if last {
            let hc = cx.b.tensor(&p("cls.res"), Kind::Intermediate, bsz as u64 * D as u64 * 4);
            ops::gather(&mut cx.b, &p("cls.gather"), GatherSpec { MODE: 3, HAS_POS: false, OUT_F32: true }, GatherPush { R: bsz, W: D, CTX: 0, lds: D, ldd: D }, h, hc, cls, None, None, None, rows as u64, 0)?;
            hc
        } else { h };
        let hm = cx.b.tensor(&p("o.x"), Kind::Intermediate, r2 as u64 * D as u64 * 4);
        cx.gemm(&p("o.gemm"), &p("o"), ACT_NONE, true, gp(r2, D, D), ao, hm, Some(hres))?;
        let h1 = res32(&mut cx.b, &format!("attn{i}"), if last { 1 } else { l }, !last);
        let h1_16 = if f32p { h1 } else { a16(&mut cx.b, &p("h1.16"), r2, D) };
        cx.ln(&p("ln1"), r2, hm, h1, (!f32p).then_some(h1_16), &p("ln1"))?;
        let f1 = a16(&mut cx.b, &p("fc1"), r2, FF);
        cx.gemm(&p("fc1.gemm"), &p("fc1"), ACT_GELU, f32p, gp(r2, FF, D), h1_16, f1, None)?;
        let hf = cx.b.tensor(&p("fc2.x"), Kind::Intermediate, r2 as u64 * D as u64 * 4);
        cx.gemm(&p("fc2.gemm"), &p("fc2"), ACT_NONE, true, gp(r2, D, FF), f1, hf, Some(h1))?;
        h = res32(&mut cx.b, &format!("layer{i}"), if last { 1 } else { l }, true);
        let next16 = if last || f32p { h16 = h; None } else { h16 = a16(&mut cx.b, &p("h.16"), r2, D); Some(h16) };
        cx.ln(&p("ln2"), r2, hf, h, next16, &p("ln2"))?;
    }
    let mut b = cx.b;
    let out = b.tensor("embedding", Kind::Output, bsz as u64 * D as u64 * 4);
    ops::pool(&mut b, "l2", PoolSpec { MODE: 2, IN_F32: true, OUT_F32: true, UNBIASED: 0 }, PoolPush { B: bsz, C: D, T: 1, sc: 1, st: 0, sb: D, n: 0, eps: 1e-12, lsh: 0, nb2: 0, sb2: 0 }, h, out, None)?;
    let prog = b.finish(dev)?;
    Ok(GraniteProgram { prog, bucket, ids, posn, klen, cls, out, taps: tap_list })
}

impl GraniteProgram {
    /// Write texts (token ids) into slots (None: an empty slot), run, return each filled slot's embedding.
    pub fn run(&self, dev: &mut Device, slots: &[Option<&[u32]>]) -> Result<(Vec<Option<Vec<f32>>>, RunStats), Error> { self.run_mut(dev, slots, None) }

    /// `run` with a mutation control for T4: the key lengths of two slots written swapped.
    pub fn run_mut(&self, dev: &mut Device, slots: &[Option<&[u32]>], swap_lens: Option<(usize, usize)>) -> Result<(Vec<Option<Vec<f32>>>, RunStats), Error> {
        self.write_inputs(dev, slots, swap_lens)?;
        let st = self.prog.run(dev)?;
        let bytes = self.prog.read(dev, self.out, 0, self.bucket.rows as u64 * D as u64 * 4)?;
        let all: Vec<f32> = bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let out = slots.iter().enumerate().map(|(i, s)| s.map(|_| all[i * D as usize..(i + 1) * D as usize].to_vec())).collect();
        Ok((out, st))
    }

    pub fn write_inputs(&self, dev: &mut Device, slots: &[Option<&[u32]>], swap_lens: Option<(usize, usize)>) -> Result<(), Error> {
        let (bsz, l) = (self.bucket.rows as usize, self.bucket.len as usize);
        if slots.len() != bsz { return Err(Error::Input(format!("{} slots for a batch of {bsz}", slots.len()))); }
        let mut ids = vec![PAD_ID; bsz * l];
        let mut pos = vec![PAD_ID; bsz * l];
        let mut lens = vec![0u32; bsz];
        for (i, s) in slots.iter().enumerate() {
            if let Some(s) = s {
                if s.is_empty() || s.len() > l { return Err(Error::Input(format!("text of {} tokens in a bucket of {l}", s.len()))); }
                for (j, &t) in s.iter().enumerate() {
                    if t >= VOCAB { return Err(Error::Input(format!("token id {t} outside the vocabulary"))); }
                    ids[i * l + j] = t;
                    pos[i * l + j] = j as u32 + 2;
                }
                lens[i] = s.len() as u32;
            }
        }
        if let Some((a, b)) = swap_lens { lens.swap(a, b); }
        let cls: Vec<u32> = (0..bsz as u32).map(|i| i * l as u32).collect();
        let u = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        self.prog.write(dev, self.ids, 0, &u(&ids))?;
        self.prog.write(dev, self.posn, 0, &u(&pos))?;
        self.prog.write(dev, self.klen, 0, &u(&lens))?;
        self.prog.write(dev, self.cls, 0, &u(&cls))
    }

    /// Calibrate on the worst case: every slot a full-length text (attention time grows with key length).
    pub fn calibrate(&mut self, dev: &mut Device, slice_ms: f64) -> Result<RunStats, Error> {
        let full: Vec<u32> = (0..self.bucket.len).map(|j| 1000 + j).collect();
        let slots: Vec<Option<&[u32]>> = (0..self.bucket.rows).map(|_| Some(full.as_slice())).collect();
        self.write_inputs(dev, &slots, None)?;
        self.prog.calibrate(dev, slice_ms)
    }

    /// A tap's rows for slot `slot`, as f32.
    pub fn tap(&self, dev: &mut Device, name: &str, slot: usize, rows: u32) -> Result<Vec<f32>, Error> {
        let t = self.taps.iter().find(|t| t.name == name).ok_or_else(|| Error::Input(format!("no tap {name}")))?;
        let off = slot as u64 * t.rows_per_batch as u64 * D as u64 * 4;
        let bytes = self.prog.read(dev, t.t, off, rows.min(t.rows_per_batch) as u64 * D as u64 * 4)?;
        Ok(bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }

    pub fn free(self, dev: &mut Device) { self.prog.free(dev); }
}

// ------------------------------------------------------------------------------------------------ engine

/// spirivia-embed's tokenizer settings: tokenizer.json, no padding, truncation at 512.
pub fn tokenizer(model_dir: &Path) -> Result<tokenizers::Tokenizer, Error> {
    let mut t = tokenizers::Tokenizer::from_file(model_dir.join("tokenizer.json")).map_err(|e| Error::Input(e.to_string()))?;
    t.with_padding(None);
    t.with_truncation(Some(tokenizers::TruncationParams { max_length: MAX_TOKENS as usize, ..Default::default() })).map_err(|e| Error::Input(e.to_string()))?;
    Ok(t)
}

/// Texts to embeddings: weights resident, one calibrated program per bucket used (built on first use).
pub struct Granite {
    pub weights: Weights,
    progs: BTreeMap<Bucket, GraniteProgram>,
    pub tokenizer: tokenizers::Tokenizer,
    pub slice_ms: f64,
    /// GPU seconds of every run since creation (timestamps)
    pub gpu_s: f64,
    pub max_slice_ms: f64,
}

impl Granite {
    pub fn new(weights: Weights, tokenizer: tokenizers::Tokenizer, slice_ms: f64) -> Granite {
        Granite { weights, progs: BTreeMap::new(), tokenizer, slice_ms, gpu_s: 0.0, max_slice_ms: 0.0 }
    }

    pub fn program(&mut self, dev: &mut Device, bucket: Bucket) -> Result<&GraniteProgram, Error> {
        if !self.progs.contains_key(&bucket) {
            let mut p = build(dev, &self.weights, bucket, false)?;
            p.calibrate(dev, self.slice_ms)?;
            self.progs.insert(bucket, p);
        }
        Ok(&self.progs[&bucket])
    }

    pub fn bucket_len(n: usize) -> Result<u32, Error> {
        BUCKET_LEN.iter().copied().find(|&b| b as usize >= n).ok_or_else(|| Error::Input(format!("text of {n} tokens exceeds {MAX_TOKENS}")))
    }

    /// The batches `embed_ids` runs: texts longest first, grouped by bucket length, at most `batch` per
    /// batch (and `MAX_ROWS` tokens); each with its bucket and text indices.
    pub fn schedule(lens: &[usize], batch: u32) -> Result<Vec<(Bucket, Vec<usize>)>, Error> {
        let mut order: Vec<usize> = (0..lens.len()).collect();
        order.sort_by_key(|&i| (std::cmp::Reverse(lens[i]), i));
        let mut out = Vec::new();
        let mut i = 0;
        while i < order.len() {
            let l = Self::bucket_len(lens[order[i]])?;
            let bmax = BUCKET_BATCH.iter().copied().filter(|&b| b <= batch.max(1) && b * l <= MAX_ROWS).max().unwrap_or(1);
            // texts left of this bucket length, then the largest bucket batch they fill: no empty slots
            // (padding slots MEASURED +7% GPU-s on the committed passages at batch 64)
            let mut n = 1;
            while i + n < order.len() && Self::bucket_len(lens[order[i + n]])? == l { n += 1; }
            let bsz = BUCKET_BATCH.iter().copied().filter(|&b| b <= bmax && b as usize <= n).max().unwrap_or(1);
            let take: Vec<usize> = order[i..i + bsz as usize].to_vec();
            i += take.len();
            out.push((Bucket { rows: bsz, len: l }, take));
        }
        Ok(out)
    }

    pub fn warm(&mut self, dev: &mut Device, buckets: &[Bucket]) -> Result<(), Error> {
        for b in buckets { self.program(dev, *b)?; }
        Ok(())
    }

    pub fn tokenize(&self, texts: &[&str]) -> Result<Vec<Vec<u32>>, Error> {
        texts.iter().map(|t| self.tokenizer.encode(*t, true).map(|e| e.get_ids().to_vec()).map_err(|e| Error::Input(e.to_string()))).collect()
    }

    /// Embeddings of token-id sequences, in the batches of `schedule`; the bits do not depend on the grouping (T4).
    pub fn embed_ids(&mut self, dev: &mut Device, texts: &[Vec<u32>], batch: u32) -> Result<Vec<Vec<f32>>, Error> {
        let lens: Vec<usize> = texts.iter().map(|t| t.len()).collect();
        let mut out: Vec<Option<Vec<f32>>> = vec![None; texts.len()];
        for (bucket, take) in Self::schedule(&lens, batch)? {
            let p = self.program(dev, bucket)?;
            let mut slots: Vec<Option<&[u32]>> = take.iter().map(|&j| Some(texts[j].as_slice())).collect();
            slots.resize(bucket.rows as usize, None);
            let (r, st) = p.run(dev, &slots)?;
            self.gpu_s += st.gpu_s;
            self.max_slice_ms = self.max_slice_ms.max(st.max_slice_ms());
            for (k, &j) in take.iter().enumerate() { out[j] = r[k].clone(); }
        }
        Ok(out.into_iter().map(|x| x.expect("every text scheduled")).collect())
    }

    /// spirivia-embed's `embed` for granite (no prefixes): tokenize, run, CLS + L2.
    pub fn embed(&mut self, dev: &mut Device, texts: &[&str], batch: u32) -> Result<Vec<Vec<f32>>, Error> {
        let ids = self.tokenize(texts)?;
        self.embed_ids(dev, &ids, batch)
    }

    /// The identity of every result: weights, precision plan, pooling, every pipeline of the programs built.
    pub fn backend(&self, dev: &Device) -> Backend {
        let pipes: Vec<&Pipeline> = self.progs.values().flat_map(|p| p.prog.pipelines()).collect();
        Backend::derive(&self.weights.address, self.weights.precision.name(), POOLING, &pipes, dev.facts())
    }

    pub fn free(self, dev: &mut Device) {
        for (_, p) in self.progs { p.free(dev); }
        self.weights.free(dev);
    }
}

/// K-runs of the F32 plan's K2 GEMMs, added in order (GRANITE_FMA_PARTS overrides, for the A/B measure).
/// 24 MEASURED: T1 taps over 1.25x the f32 emulation 72 (1 part) -> 16 (8) -> 14 (24), GPU-s +10%; CPU-s equal.
fn fma_parts() -> u32 { std::env::var("GRANITE_FMA_PARTS").ok().and_then(|s| s.parse().ok()).unwrap_or(24) }
