//! Qwen3-TTS-12Hz-0.6B-Base (Qwen/Qwen3-TTS-12Hz-0.6B-Base, Apache-2.0): the DJ voice. Text and a
//! cloned voice prompt to 16 codebooks of codec codes at 12.5 frames per second; `qwen_codec` turns
//! the codes into 24 kHz audio.
//!
//! Architecture (the checkpoint's config.json and qwen_tts/core/models/modeling_qwen3_tts.py agree):
//! - talker: a 28-layer Qwen3 decoder, width 1024, 16 query heads and 8 KV heads of 128 (GQA), a
//!   per-head RMSNorm on q and k before RoPE, SwiGLU FFN 3072, RMSNorm eps 1e-6, RoPE theta 1e6 on all
//!   128 dims. Its M-RoPE (sections 24/20/20, interleaved) is plain RoPE here: TTS positions are the
//!   same in all three sections (get_rope_index), so every section reads the same angle. Head: 3072
//!   codec ids (the first codebook, 2048 codes, plus control ids).
//! - code predictor: 5 more Qwen3 layers of the same shape, run 16 steps per frame over a 16-row cache
//!   of its own: step 0 reads the talker's final hidden row, step s >= 1 the embedding of code s - 1,
//!   and steps 1..15 give codes 1..15 through 15 heads [2048, 1024].
//! - the talker's next input is the sum of the frame's 16 code embeddings plus the next trailing text
//!   row (or tts_pad once the text is spent): `generate` in the reference, streaming mode.
//!
//! Weights: every matrix f16 rows (the checkpoint is bf16; f16 holds every bf16 value of the normal
//! range exactly), norms f32, the 16 codec embedding tables one f16 table [3072 + 15 x 2048, 1024]
//! (device, read by the sampler; the host reads it too for the prompt rows). The text embedding
//! [151936, 2048] stays f16 on the host, and its projection (2048 -> 2048 SiLU -> 1024, biases) runs on
//! the host in f32 from f32 weights: one row per text token of the prompt, a few hundred MFLOP.
//!
//! Programs (gemv_rows on R rows, one weight read shared by every row):
//! - prefill, P rows of one or more sequences: the talker layers only (KV rows), no head.
//! - frame, R rows (one per sequence, row r = slot r): the talker step, its head and the sampler for
//!   code 0, then the 16 predictor steps and the samplers for codes 1..15, and the next talker input
//!   built in place. One run per frame, no host round trip inside; the host reads the 16 codes.
//!
//! Sampling on the device (K21 SAMPLE): the reference's logits processors in its order (repetition
//! penalty 1.05 on the talker's earlier first codes, the control ids 2048..3071 except EOS suppressed,
//! EOS too for the first two frames), then greedy (temperature 0, the oracle) or top-k 50 at the row's
//! temperature, keyed by (seed, frame, codebook): a seeded request repeats exactly.

use crate::blob::{self, Blob, Format};
use crate::ops;
use crate::plan::{Builder, Kind, Program, RunStats, T};
use crate::vk::*;
use crate::Error;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub const D: usize = 1024;
pub const HQ: usize = 16;
pub const HKV: usize = 8;
pub const HD: usize = 128;
pub const QW: usize = HQ * HD;
pub const KW: usize = HKV * HD;
pub const QKV: usize = QW + 2 * KW;
pub const FF: usize = 3072;
pub const TLAYERS: usize = 28;
pub const PLAYERS: usize = 5;
/// Talker vocabulary (codebook 0 plus control ids) and a predictor codebook.
pub const VT: usize = 3072;
pub const VP: usize = 2048;
pub const GROUPS: usize = 16;
pub const TEXT_D: usize = 2048;
pub const TEXT_VOCAB: usize = 151936;
/// Rows of the shared codec embedding table: the talker's, then the predictor's 15.
pub const EMB_ROWS: usize = VT + (GROUPS - 1) * VP;
/// Talker cache rows per sequence (the last is the padding rows' scratch row, never live).
pub const CTX: usize = 640;
/// Predictor cache rows per sequence.
pub const PCTX: usize = 16;
/// Sequences in flight at once (frame programs exist for 1..=SLOTS rows).
pub const SLOTS: usize = 4;
/// Prefill rows per run.
pub const PREFILL_ROWS: u32 = 16;
pub const EPS: f32 = 1e-6;
pub const ROPE_THETA: f64 = 1e6;
pub const ATTN_SCALE: f32 = 0.088388346; // 128^-0.5 in f32
pub const TOP_K: u32 = 50;
pub const REP_PENALTY: f32 = 1.05;
pub const TEMPERATURE: f32 = 0.9;

pub const CODEC_PAD: u32 = 2148;
pub const CODEC_BOS: u32 = 2149;
pub const CODEC_EOS: u32 = 2150;
pub const CODEC_THINK: u32 = 2154;
pub const CODEC_NOTHINK: u32 = 2155;
pub const CODEC_THINK_BOS: u32 = 2156;
pub const CODEC_THINK_EOS: u32 = 2157;
pub const TTS_PAD: u32 = 151671;
pub const TTS_BOS: u32 = 151672;
pub const TTS_EOS: u32 = 151673;

/// config.json `codec_language_id`; None is "auto" (no language row).
pub fn language_id(lang: &str) -> Result<Option<u32>, Error> {
    let l = lang.to_ascii_lowercase();
    let l = match l.as_str() { "en" | "en-us" | "en-gb" => "english", "pt" | "pt-pt" | "pt-br" => "portuguese", x => x };
    Ok(Some(match l {
        "english" => 2050, "german" => 2053, "spanish" => 2054, "chinese" => 2055, "japanese" => 2058, "french" => 2061,
        "korean" => 2064, "russian" => 2069, "italian" => 2070, "portuguese" => 2071,
        "auto" => return Ok(None),
        _ => return Err(Error::Input(format!("qwen-tts: language {lang} not supported"))),
    }))
}

/// Weight precision of the layer matrices and heads (norms, embeddings and the text projection never
/// change). F16 is the oracle path (greedy codes token-exact); the int8 forms (per-row f32 scale,
/// symmetric, round half even) halve the bytes the GEMVs read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quant { F16, I8Pred, I8All }

impl Quant {
    pub fn parse(s: &str) -> Result<Quant, Error> {
        Ok(match s { "f16" => Quant::F16, "i8pred" => Quant::I8Pred, "i8" | "i8all" => Quant::I8All, _ => return Err(Error::Input(format!("qwen-tts: precision {s} (f16, i8pred, i8)"))) })
    }
    pub fn precision(self) -> &'static str {
        match self { Quant::F16 => "qwen3-tts-f16w-f32act-f32kv-v1", Quant::I8Pred => "qwen3-tts-i8pred-f16w-f32act-f32kv-v1", Quant::I8All => "qwen3-tts-i8w-f32act-f32kv-v1" }
    }
    pub fn pack_options(self) -> &'static str {
        match self {
            Quant::F16 => "qwen3-tts-12hz-0.6b-base f16rows+f32norm+f32textproj v1",
            Quant::I8Pred => "qwen3-tts-12hz-0.6b-base i8rows(predictor)+f16rows+f32norm+f32textproj v1",
            Quant::I8All => "qwen3-tts-12hz-0.6b-base i8rows(talker,predictor)+f16rows+f32norm+f32textproj v1",
        }
    }
    fn format(self, name: &str) -> Format {
        let layer = |p: char| name.starts_with(p) && name[1..].chars().next().is_some_and(|c| c.is_ascii_digit() || c == '.');
        let pred = layer('p');
        let talk = layer('t') && name != "t.norm";
        match self { Quant::I8All if pred || talk => Format::I8Rows, Quant::I8Pred if pred => Format::I8Rows, _ => Format::F16Rows }
    }
}

/// The precision the daemon packs and serves: int8 talker and predictor, the f16 oracle path one
/// `pack-qwen-tts --precision f16` away (measured: 38 against 56 ms per one-sentence frame).
pub const SERVE_QUANT: Quant = Quant::I8All;

/// The f16 forms (the oracle path).
pub const PRECISION: &str = "qwen3-tts-f16w-f32act-f32kv-v1";
pub const PACK_OPTIONS: &str = "qwen3-tts-12hz-0.6b-base f16rows+f32norm+f32textproj v1";

fn f32b(v: &[f32]) -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() }
fn u32b(v: &[u32]) -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() }

// ------------------------------------------------------------------------------------------- packing

pub fn sources(model_dir: &Path) -> Vec<PathBuf> { vec![model_dir.join("model.safetensors")] }

fn layer_specs(v: &mut Vec<(String, Vec<u64>, Vec<String>, Format)>, pre: &str, src: &str, layers: usize) {
    let (d, f) = (D as u64, FF as u64);
    for l in 0..layers {
        let p = |s: &str| format!("{src}.layers.{l}.{s}");
        v.push((format!("{pre}{l}.qkv"), vec![QKV as u64, d], vec![p("self_attn.q_proj.weight"), p("self_attn.k_proj.weight"), p("self_attn.v_proj.weight")], Format::F16Rows));
        v.push((format!("{pre}{l}.o"), vec![d, QW as u64], vec![p("self_attn.o_proj.weight")], Format::F16Rows));
        v.push((format!("{pre}{l}.gu"), vec![2 * f, d], vec![p("mlp.gate_proj.weight"), p("mlp.up_proj.weight")], Format::F16Rows));
        v.push((format!("{pre}{l}.down"), vec![d, f], vec![p("mlp.down_proj.weight")], Format::F16Rows));
        v.push((format!("{pre}{l}.n1"), vec![d], vec![p("input_layernorm.weight")], Format::F32));
        v.push((format!("{pre}{l}.n2"), vec![d], vec![p("post_attention_layernorm.weight")], Format::F32));
        v.push((format!("{pre}{l}.qkn"), vec![2 * HD as u64], vec![p("self_attn.q_norm.weight"), p("self_attn.k_norm.weight")], Format::F32));
    }
}

/// (blob name, shape, sources concatenated along dim 0, format).
fn pack_specs(q: Quant) -> Vec<(String, Vec<u64>, Vec<String>, Format)> {
    let d = D as u64;
    let mut v = Vec::new();
    layer_specs(&mut v, "t", "talker.model", TLAYERS);
    layer_specs(&mut v, "p", "talker.code_predictor.model", PLAYERS);
    v.push(("t.norm".into(), vec![d], vec!["talker.model.norm.weight".into()], Format::F32));
    v.push(("p.norm".into(), vec![d], vec!["talker.code_predictor.model.norm.weight".into()], Format::F32));
    v.push(("t.head".into(), vec![VT as u64, d], vec!["talker.codec_head.weight".into()], Format::F16Rows));
    v.push(("p.head".into(), vec![((GROUPS - 1) * VP) as u64, d], (0..GROUPS - 1).map(|i| format!("talker.code_predictor.lm_head.{i}.weight")).collect(), Format::F16Rows));
    let mut emb = vec!["talker.model.codec_embedding.weight".to_string()];
    emb.extend((0..GROUPS - 1).map(|i| format!("talker.code_predictor.model.codec_embedding.{i}.weight")));
    v.push(("codec_emb".into(), vec![EMB_ROWS as u64, d], emb, Format::F16Rows));
    v.push(("text.emb".into(), vec![TEXT_VOCAB as u64, TEXT_D as u64], vec!["talker.model.text_embedding.weight".into()], Format::F16Rows));
    v.push(("text.fc1".into(), vec![TEXT_D as u64, TEXT_D as u64], vec!["talker.text_projection.linear_fc1.weight".into()], Format::F32));
    v.push(("text.fc1b".into(), vec![TEXT_D as u64], vec!["talker.text_projection.linear_fc1.bias".into()], Format::F32));
    v.push(("text.fc2".into(), vec![d, TEXT_D as u64], vec!["talker.text_projection.linear_fc2.weight".into()], Format::F32));
    v.push(("text.fc2b".into(), vec![d], vec!["talker.text_projection.linear_fc2.bias".into()], Format::F32));
    for e in v.iter_mut() { if e.3 == Format::F16Rows && e.0 != "codec_emb" && e.0 != "text.emb" { e.3 = q.format(&e.0); } }
    v
}

/// Pack the checkpoint (model.safetensors) into the blob at `out`, one tensor at a time.
pub fn pack(model_dir: &Path, out: &Path, q: Quant) -> Result<(), Error> {
    let f = std::fs::File::open(model_dir.join("model.safetensors"))?;
    let map = unsafe { memmap2::Mmap::map(&f)? };
    let st = safetensors::SafeTensors::deserialize(&map).map_err(|e| Error::Blob(format!("safetensors: {e}")))?;
    let specs = pack_specs(q);
    let names: Vec<(String, Vec<u64>)> = specs.iter().map(|(n, s, _, _)| (n.clone(), s.clone())).collect();
    let fmt: HashMap<String, Format> = specs.iter().map(|(n, _, _, f)| (n.clone(), *f)).collect();
    blob::write_with(out, &names, |i| {
        let mut v = Vec::new();
        for src in &specs[i].2 {
            let t = st.tensor(src).map_err(|_| Error::Blob(format!("no tensor {src}")))?;
            v.extend(blob::tensor_f32(&t)?);
        }
        Ok(v)
    }, |n, _| fmt.get(n).copied())?;
    Ok(())
}

// ------------------------------------------------------------------------------------------- weights

pub struct Weights {
    pub address: [u8; 32],
    blob: Blob,
    bufs: HashMap<String, Buffer>,
    /// int8 entries: byte offset of the per-row scales
    scales: HashMap<String, u64>,
    fc1: Vec<f32>, fc1b: Vec<f32>, fc2: Vec<f32>, fc2b: Vec<f32>,
    /// Projected text rows by token id (a voice's transcript and the special rows recur in every
    /// prompt); cleared when it passes MEMO_TOKENS.
    memo: std::sync::Mutex<HashMap<u32, Vec<f32>>>,
}

const MEMO_TOKENS: usize = 4096;

fn f32_of(b: &[u8]) -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() }
fn f16_row(t: &[u8], row: usize, w: usize) -> impl Iterator<Item = f32> + '_ {
    t[row * w * 2..(row + 1) * w * 2].chunks_exact(2).map(|c| half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
}

impl Weights {
    pub fn load(dev: &mut Device, blob_path: &Path) -> Result<Weights, Error> {
        let b = Blob::open(blob_path)?;
        let mut bufs = HashMap::new();
        for name in b.entries.keys() {
            if name.starts_with("text.") { continue; }
            bufs.insert(name.clone(), b.upload(dev, name, Residence::Gtt)?);
        }
        let (fc1, fc1b, fc2, fc2b) = (f32_of(b.bytes("text.fc1")?), f32_of(b.bytes("text.fc1b")?), f32_of(b.bytes("text.fc2")?), f32_of(b.bytes("text.fc2b")?));
        let scales = b.entries.values().filter(|e| e.format == Format::I8Rows).map(|e| (e.name.clone(), e.scale_offset)).collect();
        Ok(Weights { address: b.index_hash, blob: b, bufs, scales, fc1, fc1b, fc2, fc2b, memo: Default::default() })
    }
    /// The precision this blob was packed in (by its entries' formats).
    pub fn quant(&self) -> Quant {
        match (self.scales.contains_key("p0.qkv"), self.scales.contains_key("t0.qkv")) { (true, true) => Quant::I8All, (true, false) => Quant::I8Pred, _ => Quant::F16 }
    }
    fn get(&self, name: &str) -> Result<BufRef, Error> {
        self.bufs.get(name).map(Device::handle).ok_or_else(|| Error::Blob(format!("no weight {name}")))
    }
    /// The text projection of each token: fc2(silu(fc1(emb) + b1)) + b2, f32 with f64 sums, on four
    /// threads.
    pub fn text_rows(&self, ids: &[u32]) -> Result<Vec<f32>, Error> {
        let mut memo = self.memo.lock().unwrap_or_else(|e| e.into_inner());
        let mut miss: Vec<u32> = ids.iter().copied().filter(|i| !memo.contains_key(i)).collect();
        miss.sort_unstable();
        miss.dedup();
        if !miss.is_empty() {
            let rows = self.text_rows_uncached(&miss)?;
            if memo.len() + miss.len() > MEMO_TOKENS { memo.clear(); }
            for (i, r) in miss.iter().zip(rows.chunks_exact(D)) { memo.insert(*i, r.to_vec()); }
        }
        Ok(ids.iter().flat_map(|i| memo[i].iter().copied()).collect())
    }
    fn text_rows_uncached(&self, ids: &[u32]) -> Result<Vec<f32>, Error> {
        let t = self.blob.bytes("text.emb")?;
        if let Some(&id) = ids.iter().find(|&&i| i as usize >= TEXT_VOCAB) { return Err(Error::Input(format!("text token {id} outside the vocabulary"))); }
        let (fc1, fc1b, fc2, fc2b) = (&self.fc1[..], &self.fc1b[..], &self.fc2[..], &self.fc2b[..]);
        let one = |id: u32| -> Vec<f32> {
            let e: Vec<f32> = f16_row(t, id as usize, TEXT_D).collect();
            let h: Vec<f32> = (0..TEXT_D).map(|n| {
                let w = &fc1[n * TEXT_D..(n + 1) * TEXT_D];
                let s: f64 = w.iter().zip(&e).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() + fc1b[n] as f64;
                let s = s as f32;
                s / (1.0 + (-s).exp())
            }).collect();
            (0..D).map(|n| {
                let w = &fc2[n * TEXT_D..(n + 1) * TEXT_D];
                (w.iter().zip(&h).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() + fc2b[n] as f64) as f32
            }).collect()
        };
        let mut out = vec![Vec::new(); ids.len()];
        std::thread::scope(|s| {
            let chunks: Vec<_> = out.chunks_mut(ids.len().div_ceil(4).max(1)).zip(ids.chunks(ids.len().div_ceil(4).max(1))).collect();
            let one = &one;
            for (o, i) in chunks { s.spawn(move || for (k, id) in i.iter().enumerate() { o[k] = one(*id); }); }
        });
        Ok(out.concat())
    }
    /// Row `row` of the codec embedding table (f32 of the f16 row).
    pub fn codec_row(&self, row: usize) -> Result<Vec<f32>, Error> {
        if row >= EMB_ROWS { return Err(Error::Input(format!("codec row {row} outside the table"))); }
        Ok(f16_row(self.blob.bytes("codec_emb")?, row, D).collect())
    }
    pub fn free(self, dev: &mut Device) { for (_, b) in self.bufs { dev.free(b); } }
}

/// The caches and state every program shares: talker K/V [SLOTS x CTX, KW] f32 per layer (f32 q, k
/// and v: an f16 cache moved logits by more than the reference's closest calls), predictor K/V
/// [SLOTS x PCTX, KW] f32 per layer, the RoPE table [CTX, 128] f32, the history bitmaps [SLOTS, 128].
pub struct State { tk: Vec<Buffer>, tv: Vec<Buffer>, pk: Vec<Buffer>, pv: Vec<Buffer>, table: Buffer, hist: Buffer }

/// HF's default RoPE in f32 (as granite_lm::rope_table, heads of 128): cos in [0, 64), sin in [64, 128).
pub fn rope_table() -> Vec<f32> {
    let inv: Vec<f32> = (0..HD / 2).map(|j| { let p = (ROPE_THETA as f32 as f64).powf((2 * j) as f32 as f64 / HD as f64) as f32; 1.0f32 / p }).collect();
    let mut t = vec![0f32; CTX * HD];
    for pos in 0..CTX {
        for j in 0..HD / 2 {
            let a = (pos as f32 * inv[j]) as f64;
            t[pos * HD + j] = a.cos() as f32;
            t[pos * HD + HD / 2 + j] = a.sin() as f32;
        }
    }
    t
}

impl State {
    pub fn new(dev: &mut Device) -> Result<State, Error> {
        let z = |dev: &mut Device, bytes: u64| -> Result<Buffer, Error> { let b = dev.alloc(Residence::Gtt, bytes)?; dev.upload(&b, 0, &vec![0u8; bytes as usize])?; Ok(b) };
        let (tb, pb) = ((SLOTS * CTX * KW * 4) as u64, (SLOTS * PCTX * KW * 4) as u64);
        let mut st = State { tk: Vec::new(), tv: Vec::new(), pk: Vec::new(), pv: Vec::new(), table: z(dev, (CTX * HD * 4) as u64)?, hist: z(dev, (SLOTS * 128 * 4) as u64)? };
        for _ in 0..TLAYERS { st.tk.push(z(dev, tb)?); st.tv.push(z(dev, tb)?); }
        for _ in 0..PLAYERS { st.pk.push(z(dev, pb)?); st.pv.push(z(dev, pb)?); }
        dev.upload(&st.table, 0, &f32b(&rope_table()))?;
        Ok(st)
    }
    pub fn clear_hist(&self, dev: &mut Device, slot: usize) -> Result<(), Error> { dev.upload(&self.hist, (slot * 128 * 4) as u64, &[0u8; 512]) }
    pub fn free(self, dev: &mut Device) {
        for b in self.tk.into_iter().chain(self.tv).chain(self.pk).chain(self.pv) { dev.free(b); }
        dev.free(self.table);
        dev.free(self.hist);
    }
}

// ------------------------------------------------------------------------------------------ programs

struct Ctx<'a> { b: Builder, w: &'a Weights, ext: HashMap<String, T>, rows: usize }

impl<'a> Ctx<'a> {
    fn ext(&mut self, name: &str) -> Result<T, Error> {
        if let Some(t) = self.ext.get(name) { return Ok(*t); }
        let r = self.w.get(name)?;
        let t = self.b.external(name, Kind::Weight, r);
        self.ext.insert(name.into(), t);
        Ok(t)
    }
    fn state(&mut self, name: &str, kind: Kind, buf: &Buffer) -> T {
        if let Some(t) = self.ext.get(name) { return *t; }
        let t = self.b.external(name, kind, Device::handle(buf));
        self.ext.insert(name.into(), t);
        t
    }
    fn inter(&mut self, name: &str, bytes: usize) -> T { self.b.tensor(name, Kind::Intermediate, bytes as u64) }
    /// Rows [row0, row0 + n) of the matrix `name` (k columns): the weight view and, for int8, the scales.
    fn mat(&mut self, name: &str, row0: usize, n: usize, k: usize) -> Result<(T, Option<T>), Error> {
        let t = self.ext(name)?;
        match self.w.scales.get(name).copied() {
            None => {
                if row0 == 0 && self.w.blob.entries.get(name).is_some_and(|e| e.shape.first() == Some(&(n as u64))) { return Ok((t, None)); }
                Ok((self.b.view(&format!("{name}@{row0}"), t, (row0 * k * 2) as u64, (n * k * 2) as u64)?, None))
            }
            Some(so) => {
                let key = format!("{name}@{row0}");
                if let (Some(q), Some(s)) = (self.ext.get(&format!("{key}#q")).copied(), self.ext.get(&format!("{key}#s")).copied()) { return Ok((q, Some(s))); }
                let q = self.b.view(&format!("{key}#q"), t, (row0 * k) as u64, (n * k) as u64)?;
                let s = self.b.view(&format!("{key}#s"), t, so + (row0 * 4) as u64, (n * 4) as u64)?;
                self.ext.insert(format!("{key}#q"), q);
                self.ext.insert(format!("{key}#s"), s);
                Ok((q, Some(s)))
            }
        }
    }
    fn norm(&mut self, label: &str, x: T, g: &str) -> Result<T, Error> {
        let gt = self.ext(g)?;
        let y = self.inter(&format!("{label}.y"), self.rows * D * 4);
        ops::rmsnorm(&mut self.b, label, true, LmGluePush { rows: self.rows as u32, W: D as u32, ldi: D as u32, ldo: D as u32, QW: 0, KW: 0, eps: EPS }, x, y, gt)?;
        Ok(y)
    }
    /// y = x . W^T (+ res), f32 x, f16 W rows, f32 y: one weight read for every row.
    #[allow(clippy::too_many_arguments)]
    fn lin(&mut self, label: &str, x: T, k: usize, w: (T, Option<T>), n: usize, res: Option<T>, out: Option<T>) -> Result<T, Error> {
        let y = match out { Some(y) => y, None => self.inter(&format!("{label}.y"), self.rows * n * 4) };
        let r = self.rows as u32;
        ops::gemv(&mut self.b, label, GemvRowsContract { RMAX: r, ACT: 0, HAS_BIAS: false, HAS_RES: res.is_some(), RES_FIRST: false, OUT_F32: true, RES_F32: true, X_F32: true, W_I8: w.1.is_some(), W_F32: false },
            GemvRowsPush { R: r, N: n as u32, K: k as u32, ldx: k as u32, ldy: n as u32, ldr: n as u32, alpha: 1.0 }, x, w.0, y, None, res, w.1)?;
        Ok(y)
    }
    /// The cache half of a layer (norm, q|k|v, q/k norm and RoPE, the K/V rows): a step whose output
    /// nothing reads still leaves its keys and values for the steps after it.
    #[allow(clippy::too_many_arguments)]
    fn layer_kv(&mut self, label: &str, pre: &str, x: T, kc: T, vc: T, cache_rows: usize, table: T, pos: T) -> Result<(), Error> {
        let h = self.norm(&format!("{label}.n1"), x, &format!("{pre}.n1"))?;
        let wqkv = self.mat(&format!("{pre}.qkv"), 0, QKV, D)?;
        let qkv = self.lin(&format!("{label}.qkv"), h, D, wqkv, QKV, None, None)?;
        let q = self.inter(&format!("{label}.q"), self.rows * QW * 4);
        let g = self.ext(&format!("{pre}.qkn"))?;
        ops::tts_qkn(&mut self.b, &format!("{label}.qkn"), TtsPush { rows: self.rows as u32, HQ: HQ as u32, HKV: HKV as u32, ldi: QKV as u32, ldo: QW as u32, eps: EPS, ..Default::default() },
            HD as u32, true, cache_rows as u64, CTX as u64, qkv, q, g, pos, kc, vc, table)?;
        Ok(())
    }
    /// One Qwen3 layer on rows x (f32 [rows, D]): `pre` names the weights, (kc, vc, cache rows, ctx per
    /// sequence) the cache, pos the [pos | cache row] u32 pairs, len the key counts, kbase the first
    /// cache row of each row's sequence. Returns the new x.
    #[allow(clippy::too_many_arguments)]
    fn layer(&mut self, label: &str, pre: &str, x: T, kc: T, vc: T, cache_rows: usize, ctx: usize, table: T, pos: T, len: T, kbase: T) -> Result<T, Error> {
        let rows = self.rows as u32;
        let h = self.norm(&format!("{label}.n1"), x, &format!("{pre}.n1"))?;
        let wqkv = self.mat(&format!("{pre}.qkv"), 0, QKV, D)?;
        let qkv = self.lin(&format!("{label}.qkv"), h, D, wqkv, QKV, None, None)?;
        let q = self.inter(&format!("{label}.q"), self.rows * QW * 4);
        let g = self.ext(&format!("{pre}.qkn"))?;
        ops::tts_qkn(&mut self.b, &format!("{label}.qkn"), TtsPush { rows, HQ: HQ as u32, HKV: HKV as u32, ldi: QKV as u32, ldo: QW as u32, eps: EPS, ..Default::default() },
            HD as u32, true, cache_rows as u64, CTX as u64, qkv, q, g, pos, kc, vc, table)?;
        let att = self.inter(&format!("{label}.att"), self.rows * QW * 4);
        ops::attn_gqa_slotted(&mut self.b, &format!("{label}.attn"), AttnGqaContract { D: HD as u32, MAXCH: (ctx as u32).div_ceil(32), OUT_F32: true, G: (HQ / HKV) as u32, SLOTTED: true, IN_F32: true },
            AttnGqaPush { HKV: HKV as u32, CTX: ctx as u32, q_st: QW as u32, o_st: QW as u32, scale: ATTN_SCALE }, rows, HQ as u32, q, kc, vc, att, len, Some(kbase))?;
        let wo = self.mat(&format!("{pre}.o"), 0, D, QW)?;
        let x2 = self.lin(&format!("{label}.o"), att, QW, wo, D, Some(x), None)?;
        let h2 = self.norm(&format!("{label}.n2"), x2, &format!("{pre}.n2"))?;
        let wgu = self.mat(&format!("{pre}.gu"), 0, 2 * FF, D)?;
        let gu = self.lin(&format!("{label}.gu"), h2, D, wgu, 2 * FF, None, None)?;
        let a = self.inter(&format!("{label}.act"), self.rows * FF * 4);
        ops::swiglu_to(&mut self.b, &format!("{label}.swiglu"), true, LmGluePush { rows, W: FF as u32, ldi: (2 * FF) as u32, ldo: FF as u32, QW: 0, KW: 0, eps: 0.0 }, gu, a)?;
        let wd = self.mat(&format!("{pre}.down"), 0, D, FF)?;
        self.lin(&format!("{label}.down"), a, FF, wd, D, Some(x2), None)
    }
}

/// A prefill (talker layers, `rows` rows) or frame program (`rows` sequences).
pub struct TtsProg {
    pub prog: Program,
    pub rows: u32,
    pub frame: bool,
    x: T, pos: T, len: T, kbase: T,
    trail: Option<T>, rowp: Option<T>, codes: Option<T>,
}

pub fn build(dev: &mut Device, w: &Weights, st: &State, rows: u32, frame: bool) -> Result<TtsProg, Error> {
    let r = rows as usize;
    if frame && r > SLOTS { return Err(Error::Plan(format!("qwen-tts: {r} rows > {SLOTS} slots"))); }
    let mut c = Ctx { b: Builder::for_device(dev), w, ext: HashMap::new(), rows: r };
    let x0 = c.b.tensor("x", Kind::Input, (r * D * 4) as u64);
    let pos = c.b.tensor("pos", Kind::Input, (2 * r * 4) as u64);
    let len = c.b.tensor("len", Kind::Input, (r * 4) as u64);
    let kbase = c.b.tensor("kbase", Kind::Input, (r * 4) as u64);
    let table = c.state("rope", Kind::Weight, &st.table);
    let mut x = x0;
    for l in 0..TLAYERS {
        let kc = c.state(&format!("tk{l}"), Kind::Cache, &st.tk[l]);
        let vc = c.state(&format!("tv{l}"), Kind::Cache, &st.tv[l]);
        x = c.layer(&format!("t{l}"), &format!("t{l}"), x, kc, vc, SLOTS * CTX, CTX, table, pos, len, kbase)?;
    }
    let (mut trail, mut rowp, mut codes) = (None, None, None);
    if frame {
        let tr = c.b.tensor("trail", Kind::Input, (r * D * 4) as u64);
        let rp = c.b.tensor("rowp", Kind::Input, (r * 16) as u64);
        let cd = c.b.tensor("codes", Kind::Output, (r * GROUPS * 4) as u64);
        // predictor positions: step s writes cache row r * PCTX + s and attends s + 1 keys
        let ppos = c.b.tensor("ppos", Kind::Input, (GROUPS * 2 * r * 4) as u64);
        let plen = c.b.tensor("plen", Kind::Input, (GROUPS * r * 4) as u64);
        let pkb = c.b.tensor("pkb", Kind::Input, (r * 4) as u64);
        let hist_all = c.state("hist", Kind::Cache, &st.hist);
        let hist = c.b.view("hist.rows", hist_all, 0, (r * 128 * 4) as u64)?;
        let emb = c.ext("codec_emb")?;
        let hf = c.norm("t.norm", x, "t.norm")?;
        let wh = c.mat("t.head", 0, VT, D)?;
        let lg = c.lin("t.head", hf, D, wh, VT, None, None)?;
        let xo = c.inter("xo", r * D * 4);
        // the frame sum is built in x0 itself: the talker read it in its first layer
        let sp = |gcol: u32, v: usize, lo: u32, hi: u32, tab: usize, acc_init: u32, rep: f32| TtsPush { rows, V: v as u32, ldi: v as u32, lo, hi, keep: CODEC_EOS, topk: TOP_K, gcol, ldc: GROUPS as u32, tab: tab as u32, acc_init, W: D as u32, rep, ..Default::default() };
        ops::tts_sample(&mut c.b, "t.sample", sp(0, VT, VP as u32, VT as u32, 0, 1, REP_PENALTY), EMB_ROWS as u64, lg, rp, hist, cd, emb, xo, x0, tr)?;
        for s in 0..GROUPS {
            let ps = c.b.view(&format!("ppos{s}"), ppos, (s * 2 * r * 4) as u64, (2 * r * 4) as u64)?;
            let pl = c.b.view(&format!("plen{s}"), plen, (s * r * 4) as u64, (r * 4) as u64)?;
            let mut y = if s == 0 { hf } else { xo };
            for l in 0..PLAYERS {
                let kc = c.state(&format!("pk{l}"), Kind::Cache, &st.pk[l]);
                let vc = c.state(&format!("pv{l}"), Kind::Cache, &st.pv[l]);
                // step 0 has no head: its last layer only writes its keys and values
                if s == 0 && l == PLAYERS - 1 { c.layer_kv(&format!("p0.{l}"), &format!("p{l}"), y, kc, vc, SLOTS * PCTX, table, ps)?; continue; }
                y = c.layer(&format!("p{s}.{l}"), &format!("p{l}"), y, kc, vc, SLOTS * PCTX, PCTX, table, ps, pl, pkb)?;
            }
            if s == 0 { continue; }
            let yn = c.norm(&format!("p{s}.norm"), y, "p.norm")?;
            let hv = c.mat("p.head", (s - 1) * VP, VP, D)?;
            let lg = c.lin(&format!("p{s}.head"), yn, D, hv, VP, None, None)?;
            ops::tts_sample(&mut c.b, &format!("p{s}.sample"), sp(s as u32, VP, 0, 0, VT + (s - 1) * VP, if s == GROUPS - 1 { 2 } else { 0 }, 1.0), EMB_ROWS as u64, lg, rp, hist, cd, emb, xo, x0, tr)?;
        }
        trail = Some(tr);
        rowp = Some(rp);
        codes = Some(cd);
        let prog = c.b.finish(dev)?;
        let p = TtsProg { prog, rows, frame, x: x0, pos, len, kbase, trail, rowp, codes };
        let mut pp = Vec::new();
        let mut plv = Vec::new();
        for s in 0..GROUPS {
            pp.extend((0..r).map(|_| s as u32));
            pp.extend((0..r).map(|i| (i * PCTX + s) as u32));
            plv.extend((0..r).map(|_| (s + 1) as u32));
        }
        p.prog.write(dev, ppos, 0, &u32b(&pp))?;
        p.prog.write(dev, plen, 0, &u32b(&plv))?;
        p.prog.write(dev, pkb, 0, &u32b(&(0..r).map(|i| (i * PCTX) as u32).collect::<Vec<_>>()))?;
        p.write_worst(dev)?;
        return Ok(p);
    }
    let prog = c.b.finish(dev)?;
    let p = TtsProg { prog, rows, frame, x: x0, pos, len, kbase, trail, rowp, codes };
    p.write_worst(dev)?;
    Ok(p)
}

/// One row of a run: a sequence `slot` at talker position `pos` (prefill or frame).
#[derive(Clone, Copy, Debug)]
pub struct RowAt { pub slot: usize, pub pos: usize }

impl TtsProg {
    /// The inputs `calibrate` measures (GPU SAFETY): every row at its slot's scratch row attending the
    /// whole slot, the most any run reads.
    pub fn write_worst(&self, dev: &mut Device) -> Result<(), Error> {
        let r = self.rows as usize;
        let at: Vec<RowAt> = (0..r).map(|i| RowAt { slot: i % SLOTS, pos: CTX - 1 }).collect();
        self.write_rows(dev, &vec![0f32; r * D], &at, &vec![(CTX - 1) as u32; r])?;
        if self.frame {
            self.prog.write(dev, self.trail.unwrap(), 0, &f32b(&vec![0f32; r * D]))?;
            self.prog.write(dev, self.rowp.unwrap(), 0, &u32b(&vec![0u32; r * 4]))?;
        }
        Ok(())
    }
    fn write_rows(&self, dev: &mut Device, x: &[f32], at: &[RowAt], len: &[u32]) -> Result<(), Error> {
        let r = self.rows as usize;
        let mut pos = vec![0u32; 2 * r];
        let mut kb = vec![0u32; r];
        for (i, a) in at.iter().enumerate() {
            if a.slot >= SLOTS || a.pos >= CTX { return Err(Error::Input(format!("row at slot {} position {}", a.slot, a.pos))); }
            pos[i] = a.pos as u32;
            pos[r + i] = (a.slot * CTX + a.pos) as u32;
            kb[i] = (a.slot * CTX) as u32;
        }
        let mut xs = vec![0f32; r * D];
        xs[..x.len()].copy_from_slice(x);
        let mut lv = vec![1u32; r];
        lv[..len.len()].copy_from_slice(len);
        self.prog.write(dev, self.x, 0, &f32b(&xs))?;
        self.prog.write(dev, self.pos, 0, &u32b(&pos))?;
        self.prog.write(dev, self.len, 0, &u32b(&lv))?;
        self.prog.write(dev, self.kbase, 0, &u32b(&kb))?;
        Ok(())
    }
    /// A prefill run: rows of x at `at` (the padding rows write the slot's scratch row and attend one key).
    pub fn run_prefill(&self, dev: &mut Device, x: &[f32], at: &[RowAt]) -> Result<RunStats, Error> {
        let r = self.rows as usize;
        let n = at.len();
        if n == 0 || n > r || x.len() != n * D { return Err(Error::Input(format!("prefill of {n} rows on a {r}-row program"))); }
        let mut all = at.to_vec();
        let mut len: Vec<u32> = at.iter().map(|a| (a.pos + 1) as u32).collect();
        for _ in n..r { all.push(RowAt { slot: at[0].slot, pos: CTX - 1 }); len.push(1); }
        self.write_rows(dev, x, &all, &len)?;
        self.prog.run(dev)
    }
    /// Frame inputs: the talker inputs x (only for a sequence's first frame; later frames build x in
    /// place, so `x` None keeps it), the positions, the trailing rows and (seed, frame, flags,
    /// temperature) per row.
    pub fn run_frame(&self, dev: &mut Device, x: Option<&[f32]>, at: &[RowAt], trail: &[f32], rowp: &[[u32; 4]]) -> Result<RunStats, Error> {
        let r = self.rows as usize;
        if at.len() != r || trail.len() != r * D || rowp.len() != r { return Err(Error::Input(format!("frame of {} rows on a {r}-row program", at.len()))); }
        // row r is slot r (its sampler history and predictor rows are row r); a 1-row program may run
        // any talker slot (the caller clears history row 0 when the sequence starts)
        if r > 1 { for (i, a) in at.iter().enumerate() { if a.slot != i { return Err(Error::Input("frame row r must be slot r".into())); } } }
        let len: Vec<u32> = at.iter().map(|a| (a.pos + 1) as u32).collect();
        match x {
            Some(x) => self.write_rows(dev, x, at, &len)?,
            None => {
                let mut pos = vec![0u32; 2 * r];
                for (i, a) in at.iter().enumerate() {
                    if a.pos >= CTX - 1 { return Err(Error::Input(format!("position {} past the context", a.pos))); }
                    pos[i] = a.pos as u32;
                    pos[r + i] = (a.slot * CTX + a.pos) as u32;
                }
                self.prog.write(dev, self.pos, 0, &u32b(&pos))?;
                self.prog.write(dev, self.len, 0, &u32b(&len))?;
                self.prog.write(dev, self.kbase, 0, &u32b(&at.iter().map(|a| (a.slot * CTX) as u32).collect::<Vec<_>>()))?;
            }
        }
        self.prog.write(dev, self.trail.unwrap(), 0, &f32b(trail))?;
        self.prog.write(dev, self.rowp.unwrap(), 0, &u32b(&rowp.iter().flatten().copied().collect::<Vec<_>>()))?;
        self.prog.run(dev)
    }
    pub fn codes(&self, dev: &mut Device) -> Result<Vec<[u32; GROUPS]>, Error> {
        let b = self.prog.read(dev, self.codes.ok_or_else(|| Error::Plan("a prefill program has no codes".into()))?, 0, (self.rows as usize * GROUPS * 4) as u64)?;
        let v: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        Ok(v.chunks_exact(GROUPS).map(|c| { let mut a = [0u32; GROUPS]; a.copy_from_slice(c); a }).collect())
    }
    /// Row `row` of the talker input x (the frame sum the sampler builds in place for the next run).
    pub fn write_x_row(&self, dev: &mut Device, row: usize, x: &[f32]) -> Result<(), Error> {
        if row >= self.rows as usize || x.len() != D { return Err(Error::Input(format!("x row {row}"))); }
        self.prog.write(dev, self.x, (row * D * 4) as u64, &f32b(x))
    }
    /// The talker input x (test access).
    pub fn read_x(&self, dev: &mut Device) -> Result<Vec<f32>, Error> { Ok(f32_of(&self.prog.read(dev, self.x, 0, (self.rows as usize * D * 4) as u64)?)) }
    pub fn free(self, dev: &mut Device) { self.prog.free(dev); }
}

// ------------------------------------------------------------------------------------------- prompt

/// A cloned voice: the reference's codec codes [frames, 16], its speaker embedding and transcript
/// (`p231.prompt.safetensors`, made by the reference's create_voice_clone_prompt).
#[derive(Clone, Debug)]
pub struct Voice { pub ref_code: Vec<[u32; GROUPS]>, pub spk: Vec<f32>, pub ref_text: String }

impl Voice {
    pub fn load(path: &Path) -> Result<Voice, Error> { Voice::from_bytes(&std::fs::read(path)?) }
    pub fn from_bytes(b: &[u8]) -> Result<Voice, Error> {
        let st = safetensors::SafeTensors::deserialize(b).map_err(|e| Error::Input(format!("voice: {e}")))?;
        let (_, meta) = safetensors::SafeTensors::read_metadata(b).map_err(|e| Error::Input(format!("voice: {e}")))?;
        let ref_text = meta.metadata().as_ref().and_then(|m| m.get("ref_text").cloned()).ok_or_else(|| Error::Input("voice: no ref_text".into()))?;
        let rc = st.tensor("ref_code").map_err(|e| Error::Input(format!("voice: {e}")))?;
        if rc.dtype() != safetensors::Dtype::I64 || rc.shape().len() != 2 || rc.shape()[1] != GROUPS { return Err(Error::Input("voice: ref_code must be i64 [frames, 16]".into())); }
        let codes: Vec<u32> = rc.data().chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()) as u32).collect();
        if codes.iter().any(|&c| c as usize >= VP) { return Err(Error::Input("voice: a code outside the codebook".into())); }
        let ref_code = codes.chunks_exact(GROUPS).map(|c| { let mut a = [0u32; GROUPS]; a.copy_from_slice(c); a }).collect();
        let sp = st.tensor("ref_spk_embedding").map_err(|e| Error::Input(format!("voice: {e}")))?;
        if sp.dtype() != safetensors::Dtype::F32 || sp.shape() != [D] { return Err(Error::Input("voice: ref_spk_embedding must be f32 [1024]".into())); }
        Ok(Voice { ref_code, spk: f32_of(sp.data()), ref_text })
    }
}

/// The Qwen2 byte-level BPE (vocab.json, merges.txt and the added tokens of tokenizer_config.json, as
/// transformers' Qwen2TokenizerFast builds it).
pub fn tokenizer(model_dir: &Path) -> Result<tokenizers::Tokenizer, Error> {
    use tokenizers::{AddedToken, Tokenizer};
    use tokenizers::models::bpe::BPE;
    use tokenizers::pre_tokenizers::{byte_level::ByteLevel, sequence::Sequence, split::{Split, SplitPattern}, PreTokenizerWrapper};
    use tokenizers::normalizers::unicode::NFC;
    let e = |x: tokenizers::Error| Error::Input(format!("tokenizer: {x}"));
    let bpe = BPE::from_file(&model_dir.join("vocab.json").to_string_lossy(), &model_dir.join("merges.txt").to_string_lossy()).build().map_err(e)?;
    let mut t = Tokenizer::new(bpe);
    t.with_normalizer(Some(NFC));
    let pat = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
    let split = Split::new(SplitPattern::Regex(pat.into()), tokenizers::SplitDelimiterBehavior::Isolated, false).map_err(e)?;
    t.with_pre_tokenizer(Some(Sequence::new(vec![PreTokenizerWrapper::Split(split), PreTokenizerWrapper::ByteLevel(ByteLevel::new(false, false, false))])));
    t.with_decoder(Some(ByteLevel::default()));
    let cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(model_dir.join("tokenizer_config.json"))?).map_err(|x| Error::Input(x.to_string()))?;
    let mut added: Vec<(u32, String)> = cfg["added_tokens_decoder"].as_object().ok_or_else(|| Error::Input("tokenizer_config: no added_tokens_decoder".into()))?
        .iter().map(|(k, v)| (k.parse().unwrap_or(u32::MAX), v["content"].as_str().unwrap_or("").to_string())).collect();
    added.sort();
    let toks: Vec<AddedToken> = added.iter().map(|(_, c)| AddedToken::from(c.clone(), true)).collect();
    t.add_special_tokens(&toks);
    for (id, c) in &added { if t.token_to_id(c) != Some(*id) { return Err(Error::Input(format!("tokenizer: added token {c} is not id {id}"))); } }
    Ok(t)
}

/// A sequence's talker prompt: the prefill rows (f32 [n, D]) and the trailing text rows the frames
/// add one by one (then tts_pad).
/// `prefix`: the leading rows that depend only on the voice and the language (the chat header, the
/// codec tags and the speaker row, then the voice's transcript against its first codes): their keys
/// and values are the same for every sentence, so `QwenTts::seq` restores them instead of recomputing.
pub struct Prompt { pub rows: Vec<f32>, pub trailing: Vec<f32>, pub tts_pad: Vec<f32>, pub prefix: usize }

/// The reference's `generate` prompt in voice-clone ICL streaming mode (generate_icl_prompt).
pub fn prompt(w: &Weights, tok: &tokenizers::Tokenizer, voice: &Voice, text: &str, lang: Option<u32>) -> Result<Prompt, Error> {
    let enc = |s: &str| -> Result<Vec<u32>, Error> { Ok(tok.encode(s, false).map_err(|x| Error::Input(x.to_string()))?.get_ids().to_vec()) };
    let ids = enc(&format!("<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n"))?;
    let rids = enc(&format!("<|im_start|>assistant\n{}<|im_end|>\n", voice.ref_text))?;
    if ids.len() < 9 || rids.len() < 6 { return Err(Error::Input("qwen-tts: empty text".into())); }
    let special = w.text_rows(&[TTS_BOS, TTS_EOS, TTS_PAD])?;
    let (tts_bos, tts_eos, tts_pad) = (&special[..D], &special[D..2 * D], special[2 * D..].to_vec());
    let add = |a: &[f32], b: &[f32]| -> Vec<f32> { a.iter().zip(b).map(|(x, y)| x + y).collect() };
    let mut codec: Vec<Vec<f32>> = Vec::new();
    let tags: Vec<u32> = match lang { Some(l) => vec![CODEC_THINK, CODEC_THINK_BOS, l, CODEC_THINK_EOS], None => vec![CODEC_NOTHINK, CODEC_THINK_BOS, CODEC_THINK_EOS] };
    for t in tags { codec.push(w.codec_row(t as usize)?); }
    codec.push(voice.spk.clone());
    codec.push(w.codec_row(CODEC_PAD as usize)?);
    codec.push(w.codec_row(CODEC_BOS as usize)?);
    let mut rows = w.text_rows(&ids[..3])?;
    let n = codec.len();
    for (i, c) in codec[..n - 1].iter().enumerate() {
        let t = if i < n - 2 { &tts_pad[..] } else { tts_bos };
        rows.extend(add(t, c));
    }
    // ICL: text (reference transcript, then the text, then tts_eos) against codec (bos, then the
    // reference frames as the sum of their 16 code embeddings)
    let nref = rids.len() - 5;
    let mut tids = rids[3..rids.len() - 2].to_vec();
    tids.extend_from_slice(&ids[3..ids.len() - 5]);
    let mut text_rows = w.text_rows(&tids)?;
    text_rows.extend_from_slice(tts_eos);
    let mut crow = w.codec_row(CODEC_BOS as usize)?;
    for f in &voice.ref_code {
        let mut s = w.codec_row(f[0] as usize)?;
        for (i, &c) in f.iter().enumerate().skip(1) {
            let e = w.codec_row(VT + (i - 1) * VP + c as usize)?;
            for (a, b) in s.iter_mut().zip(&e) { *a += b; }
        }
        crow.extend(s);
    }
    let (tl, cl) = (text_rows.len() / D, crow.len() / D);
    let prefix = rows.len() / D + nref.min(cl);
    let trailing;
    if tl > cl {
        rows.extend(add(&text_rows[..cl * D], &crow));
        trailing = text_rows[cl * D..].to_vec();
    } else {
        for i in 0..cl {
            let t = if i < tl { &text_rows[i * D..(i + 1) * D] } else { &tts_pad[..] };
            rows.extend(add(t, &crow[i * D..(i + 1) * D]));
        }
        trailing = tts_pad.clone();
    }
    let prefix = prefix.min(rows.len() / D - 2);
    Ok(Prompt { rows, trailing, tts_pad, prefix })
}

// ------------------------------------------------------------------------------------------- engine

/// QWEN_TTS_PROFILE=1: calibrated GPU ms by op kind (the label without its layer, step and split).
fn profile(what: &str, p: &Program) {
    if std::env::var_os("QWEN_TTS_PROFILE").is_none() { return; }
    let Some(m) = &p.measured else { return };
    let mut by: std::collections::BTreeMap<String, (f64, usize)> = Default::default();
    for (t, l) in m.iter().zip(p.op_labels()) {
        let l = l.split('#').next().unwrap_or("");
        let k = format!("{}.{}", if l.starts_with('t') { "talker" } else { "pred" }, l.rsplit('.').next().unwrap_or(""));
        let e = by.entry(k).or_default();
        e.0 += t * 1e3;
        e.1 += 1;
    }
    let total: f64 = m.iter().sum::<f64>() * 1e3;
    eprintln!("profile {what}: {} ops, {total:.1} ms; {:?}", m.len(), by.iter().map(|(k, (t, n))| format!("{k} {t:.1}ms/{n}")).collect::<Vec<_>>());
}

/// Loaded model: weights, caches, the prefill program and frame programs for 1..=SLOTS rows.
pub struct QwenTts {
    pub weights: Weights,
    pub state: State,
    pub prefill: TtsProg,
    pub frames: Vec<TtsProg>,
    pub tokenizer: tokenizers::Tokenizer,
    pub gpu_s: f64,
    pub max_slice_ms: f64,
    /// Cached prompt prefixes: (hash of the prefix rows, rows, K/V [TLAYERS x 2, rows, KW] f32).
    stash: Vec<([u8; 32], usize, Buffer)>,
}

/// Prefixes kept (one per voice and language in use).
const STASH: usize = 4;

/// One sequence driven a step at a time (`QwenTts::seq`): the streaming speak path.
pub struct Seq { pub slot: usize, pub samp: Sampling, next_row: usize, pos: usize, fs: usize, pub attempt: u32, pub frames: usize, started: bool, pub end: Option<End> }

/// What `QwenTts::seq_frame` did: a frame's codes (None for EOS), and whether the sequence ended
/// there or starts over (a re-roll: prefill again before the next frame).
pub struct StepOut { pub codes: Option<[u32; GROUPS]>, pub end: Option<End>, pub reroll: bool }

/// Per sequence options: temperature 0 is greedy; the seed keys its draws. A sequence that reaches
/// max_frames without EOS starts over on a fresh seed (`reroll_seed`) up to `rerolls` times, then
/// ends there.
#[derive(Clone, Copy, Debug)]
pub struct Sampling { pub temperature: f32, pub seed: u32, pub max_frames: usize, pub rerolls: u32 }
impl Default for Sampling { fn default() -> Sampling { Sampling { temperature: TEMPERATURE, seed: 0, max_frames: 600, rerolls: 0 } } }

/// The seed of attempt `a` of a sequence seeded `seed` (attempt 0 is the seed itself). The odd
/// multiplier keeps re-rolls off the golden-ratio ladder that seeds a batch's sentences.
pub fn reroll_seed(seed: u32, a: u32) -> u32 { seed ^ a.wrapping_mul(0x85EB_CA6B) }

/// Why a sequence ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End { Eos, Cap }

/// What `run` tells its caller after each frame.
pub enum Event<'a> {
    /// Sequence s produced a frame (attempt a).
    Frame { s: usize, attempt: u32, codes: &'a [u32; GROUPS] },
    /// Sequence s passed its cap without EOS and starts over on attempt a.
    Reroll { s: usize, attempt: u32, frames: usize },
    /// A prefill run finished (a batch's prefill is several runs: a caller may stop between them).
    Prefill { rows: usize },
}

impl QwenTts {
    pub fn load(dev: &mut Device, model_dir: &Path, blob_path: &Path, slice_ms: f64, max_rows: usize) -> Result<QwenTts, Error> {
        let weights = Weights::load(dev, blob_path)?;
        let state = State::new(dev)?;
        let mut prefill = build(dev, &weights, &state, PREFILL_ROWS, false)?;
        prefill.prog.calibrate(dev, slice_ms)?;
        let mut frames = Vec::new();
        for r in 1..=max_rows.clamp(1, SLOTS) {
            let mut f = build(dev, &weights, &state, r as u32, true)?;
            f.prog.calibrate(dev, slice_ms)?;
            profile(&format!("frame {r}"), &f.prog);
            frames.push(f);
        }
        Ok(QwenTts { weights, state, prefill, frames, tokenizer: tokenizer(model_dir)?, gpu_s: 0.0, max_slice_ms: 0.0, stash: Vec::new() })
    }

    fn note(&mut self, s: &RunStats) { self.gpu_s += s.gpu_s; self.max_slice_ms = self.max_slice_ms.max(s.max_slice_ms()); }

    /// Prefill sequence `slot` with prompt rows 0..n-1 (row n-1 is its first frame's input).
    pub fn prefill(&mut self, dev: &mut Device, slot: usize, rows: &[f32]) -> Result<(), Error> {
        let n = rows.len() / D;
        if n < 2 || n >= CTX / 2 { return Err(Error::Input(format!("qwen-tts: prompt of {n} rows"))); }
        let mut i = 0;
        while i < n - 1 {
            let k = (PREFILL_ROWS as usize).min(n - 1 - i);
            let at: Vec<RowAt> = (i..i + k).map(|p| RowAt { slot, pos: p }).collect();
            let s = self.prefill.run_prefill(dev, &rows[i * D..(i + k) * D], &at)?;
            self.note(&s);
            i += k;
        }
        self.state.clear_hist(dev, slot)
    }

    /// Generate the codes of several texts together (one sequence each, slots 0..n), until each has
    /// produced EOS or max_frames (after its re-rolls). Returns each sequence's frames (EOS excluded).
    pub fn generate(&mut self, dev: &mut Device, prompts: &[Prompt], samp: &[Sampling], mut on_frame: impl FnMut(usize, &[u32; GROUPS])) -> Result<Vec<Vec<[u32; GROUPS]>>, Error> {
        let mut out: Vec<Vec<[u32; GROUPS]>> = vec![Vec::new(); prompts.len()];
        self.run(dev, prompts, samp, |_, e| { if let Event::Frame { s, codes, .. } = e { on_frame(s, codes); } true }, |_, s, c, _, _| { out[s] = c; true })?;
        Ok(out)
    }

    /// `generate` handing each sequence's frames to `on_done(dev, s, frames, end, gpu_s)` as soon as
    /// it ends (the others keep going; gpu_s is the model's GPU seconds so far); `on_event` sees every
    /// frame and re-roll. Either returning false stops the run there.
    pub fn generate_with(&mut self, dev: &mut Device, prompts: &[Prompt], samp: &[Sampling], on_event: impl FnMut(&mut Device, Event) -> bool,
        on_done: impl FnMut(&mut Device, usize, Vec<[u32; GROUPS]>, End, f64) -> bool) -> Result<(), Error> {
        self.run(dev, prompts, samp, on_event, on_done)
    }

    /// Prefill the rows (slot, prompt row) in shared PREFILL_ROWS runs (a row's bits do not depend on
    /// its neighbours: rows attend their own slot).
    /// False: `on_event` stopped it between runs.
    fn prefill_rows(&mut self, dev: &mut Device, rows: &[(RowAt, &[f32])], on_event: &mut impl FnMut(&mut Device, Event) -> bool) -> Result<bool, Error> {
        for c in rows.chunks(PREFILL_ROWS as usize) {
            let at: Vec<RowAt> = c.iter().map(|r| r.0).collect();
            let x: Vec<f32> = c.iter().flat_map(|r| r.1.iter().copied()).collect();
            let st = self.prefill.run_prefill(dev, &x, &at)?;
            self.note(&st);
            if !on_event(dev, Event::Prefill { rows: c.len() }) { return Ok(false); }
        }
        Ok(true)
    }

    fn run(&mut self, dev: &mut Device, prompts: &[Prompt], samp: &[Sampling], mut on_event: impl FnMut(&mut Device, Event) -> bool,
        mut on_done: impl FnMut(&mut Device, usize, Vec<[u32; GROUPS]>, End, f64) -> bool) -> Result<(), Error> {
        let n = prompts.len();
        if n == 0 || n > self.frames.len() || samp.len() != n { return Err(Error::Input(format!("qwen-tts: {n} sequences ({} at most)", self.frames.len()))); }
        let mut first = Vec::with_capacity(n * D);
        let mut pos = Vec::new();
        // every sequence's prompt rows but its last, packed into shared prefill runs
        let mut rows: Vec<(RowAt, &[f32])> = Vec::new();
        for (s, p) in prompts.iter().enumerate() {
            let m = p.rows.len() / D;
            if m < 2 || m >= CTX / 2 { return Err(Error::Input(format!("qwen-tts: prompt of {m} rows"))); }
            rows.extend((0..m - 1).map(|i| (RowAt { slot: s, pos: i }, &p.rows[i * D..(i + 1) * D])));
            first.extend_from_slice(&p.rows[(m - 1) * D..]);
            pos.push(m - 1);
            self.state.clear_hist(dev, s)?;
        }
        let tp = std::time::Instant::now();
        if !self.prefill_rows(dev, &rows, &mut on_event)? { return Ok(()); }
        if std::env::var_os("QWEN_TTS_PROFILE").is_some() { eprintln!("qwen-tts: prefill {} rows {:.3} s", rows.len(), tp.elapsed().as_secs_f64()); }
        let mut out: Vec<Vec<[u32; GROUPS]>> = vec![Vec::new(); n];
        let mut done = vec![false; n];
        // per sequence: its frame (the sampler's key and the trailing text row) and attempt
        let mut fs = vec![0usize; n];
        let mut attempt = vec![0u32; n];
        let mut x = Some(first);
        while done.iter().any(|d| !d) {
            let at: Vec<RowAt> = (0..n).map(|s| RowAt { slot: s, pos: pos[s].min(CTX - 2) }).collect();
            let mut trail = Vec::with_capacity(n * D);
            for (s, p) in prompts.iter().enumerate() {
                let t = p.trailing.len() / D;
                trail.extend_from_slice(if fs[s] < t { &p.trailing[fs[s] * D..(fs[s] + 1) * D] } else { &p.tts_pad });
            }
            let rowp: Vec<[u32; 4]> = (0..n).map(|s| [reroll_seed(samp[s].seed, attempt[s]), fs[s] as u32, (fs[s] < 2) as u32, samp[s].temperature.to_bits()]).collect();
            let prog = &self.frames[n - 1];
            let st = prog.run_frame(dev, x.as_deref(), &at, &trail, &rowp)?;
            let codes = prog.codes(dev)?;
            self.note(&st);
            x = None;
            let mut restart: Vec<usize> = Vec::new();
            for s in 0..n {
                if done[s] { continue; }
                fs[s] += 1;
                let eos = codes[s][0] == CODEC_EOS;
                if !eos {
                    out[s].push(codes[s]);
                    if !on_event(dev, Event::Frame { s, attempt: attempt[s], codes: &codes[s] }) { return Ok(()); }
                    pos[s] += 1;
                }
                let cap = out[s].len() >= samp[s].max_frames || pos[s] >= CTX - 2;
                if cap && !eos && attempt[s] < samp[s].rerolls {
                    attempt[s] += 1;
                    if !on_event(dev, Event::Reroll { s, attempt: attempt[s], frames: out[s].len() }) { return Ok(()); }
                    restart.push(s);
                    continue;
                }
                if eos || cap {
                    done[s] = true;
                    if !on_done(dev, s, std::mem::take(&mut out[s]), if eos { End::Eos } else { End::Cap }, self.gpu_s) { return Ok(()); }
                }
            }
            if !restart.is_empty() {
                // a re-rolled sequence starts over in its own slot: its prompt again (the other slots'
                // rows and caches are untouched), its first input row, an empty history
                let mut rows: Vec<(RowAt, &[f32])> = Vec::new();
                for &s in &restart {
                    let p = &prompts[s];
                    let m = p.rows.len() / D;
                    rows.extend((0..m - 1).map(|i| (RowAt { slot: s, pos: i }, &p.rows[i * D..(i + 1) * D])));
                    out[s].clear();
                    fs[s] = 0;
                    pos[s] = m - 1;
                    self.state.clear_hist(dev, s)?;
                }
                if !self.prefill_rows(dev, &rows, &mut on_event)? { return Ok(()); }
                let prog = &self.frames[n - 1];
                for &s in &restart { let p = &prompts[s]; prog.write_x_row(dev, s, &p.rows[(p.rows.len() / D - 1) * D..])?; }
            }
        }
        Ok(())
    }

    /// Copy the prefix K/V of `slot` to the stash (`out`) or back (`!out`).
    fn stash_copy(&mut self, dev: &mut Device, slot: usize, rows: usize, buf: &Buffer, out: bool) -> Result<(), Error> {
        let n = (rows * KW * 4) as u64;
        let at = (slot * CTX * KW * 4) as u64;
        let sb = Device::handle(buf);
        let mut reg = Vec::with_capacity(2 * TLAYERS);
        for l in 0..TLAYERS {
            for (k, c) in [(0, &self.state.tk[l]), (1, &self.state.tv[l])] {
                let so = ((2 * l + k) as u64) * n;
                reg.push(if out { (Device::handle(c), at, sb, so, n) } else { (sb, so, Device::handle(c), at, n) });
            }
        }
        self.gpu_s += dev.copy_timed(&reg)?;
        Ok(())
    }

    fn prefix_key(p: &Prompt) -> [u8; 32] { *blake3::hash(&f32b(&p.rows[..p.prefix * D])).as_bytes() }

    /// Start sequence `p` in talker `slot` (any slot: the 1-row frame program reads it from the row's
    /// position): its cached prefix K/V restored if this voice and language were seen, so `seq_prefill`
    /// runs only the rows after it. A row's K/V depend only on the rows before it in its own slot, so
    /// a restored prefix is bit-identical to a recomputed one.
    pub fn seq(&mut self, dev: &mut Device, slot: usize, p: &Prompt, samp: Sampling) -> Result<Seq, Error> {
        let m = p.rows.len() / D;
        if m < 2 || m >= CTX / 2 || slot >= SLOTS { return Err(Error::Input(format!("qwen-tts: prompt of {m} rows in slot {slot}"))); }
        let mut s = Seq { slot, samp, next_row: 0, pos: m - 1, fs: 0, attempt: 0, frames: 0, started: false, end: None };
        self.restore(dev, &mut s, p)?;
        Ok(s)
    }
    fn restore(&mut self, dev: &mut Device, s: &mut Seq, p: &Prompt) -> Result<(), Error> {
        s.next_row = 0;
        if p.prefix == 0 { return Ok(()); }
        let key = Self::prefix_key(p);
        if let Some(i) = self.stash.iter().position(|e| e.0 == key && e.1 == p.prefix) {
            let e = self.stash.remove(i);
            let r = self.stash_copy(dev, s.slot, e.1, &e.2, false);
            self.stash.push(e);
            r?;
            s.next_row = p.prefix;
        }
        Ok(())
    }
    /// Whether `s` is prefilled (ready for `seq_frame`).
    pub fn seq_ready(s: &Seq, p: &Prompt) -> bool { s.next_row >= p.rows.len() / D - 1 }
    /// One prefill run (up to PREFILL_ROWS rows) of `s`; true once it is ready.
    pub fn seq_prefill(&mut self, dev: &mut Device, s: &mut Seq, p: &Prompt) -> Result<bool, Error> {
        let m = p.rows.len() / D;
        if Self::seq_ready(s, p) { return Ok(true); }
        let k = (PREFILL_ROWS as usize).min(m - 1 - s.next_row);
        let at: Vec<RowAt> = (s.next_row..s.next_row + k).map(|i| RowAt { slot: s.slot, pos: i }).collect();
        let before = s.next_row;
        let st = self.prefill.run_prefill(dev, &p.rows[s.next_row * D..(s.next_row + k) * D], &at)?;
        self.note(&st);
        s.next_row += k;
        // the run that crossed the prefix: stash it once
        if p.prefix > 0 && before < p.prefix && s.next_row >= p.prefix {
            let key = Self::prefix_key(p);
            if !self.stash.iter().any(|e| e.0 == key && e.1 == p.prefix) {
                if self.stash.len() >= STASH { let e = self.stash.remove(0); dev.free(e.2); }
                let buf = dev.alloc(Residence::Gtt, (2 * TLAYERS * p.prefix * KW * 4) as u64)?;
                if let Err(e) = self.stash_copy(dev, s.slot, p.prefix, &buf, true) { dev.free(buf); return Err(e); }
                self.stash.push((key, p.prefix, buf));
            }
        }
        Ok(Self::seq_ready(s, p))
    }
    /// One frame of `s` on the 1-row frame program (prefilled first).
    pub fn seq_frame(&mut self, dev: &mut Device, s: &mut Seq, p: &Prompt) -> Result<StepOut, Error> {
        if !Self::seq_ready(s, p) || s.end.is_some() { return Err(Error::Plan("qwen-tts: a frame of a sequence not ready".into())); }
        let m = p.rows.len() / D;
        let x = if s.started { None } else {
            // the 1-row program's sampler history is row 0, whatever the talker slot
            self.state.clear_hist(dev, 0)?;
            Some(&p.rows[(m - 1) * D..])
        };
        s.started = true;
        let t = p.trailing.len() / D;
        let trail = if s.fs < t { &p.trailing[s.fs * D..(s.fs + 1) * D] } else { &p.tts_pad[..] };
        let rowp = [[reroll_seed(s.samp.seed, s.attempt), s.fs as u32, (s.fs < 2) as u32, s.samp.temperature.to_bits()]];
        let prog = &self.frames[0];
        let st = prog.run_frame(dev, x, &[RowAt { slot: s.slot, pos: s.pos.min(CTX - 2) }], trail, &rowp)?;
        let codes = prog.codes(dev)?[0];
        self.note(&st);
        s.fs += 1;
        let eos = codes[0] == CODEC_EOS;
        if !eos { s.frames += 1; s.pos += 1; }
        let cap = s.frames >= s.samp.max_frames || s.pos >= CTX - 2;
        if cap && !eos && s.attempt < s.samp.rerolls {
            s.attempt += 1;
            s.frames = 0;
            s.fs = 0;
            s.pos = m - 1;
            s.started = false;
            self.restore(dev, s, p)?;
            return Ok(StepOut { codes: Some(codes), end: None, reroll: true });
        }
        let end = if eos { Some(End::Eos) } else if cap { Some(End::Cap) } else { None };
        s.end = end;
        Ok(StepOut { codes: (!eos).then_some(codes), end, reroll: false })
    }

    pub fn free(self, dev: &mut Device) {
        for e in self.stash { dev.free(e.2); }
        self.prefill.free(dev);
        for f in self.frames { f.free(dev); }
        self.state.free(dev);
        self.weights.free(dev);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn quant_formats() {
        let f = |q: Quant| pack_specs(q).into_iter().map(|(n, _, _, f)| (n, f)).collect::<HashMap<_, _>>();
        let (h, p, a) = (f(Quant::F16), f(Quant::I8Pred), f(Quant::I8All));
        assert!(h.values().all(|f| *f != Format::I8Rows));
        for n in ["p0.qkv", "p4.down", "p.head"] { assert_eq!((p[n], a[n]), (Format::I8Rows, Format::I8Rows), "{n}"); }
        for n in ["t0.qkv", "t27.gu", "t.head"] { assert_eq!((p[n], a[n]), (Format::F16Rows, Format::I8Rows), "{n}"); }
        // never quantised: norms, the embeddings, the text projection
        for n in ["t.norm", "p.norm", "p0.n1", "t3.qkn", "codec_emb", "text.emb", "text.fc1"] { assert_ne!(a[n], Format::I8Rows, "{n}"); }
        for q in [Quant::F16, Quant::I8Pred, Quant::I8All] { assert_eq!(Quant::parse(match q { Quant::F16 => "f16", Quant::I8Pred => "i8pred", Quant::I8All => "i8" }).unwrap(), q); }
    }
}
