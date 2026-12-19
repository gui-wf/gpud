//! granite-4.2-3b (ibm-granite/granite-4.2-3b, the describe stage's text model) on the kernel library:
//! greedy generation with a KV cache, chunked prefill and a one-row decode step.
//!
//! Architecture (the checkpoint's config.json, `GraniteForCausalLM`, and the GGUF's metadata agree):
//! a dense decoder, no Mamba/SSM layers. 40 layers, width 2560, 40 query heads and 8 KV heads of 64
//! (GQA, 5 query heads per KV head), SwiGLU FFN 8192, RMSNorm eps 1e-5 (pre-norm), RoPE (HF rotate_half,
//! all 64 dims, theta 1e7), no biases, attention scale `attention_multiplier` 1/64 (not 1/sqrt(64)),
//! embedding, residual and logits multipliers 1.0, untied lm_head, vocabulary 100352.
//!
//! Weights: every matrix int8 rows with an f32 scale per row (symmetric absmax, packed once from the
//! bf16 checkpoint); norms f32; the embedding table f16 rows, read on the host (one row per token, never
//! uploaded). q|k|v are fused into one [3584, 2560] matrix and gate|up into one [16384, 2560].
//!
//! Programs:
//! - prefill, one per chunk bucket of C rows: per layer K20 RMSNORM, K15 q|k|v (f32), K20 ROPE_KV
//!   (rotated q, rotated k and v straight into the cache rows of their positions), K18 causal flash GQA
//!   attention over the cache, K15 o + residual, RMSNORM, K15 gate|up (f32), K20 SWIGLU, K15 down +
//!   residual. The last layer stops after its K/V: nothing else of it is read. No head.
//! - decode, one row: the same layers on K3 W_I8 (the same int8 bytes), final RMSNORM, K3 head to
//!   f32 logits read back; argmax and top-k on the host (K9 takes at most 65536 ids).
//!   A request's JSON Schema masks the host's choice to the tokens that keep the output valid
//!   (`json_schema`); without one no mask is built.
//! A prompt of n tokens prefills tokens 0..n-2 in chunks and feeds token n-1 to the decode step, whose
//! logits give the first generated token.
//!
//! Invariance: every op is row-independent except attention, and a row attends exactly its own
//! positions 0..pos (the cache rows written by earlier chunks or this one). On K18 a row's bits also
//! depend on the keys its 16-row tile stages (those below the tile's longest row; the matrix units'
//! sums are not exact in the zero products), and tiles are sequence rows 16t .. 16t + 15 in every
//! chunking (buckets are multiples of 16, chunks start at 0); padding rows attend one key, so they
//! never widen a tile. Padding rows of a chunk sit at the scratch position CTX - 1 (never
//! live: a sequence holds at most CTX - 1 positions), so a prompt's tokens do not depend on how it was
//! chunked (tests check it).
//!
//! Prefix reuse: the cache keeps the rows the last prefills wrote (`prefix`, their tokens). A new
//! prompt that starts with those tokens skips them: its prefill starts at the longest common prefix
//! rounded down to a whole 16-row tile, so every row it computes sees the same tiles, keys and chunk
//! starts as a prefill from position 0, and its logits are bit-identical (tests check it). Rows the
//! decode step wrote (the prompt's last token, generated tokens) are never reused: K3 rounds
//! differently from the prefill GEMM. GRANITE_LM_PREFIX=0 turns it off (the A/B measure).
//!
//! Snapshots: before a new prompt overwrites cached rows that no snapshot holds, the cache's prefix
//! is copied (GPU copies, timed, each submission under HARD_SLICE_MS) into a snapshot buffer, within
//! a byte budget the worker sets from measured memory headroom (`set_snapshot_budget`; 0, the
//! default, keeps none). A prompt whose longest common prefix is in a snapshot copies those rows
//! back first. Copies change no bit, so the same invariance holds (tests check it).

use crate::backend::Backend;
use crate::blob::{self, Blob, Format};
use crate::json_schema::{Grammar, Mask, Matcher, Vocab};
use std::sync::Arc;
use crate::ops;
use crate::plan::{Builder, Kind, Program, RunStats, T};
use crate::vk::*;
use crate::Error;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

pub const D: usize = 2560;
pub const HEADS: usize = 40;
pub const HKV: usize = 8;
pub const HD: usize = 64;
pub const QW: usize = HEADS * HD;
pub const KW: usize = HKV * HD;
pub const QKV: usize = QW + 2 * KW;
pub const FF: usize = 8192;
pub const LAYERS: usize = 40;
pub const VOCAB: usize = 100352;
/// Context of the cache (llama-server's `-c 4096` in the describe stage).
pub const CTX: usize = 4096;
pub const ROPE_THETA: f64 = 1e7;
pub const EPS: f32 = 1e-5;
pub const ATTN_SCALE: f32 = 0.015625;
/// `<|im_end|>` (config eos_token_id) and `<|end_of_text|>`: generation stops at either.
pub const STOP: [u32; 2] = [100257, 100256];
/// Prefill chunk buckets (rows); a chunk's tokens do not depend on the bucket.
pub const CHUNKS: [u32; 3] = [32, 128, 512];
/// K18's row tile: prefix reuse resumes a prefill on a multiple of it.
pub const TILE: usize = 16;
/// The buckets built: CHUNKS, or GRANITE_LM_CHUNKS="32,128" (tests and benches).
pub fn chunk_buckets() -> Vec<u32> {
    std::env::var("GRANITE_LM_CHUNKS").ok().map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).collect::<Vec<u32>>()).filter(|v| !v.is_empty()).unwrap_or_else(|| CHUNKS.to_vec())
}
/// Cache bytes of one sequence row: k and v of every layer.
pub const ROW_BYTES: u64 = (LAYERS * 2 * KW * 2) as u64;
/// A snapshot holds at least this many rows (smaller prefixes are cheap to prefill again).
pub const SNAP_MIN_ROWS: usize = 128;
/// Bytes copied per submission (on the 860M a GTT-to-GTT copy runs at tens of GB/s: a few ms).
const COPY_BYTES: u64 = 48 << 20;
/// Slice target in ms of GPU time per submission (as the other models).
pub const SLICE_MS: f64 = 4.0;
pub const PRECISION: &str = "granite-lm-i8rows-f16act-f32res-v1";
/// Pack options: they enter the blob's content address.
pub const PACK_OPTIONS: &str = "granite-4.2-3b i8rows+f16embed+f32norm v1";

/// A dense decoder this engine runs: the shape, the attention and RoPE constants and the checkpoint's
/// conventions. granite-4.2-3b and Qwen3-4B-Instruct-2507 differ in head width (64 against 128), in
/// Qwen3's per-head RMSNorm on q and k before RoPE (K21 QKN_ROPE instead of K20 ROPE_KV) and in the
/// tied lm_head (packed from the embedding table).
#[derive(Debug)]
pub struct Arch {
    pub name: &'static str,
    pub d: usize, pub heads: usize, pub hkv: usize, pub hd: usize, pub ff: usize, pub layers: usize, pub vocab: usize,
    pub ctx: usize, pub theta: f64, pub eps: f32, pub attn_scale: f32,
    pub stop: &'static [u32],
    /// Qwen3: q_norm / k_norm per head before RoPE.
    pub qk_norm: bool,
    /// The lm_head is the embedding table (tie_word_embeddings).
    pub tied: bool,
    /// The generation prompt carries an empty think block (granite's `--reasoning off`).
    pub think_stub: bool,
    pub precision: &'static str,
    pub pack_options: &'static str,
    /// The checkpoint's tensor prefix (Qwen3.5 nests the text model under `model.language_model.`).
    pub prefix: &'static str,
    /// Qwen3.5: Gated DeltaNet layers between gated attention layers (None: every layer attends).
    pub hybrid: Option<Hybrid>,
}

/// Qwen3.5's hybrid stack (config.json `layer_types`, `full_attention_interval`): every `every`-th
/// layer is gated attention (q_proj also yields a sigmoid gate on the attention output, RoPE on the
/// first `rot` dims of each head only, RMSNorm weights stored as w - 1); the others are Gated DeltaNet
/// with `nk` key heads and `nv` value heads of 128 and a causal conv of 4 taps on q|k|v.
#[derive(Debug)]
pub struct Hybrid { pub every: usize, pub nk: usize, pub nv: usize, pub rot: usize }
impl Hybrid {
    pub fn full(&self, l: usize) -> bool { l % self.every == self.every - 1 }
    /// Conv channels q | k | v.
    pub fn c(&self) -> usize { (2 * self.nk + self.nv) * 128 }
    /// The fused input projection of a DeltaNet layer: q|k|v, z, b, a.
    pub fn proj(&self) -> usize { self.c() + self.nv * 128 + 2 * self.nv }
    /// Bytes of one DeltaNet layer's recurrent state and conv state.
    pub fn st_bytes(&self) -> u64 { (self.nv * 128 * 128 * 4) as u64 }
    pub fn cs_bytes(&self) -> u64 { (3 * self.c() * 4) as u64 }
}
impl Arch {
    pub fn qw(&self) -> usize { self.heads * self.hd }
    pub fn kw(&self) -> usize { self.hkv * self.hd }
    /// q | k | v, then the attention gate (hybrid) of the fused projection.
    pub fn qkv(&self) -> usize { self.qw() + 2 * self.kw() + if self.hybrid.is_some() { self.qw() } else { 0 } }
    /// The layers that attend (and so own KV cache rows).
    pub fn kv_layers(&self) -> usize { match &self.hybrid { Some(h) => (0..self.layers).filter(|&l| h.full(l)).count(), None => self.layers } }
    /// Cache bytes of one sequence row: k and v of every attending layer.
    pub fn row_bytes(&self) -> u64 { (self.kv_layers() * 2 * self.kw() * 2) as u64 }
    /// RoPE dims per head.
    pub fn rot(&self) -> usize { self.hybrid.as_ref().map_or(self.hd, |h| h.rot) }
}

pub static GRANITE: Arch = Arch { name: "granite-4.2-3b", d: D, heads: HEADS, hkv: HKV, hd: HD, ff: FF, layers: LAYERS, vocab: VOCAB, ctx: CTX, theta: ROPE_THETA, eps: EPS,
    attn_scale: ATTN_SCALE, stop: &STOP, qk_norm: false, tied: false, think_stub: true, precision: PRECISION, pack_options: PACK_OPTIONS, prefix: "model.", hybrid: None };

/// Qwen/Qwen3-4B-Instruct-2507 (config.json, `Qwen3ForCausalLM`): 36 layers, width 2560, 32 query heads
/// and 8 KV heads of 128, SwiGLU FFN 9728, RMSNorm eps 1e-6, q/k RMSNorm per head, RoPE theta 5e6 on all
/// 128 dims, scale 128^-0.5, no biases, tied embeddings, vocabulary 151936. A non-thinking model: no
/// think block. Stops at `<|im_end|>` (eos 151645) and `<|endoftext|>` (151643).
pub static QWEN3_4B: Arch = Arch { name: "qwen3-4b-instruct-2507", d: 2560, heads: 32, hkv: 8, hd: 128, ff: 9728, layers: 36, vocab: 151936, ctx: 4096, theta: 5e6, eps: 1e-6,
    attn_scale: 0.088388346, stop: &[151645, 151643], qk_norm: true, tied: true, think_stub: false,
    precision: "qwen3-lm-i8rows-f16act-f32res-v1", pack_options: "qwen3-4b-instruct-2507 i8rows+f16embed+f32norm+tiedhead v1", prefix: "model.", hybrid: None };

/// Qwen/Qwen3.5-4B (config.json `text_config`, `Qwen3_5ForConditionalGeneration`; the vision tower and
/// the MTP head are not packed): 32 layers, width 2560, SwiGLU FFN 9216, eps 1e-6, vocabulary 248320,
/// tied embeddings. Layers 3, 7, .. 31 are gated attention (16 query and 4 KV heads of 256, q/k
/// RMSNorm, RoPE theta 1e7 on the first 64 dims, scale 256^-0.5, out * sigmoid(gate)); the other 24
/// are Gated DeltaNet (16 key and 32 value heads of 128). Every RMSNorm but the DeltaNet's gated one
/// scales by 1 + w (packed as 1 + w). The prompt is the checkpoint's template with thinking off.
/// Stops at `<|im_end|>` (248046) and `<|endoftext|>` (config eos 248044).
pub static QWEN35_4B: Arch = Arch { name: "qwen3.5-4b", d: 2560, heads: 16, hkv: 4, hd: 256, ff: 9216, layers: 32, vocab: 248320, ctx: 4096, theta: 1e7, eps: 1e-6,
    attn_scale: 0.0625, stop: &[248046, 248044], qk_norm: true, tied: true, think_stub: false,
    precision: "qwen35-lm-i8rows-f16act-f32res-f32state-v1", pack_options: "qwen3.5-4b i8rows+f16embed+f32norm1p+tiedhead v1", prefix: "model.language_model.",
    hybrid: Some(Hybrid { every: 4, nk: 16, nv: 32, rot: 64 }) };

/// The text models of this engine.
pub static ARCHS: [&Arch; 3] = [&GRANITE, &QWEN3_4B, &QWEN35_4B];
pub fn arch(name: &str) -> Option<&'static Arch> { ARCHS.iter().copied().find(|a| a.name == name) }

fn cpu_now() -> f64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
    ts.tv_sec as f64 + ts.tv_nsec as f64 * 1e-9
}
fn f32b(v: &[f32]) -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() }
fn u32b(v: &[u32]) -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() }

// ------------------------------------------------------------------------------------------- packing

/// The checkpoint's safetensors shards (model.safetensors.index.json), sorted: the pack's sources.
pub fn shards(model_dir: &Path) -> Result<Vec<PathBuf>, Error> {
    let ix: serde_json::Value = serde_json::from_slice(&std::fs::read(model_dir.join("model.safetensors.index.json"))?).map_err(|e| Error::Input(e.to_string()))?;
    let mut v: Vec<PathBuf> = ix["weight_map"].as_object().ok_or_else(|| Error::Input("index: no weight_map".into()))?.values().filter_map(|f| f.as_str()).map(|f| model_dir.join(f)).collect();
    v.sort();
    v.dedup();
    Ok(v)
}

/// (blob name, shape, sources concatenated along dim 0, format).
fn pack_specs(a: &Arch) -> Vec<(String, Vec<u64>, Vec<String>, Format)> {
    if a.hybrid.is_some() { return pack_specs_hybrid(a); }
    let (d, f) = (a.d as u64, a.ff as u64);
    let m = |s: &str| format!("{}{s}", a.prefix);
    let mut v = vec![("embed".to_string(), vec![a.vocab as u64, d], vec![m("embed_tokens.weight")], Format::F16Rows)];
    for l in 0..a.layers {
        let p = |s: &str| m(&format!("layers.{l}.{s}"));
        v.push((format!("l{l}.qkv"), vec![a.qkv() as u64, d], vec![p("self_attn.q_proj.weight"), p("self_attn.k_proj.weight"), p("self_attn.v_proj.weight")], Format::I8Rows));
        v.push((format!("l{l}.o"), vec![d, a.qw() as u64], vec![p("self_attn.o_proj.weight")], Format::I8Rows));
        v.push((format!("l{l}.gu"), vec![2 * f, d], vec![p("mlp.gate_proj.weight"), p("mlp.up_proj.weight")], Format::I8Rows));
        v.push((format!("l{l}.down"), vec![d, f], vec![p("mlp.down_proj.weight")], Format::I8Rows));
        v.push((format!("l{l}.n1"), vec![d], vec![p("input_layernorm.weight")], Format::F32));
        v.push((format!("l{l}.n2"), vec![d], vec![p("post_attention_layernorm.weight")], Format::F32));
        if a.qk_norm { v.push((format!("l{l}.qkn"), vec![2 * a.hd as u64], vec![p("self_attn.q_norm.weight"), p("self_attn.k_norm.weight")], Format::F32)); }
    }
    v.push(("norm".into(), vec![d], vec![m("norm.weight")], Format::F32));
    let head = if a.tied { m("embed_tokens.weight") } else { "lm_head.weight".into() };
    v.push(("head".into(), vec![a.vocab as u64, d], vec![head], Format::I8Rows));
    v
}

/// Qwen3.5's tensors. A source `name|tf` is transformed: `p1` adds 1 (the 1 + w norms), `q` and
/// `gate` take the query or the gate half of each head of q_proj (its rows interleave them per head).
/// Attention layers fuse q | k | v | gate.
fn pack_specs_hybrid(a: &Arch) -> Vec<(String, Vec<u64>, Vec<String>, Format)> {
    let hy = a.hybrid.as_ref().unwrap();
    let (d, f) = (a.d as u64, a.ff as u64);
    let m = |s: &str| format!("{}{s}", a.prefix);
    let mut v = vec![("embed".to_string(), vec![a.vocab as u64, d], vec![m("embed_tokens.weight")], Format::F16Rows)];
    for l in 0..a.layers {
        let p = |s: &str| m(&format!("layers.{l}.{s}"));
        if hy.full(l) {
            v.push((format!("l{l}.qkv"), vec![a.qkv() as u64, d], vec![p("self_attn.q_proj.weight|q"), p("self_attn.k_proj.weight"), p("self_attn.v_proj.weight"), p("self_attn.q_proj.weight|gate")], Format::I8Rows));
            v.push((format!("l{l}.o"), vec![d, a.qw() as u64], vec![p("self_attn.o_proj.weight")], Format::I8Rows));
            v.push((format!("l{l}.qkn"), vec![2 * a.hd as u64], vec![p("self_attn.q_norm.weight|p1"), p("self_attn.k_norm.weight|p1")], Format::F32));
        } else {
            let la = |s: &str| p(&format!("linear_attn.{s}"));
            v.push((format!("l{l}.in"), vec![hy.proj() as u64, d], vec![la("in_proj_qkv.weight"), la("in_proj_z.weight"), la("in_proj_b.weight"), la("in_proj_a.weight")], Format::I8Rows));
            v.push((format!("l{l}.out"), vec![d, (hy.nv * 128) as u64], vec![la("out_proj.weight")], Format::I8Rows));
            v.push((format!("l{l}.dnp"), vec![(4 * hy.c() + 2 * hy.nv) as u64], vec![la("conv1d.weight"), la("A_log"), la("dt_bias")], Format::F32));
            v.push((format!("l{l}.dnn"), vec![128], vec![la("norm.weight")], Format::F32));
        }
        v.push((format!("l{l}.gu"), vec![2 * f, d], vec![p("mlp.gate_proj.weight"), p("mlp.up_proj.weight")], Format::I8Rows));
        v.push((format!("l{l}.down"), vec![d, f], vec![p("mlp.down_proj.weight")], Format::I8Rows));
        v.push((format!("l{l}.n1"), vec![d], vec![p("input_layernorm.weight|p1")], Format::F32));
        v.push((format!("l{l}.n2"), vec![d], vec![p("post_attention_layernorm.weight|p1")], Format::F32));
    }
    v.push(("norm".into(), vec![d], vec![m("norm.weight|p1")], Format::F32));
    v.push(("head".into(), vec![a.vocab as u64, d], vec![m("embed_tokens.weight")], Format::I8Rows));
    v
}

/// A source tensor of `pack_specs` as f32, its `|tf` transform applied.
fn source_f32(a: &Arch, sts: &[safetensors::SafeTensors], src: &str) -> Result<Vec<f32>, Error> {
    let (name, tf) = src.split_once('|').unwrap_or((src, ""));
    let t = sts.iter().find_map(|s| s.tensor(name).ok()).ok_or_else(|| Error::Blob(format!("no tensor {name}")))?;
    let mut x = blob::tensor_f32(&t)?;
    match tf {
        "" => {}
        "p1" => for v in &mut x { *v += 1.0; },
        "q" | "gate" => {
            let (hd, k) = (a.hd, a.d);
            if x.len() != a.heads * 2 * hd * k { return Err(Error::Blob(format!("{name}: {} values, not {} heads of q and gate", x.len(), a.heads))); }
            let o = if tf == "q" { 0 } else { hd };
            x = (0..a.heads).flat_map(|h| x[(h * 2 * hd + o) * k..(h * 2 * hd + o + hd) * k].to_vec()).collect();
        }
        o => return Err(Error::Blob(format!("{name}: transform {o}"))),
    }
    Ok(x)
}

/// Pack the bf16 checkpoint (its shards) into the blob at `out`, one tensor at a time.
pub fn pack(shards: &[PathBuf], out: &Path) -> Result<(), Error> { pack_arch(&GRANITE, shards, out) }

/// `pack` for any architecture.
pub fn pack_arch(a: &Arch, shards: &[PathBuf], out: &Path) -> Result<(), Error> {
    let maps: Vec<memmap2::Mmap> = shards.iter().map(|p| { let f = std::fs::File::open(p)?; Ok(unsafe { memmap2::Mmap::map(&f)? }) }).collect::<Result<_, Error>>()?;
    let sts: Vec<safetensors::SafeTensors> = maps.iter().map(|m| safetensors::SafeTensors::deserialize(m).map_err(|e| Error::Blob(format!("safetensors: {e}")))).collect::<Result<_, _>>()?;
    let specs = pack_specs(a);
    let names: Vec<(String, Vec<u64>)> = specs.iter().map(|(n, s, _, _)| (n.clone(), s.clone())).collect();
    let fmt: HashMap<String, Format> = specs.iter().map(|(n, _, _, f)| (n.clone(), *f)).collect();
    blob::write_with(out, &names, |i| {
        let mut v = Vec::new();
        for src in &specs[i].2 { v.extend(source_f32(a, &sts, src)?); }
        Ok(v)
    }, |n, _| fmt.get(n).copied())?;
    Ok(())
}

// ------------------------------------------------------------------------------------------- weights

pub struct Weights {
    pub a: &'static Arch,
    pub address: [u8; 32],
    blob: Blob,
    /// name -> (buffer, int8 scale offset)
    bufs: HashMap<String, (Buffer, u64)>,
}

impl Weights {
    pub fn load(dev: &mut Device, a: &'static Arch, blob_path: &Path) -> Result<Weights, Error> {
        let b = Blob::open(blob_path)?;
        let mut bufs = HashMap::new();
        for (name, e) in &b.entries {
            if name == "embed" { continue; }
            bufs.insert(name.clone(), (b.upload(dev, name, Residence::Gtt)?, e.scale_offset));
        }
        Ok(Weights { a, address: b.index_hash, blob: b, bufs })
    }
    fn get(&self, name: &str) -> Result<(BufRef, u64), Error> {
        self.bufs.get(name).map(|(b, s)| (Device::handle(b), *s)).ok_or_else(|| Error::Blob(format!("no weight {name}")))
    }
    /// The f32 embedding of each token (host lookup of the f16 table).
    pub fn embed(&self, ids: &[u32]) -> Result<Vec<f32>, Error> {
        let t = self.blob.bytes("embed")?;
        let d = self.a.d;
        let mut v = Vec::with_capacity(ids.len() * d);
        for &id in ids {
            if id as usize >= self.a.vocab { return Err(Error::Input(format!("token {id} outside the vocabulary"))); }
            let row = &t[id as usize * d * 2..(id as usize + 1) * d * 2];
            v.extend(row.chunks_exact(2).map(|c| half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()));
        }
        Ok(v)
    }
    pub fn free(self, dev: &mut Device) { for (_, (b, _)) in self.bufs { dev.free(b); } }
}

/// The KV cache of one sequence ([CTX, KW] f16 per attending layer, k and v), the RoPE table
/// [CTX, rot] f32 and (hybrid) every DeltaNet layer's recurrent state [NV, 128, 128] and conv state
/// [3, C] f32, each in one buffer, layer after layer.
pub struct Cache { k: Vec<Buffer>, v: Vec<Buffer>, table: Buffer, st: Option<Buffer>, cs: Option<Buffer> }

/// HF's default RoPE: inv_freq[j] = 1 / theta^(2j / 64) in f32, angle = f32(pos) * inv_freq (one f32
/// product, as the f32 matmul of positions by inv_freq), cos and sin of the f32 angle rounded to f32.
pub fn rope_table() -> Vec<f32> { rope_table_for(ROPE_THETA, HD, CTX) }

/// `rope_table` for heads of `hd` over `ctx` positions: cos in [0, hd/2), sin in [hd/2, hd).
pub fn rope_table_for(theta: f64, hd: usize, ctx: usize) -> Vec<f32> {
    let inv: Vec<f32> = (0..hd / 2).map(|j| { let p = (theta as f32 as f64).powf((2 * j) as f32 as f64 / hd as f64) as f32; 1.0f32 / p }).collect();
    let mut t = vec![0f32; ctx * hd];
    for pos in 0..ctx {
        for j in 0..hd / 2 {
            let a = (pos as f32 * inv[j]) as f64;
            t[pos * hd + j] = a.cos() as f32;
            t[pos * hd + hd / 2 + j] = a.sin() as f32;
        }
    }
    t
}

impl Cache {
    pub fn new(dev: &mut Device, a: &Arch) -> Result<Cache, Error> {
        let bytes = (a.ctx * a.kw() * 2) as u64;
        let mut k = Vec::new();
        let mut v = Vec::new();
        // zeroed: calibration reads the whole cache (finite values, the same work every time)
        let zero = vec![0u8; bytes as usize];
        for _ in 0..a.kv_layers() {
            let (kb, vb) = (dev.alloc(Residence::Gtt, bytes)?, dev.alloc(Residence::Gtt, bytes)?);
            dev.upload(&kb, 0, &zero)?;
            dev.upload(&vb, 0, &zero)?;
            k.push(kb);
            v.push(vb);
        }
        let table = dev.alloc(Residence::Gtt, (a.ctx * a.rot() * 4) as u64)?;
        dev.upload(&table, 0, &f32b(&rope_table_for(a.theta, a.rot(), a.ctx)))?;
        let (mut st, mut cs) = (None, None);
        if let Some(h) = &a.hybrid {
            let n = (a.layers - a.kv_layers()) as u64;
            for (slot, bytes) in [(&mut st, n * h.st_bytes()), (&mut cs, n * h.cs_bytes())] {
                let b = dev.alloc(Residence::Gtt, bytes)?;
                dev.upload(&b, 0, &vec![0u8; bytes as usize])?;
                *slot = Some(b);
            }
        }
        Ok(Cache { k, v, table, st, cs })
    }
    pub fn free(self, dev: &mut Device) {
        for b in self.k.into_iter().chain(self.v).chain(self.st).chain(self.cs) { dev.free(b); }
        dev.free(self.table);
    }
}

// ------------------------------------------------------------------------------------------ programs

/// Projections of the decode row: K3 (one row), or K15 (the prefill GEMM on a 16-row tile).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecKernel { Gemv, I8Gemm }
pub const DEFAULT_DEC: DecKernel = DecKernel::Gemv;
impl DecKernel { pub fn name(self) -> &'static str { match self { DecKernel::Gemv => "k3i8", DecKernel::I8Gemm => "k15" } } }

/// The device runs this model: its int8 GEMM (K15) needs cooperative matrices (K1). The worker lists
/// the model as runnable only then (serve.rs `runnable`), which is how clients pick their engine.
pub fn runs_on(caps: &crate::caps::Caps) -> bool { caps.has_k1() }

/// Prefill attention on K18 (the matrix units) where the device has them, unless GRANITE_LM_ATTN=k19
/// (the A/B measure); else K19. The two accumulate differently, so the choice is in `Backend` (through
/// the pipelines) like every other.
fn flash(dev: &Device) -> bool { dev.caps().has_k1() && std::env::var("GRANITE_LM_ATTN").map(|v| v != "k19").unwrap_or(true) }

/// The int8 GEMM's contract: f32 C, with or without the f32 residual. Its tile is the device's schedule
/// (on the 860M the shipped table holds the MEASURED best: 2x2 MMA tiles per subgroup, 4x2 subgroups,
/// 4 k-steps per stage and the direct store where the rows fill 128-row blocks, else 2x4 tiles, 1x2
/// subgroups staged; 512-row prefill GEMM ms per chunk: staged 1747, direct 2,4,2,2,4 1534, 4,4,2,2,4
/// 1927, 2,4,4,2,4 1819, 4,4,2,2,2 1512, 2,2,4,2,4 1435).
fn i8c(res: bool) -> GemmI8Contract { GemmI8Contract { OUT_F32: true, HAS_RES: res } }

struct Ctx<'a> { b: Builder, w: &'a Weights, ext: HashMap<String, T>, rows: usize }

impl<'a> Ctx<'a> {
    fn ext(&mut self, name: &str) -> Result<T, Error> {
        if let Some(t) = self.ext.get(name) { return Ok(*t); }
        let (r, _) = self.w.get(name)?;
        let t = self.b.external(name, Kind::Weight, r);
        self.ext.insert(name.into(), t);
        Ok(t)
    }
    /// (int8 matrix view, scale view) of an I8Rows entry of n rows of k.
    fn mat(&mut self, name: &str, n: usize, k: usize) -> Result<(T, T), Error> {
        let key = format!("{name}#q");
        if let (Some(q), Some(s)) = (self.ext.get(&key).copied(), self.ext.get(&format!("{name}#s")).copied()) { return Ok((q, s)); }
        let (_, so) = self.w.get(name)?;
        let t = self.ext(name)?;
        let q = self.b.view(&key, t, 0, (n * k) as u64)?;
        let s = self.b.view(&format!("{name}#s"), t, so, (n * 4) as u64)?;
        self.ext.insert(key, q);
        self.ext.insert(format!("{name}#s"), s);
        Ok((q, s))
    }
    fn inter(&mut self, name: &str, bytes: usize) -> T { self.b.tensor(name, Kind::Intermediate, bytes as u64) }
    fn norm(&mut self, label: &str, x: T, g: &str, out32: bool) -> Result<T, Error> {
        let gt = self.ext(g)?;
        let (d, eps) = (self.w.a.d, self.w.a.eps);
        let y = self.inter(&format!("{label}.y"), self.rows * d * if out32 { 4 } else { 2 });
        ops::rmsnorm(&mut self.b, label, out32, LmGluePush { rows: self.rows as u32, W: d as u32, ldi: d as u32, ldo: d as u32, QW: 0, KW: 0, eps }, x, y, gt)?;
        Ok(y)
    }
    /// y = x . W^T * scale (+ res): K15 for chunks, K3 or K15 for the decode row.
    #[allow(clippy::too_many_arguments)]
    fn lin(&mut self, label: &str, x: T, k: usize, wname: &str, n: usize, res: Option<T>, dec: Option<DecKernel>, out: Option<T>) -> Result<T, Error> {
        let (q, s) = self.mat(wname, n, k)?;
        let y = match out { Some(y) => y, None => self.inter(&format!("{label}.y"), self.rows * n * 4) };
        let r = self.rows as u32;
        match dec {
            Some(DecKernel::Gemv) => ops::gemv(&mut self.b, label, GemvRowsContract { RMAX: 1, ACT: 0, HAS_BIAS: false, HAS_RES: res.is_some(), RES_FIRST: false, OUT_F32: true, RES_F32: true, X_F32: false, W_I8: true, W_F32: false },
                GemvRowsPush { R: r, N: n as u32, K: k as u32, ldx: k as u32, ldy: n as u32, ldr: n as u32, alpha: 1.0 }, x, q, y, None, res, Some(s))?,
            _ => ops::gemm_i8(&mut self.b, label, i8c(res.is_some()), GemmI8Push { M: r, N: n as u32, K: k as u32, lda: k as u32, ldc: n as u32, ldr: n as u32 }, x, q, s, y, res)?,
        }
        Ok(y)
    }
}

/// One program: a prefill chunk (`dec` None, rows = the bucket) or the decode row.
pub struct LmProg {
    pub prog: Program,
    pub rows: u32,
    /// Rows of `len`: the decode row of a hybrid attends as row 0 of a K18 tile of 16.
    len_rows: u32,
    a: &'static Arch,
    x: T, pos: T, len: T,
    logits: Option<T>,
}

pub fn build(dev: &mut Device, w: &Weights, cache: &Cache, rows: u32, dec: Option<DecKernel>) -> Result<LmProg, Error> {
    let a = w.a;
    if a.hybrid.is_some() { return build_hybrid(dev, w, cache, rows, dec); }
    let (d, qw, kw, qkvw, ff, ctx, hd) = (a.d, a.qw(), a.kw(), a.qkv(), a.ff, a.ctx, a.hd);
    let r = rows as usize;
    let flash = flash(dev);
    // K18's shared memory: G = 2 query heads per workgroup at heads of 128 (see attn_flash.comp)
    let (fg, fgh) = if hd == 64 { ((a.heads / a.hkv) as u32, 0) } else { (2, (a.heads / a.hkv) as u32) };
    let mut c = Ctx { b: Builder::for_device(dev), w, ext: HashMap::new(), rows: r };
    let x0 = c.b.tensor("x", Kind::Input, (r * d * 4) as u64);
    // K21 QKN_ROPE reads the RoPE position at pos[r] and the cache row at pos[rows + r]
    let pos = c.b.tensor("pos", Kind::Input, (r * 4 * if a.qk_norm { 2 } else { 1 }) as u64);
    let len = c.b.tensor("len", Kind::Input, (r * 4) as u64);
    let table = c.b.external("rope", Kind::Weight, Device::handle(&cache.table));
    let mut x = x0;
    for l in 0..a.layers {
        let p = format!("l{l}");
        let kc = c.b.external(&format!("kc{l}"), Kind::Cache, Device::handle(&cache.k[l]));
        let vc = c.b.external(&format!("vc{l}"), Kind::Cache, Device::handle(&cache.v[l]));
        let h = c.norm(&format!("{p}.n1"), x, &format!("{p}.n1"), false)?;
        let qkv = c.lin(&format!("{p}.qkv"), h, d, &format!("{p}.qkv"), qkvw, None, dec, None)?;
        let q = c.inter(&format!("{p}.q"), r * qw * 2);
        if a.qk_norm {
            let g = c.ext(&format!("{p}.qkn"))?;
            ops::tts_qkn(&mut c.b, &format!("{p}.qkn"), TtsPush { rows, HQ: a.heads as u32, HKV: a.hkv as u32, ldi: qkvw as u32, ldo: qw as u32, eps: a.eps, ..Default::default() },
                hd as u32, false, ctx as u64, ctx as u64, qkv, q, g, pos, kc, vc, table)?;
        } else {
            ops::rope_kv(&mut c.b, &format!("{p}.rope"), LmGluePush { rows, W: 0, ldi: qkvw as u32, ldo: qw as u32, QW: qw as u32, KW: kw as u32, eps: 0.0 }, ctx as u32, qkv, q, table, pos, kc, vc)?;
        }
        if dec.is_none() && l == a.layers - 1 { break; }
        let att = c.inter(&format!("{p}.att"), r * qw * 2);
        if dec.is_none() && flash {
            ops::attn_flash(&mut c.b, &format!("{p}.attn"), AttnFlashContract { G: fg, OUT_F32: false, D: hd as u32, GH: fgh },
                AttnFlashPush { R: rows, HKV: a.hkv as u32, CTX: ctx as u32, q_st: qw as u32, o_st: qw as u32, scale: a.attn_scale }, a.heads as u32, q, kc, vc, att, len)?;
        } else {
            // K19 keeps MAXCH * (D + 2) f32 in LDS: chunks of 64 keys keep heads of 128 under 64 KB at 4096
            let maxch = (ctx as u32).div_ceil(if hd > 64 { 64 } else { 32 });
            ops::attn_gqa(&mut c.b, &format!("{p}.attn"), AttnGqaContract { D: hd as u32, MAXCH: maxch, OUT_F32: false, G: (a.heads / a.hkv) as u32, SLOTTED: false, IN_F32: false },
                AttnGqaPush { HKV: a.hkv as u32, CTX: ctx as u32, q_st: qw as u32, o_st: qw as u32, scale: a.attn_scale }, rows, a.heads as u32, q, kc, vc, att, len)?;
        }
        let x2 = c.lin(&format!("{p}.o"), att, qw, &format!("{p}.o"), d, Some(x), dec, None)?;
        let h2 = c.norm(&format!("{p}.n2"), x2, &format!("{p}.n2"), false)?;
        let gu = c.lin(&format!("{p}.gu"), h2, d, &format!("{p}.gu"), 2 * ff, None, dec, None)?;
        let act = c.inter(&format!("{p}.act"), r * ff * 2);
        ops::swiglu(&mut c.b, &format!("{p}.swiglu"), LmGluePush { rows, W: ff as u32, ldi: (2 * ff) as u32, ldo: ff as u32, QW: 0, KW: 0, eps: 0.0 }, gu, act)?;
        x = c.lin(&format!("{p}.down"), act, ff, &format!("{p}.down"), d, Some(x2), dec, None)?;
    }
    let mut logits = None;
    if dec.is_some() {
        let hf = c.norm("norm", x, "norm", false)?;
        let lg = c.b.tensor("logits", Kind::Output, (r * a.vocab * 4) as u64);
        c.lin("head", hf, d, "head", a.vocab, None, dec, Some(lg))?;
        logits = Some(lg);
    }
    let prog = c.b.finish(dev)?;
    let p = LmProg { prog, rows, len_rows: rows, a, x: x0, pos, len, logits };
    p.write_worst(dev)?;
    Ok(p)
}

/// Qwen3.5's programs. A DeltaNet layer: RMSNORM, K15 in_proj (q|k|v, z, b, a; f32), K22 DN_CONV
/// (conv, silu, l2norm, beta and decay), DN_STATE (the conv state after the chunk), DN_SCAN (the delta
/// rule over the rows in order, the recurrent state in and out), DN_NORM (gated RMSNorm by z), K15
/// out_proj + residual. An attention layer: RMSNORM, K15 q|k|v|gate, K22 QKN_PART (q/k norm, partial
/// RoPE, k and v into the cache), K18 (heads of 256, G = 1; the decode row too, as row 0 of a tile of
/// 16 whose other rows attend one key), K22 GATE, K15 o + residual. Both then the SwiGLU FFN. The last
/// layer (attention) stops after its K/V in a prefill.
fn build_hybrid(dev: &mut Device, w: &Weights, cache: &Cache, rows: u32, dec: Option<DecKernel>) -> Result<LmProg, Error> {
    let a = w.a;
    let hy = a.hybrid.as_ref().unwrap();
    let (d, qw, kw, qkvw, ff, ctx, hd) = (a.d, a.qw(), a.kw(), a.qkv(), a.ff, a.ctx, a.hd);
    let r = rows as usize;
    if !flash(dev) { return Err(Error::Plan(format!("{}: attention runs on K18 only (matrix units)", a.name))); }
    if !hy.full(a.layers - 1) { return Err(Error::Plan(format!("{}: a prefill stops after the last layer's K/V, so it must attend", a.name))); }
    // the decode row attends as row 0 of a 16-row K18 tile
    let ar = if dec.is_some() { 16 } else { r };
    let mut c = Ctx { b: Builder::for_device(dev), w, ext: HashMap::new(), rows: r };
    let x0 = c.b.tensor("x", Kind::Input, (r * d * 4) as u64);
    let pos = c.b.tensor("pos", Kind::Input, (r * 4 * 2) as u64);
    let len = c.b.tensor("len", Kind::Input, (ar * 4) as u64);
    let table = c.b.external("rope", Kind::Weight, Device::handle(&cache.table));
    let (st_all, cs_all) = match (&cache.st, &cache.cs) { (Some(s), Some(cs)) => (c.b.external("dn_state", Kind::Cache, Device::handle(s)), c.b.external("dn_conv", Kind::Cache, Device::handle(cs))), _ => return Err(Error::Plan("hybrid cache without state".into())) };
    let n = ops::DeltaNet { c: hy.c() as u32, nk: hy.nk as u32, nv: hy.nv as u32, ctx: ctx as u32 };
    let (proj, vw, dnw) = (hy.proj(), hy.nv * 128, hy.c() + 2 * hy.nv);
    let (mut kvl, mut dnl) = (0usize, 0usize);
    let mut x = x0;
    for l in 0..a.layers {
        let p = format!("l{l}");
        let h = c.norm(&format!("{p}.n1"), x, &format!("{p}.n1"), false)?;
        let x2 = if hy.full(l) {
            let kc = c.b.external(&format!("kc{kvl}"), Kind::Cache, Device::handle(&cache.k[kvl]));
            let vc = c.b.external(&format!("vc{kvl}"), Kind::Cache, Device::handle(&cache.v[kvl]));
            kvl += 1;
            let qkv = c.lin(&format!("{p}.qkv"), h, d, &format!("{p}.qkv"), qkvw, None, dec, None)?;
            let q = c.inter(&format!("{p}.q"), ar * qw * 2);
            let g = c.ext(&format!("{p}.qkn"))?;
            ops::hybrid_qkn(&mut c.b, &format!("{p}.qkn"), rows, a.heads as u32, a.hkv as u32, hd as u32, hy.rot as u32, qkvw as u32, qw as u32, a.eps, ctx as u64, qkv, q, g, pos, kc, vc, table)?;
            if dec.is_none() && l == a.layers - 1 { break; }
            let att = c.inter(&format!("{p}.att"), ar * qw * 2);
            ops::attn_flash(&mut c.b, &format!("{p}.attn"), AttnFlashContract { G: 1, OUT_F32: false, D: hd as u32, GH: (a.heads / a.hkv) as u32 },
                AttnFlashPush { R: ar as u32, HKV: a.hkv as u32, CTX: ctx as u32, q_st: qw as u32, o_st: qw as u32, scale: a.attn_scale }, a.heads as u32, q, kc, vc, att, len)?;
            let ga = c.inter(&format!("{p}.gated"), r * qw * 2);
            ops::hybrid_gate(&mut c.b, &format!("{p}.gate"), rows, qw as u32, qw as u32, qkvw as u32, (qw + 2 * kw) as u32, qkv, att, ga)?;
            c.lin(&format!("{p}.o"), ga, qw, &format!("{p}.o"), d, Some(x), dec, None)?
        } else {
            let st = c.b.view(&format!("st{dnl}"), st_all, dnl as u64 * hy.st_bytes(), hy.st_bytes())?;
            let cs = c.b.view(&format!("cs{dnl}"), cs_all, dnl as u64 * hy.cs_bytes(), hy.cs_bytes())?;
            dnl += 1;
            let pr = c.lin(&format!("{p}.in"), h, d, &format!("{p}.in"), proj, None, dec, None)?;
            let dn = c.inter(&format!("{p}.dn"), r * dnw * 4);
            let gw = c.ext(&format!("{p}.dnp"))?;
            ops::dn_conv(&mut c.b, &format!("{p}.conv"), n, rows, proj as u32, (hy.c() + vw) as u32, dnw as u32, pr, dn, gw, pos, cs)?;
            ops::dn_state(&mut c.b, &format!("{p}.cstate"), n, rows, proj as u32, pr, pos, cs)?;
            let o = c.inter(&format!("{p}.scan"), r * vw * 4);
            ops::dn_scan(&mut c.b, &format!("{p}.scan"), n, rows, dnw as u32, vw as u32, dn, pos, st, o)?;
            let gn = c.inter(&format!("{p}.gn"), r * vw * 2);
            let nw = c.ext(&format!("{p}.dnn"))?;
            ops::dn_norm(&mut c.b, &format!("{p}.dnorm"), rows, hy.nv as u32, vw as u32, vw as u32, proj as u32, hy.c() as u32, a.eps, o, pr, nw, gn)?;
            c.lin(&format!("{p}.out"), gn, vw, &format!("{p}.out"), d, Some(x), dec, None)?
        };
        let h2 = c.norm(&format!("{p}.n2"), x2, &format!("{p}.n2"), false)?;
        let gu = c.lin(&format!("{p}.gu"), h2, d, &format!("{p}.gu"), 2 * ff, None, dec, None)?;
        let act = c.inter(&format!("{p}.act"), r * ff * 2);
        ops::swiglu(&mut c.b, &format!("{p}.swiglu"), LmGluePush { rows, W: ff as u32, ldi: (2 * ff) as u32, ldo: ff as u32, QW: 0, KW: 0, eps: 0.0 }, gu, act)?;
        x = c.lin(&format!("{p}.down"), act, ff, &format!("{p}.down"), d, Some(x2), dec, None)?;
    }
    let mut logits = None;
    if dec.is_some() {
        let hf = c.norm("norm", x, "norm", false)?;
        let lg = c.b.tensor("logits", Kind::Output, (r * a.vocab * 4) as u64);
        c.lin("head", hf, d, "head", a.vocab, None, dec, Some(lg))?;
        logits = Some(lg);
    }
    let prog = c.b.finish(dev)?;
    let p = LmProg { prog, rows, len_rows: ar as u32, a, x: x0, pos, len, logits };
    p.write_worst(dev)?;
    Ok(p)
}

impl LmProg {
    /// The position buffer: one u32 per row, or (qk_norm, K21) the positions then the cache rows.
    fn pos_words(&self, pos: &[u32]) -> Vec<u32> {
        if self.a.qk_norm { pos.iter().chain(pos).copied().collect() } else { pos.to_vec() }
    }
    /// The inputs `calibrate` measures (GPU SAFETY): every row at the scratch position (never live, so a
    /// sequence's cache is untouched) attending the whole cache, CTX - 1 keys, the most any run reads.
    /// Calibrated on padding rows (one key each) attention measured nearly free, and slices packed on
    /// that would overrun on a long prompt.
    pub fn write_worst(&self, dev: &mut Device) -> Result<(), Error> {
        let (r, ctx) = (self.rows as usize, self.a.ctx);
        self.prog.write(dev, self.x, 0, &f32b(&vec![0f32; r * self.a.d]))?;
        self.prog.write(dev, self.pos, 0, &u32b(&self.pos_words(&vec![(ctx - 1) as u32; r])))?;
        self.prog.write(dev, self.len, 0, &u32b(&vec![(ctx - 1) as u32; self.len_rows as usize]))?;
        Ok(())
    }
    /// Rows 0..n: embeddings `x` at positions p0.. ; padding rows at the scratch position CTX - 1.
    fn write(&self, dev: &mut Device, x: &[f32], p0: usize, _ids: &[u32]) -> Result<(), Error> {
        let (r, ctx, d) = (self.rows as usize, self.a.ctx, self.a.d);
        let n = x.len() / d;
        if n > r || (n > 0 && p0 + n > ctx - 1) { return Err(Error::Input(format!("{n} rows at {p0} (bucket {r}, context {ctx})"))); }
        let mut xs = vec![0f32; r * d];
        xs[..x.len()].copy_from_slice(x);
        let pos: Vec<u32> = (0..r).map(|i| if i < n { (p0 + i) as u32 } else { (ctx - 1) as u32 }).collect();
        let len: Vec<u32> = (0..self.len_rows as usize).map(|i| if i < n { (p0 + i + 1) as u32 } else { 1 }).collect();
        self.prog.write(dev, self.x, 0, &f32b(&xs))?;
        self.prog.write(dev, self.pos, 0, &u32b(&self.pos_words(&pos)))?;
        self.prog.write(dev, self.len, 0, &u32b(&len))?;
        Ok(())
    }
    pub fn run(&self, dev: &mut Device, x: &[f32], p0: usize) -> Result<RunStats, Error> {
        self.write(dev, x, p0, &[])?;
        self.prog.run(dev)
    }
    pub fn logits(&self, dev: &mut Device) -> Result<Vec<f32>, Error> {
        let t = self.logits.ok_or_else(|| Error::Plan("a prefill program has no logits".into()))?;
        Ok(self.prog.read(dev, t, 0, (self.a.vocab * 4) as u64)?.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }
    pub fn free(self, dev: &mut Device) { self.prog.free(dev); }
}

// ------------------------------------------------------------------------------------------- engine

/// GRANITE_LM_PROFILE=1: calibrated GPU ms by op kind (label without layer and split index).
fn profile(what: &str, p: &Program) {
    if std::env::var_os("GRANITE_LM_PROFILE").is_none() { return; }
    let Some(m) = &p.measured else { return };
    let mut by: BTreeMap<String, (f64, usize)> = BTreeMap::new();
    for (t, l) in m.iter().zip(p.op_labels()) {
        let k: String = l.split('#').next().unwrap_or("").split('.').filter(|x| !x.starts_with('l') || x.len() == 1 || !x[1..].chars().all(|c| c.is_ascii_digit())).collect::<Vec<_>>().join(".");
        let e = by.entry(k).or_default();
        e.0 += t * 1e3;
        e.1 += 1;
    }
    let total: f64 = m.iter().sum::<f64>() * 1e3;
    let mx = m.iter().cloned().fold(0.0, f64::max) * 1e3;
    eprintln!("profile {what}: {} ops, {} slices, {total:.1} ms, max op {mx:.2} ms; {:?}", m.len(), p.slices.len(), by.iter().map(|(k, (t, n))| format!("{k} {t:.1}ms/{n}")).collect::<Vec<_>>());
}

/// The chunk plan of a prefill of n rows: the largest bucket that the rest fills, else the smallest
/// bucket (the last chunk), so at most one chunk is padded.
pub fn chunk_plan(n: usize, buckets: &[u32]) -> Vec<(u32, usize)> {
    let mut b: Vec<u32> = buckets.to_vec();
    b.sort();
    let mut out = Vec::new();
    let mut left = n;
    while left > 0 {
        let c = b.iter().rev().copied().find(|&c| c as usize <= left).unwrap_or(b[0]);
        let take = (c as usize).min(left);
        out.push((c, take));
        left -= take;
    }
    out
}

/// One step's candidates: the top-k (id, logit) by logit descending then id ascending, and the
/// log-sum-exp of the row (logprob = logit - lse).
#[derive(Clone, Debug)]
pub struct Step { pub top: Vec<(u32, f32)>, pub lse: f32 }

pub fn top_k(logits: &[f32], k: usize) -> Step {
    let mut top: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
    let mut mx = f32::NEG_INFINITY;
    for (i, &l) in logits.iter().enumerate() {
        mx = mx.max(l);
        if top.len() < k || l > top[top.len() - 1].1 {
            let at = top.iter().position(|&(_, t)| l > t).unwrap_or(top.len());
            top.insert(at, (i as u32, l));
            top.truncate(k);
        }
    }
    let s: f64 = logits.iter().map(|&l| ((l - mx) as f64).exp()).sum();
    Step { top, lse: mx + s.ln() as f32 }
}

#[derive(Clone, Debug, Default)]
pub struct Cost { pub cpu_s: f64, pub gpu_s: f64 }

/// Decode options of a request. temperature 0 is greedy (argmax, ties to the lowest id). Otherwise
/// the host samples from softmax(logits / temperature) restricted to the top_k ids (0: all) and then
/// to the smallest prefix whose mass reaches top_p, in f64, with a draw keyed by (seed, step): the
/// same request gives the same tokens. Stop strings end the text before their first occurrence.
/// A schema restricts every choice to the tokens that keep the text a prefix of a value it accepts
/// (`json_schema`); without one no mask exists and every id is a candidate.
#[derive(Clone, Debug)]
pub struct Sampling { pub temperature: f32, pub top_k: usize, pub top_p: f32, pub seed: u64, pub stop: Vec<String>, pub schema: Option<Arc<Grammar>> }
impl Default for Sampling { fn default() -> Self { Sampling { temperature: 0.0, top_k: 0, top_p: 1.0, seed: 0, stop: Vec::new(), schema: None } } }

/// Why a run ended: a stop token or stop string, or max_new.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Finish { Stop, Length }
impl Finish { pub fn name(self) -> &'static str { match self { Finish::Stop => "stop", Finish::Length => "length" } } }

/// splitmix64 of (seed, step) to a uniform in [0, 1) (53 bits).
fn draw(seed: u64, step: u64) -> f64 {
    let mut z = seed ^ step.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(0xD1B5_4A32_D192_ED03);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 53) as f64
}

/// The next token of `logits` under `s` at decode step `step`.
pub fn sample(logits: &[f32], s: &Sampling, step: u64) -> u32 { sample_in(logits, s, step, None) }

/// `sample` among the ids `allowed` lets through (None: every id). The arithmetic over the
/// candidates is the same either way; a mask only removes candidates.
pub fn sample_in(logits: &[f32], s: &Sampling, step: u64, allowed: Option<&Mask>) -> u32 {
    if s.temperature <= 0.0 {
        let Some(m) = allowed else {
            let mut best = 0usize;
            for (i, &l) in logits.iter().enumerate() { if l > logits[best] { best = i; } }
            return best as u32;
        };
        let mut it = m.ids().filter(|&i| (i as usize) < logits.len());
        let mut best = it.next().unwrap_or(0) as usize;
        for i in it { if logits[i as usize] > logits[best] { best = i as usize; } }
        return best as u32;
    }
    let mut ids: Vec<u32> = match allowed { None => (0..logits.len() as u32).collect(), Some(m) => m.ids().filter(|&i| (i as usize) < logits.len()).collect() };
    ids.sort_by(|&a, &b| logits[b as usize].total_cmp(&logits[a as usize]).then(a.cmp(&b)));
    if s.top_k > 0 { ids.truncate(s.top_k); }
    let t = s.temperature as f64;
    let mx = logits[ids[0] as usize] as f64;
    let w: Vec<f64> = ids.iter().map(|&i| ((logits[i as usize] as f64 - mx) / t).exp()).collect();
    let total: f64 = w.iter().sum();
    let mut keep = ids.len();
    if s.top_p < 1.0 {
        let mut acc = 0.0;
        for (k, x) in w.iter().enumerate() { acc += x / total; if acc >= s.top_p as f64 { keep = k + 1; break; } }
    }
    let mass: f64 = w[..keep].iter().sum();
    let u = draw(s.seed, step) * mass;
    let mut acc = 0.0;
    for k in 0..keep { acc += w[k]; if u < acc { return ids[k]; } }
    ids[keep - 1]
}

/// A generation in progress: the device advances it one unit (a prefill chunk or a decode step) at a time.
pub struct Run {
    pub prompt: Vec<u32>,
    pub max_new: usize,
    /// Teacher forcing: feed these tokens instead of the argmax (equivalence tests).
    pub forced: Option<Vec<u32>>,
    pub keep_steps: bool,
    /// Keep every decode step's full logits (the HF oracle compares them whole).
    pub keep_logits: bool,
    pub logits: Vec<Vec<f32>>,
    plan: Vec<(u32, usize)>,
    next_chunk: usize,
    pos: usize,
    pub tokens: Vec<u32>,
    pub steps: Vec<Step>,
    pub done: bool,
    pub cost: Cost,
    pub sampling: Sampling,
    pub finish: Finish,
    /// Prompt tokens whose cache rows a previous prefill wrote (skipped by this run).
    pub reused: usize,
    feed: u32,
    /// The schema's automaton, from the first decode step of a run whose sampling has a schema.
    matcher: Option<Matcher>,
    /// Hybrid: the position whose recurrent state is checkpointed when the run reaches it.
    save_at: Option<usize>,
}

pub struct GraniteLm {
    pub weights: Weights,
    cache: Cache,
    prefill: BTreeMap<u32, LmProg>,
    decode: LmProg,
    pub dec: DecKernel,
    pub tokenizer: tokenizers::Tokenizer,
    pub gpu_s: f64,
    pub max_slice_ms: f64,
    /// a sequence is using the cache
    busy: bool,
    /// The tokens of cache rows 0..len, as a prefill wrote them (prefix reuse).
    prefix: Vec<u32>,
    pub prefix_reuse: bool,
    snaps: Vec<Snap>,
    snap_budget: u64,
    tick: u64,
    /// Rows copied out of and back into the cache, and their GPU seconds (the measure).
    pub snap_stats: SnapStats,
    /// The vocabulary as bytes (schema masks); built at load, used only by constrained runs.
    pub vocab: Vocab,
    /// Host time spent building schema masks: the total and the longest single step's.
    pub mask_s: f64,
    pub max_mask_ms: f64,
    /// Hybrid: the DeltaNet states (recurrent, then conv) after the prefill of `ckpt_tokens`.
    ckpt: Option<Buffer>,
    ckpt_tokens: Vec<u32>,
}

/// A saved prefix: rows 0..tokens.len() of every layer's k and v, layer-major ([layer][k|v][row][KW]).
struct Snap { tokens: Vec<u32>, buf: Buffer, used: u64 }

#[derive(Clone, Debug, Default)]
pub struct SnapStats { pub saved_rows: usize, pub restored_rows: usize, pub copy_gpu_s: f64, pub max_copy_ms: f64 }

pub fn tokenizer(model_dir: &Path) -> Result<tokenizers::Tokenizer, Error> {
    let mut t = tokenizers::Tokenizer::from_file(model_dir.join("tokenizer.json")).map_err(|e| Error::Input(e.to_string()))?;
    t.with_padding(None);
    t.with_truncation(None).map_err(|e| Error::Input(e.to_string()))?;
    Ok(t)
}

/// The describe stage's prompt as llama-server renders it with the checkpoint's chat template and
/// `--reasoning off` (enable_thinking false): system and user turns, then the generation prompt with
/// an empty think block. Only plain system/user/assistant turns are accepted.
pub fn render(messages: &[(String, String)]) -> Result<String, Error> { render_for(&GRANITE, messages) }

/// `render` for an architecture: Qwen3-Instruct-2507's template is the same ChatML without the think
/// block (a non-thinking model; its template opens the assistant turn bare).
pub fn render_for(a: &Arch, messages: &[(String, String)]) -> Result<String, Error> {
    if a.hybrid.is_some() { return render_qwen35(messages); }
    let mut s = String::new();
    let (has_sys, sys, rest) = match messages.first() { Some((r, c)) if r == "system" => (true, c.as_str(), &messages[1..]), _ => (false, "", messages) };
    // Qwen's template emits a system turn only when one is given (even empty); granite's always does
    if a.think_stub || has_sys {
        s += "<|im_start|>system\n";
        s += sys;
        s += "<|im_end|>\n";
    }
    for (role, content) in rest {
        if role != "user" && role != "assistant" { return Err(Error::Input(format!("role {role}: only system, user and assistant turns"))); }
        s += &format!("<|im_start|>{role}\n{content}<|im_end|>\n");
    }
    s += if a.think_stub { "<|im_start|>assistant\n<think></think>" } else { "<|im_start|>assistant\n" };
    Ok(s)
}

/// Qwen3.5's chat template (chat_template.jinja of the checkpoint) without tools and with
/// enable_thinking false: contents trimmed; a leading system turn as given; assistant turns after the
/// last user query (a user turn that is not only a `<tool_response>`) carry their think block
/// (`<think>\n{reasoning}\n</think>\n\n`, the reasoning split off the content as the template does)
/// and earlier ones only their answer; the generation prompt opens an empty think block. One departure:
/// a system message after the first renders as a system turn in place, where the template raises
/// (harn sends them mid-conversation).
pub fn render_qwen35(messages: &[(String, String)]) -> Result<String, Error> {
    if messages.is_empty() { return Err(Error::Input("no messages".into())); }
    let tool_only = |c: &str| { let c = c.trim(); c.starts_with("<tool_response>") && c.ends_with("</tool_response>") };
    let last_query = messages.iter().rposition(|(r, c)| r == "user" && !tool_only(c)).unwrap_or(messages.len() - 1);
    let mut s = String::new();
    for (i, (role, content)) in messages.iter().enumerate() {
        let content = content.trim();
        match role.as_str() {
            "system" => s += &format!("<|im_start|>system\n{content}<|im_end|>\n"),
            "user" => s += &format!("<|im_start|>user\n{content}<|im_end|>\n"),
            "assistant" => {
                let (mut reasoning, mut answer) = ("", content);
                if let Some(k) = content.find("</think>") {
                    let before = content[..k].trim_end_matches('\n');
                    reasoning = before.rsplit("<think>").next().unwrap_or("").trim_start_matches('\n');
                    answer = content.rsplit("</think>").next().unwrap_or("").trim_start_matches('\n');
                }
                if i > last_query { s += &format!("<|im_start|>assistant\n<think>\n{}\n</think>\n\n{answer}", reasoning.trim()); }
                else { s += &format!("<|im_start|>assistant\n{answer}"); }
                s += "<|im_end|>\n";
            }
            other => return Err(Error::Input(format!("role {other}: only system, user and assistant turns"))),
        }
    }
    s += "<|im_start|>assistant\n<think>\n\n</think>\n\n";
    Ok(s)
}

impl GraniteLm {
    pub fn load(dev: &mut Device, model_dir: &Path, blob_path: &Path, dec: DecKernel, slice_ms: f64) -> Result<GraniteLm, Error> {
        Self::load_arch(dev, &GRANITE, model_dir, blob_path, dec, slice_ms)
    }

    pub fn load_arch(dev: &mut Device, a: &'static Arch, model_dir: &Path, blob_path: &Path, dec: DecKernel, slice_ms: f64) -> Result<GraniteLm, Error> {
        let weights = Weights::load(dev, a, blob_path)?;
        let cache = Cache::new(dev, a)?;
        let mut prefill = BTreeMap::new();
        for c in chunk_buckets() {
            let mut p = build(dev, &weights, &cache, c, None)?;
            p.prog.calibrate(dev, slice_ms)?;
            profile(&format!("prefill {c}"), &p.prog);
            prefill.insert(c, p);
        }
        let mut decode = build(dev, &weights, &cache, 1, Some(dec))?;
        decode.prog.calibrate(dev, slice_ms)?;
        profile("decode", &decode.prog);
        let tokenizer = tokenizer(model_dir)?;
        let vocab = Vocab::from_tokenizer(&tokenizer, a.stop).map_err(Error::Input)?;
        let ckpt = match (&cache.st, &cache.cs) { (Some(s), Some(c)) => Some(dev.alloc(Residence::Gtt, s.bytes + c.bytes)?), _ => None };
        Ok(GraniteLm { weights, cache, prefill, decode, dec, tokenizer, gpu_s: 0.0, max_slice_ms: 0.0, busy: false, prefix: Vec::new(),
            prefix_reuse: std::env::var("GRANITE_LM_PREFIX").map(|v| v != "0").unwrap_or(true), snaps: Vec::new(), snap_budget: 0, tick: 0, snap_stats: SnapStats::default(),
            vocab, mask_s: 0.0, max_mask_ms: 0.0, ckpt, ckpt_tokens: Vec::new() })
    }

    pub fn arch(&self) -> &'static Arch { self.weights.a }
    pub fn render(&self, messages: &[(String, String)]) -> Result<String, Error> { render_for(self.weights.a, messages) }

    pub fn encode(&self, prompt: &str) -> Result<Vec<u32>, Error> {
        Ok(self.tokenizer.encode(prompt, false).map_err(|e| Error::Input(e.to_string()))?.get_ids().to_vec())
    }
    pub fn decode_text(&self, ids: &[u32]) -> String {
        self.tokenizer.decode(ids, true).unwrap_or_default()
    }

    pub fn start(&mut self, dev: &mut Device, prompt: Vec<u32>, max_new: usize, forced: Option<Vec<u32>>, keep_steps: bool) -> Result<Run, Error> {
        let b = self.prefill_buckets();
        self.start_with(dev, prompt, max_new, forced, keep_steps, &b)
    }

    /// Bytes snapshots may hold (the worker's measured headroom); a lower budget frees the oldest now.
    pub fn set_snapshot_budget(&mut self, dev: &mut Device, bytes: u64) {
        // a hybrid's prefix is its KV rows and the DeltaNet states at the prefix's end: one checkpoint
        // (the last prefill's), no KV snapshots
        self.snap_budget = if self.weights.a.hybrid.is_some() { 0 } else { bytes };
        self.evict_to(dev, 0);
    }
    pub fn snapshot_bytes(&self) -> u64 { self.snaps.iter().map(|s| s.buf.bytes).sum() }
    pub fn snapshots(&self) -> usize { self.snaps.len() }

    /// Free the least recently used snapshots until `extra` more bytes fit the budget.
    fn evict_to(&mut self, dev: &mut Device, extra: u64) -> bool {
        while !self.snaps.is_empty() && self.snapshot_bytes() + extra > self.snap_budget {
            let i = (0..self.snaps.len()).min_by_key(|&i| self.snaps[i].used).unwrap();
            dev.free(self.snaps.swap_remove(i).buf);
        }
        self.snapshot_bytes() + extra <= self.snap_budget
    }

    /// The copies of rows 0..rows between the cache and a snapshot laid out with `stride` rows per
    /// (layer, k|v) (`out`: cache to snapshot).
    fn regions(&self, snap: &Buffer, stride: usize, rows: usize, out: bool) -> Vec<(BufRef, u64, BufRef, u64, u64)> {
        let kw = self.weights.a.kw();
        let (n, st) = (rows as u64 * (kw * 2) as u64, stride as u64 * (kw * 2) as u64);
        let mut v = Vec::new();
        for l in 0..self.weights.a.kv_layers() {
            for (j, c) in [&self.cache.k[l], &self.cache.v[l]].into_iter().enumerate() {
                let (cache, sb, off) = (Device::handle(c), Device::handle(snap), (2 * l + j) as u64 * st);
                v.push(if out { (cache, 0, sb, off, n) } else { (sb, off, cache, 0, n) });
            }
        }
        v
    }

    /// Run copies in submissions of at most COPY_BYTES, each measured under HARD_SLICE_MS; GPU seconds.
    fn run_copies(dev: &mut Device, stats: &mut SnapStats, regions: &[(BufRef, u64, BufRef, u64, u64)]) -> Result<f64, Error> {
        let n = regions.first().map(|r| r.4).unwrap_or(1).max(1);
        let mut t = 0.0;
        for g in regions.chunks((COPY_BYTES / n).max(1) as usize) {
            let s = dev.copy_timed(g)?;
            stats.max_copy_ms = stats.max_copy_ms.max(s * 1e3);
            if s * 1e3 > crate::plan::HARD_SLICE_MS { return Err(Error::SliceBudget(format!("a cache copy took {:.2} ms of GPU time (ceiling {})", s * 1e3, crate::plan::HARD_SLICE_MS))); }
            t += s;
        }
        stats.copy_gpu_s += t;
        Ok(t)
    }

    /// Before the cache's rows from `keep` on are overwritten: save its prefix to a snapshot unless
    /// one already holds it or it is short. GPU seconds.
    fn save_prefix(&mut self, dev: &mut Device, keep: usize) -> Result<f64, Error> {
        let rows = self.prefix.len() / TILE * TILE;
        if rows <= keep || rows < SNAP_MIN_ROWS || self.snap_budget == 0 { return Ok(0.0); }
        if self.snaps.iter().any(|s| s.tokens.len() >= rows && s.tokens[..rows] == self.prefix[..rows]) { return Ok(0.0); }
        // snapshots this one extends are dropped: it holds their rows too
        let tokens = self.prefix[..rows].to_vec();
        let mut i = 0;
        while i < self.snaps.len() {
            if tokens.starts_with(&self.snaps[i].tokens) { dev.free(self.snaps.swap_remove(i).buf); } else { i += 1; }
        }
        let bytes = rows as u64 * self.weights.a.row_bytes();
        if !self.evict_to(dev, bytes) { return Ok(0.0); }
        let buf = match dev.alloc(Residence::Gtt, bytes) { Ok(b) => b, Err(Error::Memory { .. }) => return Ok(0.0), Err(e) => return Err(e) };
        let regions = self.regions(&buf, rows, rows, true);
        let t = match Self::run_copies(dev, &mut self.snap_stats, &regions) { Ok(t) => t, Err(e) => { dev.free(buf); return Err(e); } };
        self.tick += 1;
        self.snaps.push(Snap { tokens, buf, used: self.tick });
        self.snap_stats.saved_rows += rows;
        Ok(t)
    }

    /// The rows of `prompt` the cache can serve (whole tiles of the longest common prefix), restoring
    /// them from a snapshot when one holds more than the cache. GPU seconds of the copies.
    /// The copies between the live DeltaNet states and the checkpoint (`out`: live to checkpoint), in
    /// pieces of at most COPY_BYTES.
    fn state_regions(&self, out: bool) -> Vec<(BufRef, u64, BufRef, u64, u64)> {
        let (Some(st), Some(cs), Some(ck)) = (&self.cache.st, &self.cache.cs, &self.ckpt) else { return Vec::new() };
        let mut v = Vec::new();
        for (b, base) in [(st, 0u64), (cs, st.bytes)] {
            let mut o = 0;
            while o < b.bytes {
                let n = COPY_BYTES.min(b.bytes - o);
                let (live, ckh) = (Device::handle(b), Device::handle(ck));
                v.push(if out { (live, o, ckh, base + o, n) } else { (ckh, base + o, live, o, n) });
                o += n;
            }
        }
        v
    }

    /// Hybrid reuse: the checkpoint's rows when the prompt starts with its tokens and the KV rows of
    /// the cache still hold them; its states are copied back. Else the prefill starts at 0 (the
    /// kernels take zero states at position 0).
    fn reuse_hybrid(&mut self, dev: &mut Device, fill: &[u32]) -> Result<(usize, f64), Error> {
        let n = self.ckpt_tokens.len();
        let live = self.prefix.iter().zip(fill).take_while(|(a, b)| a == b).count();
        if !self.prefix_reuse || n == 0 || n > live || fill.len() < n || fill[..n] != self.ckpt_tokens[..] { self.prefix.clear(); return Ok((0, 0.0)); }
        let regions = self.state_regions(false);
        let t = Self::run_copies_each(dev, &mut self.snap_stats, &regions)?;
        self.prefix.truncate(n);
        self.snap_stats.restored_rows += n;
        Ok((n, t))
    }

    /// `run_copies` one region per submission (the regions are COPY_BYTES pieces).
    fn run_copies_each(dev: &mut Device, stats: &mut SnapStats, regions: &[(BufRef, u64, BufRef, u64, u64)]) -> Result<f64, Error> {
        let mut t = 0.0;
        for r in regions { t += Self::run_copies(dev, stats, std::slice::from_ref(r))?; }
        Ok(t)
    }

    fn reuse_for(&mut self, dev: &mut Device, fill: &[u32]) -> Result<(usize, f64), Error> {
        if self.weights.a.hybrid.is_some() { return self.reuse_hybrid(dev, fill); }
        if !self.prefix_reuse { self.prefix.clear(); return Ok((0, 0.0)); }
        let common = |t: &[u32]| t.iter().zip(fill).take_while(|(a, b)| a == b).count() / TILE * TILE;
        let live = common(&self.prefix);
        let best = (0..self.snaps.len()).map(|i| (common(&self.snaps[i].tokens), i)).max();
        let mut t = self.save_prefix(dev, live)?;
        match best {
            Some((r, i)) if r > live => {
                // save_prefix may have dropped or moved snapshots: find it again by its tokens
                let i = if i < self.snaps.len() && common(&self.snaps[i].tokens) == r { i } else {
                    match (0..self.snaps.len()).find(|&j| common(&self.snaps[j].tokens) == r) { Some(j) => j, None => { self.prefix.truncate(live); return Ok((live, t)); } }
                };
                let regions = self.regions(&self.snaps[i].buf, self.snaps[i].tokens.len(), r, false);
                t += Self::run_copies(dev, &mut self.snap_stats, &regions)?;
                self.tick += 1;
                self.snaps[i].used = self.tick;
                self.prefix = fill[..r].to_vec();
                self.snap_stats.restored_rows += r;
                Ok((r, t))
            }
            _ => { self.prefix.truncate(live); Ok((live, t)) }
        }
    }

    /// `start` with the prefill chunked over a subset of the built buckets (T4: chunking changes no bit).
    pub fn start_with(&mut self, dev: &mut Device, prompt: Vec<u32>, max_new: usize, forced: Option<Vec<u32>>, keep_steps: bool, buckets: &[u32]) -> Result<Run, Error> {
        if buckets.is_empty() || buckets.iter().any(|b| !self.prefill.contains_key(b)) { return Err(Error::Input(format!("buckets {buckets:?} not built"))); }
        if prompt.is_empty() { return Err(Error::Input("empty prompt".into())); }
        let max_new = forced.as_ref().map(|f| f.len()).unwrap_or(max_new);
        let ctx = self.weights.a.ctx;
        if prompt.len() + max_new > ctx - 1 { return Err(Error::Input(format!("{} prompt tokens + {max_new} exceed the context of {}", prompt.len(), ctx - 1))); }
        if self.busy { return Err(Error::Input("granite-lm: one sequence at a time".into())); }
        let fill = prompt.len() - 1;
        let (reused, copy_s) = match self.reuse_for(dev, &prompt[..fill]) { Ok(x) => x, Err(e) => { self.prefix.clear(); return Err(e); } };
        self.gpu_s += copy_s;
        self.busy = true;
        // a hybrid checkpoints its states at the last whole tile of the prefill: the next prompt that
        // extends this one resumes there, on the same tiles as a prefill from 0
        let (plan, save_at) = if self.weights.a.hybrid.is_some() && self.prefix_reuse && fill / TILE * TILE > reused {
            let b = fill / TILE * TILE;
            let mut p = chunk_plan(b - reused, buckets);
            p.extend(chunk_plan(fill - b, buckets));
            (p, Some(b))
        } else { (chunk_plan(fill - reused, buckets), None) };
        let feed = *prompt.last().unwrap();
        Ok(Run { prompt, max_new, forced, keep_steps, keep_logits: false, logits: Vec::new(), plan, next_chunk: 0, pos: reused, reused, tokens: Vec::new(), steps: Vec::new(), done: max_new == 0, cost: Cost { cpu_s: 0.0, gpu_s: copy_s }, sampling: Sampling::default(), finish: Finish::Length, feed, matcher: None, save_at })
    }

    /// Advance a run by one unit. The run is done when `run.done`.
    pub fn step(&mut self, dev: &mut Device, run: &mut Run) -> Result<(), Error> {
        if run.done { return Ok(()); }
        let c0 = cpu_now();
        if run.save_at == Some(run.pos) {
            run.save_at = None;
            self.ckpt_tokens.clear();
            let regions = self.state_regions(true);
            let t = Self::run_copies_each(dev, &mut self.snap_stats, &regions)?;
            self.ckpt_tokens = run.prompt[..run.pos].to_vec();
            self.snap_stats.saved_rows += run.pos;
            self.gpu_s += t;
            run.cost.gpu_s += t;
        }
        let st = if run.next_chunk < run.plan.len() {
            let (b, n) = run.plan[run.next_chunk];
            let x = self.weights.embed(&run.prompt[run.pos..run.pos + n])?;
            // the rows of this chunk are rewritten: only those before it stay valid until it succeeds
            self.prefix.truncate(run.pos);
            let st = self.prefill[&b].run(dev, &x, run.pos)?;
            self.prefix.extend_from_slice(&run.prompt[run.pos..run.pos + n]);
            run.pos += n;
            run.next_chunk += 1;
            st
        } else {
            let x = self.weights.embed(&[run.feed])?;
            let st = self.decode.run(dev, &x, run.pos)?;
            run.pos += 1;
            let lg = self.decode.logits(dev)?;
            let s = top_k(&lg, 5);
            let i = run.tokens.len();
            let tok = match (&run.forced, &run.sampling.schema) {
                (Some(f), _) => f[i],
                (None, None) => sample(&lg, &run.sampling, i as u64),
                (None, Some(g)) => {
                    let m = run.matcher.get_or_insert_with(|| Matcher::new(g.clone()));
                    let t0 = std::time::Instant::now();
                    let mask = m.mask(&self.vocab).map_err(|e| Error::Input(format!("schema: {e} (after {i} tokens)")))?;
                    let ms = t0.elapsed().as_secs_f64() * 1e3;
                    self.mask_s += ms / 1e3;
                    self.max_mask_ms = self.max_mask_ms.max(ms);
                    let t = sample_in(&lg, &run.sampling, i as u64, Some(&mask));
                    if !m.advance(&self.vocab, t) { return Err(Error::Plan(format!("schema: token {t} from the mask does not advance the matcher"))); }
                    t
                }
            };
            if run.keep_steps { run.steps.push(s); }
            if run.keep_logits { run.logits.push(lg); }
            run.tokens.push(tok);
            run.feed = tok;
            // a schema decides the end: a closed value needs no end token
            let closed = run.matcher.as_ref().is_some_and(Matcher::closed);
            if run.forced.is_none() && (self.weights.a.stop.contains(&tok) || closed || self.stop_at(run).is_some()) { run.done = true; run.finish = Finish::Stop; }
            else if run.tokens.len() >= run.max_new { run.done = true; }
            st
        };
        self.gpu_s += st.gpu_s;
        self.max_slice_ms = self.max_slice_ms.max(st.max_slice_ms());
        run.cost.gpu_s += st.gpu_s;
        run.cost.cpu_s += cpu_now() - c0;
        if run.done { self.busy = false; }
        Ok(())
    }

    /// Forget the cached prefix: the next prompt prefills from position 0.
    pub fn forget_prefix(&mut self) { self.prefix.clear(); }
    /// Tests only: claim the cache holds these tokens' rows (the mutation control of the reuse test).
    #[doc(hidden)]
    pub fn claim_prefix_for_test(&mut self, t: Vec<u32>) { self.prefix = t; }
    /// Tests only: claim the checkpoint holds the states after `ckpt` and the cache the rows of `prefix`.
    #[doc(hidden)]
    pub fn claim_ckpt_for_test(&mut self, ckpt: Vec<u32>, prefix: Vec<u32>) { self.ckpt_tokens = ckpt; self.prefix = prefix; }

    /// Drop a run (cancel): the cache is free again.
    pub fn abandon(&mut self, _run: Run) { self.busy = false; }

    /// Generate to the end in one call (the bench and the tests).
    pub fn generate(&mut self, dev: &mut Device, prompt: Vec<u32>, max_new: usize, forced: Option<Vec<u32>>, keep_steps: bool) -> Result<Run, Error> {
        self.generate_with(dev, prompt, max_new, forced, keep_steps, Sampling::default())
    }

    /// `generate` under decode options (sampling, stop strings, a schema).
    pub fn generate_with(&mut self, dev: &mut Device, prompt: Vec<u32>, max_new: usize, forced: Option<Vec<u32>>, keep_steps: bool, sampling: Sampling) -> Result<Run, Error> {
        let mut run = self.start(dev, prompt, max_new, forced, keep_steps)?;
        run.sampling = sampling;
        while !run.done {
            if let Err(e) = self.step(dev, &mut run) { self.busy = false; return Err(e); }
        }
        Ok(run)
    }

    /// The generated text: tokens before a stop token, special tokens skipped, cut before the first
    /// stop string.
    pub fn text(&self, run: &Run) -> String {
        let end = run.tokens.iter().position(|t| self.weights.a.stop.contains(t)).unwrap_or(run.tokens.len());
        let t = self.decode_text(&run.tokens[..end]);
        match self.stop_at_text(&t, &run.sampling.stop) { Some(k) => t[..k].to_string(), None => t }
    }

    /// The part of `text(run)` no later token can change: the text without an incomplete UTF-8
    /// sequence at its end (decoded as U+FFFD until its last byte arrives) and without a tail that
    /// could still grow into a stop string. Equal to `text(run)` once the run is done, so the
    /// stable texts of successive steps extend each other up to the final text.
    pub fn stable_text(&self, run: &Run) -> String {
        let mut t = self.text(run);
        if run.done { return t; }
        while t.ends_with('\u{FFFD}') { t.pop(); }
        let hold = run.sampling.stop.iter().filter(|x| !x.is_empty())
            .filter_map(|x| (1..x.len()).rev().filter(|&k| x.is_char_boundary(k)).find(|&k| t.ends_with(&x[..k])))
            .max().unwrap_or(0);
        t.truncate(t.len() - hold);
        t
    }

    fn stop_at_text(&self, t: &str, stop: &[String]) -> Option<usize> {
        stop.iter().filter(|x| !x.is_empty()).filter_map(|x| t.find(x.as_str())).min()
    }

    /// Byte offset of the first stop string in the text so far (stop strings only).
    fn stop_at(&self, run: &Run) -> Option<usize> {
        if run.sampling.stop.is_empty() { return None; }
        self.stop_at_text(&self.decode_text(&run.tokens), &run.sampling.stop)
    }

    pub fn backend(&self, dev: &Device) -> Backend {
        let mut pipes: Vec<&Pipeline> = self.prefill.values().flat_map(|p| p.prog.pipelines()).collect();
        pipes.extend(self.decode.prog.pipelines());
        Backend::derive(&self.weights.address, self.weights.a.precision, &format!("greedy dec={}", self.dec.name()), &pipes, dev.facts())
    }

    pub fn prefill_buckets(&self) -> Vec<u32> { self.prefill.keys().copied().collect() }

    pub fn free(self, dev: &mut Device) {
        for (_, p) in self.prefill { p.free(dev); }
        self.decode.free(dev);
        for s in self.snaps { dev.free(s.buf); }
        if let Some(b) = self.ckpt { dev.free(b); }
        self.cache.free(dev);
        self.weights.free(dev);
    }
}

#[cfg(test)]
mod sampling {
    use super::*;

    #[test]
    fn qwen35_template() {
        let m = |r: &str, c: &str| (r.to_string(), c.to_string());
        assert_eq!(render_for(&QWEN35_4B, &[m("system", " sys "), m("user", "hi")]).unwrap(),
            "<|im_start|>system\nsys<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
        // an assistant turn after the last query keeps its (empty) think block, one before it does not;
        // a system turn mid-conversation is kept in place
        let r = render_for(&QWEN35_4B, &[m("user", "a"), m("assistant", "<think>\nx\n</think>\n\nold"), m("system", "note"), m("user", "b"), m("assistant", "call"), m("user", "<tool_response>\nr\n</tool_response>")]).unwrap();
        assert_eq!(r, "<|im_start|>user\na<|im_end|>\n<|im_start|>assistant\nold<|im_end|>\n<|im_start|>system\nnote<|im_end|>\n<|im_start|>user\nb<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\ncall<|im_end|>\n<|im_start|>user\n<tool_response>\nr\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    }

    #[test]
    fn qwen_empty_system_kept() {
        let m = |r: &str, c: &str| (r.to_string(), c.to_string());
        assert_eq!(render_for(&QWEN3_4B, &[m("system", ""), m("user", "hi")]).unwrap(), "<|im_start|>system\n<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n");
        assert_eq!(render_for(&QWEN3_4B, &[m("user", "hi")]).unwrap(), "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n");
    }

    #[test]
    fn greedy_and_sampled_decoding() {
        let lg = [0.5f32, 2.0, 2.0, -1.0, 1.9];
        let g = Sampling::default();
        assert_eq!(sample(&lg, &g, 0), 1, "greedy: argmax, ties to the lowest id");
        let s = Sampling { temperature: 1.0, seed: 42, ..Sampling::default() };
        let a: Vec<u32> = (0..64).map(|t| sample(&lg, &s, t)).collect();
        let b: Vec<u32> = (0..64).map(|t| sample(&lg, &s, t)).collect();
        assert_eq!(a, b, "same seed and step, same token");
        assert!(a.iter().any(|&t| t != a[0]), "sampling draws more than one id");
        let other: Vec<u32> = (0..64).map(|t| sample(&lg, &Sampling { seed: 43, ..s.clone() }, t)).collect();
        assert_ne!(a, other, "another seed, another draw");
        let k1 = Sampling { top_k: 1, ..s.clone() };
        assert!((0..64).all(|t| sample(&lg, &k1, t) == 1), "top_k 1 is greedy");
        let k2 = Sampling { top_k: 2, ..s.clone() };
        assert!((0..256).all(|t| matches!(sample(&lg, &k2, t), 1 | 2)), "top_k 2 keeps the two best");
        let p = Sampling { top_p: 1e-6, ..s.clone() };
        assert!((0..64).all(|t| sample(&lg, &p, t) == 1), "a tiny top_p keeps the best id only");
        let cold = Sampling { temperature: 1e-3, ..s };
        assert!((0..64).all(|t| matches!(sample(&lg, &cold, t), 1 | 2)), "near-zero temperature keeps the tied best");
    }
}
