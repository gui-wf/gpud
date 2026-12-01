//! Warm-up behaviour battery (graft 3). One fixed input per kernel family (and per mode that has its
//! own code path), run as one program; each family's outputs are hashed. The battery's own `Backend`
//! is derived from the pipelines it used exactly like a model's. At warm-up:
//! - no record for this Backend yet: the digests are recorded;
//! - same Backend, same digests: serve;
//! - same Backend, different digests: something that decides bits is missing from the key (or the
//!   device is misbehaving). The worker refuses to serve (`Error::ProbeMismatch`).

use crate::backend::Backend;
use crate::ops::{self, GemmKernel};
use crate::plan::{Builder, Kind, T};
use crate::vk::*;
use crate::{Error, f16_bits};
use std::path::Path;

pub struct Report {
    pub families: Vec<(String, [u8; 32])>,
    pub digest: [u8; 32],
    pub backend: Backend,
    pub gpu_s: f64,
    pub max_slice_ms: f64,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Gate { Recorded, Matched }

struct Gen(u64);
impl Gen {
    fn next(&mut self) -> u64 { self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15); let mut z = self.0; z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9); z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb); z ^ (z >> 31) }
    fn sym(&mut self) -> f32 { ((self.next() >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32 }
    fn f16(&mut self, n: usize, s: f32) -> Vec<u8> { (0..n).flat_map(|_| f16_bits(self.sym() * s).to_le_bytes()).collect() }
    fn f32(&mut self, n: usize, s: f32) -> Vec<u8> { (0..n).flat_map(|_| (self.sym() * s).to_le_bytes()).collect() }
}
fn u32b(v: &[u32]) -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() }

struct Bat { b: Builder, inputs: Vec<(T, Vec<u8>)>, outs: Vec<(String, T)>, g: Gen }
impl Bat {
    fn inp(&mut self, name: &str, d: Vec<u8>) -> T { let t = self.b.tensor(name, Kind::Input, d.len() as u64); self.inputs.push((t, d)); t }
    fn in16(&mut self, name: &str, n: usize, sc: f32) -> T { let d = self.g.f16(n, sc); self.inp(name, d) }
    fn in32(&mut self, name: &str, n: usize, sc: f32) -> T { let d = self.g.f32(n, sc); self.inp(name, d) }
    fn out(&mut self, fam: &str, bytes: u64) -> T { let t = self.b.tensor(fam, Kind::Output, bytes); self.outs.push((fam.into(), t)); t }
}

/// Subgroup-scoped choices follow the device: gemv_rows' hardware subgroup is 64 where the device can
/// require it, else the shared-memory realization (0, the same bits); attn_relpos (thread per query)
/// requires 64, else the device's default size (as its candidates do).
fn build(caps: &crate::caps::Caps) -> Result<Bat, Error> {
    let coopmat = caps.has_k1();
    let hw64 = if caps.can_require(64) { 64 } else { 0 };
    let relpos_sg = if caps.can_require(64) { 64 } else { caps.sg_default };
    let mut b = Builder::new();
    b.storage_align = caps.storage_align;
    let mut s = Bat { b, inputs: vec![], outs: vec![], g: Gen(0x5eed_0f_ba77e7) };
    // eltwise: every unary op over one shared input containing specials
    let mut xs: Vec<f32> = (0..1024).map(|i| (i as f32 - 512.0) * 0.173).collect();
    xs.extend([0.0, -0.0, f32::from_bits(1), 1e-30, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 88.7]);
    let n = xs.len() as u32;
    let tx = s.inp("x", xs.iter().flat_map(|v| v.to_le_bytes()).collect());
    for op in 0u32..=10 {
        let to = s.out(&format!("eltwise.op{op}"), n as u64 * 4);
        ops::forced::eltwise(&mut s.b, "elt", EltwiseSpec { OP: op, IN_F32: true, OUT_F32: true }, EltwisePush { n, ..Default::default() }, tx, None, to)?;
    }
    // K1 / K2 / K3
    let (m, nn, k) = (40u32, 48u32, 96u32);
    let ta = s.in16("a", (m * k) as usize, 1.0);
    let tw = s.in16("w", (nn * k) as usize, 0.1);
    let tb = s.in32("bias", nn as usize, 0.2);
    let gp = GemmFmaPush { M: m, N: nn, K: k, lda: k, ldb: k, ldc: nn, ldr: nn, sa: 0, sb: 0, sc: 0, sr: 0, alpha: 1.0 };
    let to = s.out("gemm_fma", (m * nn * 4) as u64);
    ops::forced::gemm(&mut s.b, "k2", GemmKernel::Fma(GemmFmaSpec { F16_CVT: 0, GT: 0, TM: 2, TN: 2, PARTS: 2, ACT: 1, HAS_BIAS: true, HAS_RES: false, RES_FIRST: false, OUT_F32: true, RES_F32: false, A_F32: false, B_F32: false }), gp, 1, ta, tw, to, Some(tb), None)?;
    if coopmat {
        let to = s.out("gemm_wmma", (m * nn * 4) as u64);
        ops::forced::gemm(&mut s.b, "k1", GemmKernel::Wmma(GemmWmmaSpec { WG_X: 64, SG: 32, WM: 2, WN: 2, PARTS: 2, ACT: 2, HAS_BIAS: true, HAS_RES: false, RES_FIRST: false, OUT_F32: true, RES_F32: false, B_TILED: false }), gp, 1, ta, tw, to, Some(tb), None)?;
    }
    if coopmat {
        let to = s.out("gemm_wmma_blk", (m * nn * 4) as u64);
        ops::forced::gemm(&mut s.b, "k1blk", GemmKernel::WmmaBlk(GemmWmmaBlkSpec { WG_X: 128, SG: 32, WM: 1, WN: 1, SGM: 2, SGN: 2, ACT: 1, HAS_BIAS: true, HAS_RES: false, RES_FIRST: false, OUT_F32: true, RES_F32: false, KSTEPS: 2, A_SPLIT: false, B_SPLIT: false, DIRECT_C: false, EPI8: false, A_CONV: false }), gp, 1, ta, tw, to, Some(tb), None)?;
    }
    let to = s.out("gemv_rows", (4 * nn * 4) as u64);
    ops::forced::gemv(&mut s.b, "k3", GemvRowsSpec { F16_CVT: 0, W_F32: false, WG_X: 128, SG: 64, HW: hw64, RMAX: 8, ACT: 0, HAS_BIAS: false, HAS_RES: false, RES_FIRST: false, OUT_F32: true, RES_F32: false, X_F32: false, W_I8: false },
        GemvRowsPush { R: 4, N: nn, K: k, ldx: k, ldy: nn, ldr: 0, alpha: 1.0 }, ta, tw, to, None, None, None)?;
    // K4
    let tg = s.in32("gamma", k as usize, 1.0);
    let tbeta = s.in32("beta", k as usize, 0.2);
    let to = s.out("norm", (m * k * 4) as u64);
    ops::forced::norm(&mut s.b, "k4", NormSpec { WG_X: 256, MODE: 0, IN_F32: false, OUT_F32: true }, NormPush { rows: m, W: k, ldi: k, ldo: k, gridx: 0, eps: 1e-5 }, ta, to, Some(tg), Some(tbeta))?;
    // K5a/b/c/d on one q/k/v set: [t, h=1, d=64]
    let (t, d) = (24u32, 64u32);
    let tq = s.in16("q", (t * d) as usize, 1.0);
    let tk = s.in16("k", (t * d) as usize, 1.0);
    let tv = s.in16("v", (t * d) as usize, 1.0);
    let to = s.out("attn_bidir", (t * d * 4) as u64);
    ops::forced::attn_bidir(&mut s.b, "k5a", AttnBidirSpec { WG_X: 64, D: d, KC: 32, OUT_F32: true, HAS_KLEN: false, QKV_F32: false, CHUNK_ACC: false },
        AttnBidirPush { Tq: t, Tk: t, q_st: d, q_sh: 0, q_sb: 0, k_st: d, k_sh: 0, k_sb: 0, v_st: d, v_sh: 0, v_sb: 0, o_st: d, o_sh: 0, o_sb: 0, scale: 0.125 }, 1, 1, tq, tk, tv, to, None)?;
    let tp = s.in16("pe", ((2 * t - 1) * d) as usize, 1.0);
    let tu = s.in32("u", d as usize, 0.3);
    let to = s.out("attn_relpos", (t * d * 4) as u64);
    ops::forced::attn_relpos(&mut s.b, "k5b", AttnRelposSpec { WG_X: 64, D: d, KC: 32, OUT_F32: true, HAS_KLEN: false, SG: relpos_sg, ..Default::default() },
        AttnRelposPush { T: t, q_st: d, q_sh: 0, q_sb: 0, k_st: d, k_sh: 0, k_sb: 0, v_st: d, v_sh: 0, v_sb: 0, o_st: d, o_sh: 0, o_sb: 0, p_st: d, p_sh: 0, P0: t as i32 - 1, PI: -1, PJ: 1, WIN: 4, scale: 0.125, Q0: 0, H0: 0, C0: 0, CN: 0, NH: 0 },
        1, 1, 2 * t - 1, tq, tk, tv, tp, to, tu, tu, None)?;
    let tl = s.inp("rowlen", u32b(&[24, 9]));
    let ti = s.inp("ind", u32b(&(0..2 * t).map(|i| (i % 3 == 0) as u32 * 0).collect::<Vec<_>>()));
    let to = s.out("attn_cached", (2 * d * 4) as u64);
    ops::forced::attn_cached(&mut s.b, "k5c", AttnCachedSpec { WG_X: 64, D: d, CH: 8, MAXCH: 4, OUT_F32: true }, AttnCachedPush { H: 1, CTX: t, q_st: d, o_st: d, scale: 0.125 }, 2, 1, tq, tk, tv, to, tl, ti)?;
    let twin = s.inp("win", u32b(&[0, 0]));
    let to = s.out("attn_cross", (2 * d * 4) as u64);
    ops::forced::attn_cross(&mut s.b, "k5d", AttnCrossSpec { WG_X: 64, D: d, CH: 8, MAXCH: 4, OUT_F32: true }, AttnCrossPush { H: 1, Tk: t, q_st: d, o_st: d, scale: 0.125 }, 2, 1, tq, tk, tv, to, twin)?;
    // K6 direct (dw k9) and K7 direct (3x3 s2, residual relu)
    let tc = s.in16("cx", 4 * 40, 1.0);
    let tcw = s.in16("cw", 4 * 9, 0.3);
    let to = s.out("conv1d", (4 * 40 * 4) as u64);
    ops::forced::conv1d(&mut s.b, "k6", Conv1dSpec { W_F32: false, CO_FAST: false, MODE: 0, ACT: 2, HAS_BIAS: false, HAS_RES: false, RES_FIRST: false, IN_F32: false, OUT_F32: true },
        Conv1dPush { B: 1, Cin: 4, T: 40, Cout: 4, Tout: 40, KS: 9, S: 1, P: 4, DIL: 1, G: 4, i_sc: 40, i_st: 1, i_sb: 160, o_sc: 40, o_st: 1, o_sb: 160, alpha: 1.0 }, tc, Some(tcw), to, None, None)?;
    let t2 = s.in16("c2x", 2 * 8 * 8, 1.0);
    let t2w = s.in16("c2w", 3 * 2 * 9, 0.3);
    let t2b = s.in32("c2b", 3, 0.1);
    let to = s.out("conv2d", (3 * 4 * 4 * 4) as u64);
    ops::forced::conv2d(&mut s.b, "k7", Conv2dSpec { W_F32: false, MODE: 0, ACT: 3, HAS_BIAS: true, HAS_RES: false, RES_FIRST: true, IN_F32: false, OUT_F32: true, VEC8: false },
        Conv2dPush { B: 1, Cin: 2, H: 8, W: 8, Cout: 3, Ho: 4, Wo: 4, KH: 3, KW: 3, SY: 2, SX: 2, PY: 1, PX: 1, G: 1, alpha: 1.0, lsh: 0 }, t2, Some(t2w), to, Some(t2b), None)?;
    // K8: framing (Kaldi path: DC, preemph) and log
    let ts = s.in32("samples", 1200, 0.5);
    let twnd = s.in32("window", 400, 1.0);
    let to = s.out("features.frame", (5 * 512 * 4) as u64);
    ops::forced::features(&mut s.b, "k8", FeaturesSpec { MODE: 0, PAD: 0, REMOVE_DC: true, KIND: 0 }, FeaturesPush { n: 1200, F: 5, NFFT: 512, L: 400, HOP: 160, off: 0, scale: 32768.0, c: 0.97, ..Default::default() }, ts, Some(twnd), to)?;
    let to = s.out("features.log", 1200 * 4);
    ops::forced::features(&mut s.b, "k8log", FeaturesSpec { MODE: 2, ..Default::default() }, FeaturesPush { n: 1200, guard: 0.0, floor_: 1e-10, mul: 0.4342945, ..Default::default() }, ts, None, to)?;
    // K9 (with the timestamp rule)
    let v = 600u32;
    let tlg = s.in32("logits", 2 * v as usize, 6.0);
    let tsup = s.inp("sup", u32b(&[1, 2, 3]));
    let trp = s.inp("rowp", u32b(&[0, 0, 500, 599, 0, 0, 500, 550]));
    let (oi, ol, ost) = (s.out("vocab.ids", 2 * 5 * 4), s.out("vocab.lp", 2 * 5 * 4), s.out("vocab.stat", 2 * 8));
    ops::forced::vocab(&mut s.b, "k9", VocabSpec { KMAX: 8, LOGIT_F32: true, WRITE_FULL: false, TS_RULE: true, BLANK_ROW: false }, VocabPush { V: v, ld: v, off: 0, K: 5, nsup: 3, TS: 500, blank0: 7, blank1: 8, use_blank: 1 }, 2, tlg, tsup, trp, oi, ol, None, ost)?;
    // K10 embed + pos
    let tids = s.inp("ids", u32b(&[3, 1, 4, 1]));
    let to = s.out("gather.embed", (4 * k * 2) as u64);
    ops::forced::gather(&mut s.b, "k10", GatherSpec { MODE: 0, HAS_POS: true, OUT_F32: false }, GatherPush { R: 4, W: k, CTX: 8, lds: 0, ldd: k }, tw, to, tids, Some(tids), None, Some(tw), nn as u64, 0)?;
    // K11
    let tz = s.in32("z", 2 * 4 * 64, 3.0);
    let tcp = s.in32("cprev", 2 * 64, 1.0);
    let (oh, oc) = (s.out("lstm.h", 2 * 64 * 4), s.out("lstm.c", 2 * 64 * 4));
    ops::forced::lstm_cell(&mut s.b, "k11", LstmCellSpec { H_F32: true }, LstmCellPush { R: 2, H: 64, ldz: 256 }, tz, tcp, oh, oc)?;
    // K12 stats + l2
    let to = s.out("pool.stats", (2 * 4) as u64 * 4);
    ops::forced::pool(&mut s.b, "k12", PoolSpec { MODE: 0, IN_F32: false, OUT_F32: true, UNBIASED: 1 }, PoolPush { B: 1, C: 4, T: 40, sc: 40, st: 1, sb: 160, n: 0, eps: 1e-5, ..Default::default() }, tc, to, None)?;
    let to = s.out("pool.l2", (m * k * 4) as u64);
    ops::forced::pool(&mut s.b, "k12l2", PoolSpec { MODE: 2, IN_F32: false, OUT_F32: true, UNBIASED: 0 }, PoolPush { B: m, C: k, eps: 1e-12, ..Default::default() }, ta, to, None)?;
    // K13 copy
    let to = s.out("probe.copy", 1024);
    ops::forced::probe(&mut s.b, "k13", ProbeSpec { MODE: 1 }, 64, 1, Some(tw), to, 0)?;
    // K16 sincnet: SINCPOOL (time-major), POOL3, INORM, LRELU
    let (bb, c, t) = (2u32, 8u32, 30u32);
    let tg = s.in32("sinc.g", ((bb - 1) * 20 + 3 * t) as usize * c as usize, 2.0);
    let tst = s.inp("sinc.stats", [0.01f32, 0.3, -0.02, 0.5].iter().flat_map(|v| v.to_le_bytes()).collect());
    let twn = s.inp("sinc.wn", [1.1f32, 0.05].iter().flat_map(|v| v.to_le_bytes()).collect());
    let tsum = s.in32("sinc.s", c as usize, 1.0);
    let to = s.out("sincnet.pool", (bb * c * t) as u64 * 4);
    ops::forced::sincnet(&mut s.b, "k16a", SincnetSpec { MODE: 0 }, SincnetPush { B: bb, C: c, Tout: t, i_sc: 1, i_st: c, o_sb: t * c, o_sc: 1, o_st: c, cs: 20, ..Default::default() }, tg, to, Some(tst), Some(twn), Some(tsum))?;
    let tx = s.in32("sinc.x", (bb * 3 * t * c) as usize, 2.0);
    let tgm = s.in32("sinc.gamma", c as usize, 1.0);
    let tbt = s.in32("sinc.beta", c as usize, 0.5);
    let tmj = SincnetPush { B: bb, C: c, Tin: 3 * t, Tout: t, i_sb: 3 * t * c, i_sc: 1, i_st: c, o_sb: t * c, o_sc: 1, o_st: c, eps: 1e-5, slope: 0.01, ..Default::default() };
    let to = s.out("sincnet.pool3", (bb * c * t) as u64 * 4);
    ops::forced::sincnet(&mut s.b, "k16b", SincnetSpec { MODE: 1 }, tmj, tx, to, None, None, None)?;
    let to = s.out("sincnet.inorm", (bb * 3 * t * c) as u64 * 4);
    ops::forced::sincnet(&mut s.b, "k16c", SincnetSpec { MODE: 2 }, SincnetPush { o_sb: 3 * t * c, ..tmj }, tx, to, None, Some(tgm), Some(tbt))?;
    let to = s.out("sincnet.lrelu", (bb * 3 * t * c) as u64 * 4);
    ops::forced::sincnet(&mut s.b, "k16d", SincnetSpec { MODE: 3 }, SincnetPush { n: bb * 3 * t * c, slope: 0.01, ..Default::default() }, tx, to, None, None, None)?;
    // K17 lstm_seq: 5 sequences (a partial group) of 6 steps, H 16
    let (h, nb, st) = (16u32, 5u32, 6u32);
    let tz = s.in32("lstmseq.z", (nb * st * 8 * h) as usize, 1.5);
    let tw = s.in32("lstmseq.w", (2 * 4 * h * h) as usize, 0.25);
    let th = s.in32("lstmseq.h", (2 * nb * h) as usize, 0.0);
    let tc = s.in32("lstmseq.c", (2 * nb * h) as usize, 0.0);
    let to = s.out("lstmseq.out", (nb * st * 2 * h) as u64 * 4);
    ops::forced::lstm_seq(&mut s.b, "k17", LstmSeqSpec { H: h, WG_X: 4 * h, SEQ: 4 }, LstmSeqPush { B: nb, T: st, ldz: 8 * h, ldo: 2 * h, s0: 0, ns: 0, init: 1 }, tz, tw, th, tc, to)?;
    // the decoder LMs: K15 int8 GEMM, K18 flash and K19 row GQA attention (5 query heads on the one
    // KV head of the K5 cache above, [24, 1, 64]), K20 RMSNORM, ROPE_KV and SWIGLU
    let (g5, hd, ctx) = (5u32, 64u32, 24u32); // ctx: the K5 cache's positions
    if coopmat {
        let (mi, ni, ki) = (32u32, 64u32, 64u32);
        let ta = s.in16("i8.a", (mi * ki) as usize, 1.0);
        let tw = { let d: Vec<u8> = (0..ni * ki).map(|_| (s.g.next() >> 56) as u8).collect(); s.inp("i8.w", d) };
        let tsc = s.in32("i8.scale", ni as usize, 0.01);
        let to = s.out("gemm_i8", (mi * ni * 4) as u64);
        ops::forced::gemm_i8(&mut s.b, "k15", GemmI8Spec { WG_X: 64, SG: 32, WM: 2, WN: 2, SGM: 1, SGN: 2, KSTEPS: 2, OUT_F32: true, HAS_RES: false, DIRECT_C: false },
            GemmI8Push { M: mi, N: ni, K: ki, lda: ki, ldc: ni, ldr: ni }, ta, tw, tsc, to, None)?;
    }
    let tq5 = s.in16("gqa.q", (16 * g5 * hd) as usize, 1.0);
    if coopmat && caps.can_require(32) {
        let tl = s.inp("flash.rowlen", u32b(&(0..16).map(|i| 9 + i).collect::<Vec<u32>>()));
        let to = s.out("attn_flash", (16 * g5 * hd * 4) as u64);
        ops::forced::attn_flash(&mut s.b, "k18", AttnFlashSpec { WG_X: 32 * g5, SG: 32, G: g5, OUT_F32: true },
            AttnFlashPush { R: 16, HKV: 1, CTX: ctx, q_st: g5 * hd, o_st: g5 * hd, scale: 0.125 }, g5, tq5, tk, tv, to, tl)?;
    }
    let tl = s.inp("gqa.rowlen", u32b(&[24, 9]));
    let to = s.out("attn_gqa", (2 * g5 * hd * 4) as u64);
    ops::forced::attn_gqa(&mut s.b, "k19", AttnGqaSpec { WG_X: 64, D: hd, CH: 8, MAXCH: 4, OUT_F32: true, G: g5 },
        AttnGqaPush { HKV: 1, CTX: ctx, q_st: g5 * hd, o_st: g5 * hd, scale: 0.125 }, 2, g5, tq5, tk, tv, to, tl)?;
    let tx = s.in32("glue.x", 4 * 3 * hd as usize, 1.0);
    let tg = s.in32("glue.g", hd as usize, 1.0);
    let to = s.out("lm_glue.rmsnorm", (4 * hd * 4) as u64);
    ops::rmsnorm(&mut s.b, "k20a", true, LmGluePush { rows: 4, W: hd, ldi: 3 * hd, ldo: hd, QW: 0, KW: 0, eps: 1e-5 }, tx, to, tg)?;
    // a two-position cache, both rows written (in swapped order), so every output byte is defined
    let ttab = s.in32("glue.table", 2 * 64, 1.0);
    let tpos = s.inp("glue.pos", u32b(&[1, 0]));
    let (tq, tkc, tvc) = (s.out("lm_glue.rope.q", 2 * hd as u64 * 2), s.out("lm_glue.rope.k", 2 * hd as u64 * 2), s.out("lm_glue.rope.v", 2 * hd as u64 * 2));
    ops::rope_kv(&mut s.b, "k20b", LmGluePush { rows: 2, W: 0, ldi: 3 * hd, ldo: hd, QW: hd, KW: hd, eps: 0.0 }, 2, tx, tq, ttab, tpos, tkc, tvc)?;
    let to = s.out("lm_glue.swiglu", 2 * hd as u64 * 2);
    ops::swiglu(&mut s.b, "k20c", LmGluePush { rows: 2, W: hd, ldi: 3 * hd, ldo: hd, QW: 0, KW: 0, eps: 0.0 }, tx, to)?;
    Ok(s)
}

/// How this device evaluates `fma` in the Exact kernels (`caps::Fma`). gemm_fma and gemv_rows each
/// run x0 * w0 + x1 * w1 with (x0, w0) = (1, -1) and x1 = w1 = 1 + 2^-12, so the second step is
/// fma(x1, x1, -1): the product 1 + 2^-11 + 2^-24 is exact under one rounding (result 2^-11 + 2^-24)
/// and an f32 tie that rounds to even under two (result 2^-11). Both kernels must agree: a device whose
/// kernels disagree has no single fma behaviour to model, and is refused.
pub(crate) fn fma_mode(dev: &mut Device) -> Result<crate::caps::Fma, Error> {
    use crate::caps::Fma;
    let x1 = 1.0f32 + 2f32.powi(-12);
    let (fused, split) = (2f32.powi(-11) + 2f32.powi(-24), 2f32.powi(-11));
    let f32b = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let mut b = Builder::new().aligned_for(dev);
    let ta = b.tensor("a", Kind::Input, 16);
    let tw = b.tensor("w", Kind::Input, 16);
    let tg = b.tensor("gemm", Kind::Output, 4);
    let tv = b.tensor("gemv", Kind::Output, 4);
    let gp = GemmFmaPush { M: 1, N: 1, K: 2, lda: 2, ldb: 2, ldc: 1, ldr: 1, sa: 0, sb: 0, sc: 0, sr: 0, alpha: 1.0 };
    ops::forced::gemm(&mut b, "fma.gemm", GemmKernel::Fma(GemmFmaSpec { F16_CVT: 0, GT: 0, TM: 1, TN: 1, PARTS: 1, ACT: 0, HAS_BIAS: false, HAS_RES: false, RES_FIRST: false, OUT_F32: true, RES_F32: false, A_F32: true, B_F32: true }), gp, 1, ta, tw, tg, None, None)?;
    // HW 0: the shared-memory realization runs on every device (same bits as any HW)
    ops::forced::gemv(&mut b, "fma.gemv", GemvRowsSpec { F16_CVT: 0, W_F32: true, WG_X: 64, SG: 4, HW: 0, RMAX: 1, ACT: 0, HAS_BIAS: false, HAS_RES: false, RES_FIRST: false, OUT_F32: true, RES_F32: false, X_F32: true, W_I8: false },
        GemvRowsPush { R: 1, N: 1, K: 4, ldx: 4, ldy: 1, ldr: 0, alpha: 1.0 }, ta, tw, tv, None, None, None)?;
    let mut p = b.finish(dev)?;
    p.write(dev, ta, 0, &f32b(&[1.0, x1, 0.0, 0.0]))?;
    p.write(dev, tw, 0, &f32b(&[-1.0, x1, 0.0, 0.0]))?;
    p.calibrate(dev, crate::plan::DEFAULT_SLICE_MS)?;
    p.run(dev)?;
    let mut got = Vec::new();
    for t in [tg, tv] {
        let v = f32::from_le_bytes(p.read(dev, t, 0, 4)?.try_into().unwrap());
        got.push(if v == fused { Some(Fma::Fused) } else if v == split { Some(Fma::Split) } else { None });
    }
    p.free(dev);
    match got[..] {
        [Some(a), Some(b)] if a == b => Ok(a),
        _ => Err(Error::NoDevice(format!("fma probe: gemm_fma {:?}, gemv_rows {:?} (fused {fused:e}, split {split:e}): no single fma behaviour", got[0], got[1]))),
    }
}

/// What an f16 store answer is a measurement of: the device key (pci, driver id and version, flavor,
/// fma), the driver build (`driver_build_witness`: version, driver info, pipeline cache UUID) and the
/// SPIR-V of the two probed kernels for this flavor. Equal keys mean the same compiler compiling the
/// same code, so the same answer.
pub fn f16_store_key(caps: &crate::caps::Caps) -> String {
    use crate::vk::Kernel;
    let f = caps.flavor as usize;
    let mut h = blake3::Hasher::new();
    // the probe's pipelines have ACT 0: the SPIRIVIA_NOACT modules
    h.update(&Kernel::GemmFma.spirv_hash_noact_of(f));
    h.update(&Kernel::GemvRows.spirv_hash_noact_of(f));
    let w = blake3::Hash::from(caps.driver_build_witness()).to_hex();
    format!("{}-{}-{}", caps.device_key(), &w[..16], &h.finalize().to_hex()[..16])
}

/// Answers measured on known device builds (`tuning/f16store.json`, written from the probe by the t7
/// test that also checks them): a device whose `f16_store_key` is listed skips the probe and its
/// pipeline compiles. Any other device probes.
pub fn f16_store_shipped(caps: &crate::caps::Caps, gemv: bool, l: crate::caps::Last) -> Option<u32> {
    let v: serde_json::Value = serde_json::from_str(include_str!("tuning/f16store.json")).ok()?;
    let e = v["entries"].get(f16_store_key(caps))?;
    e[if gemv { "gemv" } else { "gemm" }].get(l as usize)?.as_u64().map(|x| x as u32).filter(|x| [1, 2, 4].contains(x))
}

/// The store for one (kernel, last op) on this device (`caps::F16Store`): the plain hardware convert
/// (2) if `f16_fuses` reads it exact there, else the fenced one (4) if that reads exact, else the
/// integer RTE (1). An activation last (`None`) is not probed: 1.
pub(crate) fn f16_store(dev: &mut Device, gemv: bool, last: Option<crate::caps::Last>) -> Result<u32, Error> {
    let Some(l) = last else { return Ok(1) };
    // both hardware candidates in one program: one plan, one recording, one submission per op
    let r = f16_fuses_at(dev, &[2, 4], Some((gemv, l)))?;
    Ok([2, 4].into_iter().zip(r).find(|(_, f)| !f.fuses(gemv, l)).map_or(1, |(c, _)| c))
}

/// `f16_fuses_at` over every (kernel, last op).
pub fn f16_fuses(dev: &mut Device, cvt: u32) -> Result<crate::caps::F16Fuses, Error> { Ok(f16_fuses_at(dev, &[cvt], None)?[0]) }

/// Where the f32 -> f16 store F16_CVT = `cvt` keeps SPIR-V's two roundings. Each Exact kernel runs
/// with it (2, 4: the hardware converts; 1 and 3 are for the probe's own test)
/// once per `Last`, on an input whose last f32 op rounds onto the f16 tie 1 + 2^-11 while the exact
/// result is above it:
/// - Mul: (1 + 2^-12) * (1 + 2^-12) = 1 + 2^-11 + 2^-24, an f32 tie that rounds to even onto 1 + 2^-11;
/// - Bias: (1 + 2^-11) + 2^-30; Res16 / Res32: (2^-11 + 2^-30) + 1.0 read as f16 / f32.
///
/// Two roundings (f32, then RTE to f16 on the tie) give 0x3c00; one rounding of the exact result gives
/// 0x3c01; anything else is refused. gemm_fma runs TM = TN = 1; gemv_rows runs every store shape it has:
/// SG 4 with RMAX 1 (the convert after the row loop) and RMAX 8 (> SG: in the loop), and SG 64 with
/// RMAX 8 (after the loop, behind RMAX masked candidates). A kernel fuses after `l` if any shape does.
/// `only`: probe just that (kernel is gemv, last op); the other bits read as not fused. One result per
/// entry of `cvts`, all measured in one program. The ops are single elements, so they run uncalibrated
/// (one op per submission, each still measured against the ceiling).
fn f16_fuses_at(dev: &mut Device, cvts: &[u32], only: Option<(bool, crate::caps::Last)>) -> Result<Vec<crate::caps::F16Fuses>, Error> {
    use crate::caps::{F16Fuses, Last};
    let f32b = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let p = |e: i32| 2f32.powi(e);
    let mut b = Builder::new().aligned_for(dev);
    // (cvt index, kernel is gemv, last, output, inputs to write)
    let mut runs: Vec<(usize, bool, Last, T, Vec<(T, Vec<u8>)>)> = Vec::new();
    for (ci, &cvt) in cvts.iter().enumerate() {
    for last in Last::ALL {
        let (s, alpha) = match last { Last::Mul => (1.0 + p(-12), 1.0 + p(-12)), Last::Bias => (1.0 + p(-11), 1.0), _ => (p(-11) + p(-30), 1.0) };
        let (has_bias, has_res, res_f32) = (last == Last::Bias, matches!(last, Last::Res16 | Last::Res32), last == Last::Res32);
        let res_bytes = if res_f32 { f32b(&[1.0]) } else { vec![0x00, 0x3c, 0, 0] };
        let tag = format!("c{cvt}.{last:?}");
        // gemm_fma
        if only.is_none_or(|o| o == (false, last)) {
            let ta = b.tensor(&format!("{tag}.ga"), Kind::Input, 8);
            let tw = b.tensor(&format!("{tag}.gw"), Kind::Input, 8);
            let tc = b.tensor(&format!("{tag}.gc"), Kind::Output, 4);
            let mut ins = vec![(ta, f32b(&[s, 0.0])), (tw, f32b(&[1.0, 0.0]))];
            let tb = has_bias.then(|| { let t = b.tensor(&format!("{tag}.gb"), Kind::Input, 4); ins.push((t, f32b(&[p(-30)]))); t });
            let tr = has_res.then(|| { let t = b.tensor(&format!("{tag}.gr"), Kind::Input, 4); ins.push((t, res_bytes.clone())); t });
            let gp = GemmFmaPush { M: 1, N: 1, K: 2, lda: 2, ldb: 2, ldc: 1, ldr: 1, sa: 0, sb: 0, sc: 0, sr: 0, alpha };
            let spec = GemmFmaSpec { F16_CVT: cvt, GT: 0, TM: 1, TN: 1, PARTS: 1, ACT: 0, HAS_BIAS: has_bias, HAS_RES: has_res, RES_FIRST: false, OUT_F32: false, RES_F32: res_f32, A_F32: true, B_F32: true };
            ops::forced::gemm(&mut b, &format!("f16.gemm.{tag}"), GemmKernel::Fma(spec), gp, 1, ta, tw, tc, tb, tr)?;
            runs.push((ci, false, last, tc, ins));
        }
        // gemv_rows (HW 0: the shared-memory realization runs on every device; the store is the same code)
        for (sg, rmax) in [(4u32, 1u32), (4, 8), (64, 8)] {
            if only.is_some_and(|o| o != (true, last)) { continue; }
            let id = format!("{tag}.v{sg}x{rmax}");
            let tx = b.tensor(&format!("{id}.x"), Kind::Input, 16);
            let tw = b.tensor(&format!("{id}.w"), Kind::Input, 16);
            let ty = b.tensor(&format!("{id}.y"), Kind::Output, 4);
            let mut ins = vec![(tx, f32b(&[s, 0.0, 0.0, 0.0])), (tw, f32b(&[1.0, 0.0, 0.0, 0.0]))];
            let tb = has_bias.then(|| { let t = b.tensor(&format!("{id}.b"), Kind::Input, 4); ins.push((t, f32b(&[p(-30)]))); t });
            let tr = has_res.then(|| { let t = b.tensor(&format!("{id}.r"), Kind::Input, 4); ins.push((t, res_bytes.clone())); t });
            let spec = GemvRowsSpec { F16_CVT: cvt, W_F32: true, WG_X: sg, SG: sg, HW: 0, RMAX: rmax, ACT: 0, HAS_BIAS: has_bias, HAS_RES: has_res, RES_FIRST: false, OUT_F32: false, RES_F32: res_f32, X_F32: true, W_I8: false };
            ops::forced::gemv(&mut b, &format!("f16.gemv.{id}"), spec, GemvRowsPush { R: 1, N: 1, K: 4, ldx: 4, ldy: 1, ldr: 1, alpha }, tx, tw, ty, tb, tr, None)?;
            runs.push((ci, true, last, ty, ins));
        }
    }
    }
    let prog = b.finish(dev)?;
    for (_, _, _, _, ins) in &runs { for (t, d) in ins { prog.write(dev, *t, 0, d)?; } }
    prog.run(dev)?;
    let mut out = vec![F16Fuses::NONE; cvts.len()];
    let mut bad = Vec::new();
    for (ci, gemv, last, t, _) in &runs {
        let v = u16::from_le_bytes(prog.read(dev, *t, 0, 2)?.try_into().unwrap());
        let m = if *gemv { &mut out[*ci].gemv } else { &mut out[*ci].gemm };
        match v { 0x3c00 => {} 0x3c01 => *m |= 1 << *last as u8, _ => bad.push(format!("F16_CVT {} {} {last:?}: {v:04x}", cvts[*ci], if *gemv { "gemv_rows" } else { "gemm_fma" })) }
    }
    prog.free(dev);
    if !bad.is_empty() { return Err(Error::NoDevice(format!("f16 store probe: {bad:?}, neither two roundings (3c00) nor one (3c01)"))); }
    Ok(out)
}

/// The battery's program, built only (nothing written, calibrated or run): the op dumps cover it.
pub fn program(dev: &mut Device) -> Result<crate::plan::Program, Error> { build(dev.caps())?.b.finish(dev) }

/// Run the battery once on this device.
pub fn run(dev: &mut Device) -> Result<Report, Error> {
    let s = build(dev.caps())?;
    let Bat { b, inputs, outs, .. } = s;
    let sizes: Vec<(String, T, u64)> = outs.iter().map(|(f, t)| (f.clone(), *t, b.bytes(*t))).collect();
    let mut p = b.finish(dev)?;
    for (t, d) in &inputs { p.write(dev, *t, 0, d)?; }
    p.calibrate(dev, crate::plan::DEFAULT_SLICE_MS)?;
    let st = p.run(dev)?;
    let mut families: Vec<(String, [u8; 32])> = Vec::new();
    for (f, t, n) in &sizes {
        let bytes = p.read(dev, *t, 0, *n)?;
        let fam = f.split('.').next().unwrap_or(f).to_string();
        let mut h = blake3::Hasher::new();
        if let Some(pos) = families.iter().position(|x| x.0 == fam) { h.update(&families[pos].1); h.update(&bytes); families[pos].1 = *h.finalize().as_bytes(); }
        else { h.update(&bytes); families.push((fam, *h.finalize().as_bytes())); }
    }
    let mut h = blake3::Hasher::new();
    for (f, d) in &families { h.update(f.as_bytes()); h.update(d); }
    let pipes: Vec<&Pipeline> = p.pipelines().iter().collect();
    let backend = Backend::derive(b"probe-battery-v1", "f16", "", &pipes, dev.facts());
    let rep = Report { families, digest: *h.finalize().as_bytes(), backend, gpu_s: st.gpu_s, max_slice_ms: st.max_slice_ms() };
    p.free(dev);
    Ok(rep)
}

/// The warm-up gate: record on first sight of a Backend, refuse on a digest change under the same one.
pub fn gate(dir: &Path, rep: &Report) -> Result<Gate, Error> {
    std::fs::create_dir_all(dir)?;
    let f = dir.join(format!("{}.probe", rep.backend.hex()));
    let mut text = String::new();
    for (fam, d) in &rep.families { text += &format!("{fam} {}\n", blake3::Hash::from(*d).to_hex()); }
    match std::fs::read_to_string(&f) {
        Ok(old) if old == text => Ok(Gate::Matched),
        Ok(old) => {
            let diff: Vec<&str> = old.lines().zip(text.lines()).filter(|(a, b)| a != b).map(|(a, _)| a.split(' ').next().unwrap_or("")).collect();
            Err(Error::ProbeMismatch(format!("Backend {} unchanged but families differ: {diff:?}", rep.backend.stamp())))
        }
        Err(_) => { let tmp = f.with_extension("tmp"); std::fs::write(&tmp, &text)?; std::fs::rename(&tmp, &f)?; Ok(Gate::Recorded) }
    }
}
