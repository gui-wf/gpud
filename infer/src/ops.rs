//! The kernel manifest. Models call the contract-level constructors at the top of this module: they
//! state the math (the generated `<Kernel>Contract`, or `Gemm` for the GEMM family, the push geometry,
//! the tensors) and the device's schedule supplies every device choice (src/schedule.rs). Kernels with
//! no device choice (`Kernel::axes()` empty) take their contract too and run at once. `forced` holds the
//! spec-level constructors the schedules realize through; only the tuner, T0 tests, the probe battery
//! and the bench name specs (T7 checks models never do).
//!
//! Spec level: one typed constructor per kernel (family and mode). Each takes the kernel's own
//! spec and push structs, derives the grid, checks that every tensor holds the furthest element the
//! kernel will touch (the kernels never check bounds), estimates the op's time for the pre-flight cap
//! and adds it to the `Builder`.

use crate::Error;
use crate::caps::Caps;
use crate::plan::{Bind, Builder, Candidates, Kind, Realize, T};
use crate::schedule::{Key, Schedule};
use crate::vk::*;
use std::rc::Rc;

pub use forced::{grid1d, ConvA, GemmKernel, Offs, SHARED_MAX, blk_shared_bytes, wmma_shared_bytes};
// K20 (lm_glue) has no device choice: its three modes run at once, from their arguments
pub use forced::{rmsnorm, rope_kv, swiglu, swiglu_to, tts_qkn, tts_sample, tts_snake};
// K22 (hybrid, Qwen3.5) likewise
pub use forced::{dn_conv, dn_norm, dn_scan, dn_state, hybrid_gate, hybrid_qkn, DeltaNet};

// ------------------------------------------------------------------------------------ shared helpers

/// The contract entries and dims a key was made from (`Key::new`).
pub fn key_parts(k: &Key) -> (Vec<(u32, u32)>, Vec<u32>) {
    let mut it = k.0.split('|');
    it.next();
    let c = it.next().unwrap_or("").split(',').filter_map(|kv| { let (a, b) = kv.split_once('=')?; Some((a.parse().ok()?, b.parse().ok()?)) }).collect();
    let d = it.next().unwrap_or("").split(',').filter_map(|x| x.parse().ok()).collect();
    (c, d)
}
fn cv(c: &[(u32, u32)], id: u32) -> u32 { c.iter().find(|x| x.0 == id).map(|x| x.1).unwrap_or(0) }
fn dim(d: &[u32], i: usize) -> u32 { d.get(i).copied().unwrap_or(0) }

/// A candidate survives a fixed order (another row bucket already decided it).
fn keeps(fixed: Option<&(Kernel, Vec<(u32, u32)>)>, kernel: Kernel, order: &[(u32, u32)]) -> bool {
    fixed.map(|(k, o)| *k == kernel && o.as_slice() == order).unwrap_or(true)
}

/// Hardware subgroup sizes a kernel that requires one may run at: what the device can require, else
/// the one it runs at by default.
fn sg_options(caps: &Caps) -> Vec<u32> {
    let v = caps.subgroup_sizes();
    if v.is_empty() { vec![caps.sg_default] } else { v }
}

/// Workgroup widths up to the device's limit, preferred first.
fn widths(caps: &Caps, pref: &[u32]) -> Vec<u32> { pref.iter().copied().filter(|&w| w <= caps.max_invocations).collect() }

fn schedule(kernel: Kernel, order: Vec<(u32, u32)>, tile: Vec<(u32, u32)>) -> Schedule { Schedule { kernel, order, tile } }

/// The candidates function of a family (the tuner's and the T6 test's view).
pub fn candidates(family: &str) -> Option<Candidates> {
    Some(match family {
        "gemm" => gemm_candidates,
        "gemv_rows" => gemv_candidates,
        "norm" => norm_candidates,
        "attn_bidir" => attn_bidir_candidates,
        "attn_relpos" => attn_relpos_candidates,
        "attn_cached" | "attn_cross" => attn_split_candidates,
        "lstm_seq" => lstm_seq_candidates,
        "gemm_i8" => gemm_i8_candidates,
        "attn_flash" => attn_flash_candidates,
        "attn_gqa" => attn_gqa_candidates,
        _ => return None,
    })
}

// ------------------------------------------------------------------------------------ K1/K2 (contract)

/// How a GEMM's sums must be ordered, when the model's numerics name it (a precision that promises
/// an accumulation, e.g. parakeet's `f32fma-tree`). `Device`: the schedule picks the kernel and order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Acc {
    #[default]
    Device,
    /// K2, every 16-wide k tile summed from zero and the tiles added in order (PARTS = K / 16)
    Tiles16,
    /// K2 in three levels: tiles of 16, groups of 16 tiles, groups in order (GT = 16 when K > 256)
    Tree16,
}

/// The math of one GEMM, C = epilogue(alpha * A B^T + bias, res): everything but the kernel (K1
/// blocked, K1 or K2) and its tile, which the device's schedule picks. The kernel is part of the order
/// (the three accumulate differently); flags only one kernel has restrict the candidates (f32 A or B:
/// K2; hi/lo splits and implicit conv: K1 blocked; tiled B: K1).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Gemm {
    pub act: u32,
    pub bias: bool,
    pub res: bool,
    pub res_first: bool,
    pub out_f32: bool,
    pub res_f32: bool,
    pub a_f32: bool,
    pub b_f32: bool,
    pub a_split: bool,
    pub b_split: bool,
    pub b_tiled: bool,
    pub a_conv: bool,
    pub acc: Acc,
}

impl Gemm {
    /// Key entries (the family's own ids, kernel-independent).
    pub fn entries(&self) -> Vec<(u32, u32)> {
        let f = [self.bias, self.res, self.res_first, self.out_f32, self.res_f32, self.a_f32, self.b_f32, self.a_split, self.b_split, self.b_tiled, self.a_conv];
        let mut e = vec![(0, self.act)];
        e.extend(f.iter().enumerate().map(|(i, &b)| (i as u32 + 1, b as u32)));
        e.push((12, self.acc as u32));
        e
    }
    pub fn from_entries(e: &[(u32, u32)]) -> Gemm {
        let b = |i| cv(e, i) != 0;
        Gemm { act: cv(e, 0), bias: b(1), res: b(2), res_first: b(3), out_f32: b(4), res_f32: b(5), a_f32: b(6), b_f32: b(7), a_split: b(8), b_split: b(9), b_tiled: b(10), a_conv: b(11),
            acc: match cv(e, 12) { 1 => Acc::Tiles16, 2 => Acc::Tree16, _ => Acc::Device } }
    }
    fn fma_ok(&self) -> bool { !self.a_split && !self.b_split && !self.b_tiled && !self.a_conv }
    fn wmma_ok(&self) -> bool { self.acc == Acc::Device && !self.a_f32 && !self.b_f32 && !self.a_split && !self.b_split && !self.a_conv }
    fn blk_ok(&self) -> bool { self.acc == Acc::Device && !self.a_f32 && !self.b_f32 && !self.b_tiled }

    /// The spec-level kernel under a schedule. Tile flags whose preconditions this op's geometry does
    /// not meet (direct C on partial tiles, the 8-wide epilogue on unaligned strides) are dropped: a
    /// tile never changes bits, so a schedule tuned at one geometry stays valid at another.
    pub fn kernel(&self, s: &Schedule, p: &GemmFmaPush) -> Result<GemmKernel, Error> {
        let e: Vec<(u32, u32)> = s.order.iter().chain(&s.tile).copied().collect();
        Ok(match s.kernel {
            Kernel::GemmFma => {
                let mut x = GemmFmaSpec::from_entries(&e);
                (x.ACT, x.HAS_BIAS, x.HAS_RES, x.RES_FIRST, x.OUT_F32, x.RES_F32, x.A_F32, x.B_F32) = (self.act, self.bias, self.res, self.res_first, self.out_f32, self.res_f32, self.a_f32, self.b_f32);
                GemmKernel::Fma(x)
            }
            Kernel::GemmWmma => {
                let mut x = GemmWmmaSpec::from_entries(&e);
                (x.ACT, x.HAS_BIAS, x.HAS_RES, x.RES_FIRST, x.OUT_F32, x.RES_F32, x.B_TILED) = (self.act, self.bias, self.res, self.res_first, self.out_f32, self.res_f32, self.b_tiled);
                GemmKernel::Wmma(x)
            }
            Kernel::GemmWmmaBlk => {
                let mut x = GemmWmmaBlkSpec::from_entries(&e);
                (x.ACT, x.HAS_BIAS, x.HAS_RES, x.RES_FIRST, x.OUT_F32, x.RES_F32, x.A_SPLIT, x.B_SPLIT, x.A_CONV) = (self.act, self.bias, self.res, self.res_first, self.out_f32, self.res_f32, self.a_split, self.b_split, self.a_conv);
                let (bm, bn) = (x.SGM * x.WM * 16, x.SGN * x.WN * 16);
                if x.DIRECT_C && !(x.OUT_F32 && !x.EPI8 && p.M % bm == 0 && p.N % bn == 0) { x.DIRECT_C = false; }
                if x.EPI8 && (x.OUT_F32 || x.RES_F32 || p.N % 8 != 0 || p.ldc % 8 != 0 || (x.HAS_RES && p.ldr % 8 != 0) || p.sc % 8 != 0 || p.sr % 8 != 0) { x.EPI8 = false; }
                GemmKernel::WmmaBlk(x)
            }
            k => return Err(Error::Plan(format!("{k:?} is not a GEMM kernel"))),
        })
    }
}

/// K2 orders for a contract: (PARTS, GT).
fn fma_orders(acc: Acc, k: u32) -> Vec<(u32, u32)> {
    let kt = k.div_ceil(16).max(1);
    match acc {
        Acc::Tiles16 => vec![(kt, 0)],
        Acc::Tree16 => vec![(kt, if k > 256 { 16 } else { 0 })],
        Acc::Device => {
            let mut v = vec![(1, 0)];
            for p in [2u32, 4, 8, 16, 24, 32] { if p < kt { v.push((p, 0)); } }
            if kt > 1 { v.push((kt, 0)); }
            if kt > 16 { v.push((kt, 16)); }
            v
        }
    }
}

/// The K1 kernels run at the subgroup the 16x16x16 matrices are written for.
fn k1_sgs(caps: &Caps) -> Vec<u32> { sg_options(caps).into_iter().filter(|&s| s == 32 || s == 64).collect() }

/// Candidates for the GEMM family: every kernel the contract and the device allow, its orders, and its
/// tiles inside the device's shared memory and workgroup limits. `rows` is M.
pub fn gemm_candidates(caps: &Caps, k: &Key, rows: u32, fixed: Option<&(Kernel, Vec<(u32, u32)>)>) -> Vec<Schedule> {
    let (c, d) = key_parts(k);
    let g = Gemm::from_entries(&c);
    let (n, kk) = (dim(&d, 0), dim(&d, 1));
    let mut out = Vec::new();
    if caps.has_k1() && g.blk_ok() {
        for sg in k1_sgs(caps) {
            for (sgm, sgn) in [(2u32, 2u32), (4, 2), (1, 4), (4, 1), (2, 1), (1, 2), (2, 4), (1, 1), (4, 4)] {
                let wg = sg * sgm * sgn;
                if wg > caps.max_invocations { continue; }
                for (wm, wn) in [(2u32, 2u32), (1, 2), (2, 1), (1, 1), (4, 2), (2, 4), (4, 1), (1, 4), (4, 4)] {
                    for ks in [2u32, 1] {
                        let (bm, bn) = (sgm * wm * 16, sgn * wn * 16);
                        let directs: &[bool] = if g.out_f32 && rows % bm == 0 && n % bn == 0 { &[false, true] } else { &[false] };
                        let epis: &[bool] = if !g.out_f32 && !g.res_f32 && n % 8 == 0 { &[false, true] } else { &[false] };
                        for &dc in directs {
                            for &e8 in epis {
                                if dc && e8 { continue; }
                                let spec = GemmWmmaBlkSpec { WG_X: wg, SG: sg, WM: wm, WN: wn, SGM: sgm, SGN: sgn, KSTEPS: ks, DIRECT_C: dc, EPI8: e8, A_SPLIT: g.a_split, B_SPLIT: g.b_split, ..Default::default() };
                                if blk_shared_bytes(&spec) > caps.shared_bytes.min(SHARED_MAX) || !keeps(fixed, Kernel::GemmWmmaBlk, &[]) { continue; }
                                out.push(schedule(Kernel::GemmWmmaBlk, vec![], vec![(0, wg), (1, sg), (2, wm), (3, wn), (4, sgm), (5, sgn), (12, ks), (15, dc as u32), (16, e8 as u32)]));
                            }
                        }
                    }
                }
            }
        }
    }
    if caps.has_k1() && g.wmma_ok() {
        for sg in k1_sgs(caps) {
            for parts in [1u32, 2, 4] {
                let wg = sg * parts;
                if wg > caps.max_invocations || !keeps(fixed, Kernel::GemmWmma, &[(4, parts)]) { continue; }
                for (wm, wn) in [(2u32, 2u32), (1, 2), (2, 1), (1, 1), (4, 2), (2, 4), (4, 4)] {
                    let spec = GemmWmmaSpec { WG_X: wg, SG: sg, WM: wm, WN: wn, PARTS: parts, ..Default::default() };
                    if wmma_shared_bytes(&spec) > caps.shared_bytes.min(SHARED_MAX) { continue; }
                    out.push(schedule(Kernel::GemmWmma, vec![(4, parts)], vec![(0, wg), (1, sg), (2, wm), (3, wn)]));
                }
            }
        }
    }
    if g.fma_ok() && caps.max_invocations >= 256 {
        for (parts, gt) in fma_orders(g.acc, kk) {
            let order = vec![(2, parts), (11, gt)];
            if !keeps(fixed, Kernel::GemmFma, &order) { continue; }
            for (tm, tn) in [(4u32, 4u32), (8, 4), (4, 8), (2, 2), (2, 4), (4, 2), (8, 8)] {
                if (16 * 16 * (tm + tn)) as u64 * 4 > caps.shared_bytes { continue; }
                out.push(schedule(Kernel::GemmFma, order.clone(), vec![(0, tm), (1, tn)]));
            }
        }
    }
    out
}

fn gemm_key(c: &Gemm, p: &GemmFmaPush, batch: u32) -> Key { Key::new("gemm", &c.entries(), &[p.N, p.K, batch]) }

/// C[z] = epilogue(alpha * A[z] B[z]^T + bias, res) (see `forced::gemm`); the device picks the kernel,
/// its order and its tile.
#[allow(clippy::too_many_arguments)]
pub fn gemm(b: &mut Builder, label: &str, c: Gemm, p: GemmFmaPush, batch: u32, a: T, w: T, cc: T, bias: Option<T>, res: Option<T>) -> Result<(), Error> {
    gemm_split(b, label, c, p, batch, a, w, None, cc, bias, res, Offs::default())
}

/// `gemm` on views: operand X starts `off.X` bytes into its tensor.
#[allow(clippy::too_many_arguments)]
pub fn gemm_at(b: &mut Builder, label: &str, c: Gemm, p: GemmFmaPush, batch: u32, a: T, w: T, cc: T, bias: Option<T>, res: Option<T>, off: Offs) -> Result<(), Error> {
    gemm_split(b, label, c, p, batch, a, w, None, cc, bias, res, off)
}

/// `gemm_at` with the weights' low halves (`c.b_split`).
#[allow(clippy::too_many_arguments)]
pub fn gemm_split(b: &mut Builder, label: &str, c: Gemm, p: GemmFmaPush, batch: u32, a: T, w: T, wlo: Option<T>, cc: T, bias: Option<T>, res: Option<T>, off: Offs) -> Result<(), Error> {
    if c.a_conv { return Err(Error::Plan(format!("{label}: an implicit-conv GEMM goes through gemm_conv"))); }
    let lab = label.to_string();
    let realize: Realize = Rc::new(move |b, s| forced::gemm_split(b, &lab, c.kernel(s, &p)?, p, batch, a, w, wlo, cc, bias, res, off));
    b.scheduled(label, gemm_key(&c, &p, batch), p.M, gemm_candidates, realize);
    Ok(())
}

/// Implicit-GEMM conv (`c.a_conv`, see `forced::gemm_conv`).
#[allow(clippy::too_many_arguments)]
pub fn gemm_conv(b: &mut Builder, label: &str, c: Gemm, p: GemmFmaPush, conv: ConvA, x: T, w: T, cc: T, bias: Option<T>, res: Option<T>) -> Result<(), Error> {
    if !c.a_conv { return Err(Error::Plan(format!("{label}: gemm_conv states a_conv"))); }
    let lab = label.to_string();
    let realize: Realize = Rc::new(move |b, s| forced::gemm_conv(b, &lab, c.kernel(s, &p)?, p, conv, x, w, cc, bias, res));
    b.scheduled(label, gemm_key(&c, &p, 1), p.M, gemm_candidates, realize);
    Ok(())
}

// ---------------------------------------------------------------------------------------- K3 (contract)

/// Candidates for gemv_rows: orders are the logical lane counts; tiles the rows of W per workgroup and
/// the hardware subgroup (equal to the lanes, any narrower size the device can require, or 0: no
/// subgroup operations at all).
pub fn gemv_candidates(caps: &Caps, _k: &Key, _rows: u32, fixed: Option<&(Kernel, Vec<(u32, u32)>)>) -> Vec<Schedule> {
    let mut out = Vec::new();
    for lanes in [64u32, 32, 16] {
        let order = vec![(1, lanes)];
        if !keeps(fixed, Kernel::GemvRows, &order) { continue; }
        let mut hws: Vec<u32> = caps.subgroup_sizes().into_iter().filter(|&s| s <= lanes).rev().collect();
        hws.push(0);
        for hw in hws {
            for npw in [4u32, 2, 1, 8] {
                let wg = lanes * npw;
                if wg > caps.max_invocations.min(1024) || wg as u64 * 4 > caps.shared_bytes { continue; }
                // a required subgroup size bounds the workgroup (lavapipe: 8 x 32 = 256)
                if hw > 0 && wg > hw.saturating_mul(caps.max_wg_subgroups) { continue; }
                out.push(schedule(Kernel::GemvRows, order.clone(), vec![(0, wg), (12, hw)]));
            }
        }
    }
    out
}

/// Y[r, n] = epilogue(X[r] . W[n]) for R rows (see `forced::gemv`); the device picks lanes and tiling.
#[allow(clippy::too_many_arguments)]
pub fn gemv(b: &mut Builder, label: &str, c: GemvRowsContract, p: GemvRowsPush, x: T, w: T, y: T, bias: Option<T>, res: Option<T>, scale: Option<T>) -> Result<(), Error> {
    let ce = c.entries();
    let key = Key::new("gemv_rows", &ce, &[p.N, p.K]);
    let lab = label.to_string();
    let realize: Realize = Rc::new(move |b, s| forced::gemv(b, &lab, GemvRowsSpec::from_entries(&s.entries(&ce)), p, x, w, y, bias, res, scale));
    b.scheduled(label, key, p.R, gemv_candidates, realize);
    Ok(())
}

// ---------------------------------------------------------------------------------------- K4 (contract)

/// Candidates for norm: the reduction tree's width (an order).
pub fn norm_candidates(caps: &Caps, _k: &Key, _rows: u32, fixed: Option<&(Kernel, Vec<(u32, u32)>)>) -> Vec<Schedule> {
    widths(caps, &[256, 128, 64, 512, 32, 1024]).into_iter()
        .filter(|&w| w as u64 * 4 <= caps.shared_bytes && keeps(fixed, Kernel::Norm, &[(0, w)]))
        .map(|w| schedule(Kernel::Norm, vec![(0, w)], vec![])).collect()
}

/// Row-wise layer norm (see `forced::norm`); the device picks the reduction width.
pub fn norm(b: &mut Builder, label: &str, c: NormContract, p: NormPush, x: T, y: T, gamma: Option<T>, beta: Option<T>) -> Result<(), Error> {
    let ce = c.entries();
    let lab = label.to_string();
    let realize: Realize = Rc::new(move |b, s| forced::norm(b, &lab, NormSpec::from_entries(&s.entries(&ce)), p, x, y, gamma, beta));
    b.scheduled(label, Key::new("norm", &c.entries(), &[p.W]), p.rows, norm_candidates, realize);
    Ok(())
}

/// `norm` MODE 3 (GroupNorm per channel over each slot's own length): rows are `p.rpb` channels per
/// slot, `lens` (u32 per slot) the valid elements of each row of the slot.
#[allow(clippy::too_many_arguments)]
pub fn norm_masked(b: &mut Builder, label: &str, c: NormContract, p: NormPush, x: T, y: T, gamma: T, beta: T, lens: T) -> Result<(), Error> {
    let ce = c.entries();
    let lab = label.to_string();
    let realize: Realize = Rc::new(move |b, s| forced::norm_lens(b, &lab, NormSpec::from_entries(&s.entries(&ce)), p, x, y, Some(gamma), Some(beta), Some(lens)));
    b.scheduled(label, Key::new("norm", &c.entries(), &[p.W]), p.rows, norm_candidates, realize);
    Ok(())
}

// ------------------------------------------------------------------------------------- K5 (contract)

/// Candidates for attn_bidir: key chunk and chunked accumulation (orders), workgroup width (tile).
pub fn attn_bidir_candidates(caps: &Caps, k: &Key, _rows: u32, fixed: Option<&(Kernel, Vec<(u32, u32)>)>) -> Vec<Schedule> {
    let (c, _) = key_parts(k);
    let d = cv(&c, 1);
    let mut out = Vec::new();
    for kc in [32u32, 16, 64] {
        if 2 * (kc * d) as u64 * 4 > caps.shared_bytes { continue; }
        for ca in [false, true] {
            let order = vec![(2, kc), (6, ca as u32)];
            if !keeps(fixed, Kernel::AttnBidir, &order) { continue; }
            for wg in widths(caps, &[64, 128, 32, 256]) { out.push(schedule(Kernel::AttnBidir, order.clone(), vec![(0, wg)])); }
        }
    }
    out
}

/// Bidirectional attention (see `forced::attn_bidir`).
#[allow(clippy::too_many_arguments)]
pub fn attn_bidir(b: &mut Builder, label: &str, c: AttnBidirContract, p: AttnBidirPush, batch: u32, heads: u32, q: T, k: T, v: T, o: T, klen: Option<T>) -> Result<(), Error> {
    attn_bidir_at(b, label, c, p, batch, heads, (q, 0), (k, 0), (v, 0), (o, 0), klen)
}

/// `attn_bidir` on views (see `forced::attn_bidir_at`).
#[allow(clippy::too_many_arguments)]
pub fn attn_bidir_at(b: &mut Builder, label: &str, c: AttnBidirContract, p: AttnBidirPush, batch: u32, heads: u32, q: (T, u64), k: (T, u64), v: (T, u64), o: (T, u64), klen: Option<T>) -> Result<(), Error> {
    let ce = c.entries();
    let lab = label.to_string();
    let realize: Realize = Rc::new(move |b, s| forced::attn_bidir_at(b, &lab, AttnBidirSpec::from_entries(&s.entries(&ce)), p, batch, heads, q, k, v, o, klen));
    b.scheduled(label, Key::new("attn_bidir", &c.entries(), &[p.Tk]), p.Tq, attn_bidir_candidates, realize);
    Ok(())
}

/// Candidates for attn_relpos: thread per query, or SGQ (LPQ lanes of a required subgroup per query,
/// offered only at subgroup sizes the device can require) with or without chunked accumulation.
pub fn attn_relpos_candidates(caps: &Caps, k: &Key, _rows: u32, fixed: Option<&(Kernel, Vec<(u32, u32)>)>) -> Vec<Schedule> {
    let (c, _) = key_parts(k);
    let d = cv(&c, 1);
    let mut out = Vec::new();
    let mut push = |order: Vec<(u32, u32)>, sgq: Option<u32>| {
        if !keeps(fixed, Kernel::AttnRelpos, &order) { return; }
        for wg in widths(caps, &[64, 128, 32, 256]) {
            if let Some(sg) = sgq { if wg % sg != 0 { continue; } }
            out.push(schedule(Kernel::AttnRelpos, order.clone(), vec![(0, wg)]));
        }
    };
    for sg in caps.subgroup_sizes().into_iter().rev() {
        let mut lpqs = vec![];
        let mut lp = 4u32;
        while lp < sg { if d % lp == 0 { lpqs.push(lp); } lp *= 2; }
        if d % sg == 0 { lpqs.push(0); }
        for lpq in lpqs {
            for kc in [32u32, 16, 64] {
                for ca in [true, false] { push(vec![(2, kc), (5, 1), (7, ca as u32), (8, sg), (9, lpq)], Some(sg)); }
            }
        }
    }
    let sg = if caps.can_require(64) { 64 } else { caps.sg_default };
    for kc in [32u32, 16, 64] { push(vec![(2, kc), (5, 0), (7, 0), (8, sg), (9, 0)], None); }
    out
}

/// Relative-position attention (see `forced::attn_relpos`).
#[allow(clippy::too_many_arguments)]
pub fn attn_relpos(b: &mut Builder, label: &str, c: AttnRelposContract, p: AttnRelposPush, batch: u32, heads: u32, npos: u32, q: T, k: T, v: T, pe: T, o: T, u: T, vb: T, klen: Option<T>) -> Result<(), Error> {
    let ce = c.entries();
    let lab = label.to_string();
    let realize: Realize = Rc::new(move |b, s| forced::attn_relpos(b, &lab, AttnRelposSpec::from_entries(&s.entries(&ce)), p, batch, heads, npos, q, k, v, pe, o, u, vb, klen));
    b.scheduled(label, Key::new("attn_relpos", &c.entries(), &[p.T, p.WIN]), p.T, attn_relpos_candidates, realize);
    Ok(())
}

/// Candidates for attn_cached and attn_cross: the key chunk (an order: the chunks' partial results
/// merge in order) such that MAXCH chunks cover the keys, and the workgroup width.
pub fn attn_split_candidates(caps: &Caps, k: &Key, _rows: u32, fixed: Option<&(Kernel, Vec<(u32, u32)>)>) -> Vec<Schedule> {
    let kernel = if k.family() == "attn_cached" { Kernel::AttnCached } else { Kernel::AttnCross };
    let (c, d) = key_parts(k);
    let (dd, maxch, keys) = (cv(&c, 1), cv(&c, 3), dim(&d, 0));
    let mut out = Vec::new();
    if (maxch as u64) * (dd as u64 + 2) * 4 > caps.shared_bytes { return out; }
    for ch in [32u32, 16, 64] {
        if maxch * ch < keys || !keeps(fixed, kernel, &[(2, ch)]) { continue; }
        for wg in widths(caps, &[64, 128, 32, 256]) { out.push(schedule(kernel, vec![(2, ch)], vec![(0, wg)])); }
    }
    out
}

/// Decoder self-attention over a cache (see `forced::attn_cached`).
#[allow(clippy::too_many_arguments)]
pub fn attn_cached(b: &mut Builder, label: &str, c: AttnCachedContract, p: AttnCachedPush, rows: u32, slots: u32, q: T, kc: T, vc: T, o: T, rowlen: T, ind: T) -> Result<(), Error> {
    let ce = c.entries();
    let lab = label.to_string();
    let realize: Realize = Rc::new(move |b, s| forced::attn_cached(b, &lab, AttnCachedSpec::from_entries(&s.entries(&ce)), p, rows, slots, q, kc, vc, o, rowlen, ind));
    b.scheduled(label, Key::new("attn_cached", &c.entries(), &[p.CTX, p.H]), rows, attn_split_candidates, realize);
    Ok(())
}

/// Cross-attention against per-window encoder K/V (see `forced::attn_cross`).
#[allow(clippy::too_many_arguments)]
pub fn attn_cross(b: &mut Builder, label: &str, c: AttnCrossContract, p: AttnCrossPush, rows: u32, windows: u32, q: T, kc: T, vc: T, o: T, win: T) -> Result<(), Error> {
    let ce = c.entries();
    let lab = label.to_string();
    let realize: Realize = Rc::new(move |b, s| forced::attn_cross(b, &lab, AttnCrossSpec::from_entries(&s.entries(&ce)), p, rows, windows, q, kc, vc, o, win));
    b.scheduled(label, Key::new("attn_cross", &c.entries(), &[p.Tk, p.H]), rows, attn_split_candidates, realize);
    Ok(())
}

// ------------------------------------------------------------------------------------ K17 (contract)

/// Candidates for lstm_seq: sequences per workgroup (a tile) inside shared memory.
pub fn lstm_seq_candidates(caps: &Caps, k: &Key, _rows: u32, fixed: Option<&(Kernel, Vec<(u32, u32)>)>) -> Vec<Schedule> {
    let (c, _) = key_parts(k);
    let (h, wg) = (cv(&c, 0) as u64, cv(&c, 1));
    if wg > caps.max_invocations || !keeps(fixed, Kernel::LstmSeq, &[]) { return vec![]; }
    [8u32, 4, 16, 12].into_iter().filter(|&s| (s as u64 * h * 5) * 4 <= caps.shared_bytes)
        .map(|s| schedule(Kernel::LstmSeq, vec![], vec![(2, s)])).collect()
}

/// A bidirectional LSTM layer's recurrence (see `forced::lstm_seq`).
#[allow(clippy::too_many_arguments)]
pub fn lstm_seq(b: &mut Builder, label: &str, c: LstmSeqContract, p: LstmSeqPush, z: T, whh: T, h: T, cs: T, out: T) -> Result<(), Error> {
    let ce = c.entries();
    let lab = label.to_string();
    let realize: Realize = Rc::new(move |b, s| forced::lstm_seq(b, &lab, LstmSeqSpec::from_entries(&s.entries(&ce)), p, z, whh, h, cs, out));
    b.scheduled(label, Key::new("lstm_seq", &c.entries(), &[p.T]), p.B, lstm_seq_candidates, realize);
    Ok(())
}

// --------------------------------------------------------------------------- K15, K18, K19 (contract)

/// Shared memory of a K15 tile (kernels/gemm_i8.comp).
fn i8_shared_bytes(bm: u64, bn: u64, ks: u64, direct: bool) -> u64 { (bm + bn) * (ks * 16 + 8) * 2 + if direct { 4 } else { bm * bn * 4 } }

/// Candidates for gemm_i8 (K15): no order (each output is the sequence of 16x16x16 MMAs over its k tiles
/// in order, whatever the tile); tiles are the K1 blocked tiles, K steps per stage and, when the rows
/// and columns fill whole blocks and C is f32, the direct store. Needs the K1 matrix shape.
pub fn gemm_i8_candidates(caps: &Caps, k: &Key, rows: u32, fixed: Option<&(Kernel, Vec<(u32, u32)>)>) -> Vec<Schedule> {
    let (c, d) = key_parts(k);
    let (out_f32, n) = (cv(&c, 7) == 1, dim(&d, 0));
    let mut out = Vec::new();
    if !caps.has_k1() || !keeps(fixed, Kernel::GemmI8, &[]) { return out; }
    for sg in k1_sgs(caps) {
        for (sgm, sgn) in [(4u32, 2u32), (1, 2), (2, 2), (2, 4), (4, 4), (1, 4), (2, 1), (4, 1), (1, 1)] {
            let wg = sg * sgm * sgn;
            if wg > caps.max_invocations { continue; }
            for (wm, wn) in [(2u32, 2u32), (2, 4), (4, 4), (4, 2), (1, 2), (2, 1), (1, 1)] {
                for ks in [4u32, 2, 1] {
                    let (bm, bn) = (sgm * wm * 16, sgn * wn * 16);
                    let directs: &[bool] = if out_f32 && rows % bm == 0 && n % bn == 0 { &[true, false] } else { &[false] };
                    for &dc in directs {
                        if i8_shared_bytes(bm as u64, bn as u64, ks as u64, dc) > caps.shared_bytes.min(SHARED_MAX) { continue; }
                        out.push(schedule(Kernel::GemmI8, vec![], vec![(0, wg), (1, sg), (2, wm), (3, wn), (4, sgm), (5, sgn), (6, ks), (9, dc as u32)]));
                    }
                }
            }
        }
    }
    out
}

/// C = (A . Wq^T) * scale (+ R) on int8 rows (see `forced::gemm_i8`); the device picks the tile.
#[allow(clippy::too_many_arguments)]
pub fn gemm_i8(b: &mut Builder, label: &str, c: GemmI8Contract, p: GemmI8Push, a: T, w: T, scale: T, cc: T, res: Option<T>) -> Result<(), Error> {
    let ce = c.entries();
    let lab = label.to_string();
    let realize: Realize = Rc::new(move |b, s| forced::gemm_i8(b, &lab, GemmI8Spec::from_entries(&s.entries(&ce)), p, a, w, scale, cc, res));
    b.scheduled(label, Key::new("gemm_i8", &c.entries(), &[p.N, p.K]), p.M, gemm_i8_candidates, realize);
    Ok(())
}

/// Shared memory of K18 with G query heads per KV head (kernels/attn_flash.comp).
/// K18's shared memory at G heads of D: sK + sV, then per head sS, sQ, sO, sP and m / l / corr, and sN.
fn flash_shared_bytes(g: u64, d: u64) -> u64 { 2 * 32 * (d + 8) * 2 + g * 16 * (36 * 4 + (d + 8) * 2 + d * 4 + 40 * 2 + 3 * 4) + 16 * 4 }

/// Candidates for attn_flash (K18): one subgroup of 32 per query head (its lanes map to 16 rows x two
/// 16-key halves), so the only schedule is a workgroup of 32 * G at a required subgroup of 32, offered
/// when the device has the K1 matrix shape at that size and the shared memory.
pub fn attn_flash_candidates(caps: &Caps, k: &Key, _rows: u32, fixed: Option<&(Kernel, Vec<(u32, u32)>)>) -> Vec<Schedule> {
    let (c, _) = key_parts(k);
    let (g, d) = (cv(&c, 2), cv(&c, 4).max(64));
    if !caps.has_k1() || !k1_sgs(caps).contains(&32) || 32 * g > caps.max_invocations || flash_shared_bytes(g as u64, d as u64) > caps.shared_bytes || !keeps(fixed, Kernel::AttnFlash, &[]) { return vec![]; }
    vec![schedule(Kernel::AttnFlash, vec![], vec![(0, 32 * g), (1, 32)])]
}

/// Causal GQA attention of a prefill chunk on the matrix units (see `forced::attn_flash`).
#[allow(clippy::too_many_arguments)]
pub fn attn_flash(b: &mut Builder, label: &str, c: AttnFlashContract, p: AttnFlashPush, heads: u32, q: T, kc: T, vc: T, o: T, rowlen: T) -> Result<(), Error> {
    let ce = c.entries();
    let lab = label.to_string();
    let realize: Realize = Rc::new(move |b, s| forced::attn_flash(b, &lab, AttnFlashSpec::from_entries(&s.entries(&ce)), p, heads, q, kc, vc, o, rowlen));
    b.scheduled(label, Key::new("attn_flash", &c.entries(), &[p.CTX, p.HKV]), p.R, attn_flash_candidates, realize);
    Ok(())
}

/// Candidates for attn_gqa (K19): the key chunk (an order: it splits each row's softmax) within MAXCH,
/// and the workgroup width (a tile), as for attn_cached.
pub fn attn_gqa_candidates(caps: &Caps, k: &Key, _rows: u32, fixed: Option<&(Kernel, Vec<(u32, u32)>)>) -> Vec<Schedule> {
    let (c, d) = key_parts(k);
    let (dd, maxch, ctx) = (cv(&c, 1), cv(&c, 3), dim(&d, 0));
    let mut out = Vec::new();
    if (maxch as u64) * (dd as u64 + 2) * 4 > caps.shared_bytes { return out; }
    for ch in [32u32, 16, 64] {
        if maxch * ch < ctx || !keeps(fixed, Kernel::AttnGqa, &[(2, ch)]) { continue; }
        for wg in widths(caps, &[64, 128, 32, 256]) { out.push(schedule(Kernel::AttnGqa, vec![(2, ch)], vec![(0, wg)])); }
    }
    out
}

/// Causal GQA attention of decoder rows over one sequence's cache (see `forced::attn_gqa`).
#[allow(clippy::too_many_arguments)]
pub fn attn_gqa(b: &mut Builder, label: &str, c: AttnGqaContract, p: AttnGqaPush, rows: u32, heads: u32, q: T, kc: T, vc: T, o: T, rowlen: T) -> Result<(), Error> {
    attn_gqa_slotted(b, label, c, p, rows, heads, q, kc, vc, o, rowlen, None)
}

/// `attn_gqa` over a multi-sequence cache (see `forced::attn_gqa_slotted`); c.SLOTTED iff `kbase`.
#[allow(clippy::too_many_arguments)]
pub fn attn_gqa_slotted(b: &mut Builder, label: &str, c: AttnGqaContract, p: AttnGqaPush, rows: u32, heads: u32, q: T, kc: T, vc: T, o: T, rowlen: T, kbase: Option<T>) -> Result<(), Error> {
    let ce = c.entries();
    let lab = label.to_string();
    let realize: Realize = Rc::new(move |b, s| forced::attn_gqa_slotted(b, &lab, AttnGqaSpec::from_entries(&s.entries(&ce)), p, rows, heads, q, kc, vc, o, rowlen, kbase));
    b.scheduled(label, Key::new("attn_gqa", &c.entries(), &[p.CTX, p.HKV]), rows, attn_gqa_candidates, realize);
    Ok(())
}

// --------------------------------------------------------------------- kernels without device choices

#[allow(clippy::too_many_arguments)]
pub fn conv1d(b: &mut Builder, label: &str, c: Conv1dContract, p: Conv1dPush, x: T, w: Option<T>, o: T, bias: Option<T>, res: Option<T>) -> Result<(), Error> {
    forced::conv1d(b, label, Conv1dSpec::from_entries(&c.entries()), p, x, w, o, bias, res)
}
#[allow(clippy::too_many_arguments)]
pub fn conv1d_at(b: &mut Builder, label: &str, c: Conv1dContract, p: Conv1dPush, x: T, xoff: u64, w: Option<T>, o: T, bias: Option<T>, res: Option<T>) -> Result<(), Error> {
    forced::conv1d_at(b, label, Conv1dSpec::from_entries(&c.entries()), p, x, xoff, w, o, bias, res)
}
#[allow(clippy::too_many_arguments)]
pub fn conv2d(b: &mut Builder, label: &str, c: Conv2dContract, p: Conv2dPush, x: T, w: Option<T>, o: T, bias: Option<T>, res: Option<T>) -> Result<(), Error> {
    forced::conv2d(b, label, Conv2dSpec::from_entries(&c.entries()), p, x, w, o, bias, res)
}
pub fn conv2d_im2col_nhwc(b: &mut Builder, label: &str, p: Conv2dPush, x: T, o: T, len: T) -> Result<(), Error> { forced::conv2d_im2col_nhwc(b, label, p, x, o, len) }
#[allow(clippy::too_many_arguments)]
pub fn conv2d_split(b: &mut Builder, label: &str, c: Conv2dContract, p: Conv2dPush, x: T, w: T, o: T, bias: T) -> Result<(), Error> {
    forced::conv2d_split(b, label, Conv2dSpec::from_entries(&c.entries()), p, x, w, o, bias)
}
pub fn features(b: &mut Builder, label: &str, c: FeaturesContract, p: FeaturesPush, x: T, aux: Option<T>, o: T) -> Result<(), Error> {
    forced::features(b, label, FeaturesSpec::from_entries(&c.entries()), p, x, aux, o)
}
#[allow(clippy::too_many_arguments)]
pub fn vocab(b: &mut Builder, label: &str, c: VocabContract, p: VocabPush, rows: u32, logits: T, sup: T, rowp: T, ids: T, lp: T, full: Option<T>, stat: T) -> Result<(), Error> {
    forced::vocab(b, label, VocabSpec::from_entries(&c.entries()), p, rows, logits, sup, rowp, ids, lp, full, stat)
}
#[allow(clippy::too_many_arguments)]
pub fn gather(b: &mut Builder, label: &str, c: GatherContract, p: GatherPush, src: T, dst: T, ia: T, ib: Option<T>, ic: Option<T>, pos: Option<T>, src_rows: u64, slots: u64) -> Result<(), Error> {
    forced::gather(b, label, GatherSpec::from_entries(&c.entries()), p, src, dst, ia, ib, ic, pos, src_rows, slots)
}
pub fn lstm_cell(b: &mut Builder, label: &str, c: LstmCellContract, p: LstmCellPush, z: T, cs: T, h: T, cn: T) -> Result<(), Error> {
    forced::lstm_cell(b, label, LstmCellSpec::from_entries(&c.entries()), p, z, cs, h, cn)
}
pub fn pool(b: &mut Builder, label: &str, c: PoolContract, p: PoolPush, x: T, o: T, len: Option<T>) -> Result<(), Error> {
    forced::pool(b, label, PoolSpec::from_entries(&c.entries()), p, x, o, len)
}
#[allow(clippy::too_many_arguments)]
pub fn eltwise_at(b: &mut Builder, label: &str, c: EltwiseContract, p: EltwisePush, a: T, aoff: u64, o: T, ooff: u64) -> Result<(), Error> {
    forced::eltwise_at(b, label, EltwiseSpec::from_entries(&c.entries()), p, a, aoff, o, ooff)
}
pub fn eltwise(b: &mut Builder, label: &str, c: EltwiseContract, p: EltwisePush, a: T, bb: Option<T>, o: T) -> Result<(), Error> {
    forced::eltwise(b, label, EltwiseSpec::from_entries(&c.entries()), p, a, bb, o)
}
#[allow(clippy::too_many_arguments)]
pub fn tdt(b: &mut Builder, label: &str, c: TdtContract, p: TdtPush, state: T, a: T, bv: Option<T>, o: Option<T>, emit: Option<T>, ids: Option<T>, teach: Option<T>) -> Result<(), Error> {
    forced::tdt(b, label, TdtSpec::from_entries(&c.entries()), p, state, a, bv, o, emit, ids, teach)
}
#[allow(clippy::too_many_arguments)]
pub fn probe(b: &mut Builder, label: &str, c: ProbeContract, n4: u32, groups: u32, src: Option<T>, dst: T, value: u32) -> Result<(), Error> {
    forced::probe(b, label, ProbeSpec::from_entries(&c.entries()), n4, groups, src, dst, value)
}
#[allow(clippy::too_many_arguments)]
pub fn sincnet(b: &mut Builder, label: &str, c: SincnetContract, p: SincnetPush, x: T, o: T, stats: Option<T>, g: Option<T>, bt: Option<T>) -> Result<(), Error> {
    forced::sincnet(b, label, SincnetSpec::from_entries(&c.entries()), p, x, o, stats, g, bt)
}

/// Kernels whose constructors above run at once, from their contract: they have no device choice.
pub const PLAIN: &[Kernel] = &[Kernel::Conv1d, Kernel::Conv2d, Kernel::Features, Kernel::Vocab, Kernel::Gather, Kernel::LstmCell, Kernel::Pool, Kernel::Eltwise, Kernel::Tdt, Kernel::Probe, Kernel::Sincnet, Kernel::LmGlue];

/// Spec-level constructors: the realizations schedules run through. Tuner, T0 and bench only.
pub mod forced {
use super::*;

fn e(f32: bool) -> u64 { if f32 { 4 } else { 2 } }

fn need(b: &Builder, label: &str, t: T, bytes: u64) -> Result<(), Error> {
    if b.bytes(t) < bytes { return Err(Error::Plan(format!("{label}: tensor {} holds {} bytes, kernel touches {}", b.name(t), b.bytes(t), bytes))); }
    Ok(())
}

/// Grid for kernels that flatten (x, y) with 256-wide workgroups: gid = x + y * nx * 256.
pub fn grid1d(n: u64) -> [u32; 3] {
    let g = n.div_ceil(256).max(1);
    let x = g.min(65535);
    [x as u32, g.div_ceil(x) as u32, 1]
}

/// Furthest element + 1 of a strided 2-D/3-D addressing (all strides in elements).
fn extent(dims_strides: &[(u64, u64)], inner: u64) -> u64 {
    dims_strides.iter().map(|(n, s)| n.saturating_sub(1) * s).sum::<u64>() + inner
}

// ---------------------------------------------------------------------------------------------- K1/K2

/// maxComputeSharedMemorySize of the 860M under RADV (MEASURED, vulkaninfo: 65536). A pipeline over it
/// crashes RADV's compiler (SIGFPE in libvulkan_radeon, seen with K1 4x4 tiles x 4 parts) rather than
/// failing cleanly, so the manifest refuses it first.
pub const SHARED_MAX: u64 = 65536;

pub fn blk_shared_bytes(s: &GemmWmmaBlkSpec) -> u64 {
    let (bm, bn) = (s.SGM as u64 * s.WM as u64 * 16, s.SGN as u64 * s.WN as u64 * 16);
    let kp = s.KSTEPS as u64 * 16 + 8;
    (bm + bn) * kp * 2 + if s.DIRECT_C { 4 } else { bm * bn * 4 } + if s.A_SPLIT { bm * kp * 2 } else { 2 } + if s.B_SPLIT { bn * kp * 2 } else { 2 }
}

pub fn wmma_shared_bytes(s: &GemmWmmaSpec) -> u64 {
    let (bm, bn, p) = (s.WM as u64 * 16, s.WN as u64 * 16, s.PARTS as u64);
    p * bm * 16 * 2 + p * bn * 16 * 2 + p * bm * bn * 4
}

/// Which GEMM kernel and tile.
#[derive(Clone, Copy, Debug)]
pub enum GemmKernel { Wmma(GemmWmmaSpec), WmmaBlk(GemmWmmaBlkSpec), Fma(GemmFmaSpec) }

/// C[z] = epilogue(alpha * A[z] B[z]^T + bias, res), A M x K (lda), B N x K (ldb) or tiled, C M x N.
/// Large problems are split along M into several dispatches (bits of a row unchanged).
#[allow(clippy::too_many_arguments)]
pub fn gemm(b: &mut Builder, label: &str, k: GemmKernel, p: GemmFmaPush, batch: u32, a: T, w: T, c: T, bias: Option<T>, res: Option<T>) -> Result<(), Error> {
    gemm_at(b, label, k, p, batch, a, w, c, bias, res, Offs::default())
}

/// Byte offsets of each operand inside its tensor (a view: a group of a grouped conv, one of several
/// heads' projections sharing a buffer). Every range check below includes the offset.
#[derive(Clone, Copy, Debug, Default)]
pub struct Offs { pub a: u64, pub w: u64, pub c: u64, pub bias: u64, pub res: u64 }

/// `gemm` on views: operand X starts `off.X` bytes into its tensor.
#[allow(clippy::too_many_arguments)]
pub fn gemm_at(b: &mut Builder, label: &str, k: GemmKernel, p: GemmFmaPush, batch: u32, a: T, w: T, c: T, bias: Option<T>, res: Option<T>, off: Offs) -> Result<(), Error> {
    gemm_split(b, label, k, p, batch, a, w, None, c, bias, res, off)
}

/// `gemm_at` with the weights' low halves (`wlo`, same layout and offset as `w`) for the K1 B_SPLIT
/// variant: required exactly when the spec has B_SPLIT.
#[allow(clippy::too_many_arguments)]
pub fn gemm_split(b: &mut Builder, label: &str, k: GemmKernel, p: GemmFmaPush, batch: u32, a: T, w: T, wlo: Option<T>, c: T, bias: Option<T>, res: Option<T>, off: Offs) -> Result<(), Error> {
    gemm_impl(b, label, k, p, batch, a, w, wlo, c, bias, res, off, None)
}

/// Implicit-GEMM conv geometry for K1 `A_CONV` (channels-last input map, square kernel, valid heights
/// from `len` at shift `lsh`).
#[derive(Clone, Copy, Debug)]
pub struct ConvA { pub bsz: u32, pub h: u32, pub w: u32, pub cin: u32, pub ho: u32, pub wo: u32, pub k: u32, pub s: u32, pub pad: u32, pub lsh: u32, pub len: T }

/// C = epilogue(conv(x) as rows of output pixels, against W [N, K = k * k * Cin]) with K1 A_CONV: no
/// im2col buffer. M must be bsz * ho * wo.
#[allow(clippy::too_many_arguments)]
pub fn gemm_conv(b: &mut Builder, label: &str, k: GemmKernel, p: GemmFmaPush, conv: ConvA, x: T, w: T, c: T, bias: Option<T>, res: Option<T>) -> Result<(), Error> {
    match k {
        GemmKernel::WmmaBlk(s) if s.A_CONV => {}
        _ => return Err(Error::Plan(format!("{label}: gemm_conv needs K1 blocked with A_CONV"))),
    }
    if conv.cin % 8 != 0 || p.K != conv.k * conv.k * conv.cin || p.M != conv.bsz * conv.ho * conv.wo || conv.lsh >= 31 {
        return Err(Error::Plan(format!("{label}: A_CONV geometry {conv:?} vs M {} K {}", p.M, p.K)));
    }
    need(b, label, x, (conv.bsz * conv.h * conv.w * conv.cin) as u64 * 2)?;
    need(b, label, conv.len, conv.bsz as u64 * 4)?;
    gemm_impl(b, label, k, p, 1, x, w, None, c, bias, res, Offs::default(), Some(conv))
}

#[allow(clippy::too_many_arguments)]
fn gemm_impl(b: &mut Builder, label: &str, k: GemmKernel, p: GemmFmaPush, batch: u32, a: T, w: T, wlo: Option<T>, c: T, bias: Option<T>, res: Option<T>, off: Offs, conv: Option<ConvA>) -> Result<(), Error> {
    let rt = b.rates;
    if let GemmKernel::WmmaBlk(s) = k {
        if s.A_CONV != conv.is_some() { return Err(Error::Plan(format!("{label}: A_CONV goes through gemm_conv"))); }
        if s.A_CONV && s.A_SPLIT { return Err(Error::Plan(format!("{label}: A_CONV stages f16 A; A_SPLIT does not apply"))); }
        if s.EPI8 && s.DIRECT_C { return Err(Error::Plan(format!("{label}: EPI8 is the f16-C epilogue; DIRECT_C is f32"))); }
    }
    let bsplit = matches!(k, GemmKernel::WmmaBlk(s) if s.B_SPLIT);
    if let GemmKernel::WmmaBlk(s) = k {
        if s.DIRECT_C {
            let (bm, bn) = (s.SGM * s.WM * 16, s.SGN * s.WN * 16);
            if !s.OUT_F32 || p.M % bm != 0 || p.N % bn != 0 { return Err(Error::Plan(format!("{label}: DIRECT_C needs f32 output and full {bm}x{bn} tiles (M {}, N {})", p.M, p.N))); }
        }
    }
    if bsplit != wlo.is_some() { return Err(Error::Plan(format!("{label}: weight low halves given iff B_SPLIT"))); }
    let (bm, bn, a32, b32, out32, res32, has_bias, has_res, tiled) = match k {
        GemmKernel::Wmma(s) => (s.WM * 16, s.WN * 16, false, false, s.OUT_F32, s.RES_F32, s.HAS_BIAS, s.HAS_RES, s.B_TILED),
        GemmKernel::WmmaBlk(s) => (s.SGM * s.WM * 16, s.SGN * s.WN * 16, s.A_SPLIT, false, s.OUT_F32, s.RES_F32, s.HAS_BIAS, s.HAS_RES, false),
        GemmKernel::Fma(s) => (s.TM * 16, s.TN * 16, s.A_F32, s.B_F32, s.OUT_F32, s.RES_F32, s.HAS_BIAS, s.HAS_RES, false),
    };
    if let GemmKernel::WmmaBlk(s) = k {
        if s.WG_X != s.SG * s.SGM * s.SGN { return Err(Error::Plan(format!("{label}: WG_X must be SG * SGM * SGN"))); }
        if s.EPI8 && (s.OUT_F32 || s.RES_F32 || p.N % 8 != 0 || p.ldc % 8 != 0 || (s.HAS_RES && p.ldr % 8 != 0) || p.sc % 8 != 0 || p.sr % 8 != 0) {
            return Err(Error::Plan(format!("{label}: EPI8 needs f16 C/residual and N, ldc, ldr, strides multiples of 8")));
        }
        let shared = blk_shared_bytes(&s);
        if shared > SHARED_MAX { return Err(Error::Plan(format!("{label}: blocked K1 needs {shared} bytes of shared memory (> {SHARED_MAX})"))); }
    }
    if let GemmKernel::Wmma(s) = k {
        if s.WG_X != s.SG * s.PARTS { return Err(Error::Plan(format!("{label}: WG_X must be SG * PARTS"))); }
        let shared = wmma_shared_bytes(&s);
        if shared > SHARED_MAX { return Err(Error::Plan(format!("{label}: K1 tile {}x{} x {} parts needs {shared} bytes of shared memory (> {SHARED_MAX})", s.WM, s.WN, s.PARTS))); }
    }
    if has_bias != bias.is_some() || has_res != res.is_some() { return Err(Error::Plan(format!("{label}: bias/res bindings disagree with spec"))); }
    if p.M == 0 || p.N == 0 || p.K == 0 { return Err(Error::Plan(format!("{label}: empty GEMM"))); }
    let (m, n, kk, z) = (p.M as u64, p.N as u64, p.K as u64, batch as u64);
    if conv.is_none() { need(b, label, a, off.a + (extent(&[(z, p.sa as u64), (m, p.lda as u64)], kk)) * e(a32))?; }
    if tiled {
        let (nt, kt) = (n.div_ceil(16), kk.div_ceil(16));
        need(b, label, w, off.w + ((z - 1) * p.sb as u64 + nt * kt * 256) * 2)?;
    } else {
        need(b, label, w, off.w + extent(&[(z, p.sb as u64), (n, p.ldb as u64)], kk) * e(b32))?;
        if let Some(wl) = wlo { need(b, label, wl, off.w + extent(&[(z, p.sb as u64), (n, p.ldb as u64)], kk) * 2)?; }
    }
    need(b, label, c, off.c + extent(&[(z, p.sc as u64), (m, p.ldc as u64)], n) * e(out32))?;
    if let Some(bi) = bias { need(b, label, bi, off.bias + n * 4)?; }
    if let Some(r) = res { need(b, label, r, off.res + extent(&[(z, p.sr as u64), (m, p.ldr as u64)], n) * e(res32))?; }
    let mmas = match k { GemmKernel::WmmaBlk(s) => 1.0 + s.A_SPLIT as u8 as f64 + s.B_SPLIT as u8 as f64, _ => 1.0 };
    // the matrix units run whole k stages: K pads up to the stage width (K = 10 costs a 32-wide stage)
    let kpad = match k { GemmKernel::WmmaBlk(s) => kk.div_ceil(16 * s.KSTEPS as u64) * 16 * s.KSTEPS as u64, GemmKernel::Wmma(_) => kk.div_ceil(16) * 16, _ => kk };
    let flops = |rows: u64, cols: u64| mmas * 2.0 * (rows * cols * kpad * z) as f64;
    let bytes = |rows: u64, cols: u64| ((rows * kk * e(a32) + cols * kk * e(b32) + rows * cols * e(out32)) * z) as f64;
    // rows, then columns, per dispatch: multiples of the tile, so the estimate stays under half the cap.
    // A row's (and a column's) bits do not depend on which dispatch computed it.
    let cap = crate::plan::OP_EST_CAP_MS * 0.5e-3;
    let blocked = matches!(k, GemmKernel::WmmaBlk(_));
    let est_gemm = |f: f64, by: f64| if blocked { f / rt.blk_flops + by / rt.bytes_per_s } else { rt.est_gemm(f, by) };
    let (bm, bn) = (bm as u64, bn as u64);
    let mut rows = m.div_ceil(bm) * bm;
    let mut cols = n.div_ceil(bn) * bn;
    // every part binds where the device can: a row step moves A, C and the residual, a column step B,
    // C, the bias and the residual (tiled B moves in 16-column tiles of 512-byte multiples). Rows are
    // aligned before the columns are chosen, so the columns absorb what the alignment added.
    while rows > bm && est_gemm(flops(rows, cols), bytes(rows, cols)) > cap { rows = (rows / 2).div_ceil(bm) * bm; }
    rows = b.aligned_chunk(rows, m, bm, &[if conv.is_some() { 0 } else { p.lda as u64 * e(a32) }, p.ldc as u64 * e(out32), if has_res { p.ldr as u64 * e(res32) } else { 0 }]);
    while cols > bn && est_gemm(flops(rows, cols), bytes(rows, cols)) > cap { cols = (cols / 2).div_ceil(bn) * bn; }
    cols = b.aligned_chunk(cols, n, bn, &[if tiled { 0 } else { p.ldb as u64 * e(b32) }, e(out32), if has_bias { 4 } else { 0 }, if has_res { e(res32) } else { 0 }]);
    if tiled && cols < n && cols % 16 != 0 { return Err(Error::Plan(format!("{label}: tiled B splits on 16-column tiles"))); }
    if z > 1 && (rows < m || cols < n) { return Err(Error::Plan(format!("{label}: batched GEMM too large for one dispatch; split the batch"))); }
    let split = rows < m || cols < n;
    let mut part = 0;
    let mut r0 = 0u64;
    while r0 < m {
        let mr = rows.min(m - r0);
        let mut c0 = 0u64;
        while c0 < n {
            let nc = cols.min(n - c0);
            let mut pp = p;
            pp.M = mr as u32;
            pp.N = nc as u32;
            let aoff = if conv.is_some() { 0 } else { r0 * p.lda as u64 * e(a32) };
            let woff = if tiled { (c0 / 16) * kk.div_ceil(16) * 256 * 2 } else { c0 * p.ldb as u64 * e(b32) };
            let coff = (r0 * p.ldc as u64 + c0) * e(out32);
            let roff = (r0 * p.ldr as u64 + c0) * e(res32);
            let mut binds = vec![Bind::r(0, a).at(off.a + aoff, 0), Bind::r(1, w).at(off.w + woff, 0), Bind::w(2, c).at(off.c + coff, 0)];
            if let Some(bi) = bias { binds.push(Bind::r(3, bi).at(off.bias + c0 * 4, 0)); }
            if let Some(wl) = wlo { binds.push(Bind::r(5, wl).at(off.w + woff, 0)); }
            if let Some(r) = res { binds.push(Bind::r(4, r).at(off.res + roff, 0)); }
            if let Some(cv) = conv { binds.push(Bind::r(6, cv.len)); }
            let groups = [mr.div_ceil(bm) as u32, nc.div_ceil(bn) as u32, batch];
            let lab = if split { format!("{label}#{part}") } else { label.to_string() };
            let t = est_gemm(flops(mr, nc), bytes(mr, nc));
            match k {
                GemmKernel::Wmma(s) => {
                    let wp = GemmWmmaPush { M: pp.M, N: pp.N, K: pp.K, lda: pp.lda, ldb: pp.ldb, ldc: pp.ldc, ldr: pp.ldr, sa: pp.sa, sb: pp.sb, sc: pp.sc, sr: pp.sr, alpha: pp.alpha };
                    b.op(&lab, &s, &wp, groups, &binds, t)?;
                }
                GemmKernel::WmmaBlk(s) => {
                    let mut wp = GemmWmmaBlkPush { M: pp.M, N: pp.N, K: pp.K, lda: pp.lda, ldb: pp.ldb, ldc: pp.ldc, ldr: pp.ldr, sa: pp.sa, sb: pp.sb, sc: pp.sc, sr: pp.sr, alpha: pp.alpha, ..Default::default() };
                    if let Some(cv) = conv {
                        wp.arow0 = r0 as u32;
                        (wp.cH, wp.cW, wp.cCin, wp.cHo, wp.cWo, wp.cK, wp.cS, wp.cP, wp.lsh) = (cv.h, cv.w, cv.cin, cv.ho, cv.wo, cv.k, cv.s, cv.pad, cv.lsh);
                    }
                    b.op(&lab, &s, &wp, groups, &binds, t)?;
                }
                GemmKernel::Fma(s) => b.op(&lab, &s, &pp, groups, &binds, t)?,
            }
            c0 += nc;
            part += 1;
        }
        r0 += mr;
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------------ K3

/// Y[r, n] = epilogue(X[r] . W[n]) for R rows. W row-major N x K f16 (K % 8 == 0 uses 16-byte loads),
/// or int8 (K % 16 == 0) with per-row f32 scales.
#[allow(clippy::too_many_arguments)]
pub fn gemv(b: &mut Builder, label: &str, s: GemvRowsSpec, p: GemvRowsPush, x: T, w: T, y: T, bias: Option<T>, res: Option<T>, scale: Option<T>) -> Result<(), Error> {
    let rt = b.rates;
    if s.WG_X % s.SG != 0 { return Err(Error::Plan(format!("{label}: WG_X must be a multiple of SG"))); }
    if !s.SG.is_power_of_two() || !(s.HW == 0 || (s.HW.is_power_of_two() && s.HW <= s.SG)) { return Err(Error::Plan(format!("{label}: lanes SG {} and hardware subgroup HW {} (0, or a power of two up to SG)", s.SG, s.HW))); }
    if p.R == 0 || p.R > s.RMAX { return Err(Error::Plan(format!("{label}: R {} outside 1..=RMAX {}", p.R, s.RMAX))); }
    if s.W_F32 && (s.W_I8 || p.K % 4 != 0) { return Err(Error::Plan(format!("{label}: f32 weights need K % 4 == 0 (and not int8)"))); }
    if s.W_I8 && (p.K % 16 != 0 || scale.is_none()) { return Err(Error::Plan(format!("{label}: int8 weights need K % 16 == 0 and scales"))); }
    if s.HAS_BIAS != bias.is_some() || s.HAS_RES != res.is_some() { return Err(Error::Plan(format!("{label}: bias/res bindings disagree with spec"))); }
    let (r, n, k) = (p.R as u64, p.N as u64, p.K as u64);
    need(b, label, x, extent(&[(r, p.ldx as u64)], k) * e(s.X_F32))?;
    need(b, label, w, n * k * if s.W_I8 { 1 } else if s.W_F32 { 4 } else { 2 })?;
    need(b, label, y, extent(&[(r, p.ldy as u64)], n) * e(s.OUT_F32))?;
    if let Some(t) = bias { need(b, label, t, n * 4)?; }
    if let Some(t) = res { need(b, label, t, extent(&[(r, p.ldr as u64)], n) * e(s.RES_F32))?; }
    if let Some(t) = scale { need(b, label, t, n * 4)?; }
    let npw = (s.WG_X / s.SG) as u64;
    let wsz = if s.W_I8 { 1 } else if s.W_F32 { 4 } else { 2 };
    let t_of = |cols: u64| rt.est(2.0 * (r * cols * k) as f64, (cols * k * wsz) as f64);
    // split along N (output columns) so each dispatch stays under half the pre-flight cap; a column's
    // bits do not depend on which dispatch computed it
    let cap = crate::plan::OP_EST_CAP_MS * 0.5e-3;
    let mut cols = n.div_ceil(64) * 64;
    while cols > 64 && t_of(cols) > cap { cols = (cols / 2).div_ceil(64) * 64; }
    let (ey, er) = (e(s.OUT_F32), e(s.RES_F32));
    let cols = b.aligned_chunk(cols, n, 64, &[k * wsz, ey, if bias.is_some() { 4 } else { 0 }, if res.is_some() { er } else { 0 }, if scale.is_some() { 4 } else { 0 }]);
    let mut n0 = 0u64;
    let mut part = 0;
    while n0 < n {
        let nc = cols.min(n - n0);
        let mut pp = p;
        pp.N = nc as u32;
        let mut binds = vec![Bind::r(0, x), Bind::r(1, w).at(n0 * k * wsz, 0), Bind::w(2, y).at(n0 * ey, 0)];
        if let Some(t) = bias { binds.push(Bind::r(3, t).at(n0 * 4, 0)); }
        if let Some(t) = res { binds.push(Bind::r(4, t).at(n0 * er, 0)); }
        if let Some(t) = scale { binds.push(Bind::r(5, t).at(n0 * 4, 0)); }
        let lab = if cols < n { format!("{label}#{part}") } else { label.to_string() };
        b.op(&lab, &s, &pp, [nc.div_ceil(npw) as u32, 1, 1], &binds, t_of(nc))?;
        n0 += nc;
        part += 1;
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------------ K4

pub fn norm(b: &mut Builder, label: &str, s: NormSpec, p: NormPush, x: T, y: T, gamma: Option<T>, beta: Option<T>) -> Result<(), Error> {
    norm_lens(b, label, s, p, x, y, gamma, beta, None)
}

/// `norm` with the per-slot lengths MODE 3 reads (binding 4).
#[allow(clippy::too_many_arguments)]
pub fn norm_lens(b: &mut Builder, label: &str, s: NormSpec, mut p: NormPush, x: T, y: T, gamma: Option<T>, beta: Option<T>, lens: Option<T>) -> Result<(), Error> {
    let rt = b.rates;
    if (s.MODE == 3) != lens.is_some() || (s.MODE == 3 && p.rpb == 0) { return Err(Error::Plan(format!("{label}: MODE 3 and only it takes lens and rpb"))); }
    if !s.WG_X.is_power_of_two() { return Err(Error::Plan(format!("{label}: WG_X must be a power of two (fixed tree)"))); }
    let (rows, w) = (p.rows as u64, p.W as u64);
    need(b, label, x, extent(&[(rows, p.ldi as u64)], w) * e(s.IN_F32))?;
    need(b, label, y, extent(&[(rows, p.ldo as u64)], w) * e(s.OUT_F32))?;
    let aff = match s.MODE { 0 => w, 1 => rows, 3 => p.rpb as u64, _ => 0 };
    if aff > 0 {
        let (g, bt) = (gamma.ok_or_else(|| Error::Plan(format!("{label}: affine needs gamma")))?, beta.ok_or_else(|| Error::Plan(format!("{label}: affine needs beta")))?);
        need(b, label, g, aff * 4)?;
        need(b, label, bt, aff * 4)?;
    }
    // split along rows so each dispatch stays under half the pre-flight cap; a row's bits do not depend
    // on which dispatch normalised it
    let t_of = |r: u64| rt.est((r * w * 8) as f64, (r * w * (e(s.IN_F32) * 3 + e(s.OUT_F32))) as f64);
    let cap = crate::plan::OP_EST_CAP_MS * 0.5e-3;
    let mut chunk = rows;
    while chunk > 1 && t_of(chunk) > cap { chunk = chunk.div_ceil(2); }
    let chunk = b.aligned_chunk(chunk, rows, 1, &[p.ldi as u64 * e(s.IN_F32), p.ldo as u64 * e(s.OUT_F32), if s.MODE == 1 { 4 } else { 0 }]);
    let mut r0 = 0u64;
    let mut part = 0;
    while r0 < rows {
        let nr = chunk.min(rows - r0);
        let gx = nr.min(65535);
        p.gridx = gx as u32;
        p.rows = nr as u32;
        p.rbase = r0 as u32;
        let mut binds = vec![Bind::r(0, x).at(r0 * p.ldi as u64 * e(s.IN_F32), 0), Bind::w(1, y).at(r0 * p.ldo as u64 * e(s.OUT_F32), 0)];
        let goff = if s.MODE == 1 { r0 * 4 } else { 0 };
        if let Some(g) = gamma { binds.push(Bind::r(2, g).at(goff, 0)); }
        if let Some(bt) = beta { binds.push(Bind::r(3, bt).at(goff, 0)); }
        if let Some(l) = lens { binds.push(Bind::r(4, l)); }
        let lab = if chunk < rows { format!("{label}#{part}") } else { label.to_string() };
        b.op(&lab, &s, &p, [gx as u32, nr.div_ceil(gx) as u32, 1], &binds, t_of(nr))?;
        r0 += nr;
        part += 1;
    }
    Ok(())
}

// ----------------------------------------------------------------------------------------------- K5a

/// Bidirectional attention over B batches x H heads; klen (u32 per batch) when HAS_KLEN.
#[allow(clippy::too_many_arguments)]
pub fn attn_bidir(b: &mut Builder, label: &str, s: AttnBidirSpec, p: AttnBidirPush, batch: u32, heads: u32, q: T, k: T, v: T, o: T, klen: Option<T>) -> Result<(), Error> {
    attn_bidir_at(b, label, s, p, batch, heads, (q, 0), (k, 0), (v, 0), (o, 0), klen)
}

/// `attn_bidir` with each of q, k, v, o starting `off` elements into its tensor (q, k and v as column
/// ranges of one fused projection; the offset is a binding offset, so the kernel is unchanged).
#[allow(clippy::too_many_arguments)]
pub fn attn_bidir_at(b: &mut Builder, label: &str, s: AttnBidirSpec, p: AttnBidirPush, batch: u32, heads: u32, (q, qo): (T, u64), (k, ko): (T, u64), (v, vo): (T, u64), (o, oo): (T, u64), klen: Option<T>) -> Result<(), Error> {
    let rt = b.rates;
    if s.HAS_KLEN != klen.is_some() { return Err(Error::Plan(format!("{label}: klen binding disagrees with spec"))); }
    let (bb, h, d) = (batch as u64, heads as u64, s.D as u64);
    let (tq, tk) = (p.Tq as u64, p.Tk as u64);
    need(b, label, q, (qo + extent(&[(bb, p.q_sb as u64), (h, p.q_sh as u64), (tq, p.q_st as u64)], d)) * e(s.QKV_F32))?;
    need(b, label, k, (ko + extent(&[(bb, p.k_sb as u64), (h, p.k_sh as u64), (tk, p.k_st as u64)], d)) * e(s.QKV_F32))?;
    need(b, label, v, (vo + extent(&[(bb, p.v_sb as u64), (h, p.v_sh as u64), (tk, p.v_st as u64)], d)) * e(s.QKV_F32))?;
    need(b, label, o, (oo + extent(&[(bb, p.o_sb as u64), (h, p.o_sh as u64), (tq, p.o_st as u64)], d)) * e(s.OUT_F32))?;
    if let Some(l) = klen { need(b, label, l, bb * 4)?; }
    // Split along batch, then heads, then query rows so each dispatch stays under half the pre-flight
    // cap. A query row's result depends only on its own q row and its batch's keys (visited in the same
    // order from key 0), never on which dispatch computed it, so the split changes no bits.
    let t_of = |nb: u64, nh: u64, nq: u64| rt.est((nb * nh * nq * tk * (4 * d + 30)) as f64, (nb * nh * (nq + 2 * tk) * d * e(s.QKV_F32)) as f64);
    let cap = crate::plan::OP_EST_CAP_MS * 0.5e-3;
    // each dimension's chunk is aligned (every part binds where the device can) before the next is
    // chosen, so a coarser aligned batch chunk is absorbed by splitting heads and queries further
    let (eo, ei) = (e(s.OUT_F32), e(s.QKV_F32));
    let (mut nb, mut nh, mut nq) = (bb, h, tq);
    while nb > 1 && t_of(nb, nh, nq) > cap { nb = nb.div_ceil(2); }
    let nb = b.aligned_chunk(nb, bb, 1, &[p.q_sb as u64 * ei, p.k_sb as u64 * ei, p.v_sb as u64 * ei, p.o_sb as u64 * eo, if klen.is_some() { 4 } else { 0 }]);
    while nh > 1 && t_of(nb, nh, nq) > cap { nh = nh.div_ceil(2); }
    let nh = b.aligned_chunk(nh, h, 1, &[p.q_sh as u64 * ei, p.k_sh as u64 * ei, p.v_sh as u64 * ei, p.o_sh as u64 * eo]);
    let wg = s.WG_X as u64;
    while nq > wg && t_of(nb, nh, nq) > cap { nq = (nq / 2).div_ceil(wg) * wg; }
    let nq = b.aligned_chunk(nq, tq, wg, &[p.q_st as u64 * ei, p.o_st as u64 * eo]);
    let split = nb < bb || nh < h || nq < tq;
    let mut part = 0;
    let mut b0 = 0u64;
    while b0 < bb {
        let cb = nb.min(bb - b0);
        let mut h0 = 0u64;
        while h0 < h {
            let ch = nh.min(h - h0);
            let mut t0 = 0u64;
            while t0 < tq {
                let cq = nq.min(tq - t0);
                let mut pp = p;
                pp.Tq = cq as u32;
                let qa = (qo + b0 * p.q_sb as u64 + h0 * p.q_sh as u64 + t0 * p.q_st as u64) * e(s.QKV_F32);
                let ka = (ko + b0 * p.k_sb as u64 + h0 * p.k_sh as u64) * e(s.QKV_F32);
                let va = (vo + b0 * p.v_sb as u64 + h0 * p.v_sh as u64) * e(s.QKV_F32);
                let oa = (oo + b0 * p.o_sb as u64 + h0 * p.o_sh as u64 + t0 * p.o_st as u64) * eo;
                let mut binds = vec![Bind::r(0, q).at(qa, 0), Bind::r(1, k).at(ka, 0), Bind::r(2, v).at(va, 0), Bind::w(3, o).at(oa, extent(&[(cb, p.o_sb as u64), (ch, p.o_sh as u64), (cq, p.o_st as u64)], d) * eo)];
                if let Some(l) = klen { binds.push(Bind::r(4, l).at(b0 * 4, 0)); }
                let lab = if split { format!("{label}#{part}") } else { label.to_string() };
                b.op(&lab, &s, &pp, [cq.div_ceil(wg) as u32, ch as u32, cb as u32], &binds, t_of(cb, ch, cq))?;
                part += 1;
                t0 += cq;
            }
            h0 += ch;
        }
        b0 += cb;
    }
    Ok(())
}

// ----------------------------------------------------------------------------------------------- K5b

#[allow(clippy::too_many_arguments)]
pub fn attn_relpos(b: &mut Builder, label: &str, s: AttnRelposSpec, p: AttnRelposPush, batch: u32, heads: u32, npos: u32, q: T, k: T, v: T, pe: T, o: T, u: T, vb: T, klen: Option<T>) -> Result<(), Error> {
    let rt = b.rates;
    if s.HAS_KLEN != klen.is_some() { return Err(Error::Plan(format!("{label}: klen binding disagrees with spec"))); }
    let lp = if s.LPQ == 0 { s.SG } else { s.LPQ };
    if s.SGQ && (s.WG_X % s.SG != 0 || s.D % lp != 0 || s.SG % lp != 0 || !lp.is_power_of_two()) { return Err(Error::Plan(format!("{label}: SGQ needs WG_X a multiple of SG, LPQ a power of two dividing SG and D"))); }
    if s.CHUNK_ACC && !s.SGQ { return Err(Error::Plan(format!("{label}: CHUNK_ACC is a SGQ variant"))); }
    if p.Q0 != 0 || p.H0 != 0 || p.C0 != 0 || p.CN != 0 { return Err(Error::Plan(format!("{label}: Q0, H0, C0 and CN are set by the split, pass 0"))); }
    let (bb, h, d, t) = (batch as u64, heads as u64, s.D as u64, p.T as u64);
    let ei = e(s.QKV_F32);
    for (name, tt, sb, sh, st) in [("q", q, p.q_sb, p.q_sh, p.q_st), ("k", k, p.k_sb, p.k_sh, p.k_st), ("v", v, p.v_sb, p.v_sh, p.v_st)] {
        need(b, &format!("{label}.{name}"), tt, extent(&[(bb, sb as u64), (h, sh as u64), (t, st as u64)], d) * ei)?;
    }
    need(b, label, o, extent(&[(bb, p.o_sb as u64), (h, p.o_sh as u64), (t, p.o_st as u64)], d) * e(s.OUT_F32))?;
    need(b, label, pe, extent(&[(npos as u64, p.p_st as u64), (h, p.p_sh as u64)], d) * ei)?;
    // every position index the kernel can form must be inside the table (linear in j: check ends)
    let (mut lo, mut hi) = (i64::MAX, i64::MIN);
    for i in 0..t as i64 {
        let (jl, jh) = if p.WIN > 0 { ((i - p.WIN as i64).max(0), (i + p.WIN as i64 + 1).min(t as i64)) } else { (0, t as i64) };
        for j in [jl, jh - 1] {
            let x = p.P0 as i64 + i * p.PI as i64 + j * p.PJ as i64;
            lo = lo.min(x);
            hi = hi.max(x);
        }
    }
    if lo < 0 || hi >= npos as i64 { return Err(Error::Plan(format!("{label}: position index range {lo}..={hi} outside table of {npos}"))); }
    need(b, label, u, h * d * 4)?;
    need(b, label, vb, h * d * 4)?;
    if let Some(l) = klen { need(b, label, l, bb * 4)?; }
    let mut binds = vec![Bind::r(0, q), Bind::r(1, k), Bind::r(2, v), Bind::r(3, pe), Bind::w(4, o), Bind::r(5, u), Bind::r(6, vb)];
    if let Some(l) = klen { binds.push(Bind::r(7, l)); }
    let keys = if p.WIN > 0 { (2 * p.WIN as u64 + 1).min(t) } else { t };
    // split along query rows (Q0 moves; one query's bits depend only on its row, its head and its keys),
    // then (SGQ with CHUNK_ACC) along key spans of whole KC chunks, the running state through a scratch
    // buffer (bit-identical to one op), else along heads (H0 moves)
    let t_of = |nq: u64, nh: u64, nk: u64| rt.est((bb * nh * nq * nk * (6 * d + 30)) as f64, (bb * nh * (nq * 3 + nk * nq) * d * ei + if nk < keys { bb * nh * nq * (d + 2) * 8 } else { 0 }) as f64);
    let cap = crate::plan::OP_EST_CAP_MS * 0.5e-3;
    let per_group = if s.SGQ { (s.WG_X / lp) as u64 } else { s.WG_X as u64 };
    let spans = s.SGQ && s.CHUNK_ACC;
    let kc = s.KC as u64;
    let nchunks = keys.div_ceil(kc);
    // the widest query chunk whose single-chunk op (spans) or whole-key op fits, then the most chunks per span
    let mut chunk = t.div_ceil(per_group) * per_group;
    let unit = if spans { kc.min(keys) } else { keys };
    while chunk > per_group && t_of(chunk, h, unit) > cap { chunk = (chunk / 2).div_ceil(per_group) * per_group; }
    let mut cn = if spans { nchunks } else { 0 };
    if spans { while cn > 1 && t_of(chunk, h, (cn * kc).min(keys)) > cap { cn = cn.div_ceil(2); } }
    let mut hc = h;
    while hc > 1 && t_of(chunk, hc, if spans { (cn * kc).min(keys) } else { keys }) > cap { hc = hc.div_ceil(2); }
    let split_keys = spans && cn < nchunks;
    if split_keys {
        let stt = b.tensor(&format!("{label}.state"), Kind::Intermediate, bb * h * t * (d + 2) * 4);
        binds.push(Bind::rw(8, stt));
    }
    let nk_op = if split_keys { (cn * kc).min(keys) } else { keys };
    let (mut q0, mut part) = (0u64, 0);
    while q0 < t {
        let nq = chunk.min(t - q0);
        let mut c0 = 0u64;
        loop {
            let mut h0 = 0u64;
            while h0 < h {
                let nh = hc.min(h - h0);
                let mut pp = p;
                pp.Q0 = q0 as u32;
                pp.H0 = h0 as u32;
                pp.NH = heads;
                if split_keys { pp.C0 = c0 as u32; pp.CN = cn as u32; }
                let lab = if chunk < t || hc < h || split_keys { format!("{label}#{part}") } else { label.to_string() };
                b.op(&lab, &s, &pp, [nq.div_ceil(per_group) as u32, nh as u32, batch], &binds, t_of(nq, nh, nk_op))?;
                h0 += nh;
                part += 1;
            }
            c0 += cn;
            if !split_keys || c0 >= nchunks { break; }
        }
        q0 += nq;
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------- K5c/K5d

/// Decoder self-attention over a cache [slots, CTX, H, D]; rowlen and the indirection table [R, CTX].
#[allow(clippy::too_many_arguments)]
pub fn attn_cached(b: &mut Builder, label: &str, s: AttnCachedSpec, p: AttnCachedPush, rows: u32, slots: u32, q: T, kc: T, vc: T, o: T, rowlen: T, ind: T) -> Result<(), Error> {
    let rt = b.rates;
    if s.MAXCH * s.CH < p.CTX { return Err(Error::Plan(format!("{label}: MAXCH * CH < CTX"))); }
    let (r, h, d, ctx) = (rows as u64, p.H as u64, s.D as u64, p.CTX as u64);
    need(b, label, q, extent(&[(r, p.q_st as u64), (h, d)], d) * 2)?;
    need(b, label, kc, slots as u64 * ctx * h * d * 2)?;
    need(b, label, vc, slots as u64 * ctx * h * d * 2)?;
    need(b, label, o, extent(&[(r, p.o_st as u64), (h, d)], d) * e(s.OUT_F32))?;
    need(b, label, rowlen, r * 4)?;
    need(b, label, ind, r * ctx * 4)?;
    let binds = [Bind::r(0, q), Bind::r(1, kc), Bind::r(2, vc), Bind::w(3, o), Bind::r(4, rowlen), Bind::r(5, ind)];
    let t = rt.est((r * h * ctx * (4 * d + 30)) as f64, (r * h * ctx * d * 4) as f64);
    b.op(label, &s, &p, [rows, p.H, 1], &binds, t)
}

/// Cross-attention of R rows against their own window's encoder K/V [windows, Tk, H, D].
#[allow(clippy::too_many_arguments)]
pub fn attn_cross(b: &mut Builder, label: &str, s: AttnCrossSpec, p: AttnCrossPush, rows: u32, windows: u32, q: T, kc: T, vc: T, o: T, win: T) -> Result<(), Error> {
    let rt = b.rates;
    if s.MAXCH * s.CH < p.Tk { return Err(Error::Plan(format!("{label}: MAXCH * CH < Tk"))); }
    let (r, h, d, tk) = (rows as u64, p.H as u64, s.D as u64, p.Tk as u64);
    need(b, label, q, extent(&[(r, p.q_st as u64), (h, d)], d) * 2)?;
    need(b, label, kc, windows as u64 * tk * h * d * 2)?;
    need(b, label, vc, windows as u64 * tk * h * d * 2)?;
    need(b, label, o, extent(&[(r, p.o_st as u64), (h, d)], d) * e(s.OUT_F32))?;
    need(b, label, win, r * 4)?;
    // one workgroup per (row, head), each independent: split along rows so every dispatch stays under
    // half the pre-flight cap (row r0 of a chunk is q/o/win at row r0's offset)
    let t_of = |n: u64| rt.est((n * h * tk * (4 * d + 30)) as f64, (n * h * tk * d * 4) as f64);
    let cap = crate::plan::OP_EST_CAP_MS * 0.5e-3;
    let per = (1..=r).rev().find(|&n| t_of(n) <= cap).unwrap_or(1);
    let per = b.aligned_chunk(per, r, 1, &[p.q_st as u64 * 2, p.o_st as u64 * e(s.OUT_F32), 4]);
    let mut r0 = 0u64;
    while r0 < r {
        let n = per.min(r - r0);
        let lab = if n == r { label.to_string() } else { format!("{label}#{}", r0 / per) };
        let binds = [Bind::r(0, q).at(r0 * p.q_st as u64 * 2, 0), Bind::r(1, kc), Bind::r(2, vc),
            Bind::w(3, o).at(r0 * p.o_st as u64 * e(s.OUT_F32), 0), Bind::r(4, win).at(r0 * 4, 0)];
        b.op(&lab, &s, &p, [n as u32, p.H, 1], &binds, t_of(n))?;
        r0 += n;
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------------ K6

#[allow(clippy::too_many_arguments)]
pub fn conv1d(b: &mut Builder, label: &str, s: Conv1dSpec, p: Conv1dPush, x: T, w: Option<T>, o: T, bias: Option<T>, res: Option<T>) -> Result<(), Error> {
    conv1d_at(b, label, s, p, x, 0, w, o, bias, res)
}

/// `conv1d` reading its input from `xoff` bytes into `x` (one channel group of a wider tensor).
#[allow(clippy::too_many_arguments)]
pub fn conv1d_at(b: &mut Builder, label: &str, s: Conv1dSpec, mut p: Conv1dPush, x: T, xoff: u64, w: Option<T>, o: T, bias: Option<T>, res: Option<T>) -> Result<(), Error> {
    let rt = b.rates;
    let (bb, cin, t) = (p.B as u64, p.Cin as u64, p.T as u64);
    if xoff % 4 != 0 { return Err(Error::Plan(format!("{label}: input offset {xoff} not 4-byte aligned"))); }
    need(b, label, x, xoff + extent(&[(bb, p.i_sb as u64), (cin, p.i_sc as u64), (t, p.i_st as u64)], 1) * e(s.IN_F32))?;
    let span = (p.KS as i64 - 1) * p.DIL as i64;
    let expect_tout = (t as i64 + 2 * p.P as i64 - span - 1).div_euclid(p.S as i64) + 1;
    if p.Tout as i64 > expect_tout.max(0) { return Err(Error::Plan(format!("{label}: Tout {} > {}", p.Tout, expect_tout))); }
    if s.MODE == 1 {
        let n = bb * p.Tout as u64 * cin * p.KS as u64;
        let eo = e(s.OUT_F32);
        need(b, label, o, n * eo)?;
        // MEASURED on the 860M: 0.34 ns per element (gathered reads), so the estimate charges 0.6 ns
        let t_of = |n: u64| n as f64 * 0.6e-9;
        let cap = crate::plan::OP_EST_CAP_MS * 0.5e-3;
        if t_of(n) <= cap { return b.op(label, &s, &p, grid1d(n), &[Bind::r(0, x).at(xoff, 0), Bind::w(2, o)], t_of(n)); }
        // split per batch row and along output time (rows b * Tout + t are contiguous in the output):
        // frames [t0, t0 + nt) read input from t0 * S - P on. The first chunk keeps the left padding;
        // every later one starts at or after input 0 (chunk * S >= P), so it is a view with P = 0 and
        // the right edge is still zero past the view's T.
        let cols = cin * p.KS as u64;
        let tout = p.Tout as u64;
        let mut chunk = tout;
        while chunk > 1 && t_of(chunk * cols) > cap { chunk = chunk.div_ceil(2); }
        let chunk = b.aligned_chunk(chunk, tout, 1, &[p.S as u64 * p.i_st as u64 * e(s.IN_F32), cols * eo]);
        if p.P < 0 || (chunk < tout && chunk * (p.S as u64) < p.P as u64) { return Err(Error::Plan(format!("{label}: im2col chunk {chunk} too short for left padding {}", p.P))); }
        let (ein, full_t) = (e(s.IN_F32), p.T);
        let mut part = 0;
        for bi in 0..bb {
            let mut t0 = 0u64;
            while t0 < tout {
                let nt = chunk.min(tout - t0);
                let mut q = p;
                q.B = 1;
                q.Tout = nt as u32;
                let start = if t0 == 0 { 0 } else { t0 * p.S as u64 - p.P as u64 };
                if t0 > 0 { q.P = 0; }
                q.T = (full_t as u64).saturating_sub(start) as u32;
                let xo = xoff + (bi * p.i_sb as u64 + start * p.i_st as u64) * ein;
                let oo = (bi * tout + t0) * cols * eo;
                b.op(&format!("{label}#{part}"), &s, &q, grid1d(nt * cols), &[Bind::r(0, x).at(xo, 0), Bind::w(2, o).at(oo, nt * cols * eo)], t_of(nt * cols))?;
                t0 += nt;
                part += 1;
            }
        }
        return Ok(());
    }
    if p.G == 0 || p.Cin % p.G != 0 || p.Cout % p.G != 0 { return Err(Error::Plan(format!("{label}: groups must divide Cin and Cout"))); }
    if s.HAS_BIAS != bias.is_some() || s.HAS_RES != res.is_some() { return Err(Error::Plan(format!("{label}: bias/res bindings disagree with spec"))); }
    let w = w.ok_or_else(|| Error::Plan(format!("{label}: direct conv needs weights")))?;
    let (cout, tout) = (p.Cout as u64, p.Tout as u64);
    need(b, label, w, cout * (cin / p.G as u64) * p.KS as u64 * e(s.W_F32))?;
    let oext = extent(&[(bb, p.o_sb as u64), (cout, p.o_sc as u64), (tout, p.o_st as u64)], 1);
    need(b, label, o, oext * e(s.OUT_F32))?;
    if let Some(bi) = bias { need(b, label, bi, cout * 4)?; }
    if let Some(r) = res { need(b, label, r, oext * 2)?; }
    let mut binds = vec![Bind::r(0, x).at(xoff, 0), Bind::r(1, w), Bind::w(2, o)];
    if let Some(bi) = bias { binds.push(Bind::r(3, bi)); }
    if let Some(r) = res { binds.push(Bind::r(4, r)); }
    let taps = (cin / p.G as u64) * p.KS as u64;
    // x4: MEASURED 2.7x slower than the generic estimate on the 860M (Cin 1, K 10, 4 M outputs: 6.1 ms)
    // a time-major input read by few output channels (CO_FAST, Cout < 16: the qwen codec's last conv,
    // 96 -> 1, k7) is one serial chain of strided loads per output: MEASURED 1.07 us per output of 672
    // taps on the 860M (a 33 ms dispatch the generic estimate put under the cap, 55.7 ms under load),
    // so it is charged 2 ns per output tap
    let chain = s.CO_FAST && cout < 16;
    let t_of = |nt: u64| { let n = bb * cout * nt; let g = 4.0 * rt.est((n * taps * 2) as f64, (n * taps * 2) as f64 * 0.1); if chain { g.max((n * taps) as f64 * 2e-9) } else { g } };
    let cap = crate::plan::OP_EST_CAP_MS * 0.5e-3;
    if t_of(tout) <= cap { return b.op(label, &s, &p, grid1d(bb * cout * tout), &binds, t_of(tout)); }
    // split along output time: frames [t0, t0 + nt) read input from t0 * S - P on (the first chunk
    // keeps the left padding; a later chunk starts at or after input 0, so it is a view with P = 0, and
    // its right edge is still zero past the view's T). Per batch row when B > 1.
    if res.is_some() || p.P < 0 { return Err(Error::Plan(format!("{label}: direct conv over the pre-flight cap needs no residual to split"))); }
    let mut chunk = tout;
    while chunk > 1 && t_of(chunk) > cap { chunk = chunk.div_ceil(2); }
    let chunk = b.aligned_chunk(chunk, tout, 1, &[p.S as u64 * p.i_st as u64 * e(s.IN_F32), p.o_st as u64 * e(s.OUT_F32)]);
    if chunk < tout && chunk * (p.S as u64) < p.P as u64 { return Err(Error::Plan(format!("{label}: conv chunk {chunk} too short for left padding {}", p.P))); }
    let (ein, eout) = (e(s.IN_F32), e(s.OUT_F32));
    let (full_t, pad, nb) = (p.T, p.P, p.B);
    let mut part = 0;
    for bi in 0..nb as u64 {
    let mut t0 = 0u64;
    while t0 < tout {
        let nt = chunk.min(tout - t0);
        p.B = 1;
        p.Tout = nt as u32;
        let start = if t0 == 0 { 0 } else { t0 * p.S as u64 - pad as u64 };
        p.P = if t0 == 0 { pad } else { 0 };
        p.T = (full_t as u64).saturating_sub(start) as u32;
        let mut bs = vec![Bind::r(0, x).at(xoff + (bi * p.i_sb as u64 + start * p.i_st as u64) * ein, 0), Bind::r(1, w), Bind::w(2, o).at((bi * p.o_sb as u64 + t0 * p.o_st as u64) * eout, 0)];
        if let Some(bi) = bias { bs.push(Bind::r(3, bi)); }
        b.op(&format!("{label}#{part}"), &s, &p, grid1d(cout * nt), &bs, t_of(nt) / bb as f64)?;
        t0 += nt;
        part += 1;
    }
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------------ K7

#[allow(clippy::too_many_arguments)]
pub fn conv2d(b: &mut Builder, label: &str, s: Conv2dSpec, p: Conv2dPush, x: T, w: Option<T>, o: T, bias: Option<T>, res: Option<T>) -> Result<(), Error> {
    let rt = b.rates;
    if s.MODE == 2 { return Err(Error::Plan(format!("{label}: channels-last im2col goes through conv2d_im2col_nhwc"))); }
    let (bb, cin, h, wd) = (p.B as u64, p.Cin as u64, p.H as u64, p.W as u64);
    need(b, label, x, bb * cin * h * wd * e(s.IN_F32))?;
    let (ho, wo) = (p.Ho as u64, p.Wo as u64);
    if s.MODE == 1 {
        let n = bb * ho * wo * cin * p.KH as u64 * p.KW as u64;
        need(b, label, o, n * 2)?;
        return b.op(label, &s, &p, grid1d(n), &[Bind::r(0, x), Bind::w(2, o)], rt.est(n as f64, (n * 4) as f64));
    }
    if p.G == 0 || p.Cin % p.G != 0 || p.Cout % p.G != 0 { return Err(Error::Plan(format!("{label}: groups must divide Cin and Cout"))); }
    if s.HAS_BIAS != bias.is_some() || s.HAS_RES != res.is_some() { return Err(Error::Plan(format!("{label}: bias/res bindings disagree with spec"))); }
    let w = w.ok_or_else(|| Error::Plan(format!("{label}: direct conv needs weights")))?;
    let cout = p.Cout as u64;
    let taps = (cin / p.G as u64) * p.KH as u64 * p.KW as u64;
    need(b, label, w, cout * taps * e(s.W_F32))?;
    let n = bb * cout * ho * wo;
    need(b, label, o, n * e(s.OUT_F32))?;
    if let Some(bi) = bias { need(b, label, bi, cout * 4)?; }
    if let Some(r) = res { need(b, label, r, n * 2)?; }
    let mut binds = vec![Bind::r(0, x), Bind::r(1, w), Bind::w(2, o)];
    if let Some(bi) = bias { binds.push(Bind::r(3, bi)); }
    if let Some(r) = res { binds.push(Bind::r(4, r)); }
    b.op(label, &s, &p, grid1d(n), &binds, rt.est((n * taps * 2) as f64, (n * taps) as f64 * 0.2))
}

/// K7 MODE 2: channels-last im2col with per-batch valid heights (`len[b]` input rows at full resolution,
/// valid height ceil(len / 2^lsh)). Output rows of K = KH * KW * Cin f16 for K1 against [Cout, KH, KW, Cin]
/// weights. Large maps are split by output rows (whole rows per dispatch, bits unchanged).
pub fn conv2d_im2col_nhwc(b: &mut Builder, label: &str, p: Conv2dPush, x: T, o: T, len: T) -> Result<(), Error> {
    let rt = b.rates;
    let (bb, cin, h, wd, ho, wo) = (p.B as u64, p.Cin as u64, p.H as u64, p.W as u64, p.Ho as u64, p.Wo as u64);
    if p.lsh >= 31 { return Err(Error::Plan(format!("{label}: lsh {} too large", p.lsh))); }
    if ho == 0 || wo == 0 || cin == 0 { return Err(Error::Plan(format!("{label}: empty im2col"))); }
    need(b, label, x, bb * h * wd * cin * 2)?;
    need(b, label, len, bb * 4)?;
    let kk = p.KH as u64 * p.KW as u64 * cin;
    need(b, label, o, bb * ho * wo * kk * 2)?;
    let vec8 = cin % 8 == 0;
    let s = Conv2dSpec { MODE: 2, VEC8: vec8, ..Default::default() };
    let threads = bb * ho * wo * kk / if vec8 { 8 } else { 1 };
    let bytes = (bb * ho * wo * kk * 4) as f64;
    b.op(label, &s, &p, grid1d(threads), &[Bind::r(0, x), Bind::w(2, o), Bind::r(5, len)], rt.est(threads as f64, bytes))
}

/// Direct conv2d (MODE 0) split under the pre-flight cap: by batch, then by output channels (G == 1:
/// a weight / bias / output view; depthwise G == Cin == Cout: the input channels move with them). A
/// channel's outputs do not depend on which dispatch computed them.
#[allow(clippy::too_many_arguments)]
pub fn conv2d_split(b: &mut Builder, label: &str, s: Conv2dSpec, p: Conv2dPush, x: T, w: T, o: T, bias: T) -> Result<(), Error> {
    let rt = b.rates;
    if s.MODE != 0 || !s.HAS_BIAS || s.HAS_RES { return Err(Error::Plan(format!("{label}: conv2d_split is direct, with bias, no residual"))); }
    let dw = p.G == p.Cin && p.G == p.Cout && p.G > 1;
    if !(p.G == 1 || dw) { return Err(Error::Plan(format!("{label}: conv2d_split takes G == 1 or depthwise"))); }
    let (cin, h, wd, cout, ho, wo) = (p.Cin as u64, p.H as u64, p.W as u64, p.Cout as u64, p.Ho as u64, p.Wo as u64);
    let taps = (cin / p.G as u64) * p.KH as u64 * p.KW as u64;
    let (ei, eo, ew) = (e(s.IN_F32), e(s.OUT_F32), e(s.W_F32));
    need(b, label, x, p.B as u64 * cin * h * wd * ei)?;
    need(b, label, w, cout * taps * ew)?;
    need(b, label, o, p.B as u64 * cout * ho * wo * eo)?;
    need(b, label, bias, cout * 4)?;
    let t_of = |nc: u64| { let n = nc * ho * wo; rt.est((n * taps * 2) as f64, (n * taps) as f64 * 0.2) };
    let cap = crate::plan::OP_EST_CAP_MS * 0.5e-3;
    let mut chunk = cout;
    while chunk > 1 && t_of(chunk) > cap { chunk = chunk.div_ceil(2); }
    let chunk = b.aligned_chunk(chunk, cout, 1, &[if dw { h * wd * ei } else { 0 }, taps * ew, ho * wo * eo, 4]);
    let mut part = 0;
    for bi in 0..p.B as u64 {
        let mut c0 = 0u64;
        while c0 < cout {
            let nc = chunk.min(cout - c0);
            let mut q = p;
            q.B = 1;
            q.Cout = nc as u32;
            let xoff = if dw { (bi * cin + c0) * h * wd * ei } else { bi * cin * h * wd * ei };
            let xlen = if dw { nc * h * wd * ei } else { cin * h * wd * ei };
            if dw { q.Cin = nc as u32; q.G = nc as u32; }
            let binds = [Bind::r(0, x).at(xoff, xlen), Bind::r(1, w).at(c0 * taps * ew, nc * taps * ew), Bind::w(2, o).at((bi * cout + c0) * ho * wo * eo, nc * ho * wo * eo), Bind::r(3, bias).at(c0 * 4, nc * 4)];
            b.op(&format!("{label}#{part}"), &s, &q, grid1d(nc * ho * wo), &binds, t_of(nc))?;
            c0 += nc;
            part += 1;
        }
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------------ K8

/// Features (all f32). `aux` is the window (FRAME) or the global max (WNORM); unused modes bind none.
pub fn features(b: &mut Builder, label: &str, s: FeaturesSpec, p: FeaturesPush, x: T, aux: Option<T>, o: T) -> Result<(), Error> {
    let rt = b.rates;
    let (f, nfft, nb, ld) = (p.F as u64, p.NFFT as u64, p.NB as u64, p.ld as u64);
    let (groups, nin, nout, naux) = match s.MODE {
        0 => {
            if p.L > 1024 || p.L > p.NFFT { return Err(Error::Plan(format!("{label}: frame length {} > 1024 or NFFT", p.L))); }
            if s.PAD == 1 && p.n < 2 { return Err(Error::Plan(format!("{label}: reflect pad needs 2 samples"))); }
            let g = f.min(65535);
            ([g as u32, f.div_ceil(g) as u32, 1], p.n as u64, f * nfft, p.L as u64)
        }
        1 => (grid1d(f * nb), extent(&[(f, ld)], 2 * nb), f * nb, 0),
        2 | 4 | 5 => (grid1d(p.n as u64), p.n as u64, p.n as u64, if s.MODE == 4 { 1 } else { 0 }),
        3 => ([1, 1, 1], p.n as u64, 1, 0),
        6 => {
            let c = p.cols as u64;
            let g = c.min(65535);
            ([g as u32, c.div_ceil(g) as u32, 1], extent(&[(f, ld)], c), extent(&[(f, ld)], c), 0)
        }
        m => return Err(Error::Plan(format!("{label}: features mode {m}"))),
    };
    need(b, label, x, nin * 4)?;
    need(b, label, o, nout * 4)?;
    if naux > 0 { need(b, label, aux.ok_or_else(|| Error::Plan(format!("{label}: mode needs aux")))?, naux * 4)?; }
    let mut binds = vec![Bind::r(0, x), Bind::w(2, o)];
    if let Some(a) = aux { binds.push(Bind::r(1, a)); }
    b.op(label, &s, &p, groups, &binds, rt.est((nout * 40) as f64, ((nin + nout) * 4) as f64))
}

// ------------------------------------------------------------------------------------------------ K9

/// One workgroup per row: suppress list (u32 ids), row params (uvec4), top-k ids/logprobs, optional
/// full logprob row, row stats (lse, max logit).
#[allow(clippy::too_many_arguments)]
pub fn vocab(b: &mut Builder, label: &str, s: VocabSpec, p: VocabPush, rows: u32, logits: T, sup: T, rowp: T, ids: T, lp: T, full: Option<T>, stat: T) -> Result<(), Error> {
    let rt = b.rates;
    if p.V > 65536 { return Err(Error::Plan(format!("{label}: V {} > 65536", p.V))); }
    if p.K == 0 || p.K > s.KMAX { return Err(Error::Plan(format!("{label}: K outside 1..=KMAX"))); }
    if s.WRITE_FULL != full.is_some() { return Err(Error::Plan(format!("{label}: full binding disagrees with spec"))); }
    let r = rows as u64;
    need(b, label, logits, (extent(&[(r, p.ld as u64)], p.off as u64 + p.V as u64)) * e(s.LOGIT_F32))?;
    need(b, label, sup, (p.nsup as u64).max(1) * 4)?;
    need(b, label, rowp, r * 16)?;
    need(b, label, ids, r * p.K as u64 * 4)?;
    need(b, label, lp, r * p.K as u64 * 4)?;
    need(b, label, stat, r * 8)?;
    if let Some(f) = full { need(b, label, f, r * p.V as u64 * 4)?; }
    let mut binds = vec![Bind::r(0, logits), Bind::r(1, sup), Bind::r(2, rowp), Bind::w(3, ids), Bind::w(4, lp), Bind::w(6, stat)];
    if let Some(f) = full { binds.push(Bind::w(5, f)); }
    b.op(label, &s, &p, [rows, 1, 1], &binds, rt.est((r * p.V as u64 * 120) as f64, (r * p.V as u64 * 8) as f64))
}

// ----------------------------------------------------------------------------------------------- K10

/// Gather modes. Bindings: 0 src, 1 dst, 2 ia (ids/slot/idx), 3 ib (positions), 4 ic (parent), 5 pos table.
#[allow(clippy::too_many_arguments)]
pub fn gather(b: &mut Builder, label: &str, s: GatherSpec, p: GatherPush, src: T, dst: T, ia: T, ib: Option<T>, ic: Option<T>, pos: Option<T>, src_rows: u64, slots: u64) -> Result<(), Error> {
    let rt = b.rates;
    let (r, w, ctx) = (p.R as u64, p.W as u64, p.CTX as u64);
    let n;
    match s.MODE {
        0 => {
            need(b, label, src, src_rows * w * 2)?;
            need(b, label, dst, extent(&[(r, p.ldd as u64)], w) * e(s.OUT_F32))?;
            if s.HAS_POS { need(b, label, pos.ok_or_else(|| Error::Plan(format!("{label}: needs pos")))?, ctx.max(1) * w * 2)?; need(b, label, ib.ok_or_else(|| Error::Plan(format!("{label}: needs positions")))?, r * 4)?; }
            n = r * w;
        }
        1 => {
            need(b, label, src, extent(&[(r, p.lds as u64)], w) * 2)?;
            need(b, label, dst, slots * ctx * w * 2)?;
            need(b, label, ib.ok_or_else(|| Error::Plan(format!("{label}: needs positions")))?, r * 4)?;
            n = r * w;
        }
        2 => {
            need(b, label, src, slots * ctx * 4)?;
            need(b, label, dst, r * ctx * 4)?;
            need(b, label, ib.ok_or_else(|| Error::Plan(format!("{label}: needs positions")))?, r * 4)?;
            need(b, label, ic.ok_or_else(|| Error::Plan(format!("{label}: needs parents")))?, r * 4)?;
            n = r * ctx;
        }
        3 => {
            need(b, label, src, extent(&[(src_rows, p.lds as u64)], w) * 4)?;
            need(b, label, dst, extent(&[(r, p.ldd as u64)], w) * 4)?;
            n = r * w;
        }
        m => return Err(Error::Plan(format!("{label}: gather mode {m}"))),
    }
    need(b, label, ia, r * 4)?;
    let mut binds = vec![Bind::r(0, src), Bind::w(1, dst), Bind::r(2, ia)];
    if let Some(t) = ib { binds.push(Bind::r(3, t)); }
    if let Some(t) = ic { binds.push(Bind::r(4, t)); }
    if let Some(t) = pos { binds.push(Bind::r(5, t)); }
    b.op(label, &s, &p, grid1d(n), &binds, rt.est(n as f64, (n * 8) as f64))
}

// ----------------------------------------------------------------------------------------------- K11

pub fn lstm_cell(b: &mut Builder, label: &str, s: LstmCellSpec, p: LstmCellPush, z: T, c: T, h: T, cn: T) -> Result<(), Error> {
    let rt = b.rates;
    let (r, hh) = (p.R as u64, p.H as u64);
    if p.ldz < 4 * p.H { return Err(Error::Plan(format!("{label}: ldz < 4H"))); }
    need(b, label, z, extent(&[(r, p.ldz as u64)], 4 * hh) * 4)?;
    need(b, label, c, r * hh * 4)?;
    need(b, label, h, r * hh * e(s.H_F32))?;
    need(b, label, cn, r * hh * 4)?;
    let n = r * hh;
    if n.div_ceil(256) > 65535 { return Err(Error::Plan(format!("{label}: too many cells"))); }
    b.op(label, &s, &p, [n.div_ceil(256) as u32, 1, 1], &[Bind::r(0, z), Bind::r(1, c), Bind::w(2, h), Bind::w(3, cn)], rt.est((n * 200) as f64, (n * 28) as f64))
}

// ----------------------------------------------------------------------------------------------- K12

pub fn pool(b: &mut Builder, label: &str, s: PoolSpec, p: PoolPush, x: T, o: T, len: Option<T>) -> Result<(), Error> {
    let rt = b.rates;
    let (bb, c, t) = (p.B as u64, p.C as u64, p.T as u64);
    let (groups, nin, nout) = match s.MODE {
        0 => { if p.T <= s.UNBIASED { return Err(Error::Plan(format!("{label}: T must exceed UNBIASED"))); } ([p.C, p.B, 1], extent(&[(bb, p.sb as u64), (c, p.sc as u64), (t, p.st as u64)], 1), bb * 2 * c) }
        1 => ([p.C, p.B, 1], extent(&[(bb, p.sb as u64), (c, p.sc as u64), (t, p.st as u64)], 1), bb * c),
        4 => {
            if p.nb2 == 0 || p.B % p.nb2 != 0 { return Err(Error::Plan(format!("{label}: B must be slots * nb2"))); }
            if p.lsh >= 31 { return Err(Error::Plan(format!("{label}: lsh {} too large", p.lsh))); }
            let slots = bb / p.nb2 as u64;
            ([p.C, p.B, 1], extent(&[(slots, p.sb2 as u64), (p.nb2 as u64, p.sb as u64), (c, p.sc as u64), (t, p.st as u64)], 1), bb * 2 * c)
        }
        2 => { let g = bb.min(65535); ([g as u32, bb.div_ceil(g) as u32, 1], bb * c, bb * c) }
        3 => (grid1d(p.n as u64), p.n as u64, p.n as u64),
        m => return Err(Error::Plan(format!("{label}: pool mode {m}"))),
    };
    need(b, label, x, nin * e(s.IN_F32))?;
    need(b, label, o, nout * e(s.OUT_F32))?;
    let mut binds = vec![Bind::r(0, x), Bind::w(1, o)];
    if s.MODE == 1 || s.MODE == 4 {
        let l = len.ok_or_else(|| Error::Plan(format!("{label}: needs len")))?;
        need(b, label, l, if s.MODE == 4 { bb / p.nb2 as u64 } else { bb } * 4)?;
        binds.push(Bind::r(2, l));
    }
    b.op(label, &s, &p, groups, &binds, rt.est((nin * 6) as f64, (nin * 2 * e(s.IN_F32)) as f64))
}

// ------------------------------------------------------------------------------------- eltwise, K13

/// OP 30 (2-D strided copy) on views: `a` read from byte `aoff`, `o` written from byte `ooff`, split
/// along i under the pre-flight cap.
#[allow(clippy::too_many_arguments)]
pub fn eltwise_at(b: &mut Builder, label: &str, s: EltwiseSpec, p: EltwisePush, a: T, aoff: u64, o: T, ooff: u64) -> Result<(), Error> {
    let rt = b.rates;
    if s.OP != 30 { return Err(Error::Plan(format!("{label}: eltwise_at is the 2-D copy"))); }
    let (ea, eo) = (e(s.IN_F32), e(s.OUT_F32));
    let n_in = extent(&[(p.rows as u64, p.is0 as u64), (p.cols as u64, p.is1 as u64)], 1);
    let n_out = extent(&[(p.rows as u64, p.os0 as u64), (p.cols as u64, p.os1 as u64)], 1);
    need(b, label, a, aoff + n_in * ea)?;
    need(b, label, o, ooff + n_out * eo)?;
    let t_of = |n: u64| rt.est((n * 60) as f64, (n * 12) as f64);
    let cap = crate::plan::OP_EST_CAP_MS * 0.5e-3;
    let cols = p.cols as u64;
    let mut chunk = p.rows as u64;
    while chunk > 1 && t_of(chunk * cols) > cap { chunk = chunk.div_ceil(2); }
    let chunk = b.aligned_chunk(chunk, p.rows as u64, 1, &[p.is0 as u64 * ea, p.os0 as u64 * eo]);
    let (mut i0, mut part) = (0u64, 0);
    while i0 < p.rows as u64 {
        let nr = chunk.min(p.rows as u64 - i0);
        let mut pp = p;
        pp.rows = nr as u32;
        let bs = [Bind::r(0, a).at(aoff + i0 * p.is0 as u64 * ea, 0), Bind::w(2, o).at(ooff + i0 * p.os0 as u64 * eo, 0)];
        let lab = if chunk < p.rows as u64 { format!("{label}#{part}") } else { label.to_string() };
        b.op(&lab, &s, &pp, grid1d(nr * cols), &bs, t_of(nr * cols))?;
        i0 += nr;
        part += 1;
    }
    Ok(())
}

pub fn eltwise(b: &mut Builder, label: &str, s: EltwiseSpec, p: EltwisePush, a: T, bb: Option<T>, o: T) -> Result<(), Error> {
    let rt = b.rates;
    let (n_in, n_out, n) = match s.OP {
        22 => (p.rows as u64 * 2 * p.cols as u64, p.rows as u64 * p.cols as u64, p.rows as u64 * p.cols as u64),
        30 => (extent(&[(p.rows as u64, p.is0 as u64), (p.cols as u64, p.is1 as u64)], 1), extent(&[(p.rows as u64, p.os0 as u64), (p.cols as u64, p.os1 as u64)], 1), p.rows as u64 * p.cols as u64),
        32 => {
            if !s.IN_F32 || p.is0 == 0 || p.is0 % 2 != 0 || p.cols % p.is0 != 0 || p.is1 == 0 { return Err(Error::Plan(format!("{label}: rotary needs f32 input, an even head dim dividing cols, and a position period"))); }
            let n = p.rows as u64 * p.cols as u64;
            (n, n, n)
        }
        34 => {
            if p.is0 == 0 || p.is1 == 0 || p.cols % p.is0 != 0 || p.rows % p.is1 != 0 { return Err(Error::Plan(format!("{label}: transpose needs W | cols and T | rows"))); }
            let n = p.rows as u64 * p.cols as u64;
            (n, n, n)
        }
        35 => {
            if p.is0 == 0 || p.rows % p.is0 != 0 || p.os1 != 0 { return Err(Error::Plan(format!("{label}: range mask needs rows a multiple of is0 (and os1 = 0)"))); }
            let n = p.rows as u64 * p.cols as u64;
            (n, n, n)
        }
        31 => {
            if p.is0 == 0 || p.rows % p.is0 != 0 || p.os1 != 0 { return Err(Error::Plan(format!("{label}: row mask needs rows a multiple of the per-batch length is0 (and os1 = 0)"))); }
            let n = p.rows as u64 * p.cols as u64;
            (n, n, n)
        }
        _ => (p.n as u64, p.n as u64, p.n as u64),
    };
    need(b, label, a, n_in * e(s.IN_F32))?;
    need(b, label, o, n_out * e(s.OUT_F32))?;
    let mut binds = vec![Bind::r(0, a), Bind::w(2, o)];
    if s.OP == 20 || s.OP == 21 { let t = bb.ok_or_else(|| Error::Plan(format!("{label}: binary op needs b")))?; need(b, label, t, n * e(s.IN_F32))?; binds.push(Bind::r(1, t)); }
    if s.OP == 32 { let t = bb.ok_or_else(|| Error::Plan(format!("{label}: rotary needs its table")))?; need(b, label, t, (p.rows.min(p.is1) as u64) * p.is0 as u64 * 4)?; binds.push(Bind::r(1, t)); }
    if s.OP == 35 { let t = bb.ok_or_else(|| Error::Plan(format!("{label}: range mask needs bounds")))?; need(b, label, t, (p.rows / p.is0) as u64 * 8)?; binds.push(Bind::r(1, t)); }
    if s.OP == 31 { let t = bb.ok_or_else(|| Error::Plan(format!("{label}: row mask needs lengths")))?; need(b, label, t, (p.rows / p.is0) as u64 * 4)?; binds.push(Bind::r(1, t)); }
    let t_of = |n: u64| rt.est((n * 60) as f64, (n * 12) as f64);
    let cap = crate::plan::OP_EST_CAP_MS * 0.5e-3;
    let elementwise = s.OP < 22;
    if s.OP == 30 && t_of(n) > cap {
        // 2-D copy split along i: rows [i0, i0 + nr) read from i0 * is0 and write from i0 * os0
        let cols = p.cols as u64;
        let mut chunk = p.rows as u64;
        while chunk > 1 && t_of(chunk * cols) > cap { chunk = chunk.div_ceil(2); }
        let chunk = b.aligned_chunk(chunk, p.rows as u64, 1, &[p.is0 as u64 * e(s.IN_F32), p.os0 as u64 * e(s.OUT_F32)]);
        let (mut i0, mut part) = (0u64, 0);
        while i0 < p.rows as u64 {
            let nr = chunk.min(p.rows as u64 - i0);
            let mut pp = p;
            pp.rows = nr as u32;
            let bs = [Bind::r(0, a).at(i0 * p.is0 as u64 * e(s.IN_F32), 0), Bind::w(2, o).at(i0 * p.os0 as u64 * e(s.OUT_F32), 0)];
            b.op(&format!("{label}#{part}"), &s, &pp, grid1d(nr * cols), &bs, t_of(nr * cols))?;
            i0 += nr;
            part += 1;
        }
        return Ok(());
    }
    if (s.OP == 35 || s.OP == 31) && t_of(n) > cap {
        // split along whole batches of is0 rows (the bounds are per batch), or along rows inside one batch
        let (cols, per) = (p.cols as u64, p.is0 as u64);
        let bnd = bb.unwrap();
        let (mut i0, mut part) = (0u64, 0);
        let mut chunk = per;
        while chunk > 1 && t_of(chunk * cols) > cap { chunk = chunk.div_ceil(2); }
        let chunk = b.aligned_chunk(chunk, per, 1, &[cols * e(s.IN_F32), cols * e(s.OUT_F32)]);
        while i0 < p.rows as u64 {
            let bi = i0 / per;
            let rr = i0 % per;
            let nr = chunk.min(per - rr);
            // a chunk stays inside batch bi: its bounds pair bound alone, its row base rr in os1
            let mut pp = p;
            pp.rows = nr as u32;
            pp.os1 = rr as u32;
            let bw = if s.OP == 35 { 8 } else { 4 };
            let bs = [Bind::r(0, a).at(i0 * cols * e(s.IN_F32), nr * cols * e(s.IN_F32)), Bind::r(1, bnd).at(bi * bw, bw), Bind::w(2, o).at(i0 * cols * e(s.OUT_F32), nr * cols * e(s.OUT_F32))];
            b.op(&format!("{label}#{part}"), &s, &pp, grid1d(nr * cols), &bs, t_of(nr * cols))?;
            i0 += nr;
            part += 1;
        }
        return Ok(());
    }
    if s.OP == 22 && t_of(n) > cap {
        // GLU rows are independent: views of a (2 * cols per row) and o (cols per row)
        let cols = p.cols as u64;
        let mut chunk = p.rows as u64;
        while chunk > 1 && t_of(chunk * cols) > cap { chunk = chunk.div_ceil(2); }
        let chunk = b.aligned_chunk(chunk, p.rows as u64, 1, &[2 * cols * e(s.IN_F32), cols * e(s.OUT_F32)]);
        let (mut i0, mut part) = (0u64, 0);
        while i0 < p.rows as u64 {
            let nr = chunk.min(p.rows as u64 - i0);
            let mut pp = p;
            pp.rows = nr as u32;
            let bs = [Bind::r(0, a).at(i0 * 2 * cols * e(s.IN_F32), nr * 2 * cols * e(s.IN_F32)), Bind::w(2, o).at(i0 * cols * e(s.OUT_F32), nr * cols * e(s.OUT_F32))];
            b.op(&format!("{label}#{part}"), &s, &pp, grid1d(nr * cols), &bs, t_of(nr * cols))?;
            i0 += nr;
            part += 1;
        }
        return Ok(());
    }
    if !elementwise || t_of(n) <= cap { return b.op(label, &s, &p, grid1d(n), &binds, t_of(n)); }
    // element-wise ops split along the flat index (each element is its own computation)
    let mut chunk = n;
    while chunk > 256 && t_of(chunk) > cap { chunk = (chunk / 2).div_ceil(256) * 256; }
    let chunk = b.aligned_chunk(chunk, n, 256, &[e(s.IN_F32), e(s.OUT_F32)]);
    let mut i0 = 0u64;
    let mut part = 0;
    while i0 < n {
        let nn = chunk.min(n - i0);
        let mut pp = p;
        pp.n = nn as u32;
        let mut bs = vec![Bind::r(0, a).at(i0 * e(s.IN_F32), 0), Bind::w(2, o).at(i0 * e(s.OUT_F32), 0)];
        if s.OP == 20 || s.OP == 21 { bs.push(Bind::r(1, bb.unwrap()).at(i0 * e(s.IN_F32), 0)); }
        b.op(&format!("{label}#{part}"), &s, &pp, grid1d(nn), &bs, t_of(nn))?;
        i0 += nn;
        part += 1;
    }
    Ok(())
}

// ----------------------------------------------------------------------------------------------- K14

/// TDT control ops (see kernels/tdt.comp). JOINT_IN: a = encp [R * Tb, W], b = g [R, W], o = x [R, W].
/// ADVANCE: a = logits [R, ld], emit ring [R, CAP, 3], ids [R]. COMMIT: a = src, o = dst (p.n elements).
#[allow(clippy::too_many_arguments)]
pub fn tdt(b: &mut Builder, label: &str, s: TdtSpec, p: TdtPush, state: T, a: T, bv: Option<T>, o: Option<T>, emit: Option<T>, ids: Option<T>, forced: Option<T>) -> Result<(), Error> {
    let rt = b.rates;
    if (s.TEACH && s.MODE == 1) != forced.is_some() { return Err(Error::Plan(format!("{label}: forced trace given iff TEACH ADVANCE"))); }
    let (r, w) = (p.R as u64, p.W as u64);
    need(b, label, state, r * 64)?;
    let mut binds = vec![Bind::rw(0, state), Bind::r(1, a)];
    let (groups, t) = match s.MODE {
        0 => {
            let (bt, ot) = (bv.ok_or_else(|| Error::Plan(format!("{label}: needs g")))?, o.ok_or_else(|| Error::Plan(format!("{label}: needs out")))?);
            need(b, label, a, r * p.Tb as u64 * w * 4)?; need(b, label, bt, r * w * 4)?; need(b, label, ot, r * w * 4)?;
            binds.push(Bind::r(2, bt)); binds.push(Bind::w(3, ot));
            (grid1d(r * w), rt.est((r * w * 4) as f64, (r * w * 12) as f64))
        }
        1 => {
            let (et, it) = (emit.ok_or_else(|| Error::Plan(format!("{label}: needs emit")))?, ids.ok_or_else(|| Error::Plan(format!("{label}: needs ids")))?);
            if p.ld < p.V + s.NDUR { return Err(Error::Plan(format!("{label}: ld < V + NDUR"))); }
            need(b, label, a, extent(&[(r, p.ld as u64)], (p.V + s.NDUR) as u64) * 4)?; need(b, label, et, r * p.CAP as u64 * 12)?; need(b, label, it, r * 4)?;
            binds.push(Bind::w(4, et)); binds.push(Bind::w(5, it));
            if let Some(f) = forced { need(b, label, f, r * p.ldf as u64 * 4)?; binds.push(Bind::r(6, f)); }
            ([p.R, 1, 1], rt.est((r * p.V as u64 * 4) as f64, (r * p.V as u64 * 4) as f64))
        }
        2 => {
            let ot = o.ok_or_else(|| Error::Plan(format!("{label}: needs dst")))?;
            if p.n as u64 % (r * w) != 0 { return Err(Error::Plan(format!("{label}: commit n must be a multiple of R * W"))); }
            need(b, label, a, p.n as u64 * 4)?; need(b, label, ot, p.n as u64 * 4)?;
            binds[1] = Bind::r(1, a);
            binds.push(Bind::rw(3, ot));
            (grid1d(p.n as u64), rt.est(p.n as f64, (p.n * 8) as f64))
        }
        m => return Err(Error::Plan(format!("{label}: tdt mode {m}"))),
    };
    b.op(label, &s, &p, groups, &binds, t)
}

pub fn probe(b: &mut Builder, label: &str, s: ProbeSpec, n4: u32, groups: u32, src: Option<T>, dst: T, value: u32) -> Result<(), Error> {
    let rt = b.rates;
    let iters = (n4 as u64).div_ceil(groups as u64 * 256) as u32;
    let p = ProbePush { n4, iters, value };
    let mut binds = vec![Bind::w(1, dst)];
    match s.MODE {
        0 => { let t = src.ok_or_else(|| Error::Plan(format!("{label}: read needs src")))?; need(b, label, t, n4 as u64 * 16)?; binds = vec![Bind::r(0, t), Bind::rw(1, dst)]; need(b, label, dst, 4)?; }
        1 => { let t = src.ok_or_else(|| Error::Plan(format!("{label}: copy needs src")))?; need(b, label, t, n4 as u64 * 16)?; need(b, label, dst, n4 as u64 * 16)?; binds.push(Bind::r(0, t)); }
        _ => need(b, label, dst, n4 as u64 * 16)?,
    }
    b.op(label, &s, &p, [groups, 1, 1], &binds, rt.est(0.0, n4 as f64 * 16.0 * if s.MODE == 1 { 2.0 } else { 1.0 }))
}

// ----------------------------------------------------------------------------------------------- K16

/// pyannote SincNet glue (kernels/sincnet.comp): MODE 0 SINCPOOL (x = conv0 of the raw samples, stats =
/// K12 STATS per chunk, g = wav_norm1d's affine [2], bt = the filters' tap sums [C]), 1 POOL3, 2 INORM
/// (+ leaky relu; g, bt = gamma, beta [C]), 3 LRELU (n elements).
#[allow(clippy::too_many_arguments)]
pub fn sincnet(b: &mut Builder, label: &str, s: SincnetSpec, p: SincnetPush, x: T, o: T, stats: Option<T>, g: Option<T>, bt: Option<T>) -> Result<(), Error> {
    let rt = b.rates;
    let (bb, c) = (p.B as u64, p.C as u64);
    let mut binds = vec![Bind::r(0, x), Bind::w(1, o)];
    let miss = |w: &str| Error::Plan(format!("{label}: sincnet mode {} needs {w}", s.MODE));
    match s.MODE {
        0 => {
            let (st, g, bt) = (stats.ok_or_else(|| miss("stats"))?, g.ok_or_else(|| miss("the wav_norm affine"))?, bt.ok_or_else(|| miss("the tap sums"))?);
            let frames = (bb - 1) * p.cs as u64 + 3 * p.Tout as u64;
            need(b, label, x, extent(&[(c, p.i_sc as u64), (frames, p.i_st as u64)], 1) * 4)?;
            need(b, label, st, bb * 2 * 4)?;
            need(b, label, g, 8)?;
            need(b, label, bt, c * 4)?;
            binds.extend([Bind::r(2, st), Bind::r(3, g), Bind::r(4, bt)]);
        }
        1 => need(b, label, x, extent(&[(bb, p.i_sb as u64), (c, p.i_sc as u64), (3 * p.Tout as u64, p.i_st as u64)], 1) * 4)?,
        2 => {
            if p.Tin == 0 || p.i_sc != 1 || p.o_sc != 1 { return Err(Error::Plan(format!("{label}: INORM needs rows and a time-major layout (channel stride 1)"))); }
            need(b, label, x, extent(&[(bb, p.i_sb as u64), (c, p.i_sc as u64), (p.Tin as u64, p.i_st as u64)], 1) * 4)?;
            let (g, bt) = (g.ok_or_else(|| miss("gamma"))?, bt.ok_or_else(|| miss("beta"))?);
            need(b, label, g, c * 4)?;
            need(b, label, bt, c * 4)?;
            binds.extend([Bind::r(3, g), Bind::r(4, bt)]);
        }
        3 => { need(b, label, x, p.n as u64 * 4)?; need(b, label, o, p.n as u64 * 4)?; }
        m => return Err(Error::Plan(format!("{label}: sincnet mode {m}"))),
    }
    let tout = if s.MODE == 2 { p.Tin } else { p.Tout } as u64;
    if s.MODE != 3 { need(b, label, o, extent(&[(bb, p.o_sb as u64), (c, p.o_sc as u64), (tout, p.o_st as u64)], 1) * 4)?; }
    // per batch row (mode 3: per element run), split so each dispatch stays under half the cap; a row's
    // bits do not depend on which dispatch computed it
    let per = match s.MODE { 3 => 1, 2 => c * tout * 2, _ => c * tout * 3 };
    let rows = if s.MODE == 3 { p.n as u64 } else { bb };
    let t_of = |r: u64| rt.est((r * per * 12) as f64, (r * per * 8) as f64);
    let cap = crate::plan::OP_EST_CAP_MS * 0.5e-3;
    let mut chunk = rows;
    while chunk > 1 && t_of(chunk) > cap { chunk = chunk.div_ceil(2); }
    let strides = if s.MODE == 3 { [4, 4, 0] } else { [if s.MODE == 0 { p.cs as u64 * p.i_st as u64 * 4 } else { p.i_sb as u64 * 4 }, p.o_sb as u64 * 4, if s.MODE == 0 { 8 } else { 0 }] };
    let chunk = b.aligned_chunk(chunk, rows, 1, &strides);
    let (mut r0, mut part) = (0u64, 0);
    while r0 < rows {
        let nr = chunk.min(rows - r0);
        let mut pp = p;
        let mut bs = binds.clone();
        if s.MODE == 3 {
            pp.n = nr as u32;
            bs[0] = Bind::r(0, x).at(r0 * 4, 0);
            bs[1] = Bind::w(1, o).at(r0 * 4, 0);
        } else {
            pp.B = nr as u32;
            let xo = if s.MODE == 0 { r0 * p.cs as u64 * p.i_st as u64 } else { r0 * p.i_sb as u64 };
            bs[0] = Bind::r(0, x).at(xo * 4, 0);
            bs[1] = Bind::w(1, o).at(r0 * p.o_sb as u64 * 4, 0);
            if s.MODE == 0 { bs[2] = Bind::r(2, stats.unwrap()).at(r0 * 8, 0); }
        }
        let groups = match s.MODE { 2 => [p.C.div_ceil(32), nr as u32, 1], 3 => grid1d(nr), _ => grid1d(nr * c * tout) };
        let lab = if chunk < rows { format!("{label}#{part}") } else { label.to_string() };
        b.op(&lab, &s, &pp, groups, &bs, t_of(nr))?;
        r0 += nr;
        part += 1;
    }
    Ok(())
}

// ----------------------------------------------------------------------------------------------- K17

/// A bidirectional LSTM layer's recurrence (kernels/lstm_seq.comp) over all T steps, split into
/// dispatches of consecutive steps under the pre-flight cap (h and c carried in their state tensors).
#[allow(clippy::too_many_arguments)]
pub fn lstm_seq(b: &mut Builder, label: &str, s: LstmSeqSpec, p: LstmSeqPush, z: T, whh: T, h: T, c: T, out: T) -> Result<(), Error> {
    let rt = b.rates;
    let (hh, bb, t) = (s.H as u64, p.B as u64, p.T as u64);
    if s.WG_X != 4 * s.H || !s.H.is_multiple_of(4) || s.SEQ == 0 || !s.SEQ.is_multiple_of(4) { return Err(Error::Plan(format!("{label}: WG_X must be 4H, H and SEQ multiples of 4"))); }
    if (p.ldz as u64) < 8 * hh || (p.ldo as u64) < 2 * hh { return Err(Error::Plan(format!("{label}: ldz < 8H or ldo < 2H"))); }
    if bb == 0 || t == 0 || bb > 65535 { return Err(Error::Plan(format!("{label}: {bb} sequences of {t} steps"))); }
    need(b, label, z, extent(&[(bb * t, p.ldz as u64)], 8 * hh) * 4)?;
    need(b, label, whh, 2 * 4 * hh * hh * 4)?;
    need(b, label, h, 2 * bb * hh * 4)?;
    need(b, label, c, 2 * bb * hh * 4)?;
    need(b, label, out, extent(&[(bb * t, p.ldo as u64)], 2 * hh) * 4)?;
    let step = |ns: u64| rt.est((bb * 2 * 4 * hh * hh * 2 * ns) as f64, (bb * 2 * ns * 5 * hh * 4) as f64);
    let cap = crate::plan::OP_EST_CAP_MS * 0.5e-3;
    let mut ns = t;
    while ns > 1 && step(ns) > cap { ns = ns.div_ceil(2); }
    let (mut s0, mut part) = (0u64, 0);
    while s0 < t {
        let n = ns.min(t - s0);
        // the first dispatch starts from zeros or from the given state (p.init); later ones carry it
        let pp = LstmSeqPush { s0: s0 as u32, ns: n as u32, init: if s0 == 0 { p.init } else { 0 }, ..p };
        let lab = if ns < t { format!("{label}#{part}") } else { label.to_string() };
        b.op(&lab, &s, &pp, [p.B.div_ceil(s.SEQ), 2, 1], &[Bind::r(0, z), Bind::r(1, whh), Bind::rw(2, h), Bind::rw(3, c), Bind::w(4, out)], step(n))?;
        s0 += n;
        part += 1;
    }
    Ok(())
}

// ------------------------------------------------------------------------------------ K15, K18-K20 (LMs)

/// K15's pre-flight rate: twice the device's blocked-WMMA rate (on the 860M 0.6 TFLOP/s, half the
/// slowest K15 dispatch MEASURED at the model's shapes, 1.16 to 1.6 TFLOP/s).
fn i8_flops(rt: &crate::plan::Rates) -> f64 { 2.0 * rt.blk_flops }

/// K15: C = (A . Wq^T) * scale (+ R), A f16 M x K (lda), Wq int8 rows N x K with f32 scales (the blob's
/// I8Rows bytes: `w` the int8 part, `scale` the scales), C f32/f16 (ldc), R f32 (ldr). Split along M,
/// then N, under half the pre-flight cap (a row's and a column's bits do not depend on the dispatch).
#[allow(clippy::too_many_arguments)]
pub fn gemm_i8(b: &mut Builder, label: &str, s: GemmI8Spec, p: GemmI8Push, a: T, w: T, scale: T, c: T, res: Option<T>) -> Result<(), Error> {
    if s.WG_X != s.SG * s.SGM * s.SGN { return Err(Error::Plan(format!("{label}: WG_X must be SG * SGM * SGN"))); }
    if p.K % 16 != 0 || p.M == 0 || p.N == 0 { return Err(Error::Plan(format!("{label}: int8 GEMM needs K % 16 == 0 and a non-empty shape"))); }
    if s.HAS_RES != res.is_some() { return Err(Error::Plan(format!("{label}: res binding disagrees with spec"))); }
    let (bm, bn) = ((s.SGM * s.WM * 16) as u64, (s.SGN * s.WN * 16) as u64);
    let kp = s.KSTEPS as u64 * 16 + 8;
    let shared = (bm + bn) * kp * 2 + if s.DIRECT_C { 4 } else { bm * bn * 4 };
    if shared > SHARED_MAX { return Err(Error::Plan(format!("{label}: K15 needs {shared} bytes of shared memory"))); }
    let (m, n, k) = (p.M as u64, p.N as u64, p.K as u64);
    if s.DIRECT_C && (!s.OUT_F32 || m % bm != 0 || n % bn != 0) { return Err(Error::Plan(format!("{label}: DIRECT_C needs f32 C and full {bm}x{bn} tiles (M {m}, N {n})"))); }
    need(b, label, a, extent(&[(m, p.lda as u64)], k) * 2)?;
    need(b, label, w, n * k)?;
    need(b, label, scale, n * 4)?;
    need(b, label, c, extent(&[(m, p.ldc as u64)], n) * e(s.OUT_F32))?;
    if let Some(r) = res { need(b, label, r, extent(&[(m, p.ldr as u64)], n) * 4)?; }
    let kpad = k.div_ceil(16 * s.KSTEPS as u64) * 16 * s.KSTEPS as u64;
    let rt = b.rates;
    let rate = i8_flops(&rt);
    let t_of = |rows: u64, cols: u64| 2.0 * (rows * cols * kpad) as f64 / rate + ((rows * k * 2 + cols * k + rows * cols * 4) as f64) / rt.bytes_per_s;
    let cap = crate::plan::OP_EST_CAP_MS * 0.5e-3;
    let mut rows = m.div_ceil(bm) * bm;
    let mut cols = n.div_ceil(bn) * bn;
    while rows > bm && t_of(rows, cols) > cap { rows = (rows / 2).div_ceil(bm) * bm; }
    let rows = b.aligned_chunk(rows, m, bm, &[p.lda as u64 * 2, p.ldc as u64 * e(s.OUT_F32), p.ldr as u64 * 4]);
    while cols > bn && t_of(rows, cols) > cap { cols = (cols / 2).div_ceil(bn) * bn; }
    let cols = b.aligned_chunk(cols, n, bn, &[k, e(s.OUT_F32), 4]);
    let split = rows < m || cols < n;
    let mut part = 0;
    let mut r0 = 0u64;
    while r0 < m {
        let mr = rows.min(m - r0);
        let mut c0 = 0u64;
        while c0 < n {
            let nc = cols.min(n - c0);
            let mut pp = p;
            pp.M = mr as u32;
            pp.N = nc as u32;
            let mut binds = vec![Bind::r(0, a).at(r0 * p.lda as u64 * 2, 0), Bind::r(1, w).at(c0 * k, nc * k), Bind::w(2, c).at((r0 * p.ldc as u64 + c0) * e(s.OUT_F32), 0), Bind::r(3, scale).at(c0 * 4, nc * 4)];
            if let Some(r) = res { binds.push(Bind::r(4, r).at((r0 * p.ldr as u64 + c0) * 4, 0)); }
            let lab = if split { format!("{label}#{part}") } else { label.to_string() };
            b.op(&lab, &s, &pp, [mr.div_ceil(bm) as u32, nc.div_ceil(bn) as u32, 1], &binds, t_of(mr, nc))?;
            part += 1;
            c0 += nc;
        }
        r0 += mr;
    }
    Ok(())
}

/// K19: causal GQA attention of `rows` rows (query heads `heads`, KV heads p.HKV, heads % HKV == 0,
/// G = heads / HKV) over a single-sequence cache [CTX, HKV, D]; rowlen u32 per row.
#[allow(clippy::too_many_arguments)]
pub fn attn_gqa(b: &mut Builder, label: &str, s: AttnGqaSpec, p: AttnGqaPush, rows: u32, heads: u32, q: T, kc: T, vc: T, o: T, rowlen: T) -> Result<(), Error> {
    attn_gqa_slotted(b, label, s, p, rows, heads, q, kc, vc, o, rowlen, None)
}

/// K19 over a cache of several sequences: with `kbase` (u32 per row, SLOTTED), row r's keys are cache
/// rows kbase[r] .. kbase[r] + len[r] of kc / vc, which then hold p.CTX rows in all.
#[allow(clippy::too_many_arguments)]
pub fn attn_gqa_slotted(b: &mut Builder, label: &str, s: AttnGqaSpec, p: AttnGqaPush, rows: u32, heads: u32, q: T, kc: T, vc: T, o: T, rowlen: T, kbase: Option<T>) -> Result<(), Error> {
    if s.SLOTTED != kbase.is_some() { return Err(Error::Plan(format!("{label}: SLOTTED and kbase disagree"))); }
    if s.MAXCH * s.CH < p.CTX { return Err(Error::Plan(format!("{label}: MAXCH * CH < CTX"))); }
    if p.HKV == 0 || heads % p.HKV != 0 || s.G != heads / p.HKV { return Err(Error::Plan(format!("{label}: G must be heads / HKV"))); }
    let (r, h, hk, d, ctx) = (rows as u64, heads as u64, p.HKV as u64, s.D as u64, p.CTX as u64);
    let ei = e(s.IN_F32);
    need(b, label, q, extent(&[(r, p.q_st as u64), (h, d)], d) * ei)?;
    need(b, label, kc, ctx * hk * d * ei)?;
    need(b, label, vc, ctx * hk * d * ei)?;
    need(b, label, o, extent(&[(r, p.o_st as u64), (h, d)], d) * e(s.OUT_F32))?;
    need(b, label, rowlen, r * 4)?;
    // the estimate assumes every row attends the whole cache (the pessimistic bound of a chunk); rows
    // split under half the pre-flight cap (a row's bits depend only on its own keys)
    let rt = b.rates;
    let t_of = |n: u64| rt.est((n * h * ctx * (4 * d + 30)) as f64, (n * hk * ctx * d * 4) as f64);
    let cap = crate::plan::OP_EST_CAP_MS * 0.5e-3;
    let mut per = r;
    while per > 1 && t_of(per) > cap { per = per.div_ceil(2); }
    let per = b.aligned_chunk(per, r, 1, &[p.q_st as u64 * ei, p.o_st as u64 * e(s.OUT_F32), 4]);
    let (eo, mut r0, mut part) = (e(s.OUT_F32), 0u64, 0);
    while r0 < r {
        let n = per.min(r - r0);
        let mut binds = vec![Bind::r(0, q).at(r0 * p.q_st as u64 * ei, 0), Bind::r(1, kc), Bind::r(2, vc), Bind::w(3, o).at(r0 * p.o_st as u64 * eo, 0), Bind::r(4, rowlen).at(r0 * 4, n * 4)];
        if let Some(t) = kbase { binds.push(Bind::r(5, t).at(r0 * 4, n * 4)); }
        let lab = if per < r { format!("{label}#{part}") } else { label.to_string() };
        b.op(&lab, &s, &p, [n as u32, heads, 1], &binds, t_of(n))?;
        r0 += n;
        part += 1;
    }
    Ok(())
}

/// K20 RMSNORM: rows of p.W f32 (ldi) to f16/f32 (ldo), weight g f32 [W].
pub fn rmsnorm(b: &mut Builder, label: &str, out_f32: bool, p: LmGluePush, x: T, y: T, g: T) -> Result<(), Error> {
    let (r, w) = (p.rows as u64, p.W as u64);
    need(b, label, x, extent(&[(r, p.ldi as u64)], w) * 4)?;
    need(b, label, y, extent(&[(r, p.ldo as u64)], w) * e(out_f32))?;
    need(b, label, g, w * 4)?;
    let gx = p.rows.min(65535);
    b.op(label, &LmGlueSpec { MODE: 0, OUT_F32: out_f32 }, &p, [gx, p.rows.div_ceil(gx), 1], &[Bind::r(0, x), Bind::w(1, y), Bind::r(2, g)], b.rates.est((r * w * 6) as f64, (r * w * 8) as f64))
}

/// K20 ROPE_KV: fused q|k|v rows f32 [rows, QW + 2 KW] (ldi) -> rotated q f16 [rows, QW] (ldo), the
/// rotated k and the v of row r into cache row pos[r] of kc / vc [ctx, KW] f16; table [ctx, 64] f32.
#[allow(clippy::too_many_arguments)]
pub fn rope_kv(b: &mut Builder, label: &str, p: LmGluePush, ctx: u32, qkv: T, q: T, table: T, pos: T, kc: T, vc: T) -> Result<(), Error> {
    let (r, cols) = (p.rows as u64, (p.QW + 2 * p.KW) as u64);
    if p.QW % 64 != 0 || p.KW % 64 != 0 { return Err(Error::Plan(format!("{label}: heads of 64"))); }
    need(b, label, qkv, extent(&[(r, p.ldi as u64)], cols) * 4)?;
    need(b, label, q, extent(&[(r, p.ldo as u64)], p.QW as u64) * 2)?;
    need(b, label, table, ctx as u64 * 64 * 4)?;
    need(b, label, pos, r * 4)?;
    need(b, label, kc, ctx as u64 * p.KW as u64 * 2)?;
    need(b, label, vc, ctx as u64 * p.KW as u64 * 2)?;
    let binds = [Bind::r(0, qkv), Bind::w(1, q), Bind::r(2, table), Bind::r(3, pos), Bind::w(4, kc), Bind::w(5, vc)];
    b.op(label, &LmGlueSpec { MODE: 1, OUT_F32: false }, &p, grid1d(r * cols), &binds, b.rates.est((r * cols * 4) as f64, (r * cols * 8) as f64))
}

/// K20 SWIGLU: gate|up rows f32 [rows, 2 W] (ldi) -> silu(gate) * up, f16 [rows, W] (ldo).
pub fn swiglu(b: &mut Builder, label: &str, p: LmGluePush, gu: T, y: T) -> Result<(), Error> { swiglu_to(b, label, false, p, gu, y) }

/// K20 SWIGLU with f16 (`out_f32` false) or f32 output.
pub fn swiglu_to(b: &mut Builder, label: &str, out_f32: bool, p: LmGluePush, gu: T, y: T) -> Result<(), Error> {
    let (r, w) = (p.rows as u64, p.W as u64);
    need(b, label, gu, extent(&[(r, p.ldi as u64)], 2 * w) * 4)?;
    need(b, label, y, extent(&[(r, p.ldo as u64)], w) * e(out_f32))?;
    b.op(label, &LmGlueSpec { MODE: 2, OUT_F32: out_f32 }, &p, grid1d(r * w), &[Bind::r(0, gu), Bind::w(1, y)], b.rates.est((r * w * 40) as f64, (r * w * 10) as f64))
}

/// K18's pre-flight rate: the device's K1 GEMM rate (on the 860M 0.1 TFLOP/s, ESTIMATED and kept low:
/// a 16-row tile on the whole cache estimates 6.7 ms; MEASURED dispatches stay under 2.4 ms).
fn flash_flops(rt: &crate::plan::Rates) -> f64 { rt.gemm_flops }

/// K18 attn_flash: causal GQA attention of a prefill chunk (rows % 16 == 0, heads = p.HKV * G) over a
/// single-sequence cache [CTX, HKV, 64] on the matrix units; rowlen u32 per row. Split by 16-row tiles
/// under half the pre-flight cap, at K15's rate on the whole cache (a row's bits depend only on its keys).
#[allow(clippy::too_many_arguments)]
pub fn attn_flash(b: &mut Builder, label: &str, s: AttnFlashSpec, p: AttnFlashPush, heads: u32, q: T, kc: T, vc: T, o: T, rowlen: T) -> Result<(), Error> {
    let gh = if s.GH == 0 { s.G } else { s.GH };
    if s.WG_X != s.SG * s.G || p.HKV * gh != heads || gh % s.G != 0 { return Err(Error::Plan(format!("{label}: WG_X = SG * G, heads = HKV * GH and G divides GH"))); }
    if s.D != 64 && s.D != 128 && s.D != 256 { return Err(Error::Plan(format!("{label}: heads of 64, 128 or 256"))); }
    if p.R == 0 || p.R % 16 != 0 { return Err(Error::Plan(format!("{label}: rows {} not a multiple of 16", p.R))); }
    let (r, h, hk, ctx, dd) = (p.R as u64, heads as u64, p.HKV as u64, p.CTX as u64, s.D as u64);
    need(b, label, q, extent(&[(r, p.q_st as u64), (h, dd)], dd) * 2)?;
    need(b, label, kc, ctx * hk * dd * 2)?;
    need(b, label, vc, ctx * hk * dd * 2)?;
    need(b, label, o, extent(&[(r, p.o_st as u64), (h, dd)], dd) * e(s.OUT_F32))?;
    need(b, label, rowlen, r * 4)?;
    let rt = b.rates;
    // a KV head's keys are staged once per workgroup: GH / G times per tile
    let t_of = |n: u64| (n * h * ctx * dd * 4) as f64 / flash_flops(&rt) + (n.div_ceil(16) * hk * (gh / s.G) as u64 * ctx * dd * 4) as f64 / rt.bytes_per_s;
    let cap = crate::plan::OP_EST_CAP_MS * 0.5e-3;
    let mut per = r;
    while per > 16 && t_of(per) > cap { per = (per / 2).div_ceil(16) * 16; }
    let per = b.aligned_chunk(per, r, 16, &[p.q_st as u64 * 2, p.o_st as u64 * e(s.OUT_F32), 4]);
    // a tile still over the cap (heads of 128) splits by whole KV heads: the bindings of q, o, kc and
    // vc start at the part's first head, so the kernel's head indices stay part-relative and no bit moves
    let mut kv_per = hk;
    while kv_per > 1 && t_of(per) * kv_per as f64 / hk as f64 > cap { kv_per = kv_per.div_ceil(2); }
    let (eo, mut r0, mut part) = (e(s.OUT_F32), 0u64, 0);
    while r0 < r {
        let n = per.min(r - r0);
        let mut pp = p;
        pp.R = n as u32;
        let mut k0 = 0u64;
        while k0 < hk {
            let kn = kv_per.min(hk - k0);
            let h0 = k0 * gh as u64;
            let binds = [Bind::r(0, q).at((r0 * p.q_st as u64 + h0 * dd) * 2, 0), Bind::r(1, kc).at(k0 * dd * 2, 0), Bind::r(2, vc).at(k0 * dd * 2, 0),
                Bind::w(3, o).at((r0 * p.o_st as u64 + h0 * dd) * eo, 0), Bind::r(4, rowlen).at(r0 * 4, n * 4)];
            let lab = if per < r || kv_per < hk { format!("{label}#{part}") } else { label.to_string() };
            b.op(&lab, &s, &pp, [(n / 16) as u32, (kn * gh as u64 / s.G as u64) as u32, 1], &binds, t_of(n) * kn as f64 / hk as f64)?;
            k0 += kn;
            part += 1;
        }
        r0 += n;
    }
    Ok(())
}

/// K21 QKN_ROPE (Qwen3-TTS): fused q|k|v rows f32 [rows, (HQ + 2 HKV) D] (ldi) -> per-head RMSNorm
/// (g: q weights [D] then k weights [D], f32) and RoPE (table [*, D] f32 at pos[r]) of q into q16
/// [rows, HQ D] (ldo), of k into cache row pos[rows + r] of kc, v copied into vc ([*, HKV D] f16).
#[allow(clippy::too_many_arguments)]
pub fn tts_qkn(b: &mut Builder, label: &str, p: TtsPush, d: u32, f32_out: bool, cache_rows: u64, table_rows: u64, qkv: T, q: T, g: T, pos: T, kc: T, vc: T, table: T) -> Result<(), Error> {
    let (r, dd) = (p.rows as u64, d as u64);
    let eo = if f32_out { 4 } else { 2 };
    let heads = (p.HQ + 2 * p.HKV) as u64;
    need(b, label, qkv, extent(&[(r, p.ldi as u64)], heads * dd) * 4)?;
    need(b, label, q, extent(&[(r, p.ldo as u64)], p.HQ as u64 * dd) * eo)?;
    need(b, label, g, 2 * dd * 4)?;
    need(b, label, pos, 2 * r * 4)?;
    need(b, label, kc, cache_rows * p.HKV as u64 * dd * eo)?;
    need(b, label, vc, cache_rows * p.HKV as u64 * dd * eo)?;
    need(b, label, table, table_rows * dd * 4)?;
    let binds = [Bind::r(0, qkv), Bind::w(1, q), Bind::r(2, g), Bind::r(3, pos), Bind::w(4, kc), Bind::w(5, vc), Bind::r(6, table)];
    b.op(label, &TtsSpec { WG_X: d, MODE: 0, D: d, F32_OUT: f32_out }, &p, [p.rows, heads as u32, 1], &binds, b.rates.est((r * heads * dd * 12) as f64, (r * heads * dd * 8) as f64))
}

/// K21 SAMPLE (Qwen3-TTS): one code per row from f32 logits [rows, V] (ldi), its id into codes
/// [rows, ldc] at gcol and the history bitmap hist [rows, 128] u32, its embedding (row tab + id of the
/// f16 table emb [*, W]) into xo [rows, W] f32 and the frame sum acc (acc_init, trail [rows, W] f32).
#[allow(clippy::too_many_arguments)]
pub fn tts_sample(b: &mut Builder, label: &str, p: TtsPush, emb_rows: u64, logits: T, rowp: T, hist: T, codes: T, emb: T, xo: T, acc: T, trail: T) -> Result<(), Error> {
    let r = p.rows as u64;
    if p.V > 4096 || p.topk > 64 { return Err(Error::Plan(format!("{label}: V <= 4096 and top-k <= 64"))); }
    need(b, label, logits, extent(&[(r, p.ldi as u64)], p.V as u64) * 4)?;
    need(b, label, rowp, r * 16)?;
    need(b, label, hist, r * 128 * 4)?;
    need(b, label, codes, extent(&[(r, p.ldc as u64)], p.gcol as u64 + 1) * 4)?;
    need(b, label, emb, emb_rows * p.W as u64 * 2)?;
    if emb_rows < p.tab as u64 + p.V as u64 { return Err(Error::Plan(format!("{label}: table rows {emb_rows} < tab + V"))); }
    need(b, label, xo, r * p.W as u64 * 4)?;
    need(b, label, acc, r * p.W as u64 * 4)?;
    need(b, label, trail, r * p.W as u64 * 4)?;
    let binds = [Bind::r(0, logits), Bind::r(7, rowp), Bind::rw(8, hist), Bind::w(9, codes), Bind::r(10, emb), Bind::w(11, xo), Bind::rw(12, acc), Bind::r(13, trail)];
    let k = p.topk.max(1) as u64;
    b.op(label, &TtsSpec { WG_X: 256, MODE: 1, D: 128, F32_OUT: false }, &p, [p.rows, 1, 1], &binds, b.rates.est((r * p.V as u64 * k * 6) as f64, (r * p.V as u64 * 4 * k + r * p.W as u64 * 14) as f64))
}

/// K21 SNAKE: SnakeBeta over rows x W f32 (row stride W) with g = exp(alpha) [W] then
/// 1 / (exp(beta) + 1e-9) [W]: y = x + ib * sin(x * a)^2, f32.
pub fn tts_snake(b: &mut Builder, label: &str, rows: u32, w: u32, x: T, g: T, y: T) -> Result<(), Error> {
    let n = rows as u64 * w as u64;
    need(b, label, x, n * 4)?;
    need(b, label, y, n * 4)?;
    need(b, label, g, 2 * w as u64 * 4)?;
    // split by rows under half the pre-flight cap (an element's bits do not depend on the split)
    let rt = b.rates;
    let t_of = |r: u64| rt.est((r * w as u64 * 40) as f64, (r * w as u64 * 8) as f64);
    let cap = crate::plan::OP_EST_CAP_MS * 0.5e-3;
    let mut per = rows as u64;
    while per > 1 && t_of(per) > cap { per = per.div_ceil(2); }
    let per = b.aligned_chunk(per, rows as u64, 1, &[w as u64 * 4]);
    let (mut r0, mut part) = (0u64, 0);
    while r0 < rows as u64 {
        let m = per.min(rows as u64 - r0);
        let p = TtsPush { rows: m as u32, W: w, ..Default::default() };
        let o = r0 * w as u64 * 4;
        let lab = if per < rows as u64 { format!("{label}#{part}") } else { label.to_string() };
        b.op(&lab, &TtsSpec { WG_X: 256, MODE: 2, D: 128, F32_OUT: false }, &p, grid1d(m * w as u64), &[Bind::r(0, x).at(o, m * w as u64 * 4), Bind::r(2, g), Bind::w(11, y).at(o, m * w as u64 * 4)], t_of(m))?;
        r0 += m;
        part += 1;
    }
    Ok(())
}

/// K22's arguments shared by its modes (kernels/hybrid.comp); unused fields 0.
fn hy(rows: u32) -> HybridPush { HybridPush { rows, ..Default::default() } }

/// K22 QKN_PART (Qwen3.5 gated attention): fused rows f32 [rows, ldi] holding q [HQ D] | k [HKV D] |
/// v [HKV D] -> per-head RMSNorm (g: q weights [D] then k weights [D]) and RoPE on the first `rd` dims
/// (table [*, rd] f32 at pos[r]) of q into q16 [rows, HQ D] (ldo), of k into cache row pos[rows + r]
/// of kc, v into vc ([cache_rows, HKV D] f16).
#[allow(clippy::too_many_arguments)]
pub fn hybrid_qkn(b: &mut Builder, label: &str, rows: u32, hq: u32, hkv: u32, d: u32, rd: u32, ldi: u32, ldo: u32, eps: f32, cache_rows: u64, qkv: T, q: T, g: T, pos: T, kc: T, vc: T, table: T) -> Result<(), Error> {
    let (r, dd) = (rows as u64, d as u64);
    if rd % 2 != 0 || rd > d || d > 256 { return Err(Error::Plan(format!("{label}: rotary dims {rd} of heads {d}"))); }
    let heads = (hq + 2 * hkv) as u64;
    need(b, label, qkv, extent(&[(r, ldi as u64)], heads * dd) * 4)?;
    need(b, label, q, extent(&[(r, ldo as u64)], hq as u64 * dd) * 2)?;
    need(b, label, g, 2 * dd * 4)?;
    need(b, label, pos, 2 * r * 4)?;
    need(b, label, kc, cache_rows * hkv as u64 * dd * 2)?;
    need(b, label, vc, cache_rows * hkv as u64 * dd * 2)?;
    need(b, label, table, cache_rows * rd as u64 * 4)?;
    let p = HybridPush { HQ: hq, HKV: hkv, ldi, ldo, eps, ..hy(rows) };
    let binds = [Bind::r(0, qkv), Bind::w(1, q), Bind::r(2, g), Bind::r(3, pos), Bind::w(4, kc), Bind::w(5, vc), Bind::r(6, table)];
    b.op(label, &HybridSpec { WG_X: d, MODE: 0, D: d, RD: rd }, &p, [rows, heads as u32, 1], &binds, b.rates.est((r * heads * dd * 12) as f64, (r * heads * dd * 8) as f64))
}

/// K22 GATE: o16 = att * sigmoid(gate) over rows x w (att f16 and o16 at row stride ld; gate at column
/// `off` of the f32 rows of qkv, stride ldi).
#[allow(clippy::too_many_arguments)]
pub fn hybrid_gate(b: &mut Builder, label: &str, rows: u32, w: u32, ld: u32, ldi: u32, off: u32, qkv: T, att: T, o: T) -> Result<(), Error> {
    let r = rows as u64;
    need(b, label, qkv, extent(&[(r, ldi as u64)], (off + w) as u64) * 4)?;
    need(b, label, att, extent(&[(r, ld as u64)], w as u64) * 2)?;
    need(b, label, o, extent(&[(r, ld as u64)], w as u64) * 2)?;
    let p = HybridPush { HQ: w, HKV: 0, ldi, ldo: ld, off, ..hy(rows) };
    b.op(label, &HybridSpec { WG_X: 256, MODE: 1, D: 1, RD: 0 }, &p, grid1d(r * w as u64), &[Bind::r(0, qkv), Bind::w(1, o), Bind::r(9, att)], b.rates.est((r * w as u64 * 30) as f64, (r * w as u64 * 8) as f64))
}

/// Gated DeltaNet geometry: c conv channels (q | k | v), nk key heads, nv value heads (of 128).
#[derive(Clone, Copy, Debug)]
pub struct DeltaNet { pub c: u32, pub nk: u32, pub nv: u32, pub ctx: u32 }

/// K22 DN_CONV: projection rows f32 (ldi; channels at 0, b and a at `off`) -> conv, silu, l2norm and
/// beta / decay rows f32 [rows, c + 2 nv] (ldo). g: conv weights [c][4], A_log [nv], dt_bias [nv];
/// cs: the conv state [3][c] f32.
#[allow(clippy::too_many_arguments)]
pub fn dn_conv(b: &mut Builder, label: &str, n: DeltaNet, rows: u32, ldi: u32, off: u32, ldo: u32, x: T, y: T, g: T, pos: T, cs: T) -> Result<(), Error> {
    let r = rows as u64;
    if n.c % 128 != 0 || n.nv > 128 || 2 * n.nk * 128 > n.c { return Err(Error::Plan(format!("{label}: channels {} of heads of 128", n.c))); }
    need(b, label, x, extent(&[(r, ldi as u64)], (off + 2 * n.nv) as u64) * 4)?;
    need(b, label, y, extent(&[(r, ldo as u64)], (n.c + 2 * n.nv) as u64) * 4)?;
    need(b, label, g, (4 * n.c + 2 * n.nv) as u64 * 4)?;
    need(b, label, pos, r * 4)?;
    need(b, label, cs, 3 * n.c as u64 * 4)?;
    let p = HybridPush { ldi, ldo, off, CTX: n.ctx, C: n.c, NK: n.nk, NV: n.nv, qdiv: (128f64).sqrt() as f32, ..hy(rows) };
    let binds = [Bind::r(0, x), Bind::w(1, y), Bind::r(2, g), Bind::r(3, pos), Bind::r(8, cs)];
    b.op(label, &HybridSpec { WG_X: 128, MODE: 2, D: 128, RD: 0 }, &p, [rows, n.c / 128 + 1, 1], &binds, b.rates.est((r * n.c as u64 * 40) as f64, (r * n.c as u64 * 24) as f64))
}

/// K22 DN_STATE: the conv state cs [3][c] after the chunk's valid rows of x (ldi), in place.
pub fn dn_state(b: &mut Builder, label: &str, n: DeltaNet, rows: u32, ldi: u32, x: T, pos: T, cs: T) -> Result<(), Error> {
    let r = rows as u64;
    need(b, label, x, extent(&[(r, ldi as u64)], n.c as u64) * 4)?;
    need(b, label, pos, r * 4)?;
    need(b, label, cs, 3 * n.c as u64 * 4)?;
    let p = HybridPush { ldi, CTX: n.ctx, C: n.c, ..hy(rows) };
    b.op(label, &HybridSpec { WG_X: 256, MODE: 3, D: 1, RD: 0 }, &p, grid1d(n.c as u64), &[Bind::r(0, x), Bind::r(3, pos), Bind::rw(8, cs)], b.rates.est((n.c as u64 * 8) as f64, (n.c as u64 * 32 + r * 4 * n.c as u64 / 64) as f64))
}

/// K22 DN_SCAN: the gated delta rule over the rows of x (DN_CONV's rows, ldi) in order, from and into
/// the state st [nv][128][128] f32; out f32 [rows, nv 128] (ldo). Not split: rows are sequential.
#[allow(clippy::too_many_arguments)]
pub fn dn_scan(b: &mut Builder, label: &str, n: DeltaNet, rows: u32, ldi: u32, ldo: u32, x: T, pos: T, st: T, y: T) -> Result<(), Error> {
    let r = rows as u64;
    if n.nv % n.nk != 0 { return Err(Error::Plan(format!("{label}: value heads {} over key heads {}", n.nv, n.nk))); }
    need(b, label, x, extent(&[(r, ldi as u64)], (n.c + 2 * n.nv) as u64) * 4)?;
    need(b, label, pos, r * 4)?;
    need(b, label, st, n.nv as u64 * 128 * 128 * 4)?;
    need(b, label, y, extent(&[(r, ldo as u64)], n.nv as u64 * 128) * 4)?;
    // latency-bound: a row is a dependent chain of two lane sums and the shuffles (ESTIMATED 5x its flops)
    let rt = b.rates;
    let t_of = |m: u64| rt.est(5.0 * (m * n.nv as u64 * 128 * 128 * 6) as f64, (n.nv as u64 * 128 * 128 * 8 + m * (n.c as u64 + n.nv as u64 * 128) * 4) as f64);
    // split by rows into dispatches in order: the state carries between them in memory, and a part
    // after the first never sees pos 0 at its row 0, so no bit moves
    let cap = crate::plan::OP_EST_CAP_MS * 0.5e-3;
    let mut per = r;
    while per > 16 && t_of(per) > cap { per = (per / 2).div_ceil(16) * 16; }
    let per = b.aligned_chunk(per, r, 16, &[ldi as u64 * 4, ldo as u64 * 4, 4]);
    let (mut r0, mut part) = (0u64, 0);
    while r0 < r {
        let m = per.min(r - r0);
        let p = HybridPush { ldi, ldo, CTX: n.ctx, C: n.c, NK: n.nk, NV: n.nv, ..hy(m as u32) };
        let lab = if per < r { format!("{label}#{part}") } else { label.to_string() };
        b.op(&lab, &HybridSpec { WG_X: 256, MODE: 4, D: 128, RD: 0 }, &p, [n.nv * 2, 1, 1],
            &[Bind::r(0, x).at(r0 * ldi as u64 * 4, 0), Bind::r(3, pos).at(r0 * 4, m * 4), Bind::rw(4, st), Bind::w(1, y).at(r0 * ldo as u64 * 4, 0)], t_of(m))?;
        r0 += m;
        part += 1;
    }
    Ok(())
}

/// K22 DN_NORM: HF RMSNormGated of rows f32 [rows, nv 128] (ldi) per value head, weight g [128], times
/// silu(z), z at column `off` of zr (ld2); f16 out (ldo).
#[allow(clippy::too_many_arguments)]
pub fn dn_norm(b: &mut Builder, label: &str, rows: u32, nv: u32, ldi: u32, ldo: u32, ld2: u32, off: u32, eps: f32, x: T, zr: T, g: T, y: T) -> Result<(), Error> {
    let (r, w) = (rows as u64, nv as u64 * 128);
    need(b, label, x, extent(&[(r, ldi as u64)], w) * 4)?;
    need(b, label, zr, extent(&[(r, ld2 as u64)], off as u64 + w) * 4)?;
    need(b, label, g, 128 * 4)?;
    need(b, label, y, extent(&[(r, ldo as u64)], w) * 2)?;
    let p = HybridPush { ldi, ldo, ld2, off, eps, NV: nv, ..hy(rows) };
    b.op(label, &HybridSpec { WG_X: 128, MODE: 5, D: 128, RD: 0 }, &p, [rows, nv, 1], &[Bind::r(0, x), Bind::w(1, y), Bind::r(2, g), Bind::r(7, zr)], b.rates.est((r * w * 40) as f64, (r * w * 10) as f64))
}
}
