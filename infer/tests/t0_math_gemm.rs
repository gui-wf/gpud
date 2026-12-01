//! T0, part 1: the own math functions (through the eltwise kernel), K1 gemm_wmma, K2 gemm_fma and
//! K3 gemv_rows against the f64 oracle, with batch-invariance checks and mutation controls.
mod common;
use common::*;
use spirivia_infer::oracle::{self as o, Epi};
use spirivia_infer::ops::{self, GemmKernel};
use spirivia_infer::plan::{Builder, Kind};
use spirivia_infer::vk::*;
use spirivia_infer::blob;
use spirivia_infer::caps::Flavor;

/// Worst |gpu - ref| / bound; panics (naming the element) above 1.
fn check(name: &str, gpu: &[f32], refv: &[f64], bound: &[f64]) -> f64 { check_x(name, gpu, refv, bound, None) }

fn check_x(name: &str, gpu: &[f32], refv: &[f64], bound: &[f64], xs: Option<&[f32]>) -> f64 {
    let mut worst: f64 = 0.0;
    for i in 0..gpu.len() {
        let (g, r) = (gpu[i] as f64, refv[i]);
        if r.is_nan() { assert!(g.is_nan(), "{name}[{i}]: expected NaN, got {g}"); continue; }
        if r.is_infinite() { assert_eq!(g, r, "{name}[{i}]"); continue; }
        let q = (g - r).abs() / bound[i].max(1e-300);
        assert!(q <= 1.0, "{name}[{i}]: x {:?} gpu {g:e} ref {r:e} err {:e} bound {:e}", xs.map(|x| x[i]), (g - r).abs(), bound[i]);
        worst = worst.max(q);
    }
    eprintln!("{name}: worst error / bound = {worst:.3}");
    worst
}

fn unary_inputs(op: u32) -> Vec<f32> {
    let mut v: Vec<f32> = vec![0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 2.0, 1e-30, -1e-30, f32::from_bits(1), f32::from_bits(0x8000_0001), f32::from_bits(0x007f_ffff), 1e-7, -1e-7];
    let mut r = Rng(op as u64 + 1);
    let range: f64 = match op { 0 => 87.0, 1 => 0.0, 4 | 5 => 100.0, _ => 12.0 };
    for _ in 0..4000 { v.push(r.sym(range) as f32); }
    for _ in 0..1000 { v.push(r.sym(1.0) as f32); }
    if op == 0 { for x in [-87.5f32, -100.0, -103.0, -103.9, 88.7, 88.72, -0.0] { v.push(x); } }
    if op == 1 {
        v.clear();
        for e in -149..128 { v.push(2f32.powi(e)); v.push(2f32.powi(e) * 1.37); }
        for _ in 0..4000 { v.push((r.unif() * 4.0) as f32); }
        for x in [0.0f32, -1.0, f32::INFINITY] { v.push(x); }
    }
    if op == 4 || op == 5 { for k in 1..60 { let x = k as f64 * std::f64::consts::FRAC_PI_2; v.push(x as f32); v.push(-x as f32); } v.push(8000.0); v.push(-8191.0); }
    v.push(f32::NAN);
    if op != 1 { v.push(f32::INFINITY); v.push(f32::NEG_INFINITY); }
    v
}

fn unary_ref(op: u32, x: f64) -> f64 {
    match op {
        0 => x.exp(),
        1 => if x < 0.0 { f64::NAN } else { x.ln() },
        2 => libm::erf(x),
        3 => x.tanh(),
        4 => if x.is_infinite() { f64::NAN } else { x.sin() },
        5 => if x.is_infinite() { f64::NAN } else { x.cos() },
        6 => o::act(o::ACT_GELU_ERF, x),
        7 => o::act(o::ACT_SILU, x),
        8 => o::act(o::ACT_SIGMOID, x),
        9 => x.max(0.0),
        10 => o::act(o::ACT_GELU_TANH, x),
        _ => unreachable!(),
    }
}

/// Bound for each own function: FN_ULPS ulps of the f32 result; sin/cos add the reduction's absolute
/// term; the activations add the input-relative term of `oracle::act_err`.
fn unary_bound(op: u32, x: f64, y: f64) -> f64 {
    let ulps = o::FN_ULPS * o::ulp32(y);
    match op {
        4 | 5 => ulps + o::SINCOS_ABS * (1.0 + x.abs() / 8192.0),
        6 => o::act_err(o::ACT_GELU_ERF, x) + ulps,
        7 => o::act_err(o::ACT_SILU, x) + ulps,
        10 => o::act_err(o::ACT_GELU_TANH, x) + ulps,
        9 => 0.0,
        _ => ulps,
    }
}

#[test]
fn own_math_functions() {
    let mut dev = open();
    for op in 0u32..=10 {
        let x = unary_inputs(op);
        let n = x.len() as u32;
        let mut b = Builder::new().aligned_for(&dev);
        let a = b.tensor("x", Kind::Input, n as u64 * 4);
        let y = b.tensor("y", Kind::Output, n as u64 * 4);
        ops::forced::eltwise(&mut b, "unary", EltwiseSpec { OP: op, IN_F32: true, OUT_F32: true }, EltwisePush { n, ..Default::default() }, a, None, y).unwrap();
        let (p, _) = build_run(&mut dev, b, |d, p| p.write(d, a, 0, &f32s(&x)).unwrap());
        let g = as_f32(&p.read(&mut dev, y, 0, n as u64 * 4).unwrap());
        // the reference is evaluated at the f32 input and rounded to f32 (subnormal results flush
        // where f32 cannot hold them, which is what the device must produce). A device that does not
        // preserve denormals (Caps flavor) may read a denormal operand of an arithmetic op as a zero of
        // its sign and flush a denormal arithmetic result to one, while moves (a function returning its
        // input unchanged) keep them: its reference is whichever of the input and output flushes the
        // device's result is nearest to, under the same bound.
        let flush = dev.caps().flavor != Flavor::Strict;
        let ftz = |v: f32| if v.is_subnormal() { f32::copysign(0.0, v) } else { v };
        let r: Vec<f64> = x.iter().zip(&g).map(|(v, gv)| {
            let exact = unary_ref(op, *v as f64) as f32;
            if !flush || exact.is_nan() { return exact as f64; }
            let daz = unary_ref(op, ftz(*v) as f64) as f32;
            let cands = [exact, ftz(exact), daz, ftz(daz)];
            let near = |c: &f32| if c.to_bits() == gv.to_bits() || *c == *gv { 0.0 } else { (*c as f64 - *gv as f64).abs() };
            *cands.iter().min_by(|a, b| near(a).total_cmp(&near(b))).unwrap() as f64
        }).collect();
        let bd: Vec<f64> = x.iter().zip(&r).map(|(v, y)| unary_bound(op, *v as f64, *y) + o::ulp32(*y) * 0.5).collect();
        check_x(&format!("fn{op}"), &g, &r, &bd, Some(&x));
        // signed zero preserved for the odd functions at -0
        if matches!(op, 2 | 3 | 4) { assert!(g[1] == 0.0 && g[1].is_sign_negative(), "fn{op}(-0) = {}", g[1]); }
        p.free(&mut dev);
    }
    assert_no_validation_messages(&dev);
}

struct GemmCase { m: usize, n: usize, k: usize, batch: usize, act: u32, bias: bool, res: bool, res_first: bool, alpha: f32 }

/// Runs one GEMM on the device; returns C (f32 view) for every batch.
#[allow(clippy::too_many_arguments)]
fn run_gemm(dev: &mut spirivia_infer::vk::Device, kern: GemmKernel, c: &GemmCase, a: &[f32], w: &[f32], bias: &[f32], res: &[f32], tiled: bool, out_f32: bool) -> Vec<f32> {
    let (m, n, k, z) = (c.m, c.n, c.k, c.batch);
    let mut b = Builder::new().aligned_for(&dev);
    let ta = b.tensor("a", Kind::Input, (z * m * k * 2) as u64);
    let wbytes = if tiled { blob::tile16(n, k, &blob::to_f16(w)).len() * 2 } else { z * n * k * 2 };
    let tw = b.tensor("w", Kind::Weight, wbytes as u64);
    let tc = b.tensor("c", Kind::Output, (z * m * n * if out_f32 { 4 } else { 2 }) as u64);
    let tb = c.bias.then(|| b.tensor("bias", Kind::Weight, (n * 4) as u64));
    let tr = c.res.then(|| b.tensor("res", Kind::Input, (z * m * n * 2) as u64));
    let p = GemmFmaPush { M: m as u32, N: n as u32, K: k as u32, lda: k as u32, ldb: k as u32, ldc: n as u32, ldr: n as u32,
        sa: (m * k) as u32, sb: if tiled { 0 } else { (n * k) as u32 }, sc: (m * n) as u32, sr: (m * n) as u32, alpha: c.alpha };
    ops::forced::gemm(&mut b, "gemm", kern, p, z as u32, ta, tw, tc, tb, tr).unwrap();
    let wb = if tiled { blob::tile16(n, k, &blob::to_f16(w)).iter().flat_map(|x| x.to_le_bytes()).collect() } else { f16s(w) };
    let (prog, _) = build_run(dev, b, |d, p| {
        p.write(d, ta, 0, &f16s(a)).unwrap();
        p.write(d, tw, 0, &wb).unwrap();
        if let Some(t) = tb { p.write(d, t, 0, &f32s(bias)).unwrap(); }
        if let Some(t) = tr { p.write(d, t, 0, &f16s(res)).unwrap(); }
    });
    let raw = prog.read(dev, tc, 0, (z * m * n * if out_f32 { 4 } else { 2 }) as u64).unwrap();
    prog.free(dev);
    if out_f32 { as_f32(&raw) } else { as_f16(&raw) }
}

fn gemm_inputs(c: &GemmCase, seed: u64, batch_w: bool) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut r = Rng(seed);
    let a = rf16(&(0..c.batch * c.m * c.k).map(|_| r.normal() as f32).collect::<Vec<_>>());
    let nw = if batch_w { c.batch } else { 1 };
    let w = rf16(&(0..nw * c.n * c.k).map(|_| (r.normal() * 0.05) as f32).collect::<Vec<_>>());
    let bias: Vec<f32> = (0..c.n).map(|_| r.sym(0.5) as f32).collect();
    let res = rf16(&(0..c.batch * c.m * c.n).map(|_| r.normal() as f32).collect::<Vec<_>>());
    (a, w, bias, res)
}

fn gemm_ref(c: &GemmCase, a: &[f32], w: &[f32], bias: &[f32], res: &[f32], zi: usize, batch_w: bool) -> (Vec<f64>, Vec<f64>) {
    let (m, n, k) = (c.m, c.n, c.k);
    let wz = if batch_w { &w[zi * n * k..(zi + 1) * n * k] } else { w };
    o::gemm(m, n, k, &a[zi * m * k..(zi + 1) * m * k], k, wz, k, c.bias.then_some(bias), c.res.then_some((&res[zi * m * n..(zi + 1) * m * n], n)),
        Epi { alpha: c.alpha as f64, act: c.act, res_first: c.res_first })
}

fn fma_spec(c: &GemmCase, parts: u32, out_f32: bool) -> GemmFmaSpec {
    GemmFmaSpec { F16_CVT: 0, GT: 0, TM: 2, TN: 2, PARTS: parts, ACT: c.act, HAS_BIAS: c.bias, HAS_RES: c.res, RES_FIRST: c.res_first, OUT_F32: out_f32, RES_F32: false, A_F32: false, B_F32: false }
}
fn wmma_spec(c: &GemmCase, parts: u32, out_f32: bool, tiled: bool) -> GemmWmmaSpec { wmma_spec_t(c, parts, out_f32, tiled, 2, 2) }
fn wmma_spec_t(c: &GemmCase, parts: u32, out_f32: bool, tiled: bool, wm: u32, wn: u32) -> GemmWmmaSpec {
    GemmWmmaSpec { WG_X: 32 * parts, SG: 32, WM: wm, WN: wn, PARTS: parts, ACT: c.act, HAS_BIAS: c.bias, HAS_RES: c.res, RES_FIRST: c.res_first, OUT_F32: out_f32, RES_F32: false, B_TILED: tiled }
}

fn bounds_out(r: &[f64], e: &[f64], out_f32: bool) -> Vec<f64> {
    r.iter().zip(e).map(|(y, e)| e + if out_f32 { o::out32(*y) } else { o::out16(y.abs() + e) }).collect()
}

#[test]
fn k2_gemm_fma_against_oracle() {
    let mut dev = open();
    let cases = [
        GemmCase { m: 37, n: 45, k: 200, batch: 2, act: o::ACT_NONE, bias: false, res: false, res_first: false, alpha: 1.0 },
        GemmCase { m: 64, n: 96, k: 129, batch: 1, act: o::ACT_GELU_ERF, bias: true, res: false, res_first: false, alpha: 0.5 },
        GemmCase { m: 50, n: 33, k: 64, batch: 1, act: o::ACT_SILU, bias: true, res: true, res_first: false, alpha: 1.0 },
        GemmCase { m: 19, n: 70, k: 300, batch: 1, act: o::ACT_RELU, bias: true, res: true, res_first: true, alpha: 1.0 },
    ];
    for (ci, c) in cases.iter().enumerate() {
        let (a, w, bias, res) = gemm_inputs(c, 10 + ci as u64, true);
        for parts in [1u32, 3] {
            for out_f32 in [false, true] {
                let g = run_gemm(&mut dev, GemmKernel::Fma(fma_spec(c, parts, out_f32)), c, &a, &w, &bias, &res, false, out_f32);
                for zi in 0..c.batch {
                    let (r, e) = gemm_ref(c, &a, &w, &bias, &res, zi, true);
                    let mn = c.m * c.n;
                    check(&format!("k2 case{ci} parts{parts} f32out={out_f32} z{zi}"), &g[zi * mn..(zi + 1) * mn], &r, &bounds_out(&r, &e, out_f32));
                }
            }
        }
    }
    assert_no_validation_messages(&dev);
}

#[test]
fn k1_gemm_wmma_against_oracle_rowmajor_and_tiled() {
    let mut dev = open();
    if !dev.caps().has_k1() { eprintln!("SKIP: no 16x16x16 f16 cooperative matrix on this device (Caps.mma {:?})", dev.caps().mma); return; }
    let cases = [
        GemmCase { m: 37, n: 45, k: 200, batch: 1, act: o::ACT_NONE, bias: false, res: false, res_first: false, alpha: 1.0 },
        GemmCase { m: 128, n: 96, k: 384, batch: 1, act: o::ACT_GELU_ERF, bias: true, res: true, res_first: false, alpha: 1.0 },
        GemmCase { m: 5, n: 130, k: 64, batch: 1, act: o::ACT_SILU, bias: true, res: false, res_first: false, alpha: 0.125 },
    ];
    for (ci, c) in cases.iter().enumerate() {
        let (a, w, bias, res) = gemm_inputs(c, 20 + ci as u64, false);
        let (r, e) = gemm_ref(c, &a, &w, &bias, &res, 0, false);
        let bd = bounds_out(&r, &e, false);
        let mut prev: Option<Vec<f32>> = None;
        for parts in [1u32, 4] {
            let rm = run_gemm(&mut dev, GemmKernel::Wmma(wmma_spec(c, parts, false, false)), c, &a, &w, &bias, &res, false, false);
            check(&format!("k1 case{ci} parts{parts} rowmajor"), &rm, &r, &bd);
            let tl = run_gemm(&mut dev, GemmKernel::Wmma(wmma_spec(c, parts, false, true)), c, &a, &w, &bias, &res, true, false);
            check(&format!("k1 case{ci} parts{parts} tiled"), &tl, &r, &bd);
            // the pack-time tiled layout is a pure relayout: bit-equal to the row-major path
            assert!(rm.iter().zip(&tl).all(|(x, y)| x.to_bits() == y.to_bits()), "tiled != rowmajor (case {ci})");
            if parts == 1 { prev = Some(rm.clone()); }
            // the workgroup-blocked variant: the same coopMatMulAdd sequence as PARTS = 1
            if parts == 1 {
                for (wm, wn, sgm, sgn, ks) in [(2u32, 2u32, 2u32, 2u32, 2u32), (4, 2, 2, 2, 2), (2, 4, 2, 2, 2), (2, 2, 4, 1, 2), (2, 2, 2, 2, 4), (2, 2, 4, 2, 1), (2, 2, 4, 2, 4)] {
                    let sp = GemmWmmaBlkSpec { WG_X: 32 * sgm * sgn, SG: 32, WM: wm, WN: wn, SGM: sgm, SGN: sgn, ACT: c.act, HAS_BIAS: c.bias, HAS_RES: c.res, RES_FIRST: c.res_first, OUT_F32: false, RES_F32: false, KSTEPS: ks, A_SPLIT: false, B_SPLIT: false, DIRECT_C: false, EPI8: false, A_CONV: false };
                    let v = run_gemm(&mut dev, GemmKernel::WmmaBlk(sp), c, &a, &w, &bias, &res, false, false);
                    check(&format!("k1blk case{ci} {wm}x{wn} sg{sgm}x{sgn} ks{ks}"), &v, &r, &bd);
                    assert!(rm.iter().zip(&v).all(|(x, y)| x.to_bits() == y.to_bits()), "blocked {wm}x{wn} sg{sgm}x{sgn} != K1 p1 (case {ci})");
                }
            }
            // the other register tilings: tiling moves where a row is summed, never in what order
            for (wm, wn) in [(4u32, 4u32), (2, 4), (4, 2)] {
                let sp = wmma_spec_t(c, parts, false, true, wm, wn);
                if ops::forced::wmma_shared_bytes(&sp) > ops::SHARED_MAX {
                    let mut b = Builder::new().aligned_for(&dev);
                    let t = b.tensor("x", Kind::Input, 1 << 20);
                    let p = GemmFmaPush { M: 16, N: 16, K: 16, lda: 16, ldb: 16, ldc: 16, ldr: 16, ..Default::default() };
                    assert!(ops::forced::gemm(&mut b, "big", GemmKernel::Wmma(sp), p, 1, t, t, t, None, None).is_err(), "over-shared tile must be refused");
                    continue;
                }
                let v = run_gemm(&mut dev, GemmKernel::Wmma(wmma_spec_t(c, parts, false, true, wm, wn)), c, &a, &w, &bias, &res, true, false);
                assert!(rm.iter().zip(&v).all(|(x, y)| x.to_bits() == y.to_bits()), "tile {wm}x{wn} != 2x2 (case {ci})");
            }
        }
        let _ = prev;
    }
    assert_no_validation_messages(&dev);
}

/// Batch invariance by construction: a row's bits do not depend on M (how many other rows ran with it)
/// or on its position in the bucket, for K1, K2 and K3.
#[test]
fn gemm_and_gemv_rows_are_batch_invariant() {
    let mut dev = open();
    let big = GemmCase { m: 40, n: 64, k: 256, batch: 1, act: o::ACT_GELU_ERF, bias: true, res: false, res_first: false, alpha: 1.0 };
    let (a, w, bias, res) = gemm_inputs(&big, 77, false);
    let mut kerns = vec![GemmKernel::Fma(fma_spec(&big, 2, false))];
    if dev.caps().has_k1() { kerns.push(GemmKernel::Wmma(wmma_spec(&big, 2, false, false))); } else { eprintln!("K1 skipped: no 16x16x16 f16 cooperative matrix"); }
    for kern in kerns {
        let full = run_gemm(&mut dev, kern, &big, &a, &w, &bias, &res, false, false);
        for (r0, m) in [(0usize, 1usize), (17, 3), (39, 1), (8, 16)] {
            let c = GemmCase { m, ..big };
            let sub = run_gemm(&mut dev, kern, &c, &a[r0 * big.k..(r0 + m) * big.k], &w, &bias, &res, false, false);
            for i in 0..m { for j in 0..big.n {
                assert_eq!(sub[i * big.n + j].to_bits(), full[(r0 + i) * big.n + j].to_bits(), "{kern:?}: row {} differs alone (m={m})", r0 + i);
            } }
        }
    }
    // K3: rows alone vs with 7 neighbours
    let (n, k) = (96usize, 256usize);
    let mut r = Rng(5);
    let x = rf16(&(0..8 * k).map(|_| r.normal() as f32).collect::<Vec<_>>());
    let wv = rf16(&(0..n * k).map(|_| (r.normal() * 0.05) as f32).collect::<Vec<_>>());
    let all = run_gemv(&mut dev, 8, n, k, &x, &wv, false, 8);
    for row in [0usize, 3, 7] {
        let one = run_gemv(&mut dev, 1, n, k, &x[row * k..(row + 1) * k], &wv, false, 8);
        assert!(one.iter().zip(&all[row * n..(row + 1) * n]).all(|(a, b)| a.to_bits() == b.to_bits()), "gemv row {row} differs alone");
        let one32 = run_gemv(&mut dev, 1, n, k, &x[row * k..(row + 1) * k], &wv, false, 32);
        assert!(one32.iter().zip(&all[row * n..(row + 1) * n]).all(|(a, b)| a.to_bits() == b.to_bits()), "gemv row {row} differs with RMAX 32");
    }
    assert_no_validation_messages(&dev);
}

fn run_gemv(dev: &mut spirivia_infer::vk::Device, rows: usize, n: usize, k: usize, x: &[f32], w: &[f32], i8w: bool, rmax: u32) -> Vec<f32> {
    let mut b = Builder::new().aligned_for(&dev);
    let tx = b.tensor("x", Kind::Input, (rows * k * 2) as u64);
    let tw = b.tensor("w", Kind::Weight, (n * k * if i8w { 1 } else { 2 }) as u64);
    let ty = b.tensor("y", Kind::Output, (rows * n * 4) as u64);
    let ts = i8w.then(|| b.tensor("scale", Kind::Weight, (n * 4) as u64));
    // 64 logical lanes (the order); the hardware realization the device can run (same bits)
    let hw = if dev.caps().can_require(64) { 64 } else { 0 };
    let s = GemvRowsSpec { F16_CVT: 0, W_F32: false, WG_X: 128, SG: 64, HW: hw, RMAX: rmax, ACT: 0, HAS_BIAS: false, HAS_RES: false, RES_FIRST: false, OUT_F32: true, RES_F32: false, X_F32: false, W_I8: i8w };
    let p = GemvRowsPush { R: rows as u32, N: n as u32, K: k as u32, ldx: k as u32, ldy: n as u32, ldr: 0, alpha: 1.0 };
    ops::forced::gemv(&mut b, "gemv", s, p, tx, tw, ty, None, None, ts).unwrap();
    let (q, sc) = blob::quant_i8_rows(n, k, w);
    let (prog, _) = build_run(dev, b, |d, p| {
        p.write(d, tx, 0, &f16s(x)).unwrap();
        if i8w { p.write(d, tw, 0, &q.iter().map(|v| *v as u8).collect::<Vec<_>>()).unwrap(); p.write(d, ts.unwrap(), 0, &f32s(&sc)).unwrap(); }
        else { p.write(d, tw, 0, &f16s(w)).unwrap(); }
    });
    let y = as_f32(&prog.read(dev, ty, 0, (rows * n * 4) as u64).unwrap());
    prog.free(dev);
    y
}

#[test]
fn k3_gemv_rows_f16_and_int8_against_oracle() {
    let mut dev = open();
    for (rows, n, k) in [(1usize, 70usize, 64usize), (5, 128, 1280), (8, 33, 72), (3, 40, 100)] {
        let mut r = Rng((rows * n + k) as u64);
        let x = rf16(&(0..rows * k).map(|_| r.normal() as f32).collect::<Vec<_>>());
        let w = rf16(&(0..n * k).map(|_| (r.normal() * 0.05) as f32).collect::<Vec<_>>());
        let g = run_gemv(&mut dev, rows, n, k, &x, &w, false, 8);
        let (rv, e) = o::gemm(rows, n, k, &x, k, &w, k, None, None, Epi::plain());
        let bd: Vec<f64> = rv.iter().zip(&e).map(|(y, e)| e + o::out32(*y)).collect();
        check(&format!("k3 f16 {rows}x{n}x{k}"), &g, &rv, &bd);
        if k % 16 == 0 {
            let gi = run_gemv(&mut dev, rows, n, k, &x, &w, true, 8);
            // reference on the dequantised weights: the int8 path's arithmetic, not its quantisation, is under test
            let (q, sc) = blob::quant_i8_rows(n, k, &w);
            let deq: Vec<f32> = (0..n * k).map(|i| q[i] as f32).collect();
            let (rq, eq) = o::gemm(rows, n, k, &x, k, &deq, k, None, None, Epi::plain());
            let rs: Vec<f64> = rq.iter().enumerate().map(|(i, v)| v * sc[i % n] as f64).collect();
            let bs: Vec<f64> = eq.iter().enumerate().map(|(i, e)| e * sc[i % n] as f64 + 2.0 * o::out32(rs[i])).collect();
            check(&format!("k3 i8 {rows}x{n}x{k}"), &gi, &rs, &bs);
        }
    }
    assert_no_validation_messages(&dev);
}

/// Mutation controls for the GEMM bounds: (1) the f16-accumulating oracle must violate the bound the
/// device meets (so an accumulation-type swap in a kernel would be caught); (2) one corrupted weight
/// must push the device result outside the bound.
#[test]
fn gemm_mutation_controls() {
    let c = GemmCase { m: 16, n: 16, k: 1024, batch: 1, act: o::ACT_NONE, bias: false, res: false, res_first: false, alpha: 1.0 };
    let (a, w, bias, res) = gemm_inputs(&c, 99, false);
    let (r, e) = gemm_ref(&c, &a, &w, &bias, &res, 0, false);
    let bd = bounds_out(&r, &e, true);
    let f16acc = o::gemm_f16_accumulate(c.m, c.n, c.k, &a, c.k, &w, c.k);
    let viol = f16acc.iter().zip(&r).zip(&bd).filter(|((x, y), b)| (*x - *y).abs() > **b).count();
    assert!(viol > c.m * c.n / 2, "f16 accumulation should break the bound on most outputs, broke {viol}");
    let mut dev = open();
    let mut wbad = w.clone();
    wbad[3 * c.k + 100] += 0.25;
    let g = run_gemm(&mut dev, GemmKernel::Fma(fma_spec(&c, 1, true)), &c, &a, &wbad, &bias, &res, false, true);
    let bad = g.iter().zip(&r).zip(&bd).filter(|((x, y), b)| (**x as f64 - **y).abs() > **b).count();
    assert!(bad >= 1, "a corrupted weight must be detected");
    assert_no_validation_messages(&dev);
}

/// A GEMM too big for one dispatch is split by rows and columns (the logits shape: 8 x 51866 x 1280).
/// Each column's bits must equal those of a small unsplit GEMM over the same weight rows.
#[test]
fn gemm_split_dispatches_equal_unsplit_columns() {
    let mut dev = open();
    let big = GemmCase { m: 8, n: 51866, k: 1280, batch: 1, act: o::ACT_NONE, bias: true, res: false, res_first: false, alpha: 1.0 };
    let (a, w, bias, res) = gemm_inputs(&big, 123, false);
    let blk = GemmKernel::WmmaBlk(GemmWmmaBlkSpec { WG_X: 128, SG: 32, WM: 2, WN: 2, SGM: 1, SGN: 4, ACT: 0, HAS_BIAS: true, HAS_RES: false, RES_FIRST: false, OUT_F32: false, RES_F32: false, KSTEPS: 2, A_SPLIT: false, B_SPLIT: false, DIRECT_C: false, EPI8: false, A_CONV: false });
    let kerns = if dev.caps().has_k1() { vec![blk, GemmKernel::Fma(fma_spec(&big, 1, false))] } else { eprintln!("K1 skipped: no 16x16x16 f16 cooperative matrix"); vec![GemmKernel::Fma(fma_spec(&big, 1, false))] };
    for kern in kerns {
        // the plan must have split it
        let mut b = Builder::new().aligned_for(&dev);
        let t = b.tensor("x", Kind::Input, 256 << 20);
        let p = GemmFmaPush { M: 8, N: 51866, K: 1280, lda: 1280, ldb: 1280, ldc: 51866, ldr: 0, alpha: 1.0, ..Default::default() };
        ops::forced::gemm(&mut b, "probe", kern, p, 1, t, t, t, Some(t), None).unwrap();
        assert!(b.ops().len() > 1, "{kern:?}: expected a split");
        let full = run_gemm(&mut dev, kern, &big, &a, &w, &bias, &res, false, false);
        for c0 in [0usize, 25000, 51866 - 700] {
            let nc = 700.min(big.n - c0);
            let c = GemmCase { n: nc, ..big };
            let sub = run_gemm(&mut dev, kern, &c, &a, &w[c0 * big.k..(c0 + nc) * big.k], &bias[c0..c0 + nc], &res, false, false);
            for i in 0..big.m { for j in 0..nc {
                assert_eq!(sub[i * nc + j].to_bits(), full[i * big.n + c0 + j].to_bits(), "{kern:?}: row {i} col {}", c0 + j);
            } }
        }
    }
    assert_no_validation_messages(&dev);
}

/// K3 split along N at the logits shape equals unsplit column slices bit for bit.
#[test]
fn gemv_split_dispatches_equal_unsplit_columns() {
    let mut dev = open();
    let (rows, n, k) = (8usize, 51866usize, 1280usize);
    let mut r = Rng(321);
    let x = rf16(&(0..rows * k).map(|_| r.normal() as f32).collect::<Vec<_>>());
    let w = rf16(&(0..n * k).map(|_| (r.normal() * 0.05) as f32).collect::<Vec<_>>());
    let full = run_gemv(&mut dev, rows, n, k, &x, &w, false, 8);
    for c0 in [0usize, 30016, n - 512] {
        let nc = 512;
        let sub = run_gemv(&mut dev, rows, nc, k, &x, &w[c0 * k..(c0 + nc) * k], false, 8);
        for i in 0..rows { for j in 0..nc { assert_eq!(sub[i * nc + j].to_bits(), full[i * n + c0 + j].to_bits(), "row {i} col {}", c0 + j); } }
    }
    assert_no_validation_messages(&dev);
}
