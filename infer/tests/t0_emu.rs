//! T0, Exact: gemv_rows and gemm_fma device bytes against `emu` (bit for bit), over orders and tiles,
//! under the device's float environment (Strict: denormals preserved; NoDenorm/Portable: flushed).
//! Also: tilings under one order are bit-equal, and emu under a different order must NOT match (the
//! mutation control: the comparison can fail).
//! The environment is `Caps::float_env` (the flavor's denormal mode, the fma behaviour probed at open);
//! `SPIRIVIA_EMU_ENV=preserve|flush` and `SPIRIVIA_EMU_FMA=fused|split` override it.
mod common;
use common::*;
use spirivia_infer::emu::{self, FloatEnv, Vals, Weights};
use spirivia_infer::ops::{self, GemmKernel};
use spirivia_infer::plan::{Builder, Kind};
use spirivia_infer::vk::*;

fn env_of(dev: &Device) -> FloatEnv {
    let e = dev.caps().float_env();
    let e = match std::env::var("SPIRIVIA_EMU_ENV").as_deref() {
        Ok("preserve") => FloatEnv::PRESERVE.with_fma(e.fma),
        Ok("flush") => FloatEnv::FLUSH.with_fma(e.fma),
        _ => e,
    };
    match std::env::var("SPIRIVIA_EMU_FMA").as_deref() { Ok("split") => e.with_fma(emu::Fma::Split), Ok("fused") => e.with_fma(emu::Fma::Fused), _ => e }
}

fn h16(v: &[f32]) -> Vec<u16> { v.iter().map(|x| spirivia_infer::f16_bits(*x)).collect() }
fn b16(v: &[u16]) -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() }

/// Elements that differ (`es` bytes each); a NaN matches any NaN.
fn diff(dev: &[u8], emu: &[u8], es: usize) -> Vec<usize> {
    assert_eq!(dev.len(), emu.len());
    let nan = |c: &[u8]| if es == 4 { f32::from_le_bytes(c.try_into().unwrap()).is_nan() } else { let b = u16::from_le_bytes(c.try_into().unwrap()); b & 0x7c00 == 0x7c00 && b & 0x3ff != 0 };
    dev.chunks(es).zip(emu.chunks(es)).enumerate().filter(|(_, (a, b))| a != b && !(nan(a) && nan(b))).map(|(i, _)| i).collect()
}

fn show(b: &[u8], i: usize, es: usize) -> String {
    let c = &b[i * es..(i + 1) * es];
    if es == 4 { let v = f32::from_le_bytes(c.try_into().unwrap()); format!("{v:e} ({:08x})", v.to_bits()) }
    else { let v = u16::from_le_bytes(c.try_into().unwrap()); format!("{:e} ({v:04x})", spirivia_infer::f16_val(v)) }
}

/// Device bytes against emu under `env`; on mismatch also reports the count under the other env.
fn compare(what: &str, dev: &[u8], es: usize, env: FloatEnv, emu_of: impl Fn(FloatEnv) -> Vec<u8>) -> usize {
    let e = emu_of(env);
    let d = diff(dev, &e, es);
    if !d.is_empty() {
        let other = if env.denorm == emu::Denorm::Preserve { FloatEnv::FLUSH } else { FloatEnv::PRESERVE }.with_fma(env.fma);
        let o = diff(dev, &emu_of(other), es).len();
        let ex: Vec<String> = d.iter().take(4).map(|&i| format!("[{i}] dev {} emu {}", show(dev, i, es), show(&e, i, es))).collect();
        eprintln!("MISMATCH {what}: {} of {} elements ({:?} env); other env: {o}; {}", d.len(), dev.len() / es, env.denorm, ex.join("; "));
    }
    d.len()
}

// --------------------------------------------------------------------------------------------- gemv

#[derive(Clone, Copy, Debug, PartialEq)]
enum Wk { F16, F32, I8 }

#[derive(Clone, Copy, Debug)]
struct GvCase { r: usize, n: usize, k: usize, w: Wk, x32: bool, bias: bool, res: bool, res32: bool, res_first: bool, act: u32, alpha: f32, out32: bool, tiny: bool }

struct GvData { x16: Vec<u16>, x32: Vec<f32>, w16: Vec<u16>, w32: Vec<f32>, q: Vec<i8>, scale: Vec<f32>, bias: Vec<f32>, r16: Vec<u16>, r32: Vec<f32> }

fn gv_data(c: &GvCase, seed: u64) -> GvData {
    let mut g = Rng(seed);
    // tiny: half the elements scaled by 2^-64, so products and sums cross into f32 denormals
    let sc = |g: &mut Rng| if c.tiny && g.unif() < 0.5 { 2f64.powi(-64) } else { 1.0 };
    let xs: Vec<f32> = (0..c.r * c.k).map(|_| { let s = sc(&mut g); (g.normal() * s) as f32 }).collect();
    let ws: Vec<f32> = (0..c.n * c.k).map(|_| { let s = sc(&mut g); (g.normal() * 0.05 * s) as f32 }).collect();
    let bias: Vec<f32> = (0..c.n).map(|i| if c.tiny && i % 3 == 0 { f32::from_bits(g.next() as u32 & 0x807f_ffff) } else { g.sym(0.5) as f32 }).collect();
    let rs: Vec<f32> = (0..c.r * c.n).map(|i| if c.tiny && i % 4 == 0 { f32::from_bits(g.next() as u32 & 0x807f_ffff) } else { g.normal() as f32 }).collect();
    GvData {
        x16: h16(&xs), x32: xs, w16: h16(&ws), w32: ws.clone(),
        q: (0..c.n * c.k).map(|_| (g.next() & 0xff) as u8 as i8).collect(),
        scale: (0..c.n).map(|_| (g.unif() * 0.01) as f32).collect(),
        bias, r16: h16(&rs), r32: rs,
    }
}

fn gv_emu(env: FloatEnv, c: &GvCase, d: &GvData, sg: u32) -> Vec<u8> {
    let cfg = emu::GemvCfg { sg, act: c.act, res_first: c.res_first, out_f32: c.out32, r: c.r as u32, n: c.n as u32, k: c.k as u32, ldx: c.k as u32, ldy: c.n as u32, ldr: c.n as u32, alpha: c.alpha };
    let x = if c.x32 { Vals::F32(&d.x32) } else { Vals::F16(&d.x16) };
    let w = match c.w { Wk::F16 => Weights::F16(&d.w16), Wk::F32 => Weights::F32(&d.w32), Wk::I8 => Weights::I8 { q: &d.q, scale: &d.scale } };
    let res = c.res.then(|| if c.res32 { Vals::F32(&d.r32) } else { Vals::F16(&d.r16) });
    emu::gemv(&env, &cfg, x, w, c.bias.then_some(&d.bias[..]), res).expect("emu")
}

fn gv_dev(dev: &mut Device, c: &GvCase, d: &GvData, sg: u32, hw: u32, wg: u32) -> Vec<u8> {
    let (r, n, k) = (c.r as u64, c.n as u64, c.k as u64);
    let ex = if c.x32 { 4 } else { 2 };
    let wsz = match c.w { Wk::F16 => 2, Wk::F32 => 4, Wk::I8 => 1 };
    let ey = if c.out32 { 4 } else { 2 };
    let er = if c.res32 { 4 } else { 2 };
    let mut b = Builder::new().aligned_for(&dev);
    let tx = b.tensor("x", Kind::Input, r * k * ex);
    let tw = b.tensor("w", Kind::Weight, n * k * wsz);
    let ty = b.tensor("y", Kind::Output, r * n * ey);
    let tb = c.bias.then(|| b.tensor("bias", Kind::Weight, n * 4));
    let tr = c.res.then(|| b.tensor("res", Kind::Input, r * n * er));
    let ts = (c.w == Wk::I8).then(|| b.tensor("scale", Kind::Weight, n * 4));
    let s = GemvRowsSpec { F16_CVT: 0, WG_X: wg, SG: sg, HW: hw, RMAX: 8, ACT: c.act, HAS_BIAS: c.bias, HAS_RES: c.res, RES_FIRST: c.res_first, OUT_F32: c.out32, RES_F32: c.res32, X_F32: c.x32, W_I8: c.w == Wk::I8, W_F32: c.w == Wk::F32 };
    let p = GemvRowsPush { R: c.r as u32, N: c.n as u32, K: c.k as u32, ldx: c.k as u32, ldy: c.n as u32, ldr: c.n as u32, alpha: c.alpha };
    ops::forced::gemv(&mut b, "gemv", s, p, tx, tw, ty, tb, tr, ts).unwrap();
    let (prog, _) = build_run(dev, b, |dv, p| {
        p.write(dv, tx, 0, &if c.x32 { f32s(&d.x32) } else { b16(&d.x16) }).unwrap();
        let wb = match c.w { Wk::F16 => b16(&d.w16), Wk::F32 => f32s(&d.w32), Wk::I8 => d.q.iter().map(|v| *v as u8).collect() };
        p.write(dv, tw, 0, &wb).unwrap();
        if let Some(t) = tb { p.write(dv, t, 0, &f32s(&d.bias)).unwrap(); }
        if let Some(t) = tr { p.write(dv, t, 0, &if c.res32 { f32s(&d.r32) } else { b16(&d.r16) }).unwrap(); }
        if let Some(t) = ts { p.write(dv, t, 0, &f32s(&d.scale)).unwrap(); }
    });
    let out = prog.read(dev, ty, 0, r * n * ey).unwrap();
    prog.free(dev);
    out
}

fn gv_cases() -> Vec<GvCase> {
    let base = GvCase { r: 1, n: 64, k: 64, w: Wk::F16, x32: false, bias: false, res: false, res32: false, res_first: false, act: 0, alpha: 1.0, out32: false, tiny: false };
    vec![
        base,
        GvCase { r: 3, n: 70, k: 100, out32: true, ..base },                          // scalar path (K % 8 != 0)
        GvCase { r: 4, n: 33, k: 37, bias: true, act: 3, ..base },                     // scalar, odd K, RELU
        GvCase { r: 2, n: 64, k: 200, x32: true, out32: true, ..base },                // vectorised, X f32
        GvCase { r: 8, n: 64, k: 4096, bias: true, res: true, act: 3, alpha: 0.5, ..base },
        GvCase { r: 5, n: 33, k: 1024, w: Wk::F32, x32: true, res: true, res32: true, res_first: true, out32: true, ..base },
        GvCase { r: 2, n: 40, k: 512, w: Wk::I8, bias: true, out32: true, ..base },
        GvCase { r: 2, n: 40, k: 512, w: Wk::I8, x32: true, res: true, ..base },
        // f32 denormals: products, sums, bias and residual cross below 2^-126
        GvCase { r: 2, n: 64, k: 256, w: Wk::F32, x32: true, bias: true, res: true, res32: true, out32: true, tiny: true, ..base },
        GvCase { r: 2, n: 64, k: 256, w: Wk::F32, x32: true, bias: true, res: true, res32: true, res_first: true, act: 3, out32: true, tiny: true, ..base },
        // the epilogue's alpha multiply lands in denormals (f32 out) and f16 subnormals (f16 out)
        GvCase { r: 2, n: 64, k: 64, alpha: f32::from_bits(1 << 17), out32: true, ..base },
        GvCase { r: 2, n: 64, k: 64, alpha: 2f32.powi(-18), ..base },
        // the fma-seeded activations (common.glsl rcp/rsqrt seeds): alpha 4 spreads the arguments over
        // erf's polynomial and both erfc_big branches, tanh's both branches, exp's reduction
        GvCase { r: 4, n: 64, k: 256, x32: true, bias: true, act: 1, alpha: 4.0, out32: true, ..base },
        GvCase { r: 4, n: 64, k: 256, x32: true, bias: true, act: 2, alpha: 4.0, out32: true, ..base },
        GvCase { r: 4, n: 64, k: 256, x32: true, bias: true, act: 4, alpha: 4.0, out32: true, ..base },
        GvCase { r: 4, n: 64, k: 256, x32: true, bias: true, act: 5, alpha: 4.0, out32: true, ..base },
    ]
}

#[test]
#[ignore]
fn gemv_rows_bytes_equal_emu() {
    let mut dev = open();
    let env = env_of(&dev);
    let sizes = dev.caps().subgroup_sizes();
    eprintln!("flavor {:?}, env {:?}, can require {:?}", dev.caps().flavor, env, sizes);
    let (mut runs, mut bad, mut mut_caught, mut mut_tried) = (0, 0, 0, 0);
    for (ci, c) in gv_cases().iter().enumerate() {
        let d = gv_data(c, 100 + ci as u64);
        let es = if c.out32 { 4 } else { 2 };
        for sg in [16u32, 32, 64] {
            let mut hws: Vec<u32> = sizes.iter().copied().filter(|&s| s <= sg).collect();
            hws.push(0);
            let mut first: Option<(String, Vec<u8>)> = None;
            for &hw in &hws {
                for npw in [1u32, 4] {
                    let wg = sg * npw;
                    let what = format!("case {ci} {c:?} SG {sg} HW {hw} WG {wg}");
                    let y = gv_dev(&mut dev, c, &d, sg, hw, wg);
                    runs += 1;
                    let m = compare(&what, &y, es, env, |e| gv_emu(e, c, &d, sg));
                    if m > 0 { bad += 1; }
                    match &first {
                        None => first = Some((what, y)),
                        Some((w0, y0)) => assert!(diff(y0, &y, es).is_empty(), "tilings differ under one order: {w0} vs {what}"),
                    }
                }
            }
            // mutation control: another lane count must not reproduce the device (f32 rows and output:
            // with f16 operands most partial sums are exact and an f16 store hides the rest)
            // (only lane counts that split the row differently: lanes past the last chunk sum zeros)
            let chunks = c.k / match c.w { Wk::F32 => 4, Wk::I8 => 16, Wk::F16 if c.k % 8 == 0 => 8, Wk::F16 => 1 };
            if c.x32 && c.out32 && c.k >= 200 {
                let (_, y0) = first.unwrap();
                for alt in [sg / 2, sg * 2].into_iter().filter(|&a| (sg.min(a) as usize) < chunks) {
                    mut_tried += 1;
                    if !diff(&y0, &gv_emu(env, c, &d, alt), es).is_empty() { mut_caught += 1; }
                    else { eprintln!("MUTATION NOT CAUGHT: case {ci} SG {sg} vs emu SG {alt}"); }
                }
            }
        }
    }
    eprintln!("gemv_rows: {runs} device runs, {bad} mismatched; mutation caught {mut_caught}/{mut_tried}");
    assert_no_validation_messages(&dev);
    assert_eq!(bad, 0, "device bytes differ from emu");
    assert_eq!(mut_caught, mut_tried, "emu under another SG matched the device");
}

/// The f16 store of the Exact kernels is RTE on every f32 value, ties included: gemv_rows passes each
/// value through unchanged (x = e0, w row n = (v_n, 0, 0, 0), so y_n = v_n exactly) and stores it as
/// f16. Values: every f32 exponent from below the f16 subnormals to past the f16 overflow, with the 13
/// dropped mantissa bits at, just below and just above the tie, for even and odd kept bits, both signs;
/// the f16 overflow boundary, zeros, infinities and a NaN.
#[test]
#[ignore]
fn f16_store_is_rte_on_ties() {
    let mut dev = open();
    let env = env_of(&dev);
    let mut v: Vec<f32> = Vec::new();
    for e in 100u32..=145 {
        for hi in [0u32, 0x2000, 0x4000, 0x2aa000, 0x7fe000] {
            for lo in [0u32, 0xfff, 0x1000, 0x1001, 0x1fff, 0x0800, 0x1800] {
                for s in [0u32, 0x8000_0000] { v.push(f32::from_bits(s | (e << 23) | hi | lo)); }
            }
        }
    }
    v.extend([65504.0f32, 65519.996, 65520.0, 65536.0, -65520.0, 0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, f32::from_bits(1), f32::MIN_POSITIVE]);
    let n = v.len();
    let mut w = vec![0f32; n * 4];
    for (i, x) in v.iter().enumerate() { w[i * 4] = *x; }
    let x = [1.0f32, 0.0, 0.0, 0.0];
    let mut b = Builder::new().aligned_for(&dev);
    let tx = b.tensor("x", Kind::Input, 16);
    let tw = b.tensor("w", Kind::Weight, (n * 16) as u64);
    let ty = b.tensor("y", Kind::Output, (n * 2) as u64);
    let s = GemvRowsSpec { F16_CVT: 0, WG_X: 64, SG: 4, HW: 0, RMAX: 1, ACT: 0, HAS_BIAS: false, HAS_RES: false, RES_FIRST: false, OUT_F32: false, RES_F32: false, X_F32: true, W_I8: false, W_F32: true };
    let p = GemvRowsPush { R: 1, N: n as u32, K: 4, ldx: 4, ldy: n as u32, ldr: 0, alpha: 1.0 };
    ops::forced::gemv(&mut b, "store", s, p, tx, tw, ty, None, None, None).unwrap();
    let (prog, _) = build_run(&mut dev, b, |d, p| { p.write(d, tx, 0, &f32s(&x)).unwrap(); p.write(d, tw, 0, &f32s(&w)).unwrap(); });
    let y = prog.read(&mut dev, ty, 0, (n * 2) as u64).unwrap();
    prog.free(&mut dev);
    let cfg = emu::GemvCfg { sg: 4, act: 0, res_first: false, out_f32: false, r: 1, n: n as u32, k: 4, ldx: 4, ldy: n as u32, ldr: 0, alpha: 1.0 };
    let bad = compare("f16 store", &y, 2, env, |e| emu::gemv(&e, &cfg, Vals::F32(&x), Weights::F32(&w), None, None).unwrap());
    // the values reach the store unchanged, so emu's bytes are RTE conversions of the values themselves
    // (-0 reaches the store as +0: the butterfly adds the other lanes' +0 to it)
    let direct: Vec<u8> = v.iter().flat_map(|x| env.to_f16(if env.denorm == emu::Denorm::Flush && x.is_subnormal() { 0.0 } else { *x + 0.0 }).to_le_bytes()).collect();
    assert!(diff(&y, &direct, 2).is_empty(), "device f16 store differs from RTE of the stored values");
    eprintln!("f16 store: {n} values, {bad} mismatched");
    assert_no_validation_messages(&dev);
    assert_eq!(bad, 0, "f16 store differs from emu");
}

// ---------------------------------------------------------------------------------------- gemm_fma

#[derive(Clone, Copy, Debug)]
struct GmCase { m: usize, n: usize, k: usize, z: usize, a32: bool, b32: bool, bias: bool, res: bool, res_first: bool, act: u32, alpha: f32, out32: bool, tiny: bool }

struct GmData { a16: Vec<u16>, a32: Vec<f32>, b16: Vec<u16>, b32: Vec<f32>, bias: Vec<f32>, r16: Vec<u16> }

fn gm_data(c: &GmCase, seed: u64) -> GmData {
    let mut g = Rng(seed);
    let v = |n: usize, s: f64, g: &mut Rng| -> Vec<f32> { (0..n).map(|_| { let t = if c.tiny && g.unif() < 0.5 { 2f64.powi(-64) } else { 1.0 }; (g.normal() * s * t) as f32 }).collect() };
    let a = v(c.z * c.m * c.k, 1.0, &mut g);
    let b = v(c.z * c.n * c.k, 0.05, &mut g);
    let bias: Vec<f32> = (0..c.n).map(|i| if c.tiny && i % 3 == 0 { f32::from_bits(g.next() as u32 & 0x807f_ffff) } else { g.sym(0.5) as f32 }).collect();
    let r = v(c.z * c.m * c.n, 1.0, &mut g);
    GmData { a16: h16(&a), a32: a, b16: h16(&b), b32: b, bias, r16: h16(&r) }
}

fn gm_push(c: &GmCase) -> GemmFmaPush {
    let (m, n, k) = (c.m as u32, c.n as u32, c.k as u32);
    GemmFmaPush { M: m, N: n, K: k, lda: k, ldb: k, ldc: n, ldr: n, sa: m * k, sb: n * k, sc: m * n, sr: m * n, alpha: c.alpha }
}

fn gm_emu(env: FloatEnv, c: &GmCase, d: &GmData, parts: u32, gt: u32) -> Vec<u8> {
    let p = gm_push(c);
    let cfg = emu::GemmCfg { parts, gt, act: c.act, res_first: c.res_first, out_f32: c.out32, batch: c.z as u32, m: p.M, n: p.N, k: p.K,
        lda: p.lda, ldb: p.ldb, ldc: p.ldc, ldr: p.ldr, sa: p.sa, sb: p.sb, sc: p.sc, sr: p.sr, alpha: c.alpha };
    let a = if c.a32 { Vals::F32(&d.a32) } else { Vals::F16(&d.a16) };
    let b = if c.b32 { Vals::F32(&d.b32) } else { Vals::F16(&d.b16) };
    emu::gemm(&env, &cfg, a, b, c.bias.then_some(&d.bias[..]), c.res.then(|| Vals::F16(&d.r16))).expect("emu")
}

#[allow(clippy::too_many_arguments)]
fn gm_dev(dev: &mut Device, c: &GmCase, d: &GmData, parts: u32, gt: u32, tm: u32, tn: u32) -> Vec<u8> {
    let (m, n, k, z) = (c.m as u64, c.n as u64, c.k as u64, c.z as u64);
    let ey = if c.out32 { 4 } else { 2 };
    let mut b = Builder::new().aligned_for(&dev);
    let ta = b.tensor("a", Kind::Input, z * m * k * if c.a32 { 4 } else { 2 });
    let tw = b.tensor("w", Kind::Weight, z * n * k * if c.b32 { 4 } else { 2 });
    let tc = b.tensor("c", Kind::Output, z * m * n * ey);
    let tb = c.bias.then(|| b.tensor("bias", Kind::Weight, n * 4));
    let tr = c.res.then(|| b.tensor("res", Kind::Input, z * m * n * 2));
    let s = GemmFmaSpec { F16_CVT: 0, GT: gt, TM: tm, TN: tn, PARTS: parts, ACT: c.act, HAS_BIAS: c.bias, HAS_RES: c.res, RES_FIRST: c.res_first, OUT_F32: c.out32, RES_F32: false, A_F32: c.a32, B_F32: c.b32 };
    ops::forced::gemm(&mut b, "gemm", GemmKernel::Fma(s), gm_push(c), c.z as u32, ta, tw, tc, tb, tr).unwrap();
    let (prog, _) = build_run(dev, b, |dv, p| {
        p.write(dv, ta, 0, &if c.a32 { f32s(&d.a32) } else { b16(&d.a16) }).unwrap();
        p.write(dv, tw, 0, &if c.b32 { f32s(&d.b32) } else { b16(&d.b16) }).unwrap();
        if let Some(t) = tb { p.write(dv, t, 0, &f32s(&d.bias)).unwrap(); }
        if let Some(t) = tr { p.write(dv, t, 0, &b16(&d.r16)).unwrap(); }
    });
    let out = prog.read(dev, tc, 0, z * m * n * ey).unwrap();
    prog.free(dev);
    out
}

/// (PARTS, GT) orders for K: plain, split, and grouped (GT > 0 runs with PARTS = K tiles).
fn gm_orders(k: usize) -> Vec<(u32, u32)> {
    let kt = k.div_ceil(16) as u32;
    let mut v = vec![(1, 0), (2, 0), (3, 0)];
    if kt >= 8 { v.push((8, 0)); }
    for gt in [2u32, 3, 8] { if gt < kt { v.push((kt, gt)); } }
    v
}

#[test]
#[ignore]
fn gemm_fma_bytes_equal_emu() {
    let mut dev = open();
    let env = env_of(&dev);
    eprintln!("flavor {:?}, env {:?}", dev.caps().flavor, env);
    let base = GmCase { m: 5, n: 7, k: 16, z: 1, a32: false, b32: false, bias: false, res: false, res_first: false, act: 0, alpha: 1.0, out32: false, tiny: false };
    let cases = [
        base,
        GmCase { m: 33, n: 20, k: 100, bias: true, act: 3, out32: true, ..base },
        GmCase { m: 17, n: 40, k: 1024, res: true, alpha: 0.25, ..base },
        GmCase { m: 8, n: 16, k: 4096, z: 2, bias: true, res: true, res_first: true, act: 3, out32: true, ..base },
        GmCase { m: 20, n: 24, k: 400, a32: true, b32: true, out32: true, ..base },
        GmCase { m: 20, n: 24, k: 256, a32: true, b32: false, bias: true, ..base },
        GmCase { m: 16, n: 32, k: 256, a32: true, b32: true, bias: true, res: true, out32: true, tiny: true, ..base },
        GmCase { m: 16, n: 32, k: 64, alpha: f32::from_bits(1 << 17), out32: true, ..base },
        GmCase { m: 32, n: 64, k: 384, a32: true, b32: true, bias: true, act: 1, alpha: 4.0, out32: true, ..base },
        GmCase { m: 32, n: 64, k: 384, a32: true, b32: true, bias: true, res: true, act: 2, alpha: 4.0, out32: true, ..base },
        GmCase { m: 32, n: 64, k: 384, a32: true, b32: true, bias: true, act: 4, alpha: 4.0, out32: true, ..base },
        GmCase { m: 32, n: 64, k: 384, a32: true, b32: true, bias: true, act: 5, alpha: 4.0, ..base },
    ];
    let (mut runs, mut bad, mut mut_caught, mut mut_tried) = (0, 0, 0, 0);
    for (ci, c) in cases.iter().enumerate() {
        let d = gm_data(c, 200 + ci as u64);
        let es = if c.out32 { 4 } else { 2 };
        let orders = gm_orders(c.k);
        for &(parts, gt) in &orders {
            let mut first: Option<(String, Vec<u8>)> = None;
            for (tm, tn) in [(1u32, 1u32), (2, 2), (4, 2)] {
                let what = format!("case {ci} {c:?} PARTS {parts} GT {gt} TM {tm} TN {tn}");
                let y = gm_dev(&mut dev, c, &d, parts, gt, tm, tn);
                runs += 1;
                if compare(&what, &y, es, env, |e| gm_emu(e, c, &d, parts, gt)) > 0 { bad += 1; }
                match &first {
                    None => first = Some((what, y)),
                    Some((w0, y0)) => assert!(diff(y0, &y, es).is_empty(), "tilings differ under one order: {w0} vs {what}"),
                }
            }
            // fma mutation control: f32 x f32 products round under a split fma, so emu under the other
            // fma behaviour must not reproduce the device
            if c.a32 && c.b32 && c.out32 && !c.tiny {
                let other = if env.fma == emu::Fma::Fused { emu::Fma::Split } else { emu::Fma::Fused };
                let (_, y0) = first.as_ref().unwrap();
                mut_tried += 1;
                if !diff(y0, &gm_emu(env.with_fma(other), c, &d, parts, gt), es).is_empty() { mut_caught += 1; }
                else { eprintln!("MUTATION NOT CAUGHT: case {ci} ({parts},{gt}) vs emu fma {other:?}"); }
            }
            if c.out32 && c.k >= 256 {
                let (_, y0) = first.unwrap();
                for &(p2, g2) in orders.iter().filter(|o| **o != (parts, gt)) {
                    mut_tried += 1;
                    if !diff(&y0, &gm_emu(env, c, &d, p2, g2), es).is_empty() { mut_caught += 1; }
                    else { eprintln!("MUTATION NOT CAUGHT: case {ci} ({parts},{gt}) vs emu ({p2},{g2})"); }
                }
            }
        }
    }
    eprintln!("gemm_fma: {runs} device runs, {bad} mismatched; mutation caught {mut_caught}/{mut_tried}");
    assert_no_validation_messages(&dev);
    assert_eq!(bad, 0, "device bytes differ from emu");
    assert_eq!(mut_caught, mut_tried, "emu under another order matched the device");
}


/// The f16 store probe (`probe::f16_fuses`) against known answers, run through the same kernels and
/// inputs the device uses: the integer RTE store (F16_CVT 1) must read as two roundings everywhere, and
/// the mutant (F16_CVT 3: ties away from zero, the bits a fused single rounding gives on the probe's
/// inputs) must read as fused everywhere. So the probe can report fusing, and does not invent it. The
/// stores the device chose (for the pipelines built so far) must follow from the plain and fenced reads.
#[test]
#[ignore]
fn f16_store_probe_detects_fusing() {
    use spirivia_infer::caps::{F16Fuses, Last};
    use spirivia_infer::probe::f16_fuses;
    let mut dev = open();
    assert_eq!(f16_fuses(&mut dev, 1).unwrap(), F16Fuses::NONE, "integer RTE store read as fused");
    assert_eq!(f16_fuses(&mut dev, 3).unwrap(), F16Fuses::ALL, "single-rounding mutant not detected");
    let (plain, fenced) = (f16_fuses(&mut dev, 2).unwrap(), f16_fuses(&mut dev, 4).unwrap());
    eprintln!("fused bits Mul|Bias|Res16|Res32: plain {plain:?}, fenced {fenced:?}");
    // build one f16 gemv per last op through the device-decided path
    for (i, last) in Last::ALL.into_iter().enumerate() {
        let (bias, res, rf) = (last == Last::Bias, matches!(last, Last::Res16 | Last::Res32), last == Last::Res32);
        let s = GemvRowsSpec { F16_CVT: 0, W_F32: true, WG_X: 64, SG: 64, HW: 0, RMAX: 1, ACT: 0, HAS_BIAS: bias, HAS_RES: res, RES_FIRST: false, OUT_F32: false, RES_F32: rf, X_F32: true, W_I8: false };
        let p = dev.pipeline_for(&s).unwrap();
        let got = p.spec.iter().find(|e| e.0 == 13).unwrap().1;
        let want = if !plain.fuses(true, last) { 2 } else if !fenced.fuses(true, last) { 4 } else { 1 };
        eprintln!("gemv_rows after {last:?}: F16_CVT {got}");
        assert_eq!(got, want, "gemv_rows {i}: chosen store disagrees with the probe");
        assert_eq!(dev.caps().f16_store.gemv[i], Some(got));
    }
}
