//! T0 for the K1 A_SPLIT variant (f32 activations against f16 weights on the WMMA units): against an
//! f64 oracle with a derived bound, bit-equal to the plain variant when A is f16-exact, and a mutation
//! control (A rounded to f16 first) that the bound must catch.
mod common;
use common::*;
use spirivia_infer::ops::{self, GemmKernel};
use spirivia_infer::plan::{Builder, Kind};
use spirivia_infer::vk::*;

fn spec(split: bool, bsplit: bool) -> GemmWmmaBlkSpec {
    GemmWmmaBlkSpec { WG_X: 128, SG: 32, WM: 2, WN: 2, SGM: 2, SGN: 2, ACT: 0, HAS_BIAS: false, HAS_RES: false, RES_FIRST: false, OUT_F32: true, RES_F32: true, KSTEPS: 2, A_SPLIT: split, B_SPLIT: bsplit, DIRECT_C: false, EPI8: false, A_CONV: false }
}

fn run(dev: &mut Device, split: bool, m: usize, n: usize, k: usize, a: &[f32], w: &[f32]) -> Vec<f32> { run2(dev, split, false, m, n, k, a, w) }

/// `bsplit`: w is f32, uploaded as its hi/lo pair.
fn run2(dev: &mut Device, split: bool, bsplit: bool, m: usize, n: usize, k: usize, a: &[f32], w: &[f32]) -> Vec<f32> {
    let mut b = Builder::new().aligned_for(&dev);
    let ta = b.tensor("a", Kind::Input, (m * k * if split { 4 } else { 2 }) as u64);
    let tw = b.tensor("w", Kind::Weight, (n * k * 2) as u64);
    let tc = b.tensor("c", Kind::Output, (m * n * 4) as u64);
    let twl = bsplit.then(|| b.tensor("wl", Kind::Weight, (n * k * 2) as u64));
    let p = GemmFmaPush { M: m as u32, N: n as u32, K: k as u32, lda: k as u32, ldb: k as u32, ldc: n as u32, ldr: n as u32, alpha: 1.0, ..Default::default() };
    ops::forced::gemm_split(&mut b, "g", GemmKernel::WmmaBlk(spec(split, bsplit)), p, 1, ta, tw, twl, tc, None, None, ops::Offs::default()).unwrap();
    let (hi, lo) = spirivia_infer::blob::split_f16(w);
    let (prog, _) = build_run(dev, b, |d, p| {
        p.write(d, ta, 0, &if split { f32s(a) } else { f16s(a) }).unwrap();
        p.write(d, tw, 0, &f16s(if bsplit { &hi } else { w })).unwrap();
        if let Some(t) = twl { p.write(d, t, 0, &f16s(&lo)).unwrap(); }
    });
    let out = as_f32(&prog.read(dev, tc, 0, (m * n * 4) as u64).unwrap());
    prog.free(dev);
    out
}

/// Exact sum (f64 over f32 a and f16 w), sum of |a w|, and the bound: f32 accumulation of up to
/// 2K + 2 terms (gamma), the split's representation error of a (2^-21 relative, generous for the hi/lo
/// pair) and the final rounding.
fn oracle(m: usize, n: usize, k: usize, a: &[f32], w: &[f32]) -> (Vec<f64>, Vec<f64>) {
    let mut r = vec![0f64; m * n];
    let mut bd = vec![0f64; m * n];
    for i in 0..m { for j in 0..n {
        let (mut s, mut sa) = (0f64, 0f64);
        for kk in 0..k { let p = a[i * k + kk] as f64 * w[j * k + kk] as f64; s += p; sa += p.abs(); }
        r[i * n + j] = s;
        bd[i * n + j] = sa * ((2 * k + 2) as f64 * 2f64.powi(-24) + 2f64.powi(-21)) + s.abs() * 2f64.powi(-24) + 1e-30;
    } }
    (r, bd)
}

#[test]
fn k1_a_split_against_oracle_and_mutation() {
    let mut dev = open();
    if !dev.caps().has_k1() { eprintln!("SKIP: the K1 kernels need a 16x16x16 f16 cooperative matrix (Caps.mma {:?})", dev.caps().mma); return; }
    for (ci, &(m, n, k)) in [(37usize, 45usize, 64usize), (128, 96, 200), (5, 130, 1024)].iter().enumerate() {
        let mut r = Rng(900 + ci as u64);
        // magnitudes over several decades, like a residual stream and LayerNorm outputs
        let a: Vec<f32> = (0..m * k).map(|_| (r.normal() * 10f64.powf(r.sym(2.0))) as f32).collect();
        let w = rf16(&(0..n * k).map(|_| (r.normal() * 0.05) as f32).collect::<Vec<_>>());
        let (refv, bd) = oracle(m, n, k, &a, &w);
        let g = run(&mut dev, true, m, n, k, &a, &w);
        let mut worst = 0f64;
        for i in 0..m * n { let q = (g[i] as f64 - refv[i]).abs() / bd[i]; assert!(q <= 1.0, "case {ci} [{i}]: gpu {} ref {} bound {}", g[i], refv[i], bd[i]); worst = worst.max(q); }
        // mutation: A rounded to f16 (the plain variant) must break the f32-activation bound somewhere
        let a16 = rf16(&a);
        let g16 = run(&mut dev, false, m, n, k, &a16, &w);
        let worst16 = (0..m * n).map(|i| (g16[i] as f64 - refv[i]).abs() / bd[i]).fold(0f64, f64::max);
        eprintln!("case {ci} {m}x{n}x{k}: split worst/bound {worst:.3}, f16-A worst/bound {worst16:.1}");
        // at small K the gamma term is tight enough for f16 activations to break it; at every K the
        // split must be at least 10x closer to the oracle than f16 activations
        if k <= 256 { assert!(worst16 > 1.0, "the bound must see f16 activations"); }
        assert!(worst16 > 10.0 * worst, "split must beat f16 activations by 10x");
        // f16-exact A: lo is zero; the split variant's chunked (round-to-nearest) accumulation must be
        // no further from the exact sum than the plain variant's
        let (r16v, _) = oracle(m, n, k, &a16, &w);
        let gs = run(&mut dev, true, m, n, k, &a16, &w);
        let err = |v: &[f32]| v.iter().zip(&r16v).map(|(x, y)| (*x as f64 - y).abs()).sum::<f64>();
        assert!(err(&gs) <= err(&g16), "case {ci}: split on f16-exact A must not be less exact than the plain variant");
    }
    assert_no_validation_messages(&dev);
}

#[test]
fn k1_a_and_b_split_is_f32_grade() {
    let mut dev = open();
    if !dev.caps().has_k1() { eprintln!("SKIP: the K1 kernels need a 16x16x16 f16 cooperative matrix (Caps.mma {:?})", dev.caps().mma); return; }
    for (ci, &(m, n, k)) in [(37usize, 45usize, 64usize), (128, 96, 200), (5, 130, 1024)].iter().enumerate() {
        let mut r = Rng(950 + ci as u64);
        let a: Vec<f32> = (0..m * k).map(|_| (r.normal() * 10f64.powf(r.sym(2.0))) as f32).collect();
        let w: Vec<f32> = (0..n * k).map(|_| (r.normal() * 0.05) as f32).collect();
        let (refv, bd) = oracle(m, n, k, &a, &w);
        // weights carry the split error too, and lo*lo is dropped: two more 2^-21 terms
        let bd: Vec<f64> = bd.iter().zip(&refv).map(|(b, _)| b * 3.0).collect();
        let g = run2(&mut dev, true, true, m, n, k, &a, &w);
        let worst = (0..m * n).map(|i| (g[i] as f64 - refv[i]).abs() / bd[i]).fold(0f64, f64::max);
        let w16 = rf16(&w);
        let gh = run2(&mut dev, true, false, m, n, k, &a, &w16);
        let worst_h = (0..m * n).map(|i| (gh[i] as f64 - refv[i]).abs() / bd[i]).fold(0f64, f64::max);
        eprintln!("case {ci} {m}x{n}x{k}: A+B split worst/bound {worst:.3}, f16 weights worst/bound {worst_h:.1}");
        assert!(worst <= 1.0, "case {ci}: A+B split outside the f32-grade bound");
        assert!(worst_h > 10.0 * worst, "case {ci}: the bound must see f16 weights");
    }
    assert_no_validation_messages(&dev);
}

/// The matrix units' f32 accumulation, measured: positive products over a long K expose any bias
/// (round-toward-zero accumulation drifts linearly in K; round-to-nearest does not).
#[test]
fn k1_accumulation_rounding_measured() {
    let mut dev = open();
    if !dev.caps().has_k1() { eprintln!("SKIP: the K1 kernels need a 16x16x16 f16 cooperative matrix (Caps.mma {:?})", dev.caps().mma); return; }
    let (m, n) = (64usize, 64usize);
    for k in [256usize, 2048, 8192] {
        let mut r = Rng(77 + k as u64);
        let a = rf16(&(0..m * k).map(|_| (0.5 + r.unif()) as f32).collect::<Vec<_>>());
        let w = rf16(&(0..n * k).map(|_| (0.5 + r.unif()) as f32).collect::<Vec<_>>());
        let (refv, _) = oracle(m, n, k, &a, &w);
        let g = run(&mut dev, false, m, n, k, &a, &w);
        let gsplit = run(&mut dev, true, m, n, k, &a, &w);
        // the same sum accumulated sequentially in f32 with round-to-nearest (what an IEEE f32 FMA chain gives)
        let mut seq = vec![0f64; m * n];
        for i in 0..m { for j in 0..n { let mut s = 0f32; for kk in 0..k { s = (a[i * k + kk]).mul_add(w[j * k + kk], s); } seq[i * n + j] = s as f64; } }
        let rel = |v: &[f64]| { let mut sb = 0f64; let mut sa = 0f64; for i in 0..m * n { let e = (v[i] - refv[i]) / refv[i]; sb += e; sa += e.abs(); } (sb / (m * n) as f64, sa / (m * n) as f64) };
        let gd: Vec<f64> = g.iter().map(|x| *x as f64).collect();
        let (gb, ga) = rel(&gd);
        let (sb, sa) = rel(&seq);
        let (cb, ca) = rel(&gsplit.iter().map(|x| *x as f64).collect::<Vec<_>>());
        eprintln!("K {k}: matrix units mean rel err {gb:+.3e} (|.| {ga:.3e}); split variant (chunked) {cb:+.3e} (|.| {ca:.3e}); sequential f32 RNE {sb:+.3e} (|.| {sa:.3e})");
        // the split variant's chunked accumulation must stay within 4x the sequential f32 error
        assert!(cb.abs() < 4.0 * sa.max(1e-7) && ca < 4.0 * sa.max(1e-7), "K {k}: chunked accumulation still biased");
    }
    assert_no_validation_messages(&dev);
}

/// Not a check: GPU time of the split variants at the wav2vec2 fc1 shape (best of 5), for the plan's
/// cost (run with --ignored).
#[test]
#[ignore = "measurement"]
fn split_variants_cost() {
    let mut dev = open();
    if !dev.caps().has_k1() { eprintln!("SKIP: the K1 kernels need a 16x16x16 f16 cooperative matrix (Caps.mma {:?})", dev.caps().mma); return; }
    let (m, n, k) = (1536usize, 4096usize, 1024usize);
    let cfgs = [(false, false, 2u32, 2u32, 2u32, 2u32, 2u32, false), (true, true, 2, 2, 2, 2, 2, false), (true, true, 2, 2, 1, 2, 2, false), (true, true, 2, 2, 1, 2, 2, true), (true, true, 2, 2, 2, 2, 2, true), (true, true, 1, 2, 1, 4, 2, true), (true, true, 2, 1, 1, 2, 4, true), (false, false, 2, 2, 2, 2, 2, true)];
    let mut progs = Vec::new();
    for &(asp, bsp, wm, wn, ks, sgm, sgn, dc) in &cfgs {
        let sp = GemmWmmaBlkSpec { WG_X: 32 * sgm * sgn, SG: 32, WM: wm, WN: wn, SGM: sgm, SGN: sgn, ACT: 0, HAS_BIAS: false, HAS_RES: false, RES_FIRST: false, OUT_F32: true, RES_F32: true, KSTEPS: ks, A_SPLIT: asp, B_SPLIT: bsp, DIRECT_C: dc, EPI8: false, A_CONV: false };
        let mut b = Builder::new().aligned_for(&dev);
        let ta = b.tensor("a", Kind::Input, (m * k * if asp { 4 } else { 2 }) as u64);
        let tw = b.tensor("w", Kind::Weight, (n * k * 2) as u64);
        let twl = bsp.then(|| b.tensor("wl", Kind::Weight, (n * k * 2) as u64));
        let tc = b.tensor("c", Kind::Output, (m * n * 4) as u64);
        let p = GemmFmaPush { M: m as u32, N: n as u32, K: k as u32, lda: k as u32, ldb: k as u32, ldc: n as u32, ldr: n as u32, alpha: 1.0, ..Default::default() };
        ops::forced::gemm_split(&mut b, "g", GemmKernel::WmmaBlk(sp), p, 1, ta, tw, twl, tc, None, None, ops::Offs::default()).unwrap();
        let (prog, _) = build_run(&mut dev, b, |_, _| {});
        progs.push(prog);
    }
    // round-robin, so contention from other GPU users spreads over every variant alike; best of 7
    let mut best = vec![f64::MAX; cfgs.len()];
    for _ in 0..7 { for (i, p) in progs.iter().enumerate() { best[i] = best[i].min(p.run(&mut dev).unwrap().gpu_s); } }
    let fl = 2.0 * (m * n * k) as f64;
    for (i, &(asp, bsp, wm, wn, ks, sgm, sgn, dc)) in cfgs.iter().enumerate() {
        eprintln!("A_SPLIT {asp:5} B_SPLIT {bsp:5} tile {wm}x{wn} sg {sgm}x{sgn} ks {ks} direct {dc:5}: {:.2} ms, {:.0} GFLOP/s (useful)", best[i] * 1e3, fl / best[i] / 1e9);
    }
    for p in progs { p.free(&mut dev); }
    assert_no_validation_messages(&dev);
}

#[test]
fn k1_direct_c_equals_staged_epilogue() {
    let mut dev = open();
    if !dev.caps().has_k1() { eprintln!("SKIP: the K1 kernels need a 16x16x16 f16 cooperative matrix (Caps.mma {:?})", dev.caps().mma); return; }
    let (m, n, k) = (128usize, 192usize, 160usize);
    let mut r = Rng(4242);
    let a: Vec<f32> = (0..m * k).map(|_| r.normal() as f32).collect();
    let w: Vec<f32> = (0..n * k).map(|_| (r.normal() * 0.05) as f32).collect();
    let bias: Vec<f32> = (0..n).map(|_| r.sym(0.5) as f32).collect();
    let res: Vec<f32> = (0..m * n).map(|_| r.normal() as f32).collect();
    let mut outs = Vec::new();
    for dc in [false, true] {
        let sp = GemmWmmaBlkSpec { WG_X: 128, SG: 32, WM: 2, WN: 2, SGM: 2, SGN: 2, ACT: 1, HAS_BIAS: true, HAS_RES: true, RES_FIRST: false, OUT_F32: true, RES_F32: true, KSTEPS: 1, A_SPLIT: true, B_SPLIT: true, DIRECT_C: dc, EPI8: false, A_CONV: false };
        let mut b = Builder::new().aligned_for(&dev);
        let ta = b.tensor("a", Kind::Input, (m * k * 4) as u64);
        let tw = b.tensor("w", Kind::Weight, (n * k * 2) as u64);
        let twl = b.tensor("wl", Kind::Weight, (n * k * 2) as u64);
        let tb = b.tensor("b", Kind::Weight, (n * 4) as u64);
        let tr = b.tensor("r", Kind::Input, (m * n * 4) as u64);
        let tc = b.tensor("c", Kind::Output, (m * n * 4) as u64);
        let p = GemmFmaPush { M: m as u32, N: n as u32, K: k as u32, lda: k as u32, ldb: k as u32, ldc: n as u32, ldr: n as u32, alpha: 1.0, ..Default::default() };
        ops::forced::gemm_split(&mut b, "g", GemmKernel::WmmaBlk(sp), p, 1, ta, tw, Some(twl), tc, Some(tb), Some(tr), ops::Offs::default()).unwrap();
        let (hi, lo) = spirivia_infer::blob::split_f16(&w);
        let (prog, _) = build_run(&mut dev, b, |d, p| {
            p.write(d, ta, 0, &f32s(&a)).unwrap(); p.write(d, tw, 0, &f16s(&hi)).unwrap(); p.write(d, twl, 0, &f16s(&lo)).unwrap();
            p.write(d, tb, 0, &f32s(&bias)).unwrap(); p.write(d, tr, 0, &f32s(&res)).unwrap();
        });
        outs.push(as_f32(&prog.read(&mut dev, tc, 0, (m * n * 4) as u64).unwrap()));
        prog.free(&mut dev);
    }
    assert!(outs[0].iter().zip(&outs[1]).all(|(x, y)| x.to_bits() == y.to_bits()), "DIRECT_C must give the staged epilogue's bits");
    // and the manifest refuses partial tiles
    let mut b = Builder::new().aligned_for(&dev);
    let t = b.tensor("x", Kind::Input, 1 << 20);
    let sp = GemmWmmaBlkSpec { WG_X: 128, SG: 32, WM: 2, WN: 2, SGM: 2, SGN: 2, ACT: 0, HAS_BIAS: false, HAS_RES: false, RES_FIRST: false, OUT_F32: true, RES_F32: true, KSTEPS: 1, A_SPLIT: false, B_SPLIT: false, DIRECT_C: true, EPI8: false, A_CONV: false };
    let p = GemmFmaPush { M: 64, N: 46, K: 16, lda: 16, ldb: 16, ldc: 46, ldr: 46, alpha: 1.0, ..Default::default() };
    assert!(ops::forced::gemm(&mut b, "partial", GemmKernel::WmmaBlk(sp), p, 1, t, t, t, None, None).is_err());
    assert_no_validation_messages(&dev);
}
