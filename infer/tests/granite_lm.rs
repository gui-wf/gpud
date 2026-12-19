//! granite-4.2-3b (models/granite_lm.rs). T0: K15 int8 GEMM (staged and DIRECT_C), K19 causal GQA
//! attention and K20 RMSNORM / ROPE_KV / SWIGLU against f64 oracles with derived bounds, plus mutation
//! controls the bounds must catch. T4 (`--ignored`, needs GRANITE_LM_BLOB and GRANITE_LM_DIR, and
//! GRANITE_LM_ARCH for a model other than granite): a prompt's logits are bit-identical however its
//! prefill is chunked.
mod common;
use common::*;
use spirivia_infer::ops;
use spirivia_infer::plan::{Builder, Kind};
use spirivia_infer::vk::*;

const U: f64 = 1.0 / 16777216.0; // 2^-24

fn rnd(r: &mut Rng, n: usize, a: f64) -> Vec<f32> { (0..n).map(|_| r.sym(a) as f32).collect() }

/// K15 on M x N x K: a f16, q int8 rows with scales, optional f32 residual.
fn gemm_i8(dev: &mut Device, s: GemmI8Spec, m: usize, n: usize, k: usize, a: &[f32], q: &[i8], sc: &[f32], res: Option<&[f32]>) -> Vec<f32> {
    let mut b = Builder::for_device(&dev);
    let ta = b.tensor("a", Kind::Input, (m * k * 2) as u64);
    let tq = b.tensor("q", Kind::Weight, (n * k) as u64);
    let ts = b.tensor("s", Kind::Weight, (n * 4) as u64);
    let tr = res.map(|_| b.tensor("r", Kind::Input, (m * n * 4) as u64));
    let tc = b.tensor("c", Kind::Output, (m * n * 4) as u64);
    ops::forced::gemm_i8(&mut b, "g", s, GemmI8Push { M: m as u32, N: n as u32, K: k as u32, lda: k as u32, ldc: n as u32, ldr: n as u32 }, ta, tq, ts, tc, tr).unwrap();
    let (prog, _) = build_run(dev, b, |d, p| {
        p.write(d, ta, 0, &f16s(a)).unwrap();
        p.write(d, tq, 0, &q.iter().map(|x| *x as u8).collect::<Vec<_>>()).unwrap();
        p.write(d, ts, 0, &f32s(sc)).unwrap();
        if let (Some(t), Some(r)) = (tr, res) { p.write(d, t, 0, &f32s(r)).unwrap(); }
    });
    let out = as_f32(&prog.read(dev, tc, 0, (m * n * 4) as u64).unwrap());
    prog.free(dev);
    out
}

fn spec(direct: bool) -> GemmI8Spec { GemmI8Spec { WG_X: 64, SG: 32, WM: 2, WN: 2, SGM: 1, SGN: 2, KSTEPS: 2, OUT_F32: true, HAS_RES: true, DIRECT_C: direct } }

#[test]
fn t0_gemm_i8_oracle_direct_and_mutation() {
    let mut dev = open();
    let (m, n, k) = (64, 128, 96);
    let mut r = Rng(15);
    let a = rf16(&rnd(&mut r, m * k, 2.0));
    let w = rnd(&mut r, n * k, 0.05);
    let (q, sc) = spirivia_infer::blob::quant_i8_rows(n, k, &w);
    let res = rnd(&mut r, m * n, 1.0);
    let staged = gemm_i8(&mut dev, spec(false), m, n, k, &a, &q, &sc, Some(&res));
    let direct = gemm_i8(&mut dev, spec(true), m, n, k, &a, &q, &sc, Some(&res));
    assert_eq!(staged.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), direct.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "DIRECT_C changes bits");
    let mut worst = 0f64;
    let mut worst_mut = 0f64;
    for i in 0..m { for j in 0..n {
        let (mut s, mut sa) = (0f64, 0f64);
        for kk in 0..k { let p = a[i * k + kk] as f64 * q[j * k + kk] as f64; s += p; sa += p.abs(); }
        let y = s * sc[j] as f64 + res[i * n + j] as f64;
        let bound = (sa * (k as f64 + 2.0) * U + (s * sc[j] as f64).abs() * 2.0 * U) * sc[j] as f64 + y.abs() * U + 1e-30;
        let e = (staged[i * n + j] as f64 - y).abs() / bound;
        worst = worst.max(e);
        // mutation: the weight row one off (j + 1) must break the bound
        let jj = (j + 1) % n;
        let ym = { let mut s2 = 0f64; for kk in 0..k { s2 += a[i * k + kk] as f64 * q[jj * k + kk] as f64; } s2 * sc[jj] as f64 + res[i * n + j] as f64 };
        worst_mut = worst_mut.max((staged[i * n + j] as f64 - ym).abs() / bound);
    } }
    assert!(worst <= 1.0, "K15 outside its bound: {worst}");
    assert!(worst_mut > 1.0, "mutation control not caught");
    assert_no_validation_messages(&dev);
}

#[test]
fn t0_glue_rmsnorm_rope_swiglu() {
    let mut dev = open();
    let mut r = Rng(17);
    // RMSNORM
    let (rows, w) = (5usize, 2560usize);
    let x = rnd(&mut r, rows * w, 3.0);
    let g = rnd(&mut r, w, 1.5);
    let mut b = Builder::for_device(&dev);
    let (tx, ty, tg) = (b.tensor("x", Kind::Input, (rows * w * 4) as u64), b.tensor("y", Kind::Output, (rows * w * 4) as u64), b.tensor("g", Kind::Weight, (w * 4) as u64));
    ops::rmsnorm(&mut b, "n", true, LmGluePush { rows: rows as u32, W: w as u32, ldi: w as u32, ldo: w as u32, QW: 0, KW: 0, eps: 1e-5 }, tx, ty, tg).unwrap();
    let (p, _) = build_run(&mut dev, b, |d, p| { p.write(d, tx, 0, &f32s(&x)).unwrap(); p.write(d, tg, 0, &f32s(&g)).unwrap(); });
    let y = as_f32(&p.read(&mut dev, ty, 0, (rows * w * 4) as u64).unwrap());
    p.free(&mut dev);
    for i in 0..rows {
        let ms: f64 = x[i * w..(i + 1) * w].iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / w as f64;
        let inv = 1.0 / (ms + 1e-5f32 as f64).sqrt();
        for j in 0..w {
            let want = x[i * w + j] as f64 * inv * g[j] as f64;
            assert!((y[i * w + j] as f64 - want).abs() <= want.abs() * 8.0 * U * 64.0 + 1e-30, "rmsnorm row {i} col {j}: {} vs {want}", y[i * w + j]);
        }
    }
    // ROPE_KV: 3 rows of q|k|v (2 q heads, 1 kv head of 64) at positions 7, 100, 4000 of a 4096 table
    let (qw, kw, ctx) = (128usize, 64usize, 4096usize);
    let cols = qw + 2 * kw;
    let qkv = rnd(&mut r, 3 * cols, 2.0);
    let pos = [7u32, 100, 4000];
    let table = spirivia_infer::models::granite_lm::rope_table();
    let mut b = Builder::for_device(&dev);
    let tqkv = b.tensor("qkv", Kind::Input, (3 * cols * 4) as u64);
    let tq = b.tensor("q", Kind::Output, (3 * qw * 2) as u64);
    let tt = b.tensor("t", Kind::Weight, (ctx * 64 * 4) as u64);
    let tp = b.tensor("p", Kind::Input, 12);
    let tk = b.tensor("k", Kind::Output, (ctx * kw * 2) as u64);
    let tv = b.tensor("v", Kind::Output, (ctx * kw * 2) as u64);
    ops::rope_kv(&mut b, "r", LmGluePush { rows: 3, W: 0, ldi: cols as u32, ldo: qw as u32, QW: qw as u32, KW: kw as u32, eps: 0.0 }, ctx as u32, tqkv, tq, tt, tp, tk, tv).unwrap();
    let (p, _) = build_run(&mut dev, b, |d, p| { p.write(d, tqkv, 0, &f32s(&qkv)).unwrap(); p.write(d, tt, 0, &f32s(&table)).unwrap(); p.write(d, tp, 0, &u32s(&pos)).unwrap(); });
    let q = as_f16(&p.read(&mut dev, tq, 0, (3 * qw * 2) as u64).unwrap());
    let kc = as_f16(&p.read(&mut dev, tk, 0, (ctx * kw * 2) as u64).unwrap());
    let vc = as_f16(&p.read(&mut dev, tv, 0, (ctx * kw * 2) as u64).unwrap());
    p.free(&mut dev);
    for (ri, &ps) in pos.iter().enumerate() {
        let rot = |c0: usize, d: usize| -> f64 {
            let (j, base) = (d % 32, ri * cols + c0);
            let inv = 1.0 / (1e7f64).powf((2 * j) as f64 / 64.0);
            let a = ps as f64 * inv;
            let xv = qkv[base + d] as f64;
            let other = if d < 32 { -(qkv[base + d + 32] as f64) } else { qkv[base + d - 32] as f64 };
            xv * a.cos() + other * a.sin()
        };
        // the f32 angle (f32(pos) * f32(inv_freq)) differs from the exact one by up to pos * 2^-24 rad
        let tol = |v: f64| v.abs() * 2f64.powi(-10) + 4.0 * (ps as f64 * U + 4.0 * U) + 1e-6;
        for h in 0..2 { for d in 0..64 { let want = rot(h * 64, d); let got = q[ri * qw + h * 64 + d] as f64; assert!((got - want).abs() <= tol(want), "q row {ri} h {h} d {d}: {got} vs {want}"); } }
        for d in 0..64 { let want = rot(qw, d); let got = kc[ps as usize * kw + d] as f64; assert!((got - want).abs() <= tol(want), "k row {ri} d {d}"); }
        for d in 0..64 { assert_eq!(vc[ps as usize * kw + d], rf16(&[qkv[ri * cols + qw + kw + d]])[0], "v row {ri} d {d}"); }
    }
    // SWIGLU
    let (rows, w) = (4usize, 300usize);
    let gu = rnd(&mut r, rows * 2 * w, 6.0);
    let mut b = Builder::for_device(&dev);
    let (ti, to) = (b.tensor("gu", Kind::Input, (rows * 2 * w * 4) as u64), b.tensor("o", Kind::Output, (rows * w * 2) as u64));
    ops::swiglu(&mut b, "s", LmGluePush { rows: rows as u32, W: w as u32, ldi: (2 * w) as u32, ldo: w as u32, QW: 0, KW: 0, eps: 0.0 }, ti, to).unwrap();
    let (p, _) = build_run(&mut dev, b, |d, p| p.write(d, ti, 0, &f32s(&gu)).unwrap());
    let o = as_f16(&p.read(&mut dev, to, 0, (rows * w * 2) as u64).unwrap());
    p.free(&mut dev);
    for i in 0..rows { for j in 0..w {
        let (g, u) = (gu[i * 2 * w + j] as f64, gu[i * 2 * w + w + j] as f64);
        let want = g / (1.0 + (-g).exp()) * u;
        assert!((o[i * w + j] as f64 - want).abs() <= want.abs() * 2f64.powi(-10) + 1e-6, "swiglu {i} {j}");
    } }
    assert_no_validation_messages(&dev);
}

#[test]
fn t0_attn_gqa_causal() {
    let mut dev = open();
    let mut r = Rng(16);
    let (rows, heads, hkv, ctx, hd) = (6usize, 10usize, 2usize, 256usize, 64usize);
    let q = rf16(&rnd(&mut r, rows * heads * hd, 1.0));
    let kc = rf16(&rnd(&mut r, ctx * hkv * hd, 1.0));
    let vc = rf16(&rnd(&mut r, ctx * hkv * hd, 1.0));
    let lens = [1u32, 2, 33, 64, 200, 255];
    let scale = 0.015625f32 * 8.0;
    let mut b = Builder::for_device(&dev);
    let (tq, tk, tv) = (b.tensor("q", Kind::Input, (q.len() * 2) as u64), b.tensor("k", Kind::Input, (kc.len() * 2) as u64), b.tensor("v", Kind::Input, (vc.len() * 2) as u64));
    let (to, tl) = (b.tensor("o", Kind::Output, (rows * heads * hd * 4) as u64), b.tensor("l", Kind::Input, (rows * 4) as u64));
    ops::forced::attn_gqa(&mut b, "a", AttnGqaSpec { WG_X: 64, D: 64, CH: 32, MAXCH: 8, OUT_F32: true, G: 5, SLOTTED: false, IN_F32: false }, AttnGqaPush { HKV: hkv as u32, CTX: ctx as u32, q_st: (heads * hd) as u32, o_st: (heads * hd) as u32, scale }, rows as u32, heads as u32, tq, tk, tv, to, tl).unwrap();
    let (p, _) = build_run(&mut dev, b, |d, p| { p.write(d, tq, 0, &f16s(&q)).unwrap(); p.write(d, tk, 0, &f16s(&kc)).unwrap(); p.write(d, tv, 0, &f16s(&vc)).unwrap(); p.write(d, tl, 0, &u32s(&lens)).unwrap(); });
    let o = as_f32(&p.read(&mut dev, to, 0, (rows * heads * hd * 4) as u64).unwrap());
    p.free(&mut dev);
    let mut caught = false;
    for i in 0..rows { for h in 0..heads {
        let kh = h / 5;
        let att = |n: usize| -> Vec<f64> {
            let s: Vec<f64> = (0..n).map(|j| (0..hd).map(|d| q[(i * heads + h) * hd + d] as f64 * kc[(j * hkv + kh) * hd + d] as f64).sum::<f64>() * scale as f64).collect();
            let mx = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let e: Vec<f64> = s.iter().map(|x| (x - mx).exp()).collect();
            let z: f64 = e.iter().sum();
            (0..hd).map(|d| (0..n).map(|j| e[j] * vc[(j * hkv + kh) * hd + d] as f64).sum::<f64>() / z).collect()
        };
        let n = lens[i] as usize;
        let want = att(n);
        for d in 0..hd { let got = o[(i * heads + h) * hd + d] as f64; assert!((got - want[d]).abs() <= 2e-5, "attn row {i} head {h} d {d}: {got} vs {}", want[d]); }
        // mutation: one more key (a non-causal leak) must be visible
        if n + 1 <= ctx && n > 1 { let leak = att(n + 1); if (0..hd).any(|d| (o[(i * heads + h) * hd + d] as f64 - leak[d]).abs() > 2e-5) { caught = true; } }
    } }
    assert!(caught, "mutation control (one extra key) not caught");
    assert_no_validation_messages(&dev);
}

/// K18 with heads of `hd` and `g` query heads per workgroup (of heads / hkv per KV head).
#[allow(clippy::too_many_arguments)]
fn flash(dev: &mut Device, rows: usize, q: &[f32], kc: &[f32], vc: &[f32], lens: &[u32], heads: usize, hkv: usize, ctx: usize, scale: f32, hd: usize, g: u32) -> Vec<f32> {
    let mut b = Builder::for_device(&dev);
    let (tq, tk, tv) = (b.tensor("q", Kind::Input, (q.len() * 2) as u64), b.tensor("k", Kind::Input, (kc.len() * 2) as u64), b.tensor("v", Kind::Input, (vc.len() * 2) as u64));
    let (to, tl) = (b.tensor("o", Kind::Output, (rows * heads * hd * 4) as u64), b.tensor("l", Kind::Input, (rows * 4) as u64));
    let gh = (heads / hkv) as u32;
    ops::forced::attn_flash(&mut b, "f", AttnFlashSpec { WG_X: 32 * g, SG: 32, G: g, OUT_F32: true, D: hd as u32, GH: if g == gh { 0 } else { gh } }, AttnFlashPush { R: rows as u32, HKV: hkv as u32, CTX: ctx as u32, q_st: (heads * hd) as u32, o_st: (heads * hd) as u32, scale }, heads as u32, tq, tk, tv, to, tl).unwrap();
    let (p, _) = build_run(dev, b, |d, p| { p.write(d, tq, 0, &f16s(q)).unwrap(); p.write(d, tk, 0, &f16s(kc)).unwrap(); p.write(d, tv, 0, &f16s(vc)).unwrap(); p.write(d, tl, 0, &u32s(lens)).unwrap(); });
    let o = as_f32(&p.read(dev, to, 0, (rows * heads * hd * 4) as u64).unwrap());
    p.free(dev);
    o
}

#[test]
fn t0_attn_flash_oracle_and_invariance() { flash_case(64, 10, 5, 0.125); }

/// Qwen3-4B's shape: heads of 128, 4 query heads per KV head, 2 per workgroup.
#[test]
fn t0_attn_flash_d128_oracle_and_invariance() { flash_case(128, 8, 2, 0.088388346); }

fn flash_case(hd: usize, heads: usize, g: u32, scale: f32) {
    let mut dev = open();
    let mut r = Rng(18);
    let (rows, hkv, ctx) = (32usize, 2usize, 256usize);
    let gh = heads / hkv;
    let q = rf16(&rnd(&mut r, rows * heads * hd, 1.0));
    let kc = rf16(&rnd(&mut r, ctx * hkv * hd, 1.0));
    let vc = rf16(&rnd(&mut r, ctx * hkv * hd, 1.0));
    // a prefill chunk at positions 150..182 (causal), with rows 20.. of a short second tile
    let lens: Vec<u32> = (0..rows as u32).map(|i| if i < 3 { i + 1 } else { 150 + i }).collect();
    let o = flash(&mut dev, rows, &q, &kc, &vc, &lens, heads, hkv, ctx, scale, hd, g);
    let mut caught = false;
    for i in 0..rows { for h in 0..heads {
        let kh = h / gh;
        let att = |n: usize| -> Vec<f64> {
            let s: Vec<f64> = (0..n).map(|j| (0..hd).map(|d| q[(i * heads + h) * hd + d] as f64 * kc[(j * hkv + kh) * hd + d] as f64).sum::<f64>() * scale as f64).collect();
            let mx = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let e: Vec<f64> = s.iter().map(|x| (x - mx).exp()).collect();
            let z: f64 = e.iter().sum();
            (0..hd).map(|d| (0..n).map(|j| e[j] * vc[(j * hkv + kh) * hd + d] as f64).sum::<f64>() / z).collect()
        };
        let n = lens[i] as usize;
        let want = att(n);
        // p is rounded to f16 (2^-11 relative) in numerator and denominator alike
        for d in 0..hd { let got = o[(i * heads + h) * hd + d] as f64; assert!((got - want[d]).abs() <= 2e-3, "flash row {i} head {h} d {d}: {got} vs {}", want[d]); }
        if n > 4 { let leak = att(n + 1); if (0..hd).any(|d| (o[(i * heads + h) * hd + d] as f64 - leak[d]).abs() > 2e-3) { caught = true; } }
    } }
    assert!(caught, "mutation control (one extra key) not caught");
    // invariance: the second tile alone (16 rows) gives the same bits as beside the first
    let half = heads * hd * 16;
    let o2 = flash(&mut dev, 16, &q[half..], &kc, &vc, &lens[16..], heads, hkv, ctx, scale, hd, g);
    assert_eq!(o[half..].iter().map(|x| x.to_bits()).collect::<Vec<_>>(), o2.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "a tile's bits depend on its neighbour");
    // keys at or past every row's length never reach a result: garbage there changes no bit
    let nmax = *lens.iter().max().unwrap() as usize;
    let (mut kg, mut vg) = (kc.clone(), vc.clone());
    for j in nmax..ctx { for x in 0..hkv * hd { kg[j * hkv * hd + x] = rf16(&[r.sym(60.0) as f32])[0]; vg[j * hkv * hd + x] = rf16(&[r.sym(60.0) as f32])[0]; } }
    let og = flash(&mut dev, rows, &q, &kg, &vg, &lens, heads, hkv, ctx, scale, hd, g);
    let diff = o.iter().zip(&og).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    let where_: Vec<(usize, usize, usize, f32, f32)> = o.iter().zip(&og).enumerate().filter(|(_, (a, b))| a.to_bits() != b.to_bits()).map(|(i, (a, b))| (i / (heads * hd), (i / hd) % heads, i % hd, *a, *b)).take(20).collect();
    assert_eq!(diff, 0, "{diff} outputs depend on keys past the rows' lengths (row, head, dim, a, b): {where_:?} lens {lens:?}");
    // Not asserted: a row's bits independent of its tile's other rows. The matrix units' sums moved by
    // 1 ulp with the V of keys whose p was 0 (MEASURED), so they are not; tiles are fixed at rows
    // 16t .. 16t + 15 of the sequence in every chunking instead (T4).
    assert_no_validation_messages(&dev);
}

/// The T4 model: GRANITE_LM_ARCH names it (granite-4.2-3b by default, qwen3-4b-instruct-2507 or qwen3.5-4b).
fn lm_arch() -> &'static spirivia_infer::models::granite_lm::Arch {
    use spirivia_infer::models::granite_lm::{arch, GRANITE};
    match std::env::var("GRANITE_LM_ARCH") { Ok(n) => arch(&n).unwrap_or_else(|| panic!("GRANITE_LM_ARCH {n}")), _ => &GRANITE }
}

/// T4: the logits of a prompt's continuation are bit-identical whichever buckets chunk its prefill.
#[test]
#[ignore]
fn t4_chunking_changes_no_bit() {
    use spirivia_infer::models::granite_lm::{self, GraniteLm};
    let blob = std::env::var("GRANITE_LM_BLOB").expect("GRANITE_LM_BLOB");
    let dir = std::env::var("GRANITE_LM_DIR").expect("GRANITE_LM_DIR");
    let mut dev = open();
    let mut g = GraniteLm::load_arch(&mut dev, lm_arch(), std::path::Path::new(&dir), std::path::Path::new(&blob), granite_lm::DEFAULT_DEC, granite_lm::SLICE_MS).unwrap();
    let mut r = Rng(4);
    let prompt: Vec<u32> = (0..700).map(|_| (r.next() % 100000) as u32).collect();
    let forced: Vec<u32> = (0..6).map(|_| (r.next() % 100000) as u32).collect();
    let mut outs = Vec::new();
    for b in [vec![32], vec![32], vec![128], granite_lm::CHUNKS.to_vec()] {
        let mut run = g.start_with(&mut dev, prompt.clone(), 6, Some(forced.clone()), true, &b).unwrap();
        while !run.done { g.step(&mut dev, &mut run).unwrap(); }
        outs.push(run.steps.iter().map(|s| (s.top.iter().map(|(i, v)| (*i, v.to_bits())).collect::<Vec<_>>(), s.lse.to_bits())).collect::<Vec<_>>());
    }
    assert_eq!(outs[0], outs[1], "the same plan twice (determinism)");
    assert_eq!(outs[0], outs[2], "32-row vs 128-row chunks");
    assert_eq!(outs[0], outs[3], "32-row vs the default plan");
    assert_no_validation_messages(&dev);
    g.free(&mut dev);
}

#[test]
#[ignore]
fn t4_prefix_reuse_changes_no_bit() {
    use spirivia_infer::models::granite_lm::{self, GraniteLm, TILE};
    use spirivia_infer::plan::HARD_SLICE_MS;
    let blob = std::env::var("GRANITE_LM_BLOB").expect("GRANITE_LM_BLOB");
    let dir = std::env::var("GRANITE_LM_DIR").expect("GRANITE_LM_DIR");
    let mut dev = open();
    let mut g = GraniteLm::load_arch(&mut dev, lm_arch(), std::path::Path::new(&dir), std::path::Path::new(&blob), granite_lm::DEFAULT_DEC, granite_lm::SLICE_MS).unwrap();
    assert!(g.prefix_reuse, "prefix reuse is on by default");
    let mut r = Rng(5);
    let mut tok = |n: usize| -> Vec<u32> { (0..n).map(|_| (r.next() % 100000) as u32).collect() };
    let a = tok(700);
    let forced = tok(6);
    // b: a's first 517 tokens (a cut inside a tile), then new ones; c: all of a plus more (an agent's
    // next turn); d: shares nothing past token 0.
    let b: Vec<u32> = a[..517].iter().copied().chain(tok(150)).collect();
    let c: Vec<u32> = a.iter().copied().chain(forced.iter().copied()).chain(tok(90)).collect();
    let d: Vec<u32> = std::iter::once(a[0]).chain(tok(60)).collect();
    let bits = |run: &granite_lm::Run| run.steps.iter().map(|s| (s.top.iter().map(|(i, v)| (*i, v.to_bits())).collect::<Vec<_>>(), s.lse.to_bits())).collect::<Vec<_>>();
    let go = |g: &mut GraniteLm, dev: &mut Device, p: &[u32]| { let run = g.generate(dev, p.to_vec(), 6, Some(forced.clone()), true).unwrap(); (bits(&run), run.reused) };
    if g.arch().hybrid.is_some() {
        // a hybrid resumes only at its checkpoint (the last whole tile of the previous prefill), with
        // the DeltaNet states copied back: c extends a (688 rows), b and d share less than a tile of c
        let mut warm = Vec::new();
        for p in [&a, &c, &b, &a, &d] { warm.push(go(&mut g, &mut dev, p)); }
        assert_eq!(warm.iter().map(|x| x.1).collect::<Vec<_>>(), vec![0, 688, 0, 0, 0], "rows resumed from the checkpoint");
        let mut cold = Vec::new();
        for p in [&a, &c, &b, &a, &d] { g.forget_prefix(); cold.push(go(&mut g, &mut dev, p)); }
        for (i, (w, c)) in warm.iter().zip(&cold).enumerate() { assert_eq!(w.0, c.0, "prompt {i}: the checkpoint changed the logits"); }
        // mutation control: d's states and rows claimed as a's must change c's logits
        g.claim_ckpt_for_test(a[..688].to_vec(), a[..699].to_vec());
        let lied = go(&mut g, &mut dev, &c);
        assert_eq!(lied.1, 688);
        assert_ne!(lied.0, cold[1].0, "stale states reused without a trace");
        assert!(g.max_slice_ms <= HARD_SLICE_MS && g.snap_stats.max_copy_ms <= HARD_SLICE_MS, "a submission took {:.2} ms", g.max_slice_ms);
        assert_no_validation_messages(&dev);
        g.free(&mut dev);
        return;
    }
    // with reuse, in sequence: a, b (reuses a), a (reuses b's prefix), c (reuses a), d
    let mut warm = Vec::new();
    for p in [&a, &b, &a, &c, &d] { warm.push(go(&mut g, &mut dev, p)); }
    assert_eq!(warm.iter().map(|x| x.1).collect::<Vec<_>>(), vec![0, 512, 512, 688, 0], "reused rows: whole tiles of the prefill-written common prefix");
    assert!(warm[1].1 % TILE == 0);
    // without: each prompt from position 0
    let mut cold = Vec::new();
    for p in [&a, &b, &a, &c, &d] { g.forget_prefix(); cold.push(go(&mut g, &mut dev, p)); }
    assert!(cold.iter().all(|x| x.1 == 0));
    for (i, (w, c)) in warm.iter().zip(&cold).enumerate() { assert_eq!(w.0, c.0, "prompt {i}: reused prefix changed the logits"); }
    // snapshots: d overwrites a's rows after a copy of them is saved; a again restores them (and b
    // restores its shared tiles), bit-identical to the cold runs
    g.set_snapshot_budget(&mut dev, 4 * 4096 * g.arch().row_bytes());
    g.forget_prefix();
    let mut snap = Vec::new();
    for p in [&a, &d, &a, &b, &d, &c] { snap.push(go(&mut g, &mut dev, p)); }
    assert_eq!(snap.iter().map(|x| x.1).collect::<Vec<_>>(), vec![0, 0, 688, 512, 0, 688], "rows served from the cache or a snapshot");
    for (w, c) in snap.iter().zip([&cold[0], &cold[4], &cold[0], &cold[1], &cold[4], &cold[3]]) { assert_eq!(w.0, c.0, "a restored prefix changed the logits"); }
    let st = g.snap_stats.clone();
    eprintln!("snapshots {:?}, {} held, {} MiB", st, g.snapshots(), g.snapshot_bytes() >> 20);
    assert!(st.saved_rows > 0 && st.restored_rows > 0 && st.max_copy_ms <= HARD_SLICE_MS);
    g.set_snapshot_budget(&mut dev, 0);
    assert_eq!(g.snapshots(), 0, "a zero budget frees every snapshot");
    // mutation control: cache rows that are not what the prefix claims (a's rows labelled as b's) must
    // change b's logits, so the equalities above are not vacuous
    go(&mut g, &mut dev, &a);
    g.claim_prefix_for_test(b[..b.len() - 1].to_vec());
    let lied = go(&mut g, &mut dev, &b);
    assert_eq!(lied.1, 656);
    assert_ne!(lied.0, cold[1].0, "stale rows reused without a trace");
    assert!(g.max_slice_ms <= HARD_SLICE_MS, "a submission took {:.2} ms", g.max_slice_ms);
    assert_no_validation_messages(&dev);
    g.free(&mut dev);
}
