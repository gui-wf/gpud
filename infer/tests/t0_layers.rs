//! T0, part 2: K4 norm, K5a-d attention, K6 conv1d, K7 conv2d, K8 features, K9 vocab, K10 gather,
//! K11 lstm_cell, K12 pool against the f64 oracle (exact ops bit-equal), with the padding / slot
//! invariance properties each kernel promises, and mutation controls.
mod common;
use common::*;
use spirivia_infer::oracle as o;
use spirivia_infer::ops;
use spirivia_infer::plan::{Builder, Kind, T};
use spirivia_infer::vk::*;

fn check(name: &str, gpu: &[f32], refv: &[f64], bound: &[f64]) -> f64 {
    assert_eq!(gpu.len(), refv.len(), "{name}: length");
    let mut worst: f64 = 0.0;
    for i in 0..gpu.len() {
        let (g, r) = (gpu[i] as f64, refv[i]);
        let q = (g - r).abs() / bound[i].max(1e-300);
        assert!(q <= 1.0, "{name}[{i}]: gpu {g:e} ref {r:e} err {:e} bound {:e}", (g - r).abs(), bound[i]);
        worst = worst.max(q);
    }
    eprintln!("{name}: worst error / bound = {worst:.3}");
    worst
}

fn bits_eq(name: &str, a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for i in 0..a.len() { assert_eq!(a[i].to_bits(), b[i].to_bits(), "{name}[{i}]: {} vs {}", a[i], b[i]); }
}

/// One-op (or few-op) program runner: inputs written, outputs read back as raw bytes.
struct Run { b: Builder, inputs: Vec<(T, Vec<u8>)>, outputs: Vec<(T, u64)> }
impl Run {
    fn new(dev: &Device) -> Run { Run { b: Builder::new().aligned_for(dev), inputs: vec![], outputs: vec![] } }
    fn input(&mut self, name: &str, data: Vec<u8>) -> T { let t = self.b.tensor(name, Kind::Input, data.len() as u64); self.inputs.push((t, data)); t }
    fn output(&mut self, name: &str, bytes: u64) -> T { let t = self.b.tensor(name, Kind::Output, bytes); self.outputs.push((t, bytes)); t }
    fn go(self, dev: &mut Device) -> Vec<Vec<u8>> {
        let inputs = self.inputs;
        let (p, _) = build_run(dev, self.b, |d, p| for (t, v) in &inputs { p.write(d, *t, 0, v).unwrap(); });
        let out = self.outputs.iter().map(|(t, n)| p.read(dev, *t, 0, *n).unwrap()).collect();
        p.free(dev);
        out
    }
}

// ------------------------------------------------------------------------------------------------ K4

#[test]
fn k4_norm_modes() {
    let mut dev = open();
    for (rows, w, mode, in32) in [(7usize, 1280usize, 0u32, false), (5, 100, 0, true), (6, 333, 1, false), (3, 64, 2, true), (4, 1024, 0, false)] {
        let mut r = Rng((rows * w) as u64 + mode as u64);
        let x: Vec<f32> = (0..rows * w).map(|_| (r.normal() * 3.0 + 1.5) as f32).collect();
        let x = if in32 { x } else { rf16(&x) };
        let na = if mode == 1 { rows } else { w };
        let g: Vec<f32> = (0..na).map(|_| (1.0 + r.sym(0.3)) as f32).collect();
        let bt: Vec<f32> = (0..na).map(|_| r.sym(0.2) as f32).collect();
        let mut run = Run::new(&dev);
        let tx = run.input("x", if in32 { f32s(&x) } else { f16s(&x) });
        let tg = (mode < 2).then(|| run.input("g", f32s(&g)));
        let tb = (mode < 2).then(|| run.input("b", f32s(&bt)));
        let ty = run.output("y", (rows * w * 4) as u64);
        ops::forced::norm(&mut run.b, "norm", NormSpec { WG_X: 256, MODE: mode, IN_F32: in32, OUT_F32: true },
            NormPush { rows: rows as u32, W: w as u32, ldi: w as u32, ldo: w as u32, gridx: 0, eps: 1e-5, rpb: 0, rbase: 0 }, tx, ty, tg, tb).unwrap();
        let out = as_f32(&run.go(&mut dev)[0]);
        let (rv, e) = o::layernorm(rows, w, &x, w, (mode < 2).then_some(&g[..]), (mode < 2).then_some(&bt[..]), mode == 1, 1e-5f32 as f64);
        let bd: Vec<f64> = rv.iter().zip(&e).map(|(y, e)| e + o::out32(*y)).collect();
        check(&format!("k4 mode{mode} {rows}x{w} in32={in32}"), &out, &rv, &bd);
    }
    assert_no_validation_messages(&dev);
}

// ----------------------------------------------------------------------------------------------- K5a

fn rand16(r: &mut Rng, n: usize, s: f64) -> Vec<f32> { rf16(&(0..n).map(|_| (r.normal() * s) as f32).collect::<Vec<_>>()) }

/// q/k/v laid out [b, t, h, d].
#[allow(clippy::too_many_arguments)]
fn bidir(dev: &mut Device, bsz: usize, h: usize, tq: usize, tk: usize, d: usize, q: &[f32], k: &[f32], v: &[f32], klen: Option<&[u32]>, scale: f32, chunk: bool) -> Vec<f32> {
    let mut run = Run::new(&dev);
    let tqt = run.input("q", f16s(q));
    let tkt = run.input("k", f16s(k));
    let tvt = run.input("v", f16s(v));
    let tl = klen.map(|l| run.input("klen", u32s(l)));
    let to = run.output("o", (bsz * tq * h * d * 4) as u64);
    let hd = (h * d) as u32;
    let p = AttnBidirPush { Tq: tq as u32, Tk: tk as u32, q_st: hd, q_sh: d as u32, q_sb: tq as u32 * hd, k_st: hd, k_sh: d as u32, k_sb: tk as u32 * hd,
        v_st: hd, v_sh: d as u32, v_sb: tk as u32 * hd, o_st: hd, o_sh: d as u32, o_sb: tq as u32 * hd, scale };
    ops::forced::attn_bidir(&mut run.b, "attn", AttnBidirSpec { WG_X: 64, D: d as u32, KC: 32, OUT_F32: true, HAS_KLEN: klen.is_some(), QKV_F32: false, CHUNK_ACC: chunk }, p, bsz as u32, h as u32, tqt, tkt, tvt, to, tl).unwrap();
    as_f32(&run.go(dev)[0])
}

#[test]
fn k5a_attn_bidir_masked_and_padding_invariant() {
    let mut dev = open();
    // the per-key form and the CHUNK_ACC form (per-chunk sums, merged), each against the oracle
    for chunk in [false, true] {
    let (bsz, h, tq, tk, d) = (2usize, 3usize, 50usize, 70usize, 64usize);
    let mut r = Rng(51);
    let q = rand16(&mut r, bsz * tq * h * d, 1.0);
    let k = rand16(&mut r, bsz * tk * h * d, 1.0);
    let v = rand16(&mut r, bsz * tk * h * d, 1.0);
    let klen = [70u32, 33];
    let scale = 0.125f32;
    let g = bidir(&mut dev, bsz, h, tq, tk, d, &q, &k, &v, Some(&klen), scale, chunk);
    let mut rv = vec![0.0; g.len()];
    let mut bd = vec![0.0; g.len()];
    for b in 0..bsz { for hh in 0..h { for i in 0..tq {
        let qi: Vec<f64> = (0..d).map(|x| q[((b * tq + i) * h + hh) * d + x] as f64).collect();
        let kk: Vec<Vec<f64>> = (0..klen[b] as usize).map(|j| (0..d).map(|x| k[((b * tk + j) * h + hh) * d + x] as f64).collect()).collect();
        let vv: Vec<Vec<f64>> = (0..klen[b] as usize).map(|j| (0..d).map(|x| v[((b * tk + j) * h + hh) * d + x] as f64).collect()).collect();
        let (oo, ee) = o::attend(&qi, &kk, &vv, scale as f64, None, None);
        for x in 0..d { let idx = ((b * tq + i) * h + hh) * d + x; rv[idx] = oo[x]; bd[idx] = ee[x] + o::out32(oo[x]); }
    } } }
    check(if chunk { "k5a chunk-acc" } else { "k5a" }, &g, &rv, &bd);
    // padding invariance: batch 1 alone with exactly its 33 keys equals its slice in the padded batch
    let k1: Vec<f32> = k[tk * h * d..(tk + 33) * h * d].to_vec();
    let v1: Vec<f32> = v[tk * h * d..(tk + 33) * h * d].to_vec();
    let alone = bidir(&mut dev, 1, h, tq, 33, d, &q[tq * h * d..], &k1, &v1, None, scale, chunk);
    bits_eq("k5a padded == alone", &g[tq * h * d..], &alone);
    // and garbage in the padded keys changes nothing
    let mut kg = k.clone();
    let mut vg = v.clone();
    for j in 33..tk { for x in 0..h * d { kg[(tk + j) * h * d + x] = 1000.0; vg[(tk + j) * h * d + x] = -500.0; } }
    let g2 = bidir(&mut dev, bsz, h, tq, tk, d, &q, &kg, &vg, Some(&klen), scale, chunk);
    bits_eq("k5a pad contents", &g, &g2);
    }
    assert_no_validation_messages(&dev);
}

// ----------------------------------------------------------------------------------------------- K5b

#[test]
fn k5b_attn_relpos_full_and_windowed() {
    let mut dev = open();
    let (h, t, d) = (2usize, 40usize, 64usize);
    let npos = 2 * t - 1;
    let mut r = Rng(52);
    let q = rand16(&mut r, t * h * d, 1.0);
    let k = rand16(&mut r, t * h * d, 1.0);
    let v = rand16(&mut r, t * h * d, 1.0);
    let pe = rand16(&mut r, npos * h * d, 1.0);
    let u: Vec<f32> = (0..h * d).map(|_| r.sym(0.3) as f32).collect();
    let vb: Vec<f32> = (0..h * d).map(|_| r.sym(0.3) as f32).collect();
    let klen = 31u32;
    for win in [0u32, 5] {
        let mut run = Run::new(&dev);
        let (tq_, tk_, tv_, tp_) = (run.input("q", f16s(&q)), run.input("k", f16s(&k)), run.input("v", f16s(&v)), run.input("p", f16s(&pe)));
        let (tu, tvb, tl) = (run.input("u", f32s(&u)), run.input("vb", f32s(&vb)), run.input("klen", u32s(&[klen])));
        let to = run.output("o", (t * h * d * 4) as u64);
        let hd = (h * d) as u32;
        let p = AttnRelposPush { T: t as u32, q_st: hd, q_sh: d as u32, q_sb: 0, k_st: hd, k_sh: d as u32, k_sb: 0, v_st: hd, v_sh: d as u32, v_sb: 0,
            o_st: hd, o_sh: d as u32, o_sb: 0, p_st: hd, p_sh: d as u32, P0: t as i32 - 1, PI: -1, PJ: 1, WIN: win, scale: 0.125, Q0: 0, H0: 0, C0: 0, CN: 0, NH: 0 };
        // thread per query: the subgroup it requires is not used; 64 where the device can require it
        let sg = if dev.caps().can_require(64) { 64 } else { dev.caps().sg_default };
        ops::forced::attn_relpos(&mut run.b, "relpos", AttnRelposSpec { WG_X: 64, D: d as u32, KC: 32, OUT_F32: true, HAS_KLEN: true, SG: sg, ..Default::default() }, p, 1, h as u32, npos as u32,
            tq_, tk_, tv_, tp_, to, tu, tvb, Some(tl)).unwrap();
        let g = as_f32(&run.go(&mut dev)[0]);
        let mut rv = vec![0.0; g.len()];
        let mut bd = vec![0.0; g.len()];
        for hh in 0..h { for i in 0..t {
            let lo = if win > 0 { i.saturating_sub(win as usize) } else { 0 };
            let hi = if i >= klen as usize { lo } else if win > 0 { (i + win as usize + 1).min(klen as usize) } else { klen as usize };
            let qu: Vec<f64> = (0..d).map(|x| q[(i * h + hh) * d + x] as f64 + u[hh * d + x] as f64).collect();
            let qv: Vec<f64> = (0..d).map(|x| q[(i * h + hh) * d + x] as f64 + vb[hh * d + x] as f64).collect();
            let js: Vec<usize> = (lo..hi).collect();
            let kk: Vec<Vec<f64>> = js.iter().map(|&j| (0..d).map(|x| k[(j * h + hh) * d + x] as f64).collect()).collect();
            let vv: Vec<Vec<f64>> = js.iter().map(|&j| (0..d).map(|x| v[(j * h + hh) * d + x] as f64).collect()).collect();
            let pidx = |j: usize| (t - 1 + j - i) as usize;
            let ex: Vec<f64> = js.iter().map(|&j| (0..d).map(|x| qv[x] * pe[(pidx(j) * h + hh) * d + x] as f64).sum()).collect();
            let exa: Vec<f64> = js.iter().map(|&j| (0..d).map(|x| (qv[x] * pe[(pidx(j) * h + hh) * d + x] as f64).abs()).sum::<f64>() * (1.0 + 2.0 * o::U32 * d as f64)).collect();
            let (oo, ee) = o::attend(&qu, &kk, &vv, 0.125, Some(&ex), Some(&exa));
            for x in 0..d { let idx = (i * h + hh) * d + x; rv[idx] = oo[x]; bd[idx] = ee[x] * 1.5 + o::out32(oo[x]) + 1e-38; }
        } }
        check(&format!("k5b win{win}"), &g, &rv, &bd);
        // rows past the length see no key: exact zeros (NeMo masked_fill)
        for i in klen as usize..t { for x in 0..h * d { assert_eq!(g[i * h * d + x].to_bits(), 0, "row {i} not zero"); } }
    }
    assert_no_validation_messages(&dev);
}

// ------------------------------------------------------------------------------------------- K5c/K5d

#[allow(clippy::too_many_arguments)]
fn cached(dev: &mut Device, rows: usize, slots: usize, ctx: usize, h: usize, d: usize, q: &[f32], kc: &[f32], vc: &[f32], len: &[u32], ind: &[u32]) -> Vec<f32> {
    let mut run = Run::new(&dev);
    let (tq, tk, tv) = (run.input("q", f16s(q)), run.input("kc", f16s(kc)), run.input("vc", f16s(vc)));
    let (tl, ti) = (run.input("len", u32s(len)), run.input("ind", u32s(ind)));
    let to = run.output("o", (rows * h * d * 4) as u64);
    let p = AttnCachedPush { H: h as u32, CTX: ctx as u32, q_st: (h * d) as u32, o_st: (h * d) as u32, scale: 0.125 };
    ops::forced::attn_cached(&mut run.b, "cached", AttnCachedSpec { WG_X: 64, D: d as u32, CH: 8, MAXCH: 8, OUT_F32: true }, p, rows as u32, slots as u32, tq, tk, tv, to, tl, ti).unwrap();
    as_f32(&run.go(dev)[0])
}

#[test]
fn k5c_attn_cached_indirection_and_slot_invariance() {
    let mut dev = open();
    let (rows, slots, ctx, h, d) = (3usize, 4usize, 40usize, 2usize, 64usize);
    let mut r = Rng(53);
    let q = rand16(&mut r, rows * h * d, 1.0);
    let kc = rand16(&mut r, slots * ctx * h * d, 1.0);
    let vc = rand16(&mut r, slots * ctx * h * d, 1.0);
    let len = [40u32, 17, 1];
    let ind: Vec<u32> = (0..rows * ctx).map(|i| ((i / ctx) as u32 + (i % ctx) as u32 % 3) % slots as u32).collect();
    let g = cached(&mut dev, rows, slots, ctx, h, d, &q, &kc, &vc, &len, &ind);
    let mut rv = vec![0.0; g.len()];
    let mut bd = vec![0.0; g.len()];
    for row in 0..rows { for hh in 0..h {
        let qi: Vec<f64> = (0..d).map(|x| q[(row * h + hh) * d + x] as f64).collect();
        let base = |j: usize| ((ind[row * ctx + j] as usize * ctx + j) * h + hh) * d;
        let kk: Vec<Vec<f64>> = (0..len[row] as usize).map(|j| (0..d).map(|x| kc[base(j) + x] as f64).collect()).collect();
        let vv: Vec<Vec<f64>> = (0..len[row] as usize).map(|j| (0..d).map(|x| vc[base(j) + x] as f64).collect()).collect();
        let (oo, ee) = o::attend(&qi, &kk, &vv, 0.125, None, None);
        // chunk combine: one more exp and fma per chunk
        for x in 0..d { let i = (row * h + hh) * d + x; rv[i] = oo[x]; bd[i] = ee[x] * 2.0 + o::out32(oo[x]); }
    } }
    check("k5c", &g, &rv, &bd);
    // slot invariance: row 1 moved to row 0 of a one-row dispatch: same bits
    let alone = cached(&mut dev, 1, slots, ctx, h, d, &q[h * d..2 * h * d], &kc, &vc, &len[1..2], &ind[ctx..2 * ctx]);
    bits_eq("k5c alone", &g[h * d..2 * h * d], &alone);
    // mutation control (T4 shape): rows 0 and 2 read each other's indirection: exactly those two differ
    let mut sw = ind.clone();
    for t in 0..ctx { sw.swap(t, 2 * ctx + t); }
    let gs = cached(&mut dev, rows, slots, ctx, h, d, &q, &kc, &vc, &len, &sw);
    let differs = |row: usize| (0..h * d).any(|x| gs[row * h * d + x].to_bits() != g[row * h * d + x].to_bits());
    assert!(differs(0) && differs(2) && !differs(1), "swap must change rows 0 and 2 only");
    assert_no_validation_messages(&dev);
}

#[test]
fn k5d_attn_cross_windows() {
    let mut dev = open();
    let (rows, wins, tk, h, d) = (3usize, 2usize, 50usize, 2usize, 64usize);
    let mut r = Rng(54);
    let q = rand16(&mut r, rows * h * d, 1.0);
    let kc = rand16(&mut r, wins * tk * h * d, 1.0);
    let vc = rand16(&mut r, wins * tk * h * d, 1.0);
    let win = [1u32, 0, 1];
    let mut run = Run::new(&dev);
    let (tq, tkk, tv, tw) = (run.input("q", f16s(&q)), run.input("k", f16s(&kc)), run.input("v", f16s(&vc)), run.input("win", u32s(&win)));
    let to = run.output("o", (rows * h * d * 4) as u64);
    let p = AttnCrossPush { H: h as u32, Tk: tk as u32, q_st: (h * d) as u32, o_st: (h * d) as u32, scale: 0.125 };
    ops::forced::attn_cross(&mut run.b, "cross", AttnCrossSpec { WG_X: 64, D: d as u32, CH: 16, MAXCH: 4, OUT_F32: true }, p, rows as u32, wins as u32, tq, tkk, tv, to, tw).unwrap();
    let g = as_f32(&run.go(&mut dev)[0]);
    let mut rv = vec![0.0; g.len()];
    let mut bd = vec![0.0; g.len()];
    for row in 0..rows { for hh in 0..h {
        let qi: Vec<f64> = (0..d).map(|x| q[(row * h + hh) * d + x] as f64).collect();
        let base = |j: usize| ((win[row] as usize * tk + j) * h + hh) * d;
        let kk: Vec<Vec<f64>> = (0..tk).map(|j| (0..d).map(|x| kc[base(j) + x] as f64).collect()).collect();
        let vv: Vec<Vec<f64>> = (0..tk).map(|j| (0..d).map(|x| vc[base(j) + x] as f64).collect()).collect();
        let (oo, ee) = o::attend(&qi, &kk, &vv, 0.125, None, None);
        for x in 0..d { let i = (row * h + hh) * d + x; rv[i] = oo[x]; bd[i] = ee[x] * 2.0 + o::out32(oo[x]); }
    } }
    check("k5d", &g, &rv, &bd);
    // rows 0 and 2 have the same window but different queries; same query + window -> same bits
    assert_no_validation_messages(&dev);
}

// ------------------------------------------------------------------------------------------------ K6

#[test]
fn k6_conv1d_direct_grouped_depthwise_and_im2col() {
    let mut dev = open();
    // (B, Cin, T, Cout, KS, S, P, DIL, G, act, bias)
    for (bsz, cin, t, cout, ks, s, pd, dil, g, act, bias) in [
        (2usize, 6usize, 50usize, 4usize, 3usize, 2usize, 1i32, 1usize, 1usize, o::ACT_GELU_ERF, true),
        (1, 6, 40, 4, 10, 5, 0, 1, 2, o::ACT_NONE, false),
        (1, 6, 64, 6, 9, 1, 4, 1, 6, o::ACT_SILU, true),
        (1, 4, 30, 4, 3, 1, 2, 2, 1, o::ACT_NONE, true),
    ] {
        let mut r = Rng((cin * t * ks) as u64);
        let x = rand16(&mut r, bsz * cin * t, 1.0);
        let cig = cin / g;
        let w = rand16(&mut r, cout * cig * ks, 0.3);
        let bv: Vec<f32> = (0..cout).map(|_| r.sym(0.2) as f32).collect();
        let tout = ((t as i64 + 2 * pd as i64 - ((ks - 1) * dil) as i64 - 1) / s as i64 + 1) as usize;
        let mut run = Run::new(&dev);
        let (tx, tw) = (run.input("x", f16s(&x)), run.input("w", f16s(&w)));
        let tb = bias.then(|| run.input("b", f32s(&bv)));
        let to = run.output("o", (bsz * cout * tout * 4) as u64);
        let p = Conv1dPush { B: bsz as u32, Cin: cin as u32, T: t as u32, Cout: cout as u32, Tout: tout as u32, KS: ks as u32, S: s as u32, P: pd, DIL: dil as u32, G: g as u32,
            i_sc: t as u32, i_st: 1, i_sb: (cin * t) as u32, o_sc: tout as u32, o_st: 1, o_sb: (cout * tout) as u32, alpha: 1.0 };
        ops::forced::conv1d(&mut run.b, "conv1d", Conv1dSpec { W_F32: false, CO_FAST: false, MODE: 0, ACT: act, HAS_BIAS: bias, HAS_RES: false, RES_FIRST: false, IN_F32: false, OUT_F32: true }, p, tx, Some(tw), to, tb, None).unwrap();
        let gout = as_f32(&run.go(&mut dev)[0]);
        let xa = |b: usize, c: usize, ts: i64| if ts < 0 || ts >= t as i64 { 0.0 } else { x[(b * cin + c) * t + ts as usize] as f64 };
        let epi = o::Epi { alpha: 1.0, act, res_first: false };
        let mut rv = vec![0.0; gout.len()];
        let mut bd = vec![0.0; gout.len()];
        for b in 0..bsz { for co in 0..cout { for tt in 0..tout {
            let (acc, aa, n) = o::conv1d_at(xa, &w, cig, ks, co, co / (cout / g), tt, s, pd as i64, dil, b);
            let (y, e) = epi.apply(acc, aa, n, if bias { bv[co] as f64 } else { 0.0 }, None);
            let i = (b * cout + co) * tout + tt;
            rv[i] = y; bd[i] = e + o::out32(y);
        } } }
        check(&format!("k6 direct ks{ks} s{s} g{g}"), &gout, &rv, &bd);
        // im2col: exact relayout
        let mut run = Run::new(&dev);
        let tx = run.input("x", f16s(&x));
        let cols = cin * ks;
        let to = run.output("col", (bsz * tout * cols * 2) as u64);
        ops::forced::conv1d(&mut run.b, "im2col", Conv1dSpec { W_F32: false, CO_FAST: false, MODE: 1, ..Default::default() }, p, tx, None, to, None, None).unwrap();
        let col = as_f16(&run.go(&mut dev)[0]);
        let mut want = vec![0f32; col.len()];
        for b in 0..bsz { for tt in 0..tout { for ci in 0..cin { for k in 0..ks {
            want[(b * tout + tt) * cols + ci * ks + k] = xa(b, ci, (tt * s) as i64 - pd as i64 + (k * dil) as i64) as f32;
        } } } }
        bits_eq("k6 im2col", &col, &want);
    }
    assert_no_validation_messages(&dev);
}

// ------------------------------------------------------------------------------------------------ K7

#[test]
fn k7_conv2d_direct_residual_and_im2col() {
    let mut dev = open();
    for (bsz, cin, hh, ww, cout, k, s, pd, g, res) in [(1usize, 3usize, 12usize, 10usize, 4usize, 3usize, 2usize, 1i32, 1usize, false), (2, 4, 9, 9, 4, 3, 1, 1, 1, true), (1, 4, 8, 6, 4, 3, 2, 1, 4, false)] {
        let mut r = Rng((cin * hh * ww) as u64 + res as u64);
        let ho = (hh + 2 * pd as usize - k) / s + 1;
        let wo = (ww + 2 * pd as usize - k) / s + 1;
        let x = rand16(&mut r, bsz * cin * hh * ww, 1.0);
        let cig = cin / g;
        let w = rand16(&mut r, cout * cig * k * k, 0.3);
        let bv: Vec<f32> = (0..cout).map(|_| r.sym(0.2) as f32).collect();
        let rs = rand16(&mut r, bsz * cout * ho * wo, 1.0);
        let mut run = Run::new(&dev);
        let (tx, tw, tb) = (run.input("x", f16s(&x)), run.input("w", f16s(&w)), run.input("b", f32s(&bv)));
        let tr = res.then(|| run.input("r", f16s(&rs)));
        let n = bsz * cout * ho * wo;
        let to = run.output("o", (n * 4) as u64);
        let p = Conv2dPush { B: bsz as u32, Cin: cin as u32, H: hh as u32, W: ww as u32, Cout: cout as u32, Ho: ho as u32, Wo: wo as u32, KH: k as u32, KW: k as u32,
            SY: s as u32, SX: s as u32, PY: pd, PX: pd, G: g as u32, alpha: 1.0, lsh: 0 };
        let act = o::ACT_RELU;
        ops::forced::conv2d(&mut run.b, "conv2d", Conv2dSpec { W_F32: false, MODE: 0, ACT: act, HAS_BIAS: true, HAS_RES: res, RES_FIRST: true, IN_F32: false, OUT_F32: true, VEC8: false }, p, tx, Some(tw), to, Some(tb), tr).unwrap();
        let gout = as_f32(&run.go(&mut dev)[0]);
        let xa = |b: usize, c: usize, y: i64, xx: i64| if y < 0 || xx < 0 || y >= hh as i64 || xx >= ww as i64 { 0.0 } else { x[((b * cin + c) * hh + y as usize) * ww + xx as usize] as f64 };
        let epi = o::Epi { alpha: 1.0, act, res_first: true };
        let mut rv = vec![0.0; n];
        let mut bd = vec![0.0; n];
        for b in 0..bsz { for co in 0..cout { for y in 0..ho { for xx in 0..wo {
            let gi = co / (cout / g);
            let (mut acc, mut aa) = (0.0, 0.0);
            for ci in 0..cig { for ky in 0..k { for kx in 0..k {
                let v = w[((co * cig + ci) * k + ky) * k + kx] as f64 * xa(b, gi * cig + ci, (y * s + ky) as i64 - pd as i64, (xx * s + kx) as i64 - pd as i64);
                acc += v; aa += v.abs();
            } } }
            let i = ((b * cout + co) * ho + y) * wo + xx;
            let (val, e) = epi.apply(acc, aa, cig * k * k, bv[co] as f64, res.then(|| rs[i] as f64));
            rv[i] = val; bd[i] = e + o::out32(val);
        } } } }
        check(&format!("k7 direct s{s} g{g} res{res}"), &gout, &rv, &bd);
        let mut run = Run::new(&dev);
        let tx = run.input("x", f16s(&x));
        let cols = cin * k * k;
        let to = run.output("col", (bsz * ho * wo * cols * 2) as u64);
        ops::forced::conv2d(&mut run.b, "im2col", Conv2dSpec { W_F32: false, MODE: 1, ..Default::default() }, p, tx, None, to, None, None).unwrap();
        let col = as_f16(&run.go(&mut dev)[0]);
        let mut want = vec![0f32; col.len()];
        for b in 0..bsz { for y in 0..ho { for xx in 0..wo { for ci in 0..cin { for ky in 0..k { for kx in 0..k {
            want[((b * ho + y) * wo + xx) * cols + (ci * k + ky) * k + kx] = xa(b, ci, (y * s + ky) as i64 - pd as i64, (xx * s + kx) as i64 - pd as i64) as f32;
        } } } } } }
        bits_eq("k7 im2col", &col, &want);
    }
    assert_no_validation_messages(&dev);
}

// ------------------------------------------------------------------------------------------------ K8

fn feat(dev: &mut Device, s: FeaturesSpec, p: FeaturesPush, x: &[f32], aux: Option<&[f32]>, nout: usize) -> Vec<f32> {
    let mut run = Run::new(&dev);
    let tx = run.input("x", f32s(x));
    let ta = aux.map(|a| run.input("aux", f32s(a)));
    let to = run.output("o", (nout * 4) as u64);
    ops::forced::features(&mut run.b, "features", s, p, tx, ta, to).unwrap();
    as_f32(&run.go(dev)[0])
}

#[test]
fn k8_features_modes() {
    let mut dev = open();
    let mut r = Rng(58);
    let n = 4000usize;
    let x: Vec<f32> = (0..n).map(|i| ((i as f64 * 0.05).sin() * 0.3 + r.sym(0.05)) as f32).collect();
    // FRAME, Whisper: centred reflect pad 200, L 400 hann, NFFT 400
    let (l, hop, nfft) = (400usize, 160usize, 400usize);
    let f = n / hop + 1;
    let win: Vec<f32> = (0..l).map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / l as f64).cos()) as f32).collect();
    let p = FeaturesPush { n: n as u32, F: f as u32, NFFT: nfft as u32, L: l as u32, HOP: hop as u32, off: 200, scale: 1.0, ..Default::default() };
    let g = feat(&mut dev, FeaturesSpec { MODE: 0, PAD: 1, REMOVE_DC: false, KIND: 0 }, p, &x, Some(&win), f * nfft);
    let refl = |s: i64| { let nn = n as i64; let mut s = s; if s < 0 { s = -s; } if s >= nn { s = 2 * (nn - 1) - s; } x[s as usize] as f64 };
    let mut rv = vec![0.0; f * nfft];
    let mut bd = vec![0.0; f * nfft];
    for fi in 0..f { for i in 0..l { let v = refl((fi * hop + i) as i64 - 200) * win[i] as f64; rv[fi * nfft + i] = v; bd[fi * nfft + i] = 2.0 * o::U32 * v.abs() + 1e-45; } }
    check("k8 frame whisper", &g, &rv, &bd);
    // FRAME, Kaldi: no pad, scale 32768, DC removal, preemphasis 0.97, povey window, NFFT 512
    let (l, nfft) = (400usize, 512usize);
    let f = (n - l) / hop + 1;
    let pw: Vec<f32> = (0..l).map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (l - 1) as f64).cos()).powf(0.85) as f32).collect();
    let p = FeaturesPush { n: n as u32, F: f as u32, NFFT: nfft as u32, L: l as u32, HOP: hop as u32, off: 0, scale: 32768.0, c: 0.97, ..Default::default() };
    let g = feat(&mut dev, FeaturesSpec { MODE: 0, PAD: 0, REMOVE_DC: true, KIND: 0 }, p, &x, Some(&pw), f * nfft);
    let mut rv = vec![0.0; f * nfft];
    let mut bd = vec![0.0; f * nfft];
    for fi in 0..f {
        let fr: Vec<f64> = (0..l).map(|i| (x[fi * hop + i] * 32768.0) as f64).collect();
        let mean = fr.iter().sum::<f64>() / l as f64;
        let sabs = fr.iter().map(|v| v.abs()).sum::<f64>() / l as f64;
        let em = (l as f64 + 2.0) * o::U32 * sabs;
        let d: Vec<f64> = fr.iter().map(|v| v - mean).collect();
        for i in 0..l {
            let prev = d[if i == 0 { 0 } else { i - 1 }];
            let c = 0.97f32 as f64;
            let y = d[i] - c * prev;
            let e = em * (1.0 + c) + o::U32 * (d[i].abs() + prev.abs() * c * 2.0 + y.abs() * 2.0);
            rv[fi * nfft + i] = y * pw[i] as f64;
            bd[fi * nfft + i] = (e + o::U32 * y.abs()) * pw[i] as f64 + 1e-45;
        }
    }
    check("k8 frame kaldi", &g, &rv, &bd);
    // POWER
    let (ff, nb) = (7usize, 201usize);
    let spec: Vec<f32> = (0..ff * 2 * nb).map(|_| r.sym(3.0) as f32).collect();
    let g = feat(&mut dev, FeaturesSpec { MODE: 1, ..Default::default() }, FeaturesPush { F: ff as u32, NB: nb as u32, ld: (2 * nb) as u32, ..Default::default() }, &spec, None, ff * nb);
    let rv: Vec<f64> = (0..ff * nb).map(|i| { let (fi, b) = (i / nb, i % nb); let (re, im) = (spec[fi * 2 * nb + b] as f64, spec[fi * 2 * nb + nb + b] as f64); re * re + im * im }).collect();
    let bd: Vec<f64> = rv.iter().map(|v| 2.0 * o::U32 * v + 1e-45).collect();
    check("k8 power", &g, &rv, &bd);
    // LOG (Whisper: log10 of max(x, 1e-10)); and NeMo guard 2^-24
    let xs: Vec<f32> = (0..3000).map(|i| if i % 50 == 0 { 0.0 } else { (r.unif() * 10f64.powf(r.sym(6.0))) as f32 }).collect();
    for (guard, floor, mul) in [(0.0f32, 1e-10f32, (1.0 / std::f64::consts::LN_10) as f32), (2f32.powi(-24), 0.0, 1.0)] {
        let g = feat(&mut dev, FeaturesSpec { MODE: 2, ..Default::default() }, FeaturesPush { n: xs.len() as u32, guard, floor_: floor, mul, ..Default::default() }, &xs, None, xs.len());
        let rv: Vec<f64> = xs.iter().map(|v| ((*v + guard).max(floor) as f64).ln() * mul as f64).collect();
        let bd: Vec<f64> = xs.iter().zip(&rv).map(|(v, y)| { let a = ((*v + guard).max(floor)) as f64; (2.0 * o::U32 + o::FN_ULPS * o::ulp32(a.ln()) ) * mul as f64 + 2.0 * o::U32 * y.abs() + if guard != 0.0 { o::U32 * (*v as f64 + guard as f64) / a } else { 0.0 } }).collect();
        check(&format!("k8 log guard{guard}"), &g, &rv, &bd);
    }
    // GMAX + WNORM
    let g = feat(&mut dev, FeaturesSpec { MODE: 3, ..Default::default() }, FeaturesPush { n: xs.len() as u32, ..Default::default() }, &xs, None, 1);
    let mx = xs.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    assert_eq!(g[0].to_bits(), mx.to_bits());
    let lg: Vec<f32> = xs.iter().map(|v| (v.max(1e-10)).log10()).collect();
    let gm = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let g = feat(&mut dev, FeaturesSpec { MODE: 4, ..Default::default() }, FeaturesPush { n: lg.len() as u32, ..Default::default() }, &lg, Some(&[gm]), lg.len());
    let rv: Vec<f64> = lg.iter().map(|v| ((*v as f64).max(gm as f64 - 8.0) + 4.0) / 4.0).collect();
    let bd: Vec<f64> = rv.iter().map(|y| 3.0 * o::U32 * (y.abs() * 4.0 + (gm as f64).abs() + 8.0)).collect();
    check("k8 wnorm", &g, &rv, &bd);
    // PREEMPH
    let g = feat(&mut dev, FeaturesSpec { MODE: 5, ..Default::default() }, FeaturesPush { n: n as u32, c: 0.97, ..Default::default() }, &x, None, n);
    let rv: Vec<f64> = (0..n).map(|i| if i == 0 { x[0] as f64 } else { x[i] as f64 - 0.97f32 as f64 * x[i - 1] as f64 }).collect();
    let bd: Vec<f64> = (0..n).map(|i| if i == 0 { 0.0 } else { o::U32 * (2.0 * (x[i - 1] as f64).abs() + rv[i].abs()) + 1e-45 }).collect();
    check("k8 preemph", &g, &rv, &bd);
    // COLNORM: CMN (KIND 0) and NeMo per_feature (KIND 1), valid rows < F, the rest written +0.0
    let (fr, cols, valid) = (300usize, 80usize, 250usize);
    let m: Vec<f32> = (0..fr * cols).map(|_| (r.normal() * 2.0 - 5.0) as f32).collect();
    for kind in [0u32, 1] {
        let g = feat(&mut dev, FeaturesSpec { MODE: 6, KIND: kind, ..Default::default() }, FeaturesPush { F: fr as u32, ld: cols as u32, cols: cols as u32, valid: valid as u32, eps: 1e-5, ..Default::default() }, &m, None, fr * cols);
        let mut rv = vec![0.0; fr * cols];
        let mut bd = vec![0.0; fr * cols];
        for c in 0..cols {
            let col: Vec<f64> = (0..valid).map(|t| m[t * cols + c] as f64).collect();
            let (mean, var) = o::mean_var(&col, 1);
            let sabs = col.iter().map(|v| v.abs()).sum::<f64>() / valid as f64;
            let em = (valid as f64 + 2.0) * o::U32 * sabs;
            let den = var.sqrt() + 1e-5f32 as f64;
            let eden = (0.5 * ((valid as f64 + 4.0) * o::U32 + 2.0 * em * col.iter().map(|v| (v - mean).abs()).sum::<f64>() / valid as f64 / var.max(1e-300)) * var.sqrt() + 2.0 * o::U32 * den) / den;
            for t in 0..valid {
                let d = m[t * cols + c] as f64 - mean;
                let ed = em + o::U32 * d.abs();
                let (y, e) = if kind == 0 { (d, ed) } else { (d / den, ed / den + (d / den).abs() * (eden + 2.0 * o::U32)) };
                rv[t * cols + c] = y; bd[t * cols + c] = e + o::out32(y);
            }
        }
        check(&format!("k8 colnorm kind{kind}"), &g, &rv, &bd);
        for t in valid..fr { for c in 0..cols { assert_eq!(g[t * cols + c].to_bits(), 0); } }
    }
    assert_no_validation_messages(&dev);
}

// ------------------------------------------------------------------------------------------------ K9

#[allow(clippy::too_many_arguments)]
fn vocab_ref(l: &[f64], sup: &[u32], rp: [u32; 4], ts: usize, blank: Option<(usize, usize)>, ts_rule: bool) -> Vec<f64> {
    let v = l.len();
    let mask = |rp: [u32; 4], j: usize| -> bool {
        sup.contains(&(j as u32)) || blank.map(|(a, b)| j == a || j == b).unwrap_or(false)
            || (j >= ts && (rp[1] != 0 || (j as u32) < rp[2] || (j as u32) > rp[3])) || (j < ts && rp[0] != 0)
    };
    let row = |rp: [u32; 4]| -> Vec<f64> { (0..v).map(|j| if mask(rp, j) { f64::NEG_INFINITY } else { l[j] }).collect() };
    let mut ml = row(rp);
    if ts_rule && ts < v && rp[0] == 0 {
        let (lp, _) = o::log_softmax(&ml);
        let tmax = lp[ts..].iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let ts_lse = if tmax.is_infinite() { tmax } else { tmax + lp[ts..].iter().map(|x| (x - tmax).exp()).sum::<f64>().ln() };
        let txt = lp[..ts].iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        if ts_lse > txt { let mut r2 = rp; r2[0] = 1; ml = row(r2); }
    }
    ml
}

#[test]
fn k9_vocab_filters_logsoftmax_topk() {
    let mut dev = open();
    let (rows, v, k, ts) = (4usize, 1000usize, 5usize, 900usize);
    let mut r = Rng(59);
    for (logit32, ts_rule, use_blank) in [(false, false, false), (true, true, false), (false, true, true)] {
        let mut l: Vec<f32> = (0..rows * v).map(|_| (r.normal() * 3.0) as f32).collect();
        // ties: equal maxima in row 0 at ids 10 and 20 (id order must decide)
        l[10] = 20.0; l[20] = 20.0; l[30] = 19.0;
        // row 3: timestamps dominate, so the rule masks text
        for j in ts..v { l[3 * v + j] = 8.0; }
        let l = if logit32 { l } else { rf16(&l) };
        let sup = [3u32, 17, 500, 20];
        let rp: [[u32; 4]; 4] = [[0, 0, ts as u32, 999], [0, 1, 0, 0], [1, 0, 950, 960], [0, 0, ts as u32, 999]];
        let mut run = Run::new(&dev);
        let tl = run.input("l", if logit32 { f32s(&l) } else { f16s(&l) });
        let tsup = run.input("sup", u32s(&sup));
        let trp = run.input("rp", u32s(&rp.concat()));
        let (ti, tlp, tf, tst) = (run.output("ids", (rows * k * 4) as u64), run.output("lp", (rows * k * 4) as u64), run.output("full", (rows * v * 4) as u64), run.output("stat", (rows * 8) as u64));
        let p = VocabPush { V: v as u32, ld: v as u32, off: 0, K: k as u32, nsup: sup.len() as u32, TS: ts as u32, blank0: 220, blank1: 50257, use_blank: use_blank as u32 };
        ops::forced::vocab(&mut run.b, "vocab", VocabSpec { KMAX: 8, LOGIT_F32: logit32, WRITE_FULL: true, TS_RULE: ts_rule, BLANK_ROW: false }, p, rows as u32, tl, tsup, trp, ti, tlp, Some(tf), tst).unwrap();
        let out = run.go(&mut dev);
        let (ids, lps, full) = (as_u32(&out[0]), as_f32(&out[1]), as_f32(&out[2]));
        for row in 0..rows {
            let lr: Vec<f64> = (0..v).map(|j| l[row * v + j] as f64).collect();
            let ml = vocab_ref(&lr, &sup, rp[row], ts, use_blank.then_some((220, 50257)), ts_rule);
            let want = o::topk(&ml, k);
            let got: Vec<usize> = ids[row * k..(row + 1) * k].iter().map(|x| *x as usize).collect();
            assert_eq!(got, want, "row {row} top-k ids (logit32={logit32} ts_rule={ts_rule})");
            let (lp, _) = o::log_softmax(&ml);
            let live = ml.iter().filter(|x| x.is_finite()).count() as f64;
            // lse: n-term sum of exps, own exp and log, then two subtractions
            let lse_err = (live + 2.0 * o::FN_ULPS + 4.0) * o::U32 * 4.0;
            for q in 0..k {
                let id = want[q];
                let bd = lse_err + 2.0 * o::U32 * lp[id].abs() + o::U32 * ml[id].abs();
                assert!((lps[row * k + q] as f64 - lp[id]).abs() <= bd, "row {row} lp[{q}] {} vs {} (bound {bd:e})", lps[row * k + q], lp[id]);
            }
            for j in 0..v {
                let g = full[row * v + j] as f64;
                if lp[j].is_infinite() { assert!(g.is_infinite() && g < 0.0, "row {row} id {j} must be -inf"); continue; }
                let bd = lse_err + 2.0 * o::U32 * lp[j].abs() + o::U32 * ml[j].abs();
                assert!((g - lp[j]).abs() <= bd, "row {row} full[{j}]");
            }
            if row == 0 && !use_blank { assert_eq!(&got[..2], &[10, 30], "ties by id; suppressed 20 must vanish"); }
            if row == 3 && ts_rule { assert!(got.iter().all(|&j| j >= ts), "timestamp rule must mask text in row 3"); }
        }
    }
    // BLANK_ROW: the blank filter per row (params.y bit 1), mask_ts in bit 0; rows 0 and 2 blank-suppressed
    {
        let mut l: Vec<f32> = (0..rows * v).map(|_| (r.normal() * 3.0) as f32).collect();
        for row in 0..rows { l[row * v + 220] = 30.0; l[row * v + 700] = 29.0; }
        let sup = [3u32];
        let rp: [[u32; 4]; 4] = [[0, 2, ts as u32, 999], [0, 0, ts as u32, 999], [0, 3, 0, 0], [0, 1, 0, 0]];
        let mut run = Run::new(&dev);
        let tl = run.input("l", f32s(&l));
        let tsup = run.input("sup", u32s(&sup));
        let trp = run.input("rp", u32s(&rp.concat()));
        let (ti, tlp, tst) = (run.output("ids", (rows * k * 4) as u64), run.output("lp", (rows * k * 4) as u64), run.output("stat", (rows * 8) as u64));
        let p = VocabPush { V: v as u32, ld: v as u32, off: 0, K: k as u32, nsup: 1, TS: ts as u32, blank0: 220, blank1: 700, use_blank: 0 };
        ops::forced::vocab(&mut run.b, "vocab", VocabSpec { KMAX: 8, LOGIT_F32: true, WRITE_FULL: false, TS_RULE: false, BLANK_ROW: true }, p, rows as u32, tl, tsup, trp, ti, tlp, None, tst).unwrap();
        let out = run.go(&mut dev);
        let ids = as_u32(&out[0]);
        for row in 0..rows {
            let lr: Vec<f64> = (0..v).map(|j| l[row * v + j] as f64).collect();
            let rr = [rp[row][0], rp[row][1] & 1, rp[row][2], rp[row][3]];
            let ml = vocab_ref(&lr, &sup, rr, ts, (rp[row][1] & 2 != 0).then_some((220, 700)), false);
            let got: Vec<usize> = ids[row * k..(row + 1) * k].iter().map(|x| *x as usize).collect();
            assert_eq!(got, o::topk(&ml, k), "BLANK_ROW row {row}");
            assert_eq!(got[0] == 220, rp[row][1] & 2 == 0, "BLANK_ROW row {row}: blank kept iff bit 1 clear");
        }
    }
    assert_no_validation_messages(&dev);
}

// ----------------------------------------------------------------------------------------------- K10

#[test]
fn k10_gather_modes_bit_exact() {
    let mut dev = open();
    let mut r = Rng(60);
    let (vocab, w, rows, ctx, slots) = (50usize, 64usize, 5usize, 12usize, 4usize);
    let table = rand16(&mut r, vocab * w, 1.0);
    let pos = rand16(&mut r, ctx * w, 0.5);
    let ids: Vec<u32> = (0..rows).map(|i| (i * 7 % vocab) as u32).collect();
    let pp: Vec<u32> = (0..rows).map(|i| (i * 2 % ctx) as u32).collect();
    // EMBED + positional add (f32 add of two f16, rounded to f16 RTE)
    let mut run = Run::new(&dev);
    let (tt, ti, tp, tpos) = (run.input("table", f16s(&table)), run.input("ids", u32s(&ids)), run.input("pp", u32s(&pp)), run.input("pos", f16s(&pos)));
    let to = run.output("o", (rows * w * 2) as u64);
    ops::forced::gather(&mut run.b, "embed", GatherSpec { MODE: 0, HAS_POS: true, OUT_F32: false }, GatherPush { R: rows as u32, W: w as u32, CTX: ctx as u32, lds: 0, ldd: w as u32 },
        tt, to, ti, Some(tp), None, Some(tpos), vocab as u64, 0).unwrap();
    let g = as_f16(&run.go(&mut dev)[0]);
    let want: Vec<f32> = (0..rows * w).map(|i| { let (rr, c) = (i / w, i % w); table[ids[rr] as usize * w + c] + pos[pp[rr] as usize * w + c] }).collect();
    bits_eq("embed", &g, &rf16(&want));
    // KVWRITE
    let src = rand16(&mut r, rows * w, 1.0);
    let slot: Vec<u32> = (0..rows).map(|i| (i % slots) as u32).collect();
    let mut run = Run::new(&dev);
    let (ts_, tsl, tpp) = (run.input("src", f16s(&src)), run.input("slot", u32s(&slot)), run.input("pp", u32s(&pp)));
    let tc = run.b.tensor("cache", Kind::Output, (slots * ctx * w * 2) as u64);
    run.outputs.push((tc, (slots * ctx * w * 2) as u64));
    // zero-fill the cache first through K13 fill so untouched cells are known
    ops::forced::probe(&mut run.b, "zero", ProbeSpec { MODE: 2 }, (slots * ctx * w * 2 / 16) as u32, 4, None, tc, 0).unwrap();
    ops::forced::gather(&mut run.b, "kvwrite", GatherSpec { MODE: 1, ..Default::default() }, GatherPush { R: rows as u32, W: w as u32, CTX: ctx as u32, lds: w as u32, ldd: 0 },
        ts_, tc, tsl, Some(tpp), None, None, 0, slots as u64).unwrap();
    let g = as_f16(&run.go(&mut dev)[0]);
    let mut want = vec![0f32; slots * ctx * w];
    for rr in 0..rows { for c in 0..w { want[(slot[rr] as usize * ctx + pp[rr] as usize) * w + c] = src[rr * w + c]; } }
    bits_eq("kvwrite", &g, &want);
    // INDREORDER
    let srcind: Vec<u32> = (0..slots * ctx).map(|i| (i * 31 % 97) as u32).collect();
    let parent: Vec<u32> = (0..rows).map(|i| ((i + 1) % slots) as u32).collect();
    let mut run = Run::new(&dev);
    let (tsi, tsl, tpp, tpa) = (run.input("src", u32s(&srcind)), run.input("slot", u32s(&slot)), run.input("pp", u32s(&pp)), run.input("parent", u32s(&parent)));
    let tdi = run.output("dst", (rows * ctx * 4) as u64);
    ops::forced::gather(&mut run.b, "reorder", GatherSpec { MODE: 2, ..Default::default() }, GatherPush { R: rows as u32, W: 0, CTX: ctx as u32, lds: 0, ldd: 0 },
        tsi, tdi, tsl, Some(tpp), Some(tpa), None, 0, slots as u64).unwrap();
    let g = as_u32(&run.go(&mut dev)[0]);
    for rr in 0..rows { for t in 0..ctx {
        let want = if t < pp[rr] as usize { srcind[parent[rr] as usize * ctx + t] } else if t == pp[rr] as usize { slot[rr] } else { 0 };
        assert_eq!(g[rr * ctx + t], want, "reorder row {rr} t {t}");
    } }
    // ROWGATHER (32-bit words)
    let words: Vec<u32> = (0..vocab * 16).map(|i| (i as u32).wrapping_mul(0x9e3779b9)).collect();
    let idx: Vec<u32> = vec![4, 0, 49, 4, 17];
    let mut run = Run::new(&dev);
    let (tw, tix) = (run.input("w", u32s(&words)), run.input("idx", u32s(&idx)));
    let to = run.output("o", (idx.len() * 16 * 4) as u64);
    ops::forced::gather(&mut run.b, "rowgather", GatherSpec { MODE: 3, ..Default::default() }, GatherPush { R: idx.len() as u32, W: 16, CTX: 0, lds: 16, ldd: 16 }, tw, to, tix, None, None, None, vocab as u64, 0).unwrap();
    let g = as_u32(&run.go(&mut dev)[0]);
    for (rr, &i) in idx.iter().enumerate() { assert_eq!(&g[rr * 16..rr * 16 + 16], &words[i as usize * 16..i as usize * 16 + 16]); }
    assert_no_validation_messages(&dev);
}

// ----------------------------------------------------------------------------------------------- K11

#[test]
fn k11_lstm_cell() {
    let mut dev = open();
    let (rows, h) = (3usize, 640usize);
    let mut r = Rng(61);
    let z: Vec<f32> = (0..rows * 4 * h).map(|_| (r.normal() * 2.0) as f32).collect();
    let c: Vec<f32> = (0..rows * h).map(|_| (r.normal()) as f32).collect();
    let mut run = Run::new(&dev);
    let (tz, tc) = (run.input("z", f32s(&z)), run.input("c", f32s(&c)));
    let (th, tcn) = (run.output("h", (rows * h * 4) as u64), run.output("cn", (rows * h * 4) as u64));
    ops::forced::lstm_cell(&mut run.b, "lstm", LstmCellSpec { H_F32: true }, LstmCellPush { R: rows as u32, H: h as u32, ldz: (4 * h) as u32 }, tz, tc, th, tcn).unwrap();
    let out = run.go(&mut dev);
    let (gh, gc) = (as_f32(&out[0]), as_f32(&out[1]));
    let sg = |x: f64| 1.0 / (1.0 + (-x).exp());
    let mut rh = vec![0.0; rows * h];
    let mut eh = vec![0.0; rows * h];
    let mut rc = vec![0.0; rows * h];
    let mut ec = vec![0.0; rows * h];
    // gate error: own sigmoid/tanh within FN_ULPS + 2 ulps relative
    let eg = (o::FN_ULPS + 2.0) * 2.0 * o::U32;
    for rr in 0..rows { for j in 0..h {
        let zb = rr * 4 * h;
        let (i, f, g, oo) = (sg(z[zb + j] as f64), sg(z[zb + h + j] as f64), (z[zb + 2 * h + j] as f64).tanh(), sg(z[zb + 3 * h + j] as f64));
        let cp = c[rr * h + j] as f64;
        let cn = f * cp + i * g;
        let e_c = (f * cp).abs() * (eg + o::U32) + (i * g).abs() * (2.0 * eg + o::U32) + o::U32 * cn.abs();
        let hv = oo * cn.tanh();
        let e_h = oo * (e_c + o::FN_ULPS * 2.0 * o::U32 * cn.tanh().abs()) + hv.abs() * (eg + o::U32);
        rc[rr * h + j] = cn; ec[rr * h + j] = e_c + 1e-45;
        rh[rr * h + j] = hv; eh[rr * h + j] = e_h + 1e-45;
    } }
    check("k11 c", &gc, &rc, &ec);
    check("k11 h", &gh, &rh, &eh);
    assert_no_validation_messages(&dev);
}

// ----------------------------------------------------------------------------------------------- K12

#[test]
fn k12_pool_modes() {
    let mut dev = open();
    let mut r = Rng(62);
    // STATS over [b, c, t]
    let (b, c, t) = (2usize, 5usize, 300usize);
    let x = rand16(&mut r, b * c * t, 2.0);
    let mut run = Run::new(&dev);
    let tx = run.input("x", f16s(&x));
    let to = run.output("o", (b * 2 * c * 4) as u64);
    ops::forced::pool(&mut run.b, "stats", PoolSpec { MODE: 0, IN_F32: false, OUT_F32: true, UNBIASED: 1 }, PoolPush { B: b as u32, C: c as u32, T: t as u32, sc: t as u32, st: 1, sb: (c * t) as u32, n: 0, eps: 1e-5, ..Default::default() }, tx, to, None).unwrap();
    let g = as_f32(&run.go(&mut dev)[0]);
    let mut rv = vec![0.0; b * 2 * c];
    let mut bd = vec![0.0; b * 2 * c];
    for bb in 0..b { for cc in 0..c {
        let col: Vec<f64> = (0..t).map(|i| x[(bb * c + cc) * t + i] as f64).collect();
        let (m, v) = o::mean_var(&col, 1);
        let sabs = col.iter().map(|z| z.abs()).sum::<f64>() / t as f64;
        let em = (t as f64 + 2.0) * o::U32 * sabs;
        let ev = (t as f64 + 3.0) * o::U32 * v + 2.0 * em * col.iter().map(|z| (z - m).abs()).sum::<f64>() / (t - 1) as f64;
        let sd = (v + 1e-5f32 as f64).sqrt();
        rv[bb * 2 * c + cc] = m; bd[bb * 2 * c + cc] = em + o::out32(m);
        rv[bb * 2 * c + c + cc] = sd; bd[bb * 2 * c + c + cc] = 0.5 * ev / sd + 3.0 * o::U32 * sd;
    } }
    check("k12 stats", &g, &rv, &bd);
    // MEANMASK over [b, t, c] with lengths
    let len = [300u32, 120];
    let mut run = Run::new(&dev);
    let tx = run.input("x", f16s(&x));
    let tl = run.input("len", u32s(&len));
    let to = run.output("o", (b * c * 4) as u64);
    ops::forced::pool(&mut run.b, "meanmask", PoolSpec { MODE: 1, IN_F32: false, OUT_F32: true, UNBIASED: 0 }, PoolPush { B: b as u32, C: c as u32, T: t as u32, sc: 1, st: c as u32, sb: (c * t) as u32, n: 0, eps: 0.0, ..Default::default() }, tx, to, Some(tl)).unwrap();
    let g = as_f32(&run.go(&mut dev)[0]);
    let mut rv = vec![0.0; b * c];
    let mut bd = vec![0.0; b * c];
    for bb in 0..b { for cc in 0..c {
        let col: Vec<f64> = (0..len[bb] as usize).map(|i| x[bb * c * t + i * c + cc] as f64).collect();
        let m = col.iter().sum::<f64>() / col.len() as f64;
        rv[bb * c + cc] = m; bd[bb * c + cc] = (col.len() as f64 + 2.0) * o::U32 * col.iter().map(|z| z.abs()).sum::<f64>() / col.len() as f64 + o::out32(m);
    } }
    check("k12 meanmask", &g, &rv, &bd);
    // L2 rows, SIGMOID
    let (rows, dim) = (3usize, 256usize);
    let y: Vec<f32> = (0..rows * dim).map(|_| r.normal() as f32).collect();
    let mut run = Run::new(&dev);
    let ty = run.input("y", f32s(&y));
    let to = run.output("o", (rows * dim * 4) as u64);
    let to2 = run.output("s", (rows * dim * 4) as u64);
    ops::forced::pool(&mut run.b, "l2", PoolSpec { MODE: 2, IN_F32: true, OUT_F32: true, UNBIASED: 0 }, PoolPush { B: rows as u32, C: dim as u32, eps: 1e-12, ..Default::default() }, ty, to, None).unwrap();
    ops::forced::pool(&mut run.b, "sigmoid", PoolSpec { MODE: 3, IN_F32: true, OUT_F32: true, UNBIASED: 0 }, PoolPush { n: (rows * dim) as u32, ..Default::default() }, ty, to2, None).unwrap();
    let out = run.go(&mut dev);
    let (g, gs) = (as_f32(&out[0]), as_f32(&out[1]));
    let mut rv = vec![0.0; rows * dim];
    let mut bd = vec![0.0; rows * dim];
    for rr in 0..rows {
        let nrm = (0..dim).map(|i| (y[rr * dim + i] as f64).powi(2)).sum::<f64>().sqrt();
        for i in 0..dim { let v = y[rr * dim + i] as f64 / nrm; rv[rr * dim + i] = v; bd[rr * dim + i] = v.abs() * ((dim as f64 + 2.0) * o::U32 * 0.5 + 4.0 * o::U32) + 1e-45; }
    }
    check("k12 l2", &g, &rv, &bd);
    let rs: Vec<f64> = y.iter().map(|v| o::act(o::ACT_SIGMOID, *v as f64)).collect();
    let bs: Vec<f64> = rs.iter().map(|v| (o::FN_ULPS + 1.0) * o::ulp32(*v) + o::U32 * v).collect();
    check("k12 sigmoid", &gs, &rs, &bs);
    assert_no_validation_messages(&dev);
}

// ------------------------------------------------------------------------------------- eltwise OP 32

/// Rotary embedding (HF rotate_half form): exact against the same f32 operations done on the host
/// (each product rounded, then the sum), positions = row % period; a wrong half (sign or offset)
/// is caught by the mutation check.
#[test]
fn eltwise_rope_is_exact() {
    let mut dev = open();
    let (rows, cols, hd, period) = (10usize, 128usize, 64usize, 4usize);
    let mut r = Rng(91);
    let x: Vec<f32> = (0..rows * cols).map(|_| r.normal() as f32).collect();
    let tab: Vec<f32> = (0..period * hd).map(|_| r.sym(1.0) as f32).collect();
    let mut run = Run::new(&dev);
    let tx = run.input("x", f32s(&x));
    let tt = run.input("tab", f32s(&tab));
    let to = run.output("o", (rows * cols * 4) as u64);
    ops::forced::eltwise(&mut run.b, "rope", EltwiseSpec { OP: 32, IN_F32: true, OUT_F32: true }, EltwisePush { n: 0, rows: rows as u32, cols: cols as u32, is0: hd as u32, is1: period as u32, os0: 0, os1: 0 }, tx, Some(tt), to).unwrap();
    let g = as_f32(&run.go(&mut dev)[0]);
    let h = hd / 2;
    let want = |sign: f32| -> Vec<f32> {
        (0..rows * cols).map(|i| {
            let (rr, c) = (i / cols, i % cols);
            let d = c % hd;
            let j = d % h;
            let pos = rr % period;
            let (cs, sn) = (tab[pos * hd + j], tab[pos * hd + h + j]);
            let other = if d < h { -x[i + h] } else { x[i - h] } * sign;
            let t1 = x[i] * cs;
            let t2 = other * sn;
            t1 + t2
        }).collect()
    };
    bits_eq("rope", &g, &want(1.0));
    assert!(g.iter().zip(want(-1.0)).any(|(a, b)| a.to_bits() != b.to_bits()), "mutation (rotation sign) not caught");
    assert_no_validation_messages(&dev);
}

/// `bidir` with q/k/v stored f32 (the QKV_F32 variant).
#[allow(clippy::too_many_arguments)]
fn bidir32(dev: &mut Device, bsz: usize, h: usize, tq: usize, tk: usize, d: usize, q: &[f32], k: &[f32], v: &[f32], klen: Option<&[u32]>, scale: f32) -> Vec<f32> {
    let mut run = Run::new(&dev);
    let tqt = run.input("q", f32s(q));
    let tkt = run.input("k", f32s(k));
    let tvt = run.input("v", f32s(v));
    let tl = klen.map(|l| run.input("klen", u32s(l)));
    let to = run.output("o", (bsz * tq * h * d * 4) as u64);
    let hd = (h * d) as u32;
    let p = AttnBidirPush { Tq: tq as u32, Tk: tk as u32, q_st: hd, q_sh: d as u32, q_sb: tq as u32 * hd, k_st: hd, k_sh: d as u32, k_sb: tk as u32 * hd,
        v_st: hd, v_sh: d as u32, v_sb: tk as u32 * hd, o_st: hd, o_sh: d as u32, o_sb: tq as u32 * hd, scale };
    ops::forced::attn_bidir(&mut run.b, "attn32", AttnBidirSpec { WG_X: 64, D: d as u32, KC: 32, OUT_F32: true, HAS_KLEN: klen.is_some(), QKV_F32: true, CHUNK_ACC: false }, p, bsz as u32, h as u32, tqt, tkt, tvt, to, tl).unwrap();
    as_f32(&run.go(dev)[0])
}

/// QKV_F32: on f16-representable inputs the f32-storage variant is bit-equal to the f16 one (same
/// math, only the loads differ); on full f32 inputs it is within the oracle bound.
#[test]
fn k5a_qkv_f32_variant() {
    let mut dev = open();
    let (bsz, h, tq, tk, d) = (2usize, 3usize, 40usize, 45usize, 32usize);
    let mut r = Rng(77);
    let q = rand16(&mut r, bsz * tq * h * d, 1.0);
    let k = rand16(&mut r, bsz * tk * h * d, 1.0);
    let v = rand16(&mut r, bsz * tk * h * d, 1.0);
    let klen = [45u32, 20];
    let a = bidir(&mut dev, bsz, h, tq, tk, d, &q, &k, &v, Some(&klen), 0.17, false);
    let b = bidir32(&mut dev, bsz, h, tq, tk, d, &q, &k, &v, Some(&klen), 0.17);
    bits_eq("k5a qkv f32 == f16 on f16 values", &a, &b);
    let qf: Vec<f32> = (0..q.len()).map(|_| r.normal() as f32).collect();
    let kf: Vec<f32> = (0..k.len()).map(|_| r.normal() as f32).collect();
    let vf: Vec<f32> = (0..v.len()).map(|_| r.normal() as f32).collect();
    let g = bidir32(&mut dev, bsz, h, tq, tk, d, &qf, &kf, &vf, Some(&klen), 0.17);
    let mut rv = vec![0.0; g.len()];
    let mut bd = vec![0.0; g.len()];
    for bb in 0..bsz { for hh in 0..h { for i in 0..tq {
        let qi: Vec<f64> = (0..d).map(|x| qf[((bb * tq + i) * h + hh) * d + x] as f64).collect();
        let kk: Vec<Vec<f64>> = (0..klen[bb] as usize).map(|j| (0..d).map(|x| kf[((bb * tk + j) * h + hh) * d + x] as f64).collect()).collect();
        let vv: Vec<Vec<f64>> = (0..klen[bb] as usize).map(|j| (0..d).map(|x| vf[((bb * tk + j) * h + hh) * d + x] as f64).collect()).collect();
        let (oo, ee) = o::attend(&qi, &kk, &vv, 0.17, None, None);
        for x in 0..d { let idx = ((bb * tq + i) * h + hh) * d + x; rv[idx] = oo[x]; bd[idx] = ee[x] + o::out32(oo[x]); }
    } } }
    check("k5a qkv f32", &g, &rv, &bd);
    assert_no_validation_messages(&dev);
}

/// Dispatch splitting of K5a (by batch, then by query rows): a batch large enough to be split equals
/// each of its texts run alone (one dispatch), bit for bit.
#[test]
fn k5a_split_dispatch_bit_equal() {
    let mut dev = open();
    let (bsz, h, t, d) = (6usize, 12usize, 512usize, 32usize);
    let mut r = Rng(91);
    let q = rand16(&mut r, bsz * t * h * d, 1.0);
    let k = rand16(&mut r, bsz * t * h * d, 1.0);
    let v = rand16(&mut r, bsz * t * h * d, 1.0);
    let klen = [512u32, 300, 512, 17, 450, 512];
    let all = bidir(&mut dev, bsz, h, t, t, d, &q, &k, &v, Some(&klen), 0.18, false);
    for b in [0usize, 3, 5] {
        let s = b * t * h * d..(b + 1) * t * h * d;
        let one = bidir(&mut dev, 1, h, t, t, d, &q[s.clone()], &k[s.clone()], &v[s.clone()], Some(&klen[b..b + 1]), 0.18, false);
        bits_eq(&format!("k5a split batch {b}"), &all[s], &one);
    }
    assert_no_validation_messages(&dev);
}
