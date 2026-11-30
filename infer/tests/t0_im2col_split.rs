//! T0: K6 im2col split into several dispatches (over the pre-flight cap) with left padding is an exact
//! copy: bit-equal to the host gather, f32 and f16 outputs, a time-major channel view at an offset.
mod common;
use common::*;
use spirivia_infer::ops;
use spirivia_infer::plan::{Builder, Kind};
use spirivia_infer::vk::*;

#[test]
fn im2col_split_with_padding_is_exact() {
    let mut dev = open();
    // pos-conv shape: 64 channels of a 1024-wide time-major tensor, K 128, P 64, 1536 frames, 2 batches
    let (bsz, t, d, cin, ks, pd, goff) = (2usize, 1536usize, 1024usize, 64usize, 128usize, 64i64, 192usize);
    let mut r = Rng(31);
    let x: Vec<f32> = (0..bsz * t * d).map(|_| r.normal() as f32).collect();
    for out32 in [true, false] {
        let mut b = Builder::new().aligned_for(&dev);
        let tx = b.tensor("x", Kind::Input, (bsz * t * d * 4) as u64);
        let n = bsz * t * cin * ks;
        let to = b.tensor("col", Kind::Output, (n * if out32 { 4 } else { 2 }) as u64);
        ops::forced::conv1d_at(&mut b, "im2col", Conv1dSpec { W_F32: false, CO_FAST: false, MODE: 1, ACT: 0, HAS_BIAS: false, HAS_RES: false, RES_FIRST: false, IN_F32: true, OUT_F32: out32 },
            Conv1dPush { B: bsz as u32, Cin: cin as u32, T: t as u32, Cout: cin as u32, Tout: t as u32, KS: ks as u32, S: 1, P: pd as i32, DIL: 1, G: 1, i_sc: 1, i_st: d as u32, i_sb: (t * d) as u32, o_sc: 0, o_st: 0, o_sb: 0, alpha: 1.0 },
            tx, (goff * 4) as u64, None, to, None, None).unwrap();
        let parts = b.ops().len();
        assert!(parts > 2, "the shape must split ({parts} dispatches)");
        let (prog, _) = build_run(&mut dev, b, |dd, p| p.write(dd, tx, 0, &f32s(&x)).unwrap());
        let raw = prog.read(&mut dev, to, 0, (n * if out32 { 4 } else { 2 }) as u64).unwrap();
        prog.free(&mut dev);
        let got = if out32 { as_f32(&raw) } else { as_f16(&raw) };
        let mut bad = 0;
        for bi in 0..bsz { for tt in 0..t { for c in 0..cin { for k in 0..ks {
            let ts = tt as i64 - pd + k as i64;
            let v = if ts < 0 || ts >= t as i64 { 0.0 } else { x[bi * t * d + ts as usize * d + goff + c] };
            let v = if out32 { v } else { spirivia_infer::f16_val(spirivia_infer::f16_bits(v)) };
            if got[((bi * t + tt) * cin + c) * ks + k].to_bits() != v.to_bits() { bad += 1; }
        } } } }
        eprintln!("im2col out_f32={out32}: {parts} dispatches, {bad} mismatches");
        assert_eq!(bad, 0);
    }
    assert_no_validation_messages(&dev);
}
