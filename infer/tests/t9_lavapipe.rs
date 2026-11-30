//! T9: the tuning store on whatever device opens (lavapipe with SPIRIVIA_VK_REFERENCE=1, or a GPU with
//! `SPIRIVIA_CAPS_MASK=no-binary`). A contract-level gemv the device has no shipped schedule for is
//! tuned in `Builder::finish`; the record lands under `<cache>/tuning/<device key>/`; a second open
//! reads it and does not re-tune (record mtime unchanged, same chosen spec); measured rates are stored
//! when the device ships none; Backend digests the DriverBuild witness when the device has no pipeline
//! binaries, so two opens agree; every candidate the tuner submits stays within the device's `Ceiling`.
//!
//! Run: cargo test --release -p spirivia-infer --test t9_lavapipe -- --ignored --nocapture
mod common;
use common::*;
use spirivia_infer::backend::Backend;
use spirivia_infer::caps::Isa;
use spirivia_infer::ops;
use spirivia_infer::plan::{Builder, Kind, Program, T};
use spirivia_infer::schedule::{self, Key};
use spirivia_infer::vk::*;
use std::path::{Path, PathBuf};

// A small contract the 860M's shipped table does not hold (it only has model shapes).
const R: u32 = 3;
const N: u32 = 72;
const K: u32 = 200;
const C: GemvRowsContract = GemvRowsContract { RMAX: 8, ACT: 0, HAS_BIAS: true, HAS_RES: false, RES_FIRST: false, OUT_F32: true, RES_F32: false, X_F32: false, W_I8: false, W_F32: false };

fn tmpdir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("spirivia-infer-t9-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

struct Inputs { x: Vec<f32>, w: Vec<f32>, b: Vec<f32> }
fn inputs() -> Inputs {
    let mut r = Rng(9);
    let x = rf16(&(0..R * K).map(|_| r.sym(1.0) as f32).collect::<Vec<_>>());
    let w = rf16(&(0..N * K).map(|_| r.sym(1.0) as f32).collect::<Vec<_>>());
    let b = (0..N).map(|_| r.sym(1.0) as f32).collect();
    Inputs { x, w, b }
}

/// Tensors of the program (x, w, y, bias).
fn tensors(b: &mut Builder) -> (T, T, T, T) {
    (b.tensor("x", Kind::Input, (R * K * 2) as u64), b.tensor("w", Kind::Weight, (N * K * 2) as u64),
     b.tensor("y", Kind::Output, (R * N * 4) as u64), b.tensor("bias", Kind::Weight, (N * 4) as u64))
}

fn close(a: f64, b: f64) -> bool { (a - b).abs() <= 1e-12 * a.abs().max(b.abs()) }

fn push() -> GemvRowsPush { GemvRowsPush { R, N, K, ldx: K, ldy: N, ldr: 0, alpha: 1.0 } }

fn fill_run(dev: &mut Device, mut p: Program, t: (T, T, T, T), inp: &Inputs) -> (Program, Vec<f32>, f64) {
    p.write(dev, t.0, 0, &f16s(&inp.x)).unwrap();
    p.write(dev, t.1, 0, &f16s(&inp.w)).unwrap();
    p.write(dev, t.3, 0, &f32s(&inp.b)).unwrap();
    let cal = p.calibrate(dev, spirivia_infer::plan::DEFAULT_SLICE_MS).expect("calibrate");
    let st = p.run(dev).expect("run");
    let worst = cal.max_slice_ms().max(st.max_slice_ms());
    let ceiling = dev.caps().ceiling;
    assert!(ceiling.admits(worst), "slice {worst} ms over {ceiling:?}");
    let y = as_f32(&p.read(dev, t.2, 0, (R * N * 4) as u64).unwrap());
    (p, y, worst)
}

/// Build the contract-level program; returns it with the time `finish` took (tuning included).
fn build_contract(dev: &mut Device) -> (Program, (T, T, T, T), f64) {
    let mut b = Builder::for_device(dev);
    let t = tensors(&mut b);
    ops::gemv(&mut b, "t9", C, push(), t.0, t.1, t.2, Some(t.3), None, None).unwrap();
    let t0 = std::time::Instant::now();
    let p = b.finish(dev).expect("finish (tunes)");
    (p, t, t0.elapsed().as_secs_f64())
}

fn records(dir: &Path) -> Vec<(PathBuf, std::time::SystemTime)> {
    let mut v: Vec<_> = std::fs::read_dir(dir).map(|rd| rd.filter_map(|e| e.ok()).map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "json") && p.file_name().is_some_and(|n| n != "rates.json"))
        .map(|p| { let m = std::fs::metadata(&p).unwrap().modified().unwrap(); (p, m) }).collect()).unwrap_or_default();
    v.sort();
    v
}

fn reference(inp: &Inputs) -> Vec<(f64, f64)> {
    let mut out = Vec::new();
    for r in 0..R as usize {
        for n in 0..N as usize {
            let (mut s, mut a) = (inp.b[n] as f64, inp.b[n].abs() as f64);
            for k in 0..K as usize { let p = inp.x[r * K as usize + k] as f64 * inp.w[n * K as usize + k] as f64; s += p; a += p.abs(); }
            out.push((s, a));
        }
    }
    out
}

#[test]
#[ignore]
fn tuner_records_and_reuses_on_this_device() {
    let dir = tmpdir("store");
    let inp = inputs();
    let refv = reference(&inp);

    // ---- first open: no schedule anywhere, finish tunes
    let mut dev = open_cached(&dir);
    let caps = dev.caps().clone();
    eprintln!("device {} flavor {:?} isa {:?} sg {}..{} default {} can_require {} exec_props {} key {}", dev.facts().name, caps.flavor, caps.isa,
        caps.sg_min, caps.sg_max, caps.sg_default, caps.sg_can_require, caps.exec_props, caps.device_key());
    let key = Key::new("gemv_rows", &C.entries(), &[N, K]);
    let shipped = schedule::shipped(&caps).unwrap();
    if let Some((table, _)) = &shipped { assert!(!table.contains_key(&key), "the contract must be one the shipped table lacks"); }
    let store = dir.join("tuning").join(caps.device_key());
    assert!(records(&store).is_empty(), "fresh cache dir");
    let (p1, t, tune_s) = build_contract(&mut dev);
    let recs = records(&store);
    assert_eq!(recs.len(), 1, "the tuner wrote exactly one record under {}", store.display());
    let rec: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&recs[0].0).unwrap()).unwrap();
    let (rk, choice) = schedule::choice_from_json(&rec).expect("record parses");
    assert_eq!(rk, key, "the record is the contract's");
    let chosen = choice.at(R);
    eprintln!("tuned in {tune_s:.3} s: {:?} order {:?} tile {:?}", chosen.kernel, chosen.order, chosen.tile);

    // rates: measured and stored when the device ships none
    let rates = dev.rates();
    match &shipped {
        Some((_, Some(r))) => { assert_eq!(rates, *r, "shipped rates kept"); assert!(!store.join("rates.json").exists(), "shipped rates are not re-measured"); }
        _ => {
            let rj: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(store.join("rates.json")).expect("rates.json stored")).unwrap();
            for f in ["flops", "gemm_flops", "blk_flops", "bytes_per_s"] { assert!(rj[f].as_f64().unwrap() > 0.0, "rate {f} stored"); }
            // serde_json's default float parsing may land one ulp off: rates steer splits only
            assert!(close(rj["flops"].as_f64().unwrap(), rates.flops) && close(rj["bytes_per_s"].as_f64().unwrap(), rates.bytes_per_s), "stored rates are the measured ones");
            eprintln!("measured rates: {:.3} GFLOP/s, {:.3} GB/s (pessimised x4)", rates.flops * 1e-9, rates.bytes_per_s * 1e-9);
        }
    }

    let (p1, y1, s1) = fill_run(&mut dev, p1, t, &inp);
    for (i, (g, (r, a))) in y1.iter().zip(&refv).enumerate() {
        assert!((*g as f64 - r).abs() <= 1e-5 * a + 1e-30, "y[{i}] {g} vs f64 {r}");
    }
    let spec1: Vec<_> = p1.pipelines().iter().map(|p| (p.kernel, p.spec.clone(), p.subgroup)).collect();
    assert_eq!(spec1.len(), 1);
    let wantspec = GemvRowsSpec::from_entries(&chosen.entries(&C.entries()));
    assert_eq!(spec1[0].1, wantspec.entries(), "the program runs the recorded schedule");
    if caps.isa == Isa::DriverBuild {
        for p in p1.pipelines() { assert_eq!(p.binary_hash, caps.driver_build_witness(), "DriverBuild witness stands in for the ISA"); }
    }
    let be1 = Backend::derive(b"t9", "f16", "", &p1.pipelines().iter().collect::<Vec<_>>(), dev.facts());
    p1.free(&mut dev);

    // every candidate the tuner may submit stays under the ceiling, and tilings under one order are
    // bit-equal (HW < lanes and HW = 0 realize the same tree as HW = lanes)
    let mut by_order: std::collections::BTreeMap<Vec<(u32, u32)>, (Vec<(u32, u32)>, Vec<u32>)> = Default::default();
    let cands = ops::gemv_candidates(&caps, &key, R, None);
    assert!(!cands.is_empty());
    let mut worst = s1;
    for s in &cands {
        let mut b = Builder::for_device(&dev);
        let t = tensors(&mut b);
        ops::forced::gemv(&mut b, "cand", GemvRowsSpec::from_entries(&s.entries(&C.entries())), push(), t.0, t.1, t.2, Some(t.3), None, None).unwrap();
        let p = b.finish(&mut dev).expect("candidate builds");
        let (p, y, w) = fill_run(&mut dev, p, t, &inp);
        worst = worst.max(w);
        p.free(&mut dev);
        let bits: Vec<u32> = y.iter().map(|v| v.to_bits()).collect();
        match by_order.get(&s.order) {
            Some((t0, b0)) => assert!(*b0 == bits, "order {:?}: tile {:?} differs from tile {:?}", s.order, s.tile, t0),
            None => { by_order.insert(s.order.clone(), (s.tile.clone(), bits)); }
        }
    }
    eprintln!("{} candidates, {} orders, worst slice {worst:.3} ms", cands.len(), by_order.len());
    assert_eq!(by_order[&chosen.order].1, y1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "tuned program equals its order's candidates");
    assert_no_validation_messages(&dev);
    drop(dev);

    // ---- second open: the stored record is read, nothing is re-tuned
    let mut dev2 = open_cached(&dir);
    assert_eq!(dev2.caps().device_key(), caps.device_key());
    let (p2, t2, read_s) = build_contract(&mut dev2);
    assert_eq!(records(&store), recs, "no record rewritten or added (same path, same mtime)");
    let r2 = dev2.rates();
    assert!(close(r2.flops, rates.flops) && close(r2.bytes_per_s, rates.bytes_per_s), "rates read back");
    let (p2, y2, _) = fill_run(&mut dev2, p2, t2, &inp);
    let spec2: Vec<_> = p2.pipelines().iter().map(|p| (p.kernel, p.spec.clone(), p.subgroup)).collect();
    assert_eq!(spec2, spec1, "same chosen spec");
    assert!(y2.iter().zip(&y1).all(|(a, b)| a.to_bits() == b.to_bits()), "same bits");
    let be2 = Backend::derive(b"t9", "f16", "", &p2.pipelines().iter().collect::<Vec<_>>(), dev2.facts());
    assert_eq!(be1, be2, "two opens give the same Backend");
    eprintln!("second build {read_s:.3} s (first, tuning: {tune_s:.3} s), backend {}", be2.stamp());
    assert!(read_s < tune_s, "the second build does not re-tune");
    p2.free(&mut dev2);
    assert_no_validation_messages(&dev2);
    drop(dev2);
    let _ = std::fs::remove_dir_all(&dir);
}
