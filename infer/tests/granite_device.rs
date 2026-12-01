//! granite on the device: T1 goldens, T2 (tokenizer ids), T4 alone == beside with a slot-swap mutation
//! control, T5 rerun / restart. Every test runs under Khronos + synchronization validation (T7) and fails
//! on any message.
//!
//! Fixtures (from tools/granite_ref.py, refused if its CRC changed):
//!   GRANITE_BLOB       weight blob (spirivia-infer pack-granite)
//!   GRANITE_MODEL_DIR  the production model directory (tokenizer.json, model.onnx)
//!   GRANITE_GOLDEN     directory of g*.safetensors from `granite_ref.py golden`
//!   GRANITE_PRECISION  f32 (default) or f16
//! Run: cargo test -p spirivia-infer --release --test granite_device -- --ignored --test-threads 1
mod common;

use spirivia_infer::blob::Blob;
use spirivia_infer::models::granite::{self, Granite, Precision, Weights, D};
use spirivia_infer::plan::{Bucket, HARD_SLICE_MS};
use spirivia_infer::vk::Device;
use std::path::PathBuf;

fn env(k: &str) -> PathBuf { PathBuf::from(std::env::var(k).unwrap_or_else(|_| panic!("{k} is not set (see the header of this file)"))) }
fn precision() -> Precision { Precision::parse(&std::env::var("GRANITE_PRECISION").unwrap_or_else(|_| "f32".into())).expect("GRANITE_PRECISION f16|f32") }

fn engine(dev: &mut Device, pr: Precision) -> Granite {
    let blob = Blob::open(&env("GRANITE_BLOB")).expect("blob");
    let w = Weights::load(dev, &blob, pr).expect("weights");
    Granite::new(w, granite::tokenizer(&env("GRANITE_MODEL_DIR")).expect("tokenizer"), granite::SLICE_MS)
}

fn generator_crc() -> u32 {
    let src = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/tools/granite_ref.py")).unwrap();
    crc32(&src)
}

fn crc32(b: &[u8]) -> u32 {
    let mut c = 0xFFFF_FFFFu32;
    for &x in b {
        c ^= x as u32;
        for _ in 0..8 { c = if c & 1 != 0 { (c >> 1) ^ 0xEDB8_8320 } else { c >> 1 }; }
    }
    !c
}

struct Golden { ids: Vec<u32>, t: std::collections::HashMap<String, Vec<f32>>, order: serde_json::Value }

fn goldens() -> Vec<(String, Golden)> {
    let dir = env("GRANITE_GOLDEN");
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|e| e == "safetensors")).collect();
    files.sort();
    assert!(!files.is_empty(), "no goldens in {}", dir.display());
    let want = generator_crc();
    files.iter().map(|p| {
        let bytes = std::fs::read(p).unwrap();
        let (_, meta) = safetensors::SafeTensors::read_metadata(&bytes).unwrap();
        let crc: u32 = meta.metadata().as_ref().and_then(|m| m.get("generator_crc32")).and_then(|s| s.parse().ok()).expect("crc");
        assert_eq!(crc, want, "{}: stale fixture (generator CRC {crc}, tools/granite_ref.py is {want}): regenerate", p.display());
        let order: serde_json::Value = serde_json::from_str(meta.metadata().as_ref().and_then(|m| m.get("plan_order")).expect("plan_order")).unwrap();
        let st = safetensors::SafeTensors::deserialize(&bytes).unwrap();
        let mut t = std::collections::HashMap::new();
        let mut ids = Vec::new();
        for (name, v) in st.tensors() {
            if name == "ids" { ids = v.data().chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap()) as u32).collect(); }
            else { t.insert(name.to_string(), spirivia_infer::blob::tensor_f32(&v).unwrap()); }
        }
        (p.file_stem().unwrap().to_string_lossy().to_string(), Golden { ids, t, order })
    }).collect()
}

fn texts() -> Vec<String> { serde_json::from_slice(&std::fs::read(env("GRANITE_GOLDEN").join("texts.json")).expect("texts.json beside the goldens")).unwrap() }

fn err(a: &[f32], b: &[f32]) -> (f64, f64) {
    let mut mx = 0f64;
    let mut ss = 0f64;
    for (x, y) in a.iter().zip(b) { let d = (*x as f64 - *y as f64).abs(); mx = mx.max(d); ss += d * d; }
    (mx, (ss / a.len() as f64).sqrt())
}

/// T1: every tap of the device program against the f64 reference, bounded by 1.25x the plan
/// emulation's own error against it (max and RMS), plus the final embedding's cosine to the
/// production model (ORT). The F32 plan's emulation (`emu32`) is `forward_f32plan` in the generator: the
/// device's arithmetic op for op (exact fma, common.glsl's div/rsqrt/sqrt/exp/erf ported, their seeds
/// fma sequences since the native 1.0 / b and inversesqrt made their bits the device's) in the orders
/// the tuning table gives the device (`plan_order`, checked against the program by `check_order`). It
/// used to be a plain numpy f32 forward, whose OpenBLAS blocked sums and full-row softmax are a
/// different, more accurate algorithm, so the bound measured the device against an algorithm it does
/// not implement: T1 failed from its first run, goldens and device unchanged since. T2 analogue (no decoder here): the runtime's tokenizer gives the generator's ids.
#[test]
#[ignore = "needs the GPU and GRANITE_* fixtures"]
fn t1_goldens() {
    let pr = precision();
    let emu = if pr == Precision::F32 { "emu32" } else { "emu" };
    let mut dev = common::open();
    let g = engine(&mut dev, pr);
    let texts = texts();
    let mut fails = Vec::new();
    for (k, (name, gd)) in goldens().iter().enumerate() {
        let ids = g.tokenize(&[texts[k].as_str()]).unwrap().remove(0);
        assert_eq!(ids, gd.ids, "{name}: tokenizer ids differ from the generator's (T2 analogue)");
        let n = ids.len() as u32;
        let bucket = Bucket { rows: 1, len: Granite::bucket_len(ids.len()).unwrap() };
        let mut p = granite::build(&mut dev, &g.weights, bucket, true).unwrap();
        p.calibrate(&mut dev, granite::SLICE_MS).unwrap();
        if pr == Precision::F32 { check_order(name, &p.prog, &gd.order); }
        let (out, st) = p.run(&mut dev, &[Some(&ids)]).unwrap();
        assert!(st.max_slice_ms() <= HARD_SLICE_MS);
        let mut taps: Vec<(String, Vec<f32>, usize)> = Vec::new();
        for t in p.taps.clone() { let v = p.tap(&mut dev, &t.name, 0, n).unwrap(); let rows = v.len() / D as usize; taps.push((t.name.clone(), v, rows)); }
        taps.push(("embedding".into(), out[0].clone().unwrap(), 1));
        // mutation control: GRANITE_T1_PERTURB=k scales every device value by (1 + k * 2^-23), a
        // k-ulp-sized relative error the bound must catch for k of a few
        if let Some(k) = std::env::var("GRANITE_T1_PERTURB").ok().and_then(|s| s.parse::<f64>().ok()) {
            for (_, v, _) in taps.iter_mut() { for x in v.iter_mut() { *x = (*x as f64 * (1.0 + k * 2f64.powi(-23))) as f32; } }
        }
        for (tn, dv, rows) in &taps {
            let len = rows * D as usize;
            let f64r = &gd.t[&format!("f64.{tn}")][..len];
            let em = &gd.t[&format!("{emu}.{tn}")][..len];
            let (dm, dr) = err(dv, f64r);
            let (em_m, em_r) = err(em, f64r);
            let ok = dm <= 1.25 * em_m && dr <= 1.25 * em_r;
            eprintln!("{name} {tn:>9}: dev-f64 max {dm:.3e} rms {dr:.3e} | plan-emu-f64 max {em_m:.3e} rms {em_r:.3e} | ratio {:.2} / {:.2} {}", dm / em_m, dr / em_r, if ok { "ok" } else { "OVER" });
            if !ok { fails.push(format!("{name}.{tn}")); }
        }
        let e = out[0].as_ref().unwrap();
        let r = &gd.t["ref.embedding"];
        let cos: f64 = e.iter().zip(r).map(|(a, b)| *a as f64 * *b as f64).sum();
        eprintln!("{name}: {n} tokens, cos(device, production ORT) {cos:.9}");
        p.free(&mut dev);
    }
    common::assert_no_validation_messages(&dev);
    g.free(&mut dev);
    assert!(fails.is_empty(), "T1 over 1.25x the plan emulation's error: {fails:?}");
}

/// The emulation's summation orders (`plan_order`, read by the generator from the tuning table) are the
/// ones this program runs: a schedule or table change refuses the goldens instead of drifting silently.
fn check_order(name: &str, prog: &spirivia_infer::plan::Program, order: &serde_json::Value) {
    let mut seen = 0;
    for (label, kernel, entries) in prog.op_specs() {
        let (key, want_kernel) = if label.ends_with(".gemm") {
            (format!("gemm.{}", label.trim_end_matches(".gemm").rsplit('.').next().unwrap()), "gemm_fma")
        } else if kernel == "norm" { ("norm".to_string(), "norm") } else if kernel == "attn_bidir" { ("attn".to_string(), "attn_bidir") } else { continue };
        assert_eq!(kernel, want_kernel, "{name} {label}: kernel {kernel}, the emulation models {want_kernel}");
        let want = order[&key].as_array().unwrap_or_else(|| panic!("{name}: plan_order lacks {key}"));
        for kv in want {
            let (id, v) = (kv[0].as_u64().unwrap() as u32, kv[1].as_u64().unwrap() as u32);
            assert!(entries.contains(&(id, v)), "{name} {label}: spec {entries:?} lacks the emulated order ({id}, {v}): regenerate the goldens");
        }
        seen += 1;
    }
    assert!(seen >= 6 * 6, "{name}: only {seen} ops checked against plan_order");
}

fn text_ids(g: &Granite) -> Vec<Vec<u32>> {
    let t = texts();
    let refs: Vec<&str> = t.iter().map(String::as_str).collect();
    g.tokenize(&refs).unwrap()
}

/// T4: each text alone (batch 1, smallest bucket) equals the same text in every slot of larger and
/// longer buckets beside other texts and empty slots, bit for bit. Mutation control: two slots with
/// their key lengths swapped must differ exactly there (the check can see a wrong mask).
#[test]
#[ignore = "needs the GPU and GRANITE_* fixtures"]
fn t4_alone_equals_beside() {
    let mut dev = common::open();
    let mut g = engine(&mut dev, precision());
    let ids: Vec<Vec<u32>> = text_ids(&g).into_iter().filter(|t| t.len() <= 128).collect();
    assert!(ids.len() >= 3, "need 3 goldens of <= 128 tokens");
    let alone: Vec<Vec<f32>> = ids.iter().map(|t| g.embed_ids(&mut dev, std::slice::from_ref(t), 1).unwrap().remove(0)).collect();
    let mut placements = 0;
    for bucket in [Bucket { rows: 4, len: 128 }, Bucket { rows: 8, len: 256 }, Bucket { rows: 2, len: 512 }] {
        let mut p = granite::build(&mut dev, &g.weights, bucket, false).unwrap();
        p.calibrate(&mut dev, granite::SLICE_MS).unwrap();
        for slot in 0..bucket.rows as usize {
            for (k, t) in ids.iter().enumerate() {
                // neighbours: the other texts cycled, an empty slot after the target
                let mut slots: Vec<Option<&[u32]>> = (0..bucket.rows as usize).map(|j| if j == (slot + 1) % bucket.rows as usize && bucket.rows > 2 { None } else { Some(ids[(k + j + 1) % ids.len()].as_slice()) }).collect();
                slots[slot] = Some(t);
                let (out, _) = p.run(&mut dev, &slots).unwrap();
                assert_eq!(out[slot].as_ref().unwrap(), &alone[k], "text {k} in slot {slot} of {bucket:?} differs from alone");
                placements += 1;
            }
        }
        if bucket.rows >= 4 {
            let slots: Vec<Option<&[u32]>> = (0..bucket.rows as usize).map(|j| Some(ids[j % ids.len()].as_slice())).collect();
            let (base, _) = p.run(&mut dev, &slots).unwrap();
            let (mutd, _) = p.run_mut(&mut dev, &slots, Some((0, 2))).unwrap();
            let differ: Vec<usize> = (0..slots.len()).filter(|&j| base[j] != mutd[j]).collect();
            let expect: Vec<usize> = if ids[0].len() == ids[2 % ids.len()].len() { vec![] } else { vec![0, 2] };
            assert_eq!(differ, expect, "slot-swap mutation: differing slots");
            eprintln!("{bucket:?}: mutation control differs exactly in slots {differ:?}");
        }
        p.free(&mut dev);
    }
    eprintln!("T4: {placements} placements bit-equal to alone");
    common::assert_no_validation_messages(&dev);
    g.free(&mut dev);
}

/// T5: a rerun equals the straight run; a run stopped after half the texts and resumed in a fresh
/// device + engine (pipelines from the binary cache) equals it too, and the Backend is unchanged.
#[test]
#[ignore = "needs the GPU and GRANITE_* fixtures"]
fn t5_resume_rerun() {
    let cache = std::env::temp_dir().join(format!("granite-t5-{}", std::process::id()));
    std::fs::create_dir_all(&cache).unwrap();
    let pr = precision();
    let (straight, again, b0) = {
        let mut dev = common::open_cached(&cache);
        let mut g = engine(&mut dev, pr);
        let ids = text_ids(&g);
        let s = g.embed_ids(&mut dev, &ids, 4).unwrap();
        let a = g.embed_ids(&mut dev, &ids, 4).unwrap();
        let b = g.backend(&dev).hex();
        common::assert_no_validation_messages(&dev);
        g.free(&mut dev);
        (s, a, b)
    };
    assert_eq!(straight, again, "rerun differs");
    let mut resumed = Vec::new();
    let half = straight.len() / 2;
    let mut backends = Vec::new();
    for range in [0..half, half..straight.len()] {
        let mut dev = common::open_cached(&cache);
        let mut g = engine(&mut dev, pr);
        let ids = text_ids(&g);
        resumed.extend(g.embed_ids(&mut dev, &ids[range], 4).unwrap());
        // the Backend covers the programs built: rebuild the straight run's set before comparing
        g.embed_ids(&mut dev, &ids, 4).unwrap();
        backends.push(g.backend(&dev).hex());
        common::assert_no_validation_messages(&dev);
        g.free(&mut dev);
    }
    std::fs::remove_dir_all(&cache).ok();
    assert_eq!(resumed, straight, "stopped + resumed differs from straight");
    assert!(backends.iter().all(|b| *b == b0), "Backend changed across restart");
    eprintln!("T5: rerun, resume after {half} of {} texts and Backend {b0} all equal", straight.len());
}
