//! T7: device facts, subgroup readback, validation and synchronization validation, and the mutation
//! control that proves sync validation is live (a program recorded without barriers must be flagged).
mod common;
use common::*;
use spirivia_infer::ops;
use spirivia_infer::plan::{Builder, Kind};
use spirivia_infer::vk::*;

#[test]
fn device_facts_and_probe_copy() {
    let mut dev = open();
    let f = dev.facts().clone();
    eprintln!("{f:#?}");
    assert!(f.global_priority_low, "compute queue must be at LOW global priority");
    // the K1 kernels are enabled exactly when the device lists their matrix shape
    assert_eq!(f.coopmat_f16, f.caps.has_k1());
    let n4 = 1024u32;
    let mut b = Builder::new().aligned_for(&dev);
    let src = b.tensor("src", Kind::Input, n4 as u64 * 16);
    let mid = b.tensor("mid", Kind::Intermediate, n4 as u64 * 16);
    let dst = b.tensor("dst", Kind::Output, n4 as u64 * 16);
    let fill = b.tensor("fill", Kind::Output, n4 as u64 * 16);
    ops::forced::probe(&mut b, "copy1", ProbeSpec { MODE: 1 }, n4, 4, Some(src), mid, 0).unwrap();
    ops::forced::probe(&mut b, "copy2", ProbeSpec { MODE: 1 }, n4, 4, Some(mid), dst, 0).unwrap();
    ops::forced::probe(&mut b, "fill", ProbeSpec { MODE: 2 }, n4, 4, None, fill, 0xdeadbeef).unwrap();
    let data: Vec<u32> = (0..n4 * 4).map(|i| i.wrapping_mul(2654435761)).collect();
    let (p, _) = build_run(&mut dev, b, |d, p| p.write(d, src, 0, &u32s(&data)).unwrap());
    // one barrier where copy1 and copy2 share a submission (copy2 reads what copy1 wrote); none where
    // calibration gave each its own (a CPU device), the submission boundary orders them
    let shared = p.slices.iter().any(|s| s.contains(&0) && s.contains(&1));
    assert_eq!(p.barriers, shared as usize, "copy2 reads what copy1 wrote (slices {:?})", p.slices);
    assert_eq!(as_u32(&p.read(&mut dev, dst, 0, n4 as u64 * 16).unwrap()), data);
    assert!(as_u32(&p.read(&mut dev, fill, 0, n4 as u64 * 16).unwrap()).iter().all(|&x| x == 0xdeadbeef));
    // no size required: the executable reports one the device runs (0 where it cannot report one)
    let c = &f.caps;
    for pl in p.pipelines() { assert!((c.sg_min..=c.sg_max).contains(&pl.subgroup) || (!c.exec_props && pl.subgroup == 0), "subgroup {} outside {}..={}", pl.subgroup, c.sg_min, c.sg_max); }
    p.free(&mut dev);
    assert_no_validation_messages(&dev);
}

/// Mutation control: the same dependent copies without the barrier must raise a sync hazard.
#[test]
fn sync_validation_catches_a_missing_barrier() {
    let mut dev = open();
    let n4 = 1024u32;
    let mut b = Builder::new().aligned_for(&dev);
    b.omit_barriers_for_test = true;
    let src = b.tensor("src", Kind::Input, n4 as u64 * 16);
    let mid = b.tensor("mid", Kind::Intermediate, n4 as u64 * 16);
    let dst = b.tensor("dst", Kind::Output, n4 as u64 * 16);
    ops::forced::probe(&mut b, "copy1", ProbeSpec { MODE: 1 }, n4, 4, Some(src), mid, 0).unwrap();
    ops::forced::probe(&mut b, "copy2", ProbeSpec { MODE: 1 }, n4, 4, Some(mid), dst, 0).unwrap();
    let mut prog = b.finish(&mut dev).unwrap();
    // both ops in one submission: the hazard is then inside one command buffer (calibration packs them
    // so on a GPU; a CPU device keeps one op per submission, so pack them by hand)
    prog.calibrate(&mut dev, spirivia_infer::plan::DEFAULT_SLICE_MS).unwrap();
    prog.repack_for_test(&mut dev, vec![0..2]).unwrap();
    let _ = prog.run(&mut dev);
    let m = dev.take_messages();
    prog.free(&mut dev);
    assert!(m.iter().any(|s| s.contains("READ_AFTER_WRITE hazard")), "expected a sync hazard, got {m:?}");
}

/// A submission refused by the ceiling (a stall: injected, so no real display is stalled) is retried,
/// not failed: `run` resumes after it with the rest re-split smaller and gives the same bits; under
/// persistent refusal it ends with a clear SliceBudget error; `calibrate` re-measures past one.
#[test]
fn refused_submission_retries_smaller_with_identical_outputs() {
    let mut dev = open();
    if dev.caps().ceiling.ms().is_none() { eprintln!("no ceiling on this device: nothing to refuse"); return; }
    let n4 = 1u32 << 16;
    let bytes = n4 as u64 * 16;
    let mut b = Builder::new().aligned_for(&dev);
    let src = b.tensor("src", Kind::Input, bytes);
    let mut prev = src;
    for i in 0..16 {
        let next = if i == 15 { b.tensor("dst", Kind::Output, bytes) } else { b.tensor(&format!("t{i}"), Kind::Intermediate, bytes) };
        ops::forced::probe(&mut b, &format!("copy{i}"), ProbeSpec { MODE: 1 }, n4, 4, Some(prev), next, 0).unwrap();
        prev = next;
    }
    let dst = prev;
    let mut p = b.finish(&mut dev).unwrap();
    let data: Vec<u32> = (0..n4 * 4).map(|i| i.wrapping_mul(2654435761) ^ 0x5bd1e995).collect();
    p.write(&mut dev, src, 0, &u32s(&data)).unwrap();
    // a stall during calibration: the measurement is retaken, no reading over the ceiling survives
    dev.inject_overrun_for_test(vec![3]);
    p.calibrate(&mut dev, spirivia_infer::plan::DEFAULT_SLICE_MS).unwrap();
    assert!(p.measured.as_ref().unwrap().iter().all(|t| dev.caps().ceiling.admits(t * 1e3)));
    dev.inject_overrun_for_test(vec![]);
    p.repack_for_test(&mut dev, vec![0..8, 8..16]).unwrap();
    let clean = p.run(&mut dev).unwrap();
    assert!(clean.overruns_ms.is_empty() && clean.slices_s.len() == 2);
    let reference = p.read(&mut dev, dst, 0, bytes).unwrap();
    assert_eq!(as_u32(&reference), data);
    // the first slice reads as a stall: refused, the other 8 ops run re-split into smaller submissions
    p.write(&mut dev, dst, 0, &vec![0u8; bytes as usize]).unwrap();
    dev.inject_overrun_for_test(vec![0]);
    let st = p.run(&mut dev).unwrap();
    eprintln!("refused {:?} ms, then {} submissions, max {:.3} ms", st.overruns_ms, st.slices_s.len(), st.max_slice_ms());
    assert_eq!(st.overruns_ms.len(), 1);
    assert!(st.slices_s.len() >= 2, "the remaining 8 ops ran in {} submission(s), not re-split", st.slices_s.len());
    assert!(dev.caps().ceiling.admits(st.max_slice_ms()));
    assert_eq!(p.read(&mut dev, dst, 0, bytes).unwrap(), reference, "retried run changed the output");
    assert_eq!(p.slices, vec![0..8, 8..16], "the program's own packing is untouched");
    // a refusal inside the re-split remainder halves again and still completes
    p.write(&mut dev, dst, 0, &vec![0u8; bytes as usize]).unwrap();
    dev.inject_overrun_for_test(vec![0, 1]);
    let st = p.run(&mut dev).unwrap();
    assert_eq!(st.overruns_ms.len(), 2);
    assert_eq!(p.read(&mut dev, dst, 0, bytes).unwrap(), reference);
    // persistent contention: every submission refused, the run ends with a clear error
    dev.inject_overrun_for_test((0..1000).collect());
    match p.run(&mut dev) {
        Err(spirivia_infer::Error::SliceBudget(m)) => { assert!(m.contains("persistent contention"), "{m}"); }
        other => panic!("expected SliceBudget, got {:?}", other.map(|s| s.overruns_ms)),
    }
    dev.inject_overrun_for_test(vec![]);
    p.free(&mut dev);
    assert_no_validation_messages(&dev);
}

/// The f16 store answer is stored under the device key with a cache dir: a second device reads the
/// same choice from it, without probing.
#[test]
fn f16_store_answer_is_stored_per_device_key() {
    let dir = std::env::temp_dir().join(format!("spirivia-f16store-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let spec = GemvRowsSpec { F16_CVT: 0, W_F32: false, WG_X: 64, SG: 64, HW: 0, RMAX: 8, ACT: 0, HAS_BIAS: false, HAS_RES: false, RES_FIRST: false, OUT_F32: false, RES_F32: false, X_F32: false, W_I8: false };
    let first = {
        let mut dev = open_cached(&dir);
        dev.pipeline_for(&spec).unwrap();
        dev.caps().f16_store
    };
    let files: Vec<_> = walk(&dir).into_iter().filter(|p| p.file_name().unwrap().to_string_lossy().starts_with("f16store-")).collect();
    let shipped = spirivia_infer::probe::f16_store_shipped(&first_caps(&dir), true, spirivia_infer::caps::Last::Mul).is_some();
    if shipped {
        // a shipped answer is not measured, so nothing is stored
        assert!(files.is_empty(), "shipped answer stored again: {files:?}");
        let mut dev = open_cached(&dir);
        dev.pipeline_for(&spec).unwrap();
        assert_eq!(dev.caps().f16_store, first);
        let _ = std::fs::remove_dir_all(&dir);
        return;
    }
    assert_eq!(files.len(), 1, "one stored answer, got {files:?}");
    let m0 = std::fs::metadata(&files[0]).unwrap().modified().unwrap();
    let mut dev = open_cached(&dir);
    dev.pipeline_for(&spec).unwrap();
    assert_eq!(dev.caps().f16_store, first, "the stored answer differs from the measured one");
    assert_eq!(std::fs::metadata(&files[0]).unwrap().modified().unwrap(), m0, "rewritten: the second device probed again");
    assert_no_validation_messages(&dev);
    drop(dev);
    let _ = std::fs::remove_dir_all(&dir);
}

fn first_caps(dir: &std::path::Path) -> spirivia_infer::caps::Caps { open_cached(dir).caps().clone() }

/// The shipped f16 store answers (src/tuning/f16store.json) are the probe's: on a listed device build
/// every listed entry equals a fresh probe. Prints this device's entry for the table.
#[test]
fn f16_store_shipped_answers_equal_the_probe() {
    use spirivia_infer::caps::Last;
    use spirivia_infer::probe::{f16_fuses, f16_store_key, f16_store_shipped};
    let mut dev = open();
    let (plain, fenced) = (f16_fuses(&mut dev, 2).unwrap(), f16_fuses(&mut dev, 4).unwrap());
    let pick = |gemv: bool, l: Last| if !plain.fuses(gemv, l) { 2 } else if !fenced.fuses(gemv, l) { 4 } else { 1 };
    let row = |gemv: bool| Last::ALL.map(|l| pick(gemv, l));
    let caps = dev.caps().clone();
    eprintln!("f16store entry: \"{}\": {{\"gemm\": {:?}, \"gemv\": {:?}}}", f16_store_key(&caps), row(false), row(true));
    for gemv in [false, true] { for l in Last::ALL {
        if let Some(v) = f16_store_shipped(&caps, gemv, l) { assert_eq!(v, pick(gemv, l), "shipped {} {l:?} differs from the probe", if gemv { "gemv" } else { "gemm" }); }
    } }
    assert_no_validation_messages(&dev);
}

fn walk(d: &std::path::Path) -> Vec<std::path::PathBuf> {
    let mut out = Vec::new();
    for e in std::fs::read_dir(d).into_iter().flatten().flatten() { let p = e.path(); if p.is_dir() { out.extend(walk(&p)); } else { out.push(p); } }
    out
}

/// Device-choice constant names per kernel (the //@order and //@tile annotations) and contract names.
fn kernel_fields() -> (std::collections::BTreeSet<String>, std::collections::BTreeMap<String, std::collections::BTreeSet<String>>) {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
    let (mut choice, mut contract) = (std::collections::BTreeSet::new(), std::collections::BTreeMap::new());
    for e in std::fs::read_dir(&dir).unwrap() {
        let p = e.unwrap().path();
        if p.extension().map(|x| x != "comp").unwrap_or(true) { continue; }
        let stem = p.file_stem().unwrap().to_string_lossy().to_string();
        let camel: String = stem.split('_').map(|w| { let mut c = w.chars(); c.next().map(|f| f.to_uppercase().collect::<String>() + c.as_str()).unwrap_or_default() }).collect();
        let set: &mut std::collections::BTreeSet<String> = contract.entry(format!("{camel}Contract")).or_default();
        for line in std::fs::read_to_string(&p).unwrap().lines() {
            let code = line.split("//").next().unwrap();
            let name = if code.contains("local_size_x_id") { Some("WG_X".to_string()) }
                else if code.trim_start().starts_with("layout(constant_id") { code.split("const ").nth(1).and_then(|r| r.split_whitespace().nth(1)).map(str::to_string) } else { None };
            let Some(name) = name else { continue };
            if line.contains("//@order") || line.contains("//@tile") { choice.insert(name); } else { set.insert(name); }
        }
    }
    (choice, contract)
}

/// Every way a model source names a device choice: a `*Spec {` literal, `forced::`, a device-choice
/// field outside a contract that has a field of that name, or an env knob for one.
fn violations(src: &str) -> Vec<String> {
    let (choice, contract) = kernel_fields();
    let code: String = src.lines().map(|l| l.split("//").next().unwrap()).collect::<Vec<_>>().join("\n");
    let mut v = Vec::new();
    let bytes = code.as_bytes();
    let ident_before = |i: usize| -> String { let s = &code[..i]; let t = s.trim_end(); t[t.rfind(|c: char| !(c.is_alphanumeric() || c == '_')).map(|x| x + 1).unwrap_or(0)..].to_string() };
    for (i, _) in code.match_indices('{') {
        let id = ident_before(i);
        if id.ends_with("Spec") && id.len() > 4 { v.push(format!("names a spec: {id} {{")); }
    }
    if code.contains("forced::") { v.push("calls ops::forced (spec level)".into()); }
    for name in &choice {
        for (i, _) in code.match_indices(name.as_str()) {
            let after = &code[i + name.len()..];
            let bound = i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
            if !bound || !after.starts_with(':') || after.starts_with("::") { continue; }
            // the enclosing literal: the nearest unmatched '{'
            let mut depth = 0i32;
            let mut j = i;
            let open = loop {
                if j == 0 { break None; }
                j -= 1;
                match bytes[j] { b'}' => depth += 1, b'{' if depth == 0 => break Some(j), b'{' => depth -= 1, _ => {} }
            };
            let owner = open.map(ident_before).unwrap_or_default();
            if !contract.get(&owner).map(|s| s.contains(name)).unwrap_or(false) { v.push(format!("names device choice {name} in {owner}")); }
        }
    }
    v
}

/// T7 hygiene: models state contracts; the device's schedule makes every device choice.
#[test]
fn models_name_no_device_choice() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/models");
    let mut bad = Vec::new();
    for e in std::fs::read_dir(&dir).unwrap() {
        let p = e.unwrap().path();
        for x in violations(&std::fs::read_to_string(&p).unwrap()) { bad.push(format!("{}: {x}", p.file_name().unwrap().to_string_lossy())); }
    }
    assert!(bad.is_empty(), "models name device choices:\n{}", bad.join("\n"));
}

/// Mutation control: each kind of violation is caught, and a contract's own fields are not.
#[test]
fn hygiene_scan_catches_device_choices() {
    assert!(violations("let s = GemvRowsSpec { F16_CVT: 0, RMAX: 8, ..Default::default() };").iter().any(|x| x.contains("spec")));
    assert!(violations("ops::forced::norm(b, l, s, p, x, y, None, None)").iter().any(|x| x.contains("forced")));
    assert!(violations("let c = NormContract { WG_X: 256, MODE: 0 };").iter().any(|x| x.contains("WG_X")));
    assert!(violations("let t = Tile { SGM: 4 };").iter().any(|x| x.contains("SGM")));
    assert!(violations("let c = LstmSeqContract { H, WG_X: 4 * H };").is_empty(), "lstm_seq's WG_X is its contract (4H)");
    assert!(violations("let c = AttnCachedContract { D: 64, MAXCH: 16, OUT_F32: false };").is_empty());
}
