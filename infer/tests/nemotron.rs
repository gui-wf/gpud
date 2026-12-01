//! Nemotron-3-Diarization on the device (T1, T2, T3, T4, T5), under the Khronos validation layer with
//! synchronization validation (T7). Fixtures: tools/nemotron_ref.py (SPIRIVIA_INFER_FIXTURES), canary
//! WAVs (SPIRIVIA_NEMOTRON_DATA). Precision plan: NEMOTRON_PRECISION (fma | fmatiled | split, default fma: T8 adopted it).
mod common;
use common::nem::*;
use common::*;
use spirivia_infer::models::nemotron::{self as nm, Nemotron, Precision, SlotIn, SpeakerCache};

const CHUNKED: [&str; 4] = ["INST_032", "INST_030", "INST_038", "INST_023"];

fn precision() -> Precision { std::env::var("NEMOTRON_PRECISION").ok().and_then(|s| Precision::parse(&s)).unwrap_or(Precision::F32Fma) }

// T1, implementation exactness: the device equals its plan, emulated on the host op for op
// (common/nem_emu.rs over spirivia_infer::emu), bit for bit, on every tap. The orders the emulation uses
// come from the device's tuning table, and `Plan::check` refuses a program that runs others (a schedule
// change). The plan's accuracy is not T1's question: the plan is chosen by T3 and the measure (ADR
// 0007). Printed for the record: device and torch fp32 against the exact function (float64).
// Mutation control: NEMOTRON_T1_PERTURB=k scales every device value by (1 + k 2^-23); k = 1 must fail.
// NEMOTRON_EMU_DIR caches the emulation (keyed by plan, input and table) so `t1_emulate` can fill it
// on the CPU before the device runs.

fn perturb(v: &mut [f32]) {
    if let Some(k) = std::env::var("NEMOTRON_T1_PERTURB").ok().and_then(|s| s.parse::<f64>().ok()) {
        for x in v.iter_mut() { *x = (*x as f64 * (1.0 + k * 2f64.powi(-23))) as f32; }
    }
}

/// Elements whose bits differ, and the largest |device - emulation|.
fn bitdiff(d: &[f32], e: &[f32]) -> (usize, f64) {
    assert_eq!(d.len(), e.len());
    d.iter().zip(e).fold((0, 0f64), |(n, m), (a, b)| if a.to_bits() == b.to_bits() { (n, m) } else { (n + 1, m.max((*a as f64 - *b as f64).abs())) })
}

fn emu_cached(key: &str, f: impl FnOnce() -> std::collections::HashMap<String, Vec<f32>>) -> std::collections::HashMap<String, Vec<f32>> {
    let Ok(dir) = std::env::var("NEMOTRON_EMU_DIR") else { return f() };
    let table = crc32(&std::fs::read(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/tuning").join(common::nem_emu::TABLE)).unwrap());
    let p = std::path::Path::new(&dir).join(format!("{key}.{table:08x}.{:08x}.bin", crc32(&std::fs::read(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/emu.rs")).unwrap())));
    // raw little-endian: (name length, name, count, f32 bits) per tensor
    if let Ok(b) = std::fs::read(&p) {
        let (mut m, mut i) = (std::collections::HashMap::new(), 0);
        let u = |i: &mut usize| { let v = u32::from_le_bytes(b[*i..*i + 4].try_into().unwrap()) as usize; *i += 4; v };
        while i < b.len() {
            let nl = u(&mut i); let name = String::from_utf8(b[i..i + nl].to_vec()).unwrap(); i += nl;
            let n = u(&mut i); m.insert(name, b[i..i + 4 * n].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()); i += 4 * n;
        }
        return m;
    }
    let m = f();
    let mut b = Vec::new();
    for (k, v) in &m { b.extend((k.len() as u32).to_le_bytes()); b.extend(k.as_bytes()); b.extend((v.len() as u32).to_le_bytes()); for x in v { b.extend(x.to_le_bytes()); } }
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(&p, b).unwrap();
    m
}

fn embed_input(id: &str) -> (Vec<f32>, usize) {
    let x = wav(id);
    let y = nm::preemphasis(&x);
    let (_, valid) = nm::mel_frames(x.len());
    // the first embed run: mel frames [0, 3072), samples from -256
    let mut buf = vec![0f32; nm::EMB_SAMPLES as usize];
    for (i, b) in buf.iter_mut().enumerate() { let s = i as i64 - 256; if s >= 0 && (s as usize) < y.len() { *b = y[s as usize]; } }
    (buf, valid)
}

fn emu_embed(plan: &common::nem_emu::Plan, w: &common::nem_emu::W, id: &str) -> std::collections::HashMap<String, Vec<f32>> {
    let (buf, valid) = embed_input(id);
    emu_cached(&format!("{}.{id}.embed", precision().name()), || {
        let (f, e) = common::nem_emu::embed(plan, w, &buf, valid.min(nm::EMB_MEL as usize));
        [("features".to_string(), f), ("embeds".to_string(), e)].into_iter().collect()
    })
}

fn emu_chunk(plan: &common::nem_emu::Plan, w: &common::nem_emu::W, id: &str, g: &Golden, c: usize) -> std::collections::HashMap<String, Vec<f32>> {
    let (rows, keys) = g.steps()[c];
    emu_cached(&format!("{}.{id}.c{c}", precision().name()), || common::nem_emu::encoder(plan, w, g.get(&format!("c{c}.input")), rows, keys))
}

/// Fill the emulation cache (NEMOTRON_EMU_DIR) on the CPU, no device: run before the GPU tests.
#[test]
#[ignore = "fills NEMOTRON_EMU_DIR for t1_*"]
fn t1_emulate() {
    assert!(std::env::var("NEMOTRON_EMU_DIR").is_ok(), "NEMOTRON_EMU_DIR");
    let blob = blob();
    let (plan, w) = (common::nem_emu::Plan::new(precision()), common::nem_emu::W::new(&blob));
    for id in CHUNKED {
        let t = std::time::Instant::now();
        emu_embed(&plan, &w, id);
        let g = Golden::load(id, "t1");
        for c in 0..2usize.min(g.steps().len()) { emu_chunk(&plan, &w, id, &g, c); }
        eprintln!("{id}: emulated in {:.1} s", t.elapsed().as_secs_f64());
    }
}

#[test]
fn t1_features_and_embeds() {
    let mut dev = open();
    let blob = blob();
    let w = nm::Weights::load(&mut dev, &blob, precision()).unwrap();
    let mut p = nm::build_embed(&mut dev, &w, true).unwrap();
    p.calibrate(&mut dev, nm::SLICE_MS).unwrap();
    let (plan, ew) = (common::nem_emu::Plan::new(precision()), common::nem_emu::W::new(&blob));
    let mut fails = Vec::new();
    for id in CHUNKED {
        let g = Golden::load(id, "t1");
        let a = Golden::load(id, "f64");
        let (buf, valid) = embed_input(id);
        let frames = g.rows("features");
        let (emb, st) = p.run(&mut dev, &buf, valid as u32).unwrap();
        assert!(st.max_slice_ms() <= spirivia_infer::plan::HARD_SLICE_MS);
        let em = emu_embed(&plan, &ew, id);
        let nf = (nm::EMB_MEL as usize).min(frames);
        let ne = (nm::EMB_ROWS as usize).min(g.rows("embeds"));
        let feat = p.tap(&mut dev, "features", nf as u32).unwrap();
        for (name, mut dv, n, cols) in [("features", feat, nf, 128usize), ("embeds", emb[..ne * 512].to_vec(), ne, 512)] {
            perturb(&mut dv);
            let exact = &a.get64(name)[..n * cols];
            let (fm, fr) = err64(&g.get(name)[..n * cols], exact);
            let (dm, dr) = err64(&dv, exact);
            let (nd, md) = bitdiff(&dv, &em[name][..n * cols]);
            eprintln!("{id} {name}: dev != emu {nd} of {} (max {md:.3e}) | dev-exact max {dm:.3e} rms {dr:.3e}; torch fp32-exact max {fm:.3e} rms {fr:.3e}", n * cols);
            if nd > 0 { fails.push(format!("{id}.{name}")); }
        }
    }
    plan.check(&p.prog);
    p.free(&mut dev);
    w.free(&mut dev);
    assert_no_validation_messages(&dev);
    assert!(fails.is_empty(), "device differs from its emulated plan: {fails:?}");
}

#[test]
fn t1_layers_teacher_forced() {
    let mut dev = open();
    let blob = blob();
    let w = nm::Weights::load(&mut dev, &blob, precision()).unwrap();
    let mut p = nm::build_encoder(&mut dev, &w, 1, true).unwrap();
    p.calibrate(&mut dev, nm::SLICE_MS).unwrap();
    let (plan, ew) = (common::nem_emu::Plan::new(precision()), common::nem_emu::W::new(&blob));
    let mut names: Vec<String> = vec!["in_ln".into()];
    names.extend((0..nm::LAYERS).map(|i| format!("layer{i}")));
    names.extend(["final", "proj", "up", "logits"].map(String::from));
    let mut fails = Vec::new();
    for id in CHUNKED {
        let g = Golden::load(id, "t1");
        let a = Golden::load(id, "f64");
        let steps = g.steps();
        for c in 0..2usize.min(steps.len()) {
            let (rows, keys) = steps[c];
            let x = g.get(&format!("c{c}.input"));
            let (out, st) = p.run(&mut dev, &[Some(SlotIn { x, rows: rows as u32, keys: keys as u32 })], None).unwrap();
            assert!(st.max_slice_ms() <= spirivia_infer::plan::HARD_SLICE_MS);
            let em = emu_chunk(&plan, &ew, id, &g, c);
            for n in &names {
                let key = format!("c{c}.{n}");
                let (mut dv, r) = if n == "logits" { (out[0].clone().unwrap(), g.get(&key).to_vec()) } else {
                    let per = if n == "up" { rows as u32 * 8 } else { rows as u32 };
                    let mut r = g.get(&key).to_vec();
                    // the device fuses the classifier's first ReLU into the upsampler
                    if n == "up" { for v in r.iter_mut() { *v = v.max(0.0); } }
                    (p.tap(&mut dev, n, 0, per).unwrap(), r)
                };
                perturb(&mut dv);
                let mut ex = a.get64(&key).to_vec();
                if n == "up" { for v in ex.iter_mut() { *v = v.max(0.0); } }
                let (fm, fr) = err64(&r, &ex);
                let (dm, dr) = err64(&dv, &ex);
                let (nd, md) = bitdiff(&dv, &em[n.as_str()]);
                eprintln!("{id} {key}: dev != emu {nd} of {} (max {md:.3e}) | dev-exact max {dm:.3e} rms {dr:.3e}; torch fp32-exact max {fm:.3e} rms {fr:.3e}{}", dv.len(), if nd == 0 { "" } else { "  DIFF" });
                if nd > 0 { fails.push(key.clone()); }
            }
        }
    }
    plan.check(&p.prog);
    p.free(&mut dev);
    w.free(&mut dev);
    assert_no_validation_messages(&dev);
    assert!(fails.is_empty(), "device differs from its emulated plan (first: {}): {fails:?}", fails[0]);
}

/// T2: every chunk fed the reference's own input; logits against the reference's, decisions equal
/// wherever the reference margin exceeds 2x the measured error. And the host half fed the
/// reference's inputs and logits rebuilds the reference's next chunk input bit for bit.
#[test]
fn t2_teacher_forced_chunks_and_exact_host_cache() {
    let mut dev = open();
    let blob = blob();
    let silence: Vec<f32> = blob.bytes("silence").unwrap().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let w = nm::Weights::load(&mut dev, &blob, precision()).unwrap();
    let mut p = nm::build_encoder(&mut dev, &w, 1, false).unwrap();
    p.calibrate(&mut dev, nm::SLICE_MS).unwrap();
    let (mut tot, mut inside, mut outside, mut worst) = (0usize, 0usize, 0usize, 0f64);
    for id in CHUNKED {
        let g = Golden::load(id, "t1");
        let steps = g.steps();
        let n_emb = g.rows("embeds");
        let mask: Vec<bool> = (0..n_emb).map(|j| j * 8 < g.meta["mask_len"].as_u64().unwrap() as usize).collect();
        let mut cache = SpeakerCache::new();
        let mut next = 0usize;
        for (c, &(rows, keys)) in steps.iter().enumerate() {
            let x = g.get(&format!("c{c}.input"));
            let rl = g.get(&format!("c{c}.logits"));
            // host half: the input this cache state assembles equals the reference's input
            let end = (next + nm::CHUNK).min(n_emb);
            let cend = (end + nm::RIGHT).min(n_emb);
            let mut mine = cache.embeds.clone();
            mine.extend_from_slice(&cache.fifo);
            let cached = mine.len() / 512;
            mine.extend_from_slice(&g.get("embeds")[next * 512..cend * 512]);
            assert_eq!(mine.len(), x.len(), "{id} chunk {c}: input rows");
            let diff = mine.iter().zip(x).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            assert_eq!(diff, 0, "{id} chunk {c}: host cache assembled a different input ({diff} values)");
            let mut m = vec![true; cached];
            m.extend_from_slice(&mask[next..cend]);
            cache.update(x, rl, &silence, end - next, &m, 0);
            next = end;
            // device
            let (out, _) = p.run(&mut dev, &[Some(SlotIn { x, rows: rows as u32, keys: keys as u32 })], None).unwrap();
            let dl = out[0].as_ref().unwrap();
            let (em, _) = err(dl, rl);
            worst = worst.max(em);
            let (a, o) = flips(rl, dl, rows * 8, 2.0 * em);
            tot += rl.len();
            inside += a - o;
            outside += o;
        }
    }
    eprintln!("T2: {tot} logits, worst |dlogit| {worst:.3e}, decision flips inside the margin {inside}, outside {outside}");
    p.free(&mut dev);
    w.free(&mut dev);
    assert_no_validation_messages(&dev);
    assert_eq!(outside, 0);
}

/// T3 canary: the whole GPU path free-running against production (torch fp32, 4 threads, the
/// liblab/diarizers.py configuration), with the floor between trusted CPU configs (1 thread AVX512,
/// 1 thread AVX2, 4 threads).
#[test]
fn t3_canary_against_production() {
    let ids: Vec<String> = std::env::var("NEMOTRON_T3").map(|s| s.split(',').map(String::from).collect()).unwrap_or_else(|_| ["INST_032", "INST_030", "INST_038", "INST_023", "INST_057", "INST_036"].map(String::from).to_vec());
    let mut dev = open();
    let blob = blob();
    let mut m = Nemotron::new(&mut dev, &blob, precision(), nm::SLICE_MS).unwrap();
    let mut bad = Vec::new();
    for id in &ids {
        let prod = Golden::load(id, "t4");
        let x = wav(id);
        let r = m.diarize(&mut dev, &x).unwrap();
        let pl = prod.get("logits");
        let valid = prod.meta["mask_len"].as_u64().unwrap() as usize;
        let (dm, dr) = err(&r.logits, pl);
        let (dflip, _) = flips(pl, &r.logits, valid, f64::INFINITY);
        let mut floor_flips = 0usize;
        let mut floor_max = 0f64;
        for cfg in ["t1", "avx2"] {
            let f = Golden::load(id, cfg);
            let (fm, _) = err(f.get("logits"), pl);
            floor_max = floor_max.max(fm);
            floor_flips = floor_flips.max(flips(pl, f.get("logits"), valid, f64::INFINITY).0);
        }
        let segs: Vec<(u32, u32, u32)> = nm::production_order(&r.segments).iter().map(|s| (s.start, s.end, s.speaker)).collect();
        let seg_eq = segs == prod.segments();
        // frame-level disagreement of the speaker sets (a DER numerator over all valid frames)
        let mut der = 0usize;
        for f in 0..valid { if (0..8).any(|s| (sig(pl[f * 8 + s]) > 0.5) != (sig(r.logits[f * 8 + s]) > 0.5)) { der += 1; } }
        eprintln!("{id}: {} frames, logits max {dm:.3e} rms {dr:.3e} (floor max {floor_max:.3e}); decision flips {dflip} (floor {floor_flips}); frames differing {der} ({:.4}%); segments {} vs {} equal {seg_eq}",
            r.frames, 100.0 * der as f64 / valid as f64, segs.len(), prod.segments().len());
        if dflip as f64 > (floor_flips as f64 * 1.25).max(0.0) && dflip > 0 { bad.push(id.clone()); }
        if dflip == 0 && !seg_eq { bad.push(format!("{id} (segments)")); }
    }
    m.free(&mut dev);
    assert_no_validation_messages(&dev);
    assert!(bad.is_empty(), "decision flips over floor + 25%: {bad:?}");
}

fn clip(x: &[f32], s: usize) -> Vec<f32> { x[..(s * 16000).min(x.len())].to_vec() }

/// T4: a file alone equals the same file beside others, in every slot of a 3-slot program, next to
/// silence, clipped noise and files of other lengths. Mutation control: two slots' lengths swapped:
/// exactly those two differ.
#[test]
fn t4_alone_equals_beside_with_slot_swap_control() {
    let mut dev = open();
    let blob = blob();
    let mut m = Nemotron::new(&mut dev, &blob, precision(), nm::SLICE_MS).unwrap();
    let a = clip(&wav("INST_032"), 60);
    let b = clip(&wav("INST_030"), 45);
    let c = clip(&wav("INST_038"), 75);
    let silence = vec![0f32; 50 * 16000];
    let mut rng = Rng(7);
    let noise: Vec<f32> = (0..40 * 16000).map(|_| (rng.sym(1.5) as f32).clamp(-1.0, 32767.0 / 32768.0)).collect();
    let alone: Vec<Vec<f32>> = [&a, &b, &c].iter().map(|f| m.diarize(&mut dev, f).unwrap().logits).collect();
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    let mut placements = 0;
    for perm in [[0usize, 1, 2], [1, 2, 0], [2, 0, 1]] {
        let files: [&[f32]; 3] = [&a, &b, &c];
        let r = m.diarize_many(&mut dev, &files, 3, &perm).unwrap();
        for i in 0..3 { assert_eq!(bits(&r[i].logits), bits(&alone[i]), "file {i} in slot {} differs from alone", perm[i]); placements += 1; }
    }
    for nb in [&silence, &noise] {
        let files: [&[f32]; 3] = [nb, &a, nb];
        let r = m.diarize_many(&mut dev, &files, 3, &[0, 1, 2]).unwrap();
        assert_eq!(bits(&r[1].logits), bits(&alone[0]), "beside silence/noise");
        placements += 1;
    }
    let r = m.diarize_many(&mut dev, &[&c, &a], 2, &[1, 0]).unwrap();
    assert_eq!(bits(&r[0].logits), bits(&alone[2]));
    assert_eq!(bits(&r[1].logits), bits(&alone[0]));
    placements += 2;
    // mutation control: slots 0 and 2 read each other's lengths
    let base = m.diarize_many(&mut dev, &[&a, &b, &c], 3, &[0, 1, 2]).unwrap();
    m.swap = Some((0, 2));
    let sw = m.diarize_many(&mut dev, &[&a, &b, &c], 3, &[0, 1, 2]);
    m.swap = None;
    let differ: Vec<usize> = match sw {
        Ok(sw) => (0..3).filter(|&i| bits(&sw[i].logits) != bits(&base[i].logits)).collect(),
        Err(e) => panic!("swap run failed: {e}"),
    };
    eprintln!("T4: {placements} placements equal to alone; slot swap differs in slots {differ:?}");
    assert_eq!(differ, vec![0, 2]);
    m.free(&mut dev);
    assert_no_validation_messages(&dev);
}

/// T5: rerun equals the first run; a run stopped after k chunks, the device and model torn down and a
/// new process-equivalent (fresh device from the pipeline-binary cache) resuming the same file
/// state equals a straight run; Backend equal across fresh compile and cache hit.
#[test]
fn t5_rerun_and_resume() {
    let tmp = std::env::temp_dir().join(format!("nemotron-t5-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let x = clip(&wav("INST_038"), 120);
    let blob = blob();
    let mut dev = open_cached(&tmp);
    let mut m = Nemotron::new(&mut dev, &blob, precision(), nm::SLICE_MS).unwrap();
    m.warm(&mut dev, &[1]).unwrap();
    let straight = m.diarize(&mut dev, &x).unwrap().logits;
    let again = m.diarize(&mut dev, &x).unwrap().logits;
    assert!(straight.iter().zip(&again).all(|(a, b)| a.to_bits() == b.to_bits()), "rerun differs");
    let be1 = m.backend(&dev).hex();
    let mut run = m.start(&mut dev, &x).unwrap();
    for _ in 0..2 { m.step(&mut dev, 1, &mut [Some(&mut run)]).unwrap(); }
    m.free(&mut dev);
    assert_no_validation_messages(&dev);
    drop(dev);
    let mut dev = open_cached(&tmp);
    let mut m = Nemotron::new(&mut dev, &blob, precision(), nm::SLICE_MS).unwrap();
    m.warm(&mut dev, &[1]).unwrap();
    while !run.done() { m.step(&mut dev, 1, &mut [Some(&mut run)]).unwrap(); }
    let resumed = run.result().logits;
    let be2 = m.backend(&dev).hex();
    assert_eq!(straight.len(), resumed.len());
    assert!(straight.iter().zip(&resumed).all(|(a, b)| a.to_bits() == b.to_bits()), "resumed differs from straight");
    assert_eq!(be1, be2, "Backend differs between fresh compile and binary-cache hit");
    eprintln!("T5: rerun, resume after 2 chunks (new device from the binary cache) bit-equal; Backend {}", &be1[..16]);
    m.free(&mut dev);
    assert_no_validation_messages(&dev);
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn stale_fixture_is_refused() {
    // the same fixture with its generator CRC changed must be refused
    let src = std::fs::read(dir().join("INST_032.t4.safetensors")).unwrap();
    let st = safetensors::SafeTensors::deserialize(&src).unwrap();
    let (_, md) = safetensors::SafeTensors::read_metadata(&src).unwrap();
    let mut meta: serde_json::Value = serde_json::from_str(&md.metadata().as_ref().unwrap()["meta"]).unwrap();
    meta["generator_crc32"] = serde_json::json!(generator_crc() ^ 1);
    let mut mm = std::collections::HashMap::new();
    mm.insert("meta".to_string(), meta.to_string());
    let views: Vec<(String, safetensors::tensor::TensorView)> = st.tensors();
    let out = safetensors::serialize(views, &Some(mm)).unwrap();
    let p = std::env::temp_dir().join(format!("nemotron-stale-{}.safetensors", std::process::id()));
    std::fs::write(&p, out).unwrap();
    let ok = Golden::load_path(&dir().join("INST_032.t4.safetensors"));
    assert!(ok.has("logits"));
    let r = std::panic::catch_unwind(|| { Golden::load_path(&p); });
    let _ = std::fs::remove_file(&p);
    assert!(r.is_err(), "a stale fixture was accepted");
}
