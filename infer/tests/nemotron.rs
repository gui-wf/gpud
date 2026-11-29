//! Nemotron-3-Diarization on the device (T1, T2, T3, T4, T5), under the Khronos validation layer with
//! synchronization validation (T7). Fixtures: tools/nemotron_ref.py (SPIRIVIA_INFER_FIXTURES), canary
//! WAVs (SPIRIVIA_NEMOTRON_DATA). Precision plan: NEMOTRON_PRECISION (fma | fmatiled | split, default fma: T8 adopted it).
mod common;
use common::nem::*;
use common::*;
use spirivia_infer::models::nemotron::{self as nm, Nemotron, Precision, SlotIn, SpeakerCache};

const CHUNKED: [&str; 4] = ["INST_032", "INST_030", "INST_038", "INST_023"];

fn precision() -> Precision { std::env::var("NEMOTRON_PRECISION").ok().and_then(|s| Precision::parse(&s)).unwrap_or(Precision::F32Fma) }

// T1 bound: against the exact function (tools/nemotron_f64.py, float64 on the golden's own chunk
// inputs), the device's error is at most 1.25x torch fp32's (max and RMS, per tap).

#[test]
fn t1_features_and_embeds() {
    let mut dev = open();
    let blob = blob();
    let w = nm::Weights::load(&mut dev, &blob, precision()).unwrap();
    let mut p = nm::build_embed(&mut dev, &w, true).unwrap();
    p.calibrate(&mut dev, nm::SLICE_MS).unwrap();
    let mut worst = 0f64;
    for id in CHUNKED {
        let g = Golden::load(id, "t1");
        let a = Golden::load(id, "f64");
        let x = wav(id);
        let y = nm::preemphasis(&x);
        let (frames, valid) = nm::mel_frames(x.len());
        assert_eq!(frames, g.rows("features"));
        // the first embed run: mel frames [0, 3072), samples from -256
        let mut buf = vec![0f32; nm::EMB_SAMPLES as usize];
        for (i, b) in buf.iter_mut().enumerate() { let s = i as i64 - 256; if s >= 0 && (s as usize) < y.len() { *b = y[s as usize]; } }
        let (emb, st) = p.run(&mut dev, &buf, valid as u32).unwrap();
        assert!(st.max_slice_ms() <= spirivia_infer::plan::HARD_SLICE_MS);
        let nf = (nm::EMB_MEL as usize).min(frames);
        let feat = p.tap(&mut dev, "features", nf as u32).unwrap();
        let ne = (nm::EMB_ROWS as usize).min(g.rows("embeds"));
        for (name, dv, n, cols) in [("features", feat, nf, 128usize), ("embeds", emb[..ne * 512].to_vec(), ne, 512)] {
            let exact = &a.get64(name)[..n * cols];
            let (fm, fr) = err64(&g.get(name)[..n * cols], exact);
            let (dm, dr) = err64(&dv, exact);
            eprintln!("{id} {name}: dev-exact max {dm:.3e} rms {dr:.3e}; torch fp32-exact max {fm:.3e} rms {fr:.3e}");
            worst = worst.max(dm / fm.max(1e-30)).max(dr / fr.max(1e-30));
            assert!(dm <= 1.25 * fm && dr <= 1.25 * fr, "{id} {name}: device error over 1.25x torch fp32's error against the exact function");
        }
    }
    eprintln!("worst ratio to floor {worst:.3}");
    p.free(&mut dev);
    w.free(&mut dev);
    assert_no_validation_messages(&dev);
}

#[test]
fn t1_layers_teacher_forced() {
    let mut dev = open();
    let blob = blob();
    let w = nm::Weights::load(&mut dev, &blob, precision()).unwrap();
    let mut p = nm::build_encoder(&mut dev, &w, 1, true).unwrap();
    p.calibrate(&mut dev, nm::SLICE_MS).unwrap();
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
            for n in &names {
                let key = format!("c{c}.{n}");
                let (dv, r) = if n == "logits" { (out[0].clone().unwrap(), g.get(&key).to_vec()) } else {
                    let per = if n == "up" { rows as u32 * 8 } else { rows as u32 };
                    let mut r = g.get(&key).to_vec();
                    // the device fuses the classifier's first ReLU into the upsampler
                    if n == "up" { for v in r.iter_mut() { *v = v.max(0.0); } }
                    (p.tap(&mut dev, n, 0, per).unwrap(), r)
                };
                let mut ex = a.get64(&key).to_vec();
                if n == "up" { for v in ex.iter_mut() { *v = v.max(0.0); } }
                let (fm, fr) = err64(&r, &ex);
                let (dm, dr) = err64(&dv, &ex);
                let ok = dm <= 1.25 * fm && dr <= 1.25 * fr;
                eprintln!("{id} {key}: dev-exact max {dm:.3e} rms {dr:.3e}; torch fp32-exact max {fm:.3e} rms {fr:.3e}{}", if ok { "" } else { "  OVER" });
                if !ok { fails.push(key.clone()); }
            }
        }
    }
    p.free(&mut dev);
    w.free(&mut dev);
    assert_no_validation_messages(&dev);
    assert!(fails.is_empty(), "over 1.25x the floor (first failing: {}): {fails:?}", fails[0]);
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
