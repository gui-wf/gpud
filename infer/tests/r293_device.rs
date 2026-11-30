//! resnet293 on the device (T1 goldens, T4 invariance, T5 rerun/resume) and its host fbank. Device tests
//! are #[ignore]d (run with --include-ignored) and open the device under Khronos + sync validation.
mod common;
use common::r293::{self, Golden};
use spirivia_infer::blob::Blob;
use spirivia_infer::models::resnet293::{self as m, Resnet293, Weights};
use spirivia_infer::plan::Bucket;
use std::path::PathBuf;

fn blob() -> Blob {
    let p = std::env::var("SPIRIVIA_R293_BLOB").map(PathBuf::from).unwrap_or_else(|_| std::env::temp_dir().join("r293-test.blob"));
    if !p.exists() { m::pack(&r293::onnx(), &p).expect("pack"); }
    Blob::open(&p).expect("blob")
}

#[test]
fn pack_checks_graph() {
    let p = std::env::temp_dir().join(format!("r293-pack-{}.blob", std::process::id()));
    let e = m::pack(&r293::onnx(), &p).expect("pack");
    assert_eq!(e.len(), 2 * 296 + 2);
    let b = Blob::open(&p).unwrap();
    b.verify().unwrap();
    let c = m::graph_pool_constants(&r293::onnx()).unwrap();
    assert!(c.contains(&1.0) && c.contains(&1e-7), "{c:?}");
    std::fs::remove_file(p).unwrap();
}

#[test]
fn stale_fixture_refused() {
    let d = std::env::temp_dir().join(format!("r293-stale-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    std::fs::write(d.join("x.json"), serde_json::json!({"generator_crc32": r293::generator_crc() ^ 1}).to_string()).unwrap();
    let prev = std::env::var("SPIRIVIA_INFER_FIXTURES").ok();
    // Golden::load reads the env var: run it in a child-free way by pointing at the temp dir
    unsafe { std::env::set_var("SPIRIVIA_INFER_FIXTURES", &d) };
    let r = std::panic::catch_unwind(|| Golden::load("x"));
    if let Some(p) = prev { unsafe { std::env::set_var("SPIRIVIA_INFER_FIXTURES", p) }; }
    std::fs::remove_dir_all(&d).unwrap();
    assert!(r.is_err(), "a stale fixture must be refused");
}

#[test]
fn fbank_vs_production() {
    for tag in r293::tags() {
        let g = Golden::load(&tag);
        let wave = g.get("wave");
        let ours = m::fbank_cmn(&wave);
        let refv = g.get("feats");
        assert_eq!(ours.len(), refv.len(), "{tag}: frames");
        let (rel, mx, rms) = r293::err(&ours, &refv);
        eprintln!("{tag}: fbank rel rms {rel:.3e} max abs {mx:.3e} (ref rms {rms:.3})");
        // the host runs f64, torch f32: the difference is torch's own rounding (log of f32 mel energies)
        assert!(mx < 2e-3, "{tag}: fbank max abs {mx}");
    }
}

#[test]
#[ignore]
fn t1_taps() {
    let mut dev = common::open();
    let b = blob();
    let w = Weights::load(&mut dev, &b).unwrap();
    for tag in r293::tags() {
        let g = Golden::load(&tag);
        let nf = g.frames();
        let bucket = Bucket { rows: 1, len: Resnet293::bucket_frames(nf).unwrap() };
        let mut p = m::build(&mut dev, &w, bucket, true).unwrap();
        p.calibrate(&mut dev, m::SLICE_MS).unwrap();
        let feats = g.get("feats");
        let (r, st) = p.run(&mut dev, &[Some(&feats)]).unwrap();
        eprintln!("{tag}: {nf} frames in bucket {}, gpu {:.1} ms, max slice {:.2} ms, {} slices", bucket.len, st.gpu_s * 1e3, st.max_slice_ms(), st.slices_s.len());
        // f16 storage holds every value of the production forward with room to spare (design 4.3)
        let mx_all = g.meta["max_abs_all"].as_f64().unwrap();
        assert!(mx_all < 65504.0 / 8.0, "{tag}: max |x| {mx_all}");
        let mut worst: f64 = 0.0;
        for t in p.taps.clone() {
            let (rv, th, _, _) = g.tap_nhwc(&t.name);
            let dv = p.tap(&mut dev, &t.name, 0, th as u32).unwrap();
            let (ev, _, _, _) = g.tap_nhwc(&format!("emu.{}", t.name));
            let (rel, mx, rms) = r293::err(&dv, &rv);
            let (erel, emx, _) = r293::err(&ev, &rv);
            worst = worst.max(rel / erel);
            eprintln!("  {:<6} dev-ref rel rms {rel:.3e} max {mx:.3e} | plan-ref rel rms {erel:.3e} max {emx:.3e} | ratio rms {:.2} max {:.2} (ref rms {rms:.3e})", t.name, rel / erel, mx / emx);
        }
        let e = r[0].clone().unwrap();
        let prod = g.get("embs_prod");
        let emu = g.get("emu.embs");
        let (rel, _, _) = r293::err(&e.raw, &prod);
        let (erel, _, _) = r293::err(&emu, &prod);
        worst = worst.max(rel / erel);
        let c = r293::cos(&e.norm, &prod);
        eprintln!("  emb dev-ref rel rms {rel:.3e} plan-ref {erel:.3e} ratio {:.2}; cos(norm, prod) {c:.7}, cos(plan, prod) {:.7}; worst ratio {worst:.2}", rel / erel, r293::cos(&emu, &prod));
        assert!(worst <= 1.25, "{tag}: device error {worst:.2}x the precision plan's own (bound 1.25x)");
        p.free(&mut dev);
    }
    w.free(&mut dev);
    common::assert_no_validation_messages(&dev);
}

/// Where the GPU time goes (calibration timestamps per op, grouped by layer and op kind).
#[test]
#[ignore]
fn profile_ops() {
    let mut dev = common::open();
    let b = blob();
    let w = Weights::load(&mut dev, &b).unwrap();
    let tb: u32 = std::env::var("R293_PROFILE_FRAMES").ok().and_then(|s| s.parse().ok()).unwrap_or(800);
    let on = |k: &str| std::env::var(k).map(|s| s != "0").unwrap_or(true);
    let v = m::Variant { implicit: on("R293_IMPLICIT") };
    // R293_EPI8 / R293_TUNED off: the hand tilings of the T8 measure instead of the device's schedule
    let retile = (!on("R293_EPI8") || !on("R293_TUNED")).then(|| r293::variant_retile(on("R293_EPI8"), on("R293_TUNED")));
    let mut p = m::build_with(&mut dev, &w, Bucket { rows: 1, len: tb }, false, v, retile).unwrap();
    p.calibrate(&mut dev, m::SLICE_MS).unwrap();
    eprintln!("{v:?} epi8 {} tuned {}", on("R293_EPI8"), on("R293_TUNED"));
    let meas = p.prog.measured.clone().unwrap();
    let mut g: std::collections::BTreeMap<String, (f64, usize)> = Default::default();
    for (l, t) in p.prog.op_labels().iter().zip(&meas) {
        let layer = l.split('b').next().unwrap_or(l).to_string();
        let kind = l.split('.').skip(1).collect::<Vec<_>>().join(".");
        let kind = kind.split('#').next().unwrap().to_string();
        let e = g.entry(format!("{layer} {kind}")).or_default();
        e.0 += t; e.1 += 1;
    }
    let total: f64 = meas.iter().sum();
    for (k, (t, n)) in &g { eprintln!("{k:<20} {:>8.2} ms  {:>5.1}%  ({n} ops)", t * 1e3, t / total * 100.0); }
    eprintln!("total {:.1} ms over {} ops", total * 1e3, meas.len());
    p.free(&mut dev);
    w.free(&mut dev);
    common::assert_no_validation_messages(&dev);
}

/// The measure for the K1 tile per GEMM shape of the network (8 s window shapes, f16, bias, ReLU,
/// residual where the network has one): every candidate calibrated, then round-robin, best of 5.
#[test]
#[ignore]
fn tile_sweep() {
    use spirivia_infer::ops::{self, GemmKernel};
    use spirivia_infer::plan::{Builder, Kind};
    use spirivia_infer::vk::*;
    let mut dev = common::open();
    // (M, N, K, residual)
    let shapes: Vec<(u32, u32, u32, bool)> = vec![
        (64000, 32, 9, false), (64000, 32, 128, false), (64000, 32, 288, false), (64000, 128, 32, true),
        (64000, 64, 128, false), (16000, 64, 256, false), (16000, 64, 576, false), (16000, 256, 64, true),
        (16000, 128, 256, false), (4000, 128, 512, false), (4000, 128, 1152, false), (4000, 512, 128, true),
        (4000, 256, 512, false), (1000, 256, 1024, false), (1000, 256, 2304, false), (1000, 1024, 256, true),
    ];
    let cands: Vec<(u32, u32, u32, u32, u32)> = vec![
        (2, 2, 2, 2, 2), (2, 2, 2, 2, 4), (2, 2, 4, 1, 2), (2, 1, 4, 2, 2), (4, 2, 2, 1, 2), (2, 2, 4, 2, 2),
        (1, 2, 4, 1, 2), (2, 1, 2, 2, 2), (4, 1, 2, 2, 2), (2, 4, 2, 1, 2), (1, 1, 4, 2, 2), (4, 2, 2, 2, 1),
    ];
    for (mm, n, k, res) in shapes {
        let mut progs = Vec::new();
        for &(wm, wn, sgm, sgn, ks) in &cands {
            if wn * sgn * 16 > n.max(32) { continue; }
            let s = GemmWmmaBlkSpec { WG_X: 32 * sgm * sgn, SG: 32, WM: wm, WN: wn, SGM: sgm, SGN: sgn, ACT: 3, HAS_BIAS: true, HAS_RES: res, RES_FIRST: true, OUT_F32: false, RES_F32: false, KSTEPS: ks, A_SPLIT: false, B_SPLIT: false, DIRECT_C: false, EPI8: true, A_CONV: false };
            if ops::forced::blk_shared_bytes(&s) > ops::SHARED_MAX { continue; }
            let mut b = Builder::new().aligned_for(&dev);
            let a = b.tensor("a", Kind::Weight, (mm * k * 2) as u64);
            let w = b.tensor("w", Kind::Weight, (n * k * 2) as u64);
            let bi = b.tensor("bias", Kind::Weight, n as u64 * 4);
            let r = res.then(|| b.tensor("r", Kind::Weight, (mm * n * 2) as u64));
            let c = b.tensor("c", Kind::Output, (mm * n * 2) as u64);
            let p = GemmFmaPush { M: mm, N: n, K: k, lda: k, ldb: k, ldc: n, ldr: n, alpha: 1.0, ..Default::default() };
            if ops::forced::gemm(&mut b, "g", GemmKernel::WmmaBlk(s), p, 1, a, w, c, Some(bi), r).is_err() { continue; }
            let mut pr = b.finish(&mut dev).unwrap();
            pr.write(&mut dev, a, 0, &vec![0x3c; (mm * k * 2) as usize]).unwrap();
            pr.write(&mut dev, w, 0, &vec![0x2c; (n * k * 2) as usize]).unwrap();
            pr.write(&mut dev, bi, 0, &vec![0; n as usize * 4]).unwrap();
            if let Some(r) = r { pr.write(&mut dev, r, 0, &vec![0; (mm * n * 2) as usize]).unwrap(); }
            pr.calibrate(&mut dev, m::SLICE_MS).unwrap();
            progs.push(((wm, wn, sgm, sgn, ks), pr, f64::MAX));
        }
        for _ in 0..5 { for p in progs.iter_mut() { let t = p.1.run(&mut dev).unwrap().gpu_s; p.2 = p.2.min(t); } }
        progs.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap());
        let fl = 2.0 * mm as f64 * n as f64 * k as f64;
        let line: Vec<String> = progs.iter().take(4).map(|(c, _, t)| format!("{c:?} {:.3} ms {:.0} GF/s", t * 1e3, fl / t / 1e9)).collect();
        eprintln!("M{mm} N{n} K{k} res{}: {}", res as u8, line.join(" | "));
        for (_, p, _) in progs { p.free(&mut dev); }
    }
    common::assert_no_validation_messages(&dev);
}

/// T0 for the program's library variants: K1 EPI8 and A_CONV (implicit GEMM) give the same bits as the
/// scalar epilogue and K7 im2col + K1, on every tap and the embedding; the tuned tiles change only the
/// tiling (the k order of every sum is the same), checked the same way.
#[test]
#[ignore]
fn variants_bit_equal() {
    let mut dev = common::open();
    let b = blob();
    let w = Weights::load(&mut dev, &b).unwrap();
    let g = Golden::load(&r293::tags()[0]);
    let feats = g.get("feats");
    let bucket = Bucket { rows: 1, len: Resnet293::bucket_frames(g.frames()).unwrap() };
    let mut outs = Vec::new();
    // (epi8, tuned) hand tilings, then the device's schedule
    let plain = |epi8, tuned| (m::Variant::default(), Some((epi8, tuned)));
    for (v, tiling) in [plain(false, false), plain(true, false), plain(true, true), (m::Variant::default(), None)] {
        let mut p = m::build_with(&mut dev, &w, bucket, true, v, tiling.map(|(e, t)| r293::variant_retile(e, t))).unwrap();
        let v = format!("{v:?} {tiling:?}");
        p.calibrate(&mut dev, m::SLICE_MS).unwrap();
        let (r, _) = p.run(&mut dev, &[Some(&feats)]).unwrap();
        let taps: Vec<Vec<f32>> = p.taps.clone().iter().map(|t| p.tap(&mut dev, &t.name, 0, t.h).unwrap()).collect();
        outs.push((v, r[0].clone().unwrap(), taps));
        p.free(&mut dev);
    }
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    for (v, e, taps) in &outs[1..] {
        assert_eq!(bits(&e.raw), bits(&outs[0].1.raw), "{v:?}: embedding bits differ");
        for (a, b) in taps.iter().zip(&outs[0].2) { assert_eq!(bits(a), bits(b), "{v:?}: tap bits differ"); }
        eprintln!("{v:?}: bit-equal to the plain program");
    }
    w.free(&mut dev);
    common::assert_no_validation_messages(&dev);
}

fn bits(v: &[f32]) -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() }

/// Windows of several lengths cut from a golden's samples (deterministic), as fbank features.
fn windows() -> Vec<Vec<f32>> {
    let g = Golden::load(r293::tags().last().unwrap());
    let wave = g.get("wave");
    // samples: 0.3 s, 1.0 s, 1.37 s, 1.98 s (bucket 200's last frame count), 3.9 s
    [(0usize, 4800usize), (16000, 32000), (40000, 61920), (64000, 95840), (2000, 64400)].iter().map(|&(a, b)| m::fbank_cmn(&wave[a..b])).collect()
}

/// T4: a window's embedding in any slot of a batch, beside any neighbours (silence, clipped noise, a
/// short window, an empty slot) and in any bucket that holds it, is bit-equal to the window alone in
/// its own smallest bucket. Mutation control: two slots' lengths written swapped must change exactly
/// those slots.
#[test]
#[ignore]
fn t4_alone_eq_beside() {
    let mut dev = common::open();
    let b = blob();
    let w = Weights::load(&mut dev, &b).unwrap();
    let mut eng = Resnet293::new(Weights::load(&mut dev, &b).unwrap(), m::SLICE_MS);
    let wins = windows();
    let alone: Vec<Vec<u32>> = wins.iter().map(|f| bits(&eng.embed_feats(&mut dev, std::slice::from_ref(f), 1).unwrap()[0].clone().unwrap().raw)).collect();
    let silence = m::fbank_cmn(&vec![0f32; 16000]);
    let mut rng = common::Rng(7);
    let noise = m::fbank_cmn(&(0..24000).map(|_| (rng.sym(1.0) as f32).clamp(-0.5, 0.5)).collect::<Vec<f32>>());
    let short = wins[0].clone();
    let mut placements = 0;
    for bucket in [Bucket { rows: 4, len: 200 }, Bucket { rows: 2, len: 400 }, Bucket { rows: 1, len: 800 }, Bucket { rows: 2, len: 296 }] {
        let mut p = m::build(&mut dev, &w, bucket, false).unwrap();
        p.calibrate(&mut dev, m::SLICE_MS).unwrap();
        let fits: Vec<usize> = (0..wins.len()).filter(|&i| wins[i].len() / 80 <= bucket.len as usize).collect();
        let neigh: Vec<Option<&[f32]>> = vec![Some(&silence), Some(&noise), Some(&short), None];
        for &i in &fits {
            for slot in 0..bucket.rows as usize {
                for (ni, nb) in neigh.iter().enumerate() {
                    if nb.is_some_and(|n| n.len() / 80 > bucket.len as usize) { continue; }
                    let mut slots: Vec<Option<&[f32]>> = (0..bucket.rows as usize).map(|_| *nb).collect();
                    slots[slot] = Some(&wins[i]);
                    let (r, st) = p.run(&mut dev, &slots).unwrap();
                    assert!(st.max_slice_ms() <= spirivia_infer::plan::HARD_SLICE_MS);
                    assert_eq!(bits(&r[slot].clone().unwrap().raw), alone[i], "window {i} in {bucket:?} slot {slot} beside neighbour {ni}");
                    placements += 1;
                }
            }
        }
        if bucket.rows >= 3 {
            // mutation control: windows of different lengths in every slot, lengths of slots 0 and 2 swapped
            let pick: Vec<usize> = fits.iter().copied().take(bucket.rows as usize).collect();
            if pick.len() == bucket.rows as usize {
                let slots: Vec<Option<&[f32]>> = pick.iter().map(|&i| Some(wins[i].as_slice())).collect();
                let (ok, _) = p.run(&mut dev, &slots).unwrap();
                let (mu, _) = p.run_mut(&mut dev, &slots, Some((0, 2))).unwrap();
                let diff: Vec<usize> = (0..slots.len()).filter(|&k| bits(&ok[k].clone().unwrap().raw) != bits(&mu[k].clone().unwrap().raw)).collect();
                eprintln!("{bucket:?}: slot-swap mutation changes slots {diff:?}");
                assert_eq!(diff, vec![0, 2], "the mutation control must move exactly the swapped slots");
                for (k, &i) in pick.iter().enumerate() { assert_eq!(bits(&ok[k].clone().unwrap().raw), alone[i]); }
            }
        }
        p.free(&mut dev);
    }
    eprintln!("{placements} placements bit-equal to alone");
    // the engine's own batching (schedule over mixed lengths, batch 4) equals one-by-one
    let all: Vec<Vec<f32>> = wins.iter().chain(wins.iter().rev()).cloned().collect();
    let batched = eng.embed_feats(&mut dev, &all, 4).unwrap();
    for (k, e) in batched.iter().enumerate() { assert_eq!(bits(&e.clone().unwrap().raw), alone[if k < wins.len() { k } else { 2 * wins.len() - 1 - k }]); }
    eprintln!("engine batch-4 schedule over {} windows bit-equal to alone", all.len());
    eng.free(&mut dev);
    w.free(&mut dev);
    common::assert_no_validation_messages(&dev);
}

/// T5: rerun == straight; a run cut after some windows and finished by a fresh device + engine (the
/// worker restarted, pipelines from the binary cache) == straight; Backend equal across the restart.
#[test]
#[ignore]
fn t5_resume_rerun() {
    let cache = std::env::temp_dir().join(format!("r293-t5-cache-{}", std::process::id()));
    std::fs::create_dir_all(&cache).unwrap();
    let wins = windows();
    let b = blob();
    let (straight, backend1, rerun) = {
        let mut dev = common::open_cached(&cache);
        let mut eng = Resnet293::new(Weights::load(&mut dev, &b).unwrap(), m::SLICE_MS);
        let s = eng.embed_feats(&mut dev, &wins, 4).unwrap();
        let r = eng.embed_feats(&mut dev, &wins, 4).unwrap();
        let bk = eng.backend(&dev);
        eng.free(&mut dev);
        common::assert_no_validation_messages(&dev);
        (s, bk, r)
    };
    assert_eq!(straight, rerun, "rerun differs");
    let mut resumed = Vec::new();
    let backend2 = {
        let mut dev = common::open_cached(&cache);
        let mut eng = Resnet293::new(Weights::load(&mut dev, &b).unwrap(), m::SLICE_MS);
        resumed.extend(eng.embed_feats(&mut dev, &wins[..2], 4).unwrap());
        eng.free(&mut dev);
        drop(dev);
        let mut dev = common::open_cached(&cache);
        let mut eng = Resnet293::new(Weights::load(&mut dev, &b).unwrap(), m::SLICE_MS);
        resumed.extend(eng.embed_feats(&mut dev, &wins[2..], 4).unwrap());
        // the same programs as the straight run, so the same pipelines
        eng.embed_feats(&mut dev, &wins, 4).unwrap();
        let bk = eng.backend(&dev);
        eng.free(&mut dev);
        common::assert_no_validation_messages(&dev);
        bk
    };
    assert_eq!(resumed.len(), straight.len());
    for (a, b) in resumed.iter().zip(&straight) { assert_eq!(bits(&a.clone().unwrap().raw), bits(&b.clone().unwrap().raw), "resumed differs"); }
    assert_eq!(backend1, backend2, "Backend changed across the restart");
    eprintln!("rerun == straight, kill + restart == straight ({} windows), Backend {}", wins.len(), backend1.stamp());
    std::fs::remove_dir_all(&cache).unwrap();
}
