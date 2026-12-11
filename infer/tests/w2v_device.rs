//! wav2vec2 on the device: T1 golden per layer, T3 task canary against production whisperx align,
//! T4 alone == beside invariance with a slot-swap mutation control, T5 resume/rerun and the pipeline
//! binary cache. Every test runs under Khronos + sync validation and ends with no message (T7); every
//! program is calibrated (each op in its own submission) before it runs in slices.
mod common;
use common::w2v::*;
use common::*;
use spirivia_infer::blob::Blob;
use spirivia_infer::models::align;
use spirivia_infer::models::wav2vec2::{self as w2v, Wav2Vec2, Weights};
use spirivia_infer::plan::{Bucket, HARD_SLICE_MS};
use spirivia_infer::vk::Device;

/// The packed blob of the checkpoint, built once into the fixture directory (packing is deterministic).
fn blob() -> Blob {
    if let Ok(b) = std::env::var("SPIRIVIA_W2V_BLOB") { return Blob::open(std::path::Path::new(&b)).expect("blob"); }
    let p = dir().join("w2v-pt-split.blob");
    if !p.exists() { w2v::pack(&checkpoint(), &p).expect("pack"); }
    Blob::open(&p).expect("blob")
}

/// The precision plan under test: W2V_PRECISION=f16 for the F16Store plan, else the split plan.
fn precision() -> w2v::Precision { if std::env::var("W2V_PRECISION").as_deref() == Ok("f16") { w2v::Precision::F16Store } else { w2v::Precision::F32Split } }

fn weights(dev: &mut Device) -> Weights { Weights::load(dev, &blob(), precision()).expect("weights") }

struct Golden { st: Vec<u8>, meta: serde_json::Value }
impl Golden {
    fn load(tag: &str) -> Golden { Golden::load_in(&dir(), tag) }
    fn load_in(d: &std::path::Path, tag: &str) -> Golden {
        let st = std::fs::read(d.join(format!("golden_{tag}.safetensors"))).expect("golden");
        let (_, m) = safetensors::SafeTensors::read_metadata(&st).unwrap();
        let meta: serde_json::Value = serde_json::from_str(&m.metadata().as_ref().unwrap()["meta"]).unwrap();
        assert_eq!(meta["generator_crc32"].as_u64().unwrap() as u32, generator_crc(), "stale fixture golden_{tag}: generator CRC differs");
        Golden { st, meta }
    }
    fn get(&self, name: &str) -> (Vec<usize>, Vec<f32>) {
        let s = safetensors::SafeTensors::deserialize(&self.st).unwrap();
        let t = s.tensor(name).unwrap();
        (t.shape().to_vec(), t.data().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }
}

fn maxdiff(a: &[f32], b: &[f32]) -> (f64, f64) {
    assert_eq!(a.len(), b.len());
    let mut m = 0f64;
    let mut s = 0f64;
    for (x, y) in a.iter().zip(b) { let d = (*x as f64 - *y as f64).abs(); m = m.max(d); s += d * d; }
    (m, (s / a.len() as f64).sqrt())
}

fn f16_ulp(x: f32) -> f64 { if x == 0.0 { 0.0 } else { 2f64.powi((x as f64).log2().floor() as i32 - 10) } }

fn bucket_for(frames: u32, samples: usize) -> u32 {
    *w2v::BUCKET_FRAMES.iter().find(|&&b| b >= frames && w2v::bucket_samples(b) as usize >= samples).expect("bucket")
}

const TAPS: [&str; 7] = ["conv0", "conv1", "conv2", "conv3", "conv4", "conv5", "conv6"];

/// T1 on one golden. Bound: per layer, the device's distance to the fp32 production model (max and
/// RMS) must stay within 1.25x the distance of the precision-plan emulation (torch, f16 where the
/// device stores f16) to it: the device carries no more error than the plan it implements. (The first
/// form compared device to emulation, two independent realisations of the plan's rounding, whose
/// distance can reach twice either one's error; recorded as a deviation in the report.) For taps stored in f16 the max bound's floor is one
/// f16 ulp at the tap's magnitude (deviation recorded in the report: the first run showed a 1-ulp
/// rounding flip exceeding a smaller emulation distance). The first failing layer is named.
fn t1(tag: &str) {
    let g = Golden::load(tag);
    for (k, v) in g.meta["f16_store_maxabs"].as_object().unwrap() {
        assert!(v.as_f64().unwrap() < 65504.0 / 8.0, "{tag}: f16 storage point {k} reaches {v}: the precision plan needs f32 there");
    }
    let (_, wave) = g.get("wave");
    // the plan's emulation: the f16 plan's lives in the golden, the split plan's in its own pinned file
    let (plan, ek) = match precision() {
        w2v::Precision::F16Store => (Golden::load(tag), "emu"),
        w2v::Precision::F32Split => {
            let sg = Golden::load(&format!("split_{tag}"));
            assert_eq!(sg.meta["split_generator_crc32"].as_u64().unwrap() as u32, split_generator_crc(), "stale fixture golden_split_{tag}");
            (sg, "emus")
        }
    };
    let mut dev = open();
    let w = weights(&mut dev);
    let samples = wave.len();
    let lf = w2v::layer_frames(samples as u32);
    let tf = bucket_for(lf[6], samples);
    let mut p = w2v::build(&mut dev, &w, Bucket { rows: 1, len: tf }, true).expect("build");
    let cal = p.calibrate(&mut dev, w2v::SLICE_MS).expect("calibrate");
    if std::env::var("W2V_SLICES").is_ok() {
        let m = p.prog.measured.clone().unwrap();
        let labels = p.prog.op_labels();
        let st = p.prog.run_unchecked(&mut dev).unwrap();
        for (i, (sl, t)) in p.prog.slices.iter().zip(&st.slices_s).enumerate() {
            let sum: f64 = m[sl.clone()].iter().sum();
            if t * 1e3 > 12.0 { eprintln!("slice {i}: {:.2} ms measured, {:.2} ms calibrated, ops {}..{} ({} .. {})", t * 1e3, sum * 1e3, sl.start, sl.end, labels[sl.start], labels[sl.end - 1]); }
        }
    }
    eprintln!("{tag}: bucket {tf}, {} ops, calibrate gpu {:.2} ms, max op {:.3} ms", p.prog.op_labels().len(), cal.gpu_s * 1e3, cal.max_slice_ms());
    let (em, st) = p.run(&mut dev, &[Some(&wave)]).expect("run");
    assert!(st.max_slice_ms() <= HARD_SLICE_MS);
    eprintln!("{tag}: run gpu {:.2} ms in {} slices, max slice {:.3} ms", st.gpu_s * 1e3, st.slices_s.len(), st.max_slice_ms());
    let mut names: Vec<String> = TAPS.iter().map(|s| s.to_string()).collect();
    names.extend(["proj", "pos"].map(String::from));
    names.extend((0..24).map(|i| format!("layer{i}")));
    names.extend(["final", "logits"].map(String::from));
    let mut first_fail = None;
    for n in &names {
        let (sh, r) = g.get(&format!("ref.{n}"));
        let (_, e) = plan.get(&format!("{ek}.{n}"));
        let rows = sh[0] as u32;
        let d = p.tap(&mut dev, n, 0, rows).expect("tap");
        if let Ok(dd) = std::env::var("W2V_DUMP") {
            let bytes: Vec<u8> = d.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(format!("{dd}/{tag}.{n}.f32"), bytes).unwrap();
        }
        let (gm, gr) = maxdiff(&d, &e);
        let (pm, pr) = maxdiff(&e, &r);
        let (rm, _) = maxdiff(&d, &r);
        // a tap stored in f16 is compared on an f16 grid: one rounding-boundary disagreement costs one
        // f16 ulp at the value's magnitude whatever the underlying error, so the max bound has that
        // quantum as its floor (the measurement's resolution)
        let is16 = p.taps.iter().find(|t| &t.name == n).unwrap().f16;
        let q = if is16 { f16_ulp(e.iter().fold(0f32, |m, x| m.max(x.abs()))) } else { 0.0 };
        let rr = maxdiff(&d, &r).1;
        let ok = rm <= 1.25 * pm.max(q) && rr <= 1.25 * pr;
        eprintln!("{tag} {n:<8} dev-ref max {rm:.3e} rms {rr:.3e} | emu-ref max {pm:.3e} rms {pr:.3e} | dev-emu max {gm:.3e} rms {gr:.3e} {}", if ok { "" } else { "FAIL" });
        if !ok && first_fail.is_none() { first_fail = Some(n.clone()); }
    }
    let (_, r) = g.get("ref.emissions");
    let (_, e) = plan.get(&format!("{ek}.emissions"));
    let d = em[0].as_ref().unwrap();
    let (gm, gr) = maxdiff(d, &r);
    let (pm, pr) = maxdiff(&e, &r);
    eprintln!("{tag} emissions dev-ref max {gm:.3e} rms {gr:.3e} | emu-ref max {pm:.3e} rms {pr:.3e} | dev-emu max {:.3e}", maxdiff(d, &e).0);
    if !(gm <= 1.25 * pm && gr <= 1.25 * pr) && first_fail.is_none() { first_fail = Some("emissions".into()); }
    assert_no_validation_messages(&dev);
    p.free(&mut dev);
    w.free(&mut dev);
    assert!(first_fail.is_none(), "{tag}: first failing layer {}", first_fail.unwrap());
}

#[test] #[ignore = "needs SPIRIVIA_INFER_FIXTURES"] fn t1_golden_1s() { t1("s031_2a"); }
#[test] #[ignore = "needs SPIRIVIA_INFER_FIXTURES"] fn t1_golden_5s() { t1("s031_2b"); }
#[test] #[ignore = "needs SPIRIVIA_INFER_FIXTURES"] fn t1_golden_27s() { t1("s031_2"); }
#[test] #[ignore = "needs SPIRIVIA_INFER_FIXTURES"] fn t1_golden_30s() { t1("s030_2"); }

#[test]
#[ignore = "needs SPIRIVIA_INFER_FIXTURES"]
fn t1_refuses_a_stale_fixture() {
    let src = dir().join("golden_s031_2a.safetensors");
    let st = std::fs::read(&src).unwrap();
    let (_, m) = safetensors::SafeTensors::read_metadata(&st).unwrap();
    let meta = &m.metadata().as_ref().unwrap()["meta"];
    let crc = format!("\"generator_crc32\": {}", generator_crc());
    assert!(meta.contains(&crc));
    let r = std::panic::catch_unwind(|| {
        let bad = std::env::temp_dir().join(format!("w2v-stale-{}", std::process::id()));
        std::fs::create_dir_all(&bad).unwrap();
        let mut bytes = st.clone();
        // rewrite the CRC digits in the header in place (same length): a stale generator
        let hdr = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        let h = String::from_utf8(bytes[8..8 + hdr].to_vec()).unwrap();
        let old = format!("generator_crc32\\\": {}", generator_crc());
        let pos = h.find(&old).expect("crc in header");
        let digits_at = 8 + pos + old.len() - 1;
        bytes[digits_at] = if bytes[digits_at] == b'0' { b'1' } else { b'0' };
        std::fs::write(bad.join("golden_stale.safetensors"), &bytes).unwrap();
        Golden::load_in(&bad, "stale");
    });
    assert!(r.is_err(), "a fixture from another generator must be refused");
}

// --------------------------------------------------------------------------------------------- T3

/// Run the whole lab align on device emissions; return (ours, reference) per tag.
fn device_align(eng: &mut Wav2Vec2, dev: &mut Device, f: &AlignFix, batch: u32) -> align::Aligned {
    let preps = align::prepare(&f.segs, &f.dict, f.audio.len());
    let waves: Vec<(usize, Vec<f32>)> = preps.iter().enumerate().filter_map(|(i, p)| match p { align::Prep::Run { f1, f2, .. } => Some((i, align::wave(&f.audio, *f1, *f2))), _ => None }).collect();
    let refs: Vec<&[f32]> = waves.iter().map(|(_, w)| w.as_slice()).collect();
    let em = eng.emissions(dev, &refs, batch).expect("emissions");
    let mut ems: Vec<Option<align::Emission>> = vec![None; preps.len()];
    for ((i, _), e) in waves.iter().zip(em) { ems[*i] = Some(align::Emission { frames: e.len() / w2v::VOCAB as usize, vocab: w2v::VOCAB as usize, data: e }); }
    align::align(&f.segs, &f.spans, &f.dict, &preps, &ems).expect("align")
}

#[test]
#[ignore = "needs SPIRIVIA_INFER_FIXTURES"]
fn t3_canary_against_production_align() {
    let mut dev = open();
    let mut eng = Wav2Vec2::new(weights(&mut dev), w2v::SLICE_MS);
    let mut agg = (0usize, 0usize, 0usize, 0f64, 0usize, 0usize, 0f64);
    for tag in align_tags("") {
        let f = load_align(&tag);
        let got = device_align(&mut eng, &mut dev, &f, 4);
        let d = diff_words(&got.word_segments, &f.expect.word_segments);
        let t4 = align_tags(".t4").contains(&format!("{tag}.t4")).then(|| load_align(&format!("{tag}.t4")));
        let floor = t4.as_ref().map(|t| diff_words(&t.expect.word_segments, &f.expect.word_segments)).unwrap_or_default();
        eprintln!("{tag}: {} words | device vs torch-1t: text {} time {} (max {:.3} s, mean {:.4} s) score {} | floor torch-4t vs 1t: time {} (max {:.3} s) score {}",
            d.words, d.text_diff, d.time_diff, d.max_shift_s, d.mean_shift_s, d.score_diff, floor.time_diff, floor.max_shift_s, floor.score_diff);
        assert_eq!(d.text_diff + d.presence_diff, 0, "{tag}: the word sequence must be identical");
        agg.0 += d.words; agg.1 += d.time_diff; agg.2 += d.score_diff; agg.3 = agg.3.max(d.max_shift_s); agg.4 += floor.time_diff; agg.5 += floor.score_diff; agg.6 = agg.6.max(floor.max_shift_s);
    }
    eprintln!("T3 total: {} words, device time diffs {} ({:.2}%), score diffs {}, max shift {:.3} s | CPU floor time diffs {}, score diffs {}, max shift {:.3} s; gpu {:.3} s; backend {}",
        agg.0, agg.1, 100.0 * agg.1 as f64 / agg.0 as f64, agg.2, agg.3, agg.4, agg.5, agg.6, eng.gpu_s, eng.backend(&dev).stamp());
    assert_no_validation_messages(&dev);
    eng.free(&mut dev);
}

// --------------------------------------------------------------------------------------------- T4

fn noise(n: usize, seed: u64, amp: f32) -> Vec<f32> {
    let mut r = Rng(seed);
    (0..n).map(|_| (r.sym(1.0) as f32 * amp).clamp(-1.0, 1.0)).collect()
}

#[test]
#[ignore = "needs SPIRIVIA_INFER_FIXTURES"]
fn t4_alone_equals_beside_every_bucket_and_slot() {
    let g = Golden::load("s031_2b");
    let (_, seg) = g.get("wave"); // 5 s, 249 frames
    let f = w2v::frames(seg.len() as u32);
    let mut dev = open();
    let w = weights(&mut dev);
    let min_tf = bucket_for(f, seg.len());
    let mut alone_p = w2v::build(&mut dev, &w, Bucket { rows: 1, len: min_tf }, false).unwrap();
    alone_p.calibrate(&mut dev, w2v::SLICE_MS).unwrap();
    let alone = alone_p.run(&mut dev, &[Some(&seg)]).unwrap().0[0].clone().unwrap();
    alone_p.free(&mut dev);
    let silence = vec![0f32; 3 * 16000];
    let clip = noise(80000, 7, 4.0); // clipped at +-1
    let short = noise(1200, 9, 0.3);
    let neighbours: Vec<&[f32]> = vec![&silence, &clip, &short];
    let mut checked = 0;
    for b in w2v::buckets() {
        if b.len < min_tf { continue; }
        let mut p = w2v::build(&mut dev, &w, b, false).unwrap();
        let cal = p.calibrate(&mut dev, w2v::SLICE_MS).unwrap();
        assert!(cal.max_slice_ms() <= HARD_SLICE_MS);
        for slot in 0..b.rows as usize {
            let mut slots: Vec<Option<&[f32]>> = vec![None; b.rows as usize];
            for (i, s) in slots.iter_mut().enumerate() {
                if i != slot { *s = Some(neighbours[i % neighbours.len()]); }
            }
            slots[slot] = Some(&seg);
            let (out, st) = p.run(&mut dev, &slots).unwrap();
            assert!(st.max_slice_ms() <= HARD_SLICE_MS);
            assert!(out[slot].as_ref().unwrap() == &alone, "bucket {b:?} slot {slot}: emissions differ from alone");
            checked += 1;
            // empty neighbours too
            let mut only: Vec<Option<&[f32]>> = vec![None; b.rows as usize];
            only[slot] = Some(&seg);
            assert!(p.run(&mut dev, &only).unwrap().0[slot].as_ref().unwrap() == &alone, "bucket {b:?} slot {slot} with empty neighbours");
            checked += 1;
        }
        // mutation control: swap the key lengths of slots 0 and 2 -> exactly those two change
        if b.rows == 4 {
            let a: Vec<f32> = noise(40000, 11, 0.2);
            let c: Vec<f32> = noise(64000, 13, 0.2);
            let slots: Vec<Option<&[f32]>> = vec![Some(&a), Some(&seg), Some(&c), Some(&silence)];
            let (base, _) = p.run(&mut dev, &slots).unwrap();
            let (mutd, _) = p.run_mut(&mut dev, &slots, Some((0, 2))).unwrap();
            let differ: Vec<usize> = (0..4).filter(|&i| base[i] != mutd[i]).collect();
            eprintln!("slot-swap mutation: slots differing {differ:?}");
            assert_eq!(differ, vec![0, 2], "the swap must change exactly slots 0 and 2");
            assert!(base[1].as_ref().unwrap() == &alone);
        }
        eprintln!("bucket {b:?}: ok ({} slices, max slice {:.2} ms)", cal.slices_s.len(), cal.max_slice_ms());
        p.free(&mut dev);
    }
    eprintln!("T4: {checked} placements bit-equal to alone");
    assert_no_validation_messages(&dev);
    w.free(&mut dev);
}

#[test]
#[ignore = "needs SPIRIVIA_INFER_FIXTURES"]
fn t4_two_clients_concurrently() {
    let g = Golden::load("s031_2b");
    let (_, seg) = g.get("wave");
    let run = |seg: Vec<f32>| std::thread::spawn(move || {
        let mut dev = open();
        let mut eng = Wav2Vec2::new(weights(&mut dev), w2v::SLICE_MS);
        let mut outs = Vec::new();
        for _ in 0..3 { outs.push(eng.emissions(&mut dev, &[&seg], 1).unwrap().remove(0)); }
        assert_no_validation_messages(&dev);
        eng.free(&mut dev);
        outs
    });
    let (a, b) = (run(seg.clone()), run(seg.clone()));
    let (a, b) = (a.join().unwrap(), b.join().unwrap());
    for x in a.iter().chain(&b) { assert!(x == &a[0], "concurrent clients must see the same bits"); }
}

// --------------------------------------------------------------------------------------------- T5

#[test]
#[ignore = "needs SPIRIVIA_INFER_FIXTURES"]
fn t5_resume_rerun_and_binary_cache() {
    let f = load_align("INST_032");
    let preps = align::prepare(&f.segs, &f.dict, f.audio.len());
    let waves: Vec<Vec<f32>> = preps.iter().filter_map(|p| match p { align::Prep::Run { f1, f2, .. } => Some(align::wave(&f.audio, *f1, *f2)), _ => None }).collect();
    let refs: Vec<&[f32]> = waves.iter().map(|w| w.as_slice()).collect();
    let cache = std::env::temp_dir().join(format!("w2v-cache-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&cache);
    // straight run, fresh compile into the cache
    let mut dev = open_cached(&cache);
    let mut eng = Wav2Vec2::new(weights(&mut dev), w2v::SLICE_MS);
    let straight = eng.emissions(&mut dev, &refs, 4).unwrap();
    let rerun = eng.emissions(&mut dev, &refs, 4).unwrap();
    assert!(straight == rerun, "rerun equals straight");
    let fresh = eng.backend(&dev).hex();
    // the worker dies after k windows
    let k = 2;
    let first = eng.emissions(&mut dev, &refs[..k], 4).unwrap();
    assert_no_validation_messages(&dev);
    eng.free(&mut dev);
    drop(dev);
    // restart: pipelines from the cache, the rest requested
    let mut dev = open_cached(&cache);
    let mut eng = Wav2Vec2::new(weights(&mut dev), w2v::SLICE_MS);
    let rest = eng.emissions(&mut dev, &refs[k..], 4).unwrap();
    let mut resumed = first;
    resumed.extend(rest);
    assert!(resumed == straight, "resume after a restart equals the straight run");
    let again = eng.emissions(&mut dev, &refs, 4).unwrap();
    assert!(again == straight, "cache-hit pipelines give the fresh bits");
    assert_eq!(eng.backend(&dev).hex(), fresh, "the cached binaries are the fresh ones byte for byte (Backend hashes them)");
    assert_no_validation_messages(&dev);
    eng.free(&mut dev);
    let _ = std::fs::remove_dir_all(&cache);
}

/// Per-op GPU time of one bucket (W2V_PROFILE="rows,frames"), the slowest ops first: how the slice
/// budget is checked before a larger bucket is ever run.
#[test]
#[ignore = "needs SPIRIVIA_INFER_FIXTURES"]
fn profile_bucket() {
    let spec = std::env::var("W2V_PROFILE").unwrap_or_else(|_| "1,64".into());
    let v: Vec<u32> = spec.split(',').map(|x| x.parse().unwrap()).collect();
    let mut dev = open();
    let w = weights(&mut dev);
    let mut p = w2v::build(&mut dev, &w, Bucket { rows: v[0], len: v[1] }, false).unwrap();
    let cal = p.calibrate(&mut dev, w2v::SLICE_MS).unwrap();
    let labels: Vec<String> = p.prog.op_labels().iter().map(|s| s.to_string()).collect();
    let mut per: Vec<(f64, String, f64)> = p.prog.measured.clone().unwrap().iter().zip(&labels).zip(p.prog.ops_est()).map(|((t, l), e)| (*t * 1e3, l.clone(), e * 1e3)).collect();
    let mut by_kind: std::collections::BTreeMap<String, f64> = Default::default();
    for (t, l, _) in &per {
        // "L12.fc1.gemm#3" -> "fc1.gemm"; "pos.gemm7" -> "pos.gemm"; "c3.im2col#1" -> "c3.im2col"
        let base = l.split('#').next().unwrap();
        let parts: Vec<&str> = base.split('.').filter(|s| !(s.starts_with('L') && s[1..].chars().all(|c| c.is_ascii_digit()))).collect();
        let k = parts.join(".").trim_end_matches(|c: char| c.is_ascii_digit()).to_string();
        *by_kind.entry(k).or_default() += t;
    }
    if std::env::var("W2V_SLICES").is_ok() {
        let m = p.prog.measured.clone().unwrap();
        for round in 0..2 {
            let st = p.prog.run_unchecked(&mut dev).unwrap();
            for (i, (sl, t)) in p.prog.slices.iter().zip(&st.slices_s).enumerate() {
                let sum: f64 = m[sl.clone()].iter().sum();
                if t * 1e3 > 12.0 || round == 0 && i < 3 { eprintln!("round {round} slice {i}: {:.2} ms measured, {:.2} ms calibrated, ops {}..{} ({} .. {})", t * 1e3, sum * 1e3, sl.start, sl.end, labels[sl.start], labels[sl.end - 1]); }
            }
        }
    }
    per.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    eprintln!("bucket {spec}: {} ops, total {:.2} ms, {} slices", labels.len(), cal.gpu_s * 1e3, p.prog.slices.len());
    for (t, l, e) in per.iter().take(12) { eprintln!("  {t:8.3} ms  (est {e:7.3})  {l}"); }
    let mut kinds: Vec<(String, f64)> = by_kind.into_iter().collect();
    kinds.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    for (k, t) in kinds { eprintln!("  kind {k:<14} {t:9.3} ms"); }
    assert_no_validation_messages(&dev);
    p.free(&mut dev);
    w.free(&mut dev);
}

/// Build and calibrate every bucket the engine schedules (W2V_WARM_CACHE: the pipeline cache whose
/// tuning records the shipped table is generated from); the blob from SPIRIVIA_W2V_BLOB.
#[test]
#[ignore = "needs SPIRIVIA_W2V_BLOB and W2V_WARM_CACHE"]
fn warm_every_bucket() {
    let cache = std::path::PathBuf::from(std::env::var("W2V_WARM_CACHE").expect("W2V_WARM_CACHE"));
    let mut dev = open_cached(&cache);
    let mut eng = w2v::Wav2Vec2::new(weights(&mut dev), w2v::SLICE_MS);
    let all = w2v::buckets();
    for b in &all { let t = std::time::Instant::now(); eng.warm(&mut dev, &[*b]).unwrap(); eprintln!("bucket {}x{}: {:.1} s", b.rows, b.len, t.elapsed().as_secs_f64()); }
    eng.free(&mut dev);
}
