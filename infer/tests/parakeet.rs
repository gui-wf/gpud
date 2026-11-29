//! Parakeet-TDT-0.6b-v3 on the device (T1, T2, T3, T4, T5), under the Khronos validation layer with
//! synchronization validation (T7). Fixtures: see tests/common/pk.rs. Precision plan: PARAKEET_PRECISION
//! (fma | fmatiled | fmatree | split | f16w, default fmatree).
mod common;
use common::pk::*;
use common::*;
use spirivia_infer::models::parakeet::{self as pk, Attention, Parakeet, Precision};

fn precision() -> Precision { std::env::var("PARAKEET_PRECISION").ok().and_then(|s| Precision::parse(&s)).unwrap_or(Precision::F32FmaTree) }
fn model(dev: &mut spirivia_infer::vk::Device) -> Parakeet { Parakeet::new(dev, &blob(), precision()).expect("model") }
fn check_slices(m: &Parakeet) { assert!(m.acc.max_slice_ms <= spirivia_infer::plan::HARD_SLICE_MS, "a submission took {:.2} ms", m.acc.max_slice_ms); eprintln!("max slice {:.2} ms over {} submissions, gpu {:.3} s", m.acc.max_slice_ms, m.acc.submits, m.acc.gpu_s); }

const T1_IDS: [&str; 2] = ["c05b", "c30"];

// T1: against the exact function (the generator's float64 run, its features computed in float64), the
// device's error is at most 1.25x torch fp32's (max and RMS), per tap.
#[test]
fn t1_taps_against_the_exact_function() {
    let mut dev = open();
    let mut m = model(&mut dev);
    let mut worst = 0f64;
    let mut over = Vec::new();
    for id in T1_IDS {
        let g = Golden::load(id);
        let x = wav(id);
        let taps = ["layer0", "layer11", "layer23"];
        let (feat, sub, t, encp, len) = m.forward_taps(&mut dev, &x, &taps).unwrap();
        assert_eq!(len, g.enc_len(), "{id}: encoder length");
        let mut cases: Vec<(String, Vec<f32>)> = vec![("features".into(), feat), ("sub".into(), sub[..g.rows("f32/sub") * 1024].to_vec()), ("encp".into(), encp)];
        for n in taps { cases.push((n.to_string(), t[n].clone())); }
        for (name, dv) in cases {
            let exact = g.get64(&format!("f64/{name}"));
            let refv = g.get(&format!("f32/{name}"));
            assert_eq!(dv.len(), exact.len(), "{id} {name}: shape");
            // encoder rows at or past the valid length are masked everywhere downstream (keys, the conv)
            // and never decoded; the reference computes them under its own mask convention: valid rows only
            let n = if name == "features" || name == "sub" { dv.len() } else { len as usize * dv.len() / g.rows(&format!("f32/{name}")) };
            let (dv, exact, refv) = (&dv[..n], &exact[..n], &refv[..n]);
            let (fm, fr) = err64(refv, exact);
            let (dm, dr) = err64(dv, exact);
            let r = (dm / fm.max(1e-30)).max(dr / fr.max(1e-30));
            worst = worst.max(r);
            eprintln!("{id} {name}: dev-exact max {dm:.3e} rms {dr:.3e}; torch fp32-exact max {fm:.3e} rms {fr:.3e}; ratio {r:.3}");
            if dm > 1.25 * fm || dr > 1.25 * fr { over.push(format!("{id}/{name} ({r:.2})")); }
        }
    }
    check_slices(&m);
    m.free(&mut dev);
    assert_no_validation_messages(&dev);
    eprintln!("T1 worst ratio {worst:.3}; over the bound: {over:?}");
    assert!(over.is_empty(), "T1: taps over 1.25x torch fp32's error against the exact function: {over:?}");
}

// T2: the decoder forced along the reference trace. At every step the device's token and duration
// argmax equal the reference's wherever the reference (float64) top-1 margin exceeds 2x the device's
// measured logit error at that step; steps inside the margin are counted. The device's logits error
// against float64 is also held to 1.25x torch fp32's (T1 for the joint).
#[test]
fn t2_teacher_forced_steps() {
    let mut dev = open();
    let mut m = model(&mut dev);
    let (mut steps, mut inside, mut flips_out, mut flips_in) = (0, 0, 0, 0);
    let (mut dmax, mut fmax) = (0f64, 0f64);
    for id in T1_IDS {
        let g = Golden::load(id);
        let tr = g.trace();
        let forced: Vec<(u32, u32, u32)> = tr.iter().map(|s| (s.0, s.1, s.2)).collect();
        let out = m.teacher(&mut dev, &wav(id), &forced).unwrap();
        assert_eq!(out.len(), tr.len());
        let l64 = g.get64("steplogits64");
        let l32 = g.get("steplogits32");
        let j = pk::JOUT as usize;
        for (s, (k, d, lg)) in out.iter().enumerate() {
            let ex = &l64[s * j..(s + 1) * j];
            let (dm, _) = err64(lg, ex);
            let (fm, _) = err64(&l32[s * j..(s + 1) * j], ex);
            dmax = dmax.max(dm); fmax = fmax.max(fm);
            let arg = |v: &[f64]| { let mut b = 0; for i in 1..v.len() { if v[i] > v[b] { b = i; } } b };
            let margin = |v: &[f64], b: usize| v.iter().enumerate().filter(|(i, _)| *i != b).map(|(_, x)| v[b] - x).fold(f64::INFINITY, f64::min);
            let (tk, td) = (&ex[..pk::VOCAB as usize], &ex[pk::VOCAB as usize..]);
            let (rk, rd) = (arg(tk), arg(td));
            for (ours, r, mg) in [(*k as usize, rk, margin(tk, rk)), (*d as usize, rd, margin(td, rd))] {
                steps += 1;
                if mg > 2.0 * dm { if ours != r { flips_out += 1; } } else { inside += 1; if ours != r { flips_in += 1; } }
            }
        }
    }
    eprintln!("T2: {steps} decisions, {inside} inside the margin ({flips_in} differ there), {flips_out} flips outside; logits dev-exact max {dmax:.3e}, torch fp32-exact max {fmax:.3e}");
    check_slices(&m);
    m.free(&mut dev);
    assert_no_validation_messages(&dev);
    assert_eq!(flips_out, 0, "T2: decisions outside the margin differ");
    assert!(dmax <= 1.25 * fmax, "T2: joint logits error {dmax:.3e} over 1.25x torch fp32's {fmax:.3e}");
}

// T3 (the adoption gate, short canaries here; the long files run in the T8 bench): tokens with frames
// and durations, and words with times, equal NeMo's own transcribe(timestamps=True).
#[test]
fn t3_canary_equals_nemo() {
    let mut dev = open();
    let mut m = model(&mut dev);
    let v = vocab();
    for (id, att) in [("c05b", "full"), ("c30", "full"), ("c30", "local"), ("c08", "full")] {
        m.force_att = Some(if att == "local" { Attention::Local } else { Attention::Full });
        let r = m.transcribe(&mut dev, &wav(id), Some(&v)).unwrap();
        let (nt, nw) = nemo(id, att);
        let ours: Vec<(u32, u32, u32)> = r.tokens.iter().map(|t| (t.id, t.frame, t.dur)).collect();
        assert_eq!(ours, nt, "{id} {att}: tokens differ from NeMo");
        assert_eq!(r.words.len(), nw.len(), "{id} {att}: word count");
        for (a, b) in r.words.iter().zip(&nw) {
            assert_eq!(a.text, b.0, "{id} {att}: word text");
            assert!((a.start - b.1).abs() < 1e-9 && (a.end - b.2).abs() < 1e-9, "{id} {att}: word times");
        }
        eprintln!("T3 {id} {att}: {} tokens, {} words identical to NeMo", ours.len(), nw.len());
    }
    check_slices(&m);
    m.free(&mut dev);
    assert_no_validation_messages(&dev);
}

fn noise(n: usize, seed: u64) -> Vec<f32> { let mut r = Rng(seed); (0..n).map(|_| { let v = r.sym(1.2) as f32; v.clamp(-1.0, 32767.0 / 32768.0) }).collect() }

// T4: a file alone equals the same file beside others (every slot of a 3-slot program, beside silence
// and clipped noise, in a bigger bucket): tokens (id, frame, duration) and the encoder's joint
// projection bit for bit. Mutation control: two slots' lengths swapped -> exactly those two differ.
#[test]
fn t4_alone_equals_beside() {
    let mut dev = open();
    let mut m = model(&mut dev);
    m.force_att = Some(Attention::Full);
    let ids = ["c30", "c05b", "c08"];
    let files: Vec<Vec<f32>> = ids.iter().map(|i| wav(i)).collect();
    let mut alone = Vec::new();
    for f in &files {
        let r = m.transcribe(&mut dev, f, None).unwrap();
        let e = m.last_encp(&mut dev, 0, r.enc_len).unwrap();
        alone.push((r.tokens, e, r.enc_len));
    }
    let sil = vec![0f32; 16000 * 12];
    let nz = noise(16000 * 40, 7);
    let mut placements = 0;
    for perm in [[0usize, 1, 2], [2, 0, 1], [1, 2, 0]] {
        let fs: Vec<&[f32]> = (0..3).map(|i| files[i].as_slice()).collect();
        let res = m.transcribe_many(&mut dev, &fs, 3, &perm, None).unwrap();
        for i in 0..3 {
            assert_eq!(res[i].tokens, alone[i].0, "{} in slot {}: tokens", ids[i], perm[i]);
            let e = m.last_encp(&mut dev, perm[i] as u32, alone[i].2).unwrap();
            assert!(e.iter().zip(&alone[i].1).all(|(a, b)| a.to_bits() == b.to_bits()), "{} in slot {}: encp bits", ids[i], perm[i]);
            placements += 1;
        }
    }
    for (fill, name) in [(&sil, "silence"), (&nz, "noise")] {
        for slot in 0..2 {
            let fs: Vec<&[f32]> = vec![files[1].as_slice(), fill.as_slice()];
            let place = if slot == 0 { vec![0, 1] } else { vec![1, 0] };
            let res = m.transcribe_many(&mut dev, &fs, 2, &place, None).unwrap();
            assert_eq!(res[0].tokens, alone[1].0, "beside {name}, slot {slot}: tokens");
            let e = m.last_encp(&mut dev, place[0] as u32, alone[1].2).unwrap();
            assert!(e.iter().zip(&alone[1].1).all(|(a, b)| a.to_bits() == b.to_bits()), "beside {name}, slot {slot}: encp bits");
            placements += 1;
        }
    }
    // mutation control: lengths of slots 0 and 2 swapped
    m.swap = Some((0, 2));
    let fs: Vec<&[f32]> = (0..3).map(|i| files[i].as_slice()).collect();
    m.transcribe_many(&mut dev, &fs, 3, &[0, 1, 2], None).unwrap();
    let mut differ = Vec::new();
    for i in 0..3 {
        let e = m.last_encp(&mut dev, i as u32, alone[i].2).unwrap();
        if !e.iter().zip(&alone[i].1).all(|(a, b)| a.to_bits() == b.to_bits()) { differ.push(i); }
    }
    m.swap = None;
    eprintln!("T4: {placements} placements bit-equal to alone; slot-swap mutation: slots {differ:?} differ");
    assert_eq!(differ, vec![0, 2], "T4 mutation control: exactly the swapped slots must differ");
    check_slices(&m);
    m.free(&mut dev);
    assert_no_validation_messages(&dev);
}

// T5: a rerun is bit-equal; a decode stopped after 2 runs, the device and model torn down, a new device
// (pipeline binaries from the cache) resuming from the saved state gives the straight result; Backend
// equal across the restart.
#[test]
fn t5_rerun_and_resume() {
    let cache = std::env::temp_dir().join(format!("spirivia-infer-pk-t5-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&cache);
    let x = wav("c30");
    let (straight, backend) = {
        let mut dev = open_cached(&cache);
        let mut m = model(&mut dev);
        let a = m.transcribe(&mut dev, &x, None).unwrap();
        let ea = m.last_encp(&mut dev, 0, a.enc_len).unwrap();
        let b = m.transcribe(&mut dev, &x, None).unwrap();
        let eb = m.last_encp(&mut dev, 0, b.enc_len).unwrap();
        assert_eq!(a.tokens, b.tokens, "rerun tokens");
        assert!(ea.iter().zip(&eb).all(|(p, q)| p.to_bits() == q.to_bits()), "rerun encp bits");
        let be = m.backend(&dev).hex();
        check_slices(&m);
        m.free(&mut dev);
        assert_no_validation_messages(&dev);
        (a.tokens, be)
    };
    let (part, snap) = {
        let mut dev = open_cached(&cache);
        let mut m = model(&mut dev);
        m.stop_after = Some(2);
        let p = m.transcribe(&mut dev, &x, None).unwrap();
        let s = m.snapshot.take().expect("snapshot");
        m.free(&mut dev);
        assert_no_validation_messages(&dev);
        (p.tokens, s)
    };
    assert!(part.len() < straight.len() && straight.starts_with(&part), "stopped decode is a prefix ({} of {})", part.len(), straight.len());
    let mut dev = open_cached(&cache);
    let mut m = model(&mut dev);
    m.resume_from = Some(snap);
    let rest = m.transcribe(&mut dev, &x, None).unwrap();
    let mut all = part.clone();
    all.extend(rest.tokens);
    assert_eq!(all, straight, "resumed == straight");
    assert_eq!(m.backend(&dev).hex(), backend, "Backend across the restart");
    eprintln!("T5: rerun bit-equal; stop after 2 decode runs ({} tokens), restart, resume: {} tokens equal to straight", part.len(), straight.len());
    m.free(&mut dev);
    assert_no_validation_messages(&dev);
    let _ = std::fs::remove_dir_all(&cache);
}
