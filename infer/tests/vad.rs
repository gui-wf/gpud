//! pyannote segmentation VAD (whisperx's) on the device: host half bit-exact against pyannote/whisperx,
//! T0 of K16/K17 against the f64 oracle, T1 scores against torch, T2 windows equal whisperx's, T4 alone
//! equals beside. References (tools/pyannote_ref.py) in SPIRIVIA_VAD_REF: <rec>.audio.f32 (16 kHz),
//! <rec>.chunks.f32 (torch's [chunks, 293, 3]), <rec>.agg.f32 (pyannote's aggregated scores),
//! <rec>.windows.json (liblab.asr.vad_windows). Checkpoint: SPIRIVIA_VAD_CHECKPOINT.
mod common;
use common::*;
use spirivia_infer::models::pyannote as pa;

fn refdir() -> std::path::PathBuf { std::env::var_os("SPIRIVIA_VAD_REF").map(Into::into).expect("SPIRIVIA_VAD_REF") }
fn recs() -> Vec<String> { std::env::var("SPIRIVIA_VAD_RECS").unwrap_or_else(|_| "068".into()).split(',').map(str::to_string).collect() }
fn f32file(name: &str) -> Vec<f32> { as_f32(&std::fs::read(refdir().join(name)).unwrap_or_else(|e| panic!("{name}: {e}"))) }
fn windows_ref(r: &str) -> Vec<(u64, u64)> {
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(refdir().join(format!("{r}.windows.json"))).unwrap()).unwrap();
    v.as_array().unwrap().iter().map(|p| (p[0].as_u64().unwrap(), p[1].as_u64().unwrap())).collect()
}
/// T1 bounds, against torch fp32's own distance from float64. Through the third LSTM layer the device is
/// as close to float64 as torch fp32 at every layer (MEASURED, chunk batch 120 of 068: RMS within 3%,
/// often closer); the fourth layer and the head are chaotic on some chunks (fp32 itself moves single
/// frames by 0.2-1.6), where the two are draws from the same amplification. So the record-level bound
/// allows a draw's spread: max 2x, RMS 1.5x.
const T1_MAX: f64 = 2.0;
const T1_RMS: f64 = 1.5;
fn class_max(c: &[f32]) -> Vec<f32> { c.chunks_exact(3).map(|v| v[0].max(v[1]).max(v[2])).collect() }

/// The host half (class max, overlap-add, crop, Binarize, merge) on torch's chunk outputs reproduces
/// pyannote's aggregated scores bit for bit and whisperx's windows exactly; also on three perturbed
/// variants per record (other cuts: other activations, max-duration splits and merges).
#[test]
fn host_half_bit_exact() {
    for r in recs() {
        let audio_len = std::fs::metadata(refdir().join(format!("{r}.audio.f32"))).unwrap().len() as usize / 4;
        for v in ["".to_string(), ".p0".into(), ".p1".into(), ".p2".into()] {
            let id = format!("{r}{v}");
            let agg = pa::aggregate(audio_len, &class_max(&f32file(&format!("{id}.chunks.f32"))));
            let want = f32file(&format!("{id}.agg.f32"));
            assert_eq!(agg.len(), want.len(), "{id}: frames");
            let diff = agg.iter().zip(&want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            assert_eq!(diff, 0, "{id}: {diff} aggregated frames differ in bits");
            let wins = pa::merge(&pa::binarize(&agg));
            assert_eq!(wins, windows_ref(&id), "{id}: windows");
            eprintln!("{id}: {} frames bit-equal, {} windows equal", agg.len(), wins.len());
        }
    }
}

fn blob() -> spirivia_infer::blob::Blob {
    let p = refdir().join("vad.blob");
    if !p.exists() {
        // tests run in parallel: pack to a private name, then rename into place
        let tmp = refdir().join(format!("vad.blob.{}.{:?}", std::process::id(), std::thread::current().id()));
        pa::pack(&std::path::PathBuf::from(std::env::var("SPIRIVIA_VAD_CHECKPOINT").expect("SPIRIVIA_VAD_CHECKPOINT")), &tmp).expect("pack");
        if !p.exists() { std::fs::rename(&tmp, &p).unwrap(); } else { std::fs::remove_file(&tmp).ok(); }
    }
    spirivia_infer::blob::Blob::open(&p).expect("blob")
}

/// T1: the device's class scores against torch fp32 (CPU) on every chunk of each record; T2: the
/// windows equal whisperx's (sample offsets).
#[test]
fn t1_t2_scores_and_windows() {
    let mut dev = open();
    let b = blob();
    let mut vad = pa::Vad::load(&mut dev, &b).expect("load");
    for r in recs() {
        let audio = f32file(&format!("{r}.audio.f32"));
        let want = f32file(&format!("{r}.chunks.f32"));
        let got = vad.chunk_scores(&mut dev, &audio, |_, _| Ok(())).expect("run");
        let wantm = class_max(&want);
        let exact = class_max(&f32file(&format!("{r}.chunks64.f32")));
        assert_eq!(got.len(), wantm.len(), "{r}: chunk frames");
        // T1: against the float64 forward, the device errs no more than torch fp32 does (max and RMS,
        // over the record's chunk scores); the chunks are chaotic in places (fp32 itself moves single
        // frames by up to 0.4), so the bound is the reference's own envelope, not an ulp count
        let stats = |v: &[f32]| { let (mut m, mut s2, mut i) = (0f64, 0f64, 0usize); for (k, (a, b)) in v.iter().zip(&exact).enumerate() { let d = (*a as f64 - *b as f64).abs(); if d > m { m = d; i = k; } s2 += d * d; } (m, (s2 / v.len() as f64).sqrt(), i) };
        let ((dm, dr, di), (tm, tr, _)) = (stats(&got), stats(&wantm));
        eprintln!("{r}: vs float64: device max {dm:.3e} (chunk {}, frame {}) rms {dr:.3e}; torch fp32 max {tm:.3e} rms {tr:.3e}", di / 293, di % 293);
        assert!(dm <= T1_MAX * tm && dr <= T1_RMS * tr, "{r}: T1 device error above torch fp32's envelope");
        let (mut worst, mut rms, mut wi) = (0f64, 0f64, 0usize);
        for (i, (g, w)) in got.iter().zip(&wantm).enumerate() {
            let d = (*g as f64 - *w as f64).abs();
            if d > worst { worst = d; wi = i; }
            rms += d * d;
        }
        rms = (rms / got.len() as f64).sqrt();
        let agg_ref = f32file(&format!("{r}.agg.f32"));
        let agg = pa::aggregate(audio.len(), &got);
        let aw = agg.iter().zip(&agg_ref).map(|(a, b)| (*a as f64 - *b as f64).abs()).fold(0.0, f64::max);
        let wins = pa::merge(&pa::binarize(&agg));
        eprintln!("{r}: chunk score |d| max {worst:.3e} (chunk {}, frame {}) rms {rms:.3e}; aggregated |d| max {aw:.3e}; windows {} vs {}, gpu {:.2} s",
            wi / 293, wi % 293, wins.len(), windows_ref(&r).len(), vad.gpu_s);
        assert_eq!(wins, windows_ref(&r), "{r}: windows differ");
    }
    vad.free(&mut dev);
    assert_no_validation_messages(&dev);
}

/// Diagnostics: every tap of one batch starting at chunk VAD_TAP_C0 of the first record, to
/// SPIRIVIA_VAD_REF/tap.<name>.f32.
#[test]
#[ignore]
fn dump_taps() {
    let mut dev = open();
    let b = blob();
    let w = pa::Weights::load(&mut dev, &b).unwrap();
    let mut p = pa::build(&mut dev, &w, pa::BATCH, true).unwrap();
    p.calibrate(&mut dev, pa::SLICE_MS).unwrap();
    let r = &recs()[0];
    let audio = f32file(&format!("{r}.audio.f32"));
    let c0: u64 = std::env::var("VAD_TAP_C0").map(|s| s.parse().unwrap()).unwrap_or(0);
    let (s, _) = p.run(&mut dev, &audio, c0).unwrap();
    std::fs::write(refdir().join("tap.scores.f32"), f32s(&s)).unwrap();
    for n in ["norm0", "norm1", "norm2", "lstm0", "lstm1", "lstm2", "lstm3", "lin0", "lin1"] {
        std::fs::write(refdir().join(format!("tap.{n}.f32")), f32s(&p.tap(&mut dev, n).unwrap())).unwrap();
    }
    p.free(&mut dev);
    w.free(&mut dev);
}

/// Diagnostics: calibrated GPU ms per op family of one batch, and one timed run.
#[test]
#[ignore]
fn profile_ops() {
    let mut dev = open();
    let b = blob();
    let w = pa::Weights::load(&mut dev, &b).unwrap();
    let mut p = pa::build(&mut dev, &w, std::env::var("VAD_BATCH").ok().and_then(|v| v.parse().ok()).unwrap_or(pa::BATCH), false).unwrap();
    p.calibrate(&mut dev, pa::SLICE_MS).unwrap();
    let a = f32file(&format!("{}.audio.f32", recs()[0]));
    for _ in 0..3 { p.run(&mut dev, &a, 0).unwrap(); }
    p.calibrate(&mut dev, pa::SLICE_MS).unwrap();
    let labels: Vec<String> = p.prog.op_labels().iter().map(|s| s.to_string()).collect();
    let m = p.prog.measured.clone().unwrap();
    let mut fam: std::collections::BTreeMap<String, (f64, usize)> = Default::default();
    for (l, t) in labels.iter().zip(&m) { let k = l.split('#').next().unwrap().to_string(); let e = fam.entry(k).or_default(); e.0 += t * 1e3; e.1 += 1; }
    for (k, (t, n)) in &fam { eprintln!("{k:16} {t:8.3} ms over {n} dispatches"); }
    let runs: Vec<f64> = (0..6).map(|_| p.run(&mut dev, &a, 0).unwrap().1.gpu_s * 1e3).collect();
    let mut sorted = runs.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    eprintln!("total calibrated {:.2} ms; runs {runs:.1?} ms, median {:.2} ms, {} slices", m.iter().sum::<f64>() * 1e3, (sorted[2] + sorted[3]) / 2.0, p.prog.slices.len());
    p.free(&mut dev);
    w.free(&mut dev);
}

// ------------------------------------------------------------------------------------- T0 K16, K17

use spirivia_infer::oracle as o;
use spirivia_infer::ops;
use spirivia_infer::plan::{Builder, Kind, T};
use spirivia_infer::vk::*;

fn check(name: &str, gpu: &[f32], refv: &[f64], bound: &[f64]) -> f64 {
    assert_eq!(gpu.len(), refv.len(), "{name}: length");
    let mut worst: f64 = 0.0;
    for i in 0..gpu.len() {
        let q = (gpu[i] as f64 - refv[i]).abs() / bound[i].max(1e-300);
        assert!(q <= 1.0, "{name}[{i}]: gpu {:e} ref {:e} bound {:e}", gpu[i], refv[i], bound[i]);
        worst = worst.max(q);
    }
    eprintln!("{name}: worst error / bound = {worst:.3}");
    worst
}

struct Run { b: Builder, inputs: Vec<(T, Vec<u8>)>, outputs: Vec<(T, u64)> }
impl Run {
    fn new(dev: &Device) -> Run { Run { b: Builder::new().aligned_for(dev), inputs: vec![], outputs: vec![] } }
    fn input(&mut self, name: &str, data: Vec<u8>) -> T { let t = self.b.tensor(name, Kind::Input, data.len() as u64); self.inputs.push((t, data)); t }
    fn output(&mut self, name: &str, bytes: u64) -> T { let t = self.b.tensor(name, Kind::Output, bytes); self.outputs.push((t, bytes)); t }
    /// Calibrate, then write the inputs again (a program that updates state in place must start from
    /// them) and run once more.
    fn go(self, dev: &mut Device) -> Vec<Vec<u8>> {
        let inputs = self.inputs;
        let (p, _) = build_run(dev, self.b, |d, p| for (t, v) in &inputs { p.write(d, *t, 0, v).unwrap(); });
        for (t, v) in &inputs { p.write(dev, *t, 0, v).unwrap(); }
        let st = p.run(dev).unwrap();
        assert!(st.max_slice_ms() <= spirivia_infer::plan::HARD_SLICE_MS);
        let out = self.outputs.iter().map(|(t, n)| p.read(dev, *t, 0, *n).unwrap()).collect();
        p.free(dev);
        out
    }
}

#[test]
fn t0_k16_sincnet_modes() {
    let mut dev = open();
    let mut r = Rng(161);
    let (bb, c, cs, tout) = (3usize, 7usize, 40usize, 33usize);
    // SINCPOOL over a time-major G [frames, c] (channels contiguous) and over a channel-major one
    for tm in [true, false] {
        let frames = (bb - 1) * cs + 3 * tout + 5;
        let g: Vec<f32> = (0..frames * c).map(|_| (r.normal() * 3.0) as f32).collect();
        let stats: Vec<f32> = (0..bb).flat_map(|_| [(r.sym(0.1)) as f32, (0.05 + r.unif()) as f32]).collect();
        let wn = [(1.0 + r.sym(0.5)) as f32, r.sym(0.2) as f32];
        let s: Vec<f32> = (0..c).map(|_| r.sym(2.0) as f32).collect();
        let mut run = Run::new(&dev);
        let (tg, ts, tw, tsum) = (run.input("g", f32s(&g)), run.input("stats", f32s(&stats)), run.input("wn", f32s(&wn)), run.input("s", f32s(&s)));
        let to = run.output("o", (bb * c * tout * 4) as u64);
        let (isc, ist) = if tm { (1, c) } else { (frames, 1) };
        let (osb, osc, ost) = if tm { (tout * c, 1, c) } else { (c * tout, tout, 1) };
        ops::forced::sincnet(&mut run.b, "sincpool", SincnetSpec { MODE: 0 }, SincnetPush { B: bb as u32, C: c as u32, Tout: tout as u32, i_sc: isc as u32, i_st: ist as u32, o_sb: osb as u32, o_sc: osc as u32, o_st: ost as u32, cs: cs as u32, ..Default::default() }, tg, to, Some(ts), Some(tw), Some(tsum)).unwrap();
        let out = as_f32(&run.go(&mut dev)[0]);
        let (mut rv, mut rb, mut gv) = (vec![], vec![], vec![]);
        for b in 0..bb { for ch in 0..c { for t in 0..tout {
            let gi = |k: usize| g[ch * isc + (b * cs + 3 * t + k) * ist];
            let (v, e) = o::sincpool([gi(0), gi(1), gi(2)], stats[2 * b], stats[2 * b + 1], wn[0], wn[1], s[ch]);
            rv.push(v); rb.push(e); gv.push(out[b * osb + ch * osc + t * ost]);
        } } }
        check(&format!("k16 sincpool (time-major {tm})"), &gv, &rv, &rb);
    }
    // POOL3 (exact) and INORM + leaky relu on time-major rows; LRELU
    let (tin, tp) = (101usize, 33usize);
    let x: Vec<f32> = (0..bb * tin * c).map(|_| (r.normal() * 2.0 + 0.5) as f32).collect();
    let gam: Vec<f32> = (0..c).map(|_| (1.0 + r.sym(0.3)) as f32).collect();
    let bet: Vec<f32> = (0..c).map(|_| r.sym(0.4) as f32).collect();
    let mut run = Run::new(&dev);
    let (tx, tgam, tbet) = (run.input("x", f32s(&x)), run.input("g", f32s(&gam)), run.input("b", f32s(&bet)));
    let (tpo, tno, tlo) = (run.output("pool", (bb * tp * c * 4) as u64), run.output("norm", (bb * tin * c * 4) as u64), run.output("lrelu", (bb * tin * c * 4) as u64));
    let tmp = |t: usize| SincnetPush { B: bb as u32, C: c as u32, i_sb: (tin * c) as u32, i_sc: 1, i_st: c as u32, o_sb: (t * c) as u32, o_sc: 1, o_st: c as u32, eps: 1e-5, slope: 0.01, ..Default::default() };
    ops::forced::sincnet(&mut run.b, "pool3", SincnetSpec { MODE: 1 }, SincnetPush { Tin: tin as u32, Tout: tp as u32, ..tmp(tp) }, tx, tpo, None, None, None).unwrap();
    ops::forced::sincnet(&mut run.b, "inorm", SincnetSpec { MODE: 2 }, SincnetPush { Tin: tin as u32, ..tmp(tin) }, tx, tno, None, Some(tgam), Some(tbet)).unwrap();
    ops::forced::sincnet(&mut run.b, "lrelu", SincnetSpec { MODE: 3 }, SincnetPush { n: (bb * tin * c) as u32, slope: 0.01, ..Default::default() }, tx, tlo, None, None, None).unwrap();
    let out = run.go(&mut dev);
    let (gp, gn, gl) = (as_f32(&out[0]), as_f32(&out[1]), as_f32(&out[2]));
    for b in 0..bb { for ch in 0..c {
        for t in 0..tp {
            let m = (0..3).map(|k| x[b * tin * c + (3 * t + k) * c + ch]).fold(f32::NEG_INFINITY, f32::max);
            assert_eq!(gp[b * tp * c + t * c + ch].to_bits(), m.to_bits(), "pool3 exact");
        }
        let xs: Vec<f32> = (0..tin).map(|t| x[b * tin * c + t * c + ch]).collect();
        let (v, e) = o::inorm_lrelu(&xs, gam[ch], bet[ch], 1e-5, 0.01);
        let g: Vec<f32> = (0..tin).map(|t| gn[b * tin * c + t * c + ch]).collect();
        check("k16 inorm", &g, &v, &e);
    } }
    for (i, v) in x.iter().enumerate() { let want = if *v > 0.0 { *v } else { *v * 0.01 }; assert_eq!(gl[i].to_bits(), want.to_bits(), "lrelu exact"); }
    assert_no_validation_messages(&dev);
}

/// K17: one step from a given state (bound from the f64 step), then whole sequences from zero against
/// the f64 recurrence stepped from the device's own previous h (observable in Hout) and the f64 c, with a
/// mutation control (the backward direction read in forward order must fail).
#[test]
fn t0_k17_lstm_seq() {
    let mut dev = open();
    let mut r = Rng(171);
    // (H, sequences, steps, init): one step from a given state; a short sequence; the model's shape,
    // whose 293 steps split into several dispatches (state carried through the buffers)
    for (hb, bb, t, init) in [(32usize, 6usize, 1usize, 0u32), (32, 6, 9, 1), (128, 5, 293, 1)] {
    let spec = LstmSeqSpec { H: hb as u32, WG_X: 4 * hb as u32, SEQ: 4 };
    let w: Vec<f32> = (0..2 * 4 * hb * hb).map(|_| r.sym(1.0 / (hb as f64).sqrt()) as f32).collect();
    let z: Vec<f32> = (0..bb * t * 8 * hb).map(|_| (r.normal() * 1.5) as f32).collect();
    {
        let h0: Vec<f32> = (0..2 * bb * hb).map(|_| if init == 1 { 0.0 } else { r.sym(0.9) as f32 }).collect();
        let c0: Vec<f32> = (0..2 * bb * hb).map(|_| if init == 1 { 0.0 } else { r.normal() as f32 }).collect();
        let tt = t;
        let mut run = Run::new(&dev);
        let (tz, tw) = (run.input("z", f32s(&z)), run.input("w", f32s(&w)));
        // the state tensors are read and written: inputs the program also writes
        let th = run.input("h", f32s(&h0));
        let tc = run.input("c", f32s(&c0));
        let to = run.output("out", (bb * tt * 2 * hb * 4) as u64);
        ops::forced::lstm_seq(&mut run.b, "lstm", spec, LstmSeqPush { B: bb as u32, T: tt as u32, ldz: (8 * hb) as u32, ldo: (2 * hb) as u32, s0: 0, ns: 0, init }, tz, tw, th, tc, to).unwrap();
        let out = as_f32(&run.go(&mut dev)[0]);
        let mut worst = 0f64;
        for mutate in [false, true] {
            let mut fail = false;
            for b in 0..bb { for d in 0..2 {
                let mut h: Vec<f64> = (0..hb).map(|j| h0[(d * bb + b) * hb + j] as f64).collect();
                let mut c: Vec<f64> = (0..hb).map(|j| c0[(d * bb + b) * hb + j] as f64).collect();
                let mut ecc = vec![0f64; hb];
                for s in 0..tt {
                    let ts = if d == 0 || mutate { s } else { tt - 1 - s };
                    let zin = &z[(b * tt + ts) * 8 * hb + d * 4 * hb..][..4 * hb];
                    let (hn, cn, eh, ec) = o::lstm_step(zin, &w[d * 4 * hb * hb..(d + 1) * 4 * hb * hb], &h, &c, hb);
                    let dev_h: Vec<f32> = (0..hb).map(|j| out[(b * tt + ts) * 2 * hb + d * hb + j]).collect();
                    for j in 0..hb {
                        // the carried c error enters h through o * tanh'(c) <= 1
                        ecc[j] = ec[j] + ecc[j];
                        let bound = eh[j] + ecc[j];
                        let q = (dev_h[j] as f64 - hn[j]).abs() / bound;
                        if q > 1.0 { fail = true; } else if !mutate { worst = worst.max(q); }
                    }
                    if !mutate && fail { panic!("k17 init {init}: b {b} d {d} step {s}: dev {:?} ref {:?} bound {:?}", &dev_h[..3], &hn[..3], &eh[..3]); }
                    h = dev_h.iter().map(|v| *v as f64).collect();
                    c = cn;
                }
            } }
            if mutate { assert!(fail || tt == 1, "k17 mutation control (backward read forward) was not caught"); }
        }
        eprintln!("k17 H {hb} B {bb} init {init} T {tt}: worst error / bound = {worst:.3}");
    }
    }
    assert_no_validation_messages(&dev);
}

/// T4: a chunk's scores are bit-identical alone and beside others: at slot 0 and slot 27 of a batch
/// of 32, at slot 7 of a batch of 8, and as the last real chunk of a batch padded with zero chunks.
#[test]
fn t4_alone_equals_beside() {
    let mut dev = open();
    let b = blob();
    let w = pa::Weights::load(&mut dev, &b).unwrap();
    let mut p32 = pa::build(&mut dev, &w, 32, false).unwrap();
    p32.calibrate(&mut dev, pa::SLICE_MS).unwrap();
    let mut p8 = pa::build(&mut dev, &w, 8, false).unwrap();
    p8.calibrate(&mut dev, pa::SLICE_MS).unwrap();
    let audio = f32file(&format!("{}.audio.f32", recs()[0]));
    let per = (pa::FRAMES * pa::CLASSES) as usize;
    let c = 37usize;
    let slot = |s: &[f32], k: usize| s[k * per..(k + 1) * per].to_vec();
    let a = slot(&p32.run(&mut dev, &audio, c as u64).unwrap().0, 0);
    let bsl = slot(&p32.run(&mut dev, &audio, (c - 27) as u64).unwrap().0, 27);
    let c8 = slot(&p8.run(&mut dev, &audio, (c - 7) as u64).unwrap().0, 7);
    // the record cut to end with chunk c: the batch's later slots read zeros
    let cut = &audio[..c * pa::STEP as usize + pa::CHUNK as usize];
    let d = slot(&p32.run(&mut dev, cut, (c - 3) as u64).unwrap().0, 3);
    for (name, v) in [("slot 27 of 32", &bsl), ("slot 7 of 8", &c8), ("before zero chunks", &d)] {
        let diff = a.iter().zip(v.iter()).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
        assert_eq!(diff, 0, "chunk {c}: {name} differs from slot 0 in {diff} values");
    }
    eprintln!("chunk {c}: bit-identical at 4 placements");
    p32.free(&mut dev);
    p8.free(&mut dev);
    w.free(&mut dev);
    assert_no_validation_messages(&dev);
}

// ------------------------------------------------------------------------------- worker (T5, T6)

struct Worker { child: std::process::Child, sock: std::path::PathBuf }
impl Worker {
    fn start(dir: &std::path::Path) -> Worker {
        std::fs::create_dir_all(dir).unwrap();
        let sock = dir.join("gpu.sock");
        let _ = std::fs::remove_file(&sock);
        let cfg = serde_json::json!({"socket": sock, "cache_dir": dir.join("pipelines"), "probe_dir": dir.join("probe"), "blob_dir": dir.join("blobs"), "validation": true, "exit_s": 60,
            "models": {"vad_checkpoint": std::env::var("SPIRIVIA_VAD_CHECKPOINT").expect("SPIRIVIA_VAD_CHECKPOINT")}});
        std::fs::write(dir.join("cfg.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
        let child = std::process::Command::new(env!("CARGO_BIN_EXE_spirivia-gpud")).arg("--config").arg(dir.join("cfg.json")).spawn().unwrap();
        let t = std::time::Instant::now();
        while !sock.exists() { assert!(t.elapsed().as_secs() < 30, "socket"); std::thread::sleep(std::time::Duration::from_millis(50)); }
        Worker { child, sock }
    }
}
impl Drop for Worker { fn drop(&mut self) { let _ = self.child.kill(); let _ = self.child.wait(); } }

/// The worker's `vad` op: windows equal the reference (T2 through the protocol), cost reported; a
/// second request on the resident model and a request to a restarted worker (blob repacked from the
/// checkpoint, pipelines from the cache) give the same windows under the same Backend stamp (T5, T6).
#[test]
fn t5_t6_worker_vad() {
    let dir = std::env::temp_dir().join(format!("vad-gpud-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let r = &recs()[0];
    let audio = f32file(&format!("{r}.audio.f32"));
    let want = windows_ref(r);
    let mut seen = Vec::new();
    for round in 0..2 {
        if round == 1 { let _ = std::fs::remove_dir_all(dir.join("blobs")); }
        let w = Worker::start(&dir);
        let mut c = spirivia_infer::client::Client::connect(&w.sock).unwrap();
        for k in 0..2 {
            let v = c.vad(&audio, "", &Default::default()).unwrap();
            let (wins, backend, cpu, gpu) = (v.windows, v.backend, v.cost.cpu_s, v.cost.gpu_s);
            assert_eq!(wins, want, "round {round} request {k}: windows");
            assert!(!backend.is_empty() && gpu > 0.0 && cpu > 0.0, "round {round}: backend {backend:?} cost {cpu} {gpu}");
            eprintln!("round {round} request {k}: {} windows, backend {backend}, cpu {cpu:.3} s gpu {gpu:.3} s", wins.len());
            seen.push(backend);
        }
    }
    assert!(seen.windows(2).all(|p| p[0] == p[1]), "Backend stamps differ: {seen:?}");
    let _ = std::fs::remove_dir_all(&dir);
}
