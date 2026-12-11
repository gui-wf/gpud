//! Build (never calibrate or run) every program of every model, for every precision it supports, so
//! that `SPIRIVIA_DUMP_OPS` records each program's op list. Two builds of the crate whose dumps agree
//! record the same programs. Before each build an `M <model> <params>` line goes into the dump, so the
//! `P` / `O` lines that follow are attributable; a build that fails adds `M FAILED <error>` (the
//! failure is part of the baseline: a refactor must fail the same builds the same way).
//!
//!   SPIRIVIA_DUMP_OPS=<out> KXP_CACHE=<dir> KXP_<MODEL>_... cargo run --release --example dump_ops
//!
//! Inputs (a model whose inputs are unset is skipped and reported, never faked):
//!   KXP_WHISPER_MODEL (HF dir: tokens, generation_config) + KXP_WHISPER_BLOB
//!   KXP_W2V_BLOB, KXP_R293_BLOB, KXP_NEMOTRON_BLOB
//!   KXP_PARAKEET_BLOB  or KXP_PARAKEET_SAFETENSORS (packed into KXP_PACK_DIR)
//!   KXP_GRANITE_BLOB   or KXP_GRANITE_ONNX         (packed into KXP_PACK_DIR)
//!   KXP_VAD_BLOB       or KXP_VAD_CHECKPOINT       (packed into KXP_PACK_DIR)
//!   KXP_ONLY=whisper,w2v,... restricts the models; KXP_CACHE is the device's pipeline cache dir.
use spirivia_infer::blob::Blob;
use spirivia_infer::models::{granite, nemotron as nm, parakeet as pk, pyannote as pa, resnet293 as r293, wav2vec2 as w2v, whisper as wh};
use spirivia_infer::plan::Program;
use spirivia_infer::vk::{Device, DeviceOptions, Residence};
use spirivia_infer::Error;
use std::io::Write as _;
use std::path::{Path, PathBuf};

/// Parakeet encoder buckets (multiples of `pk::BUCKET`; production follows the file length, these
/// cover 41 s to 328 s per slot) and the teacher-forced decoder's trace length.
const PK_TB: [u32; 4] = [256, 512, 1024, 2048];
const PK_TEACH_MAXF: u32 = 64;
/// Slot counts: 1 in production (serve), 2 and 3 in the T4 placement tests.
const SLOTS: [u32; 3] = [1, 2, 3];

struct Ctx { dev: Device, dump: PathBuf, n: usize, failed: Vec<String>, fatal: bool, skipped: Vec<String>, only: Option<Vec<String>> }

impl Ctx {
    fn want(&self, m: &str) -> bool { self.only.as_ref().map(|o| o.iter().any(|x| x == m)).unwrap_or(true) }
    fn mark(&mut self, line: &str) {
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&self.dump).expect("dump file");
        writeln!(f, "M {line}").expect("dump write");
    }
    /// One build: mark it, build, free; a failure is recorded (and the run exits non-zero).
    fn one<P>(&mut self, what: String, build: impl FnOnce(&mut Device) -> Result<P, Error>, free: impl FnOnce(P, &mut Device)) {
        self.mark(&what);
        match build(&mut self.dev) {
            Ok(p) => { free(p, &mut self.dev); self.n += 1; }
            Err(e) => { eprintln!("FAILED {what}: {e}"); self.mark(&format!("FAILED {e}")); self.failed.push(format!("{what}: {e}")); }
        }
    }
    fn skip(&mut self, m: &str, why: &str) { eprintln!("SKIP {m}: {why}"); self.skipped.push(format!("{m}: {why}")); }
}

fn env(k: &str) -> Option<PathBuf> { std::env::var_os(k).map(PathBuf::from) }
fn prog_free(p: Program, d: &mut Device) { p.free(d) }

/// The blob from `blob_var`, else packed from `src_var` into KXP_PACK_DIR (reused when present).
fn blob_or_pack(blob_var: &str, src_var: &str, name: &str, pack: impl FnOnce(&Path, &Path) -> Result<Vec<spirivia_infer::blob::Entry>, Error>) -> Result<Option<Blob>, Error> {
    if let Some(p) = env(blob_var) { return Blob::open(&p).map(Some); }
    let Some(src) = env(src_var) else { return Ok(None) };
    let dir = env("KXP_PACK_DIR").ok_or_else(|| Error::Input("KXP_PACK_DIR not set".into()))?;
    std::fs::create_dir_all(&dir)?;
    let out = dir.join(format!("{name}.blob"));
    if !out.exists() { eprintln!("packing {name} from {}", src.display()); pack(&src, &out)?; }
    Blob::open(&out).map(Some)
}

fn whisper(c: &mut Ctx) -> Result<(), Error> {
    let (Some(dir), Some(bp)) = (env("KXP_WHISPER_MODEL"), env("KXP_WHISPER_BLOB")) else { c.skip("whisper", "KXP_WHISPER_MODEL / KXP_WHISPER_BLOB not set"); return Ok(()) };
    // the suppression lists' lengths decide the decoder programs: none (tests), the language-detect
    // list (every non-language token) and whisperx's default list (generation_config suppress_tokens)
    let g: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("generation_config.json"))?).map_err(|e| Error::Input(e.to_string()))?;
    let gen_sup: Vec<u32> = g["suppress_tokens"].as_array().ok_or_else(|| Error::Input("suppress_tokens".into()))?.iter().filter_map(|x| x.as_u64()).map(|x| x as u32).collect();
    let mut dflt = Vec::new();
    for &t in &wh::Decode::whisperx_default().suppress_tokens { if t == -1 { dflt.extend(&gen_sup); } else if t >= 0 { dflt.push(t as u32); } }
    dflt.sort();
    dflt.dedup();
    let lang: Vec<u32> = (0..wh::VOCAB as u32).filter(|t| !(wh::LANG0..wh::LANG0 + wh::N_LANGS).contains(t)).collect();
    let sups: [(&str, Vec<u32>); 3] = [("none", vec![]), ("lang", lang), ("default", dflt)];
    for kern in [wh::DecKernel::Blk, wh::DecKernel::Gemv] {
        let w = wh::Whisper::load_blob(&mut c.dev, &dir, &bp, kern)?;
        // the encoder does not depend on the decoder kernel: once
        if kern == wh::DEFAULT_DEC {
            for nb in 1..=wh::MAX_WINDOWS {
                for slot0 in 0..=(wh::MAX_WINDOWS - nb) {
                    c.one(format!("whisper encoder nb={nb} slot0={slot0} taps=false"), |d| wh::build_encoder_at(d, &w.weights, &w.cross, nb, slot0, wh::ENC_T, false), |p, d| p.prog.free(d));
                }
            }
            c.one("whisper encoder nb=1 slot0=0 taps=true".into(), |d| wh::build_encoder(d, &w.weights, &w.cross, 1, true), |p, d| p.prog.free(d));
        }
        for rows in wh::ROW_BUCKETS {
            for full in [false, true] {
                for (sn, sup) in &sups {
                    c.one(format!("whisper decoder kern={} rows={rows} full={full} sup={sn}({})", kern.name(), sup.len()), |d| wh::build_decoder(d, &w.weights, &w.cross, &w.selfc, rows, kern, full, sup), |p, d| p.prog.free(d));
                }
            }
        }
        w.free(&mut c.dev);
    }
    Ok(())
}

fn w2v(c: &mut Ctx) -> Result<(), Error> {
    let Some(bp) = env("KXP_W2V_BLOB") else { c.skip("w2v", "KXP_W2V_BLOB not set"); return Ok(()) };
    let b = Blob::open(&bp)?;
    for pr in [w2v::Precision::F32Split, w2v::Precision::F16Store] {
        let w = w2v::Weights::load(&mut c.dev, &b, pr)?;
        for bk in w2v::buckets() {
            for taps in [false, true] {
                c.one(format!("w2v {} rows={} len={} taps={taps}", pr.name(), bk.rows, bk.len), |d| w2v::build(d, &w, bk, taps), |p, d| p.free(d));
            }
        }
        w.free(&mut c.dev);
    }
    Ok(())
}

fn r293(c: &mut Ctx) -> Result<(), Error> {
    let Some(bp) = env("KXP_R293_BLOB") else { c.skip("r293", "KXP_R293_BLOB not set"); return Ok(()) };
    let b = Blob::open(&bp)?;
    let w = r293::Weights::load(&mut c.dev, &b)?;
    // production default first, then the variants the tests build (variants_bit_equal, profile_ops):
    // (epi8, tuned, implicit), the first two as the hand tilings those tests retile to
    for (epi8, tuned, implicit) in [(true, true, false), (false, false, false), (true, false, false), (true, true, true)] {
        let var = r293::Variant { implicit };
        let name = format!("Variant {{ epi8: {epi8}, tuned: {tuned}, implicit: {implicit} }}");
        for bk in r293::buckets() {
            for taps in [false, true] {
                let retile = (!epi8 || !tuned).then(|| r293_retile(epi8, tuned));
                c.one(format!("r293 {name} rows={} len={} taps={taps}", bk.rows, bk.len), |d| r293::build_with(d, &w, bk, taps, var, retile), |p, d| p.free(d));
            }
        }
    }
    w.free(&mut c.dev);
    Ok(())
}

/// resnet293's hand tilings before schedules (as tests/common/r293.rs `variant_retile`).
fn r293_retile(epi8: bool, tuned: bool) -> spirivia_infer::plan::Retile {
    use spirivia_infer::schedule::Schedule;
    use spirivia_infer::vk::Kernel;
    std::rc::Rc::new(move |key: &spirivia_infer::schedule::Key, _rows: u32, s: &Schedule| {
        if s.kernel != Kernel::GemmWmmaBlk { return None; }
        let (c, d) = spirivia_infer::ops::key_parts(key);
        let flag = |id: u32| c.iter().any(|&(i, v)| i == id && v != 0);
        let (n, k, res, out32) = (d[0], d[1], flag(2), flag(4));
        let tuned_tile = match (n, k, res) {
            (32, 128, false) | (128, 1152, false) | (256, 2304, false) => Some((1, 2, 4, 1, 2)),
            (32, 288, false) | (128, 32, true) | (64, 128, false) | (256, 512, false) | (256, 1024, false) => Some((1, 1, 4, 2, 2)),
            (64, 256, false) | (128, 256, false) | (128, 512, false) => Some((2, 2, 4, 2, 2)),
            (64, 576, false) => Some((2, 2, 4, 1, 2)),
            (256, 64, true) => Some((2, 2, 2, 2, 2)),
            (512, 128, true) => Some((4, 2, 2, 2, 1)),
            (1024, 256, true) => Some((2, 1, 4, 2, 2)),
            _ => None,
        };
        let (wm, wn, sgm, sgn, ks) = tuned.then_some(tuned_tile).flatten().unwrap_or(if n <= 32 { (2, 2, 4, 1, 2) } else { (2, 2, 2, 2, 2) });
        let e8 = epi8 && !out32 && n % 8 == 0;
        Some(Schedule { kernel: s.kernel, order: s.order.clone(), tile: vec![(0, 32 * sgm * sgn), (1, 32), (2, wm), (3, wn), (4, sgm), (5, sgn), (12, ks), (15, 0), (16, e8 as u32)] })
    })
}

fn nemotron(c: &mut Ctx) -> Result<(), Error> {
    let Some(bp) = env("KXP_NEMOTRON_BLOB") else { c.skip("nemotron", "KXP_NEMOTRON_BLOB not set"); return Ok(()) };
    let b = Blob::open(&bp)?;
    for pr in [nm::Precision::F32Fma, nm::Precision::F32Split, nm::Precision::F32FmaTiled] {
        let w = nm::Weights::load(&mut c.dev, &b, pr)?;
        for taps in [false, true] {
            c.one(format!("nemotron {} embed taps={taps}", pr.name()), |d| nm::build_embed(d, &w, taps), |p, d| p.free(d));
        }
        for slots in SLOTS {
            for taps in [false, true] {
                c.one(format!("nemotron {} encoder slots={slots} taps={taps}", pr.name()), |d| nm::build_encoder(d, &w, slots, taps), |p, d| p.free(d));
            }
        }
        w.free(&mut c.dev);
    }
    Ok(())
}

fn parakeet(c: &mut Ctx) -> Result<(), Error> {
    let Some(b) = blob_or_pack("KXP_PARAKEET_BLOB", "KXP_PARAKEET_SAFETENSORS", "parakeet", |s, o| pk::pack(s, o))? else { c.skip("parakeet", "KXP_PARAKEET_BLOB / KXP_PARAKEET_SAFETENSORS not set"); return Ok(()) };
    for pr in [pk::Precision::F32FmaTree, pk::Precision::F32Fma, pk::Precision::F32FmaTiled, pk::Precision::F32Split, pk::Precision::F16W] {
        let w = pk::Weights::load(&mut c.dev, &b, pr)?;
        let n = pr.name();
        c.one(format!("parakeet {n} feat"), |d| pk::build_feat(d, &w), |p, d| p.free(d));
        for slots in SLOTS {
            for taps in [false, true] {
                c.one(format!("parakeet {n} sub slots={slots} taps={taps}"), |d| pk::build_sub(d, &w, slots, taps), |p, d| p.free(d));
            }
        }
        for slots in SLOTS {
            for tb in PK_TB {
                let encp = c.dev.alloc(Residence::Gtt, (slots * tb * pk::PRED) as u64 * 4)?;
                for att in [pk::Attention::Full, pk::Attention::Local] {
                    c.one(format!("parakeet {n} encoder slots={slots} tb={tb} att={att:?} taps=none"), |d| pk::build_encoder(d, &w, slots, tb, att, &encp, &[]), |p, d| p.free(d));
                    if slots == 1 {
                        c.one(format!("parakeet {n} encoder slots=1 tb={tb} att={att:?} taps=layer0,layer11,layer23"), |d| pk::build_encoder(d, &w, 1, tb, att, &encp, &["layer0", "layer11", "layer23"]), |p, d| p.free(d));
                    }
                }
                for (mn, mode) in [("step", pk::DecMode::Step), ("prime", pk::DecMode::Prime), ("teach", pk::DecMode::Teach { maxf: PK_TEACH_MAXF })] {
                    if mn == "teach" && slots != 1 { continue; }
                    c.one(format!("parakeet {n} decoder slots={slots} tb={tb} mode={mn}"), |d| pk::build_decoder(d, &w, slots, tb, &encp, mode), |p, d| p.free(d));
                }
                c.dev.free(encp);
            }
        }
        w.free(&mut c.dev);
    }
    Ok(())
}

fn granite(c: &mut Ctx) -> Result<(), Error> {
    let Some(b) = blob_or_pack("KXP_GRANITE_BLOB", "KXP_GRANITE_ONNX", "granite", |s, o| granite::pack_onnx(s, o))? else { c.skip("granite", "KXP_GRANITE_BLOB / KXP_GRANITE_ONNX not set"); return Ok(()) };
    for pr in [granite::Precision::F32, granite::Precision::F16Store] {
        let w = granite::Weights::load(&mut c.dev, &b, pr)?;
        for bk in granite::buckets() {
            for taps in [false, true] {
                c.one(format!("granite {} rows={} len={} taps={taps}", pr.name(), bk.rows, bk.len), |d| granite::build(d, &w, bk, taps), |p, d| p.free(d));
            }
        }
        w.free(&mut c.dev);
    }
    Ok(())
}

fn vad(c: &mut Ctx) -> Result<(), Error> {
    let Some(b) = blob_or_pack("KXP_VAD_BLOB", "KXP_VAD_CHECKPOINT", "vad", |s, o| pa::pack(s, o))? else { c.skip("vad", "KXP_VAD_BLOB / KXP_VAD_CHECKPOINT not set"); return Ok(()) };
    let w = pa::Weights::load(&mut c.dev, &b)?;
    // production batch, and the 8-chunk batch of the batch-invariance test
    for batch in [pa::BATCH, 8] {
        for taps in [false, true] {
            c.one(format!("vad batch={batch} taps={taps}"), |d| pa::build(d, &w, batch, taps), |p, d| p.free(d));
        }
    }
    w.free(&mut c.dev);
    Ok(())
}

fn main() {
    let dump = env("SPIRIVIA_DUMP_OPS").expect("SPIRIVIA_DUMP_OPS (the dump file) must be set");
    let cache = env("KXP_CACHE").expect("KXP_CACHE (a private pipeline cache dir) must be set");
    std::fs::create_dir_all(&cache).expect("cache dir");
    let dev = Device::open(DeviceOptions { validation: false, cache_dir: Some(cache) }).expect("device");
    let only = std::env::var("KXP_ONLY").ok().map(|s| s.split(',').map(str::to_string).collect());
    let mut c = Ctx { dev, dump, n: 0, failed: vec![], fatal: false, skipped: vec![], only };
    if c.want("probe") { c.one("probe battery".into(), spirivia_infer::probe::program, prog_free); }
    let models: [(&str, fn(&mut Ctx) -> Result<(), Error>); 7] = [("whisper", whisper), ("w2v", w2v), ("r293", r293), ("nemotron", nemotron), ("parakeet", parakeet), ("granite", granite), ("vad", vad)];
    for (m, f) in models {
        if !c.want(m) { continue; }
        let t = std::time::Instant::now();
        let n0 = c.n;
        if let Err(e) = f(&mut c) { eprintln!("FATAL {m}: {e}"); c.fatal = true; }
        eprintln!("{m}: {} programs built in {:.1} s", c.n - n0, t.elapsed().as_secs_f64());
    }
    eprintln!("{} programs built; {} skipped; {} failed", c.n, c.skipped.len(), c.failed.len());
    for s in &c.skipped { eprintln!("  skipped {s}"); }
    for f in &c.failed { eprintln!("  failed {f}"); }
    // a refused build is part of the baseline (recorded in the dump); a model that could not load is not
    if c.fatal { std::process::exit(1); }
}
