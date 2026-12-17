//! spirivia-infer: bench and verify on the same engine the worker uses.
//!
//!   spirivia-infer facts                         device facts, heap budgets
//!   spirivia-infer verify [--cache DIR] [--probe-dir DIR] [--blob FILE] [--validate]
//!                                                warm-up battery + gate, pipeline binaries, blob hashes
//!   spirivia-infer pack-w2v SAFETENSORS BLOB      pack the wav2vec2 checkpoint into a weight blob
//!   spirivia-infer pack-w2v-en PTH BLOB            pack torchaudio's en wav2vec2 (base 960h) into a weight blob
//!   spirivia-infer align --blob BLOB --req REQ.json [--precision f16|split] [--batch N] [--out OUT.json] [--validate]
//!                                                whisperx align (pt) with wav2vec2 emissions on the GPU;
//!                                                REQ is the generator's align fixture shape (audio .f32
//!                                                beside it, segments and spans as IEEE bits)
//!   spirivia-infer bench [--rounds N] [--json FILE]
//!                                                the core's measured decisions: K1 vs K2 at encoder
//!                                                shapes, K1/K2 vs K3 at decoder row counts, K3 f16 vs
//!                                                int8 at the logits shape, residence (GTT vs carve-out)
//!
//! Every program is calibrated first (each op alone, timestamps read) and runs in slices of at most
//! 16 ms of GPU time; any slice over 50 ms aborts the run.
//!   spirivia-infer pack-resnet <model.onnx> <out.blob>
//!                                                pack the production resnet293 ONNX into a weight blob
//!   spirivia-infer embed --blob FILE [--batch N] [--cache DIR] [--validate] (--req REQ.json --out OUT.f32)...
//!                                                resnet293 embeddings of every window of each request
//!                                                ({"wave": 16 kHz f32 file, "windows": [[i0, i1], ...]}),
//!                                                one resident engine for all requests; OUT holds per
//!                                                window 256 L2-normalised f32 then 256 raw (NaN when the
//!                                                window has no frame); one JSON line of accounting each
//!   spirivia-infer pack-nemotron <model.safetensors> <out.blob>
//!   spirivia-infer diarize --blob FILE [--precision fma|fmatiled|split] [--validate] [--slots N] [--logits F32FILE] [--json FILE] <wav>...
//!                                                Nemotron-3-Diarization on the GPU, one file at a time
//!                                                (or side by side with --slots), segments as diarize.py
//!   spirivia-infer pack-parakeet <model.safetensors> <out.blob>
//!   spirivia-infer transcribe --blob FILE --tokenizer tokenizer.json [--precision fma|split|f16w]
//!                  [--attention full|local] [--slots N] [--validate] [--json FILE] <wav>...
//!                                                Parakeet-TDT-0.6b-v3: tokens (frame, duration) and words
//!   spirivia-infer pack-granite <model.onnx|export.safetensors> <out.blob>
//!                                                granite weight blob from tools/granite_ref.py export
//!   spirivia-infer granite-embed --blob B --model-dir M --in texts.json --out vecs.f32 [--batch N]
//!                     [--one] [--precision f16|f32] [--cache DIR] [--validate]
//!                                                embed a JSON list of texts (CLS + L2, as spirivia-embed);
//!                                                --one embeds them one call per text (the query lane);
//!                                                prints CPU-s (load, warm-up, work) and GPU-s
//!   spirivia-infer pack-granite-lm <model dir> <out.blob>
//!                                                granite-4.2-3b int8 blob from the HF checkpoint shards
//!   spirivia-infer granite-lm --blob B --model-dir M --in IN.jsonl --out OUT.jsonl [--dec k3i8|k15]
//!                     [--max-new N] [--steps] [--cache DIR] [--validate]
//!                                                greedy generation per line of IN ({"id", "messages":
//!                                                [[role, content], ...]} or {"id", "ids"}, optional
//!                                                "forced" ids: teacher forcing); OUT gets the prompt ids,
//!                                                tokens, text, per-step top-5 logits with --steps and the
//!                                                cost per line; stdout only accounting

use spirivia_infer::ops::{self, GemmKernel};
use spirivia_infer::plan::{Builder, Kind, Program, DEFAULT_SLICE_MS};
use spirivia_infer::vk::*;
use spirivia_infer::{blob, probe, Error};
use std::path::PathBuf;

fn arg(args: &[String], k: &str) -> Option<String> { args.iter().position(|a| a == k).and_then(|i| args.get(i + 1).cloned()) }

fn cpu_s() -> f64 {
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
    let t = |v: libc::timeval| v.tv_sec as f64 + v.tv_usec as f64 * 1e-6;
    t(ru.ru_utime) + t(ru.ru_stime)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let r = match args.get(1).map(|s| s.as_str()) {
        Some("facts") => facts(),
        Some("verify") => verify(&args),
        Some("bench") => bench(&args),
        Some("whisper") => whisper(&args),
        Some("align") => align_cmd(&args),
        Some("pack-w2v") => pack_w2v(&args),
        Some("pack-w2v-en") => pack_w2v_en(&args),
        Some("pack-resnet") => pack_resnet(&args),
        Some("embed") => embed(&args),
        Some("pack-nemotron") => pack_nemotron(&args),
        Some("diarize") => diarize(&args),
        Some("pack-parakeet") => pack_parakeet(&args),
        Some("transcribe") => transcribe(&args),
        Some("pack-granite") => pack_granite(&args),
        Some("granite-embed") => granite_embed(&args),
        Some("pack-granite-lm") => pack_granite_lm(&args),
        Some("granite-lm") => granite_lm(&args),
        Some("pack-qwen-tts") => pack_qwen_tts(&args),
        Some("qwen-tts") => qwen_tts(&args),
        Some("pack-qwen-codec") => pack_qwen_codec(&args),
        Some("qwen-codec") => qwen_codec(&args),
        Some("qwen-say") => qwen_say(&args),
        _ => { eprintln!("usage: spirivia-infer facts | verify [--cache DIR] [--probe-dir DIR] [--blob FILE] [--validate] | bench [--rounds N] [--json FILE] | pack-w2v SAFETENSORS BLOB | pack-w2v-en PTH BLOB | align --blob BLOB --req REQ.json [--precision f16|split] [--batch N] [--out OUT.json] [--validate]"); std::process::exit(2) }
    };
    if let Err(e) = r { eprintln!("error: {e}"); std::process::exit(1); }
}

fn facts() -> Result<(), Error> {
    let dev = Device::open(DeviceOptions::default())?;
    println!("{:#?}", dev.facts());
    for (i, (b, u)) in dev.heap_budget().iter().enumerate() { println!("heap {i}: budget {} MiB, usage {} MiB", b >> 20, u >> 20); }
    Ok(())
}

fn verify(args: &[String]) -> Result<(), Error> {
    let validate = args.iter().any(|a| a == "--validate");
    let cache = arg(args, "--cache").map(PathBuf::from);
    let mut dev = Device::open(DeviceOptions { validation: validate, cache_dir: cache })?;
    let t0 = cpu_s();
    let rep = probe::run(&mut dev)?;
    let cpu = cpu_s() - t0;
    println!("backend {}", rep.backend.stamp());
    for (f, d) in &rep.families { println!("  {f:<14} {}", &blake3::Hash::from(*d).to_hex()[..16]); }
    println!("battery digest {} (gpu {:.3} ms, max slice {:.3} ms, cpu {:.3} s incl. pipeline creation)", &blake3::Hash::from(rep.digest).to_hex()[..16], rep.gpu_s * 1e3, rep.max_slice_ms, cpu);
    if let Some(d) = arg(args, "--probe-dir") { println!("gate: {:?}", probe::gate(&PathBuf::from(d), &rep)?); }
    if let Some(b) = arg(args, "--blob") {
        let bl = blob::Blob::open(&PathBuf::from(&b))?;
        bl.verify()?;
        println!("blob {b}: {} entries, index {}", bl.entries.len(), &blake3::Hash::from(bl.index_hash).to_hex()[..16]);
    }
    if validate {
        let m = dev.take_messages();
        if !m.is_empty() { for x in &m { eprintln!("{x}"); } return Err(Error::Vulkan(format!("{} validation messages", m.len()))); }
        println!("validation: clean");
    }
    Ok(())
}

struct Bench { dev: Device, rounds: usize, rows: Vec<serde_json::Value> }

impl Bench {
    /// Calibrate every program of a group, then run them round-robin (`rounds` times each), so that
    /// contention from other GPU users spreads over all variants alike. Reports the best and the median
    /// GPU time per run (timestamps include time the queue was preempted by other contexts) and the
    /// process CPU time per run.
    fn group(&mut self, items: Vec<(String, Program, f64, f64)>) -> Result<(), Error> {
        let mut items = items;
        for it in items.iter_mut() { it.1.calibrate(&mut self.dev, DEFAULT_SLICE_MS)?; }
        let n = items.len();
        let mut g = vec![Vec::new(); n];
        let mut cpu = vec![0.0; n];
        for _ in 0..self.rounds {
            for (i, it) in items.iter().enumerate() {
                let c0 = cpu_s();
                g[i].push(it.1.run(&mut self.dev)?.gpu_s);
                cpu[i] += cpu_s() - c0;
            }
        }
        for (i, (name, p, flops, bytes)) in items.into_iter().enumerate() {
            let mut v = g[i].clone();
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let (best, med) = (v[0], v[v.len() / 2]);
            let c = cpu[i] / self.rounds as f64;
            println!("{name:<40} best {:>8.3} ms  med {:>8.3} ms  {:>7.1} GFLOP/s {:>6.1} GB/s  cpu {:>6.3} ms  slices {}",
                best * 1e3, med * 1e3, flops / best / 1e9, bytes / best / 1e9, c * 1e3, p.slices.len());
            self.rows.push(serde_json::json!({ "name": name, "best_ms": best * 1e3, "median_ms": med * 1e3, "gflops": flops / best / 1e9, "gbps": bytes / best / 1e9, "cpu_ms": c * 1e3, "slices": p.slices.len() }));
            p.free(&mut self.dev);
        }
        Ok(())
    }
}

fn fill(dev: &mut Device, p: &Program, t: u32, bytes: u64, seed: u64) -> Result<(), Error> {
    let mut s = seed;
    let v: Vec<u8> = (0..bytes / 2).flat_map(|_| { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); spirivia_infer::f16_bits(((s >> 40) as f32 / 16777216.0 - 0.5) * 0.2).to_le_bytes() }).collect();
    p.write(dev, t, 0, &v)
}

fn gemm_prog(dev: &mut Device, k: GemmKernel, m: u32, n: u32, kk: u32, tiled: bool) -> Result<Program, Error> {
    let mut b = Builder::new().aligned_for(dev);
    let ta = b.tensor("a", Kind::Input, (m * kk * 2) as u64);
    let wb = if tiled { (n.div_ceil(16) * kk.div_ceil(16) * 512) as u64 } else { (n * kk * 2) as u64 };
    let tw = b.tensor("w", Kind::Weight, wb);
    let tc = b.tensor("c", Kind::Intermediate, (m * n * 2) as u64);
    let tz = b.tensor("sink", Kind::Output, 16);
    let p = GemmFmaPush { M: m, N: n, K: kk, lda: kk, ldb: kk, ldc: n, ldr: n, sa: 0, sb: 0, sc: 0, sr: 0, alpha: 1.0 };
    ops::forced::gemm(&mut b, "gemm", k, p, 1, ta, tw, tc, None, None)?;
    // keep the output alive: copy 16 bytes of it out
    ops::forced::probe(&mut b, "sink", ProbeSpec { MODE: 1 }, 1, 1, Some(tc), tz, 0)?;
    let prog = b.finish(dev)?;
    fill(dev, &prog, ta, (m * kk * 2) as u64, 1)?;
    fill(dev, &prog, tw, wb, 2)?;
    Ok(prog)
}

fn gemv_prog(dev: &mut Device, rows: u32, n: u32, k: u32, i8w: bool) -> Result<Program, Error> {
    let mut b = Builder::new().aligned_for(dev);
    let tx = b.tensor("x", Kind::Input, (rows * k * 2) as u64);
    let tw = b.tensor("w", Kind::Weight, (n * k * if i8w { 1 } else { 2 }) as u64);
    let ts = i8w.then(|| b.tensor("s", Kind::Weight, (n * 4) as u64));
    let ty = b.tensor("y", Kind::Output, (rows * n * 2) as u64);
    let rmax = rows.next_power_of_two().max(8);
    ops::forced::gemv(&mut b, "gemv", GemvRowsSpec { W_F32: false, WG_X: 256, SG: 64, HW: 64, RMAX: rmax, ACT: 0, HAS_BIAS: false, HAS_RES: false, RES_FIRST: false, OUT_F32: false, RES_F32: false, X_F32: false, W_I8: i8w },
        GemvRowsPush { R: rows, N: n, K: k, ldx: k, ldy: n, ldr: 0, alpha: 1.0 }, tx, tw, ty, None, None, ts)?;
    let p = b.finish(dev)?;
    fill(dev, &p, tx, (rows * k * 2) as u64, 3)?;
    fill(dev, &p, tw, (n * k * if i8w { 1 } else { 2 }) as u64, 4)?;
    if let Some(t) = ts { p.write(dev, t, 0, &vec![0u8; (n * 4) as usize])?; }
    Ok(p)
}

fn wmma_cfg(wm: u32, wn: u32, parts: u32, tiled: bool) -> GemmKernel { GemmKernel::Wmma(GemmWmmaSpec { WG_X: 32 * parts, SG: 32, WM: wm, WN: wn, PARTS: parts, ACT: 0, HAS_BIAS: false, HAS_RES: false, RES_FIRST: false, OUT_F32: false, RES_F32: false, B_TILED: tiled }) }
fn blk(wm: u32, wn: u32, sgm: u32, sgn: u32) -> GemmKernel { blk_k(wm, wn, sgm, sgn, 2) }
fn blk_k(wm: u32, wn: u32, sgm: u32, sgn: u32, ks: u32) -> GemmKernel { GemmKernel::WmmaBlk(GemmWmmaBlkSpec { WG_X: 32 * sgm * sgn, SG: 32, WM: wm, WN: wn, SGM: sgm, SGN: sgn, ACT: 0, HAS_BIAS: false, HAS_RES: false, RES_FIRST: false, OUT_F32: false, RES_F32: false, KSTEPS: ks, A_SPLIT: false, B_SPLIT: false, DIRECT_C: false, EPI8: false, A_CONV: false }) }
fn wmma(parts: u32) -> GemmKernel { GemmKernel::Wmma(GemmWmmaSpec { WG_X: 32 * parts, SG: 32, WM: 2, WN: 2, PARTS: parts, ACT: 0, HAS_BIAS: false, HAS_RES: false, RES_FIRST: false, OUT_F32: false, RES_F32: false, B_TILED: false }) }
fn wmma_t(parts: u32) -> GemmKernel { match wmma(parts) { GemmKernel::Wmma(s) => GemmKernel::Wmma(GemmWmmaSpec { B_TILED: true, ..s }), k => k } }
fn fma(tm: u32, tn: u32) -> GemmKernel { GemmKernel::Fma(GemmFmaSpec { GT: 0, TM: tm, TN: tn, PARTS: 1, ACT: 0, HAS_BIAS: false, HAS_RES: false, RES_FIRST: false, OUT_F32: false, RES_F32: false, A_F32: false, B_F32: false }) }

fn bench(args: &[String]) -> Result<(), Error> {
    let rounds: usize = arg(args, "--rounds").and_then(|s| s.parse().ok()).unwrap_or(5);
    let dev = Device::open(DeviceOptions::default())?;
    println!("device {} ({}), compute queue family {}, LOW priority {}", dev.facts().name, dev.facts().driver_info, dev.facts().queue_family, dev.facts().global_priority_low);
    let mut b = Bench { dev, rounds, rows: vec![] };
    let only = arg(args, "--only");
    let on = |sec: &str| only.as_deref().map(|o| o.split(',').any(|x| x == sec)).unwrap_or(true);

    // residence: K13 stream_read, GTT vs the carve-out (64 MiB in the carve-out: it is shared with the
    // display; the budget is checked first), sizes grown from small
    if on("residence") {
    println!("-- residence (K13 stream_read, best of {rounds})");
    let budget = b.dev.heap_budget();
    for &(res, mb) in &[(Residence::Gtt, 16u64), (Residence::Gtt, 256), (Residence::Carveout, 16), (Residence::Carveout, 64)] {
        if res == Residence::Carveout {
            let dl = b.dev.facts().residence_types.iter().find(|r| r.0 == Residence::Carveout).map(|r| r.1);
            let heap = dl.map(|t| b.dev.facts().memory_types[t as usize].1 as usize).unwrap_or(0);
            let (bud, used) = budget.get(heap).copied().unwrap_or((0, 0));
            if bud.saturating_sub(used) < (mb << 20) + (192 << 20) { println!("carve-out {mb} MiB skipped: heap budget {} MiB, used {} MiB", bud >> 20, used >> 20); continue; }
        }
        let gbs = b.dev.probe_read(res, mb << 20, rounds as u32)?;
        println!("stream_read {res:?} {mb} MiB: {gbs:.1} GB/s");
        b.rows.push(serde_json::json!({ "name": format!("stream_read {res:?} {mb}MiB"), "gbps": gbs }));
    }

    }
    // K1 vs K2 at encoder shapes (Whisper turbo d=1280: qkv 3840, fc1 5120; wav2vec2 1024/4096),
    // sizes grown from small
    if on("encoder") {
    println!("-- encoder GEMMs (M = frames of one window)");
    for &(m, n, k) in &[(256u32, 1280u32, 1280u32), (1500, 1280, 1280), (1500, 3840, 1280), (1500, 5120, 1280), (1500, 1280, 5120), (1499, 4096, 1024)] {
        let fl = 2.0 * (m as f64) * (n as f64) * (k as f64);
        let by = ((m * k + n * k + m * n) * 2) as f64;
        let mut items = Vec::new();
        for (lab, kern, tiled) in [("K1 wmma 2x2 p1", wmma(1), false), ("K1 wmma 2x2 p1 tiled", wmma_t(1), true), ("K1 wmma 2x4 p1 tiled", wmma_cfg(2, 4, 1, true), true),
            ("K1blk 2x2 sg2x2", blk(2, 2, 2, 2), false), ("K1blk 4x2 sg2x2", blk(4, 2, 2, 2), false), ("K1blk 2x4 sg2x2", blk(2, 4, 2, 2), false),
            ("K1blk 2x2 sg4x2", blk(2, 2, 4, 2), false), ("K1blk 2x2 sg2x2 ks4", blk_k(2, 2, 2, 2, 4), false), ("K1blk 2x2 sg4x2 ks4", blk_k(2, 2, 4, 2, 4), false), ("K1blk 2x2 sg4x2 ks1", blk_k(2, 2, 4, 2, 1), false), ("K1blk 2x2 sg2x4", blk(2, 2, 2, 4), false), ("K1blk 4x4 sg1x2", blk(4, 4, 1, 2), false),
            ("K2 fma 4x4", fma(4, 4), false)] {
            let p = gemm_prog(&mut b.dev, kern, m, n, k, tiled)?;
            items.push((format!("{lab} {m}x{n}x{k}"), p, fl, by));
        }
        b.group(items)?;
    }

    }
    // decoder row counts: K1/K2 GEMM vs K3 GEMV (Whisper decoder 1280 x 1280; beam 5 x windows)
    if on("decoder") {
    println!("-- decoder rows (N = K = 1280)");
    for &rows in &[1u32, 5, 10, 20, 40] {
        let (n, k) = (1280u32, 1280u32);
        let fl = 2.0 * (rows * n * k) as f64;
        let by = (n * k * 2) as f64;
        let items = vec![
            (format!("K3 gemv f16 R={rows}"), gemv_prog(&mut b.dev, rows, n, k, false)?, fl, by),
            (format!("K1 wmma p4 M={rows}"), gemm_prog(&mut b.dev, wmma(4), rows, n, k, false)?, fl, by),
            (format!("K2 fma 1x2 M={rows}"), gemm_prog(&mut b.dev, fma(1, 2), rows, n, k, false)?, fl, by),
            (format!("K1blk 1x2 sg1x4 M={rows}"), gemm_prog(&mut b.dev, blk(1, 2, 1, 4), rows, n, k, false)?, fl, by),
            (format!("K1blk 2x2 sg1x4 M={rows}"), gemm_prog(&mut b.dev, blk(2, 2, 1, 4), rows, n, k, false)?, fl, by),
        ];
        b.group(items)?;
    }

    }
    // logits: 51866 x 1280, f16 vs int8 weights (the int8 Precision)
    if on("logits") {
    println!("-- logits (N = 51866, K = 1280)");
    for &rows in &[5u32, 40] {
        let fl = 2.0 * rows as f64 * 51866.0 * 1280.0;
        let mut items = Vec::new();
        for i8w in [false, true] {
            items.push((format!("K3 logits {} R={rows}", if i8w { "int8" } else { "f16" }), gemv_prog(&mut b.dev, rows, 51866, 1280, i8w)?, fl, 51866.0 * 1280.0 * if i8w { 1.0 } else { 2.0 }));
        }
        items.push((format!("K1blk logits 2x2 sg1x4 M={rows}"), gemm_prog(&mut b.dev, blk(2, 2, 1, 4), rows, 51866, 1280, false)?, fl, 51866.0 * 1280.0 * 2.0));
        b.group(items)?;
    }
    }
    if let Some(f) = arg(args, "--json") { std::fs::write(f, serde_json::to_vec_pretty(&b.rows).unwrap())?; }
    Ok(())
}

/// spirivia-infer whisper --model DIR --cache DIR --pcm F --windows F --out F [--lang pt|auto] [--dec k3|k1blk]
///   [--first N] [--skip N] [--fallback] [--validate] [--slice-ms X]
/// Decodes the windows, writes tokens/scores/text per window and the run's CPU and GPU seconds.
fn whisper(args: &[String]) -> Result<(), Error> {
    use spirivia_infer::models::whisper::*;
    let t_proc = cpu_s();
    let wall = std::time::Instant::now();
    let need = |k: &str| arg(args, k).ok_or_else(|| Error::Input(format!("missing {k}")));
    let model = PathBuf::from(need("--model")?);
    let cache = PathBuf::from(need("--cache")?);
    let pcm = read_pcm(&PathBuf::from(need("--pcm")?))?;
    let mut wins = read_windows(&PathBuf::from(need("--windows")?))?;
    let skip: usize = arg(args, "--skip").and_then(|s| s.parse().ok()).unwrap_or(0);
    wins = wins.into_iter().skip(skip).collect();
    if let Some(n) = arg(args, "--first").and_then(|s| s.parse::<usize>().ok()) { wins.truncate(n); }
    let kern = match arg(args, "--dec").as_deref() { Some("k1blk") => DecKernel::Blk, Some("k3") => DecKernel::Gemv, None => spirivia_infer::models::whisper::DEFAULT_DEC, Some(k) => return Err(Error::Input(format!("--dec {k} (k3 or k1blk)"))) };
    let validate = args.iter().any(|a| a == "--validate");
    let mut dev = Device::open(DeviceOptions { validation: validate, cache_dir: Some(cache.join("pipelines")) })?;
    let mut w = Whisper::load(&mut dev, &model, &cache, kern)?;
    if let Some(x) = arg(args, "--slice-ms").and_then(|s| s.parse().ok()) { w.slice_ms = x; }
    let lang = match arg(args, "--lang").as_deref() { None | Some("auto") => Lang::Auto, Some(c) => Lang::Token(*w.tokens.lang.get(c).ok_or_else(|| Error::Input(format!("language {c}")))?) };
    let opts = if args.iter().any(|a| a == "--fallback") { Decode::with_fallback() } else { Decode::whisperx_default() };
    let t_loaded = cpu_s();
    let mut out = Vec::new();
    let lang_id = w.transcribe(&mut dev, &pcm, &wins, lang, &opts, |i, o| {
        eprintln!("window {}: {} tokens, cpu {:.3} s gpu {:.3} s", i + skip, o.tokens.len(), o.cost.cpu_s, o.cost.gpu_s);
        out.push(serde_json::json!({"window": [o.window.0, o.window.1], "tokens": o.tokens, "score": o.score, "text": o.text, "temperature": o.temperature, "avg_logprob": o.avg_logprob, "compression_ratio": o.compression_ratio, "cpu_s": o.cost.cpu_s, "gpu_s": o.cost.gpu_s}));
    })?;
    let backend = w.backend(&dev, &opts);
    let msgs = if validate { dev.take_messages() } else { vec![] };
    let res = serde_json::json!({"windows": out, "lang": lang_id, "backend": backend.hex(), "cpu_s_load": t_loaded - t_proc, "cpu_s_decode": cpu_s() - t_loaded, "gpu_s": w.gpu_s, "max_slice_ms": w.max_slice_ms, "wall_s": wall.elapsed().as_secs_f64(), "validation_messages": msgs.len()});
    std::fs::write(need("--out")?, serde_json::to_vec_pretty(&res).unwrap())?;
    eprintln!("lang {lang_id} backend {} cpu load {:.2} s decode {:.2} s gpu {:.2} s max slice {:.2} ms wall {:.1} s validation msgs {}", &backend.hex()[..16], t_loaded - t_proc, cpu_s() - t_loaded, w.gpu_s, w.max_slice_ms, wall.elapsed().as_secs_f64(), msgs.len());
    for m in msgs.iter().take(5) { eprintln!("{m}"); }
    w.free(&mut dev);
    Ok(())
}

fn pack_w2v(args: &[String]) -> Result<(), Error> {
    let (src, dst) = (args.get(2).ok_or_else(|| Error::Input("SAFETENSORS".into()))?, args.get(3).ok_or_else(|| Error::Input("BLOB".into()))?);
    let e = spirivia_infer::models::wav2vec2::pack(&PathBuf::from(src), &PathBuf::from(dst))?;
    println!("packed {} entries into {dst}", e.len());
    Ok(())
}

fn pack_w2v_en(args: &[String]) -> Result<(), Error> {
    let (src, dst) = (args.get(2).ok_or_else(|| Error::Input("PTH".into()))?, args.get(3).ok_or_else(|| Error::Input("BLOB".into()))?);
    let e = spirivia_infer::models::wav2vec2::pack_torchaudio(&PathBuf::from(src), &PathBuf::from(dst))?;
    println!("packed {} entries into {dst}", e.len());
    Ok(())
}

fn bits(v: &serde_json::Value) -> Option<f64> { v.as_str().and_then(|s| u64::from_str_radix(s, 16).ok()).map(f64::from_bits) }
fn bits_s(x: Option<f64>) -> serde_json::Value { x.map(|v| serde_json::Value::String(format!("{:016x}", v.to_bits()))).unwrap_or(serde_json::Value::Null) }

/// One whole align request: load weights, emissions on the GPU for every runnable segment, the
/// whisperx host half, write the result (floats as IEEE bits). Prints audio seconds, GPU seconds
/// (timestamps) and this process's CPU seconds (getrusage), split into load and work.
fn align_cmd(args: &[String]) -> Result<(), Error> {
    use spirivia_infer::models::{align, wav2vec2 as w2v};
    let c_start = cpu_s();
    let w_start = std::time::Instant::now();
    let req_p = PathBuf::from(arg(args, "--req").ok_or_else(|| Error::Input("--req".into()))?);
    let blob_p = PathBuf::from(arg(args, "--blob").ok_or_else(|| Error::Input("--blob".into()))?);
    let batch: u32 = arg(args, "--batch").and_then(|s| s.parse().ok()).unwrap_or(4);
    let doc: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&req_p)?).map_err(|e| Error::Input(e.to_string()))?;
    let audio_p = req_p.with_extension("f32");
    let raw = std::fs::read(&audio_p)?;
    let audio: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let dict: align::Dict = doc["dictionary"].as_object().ok_or_else(|| Error::Input("dictionary".into()))?.iter().map(|(k, v)| (k.clone(), v.as_i64().unwrap_or(-1))).collect();
    let segs: Vec<align::SegIn> = doc["segments_in"].as_array().ok_or_else(|| Error::Input("segments_in".into()))?.iter()
        .map(|s| align::SegIn { start: bits(&s["start"]).unwrap_or(0.0), end: bits(&s["end"]).unwrap_or(0.0), text: s["text"].as_str().unwrap_or("").into() }).collect();
    let spans: Vec<Vec<(usize, usize)>> = doc["sentence_spans"].as_array().ok_or_else(|| Error::Input("sentence_spans".into()))?.iter()
        .map(|ss| ss.as_array().map(|a| a.iter().map(|p| (p[0].as_u64().unwrap_or(0) as usize, p[1].as_u64().unwrap_or(0) as usize)).collect()).unwrap_or_default()).collect();
    let mut dev = Device::open(DeviceOptions { validation: args.iter().any(|a| a == "--validate"), cache_dir: arg(args, "--cache").map(PathBuf::from) })?;
    let blob = blob::Blob::open(&blob_p)?;
    let precision = if arg(args, "--precision").as_deref() == Some("f16") { w2v::Precision::F16Store } else { w2v::Precision::F32Split };
    let mut eng = w2v::Wav2Vec2::new(w2v::Weights::load(&mut dev, &blob, precision)?, w2v::SLICE_MS);
    let c_load = cpu_s() - c_start;
    let preps = align::prepare(&segs, &dict, audio.len());
    let waves: Vec<(usize, Vec<f32>)> = preps.iter().enumerate().filter_map(|(i, p)| match p { align::Prep::Run { f1, f2, .. } => Some((i, align::wave(&audio, *f1, *f2))), _ => None }).collect();
    let refs: Vec<&[f32]> = waves.iter().map(|(_, w)| w.as_slice()).collect();
    // warm-up (a resident worker pays it once per bucket): build and calibrate the programs
    let cw = cpu_s();
    let gw = std::time::Instant::now();
    let buckets: Vec<_> = { let mut v: Vec<_> = w2v::Wav2Vec2::schedule(&refs.iter().map(|r| r.len()).collect::<Vec<_>>(), batch)?.into_iter().map(|(b, _)| b).collect(); v.sort(); v.dedup(); v };
    eng.warm(&mut dev, &buckets)?;
    let c_warm = cpu_s() - cw;
    let wall_warm = gw.elapsed().as_secs_f64();
    let c0 = cpu_s();
    let w0 = std::time::Instant::now();
    let em = eng.emissions(&mut dev, &refs, batch)?;
    let wall_em = w0.elapsed().as_secs_f64();
    let c_em = cpu_s() - c0;
    let mut ems: Vec<Option<align::Emission>> = vec![None; preps.len()];
    for ((i, _), e) in waves.iter().zip(em) { ems[*i] = Some(align::Emission { frames: e.len() / eng.weights.arch.vocab as usize, vocab: eng.weights.arch.vocab as usize, data: e }); }
    let c1 = cpu_s();
    let res = align::align(&segs, &spans, &dict, &preps, &ems);
    let c_host = cpu_s() - c1;
    let backend = eng.backend(&dev).stamp();
    let gpu = eng.gpu_s;
    if args.iter().any(|a| a == "--validate") {
        let m = dev.take_messages();
        if !m.is_empty() { for x in &m { eprintln!("{x}"); } return Err(Error::Vulkan(format!("{} validation messages", m.len()))); }
    }
    eng.free(&mut dev);
    let word = |w: &align::Word| serde_json::json!({ "word": w.word, "start": bits_s(w.start), "end": bits_s(w.end), "score": bits_s(w.score) });
    let out = match res {
        Ok(a) => serde_json::json!({
            "segments_out": a.segments.iter().map(|s| serde_json::json!({ "text": s.text, "start": bits_s(Some(s.start)), "end": bits_s(Some(s.end)), "words": s.words.iter().map(word).collect::<Vec<_>>() })).collect::<Vec<_>>(),
            "word_segments": a.word_segments.iter().map(word).collect::<Vec<_>>(),
        }),
        // whisperx raised: the lab keeps the raw segments for the whole file
        Err(e) => serde_json::json!({ "error": e.to_string() }),
    };
    let audio_s = audio.len() as f64 / 16000.0;
    let stats = serde_json::json!({ "audio_s": audio_s, "segments": refs.len(), "buckets": buckets.len(), "gpu_s": gpu, "cpu_load_s": c_load, "cpu_warm_s": c_warm, "wall_warm_s": wall_warm, "cpu_emissions_s": c_em, "wall_emissions_s": wall_em, "cpu_host_align_s": c_host, "precision": format!("{precision:?}"),
        "cpu_total_s": cpu_s() - c_start, "wall_s": w_start.elapsed().as_secs_f64(), "backend": backend });
    if let Some(o) = arg(args, "--out") { std::fs::write(o, serde_json::to_string(&serde_json::json!({ "result": out, "stats": stats })).map_err(|e| Error::Input(e.to_string()))?)?; }
    println!("{stats}");
    Ok(())
}

fn pack_resnet(args: &[String]) -> Result<(), Error> {
    let (src, dst) = (args.get(2).ok_or_else(|| Error::Input("onnx path".into()))?, args.get(3).ok_or_else(|| Error::Input("out path".into()))?);
    let e = spirivia_infer::models::resnet293::pack(&PathBuf::from(src), &PathBuf::from(dst))?;
    let b = blob::Blob::open(&PathBuf::from(dst))?;
    println!("packed {} entries, {} MiB, index {}", e.len(), e.iter().map(|x| x.len).sum::<u64>() >> 20, &blake3::Hash::from(b.index_hash).to_hex()[..16]);
    Ok(())
}

fn embed(args: &[String]) -> Result<(), Error> {
    use spirivia_infer::models::resnet293::{Resnet293, Weights, SLICE_MS};
    let c0 = cpu_s();
    let validate = args.iter().any(|a| a == "--validate");
    let batch: u32 = arg(args, "--batch").and_then(|s| s.parse().ok()).unwrap_or(4);
    let mut dev = Device::open(DeviceOptions { validation: validate, cache_dir: arg(args, "--cache").map(PathBuf::from) })?;
    let c_open = cpu_s();
    let b = blob::Blob::open(&PathBuf::from(arg(args, "--blob").ok_or_else(|| Error::Input("--blob".into()))?))?;
    let w = Weights::load(&mut dev, &b)?;
    let mut eng = Resnet293::new(w, SLICE_MS);
    let c_load = cpu_s();
    eprintln!("{}", serde_json::json!({"event": "ready", "open_cpu_s": c_open - c0, "load_cpu_s": c_load - c_open}));
    let reqs: Vec<&String> = args.iter().enumerate().filter(|(i, a)| *a == "--req" && *i + 1 < args.len()).map(|(i, _)| &args[i + 1]).collect();
    let outs: Vec<&String> = args.iter().enumerate().filter(|(i, a)| *a == "--out" && *i + 1 < args.len()).map(|(i, _)| &args[i + 1]).collect();
    if reqs.len() != outs.len() || reqs.is_empty() { return Err(Error::Input("one --out per --req".into())); }
    for (rq, out) in reqs.iter().zip(&outs) {
        let c1 = cpu_s();
        let g1 = eng.gpu_s;
        let f1 = eng.fbank_s;
        let j: serde_json::Value = serde_json::from_slice(&std::fs::read(rq)?).map_err(|e| Error::Input(e.to_string()))?;
        let wave: Vec<f32> = std::fs::read(j["wave"].as_str().ok_or_else(|| Error::Input("wave".into()))?)?.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let wins: Vec<(usize, usize)> = j["windows"].as_array().ok_or_else(|| Error::Input("windows".into()))?.iter()
            .map(|w| (w[0].as_u64().unwrap_or(0) as usize, w[1].as_u64().unwrap_or(0) as usize)).collect();
        let sl: Vec<&[f32]> = wins.iter().map(|&(a, z)| &wave[a.min(wave.len())..z.min(wave.len()).max(a.min(wave.len()))]).collect();
        let r = eng.embed(&mut dev, &sl, batch)?;
        let mut bytes = Vec::with_capacity(r.len() * 2048);
        for e in &r {
            match e {
                Some(e) => { for v in e.norm.iter().chain(&e.raw) { bytes.extend_from_slice(&v.to_le_bytes()); } }
                None => { for _ in 0..512 { bytes.extend_from_slice(&f32::NAN.to_le_bytes()); } }
            }
        }
        std::fs::write(out, &bytes)?;
        let audio_s: f64 = sl.iter().map(|s| s.len() as f64 / 16000.0).sum();
        println!("{}", serde_json::json!({"req": rq, "windows": r.len(), "audio_s": audio_s, "cpu_s": cpu_s() - c1, "gpu_s": eng.gpu_s - g1, "fbank_cpu_s": eng.fbank_s - f1}));
    }
    println!("{}", serde_json::json!({"event": "done", "total_cpu_s": cpu_s() - c0, "gpu_s": eng.gpu_s, "backend": eng.backend(&dev).stamp()}));
    if validate {
        let m = dev.take_messages();
        if !m.is_empty() { for x in &m { eprintln!("{x}"); } return Err(Error::Vulkan(format!("{} validation messages", m.len()))); }
    }
    eng.free(&mut dev);
    Ok(())
}

fn pack_nemotron(args: &[String]) -> Result<(), Error> {
    let (src, out) = (args.get(2).ok_or_else(|| Error::Input("pack-nemotron <safetensors> <out>".into()))?, args.get(3).ok_or_else(|| Error::Input("pack-nemotron <safetensors> <out>".into()))?);
    let e = spirivia_infer::models::nemotron::pack(&PathBuf::from(src), &PathBuf::from(out))?;
    println!("{out}: {} entries", e.len());
    Ok(())
}

fn diarize(args: &[String]) -> Result<(), Error> {
    use spirivia_infer::models::nemotron::{self, Nemotron, Precision};
    let t_wall = std::time::Instant::now();
    let c0 = cpu_s();
    let blob_path = arg(args, "--blob").ok_or_else(|| Error::Input("--blob".into()))?;
    let pr = arg(args, "--precision").map(|s| Precision::parse(&s).ok_or_else(|| Error::Input(format!("precision {s}")))).transpose()?.unwrap_or(Precision::F32Fma);
    let slots: u32 = arg(args, "--slots").map(|s| s.parse().unwrap_or(1)).unwrap_or(1);
    let validate = args.iter().any(|a| a == "--validate");
    let mut wavs = Vec::new();
    let mut i = 2;
    while i < args.len() {
        if ["--blob", "--precision", "--slots", "--logits", "--json", "--cache"].contains(&args[i].as_str()) { i += 2; continue; }
        if args[i].starts_with("--") { i += 1; continue; }
        wavs.push(args[i].clone());
        i += 1;
    }
    let mut dev = Device::open(DeviceOptions { validation: validate, cache_dir: arg(args, "--cache").map(PathBuf::from) })?;
    let blob = blob::Blob::open(&PathBuf::from(&blob_path))?;
    let mut m = Nemotron::new(&mut dev, &blob, pr, nemotron::SLICE_MS)?;
    m.warm(&mut dev, &[slots])?;
    let c_ready = cpu_s();
    let w_ready = t_wall.elapsed().as_secs_f64();
    let mut files = Vec::new();
    for w in &wavs { files.push(spirivia_infer::models::read_wav(w)?); }
    let c_read = cpu_s();
    let refs: Vec<&[f32]> = files.iter().map(|f| f.as_slice()).collect();
    let g0 = m.gpu_s;
    let res = if slots == 1 { refs.iter().map(|f| m.diarize(&mut dev, f)).collect::<Result<Vec<_>, _>>()? } else {
        let mut out = Vec::new();
        for grp in refs.chunks(slots as usize) { out.extend(m.diarize_many(&mut dev, grp, slots, &(0..grp.len()).collect::<Vec<_>>())?); }
        out
    };
    let c_work = cpu_s() - c_read;
    let gpu = m.gpu_s - g0;
    let backend = m.backend(&dev);
    let audio: f64 = files.iter().map(|f| f.len() as f64 / 16000.0).sum();
    let mut outs = Vec::new();
    for (w, r) in wavs.iter().zip(&res) {
        let segs: Vec<serde_json::Value> = nemotron::production_order(&r.segments).iter().map(|s| serde_json::json!([s.start_s(), s.end_s(), format!("SPEAKER_{:02}", s.speaker)])).collect();
        outs.push(serde_json::json!({"wav": w, "frames": r.frames, "chunks": r.chunks, "segments": segs}));
    }
    if let Some(lf) = arg(args, "--logits") {
        let b: Vec<u8> = res.iter().flat_map(|r| r.logits.iter().flat_map(|x| x.to_le_bytes())).collect();
        std::fs::write(&lf, b)?;
    }
    let msgs = dev.take_messages();
    m.free(&mut dev);
    let doc = serde_json::json!({
        "backend": backend.hex(), "precision": pr.name(), "slots": slots, "audio_s": audio,
        "cpu_s_ready": c_ready - c0, "wall_s_ready": w_ready, "cpu_s_work": c_work, "gpu_s": gpu, "cpu_s_total": cpu_s() - c0,
        "wall_s": t_wall.elapsed().as_secs_f64(), "validation_messages": msgs.len(), "files": outs,
    });
    if let Some(j) = arg(args, "--json") { std::fs::write(&j, serde_json::to_string(&doc).unwrap())?; }
    eprintln!("diarize: {} files, {audio:.1} audio-s, work cpu {c_work:.3} s, gpu {gpu:.3} s, validation messages {}", wavs.len(), msgs.len());
    if validate && !msgs.is_empty() { for x in &msgs { eprintln!("{x}"); } return Err(Error::Vulkan(format!("{} validation messages", msgs.len()))); }
    Ok(())
}

fn pack_parakeet(args: &[String]) -> Result<(), Error> {
    let (src, out) = (args.get(2).ok_or_else(|| Error::Input("pack-parakeet <safetensors> <out>".into()))?, args.get(3).ok_or_else(|| Error::Input("pack-parakeet <safetensors> <out>".into()))?);
    let e = spirivia_infer::models::parakeet::pack(&PathBuf::from(src), &PathBuf::from(out))?;
    println!("{out}: {} entries", e.len());
    Ok(())
}

fn transcribe(args: &[String]) -> Result<(), Error> {
    use spirivia_infer::models::parakeet::{Attention, Parakeet, Precision, Vocab};
    let t_wall = std::time::Instant::now();
    let c0 = cpu_s();
    let blob_path = arg(args, "--blob").ok_or_else(|| Error::Input("--blob".into()))?;
    let pr = arg(args, "--precision").map(|s| Precision::parse(&s).ok_or_else(|| Error::Input(format!("precision {s}")))).transpose()?.unwrap_or(Precision::F32Fma);
    let slots: u32 = arg(args, "--slots").map(|s| s.parse().unwrap_or(1)).unwrap_or(1);
    let att = match arg(args, "--attention").as_deref() { Some("full") => Some(Attention::Full), Some("local") => Some(Attention::Local), _ => None };
    let validate = args.iter().any(|a| a == "--validate");
    let mut wavs = Vec::new();
    let mut i = 2;
    while i < args.len() {
        if ["--blob", "--precision", "--slots", "--json", "--cache", "--tokenizer", "--attention"].contains(&args[i].as_str()) { i += 2; continue; }
        if args[i].starts_with("--") { i += 1; continue; }
        wavs.push(args[i].clone());
        i += 1;
    }
    let vocab = arg(args, "--tokenizer").map(|t| Vocab::load(&PathBuf::from(t))).transpose()?;
    let mut dev = Device::open(DeviceOptions { validation: validate, cache_dir: arg(args, "--cache").map(PathBuf::from) })?;
    let blob = blob::Blob::open(&PathBuf::from(&blob_path))?;
    let mut m = Parakeet::new(&mut dev, &blob, pr)?;
    m.force_att = att;
    let c_ready = cpu_s();
    let w_ready = t_wall.elapsed().as_secs_f64();
    let mut files = Vec::new();
    for w in &wavs { files.push(spirivia_infer::models::read_wav(w)?); }
    let c_read = cpu_s();
    let refs: Vec<&[f32]> = files.iter().map(|f| f.as_slice()).collect();
    let g0 = m.acc.gpu_s;
    let mut res = Vec::new();
    for grp in refs.chunks(slots as usize) { res.extend(m.transcribe_many(&mut dev, grp, slots, &(0..grp.len()).collect::<Vec<_>>(), vocab.as_ref())?); }
    let c_work = cpu_s() - c_read;
    let gpu = m.acc.gpu_s - g0;
    let backend = m.backend(&dev);
    let (max_slice, submits) = (m.acc.max_slice_ms, m.acc.submits);
    let audio: f64 = files.iter().map(|f| f.len() as f64 / 16000.0).sum();
    let mut outs = Vec::new();
    for (w, r) in wavs.iter().zip(&res) {
        let toks: Vec<serde_json::Value> = r.tokens.iter().map(|t| serde_json::json!([t.id, t.frame, t.dur])).collect();
        let words: Vec<serde_json::Value> = r.words.iter().map(|x| serde_json::json!({"word": x.text, "start": x.start, "end": x.end})).collect();
        outs.push(serde_json::json!({"wav": w, "enc_len": r.enc_len, "tokens": toks, "words": words}));
    }
    let msgs = dev.take_messages();
    m.free(&mut dev);
    let doc = serde_json::json!({
        "backend": backend.hex(), "precision": pr.name(), "slots": slots, "audio_s": audio,
        "cpu_s_ready": c_ready - c0, "wall_s_ready": w_ready, "cpu_s_work": c_work, "gpu_s": gpu, "cpu_s_total": cpu_s() - c0,
        "wall_s": t_wall.elapsed().as_secs_f64(), "validation_messages": msgs.len(), "files": outs, "max_slice_ms": max_slice, "submits": submits,
    });
    if let Some(j) = arg(args, "--json") { std::fs::write(&j, serde_json::to_string(&doc).unwrap())?; }
    eprintln!("max slice {max_slice:.2} ms over {submits} submissions");
    eprintln!("transcribe: {} files, {audio:.1} audio-s, work cpu {c_work:.3} s, gpu {gpu:.3} s, validation messages {}", wavs.len(), msgs.len());
    if validate && !msgs.is_empty() { for x in msgs.iter().take(20) { eprintln!("{x}"); } return Err(Error::Vulkan(format!("{} validation messages", msgs.len()))); }
    Ok(())
}

fn pack_granite(args: &[String]) -> Result<(), Error> {
    let (Some(i), Some(o)) = (args.get(2), args.get(3)) else { return Err(Error::Input("pack-granite <model.onnx|export.safetensors> <out.blob>".into())) };
    let (i, o) = (std::path::Path::new(i), std::path::Path::new(o));
    let e = if i.extension().is_some_and(|x| x == "onnx") { spirivia_infer::models::granite::pack_onnx(i, o)? } else { spirivia_infer::models::granite::pack(i, o)? };
    println!("{} entries, {} MiB", e.len(), e.iter().map(|x| x.len).sum::<u64>() >> 20);
    Ok(())
}

fn granite_embed(args: &[String]) -> Result<(), Error> {
    use spirivia_infer::models::granite::{self, Granite, Weights};
    let need = |k: &str| arg(args, k).ok_or_else(|| Error::Input(format!("granite-embed needs {k}")));
    let t0 = std::time::Instant::now();
    let c0 = cpu_s();
    let texts: Vec<String> = serde_json::from_slice(&std::fs::read(need("--in")?)?).map_err(|e| Error::Input(e.to_string()))?;
    let batch: u32 = arg(args, "--batch").and_then(|s| s.parse().ok()).unwrap_or(4);
    let one = args.iter().any(|a| a == "--one");
    let mut dev = Device::open(DeviceOptions { validation: args.iter().any(|a| a == "--validate"), cache_dir: arg(args, "--cache").map(PathBuf::from) })?;
    let blob = blob::Blob::open(std::path::Path::new(&need("--blob")?))?;
    let pr = granite::Precision::parse(&arg(args, "--precision").unwrap_or_else(|| "f32".into())).ok_or_else(|| Error::Input("--precision f16|f32".into()))?;
    let w = Weights::load(&mut dev, &blob, pr)?;
    drop(blob);
    let tok = granite::tokenizer(std::path::Path::new(&need("--model-dir")?))?;
    let mut g = Granite::new(w, tok, granite::SLICE_MS);
    let c_load = cpu_s();
    let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
    let ids = g.tokenize(&refs)?;
    // warm-up: every bucket this input needs (a resident worker pays it once)
    let lens: Vec<usize> = ids.iter().map(|t| t.len()).collect();
    let mut need_b: Vec<_> = Granite::schedule(&lens, if one { 1 } else { batch })?.into_iter().map(|(b, _)| b).collect();
    need_b.sort();
    need_b.dedup();
    g.warm(&mut dev, &need_b)?;
    let gpu_warm = g.gpu_s;
    let c_warm = cpu_s();
    let tw = std::time::Instant::now();
    let vecs = if one {
        let mut v = Vec::with_capacity(texts.len());
        for t in &refs { v.extend(g.embed(&mut dev, &[t], 1)?); }
        v
    } else { g.embed(&mut dev, &refs, batch)? };
    let work_wall = tw.elapsed().as_secs_f64();
    let c_work = cpu_s();
    let bytes: Vec<u8> = vecs.iter().flatten().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(need("--out")?, bytes)?;
    let msgs = dev.take_messages();
    let backend = g.backend(&dev).hex();
    let tokens: usize = lens.iter().sum();
    println!("{}", serde_json::json!({
        "texts": texts.len(), "tokens": tokens, "precision": pr.name(), "batch": if one { 1 } else { batch },
        "cpu_load_s": c_load - c0, "cpu_warm_s": c_warm - c_load, "cpu_work_s": c_work - c_warm, "cpu_total_s": cpu_s() - c0,
        "gpu_warm_s": gpu_warm, "gpu_work_s": g.gpu_s - gpu_warm, "max_slice_ms": g.max_slice_ms,
        "wall_work_s": work_wall, "wall_total_s": t0.elapsed().as_secs_f64(), "programs": need_b.len(),
        "validation_messages": msgs.len(), "backend": backend,
    }));
    if !msgs.is_empty() { eprintln!("validation:\n{}", msgs.join("\n")); }
    g.free(&mut dev);
    Ok(())
}

fn pack_granite_lm(args: &[String]) -> Result<(), Error> {
    use spirivia_infer::models::granite_lm;
    let (Some(dir), Some(out)) = (args.get(2), args.get(3)) else { return Err(Error::Input("pack-granite-lm <model dir> <out.blob>".into())) };
    let t0 = std::time::Instant::now();
    let sh = granite_lm::shards(std::path::Path::new(dir))?;
    granite_lm::pack_arch(lm_arch(args)?, &sh, std::path::Path::new(out))?;
    let b = blob::Blob::open(std::path::Path::new(out))?;
    b.verify()?;
    println!("{}", serde_json::json!({"entries": b.entries.len(), "wall_s": t0.elapsed().as_secs_f64(), "cpu_s": cpu_s()}));
    Ok(())
}

/// --arch granite-4.2-3b (default) | qwen3-4b-instruct-2507
fn lm_arch(args: &[String]) -> Result<&'static spirivia_infer::models::granite_lm::Arch, Error> {
    use spirivia_infer::models::granite_lm::{GRANITE, QWEN3_4B};
    match arg(args, "--arch").as_deref() { None => Ok(&GRANITE), Some(a) if a == GRANITE.name => Ok(&GRANITE), Some(a) if a == QWEN3_4B.name => Ok(&QWEN3_4B), Some(o) => Err(Error::Input(format!("--arch {o}"))) }
}

fn granite_lm(args: &[String]) -> Result<(), Error> {
    use spirivia_infer::models::granite_lm::{self, DecKernel, GraniteLm};
    let need = |k: &str| arg(args, k).ok_or_else(|| Error::Input(format!("granite-lm needs {k}")));
    let t0 = std::time::Instant::now();
    let c0 = cpu_s();
    let dec = match arg(args, "--dec").as_deref() { None | Some("k3i8") => DecKernel::Gemv, Some("k15") => DecKernel::I8Gemm, Some(o) => return Err(Error::Input(format!("--dec {o}"))) };
    let max_new: usize = arg(args, "--max-new").and_then(|s| s.parse().ok()).unwrap_or(48);
    let keep = args.iter().any(|a| a == "--steps");
    let lines: Vec<serde_json::Value> = std::fs::read_to_string(need("--in")?)?.lines().filter(|l| !l.trim().is_empty()).map(|l| serde_json::from_str(l).map_err(|e| Error::Input(e.to_string()))).collect::<Result<_, _>>()?;
    let mut dev = Device::open(DeviceOptions { validation: args.iter().any(|a| a == "--validate"), cache_dir: arg(args, "--cache").map(PathBuf::from) })?;
    let md = PathBuf::from(need("--model-dir")?);
    let mut g = GraniteLm::load_arch(&mut dev, lm_arch(args)?, &md, std::path::Path::new(&need("--blob")?), dec, granite_lm::SLICE_MS)?;
    // --logits FILE: every decode step's full f32 logits, little-endian, rows of the vocabulary
    let mut dump = match arg(args, "--logits") { Some(p) => Some(std::io::BufWriter::new(std::fs::File::create(p)?)), None => None };
    let c_load = cpu_s();
    let gpu_load = g.gpu_s;
    let wall_load = t0.elapsed().as_secs_f64();
    use std::io::Write;
    let mut out = std::io::BufWriter::new(std::fs::File::create(need("--out")?)?);
    let (mut cw, mut gw, mut ww, mut ptok, mut ntok) = (0.0, 0.0, 0.0, 0usize, 0usize);
    for l in &lines {
        let ids: Vec<u32> = if let Some(a) = l["ids"].as_array() { a.iter().filter_map(|x| x.as_u64()).map(|x| x as u32).collect() } else {
            let msgs: Vec<(String, String)> = l["messages"].as_array().ok_or_else(|| Error::Input("a line needs messages or ids".into()))?.iter()
                .map(|m| (m[0].as_str().unwrap_or_default().to_string(), m[1].as_str().unwrap_or_default().to_string())).collect();
            g.encode(&g.render(&msgs)?)?
        };
        let forced: Option<Vec<u32>> = l["forced"].as_array().map(|a| a.iter().filter_map(|x| x.as_u64()).map(|x| x as u32).collect());
        // decode options per line, as `generate` takes them (temperature, top_k, top_p, seed, schema)
        let schema = match l.get("schema") {
            Some(s) => Some(std::sync::Arc::new(spirivia_infer::json_schema::Grammar::compile(s).map_err(|e| Error::Input(format!("schema: {e}")))?)),
            None => None,
        };
        let sampling = granite_lm::Sampling { temperature: l["temperature"].as_f64().unwrap_or(0.0) as f32, top_k: l["top_k"].as_u64().unwrap_or(0) as usize,
            top_p: l["top_p"].as_f64().unwrap_or(1.0) as f32, seed: l["seed"].as_u64().unwrap_or(0), stop: Vec::new(), schema };
        let (a, tw) = (cpu_s(), std::time::Instant::now());
        let mut run = g.start(&mut dev, ids.clone(), max_new, forced, keep)?;
        run.sampling = sampling;
        run.keep_logits = dump.is_some();
        while !run.done { if let Err(e) = g.step(&mut dev, &mut run) { g.abandon(run); return Err(e); } }
        if let Some(d) = dump.as_mut() { for lg in &run.logits { for x in lg { d.write_all(&x.to_le_bytes())?; } } d.flush()?; }
        let (cpu, wall) = (cpu_s() - a, tw.elapsed().as_secs_f64());
        cw += cpu; gw += run.cost.gpu_s; ww += wall; ptok += ids.len(); ntok += run.tokens.len();
        let steps: Vec<serde_json::Value> = run.steps.iter().map(|s| serde_json::json!({"top": s.top.iter().map(|(i, v)| serde_json::json!([i, v])).collect::<Vec<_>>(), "lse": s.lse})).collect();
        writeln!(out, "{}", serde_json::json!({"id": l["id"], "prompt_ids": ids, "tokens": run.tokens, "text": g.text(&run), "steps": steps, "finish": run.finish.name(),
            "cached": run.reused, "cpu_s": cpu, "engine_cpu_s": run.cost.cpu_s, "gpu_s": run.cost.gpu_s, "wall_s": wall}))?;
        out.flush()?;
        eprintln!("granite-lm: line {} pt={} cached={} gen={} cpu={cpu:.2} gpu={:.2} wall={wall:.2} max_slice={:.1}ms", l["id"], ids.len(), run.reused, run.tokens.len(), run.cost.gpu_s, g.max_slice_ms);
    }
    let msgs = dev.take_messages();
    println!("{}", serde_json::json!({
        "lines": lines.len(), "prompt_tokens": ptok, "gen_tokens": ntok, "dec": dec.name(), "buckets": g.prefill_buckets(),
        "cpu_load_s": c_load - c0, "gpu_load_s": gpu_load, "wall_load_s": wall_load,
        "cpu_work_s": cw, "gpu_work_s": gw, "wall_work_s": ww, "cpu_total_s": cpu_s() - c0, "max_slice_ms": g.max_slice_ms,
        "mask_s": g.mask_s, "max_mask_ms": g.max_mask_ms,
        "validation_messages": msgs.len(), "backend": g.backend(&dev).hex(),
    }));
    if !msgs.is_empty() { eprintln!("validation:\n{}", msgs.iter().take(20).cloned().collect::<Vec<_>>().join("\n")); }
    g.free(&mut dev);
    Ok(())
}

fn pack_qwen_tts(args: &[String]) -> Result<(), Error> {
    use spirivia_infer::models::qwen_tts;
    let (Some(dir), Some(out)) = (args.get(2), args.get(3)) else { return Err(Error::Input("pack-qwen-tts <model dir> <out.blob> [--precision f16|i8pred|i8]".into())) };
    let t0 = std::time::Instant::now();
    let q = qwen_tts::Quant::parse(&arg(args, "--precision").unwrap_or_else(|| "f16".into()))?;
    qwen_tts::pack(std::path::Path::new(dir), std::path::Path::new(out), q)?;
    let b = blob::Blob::open(std::path::Path::new(out))?;
    b.verify()?;
    println!("{}", serde_json::json!({"entries": b.entries.len(), "wall_s": t0.elapsed().as_secs_f64(), "cpu_s": cpu_s()}));
    Ok(())
}

/// qwen-tts --model-dir DIR --blob BLOB --voice VOICE --text T [--text T2 ...] [--lang L] [--temp X]
/// [--seed N] [--max-frames N] [--out codes.json]: codes of each text, generated together.
fn qwen_tts(args: &[String]) -> Result<(), Error> {
    use spirivia_infer::models::qwen_tts::{self, QwenTts, Sampling, Voice};
    let need = |k: &str| arg(args, k).ok_or_else(|| Error::Input(format!("qwen-tts needs {k}")));
    let texts: Vec<String> = args.windows(2).filter(|w| w[0] == "--text").map(|w| w[1].clone()).collect();
    if texts.is_empty() { return Err(Error::Input("qwen-tts needs --text".into())); }
    let t0 = std::time::Instant::now();
    let c0 = cpu_s();
    let mut dev = Device::open(DeviceOptions { validation: args.iter().any(|a| a == "--validate"), cache_dir: arg(args, "--cache").map(PathBuf::from) })?;
    let md = PathBuf::from(need("--model-dir")?);
    let mut m = QwenTts::load(&mut dev, &md, std::path::Path::new(&need("--blob")?), spirivia_infer::plan::DEFAULT_SLICE_MS, texts.len())?;
    let wall_load = t0.elapsed().as_secs_f64();
    let voice = Voice::load(std::path::Path::new(&need("--voice")?))?;
    let lang = qwen_tts::language_id(&arg(args, "--lang").unwrap_or_else(|| "english".into()))?;
    let temp: f32 = arg(args, "--temp").and_then(|s| s.parse().ok()).unwrap_or(qwen_tts::TEMPERATURE);
    let seed: u32 = arg(args, "--seed").and_then(|s| s.parse().ok()).unwrap_or(0);
    let max_frames: usize = arg(args, "--max-frames").and_then(|s| s.parse().ok()).unwrap_or(600);
    let tp = std::time::Instant::now();
    let prompts = texts.iter().map(|t| qwen_tts::prompt(&m.weights, &m.tokenizer, &voice, t, lang)).collect::<Result<Vec<_>, _>>()?;
    let prompt_s = tp.elapsed().as_secs_f64();
    // --bound: the speak path's frame bound and re-rolls (qwen_speak::max_frames, REROLLS)
    let bound = args.iter().any(|a| a == "--bound");
    let samp: Vec<Sampling> = texts.iter().enumerate().map(|(i, t)| Sampling { temperature: temp, seed: seed.wrapping_add(i as u32),
        max_frames: if bound { spirivia_infer::models::qwen_speak::max_frames(&voice, t) } else { max_frames }, rerolls: if bound { spirivia_infer::models::qwen_speak::REROLLS } else { 0 } }).collect();
    let tg = std::time::Instant::now();
    let g0 = m.gpu_s;
    let mut first: Option<f64> = None;
    let mut codes = vec![Vec::new(); texts.len()];
    let mut ends = vec![String::new(); texts.len()];
    let mut rerolls: Vec<Vec<usize>> = vec![Vec::new(); texts.len()];
    m.generate_with(&mut dev, &prompts, &samp, |_, e| {
        match e { qwen_tts::Event::Frame { .. } => { if first.is_none() { first = Some(tg.elapsed().as_secs_f64()); } } qwen_tts::Event::Reroll { s, frames, .. } => rerolls[s].push(frames), qwen_tts::Event::Prefill { .. } => {} }
        true
    }, |_, s, c, end, _| { codes[s] = c; ends[s] = format!("{end:?}"); true })?;
    let gen_s = tg.elapsed().as_secs_f64();
    let frames: usize = codes.iter().map(|c| c.len()).sum();
    if let Some(o) = arg(args, "--out") { std::fs::write(o, serde_json::json!({"codes": codes}).to_string())?; }
    let msgs = dev.take_messages();
    println!("{}", serde_json::json!({"texts": texts.len(), "frames": codes.iter().map(|c| c.len()).collect::<Vec<_>>(), "ends": ends, "rerolled_at": rerolls, "caps": samp.iter().map(|s| s.max_frames).collect::<Vec<_>>(), "wall_load_s": wall_load, "prompt_s": prompt_s,
        "gen_wall_s": gen_s, "gen_gpu_s": m.gpu_s - g0, "first_frame_s": first, "ms_per_frame_step": gen_s * 1e3 / (frames as f64 / texts.len() as f64).max(1.0),
        "audio_s": frames as f64 * 0.08, "max_slice_ms": m.max_slice_ms, "cpu_total_s": cpu_s() - c0, "validation_messages": msgs.len()}));
    if !msgs.is_empty() { eprintln!("validation:\n{}", msgs.iter().take(20).cloned().collect::<Vec<_>>().join("\n")); }
    m.free(&mut dev);
    Ok(())
}

fn pack_qwen_codec(args: &[String]) -> Result<(), Error> {
    let (Some(dir), Some(out)) = (args.get(2), args.get(3)) else { return Err(Error::Input("pack-qwen-codec <speech_tokenizer dir> <out.blob>".into())) };
    let t0 = std::time::Instant::now();
    spirivia_infer::models::qwen_codec::pack(std::path::Path::new(dir), std::path::Path::new(out))?;
    let b = blob::Blob::open(std::path::Path::new(out))?;
    b.verify()?;
    println!("{}", serde_json::json!({"entries": b.entries.len(), "wall_s": t0.elapsed().as_secs_f64(), "cpu_s": cpu_s()}));
    Ok(())
}

/// qwen-codec --blob BLOB --codes CODES.json --out OUT.f32 [--buckets 64,128]: decode {"context":
/// [[16]...], "codes": [[16]...]} to raw f32 LE samples (24 kHz).
fn qwen_codec(args: &[String]) -> Result<(), Error> {
    use spirivia_infer::models::qwen_codec::{self, Codec};
    let need = |k: &str| arg(args, k).ok_or_else(|| Error::Input(format!("qwen-codec needs {k}")));
    let j: serde_json::Value = serde_json::from_slice(&std::fs::read(need("--codes")?)?).map_err(|e| Error::Input(e.to_string()))?;
    let frames = |k: &str| -> Vec<[u32; 16]> { j[k].as_array().map(|a| a.iter().map(|f| { let mut r = [0u32; 16]; for (i, x) in f.as_array().unwrap().iter().enumerate().take(16) { r[i] = x.as_u64().unwrap() as u32; } r }).collect()).unwrap_or_default() };
    let (ctx, codes) = (frames("context"), frames("codes"));
    let buckets: Vec<u32> = arg(args, "--buckets").unwrap_or_else(|| "64,128".into()).split(',').filter_map(|s| s.parse().ok()).collect();
    let mut dev = Device::open(DeviceOptions { validation: args.iter().any(|a| a == "--validate"), cache_dir: arg(args, "--cache").map(PathBuf::from) })?;
    let t0 = std::time::Instant::now();
    let mut c = Codec::load(&mut dev, std::path::Path::new(&need("--blob")?), &buckets, spirivia_infer::plan::DEFAULT_SLICE_MS, args.iter().any(|a| a == "--split"))?;
    let load_s = t0.elapsed().as_secs_f64();
    let t1 = std::time::Instant::now();
    let left: usize = arg(args, "--left").and_then(|s| s.parse().ok()).unwrap_or(qwen_codec::LEFT);
    let wav = c.decode_left(&mut dev, &ctx, &codes, left)?;
    let dec_s = t1.elapsed().as_secs_f64();
    // --stream FIRST,NEXT[,LM_LEFT,VOC_LEFT]: the streamed decode (chunks of FIRST then NEXT frames,
    // Codec::decode_chunk) against the whole decode above: SNR over all and over the 80 ms around each
    // seam, and the GPU seconds of each
    if let Some(sp) = arg(args, "--stream") {
        let v: Vec<usize> = sp.split(',').filter_map(|s| s.parse().ok()).collect();
        let (first, next) = (v[0], v[1]);
        let (ll, vl) = (v.get(2).copied().unwrap_or(qwen_codec::LM_LEFT), v.get(3).copied().unwrap_or(qwen_codec::VOC_LEFT));
        c.load_stream(&mut dev, ll as u32, first.max(next) as u32, &[(vl + first) as u32, (vl + next) as u32], spirivia_infer::plan::DEFAULT_SLICE_MS)?;
        let g0 = c.gpu_s;
        let mut st = Vec::with_capacity(wav.len());
        let mut seams = Vec::new();
        let mut done = 0;
        while done < codes.len() {
            let to = (done + if done == 0 { first } else { next }).min(codes.len());
            let mut before = ctx.clone();
            before.extend_from_slice(&codes[..done]);
            st.extend(c.decode_chunk(&mut dev, &before, &codes[done..to], ll, vl)?);
            if done > 0 { seams.push(done * qwen_codec::UPSAMPLE); }
            done = to;
        }
        let snr = |a: &[f32], b: &[f32]| { let (mut s, mut e) = (0f64, 0f64); for (x, y) in a.iter().zip(b) { s += (*x as f64).powi(2); e += (*x as f64 - *y as f64).powi(2); } 10.0 * (s / e.max(1e-30)).log10() };
        let w = qwen_codec::UPSAMPLE;
        let per: Vec<f64> = seams.iter().map(|&k| { let (a, b) = (k.saturating_sub(w / 2), (k + w / 2).min(wav.len())); (snr(&wav[a..b], &st[a..b]) * 10.0).round() / 10.0 }).collect();
        println!("{}", serde_json::json!({"stream": [first, next, ll, vl], "snr_db": snr(&wav, &st), "seam_snr_db": per, "stream_gpu_s": c.gpu_s - g0}));
        if let Some(o) = arg(args, "--stream-out") { std::fs::write(o, st.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?; }
    }
    std::fs::write(need("--out")?, wav.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
    let msgs = dev.take_messages();
    println!("{}", serde_json::json!({"frames": codes.len(), "samples": wav.len(), "audio_s": wav.len() as f64 / qwen_codec::SR as f64, "load_s": load_s, "decode_wall_s": dec_s, "decode_gpu_s": c.gpu_s, "max_slice_ms": c.max_slice_ms, "validation_messages": msgs.len()}));
    if !msgs.is_empty() { eprintln!("validation:\n{}", msgs.iter().take(20).cloned().collect::<Vec<_>>().join("\n")); }
    c.free(&mut dev);
    Ok(())
}

/// qwen-say --model-dir DIR --tts-blob B --codec-blob B --lang L [--seed N] [--temp X] --in LINKS.txt
/// --out-dir DIR [--voice V]: each non-empty line of LINKS.txt is one link, spoken in voice V (default
/// auto: by language), sentences streamed one after another as the daemon does, gaps as silence, into OUT/NN.wav (24 kHz s16); one JSON line per link with its
/// time to first audio and real-time factor (wall / audio), and a summary.
fn qwen_say(args: &[String]) -> Result<(), Error> {
    use spirivia_infer::models::{qwen_speak::{self, Chunk, Speaker}, qwen_tts};
    let need = |k: &str| arg(args, k).ok_or_else(|| Error::Input(format!("qwen-say needs {k}")));
    let links: Vec<String> = std::fs::read_to_string(need("--in")?)?.lines().map(str::trim).filter(|l| !l.is_empty()).map(String::from).collect();
    let out = PathBuf::from(need("--out-dir")?);
    let mut dev = Device::open(DeviceOptions { validation: args.iter().any(|a| a == "--validate"), cache_dir: arg(args, "--cache").map(PathBuf::from) })?;
    let t0 = std::time::Instant::now();
    let mut sp = Speaker::load(&mut dev, std::path::Path::new(&need("--model-dir")?), std::path::Path::new(&need("--tts-blob")?), std::path::Path::new(&need("--codec-blob")?), spirivia_infer::plan::DEFAULT_SLICE_MS)?;
    let load_s = t0.elapsed().as_secs_f64();
    let lang = qwen_tts::language_id(&arg(args, "--lang").unwrap_or_else(|| "english".into()))?;
    let voice = qwen_speak::voice(qwen_speak::voice_for(&arg(args, "--voice").unwrap_or_else(|| qwen_speak::AUTO.into()), lang))?;
    let seed: u64 = arg(args, "--seed").and_then(|s| s.parse().ok()).unwrap_or(0);
    let temp: f32 = arg(args, "--temp").and_then(|s| s.parse().ok()).unwrap_or(qwen_tts::TEMPERATURE);
    let legacy_seeds = args.iter().any(|a| a == "--legacy-seeds");
    // --seed-per-link: link li on seed + li (one sentence under many seeds)
    let seed_per_link = args.iter().any(|a| a == "--seed-per-link");
    let (mut tw, mut ta) = (0.0, 0.0);
    for (li, link) in links.iter().enumerate() {
        let tl = std::time::Instant::now();
        let g0 = sp.gpu_s();
        let chunks = qwen_speak::chunks(link)?;
        let mut pcm: Vec<f32> = Vec::new();
        let mut first: Option<f64> = None;
        let mut i = 0;
        while i < chunks.len() {
            match &chunks[i] {
                Chunk::Gap(t) => { pcm.extend(std::iter::repeat_n(0f32, (*t * qwen_speak::SAMPLE_RATE as f32).round() as usize)); i += 1; }
                Chunk::Say(_) => {
                    let mut batch = Vec::new();
                    let i0 = i;
                    while i < chunks.len() && batch.len() < qwen_tts::SLOTS { if let Chunk::Say(s) = &chunks[i] { batch.push(s.clone()); i += 1; } else { break; } }
                    // the daemon's seed ladder (sentence_seed(seed, index0, k)); this tool used to key a
                    // batch by the chunk after it
                    let seeds: Vec<u32> = (0..batch.len()).map(|k| qwen_speak::sentence_seed(if seed_per_link { seed + li as u64 } else { seed }, if legacy_seeds { i } else { i0 }, k)).collect();
                    sp.say(&mut dev, &voice, lang, &batch, &seeds, temp, 0, || false, |_, w, _, _| { if first.is_none() { first = Some(tl.elapsed().as_secs_f64()); } pcm.extend(w); Ok(()) })?;
                }
            }
        }
        let wall = tl.elapsed().as_secs_f64();
        let audio = pcm.len() as f64 / qwen_speak::SAMPLE_RATE as f64;
        let path = out.join(format!("{:02}.wav", li + 1));
        let mut w = Vec::with_capacity(44 + pcm.len() * 2);
        let n = (pcm.len() * 2) as u32;
        w.extend_from_slice(b"RIFF"); w.extend((36 + n).to_le_bytes()); w.extend_from_slice(b"WAVEfmt ");
        w.extend(16u32.to_le_bytes()); w.extend(1u16.to_le_bytes()); w.extend(1u16.to_le_bytes()); w.extend(qwen_speak::SAMPLE_RATE.to_le_bytes()); w.extend((qwen_speak::SAMPLE_RATE * 2).to_le_bytes()); w.extend(2u16.to_le_bytes()); w.extend(16u16.to_le_bytes());
        w.extend_from_slice(b"data"); w.extend(n.to_le_bytes());
        for s in &pcm { w.extend(((s.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes()); }
        std::fs::write(&path, w)?;
        tw += wall; ta += audio;
        println!("{}", serde_json::json!({"link": li + 1, "text": link, "chunks": chunks.len(), "audio_s": audio, "wall_s": wall, "gpu_s": sp.gpu_s() - g0, "first_audio_s": first, "rtf": wall / audio.max(1e-9), "wav": path}));
    }
    let msgs = dev.take_messages();
    println!("{}", serde_json::json!({"links": links.len(), "load_s": load_s, "wall_s": tw, "audio_s": ta, "rtf": tw / ta.max(1e-9), "max_slice_ms": sp.max_slice_ms(), "validation_messages": msgs.len()}));
    sp.free(&mut dev);
    Ok(())
}
