//! spirivia-gpud behind its private socket: the protocol (hello, version refusal, status, identity),
//! results equal to the engine called directly (Whisper windows through the continuous decoder,
//! speaker embeddings), cost attributed to every request, and the job verbs (cancel drops a job's
//! work and answers `cancelled`; pause answers `paused` and parks queued work until resume; a
//! queue past its bound answers `busy` with a retry delay). The worker runs under the validation
//! layer: any message fails the request that produced it.
//!
//! #[ignore]: needs the weights (as tests/whisper.rs and tests/r293_device.rs):
//!   SPIRIVIA_WHISPER_MODEL, SPIRIVIA_WHISPER_CACHE, SPIRIVIA_INFER_FIXTURES (r068/), SPIRIVIA_R293_ONNX (the worker packs it), SPIRIVIA_R293_BLOB
mod common;
use common::*;
use serde_json::{json, Value};
use spirivia_infer::serve::{f32_bytes, f32s, read_frame, write_frame};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::time::{Duration, Instant};

fn env(k: &str) -> PathBuf { PathBuf::from(std::env::var(k).unwrap_or_else(|_| panic!("{k} not set"))) }

struct Worker { child: Child, dir: PathBuf, sock: PathBuf }

impl Worker {
    fn start(tag: &str, extra: Value) -> Worker {
        let dir = std::env::temp_dir().join(format!("gpud-test-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let sock = dir.join("gpu.sock");
        let mut cfg = json!({"socket": sock, "cache_dir": dir.join("pipelines"), "probe_dir": dir.join("probe"), "validation": true, "exit_s": 30,
            "blob_dir": env("SPIRIVIA_WHISPER_CACHE"),
            "models": {"whisper_dir": env("SPIRIVIA_WHISPER_MODEL"), "resnet_onnx": env("SPIRIVIA_R293_ONNX")}});
        if let Value::Object(e) = extra { for (k, v) in e { cfg[k] = v; } }
        std::fs::write(dir.join("cfg.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
        let child = Command::new(env!("CARGO_BIN_EXE_spirivia-gpud")).arg("--config").arg(dir.join("cfg.json")).spawn().unwrap();
        let t = Instant::now();
        while !sock.exists() { assert!(t.elapsed() < Duration::from_secs(20), "socket"); std::thread::sleep(Duration::from_millis(50)); }
        Worker { child, dir, sock }
    }
    fn conn(&self) -> UnixStream {
        let mut s = UnixStream::connect(&self.sock).unwrap();
        write_frame(&mut s, &json!({"op": "hello", "version": 1}), &[]).unwrap();
        let (h, _) = read_frame(&mut s).unwrap();
        assert_eq!(h["type"], "hello");
        s
    }
}

impl Drop for Worker {
    fn drop(&mut self) { let _ = self.child.kill(); let _ = self.child.wait(); let _ = std::fs::remove_dir_all(&self.dir); }
}

fn call(s: &mut UnixStream, j: Value, bin: &[u8]) -> (Value, Vec<Value>, Vec<u8>) {
    write_frame(s, &j, bin).unwrap();
    let mut parts = Vec::new();
    loop {
        let (r, b) = read_frame(s).unwrap();
        match r["type"].as_str() { Some("part") => parts.push(r), _ => return (r, parts, b) }
    }
}

fn r068() -> (Vec<f32>, Vec<(usize, usize)>) {
    let d = env("SPIRIVIA_INFER_FIXTURES").join("r068");
    let pcm = f32s(&std::fs::read(d.join("pcm.f32")).unwrap());
    let v: Value = serde_json::from_slice(&std::fs::read(d.join("windows.json")).unwrap()).unwrap();
    let w = v["windows"].as_array().unwrap().iter().map(|p| (p[0].as_u64().unwrap() as usize, p[1].as_u64().unwrap() as usize)).collect();
    (pcm, w)
}

fn direct(pcm: &[f32], wins: &[(usize, usize)]) -> Vec<(Vec<u32>, u32)> {
    use spirivia_infer::models::whisper::*;
    let mut dev = open();
    let mut w = Whisper::load(&mut dev, &env("SPIRIVIA_WHISPER_MODEL"), &env("SPIRIVIA_WHISPER_CACHE"), spirivia_infer::models::whisper::DEFAULT_DEC).unwrap();
    let mut out = Vec::new();
    w.transcribe(&mut dev, pcm, wins, Lang::Token(50267), &Decode::whisperx_default(), |_, o| out.push((o.tokens, o.score.to_bits()))).unwrap();
    assert_no_validation_messages(&dev);
    w.free(&mut dev);
    out
}

fn parts_tokens(parts: &[Value], n: usize) -> Vec<(Vec<u32>, u32)> {
    let mut v: Vec<Option<(Vec<u32>, u32)>> = vec![None; n];
    for p in parts {
        let i = p["index"].as_u64().unwrap() as usize;
        let t: Vec<u32> = p["tokens"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
        v[i] = Some((t, (p["score"].as_f64().unwrap() as f32).to_bits()));
    }
    v.into_iter().map(Option::unwrap).collect()
}

#[test]
#[ignore]
fn gpud_protocol_results_cost_and_job_verbs() {
    let (pcm, wins) = r068();
    let wins = wins[..6].to_vec();
    let want = direct(&pcm, &wins);
    let w = Worker::start("main", json!({}));

    // a wrong version is refused, not guessed
    let mut s = UnixStream::connect(&w.sock).unwrap();
    write_frame(&mut s, &json!({"op": "hello", "version": 99}), &[]).unwrap();
    let (r, _) = read_frame(&mut s).unwrap();
    assert_eq!(r["type"], "error", "{r}");

    let mut c = w.conn();
    // identity: once the behaviour battery ran
    let t = Instant::now();
    let id = loop {
        let (r, _, _) = call(&mut c, json!({"op": "identity"}), &[]);
        if r["probe"].is_string() { break r; }
        assert!(t.elapsed() < Duration::from_secs(120), "probe");
        std::thread::sleep(Duration::from_millis(200));
    };
    assert!(id["runtime"].as_str().unwrap().starts_with("spirivia-vk/"));
    // the device and the models it runs, which clients choose their engine from
    assert!(matches!(id["device"]["class"].as_str(), Some("gpu" | "cpu")), "{}", id["device"]);
    assert!(id["models"].as_array().unwrap().iter().any(|m| m == "whisper-large-v3-turbo"), "{}", id["models"]);

    // two jobs' transcribe requests at once (two connections): the continuous decoder serves both,
    // every window's tokens and score bits equal the engine called directly
    let audio = f32_bytes(&pcm);
    let req = |job: &str, ws: &[(usize, usize)]| json!({"op": "transcribe", "job": job, "model": "whisper-large-v3-turbo", "lang": "pt", "windows": ws.iter().map(|w| [w.0, w.1]).collect::<Vec<_>>()});
    let (ja, jb) = (req("job-a", &wins[..3]), req("job-b", &wins[3..]));
    let (sock, ab) = (w.sock.clone(), audio.clone());
    let other = std::thread::spawn(move || {
        let mut c2 = UnixStream::connect(&sock).unwrap();
        write_frame(&mut c2, &json!({"op": "hello", "version": 1}), &[]).unwrap();
        read_frame(&mut c2).unwrap();
        call(&mut c2, jb, &ab)
    });
    let (da, pa, _) = call(&mut c, ja, &audio);
    let (db, pb, _) = other.join().unwrap();
    assert_eq!(da["type"], "done", "{da}");
    assert_eq!(db["type"], "done", "{db}");
    let mut got = parts_tokens(&pa, 3);
    got.extend(parts_tokens(&pb, 3));
    assert_eq!(got, want, "gpud windows == direct transcribe");
    for d in [&da, &db] {
        assert!(d["cost"]["cpu_s"].as_f64().unwrap() > 0.0 && d["cost"]["gpu_s"].as_f64().unwrap() > 0.0, "cost {d}");
        assert!(d["backend"].as_str().unwrap().starts_with("spirivia-vk/"), "backend {d}");
    }
    assert_eq!(da["backend"], db["backend"]);
    let part_cpu: f64 = pa.iter().map(|p| p["cost"]["cpu_s"].as_f64().unwrap()).sum();
    assert!(part_cpu <= da["cost"]["cpu_s"].as_f64().unwrap() + 1e-9, "parts sum within the request's cost");

    // speaker embeddings: equal to the engine called directly
    let spans = [(wins[0].0, wins[0].0 + 48000), (wins[1].0, wins[1].0 + 16000), (0, 100)];
    let (de, _, eb) = call(&mut c, json!({"op": "embed_speakers", "job": "job-a", "spans": spans.iter().map(|s| [s.0, s.1]).collect::<Vec<_>>()}), &audio);
    assert_eq!(de["type"], "done", "{de}");
    let ev = f32s(&eb);
    assert_eq!(ev.len(), 3 * 512);
    {
        use spirivia_infer::models::resnet293::*;
        let mut dev = open();
        let b = spirivia_infer::blob::Blob::open(&env("SPIRIVIA_R293_BLOB")).unwrap();
        let mut e = Resnet293::new(Weights::load(&mut dev, &b).unwrap(), SLICE_MS);
        let sl: Vec<&[f32]> = spans.iter().map(|&(a, z)| &pcm[a..z]).collect();
        let r = e.embed(&mut dev, &sl, 4).unwrap();
        for (k, x) in r.iter().enumerate() {
            let got = &ev[k * 512..(k + 1) * 512];
            match x {
                Some(x) => { let want: Vec<u32> = x.norm.iter().chain(&x.raw).map(|v| v.to_bits()).collect(); assert_eq!(got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want, "span {k}"); }
                None => assert!(got.iter().all(|v| v.is_nan()), "span {k}: no frame -> NaN"),
            }
        }
        e.free(&mut dev);
    }

    // pause: a new request of the paused job is answered `paused`; another job is served
    let (r, _, _) = call(&mut c, json!({"op": "pause", "job": "job-p"}), &[]);
    assert_eq!(r["type"], "ok");
    let (r, _, _) = call(&mut c, req("job-p", &wins[..1]), &audio);
    assert_eq!(r["kind"], "paused", "{r}");
    let (r, _, _) = call(&mut c, json!({"op": "resume", "job": "job-p"}), &[]);
    assert_eq!(r["type"], "ok");
    let (r, p, _) = call(&mut c, req("job-p", &wins[..1]), &audio);
    assert_eq!(r["type"], "done", "{r}");
    assert_eq!(parts_tokens(&p, 1), want[..1].to_vec(), "after resume");

    // cancel: a long request of job-c, cancelled from another connection while it runs
    let (sock, ab) = (w.sock.clone(), audio.clone());
    let all = req("job-c", &r068().1);
    let long = std::thread::spawn(move || {
        let mut c3 = UnixStream::connect(&sock).unwrap();
        write_frame(&mut c3, &json!({"op": "hello", "version": 1}), &[]).unwrap();
        read_frame(&mut c3).unwrap();
        call(&mut c3, all, &ab)
    });
    std::thread::sleep(Duration::from_secs(3));
    let (r, _, _) = call(&mut c, json!({"op": "cancel", "job": "job-c"}), &[]);
    assert_eq!(r["type"], "ok");
    let t = Instant::now();
    let (r, _, _) = long.join().unwrap();
    eprintln!("cancel answered after {:.2} s", t.elapsed().as_secs_f64());
    assert_eq!(r["kind"], "cancelled", "{r}");
    assert!(t.elapsed() < Duration::from_secs(5), "cancel acts between units");
    let (st, _, _) = call(&mut c, json!({"op": "status"}), &[]);
    assert_eq!(st["queued"], 0, "{st}");
    assert!(st["resident_mb"].as_u64().unwrap() > 0, "{st}");
    assert!(st["attributed"]["cpu_s"].as_f64().unwrap() > 0.0);
    drop(c);

    // busy: a worker whose queue bound is 0 answers busy with a retry delay
    drop(w);
    let w = Worker::start("busy", json!({"max_queue": 0}));
    let mut c = w.conn();
    let (r, _, _) = call(&mut c, req("job-b", &wins[..1]), &audio);
    assert_eq!(r["kind"], "busy", "{r}");
    assert!(r["retry_after_s"].as_u64().unwrap() > 0);
    // a model without weights configured is an input error, not a hang
    let (r, _, _) = call(&mut c, json!({"op": "diarize", "job": "x"}), &audio[..64000]);
    assert_eq!(r["type"], "error", "{r}");
    let _ = Path::new("");
}
