//! `generate` through spirivia-gpud on a private socket: streaming and drop.
//!
//! - `stream: true` answers one `part` per decode step; the parts' texts concatenated equal
//!   `done.text`, and the tokens equal those of the same request without `stream` (bit-identical).
//! - A client that goes away mid-generation, streaming or not, frees the model within a few decode
//!   steps (the worker sees the hangup without writing to it), and another job's request on the
//!   same model then runs to its normal end.
//!
//! #[ignore]: needs the weights: GRANITE_LM_DIR (the checkpoint) and GRANITE_LM_BLOBS (a blob dir
//! holding its packed blob, or an empty dir: the worker packs it once).
use serde_json::{json, Value};
use spirivia_infer::serve::{read_frame, write_frame};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::process::{Child, Command};
use std::time::{Duration, Instant};

fn env(k: &str) -> PathBuf { PathBuf::from(std::env::var(k).unwrap_or_else(|_| panic!("{k} not set"))) }

struct Worker { child: Child, dir: PathBuf, sock: PathBuf }

impl Worker {
    fn start(tag: &str) -> Worker {
        let dir = std::env::temp_dir().join(format!("gpud-gen-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let sock = dir.join("gpu.sock");
        let cfg = json!({"socket": sock, "cache_dir": dir.join("pipelines"), "probe_dir": dir.join("probe"), "exit_s": 30,
            "blob_dir": env("GRANITE_LM_BLOBS"), "models": {"granite_lm_dir": env("GRANITE_LM_DIR")}});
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
    fn status(&self) -> Value {
        let mut s = self.conn();
        write_frame(&mut s, &json!({"op": "status"}), &[]).unwrap();
        read_frame(&mut s).unwrap().0
    }
}

impl Drop for Worker {
    fn drop(&mut self) { let _ = self.child.kill(); let _ = self.child.wait(); let _ = std::fs::remove_dir_all(&self.dir); }
}

/// (done, parts, ms to the first part with text)
fn call(s: &mut UnixStream, j: &Value) -> (Value, Vec<Value>, Option<f64>) {
    let t = Instant::now();
    write_frame(s, j, &[]).unwrap();
    let mut parts = Vec::new();
    let mut first = None;
    loop {
        let (r, _) = read_frame(s).unwrap();
        match r["type"].as_str() {
            Some("part") => {
                if first.is_none() && r["text"].as_str().is_some_and(|x| !x.is_empty()) { first = Some(t.elapsed().as_secs_f64() * 1e3); }
                parts.push(r)
            }
            _ => return (r, parts, first),
        }
    }
}

fn greq(job: &str, user: &str, max: u32, stop: &[&str], stream: bool) -> Value {
    let mut j = json!({"op": "generate", "job": job, "model": "granite-4.2-3b", "messages": [{"role": "user", "content": user}], "max_tokens": max, "stop": stop});
    if stream { j["stream"] = json!(true); }
    j
}

#[test]
#[ignore]
fn streamed_parts_concatenate_to_done_and_drop_frees_the_model() {
    let w = Worker::start("stream");
    let cases: &[(&str, u32, &[&str])] = &[
        ("Conta até vinte em português, por extenso, separado por vírgulas.", 120, &[]),
        ("Write three lines about rain. Use the word 'umbrella' once.", 80, &["umbrella"]),
        ("Escreve 日本語 e ção, depois explica em uma frase.", 60, &[]),
        ("List five fruits, one per line.", 60, &["\n\n"]),
    ];
    let mut s = w.conn();
    for (i, (u, max, stop)) in cases.iter().enumerate() {
        let (plain, pp, _) = call(&mut s, &greq(&format!("t-{i}"), u, *max, stop, false));
        assert_eq!(plain["type"], "done", "{plain}");
        assert!(pp.is_empty(), "no parts without stream");
        let t = Instant::now();
        let (d, parts, first) = call(&mut s, &greq(&format!("s-{i}"), u, *max, stop, true));
        let total = t.elapsed().as_secs_f64() * 1e3;
        assert_eq!(d["type"], "done", "{d}");
        assert_eq!(d["tokens"], plain["tokens"], "stream changes no token");
        assert_eq!(d["text"], plain["text"]);
        // done carries the full text (not only the last part's) and the parts add up to it, also
        // through a step whose text rewrote what was sent (part_delta: that part says "", its
        // tokens still go out, and later parts resume)
        let text: String = parts.iter().map(|p| p["text"].as_str().unwrap()).collect();
        assert_eq!(text, d["text"].as_str().unwrap(), "parts concatenate to done.text");
        let toks: Vec<Value> = parts.iter().flat_map(|p| p["tokens"].as_array().unwrap().clone()).collect();
        assert_eq!(Value::Array(toks), d["tokens"], "parts carry every token once");
        assert!(parts.iter().all(|p| p["channel"] == "text"));
        eprintln!("case {i}: {} tokens, {} parts, first text part {:.0} ms, done {:.0} ms", d["tokens"].as_array().unwrap().len(), parts.len(), first.unwrap_or(-1.0), total);
    }

    // drop mid-generation, with and without stream: the model is free again within a few steps
    for stream in [false, true] {
        let mut a = w.conn();
        let j = greq("victim", "Write a long story about a lighthouse keeper, at least 800 words.", 1000, &[], stream);
        write_frame(&mut a, &j, &[]).unwrap();
        // let it get well into decoding
        std::thread::sleep(Duration::from_millis(1500));
        let before = w.status();
        let t = Instant::now();
        drop(a);
        // a neighbour's short request on the same model: queued behind the victim until it is dropped
        let mut b = w.conn();
        let (d, _, _) = call(&mut b, &greq("neighbour", "Say hello.", 8, &[], false));
        let freed = t.elapsed().as_secs_f64() * 1e3;
        assert_eq!(d["type"], "done", "{d}");
        let solo = { let t = Instant::now(); let (d2, _, _) = call(&mut b, &greq("neighbour-2", "Say hello.", 8, &[], false)); assert_eq!(d2["tokens"], d["tokens"]); t.elapsed().as_secs_f64() * 1e3 };
        eprintln!("drop (stream {stream}): served before {}, neighbour done {freed:.0} ms after the drop; the same request alone {solo:.0} ms", before["served"]);
        // the victim's 1000 tokens take ~30 s here: finishing within a second proves it was dropped
        assert!(freed < solo + 1000.0, "neighbour waited {freed:.0} ms (solo {solo:.0} ms): the dropped run kept the model");
        let st = w.status();
        assert_eq!(st["queued"], 0, "{st}");
    }
}
