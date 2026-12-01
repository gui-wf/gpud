//! This crate alone against a private spirivia-gpud: hello, status, an input error, then `generate`
//! greedy (twice, the same tokens), seeded sampling (twice, the same tokens) and a stop string.
//! Needs the GPU, so it is ignored by default. Run it with
//!   SPIRIVIA_GPUD=<path to spirivia-gpud> SPIRIVIA_GPUD_LM=<granite-4.2-3b checkpoint: hf:... or a dir>
//!   [SPIRIVIA_GPUD_BLOBS=<blob dir to reuse>] cargo test -p spirivia-infer-client -- --ignored
//! The worker gets its own socket, config and state under a fresh 0700 directory, and is killed by
//! its own PID at the end.

use spirivia_infer_client::{Client, Error, Fail, GRANITE_LM, GenerateRequest, Message};
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

struct Worker { child: Child, dir: PathBuf }
impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn worker() -> Option<(Worker, PathBuf)> {
    let (Some(bin), Some(lm)) = (std::env::var_os("SPIRIVIA_GPUD"), std::env::var("SPIRIVIA_GPUD_LM").ok()) else {
        eprintln!("SPIRIVIA_GPUD and SPIRIVIA_GPUD_LM unset: nothing to talk to");
        return None;
    };
    let dir = std::env::temp_dir().join(format!("spirivia-infer-client-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)).unwrap();
    let sock = dir.join("gpu.sock");
    let blobs = std::env::var_os("SPIRIVIA_GPUD_BLOBS").map(PathBuf::from).unwrap_or_else(|| dir.join("blobs"));
    let cfg = serde_json::json!({"socket": sock, "blob_dir": blobs, "cache_dir": dir.join("cache"), "probe_dir": dir.join("probe"),
        "models": {"granite_lm_dir": lm}, "idle_s": 600, "exit_s": 600, "reserve_mb": 2048});
    std::fs::write(dir.join("cfg.json"), cfg.to_string()).unwrap();
    let child = Command::new(bin).arg("--config").arg(dir.join("cfg.json")).stdin(Stdio::null()).spawn().unwrap();
    let mut w = Worker { child, dir };
    let t0 = Instant::now();
    while !sock.exists() {
        assert!(w.child.try_wait().unwrap().is_none(), "spirivia-gpud exited before listening");
        assert!(t0.elapsed() < Duration::from_secs(300), "no socket after 300 s");
        std::thread::sleep(Duration::from_millis(200));
    }
    Some((w, sock))
}

#[test]
#[ignore]
fn this_crate_alone_talks_to_a_private_gpud() {
    let Some((w, sock)) = worker() else { return };
    let mut c = Client::connect(&sock).unwrap();
    let st = c.status().unwrap();
    assert_eq!(st.pid, w.child.id(), "status comes from the worker we started");

    // the worker's input check: a model it does not have
    match c.generate(&GenerateRequest::raw("no-such-model", "x"), "") {
        Err(Error::Worker(Fail::Input(m))) => assert!(m.contains("unknown model"), "{m}"),
        other => panic!("expected an input error, got {other:?}"),
    }

    let msgs = vec![Message::new("system", "Answer in one short sentence."), Message::new("user", "What colour is the sky on a clear day?")];
    let greedy = GenerateRequest { max_tokens: 12, ..GenerateRequest::chat(GRANITE_LM, msgs.clone()) };
    let a = c.generate(&greedy, "client-test").unwrap();
    assert!(!a.out.tokens.is_empty() && a.out.tokens.len() <= 12, "{} tokens", a.out.tokens.len());
    assert!(matches!(a.out.finish_reason.as_str(), "stop" | "length"), "{}", a.out.finish_reason);
    assert!(a.out.prompt_tokens > 10 && !a.out.text.is_empty());
    assert!(a.cost.gpu_s > 0.0 && a.cost.cpu_s > 0.0, "cost {:?}", a.cost);
    assert!(!a.backend.is_empty() && a.model == GRANITE_LM);
    let b = Client::connect(&sock).unwrap().generate(&greedy, "client-test").unwrap();
    assert_eq!(a.out.tokens, b.out.tokens, "greedy is deterministic, across connections too");

    let sampled = GenerateRequest { temperature: 0.9, top_p: 0.95, seed: 7, ..greedy.clone() };
    let s1 = c.generate(&sampled, "").unwrap();
    let s2 = c.generate(&sampled, "").unwrap();
    assert_eq!(s1.out.tokens, s2.out.tokens, "a seeded request gives the same tokens");

    // a stop string at the very start of the greedy text: nothing before it, finish "stop"
    let head: String = a.out.text.chars().take(3).collect();
    let stopped = c.generate(&GenerateRequest { stop: vec![head.clone()], ..greedy }, "").unwrap();
    assert_eq!((stopped.out.text.as_str(), stopped.out.finish_reason.as_str()), ("", "stop"), "stop {head:?}");
    assert!(stopped.out.tokens.len() <= a.out.tokens.len());
    drop(w);
}
