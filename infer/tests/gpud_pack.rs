//! Weights packed on demand: a worker configured with SOURCE checkpoints only packs a model into its
//! private blob dir on the first request, serves it, and a second worker start reuses that blob as is
//! (same file, no repack); a corrupted blob is detected on load and rebuilt, with the same results; a
//! missing source is an `input` error naming the option. The cache semantics themselves (address,
//! atomic write, verify, rebuild) run without a device in `cache_packs_once_verifies_and_rebuilds`.
//!
//! The worker test is #[ignore]: it needs the device and SPIRIVIA_R293_ONNX (the production WeSpeaker
//! resnet293-LM ONNX, the smallest served model).
mod common;
use serde_json::{json, Value};
use spirivia_infer::blob::{self, Format};
use spirivia_infer::serve::{f32_bytes, f32s, read_frame, write_frame};
use std::os::unix::fs::MetadataExt;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

fn tmpdir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("gpud-pack-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn blobs(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir).map(|r| r.filter_map(|e| e.ok().map(|e| e.path())).collect()).unwrap_or_default();
    v.sort();
    v
}

#[test]
fn cache_packs_once_verifies_and_rebuilds() {
    let d = tmpdir("unit");
    let src = d.join("src.bin");
    std::fs::write(&src, b"checkpoint v1").unwrap();
    let cache = d.join("blobs");
    let packs = std::cell::Cell::new(0);
    let pack = |out: &Path| {
        packs.set(packs.get() + 1);
        blob::write(out, &[("w".into(), vec![4, 4], (0..16).map(|x| x as f32).collect())], |_, _| Some(Format::F32)).map(drop)
    };
    let a = blob::cached(&cache, "t", std::slice::from_ref(&src), "opt v1", pack).unwrap();
    assert_eq!(packs.get(), 1);
    assert_eq!(blobs(&cache), vec![a.clone()], "only the blob is left (no partial files)");
    let ino = std::fs::metadata(&a).unwrap().ino();
    let b = blob::cached(&cache, "t", std::slice::from_ref(&src), "opt v1", pack).unwrap();
    assert_eq!((b.clone(), packs.get(), std::fs::metadata(&b).unwrap().ino()), (a.clone(), 1, ino), "reused, not repacked");

    // a flipped data byte: verify fails, the blob is rebuilt in place
    let mut bytes = std::fs::read(&a).unwrap();
    bytes[4096] ^= 0x40; // the first entry's data (the index fits in the first page)
    std::fs::write(&a, &bytes).unwrap();
    assert!(blob::Blob::open(&a).unwrap().verify().is_err());
    let c = blob::cached(&cache, "t", std::slice::from_ref(&src), "opt v1", pack).unwrap();
    assert_eq!((c.clone(), packs.get()), (a.clone(), 2));
    blob::Blob::open(&c).unwrap().verify().unwrap();

    // other content or other options: another address
    let o = blob::cached(&cache, "t", std::slice::from_ref(&src), "opt v2", pack).unwrap();
    std::fs::write(&src, b"checkpoint v2").unwrap();
    let p = blob::cached(&cache, "t", std::slice::from_ref(&src), "opt v1", pack).unwrap();
    assert!(o != a && p != a && o != p);
    assert_eq!(packs.get(), 4);

    // a failing pack leaves nothing behind
    let bad = blob::cached(&cache, "t", std::slice::from_ref(&src), "opt v3", |out: &Path| { std::fs::write(out, b"junk").unwrap(); Err(spirivia_infer::Error::Blob("boom".into())) });
    assert!(bad.is_err());
    assert_eq!(blobs(&cache).len(), 3, "{:?}", blobs(&cache));
    // a missing source is an error naming it
    let e = blob::cached(&cache, "t", &[d.join("nope")], "opt v1", pack).unwrap_err().to_string();
    assert!(e.contains("nope"), "{e}");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn hf_specs_resolve_in_the_hub_cache() {
    let d = tmpdir("hf");
    let repo = d.join("hub/models--org--m");
    std::fs::create_dir_all(repo.join("refs/refs/pr")).unwrap();
    std::fs::write(repo.join("refs/main"), "aaa\n").unwrap();
    std::fs::write(repo.join("refs/refs/pr/4"), "bbb").unwrap();
    // SAFETY: this test binary sets no other variable and reads it only here
    unsafe { std::env::set_var("HF_HUB_CACHE", d.join("hub")) };
    use spirivia_infer::serve::resolve_hf;
    assert_eq!(resolve_hf("hf:org/m"), repo.join("snapshots/aaa"));
    assert_eq!(resolve_hf("hf:org/m@refs/pr/4:model.safetensors"), repo.join("snapshots/bbb/model.safetensors"));
    assert_eq!(resolve_hf("hf:org/m@0123abc:a/vocab.json"), repo.join("snapshots/0123abc/a/vocab.json"));
    assert_eq!(resolve_hf("/plain/path"), PathBuf::from("/plain/path"));
    unsafe { std::env::remove_var("HF_HUB_CACHE") };
    let _ = std::fs::remove_dir_all(&d);
}

struct Worker { child: Child, sock: PathBuf }

impl Worker {
    /// A worker on `state` (socket, blobs, pipelines), configured by source paths only.
    fn start(state: &Path, models: Value) -> Worker {
        let sock = state.join("gpu.sock");
        let _ = std::fs::remove_file(&sock);
        let cfg = json!({"socket": sock, "blob_dir": state.join("blobs"), "cache_dir": state.join("pipelines"), "probe_dir": state.join("probe"),
            "validation": true, "exit_s": 60, "models": models});
        std::fs::write(state.join("cfg.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
        let child = Command::new(env!("CARGO_BIN_EXE_spirivia-gpud")).arg("--config").arg(state.join("cfg.json")).stdin(Stdio::null()).spawn().unwrap();
        let t = Instant::now();
        while !sock.exists() { assert!(t.elapsed() < Duration::from_secs(20), "socket"); std::thread::sleep(Duration::from_millis(50)); }
        Worker { child, sock }
    }
    fn embed(&self, audio: &[f32], spans: &[(usize, usize)]) -> (Value, Vec<u32>) {
        let mut s = UnixStream::connect(&self.sock).unwrap();
        write_frame(&mut s, &json!({"op": "hello", "version": 1}), &[]).unwrap();
        assert_eq!(read_frame(&mut s).unwrap().0["type"], "hello");
        write_frame(&mut s, &json!({"op": "embed_speakers", "job": "t", "spans": spans.iter().map(|s| [s.0, s.1]).collect::<Vec<_>>()}), &f32_bytes(audio)).unwrap();
        loop {
            let (r, b) = read_frame(&mut s).unwrap();
            if r["type"] != "part" { return (r, f32s(&b).iter().map(|x| x.to_bits()).collect()); }
        }
    }
}

impl Drop for Worker {
    fn drop(&mut self) { let _ = self.child.kill(); let _ = self.child.wait(); }
}

#[test]
#[ignore]
fn gpud_packs_sources_on_first_use_reuses_and_rebuilds() {
    let onnx = PathBuf::from(std::env::var("SPIRIVIA_R293_ONNX").expect("SPIRIVIA_R293_ONNX"));
    let state = tmpdir("worker");
    let blob_dir = state.join("blobs");
    let mut rng = common::Rng(7);
    let audio: Vec<f32> = (0..16000 * 4).map(|_| (rng.sym(0.3)) as f32).collect();
    let spans = [(0, 48000), (8000, 64000)];

    // nothing packed yet; the first request packs, serves
    assert!(blobs(&blob_dir).is_empty());
    let w = Worker::start(&state, json!({"resnet_onnx": onnx}));
    let (r, first) = w.embed(&audio, &spans);
    assert_eq!(r["type"], "done", "{r}");
    assert_eq!(first.len(), 2 * 512);
    let packed = blobs(&blob_dir);
    assert_eq!(packed.len(), 1, "one blob, no partial files: {packed:?}");
    assert!(packed[0].file_name().unwrap().to_str().unwrap().starts_with("resnet293-"));
    let m0 = std::fs::metadata(&packed[0]).unwrap();
    blob::Blob::open(&packed[0]).unwrap().verify().unwrap();
    drop(w);

    // a second start reuses the blob: same file (inode, mtime), same bits
    let w = Worker::start(&state, json!({"resnet_onnx": onnx}));
    let (r, again) = w.embed(&audio, &spans);
    assert_eq!(r["type"], "done", "{r}");
    assert_eq!(again, first);
    let m1 = std::fs::metadata(&packed[0]).unwrap();
    assert_eq!((m1.ino(), m1.mtime_nsec(), m1.mtime()), (m0.ino(), m0.mtime_nsec(), m0.mtime()), "not repacked");
    drop(w);

    // corrupt one data byte: the load detects it and rebuilds; same bits
    let mut f = std::fs::OpenOptions::new().read(true).write(true).open(&packed[0]).unwrap();
    use std::io::{Seek, SeekFrom, Write};
    let len = f.metadata().unwrap().len();
    f.seek(SeekFrom::Start(len / 2)).unwrap();
    f.write_all(&vec![0x5a; 1 << 20]).unwrap(); // a MiB in the middle of the (dense) weight data
    drop(f);
    assert!(blob::Blob::open(&packed[0]).unwrap().verify().is_err());
    let w = Worker::start(&state, json!({"resnet_onnx": onnx}));
    let (r, rebuilt) = w.embed(&audio, &spans);
    assert_eq!(r["type"], "done", "{r}");
    assert_eq!(rebuilt, first);
    assert_eq!(blobs(&blob_dir), packed);
    assert_ne!(std::fs::metadata(&packed[0]).unwrap().ino(), m0.ino(), "rebuilt (renamed into place)");
    blob::Blob::open(&packed[0]).unwrap().verify().unwrap();
    drop(w);

    // a missing source: an input error naming the option, no fallback
    let w = Worker::start(&state, json!({"resnet_onnx": state.join("missing.onnx")}));
    let (r, _) = w.embed(&audio, &spans);
    assert_eq!((r["type"].as_str(), r["kind"].as_str()), (Some("error"), Some("input")), "{r}");
    assert!(r["message"].as_str().unwrap_or_default().contains("resnet_onnx"), "{r}");
    drop(w);
    let _ = std::fs::remove_dir_all(&state);
}
