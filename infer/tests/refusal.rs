//! A worker with no usable device stays up and answers every work request `unavailable` at once,
//! keeps answering past the old 5 s refusal exit (which made systemd restart it in a loop), and
//! exits 0 once nobody has connected for `exit_s`. No GPU or weights needed: the Vulkan loader is
//! pointed at an ICD file that does not exist, so no device opens.
use serde_json::json;
use spirivia_infer::serve::{read_frame, write_frame};
use std::os::unix::net::UnixStream;
use std::process::Command;
use std::time::{Duration, Instant};

#[test]
fn no_device_answers_unavailable_and_exits_clean() {
    let dir = std::env::temp_dir().join(format!("gpud-test-refusal-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let sock = dir.join("gpu.sock");
    let cfg = json!({"socket": sock, "cache_dir": dir.join("pipelines"), "probe_dir": dir.join("probe"), "blob_dir": dir.join("blobs"), "exit_s": 8, "models": {}});
    std::fs::write(dir.join("cfg.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_spirivia-gpud")).arg("--config").arg(dir.join("cfg.json"))
        .env("VK_ICD_FILENAMES", dir.join("no-such-icd.json")).env("VK_DRIVER_FILES", dir.join("no-such-icd.json"))
        .spawn().unwrap();
    let t = Instant::now();
    while !sock.exists() { assert!(t.elapsed() < Duration::from_secs(20), "socket"); std::thread::sleep(Duration::from_millis(50)); }

    let ask = || {
        let mut s = UnixStream::connect(&sock).unwrap();
        write_frame(&mut s, &json!({"op": "hello", "version": 1}), &[]).unwrap();
        read_frame(&mut s).unwrap();
        let t = Instant::now();
        write_frame(&mut s, &json!({"op": "vad", "model": "pyannote-segmentation-vad", "job": "t"}), &[0u8; 64]).unwrap();
        let (r, _) = read_frame(&mut s).unwrap();
        (r, t.elapsed())
    };
    let (r, took) = ask();
    assert_eq!((r["type"].as_str(), r["kind"].as_str()), (Some("error"), Some("unavailable")), "{r}");
    assert!(took < Duration::from_secs(1), "{took:?}");
    // past the old refusal exit (5 s without messages): still up, still answering
    std::thread::sleep(Duration::from_secs(6));
    assert!(child.try_wait().unwrap().is_none(), "the worker exited during the refusal");
    let (r, took) = ask();
    assert_eq!(r["kind"].as_str(), Some("unavailable"), "{r}");
    assert!(took < Duration::from_secs(1), "{took:?}");
    // nobody connects for exit_s: a clean exit, which systemd does not restart
    let t = Instant::now();
    let code = loop {
        if let Some(c) = child.try_wait().unwrap() { break c; }
        assert!(t.elapsed() < Duration::from_secs(30), "the worker did not exit");
        std::thread::sleep(Duration::from_millis(100));
    };
    assert_eq!(code.code(), Some(0));
    let _ = std::fs::remove_dir_all(&dir);
}
