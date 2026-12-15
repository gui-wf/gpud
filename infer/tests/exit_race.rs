//! Connections that arrive while the worker decides to exit are all served. The test plays systemd:
//! it owns the listening socket, passes it to each worker as fd 3 (LISTEN_PID, LISTEN_FDS), and
//! starts the next worker when the last one has exited and a connection waits. Clients connect at
//! random moments around the idle exit (`exit_s` 1) and each must get its answer, never a closed
//! connection. No GPU: the worker has no device and answers `unavailable` (tests/refusal.rs).
use serde_json::json;
use spirivia_infer::serve::{read_frame, write_frame};
use std::os::fd::AsRawFd;
use std::os::unix::net::{UnixListener, UnixStream};
use std::os::unix::process::CommandExt;
use std::process::{Child, Command};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

fn spawn(dir: &std::path::Path, fd: i32) -> Child {
    let mut c = Command::new("sh");
    c.arg("-c").arg("LISTEN_PID=$$ LISTEN_FDS=1 exec \"$0\" --config \"$1\"").arg(env!("CARGO_BIN_EXE_spirivia-gpud")).arg(dir.join("cfg.json"))
        .env("VK_ICD_FILENAMES", dir.join("no-such-icd.json")).env("VK_DRIVER_FILES", dir.join("no-such-icd.json"));
    // SAFETY: dup2 only, between fork and exec
    unsafe { c.pre_exec(move || if libc::dup2(fd, 3) < 0 { Err(std::io::Error::last_os_error()) } else { Ok(()) }); }
    c.spawn().unwrap()
}

fn readable(fd: i32, ms: i32) -> bool {
    let mut p = libc::pollfd { fd, events: libc::POLLIN, revents: 0 };
    unsafe { libc::poll(&mut p, 1, ms) > 0 }
}

#[test]
fn a_connect_during_the_exit_check_is_served() {
    let dir = std::env::temp_dir().join(format!("gpud-test-exit-race-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let sock = dir.join("gpu.sock");
    let l = UnixListener::bind(&sock).unwrap();
    let fd = l.as_raw_fd();
    let cfg = json!({"socket": sock, "cache_dir": dir.join("pipelines"), "probe_dir": dir.join("probe"), "blob_dir": dir.join("blobs"), "exit_s": 1, "models": {}});
    std::fs::write(dir.join("cfg.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();

    // the supervisor: one worker at a time; after an exit, the next starts on the next connection
    let stop = Arc::new(AtomicBool::new(false));
    let exits = Arc::new(AtomicUsize::new(0));
    let sup = {
        let (stop, exits, dir) = (stop.clone(), exits.clone(), dir.clone());
        std::thread::spawn(move || {
            let mut child: Option<Child> = None;
            while !stop.load(Ordering::SeqCst) {
                if let Some(c) = child.as_mut() {
                    if let Some(st) = c.try_wait().unwrap() { assert_eq!(st.code(), Some(0)); exits.fetch_add(1, Ordering::SeqCst); child = None; }
                    else { std::thread::sleep(Duration::from_millis(5)); }
                } else if readable(fd, 20) { child = Some(spawn(&dir, fd)); }
            }
            if let Some(mut c) = child { let _ = c.kill(); let _ = c.wait(); }
        })
    };

    let ask = || -> Result<String, String> {
        let mut s = UnixStream::connect(&sock).map_err(|e| e.to_string())?;
        s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
        write_frame(&mut s, &json!({"op": "hello", "version": 1}), &[]).map_err(|e| format!("hello write: {e}"))?;
        read_frame(&mut s).map_err(|e| format!("hello read: {e}"))?;
        write_frame(&mut s, &json!({"op": "vad", "model": "pyannote-segmentation-vad", "job": "t"}), &[0u8; 64]).map_err(|e| format!("request write: {e}"))?;
        let (r, _) = read_frame(&mut s).map_err(|e| format!("answer read: {e}"))?;
        Ok(r["kind"].as_str().unwrap_or("").to_string())
    };
    // the worker checks for its exit every 0.5 s once idle 1 s: connect across that span, often
    let mut rng = 0x9e3779b97f4a7c15u64;
    let t = Instant::now();
    let mut served = 0;
    while t.elapsed() < Duration::from_secs(40) {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        std::thread::sleep(Duration::from_millis(900 + rng % 1700));
        assert_eq!(ask().as_deref(), Ok("unavailable"), "after {served} served and {} exits", exits.load(Ordering::SeqCst));
        served += 1;
    }
    stop.store(true, Ordering::SeqCst);
    sup.join().unwrap();
    eprintln!("{served} served across {} worker exits", exits.load(Ordering::SeqCst));
    assert!(exits.load(Ordering::SeqCst) >= 3, "the clients never met an exit");
    let _ = std::fs::remove_dir_all(&dir);
}
