//! Local sockets: the one transport between Spirivia's processes (the jobs
//! service and its clients, the GPU worker and its clients, the app's control
//! socket), on every platform, through `interprocess`.
//!
//! Every endpoint is named by a path. On Unix it is a Unix-domain socket at
//! that path. On Windows it is a named pipe whose name is derived from the
//! path, so callers name endpoints the same way everywhere.
//!
//! A server owns its name through a lock: [`LocalListener::bind`] first takes
//! an exclusive lock on `<path>.lock` and holds it for the process's life, so
//! exactly one process serves a path, a socket file left by a crash is known
//! to be stale (its server would hold the lock), and a second server learns
//! it is second without disturbing the first. Under systemd socket activation
//! the manager owns the name instead and passes the socket ([`LocalListener::activated`]).

use interprocess::local_socket::{prelude::*, ListenerOptions, Name};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// The platform's name for the endpoint at `path`.
fn name(path: &Path) -> io::Result<Name<'static>> {
    #[cfg(unix)]
    {
        use interprocess::local_socket::GenericFilePath;
        path.to_path_buf().into_os_string().to_fs_name::<GenericFilePath>().map(Name::into_owned)
    }
    #[cfg(not(unix))]
    {
        use interprocess::local_socket::GenericNamespaced;
        pipe_name(path).to_ns_name::<GenericNamespaced>().map(Name::into_owned)
    }
}

/// A named pipe's name from a path: the path itself, every character that is
/// not a letter, digit, `.`, `-` or `_` replaced by `-` (`\\.\pipe\` comes first).
#[cfg_attr(unix, allow(dead_code))]
fn pipe_name(path: &Path) -> String {
    path.to_string_lossy().chars().map(|c| if c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_') { c } else { '-' }).collect()
}

/// One connection, either end.
#[derive(Debug)]
pub struct LocalStream(interprocess::local_socket::Stream);

impl LocalStream {
    pub fn connect(path: impl AsRef<Path>) -> io::Result<LocalStream> {
        interprocess::local_socket::Stream::connect(name(path.as_ref())?).map(LocalStream)
    }
    /// None: block as long as it takes.
    pub fn set_read_timeout(&self, t: Option<Duration>) -> io::Result<()> {
        self.0.set_recv_timeout(t)
    }
    pub fn set_write_timeout(&self, t: Option<Duration>) -> io::Result<()> {
        self.0.set_send_timeout(t)
    }
    pub fn try_clone(&self) -> io::Result<LocalStream> {
        interprocess::TryClone::try_clone(&self.0).map(LocalStream)
    }

    #[cfg(unix)]
    fn fd(&self) -> std::os::fd::RawFd {
        use std::os::fd::{AsFd, AsRawFd};
        match &self.0 {
            interprocess::local_socket::Stream::UdSocket(s) => s.as_fd().as_raw_fd(),
        }
    }

    /// The other end is fully gone (closed, or shut down both halves): nobody
    /// reads what is written any more. A peer that only shut down its writing
    /// half (sent its request, still reading the reply) is NOT closed: that is a
    /// legal client, so this keys on POLLHUP (both directions down), never on
    /// POLLRDHUP or a zero-byte read, which a half-close also produces. Does not
    /// block or consume input, so a request the peer queued behind the current
    /// one stays readable. A server waiting on long work polls this to drop work
    /// nobody will read. Unknown (false) where the platform cannot say.
    pub fn peer_closed(&self) -> bool {
        #[cfg(unix)]
        {
            let mut p = libc::pollfd { fd: self.fd(), events: 0, revents: 0 };
            // SAFETY: one valid pollfd, timeout 0 (never blocks). POLLHUP and POLLERR
            // are reported whatever `events` asks for.
            let n = unsafe { libc::poll(&mut p, 1, 0) };
            n > 0 && p.revents & (libc::POLLHUP | libc::POLLERR | libc::POLLNVAL) != 0
        }
        #[cfg(not(unix))]
        false
    }

    /// Close both directions now (the value itself stays, so a caller that
    /// keeps it can still be dropped later). The peer sees end of stream.
    pub fn shutdown(&self) -> io::Result<()> {
        #[cfg(unix)]
        // SAFETY: the fd is this stream's, open for its whole life
        if unsafe { libc::shutdown(self.fd(), libc::SHUT_RDWR) } != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }
}

impl Read for LocalStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.0.read(buf)
    }
}
impl Read for &LocalStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        (&self.0).read(buf)
    }
}
impl Write for LocalStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0.write(buf)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.0.flush()
    }
}
impl Write for &LocalStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        (&self.0).write(buf)
    }
    fn flush(&mut self) -> io::Result<()> {
        (&self.0).flush()
    }
}

/// What a server that bound its own name holds: the lock, and (Unix) the
/// identity of the socket file it created.
#[derive(Debug)]
struct Own {
    _lock: std::fs::File,
    #[cfg(unix)]
    ino: (u64, u64),
}

/// A listening endpoint.
#[derive(Debug)]
pub struct LocalListener {
    l: interprocess::local_socket::Listener,
    path: PathBuf,
    /// None: passed by systemd (socket activation), whose manager owns the name.
    own: Option<Own>,
}

/// The error a second server gets: kind `AddrInUse`.
fn served_by_another(path: &Path) -> io::Error {
    io::Error::new(io::ErrorKind::AddrInUse, format!("{} is served by another process", path.display()))
}

impl LocalListener {
    /// The socket systemd passed this process, if any; else [`bind`](Self::bind).
    pub fn activated_or_bind(path: &Path) -> io::Result<LocalListener> {
        match Self::activated(path) {
            Some(l) => Ok(l),
            None => Self::bind(path),
        }
    }

    /// The socket systemd passed this process (`LISTEN_PID` is this process,
    /// `LISTEN_FDS` >= 1: fd 3), once. `path` is what it is called (for messages).
    #[cfg(unix)]
    pub fn activated(path: &Path) -> Option<LocalListener> {
        use std::os::fd::FromRawFd;
        use std::sync::atomic::{AtomicBool, Ordering};
        static TAKEN: AtomicBool = AtomicBool::new(false);
        let pid: u32 = std::env::var("LISTEN_PID").ok()?.parse().ok()?;
        let n: u32 = std::env::var("LISTEN_FDS").ok()?.parse().ok()?;
        if pid != std::process::id() || n < 1 || TAKEN.swap(true, Ordering::SeqCst) {
            return None;
        }
        // SAFETY: systemd hands fd 3 to this process (LISTEN_PID) and nothing
        // else in it owns fd 3 (taken once, above). Close-on-exec, so the
        // jobs and workers this process starts do not hold the listener.
        let fd = unsafe {
            libc::fcntl(3, libc::F_SETFD, libc::FD_CLOEXEC);
            std::os::fd::OwnedFd::from_raw_fd(3)
        };
        let l = interprocess::os::unix::uds_local_socket::Listener::from(fd);
        Some(LocalListener { l: l.into(), path: path.to_path_buf(), own: None })
    }

    #[cfg(not(unix))]
    pub fn activated(_path: &Path) -> Option<LocalListener> {
        None
    }

    /// Serve `path`: take `<path>.lock` (another holder: `AddrInUse`, and
    /// nothing of theirs is touched), then remove whatever socket file a dead
    /// server left there and bind. A folder made here is owner-only; an
    /// existing one is left as it is.
    pub fn bind(path: &Path) -> io::Result<LocalListener> {
        if let Some(d) = path.parent().filter(|d| !d.as_os_str().is_empty() && !d.exists()) {
            use spirivia_paths::platform::OwnerOnly;
            std::fs::DirBuilder::new().recursive(true).owner_only().create(d)?;
        }
        let mut lp = path.as_os_str().to_owned();
        lp.push(".lock");
        let lock = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(PathBuf::from(lp))?;
        if lock.try_lock().is_err() {
            return Err(served_by_another(path));
        }
        // Ours now: a socket file here belongs to nobody.
        #[cfg(unix)]
        let _ = std::fs::remove_file(path);
        let l = ListenerOptions::new().name(name(path)?).reclaim_name(false).create_sync().map_err(|e| if e.kind() == io::ErrorKind::AddrInUse { served_by_another(path) } else { e })?;
        #[cfg(unix)]
        let own = {
            use std::os::unix::fs::{MetadataExt, PermissionsExt};
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
            let m = std::fs::metadata(path)?;
            Own { _lock: lock, ino: (m.dev(), m.ino()) }
        };
        #[cfg(not(unix))]
        let own = Own { _lock: lock };
        Ok(LocalListener { l, path: path.to_path_buf(), own: Some(own) })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Passed by systemd rather than bound here.
    pub fn is_activated(&self) -> bool {
        self.own.is_none()
    }

    pub fn accept(&self) -> io::Result<LocalStream> {
        self.l.accept().map(LocalStream)
    }

    /// Accept without blocking: `accept` then answers `WouldBlock` when nobody waits. The streams it
    /// returns block as before.
    pub fn set_nonblocking_accept(&self) -> io::Result<()> {
        self.l.set_nonblocking(interprocess::local_socket::ListenerNonblockingMode::Accept)
    }

    /// Whether a connection waits to be accepted, waiting up to `timeout` for one (zero: look and
    /// return). A named pipe cannot tell, so it always says yes.
    #[cfg(unix)]
    pub fn pending(&self, timeout: Duration) -> io::Result<bool> {
        use std::os::fd::{AsFd, AsRawFd};
        #[allow(unreachable_patterns)]
        let fd = match &self.l { interprocess::local_socket::Listener::UdSocket(u) => u.as_fd().as_raw_fd(), _ => return Ok(true) };
        let mut p = libc::pollfd { fd, events: libc::POLLIN, revents: 0 };
        let ms = timeout.as_millis().min(i32::MAX as u128) as i32;
        // SAFETY: one pollfd, valid for the call; the listener outlives it.
        match unsafe { libc::poll(&mut p, 1, ms) } {
            r if r < 0 => { let e = io::Error::last_os_error(); if e.kind() == io::ErrorKind::Interrupted { Ok(false) } else { Err(e) } }
            r => Ok(r > 0 && p.revents & libc::POLLIN != 0),
        }
    }

    #[cfg(not(unix))]
    pub fn pending(&self, _timeout: Duration) -> io::Result<bool> {
        Ok(true)
    }

    pub fn incoming(&self) -> impl Iterator<Item = io::Result<LocalStream>> + '_ {
        std::iter::repeat_with(move || self.accept())
    }

    /// Whether a client connecting to the path still reaches this listener.
    /// A bound Unix socket whose file was deleted or replaced reaches nobody;
    /// a passed one is the manager's to keep, and a named pipe cannot be taken.
    pub fn reachable(&self) -> bool {
        #[cfg(unix)]
        if let Some(o) = &self.own {
            use std::os::unix::fs::MetadataExt;
            return std::fs::symlink_metadata(&self.path).is_ok_and(|m| (m.dev(), m.ino()) == o.ino);
        }
        true
    }

    /// Stop serving: a socket file this process created is removed while it
    /// is still this one's (a passed socket stays the manager's). The lock
    /// goes with the process.
    pub fn close(&self) {
        #[cfg(unix)]
        if self.own.is_some() && self.reachable() {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

impl Drop for LocalListener {
    fn drop(&mut self) {
        self.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("sp-ipc-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    #[test]
    fn a_second_server_is_refused_and_the_first_keeps_serving() {
        let d = dir("two");
        let p = d.join("s.sock");
        let a = LocalListener::bind(&p).unwrap();
        let e = LocalListener::bind(&p).unwrap_err();
        assert_eq!(e.kind(), io::ErrorKind::AddrInUse, "{e}");
        let t = std::thread::spawn(move || {
            let mut s = a.accept().unwrap();
            let mut b = [0u8; 2];
            s.read_exact(&mut b).unwrap();
            s.write_all(&b).unwrap();
            a
        });
        let mut c = LocalStream::connect(&p).unwrap();
        c.write_all(b"hi").unwrap();
        let mut b = [0u8; 2];
        c.read_exact(&mut b).unwrap();
        assert_eq!(&b, b"hi");
        let a = t.join().unwrap();
        assert!(a.reachable());
        a.close();
        #[cfg(unix)]
        assert!(!p.exists());
        let _ = std::fs::remove_dir_all(d);
    }

    /// A socket file left by a server that died (it holds no lock) is stale:
    /// the next server replaces it.
    #[cfg(unix)]
    #[test]
    fn a_dead_servers_socket_file_is_replaced() {
        let d = dir("stale");
        std::fs::create_dir_all(&d).unwrap();
        let p = d.join("s.sock");
        drop(std::os::unix::net::UnixListener::bind(&p).unwrap());
        assert!(p.exists() && LocalStream::connect(&p).is_err());
        let l = LocalListener::bind(&p).unwrap();
        assert!(LocalStream::connect(&p).is_ok());
        // The file deleted under it: nobody reaches it any more, and it says so.
        std::fs::remove_file(&p).unwrap();
        assert!(!l.reachable());
        let _ = std::fs::remove_dir_all(d);
    }

    /// A closed peer is seen without reading, and an open one that queued
    /// bytes is not mistaken for closed (the bytes stay readable).
    #[cfg(unix)]
    #[test]
    fn a_closed_peer_is_seen_without_reading() {
        let d = dir("peer");
        let p = d.join("s.sock");
        let l = LocalListener::bind(&p).unwrap();
        let mut c = LocalStream::connect(&p).unwrap();
        let mut s = l.accept().unwrap();
        assert!(!s.peer_closed());
        c.write_all(b"next").unwrap();
        assert!(!s.peer_closed());
        c.shutdown().unwrap();
        assert!(s.peer_closed());
        let mut b = [0u8; 4];
        s.read_exact(&mut b).unwrap();
        assert_eq!(&b, b"next");
        let c2 = LocalStream::connect(&p).unwrap();
        let s2 = l.accept().unwrap();
        drop(c2);
        assert!(s2.peer_closed());
        let _ = std::fs::remove_dir_all(d);
    }

    /// A peer that shut down only its writing half still reads the reply, so it
    /// is not closed; once it closes, it is.
    #[cfg(unix)]
    #[test]
    fn a_half_closed_peer_is_not_closed() {
        let d = dir("half");
        let p = d.join("s.sock");
        let l = LocalListener::bind(&p).unwrap();
        let mut c = LocalStream::connect(&p).unwrap();
        let mut s = l.accept().unwrap();
        c.write_all(b"req!").unwrap();
        // SAFETY: c's own fd, open
        assert_eq!(unsafe { libc::shutdown(c.fd(), libc::SHUT_WR) }, 0);
        assert!(!s.peer_closed());
        let mut b = [0u8; 4];
        s.read_exact(&mut b).unwrap();
        assert_eq!(s.read(&mut b).unwrap(), 0, "end of the request stream");
        assert!(!s.peer_closed(), "still not closed after reading to EOF");
        s.write_all(b"done").unwrap();
        c.read_exact(&mut b).unwrap();
        assert_eq!(&b, b"done");
        drop(c);
        assert!(s.peer_closed());
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn pipe_names_keep_only_safe_characters() {
        assert_eq!(pipe_name(Path::new(r"C:\Users\a b\AppData\Local\Temp\spirivia\jobs.sock")), "C--Users-a-b-AppData-Local-Temp-spirivia-jobs.sock");
    }
}
