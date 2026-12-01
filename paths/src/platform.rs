//! Platform services that only some targets have, behind one name each so
//! the callers compile everywhere and fail in words where the service is
//! missing. Each item here is a seam a later step replaces (the local-socket
//! transport of plan step 7 retires `UnixStream`).

/// The GPU worker and jobs sockets. On Unix this is std's `UnixStream`.
#[cfg(unix)]
pub use std::os::unix::net::UnixStream;

/// Off Unix std has no Unix-domain stream: every connect fails with
/// [`unsupported`], so nothing of this type is ever constructed.
#[cfg(not(unix))]
#[derive(Debug)]
pub enum UnixStream {}

#[cfg(not(unix))]
impl UnixStream {
    pub fn connect<P: AsRef<std::path::Path>>(_path: P) -> std::io::Result<UnixStream> {
        Err(unsupported("Unix-domain sockets (the GPU worker and jobs transport)"))
    }
    pub fn try_clone(&self) -> std::io::Result<UnixStream> {
        match *self {}
    }
    pub fn set_read_timeout(&self, _d: Option<std::time::Duration>) -> std::io::Result<()> {
        match *self {}
    }
    pub fn set_write_timeout(&self, _d: Option<std::time::Duration>) -> std::io::Result<()> {
        match *self {}
    }
    pub fn shutdown(&self, _how: std::net::Shutdown) -> std::io::Result<()> {
        match *self {}
    }
}

#[cfg(not(unix))]
impl std::io::Read for UnixStream {
    fn read(&mut self, _buf: &mut [u8]) -> std::io::Result<usize> {
        match *self {}
    }
}

#[cfg(not(unix))]
impl std::io::Write for UnixStream {
    fn write(&mut self, _buf: &[u8]) -> std::io::Result<usize> {
        match *self {}
    }
    fn flush(&mut self) -> std::io::Result<()> {
        match *self {}
    }
}

/// The error a missing platform service returns: kind `Unsupported`, and a
/// message naming the service and saying it is this platform, not a fault.
pub fn unsupported(what: &str) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::Unsupported, format!("{what} is unsupported on this platform ({})", std::env::consts::OS))
}

/// Private files and folders: 0600 and 0700 on Unix. Off Unix the user's
/// own profile folders (and its temp dir) already carry an owner-only ACL,
/// so this adds nothing there.
pub trait OwnerOnly {
    fn owner_only(&mut self) -> &mut Self;
}

impl OwnerOnly for std::fs::OpenOptions {
    fn owner_only(&mut self) -> &mut Self {
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(self, 0o600);
        self
    }
}

impl OwnerOnly for std::fs::DirBuilder {
    fn owner_only(&mut self) -> &mut Self {
        #[cfg(unix)]
        std::os::unix::fs::DirBuilderExt::mode(self, 0o700);
        self
    }
}

/// Make an existing folder owner-only (0700) on Unix; nothing elsewhere.
pub fn restrict_dir(dir: &std::path::Path) -> std::io::Result<()> {
    #[cfg(unix)]
    return std::fs::set_permissions(dir, std::os::unix::fs::PermissionsExt::from_mode(0o700));
    #[cfg(not(unix))]
    return { let _ = dir; Ok(()) };
}
