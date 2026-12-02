//! Platform services that only some targets have, behind one name each so
//! the callers compile everywhere and fail in words where the service is
//! missing. Local sockets are `spirivia-ipc`, on every platform.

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
