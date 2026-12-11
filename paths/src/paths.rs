//! The one place Spirivia decides where its files live.
//!
//! Every crate asks here instead of reading `HOME` or `XDG_*` itself. The
//! base directories are returned without the `spirivia` component; callers
//! join their own subpath.
//!
//! - Linux and the other XDG Unixes: the XDG Base Directory spec, exactly the
//!   paths Spirivia used before this module existed (`$XDG_CONFIG_HOME`, else
//!   `$HOME/.config`, and so on). A relative or empty `XDG_*` value is ignored,
//!   as the spec requires.
//! - macOS and Windows: the platform's own folders through `dirs`
//!   (`~/Library/Application Support`, `%APPDATA%`, ...). State has no
//!   platform folder there and lands in the local data dir.
//! - Home is `$HOME`, else `%USERPROFILE%` (Windows sets no `HOME`).

use std::ffi::OsString;
use std::path::{Path, PathBuf};

/// An environment lookup: the process environment in production, a map in tests.
type Env<'a> = &'a dyn Fn(&str) -> Option<OsString>;

fn process_env(k: &str) -> Option<OsString> {
    std::env::var_os(k)
}

/// A set, non-empty value.
fn non_empty(env: Env, k: &str) -> Option<PathBuf> {
    env(k).filter(|v| !v.is_empty()).map(PathBuf::from)
}

/// A set, absolute value (the XDG spec ignores relative ones).
fn absolute(env: Env, k: &str) -> Option<PathBuf> {
    non_empty(env, k).filter(|p| p.is_absolute())
}

fn home_in(env: Env) -> Option<PathBuf> {
    non_empty(env, "HOME").or_else(|| non_empty(env, "USERPROFILE"))
}

/// The XDG rule: `$var` when absolute, else `$HOME/<fallback>`.
#[cfg_attr(any(target_os = "macos", windows), allow(dead_code))]
fn xdg_in(env: Env, var: &str, fallback: &str) -> Option<PathBuf> {
    absolute(env, var).or_else(|| home_in(env).map(|h| h.join(fallback)))
}

#[cfg_attr(any(target_os = "macos", windows), allow(dead_code))]
fn runtime_in(env: Env) -> PathBuf {
    absolute(env, "XDG_RUNTIME_DIR").unwrap_or_else(std::env::temp_dir)
}

/// The user's home: `$HOME`, else `%USERPROFILE%`.
pub fn home_dir() -> Option<PathBuf> {
    home_in(&process_env)
}

/// Settings (`~/.config`; `~/Library/Application Support`; `%APPDATA%`).
pub fn config_dir() -> Option<PathBuf> {
    #[cfg(any(target_os = "macos", windows))]
    return dirs::config_dir();
    #[cfg(not(any(target_os = "macos", windows)))]
    return xdg_in(&process_env, "XDG_CONFIG_HOME", ".config");
}

/// Data the user would miss (`~/.local/share`; `~/Library/Application Support`; `%APPDATA%`).
pub fn data_dir() -> Option<PathBuf> {
    #[cfg(any(target_os = "macos", windows))]
    return dirs::data_dir();
    #[cfg(not(any(target_os = "macos", windows)))]
    return xdg_in(&process_env, "XDG_DATA_HOME", ".local/share");
}

/// State that survives restarts but is not worth backing up
/// (`~/.local/state`; elsewhere the local data dir).
pub fn state_dir() -> Option<PathBuf> {
    #[cfg(any(target_os = "macos", windows))]
    return dirs::data_local_dir();
    #[cfg(not(any(target_os = "macos", windows)))]
    return xdg_in(&process_env, "XDG_STATE_HOME", ".local/state");
}

/// Regenerable caches (`~/.cache`; `~/Library/Caches`; `%LOCALAPPDATA%`).
pub fn cache_dir() -> Option<PathBuf> {
    #[cfg(any(target_os = "macos", windows))]
    return dirs::cache_dir();
    #[cfg(not(any(target_os = "macos", windows)))]
    return xdg_in(&process_env, "XDG_CACHE_HOME", ".cache");
}

/// Sockets and per-session files: `$XDG_RUNTIME_DIR`, else the temp dir
/// (macOS and Windows give each user their own temp dir).
pub fn runtime_dir() -> PathBuf {
    #[cfg(any(target_os = "macos", windows))]
    return std::env::temp_dir();
    #[cfg(not(any(target_os = "macos", windows)))]
    return runtime_in(&process_env);
}

/// Spirivia's own sockets and per-session files: `<runtime>/spirivia`, or
/// under Flatpak `$XDG_RUNTIME_DIR/app/<app id>`, the one runtime folder the
/// sandbox shares between the app's processes (and with the host).
pub fn app_runtime_dir() -> PathBuf {
    app_runtime_in(&process_env, runtime_dir())
}

fn app_runtime_in(env: Env, run: PathBuf) -> PathBuf {
    match non_empty(env, "FLATPAK_ID") {
        Some(id) => run.join("app").join(id),
        None => run.join("spirivia"),
    }
}

/// [`state_dir`], or `<temp>/.local/state` with no home at all (what the
/// daemons used before: a service with no `HOME` still gets somewhere to write).
pub fn state_dir_or_temp() -> PathBuf {
    state_dir().unwrap_or_else(|| std::env::temp_dir().join(".local/state"))
}

/// The Hugging Face hub cache, in huggingface_hub's own order:
/// `$HF_HUB_CACHE`, else `$HF_HOME/hub`, else `<cache_dir>/huggingface/hub`.
pub fn hf_hub_cache() -> Option<PathBuf> {
    non_empty(&process_env, "HF_HUB_CACHE")
        .or_else(|| non_empty(&process_env, "HF_HOME").map(|h| h.join("hub")))
        .or_else(|| cache_dir().map(|c| c.join("huggingface/hub")))
}

/// systemd's `%t` (runtime dir) and `%S` (state dir) in a configured path.
/// The Nix module writes them so the config holds no per-user absolute path;
/// on hosts without systemd this is what gives them meaning.
pub fn expand_specifiers(p: &str) -> PathBuf {
    if !p.contains('%') {
        return PathBuf::from(p);
    }
    let run = runtime_dir();
    let state = state_dir_or_temp();
    PathBuf::from(p.replace("%t", &run.to_string_lossy()).replace("%S", &state.to_string_lossy()))
}

/// The read-only resources shipped with the app:
/// - Flatpak: `/app/share`;
/// - a macOS bundle: `<App>.app/Contents/Resources`;
/// - otherwise `<exe dir>/../share` (a Nix store path, an install prefix, a Windows install dir).
pub fn resource_dir() -> Option<PathBuf> {
    if std::env::var_os("FLATPAK_ID").is_some() {
        return Some(PathBuf::from("/app/share"));
    }
    let exe = std::env::current_exe().ok()?;
    resource_dir_for(&exe)
}

fn resource_dir_for(exe: &Path) -> Option<PathBuf> {
    let bin = exe.parent()?;
    let prefix = bin.parent()?;
    if bin.file_name().is_some_and(|n| n == "MacOS") && prefix.file_name().is_some_and(|n| n == "Contents") {
        return Some(prefix.join("Resources"));
    }
    Some(prefix.join("share"))
}

/// A file shipped next to the app (ffmpeg, the onnxruntime library, a Vulkan
/// ICD): the first that exists of `<exe dir>/name`, `<exe dir>/../lib/name`
/// and `<exe dir>/../Frameworks/name` (a macOS bundle). On Windows a bare
/// program name also matches `name.exe`. None: not bundled, so the caller
/// falls back to its system lookup (PATH, an env var).
pub fn bundled_path(name: &str) -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    bundled_candidates(&exe, name).into_iter().find(|p| p.is_file())
}

fn bundled_candidates(exe: &Path, name: &str) -> Vec<PathBuf> {
    let Some(bin) = exe.parent() else { return Vec::new() };
    let mut dirs = vec![bin.to_path_buf()];
    if let Some(prefix) = bin.parent() {
        dirs.push(prefix.join("lib"));
        dirs.push(prefix.join("Frameworks"));
    }
    let mut names = vec![name.to_string()];
    if cfg!(windows) && Path::new(name).extension().is_none() {
        names.push(format!("{name}{}", std::env::consts::EXE_SUFFIX));
    }
    dirs.iter().flat_map(|d| names.iter().map(move |n| d.join(n))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn env_of(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<OsString> {
        let m: HashMap<String, OsString> = pairs.iter().map(|(k, v)| (k.to_string(), OsString::from(v))).collect();
        move |k| m.get(k).cloned()
    }

    /// Today's Linux layout with only HOME set.
    #[test]
    fn xdg_defaults_under_home() {
        let env = env_of(&[("HOME", "/home/u")]);
        assert_eq!(xdg_in(&env, "XDG_CONFIG_HOME", ".config"), Some("/home/u/.config".into()));
        assert_eq!(xdg_in(&env, "XDG_DATA_HOME", ".local/share"), Some("/home/u/.local/share".into()));
        assert_eq!(xdg_in(&env, "XDG_STATE_HOME", ".local/state"), Some("/home/u/.local/state".into()));
        assert_eq!(xdg_in(&env, "XDG_CACHE_HOME", ".cache"), Some("/home/u/.cache".into()));
    }

    #[test]
    fn xdg_vars_win_when_absolute() {
        let env = env_of(&[("HOME", "/home/u"), ("XDG_STATE_HOME", "/s"), ("XDG_DATA_HOME", "/d"), ("XDG_RUNTIME_DIR", "/run/user/1000")]);
        assert_eq!(xdg_in(&env, "XDG_STATE_HOME", ".local/state"), Some("/s".into()));
        assert_eq!(xdg_in(&env, "XDG_DATA_HOME", ".local/share"), Some("/d".into()));
        assert_eq!(runtime_in(&env), PathBuf::from("/run/user/1000"));
    }

    #[test]
    fn relative_or_empty_xdg_is_ignored() {
        let env = env_of(&[("HOME", "/home/u"), ("XDG_CONFIG_HOME", "rel"), ("XDG_CACHE_HOME", "")]);
        assert_eq!(xdg_in(&env, "XDG_CONFIG_HOME", ".config"), Some("/home/u/.config".into()));
        assert_eq!(xdg_in(&env, "XDG_CACHE_HOME", ".cache"), Some("/home/u/.cache".into()));
    }

    /// Outside Flatpak `<runtime>/spirivia`; inside, the app's shared runtime folder.
    #[test]
    fn app_runtime_dir_is_the_flatpak_app_folder_in_the_sandbox() {
        let run = PathBuf::from("/run/user/1000");
        assert_eq!(app_runtime_in(&env_of(&[]), run.clone()), PathBuf::from("/run/user/1000/spirivia"));
        assert_eq!(app_runtime_in(&env_of(&[("FLATPAK_ID", "tech.familiartools.Spirivia")]), run), PathBuf::from("/run/user/1000/app/tech.familiartools.Spirivia"));
    }

    #[test]
    fn no_runtime_dir_is_temp() {
        assert_eq!(runtime_in(&env_of(&[])), std::env::temp_dir());
    }

    #[test]
    fn userprofile_is_the_home_without_home() {
        let env = env_of(&[("USERPROFILE", r"C:\Users\u")]);
        assert_eq!(home_in(&env), Some(PathBuf::from(r"C:\Users\u")));
        let env = env_of(&[("HOME", "/home/u"), ("USERPROFILE", r"C:\Users\u")]);
        assert_eq!(home_in(&env), Some(PathBuf::from("/home/u")));
        assert_eq!(home_in(&env_of(&[("HOME", "")])), None);
    }

    /// Against the real environment: what `dirs` (the old resolver of the
    /// config crate) and the old hand-rolled readers produced.
    #[cfg(target_os = "linux")]
    #[test]
    fn linux_matches_the_previous_resolvers() {
        assert_eq!(config_dir(), dirs::config_dir());
        assert_eq!(data_dir(), dirs::data_dir());
        assert_eq!(cache_dir(), dirs::cache_dir());
        assert_eq!(state_dir(), dirs::state_dir());
        let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| "/tmp".into());
        let old_state = std::env::var_os("XDG_STATE_HOME").map(PathBuf::from).unwrap_or_else(|| home.join(".local/state"));
        assert_eq!(state_dir_or_temp(), old_state);
        let old_run = std::env::var_os("XDG_RUNTIME_DIR").map(PathBuf::from).unwrap_or_else(std::env::temp_dir);
        assert_eq!(runtime_dir(), old_run);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn specifiers_expand_to_runtime_and_state() {
        let p = expand_specifiers("%t/spirivia/gpu.sock");
        assert_eq!(p, runtime_dir().join("spirivia/gpu.sock"));
        let p = expand_specifiers("%S/spirivia/x");
        assert_eq!(p, state_dir_or_temp().join("spirivia/x"));
        assert_eq!(expand_specifiers("/plain/path"), PathBuf::from("/plain/path"));
    }

    #[test]
    fn resource_dir_layouts() {
        assert_eq!(resource_dir_for(Path::new("/nix/store/x-spirivia/bin/spirivia-gui")), Some("/nix/store/x-spirivia/share".into()));
        assert_eq!(resource_dir_for(Path::new("/Applications/Spirivia.app/Contents/MacOS/spirivia")), Some("/Applications/Spirivia.app/Contents/Resources".into()));
    }

    #[test]
    fn bundled_candidates_order() {
        let c = bundled_candidates(Path::new("/opt/s/bin/spirivia"), "ffmpeg");
        assert_eq!(c[0], PathBuf::from("/opt/s/bin/ffmpeg"));
        assert_eq!(c[1], PathBuf::from("/opt/s/lib/ffmpeg"));
        assert_eq!(c[2], PathBuf::from("/opt/s/Frameworks/ffmpeg"));
    }

    #[test]
    fn bundled_path_finds_nothing_for_a_missing_name() {
        assert_eq!(bundled_path("spirivia-no-such-bundled-file"), None);
    }
}
