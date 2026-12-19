//! spirivia-gpud: the one process that owns the device, behind a private Unix socket.
//!
//! Wire format (private to this module, client.rs and the lab's gpu.py): every frame is
//! `u32 LE json length, u32 LE binary length, JSON, binary`. The binary part carries f32 LE audio
//! (16 kHz mono) on requests and f32 LE vectors on embedding replies. The first frame of a connection
//! is `{"op": "hello", "version": 1}`; another version is refused, not guessed.
//!
//! Requests (`op`): transcribe, align, diarize, embed_speakers, embed_text, vad, generate, speak (work,
//! tagged with the caller's `job`), status, cancel, pause, resume. A work request is answered by `part`
//! frames in order (transcribe: one per window as it finishes; speak: each sentence streamed in
//! parts as its frames decode, the last flagged `last`, its samples as the binary part), then one `done` frame carrying the `Backend` stamp that decided the bits and the
//! request's `cost` {cpu_s, gpu_s}; or one `error` frame of kind `busy` (with `retry_after_s`),
//! `paused`, `device_lost`, `cancelled` or `input`.
//!
//! Wait, don't refuse: a request that cannot run now (the memory gate, a full queue, a slice over
//! budget, batch work under the human's memory pressure) is held, not refused. While it is held, a
//! connection that said `"frames": ["waiting"]` in its hello gets a `waiting` frame at once and then
//! every WAIT_BEAT, `{type: "waiting", reason, waited_s[, estimate_s]}`; another connection waits in
//! silence. `busy` comes only once the request's own `deadline_s` has passed while it is held; a
//! request without one waits until it runs. When admission reopens, interactive work goes first.
//! A first use packs its blobs on a pack thread (the device keeps serving); while the device thread
//! is inside a model load (a first one tunes kernels for minutes) the connections beat for it.
//!
//! Threads: one accept loop, one thread per connection (parses and validates the request into domain
//! types, writes the replies) and the device thread, the only one that touches Vulkan. The device
//! thread keeps one queue per model and serves them round robin, one unit at a time: one decoder step
//! (Whisper: continuous batching over every live window of every job), one diarizer chunk step
//! (Nemotron: files join and leave the slots at chunk boundaries), one batch of segments, spans or
//! windows. Cancel and pause act between units, so at most one unit (whose submissions are each
//! bounded by the slice budget) runs after them; a speak unit (a sentence batch) also asks between
//! its frames and stops at the next one.
//!
//! Cost: the device thread's CLOCK_THREAD_CPUTIME_ID over each unit, split over the unit's items by
//! their share of its rows, plus the connection thread's own CPU for the request; GPU seconds from the
//! programs' timestamp queries, split the same way. jobsd checks the sum against the worker unit's
//! cgroup (gpu-worker-unattributed).
//!
//! Sizing: before a model loads and at every batch formation the worker reads MemAvailable, the memory
//! PSI and VK_EXT_memory_budget. A load that does not fit what is free (after the reserve) evicts idle
//! models first (least recently used) and else answers busy; batch sizes shrink to what fits (bits do
//! not depend on the batch). Models idle for `idle_s` are evicted; with nothing loaded and no
//! connection for `exit_s` the process exits (socket activation starts it again).

use crate::models::{align, granite, granite_lm, nemotron, parakeet, pyannote, qwen_codec, qwen_speak, qwen_tts, resnet293, wav2vec2 as w2v, whisper};
use crate::vk::{Device, DeviceOptions};
use crate::{blob, probe, Error};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use spirivia_ipc::{LocalListener, LocalStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub use spirivia_infer_client::{Cost, Fail, PROTOCOL, MAX_FRAME, default_socket, f32_bytes, f32s, read_frame, write_frame};
use spirivia_infer_client::{same_reason, Class, GenerateRequest, Generated, Meta, PROMPT_MAX_BYTES};
pub const WHISPER: &str = "whisper-large-v3-turbo";
pub const PARAKEET: &str = "parakeet-tdt-0.6b-v3";
pub const W2V: &str = "wav2vec2-xlsr-53-pt";
/// whisperx's en aligner, torchaudio WAV2VEC2_ASR_BASE_960H: `align` requests with `"lang": "en"`.
pub const W2V_EN: &str = "wav2vec2-base-960h-en";
pub const RESNET: &str = "resnet293";
pub const NEMOTRON: &str = "nemotron-3-diarization";
pub const GRANITE: &str = "granite-embedding-107m";
/// The text model of `generate` (session descriptions, and any caller that needs local text generation).
pub const GRANITE_LM: &str = "granite-4.2-3b";
/// Qwen3-4B-Instruct-2507 on the same engine (granite_lm::QWEN3_4B): the squire's local model.
pub const QWEN_LM: &str = spirivia_infer_client::QWEN_LM;
/// The `generate` models, one generation at a time across them.
pub const LMS: [&str; 2] = [GRANITE_LM, QWEN_LM];
fn lm_arch(model: &str) -> &'static granite_lm::Arch { if model == QWEN_LM { &granite_lm::QWEN3_4B } else { &granite_lm::GRANITE } }
/// Qwen3-TTS-12Hz-0.6B-Base, the `speak` model (voices p231 and porto-u; "auto" picks by language).
pub const QWEN_TTS: &str = "qwen3-tts-0.6b";
#[cfg(test)]
const MAX_GEN: usize = spirivia_infer_client::GENERATE_MAX_TOKENS as usize;
/// whisperx's VAD: the pyannote segmentation model (whisperx/assets/pytorch_model.bin) plus its cut.
pub const VAD: &str = "pyannote-segmentation-vad";
/// The ops a client may send (the hello's `capabilities.ops`).
pub const OPS: [&str; 15] = ["transcribe", "align", "diarize", "embed_speakers", "embed_text", "vad", "generate", "speak", "warm", "status", "identity", "cancel", "pause", "resume", "hello"];
/// The optional request fields this worker reads (the hello's `capabilities.fields`).
pub const FIELDS: [&str; 6] = ["class", "deadline_s", "guest", "prompt", "encode", "schema"];
/// Frames larger than this are refused (an hour of audio is 230 MB).
/// Pause before a request whose run met the slice ceiling is retried.
const SLICE_RETRY_S: u64 = 2;
/// A held request hears why at once, then every WAIT_BEAT (below any client's read timeout).
const WAIT_BEAT: Duration = Duration::from_secs(1);
/// How often a held request's admission is tried again (a load that failed on the device waits LOAD_RETRY).
const ADMIT_RETRY: Duration = Duration::from_millis(250);
const LOAD_RETRY: Duration = Duration::from_secs(5);
/// The frame kinds a connection may opt into in its hello (`"frames": [...]`).
pub const FRAMES: [&str; 1] = ["waiting"];

// ----------------------------------------------------------------------------------------- config

/// Where each model's SOURCE checkpoint lives (the files the production CPU path loads). The worker
/// packs each into a weight blob on first use, in `ServeConfig::blob_dir`, content-addressed by
/// (checkpoint content, pack rev, pack options) and verified on every load; a corrupt or stale blob
/// is rebuilt. A value may be `hf:<owner>/<name>[@<rev>][:<file>]` (see `resolve_hf`).
#[derive(Clone, Debug, Default)]
pub struct ModelPaths {
    /// Whisper: the HF snapshot dir (model.safetensors, tokenizer, generation_config).
    pub whisper_dir: Option<PathBuf>,
    /// wav2vec2: the HF model.safetensors and the checkpoint's vocab.json (whisperx's align dictionary).
    pub w2v_checkpoint: Option<PathBuf>,
    pub w2v_vocab: Option<PathBuf>,
    /// wav2vec2 en: torchaudio's wav2vec2_fairseq_base_ls960_asr_ls960.pth (its labels are the bundle's).
    pub w2v_en_checkpoint: Option<PathBuf>,
    /// WeSpeaker resnet293-LM: the production ONNX.
    pub resnet_onnx: Option<PathBuf>,
    /// Nemotron-3-Diarization: the HF model.safetensors.
    pub nemotron_checkpoint: Option<PathBuf>,
    pub parakeet_checkpoint: Option<PathBuf>,
    pub parakeet_tokenizer: Option<PathBuf>,
    /// granite-embedding-107m: the spirivia-embed model dir (model.onnx, tokenizer.json).
    pub granite_dir: Option<PathBuf>,
    /// granite-4.2-3b: the HF snapshot dir (safetensors shards, index, tokenizer.json).
    pub granite_lm_dir: Option<PathBuf>,
    /// Qwen3-4B-Instruct-2507: the HF snapshot dir (safetensors shards, index, tokenizer.json).
    pub qwen_lm_dir: Option<PathBuf>,
    /// whisperx's VAD checkpoint (whisperx/assets/pytorch_model.bin, a torch.save zip).
    pub vad_checkpoint: Option<PathBuf>,
    /// Qwen3-TTS-12Hz-0.6B-Base: the HF snapshot dir (model.safetensors, vocab.json, merges.txt,
    /// tokenizer_config.json, speech_tokenizer/model.safetensors).
    pub qwen_tts_dir: Option<PathBuf>,
}

/// The config keys of `ModelPaths`, in its order.
pub const MODEL_KEYS: [&str; 13] = ["whisper_dir", "w2v_checkpoint", "w2v_vocab", "w2v_en_checkpoint", "resnet_onnx", "nemotron_checkpoint", "parakeet_checkpoint", "parakeet_tokenizer", "granite_dir", "vad_checkpoint", "granite_lm_dir", "qwen_tts_dir", "qwen_lm_dir"];

#[derive(Clone, Debug)]
pub struct ServeConfig {
    /// Bound here unless systemd passed a listening socket (LISTEN_FDS).
    pub socket: PathBuf,
    pub models: ModelPaths,
    /// Packed weight blobs (the worker's own; rebuilt from the sources when missing or corrupt).
    pub blob_dir: Option<PathBuf>,
    /// Pipeline binary cache.
    pub cache_dir: Option<PathBuf>,
    /// Behaviour battery records (probe.rs gate).
    pub probe_dir: Option<PathBuf>,
    /// A model unused this long is evicted.
    pub idle_s: u64,
    /// Exit after this long with nothing loaded and no connection.
    pub exit_s: u64,
    /// RAM kept free for the desktop and the jobs beyond what the worker may take.
    pub reserve_mb: u64,
    /// Memory PSI `some avg10` above this (the max over `psi`) evicts idle models, shrinks batches
    /// to 1 and makes loads wait.
    pub psi_limit: f64,
    /// Queued work items per model before new requests are answered busy.
    pub max_queue: usize,
    /// Khronos validation (tests); every message fails the request that produced it.
    pub validation: bool,
    /// Nemotron files diarized side by side.
    pub diarize_slots: u32,
    /// How an interactive Whisper window gets a decoder slot when batch windows hold them all.
    pub interactive_slot: SlotPolicy,
    /// While an interactive Whisper window decodes, batch windows hold their place and do not step,
    /// so its steps carry only its own rows.
    pub interactive_alone: bool,
    pub meminfo: PathBuf,
    /// Pressure files that stand for the human: empty means the user manager's app.slice and
    /// session.slice, so neighbours throttling against their own MemoryHigh/MemoryMax (agents.slice,
    /// build slices) do not make gpud yield. gpud's own cgroup is added (its own loads stalling is
    /// pressure it causes). Files that do not exist are dropped; with none left the system-wide
    /// /proc/pressure/memory is used.
    pub psi: Vec<PathBuf>,
    /// gpud's own cgroup directory (set at serve from /proc/self/cgroup): the memory.max and
    /// memory.high of it and its ancestors bound what a load may take (`cgroup_room_mb`).
    pub cgroup: Option<PathBuf>,
}

impl Default for ServeConfig {
    fn default() -> Self {
        ServeConfig {
            socket: default_socket(),
            models: ModelPaths::default(),
            blob_dir: None,
            cache_dir: None,
            probe_dir: None,
            idle_s: 300,
            exit_s: 600,
            reserve_mb: 1024,
            psi_limit: 10.0,
            max_queue: 4096,
            validation: false,
            diarize_slots: 1,
            interactive_slot: SlotPolicy::Preempt,
            interactive_alone: true,
            meminfo: "/proc/meminfo".into(),
            psi: Vec::new(),
            cgroup: None,
        }
    }
}

/// systemd's `%t` (XDG_RUNTIME_DIR) and `%S` (XDG_STATE_HOME) in a configured path: the Nix module
/// writes them so the config holds no per-user absolute path.
pub fn expand(p: &str) -> PathBuf {
    spirivia_paths::paths::expand_specifiers(p)
}

/// `hf:<owner>/<name>[@<rev>][:<file>]`: a file (or the snapshot dir) of a Hugging Face cache
/// snapshot, the cache being $HF_HUB_CACHE, else $HF_HOME/hub, else $XDG_CACHE_HOME/huggingface/hub,
/// else ~/.cache/huggingface/hub (huggingface_hub's own order). `rev` is a ref (`main`, the default,
/// or `refs/pr/4`) read from the repo's refs/, else a commit hash. Any other value is a plain path.
pub fn resolve_hf(v: &str) -> PathBuf {
    let Some(spec) = v.strip_prefix("hf:") else { return expand(v) };
    let hub = spirivia_paths::paths::hf_hub_cache().unwrap_or_else(|| std::env::temp_dir().join(".cache/huggingface/hub"));
    let (repo_rev, file) = spec.split_once(':').map_or((spec, None), |(a, b)| (a, Some(b)));
    let (repo, rev) = repo_rev.split_once('@').unwrap_or((repo_rev, "main"));
    let dir = hub.join(format!("models--{}", repo.replace('/', "--")));
    let commit = std::fs::read_to_string(dir.join("refs").join(rev)).map(|s| s.trim().to_string()).unwrap_or_else(|_| rev.to_string());
    let snap = dir.join("snapshots").join(commit);
    match file { Some(f) => snap.join(f), None => snap }
}

impl ServeConfig {
    /// The JSON config the Nix module writes (every key optional; paths absolute).
    pub fn from_json(v: &Value) -> Result<ServeConfig, Error> {
        let mut c = ServeConfig::default();
        let p = |k: &str| v.get(k).and_then(Value::as_str).map(expand);
        let m = v.get("models").cloned().unwrap_or(Value::Null);
        let mp = |k: &str| m.get(k).and_then(Value::as_str).map(resolve_hf);
        if let Some(o) = m.as_object() {
            if let Some(k) = o.keys().find(|k| !MODEL_KEYS.contains(&k.as_str())) {
                return Err(Error::Input(format!("models.{k}: unknown key (models are configured by their source checkpoints: {})", MODEL_KEYS.join(", "))));
            }
        }
        if let Some(s) = p("socket") { c.socket = s; }
        c.cache_dir = p("cache_dir");
        c.blob_dir = p("blob_dir");
        c.probe_dir = p("probe_dir");
        if let Some(x) = v.get("idle_s").and_then(Value::as_u64) { c.idle_s = x; }
        if let Some(x) = v.get("exit_s").and_then(Value::as_u64) { c.exit_s = x; }
        if let Some(x) = v.get("reserve_mb").and_then(Value::as_u64) { c.reserve_mb = x; }
        if let Some(x) = v.get("psi_limit").and_then(Value::as_f64) { c.psi_limit = x; }
        if let Some(x) = v.get("max_queue").and_then(Value::as_u64) { c.max_queue = x as usize; }
        if let Some(x) = v.get("validation").and_then(Value::as_bool) { c.validation = x; }
        if let Some(x) = v.get("diarize_slots").and_then(Value::as_u64) { c.diarize_slots = (x as u32).max(1); }
        if let Some(x) = v.get("interactive_alone").and_then(Value::as_bool) { c.interactive_alone = x; }
        if let Some(x) = v.get("interactive_slot").and_then(Value::as_str) { c.interactive_slot = SlotPolicy::parse(x).ok_or_else(|| Error::Input(format!("interactive_slot {x}: wait, reserve or preempt")))?; }
        if let Some(x) = p("meminfo") { c.meminfo = x; }
        match v.get("psi") {
            Some(Value::String(s)) => c.psi = vec![expand(s)],
            Some(Value::Array(a)) => {
                c.psi = a.iter().map(|x| x.as_str().map(expand).ok_or_else(|| Error::Input("psi: a path or a list of paths".into()))).collect::<Result<_, _>>()?;
            }
            Some(Value::Null) | None => {}
            Some(_) => return Err(Error::Input("psi: a path or a list of paths".into())),
        }
        c.models = ModelPaths {
            whisper_dir: mp("whisper_dir"), w2v_checkpoint: mp("w2v_checkpoint"), w2v_vocab: mp("w2v_vocab"), w2v_en_checkpoint: mp("w2v_en_checkpoint"),
            resnet_onnx: mp("resnet_onnx"), nemotron_checkpoint: mp("nemotron_checkpoint"), parakeet_checkpoint: mp("parakeet_checkpoint"),
            parakeet_tokenizer: mp("parakeet_tokenizer"), granite_dir: mp("granite_dir"), vad_checkpoint: mp("vad_checkpoint"),
            granite_lm_dir: mp("granite_lm_dir"), qwen_tts_dir: mp("qwen_tts_dir"), qwen_lm_dir: mp("qwen_lm_dir"),
        };
        Ok(c)
    }
}

// ------------------------------------------------------------------------------------------ frames

fn thread_cpu() -> f64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
    ts.tv_sec as f64 + ts.tv_nsec as f64 * 1e-9
}

/// MiB of MemAvailable.
pub fn mem_available_mb(meminfo: &Path) -> Option<u64> {
    let s = std::fs::read_to_string(meminfo).ok()?;
    let l = s.lines().find(|l| l.starts_with("MemAvailable:"))?;
    Some(l.split_whitespace().nth(1)?.parse::<u64>().ok()? / 1024)
}

/// MemTotal in MiB.
pub fn mem_total_mb(meminfo: &Path) -> Option<u64> {
    let s = std::fs::read_to_string(meminfo).ok()?;
    let l = s.lines().find(|l| l.starts_with("MemTotal:"))?;
    Some(l.split_whitespace().nth(1)?.parse::<u64>().ok()? / 1024)
}

/// Whether a model of `need_mb` may load now: it fits (headroom past the reserve, memory PSI at or
/// under the limit), it waits (busy: the computer is short now), or it never fits (more than the
/// whole machine's memory past the reserve: waiting cannot help, so it is the request's error).
#[derive(Debug, PartialEq)]
pub enum Headroom { Fits, Wait, Never }

pub fn headroom(need_mb: u64, avail_mb: u64, total_mb: u64, reserve_mb: u64, psi: f64, psi_limit: f64) -> Headroom {
    if need_mb.saturating_add(reserve_mb) > total_mb { return Headroom::Never; }
    if avail_mb.saturating_sub(reserve_mb) >= need_mb && psi <= psi_limit { Headroom::Fits } else { Headroom::Wait }
}

/// `headroom` under gpud's own cgroup limits too: `cap` is (room left under the tightest
/// memory.max/memory.high on gpud's cgroup path, that limit) in MiB, none when unlimited. A load
/// that would push gpud's own unit past its cap waits, and one larger than the cap itself never fits;
/// the reserve is the human's share of the machine and does not apply inside gpud's own cap.
pub fn admit(need_mb: u64, avail_mb: u64, total_mb: u64, reserve_mb: u64, psi: f64, psi_limit: f64, cap: Option<(u64, u64)>) -> Headroom {
    match (headroom(need_mb, avail_mb, total_mb, reserve_mb, psi, psi_limit), cap) {
        (Headroom::Never, _) => Headroom::Never,
        (_, Some((_, limit))) if need_mb > limit => Headroom::Never,
        (Headroom::Fits, Some((room, _))) if room < need_mb => Headroom::Wait,
        (h, _) => h,
    }
}

/// The cgroup directory of a /proc/self/cgroup (v2 `0::` line) under `root`; none at the root itself.
pub fn own_cgroup(cgroup_root: &Path, self_cgroup: &str) -> Option<PathBuf> {
    let own = self_cgroup.lines().find_map(|l| l.strip_prefix("0::"))?.trim_matches('/');
    if own.is_empty() { None } else { Some(cgroup_root.join(own)) }
}

/// (room, limit) in MiB under the tightest memory.max or memory.high from `dir` up to `cgroup_root`
/// (a slice's cap binds every unit in it): the limit minus that cgroup's memory.current, less its
/// inactive file cache (memory.stat `inactive_file`: the kernel reclaims it before the limit binds;
/// a pack writes gigabytes of it, which read as used kept the packed model out). None when
/// every level reads `max` or cannot be read.
pub fn cgroup_room_mb(dir: &Path, cgroup_root: &Path) -> Option<(u64, u64)> {
    let num = |p: PathBuf| std::fs::read_to_string(p).ok().and_then(|s| s.trim().parse::<u64>().ok());
    let mut best: Option<(u64, u64)> = None;
    let mut d = Some(dir);
    while let Some(c) = d.filter(|c| c.starts_with(cgroup_root) && *c != cgroup_root) {
        let cache = std::fs::read_to_string(c.join("memory.stat")).ok().and_then(|t| t.lines().find_map(|l| l.strip_prefix("inactive_file ")?.trim().parse::<u64>().ok())).unwrap_or(0);
        let cur = num(c.join("memory.current")).unwrap_or(0).saturating_sub(cache);
        for f in ["memory.max", "memory.high"] {
            if let Some(lim) = num(c.join(f)) {
                let r = ((lim.saturating_sub(cur)) >> 20, lim >> 20);
                if best.is_none_or(|b| r.0 < b.0) { best = Some(r); }
            }
        }
        d = c.parent();
    }
    best
}

/// Memory PSI `some avg10` (percent of time some task stalled on memory over 10 s).
pub fn psi_some_avg10(psi: &Path) -> Option<f64> {
    let s = std::fs::read_to_string(psi).ok()?;
    let l = s.lines().find(|l| l.starts_with("some "))?;
    l.split_whitespace().find_map(|f| f.strip_prefix("avg10="))?.parse().ok()
}

pub const SYSTEM_PSI: &str = "/proc/pressure/memory";

/// The user manager's cgroup (`/user.slice/user-1000.slice/user@1000.service`) from a
/// /proc/self/cgroup (v2 `0::` line), else from the uid.
fn user_manager_cgroup(self_cgroup: &str, uid: u32) -> String {
    let own = self_cgroup.lines().find_map(|l| l.strip_prefix("0::")).unwrap_or("");
    let mut acc = String::new();
    for seg in own.split('/').filter(|s| !s.is_empty()) {
        acc.push('/');
        acc.push_str(seg);
        if seg.starts_with("user@") && seg.ends_with(".service") { return acc; }
    }
    format!("/user.slice/user-{uid}.slice/user@{uid}.service")
}

/// The pressure files gpud yields to: the configured ones, else the human's app.slice and
/// session.slice under `cgroup_root`, plus gpud's own cgroup (stalls there are ones its own loads
/// cause; not when it already sits under a listed one); those that exist, else the system-wide
/// file. The system file is the last resort only: it also counts every neighbour stalling against
/// its own cap (agents at their MemoryMax read 88 to 94 there with 26 GB free), which is not a
/// shortage gpud's admission would cause or relieve. A real shortage still stops a load through
/// MemAvailable against the reserve (`headroom`).
pub fn resolve_psi(configured: &[PathBuf], cgroup_root: &Path, self_cgroup: &str, uid: u32) -> Vec<PathBuf> {
    let mut wanted: Vec<PathBuf> = if configured.is_empty() {
        let um = user_manager_cgroup(self_cgroup, uid);
        let base = cgroup_root.join(um.trim_start_matches('/'));
        ["app.slice", "session.slice"].iter().map(|s| base.join(s).join("memory.pressure")).collect()
    } else { configured.to_vec() };
    wanted.retain(|p| p.exists());
    if let Some(own) = own_cgroup(cgroup_root, self_cgroup) {
        let f = own.join("memory.pressure");
        if f.exists() && !wanted.iter().any(|w| w.parent().is_some_and(|d| own.starts_with(d))) { wanted.push(f); }
    }
    if wanted.is_empty() { vec![PathBuf::from(SYSTEM_PSI)] } else { wanted }
}

/// Who a pressure file stands for, in the words of a busy reason.
pub fn psi_label(p: &Path) -> String {
    let s = p.to_string_lossy();
    if s == SYSTEM_PSI { return "the whole system".into(); }
    match p.parent().and_then(|d| d.file_name()).and_then(|n| n.to_str()) {
        Some("app.slice") => "your apps".into(),
        Some("session.slice") => "your session".into(),
        Some(n) if n.ends_with(".service") || n.ends_with(".scope") => format!("gpud's own {n}"),
        Some(n) => n.to_string(),
        None => s.into_owned(),
    }
}

/// The highest `some avg10` over `files` and the file it came from; 0 and no source when none reads.
pub fn psi_max<'a>(files: &'a [PathBuf]) -> (f64, Option<&'a Path>) {
    files.iter().filter_map(|p| psi_some_avg10(p).map(|v| (v, p.as_path())))
        .fold((0.0, None), |a, (v, p)| if a.1.is_none() || v > a.0 { (v, Some(p)) } else { a })
}

/// "memory PSI 23.2 in your apps".
pub fn psi_reason(v: f64, src: Option<&Path>) -> String {
    match src { Some(p) => format!("memory PSI {v:.1} in {}", psi_label(p)), None => format!("memory PSI {v:.1}") }
}

// ------------------------------------------------------------------------------------ domain types

/// What the device thread sends back to a connection.
enum Reply {
    Part(Value, Vec<u8>),
    /// The request is held: why, for how long so far (only to connections that opted in).
    Waiting(Value),
    Done(Value, Vec<u8>),
    Fail(Fail),
}


/// A validated work request.
/// `generate`'s input: chat turns rendered with the model's template, or a raw prompt tokenized as is.
#[derive(Clone, Debug)]
enum GenInput { Messages(Vec<(String, String)>), Prompt(String) }

#[derive(Clone)]
enum Work {
    /// `prompt`: faster-whisper's initial_prompt, tokenized on the device thread (the tokenizer is the
    /// loaded model's) into `decode.prompt`.
    Transcribe { model: String, audio: Arc<Vec<f32>>, windows: Vec<(usize, usize)>, lang: Option<String>, decode: whisper::Decode, clip: bool, prompt: Option<String> },
    Align { model: &'static str, audio: Arc<Vec<f32>>, segs: Vec<align::SegIn>, spans: Vec<Vec<(usize, usize)>> },
    Diarize { audio: Arc<Vec<f32>> },
    EmbedSpeakers { audio: Arc<Vec<f32>>, spans: Vec<(usize, usize)> },
    EmbedText { texts: Vec<String> },
    Vad { audio: Arc<Vec<f32>> },
    Generate { model: &'static str, input: GenInput, max_new: usize, sampling: granite_lm::Sampling, stream: bool },
    Speak { chunks: Vec<qwen_speak::Chunk>, voice: String, lang: Option<u32>, format: crate::client::AudioFormat, seed: u64 },
    /// Load the model now; answered once it is resident (no work, no bits).
    Warm { model: String },
}

impl Work {
    fn model(&self) -> &str {
        match self { Work::Transcribe { model, .. } => model, Work::Align { model, .. } => model, Work::Diarize { .. } => NEMOTRON, Work::EmbedSpeakers { .. } => RESNET, Work::EmbedText { .. } => GRANITE, Work::Vad { .. } => VAD, Work::Generate { model, .. } => model, Work::Speak { .. } => QWEN_TTS, Work::Warm { model } => model }
    }
}

fn decode_opts(v: &Value) -> Result<whisper::Decode, String> {
    let mut d = whisper::Decode::whisperx_default();
    if v.is_null() || v.as_str() == Some("whisperx_default") { return Ok(d); }
    if v.as_str() == Some("with_fallback") { return Ok(whisper::Decode::with_fallback()); }
    let o = v.as_object().ok_or("decode: an object or \"whisperx_default\"")?;
    for (k, x) in o {
        match k.as_str() {
            "beam_size" => d.beam_size = x.as_u64().ok_or("beam_size")? as usize,
            "patience" => d.patience = x.as_f64().ok_or("patience")? as f32,
            "length_penalty" => d.length_penalty = x.as_f64().ok_or("length_penalty")? as f32,
            "max_length" => d.max_length = x.as_u64().ok_or("max_length")? as usize,
            "suppress_blank" => d.suppress_blank = x.as_bool().ok_or("suppress_blank")?,
            "suppress_tokens" => d.suppress_tokens = x.as_array().ok_or("suppress_tokens")?.iter().filter_map(Value::as_i64).collect(),
            "fallback" => d.fallback = x.as_bool().ok_or("fallback")?,
            "temperatures" => d.temperatures = x.as_array().ok_or("temperatures")?.iter().filter_map(Value::as_f64).map(|t| t as f32).collect(),
            "best_of" => d.best_of = x.as_u64().ok_or("best_of")? as usize,
            "compression_ratio_threshold" => d.compression_ratio_threshold = x.as_f64().map(|t| t as f32),
            "log_prob_threshold" => d.log_prob_threshold = x.as_f64().map(|t| t as f32),
            other => return Err(format!("decode: unknown option {other}")),
        }
    }
    Ok(d)
}

fn pairs(v: &Value, what: &str, n: usize) -> Result<Vec<(usize, usize)>, String> {
    let a = v.as_array().ok_or_else(|| format!("{what}: a list of [start, end] sample pairs"))?;
    a.iter().map(|p| {
        let (s, e) = (p.get(0).and_then(Value::as_u64), p.get(1).and_then(Value::as_u64));
        match (s, e) {
            (Some(s), Some(e)) if s <= e && (e as usize) <= n => Ok((s as usize, e as usize)),
            _ => Err(format!("{what}: bad pair {p} (audio has {n} samples)")),
        }
    }).collect()
}

/// Parse a work request once, at the edge (Audio16k, Span: validated here, never again).
fn parse_work(j: &Value, bin: &[u8]) -> Result<Work, String> {
    let op = j["op"].as_str().unwrap_or("");
    if bin.len() % 4 != 0 { return Err("audio: f32 LE samples".into()); }
    let audio = || Arc::new(f32s(bin));
    match op {
        "transcribe" => {
            let a = audio();
            let model = j["model"].as_str().unwrap_or(WHISPER).to_string();
            if model != WHISPER && model != PARAKEET { return Err(format!("transcribe: unknown model {model}")); }
            // a window may end past the audio (the last VAD window rounded up): the engine reads up to
            // the audio's end, as whisperx does
            let windows = pairs(&j["windows"], "windows", usize::MAX)?;
            if let Some(w) = windows.iter().find(|w| w.0 > a.len()) { return Err(format!("windows: [{}, {}] starts past the audio ({} samples)", w.0, w.1, a.len())); }
            let lang = j["lang"].as_str().filter(|l| *l != "auto").map(str::to_string);
            // "encode": "clip" (one window of at most 25 s): the encoder runs on the clip's own length
            // (5 s steps) instead of a 30 s window; dictation's latency. Default "window": unchanged bits.
            let clip = match j["encode"].as_str() {
                None | Some("window") => false,
                Some("clip") => {
                    if windows.len() != 1 { return Err("encode clip: exactly one window".into()); }
                    let n = windows[0].1.min(a.len()).saturating_sub(windows[0].0);
                    if whisper::clip_et(n) == whisper::ENC_T { return Err(format!("encode clip: the window is {:.1} s; at most {} s", n as f64 / 16000.0, whisper::CLIP_STEP * whisper::CLIP_BUCKETS / 50)); }
                    true
                }
                Some(e) => return Err(format!("encode {e}: window or clip")),
            };
            let prompt = match &j["prompt"] {
                Value::Null => None,
                Value::String(p) if p.len() > PROMPT_MAX_BYTES => return Err(format!("prompt: at most {PROMPT_MAX_BYTES} bytes")),
                Value::String(_) if model != WHISPER => return Err(format!("prompt: {WHISPER} only, not {model}")),
                Value::String(p) => Some(p.clone()),
                v => return Err(format!("prompt {v}: a string")),
            };
            Ok(Work::Transcribe { model, windows, lang, decode: decode_opts(&j["decode"])?, audio: a, clip, prompt })
        }
        "align" => {
            let a = audio();
            let segs: Vec<align::SegIn> = j["segments"].as_array().ok_or("segments: [[start_s, end_s, text], ...]")?.iter().map(|s| {
                Ok(align::SegIn { start: s[0].as_f64().ok_or("segment start")?, end: s[1].as_f64().ok_or("segment end")?, text: s[2].as_str().ok_or("segment text")?.to_string() })
            }).collect::<Result<_, String>>()?;
            let spans: Vec<Vec<(usize, usize)>> = j["sentence_spans"].as_array().ok_or("sentence_spans: per segment [[a, b], ...]")?.iter()
                .map(|ss| ss.as_array().map(|a| a.iter().map(|p| (p[0].as_u64().unwrap_or(0) as usize, p[1].as_u64().unwrap_or(0) as usize)).collect()).unwrap_or_default()).collect();
            if spans.len() != segs.len() { return Err(format!("{} segments, {} sentence span lists", segs.len(), spans.len())); }
            // the aligner whisperx picks for the language: en has its own, everything else the pt model
            // (the only other one this worker packs; a request without `lang` is pt, as before)
            let model = match j["lang"].as_str() { Some("en") => W2V_EN, None | Some("pt") => W2V, Some(l) => return Err(format!("lang {l}: no aligner (pt, en)")) };
            Ok(Work::Align { model, audio: a, segs, spans })
        }
        "diarize" => Ok(Work::Diarize { audio: audio() }),
        "vad" => Ok(Work::Vad { audio: audio() }),
        "warm" => {
            if !bin.is_empty() { return Err("warm: no binary part".into()); }
            let model = j["model"].as_str().ok_or("warm: model")?;
            if !MODELS.contains(&model) { return Err(format!("warm: unknown model {model}")); }
            Ok(Work::Warm { model: model.to_string() })
        }
        "embed_speakers" => { let a = audio(); let spans = pairs(&j["spans"], "spans", a.len())?; Ok(Work::EmbedSpeakers { audio: a, spans }) }
        "embed_text" => Ok(Work::EmbedText { texts: j["texts"].as_array().ok_or("texts: a list of strings")?.iter().map(|t| t.as_str().map(str::to_string).ok_or("texts: strings")).collect::<Result<_, _>>()? }),
        "generate" => {
            let g: GenerateRequest = serde_json::from_value(j.clone()).map_err(|e| format!("generate: {e}"))?;
            g.validate()?;
            let Some(model) = LMS.iter().copied().find(|m| *m == g.model) else { return Err(format!("generate: unknown model {} ({})", g.model, LMS.join(", "))) };
            let input = match (g.messages, g.prompt) {
                (Some(ms), None) => GenInput::Messages(ms.into_iter().map(|m| (m.role, m.content)).collect()),
                (None, Some(p)) => GenInput::Prompt(p),
                _ => unreachable!("validate: exactly one of messages or prompt"),
            };
            // compiled here, on the connection thread: a refused keyword is an `input` error before queueing
            let schema = g.schema.as_ref().map(|s| crate::json_schema::Grammar::compile(s).map(Arc::new)).transpose().map_err(|e| format!("schema: {e}"))?;
            let sampling = granite_lm::Sampling { temperature: g.temperature, top_k: g.top_k as usize, top_p: g.top_p, seed: g.seed, stop: g.stop, schema };
            Ok(Work::Generate { model, input, max_new: g.max_tokens as usize, sampling, stream: g.stream })
        }
        "speak" => {
            let r: crate::client::SpeakRequest = serde_json::from_value(j.clone()).map_err(|e| format!("speak: {e}"))?;
            r.validate()?;
            if r.model != QWEN_TTS { return Err(format!("speak: unknown model {} ({QWEN_TTS})", r.model)); }
            if r.phonemes.is_some() { return Err(format!("speak: {QWEN_TTS} reads text, not phonemes")); }
            if r.speed != 1.0 { return Err(format!("speak: {QWEN_TTS} speaks at its own rate (speed 1)")); }
            let lang = qwen_tts::language_id(&r.lang).map_err(|e| e.to_string())?;
            let voice = qwen_speak::voice_for(&r.voice, lang).to_string();
            qwen_speak::voice(&voice).map_err(|e| e.to_string())?;
            let chunks = qwen_speak::chunks(r.text.as_deref().unwrap_or("")).map_err(|e| e.to_string())?;
            if !chunks.iter().any(|c| matches!(c, qwen_speak::Chunk::Say(_))) { return Err("speak: nothing to say".into()); }
            Ok(Work::Speak { chunks, voice, lang, format: r.format, seed: r.seed })
        }
        other => Err(format!("unknown op {other}")),
    }
}

// ------------------------------------------------------------------------------------- shared state

/// What the connection threads may read without the device thread: status, paused jobs.
#[derive(Default)]
struct Shared {
    loaded: Vec<String>,
    resident_mb: u64,
    queued: usize,
    paused: HashSet<String>,
    /// Jobs a connection has asked to cancel that the device thread has not dropped yet: a unit that
    /// runs many submissions (speak) asks between them and stops early.
    halt: HashSet<String>,
    attributed: Cost,
    served: u64,
    probe: Option<String>,
    refused: Option<String>,
    /// The device thread is inside one long step (a model load) and cannot beat its held requests:
    /// why. The connections beat for it.
    busy: Option<String>,
    /// Requests held now (not admitted, or deferred), and the reason of the first.
    waiting: usize,
    waiting_reason: Option<String>,
    /// The device this worker opened: its name and class (`gpu`, or `cpu` for a CPU Vulkan device such as lavapipe).
    device: Option<Value>,
    /// The models this worker runs: weights configured and kernels the device supports (`runnable`).
    models: Vec<String>,
}

enum Msg {
    Work { req: u64, job: String, meta: Meta, work: Work, tx: Sender<Reply>, conn_cpu: f64 },
    Cancel { job: String },
    Pause { job: String },
    Resume { job: String },
    /// The connection of a request went away: drop what is left of it.
    Gone { req: u64 },
}

// -------------------------------------------------------------------------------------- the device

enum Loaded {
    Whisper(Box<whisper::Whisper>),
    Parakeet(Box<parakeet::Parakeet>, Option<parakeet::Vocab>),
    W2v(Box<w2v::Wav2Vec2>, align::Dict),
    Resnet(Box<resnet293::Resnet293>),
    Nemotron(Box<nemotron::Nemotron>),
    Granite(Box<granite::Granite>),
    Vad(Box<pyannote::Vad>),
    GraniteLm(Box<granite_lm::GraniteLm>),
    Speak(Box<qwen_speak::Speaker>),
}

impl Loaded {
    fn free(self, dev: &mut Device) {
        match self {
            Loaded::Whisper(m) => m.free(dev),
            Loaded::Parakeet(m, _) => m.free(dev),
            Loaded::W2v(m, _) => m.free(dev),
            Loaded::Resnet(m) => m.free(dev),
            Loaded::Nemotron(m) => m.free(dev),
            Loaded::Granite(m) => m.free(dev),
            Loaded::Vad(m) => m.free(dev),
            Loaded::GraniteLm(m) => m.free(dev),
            Loaded::Speak(m) => m.free(dev),
        }
    }
    fn gpu_s(&self) -> f64 {
        match self {
            Loaded::Whisper(m) => m.gpu_s,
            Loaded::Parakeet(m, _) => m.acc.gpu_s,
            Loaded::W2v(m, _) => m.gpu_s,
            Loaded::Resnet(m) => m.gpu_s,
            Loaded::Nemotron(m) => m.gpu_s,
            Loaded::Granite(m) => m.gpu_s,
            Loaded::Vad(m) => m.gpu_s,
            Loaded::GraniteLm(m) => m.gpu_s,
            Loaded::Speak(m) => m.gpu_s(),
        }
    }
}

/// One request's progress on the device thread.
struct Req {
    job: String,
    /// class, deadline and guest as the request gave them. The class orders the work (interactive
    /// first); the deadline bounds how long it is held (`busy` after it); the guest is carried.
    meta: Meta,
    /// When the request arrived (its deadline counts from here, across retries).
    since: Instant,
    /// The request as it came, to run it again after a slice overrun.
    work: Work,
    /// What was delivered already: window indices and streamed parts (a retry skips them).
    resume: Resume,
    /// Streamed parts of this run so far (generate).
    parts_seen: usize,
    wait: Wait,
    /// transcribe: its decode options, for the backend stamp (the stream shares all but the prompt).
    decode: Option<whisper::Decode>,
    /// transcribe with `"encode": "clip"`: its one window is encoded on its own length, not 30 s.
    clip: bool,
    tx: Sender<Reply>,
    cost: Cost,
    /// Parts still to come before `done`.
    left: usize,
    of: usize,
    model: String,
    bin: Vec<Vec<u8>>,
    extra: Value,
}

/// What a request delivered before it was sent back to wait (a slice overrun): a retry runs only
/// the windows not yet delivered and holds back the streamed parts already sent, so the client sees
/// each once. Results are deterministic, so the run again gives the same bits.
#[derive(Clone, Default)]
struct Resume { windows: HashSet<usize>, parts: usize, extra: Value, cost: Cost }

/// Why a request is held now, and when it last heard (a `waiting` frame).
#[derive(Clone, Debug, Default, PartialEq)]
struct Wait { reason: Option<String>, beat: Option<Instant> }

/// What a held request is owed this pass.
#[derive(Debug, PartialEq)]
enum WaitAct { Nothing, Beat(Value), Busy(Fail) }

/// One pass over a request that may be held. `hold` is why it cannot run now (and an estimate in
/// seconds when one is known), None when it can. A request held past its own deadline gets `busy`;
/// without a deadline it waits. Otherwise it hears why at once, when the reason changes and every
/// WAIT_BEAT.
fn wait_step(w: &mut Wait, hold: Option<(String, Option<f64>)>, since: Instant, deadline_s: Option<f64>, now: Instant) -> WaitAct {
    let Some((reason, est)) = hold else { *w = Wait::default(); return WaitAct::Nothing };
    let waited = now.saturating_duration_since(since).as_secs_f64();
    if let Some(d) = deadline_s && waited >= d {
        let retry = est.map(|e| e.ceil().max(1.0) as u64).unwrap_or(5);
        return WaitAct::Busy(Fail::Busy { retry_after_s: retry, why: format!("{reason} (held {waited:.1} s, past deadline_s {d})") });
    }
    let due = w.reason.as_deref().is_none_or(|r| !same_reason(r, &reason)) || w.beat.is_none_or(|b| now.saturating_duration_since(b) >= WAIT_BEAT);
    if !due { return WaitAct::Nothing; }
    let mut f = json!({"type": "waiting", "reason": reason, "waited_s": (waited * 10.0).round() / 10.0});
    if let Some(e) = est { f["estimate_s"] = json!((e * 10.0).round() / 10.0); }
    w.reason = Some(reason);
    w.beat = Some(now);
    WaitAct::Beat(f)
}

/// A request not admitted yet, or sent back to wait: held, not refused.
struct Pending {
    req: u64,
    job: String,
    meta: Meta,
    work: Work,
    tx: Sender<Reply>,
    since: Instant,
    /// A slice overrun sent it back: not before this.
    not_before: Option<Instant>,
    next_try: Instant,
    resume: Resume,
    wait: Wait,
}

/// The order admission tries held requests in: interactive first, then by arrival (`(interactive, since)` each).
fn admit_order(p: &[(bool, Instant)]) -> Vec<usize> {
    let mut o: Vec<usize> = (0..p.len()).collect();
    o.sort_by_key(|&i| (!p[i].0, p[i].1));
    o
}

/// Why a held request cannot be admitted before its model is asked to fit (None: try the model).
/// `pressure` is the human's memory pressure now; `int_short` says an interactive request is
/// waiting for memory, so a batch load does not take it first.
fn hold_before_load(interactive: bool, pressure: Option<&str>, int_short: bool, loaded: bool, queued: usize, max_queue: usize, model: &str) -> Option<String> {
    if !interactive {
        if let Some(p) = pressure { return Some(format!("batch work waits while {p}")); }
        if int_short && !loaded { return Some("an interactive request waits for memory first".into()); }
    }
    (queued >= max_queue).then(|| format!("{queued} items queued for {model}"))
}

/// A unit of queued work: one window, segment batch, span batch, file or text batch.
enum Item {
    Window { req: u64, index: usize, window: (usize, usize), audio: Arc<Vec<f32>>, lang: Option<String>, decode: whisper::Decode },
    AlignAll { req: u64, audio: Arc<Vec<f32>>, segs: Vec<align::SegIn>, spans: Vec<Vec<(usize, usize)>> },
    Spans { req: u64, first: usize, audio: Arc<Vec<f32>>, spans: Vec<(usize, usize)> },
    File { req: u64, audio: Arc<Vec<f32>> },
    Texts { req: u64, texts: Vec<String> },
    /// One batch of VAD chunks [c0, c0 + batch) of a record; the last one also cuts the windows.
    VadBatch { req: u64, audio: Arc<Vec<f32>>, c0: u64 },
    /// One generation (granite-4.2-3b); it runs as units of one prefill chunk or one decode step.
    Gen { req: u64, input: GenInput, max_new: usize, sampling: granite_lm::Sampling, stream: bool },
    /// Chunks index0.. of a `speak`: up to SLOTS sentences generated together, or one phrase gap.
    /// `seeds`: one per sentence (none for a gap), fixed at accept so a batch cut short by a pause
    /// resumes to the same audio.
    /// `skip`: samples of chunk index0 already sent (a paused request resumes after them).
    Speak { req: u64, index0: usize, chunks: Vec<qwen_speak::Chunk>, seeds: Vec<u32>, voice: String, lang: Option<u32>, format: crate::client::AudioFormat, skip: usize },
}

impl Item {
    fn req(&self) -> u64 {
        match self { Item::Window { req, .. } | Item::AlignAll { req, .. } | Item::Spans { req, .. } | Item::File { req, .. } | Item::Texts { req, .. } | Item::VadBatch { req, .. } | Item::Gen { req, .. } | Item::Speak { req, .. } => *req }
    }
}

/// Whisper's continuous decoder and what each of its windows belongs to.
struct WhisperRun {
    stream: whisper::Stream,
    /// tag -> the window as it was queued
    tags: HashMap<u64, Tagged>,
    next_tag: u64,
    /// per request: its language token once known
    lang: HashMap<u64, u32>,
}

/// A window in the decoder: enough to queue it again (pause, preemption) and to answer it.
struct Tagged { req: u64, index: usize, window: (usize, usize), audio: Arc<Vec<f32>>, lang: Option<String>, decode: whisper::Decode }

impl Tagged {
    fn item(self) -> Item { Item::Window { req: self.req, index: self.index, window: self.window, audio: self.audio, lang: self.lang, decode: self.decode } }
}

/// A diarization in progress on the device.
struct DiarRun { req: u64, run: nemotron::FileRun, cost: Cost }

struct DeviceState {
    cfg: ServeConfig,
    dev: Device,
    shared: Arc<Mutex<Shared>>,
    loaded: BTreeMap<String, Loaded>,
    last_use: HashMap<String, Instant>,
    queues: BTreeMap<String, VecDeque<Item>>,
    reqs: HashMap<u64, Req>,
    paused: HashSet<String>,
    wrun: Option<WhisperRun>,
    diar: Vec<Option<DiarRun>>,
    rr: usize,
    lost: bool,
    /// VAD chunk scores gathered so far, per request (batches run in queue order)
    vad_acc: HashMap<u64, Vec<f32>>,
    /// The generation on the device (one sequence at a time: the model has one KV cache).
    lm_run: Option<(u64, granite_lm::Run)>,
    /// The running generation streams: the text and token count its parts have carried so far.
    lm_sent: Option<(String, usize)>,
    /// The model of `lm_run`.
    lm_model: &'static str,
    /// Requests not admitted yet (held, not refused).
    pending: Vec<Pending>,
    /// The human's memory pressure as last read (batch work is deferred while it lasts), and when.
    pressure: Option<String>,
    pressure_at: Option<Instant>,
    /// A model whose load the gate refused in `unit` (its queued work is held): why, and when.
    blocked: HashMap<String, (String, Instant)>,
    /// The last `ensure` failed in the device's own load (not the gate): its retry waits LOAD_RETRY.
    load_refused: bool,
    /// Models whose blobs are being packed off the device thread (a first use), each pack's result.
    packs: HashMap<String, (Receiver<Result<(), String>>, std::thread::JoinHandle<()>)>,
}

const MODELS: [&str; 11] = [WHISPER, W2V, W2V_EN, NEMOTRON, RESNET, PARAKEET, GRANITE, VAD, GRANITE_LM, QWEN_TTS, QWEN_LM];

/// ESTIMATED resident MiB of a model (weights blob + its programs' arenas at the default buckets),
/// used to decide whether a load fits before it is attempted; the real figure comes from the memory
/// budget after the load.
fn load_estimate_mb(cfg: &ServeConfig, model: &str) -> u64 {
    let m = &cfg.models;
    // the packed blob once it exists; before that the pack's peak (the source's tensors as f32 and
    // their packed copies), about twice the source
    let size = |src: &Option<PathBuf>| -> u64 {
        let Some(src) = src.as_ref() else { return 0 };
        let packed = source(model, m).ok().and_then(|(stem, s, opt)| cfg.blob_dir.as_ref().and_then(|d| blob::cache_path(d, stem, &s, opt).ok()));
        if let Some(b) = packed.and_then(|b| std::fs::metadata(b).ok()) { return b.len() >> 20; }
        2 * std::fs::metadata(src).map(|x| x.len() >> 20).unwrap_or(0)
    };
    match model {
        // blob about 1.6 GB, caches 0.62 GB, encoder arenas
        WHISPER => size(&m.whisper_dir.as_ref().map(|d| d.join("model.safetensors"))).max(1600) + 620 + 4 * 40 + 200,
        W2V => size(&m.w2v_checkpoint) + 600,
        // base: a quarter of the large model's weights (370 MB f32 source), arenas at 768 wide
        W2V_EN => size(&m.w2v_en_checkpoint) + 450,
        RESNET => size(&m.resnet_onnx) + 400,
        NEMOTRON => size(&m.nemotron_checkpoint) + 500,
        PARAKEET => size(&m.parakeet_checkpoint) + 800,
        GRANITE => size(&m.granite_dir.as_ref().map(|d| d.join("model.onnx"))) + 200,
        // blob 6 MB; one 32-chunk program (arena about 150 MiB, MEASURED by Program::arena_bytes)
        VAD => size(&m.vad_checkpoint) + 200,
        // blob 3.74 GiB (int8 matrices; the f16 embedding table stays on the host), KV cache 320 MiB,
        // prefill arenas (512 rows: about 60 MiB) and the decode program (MEASURED by Program::arena_bytes)
        GRANITE_LM => 3740 + 320 + 200,
        // int8 matrices 3.45 GiB and the int8 tied head 0.36 GiB (the f16 table stays on the host), KV
        // cache 576 MiB (36 layers, heads of 128), arenas (ESTIMATED from granite's)
        QWEN_LM => 3840 + 576 + 250,
        // blobs 1.31 GiB on the device (the 0.6 GiB text table and its projection stay on the host) and
        // 0.45 GiB (codec, f32); f32 caches 0.59 GiB; codec arenas (160-frame bucket) about 0.6 GiB
        // (ESTIMATED from the tensor sizes)
        QWEN_TTS => 1310 + 450 + 590 + 600,
        _ => 0,
    }
}

/// A configured source path that exists, else an error naming the option (no CPU fallback here: the
/// caller chose this worker).
fn need(p: &Option<PathBuf>, what: &str) -> Result<PathBuf, Error> {
    let p = p.clone().ok_or_else(|| Error::Input(format!("this worker has no models.{what} configured (services.spirivia.processing.gpu.models.{what})")))?;
    if !p.exists() { return Err(Error::Input(format!("models.{what} = {} does not exist (services.spirivia.processing.gpu.models.{what})", p.display()))); }
    Ok(p)
}

fn need_blob_dir(cfg: &ServeConfig) -> Result<PathBuf, Error> {
    cfg.blob_dir.clone().ok_or_else(|| Error::Input("this worker has no blob_dir configured (where packed weights are kept)".into()))
}

/// A model's blob cache stem, source files (their content identities address the blob) and pack options.
fn source(model: &str, m: &ModelPaths) -> Result<(&'static str, Vec<PathBuf>, &'static str), Error> {
    Ok(match model {
        WHISPER => ("whisper", vec![need(&m.whisper_dir, "whisper_dir")?.join("model.safetensors")], whisper::PACK_OPTIONS),
        W2V => ("w2v", vec![need(&m.w2v_checkpoint, "w2v_checkpoint")?], "wav2vec2-xlsr-53-pt f16rows+split+f32 v1"),
        W2V_EN => ("w2v-en", vec![need(&m.w2v_en_checkpoint, "w2v_en_checkpoint")?], "wav2vec2-base-960h-en torchaudio f16rows+split+f32 v1"),
        RESNET => ("resnet293", vec![need(&m.resnet_onnx, "resnet_onnx")?], "resnet293 onnx f16rows+f32 v1"),
        NEMOTRON => ("nemotron", vec![need(&m.nemotron_checkpoint, "nemotron_checkpoint")?], "nemotron-3-diarization f16hi+lo+f32 v1"),
        PARAKEET => ("parakeet", vec![need(&m.parakeet_checkpoint, "parakeet_checkpoint")?], "parakeet-tdt-0.6b-v3 f16hi+lo+f32 v1"),
        GRANITE => ("granite", vec![need(&m.granite_dir, "granite_dir")?.join("model.onnx")], granite::PACK_OPTIONS),
        VAD => ("pyannote-vad", vec![need(&m.vad_checkpoint, "vad_checkpoint")?], pyannote::PACK_OPTIONS),
        GRANITE_LM => ("granite-lm", granite_lm::shards(&need(&m.granite_lm_dir, "granite_lm_dir")?)?, granite_lm::PACK_OPTIONS),
        QWEN_LM => ("qwen-lm", granite_lm::shards(&need(&m.qwen_lm_dir, "qwen_lm_dir")?)?, granite_lm::QWEN3_4B.pack_options),
        QWEN_TTS => ("qwen-tts", qwen_tts::sources(&need(&m.qwen_tts_dir, "qwen_tts_dir")?), qwen_tts::SERVE_QUANT.pack_options()),
        other => return Err(Error::Input(format!("unknown model {other}"))),
    })
}

/// The model's verified blob, packed from its source on first use (blob::cached).
pub fn model_blob(cfg: &ServeConfig, model: &str) -> Result<PathBuf, Error> {
    let (stem, src, opt) = source(model, &cfg.models)?;
    let dir = need_blob_dir(cfg)?;
    let s = src[0].clone();
    blob::cached(&dir, stem, &src, opt, |out| match model {
        WHISPER => whisper::pack_to(&s, out),
        W2V => w2v::pack(&s, out).map(drop),
        W2V_EN => w2v::pack_torchaudio(&s, out).map(drop),
        RESNET => resnet293::pack(&s, out).map(drop),
        NEMOTRON => nemotron::pack(&s, out).map(drop),
        PARAKEET => parakeet::pack(&s, out).map(drop),
        GRANITE => granite::pack_onnx(&s, out).map(drop),
        VAD => pyannote::pack(&s, out).map(drop),
        GRANITE_LM => granite_lm::pack(&src, out),
        QWEN_LM => granite_lm::pack_arch(&granite_lm::QWEN3_4B, &src, out),
        QWEN_TTS => qwen_tts::pack(s.parent().unwrap_or(Path::new(".")), out, qwen_tts::SERVE_QUANT),
        _ => unreachable!(),
    })
}

/// The codec's source (the speech tokenizer's decoder).
fn codec_source(cfg: &ServeConfig) -> Result<Vec<PathBuf>, Error> {
    Ok(vec![need(&cfg.models.qwen_tts_dir, "qwen_tts_dir")?.join("speech_tokenizer").join("model.safetensors")])
}

/// The codec's blob, packed on first use.
fn codec_blob(cfg: &ServeConfig) -> Result<PathBuf, Error> {
    let src = codec_source(cfg)?;
    let dir = need_blob_dir(cfg)?;
    let d = src[0].parent().unwrap_or(Path::new(".")).to_path_buf();
    blob::cached(&dir, "qwen-codec", &src, qwen_codec::PACK_OPTIONS, |out| qwen_codec::pack(&d, out))
}

/// Every blob `model` loads from is packed already (a missing source or blob_dir counts as packed:
/// the load names that error itself).
fn blobs_packed(cfg: &ServeConfig, model: &str) -> bool {
    let Some(dir) = cfg.blob_dir.as_ref() else { return true };
    let at = |stem: &str, src: &[PathBuf], opt: &str| blob::cache_path(dir, stem, src, opt).map(|p| p.exists()).unwrap_or(true);
    let main = source(model, &cfg.models).map(|(stem, src, opt)| at(stem, &src, opt)).unwrap_or(true);
    main && (model != QWEN_TTS || codec_source(cfg).map(|src| at("qwen-codec", &src, qwen_codec::PACK_OPTIONS)).unwrap_or(true))
}

/// Pack every blob `model` loads from (CPU and disk only: no device).
fn pack_blobs(cfg: &ServeConfig, model: &str) -> Result<(), Error> {
    model_blob(cfg, model)?;
    if model == QWEN_TTS { codec_blob(cfg)?; }
    Ok(())
}

/// What `ensure` does about a model's blobs once the gate admitted its load.
#[derive(Debug, PartialEq)]
enum PackGate { Load, Start, Wait, Failed(String) }

/// The blobs are packed: load. Else a pack that ended well loads, one that failed answers its error
/// (the next request packs again), one still running waits, and with none a pack starts, off the
/// device thread: the device keeps serving the other models and the held request hears why.
fn pack_gate(packed: bool, pack: Option<&Receiver<Result<(), String>>>) -> PackGate {
    if packed { return PackGate::Load; }
    let Some(rx) = pack else { return PackGate::Start };
    match rx.try_recv() {
        Ok(Ok(())) => PackGate::Load,
        Ok(Err(e)) => PackGate::Failed(e),
        Err(std::sync::mpsc::TryRecvError::Empty) => PackGate::Wait,
        Err(std::sync::mpsc::TryRecvError::Disconnected) => PackGate::Failed("the pack ended without a result".into()),
    }
}

impl DeviceState {
    fn fail_req(&mut self, req: u64, f: Fail) {
        if let Some(i) = self.pending.iter().position(|p| p.req == req) { let p = self.pending.remove(i); let _ = p.tx.send(Reply::Fail(f)); return; }
        if let Some(r) = self.drop_req(req) { let _ = r.tx.send(Reply::Fail(f)); }
    }

    /// Take a request off the device: its queued items, its windows in the decoder, its runs.
    fn drop_req(&mut self, req: u64) -> Option<Req> {
        let r = self.reqs.remove(&req);
        for q in self.queues.values_mut() { q.retain(|i| i.req() != req); }
        self.vad_acc.remove(&req);
        if let Some(w) = self.wrun.as_mut() {
            let tags: Vec<u64> = w.tags.iter().filter(|(_, v)| v.req == req).map(|(k, _)| *k).collect();
            let set: HashSet<u64> = tags.iter().copied().collect();
            if let Some(Loaded::Whisper(_)) = self.loaded.get(WHISPER) {
                let wm = match self.loaded.get_mut(WHISPER) { Some(Loaded::Whisper(m)) => m, _ => unreachable!() };
                wm.stream_drop(&mut w.stream, |t| set.contains(&t));
            }
            for t in tags { w.tags.remove(&t); }
            w.lang.remove(&req);
        }
        for d in self.diar.iter_mut() { if d.as_ref().is_some_and(|x| x.req == req) { *d = None; } }
        if self.lm_run.as_ref().is_some_and(|(r, _)| *r == req) {
            self.lm_sent = None;
            let (_, run) = self.lm_run.take().unwrap();
            if let Some(Loaded::GraniteLm(m)) = self.loaded.get_mut(self.lm_model) { m.abandon(run); }
        }
        r
    }

    /// A slice overrun stopped the run: every request on the device goes back to wait SLICE_RETRY_S
    /// and runs again (to the same bits), keeping what it delivered; `busy` only past its deadline.
    fn requeue_all(&mut self) {
        let ids: Vec<u64> = self.reqs.keys().copied().collect();
        let now = Instant::now();
        for id in ids {
            let Some(r) = self.drop_req(id) else { continue };
            let resume = Resume { windows: r.resume.windows, parts: r.resume.parts.max(r.parts_seen), extra: r.extra, cost: r.cost };
            let nb = now + Duration::from_secs(SLICE_RETRY_S);
            self.pending.push(Pending { req: id, job: r.job, meta: r.meta, work: r.work, tx: r.tx, since: r.since, not_before: Some(nb), next_try: nb, resume, wait: r.wait });
        }
    }

    /// The human's memory pressure (PSI over the limit, or MemAvailable under the reserve), read at
    /// most every ADMIT_RETRY.
    fn human_pressure(&mut self) -> Option<String> {
        if self.pressure_at.is_none_or(|t| t.elapsed() >= ADMIT_RETRY) {
            let (psi, src) = psi_max(&self.cfg.psi);
            let avail = mem_available_mb(&self.cfg.meminfo).unwrap_or(u64::MAX);
            self.pressure = if psi > self.cfg.psi_limit { Some(psi_reason(psi, src)) }
                else if avail < self.cfg.reserve_mb { Some(format!("{avail} MiB available, under the reserve of {} MiB", self.cfg.reserve_mb)) }
                else { None };
            self.pressure_at = Some(Instant::now());
        }
        self.pressure.clone()
    }

    /// Admit what can run now, interactive first; the rest stays held and hears why. True when
    /// something was admitted or answered.
    fn admit_pending(&mut self) -> bool {
        if self.pending.is_empty() { return false; }
        let now = Instant::now();
        let pressure = self.human_pressure();
        let mut pend = std::mem::take(&mut self.pending);
        let order = admit_order(&pend.iter().map(|p| (p.meta.class == Class::Interactive, p.since)).collect::<Vec<_>>());
        let mut slots: Vec<Option<Pending>> = pend.drain(..).map(Some).collect();
        let mut keep: Vec<(usize, Pending)> = Vec::new();
        let mut moved = false;
        let mut int_short = false;
        for i in order {
            let mut p = slots[i].take().unwrap();
            let interactive = p.meta.class == Class::Interactive;
            if self.paused.contains(&p.job) { let _ = p.tx.send(Reply::Fail(Fail::Paused)); moved = true; continue; }
            let model = p.work.model().to_string();
            let hold = if let Some(nb) = p.not_before.filter(|nb| now < *nb) {
                Some(("a GPU slice ran over budget (the GPU is contended): running again".to_string(), Some(nb.duration_since(now).as_secs_f64())))
            } else if now < p.next_try {
                p.wait.reason.clone().map(|r| (r, None))
            } else {
                let queued = self.queues.get(&model).map(VecDeque::len).unwrap_or(0);
                match hold_before_load(interactive, pressure.as_deref(), int_short, self.loaded.contains_key(&model), queued, self.cfg.max_queue, &model) {
                    Some(why) => { p.next_try = now + ADMIT_RETRY; Some((why, None)) }
                    None => match self.ensure(&model) {
                        Ok(()) => { self.blocked.remove(&model); self.accept(p); moved = true; continue; }
                        Err(Fail::Busy { why, .. }) => {
                            // a pack waits for its thread, not for memory: batch loads go on
                            int_short |= interactive && !self.packs.contains_key(&model);
                            // a load the device refused (its own memory) is not tried again at once
                            p.next_try = now + if std::mem::take(&mut self.load_refused) { LOAD_RETRY } else { ADMIT_RETRY };
                            Some((why, None))
                        }
                        Err(f) => { let _ = p.tx.send(Reply::Fail(f)); moved = true; continue; }
                    },
                }
            };
            match wait_step(&mut p.wait, hold, p.since, p.meta.deadline_s, now) {
                WaitAct::Busy(f) => { let _ = p.tx.send(Reply::Fail(f)); moved = true; }
                WaitAct::Beat(v) => { let _ = p.tx.send(Reply::Waiting(v)); keep.push((i, p)); }
                WaitAct::Nothing => keep.push((i, p)),
            }
        }
        keep.sort_by_key(|(i, _)| *i);
        // requests that arrived meanwhile (none: control runs on this thread) stay after the held ones
        let mut held: Vec<Pending> = keep.into_iter().map(|(_, p)| p).collect();
        held.append(&mut self.pending);
        self.pending = held;
        moved
    }

    /// Admitted requests that cannot run now hear why too: work queued for a model the gate keeps
    /// out, and batch work deferred under the human's pressure with nothing of it on the device.
    fn beat_held(&mut self) {
        let now = Instant::now();
        let hold_batch = self.pressure.clone();
        let mut acts = Vec::new();
        let ids: Vec<u64> = self.reqs.keys().copied().collect();
        for id in ids {
            let r = &self.reqs[&id];
            let queued = self.queues.get(&r.model).is_some_and(|q| q.iter().any(|i| i.req() == id));
            let hold = if !queued || self.in_flight(id) { None }
                else if let Some((why, _)) = self.blocked.get(&r.model) { Some((why.clone(), None)) }
                else if r.meta.class == Class::Batch && let Some(p) = &hold_batch { Some((format!("batch work waits while {p}"), None)) }
                else { None };
            let r = self.reqs.get_mut(&id).unwrap();
            match wait_step(&mut r.wait, hold, r.since, r.meta.deadline_s, now) {
                WaitAct::Busy(f) => acts.push((id, f)),
                WaitAct::Beat(v) => { let _ = r.tx.send(Reply::Waiting(v)); }
                WaitAct::Nothing => {}
            }
        }
        for (id, f) in acts { self.fail_req(id, f); }
    }

    /// Something of `req` is on the device now (a window decoding, a diarization, a generation).
    fn in_flight(&self, req: u64) -> bool {
        self.wrun.as_ref().is_some_and(|w| w.stream.tags().iter().any(|t| w.tags.get(t).is_some_and(|x| x.req == req)))
            || self.diar.iter().flatten().any(|d| d.req == req)
            || self.lm_run.as_ref().is_some_and(|(r, _)| *r == req)
    }

    fn publish(&mut self) {
        let budget = self.dev.heap_budget();
        let used: u64 = budget.iter().map(|b| b.1).sum::<u64>() >> 20;
        let queued: usize = self.queues.values().map(VecDeque::len).sum::<usize>() + self.wrun.as_ref().map(|w| w.tags.len()).unwrap_or(0);
        let mut s = self.shared.lock().unwrap();
        s.loaded = self.loaded.keys().cloned().collect();
        s.resident_mb = used;
        s.queued = queued;
        let held: Vec<&String> = self.pending.iter().map(|p| &p.wait).chain(self.reqs.values().map(|r| &r.wait)).filter_map(|w| w.reason.as_ref()).collect();
        s.waiting = held.len();
        s.waiting_reason = held.first().map(|r| r.to_string());
    }

    /// Make room for `model` and load it; Fail::Busy when it cannot fit now.
    fn ensure(&mut self, model: &str) -> Result<(), Fail> {
        self.last_use.insert(model.to_string(), Instant::now());
        if self.loaded.contains_key(model) { return Ok(()); }
        let need_mb = load_estimate_mb(&self.cfg, model);
        let total = mem_total_mb(&self.cfg.meminfo).unwrap_or(u64::MAX);
        loop {
            let avail = mem_available_mb(&self.cfg.meminfo).unwrap_or(u64::MAX);
            let (psi, src) = psi_max(&self.cfg.psi);
            let cap = self.cfg.cgroup.as_deref().and_then(|d| cgroup_room_mb(d, Path::new("/sys/fs/cgroup")));
            match admit(need_mb, avail, total, self.cfg.reserve_mb, psi, self.cfg.psi_limit, cap) {
                Headroom::Fits => break,
                Headroom::Never => return Err(Fail::Unavailable(match cap {
                    Some((_, lim)) if need_mb > lim => format!("{model} needs about {need_mb} MiB; gpud's memory limit is {lim} MiB"),
                    _ => format!("{model} needs about {need_mb} MiB; this computer has {total} MiB (reserve {} MiB)", self.cfg.reserve_mb),
                })),
                Headroom::Wait => {}
            }
            // evict the least recently used model with no queued or live work
            let idle: Vec<String> = self.loaded.keys().filter(|m| !self.busy(m)).cloned().collect();
            let Some(victim) = idle.into_iter().min_by_key(|m| self.last_use.get(m).copied().unwrap_or_else(Instant::now)) else {
                let why = if psi > self.cfg.psi_limit { format!("{model} waits to load: {}", psi_reason(psi, src)) }
                    else if let Some((room, lim)) = cap.filter(|c| c.0 < need_mb) { format!("{model} needs about {need_mb} MiB; {room} MiB left under gpud's memory limit of {lim} MiB") }
                    else { format!("{model} needs about {need_mb} MiB; {avail} MiB available (reserve {} MiB)", self.cfg.reserve_mb) };
                return Err(Fail::Busy { retry_after_s: 30, why });
            };
            self.unload(&victim);
        }
        // a first use packs the blobs on another thread (a minute or more of CPU), not here
        match pack_gate(blobs_packed(&self.cfg, model), self.packs.get(model).map(|p| &p.0)) {
            PackGate::Load => { self.packs.remove(model); }
            PackGate::Wait => return Err(Fail::Busy { retry_after_s: 30, why: format!("{model}: packing its weights for their first use") }),
            PackGate::Failed(e) => { self.packs.remove(model); return Err(Fail::Unavailable(format!("{model}: {e}"))); }
            // one pack at a time: each peaks at about twice its source in host memory
            PackGate::Start if self.packs.values().any(|p| !p.1.is_finished()) => {
                let other = self.packs.iter().find(|(_, p)| !p.1.is_finished()).map(|(m, _)| m.clone()).unwrap_or_default();
                return Err(Fail::Busy { retry_after_s: 30, why: format!("{model}: its first-use pack waits for {other}'s") });
            }
            PackGate::Start => {
                let (tx, rx) = channel();
                let (cfg, m) = (self.cfg.clone(), model.to_string());
                let spawned = std::thread::Builder::new().name("pack".into()).spawn(move || { let _ = tx.send(pack_blobs(&cfg, &m).map_err(|e| e.to_string())); });
                let h = spawned.map_err(|e| Fail::Unavailable(format!("{model}: cannot start its pack: {e}")))?;
                self.packs.insert(model.to_string(), (rx, h));
                return Err(Fail::Busy { retry_after_s: 30, why: format!("{model}: packing its weights for their first use") });
            }
        }
        // a load runs on this thread and a first one builds and tunes the model's kernels (minutes):
        // the connections tell their held requests why meanwhile (`Shared::busy`)
        self.shared.lock().unwrap().busy = Some(format!("the device is loading {model}"));
        let r = self.load(model);
        self.shared.lock().unwrap().busy = None;
        match r {
            Ok(l) => { self.loaded.insert(model.to_string(), l); self.publish(); Ok(()) }
            Err(Error::DeviceLost) => { self.lost = true; Err(Fail::DeviceLost) }
            Err(Error::Memory { needed_mb, free_mb }) => { self.load_refused = true; Err(Fail::Busy { retry_after_s: 30, why: format!("{model}: needed {needed_mb} MiB, free {free_mb} MiB") }) }
            Err(e) => Err(Fail::Unavailable(format!("{model}: {e}"))),
        }
    }

    fn busy(&self, model: &str) -> bool {
        self.queues.get(model).is_some_and(|q| !q.is_empty())
            || (model == WHISPER && self.wrun.as_ref().is_some_and(|w| !w.stream.is_idle()))
            || (model == NEMOTRON && self.diar.iter().any(Option::is_some))
            || (model == self.lm_model && self.lm_run.is_some())
    }


    /// `model` has work on the device or queued work that may start now.
    fn active(&self, model: &str) -> bool {
        self.queues.get(model).is_some_and(|q| q.iter().any(|i| self.live_req(i.req())))
            || (model == WHISPER && self.wrun.as_ref().is_some_and(|w| !w.stream.is_idle()))
            || (model == NEMOTRON && self.diar.iter().any(Option::is_some))
            || (model == self.lm_model && self.lm_run.is_some())
    }

    fn unload(&mut self, model: &str) {
        if let Some(l) = self.loaded.remove(model) {
            if model == WHISPER { self.wrun = None; }
            if model == NEMOTRON { self.diar.clear(); }
            if model == self.lm_model { self.lm_run = None; }
            l.free(&mut self.dev);
            eprintln!("spirivia-gpud: evicted {model}");
        }
        self.publish();
    }

    fn load(&mut self, model: &str) -> Result<Loaded, Error> {
        let m = self.cfg.models.clone();
        let t0 = Instant::now();
        let bp = model_blob(&self.cfg, model)?;
        let dev = &mut self.dev;
        let l = match model {
            WHISPER => Loaded::Whisper(Box::new(whisper::Whisper::load_blob(dev, &need(&m.whisper_dir, "whisper_dir")?, &bp, whisper::DEFAULT_DEC)?)),
            PARAKEET => {
                let b = blob::Blob::open(&bp)?;
                let v = m.parakeet_tokenizer.as_ref().map(|t| parakeet::Vocab::load(t)).transpose()?;
                Loaded::Parakeet(Box::new(parakeet::Parakeet::new(dev, &b, parakeet::Precision::F32FmaTree)?), v)
            }
            W2V => {
                let b = blob::Blob::open(&bp)?;
                let vocab = std::fs::read_to_string(need(&m.w2v_vocab, "w2v_vocab")?)?;
                let d = align::dict_from_vocab(&vocab).map_err(Error::Input)?;
                Loaded::W2v(Box::new(w2v::Wav2Vec2::new(w2v::Weights::load(dev, &b, w2v::Precision::F32Split)?, w2v::SLICE_MS)), d)
            }
            W2V_EN => {
                let b = blob::Blob::open(&bp)?;
                Loaded::W2v(Box::new(w2v::Wav2Vec2::new(w2v::Weights::load(dev, &b, w2v::Precision::F32Split)?, w2v::SLICE_MS)), align::dict_from_labels(&align::EN_LABELS))
            }
            RESNET => { let b = blob::Blob::open(&bp)?; Loaded::Resnet(Box::new(resnet293::Resnet293::new(resnet293::Weights::load(dev, &b)?, resnet293::SLICE_MS))) }
            NEMOTRON => {
                let b = blob::Blob::open(&bp)?;
                let mut n = nemotron::Nemotron::new(dev, &b, nemotron::Precision::F32Fma, nemotron::SLICE_MS)?;
                n.warm(dev, &[self.cfg.diarize_slots])?;
                Loaded::Nemotron(Box::new(n))
            }
            GRANITE => {
                let b = blob::Blob::open(&bp)?;
                let w = granite::Weights::load(dev, &b, granite::Precision::F32)?;
                Loaded::Granite(Box::new(granite::Granite::new(w, granite::tokenizer(&need(&m.granite_dir, "granite_dir")?)?, granite::SLICE_MS)))
            }
            VAD => { let b = blob::Blob::open(&bp)?; Loaded::Vad(Box::new(pyannote::Vad::load(dev, &b)?)) }
            GRANITE_LM => Loaded::GraniteLm(Box::new(granite_lm::GraniteLm::load(dev, &need(&m.granite_lm_dir, "granite_lm_dir")?, &bp, granite_lm::DEFAULT_DEC, granite_lm::SLICE_MS)?)),
            QWEN_LM => Loaded::GraniteLm(Box::new(granite_lm::GraniteLm::load_arch(dev, &granite_lm::QWEN3_4B, &need(&m.qwen_lm_dir, "qwen_lm_dir")?, &bp, granite_lm::DEFAULT_DEC, granite_lm::SLICE_MS)?)),
            QWEN_TTS => {
                let cb = codec_blob(&self.cfg)?;
                Loaded::Speak(Box::new(qwen_speak::Speaker::load(&mut self.dev, &need(&m.qwen_tts_dir, "qwen_tts_dir")?, &bp, &cb, crate::plan::DEFAULT_SLICE_MS)?))
            }
            other => return Err(Error::Input(format!("unknown model {other}"))),
        };
        eprintln!("spirivia-gpud: loaded {model} in {:.1} s", t0.elapsed().as_secs_f64());
        Ok(l)
    }

    /// Batch size that fits what is free now (bits do not depend on it).
    fn batch(&self, per_slot_mb: u64, max: u32) -> u32 {
        let mut avail = mem_available_mb(&self.cfg.meminfo).unwrap_or(u64::MAX).saturating_sub(self.cfg.reserve_mb);
        if let Some((room, _)) = self.cfg.cgroup.as_deref().and_then(|d| cgroup_room_mb(d, Path::new("/sys/fs/cgroup"))) { avail = avail.min(room); }
        if psi_max(&self.cfg.psi).0 > self.cfg.psi_limit { return 1; }
        let mut b = max;
        while b > 1 && b as u64 * per_slot_mb > avail { b /= 2; }
        b.max(1)
    }

    /// Put an admitted request on the device (its model is resident).
    fn accept(&mut self, p: Pending) {
        let Pending { req, job, meta, work, tx, since, resume, wait, .. } = p;
        let model = work.model().to_string();
        let orig = work.clone();
        let mut work = work;
        if let Work::Transcribe { prompt: Some(p), decode, .. } = &mut work {
            let Some(Loaded::Whisper(m)) = self.loaded.get(WHISPER) else { unreachable!("parse: prompt is whisper's only") };
            match m.tokens.prompt(p) { Ok(t) => decode.prompt = t, Err(e) => { let _ = tx.send(Reply::Fail(Fail::Input(e.to_string()))); return; } }
        }
        let mut items = Vec::new();
        let clip = matches!(work, Work::Transcribe { clip: true, .. });
        let decode = match &work { Work::Transcribe { decode, .. } => Some(decode.clone()), _ => None };
        let (of, acc_n) = match work {
            Work::Transcribe { audio, windows, lang, decode, .. } => {
                let n = windows.len();
                for (index, window) in windows.into_iter().enumerate() {
                    if resume.windows.contains(&index) { continue; }
                    items.push(Item::Window { req, index, window, audio: audio.clone(), lang: lang.clone(), decode: decode.clone() });
                }
                (n, 0)
            }
            Work::Align { audio, segs, spans, .. } => { items.push(Item::AlignAll { req, audio, segs, spans }); (0, 0) }
            Work::Diarize { audio } => { items.push(Item::File { req, audio }); (0, 0) }
            Work::EmbedSpeakers { audio, spans } => {
                let n = spans.len();
                for (k, c) in spans.chunks(16).enumerate() { items.push(Item::Spans { req, first: k * 16, audio: audio.clone(), spans: c.to_vec() }); }
                (0, n)
            }
            Work::EmbedText { texts } => { items.push(Item::Texts { req, texts }); (0, 0) }
            Work::Generate { input, max_new, sampling, stream, .. } => { items.push(Item::Gen { req, input, max_new, sampling, stream }); (0, 0) }
            Work::Speak { chunks, voice, lang, format, seed } => {
                let n = chunks.len();
                let mut i = 0;
                while i < n {
                    let mut j = i + 1;
                    if matches!(chunks[i], qwen_speak::Chunk::Say(_)) { while j < n && j - i < qwen_tts::SLOTS && matches!(chunks[j], qwen_speak::Chunk::Say(_)) { j += 1; } }
                    let seeds = (0..j - i).filter(|_| matches!(chunks[i], qwen_speak::Chunk::Say(_))).map(|k| qwen_speak::sentence_seed(seed, i, k)).collect();
                    items.push(Item::Speak { req, index0: i, chunks: chunks[i..j].to_vec(), seeds, voice: voice.clone(), lang, format, skip: 0 });
                    i = j;
                }
                (n, 0)
            }
            Work::Warm { .. } => (0, 0),
            Work::Vad { audio } => {
                let total = pyannote::Vad::total_chunks(audio.len());
                let per = match self.loaded.get(VAD) { Some(Loaded::Vad(m)) => m.batch() as u64, _ => pyannote::BATCH as u64 };
                let mut c0 = 0;
                while c0 < total { items.push(Item::VadBatch { req, audio: audio.clone(), c0 }); c0 += per; }
                self.vad_acc.insert(req, Vec::new());
                (0, 0)
            }
        };
        let left = items.len();
        let extra = resume.extra.clone();
        let r = Req { job, meta, since, work: orig, resume: resume.clone(), parts_seen: 0, wait, decode, clip, tx, cost: resume.cost, left, of, model: model.clone(), bin: vec![Vec::new(); acc_n], extra };
        self.reqs.insert(req, r);
        if left == 0 { self.complete(req); return; }
        self.queues.entry(model).or_default().extend(items);
        self.publish();
    }

    fn complete(&mut self, req: u64) {
        let Some(r) = self.reqs.remove(&req) else { return };
        let backend = self.backend_of(&r.model, r.decode.as_ref());
        let mut done = json!({"type": "done", "backend": backend, "cost": r.cost.json(), "model": r.model});
        if let Value::Object(extra) = &r.extra { for (k, v) in extra { done[k] = v.clone(); } }
        let mut bin = Vec::new();
        if !r.bin.is_empty() { for b in &r.bin { bin.extend_from_slice(b); } }
        {
            let mut s = self.shared.lock().unwrap();
            s.attributed.add(r.cost);
            s.served += 1;
        }
        if self.cfg.validation {
            let m = self.dev.take_messages();
            if !m.is_empty() { let _ = r.tx.send(Reply::Fail(Fail::Internal(format!("{} validation messages: {}", m.len(), m.join(" | "))))); return; }
        }
        let _ = r.tx.send(Reply::Done(done, bin));
    }

    fn backend_of(&self, model: &str, decode: Option<&whisper::Decode>) -> String {
        match self.loaded.get(model) {
            Some(Loaded::Whisper(m)) => m.backend(&self.dev, &decode.cloned().unwrap_or_else(whisper::Decode::whisperx_default)).stamp(),
            Some(Loaded::Parakeet(m, _)) => m.backend(&self.dev).stamp(),
            Some(Loaded::W2v(m, _)) => m.backend(&self.dev).stamp(),
            Some(Loaded::Resnet(m)) => m.backend(&self.dev).stamp(),
            Some(Loaded::Nemotron(m)) => m.backend(&self.dev).stamp(),
            Some(Loaded::Granite(m)) => m.backend(&self.dev).stamp(),
            Some(Loaded::Vad(m)) => m.backend().stamp(),
            Some(Loaded::GraniteLm(m)) => m.backend(&self.dev).stamp(),
            Some(Loaded::Speak(m)) => m.backend(&self.dev).stamp(),
            None => String::new(),
        }
    }

    /// One part finished for `req` (charged `cost`); completes the request after its last.
    fn part(&mut self, req: u64, cost: Cost, part: Option<Value>) {
        let Some(r) = self.reqs.get_mut(&req) else { return };
        r.cost.add(cost);
        if let Some(p) = part {
            if let Some(i) = p["index"].as_u64() { r.resume.windows.insert(i as usize); }
            let _ = r.tx.send(Reply::Part(p, Vec::new()));
        }
        r.left = r.left.saturating_sub(1);
        if r.left == 0 { self.complete(req); }
    }

    fn control(&mut self, m: Msg) {
        match m {
            Msg::Work { req, job, meta, work, tx, conn_cpu } => {
                let now = Instant::now();
                self.pending.push(Pending { req, job, meta, work, tx, since: now, not_before: None, next_try: now, resume: Resume { cost: Cost { cpu_s: conn_cpu, gpu_s: 0.0 }, ..Resume::default() }, wait: Wait::default() });
            }
            Msg::Cancel { job } => {
                let reqs: Vec<u64> = self.reqs.iter().filter(|(_, r)| r.job == job).map(|(k, _)| *k).chain(self.pending.iter().filter(|p| p.job == job).map(|p| p.req)).collect();
                for r in reqs { self.fail_req(r, Fail::Cancelled); }
                self.paused.remove(&job);
                let mut sh = self.shared.lock().unwrap();
                sh.paused.remove(&job);
                sh.halt.remove(&job);
            }
            Msg::Pause { job } => {
                self.paused.insert(job.clone());
                self.shared.lock().unwrap().paused.insert(job.clone());
                // the job's live windows leave the decoder (their slots go to other jobs) and wait, at the
                // front of the queue, for resume: they decode again from their audio, to the same bits
                let reqs: HashSet<u64> = self.reqs.iter().filter(|(_, r)| r.job == job).map(|(k, _)| *k).collect();
                if let (Some(w), Some(Loaded::Whisper(m))) = (self.wrun.as_mut(), self.loaded.get_mut(WHISPER)) {
                    let tags: HashSet<u64> = w.tags.iter().filter(|(_, v)| reqs.contains(&v.req)).map(|(k, _)| *k).collect();
                    let gone = m.stream_drop(&mut w.stream, |t| tags.contains(&t));
                    let q = self.queues.entry(WHISPER.to_string()).or_default();
                    for (tag, _) in gone.into_iter().rev() {
                        if let Some(t) = w.tags.remove(&tag) { q.push_front(t.item()); }
                    }
                }
            }
            Msg::Resume { job } => { self.paused.remove(&job); self.shared.lock().unwrap().paused.remove(&job); }
            Msg::Gone { req } => self.fail_req(req, Fail::Cancelled),
        }
    }

    /// The request's queued work may start now: its job is not paused, and it is not batch work
    /// deferred under the human's memory pressure (work already on the device drains).
    fn live_req(&self, req: u64) -> bool { self.reqs.get(&req).is_some_and(|r| may_start(r, &self.paused, self.pressure.is_some())) }
    fn interactive(&self, req: u64) -> bool { self.reqs.get(&req).is_some_and(|r| r.meta.class == Class::Interactive) }

    /// What `model` could run now: (any work, interactive work).
    fn work_of(&self, model: &str) -> (bool, bool) {
        // the gate keeps this model out: its work waits (and hears why) until the next try
        if self.blocked.get(model).is_some_and(|(_, t)| t.elapsed() < ADMIT_RETRY) { return (false, false); }
        // one LM run at a time: a waiting LM has no work while the other owns the run, so the owner is picked
        if lm_waits(model, self.lm_run.is_some(), self.lm_model) { return (false, false); }
        let mut any = false;
        let mut int = false;
        let mut see = |req: u64| if self.live_req(req) { any = true; int |= self.interactive(req); };
        if let Some(q) = self.queues.get(model) { for i in q { see(i.req()); } }
        match model {
            WHISPER => if let Some(w) = &self.wrun { for t in w.stream.tags() { if let Some(x) = w.tags.get(&t) { see(x.req); } } },
            NEMOTRON => for d in self.diar.iter().flatten() { see(d.req); },
            m if m == self.lm_model => if let Some((q, _)) = &self.lm_run { see(*q); },
            _ => {}
        }
        // the stream steps its live windows even when their requests are gone (they leave on the step)
        if model == WHISPER && self.wrun.as_ref().is_some_and(|w| !w.stream.is_idle()) { any = true; }
        (any, int)
    }

    /// Run one unit: of a model with interactive work if there is one, else of the next model with
    /// work (round robin). False when nothing ran.
    fn unit(&mut self) -> Result<bool, Error> {
        let work: Vec<(bool, bool)> = MODELS.iter().map(|m| self.work_of(m)).collect();
        if let Some((i, int)) = pick_model(self.rr, &work) {
            let model = MODELS[i];
            // interactive work does not take the batch's turn
            if !int { self.rr = (i + 1) % MODELS.len(); }
            match self.ensure(model) {
                Ok(()) => { self.blocked.remove(model); }
                // no room now: its queued work is held, not refused (beat_held tells it why)
                Err(Fail::Busy { why, .. }) => { self.blocked.insert(model.to_string(), (why, Instant::now())); return Ok(false); }
                Err(f) => {
                    // the model cannot come back here: its waiting requests get the reason
                    let reqs: Vec<u64> = self.queues.get(model).map(|q| q.iter().map(Item::req).collect::<HashSet<_>>().into_iter().collect()).unwrap_or_default();
                    for r in reqs { self.fail_req(r, f.clone()); }
                    return Ok(true);
                }
            }
            self.last_use.insert(model.to_string(), Instant::now());
            match model {
                WHISPER => self.unit_whisper()?,
                NEMOTRON => self.unit_nemotron()?,
                GRANITE_LM | QWEN_LM => self.unit_lm(model)?,
                QWEN_TTS => self.unit_speak()?,
                _ => self.unit_simple(model)?,
            }
            return Ok(true);
        }
        Ok(false)
    }

    /// Position in `model`'s queue of the next runnable item, interactive first.
    fn next_pos(&self, model: &str) -> Option<usize> { next_pos(self.queues.get(model)?, &self.reqs, &self.paused, self.pressure.is_some()) }

    fn take_next(&mut self, model: &str) -> Option<Item> {
        let pos = self.next_pos(model)?;
        self.queues.get_mut(model)?.remove(pos)
    }

    fn unit_whisper(&mut self) -> Result<(), Error> {
        // the queue as admission sees it: per item (a window, its stream key, runnable, interactive)
        let view: Vec<(bool, Option<whisper::Decode>, bool, bool)> = self.queues.get(WHISPER).map(|q| q.iter().map(|i| match i {
            Item::Window { req, decode, .. } => (true, Some(decode.stream_key()), self.live_req(*req), self.interactive(*req)),
            _ => (false, None, false, false),
        }).collect()).unwrap_or_default();
        let live_int = self.wrun.as_ref().map(|w| w.stream.tags().iter().filter(|t| w.tags.get(t).is_some_and(|x| self.interactive(x.req))).count()).unwrap_or(0);
        let Some(Loaded::Whisper(m)) = self.loaded.get_mut(WHISPER) else { return Ok(()) };
        // the stream decodes one set of options but the prompt (that is per window); another set waits
        // until it drains. The head is the first interactive window, else the first window.
        let head_opts = first_pos(view.iter().map(|v| (v.0 && v.2, v.3))).and_then(|i| view[i].1.clone());
        let rebuild = match (&self.wrun, &head_opts) { (None, Some(_)) => true, (Some(w), Some(o)) => w.stream.is_idle() && w.stream.opts != *o, _ => false };
        if rebuild {
            let o = head_opts.clone().unwrap();
            match m.stream(&o) {
                Ok(s) => self.wrun = Some(WhisperRun { stream: s, tags: HashMap::new(), next_tag: 0, lang: HashMap::new() }),
                Err(e) => {
                    let reqs: Vec<u64> = self.queues[WHISPER].iter().filter(|i| matches!(i, Item::Window { decode, .. } if decode.stream_key() == o)).map(Item::req).collect();
                    for r in reqs { self.fail_req(r, Fail::Internal(e.to_string())); }
                    return Ok(());
                }
            }
        }
        let Some(w) = self.wrun.as_mut() else { return Ok(()) };
        let q = self.queues.entry(WHISPER.to_string()).or_default();
        // admission: one window per unit, interactive first. The encoder is the longest unit (a cancel
        // or pause acts after it), and batching windows through it is not cheaper per window
        // (calibrated 5.3 s for one, 37.5 s for four under validation)
        let fits = |v: &(bool, Option<whisper::Decode>, bool, bool)| v.0 && v.2 && v.1.as_ref() == Some(&w.stream.opts);
        let int_waiting = view.iter().any(|v| v.3 && v.0 && v.2);
        let next_interactive = first_pos(view.iter().map(|v| (fits(v) && v.3, true)));
        let next_batch = first_pos(view.iter().map(|v| (fits(v) && !v.3, true)));
        // where the interactive clip's encoder program is built: in a free slot, in a batch window's slot
        let clip_len = next_interactive.and_then(|i| match &q[i] { Item::Window { req, window, audio, .. } if self.reqs.get(req).is_some_and(|r| r.clip) => Some(window.1.min(audio.len()).saturating_sub(window.0)), _ => None });
        let prog = w.stream.progress();
        let free_slots: Vec<usize> = (0..whisper::MAX_WINDOWS).filter(|k| !prog.iter().any(|p| p.1 == *k)).collect();
        let is_int = |t: &u64| w.tags.get(t).is_some_and(|x| self.reqs.get(&x.req).is_some_and(|r| r.meta.class == Class::Interactive));
        let pick = admit_pick(Admit {
            policy: self.cfg.interactive_slot,
            free: w.stream.free_slots(),
            live_interactive: live_int,
            interactive_waiting: int_waiting,
            next_interactive,
            next_batch,
            free_ready: clip_len.is_none_or(|n| free_slots.iter().any(|&k| m.clip_ready(k, n))),
            busy_ready: clip_len.is_some_and(|n| prog.iter().any(|(t, k, _)| !is_int(t) && m.clip_ready(*k, n))),
        });
        let mut admit = Vec::new();
        let mut detect_cost: Vec<(u64, whisper::Cost)> = Vec::new();
        if let Some((mut i, preempt)) = pick {
            if preempt {
                // a batch window gives its slot back and waits at the front of the queue; it decodes
                // again from its audio, to the same bits (T4). For a clip, a slot whose encoder for its
                // length is built goes first (a first build calibrates, seconds); then the least decoding done.
                let batch: Vec<(u64, usize, usize)> = w.stream.progress().into_iter().filter(|(t, _, _)| !w.tags.get(t).is_some_and(|x| self.reqs.get(&x.req).is_some_and(|r| r.meta.class == Class::Interactive))).collect();
                let mut moved = 0;
                if let Some(&(tag, _, _)) = batch.iter().min_by_key(|(_, slot, steps)| (!clip_len.is_some_and(|n| m.clip_ready(*slot, n)), *steps)) {
                    m.stream_drop(&mut w.stream, |t| t == tag);
                    if let Some(t) = w.tags.remove(&tag) { q.push_front(t.item()); moved = 1; }
                }
                i += moved;
            }
            let window_item = if w.stream.free_slots() > 0 { q.remove(i) } else { None };
            if let Some(Item::Window { req, index, window, audio, lang, decode }) = window_item {
                let tok = match w.lang.get(&req) {
                    Some(t) => *t,
                    None => match &lang {
                        Some(code) => match m.tokens.lang.get(code) { Some(t) => *t, None => { q.push_front(Item::Window { req, index, window, audio, lang, decode }); let r = req; self.fail_req(r, Fail::Input(format!("language {}", lang_name(&self.reqs, r)))); return Ok(()); } },
                        None => {
                            let clip = self.reqs.get(&req).is_some_and(|r| r.clip);
                            let head = if clip { &audio[window.0.min(audio.len())..window.1.min(audio.len())] } else { &audio[..] };
                            let (t, c) = m.stream_detect_clip(&mut self.dev, &w.stream, head, clip)?;
                            detect_cost.push((req, c));
                            t
                        }
                    },
                };
                w.lang.insert(req, tok);
                let tag = w.next_tag;
                w.next_tag += 1;
                let pcm = audio[window.0.min(audio.len())..window.1.min(audio.len())].to_vec();
                let clip = self.reqs.get(&req).is_some_and(|r| r.clip);
                admit.push(whisper::StreamWin { tag, window, pcm, lang: tok, clip, prompt: decode.prompt.clone() });
                w.tags.insert(tag, Tagged { req, index, window, audio, lang, decode });
            }
        }
        if !admit.is_empty() { m.stream_admit(&mut self.dev, &mut w.stream, admit)?; }
        let int_tags: HashSet<u64> = w.tags.iter().filter(|(_, x)| self.reqs.get(&x.req).is_some_and(|r| r.meta.class == Class::Interactive)).map(|(t, _)| *t).collect();
        let alone = self.cfg.interactive_alone && w.stream.tags().iter().any(|t| int_tags.contains(t));
        let outs = m.stream_step_held(&mut self.dev, &mut w.stream, |t| alone && !int_tags.contains(&t))?;
        let mut done = Vec::new();
        for (tag, o) in outs {
            let Some(Tagged { req, index, window, .. }) = w.tags.remove(&tag) else { continue };
            let lang_code = w.lang.get(&req).and_then(|t| m.tokens.lang_code(*t)).unwrap_or("").to_string();
            done.push((req, index, window, o, lang_code));
        }
        for (req, c) in detect_cost { if let Some(r) = self.reqs.get_mut(&req) { r.cost.add(Cost { cpu_s: c.cpu_s, gpu_s: c.gpu_s }); } }
        for (req, index, window, o, lang) in done {
            let of = self.reqs.get(&req).map(|r| r.of).unwrap_or(0);
            let p = json!({"type": "part", "index": index, "of": of, "window": [window.0, window.1], "tokens": o.tokens, "text": o.text, "score": o.score, "avg_logprob": o.avg_logprob,
                "compression_ratio": o.compression_ratio, "temperature": o.temperature, "lang": lang, "cost": {"cpu_s": o.cost.cpu_s, "gpu_s": o.cost.gpu_s}});
            if let Some(r) = self.reqs.get_mut(&req) { if r.extra.is_null() { r.extra = json!({"lang": lang}); } }
            self.part(req, Cost { cpu_s: o.cost.cpu_s, gpu_s: o.cost.gpu_s }, Some(p));
        }
        Ok(())
    }

    fn unit_nemotron(&mut self) -> Result<(), Error> {
        let slots = self.cfg.diarize_slots as usize;
        if self.diar.len() != slots { self.diar.resize_with(slots, || None); }
        let Some(Loaded::Nemotron(m)) = self.loaded.get_mut(NEMOTRON) else { return Ok(()) };
        // files join free slots at chunk boundaries
        for s in 0..slots {
            if self.diar[s].is_some() { continue; }
            let Some(pos) = self.queues.get(NEMOTRON).and_then(|q| next_pos(q, &self.reqs, &self.paused, self.pressure.is_some())) else { break };
            let Some(Item::File { req, audio }) = self.queues.get_mut(NEMOTRON).and_then(|q| q.remove(pos)) else { continue };
            let (c0, g0) = (thread_cpu(), m.gpu_s);
            match m.start(&mut self.dev, &audio) {
                Ok(run) => self.diar[s] = Some(DiarRun { req, run, cost: Cost { cpu_s: thread_cpu() - c0, gpu_s: m.gpu_s - g0 } }),
                Err(Error::Input(e)) => { self.fail_req(req, Fail::Input(e)); return Ok(()); }
                Err(e) => return Err(e),
            }
        }
        let live: Vec<usize> = (0..slots).filter(|&s| self.diar[s].as_ref().is_some_and(|d| !d.run.done() && self.reqs.get(&d.req).is_some_and(|r| !self.paused.contains(&r.job)))).collect();
        if !live.is_empty() {
            let (c0, g0) = (thread_cpu(), m.gpu_s);
            {
                let mut by_slot: Vec<Option<&mut nemotron::FileRun>> = Vec::with_capacity(slots);
                for (s, d) in self.diar.iter_mut().enumerate() { by_slot.push(if live.contains(&s) { d.as_mut().map(|d| &mut d.run) } else { None }); }
                m.step(&mut self.dev, slots as u32, &mut by_slot)?;
            }
            let share = 1.0 / live.len() as f64;
            let c = Cost { cpu_s: (thread_cpu() - c0) * share, gpu_s: (m.gpu_s - g0) * share };
            for &s in &live { if let Some(d) = self.diar[s].as_mut() { d.cost.add(c); } }
        }
        for s in 0..slots {
            if !self.diar[s].as_ref().is_some_and(|d| d.run.done()) { continue; }
            let d = self.diar[s].take().unwrap();
            let r = d.run.result();
            let segs: Vec<Value> = nemotron::production_order(&r.segments).iter().map(|x| json!([x.start_s(), x.end_s(), format!("SPEAKER_{:02}", x.speaker)])).collect();
            if let Some(q) = self.reqs.get_mut(&d.req) { q.extra = json!({"segments": segs, "frames": r.frames, "chunks": r.chunks}); }
            self.part(d.req, d.cost, None);
        }
        Ok(())
    }

    fn unit_simple(&mut self, model: &str) -> Result<(), Error> {
        let Some(item) = self.take_next(model) else { return Ok(()) };
        let w2v_batch = self.batch(160, 4);
        let r293_batch = self.batch(100, 4);
        let gr_batch = self.batch(40, 4);
        let Some(l) = self.loaded.get_mut(model) else { return Ok(()) };
        let (c0, g0) = (thread_cpu(), l.gpu_s());
        let mut extra = None;
        let mut part = None;
        let req = item.req();
        match (l, item) {
            (Loaded::W2v(m, dict), Item::AlignAll { audio, segs, spans, .. }) => {
                let preps = align::prepare(&segs, dict, audio.len());
                let waves: Vec<(usize, Vec<f32>)> = preps.iter().enumerate().filter_map(|(i, p)| match p { align::Prep::Run { f1, f2, .. } => Some((i, align::wave(&audio, *f1, *f2))), _ => None }).collect();
                let refs: Vec<&[f32]> = waves.iter().map(|(_, w)| w.as_slice()).collect();
                let em = if refs.is_empty() { Vec::new() } else { m.emissions(&mut self.dev, &refs, w2v_batch)? };
                let vocab = m.weights.arch.vocab as usize;
                let mut ems: Vec<Option<align::Emission>> = vec![None; preps.len()];
                for ((i, _), e) in waves.iter().zip(em) { ems[*i] = Some(align::Emission { frames: e.len() / vocab, vocab, data: e }); }
                let word = |w: &align::Word| json!({"word": w.word, "start": w.start, "end": w.end, "score": w.score});
                extra = Some(match align::align(&segs, &spans, dict, &preps, &ems) {
                    Ok(a) => json!({"result": {
                        "segments": a.segments.iter().map(|s| json!({"text": s.text, "start": s.start, "end": s.end, "words": s.words.iter().map(word).collect::<Vec<_>>()})).collect::<Vec<_>>(),
                        "word_segments": a.word_segments.iter().map(word).collect::<Vec<_>>()}}),
                    // whisperx raised: the lab keeps the raw segments for the whole file
                    Err(e) => json!({"result": {"error": e.to_string()}}),
                });
            }
            (Loaded::Resnet(m), Item::Spans { first, audio, spans, .. }) => {
                let sl: Vec<&[f32]> = spans.iter().map(|&(a, b)| &audio[a..b]).collect();
                let r = m.embed(&mut self.dev, &sl, r293_batch)?;
                let q = self.reqs.get_mut(&req);
                if let Some(q) = q {
                    for (k, e) in r.iter().enumerate() {
                        let mut b = Vec::with_capacity(2048);
                        match e { Some(e) => { for v in e.norm.iter().chain(&e.raw) { b.extend_from_slice(&v.to_le_bytes()); } } None => { for _ in 0..512 { b.extend_from_slice(&f32::NAN.to_le_bytes()); } } }
                        q.bin[first + k] = b;
                    }
                    q.extra = json!({"spans": q.bin.len(), "dim": 256, "layout": "per span 256 L2-normalised then 256 raw f32 (NaN: no frame)"});
                }
            }
            (Loaded::Parakeet(m, vocab), Item::Window { index, window, audio, .. }) => {
                let x = &audio[window.0.min(audio.len())..window.1.min(audio.len())];
                let t = m.transcribe_many(&mut self.dev, &[x], 1, &[0], vocab.as_ref())?;
                let t = &t[0];
                let off = window.0 as f64 / 16000.0;
                let of = self.reqs.get(&req).map(|r| r.of).unwrap_or(0);
                part = Some(json!({"type": "part", "index": index, "of": of, "window": [window.0, window.1],
                    "tokens": t.tokens.iter().map(|k| k.id).collect::<Vec<_>>(),
                    "token_frames": t.tokens.iter().map(|k| [k.frame, k.dur]).collect::<Vec<_>>(),
                    "words": t.words.iter().map(|w| json!({"word": w.text, "start": w.start + off, "end": w.end + off})).collect::<Vec<_>>(),
                    "text": t.words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" ")}));
            }
            (Loaded::Granite(m), Item::Texts { texts, .. }) => {
                let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
                let v = m.embed(&mut self.dev, &refs, gr_batch)?;
                if let Some(q) = self.reqs.get_mut(&req) {
                    q.bin = v.iter().map(|e| f32_bytes(e)).collect();
                    q.extra = json!({"texts": v.len(), "dim": v.first().map(Vec::len).unwrap_or(0)});
                }
            }
            (Loaded::Vad(m), Item::VadBatch { audio, c0, .. }) => {
                let s = m.batch_scores(&mut self.dev, &audio, c0)?;
                let total = pyannote::Vad::total_chunks(audio.len());
                let acc = self.vad_acc.entry(req).or_default();
                acc.extend(s);
                if acc.len() as u64 == total * pyannote::FRAMES as u64 {
                    let acc = self.vad_acc.remove(&req).unwrap_or_default();
                    let w = pyannote::windows_of(audio.len(), &acc);
                    extra = Some(json!({"windows": w.iter().map(|(a, b)| json!([a, b])).collect::<Vec<_>>(), "chunks": total}));
                }
            }
            _ => return Err(Error::Input(format!("{model}: item of another model"))),
        }
        let l = self.loaded.get(model).unwrap();
        let cost = Cost { cpu_s: thread_cpu() - c0, gpu_s: l.gpu_s() - g0 };
        if let Some(e) = extra { if let Some(q) = self.reqs.get_mut(&req) { q.extra = e; } }
        if let Some(p) = part.as_mut() { p["cost"] = cost.json(); }
        self.part(req, cost, part);
        Ok(())
    }

    /// One unit of the generation on the device (a prefill chunk or a decode step); a new one starts
    /// from the queue when none runs. A paused job's run waits in place (it holds the cache).
    fn unit_lm(&mut self, model: &'static str) -> Result<(), Error> {
        // one generation at a time: another model's run finishes first
        if self.lm_run.is_some() && self.lm_model != model { return Ok(()); }
        if self.lm_run.is_none() {
            let Some(Item::Gen { req, input, max_new, sampling, stream }) = self.take_next(model) else { return Ok(()) };
            self.lm_sent = stream.then(|| (String::new(), 0));
            self.lm_model = model;
            let Some(Loaded::GraniteLm(m)) = self.loaded.get_mut(model) else { return Ok(()) };
            let c0 = thread_cpu();
            let ids = match &input { GenInput::Messages(ms) => m.render(ms), GenInput::Prompt(p) => Ok(p.clone()) }.and_then(|p| m.encode(&p));
            // prefix snapshots: half of what they hold plus the headroom measured now (host memory after
            // the reserve, and the roomiest device heap's budget left: GTT on an APU), so they settle at
            // half of the headroom without them
            let avail = mem_available_mb(&self.cfg.meminfo).unwrap_or(0).saturating_sub(self.cfg.reserve_mb);
            let heaps: u64 = self.dev.heap_budget().iter().map(|(b, u)| b.saturating_sub(*u)).max().unwrap_or(0) >> 20;
            m.set_snapshot_budget(&mut self.dev, (m.snapshot_bytes() + (avail.min(heaps) << 20)) / 2);
            match ids.and_then(|ids| m.start(&mut self.dev, ids, max_new, None, false)) {
                Ok(mut run) => { run.sampling = sampling; run.cost.cpu_s += thread_cpu() - c0; self.lm_run = Some((req, run)); }
                Err(Error::Input(e)) => { self.fail_req(req, Fail::Input(e)); return Ok(()); }
                Err(e) => return Err(e),
            }
        }
        let Some((req, run)) = self.lm_run.as_mut() else { return Ok(()) };
        if self.reqs.get(req).is_some_and(|r| self.paused.contains(&r.job)) { return Ok(()); }
        let Some(Loaded::GraniteLm(m)) = self.loaded.get_mut(model) else { return Ok(()) };
        match m.step(&mut self.dev, run) {
            Ok(()) => {}
            // the schema has no continuation from here: this request fails, the device is fine
            Err(Error::Input(e)) => { let req = *req; self.fail_req(req, Fail::Input(e)); return Ok(()); }
            Err(e) => return Err(e),
        }
        // streaming: one part per decode step (a prefill chunk adds no token and sends none)
        if let Some((sent, n)) = self.lm_sent.as_mut() && run.tokens.len() > *n {
            let delta = part_delta(sent, &m.stable_text(run));
            let p = json!({"type": "part", "text": delta, "tokens": &run.tokens[*n..], "channel": "text"});
            *n = run.tokens.len();
            // a run again after a slice overrun holds back the parts the client already has
            if let Some(r) = self.reqs.get_mut(req) { r.parts_seen += 1; if r.parts_seen > r.resume.parts { let _ = r.tx.send(Reply::Part(p, Vec::new())); } }
        }
        if !run.done { return Ok(()); }
        self.lm_sent = None;
        let (req, run) = self.lm_run.take().unwrap();
        let text = m.text(&run);
        let cost = Cost { cpu_s: run.cost.cpu_s, gpu_s: run.cost.gpu_s };
        let constrained = run.sampling.schema.is_some();
        if let Some(q) = self.reqs.get_mut(&req) { q.extra = serde_json::to_value(Generated { text, finish_reason: run.finish.name().into(), tokens: run.tokens, prompt_tokens: run.prompt.len(), cached_tokens: run.reused, constrained }).unwrap_or(Value::Null); }
        self.part(req, cost, None);
        Ok(())
    }

    /// One `speak` unit: a phrase gap (exact silence), or up to SLOTS sentences generated together,
    /// each sent as its part as soon as it and the ones before it are decoded. A cancel or pause of the
    /// job stops it at the next frame.
    fn unit_speak(&mut self) -> Result<(), Error> {
        let Some(Item::Speak { req, index0, chunks, seeds, voice, lang, format, skip }) = self.take_next(QWEN_TTS) else { return Ok(()) };
        let job = self.reqs.get(&req).map(|r| r.job.clone()).unwrap_or_default();
        let shared = self.shared.clone();
        let DeviceState { loaded, reqs, dev, .. } = self;
        let Some(Loaded::Speak(m)) = loaded.get_mut(QWEN_TTS) else { return Ok(()) };
        let sr = qwen_speak::SAMPLE_RATE;
        let send = |reqs: &mut HashMap<u64, Req>, index: usize, text: &str, w: &[f32], last: bool, cost: Cost| {
            let Some(r) = reqs.get_mut(&req) else { return };
            r.cost.add(cost);
            let p = json!({"type": "part", "index": index, "last": last, "text": text, "phonemes": "", "sample_rate": sr, "samples": w.len(), "format": format, "cost": cost.json()});
            let n = r.extra.get("samples").and_then(Value::as_u64).unwrap_or(0) + w.len() as u64;
            r.extra = json!({"parts": index + 1, "samples": n, "sample_rate": sr, "voice": voice});
            let _ = r.tx.send(Reply::Part(p, format.encode(w)));
        };
        // a cancel or pause of the job stops the batch at the next frame, not after its last sentence
        let halted = || { let g = shared.lock().unwrap(); g.halt.contains(&job) || g.paused.contains(&job) };
        let mut sent = 0;
        // samples of chunk `sent` handed over so far (it streams in parts)
        let mut partial = skip;
        match &chunks[0] {
            qwen_speak::Chunk::Gap(t) => { send(reqs, index0, "", &vec![0f32; (*t * sr as f32).round() as usize], true, Cost::default()); sent = 1; }
            qwen_speak::Chunk::Say(_) => {
                let texts: Vec<String> = chunks.iter().filter_map(|c| match c { qwen_speak::Chunk::Say(s) => Some(s.clone()), _ => None }).collect();
                let v = qwen_speak::voice(&voice)?;
                // each part is charged the CPU and GPU time since the previous one
                let (mut c0, mut g0) = (thread_cpu(), m.gpu_s());
                m.say(dev, &v, lang, &texts, &seeds, qwen_tts::TEMPERATURE, skip, halted, |i, w, last, g1| {
                    let c1 = thread_cpu();
                    send(reqs, index0 + i, &texts[i], &w, last, Cost { cpu_s: c1 - c0, gpu_s: g1 - g0 });
                    (c0, g0) = (c1, g1);
                    if last { sent = i + 1; partial = 0; } else { partial += w.len(); }
                    Ok(())
                })?;
            }
        }
        if sent < chunks.len() {
            // halted: a cancel drops the request when the control loop reads it; a pause puts the
            // sentences not yet sent back at the front, on their own seeds
            let cancelled = self.shared.lock().unwrap().halt.contains(&job);
            if !cancelled && self.reqs.contains_key(&req) {
                let it = Item::Speak { req, index0: index0 + sent, chunks: chunks[sent..].to_vec(), seeds: seeds[sent..].to_vec(), voice, lang, format, skip: partial };
                self.queues.entry(QWEN_TTS.to_string()).or_default().push_front(it);
            }
            return Ok(());
        }
        if let Some(r) = self.reqs.get_mut(&req) {
            r.left = r.left.saturating_sub(1);
            if r.left == 0 { self.complete(req); }
        }
        Ok(())
    }

    /// Idle eviction (time and pressure).
    fn housekeeping(&mut self) {
        let now = Instant::now();
        let psi = psi_max(&self.cfg.psi).0;
        let avail = mem_available_mb(&self.cfg.meminfo).unwrap_or(u64::MAX);
        let models: Vec<String> = self.loaded.keys().cloned().collect();
        if psi > self.cfg.psi_limit || avail < self.cfg.reserve_mb {
            // under pressure prefix snapshots go first (they are only a saving); the next pass measures
            // again before any model is evicted
            let mut freed = 0;
            for lm in LMS {
                if let Some(Loaded::GraniteLm(g)) = self.loaded.get_mut(lm) && g.snapshots() > 0 {
                    freed += g.snapshot_bytes() >> 20;
                    g.set_snapshot_budget(&mut self.dev, 0);
                }
            }
            if freed > 0 { eprintln!("spirivia-gpud: memory pressure: freed {freed} MiB of prefix snapshots"); return; }
        }
        let pressure = psi > self.cfg.psi_limit || avail < self.cfg.reserve_mb;
        for m in models {
            // under pressure only work that runs keeps a model: deferred batch work and paused work
            // load it again when they can run
            if if pressure { self.active(&m) } else { self.busy(&m) } { continue; }
            let idle = self.last_use.get(&m).map(|t| now.duration_since(*t)).unwrap_or_default();
            if idle >= Duration::from_secs(self.cfg.idle_s) || pressure { self.unload(&m); }
        }
    }
}

fn lang_name(reqs: &HashMap<u64, Req>, r: u64) -> String { reqs.get(&r).map(|x| x.model.clone()).unwrap_or_default() }

fn device_thread(cfg: ServeConfig, shared: Arc<Mutex<Shared>>, rx: Receiver<Msg>, conns: Arc<AtomicUsize>, last_conn: Arc<AtomicU64>, t0: Instant) -> i32 {
    let mut dev = match Device::open(DeviceOptions { validation: cfg.validation, cache_dir: cfg.cache_dir.clone() }) {
        Ok(d) => d,
        Err(e) => { eprintln!("spirivia-gpud: {e}"); shared.lock().unwrap().refused = Some(e.to_string()); return serve_refusal(&rx, &shared, &conns, &last_conn, t0, cfg.exit_s); }
    };
    // graft 3: the behaviour battery; a changed probe under an unchanged Backend refuses to serve
    {
        let mut sh = shared.lock().unwrap();
        sh.device = Some(device_json(&dev));
        sh.models = runnable(&cfg.models, dev.caps());
    }
    match probe::run(&mut dev) {
        Ok(rep) => {
            let gate = cfg.probe_dir.as_ref().map(|d| probe::gate(d, &rep));
            match gate {
                Some(Err(e)) => { eprintln!("spirivia-gpud: {e}"); shared.lock().unwrap().refused = Some(e.to_string()); return serve_refusal(&rx, &shared, &conns, &last_conn, t0, cfg.exit_s); }
                Some(Ok(g)) => { eprintln!("spirivia-gpud: probe {:?} ({})", g, rep.backend.stamp()); shared.lock().unwrap().probe = Some(rep.backend.stamp()); }
                None => { shared.lock().unwrap().probe = Some(rep.backend.stamp()); }
            }
        }
        Err(e) => { eprintln!("spirivia-gpud: probe: {e}"); shared.lock().unwrap().refused = Some(e.to_string()); return serve_refusal(&rx, &shared, &conns, &last_conn, t0, cfg.exit_s); }
    }
    let mut st = DeviceState { cfg, dev, shared, loaded: BTreeMap::new(), last_use: HashMap::new(), queues: BTreeMap::new(), reqs: HashMap::new(), paused: HashSet::new(), wrun: None, diar: Vec::new(), rr: 0, lost: false, vad_acc: HashMap::new(), lm_run: None, lm_sent: None, lm_model: GRANITE_LM, pending: Vec::new(), pressure: None, pressure_at: None, blocked: HashMap::new(), load_refused: false, packs: HashMap::new() };
    st.publish();
    let mut last_house = Instant::now();
    loop {
        // control first: cancel and pause act between units
        let mut got = false;
        loop {
            match rx.try_recv() {
                Ok(m) => { got = true; st.control(m); }
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => return 0,
            }
        }
        if st.lost { return lost(&mut st); }
        st.human_pressure();
        let admitted = st.admit_pending();
        if st.lost { return lost(&mut st); }
        let ran = match st.unit() {
            Ok(r) => r,
            Err(Error::DeviceLost) => return lost(&mut st),
            // A submission measured over the 50 ms ceiling: the run stopped at that slice (no larger
            // slice is ever submitted). On this shared APU the timestamps include time the queue was
            // preempted by other contexts and clock dips (verdict run: 3 of 26 lab jobs hit 56-60 ms on
            // slices calibrated at <= 4 ms), so it is the GPU's contention, not the request's input: the
            // requests are told busy and retry after a pause (the client retries by window).
            Err(Error::SliceBudget(m)) => {
                // They wait SLICE_RETRY_S and run again, held (busy only past their deadline).
                eprintln!("spirivia-gpud: slice over budget: {m}");
                st.requeue_all();
                true
            }
            Err(e) => {
                // a unit failed: every request with work in that unit's model is told; the device stays
                eprintln!("spirivia-gpud: {e}");
                let reqs: Vec<u64> = st.reqs.keys().copied().collect();
                for r in reqs { st.fail_req(r, Fail::Internal(e.to_string())); }
                true
            }
        };
        let ran = ran || admitted;
        st.beat_held();
        st.publish();
        if last_house.elapsed() >= Duration::from_secs(1) { st.housekeeping(); last_house = Instant::now(); }
        if !ran && !got {
            // idle: wait for a message, exit when nothing is loaded and nobody has connected for exit_s
            match rx.recv_timeout(Duration::from_millis(500)) {
                Ok(m) => st.control(m),
                Err(RecvTimeoutError::Timeout) => {
                    let since = t0.elapsed().as_secs().saturating_sub(last_conn.load(Ordering::Relaxed));
                    if st.loaded.is_empty() && st.reqs.is_empty() && st.pending.is_empty() && conns.load(Ordering::Relaxed) == 0 && since >= st.cfg.exit_s { return 0; }
                }
                Err(RecvTimeoutError::Disconnected) => return 0,
            }
        }
    }
}

/// The device was lost: every request gets DeviceLost, the process exits non-zero so systemd restarts it.
fn lost(st: &mut DeviceState) -> i32 {
    let reqs: Vec<u64> = st.reqs.keys().copied().chain(st.pending.iter().map(|p| p.req)).collect();
    for r in reqs { st.fail_req(r, Fail::DeviceLost); }
    eprintln!("spirivia-gpud: device lost, exiting for a restart");
    75
}

/// No usable device (or a refused behaviour battery): stay up and answer every work request
/// `unavailable` with the reason, at once, and exit 0 like the serving path once nobody has
/// connected for `exit_s`. Exiting non-zero here made systemd restart the worker every few seconds
/// on a machine without a GPU; exit 0 leaves the restart to the next connection.
fn serve_refusal(rx: &Receiver<Msg>, shared: &Arc<Mutex<Shared>>, conns: &AtomicUsize, last_conn: &AtomicU64, t0: Instant, exit_s: u64) -> i32 {
    let why = shared.lock().unwrap_or_else(|p| p.into_inner()).refused.clone().unwrap_or_default();
    loop {
        match rx.recv_timeout(Duration::from_millis(500)) {
            Ok(Msg::Work { tx, .. }) => { let _ = tx.send(Reply::Fail(Fail::Unavailable(format!("the worker cannot serve on this machine: {why}")))); }
            Ok(_) => {}
            Err(RecvTimeoutError::Timeout) => {
                let since = t0.elapsed().as_secs().saturating_sub(last_conn.load(Ordering::Relaxed));
                if conns.load(Ordering::Relaxed) == 0 && since >= exit_s { return 0; }
            }
            Err(RecvTimeoutError::Disconnected) => return 0,
        }
    }
}

// -------------------------------------------------------------------------------------- connections

static REQ: AtomicU64 = AtomicU64::new(1);

/// How often a connection waiting on its reply checks that the client is still there. Below one
/// decode step (about 30 ms for granite here), so a dropped generation stops within a unit or two.
/// The text of the next streamed part: what `text` (the run's stable text now) adds to `sent`,
/// which grows by it. Decode is concatenative for this tokenizer; should a later token ever rewrite
/// settled text, the part says nothing ("", its tokens still go out) until the text extends what was
/// sent again, so parts never contradict each other. `stable_text` equals the final text once the
/// run is done, which extends `sent` for any tokenizer that settles, so the parts concatenate to
/// `done.text` (tests/gpud_generate.rs checks it on device; `part_delta_*` below without one).
fn part_delta(sent: &mut String, text: &str) -> String {
    let d = text.strip_prefix(sent.as_str()).map(str::to_string).unwrap_or_default();
    sent.push_str(&d);
    d
}

const HANGUP_POLL: Duration = Duration::from_millis(20);

fn handle(mut s: LocalStream, tx: Sender<Msg>, shared: Arc<Mutex<Shared>>) -> std::io::Result<()> {
    let (hello, _) = read_frame(&mut s)?;
    if hello["op"] != "hello" || hello["version"].as_u64() != Some(PROTOCOL) {
        write_frame(&mut s, &json!({"type": "error", "kind": "input", "message": format!("protocol version {PROTOCOL} required")}), &[])?;
        return Ok(());
    }
    // a client that lists `waiting` hears why its request is held; another waits in silence, as before
    let waiting = hello["frames"].as_array().is_some_and(|a| a.iter().any(|f| f == "waiting"));
    let models = shared.lock().unwrap().models.clone();
    write_frame(&mut s, &json!({"type": "hello", "version": PROTOCOL, "pid": std::process::id(), "capabilities": capabilities(&models)}), &[])?;
    loop {
        let (j, bin) = match read_frame(&mut s) { Ok(x) => x, Err(_) => return Ok(()) };
        let c0 = thread_cpu();
        let op = j["op"].as_str().unwrap_or("").to_string();
        let job = j["job"].as_str().unwrap_or("").to_string();
        match op.as_str() {
            "status" => {
                let sh = shared.lock().unwrap();
                write_frame(&mut s, &json!({"type": "status", "resident_mb": sh.resident_mb, "loaded": sh.loaded, "queued": sh.queued,
                    "paused": sh.paused.iter().collect::<Vec<_>>(), "attributed": sh.attributed.json(), "served": sh.served, "pid": std::process::id(),
                    "probe": sh.probe, "refused": sh.refused, "waiting": sh.waiting, "waiting_reason": sh.busy.clone().or(sh.waiting_reason.clone())}), &[])?;
            }
            "identity" => {
                // what decides every model's bits before any program is built: the runtime (crate
                // version, git rev, blake3 of the crate's sources, so of every kernel), the device
                // and driver as the behaviour battery saw them (its Backend includes the pipeline
                // binaries, the GPU ISA), and each model's one plan. The lab keys stages by this;
                // the full per-request Backend is recorded beside the result.
                let sh = shared.lock().unwrap();
                write_frame(&mut s, &json!({"type": "identity", "runtime": format!("spirivia-vk/{}+{}", env!("CARGO_PKG_VERSION"), crate::backend::GIT_REV),
                    "src_hash": crate::backend::SRC_HASH, "probe": sh.probe, "refused": sh.refused, "plans": plans(),
                    "device": sh.device, "models": sh.models}), &[])?;
            }
            "cancel" | "pause" | "resume" => {
                if job.is_empty() { write_frame(&mut s, &Fail::Input(format!("{op}: job")).json(), &[])?; continue; }
                // a cancel is visible to a running unit at once (the device thread reads it between units)
                if op == "cancel" { shared.lock().unwrap().halt.insert(job.clone()); }
                if op == "pause" { shared.lock().unwrap().paused.insert(job.clone()); }
                let m = match op.as_str() { "cancel" => Msg::Cancel { job }, "pause" => Msg::Pause { job }, _ => Msg::Resume { job } };
                let _ = tx.send(m);
                write_frame(&mut s, &json!({"type": "ok"}), &[])?;
            }
            _ => {
                let parsed = Meta::from_request(&j).and_then(|m| parse_work(&j, &bin).map(|w| (m, w)));
                let (meta, work) = match parsed { Ok(x) => x, Err(e) => { write_frame(&mut s, &Fail::Input(e).json(), &[])?; continue; } };
                drop(bin);
                let req = REQ.fetch_add(1, Ordering::Relaxed);
                let (rtx, rrx) = channel();
                let conn_cpu = thread_cpu() - c0;
                let (since, deadline_s) = (Instant::now(), meta.deadline_s);
                if tx.send(Msg::Work { req, job, meta, work, tx: rtx, conn_cpu }).is_err() { write_frame(&mut s, &Fail::DeviceLost.json(), &[])?; return Ok(()); }
                // the beats this connection sends while the device thread is busy in one long step
                let mut wait = Wait::default();
                loop {
                    // the client may go away while nothing is written to it (a generation without
                    // parts, work queued behind another): look for the hangup between replies, so
                    // the run is dropped within a poll period instead of when its `done` fails to write
                    let r = match rrx.recv_timeout(HANGUP_POLL) {
                        Ok(r) => r,
                        Err(RecvTimeoutError::Timeout) => {
                            if s.peer_closed() { let _ = tx.send(Msg::Gone { req }); return Ok(()); }
                            let busy = shared.lock().unwrap().busy.clone();
                            match wait_step(&mut wait, busy.map(|b| (b, None)), since, deadline_s, Instant::now()) {
                                WaitAct::Beat(w) if waiting => if write_frame(&mut s, &w, &[]).is_err() { let _ = tx.send(Msg::Gone { req }); return Ok(()); },
                                WaitAct::Busy(f) => { let _ = tx.send(Msg::Gone { req }); write_frame(&mut s, &f.json(), &[])?; break; }
                                _ => {}
                            }
                            continue;
                        }
                        Err(RecvTimeoutError::Disconnected) => { let _ = write_frame(&mut s, &Fail::DeviceLost.json(), &[]); return Ok(()); }
                    };
                    let ok = match r {
                        Reply::Part(p, b) => write_frame(&mut s, &p, &b).map(|_| false),
                        Reply::Waiting(w) if waiting => write_frame(&mut s, &w, &[]).map(|_| false),
                        Reply::Waiting(_) => Ok(false),
                        Reply::Done(d, b) => write_frame(&mut s, &d, &b).map(|_| true),
                        Reply::Fail(f) => write_frame(&mut s, &f.json(), &[]).map(|_| true),
                    };
                    match ok {
                        Ok(true) => break,
                        Ok(false) => {}
                        // the client went away: what is left of its request is dropped
                        Err(_) => { let _ = tx.send(Msg::Gone { req }); return Ok(()); }
                    }
                }
            }
        }
    }
}

/// The models this worker can run: their weights are configured and the device has what their
/// kernels need. Clients choose their engine from it (the lab's describe stage runs granite-4.2-3b
/// here whenever it is listed).
pub fn runnable(m: &ModelPaths, caps: &crate::caps::Caps) -> Vec<String> {
    [WHISPER, PARAKEET, W2V, W2V_EN, RESNET, NEMOTRON, GRANITE, VAD, GRANITE_LM, QWEN_TTS, QWEN_LM]
        .into_iter()
        .filter(|model| source(model, m).is_ok())
        .filter(|model| !LMS.contains(model) || granite_lm::runs_on(caps))
        .map(str::to_string)
        .collect()
}

/// The hello's `capabilities`: what a guest may ask of this worker without a protocol bump.
fn capabilities(models: &[String]) -> Value {
    json!({"ops": OPS, "models": models, "classes": ["interactive", "batch"], "fields": FIELDS, "frames": FRAMES})
}

/// The opened device as clients see it: `class` is `cpu` for a CPU Vulkan device, else `gpu`.
fn device_json(dev: &Device) -> Value {
    let class = if dev.caps().vendor == crate::caps::Vendor::Cpu { "cpu" } else { "gpu" };
    json!({"name": dev.facts().name, "class": class})
}

/// Each model's one plan (precision, decoder kernel): part of the identity.
pub fn plans() -> Value {
    json!({WHISPER: format!("f16 dec={}", whisper::DEFAULT_DEC.name()), PARAKEET: parakeet::Precision::F32FmaTree.name(), W2V: w2v::Precision::F32Split.name(), W2V_EN: w2v::Precision::F32Split.name(),
        RESNET: "resnet293-f16", NEMOTRON: nemotron::Precision::F32Fma.name(), GRANITE: granite::Precision::F32.name(), VAD: pyannote::PRECISION, GRANITE_LM: granite_lm::PRECISION, QWEN_LM: lm_arch(QWEN_LM).precision, QWEN_TTS: qwen_tts::SERVE_QUANT.precision()})
}

/// Serve until idle exit; the process exit code (0 idle, 75 device lost, 3 refused).
///
/// The one launch rule: the socket systemd passed (LISTEN_FDS), else bound here at `cfg.socket`
/// (whoever started this process, jobsd or a person, found nobody answering there). A second worker
/// on the same socket is refused before it touches the device.
pub fn serve(mut cfg: ServeConfig) -> Result<i32, Error> {
    let self_cg = std::fs::read_to_string("/proc/self/cgroup").unwrap_or_default();
    cfg.psi = resolve_psi(&cfg.psi, Path::new("/sys/fs/cgroup"), &self_cg, unsafe { libc::getuid() });
    cfg.cgroup = own_cgroup(Path::new("/sys/fs/cgroup"), &self_cg);
    let names: Vec<String> = cfg.psi.iter().map(|p| format!("{} ({})", p.display(), psi_label(p))).collect();
    eprintln!("spirivia-gpud: memory pressure from {}", names.join(", "));
    let listener = LocalListener::activated_or_bind(&cfg.socket)?;
    let shared = Arc::new(Mutex::new(Shared::default()));
    let (tx, rx) = channel();
    let conns = Arc::new(AtomicUsize::new(0));
    let t0 = Instant::now();
    let last_conn = Arc::new(AtomicU64::new(0));
    {
        let (shared, conns, last_conn) = (shared.clone(), conns.clone(), last_conn.clone());
        std::thread::Builder::new().name("accept".into()).spawn(move || {
            for s in listener.incoming() {
                let Ok(s) = s else { continue };
                let (tx, shared, conns2, last) = (tx.clone(), shared.clone(), conns.clone(), last_conn.clone());
                conns2.fetch_add(1, Ordering::Relaxed);
                last.store(t0.elapsed().as_secs(), Ordering::Relaxed);
                let _ = std::thread::Builder::new().name("conn".into()).spawn(move || {
                    let _ = handle(s, tx, shared);
                    conns2.fetch_sub(1, Ordering::Relaxed);
                    last.store(t0.elapsed().as_secs(), Ordering::Relaxed);
                });
            }
        })?;
    }
    let code = device_thread(cfg, shared, rx, conns, last_conn, t0);
    Ok(code)
}

/// How an interactive Whisper window gets a decoder slot when batch windows hold them all.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotPolicy {
    /// At the next slot a batch window frees.
    Wait,
    /// Batch windows never take the last free slot, so one is always there.
    Reserve,
    /// The batch window with the least decoding done leaves (it decodes again later, to the same bits).
    Preempt,
}

impl SlotPolicy {
    pub fn parse(s: &str) -> Option<SlotPolicy> {
        match s { "wait" => Some(SlotPolicy::Wait), "reserve" => Some(SlotPolicy::Reserve), "preempt" => Some(SlotPolicy::Preempt), _ => None }
    }
}

/// The model to serve next: the first from `rr` (round robin) with interactive work, else the first
/// with any work. `work[i]` is model i's (any work, interactive work). Returns (model, interactive).
fn pick_model(rr: usize, work: &[(bool, bool)]) -> Option<(usize, bool)> {
    let n = work.len();
    let order = || (0..n).map(|k| (rr + k) % n);
    order().find(|&i| work[i].1).map(|i| (i, true)).or_else(|| order().find(|&i| work[i].0).map(|i| (i, false)))
}

/// Position in a queue of the next runnable item (its job not paused), interactive first.
fn next_pos(q: &VecDeque<Item>, reqs: &HashMap<u64, Req>, paused: &HashSet<String>, hold_batch: bool) -> Option<usize> {
    first_pos(q.iter().map(|i| match reqs.get(&i.req()) {
        Some(r) => (may_start(r, paused, hold_batch), r.meta.class == Class::Interactive),
        None => (false, false),
    }))
}

/// A request's queued work may start: its job is not paused, and it is not batch work while
/// `hold_batch` (the human's memory pressure).
fn may_start(r: &Req, paused: &HashSet<String>, hold_batch: bool) -> bool {
    !paused.contains(&r.job) && !(hold_batch && r.meta.class == Class::Batch)
}

/// The first item that can run, interactive first: items are (runnable, interactive).
fn first_pos(items: impl Iterator<Item = (bool, bool)>) -> Option<usize> {
    let mut first = None;
    for (k, (ok, int)) in items.enumerate() {
        if !ok { continue; }
        if int { return Some(k); }
        first.get_or_insert(k);
    }
    first
}

/// What Whisper admission sees in one unit.
#[derive(Clone, Copy, Debug)]
struct Admit {
    policy: SlotPolicy,
    /// free decoder slots
    free: usize,
    /// interactive windows decoding now
    live_interactive: usize,
    /// a runnable interactive window is queued (whatever its options)
    interactive_waiting: bool,
    /// queue position of the first runnable interactive window the stream can take, and of the first batch one
    next_interactive: Option<usize>,
    next_batch: Option<usize>,
    /// the interactive window's encoder program is built for a free slot (always true for a non-clip)
    free_ready: bool,
    /// it is built for a slot a batch window holds
    busy_ready: bool,
}

/// The queue position to admit, and whether a batch window must give its slot up first (with
/// `Preempt`, also when only a batch window's slot has the interactive clip's encoder built). Batch
/// windows wait while interactive work waits or decodes: no batch encode runs ahead of an interactive
/// window's steps, and a stream that must change options for it drains.
fn admit_pick(a: Admit) -> Option<(usize, bool)> {
    if let Some(i) = a.next_interactive {
        let preempt = a.policy == SlotPolicy::Preempt && a.live_interactive < whisper::MAX_WINDOWS;
        // a program built in a batch window's slot beats building one in a free slot (a first build
        // calibrates, about 0.6 to 1 s for a clip)
        if a.free > 0 && (a.free_ready || !a.busy_ready || !preempt) { return Some((i, false)); }
        return (a.policy == SlotPolicy::Preempt && a.live_interactive < whisper::MAX_WINDOWS).then_some((i, true));
    }
    if a.interactive_waiting || a.live_interactive > 0 { return None; }
    let keep = if a.policy == SlotPolicy::Reserve { 1 } else { 0 };
    a.next_batch.filter(|_| a.free > keep).map(|i| (i, false))
}

/// An LM waits (shows no work) while the other LM owns the single run: otherwise an interactive
/// waiter is picked every pass, its unit does nothing, and the owner's run never steps again.
fn lm_waits(model: &str, run_live: bool, owner: &str) -> bool { LMS.contains(&model) && run_live && owner != model }

#[cfg(test)]
mod interactive_first {
    use super::{lm_waits, GRANITE_LM, QWEN_LM, WHISPER};
    use super::{admit_pick, first_pos, pick_model, Admit, ServeConfig, SlotPolicy};
    use crate::models::whisper::MAX_WINDOWS;

    #[test]
    fn interactive_model_first() {
        // (any, interactive) per model
        let w = [(true, false), (false, false), (true, true), (true, false)];
        assert_eq!(pick_model(0, &w), Some((2, true)));
        // interactive wins even when the round robin is past it
        assert_eq!(pick_model(3, &w), Some((2, true)));
        // batch only: round robin from rr
        let b = [(true, false), (false, false), (true, false), (true, false)];
        assert_eq!(pick_model(0, &b), Some((0, false)));
        assert_eq!(pick_model(1, &b), Some((2, false)));
        assert_eq!(pick_model(3, &b), Some((3, false)));
        // two models with interactive work: the round robin decides between them
        let two = [(true, true), (true, false), (true, true)];
        assert_eq!(pick_model(1, &two), Some((2, true)));
        assert_eq!(pick_model(0, &two), Some((0, true)));
        assert_eq!(pick_model(0, &[(false, false); 3]), None);
    }

    #[test]
    fn waiting_lm_does_not_starve_owner() {
        // granite owns a batch run, an interactive qwen request waits: qwen shows no work, so granite is picked
        assert!(lm_waits(QWEN_LM, true, GRANITE_LM));
        assert!(!lm_waits(GRANITE_LM, true, GRANITE_LM));
        assert!(!lm_waits(QWEN_LM, false, GRANITE_LM));
        assert!(!lm_waits(WHISPER, true, GRANITE_LM));
        // work as work_of reports it: [granite (batch run), qwen (interactive, masked)]
        let w = [(true, false), (!lm_waits(QWEN_LM, true, GRANITE_LM), false)];
        assert_eq!(pick_model(1, &w), Some((0, false)));
    }

    #[test]
    fn interactive_item_first() {
        // (runnable, interactive)
        assert_eq!(first_pos([(true, false), (true, false), (true, true)].into_iter()), Some(2));
        assert_eq!(first_pos([(true, false), (false, true), (true, false)].into_iter()), Some(0), "a paused interactive item does not run");
        assert_eq!(first_pos([(false, false), (true, false)].into_iter()), Some(1));
        assert_eq!(first_pos([(false, true)].into_iter()), None);
        assert_eq!(first_pos(std::iter::empty()), None);
    }

    fn adm(policy: SlotPolicy, free: usize) -> Admit {
        Admit { policy, free, live_interactive: 0, interactive_waiting: false, next_interactive: None, next_batch: Some(0), free_ready: true, busy_ready: false }
    }

    #[test]
    fn whisper_admission() {
        use SlotPolicy::*;
        for p in [Wait, Reserve, Preempt] {
            // interactive goes ahead of batch windows queued before it
            let a = Admit { next_interactive: Some(5), interactive_waiting: true, ..adm(p, 2) };
            assert_eq!(admit_pick(a), Some((5, false)), "{p:?}");
            // while an interactive window decodes, batch windows wait
            assert_eq!(admit_pick(Admit { live_interactive: 1, ..adm(p, 3) }), None, "{p:?}");
            // an interactive window the stream cannot take yet (other options) holds batch back: the stream drains
            assert_eq!(admit_pick(Admit { interactive_waiting: true, ..adm(p, 3) }), None, "{p:?}");
        }
        // a full decoder: wait for a slot, or preempt a batch window
        let full = Admit { next_interactive: Some(3), interactive_waiting: true, ..adm(Wait, 0) };
        assert_eq!(admit_pick(full), None);
        assert_eq!(admit_pick(Admit { policy: Reserve, ..full }), None);
        assert_eq!(admit_pick(Admit { policy: Preempt, ..full }), Some((3, true)));
        // nothing to preempt when every slot is interactive
        assert_eq!(admit_pick(Admit { policy: Preempt, live_interactive: MAX_WINDOWS, ..full }), None);
        // a clip whose encoder is built only in a batch window's slot: preempt takes that slot
        let cold = Admit { next_interactive: Some(2), interactive_waiting: true, free_ready: false, busy_ready: true, ..adm(Preempt, 1) };
        assert_eq!(admit_pick(cold), Some((2, true)));
        assert_eq!(admit_pick(Admit { free_ready: true, ..cold }), Some((2, false)));
        assert_eq!(admit_pick(Admit { busy_ready: false, ..cold }), Some((2, false)), "built nowhere: a free slot");
        assert_eq!(admit_pick(Admit { policy: Wait, ..cold }), Some((2, false)));
        // reserve: batch never takes the last slot
        assert_eq!(admit_pick(adm(Reserve, 1)), None);
        assert_eq!(admit_pick(adm(Reserve, 2)), Some((0, false)));
        assert_eq!(admit_pick(adm(Wait, 1)), Some((0, false)));
        assert_eq!(admit_pick(adm(Preempt, 1)), Some((0, false)));
        assert_eq!(admit_pick(adm(Wait, 0)), None);
        assert_eq!(admit_pick(Admit { next_batch: None, ..adm(Wait, 4) }), None);
    }

    #[test]
    fn slot_policy_config() {
        assert_eq!(ServeConfig::default().interactive_slot, SlotPolicy::Preempt);
        let c = ServeConfig::from_json(&serde_json::json!({"interactive_slot": "reserve"})).unwrap();
        assert_eq!(c.interactive_slot, SlotPolicy::Reserve);
        assert!(ServeConfig::from_json(&serde_json::json!({"interactive_slot": "first"})).is_err());
        assert!(ServeConfig::default().interactive_alone);
        assert!(!ServeConfig::from_json(&serde_json::json!({"interactive_alone": false})).unwrap().interactive_alone);
    }
}

#[cfg(test)]
mod memory_gate {
    use super::*;

    /// The gate is unchanged where waiting can help; only a model larger than the whole machine
    /// (past the reserve) is refused outright instead of answered busy forever.
    #[test]
    fn waits_while_short_refuses_what_never_fits() {
        // MiB: need, available, total, reserve, PSI, limit
        assert_eq!(headroom(1500, 20000, 63000, 1024, 3.0, 10.0), Headroom::Fits);
        assert_eq!(headroom(1500, 20000, 63000, 1024, 23.2, 10.0), Headroom::Wait, "PSI over the limit waits");
        assert_eq!(headroom(1500, 2000, 63000, 1024, 0.0, 10.0), Headroom::Wait, "short of headroom waits");
        assert_eq!(headroom(1500, 2524, 63000, 1024, 10.0, 10.0), Headroom::Fits, "at the bounds");
        assert_eq!(headroom(63000, 63000, 63000, 1024, 0.0, 10.0), Headroom::Never);
        assert_eq!(headroom(1500, u64::MAX, u64::MAX, 1024, 0.0, 10.0), Headroom::Fits, "no meminfo: no refusal");
    }

    const UM: &str = "user.slice/user-1000.slice/user@1000.service";
    const SELF_CG: &str = "0::/user.slice/user-1000.slice/user@1000.service/spirivia.slice/spirivia-gpud.service\n";

    fn pressure(root: &Path, slice: &str, avg10: f64) {
        let d = root.join(UM).join(slice);
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("memory.pressure"), format!("some avg10={avg10:.2} avg60=0.00 avg300=0.00 total=1\nfull avg10=0.00 avg60=0.00 avg300=0.00 total=0\n")).unwrap();
    }

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("gpud-psi-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    /// The gate yields to the human's slices, not to neighbours throttling against their own caps.
    #[test]
    fn agents_pressure_does_not_block_app_pressure_does() {
        let root = tmp("human");
        pressure(&root, "agents.slice", 22.0);
        pressure(&root, "app.slice", 0.0);
        pressure(&root, "session.slice", 0.0);
        let files = resolve_psi(&[], &root, SELF_CG, 1000);
        assert_eq!(files, vec![root.join(UM).join("app.slice/memory.pressure"), root.join(UM).join("session.slice/memory.pressure")]);
        let (psi, _) = psi_max(&files);
        assert_eq!(headroom(1500, 20000, 63000, 1024, psi, 10.0), Headroom::Fits, "agents.slice at 22 does not block");
        pressure(&root, "app.slice", 23.2);
        let (psi, src) = psi_max(&files);
        assert_eq!(headroom(1500, 20000, 63000, 1024, psi, 10.0), Headroom::Wait, "app.slice at 23.2 blocks");
        assert_eq!(psi_reason(psi, src), "memory PSI 23.2 in your apps");
        // uid fallback when gpud runs outside the user manager
        assert_eq!(resolve_psi(&[], &root, "0::/system.slice/x.service\n", 1000), files);
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// gpud's own unit counts (its loads stalling there is pressure it causes), the system file
    /// does not while any cgroup file reads, and a cap on the unit or its slice bounds a load.
    #[test]
    fn own_cgroup_pressure_and_cap() {
        let root = tmp("own");
        let own = root.join(UM).join("spirivia.slice/spirivia-gpud.service");
        std::fs::create_dir_all(&own).unwrap();
        std::fs::write(own.join("memory.pressure"), "some avg10=31.00 avg60=0.00 avg300=0.00 total=1\n").unwrap();
        let cg = format!("0::/{UM}/spirivia.slice/spirivia-gpud.service\n");
        // no human slices: gpud's own cgroup, never the system file
        let files = resolve_psi(&[], &root, &cg, 1000);
        assert_eq!(files, vec![own.join("memory.pressure")]);
        let (psi, src) = psi_max(&files);
        assert_eq!(headroom(1500, 20000, 63000, 1024, psi, 10.0), Headroom::Wait, "its own unit stalling waits");
        assert_eq!(psi_reason(psi, src), "memory PSI 31.0 in gpud's own spirivia-gpud.service");
        pressure(&root, "app.slice", 0.0);
        assert_eq!(resolve_psi(&[], &root, &cg, 1000).len(), 2, "human slices and its own");
        // started from a terminal inside app.slice: already counted, not listed twice
        let in_app = format!("0::/{UM}/app.slice/foot.scope\n");
        std::fs::create_dir_all(root.join(UM).join("app.slice/foot.scope")).unwrap();
        std::fs::write(root.join(UM).join("app.slice/foot.scope/memory.pressure"), "some avg10=0.00\n").unwrap();
        assert_eq!(resolve_psi(&[], &root, &in_app, 1000), vec![root.join(UM).join("app.slice/memory.pressure")]);
        // caps: no limit files, then the slice's memory.high binds the unit under it
        assert_eq!(cgroup_room_mb(&own, &root), None);
        let slice = own.parent().unwrap();
        std::fs::write(slice.join("memory.max"), "max\n").unwrap();
        std::fs::write(slice.join("memory.high"), format!("{}\n", 8u64 << 30)).unwrap();
        std::fs::write(slice.join("memory.current"), format!("{}\n", 7u64 << 30)).unwrap();
        std::fs::write(own.join("memory.max"), format!("{}\n", 16u64 << 30)).unwrap();
        std::fs::write(own.join("memory.current"), format!("{}\n", 1u64 << 30)).unwrap();
        let cap = cgroup_room_mb(&own, &root);
        assert_eq!(cap, Some((1024, 8192)), "tightest room: the slice's high");
        assert_eq!(admit(1500, 20000, 63000, 1024, 0.0, 10.0, cap), Headroom::Wait, "past its own cap waits");
        assert_eq!(admit(900, 20000, 63000, 1024, 0.0, 10.0, cap), Headroom::Fits);
        assert_eq!(admit(9000, 20000, 63000, 1024, 0.0, 10.0, cap), Headroom::Never, "larger than the cap never fits");
        // a pack's written blob sits in the slice as inactive file cache: reclaimable, so room
        std::fs::write(slice.join("memory.current"), format!("{}\n", 8u64 << 30)).unwrap();
        std::fs::write(slice.join("memory.stat"), format!("anon 1\nfile {}\ninactive_file {}\n", 7u64 << 30, 7u64 << 30)).unwrap();
        assert_eq!(cgroup_room_mb(&own, &root), Some((7168, 8192)), "inactive file cache is room");
        assert_eq!(admit(1500, 2000, 63000, 1024, 0.0, 10.0, None), Headroom::Wait, "MemAvailable short still waits");
        assert_eq!(admit(1500, 20000, 63000, 1024, 0.0, 10.0, None), Headroom::Fits);
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn missing_slice_files_fall_back_to_the_system() {
        let root = tmp("missing");
        std::fs::create_dir_all(&root).unwrap();
        assert_eq!(resolve_psi(&[], &root, SELF_CG, 1000), vec![PathBuf::from(SYSTEM_PSI)]);
        assert_eq!(resolve_psi(&[root.join("nope")], &root, SELF_CG, 1000), vec![PathBuf::from(SYSTEM_PSI)]);
        pressure(&root, "session.slice", 4.0);
        assert_eq!(resolve_psi(&[], &root, SELF_CG, 1000), vec![root.join(UM).join("session.slice/memory.pressure")], "one present: only it");
        assert_eq!(psi_reason(0.0, Some(Path::new(SYSTEM_PSI))), "memory PSI 0.0 in the whole system");
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// `cargo test -- --ignored live_psi --nocapture`: what this machine resolves, and its values.
    #[test]
    #[ignore]
    fn live_psi() {
        let cg = std::fs::read_to_string("/proc/self/cgroup").unwrap_or_default();
        for p in resolve_psi(&[], Path::new("/sys/fs/cgroup"), &cg, unsafe { libc::getuid() }).iter().chain([PathBuf::from(SYSTEM_PSI)].iter()) {
            println!("{} ({}): some avg10 {:?}", p.display(), psi_label(p), psi_some_avg10(p));
        }
    }

    #[test]
    fn psi_is_a_path_or_a_list() {
        assert!(ServeConfig::from_json(&json!({})).unwrap().psi.is_empty());
        assert_eq!(ServeConfig::from_json(&json!({"psi": "/proc/pressure/memory"})).unwrap().psi, vec![PathBuf::from(SYSTEM_PSI)]);
        assert_eq!(ServeConfig::from_json(&json!({"psi": ["/a/memory.pressure", "/b/memory.pressure"]})).unwrap().psi,
            vec![PathBuf::from("/a/memory.pressure"), PathBuf::from("/b/memory.pressure")]);
        assert!(ServeConfig::from_json(&json!({"psi": 3})).is_err());
        assert!(ServeConfig::from_json(&json!({"psi": [3]})).is_err());
    }
}

#[cfg(test)]
mod generate_request {
    use super::*;
    fn parse(v: Value) -> Result<Work, String> { parse_work(&v, &[]) }

    #[test]
    fn messages_or_prompt_with_decode_options() {
        let w = parse(json!({"op": "generate", "model": GRANITE_LM, "prompt": "Notes:", "max_tokens": 900, "temperature": 0.7, "top_p": 0.9, "top_k": 40, "seed": 7, "stop": ["\n\n"]})).unwrap();
        let Work::Generate { input: GenInput::Prompt(p), max_new, sampling, .. } = w else { panic!("not a prompt request") };
        assert_eq!((p.as_str(), max_new, sampling.top_k, sampling.seed, sampling.stop.len()), ("Notes:", 900, 40, 7, 1));
        assert!((sampling.temperature - 0.7).abs() < 1e-6 && (sampling.top_p - 0.9).abs() < 1e-6);
        let w = parse(json!({"op": "generate", "model": GRANITE_LM, "messages": [{"role": "user", "content": "hi"}], "stop": "END"})).unwrap();
        let Work::Generate { input: GenInput::Messages(m), max_new, sampling, .. } = w else { panic!("not a chat request") };
        assert_eq!((m.len(), max_new, sampling.temperature, sampling.stop), (1, 256, 0.0, vec!["END".to_string()]));
    }

    #[test]
    fn transcribe_prompt_and_encode_fields() {
        let base = json!({"op": "transcribe", "windows": [[0, 16000]]});
        let with = |k: &str, v: Value| { let mut j = base.clone(); j[k] = v; parse(j) };
        match parse(base.clone()).unwrap() { Work::Transcribe { prompt, decode, clip, .. } => { assert_eq!((prompt, clip), (None, false)); assert_eq!(decode, whisper::Decode::whisperx_default()); } _ => panic!() }
        match with("prompt", json!("Spirivia, gpud")).unwrap() { Work::Transcribe { prompt, decode, .. } => { assert_eq!(prompt.as_deref(), Some("Spirivia, gpud")); assert!(decode.prompt.is_empty(), "tokenized on the device thread"); } _ => panic!() }
        assert!(with("prompt", json!(7)).is_err(), "a prompt is a string");
        assert!(with("prompt", json!("x".repeat(PROMPT_MAX_BYTES + 1))).is_err(), "bounded");
        let mut pk = base.clone(); pk["model"] = json!(PARAKEET); pk["prompt"] = json!("x");
        assert!(parse(pk).is_err(), "parakeet takes no prompt");
        assert!(matches!(with("encode", json!("clip")).unwrap(), Work::Transcribe { clip: true, .. }));
    }

    #[test]
    fn warm_names_a_known_model() {
        assert!(matches!(parse(json!({"op": "warm", "model": WHISPER})).unwrap(), Work::Warm { model } if model == WHISPER));
        assert!(parse(json!({"op": "warm"})).is_err(), "model is required");
        assert!(parse(json!({"op": "warm", "model": "whisper-tiny"})).is_err(), "unknown model");
        assert!(parse_work(&json!({"op": "warm", "model": VAD}), &[0, 0, 0, 0]).is_err(), "no audio");
    }

    #[test]
    fn hello_capabilities_parse_as_the_client_reads_them() {
        let c: spirivia_infer_client::Capabilities = serde_json::from_value(capabilities(&[WHISPER.to_string()])).unwrap();
        assert_eq!((c.models, c.classes), (vec![WHISPER.to_string()], vec!["interactive".to_string(), "batch".to_string()]));
        for f in ["class", "deadline_s", "guest", "prompt"] { assert!(c.fields.iter().any(|x| x == f), "{f}"); }
        assert!(c.ops.iter().any(|o| o == "warm"));
        // every op the parser takes is listed
        for op in ["transcribe", "align", "diarize", "embed_speakers", "embed_text", "vad", "generate", "speak", "warm"] { assert!(OPS.contains(&op), "{op}"); }
    }

    #[test]
    fn malformed_requests_are_input_errors() {
        let base = json!({"op": "generate", "model": GRANITE_LM, "prompt": "x"});
        let with = |k: &str, v: Value| { let mut j = base.clone(); j[k] = v; parse(j) };
        assert!(parse(json!({"op": "generate", "prompt": "x"})).is_err(), "model is required");
        assert!(with("model", json!("other")).is_err());
        assert!(matches!(with("model", json!(QWEN_LM)), Ok(Work::Generate { model: QWEN_LM, .. })), "the Qwen model is a generate model");
        assert!(with("messages", json!([{"role": "user", "content": "x"}])).is_err(), "both messages and prompt");
        assert!(parse(json!({"op": "generate", "model": GRANITE_LM})).is_err(), "neither");
        assert!(with("prompt", json!("")).is_err());
        assert!(with("max_tokens", json!(0)).is_err());
        assert!(with("max_tokens", json!(MAX_GEN + 1)).is_err());
        assert!(with("temperature", json!(-1)).is_err());
        assert!(with("top_p", json!(0)).is_err());
        assert!(with("stop", json!(3)).is_err());
    }
}

/// The hangup poll around every request, without a device: a fake device thread takes the
/// connection's `Msg`s. A client gone while its work waits is dropped (`Gone`, which `fail_req`
/// turns into dropped queues, whisper stream slots and LM run); a client that only shut down its
/// writing half still gets its reply.
#[cfg(test)]
mod stream_parts {
    use super::part_delta;

    /// Parts concatenate to the final text, including when a step's text rewrote what was sent
    /// (that part is "", and the run's later text that extends `sent` again resumes the parts).
    #[test]
    fn part_delta_concatenates_through_a_rewrite() {
        let steps = ["", "He", "Hel", "Hex", "Hex", "Hello", "Hello, w", "Hello, world"];
        let mut sent = String::new();
        let parts: Vec<String> = steps.iter().map(|t| part_delta(&mut sent, t)).collect();
        assert_eq!(parts, ["", "He", "l", "", "", "lo", ", w", "orld"]);
        assert_eq!(parts.concat(), *steps.last().unwrap());
        assert_eq!(sent, *steps.last().unwrap());
    }
}

#[cfg(test)]
mod admission {
    use super::*;

    const S: Duration = Duration::from_secs(1);

    #[test]
    fn a_held_request_hears_why_at_once_then_every_beat() {
        let t0 = Instant::now();
        let mut w = Wait::default();
        let why = || Some(("memory PSI 23.2 in your apps".to_string(), None));
        let WaitAct::Beat(f) = wait_step(&mut w, why(), t0, None, t0) else { panic!("no frame at once") };
        assert_eq!((f["type"].as_str(), f["reason"].as_str(), f.get("estimate_s")), (Some("waiting"), Some("memory PSI 23.2 in your apps"), None));
        assert_eq!(wait_step(&mut w, why(), t0, None, t0 + S / 2), WaitAct::Nothing, "not before the beat");
        // only the figures moved: the same reason, told at the beat
        assert_eq!(wait_step(&mut w, Some(("memory PSI 24.9 in your apps".into(), None)), t0, None, t0 + S * 6 / 10), WaitAct::Nothing);
        assert!(same_reason("x needs about 2580 MiB; 40313 MiB available", "x needs about 2580 MiB; 40320 MiB available"));
        assert!(!same_reason("memory PSI 23.2 in your apps", "batch work waits while memory PSI 23.2 in your apps"));
        assert!(matches!(wait_step(&mut w, why(), t0, None, t0 + S), WaitAct::Beat(_)), "a beat each second");
        // a new reason is told at once, with its estimate
        let WaitAct::Beat(f) = wait_step(&mut w, Some(("slice".into(), Some(1.26))), t0, None, t0 + S + S / 10) else { panic!("a changed reason is told at once") };
        assert_eq!((f["reason"].as_str(), f["estimate_s"].as_f64(), f["waited_s"].as_f64()), (Some("slice"), Some(1.3), Some(1.1)));
        // admitted: the state resets, so the next hold is told at once
        assert_eq!(wait_step(&mut w, None, t0, None, t0 + 2 * S), WaitAct::Nothing);
        assert_eq!(w, Wait::default());
    }

    #[test]
    fn busy_only_past_the_requests_own_deadline() {
        let t0 = Instant::now();
        let why = || Some(("memory PSI 30.0 in your apps".to_string(), None));
        // no deadline: held for an hour, still only waiting frames
        let mut w = Wait::default();
        for k in 0..3600 { assert!(!matches!(wait_step(&mut w, why(), t0, None, t0 + S * k), WaitAct::Busy(_)), "busy without a deadline at {k} s"); }
        // a deadline of 3 s: waiting before it, busy at it
        let mut w = Wait::default();
        assert!(matches!(wait_step(&mut w, why(), t0, Some(3.0), t0 + S * 2), WaitAct::Beat(_)));
        assert!(matches!(wait_step(&mut w, why(), t0, Some(3.0), t0 + S * 2 + S * 9 / 10), WaitAct::Nothing | WaitAct::Beat(_)));
        match wait_step(&mut w, why(), t0, Some(3.0), t0 + S * 3) {
            WaitAct::Busy(Fail::Busy { retry_after_s, why }) => { assert_eq!(retry_after_s, 5); assert!(why.starts_with("memory PSI 30.0 in your apps (held 3.0 s, past deadline_s 3)"), "{why}"); }
            o => panic!("{o:?}"),
        }
        // a request that is not held is never busy, deadline or not
        let mut w = Wait::default();
        assert_eq!(wait_step(&mut w, None, t0, Some(1.0), t0 + S * 100), WaitAct::Nothing);
        // the estimate becomes the retry hint
        match wait_step(&mut Wait::default(), Some(("slice".into(), Some(1.2))), t0, Some(1.0), t0 + S) { WaitAct::Busy(Fail::Busy { retry_after_s, .. }) => assert_eq!(retry_after_s, 2), o => panic!("{o:?}") }
    }

    #[test]
    fn admission_tries_interactive_first_then_arrival() {
        let t0 = Instant::now();
        let p = [(false, t0), (true, t0 + S * 2), (false, t0 + S), (true, t0 + S * 3)];
        assert_eq!(admit_order(&p), vec![1, 3, 0, 2]);
    }

    #[test]
    fn batch_is_deferred_under_pressure_interactive_is_not() {
        let psi = Some("memory PSI 23.2 in your apps");
        assert_eq!(hold_before_load(false, psi, false, true, 0, 4096, WHISPER).as_deref(), Some("batch work waits while memory PSI 23.2 in your apps"), "batch waits even on a resident model");
        assert_eq!(hold_before_load(true, psi, false, false, 0, 4096, WHISPER), None, "interactive goes on to the model's own gate");
        assert_eq!(hold_before_load(false, None, false, true, 0, 4096, WHISPER), None, "no pressure: batch runs");
        // a batch load does not take the memory an interactive request waits for; a resident model is no load
        assert!(hold_before_load(false, None, true, false, 0, 4096, WHISPER).is_some());
        assert_eq!(hold_before_load(false, None, true, true, 0, 4096, WHISPER), None);
        // a full queue holds every class
        assert_eq!(hold_before_load(true, None, false, true, 4096, 4096, VAD).as_deref(), Some("4096 items queued for pyannote-segmentation-vad"));
    }

    #[test]
    fn hello_lists_the_waiting_frame() {
        let c: spirivia_infer_client::Capabilities = serde_json::from_value(capabilities(&[])).unwrap();
        assert_eq!(c.frames, vec!["waiting".to_string()]);
    }
}

#[cfg(all(test, unix))]
mod hangup {
    use super::*;
    use std::os::unix::net::UnixStream;

    fn serve_one(tag: &str) -> (UnixStream, Receiver<Msg>, PathBuf) { serve_hello(tag, json!({"op": "hello", "version": PROTOCOL})) }

    fn serve_hello(tag: &str, hello: Value) -> (UnixStream, Receiver<Msg>, PathBuf) { serve_shared(tag, hello, Arc::new(Mutex::new(Shared::default()))) }

    fn serve_shared(tag: &str, hello: Value, shared: Arc<Mutex<Shared>>) -> (UnixStream, Receiver<Msg>, PathBuf) {
        let d = std::env::temp_dir().join(format!("gpud-hangup-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let p = d.join("s.sock");
        let l = LocalListener::bind(&p).unwrap();
        let mut c = UnixStream::connect(&p).unwrap();
        let s = l.accept().unwrap();
        let (tx, rx) = channel();
        std::thread::spawn(move || { let _ = handle(s, tx, shared); });
        write_frame(&mut c, &hello, &[]).unwrap();
        read_frame(&mut c).unwrap();
        (c, rx, d)
    }

    fn work(rx: &Receiver<Msg>) -> (u64, Sender<Reply>) {
        match rx.recv_timeout(Duration::from_secs(5)).unwrap() { Msg::Work { req, tx, .. } => (req, tx), _ => panic!("not work") }
    }

    fn requests() -> [(Value, Vec<u8>); 2] {
        let audio: Vec<u8> = vec![0u8; 4 * 16000];
        [(json!({"op": "vad", "model": VAD, "job": "t"}), audio.clone()),
         (json!({"op": "transcribe", "model": WHISPER, "job": "t", "windows": [[0, 16000]]}), audio)]
    }

    #[test]
    fn a_closed_clients_request_is_dropped() {
        for (i, (j, bin)) in requests().into_iter().enumerate() {
            let (mut c, rx, d) = serve_one(&format!("closed{i}"));
            write_frame(&mut c, &j, &bin).unwrap();
            let (req, _keep) = work(&rx);
            drop(c);
            match rx.recv_timeout(Duration::from_secs(2)) {
                Ok(Msg::Gone { req: r }) => assert_eq!(r, req, "{}", j["op"]),
                _ => panic!("{}: no Gone for a closed client", j["op"]),
            }
            let _ = std::fs::remove_dir_all(d);
        }
    }

    #[test]
    fn a_half_closed_client_still_gets_its_reply() {
        for (i, (j, bin)) in requests().into_iter().enumerate() {
            let (mut c, rx, d) = serve_one(&format!("half{i}"));
            write_frame(&mut c, &j, &bin).unwrap();
            c.shutdown(std::net::Shutdown::Write).unwrap();
            let (_, rtx) = work(&rx);
            // several poll periods with nothing to say: the connection must not take it for a hangup
            std::thread::sleep(HANGUP_POLL * 10);
            assert!(rx.try_recv().is_err(), "{}: a half-closed client was dropped", j["op"]);
            rtx.send(Reply::Done(json!({"type": "done", "n": 7}), vec![])).unwrap();
            let (r, _) = read_frame(&mut c).unwrap();
            assert_eq!(r["n"], 7, "{}", j["op"]);
            let _ = std::fs::remove_dir_all(d);
        }
    }

    /// A held request's `waiting` frames reach a client that asked for them, in order before the
    /// answer; a client that did not ask (one that predates them) gets only the answer.
    #[test]
    fn waiting_frames_only_to_a_client_that_asked() {
        for (i, ask) in [true, false].into_iter().enumerate() {
            let hello = if ask { json!({"op": "hello", "version": PROTOCOL, "frames": ["waiting"]}) } else { json!({"op": "hello", "version": PROTOCOL}) };
            let (mut c, rx, d) = serve_hello(&format!("wait{i}"), hello);
            let (j, bin) = requests()[1].clone();
            write_frame(&mut c, &j, &bin).unwrap();
            let (_, rtx) = work(&rx);
            rtx.send(Reply::Waiting(json!({"type": "waiting", "reason": "memory PSI 23.2 in your apps", "waited_s": 0.0}))).unwrap();
            rtx.send(Reply::Done(json!({"type": "done", "n": 7}), vec![])).unwrap();
            let (r, _) = read_frame(&mut c).unwrap();
            if ask {
                assert_eq!((r["type"].as_str(), r["reason"].as_str()), (Some("waiting"), Some("memory PSI 23.2 in your apps")));
                let (r, _) = read_frame(&mut c).unwrap();
                assert_eq!(r["n"], 7);
            } else {
                assert_eq!(r["n"], 7, "no waiting frame to a client that did not ask");
            }
            let _ = std::fs::remove_dir_all(d);
        }
    }

    /// The device thread inside a long load (a first one packs, builds and tunes for minutes) cannot
    /// beat its held requests: the connection does, so the request is not silent past any client's
    /// read timeout (the stall that read as a dropped request), and it answers once the load ends.
    #[test]
    fn a_request_hears_why_while_the_device_loads() {
        let shared = Arc::new(Mutex::new(Shared::default()));
        shared.lock().unwrap().busy = Some("the device is loading qwen3-4b-instruct-2507".into());
        let (mut c, rx, d) = serve_shared("busy", json!({"op": "hello", "version": PROTOCOL, "frames": ["waiting"]}), shared.clone());
        c.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
        let (j, bin) = requests()[1].clone();
        write_frame(&mut c, &j, &bin).unwrap();
        let (_, rtx) = work(&rx);
        let (r, _) = read_frame(&mut c).expect("silence while the device loads");
        assert_eq!((r["type"].as_str(), r["reason"].as_str()), (Some("waiting"), Some("the device is loading qwen3-4b-instruct-2507")));
        let (r, _) = read_frame(&mut c).expect("no beat after the first");
        assert_eq!(r["type"], "waiting");
        shared.lock().unwrap().busy = None;
        rtx.send(Reply::Done(json!({"type": "done", "n": 7}), vec![])).unwrap();
        loop { let (r, _) = read_frame(&mut c).unwrap(); if r["type"] != "waiting" { assert_eq!(r["n"], 7); break; } }
        let _ = std::fs::remove_dir_all(d);
    }

    /// Its own deadline_s holds while the device loads: busy, and the device drops the request.
    #[test]
    fn a_deadline_passes_while_the_device_loads() {
        let shared = Arc::new(Mutex::new(Shared::default()));
        shared.lock().unwrap().busy = Some("the device is loading granite-4.2-3b".into());
        let (mut c, rx, d) = serve_shared("deadline", json!({"op": "hello", "version": PROTOCOL}), shared);
        c.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
        let (mut j, bin) = requests()[1].clone();
        j["deadline_s"] = json!(0.2);
        write_frame(&mut c, &j, &bin).unwrap();
        let (req, _keep) = work(&rx);
        let (r, _) = read_frame(&mut c).expect("no answer past the deadline");
        assert_eq!((r["type"].as_str(), r["kind"].as_str()), (Some("error"), Some("busy")), "{r}");
        match rx.recv_timeout(Duration::from_secs(2)) { Ok(Msg::Gone { req: g }) => assert_eq!(g, req), _ => panic!("the device kept a request its client was told is busy") }
        let _ = std::fs::remove_dir_all(d);
    }
}

#[cfg(test)]
mod first_pack {
    use super::{pack_gate, PackGate};
    use std::sync::mpsc::channel;

    /// A first use packs off the device thread and is waited for, never inline: the device stays
    /// free for the other models meanwhile, and the pack's end decides load or error.
    #[test]
    fn a_missing_blob_packs_once_off_the_device() {
        assert_eq!(pack_gate(true, None), PackGate::Load);
        assert_eq!(pack_gate(false, None), PackGate::Start);
        let (tx, rx) = channel::<Result<(), String>>();
        assert_eq!(pack_gate(false, Some(&rx)), PackGate::Wait);
        tx.send(Ok(())).unwrap();
        assert_eq!(pack_gate(false, Some(&rx)), PackGate::Load);
        let (tx, rx) = channel::<Result<(), String>>();
        tx.send(Err("disk full".into())).unwrap();
        assert_eq!(pack_gate(false, Some(&rx)), PackGate::Failed("disk full".into()));
        let (tx, rx) = channel::<Result<(), String>>();
        drop(tx);
        assert!(matches!(pack_gate(false, Some(&rx)), PackGate::Failed(_)));
    }
}
