//! Client of `spirivia-gpud`, Spirivia's GPU worker: the wire protocol's frames and shared types, and
//! a blocking client over its Unix socket. std, serde and serde_json only: no Vulkan, no models, so a
//! program that only asks the worker for work (jobsd, spirivia-embed, hypodj) links nothing of the
//! runtime. The worker (`spirivia-infer`'s serve.rs) uses these same definitions. The contract is in
//! docs/design.md, "Wire protocol".

use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Value, json};
use std::io::{Read, Write};
use spirivia_ipc::LocalStream;
use std::path::{Path, PathBuf};
use std::time::Duration;

/// The `hello` version both sides must speak; another version is refused, not guessed.
pub const PROTOCOL: u64 = 1;
/// Largest JSON or binary part of one frame.
pub const MAX_FRAME: usize = 1 << 30;
/// The text model `generate` runs.
pub const GRANITE_LM: &str = "granite-4.2-3b";
/// The other text model `generate` runs (where the worker lists it): Qwen3-4B-Instruct-2507.
pub const QWEN_LM: &str = "qwen3-4b-instruct-2507";
/// The hybrid text model (where the worker lists it): Qwen3.5-4B, thinking off.
pub const QWEN35_LM: &str = "qwen3.5-4b";
/// Upper bound of `generate`'s `max_tokens` (the model's 4096 positions bound prompt plus output).
pub const GENERATE_MAX_TOKENS: u32 = 4095;

// ------------------------------------------------------------------------------------------ frames

/// One frame: `u32 LE JSON length, u32 LE binary length, JSON, binary`.
pub fn write_frame(w: &mut impl Write, j: &Value, bin: &[u8]) -> std::io::Result<()> {
    let js = serde_json::to_vec(j).map_err(std::io::Error::other)?;
    if js.len() > MAX_FRAME || bin.len() > MAX_FRAME { return Err(std::io::Error::other("frame too large")); }
    let mut head = [0u8; 8];
    head[..4].copy_from_slice(&(js.len() as u32).to_le_bytes());
    head[4..].copy_from_slice(&(bin.len() as u32).to_le_bytes());
    w.write_all(&head)?;
    w.write_all(&js)?;
    w.write_all(bin)?;
    w.flush()
}

pub fn read_frame(r: &mut impl Read) -> std::io::Result<(Value, Vec<u8>)> {
    let (js, bin) = read_frame_raw(r)?;
    let j = serde_json::from_slice(&js).map_err(std::io::Error::other)?;
    Ok((j, bin))
}

/// `read_frame` with the JSON part as its bytes, unparsed.
pub fn read_frame_raw(r: &mut impl Read) -> std::io::Result<(Vec<u8>, Vec<u8>)> {
    let mut head = [0u8; 8];
    r.read_exact(&mut head)?;
    let jl = u32::from_le_bytes(head[..4].try_into().unwrap()) as usize;
    let bl = u32::from_le_bytes(head[4..].try_into().unwrap()) as usize;
    if jl > MAX_FRAME || bl > MAX_FRAME { return Err(std::io::Error::other("frame too large")); }
    let mut js = vec![0u8; jl];
    r.read_exact(&mut js)?;
    let mut bin = vec![0u8; bl];
    r.read_exact(&mut bin)?;
    Ok((js, bin))
}

pub fn f32s(b: &[u8]) -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() }
pub fn f32_bytes(v: &[f32]) -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() }

/// $SPIRIVIA_GPU_SOCKET, else `<app runtime dir>/gpu.sock` ($XDG_RUNTIME_DIR/spirivia/gpu.sock, the
/// Nix module's socket unit, which starts the worker on the first connection).
pub fn default_socket() -> PathBuf {
    if let Some(p) = std::env::var_os("SPIRIVIA_GPU_SOCKET") { return PathBuf::from(p); }
    spirivia_paths::paths::app_runtime_dir().join("gpu.sock")
}

// ------------------------------------------------------------------------------------ shared types

/// A request's cost: the worker's CPU seconds (device thread plus the connection's own) and GPU
/// seconds from timestamp queries, both attributed to this request.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Cost { pub cpu_s: f64, pub gpu_s: f64 }

impl Cost {
    pub fn add(&mut self, o: Cost) { self.cpu_s += o.cpu_s; self.gpu_s += o.gpu_s; }
    pub fn json(&self) -> Value { json!({"cpu_s": self.cpu_s, "gpu_s": self.gpu_s}) }
}

/// The worker's answer that is not a result: an `error` frame `{type: "error", kind, message}`.
#[derive(Clone, Debug, PartialEq)]
pub enum Fail {
    /// The request was held (memory, queue length, a slice over budget) until its own `deadline_s`
    /// passed: retry after `retry_after_s`. A worker that holds requests (it lists `waiting` in its
    /// frames) never answers busy to a request without a deadline: that one waits.
    Busy { retry_after_s: u64, why: String },
    /// The caller's job is paused; its work waits, new work is refused.
    Paused,
    /// The GPU device was lost: the worker exits (75) and systemd restarts it; retry.
    DeviceLost,
    /// The job was cancelled (or the request dropped).
    Cancelled,
    /// The request is malformed or names something the worker does not have; retrying will not help.
    Input(String),
    /// The worker cannot serve here: no usable device, a refused behaviour battery, a model this
    /// machine cannot hold or whose source is missing. The message says why; retrying the same
    /// request on the same machine does not help until that changes.
    Unavailable(String),
    /// The worker failed on its side while running valid work (a failed unit). Not the caller's
    /// input; a retry may succeed.
    Internal(String),
}

impl Fail {
    pub fn kind(&self) -> &'static str {
        match self { Fail::Busy { .. } => "busy", Fail::Paused => "paused", Fail::DeviceLost => "device_lost", Fail::Cancelled => "cancelled", Fail::Input(_) => "input", Fail::Unavailable(_) => "unavailable", Fail::Internal(_) => "internal" }
    }
    pub fn json(&self) -> Value {
        match self {
            Fail::Busy { retry_after_s, why } => json!({"type": "error", "kind": "busy", "retry_after_s": retry_after_s, "message": why}),
            Fail::Paused => json!({"type": "error", "kind": "paused", "message": "the job is paused"}),
            Fail::DeviceLost => json!({"type": "error", "kind": "device_lost", "message": "the GPU device was lost; the worker restarts, retry by window"}),
            Fail::Cancelled => json!({"type": "error", "kind": "cancelled", "message": "the job was cancelled"}),
            Fail::Input(m) => json!({"type": "error", "kind": "input", "message": m}),
            Fail::Unavailable(m) => json!({"type": "error", "kind": "unavailable", "message": m}),
            Fail::Internal(m) => json!({"type": "error", "kind": "internal", "message": m}),
        }
    }
    pub fn from_json(v: &Value) -> Fail {
        let msg = v["message"].as_str().unwrap_or("").to_string();
        match v["kind"].as_str() {
            // whole seconds; a fractional wait is rounded up, never replaced by the default
            Some("busy") => Fail::Busy { retry_after_s: v["retry_after_s"].as_u64().or_else(|| v["retry_after_s"].as_f64().filter(|f| f.is_finite() && *f >= 0.0).map(|f| f.ceil() as u64)).unwrap_or(5), why: msg },
            Some("paused") => Fail::Paused,
            Some("device_lost") => Fail::DeviceLost,
            Some("cancelled") => Fail::Cancelled,
            Some("input") => Fail::Input(msg),
            Some("unavailable") => Fail::Unavailable(msg),
            Some("internal") => Fail::Internal(msg),
            // a kind this client does not know is the worker's, not proof of bad input
            Some(k) => Fail::Internal(format!("{k}: {msg}")),
            None => Fail::Internal(msg),
        }
    }
}

/// Who goes first when work competes: `interactive` (a person is waiting on it: dictation) or
/// `batch` (a library job; the default). Requests carry it; it never changes a result's bits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Class { Interactive, #[default] Batch }

impl Class {
    pub fn name(self) -> &'static str { match self { Class::Interactive => "interactive", Class::Batch => "batch" } }
}

/// The scheduling fields any work request may carry, all optional: `class` (default batch),
/// `deadline_s` (seconds the caller will wait for an answer; positive) and `guest` (the caller's
/// name: "spirivia-dictation", "hypodj"; at most 64 bytes of `[a-z0-9._-]`). None of them enters
/// `Backend`: they decide when work runs, never its bits.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Meta {
    #[serde(default)]
    pub class: Class,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deadline_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guest: Option<String>,
}

impl Meta {
    /// The fields of a request (absent: the defaults), checked; the rest of the request is ignored.
    pub fn from_request(j: &Value) -> Result<Meta, String> {
        let class = match &j["class"] {
            Value::Null => Class::Batch,
            Value::String(s) if s == "interactive" => Class::Interactive,
            Value::String(s) if s == "batch" => Class::Batch,
            v => return Err(format!("class {v}: interactive or batch")),
        };
        let deadline_s = match &j["deadline_s"] {
            Value::Null => None,
            v => match v.as_f64() { Some(d) if d.is_finite() && d > 0.0 => Some(d), _ => return Err(format!("deadline_s {v}: seconds, above 0")) },
        };
        let guest = match &j["guest"] {
            Value::Null => None,
            Value::String(g) if !g.is_empty() && g.len() <= 64 && g.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b"._-".contains(&b)) => Some(g.clone()),
            v => return Err(format!("guest {v}: 1 to 64 of a-z 0-9 . _ -")),
        };
        Ok(Meta { class, deadline_s, guest })
    }
    /// Write the fields into a request (only those that differ from absent).
    pub fn apply(&self, j: &mut Value) {
        if self.class != Class::Batch { j["class"] = json!(self.class.name()); }
        if let Some(d) = self.deadline_s { j["deadline_s"] = json!(d); }
        if let Some(g) = &self.guest { j["guest"] = json!(g); }
    }
}

/// What the worker serves, from its `hello` reply: the ops, the models it can run here, the request
/// classes and the optional request fields it reads. A worker that predates the list sends none
/// (`Capabilities::default()`: nothing is known, so a guest must not assume a field is read).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Capabilities {
    #[serde(default)]
    pub ops: Vec<String>,
    #[serde(default)]
    pub models: Vec<String>,
    #[serde(default)]
    pub classes: Vec<String>,
    #[serde(default)]
    pub fields: Vec<String>,
    /// Frame kinds besides part, done and error that the worker sends to a client that asks for
    /// them in its hello (`waiting`). Empty from a worker that predates them.
    #[serde(default)]
    pub frames: Vec<String>,
}

/// Two `waiting` reasons say the same thing when only their figures differ (MiB free and the PSI
/// value move on every read). The worker tells a new reason at once and the same one every second.
pub fn same_reason(a: &str, b: &str) -> bool {
    let k = |s: &str| s.chars().filter(|c| !c.is_ascii_digit()).collect::<String>();
    k(a) == k(b)
}

/// A `waiting` frame: the worker holds the request (it is not refused) and says why: the memory
/// gate ("whisper-large-v3-turbo waits to load: memory PSI 23.2 in your apps"), batch
/// work deferred under the person's memory pressure, a full queue, a GPU slice over budget. It comes
/// at once and then about every second while the request is held. `busy` follows only if the
/// request's `deadline_s` passes while it is held.
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
pub struct Waiting {
    pub reason: String,
    /// Seconds since the request arrived.
    #[serde(default)]
    pub waited_s: f64,
    /// Seconds until the worker expects to try it again, when it knows.
    #[serde(default)]
    pub estimate_s: Option<f64>,
}

/// Longest transcribe `prompt`, in bytes (the worker keeps its last 223 tokens, as faster-whisper).
pub const PROMPT_MAX_BYTES: usize = 4096;

/// `transcribe`: windows (sample pairs into the request's 16 kHz mono audio) to text.
/// `lang` None is "auto" (detected on the first 30 s). `decode` None is whisperx's default options.
/// `clip` encodes the one window on its own length (dictation; at most 25 s). `prompt` is
/// faster-whisper's `initial_prompt` (vocabulary, the previous sentence): it changes the bits, so it
/// enters `Backend`; without it the request is the one that existed before the field.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TranscribeRequest {
    pub model: Option<String>,
    pub windows: Vec<(u64, u64)>,
    pub lang: Option<String>,
    pub decode: Option<Value>,
    pub clip: bool,
    pub prompt: Option<String>,
    pub meta: Meta,
}

impl TranscribeRequest {
    pub fn json(&self, job: &str) -> Value {
        let mut j = json!({"op": "transcribe", "job": job, "lang": self.lang.as_deref().unwrap_or("auto"),
            "decode": self.decode.clone().unwrap_or_else(|| json!("whisperx_default")), "windows": self.windows.iter().map(|w| [w.0, w.1]).collect::<Vec<_>>()});
        if let Some(m) = &self.model { j["model"] = json!(m); }
        if self.clip { j["encode"] = json!("clip"); }
        if let Some(p) = &self.prompt { j["prompt"] = json!(p); }
        self.meta.apply(&mut j);
        j
    }
}

/// One transcribed window (a transcribe `part` frame).
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
pub struct WindowText {
    /// The window's index in the request's `windows`.
    pub index: usize,
    pub window: (u64, u64),
    pub text: String,
    #[serde(default)]
    pub tokens: Vec<u32>,
    #[serde(default)]
    pub lang: String,
    #[serde(default)]
    pub score: f64,
    #[serde(default)]
    pub avg_logprob: f64,
    #[serde(default)]
    pub compression_ratio: f64,
    #[serde(default)]
    pub temperature: f64,
    #[serde(default)]
    pub cost: Cost,
}

/// A finished `transcribe`: its windows in index order, the language, the Backend stamp and the cost.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Transcript { pub windows: Vec<WindowText>, pub lang: Option<String>, pub backend: String, pub model: String, pub cost: Cost }

/// A finished `vad`: whisperx's windows (sample pairs), the Backend stamp and the cost.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct VadWindows { pub windows: Vec<(u64, u64)>, pub backend: String, pub cost: Cost }

/// A finished `warm`: the model is resident; its Backend stamp so far and the load's cost.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Warm { pub model: String, pub backend: String, pub cost: Cost }

fn cost_of(v: &Value) -> Cost { Cost { cpu_s: v["cpu_s"].as_f64().unwrap_or(0.0), gpu_s: v["gpu_s"].as_f64().unwrap_or(0.0) } }

/// One chat turn of `generate`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Message { pub role: String, pub content: String }

impl Message {
    pub fn new(role: &str, content: &str) -> Message { Message { role: role.into(), content: content.into() } }
}

fn d_max_tokens() -> u32 { 256 }
fn d_top_p() -> f32 { 1.0 }
fn stop_list<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<String>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum S { One(String), Many(Vec<String>), None(()) }
    Ok(match Option::<S>::deserialize(d)? { Some(S::One(s)) => vec![s], Some(S::Many(v)) => v, _ => Vec::new() })
}

/// `generate`: text from a text model. Exactly one of `messages` (chat turns, rendered with the
/// model's chat template; roles system, user, assistant) or `prompt` (raw text, tokenized as is).
/// temperature 0 (the default) is greedy; above 0 the worker samples from softmax(logits /
/// temperature) within `top_k` (0: all) and `top_p`, with draws keyed by `seed`, so the same request
/// gives the same text. Generation ends at the model's end token, at the first `stop` string (cut
/// from the text) or after `max_tokens`.
///
/// `schema` (a JSON Schema) constrains the output: every token is chosen only among those that keep
/// the text a prefix of a JSON value the schema accepts, so a `stop` finish is a complete, valid value
/// (a `length` finish is a valid prefix). The worker refuses, as an `input` error, a schema keyword it
/// cannot enforce (combinators, `$ref`, bounds on non-integers, ...); see `json_schema` in the worker.
/// Without `schema` nothing changes: the same request gives the same bits as before the field existed.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GenerateRequest {
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub messages: Option<Vec<Message>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    #[serde(default = "d_max_tokens")]
    pub max_tokens: u32,
    #[serde(default)]
    pub temperature: f32,
    #[serde(default)]
    pub top_k: u32,
    #[serde(default = "d_top_p")]
    pub top_p: f32,
    #[serde(default)]
    pub seed: u64,
    #[serde(default, deserialize_with = "stop_list")]
    pub stop: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema: Option<serde_json::Value>,
    /// Answer with one `part` frame per decode step before `done` (see `GenPart`). Off by default:
    /// a request without it gets exactly the frames it got before the field existed.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub stream: bool,
    /// Scheduling (`class`, `deadline_s`, `guest`), written into the request as `TranscribeRequest`
    /// does; absent fields stay absent, so a default `meta` sends the frame it sent before.
    #[serde(skip)]
    pub meta: Meta,
}

impl GenerateRequest {
    /// Greedy chat generation of at most 256 tokens.
    pub fn chat(model: &str, messages: Vec<Message>) -> GenerateRequest {
        GenerateRequest { model: model.into(), messages: Some(messages), prompt: None, max_tokens: d_max_tokens(), temperature: 0.0, top_k: 0, top_p: 1.0, seed: 0, stop: Vec::new(), schema: None, stream: false, meta: Meta::default() }
    }
    /// Greedy generation after a raw prompt.
    pub fn raw(model: &str, prompt: &str) -> GenerateRequest {
        GenerateRequest { messages: None, prompt: Some(prompt.into()), ..GenerateRequest::chat(model, Vec::new()) }
    }

    /// The request frame (without `stream`'s override), charged to `job`.
    pub fn json(&self, job: &str) -> Result<Value, Error> {
        let mut j = serde_json::to_value(self).map_err(|e| Error::Protocol(e.to_string()))?;
        j["op"] = json!("generate");
        j["job"] = json!(job);
        self.meta.apply(&mut j);
        Ok(j)
    }

    /// The checks both sides apply (the worker also checks the model and the context).
    pub fn validate(&self) -> Result<(), String> {
        match (&self.messages, &self.prompt) {
            (Some(m), None) => {
                if m.is_empty() { return Err("messages: empty".into()); }
                if let Some(x) = m.iter().find(|x| !matches!(x.role.as_str(), "system" | "user" | "assistant")) { return Err(format!("role {}: only system, user and assistant turns", x.role)); }
            }
            (None, Some(p)) => if p.is_empty() { return Err("prompt: a non-empty string".into()) },
            _ => return Err("generate: exactly one of messages or prompt".into()),
        }
        if self.max_tokens == 0 || self.max_tokens > GENERATE_MAX_TOKENS { return Err(format!("max_tokens: 1..={GENERATE_MAX_TOKENS}")); }
        if !(0.0..=10.0).contains(&self.temperature) { return Err("temperature: 0..=10".into()); }
        if !(self.top_p > 0.0 && self.top_p <= 1.0) { return Err("top_p: in (0, 1]".into()); }
        if let Some(s) = &self.schema {
            if !(s.is_object() || s.is_boolean()) { return Err("schema: a JSON Schema (an object or a boolean)".into()); }
            if !self.stop.is_empty() { return Err("schema: the schema decides the end; give no stop strings".into()); }
        }
        Ok(())
    }
}

/// What a finished `generate` adds to its `done` frame.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Generated {
    pub text: String,
    /// `stop` (end token or a stop string) or `length` (max_tokens).
    pub finish_reason: String,
    pub tokens: Vec<u32>,
    pub prompt_tokens: usize,
    /// Prompt tokens served from the worker's cache (a previous request's prefill), not computed again.
    #[serde(default)]
    pub cached_tokens: usize,
    /// The output was constrained by the request's schema (absent on replies to requests without one).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub constrained: bool,
}

/// One `part` frame of a streamed `generate`: the decode step's tokens and the text they settled.
/// `text` holds back what a later token can still change (an incomplete UTF-8 sequence, a tail that
/// may begin a stop string), so the parts' texts concatenated equal `done.text`; a part may carry
/// tokens and no text. `channel` is `text` (reasoning and tool calls get channels of their own later).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GenPart {
    pub text: String,
    pub tokens: Vec<u32>,
    pub channel: String,
}

/// `generate`'s `done` frame as the client reads it.
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
pub struct GenerateReply {
    #[serde(flatten)]
    pub out: Generated,
    /// The stamp of everything that decided the bits (runtime, kernels, device, plan).
    pub backend: String,
    pub model: String,
    pub cost: Cost,
}

/// The slowest and fastest `speed` a `speak` request may ask for (1 is the model's own rate).
pub const SPEAK_SPEED: (f32, f32) = (0.5, 2.0);
/// Longest `text` (or `phonemes`) of one `speak` request, in characters.
pub const SPEAK_MAX_CHARS: usize = 20_000;

/// How `speak` encodes the samples of its `part` frames.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AudioFormat {
    /// f32 LE in [-1, 1], the model's own output (the default).
    #[default]
    F32,
    /// s16 LE, the f32 samples clamped to [-1, 1], scaled by 32767 and rounded to nearest.
    S16,
}

impl AudioFormat {
    /// The wire bytes of f32 samples in this format.
    pub fn encode(self, v: &[f32]) -> Vec<u8> {
        match self {
            AudioFormat::F32 => f32_bytes(v),
            AudioFormat::S16 => v.iter().flat_map(|x| ((x.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes()).collect(),
        }
    }
    /// f32 samples of wire bytes in this format (s16 scaled back by 1 / 32767).
    pub fn decode(self, b: &[u8]) -> Vec<f32> {
        match self {
            AudioFormat::F32 => f32s(b),
            AudioFormat::S16 => b.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32767.0).collect(),
        }
    }
}

fn d_speed() -> f32 { 1.0 }

/// `speak`: text to speech. Exactly one of `text` (the worker splits it into sentences and runs the
/// model's own text front end on each) or `phonemes` (the model's phoneme alphabet, one chunk, no front
/// end). `voice` and `lang` must be ones the model has (the `identity` op lists them). `speed` scales
/// the speaking rate (1 the model's own); `seed` keys the model's noise, so the same request gives the
/// same samples on one device and backend.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpeakRequest {
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phonemes: Option<String>,
    pub voice: String,
    pub lang: String,
    #[serde(default = "d_speed")]
    pub speed: f32,
    #[serde(default)]
    pub format: AudioFormat,
    #[serde(default)]
    pub seed: u64,
}

impl SpeakRequest {
    /// Speech of `text` at the model's own rate, f32 samples, seed 0.
    pub fn text(model: &str, voice: &str, lang: &str, text: &str) -> SpeakRequest {
        SpeakRequest { model: model.into(), text: Some(text.into()), phonemes: None, voice: voice.into(), lang: lang.into(), speed: 1.0, format: AudioFormat::F32, seed: 0 }
    }

    /// The checks both sides apply (the worker also checks the model, its voices and languages).
    pub fn validate(&self) -> Result<(), String> {
        let body = match (&self.text, &self.phonemes) {
            (Some(t), None) => t,
            (None, Some(p)) => p,
            _ => return Err("speak: exactly one of text or phonemes".into()),
        };
        if body.trim().is_empty() { return Err("speak: nothing to say".into()); }
        if body.chars().count() > SPEAK_MAX_CHARS { return Err(format!("speak: at most {SPEAK_MAX_CHARS} characters")); }
        if self.voice.is_empty() { return Err("voice: a voice of the model".into()); }
        if self.lang.is_empty() { return Err("lang: a language of the model".into()); }
        let (lo, hi) = SPEAK_SPEED;
        if !(self.speed >= lo && self.speed <= hi) { return Err(format!("speed: {lo}..={hi}")); }
        Ok(())
    }
}

/// One `part` frame of `speak`: audio of chunk `index` (a sentence or a phrase gap), sent as soon as
/// it is decoded. A sentence streams as several parts in order, the final one `last`; play them back
/// to back. Its binary part is `samples` samples at `sample_rate` in `format`. `cost` is this part's
/// share.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpeakPart {
    pub index: usize,
    /// The chunk's final part (a worker that sends one part per chunk omits it).
    #[serde(default = "d_last")]
    pub last: bool,
    /// The chunk's text (its phonemes when the request gave phonemes).
    pub text: String,
    /// What the model read: the chunk in the model's phoneme alphabet.
    pub phonemes: String,
    pub sample_rate: u32,
    pub samples: usize,
    pub format: AudioFormat,
    pub cost: Cost,
}

fn d_last() -> bool { true }

/// `speak`'s `done` frame: the whole utterance's totals.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct SpeakReply {
    pub parts: usize,
    pub samples: u64,
    pub sample_rate: u32,
    pub voice: String,
    pub backend: String,
    pub model: String,
    pub cost: Cost,
}

#[derive(Debug, Clone, Default)]
pub struct WorkerStatus { pub resident_mb: u64, pub loaded: Vec<String>, pub queued: u64, pub attributed_cpu_s: f64, pub attributed_gpu_s: f64, pub pid: u32 }

// ------------------------------------------------------------------------------------------ client

#[derive(Debug)]
pub enum Error {
    /// The socket (connect, read, write; a timeout too).
    Io(std::io::Error),
    /// The worker answered with an error frame.
    Worker(Fail),
    /// A reply the client could not read.
    Protocol(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Io(e) => write!(f, "spirivia-gpud socket: {e}"),
            Error::Worker(Fail::Busy { retry_after_s, why }) => write!(f, "spirivia-gpud busy (retry after {retry_after_s} s): {why}"),
            Error::Worker(Fail::Input(m)) => write!(f, "spirivia-gpud input: {m}"),
            Error::Worker(x) => write!(f, "spirivia-gpud {}", x.kind()),
            Error::Protocol(m) => write!(f, "spirivia-gpud protocol: {m}"),
        }
    }
}
impl std::error::Error for Error {}
impl From<std::io::Error> for Error { fn from(e: std::io::Error) -> Self { Error::Io(e) } }

/// One connection to the worker. Requests on a connection are answered in order; a request that is
/// running when the connection closes is dropped by the worker.
///
/// The client asks for `waiting` frames in its hello. Every call reads them and hands them to the
/// callback set with `on_waiting` (none set: they are read and dropped), so a held request never
/// looks like an answer. Each frame also proves the worker alive within a reply timeout.
pub struct Client { s: LocalStream, caps: Capabilities, on_wait: Option<OnWaiting> }

/// Ends one connection from another thread (`Client::canceller`).
pub struct Canceller(LocalStream);

impl Canceller {
    /// Shut both directions of the connection now. Idempotent; a connection already gone is fine.
    pub fn cancel(&self) { let _ = self.0.shutdown(); }
}

/// What `Client::on_waiting` keeps.
type OnWaiting = Box<dyn FnMut(&Waiting) + Send>;

impl Client {
    /// `default_socket()`.
    pub fn connect_default() -> Result<Client, Error> { Client::connect(&default_socket()) }

    pub fn connect(p: &Path) -> Result<Client, Error> { Client::connect_timeout(p, None) }

    /// `connect` with a read timeout already in force for the hello, so a caller that must not block
    /// (a service polling the worker) is bounded even when the connection starts the worker.
    pub fn connect_timeout(p: &Path, t: Option<Duration>) -> Result<Client, Error> {
        let mut s = LocalStream::connect(p)?;
        s.set_read_timeout(t)?;
        write_frame(&mut s, &json!({"op": "hello", "version": PROTOCOL, "frames": ["waiting"]}), &[])?;
        let (h, _) = read_frame(&mut s)?;
        if h["type"] != "hello" { return Err(Error::Worker(Fail::from_json(&h))); }
        let caps = serde_json::from_value(h["capabilities"].clone()).unwrap_or_default();
        Ok(Client { s, caps, on_wait: None })
    }

    /// Hear every `waiting` frame (why a request is held) on this connection, in every call.
    pub fn on_waiting(&mut self, f: impl FnMut(&Waiting) + Send + 'static) { self.on_wait = Some(Box::new(f)); }

    fn waiting(&mut self, r: &Value) {
        if let Some(f) = self.on_wait.as_mut() {
            // a frame this client cannot read still means "held", never an answer
            let w = serde_json::from_value::<Waiting>(r.clone()).unwrap_or_else(|_| Waiting { reason: r["reason"].to_string(), ..Waiting::default() });
            f(&w);
        }
    }

    /// A handle that ends this connection from another thread. `Canceller::cancel` wakes a call
    /// blocked here (it fails with an I/O error) and the worker sees the peer gone, so it drops the
    /// request it holds or runs: closing the connection is how a request is cancelled.
    pub fn canceller(&self) -> Result<Canceller, Error> { Ok(Canceller(self.s.try_clone()?)) }

    /// A read timeout for every reply (None: wait as long as the work takes).
    pub fn set_timeout(&mut self, t: Option<Duration>) -> Result<(), Error> { Ok(self.s.set_read_timeout(t)?) }

    /// What the worker said it serves in its hello (empty from a worker that predates the list).
    pub fn capabilities(&self) -> &Capabilities { &self.caps }

    /// Send one request; skip `part` frames; the `done` (or other final) frame and its binary part.
    pub fn call(&mut self, j: Value, bin: &[u8]) -> Result<(Value, Vec<u8>), Error> { self.call_parts(&j, bin, &mut |_| {}) }

    /// `call`, with each `part` frame handed to `on_part` as it arrives.
    pub fn call_parts(&mut self, j: &Value, bin: &[u8], on_part: &mut dyn FnMut(&Value)) -> Result<(Value, Vec<u8>), Error> {
        let (t, b) = self.call_raw(j, bin, on_part)?;
        Ok((serde_json::from_slice(&t).map_err(|e| Error::Protocol(e.to_string()))?, b))
    }

    /// `call_parts`, the final frame's JSON as the worker wrote it (for a caller that must keep its
    /// text, key order included: the pipeline's records are byte-compared against the lab's).
    pub fn call_raw(&mut self, j: &Value, bin: &[u8], on_part: &mut dyn FnMut(&Value)) -> Result<(Vec<u8>, Vec<u8>), Error> {
        write_frame(&mut self.s, j, bin)?;
        loop {
            let (t, b) = read_frame_raw(&mut self.s)?;
            let r: Value = serde_json::from_slice(&t).map_err(|e| Error::Protocol(e.to_string()))?;
            match r["type"].as_str() {
                Some("part") => on_part(&r),
                Some("waiting") => self.waiting(&r),
                Some("error") => return Err(Error::Worker(Fail::from_json(&r))),
                _ => return Ok((t, b)),
            }
        }
    }

    /// `transcribe`, charged to `job`; `on_window` sees each window as it finishes (in finishing
    /// order). The reply's windows are in index order; every window of the request is in it.
    pub fn transcribe(&mut self, req: &TranscribeRequest, audio: &[f32], job: &str, on_window: &mut dyn FnMut(&WindowText)) -> Result<Transcript, Error> {
        if let Some(p) = &req.prompt { if p.len() > PROMPT_MAX_BYTES { return Err(Error::Worker(Fail::Input(format!("prompt: at most {PROMPT_MAX_BYTES} bytes")))); } }
        let mut got: Vec<Option<WindowText>> = vec![None; req.windows.len()];
        let mut bad = None;
        let (d, _) = self.call_parts(&req.json(job), &f32_bytes(audio), &mut |p| {
            match serde_json::from_value::<WindowText>(p.clone()) {
                Ok(w) if w.index < got.len() => { on_window(&w); let i = w.index; got[i] = Some(w); }
                Ok(w) => bad = Some(format!("transcribe: part index {} of {} windows", w.index, got.len())),
                Err(e) => bad = Some(format!("transcribe part: {e}")),
            }
        })?;
        if let Some(e) = bad { return Err(Error::Protocol(e)); }
        let windows = got.into_iter().collect::<Option<Vec<_>>>().ok_or_else(|| Error::Protocol("transcribe: a window is missing from the reply".into()))?;
        Ok(Transcript { windows, lang: d["lang"].as_str().filter(|l| !l.is_empty()).map(str::to_string), backend: d["backend"].as_str().unwrap_or("").into(), model: d["model"].as_str().unwrap_or("").into(), cost: cost_of(&d["cost"]) })
    }

    /// whisperx's VAD windows (sample offsets) of 16 kHz mono audio, charged to `job`.
    pub fn vad(&mut self, audio: &[f32], job: &str, meta: &Meta) -> Result<VadWindows, Error> {
        let mut j = json!({"op": "vad", "job": job});
        meta.apply(&mut j);
        let (d, _) = self.call(j, &f32_bytes(audio))?;
        let w = d["windows"].as_array().ok_or_else(|| Error::Protocol("vad: no windows in the reply".into()))?
            .iter().map(|p| (p[0].as_u64().unwrap_or(0), p[1].as_u64().unwrap_or(0))).collect();
        Ok(VadWindows { windows: w, backend: d["backend"].as_str().unwrap_or("").into(), cost: cost_of(&d["cost"]) })
    }

    /// `warm`: load `model` now (a person is about to need it: the dictation hotkey went down), so
    /// the request that follows does not pay the load. Answers once the model is resident.
    pub fn warm(&mut self, model: &str, meta: &Meta) -> Result<Warm, Error> {
        let mut j = json!({"op": "warm", "model": model});
        meta.apply(&mut j);
        let (d, _) = self.call(j, &[])?;
        Ok(Warm { model: d["model"].as_str().unwrap_or("").into(), backend: d["backend"].as_str().unwrap_or("").into(), cost: cost_of(&d["cost"]) })
    }

    /// Text generation (`generate`), charged to `job` ("" for none).
    pub fn generate(&mut self, req: &GenerateRequest, job: &str) -> Result<GenerateReply, Error> {
        req.validate().map_err(|e| Error::Worker(Fail::Input(e)))?;
        let j = req.json(job)?;
        let (d, _) = self.call(j, &[])?;
        Self::generated(req, d)
    }

    /// `generate` with `stream` set: `on_part` sees every part as it arrives. Returning false from
    /// it closes the connection, which drops the rest of the run in the worker (within one unit).
    pub fn generate_stream(&mut self, req: &GenerateRequest, job: &str, mut on_part: impl FnMut(&GenPart) -> bool) -> Result<GenerateReply, Error> {
        req.validate().map_err(|e| Error::Worker(Fail::Input(e)))?;
        let mut j = req.json(job)?;
        j["stream"] = json!(true);
        write_frame(&mut self.s, &j, &[])?;
        loop {
            let (r, _) = read_frame(&mut self.s)?;
            match r["type"].as_str() {
                Some("waiting") => self.waiting(&r),
                Some("part") => {
                    let p: GenPart = serde_json::from_value(r).map_err(|e| Error::Protocol(format!("generate part: {e}")))?;
                    if !on_part(&p) {
                        let _ = self.s.shutdown();
                        return Err(Error::Worker(Fail::Cancelled));
                    }
                }
                Some("error") => return Err(Error::Worker(Fail::from_json(&r))),
                _ => return Self::generated(req, r),
            }
        }
    }

    fn generated(req: &GenerateRequest, d: Value) -> Result<GenerateReply, Error> {
        let r: GenerateReply = serde_json::from_value(d).map_err(|e| Error::Protocol(format!("generate reply: {e}")))?;
        // a worker that predates `schema` ignores the field: its text was never constrained
        if req.schema.is_some() && !r.out.constrained { return Err(Error::Protocol("generate: the worker ignored the schema (it predates constrained decoding)".into())); }
        Ok(r)
    }

    /// Text to speech (`speak`), charged to `job` ("" for none). `on_part` gets every chunk as it
    /// arrives, with its samples as f32 (decoded from the requested format); an error it returns stops
    /// the read and drops the connection (the worker then drops what is left of the request). Cancel
    /// from another connection (`cancel(job)`) ends it with `Fail::Cancelled` after the chunk in flight.
    pub fn speak(&mut self, req: &SpeakRequest, job: &str, mut on_part: impl FnMut(&SpeakPart, Vec<f32>) -> Result<(), Error>) -> Result<SpeakReply, Error> {
        req.validate().map_err(|e| Error::Worker(Fail::Input(e)))?;
        let mut j = serde_json::to_value(req).map_err(|e| Error::Protocol(e.to_string()))?;
        j["op"] = json!("speak");
        j["job"] = json!(job);
        write_frame(&mut self.s, &j, &[])?;
        loop {
            let (r, b) = read_frame(&mut self.s)?;
            match r["type"].as_str() {
                Some("part") => {
                    let p: SpeakPart = serde_json::from_value(r).map_err(|e| Error::Protocol(format!("speak part: {e}")))?;
                    let v = p.format.decode(&b);
                    if v.len() != p.samples { return Err(Error::Protocol(format!("speak part {}: {} samples announced, {} sent", p.index, p.samples, v.len()))); }
                    on_part(&p, v)?;
                }
                Some("error") => return Err(Error::Worker(Fail::from_json(&r))),
                Some("done") => return serde_json::from_value(r).map_err(|e| Error::Protocol(format!("speak reply: {e}"))),
                other => return Err(Error::Protocol(format!("speak: unexpected frame {other:?}"))),
            }
        }
    }

    /// Text embeddings (granite), each L2-normalised; plus the Backend stamp and the request's cost.
    pub fn embed_text(&mut self, chunks: &[String]) -> Result<(Vec<Vec<f32>>, String, f64, f64), Error> {
        let (d, b) = self.call(json!({"op": "embed_text", "job": "", "texts": chunks}), &[])?;
        let dim = d["dim"].as_u64().unwrap_or(0) as usize;
        let v = f32s(&b);
        let out = if dim == 0 { Vec::new() } else { v.chunks(dim).map(<[f32]>::to_vec).collect() };
        Ok((out, d["backend"].as_str().unwrap_or("").into(), d["cost"]["cpu_s"].as_f64().unwrap_or(0.0), d["cost"]["gpu_s"].as_f64().unwrap_or(0.0)))
    }

    pub fn status(&mut self) -> Result<WorkerStatus, Error> {
        let (v, _) = self.call(json!({"op": "status"}), &[])?;
        Ok(WorkerStatus {
            resident_mb: v["resident_mb"].as_u64().unwrap_or(0),
            loaded: v["loaded"].as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default(),
            queued: v["queued"].as_u64().unwrap_or(0),
            attributed_cpu_s: v["attributed"]["cpu_s"].as_f64().unwrap_or(0.0),
            attributed_gpu_s: v["attributed"]["gpu_s"].as_f64().unwrap_or(0.0),
            pid: v["pid"].as_u64().unwrap_or(0) as u32,
        })
    }

    pub fn cancel(&mut self, job: &str) -> Result<(), Error> { self.call(json!({"op": "cancel", "job": job}), &[]).map(|_| ()) }
    pub fn pause(&mut self, job: &str) -> Result<(), Error> { self.call(json!({"op": "pause", "job": job}), &[]).map(|_| ()) }
    pub fn resume(&mut self, job: &str) -> Result<(), Error> { self.call(json!({"op": "resume", "job": job}), &[]).map(|_| ()) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_round_trip() {
        let mut b = Vec::new();
        write_frame(&mut b, &json!({"op": "hello", "version": PROTOCOL}), &[1, 2, 3]).unwrap();
        assert_eq!(&b[..8], &[26, 0, 0, 0, 3, 0, 0, 0]);
        let (j, bin) = read_frame(&mut b.as_slice()).unwrap();
        assert_eq!((j["version"].as_u64(), bin), (Some(PROTOCOL), vec![1, 2, 3]));
    }

    #[test]
    fn generate_request_shape_and_checks() {
        let r: GenerateRequest = serde_json::from_value(json!({"model": GRANITE_LM, "prompt": "x", "stop": "END"})).unwrap();
        assert_eq!((r.max_tokens, r.temperature, r.top_p, r.stop.clone()), (256, 0.0, 1.0, vec!["END".to_string()]));
        assert!(r.validate().is_ok());
        let both = GenerateRequest { messages: Some(vec![Message::new("user", "x")]), ..r.clone() };
        assert!(both.validate().is_err());
        assert!(GenerateRequest { max_tokens: 0, ..r.clone() }.validate().is_err());
        assert!(GenerateRequest { top_p: 0.0, ..r.clone() }.validate().is_err());
        assert!(GenerateRequest::chat(GRANITE_LM, vec![Message::new("tool", "x")]).validate().is_err());
        let j = serde_json::to_value(GenerateRequest::chat(GRANITE_LM, vec![Message::new("user", "hi")])).unwrap();
        assert!(j.get("prompt").is_none() && j["messages"][0]["role"] == "user");
        // meta: absent by default (the frame from before the field), written as transcribe/vad write it
        let plain = r.json("j").unwrap();
        assert!(plain.get("class").is_none() && plain.get("guest").is_none() && plain.get("stream").is_none());
        let m = Meta { class: Class::Interactive, deadline_s: Some(2.0), guest: Some("harn".into()) };
        let j = GenerateRequest { meta: m.clone(), ..r.clone() }.json("j").unwrap();
        assert_eq!((j["op"].as_str(), j["job"].as_str()), (Some("generate"), Some("j")));
        assert_eq!(Meta::from_request(&j).unwrap(), m);
    }

    #[test]
    fn meta_fields_default_parse_and_refuse() {
        assert_eq!(Meta::from_request(&json!({"op": "vad"})).unwrap(), Meta { class: Class::Batch, deadline_s: None, guest: None });
        let m = Meta::from_request(&json!({"class": "interactive", "deadline_s": 2.5, "guest": "spirivia-dictation"})).unwrap();
        assert_eq!(m, Meta { class: Class::Interactive, deadline_s: Some(2.5), guest: Some("spirivia-dictation".into()) });
        assert_eq!(Meta::from_request(&json!({"class": "batch"})).unwrap().class, Class::Batch);
        for bad in [json!({"class": "urgent"}), json!({"class": 1}), json!({"deadline_s": 0}), json!({"deadline_s": -1.0}), json!({"deadline_s": "5"}),
                    json!({"guest": ""}), json!({"guest": "Hypo DJ"}), json!({"guest": "x".repeat(65)}), json!({"guest": 3})] {
            assert!(Meta::from_request(&bad).is_err(), "{bad}");
        }
        // apply writes only what differs from absent, and reads back the same
        let mut j = json!({"op": "vad"});
        Meta::default().apply(&mut j);
        assert_eq!(j, json!({"op": "vad"}));
        m.apply(&mut j);
        assert_eq!(Meta::from_request(&j).unwrap(), m);
    }

    #[test]
    fn transcribe_request_without_new_fields_is_the_old_request() {
        let r = TranscribeRequest { windows: vec![(0, 16000), (16000, 32000)], ..Default::default() };
        assert_eq!(r.json("job1"), json!({"op": "transcribe", "job": "job1", "lang": "auto", "decode": "whisperx_default", "windows": [[0, 16000], [16000, 32000]]}));
        let p = TranscribeRequest { prompt: Some("gpud".into()), clip: true, lang: Some("pt".into()), meta: Meta { class: Class::Interactive, ..Default::default() }, ..r };
        let j = p.json("");
        assert_eq!((j["prompt"].as_str(), j["encode"].as_str(), j["lang"].as_str(), j["class"].as_str()), (Some("gpud"), Some("clip"), Some("pt"), Some("interactive")));
    }

    #[test]
    fn capabilities_absent_is_empty() {
        let c: Capabilities = serde_json::from_value(json!({"ops": ["warm"], "fields": ["prompt"]})).unwrap();
        assert_eq!((c.ops, c.fields, c.models.len()), (vec!["warm".to_string()], vec!["prompt".to_string()], 0));
        assert_eq!(serde_json::from_value::<Capabilities>(Value::Null).unwrap_or_default(), Capabilities::default());
    }

    #[test]
    fn window_part_parses() {
        let w: WindowText = serde_json::from_value(json!({"type": "part", "index": 1, "of": 2, "window": [5, 9], "tokens": [1, 2], "text": " hi", "score": -0.5, "avg_logprob": -0.2,
            "compression_ratio": 1.1, "temperature": 0.0, "lang": "pt", "cost": {"cpu_s": 0.5, "gpu_s": 0.25}})).unwrap();
        assert_eq!((w.index, w.window, w.text.as_str(), w.lang.as_str(), w.cost), (1, (5, 9), " hi", "pt", Cost { cpu_s: 0.5, gpu_s: 0.25 }));
    }

    #[test]
    fn speak_request_shape_and_checks() {
        let r: SpeakRequest = serde_json::from_value(json!({"model": "m", "text": "Hello.", "voice": "v", "lang": "en-us"})).unwrap();
        assert_eq!((r.speed, r.format, r.seed), (1.0, AudioFormat::F32, 0));
        assert!(r.validate().is_ok());
        assert!(SpeakRequest { phonemes: Some("x".into()), ..r.clone() }.validate().is_err(), "text and phonemes");
        assert!(SpeakRequest { text: None, ..r.clone() }.validate().is_err(), "neither");
        assert!(SpeakRequest { text: Some(" \n".into()), ..r.clone() }.validate().is_err());
        assert!(SpeakRequest { speed: 0.4, ..r.clone() }.validate().is_err());
        assert!(SpeakRequest { speed: f32::NAN, ..r.clone() }.validate().is_err());
        assert!(SpeakRequest { voice: String::new(), ..r.clone() }.validate().is_err());
        let s: SpeakRequest = serde_json::from_value(json!({"model": "m", "phonemes": "hˈɛloʊ", "voice": "v", "lang": "en-us", "format": "s16", "speed": 1.2, "seed": 9})).unwrap();
        assert_eq!((s.format, s.seed), (AudioFormat::S16, 9));
        assert!(serde_json::to_value(&s).unwrap().get("text").is_none());
    }

    #[test]
    fn audio_formats_round_trip() {
        let v = [0.0f32, 0.5, -1.0, 1.5, -0.25];
        assert_eq!(AudioFormat::F32.decode(&AudioFormat::F32.encode(&v)), v.to_vec());
        let b = AudioFormat::S16.encode(&v);
        assert_eq!(b.len(), 10);
        assert_eq!(i16::from_le_bytes([b[6], b[7]]), 32767, "clamped");
        let back = AudioFormat::S16.decode(&b);
        assert!((back[1] - 0.5).abs() < 1e-4 && back[2] == -1.0);
    }

    #[test]
    fn fail_frames_round_trip() {
        for f in [Fail::Busy { retry_after_s: 30, why: "memory".into() }, Fail::Paused, Fail::DeviceLost, Fail::Cancelled, Fail::Input("bad".into()), Fail::Unavailable("no device".into()), Fail::Internal("unit".into())] {
            let back = Fail::from_json(&f.json());
            match (&f, &back) { (Fail::Paused | Fail::DeviceLost | Fail::Cancelled, _) => assert_eq!(f.kind(), back.kind()), _ => assert_eq!(f, back) }
        }
    }

    #[test]
    fn busy_fractional_wait_rounds_up() {
        let f = |v: Value| Fail::from_json(&json!({"type": "error", "kind": "busy", "retry_after_s": v, "message": ""}));
        assert_eq!(f(json!(0.01)), Fail::Busy { retry_after_s: 1, why: String::new() });
        assert_eq!(f(json!(30)), Fail::Busy { retry_after_s: 30, why: String::new() });
        assert_eq!(f(Value::Null), Fail::Busy { retry_after_s: 5, why: String::new() });
    }

    /// A worker that holds a request: `waiting` frames, then the answer. The callback hears each
    /// frame, the call returns the answer; without a callback the frames are skipped.
    #[cfg(unix)]
    #[test]
    fn waiting_frames_reach_the_callback_and_never_end_a_call() {
        use std::sync::{Arc, Mutex};
        let d = std::env::temp_dir().join(format!("gpud-client-wait-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let p = d.join("s.sock");
        let l = spirivia_ipc::LocalListener::bind(&p).unwrap();
        let server = std::thread::spawn(move || {
            for _ in 0..2 {
                let mut s = l.accept().unwrap();
                let (h, _) = read_frame(&mut s).unwrap();
                assert_eq!(h["frames"], json!(["waiting"]), "the client asks for waiting frames");
                write_frame(&mut s, &json!({"type": "hello", "version": PROTOCOL, "capabilities": {"frames": ["waiting"]}}), &[]).unwrap();
                let (_, _) = read_frame(&mut s).unwrap();
                write_frame(&mut s, &json!({"type": "waiting", "reason": "memory PSI 23.2 in your apps", "waited_s": 0.0}), &[]).unwrap();
                write_frame(&mut s, &json!({"type": "waiting", "reason": "memory PSI 23.2 in your apps", "waited_s": 1.0, "estimate_s": 2.5}), &[]).unwrap();
                write_frame(&mut s, &json!({"type": "waiting", "reason": 7}), &[]).unwrap();
                write_frame(&mut s, &json!({"type": "done", "windows": [[0, 16000]], "backend": "b", "cost": {"cpu_s": 0.1, "gpu_s": 0.2}}), &[]).unwrap();
            }
        });
        let heard: Arc<Mutex<Vec<Waiting>>> = Arc::default();
        let mut c = Client::connect(&p).unwrap();
        assert_eq!(c.capabilities().frames, vec!["waiting".to_string()]);
        let h = heard.clone();
        c.on_waiting(move |w| h.lock().unwrap().push(w.clone()));
        let v = c.vad(&[0.0; 16], "", &Meta::default()).unwrap();
        assert_eq!(v.windows, vec![(0, 16000)]);
        let heard = heard.lock().unwrap().clone();
        assert_eq!(heard.len(), 3);
        assert_eq!((heard[0].reason.as_str(), heard[1].estimate_s), ("memory PSI 23.2 in your apps", Some(2.5)));
        assert_eq!(heard[2].reason, "7", "an unreadable waiting frame still reads as held");
        // no callback: skipped
        let mut c = Client::connect(&p).unwrap();
        assert_eq!(c.vad(&[0.0; 16], "", &Meta::default()).unwrap().backend, "b");
        server.join().unwrap();
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn unknown_fail_kind_is_not_input() {
        // a newer worker's kind is its own failure, never the caller's bad input
        let f = Fail::from_json(&json!({"type": "error", "kind": "overheated", "message": "x"}));
        assert_eq!(f, Fail::Internal("overheated: x".into()));
    }
}
