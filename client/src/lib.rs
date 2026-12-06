//! Client of `spirivia-gpud`, Spirivia's GPU worker: the wire protocol's frames and shared types, and
//! a blocking client over its Unix socket. std, serde and serde_json only: no Vulkan, no models, so a
//! program that only asks the worker for work (jobsd, spirivia-embed, hypodj) links nothing of the
//! runtime. The worker (`spirivia-infer`'s serve.rs) uses these same definitions. The contract is in
//! docs/design.md, "Wire protocol".

use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Value, json};
use std::io::{Read, Write};
use spirivia_paths::platform::UnixStream;
use std::path::{Path, PathBuf};
use std::time::Duration;

/// The `hello` version both sides must speak; another version is refused, not guessed.
pub const PROTOCOL: u64 = 1;
/// Largest JSON or binary part of one frame.
pub const MAX_FRAME: usize = 1 << 30;
/// The text model `generate` runs.
pub const GRANITE_LM: &str = "granite-4.2-3b";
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
    let mut head = [0u8; 8];
    r.read_exact(&mut head)?;
    let jl = u32::from_le_bytes(head[..4].try_into().unwrap()) as usize;
    let bl = u32::from_le_bytes(head[4..].try_into().unwrap()) as usize;
    if jl > MAX_FRAME || bl > MAX_FRAME { return Err(std::io::Error::other("frame too large")); }
    let mut js = vec![0u8; jl];
    r.read_exact(&mut js)?;
    let mut bin = vec![0u8; bl];
    r.read_exact(&mut bin)?;
    let j = serde_json::from_slice(&js).map_err(std::io::Error::other)?;
    Ok((j, bin))
}

pub fn f32s(b: &[u8]) -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() }
pub fn f32_bytes(v: &[f32]) -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() }

/// $SPIRIVIA_GPU_SOCKET, else $XDG_RUNTIME_DIR/spirivia/gpu.sock (the Nix module's socket unit, which
/// starts the worker on the first connection).
pub fn default_socket() -> PathBuf {
    if let Some(p) = std::env::var_os("SPIRIVIA_GPU_SOCKET") { return PathBuf::from(p); }
    spirivia_paths::paths::runtime_dir().join("spirivia/gpu.sock")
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
    /// No room now (memory, queue length, a slice over budget): retry after `retry_after_s`.
    Busy { retry_after_s: u64, why: String },
    /// The caller's job is paused; its work waits, new work is refused.
    Paused,
    /// The GPU device was lost: the worker exits (75) and systemd restarts it; retry.
    DeviceLost,
    /// The job was cancelled (or the request dropped).
    Cancelled,
    /// The request is malformed or names something the worker does not have; retrying will not help.
    Input(String),
}

impl Fail {
    pub fn kind(&self) -> &'static str {
        match self { Fail::Busy { .. } => "busy", Fail::Paused => "paused", Fail::DeviceLost => "device_lost", Fail::Cancelled => "cancelled", Fail::Input(_) => "input" }
    }
    pub fn json(&self) -> Value {
        match self {
            Fail::Busy { retry_after_s, why } => json!({"type": "error", "kind": "busy", "retry_after_s": retry_after_s, "message": why}),
            Fail::Paused => json!({"type": "error", "kind": "paused", "message": "the job is paused"}),
            Fail::DeviceLost => json!({"type": "error", "kind": "device_lost", "message": "the GPU device was lost; the worker restarts, retry by window"}),
            Fail::Cancelled => json!({"type": "error", "kind": "cancelled", "message": "the job was cancelled"}),
            Fail::Input(m) => json!({"type": "error", "kind": "input", "message": m}),
        }
    }
    pub fn from_json(v: &Value) -> Fail {
        let msg = v["message"].as_str().unwrap_or("").to_string();
        match v["kind"].as_str() {
            Some("busy") => Fail::Busy { retry_after_s: v["retry_after_s"].as_u64().unwrap_or(5), why: msg },
            Some("paused") => Fail::Paused,
            Some("device_lost") => Fail::DeviceLost,
            Some("cancelled") => Fail::Cancelled,
            _ => Fail::Input(msg),
        }
    }
}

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
}

impl GenerateRequest {
    /// Greedy chat generation of at most 256 tokens.
    pub fn chat(model: &str, messages: Vec<Message>) -> GenerateRequest {
        GenerateRequest { model: model.into(), messages: Some(messages), prompt: None, max_tokens: d_max_tokens(), temperature: 0.0, top_k: 0, top_p: 1.0, seed: 0, stop: Vec::new() }
    }
    /// Greedy generation after a raw prompt.
    pub fn raw(model: &str, prompt: &str) -> GenerateRequest {
        GenerateRequest { messages: None, prompt: Some(prompt.into()), ..GenerateRequest::chat(model, Vec::new()) }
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
pub struct Client { s: UnixStream }

impl Client {
    /// `default_socket()`.
    pub fn connect_default() -> Result<Client, Error> { Client::connect(&default_socket()) }

    pub fn connect(p: &Path) -> Result<Client, Error> { Client::connect_timeout(p, None) }

    /// `connect` with a read timeout already in force for the hello, so a caller that must not block
    /// (a service polling the worker) is bounded even when the connection starts the worker.
    pub fn connect_timeout(p: &Path, t: Option<Duration>) -> Result<Client, Error> {
        let mut s = UnixStream::connect(p)?;
        s.set_read_timeout(t)?;
        write_frame(&mut s, &json!({"op": "hello", "version": PROTOCOL}), &[])?;
        let (h, _) = read_frame(&mut s)?;
        if h["type"] != "hello" { return Err(Error::Worker(Fail::from_json(&h))); }
        Ok(Client { s })
    }

    /// A read timeout for every reply (None: wait as long as the work takes).
    pub fn set_timeout(&mut self, t: Option<Duration>) -> Result<(), Error> { Ok(self.s.set_read_timeout(t)?) }

    /// Send one request; skip `part` frames; the `done` (or other final) frame and its binary part.
    pub fn call(&mut self, j: Value, bin: &[u8]) -> Result<(Value, Vec<u8>), Error> {
        write_frame(&mut self.s, &j, bin)?;
        loop {
            let (r, b) = read_frame(&mut self.s)?;
            match r["type"].as_str() {
                Some("part") => continue,
                Some("error") => return Err(Error::Worker(Fail::from_json(&r))),
                _ => return Ok((r, b)),
            }
        }
    }

    /// Text generation (`generate`), charged to `job` ("" for none).
    pub fn generate(&mut self, req: &GenerateRequest, job: &str) -> Result<GenerateReply, Error> {
        req.validate().map_err(|e| Error::Worker(Fail::Input(e)))?;
        let mut j = serde_json::to_value(req).map_err(|e| Error::Protocol(e.to_string()))?;
        j["op"] = json!("generate");
        j["job"] = json!(job);
        let (d, _) = self.call(j, &[])?;
        serde_json::from_value(d).map_err(|e| Error::Protocol(format!("generate reply: {e}")))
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

    /// whisperx's VAD windows (sample offsets) of 16 kHz mono audio; plus the Backend stamp and the
    /// request's cost (cpu_s, gpu_s).
    pub fn vad(&mut self, audio: &[f32]) -> Result<(Vec<(u64, u64)>, String, f64, f64), Error> {
        let (d, _) = self.call(json!({"op": "vad", "job": ""}), &f32_bytes(audio))?;
        let w = d["windows"].as_array().ok_or_else(|| Error::Protocol("vad: no windows in the reply".into()))?
            .iter().map(|p| (p[0].as_u64().unwrap_or(0), p[1].as_u64().unwrap_or(0))).collect();
        Ok((w, d["backend"].as_str().unwrap_or("").into(), d["cost"]["cpu_s"].as_f64().unwrap_or(0.0), d["cost"]["gpu_s"].as_f64().unwrap_or(0.0)))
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
        for f in [Fail::Busy { retry_after_s: 30, why: "memory".into() }, Fail::Paused, Fail::DeviceLost, Fail::Cancelled, Fail::Input("bad".into())] {
            let back = Fail::from_json(&f.json());
            match (&f, &back) { (Fail::Paused | Fail::DeviceLost | Fail::Cancelled, _) => assert_eq!(f.kind(), back.kind()), _ => assert_eq!(f, back) }
        }
    }
}
