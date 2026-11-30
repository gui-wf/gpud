//! Rust client of spirivia-gpud (spirivia-embed, jobsd's status, cancel and pause forwarding).

use crate::serve::{default_socket, f32s, read_frame, write_frame, PROTOCOL};
use crate::Error;
use serde_json::{json, Value};
use std::os::unix::net::UnixStream;
use std::path::Path;

pub struct Client { s: UnixStream }

#[derive(Debug, Clone, Default)]
pub struct WorkerStatus { pub resident_mb: u64, pub loaded: Vec<String>, pub queued: u64, pub attributed_cpu_s: f64, pub attributed_gpu_s: f64, pub pid: u32 }

/// A worker's answer that is not a result.
fn fail(v: &Value) -> Error {
    match v["kind"].as_str() {
        Some("device_lost") => Error::DeviceLost,
        _ => Error::Input(format!("{}: {}", v["kind"].as_str().unwrap_or("error"), v["message"].as_str().unwrap_or(""))),
    }
}

impl Client {
    /// $SPIRIVIA_GPU_SOCKET, else $XDG_RUNTIME_DIR/spirivia/gpu.sock (socket-activated).
    pub fn connect_default() -> Result<Client, Error> { Client::connect(&default_socket()) }

    pub fn connect(p: &Path) -> Result<Client, Error> {
        let mut s = UnixStream::connect(p)?;
        write_frame(&mut s, &json!({"op": "hello", "version": PROTOCOL}), &[])?;
        let (h, _) = read_frame(&mut s)?;
        if h["type"] != "hello" { return Err(fail(&h)); }
        Ok(Client { s })
    }

    fn call(&mut self, j: Value, bin: &[u8]) -> Result<(Value, Vec<u8>), Error> {
        write_frame(&mut self.s, &j, bin)?;
        loop {
            let (r, b) = read_frame(&mut self.s)?;
            match r["type"].as_str() {
                Some("part") => continue,
                Some("error") => return Err(fail(&r)),
                _ => return Ok((r, b)),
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

impl Client {
    /// whisperx's VAD windows (sample offsets) of 16 kHz mono audio; plus the Backend stamp and the
    /// request's cost (cpu_s, gpu_s).
    pub fn vad(&mut self, audio: &[f32]) -> Result<(Vec<(u64, u64)>, String, f64, f64), Error> {
        let b: Vec<u8> = audio.iter().flat_map(|x| x.to_le_bytes()).collect();
        let (d, _) = self.call(json!({"op": "vad", "job": ""}), &b)?;
        let w = d["windows"].as_array().ok_or_else(|| Error::Input("vad: no windows in the reply".into()))?
            .iter().map(|p| (p[0].as_u64().unwrap_or(0), p[1].as_u64().unwrap_or(0))).collect();
        Ok((w, d["backend"].as_str().unwrap_or("").into(), d["cost"]["cpu_s"].as_f64().unwrap_or(0.0), d["cost"]["gpu_s"].as_f64().unwrap_or(0.0)))
    }
}
