//! spirivia-infer: Spirivia's own Vulkan inference runtime (core).
//!
//! `vk` is the device layer (RADV compute queue, residence, pipelines and binaries, recording,
//! timestamps); `plan` builds static programs over the kernel library (arena, byte-range barriers,
//! slices bounded by measured GPU time, buckets); `backend` is the identity of everything that decides
//! a result's bits; `blob` is the pack-time tiled weight format; `probe` is the warm-up behaviour
//! battery; `oracle` is the f64 reference of every kernel used by T0 and the battery.

pub mod backend;
pub mod blob;
pub mod schedule;
pub mod tune;
pub mod caps;
pub mod emu;
pub mod json_schema;
pub mod models;
pub mod onnx;
pub mod oracle;
pub mod ops;
pub mod plan;
pub mod probe;
pub mod serve;
pub mod torchzip;
pub mod client;
pub mod vk;

pub use backend::Backend;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("no usable Vulkan device: {0}")]
    NoDevice(String),
    #[error("vulkan: {0}")]
    Vulkan(String),
    #[error("device lost")]
    DeviceLost,
    #[error("out of memory: needed {needed_mb} MiB, free {free_mb} MiB")]
    Memory { needed_mb: u64, free_mb: u64 },
    #[error("bad input: {0}")]
    Input(String),
    #[error("plan: {0}")]
    Plan(String),
    #[error("slice over budget: {0}")]
    SliceBudget(String),
    #[error("weights blob: {0}")]
    Blob(String),
    #[error("behaviour probe mismatch under an unchanged Backend: {0}")]
    ProbeMismatch(String),
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
}

/// f32 -> f16 bits, round to nearest even (the `half` crate implements IEEE RTE).
pub fn f16_bits(x: f32) -> u16 { half::f16::from_f32(x).to_bits() }
pub fn f16_val(b: u16) -> f32 { half::f16::from_bits(b).to_f32() }
