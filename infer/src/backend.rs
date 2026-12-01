//! The identity of everything that decides a result's bits. Single source: callers cannot build one,
//! only receive it from the engine (or the bench/verify binary), and the lab puts it into its stage keys.
//!
//! digest = blake3 over, each length-prefixed: the runtime crate rev (blake3 of the crate's own
//! sources, computed by build.rs, so it holds outside git), the weights address (blob index hash), the
//! Precision, the decode options, and per pipeline used (sorted, deduplicated): kernel name, SPIR-V
//! hash, specialization constants, required/read-back subgroup size and the pipeline binaries
//! captured through VK_KHR_pipeline_binary (the GPU ISA), then the measured fma behaviour (`caps::Fma`:
//! a CPU device's JIT decides it from the host CPU, which no driver build witness names). The measured
//! f16 store (`caps::F16Store`) enters as each gemm_fma / gemv_rows pipeline's resolved F16_CVT. PCI
//! vendor:device and driver id are a belt.

use crate::vk::{DeviceFacts, Pipeline};

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Backend {
    runtime: String,
    digest: [u8; 32],
    device: (u32, u32, u32),
}

pub const SRC_HASH: &str = env!("SPIRIVIA_INFER_SRC_HASH");
pub const GIT_REV: &str = env!("SPIRIVIA_INFER_GIT_REV");

fn lp(h: &mut blake3::Hasher, b: &[u8]) { h.update(&(b.len() as u64).to_le_bytes()); h.update(b); }

impl Backend {
    /// Short stable text for record.json and the lab's `*_fp` strings.
    pub fn stamp(&self) -> String {
        let hex = blake3::Hash::from(self.digest).to_hex();
        format!("{}:{:04x}:{:04x}:{}:{}", self.runtime, self.device.0, self.device.1, self.device.2, &hex[..24])
    }
    pub fn digest(&self) -> [u8; 32] { self.digest }
    pub fn hex(&self) -> String { blake3::Hash::from(self.digest).to_hex().to_string() }

    pub fn derive(weights: &[u8], precision: &str, decode: &str, pipelines: &[&Pipeline], facts: &DeviceFacts) -> Backend {
        let mut h = blake3::Hasher::new();
        lp(&mut h, b"spirivia-infer backend v1");
        lp(&mut h, SRC_HASH.as_bytes());
        lp(&mut h, weights);
        lp(&mut h, precision.as_bytes());
        lp(&mut h, decode.as_bytes());
        let mut ps: Vec<(String, [u8; 32], Vec<(u32, u32)>, u32, [u8; 32])> = pipelines.iter()
            .map(|p| (p.kernel.name().to_string(), p.spirv_hash, p.spec.clone(), p.subgroup, p.binary_hash)).collect();
        ps.sort();
        ps.dedup();
        lp(&mut h, &(ps.len() as u64).to_le_bytes());
        for (name, sh, spec, sg, bh) in &ps {
            lp(&mut h, name.as_bytes());
            lp(&mut h, sh);
            let sb: Vec<u8> = spec.iter().flat_map(|(a, b)| a.to_le_bytes().into_iter().chain(b.to_le_bytes())).collect();
            lp(&mut h, &sb);
            lp(&mut h, &sg.to_le_bytes());
            lp(&mut h, bh);
        }
        lp(&mut h, format!("fma {:?}", facts.caps.fma).as_bytes());
        let dev = (facts.pci.0, facts.pci.1, facts.driver_id);
        lp(&mut h, &dev.0.to_le_bytes());
        lp(&mut h, &dev.1.to_le_bytes());
        lp(&mut h, &dev.2.to_le_bytes());
        Backend { runtime: format!("spirivia-vk/{}+{}", env!("CARGO_PKG_VERSION"), GIT_REV), digest: *h.finalize().as_bytes(), device: dev }
    }
}
