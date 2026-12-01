//! Shared by the device tests: every test opens the device under the Khronos validation layer with
//! synchronization validation (T7) and ends with `finish`, which fails on any validation message.
#![allow(dead_code)]
use spirivia_infer::plan::{Builder, Program, RunStats};
use spirivia_infer::vk::{Device, DeviceOptions};

pub fn open() -> Device {
    Device::open(DeviceOptions { validation: true, cache_dir: None }).expect("device")
}

pub fn open_cached(dir: &std::path::Path) -> Device {
    Device::open(DeviceOptions { validation: true, cache_dir: Some(dir.to_path_buf()) }).expect("device")
}

/// T7: no validation or synchronization message since open.
pub fn assert_no_validation_messages(dev: &Device) {
    let m = dev.take_messages();
    assert!(m.is_empty(), "validation messages:\n{}", m.join("\n"));
}

/// Build, calibrate (each op alone, then packed into slices), run once more, check slice times.
pub fn build_run(dev: &mut Device, b: Builder, fill: impl FnOnce(&mut Device, &Program)) -> (Program, RunStats) {
    let mut p = b.finish(dev).expect("plan");
    fill(dev, &p);
    let cal = p.calibrate(dev, spirivia_infer::plan::DEFAULT_SLICE_MS).expect("calibrate");
    let ceiling = dev.caps().ceiling;
    assert!(ceiling.admits(cal.max_slice_ms()), "slice {} ms over {ceiling:?}", cal.max_slice_ms());
    let st = p.run(dev).expect("run");
    assert!(ceiling.admits(st.max_slice_ms()), "slice {} ms over {ceiling:?}", st.max_slice_ms());
    eprintln!("gpu {:.3} ms, max slice {:.3} ms, {} slices, {} barriers", st.gpu_s * 1e3, st.max_slice_ms(), st.slices_s.len(), p.barriers);
    (p, st)
}

/// Deterministic generator (splitmix64): the same inputs every run.
pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> u64 { self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15); let mut z = self.0; z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9); z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb); z ^ (z >> 31) }
    pub fn unif(&mut self) -> f64 { (self.next() >> 11) as f64 / (1u64 << 53) as f64 }
    pub fn sym(&mut self, a: f64) -> f64 { (self.unif() * 2.0 - 1.0) * a }
    pub fn normal(&mut self) -> f64 { let u = self.unif().max(1e-300); let v = self.unif(); (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos() }
}

pub fn f16s(v: &[f32]) -> Vec<u8> { v.iter().flat_map(|x| spirivia_infer::f16_bits(*x).to_le_bytes()).collect() }
pub fn f32s(v: &[f32]) -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() }
pub fn u32s(v: &[u32]) -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() }
pub fn as_f16(b: &[u8]) -> Vec<f32> { b.chunks(2).map(|c| spirivia_infer::f16_val(u16::from_le_bytes([c[0], c[1]]))).collect() }
pub fn as_f32(b: &[u8]) -> Vec<f32> { b.chunks(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() }
pub fn as_u32(b: &[u8]) -> Vec<u32> { b.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() }
/// Round through f16 (what the device sees after upload).
pub fn rf16(v: &[f32]) -> Vec<f32> { v.iter().map(|x| spirivia_infer::f16_val(spirivia_infer::f16_bits(*x))).collect() }
pub mod w2v;
pub mod r293;
pub mod nem;
pub mod nem_emu;
pub mod nem_crc;
pub mod pk;
