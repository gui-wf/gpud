//! Caps: the device as domain facts, parsed once in `Device::open`. No Vulkan type leaves this module's
//! callers' view: schedules, the tuner and Backend read these values, nothing writes them after open.
//!
//! The refusal floor is small (Vulkan 1.3, a compute queue with timestamps, f16 and int8 storage and
//! arithmetic, RTE for f16 and f32, push descriptors, maintenance5). Everything else is a tier:
//! - no `VK_KHR_pipeline_binary`: `Isa::DriverBuild`, the driver build stands in for the ISA in Backend;
//! - no denorm preserve: the NoDenorm SPIR-V flavor; no float_controls2 as well: the Portable flavor;
//! - no subgroup size control: kernels run their shared-memory realizations (gemv_rows HW = 0);
//! - no executable properties: the subgroup recorded is the required one.
//!
//! Three facts are measured or derived rather than tiered: the per-submission ceiling (`Ceiling`, from
//! whether the device can drive a display), the storage-buffer offset alignment every binding offset
//! must meet, how the device evaluates `fma` (`Fma`, probed at open by running the Exact kernels), and
//! whether its compiler keeps the f16 store's two roundings (`F16Store`, probed the same way when a
//! pipeline first needs it).
//!
//! `SPIRIVIA_CAPS_MASK` (comma list: `no-coopmat`, `sg=N`, `nodenorm`, `portable`, `no-binary`) removes
//! capabilities from the real ones, so the lesser realizations run on hardware that has the greater.

/// SPIR-V float-controls flavor of every module on this device (index into `Kernel::spirv_of`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Flavor {
    /// RTE, denorm preserve, FPFastMathDefault none (the 860M, today's modules).
    Strict = 0,
    /// Strict without DenormPreserve (lavapipe): the device flushes denormals.
    NoDenorm = 1,
    /// RTE only, NoContraction on `precise` values (no float_controls2).
    Portable = 2,
}

/// The longest one submission may keep the device busy. A device that can drive a display runs each
/// submission on a kernel ring whose hang timeout resets the GPU (and the desktop with it): the 860M
/// tripped the amdgpu ring timeout on one long submission while scanning out the screen. So the
/// ceiling is a property of the device, not a constant: `Display` for a device with a display engine
/// (a DRM primary node, or a hardware device that does not report one), `None` for a CPU device, which
/// has no ring, no watchdog and no screen to freeze.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Ceiling {
    /// at most `ms` of device time per submission; a measured submission above it is an error
    Display { ms: f64 },
    /// no device-side limit (a CPU device: a long submission only takes CPU time)
    None,
}

impl Ceiling {
    /// The ceiling of a device that can drive a display (Guilherme's GPU safety rule).
    pub const DISPLAY: Ceiling = Ceiling::Display { ms: crate::plan::HARD_SLICE_MS };
    pub fn ms(&self) -> Option<f64> { match self { Ceiling::Display { ms } => Some(*ms), Ceiling::None => None } }
    /// Whether a submission measured at `ms` stays within the ceiling.
    pub fn admits(&self, ms: f64) -> bool { self.ms().is_none_or(|c| ms <= c) }
}

/// How the device evaluates GLSL.std.450 `Fma`. SPIR-V does not require it fused ("the precision of
/// fma can differ from the precision of the expression a * b + c"), so it is measured at open: the
/// Exact kernels (gemm_fma, gemv_rows) run an input whose fused and split results differ. It enters
/// the device key and Backend, and `emu` models both.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Fma {
    /// one rounding (RADV: v_fma_f32)
    Fused,
    /// a rounded product, then a rounded add (lavapipe: NIR splits ffma32 into fmul + fadd)
    Split,
}

/// The last epilogue op before an f16 store: the op a compiler can fold the f32 -> f16 conversion into.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Last {
    /// y = acc * alpha (no bias, no residual)
    Mul = 0,
    /// y = acc * alpha + bias
    Bias = 1,
    /// ... + residual read as f16
    Res16 = 2,
    /// ... + residual read as f32
    Res32 = 3,
}

impl Last {
    pub const ALL: [Last; 4] = [Last::Mul, Last::Bias, Last::Res16, Last::Res32];
    /// The last op of an epilogue, or None when it is an activation (not probed).
    pub fn of(act: u32, bias: bool, res: bool, res_first: bool, res_f32: bool) -> Option<Last> {
        if res && (!res_first || act == 0) { return Some(if res_f32 { Last::Res32 } else { Last::Res16 }); }
        if act != 0 { return None; }
        Some(if bias { Last::Bias } else { Last::Mul })
    }
}

/// Where a hardware f32 -> f16 convert fused with the op before it, per Exact kernel: bit `l` (a `Last`)
/// set means the probe read one rounding there.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct F16Fuses { pub gemm: u8, pub gemv: u8 }

impl F16Fuses {
    pub const ALL: F16Fuses = F16Fuses { gemm: 0xf, gemv: 0xf };
    pub const NONE: F16Fuses = F16Fuses { gemm: 0, gemv: 0 };
    pub fn fuses(&self, gemv: bool, l: Last) -> bool { (if gemv { self.gemv } else { self.gemm }) & (1 << l as u8) != 0 }
}

/// Which f32 -> f16 store the Exact kernels (gemm_fma, gemv_rows) use. SPIR-V rounds the last f32 op
/// and then the conversion; RADV's compiler (ACO) folds the op whose only use is the conversion into one
/// v_fma_mix*_f16, a single rounding, which differs where the f32 result lands on an f16 tie the exact
/// result is not on. Whether a compiler does that is measured on the device (`probe::f16_fuses`): the
/// kernel runs a candidate store after the given `Last` on an input whose two roundings and one
/// rounding differ. Per (kernel, last op) the store is the first the probe measured exact: the plain
/// hardware convert (F16_CVT 2), the convert behind an integer fence (4), else the integer RTE
/// conversion (1, kernels/store_f16.glsl, exact by construction). An activation last is never probed and
/// always takes the integer path.
///
/// Each entry is measured the first time a pipeline needs it (`Device::pipeline`), so a device open pays
/// only for the stores its programs use (probing all 8 at open cost 0.3 CPU-s on the 860M, MEASURED).
/// With a cache dir the answer is stored in the tuning store under the device key (driver version
/// included) and the kernel source hash, so later processes skip the probe's pipeline compiles.
/// `None`: not needed yet. The choice reaches Backend as each pipeline's resolved F16_CVT constant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct F16Store { pub gemm: [Option<u32>; 4], pub gemv: [Option<u32>; 4] }

impl F16Store {
    pub fn get(&self, gemv: bool, l: Last) -> Option<u32> { if gemv { self.gemv[l as usize] } else { self.gemm[l as usize] } }
    pub fn set(&mut self, gemv: bool, l: Last, cvt: u32) { if gemv { self.gemv[l as usize] = Some(cvt) } else { self.gemm[l as usize] = Some(cvt) } }
    /// For a pipeline of `kernel` with entries `e`: the F16_CVT id and the (kernel is gemv, last op) the
    /// device must decide, when it stores f16 and its F16_CVT is the device-decided 0 (an f32 output keeps
    /// the 0, so nothing is probed for it). `last` None: an activation last.
    pub fn wants(kernel: crate::vk::Kernel, e: &[(u32, u32)]) -> Option<(u32, bool, Option<Last>)> {
        use crate::vk::{GemmFmaSpec, GemvRowsSpec, Kernel};
        match kernel {
            Kernel::GemvRows => {
                let s = GemvRowsSpec::from_entries(e);
                (s.F16_CVT == 0 && !s.OUT_F32).then(|| (13, true, Last::of(s.ACT, s.HAS_BIAS, s.HAS_RES, s.RES_FIRST, s.RES_F32)))
            }
            Kernel::GemmFma => {
                let s = GemmFmaSpec::from_entries(e);
                (s.F16_CVT == 0 && !s.OUT_F32).then(|| (12, false, Last::of(s.ACT, s.HAS_BIAS, s.HAS_RES, s.RES_FIRST, s.RES_F32)))
            }
            _ => None,
        }
    }
    /// The entries with constant `id` set to `v`.
    pub fn with(e: &[(u32, u32)], id: u32, v: u32) -> Vec<(u32, u32)> {
        let mut out: Vec<(u32, u32)> = e.iter().map(|&(i, x)| (i, if i == id { v } else { x })).collect();
        if !e.iter().any(|x| x.0 == id) { out.push((id, v)); }
        out
    }
}

/// What stands for the machine code in Backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Isa { Binary, DriverBuild }

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Vendor { Amd, Nvidia, Intel, Qualcomm, Arm, Apple, Cpu, Other }

impl Vendor {
    pub fn from_pci(v: u32, cpu: bool) -> Vendor {
        if cpu { return Vendor::Cpu; }
        match v { 0x1002 => Vendor::Amd, 0x10de => Vendor::Nvidia, 0x8086 => Vendor::Intel, 0x5143 => Vendor::Qualcomm, 0x13b5 => Vendor::Arm, 0x106b => Vendor::Apple, _ => Vendor::Other }
    }
}

/// One subgroup-scope cooperative-matrix entry (component types as Vulkan's raw enum values).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct MmaShape { pub m: u32, pub n: u32, pub k: u32, pub a: i32, pub b: i32, pub c: i32, pub r: i32 }

/// The shape the K1 kernels are written for: 16x16x16, f16 x f16 -> f32 (VkComponentTypeKHR 0 = f16, 1 = f32).
pub const MMA_K1: MmaShape = MmaShape { m: 16, n: 16, k: 16, a: 0, b: 0, c: 1, r: 1 };

#[derive(Clone, Debug, PartialEq)]
pub struct Caps {
    pub vendor: Vendor,
    pub pci: (u32, u32),
    pub driver_id: u32,
    pub driver_version: u32,
    pub driver_info: String,
    pub pipeline_cache_uuid: [u8; 16],
    pub flavor: Flavor,
    pub isa: Isa,
    /// subgroup sizes the device can run compute at; `can_require` false: only `default`
    pub sg_min: u32,
    pub sg_max: u32,
    pub sg_default: u32,
    pub sg_can_require: bool,
    pub mma: Vec<MmaShape>,
    pub dot8_accel: bool,
    pub shared_bytes: u64,
    pub max_invocations: u32,
    pub exec_props: bool,
    /// maxComputeWorkgroupSubgroups: a pipeline requiring subgroup size S runs at most S * this invocations
    pub max_wg_subgroups: u32,
    /// minStorageBufferOffsetAlignment: every storage binding offset is a multiple of it
    pub storage_align: u64,
    pub ceiling: Ceiling,
    /// measured at open (`Fused` until then)
    pub fma: Fma,
    /// measured per entry when a pipeline first needs it
    pub f16_store: F16Store,
}

impl Caps {
    /// The hardware subgroup sizes a pipeline may require here, smallest first.
    pub fn subgroup_sizes(&self) -> Vec<u32> {
        if !self.sg_can_require { return vec![]; }
        let mut v = Vec::new();
        let mut s = self.sg_min.max(1);
        while s <= self.sg_max { v.push(s); s *= 2; }
        v
    }
    pub fn can_require(&self, sg: u32) -> bool { self.subgroup_sizes().contains(&sg) }
    pub fn has_k1(&self) -> bool { self.mma.contains(&MMA_K1) }

    /// Apply a `SPIRIVIA_CAPS_MASK` value.
    pub fn masked(mut self, mask: &str) -> Result<Caps, String> {
        for t in mask.split(',').map(str::trim).filter(|t| !t.is_empty()) {
            match t {
                "no-coopmat" => self.mma.clear(),
                "nodenorm" => self.flavor = self.flavor.max(Flavor::NoDenorm),
                "portable" => self.flavor = Flavor::Portable,
                "no-binary" => self.isa = Isa::DriverBuild,
                "no-sg-control" => self.sg_can_require = false,
                _ if t.starts_with("sg=") => {
                    let n: u32 = t[3..].parse().map_err(|_| format!("caps mask {t}"))?;
                    if n < self.sg_min || n > self.sg_max { return Err(format!("caps mask {t}: device runs {}..={}", self.sg_min, self.sg_max)); }
                    self.sg_max = n;
                    self.sg_min = self.sg_min.min(n);
                }
                _ => return Err(format!("unknown caps mask token {t}")),
            }
        }
        Ok(self)
    }

    /// Key of this device for tuning records and shipped tables: vendor:device, driver id, driver version.
    /// A split fma is appended (the fused default keeps the keys records were stored under).
    pub fn device_key(&self) -> String {
        let fma = if self.fma == Fma::Split { "-FmaSplit" } else { "" };
        format!("{:04x}-{:04x}-{}-{:08x}-{:?}{fma}", self.pci.0, self.pci.1, self.driver_id, self.driver_version, self.flavor)
    }

    /// The float environment the Exact kernels run under here (what `emu` must model).
    pub fn float_env(&self) -> crate::emu::FloatEnv {
        let e = if self.flavor == Flavor::Strict { crate::emu::FloatEnv::PRESERVE } else { crate::emu::FloatEnv::FLUSH };
        e.with_fma(self.fma)
    }

    /// What Backend digests in place of the pipeline binaries when there are none.
    pub fn driver_build_witness(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(b"driver-build");
        h.update(&self.driver_id.to_le_bytes());
        h.update(&self.driver_version.to_le_bytes());
        h.update(self.driver_info.as_bytes());
        h.update(&self.pipeline_cache_uuid);
        *h.finalize().as_bytes()
    }
}
