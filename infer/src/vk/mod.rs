//! Raw Vulkan, private to the crate: device selection (the RADV compute-only queue family, global
//! priority LOW), memory residence chosen from the memory type table, buffers, pipelines with required
//! subgroup size, a VK_KHR_pipeline_binary capture and reload (the
//! binary bytes are what `Backend` digests), recording with push descriptors, byte-range barriers and
//! timestamp queries. One thread owns a `Device`.
#![allow(clippy::missing_safety_doc)]

mod binary;

use crate::Error;
use ash::vk;
use std::collections::HashMap;
use std::ffi::{c_void, CStr};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

include!(concat!(env!("OUT_DIR"), "/kernels.rs"));

/// Where a buffer lives, picked from the device's memory types at open.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Residence {
    /// Host-visible, coherent, not host-cached, not device-local: GTT. Weights, caches, arenas.
    Gtt,
    /// Device-local-only type: the VRAM domain (the 512 MiB carve-out). Only for a hot set the
    /// residence probe measured faster, within the budget minus the compositor reserve.
    Carveout,
    /// Mapped params written before each submit.
    Upload,
    /// Host-cached, read by the CPU.
    Readback,
}

fn vkerr(what: &str) -> impl Fn(vk::Result) -> Error + '_ {
    move |e| if e == vk::Result::ERROR_DEVICE_LOST { Error::DeviceLost } else { Error::Vulkan(format!("{what}: {e:?}")) }
}

#[derive(Clone, Debug)]
pub struct DeviceFacts {
    pub name: String,
    pub pci: (u32, u32),
    pub driver_id: u32,
    pub driver_version: u32,
    pub driver_info: String,
    pub device_uuid: [u8; 16],
    pub coopmat_f16: bool,
    pub subgroup_range: (u32, u32),
    pub queue_family: u32,
    pub global_priority_low: bool,
    pub timestamp_period_ns: f32,
    pub timestamp_bits: u32,
    pub memory_types: Vec<(u32, u32)>, // (flags, heap)
    pub residence_types: Vec<(Residence, u32)>,
    /// The capability tiers (src/caps.rs), after `SPIRIVIA_CAPS_MASK`.
    pub caps: crate::caps::Caps,
}

#[derive(Clone, Debug, Default)]
pub struct DeviceOptions {
    /// Khronos validation + synchronization validation; messages are collected (T7).
    pub validation: bool,
    /// Pipeline cache and pipeline-binary directory. None: in-memory only.
    pub cache_dir: Option<PathBuf>,
}

pub struct Buffer {
    pub residence: Residence,
    pub bytes: u64,
    pub(crate) buf: vk::Buffer,
    mem: vk::DeviceMemory,
    ptr: *mut u8,
    pub(crate) id: u64,
}

impl Buffer {
    pub fn mapped(&self) -> Option<&mut [u8]> {
        if self.ptr.is_null() { None } else { Some(unsafe { std::slice::from_raw_parts_mut(self.ptr, self.bytes as usize) }) }
    }
}

#[derive(Clone)]
pub struct Pipeline {
    pub kernel: Kernel,
    pub(crate) pipe: vk::Pipeline,
    pub(crate) layout: vk::PipelineLayout,
    /// blake3 over the pipeline binaries (keys and data) the driver produced: the GPU ISA.
    pub binary_hash: [u8; 32],
    /// Subgroup size read back from the executable properties.
    pub subgroup: u32,
    pub from_cache: bool,
    /// blake3 of the SPIR-V flavor it was built from.
    pub spirv_hash: [u8; 32],
    /// The specialization constants it was built with.
    pub spec: Vec<(u32, u32)>,
}

/// One recorded command buffer with its timestamp pair.
pub struct Recording {
    pub(crate) cmds: Vec<vk::CommandBuffer>,
    pub(crate) queries: vk::QueryPool,
    pub dispatches: usize,
    pub barriers: usize,
}

/// A non-owning reference to a buffer, for plans that bind buffers owned elsewhere (shared weights).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufRef { pub(crate) buf: vk::Buffer, pub bytes: u64, pub id: u64 }

/// A step for the recorder.
pub enum Step {
    Dispatch { pipeline: Pipeline, buffers: Vec<(vk::Buffer, u64, u64)>, push: Vec<u8>, groups: [u32; 3] },
    /// Byte ranges written before, visible to everything after; empty list: execution dependency only.
    Barrier(Vec<(vk::Buffer, u64, u64)>),
    /// End of a submit slice.
    Slice,
}

struct PipeKey { kernel: Kernel, entries: Vec<(u32, u32)>, subgroup: Option<u32> }

pub struct Device {
    _entry: ash::Entry,
    pub(crate) instance: ash::Instance,
    pub(crate) phys: vk::PhysicalDevice,
    pub(crate) dev: ash::Device,
    queue: vk::Queue,
    pool: vk::CommandPool,
    push_desc: ash::khr::push_descriptor::Device,
    exec_props: Option<ash::khr::pipeline_executable_properties::Device>,
    binfns: Option<binary::Fns>,
    debug: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    messages: Arc<Mutex<Vec<String>>>,
    facts: DeviceFacts,
    types: HashMap<Residence, u32>,
    cache_dir: Option<PathBuf>,
    pipelines: HashMap<Vec<u8>, Pipeline>,
    layouts: HashMap<Kernel, (vk::DescriptorSetLayout, vk::PipelineLayout)>,
    modules: HashMap<Kernel, vk::ShaderModule>,
    fence: vk::Fence,
    next_id: u64,
    live: HashMap<u64, (vk::Buffer, vk::DeviceMemory)>,
    live_queries: Vec<vk::QueryPool>,
    /// Test hook (`inject_overrun_for_test`): ordinals, counted over `run_slices_until` submissions from
    /// the call, whose measured time reads as 1.15 x the ceiling (after they really ran), and the count.
    test_overrun: (Vec<u64>, u64),
    /// This device's schedules (shipped table, stored records, tuned in-process).
    pub(crate) schedules: crate::schedule::Schedules,
}

unsafe extern "system" fn debug_cb(
    sev: vk::DebugUtilsMessageSeverityFlagsEXT,
    _ty: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    user: *mut c_void,
) -> vk::Bool32 {
    if sev.intersects(vk::DebugUtilsMessageSeverityFlagsEXT::WARNING | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
        let sink = unsafe { &*(user as *const Mutex<Vec<String>>) };
        let msg = unsafe { (*data).p_message.as_ref().map(|p| CStr::from_ptr(p).to_string_lossy().into_owned()) }.unwrap_or_default();
        sink.lock().unwrap_or_else(std::sync::PoisonError::into_inner).push(format!("{sev:?}: {msg}"));
    }
    vk::FALSE
}

fn bytes_of(v: &[u32]) -> &[u8] { unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) } }

fn has_ext(exts: &[vk::ExtensionProperties], name: &CStr) -> bool {
    exts.iter().any(|e| e.extension_name_as_c_str().map(|n| n == name).unwrap_or(false))
}

impl Device {
    /// Requires Vulkan 1.3, f16/int8 storage and arithmetic, subgroup size control, full subgroups,
    /// float controls (RTE, denorm preserve, signed zero/inf/nan preserve for f16 and f32), push
    /// descriptors, pipeline binaries and executable properties. Refuses CPU devices (lavapipe) unless
    /// SPIRIVIA_VK_REFERENCE is set. Measures `Caps::fma` before returning.
    pub fn open(opts: DeviceOptions) -> Result<Device, Error> {
        let mut dev = unsafe { Self::open_inner(opts) }?;
        // how this device evaluates fma decides the Exact kernels' bits: measured before anything else
        dev.facts.caps.fma = crate::probe::fma_mode(&mut dev)?;
        dev.schedules = crate::schedule::Schedules::open(&dev.facts.caps, dev.cache_dir.as_deref())?;
        Ok(dev)
    }

    unsafe fn open_inner(opts: DeviceOptions) -> Result<Device, Error> {
        let entry = unsafe { ash::Entry::load() }.map_err(|e| Error::NoDevice(format!("libvulkan: {e}")))?;
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3).application_name(c"spirivia-infer");
        let layer = c"VK_LAYER_KHRONOS_validation";
        let mut layers = vec![];
        let mut iexts = vec![];
        if opts.validation {
            let avail = unsafe { entry.enumerate_instance_layer_properties() }.map_err(vkerr("layers"))?;
            if !avail.iter().any(|l| l.layer_name_as_c_str().map(|n| n == layer).unwrap_or(false)) {
                return Err(Error::NoDevice("validation requested but VK_LAYER_KHRONOS_validation not found (VK_LAYER_PATH)".into()));
            }
            layers.push(layer.as_ptr());
            iexts.push(ash::ext::debug_utils::NAME.as_ptr());
        }
        let enables = [vk::ValidationFeatureEnableEXT::SYNCHRONIZATION_VALIDATION];
        let mut vfeat = vk::ValidationFeaturesEXT::default().enabled_validation_features(&enables);
        // Synchronization validation through layer settings (the layer's own switch), plus the legacy
        // feature enable; T7's mutation control proves it fires.
        let on = [1u32];
        let mut settings = [
            vk::LayerSettingEXT::default().layer_name(layer).setting_name(c"validate_sync").ty(vk::LayerSettingTypeEXT::BOOL32).values(bytes_of(&on)),
            // without the SPIR-V access heuristic this layer (1.4.335) tracks no descriptor accesses of
            // compute shaders at all: the T7 mutation control stays silent
            vk::LayerSettingEXT::default().layer_name(layer).setting_name(c"syncval_shader_accesses_heuristic").ty(vk::LayerSettingTypeEXT::BOOL32).values(bytes_of(&on)),
            vk::LayerSettingEXT::default().layer_name(layer).setting_name(c"syncval_submit_time_validation").ty(vk::LayerSettingTypeEXT::BOOL32).values(bytes_of(&on)),
        ];
        for st in settings.iter_mut() { st.value_count = 1; } // ash counts bytes; BOOL32 counts values
        let mut lsci = vk::LayerSettingsCreateInfoEXT::default().settings(&settings);
        if opts.validation { iexts.push(c"VK_EXT_layer_settings".as_ptr()); }
        let mut ici = vk::InstanceCreateInfo::default().application_info(&app).enabled_layer_names(&layers).enabled_extension_names(&iexts);
        if opts.validation { ici = ici.push_next(&mut vfeat).push_next(&mut lsci); }
        let instance = unsafe { entry.create_instance(&ici, None) }.map_err(vkerr("create_instance"))?;
        let messages: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let debug = if opts.validation {
            let du = ash::ext::debug_utils::Instance::new(&entry, &instance);
            let mci = vk::DebugUtilsMessengerCreateInfoEXT::default()
                .message_severity(vk::DebugUtilsMessageSeverityFlagsEXT::WARNING | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR)
                .message_type(vk::DebugUtilsMessageTypeFlagsEXT::GENERAL | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE)
                .pfn_user_callback(Some(debug_cb))
                .user_data(Arc::as_ptr(&messages) as *mut c_void);
            let m = unsafe { du.create_debug_utils_messenger(&mci, None) }.map_err(vkerr("messenger"))?;
            Some((du, m))
        } else { None };

        let phys_all = unsafe { instance.enumerate_physical_devices() }.map_err(vkerr("enumerate"))?;
        let need = [
            ash::khr::push_descriptor::NAME,
            ash::khr::maintenance5::NAME,
        ];
        let mut chosen = None;
        let mut why = Vec::new();
        for p in phys_all {
            let props = unsafe { instance.get_physical_device_properties(p) };
            let name = props.device_name_as_c_str().map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
            // lavapipe and other CPU devices open only as a reference device (tests: SPIRIVIA_VK_REFERENCE=1)
            if props.device_type == vk::PhysicalDeviceType::CPU && std::env::var_os("SPIRIVIA_VK_REFERENCE").is_none() { why.push(format!("{name}: CPU device refused (SPIRIVIA_VK_REFERENCE=1 opens it as a reference device)")); continue; }
            if props.api_version < vk::API_VERSION_1_3 { why.push(format!("{name}: below Vulkan 1.3")); continue; }
            let exts = unsafe { instance.enumerate_device_extension_properties(p) }.map_err(vkerr("exts"))?;
            if let Some(m) = need.iter().find(|n| !has_ext(&exts, n)) { why.push(format!("{name}: missing {m:?}")); continue; }
            chosen = Some((p, props, exts));
            break;
        }
        let (phys, props, exts) = chosen.ok_or_else(|| Error::NoDevice(why.join("; ")))?;

        // float controls and subgroup facts
        let mut fc = vk::PhysicalDeviceFloatControlsProperties::default();
        let mut sg = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
        let mut drv = vk::PhysicalDeviceDriverProperties::default();
        let mut idp = vk::PhysicalDeviceIDProperties::default();
        let mut drm = vk::PhysicalDeviceDrmPropertiesEXT::default();
        let has_drm = has_ext(&exts, ash::ext::physical_device_drm::NAME);
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut fc).push_next(&mut sg).push_next(&mut drv).push_next(&mut idp);
        if has_drm { p2 = p2.push_next(&mut drm); }
        unsafe { instance.get_physical_device_properties2(phys, &mut p2) };
        // Can this device drive a display? A DRM primary node is the kernel's display (KMS) interface;
        // without VK_EXT_physical_device_drm, any device that is not a CPU is assumed to have one.
        let display = if has_drm { drm.has_primary == vk::TRUE } else { props.device_type != vk::PhysicalDeviceType::CPU };
        if !(fc.shader_rounding_mode_rte_float16 == vk::TRUE && fc.shader_rounding_mode_rte_float32 == vk::TRUE) {
            return Err(Error::NoDevice("float controls: RTE for f16 and f32 not supported".into()));
        }
        let denorm = fc.shader_denorm_preserve_float16 == vk::TRUE && fc.shader_denorm_preserve_float32 == vk::TRUE;
        let has_binary = has_ext(&exts, c"VK_KHR_pipeline_binary");
        let has_fc2 = has_ext(&exts, c"VK_KHR_shader_float_controls2");
        let has_exec = has_ext(&exts, ash::khr::pipeline_executable_properties::NAME);
        use crate::caps::{Flavor, Isa};
        let flavor = if !has_fc2 { Flavor::Portable } else if !denorm { Flavor::NoDenorm } else { Flavor::Strict };
        // FPFastMathDefault (no fast math at all) comes from VK_KHR_shader_float_controls2
        let driver_info = drv.driver_info_as_c_str().map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
        let device_uuid = idp.device_uuid;

        // compute-only queue family, else any compute family
        let qf = unsafe { instance.get_physical_device_queue_family_properties(phys) };
        let qi = qf.iter().position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE) && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS))
            .or_else(|| qf.iter().position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE)))
            .ok_or_else(|| Error::NoDevice("no compute queue".into()))? as u32;
        let timestamp_bits = qf[qi as usize].timestamp_valid_bits;
        let gp_ext = has_ext(&exts, ash::khr::global_priority::NAME);
        let mut low_ok = false;
        if gp_ext {
            let n = unsafe { instance.get_physical_device_queue_family_properties2_len(phys) };
            let mut gps = vec![vk::QueueFamilyGlobalPriorityPropertiesKHR::default(); n];
            let mut q2: Vec<vk::QueueFamilyProperties2> = gps.iter_mut().map(|g| vk::QueueFamilyProperties2::default().push_next(g)).collect();
            unsafe { instance.get_physical_device_queue_family_properties2(phys, &mut q2) };
            drop(q2);
            let g = &gps[qi as usize];
            low_ok = g.priorities[..g.priority_count as usize].contains(&vk::QueueGlobalPriorityKHR::LOW);
        }

        let coop_ext = has_ext(&exts, ash::khr::cooperative_matrix::NAME);
        let mut mma = Vec::new();
        if coop_ext {
            let cm = ash::khr::cooperative_matrix::Instance::new(&entry, &instance);
            if let Ok(list) = unsafe { cm.get_physical_device_cooperative_matrix_properties(phys) } {
                for c in list.iter().filter(|c| c.scope == vk::ScopeKHR::SUBGROUP) {
                    mma.push(crate::caps::MmaShape { m: c.m_size, n: c.n_size, k: c.k_size, a: c.a_type.as_raw(), b: c.b_type.as_raw(), c: c.c_type.as_raw(), r: c.result_type.as_raw() });
                }
                mma.sort();
                mma.dedup();
            }
        }
        let mut caps = crate::caps::Caps {
            vendor: crate::caps::Vendor::from_pci(props.vendor_id, props.device_type == vk::PhysicalDeviceType::CPU),
            pci: (props.vendor_id, props.device_id), driver_id: drv.driver_id.as_raw() as u32, driver_version: props.driver_version,
            driver_info: driver_info.clone(), pipeline_cache_uuid: props.pipeline_cache_uuid, flavor,
            isa: if has_binary { Isa::Binary } else { Isa::DriverBuild },
            sg_min: sg.min_subgroup_size, sg_max: sg.max_subgroup_size, sg_default: sg.max_subgroup_size.min(sg.min_subgroup_size.max(1)),
            sg_can_require: sg.required_subgroup_size_stages.contains(vk::ShaderStageFlags::COMPUTE),
            mma, dot8_accel: false, shared_bytes: props.limits.max_compute_shared_memory_size as u64,
            max_invocations: props.limits.max_compute_work_group_invocations, exec_props: has_exec,
            max_wg_subgroups: sg.max_compute_workgroup_subgroups,
            storage_align: props.limits.min_storage_buffer_offset_alignment.max(4),
            ceiling: if display { crate::caps::Ceiling::DISPLAY } else { crate::caps::Ceiling::None },
            fma: crate::caps::Fma::Fused,
        };
        if let Ok(m) = std::env::var("SPIRIVIA_CAPS_MASK") { caps = caps.masked(&m).map_err(Error::NoDevice)?; }
        let coopmat_f16 = caps.has_k1();
        let (has_binary, has_exec) = (caps.isa == Isa::Binary, has_exec);

        let mut dexts: Vec<*const i8> = need.iter().map(|n| n.as_ptr()).collect();
        if has_binary { dexts.push(c"VK_KHR_pipeline_binary".as_ptr()); }
        if has_fc2 { dexts.push(c"VK_KHR_shader_float_controls2".as_ptr()); }
        if has_exec { dexts.push(ash::khr::pipeline_executable_properties::NAME.as_ptr()); }
        if coopmat_f16 { dexts.push(ash::khr::cooperative_matrix::NAME.as_ptr()); }
        if low_ok { dexts.push(ash::khr::global_priority::NAME.as_ptr()); }
        let budget_ext = has_ext(&exts, ash::ext::memory_budget::NAME);
        if budget_ext { dexts.push(ash::ext::memory_budget::NAME.as_ptr()); }

        let prio = [1.0f32];
        let mut gpi = vk::DeviceQueueGlobalPriorityCreateInfoKHR::default().global_priority(vk::QueueGlobalPriorityKHR::LOW);
        let mut qci = vk::DeviceQueueCreateInfo::default().queue_family_index(qi).queue_priorities(&prio);
        if low_ok { qci = qci.push_next(&mut gpi); }
        let qcis = [qci];
        let mut f11 = vk::PhysicalDeviceVulkan11Features::default().storage_buffer16_bit_access(true);
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default().shader_float16(true).shader_int8(true)
            .storage_buffer8_bit_access(true).vulkan_memory_model(true).vulkan_memory_model_device_scope(true).host_query_reset(true);
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default().subgroup_size_control(true).compute_full_subgroups(true)
            .synchronization2(true).maintenance4(true);
        let mut fcm = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
        let mut fex = vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default().pipeline_executable_info(true);
        let mut fm5 = vk::PhysicalDeviceMaintenance5FeaturesKHR::default().maintenance5(true);
        let mut ffc2 = vk::PhysicalDeviceShaderFloatControls2FeaturesKHR::default().shader_float_controls2(true);
        let mut fpb = binary::FeaturesKHR { s_type: binary::STYPE_FEATURES, p_next: std::ptr::null_mut(), pipeline_binaries: 1 };
        let mut dci = vk::DeviceCreateInfo::default().queue_create_infos(&qcis).enabled_extension_names(&dexts)
            .push_next(&mut f11).push_next(&mut f12).push_next(&mut f13).push_next(&mut fm5);
        if has_exec { dci = dci.push_next(&mut fex); }
        if has_fc2 { dci = dci.push_next(&mut ffc2); }
        if coopmat_f16 { dci = dci.push_next(&mut fcm); }
        // splice the pipeline-binary feature struct at the head of the chain
        if has_binary {
            fpb.p_next = dci.p_next as *mut c_void;
            dci.p_next = &fpb as *const _ as *const c_void;
        }
        let dev = unsafe { instance.create_device(phys, &dci, None) }.map_err(vkerr("create_device"))?;
        let queue = unsafe { dev.get_device_queue(qi, 0) };
        let pool = unsafe { dev.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(qi).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None) }.map_err(vkerr("pool"))?;
        let push_desc = ash::khr::push_descriptor::Device::new(&instance, &dev);
        let exec_props = has_exec.then(|| ash::khr::pipeline_executable_properties::Device::new(&instance, &dev));
        let binfns = if has_binary { Some(unsafe { binary::Fns::load(&instance, dev.handle()) }.ok_or_else(|| Error::NoDevice("pipeline binary entry points".into()))?) } else { None };

        // memory types per residence
        let mp = unsafe { instance.get_physical_device_memory_properties(phys) };
        let mtypes: Vec<(u32, u32)> = (0..mp.memory_type_count as usize).map(|i| (mp.memory_types[i].property_flags.as_raw(), mp.memory_types[i].heap_index)).collect();
        use vk::MemoryPropertyFlags as M;
        let amd = M::DEVICE_COHERENT_AMD | M::DEVICE_UNCACHED_AMD;
        let find = |want: M, avoid: M| mtypes.iter().position(|&(f, _)| { let f = M::from_raw(f); f.contains(want) && !f.intersects(avoid) }).map(|i| i as u32);
        let mut types = HashMap::new();
        // unified-memory devices (lavapipe, most mobile GPUs) expose no host-visible type outside the
        // device-local heap: any host-visible coherent type stands in for GTT there
        let gtt = find(M::HOST_VISIBLE | M::HOST_COHERENT, M::HOST_CACHED | M::DEVICE_LOCAL | amd)
            .or_else(|| find(M::HOST_VISIBLE | M::HOST_COHERENT, amd))
            .ok_or_else(|| Error::NoDevice("no host-visible coherent memory type".into()))?;
        types.insert(Residence::Gtt, gtt);
        types.insert(Residence::Upload, gtt);
        if let Some(c) = mtypes.iter().position(|&(f, _)| M::from_raw(f) == M::DEVICE_LOCAL) { types.insert(Residence::Carveout, c as u32); }
        let rb = find(M::HOST_VISIBLE | M::HOST_COHERENT | M::HOST_CACHED, amd).unwrap_or(gtt);
        types.insert(Residence::Readback, rb);
        let mut residence_types: Vec<(Residence, u32)> = types.iter().map(|(a, b)| (*a, *b)).collect();
        residence_types.sort_by_key(|x| x.1);

        let facts = DeviceFacts {
            name: props.device_name_as_c_str().map(|c| c.to_string_lossy().into_owned()).unwrap_or_default(),
            pci: (props.vendor_id, props.device_id),
            driver_id: drv.driver_id.as_raw() as u32,
            driver_version: props.driver_version,
            driver_info,
            device_uuid,
            coopmat_f16,
            subgroup_range: (sg.min_subgroup_size, sg.max_subgroup_size),
            queue_family: qi,
            global_priority_low: low_ok,
            timestamp_period_ns: props.limits.timestamp_period,
            timestamp_bits,
            memory_types: mtypes,
            residence_types,
            caps,
        };

        // Persistence is the pipeline-binary files: VK_KHR_pipeline_binary capture forbids a
        // VkPipelineCache on the same create call (VUID-vkCreateComputePipelines-pNext-09617).
        let cache_dir = opts.cache_dir.clone();
        if let Some(d) = &cache_dir { let _ = std::fs::create_dir_all(d.join("binaries")); }
        let fence = unsafe { dev.create_fence(&vk::FenceCreateInfo::default(), None) }.map_err(vkerr("fence"))?;
        let schedules = crate::schedule::Schedules::open(&facts.caps, cache_dir.as_deref())?;
        Ok(Device {
            _entry: entry, instance, phys, dev, queue, pool, push_desc, exec_props, binfns, debug, messages, facts, types,
            cache_dir, pipelines: HashMap::new(), layouts: HashMap::new(), modules: HashMap::new(), fence, next_id: 1, live: HashMap::new(), live_queries: Vec::new(), test_overrun: (Vec::new(), 0), schedules,
        })
    }

    pub fn facts(&self) -> &DeviceFacts { &self.facts }
    pub fn caps(&self) -> &crate::caps::Caps { &self.facts.caps }
    /// Rates the device's programs estimate with (shipped or measured).
    pub fn rates(&self) -> crate::plan::Rates { self.schedules.rates }

    /// Validation messages (warnings and errors) collected since open or the last take.
    pub fn take_messages(&self) -> Vec<String> { std::mem::take(&mut *self.messages.lock().unwrap_or_else(std::sync::PoisonError::into_inner)) }

    /// (budget, usage) per heap from VK_EXT_memory_budget.
    pub fn heap_budget(&self) -> Vec<(u64, u64)> {
        let mut b = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut p = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut b);
        unsafe { self.instance.get_physical_device_memory_properties2(self.phys, &mut p) };
        let n = p.memory_properties.memory_heap_count as usize;
        (0..n).map(|i| (b.heap_budget[i], b.heap_usage[i])).collect()
    }

    pub fn has_residence(&self, r: Residence) -> bool { self.types.contains_key(&r) }

    pub fn alloc(&mut self, residence: Residence, bytes: u64) -> Result<Buffer, Error> {
        let ty = *self.types.get(&residence).ok_or_else(|| Error::Vulkan(format!("no memory type for {residence:?}")))?;
        let size = bytes.max(16).div_ceil(16) * 16;
        let bci = vk::BufferCreateInfo::default().size(size)
            .usage(vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST);
        unsafe {
            let buf = self.dev.create_buffer(&bci, None).map_err(vkerr("create_buffer"))?;
            let req = self.dev.get_buffer_memory_requirements(buf);
            if req.memory_type_bits & (1 << ty) == 0 { self.dev.destroy_buffer(buf, None); return Err(Error::Vulkan("memory type not allowed for buffer".into())); }
            let mem = match self.dev.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty), None) {
                Ok(m) => m,
                Err(e) => { self.dev.destroy_buffer(buf, None); return Err(if e == vk::Result::ERROR_OUT_OF_DEVICE_MEMORY || e == vk::Result::ERROR_OUT_OF_HOST_MEMORY { Error::Memory { needed_mb: bytes >> 20, free_mb: 0 } } else { vkerr("allocate")(e) }); }
            };
            self.dev.bind_buffer_memory(buf, mem, 0).map_err(vkerr("bind"))?;
            let flags = vk::MemoryPropertyFlags::from_raw(self.facts.memory_types[ty as usize].0);
            let ptr = if flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE) {
                self.dev.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).map_err(vkerr("map"))? as *mut u8
            } else { std::ptr::null_mut() };
            self.next_id += 1;
            self.live.insert(self.next_id, (buf, mem));
            Ok(Buffer { residence, bytes: size, buf, mem, ptr, id: self.next_id })
        }
    }

    pub fn free(&mut self, b: Buffer) {
        if self.live.remove(&b.id).is_some() { unsafe { self.dev.destroy_buffer(b.buf, None); self.dev.free_memory(b.mem, None); } }
    }

    /// Host-visible buffers are written in place. Device-local-only ones go through one 64 MiB staging
    /// buffer, a chunk at a time.
    pub fn upload(&mut self, dst: &Buffer, offset: u64, src: &[u8]) -> Result<(), Error> {
        if offset + src.len() as u64 > dst.bytes { return Err(Error::Input("upload past end of buffer".into())); }
        if let Some(m) = dst.mapped() { m[offset as usize..offset as usize + src.len()].copy_from_slice(src); return Ok(()); }
        const CH: usize = 64 << 20;
        let stage = self.alloc(Residence::Upload, CH.min(src.len()).max(16) as u64)?;
        for (i, chunk) in src.chunks(CH).enumerate() {
            stage.mapped().unwrap()[..chunk.len()].copy_from_slice(chunk);
            self.copy(&stage, 0, dst, offset + (i * CH) as u64, chunk.len() as u64)?;
        }
        self.free(stage);
        Ok(())
    }

    /// Reads a buffer range back (device-local ones through a readback buffer).
    pub fn download(&mut self, src: &Buffer, offset: u64, len: u64) -> Result<Vec<u8>, Error> {
        if let Some(m) = src.mapped() { return Ok(m[offset as usize..(offset + len) as usize].to_vec()); }
        let rb = self.alloc(Residence::Readback, len)?;
        self.copy(src, offset, &rb, 0, len)?;
        let v = rb.mapped().unwrap()[..len as usize].to_vec();
        self.free(rb);
        Ok(v)
    }

    fn copy(&mut self, src: &Buffer, so: u64, dst: &Buffer, d: u64, len: u64) -> Result<(), Error> {
        unsafe {
            let cb = self.dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(self.pool).command_buffer_count(1)).map_err(vkerr("cb"))?[0];
            self.dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(vkerr("begin"))?;
            self.dev.cmd_copy_buffer(cb, src.buf, dst.buf, &[vk::BufferCopy { src_offset: so, dst_offset: d, size: len }]);
            let mb = [vk::MemoryBarrier2::default().src_stage_mask(vk::PipelineStageFlags2::TRANSFER).src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS | vk::PipelineStageFlags2::HOST).dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::HOST_READ)];
            self.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&mb));
            self.dev.end_command_buffer(cb).map_err(vkerr("end"))?;
            self.submit_wait(&[cb])?;
            self.dev.free_command_buffers(self.pool, &[cb]);
        }
        Ok(())
    }

    /// Buffer-to-buffer copies (src, src offset, dst, dst offset, bytes) in one submission bracketed by
    /// timestamps: its GPU seconds. Compute writes before it are visible to the copies, and the copies
    /// to compute and host reads after it. The caller sizes a submission (HARD_SLICE_MS).
    pub fn copy_timed(&mut self, regions: &[(BufRef, u64, BufRef, u64, u64)]) -> Result<f64, Error> {
        if regions.is_empty() { return Ok(0.0); }
        for (s, so, d, dof, n) in regions { if so + n > s.bytes || dof + n > d.bytes { return Err(Error::Input("copy past end of buffer".into())); } }
        unsafe {
            let cb = self.dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(self.pool).command_buffer_count(1)).map_err(vkerr("cb"))?[0];
            let q = self.dev.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2), None).map_err(vkerr("queries"))?;
            let r = (|| -> Result<f64, Error> {
                self.dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(vkerr("begin"))?;
                self.dev.cmd_reset_query_pool(cb, q, 0, 2);
                let pre = [vk::MemoryBarrier2::default().src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::TRANSFER).src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE | vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER).dst_access_mask(vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE)];
                self.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&pre));
                self.dev.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::NONE, q, 0);
                for (s, so, d, dof, n) in regions {
                    self.dev.cmd_copy_buffer(cb, s.buf, d.buf, &[vk::BufferCopy { src_offset: *so, dst_offset: *dof, size: *n }]);
                }
                let post = [vk::MemoryBarrier2::default().src_stage_mask(vk::PipelineStageFlags2::TRANSFER).src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::HOST).dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE | vk::AccessFlags2::HOST_READ)];
                self.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&post));
                self.dev.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::ALL_COMMANDS, q, 1);
                self.dev.end_command_buffer(cb).map_err(vkerr("end"))?;
                self.submit_wait(&[cb])?;
                let mut ts = [0u64; 2];
                self.dev.get_query_pool_results(q, 0, &mut ts, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT).map_err(vkerr("query"))?;
                let mask = if self.facts.timestamp_bits >= 64 { u64::MAX } else { (1u64 << self.facts.timestamp_bits) - 1 };
                Ok((ts[1].wrapping_sub(ts[0]) & mask) as f64 * self.facts.timestamp_period_ns as f64 * 1e-9)
            })();
            self.dev.free_command_buffers(self.pool, &[cb]);
            self.dev.destroy_query_pool(q, None);
            r
        }
    }

    fn submit_wait(&mut self, cbs: &[vk::CommandBuffer]) -> Result<(), Error> {
        unsafe {
            let si = [vk::SubmitInfo::default().command_buffers(cbs)];
            self.dev.queue_submit(self.queue, &si, self.fence).map_err(vkerr("submit"))?;
            self.dev.wait_for_fences(&[self.fence], true, u64::MAX).map_err(vkerr("wait"))?;
            self.dev.reset_fences(&[self.fence]).map_err(vkerr("reset fence"))?;
        }
        Ok(())
    }

    fn layout(&mut self, k: Kernel) -> Result<(vk::DescriptorSetLayout, vk::PipelineLayout), Error> {
        if let Some(l) = self.layouts.get(&k) { return Ok(*l); }
        let binds: Vec<_> = (0..k.bindings()).map(|i| vk::DescriptorSetLayoutBinding::default().binding(i)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE)).collect();
        unsafe {
            let dsl = self.dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default()
                .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR).bindings(&binds), None).map_err(vkerr("dsl"))?;
            let ranges = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(k.push_size().max(4))];
            let sets = [dsl];
            let pl = self.dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sets).push_constant_ranges(&ranges), None).map_err(vkerr("pl"))?;
            self.layouts.insert(k, (dsl, pl));
            Ok((dsl, pl))
        }
    }

    fn module(&mut self, k: Kernel) -> Result<vk::ShaderModule, Error> {
        if let Some(m) = self.modules.get(&k) { return Ok(*m); }
        let code = ash::util::read_spv(&mut std::io::Cursor::new(k.spirv_of(self.facts.caps.flavor as usize))).map_err(|e| Error::Vulkan(format!("spv: {e}")))?;
        let m = unsafe { self.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None) }.map_err(vkerr("module"))?;
        self.modules.insert(k, m);
        Ok(m)
    }

    /// Typed pipeline from a kernel's spec struct.
    pub fn pipeline_for<S: SpecT>(&mut self, spec: &S) -> Result<Pipeline, Error> {
        self.pipeline(S::KERNEL, &spec.entries(), spec.subgroup())
    }

    /// Build or load (pipeline-binary cache keyed by device UUID, driver version and the driver's own
    /// pipeline key); require the subgroup size when given and refuse a mismatch on readback.
    pub fn pipeline(&mut self, kernel: Kernel, entries: &[(u32, u32)], subgroup: Option<u32>) -> Result<Pipeline, Error> {
        let pk = PipeKey { kernel, entries: entries.to_vec(), subgroup };
        let mut key = Vec::new();
        key.extend_from_slice(&(pk.kernel as u32).to_le_bytes());
        for (a, b) in &pk.entries { key.extend_from_slice(&a.to_le_bytes()); key.extend_from_slice(&b.to_le_bytes()); }
        key.extend_from_slice(&pk.subgroup.unwrap_or(0).to_le_bytes());
        if let Some(p) = self.pipelines.get(&key) { return Ok(p.clone()); }
        if matches!(kernel, Kernel::GemmWmma | Kernel::GemmWmmaBlk) && !self.facts.coopmat_f16 { return Err(Error::NoDevice("K1 needs 16x16x16 f16 cooperative matrices".into())); }
        let (_, layout) = self.layout(kernel)?;
        let module = self.module(kernel)?;
        let map: Vec<vk::SpecializationMapEntry> = entries.iter().enumerate().map(|(i, (id, _))| vk::SpecializationMapEntry { constant_id: *id, offset: (i * 4) as u32, size: 4 }).collect();
        let data: Vec<u8> = entries.iter().flat_map(|(_, v)| v.to_le_bytes()).collect();
        let si = vk::SpecializationInfo::default().map_entries(&map).data(&data);
        let mut rss = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(subgroup.unwrap_or(0));
        let mut stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main").specialization_info(&si);
        if subgroup.is_some() {
            stage = stage.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS).push_next(&mut rss);
        }
        if let Some(want) = subgroup {
            if !self.facts.caps.can_require(want) { return Err(Error::NoDevice(format!("{kernel:?}: subgroup {want} cannot be required on this device"))); }
        }
        let spirv_hash = kernel.spirv_hash_of(self.facts.caps.flavor as usize);
        if self.binfns.is_none() {
            // no VK_KHR_pipeline_binary: plain create; the driver build stands in for the ISA (caps.rs)
            let ci = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)];
            let pipe = unsafe { self.dev.create_compute_pipelines(vk::PipelineCache::null(), &ci, None) }.map_err(|(_, e)| vkerr("compute pipeline")(e))?[0];
            let sg_read = self.read_subgroup(pipe)?.unwrap_or(subgroup.unwrap_or(0));
            if let Some(want) = subgroup { if sg_read != want { return Err(Error::Vulkan(format!("{kernel:?}: required subgroup {want}, executable reports {sg_read}"))); } }
            let p = Pipeline { kernel, pipe, layout, binary_hash: self.facts.caps.driver_build_witness(), subgroup: sg_read, from_cache: false, spec: entries.to_vec(), spirv_hash };
            self.pipelines.insert(key, p.clone());
            return Ok(p);
        }
        let mut flags2 = vk::PipelineCreateFlags2CreateInfoKHR::default().flags(vk::PipelineCreateFlags2KHR::from_raw(binary::CAPTURE_DATA_BIT));
        let base = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
        let cpci = base.push_next(&mut flags2);
        unsafe {
            // the driver's key for this exact pipeline
            let pci = binary::PipelineCreateInfoKHR { s_type: binary::STYPE_PIPELINE_CREATE_INFO_KHR, p_next: &cpci as *const _ as *mut c_void };
            let mut pkey = binary::KeyKHR { s_type: binary::STYPE_KEY, p_next: std::ptr::null_mut(), key_size: 0, key: [0; 32] };
            (self.binfns.as_ref().unwrap().get_key)(self.dev.handle(), &pci, &mut pkey).result().map_err(vkerr("pipeline key"))?;
            let mut fh = blake3::Hasher::new();
            fh.update(&self.facts.device_uuid);
            fh.update(&self.facts.driver_version.to_le_bytes());
            fh.update(self.facts.driver_info.as_bytes());
            fh.update(&pkey.key[..pkey.key_size as usize]);
            let file = self.cache_dir.as_ref().map(|d| d.join("binaries").join(fh.finalize().to_hex().as_str()));

            let mut from_cache = false;
            let mut pipe = vk::Pipeline::null();
            let mut blobs: Vec<(binary::KeyKHR, Vec<u8>)> = Vec::new();
            if let Some(f) = &file {
                if let Ok(bytes) = std::fs::read(f) {
                    if let Some(parsed) = parse_binaries(&bytes) {
                        if let Ok(p) = self.pipeline_from_binaries(&parsed, stage, layout) { pipe = p; from_cache = true; blobs = parsed; }
                    }
                }
            }
            if !from_cache {
                let ci = [cpci];
                pipe = self.dev.create_compute_pipelines(vk::PipelineCache::null(), &ci, None).map_err(|(_, e)| vkerr("compute pipeline")(e))?[0];
                blobs = self.capture_binaries(pipe)?;
                if let Some(f) = &file {
                    let tmp = f.with_extension("tmp");
                    if std::fs::write(&tmp, serialize_binaries(&blobs)).is_ok() { let _ = std::fs::rename(&tmp, f); }
                }
            }
            let mut bh = blake3::Hasher::new();
            for (k, d) in &blobs { bh.update(&k.key[..k.key_size as usize]); bh.update(&(d.len() as u64).to_le_bytes()); bh.update(d); }
            let binary_hash = *bh.finalize().as_bytes();
            let sg_read = self.read_subgroup(pipe)?.unwrap_or(subgroup.unwrap_or(0));
            if let Some(want) = subgroup {
                if sg_read != want { return Err(Error::Vulkan(format!("{kernel:?}: required subgroup {want}, executable reports {sg_read}"))); }
            }
            let p = Pipeline { kernel, pipe, layout, binary_hash, subgroup: sg_read, from_cache, spec: entries.to_vec(), spirv_hash };
            self.pipelines.insert(key, p.clone());
            Ok(p)
        }
    }

    /// Subgroup size from the executable properties, when the device reports them.
    fn read_subgroup(&self, pipe: vk::Pipeline) -> Result<Option<u32>, Error> {
        let Some(ex) = &self.exec_props else { return Ok(None) };
        let info = vk::PipelineInfoKHR::default().pipeline(pipe);
        let props = unsafe { ex.get_pipeline_executable_properties(&info) }.map_err(vkerr("executable properties"))?;
        Ok(props.first().map(|e| e.subgroup_size))
    }

    unsafe fn capture_binaries(&mut self, pipe: vk::Pipeline) -> Result<Vec<(binary::KeyKHR, Vec<u8>)>, Error> {
        unsafe {
            let ci = binary::CreateInfoKHR { s_type: binary::STYPE_CREATE_INFO, p_next: std::ptr::null(), p_keys_and_data: std::ptr::null(), pipeline: pipe, p_pipeline_create_info: std::ptr::null() };
            let mut h = binary::HandlesInfoKHR { s_type: binary::STYPE_HANDLES_INFO, p_next: std::ptr::null(), count: 0, p_binaries: std::ptr::null_mut() };
            (self.binfns.as_ref().unwrap().create)(self.dev.handle(), &ci, std::ptr::null(), &mut h).result().map_err(vkerr("binaries count"))?;
            let mut handles = vec![0u64; h.count as usize];
            h.p_binaries = handles.as_mut_ptr();
            (self.binfns.as_ref().unwrap().create)(self.dev.handle(), &ci, std::ptr::null(), &mut h).result().map_err(vkerr("binaries"))?;
            let mut out = Vec::new();
            for &b in &handles {
                let di = binary::DataInfoKHR { s_type: binary::STYPE_DATA_INFO, p_next: std::ptr::null_mut(), binary: b };
                let mut k = binary::KeyKHR { s_type: binary::STYPE_KEY, p_next: std::ptr::null_mut(), key_size: 0, key: [0; 32] };
                let mut n = 0usize;
                (self.binfns.as_ref().unwrap().get_data)(self.dev.handle(), &di, &mut k, &mut n, std::ptr::null_mut()).result().map_err(vkerr("binary size"))?;
                let mut data = vec![0u8; n];
                (self.binfns.as_ref().unwrap().get_data)(self.dev.handle(), &di, &mut k, &mut n, data.as_mut_ptr() as *mut c_void).result().map_err(vkerr("binary data"))?;
                data.truncate(n);
                out.push((k, data));
                (self.binfns.as_ref().unwrap().destroy)(self.dev.handle(), b, std::ptr::null());
            }
            let rel = binary::ReleaseCapturedKHR { s_type: binary::STYPE_RELEASE_CAPTURED, p_next: std::ptr::null_mut(), pipeline: pipe };
            (self.binfns.as_ref().unwrap().release)(self.dev.handle(), &rel, std::ptr::null()).result().map_err(vkerr("release captured"))?;
            Ok(out)
        }
    }

    unsafe fn pipeline_from_binaries(&mut self, blobs: &[(binary::KeyKHR, Vec<u8>)], stage: vk::PipelineShaderStageCreateInfo<'_>, layout: vk::PipelineLayout) -> Result<vk::Pipeline, Error> {
        unsafe {
            let keys: Vec<binary::KeyKHR> = blobs.iter().map(|b| b.0).collect();
            let datas: Vec<binary::DataKHR> = blobs.iter().map(|b| binary::DataKHR { data_size: b.1.len(), p_data: b.1.as_ptr() as *mut c_void }).collect();
            let kd = binary::KeysAndDataKHR { binary_count: keys.len() as u32, p_keys: keys.as_ptr(), p_data: datas.as_ptr() };
            let ci = binary::CreateInfoKHR { s_type: binary::STYPE_CREATE_INFO, p_next: std::ptr::null(), p_keys_and_data: &kd, pipeline: vk::Pipeline::null(), p_pipeline_create_info: std::ptr::null() };
            let mut handles = vec![0u64; keys.len()];
            let mut h = binary::HandlesInfoKHR { s_type: binary::STYPE_HANDLES_INFO, p_next: std::ptr::null(), count: handles.len() as u32, p_binaries: handles.as_mut_ptr() };
            (self.binfns.as_ref().unwrap().create)(self.dev.handle(), &ci, std::ptr::null(), &mut h).result().map_err(vkerr("binaries from data"))?;
            let bi = binary::BinaryInfoKHR { s_type: binary::STYPE_BINARY_INFO, p_next: std::ptr::null(), binary_count: handles.len() as u32, p_binaries: handles.as_ptr() };
            let mut cpci = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
            cpci.p_next = &bi as *const _ as *const c_void;
            // with binaries the stage's module is ignored but must still be valid; flags2 not chained
            let r = self.dev.create_compute_pipelines(vk::PipelineCache::null(), &[cpci], None);
            for &b in &handles { (self.binfns.as_ref().unwrap().destroy)(self.dev.handle(), b, std::ptr::null()); }
            r.map(|v| v[0]).map_err(|(_, e)| vkerr("pipeline from binaries")(e))
        }
    }

    /// Record steps into command buffers, one per slice, each bracketed by timestamps.
    pub fn record(&mut self, steps: &[Step]) -> Result<Recording, Error> {
        let nslices = 1 + steps.iter().filter(|s| matches!(s, Step::Slice)).count();
        unsafe {
            let cmds = self.dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(self.pool).command_buffer_count(nslices as u32)).map_err(vkerr("cbs"))?;
            let queries = self.dev.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2 * nslices as u32), None).map_err(vkerr("queries"))?;
            self.dev.reset_query_pool(queries, 0, 2 * nslices as u32);
            self.live_queries.push(queries);
            let mut si = 0usize;
            let mut dispatches = 0;
            let mut barriers = 0;
            let begin = |dev: &ash::Device, cb: vk::CommandBuffer, q: u32| -> Result<(), Error> {
                dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()).map_err(vkerr("begin"))?;
                dev.cmd_reset_query_pool(cb, queries, q, 2);
                dev.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::NONE, queries, q);
                Ok(())
            };
            let end = |dev: &ash::Device, cb: vk::CommandBuffer, q: u32| -> Result<(), Error> {
                let mb = [vk::MemoryBarrier2::default().src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER).src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::HOST | vk::PipelineStageFlags2::COMPUTE_SHADER).dst_access_mask(vk::AccessFlags2::HOST_READ | vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE)];
                dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&mb));
                dev.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::ALL_COMMANDS, queries, q + 1);
                dev.end_command_buffer(cb).map_err(vkerr("end"))
            };
            begin(&self.dev, cmds[0], 0)?;
            for s in steps {
                let cb = cmds[si];
                match s {
                    Step::Dispatch { pipeline, buffers, push, groups } => {
                        self.dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline.pipe);
                        let infos: Vec<[vk::DescriptorBufferInfo; 1]> = buffers.iter().map(|(b, o, r)| [vk::DescriptorBufferInfo { buffer: *b, offset: *o, range: *r }]).collect();
                        let writes: Vec<vk::WriteDescriptorSet> = infos.iter().enumerate().map(|(i, inf)| vk::WriteDescriptorSet::default()
                            .dst_binding(i as u32).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(inf)).collect();
                        self.push_desc.cmd_push_descriptor_set(cb, vk::PipelineBindPoint::COMPUTE, pipeline.layout, 0, &writes);
                        if !push.is_empty() { self.dev.cmd_push_constants(cb, pipeline.layout, vk::ShaderStageFlags::COMPUTE, 0, push); }
                        self.dev.cmd_dispatch(cb, groups[0], groups[1], groups[2]);
                        dispatches += 1;
                    }
                    Step::Barrier(ranges) => {
                        let bbs: Vec<vk::BufferMemoryBarrier2> = ranges.iter().map(|(b, o, l)| vk::BufferMemoryBarrier2::default()
                            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER).src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER).dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .buffer(*b).offset(*o).size(*l)).collect();
                        let mb = [vk::MemoryBarrier2::default().src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER).dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)];
                        let mut di = vk::DependencyInfo::default().buffer_memory_barriers(&bbs);
                        if bbs.is_empty() { di = di.memory_barriers(&mb); }
                        self.dev.cmd_pipeline_barrier2(cb, &di);
                        barriers += 1;
                    }
                    Step::Slice => {
                        end(&self.dev, cb, (2 * si) as u32)?;
                        si += 1;
                        begin(&self.dev, cmds[si], (2 * si) as u32)?;
                    }
                }
            }
            end(&self.dev, cmds[si], (2 * si) as u32)?;
            Ok(Recording { cmds, queries, dispatches, barriers })
        }
    }

    /// Submit every slice in order, one fence wait per slice. Returns GPU seconds from the timestamps.
    pub fn run(&mut self, rec: &Recording) -> Result<f64, Error> { Ok(self.run_slices(rec)?.iter().sum()) }

    /// Submit every slice in order, one fence wait per slice; GPU seconds of each slice.
    pub fn run_slices(&mut self, rec: &Recording) -> Result<Vec<f64>, Error> {
        let mut out = Vec::with_capacity(rec.cmds.len());
        for (i, cb) in rec.cmds.iter().enumerate() {
            self.submit_wait(&[*cb])?;
            let mut ts = [0u64; 2];
            unsafe { self.dev.get_query_pool_results(rec.queries, (2 * i) as u32, &mut ts, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT) }.map_err(vkerr("query"))?;
            let mask = if self.facts.timestamp_bits >= 64 { u64::MAX } else { (1u64 << self.facts.timestamp_bits) - 1 };
            let d = ts[1].wrapping_sub(ts[0]) & mask;
            out.push(d as f64 * self.facts.timestamp_period_ns as f64 * 1e-9);
        }
        Ok(out)
    }

    /// Submit the recording's command buffers from `first` on, each waited for, and stop after the first
    /// one measured over the ceiling: no further submission follows a refused one. Returns the measured
    /// seconds of every submission made and whether the last one was refused.
    pub fn run_slices_until(&mut self, rec: &Recording, first: usize) -> Result<(Vec<f64>, bool), Error> {
        let ceiling = self.facts.caps.ceiling;
        let mut out = Vec::with_capacity(rec.cmds.len().saturating_sub(first));
        for i in first..rec.cmds.len() {
            self.submit_wait(&[rec.cmds[i]])?;
            let mut ts = [0u64; 2];
            unsafe { self.dev.get_query_pool_results(rec.queries, (2 * i) as u32, &mut ts, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT) }.map_err(vkerr("query"))?;
            let mask = if self.facts.timestamp_bits >= 64 { u64::MAX } else { (1u64 << self.facts.timestamp_bits) - 1 };
            let d = ts[1].wrapping_sub(ts[0]) & mask;
            let mut t = d as f64 * self.facts.timestamp_period_ns as f64 * 1e-9;
            let k = self.test_overrun.1;
            self.test_overrun.1 += 1;
            if let (true, Some(c)) = (self.test_overrun.0.contains(&k), ceiling.ms()) { t = t.max(c * 1.15e-3); }
            out.push(t);
            if !ceiling.admits(t * 1e3) { return Ok((out, true)); }
        }
        Ok((out, false))
    }

    /// Test hook: the `ordinals`-th `run_slices_until` submissions from now (0 = the next) measure as a
    /// stall over the ceiling, as a preempted submission does on the shared APU. They still run in full;
    /// only the reading is replaced, so the refusal path runs without stalling a real display.
    pub fn inject_overrun_for_test(&mut self, ordinals: Vec<u64>) { self.test_overrun = (ordinals, 0); }

    /// A buffer handle for binding (no ownership).
    pub fn handle(b: &Buffer) -> BufRef { BufRef { buf: b.buf, bytes: b.bytes, id: b.id } }

    pub fn free_recording(&mut self, r: Recording) {
        self.live_queries.retain(|q| *q != r.queries);
        unsafe { self.dev.free_command_buffers(self.pool, &r.cmds); self.dev.destroy_query_pool(r.queries, None); }
    }

    /// K13 stream_read over `bytes` in `residence`: GB/s, the best of `rounds` timed runs.
    pub fn probe_read(&mut self, residence: Residence, bytes: u64, rounds: u32) -> Result<f64, Error> {
        let src = self.alloc(residence, bytes)?;
        let out = self.alloc(Residence::Readback, 64)?;
        let fill = self.pipeline_for(&ProbeSpec { MODE: 2 })?;
        let read = self.pipeline_for(&ProbeSpec { MODE: 0 })?;
        let n4 = (bytes / 16) as u32;
        let groups = n4.div_ceil(256).clamp(1, 1024); // 1024 from 16 MiB up, fewer below (CPU devices pay per workgroup)
        let iters = n4.div_ceil(groups * 256);
        let fp = ProbePush { n4, iters, value: 0x3c003c00 }.bytes();
        let all = |b: &Buffer| (b.buf, 0u64, b.bytes);
        let steps = vec![Step::Dispatch { pipeline: fill, buffers: vec![all(&out), all(&src)], push: fp, groups: [groups, 1, 1] }];
        let rec = self.record(&steps)?;
        let t = self.run(&rec)?;
        self.free_recording(rec);
        // a CPU device compiles at first dispatch and times it: its first fill is the warm-up
        let cpu = self.facts.caps.vendor == crate::caps::Vendor::Cpu;
        let ceiling = self.facts.caps.ceiling;
        if !cpu && !ceiling.admits(t * 1e3) { return Err(Error::SliceBudget(format!("probe fill took {:.1} ms (ceiling {ceiling:?})", t * 1e3))); }
        let rp = ProbePush { n4, iters, value: 0 }.bytes();
        let steps = vec![Step::Dispatch { pipeline: read, buffers: vec![all(&src), all(&out)], push: rp, groups: [groups, 1, 1] }];
        let rec = self.record(&steps)?;
        let mut best = f64::MAX;
        if cpu { self.run(&rec)?; }
        for _ in 0..rounds.max(1) {
            let t = self.run(&rec)?;
            if !ceiling.admits(t * 1e3) { self.free_recording(rec); return Err(Error::SliceBudget(format!("probe read took {:.1} ms (ceiling {ceiling:?})", t * 1e3))); }
            best = best.min(t);
        }
        self.free_recording(rec);
        self.free(src);
        self.free(out);
        Ok(bytes as f64 / best / 1e9)
    }

    pub fn wait_idle(&self) { unsafe { let _ = self.dev.device_wait_idle(); } }
}

fn serialize_binaries(b: &[(binary::KeyKHR, Vec<u8>)]) -> Vec<u8> {
    let mut v = b"SPB1".to_vec();
    v.extend_from_slice(&(b.len() as u32).to_le_bytes());
    for (k, d) in b {
        v.extend_from_slice(&k.key_size.to_le_bytes());
        v.extend_from_slice(&k.key);
        v.extend_from_slice(&(d.len() as u64).to_le_bytes());
        v.extend_from_slice(d);
    }
    let h = blake3::hash(&v);
    v.extend_from_slice(h.as_bytes());
    v
}

fn parse_binaries(v: &[u8]) -> Option<Vec<(binary::KeyKHR, Vec<u8>)>> {
    if v.len() < 40 || &v[..4] != b"SPB1" { return None; }
    let (body, h) = v.split_at(v.len() - 32);
    if blake3::hash(body).as_bytes() != h { return None; }
    let n = u32::from_le_bytes(body[4..8].try_into().ok()?) as usize;
    let mut o = 8;
    let mut out = Vec::new();
    for _ in 0..n {
        let ks = u32::from_le_bytes(body.get(o..o + 4)?.try_into().ok()?);
        let mut key = [0u8; 32];
        key.copy_from_slice(body.get(o + 4..o + 36)?);
        let dl = u64::from_le_bytes(body.get(o + 36..o + 44)?.try_into().ok()?) as usize;
        let d = body.get(o + 44..o + 44 + dl)?.to_vec();
        o += 44 + dl;
        out.push((binary::KeyKHR { s_type: binary::STYPE_KEY, p_next: std::ptr::null_mut(), key_size: ks, key }, d));
    }
    Some(out)
}

impl Drop for Device {
    fn drop(&mut self) {
        unsafe {
            let _ = self.dev.device_wait_idle();
            for (_, (b, m)) in self.live.drain() { self.dev.destroy_buffer(b, None); self.dev.free_memory(m, None); }
            for q in self.live_queries.drain(..) { self.dev.destroy_query_pool(q, None); }
            for p in self.pipelines.values() { self.dev.destroy_pipeline(p.pipe, None); }
            for (d, l) in self.layouts.values() { self.dev.destroy_pipeline_layout(*l, None); self.dev.destroy_descriptor_set_layout(*d, None); }
            for m in self.modules.values() { self.dev.destroy_shader_module(*m, None); }
            self.dev.destroy_fence(self.fence, None);
            self.dev.destroy_command_pool(self.pool, None);
            self.dev.destroy_device(None);
            if let Some((du, m)) = self.debug.take() { du.destroy_debug_utils_messenger(m, None); }
            self.instance.destroy_instance(None);
        }
    }
}

