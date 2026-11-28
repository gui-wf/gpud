//! VK_KHR_pipeline_binary by hand: ash 0.38 (Vulkan 1.3.281) predates the extension (1.3.294).
//! Types and entry points are copied from vulkan_core.h 1.4.363.
#![allow(non_camel_case_types, non_snake_case)]
use ash::vk;
use std::ffi::c_void;

pub const STYPE_FEATURES: i32 = 1000483000;
pub const STYPE_CREATE_INFO: i32 = 1000483001;
pub const STYPE_BINARY_INFO: i32 = 1000483002;
pub const STYPE_KEY: i32 = 1000483003;
pub const STYPE_DATA_INFO: i32 = 1000483006;
pub const STYPE_HANDLES_INFO: i32 = 1000483009;
pub const STYPE_PIPELINE_CREATE_INFO_KHR: i32 = 1000483007;
pub const STYPE_RELEASE_CAPTURED: i32 = 1000483005;
pub const CAPTURE_DATA_BIT: u64 = 0x8000_0000;

pub type PipelineBinaryKHR = u64;

#[repr(C)]
pub struct FeaturesKHR { pub s_type: i32, pub p_next: *mut c_void, pub pipeline_binaries: u32 }
#[repr(C)]
#[derive(Clone, Copy)]
pub struct KeyKHR { pub s_type: i32, pub p_next: *mut c_void, pub key_size: u32, pub key: [u8; 32] }
#[repr(C)]
pub struct DataKHR { pub data_size: usize, pub p_data: *mut c_void }
#[repr(C)]
pub struct KeysAndDataKHR { pub binary_count: u32, pub p_keys: *const KeyKHR, pub p_data: *const DataKHR }
#[repr(C)]
pub struct PipelineCreateInfoKHR { pub s_type: i32, pub p_next: *mut c_void }
#[repr(C)]
pub struct CreateInfoKHR { pub s_type: i32, pub p_next: *const c_void, pub p_keys_and_data: *const KeysAndDataKHR, pub pipeline: vk::Pipeline, pub p_pipeline_create_info: *const PipelineCreateInfoKHR }
#[repr(C)]
pub struct BinaryInfoKHR { pub s_type: i32, pub p_next: *const c_void, pub binary_count: u32, pub p_binaries: *const PipelineBinaryKHR }
#[repr(C)]
pub struct ReleaseCapturedKHR { pub s_type: i32, pub p_next: *mut c_void, pub pipeline: vk::Pipeline }
#[repr(C)]
pub struct DataInfoKHR { pub s_type: i32, pub p_next: *mut c_void, pub binary: PipelineBinaryKHR }
#[repr(C)]
pub struct HandlesInfoKHR { pub s_type: i32, pub p_next: *const c_void, pub count: u32, pub p_binaries: *mut PipelineBinaryKHR }

pub type PfnCreate = unsafe extern "system" fn(vk::Device, *const CreateInfoKHR, *const c_void, *mut HandlesInfoKHR) -> vk::Result;
pub type PfnDestroy = unsafe extern "system" fn(vk::Device, PipelineBinaryKHR, *const c_void);
pub type PfnGetKey = unsafe extern "system" fn(vk::Device, *const PipelineCreateInfoKHR, *mut KeyKHR) -> vk::Result;
pub type PfnGetData = unsafe extern "system" fn(vk::Device, *const DataInfoKHR, *mut KeyKHR, *mut usize, *mut c_void) -> vk::Result;
pub type PfnRelease = unsafe extern "system" fn(vk::Device, *const ReleaseCapturedKHR, *const c_void) -> vk::Result;

pub struct Fns { pub create: PfnCreate, pub destroy: PfnDestroy, pub get_key: PfnGetKey, pub get_data: PfnGetData, pub release: PfnRelease }

impl Fns {
    pub unsafe fn load(instance: &ash::Instance, device: vk::Device) -> Option<Fns> {
        let g = |n: &[u8]| unsafe { instance.get_device_proc_addr(device, n.as_ptr() as *const i8) };
        Some(unsafe { Fns {
            create: std::mem::transmute(g(b"vkCreatePipelineBinariesKHR\0")?),
            destroy: std::mem::transmute(g(b"vkDestroyPipelineBinaryKHR\0")?),
            get_key: std::mem::transmute(g(b"vkGetPipelineKeyKHR\0")?),
            get_data: std::mem::transmute(g(b"vkGetPipelineBinaryDataKHR\0")?),
            release: std::mem::transmute(g(b"vkReleaseCapturedPipelineDataKHR\0")?),
        } })
    }
}
