// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Level Zero **core + Tools/Metrics** (`ze` / `zet`) FFI bindings for the
//! memory-bandwidth profiler.
//!
//! Why a separate FFI from `sysman/ffi.rs`:
//! - Sysman (`zes`) has its own handle namespace + initialiser (`zesInit`)
//!   and exposes *sensor* readings. `zet` reads the GPU's OA / MDAPI
//!   hardware performance counters and needs CORE Level Zero handles
//!   (`ze_device_handle_t` + `ze_context_handle_t`) and the core
//!   initialiser (`zeInit`).
//! - The OA memory counters are **device-global**: a standalone
//!   `zeInit` → `zeDriverGet` → `zeDeviceGet[0]` → `zeContextCreate`
//!   reads the same physical OA unit the engine's SYCL queue drives, so
//!   we don't need `sycl::get_native<>` interop — exactly as the spike
//!   confirmed by enumerating all 25 metric groups this way.
//!
//! Dynamic loading: `ze_loader.dll` ships with the Intel GPU driver. The
//! L0 headers don't ship with oneAPI, so — like `sysman/ffi.rs` — we
//! transcribe the small struct/enum set we need from the upstream spec
//! (`ze_api.h` / `zet_api.h`, verified against level-zero master) and
//! `LoadLibrary` + `GetProcAddress` the symbols at runtime.
//!
//! All layouts are `repr(C)`; the `[in,out]` desc structs and the
//! `[out]` properties structs are zero-initialised by the caller
//! (`MaybeUninit::zeroed`) with only `stype` set, matching the spec's
//! caller contract.

#![cfg(target_os = "windows")]
#![allow(non_camel_case_types, non_snake_case)]

use std::ffi::{c_void, CStr};
use std::os::raw::c_char;

// ---------------------------------------------------------------------
// Result codes (only the ones we name).
// ---------------------------------------------------------------------

pub type ze_result_t = u32;
pub const ZE_RESULT_SUCCESS: ze_result_t = 0;

// ---------------------------------------------------------------------
// Opaque handle types — distinct aliases so a context can't be passed
// where a device is wanted.
// ---------------------------------------------------------------------

pub type ze_driver_handle_t = *mut c_void;
pub type ze_device_handle_t = *mut c_void;
pub type ze_context_handle_t = *mut c_void;
pub type ze_event_handle_t = *mut c_void;
pub type zet_metric_group_handle_t = *mut c_void;
pub type zet_metric_handle_t = *mut c_void;
pub type zet_metric_streamer_handle_t = *mut c_void;

// ---------------------------------------------------------------------
// Enum values (verified against ze_api.h / zet_api.h).
// ---------------------------------------------------------------------

/// `ze_structure_type_t::ZE_STRUCTURE_TYPE_CONTEXT_DESC` (ze_api.h:285).
pub const ZE_STRUCTURE_TYPE_CONTEXT_DESC: u32 = 0xd;

/// `zet_structure_type_t` (zet_api.h:84-86).
pub const ZET_STRUCTURE_TYPE_METRIC_GROUP_PROPERTIES: u32 = 0x1;
pub const ZET_STRUCTURE_TYPE_METRIC_PROPERTIES: u32 = 0x2;
pub const ZET_STRUCTURE_TYPE_METRIC_STREAMER_DESC: u32 = 0x3;

/// `zet_metric_group_sampling_type_flag_t` (zet_api.h:1075-1076).
pub const ZET_METRIC_GROUP_SAMPLING_TYPE_FLAG_EVENT_BASED: u32 = 1 << 0;
pub const ZET_METRIC_GROUP_SAMPLING_TYPE_FLAG_TIME_BASED: u32 = 1 << 1;

/// `zet_value_type_t` (zet_api.h:134-141).
pub const ZET_VALUE_TYPE_UINT32: u32 = 0;
pub const ZET_VALUE_TYPE_UINT64: u32 = 1;
pub const ZET_VALUE_TYPE_FLOAT32: u32 = 2;
pub const ZET_VALUE_TYPE_FLOAT64: u32 = 3;
pub const ZET_VALUE_TYPE_BOOL8: u32 = 4;

/// `zet_metric_group_calculation_type_t::..._METRIC_VALUES` (zet_api.h:1159).
pub const ZET_METRIC_GROUP_CALCULATION_TYPE_METRIC_VALUES: u32 = 0;

pub const ZET_MAX_METRIC_GROUP_NAME: usize = 256;
pub const ZET_MAX_METRIC_GROUP_DESCRIPTION: usize = 256;
pub const ZET_MAX_METRIC_NAME: usize = 256;
pub const ZET_MAX_METRIC_DESCRIPTION: usize = 256;
pub const ZET_MAX_METRIC_COMPONENT: usize = 256;
pub const ZET_MAX_METRIC_RESULT_UNITS: usize = 256;

// ---------------------------------------------------------------------
// Struct layouts (transcribed verbatim; field order is ABI-critical).
// ---------------------------------------------------------------------

/// `ze_context_desc_t` (ze_api.h:3151). `flags` must be 0.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ze_context_desc_t {
    pub stype: u32,
    pub _pad: u32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub _tail: u32,
}

/// `zet_metric_group_properties_t` (zet_api.h:1084). `samplingType` is a
/// flags bitmask; `domain` groups mutually-exclusive OA units; we read
/// `name` + `samplingType` + `metricCount`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct zet_metric_group_properties_t {
    pub stype: u32,
    pub _pad: u32,
    pub pNext: *mut c_void,
    pub name: [u8; ZET_MAX_METRIC_GROUP_NAME],
    pub description: [u8; ZET_MAX_METRIC_GROUP_DESCRIPTION],
    pub samplingType: u32,
    pub domain: u32,
    pub metricCount: u32,
    pub _tail: u32,
}

/// `zet_metric_properties_t` (zet_api.h:1273). We read `name` +
/// `resultType` + `resultUnits`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct zet_metric_properties_t {
    pub stype: u32,
    pub _pad0: u32,
    pub pNext: *mut c_void,
    pub name: [u8; ZET_MAX_METRIC_NAME],
    pub description: [u8; ZET_MAX_METRIC_DESCRIPTION],
    pub component: [u8; ZET_MAX_METRIC_COMPONENT],
    pub tierNumber: u32,
    pub metricType: u32,
    pub resultType: u32,
    pub resultUnits: [u8; ZET_MAX_METRIC_RESULT_UNITS],
}

/// `zet_metric_streamer_desc_t` (zet_api.h:1367). Both u32 tail fields
/// are `[in,out]` — the driver may rewrite them at open.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct zet_metric_streamer_desc_t {
    pub stype: u32,
    pub _pad: u32,
    pub pNext: *const c_void,
    pub notifyEveryNReports: u32,
    pub samplingPeriod: u32,
}

/// `zet_value_t` union (zet_api.h:148). Largest member is u64/f64 (8B);
/// represent as raw u64 and decode per `zet_value_type_t`.
#[repr(C)]
#[derive(Clone, Copy)]
pub union zet_value_t {
    pub ui32: u32,
    pub ui64: u64,
    pub fp32: f32,
    pub fp64: f64,
    pub b8: u8,
}

/// `zet_typed_value_t` (zet_api.h:160).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct zet_typed_value_t {
    pub value_type: u32,
    pub _pad: u32,
    pub value: zet_value_t,
}

impl zet_typed_value_t {
    /// Decode to f64 regardless of the underlying numeric type. Used to
    /// normalise a metric value (e.g. a GBpS rate reported as FLOAT32 or
    /// FLOAT64, or a byte count reported as UINT64).
    pub fn as_f64(&self) -> f64 {
        // SAFETY: we read the union member the driver tagged via value_type.
        unsafe {
            match self.value_type {
                ZET_VALUE_TYPE_UINT32 => self.value.ui32 as f64,
                ZET_VALUE_TYPE_UINT64 => self.value.ui64 as f64,
                ZET_VALUE_TYPE_FLOAT32 => self.value.fp32 as f64,
                ZET_VALUE_TYPE_FLOAT64 => self.value.fp64,
                ZET_VALUE_TYPE_BOOL8 => {
                    if self.value.b8 != 0 {
                        1.0
                    } else {
                        0.0
                    }
                }
                _ => f64::NAN,
            }
        }
    }
}

// ---------------------------------------------------------------------
// Function-pointer types (signatures verified against the headers).
// ---------------------------------------------------------------------

pub type FnZeInit = unsafe extern "system" fn(u32) -> ze_result_t;
pub type FnZeDriverGet =
    unsafe extern "system" fn(*mut u32, *mut ze_driver_handle_t) -> ze_result_t;
pub type FnZeDeviceGet =
    unsafe extern "system" fn(ze_driver_handle_t, *mut u32, *mut ze_device_handle_t) -> ze_result_t;
pub type FnZeContextCreate = unsafe extern "system" fn(
    ze_driver_handle_t,
    *const ze_context_desc_t,
    *mut ze_context_handle_t,
) -> ze_result_t;
pub type FnZeContextDestroy = unsafe extern "system" fn(ze_context_handle_t) -> ze_result_t;

pub type FnZetMetricGroupGet = unsafe extern "system" fn(
    ze_device_handle_t,
    *mut u32,
    *mut zet_metric_group_handle_t,
) -> ze_result_t;
pub type FnZetMetricGroupGetProperties = unsafe extern "system" fn(
    zet_metric_group_handle_t,
    *mut zet_metric_group_properties_t,
) -> ze_result_t;
pub type FnZetMetricGet = unsafe extern "system" fn(
    zet_metric_group_handle_t,
    *mut u32,
    *mut zet_metric_handle_t,
) -> ze_result_t;
pub type FnZetMetricGetProperties =
    unsafe extern "system" fn(zet_metric_handle_t, *mut zet_metric_properties_t) -> ze_result_t;
pub type FnZetContextActivateMetricGroups = unsafe extern "system" fn(
    ze_context_handle_t,
    ze_device_handle_t,
    u32,
    *mut zet_metric_group_handle_t,
) -> ze_result_t;
pub type FnZetMetricStreamerOpen = unsafe extern "system" fn(
    ze_context_handle_t,
    ze_device_handle_t,
    zet_metric_group_handle_t,
    *mut zet_metric_streamer_desc_t,
    ze_event_handle_t,
    *mut zet_metric_streamer_handle_t,
) -> ze_result_t;
pub type FnZetMetricStreamerReadData = unsafe extern "system" fn(
    zet_metric_streamer_handle_t,
    u32,
    *mut usize,
    *mut u8,
) -> ze_result_t;
pub type FnZetMetricStreamerClose =
    unsafe extern "system" fn(zet_metric_streamer_handle_t) -> ze_result_t;
pub type FnZetMetricGroupCalculateMetricValues = unsafe extern "system" fn(
    zet_metric_group_handle_t,
    u32,
    usize,
    *const u8,
    *mut u32,
    *mut zet_typed_value_t,
) -> ze_result_t;

// ---------------------------------------------------------------------
// Win32 dynamic-load shim — same shape as `sysman/ffi.rs`.
// ---------------------------------------------------------------------

#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryA(name: *const c_char) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
    fn SetEnvironmentVariableA(name: *const c_char, value: *const c_char) -> i32;
}

unsafe fn load_proc<T: Copy>(module: *mut c_void, name: &CStr) -> Result<T, String> {
    let p = unsafe { GetProcAddress(module, name.as_ptr()) };
    if p.is_null() {
        return Err(format!(
            "GetProcAddress({name:?}) returned NULL — ze_loader symbol missing (tools layer absent?)"
        ));
    }
    Ok(unsafe { *(&p as *const _ as *const T) })
}

/// Resolved entry points for the whole profiler lifecycle.
pub struct ZetFfi {
    pub _loader: *mut c_void,
    pub ze_init: FnZeInit,
    pub ze_driver_get: FnZeDriverGet,
    pub ze_device_get: FnZeDeviceGet,
    pub ze_context_create: FnZeContextCreate,
    pub ze_context_destroy: FnZeContextDestroy,
    pub zet_group_get: FnZetMetricGroupGet,
    pub zet_group_props: FnZetMetricGroupGetProperties,
    pub zet_metric_get: FnZetMetricGet,
    pub zet_metric_props: FnZetMetricGetProperties,
    pub zet_activate: FnZetContextActivateMetricGroups,
    pub zet_streamer_open: FnZetMetricStreamerOpen,
    pub zet_streamer_read: FnZetMetricStreamerReadData,
    pub zet_streamer_close: FnZetMetricStreamerClose,
    pub zet_calculate: FnZetMetricGroupCalculateMetricValues,
}

// SAFETY: only function pointers (immutable, thread-safe) + the loader
// HMODULE. L0 query/streamer handles are created/used within one call.
unsafe impl Send for ZetFfi {}
unsafe impl Sync for ZetFfi {}

/// Load `ze_loader.dll` and resolve every `ze`/`zet` symbol we use.
/// Sets `ZET_ENABLE_METRICS=1` first — some drivers gate the tools
/// layer behind it (harmless if already enabled), mirroring how the
/// sysman path sets `ZES_ENABLE_SYSMAN`.
pub fn load_ze_loader() -> Result<ZetFfi, String> {
    unsafe {
        SetEnvironmentVariableA(
            c"ZET_ENABLE_METRICS".as_ptr() as _,
            c"1".as_ptr() as _,
        );
    }
    let h = unsafe { LoadLibraryA(c"ze_loader.dll".as_ptr() as _) };
    if h.is_null() {
        return Err("LoadLibraryA(ze_loader.dll) failed — Intel GPU driver missing?".into());
    }
    Ok(ZetFfi {
        _loader: h,
        ze_init: unsafe { load_proc(h, c"zeInit") }?,
        ze_driver_get: unsafe { load_proc(h, c"zeDriverGet") }?,
        ze_device_get: unsafe { load_proc(h, c"zeDeviceGet") }?,
        ze_context_create: unsafe { load_proc(h, c"zeContextCreate") }?,
        ze_context_destroy: unsafe { load_proc(h, c"zeContextDestroy") }?,
        zet_group_get: unsafe { load_proc(h, c"zetMetricGroupGet") }?,
        zet_group_props: unsafe { load_proc(h, c"zetMetricGroupGetProperties") }?,
        zet_metric_get: unsafe { load_proc(h, c"zetMetricGet") }?,
        zet_metric_props: unsafe { load_proc(h, c"zetMetricGetProperties") }?,
        zet_activate: unsafe { load_proc(h, c"zetContextActivateMetricGroups") }?,
        zet_streamer_open: unsafe { load_proc(h, c"zetMetricStreamerOpen") }?,
        zet_streamer_read: unsafe { load_proc(h, c"zetMetricStreamerReadData") }?,
        zet_streamer_close: unsafe { load_proc(h, c"zetMetricStreamerClose") }?,
        zet_calculate: unsafe { load_proc(h, c"zetMetricGroupCalculateMetricValues") }?,
    })
}

/// Read a fixed C char buffer into a Rust `String` (stops at NUL).
pub fn cstr_buf(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}
