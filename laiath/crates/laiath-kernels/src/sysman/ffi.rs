// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Level Zero Sysman FFI bindings for LAIATH.
//!
//! Why we don't go through SYCL:
//! - SYCL only exposes static device properties (`max_clock_frequency`
//!   etc.); there is no spec-defined API for runtime/actual frequency,
//!   power, temperature, engine activity, or memory state.
//! - SYCL's L0 backend interop (`sycl::get_native<>`) returns a *core*
//!   `ze_device_handle_t`, but Sysman 1.5+ has its own handle namespace
//!   (`zes_device_handle_t`) and its own initialiser (`zesInit`). The
//!   two are not interchangeable.
//! - LAIATH ships on single-iGPU laptops (LNL/PTL); we don't need to
//!   match SYCL's chosen device against a Sysman-enumerated device by
//!   UUID. `device[0]` is unambiguous. Multi-GPU support is left as a
//!   future addition (point-of-extension: `SysmanContext::new`).
//!
//! Dynamic loading: `ze_loader.dll` ships with the Intel GPU driver
//! (lives in `C:\Windows\System32`) but the Sysman headers don't ship
//! with oneAPI. Rather than vendor `zes_api.h` we transcribe the small
//! number of structs and entry points we need from the Level Zero spec
//! and runtime-load symbols via `LoadLibrary` + `GetProcAddress`. Any
//! missing symbol fails the `SysmanContext::new` call loudly and the
//! engine continues without sysman telemetry — Sysman is observability,
//! never on a critical path.
//!
//! Lifetime: `zesInit(0)` is called once per process; subsequent calls
//! are no-ops (spec-permitted). The single `Ffi` instance is owned by
//! `SysmanContext` and lives until process exit.

#![cfg(target_os = "windows")]

use std::ffi::{c_void, CStr};
use std::os::raw::{c_char, c_int};

// ---------------------------------------------------------------------
// Result codes — only the ones we check by name.
// ---------------------------------------------------------------------

#[allow(non_camel_case_types)]
pub type ze_result_t = u32;
pub const ZE_RESULT_SUCCESS: ze_result_t = 0;
pub const ZE_RESULT_ERROR_UNSUPPORTED_FEATURE: ze_result_t = 0x7800_000e;
pub const ZE_RESULT_ERROR_UNINITIALIZED: ze_result_t = 0x7800_0001;

// ---------------------------------------------------------------------
// Opaque handle types. These are distinct typedefs in C; in Rust we
// make them distinct newtype-style aliases so a `zes_freq_handle_t`
// can't accidentally be passed where a `zes_device_handle_t` is wanted.
// ---------------------------------------------------------------------

#[allow(non_camel_case_types)]
pub type zes_init_flags_t = u32;
#[allow(non_camel_case_types)]
pub type zes_driver_handle_t = *mut c_void;
#[allow(non_camel_case_types)]
pub type zes_device_handle_t = *mut c_void;
#[allow(non_camel_case_types)]
pub type zes_freq_handle_t = *mut c_void;
#[allow(non_camel_case_types)]
pub type zes_pwr_handle_t = *mut c_void;
#[allow(non_camel_case_types)]
pub type zes_temp_handle_t = *mut c_void;
#[allow(non_camel_case_types)]
pub type zes_engine_handle_t = *mut c_void;
#[allow(non_camel_case_types)]
pub type zes_mem_handle_t = *mut c_void;

// ---------------------------------------------------------------------
// Frequency domain enum (`zes_freq_domain_t`).
// ---------------------------------------------------------------------

pub const ZES_FREQ_DOMAIN_GPU: u32 = 0;
pub const ZES_FREQ_DOMAIN_MEMORY: u32 = 1;
pub const ZES_FREQ_DOMAIN_MEDIA: u32 = 2;

// ---------------------------------------------------------------------
// Struct layouts. Transcribed from the L0 1.x spec; layouts have been
// stable since Sysman 1.5. `repr(C)` + explicit padding keeps these
// matching the C ABI on Windows MSVC (8-byte aligned f64 fields).
// ---------------------------------------------------------------------

/// `zes_freq_properties_t` — domain capability metadata. `min` / `max`
/// are static caps; the runtime / live value lives in `zes_freq_state_t`.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
#[allow(non_snake_case, non_camel_case_types)]
pub struct zes_freq_properties_t {
    pub stype: u32,
    pub _pad0: u32,
    pub pNext: *mut c_void,
    pub domain_type: u32,
    pub canControl: u32,
    pub isThrottleEventSupported: u32,
    pub _pad1: u32,
    pub min: f64,
    pub max: f64,
    pub throttleReasonsSupported: u32,
    pub _tail: u32,
}

/// `zes_freq_state_t` — the live state we actually care about. The LNL
/// probe (2026-06-01) confirmed `actual` toggles between 800 / 2050 MHz
/// under cargo-check-driven CPU+GPU contention, while `request` reports
/// the driver's requested frequency cap (often higher than `max` —
/// idiosyncratic but spec-compliant; we surface it as-is and label it
/// `request_mhz`).
///
/// `currentVoltage = -1.0` indicates "driver does not report voltage";
/// LNL Arc 130V driver as of 2026-06-01 returns -1, treat as missing.
///
/// `throttleReasons` is a bitmask (`zes_freq_throttle_reason_flags_t`)
/// that we surface to Prometheus as a single u32 gauge — operators can
/// decode bits via the spec.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
#[allow(non_snake_case, non_camel_case_types)]
pub struct zes_freq_state_t {
    pub stype: u32,
    pub _pad: u32,
    pub pNext: *mut c_void,
    pub currentVoltage: f64,
    pub request: f64,
    pub tdp: f64,
    pub efficient: f64,
    pub actual: f64,
    pub throttleReasons: u32,
    pub _tail: u32,
}

// ---------------------------------------------------------------------
// Memory module enums + struct layouts (`zesDeviceEnumMemoryModules` /
// `zesMemoryGetProperties` / `zesMemoryGetState` / `zesMemoryGetBandwidth`).
// Transcribed from `zes_api.h`. Same `repr(C)` + explicit-pad discipline
// as the frequency structs above (8-byte aligned u64 / pointer fields on
// Windows MSVC). The `stype` / `pNext` header fields are zeroed by the
// caller (`MaybeUninit::zeroed`) — the LNL driver tolerates a zero
// `stype` for these out-params, same as the frequency path.
// ---------------------------------------------------------------------

/// `zes_mem_loc_t` — where the memory module physically lives. Intel
/// single-iGPU laptops report `SYSTEM` (shared system DRAM) and usually
/// enumerate no module at all; discrete boards report `DEVICE`.
pub const ZES_MEM_LOC_SYSTEM: u32 = 0;
pub const ZES_MEM_LOC_DEVICE: u32 = 1;

/// `zes_mem_properties_t` — static module metadata. We read `type` /
/// `location` for labelling; `physicalSize` is informational (the live
/// total comes from `zes_mem_state_t::size`). `onSubdevice` /
/// `subdeviceId` are carried only to keep the field offsets matching the
/// C ABI — we don't surface them (single-device assumption).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
#[allow(non_snake_case, non_camel_case_types)]
pub struct zes_mem_properties_t {
    pub stype: u32,
    pub _pad0: u32,
    pub pNext: *mut c_void,
    pub mem_type: u32,
    pub onSubdevice: u8,
    pub _pad1: [u8; 3],
    pub subdeviceId: u32,
    pub location: u32,
    pub physicalSize: u64,
    pub busWidth: i32,
    pub numChannels: i32,
}

/// `zes_mem_state_t` — live free / total bytes. This is the
/// cross-process system-wide view (it includes other processes' GPU
/// allocations), distinct from LAIATH's internal `vram_tracker`. `size`
/// is the module's total addressable bytes; `free` is currently
/// available. Used bytes = `size - free`.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
#[allow(non_snake_case, non_camel_case_types)]
pub struct zes_mem_state_t {
    pub stype: u32,
    pub _pad0: u32,
    pub pNext: *const c_void,
    pub health: u32,
    pub _pad1: u32,
    pub free: u64,
    pub size: u64,
}

/// `zes_mem_bandwidth_t` — cumulative read / write transaction counters
/// plus the module's max bandwidth and a sample timestamp.
///
/// Unlike the property / state structs this one has NO `stype` / `pNext`
/// header (matches `zes_api.h`). Semantics, transcribed from the L0 spec:
///
/// - `readCounter` / `writeCounter`: cumulative counters. The spec is
///   self-contradictory here — the field is documented "Total bytes
///   read", but the long note says it is a *32-byte transaction count*
///   that must be multiplied by 32 to get bytes, and that it "can roll
///   over" (32-bit wrap) and the rollover must be handled by the caller.
///   Which of the two it actually is depends on the driver. We surface
///   the raw counter verbatim and leave the ×32 / rollover handling to
///   the consumer (the per-request sampler does a rollover-aware delta;
///   see `engine_mem_sampler`).
/// - `maxBandwidth`: current maximum bandwidth in bytes/sec.
/// - `timestamp`: microseconds, ONLY valid for computing a delta against
///   another snapshot of *this same* struct — never against a timestamp
///   from a different struct, and not comparable across process runs.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
#[allow(non_snake_case, non_camel_case_types)]
pub struct zes_mem_bandwidth_t {
    pub readCounter: u64,
    pub writeCounter: u64,
    pub maxBandwidth: u64,
    pub timestamp: u64,
}

// ---------------------------------------------------------------------
// FFI function-pointer types. Each one is loaded by name in `Ffi::load`.
// Stub subsystems (power/temp/engine/memory) declare their entry-point
// types here too so adding the implementation later doesn't require
// touching this file.
// ---------------------------------------------------------------------

pub type FnZeInit = unsafe extern "system" fn(u32) -> ze_result_t;
pub type FnZesInit = unsafe extern "system" fn(zes_init_flags_t) -> ze_result_t;
pub type FnZesDriverGet =
    unsafe extern "system" fn(*mut u32, *mut zes_driver_handle_t) -> ze_result_t;
pub type FnZesDeviceGet = unsafe extern "system" fn(
    zes_driver_handle_t,
    *mut u32,
    *mut zes_device_handle_t,
) -> ze_result_t;

// Frequency
pub type FnZesDeviceEnumFrequencyDomains = unsafe extern "system" fn(
    zes_device_handle_t,
    *mut u32,
    *mut zes_freq_handle_t,
) -> ze_result_t;
pub type FnZesFrequencyGetProperties = unsafe extern "system" fn(
    zes_freq_handle_t,
    *mut zes_freq_properties_t,
) -> ze_result_t;
pub type FnZesFrequencyGetState =
    unsafe extern "system" fn(zes_freq_handle_t, *mut zes_freq_state_t) -> ze_result_t;

// Memory
pub type FnZesDeviceEnumMemoryModules = unsafe extern "system" fn(
    zes_device_handle_t,
    *mut u32,
    *mut zes_mem_handle_t,
) -> ze_result_t;
pub type FnZesMemoryGetProperties = unsafe extern "system" fn(
    zes_mem_handle_t,
    *mut zes_mem_properties_t,
) -> ze_result_t;
pub type FnZesMemoryGetState =
    unsafe extern "system" fn(zes_mem_handle_t, *mut zes_mem_state_t) -> ze_result_t;
pub type FnZesMemoryGetBandwidth =
    unsafe extern "system" fn(zes_mem_handle_t, *mut zes_mem_bandwidth_t) -> ze_result_t;

// ---------------------------------------------------------------------
// Win32 dynamic-load shim — same shape as `engine_mem_sampler.rs`
// (psapi/kernel32 inline FFI; no `windows-sys` dep).
// ---------------------------------------------------------------------

#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryA(name: *const c_char) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
    fn SetEnvironmentVariableA(name: *const c_char, value: *const c_char) -> c_int;
}

unsafe fn load_proc<T: Copy>(module: *mut c_void, name: &CStr) -> Result<T, String> {
    let p = unsafe { GetProcAddress(module, name.as_ptr()) };
    if p.is_null() {
        return Err(format!(
            "GetProcAddress({name:?}) returned NULL — ze_loader symbol missing"
        ));
    }
    Ok(unsafe { *(&p as *const _ as *const T) })
}

/// Non-fatal symbol load — returns `None` on a missing symbol instead of
/// erroring. Used for the memory-subsystem entry points so that a driver
/// missing one of them leaves `memory_state: None` without taking down
/// the (proven, shipping) frequency path with it.
unsafe fn load_proc_opt<T: Copy>(module: *mut c_void, name: &CStr) -> Option<T> {
    let p = unsafe { GetProcAddress(module, name.as_ptr()) };
    if p.is_null() {
        return None;
    }
    Some(unsafe { *(&p as *const _ as *const T) })
}

/// Resolved entry points + the sysman driver/device pair we use for
/// every snapshot. `Ffi` is `Send + Sync` because every contained
/// pointer is either a function pointer (immutable, thread-safe) or an
/// opaque sysman handle (sysman handles are documented thread-safe in
/// the L0 spec — concurrent reads are well-defined).
pub struct Ffi {
    pub zes_freq_get_state: FnZesFrequencyGetState,
    /// Memory state / bandwidth sample-time entry points. `None` when the
    /// loaded `ze_loader.dll` doesn't export them (older driver) — the
    /// memory subsystem then stays unenumerated and `sample()` is a no-op
    /// for it, leaving the frequency path untouched.
    pub zes_mem_get_state: Option<FnZesMemoryGetState>,
    pub zes_mem_get_bandwidth: Option<FnZesMemoryGetBandwidth>,
}

unsafe impl Send for Ffi {}
unsafe impl Sync for Ffi {}

/// Internal resolver result — a populated `LoadedSymbols` plus the
/// already-resolved root device. Exposed only to `mod.rs` to keep the
/// public surface small.
pub(super) struct LoadedSymbols {
    pub ze_init: FnZeInit,
    pub zes_init: FnZesInit,
    pub zes_driver_get: FnZesDriverGet,
    pub zes_device_get: FnZesDeviceGet,
    pub zes_enum_freq_domains: FnZesDeviceEnumFrequencyDomains,
    pub zes_freq_get_properties: FnZesFrequencyGetProperties,
    pub zes_freq_get_state: FnZesFrequencyGetState,
    /// Memory-subsystem entry points. All four are loaded together via
    /// `load_proc_opt`; if ANY is missing the whole group is dropped to
    /// `None` (enumerate + properties + state + bandwidth are useless
    /// individually). Frequency above stays mandatory.
    pub zes_enum_mem_modules: Option<FnZesDeviceEnumMemoryModules>,
    pub zes_mem_get_properties: Option<FnZesMemoryGetProperties>,
    pub zes_mem_get_state: Option<FnZesMemoryGetState>,
    pub zes_mem_get_bandwidth: Option<FnZesMemoryGetBandwidth>,
}

/// Load `ze_loader.dll` and resolve the symbols we need. Sets
/// `ZES_ENABLE_SYSMAN=1` first for compatibility with older drivers
/// that route Sysman through that env var rather than `zesInit`.
pub(super) fn load_ze_loader() -> Result<(*mut c_void, LoadedSymbols), String> {
    unsafe {
        SetEnvironmentVariableA(
            c"ZES_ENABLE_SYSMAN".as_ptr() as _,
            c"1".as_ptr() as _,
        );
    }
    let h = unsafe { LoadLibraryA(c"ze_loader.dll".as_ptr() as _) };
    if h.is_null() {
        return Err(
            "LoadLibraryA(ze_loader.dll) failed — Intel GPU driver missing?".into(),
        );
    }

    // Memory subsystem: all-or-nothing. Loaded with `load_proc_opt` so a
    // driver that predates these exports doesn't fail the whole sysman
    // init (which would also kill frequency). If any one is missing, the
    // group collapses to None and `memory_state` stays unenumerated.
    let (zes_enum_mem_modules, zes_mem_get_properties, zes_mem_get_state, zes_mem_get_bandwidth) = unsafe {
        match (
            load_proc_opt::<FnZesDeviceEnumMemoryModules>(h, c"zesDeviceEnumMemoryModules"),
            load_proc_opt::<FnZesMemoryGetProperties>(h, c"zesMemoryGetProperties"),
            load_proc_opt::<FnZesMemoryGetState>(h, c"zesMemoryGetState"),
            load_proc_opt::<FnZesMemoryGetBandwidth>(h, c"zesMemoryGetBandwidth"),
        ) {
            (Some(e), Some(p), Some(s), Some(b)) => (Some(e), Some(p), Some(s), Some(b)),
            _ => (None, None, None, None),
        }
    };

    let symbols = LoadedSymbols {
        ze_init: unsafe { load_proc(h, c"zeInit") }?,
        zes_init: unsafe { load_proc(h, c"zesInit") }?,
        zes_driver_get: unsafe { load_proc(h, c"zesDriverGet") }?,
        zes_device_get: unsafe { load_proc(h, c"zesDeviceGet") }?,
        zes_enum_freq_domains: unsafe { load_proc(h, c"zesDeviceEnumFrequencyDomains") }?,
        zes_freq_get_properties: unsafe { load_proc(h, c"zesFrequencyGetProperties") }?,
        zes_freq_get_state: unsafe { load_proc(h, c"zesFrequencyGetState") }?,
        zes_enum_mem_modules,
        zes_mem_get_properties,
        zes_mem_get_state,
        zes_mem_get_bandwidth,
    };
    Ok((h, symbols))
}
