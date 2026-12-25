// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Level Zero **Sysman** subsystem facade.
//!
//! Sysman is Intel's GPU observability surface (`ze_loader.dll`'s
//! `zes_*` entry points). This module wraps it for LAIATH so the
//! engine and `/v1/stats` can pull live telemetry without re-doing
//! `LoadLibrary` / `zesInit` on every snapshot.
//!
//! ## Subsystems
//!
//! Each Sysman subsystem lives in its own module under this directory:
//!
//! | module           | what it surfaces                              | status |
//! |------------------|-----------------------------------------------|--------|
//! | `frequency`      | per-domain GPU / MEMORY / MEDIA actual MHz    | impl'd |
//! | `power`          | accumulated energy → instantaneous watts       | stub   |
//! | `temperature`    | GPU + memory junction temps                   | stub   |
//! | `engine`         | per-engine busy-time activity counters        | stub   |
//! | `memory_state`   | free / used bytes + raw R/W bandwidth counters | impl'd |
//!
//! Stub subsystems compile, but `enumerate()` returns `None` and they
//! do not appear in the `SysmanSnapshot`. Adding the implementation is
//! a localised change: implement the module, switch the field in
//! `SysmanContext::new` from `None` to `Some(...)`, surface the snapshot
//! field, and add the metrics gauges. No FFI / lifecycle / error-type
//! work is needed.
//!
//! ## Lifetime
//!
//! `SysmanContext::new` is the single init point. It loads
//! `ze_loader.dll`, calls `zeInit(0)` + `zesInit(0)`, walks
//! `zesDriverGet` → `zesDeviceGet` to find `driver[0].device[N]` (N =
//! `crate::gpu::selected_l0_gpu_index()`, defaulting to device[0]), then
//! enumerates each implemented subsystem. The returned `SysmanContext`
//! is held by the engine for the process lifetime.
//!
//! Multi-GPU: `SysmanContext::new` picks `driver[0]` and, within it, the
//! device at the engine-selected L0 index (see
//! [`crate::gpu::selected_l0_gpu_index`]), so telemetry follows whichever
//! GPU `--device N` / `LAIATH_GPU` bound the engine to. This assumes
//! Sysman's `zesDeviceGet` enumeration order matches the SYCL L0-backend
//! `get_devices` order used for that index — true on a homogeneous
//! Intel/L0 box. Robust cross-vendor matching by device UUID (via
//! `zesDevicePciGetProperties`/`zesDeviceGetProperties` against the
//! SYCL-selected device's `device::get_native<level_zero>()` UUID) is the
//! future hardening step if that assumption ever breaks.
//!
//! ## Threading
//!
//! All `zes*Get*` query entry points are documented thread-safe. The
//! sysman background sampler thread (separate file) holds an `Arc<>` to
//! a single `SysmanContext` and calls `snapshot()` from its own thread
//! at 50 ms cadence; concurrent reads from the request handler are
//! safe.

use std::ffi::c_void;

pub mod ffi;
pub mod frequency;
pub mod power;
pub mod temperature;
pub mod engine;
pub mod memory_state;

use ffi::{Ffi, ZE_RESULT_SUCCESS};

/// Top-level Sysman handle. Owns the loaded `ze_loader.dll`, the
/// resolved sysman device, and each enumerated subsystem.
pub struct SysmanContext {
    /// Held to keep `ze_loader.dll` alive for the process lifetime.
    /// We never call `FreeLibrary` — sysman init is one-way.
    _ze_loader: *mut c_void,
    /// Resolved entry-point bag passed to each subsystem at sample
    /// time. (Subsystems borrow this; they don't own loader handles.)
    ffi: Ffi,
    /// driver[0].device[N], N = `crate::gpu::selected_l0_gpu_index()`
    /// (defaults to device[0]). See module docstring for the enumeration-
    /// order assumption.
    _device: ffi::zes_device_handle_t,

    pub frequency: Option<frequency::FreqDomains>,
    pub power: Option<power::PowerDomains>,
    pub temperature: Option<temperature::TempSensors>,
    pub engine: Option<engine::EngineGroups>,
    pub memory_state: Option<memory_state::MemoryModules>,
}

// SAFETY: SysmanContext holds only thread-safe handles (function
// pointers + sysman opaque handles). Sysman query entry points are
// documented concurrent-read-safe.
unsafe impl Send for SysmanContext {}
unsafe impl Sync for SysmanContext {}

#[derive(Debug, thiserror::Error)]
pub enum SysmanError {
    #[error("sysman load failed: {0}")]
    Load(String),
    #[error("sysman init failed (zesInit / zeInit returned 0x{0:x})")]
    Init(u32),
    #[error("sysman driver enumeration failed (zesDriverGet returned 0x{0:x}, count={1})")]
    NoDriver(u32, u32),
    #[error("sysman device enumeration failed (zesDeviceGet returned 0x{0:x}, count={1})")]
    NoDevice(u32, u32),
}

impl SysmanContext {
    /// Initialise sysman and enumerate each subsystem. Takes
    /// driver[0].device[N], where N follows the engine's selected L0
    /// GPU index (`crate::gpu::selected_l0_gpu_index()`), falling back
    /// to device[0] when unset or out of range. Returns `Err` if the
    /// loader is missing, init fails, or no devices are exposed —
    /// `engine_init` treats that as "telemetry unavailable" and
    /// continues without sysman.
    pub fn new() -> Result<Self, SysmanError> {
        let (h, symbols) = ffi::load_ze_loader().map_err(SysmanError::Load)?;

        // ze_init must be called before zes_init on some loader
        // versions; an "already initialised" return is fine.
        let _ = unsafe { (symbols.ze_init)(0) };
        let r = unsafe { (symbols.zes_init)(0) };
        if r != ZE_RESULT_SUCCESS {
            return Err(SysmanError::Init(r));
        }

        let mut n_drivers: u32 = 0;
        let r = unsafe { (symbols.zes_driver_get)(&mut n_drivers, std::ptr::null_mut()) };
        if r != ZE_RESULT_SUCCESS || n_drivers == 0 {
            return Err(SysmanError::NoDriver(r, n_drivers));
        }
        let mut drivers = vec![std::ptr::null_mut::<c_void>(); n_drivers as usize];
        let r = unsafe { (symbols.zes_driver_get)(&mut n_drivers, drivers.as_mut_ptr()) };
        if r != ZE_RESULT_SUCCESS {
            return Err(SysmanError::NoDriver(r, n_drivers));
        }
        let driver = drivers[0];

        let mut n_devices: u32 = 0;
        let r = unsafe { (symbols.zes_device_get)(driver, &mut n_devices, std::ptr::null_mut()) };
        if r != ZE_RESULT_SUCCESS || n_devices == 0 {
            return Err(SysmanError::NoDevice(r, n_devices));
        }
        let mut devices = vec![std::ptr::null_mut::<c_void>(); n_devices as usize];
        let r = unsafe { (symbols.zes_device_get)(driver, &mut n_devices, devices.as_mut_ptr()) };
        if r != ZE_RESULT_SUCCESS {
            return Err(SysmanError::NoDevice(r, n_devices));
        }
        // Follow the engine's selected L0 GPU index (`--device N` /
        // `LAIATH_GPU`, #1455 layer 1) so telemetry matches the card the
        // engine actually runs on; `-1` or an out-of-range index falls
        // back to `devices[0]` (identical to prior behavior).
        let sel = crate::gpu::selected_l0_gpu_index();
        let device = if sel >= 0 && (sel as usize) < devices.len() {
            devices[sel as usize]
        } else {
            devices[0]
        };

        // The Ffi value passed to subsystems carries only the pointers
        // they need at sample time (frequency state + memory state /
        // bandwidth). The memory pointers are `Option` — `None` on a
        // driver that doesn't export them; the memory subsystem then
        // never enumerates and these are never dereferenced.
        let ffi = Ffi {
            zes_freq_get_state: symbols.zes_freq_get_state,
            zes_mem_get_state: symbols.zes_mem_get_state,
            zes_mem_get_bandwidth: symbols.zes_mem_get_bandwidth,
        };

        // Enumerate each implemented subsystem. Failure to enumerate is
        // not fatal — the subsystem stays `None` and shows as
        // `null` in `/v1/stats.sysman`. This way a driver bug in one
        // subsystem (e.g. temperature on a future board) doesn't
        // disable the others.
        let frequency = frequency::FreqDomains::enumerate(
            device,
            symbols.zes_enum_freq_domains,
            symbols.zes_freq_get_properties,
        )
        .ok();

        // Memory modules: enumerate only when the driver exported the
        // symbols (the `Option` group resolved to `Some`). On LNL the iGPU
        // enumerates one module (the shared UMA pool) and reports
        // free/total via `zesMemoryGetState`, but `zesMemoryGetBandwidth`
        // is unsupported there (bandwidth fields stay `None`). A board with
        // zero modules leaves this `None`.
        let memory_state = match (symbols.zes_enum_mem_modules, symbols.zes_mem_get_properties) {
            (Some(zes_enum), Some(zes_props)) => {
                memory_state::MemoryModules::enumerate(device, zes_enum, zes_props).ok()
            }
            _ => None,
        };

        Ok(Self {
            _ze_loader: h,
            ffi,
            _device: device,
            frequency,
            power: None,         // TODO(sysman-power): zesDeviceEnumPowerDomains
            temperature: None,   // TODO(sysman-temp): zesDeviceEnumTemperatureSensors
            engine: None,        // TODO(sysman-engine): zesDeviceEnumEngineGroups
            memory_state,
        })
    }

    /// Sample every populated subsystem. Cheap (~µs each); the fields
    /// of `SysmanSnapshot` are `Option` so future subsystems can land
    /// without a struct break.
    pub fn snapshot(&self) -> SysmanSnapshot {
        SysmanSnapshot {
            frequency: self.frequency.as_ref().map(|d| d.sample(&self.ffi)),
            power: None,
            temperature: None,
            engine: None,
            memory_state: self.memory_state.as_ref().map(|m| m.sample(&self.ffi)),
        }
    }
}

/// A point-in-time snapshot of every implemented sysman subsystem.
/// Per-subsystem `Option` because (a) subsystems can be unimplemented
/// in this build, (b) enumeration on a particular device may have
/// failed (driver bug, missing capability), and (c) we want adding a
/// new subsystem to be additive.
#[derive(Debug, Default, Clone)]
pub struct SysmanSnapshot {
    pub frequency: Option<frequency::FrequencySnapshot>,
    pub power: Option<power::PowerSnapshot>,
    pub temperature: Option<temperature::TemperatureSnapshot>,
    pub engine: Option<engine::EngineSnapshot>,
    pub memory_state: Option<memory_state::MemoryStateSnapshot>,
}

