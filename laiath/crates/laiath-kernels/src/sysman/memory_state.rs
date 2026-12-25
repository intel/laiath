// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Sysman **memory state** subsystem — cross-process visible free /
//! used GPU memory bytes via `zesMemoryGetState`, plus raw read/write
//! bandwidth transaction counters via `zesMemoryGetBandwidth`.
//!
//! Mirrors `frequency.rs`: `enumerate()` walks every memory module on
//! the device once, caches its static properties, and keeps the handle;
//! `sample()` is one (or two) syscalls per module and is stateless —
//! it surfaces the raw `zes_mem_state_t` / `zes_mem_bandwidth_t` values
//! and lets the consumer derive rates / utilisation.
//!
//! Note: this is *system-wide* memory state, distinct from
//! `laiath-kernels::vram_tracker` (LAIATH-internal accounting). On UMA
//! the two should be roughly comparable but the sysman view will include
//! other processes' GPU allocations.
//!
//! ## Bandwidth semantics (raw, not derived)
//!
//! `zes_mem_bandwidth_t` is cumulative. To get a rate the consumer takes
//! two snapshots (s1, s2) and computes, per the L0 spec:
//!
//! ```text
//! bw% = 1e6 * ((Δread + Δwrite)) / (s2.maxBandwidth * (s2.timestamp - s1.timestamp))
//! ```
//!
//! The counters can roll over (32-bit wrap) and — per the spec's own
//! note — may be a *32-byte transaction count* rather than a byte count
//! on some drivers (multiply the delta by 32 for bytes). Both the
//! rollover handling and the possible ×32 are deliberately left to the
//! consumer (`engine_mem_sampler`), exactly as `frequency.rs` surfaces a
//! raw `actual_mhz` and lets the sampler bucket it. `timestamp` is only
//! valid for delta-against-another-snapshot-of-this-struct.
//!
//! ## Validated on hardware (LNL Arc 140V, 2026-06-17)
//!
//! Contrary to the MEMORY *frequency* domain (which Intel iGPU does NOT
//! expose), `zesDeviceEnumMemoryModules` on LNL DOES enumerate one module
//! and `zesMemoryGetState` returns sane numbers: total ≈ 29.54 GB, free
//! ≈ 28.68 GB, used ≈ 0.86 GB (the shared UMA system pool surfaced as a
//! SYSTEM-location module). However `zesMemoryGetBandwidth` is
//! **unsupported** on this driver/board — it returns a non-success code,
//! so `ModuleSample::bandwidth` is `None` there and the bandwidth fields
//! stay 0. Discrete Arc boards (dGPU) are expected to support both, but
//! that is unverified here.
//!
//! `enumerate()` still returns `Err(None)` and leaves
//! `SysmanContext::new`'s `memory_state: None` on any board that exposes
//! zero modules; no panic, no log spam.

#![cfg(target_os = "windows")]

use super::ffi::{
    zes_device_handle_t, zes_mem_bandwidth_t, zes_mem_handle_t, zes_mem_properties_t,
    zes_mem_state_t, Ffi, FnZesDeviceEnumMemoryModules, FnZesMemoryGetProperties,
    ZES_MEM_LOC_DEVICE, ZES_MEM_LOC_SYSTEM, ZE_RESULT_SUCCESS,
};
use std::mem::MaybeUninit;

/// Where a memory module physically lives. Anything the driver reports
/// that we don't recognise maps to `Other` (kept so the module still
/// surfaces its state, just with a generic label).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemLocation {
    System,
    Device,
    Other,
}

impl MemLocation {
    fn from_raw(t: u32) -> Self {
        match t {
            ZES_MEM_LOC_SYSTEM => Self::System,
            ZES_MEM_LOC_DEVICE => Self::Device,
            _ => Self::Other,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::Device => "device",
            Self::Other => "other",
        }
    }
}

/// One memory-module handle plus its static caps. `physical_size` is
/// cached from `zesMemoryGetProperties` at enumeration time; the live
/// `size` / `free` come from `sample()`.
struct ModuleEntry {
    handle: zes_mem_handle_t,
    location: MemLocation,
    physical_size: u64,
}

/// Enumerated set of memory modules for the device. Built once by
/// `SysmanContext::new`; sampled on every `snapshot()`.
pub struct MemoryModules {
    modules: Vec<ModuleEntry>,
}

impl MemoryModules {
    /// Walk every memory module on the device, look up its properties,
    /// keep them all (we don't filter by location — both SYSTEM and
    /// DEVICE modules are surfaced).
    ///
    /// `zes_enum` / `zes_props` are passed in (not read off `Ffi`) so
    /// the one-time enumeration mirrors `frequency::FreqDomains::enumerate`
    /// — `Ffi` only carries the sample-time pointers.
    pub(super) fn enumerate(
        device: zes_device_handle_t,
        zes_enum: FnZesDeviceEnumMemoryModules,
        zes_props: FnZesMemoryGetProperties,
    ) -> Result<Self, MemEnumError> {
        let mut n: u32 = 0;
        let r = unsafe { zes_enum(device, &mut n, std::ptr::null_mut()) };
        if r != ZE_RESULT_SUCCESS {
            return Err(MemEnumError::Enum(r));
        }
        if n == 0 {
            return Err(MemEnumError::None);
        }
        let mut handles: Vec<zes_mem_handle_t> = vec![std::ptr::null_mut(); n as usize];
        let r = unsafe { zes_enum(device, &mut n, handles.as_mut_ptr()) };
        if r != ZE_RESULT_SUCCESS {
            return Err(MemEnumError::Enum(r));
        }

        let mut modules = Vec::with_capacity(n as usize);
        for h in handles {
            let mut props = MaybeUninit::<zes_mem_properties_t>::zeroed();
            let r = unsafe { zes_props(h, props.as_mut_ptr()) };
            if r != ZE_RESULT_SUCCESS {
                continue;
            }
            let p = unsafe { props.assume_init() };
            modules.push(ModuleEntry {
                handle: h,
                location: MemLocation::from_raw(p.location),
                physical_size: p.physicalSize,
            });
        }
        if modules.is_empty() {
            return Err(MemEnumError::None);
        }
        Ok(Self { modules })
    }

    /// One-shot sample of every enumerated module. `bandwidth` reads are
    /// best-effort: a module that supports state but not bandwidth (or a
    /// driver missing the bandwidth symbol) yields `bandwidth: None` for
    /// that module while still reporting `free` / `size`.
    pub fn sample(&self, ffi: &Ffi) -> MemoryStateSnapshot {
        let mut modules = Vec::with_capacity(self.modules.len());
        for m in &self.modules {
            // --- state (free / size) ---
            let (free_bytes, size_bytes) = match ffi.zes_mem_get_state {
                Some(get_state) => {
                    let mut st = MaybeUninit::<zes_mem_state_t>::zeroed();
                    let r = unsafe { get_state(m.handle, st.as_mut_ptr()) };
                    if r == ZE_RESULT_SUCCESS {
                        let s = unsafe { st.assume_init() };
                        (Some(s.free), Some(s.size))
                    } else {
                        (None, None)
                    }
                }
                None => (None, None),
            };

            // --- bandwidth (raw cumulative counters) ---
            let bandwidth = match ffi.zes_mem_get_bandwidth {
                Some(get_bw) => {
                    let mut bw = MaybeUninit::<zes_mem_bandwidth_t>::zeroed();
                    let r = unsafe { get_bw(m.handle, bw.as_mut_ptr()) };
                    if r == ZE_RESULT_SUCCESS {
                        let b = unsafe { bw.assume_init() };
                        Some(MemBandwidthSample {
                            read_counter: b.readCounter,
                            write_counter: b.writeCounter,
                            max_bandwidth: b.maxBandwidth,
                            timestamp_us: b.timestamp,
                        })
                    } else {
                        None
                    }
                }
                None => None,
            };

            modules.push(ModuleSample {
                location: m.location,
                physical_size_bytes: m.physical_size,
                free_bytes,
                size_bytes,
                bandwidth,
            });
        }
        MemoryStateSnapshot::from_modules(modules)
    }
}

#[derive(Debug, thiserror::Error)]
pub enum MemEnumError {
    #[error("zesDeviceEnumMemoryModules returned 0x{0:x}")]
    Enum(u32),
    #[error("device exposes no memory modules")]
    None,
}

/// Raw cumulative bandwidth counters for one module, surfaced verbatim.
/// The consumer derives a rate over Δt with rollover handling — see the
/// module docstring. All fields are as-reported by `zes_mem_bandwidth_t`.
#[derive(Debug, Clone, Copy)]
pub struct MemBandwidthSample {
    /// Cumulative read counter (bytes OR 32-byte transactions — driver
    /// dependent; surfaced raw). Can wrap (32-bit rollover).
    pub read_counter: u64,
    /// Cumulative write counter, same caveats as `read_counter`.
    pub write_counter: u64,
    /// Current maximum bandwidth in bytes/sec.
    pub max_bandwidth: u64,
    /// Sample timestamp in microseconds. ONLY valid for computing a
    /// delta against another snapshot of this same struct.
    pub timestamp_us: u64,
}

/// Per-module sample produced by `MemoryModules::sample`. `free_bytes` /
/// `size_bytes` are `None` when the per-module `zesMemoryGetState` call
/// failed; `bandwidth` is `None` when the module doesn't support
/// `zesMemoryGetBandwidth` (or the symbol is absent).
#[derive(Debug, Clone, Copy)]
pub struct ModuleSample {
    pub location: MemLocation,
    /// Static physical size from properties (informational; the live
    /// total is `size_bytes`).
    pub physical_size_bytes: u64,
    pub free_bytes: Option<u64>,
    pub size_bytes: Option<u64>,
    pub bandwidth: Option<MemBandwidthSample>,
}

impl ModuleSample {
    /// Used bytes = total − free, when both are known.
    pub fn used_bytes(&self) -> Option<u64> {
        match (self.size_bytes, self.free_bytes) {
            (Some(size), Some(free)) => Some(size.saturating_sub(free)),
            _ => None,
        }
    }
}

/// Memory-subsystem snapshot. `modules.len()` matches the number of
/// modules the driver enumerated at init time. On LNL iGPU this is 1
/// (the shared UMA system pool); the bandwidth sub-fields are `None`
/// there because `zesMemoryGetBandwidth` is unsupported (see module
/// docstring).
///
/// `total_bytes` / `free_bytes` are convenience roll-ups across all
/// modules (summed), matching the field shape the old stub declared so
/// downstream consumers that only want "one number" don't have to walk
/// `modules`.
#[derive(Debug, Default, Clone)]
pub struct MemoryStateSnapshot {
    pub modules: Vec<ModuleSample>,
    /// Sum of every module's live `size` (total addressable bytes).
    /// `None` if no module reported state.
    pub total_bytes: Option<u64>,
    /// Sum of every module's live `free`. `None` if no module reported
    /// state.
    pub free_bytes: Option<u64>,
}

impl MemoryStateSnapshot {
    fn from_modules(modules: Vec<ModuleSample>) -> Self {
        // Roll up only modules that actually reported state. If none did,
        // both totals stay None ("no observation"), distinct from Some(0).
        let mut total: Option<u64> = None;
        let mut free: Option<u64> = None;
        for m in &modules {
            if let Some(sz) = m.size_bytes {
                total = Some(total.unwrap_or(0).saturating_add(sz));
            }
            if let Some(fr) = m.free_bytes {
                free = Some(free.unwrap_or(0).saturating_add(fr));
            }
        }
        Self {
            modules,
            total_bytes: total,
            free_bytes: free,
        }
    }

    /// Convenience: total used bytes across all modules (Σsize − Σfree),
    /// `None` unless both roll-ups are present.
    pub fn used_bytes(&self) -> Option<u64> {
        match (self.total_bytes, self.free_bytes) {
            (Some(t), Some(f)) => Some(t.saturating_sub(f)),
            _ => None,
        }
    }

    /// Convenience: the first DEVICE-location module, if any (the one a
    /// dGPU consumer usually cares about).
    pub fn device(&self) -> Option<&ModuleSample> {
        self.modules
            .iter()
            .find(|m| m.location == MemLocation::Device)
    }
}
