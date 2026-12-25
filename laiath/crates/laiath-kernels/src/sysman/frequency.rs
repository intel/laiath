// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Sysman **frequency** subsystem — runtime GPU / MEMORY / MEDIA clock
//! query via `zesFrequencyGetState`.
//!
//! Validated on Lunar Lake (Arc 130V iGPU) 2026-06-01: `actual` toggles
//! between 800 MHz idle and 2050 MHz under load (probe ran 30 s, observed
//! 2 distinct values), confirming the driver returns runtime samples
//! rather than a static cap. The MEMORY domain is not exposed on Intel
//! single-iGPU laptops (system DRAM controller, not a discrete HBM/GDDR
//! module — sysman declines to enumerate it); we surface whatever the
//! driver reports without assuming a specific set of domains exists.

#![cfg(target_os = "windows")]

use super::ffi::{
    zes_device_handle_t, zes_freq_handle_t, zes_freq_properties_t, zes_freq_state_t,
    Ffi, FnZesDeviceEnumFrequencyDomains, FnZesFrequencyGetProperties, ZES_FREQ_DOMAIN_GPU,
    ZES_FREQ_DOMAIN_MEDIA, ZES_FREQ_DOMAIN_MEMORY, ZE_RESULT_SUCCESS,
};
use std::ffi::c_void;
use std::mem::MaybeUninit;

/// Frequency domain kind we recognise. Anything else (e.g. a future
/// per-die or per-tile domain on a multi-tile dGPU) is dropped on the
/// floor — extending is one match arm.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FreqDomain {
    Gpu,
    Memory,
    Media,
}

impl FreqDomain {
    fn from_raw(t: u32) -> Option<Self> {
        match t {
            ZES_FREQ_DOMAIN_GPU => Some(Self::Gpu),
            ZES_FREQ_DOMAIN_MEMORY => Some(Self::Memory),
            ZES_FREQ_DOMAIN_MEDIA => Some(Self::Media),
            _ => None,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Gpu => "gpu",
            Self::Memory => "memory",
            Self::Media => "media",
        }
    }
}

/// One frequency-domain handle plus its static caps. We cache `min` /
/// `max` from `zesFrequencyGetProperties` at enumeration time so
/// `sample()` is one syscall per domain.
struct DomainEntry {
    handle: zes_freq_handle_t,
    domain: FreqDomain,
    min_mhz: f64,
    max_mhz: f64,
}

/// Enumerated set of frequency domains for the device. Built once by
/// `SysmanContext::new`; sampled on every `snapshot()`.
pub struct FreqDomains {
    domains: Vec<DomainEntry>,
}

impl FreqDomains {
    /// Walk every domain on the device, look up its properties, keep
    /// the ones we recognise.
    pub(super) fn enumerate(
        device: zes_device_handle_t,
        zes_enum: FnZesDeviceEnumFrequencyDomains,
        zes_props: FnZesFrequencyGetProperties,
    ) -> Result<Self, FreqEnumError> {
        let mut n: u32 = 0;
        let r = unsafe { zes_enum(device, &mut n, std::ptr::null_mut()) };
        if r != ZE_RESULT_SUCCESS {
            return Err(FreqEnumError::Enum(r));
        }
        if n == 0 {
            return Err(FreqEnumError::None);
        }
        let mut handles: Vec<zes_freq_handle_t> = vec![std::ptr::null_mut(); n as usize];
        let r = unsafe { zes_enum(device, &mut n, handles.as_mut_ptr()) };
        if r != ZE_RESULT_SUCCESS {
            return Err(FreqEnumError::Enum(r));
        }

        let mut domains = Vec::with_capacity(n as usize);
        for h in handles {
            let mut props = MaybeUninit::<zes_freq_properties_t>::zeroed();
            let r = unsafe { zes_props(h, props.as_mut_ptr()) };
            if r != ZE_RESULT_SUCCESS {
                continue;
            }
            let p = unsafe { props.assume_init() };
            let Some(domain) = FreqDomain::from_raw(p.domain_type) else {
                continue;
            };
            domains.push(DomainEntry {
                handle: h,
                domain,
                min_mhz: p.min,
                max_mhz: p.max,
            });
        }
        if domains.is_empty() {
            return Err(FreqEnumError::None);
        }
        Ok(Self { domains })
    }

    /// One-shot sample of every enumerated domain.
    pub fn sample(&self, ffi: &Ffi) -> FrequencySnapshot {
        let mut entries = Vec::with_capacity(self.domains.len());
        for d in &self.domains {
            let mut state = MaybeUninit::<zes_freq_state_t>::zeroed();
            let r = unsafe { (ffi.zes_freq_get_state)(d.handle, state.as_mut_ptr()) };
            if r != ZE_RESULT_SUCCESS {
                entries.push(DomainSample {
                    domain: d.domain,
                    min_mhz: d.min_mhz,
                    max_mhz: d.max_mhz,
                    actual_mhz: f64::NAN,
                    request_mhz: f64::NAN,
                    throttle_reasons: 0,
                });
                continue;
            }
            let s = unsafe { state.assume_init() };
            entries.push(DomainSample {
                domain: d.domain,
                min_mhz: d.min_mhz,
                max_mhz: d.max_mhz,
                actual_mhz: s.actual,
                request_mhz: s.request,
                throttle_reasons: s.throttleReasons,
            });
        }
        FrequencySnapshot { entries }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum FreqEnumError {
    #[error("zesDeviceEnumFrequencyDomains returned 0x{0:x}")]
    Enum(u32),
    #[error("device exposes no recognised frequency domains")]
    None,
}

/// Per-domain sample produced by `FreqDomains::sample`. `actual_mhz` is
/// the field that's verified to vary at runtime; the others are caps /
/// driver-requested values surfaced for completeness.
///
/// `actual_mhz = NaN` means the per-domain `zesFrequencyGetState` call
/// failed (rare; we keep the entry so the snapshot shape stays stable).
#[derive(Debug, Clone, Copy)]
pub struct DomainSample {
    pub domain: FreqDomain,
    pub min_mhz: f64,
    pub max_mhz: f64,
    pub actual_mhz: f64,
    pub request_mhz: f64,
    pub throttle_reasons: u32,
}

/// Frequency-subsystem snapshot. `entries.len()` matches the number of
/// domains the driver enumerated at init time (typically GPU + MEDIA on
/// LNL/PTL; a future dGPU could also expose MEMORY).
#[derive(Debug, Default, Clone)]
pub struct FrequencySnapshot {
    pub entries: Vec<DomainSample>,
}

impl FrequencySnapshot {
    /// Convenience: get the GPU-domain entry if present.
    pub fn gpu(&self) -> Option<&DomainSample> {
        self.entries.iter().find(|e| e.domain == FreqDomain::Gpu)
    }
    /// Convenience: get the MEMORY-domain entry if present (Intel iGPU
    /// usually does NOT expose this — `None` is the common case).
    pub fn memory(&self) -> Option<&DomainSample> {
        self.entries.iter().find(|e| e.domain == FreqDomain::Memory)
    }
    /// Convenience: get the MEDIA-domain entry if present.
    pub fn media(&self) -> Option<&DomainSample> {
        self.entries.iter().find(|e| e.domain == FreqDomain::Media)
    }
}

// `c_void` is referenced indirectly via the FFI types; keep the import
// path used so a future stub doesn't have to re-add it.
#[allow(dead_code)]
fn _retain_imports(_: *mut c_void) {}
