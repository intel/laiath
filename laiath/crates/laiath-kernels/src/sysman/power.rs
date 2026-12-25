// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Sysman **power** subsystem — instantaneous GPU power draw via
//! `zesPowerGetEnergyCounter` (cumulative microjoules; instantaneous
//! watts derived by sampling twice and dividing by Δt).
//!
//! ## Status: STUB
//!
//! This module declares the public surface (`PowerDomains`,
//! `PowerSnapshot`) so adding the implementation is a localised change.
//! `enumerate()` returns `Err(Unimplemented)` so `SysmanContext::new`
//! leaves `power: None`.
//!
//! ## To implement
//!
//! 1. Add to `ffi.rs`: `zes_power_handle_t` (already there),
//!    `zes_power_properties_t` and `zes_power_energy_counter_t`
//!    structs, the three FFI fn types
//!    (`FnZesDeviceEnumPowerDomains` / `FnZesPowerGetProperties` /
//!    `FnZesPowerGetEnergyCounter`), and load them in
//!    `LoadedSymbols`.
//! 2. Replace this module's `enumerate` body with the standard
//!    enumerate pattern (see `frequency::FreqDomains::enumerate`).
//! 3. `sample()` reads two energy counters Δt apart (~50 ms); divide
//!    `(uJ_now - uJ_prev) / Δt_us` to get watts. The previous sample
//!    must be cached on `PowerDomains` itself, so on the first call we
//!    return `None` watts (no delta yet).
//! 4. Surface in `SysmanContext::new` (replace `power: None`) +
//!    `snapshot()` (replace the `None` field).
//! 5. Add `laiath_gpu_power_w` Prometheus gauge.

#![cfg(target_os = "windows")]

use super::ffi::Ffi;

pub struct PowerDomains;

#[derive(Debug, Default, Clone)]
pub struct PowerSnapshot {
    pub gpu_watts: Option<f64>,
}

impl PowerDomains {
    #[allow(dead_code)]
    pub(super) fn enumerate() -> Result<Self, super::SysmanError> {
        Err(super::SysmanError::Load(
            "power subsystem unimplemented (sysman.power)".into(),
        ))
    }

    #[allow(dead_code)]
    pub fn sample(&self, _ffi: &Ffi) -> PowerSnapshot {
        unimplemented!("power subsystem unimplemented; see module docstring")
    }
}
