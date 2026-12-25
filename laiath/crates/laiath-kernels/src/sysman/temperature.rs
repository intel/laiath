// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Sysman **temperature** subsystem — GPU core / memory junction temps
//! via `zesTemperatureGetState`.
//!
//! ## Status: STUB
//!
//! See `power.rs` docstring for the implementation playbook. Spec
//! entry points: `zesDeviceEnumTemperatureSensors` /
//! `zesTemperatureGetProperties` / `zesTemperatureGetState`. Sensor
//! type filter: `zes_temp_sensors_t` (GPU / MEMORY / GLOBAL_MIN /
//! GLOBAL_MAX). Surface as `laiath_gpu_temp_c` Prometheus gauge.

#![cfg(target_os = "windows")]

use super::ffi::Ffi;

pub struct TempSensors;

#[derive(Debug, Default, Clone)]
pub struct TemperatureSnapshot {
    pub gpu_c: Option<f64>,
    pub memory_c: Option<f64>,
}

impl TempSensors {
    #[allow(dead_code)]
    pub(super) fn enumerate() -> Result<Self, super::SysmanError> {
        Err(super::SysmanError::Load(
            "temperature subsystem unimplemented (sysman.temperature)".into(),
        ))
    }

    #[allow(dead_code)]
    pub fn sample(&self, _ffi: &Ffi) -> TemperatureSnapshot {
        unimplemented!("temperature subsystem unimplemented; see module docstring")
    }
}
