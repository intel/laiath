// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Sysman **engine activity** subsystem — per-engine busy-time
//! accumulators via `zesEngineGetActivity`.
//!
//! ## Status: STUB
//!
//! See `power.rs` docstring for the implementation playbook. Spec
//! entry points: `zesDeviceEnumEngineGroups` /
//! `zesEngineGetProperties` / `zesEngineGetActivity`.
//!
//! Activity is a cumulative `(active_time_us, timestamp_us)` pair —
//! same Δ-then-divide pattern as power. Useful gauges:
//! `laiath_gpu_engine_busy_pct{type=compute|copy|media|render}`.

#![cfg(target_os = "windows")]

use super::ffi::Ffi;

pub struct EngineGroups;

#[derive(Debug, Default, Clone)]
pub struct EngineSnapshot {
    pub compute_busy_pct: Option<f64>,
    pub copy_busy_pct: Option<f64>,
    pub media_busy_pct: Option<f64>,
}

impl EngineGroups {
    #[allow(dead_code)]
    pub(super) fn enumerate() -> Result<Self, super::SysmanError> {
        Err(super::SysmanError::Load(
            "engine subsystem unimplemented (sysman.engine)".into(),
        ))
    }

    #[allow(dead_code)]
    pub fn sample(&self, _ffi: &Ffi) -> EngineSnapshot {
        unimplemented!("engine subsystem unimplemented; see module docstring")
    }
}
