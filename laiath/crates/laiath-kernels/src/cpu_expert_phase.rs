// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Pool worker phase types (plan §17.16). Ungated on purpose: WP14a formats the MOMENT rows from these in a
//! default-feature build, while the FFI that fills them stays in the sycl-only `cpu_expert` (which re-exports them).

/// Window-level worker phase (mirror of `CpuExpPhaseCode` in `cpu/cpu_expert.h`: same codes, same order; append only).
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuExpPhase {
    WaitDesc = 0,
    Hold = 1,
    B0 = 2,
    P1 = 3,
    P2 = 4,
    P3 = 5,
    P4 = 6,
    P5 = 7,
    A = 8,
    B = 9,
    Idle = 10,
    Parked = 11,
}

impl CpuExpPhase {
    pub fn from_code(code: u32) -> Option<Self> {
        use CpuExpPhase::*;
        Some(match code {
            0 => WaitDesc,
            1 => Hold,
            2 => B0,
            3 => P1,
            4 => P2,
            5 => P3,
            6 => P4,
            7 => P5,
            8 => A,
            9 => B,
            10 => Idle,
            11 => Parked,
            _ => return None,
        })
    }

    /// The token printed as `phase=` in the MOMENT rows (plan §17.3).
    pub fn name(self) -> &'static str {
        match self {
            CpuExpPhase::WaitDesc => "wait_desc",
            CpuExpPhase::Hold => "hold",
            CpuExpPhase::B0 => "b0",
            CpuExpPhase::P1 => "p1",
            CpuExpPhase::P2 => "p2",
            CpuExpPhase::P3 => "p3",
            CpuExpPhase::P4 => "p4",
            CpuExpPhase::P5 => "p5",
            CpuExpPhase::A => "a",
            CpuExpPhase::B => "b",
            CpuExpPhase::Idle => "idle",
            CpuExpPhase::Parked => "parked",
        }
    }
}

/// One pool worker's last published phase (mirror of `CpuExpWorkerPhase` in `cpu/cpu_expert.h`). `phase` is the raw
/// code (an unknown code from a newer C++ side must not become an invalid Rust enum value): use [`Self::kind`] /
/// [`Self::name`]. `in_phase_ns` = now - `t_enter_ns`, read on the pool's steady clock inside the FFI call.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CpuExpWorkerPhase {
    pub phase: u32,
    pub seq: u32,
    pub t_enter_ns: u64,
    pub in_phase_ns: u64,
}

const _: () = assert!(std::mem::size_of::<CpuExpWorkerPhase>() == 24);

impl CpuExpWorkerPhase {
    pub fn kind(&self) -> Option<CpuExpPhase> {
        CpuExpPhase::from_code(self.phase)
    }

    /// The §17.3 token, `unknown` for a code this build does not know.
    pub fn name(&self) -> &'static str {
        self.kind().map_or("unknown", CpuExpPhase::name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="cpu-expert", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn phase_codes_roundtrip() {
        let names = ["wait_desc", "hold", "b0", "p1", "p2", "p3", "p4", "p5", "a", "b", "idle", "parked"];
        for c in 0..=11u32 {
            let p = CpuExpPhase::from_code(c).unwrap();
            assert_eq!(p as u32, c);
            assert_eq!(p.name(), names[c as usize]);
        }
        assert!(CpuExpPhase::from_code(12).is_none());
        assert_eq!(CpuExpWorkerPhase { phase: 12, ..Default::default() }.name(), "unknown");
    }
}
