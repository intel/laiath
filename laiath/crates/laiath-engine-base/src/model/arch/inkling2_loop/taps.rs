// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Target taps for the draft (S3 WP2, plan.md C-TAP): the INPUT hidden of target layer application id L
//! for each visit, L in `TAP_IDS`. Id 48 is the final-norm output (the LM-head input row), past the
//! 48-entry `build_apps` table. Row `r` of a buffer is absolute position `pos0 + r`; layout
//! `[rows][4][2304]` f32, slot order = `TAP_IDS` order.
//!
//! The ids are defined here once; every reader and writer goes through `tap_slot` / `tap_offset`.

/// Hidden size of every tap row.
pub const TAP_H: usize = 2304;
/// Tap application ids, in slot order (48 = final-norm output).
pub const TAP_IDS: [usize; 4] = [5, 23, 41, 48];
/// Number of taps per row.
pub const N_TAPS: usize = TAP_IDS.len();

/// Slot of application id `app_id`, `None` when it is not tapped.
pub const fn tap_slot(app_id: usize) -> Option<usize> {
    let mut i = 0;
    while i < N_TAPS {
        if TAP_IDS[i] == app_id {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Offset (in f32) of tap `slot` of row `row` in a `[rows][4][TAP_H]` buffer.
pub const fn tap_offset(row: usize, slot: usize) -> usize {
    (row * N_TAPS + slot) * TAP_H
}

/// Total f32 count of a tap buffer of `rows` rows.
pub const fn tap_len(rows: usize) -> usize {
    rows * N_TAPS * TAP_H
}

#[cfg(feature = "sycl")]
pub use dev::Inkling2Taps;

#[cfg(feature = "sycl")]
mod dev {
    use anyhow::{anyhow, Result};
    use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

    /// Device tap buffer `[rows][4][2304]`; allocated only when a draft is loaded (or a dump is requested).
    pub struct Inkling2Taps {
        pub(crate) buf: DeviceBuffer<f32>,
        pub(crate) rows: usize,
    }

    impl Inkling2Taps {
        pub fn alloc(gpu: &GpuDevice, rows: usize) -> Result<Self> {
            let n = super::tap_len(rows.max(1));
            let buf = gpu.alloc::<f32>(n).map_err(|e| anyhow!("inkling2_loop taps alloc {n} f32: {e:?}"))?;
            Ok(Self { buf, rows })
        }

        pub fn rows(&self) -> usize {
            self.rows
        }

        /// Device pointer of tap `slot` of buffer row `row`.
        pub(crate) fn ptr(&self, row: usize, slot: usize) -> *mut f32 {
            assert!(row < self.rows, "inkling2_loop taps: row {row} >= {}", self.rows);
            // SAFETY: `tap_offset(row, slot) + TAP_H <= tap_len(rows)` for `row < rows`, `slot < N_TAPS`.
            unsafe { self.buf.as_mut_ptr().add(super::tap_offset(row, slot)) }
        }

        /// D2H of the first `rows` rows.
        pub fn to_host(&self, rows: usize) -> Result<Vec<f32>> {
            let mut v = vec![0f32; super::tap_len(self.rows.max(1))];
            self.buf.copy_to_host(&mut v).map_err(|e| anyhow!("inkling2_loop taps D2H: {e:?}"))?;
            v.truncate(super::tap_len(rows.min(self.rows)));
            Ok(v)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn tap_order_and_row_layout() {
        assert_eq!(TAP_IDS, [5, 23, 41, 48]);
        assert_eq!(tap_slot(5), Some(0));
        assert_eq!(tap_slot(23), Some(1));
        assert_eq!(tap_slot(41), Some(2));
        assert_eq!(tap_slot(48), Some(3));
        assert_eq!(tap_slot(0), None);
        assert_eq!(tap_slot(47), None);
        assert_eq!(tap_offset(0, 0), 0);
        assert_eq!(tap_offset(0, 3), 3 * TAP_H);
        assert_eq!(tap_offset(1, 0), 4 * TAP_H);
        assert_eq!(tap_offset(3, 2), (3 * 4 + 2) * 2304);
        assert_eq!(tap_len(2), 2 * 4 * 2304);
    }
}
