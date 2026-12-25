// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Host-side row-index table shared by the DSpark radix draft gather (seed,
//! WP-DR3) and scatter (publish, WP-DR4). Builds without `sycl`.
//!
//! plan-radix-dspark.md §4.3 (C-DR-IDX): for absolute token `t`, `b =
//! block_refs[t / page]`, `r = t % page`, and with the pool layer buffer viewed
//! as rows of `hd` elements the pool row of `(t, h)` is
//! `(b * page + r) * n_kv + h`.

/// Pool row index of every token `t < len` for kv head `h`.
///
/// `block_refs` must cover `ceil(len / page)` blocks (caller invariant; a short
/// table panics on the index).
pub fn draft_row_indices(
    block_refs: &[u32],
    page: usize,
    n_kv: usize,
    h: usize,
    len: usize,
) -> Vec<i32> {
    assert!(page > 0 && h < n_kv, "draft_row_indices: page={page} h={h} n_kv={n_kv}");
    (0..len)
        .map(|t| {
            let b = block_refs[t / page] as usize;
            let r = t % page;
            ((b * page + r) * n_kv + h) as i32
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::draft_row_indices;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none",
        api="none", judgment="deterministic-assert",
    )]
    #[test]
    fn draft_row_indices_table() {
        let refs = [5u32, 2, 7];
        for h in 0..2usize {
            let v = draft_row_indices(&refs, 64, 2, h, 150);
            assert_eq!(v.len(), 150);
            let h = h as i32;
            assert_eq!(v[0], 640 + h);
            assert_eq!(v[63], 766 + h);
            assert_eq!(v[64], 256 + h);
            assert_eq!(v[149], 938 + h);
        }
        // distinct per head (the scatter kernel requires distinct indices)
        let a = draft_row_indices(&refs, 64, 2, 0, 150);
        let b = draft_row_indices(&refs, 64, 2, 1, 150);
        assert!(a.iter().zip(&b).all(|(x, y)| x != y));
    }
}
