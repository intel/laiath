// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Seed-only prefill DPAS HD256 fixture.
// Data regeneration: Lcg(FIXTURE_SEED) generates Q/K/V deterministically,
// then gqa_attention (with q_start_pos = kv_len - q_len) produces expected outputs.
// Cached via OnceLock at test startup — computed once, reused across all test functions.
//
// Q/K/V distribution:
//   Q: N(0, 0.0625)  (1/sqrt(256))
//   K: N(0, 0.0625)
//   V: Uniform[-0.5, 0.5]

pub const FIXTURE_SEED: u64 = 0xC0FF_EEBF_16DE_ADBF;
pub const N_Q_HEADS: usize = 16;
pub const N_KV_HEADS: usize = 2;
pub const HEAD_DIM: usize = 256;
pub const Q_LENS: &[usize] = &[512, 4096, 3001];
pub const KV_LENS: &[usize] = &[1024, 4096, 8192, 16384, 32768, 65536, 100000];

/// Return the q_start_pos for a given (q_len, kv_len) combination:
/// Q is placed at the END of the KV cache (realistic prefill).
/// Returns None if q_len > kv_len (invalid for causal prefill).
pub const fn q_start_pos(q_len: usize, kv_len: usize) -> Option<usize> {
    if q_len > kv_len {
        None
    } else {
        Some(kv_len - q_len)
    }
}
