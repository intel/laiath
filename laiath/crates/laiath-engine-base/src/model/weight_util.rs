// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Shared GGUF tensor utility functions.
//
// Extracted from weights.rs to eliminate duplication.
// weights.rs re-exports these so existing callers are unaffected.

use super::gguf::{GgufFile, TensorInfo};

/// Byte sizes per element for GGML quant types (for block-quantized types, this is per-block average).
pub(crate) fn ggml_type_size(dtype: u32) -> usize {
    match dtype {
        0 => 4,   // F32
        1 => 2,   // F16
        2 => 18,  // Q4_0: 18 bytes per 32 elements
        7 => 24,  // Q5_1: 24 bytes per 32 elements (d:fp16 + m:fp16 + qh:4B + qs:16B)
        8 => 34,  // Q8_0: 34 bytes per 32 elements
        11 => 110, // Q3_K: 110 bytes per 256 elements
        12 => 144, // Q4_K: 144 bytes per 256 elements
        13 => 176, // Q5_K: 176 bytes per 256 elements
        14 => 210, // Q6_K: 210 bytes per 256 elements
        30 => 2,  // BF16
        16 => 66,  // IQ2_XXS: 66 bytes per 256 elements
        18 => 98,  // IQ3_XXS: 98 bytes per 256 elements
        20 => 18,  // IQ4_NL: 18 bytes per 32 elements
        21 => 110, // IQ3_S: 110 bytes per 256 elements
        22 => 82,  // IQ2_S: 82 bytes per 256 elements
        23 => 136, // IQ4_XS: 136 bytes per 256 elements
        29 => 56,  // IQ1_M: 56 bytes per 256 elements
        42 => 18,  // Q2_0: 18 bytes per 64 elements
        40 => 36,  // NVFP4: 36 bytes per 64 elements (4 UE4M3 scales + 32 nibble bytes)
        143 => 28, // PTQ1_0: 28 bytes per 128 elements (qs:24B + qh:2B + d:fp16)
        _ => panic!("unsupported ggml type: {dtype}"),
    }
}

pub(crate) fn ggml_block_size(dtype: u32) -> usize {
    match dtype {
        0 | 1 | 30 => 1,
        2 | 7 | 8 | 20 => 32,
        11 | 12 | 13 | 14 | 16 | 18 | 21 | 22 | 23 | 29 => 256,
        42 | 40 => 64,
        143 => 128,
        _ => panic!("unsupported ggml type: {dtype}"),
    }
}

/// Total byte size for a tensor.
pub fn tensor_byte_size(info: &TensorInfo) -> usize {
    let n_elements = info.n_elements as usize;
    let block_sz = ggml_block_size(info.dtype);
    let type_sz = ggml_type_size(info.dtype);
    (n_elements / block_sz) * type_sz
}

/// Compute total byte size for `n_elements` in a given ggml quant type.
pub fn tensor_byte_size_for_dtype(dtype: u32, n_elements: usize) -> usize {
    let block_sz = ggml_block_size(dtype);
    let type_sz = ggml_type_size(dtype);
    (n_elements / block_sz) * type_sz
}

/// Fallible zeroed host buffer for load-time weight staging / SOA conversion.
///
/// `vec![0u8; len]` aborts the whole process through Rust's default OOM
/// handler (bare `memory allocation of N bytes failed`, no context, no clean
/// exit) when host RAM / commit is exhausted — CI #1275 on the PTL test box died that
/// way on the 128 MiB Q4_K `qs` plane of the first MoE layer, right after a
/// ~21 GB UMA weight load. Returning an error instead propagates through
/// `EngineStateError::WeightsLoad` -> `engine_init failed`, so the server
/// exits promptly with a diagnosable message. Same zero-initialized semantics
/// as `vec![0u8; len]` (uses `alloc_zeroed`, so no extra memset).
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn try_host_zeroed(len: usize, what: &str) -> Result<Vec<u8>, anyhow::Error> {
    if len == 0 {
        return Ok(Vec::new());
    }
    let layout = std::alloc::Layout::array::<u8>(len)
        .map_err(|_| anyhow::anyhow!("host buffer for {what}: size {len} bytes overflows"))?;
    // SAFETY: `layout` has non-zero size (len > 0 checked above).
    let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
    if ptr.is_null() {
        anyhow::bail!(
            "host RAM allocation of {len} bytes ({:.1} MiB) for {what} failed during weight \
             load/SOA conversion: system memory (commit) exhausted. On UMA iGPUs the \
             device-side weight arenas (see the `[arena] cum_device_only` log lines) are \
             backed by the same system RAM; free host memory (stale processes, other \
             GPU/model consumers) or use a smaller model.",
            len as f64 / (1024.0 * 1024.0),
        );
    }
    // SAFETY: `ptr` was returned by the global allocator for exactly
    // `Layout::array::<u8>(len)` (size `len`, align 1) and is fully
    // zero-initialized, so it is a valid `Vec<u8>` buffer with
    // length == capacity == `len`.
    Ok(unsafe { Vec::from_raw_parts(ptr, len, len) })
}

/// Query the actual ggml dtype for a named tensor in the GGUF file.
/// Returns the raw GGUF type code: 0=F32, 1=F16, 8=Q8_0, 12=Q4_K, 13=Q5_K,
/// 14=Q6_K, 30=BF16. Returns 0 (F32) if the tensor is not found.
pub fn tensor_dtype(gguf: &GgufFile, name: &str) -> u32 {
    gguf.tensor_map.get(name)
        .map(|&idx| gguf.tensors[idx].dtype)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::try_host_zeroed;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none",
        api="none", judgment="deterministic-assert",
    )]
    #[test]
    fn try_host_zeroed_returns_zeroed_buffer_of_requested_len() {
        let v = try_host_zeroed(4096, "test").expect("small alloc must succeed");
        assert_eq!(v.len(), 4096);
        assert!(v.iter().all(|&b| b == 0));
        assert!(try_host_zeroed(0, "test").expect("zero-len").is_empty());
    }
}

#[cfg(test)]
mod cov_tests {
    use super::{ggml_block_size, ggml_type_size, tensor_byte_size_for_dtype, try_host_zeroed};

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ggml_q3_k_block_and_type_size() {
        // Q3_K (ggml type 11): 256 elements per block, 110 bytes per block.
        assert_eq!(ggml_block_size(11), 256);
        assert_eq!(ggml_type_size(11), 110);
        assert_eq!(tensor_byte_size_for_dtype(11, 512), 220);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp22a2_tensor_byte_size_for_dtype_matches_block_math() {
        // F32: 1 elem/block, 4 B; Q8_0: 32 elem/block, 34 B; Q4_K: 256/144; BF16: 2 B.
        assert_eq!(tensor_byte_size_for_dtype(0, 10), 40);
        assert_eq!(tensor_byte_size_for_dtype(8, 64), 68);
        assert_eq!(tensor_byte_size_for_dtype(12, 512), 288);
        assert_eq!(tensor_byte_size_for_dtype(30, 7), 14);
        assert_eq!(tensor_byte_size_for_dtype(0, 0), 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp22a2_try_host_zeroed_layout_overflow_is_error() {
        // usize::MAX exceeds isize::MAX, so Layout::array fails (map_err closure).
        let err = try_host_zeroed(usize::MAX, "wp22a2-buf").expect_err("must overflow");
        let msg = err.to_string();
        assert!(msg.contains("wp22a2-buf"), "{msg}");
        assert!(msg.contains("overflows"), "{msg}");
    }
}
