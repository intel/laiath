// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! NVFP4 (ggml type 40) layout and CPU reference dequant (contract C-NVFP4).
//!
//! Block = 64 elements = 36 bytes: bytes 0-3 are UE4M3 scales (one per 16-element group),
//! bytes 4-35 are nibbles. In group `g`, byte `4 + 8g + j` holds element `16g + j` in its low
//! nibble and element `16g + 8 + j` in its high nibble (j in 0..8). Value = E2M1[nib] * UE4M3(s);
//! nibble bit 3 is the sign.

/// ggml type id of NVFP4.
pub const GGML_TYPE_NVFP4: u32 = 40;
/// Elements per block.
pub const NVFP4_BLOCK_ELEMS: usize = 64;
/// Bytes per block.
pub const NVFP4_BLOCK_BYTES: usize = 36;

const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// Decode an unsigned E4M3 scale byte; `0` and `0x7F` decode to 0.
pub fn ue4m3_to_f32(s: u8) -> f32 {
    if s == 0 || s == 0x7F {
        return 0.0;
    }
    let exp = ((s >> 3) & 0x0F) as i32;
    let man = (s & 0x07) as f32;
    if exp == 0 {
        man * 2f32.powi(-9)
    } else {
        (1.0 + man / 8.0) * 2f32.powi(exp - 7)
    }
}

/// Row bytes for `cols` elements; `cols % 64 != 0` is a load error naming the tensor.
pub fn nvfp4_row_bytes(tensor: &str, cols: usize) -> Result<usize, anyhow::Error> {
    if cols % NVFP4_BLOCK_ELEMS != 0 {
        anyhow::bail!(
            "tensor {tensor}: NVFP4 (type 40) needs cols % {NVFP4_BLOCK_ELEMS} == 0, got cols={cols}"
        );
    }
    Ok(cols / NVFP4_BLOCK_ELEMS * NVFP4_BLOCK_BYTES)
}

/// Dequantise one 36-byte block into 64 f32 values.
pub fn dequant_block(b: &[u8; NVFP4_BLOCK_BYTES], out: &mut [f32; NVFP4_BLOCK_ELEMS]) {
    for g in 0..4 {
        let scale = ue4m3_to_f32(b[g]);
        for j in 0..8 {
            let byte = b[4 + 8 * g + j];
            out[16 * g + j] = nib(byte & 0x0F) * scale;
            out[16 * g + 8 + j] = nib(byte >> 4) * scale;
        }
    }
}

fn nib(n: u8) -> f32 {
    let v = E2M1[(n & 7) as usize];
    if n & 8 != 0 { -v } else { v }
}

/// Dequantise a whole row (`src.len()` must be a multiple of 36); returns `src.len()/36*64` values.
pub fn dequant_row(src: &[u8]) -> Vec<f32> {
    assert!(src.len() % NVFP4_BLOCK_BYTES == 0, "NVFP4 row bytes {} not a multiple of 36", src.len());
    let mut out = Vec::with_capacity(src.len() / NVFP4_BLOCK_BYTES * NVFP4_BLOCK_ELEMS);
    let mut tmp = [0f32; NVFP4_BLOCK_ELEMS];
    for blk in src.chunks_exact(NVFP4_BLOCK_BYTES) {
        let arr: &[u8; NVFP4_BLOCK_BYTES] = blk.try_into().unwrap();
        dequant_block(arr, &mut tmp);
        out.extend_from_slice(&tmp);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(scales: [u8; 4], nibbles: [u8; 32]) -> [u8; 36] {
        let mut b = [0u8; 36];
        b[..4].copy_from_slice(&scales);
        b[4..].copy_from_slice(&nibbles);
        b
    }

    fn deq(b: &[u8; 36]) -> [f32; 64] {
        let mut o = [0f32; 64];
        dequant_block(b, &mut o);
        o
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn nvfp4_block_size_and_row_bytes() {
        assert_eq!(NVFP4_BLOCK_ELEMS, 64);
        assert_eq!(NVFP4_BLOCK_BYTES, 36);
        assert_eq!(nvfp4_row_bytes("t", 128).unwrap(), 72);
        let e = nvfp4_row_bytes("blk.0.ffn_gate_exps.weight", 100).unwrap_err().to_string();
        assert!(e.contains("blk.0.ffn_gate_exps.weight"), "{e}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn nvfp4_ue4m3_decode_table() {
        assert_eq!(ue4m3_to_f32(0x00), 0.0);
        assert_eq!(ue4m3_to_f32(0x7F), 0.0);
        assert_eq!(ue4m3_to_f32(0x01), 2f32.powi(-9)); // subnormal
        assert_eq!(ue4m3_to_f32(0x07), 7.0 * 2f32.powi(-9));
        assert_eq!(ue4m3_to_f32(0x38), 1.0); // exp 7, man 0
        assert_eq!(ue4m3_to_f32(0x7E), 448.0); // max: (1+6/8)*2^8
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn nvfp4_dequant_cases() {
        // zero scales -> zeros regardless of nibbles
        let o = deq(&block([0, 0x7F, 0, 0x7F], [0xFF; 32]));
        assert!(o.iter().all(|v| *v == 0.0));

        // unit scale, element order: byte j low = elem j, high = elem 8+j
        let mut n = [0u8; 32];
        for j in 0..8 {
            n[j] = (j as u8) | (((7 - j) as u8) << 4);
        }
        let o = deq(&block([0x38, 0, 0, 0], n));
        for j in 0..8 {
            assert_eq!(o[j], E2M1[j]);
            assert_eq!(o[8 + j], E2M1[7 - j]);
        }
        assert!(o[16..].iter().all(|v| *v == 0.0));

        // sign bit and max: nibble 0xF = -6, scale 448 -> -2688; nibble 0x7 = +2688
        let mut n = [0u8; 32];
        n[8] = 0x7F; // group 1, j=0: low nibble=F (-6), high nibble=7 (+6)
        let o = deq(&block([0, 0x7E, 0, 0], n));
        assert_eq!(o[16], -6.0 * 448.0);
        assert_eq!(o[24], 6.0 * 448.0);

        // subnormal scale in group 3, group scales independent
        let mut n = [0u8; 32];
        n[24] = 0x22; // low=2 (1.0), high=2 (1.0)
        let o = deq(&block([0x38, 0x38, 0x38, 0x01], n));
        assert_eq!(o[48], 2f32.powi(-9));
        assert_eq!(o[56], 2f32.powi(-9));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn nvfp4_dequant_row_two_blocks() {
        let mut src = Vec::new();
        src.extend_from_slice(&block([0x38; 4], [0x11; 32]));
        src.extend_from_slice(&block([0x40; 4], [0x99; 32]));
        let r = dequant_row(&src);
        assert_eq!(r.len(), 128);
        assert!(r[..64].iter().all(|v| *v == 0.5));
        assert!(r[64..].iter().all(|v| *v == -1.0 * 2.0 * 0.5)); // 0x99: -0.5 * scale 2.0
    }
}
