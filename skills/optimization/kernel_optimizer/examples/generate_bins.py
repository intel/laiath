#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Generates real, ABI-correct fixture .bin buffers for
example_input_contract.json's io_buffers.

Targets laiath_esimd_dequant_matvec_q8_0_soa_bf16in
(laiath/crates/laiath-kernels/sycl/esimd_dequant_matvec.cpp:1628-1672),
which the source comment documents as "Used on the Q4_K_M FA attn_k/v
decode path (nrows=512, ncols=2048)" -- this IS the real WL-02 decode-stage
Q8_0 QKV-projection shape/dtype, not a fabricated one.

Layout (SOA, row-major, per submit_q8_0_soa_typed at
esimd_dequant_matvec.cpp:1324-1454):
  scales: fp16[nrows * blocks_per_row]      (contiguous per row)
  values: int8[nrows * blocks_per_row * 32] (contiguous per row)
  input:  bf16 (u16) [ncols]
  output: fp32 [nrows]

Reference math (mirrors the kernel's inner loop exactly, incl. its
truncating bf16->f32 upcast: bits = u16 << 16, reinterpreted as f32):
  output[row] = sum over block b of blocks_per_row:
                   scale[row,b] * sum_{i in 0..32} values[row,b,i] * bf16_to_f32(input[b*32+i])
"""
import struct
import random

NROWS = 512
NCOLS = 2048
QK8_0 = 32
BLOCKS_PER_ROW = NCOLS // QK8_0

random.seed(0xC0FFEE)


def half_bytes(f):
    return struct.pack("<e", f)


def f32_to_bf16(f):
    return (struct.unpack("<I", struct.pack("<f", f))[0] >> 16) & 0xFFFF


def bf16_to_f32(u16_val):
    return struct.unpack("<f", struct.pack("<I", u16_val << 16))[0]


def gen_weight():
    scales_buf = bytearray()
    values_buf = bytearray()
    rows = []
    for _row in range(NROWS):
        row_scales = []
        row_values = []
        for _blk in range(BLOCKS_PER_ROW):
            d = 0.001 + random.random() * 0.02
            scales_buf += half_bytes(d)
            qs = [random.randint(-127, 127) for _ in range(QK8_0)]
            values_buf += struct.pack("<32b", *qs)
            row_scales.append(d)
            row_values.append(qs)
        rows.append((row_scales, row_values))
    return bytes(scales_buf), bytes(values_buf), rows


def gen_input():
    vals_f32 = [random.uniform(-1.0, 1.0) for _ in range(NCOLS)]
    vals_bf16 = [f32_to_bf16(v) for v in vals_f32]
    buf = struct.pack(f"<{NCOLS}H", *vals_bf16)
    # Round-trip through bf16 so the reference math uses the exact same
    # (truncated) input values the kernel will actually read.
    vals_roundtrip = [bf16_to_f32(v) for v in vals_bf16]
    return buf, vals_roundtrip


def compute_reference(rows, input_vals):
    out = []
    for row_scales, row_values in rows:
        total = 0.0
        for b in range(BLOCKS_PER_ROW):
            col0 = b * QK8_0
            d = row_scales[b]
            qs = row_values[b]
            total += d * sum(qs[i] * input_vals[col0 + i] for i in range(QK8_0))
        out.append(total)
    return out


def main():
    import os

    out_dir = os.path.join(os.path.dirname(__file__), "bins")
    os.makedirs(out_dir, exist_ok=True)

    scales_bytes, values_bytes, rows = gen_weight()
    input_bytes, input_vals = gen_input()
    reference = compute_reference(rows, input_vals)
    output_bytes = struct.pack(f"<{NROWS}f", *reference)

    with open(os.path.join(out_dir, "scales.bin"), "wb") as f:
        f.write(scales_bytes)
    with open(os.path.join(out_dir, "values.bin"), "wb") as f:
        f.write(values_bytes)
    with open(os.path.join(out_dir, "input.bin"), "wb") as f:
        f.write(input_bytes)
    with open(os.path.join(out_dir, "output.bin"), "wb") as f:
        f.write(output_bytes)

    print(f"scales.bin: {len(scales_bytes)} bytes (nrows={NROWS}, blocks_per_row={BLOCKS_PER_ROW}, fp16)")
    print(f"values.bin: {len(values_bytes)} bytes (nrows={NROWS}, ncols={NCOLS}, int8)")
    print(f"input.bin:  {len(input_bytes)} bytes ({NCOLS} x bf16)")
    print(f"output.bin: {len(output_bytes)} bytes ({NROWS} x fp32, CPU-computed reference)")


if __name__ == "__main__":
    main()
