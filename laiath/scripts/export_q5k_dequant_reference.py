#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Q5_K dequant reference fixture for `test_q5k_dequant_vs_pytorch`.

Fixes the missing-generator half of issue #1184. The test's fixture
(`q5k_weight_f32.npy`) previously existed only as an un-regenerable,
provenance-less `[4, 512]` crop: no script in the repo produced it, and
nothing recorded which layer / expert / rows it came from, so no test
could prove it was comparing the kernel against the *same* weight the
PyTorch side was derived from.

This script exports a **matched pair** for one concrete slice:

  * the raw GGUF **Q5_K super-block bytes** (kernel input), and
  * the **bf16 checkpoint weights** for the exact same elements
    (PyTorch reference, cast bf16 -> f32),

plus a `meta.json` recording the full provenance (source paths + sha256,
tensor names, layer / expert / row range) so the correspondence is
machine-checkable rather than assumed.

Follows `skills/kernel/laiath-pytorch-validation.md`'s "GGUF-Spec Kernels"
pattern and the `reference_data_dequant/q4_k_*.npy` fixture layout already
consumed by the sibling `test_dequant_matvec_q4_k_vs_pytorch`.

No torch / transformers dependency: both files are read by seeking directly
to the relevant byte range (the bf16 slice is contiguous), so this does not
materialize the 70 GB checkpoint.

Usage (--gguf defaults to $LAIATH_MODEL_DIR/Qwen3.6-35B-A3B-GGUF/<file>;
--checkpoint is required):
    python export_q5k_dequant_reference.py \
        --gguf       $LAIATH_MODEL_DIR/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf \
        --checkpoint <path-to-HF-checkpoint>/Qwen3.6-35B-A3B \
        --output-root <repo>/laiath

Writes:
    reference_data_q5k_dequant/q5_k_weight.npy uint8 raw Q5_K blocks [4*2*176]
    reference_data_q5k_dequant/q5_k_bf16.npy   float32 [4, 512] PyTorch reference
    reference_data_q5k_dequant/q5_k_shape.npy  int32 [nrows, ncols]
    reference_data_q5k_dequant/q5_k_meta.json  provenance record
"""
import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np

# --- Slice selection -------------------------------------------------------
# Layer 0 is the first MoE layer and is Q5_K in this UD quant (layers 34/38/39
# are Q6_K/Q8_0 -- see docs/models/qwen3.6-35b-a3b/roofline/). Expert 0, first
# 4 output rows, all 512 input columns => [4, 512], matching the shape the
# historical fixture used (and asserted by laiath-core's
# test_q5k_reference_data_valid).
LAYER = 0
EXPERT = 0
ROW_START = 0
NROWS = 4

GGUF_TENSOR = f"blk.{LAYER}.ffn_down_exps.weight"
HF_TENSOR = f"model.language_model.layers.{LAYER}.mlp.experts.down_proj"

QK_K = 256
BLOCK_Q5_K_SIZE = 176  # d(2) + dmin(2) + scales(12) + qh(32) + qs(128)

GGML_TYPE_Q5_K = 13


# --- GGUF ------------------------------------------------------------------
class _Reader:
    def __init__(self, f):
        self.f = f

    def raw(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise EOFError("short read")
        return b

    def u32(self):
        return struct.unpack("<I", self.raw(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.raw(8))[0]

    def string(self):
        return self.raw(self.u64()).decode("utf-8")

    def value(self, t):
        simple = {
            0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2),
            4: ("<I", 4), 5: ("<i", 4), 6: ("<f", 4), 7: ("<?", 1),
            10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8),
        }
        if t == 8:
            return self.string()
        if t == 9:
            et = self.u32()
            n = self.u64()
            return [self.value(et) for _ in range(n)]
        fmt, size = simple[t]
        return struct.unpack(fmt, self.raw(size))[0]


def read_gguf_q5k_slice(gguf_path: Path):
    """Return (raw_block_bytes, per_expert_dims) for the chosen slice.

    GGUF stores `ffn_down_exps` as [ne0=ncols(in), ne1=nrows(out), ne2=experts]
    with ne0 fastest-varying, i.e. each expert is a row-major [nrows, ncols]
    matrix -- the same orientation as a torch `nn.Linear` weight. Q5_K packs
    each run of 256 elements into one 176-byte super-block, so a row of
    `ncols` elements occupies `ncols/256 * 176` contiguous bytes.
    """
    with open(gguf_path, "rb") as f:
        r = _Reader(f)
        if r.raw(4) != b"GGUF":
            raise ValueError(f"{gguf_path} is not a GGUF file")
        r.u32()  # version
        n_tensors = r.u64()
        n_kv = r.u64()

        alignment = 32
        for _ in range(n_kv):
            key = r.string()
            val = r.value(r.u32())
            if key == "general.alignment":
                alignment = int(val)

        found = None
        for _ in range(n_tensors):
            name = r.string()
            dims = [r.u64() for _ in range(r.u32())]
            ttype = r.u32()
            offset = r.u64()
            if name == GGUF_TENSOR:
                found = (dims, ttype, offset)

        if found is None:
            raise KeyError(f"{GGUF_TENSOR} not found in {gguf_path}")
        dims, ttype, offset = found
        if ttype != GGML_TYPE_Q5_K:
            raise ValueError(
                f"{GGUF_TENSOR} is ggml type {ttype}, expected Q5_K ({GGML_TYPE_Q5_K}). "
                "Different UD quants assign this tensor different types -- pick a "
                "layer that is actually Q5_K."
            )

        ncols, nrows_total, n_experts = int(dims[0]), int(dims[1]), int(dims[2])
        if ncols % QK_K:
            raise ValueError(f"ncols={ncols} is not a multiple of {QK_K}")

        # Tensor data begins after the header, padded up to `alignment`.
        data_start = (f.tell() + alignment - 1) // alignment * alignment

        blocks_per_row = ncols // QK_K
        row_bytes = blocks_per_row * BLOCK_Q5_K_SIZE
        expert_bytes = nrows_total * row_bytes

        f.seek(data_start + offset + EXPERT * expert_bytes + ROW_START * row_bytes)
        raw = f.read(NROWS * row_bytes)
        if len(raw) != NROWS * row_bytes:
            raise EOFError("short read of Q5_K blocks")

    return raw, (n_experts, nrows_total, ncols)


# --- safetensors -----------------------------------------------------------
def read_bf16_slice(ckpt_dir: Path):
    """Return the bf16->f32 [NROWS, ncols] slice matching the GGUF selection."""
    index = json.loads((ckpt_dir / "model.safetensors.index.json").read_text())
    shard = ckpt_dir / index["weight_map"][HF_TENSOR]

    with open(shard, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
        entry = header[HF_TENSOR]
        if entry["dtype"] != "BF16":
            raise ValueError(f"{HF_TENSOR} dtype is {entry['dtype']}, expected BF16")

        # Fused expert tensor: [n_experts, out_features, in_features]
        # == [experts, nrows, ncols], i.e. the same per-expert row-major
        # orientation as the GGUF tensor -- no transpose.
        n_experts, nrows_total, ncols = (int(d) for d in entry["shape"])
        data_start = 8 + header_len + entry["data_offsets"][0]

        first = (EXPERT * nrows_total + ROW_START) * ncols
        f.seek(data_start + first * 2)
        buf = f.read(NROWS * ncols * 2)
        if len(buf) != NROWS * ncols * 2:
            raise EOFError("short read of bf16 slice")

    # bf16 -> f32 is an exact left-shift into the f32 high half.
    bits = np.frombuffer(buf, dtype="<u2").astype(np.uint32) << 16
    return bits.view(np.float32).reshape(NROWS, ncols), (n_experts, nrows_total, ncols)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    repo_laiath = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gguf", type=Path, default=None,
                    help="source GGUF (default: $LAIATH_MODEL_DIR/Qwen3.6-35B-A3B-GGUF/"
                         "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf)")
    ap.add_argument("--checkpoint", type=Path,
                    required=True,
                    help="HF safetensors checkpoint directory (Qwen3.6-35B-A3B)")
    ap.add_argument("--output-root", type=Path, default=repo_laiath,
                    help="directory holding reference_data_* (default: laiath/)")
    ap.add_argument("--skip-sha", action="store_true",
                    help="skip hashing the multi-GB sources (faster, less provenance)")
    args = ap.parse_args()
    if args.gguf is None:
        model_dir = os.environ.get("LAIATH_MODEL_DIR")
        if not model_dir:
            ap.error("--gguf not given and LAIATH_MODEL_DIR is unset: set LAIATH_MODEL_DIR to the model root")
        args.gguf = Path(model_dir) / "Qwen3.6-35B-A3B-GGUF" / "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"

    raw, gguf_dims = read_gguf_q5k_slice(args.gguf)
    bf16, hf_dims = read_bf16_slice(args.checkpoint)

    if gguf_dims != hf_dims:
        raise ValueError(
            f"GGUF tensor dims {gguf_dims} != checkpoint dims {hf_dims}; the two "
            "files are not the same model/orientation -- refusing to emit a "
            "fixture whose two halves do not correspond."
        )
    n_experts, nrows_total, ncols = gguf_dims

    # Deliberately NOT `reference_data_dequant/`: the Q4_0/Q4_K/Q8_0 tests in
    # the same test file guard on that directory *existing* and then load their
    # own `q{4_0,4_k,8_0}_*.npy` unconditionally. Creating it here — with only
    # the Q5_K files in it — would flip those three from "skip" to "panic on
    # missing file". Q5_K gets its own directory so their behaviour is
    # untouched.
    dequant_dir = args.output_root / "reference_data_q5k_dequant"
    dequant_dir.mkdir(parents=True, exist_ok=True)

    np.save(dequant_dir / "q5_k_weight.npy", np.frombuffer(raw, dtype=np.uint8))
    np.save(dequant_dir / "q5_k_bf16.npy", bf16)
    np.save(dequant_dir / "q5_k_shape.npy",
            np.array([NROWS, ncols], dtype=np.int32))

    meta = {
        "issue": "1184",
        "generator": "laiath/scripts/export_q5k_dequant_reference.py",
        "gguf_path": str(args.gguf),
        "gguf_sha256": None if args.skip_sha else sha256(args.gguf),
        "gguf_tensor": GGUF_TENSOR,
        "gguf_quant": "Q5_K",
        "checkpoint_path": str(args.checkpoint),
        "hf_tensor": HF_TENSOR,
        "hf_dtype": "BF16",
        "layer": LAYER,
        "expert": EXPERT,
        "row_start": ROW_START,
        "nrows": NROWS,
        "ncols": ncols,
        "tensor_experts": n_experts,
        "tensor_rows": nrows_total,
        "block_bytes": BLOCK_Q5_K_SIZE,
        "raw_bytes": len(raw),
    }
    (dequant_dir / "q5_k_meta.json").write_text(json.dumps(meta, indent=2))

    print(f"tensor {GGUF_TENSOR}: experts={n_experts} rows={nrows_total} cols={ncols}")
    print(f"slice  layer={LAYER} expert={EXPERT} rows={ROW_START}..{ROW_START + NROWS}")
    print(f"raw Q5_K bytes : {len(raw)}")
    print(f"bf16 reference : shape={bf16.shape} "
          f"range=[{bf16.min():.6f}, {bf16.max():.6f}] max_abs={np.abs(bf16).max():.6f}")
    print(f"wrote -> {dequant_dir}")


if __name__ == "__main__":
    main()
