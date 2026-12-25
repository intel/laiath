#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Convert Qwen3.6-35B-A3B MTP weights from BF16 safetensors to GGUF.

Reads MTP tensors from the official HuggingFace safetensors (shards 25+26 of 26),
quantizes weight matrices to Q8_0, keeps norms as F32, and writes a single
GGUF file that LAIATH's MtpHeadWeights::load() can read.

Key differences from Qwen3.5 converter:
  - Expert weights are pre-packed: gate_up_proj [256, 1024, 2048] instead of
    256 individual gate_proj + up_proj tensors.  We split gate_up_proj into
    gate_exps [256*512, 2048] and up_exps [256*512, 2048].
  - down_proj is already [256, 2048, 512], just reshape to [256*2048, 512].
  - BF16 is read via raw bytes (no PyTorch dependency).
  - GemmaRMSNorm +1 applied to all norm weights (learned from skill bug #1).

Tensor name mapping (HF safetensors -> GGUF):
  mtp.fc.weight                                    -> mtp.fc.weight
  mtp.pre_fc_norm_embedding.weight                 -> mtp.enorm.weight
  mtp.pre_fc_norm_hidden.weight                    -> mtp.hnorm.weight
  mtp.norm.weight                                  -> mtp.output_norm.weight
  mtp.layers.0.input_layernorm.weight              -> mtp.blk.0.attn_norm.weight
  mtp.layers.0.post_attention_layernorm.weight     -> mtp.blk.0.ffn_norm.weight
  mtp.layers.0.self_attn.q_proj.weight             -> mtp.blk.0.attn_q.weight
  mtp.layers.0.self_attn.k_proj.weight             -> mtp.blk.0.attn_k.weight
  mtp.layers.0.self_attn.v_proj.weight             -> mtp.blk.0.attn_v.weight
  mtp.layers.0.self_attn.o_proj.weight             -> mtp.blk.0.attn_output.weight
  mtp.layers.0.self_attn.q_norm.weight             -> mtp.blk.0.attn_q_norm.weight
  mtp.layers.0.self_attn.k_norm.weight             -> mtp.blk.0.attn_k_norm.weight
  mtp.layers.0.mlp.gate.weight                     -> mtp.blk.0.ffn_gate_inp.weight
  mtp.layers.0.mlp.experts.gate_up_proj[:,:512,:]  -> mtp.blk.0.ffn_gate_exps.weight
  mtp.layers.0.mlp.experts.gate_up_proj[:,512:,:]  -> mtp.blk.0.ffn_up_exps.weight
  mtp.layers.0.mlp.experts.down_proj               -> mtp.blk.0.ffn_down_exps.weight
  mtp.layers.0.mlp.shared_expert.gate_proj.weight  -> mtp.blk.0.ffn_gate_shexp.weight
  mtp.layers.0.mlp.shared_expert.up_proj.weight    -> mtp.blk.0.ffn_up_shexp.weight
  mtp.layers.0.mlp.shared_expert.down_proj.weight  -> mtp.blk.0.ffn_down_shexp.weight
  mtp.layers.0.mlp.shared_expert_gate.weight       -> mtp.blk.0.ffn_gate_inp_shexp.weight

Usage:
  python convert_mtp_36_safetensors_to_gguf.py <safetensors_dir> <output_gguf>

Example:
  python convert_mtp_36_safetensors_to_gguf.py ^
    <hf-cache>/hub/models--Qwen--Qwen3.6-35B-A3B/snapshots/7da1103448ba36029c34ce1a9a741dfe93ee0c50 ^
    $LAIATH_MODEL_DIR/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-MTP.gguf
"""

import sys
import os
import json
import struct
import numpy as np

# ========== BF16 -> F32 ==========

def bf16_to_f32(raw_bytes):
    """Convert raw BF16 bytes to F32 numpy array."""
    u16 = np.frombuffer(raw_bytes, dtype=np.uint16)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def load_safetensor_bf16(path, tensor_name):
    """Load a single BF16 tensor from safetensors file, return as F32 ndarray."""
    with open(path, 'rb') as f:
        header_size = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(header_size))
        data_start = 8 + header_size

    info = header[tensor_name]
    offsets = info['data_offsets']
    nbytes = offsets[1] - offsets[0]

    with open(path, 'rb') as f:
        f.seek(data_start + offsets[0])
        raw = f.read(nbytes)

    return bf16_to_f32(raw).reshape(info['shape'])


def list_mtp_tensors(path):
    """List all MTP tensor names in a safetensors file."""
    with open(path, 'rb') as f:
        header_size = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(header_size))
    return [k for k in header.keys() if k != '__metadata__' and 'mtp' in k.lower()]

# ========== Q8_0 quantization ==========
QK8_0 = 32

def quantize_q8_0(tensor_f32: np.ndarray) -> bytes:
    """Quantize a float32 tensor to Q8_0 format."""
    assert tensor_f32.dtype == np.float32
    n = tensor_f32.size
    assert n % QK8_0 == 0, f"tensor size {n} not multiple of {QK8_0}"

    n_blocks = n // QK8_0
    data = tensor_f32.reshape(n_blocks, QK8_0)

    result = bytearray()
    for block in data:
        amax = np.max(np.abs(block))
        scale = amax / 127.0 if amax > 0 else 0.0
        if scale > 0:
            qs = np.round(block / scale).astype(np.int8)
        else:
            qs = np.zeros(QK8_0, dtype=np.int8)
        result += struct.pack('<e', np.float16(scale))
        result += qs.tobytes()

    return bytes(result)


# ========== GGUF writer ==========
GGUF_MAGIC = 0x46554747
GGUF_VERSION = 3
GGML_TYPE_F32 = 0
GGML_TYPE_Q8_0 = 8

def write_gguf_header(f, n_tensors, n_kv):
    f.write(struct.pack('<I', GGUF_MAGIC))
    f.write(struct.pack('<I', GGUF_VERSION))
    f.write(struct.pack('<Q', n_tensors))
    f.write(struct.pack('<Q', n_kv))

def write_gguf_string(f, s):
    encoded = s.encode('utf-8')
    f.write(struct.pack('<Q', len(encoded)))
    f.write(encoded)

def write_gguf_kv_string(f, key, value):
    write_gguf_string(f, key)
    f.write(struct.pack('<I', 8))
    write_gguf_string(f, value)

def write_gguf_kv_u32(f, key, value):
    write_gguf_string(f, key)
    f.write(struct.pack('<I', 4))
    f.write(struct.pack('<I', value))

def write_gguf_kv_f32(f, key, value):
    write_gguf_string(f, key)
    f.write(struct.pack('<I', 6))
    f.write(struct.pack('<f', value))

def write_gguf_tensor_info(f, name, shape, dtype, offset):
    write_gguf_string(f, name)
    f.write(struct.pack('<I', len(shape)))
    for dim in shape:
        f.write(struct.pack('<Q', dim))
    f.write(struct.pack('<I', dtype))
    f.write(struct.pack('<Q', offset))


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)

    safetensors_dir = sys.argv[1]
    output_path = sys.argv[2]

    # Qwen3.6 uses 26 shards; MTP is in shards 25 and 26
    s25 = os.path.join(safetensors_dir, 'model-00025-of-00026.safetensors')
    s26 = os.path.join(safetensors_dir, 'model-00026-of-00026.safetensors')

    for p in [s25, s26]:
        if not os.path.exists(p):
            print(f"ERROR: {p} not found")
            sys.exit(1)

    print("Loading MTP tensors from Qwen3.6 safetensors (BF16 -> F32)...")

    # Build shard -> tensor name mapping
    shard_map = {}
    for shard_path in [s25, s26]:
        names = list_mtp_tensors(shard_path)
        for name in names:
            shard_map[name] = shard_path

    print(f"  Found {len(shard_map)} MTP tensors across 2 shards")

    # Load all MTP tensors
    mtp_raw = {}
    for name, shard_path in sorted(shard_map.items()):
        t = load_safetensor_bf16(shard_path, name)
        mtp_raw[name] = t
        print(f"  {name}: {list(t.shape)} -> F32")

    # ---- Build GGUF tensors ----
    n_experts = 256
    intermediate = 512

    # Non-expert tensor name mapping
    name_map = {
        'mtp.fc.weight': 'mtp.fc.weight',
        'mtp.pre_fc_norm_embedding.weight': 'mtp.enorm.weight',
        'mtp.pre_fc_norm_hidden.weight': 'mtp.hnorm.weight',
        'mtp.norm.weight': 'mtp.output_norm.weight',
        'mtp.layers.0.input_layernorm.weight': 'mtp.blk.0.attn_norm.weight',
        'mtp.layers.0.post_attention_layernorm.weight': 'mtp.blk.0.ffn_norm.weight',
        'mtp.layers.0.self_attn.q_proj.weight': 'mtp.blk.0.attn_q.weight',
        'mtp.layers.0.self_attn.k_proj.weight': 'mtp.blk.0.attn_k.weight',
        'mtp.layers.0.self_attn.v_proj.weight': 'mtp.blk.0.attn_v.weight',
        'mtp.layers.0.self_attn.o_proj.weight': 'mtp.blk.0.attn_output.weight',
        'mtp.layers.0.self_attn.q_norm.weight': 'mtp.blk.0.attn_q_norm.weight',
        'mtp.layers.0.self_attn.k_norm.weight': 'mtp.blk.0.attn_k_norm.weight',
        'mtp.layers.0.mlp.gate.weight': 'mtp.blk.0.ffn_gate_inp.weight',
        'mtp.layers.0.mlp.shared_expert.gate_proj.weight': 'mtp.blk.0.ffn_gate_shexp.weight',
        'mtp.layers.0.mlp.shared_expert.up_proj.weight': 'mtp.blk.0.ffn_up_shexp.weight',
        'mtp.layers.0.mlp.shared_expert.down_proj.weight': 'mtp.blk.0.ffn_down_shexp.weight',
        'mtp.layers.0.mlp.shared_expert_gate.weight': 'mtp.blk.0.ffn_gate_inp_shexp.weight',
    }

    # Norm tensors (keep as F32)
    f32_tensors = {
        'mtp.enorm.weight', 'mtp.hnorm.weight', 'mtp.output_norm.weight',
        'mtp.blk.0.attn_norm.weight', 'mtp.blk.0.ffn_norm.weight',
        'mtp.blk.0.attn_q_norm.weight', 'mtp.blk.0.attn_k_norm.weight',
        'mtp.blk.0.ffn_gate_inp.weight',
        'mtp.blk.0.ffn_gate_inp_shexp.weight',
    }

    # GemmaRMSNorm: add +1 to norm weights (skill bug #1 — Qwen3.5/3.6 use
    # GemmaRMSNorm ((1+w)*x/rms), llama.cpp GGUF convention pre-adds +1 so
    # standard RMSNorm on GGUF weights = Gemma semantics)
    # NOTE: router (ffn_gate_inp) and shared_expert_gate are NOT norms, skip +1.
    gemma_norm_tensors = {
        'mtp.enorm.weight', 'mtp.hnorm.weight', 'mtp.output_norm.weight',
        'mtp.blk.0.attn_norm.weight', 'mtp.blk.0.ffn_norm.weight',
        'mtp.blk.0.attn_q_norm.weight', 'mtp.blk.0.attn_k_norm.weight',
    }

    gguf_tensors = {}  # name -> (ggml_type, shape, data_bytes)

    # Process non-expert tensors
    for hf_name, gguf_name in name_map.items():
        if hf_name not in mtp_raw:
            print(f"  WARNING: {hf_name} not found in safetensors!")
            continue

        t_f32 = mtp_raw[hf_name].astype(np.float32)

        if gguf_name in gemma_norm_tensors:
            t_f32 = t_f32 + 1.0
            print(f"  [gemma_norm] {gguf_name}: added +1 (safetensor->gguf convention)")

        if gguf_name in f32_tensors:
            gguf_tensors[gguf_name] = (GGML_TYPE_F32, list(t_f32.shape), t_f32.flatten().tobytes())
            print(f"  {gguf_name}: F32 {list(t_f32.shape)}")
        else:
            flat = t_f32.flatten()
            q8_data = quantize_q8_0(flat)
            gguf_tensors[gguf_name] = (GGML_TYPE_Q8_0, list(t_f32.shape), q8_data)
            print(f"  {gguf_name}: Q8_0 {list(t_f32.shape)} -> {len(q8_data)} bytes")

    # Process pre-packed expert tensors (Qwen3.6 difference from 3.5)
    #
    # gate_up_proj: [256, 1024, 2048] — fused gate+up per expert
    #   Split dim=1: [:, :512, :] = gate, [:, 512:, :] = up
    #   Reshape each to [256*512, 2048]
    print("\n  Splitting fused gate_up_proj into gate_exps + up_exps...")
    gate_up = mtp_raw['mtp.layers.0.mlp.experts.gate_up_proj']
    assert gate_up.shape == (n_experts, 2 * intermediate, 2048), \
        f"Unexpected gate_up_proj shape: {gate_up.shape}"

    gate_exps = gate_up[:, :intermediate, :].reshape(n_experts * intermediate, 2048).astype(np.float32)
    up_exps = gate_up[:, intermediate:, :].reshape(n_experts * intermediate, 2048).astype(np.float32)

    q8_gate = quantize_q8_0(gate_exps.flatten())
    gguf_tensors['mtp.blk.0.ffn_gate_exps.weight'] = (
        GGML_TYPE_Q8_0, [n_experts * intermediate, 2048], q8_gate)
    print(f"  mtp.blk.0.ffn_gate_exps.weight: Q8_0 [{n_experts * intermediate}, 2048] -> {len(q8_gate)} bytes")

    q8_up = quantize_q8_0(up_exps.flatten())
    gguf_tensors['mtp.blk.0.ffn_up_exps.weight'] = (
        GGML_TYPE_Q8_0, [n_experts * intermediate, 2048], q8_up)
    print(f"  mtp.blk.0.ffn_up_exps.weight: Q8_0 [{n_experts * intermediate}, 2048] -> {len(q8_up)} bytes")

    # down_proj: [256, 2048, 512] -> [256*2048, 512]
    print("  Reshaping down_proj...")
    down = mtp_raw['mtp.layers.0.mlp.experts.down_proj']
    assert down.shape == (n_experts, 2048, intermediate), \
        f"Unexpected down_proj shape: {down.shape}"
    down_flat = down.reshape(n_experts * 2048, intermediate).astype(np.float32)

    q8_down = quantize_q8_0(down_flat.flatten())
    gguf_tensors['mtp.blk.0.ffn_down_exps.weight'] = (
        GGML_TYPE_Q8_0, [n_experts * 2048, intermediate], q8_down)
    print(f"  mtp.blk.0.ffn_down_exps.weight: Q8_0 [{n_experts * 2048}, {intermediate}] -> {len(q8_down)} bytes")

    # ---- Write GGUF file ----
    print(f"\nWriting GGUF to {output_path}...")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    metadata = [
        ('general.architecture', 'mtp'),
        ('general.name', 'Qwen3.6-35B-A3B-MTP'),
        ('general.source', 'converted from Qwen/Qwen3.6-35B-A3B safetensors'),
    ]
    metadata_u32 = [
        ('mtp.hidden_size', 2048),
        ('mtp.intermediate_size', 512),
        ('mtp.num_attention_heads', 16),
        ('mtp.num_kv_heads', 2),
        ('mtp.head_dim', 256),
        ('mtp.num_experts', 256),
        ('mtp.num_experts_used', 8),
        ('mtp.num_layers', 1),
    ]
    metadata_f32 = [
        ('mtp.rope_theta', 10000000.0),
        ('mtp.rms_norm_eps', 1e-6),
        ('mtp.partial_rotary_factor', 0.25),
    ]

    n_kv = len(metadata) + len(metadata_u32) + len(metadata_f32)
    n_tensors = len(gguf_tensors)

    with open(output_path, 'wb') as f:
        write_gguf_header(f, n_tensors, n_kv)

        for key, val in metadata:
            write_gguf_kv_string(f, key, val)
        for key, val in metadata_u32:
            write_gguf_kv_u32(f, key, val)
        for key, val in metadata_f32:
            write_gguf_kv_f32(f, key, val)

        # Compute tensor data offsets (with 32-byte alignment)
        tensor_list = sorted(gguf_tensors.keys())
        offsets = {}
        current_offset = 0
        for name in tensor_list:
            offsets[name] = current_offset
            _, _, data = gguf_tensors[name]
            current_offset += len(data)
            current_offset = (current_offset + 31) & ~31

        for name in tensor_list:
            dtype, shape, data = gguf_tensors[name]
            write_gguf_tensor_info(f, name, shape, dtype, offsets[name])

        # Align data section to 32 bytes
        pos = f.tell()
        aligned = (pos + 31) & ~31
        if aligned > pos:
            f.write(b'\x00' * (aligned - pos))

        data_start = f.tell()

        for name in tensor_list:
            _, _, data = gguf_tensors[name]
            expected_offset = data_start + offsets[name]
            current = f.tell()
            if current < expected_offset:
                f.write(b'\x00' * (expected_offset - current))
            f.write(data)

    file_size = os.path.getsize(output_path)
    print(f"\nDone! {output_path}")
    print(f"  Tensors: {n_tensors}")
    print(f"  File size: {file_size / 1024**2:.1f} MB")
    print(f"  Metadata: hidden=2048, heads=16, kv=2, experts=256, rope_theta=10M")

    # Sanity checks
    expected_tensors = 20
    if n_tensors != expected_tensors:
        print(f"  WARNING: expected {expected_tensors} tensors, got {n_tensors}")
    else:
        print(f"  [ok] tensor count matches MtpHeadWeights ({expected_tensors})")


if __name__ == '__main__':
    main()
