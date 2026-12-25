#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Convert Qwen3.5-35B-A3B MTP weights from BF16 safetensors to GGUF.

Reads MTP tensors from the official HuggingFace safetensors (shards 13+14),
quantizes weight matrices to Q8_0, keeps norms as F32, and writes a single
GGUF file that LAIATH's MtpHeadWeights::load() can read.

Tensor name mapping (HF safetensors -> GGUF):
  mtp.fc.weight                                    -> mtp.fc.weight
  mtp.pre_fc_norm_embedding.weight                 -> mtp.enorm.weight
  mtp.pre_fc_norm_hidden.weight                    -> mtp.hnorm.weight
  mtp.norm.weight                                  -> mtp.output_norm.weight
  mtp.layers.0.input_layernorm.weight              -> mtp.blk.0.attn_norm.weight
  mtp.layers.0.post_attention_layernorm.weight      -> mtp.blk.0.ffn_norm.weight
  mtp.layers.0.self_attn.q_proj.weight             -> mtp.blk.0.attn_q.weight
  mtp.layers.0.self_attn.k_proj.weight             -> mtp.blk.0.attn_k.weight
  mtp.layers.0.self_attn.v_proj.weight             -> mtp.blk.0.attn_v.weight
  mtp.layers.0.self_attn.o_proj.weight             -> mtp.blk.0.attn_output.weight
  mtp.layers.0.self_attn.q_norm.weight             -> mtp.blk.0.attn_q_norm.weight
  mtp.layers.0.self_attn.k_norm.weight             -> mtp.blk.0.attn_k_norm.weight
  mtp.layers.0.mlp.gate.weight                     -> mtp.blk.0.ffn_gate_inp.weight
  mtp.layers.0.mlp.experts.{i}.gate_proj.weight    -> (packed into mtp.blk.0.ffn_gate_exps.weight)
  mtp.layers.0.mlp.experts.{i}.up_proj.weight      -> (packed into mtp.blk.0.ffn_up_exps.weight)
  mtp.layers.0.mlp.experts.{i}.down_proj.weight    -> (packed into mtp.blk.0.ffn_down_exps.weight)
  mtp.layers.0.mlp.shared_expert.gate_proj.weight  -> mtp.blk.0.ffn_gate_shexp.weight
  mtp.layers.0.mlp.shared_expert.up_proj.weight    -> mtp.blk.0.ffn_up_shexp.weight
  mtp.layers.0.mlp.shared_expert.down_proj.weight  -> mtp.blk.0.ffn_down_shexp.weight
  mtp.layers.0.mlp.shared_expert_gate.weight       -> mtp.blk.0.ffn_gate_inp_shexp.weight

Usage:
  python convert_mtp_safetensors_to_gguf.py <safetensors_dir> <output_gguf>

Example:
  python convert_mtp_safetensors_to_gguf.py \
    <hf-cache>/hub/models--Qwen--Qwen3.5-35B-A3B/snapshots/ec2d4ece1ffb563322cbee9a48fe0e3fcbce0307 \
    $LAIATH_MODEL_DIR/Qwen3.5-35B-A3B-GGUF/Qwen3.5-35B-A3B-MTP.gguf
"""

import sys
import os
import struct
import numpy as np
from safetensors import safe_open

# ========== Q8_0 quantization ==========
# Q8_0 block: 32 elements -> 34 bytes (2-byte fp16 scale + 32 int8 values)
QK8_0 = 32

def quantize_q8_0(tensor_f32: np.ndarray) -> bytes:
    """Quantize a float32 tensor to Q8_0 format.

    Input: flat float32 array (length must be multiple of 32)
    Output: bytes in GGML Q8_0 format
    """
    assert tensor_f32.dtype == np.float32
    n = tensor_f32.size
    assert n % QK8_0 == 0, f"tensor size {n} not multiple of {QK8_0}"

    n_blocks = n // QK8_0
    data = tensor_f32.reshape(n_blocks, QK8_0)

    result = bytearray()
    for block in data:
        # Scale = max(abs(block)) / 127
        amax = np.max(np.abs(block))
        scale = amax / 127.0 if amax > 0 else 0.0

        # Quantize
        if scale > 0:
            qs = np.round(block / scale).astype(np.int8)
        else:
            qs = np.zeros(QK8_0, dtype=np.int8)

        # Pack: fp16 scale + int8[32]
        result += struct.pack('<e', np.float16(scale))  # 2 bytes
        result += qs.tobytes()  # 32 bytes

    return bytes(result)


# ========== GGUF writer ==========
GGUF_MAGIC = 0x46554747  # 'GGUF' in LE: bytes [0x47, 0x47, 0x55, 0x46]
GGUF_VERSION = 3

# GGML types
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
    f.write(struct.pack('<I', 8))  # type = string
    write_gguf_string(f, value)

def write_gguf_kv_u32(f, key, value):
    write_gguf_string(f, key)
    f.write(struct.pack('<I', 4))  # type = uint32
    f.write(struct.pack('<I', value))

def write_gguf_kv_f32(f, key, value):
    write_gguf_string(f, key)
    f.write(struct.pack('<I', 6))  # type = float32
    f.write(struct.pack('<f', value))

def write_gguf_tensor_info(f, name, shape, dtype, offset):
    write_gguf_string(f, name)
    f.write(struct.pack('<I', len(shape)))  # n_dims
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

    s13 = os.path.join(safetensors_dir, 'model.safetensors-00013-of-00014.safetensors')
    s14 = os.path.join(safetensors_dir, 'model.safetensors-00014-of-00014.safetensors')

    for p in [s13, s14]:
        if not os.path.exists(p):
            print(f"ERROR: {p} not found")
            sys.exit(1)

    print("Loading MTP tensors from safetensors...")

    # Load all MTP tensors from shards 13 and 14
    mtp_raw = {}
    for shard_path in [s13, s14]:
        with safe_open(shard_path, framework='pt', device='cpu') as f:
            for name in f.keys():
                if name.startswith('mtp.'):
                    # Load as PyTorch tensor (handles BF16), then convert to F32 numpy
                    t = f.get_tensor(name)
                    mtp_raw[name] = t.float().numpy()

    print(f"  Loaded {len(mtp_raw)} MTP tensors")

    # ---- Build GGUF tensors ----
    n_experts = 256

    # Name mapping for non-expert tensors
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
        'mtp.blk.0.ffn_gate_inp.weight',  # F32 router
        'mtp.blk.0.ffn_gate_inp_shexp.weight',  # F32 shared expert gate
    }

    # Gemma-style RMSNorm tensors: LAIATH uses standard RMSNorm (w * x/rms),
    # but Qwen3.5 uses GemmaRMSNorm ((1+w) * x/rms). llama.cpp GGUF conversion
    # adds +1 to norm weights so standard RMSNorm on GGUF weights matches Gemma
    # semantics. We must do the same for MTP norms.
    # NOTE: router (ffn_gate_inp) and shared_expert_gate are NOT norms, don't add 1.
    gemma_norm_tensors = {
        'mtp.enorm.weight', 'mtp.hnorm.weight', 'mtp.output_norm.weight',
        'mtp.blk.0.attn_norm.weight', 'mtp.blk.0.ffn_norm.weight',
        'mtp.blk.0.attn_q_norm.weight', 'mtp.blk.0.attn_k_norm.weight',
    }

    # Process non-expert tensors
    gguf_tensors = {}  # name -> (ggml_type, shape, data_bytes)

    for hf_name, gguf_name in name_map.items():
        if hf_name not in mtp_raw:
            print(f"  WARNING: {hf_name} not found in safetensors!")
            continue

        t = mtp_raw[hf_name]
        t_f32 = t.astype(np.float32) if t.dtype != np.float32 else t

        # Gemma RMSNorm: add +1 to norm weights (llama.cpp convention)
        if gguf_name in gemma_norm_tensors:
            t_f32 = t_f32 + 1.0
            print(f"  [gemma_norm] {gguf_name}: added +1 (safetensor->gguf convention)")

        if gguf_name in f32_tensors:
            # Keep as F32
            gguf_tensors[gguf_name] = (GGML_TYPE_F32, list(t_f32.shape), t_f32.flatten().tobytes())
            print(f"  {gguf_name}: F32 {list(t_f32.shape)}")
        else:
            # Quantize to Q8_0
            flat = t_f32.flatten()
            q8_data = quantize_q8_0(flat)
            gguf_tensors[gguf_name] = (GGML_TYPE_Q8_0, list(t_f32.shape), q8_data)
            print(f"  {gguf_name}: Q8_0 {list(t_f32.shape)} -> {len(q8_data)} bytes")

    # Process expert tensors: pack 256 experts into single tensors
    # gate_exps: [n_experts * intermediate, hidden] = [256*512, 2048] -> Q8_0
    # up_exps:   [n_experts * intermediate, hidden] = [256*512, 2048] -> Q8_0
    # down_exps: [n_experts * hidden, intermediate] = [256*2048, 512] -> Q8_0

    for proj_name, gguf_name, shape_fn in [
        ('gate_proj', 'mtp.blk.0.ffn_gate_exps.weight', lambda: (n_experts * 512, 2048)),
        ('up_proj',   'mtp.blk.0.ffn_up_exps.weight',   lambda: (n_experts * 512, 2048)),
        ('down_proj', 'mtp.blk.0.ffn_down_exps.weight', lambda: (n_experts * 2048, 512)),
    ]:
        print(f"  Packing {proj_name} for {n_experts} experts...")
        expert_list = []
        for i in range(n_experts):
            hf_key = f'mtp.layers.0.mlp.experts.{i}.{proj_name}.weight'
            t = mtp_raw[hf_key]
            t_f32 = t.astype(np.float32) if t.dtype != np.float32 else t
            expert_list.append(t_f32)

        # Stack: [n_experts, out_dim, in_dim] -> flatten to [n_experts*out_dim, in_dim]
        stacked = np.concatenate(expert_list, axis=0)  # [n_experts*rows, cols]
        target_shape = shape_fn()
        assert stacked.shape == target_shape, f"{proj_name}: got {stacked.shape}, expected {target_shape}"

        q8_data = quantize_q8_0(stacked.flatten())
        gguf_tensors[gguf_name] = (GGML_TYPE_Q8_0, list(target_shape), q8_data)
        print(f"  {gguf_name}: Q8_0 {list(target_shape)} -> {len(q8_data)} bytes")

    # ---- Write GGUF file ----
    print(f"\nWriting GGUF to {output_path}...")

    # Metadata KV pairs
    metadata = [
        ('general.architecture', 'mtp'),
        ('general.name', 'Qwen3.5-35B-A3B-MTP'),
        ('general.source', 'converted from Qwen/Qwen3.5-35B-A3B safetensors'),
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

        # Write metadata
        for key, val in metadata:
            write_gguf_kv_string(f, key, val)
        for key, val in metadata_u32:
            write_gguf_kv_u32(f, key, val)
        for key, val in metadata_f32:
            write_gguf_kv_f32(f, key, val)

        # Compute tensor data offsets (with 32-byte alignment)
        # First pass: compute sizes
        tensor_list = sorted(gguf_tensors.keys())
        offsets = {}
        current_offset = 0
        for name in tensor_list:
            offsets[name] = current_offset
            _, _, data = gguf_tensors[name]
            current_offset += len(data)
            # Align to 32 bytes
            current_offset = (current_offset + 31) & ~31

        # Write tensor info
        for name in tensor_list:
            dtype, shape, data = gguf_tensors[name]
            write_gguf_tensor_info(f, name, shape, dtype, offsets[name])

        # Align data section to 32 bytes
        pos = f.tell()
        aligned = (pos + 31) & ~31
        if aligned > pos:
            f.write(b'\x00' * (aligned - pos))

        data_start = f.tell()

        # Write tensor data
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


if __name__ == '__main__':
    main()
