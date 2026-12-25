#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Convert the DSpark draft model (`dspark.safetensors`, 62 tensors, BF16) to
a single self-describing GGUF file — container-format change only, **no
precision change**. Every tensor (weights AND norms) is written as
GGML_TYPE_BF16 (type id 30) with a byte-for-byte copy of the source BF16
bits. Per ADR-008 §0.2/§9 Q5: quantizing this draft family (even to Q8_0)
measured accept-length collapse 3.4 -> 1.02, so no quantization path exists
in this script and none should be added.

Why BF16 for norms too (not F32): LAIATH's own GGUF reader
(`laiath-engine-base/src/model/weights.rs::load_f32_into_arena`, see the
`DTYPE_BF16 = 30` branch) already accepts norm tensors as BF16 and widens to
F32 on load — this is the established convention for Unsloth Dynamic (UD-*)
quant GGUFs, where small/sensitive tensors (e.g. the MoE router) ship as
BF16 rather than F32. Since the source norms are BF16 already, writing them
as BF16 (not F32) keeps this conversion a pure bit-copy for all 62 tensors,
with zero risk of a widen-then-narrow round-trip changing a single bit.

GemmaRMSNorm +1 convention — DOES NOT APPLY HERE. The existing MTP
converters (`convert_mtp_safetensors_to_gguf.py`,
`convert_mtp_36_safetensors_to_gguf.py`) add +1 to norm weights because
Qwen3.5/3.6 use `GemmaRMSNorm` semantics `(1+w)*x/rms`. DSpark's backbone
(`Qwen3DFlashDecoderLayer` per the upstream `dflash.py` reference) imports
`Qwen3RMSNorm` directly from `transformers.models.qwen3.modeling_qwen3` —
i.e. plain RMSNorm `w*x/rms`, the same class Llama/Qwen3 dense models use.
Verified against the actual reference source
(`dflash.py:11-20`, `Qwen3RMSNorm` used at :119,120,212,213,300,307) rather
than assumed. No +1 correction is applied to any tensor in this script.

Tensor naming (mirrors the existing `mtp.blk.N.*` GGUF convention, but with
a `dspark.` prefix and REAL per-layer indices 0-4, since DSpark has a
genuine 5-layer dense stack, not a single shared layer):

  fc.weight                                  -> dspark.fc.weight
  hidden_norm.weight                         -> dspark.hidden_norm.weight
  norm.weight                                -> dspark.norm.weight
  layers.{i}.input_layernorm.weight          -> dspark.blk.{i}.attn_norm.weight
  layers.{i}.post_attention_layernorm.weight -> dspark.blk.{i}.ffn_norm.weight
  layers.{i}.self_attn.q_proj.weight         -> dspark.blk.{i}.attn_q.weight
  layers.{i}.self_attn.k_proj.weight         -> dspark.blk.{i}.attn_k.weight
  layers.{i}.self_attn.v_proj.weight         -> dspark.blk.{i}.attn_v.weight
  layers.{i}.self_attn.o_proj.weight         -> dspark.blk.{i}.attn_output.weight
  layers.{i}.self_attn.q_norm.weight         -> dspark.blk.{i}.attn_q_norm.weight
  layers.{i}.self_attn.k_norm.weight         -> dspark.blk.{i}.attn_k_norm.weight
  layers.{i}.mlp.gate_proj.weight            -> dspark.blk.{i}.ffn_gate.weight
  layers.{i}.mlp.up_proj.weight              -> dspark.blk.{i}.ffn_up.weight
  layers.{i}.mlp.down_proj.weight            -> dspark.blk.{i}.ffn_down.weight
  markov_head.markov_w1.weight               -> dspark.markov_head.w1.weight
  markov_head.markov_w2.weight               -> dspark.markov_head.w2.weight
  confidence_head.proj.weight                -> dspark.confidence_head.proj.weight
  confidence_head.proj.bias                  -> dspark.confidence_head.proj.bias

(markov_head.*/confidence_head.* are phase-2, per ADR-008 §5.8 — not loaded
by phase-1 Rust code, but written here so the GGUF is complete/self-describing.)

`dspark.target_layer_ids` is written as a real GGUF array-of-u32 KV (GGUF
value type 9, element type 4=u32) — LAIATH's own GGUF reader
(`laiath-model/src/gguf.rs::GgufValue::as_u32_array`) already supports
this, so no comma-separated-string fallback is needed.

Usage:
  python convert_dspark_safetensors_to_gguf.py <dspark.safetensors> <dspark_config.json> <out.gguf>
"""

import sys
import os
import json
import struct

# ========== Safetensors reader (no PyTorch/numpy dependency) ==========
# Tensors are copied as raw BF16 bytes end-to-end (no dtype conversion), so
# no BF16<->F32 numeric helper is needed here.


class SafetensorsReader:
    """Minimal single-shard safetensors reader — struct/json header parse,
    raw byte slices for tensor data. No PyTorch, no `safetensors` package."""

    def __init__(self, path):
        self.path = path
        with open(path, 'rb') as f:
            header_size = struct.unpack('<Q', f.read(8))[0]
            self.header = json.loads(f.read(header_size))
            self.data_start = 8 + header_size

    def names(self):
        return [k for k in self.header.keys() if k != '__metadata__']

    def info(self, name):
        return self.header[name]

    def raw_bytes(self, name):
        info = self.header[name]
        offsets = info['data_offsets']
        nbytes = offsets[1] - offsets[0]
        with open(self.path, 'rb') as f:
            f.seek(self.data_start + offsets[0])
            return f.read(nbytes)


# ========== GGUF writer ==========
GGUF_MAGIC = 0x46554747
GGUF_VERSION = 3

# GGML tensor types (ggml.h). BF16 = 30 — confirmed against LAIATH's own
# GGUF reader, `laiath-model/src/gguf.rs::TensorInfo::dtype_name` (`30 =>
# "BF16"`) and `laiath-engine-base/src/model/weights.rs::load_f32_into_arena`
# (`const DTYPE_BF16: u32 = 30`) — not guessed.
GGML_TYPE_F32 = 0
GGML_TYPE_BF16 = 30

# GGUF KV value types
GGUF_KV_UINT32 = 4
GGUF_KV_FLOAT32 = 6
GGUF_KV_STRING = 8
GGUF_KV_ARRAY = 9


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
    f.write(struct.pack('<I', GGUF_KV_STRING))
    write_gguf_string(f, value)


def write_gguf_kv_u32(f, key, value):
    write_gguf_string(f, key)
    f.write(struct.pack('<I', GGUF_KV_UINT32))
    f.write(struct.pack('<I', value))


def write_gguf_kv_f32(f, key, value):
    write_gguf_string(f, key)
    f.write(struct.pack('<I', GGUF_KV_FLOAT32))
    f.write(struct.pack('<f', value))


def write_gguf_kv_array_u32(f, key, values):
    """Write a GGUF array-of-u32 KV pair (value type 9, elem type 4)."""
    write_gguf_string(f, key)
    f.write(struct.pack('<I', GGUF_KV_ARRAY))
    f.write(struct.pack('<I', GGUF_KV_UINT32))
    f.write(struct.pack('<Q', len(values)))
    for v in values:
        f.write(struct.pack('<I', v))


def write_gguf_tensor_info(f, name, shape, dtype, offset):
    write_gguf_string(f, name)
    f.write(struct.pack('<I', len(shape)))
    for dim in shape:
        f.write(struct.pack('<Q', dim))
    f.write(struct.pack('<I', dtype))
    f.write(struct.pack('<Q', offset))


def main():
    if len(sys.argv) < 4:
        print(__doc__)
        sys.exit(1)

    safetensors_path = sys.argv[1]
    config_path = sys.argv[2]
    output_path = sys.argv[3]
    general_name = sys.argv[4] if len(sys.argv) > 4 else 'Qwen3.8-27B-DSpark'
    general_source = sys.argv[5] if len(sys.argv) > 5 else (
        'converted from RadixArk/Qwen3.8-27B-DSpark dspark.safetensors (BF16, lossless)'
    )

    with open(config_path, 'r') as f:
        config = json.load(f)
    dflash_config = config.get('dflash_config', {})

    print(f"Loading DSpark draft from {safetensors_path} ...")
    st = SafetensorsReader(safetensors_path)
    names = st.names()
    print(f"  Found {len(names)} tensors")

    for name in names:
        info = st.info(name)
        if info['dtype'] != 'BF16':
            print(f"  ERROR: {name} has dtype {info['dtype']}, expected BF16 "
                  f"— this converter does not handle mixed-precision sources")
            sys.exit(1)

    n_layers = config['num_hidden_layers']  # 5

    # ---- Non-per-layer tensor name mapping ----
    name_map = {
        'fc.weight': 'dspark.fc.weight',
        'hidden_norm.weight': 'dspark.hidden_norm.weight',
        'norm.weight': 'dspark.norm.weight',
        'markov_head.markov_w1.weight': 'dspark.markov_head.w1.weight',
        'markov_head.markov_w2.weight': 'dspark.markov_head.w2.weight',
        'confidence_head.proj.weight': 'dspark.confidence_head.proj.weight',
        'confidence_head.proj.bias': 'dspark.confidence_head.proj.bias',
    }
    for i in range(n_layers):
        name_map[f'layers.{i}.input_layernorm.weight'] = f'dspark.blk.{i}.attn_norm.weight'
        name_map[f'layers.{i}.post_attention_layernorm.weight'] = f'dspark.blk.{i}.ffn_norm.weight'
        name_map[f'layers.{i}.self_attn.q_proj.weight'] = f'dspark.blk.{i}.attn_q.weight'
        name_map[f'layers.{i}.self_attn.k_proj.weight'] = f'dspark.blk.{i}.attn_k.weight'
        name_map[f'layers.{i}.self_attn.v_proj.weight'] = f'dspark.blk.{i}.attn_v.weight'
        name_map[f'layers.{i}.self_attn.o_proj.weight'] = f'dspark.blk.{i}.attn_output.weight'
        name_map[f'layers.{i}.self_attn.q_norm.weight'] = f'dspark.blk.{i}.attn_q_norm.weight'
        name_map[f'layers.{i}.self_attn.k_norm.weight'] = f'dspark.blk.{i}.attn_k_norm.weight'
        name_map[f'layers.{i}.mlp.gate_proj.weight'] = f'dspark.blk.{i}.ffn_gate.weight'
        name_map[f'layers.{i}.mlp.up_proj.weight'] = f'dspark.blk.{i}.ffn_up.weight'
        name_map[f'layers.{i}.mlp.down_proj.weight'] = f'dspark.blk.{i}.ffn_down.weight'

    missing_in_map = set(names) - set(name_map.keys())
    if missing_in_map:
        print(f"  ERROR: {len(missing_in_map)} tensor(s) in safetensors not in "
              f"naming map: {sorted(missing_in_map)}")
        sys.exit(1)
    missing_in_file = set(name_map.keys()) - set(names)
    if missing_in_file:
        print(f"  ERROR: {len(missing_in_file)} expected tensor(s) not found "
              f"in safetensors: {sorted(missing_in_file)}")
        sys.exit(1)

    # ---- Build GGUF tensors: raw BF16 byte copy, no conversion ----
    gguf_tensors = {}  # gguf_name -> (dtype, shape, raw_bytes)
    total_bytes = 0
    for hf_name, gguf_name in sorted(name_map.items()):
        info = st.info(hf_name)
        shape = info['shape']
        raw = st.raw_bytes(hf_name)
        expected_bytes = 2  # BF16
        for d in shape:
            expected_bytes *= d
        assert len(raw) == expected_bytes, (
            f"{hf_name}: raw byte count {len(raw)} != expected {expected_bytes} "
            f"for shape {shape}")
        gguf_tensors[gguf_name] = (GGML_TYPE_BF16, shape, raw)
        total_bytes += len(raw)
        print(f"  {gguf_name}: BF16 {shape} -> {len(raw)} bytes")

    print(f"\n  Total tensor bytes: {total_bytes / 1024**3:.3f} GiB "
          f"({len(gguf_tensors)} tensors)")

    # ---- Metadata ----
    metadata_str = [
        ('general.architecture', 'dspark'),
        ('general.name', general_name),
        ('general.source', general_source),
    ]
    rope_params = config.get('rope_parameters', {})

    target_layer_ids = config.get('target_layer_ids')
    if target_layer_ids is None:
        target_layer_ids = dflash_config.get('target_layer_ids')
    if target_layer_ids is None:
        print("  ERROR: target_layer_ids missing from both top-level and dflash_config")
        sys.exit(1)

    mask_token_id = config.get('mask_token_id')
    if mask_token_id is None:
        mask_token_id = dflash_config.get('mask_token_id')
    if mask_token_id is None:
        print("  ERROR: mask_token_id missing from both top-level and dflash_config")
        sys.exit(1)

    metadata_u32 = [
        ('dspark.block_size', config['block_size']),
        ('dspark.hidden_size', config['hidden_size']),
        ('dspark.intermediate_size', config['intermediate_size']),
        ('dspark.num_attention_heads', config['num_attention_heads']),
        ('dspark.num_key_value_heads', config['num_key_value_heads']),
        ('dspark.head_dim', config['head_dim']),
        ('dspark.num_hidden_layers', config['num_hidden_layers']),
        ('dspark.mask_token_id', mask_token_id),
        ('dspark.markov_rank', dflash_config.get('markov_rank', config.get('markov_rank'))),
        ('dspark.rope_scaling_original_max_position',
         int(rope_params.get('original_max_position_embeddings', 0))),
    ]
    # Optional raw rope transcription (verbatim; the loader interprets). Emitted only
    # when the source config declares the field. partial_rotary_factor is NOT emitted:
    # the draft does not apply it (rope_dim is the rotated count).
    if 'rope_dim' in rope_params:
        metadata_u32.append(('dspark.rope_dim', rope_params['rope_dim']))
    mrope_section = rope_params.get('mrope_section')
    metadata_f32 = [
        ('dspark.rms_norm_eps', float(config['rms_norm_eps'])),
        ('dspark.rope_theta', float(rope_params.get('rope_theta', 0))),
        ('dspark.rope_scaling_factor', float(rope_params.get('factor', 1.0))),
    ]
    metadata_str.append(('dspark.rope_scaling_type', rope_params.get('rope_type', 'none')))

    n_kv = (len(metadata_str) + len(metadata_u32) + len(metadata_f32) + 1  # +1 for target_layer_ids array
            + (1 if mrope_section is not None else 0))
    n_tensors = len(gguf_tensors)

    print(f"\nWriting GGUF to {output_path} ...")
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with open(output_path, 'wb') as f:
        write_gguf_header(f, n_tensors, n_kv)

        for key, val in metadata_str:
            write_gguf_kv_string(f, key, val)
        for key, val in metadata_u32:
            write_gguf_kv_u32(f, key, int(val))
        for key, val in metadata_f32:
            write_gguf_kv_f32(f, key, val)
        write_gguf_kv_array_u32(f, 'dspark.target_layer_ids', [int(v) for v in target_layer_ids])
        if mrope_section is not None:
            write_gguf_kv_array_u32(f, 'dspark.mrope_section', [int(v) for v in mrope_section])

        # Compute tensor data offsets (32-byte alignment, GGUF default)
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
    print(f"  KV pairs: {n_kv}")
    print(f"  File size: {file_size / 1024**2:.1f} MB ({file_size / 1024**3:.3f} GiB)")

    if n_tensors != 62:
        print(f"  WARNING: expected 62 tensors, got {n_tensors}")
    else:
        print(f"  [ok] tensor count matches source safetensors (62)")


if __name__ == '__main__':
    main()
