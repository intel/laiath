#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""HF bf16 per-layer replay capture, with every quantized weight tensor
replaced by the REAL dequantized values from the actual Q4_K_M GGUF file
(no re-quantization -- the GGUF already contains real, already-quantized
llama.cpp weights; this script only dequantizes them), to test whether the
LAIATH-vs-HF cosine drift (ADR-007 Phase 4 bring-up) is inherent Q4_K_M
quantization error rather than an engine bug.

This is a diagnostic variant of `capture_hf_reference.py` (do not edit that
file). Same replay logic, same output convention -- see its docstring --
except each quantized HF weight tensor is swapped for the bit-exact
dequantization of the corresponding real GGUF tensor (read directly from the
GGUF file via `gguf.GGUFReader`, dequantized via `gguf.quants.dequantize`,
which is confirmed to correctly implement Q4_K/Q5_K/Q6_K dequantize_blocks),
before `layer.load_state_dict(...)`. This uses llama.cpp's real
RMSE-optimized quantizer output, unlike the hand-rolled min/max quantizer in
`capture_hf_reference_q4sim.py` (abandoned: ~8% synthetic error vs real
~2-4%).

Quant-type lookup: read directly from the GGUF file's tensor metadata (not
assumed), since Q4_K_M mixes Q4_K/Q6_K/Q5_K per-layer for some tensors
(attn_qkv, attn_v, ffn_down). RMSNorm weights and GDN scan params are F32 in
the GGUF (not quantized) -- `gguf.quants.dequantize` is a no-op passthrough
for F32, so the same code path handles them uniformly.

Usage: python laiath/tools/bringup/capture_hf_reference_realdequant.py [--embed-only]
  --embed-only: dequantize+capture stage1_token_embd only, then exit (cheap
  pre-check requested before spending time on the full 64-layer run).
"""

import argparse
import gc
import json
import os

import gguf
import gguf.quants as gquants
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer
from transformers.masking_utils import create_causal_mask
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen_mod
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5DecoderLayer,
    Qwen3_5RMSNorm,
    Qwen3_5TextRotaryEmbedding,
)

HF_DIR = os.environ["QWEN38_27B_HF_DIR"]  # HF safetensors dir (required)
HF_INDEX = HF_DIR + r"\model.safetensors.index.json"
OUT_DIR = os.path.join(os.path.dirname(__file__), "reference_data_qwen38_realdequant_fixed")
GGUF_PATH = os.environ["QWEN38_27B_GGUF"]  # Qwen3.8-27B-Q4_K_M.gguf (required)

FA_CAPTURE_LAYER = 3  # first full-attention layer (layer_types[3] == "full_attention")
GDN_CAPTURE_LAYERS = (0, 1, 2)

# --- HF param name -> GGUF tensor-name suffix (per layer type). Verified
# against laiath-engine-base/src/model/weights.rs's own loader field names
# (attn_qkv/attn_gate/ssm_out for GDN layers; attn_q/attn_k/attn_v/
# attn_output for FA layers) and against the actual GGUF file's tensor list
# (`blk.N.<suffix>`). RMSNorm weights (attn_norm, post_attention_norm,
# attn_q_norm, attn_k_norm, ssm_norm) and GDN scan params (ssm_a,
# ssm_conv1d, ssm_dt.bias, ssm_alpha, ssm_beta) are F32 in the GGUF (not
# quantized) -- `hf_tensor_dequant` handles F32 tensors as a passthrough.
GDN_SUFFIX = {
    "linear_attn.in_proj_qkv.weight": "attn_qkv.weight",
    "linear_attn.in_proj_z.weight": "attn_gate.weight",
    "linear_attn.out_proj.weight": "ssm_out.weight",
    "linear_attn.A_log": "ssm_a",
    "linear_attn.conv1d.weight": "ssm_conv1d.weight",
    "linear_attn.dt_bias": "ssm_dt.bias",
    "linear_attn.in_proj_a.weight": "ssm_alpha.weight",
    "linear_attn.in_proj_b.weight": "ssm_beta.weight",
    "linear_attn.norm.weight": "ssm_norm.weight",
    "mlp.gate_proj.weight": "ffn_gate.weight",
    "mlp.up_proj.weight": "ffn_up.weight",
    "mlp.down_proj.weight": "ffn_down.weight",
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "post_attention_norm.weight",
}
FA_SUFFIX = {
    "self_attn.k_norm.weight": "attn_k_norm.weight",
    "self_attn.k_proj.weight": "attn_k.weight",
    "self_attn.o_proj.weight": "attn_output.weight",
    "self_attn.q_norm.weight": "attn_q_norm.weight",
    "self_attn.q_proj.weight": "attn_q.weight",
    "self_attn.v_proj.weight": "attn_v.weight",
    "mlp.down_proj.weight": "ffn_down.weight",
    "mlp.gate_proj.weight": "ffn_gate.weight",
    "mlp.up_proj.weight": "ffn_up.weight",
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "post_attention_norm.weight",
}


# --- ADR-007 §5.1 GDN 48-V-head permutation (CLOSED numerically, confirmed
# on 8 layer-0 tensors: `ssm_a`, `ssm_dt.bias`, `ssm_alpha.weight`,
# `ssm_beta.weight`, `ssm_conv1d.weight` (V rows), `attn_qkv.weight` (V
# rows), `attn_gate.weight` (all rows -- the z-gate is per-V-head), and
# `ssm_out.weight` (input cols)). llama.cpp's GGUF storage slot `g` for a
# V-head holds HF's V-head `h = REP*(g % N_QK_HEADS) + g // N_QK_HEADS` (a
# tiling/de-interleave, NOT the identity) -- because HF expands Q/K via
# `repeat_interleave(REP)` while llama.cpp's kernel tiles V-heads against
# Q/K-heads via `g % N_QK_HEADS`; these are inverse operations that only
# agree because `convert_hf_to_gguf.py` de-interleaves V-heads on the way
# in. `ssm_norm` (per-`head_v_dim`, shared across heads) needs NO
# permutation. Every dequantized GGUF tensor that carries this per-V-head
# structure must be permuted back to HF's native V-head order before it can
# be loaded into HF's own `Qwen3_5GatedDeltaNet` module (which always
# computes internally in its own, unpermuted V-head order).
N_QK_HEADS = 16
N_V_HEADS = 48
REP = N_V_HEADS // N_QK_HEADS  # 3
HEAD_V_DIM = 128
KEY_DIM = HEAD_V_DIM * N_QK_HEADS  # 2048 -- query/key slice size within attn_qkv/ssm_conv1d
VALUE_DIM = HEAD_V_DIM * N_V_HEADS  # 6144 -- value slice size

_V_HEAD_ORDER = torch.empty(N_V_HEADS, dtype=torch.int64)
for _g in range(N_V_HEADS):
    _h = REP * (_g % N_QK_HEADS) + _g // N_QK_HEADS
    _V_HEAD_ORDER[_h] = _g


def permute_v_heads(tensor, axis, head_dim=HEAD_V_DIM):
    """Reorder `tensor`'s per-V-head blocks along `axis` from GGUF storage
    order to HF's native V-head order (ADR-007 §5.1)."""
    tensor = tensor.movedim(axis, 0)
    rest_shape = tensor.shape[1:]
    tensor = tensor.reshape(N_V_HEADS, head_dim, *rest_shape)
    tensor = tensor.index_select(0, _V_HEAD_ORDER)
    tensor = tensor.reshape(N_V_HEADS * head_dim, *rest_shape)
    tensor = tensor.movedim(0, axis)
    return tensor.contiguous()


def load_gguf_tensors(gguf_path):
    """tensor name -> ReaderTensor, read straight from the GGUF file (raw
    quantized blocks, not yet dequantized)."""
    reader = gguf.GGUFReader(gguf_path)
    return {t.name: t for t in reader.tensors}


def real_dequant(gguf_name, gguf_tensors):
    """Dequantize `gguf_name`'s raw GGUF blocks to float32 via gguf-py's own
    (confirmed-correct) `dequantize_blocks` per quant type. F32 GGUF tensors
    (norms, GDN scan params) pass through unchanged."""
    t = gguf_tensors.get(gguf_name)
    if t is None:
        raise KeyError(f"tensor {gguf_name!r} not found in GGUF file {GGUF_PATH!r}")
    arr = gquants.dequantize(t.data, t.tensor_type)
    return torch.from_numpy(np.ascontiguousarray(arr))


def load_hf_index():
    with open(HF_INDEX) as f:
        return json.load(f)["weight_map"]


def hf_tensor(weight_map, key):
    """Load one original bf16 HF tensor (used only for shape/dtype-agnostic
    fallback; not used for actual quantized-weight values in this script)."""
    shard = weight_map[key]
    with safe_open(HF_DIR + "\\" + shard, framework="pt") as f:
        return f.get_tensor(key)


def hf_tensor_q(gguf_name, gguf_tensors):
    """Real-dequantized replacement for `hf_tensor`, cast to bf16 to match
    the original bf16 replay's dtype. Applies the ADR-007 §5.1 V-head
    permutation to the tensors it affects (see `permute_v_heads` docstring
    above) before the bf16 cast."""
    t = real_dequant(gguf_name, gguf_tensors)  # float32

    if gguf_name.endswith("ssm_conv1d.weight"):
        v_slice = permute_v_heads(t[2 * KEY_DIM:2 * KEY_DIM + VALUE_DIM], axis=0)
        t = torch.cat([t[:2 * KEY_DIM], v_slice], dim=0)
        # GGUF stores the depthwise conv1d kernel as 2D [out_channels,
        # kernel_size]; PyTorch's nn.Conv1d weight is 3D
        # [out_channels, in_channels/groups=1, kernel_size].
        t = t.unsqueeze(1)
    elif gguf_name.endswith("attn_qkv.weight"):
        v_slice = permute_v_heads(t[2 * KEY_DIM:2 * KEY_DIM + VALUE_DIM], axis=0)
        t = torch.cat([t[:2 * KEY_DIM], v_slice], dim=0)
    elif gguf_name.endswith("attn_gate.weight"):
        t = permute_v_heads(t, axis=0)
    elif gguf_name.endswith("ssm_out.weight"):
        t = permute_v_heads(t, axis=1)
    elif gguf_name.endswith("ssm_alpha.weight") or gguf_name.endswith("ssm_beta.weight"):
        t = permute_v_heads(t, axis=0, head_dim=1)
    elif gguf_name.endswith("ssm_a"):
        # GGUF stores ssm_a as the ALREADY-COMPUTED value -exp(A_log)
        # (ADR-007 Section 5.1), but HF's own GDN forward
        # (modeling_qwen3_5.py) re-applies -exp(A_log) on top of whatever is
        # loaded into the A_log parameter. Invert the value-domain transform
        # here (in f32 for numerical stability) before permuting+casting, or
        # HF would effectively compute -exp(-exp(A_log)) -- a decay gate
        # that is far too strong.
        t = torch.log(-t)
        t = permute_v_heads(t, axis=0, head_dim=1)
    elif gguf_name.endswith("ssm_dt.bias"):
        t = permute_v_heads(t, axis=0, head_dim=1)
    elif (gguf_name.endswith("attn_norm.weight") or gguf_name.endswith("post_attention_norm.weight")
          or gguf_name.endswith("attn_q_norm.weight") or gguf_name.endswith("attn_k_norm.weight")
          or gguf_name == "output_norm.weight"):
        # `convert_hf_to_gguf.py` bakes the RMSNorm "+1" gain convention into
        # the stored GGUF weight for these five norms (GGUF - HF == exactly
        # 1.0, empirically confirmed); HF's own `Qwen3_5RMSNorm.forward`
        # expects the raw (un-offset) weight, so it must be subtracted back
        # out before loading. `ssm_norm` is the one RMSNorm WITHOUT the
        # folded +1 (GGUF - HF == exactly 0.0) -- left untouched.
        t = t - 1.0

    return t.to(torch.bfloat16)


def save_npy(name, tensor):
    path = os.path.join(OUT_DIR, name + ".npy")
    if tensor.dtype in (torch.int64, torch.int32):
        arr = tensor.detach().cpu().numpy()
    else:
        arr = tensor.detach().to(torch.float32).cpu().numpy()
    np.save(path, arr)
    print(f"  wrote {path} shape={arr.shape} dtype={arr.dtype}")


def build_prompt_token_ids(tokenizer):
    messages = [{"role": "user", "content": "Explain in one short sentence why the sky appears blue."}]
    ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    if hasattr(ids, "__getitem__") and not isinstance(ids, (list, tuple)):
        ids = ids["input_ids"]
    assert len(ids) <= 64, f"prompt is {len(ids)} tokens, exceeds the 64-token bring-up ceiling"
    return ids


def load_layer_state_dict(layer_idx, layer_type, gguf_tensors):
    suffix_map = GDN_SUFFIX if layer_type == "linear_attention" else FA_SUFFIX
    state_dict = {}
    for name, gguf_suffix in suffix_map.items():
        gguf_name = f"blk.{layer_idx}.{gguf_suffix}"
        state_dict[name] = hf_tensor_q(gguf_name, gguf_tensors)
    return state_dict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embed-only", action="store_true",
                         help="dequantize+capture stage1_token_embd only, then exit")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    weight_map = load_hf_index()
    gguf_tensors = load_gguf_tensors(GGUF_PATH)

    with open(os.path.join(HF_DIR, "config.json")) as f:
        full_config = json.load(f)
    text_config = Qwen3_5TextConfig(**full_config["text_config"])
    text_config._attn_implementation = "eager"

    n_layers = text_config.num_hidden_layers
    hidden_size = text_config.hidden_size
    n_qk_heads = text_config.linear_num_key_heads
    n_v_heads = text_config.linear_num_value_heads
    rep = n_v_heads // n_qk_heads

    tokenizer = AutoTokenizer.from_pretrained(HF_DIR)
    token_ids = build_prompt_token_ids(tokenizer)
    seq_len = len(token_ids)
    save_npy("prompt_token_ids", torch.tensor(token_ids, dtype=torch.int64))
    print(f"prompt: {seq_len} tokens")

    # --- Stage 1: embedding gather (real-dequantized token_embd) ---
    embed_weight = hf_tensor_q("token_embd.weight", gguf_tensors)
    input_ids = torch.tensor(token_ids, dtype=torch.int64).unsqueeze(0)  # [1, seq_len]
    hidden_states = F.embedding(input_ids, embed_weight).to(torch.bfloat16)  # [1, seq_len, hidden]
    save_npy("stage1_token_embd", hidden_states[0])
    del embed_weight
    gc.collect()

    if args.embed_only:
        print("embed-only pre-check done")
        return

    # --- Position ids / RoPE / masks (shared across all layers) ---
    # 4 rows: text, then 3 M-RoPE axes (T,H,W). No vision tokens in this
    # text-only prompt, so all 4 rows are simply arange(seq_len) -- see
    # ADR §4.7/§9 Q2 for why this is safe for a text-only capture.
    position_ids_4 = torch.arange(seq_len, dtype=torch.int64).view(1, 1, -1).expand(4, 1, -1)
    text_position_ids = position_ids_4[0]
    rope_position_ids = position_ids_4[1:]

    rotary_emb = Qwen3_5TextRotaryEmbedding(text_config)
    position_embeddings = rotary_emb(hidden_states, rope_position_ids)

    causal_mask = create_causal_mask(
        config=text_config,
        inputs_embeds=hidden_states,
        attention_mask=None,
        past_key_values=None,
        position_ids=text_position_ids,
    )
    # `_update_linear_attn_mask` with attention_mask=None, past_key_values=None
    # degenerates to `linear_attn_mask = None` (Qwen3_5TextModel.forward).
    linear_attn_mask = None

    rope_capture = {}

    def rope_recording_wrapper(q, k, cos, sin, unsqueeze_dim=1):
        q_out, k_out = qwen_mod.apply_rotary_pos_emb.__wrapped__(q, k, cos, sin, unsqueeze_dim=unsqueeze_dim)
        rope_capture["q"] = q_out
        rope_capture["k"] = k_out
        return q_out, k_out

    # `apply_rotary_pos_emb` is decorated with @use_kernelized_func, which
    # dispatches by module-global name lookup at call time inside
    # Qwen3_5Attention.forward -- patching the module attribute intercepts it.
    original_rope_fn = qwen_mod.apply_rotary_pos_emb
    rope_recording_wrapper.__wrapped__ = original_rope_fn

    for layer_idx in range(n_layers):
        layer_type = text_config.layer_types[layer_idx]
        layer = Qwen3_5DecoderLayer(text_config, layer_idx).to(torch.bfloat16).eval()

        state_dict = load_layer_state_dict(layer_idx, layer_type, gguf_tensors)
        layer.load_state_dict(state_dict, strict=True)
        del state_dict

        layer_mask = linear_attn_mask if layer_type == "linear_attention" else causal_mask

        hooks = []
        capture = {}

        if layer_idx in GDN_CAPTURE_LAYERS:
            assert layer_type == "linear_attention"

            def conv1d_hook(module, inputs, output, _capture=capture):
                _capture["conv1d_out"] = output

            hooks.append(layer.linear_attn.conv1d.register_forward_hook(conv1d_hook))

            def gdn_module_hook(module, inputs, output, _capture=capture):
                _capture["gdn_out"] = output

            hooks.append(layer.linear_attn.register_forward_hook(gdn_module_hook))

        if layer_idx == FA_CAPTURE_LAYER:
            assert layer_type == "full_attention"

            def q_norm_hook(module, inputs, output, _capture=capture):
                _capture["q_norm"] = output

            def k_norm_hook(module, inputs, output, _capture=capture):
                _capture["k_norm"] = output

            def o_proj_pre_hook(module, inputs, _capture=capture):
                _capture["post_gate"] = inputs[0]

            def q_proj_hook(module, inputs, output, _capture=capture):
                _capture["q_proj_raw"] = output

            def mlp_pre_hook(module, inputs, _capture=capture):
                _capture["mlp_in"] = inputs[0]

            hooks.append(layer.self_attn.q_norm.register_forward_hook(q_norm_hook))
            hooks.append(layer.self_attn.k_norm.register_forward_hook(k_norm_hook))
            hooks.append(layer.self_attn.o_proj.register_forward_pre_hook(o_proj_pre_hook))
            hooks.append(layer.self_attn.q_proj.register_forward_hook(q_proj_hook))
            hooks.append(layer.mlp.register_forward_pre_hook(mlp_pre_hook))
            qwen_mod.apply_rotary_pos_emb = rope_recording_wrapper

        if layer_idx in GDN_CAPTURE_LAYERS or layer_idx == FA_CAPTURE_LAYER:

            def mlp_hook(module, inputs, output, _capture=capture):
                _capture["mlp_out"] = output

            hooks.append(layer.mlp.register_forward_hook(mlp_hook))

        if layer_idx == 0:

            def input_layernorm_hook(module, inputs, output, _capture=capture):
                _capture["input_layernorm_out"] = output

            def post_attention_layernorm_hook(module, inputs, output, _capture=capture):
                _capture["post_attention_layernorm_out"] = output

            hooks.append(layer.input_layernorm.register_forward_hook(input_layernorm_hook))
            hooks.append(layer.post_attention_layernorm.register_forward_hook(post_attention_layernorm_hook))

        with torch.no_grad():
            hidden_states = layer(
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=layer_mask,
                position_ids=text_position_ids,
                past_key_values=None,
                use_cache=False,
            )

        for h in hooks:
            h.remove()
        if layer_idx == FA_CAPTURE_LAYER:
            qwen_mod.apply_rotary_pos_emb = original_rope_fn

        save_npy(f"stage6_hidden_l{layer_idx}", hidden_states[0])

        if layer_idx == 0:
            save_npy("stage1_post_attn_norm_l0", capture["input_layernorm_out"][0])
            save_npy("stage4_post_attention_layernorm_l0", capture["post_attention_layernorm_out"][0])

        if layer_idx in GDN_CAPTURE_LAYERS:
            # Replicate Qwen3_5GatedDeltaNet.forward's post-conv, pre-recurrence
            # split exactly (modeling_qwen3_5.py Qwen3_5GatedDeltaNet.forward):
            #   mixed_qkv = F.silu(conv1d(mixed_qkv)[:, :, :seq_len])
            #   query, key, value = split(mixed_qkv, [key_dim, key_dim, value_dim])
            #   query/key reshaped per-head, then repeat_interleave(rep, dim=2)
            head_k_dim = text_config.linear_key_head_dim
            head_v_dim = text_config.linear_value_head_dim
            key_dim = head_k_dim * n_qk_heads
            value_dim = head_v_dim * n_v_heads

            conv_out = capture["conv1d_out"][:, :, :seq_len]
            mixed_qkv = F.silu(conv_out).transpose(1, 2)  # [1, seq_len, conv_dim]
            q, k, v = torch.split(mixed_qkv, [key_dim, key_dim, value_dim], dim=-1)
            q = q.reshape(1, seq_len, n_qk_heads, head_k_dim)
            k = k.reshape(1, seq_len, n_qk_heads, head_k_dim)
            v = v.reshape(1, seq_len, n_v_heads, head_v_dim)
            if rep > 1:
                q = q.repeat_interleave(rep, dim=2)
                k = k.repeat_interleave(rep, dim=2)

            save_npy(f"stage2_q_exp_l{layer_idx}", q[0])
            save_npy(f"stage2_k_exp_l{layer_idx}", k[0])
            save_npy(f"stage2_v_l{layer_idx}", v[0])
            save_npy(f"stage3_gdn_out_l{layer_idx}", capture["gdn_out"][0])
            save_npy(f"stage4_dense_ffn_l{layer_idx}", capture["mlp_out"][0])

        if layer_idx == FA_CAPTURE_LAYER:
            head_dim = text_config.head_dim

            # q_norm/k_norm hooks fire on shape [1, seq_len, n_heads, head_dim]
            # (pre-transpose(1,2)); apply_rotary_pos_emb wrapper captures the
            # post-transpose [1, n_heads, seq_len, head_dim] tensors it returns.
            save_npy("stage5_q_norm_l3", capture["q_norm"][0])
            save_npy("stage5_k_norm_l3", capture["k_norm"][0])
            save_npy("stage5_q_rope_l3", rope_capture["q"][0].transpose(0, 1))
            save_npy("stage5_k_rope_l3", rope_capture["k"][0].transpose(0, 1))
            save_npy("stage5_post_gate_l3", capture["post_gate"][0])

            # Raw gate (pre-sigmoid): reproduce Qwen3_5Attention.forward's
            # `query_states, gate = chunk(q_proj(hidden_states).view(..., -1, head_dim*2), 2, dim=-1)`.
            _, gate_raw = torch.chunk(
                capture["q_proj_raw"].view(1, seq_len, -1, head_dim * 2), 2, dim=-1
            )
            save_npy("stage5_gate_l3", gate_raw[0])  # [seq_len, n_heads, head_dim], pre-sigmoid
            save_npy("stage4_dense_ffn_in_l3", capture["mlp_in"][0])
            save_npy("stage4_dense_ffn_l3", capture["mlp_out"][0])
            rope_capture.clear()

    # --- Stage 7: output_norm (F32 in GGUF, no dequant needed) + lm_head (real-dequantized Q6_K) ---
    norm_weight = hf_tensor_q("output_norm.weight", gguf_tensors)
    final_norm = Qwen3_5RMSNorm(hidden_size, eps=text_config.rms_norm_eps).to(torch.bfloat16)
    final_norm.load_state_dict({"weight": norm_weight})
    with torch.no_grad():
        normed = final_norm(hidden_states)
    save_npy("stage7_output_norm", normed[0])
    del norm_weight, final_norm
    gc.collect()

    lm_head_weight = hf_tensor_q("output.weight", gguf_tensors)  # [vocab, hidden]
    with torch.no_grad():
        logits = F.linear(normed[0].to(torch.float32), lm_head_weight.to(torch.float32))
    save_npy("stage7_logits", logits)
    top1 = logits.argmax(dim=-1)
    save_npy("stage7_top1_tokens", top1)
    del lm_head_weight
    gc.collect()

    print("done")


if __name__ == "__main__":
    main()
