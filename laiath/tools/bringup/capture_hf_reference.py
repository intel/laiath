#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""HF bf16 per-layer replay capture for ADR-007 Phase 4 bring-up (Qwen3.8-27B).

Loads NO full model (the 27B bf16 checkpoint is ~50 GB, this box has ~22 GB
free RAM). Instead this script replays the 64-decoder-layer forward pass by
constructing one `Qwen3_5DecoderLayer` at a time, loading only that layer's
~14 weight tensors from the safetensors shards, running its forward on the
running `hidden_states` tensor, then freeing the layer before moving on
(peak RAM stays bounded to roughly one layer's dense-FFN weights, ~1 GB).

Reference: ADR-007 §5 (esp. §5.1 permutation, §5.1b oracle rationale, §5.2
bring-up stages/tolerances) -- local decision record, not distributed with
this PR.

Output convention: every captured tensor is saved as `<OUT_DIR>/<name>.npy`
via `numpy.save`, float32 (widened from bf16), one file per §5.2 stage/tensor:

  prompt_token_ids.npy          int64 [seq_len]              the pinned prompt ids
  stage1_token_embd.npy         float32 [seq_len, hidden]    embed_tokens output
  stage1_post_attn_norm_l0.npy  float32 [seq_len, hidden]    layer 0 input_layernorm output
  stage2_q_exp_l{0,1,2}.npy     float32 [seq_len, n_v_heads, head_k_dim]  post-conv+SiLU, post-repeat_interleave Q
  stage2_k_exp_l{0,1,2}.npy     float32 [seq_len, n_v_heads, head_k_dim]  same, K
  stage2_v_l{0,1,2}.npy         float32 [seq_len, n_v_heads, head_v_dim]  same, V (no expansion needed)
  stage3_gdn_out_l{0,1,2}.npy   float32 [seq_len, hidden]    GDN layer's linear_attn module output (post ssm_norm+out_proj)
  stage4_dense_ffn_l{0,1,2}.npy float32 [seq_len, hidden]    GDN layer's mlp module output
  stage4_post_attention_layernorm_l0.npy  float32 [seq_len, hidden]  layer 0 post_attention_layernorm output (attn/GDN output norm, pre-FFN)
  stage4_dense_ffn_in_l3.npy    float32 [seq_len, hidden]    layer 3 mlp module input
  stage4_dense_ffn_l3.npy       float32 [seq_len, hidden]    layer 3 mlp module output
  stage5_q_norm_l3.npy          float32 [seq_len, n_heads, head_dim]      layer 3 (first FA layer) post q_norm, pre-RoPE
  stage5_k_norm_l3.npy          float32 [seq_len, n_kv_heads, head_dim]   layer 3 post k_norm, pre-RoPE
  stage5_q_rope_l3.npy          float32 [seq_len, n_heads, head_dim]      layer 3 post-RoPE Q
  stage5_k_rope_l3.npy          float32 [seq_len, n_kv_heads, head_dim]   layer 3 post-RoPE K
  stage5_gate_l3.npy            float32 [seq_len, n_heads, head_dim]      layer 3 raw FA output gate (pre-sigmoid)
  stage5_post_gate_l3.npy       float32 [seq_len, hidden]    layer 3 attn_output*sigmoid(gate), the o_proj input
  stage6_hidden_l{0..63}.npy    float32 [seq_len, hidden]    hidden state after each decoder layer (residual sum)
  stage7_output_norm.npy        float32 [seq_len, hidden]    final `norm` output
  stage7_logits.npy             float32 [seq_len, vocab]     lm_head logits
  stage7_top1_tokens.npy        int64 [seq_len]               greedy argmax per position

Usage: python laiath/tools/bringup/capture_hf_reference.py
Requires: torch, transformers (>=has models/qwen3_5), safetensors, numpy.
No network access needed - checkpoint and tokenizer are local.
"""

import gc
import json
import os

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
OUT_DIR = os.path.join(os.path.dirname(__file__), "reference_data_qwen38")

FA_CAPTURE_LAYER = 3  # first full-attention layer (layer_types[3] == "full_attention")
GDN_CAPTURE_LAYERS = (0, 1, 2)


def load_hf_index():
    with open(HF_INDEX) as f:
        return json.load(f)["weight_map"]


def hf_tensor(weight_map, key):
    """Load one HF tensor (by its `model.language_model.*` key) as a torch tensor."""
    shard = weight_map[key]
    with safe_open(HF_DIR + "\\" + shard, framework="pt") as f:
        return f.get_tensor(key)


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


def load_layer_state_dict(weight_map, layer_idx, param_names):
    prefix = f"model.language_model.layers.{layer_idx}."
    state_dict = {}
    for name in param_names:
        state_dict[name] = hf_tensor(weight_map, prefix + name)
    return state_dict


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    weight_map = load_hf_index()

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

    # --- Stage 1: embedding gather ---
    embed_weight = hf_tensor(weight_map, "model.language_model.embed_tokens.weight")
    input_ids = torch.tensor(token_ids, dtype=torch.int64).unsqueeze(0)  # [1, seq_len]
    hidden_states = F.embedding(input_ids, embed_weight).to(torch.bfloat16)  # [1, seq_len, hidden]
    save_npy("stage1_token_embd", hidden_states[0])
    del embed_weight
    gc.collect()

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

    gdn_param_names = [
        "linear_attn.A_log",
        "linear_attn.conv1d.weight",
        "linear_attn.dt_bias",
        "linear_attn.in_proj_a.weight",
        "linear_attn.in_proj_b.weight",
        "linear_attn.in_proj_qkv.weight",
        "linear_attn.in_proj_z.weight",
        "linear_attn.norm.weight",
        "linear_attn.out_proj.weight",
        "mlp.down_proj.weight",
        "mlp.gate_proj.weight",
        "mlp.up_proj.weight",
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
    ]
    fa_param_names = [
        "self_attn.k_norm.weight",
        "self_attn.k_proj.weight",
        "self_attn.o_proj.weight",
        "self_attn.q_norm.weight",
        "self_attn.q_proj.weight",
        "self_attn.v_proj.weight",
        "mlp.down_proj.weight",
        "mlp.gate_proj.weight",
        "mlp.up_proj.weight",
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
    ]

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

        if layer_type == "linear_attention":
            state_dict = load_layer_state_dict(weight_map, layer_idx, gdn_param_names)
        else:
            state_dict = load_layer_state_dict(weight_map, layer_idx, fa_param_names)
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

    # --- Stage 7: output_norm + lm_head ---
    norm_weight = hf_tensor(weight_map, "model.language_model.norm.weight")
    final_norm = Qwen3_5RMSNorm(hidden_size, eps=text_config.rms_norm_eps).to(torch.bfloat16)
    final_norm.load_state_dict({"weight": norm_weight})
    with torch.no_grad():
        normed = final_norm(hidden_states)
    save_npy("stage7_output_norm", normed[0])
    del norm_weight, final_norm
    gc.collect()

    lm_head_weight = hf_tensor(weight_map, "lm_head.weight")  # [vocab, hidden]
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
