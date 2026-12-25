#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Export PyTorch reference fixtures for LAIATH's Qwen3-8B + DFlash spec decode.

Runs Qwen3-8B BF16 + Qwen3-8B-DFlash-b16 entirely on CPU (no CUDA required).
CPU bf16 is slow; we keep prompts short and max_new_tokens small so the
whole run completes in a few minutes on a modern x86 box.

Exports under `laiath/reference_data_dflash/`:
    tokenize_<pid>.npy                              int64 [seq]
    prefill_logits_<pid>.npy                        f32   [vocab]       (last pos)
    prefill_hidden_<pid>_L<layer>.npy               f32   [seq, hidden] for layer in [1,9,17,25,33]
    spec_round0_draft_logits_<pid>_bs<B>.npy        f32   [B-1, vocab]
    spec_round0_draft_argmax_<pid>_bs<B>.npy        int64 [B-1]
    spec_round0_posterior_<pid>_bs<B>.npy           f32   [B, vocab]
    spec_generate_out_<pid>_bs<B>.npy               int64 [out_len]

Everything is saved as float32/int64 (numpy doesn't support bf16 natively);
this is the highest-precision reference — LAIATH bf16 must match within ~1e-2.

Usage:
    pip install transformers==4.57.3 torch==2.9.0 accelerate safetensors
    python skills/pipeline/scripts/export_dflash_reference.py

Environment overrides:
    QWEN3_8B_PATH           required: Qwen3-8B dir
    QWEN3_8B_DFLASH_PATH    required: Qwen3-8B-DFlash-b16 dir
    DFLASH_REF_OUT          default: laiath/reference_data_dflash
    DFLASH_REF_PROMPTS      optional comma-list of prompt-ids to export (subset of PROMPTS)
    DFLASH_REF_BS           optional comma-list of block sizes (default 4)
    DFLASH_REF_MAX_NEW      default 16 (kept small: CPU-only)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[1]

BASE_PATH = Path(os.environ["QWEN3_8B_PATH"])
DRAFT_PATH = Path(os.environ["QWEN3_8B_DFLASH_PATH"])
OUT_DIR = Path(os.environ.get(
    "DFLASH_REF_OUT",
    str(REPO_ROOT / "reference_data_dflash"),
))

# Keep prompts SHORT — CPU bf16 is slow (prefill of 30 tokens ~ 30-60 s).
PROMPTS: dict[str, str] = {
    "capital":  "The capital of France is",
    "divisors": "How many positive whole-number divisors does 196 have?",
    "fib":      "Write a short Fibonacci function in Python:",
}


def _selected_ids(env_key: str, default: list[str]) -> list[str]:
    raw = os.environ.get(env_key, "").strip()
    if not raw:
        return default
    return [x.strip() for x in raw.split(",") if x.strip()]


def _selected_bs() -> list[int]:
    raw = os.environ.get("DFLASH_REF_BS", "4").strip()
    return [int(x) for x in raw.split(",") if x.strip()]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    try:
        from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer
        from transformers import DynamicCache
    except ImportError as e:
        print(f"[error] missing python deps: {e}", file=sys.stderr)
        print("pip install transformers==4.57.3 torch==2.9.0 accelerate safetensors",
              file=sys.stderr)
        return 1

    if not BASE_PATH.exists():
        print(f"[error] target model not found at {BASE_PATH}", file=sys.stderr)
        return 1
    if not DRAFT_PATH.exists():
        print(f"[error] draft model not found at {DRAFT_PATH}", file=sys.stderr)
        return 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[info] output dir: {OUT_DIR}")
    print(f"[info] base path:  {BASE_PATH}")
    print(f"[info] draft path: {DRAFT_PATH}")

    # -----------------------------------------------------------------------
    # Load tokenizer + models (CPU, bf16)
    # -----------------------------------------------------------------------

    print("\n[load] tokenizer")
    tok = AutoTokenizer.from_pretrained(str(BASE_PATH))
    tok.add_special_tokens({"mask_token": "<|MASK|>"})
    mask_id = int(tok.mask_token_id)
    eos_id = int(tok.eos_token_id)
    print(f"[info] mask_token_id={mask_id}  eos_token_id={eos_id}  "
          f"vocab_len={len(tok)}")

    print("\n[load] target (Qwen3-8B, bf16, CPU) — this is slow and ~16 GB RAM")
    # IMPORTANT: force attn_implementation="eager". SDPA on CPU bf16 with
    # DynamicCache + multi-token input is BROKEN in this env
    # (torch=2.8.0+xpu, transformers=4.57.6): feeding [tok, MASK, MASK, MASK]
    # produces posterior[0]="d" instead of the correct continuation.
    # Eager matches the single-token path exactly. See phase0-mt-debug.log.
    # (The DFlash draft already hardcodes eager inside modeling_dflash.py.)
    target = AutoModelForCausalLM.from_pretrained(
        str(BASE_PATH),
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True,
        attn_implementation="eager",
    ).eval()
    # NOTE: DFlash's HF example calls `tokenizer.add_special_tokens({"mask_token":
    # "<|MASK|>"})` but does NOT call `resize_token_embeddings`. That's correct
    # because the resulting mask_token_id (151669) falls in the 267 "reserved"
    # embedding rows between the defined tokenizer IDs (last=151668=</think>)
    # and the model's config vocab_size (151936). Calling `resize` here would
    # SHRINK the embedding + lm_head from 151936 to len(tok)=151670, truncating
    # 266 valid weight rows and garbling generation (observed: output stuck at
    # ":d:d:d..." on all prompts). Do NOT resize.
    target_vocab = int(target.config.vocab_size)
    assert mask_id < target_vocab, (
        f"mask_token_id {mask_id} >= target vocab_size {target_vocab} — "
        f"would need to extend embedding, but DFlash relies on the existing "
        f"reserved embedding row. Investigate tokenizer."
    )
    print(f"[info] target.config.vocab_size = {target_vocab} "
          f"(mask_id={mask_id} is a reserved row, no resize needed)")

    print("\n[load] draft (Qwen3-8B-DFlash-b16, bf16, CPU) — ~2 GB RAM")
    draft = AutoModel.from_pretrained(
        str(DRAFT_PATH),
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True,
    ).eval()

    draft_target_layer_ids = list(draft.target_layer_ids)
    print(f"[info] draft.target_layer_ids = {draft_target_layer_ids}")
    print(f"[info] draft.block_size (from config) = {draft.block_size}")

    prompt_ids = _selected_ids("DFLASH_REF_PROMPTS", list(PROMPTS.keys()))
    block_sizes = _selected_bs()
    max_new = int(os.environ.get("DFLASH_REF_MAX_NEW", "16"))
    print(f"[info] prompts: {prompt_ids}")
    print(f"[info] block_sizes: {block_sizes}")
    print(f"[info] max_new_tokens (spec_generate): {max_new}")

    # -----------------------------------------------------------------------
    # Per-prompt export
    # -----------------------------------------------------------------------

    info_lines: list[str] = []

    for pid in prompt_ids:
        if pid not in PROMPTS:
            print(f"[warn] unknown prompt id {pid}, skipping")
            continue
        prompt_text = PROMPTS[pid]
        print(f"\n========= prompt '{pid}' =========")
        print(f"[text] {prompt_text!r}")

        messages = [{"role": "user", "content": prompt_text}]
        text = tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,  # DFlash paper / model README: thinking off
        )
        enc = tok([text], return_tensors="pt")
        input_ids = enc["input_ids"]
        seq_len = int(input_ids.shape[1])
        print(f"[tok] input_ids shape={tuple(input_ids.shape)}")
        print(f"[tok] decoded = {tok.decode(input_ids[0], skip_special_tokens=False)!r}")

        np.save(
            OUT_DIR / f"tokenize_{pid}.npy",
            input_ids[0].numpy().astype(np.int64),
        )
        info_lines.append(f"{pid}: input_ids.len={seq_len}")

        # ---- prefill target with output_hidden_states=True ----------------
        print(f"[prefill] target (seq={seq_len})... (~{seq_len*0.5:.0f}s on CPU)")
        position_ids = torch.arange(seq_len).unsqueeze(0)
        past = DynamicCache()
        with torch.inference_mode():
            out = target(
                input_ids,
                position_ids=position_ids,
                past_key_values=past,
                use_cache=True,
                output_hidden_states=True,
            )

        prefill_logits = out.logits[0, -1, :].float().numpy()
        first_token = int(prefill_logits.argmax())
        print(f"[prefill] last-pos argmax: {first_token} "
              f"({tok.decode([first_token])!r})  "
              f"logit={float(prefill_logits[first_token]):.3f}")
        np.save(OUT_DIR / f"prefill_logits_{pid}.npy", prefill_logits)

        for layer_id in draft_target_layer_ids:
            h = out.hidden_states[layer_id + 1][0].float().numpy()
            np.save(
                OUT_DIR / f"prefill_hidden_{pid}_L{layer_id}.npy",
                h,
            )
            print(f"[hidden] L{layer_id}: shape={h.shape} "
                  f"min={h.min():.4f} max={h.max():.4f} "
                  f"mean={h.mean():.4f}")

        # ---- spec round 0 (draft forward + verify) for each block_size ----
        # target_hidden_concat: [1, seq, 5 * hidden]
        selected = [
            out.hidden_states[lid + 1] for lid in draft_target_layer_ids
        ]
        target_hidden = torch.cat(selected, dim=-1)
        hidden_size = int(target_hidden.shape[-1] // len(draft_target_layer_ids))

        for bs in block_sizes:
            print(f"\n[round0] bs={bs}")
            draft.block_size = bs

            # block_output_ids = [first_token, MASK, MASK, ..., MASK] of length bs
            block_output_ids = torch.tensor(
                [[first_token] + [mask_id] * (bs - 1)], dtype=torch.long,
            )
            # Target verify only needs positions for the block (seq_len..seq_len+bs).
            block_position_ids = torch.arange(
                seq_len, seq_len + bs,
            ).unsqueeze(0)
            # Draft RoPE sees the full concat [target_hidden‖noise] of length
            # ctx_len + bs, so cos/sin must be computed over ALL those positions
            # (k gets full cos/sin; q slices the last bs via cos[..., -q_len:, :]).
            # This matches modeling_dflash.py::spec_generate line 276:
            #   position_ids=position_ids[:, draft_cache_len : start + block_size]
            # where draft_cache_len == 0 on round 0.
            draft_position_ids = torch.arange(
                0, seq_len + bs,
            ).unsqueeze(0)

            past_draft = DynamicCache()
            with torch.inference_mode():
                noise_embedding = target.model.embed_tokens(block_output_ids)

                # Capture DFlashDraftModel's internal `target_hidden` AFTER
                # `hidden_norm(fc(target_hidden))` — this is the "fused"
                # representation fed into every draft layer's k/v_proj.
                # Mirrors what `dflash_forward` computes in its preamble.
                tfused = draft.hidden_norm(draft.fc(target_hidden))
                tfused_np = tfused[0].float().numpy()  # [seq, hidden]
                np.save(
                    OUT_DIR / f"spec_round0_tfused_{pid}.npy",
                    tfused_np,
                )

                # Install forward hooks to capture per-layer hidden state
                # output (= residual stream AFTER each decoder layer).
                per_layer_captures = {}
                per_layer_self_attn = {}
                hook_handles = []
                for li, layer_mod in enumerate(draft.layers):
                    def make_hook(layer_idx):
                        def hook(_mod, _inputs, output):
                            per_layer_captures[layer_idx] = output[0].float().cpu().numpy()
                        return hook
                    hook_handles.append(layer_mod.register_forward_hook(make_hook(li)))
                    # Also hook self_attn to capture its raw output (o_proj
                    # output, BEFORE the attn residual). Use `output[0]`
                    # because self_attn returns `(attn_output, attn_weights)`.
                    def make_attn_hook(layer_idx):
                        def hook(_mod, _inputs, output):
                            per_layer_self_attn[layer_idx] = output[0][0].float().cpu().numpy()
                        return hook
                    hook_handles.append(
                        layer_mod.self_attn.register_forward_hook(make_attn_hook(li))
                    )

                # Hook post_attention_layernorm to capture its INPUT = post_attn
                # (residual stream AFTER self_attn residual, BEFORE MLP).
                per_layer_post_attn = {}
                for li, layer_mod in enumerate(draft.layers):
                    def make_pa_hook(layer_idx):
                        def hook(_mod, inputs, _output):
                            per_layer_post_attn[layer_idx] = inputs[0][0].float().cpu().numpy()
                        return hook
                    hook_handles.append(
                        layer_mod.post_attention_layernorm.register_forward_hook(
                            make_pa_hook(li)
                        )
                    )

                # Hook MLP to capture its output (before final residual add).
                per_layer_mlp_out = {}
                for li, layer_mod in enumerate(draft.layers):
                    def make_mlp_hook(layer_idx):
                        def hook(_mod, _inputs, output):
                            per_layer_mlp_out[layer_idx] = output[0].float().cpu().numpy()
                        return hook
                    hook_handles.append(
                        layer_mod.mlp.register_forward_hook(make_mlp_hook(li))
                    )

                draft_out = draft(
                    target_hidden=target_hidden,
                    noise_embedding=noise_embedding,
                    position_ids=draft_position_ids,
                    past_key_values=past_draft,
                    use_cache=True,
                    is_causal=False,
                )

                for h in hook_handles:
                    h.remove()
                for li, buf in per_layer_captures.items():
                    np.save(
                        OUT_DIR / f"spec_round0_layer{li}_hidden_{pid}_bs{bs}.npy",
                        buf,
                    )
                    print(f"  draft layer {li} out: shape={buf.shape} "
                          f"min={buf.min():.4f} max={buf.max():.4f}")
                for li, buf in per_layer_self_attn.items():
                    np.save(
                        OUT_DIR / f"spec_round0_layer{li}_attnout_{pid}_bs{bs}.npy",
                        buf,
                    )
                    print(f"  draft layer {li} attn_out: shape={buf.shape} "
                          f"min={buf.min():.4f} max={buf.max():.4f}")
                for li, buf in per_layer_post_attn.items():
                    np.save(
                        OUT_DIR / f"spec_round0_layer{li}_post_attn_{pid}_bs{bs}.npy",
                        buf,
                    )
                for li, buf in per_layer_mlp_out.items():
                    np.save(
                        OUT_DIR / f"spec_round0_layer{li}_mlpout_{pid}_bs{bs}.npy",
                        buf,
                    )
                # Save full draft output [bs, hidden] — exposes the draft's
                # 5-layer final-norm output BEFORE lm_head. Lets the Rust test
                # compare dflash_forward output directly without contamination
                # from lm_head numerical drift.
                draft_hidden_np = draft_out[0].float().numpy()  # [bs, hidden]
                np.save(
                    OUT_DIR / f"spec_round0_draft_hidden_{pid}_bs{bs}.npy",
                    draft_hidden_np,
                )
                print(f"[round0] draft_hidden: shape={draft_hidden_np.shape} "
                      f"min={draft_hidden_np.min():.4f} "
                      f"max={draft_hidden_np.max():.4f} "
                      f"mean={draft_hidden_np.mean():.4f}")

                # Also save noise_embedding that fed into the draft — lets the
                # Rust test feed bit-identical inputs to dflash_forward instead
                # of re-embedding (isolates possible embedding-lookup bugs).
                noise_np = noise_embedding[0].float().numpy()  # [bs, hidden]
                np.save(
                    OUT_DIR / f"spec_round0_noise_{pid}_bs{bs}.npy",
                    noise_np,
                )

                # Per modeling_dflash.py: lm_head on [:, -block_size+1:, :]
                draft_logits = target.lm_head(
                    draft_out[:, -bs + 1:, :]
                )

            draft_logits_np = draft_logits[0].float().numpy()
            draft_argmax_np = draft_logits_np.argmax(-1).astype(np.int64)
            np.save(
                OUT_DIR / f"spec_round0_draft_logits_{pid}_bs{bs}.npy",
                draft_logits_np,
            )
            np.save(
                OUT_DIR / f"spec_round0_draft_argmax_{pid}_bs{bs}.npy",
                draft_argmax_np,
            )
            print(f"[round0] draft_logits shape={draft_logits_np.shape}  "
                  f"argmax={draft_argmax_np.tolist()}")

            # Fill masks with draft argmax → block_output_ids_filled
            filled = torch.tensor(
                [[first_token] + draft_argmax_np.tolist()],
                dtype=torch.long,
            )

            # Target verify — reuse prefill's cache (it's still at seq_len)
            with torch.inference_mode():
                verify_out = target(
                    filled,
                    position_ids=block_position_ids,
                    past_key_values=past,  # continues from prefill
                    use_cache=True,
                    output_hidden_states=True,
                )

            posterior = verify_out.logits[0].float().numpy()
            np.save(
                OUT_DIR / f"spec_round0_posterior_{pid}_bs{bs}.npy",
                posterior,
            )
            post_argmax = posterior.argmax(-1)
            print(f"[round0] posterior shape={posterior.shape}  "
                  f"argmax={post_argmax.tolist()}")

            # Acceptance preview (informational)
            accept = 0
            for i in range(bs - 1):
                if int(draft_argmax_np[i]) == int(post_argmax[i]):
                    accept += 1
                else:
                    break
            print(f"[round0] would-accept = {accept}/{bs-1}  "
                  f"(bonus = {int(post_argmax[accept])})")

            # Since we extended `past` with the verify block, restore cache
            # to exactly seq_len before moving to the next block_size or
            # `spec_generate`. DynamicCache.crop trims to position n.
            past.crop(seq_len)

        # ---- spec_generate (CPU!) — only smallest block_size to keep fast --
        bs = block_sizes[0]
        print(f"\n[spec_generate] bs={bs} max_new_tokens={max_new}  "
              f"(CPU, several minutes)")
        draft.block_size = bs
        with torch.inference_mode():
            gen = draft.spec_generate(
                target=target,
                input_ids=input_ids,
                mask_token_id=mask_id,
                max_new_tokens=max_new,
                stop_token_ids=[eos_id],
                temperature=0.0,
            )
        gen_np = gen[0].numpy().astype(np.int64)
        np.save(OUT_DIR / f"spec_generate_out_{pid}_bs{bs}.npy", gen_np)
        decoded = tok.decode(gen_np, skip_special_tokens=True)
        print(f"[spec_generate] out shape={gen_np.shape}  "
              f"new_tokens={gen_np.shape[0] - seq_len}")
        print(f"[spec_generate] decoded = {decoded!r}")
        info_lines.append(
            f"{pid}: spec_generate bs={bs} out_len={gen_np.shape[0]} "
            f"new={gen_np.shape[0] - seq_len}"
        )

    # -----------------------------------------------------------------------
    # README
    # -----------------------------------------------------------------------

    (OUT_DIR / "README.md").write_text(_render_readme(info_lines), encoding="utf-8")
    print(f"\n[done] wrote fixtures to {OUT_DIR}")
    print(f"[done] wrote {OUT_DIR / 'README.md'}")
    return 0


# ---------------------------------------------------------------------------
# README renderer
# ---------------------------------------------------------------------------


def _render_readme(info_lines: list[str]) -> str:
    import transformers as _tf
    return f"""# DFlash Reference Fixtures

Exported by `skills/pipeline/scripts/export_dflash_reference.py` on CPU (bf16).

- transformers: {_tf.__version__}
- torch: {torch.__version__}
- target: `{BASE_PATH}`
- draft:  `{DRAFT_PATH}`

## File naming

| File | Shape / dtype | Meaning |
|---|---|---|
| `tokenize_<pid>.npy` | int64 `[seq]` | Chat-templated + tokenized prompt (thinking disabled) |
| `prefill_logits_<pid>.npy` | f32 `[vocab=151937]` | Target lm_head output at the LAST prefill position (vocab extended by 1 mask row). The argmax is the DFlash "first_token" of the spec loop. |
| `prefill_hidden_<pid>_L{{1,9,17,25,33}}.npy` | f32 `[seq, 4096]` | Target `hidden_states[layer_id+1]` — i.e. the output AFTER that layer. Concatenating the 5 tensors along dim -1 yields `target_hidden_concat` `[seq, 20480]`. |
| `spec_round0_draft_logits_<pid>_bs<B>.npy` | f32 `[B-1, vocab=151937]` | Draft-proposed logits for block positions 1..B-1 of round 0 (first position is fixed to `first_token`). |
| `spec_round0_draft_argmax_<pid>_bs<B>.npy` | int64 `[B-1]` | Argmax of the above (what LAIATH draft path must reproduce, since greedy). |
| `spec_round0_posterior_<pid>_bs<B>.npy` | f32 `[B, vocab=151937]` | Target verify output on `[first_token, draft_argmax...]`. LAIATH's verify argmax must match positions 0..B-1. |
| `spec_generate_out_<pid>_bs<B>.npy` | int64 `[out_len]` | Full `draft.spec_generate(temperature=0)` output, prompt prefix included. LAIATH's `dflash_generate(temp=0)` must produce an identical sequence (greedy determinism). |

## Prompt map

```
capital:  "The capital of France is"
divisors: "How many positive whole-number divisors does 196 have?"
fib:      "Write a short Fibonacci function in Python:"
```

## Per-prompt info

```
{chr(10).join(info_lines)}
```

## Important notes

1. **Vocab is extended by +1 row (zero-init)** to hold the MASK token at
   id = 151936. This matches `tokenizer.add_special_tokens({{"mask_token":
   "<|MASK|>"}})` + `model.resize_token_embeddings(len(tok))` in
   `modeling_dflash.py`'s usage example. LAIATH must do the same at weight
   load (extend `token_embd` by one zero row; do NOT extend `lm_head`).
2. **`output_hidden_states=True`** returns 37 entries for the target:
   index 0 = embeddings, index `i+1` = output after layer `i`. DFlash uses
   `hidden_states[layer_id + 1]` (offset=1) — so L1 means "after layer 1".
3. **RoPE is asymmetric on Q vs. K** in the draft's cross-attention. LAIATH
   must reproduce this (cos/sin sliced to Q's last-q_len positions).
4. **CPU-only** means these fixtures may show tiny bf16-dispatch variance
   vs. a GPU run. For LAIATH validation on iGPU, max |err| ~ 1e-2 is the
   acceptance threshold (per ~~K-026~~, deleted, no replacement — see issue #1177).

## Regenerating

```bash
python skills/pipeline/scripts/export_dflash_reference.py
# or with overrides:
DFLASH_REF_PROMPTS=capital DFLASH_REF_BS=4,8 DFLASH_REF_MAX_NEW=8 \\
  python skills/pipeline/scripts/export_dflash_reference.py
```
"""


if __name__ == "__main__":
    sys.exit(main())
