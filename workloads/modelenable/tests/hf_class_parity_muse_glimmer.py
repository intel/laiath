#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""HF class parity of hf_ref_muse_glimmer on a tiny random muse_glimmer model.

Builds a 4-layer random config (layer 3 global / NoPE, sliding window 8) from --hf-dir's config.json, instantiates the
transformers 5.23 `MuseGlimmerTextModel` plus an LM head (the text path of `MuseGlimmerForConditionalGeneration`; no
`MuseGlimmerForCausalLM` exists), writes the random weights as safetensors under the checkpoint names, runs the HF
classes and `hf_ref_muse_glimmer` on 24 tokens and prints `HF-CLASS-PARITY ... PASS` only when maxdiff <= 1e-4.

Runs only under the approved venv interpreter (transformers 5.23.0, torch CPU):
  <laiath-scratch>/muse-glimmer-s1/hf523-venv/Scripts/python.exe hf_class_parity_muse_glimmer.py --hf-dir <d>
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

LAYERS, GLOBAL, WINDOW, SEQ, TOL = 4, 1, 8, 24, 1e-4


def die(msg):
    print(f"HF_CLASS_PARITY error: {msg}", file=sys.stderr)
    return 2


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf-dir", required=True, help="checkpoint dir whose config.json seeds the tiny config")
    a = ap.parse_args(argv)
    if "hf523-venv" not in sys.prefix.replace("\\", "/"):
        return die(f"must run under the hf523 venv interpreter, got {sys.executable}")
    try:
        import numpy as np
        import torch
        import transformers
        import safetensors.torch as st
        from transformers.models.muse_glimmer import modeling_muse_glimmer as mod
        import hf_ref_muse_glimmer as ref
    except ImportError as e:
        return die(f"import failed: {e}")
    if transformers.__version__ != "5.23.0":
        return die(f"transformers {transformers.__version__}, want 5.23.0")
    for name in ("MuseGlimmerTextModel", "MuseGlimmerForConditionalGeneration"):
        if not hasattr(mod, name):
            return die(f"class {name} missing")
    cfg_path = Path(a.hf_dir) / "config.json"
    if not cfg_path.is_file():
        return die(f"no config.json in {a.hf_dir}")
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    text = dict(raw.get("text_config") or raw)
    theta = float((text.get("rope_parameters") or {}).get("rope_theta", 500000.0))
    text.update(vocab_size=96, hidden_size=48, intermediate_size=80, num_hidden_layers=LAYERS, num_attention_heads=4,
                num_key_value_heads=2, head_dim=16, sliding_window=WINDOW, pad_token_id=0, eos_token_id=1,
                bos_token_id=2, max_position_embeddings=256,
                layer_types=["sliding_attention"] * (LAYERS - GLOBAL) + ["full_attention"] * GLOBAL,
                layer_rope_theta=[theta] * (LAYERS - GLOBAL) + [0] * GLOBAL,
                rope_parameters={"rope_theta": theta, "rope_type": "default"})
    text.pop("model_type", None)
    tcfg = mod.MuseGlimmerTextConfig(**{k: v for k, v in text.items() if k != "architectures"})
    torch.manual_seed(7)
    body = mod.MuseGlimmerTextModel._from_config(tcfg, attn_implementation="eager").float().eval()
    head = torch.nn.Linear(tcfg.hidden_size, tcfg.vocab_size, bias=False)
    with torch.no_grad():
        for n, p in body.named_parameters():
            if p.ndim == 1:  # centered norm weights: a random non-zero gamma = 1 + w
                p.copy_(torch.randn_like(p) * 0.3)
            elif "embed_tokens" in n:
                p.copy_(torch.randn_like(p))
            else:
                p.copy_(torch.randn_like(p) * (1.0 / p.shape[-1] ** 0.5))
        head.weight.copy_(torch.randn_like(head.weight) * (1.0 / tcfg.hidden_size ** 0.5))
    ids = torch.randint(3, tcfg.vocab_size, (SEQ,))
    with torch.inference_mode():
        h = body(input_ids=ids[None], use_cache=False).last_hidden_state
        lg = head(h) * tcfg.output_multiplier
        want = (torch.tanh(lg / tcfg.final_logit_softcapping) * tcfg.final_logit_softcapping)[0].numpy()

    tensors = {"model.language_model." + n: p.detach().contiguous() for n, p in body.state_dict().items()}
    tensors["lm_head.weight"] = head.weight.detach().contiguous()
    run_root = Path(__file__).resolve().parents[3] / ".laiath" / "tmp" / "run"
    run_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=run_root, ignore_cleanup_errors=True) as d:
        st.save_file(tensors, str(Path(d) / "model.safetensors"))
        (Path(d) / "config.json").write_text(json.dumps({"model_type": "muse_glimmer", "text_config": text}),
                                             encoding="utf-8")
        rows = list(ref.iter_logits(d, [ids.tolist()], "bf16"))
    got = rows[0][1]
    maxdiff = float(np.abs(got - want).max())
    ok = maxdiff <= TOL and got.shape == want.shape
    print(f"HF-CLASS-PARITY layers={LAYERS} global={GLOBAL} window={WINDOW} seq={SEQ} maxdiff={maxdiff:.3e} "
          f"{'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
