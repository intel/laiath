#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Generic layer-streamed BF16 HF reference for tier 2b-2: the checkpoint's own transformers class runs on CPU with
one decoder layer resident at a time, so a box that cannot hold the model can teacher-force it.

  available --hf-dir <d>                       HF_REF level=full|none reason=<...>
  logits --hf-dir <d> --ids <json|@file> --out <dir> C-LOGITS dir per sequence + layer_<i>.f32 (last real token)
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

try:
    import numpy as np
    import torch
    import transformers
    from safetensors import safe_open
except ImportError as e:  # the caller reports it; the selftest prints SKIP before importing this module
    raise SystemExit(f"me_hf_ref: {e}")


class RefError(Exception):
    pass


def _read_config(hf_dir):
    p = Path(hf_dir) / "config.json"
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _qwen4moe(hf_dir):
    """The hf_ref_qwen4moe module when config.json names qwen4_moe (no released transformers class exists), else None."""
    if not is_qwen4moe_dir(hf_dir):
        return None
    import hf_ref_qwen4moe
    return hf_ref_qwen4moe


def is_qwen4moe_dir(hf_dir):
    raw = _read_config(hf_dir)
    return isinstance(raw, dict) and raw.get("model_type") == "qwen4_moe"


def precheck(hf_dir):
    """(raw config, None) when the dir is usable, else (None, reason). Reads no tensor."""
    d = Path(hf_dir)
    if not d.is_dir():
        return None, "no-dir"
    raw = _read_config(d)
    if raw is None:
        return None, "no-config"
    if not any(d.glob("*.safetensors")):
        return None, "no-safetensors"
    text = raw.get("text_config") or {}
    if raw.get("quantization_config") or text.get("quantization_config"):
        return None, "quantized"
    dt = None
    for src in (raw, text):
        dt = dt or src.get("torch_dtype") or src.get("dtype")
    if str(dt).replace("torch.", "") != "bfloat16":
        return None, f"dtype-{dt}"
    arch = (raw.get("architectures") or [None])[0]
    if not arch or not (hasattr(transformers, arch) or _auto_map_ref(raw, arch)):
        return None, f"no-transformers-class {arch}"
    return raw, None


def _auto_map_ref(raw, arch):
    """`module.Class` of the checkpoint's own remote-code class for `arch` (auto_map), else None."""
    am = raw.get("auto_map") or {}
    refs = [v[-1] if isinstance(v, (list, tuple)) else v for v in am.values()]
    refs = [r for r in refs if isinstance(r, str)]
    for r in refs:
        if r.rsplit(".", 1)[-1] == arch:
            return r
    for k in ("AutoModelForCausalLM", "AutoModel"):
        v = am.get(k)
        v = v[-1] if isinstance(v, (list, tuple)) else v
        if isinstance(v, str):
            return v
    return None


def _default_rope(config, device=None, seq_len=None):
    """`default` rope init for transformers 5, where the remote code still looks it up."""
    params = getattr(config, "rope_parameters", None) or {}
    base = params.get("rope_theta", getattr(config, "rope_theta", 10000.0))
    factor = params.get("partial_rotary_factor", getattr(config, "partial_rotary_factor", 1.0))
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    dim = int(head_dim * factor)
    inv = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim))
    return inv, 1.0


def _rope_shims(cls):
    """C-HFREF rope shims: the `default` init function, and compute_default_rope_parameters on every *RotaryEmbedding
    class of the dynamic module (modeling_utils `_init_weights` calls it)."""
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
    ROPE_INIT_FUNCTIONS.setdefault("default", _default_rope)
    mod = sys.modules.get(cls.__module__)
    for name, obj in list(vars(mod).items()) if mod else []:
        if isinstance(obj, type) and name.endswith("RotaryEmbedding") \
                and not hasattr(obj, "compute_default_rope_parameters"):
            obj.compute_default_rope_parameters = staticmethod(_default_rope)


def load_config_and_class(hf_dir):
    """(config, model class). A class in `transformers` keeps the native path; otherwise the checkpoint's auto_map
    remote-code class and its config are loaded and the rope shims applied (C-HFREF)."""
    raw = _read_config(hf_dir) or {}
    arch = (raw.get("architectures") or [None])[0]
    if arch and hasattr(transformers, arch):
        return transformers.AutoConfig.from_pretrained(str(hf_dir)), getattr(transformers, arch)
    ref = _auto_map_ref(raw, arch)
    if not ref:
        raise RefError(f"no-transformers-class {arch}")
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    cfg = transformers.AutoConfig.from_pretrained(str(hf_dir), trust_remote_code=True)
    cls = get_class_from_dynamic_module(ref, str(hf_dir))
    _rope_shims(cls)
    return cfg, cls


def checkpoint_keys(hf_dir):
    """{key: shard file name} from the index, or from the header of a single model.safetensors."""
    d = Path(hf_dir)
    idx = d / "model.safetensors.index.json"
    if idx.is_file():
        return json.loads(idx.read_text(encoding="utf-8"))["weight_map"]
    with safe_open(str(d / "model.safetensors"), framework="pt") as f:
        return {k: "model.safetensors" for k in f.keys()}


def build_meta(hf_dir, dtype=torch.float32):
    """(model on meta, {param name: checkpoint key}, [names without a key], checkpoint key map)."""
    cfg, cls = load_config_and_class(hf_dir)
    with torch.device("meta"):
        model = cls._from_config(cfg, dtype=dtype)
    model.eval()
    ckpt = checkpoint_keys(hf_dir)
    tied = model.get_expanded_tied_weights_keys(all_submodels=True)
    keymap, missing = {}, []
    for name in model.state_dict():
        if name in ckpt:
            keymap[name] = name
        elif tied.get(name) in ckpt:
            keymap[name] = tied[name]
        else:
            missing.append(name)
    return model, keymap, missing, ckpt


def find_decoder(model, keymap, n_layers):
    found = []
    names = list(model.state_dict())
    for name, m in model.named_modules():
        if not (isinstance(m, torch.nn.ModuleList) and len(m) == n_layers):
            continue
        sub = [n for n in names if n.startswith(f"{name}.0.")]
        if sub and all(n in keymap for n in sub):
            found.append(name)
    if len(found) != 1:
        raise RefError(f"decoder layers not found (candidates={found})")
    return found[0]


def cache_key(hf_dir, ids):
    """sha256 of the checkpoint identity (resolved dir, config.json, shard index) and the ids, so two checkpoints never
    share a cache entry."""
    h = hashlib.sha256(str(Path(hf_dir).resolve()).encode())
    for name in ("config.json", "model.safetensors.index.json"):
        f = Path(hf_dir) / name
        h.update(f.read_bytes() if f.is_file() else b"-")
    h.update(json.dumps(ids, separators=(",", ":")).encode())
    if is_qwen4moe_dir(hf_dir):  # own forward: a change of its source must not reuse logits of the old code
        h.update((Path(__file__).resolve().parent / "hf_ref_qwen4moe.py").read_bytes())
    return h.hexdigest()


def normalize_ids(obj):
    if obj and isinstance(obj[0], int):
        obj = [obj]
    if not obj or any(not s or any(not isinstance(t, int) for t in s) for s in obj):
        raise RefError("--ids must be an id list or a list of non-empty id lists")
    return obj


class Streamer:
    def __init__(self, hf_dir, dtype=torch.float32):
        self.hf_dir, self.dtype = Path(hf_dir), dtype
        self.model, self.keymap, missing, self.ckpt = build_meta(hf_dir, dtype)
        if missing:
            raise RefError(f"key-mismatch {len(missing)} first={missing[0]}")
        self.n_layers = self.model.config.get_text_config().num_hidden_layers
        self.layers_name = find_decoder(self.model, self.keymap, self.n_layers)
        self.stack = contextlib.ExitStack()
        self.shards = {}
        self.lens = []
        self.hidden = {}
        self.peak = 0
        self._rebuild_buffers()
        self._hook()

    def close(self):
        self.stack.close()

    def _tensor(self, key):
        shard = self.ckpt[key]
        if shard not in self.shards:
            self.shards[shard] = self.stack.enter_context(safe_open(str(self.hf_dir / shard), framework="pt"))
        return self.shards[shard].get_tensor(key)

    def _load(self, module, prefix, local_keys, strict=True):
        sd = {k: self._tensor(self.keymap[prefix + k]).to(self.dtype) for k in local_keys}
        module.load_state_dict(sd, assign=True, strict=strict)

    def _rebuild_buffers(self):
        """Non-persistent buffers (rotary inv_freq, ...) are not in the checkpoint: put them on CPU and let the model's
        own initialize_weights compute them, as from_pretrained does."""
        for name, b in list(self.model.named_non_persistent_buffers()):
            if b.is_meta:
                parent, _, leaf = name.rpartition(".")
                self.model.get_submodule(parent)._buffers[leaf] = torch.empty_like(b, device="cpu")
        self.model.initialize_weights()

    def _hook(self):
        lname = self.layers_name
        for name, m in self.model.named_modules():
            if name.startswith(lname + "."):
                continue
            local = [k for k, v in [*m._parameters.items(), *m._buffers.items()]
                     if v is not None and k not in m._non_persistent_buffers_set]
            if local and name != lname:
                prefix = f"{name}." if name else ""
                m.register_forward_pre_hook(self._resident_hook(prefix, local))
        for i, layer in enumerate(self.model.get_submodule(lname)):
            prefix = f"{lname}.{i}."
            local = list(layer.state_dict())
            layer.register_forward_pre_hook(self._layer_pre(prefix, local))
            layer.register_forward_hook(self._layer_post(i))

    def _resident_hook(self, prefix, local):
        done = []

        def pre(module, args):
            if not done:
                self._load(module, prefix, local, strict=False)
                done.append(1)
        return pre

    def _layer_pre(self, prefix, local):
        def pre(module, args):
            self._load(module, prefix, local)
        return pre

    def _layer_post(self, i):
        def post(module, args, out):
            h = out[0] if isinstance(out, tuple) else out
            self.hidden[i] = [h[j, n - 1].detach().float().numpy().copy() for j, n in enumerate(self.lens)]
            nbytes = sum(t.numel() * t.element_size() for t in module.state_dict().values())
            self.peak = max(self.peak, nbytes)
            module.to("meta")
        return post

    def run(self, seqs, pad_id):
        n, width = len(seqs), max(len(s) for s in seqs)
        ids = torch.full((n, width), pad_id, dtype=torch.long)
        mask = torch.zeros((n, width), dtype=torch.long)
        for j, s in enumerate(seqs):
            ids[j, :len(s)] = torch.tensor(s)
            mask[j, :len(s)] = 1
        self.lens = [len(s) for s in seqs]
        with torch.inference_mode():
            out = self.model(input_ids=ids, attention_mask=mask, use_cache=False)
        return out.logits.float().numpy()


def write_dump(out_dir, seqs, logits, hidden, n_layers):
    for j, s in enumerate(seqs):
        d = Path(out_dir) / str(j)
        d.mkdir(parents=True, exist_ok=True)
        rows = np.ascontiguousarray(logits[j, :len(s)], dtype="<f4")
        rows.tofile(d / "logits.bin")
        nv = rows.shape[1]
        with open(d / "logits.jsonl", "w", encoding="utf-8") as f:
            for p in range(len(s)):
                f.write(json.dumps({"phase": "prefill", "seq": j, "pos": p, "row": p, "n_vocab": nv, "chunk": 0,
                                    "chosen": int(rows[p].argmax())}) + "\n")
        for i in range(n_layers):
            np.asarray(hidden[i][j], dtype="<f4").tofile(d / f"layer_{i}.f32")


def cmd_available(a):
    q4 = _qwen4moe(a.hf_dir)
    if q4 is not None:
        reason = q4.available(a.hf_dir)
        print("HF_REF level=full reason=ok" if reason is None else f"HF_REF level=none reason={reason}")
        return 0
    raw, reason = precheck(a.hf_dir)
    if reason is None:
        try:
            _, _, missing, _ = build_meta(a.hf_dir)
        except Exception as e:  # unloadable arch or config
            reason = f"build-failed {type(e).__name__}: {e}"
        else:
            if missing:
                reason = f"key-mismatch {len(missing)} first={missing[0]}"
    if reason is None:
        print("HF_REF level=full reason=ok")
    else:
        print(f"HF_REF level=none reason={reason}")
    return 0


def cmd_logits(a):
    raw = Path(a.ids[1:]).read_text(encoding="utf-8") if a.ids.startswith("@") else a.ids
    seqs = normalize_ids(json.loads(raw))
    key = cache_key(a.hf_dir, seqs)
    cache = os.environ.get("LAIATH_ME_REF_CACHE")
    hit = Path(cache) / key if cache else None
    if hit is not None and (hit / "summary.json").is_file():
        shutil.copytree(hit, a.out, dirs_exist_ok=True)
        s = json.loads((hit / "summary.json").read_text(encoding="utf-8"))
        print("HF_REF logits sequences={sequences} positions={positions} layers={layers} secs=0 "
              "peak_layer_gb={peak_layer_gb} cached=1".format(**s))
        return 0
    q4 = _qwen4moe(a.hf_dir)
    t0 = time.time()
    if q4 is not None:
        reason = q4.available(a.hf_dir)
        if reason:
            raise RefError(reason)
        vocab = q4.load_cfg(a.hf_dir).vocab
    else:
        raw, reason = precheck(a.hf_dir)
        if reason:
            raise RefError(reason)
        cfg, _ = load_config_and_class(a.hf_dir)
        text = cfg.get_text_config()
        vocab = text.vocab_size
    gb = len(seqs) * max(len(s) for s in seqs) * vocab * 4 / 2**30
    if gb > a.max_logits_gb:
        raise RefError(f"logits would take {gb:.1f} GiB > --max-logits-gb {a.max_logits_gb}")
    if q4 is not None:
        logits, hidden, n_layers, peak = q4.run_logits(a.hf_dir, seqs)
    else:
        st = Streamer(a.hf_dir)
        try:
            logits = st.run(seqs, getattr(text, "pad_token_id", None) or 0)
        finally:
            st.close()
        hidden, n_layers, peak = st.hidden, st.n_layers, st.peak
    write_dump(a.out, seqs, logits, hidden, n_layers)
    s = {"sequences": len(seqs), "positions": sum(len(x) for x in seqs), "layers": n_layers,
         "peak_layer_gb": round(peak / 2**30, 3)}
    if hit is not None:
        tmp = Path(cache) / (key + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.copytree(a.out, tmp)
        (tmp / "summary.json").write_text(json.dumps(s), encoding="utf-8")
        shutil.rmtree(hit, ignore_errors=True)
        tmp.rename(hit)
    print("HF_REF logits sequences={sequences} positions={positions} layers={layers} secs={secs:.1f} "
          "peak_layer_gb={peak_layer_gb}".format(secs=time.time() - t0, **s))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("available")
    p.add_argument("--hf-dir", required=True)
    p = sub.add_parser("logits")
    p.add_argument("--hf-dir", required=True)
    p.add_argument("--ids", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max-logits-gb", type=float, default=8.0)
    a = ap.parse_args(argv)
    try:
        return {"available": cmd_available, "logits": cmd_logits}[a.cmd](a)
    except (RefError, ValueError, OSError) as e:
        print(f"HF_REF error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
