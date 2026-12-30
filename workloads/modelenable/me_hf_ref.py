#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Generic layer-streamed BF16 HF reference for tier 2b-2: the checkpoint's own transformers class runs on CPU with
one decoder layer resident at a time, so a box that cannot hold the model can teacher-force it.

  available --hf-dir <d>                       HF_REF level=full|none reason=<...>
  logits --hf-dir <d> --ids <json|@file> --out <dir> C-LOGITS dir per sequence + layer_<i>.f32 (last real token)

torch / transformers / safetensors are imported inside the functions that compute, so `LAIATH_ME_REF_CACHE_ONLY=1`
(muse_glimmer, serves `$LAIATH_ME_REF_CACHE` entries only, reads nothing from --hf-dir) imports none of them.
`LAIATH_ME_REF_WEIGHTS` (`bf16` default, or `gguf:<path>`) selects the muse_glimmer weight source.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import importlib.util
import os
import re
import shutil
import sys
import time
from pathlib import Path

try:
    import numpy as np
except ImportError as e:  # the caller reports it; the selftest prints SKIP before importing this module
    raise SystemExit(f"me_hf_ref: {e}")

HERE = Path(__file__).resolve().parent
MUSE_TYPE = "muse_glimmer"
MUSE_MODULE = "hf_ref_muse_glimmer"
CACHE_ONLY_ENV = "LAIATH_ME_REF_CACHE_ONLY"
WEIGHTS_ENV = "LAIATH_ME_REF_WEIGHTS"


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
    import transformers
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
    import torch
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
    import transformers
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
    from safetensors import safe_open
    d = Path(hf_dir)
    idx = d / "model.safetensors.index.json"
    if idx.is_file():
        return json.loads(idx.read_text(encoding="utf-8"))["weight_map"]
    with safe_open(str(d / "model.safetensors"), framework="pt") as f:
        return {k: "model.safetensors" for k in f.keys()}


def build_meta(hf_dir, dtype=None):
    """(model on meta, {param name: checkpoint key}, [names without a key], checkpoint key map)."""
    import torch
    dtype = dtype or torch.float32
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
    import torch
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
    """Id lists: one list, a list of lists, or the refseq object {"sequences": [...]} whose entries flatten to exactly
    `prompt_ids + continuation_ids` (the `full` list of me_2b's 2b2 loop)."""
    if isinstance(obj, dict) and isinstance(obj.get("sequences"), list):
        obj = [s["prompt_ids"] + s["continuation_ids"] if isinstance(s, dict) else s for s in obj["sequences"]]
    if obj and isinstance(obj[0], int):
        obj = [obj]
    if not obj or any(not s or any(not isinstance(t, int) for t in s) for s in obj):
        raise RefError("--ids must be an id list or a list of non-empty id lists")
    return obj


class Streamer:
    def __init__(self, hf_dir, dtype=None):
        import torch
        dtype = dtype or torch.float32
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
        from safetensors import safe_open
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
        import torch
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
        import torch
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


def write_seq_dump(d, j, n_tokens, logits, hidden):
    """C-LOGITS dir `d` of sequence `j`: `logits[:n_tokens]` rows + one layer_<i>.f32 per entry of `hidden` (last token)."""
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    rows = np.ascontiguousarray(logits[:n_tokens], dtype="<f4")
    rows.tofile(d / "logits.bin")
    nv = rows.shape[1]
    with open(d / "logits.jsonl", "w", encoding="utf-8") as f:
        for p in range(n_tokens):
            f.write(json.dumps({"phase": "prefill", "seq": j, "pos": p, "row": p, "n_vocab": nv, "chunk": 0,
                                "chosen": int(rows[p].argmax())}) + "\n")
    for i, h in enumerate(hidden):
        np.asarray(h, dtype="<f4").tofile(d / f"layer_{i}.f32")


def write_dump(out_dir, seqs, logits, hidden, n_layers):
    for j, s in enumerate(seqs):
        write_seq_dump(Path(out_dir) / str(j), j, len(s), logits[j], [hidden[i][j] for i in range(n_layers)])


# ---- muse_glimmer: box-independent per-sequence cache, optional cache-only (torch-free) mode ----

def cache_only():
    return os.environ.get(CACHE_ONLY_ENV) == "1"


def is_muse_dir(hf_dir):
    raw = _read_config(hf_dir)
    return isinstance(raw, dict) and raw.get("model_type") == MUSE_TYPE


def _muse_path():
    return HERE / f"{MUSE_MODULE}.py"


def _load_muse():
    """The reference module of the muse_glimmer forward, loaded from HERE (it imports torch itself)."""
    path = _muse_path()
    if not path.is_file():
        raise RefError(f"{path.name} missing")
    spec = importlib.util.spec_from_file_location(MUSE_MODULE, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[MUSE_MODULE] = mod
    spec.loader.exec_module(mod)
    return mod


def weights_id(weights):
    """`bf16` | `gguf:<file basename>` (the weights_source_id of the module; no directory enters the cache key)."""
    if weights == "bf16":
        return "bf16"
    if weights.startswith("gguf:") and len(weights) > 5:
        return "gguf:" + re.split(r"[\\/]", weights[5:])[-1]
    raise RefError(f"{WEIGHTS_ENV} must be bf16 or gguf:<path>, got {weights!r}")


def module_sha256():
    """sha256 of the reference module text with line ends normalized (a CRLF checkout and an LF copy shipped to another
    box hash equal)."""
    p = _muse_path()
    if not p.is_file():
        raise RefError(f"{p.name} missing")
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def muse_cache_key(wid, ids):
    """One cache entry per sequence: sha256(module text, weights source id, that sequence's full ids). No path and no
    config.json read (its sha256 goes into the entry's summary.json instead)."""
    h = hashlib.sha256(module_sha256().encode())
    h.update(b"\0" + wid.encode() + b"\0")
    h.update(json.dumps(ids, separators=(",", ":")).encode())
    return h.hexdigest()


def _copy_entry(entry, out_j, j):
    out_j.mkdir(parents=True, exist_ok=True)
    for f in entry.iterdir():
        if f.name in ("summary.json", "logits.jsonl"):
            continue
        shutil.copy2(f, out_j / f.name)
    lines = []
    for line in (entry / "logits.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            rec["seq"] = j
            lines.append(json.dumps(rec))
    (out_j / "logits.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _store_entry(cache, key, out_j, summary):
    tmp = Path(cache) / (key + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(out_j, tmp)
    (tmp / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    final = Path(cache) / key
    shutil.rmtree(final, ignore_errors=True)
    tmp.rename(final)


def muse_available(a):
    wid = weights_id(os.environ.get(WEIGHTS_ENV, "bf16"))
    if cache_only():
        cache = os.environ.get("LAIATH_ME_REF_CACHE")
        sha = module_sha256()
        for f in sorted(Path(cache).glob("*/summary.json")) if cache and Path(cache).is_dir() else []:
            s = json.loads(f.read_text(encoding="utf-8"))
            if s.get("module_sha256") == sha and s.get("weights_source_id") == wid:
                print("HF_REF level=full reason=cache")
                return 0
        print("HF_REF level=none reason=cache-empty")
        return 0
    reason = _load_muse().available(a.hf_dir)
    print("HF_REF level=full reason=ok" if reason is None else f"HF_REF level=none reason={reason}")
    return 0


def muse_logits(a, seqs):
    weights = os.environ.get(WEIGHTS_ENV, "bf16")
    wid = weights_id(weights)
    cache = os.environ.get("LAIATH_ME_REF_CACHE")
    only = cache_only()
    if only and not cache:
        raise RefError(f"{CACHE_ONLY_ENV}=1 needs LAIATH_ME_REF_CACHE")
    keys = [muse_cache_key(wid, s) for s in seqs]
    hits = [bool(cache) and (Path(cache) / k / "summary.json").is_file() for k in keys]
    out = Path(a.out)
    if only and not all(hits):
        miss = next(k for k, h in zip(keys, hits) if not h)
        print(f"HF_REF level=none reason=cache-miss {miss}")  # rc 0: 2b2 reports NOT_RUN, never PASS
        return 0
    t0 = time.time()
    layers, peak_gb = 0, 0.0
    for j, (k, h) in enumerate(zip(keys, hits)):
        if h:
            entry = Path(cache) / k
            _copy_entry(entry, out / str(j), j)
            s = json.loads((entry / "summary.json").read_text(encoding="utf-8"))
            layers, peak_gb = max(layers, s.get("layers", 0)), max(peak_gb, s.get("peak_layer_gb", 0.0))
            print(f"HF_REF level=full reason=cache {k} weights={wid.split(':')[0]}")
    todo = [j for j, h in enumerate(hits) if not h]
    if todo:
        mod = _load_muse()
        reason = mod.available(a.hf_dir)
        if reason:
            raise RefError(reason)
        vocab = mod.load_cfg(a.hf_dir).vocab
        for j in todo:  # judged per sequence, not over the padded whole
            gb = len(seqs[j]) * vocab * 4 / 2**30
            if gb > a.max_logits_gb:
                raise RefError(f"logits of sequence {j} would take {gb:.1f} GiB > --max-logits-gb {a.max_logits_gb}")
        cfg_file = Path(a.hf_dir) / "config.json"
        cfg_sha = hashlib.sha256(cfg_file.read_bytes()).hexdigest() if cfg_file.is_file() else None
        for jj, logits, hidden, peak in mod.iter_logits(a.hf_dir, [seqs[j] for j in todo], weights):
            j = todo[jj]
            write_seq_dump(out / str(j), j, len(seqs[j]), logits, hidden)  # rows written as produced
            layers, peak_gb = len(hidden), max(peak_gb, round(peak / 2**30, 3))
            if cache:
                Path(cache).mkdir(parents=True, exist_ok=True)
                _store_entry(cache, keys[j], out / str(j),
                             {"sequences": 1, "positions": len(seqs[j]), "layers": len(hidden),
                              "peak_layer_gb": round(peak / 2**30, 3), "module_sha256": module_sha256(),
                              "weights_source_id": wid, "config_sha256": cfg_sha})
                print(f"HF_REF cache-written key={keys[j]} weights={wid.split(':')[0]}")
    print("HF_REF logits sequences={} positions={} layers={} secs={:.1f} peak_layer_gb={} cached={}".format(
        len(seqs), sum(len(x) for x in seqs), layers, time.time() - t0, peak_gb, sum(hits)))
    return 0


def cmd_available(a):
    if cache_only() or is_muse_dir(a.hf_dir):
        return muse_available(a)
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
    if cache_only() or is_muse_dir(a.hf_dir):
        return muse_logits(a, seqs)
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
