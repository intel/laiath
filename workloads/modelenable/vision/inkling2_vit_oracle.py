# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Inkling-2-Mini ViT oracle and engine-dump comparison (S5 vision, plan §C-ORACLE / §C-DUMP).

  --weights hf      acceptance anchor: the transformers in-library vision tower + projector
                    (`transformers.models.inkling2.modeling_inkling2`, no trust_remote_code, torch CPU) over
                    `--hf-vit <dir>/vision.safetensors` (422 BF16 `model.visual.*` keys) and the pixels of the
                    in-library Inkling2 image processor (`AutoProcessor.from_pretrained(--hf-cfg)`).
  --weights mmproj  diagnostic only: a numpy port of the HF vision math over the mmproj GGUF (gguf-py).
  --compare         engine dump (`vit-<k>.npy`, `splice-<k>-c<j>.{pre,post}.npy/.json`, prompt ids) vs the oracle.

Writes `<image>.emb.npy` ([n_merged, 2304] f32) and `<image>.pix.npy` ([3, H, W] f32, the padded processor pixels)
and prints `VIT-ORACLE image=<name> rows=<n> weights=<hf|mmproj> pix=<C>x<H>x<W>`. Imports no engine code.
Images: `<images>/fixtures.json` (+ `geometry.json` when present), PNG at `<images>/<name>.png`.
"""

import argparse
import json
import math
import os
import re
import sys

import numpy as np

PATCH, MERGE, TILE = 20, 2, 40
# ViT parity rule (plan §24, RA-9, DA-28): measured HF BF16 vs fp32 envelope in scratch/t01-envelope-exp3.md
# (min cos 0.965861, min median 0.998338, max_rel 0.137911). Per image: every row cos >= MIN_COS, every row
# max_rel <= MAX_REL, and the median row cos >= MIN_P50_COS. The splice check (post vs ViT dump) stays tight.
MIN_COS, MAX_REL, MIN_P50_COS, SPLICE_MIN_COS = 0.99, 0.14, 0.998, 0.999
IMAGE_TOKEN = 200054


# ----------------------------------------------------------------------------- shared helpers (numpy only)
def read_image_table(images_dir):
    """`[{name, path, w?, h?, n_merged?}]`: fixtures.json then geometry.json (when it exists)."""
    rows = []
    for fn in ("fixtures.json", "geometry.json"):
        p = os.path.join(images_dir, fn)
        if os.path.exists(p):
            data = json.load(open(p, encoding="utf-8"))
            data = data.get("fixtures", data.get("images", data)) if isinstance(data, dict) else data
            rows += [dict(r, path=os.path.join(images_dir, r["name"] + ".png")) for r in data]
    if not rows:
        raise SystemExit(f"no fixtures.json in {images_dir}")
    return rows


def grid_of(w, h):
    """(rows, cols) of 40-px tiles of a w x h image: ceil, pad on the bottom/right (no resize)."""
    return math.ceil(h / TILE), math.ceil(w / TILE)


def pix_from_patches(pv, rows, cols):
    """Processor `pixel_values` [rows*cols, 40, 40, 3] (raster tiles, HWC) -> [3, rows*40, cols*40] (the padded image)."""
    pv = np.asarray(pv, dtype=np.float32)
    if pv.shape != (rows * cols, TILE, TILE, 3):
        raise ValueError(f"pixel_values shape {pv.shape} != {(rows * cols, TILE, TILE, 3)}")
    return pv.reshape(rows, cols, TILE, TILE, 3).transpose(4, 0, 2, 1, 3).reshape(3, rows * TILE, cols * TILE)


def hf_module_key(ck):
    """Checkpoint key (`model.visual.*`) -> `Inkling2VisionModel` parameter name (RA-12 key lists)."""
    if not ck.startswith("model.visual."):
        raise KeyError(ck)
    k = ck[len("model.visual."):]
    if k == "proj_in.weight":
        return "merger.linear_1.weight"
    if k == "proj_out.weight":
        return "merger.linear_2.weight"
    if not k.startswith("backbone."):
        raise KeyError(ck)
    k = k[len("backbone."):]
    if k.startswith("ln_pre."):
        return "pre_layernorm." + k[len("ln_pre."):]
    if k == "embeddings.position_embedding":
        return "embeddings.position_embedding.weight"
    if k.startswith("embeddings."):
        return k
    m = re.fullmatch(r"layers\.(\d+)\.(.+)", k)
    if not m:
        raise KeyError(ck)
    i, rest = m.groups()
    for a, b in (("ln_1.", "layernorm_before."), ("ln_2.", "layernorm_after."), ("ls_1.gamma", "lambda_1"), ("ls_2.gamma", "lambda_2"),
                 ("mlp.c_fc.", "mlp.fc1."), ("mlp.c_proj.", "mlp.fc2.")):
        if rest.startswith(a):
            rest = b + rest[len(a):]
            break
    return f"layers.{i}.{rest}"


def cos_rows(a, b):
    num = (a * b).sum(-1)
    den = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    return num / np.maximum(den, 1e-30)


def rel_rows(a, b):
    """Per row max|a-b| / max|b|."""
    return np.abs(a - b).max(-1) / np.maximum(np.abs(b).max(-1), 1e-30)


# ----------------------------------------------------------------------------- pixels (HF in-library processor only)
def load_processor(hf_cfg):
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(hf_cfg)
    return getattr(proc, "image_processor", proc)


def processor_pixels(ip, path):
    from PIL import Image
    img = Image.open(path)
    out = ip(images=[img], return_tensors="pt")
    thw = [int(x) for x in out["image_grid_thw"][0]]
    pv = out["pixel_values"].float().numpy()
    return pv, thw


# ----------------------------------------------------------------------------- --weights hf
def shipped_rename(ck):
    """RT-43: a conversion mapping shipped by transformers for inkling2, applied as regex renames when it is a plain
    renaming list; None when there is none (the hand map then applies)."""
    try:
        from transformers.conversion_mapping import get_checkpoint_conversion_mapping
        maps = get_checkpoint_conversion_mapping("inkling2")
    except Exception:
        return None
    if not maps:
        return None
    k = ck
    for m in maps:
        src, dst = getattr(m, "source_patterns", None), getattr(m, "target_patterns", None)
        if src is None or dst is None or getattr(m, "operations", None):
            return None
        for s, d in zip(src, dst):
            k = re.sub(s, d, k)
    return k[len("model.vision_tower."):] if k.startswith("model.vision_tower.") else None


def build_hf_model(hf_cfg, hf_vit):
    import torch
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.models.inkling2.modeling_inkling2 import Inkling2VisionModel

    vc = AutoConfig.from_pretrained(hf_cfg).vision_config
    model = Inkling2VisionModel(vc).eval().float()
    sd_model = model.state_dict()
    with safe_open(hf_vit, "pt") as f:
        ckeys = [k for k in f.keys() if k.startswith("model.visual.")]
        if len(ckeys) != 422:
            raise SystemExit(f"HF-LOAD FAIL: {len(ckeys)} model.visual.* keys in {hf_vit}, expected 422")
        raw = {k: f.get_tensor(k).float() for k in ckeys}
    for name, mapper in (("shipped", shipped_rename), ("hand", hf_module_key)):
        sd = {}
        for ck, t in raw.items():
            mk = mapper(ck)
            if mk is None:
                sd = None
                break
            sd[mk] = t
        if sd is None:
            continue
        for mk, t in sd.items():
            if mk in sd_model and tuple(t.shape) != tuple(sd_model[mk].shape):
                raise SystemExit(f"HF-LOAD FAIL: shape {tuple(t.shape)} != module {tuple(sd_model[mk].shape)} for {mk}")
        res = model.load_state_dict(sd, strict=False)
        print(f"HF-KEYMAP source={name} projector_bias={vc.projector_bias}")
        print(f"HF-LOAD missing={len(res.missing_keys)} unexpected={len(res.unexpected_keys)}")
        if not res.missing_keys and not res.unexpected_keys:
            return model, torch
        print(f"HF-LOAD detail missing={res.missing_keys[:8]} unexpected={res.unexpected_keys[:8]}", file=sys.stderr)
    raise SystemExit("HF-LOAD FAIL: missing/unexpected keys remain (names or shapes differ from the in-library module)")


def run_hf(a, rows, ip):
    model, torch = build_hf_model(a.hf_cfg, a.hf_vit)
    torch.set_grad_enabled(False)

    def embed(pv, thw):
        out = model(pixel_values=torch.from_numpy(pv), image_grid_thw=torch.tensor([thw]))
        return out.pooler_output.float().numpy()
    return embed


# ----------------------------------------------------------------------------- --weights mmproj (numpy port, diagnostic)
def _erf(x):
    # Abramowitz-Stegun 7.1.26 (|err| < 1.5e-7): numpy has no erf
    s = np.sign(x)
    x = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * x)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-x * x)
    return s * y


def gelu(x):
    return 0.5 * x * (1.0 + _erf(x / math.sqrt(2.0)))


def layer_norm(x, w, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


def interp_pos(pe, hp, wp, g):
    """Bilinear (align_corners=False, torch edge clamp) resample of the [g*g, D] position table to hp x wp."""
    pe = pe.reshape(g, g, -1)

    def axis(n):
        c = np.clip((np.arange(n) + 0.5) * g / n - 0.5, 0, None)
        i0 = np.minimum(np.floor(c).astype(int), g - 1)
        return i0, np.minimum(i0 + 1, g - 1), (c - i0).astype(np.float32)
    y0, y1, wy = axis(hp)
    x0, x1, wx = axis(wp)
    wy, wx = wy[:, None, None], wx[None, :, None]
    top = pe[y0][:, x0] * (1 - wx) + pe[y0][:, x1] * wx
    bot = pe[y1][:, x0] * (1 - wx) + pe[y1][:, x1] * wx
    return top * (1 - wy) + bot * wy


def merged_order(x, rows, cols):
    """[2*rows, 2*cols, ...] patch grid -> patch sequence in (tile row, tile col, merge row, merge col) order."""
    x = x.reshape(rows, MERGE, cols, MERGE, *x.shape[2:])
    return x.transpose(0, 2, 1, 3, *range(4, x.ndim)).reshape(rows * cols * MERGE * MERGE, *x.shape[4:])


def rope_tables(pos, head_dim, theta):
    spatial = head_dim // 2
    inv = 1.0 / (theta ** (np.arange(0, spatial, 2, dtype=np.float32) / spatial))
    fr = pos[..., None].astype(np.float32) * inv  # [N, 2, spatial/2]
    cos, sin = np.cos(fr), np.sin(fr)

    def comp(f):
        return np.repeat(np.concatenate([f[:, 1], f[:, 0]], -1), 2, -1)  # width then height, interleaved pairs
    return comp(cos), comp(sin)


def rot_pair(x):
    x = x.reshape(*x.shape[:-1], -1, 2)
    return np.stack((-x[..., 1], x[..., 0]), -1).reshape(*x.shape[:-2], -1)


class Mmproj:
    def __init__(self, path):
        import gguf
        self.q = gguf.GGMLQuantizationType
        self.t = {t.name: t for t in gguf.GGUFReader(path).tensors}

    def get(self, *cands):
        for c in cands:
            if c in self.t:
                t = self.t[c]
                d = t.data
                if t.tensor_type == self.q.BF16:
                    return (d.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
                return d.astype(np.float32)
        have = sorted(n for n in self.t if n.startswith(("v.", "mm.")) and ".blk." not in n)
        raise KeyError(f"mmproj has none of {cands}; non-block tensors: {have}")

    def blk(self, i, *toks, suffix=".weight"):
        return self.get(*[f"v.blk.{i}.{t}{suffix}" for t in toks])


def mmproj_embed(mp, pv, thw, cfg):
    rows, cols = thw[1], thw[2]
    hid, heads, theta, eps, g = cfg["hidden"], cfg["heads"], cfg["theta"], cfg["eps"], cfg["grid"]
    hd = hid // heads
    pat = pv.reshape(-1, MERGE, PATCH, MERGE, PATCH, 3).transpose(0, 1, 3, 2, 4, 5).reshape(-1, PATCH * PATCH * 3)
    w = mp.get("v.patch_embd.weight").reshape(hid, 3, PATCH, PATCH).transpose(0, 2, 3, 1).reshape(hid, -1)
    x = pat @ w.T
    pe = mp.get("v.position_embd.weight").reshape(g * g, hid)
    x = x + merged_order(interp_pos(pe, rows * MERGE, cols * MERGE, g), rows, cols)
    cls = mp.get("v.class_embd", "v.cls_embd", "v.class_embd.weight").reshape(-1) + mp.get("v.cls_pos_embd", "v.cls_position_embd", "v.cls_pos_embd.weight", "v.class_position_embd.weight").reshape(-1)
    x = np.concatenate([cls[None], x], 0)
    x = layer_norm(x, mp.get("v.pre_ln.weight", "v.ln_pre.weight"), mp.get("v.pre_ln.bias", "v.ln_pre.bias"), eps)
    hh, ww = np.meshgrid(np.arange(rows * MERGE), np.arange(cols * MERGE), indexing="ij")
    pos = merged_order(np.stack([hh, ww], -1), rows, cols) + 1
    pos = np.concatenate([np.zeros((1, 2), pos.dtype), pos], 0)
    cos, sin = rope_tables(pos, hd, theta)
    cos, sin = cos[:, None, :], sin[:, None, :]
    for i in range(cfg["layers"]):
        h = layer_norm(x, mp.blk(i, "ln1"), mp.blk(i, "ln1", suffix=".bias"), eps)
        q, k, v = [(h @ mp.blk(i, n).T + mp.blk(i, n, suffix=".bias")).reshape(-1, heads, hd) for n in ("attn_q", "attn_k", "attn_v")]
        q, k = q * cos + rot_pair(q) * sin, k * cos + rot_pair(k) * sin
        s = np.einsum("qhd,khd->hqk", q, k) * hd ** -0.5
        s = np.exp(s - s.max(-1, keepdims=True))
        s /= s.sum(-1, keepdims=True)
        o = np.einsum("hqk,khd->qhd", s, v).reshape(-1, hid)
        o = o @ mp.blk(i, "attn_out").T + mp.blk(i, "attn_out", suffix=".bias")
        x = x + mp.blk(i, "ls1", "ls_1", "layer_scale_1") * o
        h = layer_norm(x, mp.blk(i, "ln2"), mp.blk(i, "ln2", suffix=".bias"), eps)
        h = gelu(h @ mp.blk(i, "ffn_up").T + mp.blk(i, "ffn_up", suffix=".bias")) @ mp.blk(i, "ffn_down").T + mp.blk(i, "ffn_down", suffix=".bias")
        x = x + mp.blk(i, "ls2", "ls_2", "layer_scale_2") * h
    x = x[1:].reshape(-1, MERGE * MERGE * hid)
    return gelu(x @ mp.get("mm.1.weight").T) @ mp.get("mm.2.weight").T


def run_mmproj(a, rows, ip):
    mp = Mmproj(a.mmproj)
    cfg = {"hidden": 1024, "heads": 16, "layers": 23, "theta": 10000.0, "eps": 1e-5, "grid": 32}
    cfg["layers"] = sum(1 for n in mp.t if re.fullmatch(r"v\.blk\.\d+\.ln1\.weight", n))
    return lambda pv, thw: mmproj_embed(mp, pv, thw, cfg)


# ----------------------------------------------------------------------------- oracle driver
def oracle(a):
    rows = read_image_table(a.images)
    ip = load_processor(a.hf_cfg)
    embed = run_hf(a, rows, ip) if a.weights == "hf" else run_mmproj(a, rows, ip)
    os.makedirs(a.out, exist_ok=True)
    for r in rows:
        pv, thw = processor_pixels(ip, r["path"])
        gr, gc = thw[1], thw[2]
        from PIL import Image
        w, h = Image.open(r["path"]).size
        if (gr, gc) != grid_of(w, h):
            raise SystemExit(f"FAIL {r['name']}: processor grid {(gr, gc)} != ceil grid {grid_of(w, h)} of {w}x{h}")
        pix = pix_from_patches(pv, gr, gc)
        emb = np.asarray(embed(pv, thw), dtype=np.float32)
        if emb.shape != (gr * gc, 2304):
            raise SystemExit(f"FAIL {r['name']}: oracle rows {emb.shape} != {(gr * gc, 2304)}")
        if "n_merged" in r and r["n_merged"] != emb.shape[0]:
            raise SystemExit(f"FAIL {r['name']}: oracle rows {emb.shape[0]} != geometry n_merged {r['n_merged']}")
        np.save(os.path.join(a.out, r["name"] + ".emb.npy"), emb)
        np.save(os.path.join(a.out, r["name"] + ".pix.npy"), pix)
        print(f"VIT-ORACLE image={r['name']} rows={emb.shape[0]} weights={a.weights} pix={pix.shape[0]}x{pix.shape[1]}x{pix.shape[2]}", flush=True)
    return 0


# ----------------------------------------------------------------------------- --compare
def ids_lines_with_image(path, tok=IMAGE_TOKEN):
    out = []
    for ln in open(path, encoding="utf-8"):
        ln = ln.strip()
        if ln and tok in (ids := json.loads(ln)["ids"]):
            out.append(ids)
    return out


def span_of(ids, tok=IMAGE_TOKEN):
    s = ids.index(tok)
    n = 0
    while s + n < len(ids) and ids[s + n] == tok:
        n += 1
    if any(i == tok for i in ids[s + n:]):
        raise ValueError("more than one image-token run in one prompt")
    return s, n


def compare(a):
    rows = read_image_table(a.fixtures)
    fails = []
    min_cos, max_rel, checked, spliced = 1.0, 0.0, 0, 0
    id_lines = ids_lines_with_image(a.ids)
    if len(id_lines) != len(rows):
        fails.append(f"prompt-id lines with image tokens {len(id_lines)} != images {len(rows)}")
    ctx_ids = set()
    vit = []
    for k, r in enumerate(rows):
        ref = np.load(os.path.join(a.oracle, r["name"] + ".emb.npy"))
        p = os.path.join(a.dump, f"vit-{k}.npy")
        eng = np.load(p) if os.path.exists(p) else None
        vit.append(eng)
        if eng is None or eng.shape != ref.shape:
            fails.append(f"{r['name']}: engine dump {None if eng is None else eng.shape} vs oracle {ref.shape}")
            print(f"VIT-PARITY image={r['name']} engine_rows={0 if eng is None else eng.shape[0]} oracle_rows={ref.shape[0]} FAIL")
            continue
        c, rel = cos_rows(eng, ref), rel_rows(eng, ref)
        p50 = float(np.median(c))
        ok = bool((c >= MIN_COS).all() and (rel <= MAX_REL).all() and p50 >= MIN_P50_COS)
        min_cos, max_rel, checked = min(min_cos, float(c.min())), max(max_rel, float(rel.max())), checked + eng.shape[0]
        if not ok:
            fails.append(f"{r['name']}: min_cos {c.min():.6f} p50_cos {p50:.6f} max_rel {rel.max():.6f} (bad rows {np.flatnonzero((c < MIN_COS) | (rel > MAX_REL))[:8].tolist()})")
        print(f"VIT-PARITY image={r['name']} engine_rows={eng.shape[0]} oracle_rows={ref.shape[0]} {'ok' if ok else 'FAIL'}")
    for k, r in enumerate(rows):
        if k >= len(id_lines) or vit[k] is None:
            continue
        try:
            s, n = span_of(id_lines[k])
            parts = sorted(int(re.fullmatch(rf"splice-{k}-c(\d+)\.json", f).group(1)) for f in os.listdir(a.dump) if re.fullmatch(rf"splice-{k}-c\d+\.json", f))
            if not parts:
                raise ValueError("no splice dump files")
            pre, post, nxt = [], [], None
            for j in parts:
                meta = json.load(open(os.path.join(a.dump, f"splice-{k}-c{j}.json"), encoding="utf-8"))
                if meta["s"] != s or meta["n"] != n:
                    raise ValueError(f"chunk {j} json s={meta['s']} n={meta['n']} != prompt ids s={s} n={n}")
                if nxt is not None and meta["row0"] != nxt:
                    raise ValueError(f"chunk {j} row0 {meta['row0']} is not contiguous (want {nxt})")
                nxt = meta["row0"] + meta["rows"]
                pre.append(np.load(os.path.join(a.dump, f"splice-{k}-c{j}.pre.npy")))
                post.append(np.load(os.path.join(a.dump, f"splice-{k}-c{j}.post.npy")))
            pre, post = np.concatenate(pre), np.concatenate(post)
            if pre.shape[0] != n + 2:
                raise ValueError(f"window rows {pre.shape[0]} != n+2 = {n + 2}")
            if n != vit[k].shape[0]:
                raise ValueError(f"prompt image tokens {n} != ViT rows {vit[k].shape[0]}")
            ctx_ids.add(id_lines[k][s - 1])
            if a.content_image_id is not None and id_lines[k][s - 1] != a.content_image_id:
                raise ValueError(f"id at s-1 is {id_lines[k][s - 1]}, not <|content_image|> {a.content_image_id}")
            if not np.array_equal(post[0], pre[0]) or not np.array_equal(post[-1], pre[-1]):
                raise ValueError("rows s-1 / s+n changed by the splice")
            sc = cos_rows(post[1:-1], vit[k])
            if float(sc.min()) < SPLICE_MIN_COS:
                raise ValueError(f"spliced rows differ from the ViT dump: min_cos {sc.min():.6f}")
            spliced += n
        except (ValueError, KeyError, OSError) as e:
            fails.append(f"splice {r['name']}: {e}")
    if len(ctx_ids) > 1 or IMAGE_TOKEN in ctx_ids:
        fails.append(f"id at s-1 is not one <|content_image|> id: {sorted(ctx_ids)}")
    if fails:
        for f in fails:
            print(f"VIT-PARITY FAIL {f}")
        print("VIT-PARITY FAIL")
        return 1
    print(f"VIT-PARITY images={len(rows)} rows_checked={checked} min_cos={min_cos:.6f} max_rel={max_rel:.6f} ok")
    print(f"SPLICE images={len(rows)} rows={spliced} ok")
    print("VIT-PARITY PASS")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--weights", choices=("hf", "mmproj"))
    ap.add_argument("--hf-cfg")
    ap.add_argument("--hf-vit")
    ap.add_argument("--mmproj")
    ap.add_argument("--images")
    ap.add_argument("--out")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--oracle")
    ap.add_argument("--dump")
    ap.add_argument("--ids")
    ap.add_argument("--fixtures")
    ap.add_argument("--content-image-id", type=int, default=None, help="expected id at s-1 (default: any one consistent id)")
    a = ap.parse_args(argv)
    if a.compare:
        for f in ("oracle", "dump", "ids", "fixtures"):
            if not getattr(a, f):
                ap.error(f"--compare needs --{f}")
        return compare(a)
    for f in ("weights", "hf_cfg", "images", "out"):
        if not getattr(a, f):
            ap.error(f"--{f.replace('_', '-')} is required")
    if a.weights == "hf" and not a.hf_vit:
        ap.error("--weights hf needs --hf-vit")
    if a.weights == "mmproj" and not a.mmproj:
        ap.error("--weights mmproj needs --mmproj")
    return oracle(a)


if __name__ == "__main__":
    sys.exit(main())
