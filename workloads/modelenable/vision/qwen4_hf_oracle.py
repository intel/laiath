#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Qwen4-35B-A3B vision dump-compare oracle (dump-compare oracle plan; models on `inkling2_vit_oracle.py`).

The 35B BF16 text model (~70 GB) is never loaded (box RAM 30 GB). Legs, selected with `--legs`:
  ids     HF chat template + processor `input_ids` (image and video parts) vs the engine prompt ids
          (`LAIATH_DUMP_PROMPT_IDS` file) and the PLE row ids at pad positions (raw, unmasked).
          `Q4V oracle ids ids_equal=1 template_image_video=1 ple_ids=raw`
  rope    HF `get_rope_index` on a meta-device model built from config only, vs the engine mrope triples of the
          `vit_splice_rows` trace (`LAIATH_TRACE_SPLICE_ROWS`, server log).  } together with pix:
  pix     HF processor `grid_thw` vs the engine splice length (exact); pixel values vs an engine pixel dump
          (`pix-<k>.npy`, max-abs <= 1e-5) when one exists.
          `Q4V oracle rope triples_equal=1 pix_equal=1 grid_equal=1`
  vit     HF vision tower (only the `model.visual.*` tensors, fetched by HTTP range from the shards) over the HF
          processor pixels vs the engine ViT rows (`vit-<k>.npy`), per-row cosine / max_rel.
          `Q4V oracle vit rows=<n> min_cos>=0.95 frac_lt_0.99<=0.02 vit_finite=1`
  argmax  full-model first-token argmax: BLOCKED on a 30 GB box (35B BF16 ~70 GB). Prints
          `Q4V oracle argmax=blocked reason=ram`; it is a user gap, never a PASS and never a failure here.
Request order of the engine artefacts (ids lines, dump index k, trace pieces) is: the `fixtures.json` images in file
order, then the `video.json` video. HF reference code and weights are fetched ON the box with `--fetch` into
`--hfref` (default `$HOME/.cache/laiath-setup/hfref4`); nothing is copied from the client.
Exit 0 when every non-blocked leg passes, 1 otherwise. A line ending ` FAIL` names the failing leg.
"""

import argparse
import json
import os
import re
import struct
import sys
import urllib.request

REPO_ID = "Qwen/Qwen4-35B-A3B"
# ViT parity rule. The values were measured on the Qwen4 path (log runs/V13-HF-ORACLE-20261223T024134Z.log: engine bf16
# activations vs HF f32, min cos 0.981-0.996, p50 >= 0.9986, <= 0.5% of rows below 0.99, max_rel <= 0.23), not a proxy.
MIN_COS, MAX_REL, MIN_P50_COS, TAIL_COS, MAX_TAIL_FRAC = 0.95, 0.40, 0.997, 0.99, 0.02
PIX_TOL = 1e-5
RAW_FETCH_SUFFIXES = (".py", ".json", ".jinja", ".txt", ".model")
SKIP_FETCH = ("model.safetensors.index.json",)  # fetched separately, kept
MAX_SMALL_FILE = 64 << 20


def out(line):
    print(line, flush=True)


# ----------------------------------------------------------------------------- fetch (on the box)
def endpoint():
    return os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")


def http_get(url, headers=None, timeout=120):
    req = urllib.request.Request(url, headers=dict(headers or {}, **{"User-Agent": "curl/8.0"}))
    with urllib.request.urlopen(req, timeout=timeout) as r:  # honours https_proxy / http_proxy
        return r.read()


def list_repo_files(repo=REPO_ID):
    """`[(path, size)]` of the repo tree (HF `api/models/<repo>/tree/main?recursive=1`)."""
    data = json.loads(http_get(f"{endpoint()}/api/models/{repo}/tree/main?recursive=1"))
    return [(e["path"], e.get("size", 0)) for e in data if e.get("type") == "file"]


def fetch_reference_code(dst, repo=REPO_ID):
    """Download the small reference files (modeling/processing/encoding py, configs, template, tokenizer) to `dst`."""
    os.makedirs(dst, exist_ok=True)
    n = 0
    for path, size in list_repo_files(repo):
        if "/" in path or not path.endswith(RAW_FETCH_SUFFIXES) or size > MAX_SMALL_FILE:
            continue
        target = os.path.join(dst, path)
        if os.path.exists(target) and os.path.getsize(target) == size:
            continue
        with open(target, "wb") as f:
            f.write(http_get(f"{endpoint()}/{repo}/resolve/main/{path}"))
        n += 1
    return n


def fetch_visual_weights(dst, repo=REPO_ID):
    """Write `<dst>/vision.safetensors` holding only the `model.visual.*` tensors, read by HTTP range from the
    shards named in model.safetensors.index.json (the text experts are never downloaded)."""
    target = os.path.join(dst, "vision.safetensors")
    if os.path.exists(target) and os.path.getsize(target) > 0:
        return target
    index = json.loads(http_get(f"{endpoint()}/{repo}/resolve/main/model.safetensors.index.json"))
    shards = sorted({s for k, s in index["weight_map"].items() if k.startswith("model.visual.")})
    tensors = {}  # name -> (meta, bytes)
    for shard in shards:
        url = f"{endpoint()}/{repo}/resolve/main/{shard}"
        hlen = struct.unpack("<Q", http_get(url, {"Range": "bytes=0-7"}))[0]
        header = json.loads(http_get(url, {"Range": f"bytes=8-{8 + hlen - 1}"}))
        base = 8 + hlen
        for name, meta in header.items():
            if not name.startswith("model.visual."):
                continue
            lo, hi = meta["data_offsets"]
            data = http_get(url, {"Range": f"bytes={base + lo}-{base + hi - 1}"}) if hi > lo else b""
            tensors[name] = ({"dtype": meta["dtype"], "shape": meta["shape"]}, data)
    header, blob, off = {}, bytearray(), 0
    for name, (meta, data) in tensors.items():
        header[name] = dict(meta, data_offsets=[off, off + len(data)])
        blob += data
        off += len(data)
    hb = json.dumps(header, separators=(",", ":")).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    with open(target, "wb") as f:
        f.write(struct.pack("<Q", len(hb)) + hb + bytes(blob))
    return target


# ----------------------------------------------------------------------------- pure helpers
def cos_rows(a, b):
    import numpy as np
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-30)


def rel_rows(a, b):
    import numpy as np
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return np.abs(a - b).max(-1) / (np.abs(b).max(-1) + 1e-12)


def vit_verdict(cos, rel):
    """(ok, min_cos, max_rel, p50, frac): all finite, min cos >= MIN_COS, max_rel <= MAX_REL, median cos >= MIN_P50_COS,
    frac = share of rows with cos < TAIL_COS <= MAX_TAIL_FRAC."""
    import numpy as np
    mc, mr, p50 = float(cos.min()), float(rel.max()), float(np.median(cos))
    frac = float((cos < TAIL_COS).mean())
    ok = bool(np.isfinite(cos).all() and mc >= MIN_COS and mr <= MAX_REL and p50 >= MIN_P50_COS and frac <= MAX_TAIL_FRAC)
    return ok, mc, mr, p50, frac


def parse_trace(lines):
    """Group `vit_splice_rows` log lines into requests: `[[{abs_start, len, image_index, mrope: [(t,h,w)...]}]]`.
    A new request starts at a piece with image_index 0 and row_offset 0."""
    reqs = []
    for line in lines:
        if "vit_splice_rows" not in line:
            continue
        kv = dict(re.findall(r"(\w+)=([^\s]+)", line))
        piece = {"abs_start": int(kv["abs_start"]), "len": int(kv["len"]), "image_index": int(kv["image_index"]),
                 "row_offset": int(kv.get("row_offset", 0)),
                 "mrope": [tuple(int(x) for x in t.split(":")) for t in kv["mrope"].strip('"').split(",") if t]}
        if not reqs or (piece["image_index"] == 0 and piece["row_offset"] == 0):
            reqs.append([])
        reqs[-1].append(piece)
    return reqs


def read_ids(path):
    return [json.loads(l)["ids"] for l in open(path, encoding="utf-8") if l.strip()]


def read_requests(images_dir):
    """(image rows, video row | None) from fixtures.json / video.json; request order = images then video."""
    rows = json.load(open(os.path.join(images_dir, "fixtures.json"), encoding="utf-8"))
    rows = rows.get("fixtures", rows) if isinstance(rows, dict) else rows
    vp = os.path.join(images_dir, "video.json")
    return rows, (json.load(open(vp, encoding="utf-8")) if os.path.exists(vp) else None)


# ----------------------------------------------------------------------------- HF side (torch / transformers)
def load_hf(hfref):
    from transformers import AutoConfig, AutoProcessor
    cfg = AutoConfig.from_pretrained(hfref, trust_remote_code=True)
    proc = AutoProcessor.from_pretrained(hfref, trust_remote_code=True)
    return cfg, proc


def hf_messages(images_dir, row, video):
    from PIL import Image
    if video is not None:
        frames = [Image.open(os.path.join(images_dir, n + ".png")).convert("RGB") for n in video["frames"]]
        return [{"role": "user", "content": [{"type": "text", "text": video["prompt"]}, {"type": "video"}]}], None, frames
    img = Image.open(os.path.join(images_dir, row["name"] + ".png")).convert("RGB")
    return [{"role": "user", "content": [{"type": "text", "text": row["prompt"]}, {"type": "image"}]}], [img], None


def hf_inputs(proc, images_dir, row, video):
    msgs, imgs, frames = hf_messages(images_dir, row, video)
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    kw = {"text": [text], "return_tensors": "pt"}
    if imgs:
        kw["images"] = imgs
    if frames:
        # the engine request carries the frames as given (fps + frames_indices): no HF resampling, and the
        # timestamp text needs the metadata (without it the processor assumes fps=24 and resamples)
        fps = float(video.get("fps", 2.0))
        kw["videos"] = [frames]
        kw["video_metadata"] = [{"total_num_frames": len(frames), "fps": fps, "frames_indices": list(range(len(frames))),
                                 "duration": len(frames) / fps}]
        kw["do_sample_frames"] = False
    return proc(**kw), text


def request_list(images_dir):
    rows, video = read_requests(images_dir)
    return [(r, None) for r in rows] + ([(video, video)] if video else [])


def ple_masks_pad(hfref):
    """Heuristic scan of the fetched modeling code: True when a PLE / n-gram hash input is masked at multimodal pad
    positions (the engine uses the raw ids). Scans `modeling_qwen4*.py` for a masked_fill/where on the image or
    video token id near a ple/ngram identifier."""
    for fn in sorted(os.listdir(hfref)):
        if fn.startswith("modeling_qwen4") and fn.endswith(".py"):
            src = open(os.path.join(hfref, fn), encoding="utf-8").read()
            for m in re.finditer(r"(?i)(ple|ngram|n_gram)", src):
                window = src[max(0, m.start() - 400): m.end() + 400]
                if re.search(r"(?i)(image_token_id|video_token_id|multimodal_mask|visual_pos_masks)", window) and \
                        re.search(r"masked_fill|torch\.where|\[[^\]]*mask[^\]]*\]\s*=", window):
                    return True
    return False


def leg_ids(a, proc):
    ok_ids = template_ok = True
    eng = read_ids(a.ids)
    reqs = request_list(a.images)
    if len(eng) < len(reqs):
        out(f"Q4V oracle ids missing_requests={len(reqs) - len(eng)} FAIL")
        return False
    pad_ids = {int(getattr(proc, "image_token_id", 248056)), int(getattr(proc, "video_token_id", 248057))}
    pad_ok = True
    for k, (row, video) in enumerate(reqs):
        inp, text = hf_inputs(proc, a.images, row, video)
        hf = inp["input_ids"][0].tolist()
        same = hf == list(eng[k])
        ok_ids &= same
        kind = "video" if video else "image"
        template_ok &= same and (("<|video_pad|>" if video else "<|image_pad|>") in text)
        pad_pos = [i for i, t in enumerate(hf) if t in pad_ids]
        pad_ok &= bool(pad_pos) and all(eng[k][i] == hf[i] for i in pad_pos)  # engine PLE rows key on the raw pad id
        if not same:
            first = next((i for i, (x, y) in enumerate(zip(hf, eng[k])) if x != y), min(len(hf), len(eng[k])))
            out(f"Q4V oracle ids request={k} kind={kind} first_diff={first} hf_len={len(hf)} engine_len={len(eng[k])}")
            gk = "video_grid_thw" if video else "image_grid_thw"
            out(f"Q4V oracle ids diag request={k} hf_grid={inp[gk].tolist()} hf_pad={sum(t in pad_ids for t in hf)} "
                f"engine_pad={sum(t in pad_ids for t in eng[k])} hf_win={hf[max(0, first - 3): first + 5]} "
                f"engine_win={list(eng[k])[max(0, first - 3): first + 5]}")
    raw = pad_ok and not ple_masks_pad(a.hfref)
    ok = ok_ids and template_ok and raw
    out(f"Q4V oracle ids ids_equal={int(ok_ids)} template_image_video={int(template_ok)} ple_ids={'raw' if raw else 'masked'}"
        + ("" if ok else " FAIL"))
    return ok


def meta_rope_index(cfg, hf_in):
    """HF get_rope_index on a meta-device model built from config only (no weights, no RAM).

    The rope methods live in `Qwen4MoeModel` (the `.model` of `Qwen4MoeForConditionalGeneration`); the
    text-only `AutoModelForCausalLM` class has none."""
    import torch
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForConditionalGeneration
    with torch.device("meta"):
        model = Qwen4MoeForConditionalGeneration._from_config(cfg)
    pos, _ = model.model.get_rope_index(
        hf_in["input_ids"], hf_in["mm_token_type_ids"],
        image_grid_thw=hf_in.get("image_grid_thw"), video_grid_thw=hf_in.get("video_grid_thw"),
        attention_mask=hf_in.get("attention_mask"))
    return pos


def leg_rope_pix(a, cfg, proc):
    import numpy as np
    reqs = request_list(a.images)
    traces = parse_trace(open(a.trace, encoding="utf-8", errors="replace").read().splitlines())
    if len(traces) < len(reqs):
        out(f"Q4V oracle rope missing_trace_requests={len(reqs) - len(traces)} FAIL")
        return False
    triples_ok = grid_ok = True
    pix_ok = True
    pix_proxy = False
    for k, (row, video) in enumerate(reqs):
        inp, _ = hf_inputs(proc, a.images, row, video)
        pos = meta_rope_index(cfg, inp)[:, 0, :].numpy()  # [3, L]
        grid = inp["video_grid_thw" if video else "image_grid_thw"]
        merged = int(sum(int(t) * int(h) * int(w) for t, h, w in grid.tolist()) // 4)
        pieces = traces[k]
        eng_rows = sum(p["len"] for p in pieces)
        grid_ok &= merged == eng_rows
        for p in pieces:
            hf_t = pos[:, p["abs_start"]: p["abs_start"] + p["len"]].T
            eng_t = np.array(p["mrope"], dtype=np.int64)
            triples_ok &= hf_t.shape == eng_t.shape and bool((hf_t == eng_t).all())
        pix_path = os.path.join(a.dump, f"pix-{k}.npy")
        if os.path.exists(pix_path):
            ref = inp["pixel_values_videos" if video else "pixel_values"].float().numpy()
            eng = np.load(pix_path).astype(np.float32)
            if eng.size != ref.size:  # report both shapes and grids instead of raising on the reshape
                out(f"Q4V oracle rope pix_shape request={k} hf={tuple(ref.shape)} engine={tuple(eng.shape)} grid={grid.tolist()}")
                pix_ok = False
                continue
            pix_ok &= float(np.abs(ref - eng.reshape(ref.shape)).max()) <= PIX_TOL
        else:
            pix_proxy = True
    pix = "proxy" if pix_proxy else int(pix_ok)
    ok = triples_ok and grid_ok and not pix_proxy and pix_ok
    out(f"Q4V oracle rope triples_equal={int(triples_ok)} pix_equal={pix} grid_equal={int(grid_ok)}" + ("" if ok else " FAIL"))
    return ok


def build_hf_visual(cfg, vision_file):
    import torch
    from safetensors.torch import load_file
    # AutoModelForCausalLM builds the text-only class (no `visual`); the vision tower lives on the
    # conditional-generation class, as in meta_rope_index.
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForConditionalGeneration
    with torch.device("meta"):
        model = Qwen4MoeForConditionalGeneration._from_config(cfg)
    # Real init on CPU, not meta + to_empty: to_empty leaves the non-persistent buffers (rotary inv_freq) as
    # uninitialised memory, which load_state_dict cannot fill, so the reference would be garbage.
    visual = type(model.model.visual)._from_config(cfg.vision_config, dtype=torch.float32)
    sd = {k[len("model.visual."):]: v.float() for k, v in load_file(vision_file).items()}
    missing, unexpected = visual.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"visual state: missing={missing[:3]} unexpected={unexpected[:3]}")
    return visual.float().eval()


def leg_vit(a, cfg, proc):
    import numpy as np
    import torch
    visual = build_hf_visual(cfg, os.path.join(a.hfref, "vision.safetensors"))
    reqs = request_list(a.images)
    total, min_cos, worst_frac, finite, ok = 0, 1.0, 0.0, True, True
    for k, (row, video) in enumerate(reqs):
        inp, _ = hf_inputs(proc, a.images, row, video)
        key = "pixel_values_videos" if video else "pixel_values"
        grid = inp["video_grid_thw" if video else "image_grid_thw"]
        with torch.no_grad():
            ref = visual(inp[key].float(), grid_thw=grid)
        ref = getattr(ref, "pooler_output", ref[0] if isinstance(ref, (tuple, list)) else ref)
        ref = ref.float().numpy()
        eng = np.load(os.path.join(a.dump, f"vit-{k}.npy")).astype(np.float32)
        if eng.shape != ref.shape:
            out(f"Q4V oracle vit request={k} shape_engine={eng.shape} shape_hf={ref.shape} FAIL")
            ok = False
            continue
        cos, rel = cos_rows(eng, ref), rel_rows(eng, ref)
        good, mc, mr, p50, frac = vit_verdict(cos, rel)
        finite &= bool(np.isfinite(eng).all())
        total += eng.shape[0]
        min_cos = min(min_cos, mc)
        worst_frac = max(worst_frac, frac)
        ok &= good
        out(f"Q4V oracle vit_request={k} rows={eng.shape[0]} min_cos={mc:.6f} max_rel={mr:.4f} p50_cos={p50:.6f} frac_lt_0.99={frac:.4f}")
    ok &= finite and total > 0
    if ok:
        out(f"Q4V oracle vit rows={total} min_cos>={MIN_COS} frac_lt_0.99<={MAX_TAIL_FRAC} vit_finite=1")
    else:
        out(f"Q4V oracle vit rows={total} min_cos={min_cos:.6f} frac_lt_0.99={worst_frac:.4f} vit_finite={int(finite)} FAIL")
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--legs", default="ids,rope,vit,argmax", help="comma list of ids,rope,vit,argmax (rope covers pix)")
    ap.add_argument("--hfref", default=os.path.join(os.path.expanduser("~"), ".cache", "laiath-setup", "hfref4"))
    ap.add_argument("--fetch", action="store_true", help="download the reference code and the model.visual tensors into --hfref (on this box)")
    ap.add_argument("--images", help="make_fixtures.py --q4v dir (fixtures.json, video.json, PNGs)")
    ap.add_argument("--dump", help="dir with vit-<k>.npy (and optional pix-<k>.npy), k in request order")
    ap.add_argument("--ids", help="LAIATH_DUMP_PROMPT_IDS file of the engine run")
    ap.add_argument("--trace", help="server.log of the run with LAIATH_TRACE_SPLICE_ROWS")
    a = ap.parse_args(argv)
    legs = [x for x in a.legs.split(",") if x]
    bad = [x for x in legs if x not in ("ids", "rope", "vit", "argmax")]
    if bad:
        ap.error(f"unknown legs {bad}")
    ok = True
    if a.fetch:
        n = fetch_reference_code(a.hfref)
        vf = fetch_visual_weights(a.hfref)
        out(f"Q4V oracle fetch files={n} vision={os.path.getsize(vf)} dir={a.hfref}")
    if "argmax" in legs:
        out("Q4V oracle argmax=blocked reason=ram")
    real = [x for x in legs if x != "argmax"]
    if real:
        if not (a.images and a.dump and a.ids and a.trace):
            ap.error("legs ids/rope/vit need --images --dump --ids --trace")
        cfg, proc = load_hf(a.hfref)
        if "ids" in legs:
            ok &= leg_ids(a, proc)
        if "rope" in legs:
            ok &= leg_rope_pix(a, cfg, proc)
        if "vit" in legs:
            ok &= leg_vit(a, cfg, proc)
    out("Q4V oracle PASS" if ok else "Q4V oracle FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
