#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Conformance (S-586) of image prompts for the inkling2_mini vision path.

    me_vision_conf.py --tier A --fixtures D --gguf G --mmproj MP --manifest M --exe X [--max-ctx N --pool-blocks N
                      --env-allow LAIATH_DUMP_PROMPT_IDS --hf-cfg DIR --hf-python PY --limit N --out DIR]
    me_vision_conf.py --tier B ...same flags without --env-allow

Tier A: the engine prompt token ids of each image message (LAIATH_DUMP_PROMPT_IDS, one `{"i","n","ids"}` line per
admitted request, state.rs dump_prompt_ids_dbg) equal the ids of the HF processor (`AutoProcessor.from_pretrained`
of the HF config dir, run in a worker subprocess of the aux venv that has transformers). The reference is `hf` only:
when the processor cannot be loaded the driver prints `ME_CONF tierA FAIL ref=unavailable` (no numpy port fallback,
RT-32). Images: fixtures.json, plus geometry.json when it exists (RT-42).
Tier B: engine greedy text of the fixtures.json prompts (thinking on and off, two runs each) against the fixture
`expect_regex` plus the 2a byte-equality rule, marker and n-gram gates; the reference text is the regex (no BF16 HF
generation is runnable). `--limit N` takes the first N prompts.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ME = HERE.parent
# HF cfg dir under the model root, and the aux-venv python (ME_HF_PYTHON, else this interpreter); no absolute default.
DEFAULT_HF_CFG = (os.path.join(os.environ["LAIATH_MODEL_DIR"], "Inkling-2-Mini-hf-cfg")
                  if os.environ.get("LAIATH_MODEL_DIR") else "")
DEFAULT_HF_PY = os.environ.get("ME_HF_PYTHON") or sys.executable
_NO_HF_CFG = "--hf-cfg not given and LAIATH_MODEL_DIR is unset: set LAIATH_MODEL_DIR to the model root"
GEOMETRY_PROMPT = "Describe this image in one sentence."
RUNS = (1, 2)


# ---------------------------------------------------------------- pure helpers (offline-tested)

def compare_ids(engine, ref, tail=()):
    """(equal count, [(index, first mismatch position or None)], stripped) of two lists of id lists, paired by position.
    An empty engine or ref list is always unequal. A pair is equal when e == r, or (tail non-empty) when e is r plus
    exactly the declared `tail` ids as its one suffix (stripped += 1); the tail is never removed from the ref side."""
    equal, detail, stripped = 0, [], 0
    tail = list(tail)
    for i, (e, r) in enumerate(zip(engine, ref)):
        if not e or not r:
            detail.append((i, 0))
        elif e == r:
            equal += 1
            detail.append((i, None))
        elif tail and len(e) == len(r) + len(tail) and e[:len(r)] == r and e[len(r):] == tail:
            equal += 1
            stripped += 1
            detail.append((i, None))
        else:
            pos = next((k for k, (x, y) in enumerate(zip(e, r)) if x != y), min(len(e), len(r)))
            detail.append((i, pos))
    return equal, detail, stripped


def tier_a_lines(images, equal, ref):
    """The tier A evidence lines: `ME_CONF tierA images=<n> equal=<n> ref=<ref>`, then PASS only for a full match
    against the HF reference (never `ref=port`, RT-32)."""
    lines = [f"ME_CONF tierA images={images} equal={equal} ref={ref}"]
    lines.append("ME_CONF tierA PASS" if images > 0 and images == equal and ref == "hf" else "ME_CONF tierA FAIL")
    return lines


def tier_b_cell_ok(runs, regex, markers, loop_fn, scan_fn):
    """`runs` = [(content, finish_reason), ...] of one prompt in one thinking mode: every run matches the regex, ends
    on `stop`, leaks no marker, has no n-gram loop, and all runs are byte-equal. Returns (ok, reason)."""
    if not runs:
        return False, "no runs"
    for k, (content, fin) in enumerate(runs):
        if fin != "stop":
            return False, f"run {k + 1} finish_reason={fin}"
        if not re.search(regex, content):
            return False, f"run {k + 1} does not match {regex!r}"
        if scan_fn(content, markers):
            return False, f"run {k + 1} leaks a control marker"
        if loop_fn(content):
            return False, f"run {k + 1} n-gram loop"
    if len({c for c, _ in runs}) != 1:
        return False, "runs differ"
    return True, ""


def tier_b_lines(compared, ok):
    return [f"ME_CONF tierB compared={compared} ok={ok}",
            "ME_CONF tierB PASS" if compared > 0 and compared == ok else "ME_CONF tierB FAIL"]


def select_prompts(rows, limit=None):
    """First `limit` fixture prompts (all when limit is None or 0)."""
    return list(rows[:limit]) if limit else list(rows)


def new_id_lines(rows, n_seen):
    """Ids of the prompt-id dump lines written after the first `n_seen` ones (one per admitted request)."""
    return [r["ids"] for r in rows[n_seen:]]


# ---------------------------------------------------------------- HF reference worker (aux venv)

THINKING_OFF_EFFORT = "none"  # the worker runs -I, so the value is a local constant
_EFFORT_RE = re.compile(r"Thinking effort level: (.*?)<\|end_message\|>", re.S)


def tier_a_specs(table, geometry):
    """The 7 tier A message specs `{"name", "parts"}`; a part is {"type": "text", "text"} or
    {"type": "image", "path", "mode"}. Missing img256 / img576 raises (fail closed)."""
    def img(path, mode="RGB"):
        return {"type": "image", "path": path, "mode": mode}

    def txt(s):
        return {"type": "text", "text": s}

    by_name = {r["name"]: r for r in table}
    for need in ("img256", "img576"):
        if need not in by_name:
            raise KeyError(f"tier A needs fixture {need}")
    specs = [{"name": r["name"], "parts": [img(r["path"]), txt(r["prompt"])]} for r in table]
    specs += [{"name": g["name"], "parts": [img(g["path"], "RGBA" if "rgba" in g["name"] else "RGB"),
                                            txt(g.get("prompt") or GEOMETRY_PROMPT)]} for g in geometry]
    p256, p576 = by_name["img256"]["path"], by_name["img576"]["path"]
    specs.append({"name": "mix_text_first", "parts": [txt("What is in this image?"), img(p256)]})
    specs.append({"name": "multi", "parts": [img(p256), txt("Compare the two images."), img(p576)]})
    return specs


def engine_message(spec):
    sys.path.insert(0, str(ME))
    import me_client
    content = []
    for p in spec["parts"]:
        if p["type"] == "text":
            content.append({"type": "text", "text": p["text"]})
        else:
            content.append({"type": "image_url", "image_url": {"url": me_client.data_url(p["path"])}})
    return {"role": "user", "content": content}


def hf_conversation(spec, load_image):
    content = []
    for p in spec["parts"]:
        if p["type"] == "text":
            content.append({"type": "text", "text": p["text"]})
        else:
            content.append({"type": "image", "image": load_image(p["path"], p.get("mode", "RGB"))})
    return [{"role": "user", "content": content}]


def hf_template_kwargs():
    return {"add_generation_prompt": True, "tokenize": False, "enable_thinking": False,
            "reasoning_effort": THINKING_OFF_EFFORT}


def hf_worker(spec_path, out_path, hf_cfg, load_image=None, make_processor=None):
    """Runs in the aux venv (-I, transformers + PIL): HF processor ids of each tier A spec, rendered in two steps
    (template to text, then processor call). Writes {"ids": [...], "effort": [...]} or {"error": "..."}; never falls
    back to another reference. The callbacks are resolved lazily so the module imports neither PIL nor transformers."""
    try:
        if load_image is None:
            from PIL import Image

            def load_image(path, mode):
                return Image.open(path).convert(mode)
        if make_processor is None:
            from transformers import AutoProcessor
            make_processor = AutoProcessor.from_pretrained
        proc = make_processor(hf_cfg)
        ids, effort = [], []
        for spec in json.loads(Path(spec_path).read_text(encoding="utf-8")):
            images = [load_image(p["path"], p.get("mode", "RGB")) for p in spec["parts"] if p["type"] == "image"]
            prompt = proc.apply_chat_template(hf_conversation(spec, load_image),
                                              **hf_template_kwargs())
            m = _EFFORT_RE.search(prompt)
            effort.append(m.group(1) if m else "missing")
            out = proc(text=[prompt], images=images or None, add_special_tokens=False, return_tensors=None)
            row = out["input_ids"]
            row = row.tolist() if hasattr(row, "tolist") else row
            ids.append(row[0] if row and isinstance(row[0], list) else row)
        res = {"ids": ids, "effort": effort}
    except Exception as e:  # noqa: BLE001 - reported as ref=unavailable
        res = {"error": f"{type(e).__name__}: {e}"}
    Path(out_path).write_text(json.dumps(res), encoding="utf-8")
    return 0 if "ids" in res else 1


def hf_reference_ids(items, out_dir, hf_cfg, hf_python, effort_out=None):
    """(ids lists | None, error). Runs this file's worker mode with `hf_python`; `effort_out` (a list) gets the
    worker's per-spec effort markers."""
    out_dir = Path(out_dir)
    spec, res = out_dir / "hf_spec.json", out_dir / "hf_ids.json"
    spec.write_text(json.dumps(items), encoding="utf-8")
    res.unlink(missing_ok=True)
    py = hf_python if hf_python and Path(hf_python).exists() else sys.executable
    subprocess.run([py, "-I", str(Path(__file__).resolve()), "--hf-worker", str(spec), str(res), "--hf-cfg", hf_cfg],
                   check=False)
    if not res.exists():
        return None, "worker wrote no result"
    d = json.loads(res.read_text(encoding="utf-8"))
    if effort_out is not None:
        effort_out.extend(d.get("effort") or [])
    return d.get("ids"), d.get("error", "")


# ---------------------------------------------------------------- server and requests

def server_argv(manifest, a):
    """Server argv of a vision driver: manifest server_args, --max-ctx, optional --pool-blocks, --mmproj."""
    argv = list(manifest["server_args"]) + ["--max-ctx", a.max_ctx or manifest["max_ctx"]]
    if a.pool_blocks:
        argv += ["--pool-blocks", a.pool_blocks]
    if a.mmproj:
        argv += ["--mmproj", a.mmproj]
    return argv


def run_tier_a(a, manifest, out, me_client):
    table = me_client.read_fixture_table(a.fixtures, manifest)
    geometry = me_client.read_geometry_table(a.fixtures)
    try:
        specs = tier_a_specs(table, geometry)
    except KeyError as e:
        print(f"ME_CONF tierA FAIL {e}", flush=True)
        return 1
    msgs = [(s["name"], engine_message(s)) for s in specs]
    ids_path = Path(os.environ.get("LAIATH_DUMP_PROMPT_IDS") or out / "ids_conf.jsonl")
    allow = [n for x in a.env_allow for n in x.split(",") if n] + ["LAIATH_DUMP_PROMPT_IDS"]
    env = me_client.strip_env(os.environ, allow)
    env["LAIATH_DUMP_PROMPT_IDS"] = str(ids_path)
    srv = me_client.Server(a.exe, a.gguf, server_argv(manifest, a), env, out / "conf_a")
    srv.start()
    engine = []
    try:
        if not srv.wait_ready():
            print(f"ME_CONF tierA FAIL server not ready, exit={srv.stop()}", flush=True)
            return 1
        for name, m in msgs:
            seen = len(me_client_read(ids_path))
            body = me_client.chat_body([m], enable_thinking=False, temperature=0, max_tokens=1)
            status, resp = me_client.http_json(srv.base + "/v1/chat/completions", body)
            lines = new_id_lines(me_client_read(ids_path), seen)
            print(f"ME_CONF tierA image={name} status={status} dump_lines={len(lines)}", flush=True)
            engine.append(lines[-1] if status == 200 and lines else [])
    finally:
        srv.stop()
    effort = []
    ref, err = hf_reference_ids(specs, out, a.hf_cfg, a.hf_python, effort)
    if ref is None or len(ref) != len(engine):
        print(f"ME_CONF tierA FAIL ref=unavailable {err}", flush=True)
        return 1
    for s, eff in zip(specs, effort):
        print(f"ME_CONF tierA hf_effort={eff} image={s['name']}", flush=True)
    tail = [int(x) for x in a.served_gen_tail.split(",") if x.strip()]
    equal, detail, stripped = compare_ids(engine, ref, tail)
    for (i, pos), e, r in zip(detail, engine, ref):
        if pos is not None:
            print(f"ME_CONF tierA mismatch image={msgs[i][0]} engine_len={len(e)} hf_len={len(r)} first_diff={pos}", flush=True)
    print(f"ME_CONF tierA served_gen_tail={','.join(map(str, tail)) or 'none'} stripped={stripped}", flush=True)
    lines = tier_a_lines(len(engine), equal, "hf")
    print("\n".join(lines), flush=True)
    return 0 if lines[-1].endswith("PASS") else 1


def me_client_read(path):
    import me_metrics
    return me_metrics.read_jsonl(path)


def run_tier_b(a, manifest, out, me_client):
    rows = select_prompts(me_client.read_fixture_table(a.fixtures, manifest), a.limit)
    allow = [n for x in a.env_allow for n in x.split(",") if n]
    env = me_client.strip_env(os.environ, allow)
    markers = me_client.manifest_markers(manifest)
    srv = me_client.Server(a.exe, a.gguf, server_argv(manifest, a), env, out / "conf_b")
    srv.start()
    ok_n = 0
    try:
        if not srv.wait_ready():
            print(f"ME_CONF tierB FAIL server not ready, exit={srv.stop()}", flush=True)
            return 1
        for r in rows:
            cells_ok, why = True, ""
            for thinking in (True, False):
                runs = []
                for k in RUNS:
                    body = me_client.chat_body([me_client.image_message(r["path"], r["prompt"])], enable_thinking=thinking,
                                               temperature=0, max_tokens=a.max_tokens)
                    status, resp = me_client.http_json(srv.base + "/v1/chat/completions", body)
                    if status != 200 or not isinstance(resp, dict) or not resp.get("choices"):
                        runs.append((f"HTTP {status}", None))
                        continue
                    ch = resp["choices"][0]
                    runs.append(((ch.get("message") or {}).get("content") or "", ch.get("finish_reason")))
                ok, reason = tier_b_cell_ok(runs, r["expect_regex"], markers, me_client.ngram_loop, me_client.scan_markers)
                print(f"ME_CONF tierB image={r['name']} thinking={'on' if thinking else 'off'} ok={int(ok)} "
                      f"reason={reason or '-'} text={runs[0][0][:120]!r}", flush=True)
                if not ok:
                    cells_ok, why = False, reason
            ok_n += int(cells_ok)
    finally:
        srv.stop()
    lines = tier_b_lines(len(rows), ok_n)
    print("\n".join(lines), flush=True)
    return 0 if lines[-1].endswith("PASS") else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "--hf-worker":  # aux-venv mode: no engine imports
        cfg = argv[argv.index("--hf-cfg") + 1] if "--hf-cfg" in argv else DEFAULT_HF_CFG
        if not cfg:
            sys.exit(_NO_HF_CFG)
        return hf_worker(argv[1], argv[2], cfg)
    sys.path.insert(0, str(ME))
    import me_client
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tier", choices=("A", "B"), required=True)
    ap.add_argument("--fixtures", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--mmproj")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--exe", default=str(me_client.REPO / "laiath" / "target" / "release" / "laiath-api"))
    ap.add_argument("--max-ctx")
    ap.add_argument("--pool-blocks")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--env-allow", action="append", default=[])
    ap.add_argument("--hf-cfg", default=DEFAULT_HF_CFG)
    ap.add_argument("--hf-python", default=DEFAULT_HF_PY)
    ap.add_argument("--limit", type=int, default=0)
    # The Inkling served template (arches.rs INKLING2_SERVED_TEMPLATE) appends <|message_model|> (200001); the upstream
    # HF template has no generation tail (plan.md section 31). Default empty = strict compare.
    ap.add_argument("--served-gen-tail", default="", help="comma-separated ids removed as one engine-side suffix")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.tier == "A" and not a.hf_cfg:  # only Tier A runs the HF reference
        ap.error(_NO_HF_CFG)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    return (run_tier_a if a.tier == "A" else run_tier_b)(a, manifest, out, me_client)


if __name__ == "__main__":
    sys.exit(main())
