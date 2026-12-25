#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""weights_fit.py - will the GGUF weights fit this box? Writes <task>/weights-fit.json (laiath.weights-fit/v1).

    python .laiath/scripts/weights_fit.py --task <dir> [--gguf PATH] [--ctx N] [--ceiling-gb X --ceiling-source TEXT] [--platform ID] [--force]

Sources: size/quant from capability_probe.py --facts, KV from capability_probe.py --model-info (only with --ctx),
RAM/disk from <task>/host-ready.json, device total from <task>/scope/machine-facts.json (gpu_memory.total_memory,
nominal only), TTM page limit (pages x page size) from the machine-facts `pages_limit` fact: weights (+KV) over it
are no-fit, an unreadable limit changes nothing. The usable ceiling is never the nominal total: only --ceiling-gb,
else "[needs-measurement]". Accepted ceiling sources: a number you measured or the user gave, passed as --ceiling-gb X
with --ceiling-source TEXT naming where it came from (for example "user:128 GB UMA" or "measured:level-zero-free-after-load");
the TEXT is recorded verbatim and any non-empty text is accepted, nothing else (no env var, no machine-facts total) sets
it. Without one the verdict stays "[needs-measurement]" and the missing list names this flag. When host-ready.json holds no weights-dir disk value and its target is this box
(`target.exec` == "local"), the free space of the GGUF's own folder stands in for it: it only feeds the no-fit side,
a fit still needs the weights-dir value of host-ready.json.
A run without --ceiling-gb never replaces a record that holds a numeric ceiling: it exits 3 and keeps the file,
unless --force is passed (the measured ceiling and its source stay on disk by default).
Units: GiB (1024**3). Exit 0 whenever the file was written; exit 2 when no gguf path is known; exit 3 when the
write would drop an existing numeric ceiling (pass --ceiling-gb with --ceiling-source, or --force).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

SCHEMA = "laiath.weights-fit/v1"
GIB = 1024 ** 3
NEEDS = "[needs-measurement]"
SCRIPTS_DIR = Path(__file__).resolve().parent
TIMEOUT = 120


def _rj(p: Path):
    try:
        v = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return v if isinstance(v, dict) else None


def _run_probe(gguf: str, *flags: str):
    cp = subprocess.run([sys.executable, str(SCRIPTS_DIR / "capability_probe.py"), gguf, *flags],
                        capture_output=True, text=True, timeout=TIMEOUT)
    if cp.returncode != 0:
        raise RuntimeError(f"capability_probe exit {cp.returncode}: {cp.stderr.strip()[:200]}")
    return json.loads(cp.stdout)


def probe_facts(gguf: str) -> dict:
    """capability_probe --facts -> the `facts` block. Tests replace this."""
    return _run_probe(gguf, "--facts").get("facts") or {}


def probe_model_info(gguf: str, ctx: int) -> dict:
    """capability_probe --model-info --ctx N -> the roofline block. Tests replace this."""
    return _run_probe(gguf, "--model-info", "--ctx", str(ctx))


def _num(v):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _fmt(x) -> str:
    return f"{x:.2f}"


def _declared_platform(task: Path, platform_arg: str | None):
    """--platform, else the single platforms[] row of scope/scope.json, else of platforms-input.json."""
    if platform_arg:
        return platform_arg
    sc = _rj(task / "scope" / "scope.json")
    rows = sc.get("platforms") if isinstance(sc, dict) else None
    rows = [p for p in rows if isinstance(p, dict)] if isinstance(rows, list) else []
    if not rows:
        try:
            d = json.loads((task / "platforms-input.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            d = None
        rows = [p for p in d if isinstance(p, dict)] if isinstance(d, list) else []
    if len(rows) == 1 and isinstance(rows[0].get("id"), str) and rows[0]["id"]:
        return rows[0]["id"]
    return None


def compute(task: Path, gguf_arg: str | None, ctx: int | None, ceiling: float | None, ceiling_source: str | None,
            platform: str | None = None):
    intake = _rj(task / "intake.json") or {}
    gguf = gguf_arg or intake.get("gguf_path")
    if not gguf:
        return None
    reasons: list[str] = []
    gp = Path(gguf)
    size = gp.stat().st_size if gp.is_file() else None
    if size is None:
        reasons.append(f"gguf file not found: {gguf}")
    quant: dict = {}
    if size is not None:
        try:
            roles = probe_facts(str(gp)).get("tensor_type_by_role") or {}
            for types in roles.values():
                for t in types:
                    quant[t] = quant.get(t, 0) + 1  # number of tensor roles using the type
        except Exception as e:  # noqa: BLE001 - recorded as a reason
            reasons.append(f"quant types unavailable: {e}")
    rec_g: dict = {"path": str(gguf), "size_bytes": size, "quant_types": quant}
    if intake.get("sha256") and intake.get("gguf_path") == gguf:
        rec_g["sha256"] = intake["sha256"]

    hr = _rj(task / "host-ready.json")
    ram = disk_w = disk_r = None
    disk_fb = None  # free GiB of the gguf folder, local target only; feeds the no-fit side only
    if hr is None:
        reasons.append("host-ready.json absent: run host_ready.py first")
    else:
        ram = _num(hr.get("ram_gb"))
        fd = hr.get("free_disk_gb") if isinstance(hr.get("free_disk_gb"), dict) else {}
        disk_r, disk_w = _num(fd.get("repo")), _num(fd.get("weights_dir"))
        if ram is None:
            reasons.append("host RAM unknown in host-ready.json")
        if disk_w is None:
            reasons.append("free weights-dir disk unknown in host-ready.json")
            if (hr.get("target") or {}).get("exec") == "local" and gp.is_file():
                try:
                    disk_fb = shutil.disk_usage(gp.parent).free / GIB
                    reasons.append("weights-dir disk taken from the gguf folder (no-fit check only)")
                except OSError as e:
                    reasons.append(f"gguf folder disk unreadable: {e}")

    mf = _rj(task / "scope" / "machine-facts.json") or {}
    facts = mf.get("facts") if isinstance(mf.get("facts"), dict) else {}
    gpu = (facts.get("gpu") or {}).get("value") or {}
    facts_known = (facts.get("gpu") or {}).get("status") == "known"
    declared = _declared_platform(task, platform)
    if declared is None:
        reasons.append("declared platform ambiguous or absent: pass --platform")
    if not facts_known:
        reasons.append("gpu facts unknown in machine-facts.json: export the oneAPI bin dirs to PATH and re-run machine_facts.py")
    total_b = _num(((facts.get("gpu_memory") or {}).get("value") or {}).get("total_memory"))
    if total_b is None:
        total_b = _num(gpu.get("total_memory_bytes"))
    total_gb = round(total_b / GIB, 2) if total_b is not None else None
    pl = (facts.get("pages_limit") or {}).get("value") or {}
    pages, page_size = _num(pl.get("pages")), _num(pl.get("page_size_bytes"))
    page_limit_gb = round(pages * page_size / GIB, 2) if pages is not None and page_size else None
    uma = "UMA" in str(gpu.get("memory_kind") or "")
    if ceiling is not None:
        csrc = ceiling_source or "user"
        cval = ceiling
    else:
        csrc, cval = "needs-measurement", NEEDS
    rec = {"schema": SCHEMA, "gguf": rec_g, "weights_dir_free_gb": disk_w,
           "host": {"ram_gb": ram, "free_disk_gb": {"repo": disk_r, "weights_dir": disk_w}},
           "device": {"platform_id": declared, "gpu_model": gpu.get("model"), "facts_known": facts_known,
                      "memory_total_gb": total_gb,
                      "usable_ceiling_gb": cval, "ceiling_source": csrc, "page_limit_gb": page_limit_gb}}

    kv_gb = None
    if ctx is not None and size is not None:
        try:
            per = probe_model_info(str(gp), ctx).get("kv_bytes_per_token") or {}
            kv = _num(per.get(str(ctx)))
            if kv is None:
                raise ValueError(f"no kv_bytes_per_token for ctx {ctx}")
            kv_gb = kv / GIB
            rec["kv_estimate_gb"] = round(kv_gb, 3)
        except Exception as e:  # noqa: BLE001
            reasons.append(f"kv estimate unavailable: {e}")

    size_gb = size / GIB if size is not None else None
    verdict = "unknown"
    nofit = False
    if size_gb is not None:
        if ram is not None and size_gb > ram:
            reasons.append(f"no-fit: weights {_fmt(size_gb)} GiB exceed host RAM {_fmt(ram)} GiB")
            nofit = True
        disk_nf = disk_w if disk_w is not None else disk_fb
        if disk_nf is not None and size_gb > disk_nf:
            reasons.append(f"no-fit: weights {_fmt(size_gb)} GiB exceed free weights-dir disk {_fmt(disk_nf)} GiB")
            nofit = True
        if page_limit_gb is not None and size_gb > page_limit_gb:
            reasons.append(f"no-fit: weights {_fmt(size_gb)} GiB exceed the TTM page limit {_fmt(page_limit_gb)} GiB")
            nofit = True
    if nofit:
        verdict = "no-fit"
    else:
        missing = []
        if size_gb is None:
            missing.append("gguf size")
        if ram is None:
            missing.append("host RAM")
        if disk_w is None:
            missing.append("free weights-dir disk")
        if cval == NEEDS:
            missing.append("usable ceiling (pass --ceiling-gb with --ceiling-source)")
        if ctx is not None and kv_gb is None:
            missing.append("kv estimate")
        if missing:
            reasons.append("unknown: missing " + ", ".join(missing))
        else:
            need = size_gb + (kv_gb or 0)
            over = []
            if need > ram:
                over.append(f"RAM {_fmt(ram)}")
            if need > disk_w:
                over.append(f"disk {_fmt(disk_w)}")
            if need > cval:
                over.append(f"ceiling {_fmt(cval)}")
            if page_limit_gb is not None and need > page_limit_gb:
                over.append(f"page limit {_fmt(page_limit_gb)}")
            if over:
                verdict = "no-fit"
                reasons.append(f"no-fit: weights+kv {_fmt(need)} GiB exceed " + ", ".join(over) + " GiB")
            else:
                verdict = "fit"
                what = "UMA device: compared against the measured ceiling" if uma else "within RAM, disk and ceiling"
                reasons.append(f"fit: weights+kv {_fmt(need)} GiB {what} ({csrc})")
    rec["verdict"] = verdict
    rec["reasons"] = reasons
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="weights_fit.py", description="Write <task>/weights-fit.json.")
    ap.add_argument("--task", required=True)
    ap.add_argument("--gguf")
    ap.add_argument("--ctx", type=int)
    ap.add_argument("--ceiling-gb", type=float)
    ap.add_argument("--ceiling-source")
    ap.add_argument("--force", action="store_true",
                    help="overwrite a record that holds a numeric ceiling when this run passes none")
    ap.add_argument("--platform", help="declared platform id (default: the single scope.json / platforms-input.json row)")
    a = ap.parse_args(argv)
    if a.ceiling_gb is not None and not a.ceiling_source:
        print("weights_fit: --ceiling-gb needs --ceiling-source", file=sys.stderr)
        return 2
    task = Path(a.task)
    rec = compute(task, a.gguf, a.ctx, a.ceiling_gb, a.ceiling_source, a.platform)
    if rec is None:
        print("weights_fit: no gguf path: pass --gguf PATH or write <task>/intake.json with gguf_path", file=sys.stderr)
        return 2
    out = task / "weights-fit.json"
    old = ((_rj(out) or {}).get("device") or {})
    old_ceiling = old.get("usable_ceiling_gb")
    if (_num(old_ceiling) is not None and a.ceiling_gb is None and not a.force):
        print(f"weights_fit: {out} holds a measured ceiling of {old_ceiling} GiB (source: {old.get('ceiling_source')}); "
              "this run passes none and would reset it to [needs-measurement]. Nothing was written. Fix: pass "
              "--ceiling-gb X --ceiling-source TEXT to record a ceiling, or --force to overwrite.", file=sys.stderr)
        return 3
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    tmp.replace(out)
    print(f"WEIGHTS-FIT verdict={rec['verdict']} -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
