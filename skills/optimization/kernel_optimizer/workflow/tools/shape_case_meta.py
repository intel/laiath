#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Resolve one support case of an Input Contract into a stand-alone contract meta.

    python3 workflow/tools/shape_case_meta.py <contract.json> --list
    python3 workflow/tools/shape_case_meta.py <contract.json> --case <name> [--out <file>]
    python3 workflow/tools/shape_case_meta.py <contract.json> --check

The top-level io_buffers / kernel.axes are the FOCUS case. `support_cases[]` lists the other
shapes the same kernel must serve (input_contract.schema.json, user_discipline.md Rule 14).
A case is resolved by overlaying it on the focus:

  * input_bins: matched by name. A listed input takes the case's shape / path / rank_paths;
    an input the case omits keeps the focus entry (same file, e.g. weights).
  * output_bins: EVERY output must be listed (its reference differs per shape).
  * names, order and dtypes never change; inplace_of / sweep / tolerance come from the focus.
  * case.axes overrides kernel.axes key by key.

The result is a normal contract meta (no support_cases, plus "shape_case": <name> and
"shape_binding_resolved"), so gen_ult_config.py and roofline_calc.py read it unchanged.

Shape keys are the numeric kernel.axes keys and every bin dim as '<name>[<d>]'. DYNAMIC keys are
run-time variables in the slot (ult_axis / ult_in_dim); STATIC keys are also compile-time
constants (ULT_AXIS_<KEY>, ULT_DIM_<NAME>_<d>). Default: keys that differ between the focus and
a case are dynamic; kernel.shape_binding {static: [...], dynamic: [...]} overrides (a varying
static key = one compiled configuration per value). --check validates every case and
prints SHAPE_CASES_CHECK_OK=1|0. Deterministic; no LLM arithmetic.
"""
import argparse
import copy
import json
import os
import re
import sys

OVERRIDABLE = ("shape", "path", "rank_paths", "production_strides")


def load_meta(path):
    with open(path) as f:
        c = json.load(f)
    return c["meta"] if "meta" in c and "io_buffers" not in c else c


def cases_of(meta):
    return meta.get("support_cases") or []


def shape_values(m):
    """{key: value} of one resolved meta: numeric kernel.axes keys and every bin dim as 'name[d]'."""
    v = {}
    for k, x in ((m.get("kernel") or {}).get("axes") or {}).items():
        if isinstance(x, (int, float)) and not isinstance(x, bool):
            v[k] = x
    for kind in ("input_bins", "output_bins"):
        for e in m["io_buffers"][kind]:
            for d, x in enumerate(e["shape"]):
                v[f"{e['name']}[{d}]"] = x
    return v


def shape_binding(meta):
    """Which shape keys are DYNAMIC (run-time variables in the slot) and which STATIC
    (compile-time constants ULT_AXIS_* / ULT_DIM_*_<d> in ult_config.h).

    Default: a key whose value differs between the focus and any support case is dynamic, every
    other key static. kernel.shape_binding overrides: `static` = a varying key that is a build
    configuration instead (one compiled variant per value, e.g. head_dim 128 vs 256), `dynamic`
    = a key that varies in serving although every declared case has the same value."""
    if meta.get("shape_binding_resolved"):
        return meta["shape_binding_resolved"]
    configs = [shape_values(meta)] + [shape_values(resolve(meta, c["name"], _bind=False)) for c in cases_of(meta)]
    keys = sorted(set().union(*configs))
    varying = {k for k in keys if len({cfg.get(k) for cfg in configs}) > 1}
    sb = (meta.get("kernel") or {}).get("shape_binding") or {}
    force_static, force_dyn = set(sb.get("static") or []), set(sb.get("dynamic") or [])
    unknown = sorted((force_static | force_dyn) - set(keys))
    if unknown:
        raise ValueError(f"kernel.shape_binding names unknown shape keys {unknown} "
                         f"(use a kernel.axes key or '<bin name>[<dim>]')")
    both = sorted(force_static & force_dyn)
    if both:
        raise ValueError(f"kernel.shape_binding lists {both} as both static and dynamic")
    dynamic = (varying - force_static) | force_dyn
    return {"dynamic": sorted(dynamic), "static": sorted(set(keys) - dynamic),
            "varying": sorted(varying), "per_config_static": sorted(varying & force_static)}


def resolve(meta, name, _bind=True):
    cases = {c.get("name"): c for c in cases_of(meta)}
    if name not in cases:
        raise ValueError(f"no support case {name!r} (have: {sorted(cases)})")
    case = cases[name]
    out = copy.deepcopy(meta)
    out.pop("support_cases", None)
    out["shape_case"] = name
    cio = case.get("io_buffers") or {}
    for kind, need_all in (("input_bins", False), ("output_bins", True)):
        focus = out["io_buffers"][kind]
        by_name = {e["name"]: e for e in focus}
        given = cio.get(kind) or []
        seen = set()
        for ce in given:
            n = ce.get("name")
            if n not in by_name:
                raise ValueError(f"case {name!r}: {kind} {n!r} is not a focus {kind} name")
            if n in seen:
                raise ValueError(f"case {name!r}: {kind} {n!r} listed twice")
            seen.add(n)
            fe = by_name[n]
            if "dtype" in ce and ce["dtype"] != fe["dtype"]:
                raise ValueError(f"case {name!r}: {kind} {n!r} dtype {ce['dtype']} != focus {fe['dtype']}")
            if "shape" in ce and len(ce["shape"]) != len(fe["shape"]):
                raise ValueError(f"case {name!r}: {kind} {n!r} rank {len(ce['shape'])} != focus {len(fe['shape'])}")
            if "shape" in ce and ce["shape"] != fe["shape"]:
                if "path" not in ce and "rank_paths" not in ce:
                    raise ValueError(f"case {name!r}: {kind} {n!r} changes shape but keeps the focus file")
                if fe.get("rank_paths") and "rank_paths" not in ce:
                    raise ValueError(f"case {name!r}: {kind} {n!r} is sharded (rank_paths) and changes shape: give this case's rank_paths")
            for k in OVERRIDABLE:
                if k in ce:
                    fe[k] = copy.deepcopy(ce[k])
        if need_all:
            missing = [e["name"] for e in focus if e["name"] not in seen]
            if missing:
                raise ValueError(f"case {name!r}: output_bins {missing} missing (every output needs this case's reference)")
    if case.get("axes"):
        known = (meta.get("kernel") or {}).get("axes") or {}
        extra = sorted(set(case["axes"]) - set(known))
        if extra:
            raise ValueError(f"case {name!r}: axes {extra} not in the focus kernel.axes")
        out.setdefault("kernel", {}).setdefault("axes", {}).update(case["axes"])
    if _bind:
        out["shape_binding_resolved"] = shape_binding(meta)
    return out


def check(meta):
    ok = True
    names = [c.get("name") for c in cases_of(meta)]
    if len(set(names)) != len(names):
        print(f"SHAPE_CASE_ERROR duplicate case names {names}")
        ok = False
    for n in names:
        if n == "focus":
            print("SHAPE_CASE_ERROR 'focus' is reserved for the top-level shape")
            ok = False
            continue
        if not n or not re.fullmatch(r"[A-Za-z0-9_.-]+", n):
            print(f"SHAPE_CASE_ERROR bad case name {n!r}")
            ok = False
            continue
        try:
            m = resolve(meta, n)
        except ValueError as e:
            print(f"SHAPE_CASE_ERROR {e}")
            ok = False
            continue
        for kind in ("input_bins", "output_bins"):
            for e in m["io_buffers"][kind]:
                for p in (e.get("rank_paths") or [e["path"]]):
                    if not os.path.isfile(p):
                        print(f"SHAPE_CASE_WARN case={n} {kind} {e['name']} file not on this host: {p}")
        print(f"SHAPE_CASE name={n} inputs={[e['shape'] for e in m['io_buffers']['input_bins']]} "
              f"outputs={[e['shape'] for e in m['io_buffers']['output_bins']]} axes={m.get('kernel', {}).get('axes', {})}")
    if ok:
        try:
            b = shape_binding(meta)
            print(f"SHAPE_BINDING dynamic={b['dynamic']}")
            print(f"SHAPE_BINDING per_config_static={b['per_config_static']}")
        except ValueError as e:
            print(f"SHAPE_CASE_ERROR {e}")
            ok = False
    print(f"SHAPE_CASES={len(names)}")
    print(f"SHAPE_CASES_CHECK_OK={1 if ok else 0}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("contract")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--case")
    g.add_argument("--list", action="store_true")
    g.add_argument("--check", action="store_true")
    ap.add_argument("--out", help="write the resolved meta here (default stdout)")
    a = ap.parse_args()
    meta = load_meta(a.contract)
    if a.list:
        for c in cases_of(meta):
            print(c.get("name"))
        return 0
    if a.check:
        return 0 if check(meta) else 1
    try:
        m = resolve(meta, a.case)
    except ValueError as e:
        print(f"SHAPE_CASE_ERROR {e}", file=sys.stderr)
        return 1
    s = json.dumps(m, indent=2)
    if a.out:
        with open(a.out, "w") as f:
            f.write(s)
    else:
        print(s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
