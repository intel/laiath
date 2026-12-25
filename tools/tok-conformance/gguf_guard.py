#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""GGUF guard: enumerate the tokenizer / chat-template axes of a GGUF, diff them against an HF dir.

Usage: gguf_guard.py <gguf> [--hf-dir D] [--json] [--probe-out FILE]
                     [--key K [--registry models.json]]
Axes (plan.md "Axes"): A1 template free variables, A2 special-token table (bos/eos/pad/eot ids,
add flags, control tokens, user-defined/control id table), A3 tokenizer.ggml.pre (must be in the
registry `pre_family` list: fail closed), A6 template sha256 (line endings normalised, nothing else).
Exit 0 = all axes agree (or --hf-dir absent: `template_vs_hf: unchecked`), 1 = a difference or an
unknown pre family, 2 = unreadable GGUF. With --key the row is written to the registry (no abs paths).
Accepted differences (plan.md t63): with --key, registry `models.<key>.accepted_diffs` =
{axis: {gguf, hf, reason}} records known GGUF-vs-HF facts. A record is honoured only when axis name is exact
(no wildcard; never A3.pre), reason is non-empty and gguf/hf equal the current diff values as canonical JSON.
Prints `ACCEPTED <axis>: <reason>`; a record that no longer matches is `STALE-ACCEPT`, a malformed one
`BAD-ACCEPT` (both red). Exit 0 only when nothing red remains. write_row keeps an existing accepted_diffs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO / ".laiath" / "scripts"))
import capability_probe  # noqa: E402

REGISTRY_SCHEMA = "laiath.guard-models/v1"
_JINJA_GLOBALS = {"raise_exception", "strftime_now", "namespace", "range", "dict", "lipsum", "cycler", "joiner"}
CONTROL, USER_DEFINED = 3, 4


def norm_template(t: str) -> str:
    """The only declared normalisation: line endings."""
    return t.replace("\r\n", "\n")


def sha256_text(t: str) -> str:
    return hashlib.sha256(norm_template(t).encode("utf-8")).hexdigest()


def template_vars(src: str) -> list:
    import jinja2
    import jinja2.meta
    from jinja2 import nodes
    # parse only, never rendered: autoescape is on so no template output is ever unescaped
    env = jinja2.Environment(autoescape=True, extensions=["jinja2.ext.loopcontrols", "jinja2.ext.do"])
    ast = env.parse(src)
    # jinja2.meta reports a `{% set x %}` made in one {% if %} branch and read in a nested/sibling branch as
    # undeclared. A template-assigned local is not a caller variable: drop a name whose first {% set %} precedes
    # every read of it (a name read before it is set stays free, so a real input is never hidden).
    first_set: dict = {}
    for a in ast.find_all((nodes.Assign, nodes.AssignBlock)):
        if isinstance(a.target, nodes.Name):
            first_set[a.target.name] = min(first_set.get(a.target.name, a.lineno), a.lineno)
    first_read: dict = {}
    for n in ast.find_all(nodes.Name):
        if n.ctx == "load":
            first_read[n.name] = min(first_read.get(n.name, n.lineno), n.lineno)
    local = {k for k, ln in first_set.items() if k in first_read and first_read[k] >= ln}
    return sorted(set(jinja2.meta.find_undeclared_variables(ast)) - _JINJA_GLOBALS - local)


def _ids(v) -> list:
    if v is None:
        return []
    return sorted(int(x) for x in (v if isinstance(v, list) else [v]))


def gguf_axes(meta: dict) -> dict:
    tokens = meta.get("tokenizer.ggml.tokens") or []
    types = meta.get("tokenizer.ggml.token_type") or []
    tmpl = meta.get("tokenizer.chat_template")
    tmpl = tmpl if isinstance(tmpl, str) else ""
    table = [[i, tokens[i]] for i, ty in enumerate(types) if ty in (CONTROL, USER_DEFINED) and i < len(tokens)]
    eos, eot = _ids(meta.get("tokenizer.ggml.eos_token_id")), _ids(meta.get("tokenizer.ggml.eot_token_id"))
    pad = meta.get("tokenizer.ggml.padding_token_id")
    return {
        "A1.template_vars": template_vars(tmpl) if tmpl else [],
        "A2.bos_id": meta.get("tokenizer.ggml.bos_token_id"),
        "A2.eos_ids": sorted(set(eos) | set(eot)),
        "A2.pad_id": pad,
        "A2.eot_id": eot or None,
        "A2.add_bos": meta.get("tokenizer.ggml.add_bos_token"),
        "A2.add_eos": meta.get("tokenizer.ggml.add_eos_token"),
        "A2.control_tokens": sorted(t for i, t in table if types[i] == CONTROL),
        "A2.added_token_ids": table,
        "A3.pre": meta.get("tokenizer.ggml.pre"),
        "A6.template_sha256": sha256_text(tmpl) if tmpl else None,
    }


# axes compared against HF; A3.pre is checked against the registry; A2.eot_id is enumerated only
ENUMERATE_ONLY = {"A2.eot_id", "A2.eos_like_ids"}


def _jload(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def _tok_str(v):
    return v.get("content") if isinstance(v, dict) else v


def hf_axes(hf_dir: Path) -> dict:
    cfg, tj, gen = (_jload(hf_dir / n) for n in ("tokenizer_config.json", "tokenizer.json", "generation_config.json"))
    tmpl = None
    if (hf_dir / "chat_template.jinja").is_file():
        tmpl = (hf_dir / "chat_template.jinja").read_text(encoding="utf-8")
    elif isinstance(cfg.get("chat_template"), str):
        tmpl = cfg["chat_template"]
    added = tj.get("added_tokens") or []
    vocab = dict((tj.get("model") or {}).get("vocab") or {})
    for a in added:
        vocab[a["content"]] = a["id"]

    def tid(name):
        s = _tok_str(cfg.get(name))
        return vocab.get(s) if s is not None else None

    eos = _ids(gen["eos_token_id"]) if "eos_token_id" in gen else (_ids(tid("eos_token")) if tid("eos_token") is not None else None)
    return {
        "A1.template_vars": template_vars(tmpl) if tmpl else None,
        "A2.bos_id": tid("bos_token"),
        "A2.eos_ids": eos,
        "A2.pad_id": tid("pad_token"),
        "A2.add_bos": cfg.get("add_bos_token"),
        "A2.add_eos": cfg.get("add_eos_token"),
        "A2.control_tokens": sorted(a["content"] for a in added if a.get("special")) if added else None,
        "A2.added_token_ids": [[a["id"], a["content"]] for a in added] if added else None,
        "A6.template_sha256": sha256_text(tmpl) if tmpl else None,
        "_template": tmpl,
        "_tokens": list(vocab),
    }


def applicability(tmpl: str, tokens) -> dict:
    toks = set(tokens or [])
    tool = "tool_call" in tmpl or "<tool_call>" in toks
    think = ("<think>" in toks and "</think>" in toks) or "<think>" in tmpl
    return {
        "tools": {"applicable": tool, "reason": None if tool else "template has no tool_call and the vocabulary has no <tool_call> token"},
        "thinking": {"applicable": think, "default": "template" if think else None,
                     "reason": None if think else "no <think>/</think> in the vocabulary and no <think> in the template"},
    }


def diff_axes(axes: dict, hf: dict | None) -> list:
    out = []
    if hf is None:
        return out
    for k, hv in hf.items():
        if k.startswith("_") or hv is None or k in ENUMERATE_ONLY:
            continue
        gv = axes.get(k)
        if k == "A2.added_token_ids":
            have = {(i, t) for i, t in gv}
            bad = [[i, t] for i, t in hv if (i, t) not in have]
            if bad:
                out.append((k, f"hf entries missing in gguf: {bad}", hv))
        elif gv != hv:
            out.append((k, gv, hv))
    gt = applicability(axes.get("_template", ""), axes.get("_tokens"))
    ht = applicability(hf.get("_template") or "", hf.get("_tokens"))
    for f in ("tools", "thinking"):
        if gt[f]["applicable"] != ht[f]["applicable"]:
            out.append((f"{f}.applicable", gt[f]["applicable"], ht[f]["applicable"]))
    return out


def load_registry(path: Path) -> dict:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"schema": REGISTRY_SCHEMA, "pre_family": [], "models": {}}


def probe_strings(axes: dict, tokens: list) -> list:
    """Probe strings generated from A2 (control tokens alone / in pairs / in text) and A3 families."""
    ctl = list(axes["A2.control_tokens"])[:16]
    out = list(ctl)
    out += [a + b for a in ctl[:6] for b in ctl[:6]]
    out += [f"hello {c} world" for c in ctl]
    out += ["1", "12", "123", "1234567890123", "don't I'm we'll they've", "你好，世界。日本語のテキスト",
            "a  b   c    d\t\te\n\n\nf", " leading and trailing ", "emoji \U0001F600\U0001F680 end",
            "byte fallback \u0000\u0001 ÿ ퟿ end", "x" * 64]
    return out


def build_row(axes: dict, hf_info: dict | None, gguf_sha: str, arch, tmpl: str) -> dict:
    ap = applicability(tmpl, axes.get("_tokens"))
    return {
        "arch": arch,
        "gguf_sha256": gguf_sha,
        "hf_revision": None,
        "template_jinja": None,
        "template_sha256": axes["A6.template_sha256"],
        "render_goldens": None,
        "tokenizer_fixtures": None,
        "special": {"bos": axes["A2.bos_id"], "eos": axes["A2.eos_ids"], "pad": axes["A2.pad_id"],
                    "stop_ids": axes["A2.eos_ids"], "add_bos": axes["A2.add_bos"], "add_eos": axes["A2.add_eos"]},
        "pre": axes["A3.pre"],
        "thinking": ap["thinking"],
        "tools": {**ap["tools"], "fixtures": None},
    }


_ABS = re.compile(r"^([A-Za-z]:|/|\\)")


def assert_no_abs(obj, where="row"):
    if isinstance(obj, str):
        if _ABS.match(obj):
            raise ValueError(f"absolute path in registry {where}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            assert_no_abs(v, f"{where}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            assert_no_abs(v, f"{where}[{i}]")


def write_row(registry: Path, key: str, row: dict) -> None:
    reg = load_registry(registry)
    old = reg.setdefault("models", {}).get(key, {})
    if "pre_absent_ok" not in row and old.get("pre_absent_ok"):
        row["pre_absent_ok"] = old["pre_absent_ok"]
    for k in ("gguf_file", "template_jinja", "render_goldens", "tokenizer_fixtures", "hf_revision"):
        if row.get(k) is None and old.get(k) is not None:
            row[k] = old[k]
    if "accepted_diffs" not in row and old.get("accepted_diffs"):
        row["accepted_diffs"] = old["accepted_diffs"]
    if row["tools"].get("fixtures") is None and (old.get("tools") or {}).get("fixtures"):
        row["tools"]["fixtures"] = old["tools"]["fixtures"]
    assert_no_abs(row)
    reg["models"][key] = row
    registry.write_text(json.dumps(reg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _canon(v) -> str:
    return json.dumps(v, sort_keys=True, ensure_ascii=False)


def apply_accepted(diffs: list, accepted: dict | None, known_axes) -> tuple:
    """Pure. diffs: [(axis, gguf, hf)]; accepted: {axis: {gguf, hf, reason}}.
    Returns (red, accepted_lines): red = [(kind, axis, gguf, hf_or_msg)] with kind DIFF (a difference still
    unexplained), STALE-ACCEPT or BAD-ACCEPT (msg in the last slot); accepted_lines = [(axis, reason)].
    Exact axis names only (no wildcard), A3.pre never acceptable, values compared as canonical JSON."""
    accepted = accepted or {}
    by_axis = {a: (g, h) for a, g, h in diffs}
    red, ok, handled = [], [], set()
    for axis, rec in accepted.items():
        if axis == "A3.pre":
            red.append(("BAD-ACCEPT", axis, None, "A3.pre is gated by the registry pre_family list, not acceptable"))
        elif axis not in known_axes:
            red.append(("BAD-ACCEPT", axis, None, "not an axis the guard reports"))
        elif not (isinstance(rec, dict) and "gguf" in rec and "hf" in rec
                  and isinstance(rec.get("reason"), str) and rec["reason"].strip()):
            red.append(("BAD-ACCEPT", axis, None, "record needs gguf, hf and a non-empty reason"))
        elif axis not in by_axis:
            red.append(("STALE-ACCEPT", axis, None, "no difference"))
        elif (_canon(rec["gguf"]), _canon(rec["hf"])) != (_canon(by_axis[axis][0]), _canon(by_axis[axis][1])):
            red.append(("STALE-ACCEPT", axis, None, f"record gguf={_canon(rec['gguf'])} hf={_canon(rec['hf'])}"))
        else:
            ok.append((axis, rec["reason"].strip()))
            handled.add(axis)
    red = [("DIFF", a, g, h) for a, g, h in diffs if a not in handled] + red
    return red, ok


def analyse(gguf: Path, hf_dir: Path | None, registry: Path, key: str | None = None):
    """Returns (report dict, exit code, meta, axes). key: read models.<key>.accepted_diffs (only then)."""
    meta, _ = capability_probe.read_gguf_info(gguf)
    axes = gguf_axes(meta)
    tmpl = meta.get("tokenizer.chat_template") if isinstance(meta.get("tokenizer.chat_template"), str) else ""
    axes["_template"], axes["_tokens"] = tmpl, meta.get("tokenizer.ggml.tokens") or []
    hf = hf_axes(hf_dir) if hf_dir else None
    diffs = diff_axes(axes, hf)
    reg = load_registry(registry)
    families = reg.get("pre_family", [])
    # S4 (enumerate only, never red): ids of vocab tokens whose text the registry lists as eos-like
    texts = set(reg.get("eos_like_texts") or [])
    axes["A2.eos_like_ids"] = [[i, t] for i, t in enumerate(axes["_tokens"]) if t in texts]
    row_reg = ((reg.get("models") or {}).get(key) or {}) if key else {}
    absent_reason = row_reg.get("pre_absent_ok")
    absent_ok = (axes["A3.pre"] is None and bool(key) and isinstance(absent_reason, str) and bool(absent_reason.strip()))
    if absent_ok:
        axes["_pre_absent_note"] = absent_reason.strip()
    elif axes["A3.pre"] not in families:
        diffs.append(("A3.pre", axes["A3.pre"], f"not in registry pre_family {families}"))
    accepted = row_reg.get("accepted_diffs") if key else None
    # A2.stop_set is owned and exact-matched by gguf_guard.rs check_stop_set (engine stop sets), not an axis here
    accepted = {a: r for a, r in accepted.items() if a != "A2.stop_set"} if isinstance(accepted, dict) else accepted
    known = set(axes) - {k for k in axes if k.startswith("_")} | {"tools.applicable", "thinking.applicable"}
    red, ok = apply_accepted(diffs, accepted, known)
    public = {k: v for k, v in axes.items() if not k.startswith("_")}
    status = "unchecked" if hf is None else ("DIFF" if red else ("accepted" if (ok or absent_ok) else "ok"))
    report = {"axes": public, "axes_count": len(public),
              "template_vs_hf": status,
              "applicability": applicability(tmpl, axes["_tokens"]),
              "diffs": [{"axis": a, "gguf": g, "hf": h} for k, a, g, h in red if k == "DIFF"],
              "accept_problems": [{"kind": k, "axis": a, "msg": h} for k, a, g, h in red if k != "DIFF"],
              "accepted": [{"axis": a, "reason": r} for a, r in ok]
              + ([{"axis": "A3.pre-absent", "reason": axes["_pre_absent_note"]}] if absent_ok else [])}
    return report, (1 if red else 0), meta, axes


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("gguf")
    ap.add_argument("--hf-dir")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--probe-out")
    ap.add_argument("--key")
    ap.add_argument("--registry", default=str(HERE / "models.json"))
    a = ap.parse_args(argv)
    try:
        report, rc, meta, axes = analyse(Path(a.gguf), Path(a.hf_dir) if a.hf_dir else None, Path(a.registry), a.key)
    except (ValueError, OSError, KeyError) as e:
        print(f"gguf_guard: unreadable GGUF: {e}", file=sys.stderr)
        return 2
    if a.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(f"AXES count={report['axes_count']}")
        for k, v in report["axes"].items():
            tag = "enumerated" if k in ENUMERATE_ONLY else ("registry" if k == "A3.pre" else "compared")
            print(f"  {k} [{tag}] = {json.dumps(v, ensure_ascii=False)[:200]}")
        print(f"template_vs_hf: {report['template_vs_hf']}")
        for f in ("tools", "thinking"):
            print(f"  {f}.applicable = {report['applicability'][f]['applicable']}")
        for d in report["diffs"]:
            print(f"DIFF {d['axis']}: gguf={d['gguf']} hf={d['hf']}")
        for d in report["accept_problems"]:
            print(f"{d['kind']} {d['axis']}: {d['msg']}")
        for d in report["accepted"]:
            print(f"ACCEPTED {d['axis']}: {d['reason']}")
    if a.probe_out:
        Path(a.probe_out).write_text(json.dumps(probe_strings(axes, axes["_tokens"]), ensure_ascii=False), encoding="utf-8")
    if a.key and rc == 0:  # a failing guard never writes a registry row
        h = hashlib.sha256()
        with open(a.gguf, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        row = build_row(axes, None, h.hexdigest(), meta.get("general.architecture"), axes["_template"])
        write_row(Path(a.registry), a.key, row)
    return rc


if __name__ == "__main__":
    sys.exit(main())
