#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`gpu_target`: per-task GPU target box recorded mid-session (`<task>/gpu-target.json`).

Precedence (highest first): process env `LAIATH_GPU_EXEC` / `LAIATH_GPU_SYNC` > `pr-run-env.json`
(pr-review tasks only) > `<task>/gpu-target.json`. `apply` never overwrites an env value set at
launch, and never reads the record for a pr-review task.

A second box is a named entry in the record's `boxes` map (`set <task> --name <n> --exec ..`); the
`env` block is the box named `primary`. Env `LAIATH_GPU_BOX=<name>` selects one per run and wins over a
launch-time `LAIATH_GPU_EXEC` (explicit per-run choice).

CLI: `gpu_target.py set <task> [--name <n>] --exec "<wrapper>" [--sync "<cmd>"] [--card <selector>]`, `show <task>`, `clear <task>`.
`--card` pins a box entry to one card (an ONEAPI_DEVICE_SELECTOR value such as `level_zero:1`); the run exports it
and the run record names the card, so two cards of one host are two boxes.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shlex
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

FILE = "gpu-target.json"
SCHEMA = "laiath.gpu-target/v1"
KEYS = ("LAIATH_GPU_EXEC", "LAIATH_GPU_SYNC", "LAIATH_GPU_SELECTOR")
SELECTOR = "LAIATH_GPU_SELECTOR"
BOX_ENV = "LAIATH_GPU_BOX"
PRIMARY = "primary"
REPO_ROOT = Path(__file__).resolve().parents[2]


def load(task_dir) -> dict[str, str]:
    try:
        d = json.loads((Path(task_dir) / FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(d, dict) or d.get("schema") != SCHEMA:
        return {}
    env = d.get("env")
    if not isinstance(env, dict):
        return {}
    out = {k: v for k, v in env.items() if k in KEYS and isinstance(v, str) and v.strip()}
    if "LAIATH_GPU_EXEC" not in out:
        return {}
    return out


def recorded(task_dir) -> dict[str, str]:
    """The task's record, or {} for a pr-review task (which never reads it). Never raises."""
    try:
        import pr_run_env

        if pr_run_env.is_pr_review(task_dir):
            return {}
    except Exception:
        pass
    return load(task_dir)


def _read(task_dir) -> dict:
    try:
        d = json.loads((Path(task_dir) / FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return d if isinstance(d, dict) and d.get("schema") == SCHEMA else {}


def boxes(task_dir) -> dict[str, dict[str, str]]:
    """Named boxes: `primary` (the env block) plus the optional `boxes` map. {} for a pr-review task."""
    prim = recorded(task_dir)
    try:
        import pr_run_env

        if pr_run_env.is_pr_review(task_dir):
            return {}
    except Exception:
        pass
    out: dict[str, dict[str, str]] = {}
    if prim:
        out[PRIMARY] = prim
    extra = _read(task_dir).get("boxes")
    if isinstance(extra, dict):
        for name, ent in extra.items():
            if not isinstance(name, str) or not name.strip() or name == PRIMARY or not isinstance(ent, dict):
                continue
            e = {k: v for k, v in ent.items() if k in KEYS and isinstance(v, str) and v.strip()}
            if "LAIATH_GPU_EXEC" in e:
                out[name] = e
    return out


def exec_id(wrapper) -> str:
    """Stable id of an exec wrapper: the `--box <user@host>` token of a remote_test.py call, `local`, else the string."""
    w = (wrapper or "").strip()
    if not w:
        return ""
    if w == "local":
        return "local"
    try:
        toks = shlex.split(w, posix=True)
    except ValueError:
        return w
    for i, t in enumerate(toks):
        if t == "--box" and i + 1 < len(toks):
            return toks[i + 1]
    return w


def selector_ok(s) -> bool:
    return isinstance(s, str) and re.fullmatch(r"[A-Za-z_*]+:[0-9A-Za-z_.,*]+", s) is not None


def card_index(selector):
    m = re.fullmatch(r"level_zero:(\d+)", (selector or "").strip())
    return int(m.group(1)) if m else None


_PIN_VARS = ("ZE_AFFINITY_MASK", "ONEAPI_DEVICE_SELECTOR")


def wrapper_pin(wrapper) -> str:
    """Card pin an exec wrapper sets itself (`... -- env ZE_AFFINITY_MASK=0`): `ZE_AFFINITY_MASK=0`, '' when none.
    HG-007: two wrappers of one host that pin different cards this way are two cards, not one."""
    try:
        toks = shlex.split((wrapper or "").strip(), posix=True)
    except ValueError:
        return ""
    return ",".join(t for t in toks if t.partition("=")[0] in _PIN_VARS and t.partition("=")[2])


def device_pin(exec_wrapper, selector) -> str:
    """Device of a box on its host: the `--card` selector, else the wrapper's own pin (`wrapper_pin`), else ''.
    HG-006: one host with two pinned GPUs is two boxes; `exec_id` alone names only the host."""
    return (selector or "").strip() or wrapper_pin(exec_wrapper)


def box_key(exec_wrapper, selector) -> str:
    """Box identity `<exec id>[#<device pin>]`; equals `exec_id` for a wrapper with no device pin."""
    sel = device_pin(exec_wrapper, selector)
    return exec_id(exec_wrapper) + (("#" + sel) if sel else "")


def record_matches(box: dict, entry: dict) -> bool:
    """Run-record box `{exec, card}` was produced by registry entry `entry` (same host and same device).
    A `--card` entry needs that selector on the record. A wrapper-pinned entry (HG-006) refuses a record pinned to
    another device and accepts a record with no card (written before the wrapper pin was recorded)."""
    if box.get("exec") != exec_id(entry.get("LAIATH_GPU_EXEC")):
        return False
    got = (box.get("card") or {}).get("selector") or ""
    want = (entry.get(SELECTOR) or "").strip()
    if want:
        return got == want
    pin = wrapper_pin(entry.get("LAIATH_GPU_EXEC"))
    return not pin or not got or got == pin


def box_label(box):
    """Display label `<bus:dev.fn>@<ip> (<name>)` (item 3); never a matching key."""
    if not isinstance(box, dict):
        return None
    ex = str(box.get("exec") or "")
    if "@" in ex:
        where = ex.rsplit("@", 1)[1]
    elif ex == "local":
        where = str(box.get("host") or "") or "local"
    else:
        where = ex
    card = box.get("card") if isinstance(box.get("card"), dict) else None
    bdf = (card or {}).get("bdf") or box.get("bdf")
    short = bdf[5:] if isinstance(bdf, str) and re.match(r"^[0-9a-f]{4}:", bdf) else bdf
    out = f"{short}@{where}" if short else where
    if not short and card:
        if card.get("index") is not None:
            out += f"#{card['index']}"
        elif card.get("selector"):
            out += f"#{card['selector']}"
    if box.get("name"):
        out += f" ({box['name']})"
    return out


def box_error(task_dir, environ):
    name = (environ.get(BOX_ENV) or "").strip()
    if not name:
        return None
    known = boxes(task_dir)
    if len(known) > 1:  # RT-33: marker files are keyed by the slug; a case-insensitive filesystem merges these
        import sweep_state

        seen: dict[str, str] = {}
        for n in sorted(known):
            k = sweep_state.box_slug(n).casefold()
            if k in seen:
                return f"BOX-SLUG-COLLISION {seen[k]} {n} slug={k}"
            seen[k] = n
    if name in known:
        return None
    if name == PRIMARY:  # the default box of every task, recorded target or not (plan: unset = primary)
        try:
            import pr_run_env

            if pr_run_env.is_pr_review(task_dir):
                return f"BOX-UNKNOWN {name} known=none"
        except Exception:
            pass
        return None
    return f"BOX-UNKNOWN {name} known={','.join(sorted(known)) or 'none'}"


def apply(task_dir, environ) -> list[str]:
    name = (environ.get(BOX_ENV) or "").strip()
    if name:
        ent = boxes(task_dir).get(name)
        if ent is None:
            return []
        environ["LAIATH_GPU_EXEC"] = ent["LAIATH_GPU_EXEC"]
        if ent.get("LAIATH_GPU_SYNC"):
            environ["LAIATH_GPU_SYNC"] = ent["LAIATH_GPU_SYNC"]
        else:
            environ.pop("LAIATH_GPU_SYNC", None)
        if ent.get(SELECTOR):
            environ[SELECTOR] = ent[SELECTOR]
        else:
            environ.pop(SELECTOR, None)
        return [k for k in KEYS if k in ent or k == "LAIATH_GPU_EXEC"]
    if (environ.get("LAIATH_GPU_EXEC") or "").strip():
        return []
    set_keys: list[str] = []
    for k, v in recorded(task_dir).items():
        if not (environ.get(k) or "").strip():
            environ[k] = v
            set_keys.append(k)
    return set_keys


def remote_env(task_dir) -> dict[str, str]:
    rec = recorded(task_dir)
    if rec.get("LAIATH_GPU_EXEC", "").strip() == "local":
        return {}
    return rec


def _task_path(task: str) -> Path:
    p = Path(task.replace("\\", "/"))
    return p if p.is_absolute() else REPO_ROOT / p


def _rel(task: str) -> str:
    try:
        return _task_path(task).resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except (ValueError, OSError):
        return task.replace("\\", "/")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="gpu_target.py")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("set")
    s.add_argument("task")
    s.add_argument("--exec", dest="exec_wrapper", required=True)
    s.add_argument("--sync", default=None)
    s.add_argument("--name", default=None)
    s.add_argument("--card", default=None)
    sh = sub.add_parser("show")
    sh.add_argument("task")
    cl = sub.add_parser("clear")
    cl.add_argument("task")
    args = ap.parse_args(argv)
    td = _task_path(args.task)
    rel = _rel(args.task)

    if args.cmd == "set":
        if not td.is_dir():
            print(f"gpu_target: task dir not found: {rel}", file=sys.stderr)
            return 2
        if not (args.exec_wrapper or "").strip():
            print("gpu_target: --exec must not be empty", file=sys.stderr)
            return 2
        env = {"LAIATH_GPU_EXEC": args.exec_wrapper}
        if args.sync and args.sync.strip():
            env["LAIATH_GPU_SYNC"] = args.sync
        if args.card is not None:
            if not selector_ok(args.card):
                print(f"gpu_target: --card {args.card}: not an ONEAPI_DEVICE_SELECTOR value", file=sys.stderr)
                return 2
            env[SELECTOR] = args.card
        old = _read(td)
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        if args.name is not None:
            if args.name.strip() == PRIMARY or not args.name.strip():
                print("gpu_target: --name must be a non-empty name other than 'primary' (use set without --name)", file=sys.stderr)
                return 2
            if not load(td):
                print("gpu_target: set the primary box first", file=sys.stderr)
                return 2
            bx = dict(old.get("boxes") or {}) if isinstance(old.get("boxes"), dict) else {}
            bx[args.name] = env
            rec = dict(old)
            rec["boxes"] = bx
            rec["recorded_at"] = now
            tmp = td / (FILE + ".tmp")
            tmp.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp, td / FILE)
            print(f"GPU-TARGET {rel} box={args.name} exec={args.exec_wrapper} sync={env.get('LAIATH_GPU_SYNC', 'none')} card={env.get(SELECTOR, 'none')}")
            return 0
        rec = {
            "schema": SCHEMA,
            "env": env,
            "recorded_at": now,
        }
        if isinstance(old.get("boxes"), dict) and old["boxes"]:
            rec["boxes"] = old["boxes"]
        tmp = td / (FILE + ".tmp")
        tmp.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, td / FILE)
        print(f"GPU-TARGET {rel} exec={args.exec_wrapper} sync={env.get('LAIATH_GPU_SYNC', 'none')} card={env.get(SELECTOR, 'none')}")
        if (os.environ.get("LAIATH_GPU_EXEC") or "").strip():
            print("GPU-TARGET-NOTE env LAIATH_GPU_EXEC is set in this process and wins over the record")
        return 0

    if args.cmd == "show":
        rec = load(td)
        for k in KEYS[:2]:
            print(f"{k}={rec.get(k, '')}")
        if rec.get(SELECTOR):
            print(f"card: {rec[SELECTOR]}")
        if (os.environ.get("LAIATH_GPU_EXEC") or "").strip():
            eff = "env"
        elif rec:
            eff = "record"
        else:
            eff = "none"
        print(f"effective: {eff}")
        for n, ent in boxes(td).items():
            if n != PRIMARY:
                print(f"box {n}: exec={ent.get('LAIATH_GPU_EXEC', '')} sync={ent.get('LAIATH_GPU_SYNC', '')} card={ent.get(SELECTOR, '')}")
        return 0

    (td / FILE).unlink(missing_ok=True)
    print(f"GPU-TARGET {rel} cleared")
    return 0


if __name__ == "__main__":
    sys.exit(main())
