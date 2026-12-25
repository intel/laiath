#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Resolve a quality-test case (catalog id) or a profile name to a local command.

Reads only this repo: workloads/tests_catalog.csv, workloads/ci-profiles/*.json
(through resolve_ci_profile.resolve_profile) and tools/server/lib_laiath_server.sh.

Usage:
    python workloads/ci-profiles/resolve_run_case.py <catalog-id | profile-name>
        [--model-dir DIR] [--profile NAME] [--port N] [--workspace DIR]
        [--junit PATH] [--json]

<target> is an exact `id` of tests_catalog.csv, or a profile name: then every
catalog row whose `quant` column equals that name is selected. A row with an
empty `quant` names no profile; pass --profile to pair one.

Prints (a) the selected catalog rows and the pytest node ids, (b) the server
args from the profile, (c) the local commands: server start, pytest, stop.
Rows of tier `unit` (aggregate cargo crates) print a `cargo test -p` command
and no server section. Exit 1 on an unknown target.
"""
import argparse
import csv
import json
import os
import shlex
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CATALOG = REPO / "workloads" / "tests_catalog.csv"
sys.path.insert(0, str(HERE))
from resolve_ci_profile import resolve_profile  # noqa: E402

# Process env of the server on Linux, as tools/server/lib_laiath_server.sh sets it.
SERVER_ENV = {
    "RUST_LOG": "info",
    "LAIATH_LOG_FORMAT": "text",
    "ONEAPI_DEVICE_SELECTOR": "level_zero:gpu",
}


def load_catalog():
    with open(CATALOG, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def select_rows(rows, target):
    exact = [r for r in rows if r["id"] == target]
    if exact:
        return exact, ""
    by_profile = [r for r in rows if r["quant"] == target]
    return by_profile, (target if by_profile else "")


def node_id(row):
    parts = [row["file"]]
    if row["class"]:
        parts.append(row["class"])
    parts.append(row["test_name"])
    return "::".join(parts)


def build(target, model_dir, profile_name, port, workspace, junit):
    rows = load_catalog()
    sel, implied = select_rows(rows, target)
    if not sel:
        profs = sorted(p.stem for p in HERE.glob("*.json"))
        if target in profs:
            sel, implied = [], target
        else:
            return None
    profile_name = profile_name or implied or (sel[0]["quant"] if sel else "")
    out = {"target": target, "rows": [r["id"] for r in sel], "profile": profile_name}
    unit = [r for r in sel if r["tier"] == "unit"]
    e2e = [r for r in sel if r["tier"] != "unit"]
    cmds = []
    for r in unit:
        cmds.append("cd laiath && cargo test -p %s" % Path(r["file"]).name)
    if e2e:
        out["nodes"] = [node_id(r) for r in e2e]
    if profile_name:
        res = resolve_profile(profile_name, model_dir)
        out["server"] = {
            "gguf": res["GGUF_FILE"], "server_args": res["SERVER_ARGS"],
            "model_id": res["MODEL_ID"], "clear_kv_cache": res["CLEAR_KV_CACHE"],
            "per_wl_restart": res["PER_WL_RESTART"], "env": SERVER_ENV,
        }
        env = " ".join("%s=%s" % kv for kv in SERVER_ENV.items())
        cmds.insert(0, (
            "%s %s/laiath/target/release/laiath-api --gguf %s %s"
            " $( \"%s/laiath/target/release/laiath-api\" --help 2>/dev/null"
            " | grep -q -- --enable-admin && echo --enable-admin )"
            " --host 127.0.0.1 --port %d"
            " &   # then wait for GET /ready -> {\"ready\":true}"
            % (env, workspace, shlex.quote(res["GGUF_FILE"]), res["SERVER_ARGS"], workspace, port)))
    if e2e:
        env = "LAIATH_API=http://127.0.0.1:%d/v1 LAIATH_WL_REPORT_DIR=%s" % (
            port, shlex.quote(str(Path(junit).parent).replace("\\", "/")))
        if profile_name:
            env += " LAIATH_MODEL=%s" % shlex.quote(res["MODEL_ID"] or "auto")
        cmds.append("%s python -m pytest %s -q --junitxml=%s" % (
            env, " ".join(shlex.quote(n) for n in out["nodes"]), junit))
    if profile_name and e2e:
        cmds.append("# stop: source tools/server/lib_laiath_server.sh && laiath_stop")
    out["commands"] = cmds
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("target", help="catalog id or profile name")
    ap.add_argument("--model-dir", default=os.environ.get("LAIATH_MODEL_DIR", "<model-dir>"))
    ap.add_argument("--profile", default="", help="profile to pair when the row names none")
    ap.add_argument("--port", type=int, default=int(os.environ.get("LAIATH_PORT", "18090")))
    ap.add_argument("--workspace", default=".")
    ap.add_argument("--junit", default=".laiath/tmp/run/quality-reports/junit.xml")
    ap.add_argument("--json", action="store_true", help="print one JSON object")
    a = ap.parse_args()
    res = build(a.target, a.model_dir, a.profile, a.port, a.workspace, a.junit)
    if res is None:
        print("ERROR: '%s' is neither a catalog id nor a profile name with catalog rows" % a.target,
              file=sys.stderr)
        return 1
    if a.json:
        print(json.dumps(res, indent=2))
        return 0
    print("# rows (%d): %s" % (len(res["rows"]), ", ".join(res["rows"]) or "(none)"))
    print("# profile: %s" % (res["profile"] or "(none: row names no profile; pass --profile)"))
    if "server" in res:
        print("# server_args: %s" % res["server"]["server_args"])
        print("# gguf: %s" % res["server"]["gguf"])
    for c in res["commands"]:
        print(c)
    return 0


if __name__ == "__main__":
    sys.exit(main())
