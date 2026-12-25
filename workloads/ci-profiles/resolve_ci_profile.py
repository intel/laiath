#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Resolve a CI profile name to server launch parameters.

Usage:
    python resolve_ci_profile.py <profile_name> --model-dir <path> [--field <field>]

Examples:
    python resolve_ci_profile.py Q4_K_M-RADIX --model-dir <model-dir>
    python resolve_ci_profile.py Q4_K_M-MTP --model-dir <model-dir> --field server_args
    python resolve_ci_profile.py Q4_K_M --model-dir <model-dir> --field clear_kv_cache

Outputs (default, no --field): all resolved fields as KEY=VALUE lines suitable
for `for /f` parsing in batch scripts. Concrete values come entirely from the
profile JSON — there are no defaults inside this resolver. Schema:
    SERVER_ARGS=<server_args>
    CLEAR_KV_CACHE=<true|false>
    PER_WL_RESTART=<true|false>
    MODEL_NAME=<model_dir>           (subdirectory under --model-dir)
    GGUF_FILE=<full path to gguf>
    MTP_GGUF=<full path or empty>
    MMPROJ=<full path or empty>
    MODEL_ID=<model_id>
    REPORT_MODEL=<report_model>
    REPORT_GROUP=<report_group>

With --field: outputs only that field's value (no key prefix).
"""
import argparse
import json
import os
import sys
from pathlib import Path

PROFILES_DIR = Path(__file__).resolve().parent


def resolve_profile(profile_name: str, model_dir: str, offload_dir: str = "") -> dict:
    profile_path = PROFILES_DIR / f"{profile_name}.json"
    if not profile_path.exists():
        available = [p.stem for p in PROFILES_DIR.glob("*.json")]
        print(f"ERROR: profile '{profile_name}' not found at {profile_path}", file=sys.stderr)
        print(f"Available profiles: {', '.join(sorted(available))}", file=sys.stderr)
        sys.exit(1)

    # Force UTF-8: profile `_comment` fields contain non-ASCII glyphs (em-dash,
    # ↔, …). Without an explicit encoding, `open()` uses the platform default,
    # which on a CI service account whose locale resolves to ASCII/cp1252 raises
    # UnicodeDecodeError and makes the profile "fail to resolve" (regressed the
    # a3275cd3 cp1252 fix). UTF-8 is the on-disk encoding, so pin it.
    with open(profile_path, encoding="utf-8") as f:
        profile = json.load(f)

    # `model_dir` is mandatory — names the per-model subdirectory under
    # the caller's --model-dir root where this profile's gguf lives.
    # Hardcoded defaults were removed 2026-05-18 (#370): a hidden default
    # silently coupled the resolver to one specific model family, and
    # masked profile/repo drift when the family changed.
    model_name = profile.get("model_dir")
    if not model_name:
        print(
            f"ERROR: profile '{profile_name}' is missing required field "
            "'model_dir' (gguf parent subdirectory under --model-dir).",
            file=sys.stderr,
        )
        sys.exit(1)
    model_base = Path(model_dir) / model_name

    # `report_model`/`report_group` are mandatory — they route this profile's
    # generated report artifacts into ci-reports/<category>/<os>/<report_model>/
    # <report_group>/. No default value / no catch-all: a profile missing
    # either field must hard-fail resolution rather than silently landing in
    # a misc bucket.
    report_model = profile.get("report_model")
    if not report_model:
        print(
            f"ERROR: profile '{profile_name}' is missing required field "
            "'report_model' (report artifact routing directory).",
            file=sys.stderr,
        )
        sys.exit(1)

    report_group = profile.get("report_group")
    if not report_group:
        print(
            f"ERROR: profile '{profile_name}' is missing required field "
            "'report_group' (report artifact routing subdirectory).",
            file=sys.stderr,
        )
        sys.exit(1)

    gguf_file = str(model_base / profile["gguf"]) if profile.get("gguf") else ""

    mtp_gguf = ""
    if profile.get("mtp_gguf"):
        mtp_gguf = str(model_base / profile["mtp_gguf"])

    mmproj = ""
    if profile.get("mmproj"):
        mmproj = str(model_base / profile["mmproj"])

    server_args = profile.get("server_args", "")
    if "{mtp_gguf}" in server_args and mtp_gguf:
        server_args = server_args.replace("{mtp_gguf}", f'"{mtp_gguf}"')
    if "{mmproj}" in server_args and mmproj:
        server_args = server_args.replace("{mmproj}", f'"{mmproj}"')
    # {offload_dir}: NVMe offload spill directory for the offload profile. The
    # caller passes a per-run temp dir (--offload-dir or LAIATH_CI_OFFLOAD_DIR);
    # default to a CWD-relative path so a resolve without it still produces a
    # runnable arg (the runner is expected to wipe + create it per run).
    if "{offload_dir}" in server_args:
        od = offload_dir or os.environ.get("LAIATH_CI_OFFLOAD_DIR", "") \
            or str(Path.cwd() / "ci-offload-tmp")
        server_args = server_args.replace("{offload_dir}", f'"{od}"')

    # Preserve pre-thinking-default-flip baselines. laiath's server default is
    # thinking-ON for Qwen3 (model-template / OVMS/vLLM/SGLang parity), but the
    # CI perf/e2e/WL suites captured (and gate against) the no-thinking path, so
    # pin the server to no-thinking unless a profile already sets it explicitly.
    if "--default-thinking" not in server_args:
        server_args = (server_args + " --default-thinking off").strip()

    return {
        "SERVER_ARGS": server_args,
        "CLEAR_KV_CACHE": str(profile.get("clear_kv_cache", False)).lower(),
        "PER_WL_RESTART": str(profile.get("per_wl_restart", False)).lower(),
        "MODEL_NAME": model_name,
        "GGUF_FILE": gguf_file,
        "MTP_GGUF": mtp_gguf,
        "MMPROJ": mmproj,
        "MODEL_ID": profile.get("model_id", ""),
        "REPORT_MODEL": report_model,
        "REPORT_GROUP": report_group,
    }


def main():
    parser = argparse.ArgumentParser(description="Resolve CI profile to server params")
    parser.add_argument("profile", help="Profile name (stem of JSON file in workloads/ci-profiles/)")
    parser.add_argument("--model-dir", required=True, help="Path to model directory")
    parser.add_argument("--field", help="Output only this field's value (no KEY= prefix)")
    parser.add_argument("--offload-dir", default="",
                        help="NVMe offload spill dir for the offload profile's "
                             "{offload_dir} placeholder (else LAIATH_CI_OFFLOAD_DIR "
                             "or a CWD-relative default).")
    args = parser.parse_args()

    resolved = resolve_profile(args.profile, args.model_dir, args.offload_dir)

    if args.field:
        key = args.field.upper()
        if key not in resolved:
            print(f"ERROR: unknown field '{args.field}'. Available: {', '.join(resolved.keys())}", file=sys.stderr)
            sys.exit(1)
        print(resolved[key])
    else:
        for k, v in resolved.items():
            print(f"{k}={v}")


if __name__ == "__main__":
    main()
