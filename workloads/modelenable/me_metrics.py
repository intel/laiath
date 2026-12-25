#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tier 2b metrics (numpy only): C-LOGITS reader, full-vocabulary KL, percentiles, Wilson bound, dp stats, the
per-layer last-token cosine/NMSE diagnostic and the thresholds loader. No verdict is computed here."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

THRESHOLDS = Path(__file__).resolve().parent / "thresholds.json"


def load_thresholds(path=THRESHOLDS):
    """{key: {key, value, source}} from thresholds.json; a row without a value or a source is an error."""
    rows = {}
    for r in json.loads(Path(path).read_text(encoding="utf-8")):
        if r.get("value") is None or not str(r.get("source", "")).strip():
            raise ValueError(f"threshold row {r.get('key')!r} has no value or no source")
        rows[r["key"]] = r
    return rows


def report_row(row):
    """C-REPORT `thresholds` entry; a PROXY row is flagged."""
    return {"name": row["key"], "value": row["value"], "source": row["source"],
            "proxy": row["source"].startswith("PROXY:")}


def read_jsonl(path):
    """Records of a JSON-lines file the server may still be appending to, in write order ([] when absent; blank lines
    skipped). A last line with no newline that does not parse is a record still being written and is left out (the
    engine writes a LAIATH_DUMP_PROMPT_IDS line in several writes, state.rs dump_prompt_ids_dbg; V07c 20261219T042059Z);
    a bad line anywhere else still raises. Every reader of a server-appended .jsonl file goes through here."""
    p = Path(path)
    if not p.exists():
        return []
    *done, tail = p.read_bytes().split(b"\n")  # tail is b"" when the file ends with a newline
    rows = [json.loads(l) for l in done if l.strip()]
    if tail.strip():
        try:
            rows.append(json.loads(tail))
        except ValueError:  # JSONDecodeError or a multi-byte character cut in half
            pass
    return rows


def read_logits(dir_):
    """[(index line, row)] of a C-LOGITS dir in write order; row is a read-only float32 view of `logits.bin`,
    or None for a line with `row` null (ids mode)."""
    d = Path(dir_)
    lines = read_jsonl(d / "logits.jsonl")
    n_vocab = next((l["n_vocab"] for l in lines if l.get("row") is not None), None)
    mat = None
    if n_vocab:
        # The server may still append (C-BGLOAD fillers decode while this runs): map whole rows only. The engine writes a
        # row's bytes before its index line (logits_dump.rs write_row) and the index is read first, so every indexed row
        # is complete; a trailing row in flight is unindexed (V07c 20261219T031630Z: size not a multiple of n_vocab).
        n_rows = (d / "logits.bin").stat().st_size // (4 * n_vocab)
        mat = np.memmap(d / "logits.bin", dtype="<f4", mode="r", shape=(n_rows, n_vocab))
    return [(l, None if l.get("row") is None else mat[l["row"]]) for l in lines]


def log_softmax(x):
    """Stable log-softmax over the last axis in float64."""
    x = np.asarray(x, dtype=np.float64)
    m = x.max(axis=-1, keepdims=True)
    z = x - m
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def kl(p_logits, q_logits):
    """KL(P || Q) over the full vocabulary from the logits of P and Q (per row for a 2-D input)."""
    lp, lq = log_softmax(p_logits), log_softmax(q_logits)
    return (np.exp(lp) * (lp - lq)).sum(axis=-1)


def p99(x):
    return float(np.percentile(np.asarray(x, dtype=np.float64), 99))


def wilson_lo95(k, n):
    """Lower end of the 95% Wilson score interval for k successes in n trials."""
    if n == 0:
        return 0.0
    z, ph = 1.959963984540054, k / n
    return float((ph + z * z / (2 * n) - z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n))) / (1 + z * z / n))


def dp_stats(ref, cand):
    """Stats of dp = cand prob - ref prob of the ref top-1 token, over paired logits rows."""
    dp = []
    for r, c in zip(ref, cand):
        t = int(np.argmax(r))
        dp.append(math.exp(log_softmax(c)[t]) - math.exp(log_softmax(r)[t]))
    dp = np.asarray(dp)
    out = {"mean_dp": float(dp.mean()), "rms_dp": float(np.sqrt((dp ** 2).mean()))}
    out.update({f"p{q}": float(np.percentile(dp, q)) for q in (1, 5, 50, 95, 99)})
    return out


def nmse(a, b):
    """sum((a - b)^2) / sum(a^2) with a the reference."""
    a, b = np.asarray(a, dtype=np.float64).reshape(-1), np.asarray(b, dtype=np.float64).reshape(-1)
    num, den = float(((a - b) ** 2).sum()), float((a ** 2).sum())
    return num / den if den else (0.0 if num == 0 else float("inf"))


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = a.reshape(-1).astype(np.float64)
    b = b.reshape(-1).astype(np.float64)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def layer_diag(hf_dir, eng_dir, layer_kinds):
    """Per-layer last-token comparison of two `layer_<i>.f32` dumps (LE f32, n_embd values each). Diagnostic only:
    `staircase` [{layer, kind, cosine, nmse}], the same rows grouped by kind in `by_kind`, `warnings`, and
    `first_jump_layer` = the first layer whose NMSE is more than 4x that of the previous layer of the same kind."""
    hf_dir, eng_dir = Path(hf_dir), Path(eng_dir)
    n_hf, n_eng = len(list(hf_dir.glob("layer_*.f32"))), len(list(eng_dir.glob("layer_*.f32")))
    n_layers = min(n_hf, n_eng)
    result = {"staircase": [], "by_kind": {}, "warnings": [], "first_jump_layer": None}
    if n_layers == 0:
        result["warnings"].append("no per-layer dump files found on one or both sides")
        return result
    if n_hf != n_eng:
        result["warnings"].append(f"layer-count mismatch: hf={n_hf} engine={n_eng} -- comparing only the first {n_layers}")
    prev = {}
    for il in range(n_layers):
        kind = layer_kinds[il] if il < len(layer_kinds) else "?"
        hf = np.fromfile(hf_dir / f"layer_{il}.f32", dtype="<f4")
        eng = np.fromfile(eng_dir / f"layer_{il}.f32", dtype="<f4")
        if hf.shape != eng.shape:
            result["warnings"].append(f"layer {il}: shape mismatch hf={hf.shape} engine={eng.shape}")
            row = {"layer": il, "kind": kind, "cosine": None, "nmse": None}
        else:
            row = {"layer": il, "kind": kind, "cosine": cosine_similarity(hf, eng), "nmse": nmse(hf, eng)}
            before = prev.get(kind)
            if result["first_jump_layer"] is None and before and row["nmse"] > 4 * before:
                result["first_jump_layer"] = il
            prev[kind] = row["nmse"]
        result["staircase"].append(row)
        result["by_kind"].setdefault(kind, []).append(row)
    return result
