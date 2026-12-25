#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Pure helpers for multi-box kult sharding: cost parse, LPT assign, shard merge, box-list check.

No I/O, no subprocess, no thread. Standard library plus gpu_target.exec_id only.
"""
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_target  # noqa: E402
import sweep_state  # noqa: E402

SHARD_PREFIX = "shard-"  # merged reasons starting with it carry no box prefix

_RUNNING = re.compile(r"^\s*Running tests/(\S+?)\.rs \(")
_RESULT = re.compile(r"^test result: .*finished in ([0-9]+(?:\.[0-9]+)?)s")
_RANKED = ("fail", "infra-interrupted", "not-run")


def parse_costs(text: str) -> dict:
    """Seconds per test stem from a cargo log; a stem seen twice is summed."""
    costs: dict = {}
    cur = None
    for line in text.splitlines():
        m = _RUNNING.match(line)
        if m:
            cur = m.group(1)
            continue
        m = _RESULT.match(line.strip())
        if m and cur is not None:
            costs[cur] = costs.get(cur, 0.0) + float(m.group(1))
            cur = None
    return costs


def assign(stems: list, costs: dict, boxes: list) -> list:
    """LPT split of stems over boxes; one dict per box in box order."""
    known = [costs[s] for s in stems if s in costs]
    default = statistics.median(known) if known else 1.0
    cost = {s: costs.get(s, default) for s in stems}
    sums = [0.0] * len(boxes)
    got = [[] for _ in boxes]
    for s in sorted(stems, key=lambda s: (-cost[s], s)):
        i = min(range(len(boxes)), key=lambda k: (sums[k], k))
        sums[i] += cost[s]
        got[i].append(s)
    return [{"box": b, "stems": sorted(got[i]), "est_s": int(round(sums[i]))} for i, b in enumerate(boxes)]


def _rank_of(result) -> str:
    return result if result in _RANKED else "not-run"


def merge(shards: list, probed: list, wall_s: int, log: str) -> tuple:
    """Merge shard stage results into one `_result`-shaped dict plus shards; returns (stage, gpu)."""
    ranks = [_rank_of(sh["stage"].get("result")) if sh["stage"].get("result") != "pass" else "pass" for sh in shards]
    override = None
    if "fail" in ranks:
        result = "fail"
    elif "infra-interrupted" in ranks:
        result = "infra-interrupted"
    elif "not-run" in ranks:
        result = "not-run"
    else:
        union = [s for sh in shards for s in sh["stems"]]
        missing = set(probed) - set(union)
        dup = len(union) - len(set(union))
        if sorted(union) == sorted(probed) and dup == 0:
            result = "pass"
        else:
            result = "not-run"
            override = "shard-coverage:%d missing" % (len(missing) + dup)
    reason = ""
    if result != "pass":
        if override is not None:
            reason = override
        else:
            for sh, rk in zip(shards, ranks):
                if rk == result:
                    reason = sh["stage"].get("reason") or ""
                    if not reason.startswith(SHARD_PREFIX):
                        reason = "%s:%s" % (sh["box"], reason)
                    break
    exits = [sh["stage"].get("exit") for sh in shards]
    if all(e == 0 for e in exits):
        exit_code = 0
    else:
        nz = [e for e in exits if e not in (0, None)]
        exit_code = nz[0] if nz else None
    cdicts = [sh["stage"]["counts"] for sh in shards if isinstance(sh["stage"].get("counts"), dict)]
    counts = None
    if cdicts:
        counts = {}
        for c in cdicts:
            for k, v in c.items():
                counts[k] = counts.get(k, 0) + int(v)
    failed = []
    rows = []
    for sh in shards:
        st = sh["stage"]
        if not (st.get("result") == "infra-interrupted" and st.get("reason") == "stamp-changed"):
            failed.extend(st.get("failed_tests") or [])
        rows.append({
            "box": sh["box"], "exec_id": sh["exec_id"], "stems": sh["stems"], "est_s": sh["est_s"],
            "result": st.get("result"), "reason": st.get("reason"), "exit": st.get("exit"),
            "wall_s": st.get("wall_s"), "counts": st.get("counts"),
            "failed_tests": st.get("failed_tests"), "log": st.get("log"),
        })
    stage = {
        "result": result, "exit": exit_code, "reason": reason, "wall_s": wall_s, "counts": counts,
        "failed_tests": failed, "quarantined_tests": [], "log": log, "shards": rows,
    }
    gpu = "yes" if all(sh.get("gpu") == "yes" for sh in shards) else "no"
    return stage, gpu


def _exec_of(ent) -> str:
    if not isinstance(ent, dict):
        return ""
    env = ent.get("env") if isinstance(ent.get("env"), dict) else ent
    return (env.get("LAIATH_GPU_EXEC") or "").strip()


def check_boxes(raw: str, boxes_map: dict, environ: dict) -> tuple:
    """Validate a --boxes value; returns (names, "") or ([], detail)."""
    if not boxes_map:
        return [], "no named boxes for this task (pr-review or no gpu-target.json)"
    if raw.strip() == "all":
        names = list(boxes_map)
    else:
        names = [n.strip() for n in raw.split(",") if n.strip()]
    seen = set()
    for n in names:
        if n in seen:
            return [], "duplicate box %s" % n
        seen.add(n)
    if len(names) < 2:
        return [], "needs at least two boxes, got %d" % len(names)
    for n in names:
        if n not in boxes_map:
            return [], "unknown box %s (known: %s)" % (n, ",".join(boxes_map))
    for n in names:
        if _exec_of(boxes_map[n]) in ("", "local"):
            return [], "box %s is local" % n
    if environ.get("LAIATH_GPU_BOX"):
        return [], "LAIATH_GPU_BOX is set (ambiguous primary)"
    ids = {}
    for n in names:
        i = gpu_target.exec_id(_exec_of(boxes_map[n]))
        if i in ids:
            return [], "boxes %s and %s share host %s" % (ids[i], n, i)
        ids[i] = n
    slugs = {}
    for n in names:
        k = sweep_state.box_slug(n).casefold()
        if k in slugs:
            return [], "BOX-SLUG-COLLISION %s %s slug=%s" % (slugs[k], n, k)
        slugs[k] = n
    return names, ""


def resolve_boxes(raw, boxes_map: dict, environ: dict) -> tuple:
    """Kult seats: (names, notes, err). Empty raw derives them from the registry; pure."""
    raw = (raw or "").strip()
    if raw == "off":
        return [], [], ""
    if raw:
        names, detail = check_boxes(raw, boxes_map, environ)
        return ([], [], detail) if detail else (names, [], "")
    if len(boxes_map) < 2:
        return [], [], ""
    if (environ.get("LAIATH_GPU_BOX") or "").strip():
        return [], ["reason=gpu-box-set"], ""
    if gpu_target.exec_id(_exec_of(boxes_map.get(gpu_target.PRIMARY))) == "local":
        return [], ["reason=local-primary"], ""
    notes = []
    kept = []
    ids = {}
    slugs = {}
    for b in boxes_map:
        i = gpu_target.exec_id(_exec_of(boxes_map[b]))
        k = sweep_state.box_slug(b).casefold()
        if i == "local":
            notes.append("box=%s reason=local" % b)
        elif i in ids:
            notes.append("box=%s reason=same-host:%s" % (b, ids[i]))
        elif k in slugs:
            notes.append("box=%s reason=slug:%s" % (b, slugs[k]))
        else:
            kept.append(b)
            ids[i] = b
            slugs[k] = b
    return (kept, notes, "") if len(kept) >= 2 else ([], notes, "")
