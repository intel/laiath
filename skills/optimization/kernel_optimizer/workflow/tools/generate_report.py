#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Generates <run_dir>/report.html: a self-contained visualization of one
kernel_optimizer Design Loop run -- the memory tree (workflow/.runs/<run_id>/
memory/nodes/*.json) plus the full agent execution flow (workflow/.runs/
<run_id>/trace/*.json), with a one-paragraph plain-language summary of what
each step tried and why it was accepted/rejected.

This is a deterministic, stdlib-only post-run step (the kernel_optimizer
workflow script itself has no filesystem access, so it invokes this via an
agent's Bash call as its final step -- see kernel_optimizer.workflow.js). It
never re-derives or re-judges anything; every number and description comes
straight from what design_agent/impl_agent/verify_agent already wrote.

Usage: generate_report.py <run_dir> [--winner <node_id>] [--run-mode <label>]
  run_dir: e.g. workflow/.runs/pilot_rmsnorm_5 (must contain trace/ and
    memory/nodes/*.json)
  --winner: node_id of the node integration_agent actually integrated (highlighted
    gold in the tree); omitted if the run never reached Integrate
    (design_loop_exhausted).
  --run-mode: the driver's resolved mode for the pass that rendered this
    report, e.g. "lite (max_budget=2, impl_internal_budget=10, macro=1x)" or
    "full (...)"; shown in the summary line. Omitted -> not shown.
"""
import argparse
import glob
import html
import json
import os
import re
import sys


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def body_of(envelope):
    """Envelopes are inconsistent about wrapping the payload under 'meta' vs
    'result' vs leaving it top-level -- try all three, in that order."""
    return envelope.get("meta") or envelope.get("result") or envelope


def truncate(text, limit=420):
    if not text:
        return ""
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= limit:
        return text
    cut = text[:limit]
    last_period = cut.rfind(". ")
    if last_period > limit * 0.4:
        return cut[: last_period + 1]
    return cut.rsplit(" ", 1)[0] + "..."


def step_num(path):
    m = re.match(r"(\d+)_", os.path.basename(path))
    return int(m.group(1)) if m else 0


def load_nodes(memory_dir):
    nodes = {}
    for path in glob.glob(os.path.join(memory_dir, "nodes", "*.json")):
        base = os.path.basename(path)
        m = re.match(r"(\d+)\.json$", base)
        if not m:
            continue
        node_id = int(m.group(1))
        try:
            nodes[node_id] = load_json(path)
        except Exception as e:
            nodes[node_id] = {"node_id": node_id, "_parse_error": str(e)}
    return nodes


def node_speedups(node):
    verify = node.get("verify", {}) or {}
    perf = verify.get("perf", {}) or {}
    over_baseline = perf.get("speedup_over_baseline", perf.get("speedup_over_original_baseline"))
    over_base = perf.get("speedup_over_base")
    return over_baseline, over_base


def load_start_reference(memory_dir, nodes):
    """Start-kernel runs (input contract baseline.start_kernel) only: the
    driver's reference record (memory/start_reference.json), else node 0's own
    start_kernel note. None for every other run, which then renders exactly as
    before."""
    path = os.path.join(memory_dir, "start_reference.json")
    if os.path.isfile(path):
        try:
            ref = load_json(path)
            if isinstance(ref, dict):
                return ref
        except Exception:
            pass
    root = nodes.get(0) or {}
    if root.get("start_kernel") or ((root.get("design") or {}).get("pattern") or {}).get("name") == "start_kernel":
        perf = (root.get("verify") or {}).get("perf") or {}
        return {"mode": "measured", "latency_ms": perf.get("optimized_ms"),
                "chain_latency_ms": root.get("chain_latency_ms"),
                "source_path": (root.get("start_kernel") or {}).get("source_path") or root.get("kernel_source_path")}
    return None


def is_start_port(node, start_ref):
    if (node.get("verify") or {}).get("start_kernel_port") is True:
        return True
    if start_ref and start_ref.get("port_node_id") is not None and node.get("node_id") == start_ref.get("port_node_id"):
        return True
    return ((node.get("design") or {}).get("pattern") or {}).get("name") == "start_kernel_port"


def node_speedup_over_chain(node, start_ref):
    perf = ((node.get("verify") or {}).get("perf") or {})
    if isinstance(perf.get("speedup_over_chain"), (int, float)):
        return perf["speedup_over_chain"]
    chain = (start_ref or {}).get("chain_latency_ms")
    ms = perf.get("optimized_ms")
    if isinstance(chain, (int, float)) and isinstance(ms, (int, float)) and ms > 0:
        return chain / ms
    return None


def node_roofline_pct(node):
    verify = node.get("verify", {}) or {}
    perf = verify.get("perf", {}) or {}
    return perf.get("roofline_pct")


def node_roi_tier(node):
    """Prefer the tier verify_agent already persisted on the node itself
    (perf.kernel_roofline_roi.tier) -- falls back to None so callers can
    recompute against roofline.json for older runs from before this field
    existed."""
    verify = node.get("verify", {}) or {}
    perf = verify.get("perf", {}) or {}
    roi = perf.get("kernel_roofline_roi") or {}
    return roi.get("tier")


def _section(node, slot, role):
    """A node's role section: the node file's, else the trace envelope's meta."""
    sec = node.get(role) if isinstance(node.get(role), dict) else None
    if sec:
        return sec
    env = (slot or {}).get(role.replace("_agent", "")) if slot else None
    return body_of(env) if env else {}


def render_profiling_card(pre_loop, nodes, per_node):
    """Profiling banner (KO issue #23): which profilers the director's probe
    found, per-node hw_profile_status, and the nodes designed without a
    measured bottleneck. Returns '' only for runs older than the probe that
    carry no profiling information at all."""
    tools = (body_of(pre_loop.get("director_agent") or {}) or {}).get("profiler_tools")
    rows, considered, collected, unmeasured = [], 0, 0, []
    for nid in sorted(nodes):
        if nid == 0:
            continue
        slot = per_node.get(nid)
        ver = _section(nodes[nid], slot, "verify")
        des = _section(nodes[nid], slot, "design")
        if (des.get("profiling_summary") or {}).get("designed_without_measurement") is True:
            unmeasured.append(nid)
        if not ver:
            continue
        status = ver.get("hw_profile_status") or ("collected" if ver.get("hw_profile") else None)
        passed = (ver.get("correctness") or {}).get("passed")
        if status and passed and status != "skipped":
            considered += 1
            collected += status == "collected"
        if status != "collected":
            rows.append((nid, status or "not reported", ver.get("hw_profile_reason") or ""))
    if tools is None and not considered and not rows:
        return ""
    level = "full" if considered and collected == considered else ("partial" if collected else "none")
    color = {"full": "var(--green)", "partial": "var(--orange)", "none": "var(--red)"}[level]

    def tool_line(name, t, ok_key):
        if not isinstance(t, dict):
            return f"{name}: not probed"
        if not t.get("available"):
            return f"{name}: not available ({t.get('reason') or 'no reason given'})"
        ok = t.get(ok_key)
        return f"{name} {t.get('version') or ''}: {ok_key}={ok}" + (f" ({t.get('reason')})" if t.get("reason") else "")

    if tools is None:
        tool_txt = "the director reported no profiler probe (run predates it)"
    elif not tools.get("probed"):
        tool_txt = f"profilers not probed: {tools.get('reason') or 'no reason given'}"
    else:
        tool_txt = " · ".join([tool_line("VTune", tools.get("vtune"), "gpu_collection_ok"),
                               tool_line("vtune-lite", tools.get("vtune_lite"), "device_timing_ok")])
        if tools.get("env_setup"):
            tool_txt += f" · probed after: {tools['env_setup']}"
    head = {"full": "every correctness-passing node has a hardware profile",
            "partial": f"{collected} of {considered} correctness-passing nodes have a hardware profile",
            "none": "NO hardware profile was collected -- every design decision rests on the roofline and timings only"}[level]
    items = "".join(f"<li>node {nid}: <code>{html.escape(st)}</code> {html.escape(truncate(rs, 240))}</li>" for nid, st, rs in rows)
    unm = (f"<div style=\"margin-top:6px;\">Designed without measurement: nodes {html.escape(', '.join(str(n) for n in unmeasured))}</div>"
           if unmeasured else "")
    return f"""
<div class="card" style="border-color:{color};">
  <div style="font-size:13px;">
    <strong style="color:{color};">Profiling: {level}</strong> — {html.escape(head)}
    <div style="color:var(--muted); margin-top:6px;">Profilers: {html.escape(tool_txt)}</div>
    {unm}
    {f'<ul style="margin:6px 0 0 18px; color:var(--muted);">{items}</ul>' if items else ''}
  </div>
</div>"""


def load_run_checks(memory_dir):
    """MEMORY_DIR/run_checks.json, the driver's measurement-trust record (profiler
    level + warnings, golden-ULT cache state, in-tree A/B, noise-bound nodes,
    boundary cases). {} for runs that predate it."""
    path = os.path.join(memory_dir, "run_checks.json")
    if not os.path.isfile(path):
        return {}
    try:
        data = load_json(path)
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def render_run_checks_card(run_checks, pre_loop):
    """Measurement-trust card: profiler level and the fixes the user must apply,
    whether the golden ULT read every shared input's touched slice cold, the
    in-tree A/B verdicts, noise-bound nodes and boundary-case warnings. The cache
    state falls back to the benchmark envelope for runs without run_checks.json."""
    rc = dict(run_checks or {})
    if not rc.get("cache_state"):
        perf = (body_of(pre_loop.get("benchmark_agent") or {}) or {}).get("perf") or {}
        if perf.get("cache_state"):
            rc["cache_state"] = perf["cache_state"]
    if not any(rc.get(k) for k in ("profiler_level", "cache_state", "in_tree_ab", "noise_bound_nodes",
                                   "boundary_case_warnings", "cache_warnings", "caller_control")):
        return ""
    rows = []
    level = rc.get("profiler_level")
    if level:
        lcolor = {"full": "var(--green)", "stall_asm": "var(--orange)", "none": "var(--red)"}.get(level, "var(--muted)")
        text = {"full": "per-kernel counters + stall sampling + asm",
                "stall_asm": "stall sampling + asm only -- no per-kernel counters; memory-bound / roofline statements rest on timings",
                "none": "no profile at all -- every bottleneck statement is inferred from timings"}.get(level, level)
        rows.append(f'<div><strong style="color:{lcolor};">Profiler level: {html.escape(level)}</strong> — {html.escape(text)}</div>')
        warns = rc.get("profiler_warnings") or []
        if warns:
            items = "".join(f"<li><code>{html.escape(str(w.get('item', '')))}</code> "
                            f"{html.escape(truncate(str(w.get('missing') or ''), 160))} — fix ({html.escape(str(w.get('needs') or '?'))}): "
                            f"<code>{html.escape(truncate(str(w.get('fix') or ''), 260))}</code></li>" for w in warns)
            rows.append(f'<div style="margin-top:4px;">Profiling tools missing (the calling pipeline must report these):'
                        f'<ul style="margin:4px 0 0 18px; color:var(--muted);">{items}</ul></div>')
    if rc.get("clock_locked") is False:
        rows.append('<div style="margin-top:4px;">Clock <strong>not locked</strong>: nodes were accepted only through the interleaved A/B noise gate (gain &gt; 2 x spread).</div>')
    cs = rc.get("cache_state")
    if cs:
        sh = cs.get("shared_inputs") or []
        if sh:
            def one(x):
                t = x.get("touched_bytes_per_call")
                tt = f"{t / 1e6:.1f} MB" if isinstance(t, (int, float)) else "unknown"
                st = str(x.get("status"))
                col = "var(--green)" if st == "cold" else ("var(--orange)" if "justified" in st else "var(--red)")
                just = f" — {html.escape(truncate(str(x.get('justification')), 160))}" if x.get("justification") else ""
                return (f"<li><code>{html.escape(str(x.get('name')))}</code>: touched {tt} per call, "
                        f"<span style=\"color:{col};\">{html.escape(st)}</span> via {html.escape(str(x.get('cold_method') or 'none'))}{just}</li>")
            rows.append('<div style="margin-top:4px;">Golden-ULT cache state (shared inputs, touched slice per call):'
                        f'<ul style="margin:4px 0 0 18px; color:var(--muted);">{"".join(one(x) for x in sh)}</ul></div>')
        else:
            rows.append('<div style="margin-top:4px;">Golden-ULT cache state: no shared input (every input rotated through the sweep copies).</div>')
        if cs.get("baseline_measurement"):
            rows.append(f'<div style="color:var(--muted);">Baseline measurement: {html.escape(truncate(str(cs["baseline_measurement"]), 240))}</div>')
    for w in rc.get("cache_warnings") or []:
        rows.append(f'<div style="color:var(--orange);">Cache warning: {html.escape(truncate(str(w), 300))}</div>')
    ab = rc.get("in_tree_ab") or []
    if ab:
        items = "".join(
            f"<li>node {html.escape(str(e.get('node_id')))}: <strong>{html.escape(str(e.get('verdict')))}</strong> — golden ULT "
            f"{e.get('ko_speedup', 0):.3f}x, pipeline cold bench "
            f"{(str(round(e['bench_speedup'], 3)) + 'x') if isinstance(e.get('bench_speedup'), (int, float)) else 'n/a'}"
            f"{(' (' + html.escape(str(e.get('bench'))) + ')') if e.get('bench') else ''}</li>" for e in ab)
        rows.append(f'<div style="margin-top:4px;">In-tree A/B (new best nodes re-timed by the pipeline\'s isolated cold bench):'
                    f'<ul style="margin:4px 0 0 18px; color:var(--muted);">{items}</ul></div>')
    nb = rc.get("noise_bound_nodes") or []
    if nb:
        items = "".join(f"<li>node {html.escape(str(e.get('node_id')))}: {html.escape(truncate(str(e.get('reason')), 200))}</li>" for e in nb)
        rows.append(f'<div style="margin-top:4px;">Noise-bound nodes (not counted as improvements):<ul style="margin:4px 0 0 18px; color:var(--muted);">{items}</ul></div>')
    for w in rc.get("boundary_case_warnings") or []:
        rows.append(f'<div style="color:var(--orange);">Boundary cases: {html.escape(truncate(str(w), 300))}</div>')
    cc = rc.get("caller_control") or []
    if cc:
        def one_cc(e):
            who = " -- ".join(str(x) for x in (e.get("by"), e.get("reason")) if x)
            if e.get("kind") == "stop":
                what = (f"<strong>stop</strong> before node {html.escape(str(e.get('before_node')))} "
                        f"(budget used {html.escape(str(e.get('budget_used')))} / {html.escape(str(e.get('max_budget')))}): "
                        "no new round, best node picked, integration wrap-up only")
            else:
                what = (f"budget {html.escape(str(e.get('from')))} &rarr; <strong>{html.escape(str(e.get('to')))}</strong> "
                        f"before node {html.escape(str(e.get('before_node')))} (budget used {html.escape(str(e.get('budget_used')))})")
            return f"<li>{what}{(' — ' + html.escape(truncate(who, 200))) if who else ''}</li>"
        rows.append('<div style="margin-top:4px;">Caller control (<code>control.json</code>, applied between rounds):'
                    f'<ul style="margin:4px 0 0 18px; color:var(--muted);">{"".join(one_cc(e) for e in cc)}</ul></div>')
    for w in rc.get("required_profile_missing") or []:
        rows.append(f'<div style="color:var(--orange);">Profile missing at level {html.escape(str(level))}: node {html.escape(str(w.get("node_id")))} '
                    f'({html.escape(str(w.get("status")))})</div>')
    return f"""
<div class="card">
  <div style="font-size:13px;">
    <strong>Measurement trust</strong>
    {''.join(rows)}
  </div>
</div>"""


def load_ledger(memory_dir):
    """<MEMORY_DIR>/ledger.json, written once by the driver's persistLedger()
    at the very end of a run (see docs/design-loop-tree-search.md) -- the
    structural-direction ledger for regressed-but-promising 'macro' nodes.
    Absent entirely on runs where no ledger_action ever fired; non-fatal."""
    path = os.path.join(memory_dir, "ledger.json")
    if not os.path.exists(path):
        return None
    try:
        return load_json(path)
    except Exception:
        return None


LEDGER_STATUS_COLORS = {
    "validated": "#3ddc84", "promising_unfinished": "#eab308",
    "parked": "#8b93a3", "rejected": "#ff5d5d",
}


def render_ledger_table(ledger):
    if not ledger:
        return ""
    rows = []
    for entry in ledger:
        status = entry.get("status", "?")
        color = LEDGER_STATUS_COLORS.get(status, "#8b93a3")
        cap = entry.get("follow_up_budget_cap")
        granted = entry.get("follow_up_budget_granted", 0)
        rows.append(f"""
    <tr>
      <td>{entry.get("node_id", "?")}</td>
      <td><span style="color:{color}; font-weight:600;">{html.escape(status)}</span></td>
      <td>{html.escape(entry.get("direction_summary", ""))}</td>
      <td>{html.escape(entry.get("hardware_signal_diff", ""))}</td>
      <td>{html.escape(entry.get("next_action_hint", ""))}</td>
      <td>{granted:.1f}{f" / {cap:.1f}" if cap is not None else ""}</td>
      <td>{entry.get("last_touched_node_id", "?")}</td>
    </tr>""")
    return f"""
<div class="card">
  <div style="font-size:13px; color:var(--muted); margin-bottom:12px;">
    Structural-direction ledger: regressed-but-structurally-promising MACRO nodes design_agent
    flagged for protection/revival (see structural-direction-management/SKILL.md). 'validated' is
    driver-determined (workflow_target_met); all other statuses are design_agent's own judgment.
  </div>
  <table style="width:100%; border-collapse: collapse; font-size: 12px;">
    <thead>
      <tr style="text-align:left; color:var(--muted); border-bottom:1px solid var(--border);">
        <th style="padding:6px 8px;">node</th>
        <th style="padding:6px 8px;">status</th>
        <th style="padding:6px 8px;">direction</th>
        <th style="padding:6px 8px;">hw signal diff</th>
        <th style="padding:6px 8px;">next action hint</th>
        <th style="padding:6px 8px;">budget granted/cap</th>
        <th style="padding:6px 8px;">last touched</th>
      </tr>
    </thead>
    <tbody>{"".join(rows)}</tbody>
  </table>
</div>"""


def load_roofline(trace_dir):
    """<TRACE_DIR>/roofline.json, written once by director_agent (see
    skills/roofline/SKILL.md). Its `kernel_roofline_roi` object is
    report-only telemetry -- this is the ONLY place ROI tiers get
    materialized; they are never written back into any node JSON, and
    design_agent never reads this file."""
    path = os.path.join(trace_dir, "roofline.json")
    if not os.path.exists(path):
        return None
    try:
        return load_json(path)
    except Exception:
        return None


ROI_TIER_COLORS = {"low": "#8b93a3", "mid": "#eab308", "high": "#22c55e"}


def roi_tier_for_pct(pct, roofline):
    """Looks up a node's own roofline_pct against the run's static
    kernel_roofline_roi thresholds -- report-only, see load_roofline's
    docstring."""
    if pct is None or not roofline:
        return None
    roi = roofline.get("kernel_roofline_roi")
    if not roi:
        return None
    if pct >= roi.get("low_min_pct", 100):
        return "low"
    if pct >= roi.get("mid_min_pct", 100):
        return "mid"
    return "high"


def node_status_color(node, winner_id):
    if node.get("parent_id") is None:
        return "root", "#5aa9ff"
    if node.get("node_id") == winner_id:
        return "winner", "#ffd54a"
    verify = node.get("verify", {}) or {}
    status = node.get("status", "")
    if status == "correctness_failed" or verify.get("correctness", {}).get("passed") is False:
        return "fail", "#ff5d5d"
    if verify.get("accepted") is True:
        return "accepted", "#3ddc84"
    if verify.get("verified") is not None or status == "verified":
        return "rejected", "#ffb454"
    return "incomplete", "#55596b"


def layout_tree(nodes):
    """Assigns each node an (x, y) grid position: y = depth, x = mean of
    children's x (leaves get sequential integer x in DFS order) -- the
    standard 'simple tree layout' that keeps siblings together and avoids
    edge crossings for trees of this size."""
    children_of = {}
    for nid, node in nodes.items():
        pid = node.get("parent_id")
        if pid is not None:
            children_of.setdefault(pid, []).append(nid)
    for pid in children_of:
        children_of[pid].sort()

    root_candidates = [nid for nid, n in nodes.items() if n.get("parent_id") is None]
    root_id = root_candidates[0] if root_candidates else min(nodes)

    depth = {}

    def compute_depth(nid, d):
        depth[nid] = d
        for c in children_of.get(nid, []):
            compute_depth(c, d + 1)

    compute_depth(root_id, 0)

    xpos = {}
    leaf_counter = [0]

    def assign(nid):
        kids = children_of.get(nid, [])
        if not kids:
            xpos[nid] = leaf_counter[0]
            leaf_counter[0] += 1
        else:
            for c in kids:
                assign(c)
            xs = [xpos[c] for c in kids]
            xpos[nid] = sum(xs) / len(xs)

    assign(root_id)
    return depth, xpos, children_of, root_id, leaf_counter[0]


BOX_W, BOX_H = 230, 142
UNIT_X, UNIT_Y = 270, 175
MARGIN = 60
SUB_MAX_CHARS = 32
SUB_MAX_LINES = 3


def wrap_lines(text, max_chars=SUB_MAX_CHARS, max_lines=SUB_MAX_LINES):
    """Greedy word-wrap for an SVG <text> block -- SVG text never wraps on
    its own, so a too-long single line just runs outside the box. Returns at
    most max_lines lines; the last one gets an ellipsis if content remains."""
    words = (text or "").split()
    lines, current = [], ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
        if len(lines) == max_lines:
            break
    if len(lines) < max_lines and current:
        lines.append(current)
    if len(lines) == max_lines:
        consumed = sum(len(l) for l in lines) + (len(lines) - 1)
        if consumed < len(" ".join(words)):
            last = lines[-1]
            if len(last) > max_chars - 1:
                last = last[: max_chars - 1]
            lines[-1] = last.rstrip() + "…"
    return lines or [""]


def render_tree_svg(nodes, winner_id, roofline=None, start_ref=None):
    depth, xpos, children_of, root_id, num_leaves = layout_tree(nodes)
    width = max(num_leaves, 1) * UNIT_X + 2 * MARGIN
    max_depth = max(depth.values()) if depth else 0
    height = (max_depth + 1) * UNIT_Y + MARGIN

    def center(nid):
        return (MARGIN + xpos[nid] * UNIT_X + UNIT_X / 2, MARGIN + depth[nid] * UNIT_Y + BOX_H / 2)

    edges = []
    for pid, kids in children_of.items():
        px, py = center(pid)
        py_bottom = py + BOX_H / 2
        for cid in kids:
            cx, cy = center(cid)
            cy_top = cy - BOX_H / 2
            mid_y = (py_bottom + cy_top) / 2
            edges.append(
                f'<path class="edge" d="M {px:.0f},{py_bottom:.0f} '
                f'C {px:.0f},{mid_y:.0f} {cx:.0f},{mid_y:.0f} {cx:.0f},{cy_top:.0f}"/>'
            )

    boxes = []
    for nid, node in sorted(nodes.items()):
        cx, cy = center(nid)
        x, y = cx - BOX_W / 2, cy - BOX_H / 2
        kind, color = node_status_color(node, winner_id)
        pattern_name = ((node.get("design") or {}).get("pattern") or {}).get("name", "")
        sub_lines = wrap_lines(pattern_name)
        over_baseline, over_base = node_speedups(node)
        node_type = node.get("node_type", "fixed")
        title = f"Node {nid}" + (" — Baseline" if node.get("parent_id") is None else "")
        port = bool(start_ref) and is_start_port(node, start_ref)
        if start_ref and node.get("parent_id") is None and start_ref.get("mode") == "measured":
            title = f"Node {nid} — Start kernel"
        elif port:
            title = f"Node {nid} — Start kernel port"
        if kind == "winner":
            title += " — WINNER"
        elif kind == "accepted":
            title += " — accepted"
        badge = f'<tspan fill="#5aa9ff"> [sweep]</tspan>' if node_type == "sweep" else ""
        direction_class = (node.get("design") or {}).get("direction_class")
        if direction_class == "macro":
            badge += '<tspan fill="#ff9d5c"> [MACRO]</tspan>'
        metric_bits = []
        if start_ref:
            # Start-kernel run: the gate number is over the start kernel; the
            # chain number is the second yardstick. The port node is the
            # reference itself.
            over_chain = node_speedup_over_chain(node, start_ref)
            if port:
                metric_bits.append("reference")
            elif over_baseline is not None and not (node.get("parent_id") is None and start_ref.get("mode") != "measured"):
                metric_bits.append(f"{over_baseline:.2f}x start")
            if over_chain is not None:
                metric_bits.append(f"{over_chain:.2f}x chain")
        elif over_baseline is not None:
            metric_bits.append(f"{over_baseline:.2f}x baseline")
        if over_base is not None and node.get("parent_id") is not None:
            metric_bits.append(f"{over_base:.3f}x vs base")
        metric = " · ".join(metric_bits) if metric_bits else "no perf data"
        stroke_width = 3.5 if kind == "winner" else 2.5
        sub_tspans = "".join(
            f'<tspan x="14" dy="{0 if i == 0 else 14}">{html.escape(line)}</tspan>'
            for i, line in enumerate(sub_lines)
        )
        metric_y = 40 + len(sub_lines) * 14 + 16

        roofline_pct = node_roofline_pct(node)
        roi_svg = ""
        if roofline_pct is not None:
            tier = node_roi_tier(node) or roi_tier_for_pct(roofline_pct, roofline)
            tier_color = ROI_TIER_COLORS.get(tier, "#8b93a3")
            roi_text = f"{roofline_pct:.1f}% of roofline" + (f" ({tier} ROI)" if tier else "")
            roi_svg = f'<text class="node-roi" x="14" y="{metric_y + 18}" fill="{tier_color}">{html.escape(roi_text)}</text>'

        boxes.append(f"""
  <g transform="translate({x:.0f},{y:.0f})">
    <rect class="node-box" width="{BOX_W}" height="{BOX_H}" stroke="{color}" stroke-width="{stroke_width}"/>
    <text class="node-title" x="14" y="24" fill="{'#ffd54a' if kind == 'winner' else '#fff'}">{html.escape(title)}{badge}</text>
    <text class="node-sub" x="14" y="40">{sub_tspans}</text>
    <text class="node-metric" x="14" y="{metric_y}" fill="{color}">{html.escape(metric)}</text>
    {roi_svg}
  </g>""")

    svg = f'<svg width="{width:.0f}" height="{height:.0f}" viewBox="0 0 {width:.0f} {height:.0f}" xmlns="http://www.w3.org/2000/svg">\n'
    svg += '  <g class="edge">\n' + "\n".join(edges) + "\n  </g>\n"
    svg += "\n".join(boxes)
    svg += "\n</svg>"
    return svg


def load_trace_files(trace_dir):
    """Returns pre-loop stage envelopes (steps 1-4, by agent name) and a
    node_id -> {design, impl, verify} map for every Design Loop attempt,
    plus the integration_agent envelope if present."""
    pre_loop = {}
    per_node = {}
    integration = None
    last_node = None

    for path in sorted(glob.glob(os.path.join(trace_dir, "*_output.json")), key=step_num):
        try:
            env = load_json(path)
        except Exception:
            continue
        # Role identity: the envelope's agent field is unreliable (some agents
        # write the bare result meta without the envelope wrapper) -- the
        # FILENAME is authoritative: <STEP>_<role>_output.json
        fname = os.path.basename(path)
        mrole = re.match(r"\d+_([a-z_]+)_output\.json$", fname)
        agent = env.get("agent") or (mrole.group(1) if mrole else "")
        node_id = env.get("node_id")
        if agent in ("director_agent", "benchmark_agent"):
            pre_loop[agent] = env
        elif agent == "integration_agent":
            integration = env
        elif agent in ("design_agent", "impl_agent", "verify_agent"):
            if node_id is None:
                # Fallback for envelopes written before the role files required
                # a top-level node_id (resumed runs renumber steps, so pairing
                # by step is unsafe -- infer instead):
                if agent == "design_agent" and env.get("attempt_number") is not None:
                    node_id = int(env["attempt_number"])  # nodes are created sequentially: attempt k -> node k
                elif agent == "impl_agent":
                    m = re.search(r"impl_node(\d+)", json.dumps(env, default=str))
                    if m:
                        node_id = int(m.group(1))
                if node_id is None:
                    node_id = last_node  # verify (and unknown impls): attach to the node in flight
            if node_id is not None:
                last_node = node_id
                slot = per_node.setdefault(int(node_id), {})
                slot[agent.replace("_agent", "")] = env

    return pre_loop, per_node, integration


def envelope_description(env):
    if not env:
        return ""
    body = body_of(env)
    return body.get("description") or env.get("description") or ""


def render_flow(pre_loop, per_node, nodes, winner_id, integration):
    parts = []

    stage_meta = [
        ("director_agent", "Input Contract validation + HW check"),
        ("benchmark_agent", "Benchmark"),
    ]
    for i, (agent, role) in enumerate(stage_meta, start=1):
        env = pre_loop.get(agent)
        desc = truncate(envelope_description(env)) or "(no output recorded for this stage)"
        parts.append(f"""
  <div class="stage stub">
    <div class="idx">{i}</div>
    <div class="body">
      <div class="agent">{html.escape(agent)} <span class="role">{html.escape(role)}</span></div>
      <div class="desc">{html.escape(desc)}</div>
    </div>
  </div>""")

    parts.append('\n  <div class="loop-header">Design Loop</div>\n  <div class="loop-group">')
    for nid in sorted(per_node):
        slot = per_node[nid]
        node = nodes.get(nid, {})
        kind, _ = node_status_color(node, winner_id)
        css_class = {"winner": "integrate", "accepted": "accept", "rejected": "reject", "fail": "fail"}.get(kind, "reject")
        tag = ""
        if kind == "winner":
            tag = '<span class="tag win">winner → integrated</span>'
        elif kind == "accepted":
            tag = '<span class="tag acc">accepted</span>'
        elif kind == "fail":
            tag = '<span class="tag fail">correctness failed</span>'
        else:
            tag = '<span class="tag rej">rejected</span>'
        if node.get("node_type") == "sweep":
            tag = '<span class="tag sweep">sweep</span>' + tag
        base_id = node.get("parent_id")
        base_label = f"base = node {base_id}" if base_id is not None else "root"

        design_desc = truncate(envelope_description(slot.get("design")), 500)
        verify_desc = truncate(envelope_description(slot.get("verify")), 500)
        combined = " ".join(x for x in [
            f"<strong>design:</strong> {design_desc}" if design_desc else "",
            f"<strong>verify:</strong> {verify_desc}" if verify_desc else "",
        ] if x) or "(no free-text description recorded for this node)"

        build_attempts = ((slot.get("impl") and body_of(slot["impl"]).get("build", {}) or {}).get("attempts")
                           or (node.get("impl") or {}).get("build_attempts"))
        mini = ['<span class="mini-step">design_agent</span>']
        mini.append(f'<span class="mini-step">impl_agent{f" ({build_attempts} builds)" if build_attempts else ""}</span>')
        mini.append('<span class="mini-step">verify_agent</span>')

        parts.append(f"""
    <div class="stage {css_class}">
      <div class="idx">N{nid}</div>
      <div class="body">
        <div class="agent">Node {nid} {tag}<span class="role">{html.escape(base_label)}</span></div>
        <div class="desc">{combined}</div>
        <div class="mini-steps">{''.join(mini)}</div>
      </div>
    </div>""")
    parts.append("\n  </div>")

    if integration:
        desc = truncate(envelope_description(integration), 700) or "(no description recorded)"
        parts.append(f"""
  <div class="stage integrate">
    <div class="idx">I</div>
    <div class="body">
      <div class="agent">integration_agent <span class="role">wires + commits the winning candidate</span></div>
      <div class="desc">{html.escape(desc)}</div>
    </div>
  </div>""")

    return "\n".join(parts)


TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>{run_id} — Design Loop tree + agent flow</title>
<style>
  :root {{
    --bg: #0f1115; --panel: #171a21; --border: #2a2f3a; --text: #e6e6e6; --muted: #9aa3b2;
    --green: #3ddc84; --red: #ff5d5d; --orange: #ffb454; --gold: #ffd54a; --blue: #5aa9ff;
    --stub: #55596b;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 32px; background: var(--bg); color: var(--text);
    font-family: -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif;
  }}
  h1 {{ font-size: 22px; margin: 0 0 4px; }}
  h2 {{ font-size: 16px; color: var(--muted); margin: 40px 0 16px; border-bottom: 1px solid var(--border); padding-bottom: 8px; }}
  .sub {{ color: var(--muted); font-size: 13px; margin-bottom: 24px; }}
  .legend {{ display: flex; gap: 18px; flex-wrap: wrap; margin-bottom: 20px; font-size: 12px; color: var(--muted); }}
  .legend span.dot {{ display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:6px; vertical-align:middle; }}
  .card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 20px; margin-bottom: 20px;
  }}
  .tree-scroll {{ overflow-x: auto; overflow-y: hidden; padding-bottom: 8px; }}
  .tree-scroll svg {{ display: block; }}
  .node-box {{ fill: #1d2129; rx: 10; }}
  .node-title {{ fill: #fff; font-size: 14px; font-weight: 600; }}
  .node-sub {{ fill: var(--muted); font-size: 11px; }}
  .node-metric {{ font-size: 12.5px; font-weight: 600; }}
  .node-roi {{ font-size: 11px; font-weight: 600; }}
  .edge {{ stroke: #4a5164; stroke-width: 2; fill: none; }}

  .flow {{ display: flex; flex-direction: column; gap: 10px; }}
  .stage {{
    display: flex; align-items: flex-start; gap: 14px; background: var(--panel);
    border: 1px solid var(--border); border-radius: 8px; padding: 12px 16px;
  }}
  .stage .idx {{
    flex: 0 0 34px; height: 34px; border-radius: 50%; display:flex; align-items:center; justify-content:center;
    font-weight: 700; font-size: 13px; background: #23283a; color: #fff;
  }}
  .stage .body {{ flex: 1; }}
  .stage .agent {{ font-weight: 600; font-size: 13.5px; }}
  .stage .agent .role {{ color: var(--muted); font-weight: 400; font-size: 11.5px; margin-left: 6px;}}
  .stage .desc {{ color: #c9ced9; font-size: 12.5px; margin-top: 4px; line-height: 1.5; }}
  .stage.stub {{ opacity: 0.65; }}
  .stage.stub .idx {{ background: var(--stub); }}
  .stage.accept .idx {{ background: var(--green); color: #06210f; }}
  .stage.reject .idx {{ background: var(--orange); color: #2b1a00; }}
  .stage.fail .idx {{ background: var(--red); color: #2b0000; }}
  .stage.integrate .idx {{ background: var(--gold); color: #2b2000; }}
  .tag {{ display:inline-block; font-size: 10.5px; font-weight: 700; padding: 1px 7px; border-radius: 999px; margin-left: 8px; vertical-align: middle;}}
  .tag.win {{ background: var(--gold); color: #2b2000; }}
  .tag.acc {{ background: var(--green); color: #06210f; }}
  .tag.rej {{ background: #3a3f4d; color: var(--orange); }}
  .tag.fail {{ background: #3a1f22; color: var(--red); }}
  .tag.sweep {{ background: #23324a; color: var(--blue); }}
  .loop-group {{
    border-left: 3px solid #2f3446; margin-left: 17px; padding-left: 20px; display:flex; flex-direction:column; gap:8px;
  }}
  .loop-header {{ color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; margin: 18px 0 4px 0; }}
  .mini-steps {{ display:flex; gap: 8px; margin-top: 6px; }}
  .mini-step {{ font-size: 10.5px; color: var(--muted); background:#20242f; border:1px solid var(--border); border-radius: 5px; padding: 2px 8px;}}
  footer {{ color: var(--muted); font-size: 11px; margin-top: 40px; text-align: center; }}
</style>
</head>
<body>

<h1>{run_id} — Design Loop tree-search report</h1>
<div class="sub">{summary_line}</div>
{profiling_card}
{run_checks_card}

<h2>1. Search tree (memory nodes)</h2>
<div class="legend">
  <span><span class="dot" style="background:var(--blue)"></span>root / baseline</span>
  <span><span class="dot" style="background:var(--green)"></span>accepted (tree can branch from here)</span>
  <span><span class="dot" style="background:var(--orange)"></span>verified but rejected (leaf, no branching)</span>
  <span><span class="dot" style="background:var(--red)"></span>correctness failed (leaf)</span>
  <span><span class="dot" style="background:var(--gold)"></span>winning / integrated node</span>
</div>

{roofline_card}
<div class="card">
<div class="tree-scroll">
{tree_svg}
</div>
</div>

<h2>2. Agent execution flow (in order run)</h2>
<div class="flow">
{flow_html}
</div>
{ledger_section}
<footer>Generated by workflow/tools/generate_report.py from {run_dir}</footer>

</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    parser.add_argument("--winner", type=int, default=None)
    parser.add_argument("--run-mode", default=None)
    args = parser.parse_args()

    run_dir = args.run_dir.rstrip("/\\")
    memory_dir = os.path.join(run_dir, "memory")
    trace_dir = os.path.join(run_dir, "trace")
    run_id = os.path.basename(run_dir)

    nodes = load_nodes(memory_dir)
    if not nodes:
        print(f"error: no node files found under {memory_dir}/nodes/*.json", file=sys.stderr)
        sys.exit(1)

    pre_loop, per_node, integration = load_trace_files(trace_dir)
    roofline = load_roofline(trace_dir)
    ledger = load_ledger(memory_dir)
    start_ref = load_start_reference(memory_dir, nodes)

    winner_id = args.winner
    summary_bits = [f"{len(nodes)} tree nodes", f"{len(per_node)} Design Loop attempts"]
    if args.run_mode:
        summary_bits.insert(0, f"mode: {args.run_mode}")
    if winner_id is not None and winner_id in nodes:
        over_baseline, _ = node_speedups(nodes[winner_id])
        if over_baseline is not None and start_ref:
            over_chain = node_speedup_over_chain(nodes[winner_id], start_ref)
            summary_bits.append(f"winner: node {winner_id} at {over_baseline:.3f}x over the start kernel"
                                + (f" ({over_chain:.3f}x over the stage chain)" if over_chain is not None else "") + " — integrated")
        elif over_baseline is not None:
            summary_bits.append(f"winner: node {winner_id} at {over_baseline:.3f}x over baseline — integrated")
    elif integration is None:
        summary_bits.append("design loop exhausted without a qualifying candidate — not integrated")
    summary_line = " · ".join(summary_bits)

    profiling_card = render_profiling_card(pre_loop, nodes, per_node)
    run_checks_card = render_run_checks_card(load_run_checks(memory_dir), pre_loop)
    tree_svg = render_tree_svg(nodes, winner_id, roofline, start_ref)
    flow_html = render_flow(pre_loop, per_node, nodes, winner_id, integration)

    roofline_card = ""
    if roofline and roofline.get("kernel_roofline_roi"):
        roi = roofline["kernel_roofline_roi"]
        used = roofline.get("inputs_used") or {}
        basis_text = ""
        if used.get("roofline_basis"):
            # decoder_layer_decode: which mixer traffic the bound prices (dense KV,
            # recurrent state, sparse selected KV + indexer, or the caller's bytes)
            basis_text = (f'\n    · basis: <strong style="color:#fff;">{html.escape(str(used["roofline_basis"]))}</strong>'
                          f' ({html.escape(str(used.get("decoder_layer_model", "")))})')
        lf = roi.get("latency_floor") or {}
        floor_text = ""
        if lf.get("floor_ms"):
            floor_text = (f'\n    · latency floor {lf["floor_ms"] * 1000:.1f} us ({lf.get("sync_stages")} serialized sync(s) x '
                          f'{lf.get("us_per_sync", 5)} us)'
                          + (f', lowers the table thresholds of <strong style="color:#fff;">{html.escape(str(roi.get("table_category")))}</strong> '
                             f'({roi.get("table_low_min_pct")}/{roi.get("table_mid_min_pct")}%)' if lf.get("applied") else ', not binding'))
        def _pct(v):
            return f"{v:.1f}" if isinstance(v, (int, float)) else str(v)
        roofline_card = f"""
<div class="card">
  <div style="font-size:13px; color:var(--muted);">
    Roofline: <strong style="color:#fff;">{html.escape(roofline.get("bound", "?"))}-bound</strong>
    · roofline_ms={roofline.get("roofline_ms", 0):.4f}{basis_text}{floor_text}
    · ROI category: <strong style="color:#fff;">{html.escape(roi.get("category", "?"))}</strong>
    (a node's roofline_pct &gt;= {_pct(roi.get("low_min_pct"))}% is <span style="color:{ROI_TIER_COLORS['low']}">low ROI</span>,
    &gt;= {_pct(roi.get("mid_min_pct"))}% is <span style="color:{ROI_TIER_COLORS['mid']}">mid ROI</span>,
    below that is <span style="color:{ROI_TIER_COLORS['high']}">high ROI</span> — report-only, never shown to design_agent)
  </div>
</div>"""

    if start_ref:
        bits = []
        if isinstance(start_ref.get("latency_ms"), (int, float)):
            bits.append(f"start kernel {start_ref['latency_ms']:.4f} ms")
        else:
            bits.append("start kernel not measured (port not verified)")
        if isinstance(start_ref.get("chain_latency_ms"), (int, float)):
            bits.append(f"stage chain {start_ref['chain_latency_ms']:.4f} ms")
        if start_ref.get("port_node_id") is not None:
            bits.append(f"ported by node {start_ref['port_node_id']}")
        roofline_card = f"""
<div class="card">
  <div style="font-size:13px; color:var(--muted);">
    Comparison object: <strong style="color:#fff;">the start kernel</strong> ({html.escape(str(start_ref.get("source_path") or "?"))})
    · {html.escape(" · ".join(bits))}
    — every gate and "x start" number is over it; "x chain" is the second yardstick
  </div>
</div>""" + roofline_card

    ledger_section = ""
    ledger_table = render_ledger_table(ledger)
    if ledger_table:
        ledger_section = f"""
<h2>3. Structural-direction ledger</h2>
{ledger_table}"""

    html_out = TEMPLATE.format(
        run_id=html.escape(run_id),
        summary_line=html.escape(summary_line),
        tree_svg=tree_svg,
        flow_html=flow_html,
        run_dir=html.escape(run_dir),
        roofline_card=roofline_card,
        ledger_section=ledger_section,
        profiling_card=profiling_card,
        run_checks_card=run_checks_card,
    )

    out_path = os.path.join(run_dir, "report.html")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html_out)
    print(f"wrote {out_path} ({len(html_out)} bytes, {len(nodes)} nodes, {len(per_node)} attempts)")


if __name__ == "__main__":
    main()
