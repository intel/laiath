#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Total injection budget: sums the `additionalContext` of every hook that injects at session or subagent start
and compares it with `.claude/hooks/injection-budget.json` (design: docs/harness/hook-injection-methodology.md
section 4).

Fails on: a total over its cap; a hook over its own `max_chars`; a drop marker with no restore pointer; a hook
registered in settings.json for SessionStart, SubagentStart, UserPromptSubmit or PostToolUse that is in neither
`hooks` nor `non_injecting` (unregistered injector); a manifest entry that settings.json does not register
(stale entry, or events that differ); an always-loaded file over its char cap; totals changed with no matching
`changelog` entry. The `targets` field is printed and never fails.

The numbers are fixture values (a floor): live hooks that read git or ledger state add more.

Spawn bound: `measure` runs at most 4 start types x 3 task states x the SessionStart hooks of one matcher, plus
3 task states x 3 agent types x 2 fires x the SubagentStart hooks; every loop is over a fixed tuple, each hook
process is capped by a 60 s timeout, and nothing re-invokes this file.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file core_gates/test_injection_budget.py
    python3 .claude/hooks/tests/core_gates/test_injection_budget.py --measure   # print raw numbers as JSON
"""
from __future__ import annotations

import copy
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402
from test_session_start_size import DROPPED_MARK, _tree, _typed, hook_path  # noqa: E402

MANIFEST_PATH = os.path.join(HOOKS_DIR, "injection-budget.json")
SETTINGS_PATH = os.path.join(REPO_ROOT, ".claude", "settings.json")
WATCHED_EVENTS = ("SessionStart", "SubagentStart", "UserPromptSubmit", "PostToolUse")
START_TYPES = ("startup", "resume", "clear", "compact")
SUBAGENT_TYPES = ("plan", "implement", "runner")
TASK_STATES = (None, "model-enable", "debug")
DROP_MARKERS = ("[injection] dropped", DROPPED_MARK, "[session-start] section dropped:")
SID010_LIMIT = 8500


# ---- registrations (settings.json) ----------------------------------------------------------------------------

def load_registrations(settings_path: str = SETTINGS_PATH):
    """Return (by_hook, ordered): by_hook = {hook: {event: sorted matchers}}, ordered = {(event, matcher): [(hook, flags)]}."""
    with open(settings_path, encoding="utf-8") as fh:
        hooks = json.load(fh).get("hooks", {})
    by_hook: dict = {}
    ordered: dict = {}
    for event in WATCHED_EVENTS:
        for group in hooks.get(event, []):
            matcher = group.get("matcher") or "*"
            for h in group.get("hooks", []):
                args = h.get("args") or []
                scripts = [a for a in args if a.endswith(".py")]
                if not scripts:
                    continue
                name = os.path.basename(scripts[-1])
                flags = [a for a in args[: args.index(scripts[-1])] if a.startswith("-")]
                by_hook.setdefault(name, {}).setdefault(event, set()).add(matcher)
                ordered.setdefault((event, matcher), []).append((name, flags))
    return {k: {e: sorted(m) for e, m in v.items()} for k, v in by_hook.items()}, ordered


# ---- measurement on a fixture tree -----------------------------------------------------------------------------

def _prepare_root(tmp: str, state, hook_names) -> str:
    root = _tree(tmp)
    dst = os.path.dirname(hook_path(root, "x"))
    for fname in sorted(os.listdir(HOOKS_DIR)):
        src = os.path.join(HOOKS_DIR, fname)
        wanted = fname in hook_names or fname.startswith("_") or fname.endswith(".json")
        if wanted and os.path.isfile(src) and not os.path.exists(os.path.join(dst, fname)):
            shutil.copy2(src, dst)
    if state:
        _typed(root, state)
    return root


def _fire(root: str, hook: str, flags, payload: dict):
    """Run one hook; return (additionalContext, status) with status ok / err / missing."""
    path = hook_path(root, hook)
    if not os.path.isfile(path):
        return "", "missing"
    env = os.environ.copy()
    for k in ("CLAUDE_NON_INTERACTIVE", "OPENCODE_NON_INTERACTIVE"):
        env.pop(k, None)
    env["LAIATH_HEADLESS_GOAL"] = "1"
    env["CLAUDE_PROJECT_DIR"] = root
    payload = dict(payload, cwd=root)
    try:
        r = subprocess.run(
            [sys.executable, *flags, path], input=json.dumps(payload), capture_output=True, text=True,
            encoding="utf-8", env=env, cwd=root, timeout=60,
        )
    except subprocess.TimeoutExpired:
        return "", "err"
    if r.returncode != 0:
        return "", "err"
    if not r.stdout.strip():
        return "", "ok"
    try:
        out = json.loads(r.stdout)
        return str((out.get("hookSpecificOutput") or {}).get("additionalContext") or ""), "ok"
    except (ValueError, AttributeError):
        return "", "err"


def measure(manifest: dict, ordered: dict) -> dict:
    """Fire every SessionStart/SubagentStart hook on fixtures; return totals, per-hook maxima, outputs, errors."""
    skip = set(manifest.get("non_injecting", []))
    names = {n for (_, _), lst in ordered.items() for n, _ in lst} - skip
    totals: dict = {}
    hook_max: dict = {}
    outputs: list = []
    errors: set = set()

    def fire(root, hook, flags, payload, acc):
        text, status = _fire(root, hook, flags, payload)
        if status != "ok":
            errors.add(f"{hook}:{status}")
        hook_max[hook] = max(hook_max.get(hook, 0), len(text))
        if text:
            outputs.append((hook, text))
        acc[hook] = len(text)

    scratch = os.path.join(REPO_ROOT, ".laiath", "tmp")
    os.makedirs(scratch, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        for si, state in enumerate(TASK_STATES):
            sdir = os.path.join(tmp, f"s{si}")
            os.makedirs(sdir)
            root = _prepare_root(sdir, state, names)
            for start in START_TYPES:
                acc: dict = {}
                for hook, flags in ordered.get(("SessionStart", start), []):
                    if hook in skip:
                        continue
                    fire(root, hook, flags, {"hook_event_name": "SessionStart", "source": start,
                                             "session_id": f"{si}-{start}"}, acc)
                totals[start] = max(totals.get(start, 0), sum(acc.values()))
            for agent in SUBAGENT_TYPES:
                for fire_no, label in enumerate(("subagent-first", "subagent-next")):
                    acc = {}
                    for hook, flags in ordered.get(("SubagentStart", "*"), []):
                        if hook in skip:
                            continue
                        fire(root, hook, flags, {"hook_event_name": "SubagentStart", "agent_type": agent,
                                                 "agent_id": f"a-{agent}-{fire_no}", "session_id": f"{si}-{agent}"}, acc)
                    totals[label] = max(totals.get(label, 0), sum(acc.values()))
    return {"totals": totals, "hook_max": hook_max, "outputs": outputs, "errors": sorted(errors)}


def _has_paths_frontmatter(text: str) -> bool:
    """True when the file opens with a YAML frontmatter block that has a `paths:` key (loaded only on a matching path)."""
    if not text.startswith("---"):
        return False
    end = text.find("\n---", 3)
    return end > 0 and re.search(r"(?m)^paths:", text[:end]) is not None


def _rules_files() -> list:
    return [os.path.relpath(p, REPO_ROOT).replace(os.sep, "/")
            for p in sorted(glob.glob(os.path.join(REPO_ROOT, ".claude", "rules", "*.md")))]


def always_loaded_sizes(manifest: dict) -> dict:
    """Chars of each always-loaded file: the listed files plus every rules file without `paths:` frontmatter."""
    sizes = {}
    scoped = {e["file"] for e in manifest.get("path_scoped", {}).get("files", [])}
    names = [e["file"] for e in manifest["always_loaded"]["files"]] + _rules_files()
    for rel in names:
        p = os.path.join(REPO_ROOT, rel)
        if os.path.isfile(p):
            with open(p, encoding="utf-8") as fh:
                text = fh.read()
            if rel in scoped or (rel.startswith(".claude/rules/") and _has_paths_frontmatter(text)):
                continue
            sizes[rel] = len(text)
    return sizes


def path_scoped_sizes() -> dict:
    """Chars of each rules file whose frontmatter has `paths:` (loaded only when a matching file is read or edited)."""
    sizes = {}
    for rel in _rules_files():
        with open(os.path.join(REPO_ROOT, rel), encoding="utf-8") as fh:
            text = fh.read()
        if _has_paths_frontmatter(text):
            sizes[rel] = len(text)
    return sizes


# ---- checks (pure: take data, return failure strings) --------------------------------------------------------

def marker_failures(outputs) -> list:
    """A drop marker needs a restore pointer (a backticked command or a Read/See instruction) on its line or the next."""
    bad = []
    for hook, text in outputs:
        lines = text.splitlines()
        for i, line in enumerate(lines):
            for m in DROP_MARKERS:
                if m in line:
                    tail = line.split(m, 1)[1]
                    nxt = next((x for x in lines[i + 1:] if x.strip()), "")
                    if not re.search(r"`[^`]+`|\bRead\b|\bRun\b", tail + "\n" + nxt):
                        bad.append(f"drop marker without restore pointer in {hook}: {line.strip()[:100]}")
    return bad


def evaluate(manifest: dict, by_hook: dict, meas: dict, sizes: dict, scoped_sizes: dict | None = None):
    """Return (failures, table_rows). `sizes` holds the always-loaded files, `scoped_sizes` the path-scoped rules files."""
    fails: list = []
    rows: list = []
    injecting = {h["hook"]: h for h in manifest["hooks"]}
    non_inj = set(manifest["non_injecting"])
    for key, allowed in manifest["totals"].items():
        got = meas["totals"].get(key, 0)
        rows.append((f"total {key}", got, allowed))
        if got > allowed:
            fails.append(f"total {key}: measured {got} > allowed {allowed}")
    for key in meas["totals"]:
        if key not in manifest["totals"]:
            fails.append(f"total {key} measured but has no cap in the manifest")
    for name, entry in injecting.items():
        cap = entry["max_chars"]
        if cap > SID010_LIMIT:
            fails.append(f"hook {name}: max_chars {cap} above the {SID010_LIMIT} per-output limit")
        if name in meas["hook_max"]:
            got = meas["hook_max"][name]
            rows.append((f"hook {name}", got, cap))
            if got > cap:
                fails.append(f"hook {name}: measured {got} > max_chars {cap}")
    fails += marker_failures(meas["outputs"])
    for name in sorted(by_hook):
        if name not in injecting and name not in non_inj:
            fails.append(f"unregistered injector: {name} is in settings.json ({', '.join(sorted(by_hook[name]))}) "
                         "but in neither `hooks` nor `non_injecting` of the manifest")
    for name in sorted(set(injecting) | non_inj):
        if name not in by_hook:
            fails.append(f"stale manifest entry: {name} is not registered in settings.json")
    for name, entry in injecting.items():
        if name in by_hook and entry["events"] != by_hook[name]:
            fails.append(f"hook {name}: manifest events {entry['events']} differ from settings.json {by_hook[name]}")
    al = manifest["always_loaded"]
    total = 0
    listed = {e["file"] for e in al["files"]}
    for e in al["files"]:
        got = sizes.get(e["file"])
        if got is None:
            fails.append(f"always-loaded file missing: {e['file']}")
            continue
        total += got
        rows.append((f"file {e['file']}", got, e["max_chars"]))
        if got > e["max_chars"]:
            fails.append(f"always-loaded {e['file']}: {got} chars > cap {e['max_chars']}")
    for rel in sizes:
        if rel not in listed:
            fails.append(f"always-loaded file not in the manifest: {rel}")
    scoped_listed = {e["file"]: e["max_chars"] for e in manifest.get("path_scoped", {}).get("files", [])}
    for rel, got in (scoped_sizes or {}).items():
        if rel not in scoped_listed:
            fails.append(f"path-scoped rules file not in the manifest: {rel}")
            continue
        rows.append((f"scoped {rel}", got, scoped_listed[rel]))
        if got > scoped_listed[rel]:
            fails.append(f"path-scoped {rel}: {got} chars > cap {scoped_listed[rel]}")
    for rel in scoped_listed:
        if scoped_sizes is not None and rel not in scoped_sizes:
            fails.append(f"path-scoped file missing or without `paths:` frontmatter: {rel}")
    rows.append(("always-loaded total", total, al["total_max_chars"]))
    if total > al["total_max_chars"]:
        fails.append(f"always-loaded total {total} > {al['total_max_chars']}")
    last = (manifest.get("changelog") or [{}])[-1]
    if last.get("totals") != manifest["totals"] or last.get("always_loaded_total") != al["total_max_chars"]:
        fails.append("totals differ from the last changelog entry: a raise needs a new changelog entry with the new numbers")
    return fails, rows


def _print_table(rows, targets) -> None:
    print("\n  {:<58} {:>9} {:>9}".format("injection budget row", "measured", "allowed"))
    for name, got, cap in rows:
        print("  {:<58} {:>9} {:>9}".format(name[:58], got, cap))
    print(f"  targets (informational, never failing): {json.dumps(targets)}")


# ---- tests ---------------------------------------------------------------------------------------------------------

def _load_manifest() -> dict:
    with open(MANIFEST_PATH, encoding="utf-8") as fh:
        return json.load(fh)


class InjectionBudget(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = _load_manifest()
        cls.by_hook, ordered = load_registrations()
        cls.meas = measure(cls.manifest, ordered)
        cls.sizes = always_loaded_sizes(cls.manifest)
        cls.scoped = path_scoped_sizes()

    def _fails(self, manifest=None, by_hook=None, meas=None, sizes=None, scoped=None):
        return evaluate(manifest or self.manifest, by_hook or self.by_hook, meas or self.meas, sizes or self.sizes,
                        self.scoped if scoped is None else scoped)[0]

    def test_manifest_matches_measurement_and_settings(self):
        fails, rows = evaluate(self.manifest, self.by_hook, self.meas, self.sizes, self.scoped)
        _print_table(rows, self.manifest.get("targets", {}))
        self.assertEqual(fails, [], "\n".join(fails))

    def test_measurement_is_not_vacuous(self):
        self.assertGreater(self.meas["totals"]["startup"], 1000)
        self.assertGreater(self.meas["totals"]["subagent-first"], 500)

    # positive controls: each failure rule must fire on a mutated input
    def test_control_total_over_cap_fails(self):
        m = copy.deepcopy(self.manifest)
        m["totals"]["startup"] = self.meas["totals"]["startup"] - 1
        self.assertTrue(any(f.startswith("total startup") for f in self._fails(manifest=m)))

    def test_control_hook_over_own_cap_fails(self):
        m = copy.deepcopy(self.manifest)
        name = max(self.meas["hook_max"], key=self.meas["hook_max"].get)
        for h in m["hooks"]:
            if h["hook"] == name:
                h["max_chars"] = self.meas["hook_max"][name] - 1
        self.assertTrue(any(f.startswith(f"hook {name}: measured") for f in self._fails(manifest=m)))

    def test_control_drop_marker_without_pointer_fails(self):
        bad = [("x.py", f"<a>\n{DROPPED_MARK} 5 bytes were dropped.\n</a>")]
        good = [("x.py", f"<a>\n{DROPPED_MARK} 5 bytes. Run `python .laiath/scripts/get_context.py`.\n</a>")]
        self.assertTrue(marker_failures(bad))
        self.assertEqual(marker_failures(good), [])
        mm = dict(self.meas, outputs=bad)
        self.assertTrue(any("restore pointer" in f for f in self._fails(meas=mm)))

    def test_control_unregistered_injector_fails(self):
        by = dict(self.by_hook, **{"brand-new-injector.py": {"SessionStart": ["startup"]}})
        self.assertTrue(any("unregistered injector: brand-new-injector.py" in f for f in self._fails(by_hook=by)))

    def test_control_stale_entry_fails(self):
        m = copy.deepcopy(self.manifest)
        m["hooks"].append(dict(m["hooks"][0], hook="gone-hook.py"))
        self.assertTrue(any("stale manifest entry: gone-hook.py" in f for f in self._fails(manifest=m)))

    def test_control_events_mismatch_fails(self):
        m = copy.deepcopy(self.manifest)
        m["hooks"][0]["events"] = {"SessionStart": ["nope"]}
        self.assertTrue(any("differ from settings.json" in f for f in self._fails(manifest=m)))

    def test_control_always_loaded_over_cap_fails(self):
        m = copy.deepcopy(self.manifest)
        m["always_loaded"]["files"][0]["max_chars"] = self.sizes[m["always_loaded"]["files"][0]["file"]] - 1
        self.assertTrue(any(f.startswith("always-loaded") for f in self._fails(manifest=m)))

    def test_control_unlisted_rules_file_fails(self):
        s = dict(self.sizes, **{".claude/rules/new-rule.md": 10})
        self.assertTrue(any("not in the manifest: .claude/rules/new-rule.md" in f for f in self._fails(sizes=s)))

    def test_path_scoped_rule_is_listed_and_capped(self):
        # a rules file with `paths:` frontmatter passes when listed in `path_scoped`, fails when unlisted or over its cap
        s = dict(self.scoped, **{".claude/rules/new-scoped.md": 10})
        self.assertTrue(any("path-scoped rules file not in the manifest: .claude/rules/new-scoped.md" in f
                            for f in self._fails(scoped=s)))
        m = copy.deepcopy(self.manifest)
        m["path_scoped"]["files"].append({"file": ".claude/rules/new-scoped.md", "max_chars": 20})
        s = dict(self.scoped, **{".claude/rules/new-scoped.md": 10})
        self.assertEqual([f for f in self._fails(manifest=m, scoped=s) if "new-scoped" in f], [])
        m["path_scoped"]["files"][-1]["max_chars"] = 5
        self.assertTrue(any("path-scoped .claude/rules/new-scoped.md" in f for f in self._fails(manifest=m, scoped=s)))

    def test_rules_file_without_paths_is_always_loaded(self):
        self.assertFalse(_has_paths_frontmatter("# Title\n\nbody paths: x\n"))
        self.assertTrue(_has_paths_frontmatter('---\npaths:\n  - "a"\n---\n\n# T\n'))
        for rel in self.scoped:
            self.assertNotIn(rel, self.sizes)

    def test_control_raise_without_changelog_fails(self):
        m = copy.deepcopy(self.manifest)
        m["totals"]["startup"] += 500
        self.assertTrue(any("changelog" in f for f in self._fails(manifest=m)))


if __name__ == "__main__":
    if "--measure" in sys.argv:
        man = _load_manifest() if os.path.isfile(MANIFEST_PATH) else {"non_injecting": [], "always_loaded": {"files": []}}
        by, ordr = load_registrations()
        res = measure(man, ordr)
        base = [f for f in ("CLAUDE.md", "AGENTS.md")] + sorted(
            os.path.relpath(p, REPO_ROOT).replace(os.sep, "/") for p in glob.glob(os.path.join(REPO_ROOT, ".claude", "rules", "*.md")))
        sizes = {}
        for rel in base:
            with open(os.path.join(REPO_ROOT, rel), encoding="utf-8") as fh:
                sizes[rel] = len(fh.read())
        print(json.dumps({"totals": res["totals"], "hook_max": res["hook_max"], "errors": res["errors"],
                          "registrations": by, "always": sizes}, indent=1, sort_keys=True))
        sys.exit(0)
    unittest.main()
