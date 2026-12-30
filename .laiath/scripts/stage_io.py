#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Stage input/output standards (C-18, D72/D73): `.laiath/stage-io.json` rows
{stage, applies, consumes[], produces[]}, each {id, check}; every predicate delegates to an existing
validator (argv template) or to a `@builtin` that reads one recorded file.

CLI: stage_io.py check <stage> <task-dir> [--kind consumes|produces|all] [--flag-only]
     stage_io.py order [--brief]     (every stage in file order: `<stage> <title> -> <hint>`)
     stage_io.py order --ids         (one line: stage ids + titles and the pointer to `order --brief`; the SessionStart hint)
     stage_io.py order --user-confirm  (the steps only the user performs: `USER-CONFIRM <id> <stage> <text> | <escalation form>`)
     stage_io.py next <task-dir>     (`STAGE-IO next: <stage> <title> -> <hint>` + its missing rows, exit 0)
Lines: `STAGE-IO <stage> <consumes|produces> <id> ok|missing: <why>`.
Exit 1 when any checked predicate is missing; --flag-only prints the same lines and always exits 0.
Default --kind is consumes (the refusal side); stage-exit calls check_stage(.., ("produces",)).
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
SCHEMA = "laiath.stage-io/v1"
TABLE = SCRIPTS_DIR.parent / "stage-io.json"
import oneapi_env  # noqa: E402
from task_types import LIGHT, TYPES as TASK_TYPES  # noqa: E402  (single list, no second copy)
SUBPROCESS_TIMEOUT = 300


def _rj(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def load_table(path: Path = TABLE) -> dict:
    t = _rj(path)
    if t.get("schema") != SCHEMA:
        raise SystemExit(f"stage_io: {path} schema must be {SCHEMA}")
    return t


def find_root(task_dir: Path) -> Path:
    for d in (task_dir, *task_dir.parents):
        if (d / ".laiath").is_dir():
            return d
    return SCRIPTS_DIR.parents[1]


PATH_HANDOFF = "path-handoff.json"
PATH_SCHEMA = "laiath.path-handoff/v1"
FINISHED = ("completed", "done", "skipped")


class Ctx:
    def __init__(self, task_dir, perf_dir=None):
        import task_types
        self.task_dir = Path(task_dir).resolve()
        self.root = find_root(self.task_dir)
        try:
            self.td = _rj(self.task_dir / "task.json")
        except (OSError, ValueError):
            self.td = {}
        meta = self.td.get("meta") if isinstance(self.td.get("meta"), dict) else {}
        self.stage_id = meta.get("stage_id")
        self.stage_child = bool(self.td.get("parent") and self.stage_id)
        # path mode: not a stage child and path-handoff.json exists; stage_id / session come from the cursor entry
        self.path_mode = (not self.stage_child) and (self.task_dir / PATH_HANDOFF).is_file()
        if self.path_mode:
            cur = task_types.path_cursor(self.task_dir)
            self.stage_id = cur[0] if cur else None
        self.session = task_types.session_of(self.task_dir) or "legacy"
        self._perf_dir = Path(perf_dir) if perf_dir else None
        self.parent = (self.task_dir.parent / self.td["parent"]) if self.stage_child else self.task_dir
        try:
            self.scope = _rj(self.parent / "scope" / "scope.json")
        except (OSError, ValueError):
            self.scope = {}

    def task_rel(self) -> str:
        """Repo-relative task dir (the form the scripts named in a hint accept); the absolute path when outside the root."""
        try:
            return self.task_dir.relative_to(self.root).as_posix()
        except ValueError:
            return str(self.task_dir)

    def roadmap(self) -> list:
        return [s for s in self.scope.get("roadmap") or [] if isinstance(s, dict)]

    def platform_id(self) -> str:
        for p in self.scope.get("platforms") or []:
            if isinstance(p, dict) and p.get("id"):
                return str(p["id"])
        for p in self.platforms_input():
            if p.get("id"):
                return str(p["id"])
        return ""

    def platforms_input(self) -> list:
        try:
            d = _rj(self.task_dir / "platforms-input.json")
        except (OSError, ValueError):
            return []
        return [p for p in d if isinstance(p, dict)] if isinstance(d, list) else []

    def handoff_file(self) -> Path:
        """`path-handoff.json` of the task in path mode, else the parent's `handoff.json`."""
        return self.task_dir / PATH_HANDOFF if self.path_mode else self.parent / "handoff.json"

    def perf_dir(self) -> Path:
        """Where the perf files live: the explicit argument, else `paths/<cursor stage>` in a path perf session, else the task."""
        if self._perf_dir is not None:
            return self._perf_dir
        if self.path_mode and self.session == "perf" and self.stage_id:
            return self.task_dir / "paths" / str(self.stage_id)
        return self.task_dir

    def subst(self, s: str) -> str:
        return (s.replace("{py}", sys.executable).replace("{scripts}", str(SCRIPTS_DIR))
                .replace("{root}", str(self.root)).replace("{task_dir}", str(self.task_dir))
                .replace("{perf_dir}", str(self.perf_dir()))
                .replace("{parent}", str(self.parent)).replace("{platform_id}", self.platform_id()))

    def in_pipeline(self, pipelines: list) -> bool:
        import task_types
        meta = self.td.get("meta") if isinstance(self.td.get("meta"), dict) else {}
        return task_types.pipeline(meta.get("task_type")) in pipelines

    def applies(self, how: str) -> bool:
        if how == "stage-child":
            return self.stage_child
        if how in ("epic-parent", "headless-merge"):
            import task_types
            if self.stage_child or self.path_mode or task_types.chosen_mode(self.task_dir) != "epic":
                return False
            return task_types.headless() == (how == "headless-merge")
        if how == "scope-path":
            import task_types
            return (not self.stage_child and not self.path_mode
                    and any("path" in s for s in self.roadmap())
                    and task_types.chosen_mode(self.task_dir) == "scope"
                    and not (self.task_dir / "session-merge.json").exists())
        if how == "path-mode":
            return self.path_mode
        return True


# --------------------------------------------------------------------------- builtins

def _exists(c, a):
    p = Path(a[0])
    return (p.exists(), f"{p.name} not found")


def _task_input(c, a):
    ok = any((c.task_dir / n).is_file() for n in ("prd.md", "scope/request.md"))
    return ok, "no prd.md or scope/request.md"


def _task_type(c, a):
    t = (c.td.get("meta") or {}).get("task_type") if isinstance(c.td.get("meta"), dict) else None
    return t in TASK_TYPES, f"meta.task_type {t!r} not in {TASK_TYPES}"


def _task_type_fits_input(c, a):
    t = (c.td.get("meta") or {}).get("task_type") if isinstance(c.td.get("meta"), dict) else None
    if t not in TASK_TYPES or t not in LIGHT:
        return True, ""
    import scope_validate
    return not scope_validate.gguf_task(c.task_dir), f"task type {t} is light but the input names a GGUF model"


def _platforms_row(c, a):
    rows = c.platforms_input() or [p for p in c.scope.get("platforms") or [] if isinstance(p, dict)]
    ok = any(p.get("id") and p.get("os") for p in rows)
    return ok, "platforms-input.json / scope.json platforms[] has no row with id and os"


def _platforms_input_ok(c, a):
    try:
        d = _rj(c.task_dir / "platforms-input.json")
    except (OSError, ValueError):
        return False, "platforms-input.json missing or unreadable"
    if not isinstance(d, list) or not d:
        return False, "platforms-input.json must be a non-empty array"
    for i, r in enumerate(d):
        if not isinstance(r, dict) or not r.get("id") or not r.get("os"):
            return False, f"row {i} lacks id or os"
        et = r.get("exec_target")
        if not isinstance(et, dict) or not et.get("kind") or not et.get("ref"):
            return False, f"row {i} lacks exec_target kind and ref"
        if r.get("source") not in ("user", "tool"):
            return False, f"row {i} source must be user or tool (use platform_measure.py declare)"
        if r.get("source") == "user":
            if not r.get("user_quote"):
                return False, f"row {i} source user needs user_quote"
            bad = [k for k in r if k in ("memory_gb", "eu_count") or str(k).startswith("bandwidth")]
            if bad:
                return False, f"row {i} source user must not carry measured key {bad[0]}"
        # windows and linux rows need a measured profile file (platform_profile.py measure handles both); S7 _profile_trusted still checks trust
        if str(r["os"]).lower() in ("windows", "linux") and not (c.root / ".laiath" / "platforms" / f"{r['id']}.json").is_file():
            os_name = str(r["os"]).lower()
            path_line = f"; on Linux {oneapi_env.ONEAPI_HINT}" if os_name == "linux" else ""
            import platform_measure
            note = platform_measure.measure_marker_note(c.root / ".laiath" / "platforms", r["id"])
            if note.startswith("measure in flight"):
                return False, f"row {i} id {r['id']} has no profile file in .laiath/platforms/ yet: {note}"
            stale = f"{note}; " if note else ""
            return False, (f"row {i} id {r['id']} has no profile file in .laiath/platforms/ "
                           f"({stale}run platform_profile.py measure --id {r['id']} --kind iGFX|dGFX --exec-target <spec> --os {os_name}; "
                           f"it runs several minutes, probes build with a 1800 s limit: run it with the Bash tool's run_in_background option, never nohup, setsid or a trailing &{path_line})")
    return True, ""


def _host_ready_ok(c, a):
    meta = c.td.get("meta") if isinstance(c.td.get("meta"), dict) else {}
    if meta.get("workflow") == "research":
        return True, ""
    p = c.task_dir / "host-ready.json"
    if meta.get("task_type") in LIGHT and not p.exists():
        return True, ""  # light task that uses no box
    fix = f"run python .laiath/scripts/host_ready.py check --task {c.task_rel()}"
    try:
        d = _rj(p)
    except (OSError, ValueError):
        return False, f"host-ready.json missing or unreadable ({fix})"
    if not isinstance(d, dict) or d.get("schema") != "laiath.host-ready/v1":
        return False, f"host-ready.json schema must be laiath.host-ready/v1 ({fix})"
    if not isinstance(d.get("items"), list) or not d["items"]:
        return False, f"host-ready.json items must be a non-empty list ({fix})"
    if all(isinstance(i, dict) and i.get("status") == "unknown" for i in d["items"]):
        return False, ("host-ready.json checked nothing: every item is unknown, which is what a run with no target box "
                       f"records; {fix} --exec <target>, or delete host-ready.json when this task uses no box")
    return True, ""


def _profile_trusted(c, a):
    pid = a[0] if a else ""
    if not pid:
        return False, "no platform id in scope.json platforms[]"
    p = c.root / ".laiath" / "platforms" / f"{pid}.json"
    try:
        d = _rj(p)
    except (OSError, ValueError):
        return False, f"{p.name} missing or unreadable"
    ok = d.get("trusted") is True and bool(d.get("confirmed_by") or d.get("confirmed_at"))
    return ok, f"{p.name} is not trusted and confirmed"


def _heavy_input(c, a):
    t = (c.td.get("meta") or {}).get("task_type") if isinstance(c.td.get("meta"), dict) else None
    if t in LIGHT:
        return False, f"task type {t} is light (no analysis stage)"
    intake = c.task_dir / "intake.json"
    subj = c.scope.get("capabilities_subject") or {}
    if intake.is_file() or subj.get("kind") == "feature" or c.scope.get("capabilities"):
        return True, ""
    return False, "no intake.json, feature subject or capability rows"


def _analysis_outputs(c, a):
    intake = c.task_dir / "intake.json"
    if intake.is_file():
        try:
            g = _rj(intake).get("gguf_path")
        except (OSError, ValueError):
            g = None
        if g:
            import scope_validate
            miss = scope_validate.gguf_analysis_findings(c.task_dir)
            if miss:
                return False, miss[0]
        if g and Path(g).is_file():
            cp = subprocess.run([sys.executable, str(SCRIPTS_DIR / "capability_probe.py"), g],
                                capture_output=True, text=True, timeout=SUBPROCESS_TIMEOUT)
            return cp.returncode == 0, f"capability_probe.py exit {cp.returncode}"
    concl = c.scope.get("conclusions") if isinstance(c.scope.get("conclusions"), dict) else {}
    if concl.get("reference") or c.scope.get("reference_findings") or c.scope.get("capabilities"):
        return True, ""
    return False, "no probe rows, reference conclusion or capability rows"


def _roadmap_confirmed(c, a):
    import task_types
    if task_types.headless():
        return True, ""
    rc = None
    for f in (c.parent / "handoff.json", c.task_dir / PATH_HANDOFF):
        try:
            d = _rj(f)
        except (OSError, ValueError):
            continue
        rc = rc or (d.get("roadmap_confirmed") if isinstance(d, dict) else None)
    return bool(rc), "neither handoff.json nor path-handoff.json has roadmap_confirmed"


def _stage_children(c, a):
    try:
        h = _rj(c.parent / "handoff.json")
    except (OSError, ValueError):
        return False, "handoff.json missing"
    n = len(c.roadmap())
    if _v2(h):
        ents = [e for e in h.get("stages") or [] if isinstance(e, dict)]
        ids = [s.get("id") for s in c.roadmap()]
        ok = n > 0 and {e.get("stage") for e in ents} == set(ids) and all(
            sum(1 for e in ents if e.get("stage") == i) == 2 for i in ids)
        return ok, "handoff stages do not match the roadmap (v2: exactly 2 session entries per stage)"
    return n > 0 and len(h.get("stages") or []) == n, "handoff stages do not match the roadmap"


def _v2(h) -> bool:
    return isinstance(h, dict) and str(h.get("schema", "")).endswith("/v2")


def _v2_prior(c):
    """-> (kind, entry): `parent` for the first quality session, `entry` with the entry this session waits for."""
    try:
        h = _rj(c.parent / "handoff.json")
    except (OSError, ValueError):
        return "nohandoff", None
    ents = [e for e in h.get("stages") or [] if isinstance(e, dict)]
    if c.session == "perf":
        want = (c.stage_id, "quality")
    else:
        ids = [s.get("id") for s in c.roadmap()]
        i = ids.index(c.stage_id) if c.stage_id in ids else -1
        if i <= 0:
            return "parent", None
        want = (ids[i - 1], "perf")
    hit = [e for e in ents if (e.get("stage"), e.get("session")) == want]
    return ("entry", hit[0]) if hit else ("noentry", want)


def _nonempty(x) -> bool:
    return isinstance(x, str) and bool(x)


def _meta_base(d):
    try:
        return (_rj(Path(d) / "task.json").get("meta") or {}).get("base_commit")
    except (OSError, ValueError):
        return None


def _v2_session_handoff(c):
    if c.path_mode or c.session not in ("quality", "perf"):
        return None
    try:
        h = _rj(c.parent / "handoff.json")
    except (OSError, ValueError):
        return None
    return h if _v2(h) else None


def _base_commit(c, a):
    if _v2_session_handoff(c) is not None:
        kind, e = _v2_prior(c)
        if kind == "parent":
            want, src = _meta_base(c.parent), "the parent meta.base_commit"
        elif kind == "entry":
            want, src = e.get("commit"), f"the {e.get('stage')}/{e.get('session')} entry commit"
        else:
            return False, "no preceding handoff entry"
        own = _meta_base(c.task_dir)
        if not (_nonempty(want) and _nonempty(own)):
            return False, f"{src} or the stage task meta.base_commit is empty"
        return own == want, f"meta.base_commit {own} differs from {src} {want}"
    for d in (c.task_dir, c.parent):
        try:
            bc = (_rj(d / "task.json").get("meta") or {}).get("base_commit")
        except (OSError, ValueError):
            bc = None
        if isinstance(bc, str) and bc:
            return True, ""
    return False, "no meta.base_commit on the stage task or the parent"


def _path_entries(c):
    try:
        h = _rj(c.handoff_file())
    except (OSError, ValueError):
        return None
    return [e for e in h.get("stages") or [] if isinstance(e, dict)] if isinstance(h, dict) else None


def _path_cursor_idx(c, ents):
    return next((i for i, e in enumerate(ents) if e.get("status") not in FINISHED and not e.get("skip")), None)


def _path_prior(c):
    ents = _path_entries(c)
    if ents is None:
        return False, "path-handoff.json missing or unreadable"
    i = _path_cursor_idx(c, ents)
    if i is None:
        return True, ""  # PATH-DONE: nothing is pending
    bad = [f"{e.get('stage')}/{e.get('session')} is {e.get('status')}" for e in ents[:i] if e.get("status") not in FINISHED]
    return not bad, f"path-handoff entry {bad[0] if bad else ''} before the cursor, not finished"


def _path_session_start(c, a):
    """The cursor entry has `start.head` and it is an ancestor of HEAD (R2-ORDER, RT-35)."""
    ents = _path_entries(c)
    if ents is None:
        return False, "path-handoff.json missing or unreadable"
    i = _path_cursor_idx(c, ents)
    if i is None:
        return True, ""
    e = ents[i]
    st = e.get("start") if isinstance(e.get("start"), dict) else {}
    head = st.get("head")
    tag = f"{e.get('stage')}/{e.get('session')}"
    if not _nonempty(head):
        return False, f"path-handoff entry {tag} has no start.head"
    # HEAD is the task's code worktree (task.json meta.worktree.path, written by worktree_create.py) when it exists:
    # through the worktree's tasks symlink c.root is the primary checkout, whose HEAD is another branch.
    wt = (c.td.get("meta") or {}).get("worktree") if isinstance(c.td.get("meta"), dict) else None
    wt_path = wt.get("path") if isinstance(wt, dict) else None
    git_dir = Path(wt_path) if isinstance(wt_path, str) and wt_path.strip() and Path(wt_path).is_dir() else c.root
    try:
        cp = subprocess.run(["git", "-C", str(git_dir), "merge-base", "--is-ancestor", head, "HEAD"],
                            capture_output=True, text=True, timeout=SUBPROCESS_TIMEOUT)
    except (OSError, subprocess.TimeoutExpired) as ex:
        return False, f"git merge-base failed: {ex}"
    return cp.returncode == 0, f"path-handoff entry {tag} start.head {head} is not an ancestor of HEAD"


def _path_handoff_ok(c, a):
    import epic
    try:
        h = _rj(c.task_dir / PATH_HANDOFF)
    except (OSError, ValueError) as e:
        return False, f"{PATH_HANDOFF} missing or unreadable: {e}"
    found = epic.path_handoff_findings(h, c.scope or None)
    return not found, "; ".join(found[:3])


def _prior_handoff(c, a):
    if c.path_mode:
        return _path_prior(c)
    if _v2_session_handoff(c) is not None:
        kind, e = _v2_prior(c)
        if kind == "parent":
            return True, ""
        if kind != "entry":
            return False, "handoff has no preceding session entry"
        fin = ("completed", "done") + (("skipped",) if e.get("session") == "perf" else ())
        return e.get("status") in fin, f"handoff entry {e.get('stage')}/{e.get('session')} is {e.get('status')}, not finished"
    deps = next((s.get("depends_on") or [] for s in c.roadmap() if s.get("id") == c.stage_id), [])
    try:
        h = _rj(c.parent / "handoff.json")
    except (OSError, ValueError):
        return False, "parent handoff.json missing"
    done = {e.get("stage") for e in h.get("stages") or [] if isinstance(e, dict)
            and e.get("status") in ("completed", "done")}
    miss = [d for d in deps if d not in done]
    return not miss, f"handoff has no completed entry for {', '.join(miss)}"


def _prd_sections(c, a):
    try:
        text = Path(a[0]).read_text(encoding="utf-8")
    except OSError:
        return False, "prd.md missing"
    miss = [s for s in a[1:] if f"\n## {s}" not in "\n" + text]
    return not miss, f"prd.md lacks section {', '.join(miss)}"


def _wp_brief(c, a):
    ok = any((c.task_dir / "wp").glob("WP*.md"))
    return ok, "no wp/WP<n>.md brief"


def _gate_clear(c, a):
    try:
        d = _rj(c.task_dir / "validation-status.json")
    except (OSError, ValueError):
        return False, "validation-status.json missing"
    s = d.get("summary") if isinstance(d.get("summary"), dict) else d
    return s.get("gate_clear") is True, "summary.gate_clear is not true"


def _handoff_valid(c, a):
    import epic
    try:
        h = _rj(c.handoff_file())
    except (OSError, ValueError) as e:
        return False, f"{c.handoff_file().name} unreadable: {e}"
    if isinstance(h, dict) and h.get("schema") == PATH_SCHEMA:
        found = epic.path_handoff_findings(h, c.scope or None)
        own = {i for i, e in enumerate(h.get("stages") or []) if isinstance(e, dict)
               and c.stage_id is not None and (e.get("stage"), e.get("session")) == (c.stage_id, c.session)}
        found = [f for f in found if not f.startswith("stages[") or any(f.startswith(f"stages[{i}]") for i in own)]
        return not found, "; ".join(found[:3])
    found = epic.handoff_findings(h, c.scope or None)
    if _v2(h) and c.session in ("quality", "perf"):
        own = {i for i, e in enumerate(h.get("stages") or []) if isinstance(e, dict)
               and (e.get("stage"), e.get("session")) == (c.stage_id, c.session)}
        found = [f for f in found if not f.startswith("stages[") or any(f.startswith(f"stages[{i}]") for i in own)]
        # stage-exit judges only this task's own stage; other stages' drift and
        # an out-of-order finish are warnings, not refusals.
        own_sid = c.stage_id
        warn = [f for f in found if "out-of-order" in f
                or (f.startswith(("perf-skip-drift ", "stage ")) and not f.split(" ", 2)[1].rstrip(":") == own_sid)]
        found = [f for f in found if f not in warn]
        for f in warn:
            print(f"STAGE-IO warning (handoff): {f}", file=sys.stderr)
    return not found, "; ".join(found[:3])


def _metric_caps(m):
    """A metric's cap as a list of capability names: a non-empty str, or a non-empty list of non-empty strs; else None."""
    cap = m.get("cap")
    if isinstance(cap, str):
        return [cap] if cap else None
    if isinstance(cap, list) and cap and all(isinstance(k, str) and k for k in cap):
        return list(cap)
    return None


def _nominal_caps_refusal(c, m, mid):
    """Refusal text for a metric's `nominal_caps` / `nominal_basis`, or None. The basis is `scope:D<n>`: a deliverable of an
    included component of this task's own scope/scope.json that names every nominal cap as a whole word and states
    `no separate perf point`."""
    nc, nb = m.get("nominal_caps"), m.get("nominal_basis")
    if nc is None:
        return f"metric {mid}: nominal_basis without nominal_caps" if nb is not None else None
    if not (isinstance(nc, list) and nc and all(isinstance(k, str) and k for k in nc)):
        return f"metric {mid}: nominal_caps must be a non-empty list of strings"
    if not (isinstance(nb, str) and re.fullmatch(r"scope:D\d+", nb)):
        return f"metric {mid}: nominal_caps needs nominal_basis scope:D<n>"
    both = [k for k in (_metric_caps(m) or []) if k in nc]
    if both:
        return f"metric {mid}: {both[0]} in both cap and nominal_caps"
    try:
        sc = _rj(c.task_dir / "scope" / "scope.json")
    except (OSError, ValueError):
        sc = {}
    what = None
    for comp in sc.get("components") or []:
        if isinstance(comp, dict) and comp.get("decision") == "include":
            for d in comp.get("deliverables") or []:
                if isinstance(d, dict) and f"scope:{d.get('id')}" == nb:
                    what = str(d.get("what") or "")
    if what is None:
        return f"metric {mid}: nominal_basis {nb} not found in {c.task_dir.name}/scope/scope.json"
    if "no separate perf point" not in what:
        return f"metric {mid}: nominal_basis {nb} does not state no separate perf point"
    for k in nc:
        if not re.search(r"(?<!\w)" + re.escape(k) + r"(?!\w)", what):
            return f"metric {mid}: nominal_basis {nb} does not name {k}"
    return None


def _perf_targets_ok(c, a):
    pdir = c.perf_dir()
    try:
        import yaml
        t = yaml.safe_load((pdir / "perf-targets.yaml").read_text(encoding="utf-8"))
    except OSError as e:
        return False, f"perf-targets.yaml missing or unreadable: {e}"
    except Exception as e:  # ImportError or yaml.YAMLError
        return False, f"perf-targets.yaml unparsable: {e}"
    if not isinstance(t, dict):
        return False, "perf-targets.yaml is not a mapping"
    ms = [m for m in t.get("metrics") or [] if isinstance(m, dict)]
    if not ms:
        return False, "perf-targets.yaml has no metrics"
    try:
        pct = float(t.get("pct"))
    except (TypeError, ValueError):
        return False, "perf-targets.yaml pct is not a number"
    if not pct > 0:
        return False, "perf-targets.yaml pct must be > 0"
    for m in ms:
        mid = m.get("id")
        try:
            bound, mn = float(m.get("bound")), float(m.get("min"))
        except (TypeError, ValueError):
            return False, f"metric {mid}: bound and min must be numbers"
        if not bound > 0:
            return False, f"metric {mid}: bound must be > 0"
        if _metric_caps(m) is None:
            if m.get("cap") in (None, "", []):
                return False, f"metric {mid}: cap is missing"
            return False, f"metric {mid}: cap must be a string or a non-empty list of strings"
        why = _nominal_caps_refusal(c, m, mid)
        if why:
            return False, why
        mp = pct
        if "pct" in m:
            try:
                mp = float(m["pct"])
            except (TypeError, ValueError):
                return False, f"metric {mid}: pct is not a number"
            if not mp > 0:
                return False, f"metric {mid}: pct must be > 0"
        if "priority" in m and (isinstance(m["priority"], bool) or not isinstance(m["priority"], int)):
            return False, f"metric {mid}: priority must be an int"
        want = bound * mp / 100 if m.get("higher_is_better", True) else bound * 100 / mp
        if abs(mn - want) > abs(want) * 0.001:
            return False, f"metric {mid}: min {mn:g} differs from the bound*pct arithmetic {want:g}"
    try:
        pd = _rj(pdir / "platform-derived.json")
    except (OSError, ValueError):
        return False, "platform-derived.json missing or unreadable"
    if t.get("profile_sha") != pd.get("profile_sha"):
        return False, "profile_sha differs from platform-derived.json"
    quote = t.get("pct_user_quote")
    # v2 basis: per-metric pct (decode follows batch / speculative, prefill 60); v1: one pct for every metric
    by = pd.get("pct_by_metric") if isinstance(pd.get("pct_by_metric"), dict) else {}
    def family(mid):
        mid = str(mid)
        return "prefill" if mid.startswith("prefill") else "decode" if mid.startswith("decode") else mid

    bad = []
    for m in ms:
        mp = float(m["pct"]) if "pct" in m else pct
        want_pct = float(by.get(m.get("id"), by.get(family(m.get("id")), pd.get("pct"))) or 0)
        if mp != want_pct:
            bad.append(f"{m.get('id')} {mp:g} vs {want_pct:g}")
    if bad and not (isinstance(quote, str) and quote.strip()):
        return False, (f"pct differs from platform-derived ({'; '.join(bad)}) and there is no pct_user_quote")
    for m in ms:
        key = m.get("basis_key") or {"decode": "decode_bound_tok_s", "prefill": "prefill_bound_tok_s"}.get(
            family(m.get("id")))
        if key is None:
            continue
        if m.get("ctx") not in (4096, 8192):  # epic.PERF_SWEEP_CTXS: perf points are the 4k and 8k sweep cases
            return False, f"metric {m['id']}: ctx {m.get('ctx')} is not a 4k / 8k sweep point (4096, 8192)"
        pt = next((p for p in pd.get("points") or [] if isinstance(p, dict) and m.get("ctx") is not None
                   and p.get("ctx") == m.get("ctx")), None)
        if pt is None:
            return False, f"metric {m['id']}: ctx {m.get('ctx')} has no points[] entry in platform-derived.json"
        if m.get("basis_key") and not (isinstance(pt.get(key), (int, float)) and pt[key] > 0):
            return False, f"metric {m['id']}: basis_key {key} missing from platform-derived points[ctx {m.get('ctx')}]"
        ref = float(pt.get(key) or 0)
        if abs(float(m["bound"]) - ref) > abs(ref) * 0.001:
            return False, f"metric {m['id']}: bound {m['bound']} differs from platform-derived {key} {ref:g}"
    st = next((s for s in c.roadmap() if s.get("id") == c.stage_id), None)
    if st is not None:
        import capabilities
        req = [k for k, v in capabilities.stage_perf_session(st, c.scope.get("capabilities") or [])[1].items()
               if v == "required"]
        known = set(st.get("capabilities") or [])
        for m in ms:
            ids = (m["cap"] if isinstance(m.get("cap"), list) else []) + list(m.get("nominal_caps") or [])
            for k in ids:
                if k not in known:
                    return False, f"metric {m.get('id')}: unknown capability {k}"
        named = {k for m in ms for k in (_metric_caps(m) or []) + list(m.get("nominal_caps") or [])}
        miss = [k for k in req if k not in named]
        if miss:
            return False, f"no metric names required capability {', '.join(miss)}"
        if "ar_decode" in req and not any(str(m.get("id")).startswith("decode") for m in ms):
            return False, "ar_decode is required but there is no decode metric"
    return True, ""


BUILTINS = {"exists": _exists, "task-input": _task_input, "task-type": _task_type,
            "platforms-row": _platforms_row, "task-type-fits-input": _task_type_fits_input,
            "platforms-input-ok": _platforms_input_ok, "host-ready-ok": _host_ready_ok, "profile-trusted": _profile_trusted,
            "heavy-input": _heavy_input, "analysis-outputs": _analysis_outputs,
            "roadmap-confirmed": _roadmap_confirmed, "stage-children": _stage_children,
            "base-commit": _base_commit, "prior-handoff": _prior_handoff, "prd-sections": _prd_sections,
            "wp-brief": _wp_brief, "gate-clear": _gate_clear, "handoff-valid": _handoff_valid,
            "perf-targets": _perf_targets_ok, "path-handoff-ok": _path_handoff_ok,
            "path-session-start": _path_session_start}


# --------------------------------------------------------------------------- engine

def run_pred(c: Ctx, pred: dict):
    """-> (ok, text) where text is `ok[...]` or `missing: <why>` without the line prefix."""
    argv = [c.subst(x) for x in pred["check"]]
    if pred.get("skip_if_absent") and not (SCRIPTS_DIR / pred["skip_if_absent"]).is_file():
        return True, f"ok (skipped: {pred['skip_if_absent']} absent)"
    if argv[0].startswith("@"):
        fn = BUILTINS.get(argv[0][1:])
        if fn is None:
            return False, f"missing: unknown builtin {argv[0]}"
        try:
            ok, why = fn(c, argv[1:])
        except Exception as e:  # a broken predicate is a miss, never a crash
            ok, why = False, f"{type(e).__name__}: {e}"
        return ok, "ok" if ok else f"missing: {why}"
    try:
        cp = subprocess.run(argv, cwd=c.root, capture_output=True, text=True, timeout=SUBPROCESS_TIMEOUT)
    except (OSError, subprocess.TimeoutExpired) as e:
        return False, f"missing: {Path(argv[1] if len(argv) > 1 else argv[0]).name}: {e}"
    if cp.returncode == 0:
        return True, "ok"
    tail = (cp.stderr.strip() or cp.stdout.strip()).splitlines()
    name = Path(argv[1] if len(argv) > 1 else argv[0]).name
    return False, f"missing: {name} exit {cp.returncode}" + (f" ({tail[-1][:120]})" if tail else "")


def check_stage(stage: str, task_dir, kinds=("consumes",), table: dict | None = None) -> list:
    """-> list of (stage, kind, id, ok, line-text). A stage that does not apply yields one `n/a` row."""
    table = table or load_table()
    row = next((r for r in table["stages"] if r["stage"] == stage), None)
    if row is None:
        raise SystemExit(f"stage_io: unknown stage {stage}")
    c = Ctx(task_dir)
    if not c.applies(row.get("applies", "always")):
        return [(stage, "n/a", "-", True, f"n/a: {row.get('applies')} stage does not apply to this task")]
    if not c.in_pipeline(row.get("pipelines") or ["enable"]):
        return [(stage, "n/a", "-", True, f"n/a: {'/'.join(row.get('pipelines') or ['enable'])} pipeline stage does not apply to this task")]
    out = []
    for kind in kinds:
        for pred in row.get(kind) or []:
            if "sessions" in pred and c.session not in pred["sessions"]:
                continue
            ok, text = run_pred(c, pred)
            out.append((stage, kind, pred["id"], ok, text))
    return out


def format_line(r) -> str:
    stage, kind, pid, _, text = r
    return f"STAGE-IO {stage} {text}" if kind == "n/a" else f"STAGE-IO {stage} {kind} {pid} {text}"


ORDER_TASK_REL = ".laiath/tasks/<task>"


def render_hint(row: dict, task_rel: str = ORDER_TASK_REL, typed_fits: bool = False) -> str:
    """Hint text of a stage row with {task_rel} filled. `hint_typed` replaces `hint` when the task type is already
    set and fits the input (so the hint never names set-type after the type is set)."""
    text = row.get("hint_typed") if typed_fits and row.get("hint_typed") else row.get("hint", "")
    return text.replace("{task_rel}", task_rel)


ESCALATION_FORM = ('ask the user with reason authorization and a decision subject that begins "user-confirm <id>"')


def user_confirm_steps(table: dict | None = None) -> list:
    """-> [{id, stage, text}] of the stage rows that carry `user_confirm`, in file order: the steps only the user performs."""
    table = table or load_table()
    return [{"id": r["user_confirm"]["id"], "stage": r["stage"], "text": r["user_confirm"]["text"]}
            for r in table["stages"] if isinstance(r.get("user_confirm"), dict)]


LIGHT_STAGES = ("S0", "S0b", "S1b")  # a light task has no fixed pipeline: the other enable rows are heavy-only


def _heavy_only_for(row: dict, task_dir) -> bool:
    """True when `row` must not be offered to this task: a light type skips every row outside LIGHT_STAGES,
    and S1 too unless the task recorded a box (host-ready.json), the one light case that uses a platform profile."""
    c = Ctx(task_dir)
    meta = c.td.get("meta") if isinstance(c.td.get("meta"), dict) else {}
    if meta.get("task_type") not in LIGHT:
        return False
    if row["stage"] == "S1":
        return not (c.task_dir / "host-ready.json").exists()
    return row["stage"] not in LIGHT_STAGES


def next_stage(task_dir) -> tuple[str, str]:
    """-> (stage id, full `STAGE-IO next: ...` line): first applicable stage with a missing consume or produce.
    A light task skips the heavy-only rows (`_heavy_only_for`)."""
    table = load_table()
    for row in table["stages"]:
        if _heavy_only_for(row, task_dir):
            continue
        rows = check_stage(row["stage"], task_dir, ("consumes", "produces"), table)
        miss = [r for r in rows if not r[3]]
        if miss:
            c = Ctx(task_dir)
            typed_fits = _task_type(c, [])[0] and not any(r[2] == "task-type-fits-input" for r in miss)
            head = f"STAGE-IO next: {row['stage']} {row.get('title', '')} -> {render_hint(row, c.task_rel(), typed_fits)}"
            return row["stage"], chr(10).join([head, *(format_line(r) for r in miss)])
    return "done", "STAGE-IO next: done"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="stage_io.py")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("check")
    p.add_argument("stage")
    p.add_argument("task_dir")
    p.add_argument("--kind", choices=["consumes", "produces", "all"], default="consumes")
    p.add_argument("--flag-only", action="store_true")
    o = sub.add_parser("order")
    o.add_argument("--brief", action="store_true")
    o.add_argument("--ids", action="store_true", help="one line: stage ids and titles plus the pointer to order --brief")
    o.add_argument("--user-confirm", action="store_true", help="list only the steps the user performs")
    n = sub.add_parser("next")
    n.add_argument("task_dir")
    args = ap.parse_args(argv)
    if args.cmd == "order" and args.user_confirm:
        for st in user_confirm_steps():
            print(f"USER-CONFIRM {st['id']} {st['stage']} {st['text']} | {ESCALATION_FORM.replace('<id>', st['id'])}")
        return 0
    if args.cmd == "order" and args.ids:
        rows = load_table()["stages"]
        print("Stages: " + "; ".join(f"{r['stage']} {r.get('title', '')}" for r in rows)
              + ". Hints: `python .laiath/scripts/stage_io.py order --brief`.")
        return 0
    if args.cmd == "order":
        for r in load_table()["stages"]:
            print(f"{r['stage']} {r.get('title', '')} -> {render_hint(r)}" if args.brief
                  else f"{r['stage']} {r.get('title', '')} [{r.get('applies', 'always')}; pipelines {','.join(r.get('pipelines') or ['enable'])}] -> {render_hint(r)}")
        return 0
    if args.cmd == "next":
        print(next_stage(args.task_dir)[1])
        return 0
    kinds = ("consumes", "produces") if args.kind == "all" else (args.kind,)
    rows = check_stage(args.stage, args.task_dir, kinds)
    for r in rows:
        print(format_line(r))
    miss = [r for r in rows if not r[3]]
    return 0 if args.flag_only or not miss else 1


if __name__ == "__main__":
    sys.exit(main())
