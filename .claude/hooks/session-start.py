#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Session Start Hook - Inject operational session state

SessionStart hook (registered in `.claude/settings.json` for the `startup`,
`clear` and `compact` sources). Builds one `additionalContext` string holding
the 12 operational XML blocks under SESSION_START_MAX_CHARS (8500 chars).
Workflow slices (`<workflow>`, `<enable-flow>`, `<skill-index>`) and spec
guideline indexes (`<guidelines>`) are emitted by sibling SessionStart hooks
`inject-workflow-context.py` and `inject-guidelines-context.py`.

Hook input  (stdin JSON): { "source": "startup"|"resume"|"clear"|"compact", ... }
                          (read only for `source`; unreadable -> "")
Hook output (stdout JSON): { "hookSpecificOutput": { "hookEventName": "SessionStart",
                             "additionalContext": "<tagged sections>" } }

Decision tree (`main()`):
  CLAUDE_NON_INTERACTIVE=1 or OPENCODE_NON_INTERACTIVE=1 -> exit 0, no output
  `_clear_stale_current_task`: delete this session's own pointer file when source is
      `startup` or `clear`, unless LAIATH_HEADLESS_GOAL=1 (the headless
      launcher starts the task right before `claude`). Never on `compact`/
      `resume`: the same session continues and keeps its task.
  then emit, in priority order:
    <session-context>   fixed preamble
    <task-status>       from `_get_task_status`
    <stage-io-flag>     only for an epic stage task with a missing S6 consume
                        (`stage_io.py check S6 --flag-only`; never blocks)
    <machine-notes>     only when `machine_facts.probe_coreutils_flavor()` returns `uutils`
    <preflight-check>   interpreter, packages, and cargo preflight
    <epic-stage>        only for an epic stage child (`epic.render_stage_context`)
    <current-state>     stdout of `.laiath/scripts/get_context.py` (5s timeout;
                        failure -> "No context available")
    <claim-audit>       mandatory claim audit registration rule
    <headless-approvals> only when LAIATH_HEADLESS_GOAL=1: approvals are recorded; the final report lists them
    <reference-repos>   only when `.laiath/reference-repos.json` is missing and
                        `ref_repos.MISSING_REGISTRY_HINT` imports
    <ready>             closing note
  Size gate: when the joined text exceeds SESSION_START_MAX_CHARS (8500) or
  SESSION_START_MAX_BYTES (8500), whole sections are replaced, in `_DROP_ORDER`,
  by a pointer line that names the dropped size and where to read the section.

`_get_task_status` result (pointer = this session's `.laiath/.sessions/<sid>.task`; a path is
absolute, `.laiath/`-prefixed, or relative to `.laiath/tasks/`):
  no / empty pointer              -> NO ACTIVE TASK
  directory missing               -> STALE POINTER
  task.json status completed|done -> COMPLETED
  no prd.md                       -> NOT READY (missing PRD)
  no non-empty implement/check/spec .jsonl -> NOT READY (context not configured)
  otherwise                       -> READY
"""

# IMPORTANT: Suppress all warnings FIRST
import warnings
warnings.filterwarnings("ignore")

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# IMPORTANT: Force stdout to use UTF-8 on Windows
# This fixes UnicodeEncodeError when outputting non-ASCII characters
if sys.platform == "win32":
    import io as _io
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    elif hasattr(sys.stdout, "detach"):
        sys.stdout = _io.TextIOWrapper(sys.stdout.detach(), encoding="utf-8", errors="replace")  # type: ignore[union-attr]


def should_skip_injection() -> bool:
    return (
        os.environ.get("CLAUDE_NON_INTERACTIVE") == "1"
        or os.environ.get("OPENCODE_NON_INTERACTIVE") == "1"
    )


def _read_hook_payload() -> dict:
    """Read SessionStart hook stdin JSON once; return {} when unavailable."""
    hook_dir = str(Path(__file__).resolve().parent)
    if hook_dir not in sys.path:
        sys.path.insert(0, hook_dir)
    try:
        from _sidechain import read_hook_payload
        return read_hook_payload()
    except ImportError:
        try:
            raw = (sys.stdin.buffer.read().decode("utf-8", errors="replace") if hasattr(sys.stdin, "buffer") else sys.stdin.read())
            obj = json.loads(raw) if raw.strip() else {}
            return obj if isinstance(obj, dict) else {}
        except Exception:
            return {}


def _is_sidechain_payload(payload: dict) -> bool:
    hook_dir = str(Path(__file__).resolve().parent)
    if hook_dir not in sys.path:
        sys.path.insert(0, hook_dir)
    try:
        from _sidechain import is_sidechain
        return is_sidechain(payload)
    except ImportError:
        tp = str(payload.get("agent_transcript_path") or payload.get("transcript_path") or "").replace("\\", "/")
        return bool(payload.get("agent_id") or "agent_type" in payload or "/subagents/agent-" in tp)


def _read_hook_source(payload: dict | None = None) -> str:
    """Return the SessionStart 'source' (startup|resume|clear|compact) from the
    hook stdin payload, or '' if unavailable."""
    if payload is None:
        payload = _read_hook_payload()
    try:
        return str(payload.get("source", ""))
    except Exception:
        return ""


_PAYLOAD = None


def _pointer_mod():
    hook_dir = os.path.dirname(os.path.abspath(__file__))
    if hook_dir not in sys.path:
        sys.path.insert(0, hook_dir)
    import _task_pointer
    return _task_pointer


def _pointer_ref(state_dir: Path) -> str:
    """Repo-relative task ref of THIS session (session pointer; legacy `.current-task` only when no session id is known)."""
    try:
        return _pointer_mod().read_current_task(state_dir.parent, _PAYLOAD) or ""
    except Exception:
        return ""


def _clear_stale_current_task(state_dir: Path, source: str) -> None:
    """The session pointer (`.laiath/.sessions/<sid>.task`; legacy `.current-task` only without a sid) is written only by
    `task.py start|resume` (and task-force). A brand-new session (`startup`) or a reset
    (`clear`) has NOT started a task yet, so any existing pointer is a
    leftover from a previous session — deleting it stops hooks (e.g.
    inject-subagent-context) from injecting a stale/unrelated task's context
    when the real work is ad-hoc or driven by /goal.

    Do NOT clear on `compact`: that is the same session continuing (auto or
    manual context compaction) and its active task must survive. `task.py start`
    re-creates the pointer whenever the user actually starts/resumes a task.

    Do NOT clear in a headless run (`LAIATH_HEADLESS_GOAL=1`): its launcher
    (a headless launcher) runs `task.py start`
    right before `claude` starts, so the pointer belongs to THIS session.
    """
    try:
        _pointer_mod().sweep_stale(state_dir.parent)
    except Exception:
        pass
    if source not in ("startup", "clear"):
        return
    if os.environ.get("LAIATH_HEADLESS_GOAL") == "1":
        return
    try:
        # Only this session's own pointer: another live session's pointer (and the legacy file when a session id is known) stays.
        _pointer_mod().clear_own(state_dir.parent, _PAYLOAD)
    except Exception:
        pass


def read_file(path: Path, fallback: str = "") -> str:
    try:
        return path.read_text(encoding="utf-8")
    except (FileNotFoundError, PermissionError):
        return fallback


def run_script(script_path: Path) -> str:
    try:
        if script_path.suffix == ".py":
            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"
            cmd = [sys.executable, "-W", "ignore", str(script_path)]
        else:
            env = os.environ
            cmd = [str(script_path)]

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            cwd=script_path.parent.parent.parent,
            env=env,
        )
        return result.stdout if result.returncode == 0 else "No context available"
    except (subprocess.TimeoutExpired, FileNotFoundError, PermissionError):
        return "No context available"


def _no_pointer_hint(state_dir: Path) -> str:
    """Resume block for a session with no pointer: `task.py resume` plus the top 3 candidates (session log / worktree);
    with none, the newest active tasks (old behaviour). Read only; never binds (auto-bind would reintroduce the cross-session leak)."""
    head = ("\nNo task bound. Continue one: `python3 .laiath/scripts/task.py resume` (lists, never binds), "
            "then `task.py resume <task>`; new: `task.py start <task-dir>`.")
    try:
        tp = _pointer_mod()
        rows = tp.resume_candidates(state_dir.parent, os.getcwd(), tp.session_id(_PAYLOAD), limit=3)
    except Exception:
        rows = []
    if rows:
        return head + "\nResume candidates (same cwd first, then newest):\n" + tp.format_candidates(rows)
    try:
        names = []
        for d in sorted((state_dir / "tasks").iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            tj = d / "task.json"
            if not tj.is_file():
                continue
            try:
                st = str(json.loads(tj.read_text(encoding="utf-8")).get("status", ""))
            except (ValueError, OSError):
                continue
            if st not in ("completed", "archived", "cancelled"):
                names.append(d.name)
            if len(names) >= 3:
                break
        if names:
            head += " Active: " + ", ".join(names)
    except OSError:
        pass
    return head


def _get_task_status(state_dir: Path) -> str:
    """Check current task status and return structured status string."""
    task_ref = _pointer_ref(state_dir)
    if not task_ref:
        return "Status: NO ACTIVE TASK\nNext: Describe what you want to work on" + _no_pointer_hint(state_dir)
    if Path(task_ref).is_absolute():
        task_dir = Path(task_ref)
    elif task_ref.replace("\\", "/").startswith(".laiath/"):
        task_dir = state_dir.parent / task_ref.replace("\\", "/")
    else:
        task_dir = state_dir / "tasks" / task_ref
    if not task_dir.is_dir():
        return f"Status: STALE POINTER\nTask: {task_ref}\nNext: Task directory not found. Run: python3 ./.laiath/scripts/task.py finish"

    task_json_path = task_dir / "task.json"
    task_data = {}
    if task_json_path.is_file():
        try:
            task_data = json.loads(task_json_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, PermissionError):
            pass

    task_title = task_data.get("title", task_ref)
    task_status = task_data.get("status", "unknown")

    if task_status in ("completed", "done"):
        return f"Status: COMPLETED\nTask: {task_title}\nNext: Archive with `python3 ./.laiath/scripts/task.py archive {task_dir.name}` or start a new task"

    has_context = False
    for jsonl_name in ("implement.jsonl", "check.jsonl", "spec.jsonl"):
        jsonl_path = task_dir / jsonl_name
        if jsonl_path.is_file() and jsonl_path.stat().st_size > 0:
            has_context = True
            break

    has_prd = (task_dir / "prd.md").is_file()

    if not has_prd:
        return f"Status: NOT READY\nTask: {task_title}\nMissing: prd.md not created\nNext: Write PRD, then research → init-context → start"

    if not has_context:
        return f"Status: NOT READY\nTask: {task_title}\nMissing: Context not configured (no jsonl files)\nNext: Complete Phase 2 (research → init-context → start) before implementing"

    return f"Status: READY\nTask: {task_title}\nNext: Continue with implement or check"


def _stage_context(state_dir: Path) -> str:
    """Epic stage block for the current task (epic.render_stage_context); '' for any
    non-stage task (no parent / no meta.stage_id / legacy child) or on any error."""
    try:
        ref = _pointer_ref(state_dir)
        if not ref:
            return ""
        if Path(ref).is_absolute():
            task_dir = Path(ref)
        elif ref.replace("\\", "/").startswith(".laiath/"):
            task_dir = state_dir.parent / ref.replace("\\", "/")
        else:
            task_dir = state_dir / "tasks" / ref
        scripts_dir = str(Path(__file__).resolve().parents[2] / ".laiath" / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from epic import render_stage_context
        return render_stage_context(task_dir)
    except Exception:
        return ""


def _stage_io_flag(state_dir: Path) -> str:
    """`stage_io.py check S6 --flag-only` text for the current epic stage task (DA-50); '' when
    nothing is missing, for a non-stage task, or on any error. Never blocks."""
    try:
        ref = _pointer_ref(state_dir)
        if not ref:
            return ""
        if Path(ref).is_absolute():
            task_dir = Path(ref)
        elif ref.replace("\\", "/").startswith(".laiath/"):
            task_dir = state_dir.parent / ref.replace("\\", "/")
        else:
            task_dir = state_dir / "tasks" / ref
        meta = (json.loads((task_dir / "task.json").read_text(encoding="utf-8")) or {}).get("meta") or {}
        if not (isinstance(meta, dict) and meta.get("stage_id")):
            return ""
        script = Path(__file__).resolve().parents[2] / ".laiath" / "scripts" / "stage_io.py"
        r = subprocess.run([sys.executable, str(script), "check", "S6", str(task_dir), "--flag-only"],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=15)
        return "\n".join(ln for ln in r.stdout.splitlines() if ln.startswith("STAGE-IO ") and " missing:" in ln)
    except Exception:
        return ""


def _entries_status(state_dir: Path) -> str:
    """`entries.py status` line (RC21) for the current task when it has an entries.jsonl; '' when it has none
    or on any error. Never blocks."""
    try:
        ref = _pointer_ref(state_dir)
        if not ref:
            return ""
        if Path(ref).is_absolute():
            task_dir = Path(ref)
        elif ref.replace("\\", "/").startswith(".laiath/"):
            task_dir = state_dir.parent / ref.replace("\\", "/")
        else:
            task_dir = state_dir / "tasks" / ref
        if not (task_dir / "entries.jsonl").is_file():
            return ""
        script = Path(__file__).resolve().parents[2] / ".laiath" / "scripts" / "entries.py"
        r = subprocess.run([sys.executable, str(script), "--task", str(task_dir), "status"],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10)
        # status exits 1 while the register is holding: that is exactly when the line matters
        return r.stdout.strip() if r.returncode in (0, 1) else ""
    except Exception:
        return ""


# PLATFORM LIMIT ON A HOOK'S additionalContext: Claude Code spills any single hook output exceeding
# 10,000 characters to a ~2KB preview + spill file. Each command hook in settings.json gets its own
# independent 10,000-character budget, so SessionStart is split across session-start.py (operational
# state <= 8,500 chars), inject-workflow-context.py (workflow + enable-flow + skill-index <= 8,500
# chars), and inject-guidelines-context.py (spec indexes <= 6,000 chars).
SESSION_START_MAX_CHARS = 8500
SESSION_START_MAX_BYTES = 8500
SESSION_START_PREVIEW_BYTES = 2000   # the preview Claude Code keeps of a spilled hook output ("Preview (first 2KB)")

_DROP_ORDER = ("reference-repos", "current-state")
# Emission order (stable sort, unlisted tags keep their place after the listed ones): short, act-now blocks first so they sit in the
# first SESSION_START_PREVIEW_BYTES.
_PRIORITY = ("task-status", "entries-status", "stage-io-flag", "machine-notes", "preflight-check", "oss-parity", "epic-stage",
             "current-state", "claim-audit", "headless-approvals", "reference-repos", "ready")
_DROP_POINTER = {
    "reference-repos": "See `.laiath/scripts/ref_repos.py` (its `init` subcommand) and .laiath/workflow.md step 1b.",
    "current-state": "Run `python .laiath/scripts/get_context.py`.",
}

_DROPPED_MARK = "[session-start] section dropped:"


def _ready_block(workflow_lines: int, dropped: set) -> str:
    """The <ready> block, consistent with the size gate: it names only the sections that were kept,
    preserves the workflow.md line-count check when `.laiath/workflow.md` is present, and lists any
    dropped operational section."""
    parts = [("current-state", "current state")]
    kept = ", ".join(label for tag, label in parts if tag not in dropped) or "operational state"
    gone = ", ".join(label for tag, label in parts if tag in dropped)
    if workflow_lines > 0:
        wf_line = (f"workflow.md: {workflow_lines} lines, ends with </workflow>. If the <workflow> block "
                   "(injected by inject-workflow-context.py) does not end with the </workflow> tag "
                   "(the context was cut), Read .laiath/workflow.md once.")
    else:
        wf_line = "Workflow slices are injected by inject-workflow-context.py (<workflow>, <enable-flow>, <skill-index>)."
    gone_line = (f"Dropped by the size gate (each block holds a pointer to load it): {gone}.\n" if gone else "")
    return f"<ready>\nContext is loaded ({kept}); do not re-read it.\n{gone_line}{wf_line}\n</ready>"


def _size_gate(sections: list) -> list:
    """sections: [(tag, text)]. While the joined text exceeds SESSION_START_MAX_CHARS or
    SESSION_START_MAX_BYTES, replace whole sections in _DROP_ORDER with a pointer."""
    def over_budget() -> bool:
        joined = "".join(t for _, t in sections)
        return len(joined) > SESSION_START_MAX_CHARS or len(joined.encode("utf-8")) > SESSION_START_MAX_BYTES

    for tag in _DROP_ORDER:
        if not over_budget():
            break
        for i, (tg, text) in enumerate(sections):
            if tg == tag:
                n = len(text.encode("utf-8"))
                sections[i] = (tg, f"<{tg}>\n{_DROPPED_MARK} {n} bytes, the context was over "
                                   f"SESSION_START_MAX_BYTES ({SESSION_START_MAX_BYTES}). "
                                   f"{_DROP_POINTER[tg]}\n</{tg}>\n\n")
    return sections


_PREFLIGHT_PROBE = (
    "import json, sys\n"
    "r = {'version': '%d.%d' % sys.version_info[:2], 'exe': sys.executable}\n"
    "for m in ('yaml', 'jsonschema', 'pytest', 'requests', 'pypdf'):\n"
    "    try:\n"
    "        __import__(m)\n"
    "        r[m] = True\n"
    "    except Exception:\n"
    "        r[m] = False\n"
    "print(json.dumps(r))\n"
)


def _preflight_python(project_dir: Path) -> str:
    """Project interpreter: the workspace .venv when present, else the hook's own."""
    for rel in (".venv/bin/python", ".venv/Scripts/python.exe"):
        cand = project_dir / rel
        if cand.is_file():
            return str(cand)
    return sys.executable


def _probe_interpreter(project_dir: Path):
    """Run the probe in the project interpreter (no -I, no -S: site-packages must load).

    This hook itself runs under `python -I -S`, which cannot import third-party
    packages, so an in-process import would always report them missing.
    Returns (python_path, result dict) or (python_path, None) when the probe failed.
    """
    py = _preflight_python(project_dir)
    try:
        r = subprocess.run([py, "-c", _PREFLIGHT_PROBE], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=4,
                           cwd=tempfile.gettempdir())
        if r.returncode != 0:
            return py, None
        return py, json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        return py, None


def _install_doc(project_dir: Path) -> str:
    """The manual install guide for this OS (the hook only points at it; nothing installs software)."""
    return "docs/setup/PREFLIGHT_GUIDE.md (Windows install steps)" if os.name == "nt" else "docs/setup/PREFLIGHT_GUIDE.md (Linux install steps)"


def _headless_install_instruction(project_dir: Path, venv_present: bool, pip_pkgs: list, submodule_missing: bool) -> str:
    """Headless (LAIATH_HEADLESS_GOAL=1): nobody can install by hand, so the agent runs the bootstrap script itself,
    goes on, and copies the script's install report into its final report (docs/setup/HEADLESS_RUN.md)."""
    win = os.name == "nt"
    vpy = ".venv\\Scripts\\python.exe" if win else ".venv/bin/python"
    if not (pip_pkgs or submodule_missing):
        return "Headless: an [ask] gap cannot be closed without a user; end the run early and report it as blocked work."
    script = "tools\\setup\\bootstrap_env.bat --approved" if win else "./tools/setup/bootstrap_env.sh --approved"
    return (f"Headless: run `{script}` now, copy its '=== [LAIATH] Install report' block into the final report under "
            f"'## Environment installs', then run harness commands as `{vpy}`.")


def _check_preflight(project_dir: Path) -> str:
    """Pre-flight check: interpreter version and core harness packages."""
    fatal, warn = [], []  # (class, text) pairs
    headless = os.environ.get("LAIATH_HEADLESS_GOAL") == "1"
    pip_pkgs = []  # missing pip packages, required and warning ones (headless installs them)
    venv_present = any((project_dir / rel).is_file() for rel in (".venv/bin/python", ".venv/Scripts/python.exe"))
    install_doc = _install_doc(project_dir)

    py, info = _probe_interpreter(project_dir)
    if info is None:
        warn.append(("manual", f"Package check could not run with interpreter '{py}' (unchecked)."))
    else:
        try:
            major, minor = (int(x) for x in str(info.get("version", "0.0")).split(".")[:2])
        except ValueError:
            major, minor = 0, 0
        if (major, minor) < (3, 10):
            fatal.append(("ask", f"Python {major}.{minor} at '{py}' is too old; 3.10 or newer is required "
                                 "(installing it is a system install)."))
        missing_pkgs = []
        if not info.get("yaml"):
            missing_pkgs.append("pyyaml")
        if not info.get("jsonschema"):
            missing_pkgs.append("jsonschema")
        pip_pkgs.extend(missing_pkgs)
        pip_pkgs.extend(p for p in ("pytest", "pypdf", "requests") if info.get(p) is False)
        if missing_pkgs:
            for pkg in missing_pkgs:
                fatal.append(("manual", f"Package '{pkg}' is missing from '{py}'"
                              + ("" if venv_present else " (workspace '.venv' not initialized)")
                              + f". Install it by hand as in {install_doc}."))
        if not info.get("pytest"):
            warn.append(("manual", f"Package 'pytest' is missing from '{py}' (needed to run tests)."))
        if info.get("pypdf") is False:       # absent key = an older probe result: no warning
            warn.append(("manual", f"Package 'pypdf' is missing from '{py}' (model_intake.py reads an arXiv PDF with it; without it the intake writes text_path: null)."))
        if info.get("requests") is False:
            warn.append(("manual", f"Package 'requests' is missing from '{py}' (needed by the harness scripts that fetch URLs)."))
    if shutil.which("cargo") is None:
        # I-13 residual: rustup installed it but the shell did not load ~/.cargo/env, so it is not a missing toolchain
        _cargo_home = os.path.join(os.environ.get("CARGO_HOME") or os.path.join(os.path.expanduser("~"), ".cargo"), "bin", "cargo")
        _cargo_hint = (f"cargo is installed at {_cargo_home} but not on PATH: run `. \"$HOME/.cargo/env\"` (or export PATH=\"$HOME/.cargo/bin:$PATH\") instead of reinstalling. "
                       if os.path.isfile(_cargo_home) else "")
        warn.append(("box", _cargo_hint + "Rust toolchain 'cargo' is not on PATH; it matters only when the task builds here (a named build box provides it; "
                            "`python3 .laiath/scripts/host_ready.py check --task <task> --exec local`)."))

    if not fatal and not warn:
        return ""

    msg = []
    if fatal and headless:
        msg.append("[PRE-FLIGHT NOTICE] STOP: required environment pieces are missing.")
        msg.extend(f"  - [{c}] {i}" for c, i in fatal)
        msg.extend(f"  - (warning) [{c}] {i}" for c, i in warn)
        msg.append(_headless_install_instruction(project_dir, venv_present, pip_pkgs, False))
    elif fatal:
        msg.append("[PRE-FLIGHT NOTICE] STOP: required environment pieces are missing.")
        msg.extend(f"  - [{c}] {i}" for c, i in fatal)
        msg.extend(f"  - (warning) [{c}] {i}" for c, i in warn)
        msg.append(f"Missing: the items above. NEXT: install by hand from {install_doc}; run no install command."
                   + (" [ask] gaps go to the user." if any(c == "ask" for c, _ in fatal) else ""))
    else:
        msg.append("[PRE-FLIGHT NOTICE] Environment warnings (work may continue):")
        msg.extend(f"  - [{c}] {i}" for c, i in warn)
        if headless and pip_pkgs:
            msg.append(_headless_install_instruction(project_dir, venv_present, pip_pkgs, False))
    if not fatal:
        msg.append(f"Install guide: {install_doc}.")
    return "\n".join(msg)


def _machine_note(project_dir: Path) -> str:
    """One line for the agent when this box's coreutils are uutils (it rejects `tail -5`); "" otherwise or on any error."""
    try:
        sys.path.insert(0, str(project_dir / ".laiath" / "scripts"))
        from machine_facts import probe_coreutils_flavor
        if probe_coreutils_flavor() != "uutils":
            return ""
    except Exception:
        return ""
    return ("coreutils_flavor: uutils. Use POSIX option forms (`tail -n N`, `head -n N`); the obsolete `-N` form "
            "(`tail -5`) is rejected here.")


def _oss_parity_block(project_dir: Path) -> str:
    """Resolved open-source parity facts (flavour, base remote/branch, git hooks, endpoint status), at most 8 lines with the tags.
    Never prints a proxy or endpoint value. Any failure (resolver absent or broken) returns "" so the hook never fails."""
    try:
        import importlib.util
        scripts = project_dir / ".laiath" / "scripts"
        resolver = scripts / "laiath_resolve.py"
        if not resolver.is_file():
            return ""
        spec = importlib.util.spec_from_file_location("laiath_resolve", str(resolver))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        d = mod.show(str(project_dir))
        ep = d["endpoints"]
        embargo = "yes" if d["embargo_present"] else "no"
        lines = [
            "<oss-parity>",
            f"flavour: {d['flavour']} (<embargo>/ present: {embargo}; embargo_present: {str(d['embargo_present']).lower()})",
        ]
        if d["flavour"] == "public":
            lines.append("internal-only extension tree is absent in this checkout; pointers to it are informational")
        lines.append(f"base: {d['base']} (source: {d['source']})")
        installer = scripts / "install_git_hooks.py"
        if installer.is_file():
            r = subprocess.run([sys.executable, str(installer), "--check", "--root", str(project_dir)],
                               capture_output=True, text=True, timeout=10, check=False)
            hooks = "installed" if r.returncode == 0 else "not installed (python3 .laiath/scripts/install_git_hooks.py)"
            lines.append(f"git hooks: {hooks}")
        lines.append(f"proxy: {ep['proxy']}  hf-endpoint: {ep['hf']} (env only)")
        lines.append("rule: in durable text use <base-remote>/<base-branch> and role words, never host/IP/user/codename literals; "
                     "check: python3 .laiath/scripts/scan_refs.py --staged")
        lines.append("</oss-parity>")
        return "\n".join(lines) + "\n\n"
    except Exception:
        return ""


def _tmp_layout_block(project_dir: Path, payload, source: str) -> str:
    """The <tmp-layout> body (<= 4 lines): session/task temp dirs, cache root, sweep result, outside-repo caches.
    The sweep runs on `startup` only. Any failure returns "" and never breaks the hook."""
    try:
        scripts_dir = str(project_dir / ".laiath" / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import laiath_tmp
        pl = payload if isinstance(payload, dict) else None

        def rel(p) -> str:
            try:
                return str(Path(p).resolve().relative_to(project_dir.resolve())).replace("\\", "/") + "/"
            except ValueError:
                return str(p)

        sdir, tdir = laiath_tmp.session_dir(pl), laiath_tmp.task_dir(project_dir, pl)
        swept = "skipped"
        if source == "startup":
            try:
                swept = f"{sum(laiath_tmp.sweep_all().values())} removed"
            except Exception:
                swept = "skipped"
        lines = [f"session tmp: {rel(sdir)}   task tmp: {rel(tdir)}   "
                 "(use `python3 .laiath/scripts/laiath_tmp.py --session-dir|--task-dir`)",
                 f"cache: {rel(laiath_tmp.cache_root())}   swept: {swept}"]
        home = Path.home() / ".cache"
        legacy = [str(home / n) for n in ("laiath/refs", "laiath-scratch", "laiath-setup", "laiath-dbgtools", "laiath-jobs")
                  if (home / n).exists()]
        if legacy:
            lines.append("outside-repo caches in use (not moved): " + " ".join(legacy))
        return "\n".join(lines)
    except Exception:
        return ""


def main():
    if should_skip_injection():
        sys.exit(0)

    payload = _read_hook_payload()
    if _is_sidechain_payload(payload):
        sys.exit(0)
    global _PAYLOAD
    _PAYLOAD = payload if isinstance(payload, dict) else None

    project_dir = Path(os.environ.get("CLAUDE_PROJECT_DIR", ".")).resolve()
    state_dir = project_dir / ".laiath"

    # Clears only this session's own pointer on startup/clear (never another session's, never the shared legacy file with a sid).
    _clear_stale_current_task(state_dir, _read_hook_source(payload))

    sections = []  # [(tag, full text of the section)]; joined in order after the size gate

    context_script = state_dir / "scripts" / "get_context.py"
    sections.append(("current-state", f"<current-state>\n{run_script(context_script)}\n</current-state>\n\n"))

    task_status = _get_task_status(state_dir)
    sections.append(("task-status", f"<task-status>\n{task_status}\n</task-status>\n\n"))

    entries_line = _entries_status(state_dir)
    if entries_line:
        sections.append(("entries-status", f"<entries-status>\n{entries_line}\n</entries-status>\n\n"))

    preflight_info = _check_preflight(project_dir)
    if preflight_info:
        sections.append(("preflight-check", f"<preflight-check>\n{preflight_info}\n</preflight-check>\n\n"))

    oss_parity = _oss_parity_block(project_dir)
    if oss_parity:
        sections.append(("oss-parity", oss_parity))

    machine_note = _machine_note(project_dir)
    if machine_note:
        sections.append(("machine-notes", f"<machine-notes>\n{machine_note}\n</machine-notes>\n\n"))

    tmp_layout = _tmp_layout_block(project_dir, payload, _read_hook_source(payload))
    if tmp_layout:
        sections.append(("tmp-layout", f"<tmp-layout>\n{tmp_layout}\n</tmp-layout>\n\n"))

    stage_ctx = _stage_context(state_dir)
    if stage_ctx:
        sections.append(("epic-stage", f"<epic-stage>\n{stage_ctx}\n</epic-stage>\n\n"))
    stage_io_flag = _stage_io_flag(state_dir)
    if stage_io_flag:
        sections.append(("stage-io-flag", f"<stage-io-flag>\n{stage_io_flag}\n</stage-io-flag>\n\n"))

    if not (project_dir / ".laiath" / "reference-repos.json").exists():
        try:
            scripts_dir = str(Path(__file__).resolve().parents[2] / ".laiath" / "scripts")
            if scripts_dir not in sys.path:
                sys.path.insert(0, scripts_dir)
            from ref_repos import MISSING_REGISTRY_HINT
            sections.append(("reference-repos", (
                "<reference-repos>\n"
                f"{MISSING_REGISTRY_HINT}\n"
                "Interactive: main does not ask the user at intake; it runs init with the reference repos "
                "the request or prd names, and with none named scope records `ref_research: skipped` (.laiath/workflow.md step 1b).\n"
                "Headless (LAIATH_HEADLESS_GOAL=1): no user to ask; "
                "the scope stage runs init with no links (empty registry).\n"
                "</reference-repos>\n\n")))
        except Exception:
            pass

    try:  # the one owner of the entries a registration call holds is `batch_cap` in claim_schema.json; never hard-coded here
        with open(Path(__file__).resolve().parent / "claim_schema.json", encoding="utf-8") as _fh:
            batch_cap = str(int(json.load(_fh)["constants"]["batch_cap"]))
    except Exception:
        batch_cap = "`batch_cap`"
    _claim_off = None
    try:
        _hd = str(Path(__file__).resolve().parent)
        if _hd not in sys.path:
            sys.path.insert(0, _hd)
        import _claim_ledger as _CL
        _claim_off = _CL.claim_mode(str(project_dir))[:2] if _CL.claim_audit_off(str(project_dir)) else None
    except Exception:
        _claim_off = None
    if _claim_off:
        sections.append(("claim-audit", (
            "<claim-audit>\n"
            f"CLAIM AUDIT: OFF (mode source: {_claim_off[1]}). Claim hooks pass silently; do not write claim files or call claim-audit-dispatcher; "
            "the Claim Audit bullet of CLAUDE.md, RC11-RC13 claim parts, RC18, RC19 and every claim step in agent cards do not apply. "
            "Off unless the user sets env `LAIATH_CLAIM_AUDIT=full` (or `1`) or runs `claim_funnel.py mode full`; a headless run does not turn it on.\n"
            "</claim-audit>\n\n")))
    else:
      sections.append(("claim-audit", f"""<claim-audit>
CLAIM AUDIT PIPELINE (mandatory design verification)
1. Technical feature/model enablement/bugfix tasks MUST formulate atomic claims in <task>/claims/<agent>-<slug>.yaml (per-batch claim file; <task>/claims/plan-<slug>.yaml for `plan`) during the design phase.
2. Downstream code implementation (`implement`, `kernel-implement`, `kernel-design-impl`) is gated by claim-step-gate and requires >= 1 confirmed claim in the claim ledger.
3. Dispatch `claim-audit-dispatcher` (one call per batch of at most {batch_cap} claim entries (`batch_cap` in `.claude/hooks/claim_schema.json`), each call with `CLAIMS-YAML: .laiath/tasks/<task>/claims/<agent>-<slug>.yaml`; a plan with more claims registers them in several calls) before advancing from Plan to Implement. There is no slash command for it.
</claim-audit>

"""))

    if os.environ.get("LAIATH_HEADLESS_GOAL") == "1":
        sections.append(("headless-approvals", (
            "<headless-approvals>\n"
            "Headless (LAIATH_HEADLESS_GOAL=1): no person can answer. A push of the task's own branch, a PR create, an authorization question and a "
            "claim-gate switch (`claim_funnel.py flag <slice> --minutes N --reason \"<why>\"`, slice S0-S5 or S7) are approved by this run; each leaves one record row. A merge, release, publish or force-push is a person's: report it as blocked work.\n"
            "Only a credential or secret ends the run (INFRA-ABORT user-only <kind> <d-id>).\n"
            "NEXT: before the final report run `python .laiath/scripts/decide.py approvals [--task <task>]`, copy its output under "
            "`## Headless approvals`, then run it with `--mark-reviewed`.\n"
            "</headless-approvals>\n\n")))

    wf_raw = read_file(state_dir / "workflow.md")
    workflow_lines = len(wf_raw.splitlines())

    def ready_for(dropped: set) -> str:
        return _ready_block(workflow_lines, dropped)

    sections.append(("ready", ready_for({"current-state", "reference-repos"})))
    sections.sort(key=lambda ts: _PRIORITY.index(ts[0]) if ts[0] in _PRIORITY else len(_PRIORITY))
    sections = _size_gate(sections)
    dropped = {tg for tg, t in sections if t.startswith(f"<{tg}>\n{_DROPPED_MARK}")}
    sections = [(tg, ready_for(dropped) if tg == "ready" else t) for tg, t in sections]

    result = {
        "hookSpecificOutput": {
            "hookEventName": "SessionStart",
            "additionalContext": "".join(t for _, t in sections),
        }
    }

    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
