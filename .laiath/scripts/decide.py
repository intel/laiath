#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""CLI helper to record, list, and inspect option-pipeline decisions (DEF-08).

Usage:
    python3 .laiath/scripts/decide.py record \\
        --id d-model-vram-fit \\
        --subject "Model 27B quantization selection on Arc B390 30GB UMA" \\
        --alt "q8-0:Q8_0 28.6GB weights:R2" \\
        --alt "q4-k-m:Q4_K_M 16.5GB weights + CPU Q6_K embed:R0" \\
        --chosen q4-k-m \\
        --tier T0 \\
        --reason "Q4_K_M leaves 11.2GB headroom for KV cache; fully git-revertable" \\
        --revisit-trigger "a prompt of 32k tokens or more no longer fits in the KV cache"

    (--reason and --revisit-trigger are required; a question for the user adds --escalate with
     --user-only-reason or --section4-condition, --escalation-evidence, and --pipeline-ref or --no-pipeline-reason)

    python3 .laiath/scripts/decide.py list
    python3 .laiath/scripts/decide.py show d-model-vram-fit
    python3 .laiath/scripts/decide.py record-bundle --from <bundle.json>
    python3 .laiath/scripts/decide.py approvals [--task <task>] [--session <id>] [--mark-reviewed]
    python3 .laiath/scripts/decide.py approvals-list [--session <id>]

    (record-bundle: one scout pass over several decisions, one group per decision, written as one pipeline record per group;
     /laiath:option-pipeline Step 1 gives the bundle shape)
    (approvals-list: prints the user's approved authorization records of the session, at most 20 lines, to copy into a summary)
    (approvals: lists the actions a headless run approved itself and recorded, such as a push, a pull request, a merge or a claim-gate
     switch, that no one has reviewed yet; --mark-reviewed closes the listed rows; the command never fails and blocks nothing)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
HOOKS_DIR = os.path.join(PROJECT_ROOT, ".claude", "hooks")

LIB = None


def run_headless() -> bool:
    """Run mode of this writer (OPT-G28): LAIATH_HEADLESS_GOAL=1, the same test the ledger row and the telemetry event use."""
    return os.environ.get("LAIATH_HEADLESS_GOAL") == "1"


def load_lib(hooks_dir: Optional[str] = None):
    global LIB
    if LIB is not None:
        return LIB
    hdir = hooks_dir or os.environ.get("HOOKS_DIR") or HOOKS_DIR
    path = os.path.join(os.path.normpath(hdir), "_option_pipeline.py")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Cannot find _option_pipeline.py at {path}")
    spec = importlib.util.spec_from_file_location("_option_pipeline_cli", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module spec from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    LIB = mod
    return mod


SESSION_ENV_VARS = ("CLAUDE_SESSION_ID", "SESSION_ID", "LAIATH_SESSION_ID", "CLAUDE_CODE_SESSION_ID")


def discover_session_id() -> Tuple[Optional[str], Optional[str]]:
    """(session id, None) from the environment, else (None, why not). Never the newest gate file or ledger: another
    session's file was taken for this one (DEF-R3A-6). Two different ids in the environment are ambiguous."""
    found: Dict[str, str] = {}
    for env_var in SESSION_ENV_VARS:
        val = os.environ.get(env_var)
        if val and re.match(r"^[0-9a-f-]{36}$|^sess-[a-z0-9-]{3,40}$", val):
            found[env_var] = val
    ids = sorted(set(found.values()))
    if len(ids) == 1:
        return ids[0], None
    if ids:
        return None, "the environment names different sessions (%s)" % ", ".join("%s=%s" % kv for kv in sorted(found.items()))
    return None, "the environment holds no session id (%s)" % ", ".join(SESSION_ENV_VARS)


def sanitize_alt_id(raw_id: str) -> str:
    cleaned = raw_id.strip().lower().replace("_", "-")
    cleaned = re.sub(r"[^a-z0-9-]", "", cleaned)
    if not cleaned or not cleaned[0].isalnum():
        cleaned = "opt-" + cleaned
    return cleaned[:32]


REVERSIBILITY_VALUES = ("R0", "R1", "R2")
BLAST_VALUES = ("B1", "B2", "B3")
# The evidence word minimum is EVIDENCE_MIN_WORDS of the hook library (check C4 of the question gate): one owner, read as lib.EVIDENCE_MIN_WORDS (R1-op2-6).
ESCALATION_EVIDENCE_NEW_TOKENS = 4    # decision DR-op2-4: evidence needs this many tokens that are not in the subject (the library has no such bound)
NO_PIPELINE_REASON_MIN_WORDS = 6
SECTION4_NEEDS_REF = (3, 4, 5, 6, 7)           # conditions that come out of the option pipeline
PROBE_TIMEOUT_S = 10                  # R1-rework-3 (C10): one read-only access attempt, no shell
PROBE_FORMS = ("sudo", "path:<p>", "git:<url>", "env:<NAME>", "http:<url>")
# R1-r6-1 (option): the git probe target is a URL (scheme://...), an scp-style remote (user@host:path) or a local path (absolute, or a
# drive letter); a target that starts with `-` would reach git as an option (`--upload-pack=<cmd>` runs a command), so it is refused
GIT_TARGET_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://\S+|[\w.-]+@[\w.-]+:\S+|/\S*|[A-Za-z]:[\\/]\S*")


ALT_FORMAT = "format --alt id:summary:R0|R1|R2 or a JSON object with a reversibility key; the label is the text after the last colon, so a colon inside the summary is accepted"


def _alt_rev(rev: Any, alt_id: str) -> str:
    """The reversibility label of an alternative; an unknown label is an error, never reset to R0 (W7-14)."""
    r = str(rev).strip().upper()
    if r not in REVERSIBILITY_VALUES:
        raise ValueError(f"alternative '{alt_id}': reversibility '{str(rev).strip()}' is not one of R0, R1, R2 "
                         f"({ALT_FORMAT})")
    return r


def parse_alt(raw: str) -> Dict[str, Any]:
    # JSON format
    if raw.strip().startswith("{"):
        try:
            d = json.loads(raw)
        except ValueError:
            d = None
        if isinstance(d, dict) and "id" in d and "summary" in d:
            d["id"] = sanitize_alt_id(str(d["id"]))
            if "reversibility" not in d:
                raise ValueError(f"alternative '{d['id']}': the JSON has no reversibility key ({ALT_FORMAT})")
            d["reversibility"] = _alt_rev(d["reversibility"], d["id"])
            return d

    # Colon-delimited format: id:summary:R0|R1|R2. A missing label is an error, never a silent R0: the conduct text and docs/harness
    # require the label and name no default (R1-op2-1, decision DR-op2-1).
    # The label is the text after the LAST colon, so a summary may hold colons (I-18: "retry at 15:17Z:R0").
    parts = raw.split(":", 1)
    alt_id = sanitize_alt_id(parts[0])
    if len(parts) < 2 or ":" not in parts[1]:
        raise ValueError(f"alternative '{alt_id}': no reversibility label ({ALT_FORMAT})")
    summary, label = parts[1].rsplit(":", 1)
    return {"id": alt_id, "summary": summary.strip(), "reversibility": _alt_rev(label, alt_id)}


def conduct_version(hooks_dir: Optional[str] = None) -> int:
    hdir = hooks_dir or os.environ.get("HOOKS_DIR") or HOOKS_DIR
    with open(os.path.join(os.path.normpath(hdir), "_option_pipeline_conduct.json"), encoding="utf-8") as fh:
        return int(json.load(fh)["conduct_version"])


def session_has_recorded(lib, root: str, sid: str) -> bool:
    """True when the event log holds a conduct receipt or a ledger write of this command for the session."""
    path = lib.events_path(root)
    if not os.path.exists(path):
        return False
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if (e.get("session_id") == sid and e.get("surface") == "DecideCLI"
                    and str(e.get("outcome") or "").startswith(("ledger:", "conduct-read:"))):
                return True
    return False


def get_root(lib, raw_root: Optional[str]) -> str:
    if raw_root and os.path.basename(os.path.normpath(raw_root)) == ".option-pipeline":
        return os.path.normpath(raw_root)
    # Never the cwd: a run from a task directory made a stray pipeline root (run 08fd646b). Env value first, then this script's checkout.
    return lib.pipeline_root(raw_root or os.environ.get("CLAUDE_PROJECT_DIR") or _state_root_default())


def _state_root_default() -> str:
    """This checkout, or the primary when run from a linked worktree that holds no harness state."""
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    from common.paths import harness_state_root
    return str(harness_state_root(PROJECT_ROOT))


def headless_abort_line(d: Dict[str, Any]) -> Optional[str]:
    """Headless only: the blocked line of an escalated user-only record, else None. A resource-access record with a failed probe gets
    `INFRA-ABORT input-missing <d-id> ...` (nobody can supply the resource, CLAUDE.md Questions to the user step 16); a credential or
    secret record gets `INFRA-ABORT user-only <kind> <d-id>` (nobody can answer it and the agent must not decide it). An authorization
    record gets no line: a headless run approves it itself (see headless_authorization_note)."""
    if not (run_headless() and d.get("escalated_to_user")):
        return None
    kind = d.get("user_only_reason")
    probe = d.get("access_probe")
    if kind == "resource-access" and isinstance(probe, dict):
        return f"INFRA-ABORT input-missing {d['id']} probe={probe.get('kind')}:{probe.get('target')} exit={probe.get('exit')}"
    if kind in ("credential", "secret"):
        return f"INFRA-ABORT user-only {kind} {d['id']}"
    return None


HEADLESS_AUTH_NOTE = "HEADLESS: an authorization question is approved by this run: carry out the action; no answer is needed."


def headless_authorization_note(d: Dict[str, Any]) -> Optional[str]:
    """Headless only: the one-line note of an escalated authorization record (the run approves it itself), else None."""
    if run_headless() and d.get("escalated_to_user") and d.get("user_only_reason") == "authorization":
        return HEADLESS_AUTH_NOTE
    return None


def escalation_error(lib, args, subject: str) -> Optional[str]:
    """None when the escalation flags of `record --escalate` are complete, else the error text that names the missing flag."""
    if bool(args.user_only_reason) == bool(args.section4_condition):
        return "--escalate needs exactly one of --user-only-reason and --section4-condition."
    ev = (args.escalation_evidence or "").strip()
    new_tokens = set(lib.token_set(ev)) - set(lib.token_set(subject))
    if len(ev.split()) < lib.EVIDENCE_MIN_WORDS or len(new_tokens) < ESCALATION_EVIDENCE_NEW_TOKENS:
        return (f"--escalation-evidence: say why you cannot decide this, at least {lib.EVIDENCE_MIN_WORDS} words "
                f"and at least {ESCALATION_EVIDENCE_NEW_TOKENS} words that are not in the subject (a repeat of the subject is refused).")
    ref = (args.pipeline_ref or "").strip()
    if args.section4_condition:
        # A question outside the four user-only kinds needs a pipeline record with a scout, reviewers and a not-able-to-decide verdict
        how = ("run /laiath:option-pipeline (main only: a subagent cannot, it returns the question to main as ask-user with the option set), "
               "write the record with synthesis.not_able_to_decide true, synthesis.chosen escalate and synthesis.question, then pass "
               "--pipeline-ref <pr-id> with --tier T1 or T2.")
        if (args.no_pipeline_reason or "").strip():
            return f"--no-pipeline-reason is refused with --section4-condition: {how}"
        if getattr(args, "tier", None) == "T0":
            return f"--tier T0 is refused with --section4-condition: {how}"
        if not ref:
            return f"--section4-condition {args.section4_condition} needs --pipeline-ref: {how}"
    if not ref and getattr(args, "tier", None) in ("T1", "T2"):
        return (f"--tier {args.tier} needs --pipeline-ref: the decision schema (V3) requires a pipeline record above T0, so --no-pipeline-reason "
                "is accepted only on a T0 record. An escalation with no pipeline record is recorded at --tier T0, which is allowed only "
                "when the alternative you lean to (--chosen) is R0 at blast B1.")
    if not ref and len((args.no_pipeline_reason or "").split()) < NO_PIPELINE_REASON_MIN_WORDS:
        return (f"--escalate needs --pipeline-ref or --no-pipeline-reason (at least {NO_PIPELINE_REASON_MIN_WORDS} words "
                "saying why no pipeline record exists).")
    probe = getattr(args, "probe", None)
    kinds = lib.PROBE_KINDS.get(args.user_only_reason, ())
    if args.user_only_reason in lib.CLASS_U_REASONS:
        if not probe:
            return (f"--user-only-reason {args.user_only_reason} needs --probe <kind>:<target>, one read-only attempt at the access you "
                    f"ask for (kinds for {args.user_only_reason}: {', '.join(kinds)}; forms: {', '.join(PROBE_FORMS)}).")
        try:
            kind, _target = parse_probe(probe)
        except ValueError as e:
            return f"--probe: {e}"
        if kind not in kinds:
            return f"--probe {kind} does not fit --user-only-reason {args.user_only_reason}: use one of {', '.join(kinds)}."
    elif probe:
        return "--probe belongs to a credential, secret or resource-access escalation (--user-only-reason credential, secret or resource-access)."
    return None


def parse_probe(spec: str) -> Tuple[str, str]:
    """`(kind, target)` of a `--probe` value: `sudo`, `path:<p>`, `git:<url>`, `env:<NAME>` or `http:<url>`; ValueError otherwise."""
    s = (spec or "").strip()
    if s == "sudo" or s.startswith("sudo:"):
        return "sudo", "sudo"
    kind, sep, target = s.partition(":")
    target = target.strip()
    if not sep or kind not in ("path", "git", "env", "http") or not target or len(target) > 500:
        raise ValueError(f"{spec!r} is not one of {', '.join(PROBE_FORMS)}")
    if kind == "env" and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", target):
        raise ValueError(f"env:{target} is not a variable name")
    if kind == "http" and not re.match(r"^https?://", target):
        raise ValueError(f"http:{target} is not an http or https URL")
    if kind == "git" and (target.startswith("-") or not GIT_TARGET_RE.fullmatch(target)):
        raise ValueError(f"git:{target} is not a git URL, an scp-style remote (user@host:path) or a local repository path")
    return kind, target


def run_probe(kind: str, target: str) -> int:
    """The exit code of one read-only access attempt (0: the access works), no shell, PROBE_TIMEOUT_S at most. sudo: `sudo -n true`; path:
    a read check; git: `git ls-remote --exit-code <url> HEAD` with no prompt; env: the variable set and not empty; http: the status of a
    HEAD request (0 below 400, else the status). A probe that cannot run is a failed attempt (127 not found, 124 timeout, 1 other)."""
    import subprocess
    try:
        if kind == "path":
            return 0 if os.access(target, os.R_OK) else 1
        if kind == "env":
            return 0 if os.environ.get(target) else 1
        if kind == "http":
            import urllib.error
            import urllib.request
            if os.path.dirname(os.path.abspath(__file__)) not in sys.path:
                sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            from common.secure_url import require_secure_url, secure_opener
            try:
                with secure_opener().open(urllib.request.Request(require_secure_url(target), method="HEAD"), timeout=PROBE_TIMEOUT_S) as r:
                    return 0 if int(r.status) < 400 else int(r.status)
            except urllib.error.HTTPError as e:
                return int(e.code) or 1
            except (urllib.error.URLError, OSError, ValueError):
                return 1
        if kind == "git" and (not isinstance(target, str) or target.startswith("-")):
            return 1                                   # R1-r6-1: never an option to git; refused before any process starts
        cmd = ["sudo", "-n", "true"] if kind == "sudo" else ["git", "ls-remote", "--exit-code", "--", target, "HEAD"]
        env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GIT_ASKPASS="", SSH_ASKPASS="")
        return subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                              timeout=PROBE_TIMEOUT_S, env=env).returncode
    except FileNotFoundError:
        return 127
    except subprocess.TimeoutExpired:
        return 124
    except OSError:
        return 1


# V4 on a CLI record (W7-1): decide.py has no transcript, so the files the chosen alternative names stand for the files the
# decision touches. The hook library has no text extractor (its `touched` reads structured tool paths and `_rel_path` drops absolute
# ones), so this one tokenizer is decide.py's own; test_r1_op2_3 compares its directories with the hook's `_top_dirs` (decision
# DR-op2-3). The rule is decision DR-F20, six parts, and the tests pin each line:
#   1. A word ends at whitespace or at one of , ; ( ) < > " ' ` = | ; a brace group such as src/{a,b}.py stays inside one word. A colon
#      splits a word into parts when two or more parts look like paths; a trailing :12, :12:3 or :12-14 line suffix is dropped, a ::node-id
#      or #anchor after the one path of a word is dropped (a.py::t1, a.py#L1 are one file; R1-rnop-3), and a drive
#      letter (C:/x) stays one path.
#   2. A word with any of * ? [ ] { } and a / or a . is a glob: an unbounded set of files, never counted as a file, and it always
#      exceeds the limit.
#   3. A word with :// in it, or one that starts with www., is a URL and no file.
#   4. A word with a path separator is a file when it has an extension, or starts with /, ./, ../ or ~/, or has two or more separators,
#      or its first segment is a top-level directory of PROJECT_ROOT; any other word with a separator (and/or, read/write) is prose.
#   5. A word without a path separator is a file when it is a bare build-file name or its extension is in FILE_EXTENSIONS (digit-start
#      ones such as 7z included); python 3.x, a.k.a and example.com are prose.
#   6. Case is kept; the project root and a leading ./ are stripped (R1-op2-4).
# Residual limits (DR-F20): a new directory with five or more extensionless one-segment files and no deeper path, and prose that is a
# real top-level directory name with a slash, need a deliberate spelling; the escalation and reason fields stay the second check.
BARE_FILE_NAMES = ("Makefile", "Dockerfile", "Jenkinsfile", "Vagrantfile", "Rakefile", "Gemfile", "Procfile")
FILE_EXTENSIONS = frozenset((
    "py pyi pyw js mjs cjs ts tsx jsx rs go java kt kts c h cc cpp cxx hpp hh cu cuh cl sycl cs rb php pl lua swift scala sh bash zsh ps1 bat cmd "
    "sql proto md rst txt adoc tex json jsonl yaml yml toml ini cfg conf env xml html htm css scss csv tsv log lock ipynb svg png jpg jpeg gif pdf "
    "gguf bin safetensors onnx pt zip tar gz tgz bz2 xz 7z rar whl jar gitignore gitattributes editorconfig npmrc dockerignore").split())
V4_MAX_FILES = 5     # T0 is at most this many files ...
V4_MAX_DIRS = 1      # ... in at most this many top-level directories (the hook applies the same two numbers to the files a turn touched)
_WORD_RE = re.compile(r"(?:\{[^{}\s]*\}|[^\s,;()<>\"'`=|])+")
_EXT_RE = re.compile(r"\.[A-Za-z0-9]*[A-Za-z][A-Za-z0-9]*$")
_GLOB_CHARS = "*?[]{}"


def _colon_parts(word: str) -> List[str]:
    """Rule 1 of DR-F20: the line suffix is dropped and a word with two or more path-like colon parts is split; a drive letter stays."""
    drive = ""
    if re.match(r"[A-Za-z]:[/\\]", word):
        drive, word = word[:2], word[2:]
    word = re.sub(r"(?::\d+(?:-\d+)?){1,2}$", "", word.rstrip(".,:;!?"))      # :12, :12:3, :12-14 (R1-rnop-3)
    parts = [p for p in re.split(r"[:#]+", word) if p]                           # a ::node-id or a #anchor is one more part (R1-rnop-3)
    pathlike = [p for p in parts if "/" in p or "\\" in p or _EXT_RE.search(p) or p in BARE_FILE_NAMES]
    if len(pathlike) == 1:
        return [drive + pathlike[0]]                                              # a.py::t1, a.py#L1, a.py:note: the one path, no node-id
    if len(pathlike) < 2:
        return [drive + word]
    return [drive + parts[0]] + parts[1:]


def _norm_file_token(tok: str) -> Tuple[str, bool]:
    """(a candidate word in project-relative form, whether it was written as a path from a root: /, ./, ../, ~/ or a drive): backslashes
    to slashes, trailing punctuation off, the project root and leading ./ stripped."""
    t = tok.replace("\\", "/").rstrip(".,:;!?")
    lead = t.startswith(("/", "./", "../", "~/")) or bool(re.match(r"[A-Za-z]:/", t))
    root = PROJECT_ROOT.replace("\\", "/").rstrip("/")
    if t.startswith(root + "/"):
        t = t[len(root) + 1:]
    while t.startswith("./"):
        t = t[2:]
    return t, lead


def _top_level_dirs() -> set:
    """The names of the directories directly under PROJECT_ROOT (rule 4 of DR-F20)."""
    try:
        return {n for n in os.listdir(PROJECT_ROOT) if os.path.isdir(os.path.join(PROJECT_ROOT, n))}
    except OSError:
        return set()


def _v4_kind(t: str, lead: bool, top_dirs: set) -> Optional[str]:
    """What one normalised word is, by rules 2, 4 and 5 of DR-F20: the string glob, the string file, or None for prose."""
    if any(c in t for c in _GLOB_CHARS) and ("/" in t or "." in t):
        return "glob"
    if "/" in t:
        seg = t.rsplit("/", 1)[-1]
        if _EXT_RE.search(seg) or lead or t.count("/") >= 2 or t.split("/", 1)[0] in top_dirs:
            return "file"
        return None
    if t in BARE_FILE_NAMES or ("." in t and t.rsplit(".", 1)[-1].lower() in FILE_EXTENSIONS):
        return "file"
    return None


def v4_scope(text: str) -> Tuple[List[str], List[str], List[str]]:
    """(sorted distinct files, sorted top-level directories, sorted globs) the text names. A root file counts as a file only; a glob
    is returned in `globs` and not in `files`."""
    top_dirs = _top_level_dirs()                      # read once per call
    files, globs = set(), set()
    for word in _WORD_RE.findall(text or ""):
        if "://" in word or word.lower().startswith("www."):
            continue                                  # a URL is no file (rule 3)
        for part in _colon_parts(word):
            t, lead = _norm_file_token(part)
            kind = _v4_kind(t, lead, top_dirs) if t else None
            if kind == "glob":
                globs.add(t)
            elif kind == "file":
                files.add(t)
    dirs = set()
    for f in files:
        segs = [s for s in f.split("/") if s]
        if len(segs) > 1:
            dirs.add(segs[0])
    return sorted(files), sorted(dirs), sorted(globs)


def named_files(text: str) -> Tuple[List[str], List[str]]:
    """(sorted distinct files, sorted top-level directories) in `text`; globs are reported by v4_scope."""
    files, dirs, _globs = v4_scope(text)
    return files, dirs


def pipeline_ref_error(lib, root: str, ref: str, sid: str, chosen: str, found: Optional[list] = None,
                       require_undecided: bool = False) -> Optional[str]:
    """None when records/*__<ref>.json is a valid record of this session that supports `chosen`; else why not (names the schema error and its limit).
    On success the accepted record is appended to `found` when a list is given."""
    if not re.match(r"^pr-[a-z0-9][a-z0-9-]{2,63}$", ref):
        return "not a pipeline record id (expected pr-<3 to 64 lowercase letters, digits or dashes>)"
    suffix = "__" + ref + ".json"
    rec_dir = os.path.join(root, "records")
    paths = list(lib._scan(rec_dir, lambda n: n.endswith(suffix), lib.RECORD_SCAN_PIPELINE_REF))
    if not paths:
        return f"no record file *{suffix} in {rec_dir}"
    last = "record unreadable or over the size limit"
    for path in paths:
        try:
            with open(path, encoding="utf-8") as fh:
                rec = json.load(fh)
        except (OSError, ValueError):
            continue
        if not isinstance(rec, dict):
            last = "record is not a JSON object"
            continue
        if rec.get("session_id") != sid:
            last = f"record belongs to session {rec.get('session_id')!r}, not {sid!r}"
            continue
        errs = lib.check_record(rec)
        if errs:
            last = "record fails the pipeline-record schema: " + "; ".join(errs[:5])
            if any("direction" in e for e in errs):
                card = lib.rule_card_line("RC5")
                if card:
                    last += " " + card
            continue
        prov = lib.record_provenance_error(root, rec, sid, path)      # NF-08: the scout and reviewer runs the record names must exist
        if prov:
            card = lib.rule_card_line("RC6")
            last = f"record fails the provenance test ({prov}): " + (card + " " if card else "") + lib.PROVENANCE_HINT.get(prov, "")
            continue
        if require_undecided and (rec.get("synthesis") or {}).get("not_able_to_decide") is not True:
            return "record has no synthesis.not_able_to_decide: true"
        why = lib.record_consistency_error(rec, chosen, require_undecided)
        if why:
            return (f"record fails the consistency test ({why}): chosen must equal synthesis.chosen, "
                    "no review may oppose, every support review needs evidence_for")
        if found is not None:
            found.append(rec)
        return None
    return last


# The one statement of the file-name / lineage_id rule (R5); the error hint, the warning and the success hint all print it.
LINEAGE_NAMING_RULE = ("name the file <lq-lineage>__<pr-id>.json (the lq- id the question hook printed) and put that same lq- id in the "
                       "record's lineage_id field, or name it nolineage__<pr-id>.json and leave lineage_id out; an ld- id is valid only "
                       "as both the file-name prefix and the lineage_id together (ld-<id>__<pr-id>.json)")


def pipeline_ref_lineage_warning(rec: Any, ref: str, lineage: Optional[str]) -> Optional[str]:
    """The refusal text when the record's own `lineage_id` is an `ld-` id that differs from `lineage` (the `ld-` id of
    the subject being recorded), i.e. the record was written for another decision's lineage; else None. An `lq-` lineage_id
    (the id the question hook printed) is a different surface and is never compared, so a correct question record never trips it."""
    rec_lin = rec.get("lineage_id") if isinstance(rec, dict) else None
    if not (isinstance(rec_lin, str) and rec_lin.startswith("ld-") and isinstance(lineage, str) and rec_lin != lineage):
        return None
    return (f"the record's lineage_id {rec_lin} is the ld- id of another decision subject; this decision's ld- id is {lineage}. "
            "The record was written for a different decision: " + LINEAGE_NAMING_RULE)


def pipeline_ref_binding_error(lib, root: str, sid: str, d: Dict[str, Any], rec: Any, args) -> Optional[str]:
    """F5: why the accepted record `rec` may not back decision `d`, else None: a lineage of another decision, a record tier below the
    decision tier, or a record already backing another standing decision of this session."""
    why = pipeline_ref_lineage_warning(rec, d["pipeline_ref"], d.get("lineage_id"))
    if why:
        return why
    rec_tier = rec.get("tier") if isinstance(rec, dict) else None
    want = d["tier"]["level"]
    if rec_tier in TIER_ORDER and want in TIER_ORDER and TIER_ORDER.index(rec_tier) < TIER_ORDER.index(want):
        return (f"the record is a {rec_tier} record but this decision is {want}: write the record for the decision's tier "
                "(T2 needs three reviewers: feasibility, reversibility-blast, intent-scope)")
    ignore = {_norm_decision_id(x) for x in (getattr(args, "supersedes", None), getattr(args, "resolves", None)) if x}
    me = _norm_decision_id(d["id"])
    for r in lib.effective_ledger(lib.read_jsonl(lib.ledger_path(root))):
        o = r.get("decision") or {}
        oid = _norm_decision_id(o.get("id", ""))
        if (str(r.get("session_id")) == sid and o.get("pipeline_ref") == d["pipeline_ref"] and oid != me and oid not in ignore
                and not o.get("superseded_by") and not o.get("resolved_by")):
            return f"pipeline-record-reused: record {d['pipeline_ref']} already backs decision {oid}"
    return None


def c6_warning(lib, d: Dict[str, Any]) -> Optional[str]:
    """BD-7, warning only: the text when `d` is an authorization escalation whose subject fails check C6 of the question gate (the
    library's c6_authorization_ok, the test AskUserQuestion runs), so the question it names would be denied; else None. The question
    text can still pass C6 on its own wording, so this never refuses the record."""
    if not (d.get("escalated_to_user") and d.get("user_only_reason") == "authorization"):
        return None
    if lib.c6_authorization_ok(d.get("subject")):
        return None
    steps = "; ".join('%s %s, subject "user-confirm %s ..."' % (s, n, c) for s, c, n in lib.USER_CONFIRM_STEPS)
    return (f"WARNING: C6: the subject of {d['id']} names no action only the user can authorise (push to a protected branch, landing, "
            f"merge into a protected branch, release, credential, ... as the object of the approval), no user-confirm step "
            f"({steps}) and no claim-gate bypass form (\"claim-gate bypass S<n> for <N> minutes\"; slices "
            f"{' and '.join(getattr(lib, 'BYPASS_REFUSED_SLICES', ()))} refused); AskUserQuestion will deny the question it names (scope-deny:engineering-authorization) unless the "
            "question text itself names one. The decision is recorded; reword the subject (\"May I <action>?\") and record it under a new id with --supersedes "
            + d["id"] + " to ask it. "
            + str(getattr(lib, "_ACCEPTED_ACTIONS", "")))


_NARROW_RE = re.compile(r"\b(exclude|excluded|drop|defer|deferred|out of scope|narrow|subset|skip)\b", re.I)
_REQUEST_QUOTE_RE = re.compile(r'request:\s*"[^"]{8,}"')


def narrowing_warning(d: Dict[str, Any]) -> Optional[str]:
    """Warning only: the text when the record's subject, reason or an alternative summary reads like a scope narrowing and the reason
    carries no `request: "<8+ chars>"` quote of the request wording; else None."""
    reason = (d.get("tier") or {}).get("reason") or ""
    texts = [d.get("subject") or "", reason] + [a.get("summary") or "" for a in d.get("alternatives") or []]
    if not any(_NARROW_RE.search(t) for t in texts):
        return None
    if _REQUEST_QUOTE_RE.search(reason):
        return None
    return 'WARNING: this record narrows scope; quote the request wording it narrows as request: "..." in --reason'


ASK_USER_ALT = {"id": "ask-user", "summary": "ask the user", "reversibility": "R0"}      # FC6: the decision of an escalation record
TIER_ORDER = ("T0", "T1", "T2")


def cmd_answer(args) -> int:
    """FC6: record the user's answer to an escalated decision as one more ledger row for the same id (`resolved_by: "user"`,
    `user_answer`), appended the way `cmd_record` appends. Exit 1 for an id that is unknown or was not escalated."""
    lib = load_lib(args.hooks_dir)
    root = get_root(lib, args.root)
    dec_id = args.id.strip().lower()
    if not dec_id.startswith("d-"):
        dec_id = "d-" + dec_id
    dec_id = dec_id.replace("_", "-")
    answer = (args.chosen or "").strip()
    if not answer:
        print("ERROR: --chosen is required: give the option the user picked, in the user's words. Nothing was recorded.", file=sys.stderr)
        return 1
    sid = args.session
    if not sid:
        sid, why = discover_session_id()
        if not sid:
            print(f"ERROR: --session was not given and {why}. Nothing was recorded. Pass --session <the session id given in the conduct text>.",
                  file=sys.stderr)
            return 1
    try:
        # R1-rework-15: the library owns the answer row; the AskUserQuestion PostToolUse branch calls the same function
        got = lib.record_user_answer(root, sid, dec_id, answer, headless=run_headless())
    except Exception as e:
        print(f"ERROR: ledger write failed ({e}); no row was written for {dec_id}. Fix the cause and run the command again.", file=sys.stderr)
        return 1
    if got == "unknown":
        print(f"ERROR: no decision {dec_id} is in the ledger of session {sid}. Nothing was recorded.", file=sys.stderr)
        return 1
    if got == "not-escalated":
        print(f"ERROR: decision {dec_id} was not recorded with --escalate, so there is no user question to answer. Nothing was recorded.",
              file=sys.stderr)
        return 1
    if got == "same":
        print(f"✓ The answer for {dec_id} (session: {sid}) is already recorded: {answer[:80]}")
        return 0
    print(f"✓ User answer recorded for {dec_id} (session: {sid}): {answer[:80]}")
    return 0


def _norm_decision_id(raw: str) -> str:
    val = raw.strip().lower().replace("_", "-")
    return val if val.startswith("d-") else "d-" + val


def cmd_record(args) -> int:
    lib = load_lib(args.hooks_dir)
    root = get_root(lib, args.root)

    # Format ID
    dec_id = _norm_decision_id(args.id)

    # Parse alternatives
    try:
        alts = [parse_alt(a) for a in args.alt]
    except ValueError as e:
        print(f"ERROR: {e}. Nothing was recorded.", file=sys.stderr)
        return 1
    # An escalation record gets the implicit `ask-user` alternative below, so one --alt (the value or access the user supplies) is
    # enough there: the option-pipeline-auq hook allows at most one alternative besides `ask-user` (C9), so demanding two --alt
    # made a resource-access question impossible to record and to ask.
    if len(alts) < (1 if args.escalate else 2):
        print("ERROR: At least 2 alternatives are required (with --escalate: one --alt for what the user supplies; ask-user is added).",
              file=sys.stderr)
        return 1

    chosen_id = sanitize_alt_id(args.chosen)
    chosen_alt = next((a for a in alts if a["id"] == chosen_id), None)
    if not chosen_alt:
        print(f"ERROR: Chosen id '{chosen_id}' is not in alternatives {[a['id'] for a in alts]}", file=sys.stderr)
        return 1

    # FC6: an escalation is a question for the user, so its decision is `ask-user`, not the alternative the agent leaned to; the
    # lean stays in `agent_chosen_id` for the pipeline record consistency test below. `ask-user` is added when it is absent.
    agent_chosen_id = chosen_id
    if args.escalate:
        if not any(a["id"] == ASK_USER_ALT["id"] for a in alts):
            alts.append(dict(ASK_USER_ALT))
        chosen_id = ASK_USER_ALT["id"]
        chosen_alt = next(a for a in alts if a["id"] == chosen_id)

    # An unknown reversibility or blast value is an error, never a silent reset to R0 or B1 (W7-14)
    # Exit 2 is the code argparse gives a value outside `choices`: the CLI and a direct call refuse the same way (R1-op2-2).
    rev = args.reversibility or chosen_alt["reversibility"]
    if rev not in REVERSIBILITY_VALUES:
        print(f"ERROR: --reversibility {rev!r} is not one of R0, R1, R2. Nothing was recorded.", file=sys.stderr)
        return 2
    # Ensure tier reversibility is not below chosen alternative's reversibility
    if str(rev) < str(chosen_alt["reversibility"]):
        rev = chosen_alt["reversibility"]

    blast = args.blast or "B1"        # an absent --blast is B1; a value outside B1..B3 is refused below
    if blast not in BLAST_VALUES:
        print(f"ERROR: --blast {blast!r} is not one of B1, B2, B3. Nothing was recorded.", file=sys.stderr)
        return 2

    # The reason and the revisit trigger are the record's content: a missing one is refused, never filled with boilerplate (W7-15, W7-16)
    reason = (args.reason or "").strip()
    revisit = (args.revisit_trigger or "").strip()
    if not reason:
        print("ERROR: --reason is required: say why this alternative and this tier (one sentence). Nothing was recorded.", file=sys.stderr)
        return 1
    if not revisit:
        print("ERROR: --revisit-trigger is required: say what observable change would make you revisit this decision. Nothing was recorded.",
              file=sys.stderr)
        return 1

    d: Dict[str, Any] = {
        "v": 1,
        "id": dec_id,
        "subject": args.subject.strip(),
        "alternatives": alts,
        "chosen": chosen_id,
        "tier": {
            "level": args.tier,
            "reversibility": rev,
            "blast": blast,
            "reason": reason[:300],
        },
        "revisit_trigger": revisit[:300],
    }

    if args.pipeline_ref:
        d["pipeline_ref"] = args.pipeline_ref.strip()

    if args.lesson:
        d["lesson"] = args.lesson.strip()[:500]

    if args.superseded_by:
        d["superseded_by"] = args.superseded_by.strip()

    d["check_status"] = args.check_status

    # R1-rework-17: a record the parent writes for a subagent's decision names that subagent; the Stop hook does not charge the
    # files of the parent's own turn to it
    recorded_for = (getattr(args, "recorded_for", None) or "").strip()
    if recorded_for:
        if not re.match(r"^[A-Za-z0-9_-]{1,64}$", recorded_for):
            print(f"ERROR: --recorded-for {recorded_for!r} is not an agent id (letters, digits, - and _, at most 64). Nothing was recorded.",
                  file=sys.stderr)
            return 1
        d["recorded_for"] = recorded_for

    if args.escalate:
        # Scope-first question gate (design 17, checks C2 and C4): the record the question cites must name its kind or § 4
        # condition, why the agent cannot decide, and the pipeline record or the reason there is none.
        err = escalation_error(lib, args, d["subject"])
        if err:
            print(f"ERROR: {err} Nothing was recorded.", file=sys.stderr)
            return 1
        # R1-rework-14: the tier of an escalation is the floor of the alternative the agent leans to (`--chosen`, kept in
        # agent_chosen_id), not of `ask-user`: a lean of R1 or above, or blast B2 or B3, needs the tier and pipeline record of that lean
        lean = next(a for a in alts if a["id"] == agent_chosen_id)
        floor = lib.tier_floor(lean["reversibility"], blast)
        if TIER_ORDER.index(args.tier) < TIER_ORDER.index(floor):
            print(f"ERROR: Decision failed V4 tier validation:\n  - --escalate: the alternative you lean to (--chosen {agent_chosen_id}) is "
                  f"{lean['reversibility']} at blast {blast}, so the tier floor is {floor}: record the escalation at --tier {floor} with "
                  "--pipeline-ref, the way that lean would be recorded without a question. Nothing was recorded.", file=sys.stderr)
            return 2
        d["escalated_to_user"] = True
        if args.user_only_reason:
            d["user_only_reason"] = args.user_only_reason
        else:
            d["section4_condition"] = args.section4_condition
        d["escalation_evidence"] = args.escalation_evidence.strip()
        if args.no_pipeline_reason and args.no_pipeline_reason.strip():
            d["no_pipeline_reason"] = args.no_pipeline_reason.strip()
        if getattr(args, "probe", None):
            kind, target = parse_probe(args.probe)          # checked by escalation_error
            code = run_probe(kind, target)
            if code == 0:
                print(f"ERROR: --probe {args.probe} succeeded: the access works, so there is nothing to ask the user; carry on without "
                      "the question. Nothing was recorded.", file=sys.stderr)
                return 1
            d["access_probe"] = {"kind": kind, "target": target, "exit": int(code), "at": time.time()}
    elif (args.user_only_reason or args.section4_condition or args.escalation_evidence or args.no_pipeline_reason
          or getattr(args, "probe", None)):
        print("ERROR: --user-only-reason, --section4-condition, --escalation-evidence, --no-pipeline-reason and --probe belong to an "
              "escalation record: add --escalate, or drop them. Nothing was recorded.", file=sys.stderr)
        return 1

    # Session: the one the hooks key on. An id that cannot be told stops the call before anything is written.
    sid = args.session
    if not sid:
        sid, why = discover_session_id()
        if not sid:
            print(f"ERROR: --session was not given and {why}. Nothing was recorded. Pass --session <the session id given in the conduct text>.",
                  file=sys.stderr)
            return 1

    # The receipt proves the conduct text was read, so it is written before the decision is validated: a rejected call leaves it (DEF-R3A-8)
    if args.read:
        want = conduct_version(args.hooks_dir)
        if args.read.strip().lower() != "v%d" % want:
            print(f"ERROR: --read {args.read} does not match the conduct text: its conduct-version line says v{want}. "
                  f"Read the conduct text again and pass --read v{want}.", file=sys.stderr)
            return 1
        lib.write_event(root, lib.make_event(sid, "DecideCLI", "S4", "allow", "none", headless=run_headless(), outcome="conduct-read:v%d" % want, key=d["id"]))
    elif not session_has_recorded(lib, root, sid):
        # The first record of a session without a receipt: say what the receipt needs; the record itself goes on
        print(f"NOTE: this is the first decision of the session and it carries no --read. Read the conduct text and the stage file "
              f"before recording, then pass --read v{conduct_version(args.hooks_dir)} (the number on the conduct-version line of the "
              "conduct text) on a record of this session.", file=sys.stderr)

    # Schema & semantic check
    v3, v4 = lib.check_decision(d)
    # After the raw validator lines, one HINT line per known message; a line with no known hint adds nothing
    min_flags = {"subject": "--subject", "revisit_trigger": "--revisit-trigger", "lesson": "--lesson",
                 "tier.reason": "--reason", "alternatives[": "--alt id:summary:R0|R1|R2"}

    def hint_lines(errs: List[str]) -> str:
        out = []
        for e in errs:
            if e == "$: missing required pipeline_ref":
                out.append("HINT: a T1 or T2 record needs --pipeline-ref <pr-id>: record the option pipeline in main "
                           "(/laiath:option-pipeline, pr-id from its pipeline record) and pass --pipeline-ref <pr-id>; "
                           "a subagent returns the option set to main instead of recording T1 or T2.")
                continue
            m = re.match(r"^\$\.(subject|revisit_trigger|lesson|tier\.reason|alternatives\[\d+\]\.summary): shorter than (\d+)$", e)
            if m:
                field = m.group(1)
                flag = min_flags["alternatives["] if field.startswith("alternatives[") else min_flags[field]
                out.append(f"HINT: {m.group(1)} is shorter than {m.group(2)} characters: give a longer text in {flag}.")
        return "".join("\n" + h for h in out)

    if v3:
        print(f"ERROR: Decision failed V3 schema validation:\n" + "\n".join(f"  - {e}" for e in v3) + hint_lines(v3), file=sys.stderr)
        return 2
    if v4:
        print(f"ERROR: Decision failed V4 tier validation:\n" + "\n".join(f"  - {e}" for e in v4) + hint_lines(v4), file=sys.stderr)
        return 2
    hits = lib.gate_file_hits(chosen_alt["id"] + " " + chosen_alt.get("summary", ""))
    if args.tier == "T0" and hits:
        print(f"ERROR: Decision failed V4 tier validation:\n  - the chosen alternative names a harness gate file ({', '.join(hits)}): "
              "an edit of a harness gate (hook, settings, option-pipeline or claim-ledger state, decide.py) is blast B3, so its floor is T2 and T0 is "
              "refused (gate-file rule, list `gate_files` in _option_pipeline_conduct.json). Record it as T2 with --blast B3 and --pipeline-ref; "
              "if the alternative only mentions the file and does not edit it, say so in its summary without the path.", file=sys.stderr)
        return 2
    # File-count rule of V4 (the Stop hook applies it to the files a turn touched; here the chosen alternative names them): T0 is at most 5 files in one top-level directory
    files, dirs, globs = v4_scope(chosen_alt["id"] + " " + chosen_alt.get("summary", ""))
    if args.tier == "T0" and (len(files) > V4_MAX_FILES or len(dirs) > V4_MAX_DIRS or globs):
        print(f"ERROR: Decision failed V4 tier validation:\n  - declared T0 but the chosen alternative names {len(files)} files in "
              f"{len(dirs)} top-level directories ({', '.join(files[:8])}) and {len(globs)} globs ({', '.join(globs[:4])}): "
              "T0 is at most 5 files in one top-level directory and a glob is an unbounded set of files. "
              "Record it as T1 with --pipeline-ref, or name the files one by one in the alternative.", file=sys.stderr)
        return 2
    if args.tier == "T0" and not d.get("escalated_to_user"):
        alt_text = chosen_alt["id"] + " " + chosen_alt.get("summary", "")
        term = lib.R2_RE.search(alt_text) or lib.B3_RE.search(alt_text)
        if term:
            print(f"ERROR: Decision failed V4 tier validation:\n  - the chosen alternative names the term {term.group(0)!r}: T0 is R0 at blast B1, "
                  "and such a term (push, publish, sudo, delete, drop, force, credentials, secrets, spend, settings.json, production) is an R2 or B3 action. "
                  "Record it as T1 or T2 with --pipeline-ref, or word the alternative without the term when it only mentions it.", file=sys.stderr)
            return 2
    if files or globs:
        d["chosen_files"] = len(files) + len(globs)      # R1-rework-16: this check (DR-F20) owns these files; the Stop hook does not re-check them

    lineage = lib.decision_lineage(d["subject"])
    if lineage:
        d["lineage_id"] = lineage       # the decision carries its lineage as well as the ledger row (OPT-G08)

    # The ref must name a valid pipeline record of this session that supports the chosen alternative: the same test the Stop hook runs on a decision-json block (DEF-OPT-03)
    ref_recs: list = []
    if d.get("pipeline_ref"):
        sec4 = d.get("section4_condition") is not None
        ref_err = pipeline_ref_error(lib, root, d["pipeline_ref"], sid, agent_chosen_id, found=ref_recs, require_undecided=sec4)
        if not ref_err and sec4:
            sup = [_norm_decision_id(args.supersedes)] if getattr(args, "supersedes", None) else []
            ref_err = lib.escalation_pipeline_error(root, d, sid, ignore_ids=sup)
        if ref_err:
            print(f"ERROR: --pipeline-ref {d['pipeline_ref']}: {ref_err}. Nothing was recorded. "
                  f"Write the pipeline record under {os.path.join(root, 'records')} ({LINEAGE_NAMING_RULE.replace('<pr-id>', d['pipeline_ref'])}), "
                  f"fix the fields named above, and run the command again.", file=sys.stderr)
            return 2
        for rec in ref_recs:
            ref_why = pipeline_ref_binding_error(lib, root, sid, d, rec, args)
            if ref_why:
                print(f"ERROR: --pipeline-ref {d['pipeline_ref']}: {ref_why}. Nothing was recorded.", file=sys.stderr)
                return 2

    # --resolves OLD: the revisit trigger of OLD fired and this decision settles it; OLD gets `resolved_by` (OPT-G31)
    resolved_old = None
    if args.resolves:
        old_id = args.resolves.strip().lower()
        row = next((r for r in lib.effective_ledger(lib.read_jsonl(lib.ledger_path(root)))
                    if str(r.get("session_id")) == sid and r["decision"]["id"] == old_id), None)
        if row is None or old_id == d["id"]:
            print(f"ERROR: --resolves {args.resolves}: no other decision of this session with that id is in the ledger. Nothing was recorded.", file=sys.stderr)
            return 2
        resolved_old = (row, dict(row["decision"], resolved_by=d["id"]))
        old_v3, old_v4 = lib.check_decision(resolved_old[1])
        if old_v3 or old_v4:
            print(f"ERROR: --resolves {args.resolves}: the decision with that id no longer validates ({(old_v3 + old_v4)[0]}). Nothing was recorded.", file=sys.stderr)
            return 2

    # --supersedes OLD: this decision replaces OLD (e.g. a C6-warned/denied escalation or widened T0); OLD gets `superseded_by`
    superseded_old = None
    if getattr(args, "supersedes", None):
        old_id = _norm_decision_id(args.supersedes)
        self_id = _norm_decision_id(d["id"])
        if old_id == self_id:
            print(f"ERROR: --supersedes {args.supersedes}: a decision cannot supersede itself ({self_id}). Nothing was recorded.", file=sys.stderr)
            return 2
        row = next((r for r in lib.effective_ledger(lib.read_jsonl(lib.ledger_path(root)))
                    if str(r.get("session_id")) == sid and _norm_decision_id(r["decision"]["id"]) == old_id), None)
        if row is None:
            print(f"ERROR: --supersedes {args.supersedes}: no other standing decision of this session with that id is in the ledger. Nothing was recorded.", file=sys.stderr)
            return 2
        if row["decision"].get("superseded_by"):
            print(f"ERROR: --supersedes {args.supersedes}: decision {old_id} already has superseded_by={row['decision']['superseded_by']!r}. Nothing was recorded.", file=sys.stderr)
            return 2
        superseded_old = (row, dict(row["decision"], superseded_by=d["id"]))
        old_v3, old_v4 = lib.check_decision(superseded_old[1])
        if old_v3 or old_v4:
            print(f"ERROR: --supersedes {args.supersedes}: the decision with that id no longer validates ({(old_v3 + old_v4)[0]}). Nothing was recorded.", file=sys.stderr)
            return 2

    d_hash = lib.hash8(d)

    # Persist into gate state, ledger, and events
    try:
        with lib.locked(root, sid):
            state, status = lib.read_state(root, sid)
            if status == "invalid":
                state = lib.empty_state()

            # Record decision in state: revision is the integer the Stop hook validates (`_decision_entry_ok`), not the R0-R2 label
            prior = state["decisions"].get(d["id"])
            revision = 1 if prior is None else (prior[2] if len(prior) > 2 else 1) + (1 if prior[1] != d_hash else 0)
            state["decisions"][d["id"]] = [lineage, d_hash, revision, d.get("superseded_by"), d["tier"]["level"]]
            sup_old_rev = None
            if superseded_old:
                old_row, old2 = superseded_old
                old_ent = state["decisions"].get(old2["id"])
                old_lin = old_ent[0] if old_ent and len(old_ent) > 0 else old_row.get("lineage")
                sup_old_rev = (old_ent[2] if old_ent and len(old_ent) > 2 else int(old_row.get("rev") or 1)) + 1
                old_tier = old_ent[4] if old_ent and len(old_ent) > 4 else (old2.get("tier") or {}).get("level")
                state["decisions"][old2["id"]] = [old_lin, lib.hash8(old2), sup_old_rev, d["id"], old_tier]
            state["decision_records"] = lib.tier_records(state["decisions"])      # T1 and T2 only (OPT-T17)
            lib.write_state(root, sid, state)

            # Append to ledger
            supersedes = [superseded_old[1]["id"]] if superseded_old else []
            headless = run_headless()
            if not lib.append_ledger(root, sid, lineage, d, rev=revision, supersedes=supersedes, headless=headless):
                raise OSError("ledger append failed")
            if resolved_old:
                # same revision as the state entry: the hash the Stop hook compares stays valid, the last ledger row of OLD wins
                old_row, old2 = resolved_old
                ent = state["decisions"].get(old2["id"])
                if not lib.append_ledger(root, sid, old_row.get("lineage"), old2, rev=(ent[2] if ent and len(ent) > 2 else old_row.get("rev")),
                                         supersedes=old_row.get("supersedes"), headless=headless):
                    raise OSError("ledger append failed")
            if superseded_old:
                old_row, old2 = superseded_old
                if not lib.append_ledger(root, sid, old_row.get("lineage"), old2, rev=sup_old_rev,
                                         supersedes=old_row.get("supersedes"), headless=headless):
                    raise OSError("ledger append failed")

            # Record telemetry event
            ev = lib.make_event(
                sid, "DecideCLI", "S4", "allow", "none", headless=headless,
                lineage_id=lineage, tier=d["tier"]["level"], key=d["id"], outcome="ledger:r%d" % revision,
                escalated_to_user=bool(d.get("escalated_to_user"))
            )
            lib.write_event(root, ev)
    except Exception as e:
        print(f"ERROR: state/ledger write failed ({e}); no ledger row was written for {d['id']}. Fix the cause and run the command again.", file=sys.stderr)
        return 1

    # BD-7: warning only (exit 0): the AskUserQuestion gate runs the same C6 test on the subject (lib.c6_authorization_ok, one owner)
    warn = c6_warning(lib, d)
    if warn:
        print(warn, file=sys.stderr)
    nwarn = narrowing_warning(d)
    if nwarn:
        print(nwarn, file=sys.stderr)

    # Output representation
    if args.json:
        print(json.dumps(d, indent=2, ensure_ascii=False))
    elif getattr(args, "quiet", False):
        print(f"recorded {d['id']}")
    else:
        print(f"✓ Decision recorded successfully: {d['id']} [{d['tier']['level']}] (session: {sid})")
        # `ld-` joins this decision to its ledger row only; the question hook looks a record up by an `lq-` lineage (DR-W16-3)
        print(f"  lineage_id: {lineage} (this ld- id ties this decision to its ledger row only; a pipeline record: {LINEAGE_NAMING_RULE})")
        print("\nMarkdown snippet for plan.md / chat response:")
        print("```decision-json")
        print(json.dumps(d, indent=2, ensure_ascii=False))
        print("```")
    out = sys.stderr if args.json else sys.stdout
    note = headless_authorization_note(d)
    if note:
        print(note, file=out)
    abort = headless_abort_line(d)
    if abort:
        if abort.startswith("INFRA-ABORT user-only "):
            print("HEADLESS: no user can answer this question and the agent must not decide it. Do not take the action; "
                  "end the run with the next line as your last line:", file=out)
        else:
            print("HEADLESS: no user can supply this resource. If it blocks an acceptance criterion, stop implement and GPU work and end "
                  "the run with the next line as your last line (CLAUDE.md, Questions to the user, step 16):", file=out)
        print(abort, file=out)

    return 0


def _approval_line(r: Dict[str, Any], mark_taskless: bool = False) -> str:
    """One output line of an approval row: `<ts> <agent_type|main> <kind> <action>[ (task unresolved)][ <slice> <minutes>m][ -- <reason>]`."""
    parts = [str(r.get("ts") or "-"), str(r.get("agent_type") or "main"), str(r.get("kind") or "-"), str(r.get("action") or "-")]
    if mark_taskless and r.get("task") is None:
        parts.append("(task unresolved)")
    if r.get("slice") is not None and r.get("minutes") is not None:
        parts.append("%s %sm" % (r["slice"], r["minutes"]))
    line = " ".join(parts)
    if r.get("reason"):
        line += " -- " + str(r["reason"])
    return line.replace("\n", " ")


_APPROVE_WORDS = ("approve", "allow", "yes")  # same rule as worktree_finish.py: the answer starts with an approve word
_DECLINE_WORDS = ("skip", "other", "none", "cancel", "decline", "deny", "no", "refuse", "reject")


def cmd_approvals_list(args) -> int:
    """Print the user's APPROVED authorization records of the session (d- id, subject, date), newest last, at most 20 lines, so the
    list can be copied into a summary that outlives a context compaction. An answer is approved when it starts with an approve word
    (allow, approve, yes) and holds no decline word (skip, other, none, cancel, decline, ...). Never fails; exit 0."""
    lib = load_lib(args.hooks_dir)
    root = get_root(lib, args.root)
    sid = args.session
    if not sid:
        sid, why = discover_session_id()
    try:
        rows = lib.effective_ledger(lib.read_jsonl(lib.ledger_path(root)))
    except Exception as e:
        print(f"APPROVED-AUTHORIZATIONS none (the ledger could not be read: {e})")
        return 0
    out = []
    for r in rows:
        d = r.get("decision") or {}
        if sid and str(r.get("session_id")) != sid:
            continue
        if not (d.get("escalated_to_user") and d.get("user_only_reason") == "authorization" and d.get("resolved_by") == "user"):
            continue
        words = re.findall(r"[a-z]+", str(d.get("user_answer") or "").lower())
        if not words or words[0] not in _APPROVE_WORDS or any(w in _DECLINE_WORDS for w in words):
            continue
        out.append("%s | %s | %s" % (d.get("id"), str(d.get("subject") or "").replace("\n", " ")[:120], str(r.get("ts") or "")[:10]))
    if not out:
        print("APPROVED-AUTHORIZATIONS none")
        return 0
    print("APPROVED-AUTHORIZATIONS %d (check before asking an authorization question again)" % len(out))
    for line in out[-19:]:
        print(line)
    return 0


def cmd_approvals(args) -> int:
    """List the unreviewed headless approval rows (all sessions, or --session; with --task only that task's rows and the rows whose task is unresolved); --mark-reviewed then
    appends one `reviewed` marker row to each file that held a listed row; the marker covers the listed rows of that file up to the last
    listed one, and only the rows of --task and the task-less rows when it is given. Exit 0 in every case: the command blocks nothing."""
    lib = load_lib(args.hooks_dir)
    root = get_root(lib, args.root)
    try:
        rows = lib.read_headless_records(root, args.session)
        todo = lib.unreviewed(rows)
        if args.task:
            todo = [r for r in todo if r.get("task") in (args.task, None)]
    except Exception as e:
        print(f"HEADLESS-APPROVALS none (the records could not be read: {e})")
        return 0
    if not todo:
        print("HEADLESS-APPROVALS none")
        return 0
    print("HEADLESS-APPROVALS %d unreviewed" % len(todo))
    for r in todo:
        print(_approval_line(r, bool(args.task)))
    if getattr(args, "mark_reviewed", False):
        last_ts: Dict[str, str] = {}
        for r in todo:
            last_ts[r["_file"]] = str(r.get("ts") or "")
        marked = 0
        for name, through in sorted(last_ts.items()):
            data = (json.dumps({"v": 1, "kind": "reviewed", "ts": lib.now_iso(), "through": through,
                                "task": args.task or None},
                               separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")
            try:
                fd = os.open(os.path.join(root, "gate", name), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
                try:
                    if os.write(fd, data) == len(data):
                        marked += 1
                finally:
                    os.close(fd)
            except OSError as e:
                print(f"HEADLESS-APPROVALS: could not mark {name} reviewed ({e})")
        print("HEADLESS-APPROVALS marked %d file(s) reviewed" % marked)
    return 0


BUNDLE_GROUP_KEYS = ("record_id", "lineage_id", "tier", "candidates", "reviews", "synthesis", "safe_fallback")


def bundle_records(lib, bundle: Any, sid: Optional[str]) -> Tuple[List[Tuple[str, Dict[str, Any]]], List[str]]:
    """R1-rework-21: ([(file name, pipeline record), ...], []) for a valid bundle, else ([], [problem, ...]). A bundle is
    {"v": 1, "session_id", "tier", "scout": {"agent_id"}, "groups": [{"record_id", ["lineage_id"], ["tier"], "candidates",
    "reviews", "synthesis", "safe_fallback"}, ...]}: one group per decision of one scout pass. Each group becomes one record that
    passes the pipeline-record schema (2 to 8 candidates), names a candidate as synthesis.chosen and passes the consistency test."""
    if not isinstance(bundle, dict) or bundle.get("v") != 1 or not isinstance(bundle.get("groups"), list) or not bundle["groups"]:
        return [], ["the bundle is not an object with \"v\": 1 and a non-empty groups array"]
    errs: List[str] = []
    if bundle.get("session_id") not in (None, sid):
        errs.append("the bundle names session %r, not %r" % (bundle.get("session_id"), sid))
    scout = bundle.get("scout") if isinstance(bundle.get("scout"), dict) else {}
    out: List[Tuple[str, Dict[str, Any]]] = []
    seen = set()
    for i, g in enumerate(bundle["groups"]):
        if not isinstance(g, dict):
            errs.append("group %d: not an object" % (i + 1))
            continue
        where = "group %d (%s)" % (i + 1, g.get("record_id"))
        extra = sorted(set(g) - set(BUNDLE_GROUP_KEYS))
        if extra:
            errs.append("%s: unknown keys %s" % (where, ", ".join(extra)))
            continue
        rec = {"v": 1, "record_id": g.get("record_id"), "session_id": sid, "tier": g.get("tier", bundle.get("tier")),
               "scout": dict({"agent_id": scout["agent_id"]} if "agent_id" in scout else {}, candidates=g.get("candidates")),
               "reviews": g.get("reviews"), "synthesis": g.get("synthesis"), "safe_fallback": g.get("safe_fallback")}
        if "lineage_id" in g:
            rec["lineage_id"] = g["lineage_id"]
        bad = lib.check_record(rec)                          # the schema plus unique candidate ids and chosen = a candidate id
        if bad:
            errs.append("%s: fails the pipeline-record schema: %s" % (where, "; ".join(bad[:5])))
            continue
        why = lib.record_consistency_error(rec, rec["synthesis"]["chosen"])
        if why:
            errs.append("%s: fails the consistency test (%s)" % (where, why))
            continue
        if rec["record_id"] in seen:
            errs.append("%s: record_id given twice" % where)
            continue
        seen.add(rec["record_id"])
        out.append(("%s__%s.json" % (rec.get("lineage_id") or "nolineage", rec["record_id"]), rec))
    return ([] if errs else out), errs


def cmd_record_bundle(args) -> int:
    """R1-rework-21: write one pipeline record per group of a bundle file (bundle_records). All or nothing: every record is
    checked, and an existing file under a record's name must hold the same record, before the first write; each write is a temp
    file plus os.replace. Exit 0 written or unchanged, 2 refused (nothing written), 1 a write failed."""
    lib = load_lib(args.hooks_dir)
    root = get_root(lib, args.root)
    try:
        with open(args.from_path, encoding="utf-8") as fh:
            bundle = json.load(fh)
    except (OSError, ValueError) as e:
        print(f"ERROR: record-bundle: cannot read the bundle {args.from_path}: {e}", file=sys.stderr)
        return 2
    sid = args.session or (bundle.get("session_id") if isinstance(bundle, dict) else None)
    if not sid:
        sid, why = discover_session_id()
        if not sid:
            print(f"ERROR: record-bundle: no session id ({why}); put session_id in the bundle or pass --session", file=sys.stderr)
            return 2
    recs, errs = bundle_records(lib, bundle, sid)
    rec_dir = os.path.join(root, "records")
    plan: List[Tuple[str, str, Optional[str]]] = []
    for name, rec in recs:
        path = os.path.join(rec_dir, name)
        if os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as fh:
                    old = json.load(fh)
            except (OSError, ValueError):
                old = None
            if old != rec:
                errs.append(f"{name}: a different file with this name exists; nothing is replaced (give the group a new record_id)")
            else:
                plan.append((name, path, None))
            continue
        plan.append((name, path, json.dumps(rec, indent=1, ensure_ascii=False) + "\n"))
    if errs:
        for e in errs:
            print("ERROR: record-bundle: " + e, file=sys.stderr)
        print("ERROR: record-bundle: nothing was written", file=sys.stderr)
        return 2
    os.makedirs(rec_dir, exist_ok=True)
    for name, path, body in plan:
        if body is None:
            print(f"unchanged: records/{name}")
            continue
        tmp = "%s.tmp%d" % (path, os.getpid())
        try:
            with open(tmp, "w", encoding="utf-8") as fh:
                fh.write(body)
            os.replace(tmp, path)
        except OSError as e:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            print(f"ERROR: record-bundle: writing records/{name} failed: {e}; the files listed above were written", file=sys.stderr)
            return 1
        print(f"wrote: records/{name}")
    print(f"record-bundle: {len(plan)} record(s); cite each with python .laiath/scripts/decide.py record ... --pipeline-ref <record_id>")
    return 0


def cmd_list(args) -> int:
    lib = load_lib(args.hooks_dir)
    root = get_root(lib, args.root)
    ledger_path = lib.ledger_path(root)

    if not os.path.exists(ledger_path):
        print("No decisions recorded yet.")
        return 0

    count = 0
    long_subject = bool(getattr(args, "long", False))
    print(f"{'ID':<28} {'TIER':<6} {'CHOSEN':<16} {'ESC':<4} {'PIPELINE':<18} {'LINEAGE':<14} {'SUBJECT'}")
    print("-" * 120)
    with open(ledger_path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                d = row.get("decision", {})
                dec_id = d.get("id", "unknown")
                tier = d.get("tier", {}).get("level", "-")
                chosen = d.get("chosen", "-")
                esc = "yes" if d.get("escalated_to_user") else "-"
                pref = d.get("pipeline_ref") or "-"
                lineage = row.get("lineage") or d.get("lineage_id") or "-"
                subj = d.get("subject", "")
                if len(subj) > 40 and not long_subject:
                    subj = subj[:37] + "..."
                print(f"{dec_id:<28} {tier:<6} {chosen:<16} {esc:<4} {pref:<18} {lineage:<14} {subj}")
                count += 1
            except ValueError:
                continue

    if count == 0:
        print("No valid decisions found in ledger.")
    return 0


def cmd_show(args) -> int:
    lib = load_lib(args.hooks_dir)
    root = get_root(lib, args.root)
    ledger_path = lib.ledger_path(root)
    target_id = args.id.strip().lower()

    if not os.path.exists(ledger_path):
        print(f"ERROR: Decision '{target_id}' not found (ledger empty).", file=sys.stderr)
        return 1

    found = None
    with open(ledger_path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                d = row.get("decision", {})
                if d.get("id") == target_id:
                    found = d
            except ValueError:
                continue

    if not found:
        print(f"ERROR: Decision '{target_id}' not found in ledger.", file=sys.stderr)
        return 1

    print("```decision-json")
    print(json.dumps(found, indent=2, ensure_ascii=False))
    print("```")
    return 0


def main():
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    parser = argparse.ArgumentParser(description="Option Pipeline Decision Management CLI")
    parser.add_argument("--root", default=None, help="Root path of .option-pipeline directory")
    parser.add_argument("--hooks-dir", default=None, help="Override path to .claude/hooks")

    subparsers = parser.add_subparsers(dest="command", required=True)

    # Subcommand: record
    p_record = subparsers.add_parser("record", help="Record a new autonomous decision")
    p_record.add_argument("--id", required=True, help="Decision ID (e.g. d-model-vram-fit)")
    p_record.add_argument("--subject", required=True, help="What is being decided, in one sentence (8-300 chars; checked after parsing by the V3 check, which exits 2 when out of range); name the choice, not the chosen option")
    p_record.add_argument("--alt", action="append", required=True, help="Alternative: 'id:summary:R0|R1|R2' (the reversibility label is required; a colon inside the summary is not allowed)")
    p_record.add_argument("--chosen", required=True, help="ID of chosen alternative")
    p_record.add_argument("--tier", choices=["T0", "T1", "T2"], required=True, help="Decision tier")
    p_record.add_argument("--reason", default=None, help="Reason for choice and tier (required: the command refuses a record without it)")
    p_record.add_argument("--reversibility", choices=["R0", "R1", "R2"], default=None, help="Reversibility rating")
    p_record.add_argument("--blast", choices=["B1", "B2", "B3"], default="B1", help="Blast radius rating (default B1 when absent; any other value than B1, B2, B3 is refused); self-declared by the author and feeds the tier floor; gate-file edits and reused pipeline records are refused separately")
    p_record.add_argument("--revisit-trigger", default=None, help="Condition to revisit decision (required: the command refuses a record without it)")
    p_record.add_argument("--recorded-for", default=None,
                          help="agent id of the subagent whose returned decision you (the parent) record; the Stop hook then does not check it against your own turn's files")
    p_record.add_argument("--pipeline-ref", default=None, help="record_id (pr-...) of the pipeline record you wrote with the Write tool from the option-scout/option-reviewer returns (/laiath:option-pipeline Step 3); required for T1/T2, not for T0; non-escalation T0 omits pipeline flags (not enforced by the parser; the V3 check exits 2 when a T1/T2 record lacks it)")
    p_record.add_argument("--lesson", default=None, help="Lesson learned")
    p_record.add_argument("--superseded-by", default=None, help="Successor decision ID")
    p_record.add_argument("--supersedes", default=None, metavar="d-<id>",
                          help="ID of an earlier standing decision of this session (such as a C6-warned/denied escalation or widened T0) that this decision replaces; that decision gets superseded_by")
    p_record.add_argument("--resolves", default=None, metavar="d-<id>",
                          help="ID of an earlier decision of this session whose revisit trigger fired and which this decision settles; that decision gets resolved_by")
    p_record.add_argument("--check-status", choices=["not-run", "run-pass", "run-fail"], default="not-run",
                          help="Result of YOUR OWN cheapest check of this decision, as you report it (default: not-run). Self-declared: "
                               "nothing verifies it, and it says nothing about the option-scout or option-reviewer runs (their run "
                               "rows prove those, through the pipeline record's agent ids)")
    p_record.add_argument("--escalate", action="store_true", help="Pre-flight record of a question that only the user can answer")
    p_record.add_argument("--user-only-reason", choices=["credential", "secret", "resource-access", "authorization"], default=None,
                          help="With --escalate: the kind of user-only question (give this or --section4-condition, not both)")
    p_record.add_argument("--section4-condition", type=int, choices=[3, 4, 5, 6, 7], default=None,
                          help="With --escalate: the non-user-only escalation condition (3 to 7: binding conflict, irreversible tie, evidence gap, loop guard, external prerequisite) instead of --user-only-reason; every condition needs --pipeline-ref to a pipeline record with a scout, reviewers and synthesis.not_able_to_decide true, at --tier T1 or T2 (--no-pipeline-reason and T0 are refused)")
    p_record.add_argument("--escalation-evidence", default=None,
                          help="With --escalate: why you cannot decide this yourself, in at least the question gate's minimum number of words (the error text names it) and with at least 4 words that are not in the subject")
    p_record.add_argument("--no-pipeline-reason", default=None,
                          help="--escalate only (refused with --section4-condition; refused on non-escalation records; non-escalation T0 omits pipeline flags; T1/T2 requires --pipeline-ref): with --escalate and no --pipeline-ref, why no option-pipeline record exists, at least 6 words")
    p_record.add_argument("--probe", default=None, metavar="<kind>:<target>",
                          help="With --escalate and --user-only-reason credential, secret or resource-access (required there): one read-only "
                               "attempt at the access you ask for, run without a shell (10 s): sudo, path:<p>, git:<url>, env:<NAME>, "
                               "http:<url>; credential takes sudo, git, http; secret env, http; resource-access path, git, http. A probe "
                               "that succeeds is refused (nothing to ask); the result is stored as access_probe and the question gate "
                               "(check C10) needs it failed, fresh and named in the question.")
    p_record.add_argument("--read", default=None, metavar="v<N>",
                          help="Read receipt: the number on the conduct-version line of the conduct text (v<N>)")
    p_record.add_argument("--session", default=None, help="Session ID (default: the one session id in the environment; an error if there is none or two)")
    p_record.add_argument("--json", action="store_true", help="Output raw JSON instead of text/markdown")
    p_record.add_argument("--quiet", action="store_true", help="Print only 'recorded <d-id>' plus any WARNING lines (and the headless notes); the exit code is unchanged")
    p_record.set_defaults(func=cmd_record)

    # Subcommand: answer
    p_answer = subparsers.add_parser("answer", help="Record the user's answer to an escalated decision")
    p_answer.add_argument("--id", required=True, help="Decision ID of the escalated question (d-...)")
    p_answer.add_argument("--chosen", required=True, help="The option the user picked, in the user's words")
    p_answer.add_argument("--session", default=None, help="Session ID (default: the one session id in the environment; an error if there is none or two)")
    p_answer.set_defaults(func=cmd_answer)

    # Subcommand: list
    p_list = subparsers.add_parser("list", help="List recorded decisions")
    p_list.add_argument("--long", action="store_true", help="show the whole subject instead of the first 40 characters")
    p_list.set_defaults(func=cmd_list)

    # Subcommand: record-bundle (R1-rework-21)
    p_bundle = subparsers.add_parser("record-bundle", help="Write one pipeline record per group of a bundle file (one scout pass, several decisions)")
    p_bundle.add_argument("--from", dest="from_path", required=True, metavar="<bundle.json>",
                          help="bundle file: {v: 1, session_id, tier, scout: {agent_id}, groups: [{record_id, [lineage_id], [tier], candidates, reviews, synthesis, safe_fallback}, ...]}")
    p_bundle.add_argument("--session", default=None, help="Session ID (default: the bundle's session_id, else the one session id in the environment)")
    p_bundle.set_defaults(func=cmd_record_bundle)

    # Subcommand: approvals
    p_appr = subparsers.add_parser("approvals", help="List the actions a headless run approved itself and recorded, not yet reviewed (never fails)")
    p_appr.add_argument("--task", default=None, help="only the rows of this task (the task directory name)")
    p_appr.add_argument("--session", default=None, help="only the rows of this session (default: every session)")
    p_appr.add_argument("--mark-reviewed", action="store_true", help="after listing, append a reviewed marker so the listed rows are not listed again")
    p_appr.set_defaults(func=cmd_approvals)

    p_applist = subparsers.add_parser("approvals-list", help="List the user's approved authorization records of the session (d- id, subject, date; at most 20 lines)")
    p_applist.add_argument("--session", default=None, help="Session ID (default: the one in the environment)")
    p_applist.set_defaults(func=cmd_approvals_list)

    # Subcommand: show
    p_show = subparsers.add_parser("show", help="Show details of a recorded decision")
    p_show.add_argument("id", help="Decision ID")
    p_show.set_defaults(func=cmd_show)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
