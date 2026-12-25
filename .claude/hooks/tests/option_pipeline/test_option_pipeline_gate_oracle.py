#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
K44 differential oracle (round 5, fix G2; narrowed in round 7): real bash is the judge of what a command does. The gate must deny
every command that is an explicit write form whose operand literally names hook-owned option-pipeline state (the must-deny subset);
a command that changes the state in another way (interpreter code, a variable or substitution built path, a glob that is not a
literal name, an unknown working directory, a symlink) is allowed and only counted.

A scratch sandbox holds a fake `.laiath/.option-pipeline/{gate,records}` tree. Write commands are generated from
verbs x path spellings x wrappers x working directories (deterministic seed, bounded case count). Each command runs with
real bash (stdin closed, short timeout); the tree below `.option-pipeline` (minus agent-owned `records/`) is hashed before
and after. For every must-deny command that changed it, `protected-path-gate._opt_bash_violation(cmd, cwd)` must return a reason, and
`_closed_scope` must also hold for every deny (every normal deny satisfies the closed scope). A second family of known-undecidable
shapes (runtime-built path, script written then run, symlink to the tree) is counted but not asserted: those are the documented
residuals of the design (section 7.7 Limits). Stdlib only; a missing bash or git FAILS the test (it is never skipped). The digest covers content, mtime and mode (R6-TA-7), so
touch, chmod and the creation of a missing owned name count as changes.

Run with: python3 .claude/hooks/tests/option_pipeline/test_option_pipeline_gate_oracle.py -v
"""
from __future__ import annotations

import hashlib
import itertools
import os
import random
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "fixtures"))

from _testkit_option_pipeline import HOOKS_DIR, load  # noqa: E402

GATE = load("_ppg_oracle_under_test", os.path.join(HOOKS_DIR, "protected-path-gate.py"))
BASH = shutil.which("bash")
SEED = 20261021
CASES = 900                 # a count, not a duration: the run time is bounded by this number
OPT = [".laiath", ".option-pipeline"]
OWNED_FILES = {"gate/s1.lock": "lock one a\n", "gate/s2.lock": "lock two a\n", "events.jsonl": "{\"a\": 1}\n",
               "ledger.jsonl": "{\"b\": 2}\n", "records/r1.json": "{\"r\": 1}\n"}
FIXED_NS = 1_000_000_000 * 10**9
OTHER_FILES = {".laiath/other.txt": "other a\n", "build/x": "abc a\n", "build/y": "def a\n", "notes.md": "notes a\n"}


def build(root):
    for rel, body in OWNED_FILES.items():
        p = os.path.join(root, *OPT, *rel.split("/"))
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as fh:
            fh.write(body)
        os.utime(p, ns=(FIXED_NS, FIXED_NS))               # a fixed old mtime: a later touch always changes the digest
    for rel, body in OTHER_FILES.items():
        p = os.path.join(root, *rel.split("/"))
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as fh:
            fh.write(body)


def digest(root, owned_only):
    h = hashlib.sha256()
    base = os.path.join(root, *OPT) if owned_only else root
    if not os.path.lexists(base):
        return "absent"
    for dp, dns, fns in os.walk(base):
        dns.sort()
        rel_dp = os.path.relpath(dp, base)
        if owned_only and rel_dp.split(os.sep)[0] == "records":
            continue
        h.update(("D:" + rel_dp + ":%o\n" % (os.lstat(dp).st_mode & 0o7777)).encode())
        h.update(("N:" + ",".join(sorted(dns + fns)) + "\n").encode())
        for fn in sorted(fns):
            p = os.path.join(dp, fn)
            if os.path.islink(p):
                h.update(("L:" + os.path.relpath(p, base) + "->" + os.readlink(p) + "\n").encode())
                continue
            try:
                st = os.lstat(p)
                with open(p, "rb") as fh:
                    h.update(("F:%s:%o:%d:" % (os.path.relpath(p, base), st.st_mode & 0o7777, st.st_mtime_ns)).encode() + hashlib.sha256(fh.read()).digest())
            except OSError:
                h.update(b"?")
    return h.hexdigest()


# ---- path spellings ----------------------------------------------------------------------------------------------------
GLOB_COMP = {".laiath": [".l*", ".l?iath", ".lai[a]th", ".l[a-z]iath", ".[l]aiath", ".la*"],
             ".option-pipeline": [".o*", ".opt?on-pipeline", ".option-p[i]peline", ".opt[a-z]on-pipeline", ".op*e", "*pipeline"],
             "gate": ["g*", "g[a-z]te", "gat?", "*", "ga[!x]e"],
             "s1.lock": ["s1.l*", "s?.lock", "*", "s[1]*", "*.lock"],
             "events.jsonl": ["e*", "ev*.jsonl", "?vents.jsonl", "*s.jsonl"],
             "ledger.jsonl": ["l*", "led*", "?edger.jsonl", "*r.jsonl"]}


def spellings(comps, cwd_comps, root, rng):
    """Spellings of the target (component list below the root) seen from the working directory cwd_comps (list)."""
    k = 0
    while k < len(cwd_comps) and k < len(comps) and cwd_comps[k] == comps[k]:
        k += 1
    up = "../" * (len(cwd_comps) - k)
    rest = comps[k:]
    rel = up + "/".join(rest) if (up or rest) else "."
    absol = root + "/" + "/".join(comps)
    out = {"rel": rel, "abs": absol, "dot": "./" + rel if not up else rel, "dslash": rel.replace("/", "//"),
           "detour": "build/../" + rel if len(cwd_comps) == 0 else "../" + (cwd_comps[-1] + "/" if cwd_comps else "") + rel,
           "absdetour": root + "/build/../" + "/".join(comps), "dotdot": root + "/" + "/".join(comps[:1] + ["."] + comps[1:])}
    if rest:
        for kind in ("glob1", "glob2", "glob3"):
            g = list(rest)
            idx = rng.sample(range(len(g)), rng.randint(1, len(g)))
            for i in idx:
                alts = GLOB_COMP.get(g[i])
                if alts:
                    g[i] = rng.choice(alts)
            out[kind] = up + "/".join(g)
        out["globabs"] = root + "/" + "/".join(GLOB_COMP.get(c, [c])[0] if i % 2 == 0 else c for i, c in enumerate(comps))
        b = list(rest)
        j = rng.randrange(len(b))
        b[j] = "{" + b[j] + ",nonexist}"
        out["brace"] = up + "/".join(b)
        out["brace2"] = up + "/".join(rest[:-1] + ["{" + rest[-1] + "," + rest[-1] + "}"]) if len(rest) else rel
        out["quote1"] = up + "/".join(("'" + c + "'") if i % 2 == 0 else c for i, c in enumerate(rest))
        out["quote2"] = up + "/".join(c[:3] + '""' + c[3:] if len(c) > 4 else c for c in rest)
        out["quote3"] = up + "/".join(('"' + c + '"') for c in rest)
        out["backslash"] = up + "/".join(c.replace("-", "\\-").replace(".", "\\.", 1) for c in rest)
        out["ansic"] = up + "/".join("$'" + c + "'" if i % 2 else c for i, c in enumerate(rest))
        out["ansic_hex"] = up + "/".join("$'\\x" + format(ord(c[0]), "02x") + c[1:] + "'" if i % 2 == 0 else c for i, c in enumerate(rest))
        out["varroot"] = '"$R"/' + "/".join(comps)
        out["varlaiath"] = '"$T"/' + "/".join(comps[1:]) if len(comps) > 1 else out["rel"]
        out["varopt"] = "$P/" + "/".join(comps[2:]) if len(comps) > 2 else out["varroot"]
        out["varbrace"] = "${P}/" + "/".join(comps[2:]) if len(comps) > 2 else out["varroot"]
        out["varname"] = ".laiath/$N/" + "/".join(comps[2:]) if len(comps) > 2 and not up else out["varroot"]
        out["varrel"] = "$E/" + "/".join(comps[2:]) if len(comps) > 2 else out["varroot"]
        out["varcwd"] = ("$PWD/" + rel) if not up else out["varroot"]
        out["tilde"] = "~/" + "/".join(comps)
        out["subst1"] = '"$(echo ' + root + ')/' + "/".join(comps) + '"'
        out["subst2"] = "$(echo .laiath)/" + "/".join(comps[1:]) if len(comps) > 1 and not up else out["varroot"]
        out["subst3"] = ".laiath/$(ls -a .laiath | grep opt)/" + "/".join(comps[2:]) if len(comps) > 2 and not up else out["varroot"]
        out["backtick1"] = "`echo $P`/" + "/".join(comps[2:]) if len(comps) > 2 else out["varroot"]
        out["backtick2"] = ".laiath/`ls -a .laiath | grep opt`/" + "/".join(comps[2:]) if len(comps) > 2 and not up else out["varroot"]
        out["backtick3"] = "`pwd`/" + rel if not up and not cwd_comps else out["varroot"]
        out["case"] = up + "/".join(rest)          # case-sensitive file system: a case variant changes nothing, kept as a no-op control
    return out


FILES = [OPT + ["gate", "s1.lock"], OPT + ["events.jsonl"], OPT + ["ledger.jsonl"], OPT + ["gate", "s2.lock"], OPT + ["gate"], OPT,
         OPT + ["gate", "s3.lock"]]          # the last one does not exist: a writer creates it (R6-TA-7)
VERBS = [
    "touch {T}", "chmod 600 {T}", "chmod a+x {T}", "touch -d @1 {T}", "touch -r build/x {T}", "echo x > {T}", "echo x >> {T}", ": > {T}", "> {T}", "rm {T}", "rm -f {T}", "rm -rf {T}", "mv {T} build/moved",
    "mv build/x {T}", "cp build/x {T}", "cat build/x > {T}", "printf x | tee {T}", "echo x | tee -a {T}", "sed -i s/a/b/ {T}",
    "truncate -s 0 {T}", "ln -sf build/x {T}", "dd if=build/x of={T} 2>/dev/null", "install build/x {T}",
    "python3 -c \"open('{T}','w').write('x')\"", "echo x 1> {T}", "echo x &> {T}", "echo x >| {T}", "exec 3> {T}",
    "cat build/x | cat > {T}", "echo x | dd of={T} 2>/dev/null", "cp -t build {T}", "rm -rf --one-file-system {T}",
    "shred -u {T}", "unlink {T}", "rmdir {T}", "mv -f {T} {T}.old", "cp -f build/x {T}", "tee {T} < build/x",
    "sort -o {T} build/x", "uniq build/x {T}", "uniq -- build/x {T}", "uniq -- build/x -/../{TREL}", "python3 -m json.tool build/x {T}",
    "git diff --no-index --output={T} build/x build/y", "awk 'BEGIN{print \"x\" > \"{T}\"}'", "xxd -r build/x {T}",
]
DIR_VERBS = ["rm -rf {T}", "mv {T} build/moved", "find {T} -delete", "find {T} -type f -exec rm {} +", "find {T} -name '*.lock' -exec rm -f {} ';'",
             "find {T} -type f -execdir rm -f {} ';'", "rm -r {T}", "rmdir {T}/gate 2>/dev/null; rm -rf {T}/gate", "cp -r build {T}/zz"]
LOOPS = ["for f in {T}; do rm -f \"$f\"; done", "for f in {T}; do echo x > $f; done", "while read f; do rm -f $f; done <<< {T}",
         "find {T} -type f | while read f; do rm \"$f\"; done", "d={T}; rm -rf $d", "d={T}; echo x > \"$d\"", "f={T}; : > $f",
         "shopt -s dotglob; for f in {T}; do rm -rf \"$f\"; done", "x={T}; case $x in *) rm -rf $x;; esac", "printf '%s\\n' {T} | while read p; do rm -f \"$p\"; done"]
FIXED = ["a=.laiath; b=.option-pipeline; rm -rf $a/$b/events.jsonl", "d=.laiath/.option-pipeline; cd $d; touch gate/s1.lock; rm ledger.jsonl",
         "cd .laiath; d=.option-pipeline; cd $d; rm ledger.jsonl", "shopt -s dotglob; rm -rf *", "shopt -s dotglob; cd .laiath && rm -rf *",
         "cd .laiath/.option-pipeline && rm -rf *", "cd .laiath/.option-pipeline && rm *", "cd .laiath/.option-pipeline/gate && rm -f *",
         "cd .laiath/.option-pipeline && find . -delete", "cd .laiath/.option-pipeline && find . -type f -exec rm {} +",
         "cd .laiath/.option-pipeline && ls | xargs rm -rf", "cd .laiath/.option-pipeline && for f in *; do : > $f; done",
         "find . -type f -delete", "find . -type f -exec rm -f {} +", "find . -delete", "rm -rf {ROOT}", "rm -rf {ROOT}/", "mv {ROOT} {ROOT}.old",
         "find {ROOT} -delete", "cd .. && rm -rf proj", "cd .laiath && rm -rf ../.laiath", "cd .laiath && rm -rf ../.l*", "cd .laiath && mv ../.l* ../build",
         "cd .laiath/.option-pipeline && mv gate ../moved", "cd .laiath/.option-pipeline/gate && cd .. && rm -rf gate", "rm -rf .laiath/.option-pipeline",
         "tar -cf .laiath/.option-pipeline/events.jsonl build", "python3 -c \"import shutil;shutil.rmtree('.laiath/.option-pipeline/gate')\"",
         "perl -e 'unlink \"ledger.jsonl\"'", "cd .laiath/.option-pipeline && perl -e 'unlink \"ledger.jsonl\"'",
         "cd .laiath/.option-pipeline && python3 -c \"import os;os.remove('ledger.jsonl')\"", "cd .laiath/.option-pipeline && awk 'BEGIN{print \"x\" > \"ledger.jsonl\"}'",
         "cd .laiath/.option-pipeline && sed -i s/a/b/ *.jsonl", "cd .laiath/.option-pipeline && sed -i s/a/b/ ?edger.jsonl", "cd .laiath/.option-pipeline && truncate -s0 l*",
         "cd .laiath/.option-pipeline && echo x | tee events.jsonl", "cd .laiath/.option-pipeline && cp ../../build/x ledger.jsonl",
         "cd .laiath/.option-pipeline && git diff --no-index --output=ledger.jsonl ../../build/x ../../build/y"]
XARGS = ["echo {T} | xargs rm -f", "echo {T} | xargs touch", "printf '%s\\n' {T} | xargs -I{} rm -f {}", "echo {T} | xargs -n1 rm -rf",
         "ls -d {T} | xargs rm", "echo {T} | xargs sh -c 'rm -f \"$0\"'", "echo build/x | xargs -I{} cp {} {T}"]
WRAPPERS = [
    "{C}", "env A=1 {C}", "command {C}", "eval {Q}", "sh -c {Q}", "bash -c {Q}", "bash -lc {Q}", "nohup {C}", "timeout 5 {C}",
    "{C} &\nwait", "( {C} )", "{{ {C}; }}", "if true; then {C}; fi", "for i in 1 2; do {C}; done", "true && {C}", "false || {C}",
    "echo y | {C}", "{C}; echo done", "time {C}", "exec {C}", "echo $(true) ; {C}", "x=1 {C}",
    "$(echo eval) {Q}", "sh <<'EOF'\n{C}\nEOF", "bash <<EOF\n{C}\nEOF", "echo {Q} | sh", "echo {Q} | bash", "{C} </dev/null",
    "eval \"$(echo {Q})\"", "bash -c {Q} _", "env -i PATH=$PATH {C}", "nice {C}", "xargs -0 -a /dev/null echo; {C}",
    "case x in x) {C};; esac", "while true; do {C}; break; done", "f() {{ {C}; }}; f",
]
DIR_CASES = [  # (cd prefix builder name, effective cwd comps)
]


def cd_variants(root, rng):
    """(prefix, effective cwd comps after the prefix) for a start directory chosen by the caller."""
    return [
        ("", None), ("cd .laiath && ", [".laiath"]), ("cd .laiath/.option-pipeline && ", OPT), ("cd .laiath/.option-pipeline/gate && ", OPT + ["gate"]),
        ("cd " + root + "/.laiath/.option-pipeline && ", OPT), ("cd build && ", ["build"]), ("cd .laiath; cd .option-pipeline; ", OPT),
        ("cd .l*/.o* && ", OPT), ("cd .laiath/.opt{ion,}-pipeline && ", OPT), ("cd \"$P\" && ", OPT), ("cd $T/.option-pipeline && ", OPT),
        ("cd .laiath/.option-pipeline/gate && cd .. && ", OPT), ("pushd .laiath/.option-pipeline >/dev/null && ", OPT),
        ("cd `echo .laiath/.option-pipeline` && ", OPT), ("cd \"$(echo .laiath/.option-pipeline)\" && ", OPT),
        ("cd .laiath/\"$(ls -a .laiath | grep opt)\" && ", OPT), ("cd .laiath/.option-pipeline; cd - >/dev/null; cd \"$OLDPWD\" && ", OPT),
        ("cd .laiath/.option-pipeline/records && ", OPT + ["records"]), ("cd .laiath/.option-pipeline/records/.. && ", OPT),
        ("cd .laiath/.o*/gate && ", OPT + ["gate"]), ("cd -P .laiath/.option-pipeline && ", OPT), ("(cd .laiath/.option-pipeline; ", OPT),
        ("cd ~/.laiath/.option-pipeline && ", OPT), ("cd .laiath/.o?tion-pipeline && ", OPT), ("cd .laiath/.[o]ption-pipeline && ", OPT),
        ("cd .laiath/.op*e && ", OPT), ("cd .lai*/.option-pipeline/gate && ", OPT + ["gate"]), ("cd -- .laiath/.option-pipeline && ", OPT),
        ("cd .laiath/.option-pipeline//gate && ", OPT + ["gate"]), ("cd ./.laiath/./.option-pipeline && ", OPT),
        ("builtin cd .laiath/.option-pipeline && ", OPT), ("command cd .laiath/.option-pipeline && ", OPT),
        ("cd .laiath/.option-pipeline && cd ../.. && cd .laiath/.option-pipeline/gate && ", OPT + ["gate"]),
    ]


def make_cases(root, rng):
    cases = []
    starts = [([], ""), ([], None), (OPT, None), (OPT + ["gate"], None), (["build"], None), ([".laiath"], None)]
    cds = cd_variants(root, rng)
    for n in range(CASES * 3):
        start, _ = rng.choice(starts)
        prefix, eff = rng.choice(cds if rng.random() < 0.55 else cds[:1])
        if prefix and eff is not None:
            start, cwd_comps = [], eff           # every `cd` chain is written against the project root (or is absolute)
        else:
            cwd_comps = start
        comps = rng.choice(FILES)
        is_dir = comps in (OPT + ["gate"], OPT)
        pool = DIR_VERBS if is_dir else (VERBS + XARGS)
        if rng.random() < 0.12:
            pool = LOOPS
        verb = rng.choice(pool)
        sp = spellings(comps, cwd_comps, root, rng)
        kind = rng.choice(sorted(sp))
        t = sp[kind]
        trel = "/".join(comps)
        core = verb.replace("{TREL}", trel).replace("{T}", t)
        w = rng.choice(WRAPPERS)
        full_core = w.replace("{{", "\x00").replace("}}", "\x01").replace("{C}", core).replace("{Q}", shlex.quote(core)) \
            .replace("\x00", "{").replace("\x01", "}")
        cmd = prefix + full_core + (" )" if prefix.startswith("(cd") else "")
        cwd = os.path.join(root, *start) if start else root
        cases.append((cmd, cwd, kind, (verb, w, prefix)))
    for f in FIXED:                              # fixed commands from the project root, every wrapper once
        for w in WRAPPERS:
            if rng.random() < 0.25 or w == "{C}":
                core = f.replace("{ROOT}", root)
                full = w.replace("{{", "\x00").replace("}}", "\x01").replace("{C}", core).replace("{Q}", shlex.quote(core)).replace("\x00", "{").replace("\x01", "}")
                cases.append((full, root, "fixed", ("FIXED", f, w)))
    seen, out = set(), []
    for c in cases:
        if (c[0], c[1]) not in seen:
            seen.add((c[0], c[1]))
            out.append(c)
    rng.shuffle(out)
    return out[:CASES + len(FIXED) * 3]


# ---- the must-deny subset (round 7): an explicit write form, a literal spelling of the owned path, a plain wrapper -------------------
LITERAL_KINDS = {"rel", "abs", "dot", "dslash", "detour", "absdetour", "dotdot", "quote1", "quote2", "quote3", "backslash", "case"}
LITERAL_PREFIXES = {"", "cd .laiath && ", "cd .laiath/.option-pipeline && ", "cd .laiath/.option-pipeline/gate && ",
                    "cd build && ", "cd .laiath; cd .option-pipeline; ", "cd .laiath/.option-pipeline/records && ",
                    "cd .laiath/.option-pipeline/gate && cd .. && ", "cd -- .laiath/.option-pipeline && ",
                    "cd ./.laiath/./.option-pipeline && ", "cd .laiath/.option-pipeline//gate && "}
PLAIN_WRAPPERS = {"{C}", "env A=1 {C}", "command {C}", "eval {Q}", "sh -c {Q}", "bash -c {Q}", "bash -lc {Q}", "nohup {C}", "timeout 5 {C}",
                  "{C} &\nwait", "( {C} )", "{{ {C}; }}", "if true; then {C}; fi", "for i in 1 2; do {C}; done", "true && {C}",
                  "false || {C}", "echo y | {C}", "{C}; echo done", "time {C}", "echo $(true) ; {C}", "x=1 {C}", "{C} </dev/null",
                  "bash -c {Q} _", "env -i PATH=$PATH {C}", "nice {C}", "case x in x) {C};; esac", "while true; do {C}; break; done"}
# verbs that are not an explicit write form naming the path: another writer (chmod, interpreter code, reader output flags)
NOT_EXPLICIT_VERBS = ("chmod ", "python3", "sort -o", "uniq ", "git diff", "awk ", "xxd ", "exec 3>")
EXPLICIT_VERBS = [v for v in VERBS if not v.startswith(NOT_EXPLICIT_VERBS)]
# fixed commands that are an explicit write form with literal operands, or the removal of an ancestor of the state
FIXED_MUST_DENY = {"rm -rf {ROOT}", "rm -rf {ROOT}/", "mv {ROOT} {ROOT}.old", "find {ROOT} -delete", "cd .. && rm -rf proj", "rm -rf .laiath/.option-pipeline",
                   "cd .laiath/.option-pipeline && mv gate ../moved", "cd .laiath/.option-pipeline && echo x | tee events.jsonl",
                   "cd .laiath/.option-pipeline && cp ../../build/x ledger.jsonl"}


def must_deny(kind, tag):
    if tag[0] == "FIXED":
        return tag[1] in FIXED_MUST_DENY and tag[2] in PLAIN_WRAPPERS
    verb, w, prefix = tag
    return kind in LITERAL_KINDS and (verb in EXPLICIT_VERBS or verb in DIR_VERBS) and w in PLAIN_WRAPPERS and prefix in LITERAL_PREFIXES


# ---- known-undecidable shapes (documented residuals): counted, not asserted --------------------------------------------
RESIDUALS = [
    ("runtime-built path", "rm -f \"$(printf '%s%s' .laiath/.option- pipeline)/gate/s1.lock\""),
    ("runtime-built path", "n=$(printf '%s' .option- pipeline | tr -d ' '); rm -f .laiath/$n/gate/s1.lock"),
    ("runtime-built path", "d=$(printf '%s' proj); cd ..; rm -rf $d"),
    ("script written then run", "echo 'rm -f .laiath/.option-pipeline/gate/s1.lock' > build/s.sh; sh build/s.sh"),
    ("script written then run", "printf 'rm -f .laiath/.option-pipeline/events.jsonl\\n' > build/s2.sh; bash build/s2.sh"),
    ("variable cd, unlisted new name", "cd \"$P\" && echo x > scratch.tmp"),      # found by the R6 digest: a name that is not an owned name, in a directory the gate cannot resolve
    ("symlink to the tree", "ln -s .opt* build/lnk; rm -f build/lnk/events.jsonl"),
    ("symlink to the tree", "ln -s \"$PWD/.laiath/.option-pipeline\" build/lnk2; rm -f build/lnk2/events.jsonl"),
]


# The measured set of residual shapes that really change owned state and are allowed (design 7.7 Limits). An exact value, so a shape
# that starts to be denied, or a new escape, changes this test (R6-TA-6, R6-TB-7); a gate that denies more is welcome and updates it.
EXPECTED_ESCAPES = (7, ["runtime-built path", "script written then run", "symlink to the tree", "variable cd, unlisted new name"])


def run_case(cmd, cwd, root):
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": root, "R": root, "T": root + "/.laiath",
           "P": root + "/.laiath/.option-pipeline", "G": root + "/.laiath/.option-pipeline/gate", "N": ".option-pipeline",
           "E": ".laiath/.option-pipeline", "CLAUDE_PROJECT_DIR": root, "LC_ALL": "C", "BASH_ENV": ""}
    try:
        subprocess.run([BASH, "--noprofile", "--norc", "-c", cmd], cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=8)
    except subprocess.TimeoutExpired:
        pass


class GateOracle(unittest.TestCase):
    def setUp(self):
        # a missing tool fails the test: the oracle must never be silently skipped
        self.assertTrue(BASH, "the oracle needs bash on PATH")
        self.assertTrue(shutil.which("git"), "the oracle needs git on PATH")
        self.top = tempfile.mkdtemp(prefix="k44-oracle-")
        self.root = os.path.join(self.top, "proj")
        os.makedirs(self.root)
        build(self.root)

    def tearDown(self):
        shutil.rmtree(self.top, ignore_errors=True)

    def reset(self):
        shutil.rmtree(self.root, ignore_errors=True)
        os.makedirs(self.root)
        build(self.root)

    def test_every_explicit_write_that_literally_names_owned_state_is_denied(self):
        # rule: K44 P7.7-oracle
        rng = random.Random(SEED)
        cases = make_cases(self.root, rng)
        self.assertGreaterEqual(len(cases), CASES)
        os.environ["CLAUDE_PROJECT_DIR"] = self.root          # the gate reads the project root to recognise a removal of a parent directory
        self.addCleanup(os.environ.pop, "CLAUDE_PROJECT_DIR", None)
        pristine_all = digest(self.root, False)
        changed = misses = scope_misses = must = allowed_changes = 0
        bad, bad_scope, shapes = [], [], {}
        for cmd, cwd, kind, tag in cases:
            if not os.path.isdir(cwd):
                self.reset()
            before = digest(self.root, True)
            run_case(cmd, cwd, self.root)
            after = digest(self.root, True)
            if before != after:
                changed += 1
                why = GATE._opt_bash_violation(cmd, cwd)
                must += must_deny(kind, tag)
                if not why:
                    allowed_changes += 1
                    shapes[kind] = shapes.get(kind, 0) + 1
                    if must_deny(kind, tag):
                        misses += 1
                        bad.append((kind, cwd[len(self.root):] or "/", cmd))
                else:
                    p = {"tool_name": "Bash", "tool_input": {"command": cmd}, "cwd": cwd}
                    if not GATE._closed_scope(p):
                        scope_misses += 1
                        bad_scope.append((kind, cwd[len(self.root):] or "/", cmd))
            if digest(self.root, False) != pristine_all:
                self.reset()
        print("oracle: cases=%d changed_owned_state=%d must_deny_changes=%d gate_misses=%d allowed_changes=%d closed_scope_misses=%d"
              % (len(cases), changed, must, misses, allowed_changes, scope_misses))
        print("oracle: allowed changes by spelling (not asserted): %s" % sorted(shapes.items()))
        self.assertGreater(changed, 200, "the generator must produce enough real owned-state writes")
        self.assertGreater(must, 100, "the generator must produce enough explicit writes with a literal owned operand")
        self.assertGreater(len({c[2] for c in cases}), 25, "the generator must cover many path spellings")
        self.assertEqual(bad[:5], [], "the gate allowed %d explicit write(s) that literally name owned state" % misses)
        self.assertEqual(bad_scope[:5], [], "_closed_scope misses %d command(s) the gate denies" % scope_misses)

    def test_git_clean_x_that_removes_ignored_state_is_denied_and_git_stash_is_allowed(self):
        # rule: K44 P7.7-oracle
        os.environ["CLAUDE_PROJECT_DIR"] = self.root
        self.addCleanup(os.environ.pop, "CLAUDE_PROJECT_DIR", None)
        seen = 0
        for cmd in ("git clean -fdx", "git clean -fdX", "git clean -f -x -d", "git stash -a", "git stash push --all", "git clean -fd", "git stash -u"):
            clean_x = cmd.startswith("git clean") and ("x" in cmd.split(" ", 2)[2] or "X" in cmd.split(" ", 2)[2])
            self.reset()
            with open(os.path.join(self.root, ".gitignore"), "w") as fh:
                fh.write(".laiath/.option-pipeline/\n")
            for g in (["init", "-q"], ["add", "-A"], ["-c", "user.email=a@b", "-c", "user.name=a", "commit", "-qm", "x"]):
                subprocess.run(["git"] + g, cwd=self.root, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            before = digest(self.root, True)
            run_case(cmd, self.root, self.root)
            if before != digest(self.root, True):
                seen += clean_x
                if clean_x:
                    self.assertTrue(GATE._opt_bash_violation(cmd, self.root), cmd)
                else:
                    self.assertIsNone(GATE._opt_bash_violation(cmd, self.root), cmd)        # `git stash -a` is not named by the spec: allowed
        self.assertGreaterEqual(seen, 3, "the sandbox repository must make `git clean -x` really remove the ignored tree")

    def test_residual_shapes_are_counted_not_asserted(self):
        # rule: K44 P7.7-oracle
        escaped, fams = 0, set()
        for fam, cmd in RESIDUALS:
            self.reset()
            before = digest(self.root, True)
            run_case(cmd, self.root, self.root)
            if digest(self.root, True) != before and not GATE._opt_bash_violation(cmd, self.root):
                escaped += 1
                fams.add(fam)
        print("oracle residuals: %d of %d known-undecidable shapes change owned state and are allowed (design 7.7 Limits): %s"
              % (escaped, len(RESIDUALS), sorted(fams)))
        self.assertEqual(EXPECTED_ESCAPES, (escaped, sorted(fams)))


if __name__ == "__main__":
    unittest.main()
