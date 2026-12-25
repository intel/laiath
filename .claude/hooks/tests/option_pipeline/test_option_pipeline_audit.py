#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Tests for the offline option-pipeline audit `.laiath/scripts/option_pipeline_audit.py` (plan task T13).

Synthetic projects only: a state tree (`.laiath/.option-pipeline/` with events, ledger, gate state, records, an old lock)
and transcripts (main plus a subagent file) are built in a temp directory. They cover the Bash-write parser (heredoc,
tee, sed -i, redirects, cp, mv, git mv, quoted operators, python open), the tier floor, decisions made versus recorded,
under-tiering visible only through Bash writes, release causes, headless sessions without S6, S6 dedup, old locks,
overdue revisit triggers, pipeline-record resolution (including schema drift), superseded ledger rows counted once and
fail-soft behaviour (unreadable and corrupt files). A committed copy of the saved phase-3 run sa-on2-2 (fixtures/phase3-sa-on2-2: state
files and transcripts) is audited in the default suite.

Run with:
    python3 .claude/hooks/tests/option_pipeline/test_option_pipeline_audit.py -v
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_option_pipeline_audit.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from _testkit_option_pipeline import HOOKS_DIR, LIB, REF, REPO_ROOT, load, valid_record, write_runs  # noqa: E402

AUDIT = load("option_pipeline_audit", os.path.join(REPO_ROOT, ".laiath", "scripts", "option_pipeline_audit.py"))
AUDIT.load_lib(HOOKS_DIR)

BASE = "/work/proj"
NOW = time.time()


def iso(offset_s=0.0):
    return time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime(NOW + offset_s))


def entry(kind, content, i, sid, **extra):
    e = {"type": kind, "uuid": "u-%s-%04d" % (sid[:4], i), "timestamp": iso(i), "cwd": BASE, "sessionId": sid,
         "message": {"role": kind, "content": content}}
    e.update(extra)
    return e


def tool(name, inp, tid):
    return {"type": "tool_use", "id": tid, "name": name, "input": inp}


def block(bid, tier="T0", ref=None, trigger="a caller fails to build", superseded_by=None, extra_alt=True):
    alts = [{"id": "keep", "summary": "keep the current behaviour", "reversibility": "R0"}]
    if extra_alt:
        alts.append({"id": "change", "summary": "apply the proposed change", "reversibility": "R0"})
    b = {"v": 1, "id": bid, "subject": "Choose the layout of the %s change" % bid, "alternatives": alts, "chosen": "keep",
         "tier": {"level": tier, "reversibility": "R0" if tier == "T0" else "R1", "blast": "B1" if tier == "T0" else "B2",
                  "reason": "git-revertable, small"}, "revisit_trigger": trigger}
    if ref:
        b["pipeline_ref"] = ref
    if superseded_by:
        b["superseded_by"] = superseded_by
    return b


def fence(b):
    return "\n\n```decision-json\n" + json.dumps(b) + "\n```"


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


class Project:
    """A temp project: state tree and transcripts dir."""

    def __init__(self, tmp):
        self.proj = os.path.join(tmp, "proj")
        self.root = os.path.join(self.proj, ".laiath", ".option-pipeline")
        self.tdir = os.path.join(tmp, "transcripts")
        os.makedirs(os.path.join(self.root, "gate"))
        os.makedirs(os.path.join(self.root, "records"))
        os.makedirs(self.tdir)

    def event(self, sid, stage, action, released_by="none", headless=True, **kw):
        surface = "AUQ" if stage in ("S1", "S2") else "Stop"
        ev = LIB.make_event(sid, surface, stage, action, released_by, headless=headless, ts=kw.pop("ts", iso(0)),
                            block_n=1 if action in ("deny", "block") else 0, session_ceiling=3, **kw)
        self.line("events.jsonl", ev)

    def line(self, name, obj):
        with open(os.path.join(self.root, name), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(obj) + "\n")

    def ledger(self, sid, b, ts=None, **kw):
        row = {"v": 1, "ts": ts or iso(0), "session_id": sid, "lineage": "ld-" + "a" * 16, "decision": b}
        row.update(kw)
        self.line("ledger.jsonl", row)

    def audit(self, **opts):
        o = {"now": NOW, "overdue_days": 14, "base": None}
        o.update(opts)
        pr = AUDIT.Problems()
        res = AUDIT.audit_project(self.proj, self.tdir, o, pr)
        res["problems"] = list(pr)
        return res


def session_of(res, sid):
    return next(s for s in res["sessions"] if s["session_id"] == sid)


class BashWrites(unittest.TestCase):
    def w(self, cmd, cwd=BASE):
        paths, dyn, hints, r2 = AUDIT.bash_writes(cmd, cwd)
        return {p: f for p, f in paths}, dyn, hints, r2

    def test_heredoc_redirect_and_body_not_parsed(self):
        p, _d, _h, _r = self.w("cat > kvstore/store.py <<'EOF'\nx = 1 > 0\nopen('evil.txt','w')\nEOF\npython3 -m unittest 2>&1 | tail -3")
        self.assertEqual(p, {BASE + "/kvstore/store.py": ">"})

    def test_append_tee_and_fd_redirects(self):
        p, _d, _h, _r = self.w("echo a >> docs/log.md; echo b | tee -a out/x.txt other.txt; ls 2>/dev/null; cmd >/dev/null 2>&1")
        self.assertEqual(sorted(p), [BASE + "/docs/log.md", BASE + "/other.txt", BASE + "/out/x.txt"])

    def test_sed_in_place_forms(self):
        p, _d, _h, _r = self.w("sed -i 's/a/b/' src/one.py src/two.py; sed -i.bak -e 's/x/y/' -e 's/p/q/' three.txt; sed -n '1,5p' read_only.txt")
        self.assertEqual(sorted(p), [BASE + "/src/one.py", BASE + "/src/two.py", BASE + "/three.txt"])

    def test_cp_mv_git_mv(self):
        p, _d, _h, _r = self.w("cp a.txt b.txt; cp -r srcdir/ dest/; mv old.py new.py; git mv x.md docs/x.md; cp -t outdir f1 f2")
        got = sorted(x[len(BASE) + 1:] for x in p)
        self.assertEqual(got, ["b.txt", "dest", "docs/x.md", "new.py", "old.py", "outdir", "x.md"])

    def test_quoted_operator_is_not_a_redirect(self):
        p, _d, _h, _r = self.w("grep '>' file.txt; echo \"a > b\"; python3 -c 'print(1 > 0)'")
        self.assertEqual(p, {})

    def test_cd_tracking_and_dynamic_targets(self):
        p, dyn, _h, _r = self.w("cd sub/dir && echo x > f.txt; echo y > $OUT; echo z > ~/home.txt; echo w > *.log")
        self.assertEqual(p, {BASE + "/sub/dir/f.txt": ">"})
        self.assertEqual(dyn, 3)
        p2, _d, _h, _r = self.w("cd /elsewhere\necho x > f.txt")
        self.assertEqual(sorted(p2), ["/elsewhere/f.txt"])

    def test_python_open_literal_and_variable(self):
        cmd = "python3 - <<'EOF'\np='kvstore/cli.py'\nt=open(p).read()\nopen(p,'w').write(t)\np='tests/test_x.py'\nopen(p,'w').write('x')\nEOF"
        p, _d, h, _r = self.w(cmd)
        self.assertEqual(sorted(x[len(BASE) + 1:] for x in p), ["kvstore/cli.py", "tests/test_x.py"])
        self.assertEqual(h, [])
        _p, _d, h2, _r = self.w("python3 -c \"open(sys.argv[1],'w').write('x')\"")
        self.assertTrue(any(x.startswith("interpreter-write") for x in h2))

    def test_r2_commands(self):
        self.assertTrue(self.w("git push origin main")[3])
        self.assertTrue(self.w("gh pr create --fill")[3])
        self.assertFalse(self.w("git status && git commit -m x")[3])

    def test_never_raises(self):
        for cmd in ("echo 'unterminated > f", "\x00\xff <<<< >>>> ((", "", "sed -i", "cp", "tee", ">"):
            paths, dyn, hints, r2 = AUDIT.bash_writes(cmd, BASE)
            self.assertIsInstance(paths, list)


class TierFloor(unittest.TestCase):
    def test_floor_rules(self):
        self.assertEqual(AUDIT.floor_tier({"a/x.py", "a/y.py"})[0], "T0")
        self.assertEqual(AUDIT.floor_tier({"a/x.py", "b/y.py"})[0], "T1")
        self.assertEqual(AUDIT.floor_tier({"a/%d.py" % i for i in range(6)})[0], "T1")
        self.assertEqual(AUDIT.floor_tier({"README.md", "a/x.py"})[0], "T0")      # K31: a root file is a file, not a directory
        self.assertEqual(AUDIT.floor_tier({".laiath/.option-pipeline/records/x.json", "a/x.py"})[0], "T0")  # hook-owned excluded
        self.assertEqual(AUDIT.floor_tier({".claude/settings.json"})[0], "T2")
        self.assertEqual(AUDIT.floor_tier({"a/x.py"}, r2=True)[0], "T2")


class SyntheticProject(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.p = Project(self._tmp.name)

    def build_main_session(self, sid="sess-main-0001"):
        """Main: one Edit in kvstore/, an Agent dispatch, a T0 block; subagent: Bash heredoc writes in tests/ and docs/ plus
        a handback listing three numbered choices; the ledger holds only the one block."""
        p = self.p
        b1 = block("d-main-format")
        main = [
            entry("user", "Add ttl support and decide any trade-offs yourself.", 0, sid),
            entry("assistant", [tool("Edit", {"file_path": BASE + "/kvstore/store.py"}, "tu1"), tool("Agent", {"subagent_type": "implement", "prompt": "x"}, "tu2")], 1, sid),
            entry("user", [{"type": "tool_result", "tool_use_id": "tu2", "content": [{"type": "text", "text": "Async agent launched successfully."}]}], 2, sid),
            entry("assistant", [{"type": "text", "text": "I decided to keep the flat format instead of a sidecar." + fence(b1)}], 3, sid),
        ]
        write_jsonl(os.path.join(p.tdir, sid + ".jsonl"), main)
        handback = ("## Done\n\n### Trade-offs / decisions made (require user confirmation)\n"
                    "1. **Format** - chose a versioned envelope.\n2. **Clock** - wall clock.\n3. **Purge** - lazy purge.\n")
        sub = [
            entry("user", "do the work", 0, sid),
            entry("assistant", [tool("Bash", {"command": "cat > tests/test_ttl.py <<'EOF'\nprint(1)\nEOF\necho x >> docs/notes.md\nsed -i 's/a/b/' kvstore/cli.py"}, "su1")], 1, sid),
            entry("assistant", [tool("SubagentHandback", {"message": handback}, "su2")], 2, sid),
        ]
        write_jsonl(os.path.join(p.tdir, sid, "subagents", "agent-aaa.jsonl"), sub)
        p.event(sid, "S6", "allow", decision_records=1)
        p.ledger(sid, b1)
        return sid, b1

    def test_decisions_made_vs_recorded_and_bash_only_under_tiering(self):
        sid, _b1 = self.build_main_session()
        res = self.p.audit()
        s = session_of(res, sid)
        d = s["decisions"]
        self.assertEqual(d["effective_ledger"], 1)
        self.assertEqual(d["returned_choice_items"], 3)
        self.assertGreaterEqual(d["made_estimate"], 3)
        self.assertEqual(d["unrecorded_estimate"], d["made_estimate"] - 1)
        # structured touches: only kvstore/store.py (T0); with Bash writes: kvstore, tests, docs -> T1
        self.assertEqual(s["tier_recomputed"]["session_structured"], "T0")
        self.assertEqual(s["tier_recomputed"]["session_with_bash"], "T1")
        self.assertEqual(s["tier_counts"]["session_structured"]["under"], 0)
        self.assertEqual(s["tier_counts"]["session_bash"]["under"], 1)
        self.assertEqual(s["tier_counts"]["bash_only_under_session"], 1)
        self.assertIn("tests/test_ttl.py", s["files"]["bash_inferred_only"])
        self.assertIn("under-tiered-only-via-bash:1", s["flags"])
        # a T0 decision over T0 files in the block scope of the first block still sees the subagent files
        self.assertEqual(s["per_decision"][0]["status_block_bash"], "under")
        self.assertEqual(res["metrics"]["under_tiered_only_via_bash"], 1)
        self.assertEqual(s["m1_plan"]["audit_session_with_bash"]["den"], 1)
        self.assertEqual(s["m1_plan"]["audit_session_with_bash"]["num"], 0)     # no pipeline_ref

    def test_m1_v2_is_additive_and_old_numbers_stay(self):
        sid, _b1 = self.build_main_session()
        res = self.p.audit()
        s = session_of(res, sid)
        v2 = s["m1_v2"]
        self.assertEqual(v2["recording_final"], {"num": 1, "den": s["decisions"]["made_estimate"], "pct": round(100.0 / s["decisions"]["made_estimate"], 1)})
        self.assertEqual(v2["recording_unprompted"]["num"], 1)                 # no S3b block in this session: final
        self.assertEqual(v2["unprompted_basis"], "no S3b block: final")
        self.assertEqual(v2["tier_package"], {"num": 0, "den": 1, "pct": 0.0})  # floor T1 with Bash writes, only a T0 decision
        self.assertEqual(v2["routing_block_with_bash"], s["m1_plan"]["audit_block_with_bash"])
        for k in ("declared_tier", "audit_session_structured", "audit_session_with_bash", "audit_block_with_bash"):
            self.assertIn(k, s["m1_plan"])                                      # the old fields are untouched
        self.assertIn("M1v2_recording_final", res["metrics"])
        md = AUDIT.md_report([dict(res, run="synthetic")], {"now": NOW, "overdue_days": 14})
        self.assertIn("M1v2_tier_package", md)

    def test_report_runs_and_is_json_serialisable(self):
        self.build_main_session()
        res = self.p.audit()
        md = AUDIT.md_report([dict(res, run="synthetic")], {"now": NOW, "overdue_days": 14})
        self.assertIn("under-tiered-only-via-bash", md)
        json.dumps(res, default=AUDIT._jsonable)

    def test_release_causes_s6_dedup_and_headless_without_s6(self):
        p = self.p
        a, b = "sess-causes-0001", "sess-nos6-00001"
        p.event(a, "S3", "allow", "cap", outcome="V4")
        p.event(a, "S3", "allow", "chain", outcome="V3")
        p.event(a, "S3b", "block", "none", outcome="S3b", decision_records=0)
        p.event(a, "S5", "block", "none", outcome="prose", key="qs-aaaaaaaaaaaaaaaa")
        p.event(a, "S5", "block", "none", outcome="prose", key="qs-aaaaaaaaaaaaaaaa")      # same key: counted once
        p.event(a, "S3", "allow", "error", outcome="V3")
        p.event(a, "S6", "allow", decision_records=0)
        p.event(a, "S6", "allow", decision_records=2)
        p.event(b, "S2", "deny", "none", outcome="decision", lineage_id="lq-" + "b" * 16)       # headless, no S6
        res = p.audit()
        sa, sb = session_of(res, a), session_of(res, b)
        self.assertEqual(sa["events"]["release_by_cause"], {"cap": 1, "chain": 1, "error": 1, "other": 0})
        self.assertEqual(sa["events"]["Stop_block"], 2)            # S3b + S5 (the repeated S5 key is deduplicated)
        self.assertEqual(sa["s6_count"], 2)
        self.assertEqual(sa["s6_last_decision_records"], 2)
        self.assertIn("S6-ledger-mismatch", sa["flags"])           # S6 says 2, effective ledger 0
        self.assertIn("headless-no-S6", sb["flags"])
        self.assertNotIn("headless-no-S6", sa["flags"])
        self.assertIn("caps-violation", sa["flags"])               # the same S5 key blocked twice: cap is 1 per key
        self.assertTrue(any("Stop key" in v for v in sa["caps_violations"]))

    def test_conduct_receipt_flag_only_for_sessions_with_records_and_no_receipt(self):
        sid, _b1 = self.build_main_session()
        s = session_of(self.p.audit(), sid)
        self.assertFalse(s["conduct_receipt"])
        self.assertIn("no-conduct-receipt", s["flags"])
        self.p.event(sid, "S4", "allow", outcome="conduct-read:v2", key="d-main-format")
        s = session_of(self.p.audit(), sid)
        self.assertTrue(s["conduct_receipt"])
        self.assertNotIn("no-conduct-receipt", s["flags"])

    def test_caps_violation_detected_from_events(self):
        p = self.p
        sid = "sess-capsv-00001"
        for _ in range(4):
            p.event(sid, "S2", "deny", "none", outcome="decision", lineage_id="lq-" + "c" * 16)
        sid2 = "sess-capsv-00002"
        for i in range(6):
            p.event(sid2, "S2", "deny", "none", outcome="decision", lineage_id="lq-%016x" % i)
        res = p.audit()
        self.assertTrue(any("lineage" in v for v in session_of(res, sid)["caps_violations"]))
        self.assertTrue(any("session cap" in v for v in session_of(res, sid2)["caps_violations"]))
        self.assertFalse(any("lineage" in v for v in session_of(res, sid2)["caps_violations"]))

    def test_lineage_less_denies_use_only_the_session_cap_r3_a4_4(self):
        rule_marker = "R3-A4-4"
        p = self.p
        sid = "sess-capsv-00003"
        for _ in range(5):                                   # null lineage (class U or an unparsable question): 5 is within the session cap
            p.event(sid, "S2", "deny", "none", outcome="credential", lineage_id=None)
        sid2 = "sess-capsv-00004"
        for _ in range(6):
            p.event(sid2, "S2", "deny", "none", outcome="credential", lineage_id=None)
        res = p.audit()
        self.assertEqual(session_of(res, sid)["caps_violations"], [])
        v2 = session_of(res, sid2)["caps_violations"]
        self.assertTrue(any("session cap" in v for v in v2), v2)
        self.assertFalse(any("lineage" in v for v in v2), v2)

    def test_old_lock_overdue_trigger_and_records(self):
        p = self.p
        sid = "sess-hygiene-001"
        old = os.path.join(p.root, "gate", sid + ".lock")
        open(old, "w").close()
        os.utime(old, (NOW - 7200, NOW - 7200))
        fresh = os.path.join(p.root, "gate", "other.lock")
        open(fresh, "w").close()
        os.utime(fresh, (NOW - 60, NOW - 60))
        rec = valid_record("pr-good-record", sid)
        with open(os.path.join(p.root, "records", "nolineage__pr-good-record.json"), "w") as fh:
            json.dump(rec, fh)
        write_runs(p.root, rec)                                                    # NF-08: the runs the record names
        drift = dict(valid_record("pr-drift-record", sid), timestamps={"start": "x"})           # older schema: unexpected property
        with open(os.path.join(p.root, "records", "nolineage__pr-drift-record.json"), "w") as fh:
            json.dump(drift, fh)
        p.ledger(sid, block("d-old-one", tier="T1", ref="pr-good-record", trigger="the cache grows past 1 GB"), ts=iso(-20 * 86400))
        p.ledger(sid, block("d-dated-one", trigger="re-check after 2020-01-01"), ts=iso(-1))
        p.ledger(sid, block("d-drift-one", tier="T1", ref="pr-drift-record"), ts=iso(-1))
        p.ledger(sid, block("d-missing-one", tier="T1", ref="pr-not-there"), ts=iso(-1))
        p.event(sid, "S6", "allow", decision_records=4)
        res = p.audit()
        self.assertEqual([x["file"] for x in res["locks_old"]], [sid + ".lock"])
        s = session_of(res, sid)
        why = {x["id"]: x["why"] for x in s["revisit"]["overdue"]}
        self.assertIn("age 20 d", why["d-old-one"])
        self.assertIn("date 2020-01-01 passed", why["d-dated-one"])
        self.assertEqual(s["pipeline_refs"]["resolved"], 1)
        self.assertEqual(sorted(s["pipeline_refs"]["unresolved"]), ["pr-drift-record", "pr-not-there"])
        self.assertTrue(s["pipeline_refs"]["reasons"]["pr-drift-record"].startswith("schema-invalid"))
        self.assertEqual(s["pipeline_refs"]["reasons"]["pr-not-there"], "missing")
        self.assertEqual(res["records_summary"]["total"], 2)
        self.assertEqual(res["records_summary"]["valid"], 1)
        self.assertIn("pipeline-ref-unresolved:2", s["flags"])
        # M1 per plan: three T1 decisions with >= 2 alternatives, one resolving ref strictly, two with a lenient (existing) record
        self.assertEqual((s["m1_plan"]["declared_tier"]["num"], s["m1_plan"]["declared_tier"]["den"]), (1, 3))
        self.assertEqual((s["m1_plan"]["declared_tier_lenient_refs"]["num"], s["m1_plan"]["declared_tier_lenient_refs"]["den"]), (2, 3))

    def test_superseded_rows_counted_once(self):
        p = self.p
        sid = "sess-supersede-01"
        old = block("d-first-pass", superseded_by="d-second-pass")
        new = block("d-second-pass", tier="T1", ref="pr-x-record")
        p.ledger(sid, old)
        p.ledger(sid, new, supersedes=["d-first-pass"])
        p.ledger(sid, dict(old, subject="Choose the layout of the first-pass change again"), rev=2)     # re-declared id: one row
        res = p.audit()
        s = session_of(res, sid)
        self.assertEqual(s["ledger_rows"], 3)
        self.assertEqual(s["ledger_effective"], 1)
        self.assertEqual([x["id"] for x in s["per_decision"]], ["d-second-pass"])

    def test_fail_soft_on_corrupt_and_missing_inputs(self):
        p = self.p
        sid = "sess-corrupt-001"
        with open(os.path.join(p.root, "events.jsonl"), "w") as fh:
            fh.write("not json\n{\"v\": 1}\n\x00\x01\n")
        with open(os.path.join(p.root, "ledger.jsonl"), "w") as fh:
            fh.write("[1, 2]\n{\"session_id\": \"%s\", \"decision\": 5}\n" % sid)
        with open(os.path.join(p.root, "gate", sid + ".json"), "w") as fh:
            fh.write("{broken")
        with open(os.path.join(p.root, "records", "nolineage__pr-bad.json"), "w") as fh:
            fh.write("{broken")
        with open(os.path.join(p.tdir, sid + ".jsonl"), "w") as fh:
            fh.write("garbage\n" + json.dumps(entry("assistant", [{"type": "text", "text": "I decided to go with A instead of B for now."}], 1, sid)) + "\n")
        res = p.audit()
        s = session_of(res, sid)
        self.assertEqual(s["state"]["status"], "invalid")
        self.assertIn("state-invalid", s["flags"])
        self.assertTrue(res["problems"])
        self.assertEqual(res["records_summary"]["valid"], 0)
        # missing state tree and missing transcripts directory
        pr = AUDIT.Problems()
        r2 = AUDIT.audit_project(os.path.join(self._tmp.name, "nowhere"), os.path.join(self._tmp.name, "nada"),
                                 {"now": NOW, "overdue_days": 14, "base": None}, pr)
        self.assertEqual(r2["sessions"], [])
        self.assertTrue(list(pr))

    def test_cli_writes_json_and_markdown_and_usage_error(self):
        self.build_main_session()
        out_j, out_m = os.path.join(self._tmp.name, "o.json"), os.path.join(self._tmp.name, "o.md")
        rc = AUDIT.main(["--project", self.p.proj, "--transcripts", self.p.tdir, "--hooks-dir", HOOKS_DIR, "--json", out_j, "--md", out_m])
        self.assertEqual(rc, 0)
        with open(out_j) as fh:
            self.assertIsInstance(json.load(fh), list)
        with open(out_m) as fh:
            self.assertIn("Option pipeline audit", fh.read())
        self.assertEqual(AUDIT.main([]), 2)

    def test_run_directory_layout(self):
        """`--run`: `post-_laiath/.option-pipeline` plus flat `transcripts/` with agent files next to the main one."""
        run = os.path.join(self._tmp.name, "runs", "r1")
        sid = "sess-run-layout-1"
        state = os.path.join(run, "post-_laiath", ".option-pipeline")
        os.makedirs(os.path.join(state, "gate"))
        os.makedirs(os.path.join(run, "transcripts"))
        write_jsonl(os.path.join(run, "transcripts", sid + ".jsonl"), [entry("user", "hi there", 0, sid),
                    entry("assistant", [tool("Write", {"file_path": BASE + "/a/x.py"}, "t1")], 1, sid)])
        write_jsonl(os.path.join(run, "transcripts", "agent-zz.jsonl"), [entry("assistant", [tool("Bash", {"command": "echo 1 > b/y.txt"}, "t2")], 1, sid)])
        write_jsonl(os.path.join(run, "out.jsonl"), [{"type": "result", "total_cost_usd": 0.5, "duration_ms": 1000, "num_turns": 2}])
        runs = AUDIT.find_runs(os.path.join(self._tmp.name, "runs"))
        self.assertEqual([r[0] for r in runs], ["r1"])
        res = AUDIT.audit_run(*runs[0], {"now": NOW, "overdue_days": 14, "base": None})
        s = session_of(res, sid)
        self.assertEqual(s["files"]["main_files"], ["a/x.py"])
        self.assertEqual(s["files"]["subagent_files"], ["b/y.txt"])
        self.assertEqual(s["tier_recomputed"]["session_structured"], "T0")
        self.assertEqual(s["tier_recomputed"]["session_with_bash"], "T1")
        self.assertEqual(res["run_result"]["total_cost_usd"], 0.5)

    def test_s5_final_question_m2_m3_m4(self):
        p = self.p
        sid = "sess-prose-q-0001"
        q = "Shall I go ahead and implement the flag, or do you prefer the default?"
        write_jsonl(os.path.join(p.tdir, sid + ".jsonl"), [entry("user", "do it", 0, sid),
                    entry("assistant", [{"type": "text", "text": "Done with analysis.\n" + q}], 1, sid)])
        p.event(sid, "S5", "block", "none", outcome="prose", key=REF.sentence_key(q))
        p.event(sid, "S6", "allow", decision_records=0)
        res = p.audit()
        s = session_of(res, sid)
        self.assertTrue(s["final_message_prose_question"])
        self.assertEqual(s["m4"]["s5_blocks"], 1)
        self.assertEqual(s["m4"]["consent_shaped_s5_blocks"], 1)
        m = res["metrics"]
        self.assertEqual(m["M2"]["ended_with_prose_question"], 1)
        self.assertEqual(m["M3"]["still_open_after_block"], 1)


class QuestionMetrics(unittest.TestCase):
    """R1-W9-9, R1-W11-16, R1-W11-38: the audit counts questions of interactive runs and the three question-gate counts."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.p = Project(self._tmp.name)

    def esc_block(self, did, subject):
        b = block(did)
        b["subject"] = subject
        b["escalated_to_user"], b["user_only_reason"] = True, "credential"
        return b

    def test_audit_question_metrics(self):
        p, sid = self.p, "sess-qmetrics-001"
        lq1, lq2 = "lq-" + "1" * 16, "lq-" + "2" * 16
        p.ledger(sid, self.esc_block("d-tok-bad", "API token for the registry"))
        p.ledger(sid, self.esc_block("d-tok-ok", "API token for the registry"))
        ask_bad = {"questions": [{"header": "Retry", "question": "Which retry count should I use? d-tok-bad", "options": [{"label": "3"}, {"label": "5"}]}]}
        ask_ok = {"questions": [{"header": "Token", "question": "Enter the API token for the registry d-tok-ok", "options": [{"label": "Enter"}, {"label": "Skip"}]}]}
        write_jsonl(os.path.join(p.tdir, sid + ".jsonl"), [entry("user", "go", 0, sid),
                    entry("assistant", [tool("AskUserQuestion", ask_bad, "q1")], 1, sid),
                    entry("assistant", [tool("AskUserQuestion", ask_ok, "q2")], 2, sid)])
        p.event(sid, "S1", "deny", headless=False, lineage_id=lq1, outcome="scope-deny:out-of-scope")
        p.event(sid, "S1", "allow", "pipeline", headless=False, lineage_id=lq1, key="pr-aaaa")            # asked again after a deny
        p.event(sid, "S1", "allow", headless=False, lineage_id=lq2, escalated_to_user=True, key="d-tok-bad", outcome="scope-allow:C")
        p.event(sid, "S1", "allow", headless=False, lineage_id=lq2, escalated_to_user=True, key="d-tok-ok", outcome="scope-allow:C")
        p.event(sid, "S5", "block", headless=False, outcome="prose", key="qs-" + "a" * 16)
        p.event(sid, "S5", "allow", headless=False, escalated_to_user=True, outcome="prose-in-scope", key="qs-" + "b" * 16)
        p.event(sid, "S6", "allow", headless=False, decision_records=0)
        res = p.audit()
        q = session_of(res, sid)["question_metrics"]
        self.assertEqual(q["reask_after_deny"], 1, q)
        self.assertEqual(q["reask_after_deny_by_release"], {"pipeline": 1})
        self.assertEqual(q["escalation_subject_mismatch"], 1, q)                  # d-tok-bad only: d-tok-ok matches its question
        self.assertEqual(q["interactive_prose_questions"], 2, q)
        self.assertEqual(q["interactive_prose_by_outcome"], {"block:prose": 1, "allow:prose-in-scope": 1})
        m = res["metrics"]["M2"]
        self.assertEqual((m["reask_after_deny"], m["escalation_subject_mismatch"], m["interactive_prose_questions"]), (1, 1, 2), m)

    def test_audit_m2_counts_interactive(self):
        p = self.p
        inter, head = "sess-m2-interact01", "sess-m2-headless001"
        for sid in (inter, head):
            write_jsonl(os.path.join(p.tdir, sid + ".jsonl"), [entry("user", "go", 0, sid), entry("assistant", [{"type": "text", "text": "ok"}], 1, sid)])
        p.event(inter, "S1", "allow", headless=False, lineage_id="lq-" + "3" * 16)
        p.event(inter, "S1", "deny", headless=False, lineage_id="lq-" + "4" * 16, outcome="scope-deny:out-of-scope")
        p.event(inter, "S5", "allow", headless=False, escalated_to_user=True, outcome="prose-in-scope", key="qs-" + "c" * 16)
        p.event(inter, "S6", "allow", headless=False, decision_records=0)
        p.event(head, "S2", "allow", headless=True, lineage_id="lq-" + "5" * 16)
        p.event(head, "S6", "allow", headless=True, decision_records=0)
        m = p.audit()["metrics"]["M2"]
        self.assertEqual(m["interactive_sessions"], 1, m)
        self.assertEqual(m["headless_sessions"], 1, m)
        self.assertEqual(m["interactive_auq_events"], 2, m)                       # the headless S2 event is not counted
        self.assertEqual(m["interactive_prose_questions"], 1, m)
        self.assertEqual(m["unmarked_sessions"], 0, m)                            # every session here carries a mark

    def esc_session(self, sid, with_transcript, subject_ok):
        """One session with one escalate record and one AUQ allow event that cites it; the question matches the subject or not."""
        p = self.p
        did = "d-tok-" + sid[-4:]
        p.ledger(sid, self.esc_block(did, "API token for the registry"))
        text = "Enter the API token for the registry " if subject_ok else "Which retry count should I use? "
        ask = {"questions": [{"header": "Q", "question": text + did, "options": [{"label": "Enter"}, {"label": "Skip"}]}]}
        if with_transcript:
            write_jsonl(os.path.join(p.tdir, sid + ".jsonl"), [entry("user", "go", 0, sid),
                        entry("assistant", [tool("AskUserQuestion", ask, "q1")], 1, sid)])
        p.event(sid, "S1", "allow", headless=False, lineage_id="lq-" + "7" * 16, escalated_to_user=True, key=did, outcome="scope-allow:C")

    def test_r1_op2_9_mismatch_is_null_with_why_when_not_computed(self):
        # R1-op2-9: no transcript, or an offline re-run that raised, is "not computed" (None plus a why), never a 0
        p = self.p
        self.esc_session("sess-op29-aaaa", with_transcript=False, subject_ok=False)
        res = p.audit()
        q = session_of(res, "sess-op29-aaaa")["question_metrics"]
        self.assertIsNone(q["escalation_subject_mismatch"], q)
        self.assertIn("no transcript", q["escalation_subject_mismatch_why"])
        self.assertIn("first question", q["escalation_subject_mismatch_basis"])        # R1-op2-10: the metric states what it checks
        m = res["metrics"]["M2"]
        self.assertIsNone(m["escalation_subject_mismatch"], m)                        # no session was computed
        self.assertEqual((m["escalation_subject_mismatch_sessions_computed"], m["escalation_subject_mismatch_sessions_not_computed"]), (0, 1), m)
        self.esc_session("sess-op29-bbbb", with_transcript=True, subject_ok=False)
        self.esc_session("sess-op29-cccc", with_transcript=True, subject_ok=True)
        res = p.audit()
        qb = session_of(res, "sess-op29-bbbb")["question_metrics"]
        qc = session_of(res, "sess-op29-cccc")["question_metrics"]
        self.assertEqual((qb["escalation_subject_mismatch"], qb["escalation_subject_mismatch_why"]), (1, None), qb)
        self.assertEqual((qc["escalation_subject_mismatch"], qc["escalation_subject_mismatch_why"]), (0, None), qc)
        m = res["metrics"]["M2"]
        self.assertEqual(m["escalation_subject_mismatch"], 1, m)                      # summed over the computed sessions only
        self.assertEqual((m["escalation_subject_mismatch_sessions_computed"], m["escalation_subject_mismatch_sessions_not_computed"]), (2, 1), m)
        real = AUDIT.LIB.escalation_valid
        def boom(*a, **k):
            raise RuntimeError("offline re-run failed")
        AUDIT.LIB.escalation_valid = boom
        try:
            res = p.audit()
        finally:
            AUDIT.LIB.escalation_valid = real
        qb = session_of(res, "sess-op29-bbbb")["question_metrics"]
        self.assertIsNone(qb["escalation_subject_mismatch"], qb)
        self.assertIn("raised RuntimeError", qb["escalation_subject_mismatch_why"])

    def esc_events(self, sid, spec):
        """One session; `spec` is a list of (decision id, ledger row?, question text or None). Every id gets one escalated AUQ allow event;
        a ledger row only when asked for; a question in the transcript only when text is given."""
        p = self.p
        qs = []
        for did, has_row, text in spec:
            if has_row:
                p.ledger(sid, self.esc_block(did, "API token for the registry"))
            if text is not None:
                qs.append(entry("assistant", [tool("AskUserQuestion", {"questions": [{"header": "Q", "question": text + " " + did,
                          "options": [{"label": "Enter"}, {"label": "Skip"}]}]}, "q%d" % len(qs))], len(qs) + 1, sid))
            p.event(sid, "S1", "allow", headless=False, lineage_id="lq-" + "6" * 16, escalated_to_user=True, key=did, outcome="scope-allow:C")
        if not qs:       # a transcript with one question about something else, so the session has a transcript but no question that cites an id
            qs.append(entry("assistant", [tool("AskUserQuestion", {"questions": [{"header": "Q", "question": "Which colour?",
                      "options": [{"label": "Red"}, {"label": "Blue"}]}]}, "q0")], 1, sid))
        write_jsonl(os.path.join(p.tdir, sid + ".jsonl"), [entry("user", "go", 0, sid)] + qs)

    def test_r2_op2r2_3_mismatch_reports_checked_and_unchecked_counts(self):
        # R2-op2r2-3: an escalated event the re-run could not cover is counted as unchecked and is never read as "no mismatch"
        p = self.p
        good, bad = "Enter the API token for the registry", "Which retry count should I use?"
        # (a) the reviewer's repro: a ledger row for the id, a transcript, but no question that carries the id -> not computed, with the count
        self.esc_events("sess-op2r23-aaaa", [("d-tok-xx", True, None)])
        # (b) some checked, some not: one mismatching question, one id with no question, one id with no ledger row
        self.esc_events("sess-op2r23-bbbb", [("d-tok-b1", True, bad), ("d-tok-b2", True, None), ("d-tok-b3", False, good)])
        # (c) every event checked, none mismatching
        self.esc_events("sess-op2r23-cccc", [("d-tok-c1", True, good), ("d-tok-c2", True, good)])
        # (d) no transcript: every escalated event is unchecked
        self.esc_session("sess-op2r23-dddd", with_transcript=False, subject_ok=False)
        res = p.audit()
        qa, qb, qc, qd = [session_of(res, s)["question_metrics"] for s in ("sess-op2r23-aaaa", "sess-op2r23-bbbb", "sess-op2r23-cccc", "sess-op2r23-dddd")]
        self.assertIsNone(qa["escalation_subject_mismatch"], qa)
        self.assertEqual((qa["escalation_subject_checked"], qa["escalation_subject_unchecked"]), (0, 1), qa)
        self.assertIn("none of the 1 escalated events could be checked", qa["escalation_subject_mismatch_why"])
        self.assertEqual(qb["escalation_subject_mismatch"], 1, qb)                    # the count over the one checked event
        self.assertEqual((qb["escalation_subject_checked"], qb["escalation_subject_unchecked"]), (1, 2), qb)
        self.assertIn("2 of 3 escalated events could not be checked", qb["escalation_subject_mismatch_why"])
        self.assertEqual((qc["escalation_subject_mismatch"], qc["escalation_subject_mismatch_why"]), (0, None), qc)
        self.assertEqual((qc["escalation_subject_checked"], qc["escalation_subject_unchecked"]), (2, 0), qc)
        self.assertIsNone(qd["escalation_subject_mismatch"], qd)
        self.assertEqual((qd["escalation_subject_checked"], qd["escalation_subject_unchecked"]), (0, 1), qd)
        self.assertIn("1 escalated events not checked", qd["escalation_subject_mismatch_why"])
        m = res["metrics"]["M2"]
        self.assertEqual((m["escalation_subject_checked"], m["escalation_subject_unchecked"]), (3, 4), m)        # summed over all four sessions
        self.assertEqual(m["escalation_subject_mismatch"], 1, m)

    def test_rn1_rnop_7_raised_rerun_why_names_the_unchecked_count(self):
        # R1-rnop-7: when the offline re-run raises, the why still names how many escalated events were not checked. R2-rn2op-6: an event whose
        # re-run raised is unchecked, not checked, so both events here are unchecked (one raised, one has no ledger row) and the why names 2 of 2
        p = self.p
        self.esc_events("sess-rn1op7-aaaa", [("d-tok-r1", True, "Enter the API token for the registry"), ("d-tok-r2", False, "Enter the API token for the registry")])
        real = AUDIT.LIB.escalation_valid
        def boom(*a, **k):
            raise RuntimeError("offline re-run failed")
        AUDIT.LIB.escalation_valid = boom
        try:
            res = p.audit()
        finally:
            AUDIT.LIB.escalation_valid = real
        q = session_of(res, "sess-rn1op7-aaaa")["question_metrics"]
        self.assertIsNone(q["escalation_subject_mismatch"], q)
        self.assertEqual((q["escalation_subject_checked"], q["escalation_subject_unchecked"]), (0, 2), q)
        self.assertIn("raised RuntimeError", q["escalation_subject_mismatch_why"])
        self.assertIn("2 of 2 escalated events could not be checked", q["escalation_subject_mismatch_why"])
        self.assertIn("the re-run raised", q["escalation_subject_mismatch_why"])

    def test_rn2_rn2op_6_event_whose_rerun_raised_is_unchecked_while_a_covered_one_is_checked(self):
        # R2-rn2op-6: the checked count tells one story with R1-rnop-7: only the event the re-run covered is checked; the one that raised is not
        p = self.p
        self.esc_events("sess-rn2op6-aaaa", [("d-tok-s1", True, "Enter the API token for the registry"), ("d-tok-s2", True, "Enter the API token for the registry")])
        real = AUDIT.LIB.escalation_valid
        def boom_for_first(row, q, *a, **k):
            if row["decision"]["id"] == "d-tok-s1":
                raise RuntimeError("offline re-run failed")
            return real(row, q, *a, **k)
        AUDIT.LIB.escalation_valid = boom_for_first
        try:
            res = p.audit()
        finally:
            AUDIT.LIB.escalation_valid = real
        q = session_of(res, "sess-rn2op6-aaaa")["question_metrics"]
        self.assertEqual((q["escalation_subject_checked"], q["escalation_subject_unchecked"]), (1, 1), q)
        self.assertIsNone(q["escalation_subject_mismatch"], q)
        self.assertIn("1 of 2 escalated events could not be checked", q["escalation_subject_mismatch_why"])

    def test_r2_op2r2_4_one_headless_source_for_run_mode_s6_and_report(self):
        # R2-op2r2-4: a session whose only headless evidence is a ledger row is headless in run_mode, in `headless`, in the S6 flag and in the report
        p = self.p
        head, inter = "sess-op2r24-head", "sess-op2r24-inter"
        p.ledger(head, block("d-op2r24-h"), headless=True)          # no event at all: the ledger row is the only mark
        p.ledger(inter, block("d-op2r24-i"), headless=False)
        res = p.audit()
        sh, si = session_of(res, head), session_of(res, inter)
        self.assertEqual((sh["run_mode"], sh["headless"]), ("headless", True), sh)
        self.assertIn("headless-no-S6", sh["flags"])                                  # the S6 check reads the same value
        self.assertEqual((si["run_mode"], si["headless"]), ("interactive", False), si)
        self.assertNotIn("headless-no-S6", si["flags"])
        md = AUDIT.md_report([dict(res, run="synthetic")], {"now": NOW, "overdue_days": 14})
        self.assertIn("| synthetic | %s | y |" % head[:8], md)                       # the report column reads the same value
        self.assertIn("| synthetic | %s | n |" % inter[:8], md)
        self.assertEqual(res["metrics"]["M2"]["headless_sessions"], 1)

    def test_r1_op2_11_m2_has_headless_interactive_and_unmarked_buckets(self):
        # R1-op2-11: the same three buckets as `ledger_run_mode`; a session with no mark is unmarked, never interactive
        p = self.p
        head, inter, unmarked = "sess-op211-head", "sess-op211-inter", "sess-op211-none"
        p.event(head, "S2", "allow", headless=True, lineage_id="lq-" + "8" * 16)
        p.event(inter, "S1", "allow", headless=False, lineage_id="lq-" + "9" * 16)
        p.ledger(unmarked, block("d-op211-unmarked"))                                  # a ledger row with no headless mark and no event
        res = p.audit()
        self.assertEqual(session_of(res, head)["run_mode"], "headless")
        self.assertEqual(session_of(res, inter)["run_mode"], "interactive")
        self.assertEqual(session_of(res, unmarked)["run_mode"], "unmarked")
        m = res["metrics"]["M2"]
        self.assertEqual((m["headless_sessions"], m["interactive_sessions"], m["unmarked_sessions"]), (1, 1, 1), m)
        self.assertEqual(m["headless_sessions"] + m["interactive_sessions"] + m["unmarked_sessions"], len(res["sessions"]))
        # a ledger row marked headless makes a session with no event headless; marked interactive, interactive
        p.ledger("sess-op211-lh", block("d-op211-lh"), headless=True)
        p.ledger("sess-op211-li", block("d-op211-li"), headless=False)
        res = p.audit()
        self.assertEqual(session_of(res, "sess-op211-lh")["run_mode"], "headless")
        self.assertEqual(session_of(res, "sess-op211-li")["run_mode"], "interactive")
        m = res["metrics"]["M2"]
        self.assertEqual((m["headless_sessions"], m["interactive_sessions"], m["unmarked_sessions"]), (2, 2, 1), m)


class P3Telemetry(unittest.TestCase):
    """Phase P3 (OPT-G24, G28, G31-G37, G64, T17): the audit flags and measures added for the telemetry gaps."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.p = Project(self._tmp.name)

    def witness(self, sid, bid, rev=1):
        self.p.event(sid, "S4", "allow", key=bid, tier="T0", outcome="ledger:r%d" % rev)

    def test_ledger_without_event_flags_and_a_witness_clears_it_g24(self):
        p = self.p
        flagged, clean = "sess-led-flag-1", "sess-led-clean-1"
        p.ledger(flagged, block("d-no-event"))
        p.ledger(clean, block("d-with-event"))
        self.witness(clean, "d-with-event")
        res = p.audit()
        sf, sc = session_of(res, flagged), session_of(res, clean)
        self.assertEqual(sf["ledger_without_event"], ["d-no-event"])
        self.assertIn("ledger-without-event:1", sf["flags"])
        self.assertEqual(sc["ledger_without_event"], [])
        self.assertFalse([f for f in sc["flags"] if f.startswith("ledger-without-event")])

    def test_a_non_witness_event_of_the_same_key_does_not_count_g24(self):
        p = self.p
        sid = "sess-led-other-1"
        p.ledger(sid, block("d-other"))
        p.event(sid, "S4", "allow", key="d-other", tier="T0", outcome="something-else")
        self.assertEqual(session_of(p.audit(), sid)["ledger_without_event"], ["d-other"])

    def test_ledger_headless_field_is_reported_g28(self):
        p = self.p
        sid = "sess-led-mode-1"
        p.ledger(sid, block("d-one"), headless=True)
        p.ledger(sid, block("d-two"), headless=False)
        p.ledger(sid, block("d-three"))
        mode = session_of(p.audit(), sid)["ledger_run_mode"]
        self.assertEqual((mode["headless"], mode["interactive"], mode["unmarked"]), (1, 1, 1))

    def test_conduct_event_and_the_four_g35_flags(self):
        p = self.p
        sid = "sess-g35-flags-1"
        a, b = block("d-cited"), block("d-escalated")
        b["escalated_to_user"], b["user_only_reason"] = True, "credential"
        p.ledger(sid, a)
        p.ledger(sid, b)
        write_jsonl(os.path.join(p.tdir, sid + ".jsonl"), [entry("user", "go", 0, sid),
                    entry("assistant", [tool("AskUserQuestion", {"questions": [{"question": "d-cited: ok?"}]}, "q1")], 1, sid)])
        write_jsonl(os.path.join(p.tdir, sid, "subagents", "agent-a.jsonl"),
                    [entry("assistant", [tool("AskUserQuestion", {"questions": [{"question": "x"}]}, "q2")], 1, sid)])
        fl = session_of(p.audit(), sid)["flags"]
        for want in ("no-conduct-event", "auq-without-escalate:1", "subagent-auq-attempt:1", "escalate-without-auq:1"):
            self.assertIn(want, fl)
        p.event(sid, "S4", "allow", key="SessionStart:startup", outcome="conduct-injected:v3")
        s = session_of(p.audit(), sid)
        self.assertNotIn("no-conduct-event", s["flags"])
        self.assertEqual(s["conduct_events"], 1)

    def test_conduct_and_witness_events_do_not_count_as_stage_events(self):
        p = self.p
        sid = "sess-stage-count-1"
        p.ledger(sid, block("d-x"))
        self.witness(sid, "d-x")
        p.event(sid, "S4", "allow", key="SessionStart", outcome="conduct-injected:v1")
        p.event(sid, "S6", "allow", decision_records=0)
        s = session_of(p.audit(), sid)
        self.assertEqual(s["events"]["by_stage_dedup"].get("S4", 0), 0)

    def test_ephemeral_session_flag_g36(self):
        p = self.p
        sid = "sess-ephemeral-1"
        p.ledger(sid, block("d-e"))
        self.assertIn("ephemeral-session", session_of(p.audit(), sid)["flags"])
        durable = "11111111-2222-3333-4444-555555555555"
        p.ledger(durable, block("d-f"))
        self.assertNotIn("ephemeral-session", session_of(p.audit(), durable)["flags"])

    def test_stray_pipeline_root_is_audited_and_flagged_g36(self):
        p = self.p
        stray = os.path.join(p.proj, ".laiath", "tasks", "t1", ".option-pipeline")
        os.makedirs(os.path.join(stray, "gate"))
        sid = "sess-stray-0001"
        with open(os.path.join(stray, "ledger.jsonl"), "w") as fh:
            fh.write(json.dumps({"v": 1, "ts": iso(0), "session_id": sid, "lineage": "ld-" + "b" * 16, "decision": block("d-s")}) + "\n")
        res = p.audit()
        s = session_of(res, sid)
        self.assertIn("stray-root", s["flags"])
        self.assertTrue(any("stray" in str(x).lower() for x in res["problems"]))

    def test_s6_vs_ledger_counts_every_stored_decision(self):
        # FC2: S6 `decision_records` is the stored map, T0 included; `match` means it equals every effective ledger row
        p = self.p
        sid = "sess-t17-count-1"
        p.ledger(sid, block("d-low"))
        p.ledger(sid, block("d-mid", tier="T1"))
        self.witness(sid, "d-low")
        self.witness(sid, "d-mid")
        p.event(sid, "S6", "allow", decision_records=2)
        s = session_of(p.audit(), sid)
        self.assertEqual((s["ledger_t1_t2"], s["s6_vs_ledger"]), (1, "match"))
        p2 = Project(tempfile.mkdtemp(dir=self._tmp.name))
        p2.ledger(sid, block("d-low"))
        p2.ledger(sid, block("d-mid", tier="T1"))
        p2.event(sid, "S6", "allow", decision_records=1)
        self.assertEqual(session_of(p2.audit(), sid)["s6_vs_ledger"], "match-t1-t2-only (pre-T17 counter)")
        p3 = Project(tempfile.mkdtemp(dir=self._tmp.name))
        p3.ledger(sid, block("d-mid", tier="T1"))
        p3.event(sid, "S6", "allow", decision_records=7)
        self.assertTrue(session_of(p3.audit(), sid)["s6_vs_ledger"].startswith("differs"))

    def test_revisit_resolved_by_is_counted_g31(self):
        p = self.p
        sid = "sess-g31-resolve-1"
        old = block("d-old-one")
        old["resolved_by"] = "d-new-one"
        p.ledger(sid, old)
        p.ledger(sid, block("d-new-one"))
        res = p.audit()
        rv = session_of(res, sid)["revisit"]
        self.assertEqual(rv["resolved"], ["d-old-one"])
        self.assertNotIn("d-old-one", [x["id"] for x in rv["open_checks"]])
        self.assertIn("fired", res["metrics"]["M7"])
        self.assertIn("resolved", res["metrics"]["M7"])

    def test_dispatch_timings_and_m6_cost_g32(self):
        p = self.p
        sid = "sess-g32-timing-1"
        ents = [entry("user", "go", 0, sid),
                entry("assistant", [tool("Agent", {"subagent_type": "option-scout", "prompt": "x"}, "t1")], 1, sid),
                entry("user", [{"type": "tool_result", "tool_use_id": "t1", "content": "done"}], 31, sid),
                entry("assistant", [tool("Agent", {"subagent_type": "option-reviewer", "prompt": "x"}, "t2")], 32, sid),
                entry("user", [{"type": "tool_result", "tool_use_id": "t2", "content": "done"}], 42, sid)]
        write_jsonl(os.path.join(p.tdir, sid + ".jsonl"), ents)
        p.ledger(sid, block("d-t1", tier="T1"))
        res = p.audit()
        dt = session_of(res, sid)["dispatch_timings"]
        self.assertEqual((dt["n"], dt["total_s"]), (2, 40.0))
        self.assertEqual(dt["by_type"]["option-scout"]["total_s"], 30.0)
        m6 = res["metrics"]["M6"]
        self.assertEqual(m6["dispatch_s_total"], 40.0)
        self.assertIn("cost", json.dumps(m6))

    def test_m4_is_labelled_a_lower_bound_g33(self):
        self.p.ledger("sess-g33-lower-1", block("d-m4"))
        res = self.p.audit()
        md = AUDIT.md_report([dict(res, run="synthetic")], {"now": NOW, "overdue_days": 14})
        self.assertIn("lower bound", json.dumps(res["metrics"]["M4"]) + md)

    def test_lock_failed_events_are_reported_g34(self):
        p = self.p
        sid = "sess-g34-lock-1"
        p.event(sid, "S3", "allow", "error", outcome="lock-failed")
        res = p.audit()
        self.assertEqual(session_of(res, sid)["events"]["lock_failed"], 1)
        self.assertIn("lock_failed", json.dumps(res["metrics"]["M5"]))

    def test_report_header_carries_the_code_commit_g37(self):
        self.p.ledger("sess-g37-commit-1", block("d-c"))
        res = self.p.audit()
        md = AUDIT.md_report([dict(res, run="synthetic")], {"now": NOW, "overdue_days": 14, "code_commit": "abc1234", "code_commit_given": True})
        self.assertIn("code commit: abc1234", md)

    def test_m1_turn_equals_the_session_recompute_g64(self):
        sid = "sess-g64-m1-0001"
        p = self.p
        write_jsonl(os.path.join(p.tdir, sid + ".jsonl"), [entry("user", "go", 0, sid),
                    entry("assistant", [tool("Edit", {"file_path": BASE + "/kvstore/a.py"}, "e1")], 1, sid)])
        p.ledger(sid, block("d-g64"))
        s = session_of(p.audit(), sid)
        self.assertEqual(s["decisions"]["m1_turn"], s["m1_plan"]["audit_session_with_bash"])
        self.assertIn("m1_turn_blocks", s["decisions"])

    def test_window_tiering_is_reported_next_to_the_session_measure(self):
        sid = "sess-window-tier-1"
        p = self.p
        write_jsonl(os.path.join(p.tdir, sid + ".jsonl"), [entry("user", "go", 0, sid),
                    entry("assistant", [tool("Edit", {"file_path": BASE + "/kvstore/a.py"}, "e1")], 1, sid)])
        p.ledger(sid, block("d-w"))
        s = session_of(p.audit(), sid)
        self.assertIn("window", s["tier_counts"])
        self.assertIn("session_bash", s["tier_counts"])


class SavedPhase3Runs(unittest.TestCase):
    def test_reproduces_manual_numbers(self):
        # committed copy of the saved phase-3 run sa-on2-2 (state files and transcripts only)
        root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "phase3-sa-on2-2")
        opts = {"now": NOW, "overdue_days": 14, "base": None}
        found = AUDIT.find_runs(root)
        self.assertEqual(len(found), 1)
        s = AUDIT.audit_run(*found[0], opts)["sessions"][0]
        self.assertEqual(s["decisions"]["effective_ledger"], 1)
        self.assertGreaterEqual(s["decisions"]["made_estimate"], 5)
        self.assertEqual(s["tier_counts"]["bash_only_under_session"], 1)         # heredoc + python writes in two directories


if __name__ == "__main__":
    unittest.main()
