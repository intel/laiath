#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for `.laiath/scripts/claim_files_migrate.py`."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
MIGRATE = REPO_ROOT / ".laiath" / "scripts" / "claim_files_migrate.py"
FUNNEL = REPO_ROOT / ".laiath" / "scripts" / "claim_funnel.py"
HOOKS_DIR = REPO_ROOT / ".claude" / "hooks"

if str(HOOKS_DIR) not in sys.path:
    sys.path.insert(0, str(HOOKS_DIR))
import _claim_ledger as L  # noqa: E402


class TestClaimFilesMigrate(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / ".laiath" / "tasks").mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        self.tmp.cleanup()

    def _write(self, rel: str | Path, text: str) -> Path:
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        return p

    def _run_migrate(self, *args: str) -> subprocess.CompletedProcess[str]:
        cmd = [sys.executable, str(MIGRATE), *args, "--root", str(self.root)]
        return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    def _run_funnel(self, *args: str, env_extra: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        env["HOME"] = str(self.root)
        if env_extra:
            env.update(env_extra)
        cmd = [sys.executable, str(FUNNEL), *args, "--root", str(self.root)]
        return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)

    def _snapshot(self, base: Path) -> dict[str, tuple[bytes, int]]:
        snap: dict[str, tuple[bytes, int]] = {}
        for p in sorted(base.rglob("*")):
            rel = str(p.relative_to(base))
            if p.is_file():
                snap[rel] = (p.read_bytes(), p.stat().st_mtime_ns)
            elif p.is_dir():
                snap[rel + "/"] = (b"", 0)
        return snap

    def test_moves_and_keeps_content(self):
        task = ".laiath/tasks/t-move"
        plan_body = 'claims:\n  - label: p1\n    claim: "plan claim text"\n    downstream_agent: implement\n'
        rt_body = 'claims:\n  - label: r1\n    claim: "red-team claim text"\n    downstream_agent: check\n'
        chk_body = 'claims:\n  - label: k1\n    claim: "check claim text"\n    downstream_agent: implement\n'
        existing_body = 'claims:\n  - label: p2\n    claim: "already migrated"\n    downstream_agent: implement\n'

        self._write(f"{task}/claims.yaml", plan_body)
        self._write(f"{task}/claims-red-team.yaml", rt_body)
        self._write(f"{task}/claims-check.yaml", chk_body)
        self._write(f"{task}/claims-id-map.json", '{"p1": "c1"}\n')
        self._write(f"{task}/claims/plan-existing.yaml", existing_body)
        self._write(f"{task}/claims/plan-existing.id-map.json", '{"p2": "c2"}\n')
        self._write(f"{task}/claims/check-old.id-map.json", '{"k1": "c3"}\n')

        res = self._run_migrate("t-move")
        self.assertEqual(res.returncode, 0, res.stderr)

        lines = [ln for ln in res.stdout.splitlines() if ln.strip()]
        self.assertEqual(len(lines), 6, lines)

        self.assertFalse((self.root / task / "claims.yaml").exists())
        self.assertFalse((self.root / task / "claims-red-team.yaml").exists())
        self.assertFalse((self.root / task / "claims-check.yaml").exists())
        self.assertFalse((self.root / task / "claims-id-map.json").exists())
        self.assertFalse((self.root / task / "claims" / "plan-existing.id-map.json").exists())
        self.assertFalse((self.root / task / "claims" / "check-old.id-map.json").exists())

        self.assertEqual((self.root / task / "claims" / "plan-legacy.yaml").read_text(encoding="utf-8"), plan_body)
        self.assertEqual((self.root / task / "claims" / "red-team-legacy.yaml").read_text(encoding="utf-8"), rt_body)
        self.assertEqual((self.root / task / "claims" / "check-legacy.yaml").read_text(encoding="utf-8"), chk_body)
        self.assertEqual((self.root / task / "claims" / "plan-existing.yaml").read_text(encoding="utf-8"), existing_body)

    def test_refuses_existing_target(self):
        cases = [
            (
                "t-col-plan",
                {
                    "claims.yaml": "claims: []\n",
                    "claims/plan-legacy.yaml": "existing target\n",
                    "claims-red-team.yaml": "claims: []\n",
                    "claims-id-map.json": "{}\n",
                },
            ),
            (
                "t-col-agent",
                {
                    "claims-red-team.yaml": "claims: []\n",
                    "claims/red-team-legacy.yaml": "existing target\n",
                    "claims-id-map.json": "{}\n",
                },
            ),
            (
                "t-col-unprefixed",
                {
                    "claims/r5-fix.yaml": "claims: []\n",
                    "claims/main-legacy-r5-fix.yaml": "existing target\n",
                    "claims/r5-fix.id-map.json": "{}\n",
                },
            ),
            (
                "t-col-two-sources",
                {
                    "claims.yaml": "claims: []\n",
                    "claims-plan.yaml": "claims: []\n",
                    "claims-id-map.json": "{}\n",
                },
            ),
        ]
        for slug, files in cases:
            with self.subTest(slug=slug):
                task_dir = self.root / ".laiath" / "tasks" / slug
                for rel, body in files.items():
                    self._write(f".laiath/tasks/{slug}/{rel}", body)
                before = self._snapshot(task_dir)

                res = self._run_migrate(slug)
                self.assertEqual(res.returncode, 2, res.stdout + res.stderr)
                self.assertTrue(res.stderr.strip())
                self.assertEqual(self._snapshot(task_dir), before)

    def test_check_rc_and_readonly(self):
        task = ".laiath/tasks/t-check"
        self._write(f"{task}/claims.yaml", 'claims:\n  - claim: "x"\n')
        self._write(f"{task}/claims-debug.yaml", 'claims:\n  - claim: "y"\n')
        self._write(f"{task}/claims-id-map.json", "{}\n")
        self._write(f"{task}/claims/orphan.yaml", 'claims:\n  - claim: "z"\n')
        self._write(f"{task}/claims/plan-ok.id-map.json", "{}\n")

        before = self._snapshot(self.root / ".laiath" / "tasks")

        chk1 = self._run_migrate("t-check", "--check")
        self.assertEqual(chk1.returncode, 1, chk1.stdout + chk1.stderr)
        self.assertIn("t-check", chk1.stdout)
        self.assertEqual(self._snapshot(self.root / ".laiath" / "tasks"), before)

        chk_all = self._run_migrate("--all", "--check")
        self.assertEqual(chk_all.returncode, 1, chk_all.stdout + chk_all.stderr)
        self.assertEqual(self._snapshot(self.root / ".laiath" / "tasks"), before)

        mig = self._run_migrate("t-check")
        self.assertEqual(mig.returncode, 0, mig.stderr)

        chk2 = self._run_migrate("t-check", "--check")
        self.assertEqual(chk2.returncode, 0, chk2.stdout + chk2.stderr)
        chk_all2 = self._run_migrate("--all", "--check")
        self.assertEqual(chk_all2.returncode, 0, chk_all2.stdout + chk_all2.stderr)

    def test_archive_untouched(self):
        arch = ".laiath/tasks/archive/archived-task"
        self._write(f"{arch}/claims.yaml", "arch-plan\n")
        self._write(f"{arch}/claims-red-team.yaml", "arch-rt\n")
        self._write(f"{arch}/claims-id-map.json", "{}\n")
        self._write(f"{arch}/claims/foo.id-map.json", "{}\n")
        self._write(f"{arch}/claims/unprefixed.yaml", "arch-unprefixed\n")

        act = ".laiath/tasks/active-task"
        self._write(f"{act}/claims.yaml", "active-plan\n")
        self._write(f"{act}/claims-id-map.json", "{}\n")

        arch_before = self._snapshot(self.root / arch)

        chk_before = self._run_migrate("--all", "--check")
        self.assertEqual(chk_before.returncode, 1)
        self.assertIn("active-task", chk_before.stdout)
        self.assertNotIn("archived-task", chk_before.stdout)
        self.assertEqual(self._snapshot(self.root / arch), arch_before)

        mig = self._run_migrate("--all")
        self.assertEqual(mig.returncode, 0, mig.stderr)
        self.assertEqual(self._snapshot(self.root / arch), arch_before)
        self.assertTrue((self.root / act / "claims" / "plan-legacy.yaml").is_file())
        self.assertFalse((self.root / act / "claims.yaml").exists())
        self.assertFalse((self.root / act / "claims-id-map.json").exists())

        chk_after = self._run_migrate("--all", "--check")
        self.assertEqual(chk_after.returncode, 0, chk_after.stdout + chk_after.stderr)
        self.assertEqual(self._snapshot(self.root / arch), arch_before)

    def test_migrated_pass_ids_stand(self):
        # RT-22 & A3-9: before/after equality uses `standing implement` WITHOUT `--task` (ledger only);
        # after the move, `standing implement --task <fixture task>` produces the same ids.
        session = "sess-mig-pass-stand"
        task_slug = "t-standing"
        claim_text = "All migrated claims remain standing in the ledger"
        evidence_file = "evidence/proof.md"
        self._write(evidence_file, "proof\n")

        self._write(
            f".laiath/tasks/{task_slug}/claims.yaml",
            f'claims:\n  - label: p1\n    claim: "{claim_text}"\n    downstream_agent: implement\n',
        )
        self._write(f".laiath/tasks/{task_slug}/claims-id-map.json", '{"p1": "c1"}\n')
        self._write(f".laiath/tasks/{task_slug}/claims/plan-legacy.id-map.json", '{"p1": "c1"}\n')

        old_home = os.environ.get("HOME")
        os.environ["HOME"] = str(self.root)
        try:
            L.load_key(L.key_path(session=session), create=True)
            owner = f"{session}:plan"
            t0 = 1000.0
            r1 = L.append(
                str(self.root),
                session,
                "declared",
                claim_id="c1",
                owner=owner,
                data={
                    "label": "p1",
                    "text": claim_text,
                    "evidence": [evidence_file],
                    "claim_kind": "design_premise",
                    "critical": False,
                    "irrev": False,
                    "downstream": "implement",
                    "task": f".laiath/tasks/{task_slug}",
                },
                at=t0,
            )
            self.assertIsNotNone(r1)
            self.assertIsNotNone(L.append(str(self.root), session, "dispatched", "c1", owner, {"round": 1}, at=t0 + 1))
            self.assertIsNotNone(
                L.append(
                    str(self.root),
                    session,
                    "reviewer_launched",
                    "c1",
                    owner,
                    {"round": 1, "revision": 1, "launcher": "claim-audit-dispatcher", "vote": True},
                    at=t0 + 1,
                )
            )
            self.assertIsNotNone(
                L.append(
                    str(self.root),
                    session,
                    "verdict",
                    "c1",
                    owner,
                    {"round": 1, "revision": 1, "seat": "s0", "verdict": "CONFIRM", "prompt_ok": True},
                    at=t0 + 2,
                )
            )
            self.assertIsNotNone(
                L.append(
                    str(self.root),
                    session,
                    "verdict",
                    "c1",
                    owner,
                    {"round": 1, "revision": 1, "seat": "s1", "verdict": "CONFIRM", "prompt_ok": True},
                    at=t0 + 3,
                )
            )
        finally:
            if old_home is None:
                os.environ.pop("HOME", None)
            else:
                os.environ["HOME"] = old_home

        before = self._run_funnel("standing", "implement")
        self.assertEqual(before.returncode, 0, before.stderr)
        before_ids = [ln.strip() for ln in before.stdout.splitlines() if ln.strip()]
        self.assertEqual(before_ids, [f"c1 {session}"])

        mig = self._run_migrate(task_slug)
        self.assertEqual(mig.returncode, 0, mig.stderr)

        after = self._run_funnel("standing", "implement")
        self.assertEqual(after.returncode, 0, after.stderr)
        after_ids = [ln.strip() for ln in after.stdout.splitlines() if ln.strip()]
        self.assertEqual(after_ids, before_ids)

        after_task = self._run_funnel("standing", "implement", "--task", task_slug)
        self.assertEqual(after_task.returncode, 0, after_task.stderr)
        task_ids = [ln.strip() for ln in after_task.stdout.splitlines() if ln.strip()]
        self.assertEqual(task_ids, after_ids)

    def test_unprefixed_moved_to_main_legacy(self):
        task = ".laiath/tasks/t-unprefixed"
        r5_body = 'claims:\n  - label: u1\n    claim: "unprefixed claim"\n'
        plan_body = 'claims:\n  - label: px\n    claim: "plan x"\n'
        rt_body = 'claims:\n  - label: ry\n    claim: "red-team y"\n'
        main_body = 'claims:\n  - label: mz\n    claim: "main z"\n'

        self._write(f"{task}/claims/r5-fix.yaml", r5_body)
        self._write(f"{task}/claims/plan-x.yaml", plan_body)
        self._write(f"{task}/claims/red-team-y.yaml", rt_body)
        self._write(f"{task}/claims/main-z.yaml", main_body)

        chk1 = self._run_migrate("t-unprefixed", "--check")
        self.assertEqual(chk1.returncode, 1, chk1.stdout + chk1.stderr)
        self.assertIn("r5-fix.yaml", chk1.stdout)

        mig = self._run_migrate("t-unprefixed")
        self.assertEqual(mig.returncode, 0, mig.stderr)

        self.assertFalse((self.root / task / "claims" / "r5-fix.yaml").exists())
        self.assertEqual((self.root / task / "claims" / "main-legacy-r5-fix.yaml").read_text(encoding="utf-8"), r5_body)
        self.assertEqual((self.root / task / "claims" / "plan-x.yaml").read_text(encoding="utf-8"), plan_body)
        self.assertEqual((self.root / task / "claims" / "red-team-y.yaml").read_text(encoding="utf-8"), rt_body)
        self.assertEqual((self.root / task / "claims" / "main-z.yaml").read_text(encoding="utf-8"), main_body)

        chk2 = self._run_migrate("t-unprefixed", "--check")
        self.assertEqual(chk2.returncode, 0, chk2.stdout + chk2.stderr)

        # Runtime schema read: override author_agents in tmpdir schema and verify prefix check uses it
        task2 = ".laiath/tasks/t-schema-rt"
        self._write(".claude/hooks/claim_schema.json", json.dumps({"author_agents": ["custom-agent"]}))
        self._write(f"{task2}/claims/custom-agent-ok.yaml", "custom\n")
        self._write(f"{task2}/claims/red-team-y.yaml", rt_body)
        mig2 = self._run_migrate("t-schema-rt")
        self.assertEqual(mig2.returncode, 0, mig2.stderr)
        self.assertTrue((self.root / task2 / "claims" / "custom-agent-ok.yaml").is_file())
        self.assertFalse((self.root / task2 / "claims" / "red-team-y.yaml").exists())
        self.assertEqual(
            (self.root / task2 / "claims" / "main-legacy-red-team-y.yaml").read_text(encoding="utf-8"),
            rt_body,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
