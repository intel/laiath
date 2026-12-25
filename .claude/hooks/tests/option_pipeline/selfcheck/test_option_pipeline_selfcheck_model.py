# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Quick checks of the executable self-check (items (a) and (b)); the slow runs are opt-in CLI modes:

    python selfcheck/selfcheck_run.py run --seeds 0:800 --out model-run.md [--shrink]
    python selfcheck/selfcheck_mutate.py run --work <dir inside the repo> --jobs 6 --out mutation-report.md

Here: the seeded traces 0..43 agree with the real hooks (the mutation run kills its model-stage mutants with exactly these
seeds), the generator is deterministic and covers every scenario and profile, the mutant table applies exactly once to the
live files, and the model is sensitive (a deliberately mutated scratch copy diverges).
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
OPDIR = os.path.dirname(HERE)
for _p in (HERE, OPDIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import selfcheck_gen as G  # noqa: E402
import selfcheck_model as M  # noqa: E402
import selfcheck_mutate as MU  # noqa: E402
import selfcheck_mutants_table as T  # noqa: E402
import selfcheck_run as RUN  # noqa: E402
from _testkit_option_pipeline import HOOKS_DIR  # noqa: E402


class ModelAgainstHooks(unittest.TestCase):
    def test_seeds_0_to_43_match_real_hooks(self):
        # rule: K11 K12 K25 K26 K31 K32 R3 R4 R5 R6 R7 R8 S3b S5 S6
        res = RUN.run_range(list(range(0, 44)), 4)
        bad = [(s, [v["kind"] for v in vs]) for s, _sc, _n, vs, _c, _u in res if vs]
        self.assertEqual(bad, [])

    def test_fixed_claim_ledger_traces_match_real_hooks(self):
        # rule: S3b S6   (R1-w7reviewb-15: the claim-ledger suppression, the once-text and the S6 features)
        seeds = list(range(G.FIXED_BASE, G.FIXED_BASE + G.FIXED_N))
        res = RUN.run_range(seeds, 3)
        self.assertEqual([s for s, _sc, _n, _vs, _c, _u in res], seeds)
        bad = [(s, [v["kind"] for v in vs]) for s, _sc, _n, vs, _c, _u in res if vs]
        self.assertEqual(bad, [])

    def test_no_expectation_carries_an_unspecified_tag(self):
        # the ambiguity tolerances are gone (DR-A01..DR-A14): a divergence is a defect, never a documented gap
        RUN.UNSPEC.clear()
        for seed in range(0, 12):
            self.assertEqual(RUN.kinds_of(G.gen_trace(seed)), [], seed)
        self.assertEqual(RUN.UNSPEC, set())

    def test_a_single_seed_report_is_empty_for_a_clean_trace(self):
        self.assertEqual(RUN.kinds_of(G.gen_trace(3)), [])


class Generator(unittest.TestCase):
    def test_traces_are_deterministic(self):
        for seed in (0, 7, 123):
            self.assertEqual(RUN.brief_step(G.gen_trace(seed)["steps"][0]), RUN.brief_step(G.gen_trace(seed)["steps"][0]))
            self.assertEqual(G.gen_trace(seed)["scenario"], G.gen_trace(seed)["scenario"])
            self.assertEqual(len(G.gen_trace(seed)["steps"]), len(G.gen_trace(seed)["steps"]))

    def test_every_scenario_and_profile_is_generated(self):
        scen, prof = set(), set()
        for seed in range(0, 300):
            t = G.gen_trace(seed)
            scen.add(t["scenario"])
            prof.add(t["profile"])
        self.assertEqual(scen, {"plain", "flood_auq", "release_r5", "stop_chain", "i58", "long_run", "supersede", "id_overflow",
                                "interactive_all", "s5_window", "bash_matrix"})
        self.assertEqual(prof, {"headless", "interactive", "mixed", "subagent", "chaos"})

    def test_ambiguity_list_is_documented(self):
        self.assertEqual(len(M.AMBIGUITIES), 14)
        for k, v in M.AMBIGUITIES.items():
            self.assertTrue(v.strip(), k)


class MutantTable(unittest.TestCase):
    def test_every_mutant_applies_exactly_once_to_the_live_files(self):
        self.assertEqual(MU.applicable(MU.REPO), [])
        self.assertGreaterEqual(len(T.M), 300)
        self.assertEqual(len({m[0] for m in T.M}), len(T.M))

    def test_every_mutant_names_a_rule_and_a_note(self):
        for mid, rules, target, old, new, note, nth in T.M:
            self.assertTrue(rules and note and target in MU.FILES and old != new, mid)


class ModelIsSensitive(unittest.TestCase):
    def test_a_mutated_scratch_copy_diverges(self):
        # mutants: P01 R8 A22: a model that cannot see a changed hook is worthless
        with tempfile.TemporaryDirectory(dir=OPDIR) as scratch:
            hooks = os.path.join(scratch, "hooks")
            shutil.copytree(HOOKS_DIR, hooks, ignore=shutil.ignore_patterns("tests", "__pycache__"))
            row = next(m for m in T.M if m[0] == "A22")
            path = os.path.join(hooks, MU.FILES[row[2]])
            text = MU.read(path)
            MU.write(path, MU.apply_mutant(text, row[3], row[4], row[6]))
            self.assertTrue(any(RUN.kinds_of(G.gen_trace(s), hooks) for s in range(0, 44)))


if __name__ == "__main__":
    unittest.main()
