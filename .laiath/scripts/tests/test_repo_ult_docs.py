# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Anchors for the repo-wide ULT rule text in check.md, runner.md and the docs/harness article."""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
def _read_agent(rel: str) -> str:
    p = ROOT / rel
    parts = [p.read_text(encoding="utf-8")]
    refs = p.parent / "references"
    if refs.is_dir():
        for r in sorted(refs.glob(f"{p.stem}-*.md")):
            parts.append(r.read_text(encoding="utf-8"))
    return "\n".join(parts)


CHECK = _read_agent(".claude/agents/check.md")
RUNNER = _read_agent(".claude/agents/runner.md")
ARTICLE = (ROOT / "docs/harness/repo-wide-ult-gate.md").read_text(encoding="utf-8")


def _kult_body(src: str) -> str:
    parts = []
    for name in ("_kult_remote", "_kult_prepare", "_kult_execute"):
        if f"def {name}(" not in src:
            continue
        start = src.index(f"def {name}(")
        m = re.search(r"^def ", src[start + 1:], re.M)
        parts.append(src[start:start + 1 + m.start()] if m else src[start:])
    return "\n".join(parts)


def _kult_pairs(src: str) -> set:
    return set(re.findall(r'out\("([a-z-]+)", f?"([^"{]+)', _kult_body(src)))


def _kult_reason_gaps(src: str, article: str) -> list:
    """Every out(result, reason) literal of _kult_remote must appear in its article table row."""
    gaps = []
    for result, reason in sorted(_kult_pairs(src)):
        rows = [l for l in article.splitlines() if l.startswith("| `" + result + "` |")]
        if not rows or reason not in rows[0]:
            gaps.append(result + ":" + reason)
    return gaps


def _gpu_probe_row_gaps(vt: str) -> list:
    rows = [l for l in vt.splitlines() if l.startswith("| `LAIATH_GPU_PROBE`")]
    if not rows:
        return ["row-missing"]
    gaps = []
    if "kult remote route" not in rows[0]:
        gaps.append("no-kult-remote-route")
    for bad in ("does not read", "read only by"):
        if bad in rows[0]:
            gaps.append("stale:" + bad)
    return gaps


# Frozen literals for the negative proof (no git call at test time):
# row 114 of validation-testset.md at b51dda58d; rows 154-155 of the gate doc at 7142ad5bb.
OLD_GPU_PROBE_ROW = '| `LAIATH_GPU_PROBE` / `LAIATH_GPU_EXPECT` | probe command (default `sycl-ls`) run via EXEC, and regex (default `level_zero:gpu`); first matching line = `device`, cached per machine+commit in `.validation-stamp.json`. Probe fails/no match \u2192 `no-gpu`. `LAIATH_GPU_PROBE` is read only by `run`\'s device probe; `validation_status.py probe` runs `gpu_env_probe.sh` through EXEC and ignores it; on an image-toolchain box the env probe is wrapped through the SYNC hook\'s `EXEC` line. The kult remote route probes the box through `LAIATH_GPU_EXEC` in a login shell (`docs/harness/repo-wide-ult-gate.md`, "Remote GPU") and does not read `LAIATH_GPU_PROBE`. |'
OLD_KULT_ROWS = '| `not-run` | `remote-sync-failed` (no commit, or the hook failed or printed no matching `SYNCED`), `remote-no-sync` (`LAIATH_GPU_SYNC` unset), `remote-no-stamp`, `remote-stale` (stamp differs from the commit), `no-gpu`, `toolchain-absent:icpx`, `toolchain-absent:cargo`, `catalog-empty` |\n| `infra-interrupted` | `sync-255`, `probe-255`, `ssh-255` (job start), `job-lost` (or the reason `remote_job.poll` gives), `stamp-changed` |'


class RepoUltDocs(unittest.TestCase):
    def test_check_md_anchors(self):
        for needle in (
            "repo-ult:",
            "repo-ult-quarantined:",
            "repo_ult in (green, exempt)",
            "--show-base",
            ".laiath/scripts/repo_ult.py",
            ".laiath/scripts/repo_ult_stages_local.py",
        ):
            self.assertIn(needle, CHECK, needle)

    def test_check_md_unverified_token(self):
        lines = [l for l in CHECK.splitlines() if "`unverified:" in l]
        self.assertTrue(lines)
        self.assertTrue(any("repo-ult:<stage>:<result>:<reason>" in l for l in lines))

    def test_check_md_guard_list_and_snippet(self):
        for path in (".laiath/scripts/repo_ult.py", ".laiath/scripts/repo_ult_stages_local.py"):
            self.assertGreaterEqual(CHECK.count(path), 2, path)

    def test_runner_md_section(self):
        self.assertIn("## Repo-wide ULT run (REPO-ULT:)", RUNNER)
        self.assertIn("FIX-VERIFY: repo-ult", RUNNER)
        self.assertIn("repo-ult <task> --partial --detach", RUNNER)
        self.assertIn("repo-ult <task> --partial --detach", ARTICLE)

    def test_article_names_every_refusal_token(self):
        src = (ROOT / ".laiath/scripts/repo_ult.py").read_text(encoding="utf-8")
        tokens = set(re.findall(r'_refuse\("([a-z-]+)"', src))
        self.assertTrue(tokens)
        for t in tokens:
            self.assertIn("`" + t + "`", ARTICLE, t)

    def test_article_defines_stage_counts(self):
        for s in ("`selected`", "`unmarked`", "`results`", "`missing`", "selection plan json", "reports 0 for the plan counts",
                  "`kult=missing`"):
            self.assertIn(s, ARTICLE, s)

    def test_article_headings_and_fields(self):
        for h in ("## Run", "## Record", "## Applicability", "## Enforcement", "## Re-run policy", "## GPU unavailable"):
            self.assertTrue(re.search(r"^" + re.escape(h) + r"$", ARTICLE, re.M), h)
        for f in ("head", "tree", "stages_impl", "stages", "quarantined_tests", "gpu"):
            self.assertIn("`" + f + "`", ARTICLE, f)

    def test_article_stages_contract(self):
        for s in ("repo_ult_stages_local.py", "toolchain-absent", "no-gpu", "catalog-empty", "stages_impl"):
            self.assertIn(s, ARTICLE, s)

    def test_article_remote_kult_route(self):
        self.assertTrue(re.search(r"^## Remote GPU \(kult remote route\)$", ARTICLE, re.M))
        for s in ("infra-interrupted", "kult-remote", "KULT-REMOTE commit=<sha> source=head|working-tree",
                  "`.synced_commit`", "LAIATH_GPU_SYNC", "remote_job", "fail-final", "stamp-changed",
                  "remote-stale", "remote-no-stamp", "remote-sync-failed", "gpu-sync-contract.md",
                  "remote-container-exec", "start-failed", "LAIATH_KULT_PROBE_TIMEOUT_S", "LAIATH_GPU_PROBE",
                  "LAIATH_GPU_EXEC", ".synced_ship", "KULT-SHIP", "falls back to 180",
                  "`probe-255` (or the probe timeout)", "a container `LAIATH_GPU_EXEC` or `LAIATH_GPU_SYNC`",
                  "LAIATH_GPU_NO_SHIP=1", "LAIATH_KULT_DEVICE_SELECTOR",
                  "remote_test.py --box <B> --container <C> --"):
            self.assertIn(s, ARTICLE, s)
        self.assertNotIn("the Kernel ULT needs the local GPU", ARTICLE)

    def test_article_lists_every_kult_remote_reason(self):
        src = (ROOT / ".laiath/scripts/repo_ult_stages_local.py").read_text(encoding="utf-8")
        pairs = _kult_pairs(src)
        self.assertGreaterEqual(len(pairs), 12, sorted(pairs))
        self.assertEqual(_kult_reason_gaps(src, ARTICLE), [])

    def test_vt_gpu_probe_row_names_kult_route(self):
        vt = (ROOT / ".claude/commands/laiath/validation-testset.md").read_text(encoding="utf-8")
        self.assertEqual(_gpu_probe_row_gaps(vt), [])

    def test_doc_pins_red_on_old_text(self):
        self.assertTrue(_gpu_probe_row_gaps(OLD_GPU_PROBE_ROW))
        src = (ROOT / ".laiath/scripts/repo_ult_stages_local.py").read_text(encoding="utf-8")
        gaps = _kult_reason_gaps(src, OLD_KULT_ROWS)
        self.assertIn("not-run:remote-container-exec", gaps)
        self.assertIn("infra-interrupted:start-failed", gaps)

    def test_d1_multibox_kult_section(self):
        self.assertIn("\n## Multi-box kult\n", ARTICLE)
        sec = ARTICLE.split("\n## Multi-box kult\n", 1)[1].split("\n## ", 1)[0]
        for tok in ("LAIATH_KULT_BOXES", "KULT-MULTI", "shard-coverage", "shard-targets-differ",
                    "shard-harness-error", "REPO-ULT-PARTIAL-BOX", "kult_boxes", "local-primary", "`off`"):
            self.assertIn(tok, sec, tok)

    def test_d2_join_rule_in_reference(self):
        ref = (ROOT / ".claude/commands/laiath/references/validation-testset-c-execution-and-gate.md").read_text(
            encoding="utf-8")
        sec8 = ref.split("## 8. ", 1)[1].split("\n## 9. ", 1)[0]
        self.assertIn("Join a box mid-run", sec8)
        for tok in ("box-join", "BOX-JOIN-FAIL", "BOX-LEAVE", "box-fault", "LAIATH_BOX_SYNC_LOCK_CAP_S",
                    "head-moved", "same-card", "BOX-LEFT"):
            self.assertIn(tok, sec8, tok)
        for bad in ("KULT-JOIN", "joinable"):
            self.assertNotIn(bad, ARTICLE, bad)


if __name__ == "__main__":
    unittest.main()
