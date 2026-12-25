# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for .laiath/scripts/ult_rows.py (stage row accounting module)."""
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ult_rows  # noqa: E402

REPO = Path(__file__).resolve().parents[3]

STAGE = """# stage
## ULT
| U | requirement | design | est_min | command |
|---|---|---|---|---|
| U1 | build | b | 1 | `python -m py_compile a.py` |
| U2 | t | t | 1 | `python t2.py` |
| U3 | t | t | 1 | `python t3a.py && python t3b.py` |

## Other
"""
FIX3 = """## ULT
| U | requirement | design | est_min | command |
|---|---|---|---|---|
| U1 | r | d | 1 | `python f1.py` |
| U2 | r | d | 1 | `python f2.py` |
"""
WP1 = """## ULT
| U | requirement | design | est_min | command |
|---|---|---|---|---|
| U1 | r | d | 1 | `python w1.py` |
| U2 | r | d | 1 | `python w2.py \\| tail -1` |
"""


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.task = Path(self._tmp.name) / "t1"
        (self.task / "wp").mkdir(parents=True)
        (self.task / "wp" / "WP-BUILD-ULT.md").write_text(STAGE, encoding="utf-8")
        (self.task / "wp" / "FIX3.md").write_text(FIX3, encoding="utf-8")
        (self.task / "wp" / "WP1.md").write_text(WP1, encoding="utf-8")

    def req(self, line):
        return ult_rows.required(self.task, "wp/WP-BUILD-ULT.md", line)

    def keys(self, line):
        return [k for k, _, _ in self.req(line)]


class TestHeaderAndUid(Base):
    def test_command_column_chosen_by_header(self):
        text = ("## ULT\n| row | command | where |\n|---|---|---|\n"
                "| U1 | `python a.py` | `ignored.txt` |\n")
        self.assertEqual(ult_rows.parse_rows(text), {"U1": ["python a.py"]})

    def test_bare_path_cell_names_expected_header(self):
        text = ("## ULT\n| id | requirement | design | est_min | command |\n|---|---|---|---|---|\n"
                "| U1 | r | d | 1 | tests/run_it.sh |\n")
        errs = []
        self.assertEqual(ult_rows.parse_rows(text, errs), {"U1": []})
        self.assertEqual(len(errs), 1)
        self.assertIn("| id | requirement | design | est_min | command |", errs[0])
        (self.task / "wp" / "WP-BUILD-ULT.md").write_text(text, encoding="utf-8")
        bad = [src for k, _, src in self.req(None) if k.startswith("BAD-")]
        self.assertTrue(bad and "| id | requirement | design | est_min | command |" in bad[0])

    def test_word_keys_resolve(self):
        text = ("## ULT\n| id | requirement | design | est_min | command |\n|---|---|---|---|---|\n"
                "| U1 | r | d | 1 | `python a.py` |\n| U-A-1 | r | d | 1 | `python b.py` |\n")
        (self.task / "wp" / "WP-BUILD-ULT.md").write_text(text, encoding="utf-8")
        self.assertEqual(self.keys("U-A-1"), ["U1", "U-A-1"])


class TestRequired(Base):
    def test_stage_rows_without_ult_rows_line(self):
        r = self.req(None)
        self.assertEqual([k for k, _, _ in r], ["U1", "U2", "U3"])
        self.assertEqual(r[2][1], ["python t3a.py && python t3b.py"])

    def test_loop_rows_resolve_from_ult_rows_line(self):
        self.assertEqual(self.keys("FIX3"), ["U1", "FIX3-U1", "FIX3-U2"])
        r = self.req("WP1/U2")
        self.assertEqual([k for k, _, _ in r], ["U1", "WP1-U2"])
        self.assertEqual(r[1][1], ["python w2.py | tail -1"])

    def test_ult_rows_all(self):
        self.assertEqual(self.keys("all"), ["U1", "U2", "U3"])
        self.assertEqual(self.keys("all U2"), ["U1", "U2", "U3"])
        self.assertEqual(self.keys("ALL"), self.keys("all"))
        self.assertFalse(any(k.startswith("BAD") for k in self.keys("all")))

    def test_free_command_and_none_tokens(self):
        r = self.req("`python x.py --a b` (2), FIX3/U1")
        self.assertEqual([k for k, _, _ in r], ["U1", "X1", "FIX3-U1"])
        self.assertEqual(r[1][1], ["python x.py --a b"])
        self.assertEqual(self.keys("none"), ["U1"])

    def test_bad_token_key(self):
        r = self.req("NOPE FIX3/U9")
        keys = [k for k, _, _ in r]
        self.assertEqual(keys[0], "U1")
        self.assertEqual(len(keys), 3)
        for k, spans, _ in r[1:]:
            self.assertTrue(k.startswith("BAD-"))
            self.assertEqual(spans, [])

    def test_lint_key_when_testset(self):
        self.assertNotIn("LINT", self.keys(None))
        (self.task / "validation-testset.yaml").write_text("cases: []\n", encoding="utf-8")
        r = self.req(None)
        self.assertEqual(r[-1][0], "LINT")
        self.assertEqual(r[-1][1], ["python .laiath/scripts/validation_status.py lint .laiath/tasks/t1"])
        self.assertEqual(self.keys("none"), ["U1", "LINT"])
        # LINT accepts python3 and a trailing slash, no other key does
        cmd = ["python3 .laiath/scripts/validation_status.py lint .laiath/tasks/t1/"]
        self.assertTrue(ult_rows.ran(r[-1][1][0], cmd, "LINT"))
        self.assertFalse(ult_rows.ran(r[-1][1][0], cmd))

    def test_bad_token_source_names_the_cause(self):
        # BAD-n must say why the token did not resolve, not only repeat it
        r = self.req("U74 NOPE FIX3/U9")
        srcs = [src for k, _, src in r if k.startswith("BAD-")]
        self.assertEqual(len(srcs), 3)
        self.assertIn("U74: no row U74 in stage brief", srcs[0])
        self.assertIn("NOPE:", srcs[1])
        self.assertIn("FIX3/U9:", srcs[2])
        for s in srcs:
            self.assertGreater(len(s), len(s.split(":")[0]) + 5)

    def test_bare_row_token_names_the_stage_row(self):
        # `U<n>` is that row of the stage brief; U1 is not repeated; a row the brief lacks is BAD
        r = self.req("U1 U3")
        self.assertEqual([k for k, _, _ in r], ["U1", "U3"])
        self.assertEqual(r[1][1], ["python t3a.py && python t3b.py"])
        keys = self.keys("U9")
        self.assertEqual(keys[0], "U1")
        self.assertTrue(keys[1].startswith("BAD-"))

    def test_letter_suffixed_row_ids(self):
        # `U2c` is parsed and selected like `U2`; `U2` still works; `U` and `Uc` stay rejected
        stage = STAGE.replace("| U3 |", "| U2c | t | t | 1 | `python t2c.py` |\n| U3 |")
        (self.task / "wp" / "WP-BUILD-ULT.md").write_text(stage, encoding="utf-8")
        (self.task / "wp" / "FIX4.md").write_text(
            FIX3 + "| U2c | r | d | 1 | `python f2c.py` |\n", encoding="utf-8")
        self.assertEqual(list(ult_rows.parse_rows(stage)), ["U1", "U2", "U2c", "U3"])
        self.assertEqual(self.keys(None), ["U1", "U2", "U2c", "U3"])
        r = self.req("U2c")
        self.assertEqual([k for k, _, _ in r], ["U1", "U2c"])
        self.assertEqual(r[1][1], ["python t2c.py"])
        self.assertEqual(self.keys("U2"), ["U1", "U2"])
        self.assertEqual(self.keys("FIX4/U2c"), ["U1", "FIX4-U2c"])
        for tok in ("U", "Uc", "FIX4/Uc"):
            self.assertTrue(self.keys(tok)[1].startswith("BAD-"), tok)


class TestDefaultBrief(unittest.TestCase):
    """With no --brief the CLI finds the stage brief of a phased task ( ULT-<k>.md only)."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.task = Path(self._tmp.name) / "t1"
        (self.task / "wp").mkdir(parents=True)

    def run_main(self, *argv):
        import contextlib
        import io
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = ult_rows.main([str(self.task), *argv])
        return rc, out.getvalue(), err.getvalue()

    def test_one_numbered_stage_brief_is_the_default(self):
        (self.task / "wp" / "WP-BUILD-ULT-3.md").write_text(STAGE, encoding="utf-8")
        rc, out, err = self.run_main("--ult-rows", "U2")
        self.assertEqual((rc, err), (0, ""))
        self.assertIn("ULT-ROWS-REQUIRED n=2 keys=U1,U2", out)

    def test_several_stage_briefs_need_brief(self):
        for n in ("WP-BUILD-ULT-1.md", "WP-BUILD-ULT-2.md"):
            (self.task / "wp" / n).write_text(STAGE, encoding="utf-8")
        rc, out, err = self.run_main()
        self.assertEqual((rc, out), (2, ""))
        self.assertIn("wp/WP-BUILD-ULT-1.md, wp/WP-BUILD-ULT-2.md", err)
        self.assertIn("--brief", err)
        rc, out, _ = self.run_main("--brief", "wp/WP-BUILD-ULT-2.md")
        self.assertEqual(rc, 0)
        self.assertIn("keys=U1,U2,U3", out)

    def test_named_phase_brief_is_a_candidate(self):
        # one shared stage-brief grammar: any -<suffix> name is a stage brief (parity test: test_stage_brief_parity.py)
        (self.task / "wp" / "WP-BUILD-ULT-HM1.md").write_text(STAGE, encoding="utf-8")
        rc, out, err = self.run_main()
        self.assertEqual(rc, 0, err)
        self.assertIn("keys=U1,U2,U3", out)

    def test_unnumbered_stage_brief_wins(self):
        for n in ("WP-BUILD-ULT.md", "WP-BUILD-ULT-1.md"):
            (self.task / "wp" / n).write_text(STAGE, encoding="utf-8")
        self.assertEqual(self.run_main()[0], 0)


class TestMatcher(unittest.TestCase):
    CMD = "python -m pytest -v .laiath/scripts/tests/test_x.py"

    def test_ran_redirect_and_pipe_match(self):
        for c in (
            self.CMD,
            self.CMD + " > $L/x.log 2>&1",
            self.CMD + " 2>&1 | tail -5",
            "cd laiath && " + self.CMD + " 2>/dev/null",
            "PYTHONPATH=x " + self.CMD,
            "echo start; " + self.CMD + "\ntail -1 f",
        ):
            self.assertTrue(ult_rows.ran(self.CMD, [c]), c)

    def test_ran_ignores_heredoc_body(self):
        c = self.CMD
        for cmd in ("cat <<'EOF' > /dev/null\n%s\nEOF" % c, "cat <<EOF\n%s\nEOF" % c,
                    "cat <<-EOF\n\t%s\n\tEOF" % c):
            self.assertFalse(ult_rows.ran(c, [cmd]), cmd)
        self.assertTrue(ult_rows.ran(c, [c + " <<< x"]))

    def test_ran_rejects_echo_grep_k_co(self):
        for c in (
            "echo " + self.CMD,
            'grep "%s" wp/*.md' % self.CMD,
            self.CMD + " -k nothing",
            self.CMD + " --co",
            "echo 'unbalanced",
        ):
            self.assertFalse(ult_rows.ran(self.CMD, [c]), c)
        self.assertFalse(ult_rows.ran("", [self.CMD]))

    def test_simple_commands_shapes(self):
        self.assertEqual(ult_rows.simple_commands("a b && c | d; e || f &"),
                         [["a", "b"], ["c"], ["d"], ["e"], ["f"]])
        self.assertEqual(ult_rows.simple_commands("a >> o 2>&1 < i"), [["a"]])

    def test_punctuation_run_tokens_separate_commands(self):
        sc = ult_rows.simple_commands
        first = "x=$(date +%s); cargo test; echo $(( $(date +%s)-x ))"
        self.assertEqual(sc(first), [["date", "+%s"], ["cargo", "test"], ["echo", "$"], ["$"], ["date", "+%s"], ["-x"]])
        self.assertTrue(ult_rows.ran("cargo test", [first]))
        self.assertEqual(sc("a |& b"), [["a"], ["b"]])
        self.assertEqual(sc("(cd a; b) && c"), [["b"], ["c"]])
        self.assertEqual(sc("a;; b"), [["a"], ["b"]])
        self.assertEqual(sc("r=$(cargo test 2>&1); echo $r"), [["cargo", "test"], ["echo", "$r"]])
        self.assertEqual(sc("x=$(cargo test); y=2; echo $x"), [["cargo", "test"], ["echo", "$x"]])
        self.assertTrue(ult_rows.ran("cargo test", ["r=$(cargo test 2>&1); echo $r"]))

    def test_quoted_and_escaped_punctuation_runs_keep_their_split(self):
        sc = ult_rows.simple_commands
        self.assertEqual(sc("a >&2 b"), [["a", "b"]])
        self.assertEqual(sc('echo "a);b" x'), [["echo", "a);b", "x"]])
        self.assertEqual(sc('grep -c "()" f.py'), [["grep", "-c", "()", "f.py"]])
        self.assertEqual(sc('echo ");" x'), [["echo", ");", "x"]])
        self.assertEqual(sc("echo '();' x"), [["echo", "();", "x"]])
        self.assertEqual(sc('git log --format=";" -1'), [["git", "log", "--format=;", "-1"]])
        self.assertEqual(sc('grep -n "||" f.sh'), [["grep", "-n"], ["f.sh"]])
        self.assertEqual(sc(r"find . -exec ls {} \; -print"), [["find", ".", "-exec", "ls", "{}"], ["-print"]])
        self.assertEqual(sc('echo "$(a; b)" c'), [["echo", "$(a; b)", "c"]])
        self.assertEqual(sc("echo \"a\\);b\" x"), [["echo", "a\\);b", "x"]])
        self.assertFalse(ult_rows.ran("cargo test", ['echo "x); cargo test"']))

    def test_line_holding_a_private_use_character_keeps_the_base_split(self):
        sc = ult_rows.simple_commands
        pu = chr(0xE000)
        self.assertEqual(sc("echo " + pu + " x"), [["echo", pu, "x"]])
        line = "echo " + pu + ' ; grep -c "()" f.py'
        self.assertEqual(sc(line), [["echo", pu], ["grep", "-c", "()", "f.py"]])
        self.assertEqual(sc("echo " + pu + " ("), [["echo", pu]])
        self.assertTrue(ult_rows.ran('grep -c "()" f.py', [line]))

    def test_apostrophe_in_a_comment_does_not_hide_later_separators(self):
        sc = ult_rows.simple_commands
        self.assertEqual(sc("x # it's\nb; c"), [["x", "b"], ["c"]])
        self.assertEqual(sc("# it's\nfor j in 1 2; do echo $j; done"),
                         [["for", "j", "in", "1", "2"], ["do", "echo", "$j"], ["done"]])
        self.assertEqual(sc("echo a\n# it's\nb; c"), [["echo", "a"], ["b"], ["c"]])

    def test_mixed_redirect_and_punctuation_runs_stay_pinned(self):
        for c in ("a 2>&1; b", "(a) >f; b", "a &>f; b"):
            self.assertEqual(ult_rows.simple_commands(c), [["a"], ["b"]], c)

    def test_heredoc_body_with_punctuation_run_is_not_a_match(self):
        cmd = "cat <<'EOF'\nx=$(cargo test); y\nEOF"
        self.assertFalse(ult_rows.ran("cargo test", [cmd]))

    def test_simple_commands_agree_with_headless_gate(self):
        spec = importlib.util.spec_from_file_location(
            "g_headless", REPO / ".claude" / "hooks" / "headless-main-gate.py")
        g = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(g)
        for c in ("a |& b", "a;; b", "(a; b) && c", "echo $(( 1+2 )) x", "echo $(( $(date +%s)-x ))"):
            self.assertEqual(g._simple_commands(c), ult_rows.simple_commands(c), c)


class TestParse(unittest.TestCase):
    def test_parse_rows_matches_hook(self):
        spec = importlib.util.spec_from_file_location("g_hook", REPO / ".claude" / "hooks" / "implement-tests-gate.py")
        g = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(g)
        backtick_pipes = (
            "## ULT\n| U | req | design | est_min | command |\n|---|---|---|---|---|\n"
            "| U1 | r | d | 1 | `python w2.py | tail -1` |\n"
            "| U2 | `a | b` | d | 1 | `echo x | grep x` && `cat f | head -1` |\n"
            "| U3 | r \\| x | d | 1 | `echo a | b` |\n"
            "| U4 | r | d | 1 | `echo a \\| b` |\n"
        )
        letter_suffix = (
            "## ULT\n| U | req | design | est_min | command |\n|---|---|---|---|---|\n"
            "| U2 | r | d | 1 | `echo a` |\n"
            "| U2c | r | d | 1 | `echo c` |\n"
        )
        self.assertEqual(ult_rows.parse_rows(letter_suffix), {"U2": ["echo a"], "U2c": ["echo c"]})
        for text in (STAGE, FIX3, WP1, backtick_pipes, letter_suffix,"## ULT\n| U1 | x |\n| U2 |\n",
                     "## ULT\n\n## Next\n| U1 | a | `c` |\n"):
            self.assertEqual(ult_rows.parse_rows(text), g._ult_rows(text))
        self.assertEqual(
            ult_rows.parse_rows(backtick_pipes),
            {
                "U1": ["python w2.py | tail -1"],
                "U2": ["echo x | grep x", "cat f | head -1"],
                "U3": ["echo a | b"],
                "U4": ["echo a | b"],
            },
        )


if __name__ == "__main__":
    unittest.main()
