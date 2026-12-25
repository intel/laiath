#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""WP4b: pr_rv_scan.py mechanical RV candidates. Plain script:
`python .laiath/scripts/tests/_test_pr_rv_scan.py`. Pure in-process string work: no subprocess, no loops that
re-invoke anything."""
import re
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
REPO = SCRIPTS_DIR.parents[1]
sys.path.insert(0, str(SCRIPTS_DIR))
import pr_rv_scan as S  # noqa: E402

EB = "laiath/crates/laiath-engine-base/src/lib.rs"
EB_TEST = "laiath/crates/laiath-engine-base/tests/foo_test.rs"
REG = "docs/features/feature-registry.yaml"


def hunk(path, *added, ctx=()):
    out = [f"diff --git a/{path} b/{path}", f"--- a/{path}", f"+++ b/{path}", "@@ -1,%d +1,%d @@" % (len(ctx), len(added) + len(ctx))]
    out += [" " + c for c in ctx] + ["+" + a for a in added]
    return "\n".join(out) + "\n"


def _old_parse_diff(text, read_file=None, files=None):
    """Copy of the pre-FIX20 (post-FIX19) parse_diff: the negative control of the FIX19 and FIX20 rows."""
    allowed = set(files) if files is not None else None
    files = {}
    cur = None
    ln = 0
    section = None
    for raw in text.split("\n"):
        if raw.endswith("\r"):
            raw = raw[:-1]
        if raw.startswith("+++ "):
            p = raw[4:].strip()
            if p.startswith('"'):
                raise ValueError(f"quoted diff path: {raw}")
            cur = None if p == "/dev/null" else (p[2:] if p.startswith("b/") else p)
            if cur is not None and allowed is not None and cur not in allowed:
                raise ValueError(f"diff path not in the intake file list: {cur!r}")
            if cur is not None:
                files.setdefault(cur, {"added": [], "removed": []})
            continue
        if raw.startswith(("Binary files ", "GIT binary patch")):
            raise ValueError(f"binary diff for {cur}: {raw}")
        if raw.startswith("diff --git") and '"' in raw:
            raise ValueError(f"quoted diff path: {raw}")
        if raw.startswith("--- ") or raw.startswith("diff --git"):
            continue
        m = re.match(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@", raw)
        if m and cur:
            ln = int(m.group(1))
            section = None
            continue
        if cur is None:
            continue
        if raw.startswith("+"):
            files[cur]["added"].append((ln, raw[1:], section))
            ln += 1
        elif raw.startswith("-"):
            files[cur]["removed"].append(raw[1:])
        elif raw.startswith(" "):
            ln += 1
    return files


REG_HUNK = hunk(REG, "  - id: x")  # silences RV-16 where the row is not RV-16

# rv -> (diff text, intake, impact)
CASES = {
    "RV-2": (hunk(EB, "let head_dim = 256;"), None, None),
    "RV-3": (hunk(EB, 'let n = "qwen35moe";'), None, None),
    "RV-4": (hunk(EB, "const FOO_THRESH: f32 = 0.37;"), None, None),
    "RV-5": (hunk(EB, "if matches!(cfg.arch_tag(), ModelArch::Qwen35Dense) { go(); }"), None, None),
    "RV-8": (hunk(EB, "match layer_type {"), None, None),
    "RV-9": (hunk(EB, 'let t = "blk.0.attn_q.weight";'), None, None),
    "RV-10": (hunk(EB, "unsafe { ffi::launch(k) }"), None, None),
    "RV-11": (hunk(EB, 'let v = std::env::var("LAIATH_NEW_KNOB");') + REG_HUNK, None, None),
    "RV-12": (hunk(EB_TEST, "assert!(true);"), None, None),
    "RV-13": (hunk(EB, "let ok = 1;"), {"harness_touched": True, "grader_files": [".github/workflows/ci.yml"]}, None),
    "RV-14": (hunk(EB, "let x = foo().unwrap();"), None, None),
    "RV-16": (hunk("laiath/crates/laiath-engine-base/Cargo.toml", "newfeat = []", ctx=("[features]",)), None, None),
    "RV-6": (hunk(EB, "let ok = 1;"), None,
             {"items": [{"key": "Qwen35Moe:ar", "kind": "model-path", "sources": ["M4"], "evidence": [EB + ":1"]},
                        {"key": "Gemma4:ar", "kind": "model-path", "sources": ["M4"], "evidence": [EB + ":1"]}]}),
}


def rvs(hits):
    return sorted({h[1] for h in hits})


def test_rows():
    for rv, (diff, intake, impact) in CASES.items():
        got = rvs(S.scan(diff, intake, impact))
        assert got == [rv], f"{rv}: expected only {rv}, got {got}"
    assert set(CASES) | {"RV-1"} == set(S.ROWS), "every table row has a case"


def test_arch_strs_from_config():
    cfg = ('impl ModelArch {\n    pub fn from_arch_str(s: &str) -> Self {\n        match s {\n'
           '            "qwen35moe" => ModelArch::Qwen35Moe,\n            "newarch" => ModelArch::NewArch,\n'
           '            _ => ModelArch::Other,\n        }\n    }\n}\n')
    d = hunk(EB, 'let n = "newarch";')
    hits = S.scan(d, None, None, read_file=lambda rel: cfg if rel.endswith("model/config.rs") else None)
    assert rvs(hits) == ["RV-3"], f"newarch literal with config arm -> RV-3, got {rvs(hits)}"
    assert S.scan(d, None, None) == [], "no config.rs: today's four literals only (negative control)"


def test_negative_controls():
    # test-file hunks are ignored except RV-12
    assert S.scan(hunk(EB_TEST, "let head_dim = 256;", 'let n = "gemma4";', "x.unwrap();"), None, None) == []
    # RV-12 patterns do not fire in non-test code
    assert S.scan(hunk(EB, "assert!(true);"), None, None) == []
    # dispatch location may name an arch string
    assert S.scan(hunk("laiath/crates/laiath-engine-base/src/model/config.rs", '"gemma4" => ModelArch::Gemma4,'),
                  None, None) == []
    # RV-6 needs two arches
    one = {"items": [{"key": "Gemma4:ar", "kind": "model-path", "sources": ["M4"], "evidence": [EB + ":1"]}]}
    assert S.scan(hunk(EB, "let ok = 1;"), None, one) == []


def test_changed_default():
    diff = "\n".join([
        "diff --git a/laiath/crates/laiath-api/src/cli.rs b/laiath/crates/laiath-api/src/cli.rs",
        "--- a/laiath/crates/laiath-api/src/cli.rs",
        "+++ b/laiath/crates/laiath-api/src/cli.rs", "@@ -1,1 +1,1 @@",
        '-    #[arg(long, default_value = "false")]', '+    #[arg(long, default_value = "true")]']) + "\n"
    hits = S.scan(diff + REG_HUNK, None, None)
    assert [h[1] for h in hits] == ["RV-11"] and "[changed-default]" in hits[0][4], hits


def test_grammar_and_ids():
    hits = S.scan(CASES["RV-13"][0] + CASES["RV-2"][0], CASES["RV-13"][1], None)
    lines = S.render(hits)
    assert len(lines) == 2
    ids = []
    for line in lines:
        m = re.match(r"^(RV-CANDIDATE|RV-AUTO) (RVC-\d+) (RV-\d+) (\S+:\d+) \S", line)
        assert m, line
        ids.append(m.group(2))
    assert ids == ["RVC-1", "RVC-2"] and len(set(ids)) == 2
    assert lines[0].startswith("RV-CANDIDATE") or lines[0].startswith("RV-AUTO")


def test_crate_dag():
    def cargo(crate, line, ctx=("[dependencies]",)):
        return hunk(f"laiath/crates/laiath-{crate}/Cargo.toml", line, ctx=ctx)

    hits = S.scan(cargo("cache", 'laiath-engine-base = { path = "../laiath-engine-base" }'), None, None)
    assert [(h[0], h[1]) for h in hits] == [("RV-AUTO", "RV-1")], hits
    assert S.render(hits)[0].startswith("RV-AUTO RVC-1 RV-1 laiath/crates/laiath-cache/Cargo.toml:")
    # allowed edges and exempt crates are clean
    assert S.scan(cargo("runtime", 'laiath-cache = { path = "../laiath-cache" }'), None, None) == []
    assert S.scan(cargo("engine-base", 'laiath-kernels = { path = "../laiath-kernels" }'), None, None) == []
    assert S.scan(cargo("cache", 'laiath-test-meta = { path = "../laiath-test-meta" }'), None, None) == []
    # dev-dependencies are not checked
    assert S.scan(cargo("cache", 'laiath-engine-base = { path = "x" }', ctx=("[dev-dependencies]",)), None, None) == []
    # kernels -> cache is a violation (leaf)
    assert rvs(S.scan(cargo("kernels", 'laiath-cache = { path = "x" }'), None, None)) == ["RV-1"]


def test_tier_table_matches_doc():
    doc = (REPO / "docs/architecture/authoritative-architecture.md").read_text(encoding="utf-8")
    start = doc.index("### 2.0 Crate tier table")
    rows = []
    for line in doc[start:].splitlines()[1:]:
        if line.startswith("### "):
            break
        if line.startswith("|"):
            rows.append(line)
    names = set()
    for line in rows:
        names |= set(re.findall(r"`laiath-([a-z]+(?:-[a-z]+)*)`", line))
    names = {n for n in names if not n.startswith("test-")}
    assert names == set(S.TIERS), f"doc {sorted(names)} vs TIERS {sorted(S.TIERS)}"
    for crate, deps in S.TIERS.items():
        assert deps <= set(S.TIERS), (crate, deps - set(S.TIERS))


def test_fix16_quoted_path_fails_closed():
    import tempfile
    q = 'diff --git "a/laiath/crates/x/src/q\\"y.rs" "b/laiath/crates/x/src/q\\"y.rs"\n' \
        '--- "a/laiath/crates/x/src/q\\"y.rs"\n+++ "b/laiath/crates/x/src/q\\"y.rs"\n@@ -1,1 +1,2 @@\n+let n = "qwen35moe";\n'
    try:
        S.parse_diff(q)
        raise AssertionError("quoted +++ header must raise ValueError")
    except ValueError as e:
        assert "quoted diff path" in str(e), e
    task = Path(tempfile.mkdtemp(prefix="rvscan-f16-"))
    (task / "pr.diff").write_text(q, encoding="utf-8")
    (task / "rv-candidates.txt").write_text("stale\n", encoding="utf-8")
    assert S.main(["pr_rv_scan.py", str(task)]) == 2, "quoted path -> rc 2"
    assert not (task / "rv-candidates.txt").exists(), "stale rv-candidates.txt removed"
    # an unquoted non-ASCII path still yields its candidate keyed by the real path
    p = "laiath/crates/x/src/ü.rs"
    hits = S.scan(hunk(p, 'let n = "qwen35moe";'), None, None)
    assert hits and any(p in str(h) for h in hits), hits
    (task / "pr.diff").write_text(hunk(p, 'let n = "qwen35moe";'), encoding="utf-8")
    assert S.main(["pr_rv_scan.py", str(task)]) == 0
    assert p in (task / "rv-candidates.txt").read_text(encoding="utf-8")


def test_fix18_binary_diff_fails_closed():
    import tempfile
    p = "laiath/crates/x/src/q.rs"
    b = f"diff --git a/{p} b/{p}\nindex 1..2 100644\nBinary files a/{p} and b/{p} differ\n"
    g = f"diff --git a/{p} b/{p}\nindex 1..2 100644\nGIT binary patch\nliteral 3\nKcmZ\n\nliteral 0\n"
    for text in (b, g):
        try:
            S.parse_diff(text)
            raise AssertionError("binary diff must raise ValueError")
        except ValueError as e:
            assert "binary diff" in str(e), e
    task = Path(tempfile.mkdtemp(prefix="rvscan-f18-"))
    (task / "pr.diff").write_text(b, encoding="utf-8")
    (task / "rv-candidates.txt").write_text("stale\n", encoding="utf-8")
    assert S.main(["pr_rv_scan.py", str(task)]) == 2, "binary diff -> rc 2"
    assert not (task / "rv-candidates.txt").exists(), "stale rv-candidates.txt removed"
    # the --text form of the same file yields the RV candidate for the hardcoded qwen35 line
    text_form = hunk(p, 'let m = "qwen35moe";')
    hits = S.scan(text_form, None, None)
    assert any(p in str(h) for h in hits), hits


def test_fix19_separators_no_forged_header():
    """FIX19 U1/U2: FF/VT/FS/NEL/U+2028/bare CR inside one PR line never forge a diff header; a header path
    outside the intake file list fails closed. Bounded: 6 separators x 4 git calls, no re-invocation."""
    import json
    import shutil
    import subprocess
    import tempfile
    rel = "laiath/crates/laiath-engine-base/src/model/layers/q.rs"
    hid = 'pub fn hidden() { let m = "qwen35"; std::env::var("LAIATH_FOO").ok(); }'

    def git(cwd, *a):
        return subprocess.run(["git", *a], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()

    for sep in ("\x0c", "\x0b", "\x1c", "\x85", "\u2028", "\r"):
        r = Path(tempfile.mkdtemp(prefix="rvscan-f19-"))
        task = Path(tempfile.mkdtemp(prefix="rvscan-f19t-"))
        try:
            git(r, "init", "-q")
            git(r, "config", "user.email", "t@t")
            git(r, "config", "user.name", "t")
            f = r / rel
            f.parent.mkdir(parents=True)
            f.write_bytes(b"fn a() {}\n")
            git(r, "add", "-A")
            git(r, "commit", "-q", "-m", "base")
            mb = git(r, "rev-parse", "HEAD")
            f.write_bytes(f"fn a() {{}}\n// x{sep}+++ b/docs/x.md\n// y{sep}diff --git a/docs/y.md b/docs/y.md\n{hid}\n"
                          .encode("utf-8"))
            git(r, "add", "-A")
            git(r, "commit", "-q", "-m", "head")
            head = git(r, "rev-parse", "HEAD")
            # the intake argv, bytes written as cmd_intake writes them
            out = subprocess.run(["git", "-C", str(r), "-c", "core.quotePath=false",
                                  "-c", "attr.tree=4b825dc642cb6eb9a060e54bf8d69288fbee4904",
                                  "diff", "--text", "--no-ext-diff", "--no-textconv", f"{mb}..{head}"],
                                 capture_output=True, check=True).stdout
            (task / "pr.diff").write_bytes(out)
            (task / "pr-intake.json").write_text(json.dumps({"files": [rel]}), encoding="utf-8")
            assert S.main(["pr_rv_scan.py", str(task)]) == 0, f"{sep!r}: main rc"
            cand = (task / "rv-candidates.txt").read_text(encoding="utf-8")
            assert rel in cand and "docs/" not in cand and "qwen35" in cand, f"{sep!r}: {cand!r}"
            files = S.parse_diff(out.decode("utf-8", "replace"), None, [rel])
            assert list(files) == [rel] and any("qwen35" in t for _l, t, _s in files[rel]["added"]), f"{sep!r}"
            # NEGATIVE CONTROL: the pre-FIX19 splitlines decoding forges the header (this row fails otherwise)
            old = _old_parse_diff("\n".join(out.decode("utf-8", "replace").splitlines()))
            assert "docs/x.md" in old and not any("qwen35" in t for _l, t, _s in old.get(rel, {"added": []})["added"]), \
                f"{sep!r}: negative control did not forge a header (control void): {sorted(old)}"
            # U2: an extra header key fails closed
            try:
                S.parse_diff(out.decode("utf-8", "replace"), None, ["other.rs"])
                raise AssertionError("header outside the intake files must raise")
            except ValueError as e:
                assert "intake file list" in str(e), e
            (task / "pr-intake.json").write_text(json.dumps({"files": ["other.rs"]}), encoding="utf-8")
            (task / "rv-candidates.txt").write_text("stale\n", encoding="utf-8")
            assert S.main(["pr_rv_scan.py", str(task)]) == 2, f"{sep!r}: extra key -> rc 2"
            assert not (task / "rv-candidates.txt").exists(), "stale rv-candidates.txt removed"
        finally:
            shutil.rmtree(r, ignore_errors=True)
            shutil.rmtree(task, ignore_errors=True)


def _repo_diff(head_text, base_text="fn a() {}\n", rel="laiath/crates/laiath-engine-base/src/model/layers/q.rs"):
    """git diff --text (3 lines of context, as intake writes it) of a temp repo base -> head; (rel, text)."""
    import shutil
    import subprocess
    import tempfile
    r = Path(tempfile.mkdtemp(prefix="rvscan-f20-"))

    def git(*a):
        return subprocess.run(["git", *a], cwd=r, capture_output=True, text=True, check=True).stdout.strip()

    try:
        git("init", "-q")
        git("config", "user.email", "t@t")
        git("config", "user.name", "t")
        f = r / rel
        f.parent.mkdir(parents=True)
        f.write_bytes(base_text.encode("utf-8"))
        git("add", "-A")
        git("commit", "-q", "-m", "base")
        mb = git("rev-parse", "HEAD")
        f.write_bytes(head_text.encode("utf-8"))
        (r / "empty.txt").write_bytes(b"")
        git("add", "-A")
        git("commit", "-q", "-m", "head")
        out = subprocess.run(["git", "-C", str(r), "-c", "core.quotePath=false",
                              "-c", "attr.tree=4b825dc642cb6eb9a060e54bf8d69288fbee4904",
                              "diff", "--text", "--no-ext-diff", "--no-textconv", f"{mb}..{git('rev-parse', 'HEAD')}"],
                             capture_output=True, check=True).stdout
        return rel, out.decode("utf-8", "replace")
    finally:
        shutil.rmtree(r, ignore_errors=True)


def _raises(fn, *needles):
    try:
        fn()
    except ValueError as e:
        return all(n in str(e) for n in needles)
    return False


def test_fix20_hunk_counts_no_forged_header():
    """FIX20 U1: parse_diff counts hunk lines. Bounded: 4 temp repos x 8 git calls, no re-invocation."""
    hid = 'let m = "qwen35"; std::env::var("LAIATH_FOO").ok();'
    controls = {
        "CONTROL": "fn a() {}\n" + hid + "\n",
        "DEVNULL": "fn a() {}\n/*\n++ /dev/null\n*/\n" + hid + "\n",
        "TESTPATH": "fn a() {}\n/*\n++ b/laiath/crates/laiath-engine-base/tests/t.rs\n*/\n" + hid + "\n",
    }
    for name, head_text in controls.items():
        rel, text = _repo_diff(head_text)
        files = S.parse_diff(text, None, [rel, "empty.txt"])  # empty-file add (no ---/+++/@@): parses, no lines
        assert any("qwen35" in t for _l, t, _s in files[rel]["added"]), f"{name}: qwen35 line lost: {sorted(files)}"
        assert not files.get("empty.txt", {"added": []})["added"], name
        hits = S.scan(text, None, None)
        rvs_ = {h[1] for h in hits if rel in str(h)}
        assert {"RV-3", "RV-11", "RV-14", "RV-16"} <= rvs_, f"{name}: {sorted(rvs_)}"
        if name != "CONTROL":
            # NEGATIVE CONTROL: the pre-FIX20 parser loses the hardcoded line after the in-band header
            old = _old_parse_diff(text)
            assert not any("qwen35" in t for _l, t, _s in old.get(rel, {"added": []})["added"]), \
                f"{name}: control void (old parser kept the line)"
    # removed `-- a/x` content line and the no-newline base (`-old` / `\` / `+new` shape from git)
    rel, text = _repo_diff("fn a() {}\n", base_text="fn a() {}\n-- a/x\nfn tail() {}")
    files = S.parse_diff(text)
    assert "-- a/x" in files[rel]["removed"] and "fn tail() {}" in files[rel]["removed"], files[rel]
    P = "laiath/crates/x/src/q.rs"
    mode = f"diff --git a/{P} b/{P}\nold mode 100644\nnew mode 100755\n\n"
    assert S.parse_diff(mode) == {}, "mode-only change parses and yields nothing"
    ren = (f"diff --git a/old.rs b/{P}\nsimilarity index 90%\nrename from old.rs\nrename to {P}\n"
           f"--- a/old.rs\n+++ b/{P}\n@@ -1 +1 @@\n-x\n+y\n\n")
    assert S.parse_diff(ren)[P]["added"][0][1] == "y", "rename: --- checks the block a/ path, +++ the b/ path"
    delete = f"diff --git a/{P} b/{P}\ndeleted file mode 100644\n--- a/{P}\n+++ /dev/null\n@@ -1 +0,0 @@\n-x\n"
    assert S.parse_diff(delete) == {}, "deletion parses"
    nl = (f"diff --git a/{P} b/{P}\n--- a/{P}\n+++ b/{P}\n@@ -1 +1 @@\n-a\n\\ No newline at end of file\n+b\n"
          "\\ No newline at end of file\n")
    assert S.parse_diff(nl)[P]["added"][0][1] == "b", "-old / \\ / +new / \\ accepted"
    # fail closed: truncated hunk, extra line, +++ path differing from the block, --- path differing from a/
    short = f"diff --git a/{P} b/{P}\n--- a/{P}\n+++ b/{P}\n@@ -1,2 +1,2 @@\n a\n-b"
    assert _raises(lambda: S.parse_diff(short), "truncated hunk"), "hunk one line short"
    extra = f"diff --git a/{P} b/{P}\n--- a/{P}\n+++ b/{P}\n@@ -1 +1 @@\n-a\n+b\n+c\n"
    assert _raises(lambda: S.parse_diff(extra), "unexpected line outside a hunk"), "extra content line"
    other = f"diff --git a/{P} b/{P}\n--- a/{P}\n+++ b/docs/x.md\n@@ -1 +1 @@\n-a\n+b\n"
    assert _raises(lambda: S.parse_diff(other), "differs from the diff --git block"), "+++ path != block"
    nodel = f"diff --git a/{P} b/{P}\n--- a/other.rs\n+++ /dev/null\n@@ -1 +0,0 @@\n-a\n"
    assert _raises(lambda: S.parse_diff(nodel), "differs from the diff --git block"), "--- path != block a/ path"


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("SUITE pr_rv_scan OK")
