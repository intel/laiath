# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""scan_refs.py and oss_catalog.py: loader, matcher, modes, exit codes, rollout, skipped report, add,
embargo-deps. Every test builds a synthetic catalog in a temporary directory; the real catalogs are
checked by embargo/tools/open_source_export/tests/test_catalog_fixtures.py."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import oss_catalog  # noqa: E402
import scan_refs  # noqa: E402

# the internal-repository word is built from two halves so this file never contains it
WORD = "inner" + "source"
HOST = "lab-gw.corp.test"


@pytest.fixture(autouse=True)
def _no_rollout_env(monkeypatch):
    monkeypatch.delenv("LAIATH_OSS_SCAN_ROLLOUT", raising=False)


def entry(eid, cls, kind, pattern, pos, neg, **kw):
    e = {"id": eid, "class": cls, "kind": kind, "pattern": pattern, "owner": "t", "added": "2026-01-01",
         "fixtures": {"positive": pos, "negative": neg}}
    e.update(kw)
    return e


ACT = {"precommit": "block", "prepush": "block", "export": "block"}
HOST_E = entry("host-lab-gw", "host", "literal", HOST, [f"ssh {HOST}"], [f"pre-{HOST}", f"{HOST}x"], action=ACT)
NET_E = entry("net-lab", "ip-net", "cidr", "10.77.0.0/16", ["gw 10.77.1.2"], ["110.77.1.2", "10.77.1"],
              action={"precommit": "block", "prepush": "block", "export": "redact"}, replacement="<ip>")
USER_E = entry("user-qux", "user", "literal", "qux", ["login qux@box"], ["qux-ci", "quxes", "a-qux"], action=ACT)
FLAVOUR_E = entry("flavour-word", "codename", "regex", "inner[s]ource", [f"flavour: {WORD}"], ["flavour: public"],
                  ignorecase=True, action={"precommit": "warn", "prepush": "block", "export": "block"},
                  allow=[{"path": "embargo/**", "reason": "internal tree"}])
REDACT_E = entry("host-short", "host", "literal", "gw", ["use gw now"], ["gwx"],
                 action={"precommit": "warn", "prepush": "warn", "export": "redact"}, replacement="<short>")
REDACT_L = entry("host-long", "host", "literal", "gw.corp.test", ["use gw.corp.test now"], ["gw.corp.testx"],
                 action={"precommit": "warn", "prepush": "warn", "export": "redact"}, replacement="<long>")
SECRET_E = entry("secret-token", "secret-shape", "regex", r"\bgh[posur]_[A-Za-z0-9]{20,}",
                 ["tok " + "gh" + "p_" + "a1" * 12], ["ghp_short"], action=ACT)


def write_yaml(path: Path, entries):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# header comment\n" + yaml.safe_dump({"schema": oss_catalog.SCHEMA, "entries": entries},
                                                          sort_keys=False), encoding="utf-8")


def make_root(tmp_path, public, overlay=None):
    write_yaml(tmp_path / oss_catalog.PUBLIC_REL, public)
    if overlay is not None:
        write_yaml(tmp_path / oss_catalog.OVERLAY_PATH, overlay)
    return tmp_path


def run(capsys, *argv):
    code = scan_refs.main([str(a) for a in argv])
    out = capsys.readouterr()
    return code, out.out, out.err


def tree_with(tmp_path, files: dict, name="t"):
    d = tmp_path / name
    for rel, text in files.items():
        p = d / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return d


# ---------------------------------------------------------------- matcher
def test_word_boundary_literal_and_host(tmp_path):
    cat = oss_catalog.load(make_root(tmp_path, [HOST_E, USER_E]), quiet=True)
    hits = lambda t: [f.id for f in cat.scan_text(t, "a.md", "export")]  # noqa: E731
    assert hits("login qux@box") == ["user-qux"]
    assert hits("qux-ci quxes a-qux x.qux") == []  # inside a longer token
    assert hits(f"ssh {HOST}:22") == ["host-lab-gw"]
    assert hits(f"pre-{HOST} {HOST}x") == []
    assert hits(f"https://www.{HOST}/x") == ["host-lab-gw"]  # a sub-domain of a host still hits


def test_cidr_four_part_and_version_negatives(tmp_path):
    cat = oss_catalog.load(make_root(tmp_path, [NET_E]), quiet=True)
    n = lambda t: len(cat.scan_text(t, "a.md", "export"))  # noqa: E731
    assert n("gw 10.77.1.2:80") == 1
    assert n("110.77.1.2.3") == 0  # five parts / preceded by a digit: not an address
    assert n("10.77.1.2.3") == 0
    assert n("10.77.1") == 0
    assert n("v10.77.999.1") == 0  # not an IPv4 address
    assert n("a 10.77.0.1 b 10.77.255.254") == 2


def test_redact_longest_wins_case_insensitive_and_ip(tmp_path):
    cat = oss_catalog.load(make_root(tmp_path, [REDACT_E, REDACT_L, NET_E]), quiet=True)
    out = cat.redact("GW.CORP.TEST and gw and 10.77.3.4 and 10.77.9.9", "x.md")
    assert out == "<long> and <short> and <ip> and <ip>"
    assert cat.redact("nothing", "x.md") == "nothing"


def test_secret_match_text_is_never_returned(tmp_path):
    cat = oss_catalog.load(make_root(tmp_path, [SECRET_E]), quiet=True)
    f = cat.scan_text("tok " + "gh" + "p_" + "b2" * 14, "a.py", "export")
    assert [x.id for x in f] == ["secret-token"] and f[0].matched == ""


def test_overlay_entries_skip_embargo_dir_and_catalogs_are_exempt(tmp_path):
    root = make_root(tmp_path, [FLAVOUR_E], overlay=[HOST_E])
    cat = oss_catalog.load(root, quiet=True)
    assert cat.overlay_loaded
    assert cat.scan_text(f"ssh {HOST}", "embargo/docs/a.md", "export") == []
    assert len(cat.scan_text(f"ssh {HOST}", "docs/a.md", "export")) == 1
    assert cat.scan_text(f"ssh {HOST}", oss_catalog.OVERLAY_PATH, "export") == []
    assert cat.scan_text(f"flavour: {WORD}", oss_catalog.PUBLIC_REL, "export") == []


# ---------------------------------------------------------------- loader errors (exit 2)
def test_malformed_catalog_exits_2(tmp_path, capsys):
    root = make_root(tmp_path, [HOST_E])
    (root / oss_catalog.PUBLIC_REL).write_text("schema: wrong/v0\nentries: []\n", encoding="utf-8")
    d = tree_with(tmp_path, {"a.md": "x\n"})
    code, _out, err = run(capsys, "--tree", d, "--root", root)
    assert code == 2 and "schema must be" in err


def test_missing_public_catalog_and_bad_fixture_and_duplicate_exit_2(tmp_path, capsys):
    d = tree_with(tmp_path, {"a.md": "x\n"})
    assert run(capsys, "--tree", d, "--root", tmp_path / "nowhere")[0] == 2
    bad = dict(HOST_E, fixtures={"positive": ["nothing here"], "negative": ["x"]})
    root = make_root(tmp_path / "r1", [bad])
    code, _o, err = run(capsys, "--tree", d, "--root", root)
    assert code == 2 and "does not match" in err
    root2 = make_root(tmp_path / "r2", [HOST_E, HOST_E])
    assert run(capsys, "--tree", d, "--root", root2)[0] == 2
    noneg = dict(HOST_E, fixtures={"positive": ["ssh " + HOST], "negative": []})
    assert run(capsys, "--tree", d, "--root", make_root(tmp_path / "r3", [noneg]))[0] == 2


def test_unknown_key_in_entry_exits_2(tmp_path, capsys):
    root = make_root(tmp_path, [dict(HOST_E, colour="red")])
    assert run(capsys, "--tree", tree_with(tmp_path, {"a.md": "x"}), "--root", root)[0] == 2


# ---------------------------------------------------------------- tree mode, rollout, skipped
def test_tree_reports_only_the_real_address(tmp_path, capsys):
    root = make_root(tmp_path, [NET_E])
    d = tree_with(tmp_path, {"a.md": "bad 110.77.1.2.3\n", "b.md": "gw 10.77.1.2\n"})
    code, out, _ = run(capsys, "--tree", d, "--root", root)
    assert code == 1
    assert "ref: b.md:1: net-lab [ip-net] redact" in out and "a.md" not in out.split("scan_refs:")[0]


def test_rollout_warn_vs_block_and_env_default(tmp_path, capsys, monkeypatch):
    root = make_root(tmp_path, [HOST_E])
    d = tree_with(tmp_path, {"a.md": f"ssh {HOST}\n"})
    monkeypatch.delenv("LAIATH_OSS_SCAN_ROLLOUT", raising=False)
    assert run(capsys, "--tree", d, "--root", root)[0] == 1  # export default: block
    assert run(capsys, "--tree", d, "--root", root, "--rollout", "warn")[0] == 0
    monkeypatch.setenv("LAIATH_OSS_SCAN_ROLLOUT", "warn")
    assert run(capsys, "--tree", d, "--root", root)[0] == 0
    monkeypatch.setenv("LAIATH_OSS_SCAN_ROLLOUT", "bogus")
    assert run(capsys, "--tree", d, "--root", root)[0] == 2


def test_skipped_file_report_and_export_gate(tmp_path, capsys):
    root = make_root(tmp_path, [HOST_E])
    d = tree_with(tmp_path, {"ok.md": "clean\n"})
    (d / "img.png").write_bytes(b"\x89PNG\0\0data")
    (d / "latin.md").write_bytes(b"caf\xe9 text\n")
    os.symlink(d / "ok.md", d / "link.md")
    code, out, _ = run(capsys, "--tree", d, "--root", root)
    assert code == 0 and "skipped: 3 file(s)" in out
    for needle in ("img.png (binary)", "latin.md (non-utf8)", "link.md (symlink)"):
        assert needle in out
    code, out, _ = run(capsys, "--export-tree", d, "--root", root)  # text-extension files were skipped
    assert code == 1 and "skipped-text-file" in out
    code, out, _ = run(capsys, "--export-tree", d, "--root", root, "--format", "json")
    j = json.loads(out)
    assert code == 1 and {s["reason"] for s in j["skipped"]} == {"binary", "non-utf8", "symlink"}
    assert sorted(j["skipped_text_files"]) == ["latin.md", "link.md"]


def test_skip_allow_pins_a_skipped_text_file_by_hash(tmp_path, capsys):
    import hashlib
    root = make_root(tmp_path, [HOST_E])
    d = tree_with(tmp_path, {"ok.md": "clean\n"})
    blob = b"caf\xe9 text\n"
    (d / "latin.md").write_bytes(blob)
    pub = tmp_path / oss_catalog.PUBLIC_REL
    doc = yaml.safe_load(pub.read_text(encoding="utf-8"))
    doc["scan_skip_allow"] = [{"path": "latin.md", "sha256": hashlib.sha256(blob).hexdigest(), "reason": "legacy code page"}]
    pub.write_text(yaml.safe_dump(doc), encoding="utf-8")
    code, out, _ = run(capsys, "--export-tree", d, "--root", root)
    assert code == 0 and "skipped-text-file" not in out and "latin.md (non-utf8)" in out  # still listed
    (d / "latin.md").write_bytes(blob + b"x")  # a changed file re-enters the gate
    code, out, _ = run(capsys, "--export-tree", d, "--root", root)
    assert code == 1 and "skipped-text-file" in out
    doc["scan_skip_allow"] = [{"path": "latin.md", "sha256": "zz", "reason": "r"}]
    pub.write_text(yaml.safe_dump(doc), encoding="utf-8")
    assert run(capsys, "--export-tree", d, "--root", root)[0] == 2  # malformed row fails closed


def test_json_findings_and_text_format(tmp_path, capsys):
    root = make_root(tmp_path, [HOST_E])
    d = tree_with(tmp_path, {"a.md": f"x\nssh {HOST}\n"})
    code, out, _ = run(capsys, "--tree", d, "--root", root, "--format", "json")
    j = json.loads(out)
    assert code == 1 and j["findings"][0]["line"] == 2 and j["findings"][0]["blocking"] is True
    assert j["findings"][0]["class"] == "host"


def test_public_only_mode_notice_and_strict(tmp_path, capsys):
    root = make_root(tmp_path, [HOST_E])  # no embargo overlay
    d = tree_with(tmp_path, {"a.md": "clean\n"})
    code, out, _ = run(capsys, "--tree", d, "--root", root)
    assert code == 0 and "catalog: public-only (no embargo overlay)" in out
    assert run(capsys, "--tree", d, "--root", root, "--strict")[0] == 3
    root2 = make_root(tmp_path / "o", [HOST_E], overlay=[USER_E])
    code, out, _ = run(capsys, "--tree", d, "--root", root2, "--strict")
    assert code == 0 and "public-only" not in out


# ---------------------------------------------------------------- flavour-word rule
def test_flavour_word_public_file_fails_and_embargo_copy_passes(tmp_path, capsys):
    root = make_root(tmp_path, [FLAVOUR_E])
    text = "flavour: " + WORD + "\n"
    d = tree_with(tmp_path, {"docs/a.md": text, "embargo/notes.md": text})
    code, out, _ = run(capsys, "--export-tree", d, "--root", root)
    assert code == 1 and "ref: docs/a.md:1: flavour-word" in out and "embargo/notes.md" not in out
    only = tree_with(tmp_path, {"embargo/notes.md": text, "docs/ok.md": "flavour: public\n"}, name="u")
    assert run(capsys, "--export-tree", only, "--root", root)[0] == 0


# ---------------------------------------------------------------- git modes
def git(repo: Path, *args):
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
                   check=True, capture_output=True)


def make_repo(tmp_path):
    repo = tmp_path / "repo"
    make_root(repo, [HOST_E])
    (repo / "old.txt").write_text(f"debt {HOST}\n", encoding="utf-8")
    git(repo, "init", "-q", "-b", "main")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "base")
    return repo


def test_staged_judges_added_lines_only(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("LAIATH_OSS_SCAN_ROLLOUT", raising=False)
    repo = make_repo(tmp_path)
    (repo / "old.txt").write_text(f"debt {HOST}\nclean line\n", encoding="utf-8")
    (repo / "new.txt").write_text(f"ok\nuse {HOST} here\n", encoding="utf-8")
    git(repo, "add", "-A")
    code, out, _ = run(capsys, "--staged", "--root", repo)
    assert code == 0  # precommit default rollout is warn
    assert "ref: new.txt:2: host-lab-gw [host] block" in out and "old.txt" not in out.split("scan_refs:")[0]
    assert run(capsys, "--staged", "--root", repo, "--rollout", "block")[0] == 1


def test_diff_mode_and_missing_base(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("LAIATH_OSS_SCAN_ROLLOUT", raising=False)
    repo = make_repo(tmp_path)
    git(repo, "checkout", "-q", "-b", "feat")
    (repo / "new.txt").write_text(f"ok\nuse {HOST} here\n", encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "feat")
    code, out, _ = run(capsys, "--diff", "main", "--root", repo)
    assert code == 1 and "new.txt:2" in out and "old.txt" not in out.split("scan_refs:")[0]
    code, _o, err = run(capsys, "--diff", "no-such-ref", "--root", repo)
    assert code == 2 and "not found" in err


def test_staged_binary_is_reported_as_skipped(tmp_path, capsys):
    repo = make_repo(tmp_path)
    (repo / "blob.bin").write_bytes(b"\0\1\2binary")
    git(repo, "add", "-A")
    code, out, _ = run(capsys, "--staged", "--root", repo)
    assert code == 0 and "blob.bin (binary)" in out


# ---------------------------------------------------------------- add
def test_add_appends_validates_and_rejects(tmp_path, capsys):
    root = make_root(tmp_path, [HOST_E])
    cat_path = root / oss_catalog.PUBLIC_REL
    before = cat_path.read_text(encoding="utf-8")
    code, out, _ = run(capsys, "add", "--root", root, "--overlay", "public", "--id", "user-zed", "--class", "user",
                       "--kind", "literal", "--pattern", "zed", "--positive", "hi zed", "--negative", "zedx",
                       "--action-export", "block")
    assert code == 0 and "appended" in out
    after = cat_path.read_text(encoding="utf-8")
    assert after.startswith(before.rstrip("\n")) and after.startswith("# header comment")
    assert "user-zed" in [e.id for e in oss_catalog.load(root, quiet=True).entries]
    # the new entry works at once
    d = tree_with(tmp_path, {"a.md": "hi zed\n"})
    assert run(capsys, "--tree", d, "--root", root)[0] == 1
    # missing negative fixture, failing positive fixture and duplicate id are refused, file unchanged
    for extra in (["--positive", "p zed2"], ["--positive", "nothing", "--negative", "n"]):
        snap = cat_path.read_text(encoding="utf-8")
        argv = ["add", "--root", root, "--overlay", "public", "--id", "user-new", "--class", "user", "--kind",
                "literal", "--pattern", "zed2", *extra]
        assert run(capsys, *argv)[0] == 2
        assert cat_path.read_text(encoding="utf-8") == snap
    dup = ["add", "--root", root, "--overlay", "public", "--id", "user-zed", "--class", "user", "--kind", "literal",
           "--pattern", "zed3", "--positive", "zed3", "--negative", "zed3x"]
    assert run(capsys, *dup)[0] == 2


def test_add_defaults_to_internal_overlay_when_embargo_exists(tmp_path, capsys):
    root = make_root(tmp_path, [HOST_E], overlay=[USER_E])
    code, _o, _e = run(capsys, "add", "--root", root, "--id", "host-two", "--class", "host", "--kind", "literal",
                       "--pattern", "two.corp.test", "--positive", "ssh two.corp.test", "--negative", "two.corp.testx")
    assert code == 0
    assert "host-two" in (root / oss_catalog.OVERLAY_PATH).read_text(encoding="utf-8")
    assert "host-two" not in (root / oss_catalog.PUBLIC_REL).read_text(encoding="utf-8")


# ---------------------------------------------------------------- embargo-deps
def test_embargo_deps_one_fixture_per_class(tmp_path, capsys):
    guard = 'import os\nif os.path.isdir("embargo/skills"):\n    pass\n'
    d = tree_with(tmp_path, {
        "docs/a.md": "see embargo/README.md\nand <embargo>/docs/x.md (internal only)\n",
        ".gitignore": "embargo/\n",
        "sel.json": '{"exclude": ["embargo/**"]}\n',
        "tools/check_index.py": guard,
        "tools/runner.py": 'from pathlib import Path\nif Path("embargo/x").exists():\n    pass\n',
        "tools/note.py": "# see embargo/README.md\nx = 1\n",
        "embargo/inside.md": "embargo/ is dropped from the walk\n",
    })
    code, out, _ = run(capsys, "embargo-deps", "--root", d, "--format", "json")
    j = json.loads(out)
    assert code == 0  # nothing is hard
    by_path = {(i["path"], i["line"]): i["class"] for i in j["items"]}
    assert by_path[("docs/a.md", 1)] == "doc-pointer" and by_path[("docs/a.md", 2)] == "doc-pointer"
    assert by_path[(".gitignore", 1)] == "exclude-glob" and by_path[("sel.json", 1)] == "exclude-glob"
    assert by_path[("tools/check_index.py", 2)] == "index-pointer"
    assert by_path[("tools/runner.py", 2)] == "optional-runtime"
    assert by_path[("tools/note.py", 1)] == "doc-pointer"
    assert not any(p.startswith("embargo/") for p, _ in by_path)
    assert j["counts"]["hard"] == 0 and j["counts"]["doc-pointer"] == 3
    (d / "tools" / "hard.py").write_text('data = open("embargo/tools/x.txt").read()\n', encoding="utf-8")
    code, out, _ = run(capsys, "embargo-deps", "--root", d)
    assert code == 1 and "tools/hard.py:1: hard" in out and "hard=1" in out
    (d / "tools" / "hard.py").write_text('# see <embargo>/tools/x.txt (internal only)\nnote = "<embargo>/tools/x.txt"\n', encoding="utf-8")
    code, out, _ = run(capsys, "embargo-deps", "--root", d)  # marker form only: text convention, not a path
    assert code == 0 and "hard=0" in out


def test_embargo_deps_empty_tree(tmp_path, capsys):
    d = tree_with(tmp_path, {"a.py": "x = 1\n", "b.md": "text\n"})
    code, out, _ = run(capsys, "embargo-deps", "--root", d)
    assert code == 0 and "total=0" in out and "hard=0" in out
    assert run(capsys, "embargo-deps", "--root", tmp_path / "missing")[0] == 2


def test_usage_error_exits_2(capsys):
    assert run(capsys)[0] == 2
    assert run(capsys, "--tree", ".", "--staged")[0] == 2


# ---------------------------------------------------------------- git file list, size cap, enforce
def test_git_ls_files_walk_equals_os_walk_on_a_fixture_repo(tmp_path, monkeypatch):
    repo = tmp_path / "wk"
    make_root(repo, [HOST_E])
    (repo / "docs").mkdir(exist_ok=True)
    (repo / "docs" / "a.md").write_text("a\n", encoding="utf-8")
    (repo / "b.py").write_text("b = 1\n", encoding="utf-8")
    (repo / "img.bin").write_bytes(b"\0\1")
    os.symlink(repo / "b.py", repo / "ln.py")
    git(repo, "init", "-q", "-b", "main")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "base")
    (repo / "untracked.md").write_text("new\n", encoding="utf-8")  # untracked, not ignored: listed by both
    assert scan_refs._git_file_list(repo) is not None
    via_git = scan_refs.walk_tree(repo)
    monkeypatch.setattr(scan_refs, "_git_file_list", lambda root: None)
    via_walk = scan_refs.walk_tree(repo)
    assert sorted(via_git[0]) == sorted(via_walk[0]) and sorted(via_git[1]) == sorted(via_walk[1])  # same set, order differs by traversal
    assert "untracked.md" in dict(via_git[0]) and ("ln.py", "symlink") in via_git[1]


def test_size_cap_is_reported_not_silent(tmp_path, capsys, monkeypatch):
    root = make_root(tmp_path, [HOST_E])
    d = tree_with(tmp_path, {"big.md": f"ssh {HOST}\n" + "x" * 100, "small.md": "ok\n"})
    monkeypatch.setattr(scan_refs, "MAX_BYTES", 50)
    code, out, _ = run(capsys, "--tree", d, "--root", root)
    assert code == 0 and "big.md (too-large)" in out and "skipped=1" in out


def test_enforce_blocks_under_rollout_warn_and_plain_entries_still_warn(tmp_path, capsys):
    enforced = dict(FLAVOUR_E, action=ACT, enforce=True)
    root = make_root(tmp_path, [enforced, HOST_E])
    d = tree_with(tmp_path, {"a.md": f"flavour: {WORD}\n"})
    for surface in ("precommit", "prepush", "export"):
        assert run(capsys, "--tree", d, "--root", root, "--surface", surface, "--rollout", "warn")[0] == 1
    d2 = tree_with(tmp_path, {"a.md": f"ssh {HOST}\n"}, name="u")
    assert run(capsys, "--tree", d2, "--root", root, "--rollout", "warn")[0] == 0  # no enforce: warns
    assert run(capsys, "--tree", d2, "--root", root, "--rollout", "block")[0] == 1


def test_enforce_must_be_boolean_exits_2(tmp_path, capsys):
    root = make_root(tmp_path, [dict(FLAVOUR_E, enforce="yes")])
    d = tree_with(tmp_path, {"a.md": "x\n"})
    assert run(capsys, "--tree", d, "--root", root)[0] == 2
