# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`platform_profile.py confirm` in a headless run (confirmed_by headless-auto), `--card` on check-fingerprint / confirm,
the S7 trigger after that confirm, and the S1 / S7 hint sentences. Replay fixtures, a fake linux box and a fake repo
only: no GPU, no remote host, no network. Every test sets or deletes LAIATH_HEADLESS_GOAL itself (child env for the CLI
legs, monkeypatch for in-process legs)."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import types
from pathlib import Path

HERE = Path(__file__).parent
SCRIPTS = (HERE / "..").resolve()
SCRIPT = SCRIPTS / "platform_profile.py"
FIX = HERE / "fixtures" / "platform_profile"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(HERE))
import exec_target as et  # noqa: E402
import platform_profile as pp  # noqa: E402
import stage_io  # noqa: E402
import _test_epic  # noqa: E402  (make_repo only)
import _test_platform_linux as tl  # noqa: E402
import _test_platform_profile as tpp  # noqa: E402  (LinuxRunner only)

ENV = "LAIATH_HEADLESS_GOAL"
LINUX_SPEC = ["--exec-target", "remote:x", "--os", "linux"]


def cli(*args, headless=False, env=None, script=SCRIPT):
    child = {k: v for k, v in os.environ.items() if k != ENV}
    if headless:
        child[ENV] = "1"
    child.update(env or {})
    return subprocess.run([sys.executable, str(script), *args], capture_output=True, text=True, timeout=60, env=child)


def measured(tmp_path, name="p"):
    pdir = tmp_path / name
    r = cli("measure", "--id", "t", "--input-dir", str(FIX), "--platforms-dir", str(pdir))
    assert r.returncode == 0, (r.returncode, r.stdout, r.stderr)
    return pdir, pdir / "t.json"


def rewrite(path, **kv):
    prof = json.loads(path.read_text(encoding="utf-8"))
    prof.update(kv)
    path.write_text(json.dumps(prof, indent=2), encoding="utf-8")
    return prof


def alt_dir(tmp_path):
    sm = json.loads((FIX / "smbios.json").read_text(encoding="utf-8"))
    sm2 = copy.deepcopy(sm)
    sm2["memory"][0]["Speed"] = 6400
    d = tmp_path / "alt"
    d.mkdir()
    (d / "smbios.json").write_text(json.dumps(sm2), encoding="utf-8")
    return d


def confirm_args(pdir, input_dir=FIX):
    return ["confirm", "t", "--input-dir", str(input_dir), "--platforms-dir", str(pdir)]


def test_headless_confirm_records_headless_auto(tmp_path):
    pdir, p = measured(tmp_path)
    r = cli(*confirm_args(pdir), headless=True)
    assert r.returncode == 0 and "CONFIRMED id=t by=headless-auto " in r.stdout, (r.returncode, r.stdout, r.stderr)
    prof = json.loads(p.read_text(encoding="utf-8"))
    assert prof["confirmed_by"] == "headless-auto" and prof["confirmed_at"], prof
    # the Revision 1 option is gone: argparse rejects it and nothing is written
    pdir2, p2 = measured(tmp_path, "p2")
    before = p2.read_bytes()
    r = cli(*confirm_args(pdir2), "--headless-auto", headless=True)
    assert r.returncode == 2, (r.returncode, r.stdout, r.stderr)
    assert p2.read_bytes() == before


def test_interactive_confirm_unchanged(tmp_path):
    hpdir, hp = measured(tmp_path, "ph")
    r = cli(*confirm_args(hpdir), headless=True)
    assert r.returncode == 0, (r.returncode, r.stdout, r.stderr)
    headless_keys = set(json.loads(hp.read_text(encoding="utf-8")))
    pdir, p = measured(tmp_path)
    r = cli(*confirm_args(pdir), headless=False, env={"USERNAME": "alice", "USER": "alice"})
    assert r.returncode == 0 and "CONFIRMED id=t by=alice " in r.stdout, (r.returncode, r.stdout, r.stderr)
    prof = json.loads(p.read_text(encoding="utf-8"))
    assert prof["confirmed_by"] == "alice" and prof["confirmed_at"], prof
    assert set(prof) == headless_keys, (set(prof) ^ headless_keys)


def test_headless_confirm_refuses_untrusted_and_mismatch(tmp_path):
    pdir, p = measured(tmp_path)
    alt = alt_dir(tmp_path)
    rewrite(p, trusted=False)
    before = p.read_bytes()
    r = cli(*confirm_args(pdir), headless=True)
    assert r.returncode == 1 and "profile is not trusted" in r.stderr, (r.returncode, r.stderr)
    assert p.read_bytes() == before
    rewrite(p, trusted=True)
    before = p.read_bytes()
    r = cli(*confirm_args(pdir, alt), headless=True)
    assert r.returncode == 1 and "fingerprint check exit 1" in r.stderr, (r.returncode, r.stderr)
    assert p.read_bytes() == before


def _linux_profile(pdir, runner, card=None):
    pdir.mkdir(parents=True, exist_ok=True)
    a = types.SimpleNamespace(input_dir=None, device=0, id="t", card=card)
    tgt = et.make_target({"kind": "remote", "ref": "x", "os": "linux"}, runner)
    fp = pp.fingerprint(*pp.query_device(a, tgt, "linux"))
    prof = {"fingerprint": fp, "fingerprint_sha": pp.fingerprint_sha(fp), "trusted": True,
            "confirmed_by": None, "confirmed_at": None}
    p = pdir / "t.json"
    p.write_text(json.dumps(prof, indent=2), encoding="utf-8")
    return p


class TwoCardRunner(tpp.LinuxRunner):
    def __init__(self):
        super().__init__()
        self.fake = tl.FakeLinux(cards=(1, 2), dmi=tl.DMI)


def test_card_option(tmp_path, monkeypatch, capsys):
    # replay: --card is accepted by check-fingerprint
    pdir, _ = measured(tmp_path)
    r = cli("check-fingerprint", "t", "--card", "2", "--input-dir", str(FIX), "--platforms-dir", str(pdir))
    assert r.returncode == 0 and "FINGERPRINT_OK" in r.stdout, (r.returncode, r.stdout, r.stderr)
    # live legs over a two-card fake linux box, profile fingerprinted from card 2
    lpdir = tmp_path / "lp"
    lp = _linux_profile(lpdir, TwoCardRunner(), card=2)
    base = ["--platforms-dir", str(lpdir), *LINUX_SPEC]
    monkeypatch.setenv(ENV, "1")
    before = lp.read_bytes()
    assert pp.main(["confirm", "t", *base], runner=TwoCardRunner()) == 2
    assert "pass --card N" in capsys.readouterr().err
    assert lp.read_bytes() == before
    assert pp.main(["confirm", "t", "--card", "2", *base], runner=TwoCardRunner()) == 0
    assert "CONFIRMED" in capsys.readouterr().out
    assert json.loads(lp.read_text(encoding="utf-8"))["confirmed_by"] == "headless-auto"
    assert pp.main(["check-fingerprint", "t", *base], runner=TwoCardRunner()) == 2
    assert "pass --card N" in capsys.readouterr().err


def test_s7_after_headless_confirm(tmp_path):
    root = _test_epic.make_repo(tmp_path)
    task = root / ".laiath" / "tasks" / "t"
    task.mkdir(parents=True)
    (task / "task.json").write_text(json.dumps({"id": "t", "title": "t"}), encoding="utf-8")
    (task / "platforms-input.json").write_text(
        json.dumps([{"id": "lx", "os": "linux", "exec_target": "local"}]), encoding="utf-8")
    fake_pp = root / ".laiath" / "scripts" / "platform_profile.py"
    pdir = root / ".laiath" / "platforms"

    def s7(headless):
        env = {k: v for k, v in os.environ.items() if k != ENV}
        if headless:
            env[ENV] = "1"
        r = subprocess.run([sys.executable, str(root / ".laiath" / "scripts" / "stage_io.py"), "check", "S7",
                            str(task), "--kind", "consumes"],
                           capture_output=True, text=True, timeout=120, env=env)
        return [ln for ln in r.stdout.splitlines() if "profile-trusted" in ln]

    r = cli("measure", "--id", "lx", "--input-dir", str(FIX), "--platforms-dir", str(pdir), script=fake_pp)
    assert r.returncode == 0, (r.returncode, r.stdout, r.stderr)
    before = s7(True)
    assert len(before) == 1 and "is not trusted and confirmed" in before[0], before
    r = cli("confirm", "lx", "--input-dir", str(FIX), "--platforms-dir", str(pdir), headless=True, script=fake_pp)
    assert r.returncode == 0, (r.returncode, r.stdout, r.stderr)
    for headless in (True, False):
        got = s7(headless)
        assert got == ["STAGE-IO S7 consumes profile-trusted ok"], (headless, got)


def test_stage_hints_headless_sentences():
    table = json.loads(stage_io.TABLE.read_text(encoding="utf-8"))
    rows = {r["stage"]: r for r in table["stages"]}
    hint = rows["S1"]["hint"]
    for needle in ("LAIATH_HEADLESS_GOAL=1", "platform_profile.py confirm <id>", "--exec-target", "--os", "--device",
                   "--card", "PATH route", "profile-trusted missing", "confirmed_by headless-auto", "final report",
                   "`user-confirm platform-confirm`"):
        assert needle in hint, needle
    assert "--headless-auto" not in hint
    # the user-only wording lies only inside the interactive-run sentence
    start_tag, spans, pos = "in an interactive run", [], 0
    while True:
        s = hint.find(start_tag, pos)
        if s < 0:
            break
        e = hint.find(";", s)
        e = len(hint) if e < 0 else e
        spans.append((s, e))
        pos = e
    assert spans
    for phrase in ("never main", "USER's step"):
        idx = [i for i in range(len(hint)) if hint.startswith(phrase, i)]
        assert idx and all(any(s <= i < e for s, e in spans) for i in idx), phrase
    # RT-33: the S7 row's rendered hint (what `next` prints at the trigger) carries the remedy
    s7 = stage_io.render_hint(rows["S7"])
    for needle in ("profile-trusted missing", "LAIATH_HEADLESS_GOAL=1", "platform_profile.py confirm <id>",
                   "confirmed_by headless-auto", "`user-confirm platform-confirm`", "FINGERPRINT_OK"):
        assert needle in s7, needle
    assert "--headless-auto" not in s7
