# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Selftests of the fork-parity verdict, KL math and request flow (no GPU, no GGUF, no real server)."""
from __future__ import annotations

import contextlib
import io
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import me_fork_parity as fp  # noqa: E402

BOUND = 0.1
STOP_ID = 9000


def gen(ids, shift=0.0, flat_from=None):
    """Greedy ids + top-20 tables; from position flat_from on the table is replaced by a very different one."""
    tops = []
    for i, t in enumerate(ids):
        if flat_from is not None and i >= flat_from:
            tops.append({t + 500 + k: -0.5 - 0.1 * k for k in range(20)})
        else:
            tops.append({t: -0.1 + shift, **{t + k: -2.0 - 0.3 * k for k in range(1, 20)}})
    return {"ids": list(ids), "tops": tops}


def rows_of(pairs, bound=BOUND, fork_n=5, lai_n=5):
    return [fp.prompt_row(f"p{i}", f, l, fork_n, lai_n, bound) for i, (f, l) in enumerate(pairs)]


def same_pairs(n=8):
    ids = list(range(32))
    return [(gen(ids), gen(ids)) for _ in range(n)]


def forced_rows(pairs=None, bound=BOUND, excluded=(), counted=()):
    pairs = pairs if pairs is not None else same_pairs()
    return [fp.forced_row(f"p{i}", f, l, bound, set(excluded), set(counted)) for i, (f, l) in enumerate(pairs)]


def verdict(nat=None, forced=None, equal=2, overlap=True):
    return fp.decide(nat if nat is not None else rows_of(same_pairs()),
                     forced if forced is not None else forced_rows(), equal, overlap)


def stop_pair(margin, one_sided="fork"):
    """A prompt where exactly one side stops at position 3 (the shared row 3 is identical, so its KL is 0): the fork
    stops (EOG entry STOP_ID kept) and LAIATH runs on, or the reverse; margin = best stop minus best non-stop logprob."""
    ids = list(range(32))
    row = {STOP_ID: -1.0, 3: -1.0 - margin, **{100 + k: -5.0 - k for k in range(17)}}
    run_on = gen(ids)
    run_on["tops"][3] = row
    if one_sided == "fork":
        return {"ids": ids[:3] + [STOP_ID], "tops": run_on["tops"][:4], "stop": 3}, run_on
    return run_on, {"ids": ids[:3], "tops": run_on["tops"][:3], "stop": 3}


def stop_rows(n_one_sided, margin=0.5):
    pairs = same_pairs(8 - n_one_sided) + [stop_pair(margin)] * n_one_sided
    return [fp.prompt_row(f"p{i}", f, l, 5, 5, BOUND, stops=(STOP_ID,)) for i, (f, l) in enumerate(pairs)]


def run(*argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = fp.main(list(argv))
    return code, buf.getvalue()


def test_identical_tables_kl_zero_pass():
    rows = rows_of(same_pairs())
    assert all(r["kl"] == 0.0 and r["d"] is None and r["rows"] == 32 and r["kl_ok"] and r["stop_ok"] for r in rows)
    assert verdict(rows) == ("PASS", [])


def test_divergence_at_5_pass():
    ids = list(range(32))
    other = ids[:5] + [900] + ids[6:]
    f = gen(ids)
    # LAIATH tables equal the fork's up to and including position 5, very different after it
    l = {"ids": other, "tops": f["tops"][:6] + gen(other, flat_from=6)["tops"][6:]}
    r = rows_of([(f, l)])[0]
    assert r["d"] == 5 and r["rows"] == 6 and r["kl"] == 0.0
    # scored over a position after the divergence the same prompt would be far above the bound
    assert fp.kl_position(f["tops"][10], l["tops"][10]) > 1.0
    rows = rows_of(same_pairs(6) + [(f, l)] * 2)
    assert verdict(rows) == ("PASS", [])


def test_one_prompt_kl_above_bound_fail():
    ids = list(range(32))
    pairs = same_pairs(7) + [(gen(ids), gen(ids, flat_from=0))]
    rows = rows_of(pairs)
    assert rows[-1]["kl"] > BOUND and not rows[-1]["kl_ok"]
    v, reasons = verdict(rows)
    assert v == "FAIL" and "natural_kl" in reasons


def test_natural_one_sided_stop_counts_mismatch():
    v2, r2 = verdict(stop_rows(2))
    assert v2 == "FAIL" and any(x.startswith("stop_mismatch=2/8") for x in r2) and "stop_clear" not in r2
    rows1 = stop_rows(1)
    assert sum(1 for r in rows1 if not r["stop_ok"]) == 1
    assert verdict(rows1) == ("PASS", [])
    # LAIATH stops, the fork runs on: also one-sided
    f, l = stop_pair(0.5, one_sided="laiath")
    r = fp.prompt_row("p", f, l, 5, 5, BOUND, stops=(STOP_ID,))
    assert not r["stop_ok"] and r["d"] == 3 and r["laiath_stop"] == 3


def test_natural_empty_laiath_at_pos0_with_fork_eos_is_stop_ok():
    row = {STOP_ID: -0.1, 5: -2.0}
    fork = {"ids": [STOP_ID], "tops": [row], "stop": 0}
    lai = {"ids": [], "tops": [], "stop": 0}
    r = fp.prompt_row("p0", fork, lai, 5, 5, BOUND, stops=(STOP_ID,))
    assert r["stop_ok"] and r["d"] is None and r["rows"] == 0 and r["kl"] is None and r["kl_ok"] and not r["skipped"]


def test_natural_clear_stop_flip_fail():
    v, reasons = verdict(stop_rows(1, margin=2.0))
    assert v == "FAIL" and "stop_clear" in reasons and not any(x.startswith("stop_mismatch") for x in reasons)
    r = stop_rows(1, margin=2.0)[7]
    assert abs(r["fork_margin"] - 2.0) < 1e-9 and r["stop_clear"]
    assert verdict(stop_rows(1, margin=0.5)) == ("PASS", [])


def test_forced_len_31_fail():
    ids = list(range(32))
    pairs = same_pairs(7) + [(gen(ids), gen(ids[:31]))]
    v, reasons = verdict(forced=forced_rows(pairs))
    assert v == "FAIL" and "forced_len" in reasons


def test_forced_kl_excludes_stop_ids():
    eos = 248046
    fork = {"ids": [1], "tops": [{1: -1.0, 2: -2.0, eos: -0.5}]}
    lai = {"ids": [1], "tops": [{1: -1.0, 2: -2.0, eos: -9.0}]}
    assert fp.kl_position_excl(fork["tops"][0], lai["tops"][0], {eos}) == 0.0
    assert fp.kl_position(fork["tops"][0], lai["tops"][0]) > BOUND


def test_forced_single_row_spike_fail():
    ids = list(range(32))
    spiked = gen(ids)
    spiked["tops"][10] = {ids[10] + 500 + k: -0.5 - 0.1 * k for k in range(20)}
    pairs = same_pairs(7) + [(gen(ids), spiked)]
    rows = forced_rows(pairs)
    assert rows[-1]["rows"] == 32 and rows[-1]["kl_pos_max"] > 1.0 and not rows[-1]["kl_ok"]
    assert all(r["kl_ok"] for r in rows[:7])
    v, reasons = verdict(forced=rows)
    assert v == "FAIL" and "forced_kl" in reasons


def _stop_in_top_rows(extra_id):
    counted, excluded = fp.stopset({248044, 248046, 248054}, {248044, 248046})
    ids = list(range(32))
    leaky = gen(ids)
    leaky["tops"][3] = dict(leaky["tops"][3], **{str(extra_id): -3.0})
    leaky["tops"][3] = {int(k): v for k, v in leaky["tops"][3].items()}
    return forced_rows(same_pairs(7) + [(gen(ids), leaky)], excluded=excluded, counted=counted)


def test_forced_stop_in_top_fail():
    rows = _stop_in_top_rows(248044)
    assert rows[-1]["stop_in_top"] == 1
    assert rows[-1]["ids_in_top"] == {248044: 1, 248046: 0}
    assert rows[-1]["fork_seen"] == {248044: 0, 248046: 0}  # the fork rows hold no stop id here
    v, reasons = verdict(forced=rows)
    assert v == "FAIL" and "forced_stop_in_top" in reasons and "forced_kl" not in reasons
    rows = _stop_in_top_rows(248054)  # a TURN_END manifest entry LAIATH does not stop on: not counted
    assert rows[-1]["stop_in_top"] == 0
    assert verdict(forced=rows) == ("PASS", [])


def test_stopset_union_excluded():
    resp = {"generation_settings": {"logit_bias": [{"token": 248046, "bias": None}, {"token": 248044, "bias": None},
                                                    {"token": 999, "bias": None}, {"token": 5, "bias": 1.5}]}}
    eog = fp.fork_eog_from_settings(resp)
    assert eog == [999, 248044, 248046]
    man = (248044, 248046, 248054)
    counted, excluded = fp.stopset(man, eog)
    assert excluded == set(man) | {999} and counted == {248044, 248046}
    f = {"ids": [1], "tops": [{1: -1.0, 2: -2.0, 999: -0.5}]}
    l = {"ids": [1], "tops": [{1: -1.0, 2: -2.0, 999: -8.0}]}
    assert fp.forced_row("p", f, l, BOUND, excluded, counted)["kl_pos_max"] == 0.0
    assert fp.forced_row("p", f, l, BOUND, set(man), counted)["kl_pos_max"] > BOUND  # the manifest set alone would score 999
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        _, _, fail = fp.emit_stopset(man, eog)
    assert fail is None
    assert buf.getvalue().strip().splitlines() == [
        "ME_FORKPAR stopset probe=ok fork=999,248044,248046 manifest=248044,248046,248054 "
        "excluded=999,248044,248046,248054 counted=248044,248046"]


def _emit(man, eog, probe="ok"):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = fp.emit_stopset(man, eog, probe)
    return res, buf.getvalue().strip().splitlines()


def test_stopset_empty_fails():
    sett = lambda lb: {"generation_settings": {"logit_bias": lb}}
    for bad in ("text", None, {}, {"generation_settings": None}, sett(None), sett([]), sett([{"bias": None}])):
        assert fp.fork_eog_from_settings(bad) == []
    assert fp.fork_eog_from_settings(sett([[7, False], [8, -1.5]])) == [7]
    assert fp.fork_eog_from_settings(sett([{"token": 9, "bias": float("-inf")}])) == [9]
    (counted, _, fail), lines = _emit((248044, 248046, 248054), [])
    assert not counted and fail == "stopset_empty"
    assert lines[0].endswith("counted=none") and lines[1] == "ME_FORKPAR FAIL reason=stopset-empty"
    (_, _, fail), _ = _emit((248054,), [248044, 248046])
    assert fail == "stopset_empty"
    calls_f, calls_l = [], []
    (v, reasons), out = _flow(fork_cfg={"eog": [], "calls": calls_f}, lai_cfg={"calls": calls_l})
    assert (v, reasons) == ("FAIL", ["stopset_empty"]), out
    assert calls_f == ["/completion"] and calls_l == []


def test_text_equal_id_different_not_equal():
    # the comparison is by id only: ids differ at position 2 although a text could be equal
    a, b = gen([1, 2, 3]), gen([1, 2, 4])
    r = fp.prompt_row("p", a, b, 5, 5, BOUND)
    assert r["d"] == 2


def test_tokens_ok_7_of_8_fail():
    pairs = same_pairs()
    rows = rows_of(pairs)
    rows[3] = fp.prompt_row("p3", pairs[3][0], pairs[3][1], 5, 6, BOUND)  # token-count mismatch
    v, reasons = verdict(rows)
    assert v == "FAIL" and "tokens_ok=7/8" in reasons


def test_verdict_kl_pos_max_both_arms():
    nat, forced = rows_of(same_pairs()), forced_rows()
    nat[2]["kl"] = 0.05
    for r in forced:
        r["kl_pos_max"] = 0.01
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        fp.finish(nat, forced, 2, True)
    line = [l for l in buf.getvalue().splitlines() if l.startswith("ME_FORKPAR PASS") or l.startswith("ME_FORKPAR FAIL")][0]
    assert "kl_pos_max=0.05 " in line


def test_concurrent_1_of_2_fail():
    v, reasons = verdict(equal=1)
    assert v == "FAIL" and "concurrent_equal=1/2" in reasons


def test_concurrent_no_overlap_fail():
    assert fp.windows_overlap((0.0, 1.0), (0.5, 1.5)) is True
    assert fp.windows_overlap((0.0, 1.0), (1.0, 2.0)) is False
    assert fp.windows_overlap((0.0, 1.0), (None, None)) is False
    v, reasons = verdict(overlap=fp.windows_overlap((0.0, 1.0), (1.5, 2.5)))
    assert v == "FAIL" and "overlap=false" in reasons


def test_skipped_prompt_fails():
    rows = rows_of(same_pairs(7)) + [fp.skip_row("p7")]
    assert verdict(rows)[0] == "FAIL"


def test_old_fork_shape_resolved_by_id():
    table = {"a": 1, "b": 2}
    resp = {"completion_probabilities": [{"content": "a", "probs": [{"tok_str": "a", "prob": 0.9}, {"tok_str": "b", "prob": 0.1}]}]}
    g = fp.parse_fork(resp, table.get)
    assert g["ids"] == [1] and set(g["tops"][0]) == {1, 2} and g["stop"] is None
    assert fp.parse_fork(resp, None) is None and fp.parse_fork({"content": "x"}) is None


def test_missing_zip_not_run():
    with tempfile.TemporaryDirectory() as d:
        code, out = run("--gguf", "g.gguf", "--oracle-zip", str(Path(d) / "nope.zip"), "--prompts", "p.json", "--out", str(Path(d) / "o"))
    assert code == 3 and "ME_FORKPAR NOT_RUN" in out and "source=PROXY" in out


def test_bad_zip_not_run():
    with tempfile.TemporaryDirectory() as d:
        z = Path(d) / "bad.zip"
        z.write_bytes(b"not a zip")
        code, out = run("--gguf", "g.gguf", "--oracle-zip", str(z), "--prompts", "p.json", "--out", str(Path(d) / "o"),
                        "--scratch-root", str(Path(d) / "s"))
    assert code == 3 and "NOT_RUN reason=unzip-failed" in out


def test_zip_without_server_not_run():
    with tempfile.TemporaryDirectory() as d:
        z = Path(d) / "x.zip"
        with zipfile.ZipFile(z, "w") as zf:
            zf.writestr("readme.txt", "x")
        code, out = run("--gguf", "g.gguf", "--oracle-zip", str(z), "--prompts", "p.json", "--out", str(Path(d) / "o"),
                        "--scratch-root", str(Path(d) / "s"))
    assert code == 3 and "llama-server-not-in-zip" in out


def _flow(fork_cfg=None, lai_cfg=None, timeout=10):
    fh, fb = fp.start_stub("fork", fork_cfg)
    lh, lb = fp.start_stub("laiath", lai_cfg)
    gh, gb = fp.start_stub("laiath", dict(lai_cfg or {}, forced=True))
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            result = fp.run_compare(fb, lb, gb, "stub", fp.STUB_PROMPTS, BOUND, timeout=timeout, manifest_ids=(fp.STUB_EOG,))
    finally:
        fh.shutdown()
        lh.shutdown()
        gh.shutdown()
    return result, buf.getvalue()


def test_stub_flow_pass():
    (v, _), out = _flow()
    assert v == "PASS", out
    assert "ME_FORKPAR tokens_ok=8/8" in out and "ME_FORKPAR concurrent pairs=2 equal=2/2" in out
    assert "concurrent overlap=true" in out
    assert "ME_FORKPAR natural stop_mismatch=0/8 stop_clear=0 kl_bad=0" in out
    assert "ME_FORKPAR forced env LAIATH_EOS_MASK_MIN_TOKENS=128" in out
    assert "ME_FORKPAR stopset probe=ok fork=997 manifest=997 excluded=997 counted=997" in out
    assert "ME_FORKPAR forced len_ok=8/8 kl_bad=0 kl_pos_max=0 rows_total=256/256 stop_in_top=0" in out
    assert "stop_in_top=0 stop_in_top_ids=997:0 fork_stop_seen=997:0" in out
    assert "ME_FORKPAR natural stop_seen=997:0" in out
    assert out.count("ME_FORKPAR natural id=") == 8 and out.count("ME_FORKPAR forced id=") == 8 and "kl=0 stop_ok=1 ok=1" in out
    last = out.strip().splitlines()[-1]
    assert last.startswith("ME_FORKPAR PASS kl_pos_max=0 stop_mismatch=0/8 stop_clear=0 forced_len_ok=8/8 forced_rows=256/256 tokens_ok=8/8")
    assert last.endswith("concurrent_equal=2/2 overlap=true")


def test_stub_flow_token_count_mismatch_fail():
    (v, reasons), out = _flow(fork_cfg={"tok_delta": 1})
    assert v == "FAIL" and "tokens_ok=0/8" in reasons


def test_stub_flow_natural_stop_mismatch_fail():
    (v, reasons), out = _flow(fork_cfg={"eos_at": 0})
    assert v == "FAIL" and any(x.startswith("stop_mismatch=8/8") for x in reasons) and "stop_clear" in reasons, out
    assert "ME_FORKPAR natural stop_mismatch=8/8 stop_clear=8 kl_bad=0" in out
    assert "forced_len" not in reasons  # the forced arm ignores the fork's eos


def test_stub_flow_fork_timeout():
    (v, reasons), out = _flow(fork_cfg={"hang": 3}, timeout=0.4)
    assert (v, reasons) == ("FAIL", ["fork_probe_timeout"]), out
    assert "probe=timeout" in out and "reason=fork-probe-timeout" in out and "reason=stopset-empty" not in out


def test_stub_flow_fork_timeout_after_probe():
    (v, _), out = _flow(fork_cfg={"hang_after_probe": 3}, timeout=0.4)
    assert v == "FAIL" and "probe=ok" in out and "reason=fork-timeout" in out


def test_fork_probe_outcomes():
    def probe(cfg):
        h, b = fp.start_stub("fork", cfg)
        try:
            return fp.probe_fork_eog(b, "w0 w1", 5)
        finally:
            h.shutdown()
    assert probe({"probe_status": 500}) == ("http:500", [])
    assert probe({"no_settings": True}) == ("no-key", [])
    assert probe(None) == ("ok", [fp.STUB_EOG])
    (_, _, fail), lines = _emit((fp.STUB_EOG,), [], "http:500")
    assert fail == "fork_probe_http" and lines[1] == "ME_FORKPAR FAIL reason=fork-probe-http"
    h, b = fp.start_stub("fork")
    h.shutdown()
    h.server_close()  # the port is closed now
    # Windows retries a refused loopback connect for ~2 s before WSAECONNREFUSED, so the timeout must exceed that
    assert fp.probe_fork_eog(b, "w0 w1", 10) == ("error", [])


def test_stub_flow_laiath_timeout():
    (v, _), out = _flow(lai_cfg={"hang": 3}, timeout=0.4)
    assert v == "FAIL" and "reason=laiath-timeout" in out


def test_stop_proc_leaves_no_child():
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])  # bounded: 30 s, and stopped below
    fp.stop_proc(p, grace=5)
    assert p.poll() is not None
    fp.stop_proc(p)  # idempotent
    fp.stop_proc(None)


def test_selftest_flag():
    code, out = run("--selftest")
    assert code == 0 and out.strip().splitlines()[-1] == "ME_FORKPAR SELFTEST PASS"
