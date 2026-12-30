# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Pure-Python tests of me_perf_roofline.py: fake Server, fake http_json, fake filler words (no GPU, no gguf)."""
import json
import re
import statistics
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import me_client  # noqa: E402
import me_perf_roofline as drv  # noqa: E402

DEC_BASE, PRE_BASE = 66.95794183121096, 7592.859683697501
MAX_CTX, MAX_TOKENS = 8192, 256
TARGET = MAX_CTX - 256 - MAX_TOKENS  # 7680


GPU_NAME = "Intel(R) Arc(TM) Pro B70 Graphics"
SIZE = 34242297856
IDLE = (SIZE, SIZE, "device", GPU_NAME)


class FakeServer:
    instances = []

    def __init__(self, exe, gguf, extra_argv, env, out_dir):
        self.base, self.argv, self.stopped = "http://fake", list(extra_argv), False
        FakeServer.instances.append(self)

    def start(self):
        pass

    def wait_ready(self):
        return True

    def snapshot(self):
        return ["[weights] resident=all", "[other] x"]

    def stop(self):
        self.stopped = True
        return 0


def good_resp(i, **over):
    r = {"choices": [{"message": {"content": f"reply number {i} " + " ".join(f"w{j}" for j in range(40))},
                      "finish_reason": "length"}],
         "usage": {"prompt_tokens": TARGET - 30, "completion_tokens": MAX_TOKENS},
         "laiath_metrics": {"decode_tps": 50.0 + i, "prefill_ms": 2000 + 100 * i, "actual_prefill_tokens": TARGET - 30}}
    for k, v in over.items():
        sect, key = k.split("__")
        r[sect][key] = v
    return r


def _no_sampler(a, out):
    """H0: the default --freq-card auto would start real sysfs samplers on the test host; tests have no GPU clock."""
    return [], (None if (a.freq_csv or a.freq_log) else "no-clock-source:test-host")


def setup(tmp_path, monkeypatch, make_resp, status=200):
    calls = []

    def fake_http(url, body=None):
        calls.append(body)
        rid = ((body or {}).get("execution_plan") or {}).get("lineage", {}).get("request_id", "")
        if rid.startswith("perf") and rid.endswith("r") and rid[4:-1].isdigit():
            return status, make_resp(int(rid[4:-1]) - 1)  # a retest repeats the response index of its request
        return status, make_resp(len(calls) - 2)  # call 0 is the warm-up

    FakeServer.instances.clear()
    _fake_time(monkeypatch)  # STAB-4b: the idle gap and the retest idle sleep through a fake clock (no real wait)
    monkeypatch.setattr(drv, "start_samplers", _no_sampler)
    monkeypatch.setattr(me_client, "Server", FakeServer)
    monkeypatch.setattr(me_client, "http_json", fake_http)
    monkeypatch.setattr(drv, "load_words", lambda g, m: [f"w{i}" for i in range(50)])
    monkeypatch.setattr(drv, "gpu_probe", lambda: IDLE)
    monkeypatch.setattr(drv, "machine_total_bytes", lambda: None)
    monkeypatch.setattr(drv, "cpu_temp", lambda: (None, "no-sensor:test-host"))
    man = tmp_path / "m.json"
    man.write_text(json.dumps({"control_markers": ["<|im_end|>", "<eos>"], "server_args": ["--no-mtp"]}))
    pd = tmp_path / "pd.json"
    pd.write_text(json.dumps({"points": [
        {"ctx": 4096, "decode_bound_tok_s": 1.5, "prefill_bound_tok_s": 2.5},
        {"ctx": 8192, "decode_bound_tok_s": DEC_BASE, "prefill_bound_tok_s": PRE_BASE}]}))
    return calls, ["--gguf", "g.gguf", "--manifest", str(man), "--platform-derived", str(pd), "--ctx", "8192",
                   "--max-ctx", str(MAX_CTX), "--pool-blocks", "136", "--out", str(tmp_path / "out"),
                   # WP-HARNESS-STAB: the driver defaults (6 requests, thermal wait) are lowered explicitly
                   # here; a later flag of a test overrides these
                   "--requests", "3", "--thermal-start-c", "0", "--retest-idle-s", "0"]


def run(capsys, args):
    code = drv.main(args)
    return code, capsys.readouterr().out.splitlines()


def test_measure_lines_median_and_base(tmp_path, monkeypatch, capsys):
    calls, args = setup(tmp_path, monkeypatch, good_resp)
    code, lines = run(capsys, args + ["--requests", "3"])
    assert code == 0
    assert f"ME_PERF ctx=8192 max_ctx=8192 fill={TARGET} requests=3 mode=measure max_tokens=256" in lines
    pts = [l for l in lines if l.startswith("PERF_POINT")]
    assert len(pts) == 3 and all(" valid=true " in l for l in pts)
    assert len(calls) == 4  # warm-up + 3
    dec = [l for l in lines if l.startswith("PERF_RATIO roofline.decode=")][0]
    assert f"base={DEC_BASE} " in dec and f"roofline.decode={statistics.median([50.0, 51.0, 52.0])} " in dec
    pre_vals = [(TARGET - 30) / ((2000 + 100 * i) / 1000.0) for i in range(3)]
    pre = [l for l in lines if l.startswith("PERF_RATIO roofline.prefill=")][0]
    # H0: no clock on the test host -> PERF_CLOCK_WARN, assumed factor 0.75 (never a silent factor 1)
    assert f"base={PRE_BASE} " in pre and f"roofline.prefill={statistics.median(pre_vals) / 0.75} " in pre
    assert any(l.startswith("PERF_CLOCK_WARN prefill no-clock reason=no-clock-source:test-host assumed factor=0.75 ")
               for l in lines), lines
    assert "PERF_CONTENT markers=0 loops=0" in lines
    assert any(re.match(r"PERF_SAMPLE req=0 text=\S", l) for l in lines)
    assert "ME_PERF PASS valid=3/3 graded=3" == lines[-1]
    assert "[weights] resident=all" in lines
    assert FakeServer.instances[0].stopped
    assert ["--max-ctx", "8192", "--pool-blocks", "136"] == [str(x) for x in FakeServer.instances[0].argv[1:]]
    body = calls[1]
    assert body["thinking"] is False and body["temperature"] == 0 and body["max_tokens"] == 256
    assert body["extras"] == {"engine.disable_radix": "1"}
    prompts = [c["messages"][0]["content"] for c in calls]
    assert len(set(prompts)) == 4 and "passphrase" not in prompts[0]


def test_manifest_flag_not_repeated(tmp_path, monkeypatch, capsys):
    # V09 20261212T183451Z: manifest server_args carried --max-ctx 8192 and the driver appended it again;
    # laiath-api (clap) exits 2 on a repeated flag. Same value: kept once; different value: ME_PERF FAIL.
    _, args = setup(tmp_path, monkeypatch, good_resp)
    man = tmp_path / "m.json"
    m = json.loads(man.read_text())
    m["server_args"] += ["--max-ctx", "8192", "--pool-blocks=136"]
    man.write_text(json.dumps(m))
    code, lines = run(capsys, args + ["--requests", "1"])
    assert code == 0, lines
    argv = [str(x) for x in FakeServer.instances[0].argv]
    assert argv.count("--max-ctx") == 1 and "--pool-blocks" not in argv and argv.count("--pool-blocks=136") == 1
    m["server_args"] = ["--no-mtp", "--max-ctx", "4096"]
    man.write_text(json.dumps(m))
    with pytest.raises(SystemExit, match="ME_PERF FAIL manifest server_args --max-ctx 4096 conflicts"):
        drv.main(args + ["--requests", "1"])


def test_spec_basis_normalizes_decode_by_run_acceptance(tmp_path, monkeypatch, capsys):
    """Speculative basis: the bound is accept_len tokens per round; the run's tokens per round
    (m5_mtp_accepted + m5_cycles) / m5_cycles normalize the measured decode, the base stays the bound."""
    feats = {"m5_cycles": 100, "m5_mtp_accepted": 200, "m5_mtp_drafted": 200}  # 3.0 tokens per round
    calls, args = setup(tmp_path, monkeypatch, lambda i: good_resp(i, laiath_metrics__features=feats))
    pd = Path(args[args.index("--platform-derived") + 1])
    d = json.loads(pd.read_text())
    d.update(spec_width=3, accept_len=2.5)
    d["points"][1]["decode_bound_raw_tok_s"] = 1000.0
    pd.write_text(json.dumps(d))
    code, lines = run(capsys, args + ["--requests", "3"])
    assert code == 0, lines
    assert any(l.startswith("PERF_ACCEPT source=run accept_len=3.0000 basis_accept_len=2.5 width=3 rounds=300 "
                            "scale=1.2000") for l in lines), lines
    dec = [l for l in lines if l.startswith("PERF_RATIO roofline.decode=")][0]
    assert f"roofline.decode={51.0 / 1.2} base={DEC_BASE} " in dec, dec
    raw = [l for l in lines if l.startswith("PERF_RAW_ROOFLINE roofline.decode=")][0]
    assert "raw_bound=1200.0 " in raw, raw
    # no cycles reported: the basis acceptance, no normalization
    calls, args2 = setup(tmp_path, monkeypatch, good_resp)
    pd.write_text(json.dumps(d))
    code, lines = run(capsys, args2 + ["--requests", "3"])
    assert any(l.startswith("PERF_ACCEPT source=basis accept_len=2.5 width=3") for l in lines), lines
    assert any(l.startswith(f"PERF_RATIO roofline.decode=51.0 base={DEC_BASE} ") for l in lines), lines


def test_spread_arithmetic(tmp_path, monkeypatch, capsys):
    _, args = setup(tmp_path, monkeypatch, good_resp)
    _, lines = run(capsys, args + ["--requests", "3"])
    sp = [l for l in lines if l.startswith("PERF_SPREAD")][0]
    pre_vals = [(TARGET - 30) / ((2000 + 100 * i) / 1000.0) for i in range(3)]
    want_dec = (52.0 - 50.0) / 51.0
    want_pre = (max(pre_vals) - min(pre_vals)) / statistics.median(pre_vals)
    assert sp == f"PERF_SPREAD decode={want_dec} prefill={want_pre}"
    assert drv.spread([2.0, 4.0, 3.0]) == (4.0 - 2.0) / 3.0


def test_smoke_pass_and_no_ratio(tmp_path, monkeypatch, capsys):
    def resp(i):
        return good_resp(0, usage__prompt_tokens=7842, usage__completion_tokens=64,
                         laiath_metrics__actual_prefill_tokens=7842)
    calls, args = setup(tmp_path, monkeypatch, resp)
    code, lines = run(capsys, args + ["--smoke", "--max-tokens", "64"])
    assert code == 0, lines
    assert "ME_PERF ctx=8192 max_ctx=8192 fill=7872 requests=1 mode=smoke max_tokens=64" in lines
    assert not any("PERF_RATIO" in l for l in lines)
    assert len(calls) == 1  # no warm-up in smoke
    assert lines[-1] == "ME_PERF SMOKE-PASS"


def check_fail(tmp_path, monkeypatch, capsys, make_resp, reason_part):
    _, args = setup(tmp_path, monkeypatch, make_resp)
    code, lines = run(capsys, args + ["--requests", "3"])
    assert code == 1, lines
    assert lines[-1] == "ME_PERF FAIL valid=2/3 graded=2"
    assert not any(l.startswith("PERF_RATIO") for l in lines)
    assert any(l.startswith("PERF_INVALID req=") and reason_part in l for l in lines), lines
    return lines


def test_short_prefill_is_invalid(tmp_path, monkeypatch, capsys):
    def resp(i):
        return good_resp(i, laiath_metrics__actual_prefill_tokens=int(0.9 * (TARGET - 30))) if i == 1 else good_resp(i)
    check_fail(tmp_path, monkeypatch, capsys, resp, "prefill_tokens")


def test_short_prompt_is_invalid(tmp_path, monkeypatch, capsys):
    def resp(i):
        return good_resp(i, usage__prompt_tokens=int(0.9 * TARGET)) if i == 1 else good_resp(i)
    check_fail(tmp_path, monkeypatch, capsys, resp, "prompt_tokens")


def test_fill_target_and_prompt_over_target():
    assert drv.fill_target(8192, 256) == 7680 and drv.fill_target(8192, 64) == 7872
    r = drv.judge(good_resp(0, usage__prompt_tokens=TARGET + 1), TARGET, MAX_TOKENS, [])
    assert not r["valid"]


def test_completion_and_finish_reason(tmp_path, monkeypatch, capsys):
    def short(i):
        return good_resp(i, usage__completion_tokens=100) if i == 1 else good_resp(i)
    check_fail(tmp_path, monkeypatch, capsys, short, "completion_tokens")
    r = good_resp(0)
    r["choices"][0]["finish_reason"] = "stop"
    assert not drv.judge(r, TARGET, MAX_TOKENS, [])["valid"]


def test_zero_prefill_ms_invalid():
    r = drv.judge(good_resp(0, laiath_metrics__prefill_ms=0), TARGET, MAX_TOKENS, [])
    assert not r["valid"] and "non-finite" in r["reason"]


def test_empty_reply_invalid_and_not_sampled(tmp_path, monkeypatch, capsys):
    def resp(i):
        r = good_resp(i)
        if i == 0:
            r["choices"][0]["message"]["content"] = "   "
        return r
    assert drv.judge(resp(0), TARGET, MAX_TOKENS, [])["reason"] == "empty reply text"
    _, args = setup(tmp_path, monkeypatch, resp)
    code, lines = run(capsys, args + ["--requests", "3"])
    assert code == 1
    assert any(l.startswith("PERF_INVALID req=0") and "empty reply text" in l for l in lines)
    assert "PERF_SAMPLE req=0 text=" in lines
    assert not any(re.match(r"PERF_SAMPLE req=0 text=\S", l) for l in lines)


def test_perf_reply_line_per_request(tmp_path, monkeypatch, capsys):
    _, args = setup(tmp_path, monkeypatch, good_resp)
    code, lines = run(capsys, args + ["--requests", "3"])
    assert code == 0
    rep = [l for l in lines if l.startswith("PERF_REPLY req=")]
    assert len(rep) == 3
    for i, l in enumerate(rep):
        head, _, js = l.partition(" text=")
        assert head == f"PERF_REPLY req={i}"
        assert json.loads(js) == good_resp(i)["choices"][0]["message"]["content"]


def test_marker_and_loop_counted(tmp_path, monkeypatch, capsys):
    def resp(i):
        r = good_resp(i)
        if i == 0:
            r["choices"][0]["message"]["content"] = "hello <eos> there"
        if i == 1:
            r["choices"][0]["message"]["content"] = " ".join(["a b c d e f g h"] * 6)
        return r
    _, args = setup(tmp_path, monkeypatch, resp)
    code, lines = run(capsys, args + ["--requests", "3"])
    assert code == 1
    assert "PERF_CONTENT markers=1 loops=1" in lines
    assert lines[-1] == "ME_PERF FAIL valid=1/3 graded=1"
    assert any("PERF_INVALID" in l and "control token" in l for l in lines)
    assert any("PERF_INVALID" in l and "n-gram" in l for l in lines)


# ---- WP-PFV: chunk argv, env allow, fill cap, peak-VRAM reading, _pump tee ----
CAP = 21820000000
METRICS = ("# HELP laiath_peak_vram_bytes peak\n# TYPE laiath_peak_vram_bytes gauge\n"
           "laiath_peak_vram_bytes 9000000000\n"
           'laiath_peak_vram_bytes_tagged{tag="a"} 1\nlaiath_peak_vram_bytes_tagged{tag="b"} 2\n'
           'laiath_peak_vram_bytes_tagged{tag="c"} 3\n'
           "# HELP laiath_peak_host_pinned_bytes pinned\nlaiath_peak_host_pinned_bytes 100\n")


def vram_setup(tmp_path, monkeypatch, metrics=METRICS, mstatus=200, free=(100_000_000_000, 95_000_000_000)):
    events, urls = [], []
    calls, args = setup(tmp_path, monkeypatch, good_resp)

    def fake_http(url, body=None):
        if url.endswith("/v1/metrics"):
            urls.append(url)
            events.append("scrape")
            return mstatus, metrics
        events.append("request")
        return 200, good_resp(0, usage__prompt_tokens=7842, usage__completion_tokens=64,
                              laiath_metrics__actual_prefill_tokens=7842)

    reads = iter(free)

    def fake_free():
        events.append("device")
        return next(reads)

    class OrderServer(FakeServer):
        def start(self):
            events.append("start")

        def stop(self):
            events.append("stop")
            return 0

    monkeypatch.setattr(me_client, "Server", OrderServer)
    monkeypatch.setattr(me_client, "http_json", fake_http)
    monkeypatch.setattr(me_client, "gpu_free_bytes", fake_free)
    return events, urls, args


def test_chunk_argv_env_allow_and_fill(tmp_path, monkeypatch, capsys):
    seen = []

    class EnvServer(FakeServer):
        def __init__(self, exe, gguf, extra_argv, env, out_dir):
            super().__init__(exe, gguf, extra_argv, env, out_dir)
            seen.append(env)

    _, args = setup(tmp_path, monkeypatch, good_resp)
    monkeypatch.setattr(me_client, "Server", EnvServer)
    monkeypatch.setenv("LAIATH_MOE_PREFILL_PROF", "1")
    monkeypatch.setenv("LAIATH_OTHER_KNOB", "1")
    run(capsys, args + ["--requests", "1", "--prefill-chunk-size", "4096", "--env-allow", "LAIATH_MOE_PREFILL_PROF"])
    run(capsys, args + ["--requests", "1"])
    assert [str(x) for x in FakeServer.instances[0].argv[1:]] == ["--max-ctx", "8192", "--pool-blocks", "136",
                                                                  "--prefill-chunk-size", "4096"]
    assert [str(x) for x in FakeServer.instances[1].argv[1:]] == ["--max-ctx", "8192", "--pool-blocks", "136"]
    assert "LAIATH_MOE_PREFILL_PROF" in seen[0] and "LAIATH_OTHER_KNOB" not in seen[0]
    assert "LAIATH_MOE_PREFILL_PROF" not in seen[1]
    i = args.index("--max-ctx")
    big = args[:i] + ["--max-ctx", "262144"] + args[i + 2:]
    _, lines = run(capsys, big + ["--smoke", "--max-tokens", "64", "--fill", "7680"])
    assert any(l.startswith("ME_PERF ctx=8192 max_ctx=262144 fill=7680 ") for l in lines)
    _, lines = run(capsys, args + ["--smoke", "--max-tokens", "64"])
    assert any(" fill=7872 " in l for l in lines)


def test_peak_vram_order_url_and_fit(tmp_path, monkeypatch, capsys):
    events, urls, args = vram_setup(tmp_path, monkeypatch)
    code, lines = run(capsys, args + ["--smoke", "--max-tokens", "64", "--vram-cap", str(CAP)])
    assert events == ["device", "start", "request", "device", "scrape", "stop"]
    assert urls == ["http://fake/v1/metrics"]
    line = [l for l in lines if l.startswith("PERF_PEAK_VRAM")][0]
    assert line == ("PERF_PEAK_VRAM bytes=9000000000 host_pinned=100 dev_delta=5000000000 floor=1 "
                    f"cap={CAP} fit=true")
    assert lines.index(line) > [i for i, l in enumerate(lines) if l.startswith("PERF_SAMPLE")][0]
    assert code == 0 and lines[-1] == "ME_PERF SMOKE-PASS"


def test_no_vram_cap_no_read(tmp_path, monkeypatch, capsys):
    events, _, args = vram_setup(tmp_path, monkeypatch)
    _, lines = run(capsys, args + ["--smoke", "--max-tokens", "64"])
    assert "device" not in events and "scrape" not in events
    assert not any(l.startswith("PERF_PEAK_VRAM") for l in lines)


def test_peak_vram_vacuous_cases(tmp_path, monkeypatch, capsys):
    zero = METRICS.replace("laiath_peak_vram_bytes 9000000000", "laiath_peak_vram_bytes 0").replace(
        "laiath_peak_host_pinned_bytes 100", "laiath_peak_host_pinned_bytes 0")
    _, _, args = vram_setup(tmp_path, monkeypatch, metrics=zero)
    code, lines = run(capsys, args + ["--smoke", "--max-tokens", "64", "--vram-cap", str(CAP)])
    assert code == 1 and lines[-1] == "ME_PERF SMOKE-FAIL"
    assert any(l.startswith("PERF_PEAK_VRAM bytes=0 ") and l.endswith("fit=false") for l in lines)
    _, _, args = vram_setup(tmp_path, monkeypatch, mstatus=500)
    code, lines = run(capsys, args + ["--smoke", "--max-tokens", "64", "--vram-cap", str(CAP)])
    assert code == 1 and lines[-1] == "ME_PERF SMOKE-FAIL"
    assert any(l.startswith("PERF_PEAK_VRAM bytes=missing host_pinned=missing ") for l in lines)
    _, _, args = vram_setup(tmp_path, monkeypatch, metrics="laiath_peak_host_pinned_bytes 100\n")
    code, lines = run(capsys, args + ["--smoke", "--max-tokens", "64", "--vram-cap", str(CAP)])
    assert code == 1 and any(l.startswith("PERF_PEAK_VRAM bytes=missing host_pinned=100 ") for l in lines)


def test_dev_delta_over_cap_is_fit_false_not_vacuous(tmp_path, monkeypatch, capsys):
    _, _, args = vram_setup(tmp_path, monkeypatch, free=(100_000_000_000, 70_000_000_000))
    code, lines = run(capsys, args + ["--smoke", "--max-tokens", "64", "--vram-cap", str(CAP)])
    assert any("dev_delta=30000000000" in l and l.endswith("fit=false") for l in lines)
    assert code == 0 and lines[-1] == "ME_PERF SMOKE-PASS"


def test_gpu_free_bytes_parsing(monkeypatch):
    class P:
        def __init__(self, rc, out):
            self.returncode, self.stdout = rc, out

    def with_out(rc, out):
        monkeypatch.setattr(me_client.subprocess, "run", lambda *a, **k: P(rc, out))
        return me_client.gpu_free_bytes()
    assert with_out(0, "MEM 0 loc=device free=123 size=456\n") == 123
    assert with_out(0, "MEM 0 loc=device free=1 size=4\nMEM 1 loc=device free=2 size=4\n") is None
    assert with_out(1, "MEM-ERR 0 boom\n") is None
    assert with_out(0, "MEM-ERR 0 boom\n") is None
    monkeypatch.setattr(me_client, "http_json", lambda url, body=None: (200, METRICS))
    line, vac = me_client.peak_vram_reading("http://x", None, 5, CAP, 1)
    assert vac and "dev_delta=missing" in line and line.endswith("fit=false")


def test_2c_vacuous_reading_fails(tmp_path, monkeypatch, capsys):
    import me_2c_e2e
    man = tmp_path / "m2.json"
    man.write_text(json.dumps({"control_markers": [], "server_args": [], "max_ctx": 8192, "model": "m",
                               "gguf_sha256": "x"}))
    monkeypatch.setattr(me_client, "Server", FakeServer)
    monkeypatch.setattr(me_client, "gpu_free_bytes", lambda: 10)
    monkeypatch.setattr(me_client, "http_json", lambda url, body=None: (200, "laiath_peak_vram_bytes 0\n"))
    monkeypatch.setattr(me_2c_e2e, "filler_words", lambda g, m: ["a"])
    monkeypatch.setattr(me_2c_e2e, "case_continuation",
                        lambda *a, **k: [{"name": "continuation", "ok": True, "reason": None, "text": "t",
                                          "markers": 0, "loop": 0}])
    monkeypatch.setattr(me_2c_e2e.me_report, "write", lambda *a, **k: "ME_2C FAIL report")
    code = me_2c_e2e.main(["--gguf", "g", "--manifest", str(man), "--ctx", "100", "--cases", "continuation",
                           "--vram-cap", str(CAP), "--out", str(tmp_path / "o")])
    lines = capsys.readouterr().out.splitlines()
    assert code == 1
    peak = [i for i, l in enumerate(lines) if l.startswith("PERF_PEAK_VRAM")]
    samp = [i for i, l in enumerate(lines) if l.startswith("ME_2C sample")]
    assert peak and samp and peak[0] > samp[0]


def test_pump_tees_prefill_and_grouped_lines(tmp_path, capsys):
    import io
    import threading
    srv = me_client.Server.__new__(me_client.Server)
    feed = ["[prefill] effective prefill_chunk_size = 4096 (max_concurrent=1)", "[moe-prefill] minicpm5 grouped m=4096",
            "[prefill] other", "[kv_pool] blocks=1"]
    srv.proc = type("P", (), {"stdout": io.StringIO("\n".join(feed) + "\n")})()
    srv.log_path, srv.lines, srv._lock = tmp_path / "server.log", [], threading.Lock()
    srv._pump()
    printed = capsys.readouterr().out.splitlines()
    assert printed == [feed[0], feed[1], feed[3]]


# ---- WP-PFV2: arm-check, prefill floor, same-commit env A/B, ab-expect, tee, phase names ----
class BootServer(FakeServer):
    """Records every boot (env, out dir, phase); snapshot lines come from snaps[boot index]."""
    boots = []
    snaps = []
    ab_down = False

    def __init__(self, exe, gguf, extra_argv, env, out_dir, phase="server-ready"):
        super().__init__(exe, gguf, extra_argv, env, out_dir)
        self.env, self.out_dir, self.phase = env, out_dir, phase
        self.idx = len(BootServer.boots)
        BootServer.boots.append(self)

    def wait_ready(self):
        return not (self.phase == "server-ready-ab" and BootServer.ab_down)

    def snapshot(self):
        s = BootServer.snaps
        return list(s[self.idx] if self.idx < len(s) else s[-1] if s else [])


def smoke_resp(text):
    r = good_resp(0, usage__prompt_tokens=7842, usage__completion_tokens=64,
                  laiath_metrics__actual_prefill_tokens=7842)
    r["choices"][0]["message"]["content"] = text
    return r


def pfv2_setup(tmp_path, monkeypatch, snaps, texts=None, ab_down=False):
    """texts: reply text per request index (default: all the same). Returns (requests, smoke args)."""
    BootServer.boots, BootServer.snaps, BootServer.ab_down = [], snaps, ab_down
    reqs = []

    def fake_http(url, body=None):
        reqs.append(body)
        t = texts[len(reqs) - 1] if texts else "same reply " + " ".join(f"w{j}" for j in range(40))
        return 200, smoke_resp(t)

    _, args = setup(tmp_path, monkeypatch, good_resp)
    monkeypatch.setattr(drv, "start_samplers", _no_sampler)
    monkeypatch.setattr(me_client, "Server", BootServer)
    monkeypatch.setattr(me_client, "http_json", fake_http)
    return reqs, args + ["--smoke", "--max-tokens", "64"]


USED = "[prefill-attn] pf4a chunk0 used"
FB = "[prefill-attn] pf4a chunk0 fallback"
PRE_SMOKE = 7842 / (2000 / 1000.0)  # prefill_ms 2000 in good_resp(0)


def test_arm_check_ok_fail_and_order(tmp_path, monkeypatch, capsys):
    snaps = [[USED + " seq=512", "[prefill-mgrid] used site=a"]]
    _, args = pfv2_setup(tmp_path, monkeypatch, snaps)
    code, lines = run(capsys, args + ["--arm-check", f"{USED}|{FB}",
                                      "--arm-check", "[prefill-mgrid] used|[prefill-mgrid] fallback"])
    arm = [l for l in lines if l.startswith("PERF_ARM")]
    assert arm == [f"PERF_ARM ok used={USED}", "PERF_ARM ok used=[prefill-mgrid] used"]
    assert code == 0 and lines[-1] == "ME_PERF SMOKE-PASS"
    assert lines.index(arm[0]) > [i for i, l in enumerate(lines) if l.startswith("PERF_SAMPLE")][0]
    for snap, want in (([USED + " a", FB + " b"], "used_seen=1 fallback_seen=1"),
                       (["[other] x"], "used_seen=0 fallback_seen=0"),
                       (["[prefill-attn] pf4a chunk0 route=paged"], "used_seen=0 fallback_seen=0")):
        _, args = pfv2_setup(tmp_path, monkeypatch, [snap])
        code, lines = run(capsys, args + ["--arm-check", f"{USED}|{FB}"])
        assert f"PERF_ARM FAIL used={USED} {want}" in lines
        assert code == 1 and lines[-1] == "ME_PERF SMOKE-FAIL"
        assert not any(l == "ME_PERF SMOKE-PASS" for l in lines)


def test_prefill_floor(tmp_path, monkeypatch, capsys):
    _, args = pfv2_setup(tmp_path, monkeypatch, [[]])
    code, lines = run(capsys, args + ["--prefill-floor", "450"])
    assert f"PERF_FLOOR prefill median={PRE_SMOKE:.1f} floor=450 ok" in lines and code == 0
    code, lines = run(capsys, args + ["--prefill-floor", str(PRE_SMOKE + 0.1)])
    assert any(l.startswith("PERF_FLOOR prefill median=") and l.endswith("below") for l in lines)
    assert code == 1 and lines[-1] == "ME_PERF SMOKE-FAIL"
    for med, floor, word in ((449.9, "450", "below"), (450.0, "450", "ok")):
        a = type("A", (), {"arm_check": [], "prefill_floor": floor, "ab_expect": []})()
        assert drv.check_lines(a, [], [{"prefill_tps": med}], None) == (word == "ok")
        assert capsys.readouterr().out.strip() == f"PERF_FLOOR prefill median={med:.1f} floor={floor} {word}"
    a = type("A", (), {"arm_check": [], "prefill_floor": "450", "ab_expect": []})()
    assert not drv.check_lines(a, [], [], None)
    assert capsys.readouterr().out.strip() == "PERF_FLOOR prefill median=nan floor=450 below"


def test_ab_env_equal_no_third_boot_and_expect(tmp_path, monkeypatch, capsys):
    reqs, args = pfv2_setup(tmp_path, monkeypatch, [[], ["[prefill-mgrid] fallback x"]])
    monkeypatch.setenv("LAIATH_MC5_PF4_OFF", "0")
    code, lines = run(capsys, args + ["--ab-env", "LAIATH_MC5_PF4_OFF=1", "--ab-expect", "[prefill-mgrid] fallback",
                                      "--ab-expect", "[nope]"])
    assert len(BootServer.boots) == 2
    m, b = BootServer.boots
    assert "LAIATH_MC5_PF4_OFF" not in m.env and b.env["LAIATH_MC5_PF4_OFF"] == "1"
    assert m.out_dir != b.out_dir and Path(b.out_dir).name == "ab"
    assert b.argv == m.argv
    assert reqs[0] == reqs[1]  # same words, target, max_tokens, seed, temperature
    assert [l for l in lines if l.startswith("PERF_AB")] == [
        "PERF_AB_EXPECT ok prefix=[prefill-mgrid] fallback", "PERF_AB_EXPECT FAIL prefix=[nope]",
        "PERF_AB env=LAIATH_MC5_PF4_OFF=1 equal=true"]
    assert code == 1 and lines[-1] == "ME_PERF SMOKE-FAIL"  # one ab-expect missing
    _, args = pfv2_setup(tmp_path, monkeypatch, [[], ["[x] y"]])
    code, lines = run(capsys, args + ["--ab-env", "LAIATH_MC5_PF4_OFF=1", "--ab-expect", "[x]"])
    assert code == 0 and lines[-1] == "ME_PERF SMOKE-PASS"
    assert [l for l in lines if l.startswith("PERF_AB")] == ["PERF_AB_EXPECT ok prefix=[x]",
                                                             "PERF_AB env=LAIATH_MC5_PF4_OFF=1 equal=true"]
    _, args = pfv2_setup(tmp_path, monkeypatch, [[], ["[x] y"]])
    code, lines = run(capsys, args + ["--ab-env", "LAIATH_MC5_PF4_OFF=1", "--ab-expect", "[absent]"])
    assert code == 1 and "PERF_AB_EXPECT FAIL prefix=[absent]" in lines


def test_ab_env_unequal_third_boot_and_replies(tmp_path, monkeypatch, capsys):
    _, args = pfv2_setup(tmp_path, monkeypatch, [[]], texts=["main text one", "other text two", "main text one"])
    code, lines = run(capsys, args + ["--ab-env", "LAIATH_MC5_PF4_OFF=1"])
    assert [b.phase for b in BootServer.boots] == ["server-ready", "server-ready-ab", "server-ready-r2r"]
    assert "LAIATH_MC5_PF4_OFF" not in BootServer.boots[2].env
    assert Path(BootServer.boots[2].out_dir).name == "r2r"
    assert [l for l in lines if l.startswith("PERF_AB")] == [
        "PERF_AB env=LAIATH_MC5_PF4_OFF=1 equal=false", "PERF_AB_R2R equal=true",
        'PERF_AB_REPLY boot=ab text="other text two"', 'PERF_AB_REPLY boot=r2r text="main text one"']
    assert code == 1 and lines[-1] == "ME_PERF SMOKE-FAIL"


def test_ab_env_second_boot_not_ready_and_usage(tmp_path, monkeypatch, capsys):
    _, args = pfv2_setup(tmp_path, monkeypatch, [[]], ab_down=True)
    code, lines = run(capsys, args + ["--ab-env", "LAIATH_X=1", "--ab-expect", "[p]"])
    assert "PERF_AB env=LAIATH_X=1 equal=false reason=not-ready" in lines
    assert "PERF_AB_EXPECT FAIL prefix=[p]" in lines
    assert code == 1 and len(BootServer.boots) == 2
    _, args = setup(tmp_path, monkeypatch, good_resp)
    with pytest.raises(SystemExit) as e:
        drv.main(args + ["--requests", "1", "--ab-env", "LAIATH_X=1"])
    assert e.value.code == 2


def test_pump_tees_pf4a_and_mgrid(tmp_path, capsys):
    import io
    import threading
    srv = me_client.Server.__new__(me_client.Server)
    feed = ["[prefill-attn] pf4a chunk0 used seq=512", "[prefill-mgrid] used site=dense_down dtype=q6_k m=512",
            "[prefill-attn] other", "[kv_pool] blocks=1"]
    srv.proc = type("P", (), {"stdout": io.StringIO("\n".join(feed) + "\n")})()
    srv.log_path, srv.lines, srv._lock = tmp_path / "server.log", [], threading.Lock()
    srv._pump()
    assert capsys.readouterr().out.splitlines() == [feed[0], feed[1], feed[3]]


def test_no_new_flags_lines_unchanged(tmp_path, monkeypatch, capsys):
    _, args = pfv2_setup(tmp_path, monkeypatch, [[]])
    code, lines = run(capsys, args)
    assert code == 0 and len(BootServer.boots) == 1
    assert [l.split(" ")[0] for l in lines] == ["ME_PERF", "PERF_HOST", "PERF_GPU_IDLE", "PERF_GPU_IDLE_POST",
                                                 "PERF_POINT", "PERF_REPLY", "PERF_CONTENT", "PERF_SAMPLE", "PERF_MTP",
                                                 "ME_PERF"]
    assert lines[-1] == "ME_PERF SMOKE-PASS"


def test_phase_names(monkeypatch):
    import inspect
    phases = []
    monkeypatch.setattr(me_client, "echo_phase", lambda name, secs: phases.append(name))
    monkeypatch.setattr(me_client, "wait_ready", lambda base, proc: True)
    monkeypatch.setattr(me_client, "http_json", lambda url, body=None: (200, {"data": [{"id": "m"}]}))
    monkeypatch.setattr(me_client, "MODEL", "default")
    for kw in ({}, {"phase": "server-ready-ab"}, {"phase": "server-ready-r2r"}):
        srv = me_client.Server.__new__(me_client.Server)
        srv.base, srv.proc, srv.t0 = "http://x", None, 0.0
        srv.phase = kw.get("phase", "server-ready")
        assert srv.wait_ready()
    assert phases == ["server-ready", "server-ready-ab", "server-ready-r2r"]
    assert inspect.signature(me_client.Server.__init__).parameters["phase"].default == "server-ready"


def test_check_diagnostics_without_env(monkeypatch):
    calls = []
    monkeypatch.setattr(me_client, "http_json", lambda url, body=None: calls.append(url) or (200, {}))
    srv = me_client.Server.__new__(me_client.Server)
    srv.base = "http://x"
    srv._check_diagnostics()  # a Server built without env must not raise
    assert calls == []


def test_check_diagnostics_debug_env_still_checked(monkeypatch):
    name = sorted(me_client.debug_env_names())[0]
    monkeypatch.setattr(me_client, "http_json",
                        lambda url, body=None: (200, {"diagnostics": False, "diagnostics_api": False}))
    srv = me_client.Server.__new__(me_client.Server)
    srv.base, srv.env = "http://x", {name: "1", "PATH": "x"}
    with pytest.raises(RuntimeError, match=name):
        srv._check_diagnostics()
    srv.env = {"PATH": "x"}
    srv._check_diagnostics()  # no debug-class name: no check


def _clock_setup(tmp_path, ref_mhz=2000, ideal=None):
    pd = tmp_path / "pd.json"
    d = json.loads(pd.read_text())
    d["prefill_ref_mhz"] = ref_mhz
    if ideal is not None:
        d["points"][1]["decode_bound_ideal_tok_s"] = ideal
    pd.write_text(json.dumps(d))


def test_prefill_clock_factor_normalizes_prefill_only(tmp_path, monkeypatch, capsys):
    """roofline_basis v2: prefill accepted at the measured clock (PL1 steady state of the prefill windows)."""
    import time as _t
    _, args = setup(tmp_path, monkeypatch, good_resp)
    _clock_setup(tmp_path)
    csv = tmp_path / "freq.csv"
    now = _t.time()
    csv.write_text("t,act,cur,reason_pl1,reason_pl2,temp_mC\n"
                   + "".join(f"{now - 50 + 0.1 * i:.4f},1500,1500,1,0,55000\n" for i in range(2000)))
    code, lines = run(capsys, args + ["--requests", "3", "--freq-csv", str(csv)])
    assert code == 0, lines
    clk = [l for l in lines if l.startswith("PERF_CLOCK prefill")][0]
    assert "median_mhz=1500" in clk and "ref_mhz=2000" in clk and "factor=0.7500" in clk and "power_state=PL1" in clk
    assert "busy_share=1.00 windows=3 run=" in clk, clk
    pre_vals = [(TARGET - 30) / ((2000 + 100 * i) / 1000.0) for i in range(3)]
    raw = [l for l in lines if l.startswith("PERF_RAW roofline.prefill=")][0]
    assert f"roofline.prefill={statistics.median(pre_vals)} " in raw
    pre = [l for l in lines if l.startswith("PERF_RATIO roofline.prefill=")][0]
    assert f"roofline.prefill={statistics.median(pre_vals) / 0.75} " in pre and f"base={PRE_BASE} " in pre
    dec = [l for l in lines if l.startswith("PERF_RATIO roofline.decode=")][0]
    assert f"roofline.decode={statistics.median([50.0, 51.0, 52.0])} " in dec  # decode never scaled


def test_prefill_clock_unavailable_and_penalty_warn(tmp_path, monkeypatch, capsys):
    _, args = setup(tmp_path, monkeypatch, good_resp)
    _clock_setup(tmp_path, ideal=80.0)
    pd = tmp_path / "pd.json"
    d = json.loads(pd.read_text())
    d["points"][1]["decode_bound_tok_s"] = 45.0  # measured ~51 > 45 x 1.05
    pd.write_text(json.dumps(d))
    code, lines = run(capsys, args + ["--requests", "3"])
    assert code == 0
    warn_clk = [l for l in lines if l.startswith("PERF_CLOCK_WARN prefill no-clock ")]
    assert warn_clk and "assumed factor=0.75" in warn_clk[0] and " windows=3 run=" in warn_clk[0], lines
    assert any(l.startswith("PERF_RAW roofline.prefill=") and "clock_factor=0.7500" in l for l in lines)
    warn = [l for l in lines if l.startswith("PERF_PENALTY_WARN")]
    assert warn and "penalized_bound=45.0" in warn[0] and "raw_bound=80.0" in warn[0]
    rawl = [l for l in lines if l.startswith("PERF_RAW_ROOFLINE roofline.decode=")]
    assert rawl and "raw_bound=80.0" in rawl[0] and "raw_pct=" in rawl[0], lines


def _chunk_pd(tmp_path, chunk, source):
    pd = json.loads((tmp_path / "pd.json").read_text())
    pd.update({"prefill_chunk": chunk, "prefill_chunk_source": source})
    (tmp_path / "pd.json").write_text(json.dumps(pd))


def test_prefill_chunk_must_match_the_roofline_chunk(tmp_path, monkeypatch, capsys):
    _, args = setup(tmp_path, monkeypatch, good_resp)
    _chunk_pd(tmp_path, 4096, "arg")
    code, lines = run(capsys, args + ["--requests", "1", "--prefill-chunk-size", "4096"])
    assert code == 0 and "PERF_CHUNK ok run=4096 target=4096 source=arg" in lines
    assert any(l.startswith("PERF_RATIO roofline.prefill=") for l in lines)
    code, lines = run(capsys, args + ["--requests", "1", "--prefill-chunk-size", "512"])
    assert code == 1 and any(l.startswith("PERF_CHUNK mismatch run=512 target=4096") for l in lines)
    assert not any(l.startswith("PERF_RATIO") for l in lines) and lines[-1].startswith("ME_PERF FAIL")
    code, lines = run(capsys, args + ["--requests", "1"])  # engine default against an explicit-chunk target
    assert code == 1 and any(l.startswith("PERF_CHUNK mismatch run=engine-default target=4096") for l in lines)


def test_prefill_chunk_engine_default_and_manifest(tmp_path, monkeypatch, capsys):
    _, args = setup(tmp_path, monkeypatch, good_resp)
    _chunk_pd(tmp_path, 2048, "arch-default:minicpm5")
    code, lines = run(capsys, args + ["--requests", "1"])
    assert code == 0 and "PERF_CHUNK ok run=engine-default target=2048 source=arch-default:minicpm5" in lines
    man = tmp_path / "m.json"
    m = json.loads(man.read_text())
    m["server_args"] += ["--prefill-chunk-size", "4096"]
    man.write_text(json.dumps(m))
    code, lines = run(capsys, args + ["--requests", "1"])
    assert code == 1 and any(l.startswith("PERF_CHUNK mismatch run=4096 target=2048") for l in lines)


def test_prefill_chunk_absent_in_older_basis(tmp_path, monkeypatch, capsys):
    _, args = setup(tmp_path, monkeypatch, good_resp)
    code, lines = run(capsys, args + ["--requests", "1", "--prefill-chunk-size", "512"])
    assert code == 0 and "PERF_CHUNK unavailable reason=no-prefill_chunk-in-platform-derived" in lines


# ---- H0: clock of this run's real prefill; any missing clock -> PERF_CLOCK_WARN, assumed factor 0.75 ----
class _A:
    def __init__(self, card="auto", freq_csv=None, freq_log=None):
        self.freq_card, self.freq_csv, self.freq_log = card, freq_csv, freq_log


def _recs(t0, n=3, ms=2000.0):
    return [{"valid": True, "t_send": t0 + 10 * i, "prefill_ms": ms, "prefill_tps": 4000.0, "prefill_tokens": 8000}
            for i in range(n)]


def _csv(path, t0, mhz=2000, idle_every=0, n=400):
    rows = []
    for i in range(n):
        v = 0 if idle_every and i % idle_every else mhz
        rows.append(f"{t0 + 0.1 * i:.4f},{v},{v},0,0,50000\n")
    path.write_text("t,act,cur,reason_pl1,reason_pl2,temp_mC\n" + "".join(rows))
    return path


def test_h0_auto_card_picks_the_server_device_and_refuses_an_igpu():
    igpu = {"card": 0, "bdf": "0000:00:02.0", "igpu": True, "rpn": 100.0, "rp0": 2000.0}
    b70 = {"card": 1, "bdf": "0000:03:00.0", "igpu": False, "rpn": 400.0, "rp0": 2800.0}
    procs = [(igpu, None, "c0.csv"), (b70, None, "c1.csv")]
    a = _A()
    a._all_cards = [igpu, b70]
    c, f, why = drv.pick_card(a, procs, {"0000:03:00.0": 5000, "0000:00:02.0": 0})
    assert c is b70 and f == "c1.csv" and why is None
    # A renumbered host: --freq-card 0 (the iGPU) while the server ran on the B70 -> wrong card
    a0 = _A("0")
    a0._all_cards = [igpu, b70]
    c, f, why = drv.pick_card(a0, [(igpu, None, "c0.csv")], {"0000:03:00.0": 5000})
    assert why.startswith("wrong-card:card0-not-used-by-server"), why
    c, f, why = drv.pick_card(a, procs, {"0000:00:02.0": 10})  # server on the iGPU of a dGPU platform
    assert why == "wrong-card:igpu-card0-on-dgpu-platform", why
    assert drv.pick_card(a, procs, {})[2].startswith("card-unverified")


def test_h0_every_no_clock_reason_warns_with_factor_075(tmp_path):
    import time as _t
    t0 = _t.time()
    b70 = {"card": 1, "bdf": "0000:03:00.0", "igpu": False, "rpn": 400.0, "rp0": 2800.0}
    good = _csv(tmp_path / "ok.csv", t0)
    f, line, warned = drv.prefill_clock(_A(freq_csv=str(good)), _recs(t0), 2400, b70, None, "r1")
    assert not warned and abs(f - 2000 / 2400) < 1e-9 and line.startswith("PERF_CLOCK prefill median_mhz=2000")
    assert " windows=3 run=r1 card=1 pci=0000:03:00.0 " in line, line
    cases = [
        (_A(), 2400, None, "no-clock-source"),
        (_A(freq_csv=str(good)), None, None, "no-prefill_ref_mhz-in-platform-derived"),
        (_A(freq_csv=str(tmp_path / "missing.csv")), 2400, None, "clock-read-failed:FileNotFoundError"),
        (_A(freq_csv=str(_csv(tmp_path / "idle.csv", t0, mhz=0))), 2400, None, "no-busy-samples-in-prefill-windows"),
        (_A(freq_csv=str(_csv(tmp_path / "half.csv", t0, idle_every=2))), 2400, None, "busy-share-0.50-not-above-0.5"),
        (_A(freq_csv=str(_csv(tmp_path / "hi.csv", t0, mhz=3500))), 2400, None, "clock-3500.0-outside-[400,2800]"),
        (_A(freq_csv=str(good)), 2400, "wrong-card:igpu-card0-on-dgpu-platform", "wrong-card:igpu-card0-on-dgpu"),
    ]
    for a, ref, pre, want in cases:
        f, line, warned = drv.prefill_clock(a, _recs(t0), ref, b70, pre, "r2")
        assert warned and f == 0.75, (want, line)
        assert line.startswith(f"PERF_CLOCK_WARN prefill no-clock reason={want}"), (want, line)
        assert "assumed factor=0.75" in line and " windows=3 run=r2" in line, line


def test_h0_v3_basis_scales_compute_terms_only(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("rb_t", me_client.REPO / ".laiath" / "scripts" / "roofline_basis.py")
    rb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rb)
    info = {"gemm_flops_per_token": 4e9, "lm_head_flops": 5e8, "lm_head_bytes": 5e8, "attn_flops_per_kv_pos": 3e5,
            "kv_bytes_per_pos": 4e4, "glue_bytes_per_token": 3e6, "layer_weight_bytes": 4e9}
    base = rb.prefill_bound(info, 8192, 512, 100.0, 400.0)["bound"]
    pd = tmp_path / "pd3.json"
    pd.write_text(json.dumps({"prefill_model": "v3-chunked", "prefill_model_info": info, "prefill_chunk": 512,
                              "xmx_tflops": 100.0, "bandwidth_gbps": 400.0}))
    b = drv.bound_at_clock(str(pd), 8192, 0.75, base)
    assert base * 0.75 < b < base  # glue / bandwidth terms do not slow down with the clock
    pd.write_text(json.dumps({"prefill_model": "v1-flat"}))
    assert drv.bound_at_clock(str(pd), 8192, 0.75, base) is None


# ---- WP-V: prompt mode, metric ids, no-ratio, basis, impossible, kv_pool echo, C8 idle/host lines ----
E4K, E_WIN = 2497, 64
SWEEP_TEXT = "The quick brown fox jumps over the lazy dog. " * 20
BUSY = (SIZE // 2, SIZE, "device", GPU_NAME)


def pv_setup(tmp_path, monkeypatch, make_resp=None, key="4K", ptok=E4K + 10):
    """Prompt-mode args on the shared fixtures: prompts file {key: {...}} and a full platform-derived.json."""
    def resp(i):
        return good_resp(i, usage__prompt_tokens=ptok, laiath_metrics__actual_prefill_tokens=ptok)
    calls, args = setup(tmp_path, monkeypatch, make_resp or resp)
    pf = tmp_path / "prompts.json"
    pf.write_text(json.dumps({key: {"target_tokens": 4096, "actual_content_tokens": 4000, "content": SWEEP_TEXT}}))
    pd = tmp_path / "pd_full.json"
    pd.write_text(json.dumps({"weight_bytes": 19.5e9, "profile_sha": "abc123", "points": [
        {"ctx": 8192, "kv_bytes": 123456789.0, "decode_bound_tok_s": DEC_BASE, "prefill_bound_tok_s": PRE_BASE}]}))
    i = args.index("--platform-derived")
    args[i + 1] = str(pd)
    return calls, args + ["--prompt-key", key, "--prompts-file", str(pf), "--expect-prompt-tokens", str(E4K)]


def test_prompt_mode_verbatim_header_and_window(tmp_path, monkeypatch, capsys):
    calls, args = pv_setup(tmp_path, monkeypatch)
    monkeypatch.setattr(drv, "load_words", lambda g, m: pytest.fail("load_words called in prompt mode"))
    code, lines = run(capsys, args + ["--requests", "3"])
    assert code == 0, lines
    assert "ME_PERF ctx=8192 max_ctx=8192 prompt=4K requests=3 mode=measure max_tokens=256" in lines
    assert len(calls) == 4 and {c["messages"][0]["content"] for c in calls} == {SWEEP_TEXT}
    assert lines[-1] == "ME_PERF PASS valid=3/3 graded=3"
    for ptok, valid in ((E4K, True), (E4K + E_WIN, True), (E4K - 1, False), (E4K + E_WIN + 1, False)):
        r = drv.judge(good_resp(0, usage__prompt_tokens=ptok, laiath_metrics__actual_prefill_tokens=ptok), 0,
                      MAX_TOKENS, [], window=(E4K, E4K + E_WIN))
        assert r["valid"] is valid, (ptok, r["reason"])
    _, args = pv_setup(tmp_path, monkeypatch, ptok=E4K + E_WIN + 1)
    code, lines = run(capsys, args + ["--requests", "3"])
    assert code == 1 and any(l.startswith("PERF_INVALID") and "prompt_tokens" in l for l in lines)
    assert not any(l.startswith("PERF_RATIO") for l in lines)


def test_prompt_mode_argparse_errors(tmp_path, monkeypatch, capsys):
    _, args = pv_setup(tmp_path, monkeypatch)
    i = args.index("--expect-prompt-tokens")
    j = args.index("--platform-derived")
    bad = [args[:i] + args[i + 2:],  # --prompt-key without --expect-prompt-tokens
           args + ["--fill", "100"],  # --prompt-key with --fill
           [x for x in args if x not in ("--prompt-key", "4K")],  # --expect-prompt-tokens without --prompt-key
           args[:j] + args[j + 2:],  # measure without platform-derived and without --no-ratio
           args + ["--metric", "decode"], args + ["--metric", "other=x"]]
    for argv in bad:
        with pytest.raises(SystemExit) as e:
            drv.main(argv)
        assert e.value.code == 2, argv


def test_metric_ids(tmp_path, monkeypatch, capsys):
    _, args = pv_setup(tmp_path, monkeypatch)
    _, lines = run(capsys, args + ["--requests", "3", "--metric", "decode=decode_8k", "--metric", "prefill=prefill_8k"])
    ids = [l.split("=")[0] for l in lines if l.startswith("PERF_RATIO ")]
    assert ids == ["PERF_RATIO roofline.decode_8k", "PERF_RATIO roofline.prefill_8k"]
    _, lines = run(capsys, args + ["--requests", "3", "--metric", "decode=decode_32k"])
    assert [l.split("=")[0] for l in lines if l.startswith("PERF_RATIO ")] == ["PERF_RATIO roofline.decode_32k"]
    # filler mode with a metric id is otherwise unchanged
    _, fargs = setup(tmp_path, monkeypatch, good_resp)
    code, lines = run(capsys, fargs + ["--requests", "3", "--metric", "decode=decode_32k"])
    assert code == 0 and f"ME_PERF ctx=8192 max_ctx=8192 fill={TARGET} requests=3 mode=measure max_tokens=256" in lines
    assert [l.split("=")[0] for l in lines if l.startswith("PERF_RATIO ")] == ["PERF_RATIO roofline.decode_32k"]


def test_no_ratio_reads_no_platform_derived(tmp_path, monkeypatch, capsys):
    _, args = pv_setup(tmp_path, monkeypatch)
    j = args.index("--platform-derived")
    args = args[:j] + args[j + 2:]
    code, lines = run(capsys, args + ["--requests", "3", "--no-ratio"])
    assert code == 0, lines
    assert "PERF_RATIO_SKIPPED reason=no-ratio" in lines
    assert not any(l.startswith("PERF_RATIO ") or l.startswith("PERF_BASIS") for l in lines)
    assert any(l.startswith("PERF_SPREAD") for l in lines)


def test_perf_basis_line(tmp_path, monkeypatch, capsys):
    _, args = pv_setup(tmp_path, monkeypatch)
    _, lines = run(capsys, args + ["--requests", "3"])
    want = (f"PERF_BASIS ctx=8192 weight_bytes=19500000000 kv_bytes=123456789 decode_bound={DEC_BASE} "
            f"prefill_bound={PRE_BASE} profile_sha=abc123")
    assert want in lines
    assert lines.index(want) < [i for i, l in enumerate(lines) if l.startswith("PERF_RATIO ")][0]


def fast_resp(factor):
    def resp(i):
        return good_resp(i, usage__prompt_tokens=E4K + 10, laiath_metrics__actual_prefill_tokens=E4K + 10,
                         laiath_metrics__decode_tps=DEC_BASE * factor)
    return resp


def test_perf_impossible_fails_and_suppresses_ratio(tmp_path, monkeypatch, capsys):
    _, args = pv_setup(tmp_path, monkeypatch, fast_resp(1.06))
    code, lines = run(capsys, args + ["--requests", "3"])
    assert code == 1
    imp = [l for l in lines if l.startswith("PERF_IMPOSSIBLE")]
    assert imp == [f"PERF_IMPOSSIBLE metric=decode median={DEC_BASE * 1.06} bound={DEC_BASE} tol=0.05"]
    assert not any(l.startswith("PERF_RATIO") for l in lines)
    assert lines[-1] == "ME_PERF FAIL valid=3/3 graded=3"
    _, args = pv_setup(tmp_path, monkeypatch, fast_resp(1.04))  # inside bound x (1 + tol)
    code, lines = run(capsys, args + ["--requests", "3"])
    assert code == 0 and not any(l.startswith("PERF_IMPOSSIBLE") for l in lines)
    _, args = pv_setup(tmp_path, monkeypatch, fast_resp(1.06))  # --bound-tol is a tunable
    code, lines = run(capsys, args + ["--requests", "3", "--bound-tol", "0.1"])
    assert code == 0 and any(l.startswith("PERF_RATIO roofline.decode=") for l in lines)


def test_spread_is_never_the_verdict(tmp_path, monkeypatch, capsys):
    def wild(i):
        return good_resp(i, usage__prompt_tokens=E4K + 10, laiath_metrics__actual_prefill_tokens=E4K + 10,
                         laiath_metrics__decode_tps=10.0 * (1 + 5 * i))
    _, args = pv_setup(tmp_path, monkeypatch, wild)
    code, lines = run(capsys, args + ["--requests", "3"])
    assert code == 0 and any(l.startswith("PERF_SPREAD") for l in lines)
    assert lines[-1] == "ME_PERF PASS valid=3/3 graded=3"


def test_kv_pool_echo(tmp_path, monkeypatch, capsys):
    _, args = pfv2_setup(tmp_path, monkeypatch, [["[kv_pool] pool_blocks=1032 block_bytes=1638400 kv_mb=1612",
                                                  "[kv_pool] arch=q blocks=1 block_bytes=2 total_bytes=3",
                                                  "[other] x"]])
    code, lines = run(capsys, args)
    assert code == 0
    assert "[kv_pool] pool_blocks=1032 block_bytes=1638400 kv_mb=1612" in lines
    assert "[kv_pool] arch=q blocks=1 block_bytes=2 total_bytes=3" in lines
    assert "[other] x" not in lines


def test_host_idle_lines_order_and_once(tmp_path, monkeypatch, capsys):
    _, args = pfv2_setup(tmp_path, monkeypatch, [[]])
    monkeypatch.setattr(drv, "host_pci", lambda: "0000:04:00.0")
    monkeypatch.setattr(drv.socket, "gethostname", lambda: "box1")
    code, lines = run(capsys, args)
    assert code == 0
    assert [l.split(" ")[0] for l in lines].count("PERF_HOST") == 1
    assert lines[1] == f"PERF_HOST host=box1 device={GPU_NAME} pci=0000:04:00.0"
    assert lines[2] == f"PERF_GPU_IDLE free={SIZE} total={SIZE} loc=device wait_s=0.0 ok=1 machine_total=unknown"
    assert lines[3] == f"PERF_GPU_IDLE_POST free={SIZE} total={SIZE} loc=device wait_s=0.0 ok=1 machine_total=unknown"


def test_pci_by_device_number(monkeypatch):
    rdev = (226 << 8) | 129
    seen = []

    def real(path):
        seen.append(path)
        return "/sys/devices/pci0000:00/0000:00:01.0/0000:04:00.0"
    monkeypatch.setattr(drv.glob, "glob", lambda pat: ["/dev/dri/renderD129"])
    monkeypatch.setattr(drv.os, "stat", lambda node: type("St", (), {"st_rdev": rdev}))
    monkeypatch.setattr(drv.os, "major", lambda r: r >> 8, raising=False)
    monkeypatch.setattr(drv.os, "minor", lambda r: r & 0xFF, raising=False)
    monkeypatch.setattr(drv.os.path, "realpath", real)
    assert drv.host_pci() == "0000:04:00.0"
    assert seen == ["/sys/dev/char/226:129/device"]
    monkeypatch.setattr(drv.glob, "glob", lambda pat: [])
    assert drv.host_pci() == "unknown"

    def boom(node):
        raise OSError("x")
    monkeypatch.setattr(drv.glob, "glob", lambda pat: ["/dev/dri/renderD129"])
    monkeypatch.setattr(drv.os, "stat", boom)
    assert drv.host_pci() == "unknown"


def test_gpu_probe_parsing(monkeypatch):
    class P:
        def __init__(self, rc, out):
            self.returncode, self.stdout = rc, out

    def with_out(rc, out):
        monkeypatch.setattr(drv.subprocess, "run", lambda *a, **k: P(rc, out))
        return drv.gpu_probe()
    hw = f"HW 0 name {GPU_NAME}\nHW 0 model x\n"
    monkeypatch.setattr(drv, "host_reclaimable_bytes", lambda: 7)
    assert with_out(0, "MEM 0 loc=device free=5 size=9\n" + hw) == (5, 9, "device", GPU_NAME, False, None)
    assert with_out(0, "MEM 0 loc=system free=5 size=9\n" + hw)[5] == 7
    assert with_out(0, "MEM 0 loc=device free=5 size=9\n")[3] == "unknown"
    assert with_out(0, "MEM 0 loc=system free=5 size=9\n")[2] == "system"
    assert with_out(0, "MEM 0 loc=system free=5 size=9\n" + hw)[4] is False
    assert with_out(0, "MEM 0 loc=system free=5 size=9\n" + hw + "HW 0 integrated 1\n")[4] is True
    assert with_out(0, "MEM 0 loc=system free=5 size=9\n" + hw + "HW 0 integrated 0\n")[4] is False
    assert with_out(0, "MEM 1 loc=system free=5 size=9\nHW 0 integrated 1\n")[4] is False
    assert with_out(0, "MEM 1 loc=system free=5 size=9\nHW 1 integrated 1\n")[4] is True
    assert with_out(0, "MEM 0 loc=device free=1 size=4\nMEM 1 loc=device free=2 size=4\n") is None
    assert with_out(1, "MEM-ERR 0 boom\n") is None
    assert with_out(0, "MEM-ERR 0 boom\n") is None


MASK_HW = ["HW - drv0.gpu0 aa11", "HW 0 uuid 9900", "HW 1 uuid aa11", "HW 0 name CardZero", "HW 1 name CardOne",
           "HW 1 integrated 1"]
MASK_MEM = ["MEM 0 loc=device free=1 size=4", "MEM 1 loc=system free=2 size=4"]


def test_masked_mem_line_selection():
    f = me_client.masked_mem_line
    assert f(["MEM 0 loc=device free=1 size=4"]) == "MEM 0 loc=device free=1 size=4"
    assert f(MASK_MEM + MASK_HW) == MASK_MEM[1]
    assert f(MASK_MEM + MASK_HW + ["HW - drv0.gpu1 9900"], selector="") is None  # two core uuids, no selector
    assert f(MASK_MEM + ["HW - drv0.gpu0 zz", "HW 0 uuid 9900", "HW 1 uuid aa11"]) is None  # no match
    assert f(MASK_MEM[:1] + ["MEM-ERR 1 x"] + MASK_HW) is None  # matched index has no MEM line
    assert f(MASK_MEM) is None  # no core uuid


# Raw `gpu_free_mem.py --hw` lines of a two-card box (Sysman order differs from the core order; pci 66 = core gpu1).
TWO_CARD = ["MEM 0 loc=device free=34004860928 size=34242297856", "MEM 1 loc=device free=11000000000 size=34242297856",
            "HW 0 uuid 868023e2000000006600000000000000", "HW 1 uuid 868023e2000000001700000000000000",
            "HW - drv0.api 1.14", "HW - drv0.gpu0 868023e2000000001700000000000000",
            "HW - drv0.gpu1 868023e2000000006600000000000000"]


def test_masked_mem_line_oneapi_selector(monkeypatch):
    f = me_client.masked_mem_line
    assert f(TWO_CARD, selector="level_zero:1") == TWO_CARD[0]  # core gpu1 -> Sysman 0 (the target card)
    assert f(TWO_CARD, selector="level_zero:0") == TWO_CARD[1]  # core gpu0 -> Sysman 1 (the other card)
    for sel in ("", "level_zero:2", "level_zero:*", "level_zero:gpu", "opencl:1", "level_zero:0,1"):
        assert f(TWO_CARD, selector=sel) is None, sel  # no selector or not one level_zero index: no guess
    assert f(TWO_CARD + ["HW-ERR - drv0.gpu2 boom"], selector="level_zero:1") is None  # core walk incomplete
    assert f(TWO_CARD[:5] + ["HW - drv1.gpu0 868023e2000000001700000000000000", TWO_CARD[6]],
             selector="level_zero:1") is None  # two drivers: index not well defined
    monkeypatch.setenv("ONEAPI_DEVICE_SELECTOR", "level_zero:1")
    assert f(TWO_CARD) == TWO_CARD[0]  # default: the env value
    assert me_client.selected_mem_line(0, "\n".join(TWO_CARD) + "\n") == TWO_CARD[0]
    monkeypatch.delenv("ONEAPI_DEVICE_SELECTOR")
    assert f(TWO_CARD) is None


def test_masked_gpu_free_bytes_and_probe(monkeypatch):
    class P:
        def __init__(self, rc, out):
            self.returncode, self.stdout = rc, out

    def run_with(rc, lines):
        out = "\n".join(lines) + "\n"
        monkeypatch.setattr(me_client.subprocess, "run", lambda *a, **k: P(rc, out))
        monkeypatch.setattr(drv.subprocess, "run", lambda *a, **k: P(rc, out))
    monkeypatch.setattr(drv, "host_reclaimable_bytes", lambda: None)
    run_with(0, MASK_MEM + MASK_HW)
    assert me_client.gpu_free_bytes() == 2
    assert drv.gpu_probe() == (2, 4, "system", "CardOne", True, None)
    run_with(1, MASK_MEM[:1] + ["MEM-ERR 1 boom"] + MASK_HW)  # error on the matched card
    assert me_client.gpu_free_bytes() is None and drv.gpu_probe() is None
    run_with(1, MASK_MEM[1:] + ["MEM-ERR 0 boom"] + MASK_HW)  # error on the unmasked card only
    assert me_client.gpu_free_bytes() == 2 and drv.gpu_probe()[3] == "CardOne"
    run_with(1, MASK_MEM + MASK_HW)  # exit 1 with no MEM-ERR line: failed read
    assert me_client.gpu_free_bytes() is None
    run_with(1, ["MEM 0 loc=device free=1 size=4", "MEM-ERR - OSError: x"])  # script-level error: no card index
    assert me_client.gpu_free_bytes() is None and drv.gpu_probe() is None
    run_with(1, MASK_MEM + MASK_HW + ["MEM-ERR - OSError: x"])  # script-level error after a full walk
    assert me_client.gpu_free_bytes() is None and drv.gpu_probe() is None


def test_idle_ok_margin_and_loc():
    assert drv.idle_ok(100, 100, "device", 0) and not drv.idle_ok(99, 100, "device", 0)
    assert drv.idle_ok(99, 100, "device", 1) and not drv.idle_ok(98, 100, "device", 1)
    assert not drv.idle_ok(100, 100, "system", 0) and not drv.idle_ok(-1, -1, "unknown", 0)
    assert drv.idle_ok(100, 100, "system", 0, True) and not drv.idle_ok(99, 100, "system", 0, True)


def test_uma_busy_is_infra(tmp_path, monkeypatch, capsys):
    _, args = pfv2_setup(tmp_path, monkeypatch, [[]])
    margin = 268435456
    monkeypatch.setattr(drv, "gpu_probe", lambda: (SIZE - 2 * margin, SIZE, "system", GPU_NAME, True))
    code, lines = run(capsys, args + ["--idle-wait-s", "0"])
    assert code == 75 and BootServer.boots == []
    assert lines[-1].startswith("INFRA gpu-busy")
    assert not any(l == "ME_PERF FAIL gpu-not-idle" for l in lines)


def test_uma_idle_boots(tmp_path, monkeypatch, capsys):
    _, args = pfv2_setup(tmp_path, monkeypatch, [[]])
    monkeypatch.setattr(drv, "gpu_probe", lambda: (SIZE, SIZE, "system", GPU_NAME, True))
    code, lines = run(capsys, args + ["--idle-wait-s", "0"])
    assert code == 0, lines
    assert f"PERF_GPU_IDLE free={SIZE} total={SIZE} loc=system wait_s=0.0 ok=1 machine_total=unknown" in lines
    assert len(BootServer.boots) == 1 and lines[-1] == "ME_PERF SMOKE-PASS"
    # margin leg: a 1 GiB deficit passes only with a 1 GiB margin
    _, args = pfv2_setup(tmp_path, monkeypatch, [[]])
    monkeypatch.setattr(drv, "gpu_probe", lambda: (SIZE - 2**30, SIZE, "system", GPU_NAME, True))
    code, lines = run(capsys, args + ["--idle-wait-s", "0", "--idle-margin-bytes", "1073741824"])
    assert code == 0, lines
    assert f"PERF_GPU_IDLE free={SIZE - 2**30} total={SIZE} loc=system wait_s=0.0 ok=1 machine_total=unknown" in lines
    assert len(BootServer.boots) == 1
    _, args = pfv2_setup(tmp_path, monkeypatch, [[]])
    monkeypatch.setattr(drv, "gpu_probe", lambda: (SIZE - 2**30, SIZE, "system", GPU_NAME, True))
    code, lines = run(capsys, args + ["--idle-wait-s", "0"])
    assert code == 75 and lines[-1].startswith("INFRA gpu-busy") and BootServer.boots == []


def test_idle_ok_want_loc_table():
    assert drv.idle_ok(100, 100, "system", 0, want_loc="system")
    assert not drv.idle_ok(100, 100, "system", 0, want_loc="device")
    assert drv.idle_ok(100, 100, "device", 0, want_loc="device")
    assert not drv.idle_ok(50, 100, "system", 0, want_loc="system")
    assert not drv.idle_ok(100, 100, "device", 0, want_loc="system")


def test_idle_loc_system_proceeds_default_fails(tmp_path, monkeypatch, capsys):
    _, args = pfv2_setup(tmp_path, monkeypatch, [[]])
    monkeypatch.setattr(drv, "gpu_probe", lambda: (SIZE, SIZE, "system", GPU_NAME))
    code, lines = run(capsys, args + ["--idle-wait-s", "0", "--idle-loc", "system"])
    assert code == 0, lines
    assert f"PERF_GPU_IDLE free={SIZE} total={SIZE} loc=system wait_s=0.0 ok=1 machine_total=unknown" in lines
    assert "ME_PERF FAIL gpu-not-idle" not in lines
    code, lines = run(capsys, args + ["--idle-wait-s", "0"])
    assert code == 1 and lines[-1] == "ME_PERF FAIL gpu-not-idle"


def test_idle_margin_flag_changes_boundary(tmp_path, monkeypatch, capsys):
    _, args = pfv2_setup(tmp_path, monkeypatch, [[]])
    monkeypatch.setattr(drv, "gpu_probe", lambda: (SIZE - 1000, SIZE, "device", GPU_NAME))
    code, lines = run(capsys, args + ["--idle-wait-s", "0", "--idle-margin-bytes", "999"])
    assert code == 75 and lines[-1].startswith("INFRA gpu-busy")
    code, lines = run(capsys, args + ["--idle-wait-s", "0", "--idle-margin-bytes", "1000"])
    assert code == 0 and f"PERF_GPU_IDLE free={SIZE - 1000} total={SIZE} loc=device wait_s=0.0 ok=1 machine_total=unknown" in lines


def test_busy_pre_is_infra_and_server_never_starts(tmp_path, monkeypatch, capsys):
    _, args = pfv2_setup(tmp_path, monkeypatch, [[]])
    monkeypatch.setattr(drv, "gpu_probe", lambda: BUSY)
    sleeps = []
    monkeypatch.setattr(drv, "_sleep", sleeps.append)
    clock = iter(float(x) for x in range(1000))
    monkeypatch.setattr(drv, "_now", lambda: next(clock))
    code, lines = run(capsys, args + ["--idle-wait-s", "3"])
    assert code == 75 and BootServer.boots == []
    assert lines[-1] == f"INFRA gpu-busy free={SIZE // 2} total={SIZE} wait_s=3.0"
    assert f"PERF_GPU_IDLE free={SIZE // 2} total={SIZE} loc=device wait_s=3.0 ok=0 machine_total=unknown" in lines
    assert not any(l.startswith("PERF_GPU_IDLE_POST") or l.startswith("PERF_POINT") for l in lines)
    assert sleeps == [1.0, 1.0]


@pytest.mark.parametrize("reading,idle", [
    (None, "PERF_GPU_IDLE free=-1 total=-1 loc=unknown wait_s=0.0 ok=0 machine_total=unknown"),
    ((SIZE, SIZE, "system", "unknown"), f"PERF_GPU_IDLE free={SIZE} total={SIZE} loc=system wait_s=0.0 ok=0 machine_total=unknown")])
def test_unreadable_or_system_pre_fails_not_infra(tmp_path, monkeypatch, capsys, reading, idle):
    _, args = pfv2_setup(tmp_path, monkeypatch, [[]])
    monkeypatch.setattr(drv, "gpu_probe", lambda: reading)
    code, lines = run(capsys, args + ["--idle-wait-s", "0"])
    assert code == 1 and BootServer.boots == []
    assert idle in lines and lines[-1] == "ME_PERF FAIL gpu-not-idle"
    assert not any(l.startswith("INFRA") for l in lines)


def fake_clock(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(drv, "_sleep", lambda s: now.__setitem__(0, now[0] + s))
    monkeypatch.setattr(drv, "_now", lambda: now[0])


def test_poll_turns_ok_on_third_read_pre_and_post(tmp_path, monkeypatch, capsys):
    _, args = pfv2_setup(tmp_path, monkeypatch, [[]])
    fake_clock(monkeypatch)
    seq = iter([BUSY, BUSY, IDLE, BUSY, BUSY, IDLE])
    monkeypatch.setattr(drv, "gpu_probe", lambda: next(seq))
    code, lines = run(capsys, args)
    assert code == 0, lines
    assert f"PERF_GPU_IDLE free={SIZE} total={SIZE} loc=device wait_s=2.0 ok=1 machine_total=unknown" in lines
    assert f"PERF_GPU_IDLE_POST free={SIZE} total={SIZE} loc=device wait_s=2.0 ok=1 machine_total=unknown" in lines
    assert lines[-1] == "ME_PERF SMOKE-PASS"


def test_poll_never_ok_after_window_prints_last_reading(tmp_path, monkeypatch, capsys):
    _, args = pfv2_setup(tmp_path, monkeypatch, [[]])
    fake_clock(monkeypatch)
    reads = []

    def probe():
        reads.append(1)
        return (SIZE - 10 * len(reads) * 2**20, SIZE, "device", GPU_NAME)
    monkeypatch.setattr(drv, "gpu_probe", probe)
    code, lines = run(capsys, args + ["--idle-wait-s", "5", "--idle-poll-s", "2.5", "--idle-margin-bytes", "1"])
    assert code == 75 and len(reads) == 3
    assert f"PERF_GPU_IDLE free={SIZE - 30 * 2**20} total={SIZE} loc=device wait_s=5.0 ok=0 machine_total=unknown" in lines


def test_post_not_idle_fails_and_suppresses_ratio(tmp_path, monkeypatch, capsys):
    _, args = pv_setup(tmp_path, monkeypatch)
    seq = iter([IDLE, BUSY])
    monkeypatch.setattr(drv, "gpu_probe", lambda: next(seq))
    code, lines = run(capsys, args + ["--requests", "3", "--idle-wait-s", "0"])
    assert code == 1
    assert f"PERF_GPU_IDLE_POST free={SIZE // 2} total={SIZE} loc=device wait_s=0.0 ok=0 machine_total=unknown" in lines
    assert not any(l.startswith("PERF_RATIO") or l.startswith("INFRA") for l in lines)
    assert lines[-1] == "ME_PERF FAIL valid=3/3 graded=3"
    _, args = pfv2_setup(tmp_path, monkeypatch, [[]])
    seq = iter([IDLE, BUSY])
    monkeypatch.setattr(drv, "gpu_probe", lambda: next(seq))
    code, lines = run(capsys, args + ["--idle-wait-s", "0"])
    assert code == 1 and lines[-1] == "ME_PERF SMOKE-FAIL" and "ME_PERF SMOKE-PASS" not in lines


def test_thinking_body_off_and_default(monkeypatch):
    bodies = []

    def fake_http(url, body=None):
        bodies.append(body)
        return 200, good_resp(0)
    monkeypatch.setattr(me_client, "http_json", fake_http)
    words = [f"w{i}" for i in range(50)]
    drv.request("http://fake", words, TARGET, MAX_TOKENS, 1, ["<eos>"])
    drv.request("http://fake", words, TARGET, MAX_TOKENS, 1, ["<eos>"], None, "off")
    drv.request("http://fake", words, TARGET, MAX_TOKENS, 1, ["<eos>"], None, "default")
    assert bodies[0]["thinking"] is False and bodies[1]["thinking"] is False
    assert "thinking" not in bodies[2]


def test_thinking_body_ab_boot_same_value(tmp_path, monkeypatch, capsys):
    reqs, args = pfv2_setup(tmp_path, monkeypatch, [["[other] x"]])
    code, lines = run(capsys, args + ["--ab-env", "LAIATH_X=1", "--thinking", "default"])
    assert code == 0, lines
    assert len(reqs) == 2 and all("thinking" not in b for b in reqs)
    reqs, args = pfv2_setup(tmp_path, monkeypatch, [["[other] x"]])
    code, lines = run(capsys, args + ["--ab-env", "LAIATH_X=1"])
    assert code == 0 and len(reqs) == 2 and all(b["thinking"] is False for b in reqs)


def test_prompt_slack_echo_only_with_opt_in(tmp_path, monkeypatch, capsys):
    _, args = pfv2_setup(tmp_path, monkeypatch, [[]])
    code, lines = run(capsys, args)
    assert code == 0 and not any(l.startswith("PERF_REQ") for l in lines)
    code, lines = run(capsys, args + ["--thinking", "default", "--prompt-slack", "64"])
    assert code == 0, lines
    i = [k for k, l in enumerate(lines) if l.startswith("ME_PERF ctx=")][0]
    assert lines[i + 1] == "PERF_REQ thinking=default prompt_slack=64"


def test_prompt_slack_echo_argparse_errors(tmp_path, monkeypatch, capsys):
    _, args = pfv2_setup(tmp_path, monkeypatch, [[]])
    for extra in (["--prompt-slack", "-1"], ["--prompt-slack", "300"]):
        with pytest.raises(SystemExit) as e:
            drv.main(args + extra)
        assert e.value.code == 2
    capsys.readouterr()


def _judge_resp(ptok, content="reply", reasoning=None):
    r = good_resp(0, usage__prompt_tokens=ptok, usage__completion_tokens=64,
                  laiath_metrics__actual_prefill_tokens=ptok)
    r["choices"][0]["message"]["content"] = content
    if reasoning is not None:
        r["choices"][0]["message"]["reasoning_content"] = reasoning
    return r


def test_judge_slack_window():
    resp = _judge_resp(TARGET + 2)
    assert not drv.judge(resp, TARGET, 64, ["<eos>"])["valid"]
    assert drv.judge(resp, TARGET, 64, ["<eos>"], (drv.MIN_PROMPT_FRAC * TARGET, TARGET + 64))["valid"]


def test_judge_slack_request_widens_fill_window(monkeypatch):
    monkeypatch.setattr(me_client, "http_json", lambda url, body=None: (200, _judge_resp(TARGET + 2)))
    words = [f"w{i}" for i in range(50)]
    assert not drv.request("http://fake", words, TARGET, 64, 1, ["<eos>"])["valid"]
    assert drv.request("http://fake", words, TARGET, 64, 1, ["<eos>"], None, "off", 64)["valid"]


def test_judge_slack_reasoning_only_reply_is_valid():
    resp = _judge_resp(TARGET - 30, content="", reasoning="thinking about it " + " ".join(f"w{j}" for j in range(40)))
    rec = drv.judge(resp, TARGET, 64, ["<eos>"])
    assert rec["valid"], rec["reason"]


def _post_probe(monkeypatch, post):
    calls = []
    seq = iter([IDLE_SYS, post])

    def probe():
        calls.append(1)
        return next(seq, post)
    monkeypatch.setattr(drv, "gpu_probe", probe)
    return calls


IDLE_SYS = (SIZE, SIZE, "system", GPU_NAME)


def test_idle_post_system_is_one_read_and_excluded(tmp_path, monkeypatch, capsys):
    _, args = pfv2_setup(tmp_path, monkeypatch, [[]])
    calls = _post_probe(monkeypatch, (SIZE // 2, SIZE, "system", GPU_NAME))
    fake_clock(monkeypatch)
    code, lines = run(capsys, args + ["--idle-loc", "system"])
    assert code == 0 and lines[-1] == "ME_PERF SMOKE-PASS", lines
    assert len(calls) == 2
    assert f"PERF_GPU_IDLE_POST free={SIZE // 2} total={SIZE} loc=system wait_s=0.0 ok=0 machine_total=unknown" in lines
    assert "PERF_IDLE_POST verdict=excluded loc=system" in lines


def test_idle_post_system_device_keeps_poll_and_fails(tmp_path, monkeypatch, capsys):
    _, args = pfv2_setup(tmp_path, monkeypatch, [[]])
    calls = []
    seq = iter([IDLE])

    def probe():
        calls.append(1)
        return next(seq, (SIZE // 2, SIZE, "device", GPU_NAME))
    monkeypatch.setattr(drv, "gpu_probe", probe)
    fake_clock(monkeypatch)
    code, lines = run(capsys, args + ["--idle-wait-s", "3"])
    assert code == 1 and lines[-1] == "ME_PERF SMOKE-FAIL"
    assert len(calls) > 2
    assert not any(l.startswith("PERF_IDLE_POST") for l in lines)


def test_echo_last_prints_last_match_after_post_idle(tmp_path, monkeypatch, capsys):
    snaps = [["EXPERT-POOL a misses=1", "[other] x", "EXPERT-POOL b misses=2"]]
    _, args = pfv2_setup(tmp_path, monkeypatch, snaps)
    code, lines = run(capsys, args + ["--echo-last", "EXPERT-POOL"])
    assert code == 0, lines
    k = [i for i, l in enumerate(lines) if l.startswith("PERF_GPU_IDLE_POST")][0]
    assert lines[k + 1] == "PERF_SERVER_LAST EXPERT-POOL b misses=2"
    code, lines = run(capsys, args + ["--echo-last", "NOPE"])
    assert not any(l.startswith("PERF_SERVER_LAST") for l in lines)
    code, lines = run(capsys, args)
    assert not any(l.startswith("PERF_SERVER_LAST") for l in lines)


WORDS50 = [f"w{i}" for i in range(50)]


def _rid(body):
    return body["execution_plan"]["lineage"]["request_id"]


def test_seeds_measured_prompts_ids_and_echo(tmp_path, monkeypatch, capsys):
    calls, args = setup(tmp_path, monkeypatch, good_resp)
    code, lines = run(capsys, args + ["--requests", "3", "--seeds", "1,3,1"])
    assert code == 0, lines
    assert [_rid(b) for b in calls] == ["perf0", "perf1", "perf2", "perf3"]
    got = [b["messages"][0]["content"] for b in calls]
    assert got == [drv.build_prompt(WORDS50, TARGET, s) for s in (0, 1, 3, 1)]
    i = [k for k, l in enumerate(lines) if l.startswith("ME_PERF ctx=")][0]
    assert lines[i + 1] == "PERF_SEEDS seeds=1,3,1"
    assert [l for l in lines if l.startswith("PERF_POINT")]
    code, lines = run(capsys, args + ["--requests", "3", "--seeds", "1,3,1", "--thinking", "default"])
    assert code == 0, lines
    i = [k for k, l in enumerate(lines) if l.startswith("PERF_REQ")][0]
    assert lines[i + 1] == "PERF_SEEDS seeds=1,3,1"


def test_seeds_default_body_list_unchanged(tmp_path, monkeypatch, capsys):
    calls, args = setup(tmp_path, monkeypatch, good_resp)
    code, lines = run(capsys, args + ["--requests", "3"])
    assert code == 0, lines
    assert [_rid(b) for b in calls] == ["perf0", "perf1", "perf2", "perf3"]
    assert [b["messages"][0]["content"] for b in calls] == [drv.build_prompt(WORDS50, TARGET, s) for s in range(4)]
    assert not any(l.startswith("PERF_SEEDS") for l in lines)


def test_seeds_default_ab_boot_body_is_seed_one(tmp_path, monkeypatch, capsys):
    reqs, args = pfv2_setup(tmp_path, monkeypatch, [["[other] x"]])
    code, lines = run(capsys, args + ["--ab-env", "LAIATH_X=1"])
    assert code == 0, lines
    assert len(reqs) == 2
    assert [_rid(b) for b in reqs] == ["perf1", "perf1"]
    assert all(b["messages"][0]["content"] == drv.build_prompt(WORDS50, drv.fill_target(MAX_CTX, 64), 1)
               for b in reqs)
    assert not any(l.startswith("PERF_SEEDS") for l in lines)


@pytest.mark.parametrize("extra", [
    ["--requests", "3", "--seeds", "1,3"],
    ["--requests", "3", "--seeds", "0,1,2"],
    ["--requests", "3", "--seeds", "x,1,2"],
    ["--requests", "1", "--seeds", "1", "--ab-env", "LAIATH_X=1", "--smoke"],
])
def test_seeds_argparse_errors(tmp_path, monkeypatch, capsys, extra):
    _, args = setup(tmp_path, monkeypatch, good_resp)
    with pytest.raises(SystemExit) as e:
        drv.main(args + extra)
    assert e.value.code == 2
    capsys.readouterr()


def test_seeds_with_prompt_key_is_an_error(tmp_path, monkeypatch, capsys):
    _, args = pv_setup(tmp_path, monkeypatch)
    with pytest.raises(SystemExit) as e:
        drv.main(args + ["--seeds", "1"])
    assert e.value.code == 2
    capsys.readouterr()


# ---- WP-RADIX: --radix on|off (plan.md 6.1 C-RADIX, C-RADIX-COUNT, 6.3 C-REQ-ECHO) ----
RCAP = "INKLING2-RADIX-CAPTURE seq=1 stored=1 reason=ok"
COLD = "INKLING2-RADIX route=cold reason=no_snapshot seq=1"
HIT = "INKLING2-RADIX route=hit seq=1"
DISABLED = "INKLING2-RADIX route=cold reason=disabled seq=1"


def _radix_measure(tmp_path, monkeypatch, capsys, snap, extra=()):
    """Measure run (3 requests + warm-up = 4 server requests) with a given server log snapshot."""
    calls, args = setup(tmp_path, monkeypatch, good_resp)
    BootServer.boots, BootServer.snaps, BootServer.ab_down = [], [snap], False
    monkeypatch.setattr(me_client, "Server", BootServer)
    code, lines = run(capsys, args + ["--requests", "3", "--radix", "on", *extra])
    return calls, code, lines


def test_radix_request_body_on_and_off(monkeypatch):
    bodies = []

    def fake_http(url, body=None):
        bodies.append(body)
        return 200, good_resp(0)
    monkeypatch.setattr(me_client, "http_json", fake_http)
    words = [f"w{i}" for i in range(50)]
    drv.request("http://fake", words, TARGET, MAX_TOKENS, 1, ["<eos>"])
    drv.request("http://fake", words, TARGET, MAX_TOKENS, 1, ["<eos>"], radix="off")
    drv.request("http://fake", words, TARGET, MAX_TOKENS, 1, ["<eos>"], radix="on")
    assert bodies[0]["extras"] == {"engine.disable_radix": "1"} and bodies[1] == bodies[0]
    assert "extras" not in bodies[2]
    assert {k for k in bodies[2]} == {k for k in bodies[0]} - {"extras"}


def test_radix_on_run_sends_no_extras_and_echoes(tmp_path, monkeypatch, capsys):
    calls, code, lines = _radix_measure(tmp_path, monkeypatch, capsys, [COLD, RCAP] * 4,
                                        ["--thinking", "off", "--prompt-slack", "0"])
    assert code == 0, lines
    assert len(calls) == 4 and all("extras" not in b for b in calls)
    i = [k for k, l in enumerate(lines) if l.startswith("ME_PERF ctx=")][0]
    assert lines[i + 1].startswith("PERF_REQ thinking=off prompt_slack=0") and lines[i + 1].endswith(" radix=on")
    assert lines[i + 1] == "PERF_REQ thinking=off prompt_slack=0 radix=on"


def test_radix_off_echo_forms_unchanged(tmp_path, monkeypatch, capsys):
    _, args = pfv2_setup(tmp_path, monkeypatch, [[]])
    code, lines = run(capsys, args + ["--radix", "off", "--thinking", "default", "--prompt-slack", "64"])
    assert code == 0, lines
    assert "PERF_REQ thinking=default prompt_slack=64" in lines
    assert not any(l.startswith("PERF_RADIX_COUNT") or " radix=on" in l for l in lines)
    code, lines = run(capsys, args)
    assert code == 0 and not any(l.startswith("PERF_REQ") for l in lines)


def test_radix_on_default_thinking_echo_with_slack(tmp_path, monkeypatch, capsys):
    calls, code, lines = _radix_measure(tmp_path, monkeypatch, capsys, [COLD, RCAP] * 4,
                                        ["--thinking", "default", "--prompt-slack", "64"])
    assert code == 0, lines
    assert "PERF_REQ thinking=default prompt_slack=64 radix=on" in lines


def test_radix_argparse_refusals(tmp_path, monkeypatch, capsys):
    calls, args = setup(tmp_path, monkeypatch, good_resp)
    with pytest.raises(SystemExit) as e:
        drv.main(args + ["--requests", "3", "--radix", "on", "--seeds", "1,3,1"])
    assert e.value.code == 2
    assert "--radix on needs distinct --seeds" in capsys.readouterr().err
    # distinct seeds are accepted
    BootServer.boots, BootServer.snaps, BootServer.ab_down = [], [[COLD, RCAP] * 4], False
    monkeypatch.setattr(me_client, "Server", BootServer)
    code, lines = run(capsys, args + ["--requests", "3", "--radix", "on", "--seeds", "1,3,4"])
    assert code == 0, lines
    _, pargs = pv_setup(tmp_path, monkeypatch)
    with pytest.raises(SystemExit) as e:
        drv.main(pargs + ["--radix", "on"])  # no --seeds
    assert e.value.code == 2
    assert "--radix on does not apply with --prompt-key" in capsys.readouterr().err
    with pytest.raises(SystemExit) as e:
        drv.main(pargs + ["--radix", "bogus"])
    assert e.value.code == 2
    capsys.readouterr()


def test_radix_check_lines_capture_pair(capsys):
    import types
    a = types.SimpleNamespace(arm_check=["INKLING2-RADIX-CAPTURE|INKLING2-RADIX route=hit"], prefill_floor=None)
    assert drv.check_lines(a, [RCAP, COLD], [], None) is True
    assert drv.check_lines(a, [RCAP, COLD, HIT], [], None) is False
    assert drv.check_lines(a, [COLD], [], None) is False
    capsys.readouterr()


def test_radix_count_ok_and_fail_verdicts(tmp_path, monkeypatch, capsys):
    cases = [
        ([COLD, RCAP] * 4, 0, "capture_ok=4 cold=4 hit=0 disabled=0 expect=4 verdict=ok"),
        ([COLD, RCAP] + [COLD] * 3, 1, "capture_ok=1 cold=4 hit=0 disabled=0 expect=4 verdict=FAIL"),  # warm-up only
        ([COLD, RCAP] * 3 + [DISABLED, RCAP], 1, "capture_ok=3 cold=3 hit=0 disabled=1 expect=4 verdict=FAIL"),
        ([COLD, RCAP] * 4 + [HIT], 1, "capture_ok=4 cold=4 hit=1 disabled=0 expect=4 verdict=FAIL"),
    ]
    for snap, want_code, want in cases:
        _, code, lines = _radix_measure(tmp_path, monkeypatch, capsys, snap)
        assert f"PERF_RADIX_COUNT {want}" in lines, (want, lines)
        assert code == want_code
    # no_match counts as cold; a capture line without stored=1 is not a capture
    line, ok = drv.radix_count([COLD, RCAP, "INKLING2-RADIX route=cold reason=no_match seq=2",
                                "INKLING2-RADIX-CAPTURE seq=2 stored=0 reason=full"], 2)
    assert not ok and line.startswith("PERF_RADIX_COUNT capture_ok=1 cold=2 ")


def test_radix_count_smoke_expects_one_and_off_prints_none(tmp_path, monkeypatch, capsys):
    _, args = pfv2_setup(tmp_path, monkeypatch, [[COLD, RCAP]])
    code, lines = run(capsys, args + ["--radix", "on"])
    assert code == 0, lines
    assert "PERF_RADIX_COUNT capture_ok=1 cold=1 hit=0 disabled=0 expect=1 verdict=ok" in lines
    _, args = pfv2_setup(tmp_path, monkeypatch, [[COLD, RCAP]])
    code, lines = run(capsys, args)
    assert code == 0 and not any(l.startswith("PERF_RADIX_COUNT") for l in lines)


V24_ROUTE = ("INKLING2-RADIX route=cold reason=no_match matched=0 snap_pos=0 prompt_len=4290 restored_bytes=0 "
             "copied_bytes=0 shared_global_blocks=0 tree_evictions=0")
V24_CAPS = [f"INKLING2-RADIX-CAPTURE boundary={b} stored=1 reason=ok"
            for b in (512, 1024, 1536, 2048, 2560, 3072, 3584, 4096)]
_ESC = "\x1b"
V24_NOISE = [
    (f"{_ESC}[2m2026-12-16T16:17:09.936709Z{_ESC}[0m {_ESC}[32m INFO{_ESC}[0m {_ESC}[2mlaiath_engine_bridge{_ESC}[2m:{_ESC}[0m  "
     f"{_ESC}[3mreal_target{_ESC}[2m={_ESC}[0m\"laiath_engine_base::model::session_cache\" {_ESC}[3mevent{_ESC}[2m={_ESC}[0m"
     f"\"radix_snapshot_captured\" {_ESC}[3mref_count_before{_ESC}[2m={_ESC}[0m0 {_ESC}[3mbatch_size{_ESC}[2m={_ESC}[0m0 "
     f"{_ESC}[3mwas_radix_replay{_ESC}[2m={_ESC}[0mfalse {_ESC}[3mn_prefilled{_ESC}[2m={_ESC}[0m0 {_ESC}[3mhit{_ESC}[2m={_ESC}[0mfalse "
     f"{_ESC}[3mfields{_ESC}[2m={_ESC}[0m\"event=radix_snapshot_captured pos=512 slot_id=1 src=chunk_end\""),
    (f"{_ESC}[2m2026-12-16T16:17:09.938154Z{_ESC}[0m {_ESC}[32m INFO{_ESC}[0m {_ESC}[2mlaiath_engine_bridge{_ESC}[2m:{_ESC}[0m  "
     f"{_ESC}[3mreal_target{_ESC}[2m={_ESC}[0m\"laiath_engine::state::driver\" {_ESC}[3mevent{_ESC}[2m={_ESC}[0m"
     f"\"prefill_chunk_wall\" {_ESC}[3mn_prefilled{_ESC}[2m={_ESC}[0m512 {_ESC}[3mfields{_ESC}[2m={_ESC}[0m"
     f"\"event=prefill_chunk_wall req_id=1 was_radix_replay=false chunk_tokens=512 n_prefilled=512 chunk_elapsed_ms=18978\""),
    (f"{_ESC}[2m2026-12-16T16:17:13.492286Z{_ESC}[0m {_ESC}[32m INFO{_ESC}[0m {_ESC}[2mlaiath_engine_bridge{_ESC}[2m:{_ESC}[0m  "
     f"{_ESC}[3mreal_target{_ESC}[2m={_ESC}[0m\"laiath_engine_base::model::session_cache\" {_ESC}[3mevent{_ESC}[2m={_ESC}[0m"
     f"\"radix_snapshot_evicted\" {_ESC}[3mfields{_ESC}[2m={_ESC}[0m"
     f"\"event=radix_snapshot_evicted pos=512 tip=2560 cap=4 policy=geometric\""),
]


def test_radix_count_per_request_rungs():
    v24 = [V24_ROUTE] + V24_CAPS  # 9 lines of the V24 server log (route + 8 rung captures)
    line, ok = drv.radix_count(v24, 1)
    assert ok and line == "PERF_RADIX_COUNT capture_ok=1 cold=1 hit=0 disabled=0 expect=1 verdict=ok"
    # (b) 4 cold requests, only the first has captures
    line, ok = drv.radix_count([COLD] + [RCAP] * 4 + [COLD] * 3, 4)
    assert not ok and line == "PERF_RADIX_COUNT capture_ok=1 cold=4 hit=0 disabled=0 expect=4 verdict=FAIL"
    # (c) captures before the first route line add nothing
    line, ok = drv.radix_count([RCAP] * 3, 1)
    assert not ok and line.startswith("PERF_RADIX_COUNT capture_ok=0 cold=0 ")
    # (d) a capture inside a hit segment is not counted
    line, ok = drv.radix_count([HIT, RCAP], 1)
    assert not ok and line == "PERF_RADIX_COUNT capture_ok=0 cold=0 hit=1 disabled=0 expect=1 verdict=FAIL"
    # (e) stored=0 alone in a cold segment
    line, ok = drv.radix_count([COLD, "INKLING2-RADIX-CAPTURE seq=1 stored=0 reason=full"], 1)
    assert not ok and line.startswith("PERF_RADIX_COUNT capture_ok=0 cold=1 ")
    # (f) failed fork prints nothing: cold request without captures, then one with 2 rungs
    line, ok = drv.radix_count([COLD, COLD, RCAP, RCAP], 2)
    assert not ok and line == "PERF_RADIX_COUNT capture_ok=1 cold=2 hit=0 disabled=0 expect=2 verdict=FAIL"
    # (g) tracing noise between the route line and the capture lines
    seg = [V24_ROUTE, V24_NOISE[0], V24_CAPS[0], V24_NOISE[1], V24_CAPS[1], V24_NOISE[2], V24_CAPS[2]]
    line, ok = drv.radix_count(seg + seg, 2)
    assert ok and line == "PERF_RADIX_COUNT capture_ok=2 cold=2 hit=0 disabled=0 expect=2 verdict=ok"
    # (h) STAB-4b: `disabled` must equal the number of retested requests (O1), no more and no less
    dis = "INKLING2-RADIX route=cold reason=disabled seq=9"
    line, ok = drv.radix_count(seg + seg + [dis], 2, 1)
    assert ok and line.endswith("disabled=1 expect=2 verdict=ok")
    assert not drv.radix_count(seg + seg + [dis], 2)[1] and not drv.radix_count(seg + seg, 2, 1)[1]


# ---- WP-TENANT: --tenant-max-share (plan.md 24 C-TENANT); no platform skip: the /proc seams are monkeypatched ----
import types as _types  # noqa: E402

T_SRV, T_DRV = 100, 200


def _drm(seq_total, others=(), srv=True):
    """One DRM snapshot: the server client at total-cycles seq_total, plus others [(pid, cid, comm, busy, eng)]."""
    s = {(T_SRV, "1"): {"comm": "srv", "busy": {}, "total": {"rcs": seq_total}, "engine_ns": {}}} if srv else {}
    for pid, cid, comm, busy, eng in others:
        s[(pid, cid)] = {"comm": comm, "busy": {eng: busy}, "total": {}, "engine_ns": {}}
    return s


def _cpu(k, pids=None):
    """CPU snapshot k (1000 ticks per step, user 0); pids adds or replaces per-pid entries."""
    p = {T_SRV: {"utime": 0, "ppid": 1, "comm": "srv"}, T_DRV: {"utime": 0, "ppid": 1, "comm": "py"}}
    p.update(pids or {})
    return {"user": 0, "total": 1000 * k, "pids": p}


def _times(n):
    return [float(i) for i in range(n)]


def test_tenant_none_other():
    snaps = [_drm(1000 * i) for i in range(4)]
    cpus = [_cpu(i) for i in range(4)]
    st, line = drv.tenant_verdict(snaps, cpus, _times(4), T_SRV, {T_DRV}, 0.05)
    assert st == "ok"
    assert line == "PERF_TENANT ok max_share=0.000 limit=0.05 windows=3 clients=0 cpu_other=0.000"


def test_tenant_busy_window_2():
    o = lambda b: [(300, "7", "other", b, "rcs")]  # noqa: E731
    snaps = [_drm(0, o(0)), _drm(1000, o(0)), _drm(2000, o(100)), _drm(3000, o(100))]
    st, line = drv.tenant_verdict(snaps, [_cpu(i) for i in range(4)], _times(4), T_SRV, {T_DRV}, 0.05)
    assert st == "busy"
    assert line == "PERF_TENANT busy max_share=0.100 limit=0.05 windows=3 req=1 pid=300 comm=other engine=rcs"


def test_tenant_new_mid_window():
    late = [(300, "9", "late", 80, "rcs")]
    snaps = [_drm(0), _drm(1000), _drm(2000, late), _drm(3000, late)]
    st, line = drv.tenant_verdict(snaps, [_cpu(i) for i in range(4)], _times(4), T_SRV, {T_DRV}, 0.05)
    assert st == "busy" and "max_share=0.080" in line and " req=1 pid=300 comm=late engine=rcs" in line


def test_tenant_no_server_client():
    snaps = [_drm(1000 * i, srv=False) for i in range(4)]
    st, line = drv.tenant_verdict(snaps, [_cpu(i) for i in range(4)], _times(4), T_SRV, {T_DRV}, 0.05)
    assert (st, line) == ("unavailable", "PERF_TENANT unavailable reason=no-server-client limit=0.05")


def test_tenant_i915_engine_ns():
    def snap(ns_srv, ns_oth):
        return {(T_SRV, "1"): {"comm": "srv", "busy": {}, "total": {}, "engine_ns": {"render": ns_srv}},
                (300, "2"): {"comm": "oth", "busy": {}, "total": {}, "engine_ns": {"render": ns_oth}}}
    snaps = [snap(0, 0), snap(5 * 10 ** 8, 10 ** 8), snap(10 ** 9, 10 ** 8)]
    st, line = drv.tenant_verdict(snaps, [_cpu(i) for i in range(3)], [0.0, 1.0, 2.0], T_SRV, {T_DRV}, 0.05)
    assert st == "busy"
    assert line == "PERF_TENANT busy max_share=0.100 limit=0.05 windows=2 req=0 pid=300 comm=oth engine=render"


def test_tenant_excluded_pids():
    snaps = [_drm(1000 * i, [(T_DRV, "5", "driver", 500 * i, "rcs")]) for i in range(4)]
    st, line = drv.tenant_verdict(snaps, [_cpu(i) for i in range(4)], _times(4), T_SRV, {T_DRV}, 0.05)
    assert st == "ok" and "clients=0" in line


def test_tenant_no_denominator():
    snaps = [{(T_SRV, "1"): {"comm": "srv", "busy": {}, "total": {}, "engine_ns": {}}} for _ in range(4)]
    st, line = drv.tenant_verdict(snaps, [_cpu(i) for i in range(4)], _times(4), T_SRV, {T_DRV}, 0.05)
    assert (st, line) == ("unavailable", "PERF_TENANT unavailable reason=no-denominator limit=0.05")


def test_tenant_other_engine_no_denominator():
    snaps = [_drm(0, [(300, "7", "other", 0, "ccs")]), _drm(1000, [(300, "7", "other", 50, "ccs")])]
    st, line = drv.tenant_verdict(snaps, [_cpu(0), _cpu(1)], _times(2), T_SRV, {T_DRV}, 0.05)
    assert (st, line) == ("unavailable", "PERF_TENANT unavailable reason=no-denominator limit=0.05")


def test_tenant_cpu_tenant():
    snaps = [_drm(1000 * i) for i in range(4)]
    cpus = [_cpu(i, {400: {"utime": 0, "ppid": 1, "comm": "hog"}}) for i in range(4)]
    for i in (2, 3):  # window 1 (snapshot 1 -> 2): hog takes 200 of 1000 ticks as user time, then stops
        cpus[i]["user"] = 200
        cpus[i]["pids"][400]["utime"] = 200
    st, line = drv.tenant_verdict(snaps, cpus, _times(4), T_SRV, {T_DRV}, 0.05)
    assert st == "busy"
    assert line == "PERF_TENANT busy max_share=0.200 limit=0.05 windows=3 req=1 pid=400 comm=hog engine=cpu"


def test_tenant_cpu_server_excluded():
    snaps = [_drm(1000 * i) for i in range(4)]
    cpus = [_cpu(i) for i in range(4)]
    for i, c in enumerate(cpus):  # 20 % user time per window, all from server, driver and a child of the driver
        c["user"] = 200 * i
        c["pids"][T_SRV]["utime"] = 80 * i
        c["pids"][T_DRV]["utime"] = 60 * i
        c["pids"][201] = {"utime": 60 * i, "ppid": T_DRV, "comm": "sampler"}
    st, line = drv.tenant_verdict(snaps, cpus, _times(4), T_SRV, {T_DRV}, 0.05)
    assert st == "ok" and line.endswith("windows=3 clients=0 cpu_other=0.000"), line


class _PidServer(FakeServer):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.proc = _types.SimpleNamespace(pid=T_SRV)


def _tenant_run(tmp_path, monkeypatch, capsys, drm_seq, extra, procfs=True):
    """Driver run with stubbed /proc seams, DRM snapshots and CPU snapshots (3 requests -> 6 snapshots: a start/end pair per request)."""
    _, args = setup(tmp_path, monkeypatch, good_resp)
    monkeypatch.setattr(me_client, "Server", _PidServer)
    calls = {"drm": 0}
    seq = iter(drm_seq)

    def fake_drm():
        calls["drm"] += 1
        return next(seq)

    monkeypatch.setattr(drv, "_procfs_ok", lambda: procfs)
    # HOOK-CHANGE-TRIAGE 2026-12-20 wall_window (9cb7ce564) reads _prefill_freq()._sampler(); the fake lacked that seam
    # (same empty sampler as _FakePF). verdict: TEST-WRONG
    sampler = _types.SimpleNamespace(load_csv=lambda p: [], load_windows_log=lambda p: [])
    monkeypatch.setattr(drv, "_prefill_freq",
                        lambda: _types.SimpleNamespace(_drm_cycles=fake_drm, _sampler=lambda: sampler))
    cseq = iter([_cpu(i) for i in range(6)])
    monkeypatch.setattr(drv, "_cpu_snap", lambda: next(cseq))
    code, lines = run(capsys, args + ["--requests", "3"] + extra)
    return code, lines, calls


def test_tenant_driver_busy_fails_without_ratio(tmp_path, monkeypatch, capsys):
    o = lambda b: [(300, "7", "other", b, "rcs")]  # noqa: E731
    seq = [_drm(0, o(0)), _drm(1000, o(0)), _drm(2000, o(0)), _drm(3000, o(300)), _drm(4000, o(300)), _drm(5000, o(300))]
    code, lines, calls = _tenant_run(tmp_path, monkeypatch, capsys, seq, ["--tenant-max-share", "0.05"])
    assert code != 0 and calls["drm"] == 6
    assert any(l.startswith("PERF_TENANT busy ") and " req=1 pid=300 " in l for l in lines), lines
    assert not any(l.startswith("PERF_RATIO") for l in lines)
    assert any(l.startswith("PERF_SPREAD ") for l in lines)
    assert lines[-1].startswith("ME_PERF FAIL")


def test_tenant_driver_ok_and_unavailable(tmp_path, monkeypatch, capsys):
    seq = [_drm(1000 * i) for i in range(6)]
    code, lines, _ = _tenant_run(tmp_path, monkeypatch, capsys, seq, ["--tenant-max-share", "0.05"])
    assert code == 0, lines
    assert "PERF_TENANT ok max_share=0.000 limit=0.05 windows=3 clients=0 cpu_other=0.000" in lines
    assert any(l.startswith("PERF_RATIO roofline.decode=") for l in lines)
    code, lines, calls = _tenant_run(tmp_path, monkeypatch, capsys, [], ["--tenant-max-share", "0.05"], procfs=False)
    assert code != 0 and calls["drm"] == 0
    assert "PERF_TENANT unavailable reason=no-procfs limit=0.05" in lines
    assert lines[-1].startswith("ME_PERF FAIL")


def test_tenant_driver_default_off(tmp_path, monkeypatch, capsys):
    code, lines, calls = _tenant_run(tmp_path, monkeypatch, capsys, [], [])
    assert code == 0 and calls["drm"] == 0
    assert not any("PERF_TENANT" in l for l in lines)


@pytest.mark.parametrize("extra", [["--tenant-max-share", "0"], ["--tenant-max-share", "1.5"],
                                   ["--tenant-max-share", "x"], ["--tenant-max-share", "0.05", "--smoke"]])
def test_tenant_flag_rejected(tmp_path, monkeypatch, capsys, extra):
    _, args = setup(tmp_path, monkeypatch, good_resp)
    with pytest.raises(SystemExit) as e:
        drv.main(args + extra)
    assert e.value.code == 2
    capsys.readouterr()
# ---- WP-VS1p1: --echo-prefix and repeatable --prompt-key (S1/perf V09-V13 drivers) ----
def test_echo_prefix_prints_matching_server_lines(tmp_path, monkeypatch, capsys):
    snaps = [["DF2-ACCEPT-HIST n_rounds=3 accept_len_mean=2.5 per_pos=1,0,0,0,0,0,0", "[other] x",
              "[laiath] KERNEL-TIER op=a dtype=q4 tier=fast", "DF2-ACCEPT-HIST n_rounds=1 accept_len_mean=1.0 per_pos=0,0,0,0,0,0,0",
              "[dflash2] start: width=8"]]
    _, args = pv_setup(tmp_path, monkeypatch)
    BootServer.boots, BootServer.snaps = [], snaps
    monkeypatch.setattr(me_client, "Server", BootServer)
    code, base = run(capsys, args + ["--requests", "2"])
    assert code == 0 and not any(l.startswith("PERF_ECHO") for l in base)  # no flag: no echo line
    BootServer.boots = []
    code, lines = run(capsys, args + ["--requests", "2", "--echo-prefix", "DF2-ACCEPT-HIST",
                                      "--echo-prefix", "[laiath] KERNEL-TIER"])
    assert code == 0
    echo = [l for l in lines if l.startswith("PERF_ECHO ")]
    assert echo == ["PERF_ECHO " + snaps[0][0], "PERF_ECHO " + snaps[0][2], "PERF_ECHO " + snaps[0][3]]  # log order
    assert not any("[other]" in l or "[dflash2]" in l for l in echo)
    assert lines[-1] == "ME_PERF PASS valid=2/2 graded=2"


def test_multi_key_one_warmup_then_n_per_key_in_order(tmp_path, monkeypatch, capsys):
    calls, args = pv_setup(tmp_path, monkeypatch)
    pf = Path(args[args.index("--prompts-file") + 1])
    pf.write_text(json.dumps({"4K": {"content": "AAA " * 40}, "3K": {"content": "BBB " * 40}}))
    i = args.index("--prompt-key")
    args = args[:i] + ["--prompt-key", "4K", "--expect-prompt-tokens", str(E4K),
                       "--prompt-key", "3K", "--expect-prompt-tokens", str(E4K)] + args[i + 2:]
    # drop the duplicated trailing single --expect-prompt-tokens left by pv_setup
    j = len(args) - 2
    assert args[j] == "--expect-prompt-tokens"
    args = args[:j] + args[j + 2:]
    code, lines = run(capsys, args + ["--requests", "2", "--no-ratio"])
    assert code == 0, lines
    assert len(calls) == 1 + 4  # one warm-up (first key) then 2 per key
    assert [c["messages"][0]["content"][:3] for c in calls] == ["AAA", "AAA", "AAA", "BBB", "BBB"]
    pts = [l for l in lines if l.startswith("PERF_POINT")]
    assert [re.search(r"req=(\d+) key=(\S+)", l).groups() for l in pts] == [("0", "4K"), ("1", "4K"), ("2", "3K"), ("3", "3K")]
    assert "ME_PERF ctx=8192 max_ctx=8192 prompt=4K,3K requests=4 mode=measure max_tokens=256" in lines
    assert lines[-1] == "ME_PERF PASS valid=4/4 graded=4"


def test_multi_key_count_mismatch_fails(tmp_path, monkeypatch, capsys):
    _, args = pv_setup(tmp_path, monkeypatch)
    with pytest.raises(SystemExit) as e:
        drv.main(args + ["--prompt-key", "3K"])  # 2 keys, 1 expect
    assert e.value.code not in (0, None) and "ME_PERF FAIL" in str(e.value.code)


# ---- WP-TENANT-PDEV: the tenant check counts only the server's own card (drm-pdev filter) ----
def _drmp(seq_total, srv_pdev, others=()):
    """_drm with pdev: others [(pid, cid, comm, busy, eng, pdev)]."""
    s = {(T_SRV, "1"): {"comm": "srv", "busy": {}, "total": {"rcs": seq_total}, "engine_ns": {}, "pdev": srv_pdev}}
    for pid, cid, comm, busy, eng, pd in others:
        s[(pid, cid)] = {"comm": comm, "busy": {eng: busy}, "total": {}, "engine_ns": {}, "pdev": pd}
    return s


def _pdev_run(srv_pdev, mk, cpus=None):
    snaps = [_drmp(1000 * i, srv_pdev, mk(i)) for i in range(4)]
    cpus = cpus or [_cpu(i) for i in range(4)]
    return drv.tenant_verdict(snaps, cpus, _times(4), T_SRV, {T_DRV}, 0.05)


def test_tenant_pdev_other_card_ok():
    st, line = _pdev_run("A", lambda i: [(300, "7", "oth", 500 * i, "rcs", "B")])
    assert st == "ok" and line.endswith("clients=0 cpu_other=0.000 other_card=1 other_card_cpu=0.000"), line


def test_tenant_pdev_same_card_busy():
    st, line = _pdev_run("A", lambda i: [(300, "7", "oth", 500 * i, "rcs", "A")])
    assert st == "busy" and "pid=300" in line


def test_tenant_pdev_unknown_server_failsafe():
    st, _ = _pdev_run(None, lambda i: [(300, "7", "oth", 500 * i, "rcs", "B")])
    assert st == "busy"


def test_tenant_pdev_single_card_line_unchanged():
    with_pd = _pdev_run("A", lambda i: [(300, "7", "oth", 0, "rcs", "A")])
    snaps = [_drm(1000 * i, [(300, "7", "oth", 0, "rcs")]) for i in range(4)]
    base = drv.tenant_verdict(snaps, [_cpu(i) for i in range(4)], _times(4), T_SRV, {T_DRV}, 0.05)
    assert with_pd == base and "other_card" not in base[1]


def test_tenant_pdev_other_card_server_cpu_skipped_build_counts():
    def cpus(extra):
        out = []
        for i in range(4):
            c = _cpu(i, {500: {"utime": 0, "ppid": 600, "comm": "laiath-api"},
                         600: {"utime": 0, "ppid": 1, "comm": "otherdriver"},
                         700: {"utime": 0, "ppid": 500, "comm": "otherchild"}})
            c["user"] = 400 * i
            c["pids"][500]["utime"] = 150 * i
            c["pids"][600]["utime"] = 150 * i
            c["pids"][700]["utime"] = 100 * i
            out.append(c)
        return out
    mk = lambda i: [(500, "7", "oth", 500 * i, "rcs", "B")]  # noqa: E731
    st, line = _pdev_run("A", mk, cpus(None))
    assert st == "ok" and line.endswith("other_card=1 other_card_cpu=0.400"), line
    bad = cpus(None)
    for i, c in enumerate(bad):  # a no-DRM process (cargo build) takes 40 % user time
        c["pids"][800] = {"utime": 400 * i, "ppid": 1, "comm": "cargo"}
        c["pids"][500]["utime"] = 0
        c["pids"][600]["utime"] = 0
        c["pids"][700]["utime"] = 0
    st, line = _pdev_run("A", mk, bad)
    assert st == "busy" and "engine=cpu" in line and "pid=800" in line, line


def test_tenant_pdev_unknown_foreign_pdev_counts():
    st, _ = _pdev_run("A", lambda i: [(300, "7", "oth", 500 * i, "rcs", None)])
    assert st == "busy"


def test_tenant_pdev_drm_cycles_parse(tmp_path, monkeypatch):
    pf = drv._prefill_freq()
    root = tmp_path / "proc"
    for pid, fds in (("11", {"3": "drm-driver: xe\ndrm-pdev: 0000:03:00.0\ndrm-client-id: 1\n",
                             "4": "drm-driver: xe\ndrm-pdev: 0000:04:00.0\ndrm-client-id: 2\n"}),
                     ("12", {"3": "drm-driver: xe\ndrm-client-id: 3\n"})):
        (root / pid / "fdinfo").mkdir(parents=True)
        (root / pid / "comm").write_text("p" + pid + "\n")
        for n, t in fds.items():
            (root / pid / "fdinfo" / n).write_text(t)
    real = pf.Path
    monkeypatch.setattr(pf, "Path", lambda p: real(str(root) if p == "/proc" else p))
    out = pf._drm_cycles()
    assert out[(11, "1")]["pdev"] == "0000:03:00.0"
    assert out[(11, "2")]["pdev"] == "0000:04:00.0"
    assert out[(12, "3")]["pdev"] is None


# ---- WP-TENANT-PDEV-S3p-R2: oc pid = other-card laiath-api only; guarded parent skip; probe verdict ----
def _cpus2(n, pids_fn, user_fn):
    """n CPU snapshots: pids_fn(i) -> extra pid entries ({} or None drops), user_fn(i) -> /proc/stat user ticks."""
    out = []
    for i in range(n):
        c = _cpu(i, pids_fn(i))
        c["user"] = user_fn(i)
        out.append(c)
    return out


def _run_pc(snaps, cpus, n=4):
    return drv.tenant_verdict(snaps, cpus, _times(n), T_SRV, {T_DRV}, 0.05)


def _oc_cpus(comm, share_ticks, ppid=1):
    """pid 500 with the given comm using share_ticks per 1000-tick window, all of /proc/stat user time."""
    return _cpus2(4, lambda i: {500: {"utime": share_ticks * i, "ppid": ppid, "comm": comm}},
                  lambda i: share_ticks * i)


def test_tenant_pdev_mixed_pid_cpu_counted():
    def snaps():
        out = []
        for i in range(4):
            s = _drmp(1000 * i, "A")
            s[(300, "7")] = {"comm": "mix", "busy": {"rcs": 0}, "total": {}, "engine_ns": {}, "pdev": "A"}
            s[(300, "8")] = {"comm": "mix", "busy": {"rcs": 500 * i}, "total": {}, "engine_ns": {}, "pdev": "B"}
            out.append(s)
        return out
    idle = _cpus2(4, lambda i: {300: {"utime": 0, "ppid": 1, "comm": "mix"}}, lambda i: 0)
    st, line = _run_pc(snaps(), idle)
    assert st == "ok" and "clients=1" in line and "other_card=1" in line, line
    hot = _cpus2(4, lambda i: {300: {"utime": 100 * i, "ppid": 1, "comm": "mix"}}, lambda i: 100 * i)
    st, line = _run_pc(snaps(), hot)
    assert st == "busy" and "pid=300" in line and "engine=cpu" in line, line


def test_tenant_pdev_server_on_two_cards_counts_every_foreign_client():
    def snaps(foreign_pdev):
        out = []
        for i in range(4):
            s = _drmp(1000 * i, "A")
            s[(T_SRV, "2")] = {"comm": "srv", "busy": {}, "total": {"rcs": 1000 * i}, "engine_ns": {}, "pdev": "B"}
            s[(300, "7")] = {"comm": "oth", "busy": {"rcs": 500 * i}, "total": {}, "engine_ns": {}, "pdev": foreign_pdev}
            out.append(s)
        return out
    cpus = [_cpu(i) for i in range(4)]
    st, line = _run_pc(snaps("B"), cpus)
    assert st == "busy" and "pid=300" in line, line
    st, line = _run_pc(snaps("C"), cpus)
    assert st == "ok" and "other_card=1" in line, line


def test_tenant_pdev_oc_pid_leaving_proc_inside_window_stays_counted():
    snaps = [_drmp(1000 * i, "A", [(500, "7", "laiath-api", 0, "rcs", "B")]) for i in range(4)]
    cpus = _cpus2(4, lambda i: {500: {"utime": 0, "ppid": 1, "comm": "laiath-api"}} if i < 2 else {},
                  lambda i: 0 if i < 2 else 200)
    st, line = _run_pc(snaps, cpus)
    assert st == "busy" and "engine=cpu" in line, line


def test_tenant_pdev_busier_other_card_server_does_not_hide_same_card_pid():
    snaps = [_drmp(1000 * i, "A", [(400, "5", "hog", 0, "rcs", "A"), (500, "7", "laiath-api", 0, "rcs", "B")])
             for i in range(4)]
    cpus = _cpus2(4, lambda i: {400: {"utime": 100 * i, "ppid": 1, "comm": "hog"},
                                500: {"utime": 300 * i, "ppid": 1, "comm": "laiath-api"}}, lambda i: 400 * i)
    st, line = _run_pc(snaps, cpus)
    assert st == "busy" and "pid=400 comm=hog engine=cpu" in line, line


def test_tenant_pdev_parent_with_same_card_client_not_skipped():
    snaps = [_drmp(1000 * i, "A", [(900, "5", "par", 0, "rcs", "A"), (901, "6", "laiath-api", 0, "rcs", "B")])
             for i in range(4)]
    cpus = _cpus2(4, lambda i: {900: {"utime": 400 * i, "ppid": 1, "comm": "par"},
                                901: {"utime": 0, "ppid": 900, "comm": "laiath-api"}}, lambda i: 400 * i)
    st, line = _run_pc(snaps, cpus)
    assert st == "busy" and "engine=cpu pid=900" not in line and "pid=900" in line and "engine=cpu" in line, line


def test_tenant_pdev_other_card_non_server_comm_cpu_counted():
    snaps = [_drmp(1000 * i, "A", [(500, "7", "pytorch_reference_test", 0, "rcs", "B")]) for i in range(4)]
    st, line = _run_pc(snaps, _oc_cpus("pytorch_reference_test", 400))
    assert st == "busy" and "pid=500 comm=pytorch_reference_test engine=cpu" in line, line


def test_tenant_pdev_ok_line_other_card_cpu_suffix():
    snaps = [_drmp(1000 * i, "A", [(500, "7", "laiath-api", 0, "rcs", "B")]) for i in range(7)]
    cpus = _cpus2(7, lambda i: {500: {"utime": 150 * i, "ppid": 1, "comm": "laiath-api"}}, lambda i: 150 * i)
    st, line = drv.tenant_verdict(snaps, cpus, _times(7), T_SRV, {T_DRV}, 0.05)
    assert st == "ok" and line.endswith(" other_card=1 other_card_cpu=0.150"), line
    assert re.match(r"^PERF_TENANT ok max_share=[0-9.]+ limit=0\.05 windows=6 ", line)


def test_tenant_pdev_oc_pid_set_comm_exact():
    pid_same = {500: False, 501: True}
    c1 = {"pids": {500: {"utime": 0, "ppid": 1, "comm": "laiath-apiX"}, 501: {"utime": 0, "ppid": 1, "comm": "laiath-api"}}}
    assert drv.oc_pid_set(pid_same, c1) == set()
    c1["pids"][500]["comm"] = "laiath-api"
    assert drv.oc_pid_set(pid_same, c1) == {500}


# ---- WP-HARNESS-STAB: thermal start gate, trend / heatsoak / invalid / ungraded, idle size + floor, clock reasons ----
def _fake_time(monkeypatch):
    t = {"now": 0.0}
    monkeypatch.setattr(drv, "_now", lambda: t["now"])
    monkeypatch.setattr(drv, "_sleep", lambda s: t.__setitem__("now", t["now"] + s))
    return t


def test_thermal_gate_waits_until_start_temperature(tmp_path, monkeypatch, capsys):
    calls, args = setup(tmp_path, monkeypatch, good_resp)
    _fake_time(monkeypatch)
    seq = [75.0, 70.0, 58.0]
    monkeypatch.setattr(drv, "cpu_temp", lambda: ((seq.pop(0) if len(seq) > 1 else seq[0]), "hwmon:fake"))
    code, lines = run(capsys, args + ["--thermal-start-c", "60"])
    assert code == 0, lines
    want = "PERF_THERMAL start_c=58.0 limit_c=60 waited_s=10.0 sensor=hwmon:fake"
    assert want in lines
    assert sum(l.startswith("PERF_THERMAL") for l in lines) == 1
    assert lines.index(want) < min(i for i, l in enumerate(lines) if l.startswith("PERF_POINT"))
    assert len(calls) == 4  # warm-up + 3, sent after the gate


def test_thermal_gate_timeout_is_warm_not_infra_and_requests_go_on(tmp_path, monkeypatch, capsys):
    calls, args = setup(tmp_path, monkeypatch, good_resp)
    _fake_time(monkeypatch)
    temp = {"v": 80.0}

    def cooling():  # still falling 2 C per read: no plateau, so only the timeout ends the gate
        temp["v"] -= 2.0
        return temp["v"], "hwmon:fake"
    monkeypatch.setattr(drv, "cpu_temp", cooling)
    code, lines = run(capsys, args + ["--thermal-start-c", "10", "--thermal-wait-s", "10", "--thermal-poll-s", "5"])
    assert code == 0, lines
    warm = [l for l in lines if l.startswith("PERF_COOL") and "state=warm" in l]
    assert len(warm) == 1 and " req=0 " in warm[0] and " waited_s=10 " in warm[0], warm
    assert not any(l.startswith("INFRA") for l in lines)
    assert len(calls) == 4  # warm-up + 3: a warm start does not stop the run


def test_thermal_gate_plateau_passes_after_the_plateau_window(tmp_path, monkeypatch, capsys):
    calls, args = setup(tmp_path, monkeypatch, good_resp)
    t = _fake_time(monkeypatch)
    monkeypatch.setattr(drv, "cpu_temp", lambda: (70.0, "hwmon:fake"))  # stuck above the start temperature
    code, lines = run(capsys, args + ["--thermal-start-c", "60"])
    assert code == 0, lines
    th = [l for l in lines if l.startswith("PERF_THERMAL")]
    assert len(th) == 1 and "start_c=70.0" in th[0] and "waited_s=60.0" in th[0] and th[0].endswith("state=plateau"), th
    assert not any(l.startswith("INFRA") for l in lines)
    assert len(calls) == 4 and t["now"] >= 60.0


def test_thermal_gate_no_sensor_continues(tmp_path, monkeypatch, capsys):
    calls, args = setup(tmp_path, monkeypatch, good_resp)
    monkeypatch.setattr(drv, "cpu_temp", lambda: (None, "no-sensor:test"))
    code, lines = run(capsys, args + ["--thermal-start-c", "60"])
    assert code == 0, lines
    assert "PERF_THERMAL start_c=na reason=no-sensor:test limit_c=60" in lines
    assert len(calls) == 4
    # a disabled gate (0) prints nothing
    _, args0 = setup(tmp_path, monkeypatch, good_resp)
    _, lines0 = run(capsys, args0)
    assert not any(l.startswith("PERF_THERMAL") for l in lines0)


def _series(dec, pre):
    """Responses whose decode rate of measured request i is dec(i) tok/s and prefill rate pre(i) x the base rate."""
    def mk(i):
        return good_resp(i, laiath_metrics__decode_tps=dec(i), laiath_metrics__prefill_ms=2000.0 / pre(i))
    return mk


SIX = ["--requests", "6"]


def test_trend_and_heatsoak_with_cpu_c_on_every_point(tmp_path, monkeypatch, capsys):
    # decay 0.03 keeps every request above LOW_RATIO x its sibling median, so no retest runs (6 temps only)
    _, args = setup(tmp_path, monkeypatch, _series(lambda i: 60.0 * (1 - 0.03 * i), lambda i: 1 - 0.03 * i))
    temps = iter([50.0 + k for k in range(6)])
    monkeypatch.setattr(drv, "cpu_temp", lambda: (next(temps), "hwmon:fake"))
    code, lines = run(capsys, args + SIX)
    assert code == 0, lines
    pts = [l for l in lines if l.startswith("PERF_POINT ")]
    # STAB-4b: PERF_POINT carries ` wall= wall_rules= retested=` after cpu_c=
    assert len(pts) == 6 and all(re.search(r" cpu_c=\d+\.\d wall=\w+ wall_rules=\S+ retested=false$", l) for l in pts), pts
    assert " cpu_c=50.0 " in pts[0] and " cpu_c=55.0 " in pts[5]
    tr = {l.split()[1]: l for l in lines if l.startswith("PERF_TREND")}
    assert set(tr) == {"metric=prefill", "metric=decode"}
    assert " ratio=0.850 n=6" in tr["metric=prefill"] and " ratio=0.850 n=6" in tr["metric=decode"]
    assert "PERF_HEATSOAK metric=prefill ratio=0.850 first_c=50.0 last_c=55.0" in lines
    assert "PERF_HEATSOAK metric=decode ratio=0.850 first_c=50.0 last_c=55.0" in lines
    assert any(l.startswith("PERF_SPREAD ") and " trimmed_decode=" in l and " trimmed_prefill=" in l for l in lines)
    assert any(l.startswith("PERF_RATIO roofline.decode=") for l in lines)  # HEATSOAK is a warning only


def test_trend_flat_run_has_no_heatsoak(tmp_path, monkeypatch, capsys):
    _, args = setup(tmp_path, monkeypatch, _series(lambda i: 55.0, lambda i: 1.0))
    code, lines = run(capsys, args + SIX)
    assert code == 0, lines
    assert any(l.startswith("PERF_TREND metric=decode") and " ratio=1.000 n=6" in l for l in lines)
    assert not any(l.startswith("PERF_HEATSOAK") for l in lines)
    assert all(" cpu_c=na " in l for l in lines if l.startswith("PERF_POINT "))


def test_trimmed_spread_arithmetic():
    assert drv.trimmed_spread([1, 2, 3]) is None
    assert drv.trimmed_spread([0.5, 0.8, 1.0, 1.2, 1.4, 1.6]) == pytest.approx(0.6 / 1.1)
    assert drv.trimmed_spread([1.0, 1.0, 1.0, 9.0, 0.1]) == 0.0


def test_invalid_trimmed_spread_emits_no_ratio_and_exits_infra(tmp_path, monkeypatch, capsys):
    f = [0.5, 0.8, 1.0, 1.2, 1.4, 1.6]
    _, args = setup(tmp_path, monkeypatch, _series(lambda i: 40.0 * f[i] if i >= 0 else 1.0, lambda i: 1.0))
    code, lines = run(capsys, args + SIX)
    assert code == drv.EXIT_INFRA
    inv = [l for l in lines if l.startswith("PERF_POINT_INVALID")]
    assert len(inv) == 1 and inv[0].startswith("PERF_POINT_INVALID metric=decode trimmed_spread=0.545 limit=0.25"), inv
    assert not any(l.startswith("PERF_RATIO") for l in lines)
    # a looser limit lets the same run grade
    _, args = setup(tmp_path, monkeypatch, _series(lambda i: 40.0 * f[i] if i >= 0 else 1.0, lambda i: 1.0))
    code, lines = run(capsys, args + SIX + ["--invalid-spread", "0.6"])
    assert code == 0 and any(l.startswith("PERF_RATIO roofline.decode=") for l in lines)


def test_idle_system_size_mismatch_and_free_floor(tmp_path, monkeypatch, capsys):
    total = 32_200_000_000
    sysarg = ["--idle-wait-s", "0", "--idle-loc", "system"]

    def go(probe, mt=total, extra=()):
        _, args = setup(tmp_path, monkeypatch, good_resp)
        monkeypatch.setattr(drv, "gpu_probe", lambda: probe)
        monkeypatch.setattr(drv, "machine_total_bytes", lambda: mt)
        return run(capsys, args + sysarg + list(extra))

    code, lines = go((10_360_000_000, 14_240_000_000, "system", "igpu", True))
    assert code == drv.EXIT_INFRA
    assert "INFRA gpu-size-mismatch size=14240000000 machine_total=32200000000" in lines
    code, lines = go((30_500_000_000, 30_740_000_000, "system", "igpu", True))
    assert code == 0, lines
    assert any(l.startswith("PERF_GPU_IDLE ") and l.endswith(f" machine_total={total}") for l in lines)
    code, lines = go((15_120_000_000, 30_700_000_000, "system", "igpu", True))
    assert code == drv.EXIT_INFRA
    assert any(l.startswith("INFRA gpu-busy ") and l.endswith(" reason=free-below-floor") for l in lines), lines
    # an explicit floor of 0 and a wide margin accept the same read
    code, lines = go((15_120_000_000, 30_700_000_000, "system", "igpu", True), extra=[
        "--idle-min-free-bytes", "0", "--idle-margin-bytes", str(16 * 10**9)])
    assert code == 0, lines
    # discrete memory is not size-checked against the machine total and has no default floor
    _, args = setup(tmp_path, monkeypatch, good_resp)
    monkeypatch.setattr(drv, "machine_total_bytes", lambda: total)
    code, lines = run(capsys, args + ["--idle-wait-s", "0"])
    assert code == 0, lines
    assert any(l.startswith("PERF_GPU_IDLE ") and "loc=device" in l and f"machine_total={total}" in l for l in lines)


def test_idle_system_page_cache_is_not_busy(tmp_path, monkeypatch, capsys):
    # V24-20261222T012500Z on ptl: sysman free = MemFree 15.34e9 with 15.3e9 page cache, MemAvailable 30.1e9
    total, free, size = 32_592_130_048, 15_340_560_384, 30_884_515_840
    sysarg = ["--idle-wait-s", "0", "--idle-loc", "system", "--idle-margin-bytes", "17179869184"]

    def go(reclaim):
        _, args = setup(tmp_path, monkeypatch, good_resp)
        monkeypatch.setattr(drv, "gpu_probe", lambda: (free, size, "system", "igpu", True, reclaim))
        monkeypatch.setattr(drv, "machine_total_bytes", lambda: total)
        return run(capsys, args + sysarg)

    code, lines = go(14_800_000_000)
    assert code == 0, lines
    assert (f"PERF_GPU_IDLE free={free} total={size} loc=system wait_s=0.0 ok=1 machine_total={total} "
            "reclaim=14800000000") in lines
    # memory a tenant holds is not reclaimable: the same MemFree with no page cache stays busy
    code, lines = go(200_000_000)
    assert code == drv.EXIT_INFRA
    assert any(l.startswith("INFRA gpu-busy ") and l.endswith(" reason=free-below-floor") for l in lines), lines
    code, lines = go(None)
    assert code == drv.EXIT_INFRA and not any(" reclaim=" in l for l in lines)


def test_host_reclaimable_bytes_reads_meminfo(tmp_path):
    mi = tmp_path / "meminfo"
    mi.write_text("MemTotal:       31828252 kB\nMemFree:        14873840 kB\nMemAvailable:   30166684 kB\n")
    assert drv.host_reclaimable_bytes(str(mi)) == (30166684 - 14873840) * 1024
    mi.write_text("MemTotal:       31828252 kB\nMemFree:        14873840 kB\n")
    assert drv.host_reclaimable_bytes(str(mi)) is None
    assert drv.host_reclaimable_bytes(str(tmp_path / "absent")) is None


def test_idle_floor_defaults_and_unknown_total():
    assert drv.idle_floor(None, "system", 1000) == pytest.approx(600)
    assert drv.idle_floor(None, "device", 1000) == 0 and drv.idle_floor(None, "system", None) == 0
    assert drv.idle_floor(5, "system", 1000) == 5
    assert not drv.idle_ok(50, 100, "device", 100, floor=60) and drv.idle_ok(60, 100, "device", 100, floor=60)
    line = drv.idle_line("PERF_GPU_IDLE", {"free": 1, "size": 2, "loc": "system", "wait": 0.0, "ok": True,
                                            "machine_total": None})
    assert line.endswith("ok=1 machine_total=unknown")


class _FakePF:
    def __init__(self, res):
        self.res = res

    def _sampler(self):
        import types
        return types.SimpleNamespace(load_csv=lambda p: [], load_windows_log=lambda p: [])

    def summarize(self, rows, wins):
        return self.res


def _clock(monkeypatch, res):
    monkeypatch.setattr(drv, "_prefill_freq", lambda: _FakePF(res))
    b70 = {"card": 1, "bdf": "0000:03:00.0", "igpu": False, "rpn": 400.0, "rp0": 2800.0}
    return drv.prefill_clock(_A(freq_csv="x.csv"), _recs(1000.0), 2400, b70, None, "r1")


def test_clock_reason_mixed_windows_vs_no_busy_samples(monkeypatch):
    busy = [{"n": 100, "n_idle": 0}] * 3
    f, line, warned = _clock(monkeypatch, {"requests": busy, "by_power_state": {"mixed": {"n": 3}}, "steady": None})
    assert warned and f == 0.75
    assert line.startswith("PERF_CLOCK_WARN prefill no-clock reason=no-steady-power-state windows_mixed=3 busy=300 "), line
    assert "assumed factor=0.75" in line
    idle = [{"n": 100, "n_idle": 100}] * 3
    f, line, warned = _clock(monkeypatch, {"requests": idle, "by_power_state": {"no_samples": {"n": 3}}, "steady": None})
    assert warned and f == 0.75
    assert line.startswith("PERF_CLOCK_WARN prefill no-clock reason=no-busy-samples-in-prefill-windows ")


def test_clock_low_n_warns_and_keeps_the_factor(monkeypatch):
    import importlib.util
    scripts = me_client.REPO / ".laiath" / "scripts"
    # validation_status.py imports its siblings (common.*, validation_lint, ...) from its own dir.
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location("vs_t", scripts / "validation_status.py")
    vs = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "vs_t", vs)
    spec.loader.exec_module(vs)
    steady = {"power_state": "PL1", "n": 2, "median_mhz": 2000.0}
    f, line, warned = _clock(monkeypatch, {"requests": [{"n": 100, "n_idle": 0}] * 2,
                                           "by_power_state": {"PL1": {"n": 2}}, "steady": steady})
    assert not warned and abs(f - 2000 / 2400) < 1e-9
    first, second = line.split("\n")
    assert first == "PERF_CLOCK_WARN low-n prefill-n=2 min=3"
    assert second.startswith("PERF_CLOCK prefill median_mhz=2000.0 ")
    assert not first.startswith("PERF_CLOCK_WARN prefill")
    parsed = vs._parse_perf_clock(line)
    assert parsed is not None and parsed["warn"] is False and abs(parsed["factor"] - 2000 / 2400) < 1e-3
    steady["n"] = 3
    f, line, warned = _clock(monkeypatch, {"requests": [{"n": 100, "n_idle": 0}] * 3,
                                           "by_power_state": {"PL1": {"n": 3}}, "steady": steady})
    assert "\n" not in line and line.startswith("PERF_CLOCK prefill")


# ---- WP-HARNESS-STAB-4b: retest pass in the driver (idle gap, low request retest, graded list, v2 lines) ----
def _patch_sensors(monkeypatch, value):
    """The driver loads perf_wall fresh per call; stub its sensors() so a run does not read the test host."""
    real = drv._perf_wall

    def load():
        mod = real()
        mod.sensors = lambda *a, **k: value
        return mod
    monkeypatch.setattr(drv, "_perf_wall", load)


def _sens(tau=0.0):
    return {"gpu_reasons": None, "cpu_temp": None, "cpu_crit_c": None, "cpu_throttle": None, "pl1_tau_s": tau,
            "reason": "-"}


def _slow(times, idx=2, factor=0.7):
    """good_resp series whose request `idx` decodes at `factor` x for its first `times` responses (the first pass,
    then the retest): a low request that recovers (times=1) or stays low (times=2)."""
    seen = {"n": 0}

    def mk(i):
        slow = i == idx and seen["n"] < times
        if i == idx:
            seen["n"] += 1
        return good_resp(i, laiath_metrics__decode_tps=(50.0 + i) * (factor if slow else 1.0))
    return mk


def _wrows(power=False):
    reasons = {"pl1": power, "pl2": False, "pl4": False, "thermal": False, "prochot": False}
    return [{"t": float(k), "mhz": 2300.0 if power else 2500.0, "reasons": dict(reasons), "temp_c": None,
             "power_w": None, "cpu_temp_c": 50.0, "cpu_pkg_thr": 5.0} for k in range(4)]


def wsetup(tmp_path, monkeypatch, make_resp=good_resp, wall_on=lambda k: False, extra=(), tau=0.0):
    """setup() with a stubbed sampler window: wall_on(k) -> power wall in window k (all windows of the run counted
    from 0, the retest window included), rows are evaluable for every rule that needs no CPU crit sensor.
    perf_wall.sensors() is stubbed (tau 0 -> the 28 s default idle gap, slept on the fake clock)."""
    calls, args = setup(tmp_path, monkeypatch, make_resp)
    args = args + list(extra)
    seen = []

    def window(a, samplers, t0, t1):
        seen.append((t0, t1))
        return _wrows(wall_on(len(seen) - 1)), 2500.0
    monkeypatch.setattr(drv, "wall_window", window)
    _patch_sensors(monkeypatch, _sens(tau))
    return calls, args


def _line(lines, prefix):
    hit = [l for l in lines if l.startswith(prefix)]
    assert len(hit) == 1, (prefix, hit)
    return hit[0]


def _nowall(monkeypatch, sens=None):
    """No sampler rows (every rule na) and a stubbed sensor probe, so a run is the same on any host."""
    monkeypatch.setattr(drv, "wall_window", lambda a, s, t0, t1: ([], None))
    _patch_sensors(monkeypatch, _sens() if sens is None else sens)


SIX_PTS = ["--requests", "6"]


def test_retest_low_request_recovers_with_the_same_seed(tmp_path, monkeypatch, capsys):
    calls, args = setup(tmp_path, monkeypatch, _slow(1))
    _nowall(monkeypatch)
    code, lines = run(capsys, args + SIX_PTS + ["--freq-card", "off"])
    assert code == 0, lines
    assert len(calls) == 1 + 6 + 1  # warm-up + 6 + exactly one retest
    prompts = [c["messages"][0]["content"] for c in calls]
    assert prompts[7] == prompts[3] and len(set(prompts)) == 7  # the retest re-sends the seed of request 3
    wl = [l for l in lines if l.startswith("PERF_WALL ")]
    assert len(wl) == 1, wl
    assert wl[0].startswith("PERF_WALL v=2 req=2 kind=low rule=sib value=36.4 ") and " first=36.4 retest=52 " in wl[0]
    assert wl[0].endswith("outcome=recovered metric=decode action=retested")
    pts = [l for l in lines if l.startswith("PERF_POINT ")]
    assert [l.endswith("retested=true") for l in pts] == [False, False, True, False, False, False]
    assert "decode_tps=52.0 " in pts[2]  # the retest replaced the record
    assert _line(lines, "PERF_WALL_SUMMARY") == (
        "PERF_WALL_SUMMARY v=2 state=retested low=1 recovered=1 still_low=0 power=0 thermal=0 requests=6 "
        "sensors=none na=P1,T1,T2,T3 reason=no-sampler")
    assert f"roofline.decode={statistics.median([50.0 + i for i in range(6)])} " in _line(lines, "PERF_RATIO roofline.decode=")
    assert lines[-1] == "ME_PERF PASS valid=6/6 graded=6"


def test_retest_still_low_is_kept_and_graded(tmp_path, monkeypatch, capsys):
    calls, args = setup(tmp_path, monkeypatch, _slow(2))
    _nowall(monkeypatch)
    code, lines = run(capsys, args + SIX_PTS)
    assert code == 0, lines
    assert len(calls) == 1 + 6 + 1  # one retest only, never a retest of a retest
    wl = [l for l in lines if l.startswith("PERF_WALL ")]
    assert len(wl) == 1 and wl[0].endswith("outcome=still-low metric=decode action=retested"), wl
    assert "state=retested low=1 recovered=0 still_low=1 " in _line(lines, "PERF_WALL_SUMMARY")
    # the retest value (36.4) stays in the graded list: median of 50 51 36.4 53 54 55 is 52.0, not 52.5
    assert "roofline.decode=52.0 " in _line(lines, "PERF_RATIO roofline.decode=")
    assert lines[-1] == "ME_PERF PASS valid=6/6 graded=6"
    # positive control: the recovered run moves the median to 52.5, so the retest value is what is graded
    calls, args = setup(tmp_path, monkeypatch, _slow(1))
    _nowall(monkeypatch)
    code, lines = run(capsys, args + SIX_PTS)
    assert code == 0 and "roofline.decode=52.5 " in _line(lines, "PERF_RATIO roofline.decode=")


def test_retest_names_the_fired_rule_when_a_wall_is_seen(tmp_path, monkeypatch, capsys):
    # window k=2 (request 3, first pass) is a power wall: the PERF_WALL line carries rule P1, not sib
    _, args = wsetup(tmp_path, monkeypatch, _slow(1), wall_on=lambda k: k == 2, extra=SIX_PTS)
    code, lines = run(capsys, args)
    assert code == 0, lines
    wl = _line(lines, "PERF_WALL ")
    assert wl.startswith("PERF_WALL v=2 req=2 kind=power rule=P1 ") and wl.endswith("outcome=recovered metric=decode action=retested")
    assert "power=0 thermal=0" in _line(lines, "PERF_WALL_SUMMARY")  # the final (retest) window is clean


def test_retest_summary_power_counts_still_low_requests_only(tmp_path, monkeypatch, capsys):
    # FIX2: seed 3 stays low and every window is power-labelled -> still_low=1 power=1 (not one per request)
    _, args = wsetup(tmp_path, monkeypatch, _slow(2), wall_on=lambda k: True, extra=SIX_PTS)
    code, lines = run(capsys, args)
    assert code == 0, lines
    s = _line(lines, "PERF_WALL_SUMMARY")
    assert "still_low=1 power=1 thermal=0 " in s, s
    # positive control: power-labelled windows but no low request -> power=0
    _, args = wsetup(tmp_path, monkeypatch, good_resp, wall_on=lambda k: True, extra=SIX_PTS)
    code, lines = run(capsys, args)
    assert code == 0, lines
    assert "low=0 recovered=0 still_low=0 power=0 thermal=0 " in _line(lines, "PERF_WALL_SUMMARY")


def test_retest_prints_one_wall_line_per_low_metric(tmp_path, monkeypatch, capsys):
    # request 2 is low on decode (0.7x) and on prefill (prefill_ms x 2) on its first pass only
    seen = {"n": 0}

    def both_low(i):
        slow = i == 2 and seen["n"] < 1
        if i == 2:
            seen["n"] += 1
        return good_resp(i, laiath_metrics__decode_tps=(50.0 + i) * (0.7 if slow else 1.0),
                         laiath_metrics__prefill_ms=(2000 + 100 * i) * (2.0 if slow else 1.0))
    calls, args = setup(tmp_path, monkeypatch, both_low)
    _nowall(monkeypatch)
    code, lines = run(capsys, args + SIX_PTS)
    assert code == 0, lines
    wl = [l for l in lines if l.startswith("PERF_WALL ")]
    assert [("metric=decode" in l, "metric=prefill" in l) for l in wl] == [(True, False), (False, True)], wl


def test_wall_fallback_no_sampler_and_non_linux_are_graded(tmp_path, monkeypatch, capsys):
    calls, args = setup(tmp_path, monkeypatch, good_resp)
    _nowall(monkeypatch)
    code, lines = run(capsys, args + ["--freq-card", "off"])
    assert code == 0, lines
    assert _line(lines, "PERF_WALL_SUMMARY") == (
        "PERF_WALL_SUMMARY v=2 state=clean low=0 recovered=0 still_low=0 power=0 thermal=0 requests=3 "
        "sensors=none na=P1,T1,T2,T3 reason=no-sampler")
    assert any(l.startswith("PERF_RATIO roofline.decode=") for l in lines) and lines[-1] == "ME_PERF PASS valid=3/3 graded=3"
    # sensors() returns None: the same fallback, still exit 0
    _, args = setup(tmp_path, monkeypatch, good_resp)
    monkeypatch.setattr(drv, "wall_window", lambda a, s, t0, t1: ([], None))
    _patch_sensors(monkeypatch, None)
    code, lines = run(capsys, args)
    assert code == 0 and "sensors=none na=P1,T1,T2,T3 reason=no-sampler" in _line(lines, "PERF_WALL_SUMMARY")
    # a non-Linux probe names its own reason
    _, args = setup(tmp_path, monkeypatch, good_resp)
    _nowall(monkeypatch, {**_sens(), "reason": "non-linux"})
    code, lines = run(capsys, args)
    assert code == 0 and "sensors=none na=P1,T1,T2,T3 reason=non-linux" in _line(lines, "PERF_WALL_SUMMARY")


def _radix_retest_run(tmp_path, monkeypatch, capsys, snap, extra=()):
    calls, args = setup(tmp_path, monkeypatch, _slow(1))
    _nowall(monkeypatch)
    BootServer.boots, BootServer.snaps, BootServer.ab_down = [], [snap], False
    monkeypatch.setattr(me_client, "Server", BootServer)
    code, lines = run(capsys, args + SIX_PTS + ["--radix", "on", "--thinking", "off", "--prompt-slack", "0", *extra])
    return calls, code, lines


DIS_ARM = ["--arm-check", "INKLING2-RADIX-CAPTURE|INKLING2-RADIX route=cold reason=disabled"]


def test_retest_disabled_route_is_not_an_arm_fallback(tmp_path, monkeypatch, capsys):
    # rr2 S0 V21/V22 (2026-12-20): the retest's own radix-off route counted as the arm fallback, so PERF_ARM FAIL
    # (fallback_seen == disabled == retested requests), no PERF_RATIO and exit 1 on a clean measurement
    _, code, lines = _radix_retest_run(tmp_path, monkeypatch, capsys, [COLD, RCAP] * 7 + [DISABLED], DIS_ARM)
    assert code == 0, lines
    assert "PERF_ARM ok used=INKLING2-RADIX-CAPTURE" in lines
    assert any(l.startswith("PERF_RATIO roofline.decode=") for l in lines)
    # a disabled route beyond the retested requests is still a fallback (the excuse is capped at the retest count)
    _, code, lines = _radix_retest_run(tmp_path, monkeypatch, capsys, [COLD, RCAP] * 7 + [DISABLED] * 2, DIS_ARM)
    assert code != 0
    assert "PERF_ARM FAIL used=INKLING2-RADIX-CAPTURE used_seen=7 fallback_seen=2 retest_excused=1" in lines
    assert not any(l.startswith("PERF_RATIO") for l in lines)


def test_check_lines_excuses_only_retest_disabled_routes(capsys):
    import types
    a = types.SimpleNamespace(arm_check=["INKLING2-RADIX-CAPTURE|INKLING2-RADIX route=cold reason=disabled"],
                              prefill_floor=None)
    assert drv.check_lines(a, [RCAP, COLD, DISABLED], [], None, 1) is True
    assert drv.check_lines(a, [RCAP, COLD, DISABLED], [], None) is False   # no retest: a disabled route is a fallback
    assert drv.check_lines(a, [RCAP, DISABLED, DISABLED], [], None, 1) is False
    # a non-disabled fallback (route=hit) is never excused by a retest
    b = types.SimpleNamespace(arm_check=["INKLING2-RADIX-CAPTURE|INKLING2-RADIX route=hit"], prefill_floor=None)
    assert drv.check_lines(b, [RCAP, COLD, HIT], [], None, 3) is False
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "PERF_ARM ok used=INKLING2-RADIX-CAPTURE"
    assert out[1] == "PERF_ARM FAIL used=INKLING2-RADIX-CAPTURE used_seen=1 fallback_seen=1"
    assert out[3] == "PERF_ARM FAIL used=INKLING2-RADIX-CAPTURE used_seen=1 fallback_seen=1"


def test_retest_radix_on_disables_radix_for_the_retest_only(tmp_path, monkeypatch, capsys):
    calls, code, lines = _radix_retest_run(tmp_path, monkeypatch, capsys, [COLD, RCAP] * 7 + [DISABLED])
    assert code == 0, lines
    assert len(calls) == 8
    assert calls[7]["extras"] == {"engine.disable_radix": "1"}  # the retest of request 3
    assert all("extras" not in b for b in calls[:7])
    assert "PERF_RADIX_COUNT capture_ok=7 cold=7 hit=0 disabled=1 expect=7 verdict=ok" in lines
    # positive control: a retest the engine did not route as disabled fails the count
    calls, code, lines = _radix_retest_run(tmp_path, monkeypatch, capsys, [COLD, RCAP] * 7)
    assert code != 0 and any(l.startswith("PERF_RADIX_COUNT") and l.endswith("verdict=FAIL") for l in lines)


def test_no_idle_gap_between_a_cases_requests(tmp_path, monkeypatch, capsys):
    _, args = wsetup(tmp_path, monkeypatch, tau=30.0)
    sleeps = []
    t = {"now": 100.0}
    monkeypatch.setattr(drv, "_now", lambda: t["now"])
    monkeypatch.setattr(drv, "_sleep", lambda s: (sleeps.append(s), t.__setitem__("now", t["now"] + s)))
    code, lines = run(capsys, args)
    assert code == 0, lines
    assert sleeps == []  # requests run back to back; only a retest idles (--retest-idle-s)
    cool = [l for l in lines if l.startswith("PERF_COOL ")]
    assert cool[0] == "PERF_COOL v=2 req=0 start_c=na waited_s=0 idle_s=0" and len(cool) == 3
    assert all(" wall=none " in l for l in lines if l.startswith("PERF_POINT "))


def test_retest_idle_sleeps_before_the_retest(tmp_path, monkeypatch, capsys):
    _, args = wsetup(tmp_path, monkeypatch, _slow(1), extra=SIX_PTS + ["--retest-idle-s", "7"])
    sleeps = []
    t = {"now": 100.0}
    monkeypatch.setattr(drv, "_now", lambda: t["now"])
    monkeypatch.setattr(drv, "_sleep", lambda s: (sleeps.append(s), t.__setitem__("now", t["now"] + s)))
    code, lines = run(capsys, args)
    assert code == 0, lines
    assert sleeps[-1] == 7.0 and sleeps.count(7.0) == 1  # one retest idle, after the six measured requests
    assert [l.split()[2] for l in lines if l.startswith("PERF_COOL ")] == [f"req={k}" for k in range(6)]


def test_wall_golden_ratio_spread_trend_unchanged_when_clean(tmp_path, monkeypatch, capsys):
    keys = ("PERF_RATIO", "PERF_SPREAD", "PERF_TREND")
    series = _series(lambda i: 60.0 * (1 - 0.03 * i), lambda i: 1 - 0.03 * i)
    _, args = setup(tmp_path, monkeypatch, series)  # sampler-less run: every rule na
    _nowall(monkeypatch)
    code, base = run(capsys, args + SIX)
    assert code == 0, base
    _, args = wsetup(tmp_path, monkeypatch, series, extra=SIX)  # all rules evaluable, none fires
    code, wall = run(capsys, args)
    assert code == 0, wall
    pick = lambda ls: [l for l in ls if l.startswith(keys)]  # noqa: E731
    assert pick(base) and pick(base) == pick(wall)
    for ls in (base, wall):
        assert "state=clean low=0 " in _line(ls, "PERF_WALL_SUMMARY")
        assert not any(l.startswith("PERF_WALL ") for l in ls)  # no low request: no PERF_WALL line
    assert "sensors=partial" in _line(wall, "PERF_WALL_SUMMARY")


# ---- FIX1 (check review ae9374e02): wall action token, tenant window = the request only, graded label ----
def _import_wall_marks():
    scripts = me_client.REPO / "skills" / "governance" / "harness-monitor" / "scripts"
    sys.path.insert(0, str(scripts))
    try:
        import perf_view
    finally:
        sys.path.remove(str(scripts))
    return perf_view._wall_marks


def test_wall_retested_token_feeds_the_monitor_mark(tmp_path, monkeypatch, capsys):
    # a low request is retested: the PERF_WALL line carries action=retested, the token perf_view marks
    calls, args = wsetup(tmp_path, monkeypatch, _slow(1), extra=["--requests", "6"])
    code, lines = run(capsys, args)
    wl = [l for l in lines if l.startswith("PERF_WALL ")]
    assert len(wl) == 1 and wl[0].endswith(" action=retested"), (code, lines)
    log = tmp_path / "run.log"
    log.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out = _import_wall_marks()(str(log))
    assert out, "perf_wall unimportable or no block"
    for (_ctx, phase), blk in out.items():
        assert [m["req"] for m in blk["marks"]] in ([2], []), (phase, blk)  # [] only when a phase has no tps to relate
    assert any([m["req"] for m in blk["marks"]] == [2] for blk in out.values()), out


def _tenant_cool_run(tmp_path, monkeypatch, capsys, busy_in):
    """The idle gap is 30 s per request, each request takes 30 s; the tenant is busy only during `busy_in`
    ("cool" or "request"). Server cycles grow with the fake clock."""
    calls, args = wsetup(tmp_path, monkeypatch, extra=["--tenant-max-share", "0.9"], tau=30.0)
    monkeypatch.setattr(me_client, "Server", _PidServer)
    t = {"now": 0.0, "busy": 0}
    monkeypatch.setattr(drv, "_now", lambda: t["now"])

    def sleep(s):
        t["now"] += s
        if busy_in == "cool":
            t["busy"] += int(s * 1000)
    monkeypatch.setattr(drv, "_sleep", sleep)
    inner = me_client.http_json

    def http(url, body=None):
        t["now"] += 30.0
        if busy_in == "request":
            t["busy"] += 30000
        return inner(url, body)
    monkeypatch.setattr(me_client, "http_json", http)
    monkeypatch.setattr(drv, "_procfs_ok", lambda: True)
    k = {"n": 0}

    def drm():
        return _drm(int(t["now"] * 1000), [(300, "7", "other", t["busy"], "rcs")])

    def cpu():
        k["n"] += 1
        return _cpu(k["n"])
    sampler = _types.SimpleNamespace(load_csv=lambda p: [], load_windows_log=lambda p: [])
    monkeypatch.setattr(drv, "_prefill_freq", lambda: _types.SimpleNamespace(_drm_cycles=drm, _sampler=lambda: sampler))
    monkeypatch.setattr(drv, "_cpu_snap", cpu)
    code, lines = run(capsys, args)
    return next(l for l in lines if l.startswith("PERF_TENANT ")), lines


def test_tenant_window_excludes_the_cool_gap(tmp_path, monkeypatch, capsys):
    line, lines = _tenant_cool_run(tmp_path, monkeypatch, capsys, "cool")
    assert line.startswith("PERF_TENANT ok max_share=0.000 ") and "windows=3" in line, (line, lines)
    # positive control: busy only during the requests -> the full share of the request window, not halved
    line, lines = _tenant_cool_run(tmp_path, monkeypatch, capsys, "request")
    assert line.startswith("PERF_TENANT busy max_share=1.000 ") and "windows=3" in line, (line, lines)


def test_me_perf_graded_label_counts_every_valid_final_record(tmp_path, monkeypatch, capsys):
    six = ["--requests", "6"]
    _, args = wsetup(tmp_path, monkeypatch, _slow(2), wall_on=lambda k: k in (1, 3), extra=six)
    code, lines = run(capsys, args)
    assert code == 0 and lines[-1] == "ME_PERF PASS valid=6/6 graded=6", lines  # walls and a still-low retest: no exclusion
    _, args = wsetup(tmp_path, monkeypatch, extra=six)
    code, lines = run(capsys, args)
    assert code == 0 and lines[-1] == "ME_PERF PASS valid=6/6 graded=6", lines


# ---- WP-V1: N-concurrent mode (--concurrency N) -------------------------------------------------------------------

def _crec(events, valid=True, reason=None, tokens=None):
    return {"valid": valid, "reason": reason, "events": list(events),
            "completion_tokens": len(events) if tokens is None else tokens}


def test_concurrent_wave_stats_window_and_cover():
    st = drv.wave_stats([_crec([1, 2, 3, 4, 5]), _crec([2, 3, 4, 5, 6])])
    assert st["valid"] and st["w0"] == 2 and st["w1"] == 5 and st["window"] == 3
    assert st["agg"] == pytest.approx((8 - 1) / 3)  # events 2..5 of both requests: 4 + 4
    assert st["cover"] == pytest.approx(0.75) and st["guard"] == pytest.approx(2.0)
    # negative control: a short common window against long per-request spans is cover-invalid, never graded
    st = drv.wave_stats([_crec([0, 1, 2, 3, 4, 5, 6, 7, 8, 9]),
                         _crec([8, 8.5, 9, 9.5, 10, 10.5, 11, 11.5, 12, 12.5, 13])])
    assert not st["valid"] and st["reason"].startswith("cover=") and st["cover"] < drv.COVER_MIN
    # an invalid request makes the wave invalid with that request's reason
    st = drv.wave_stats([_crec([1, 2, 3]), _crec([1, 2, 3], valid=False, reason="bad reply")])
    assert not st["valid"] and st["reason"] == "bad reply"
    # no overlap (W <= 0) is invalid with cover 0
    st = drv.wave_stats([_crec([1, 2]), _crec([5, 6])])
    assert not st["valid"] and st["cover"] == 0.0


def test_concurrent_steps_full_table():
    join4, join3 = f"{drv.JOIN_PREFIX}rid=a n=4", f"{drv.JOIN_PREFIX}rid=a n=3"
    leave = f"{drv.LEAVE_PREFIX}rid=a n=3"
    f = lambda timed: drv.steps_full_wave(timed, 0.0, 10.0, 30.0, 0.2)  # noqa: E731
    assert f([(join4, 5.0)])
    assert f([(join4, 5.0), (leave, 29.995)])          # a leave inside the guard at the window end is allowed
    assert not f([(join4, 5.0), (leave, 29.0)])        # a leave before W end - guard
    assert not f([(join3, 5.0)])                       # only n=3
    assert not f([(join4, 5.0), (join4, 15.0)])        # a join inside W
    assert not f([(join4, -1.0)])                      # a join before the wave's send time is not its own
    assert not f([(join4, None)])                      # no receipt time


def test_concurrent_radix_grouped_counts_interleaved_captures():
    cold = "INKLING2-RADIX route=cold reason=no_match key=x"
    cap = "INKLING2-RADIX-CAPTURE rung=1 stored=1 reason=ok"
    phases = [("warmup", 0.0), ("wave0", 10.0), ("prefill0", 20.0)]
    timed = [(cold, 11.0), (cold, 11.1), (cap, 12.0), (cold, 11.2), (cap, 12.1), (cold, 11.3), (cap, 12.2), (cap, 12.3),
             (cold, 21.0), (cap, 22.0)]
    line, ok = drv.radix_count_grouped(timed, phases, 5)
    assert ok and "capture_ok=5 cold=5 hit=0 disabled=0 expect=5 verdict=ok" in line, line
    # mutation: one capture dropped -> FAIL
    line, ok = drv.radix_count_grouped([x for x in timed if x != (cap, 12.3)], phases, 5)
    assert not ok and "capture_ok=4" in line and line.endswith("verdict=FAIL")
    # positive control: the sequential counter mis-pairs the interleaved lines (it takes the file order, not the time)
    seq = [cold, cold, cap, cold, cap, cold, cap, cap, cold, cap]
    _, seq_ok = drv.radix_count(seq, 5)
    assert not seq_ok
    # smoke expect = N: one wave only
    _, ok = drv.radix_count_grouped([x for x in timed if x[1] < 20.0], phases[:2], 4)
    assert ok


def _evtext(tag, n=40, dashes=0):
    """Varied ASCII words (judge() finds no loop) plus `dashes` em dashes."""
    return f"{tag} " + " ".join(f"{tag}{j}" for j in range(n)) + " —" * dashes


def _evgap_rec(monkeypatch, reasoning, content, gap, ctok=MAX_TOKENS, finish="length"):
    """wave_request on a streamed reply of the given shape that lost `gap` events (events = ctok - gap)."""
    resp = good_resp(0, usage__completion_tokens=ctok)
    resp["choices"][0]["finish_reason"] = finish
    resp["choices"][0]["message"] = {"content": content, "reasoning_content": reasoning}
    monkeypatch.setattr(drv, "stream_request", lambda url, body: (200, resp, [1.0] * (ctok - gap)))
    return drv.wave_request("http://fake", [f"w{i}" for i in range(50)], TARGET, MAX_TOKENS, 1, ["<eos>"], "off", 0,
                            "perf1", "on")


def test_concurrent_event_gap_bound_table():
    assert drv.event_gap_bound("r", "") == ("R", 1, 1)
    assert drv.event_gap_bound("r", "c") == ("RC", 3, 4)
    assert drv.event_gap_bound("", "c") == ("C", 0, 1)
    assert drv.event_gap_bound("", "") == ("none", None, None)


R_TXT, C_TXT = _evtext("think"), _evtext("answer")


@pytest.mark.parametrize("reasoning,content,gap,valid", [
    (R_TXT, "", 1, True),      # (a) the V24 shape: reasoning only, one marker token lost
    (R_TXT, "", 2, False),     # (b)
    (R_TXT, "", 0, False),     # (c) gap 0 < lo 1
    (R_TXT, C_TXT, 3, True), (R_TXT, C_TXT, 4, True), (R_TXT, C_TXT, 2, False), (R_TXT, C_TXT, 5, False),  # (d)
    ("", C_TXT, 0, True), ("", C_TXT, 1, True), ("", C_TXT, 2, False),  # (e)
    ("", C_TXT, -1, False),    # (b') events above tokens
    (_evtext("think", dashes=2), "", 2, False),   # (g) non-ASCII gives no allowance
    ("", _evtext("answer", dashes=1), 2, False),  # (g')
])
def test_concurrent_event_gap_wave_request_matrix(monkeypatch, reasoning, content, gap, valid):
    rec = _evgap_rec(monkeypatch, reasoning, content, gap)
    assert rec["valid"] is valid, rec["reason"]
    if not valid:
        s, lo, hi = drv.event_gap_bound(reasoning, content)
        assert rec["reason"] == f"event-gap gap={gap} lo={lo} hi={hi} (events={MAX_TOKENS - gap} completion_tokens={MAX_TOKENS})"
        st = drv.wave_stats([rec, _crec([1, 2, 3])])
        assert not st["valid"] and st["reason"].startswith("event-gap")
    assert rec["evgap"]["gap"] == gap and rec["evgap"]["nonascii"] == sum(
        1 for ch in reasoning + content if ord(ch) > 127)


def test_concurrent_event_gap_neither_shape_is_invalid_without_a_gap_check(monkeypatch):
    rec = _evgap_rec(monkeypatch, "", "", MAX_TOKENS)  # events []
    assert not rec["valid"] and rec["reason"] == "empty reply text" and rec["evgap"]["shape"] == "none"
    st = drv.wave_stats([rec])
    w = dict(st, t_send=0.0, recs=[rec])
    lines, _, ok = drv.conc_report(1, [w], [])
    assert not ok and lines[0].startswith("PERF_CONC wave=0 valid=false"), lines
    assert lines[1] == "PERF_EVGAP wave=0 req=0 shape=none gap=256 lo=- hi=- nonascii=0", lines


def test_concurrent_event_gap_keeps_judge_reason_first(monkeypatch):
    rec = _evgap_rec(monkeypatch, R_TXT, C_TXT, 6, ctok=300, finish="stop")  # (f)
    assert not rec["valid"] and rec["reason"].startswith("completion_tokens 300 finish_reason stop")
    assert rec["reason"].endswith("; event-gap gap=6 lo=3 hi=4 (events=294 completion_tokens=300)"), rec["reason"]
    rec = _evgap_rec(monkeypatch, R_TXT, C_TXT, 3, ctok=300, finish="stop")  # (d') in bound: judge's reason alone
    assert not rec["valid"] and rec["reason"].startswith("completion_tokens 300") and "event-gap" not in rec["reason"]


def test_concurrent_conc_report_prints_perf_evgap_per_request():
    r0 = {"valid": True, "evgap": {"shape": "R", "gap": 1, "lo": 1, "hi": 1, "nonascii": 0}}
    r1 = {"valid": True, "evgap": {"shape": "RC", "gap": 3, "lo": 3, "hi": 4, "nonascii": 1}}
    r2 = {"valid": False}  # HTTP failure: no evgap
    w = {"valid": False, "reason": "x", "agg": 1.0, "window": 1.0, "cover": 1.0, "guard": 0.0, "t_send": 0.0,
         "w0": 0.0, "w1": 1.0, "recs": [r0, r1, r2]}
    lines, _, _ = drv.conc_report(3, [w], [])
    assert lines[0].startswith("PERF_CONC wave=0")
    assert lines[1:] == ["PERF_EVGAP wave=0 req=0 shape=R gap=1 lo=1 hi=1 nonascii=0",
                         "PERF_EVGAP wave=0 req=1 shape=RC gap=3 lo=3 hi=4 nonascii=1",
                         "PERF_EVGAP wave=0 req=2 shape=none gap=- lo=- hi=- nonascii=0"]


class TimedServer(FakeServer):
    lines = []

    def snapshot_timed(self):
        return list(TimedServer.lines)

    def snapshot(self):
        return [l for l, _ in TimedServer.lines]


CONC_ARGS = ["--smoke", "--max-tokens", "64", "--concurrency", "4", "--radix", "on"]


def _conc_stream(monkeypatch, events_per_req=64, drop=None):
    base = 1000.0

    def stream(url, body):
        rid = body["execution_plan"]["lineage"]["request_id"]
        j = (int(rid[4:].rstrip("r")) - 1) % 4
        ev = [base + 10 + 0.1 * i + 0.001 * j for i in range(events_per_req)]
        if drop == j:
            ev = ev[:-2]  # content-only reply (shape C, hi 1): 2 lost events is out of bound
        return 200, good_resp(0, usage__prompt_tokens=7842, usage__completion_tokens=events_per_req,
                              laiath_metrics__actual_prefill_tokens=7842), ev

    monkeypatch.setattr(drv, "stream_request", stream)
    monkeypatch.setattr(drv, "_mono", lambda: base)


def _conc_server(monkeypatch, extra_lines=(), join=True):
    cold = "INKLING2-RADIX route=cold reason=no_match key=x"
    cap = "INKLING2-RADIX-CAPTURE rung=1 stored=1 reason=ok"
    TimedServer.lines = ([(f"{drv.JOIN_PREFIX}rid=a n=4", 1005.0)] if join else []) \
        + [(cold, 1006.0)] * 4 + [(cap, 1007.0)] * 4 + list(extra_lines) \
        + [(f"{drv.LEAVE_PREFIX}rid=a n=3", 1100.0)]
    monkeypatch.setattr(me_client, "Server", TimedServer)


def setup_conc(tmp_path, monkeypatch, make_resp):
    """setup() with a platform-derived basis derived for batch 4 (the driver refuses batch != N)."""
    calls, args = setup(tmp_path, monkeypatch, make_resp)
    pd = Path(args[args.index("--platform-derived") + 1])
    d = json.loads(pd.read_text())
    d["batch"] = 4
    pd.write_text(json.dumps(d))
    return calls, args


def test_concurrent_smoke_prints_perf_conc_and_no_ratio(tmp_path, monkeypatch, capsys):
    _, args = setup_conc(tmp_path, monkeypatch, good_resp)
    _conc_stream(monkeypatch)
    _conc_server(monkeypatch)
    code, lines = run(capsys, args + CONC_ARGS)
    assert code == 0, lines
    assert lines[-1] == "ME_PERF SMOKE-PASS"
    summ = [l for l in lines if l.startswith("PERF_CONC n=")]
    assert len(summ) == 1 and "n=4 waves=1 valid=1" in summ[0] and "steps_full=1" in summ[0], lines
    assert any(l.startswith("PERF_CONC wave=0 valid=true") and "steps_full=true" in l for l in lines)
    assert any(l.startswith("PERF_RADIX_COUNT") and "expect=4 verdict=ok" in l for l in lines), lines
    assert not any("PERF_RATIO" in l for l in lines)


def test_concurrent_wave_without_its_own_join_fails(tmp_path, monkeypatch, capsys):
    _, args = setup_conc(tmp_path, monkeypatch, good_resp)
    _conc_stream(monkeypatch)
    _conc_server(monkeypatch, join=False)
    code, lines = run(capsys, args + CONC_ARGS)
    assert code == 1 and lines[-1] == "ME_PERF SMOKE-FAIL", lines
    assert any(l.startswith("PERF_CONC wave=0") and "steps_full=false" in l for l in lines)


def test_concurrent_event_count_mismatch_fails_the_wave(tmp_path, monkeypatch, capsys):
    _, args = setup_conc(tmp_path, monkeypatch, good_resp)
    _conc_stream(monkeypatch, drop=2)
    _conc_server(monkeypatch)
    code, lines = run(capsys, args + CONC_ARGS)
    assert code == 1, lines
    assert any(l.startswith("PERF_CONC wave=0 valid=false") and "event-gap" in l for l in lines), lines


def test_concurrent_arm_check_fails_on_a_cascade_line_anywhere(tmp_path, monkeypatch, capsys):
    arm = ["--arm-check", "INKLING2-BATCH step n=4|INKLING2-CASCADE"]
    step = ("INKLING2-BATCH step n=4 ", 1010.5)
    _, args = setup_conc(tmp_path, monkeypatch, good_resp)
    _conc_stream(monkeypatch)
    _conc_server(monkeypatch, [step])
    code, lines = run(capsys, args + CONC_ARGS + arm)
    assert code == 0 and any(l.startswith("PERF_ARM ok") for l in lines), lines
    # negative control: a cascade line anywhere in the log fails the arm
    _, args = setup_conc(tmp_path, monkeypatch, good_resp)
    _conc_server(monkeypatch, [step, ("INKLING2-CASCADE used n=4", 1011.0)])
    code, lines = run(capsys, args + CONC_ARGS + arm)
    assert code == 1 and any(l.startswith("PERF_ARM FAIL") for l in lines), lines


def test_concurrent_basis_refusal_batch_must_equal_n(tmp_path, monkeypatch, capsys):
    _, args = setup(tmp_path, monkeypatch, good_resp)
    pd = Path(args[args.index("--platform-derived") + 1])
    d = json.loads(pd.read_text())
    d["batch"] = 1
    pd.write_text(json.dumps(d))
    code, lines = run(capsys, args + ["--concurrency", "4"])
    assert code == 1 and "PERF_CONC FAIL batch=1 n=4" in lines, lines
    # an absent batch key counts as 1
    del d["batch"]
    pd.write_text(json.dumps(d))
    code, lines = run(capsys, args + ["--concurrency", "4"])
    assert code == 1 and "PERF_CONC FAIL batch=1 n=4" in lines, lines
    # positive control: N=1 is not refused
    code, lines = run(capsys, args)
    assert code == 0 and not any(l.startswith("PERF_CONC") for l in lines), lines


# ---- FIX1: the non-smoke N = 4 concurrent path (low-wave retest, tenant windows, radix expect 16, steps_full n=<N>) ----
# HOOK-CHANGE-TRIAGE 2026-12-21 FIX1 (check review 4c15d45b0, MED plan-deviation WP-V1:35): tests added only, no existing
# assertion changed. verdict: ADDED
_FX_N, _FX_R, _FX_P = 4, 3, 3
_FX_AGG = 1017 / (255 * 0.125 - 3 / 128)   # 4 requests, 256 events at 0.125 s, request j shifted j/128 s (exact binary)


class _FxServer(FakeServer):
    timed_fn = None

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.proc = _types.SimpleNamespace(pid=T_SRV)

    def snapshot_timed(self):
        return type(self).timed_fn()

    def snapshot(self):
        return [l for l, _ in self.snapshot_timed()]


def _fx_lines(monos, retest):
    """Server log lines with receipt times from the fake monotonic call sequence: [warmup, (phase, send) x R,
    prefill phases x P] plus [phase, send] of a retested wave. Every line lies before the next phase start."""
    cold = "INKLING2-RADIX route=cold reason=no_match key=x"
    cap = "INKLING2-RADIX-CAPTURE rung=1 stored=1 reason=ok"
    out = []
    if monos:
        out += [(cold, monos[0] + 10), (cap, monos[0] + 20)]
    for k in range(_FX_R):
        if len(monos) <= 2 + 2 * k:
            break
        s = monos[2 + 2 * k]
        out += [(cold, s + 3)] * _FX_N + [(f"{drv.JOIN_PREFIX}rid=a n={_FX_N}", s + 5)] + [(cap, s + 6)] * _FX_N
        out += [(f"{drv.LEAVE_PREFIX}rid=a n={_FX_N - 1}", s + 90)]
    for j in range(_FX_P):
        if len(monos) > 1 + 2 * _FX_R + j:
            p = monos[1 + 2 * _FX_R + j]
            out += [(cold, p + 10), (cap, p + 20)]
    i = 2 + 2 * _FX_R + _FX_P
    if retest and len(monos) > i:
        s = monos[i]
        out += [("INKLING2-RADIX route=cold reason=disabled key=x", s + 3)] * _FX_N
        out += [(f"{drv.JOIN_PREFIX}rid=a n={_FX_N}", s + 5), (f"{drv.LEAVE_PREFIX}rid=a n={_FX_N - 1}", s + 90)]
    return out


def _fx_run(tmp_path, monkeypatch, capsys, low_wave=None):
    import itertools
    _, args = setup_conc(tmp_path, monkeypatch, lambda i: good_resp(0))
    _nowall(monkeypatch)
    st, monos, bodies = {"t": 0.0}, [], []

    def mono():  # each call advances 100 s: phases, wave sends and lines are distinct and ordered
        st["t"] += 100.0
        monos.append(st["t"])
        return st["t"]

    def stream(url, body):
        bodies.append(body)
        rid = body["execution_plan"]["lineage"]["request_id"]
        n = int(rid[4:].rstrip("r")) - 1
        k, j = n // _FX_N, n % _FX_N
        gap = 0.25 if (k == low_wave and not rid.endswith("r")) else 0.125
        return 200, good_resp(0), [st["t"] + 10 + gap * i + j / 128 for i in range(MAX_TOKENS)]

    monkeypatch.setattr(drv, "_mono", mono)
    monkeypatch.setattr(drv, "stream_request", stream)
    _FxServer.timed_fn = staticmethod(lambda: _fx_lines(monos, low_wave is not None))
    monkeypatch.setattr(me_client, "Server", _FxServer)
    drm, cpu = itertools.count(), itertools.count()
    monkeypatch.setattr(drv, "_procfs_ok", lambda: True)
    monkeypatch.setattr(drv, "_prefill_freq", lambda: _types.SimpleNamespace(_drm_cycles=lambda: _drm(1000 * next(drm))))
    monkeypatch.setattr(drv, "_cpu_snap", lambda: _cpu(next(cpu)))
    args = args + ["--concurrency", str(_FX_N), "--requests", str(_FX_R), "--prefill-requests", str(_FX_P),
                   "--prefill-max-tokens", str(MAX_TOKENS), "--radix", "on", "--tenant-max-share", "0.05",
                   "--seeds", ",".join(str(i) for i in range(1, _FX_N * _FX_R + _FX_P + 1)),
                   "--metric", "decode=decode_8192", "--metric", "prefill=prefill_8192"]
    code, lines = run(capsys, args)
    return code, lines, bodies


def test_concurrent_full_run_n4_grades_waves_windows_and_radix(tmp_path, monkeypatch, capsys):
    code, lines, bodies = _fx_run(tmp_path, monkeypatch, capsys)
    assert code == 0, lines
    assert lines[-1] == "ME_PERF PASS valid=15/15 graded=15", lines[-3:]
    summ = _line(lines, "PERF_CONC n=")
    assert "n=4 waves=3 valid=3" in summ and "steps_full=3" in summ, summ
    assert sum(l.startswith("PERF_CONC wave=") and "steps_full=true" in l for l in lines) == 3
    assert not any(l.startswith("PERF_CONC_RETEST") for l in lines)
    assert "expect=16 verdict=ok" in _line(lines, "PERF_RADIX_COUNT"), lines
    assert "capture_ok=16 cold=16 hit=0 disabled=0 " in _line(lines, "PERF_RADIX_COUNT")
    t = _line(lines, "PERF_TENANT ")
    assert t.startswith("PERF_TENANT ok ") and " windows=6 " in t, t
    m = re.match(r"PERF_RATIO roofline\.decode_8192=(\S+) base=(\S+) ratio=(\S+)$",
                 _line(lines, "PERF_RATIO roofline.decode_8192="))
    assert m and float(m.group(1)) == pytest.approx(_FX_AGG) and float(m.group(2)) == DEC_BASE
    assert float(m.group(3)) == pytest.approx(_FX_AGG / DEC_BASE)
    # the clock is computed from the P = 3 solo prefill records only (a wave record would make windows=15)
    assert re.search(r"PERF_CLOCK_WARN prefill no-clock .* windows=3 ", _line(lines, "PERF_CLOCK_WARN prefill"))
    assert not any(b["execution_plan"]["lineage"]["request_id"].endswith("r") for b in bodies)


def test_concurrent_low_wave_is_retested_whole_with_radix_off(tmp_path, monkeypatch, capsys):
    code, lines, bodies = _fx_run(tmp_path, monkeypatch, capsys, low_wave=1)
    assert code == 0, lines
    rt = _line(lines, "PERF_CONC_RETEST ")
    m = re.match(r"PERF_CONC_RETEST wave=1 first_agg=(\S+) bound=(\S+) retest_agg=(\S+) outcome=recovered "
                 r"action=retested requests=4$", rt)
    assert m, rt
    assert float(m.group(1)) < 0.9 * _FX_AGG and m.group(2) == f"{0.9 * _FX_AGG:.3f}" and m.group(3) == f"{_FX_AGG:.3f}", rt
    # the retest requests are the whole wave, each with radix off; no first-pass request carries the opt-out
    rb = [b for b in bodies if b["execution_plan"]["lineage"]["request_id"].endswith("r")]
    assert len(rb) == 4 and all(b["extras"] == {"engine.disable_radix": "1"} for b in rb)
    assert not any(b.get("extras") for b in bodies if b not in rb)
    assert lines[-1] == "ME_PERF PASS valid=15/15 graded=15", lines[-3:]
    assert "waves=3 valid=3" in _line(lines, "PERF_CONC n=") and "steps_full=3" in _line(lines, "PERF_CONC n=")
    # the retest wave replaced wave 1: the graded decode point is the median of three equal aggregates
    dec = _line(lines, "PERF_RATIO roofline.decode_8192=")
    assert float(re.match(r"PERF_RATIO roofline\.decode_8192=(\S+) ", dec).group(1)) == pytest.approx(_FX_AGG)
    rc = _line(lines, "PERF_RADIX_COUNT")
    assert "capture_ok=16 cold=16 hit=0 disabled=4 expect=16 verdict=ok" in rc, rc
    t = _line(lines, "PERF_TENANT ")
    assert t.startswith("PERF_TENANT ok ") and " windows=6 " in t, t  # the retest replaces window 1, never adds one


def test_concurrent_radix_grouped_expect_16_table():
    cold = "INKLING2-RADIX route=cold reason=no_match key=x"
    cap = "INKLING2-RADIX-CAPTURE rung=1 stored=1 reason=ok"
    dis = "INKLING2-RADIX route=cold reason=disabled key=x"
    phases = [("warmup", 0.0)] + [(f"wave{k}", 100.0 * (k + 1)) for k in range(3)] \
        + [(f"prefill{j}", 400.0 + 100.0 * j) for j in range(3)]
    timed = [(cold, 10.0), (cap, 20.0)]
    for k in range(3):
        timed += [(cold, 100.0 * (k + 1) + 3)] * 4 + [(cap, 100.0 * (k + 1) + 6)] * 4
    for j in range(3):
        timed += [(cold, 400.0 + 100.0 * j + 10), (cap, 400.0 + 100.0 * j + 20)]
    line, ok = drv.radix_count_grouped(timed, phases, 16)
    assert ok and "capture_ok=16 cold=16 hit=0 disabled=0 expect=16 verdict=ok" in line, line
    # a retested wave: 4 disabled routes, counted only against `retested`
    line, ok = drv.radix_count_grouped(timed + [(dis, 750.0)] * 4, phases, 16, retested=4)
    assert ok and "disabled=4" in line, line
    _, ok = drv.radix_count_grouped(timed + [(dis, 750.0)] * 4, phases, 16, retested=0)
    assert not ok
    # negative control: a missing capture, or one moved into another wave's group, fails; expect 15 does not match 16
    _, ok = drv.radix_count_grouped([x for x in timed if x != (cap, 20.0)], phases, 16)
    assert not ok
    moved = list(timed)
    moved.remove((cap, 206.0))
    moved.append((cap, 106.0))
    line, ok = drv.radix_count_grouped(moved, phases, 16)
    assert not ok and "capture_ok=15" in line, line
    _, ok = drv.radix_count_grouped(timed, phases, 15)
    assert not ok


def test_concurrent_steps_full_wave_matches_its_own_n():
    j2, j4, j20 = (f"{drv.JOIN_PREFIX}rid=a n={n}" for n in (2, 4, 20))
    assert drv.steps_full_wave([(j2, 5.0)], 0.0, 10.0, 30.0, 0.2, 2)
    assert not drv.steps_full_wave([(j2, 5.0)], 0.0, 10.0, 30.0, 0.2, 4)   # N = 4 does not accept a join n=2
    assert not drv.steps_full_wave([(j4, 5.0)], 0.0, 10.0, 30.0, 0.2, 2)
    assert not drv.steps_full_wave([(j20, 5.0)], 0.0, 10.0, 30.0, 0.2, 2)  # n=20 is not n=2
    assert drv.steps_full_wave([(j4, 5.0)], 0.0, 10.0, 30.0, 0.2)          # the default n=4 is unchanged
    w = {"valid": True, "agg": 1.0, "window": 20.0, "cover": 1.0, "guard": 0.2, "reason": None,
         "t_send": 0.0, "w0": 10.0, "w1": 30.0}
    _, summ, ok = drv.conc_report(2, [dict(w)], [(j2, 5.0)])
    assert ok and "PERF_CONC n=2 waves=1 valid=1" in summ and "steps_full=1" in summ, summ
    _, summ, ok = drv.conc_report(4, [dict(w)], [(j2, 5.0)])
    assert not ok and "steps_full=0" in summ, summ


# ---- --steps-source spec-done: steps_full from the batched speculative SPEC-DONE lines ----
def _done(rid, batch=2):
    return f"SPEC-DONE req={rid} path=dflash2 finish=length tokens=64 drafted=40 accepted=30 batch={batch}"


def test_spec_done_steps_full_table():
    f = lambda timed: drv.steps_full_spec_done(timed, ["perf1", "perf2"], 10.0, 30.0, 0.2, 2)  # noqa: E731
    a, b = (_done("perf1"), 31.0), (_done("perf2"), 32.0)
    assert f([a, b])
    assert not f([a, (_done("perf2", 1), 32.0)])              # one member never shared a verify round
    assert not f([a, (_done("perf2", 20), 32.0)])             # batch=20 is not batch=2
    assert not f([a, b, b])                                   # two lines for one member
    assert not f([a])                                         # a member is missing
    assert not f([a, (_done("perf2"), 29.0)])                 # received inside [w0, w1 - guard]
    assert f([a, (_done("perf2"), 29.995)])                   # received after w1 - guard
    assert f([a, (_done("perf2"), None)])                     # no receipt time: batch test only
    assert not f([a, (_done("perf2", 1), None)])
    assert f([a, b, (_done("perf10", 1), 15.0), (_done("perf1r", 1), 15.0)])  # another request's line is ignored
    assert not drv.steps_full_spec_done([a, b], [], 10.0, 30.0, 0.2, 2)       # no ids: nothing was shown


def _burst_wave(rounds=40):
    """Two members, one verify round every 30 ms emitting 4 tokens 0.05 ms apart; member 0 finishes first (it is W end)."""
    recs = []
    for j in range(2):
        ev = [100.0 + 0.01 * j + 0.03 * k + 0.00005 * i for k in range(rounds) for i in range(4)]
        recs.append({"valid": True, "reason": None, "events": ev, "features": {"m5_cycles": rounds}})
    st = drv.wave_stats(recs)
    st.update(t_send=99.0, recs=recs, rids=["perf1", "perf2"])
    return st


def test_spec_done_conc_report_burst_stream_uses_a_two_round_guard():
    w = _burst_wave()
    assert w["valid"] and w["guard"] < 0.001  # the pooled median gap is inside a burst
    late = (_done("perf2"), w["w1"] + 0.05)
    near = [(_done("perf1"), w["w1"] - 0.0005), late]
    assert not drv.steps_full_spec_done(near, w["rids"], w["w0"], w["w1"], w["guard"], 2)  # control: event-gap guard
    one = dict(w)
    lines, summ, ok = drv.conc_report(2, [one], near, source="spec-done")
    assert ok and one["steps_ok"] and "steps_full=1" in summ, summ
    assert one["guard"] == pytest.approx(2 * (39 * 0.03 + 0.00015) / 40)
    assert "steps_full=true" in lines[0] and f"guard_ms={one['guard'] * 1000:.1f} " in lines[0]
    assert f"steps_guard_ms={one['guard'] * 1000:.1f}" in summ
    early = [(_done("perf1"), w["w1"] - 0.075), late]  # 2.5 rounds before W end
    _, summ, ok = drv.conc_report(2, [dict(w)], early, source="spec-done")
    assert not ok and "steps_full=0" in summ, summ


@pytest.mark.parametrize("bad", [{"m5_cycles": 0}, {}])
def test_spec_done_member_without_round_count_fails(bad):
    w = _burst_wave()
    done = [(_done(r), w["w1"] + 0.05) for r in w["rids"]]
    assert drv.conc_report(2, [dict(w)], done, source="spec-done")[2]
    w["recs"][1]["features"] = bad
    _, summ, ok = drv.conc_report(2, [w], done, source="spec-done")
    assert not ok and "steps_full=0" in summ, summ


def test_steps_source_default_inkling_join_unchanged():
    w = {"valid": True, "agg": 1.0, "window": 20.0, "cover": 1.0, "guard": 0.2, "reason": None,
         "t_send": 0.0, "w0": 10.0, "w1": 30.0}
    timed = [(f"{drv.JOIN_PREFIX}rid=a n=2", 5.0), (_done("perf1", 1), 15.0)]
    a, b = dict(w), dict(w)
    default = drv.conc_report(2, [a], timed)
    assert default == drv.conc_report(2, [b], timed, source="inkling2")
    assert default[2] and "steps_full=1" in default[1] and a["guard"] == 0.2


@pytest.mark.parametrize("source,code_want", [("spec-done", 0), ("inkling2", 1)])
def test_steps_source_driver_smoke(tmp_path, monkeypatch, capsys, source, code_want):
    _, args = setup_conc(tmp_path, monkeypatch, good_resp)
    _conc_stream(monkeypatch)
    base_stream = drv.stream_request

    def stream(url, body):
        status, resp, ev = base_stream(url, body)
        resp["laiath_metrics"]["features"] = {"m5_cycles": 16}
        return status, resp, ev

    monkeypatch.setattr(drv, "stream_request", stream)
    _conc_server(monkeypatch, extra_lines=[(_done(f"perf{j}", 4), 1100.0) for j in range(1, 5)], join=False)
    code, lines = run(capsys, args + CONC_ARGS + ["--steps-source", source])
    assert code == code_want, lines
    full = 1 if source == "spec-done" else 0
    assert f"steps_full={full} " in _line(lines, "PERF_CONC n="), lines
    assert lines.count("PERF_STEPS source=spec-done") == full
    if full:
        at = lines.index("PERF_STEPS source=spec-done")
        assert lines[at + 1].startswith("PERF_CONC wave=0"), lines
