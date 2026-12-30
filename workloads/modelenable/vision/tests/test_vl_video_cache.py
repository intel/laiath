# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""WP-VS1q1 selftest: verdict logic of vl_video_cache.py (U1) and the frame extractor (U2, names contain `extract`).

No GPU, no network. Every invariant test has a mutated input under which it fails (the DIVERGE / ok=0 rows are the
positive controls of the EQUAL / ok=1 rows)."""

import collections
import contextlib
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import types
import unittest
from unittest import mock

VISION = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.abspath(os.path.join(VISION, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, ".laiath", "scripts"))


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(VISION, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


vlc = load("vl_video_cache")
MK = ["<|im_end|>", "<|vision_start|>", "<|video_pad|>"]


def tk(tok, other, gap):
    """Token entry: chosen `tok`, rank-2 `other`, top1 - top2 logprob = gap."""
    return (tok, [(tok, -0.1), (other, -0.1 - gap)])


def seq(n, gap=9.0):
    return [tk(f"t{i}", f"u{i}", gap) for i in range(n)]


def reply(toks=None, text="x", hit=False, snap=0, kv=0, replayed=0, pt=1000, status=200, finish="stop"):
    return {"status": status, "text": text, "content": text, "finish": finish, "toks": toks if toks is not None else seq(30),
            "radix_hit": hit, "snap": snap, "kv": kv, "replayed": replayed, "prompt_tokens": pt}


def fork(i, base_gap=1.0, test_gap=1.0, swap=True, n=40):
    """(ref, test) token lists that fork at index i."""
    ref, test = seq(n), seq(n)
    ref[i] = tk("A", "B" if swap else "Z", base_gap)
    test[i] = tk("B", "A" if swap else "Y", test_gap)
    return ref, test


def pair(ref, test, seg=(100, 200), src="off", **kw):
    kw.setdefault("count_hit", True)
    return vlc.make_pair("radix", "c1", ref, test, seg, src, mk=MK, **kw)


class VerdictTable(unittest.TestCase):
    def test_equal(self):
        self.assertEqual(vlc.pair_verdict(seq(30), seq(30)), ("EQUAL", -1))

    def test_near_tie_needs_swap_margin_and_index(self):
        r, t = fork(20)
        self.assertEqual(vlc.pair_verdict(r, t), ("NEAR_TIE", 20))
        r, t = fork(vlc.NEAR_TIE_MIN_INDEX)
        self.assertEqual(vlc.pair_verdict(r, t)[0], "NEAR_TIE")

    def test_diverge_controls(self):
        r, t = fork(20, swap=False)  # margin ok on both sides, no rank-2 swap
        self.assertEqual(vlc.pair_verdict(r, t), ("DIVERGE", 20))
        r, t = fork(5)  # swap and margin ok but a fork before index 16
        self.assertEqual(vlc.pair_verdict(r, t), ("DIVERGE", 5))
        r, t = fork(20, base_gap=3.6)  # margin on one side not below 3.5
        self.assertEqual(vlc.pair_verdict(r, t)[0], "DIVERGE")
        r, t = fork(20, test_gap=3.5)  # exactly the margin is not a near tie
        self.assertEqual(vlc.pair_verdict(r, t)[0], "DIVERGE")
        self.assertEqual(vlc.pair_verdict([], seq(30)), ("DIVERGE", 0))  # missing logprob list
        self.assertEqual(vlc.pair_verdict(seq(30), [])[0], "DIVERGE")
        self.assertEqual(vlc.pair_verdict(seq(30), seq(25))[0], "DIVERGE")  # truncation
        wrong = [tk(f"w{i}", f"v{i}", 9.0) for i in range(30)]  # wrong-content pair
        self.assertEqual(vlc.pair_verdict(seq(30), wrong), ("DIVERGE", 0))

    def test_text_verdict(self):
        self.assertEqual(vlc.text_verdict("abc", "abc"), ("EQUAL", -1))
        self.assertEqual(vlc.text_verdict("abc", "abd"), ("DIVERGE", 2))
        self.assertEqual(vlc.text_verdict("", "")[0], "DIVERGE")


class LegRules(unittest.TestCase):
    def pairs(self, verdicts, **kw):
        out = []
        for v in verdicts:
            p = pair(reply(), reply(hit=True, snap=200, replayed=800), **kw)
            p["verdict"] = v
            out.append(p)
        return out

    def test_near_tie_cap(self):
        ok = lambda v: vlc.summarize("radix", self.pairs(v), 20)[1]
        self.assertTrue(ok(["EQUAL"] * 18 + ["NEAR_TIE"] * 2))  # pairs // 10 = 2 flips are ok
        self.assertFalse(ok(["EQUAL"] * 17 + ["NEAR_TIE"] * 3))
        small = lambda v: vlc.summarize("radix", self.pairs(v), 2)[1]
        self.assertTrue(small(["EQUAL", "NEAR_TIE"]))  # max(1, ...) allows one flip in 2 pairs
        self.assertFalse(small(["NEAR_TIE", "NEAR_TIE"]))
        self.assertFalse(ok(["EQUAL"] * 19 + ["DIVERGE"]))

    def test_leg_line_and_want_hits(self):
        line, ok = vlc.summarize("radix", self.pairs(["EQUAL"] * 2), 2)
        self.assertTrue(ok)
        self.assertRegex(line, r"^VLC LEG leg=radix pairs=2 equal=2 near_tie=0 diverge=0 hits=2 want_hits=2 leak=0 rep=0 ok=1$")
        line, ok = vlc.summarize("radix", self.pairs(["EQUAL"] * 2), 1)  # want_hits mismatch
        self.assertFalse(ok)
        self.assertTrue(line.endswith("ok=0"))
        _, ok = vlc.summarize("radix", [], 0)
        self.assertFalse(ok)

    def test_leak_and_repetition(self):
        self.assertTrue(vlc.has_leak("a <|im_end|> b", MK))
        self.assertFalse(vlc.has_leak("plain text", MK))
        self.assertTrue(vlc.has_rep(("one two three four " * 8).strip()))
        self.assertFalse(vlc.has_rep(("one two three four " * 7).strip()))
        bad = pair(reply(text="x <|video_pad|>"), reply(hit=True, snap=200, replayed=800))
        self.assertEqual(bad["leak"], 1)
        self.assertFalse(vlc.summarize("radix", [bad], 1)[1])
        loop = pair(reply(), reply(text=("a b c d " * 9), hit=True, snap=200, replayed=800))
        self.assertEqual(loop["rep"], 1)

    def test_classification_on_snap_only(self):
        self.assertEqual(vlc.classify(True, 200, 100, 200), "hit")
        self.assertEqual(vlc.classify(True, 100, 100, 200), "cold")
        self.assertEqual(vlc.classify(True, 150, 100, 200), "midenv")
        self.assertEqual(vlc.classify(False, 300, 100, 200), "cold")
        # kv >= seg_end > snap is midenv, never hit
        p = pair(reply(), reply(hit=True, snap=150, kv=256, replayed=850))
        self.assertEqual((p["cls"], p["hit"], p["hit_ok"]), ("midenv", 0, 0))
        p = pair(reply(), reply(hit=True, snap=150, kv=256, replayed=850), hit_classes=("hit", "midenv"))
        self.assertEqual(p["hit_ok"], 1)
        p = pair(reply(), reply(hit=True, snap=256, kv=256, replayed=744))
        self.assertEqual((p["cls"], p["hit"], p["hit_ok"]), ("hit", 1, 1))

    def test_integrity_reasons(self):
        good = pair(reply(), reply(hit=True, snap=256, replayed=744))
        self.assertEqual(good["why"], [])
        self.assertTrue(pair(reply(), reply(hit=True, snap=256, replayed=700))["why"])  # snap + replayed != prompt_tokens
        self.assertTrue(pair(reply(pt=1000), reply(hit=True, snap=256, replayed=700, pt=900))["why"])  # unequal prompt_tokens
        self.assertTrue(pair(reply(), reply(), seg=(0, 0))["why"])  # seg_end == 0
        self.assertTrue(pair(reply(), reply(), src="hit")["why"])  # seg from a hit request
        self.assertTrue(pair(reply(hit=True, snap=64, replayed=936), reply())["why"])  # the off request hit the radix tree
        self.assertTrue(pair(reply(), reply(status=500))["why"])
        self.assertTrue(pair(reply(), reply(finish="content_filter"))["why"])
        self.assertFalse(vlc.summarize("radix", [pair(reply(), reply(hit=True, snap=256, replayed=700))], 1)[1])

    def test_control(self):
        d = lambda fd, v="DIVERGE": dict(pair(reply(), reply(text="y")), verdict=v, first_diff=fd)
        self.assertEqual(vlc.control_summary([d(3), d(40)]), ("VLC CONTROL pairs=2 diverge=2 ok=1", True))
        self.assertFalse(vlc.control_summary([d(3), d(64)])[1])  # first_diff must be < 64
        self.assertFalse(vlc.control_summary([d(3), d(40, "EQUAL")])[1])
        self.assertFalse(vlc.control_summary([d(3), d(40, "NEAR_TIE")])[1])
        self.assertFalse(vlc.control_summary([d(3)])[1])

    def test_control_not_vacuous(self):
        blank = [("", [])] * 5
        ok = lambda ref, test: vlc.control_summary([pair(ref, test), pair(ref, test)])[0]
        # two replies with no token strings and identical text: no content was compared
        self.assertTrue(ok(reply(toks=blank), reply(toks=blank)).endswith("diverge=2 ok=0"))
        # non-empty tokens, different token lists, identical text: the control proves nothing
        wrong = [tk(f"w{i}", f"v{i}", 9.0) for i in range(30)]
        self.assertTrue(ok(reply(), reply(toks=wrong)).endswith("diverge=2 ok=0"))
        # positive control: same tokens differing, texts differ -> ok=1
        self.assertTrue(ok(reply(), reply(toks=wrong, text="y")).endswith("diverge=2 ok=1"))

    def test_blank_tokens_and_text_mismatch(self):
        blank = [("", [])] * 5
        self.assertEqual(vlc.pair_verdict(blank, blank), ("DIVERGE", 0))
        self.assertEqual(vlc.pair_verdict(seq(5), seq(5))[0], "EQUAL")  # control: non-blank equal lists
        p = pair(reply(text="a"), reply(text="b"))  # equal token lists, different text
        self.assertEqual((p["verdict"], p["first_diff"]), ("DIVERGE", 0))
        self.assertIn("text-mismatch", p["why"])
        self.assertEqual(pair(reply(text="a"), reply(text="a"))["verdict"], "EQUAL")

    def test_extra_why_keeps_pair_count(self):
        p = pair(reply(), reply(), extra_why=["hit-vs-cold=DIVERGE@3"])
        self.assertIn("hit-vs-cold=DIVERGE@3", p["why"])
        self.assertFalse(vlc.summarize("radix", [p, p], 0)[1])

    def test_resp_line_echo(self):
        import contextlib
        import io

        class Srv:
            base = "http://x"

            def snapshot(self):
                return []

        resp = {"choices": [{"message": {"content": "hi"}, "finish_reason": "stop",
                             "logprobs": {"content": [{"token": "h", "top_logprobs": [{"token": "h", "logprob": -0.5}]}]}}],
                "usage": {"prompt_tokens": 9}}
        real = vlc.me_client.http_json
        vlc.me_client.http_json = lambda url, body: (200, resp)
        try:
            a = vlc.parse_args(["--legs", "radix", "--exe", "e", "--gguf", "g", "--mmproj", "m", "--fixtures", "f", "--out", "o"])
            x = vlc.Ctx(a, Srv(), {}, [], [])
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                x.ask([{"role": "user", "content": "q"}], "t1")
                x.ask([{"role": "user", "content": "q"}], "t2")
        finally:
            vlc.me_client.http_json = real
        lines = [l for l in buf.getvalue().splitlines() if l.startswith("VLC_RESP tag=")]
        self.assertEqual(len(lines), 2)
        m = re.match(r"^VLC_RESP tag=vlc-1-t1 status=200 body=(\{.*\})$", lines[0])
        body = json.loads(m.group(1))
        self.assertEqual((body["text"], body["finish"], body["prompt_tokens"]), ("hi", "stop", 9))
        self.assertEqual(body["toks"], [["h", [["h", -0.5]]]])
        self.assertFalse(lines[0].startswith("VLC PAIR"))  # control: not an evidence_required line shape

    def test_requests_thinking_off(self):
        # V02 20261224T020203Z: thinking-on replies were 128 reasoning tokens, which carry no logprobs, so every
        # token list was empty and every pair DIVERGE@0. Every request the driver sends turns thinking off.
        class Srv:
            base = "http://x"

            def snapshot(self):
                return []

        bodies = []
        real = vlc.me_client.http_json
        vlc.me_client.http_json = lambda url, body: (bodies.append(body), (200, {}))[1]
        try:
            a = vlc.parse_args(["--legs", "radix", "--exe", "e", "--gguf", "g", "--mmproj", "m", "--fixtures", "f", "--out", "o"])
            x = vlc.Ctx(a, Srv(), {}, [], [])
            import contextlib
            import io
            with contextlib.redirect_stdout(io.StringIO()):
                x.ask([{"role": "user", "content": "q"}], "t1")
                x.ask([{"role": "user", "content": "q"}], "t2", vlc.RADIX_COLD_EXTRAS)
        finally:
            vlc.me_client.http_json = real
        self.assertEqual([b.get("chat_template_kwargs") for b in bodies], [{"enable_thinking": False}] * 2)
        self.assertTrue(all(b.get("logprobs") is True and b.get("top_logprobs") == 2 for b in bodies))

    def test_neardup_falsehit(self):
        clean = pair(reply(), reply(kv=64), seg=(100, 200), count_hit=True)
        dup = pair(reply(), reply(kv=128), seg=(100, 200), count_hit=True)  # kv > seg_start
        self.assertEqual((clean["falsehit"], dup["falsehit"]), (0, 1))
        self.assertTrue(vlc.summarize("neardup", [clean] * 4, 0, with_falsehit=True)[1])
        line, ok = vlc.summarize("neardup", [clean, clean, clean, dup], 0, with_falsehit=True)
        self.assertFalse(ok)
        self.assertIn("falsehit=1 ok=0", line)

    def test_pair_line_format(self):
        line = vlc.pair_line(pair(reply(), reply(hit=True, snap=256, kv=256, replayed=744)))
        self.assertRegex(line, r"^VLC PAIR leg=radix clip=c1 ref=off hit=1 snap=256 kv=256 replayed=744 prompt_tokens=1000 "
                               r"seg=100-200 seg_src=off verdict=EQUAL first_diff=-1$")


class RequestAndLogs(unittest.TestCase):
    def test_video_first_and_data_url(self):
        c = {"name": "c", "urls": ["u0", "u1"], "fps": 24.0, "frames_indices": [0, 9], "total_num_frames": 10}
        m = vlc.video_message(vlc.clip_part(c), "caption")
        self.assertEqual([p["type"] for p in m["content"]], ["video_frames", "text"])
        vf = m["content"][0]["video_frames"]
        self.assertEqual((vf["fps"], vf["frames_indices"], vf["total_num_frames"]), (24.0, [0, 9], 10))
        text_first = {"role": "user", "content": list(reversed(m["content"]))}
        self.assertNotEqual(text_first["content"][0]["type"], "video_frames")  # control: the check can fail
        mf = load("make_fixtures")
        d = os.path.join(REPO, ".laiath", "tmp", "run")
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, "vlc_probe.png")
        try:
            mf.save_png(mf.draw_red(32), p)
            url = vlc.me_client.data_url(p)
        finally:
            if os.path.exists(p):
                os.remove(p)
        self.assertTrue(url.startswith("data:image/png;base64,"))

    def test_near_dup_variants(self):
        mk = lambda n: {"name": n, "urls": [f"{n}{i}" for i in range(8)], "fps": 10.0, "frames_indices": list(range(8)),
                        "total_num_frames": 8}
        v = dict(vlc.near_dup_variants(mk("a"), mk("b")))
        self.assertEqual(v["fps2x"]["video_frames"]["fps"], 20.0)
        self.assertEqual(v["lastframe"]["video_frames"]["frames"][-1], "b7")
        self.assertEqual(v["reversed"]["video_frames"]["frames"][0], "a7")
        self.assertEqual(len(v["first6"]["video_frames"]["frames"]), 6)

    def test_seg_and_coord(self):
        line = "2026 INFO \x1b[2mevent\x1b[0m=video_admitted req_id=3 envelope_start=120 envelope_len=512 video admitted"
        self.assertEqual(vlc.seg_from_lines(["noise", line]), (120, 632))
        self.assertEqual(vlc.seg_from_lines(["noise"]), (0, 0))
        pieces = [{"abs_start": 120, "len": 256}, {"abs_start": 376, "len": 256}]
        self.assertTrue(vlc.coord_ok((120, 632), pieces, 700))
        self.assertFalse(vlc.coord_ok((120, 632), pieces, 600))  # seg_end > prompt_tokens
        self.assertFalse(vlc.coord_ok((120, 600), pieces, 700))  # a piece outside seg
        self.assertFalse(vlc.coord_ok((120, 632), [], 700))

    def test_reply_parsing(self):
        resp = {"choices": [{"message": {"reasoning_content": "think ", "content": "answer"}, "finish_reason": "stop",
                             "logprobs": {"content": [{"token": "a", "top_logprobs": [{"token": "b", "logprob": -2.0},
                                                                                       {"token": "a", "logprob": -0.1}]}]}}],
                "usage": {"prompt_tokens": 77},
                "laiath_metrics": {"features": {"m2_radix_hit": True, "m2_radix_matched_tokens": 64,
                                                "m2_radix_kv_matched_tokens": 128, "m2_radix_replayed_tokens": 13}}}
        r = vlc.reply_from(200, resp)
        self.assertEqual((r["text"], r["finish"], r["prompt_tokens"]), ("think answer", "stop", 77))
        self.assertEqual((r["radix_hit"], r["snap"], r["kv"], r["replayed"]), (True, 64, 128, 13))
        self.assertEqual(r["toks"][0][1][0], ("a", -0.1))  # tops sorted desc
        self.assertEqual(vlc.reply_from(500, "boom")["toks"], [])
        st = vlc.assemble_stream(200, [{"choices": [{"delta": {"reasoning_content": "t"}}]},
                                       {"choices": [{"delta": {"content": "x"}, "finish_reason": "stop"}]},
                                       dict(resp, choices=[])])
        self.assertEqual((st["text"], st["finish"], st["snap"], st["prompt_tokens"]), ("tx", "stop", 64, 77))

    def test_args_and_server_argv(self):
        base = ["--exe", "e", "--gguf", "g", "--mmproj", "m", "--fixtures", "f", "--out", "o"]
        a = vlc.parse_args(["--legs", "stream,canary,control,neardup"] + base)
        self.assertEqual(a.legs, ["canary", "control", "neardup", "stream"])
        self.assertEqual(vlc.server_argv(a), ["--mmproj", "m", "--max-concurrent", "1", "--max-ctx", "16384", "--pool-blocks", "320"])
        a = vlc.parse_args(["--legs", "midenv", "--chunk", "256"] + base)
        self.assertEqual(vlc.server_argv(a)[-2:], ["--prefill-chunk-size", "256"])
        with self.assertRaises(SystemExit):
            vlc.parse_args(["--legs", "nope"] + base)

    def test_driver_imports_no_numpy(self):
        script = ("import sys; sys.path.insert(0, {v!r}); import vl_video_cache; {mut}"
                  "assert 'numpy' not in sys.modules, 'numpy imported'")
        run = lambda mut: subprocess.run([sys.executable, "-I", "-c", script.format(v=VISION, mut=mut)],
                                         capture_output=True, text=True)
        self.assertEqual(run("").returncode, 0, run("").stderr)
        self.assertNotEqual(run("sys.modules['numpy'] = object(); ").returncode, 0)  # positive control

    def test_no_me_vision_smoke_import(self):
        src = open(os.path.join(VISION, "vl_video_cache.py"), encoding="utf-8").read()
        self.assertIsNone(re.search(r"^\s*(import|from)\s+me_vision_smoke", src, re.M))
        self.assertEqual(len(re.findall(r"^NEAR_TIE_MARGIN = 3\.5", src, re.M)), 1)
        self.assertEqual(len(re.findall(r"^SPEC_TIE_MARGIN = 0\.5", src, re.M)), 1)


def adm(start, n, ansi=False):
    """A `video_admitted` server log line."""
    if ansi:
        return f"\x1b[2mINFO\x1b[0m video_admitted \x1b[3menvelope_start\x1b[0m\x1b[2m=\x1b[0m{start} envelope_len={n}"
    return f"INFO video_admitted envelope_start={start} envelope_len={n}"


def span_pieces(spans):
    return [{"abs_start": s, "len": e - s} for _, s, e in spans]


class TestMixLegs(unittest.TestCase):
    """Verdict and span logic of the mixed video / image conversation legs (no GPU, no server)."""

    A, I, A2 = ("video", 4, 428), ("image", 440, 840), ("video", 850, 1274)

    @staticmethod
    def _ctx(poll):
        x = object.__new__(vlc.Ctx)
        x.dead = False
        x.srv = types.SimpleNamespace(proc=types.SimpleNamespace(poll=lambda: poll))
        return x

    def test_run_legs_server_died(self):
        def table(called):
            def l1(x):
                raise ConnectionResetError("gone")

            def l2(x):
                called.append("L2")
                return True
            return {"L1": l1, "L2": l2}
        called = []
        x, buf = self._ctx(1), io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
            failed = vlc.run_legs(x, ["L1", "L2"], run=table(called))
        self.assertEqual(failed, ["L1"])
        self.assertEqual(buf.getvalue().count("VLC SERVER-DIED leg=L1 code=1"), 1)
        self.assertEqual(buf.getvalue().count("SERVER-DIED"), 1)
        self.assertEqual(called, [])
        self.assertTrue(x.dead)
        called, x, buf = [], self._ctx(None), io.StringIO()  # mutated twin: live server
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
            failed = vlc.run_legs(x, ["L1", "L2"], run=table(called))
        self.assertEqual(failed, ["L1"])
        self.assertNotIn("SERVER-DIED", buf.getvalue())
        self.assertEqual(called, ["L2"])

    def test_alive_idempotent(self):
        called = []

        def a(x):
            return x.alive("A")

        def b(x):
            called.append("B")
            return True
        x, buf = self._ctx(3), io.StringIO()
        with contextlib.redirect_stdout(buf):
            failed = vlc.run_legs(x, ["A", "B"], run={"A": a, "B": b})
        self.assertEqual(failed, ["A"])
        self.assertEqual(buf.getvalue().count("SERVER-DIED"), 1)
        self.assertEqual(called, [])

    def test_run_legs_live_server(self):
        x, buf = self._ctx(None), io.StringIO()
        run = {"A": lambda x: True, "B": lambda x: False, "C": lambda x: True}
        with contextlib.redirect_stdout(buf):
            failed = vlc.run_legs(x, ["A", "B", "C"], run=run)
        self.assertEqual(failed, ["B"])
        self.assertEqual(buf.getvalue(), "")

    def test_count_ok_rows(self):
        for text, want in [("5 videos and 5 images", True), ("five videos, five pictures", True), ("5 of each", True),
                           ("5 videos and 3 images", False), ("3 videos and 5 images", False), ("", False)]:
            self.assertEqual(vlc.count_ok_of(text), want, text)

    def test_video_spans(self):
        lines = [adm(850, 424, ansi=True), "noise", adm(4, 424)]
        self.assertEqual(vlc.video_spans_from_lines(lines), [(4, 428), (850, 1274)])
        self.assertEqual(vlc.video_spans_from_lines(["noise"]), [])  # control: no admitted line, no span
        self.assertEqual(len(vlc.video_spans_from_lines(lines[:1])), 1)

    def test_image_runs(self):
        pad = vlc.IMAGE_PAD
        ids = [1, pad, pad, pad, 2, 3, pad, pad, 4, pad, pad]
        self.assertEqual(vlc.image_runs(ids), [(1, 4), (6, 8), (9, 11)])  # the last run ends at the end of the ids
        self.assertEqual(vlc.image_runs([1, 2, 3]), [])
        self.assertEqual(vlc.image_runs([pad, 5, pad], pad=5), [(1, 2)])  # the pad argument is honoured

    def test_media_spans_and_required_end(self):
        sp = vlc.media_spans([(4, 428), (850, 1274)], [(440, 840)])
        self.assertEqual(sp, [self.A, self.I, self.A2])
        self.assertNotEqual(vlc.media_spans([(850, 1274), (4, 428)], [(440, 840)])[0], self.I)  # sorted by start
        self.assertEqual(vlc.required_end(sp, 0), 1274)  # turn 1: the end of the last span, never 0
        self.assertEqual(vlc.required_end(sp, 1), 428)
        self.assertEqual(vlc.required_end(sp, 2), 840)
        self.assertEqual(vlc.required_end([], 0), 0)  # no span at all: seg_end=0 (a reason in make_pair)

    def test_media_ok(self):
        sp = [self.A, self.I, self.A2]
        pcs = span_pieces(sp)
        self.assertEqual(vlc.media_ok(sp, 2, 1, pcs), [])
        self.assertIn("media-count v=1/2 i=1/1", vlc.media_ok(sp[:2], 2, 1, pcs[:2]))  # a video is missing
        self.assertIn("media-count v=2/2 i=2/1", vlc.media_ok(sp + [("image", 1300, 1400)], 2, 1, pcs + [{"abs_start": 1300, "len": 100}]))
        self.assertIn("coord", vlc.media_ok(sp, 2, 1, pcs + [{"abs_start": 428, "len": 5}]))  # piece in no span
        two_img = [("image", 4, 100), ("image", 110, 200)]
        self.assertEqual(vlc.media_ok(two_img, 0, 2, span_pieces(two_img)), [])
        self.assertEqual(vlc.media_ok(two_img, 0, 2, span_pieces(two_img)[:1]), ["coord-empty image:1"])
        self.assertIn("coord-empty video:0", vlc.media_ok(sp, 2, 1, pcs[1:]))
        self.assertIn("overlap", vlc.media_ok([("video", 4, 100), ("image", 90, 200)], 1, 1, [{"abs_start": 4, "len": 5}, {"abs_start": 100, "len": 5}]))

    def run_mixvi(self, snap_delta=0, no_spans_turn1=False, off_img_text="a circle", replay_wrong=False, record=None):
        spans_by_k = {1: [self.A], 2: [self.A, self.I], 3: [self.A, self.I, self.A2]}
        ends, pts, seen_on = {2: 428, 3: 840}, {1: 560, 2: 1000, 3: 1400}, collections.Counter()

        def ask(messages, radix_on):
            k = sum(1 for m in messages if m["role"] == "user")
            if record is not None:
                record.append((k, radix_on, messages))
            text = "a circle" if radix_on or k != 2 else off_img_text
            if not radix_on:
                sp = [] if (no_spans_turn1 and k == 1) else spans_by_k[k]
                return reply(text=text, pt=pts[k]), sp, span_pieces(sp)
            seen_on[k] += 1
            if k == 1:
                return reply(text=text, pt=pts[k]), [], []
            snap = ends[k] + (snap_delta if k == 2 else 0)
            if k == 3 and seen_on[k] == 2:  # the replay
                snap = 1274
                if replay_wrong:
                    return reply(toks=[tk(f"w{i}", f"v{i}", 9.0) for i in range(30)], text=text, hit=True, snap=snap,
                                 replayed=pts[k] - snap, pt=pts[k]), [], []
            return reply(text=text, hit=True, snap=snap, replayed=pts[k] - snap, pt=pts[k]), [], []

        a = ("video", "clipA", {"type": "video_frames"})
        i = ("image", "img1024", {"type": "image_url"})
        turns = [([a], "q1", None), ([i], "q2", "circle"), ([a], "q3", None)]
        return vlc.conv_pairs("mixvi", turns, ask, mk=MK)

    def test_turn_hit_boundary(self):
        pairs, _ = self.run_mixvi()
        self.assertEqual([p["hit_ok"] for p in pairs], [0, 1, 1, 1])  # turn 1 compared, never counted
        self.assertEqual([p["seg"][1] for p in pairs], [428, 428, 840, 1274])
        pairs, _ = self.run_mixvi(snap_delta=-1)  # snap one row short of the required end: midenv, not a hit
        self.assertEqual([p["hit_ok"] for p in pairs], [0, 0, 1, 1])
        self.assertEqual(pairs[1]["cls"], "midenv")

    def test_replay_diverge_adds_reason(self):
        pairs, _ = self.run_mixvi()
        self.assertEqual(pairs[3]["why"], [])
        pairs, _ = self.run_mixvi(replay_wrong=True)
        self.assertTrue(any(w.startswith("hit-vs-first=DIVERGE") for w in pairs[3]["why"]), pairs[3]["why"])

    def test_regex_reason_off_reply_only(self):
        pairs, qa = self.run_mixvi()
        self.assertNotIn("regex-img1024", pairs[1]["why"])
        self.assertTrue(qa[1].endswith("regex_ok=1") and qa[0].endswith("regex_ok=na"), qa)
        pairs, qa = self.run_mixvi(off_img_text="a square")  # only the radix-off reply misses the regex
        self.assertIn("regex-img1024", pairs[1]["why"])
        self.assertTrue(qa[1].endswith("regex_ok=0"), qa)

    def test_history_uses_on_reply(self):
        rec = []
        self.run_mixvi(off_img_text="a square", record=rec)
        k3 = [m for k, on, m in rec if k == 3 and on][0]
        self.assertEqual(k3[1]["role"], "assistant")  # history after turn 1; the on reply of turn 2 is at index 3
        self.assertEqual(k3[3], {"role": "assistant", "content": "a circle"})  # on reply content, not the off reply "a square"
        self.assertEqual(k3[0]["content"][-1], {"type": "text", "text": "q1"})  # media first, text last

    def test_mixcap_line(self):
        after = {"status": 200, "finish": "stop"}
        cap = {"error": {"message": "request has more images than allowed: at most 10 images"}}
        line, ok = vlc.mixcap_line(200, 400, cap, after, True, True)
        self.assertTrue(ok and "ok=1" in line and "cap_msg=1" in line, line)
        self.assertFalse(vlc.mixcap_line(200, 500, cap, after, True, True)[1])
        self.assertFalse(vlc.mixcap_line(200, 400, {"error": {"message": "bad request"}}, after, True, True)[1])
        self.assertFalse(vlc.mixcap_line(200, 400, cap, after, False, True)[1])  # dead server
        self.assertFalse(vlc.mixcap_line(200, 400, cap, {"status": 200, "finish": "error"}, True, True)[1])
        self.assertTrue(vlc.mixcap_line(200, 400, cap, after, True, False)[1])  # count_ok never changes ok
        self.assertIn("count_ok=0", vlc.mixcap_line(200, 400, cap, after, True, False)[0])

    def test_legs_registered(self):
        for leg in ("mixvi", "twovid", "multiimg", "mixcap"):
            self.assertIn(leg, vlc.LEGS)
            self.assertIn(leg, vlc.RUN)
        self.assertEqual(vlc.LEGS.index("mixvi"), vlc.LEGS.index("image") + 1)  # run order: after image (numpy-free import: see test_driver_imports_no_numpy)

    def test_mix_whole_leg(self):
        pairs, qa = self.run_mixvi()
        line, ok = vlc.summarize("mixvi", pairs, 3)
        self.assertRegex(line, r"VLC LEG leg=mixvi pairs=4 .* hits=3 want_hits=3 .* ok=1")
        self.assertTrue(ok and not any(p["why"] for p in pairs) and len(qa) == 3)
        line, ok = vlc.summarize("mixvi", self.run_mixvi(snap_delta=-1)[0], 3)  # mutated twin: turn 2 one row short
        self.assertRegex(line, r"hits=2 want_hits=3 .* ok=0")
        self.assertFalse(ok)
        pairs, _ = self.run_mixvi(no_spans_turn1=True)  # second twin: turn 1 without any media span
        self.assertTrue(pairs[0]["why"])
        self.assertFalse(vlc.summarize("mixvi", pairs, 3)[1])
        # mixcap shape: 5 videos and 5 images in one request, off, on, replay hit at the last media end
        spans = [("video" if i % 2 == 0 else "image", 4 + i * 440, 424 + i * 440) for i in range(10)]
        calls = []

        def ask(messages, radix_on):
            calls.append(radix_on)
            if not radix_on:
                return reply(pt=4500), spans, span_pieces(spans)
            if calls.count(True) == 1:
                return reply(pt=4500), [], []
            return reply(hit=True, snap=spans[-1][2], replayed=4500 - spans[-1][2], pt=4500), [], []

        pairs, on = vlc.mixcap_pairs([{"role": "user", "content": []}], 5, 5, ask, mk=MK)
        line, ok = vlc.summarize("mixcap", pairs, 1)
        self.assertRegex(line, r"leg=mixcap pairs=2 .* hits=1 want_hits=1 .* ok=1")
        self.assertTrue(ok)
        self.assertEqual(calls, [False, True, True])
        calls.clear()
        pairs, _ = vlc.mixcap_pairs([{"role": "user", "content": []}], 5, 4, ask, mk=MK)  # mutated: wrong expected count
        self.assertFalse(vlc.summarize("mixcap", pairs, 1)[1])


def mreply(text="x", toks=None, drafted=5, accepted=3, cc=20, mtp=True, reasoning=None, **kw):
    """Reply of a request in MTP mode: `mtp` True = MTP-on (no logprobs), False = reference. `reasoning` (when given) sets
    the reasoning field."""
    r = reply(toks=toks if toks is not None else [], text=text, **kw)
    r.update(mtp_on=mtp, drafted=drafted, accepted=accepted, completion_tokens=cc)
    if reasoning is not None:
        r["reasoning"] = reasoning
    return r


def ref_reply(toks=None, **kw):
    """Reference reply (MTP off, with logprobs); its text is the join of its token strings."""
    toks = toks if toks is not None else seq(30)
    r = reply(toks=toks, text="".join(t[0] for t in toks), **kw)
    r.update(mtp_on=False, drafted=None, accepted=None, completion_tokens=len(toks))
    return r


def head(toks, i):
    return "".join(t[0] for t in toks[:i])


# engine log lines (tracing colours the key and the dimmed `=`; the driver strips them)
ACC = ('INFO \x1b[3mevent\x1b[0m\x1b[2m=\x1b[0m"mtp_step_accept_rate" rounds_total=10 rounds_step0_survived=8 '
       'rounds_step1_survived=5 draft_size=2 step0_accept_rate=0.8 step1_accept_rate=0.5')
LEGACY_ACC = ('INFO event="mtp_step_accept_rate" req_id="r" rounds_total=4 rounds_step0_survived=3 '
              'rounds_step1_survived=1 step0_accept_rate=0.75 step1_accept_rate=0.25')


def with_content(r, content):
    r["content"] = content
    return r


def dl(mtp_delta, session_delta, branch):
    return (f'INFO event="mtp_prefill_mrope_delta" req_id=Some("r") mtp_delta={mtp_delta} session_delta={session_delta} '
            f'branch="{branch}"')


class TestMtpMode(unittest.TestCase):
    """MTP mode of the cache driver (no GPU, no server): spec verdict, accept-rate lines, route canary, run-level caps."""

    @staticmethod
    def spec(ref, text):
        return vlc.spec_verdict(ref, mreply(text=text))

    def fork_ref(self, i=20, gap=0.3, rank2="B"):
        toks = seq(30)
        toks[i] = tk("A", rank2, gap)
        return toks, ref_reply(toks)

    def test_spec_verdict_table(self):
        toks, ref = self.fork_ref()
        self.assertEqual(self.spec(ref, ref["text"]), ("EQUAL", -1))
        near = head(toks, 20) + "B"
        self.assertEqual(self.spec(ref, near), ("NEAR_TIE", 20))
        self.assertEqual(self.spec(ref, near + "."), ("NEAR_TIE", 20))  # non-alphanumeric after the rank-2 token
        # mutated twins: each one differs from the NEAR_TIE input in exactly one thing
        _, wide = self.fork_ref(gap=4.0)
        self.assertEqual(self.spec(wide, head(toks, 20) + "B"), ("DIVERGE", 20))  # margin 4.0
        toks5, early = self.fork_ref(i=5)
        self.assertEqual(self.spec(early, head(toks5, 5) + "B"), ("NEAR_TIE", 5))  # one bound at every index >= 1
        toks5w, early_wide = self.fork_ref(i=5, gap=4.0)  # control: the same early fork with a wide gap
        self.assertEqual(self.spec(early_wide, head(toks5w, 5) + "B"), ("DIVERGE", 5))
        self.assertEqual(self.spec(ref, head(toks, 20) + "C"), ("DIVERGE", 20))  # a third token, not the rank-2 one
        bad = ref_reply(toks)
        bad["text"] = "other " + bad["text"]  # strings do not join to the text
        self.assertEqual(vlc.spec_verdict(bad, mreply(text="zzz")), ("DIVERGE", 0))
        self.assertEqual(vlc.spec_verdict(ref_reply([]), mreply(text="zzz")), ("DIVERGE", 0))  # empty token list

    def test_spec_verdict_spec_margin(self):
        toks, ref = self.fork_ref(gap=0.4)
        self.assertEqual(self.spec(ref, head(toks, 20) + "B"), ("NEAR_TIE", 20))
        toks, ref = self.fork_ref(gap=0.6)
        self.assertEqual(self.spec(ref, head(toks, 20) + "B"), ("DIVERGE", 20))
        toks = seq(30)
        toks[20] = ("A", [("A", -0.25), ("B", -0.75)])  # exact margin 0.5
        self.assertEqual(self.spec(ref_reply(toks), head(toks, 20) + "B"), ("DIVERGE", 20))

        def merged(lp):
            t = seq(30)
            t[20] = ("。", [("。", -0.83), ("，", -0.85), ("，远", lp)])
            return self.spec(ref_reply(t), head(t, 20) + "，远处")
        self.assertEqual(merged(-1.4), ("NEAR_TIE", 20))  # merged token 0.57 below the top is out; the rank-2 string is the pick
        self.assertEqual(merged(-1.2), ("NEAR_TIE", 20))
        t = seq(30)  # control: nothing within the bound
        t[20] = ("。", [("。", -0.83), ("，", -1.5), ("，远", -1.6)])
        self.assertEqual(self.spec(ref_reply(t), head(t, 20) + "，远处"), ("DIVERGE", 20))
        # control: the MTP-off pair rule keeps its 3.5 margin
        ref_t, test_t = fork(20, base_gap=3.0, test_gap=3.0)
        self.assertEqual(vlc.pair_verdict(ref_t, test_t), ("NEAR_TIE", 20))

    def test_spec_verdict_rank2_shape(self):
        toks, ref = self.fork_ref(rank2=" ")
        self.assertEqual(self.spec(ref, head(toks, 20) + " ")[0], "DIVERGE")  # whitespace rank-2 is no tie
        toks, ref = self.fork_ref(rank2="B")
        self.assertEqual(self.spec(ref, head(toks, 20) + "B")[0], "NEAR_TIE")  # control of the next line
        toks = seq(30)
        toks[20] = tk(" a", " the", 0.3)
        ref = ref_reply(toks)
        self.assertEqual(self.spec(ref, head(toks, 20) + " there")[0], "DIVERGE")  # " the" continued as " there"
        self.assertEqual(self.spec(ref, head(toks, 20) + " the more")[0], "NEAR_TIE")
        toks, ref = self.fork_ref(rank2=",")
        self.assertEqual(self.spec(ref, head(toks, 20) + ",the")[0], "NEAR_TIE")  # punctuation edge never joins
        toks = seq(30)
        toks[20] = tk(" a", " the", 0.3)
        ref = ref_reply(toks)
        self.assertEqual(self.spec(ref, head(toks, 20) + " the远")[0], "NEAR_TIE")  # a CJK edge is not a word join

    def test_spec_verdict_cjk_boundary(self):
        toks = seq(30)
        toks[20] = tk("。", "，", 0.0149)
        ref = ref_reply(toks)
        h = head(toks, 20)
        self.assertEqual(self.spec(ref, h + "，远处"), ("NEAR_TIE", 20))  # the old isalnum rule said DIVERGE
        self.assertEqual(self.spec(ref, h + "，"), ("NEAR_TIE", 20))
        wide = ref_reply(seq(30)[:20] + [tk("。", "，", 4.0)] + seq(30)[21:])
        self.assertEqual(self.spec(wide, h + "，远处"), ("DIVERGE", 20))  # margin 4.0
        t5 = seq(30)
        t5[5] = tk("。", "，", 0.5)
        self.assertEqual(self.spec(ref_reply(t5), head(t5, 5) + "，远处"), ("DIVERGE", 5))  # gap exactly at the bound
        t5[5] = tk("。", "，", 0.0149)
        self.assertEqual(self.spec(ref_reply(t5), head(t5, 5) + "，远处"), ("NEAR_TIE", 5))  # same fork under the bound
        self.assertEqual(self.spec(ref, h + "、远处"), ("DIVERGE", 20))  # a third token
        t2 = seq(30)
        t2[20] = tk("远", "近", 0.3)
        self.assertEqual(self.spec(ref_reply(t2), head(t2, 20) + "近处"), ("NEAR_TIE", 20))  # CJK rank-2

    def test_spec_verdict_early_fork(self):
        def verdict(i, gap, text, tops=None):
            toks = seq(30)
            toks[i] = tk("，", "。", gap) if tops is None else (tops[0][0], tops)
            return self.spec(ref_reply(toks), head(toks, i) + text)
        self.assertEqual(verdict(11, 0.0023, "。远处"), ("NEAR_TIE", 11))  # the dead heat of the video prefix leg
        self.assertEqual(verdict(11, 0.5, "。远处"), ("DIVERGE", 11))
        self.assertEqual(verdict(3, 0.09, "。"), ("NEAR_TIE", 3))
        self.assertEqual(verdict(3, 0.1, "。"), ("NEAR_TIE", 3))  # no tighter bound below index 16 any more
        self.assertEqual(verdict(11, 0.0023, "、"), ("DIVERGE", 11))  # a third token
        wide = [("，", -0.71), ("。", -0.7123), ("。远", -0.9)]
        self.assertEqual(verdict(11, 0, "。远处", wide), ("NEAR_TIE", 11))  # merged token 0.19 below the top is within the bound
        near = [("，", -0.71), ("。", -0.7123), ("。远", -0.75)]
        self.assertEqual(verdict(11, 0, "。远处", near), ("NEAR_TIE", 11))
        self.assertEqual(verdict(15, 0.3, "。"), ("NEAR_TIE", 15))  # one bound on both sides of index 16
        self.assertEqual(verdict(16, 0.3, "。"), ("NEAR_TIE", 16))
        edge = [("，", -0.25), ("。", -0.75)]  # exact binary margin 0.5
        self.assertEqual(verdict(16, 0, "。", edge), ("DIVERGE", 16))  # strict bound

    @staticmethod
    def img256_ref(third=-1.973):
        """Reference of the measured image fork: index 3 tops ` The` -1.848, ` It` -1.957, ` This` (third)."""
        toks = seq(30)
        toks[3] = (" The", [(" The", -1.848), (" It", -1.957), (" This", third)])
        return toks, ref_reply(toks)

    def test_spec_verdict_top5_pick(self):
        toks, ref = self.img256_ref()
        h = head(toks, 3)
        self.assertEqual(self.spec(ref, h + " This image"), ("NEAR_TIE", 3))  # rank 3, gap 0.125
        # mutated twins: each differs from the NEAR_TIE input in exactly one thing
        toks, far = self.img256_ref(third=-2.40)
        self.assertEqual(self.spec(far, h + " This image"), ("DIVERGE", 3))  # gap 0.552
        self.assertEqual(self.spec(ref, h + " A image"), ("DIVERGE", 3))  # outside the tops

        def verdict(tops, text, i=3):
            t = seq(30)
            t[i] = (tops[0][0], tops)
            return self.spec(ref_reply(t), head(t, i) + text)
        four = [(" The", -1.0), (" It", -1.4), (" That", -1.45), (" Here", -1.3)]
        self.assertEqual(verdict(four, " Here we"), ("NEAR_TIE", 3))  # rank 4 at gap 0.3
        self.assertEqual(verdict(four[:3] + [(" Here", -1.9)], " Here we"), ("DIVERGE", 3))  # same rank at gap 0.9
        self.assertEqual(verdict([(" The", -1.0), (" ", -1.01)], " "), ("DIVERGE", 3))  # a blank pick
        self.assertEqual(verdict([(" The", -1.0), (" Thi", -1.1)], " Thisx"), ("DIVERGE", 3))  # joins the next word
        self.assertEqual(verdict([(" The", -1.0), (" Thi", -1.1)], " Thi sx"), ("NEAR_TIE", 3))  # control: no join
        # index 0 is the prefill token, not a verify dead heat (any gap), index 1 follows the one bound
        tie = [("A", -0.1), ("B", -0.11)]
        self.assertEqual(verdict(tie, "B", i=0), ("DIVERGE", 0))
        self.assertEqual(verdict(tie, "B", i=1), ("NEAR_TIE", 1))

    def fork11(self, rfinish, **kw):
        toks = seq(30)
        toks[11] = tk("，", "。", 0.0023)
        return toks, ref_reply(toks, finish=rfinish), kw

    def test_finish_exempt_only_for_near_tie(self):
        toks, ref, _ = self.fork11("length")
        p = pair(ref, mreply(text=head(toks, 11) + "。", finish="stop", pt=1000), count_hit=False)
        self.assertEqual(p["verdict"], "NEAR_TIE")
        self.assertFalse([w for w in p["why"] if w.startswith("finish")], p["why"])
        self.assertEqual(p["finish_exempt"], "length/stop")
        self.assertTrue(vlc.pair_line(p).endswith(" finish_exempt=length/stop"))
        # mutated twin: the same finishes on an EQUAL pair are still a mismatch
        p = pair(ref, mreply(text=ref["text"], finish="stop", pt=1000), count_hit=False)
        self.assertIn("finish length!=stop", p["why"])
        self.assertIsNone(p["finish_exempt"])

    def test_finish_exempt_bound(self):
        toks, ref, _ = self.fork11("length")
        _, ref_stop, _ = self.fork11("stop")
        h = head(toks, 11)

        def why(r, text, finish, cc):
            return pair(r, mreply(text=text, finish=finish, cc=cc, pt=1000), count_hit=False)["why"]
        self.assertIn("finish-exempt length/stop unterminated", why(ref, h + "。远处", "stop", 20))
        self.assertNotIn("finish-exempt length/stop unterminated", why(ref, h + "。」", "stop", 20))
        self.assertFalse([w for w in why(ref, h + "。」", "stop", 20) if w.startswith("finish")])
        self.assertFalse([w for w in why(ref_stop, h + "。远处", "length", vlc.MAX_TOKENS) if w.startswith("finish")])
        self.assertIn("finish-exempt stop/length short", why(ref_stop, h + "。远处", "length", 90))
        self.assertIn("test-finish=None", why(ref, h + "。", None, 20))

    def test_spec_verdict_merged_token(self):
        def verdict(tops, text):
            toks = seq(30)
            toks[20] = (tops[0][0], tops)
            return self.spec(ref_reply(toks), head(toks, 20) + text)[0]
        cjk = [("。", -0.83), ("，", -0.85), ("，远", -1.2)]
        self.assertEqual(verdict(cjk, "，远处"), "NEAR_TIE")  # the longer token is the pick
        far = [("。", -0.83), ("，", -1.5), ("，远", -5.0)]
        self.assertEqual(verdict(far, "，远处"), "DIVERGE")  # every candidate too far below the top token
        eng = [(" a", -0.8), (" the", -0.9), (" there", -1.0)]
        self.assertEqual(verdict(eng, " there is"), "NEAR_TIE")
        self.assertEqual(verdict(eng[:2], " there is"), "DIVERGE")  # mutated: no merged token among the tops

    def test_spec_verdict_extends_past_reference(self):
        ref = ref_reply()
        self.assertEqual(self.spec(ref, ref["text"] + "extra"), ("DIVERGE", 30))
        self.assertEqual(self.spec(ref, ref["text"]), ("EQUAL", -1))  # control: no extension

    def test_compare_dispatch(self):
        r, t = fork(20)
        a, b = reply(toks=r), reply(toks=t)
        self.assertEqual(vlc.compare(a, b), vlc.pair_verdict(r, t))  # no MTP: today's verdict
        self.assertEqual(vlc.compare(a, b), ("NEAR_TIE", 20))
        self.assertEqual(vlc.compare(a, dict(b, mtp_on=True)), ("EQUAL", -1))  # only the test MTP-on: spec verdict (equal text)
        self.assertEqual(vlc.compare(dict(a, mtp_on=True), dict(b, mtp_on=True)), ("EQUAL", -1))
        self.assertEqual(vlc.compare(dict(a, mtp_on=True), dict(b, mtp_on=True, text="y"))[0], "DIVERGE")  # text verdict
        ref = ref_reply()
        self.assertEqual(vlc.compare(ref, mreply(text=ref["text"] + "x"))[0], "DIVERGE")

    def test_mtp_leg_line(self):
        line, ok = vlc.mtp_leg_line("radix", [(mreply(), [ACC]), (mreply(drafted=3, accepted=1), [ACC])])
        self.assertRegex(line, r"^VLC MTPLEG leg=radix reqs=2 need=2 fired=2 off_fired=0 drafted=8 accepted=4 rate=0.500 "
                               r"fallback=0 ok=1$")
        self.assertTrue(ok)
        self.assertFalse(vlc.mtp_leg_line("x", [(mreply(cc=10, drafted=None, accepted=None), [])])[1])  # needs a draft
        self.assertTrue(vlc.mtp_leg_line("x", [(mreply(cc=3, drafted=None, accepted=None), [])])[1])  # control: under 4 tokens
        line, ok = vlc.mtp_leg_line("x", [(mreply(), [ACC]), (mreply(mtp=False, drafted=3), [])])  # the reference drafted
        self.assertFalse(ok)
        self.assertIn("off_fired=1", line)
        line, ok = vlc.mtp_leg_line("x", [(mreply(), ["INFO \x1b[2mmtp_not_used_ar_fallback\x1b[0m reason=x"])])
        self.assertFalse(ok)
        self.assertIn("fallback=1", line)
        self.assertFalse(vlc.mtp_leg_line("x", [(mreply(mtp=False, drafted=None), [])])[1])  # no MTP-on reply at all
        self.assertIn("rate=na", vlc.mtp_leg_line("x", [(mreply(drafted=0, accepted=0), [])])[0])

    def test_mtp_line(self):
        self.assertEqual(vlc.mtp_line("t", mreply()), "VLC MTP tag=t drafted=5 accepted=3 rate=0.600 completion_tokens=20")
        self.assertEqual(vlc.mtp_line("t", mreply(drafted=None, accepted=None)),
                         "VLC MTP tag=t drafted=na accepted=na rate=na completion_tokens=20")

    def test_finish_mismatch_only_in_mtp_mode(self):
        plain = pair(reply(finish="stop"), reply(finish="length"))
        self.assertFalse(any(w.startswith("finish") for w in plain["why"]))
        spec = pair(ref_reply(), mreply(finish="length", text=ref_reply()["text"], pt=1000))
        self.assertIn("finish stop!=length", spec["why"])
        same = pair(ref_reply(), mreply(finish="stop", text=ref_reply()["text"], pt=1000))
        self.assertNotIn("finish stop!=stop", same["why"])
        self.assertEqual(same["why"], [])

    def test_ref_extras_and_server_argv(self):
        x = object.__new__(vlc.Ctx)
        self.assertEqual(x.ref_extras, {"engine.disable_radix": "1"})  # class default: MTP mode off
        x.mtp = True
        self.assertEqual(x.ref_extras, {"engine.disable_radix": "1", "engine.disable_mtp": "1"})
        a = types.SimpleNamespace(mmproj="m", max_ctx="16384", pool_blocks="320", chunk=None, mtp_gguf=None)
        self.assertNotIn("--mtp-gguf", vlc.server_argv(a))
        base = vlc.server_argv(a)
        a.mtp_gguf = "P"
        self.assertEqual(vlc.server_argv(a), base + ["--mtp-gguf", "P"])
        a.chunk = 512
        self.assertEqual(vlc.server_argv(a)[-2:], ["--mtp-gguf", "P"])  # after the existing items
        self.assertEqual(vlc.parse_args(["--legs", "mtpvid", "--exe", "e", "--gguf", "g", "--mmproj", "m", "--fixtures", "f",
                                         "--out", "o", "--mtp-gguf", "P"]).mtp_gguf, "P")

    def test_mtp_on_body_has_no_logprobs(self):
        seen = []
        resp = {"choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 20},
                "laiath_metrics": {"features": {"m5_mtp_drafted": 5, "m5_mtp_accepted": 3}}}

        def fake(url, body=None):
            seen.append(body)
            return 200, resp
        x = object.__new__(vlc.Ctx)
        x.n, x.mtp, x.leg_replies, x.last_resp = 0, True, [], None
        x.srv = types.SimpleNamespace(base="http://x", snapshot=lambda: [])
        old, buf = vlc.me_client.http_json, io.StringIO()
        vlc.me_client.http_json = fake
        try:
            with contextlib.redirect_stdout(buf), mock.patch.object(vlc.time, "sleep", lambda s: None):
                on, _ = x.ask([{"role": "user", "content": "q"}], "t", {"engine.disable_radix": "1"})
                off, _ = x.ask([{"role": "user", "content": "q"}], "t", {"engine.disable_mtp": "1"})
        finally:
            vlc.me_client.http_json = old
        self.assertNotIn("logprobs", seen[0])
        self.assertNotIn("top_logprobs", seen[0])
        self.assertEqual((seen[1]["logprobs"], seen[1]["top_logprobs"]), (True, 5))  # control: the reference keeps them (5 tops in MTP mode)
        self.assertEqual((on["mtp_on"], on["drafted"], on["accepted"], on["completion_tokens"]), (True, 5, 3, 20))
        self.assertFalse(off["mtp_on"])
        self.assertIn("VLC MTP tag=vlc-1-t drafted=5 accepted=3 rate=0.600 completion_tokens=20", buf.getvalue())
        self.assertNotIn("VLC MTP tag=vlc-2-t", buf.getvalue())
        self.assertEqual(len(x.leg_replies), 2)
        resp["laiath_metrics"]["features"] = {"m5_mtp_drafted": None}
        self.assertIsNone(vlc.reply_from(200, resp)["drafted"])

    def route(self, pool=1, vdelta="-12", vlines=(), imgline=(), tdrafted=5, tlines=(), vsd=None, vbr="cold"):
        vl = [f"INFO mtp_prefill_mrope_delta mtp_delta={vdelta} session_delta={vdelta if vsd is None else vsd} "
              f"branch={vbr}"] + list(vlines)
        il = ["INFO mtp_prefill_mrope_delta mtp_delta=-3"] + list(imgline)
        return vlc.route_summary(pool, (mreply(), vl), (mreply(), il), (mreply(drafted=tdrafted), list(tlines)), MK)

    def test_route_summary(self):
        line, ok = self.route()
        self.assertTrue(ok)
        self.assertEqual(line, "VLC MTPROUTE pool=1 video_fired=1 video_ar=0 video_fallback=0 video_legacy=0 video_delta=-12 "
                               "video_session_delta=-12 video_branch=cold image_fired=1 image_route=scheduler image_delta=-3 text_fired=1 text_delta=na ok=1")
        self.assertFalse(self.route(pool=0)[1])
        line, ok = self.route(vbr="warm")  # twin: the video request took the warm branch, not cold
        self.assertFalse(ok)
        self.assertIn("video_branch=warm", line)
        self.assertFalse(self.route(vsd="-9")[1])  # twin: the buffer delta differs from the session delta
        self.assertFalse(self.route(vdelta="0")[1])  # a video delta of 0 means no mrope shift reached the draft
        self.assertFalse(self.route(vlines=["INFO video_route_ar x"])[1])
        self.assertFalse(self.route(vlines=["INFO mtp_not_used_ar_fallback x"])[1])
        self.assertFalse(self.route(vlines=["INFO mtp_legacy_bypass_entered x"])[1])
        self.assertFalse(self.route(tdrafted=0)[1])
        self.assertFalse(self.route(tlines=["INFO mtp_prefill_mrope_delta mtp_delta=7"])[1])
        self.assertTrue(self.route(tlines=["INFO mtp_prefill_mrope_delta mtp_delta=0"])[1])  # text delta 0 is fine
        line, ok = self.route(imgline=["INFO mtp_legacy_bypass_entered x"])  # the image route is information only
        self.assertTrue(ok)
        self.assertIn("image_route=legacy", line)
        bad = mreply(text="a <|im_end|> b")
        self.assertFalse(vlc.route_summary(1, (bad, ["x mtp_prefill_mrope_delta mtp_delta=-1 session_delta=-1 branch=cold"]),
                                           (mreply(), []), (mreply(), []), MK)[1])

    def test_legs_registered(self):
        self.assertEqual(vlc.LEGS[-7:], ["mtproute", "mtpvid", "mtpimg", "mtptext", "mtpmc", "mtpthink", "mtptool"])
        for leg in vlc.LEGS[-7:]:
            self.assertIn(leg, vlc.RUN)

    def test_driver_imports_no_numpy(self):
        script = ("import sys; sys.path.insert(0, {v!r}); import vl_video_cache; {mut}"
                  "assert 'numpy' not in sys.modules, 'numpy imported'")
        run = lambda mut: subprocess.run([sys.executable, "-I", "-c", script.format(v=VISION, mut=mut)],
                                         capture_output=True, text=True)
        self.assertEqual(run("").returncode, 0, run("").stderr)
        self.assertNotEqual(run("sys.modules['numpy'] = object(); ").returncode, 0)  # positive control

    def test_spectie_line(self):
        self.assertEqual(vlc.spectie_line(2, 2, 0), ("VLC SPECTIE near_tie=2 replies=2 equal=0 need_equal=0 ok=1", True))
        self.assertTrue(vlc.spectie_line(3, 3, 0)[1])
        line, ok = vlc.spectie_line(4, 4, 0)
        self.assertFalse(ok)
        self.assertIn("need_equal=1", line)
        self.assertTrue(vlc.spectie_line(3, 4, 1)[1])
        self.assertEqual(vlc.spectie_line(20, 20, 0), ("VLC SPECTIE near_tie=20 replies=20 equal=0 need_equal=1 ok=0", False))
        line, ok = vlc.spectie_line(19, 20, 1)
        self.assertTrue(ok)
        self.assertIn("need_equal=1", line)
        self.assertTrue(vlc.spectie_line(0, 0, 0)[1])

    def finish_ctx(self):
        x = object.__new__(vlc.Ctx)
        x.mtp, x.leg_replies, x.spec_ties, x.short_prompt = True, [(mreply(), [])], 0, 0
        return x

    def test_near_tie_pair_line_and_count(self):
        toks, ref = self.fork_ref()
        tie = pair(ref, mreply(text=head(toks, 20) + "B", pt=1000), count_hit=False)
        self.assertEqual(tie["verdict"], "NEAR_TIE")
        self.assertIn(" margin=0.300 fork=20 pick_rank=2 pick_gap=0.300", vlc.pair_line(tie))
        eq = pair(ref, mreply(text=ref["text"], pt=1000), count_hit=False)
        self.assertNotIn("margin=", vlc.pair_line(eq))
        x = self.finish_ctx()
        with contextlib.redirect_stdout(io.StringIO()):
            x.finish("radix", [tie], 0)
        self.assertEqual(x.spec_ties, 1)
        x = self.finish_ctx()
        with contextlib.redirect_stdout(io.StringIO()):
            x.finish("radix", [eq], 0)
        self.assertEqual(x.spec_ties, 0)

    def test_pair_line_pick(self):
        toks, ref = self.img256_ref()
        p = pair(ref, mreply(text=head(toks, 3) + " This image", pt=1000), count_hit=False)
        self.assertEqual((p["verdict"], p["pick_rank"]), ("NEAR_TIE", 3))
        self.assertIn(" margin=0.109 fork=3 pick_rank=3 pick_gap=0.125", vlc.pair_line(p))
        toks, ref = self.fork_ref()
        p = pair(ref, mreply(text=head(toks, 20) + "B", pt=1000), count_hit=False)
        self.assertIn(" pick_rank=2 pick_gap=0.300", vlc.pair_line(p))
        eq = pair(ref, mreply(text=ref["text"], pt=1000), count_hit=False)  # control: an EQUAL pair has no pick
        self.assertIsNone(eq["pick_rank"])
        self.assertNotIn("pick_rank=", vlc.pair_line(eq))
        off = pair(ref, reply(toks=ref["toks"], text=ref["text"]), count_hit=False)  # control: an MTP-off pair has none
        self.assertNotIn("pick_rank=", vlc.pair_line(off))

    def test_stream_assembly(self):
        chunks = [{"choices": [{"delta": {"content": "hi"}}]},
                  {"choices": [{"delta": {}, "finish_reason": "stop"}], "laiath_metrics": {"features": {}}},
                  {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 20}}]
        r = vlc.assemble_stream(200, chunks, True)
        self.assertEqual((r["text"], r["finish"], r["prompt_tokens"], r["completion_tokens"]), ("hi", "stop", 10, 20))
        self.assertIsNone(r["drafted"])
        self.assertFalse(vlc.mtp_leg_line("stream", [(r, [ACC])])[1])  # 20 tokens and no draft
        chunks[1]["laiath_metrics"] = {"features": {"m5_mtp_drafted": 4, "m5_mtp_accepted": 2}}
        r = vlc.assemble_stream(200, chunks, True)
        self.assertEqual((r["drafted"], r["accepted"]), (4, 2))
        self.assertTrue(vlc.mtp_leg_line("stream", [(r, [ACC])])[1])

    def test_short_prompt_and_cold_not_cold(self):
        try:
            vlc.MIN_PROMPT_TOKENS = 3073
            self.assertIn("short-prompt", pair(reply(pt=3000), reply(pt=3000))["why"])
            self.assertNotIn("short-prompt", pair(reply(pt=3100), reply(pt=3100))["why"])
            vlc.MIN_PROMPT_TOKENS = 0
            self.assertNotIn("short-prompt", pair(reply(pt=3000), reply(pt=3000))["why"])
        finally:
            vlc.MIN_PROMPT_TOKENS = 0
        hit = reply(hit=True, snap=200, replayed=800)
        self.assertEqual(vlc.cold_reasons(True, hit, (100, 200)), ["cold-not-cold"])
        self.assertEqual(vlc.cold_reasons(True, reply(), (100, 200)), [])
        self.assertEqual(vlc.cold_reasons(False, hit, (100, 200)), [])

    def run_radix(self, hit_drafted=5, hit_cc=20):
        ref = ref_reply()
        ref["text"] = "same"
        cold = mreply(text="same", pt=1000)
        hit = mreply(text="same", hit=True, snap=200, replayed=800, pt=1000, drafted=hit_drafted, cc=hit_cc)
        x = object.__new__(vlc.Ctx)
        x.mtp, x.mk, x.leg_replies, x.spec_ties, x.short_prompt = True, MK, [], 0, 0
        x.clips = [{"name": "c1", "profile": "short"}]
        x.manifest = {"prompts": {"caption": "cap"}}
        x.clip = lambda row: {"name": "c1", "urls": ["u"], "fps": 2.0, "frames_indices": [0], "total_num_frames": 2}

        def ask_off(msg, tag, clip, thinking=False):
            x.leg_replies.append((ref, []))
            return ref, (100, 200)

        def ask(msg, tag, extras=None, thinking=False, want=None, waits=None):
            r, lines = (hit, [ACC, dl(-12, 0, "full_skip")]) if tag == "radix-hit" else (cold, [ACC, dl(-12, -12, "cold")])
            x.leg_replies.append((r, lines))
            return r, lines
        x.ask_off, x.ask = ask_off, ask
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ok = vlc.leg_radix(x)
        return ok, buf.getvalue()

    def test_mtp_whole_leg_radix(self):
        ok, out = self.run_radix()
        self.assertTrue(ok, out)
        self.assertRegex(out, r"VLC MTPLEG leg=radix reqs=2 .* ok=1\n")
        self.assertRegex(out, r"VLC LEG leg=radix pairs=2 .* hits=1 want_hits=1 .* ok=1")
        self.assertLess(out.index("VLC MTPLEG"), out.index("VLC LEG"))
        ok, out = self.run_radix(hit_drafted=None)  # mutated twin: the hit never drafted
        self.assertFalse(ok)
        self.assertRegex(out, r"VLC MTPLEG leg=radix .* ok=0\n")
        self.assertRegex(out, r"VLC LEG leg=radix pairs=2 .* hits=1 want_hits=1 .* ok=0")


# Raw reply texts (reasoning + content) of a measured thinking-default run: the video clip and the img1024 fixture, each
# served by the base (MTP off) and by the MTP-on path. The reasoning forks at character 546 (video) and 50 (image).
VID_OFF = '这个视频展示了一辆紫色赛车在赛道上漂移的场景。\n\n1.  **场景环境**：\n    *   这是一个室外的赛车场，天气晴朗，光线充足。\n    *   赛道是沥青路面，有明显的黑色轮胎摩擦痕迹，弯道处有蓝白相间的路缘石。\n    *   赛道周围是草地，远处有白色的围墙和看台建筑，看台上有遮阳棚。\n    *   背景中有树木和一些建筑物。\n\n2.  **涉及的物体**：\n    *   主要物体是一辆紫色的改装赛车，车型看起来像日产Silvia S13。\n    *   车身上有白色的数字“23”和赞助商标志，如“Mazda”、“Volk Racing”、“BBS”等。\n    *   车轮是粉红色的轮毂。\n    *   赛道上有明显的漂移留下的黑色胎痕。\n\n3.  **人物**：\n    *   车内有一名驾驶员，穿着赛车服，戴着头盔，正在操控车辆。\n    *   在视频后半段，可以看到赛道旁有一个穿着橙色背心的工作人员站在一个小亭子或观察点附近。\n\n4.  **镜头切换和场景变化**：\n    *   视频开始时，镜头跟随赛车从远处驶来，赛车正在过弯。\n    *   随着赛车靠近，镜头稍微拉近，捕捉到赛车漂移的姿态。\n    *   赛车从画面的右侧向左侧移动，然后转向镜头方向。\n    *   最后，赛车从镜头前快速驶过，镜头跟随其移动，背景变为赛道旁的草地和远处的树木。\n\n**连贯描述**：\n\n视频开始于一个阳光明媚的室外赛车场，一辆紫色的改装赛车正在赛道上进行漂移驾驶。赛车车身印有白色的数字“23”以及多个赞助商标志，如“Mazda”和“Volk Racing”，车轮为醒目的粉红色。赛道是沥青路面，布满了黑色的轮胎摩擦痕迹，弯道边缘涂有蓝白相间的路缘石。远处可以看到白色的围墙、带有遮阳棚的看台以及绿色的树木。随着赛车从远处驶近，镜头跟随其移动，捕捉到驾驶员在车内操控车辆，车身倾斜，轮胎冒出白烟。在视频后半段，赛车经过一个弯道，镜头拉近，可以看到赛道旁有一名穿着橙色背心的工作人员站在观察点。最后，赛车从镜头前快速驶过，背景变为赛道旁的草地和远处的树林，整个过程展示了赛车漂移的动态过程。\n\n\n视频开始于一个阳光明媚的室外赛车场，一辆紫色的改装赛车正在赛道上进行漂移驾驶。赛车车身印有白色的数字“23”以及多个赞助商标志，如“Mazda”和“Volk Racing”，车轮为醒目的粉红色。赛道是沥青路面，布满了黑色的轮胎摩擦痕迹，弯道边缘涂有蓝白相间的路缘石。远处可以看到白色的围墙、带有遮阳棚的看台以及绿色的树木。随着赛车从远处驶近，镜头跟随其移动，捕捉到驾驶员在车内操控车辆，车身倾斜，轮胎冒出白烟。在视频后半段，赛车经过一个弯道，镜头拉近，可以看到赛道旁有一名穿着橙色背心的工作人员站在观察点。最后，赛车从镜头前快速驶过，背景变为赛道旁的草地和远处的树林，整个过程展示了赛车漂移的动态过程。'
VID_ON = '这个视频展示了一辆紫色赛车在赛道上漂移的场景。\n\n1.  **场景环境**：\n    *   这是一个室外的赛车场，天气晴朗，光线充足。\n    *   赛道是沥青路面，有明显的黑色轮胎摩擦痕迹，弯道处有蓝白相间的路缘石。\n    *   赛道周围是草地，远处有白色的围墙和看台建筑，看台上有遮阳棚。\n    *   背景中有树木和一些建筑物。\n\n2.  **涉及的物体**：\n    *   主要物体是一辆紫色的改装赛车，车型看起来像日产Silvia S13。\n    *   车身上有白色的数字“23”和赞助商标志，如“Mazda”、“Volk Racing”、“BBS”等。\n    *   车轮是粉红色的轮毂。\n    *   赛道上有明显的漂移留下的黑色胎痕。\n\n3.  **人物**：\n    *   车内有一名驾驶员，穿着赛车服，戴着头盔，正在操控车辆。\n    *   在视频后半段，可以看到赛道旁有一个穿着橙色背心的工作人员站在一个小亭子或观察点附近。\n\n4.  **镜头切换和场景变化**：\n    *   视频开始时，镜头跟随赛车从远处驶来，赛车正在过弯。\n    *   随着赛车靠近，镜头稍微拉近，捕捉到赛车漂移的姿态。\n    *   赛车从画面的右侧向左侧移动，车身侧滑，车尾向外甩出。\n    *   最后，赛车驶过镜头前方，镜头跟随其移动，可以看到赛道旁的护栏和远处的树木。\n\n**连贯描述**：\n\n视频开始于一个阳光明媚的室外赛车场，一辆紫色的改装赛车正在沥青赛道上进行漂移驾驶。赛道表面布满了黑色的轮胎摩擦痕迹，弯道边缘涂有蓝白相间的路缘石。赛车车身印有白色的数字“23”以及多个赞助商的标志，如“Mazda”和“Volk Racing”，车轮采用了醒目的粉红色轮毂。随着车辆高速过弯，车身呈现出明显的侧滑姿态，车尾向外甩出，驾驶员在车内操控方向盘。背景中可以看到白色的围墙、带有遮阳棚的看台以及远处的树木。在视频的后半部分，镜头跟随赛车移动，捕捉到赛车从右向左驶过，赛道旁还有一位身穿橙色背心的工作人员站在观察点附近。整个画面展现了赛车漂移的动态过程。\n\n\n视频开始于一个阳光明媚的室外赛车场，一辆紫色的改装赛车正在沥青赛道上进行漂移驾驶。赛道表面布满了黑色的轮胎摩擦痕迹，弯道边缘涂有蓝白相间的路缘石。赛车车身印有白色的数字“23”以及多个赞助商的标志，如“Mazda”和“Volk Racing”，车轮采用了醒目的粉红色轮毂。随着车辆高速过弯，车身呈现出明显的侧滑姿态，车尾向外甩出，驾驶员在车内操控方向盘。背景中可以看到白色的围墙、带有遮阳棚的看台以及远处的树木。在视频的后半部分，镜头跟随赛车移动，捕捉到赛车从右向左驶过，赛道旁还有一位身穿橙色背心的工作人员站在观察点附近。整个画面展现了赛车漂移的动态过程。'
IMG_OFF = 'The user wants me to identify the shape and color of the object in the image.\n\n1.  **Analyze the shape:** The image shows a round, two-dimensional figure with no corners or edges. It is a circle.\n2.  **Analyze the color:** The shape is filled with a solid, medium-to-dark blue color. It looks like a standard "royal blue" or just "blue".\n\n**Conclusion:**\n- Shape: Circle\n- Color: Blue\n\n\nThe image shows a **blue circle**.'
IMG_ON = 'The user wants me to identify the shape and color in the image.\n\n1.  **Analyze the shape:** The image shows a round, closed curve where all points are equidistant from the center. This is the definition of a circle.\n2.  **Analyze the color:** The shape is filled with a solid, medium-to-dark blue color. It looks like a standard "royal blue" or just "blue".\n\n**Conclusion:**\n*   Shape: Circle\n*   Color: Blue\n\nI will formulate the final answer based on these observations.\n\n\nThe image shows a **blue circle**.'


class TestMtpExtra(unittest.TestCase):
    """MTP-mode additions: max-concurrent, mtpmc, mtpthink, mtptool, accept-position lines, hit-delta rule, stop pairs, chunk line.
    No GPU, no server; every check has a mutated twin that fails."""

    def test_server_argv_max_concurrent(self):
        a = types.SimpleNamespace(mmproj="m", max_ctx="16384", pool_blocks="320", chunk=None, mtp_gguf=None)
        self.assertEqual(vlc.server_argv(a)[2:4], ["--max-concurrent", "1"])  # no attribute: the old literal
        a.max_concurrent = 2
        self.assertEqual(vlc.server_argv(a)[2:4], ["--max-concurrent", "2"])
        args = ["--legs", "mtpmc", "--exe", "e", "--gguf", "g", "--mmproj", "m", "--fixtures", "f", "--out", "o"]
        self.assertEqual(vlc.parse_args(args).max_concurrent, 1)
        self.assertEqual(vlc.parse_args(args + ["--max-concurrent", "2"]).max_concurrent, 2)

    # --- mtpmc ---

    def mc(self, pool=2, vdrafted=None, vlines=None, vtext=None, idrafted=5):
        base = ref_reply()
        video = mreply(text=base["text"] if vtext is None else vtext, drafted=vdrafted, accepted=None if vdrafted is None else 1)
        lines = ['INFO event="video_route_ar" reason=batched_decode_unverified'] if vlines is None else vlines
        image = mreply(drafted=idrafted)
        return vlc.mc_summary(2, pool, base, (video, lines), (image, [ACC]), MK)

    def test_mtpmc_summary(self):
        line, ok = self.mc()
        self.assertTrue(ok)
        self.assertEqual(line, "VLC MTPMC mc=2 pool=2 video_drafted=na video_ar=1 batched_unverified=1 spec_unverified=0 "
                               "video_fallback=0 video_delta=na video_equal=1 image_fired=1 ok=1")
        self.assertFalse(self.mc(vdrafted=5)[1])  # the video request drafted
        self.assertFalse(self.mc(vlines=['INFO event="video_route_ar" reason=batched_decode_unverified',
                                         'INFO spec_path_unverified'])[1])
        self.assertFalse(self.mc(vlines=['INFO event="video_route_ar" reason=batched_decode_unverified',
                                         dl(-12, -12, "cold")])[1])  # a delta line means the MTP head ran
        self.assertFalse(self.mc(vtext="other")[1])
        self.assertFalse(self.mc(pool=1)[1])
        self.assertFalse(self.mc(vlines=[])[1])  # no video_route_ar line
        self.assertFalse(self.mc(idrafted=0)[1])
        self.assertTrue(self.mc(vdrafted=0)[1])  # control: drafted 0 is as good as none

    def test_mtpmc_leg_refusals(self):
        x = object.__new__(vlc.Ctx)
        x.mtp, x.a = True, types.SimpleNamespace(max_concurrent=1)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertFalse(vlc.leg_mtpmc(x))
            x.mtp, x.a = False, types.SimpleNamespace(max_concurrent=2)
            self.assertFalse(vlc.leg_mtpmc(x))
        self.assertEqual(buf.getvalue().splitlines(), ["VLC MTPMC ok=0 reason=mc1", "VLC MTPMC ok=0 reason=no-mtp"])

    def test_mtpmc_reply_left_out_of_mtpleg(self):
        video = mreply(drafted=None, accepted=None)
        self.assertFalse(vlc.mtp_leg_line("mtpmc", [(video, []), (mreply(), [ACC])])[1])  # it needs a draft like any reply
        video["expect_ar"] = True
        line, ok = vlc.mtp_leg_line("mtpmc", [(video, []), (mreply(), [ACC])])
        self.assertTrue(ok)
        self.assertIn("need=1 fired=1", line)

    # --- fake context for the leg-level checks ---

    def fake_ctx(self, table, seg=(100, 200)):
        """Ctx whose requests answer from table[tag] = (reply, log lines); ask_off reads table[tag + '-off']."""
        x = object.__new__(vlc.Ctx)
        x.mtp, x.mk, x.leg_replies, x.spec_ties, x.short_prompt = True, MK, [], 0, 0
        x.a = types.SimpleNamespace(max_concurrent=1)
        row = {"name": "c1", "profile": "short"}
        x.clips, x.short = [row], [row]
        x.manifest = {"prompts": {"caption": "cap", "detail": "det"}}
        x.clip = lambda r: {"name": "c1", "profile": "short", "urls": ["u"], "fps": 2.0, "frames_indices": [0], "total_num_frames": 2}
        x.seen = []

        def ask_off(msg, tag, clip, thinking=False, max_tokens=None):
            r, lines = table[tag + "-off"]
            x.seen.append((tag + "-off", thinking, max_tokens))
            x.leg_replies.append((r, lines))
            return r, seg

        def ask(msg, tag, extras=None, thinking=False, want=None, waits=None, max_tokens=None, tools=None):
            r, lines = table[tag]
            x.seen.append((tag, thinking, max_tokens))
            x.leg_replies.append((r, lines))
            return r, lines
        x.ask_off, x.ask = ask_off, ask
        return x

    def run_leg(self, leg, x):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), \
                mock.patch.object(vlc, "image_fixtures", lambda _x: {"img1024": {"path": "p", "prompt": "q", "expect_regex": "t0t1"}}), \
                mock.patch.object(vlc, "pieces_of", lambda _l: [{"abs_start": 10, "len": 5}]), \
                mock.patch.object(vlc.me_client, "image_message", lambda path, text: {"role": "user", "content": text}):
            ok = leg(x)
        return ok, buf.getvalue()

    # --- mtpthink ---

    @staticmethod
    def tbase(reasoning="why", content=None, finish="stop", toks=None):
        r = ref_reply(toks)
        r.update(reasoning=reasoning, content=r["text"] if content is None else content, finish=finish)
        return r

    @staticmethod
    def tbase2(reasoning="abc", toks=None, finish="stop"):
        """Base reply as the server returns it: text = reasoning + content, the tokens (with logprobs) are the content's."""
        r = ref_reply(toks)
        content = r["text"]
        r.update(reasoning=reasoning, content=content, text=reasoning + content, finish=finish)
        return r

    @staticmethod
    def tr(reasoning, content, finish="stop", **kw):
        """MTP-on reply with the given reasoning and content (text = reasoning + content)."""
        r = mreply(text=reasoning + content, finish=finish, **kw)
        r["content"] = content
        r["reasoning"] = reasoning
        return r

    @staticmethod
    def hit_of(r):
        """Radix-hit copy of an MTP-on reply (snap + replayed == prompt tokens, snap at the envelope end of the fake seg)."""
        return dict(r, radix_hit=True, snap=200, replayed=800)

    def run_think(self, bvid=None, tvid=None, bimg=None, timg=None, hit=None, cold=None, hit_lines=None):
        bvid, bimg = bvid or self.tbase(), bimg or self.tbase()
        tvid = tvid or mreply(text=bvid["text"])
        timg = timg or mreply(text=bimg["text"])
        table = {"mtpthink-vid-off": (bvid, []),
                 "mtpthink-vid": (cold or tvid, [ACC, dl(-12, -12, "cold")]),
                 "mtpthink-vid-hit": (hit or self.hit_of(tvid), hit_lines or [ACC, dl(-12, 0, "full_skip")]),
                 "mtpthink-img-off": (bimg, []), "mtpthink-img": (timg, [ACC])}
        x = self.fake_ctx(table)
        ok, out = self.run_leg(vlc.leg_mtpthink, x)
        return ok, out, x

    def run_fork(self, vid=None, img=None, **kw):
        """Reasoning fork on both items: base reasoning `abc`, MTP-on reasoning `abX`, equal closed contents."""
        bvid, bimg = self.tbase2(), self.tbase2()
        tvid = vid or self.tr("abX", bvid["content"])
        timg = img or self.tr("abX", bimg["content"])
        return self.run_think(bvid=bvid, tvid=tvid, bimg=bimg, timg=timg, **kw)

    def test_mtpthink_leg_and_request_shape(self):
        ok, out, x = self.run_think()
        self.assertTrue(ok, out)
        self.assertRegex(out, r"VLC LEG leg=mtpthink pairs=3 equal=3 near_tie=0 diverge=0 hits=1 want_hits=1 leak=0 rep=0 ok=1")
        self.assertTrue(all(th is None and mt == vlc.THINK_MAX_TOKENS for _, th, mt in x.seen), x.seen)
        self.assertEqual([t for t, _, _ in x.seen], ["mtpthink-vid-off", "mtpthink-vid", "mtpthink-vid-hit",
                                                      "mtpthink-img-off", "mtpthink-img"])

    def test_think_verdict(self):
        b = {"text": "abcdef", "reasoning": "abc", "content": "def"}
        self.assertEqual(vlc.think_verdict(b, dict(b)), ("EQUAL", -1))
        self.assertEqual(vlc.think_verdict(b, {"text": "abXdef", "reasoning": "abX", "content": "def"}), ("THINK_FORK", 2))
        toks = seq(30)
        toks[20] = tk("A", "B", 0.3)
        base = self.tbase2(reasoning="why", toks=toks)
        near = self.tr("why", head(toks, 20) + "B")
        self.assertEqual(vlc.think_verdict(base, near), ("NEAR_TIE", 20))  # content fork on a base top-2 within 0.3
        self.assertEqual(vlc.think_verdict(base, self.tr("why", head(toks, 20) + "C")), ("DIVERGE", 20))  # outside the tops
        self.assertEqual(vlc.think_verdict(base, self.tr("why", head(toks, 20) + "B")), ("NEAR_TIE", 20))  # control twin
        self.assertEqual(vlc.think_verdict(base, self.tr("whX", head(toks, 20) + "B"))[0], "THINK_FORK")  # reasoning differs

    def test_mtpthink_reasoning_fork_leg(self):
        ok, out, _ = self.run_fork()
        self.assertTrue(ok, out)
        self.assertRegex(out, r"VLC THINK clip=img1024 region=reasoning fork_char=2 served=1 closed=1 answer=1 ok=1")
        self.assertRegex(out, r"VLC THINK clip=c1 region=reasoning fork_char=2 served=1 closed=1 answer=na ok=1")
        self.assertRegex(out, r"VLC THINK clip=c1-hit region=reasoning fork_char=2 served=1 closed=1 answer=na ok=1")
        self.assertRegex(out, r"VLC LEG leg=mtpthink pairs=3 equal=0 near_tie=0 diverge=0 hits=1 want_hits=1 leak=0 rep=0 ok=1")
        self.assertIn("verdict=THINK_FORK", out)
        content = self.tbase2()["content"]
        # mutated twins: each differs from the passing input in one thing and fails the leg with its reason
        ok, out, _ = self.run_fork(vid=self.tr("abX", ""))  # no answer after the thinking
        self.assertFalse(ok)
        self.assertIn("think-fork-not-closed", out)
        ok, out, _ = self.run_fork(vid=self.tr("abX", content, finish="length"))
        self.assertFalse(ok)
        self.assertIn("think-fork-not-closed", out)
        self.assertIn("finish stop!=length", out)
        ok, out, _ = self.run_fork(img=self.tr("abX", "zzz"))  # the answer regex does not match
        self.assertFalse(ok)
        self.assertIn("think-fork-answer", out)
        self.assertRegex(out, r"VLC THINK clip=img1024 .* answer=0 ok=0")
        ok, out, _ = self.run_fork(vid=self.tr("abX" + "ABCDEFGH" * 6, content))  # repetition after the fork
        self.assertFalse(ok)
        self.assertIn("think-fork-rep", out)

    def test_mtpthink_content_near_tie(self):
        toks = seq(30)
        toks[20] = tk("A", "B", 0.3)
        base = self.tbase2(reasoning="why", toks=toks)
        ok, out, _ = self.run_think(bvid=base, tvid=self.tr("why", head(toks, 20) + "B"))
        self.assertTrue(ok, out)  # a content NEAR_TIE passes now
        self.assertRegex(out, r"verdict=NEAR_TIE .*region=content")
        self.assertRegex(out, r"VLC THINK clip=c1 region=content fork_char=\d+ served=1 closed=1 answer=na ok=1")
        # the default hit twin is a copy of tvid, so vid and vid-hit are both NEAR_TIE; img is EQUAL
        self.assertRegex(out, r"VLC LEG leg=mtpthink pairs=3 equal=1 near_tie=2 diverge=0 hits=1 want_hits=1 .* ok=1")
        ok, out, _ = self.run_think(bvid=base, tvid=self.tr("why", head(toks, 20) + "C"))  # twin: a content DIVERGE
        self.assertFalse(ok)
        self.assertRegex(out, r"VLC LEG leg=mtpthink pairs=3 .* diverge=2 .* ok=0")
        self.assertTrue(self.run_think()[0])  # control: the EQUAL pairs pass

    def test_mtpthink_body_omits_chat_template_kwargs(self):
        seen = []

        def fake(url, body=None):
            seen.append(body)
            return 200, {"choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}], "usage": {}}
        x = object.__new__(vlc.Ctx)
        x.n, x.mtp, x.leg_replies, x.last_resp = 0, False, [], None
        x.srv = types.SimpleNamespace(base="http://x", snapshot=lambda: [])
        with mock.patch.object(vlc.me_client, "http_json", fake), contextlib.redirect_stdout(io.StringIO()):
            x.ask([{"role": "user", "content": "q"}], "t", None, None, max_tokens=vlc.THINK_MAX_TOKENS)
            x.ask([{"role": "user", "content": "q"}], "t", None, False)  # control: thinking off sets the key
        self.assertNotIn("chat_template_kwargs", seen[0])
        self.assertEqual(seen[0]["max_tokens"], 2048)
        self.assertEqual(seen[1]["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(seen[1]["max_tokens"], vlc.MAX_TOKENS)

    def test_mtpthink_reasons(self):
        ok, out, _ = self.run_think(bvid=self.tbase(reasoning=""))
        self.assertFalse(ok)
        self.assertIn("think-not-served", out)
        allr = self.tbase(content="", finish="length")  # all reasoning, `</think>` never reached
        ok, out, _ = self.run_think(bvid=allr, tvid=with_content(mreply(text=allr["text"], finish="length"), ""))
        self.assertFalse(ok)
        self.assertIn("think-not-closed", out)
        self.assertNotIn("think-not-served", out)
        base = self.tbase()
        ok, out, _ = self.run_think(bvid=base, tvid=with_content(mreply(text=base["text"]), "different"))
        self.assertFalse(ok)  # EQUAL joined text, different content
        self.assertIn("content-diff", out)
        self.assertNotIn("think-not", out)

    def test_mtpthink_fork_region(self):
        base = {"text": "abcdef", "reasoning": "abc"}
        self.assertEqual(vlc.region_of(base, {"text": "abXdef"}), (2, "reasoning"))
        self.assertEqual(vlc.region_of(base, {"text": "abcdeX", "reasoning": "abc"}), (5, "content"))
        self.assertEqual(vlc.region_of(base, {"text": "abcd", "reasoning": "abc"}), (4, "content"))  # truncation: shorter length
        # video item whose MTP-on reply is all reasoning-side text with an empty answer: the only reason is the open thinking
        tvid = with_content(mreply(text="zzz", reasoning="zzz"), "")
        ok, out, _ = self.run_think(tvid=tvid)
        self.assertFalse(ok)
        self.assertRegex(out, r"verdict=THINK_FORK first_diff=0 fork_char=0 region=reasoning")
        self.assertEqual(re.findall(r"PAIRFAIL .*reasons=(.*)", out), ["think-fork-not-closed"] * 2)  # cold and hit pair

    def test_mtpthink_hit_twin(self):
        ok, out, _ = self.run_fork()
        self.assertTrue(ok, out)
        self.assertRegex(out, r"VLC LEG leg=mtpthink pairs=3 .* hits=1 want_hits=1 .* ok=1")
        self.assertRegex(out, r"VLC THINK clip=c1-hit ")
        base = self.tbase2()
        cold = self.tr("abX", base["content"])
        hit_text = self.tr("aXX", base["content"])  # differs from the cold reply at a character inside the reasoning
        for case, kw, want in (
                ("hit text", dict(hit=self.hit_of(hit_text)), "hit-vs-cold=DIVERGE@"),
                ("hit finish", dict(hit=self.hit_of(self.tr("abX", base["content"], finish="length"))),
                 "hit-vs-cold finish stop!=length"),
                ("hit not a hit", dict(hit=dict(cold, radix_hit=False, snap=0, replayed=0)), "hits=0 want_hits=1"),
                ("cold is a hit", dict(cold=self.hit_of(cold)), "cold-not-cold")):
            ok, out, _ = self.run_fork(**kw)
            self.assertFalse(ok, case)
            self.assertIn(want, out, case)

    def test_think_region_end_of_thinking(self):
        base = reply(text="abcZ")
        base.update(reasoning="abc", content="Z")
        test = mreply(text="abcdZ", reasoning="abcd")
        test["content"] = "Z"
        self.assertEqual(vlc.region_of(base, test), (3, "reasoning"))
        v = vlc.think_verdict(base, test)
        self.assertEqual(v, ("THINK_FORK", 3))
        self.assertNotIn("text-mismatch", pair(base, test, verdict=v, count_hit=False)["why"])
        test2 = mreply(text="abcZ", reasoning="abc")  # control: equal reasoning and content
        test2["content"] = "Z"
        self.assertEqual(vlc.think_verdict(base, test2), ("EQUAL", -1))

    def test_think_rep_raw(self):
        # raw reply texts of the measured thinking-default run (video clip and img1024, base then MTP-on)
        pairs = ((VID_OFF, VID_ON, 546), (IMG_OFF, IMG_ON, 50))
        for off, on, fc in pairs:
            self.assertEqual(next(k for k, (u, w) in enumerate(zip(off, on)) if u != w), fc)
            self.assertFalse(vlc.think_rep(off, on, fc))
        self.assertEqual([vlc.has_char_rep(t) for t in (VID_OFF, VID_ON, IMG_OFF, IMG_ON)], [False] * 4)  # as measured
        looped = VID_ON[:546] + "走走走走走走走走走走" * 6  # injected twin: a 10-character phrase six times after the fork
        self.assertTrue(vlc.think_rep(VID_OFF, looped, 546))
        self.assertFalse(vlc.think_rep(looped, looped, 546))  # control: the base tail repeats the same way
        base = self.tbase2()
        ok, out, _ = self.run_fork(vid=self.tr("abX" + "走走走走走走走走走走" * 6, base["content"]))
        self.assertFalse(ok)
        self.assertIn("think-fork-rep", out)

    # --- mtptool ---

    @staticmethod
    def tool_reply(args='{"city": "Paris"}', content="", finish="tool_calls", mtp=False, drafted=None, name="get_weather"):
        resp = {"choices": [{"message": {"content": content, "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": name, "arguments": args}}]}, "finish_reason": finish}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 20},
                "laiath_metrics": {"features": {"m5_mtp_drafted": drafted, "m5_mtp_accepted": None if drafted is None else 3}}}
        return vlc.reply_from(200, resp, mtp)

    def test_tool_calls_parsed(self):
        r = self.tool_reply()
        self.assertEqual(r["calls"], [("get_weather", {"city": "Paris"})])
        self.assertEqual(self.tool_reply(args="{bad")["calls"], [("get_weather", "{bad")])
        self.assertEqual(vlc.reply_from(200, {"choices": [{"message": {"content": "x"}}]})["calls"], [])

    def test_tool_line(self):
        base, test = self.tool_reply(), self.tool_reply(mtp=True, drafted=5)
        self.assertEqual(vlc.tool_line(base, test),
                         ("VLC MTPTOOL base_finish=tool_calls mtp_finish=tool_calls calls_equal=1 tail_clean=1 drafted=5 ok=1", True))
        self.assertFalse(vlc.tool_line(base, self.tool_reply(args='{"city": "Rome"}', mtp=True, drafted=5))[1])
        line, ok = vlc.tool_line(base, self.tool_reply(content="</tool_call>x", mtp=True, drafted=5))
        self.assertFalse(ok)
        self.assertIn("tail_clean=0", line)
        self.assertFalse(vlc.tool_line(self.tool_reply(finish="stop"), test)[1])
        self.assertFalse(vlc.tool_line(base, self.tool_reply(mtp=True, drafted=0))[1])
        self.assertFalse(vlc.tool_line(base, self.tool_reply(content="extra", mtp=True, drafted=5))[1])  # content not equal to base
        self.assertTrue(vlc.tool_line(self.tool_reply(content="hi"), self.tool_reply(content="hi", mtp=True, drafted=5))[1])

    def test_mtptool_leg(self):
        def run(test):
            x = self.fake_ctx({"mtptool-off": (self.tool_reply(), []), "mtptool": (test, [ACC])})
            return self.run_leg(vlc.leg_mtptool, x)
        ok, out = run(self.tool_reply(mtp=True, drafted=5))
        self.assertTrue(ok, out)
        self.assertRegex(out, r"VLC LEG leg=mtptool pairs=1 equal=1 .* ok=1")
        ok, out = run(self.tool_reply(args='{"city": "Rome"}', mtp=True, drafted=5))
        self.assertFalse(ok)
        self.assertIn("calls_equal=0", out)

    # --- MTPPOS ---

    def test_accept_info_and_pos_line(self):
        self.assertEqual(vlc.accept_info([ACC]), {"rounds_total": 10, "rounds_step0_survived": 8, "rounds_step1_survived": 5,
                                                  "draft_size": 2})
        self.assertEqual(vlc.pos_line("t", ["INFO other", ACC]), "VLC MTPPOS tag=t rounds=10 step0=8 step1=5 draft_size=2")
        self.assertEqual(vlc.pos_line("t", [LEGACY_ACC]), "VLC MTPPOS tag=t rounds=4 step0=3 step1=1 draft_size=na")  # no draft_size
        self.assertIsNone(vlc.pos_line("t", ["INFO nothing here"]))
        self.assertIsNone(vlc.accept_info(['INFO event="mtp_step_accept_rate" rounds_total=3']))  # incomplete line

    def test_mtpleg_needs_accept_line(self):
        self.assertTrue(vlc.mtp_leg_line("x", [(mreply(), [ACC])])[1])
        self.assertFalse(vlc.mtp_leg_line("x", [(mreply(), [])])[1])  # a drafting scheduler reply with no MTPPOS
        legacy = ["INFO mtp_legacy_bypass_entered x"]
        self.assertTrue(vlc.mtp_leg_line("x", [(mreply(), legacy)])[1])  # the legacy bypass is not held to the rule
        self.assertTrue(vlc.mtp_leg_line("x", [(mreply(), legacy + [LEGACY_ACC])])[1])
        self.assertTrue(vlc.mtp_leg_line("x", [(mreply(drafted=0, accepted=0, cc=3), [])])[1])  # not drafting: no line needed

    def ask_ctx(self, snapshot):
        x = object.__new__(vlc.Ctx)
        x.n, x.mtp, x.leg_replies, x.last_resp = 0, True, [], None
        x.srv = types.SimpleNamespace(base="http://x", snapshot=snapshot)
        return x

    def drafted_ask(self, snapshot):
        resp = {"choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": 20},
                "laiath_metrics": {"features": {"m5_mtp_drafted": 5, "m5_mtp_accepted": 3}}}
        x, buf = self.ask_ctx(snapshot), io.StringIO()
        with mock.patch.object(vlc.me_client, "http_json", lambda url, body=None: (200, resp)), \
                mock.patch.object(vlc.time, "sleep", lambda s: None), contextlib.redirect_stdout(buf):
            _, lines = x.ask([{"role": "user", "content": "q"}], "t", {"engine.disable_radix": "1"})
        return lines, buf.getvalue()

    def test_accept_line_after_the_reply(self):
        calls = [0]

        def late():  # the accept line is logged at slot finalize: it shows from the fifth snapshot on
            calls[0] += 1
            return [ACC] if calls[0] >= 5 else []
        lines, out = self.drafted_ask(late)
        self.assertEqual(lines, [ACC])
        self.assertIn("VLC MTPPOS tag=vlc-1-t rounds=10 step0=8 step1=5 draft_size=2", out)
        lines, out = self.drafted_ask(lambda: [])  # twin: the line never comes, no MTPPOS and a bounded wait
        self.assertEqual(lines, [])
        self.assertNotIn("VLC MTPPOS", out)

    # --- MTPDELTA ---

    def test_delta_cold(self):
        colds = {}
        line, eq = vlc.delta_check("radix", "radix-cold", "cold", [dl(-12, -12, "cold")], colds, "c")
        self.assertTrue(eq)
        self.assertEqual(line, "VLC MTPDELTA leg=radix tag=radix-cold cls=cold branch=cold mtp_delta=-12 session_delta=-12 "
                               "cold_delta=na equal=1")
        self.assertEqual(colds, {"c": -12})
        self.assertFalse(vlc.delta_check("radix", "t", "cold", [dl(-12, -10, "cold")], {}, "c")[1])  # session mismatch
        self.assertFalse(vlc.delta_check("radix", "t", "cold", [dl(-12, -12, "warm")], {}, "c")[1])
        self.assertFalse(vlc.delta_check("radix", "t", "cold", [dl(0, 0, "cold")], {}, "c")[1])  # not below 0
        colds = {}
        vlc.delta_check("radix", "t", "cold", [dl(-5, -5, "cold")], colds, "c")
        vlc.delta_check("prefix", "t", "cold", [dl(-9, -9, "cold")], colds, "c")
        self.assertEqual(colds["c"], -5)  # the first cold request of the clip keeps it

    def test_delta_hit(self):
        colds = {"c": -12}
        line, eq = vlc.delta_check("radix", "radix-hit", "hit", [dl(-12, 0, "full_skip")], colds, "c")
        self.assertTrue(eq)
        self.assertEqual(line, "VLC MTPDELTA leg=radix tag=radix-hit cls=hit branch=full_skip mtp_delta=-12 session_delta=0 "
                               "cold_delta=-12 equal=1")
        for br in ("shared_skip", "warm"):
            self.assertTrue(vlc.delta_check("radix", "t", "hit", [dl(-12, 0, br)], colds, "c")[1])
        self.assertFalse(vlc.delta_check("radix", "t", "hit", [dl(0, 0, "full_skip")], colds, "c")[1])  # the buffer kept 0
        self.assertFalse(vlc.delta_check("radix", "t", "hit", [dl(-12, 0, "cold")], colds, "c")[1])  # a hit that ran cold
        self.assertFalse(vlc.delta_check("radix", "t", "hit", [dl(-7, 0, "warm")], colds, "c")[1])  # another clip's delta
        self.assertFalse(vlc.delta_check("radix", "t", "hit", [dl(-12, 0, "full_skip")], {}, "c")[1])  # no cold delta of the clip
        self.assertFalse(vlc.delta_check("radix", "t", "midenv", [dl(-12, 0, "warm")], colds, "c")[1])
        line, eq = vlc.delta_check("radix", "t", "hit", [], colds, "c")  # no line at all
        self.assertFalse(eq)
        self.assertIn("branch=na mtp_delta=na", line)

    def chain_ctx(self, prime_cold=False, cold_branch="cold", ref=None, cold_text="same", hit_text="same"):
        """One fake clip through radix then prefix; the prefix prime is a radix hit unless prime_cold. `ref` replaces the
        reference reply; cold_text / hit_text are the MTP-on cold and hit texts."""
        hit = dict(hit=True, snap=200, replayed=800, pt=1000)
        cold_lines = [ACC, dl(-12, -12, cold_branch)]
        hit_lines = [ACC, dl(-12, 0, "full_skip")]
        if ref is None:
            ref = ref_reply()
            ref["text"] = "same"
        table = {"radix-cold": (mreply(text=cold_text, pt=1000), cold_lines), "radix-hit": (mreply(text=hit_text, **hit), hit_lines),
                 "prefix-prime": ((mreply(text="same", pt=1000), cold_lines) if prime_cold else (mreply(text="same", **hit), hit_lines)),
                 "prefix-cold": (mreply(text=cold_text, pt=1000), cold_lines),
                 "prefix-hit": (mreply(text=hit_text, **hit), hit_lines), "radix-off": (ref, []), "prefix-off": (ref, [])}
        return self.fake_ctx(table)

    @staticmethod
    def cjk_fork_ref():
        toks = seq(30)
        toks[20] = tk("。", "，", 0.0149)
        return toks, ref_reply(toks)

    def test_prefix_hit_equals_cold(self):
        x = self.chain_ctx(prime_cold=True)
        ok, out = self.run_leg(vlc.leg_prefix, x)
        self.assertTrue(ok, out)
        self.assertRegex(out, r"VLC LEG leg=prefix pairs=2 .* hits=1 want_hits=1 .* ok=1")
        self.assertRegex(out, r"VLC MTPDELTA leg=prefix tag=prefix-cold cls=cold branch=cold")
        # mutated twin: the hit forks from the cold run at a base near-tie (cold EQUAL to base, hit NEAR_TIE)
        toks, ref = self.cjk_fork_ref()
        x = self.chain_ctx(prime_cold=True, ref=ref, cold_text=ref["text"], hit_text=head(toks, 20) + "，远处")
        ok, out = self.run_leg(vlc.leg_prefix, x)
        self.assertFalse(ok)
        self.assertRegex(out, r"VLC PAIRFAIL leg=prefix .*hit-vs-cold=DIVERGE@")
        self.assertRegex(out, r"VLC LEG leg=prefix pairs=2 .* ok=0")

    def test_hit_vs_cold_finish(self):
        for leg in (vlc.leg_radix, vlc.leg_prefix):
            x = self.chain_ctx(prime_cold=True)
            tag = "radix-hit" if leg is vlc.leg_radix else "prefix-hit"
            ok, out = self.run_leg(leg, x)
            self.assertTrue(ok, out)  # control: equal text and equal finish
            x = self.chain_ctx(prime_cold=True)
            base_ask = x.ask

            def ask(msg, t, *a, _tag=tag, _base=base_ask, **k):
                r, l = _base(msg, t, *a, **k)
                if t == _tag:
                    r = dict(r, finish="length")
                return r, l
            x.ask = ask
            ok, out = self.run_leg(leg, x)
            self.assertFalse(ok)
            self.assertRegex(out, r"VLC PAIRFAIL .*hit-vs-cold finish stop!=length")
        # control: a differing hit text keeps the text reason
        toks, ref = self.cjk_fork_ref()
        x = self.chain_ctx(prime_cold=True, ref=ref, cold_text=ref["text"], hit_text=head(toks, 20) + "，远处")
        ok, out = self.run_leg(vlc.leg_prefix, x)
        self.assertRegex(out, r"hit-vs-cold=DIVERGE@")

    def test_spec_ties_run_level(self):
        toks, ref = self.cjk_fork_ref()
        near = head(toks, 20) + "，远处"

        def p(text):
            return vlc.make_pair("radix", "c1", ref, mreply(text=text, pt=1000), (100, 200), "off", mk=MK, count_hit=False)
        p1, p2, p3 = p(near), p(near), p(ref["text"])
        self.assertEqual(p3["verdict"], "EQUAL")
        x = self.fake_ctx({})
        x.finish("mtpvid", [p1], 0)
        x.finish("radix", [p2, p3], 0)
        self.assertEqual(x.spec_ties, 1)
        self.assertEqual(x.spec_ties, 1)
        # mutated twin: a different MTP-on text is a second fork
        x = self.fake_ctx({})
        x.finish("mtpvid", [p1], 0)
        x.finish("radix", [p(head(toks, 20) + "，近处"), p3], 0)
        self.assertEqual(x.spec_ties, 2)
        self.assertEqual(vlc.Ctx.spec_tie_keys, frozenset())

    def test_spectie_replies_run_level(self):
        toks, ref = self.cjk_fork_ref()
        eq_text = ref["text"]

        def near(k):
            return head(toks, 20) + "，" + k + "远"

        def p(leg, text, clip="c1", r=ref):
            return vlc.make_pair(leg, clip, r, mreply(text=text, pt=1000), (100, 200), "off", mk=MK, count_hit=False)

        def run(*groups):
            x = self.fake_ctx({})
            with contextlib.redirect_stdout(io.StringIO()):
                for leg, pairs in groups:
                    x.finish(leg, pairs, 0)
            eq, fk = x.spec_eq_replies, x.spec_fork_replies
            return x, vlc.spectie_line(x.spec_ties, len(eq | fk), len(eq - fk))

        # the M02 shape: two distinct forked replies, one on three legs, the other on two
        x, (line, ok) = run(("mtpvid", [p("mtpvid", near("a"))]),
                            ("radix", [p("radix", near("a")), p("radix", near("a"))]),
                            ("prefix", [p("prefix", near("b")), p("prefix", near("b"))]))
        self.assertEqual((len(x.spec_eq_replies | x.spec_fork_replies), len(x.spec_eq_replies)), (2, 0))
        self.assertTrue(ok, line)
        four = ("mtpvid", [p("mtpvid", near(k)) for k in "abcd"])
        self.assertFalse(run(four)[1][1])  # 4 replies, all forked
        # twin: one reply EQUAL
        self.assertTrue(run(four, ("radix", [p("radix", eq_text)]))[1][1])
        # a reply text EQUAL against one reference and NEAR_TIE against another counts forked
        ref_b = dict(ref, text=near("a"))
        mixed = ("radix", [p("radix", near("a"), r=ref_b), p("radix", near("a"))])
        x, (line, ok) = run(mixed, ("mtpvid", [p("mtpvid", near(k)) for k in "bcd"]))
        self.assertEqual((len(x.spec_eq_replies - x.spec_fork_replies), len(x.spec_fork_replies)), (0, 4))
        self.assertFalse(ok, line)
        # exempt rows carry no reply_key
        think = p("mtpthink", eq_text)
        empty = p("mtpimg", "", r=dict(ref, text=""))
        self.assertEqual((think["verdict"], think["reply_key"]), ("EQUAL", None))
        self.assertEqual((empty["verdict"], empty["reply_key"]), ("EQUAL", None))
        self.assertFalse(run(four, ("mtpthink", [think]), ("mtpimg", [empty]))[1][1])
        # mutated twin: the same EQUAL pair on a leg that counts makes the run pass
        counted = p("mtpimg", eq_text)
        self.assertIsNotNone(counted["reply_key"])
        self.assertTrue(run(four, ("mtpimg", [counted]))[1][1])
        self.assertEqual(vlc.Ctx.spec_eq_replies, frozenset())
        self.assertEqual(vlc.Ctx.spec_fork_replies, frozenset())

    def test_leg_cap_spec_forks(self):
        toks, ref = self.cjk_fork_ref()
        spec = [vlc.make_pair("mtpvid", "c1", ref, mreply(text=head(toks, 20) + "，" + k, pt=1000), (100, 200), "off",
                              mk=MK, count_hit=False) for k in "abc"]
        line, ok = vlc.summarize("mtpvid", spec, 0)
        self.assertTrue(ok, line)
        self.assertIn("near_tie=3", line)
        ref_t, test_t = fork(20, base_gap=3.0, test_gap=3.0)
        off = [pair(reply(toks=ref_t), reply(toks=test_t), count_hit=False) for _ in range(2)]
        off.append(pair(reply(), reply(), count_hit=False))
        self.assertEqual([p["verdict"] for p in off], ["NEAR_TIE", "NEAR_TIE", "EQUAL"])
        self.assertFalse(vlc.summarize("radix", off, 0)[1])  # MTP-off ties keep the cap
        self.assertTrue(vlc.summarize("radix", off[1:], 0)[1])  # control: one tie in two pairs

    def test_prefix_mtp_off_unchanged(self):
        r = reply(text="same")
        hit = reply(text="same", hit=True, snap=200, replayed=800, pt=1000)
        x = self.fake_ctx({"prefix-prime": (r, []), "prefix-off": (r, []), "prefix-hit": (hit, [])})
        x.mtp = False
        ok, out = self.run_leg(vlc.leg_prefix, x)
        self.assertTrue(ok, out)
        self.assertRegex(out, r"VLC LEG leg=prefix pairs=1 .* ok=1")
        self.assertNotIn("prefix-cold", [t for t, _, _ in x.seen])

    def test_fork_counted_once(self):
        toks, ref = self.cjk_fork_ref()
        near = head(toks, 20) + "，远处"
        x = self.chain_ctx(prime_cold=True, ref=ref, cold_text=near, hit_text=near)
        ok, out = self.run_leg(vlc.leg_radix, x)
        self.assertTrue(ok, out)
        self.assertRegex(out, r"VLC LEG leg=radix pairs=2 .* near_tie=1 .* ok=1")
        self.assertEqual(x.spec_ties, 1)
        # twin: a distinct fork per clip counts per fork
        pairs = []
        for clip in ("c1", "c2"):
            for t in (mreply(text=near, pt=1000), mreply(text=near, pt=1000)):
                pairs.append(vlc.make_pair("radix", clip, ref, t, (100, 200), "off", mk=MK, count_hit=False))
        self.assertRegex(vlc.summarize("radix", pairs, 0)[0], r"pairs=4 .* near_tie=2 ")
        self.assertRegex(vlc.summarize("radix", pairs[:2], 0)[0], r"pairs=2 .* near_tie=1 ")

    def test_near_tie_char_repetition(self):
        toks, ref = self.cjk_fork_ref()
        rep = head(toks, 20) + "，" + "远处的山峰很高。" * 6
        p = pair(ref, mreply(text=rep, pt=1000), count_hit=False)
        self.assertEqual((p["verdict"], p["rep"]), ("NEAR_TIE", 1))
        self.assertFalse(vlc.summarize("radix", [p], 0)[1])
        p = pair(ref, mreply(text=head(toks, 20) + "，远处", pt=1000), count_hit=False)
        self.assertEqual((p["verdict"], p["rep"]), ("NEAR_TIE", 0))  # same fork, no repetition
        self.assertTrue(vlc.has_char_rep("远处的山峰很高。" * 6))
        self.assertFalse(vlc.has_char_rep("远处的山峰很高。" * 5))

    def test_mtp_ref_asks_five_tops(self):
        bodies = []

        def http_json(url, body):
            bodies.append(body)
            return 200, {}
        for mtp in (True, False):
            x = object.__new__(vlc.Ctx)
            x.n, x.mtp, x.leg_replies = 0, mtp, []
            x.srv = types.SimpleNamespace(snapshot=lambda: [], base="http://x")
            with contextlib.redirect_stdout(io.StringIO()), \
                    mock.patch.object(vlc.me_client, "http_json", http_json), \
                    mock.patch.object(vlc, "reply_from", lambda s, r, m: ref_reply()):
                x.ask([{"role": "user", "content": "q"}], "t", x.ref_extras)
        self.assertEqual([b["top_logprobs"] for b in bodies], [5, 2])

    def test_radix_then_prefix_on_one_clip(self):
        x = self.chain_ctx()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertTrue(vlc.leg_radix(x))
            self.assertTrue(vlc.leg_prefix(x))
        out = buf.getvalue()
        self.assertRegex(out, r"VLC LEG leg=prefix pairs=2 .* hits=1 want_hits=1 .* ok=1")
        self.assertRegex(out, r"VLC MTPDELTA leg=prefix tag=prefix-prime cls=hit branch=full_skip mtp_delta=-12 "
                              r"session_delta=0 cold_delta=-12 equal=1")  # the prime is a hit judged against the radix cold delta
        self.assertRegex(out, r"VLC MTPDELTA leg=prefix tag=prefix-hit cls=hit .* equal=1")

    def test_prefix_alone_prime_is_cold(self):
        x = self.chain_ctx(prime_cold=True)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertTrue(vlc.leg_prefix(x))
        out = buf.getvalue()
        self.assertRegex(out, r"VLC MTPDELTA leg=prefix tag=prefix-prime cls=cold branch=cold .* cold_delta=na equal=1")
        self.assertRegex(out, r"VLC MTPDELTA leg=prefix tag=prefix-hit cls=hit .* cold_delta=-12 equal=1")
        self.assertRegex(out, r"VLC LEG leg=prefix pairs=2 ")

    def test_cold_classified_request_on_warm_branch_fails(self):
        x = self.chain_ctx(cold_branch="warm")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertFalse(vlc.leg_radix(x))
        out = buf.getvalue()
        self.assertRegex(out, r"VLC MTPDELTA leg=radix tag=radix-cold cls=cold branch=warm .* equal=0")
        self.assertIn("delta-radix-cold", out)
        self.assertRegex(out, r"VLC LEG leg=radix pairs=2 .* ok=0")

    # --- MTPSTOP, CHUNK ---

    def stop_pair(self, ref_finish="stop", test_finish="stop", drafted=5, text=None, ref=None):
        base = ref if ref is not None else ref_reply(finish=ref_finish)
        test = mreply(text=base["text"] if text is None else text, finish=test_finish, drafted=drafted, pt=1000)
        return pair(base, test, count_hit=False)["stop"]

    def test_stop_pairs(self):
        self.assertEqual(self.stop_pair(), 1)
        self.assertEqual(self.stop_pair("tool_calls", "tool_calls"), 1)
        self.assertEqual(self.stop_pair(test_finish="length"), 0)
        self.assertEqual(self.stop_pair(ref_finish="length", test_finish="length"), 0)
        self.assertEqual(self.stop_pair(drafted=0), 0)
        self.assertEqual(self.stop_pair(text="other"), 0)  # not EQUAL
        both = mreply(text="same", pt=1000)  # a pair of two MTP-on replies is no base pair
        self.assertEqual(pair(both, mreply(text="same", pt=1000), count_hit=False)["stop"], 0)

    def test_stop_pairs_counted_by_finish(self):
        x = object.__new__(vlc.Ctx)
        x.mtp, x.leg_replies, x.spec_ties, x.short_prompt = True, [(mreply(), [ACC])], 0, 0
        base = ref_reply()
        good = pair(base, mreply(text=base["text"], pt=1000), count_hit=False)
        bad = pair(base, mreply(text=base["text"], pt=1000, drafted=0), count_hit=False)
        with contextlib.redirect_stdout(io.StringIO()):
            x.finish("radix", [good, bad, good], 0)
        self.assertEqual(x.stop_pairs, 2)

    def test_chunk_line(self):
        startup = "[prefill] effective prefill_chunk_size = 1024 (max_concurrent=1)"
        self.assertEqual(vlc.chunk_line(1024, ["x", startup]), ("VLC CHUNK want=1024 effective=1024 ok=1", True))
        self.assertEqual(vlc.chunk_line(4096, ["x", startup]), ("VLC CHUNK want=4096 effective=1024 ok=0", False))
        self.assertEqual(vlc.chunk_line(1024, ["x"]), ("VLC CHUNK want=1024 effective=na ok=0", False))


class ExtractorTest(unittest.TestCase):
    """U2: the frame extractor on a synthetic 12-frame mp4 (av is required: a missing av fails, it does not skip)."""

    def setUp(self):
        import laiath_tmp
        self.tmp = laiath_tmp.mkdtemp("vlx-")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        src = os.path.join(self.tmp, "src")
        os.makedirs(os.path.join(src, "video"))
        os.makedirs(os.path.join(src, "caption_prompt"))
        for f, t in (("prompt_video_concrete.txt", "caption text\n"), ("prompt_detail_description.txt", "detail text\n")):
            with open(os.path.join(src, "caption_prompt", f), "w", encoding="utf-8") as fh:
                fh.write(t)
        self.src = src
        self.make_mp4(os.path.join(src, "video", "clip_a.mp4"))

    @staticmethod
    def make_mp4(path):
        import av
        from PIL import Image
        with av.open(path, "w") as c:
            s = c.add_stream("mpeg4", rate=6)
            s.width, s.height, s.pix_fmt = 192, 128, "yuv420p"
            for k in range(12):
                fr = av.VideoFrame.from_image(Image.new("RGB", (192, 128), (20 * k, 255 - 20 * k, 40)))
                fr.pts = k
                for pkt in s.encode(fr):
                    c.mux(pkt)
            for pkt in s.encode():
                c.mux(pkt)

    def run_extractor(self, out):
        script = os.path.join(VISION, "video_frames_extract.py")
        p = subprocess.run([sys.executable, "-I", script, "--src", self.src, "--out", out], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        return p.stdout.strip().splitlines()[-1]

    def test_extract_deterministic_manifest(self):
        o1, o2 = os.path.join(self.tmp, "o1"), os.path.join(self.tmp, "o2")
        last = self.run_extractor(o1)
        self.run_extractor(o2)
        self.assertEqual(last, "VIDEO-FIXTURES clips=2 short=1 long=1 ok")
        m1 = open(os.path.join(o1, "manifest.json"), "rb").read()
        self.assertEqual(m1, open(os.path.join(o2, "manifest.json"), "rb").read())
        man = json.loads(m1)
        self.assertEqual(man["schema"], "vl-video-fixtures/v1")
        self.assertEqual(man["prompts"], {"caption": "caption text", "detail": "detail text"})
        by = {c["profile"]: c for c in man["clips"]}
        self.assertEqual((len(by["short"]["frames"]), len(by["long"]["frames"])), (8, 32))
        for c in man["clips"]:
            self.assertEqual(len(c["frames"]) % 2, 0)
            self.assertEqual(c["frames_indices"], sorted(c["frames_indices"]))
            self.assertEqual(c["total_num_frames"], 12)
            self.assertEqual((c["width"] % 32, c["height"] % 32), (0, 0))
            self.assertAlmostEqual(c["fps"], 6.0, places=3)
            for f in c["frames"]:
                self.assertEqual(open(os.path.join(o1, f), "rb").read(), open(os.path.join(o2, f), "rb").read())
        self.assertEqual(max(by["short"]["width"], by["short"]["height"]), 448)
        self.assertEqual(max(by["long"]["width"], by["long"]["height"]), 640)

    def test_extract_validate_controls(self):
        ex = load("video_frames_extract")
        self.assertEqual(ex.sample_indices(12, 8), [0, 2, 3, 5, 6, 8, 9, 11])
        self.assertEqual(ex.target_size(192, 128, 448), (448, 288))
        o = os.path.join(self.tmp, "o")
        self.run_extractor(o)
        man = json.load(open(os.path.join(o, "manifest.json"), encoding="utf-8"))
        self.assertEqual(ex.validate(man, o), [])
        man["clips"][0]["frames"] = man["clips"][0]["frames"][:-1]  # odd count
        self.assertTrue(ex.validate(man, o))
        man = json.load(open(os.path.join(o, "manifest.json"), encoding="utf-8"))
        man["clips"][0]["frames_indices"].reverse()  # decreasing
        self.assertTrue(ex.validate(man, o))


class EffectiveFreeBytesTests(unittest.TestCase):
    def _meminfo(self, text):
        import tempfile
        d = tempfile.mkdtemp(dir=os.path.join(REPO, ".laiath", "tmp"))
        self.addCleanup(shutil.rmtree, d, True)
        p = os.path.join(d, "meminfo")
        with open(p, "w", encoding="utf-8") as f:
            f.write(text)
        return p

    def test_uses_memavailable_when_sysman_mirrors_memfree(self):
        p = self._meminfo("MemTotal: 100000 kB\nMemFree: 1000 kB\nMemAvailable: 50000 kB\n")
        free, note = vlc.effective_free_bytes(1000 * 1024, p)
        self.assertEqual(free, 50000 * 1024)
        self.assertIn("MemFree=1024000", note)
        self.assertIn("MemAvailable=51200000", note)

    def test_dedicated_vram_value_is_kept(self):
        p = self._meminfo("MemFree: 1000 kB\nMemAvailable: 50000 kB\n")
        self.assertEqual(vlc.effective_free_bytes(30_000_000_000, p)[0], 30_000_000_000)

    def test_falls_back_to_memfree_without_memavailable(self):
        p = self._meminfo("MemFree: 1000 kB\n")
        free, note = vlc.effective_free_bytes(1000 * 1024, p)
        self.assertEqual(free, 1000 * 1024)
        self.assertIn("MemAvailable=absent", note)


if __name__ == "__main__":
    unittest.main()

