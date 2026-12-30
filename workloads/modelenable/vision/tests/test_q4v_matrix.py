# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests of the pure functions of q4v_matrix.py (no server, no GPU).

Positive controls: the DIVERGE rows (margin 3.6, missing logprobs, length difference) are the mutated inputs under which
the EQUAL / NEAR_TIE rows would be wrong."""

import importlib.util
import os
import sys
import unittest

VISION = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load():
    spec = importlib.util.spec_from_file_location("q4v_matrix", os.path.join(VISION, "q4v_matrix.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["q4v_matrix"] = mod
    spec.loader.exec_module(mod)
    return mod


Q = load()


def tok(t, top1=-0.1, second="z", gap=5.0):
    return (t, [(t, top1), (second, top1 - gap)])


class RefMarginVerdict(unittest.TestCase):
    def test_equal(self):
        a = [tok("a"), tok("b")]
        self.assertEqual(Q.ref_margin_verdict(a, [tok("a"), tok("b")]), ("EQUAL", -1, None))

    def test_near_tie_margin_3_4(self):
        ref = [tok("a"), tok("b", gap=3.4)]
        v, i, m = Q.ref_margin_verdict(ref, [tok("a"), tok("c")])
        self.assertEqual((v, i), ("NEAR_TIE", 1))
        self.assertAlmostEqual(m, 3.4)

    def test_diverge_margin_3_6(self):
        ref = [tok("a"), tok("b", gap=3.6)]
        v, i, m = Q.ref_margin_verdict(ref, [tok("a"), tok("c")])
        self.assertEqual((v, i), ("DIVERGE", 1))
        self.assertAlmostEqual(m, 3.6)

    def test_missing_logprobs(self):
        self.assertEqual(Q.ref_margin_verdict([], [tok("a")])[0], "DIVERGE")
        self.assertEqual(Q.ref_margin_verdict([tok("a")], [])[0], "DIVERGE")

    def test_truncation_diverges(self):
        self.assertEqual(Q.ref_margin_verdict([tok("a"), tok("b")], [tok("a")])[0], "DIVERGE")

    def test_margin_format(self):
        self.assertEqual(Q.fmt_margin(None), "na")
        self.assertEqual(Q.fmt_margin(3.4), "3.400")


class Routes(unittest.TestCase):
    LOG = ["x", "[route] request=1 reason=q4m_image_ar", "[route] reason=q4m_image_ar", "event=video_route_ar req_id=2"]

    def test_count(self):
        self.assertEqual(Q.count_route(self.LOG, Q.IMAGE_ROUTE), 2)
        self.assertEqual(Q.count_route(self.LOG, Q.VIDEO_ROUTE), 1)
        self.assertEqual(Q.count_route([], Q.IMAGE_ROUTE), 0)

    def test_route_of(self):
        self.assertEqual(Q.route_of(self.LOG[:1], self.LOG[:2]), Q.IMAGE_ROUTE)
        self.assertEqual(Q.route_of(self.LOG[:3], self.LOG), Q.VIDEO_ROUTE)
        self.assertEqual(Q.route_of(self.LOG, self.LOG), "none")

    def test_route_of_expected_key_wins_when_both_grew(self):
        both = ["[route] reason=q4m_image_ar", "event=video_route_ar req_id=2"]
        self.assertEqual(Q.route_of([], both), Q.IMAGE_ROUTE)  # no preference: image first
        self.assertEqual(Q.route_of([], both, Q.VIDEO_ROUTE), Q.VIDEO_ROUTE)
        self.assertEqual(Q.route_of([], both[:1], Q.VIDEO_ROUTE), Q.IMAGE_ROUTE)  # wanted line absent


class Aggregate(unittest.TestCase):
    def test_all_ok(self):
        self.assertEqual(Q.aggregate(["EQUAL", "NEAR_TIE", "EQUAL"]), (3, 3, 1))

    def test_one_diverge(self):
        self.assertEqual(Q.aggregate(["EQUAL", "DIVERGE", "EQUAL"]), (2, 3, 0))

    def test_empty_is_not_ok(self):
        self.assertEqual(Q.aggregate([]), (0, 0, 0))


class Counters(unittest.TestCase):
    def test_spec_counters(self):
        r = {"laiath_metrics": {"features": {"m5_mtp_drafted": 6, "m5_mtp_accepted": 4}}}
        self.assertEqual(Q.spec_counters(r), (6, 4))
        self.assertEqual(Q.spec_counters({}), (None, None))
        self.assertEqual(Q.spec_counters({"laiath_metrics": {"features": {"m5_mtp_drafted": 0}}}), (0, None))

    def test_fmt_count_keeps_absent_apart_from_zero(self):
        self.assertEqual((Q.fmt_count(None), Q.fmt_count(0), Q.fmt_count(7)), ("None", "0", "7"))

    def test_server_argv_lowmem_only_big_ctx_mix(self):
        big = Q.server_argv("mtp-batch-mix", "m", None, 4, 8192)
        self.assertEqual(big[-2:], ["--prefill-chunk-size", "1024"])
        self.assertNotIn("--prefill-chunk-size", Q.server_argv("mtp-batch-mix", "m", None, 4, None))
        self.assertNotIn("--prefill-chunk-size", Q.server_argv("mtp-batch", "m", None, 4, 8192))
        self.assertTrue(Q.lowmem_leg("mtp-batch-mix", 12288))
        self.assertFalse(Q.lowmem_leg("mtp-batch-mix", 4096))

    def test_server_argv(self):
        self.assertIn("--no-mtp", Q.server_argv("ar-radix", "m"))
        self.assertNotIn("--no-mtp", Q.server_argv("mtp", "m"))
        self.assertEqual(Q.server_argv("dflash2", "m", "d")[:3], ["--no-mtp", "--dflash2-draft", "d"])


class ResolveModels(unittest.TestCase):
    """The box layout: a 2-shard split in a quant subdirectory, an IQ4 twin, decoy dirs, mmproj at the top, the draft elsewhere."""

    def setUp(self):
        import tempfile
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = os.path.join(self.tmp.name, "models")
        self.dd = os.path.join(self.tmp.name, "drafts")
        for rel in ("UD-Q4_K_M/M-UD-Q4_K_M-00001-of-00002.gguf", "UD-Q4_K_M/M-UD-Q4_K_M-00002-of-00002.gguf",
                    "UD-IQ4_NL/M-UD-IQ4_NL-00001-of-00002.gguf", "badtype/badtype.gguf", "badproj/badproj.gguf",
                    "mmproj-BF16.gguf"):
            self.touch(self.d, rel)

    @staticmethod
    def touch(root, rel):
        p = os.path.join(root, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "w").close()

    def test_split_model_resolves_to_first_shard(self):
        g, m, dr = Q.resolve_models("auto", "auto", None, model_dir=self.d)
        self.assertEqual(g, os.path.join(self.d, "UD-Q4_K_M", "M-UD-Q4_K_M-00001-of-00002.gguf"))
        self.assertEqual(m, os.path.join(self.d, "mmproj-BF16.gguf"))
        self.assertIsNone(dr)

    def test_single_file_at_top_level(self):
        d = os.path.join(self.tmp.name, "flat")
        self.touch(d, "M-UD-Q4_K_M.gguf")
        self.touch(d, "mmproj-BF16.gguf")
        self.assertEqual(Q.resolve_models("auto", "auto", None, model_dir=d)[0], os.path.join(d, "M-UD-Q4_K_M.gguf"))

    def test_missing_model_is_inconclusive(self):
        os.remove(os.path.join(self.d, "UD-Q4_K_M", "M-UD-Q4_K_M-00001-of-00002.gguf"))
        with self.assertRaises(Q.Inconclusive):  # only the later shard is left: never chosen
            Q.resolve_models("auto", "auto", None, model_dir=self.d)

    def test_draft_found_in_draft_dir(self):
        self.touch(self.dd, "dflash2-M-BF16.gguf")
        dr = Q.resolve_models("auto", "auto", "auto", model_dir=self.d, draft_dirs=(self.d, self.dd))[2]
        self.assertEqual(dr, os.path.join(self.dd, "dflash2-M-BF16.gguf"))

    def test_draft_absent_is_none(self):
        self.assertIsNone(Q.resolve_models("auto", "auto", "auto", model_dir=self.d, draft_dirs=(self.d, self.dd))[2])


class PlainText(unittest.TestCase):
    def test_plain_verdict(self):
        self.assertEqual(Q.plain_verdict("abc", "abc"), "EQUAL")
        self.assertEqual(Q.plain_verdict("abc", "abd"), "DIVERGE")

    def test_counters_ok(self):
        self.assertTrue(Q.counters_ok(6, 4))
        for d, a in ((None, 4), (6, None), (0, 4), (6, 0), (True, 4), (None, None)):
            self.assertFalse(Q.counters_ok(d, a), (d, a))

    def test_request_kwargs_without_logprobs(self):
        kw = Q.request_kwargs(64, want_logprobs=False)
        self.assertNotIn("logprobs", kw)
        self.assertNotIn("top_logprobs", kw)
        self.assertEqual((kw["temperature"], kw["max_tokens"]), (0, 64))
        self.assertTrue(Q.request_kwargs(64)["logprobs"])
        self.assertEqual(Q.request_kwargs(64)["top_logprobs"], 2)

    def test_route_samples_per_leg(self):
        mtp_video = ["[route] req_id=1 reason=q4m_image_ar"]
        self.assertEqual(Q.route_of([], mtp_video, Q.VIDEO_ROUTE_MTP), "q4m_image_ar")
        df2_video = mtp_video + ["event=video_route_ar req_id=1"]
        self.assertEqual(Q.route_of([], df2_video, Q.VIDEO_ROUTE_DF2), "video_route_ar")
        self.assertEqual(Q.route_of([], mtp_video, Q.VIDEO_ROUTE_DF2), "q4m_image_ar")


HIST_LOG = ["x", "DF2-ACCEPT-HIST n_rounds=12 accept_len_mean=2.500 per_pos=0.900,0.700,0.400",
            "DF2-ACCEPT-HIST n_rounds=3 accept_len_mean=1.000 per_pos=0.500"]
AR_LINE = "[route] request=1 route=ar reason=q4m_image_ar"
SPEC_LINES = ["[route] request=2 route=spec", "MTP-POS rid=a delta=0"]


class LogParsers(unittest.TestCase):
    def test_parse_df2_hist(self):
        h = Q.parse_df2_hist(HIST_LOG)
        self.assertEqual(h[0], (12, 2.5, [0.9, 0.7, 0.4]))
        self.assertEqual(len(h), 2)
        self.assertEqual(Q.parse_df2_hist(["nothing"]), [])

    def test_new_lines_is_the_append_only_delta(self):
        self.assertEqual(Q.new_lines(["a", "b"], ["a", "b", "c", "d"]), ["c", "d"])
        self.assertEqual(Q.new_lines(["a"], ["a"]), [])

    def test_mtp_pos_deltas(self):
        log = ["MTP-POS rid=a delta=0", "noise", "MTP-POS rid=b delta=-2"]
        self.assertEqual(Q.mtp_pos_deltas(log), [0, -2])
        self.assertEqual(Q.last_delta(log), -2)
        self.assertIsNone(Q.last_delta(["noise"]))
        self.assertEqual((Q.fmt_delta(0), Q.fmt_delta(None)), ("0", "none"))

    def test_route_marker_positive_parse(self):
        self.assertEqual(Q.route_marker(SPEC_LINES, True), "spec")
        # positive controls: each missing ingredient flips the answer
        self.assertEqual(Q.route_marker(SPEC_LINES, False), "none")  # counters not positive
        self.assertEqual(Q.route_marker(SPEC_LINES + [AR_LINE], True), "ar")  # an AR line wins
        self.assertEqual(Q.route_marker(["x"], True), "none")  # no marker at all
        self.assertEqual(Q.route_marker([AR_LINE], False), "ar")

    def test_df2_route(self):
        self.assertEqual(Q.df2_route(["x"], 4), "spec")
        self.assertEqual(Q.df2_route(["x"], 0), "none")
        self.assertEqual(Q.df2_route([AR_LINE], 4), "ar")
        self.assertEqual(Q.df2_route(["DF2-ROUTE req=1 route=ar reason=igpu_no_ragged"], 4), "ar")

    def test_df2_multislot_patterns(self):
        ok = "DF2-ROUTE req=1 route=ar reason=igpu_no_ragged"
        self.assertTrue(Q.DF2_AR_RE.search(ok))
        self.assertFalse(Q.DF2_AR_RE.search("DF2-ROUTE req=1 route=spec"))
        self.assertTrue(Q.DF2_WARN_RE.search("[q4m_df2] warn=1 route=ar reason=igpu_no_ragged max_concurrent=2: ok"))
        self.assertFalse(Q.DF2_WARN_RE.search("[q4m_df2] warn=0"))

    def test_ar_lines_counts_both_visual_markers(self):
        self.assertEqual(Q.ar_lines([AR_LINE, "event=video_route_ar req_id=2", "x"]), 2)


class TextRefVerdict(unittest.TestCase):
    REF = {"text": "ab cd", "toks": [tok("ab"), tok(" "), tok("cd", gap=3.4)]}

    def test_equal(self):
        self.assertEqual(Q.text_ref_verdict(self.REF, "ab cd"), ("EQUAL", -1, None))

    def test_near_tie_at_margin_3_4(self):
        v, k, m = Q.text_ref_verdict(self.REF, "ab ce")
        self.assertEqual((v, k), ("NEAR_TIE", 2))
        self.assertAlmostEqual(m, 3.4)

    def test_diverge_at_margin_3_6(self):  # positive control: the same text with a wider margin is DIVERGE
        ref = {"text": "ab cd", "toks": [tok("ab"), tok(" "), tok("cd", gap=3.6)]}
        self.assertEqual(Q.text_ref_verdict(ref, "ab ce")[0], "DIVERGE")

    def test_early_stop_diverges_unless_prefix_allowed(self):
        self.assertEqual(Q.text_ref_verdict(self.REF, "ab")[0], "DIVERGE")
        self.assertEqual(Q.text_ref_verdict(self.REF, "ab", allow_prefix=True)[0], "EQUAL")

    def test_empty_reply_diverges(self):
        self.assertEqual(Q.text_ref_verdict(self.REF, "")[0], "DIVERGE")

    def test_num_margin_is_numeric(self):
        self.assertEqual(Q.num_margin(3.4), "3.400")
        self.assertEqual(Q.num_margin(None, [tok("a", gap=4.0), tok("b", gap=2.5)]), "2.500")
        self.assertEqual(Q.num_margin(None, []), "0.000")
        self.assertEqual(Q.num_margin(float("inf"), [tok("a", gap=4.0)]), "4.000")


class CountRule(unittest.TestCase):
    def test_exit_zero_only_for_3_0_or_2_1(self):
        self.assertEqual(Q.count_rule(["EQUAL"] * 3)[3], 1)
        self.assertEqual(Q.count_rule(["EQUAL", "EQUAL", "NEAR_TIE"])[3], 1)

    def test_positive_controls(self):
        self.assertEqual(Q.count_rule(["EQUAL", "NEAR_TIE", "NEAR_TIE"])[3], 0)  # 1/2: no EQUAL majority
        self.assertEqual(Q.count_rule(["EQUAL", "EQUAL", "DIVERGE"])[3], 0)  # a divergence with no near tie fails
        self.assertEqual(Q.count_rule([])[3], 0)

    def test_counts(self):
        self.assertEqual(Q.count_rule(["EQUAL", "NEAR_TIE", "DIVERGE"])[:3], (1, 1, 1))


class AcceptFloor(unittest.TestCase):
    def test_accept_rate(self):
        self.assertAlmostEqual(Q.accept_rate(10, 4), 0.4)
        self.assertEqual(Q.accept_rate(0, 0), 0.0)

    def test_floor_arithmetic(self):
        self.assertEqual(Q.floor_ok(0.5, 1.0, 0.5), 1)  # exactly at the floor
        self.assertEqual(Q.floor_ok(0.49, 1.0, 0.5), 0)  # positive control: just under
        self.assertEqual(Q.floor_ok(0.9, 0.0, 0.5), 0)  # no text baseline: never ok
        self.assertEqual(Q.floor_ok(0.3, 0.4, 0.5), 1)

    def test_weighted_mean(self):
        self.assertAlmostEqual(Q.weighted_mean([(1, 1.0), (3, 3.0)]), 2.5)
        self.assertEqual(Q.weighted_mean([]), 0.0)
        self.assertEqual(Q.weighted_mean([(0, 5.0)]), 0.0)


class Frames(unittest.TestCase):
    def test_parse_frames(self):
        self.assertEqual(Q.parse_frames("8,16"), [8, 16])
        self.assertEqual(Q.parse_frames("4"), [4])
        self.assertEqual(Q.parse_frames("768"), [768])

    def test_parse_frames_range(self):
        for bad in ("0", "769", "", "x", "8,0"):
            with self.assertRaises(ValueError, msg=bad):
                Q.parse_frames(bad)

    def test_formula_from_two_and_four_frame_anchors(self):
        p2, p4 = 200, 300  # 100 tokens per temporal group
        self.assertEqual(Q.frames_expected(8, p2, p4), 500)
        self.assertEqual(Q.frames_expected(16, p2, p4), 900)
        self.assertEqual(Q.frames_ok(8, 500, p2, p4, 8192), 1)
        self.assertEqual(Q.frames_ok(8, 501, p2, p4, 8192), 0)  # positive control: one token off
        self.assertEqual(Q.frames_ok(16, 900, p2, p4, 800), 0)  # does not fit the context
        self.assertEqual(Q.frames_ok(7, 400, p2, p4, 8192), 0)  # odd count


class Tags(unittest.TestCase):
    def test_mc_tag(self):
        self.assertEqual(Q.mc_tag(2, None), "mc=2")
        self.assertEqual(Q.mc_tag(4, 4096), "mc=4")
        self.assertEqual(Q.mc_tag(4, 8192), "mc=4 ctx=8192")

    def test_ref_key_and_fallback(self):
        self.assertEqual(Q.ref_key("image", 1), "image1")
        nine = {"text0": 1, "text1": 2, "image0": 3}
        old = {"text": 7, "image": 8, "video": 9}
        self.assertEqual(Q.ref_for(nine, "text", 1), 2)
        self.assertEqual(Q.ref_for(old, "image", 0), 8)  # 3-key file of the older leg

    def test_parse_free_mb(self):
        out = "MEM 0 loc=system free=%d size=1\nMEM 1 loc=device free=%d size=2\n" % (1024 ** 3, 5 * 1024 ** 2)
        self.assertEqual(Q.parse_free_mb(out), 5)
        self.assertEqual(Q.parse_free_mb("MEM 0 loc=system free=%d size=1" % (2 * 1024 ** 2)), 2)
        self.assertIsNone(Q.parse_free_mb("garbage"))
        self.assertEqual((Q.fmt_free(None), Q.fmt_free(7)), ("na", "7"))


class OrderAndArgv(unittest.TestCase):
    def test_order_sequence(self):
        names = [n for n, _, _ in Q.ORDER_SEQUENCE]
        self.assertEqual(names, ["image", "video", "text-after-visual", "image-resend", "image-cut", "text-after-cut",
                                 "image-logprobs"])
        self.assertEqual(dict((n, t) for n, _, t in Q.ORDER_SEQUENCE)["image-cut"], Q.CUT_TOKENS)  # short: cut in a draft window
        self.assertLess(Q.CUT_TOKENS, Q.MAX_TOKENS)
        kinds = {n: k for n, k, _ in Q.ORDER_SEQUENCE}
        self.assertEqual((kinds["text-after-visual"], kinds["text-after-cut"]), ("text", "text"))

    def test_new_leg_argv(self):
        for leg in ("ar-ref", "ar-recheck", "batch", "video-frames", "dflash2-hist", "dflash2-visual", "dflash2-multislot"):
            self.assertIn("--no-mtp", Q.server_argv(leg, "m", "d"), leg)
        for leg in ("mtp-batch", "mtp-batch-mix", "mtp-visual"):
            self.assertNotIn("--no-mtp", Q.server_argv(leg, "m", "d"), leg)
        argv = Q.server_argv("mtp-batch-mix", "m", None, 4, 8192)
        self.assertEqual(argv[argv.index("--max-concurrent") + 1], "4")
        self.assertEqual(argv[argv.index("--max-ctx") + 1], "8192")
        self.assertEqual(Q.server_argv("dflash2-multislot", "m", "d", 3, None)[:3], ["--no-mtp", "--dflash2-draft", "d"])
        self.assertEqual(Q.server_argv("video-frames", "m")[-1], "8192")

    def test_every_leg_has_a_function_or_the_sweep(self):
        for leg in Q.LEGS:
            self.assertTrue(leg in Q.LEG_FN or leg == "q36-sweep", leg)

    def test_old_legs_unchanged(self):
        self.assertEqual(Q.OLD_LEGS, ("ar-radix", "radix-text", "batch-mc4", "mtp", "dflash2"))

    def test_q36_checks_include_the_required_pair(self):
        import pathlib
        checks = Q.q36_checks("e", "g", "m", "d.gguf", "f", pathlib.Path("o"))
        by = {n: (argv, env) for n, argv, env in checks}
        self.assertIn("df2-n1-refused", by)
        self.assertNotIn("df2-n1-image", by)
        mv = by["mtp-video"][0]
        self.assertIn("--mtp-embedded", mv)
        self.assertNotIn("--mtp-gguf", mv)
        self.assertEqual(by["df2-n1-refused"][1], {"LAIATH_ME_EXTRA_ARGV": "--dflash2-draft d.gguf"})
        self.assertGreater(Q.Q36_TIMEOUT_S, 0)

    def test_q36_pass_rules(self):
        ok = "VLC PASS\n"
        mtp = lambda fired, drafted: f"VLC MTPLEG leg=mtpvid reqs=2 need=1 fired={fired} off_fired=0 drafted={drafted} accepted=1\n" + ok
        self.assertTrue(Q.q36_verdict("image", 0, ok, ""))
        self.assertFalse(Q.q36_verdict("image", 0, "nothing", ""))
        self.assertTrue(Q.q36_verdict("mtp-video", 0, mtp(3, 9), ""))
        self.assertFalse(Q.q36_verdict("mtp-video", 0, mtp(0, 9), ""))  # positive control: no draft fired
        self.assertFalse(Q.q36_verdict("mtp-video", 0, mtp(3, 0), ""))
        self.assertFalse(Q.q36_verdict("mtp-video", 0, ok, ""))
        msg = "engine_init failed: dflash2 and mtp are mutually exclusive per model"
        self.assertTrue(Q.q36_verdict("df2-n1-refused", 1, "", msg))
        self.assertFalse(Q.q36_verdict("df2-n1-refused", 0, ok, msg))  # server accepted the launch
        self.assertFalse(Q.q36_verdict("df2-n1-refused", 1, "", "some other failure"))
        self.assertFalse(Q.q36_verdict("df2-n1-refused", 75, "", ""))

    def test_q36_refusal_read_from_server_log(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            lg = os.path.join(d, "server.log")
            with open(lg, "w", encoding="utf-8") as f:
                f.write("x mutually exclusive per model y\n")
            self.assertTrue(Q.q36_verdict("df2-n1-refused", 75, f"SERVER_LOG {lg}\n", ""))

    def test_mtp_embedded_switch(self):
        base = ["--legs", "mtpvid", "--exe", "e", "--gguf", "g", "--mmproj", "m", "--fixtures", "f", "--out", "o"]
        a = Q.vl.parse_args(base + ["--mtp-embedded"])
        self.assertNotIn("--mtp-gguf", Q.vl.server_argv(a))
        x = Q.vl.Ctx(a, None, {}, [], [])
        self.assertTrue(x.mtp)
        self.assertFalse(Q.vl.Ctx(Q.vl.parse_args(base), None, {}, [], []).mtp)  # positive control

    def test_q36_missing_weights_is_inconclusive(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(Q.Inconclusive):
                Q.q36_models(d)


class MtpOrderDelta(unittest.TestCase):
    """Positive control: the split-line input is the mutated input under which the pass input would be wrong."""

    def test_whole_line_passes(self):
        self.assertTrue(Q.order_delta_ok(["x", "MTP-POS rid=r1 delta=0"]))

    def test_nonzero_delta_fails(self):
        self.assertFalse(Q.order_delta_ok(["MTP-POS rid=r1 delta=2"]))

    def test_line_split_across_two_writes_fails(self):
        self.assertFalse(Q.order_delta_ok(["MTP-POS rid=r1 de", "lta=0"]))

    def test_no_line_fails(self):
        self.assertFalse(Q.order_delta_ok([]))


class TornDf2Lines(unittest.TestCase):
    HIST = "DF2-ACCEPT-HIST n_rounds=3 accept_len_mean=1.500 per_pos=0.9,0.5"
    ROUTE = "DF2-ROUTE route=ar reason=igpu_no_ragged"

    def test_whole_lines_not_torn(self):
        self.assertEqual(Q.torn_df2_lines([self.HIST, self.ROUTE]), 0)
        self.assertEqual(Q.parse_df2_hist([self.HIST]), [(3, 1.5, [0.9, 0.5])])

    def test_torn_lines_skipped_and_counted(self):
        torn = ["DF2-ACCEPT-HIST n_rounds=3 accept_len_mea", "DF2-ROUTE route=a", "DF2-ACCEPT-HIST n_rounds=3 accept_len_mean=1.5 per_pos=0.9.5,"]
        self.assertEqual(Q.parse_df2_hist(torn + [self.HIST]), [(3, 1.5, [0.9, 0.5])])
        self.assertEqual(Q.torn_df2_lines(torn + [self.HIST, "unrelated"]), 3)

    def test_usage_route_mismatch(self):
        ok = {"usage": {"route": "ar", "route_reason": "igpu_no_ragged"}}
        self.assertEqual(Q.df2_usage_mismatch([ok, ok]), 0)
        self.assertEqual(Q.df2_usage_mismatch([ok, {"usage": {}}, {}]), 2)
        self.assertEqual(Q.df2_usage_mismatch([ok, {"usage": {"route": "ar"}}]), 1)
        self.assertEqual(Q.df2_usage_mismatch([ok, {"usage": {"route": "df2_batch"}}]), 1)

    def test_warning_needs_reason(self):
        self.assertTrue(Q.DF2_WARN_RE.search("[q4m_df2] warn=1 route=ar reason=igpu_no_ragged max_concurrent=2: text"))
        self.assertFalse(Q.DF2_WARN_RE.search("[q4m_df2] warn=1 route=ar max_concurrent=2"))

    def test_stale_server_log_ignored(self):
        import tempfile, time
        msg = Q.Q36_REFUSAL
        with tempfile.TemporaryDirectory(dir=os.environ.get("LAIATH_TMP_DIR") or None) as d:
            lg = os.path.join(d, "server.log")
            with open(lg, "w", encoding="utf-8") as f:
                f.write(msg)
            out = f"SERVER_LOG {lg}\n"
            self.assertTrue(Q.q36_verdict("df2-n1-refused", 1, out, "", since=time.time() - 60))
            self.assertFalse(Q.q36_verdict("df2-n1-refused", 1, out, "", since=time.time() + 60))


if __name__ == "__main__":
    unittest.main()
