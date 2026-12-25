# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import xe_fault as xf  # noqa: E402

FX = os.path.join(HERE, "fixtures")


def run(mode, **kw):
    text = xf.read_journal(os.path.join(FX, "j_%s.txt" % mode))
    events = xf.parse_faults(xf.parse_entries(text))
    traces = xf.load_traces([os.path.join(FX, "t_%s.jsonl" % mode)])
    return xf.analyse(events, traces, proc_root="/nonexistent", **kw)


def attributed(results):
    return [r for r in results if r["attributed"] and r["locate"]]


class RealFixtures(unittest.TestCase):
    def test_oob_names_buffer_and_kernel(self):
        r = attributed(run("oob", pids={1547313}))
        self.assertEqual(len(r), 1)
        self.assertEqual(r[0]["event"]["va"], 0x0ea00000)
        self.assertEqual(r[0]["locate"]["where"], "near-miss")
        self.assertEqual(r[0]["locate"]["side"], "past-end")
        self.assertEqual(r[0]["locate"]["alloc"]["ptr"] & xf.MASK48, 0xffffff200000)
        self.assertEqual(r[0]["kernels"][0]["score"], 3)
        self.assertIn("fill", r[0]["kernels"][0]["kernel"])
        self.assertTrue(xf.verdict(r[0]).endswith("[write, not-present, PML4]"), xf.verdict(r[0]))

    def test_under_is_before_start(self):
        r = attributed(run("under", pids={1547360}))
        self.assertEqual(r[0]["event"]["va"], 0xfffffe600000)
        self.assertEqual(r[0]["locate"]["side"], "before-start")
        self.assertEqual(r[0]["event"]["fault_level_name"], "PDE")

    def test_wild(self):
        r = attributed(run("wild", pids={1547439}))
        self.assertEqual(r[0]["locate"]["where"], "wild")
        self.assertIn("WILD", xf.verdict(r[0]))

    def test_uaf_run_has_no_fault_of_its_own(self):
        # the uaf journal only holds older faults of other pids; none may be attributed to the uaf trace
        self.assertEqual(attributed(run("uaf", pids={1547399})), [])
        self.assertEqual(attributed(run("uaf")), [])  # even without --pid: pid differs from the trace pid

    def test_older_than_since_not_attributed(self):
        res = run("oob", since=1e12)
        self.assertTrue(all(not x["attributed"] and x["reason"] == "older-than-since" for x in res))
        md = xf.to_markdown(res)
        self.assertIn("older fault(s) before `--since` are not listed", md)
        self.assertNotIn("## Fault", md)  # a wide journal window must not bloat the report

    def _ev(self, ts, asid, pid=None):
        return {"ts": 1.8e9 + ts, "bdf": "17:00.0", "asid": asid, "pid": pid, "comm": None, "page_fault": True, "coredump": False}

    def test_pidless_blocks_follow_their_asid_not_the_clock(self):
        # real BMG shape: faults of ASID 3, the Timedout job (pid) on the last one, then 54 more ASID-3 blocks after it
        evs = [self._ev(0, 3), self._ev(1, 3, 77), self._ev(900, 3), self._ev(901, 5), self._ev(902, 5, 88)]
        res = xf.analyse(evs, [], pids={77})
        self.assertEqual([x["reason"] for x in res], ["same-incident", "-", "same-incident", "other-process", "other-process"])
        self.assertIn("2 more page-fault block(s) of the same incident", xf.to_markdown(res))

    def test_two_processes_crashing_at_once_are_separated(self):
        # a 0.1 s apart crash of another process (ASID 5) must not be merged into pid 77's incident
        evs = [self._ev(0, 3), self._ev(0.05, 5), self._ev(0.1, 3, 77), self._ev(0.12, 5, 88)]
        res = xf.analyse(evs, [], pids={77})
        self.assertEqual(xf.asid_pids(evs), {})  # ASID 3 and 5 interleave: neither binding is proven
        self.assertEqual([x["reason"] for x in res], ["other-process", "other-process", "-", "other-process"])

    def test_reset_victim_does_not_steal_the_faulting_pid(self):
        # real BMG shape: pid 124077 faults (guc 4); pid 124076's queue (guc 3) is reset with it and has no fault block
        pre = 'xe 0000:17:00.0: [drm] Tile0: GT0: '
        lines = ['1796794300.1 h kernel: ' + pre + '\n    ASID: 5\n    Faulted Address: 0x0000dead0000\n    FaultType: 0\n    AccessType: 1\n    FaultLevel: 3\n    EngineClass: 5 ccs\n    EngineInstance: 0',
                 '1796794300.2 h kernel: ' + pre + 'Engine memory CAT error [18]: class=ccs, logical_mask: 0x1, guc_id=4',
                 '1796794300.3 h kernel: ' + pre + 'Timedout job: seqno=1, lrc_seqno=1, guc_id=4, flags=0x20 in pf2 [124077]',
                 '1796794300.4 h kernel: ' + pre + 'Engine reset: engine_class=ccs, logical_mask: 0x1, guc_id=3, state=0x3',
                 '1796794300.5 h kernel: ' + pre + 'Timedout job: seqno=2, lrc_seqno=2, guc_id=3, flags=0x20 in pf2 [124076]']
        ev = xf.parse_faults(xf.parse_entries(chr(10).join(lines) + chr(10)))
        self.assertEqual([(e['pid'], e['page_fault']) for e in ev], [(124077, True), (124076, False)])
        res = xf.analyse(ev, [], pids={124076})
        self.assertEqual([x['attributed'] for x in res], [False, True])  # the victim is not given the other process' fault VA
        self.assertNotIn('va', res[1]['event'])

    def test_unbound_asid_is_not_guessed(self):
        res = xf.analyse([self._ev(0, 9)], [], pids={77})
        self.assertEqual(res[0]["reason"], "other-process")

    def test_rotated_trace_is_flagged_and_keeps_pid(self):
        import tempfile, json
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "t.jsonl")
            rows = [{"ev": "hdr", "t": 1, "pid": 42}, {"ev": "rotate", "t": 2},
                    {"ev": "alloc", "t": 3, "kind": "d", "ptr": "0x1000000", "size": 4096, "replay": 1}]
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(chr(10).join(json.dumps(x) for x in rows) + chr(10))
            tr = xf.load_traces([p])[0]
            self.assertEqual((tr.pid, tr.truncated, len(tr.allocs)), (42, True, 1))

    def test_container_trace_matched_by_comm_and_time_when_process_gone(self):
        import tempfile
        class T:
            hdr = {"pid": 1, "pidns": "pid:[4026532763]", "comm": "pf_sycl"}
            def window(self): return (100.0, 101.0)
        ev = {"pid": 1608405, "comm": "pf_sycl", "ts": 101.2}
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "self", "ns"))
            try:
                os.symlink("pid:[4026531836]", os.path.join(d, "self", "ns", "pid"))
            except (OSError, NotImplementedError):
                self.skipTest("no symlinks")
            tr, how = xf.pick_trace(ev, [T()], 5, proc_root=d)
            self.assertIsNotNone(tr)
            self.assertIn("container", how)
            self.assertIsNone(xf.pick_trace(dict(ev, comm="other"), [T()], 5, proc_root=d)[0])  # comm must match
            self.assertIsNone(xf.pick_trace(dict(ev, ts=500.0), [T()], 5, proc_root=d)[0])      # and the time
            self.assertIsNone(xf.pick_trace(ev, [T(), T()], 5, proc_root=d)[0])                 # never a guess between two

    def test_other_pid_not_attributed(self):
        res = run("oob", pids={1})
        self.assertTrue(all(x["reason"] == "other-process" for x in res))


class Units(unittest.TestCase):
    def test_48bit_mask(self):
        # journal prints 48 bits; an allocation pointer carries the sign-extended form
        self.assertEqual(0xffffffffff200000 & xf.MASK48, 0xffffff200000)

    def test_unix_and_iso_entries(self):
        t = ("1700000000.5 h kernel: xe 0000:00:02.0: [drm] Tile0: GT1: Engine reset: engine_class=ccs, logical_mask: 0x1, guc_id=3, state=0x1\n"
             "2023-11-14T22:13:20.600+08:00 h kernel: xe 0000:00:02.0: [drm] Tile0: GT1: Timedout job: seqno=1, lrc_seqno=1, guc_id=3, flags=0x0 in app [42]\n")
        ev = xf.parse_faults(xf.parse_entries(t))
        self.assertEqual(len(ev), 1)
        self.assertEqual(ev[0]["pid"], 42)
        self.assertNotIn("va", ev[0])

    def test_uaf_locate(self):
        class T:  # minimal trace: one buffer freed at t=5
            allocs = [{"ptr": 0x1000000, "size": 0x1000, "kind": "d", "t0": 1, "t1": 5}]
        r = xf.locate(T, 0x1000010, 9)
        self.assertEqual(r["where"], "use-after-free")
        self.assertEqual(xf.locate(T, 0x1000010, 3)["where"], "inside")

    def test_arg_at_fault_address_outranks_blamed_buffer(self):
        class T:  # a launch whose argument is the corrupt pointer itself, older than a launch inside the nearest buffer
            launches = [{"t": 9.0, "kernel": "bad_kernel", "groups": [1, 1, 1], "words": [0x7dd246f1bac0]},
                        {"t": 9.9, "kernel": "innocent", "groups": [1, 1, 1], "words": [0x7dd23da30000]}]
        loc = {"alloc": {"ptr": 0x7dd23da30000, "size": 0x1000}, "neighbours": []}
        rows, _ = xf.rank_kernels(T, 0x7dd246f1b000, 10.0, loc)
        self.assertEqual((rows[0]["kernel"], rows[0]["score"]), ("bad_kernel", 4))
        self.assertEqual((rows[1]["kernel"], rows[1]["score"]), ("innocent", 3))

    def test_intended_buffer_from_earlier_launch_same_slot(self):
        A, B = 0x7dd23da30000, 0x7dd23db30000
        class T:
            allocs = [{"ptr": A, "size": 0x1000, "kind": "shared", "t0": 0.0, "t1": None},
                      {"ptr": B, "size": 0x1000, "kind": "shared", "t0": 0.0, "t1": None}]
            launches = [{"t": 1.0, "kernel": "k", "groups": [1], "words": [5, A + 0x10]},
                        {"t": 2.0, "kernel": "k", "groups": [1], "words": [5, B]},
                        {"t": 3.0, "kernel": "other", "groups": [1], "words": [5, 0x7dd246f1bac0]},
                        {"t": 9.0, "kernel": "k", "groups": [1], "words": [5, 0x7dd246f1bac0]}]
        row = {"t": 9.0, "kernel": "k", "score": 4, "arg_ptr": 0x7dd246f1bac0, "arg_index": 1}
        got = xf.intended_buffers(T, row)
        self.assertEqual([(e["alloc"]["ptr"], e["offset"]) for e in got], [(B, 0), (A, 0x10)])
        self.assertEqual(xf.intended_buffers(T, dict(row, score=3)), [])

    def test_intended_buffer_ranked_by_sibling_arguments(self):
        # the corrupt launch shares its second (per-layer) pointer with the launch of layer X, not with the more frequent one
        A, B, S1, S2, ACT = 0x7dd23da30000, 0x7dd23db30000, 0x7dd23dc30000, 0x7dd23dd30000, 0x7dd23de30000
        class T:
            allocs = [{"ptr": p, "size": 0x1000, "kind": "shared", "t0": 0.0, "t1": None} for p in (A, B, S1, S2, ACT)]
            launches = [{"t": 1.0, "kernel": "k", "groups": [1], "words": [A, S1, ACT]},
                        {"t": 2.0, "kernel": "k", "groups": [1], "words": [B, S2, ACT]},
                        {"t": 3.0, "kernel": "k", "groups": [1], "words": [B, S2, ACT]},
                        {"t": 9.0, "kernel": "k", "groups": [1], "words": [0x7dd246f1bac0, S1, ACT]}]
        row = {"t": 9.0, "kernel": "k", "score": 4, "arg_ptr": 0x7dd246f1bac0, "arg_index": 0}
        self.assertEqual(xf.intended_buffers(T, row)[0]["alloc"]["ptr"], A)

    def test_summary_lists_all_intended_candidates(self):
        # a panel line must show every candidate, not only the first: the true buffer may be second
        r = attributed(run("oob", pids={1547313}))[0]
        k = r["kernels"][0]
        k["score"] = 4
        k["intended"] = [{"alloc": {"ptr": 0x7dd23da30000, "size": 0x6000, "kind": "shared"}, "n": 93, "same_layer": True},
                         {"alloc": {"ptr": 0x7dd23db30000, "size": 0x6000, "kind": "shared"}, "n": 92, "same_layer": False},
                         {"alloc": {"ptr": 0x7dd23dc30000, "size": 0x6000, "kind": "shared"}, "n": 48, "same_layer": False}]
        text = xf.summary(r)
        self.assertIn("intended buffer NOT determined", text)
        self.assertIn("do not assume the first", text)
        for ptr, n in (("0x7dd23da30000", "93x"), ("0x7dd23db30000", "92x"), ("0x7dd23dc30000", "48x")):
            self.assertIn(ptr, text)
            self.assertIn(n, text)
        self.assertIn("(93x, same layer)", text)



class HostLayer(unittest.TestCase):
    """The host kernel trace (trace_origin line + layer spans) names the layer of a launch."""

    def _host(self, tmp, lines):
        p = os.path.join(tmp, "kernel-trace.jsonl")
        with open(p, "w", encoding="utf-8") as fh:
            fh.write("\n".join(__import__("json").dumps(x) for x in lines) + "\n")
        return p

    def test_layer_resolved_and_open_span(self):
        import tempfile
        r = attributed(run("oob", pids={1547313}))
        t = r[0]["kernels"][0]["t"]
        origin = int((t - 100) * 1e9)                      # host ts 0 == 100 s before the launch
        ts = 100 * 10**9
        with tempfile.TemporaryDirectory() as d:
            closed = self._host(d, [{"ph": "M", "name": "trace_origin", "epoch_ns": origin, "pid": 1},
                                    {"ph": "B", "name": "layer", "args": "il=7 kind=fa", "id": 1, "ts": ts - 10**6, "round": 3},
                                    {"ph": "E", "name": "layer", "args": "il=7 kind=fa", "id": 1, "ts": ts + 10**6, "dur": 2 * 10**6, "round": 3}])
            h = xf.load_host_trace(closed)
            xf.annotate_layers(r, h)
            self.assertEqual((r[0]["kernels"][0]["layer"]["il"], r[0]["kernels"][0]["layer"]["kind"]), ("7", "fa"))
            self.assertIn("layer 7 (fa) round 3", xf.to_markdown(r))
            # process died inside the span: no E line, a later kernel event gives the last timestamp
            died = self._host(d, [{"ph": "M", "name": "trace_origin", "epoch_ns": origin, "pid": 1},
                                  {"ph": "B", "name": "layer", "args": "il=9 kind=gdn", "id": 2, "ts": ts - 10**6, "round": 4},
                                  {"ph": "X", "name": "laiath_x", "ts": ts + 5 * 10**6, "dur": 10**6, "round": 4}])
            xf.annotate_layers(r, xf.load_host_trace(died))
            self.assertEqual(r[0]["kernels"][0]["layer"]["il"], "9")
            # no origin line (older engine): not placed, never guessed
            old = self._host(d, [{"ph": "B", "name": "layer", "args": "il=1 kind=fa", "id": 1, "ts": 1}])
            self.assertIsNone(xf.load_host_trace(old))


class TestConfidence(unittest.TestCase):
    def cand(self, n, sim=0.0):
        return {"alloc": {"ptr": 0x1000, "size": 16, "kind": "device"}, "n": n, "sim": sim, "same_layer": False}

    def test_labels(self):
        c = xf.intended_confidence
        self.assertEqual(c([])[0], "none")
        self.assertEqual(c([self.cand(3)])[0], "decided")
        self.assertEqual(c([self.cand(93), self.cand(92)])[0], "undetermined")  # two alternating scratch buffers
        self.assertEqual(c([self.cand(10, 2.0), self.cand(10, 0.5)])[0], "decided")  # shared sibling arguments
        self.assertEqual(c([self.cand(200), self.cand(40)])[0], "undetermined")  # BMG skew: 5:1 counts, truth was the minority buffer

    def test_summary_decided_names_reason(self):
        r = attributed(run("oob", pids={1547313}))[0]
        k = r["kernels"][0]
        k["score"] = 4
        k["intended"] = [dict(self.cand(5), alloc={"ptr": 0x7dd23da30000, "size": 0x6000, "kind": "shared"})]
        text = xf.summary(r)
        self.assertIn("intended buffer (the only buffer", text)
        self.assertNotIn("NOT determined", text)


class TestWatch(unittest.TestCase):
    def test_fingerprint_ignores_addresses_and_args(self):
        import watch_proc as w
        nl = chr(10)
        a = nl.join(["Thread 1 (x)", "#0  0x00007f01 in sched_yield () from /lib/a.so", "#1  0x00007f02 in ?? () from /lib/b.so"])
        b = nl.join(["Thread 1 (x)", "#0  0x00007f99 in sched_yield (a=1) from /lib/a.so", "#1  0x00007faa in ?? () from /lib/b.so"])
        self.assertEqual(w.fingerprint(a), w.fingerprint(b))
        self.assertNotEqual(w.fingerprint(a), w.fingerprint(a.replace("sched_yield", "futex_wait")))

    def test_timedout_job_names_pid(self):
        import watch_proc
        j = "1.5 kernel: xe 0000:8c:00.0: [drm] Tile0: GT0: Timedout job: seqno=1, guc_id=2 in laiath-api [296723]"
        self.assertEqual(len(watch_proc.timedout_in(j, 296723)), 1)
        self.assertEqual(watch_proc.timedout_in(j, 29672), [])

    def test_exited_process_is_reported(self):
        import watch_proc as w
        self.assertEqual(w.probe(2 ** 22 + 12345, gap=0.01)["verdict"], "EXITED")


class TestRouting(unittest.TestCase):
    """The skill must stay reachable: each entry point names its SKILL.md."""

    def test_entry_points_name_the_skill(self):
        root = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
        for rel in (".claude/agents/debug.md", "skills/debug/debug_decision_tree/SKILL.md",
                    "skills/debug/debug_decision_tree/branches/branch-j-tdr-gpu-crash.md",
                    ".claude/hooks/inject-subagent-context.py", ".harness/INDEX.md"):
            with open(os.path.join(root, rel), encoding="utf-8") as f:
                text = f.read()
            self.assertTrue("xe_gpu_fault" in text or "xe-gpu-fault" in text, rel)


if __name__ == "__main__":
    unittest.main()
