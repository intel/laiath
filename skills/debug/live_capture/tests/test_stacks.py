# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for stacks.py on the real raw tool output kept under tests/fixtures."""
import io
import os

import pytest

import stacks


def _text(fixture_bytes, rel):
    return stacks.decode_tool_output(fixture_bytes(rel))


def _lines(fixture_bytes, rel, first, last):
    """1-based inclusive line slice of a decoded fixture."""
    return "\n".join(_text(fixture_bytes, rel).splitlines()[first - 1:last])


CAPS = "linux/labbox-a-raw/caps.txt"


def test_failed_attach_detected(fixture_bytes):
    rows = [
        # (tool, rc, text, expected)
        ("gdb", 0, _lines(fixture_bytes, CAPS, 40, 44), (True, "attach-denied")),
        ("gdb", 0, "ptrace: Operation not permitted.\n", (True, "attach-denied")),
        ("gdb", 0, "warning: nothing useful\n", (True, "no-stack")),
        ("gdb", 0, _text(fixture_bytes, "linux/raw/bt-gpu.txt"), (False, "-")),
        ("eu-stack", 2, _lines(fixture_bytes, CAPS, 46, 48), (True, "attach-denied")),
        ("eu-stack", 0, _text(fixture_bytes, "synthetic/eustack.txt"), (False, "-")),
        ("py-spy", 1, _lines(fixture_bytes, CAPS, 6, 10), (True, "permission")),
        ("py-spy", 1, "Error: something else\n", (True, "attach-denied")),
        ("py-spy", 0, _lines(fixture_bytes, CAPS, 22, 33), (False, "-")),
        ("cdb", 0, _text(fixture_bytes, "windows/out/lowil/cross_cdb.txt"), (True, "attach-denied")),
        ("cdb", 0, _text(fixture_bytes, "windows/out/lowil/cdb_pv.txt"), (False, "-")),
        ("procdump", 1, _text(fixture_bytes, "windows/out/lowil/pd.txt"), (False, "-")),
        ("procdump", -2, _text(fixture_bytes, "windows/out/lowil/cross_pd.txt"), (True, "privilege")),
        ("procdump", 4294967294, "", (True, "privilege")),
        ("procdump", 7, "", (True, "tool-rc-7")),
    ]
    for tool, rc, text, expected in rows:
        assert stacks.attach_failed(tool, rc, text) == expected, (tool, rc, text[:60])


def test_parse_real_tool_output(fixture_bytes):
    for rel in ("bt-release", "bt-lt", "bt-split"):
        threads = stacks.parse_gdb(_text(fixture_bytes, "linux/raw/%s.txt" % rel))
        assert len(threads) == 31, rel
        assert all(t["frames"] for t in threads), rel
    lt = stacks.parse_gdb(_text(fixture_bytes, "linux/raw/bt-lt.txt"))
    assert any(" at " in f and "sse2.rs:25" in f for t in lt for f in t["frames"])
    assert lt[0]["name"] == "spin-0" and lt[0]["tid"] == "86"

    gpu = stacks.parse_gdb(_text(fixture_bytes, "linux/raw/bt-gpu.txt"))
    assert [t["tid"] for t in gpu] == ["118729", "118728"]
    assert sum("urEventWait" in f for t in gpu for f in t["frames"]) >= 1
    assert any("h2d_wait at gpuwait.cpp:16" in f for t in gpu for f in t["frames"])

    eu = stacks.parse_eustack(_text(fixture_bytes, "synthetic/eustack.txt"))
    assert [len(t["frames"]) for t in eu] == [3, 3]
    assert any("hang_worker" in f for f in eu[1]["frames"])

    spy = stacks.parse_pyspy(_text(fixture_bytes, "windows/out/lowil/pyspy.txt"))
    assert len(spy) == 5
    assert "spinner" in [t["name"] for t in spy]
    assert "spinner at pyhang.py:12" in [t for t in spy if t["name"] == "spinner"][0]["frames"]

    # py-spy 0.4.2 on Linux, a python 3.14 spinner without `threading`: no `: "name"` after the status
    bare = stacks.parse_pyspy("Process 1468460: python3 spin.py\nPython v3.14.4 (/usr/bin/python3.14)\n\n"
                              "Thread 1468460 (active+gil)\n    spin (<string>:4)\n    <module> (<string>:5)\n")
    assert bare == [{"tid": "1468460", "name": None, "frames": ["spin at <string>:4", "<module> at <string>:5"]}]

    dump = _text(fixture_bytes, "windows/out/e2/E_dump.txt")  # UTF-16 BOM, CRLF
    cdb = stacks.parse_cdb(dump)
    assert len(cdb) == 34
    assert cdb[0]["tid"] == "1dc8.3d40" and cdb[0]["name"] == "main"
    assert cdb[0]["frames"][0] == "ntdll!NtWaitForSingleObject+0x14"
    assert any(" at " in f for f in cdb[0]["frames"])

    single = stacks.parse_cdb(_text(fixture_bytes, "windows/out/lowil/cdb_pv.txt"))
    assert len(single) == 1 and single[0]["tid"] == "?" and single[0]["frames"]

    assert "系统找不到指定的文件" in _text(fixture_bytes, "windows/out/e3/nt_none.txt")  # cp936
    assert "Dump 1 complete" in _text(fixture_bytes, "windows/out/lowil/pd.txt")  # mixed 8-bit + UTF-16
    assert "ProcDump" in _text(fixture_bytes, "windows/out/e2/D_procdump.txt")  # double-wrapped UTF-16
    assert "\x00" not in _text(fixture_bytes, "windows/out/e2/D_procdump.txt")
    assert stacks.decode_tool_output(b"\xef\xbb\xbfabc") == "abc"
    assert stacks.decode_tool_output(b"\xfe\xff\x00a\x00b") == "ab"


def test_classify_threads():
    gpu = [{"state": "R", "frames": ["sched_yield", "appendUSMMemcpy", "h2d"]}]
    assert stacks.classify(gpu) == "gpu-wait"
    gpu_ur = [{"state": "S", "frames": ["x", "ur::level_zero::urEventWait(unsigned int)"]}]
    assert stacks.classify(gpu_ur) == "gpu-wait"
    blocked = [{"state": "S", "frames": ["__futex_abstimed_wait_common64", "pthread_cond_wait"]}] * 2
    assert stacks.classify(blocked) == "blocked"
    user = [{"state": "R", "frames": ["spin_worker at src/main.rs:10", "main"]}] * 2
    assert stacks.classify(user) == "spinning"
    # a single R sample is not enough, and a thread-start frame is not a `read`
    assert stacks.classify(user[:1]) == "unknown"
    assert stacks.classify([{"state": "S", "frames": ["start_thread"]}]) == "unknown"
    # Windows: no /proc state; blocked by frame, spinning by a changing top frame
    win_blocked = [{"state": "?", "frames": ["ntdll!NtWaitForSingleObject+0x14"]}]
    assert stacks.classify(win_blocked) == "blocked"
    win_spin = [{"state": "?", "frames": ["app!a+0x1"]}, {"state": "?", "frames": ["app!b+0x2"]}]
    assert stacks.classify(win_spin) == "spinning"
    assert stacks.classify([]) == "unknown"


def test_group_and_bundle_roundtrip(tmp_path):
    t = lambda tid, cls, frames: {"tid": tid, "state": "S", "class": cls, "frames": frames}
    same = ["futex_wait at a.c:1", "park+0x10", "worker"]
    threads = [t("1", "blocked", same), t("2", "blocked", [f.replace(":1", ":2") for f in same]),
               t("3", "blocked", same), t("4", "spinning", ["spin"]), t("5", "blocked", ["other"])]
    groups = stacks.group(threads)
    assert groups[0] == {"count": 3, "class": "blocked", "top": ["futex_wait", "park", "worker"],
                         "tids": ["1", "2", "3"]}
    assert [g["count"] for g in groups] == [3, 1, 1]
    assert [g["class"] for g in groups[1:]] == ["blocked", "spinning"]

    src = tmp_path / "src"
    (src / "sub" / "deep").mkdir(parents=True)
    payload = {
        "a.txt": b"hello\r\nworld\n",
        "sub/b.bin": bytes(range(256)) * 40,
        "sub/deep/empty.txt": b"",
        "sub/deep/c.dmp": b"\x00\x01\xff" * 1000,
    }
    for rel, data in payload.items():
        (src / rel).write_bytes(data)
    big = src / "big.dmp"
    with open(big, "wb") as f:
        f.truncate(20 * 1024 * 1024 + 1)  # sparse, one byte over the limit

    out = io.StringIO()
    stacks.write_bundle(src, out)
    text = out.getvalue()
    lines = text.splitlines()
    assert lines[-1] == "=== END 4 ==="
    assert "=== SKIP big.dmp %d too-large ===" % (20 * 1024 * 1024 + 1) in lines
    assert [l for l in lines if l.startswith("=== FILE")] == [
        "=== FILE a.txt 13 b64 ===", "=== FILE sub/b.bin 10240 b64 ===",
        "=== FILE sub/deep/c.dmp 3000 b64 ===", "=== FILE sub/deep/empty.txt 0 b64 ==="]
    assert max(len(l) for l in lines if not l.startswith("===")) == 76

    dest = tmp_path / "dest"
    noisy = "bash: warning: setlocale\n" + text + "logout: not a tty\n$ \n"
    written = stacks.split_bundle(noisy, dest)
    assert written == sorted(payload)
    for rel, data in payload.items():
        assert (dest / rel).read_bytes() == data
    assert not (dest / "big.dmp").exists()

    evil = ("=== FILE ../escape.txt 3 b64 ===\nYWJj\n=== FILE /abs.txt 3 b64 ===\nYWJj\n"
            "=== FILE ok.txt 3 b64 ===\nYWJj\n=== END 3 ===\n")
    assert stacks.split_bundle(evil, tmp_path / "evil") == ["ok.txt"]
    assert not (tmp_path / "escape.txt").exists()
