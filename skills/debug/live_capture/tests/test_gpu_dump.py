# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""gpu_dump: real devcd11 parse, fake sysfs collect, fdinfo spin + join, Windows delegation (V01, V14)."""
import json
import os

import gpu_dump

DEVCD = "linux/devcoredump/devcd11.txt"
FDINFO = "linux/devcoredump/out/fdinfo.during.txt"
BDF = "0000:00:02.0"
LINK = "../../../pci0000:00/" + BDF
DUMP_PID = 579247
DUMP_MTIME = 1793330231


def _make_sysfs(root, data, mtime=DUMP_MTIME):
    cd = root / "class" / "devcoredump"
    dump = cd / "devcd11"
    dump.mkdir(parents=True)
    (cd / "disabled").write_text("0\n")  # a plain file next to devcdN, as on real sysfs
    (dump / "data").write_bytes(data)
    (dump / "failing_device").write_text(LINK)  # plain file: os.symlink needs privilege on Windows
    card = root / "class" / "drm" / "card0"
    card.mkdir(parents=True)
    (card / "device").write_text(LINK)
    os.utime(dump / "data", (mtime, mtime))
    os.utime(dump, (mtime, mtime))
    return dump


def _make_fdinfo(root, pid, fds):
    d = root / str(pid) / "fdinfo"
    d.mkdir(parents=True)
    for fd, content in fds.items():
        (d / str(fd)).write_bytes(content)
    return d


def test_parse_devcoredump_real(fixture_bytes):
    parsed = gpu_dump.parse_devcoredump(fixture_bytes(DEVCD).decode("utf-8", errors="replace"))
    assert parsed["process"] == {"comm": "hang", "pid": DUMP_PID}
    for name in ("Xe Device Coredump", "GT #0", "GuC Log", "GuC CT", "Contexts", "Job", "HW Engines",
                 "VM state"):
        assert name in parsed["sections"]
    assert parsed["blobs"] == {"LOG": 0x115000, "CTB": 0x22000, "HWSP": 0x1000, "HWCTX": 0x2000}
    assert parsed["reason"].startswith("Timedout job")


def test_collect_fake_sysfs(tmp_path, fixture_bytes, monkeypatch):
    data = fixture_bytes(DEVCD)
    sysfs = tmp_path / "sys"
    dump = _make_sysfs(sysfs, data)
    before = (dump / "data").stat().st_mtime_ns
    out = tmp_path / "out"

    res = gpu_dump.collect(DUMP_MTIME - 10, [], out, None, sysfs_root=str(sysfs),
                           proc_root=str(tmp_path / "proc"), sleep=lambda s: None)
    assert res["status"] == "ok" and res["reason"] == "-"
    assert res["join"] == "pid-mismatch"  # L2-6: a dump whose pid is not in pids (none given)
    (entry,) = res["dumps"]
    assert entry["dir"] == "devcd11" and entry["bdf"] == BDF and entry["card"] == "card0"
    assert entry["process"] == {"comm": "hang", "pid": DUMP_PID}
    assert entry["blobs"]["LOG"] == 0x115000
    assert (out / entry["copy"]).read_bytes() == data
    assert json.loads((out / "gpu" / "devcd11.report.json").read_text())["bdf"] == BDF
    # nothing was written to the fake sysfs dump
    assert (dump / "data").read_bytes() == data
    assert (dump / "data").stat().st_mtime_ns == before

    # a dump older than since blocks new ones
    res = gpu_dump.collect(DUMP_MTIME + 10, [], tmp_path / "out2", None, sysfs_root=str(sysfs),
                           proc_root=str(tmp_path / "proc"), sleep=lambda s: None)
    assert res["status"] == "blocking-old-dump" and res["reason"] == "blocking-old-dump"
    assert res["dumps"][0]["old"] is True

    # unreadable data -> partial no-root, the dump is still listed without a copy
    def deny(*args, **kwargs):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(gpu_dump, "_open", deny)
    res = gpu_dump.collect(DUMP_MTIME - 10, [], tmp_path / "out3", None, sysfs_root=str(sysfs),
                           proc_root=str(tmp_path / "proc"), sleep=lambda s: None)
    assert res["status"] == "partial" and res["reason"] == "no-root"
    assert res["dumps"][0]["copy"] is None and res["dumps"][0]["bdf"] == BDF
    assert not (tmp_path / "out3" / "gpu").exists()

    # no sysfs tree at all (V14 gpu-none): status none, nothing written
    res = gpu_dump.collect(0, [], tmp_path / "out4", None, sysfs_root=str(tmp_path / "absent"),
                           proc_root=str(tmp_path / "proc"), sleep=lambda s: None)
    assert res["status"] == "none" and res["dumps"] == [] and res["join"] is None
    assert not (tmp_path / "out4").exists()


def test_fdinfo_spin_and_join(tmp_path, fixture_bytes):
    proc = tmp_path / "proc"
    _make_fdinfo(proc, 4242, {3: fixture_bytes(FDINFO), 4: b"drm-cycles-ccs:\t100\n"})
    fd4 = proc / "4242" / "fdinfo" / "4"
    calls = []

    def grow(seconds):
        calls.append(seconds)
        fd4.write_bytes(b"drm-cycles-ccs:\t1100\n")  # synthetic second read: +1000 cycles

    absent = str(tmp_path / "absent")
    res = gpu_dump.collect(0, [4242], tmp_path / "out", None, interval=0.5, sleep=grow,
                           sysfs_root=absent, proc_root=str(proc))
    assert calls == [0.5]
    r1, r2 = res["fdinfo"][4242]["cycles"]
    assert r2 - r1 == 1000 and res["fdinfo"][4242]["spin"] is True
    assert res["status"] == "gpu-spin" and res["dumps"] == []

    # equal reads: no spin
    fd4.write_bytes(b"drm-cycles-ccs:\t100\n")
    res = gpu_dump.collect(0, [4242], tmp_path / "out", None, sleep=lambda s: None,
                           sysfs_root=absent, proc_root=str(proc))
    assert res["fdinfo"][4242]["spin"] is False and res["status"] == "none"

    # join: dump pid is a target pid -> host groups attached; otherwise pid-mismatch
    sysfs = tmp_path / "sys"
    _make_sysfs(sysfs, fixture_bytes(DEVCD))
    groups = [{"top": "queueFinish", "tids": [1, 2]}]
    host = {"targets": [{"pid": 1, "groups": []}, {"pid": DUMP_PID, "groups": groups}]}
    res = gpu_dump.collect(DUMP_MTIME - 10, [DUMP_PID], tmp_path / "out5", host, sysfs_root=str(sysfs),
                           proc_root=str(proc), sleep=lambda s: None)
    assert res["join"] == {"pid": DUMP_PID, "host_groups": groups}
    res = gpu_dump.collect(DUMP_MTIME - 10, [1], tmp_path / "out6", host, sysfs_root=str(sysfs),
                           proc_root=str(proc), sleep=lambda s: None)
    assert res["join"] == "pid-mismatch"
    res = gpu_dump.collect(DUMP_MTIME - 10, [DUMP_PID], tmp_path / "out7", None, sysfs_root=str(sysfs),
                           proc_root=str(proc), sleep=lambda s: None)
    assert res["join"] == {"pid": DUMP_PID, "host_groups": []}


def test_collect_windows_delegates(tmp_path):
    seen = []

    def fake(reply):
        def run(cmd):
            seen.append(cmd)
            return reply
        return run

    out, host = tmp_path / "out", tmp_path / "host"
    res = gpu_dump.collect_windows(1793330231.9, out, host, runner=fake((0, "TDR-JSON C:/x/report.json\n")))
    cmd = seen[0]
    assert cmd[0].endswith(("python", "python.exe", "python3")) or "python" in cmd[0].lower()
    assert cmd[1].replace("\\", "/").endswith("gather_tdr_info_skill/gather_tdr_info.py")
    assert cmd[2:4] == ["auto", "--since"] and cmd[4] == "1793330231"
    assert cmd[cmd.index("--host-capture") + 1] == str(host)
    assert cmd[cmd.index("--output-dir") + 1] == str(out / "tdr") and "--no-llm" in cmd
    assert res == {"status": "ok", "reason": "-", "json": "C:/x/report.json"}

    res = gpu_dump.collect_windows(5, out, host, runner=fake((0, "no new WATCHDOG dump since 5\n")))
    assert res["status"] == "none"
    res = gpu_dump.collect_windows(5, out, host,
                                   runner=fake((0, "TDR-SINCE status=partial reason=watchdog-denied\n")))
    assert (res["status"], res["reason"]) == ("partial", "watchdog-denied")
    res = gpu_dump.collect_windows(5, out, host, runner=fake((3, "boom")))
    assert (res["status"], res["reason"]) == ("failed", "tool-rc-3")
