# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for gpu_ceiling.py (memory-formula `### Reading the usable ceiling`, harness-test #103). No GPU needed."""
from __future__ import annotations

import sys
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

import gpu_ceiling as C  # noqa: E402

G = C.GIB
TWO = "MEM 0 loc=device free=%d size=%d\nMEM 1 loc=system free=5 size=%d\n" % (11 * G, 12 * G, 57 * G)


def test_device_mem_takes_the_named_device():
    assert C.device_mem(TWO, 0) == (("device", 11 * G, 12 * G), None)
    assert C.device_mem(TWO, 1) == (("system", 5, 57 * G), None)


def test_device_is_the_flag_else_a_single_device_selector():
    assert C.selected_device(2, "level_zero:1") == 2
    assert C.selected_device(None, "level_zero:1") == 1
    for sel in (None, "", "level_zero:gpu", "level_zero:0,1", "level_zero:0.1"):
        assert C.selected_device(None, sel) is None


def test_several_gpus_and_no_device_named_is_an_error_never_a_guess():
    mem, why = C.device_mem(TWO, None)
    assert mem is None and "2 GPUs and no device named" in why and "--device" in why
    assert C.device_mem("MEM 3 loc=device free=1 size=2\n", None) == (("device", 1, 2), None)
    assert "2 GPUs" in C.device_mem("MEM 0 loc=device free=1 size=2\nMEM-ERR 1 size 0\n", None)[1]


def test_device_mem_reports_missing_device_and_reader_errors():
    assert "device 2" in C.device_mem(TWO, 2)[1]
    assert "zesInit not exported" in C.device_mem("MEM-ERR - zesInit not exported\n", 0)[1]
    assert "no MEM line" in C.device_mem("", 0)[1]
    assert "no MEM line" in C.device_mem("", None)[1]


def test_meminfo_available():
    assert C.meminfo_available("MemTotal: 10 kB\nMemAvailable:   2048 kB\n") == 2048 * 1024
    assert C.meminfo_available("MemTotal: 10 kB\nMemFree: 5 kB\n") is None


def test_uma_ceiling_is_the_device_size_lowered_only_by_free_host_ram():
    assert C.uma_line(28 * G, 58 * G) == \
        "GPU-CEILING gb=28.00 loc=system size_gb=28.00 avail_gb=58.00 source=read:min(sysman-size,avail)"
    assert C.uma_line(59 * G, 20 * G).startswith("GPU-CEILING gb=20.00 ")


def test_discrete_ceiling_is_the_free_vram():
    assert C.vram_line(12 * G, 11 * G) == \
        "GPU-CEILING gb=11.00 loc=device size_gb=12.00 free_gb=11.00 source=read:sysman-free-vram"


def test_main_prints_one_line_and_exit_codes(capsys):
    with mock.patch.object(C, "read_mem", return_value=(("system", 1, 57 * G), None)), \
         mock.patch.object(C, "read_available", return_value=(28 * G, None)):
        assert C.main([]) == 0
    assert capsys.readouterr().out.startswith("GPU-CEILING gb=28.00 loc=system")
    with mock.patch.object(C, "read_mem", return_value=(("device", 11 * G, 12 * G), None)), \
         mock.patch.object(C, "read_available", side_effect=AssertionError("host RAM is not read for a dGPU")):
        assert C.main(["--device", "1"]) == 0
    assert capsys.readouterr().out.startswith("GPU-CEILING gb=11.00 loc=device")
    seen = []
    with mock.patch.dict("os.environ", {"ONEAPI_DEVICE_SELECTOR": "level_zero:1"}), \
         mock.patch.object(C, "read_mem", side_effect=lambda d: seen.append(d) or (("device", 11 * G, 12 * G), None)):
        assert C.main([]) == 0
    assert seen == [1]
    assert capsys.readouterr().out.startswith("GPU-CEILING gb=11.00 loc=device")
    with mock.patch.object(C, "read_mem", return_value=(None, "no Sysman memory reading for device 0: x")):
        assert C.main([]) == 1
    assert capsys.readouterr().out == "GPU-CEILING-ERR no Sysman memory reading for device 0: x\n"


def test_the_script_allocates_nothing():
    src = (SCRIPTS / "gpu_ceiling.py").read_text(encoding="utf-8")
    for word in ("malloc", "zeMemAlloc", "bytearray(", "VirtualAlloc"):
        assert word not in src


def test_available_ram_reads_on_this_host():
    v, why = C.read_available()
    assert v is not None and v > 0, why
