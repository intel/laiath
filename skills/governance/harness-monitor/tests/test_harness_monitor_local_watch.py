# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""WP4b: local monitor starts the machine-level liveness watcher (injected popen, no server bind)."""
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'scripts'))
import local_monitor as lm  # noqa: E402


def test_local_monitor_starts_watcher(tmp_path):
    (tmp_path / '.laiath').mkdir()
    calls = []
    kws = []

    def popen(argv, **kw):
        calls.append(argv)
        kws.append(kw)
        return object()

    lm.start_machine_watch(tmp_path, os.getpid(), popen=popen)
    assert len(calls) == 1
    argv = calls[0]
    assert argv[0] == sys.executable
    assert argv[1] == str(tmp_path / '.laiath' / 'scripts' / 'validation_status.py')
    assert 'machine-watch' in argv
    i = argv.index('--until-pid')
    assert argv[i + 1] == str(os.getpid())
    # no window and no console hand-off error on Windows: the watcher gets its own hidden console
    assert kws[0].get('stdin') == subprocess.DEVNULL
    if os.name == 'nt':
        assert kws[0].get('creationflags', 0) & 0x08000000
    else:
        assert 'creationflags' not in kws[0]

    def boom(argv, **kw):
        raise OSError('no exec')

    assert lm.start_machine_watch(tmp_path, os.getpid(), popen=boom) is None


def _console_hosts():
    """{pid: name} of OpenConsole.exe / WindowsTerminal.exe (toolhelp snapshot, Windows only)."""
    import ctypes
    import ctypes.wintypes as w

    class PE(ctypes.Structure):
        _fields_ = [('dwSize', w.DWORD), ('cntUsage', w.DWORD), ('th32ProcessID', w.DWORD),
                    ('th32DefaultHeapID', ctypes.c_void_p), ('th32ModuleID', w.DWORD), ('cntThreads', w.DWORD),
                    ('th32ParentProcessID', w.DWORD), ('pcPriClassBase', ctypes.c_long), ('dwFlags', w.DWORD),
                    ('szExeFile', ctypes.c_wchar * 260)]
    k = ctypes.windll.kernel32
    k.CreateToolhelp32Snapshot.restype = w.HANDLE
    h = k.CreateToolhelp32Snapshot(2, 0)
    e = PE()
    e.dwSize = ctypes.sizeof(PE)
    out = {}
    ok = k.Process32FirstW(h, ctypes.byref(e))
    while ok:
        if e.szExeFile.lower() in ('openconsole.exe', 'windowsterminal.exe'):
            out[e.th32ProcessID] = e.szExeFile
        ok = k.Process32NextW(h, ctypes.byref(e))
    k.CloseHandle(h)
    return out


def test_watcher_from_consoleless_parent_opens_no_terminal(tmp_path):
    """Real launch: a console-less parent (as a DETACHED monitor was) starts the watcher; the watcher exits at once
    (no script under tmp_path, like `another writer is live`). A watcher that allocated a visible console is handed to
    the default terminal: a new OpenConsole.exe / WindowsTerminal.exe appears (the 0x800700e8 error window)."""
    import threading
    import time

    import pytest
    if os.name != 'nt':
        pytest.skip('Windows default-terminal delegation only')
    code = (f'import os, sys; sys.path.insert(0, {str(HERE.parent / "scripts")!r}); import local_monitor as lm; '
            f'p = lm.start_machine_watch({str(tmp_path)!r}, os.getpid()); p.wait(timeout=30)')
    before = set(_console_hosts())
    new, stop = {}, threading.Event()

    def poll():  # the handoff OpenConsole lives well under a second: poll while the child runs
        while not stop.is_set():
            new.update({p: n for p, n in _console_hosts().items() if p not in before})
            time.sleep(0.02)

    th = threading.Thread(target=poll, daemon=True)
    th.start()
    try:
        parent = subprocess.Popen([sys.executable, '-c', code], creationflags=0x00000008,  # DETACHED_PROCESS
                                  stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        assert parent.wait(timeout=60) == 0
        time.sleep(1.0)
    finally:
        stop.set()
        th.join(5)
    assert not new, f'watcher opened a terminal: {new}'
