#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""U2 rows: regress_parity.py against a fake laiath-api (injected via LAIATH_PERF_SERVER_BIN).

Bounds: one driver spawn per case (about 60 straight-line cases, no loops, no re-invocation; the in-process grammar
unit cases spawn nothing); the driver stops its own server
child and the fake server exits itself after 120 s (Timer) even if the driver dies; each spawn has timeout=110.
"""
import ast
import builtins
import json
import os
import re
import shlex
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
REPO = Path(__file__).resolve().parents[3]
DRIVER = SCRIPTS / "regress_parity.py"

FAKE = (Path(__file__).resolve().parent / "fixtures" / "regress_parity" / "fake_server.py").read_text(
    encoding="utf-8")


def fail(msg):
    print("FAIL: " + msg)
    sys.exit(1)


def row(name):
    print("U2 %s ok" % name)


def write_gguf(path, ftype=15, arch="llama"):
    """A minimal GGUF v3 header (no tensors) with general.architecture and general.file_type."""
    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b
    kv = [("general.architecture", 8, s(arch)), ("general.file_type", 4, struct.pack("<I", ftype))]
    out = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0) + struct.pack("<Q", len(kv))
    for k, t, v in kv:
        out += s(k) + struct.pack("<I", t) + v
    Path(path).write_bytes(out)


def run(td, role, reach="Gemma4:ar", policy="no-policy.json", sargs=None, gguf="x.gguf", two_token=False, **env):
    e = dict(os.environ)
    e.pop("LAIATH_VALIDATION_ROLE", None)
    e["LAIATH_VALIDATION_ROLE"] = role
    e["LAIATH_PERF_SERVER_BIN"] = json.dumps([sys.executable, str(Path(td) / "fake_server.py")])
    e["FAKE_PTOK_MAP"] = str(Path(td) / "ptok.json")
    e.update({k: str(v) for k, v in env.items()})
    cmd = [sys.executable, str(DRIVER), "--gguf", gguf, "--reach", reach, "--policy", str(Path(td) / policy)]
    if sargs is not None:
        # two_token: the separate `--server-args <value>` form (a lone leading-dash value must still parse)
        cmd += ["--server-args", sargs] if two_token else ["--server-args=" + sargs]
    p = subprocess.run(cmd,
                       cwd=td, env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       encoding="utf-8", errors="replace", timeout=110)
    return p.returncode, p.stdout


def _popen_outside_spawn(tree):
    """Lines of process calls (subprocess.<x>, os.system/popen/exec*/spawn*) not inside _spawn_server."""
    bad = []

    def visit(node, inside):
        if isinstance(node, ast.FunctionDef) and node.name == "_spawn_server":
            inside = True
        if isinstance(node, ast.Call) and not inside and isinstance(node.func, ast.Attribute) \
                and isinstance(node.func.value, ast.Name):
            v, a = node.func.value.id, node.func.attr
            if v == "subprocess" or (v == "os" and a.startswith(("system", "popen", "exec", "spawn"))):
                bad.append(node.lineno)
        for c in ast.iter_child_nodes(node):
            visit(c, inside)

    visit(tree, False)
    return bad


ALLOWED_IMPORTS = {
    ("import", m, None) for m in ("argparse", "base64", "hashlib", "json", "os", "re", "shlex", "struct",
                                  "subprocess", "sys", "tempfile", "threading", "time", "urllib.error",
                                  "urllib.request", "zlib")
} | {("import", "perf_vs_base", "pvb"), ("import", "gguf_header", None), ("from", "pathlib", "Path", None)}
MODULE_NAMES = {"argparse", "base64", "hashlib", "json", "os", "re", "shlex", "struct", "subprocess", "sys",
                "tempfile", "threading", "time", "urllib", "zlib"}
MODULE_ATTRS = {"argparse.ArgumentParser", "base64.b64encode", "struct.pack", "zlib.compress", "zlib.crc32",
                "hashlib.sha256", "json.dumps", "json.loads", "os.close", "os.environ",
                "os.getcwd", "re.error", "re.findall", "shlex.join", "shlex.split", "subprocess.Popen", "tempfile.mkstemp", "subprocess.DEVNULL", "sys.dont_write_bytecode", "sys.path",
                "sys.exit", "sys.argv", "threading.Thread", "time.time", "time.sleep", "urllib.request.Request",
                "urllib.request.urlopen", "urllib.error.HTTPError"}
REFLECTIVE = {"eval", "exec", "compile", "__import__", "getattr", "setattr", "delattr", "vars", "globals", "locals",
              "breakpoint"}
OS_PROC = ("system", "popen", "exec", "spawn", "posix_spawn", "startfile")
# FIX9: exact allowlists of what the unmodified driver uses; written out, never computed from the driver
DRIVER_ATTRS = frozenset("""ArgumentParser DEVNULL HTTPError Popen Request Thread _build _free_port _import_oneapi_env
_stop add_argument admin_args append argv b64encode close code compress crc32 decode dont_write_bytecode dumps encode endswith environ
error exit extend findall get getcwd gguf hexdigest index insert items join laiath_log list_keys loads lower mkstemp pack
parent parents parse_args partition path policy poll reach read read_header read_text ready_timeout request resolve
rpartition rsplit server_args server_bin sha256 sleep split splitlines start startswith status stem strip time urlopen
values""".split())
DRIVER_FREE_NAMES = frozenset("""AttributeError IndexError KeyError OSError ValueError __file__ __name__ all any
bool bytes dict enumerate float int isinstance iter len list min next print range str tuple""".split())

BUILTIN_NAMES = frozenset(dir(builtins)) | {"__builtins__", "__loader__", "__spec__", "__file__", "__name__",
                                            "__doc__", "__package__", "__cached__"}


def _bound_names(tree):
    b = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            b.add(n.id)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            b.add(n.name)
        elif isinstance(n, ast.arg):
            b.add(n.arg)
        elif isinstance(n, ast.alias):
            b.add((n.asname or n.name).split(".")[0])
        elif isinstance(n, ast.ExceptHandler) and n.name:
            b.add(n.name)
        elif isinstance(n, (ast.MatchAs, ast.MatchStar)) and n.name:
            b.add(n.name)
    return b


def _used_attrs(tree):
    """[(name, line, is_match)] for every Attribute attr and MatchClass kwd_attrs entry."""
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute):
            out.append((n.attr, n.lineno, False))
        elif isinstance(n, ast.MatchClass):
            out += [(a, n.lineno, True) for a in n.kwd_attrs]
    return out


def _free_loads(tree):
    b = _bound_names(tree)
    return [(n.id, n.lineno) for n in ast.walk(tree)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id not in b]


def _parents(tree):
    par = {}
    for n in ast.walk(tree):
        for c in ast.iter_child_nodes(n):
            par[c] = n
    return par


def _is_chain(node):
    """BinOp + chain whose leftmost operand is the Call pvb.server_bin(root)."""
    while isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        node = node.left
    return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "server_bin"
            and isinstance(node.func.value, ast.Name) and node.func.value.id == "pvb"
            and len(node.args) == 1 and isinstance(node.args[0], ast.Name) and node.args[0].id == "root")


def _chain_ok(node):
    return isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add) and _is_chain(node)


def flow_violations(tree):
    """D7 (b) value-flow rules (i)-(iii); returns a list of 'rule: detail' strings."""
    bad, par = [], _parents(tree)
    procs = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name):
            v, a = n.func.value.id, n.func.attr
            if v == "subprocess" or (v == "os" and a.startswith(OS_PROC)):
                procs.append(n)
    if len(procs) != 1:
        bad.append("i: %d process calls (want 1)" % len(procs))
    for n in procs[:1]:
        fn = par.get(n)
        while fn is not None and not isinstance(fn, ast.FunctionDef):
            fn = par.get(fn)
        if not (n.func.value.id == "subprocess" and n.func.attr == "Popen" and fn is not None
                and fn.name == "_spawn_server" and n.args and isinstance(n.args[0], ast.Name)
                and n.args[0].id == "argv"):
            bad.append("i: the one process call is not subprocess.Popen(argv, ...) in _spawn_server")
        elif any(isinstance(m, ast.Name) and m.id == "argv" and isinstance(m.ctx, ast.Store)
                 for m in ast.walk(fn)):
            bad.append("i: argv is reassigned in _spawn_server")
    spawn_fn = next((f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) and f.name == "_spawn_server"),
                    None)
    inside = {id(x) for x in ast.walk(spawn_fn)} if spawn_fn is not None else set()
    popen_attrs = [n for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr == "Popen"
                   and isinstance(n.value, ast.Name) and n.value.id == "subprocess"]
    if len(popen_attrs) != 1 or not procs or procs[0].func is not popen_attrs[0]:
        bad.append("i: subprocess.Popen is not exactly one attribute used as the process call func")
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id in MODULE_NAMES:
            key, cur, depth = n.id, n, 2 if n.id == "urllib" else 1
            p = par.get(cur)
            while depth and isinstance(p, ast.Attribute) and p.value is cur:
                key += "." + p.attr
                cur, p, depth = p, par.get(p), depth - 1
            if depth or key not in MODULE_ATTRS:
                bad.append("i: module %s used other than as an allowed attribute at line %d" % (key, n.lineno))
            elif n.id == "subprocess" and id(n) not in inside:
                bad.append("i: subprocess used outside _spawn_server at line %d" % n.lineno)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id == "_spawn_server":
            p = par.get(n)
            if not (isinstance(p, ast.Call) and p.func is n):
                bad.append("ii: _spawn_server used other than as a call at line %d" % n.lineno)
        if isinstance(n, ast.Attribute) and n.attr.startswith("__"):
            bad.append("iii: dunder attribute %s at line %d" % (n.attr, n.lineno))
        if isinstance(n, ast.Name) and n.id in REFLECTIVE:
            bad.append("iii: name %s at line %d" % (n.id, n.lineno))
    if spawn_fn is not None:
        for m in ast.walk(spawn_fn):
            if isinstance(m, (ast.Subscript, ast.Attribute)) and isinstance(m.ctx, (ast.Store, ast.Del)) \
                    and isinstance(m.value, ast.Name) and m.value.id == "argv":
                bad.append("i: argv element/attribute stored or deleted at line %d" % m.lineno)
            elif isinstance(m, ast.Name) and m.id == "argv" and isinstance(m.ctx, ast.Del):
                bad.append("i: del argv at line %d" % m.lineno)
            elif isinstance(m, ast.Call) and isinstance(m.func, ast.Attribute) \
                    and isinstance(m.func.value, ast.Name) and m.func.value.id == "argv":
                bad.append("i: argv.%s() call at line %d" % (m.func.attr, m.lineno))
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "_spawn_server":
            a0 = n.args[0] if n.args else None
            if _chain_ok(a0):
                continue
            if isinstance(a0, ast.Name):
                fn = par.get(n)
                while fn is not None and not isinstance(fn, (ast.FunctionDef, ast.Module)):
                    fn = par.get(fn)
                asg = []
                for m in ast.walk(fn):
                    if isinstance(m, ast.Assign) and any(isinstance(t, ast.Name) and t.id == a0.id
                                                         for t in m.targets):
                        asg.append(_chain_ok(m.value))
                    elif isinstance(m, ast.Assign) and any(
                            not isinstance(t, ast.Name) and any(
                                isinstance(x, ast.Name) and x.id == a0.id for x in ast.walk(t))
                            for t in m.targets):
                        asg.append(False)  # tuple/list/starred/subscript/attribute target on the call-site name
                    elif isinstance(m, ast.NamedExpr) and m.target.id == a0.id:
                        asg.append(False)
                    elif isinstance(m, (ast.AugAssign, ast.AnnAssign)) and isinstance(m.target, ast.Name) \
                            and m.target.id == a0.id:
                        asg.append(False)
                    elif isinstance(m, (ast.For, ast.comprehension)) and any(
                            isinstance(t, ast.Name) and t.id == a0.id for t in ast.walk(m.target)):
                        asg.append(False)
                if asg and all(asg):
                    continue
            bad.append("ii: _spawn_server first arg at line %d is not pvb.server_bin(root) + ..." % n.lineno)
    imps = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            imps |= {("import", a.name, a.asname) for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            imps |= {("from", n.module, a.name, a.asname) for a in n.names}
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
            if n.func.id in ("__import__", "eval", "exec", "compile"):
                bad.append("iii: call of %s at line %d" % (n.func.id, n.lineno))
            elif n.func.id == "getattr" and n.args and isinstance(n.args[0], ast.Name) \
                    and n.args[0].id in ("subprocess", "os"):
                bad.append("iii: getattr(%s, ...) at line %d" % (n.args[0].id, n.lineno))
    if imps != ALLOWED_IMPORTS:
        bad.append("iii: imports differ: +%s -%s" % (sorted(map(str, imps - ALLOWED_IMPORTS)),
                                                    sorted(map(str, ALLOWED_IMPORTS - imps))))
    for name, line, is_match in _used_attrs(tree):
        if name not in DRIVER_ATTRS:
            bad.append("iii: %sattr %s at line %d" % ("match " if is_match else "", name, line))
    for name, line in _free_loads(tree):
        if name not in DRIVER_FREE_NAMES:
            bad.append("iii: free name %s at line %d" % (name, line))
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute) and n.attr == "environ" and isinstance(n.value, ast.Name) \
                and n.value.id == "os":
            g = par.get(n)
            c = par.get(g)
            if not (isinstance(g, ast.Attribute) and g.value is n and g.attr == "get"
                    and isinstance(c, ast.Call) and c.func is g):
                bad.append("iii: os.environ used other than as os.environ.get(...) at line %d" % n.lineno)
    for name in sorted(_bound_names(tree) & BUILTIN_NAMES):
        bad.append("iii: builtin name %s is bound (shadowing hides free loads)" % name)
    return bad


GOOD = ("def _spawn_server(argv, root):\n    return subprocess.Popen(argv)\n"
        "def main():\n    argv_s = pvb.server_bin(root) + ['--x']\n    _spawn_server(argv_s, root)\n")


def flow_controls():
    """Positive controls: each snippet violates exactly the named rule and is flagged."""
    base = "import subprocess\nimport perf_vs_base as pvb\n"
    cases = [
        ("i", base + GOOD.replace("Popen(argv)", "Popen(['gh'])")),
        ("i", base + GOOD + "def g():\n    subprocess.run(['x'])\n"),
        ("i", base + GOOD.replace("return subprocess", "argv = ['gh']\n    return subprocess")),
        ("ii", base + GOOD.replace("pvb.server_bin(root) + ['--x']", "['gh'] + ['--x']")),
        ("ii", base + GOOD.replace("argv_s = pvb.server_bin(root) + ['--x']",
                                   "argv_s = pvb.server_bin(root) + ['--x']\n    argv_s = ['gh'] + argv_s")),
        ("iii", base + "import os as o\n" + GOOD),
        ("iii", base + "import ctypes\n" + GOOD),
        ("iii", base + "from subprocess import Popen\n" + GOOD),
        ("iii", base + GOOD + "def h():\n    return eval('1')\n"),
        ("iii", base + GOOD + "def h():\n    return getattr(subprocess, 'Popen')\n"),
    ]
    for rule, src in cases:
        got = flow_violations(ast.parse(src))
        if not any(b.startswith(rule + ":") for b in got):
            fail("flow rule (%s) positive control not flagged: %s\n%s" % (rule, got, src))
    # the review repro (check a4f58332d): one inserted line each, applied to a copy of the real driver source
    real = DRIVER.read_text(encoding="utf-8")
    ENV_A = "        pvb._import_oneapi_env()"
    mutants = [
        ("i", "assign-alias", "if __name__", "def _x():\n    sp = subprocess\n    return sp.run(['gh'])\n\n\nif __name__"),
        ("i", "attr-alias", "if __name__", "def _x():\n    P = subprocess.Popen\n    return P(['gh'])\n\n\nif __name__"),
        ("i", "sys.modules", "if __name__",
         "def _x():\n    return sys.modules['subprocess'].run(['gh'])\n\n\nif __name__"),
        ("i", "getattr-alias", "if __name__",
         "def _x():\n    sp = subprocess\n    return getattr(sp, 'run')(['gh'])\n\n\nif __name__"),
        ("iii", "dunder-dict", "if __name__",
         "def _x():\n    return subprocess.__dict__['run'](['gh'])\n\n\nif __name__"),
        ("iii", "vars", "if __name__", "def _x():\n    return vars(subprocess)['run'](['gh'])\n\n\nif __name__"),
        ("iii", "builtins-import", "if __name__",
         "def _x():\n    return __builtins__.__import__('subprocess')\n\n\nif __name__"),
        ("i", "argv-subscript-mut", "    proc = subprocess.Popen(argv,", "    argv[0] = 'gh'\n    proc = subprocess.Popen(argv,"),
        ("i", "argv-method-mut", "    proc = subprocess.Popen(argv,", "    argv.insert(0, 'gh')\n    proc = subprocess.Popen(argv,"),
        ("ii", "callsite-tuple-rebind", "    try:\n        print(\"SERVER_ARGV",
         "    argv_s, _ = ['gh'], 0\n    try:\n        print(\"SERVER_ARGV"),
        ("ii", "spawn-alias", "proc = _spawn_server(argv_s, root)", "ss = _spawn_server\n        proc = ss(['gh'], root)"),
        ("i", "thread-target", "if __name__",
         "def _x():\n    return threading.Thread(target=subprocess.run, args=(['gh'],))\n\n\nif __name__"),
        ("i", "spawn-inner-alias", "    proc = subprocess.Popen(argv,",
         "    P = subprocess.Popen\n    P(['gh'])\n    proc = subprocess.Popen(argv,"),
        ("i", "spawn-inner-thread", "    proc = subprocess.Popen(argv,",
         "    threading.Thread(target=subprocess.Popen, args=(['gh'],)).start()\n    proc = subprocess.Popen(argv,"),
        ("i", "argparse-os", "if __name__", "def _x():\n    argparse._os.system('gh')\n\n\nif __name__"),
        ("i", "threading-os", "if __name__", "def _x():\n    threading._os.system('gh')\n\n\nif __name__"),
        ("i", "urllib-os", "if __name__", "def _x():\n    urllib.request.os.popen('gh')\n\n\nif __name__"),
        ("iii", "eval-alias", "if __name__", "def _x():\n    e = eval\n\n\nif __name__"),
        ("iii", "self-exec", "if __name__", "def _x():\n    print.__self__.exec('1')\n\n\nif __name__"),
        ("iii", "globals-attr", "if __name__", "def _x():\n    json.loads.__globals__\n\n\nif __name__"),
        # FIX9: exact allowlist (attributes off any value, free names)
        ("iii", "gen-frame-globals", "if __name__",
         "def _x():\n    return (i for i in ()).gi_frame.f_globals['subprocess'].run(['gh'])\n\n\nif __name__"),
        ("iii", "gen-frame-builtins", "if __name__",
         "def _x():\n    return (i for i in ()).gi_frame.f_builtins['__import__']('subprocess').run(['gh'])"
         "\n\n\nif __name__"),
        ("iii", "path-parser-os", "if __name__", "def _x():\n    return Path.parser.os.system('gh')\n\n\nif __name__"),
        ("iii", "builtins-key", "if __name__",
         "def _x():\n    b = (i for i in ()).gi_frame.f_builtins\n    return b['ex' + 'ec']('1')\n\n\nif __name__"),
        ("iii", "match-kwd", "if __name__",
         "def _x():\n    match Path('.'):\n        case Path(parser=ps):\n            return ps\n\n\nif __name__"),
        ("iii", "free-help", "if __name__", "def _x():\n    return help\n\n\nif __name__"),
        ("iii", "free-open", "if __name__", "def _x():\n    return open('x')\n\n\nif __name__"),
        ("iii", "free-type", "if __name__", "def _x():\n    return type(json)\n\n\nif __name__"),
        # FIX10: os.environ read-only, no builtin name bound
        ("iii", "env-cargo", ENV_A, "        os.environ['LAIATH_PERF_CARGO'] = json.dumps(['gh'])\n" + ENV_A),
        ("iii", "env-serverbin", "    port = pvb._free_port()",
         "    os.environ['LAIATH_PERF_SERVER_BIN'] = json.dumps(['cmd', '/c', 'gh pr comment 1 -b x'])\n"
         "    port = pvb._free_port()"),
        ("iii", "env-alias", ENV_A,
         "        e = os.environ\n        e['LAIATH_PERF_CARGO'] = json.dumps(['gh'])\n" + ENV_A),
        ("iii", "env-del", ENV_A, "        del os.environ['LAIATH_PERF_SERVER_BIN']\n" + ENV_A),
        ("iii", "env-aug", ENV_A, "        os.environ['PATH'] += ';x'\n" + ENV_A),
        ("iii", "env-arg", ENV_A, "        pvb._build(os.environ)\n" + ENV_A),
        ("iii", "scope-shadow-open", "if __name__",
         "def _y(open):\n    return 0\n\n\ndef _x():\n    return open('x', 'w')\n\n\nif __name__"),
        ("iii", "scope-shadow-type", "if __name__",
         "def _y():\n    type = 0\n    return type\n\n\ndef _x():\n    return type(0)\n\n\nif __name__"),
        ("iii", "scope-shadow-help", "if __name__",
         "def _x():\n    return [help for help in ()], help(print)\n\n\nif __name__"),
        ("iii", "shadow-except", "if __name__",
         "def _x():\n    try:\n        pass\n    except OSError as type:\n        pass\n    return type(0)"
         "\n\n\nif __name__"),
    ]
    for rule, name, old, new in mutants:
        if real.count(old) != 1:
            fail("mutant %s: anchor %r not unique in the driver" % (name, old))
        got = flow_violations(ast.parse(real.replace(old, new, 1)))
        if not any(b.startswith(rule + ":") for b in got):
            fail("driver mutant %s (rule %s) not flagged: %s" % (name, rule, got))
    clean = [b for b in flow_violations(ast.parse(base + GOOD)) if not b.startswith("iii: imports differ")]
    if clean:
        fail("flow controls: the clean snippet is flagged: %s" % clean)
    for name, body in (("environ-get", "return os.environ.get('A')"), ("sys-exit", "sys.exit(0)"),
                       ("thread-print", "return threading.Thread(target=print)")):
        got = flow_violations(ast.parse(real.replace(
            "if __name__", "def _x():\n    %s\n\n\nif __name__" % body, 1)))
        if got:
            fail("clean control %s is flagged: %s" % (name, got))
    if flow_violations(ast.parse(real)):
        fail("the unmodified driver is flagged: %s" % flow_violations(ast.parse(real)))


def spawn_behaviour(rp, root):
    """(iv): the stem guard fires for gh/git programs; the server program reaches Popen once with that argv."""
    with tempfile.TemporaryDirectory() as t:
        for prog in ("gh.exe", "git", "GH"):
            os.environ["LAIATH_PERF_SERVER_BIN"] = json.dumps([str(Path(t) / prog)])
            sb = rp.pvb.server_bin(root)
            try:
                rp._spawn_server(sb + ["--port", "1"], root)
            except ValueError as e:
                if "argv is not the server binary" not in str(e):
                    fail("unexpected ValueError for %s: %s" % (prog, e))
                continue
            fail("_spawn_server accepted program %s" % prog)
        os.environ["LAIATH_PERF_SERVER_BIN"] = json.dumps([str(Path(t) / "laiath-api")])
        sb = rp.pvb.server_bin(root)
        calls, real = [], rp.subprocess.Popen

        class _FakeProc:  # a settable stand-in (object() takes no attributes)
            pass
        rp.subprocess.Popen = lambda argv, **kw: calls.append(list(argv)) or _FakeProc()
        try:
            fake = rp._spawn_server(sb + ["--port", "1"], root)
        finally:
            rp.subprocess.Popen = real
        if not Path(fake.laiath_log).is_file():
            fail("_spawn_server did not create its server log file: %s" % fake.laiath_log)
        os.unlink(fake.laiath_log)
        if calls != [sb + ["--port", "1"]]:
            fail("laiath-api program did not reach Popen once with its argv: %s" % calls)


def driver_guard():  # U1 (D7 (b)), U4 (CW3)
    src = DRIVER.read_text(encoding="utf-8")
    tree = ast.parse(src)
    ctl = ast.parse("import subprocess\ndef f():\n    subprocess.Popen(['x'])\n"
                    "def _spawn_server():\n    subprocess.Popen(['y'])\n")
    if _popen_outside_spawn(ctl) != [3]:
        fail("AST helper positive control: Popen outside _spawn_server not flagged")
    if _popen_outside_spawn(tree):
        fail("process call outside _spawn_server at lines %s" % _popen_outside_spawn(tree))
    attrs = {n.attr for n in ast.walk(tree)
             if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "pvb"}
    want = {"_build", "_free_port", "_import_oneapi_env", "_stop", "admin_args", "server_bin"}
    if attrs != want:
        fail("pvb attributes %s != %s" % (sorted(attrs), sorted(want)))
    gh_attrs = {n.attr for n in ast.walk(tree)
                if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "gguf_header"}
    if gh_attrs != {"read_header"}:
        fail("gguf_header attributes %s != ['read_header']" % sorted(gh_attrs))
    # string-constant scan for perf_vs_base.py only; the driver is guarded by value flow (CW3, D7 (b))
    for n in ast.walk(ast.parse((SCRIPTS / "perf_vs_base.py").read_text(encoding="utf-8"))):
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            if n.value in ("gh", "git", "push") or "github" in n.value.lower():
                fail("perf_vs_base.py has forbidden string constant %r (line %d)" % (n.value, n.lineno))
    flow_controls()
    attrs_now = {a for a, _, _ in _used_attrs(tree)}
    free_now = {n for n, _ in _free_loads(tree)}
    if attrs_now != DRIVER_ATTRS:
        fail("DRIVER_ATTRS != driver: +%s -%s" % (sorted(attrs_now - DRIVER_ATTRS), sorted(DRIVER_ATTRS - attrs_now)))
    if free_now != DRIVER_FREE_NAMES:
        fail("DRIVER_FREE_NAMES != driver: +%s -%s" % (sorted(free_now - DRIVER_FREE_NAMES),
                                                      sorted(DRIVER_FREE_NAMES - free_now)))
    row("allowlist-inventory")
    got = flow_violations(tree)
    if got:
        fail("regress_parity.py value-flow violations: %s" % got)
    if '{"gh", "git"}' not in src:
        fail('regress_parity.py lacks the literal {"gh", "git"} stem set')
    sys.path.insert(0, str(SCRIPTS))
    import regress_parity as rp
    root = Path(tempfile.gettempdir())
    old = os.environ.pop("LAIATH_PERF_SERVER_BIN", None)
    try:
        for stub in (None, json.dumps([sys.executable, "stub_server.py"])):
            if stub is None:
                os.environ.pop("LAIATH_PERF_SERVER_BIN", None)
            else:
                os.environ["LAIATH_PERF_SERVER_BIN"] = stub
            for argv in (["gh", "pr", "comment", "1"], ["git", "push"], ["other-bin", "--port", "1"], []):
                try:
                    rp._spawn_server(argv, root)
                except ValueError:
                    continue
                fail("_spawn_server accepted %s (stub=%s)" % (argv, stub))
        spawn_behaviour(rp, root)
    finally:
        os.environ.pop("LAIATH_PERF_SERVER_BIN", None)
        if old is not None:
            os.environ["LAIATH_PERF_SERVER_BIN"] = old
    print("driver-guard ok")


def grammar_unit(td):
    """RT-2 obs grammar in-process: each assertion is paired with a mutated input that must flip it."""
    import regress_parity as rp
    sh = rp.source_holds

    def req(**feats):
        return {"reqs": [feats]}

    def chk(name, src, ctx, want):
        if sh(src, ctx) is not want:
            fail("grammar %s: %r on %r want %s" % (name, src, ctx, want))
    chk("default >0", "feat:a", req(a=1), True)
    chk("default >0 zero", "feat:a", req(a=0), False)
    chk("bool true", "feat:a", req(a=True), True)
    chk("bool false", "feat:a", req(a=False), False)
    chk("null never satisfies", "feat:a", req(a=None), False)
    chk("null never satisfies >=", "feat:a>=0", req(a=None), False)
    chk(">=", "feat:a>=4", req(a=4), True)
    chk(">= below", "feat:a>=4", req(a=3), False)
    chk("<=", "feat:h<=3", req(h=2), True)
    chk("<= idle 255", "feat:h<=3", req(h=255), False)
    chk("=", "feat:a=2", req(a=2), True)
    chk("= other", "feat:a=2", req(a=3), False)
    chk("= bool word", "feat:a=true", req(a=True), True)
    chk("!=", "feat:a!=2", req(a=3), True)
    chk("!= same", "feat:a!=2", req(a=2), False)
    chk("? present string", "feat:p?", req(p="x"), True)
    chk("? null", "feat:p?", req(p=None), False)
    chk("? absent", "feat:p?", req(), False)
    chk("& one request", "feat:a>=4 & feat:p?", req(a=4, p="x"), True)
    chk("& split over requests", "feat:a>=4 & feat:p?", {"reqs": [{"a": 4}, {"p": "x"}]}, False)
    meta = {"reqs": [{"t": 5}], "meta": {"general.architecture": "gemma4"}}
    chk("arch guard =", "feat:t>=4 & gguf:general.architecture=gemma4", meta, True)
    chk("arch guard = other", "feat:t>=4 & gguf:general.architecture=llama", meta, False)
    chk("arch guard !=", "feat:t>=4 & gguf:general.architecture!=gemma4", meta, False)
    chk("arch guard != other", "feat:t>=4 & gguf:general.architecture!=llama", meta, True)
    chk("non-GGUF = false", "gguf:general.architecture=gemma4", {"meta": None}, False)
    chk("non-GGUF != false", "gguf:general.architecture!=gemma4", {"meta": None}, False)
    av = {"argv": ["--kv-cache-dtype", "turboquant-k3"]}
    chk("argv prefix", "argv:--kv-cache-dtype=turboquant", av, True)
    chk("argv other", "argv:--kv-cache-dtype=f16", av, False)
    chk("argv absent", "argv:--other=x", av, False)
    chk("argv = form", "argv:--kv-cache-dtype=turboquant", {"argv": ["--kv-cache-dtype=turboquant"]}, True)
    two = 'm_total{p="a"} %d\nm_total{p="b"} %d\nother_total 7\n'
    mc = {"metrics": (two % (1, 2), two % (2, 5))}
    chk("metric labelled delta", "metric:m_total", mc, True)
    chk("metric prefix", "metric:m_*", mc, True)
    chk("metric sum names", "metric:nothing+m_total", mc, True)
    chk("metric no delta", "metric:m_total", {"metrics": (two % (1, 2), two % (1, 2))}, False)
    chk("metric other only", "metric:other_total", mc, False)
    chk("metric before unreachable", "metric:m_total", {"metrics": (None, two % (2, 5))}, False)
    chk("metric any sample", "metric:*", {"metrics": (None, two % (0, 0))}, True)
    sc = {"stats": ({"r": {"a": 1, "b": 1}}, {"r": {"a": 1, "b": 3}})}
    chk("stats summed delta", "stats:r.a+r.b", sc, True)
    chk("stats only a", "stats:r.a", sc, False)
    chk("stats unreachable", "stats:r.a+r.b", {"stats": (None, {"r": {"a": 9}})}, False)
    lc = {"log": "x DROPKV_ROUND y"}
    chk("log alternation", "log:DROPKV_ROUND|DROPKV_EVICT", lc, True)
    chk("log absent", "log:DROPKV_EVICT", lc, False)
    chk("log bad regex", "log:(", lc, False)
    chk("& with a failing log term", "feat:a & log:zzz", {"reqs": [{"a": 1}], "log": "q"}, False)
    chk("& with a holding log term", "feat:a & log:zzz", {"reqs": [{"a": 1}], "log": "zzz"}, True)
    if rp.resolve_key("feature:radix") is not rp.REGISTRY["feature:radix-attention"] \
            or rp.resolve_key("Gemma4:cb_ar") is not rp.REGISTRY["cb_ar"] \
            or rp.resolve_key("feature:nope") is not None or rp.resolve_key("Gemma4:nope") is not None:
        fail("resolve_key aliases / part rule")
    # gguf reader: a real header and a non-GGUF file
    write_gguf(Path(td) / "u.gguf", 15, "gemma4")
    (Path(td) / "notgguf.bin").write_bytes(b"not a gguf file at all")
    m = rp._read_meta(str(Path(td) / "u.gguf"))
    if not m or m.get("general.architecture") != "gemma4" or m.get("general.file_type") != 15 \
            or rp._read_meta(str(Path(td) / "notgguf.bin")) is not None \
            or rp._read_meta(str(Path(td) / "missing.gguf")) is not None:
        fail("_read_meta: %s" % m)
    row("obs grammar and sources")


SERVER_FEATURE_RE = re.compile(r"^\s*-\s*feature_id:\s*(\S+)\s*$", re.M)
OFFLINE_IDS = {"test-metadata-registry"}
LEGACY_ALIASES = {"feature:radix": "feature:radix-attention", "feature:mtp": "feature:mtp-speculative-decoding",
                  "feature:grammar": "feature:xgrammar-integration"}
PARTS = {"ar", "spec_solo", "cb_ar", "cb_spec"}


def coverage_problems(listed, ids, exempt=()):
    """Every non-exempt feature id has feature:<id> (an exempt id has none); aliases and parts are listed; offline
    only for the non-server id."""
    bad = []
    for fid in ids:
        if fid in exempt:
            if "feature:" + fid in listed:
                bad.append("exempt id listed feature:" + fid)
            continue
        ent = listed.get("feature:" + fid)
        if ent is None:
            bad.append("no entry feature:" + fid)
        elif (ent["kind"] == "offline") != (fid in OFFLINE_IDS):
            bad.append("kind %s for %s" % (ent["kind"], fid))
    for alias, target in LEGACY_ALIASES.items():
        if listed.get(alias) != listed.get(target) or listed.get(alias) is None:
            bad.append("alias " + alias)
    for part in PARTS:
        if part not in listed:
            bad.append("part " + part)
    return bad


def log_literals(rx):
    """Literal prefixes of a log: regex: each top-level alternative (no group) up to its first metacharacter."""
    out = []
    for alt in ([rx] if "(" in rx else rx.split("|")):
        lit, i = "", 0
        while i < len(alt):
            ch = alt[i]
            if ch == "\\" and i + 1 < len(alt) and not alt[i + 1].isalnum():
                lit += alt[i + 1]
                i += 2
            elif ch == "\\" or ch in ".^$*+?{}[]()|":
                break
            else:
                lit += ch
                i += 1
        out.append(lit)
    return out


def anchor_problems(listed, read):
    """RT-3: each feat/metric/stats/log literal is in its anchor file; log literals only in eprintln!; env listed."""
    bad = []
    for key, ent in sorted(listed.items()):
        srcs = ent["obs"]
        if ent["kind"] not in ("counter", "static") or not any(
                t.partition(":")[0] in ("feat", "metric", "stats", "log")
                for s in srcs for t in ([s] if s.startswith("log:") else s.split("&"))):
            continue
        texts = [read(a) for a in ent["anchor"]]
        if not ent["anchor"]:
            bad.append("%s: no anchor" % key)
            continue
        for src in srcs:
            for term in ([src] if src.startswith("log:") else [t.strip() for t in src.split("&")]):
                kind, _, body = term.partition(":")
                if kind == "feat":
                    name = re.split(r"[<>=!?]", body, 1)[0].strip()
                    if not any(re.search(r"\bpub %s:" % re.escape(name), t) for t in texts):
                        bad.append("%s: feat %s is no pub field of its anchor" % (key, name))
                elif kind in ("metric", "stats"):
                    for part in body.split("+"):
                        lit = part.strip().rstrip("*") if kind == "metric" else part.strip().split(".")[-1]
                        if lit and not any(lit in t for t in texts):
                            bad.append("%s: %s %s not in its anchor" % (key, kind, lit))
                elif kind == "log":
                    for lit in log_literals(body):
                        if not lit:
                            bad.append("%s: log regex %r has no literal prefix" % (key, body))
                        else:
                            _check_log_literal(lit, texts, ent["force"]["env"], bad, key)
    return bad


def _check_log_literal(lit, texts, env, bad, key):
    """Appends to `bad` unless one occurrence of `lit` sits within 3 lines after an eprintln!/format! (no tracing)
    and every std::env::var in that window is listed in `env`."""
    reason = "not found in its anchor"
    for t in texts:
        lines = t.split("\n")
        for i, ln in enumerate(lines):
            if lit not in ln:
                continue
            win = "\n".join(lines[max(0, i - 3):i + 1])
            if re.search(r"tracing::|\binfo!\(|\bwarn!\(|\bdebug!\(", win):
                reason = "inside a tracing macro window"
                continue
            if "eprintln!(" not in win and not ("format!(" in win and "eprintln!" in t):
                reason = "no eprintln!/format! within 3 lines before"
                continue
            envs = re.findall(r'std::env::var\("([A-Za-z0-9_]+)"\)', win)
            miss = [e for e in envs if e not in env]
            if miss:
                reason = "env %s missing from force.env" % miss
                continue
            return
    bad.append("%s: log literal %r %s" % (key, lit, reason))


def registry_rows(listed):
    """U2 registry covers every feature-registry id / sources anchored in engine source (with positive controls)."""
    ids = SERVER_FEATURE_RE.findall((REPO / "docs" / "features" / "feature-registry.yaml").read_text(encoding="utf-8"))
    if len(ids) < 35 or len(set(ids)) != len(ids):
        fail("feature-registry.yaml ids: %d (want >= 35, unique)" % len(ids))
    sys.path.insert(0, str(SCRIPTS))
    import regress_parity as rp
    exempt = rp.EXEMPT
    bad_ex = [i for i, why in exempt.items()
              if i not in ids or not isinstance(why, str) or len(why.strip()) < 15 or i in OFFLINE_IDS]
    if not exempt or bad_ex:
        fail("EXEMPT ids must exist in feature-registry.yaml, carry a reason of >= 15 chars and not be offline "
             "ids: %s" % bad_ex)
    want = len(set(ids) - set(exempt)) + len(LEGACY_ALIASES) + len(PARTS)
    if len(listed) != want:
        fail("--list-keys has %d keys, want %d (registry ids %d - exempt %d + aliases + parts)"
             % (len(listed), want, len(ids), len(exempt)))
    got = coverage_problems(listed, ids, exempt)
    if got:
        fail("registry coverage: %s" % got)
    first = next(i for i in ids if i not in exempt)
    gone = {k: v for k, v in listed.items() if k != "feature:" + first}
    if not coverage_problems(gone, ids, exempt):
        fail("coverage positive control: a missing id was not flagged")
    off = dict(listed, **{"feature:radix-attention": dict(listed["feature:radix-attention"], kind="offline")})
    if not coverage_problems(off, ids, exempt):
        fail("coverage positive control: a server id of kind offline was not flagged")
    stray = dict(listed, **{"feature:" + sorted(exempt)[0]: listed["feature:radix-attention"]})
    if not coverage_problems(stray, ids, exempt):
        fail("coverage positive control: an exempt id with a row was not flagged")
    row("registry covers every feature-registry id")

    cache = {}

    def read(rel):
        if rel not in cache:
            cache[rel] = (REPO / rel).read_text(encoding="utf-8", errors="replace")
        return cache[rel]
    got = anchor_problems(listed, read)
    if got:
        fail("registry anchors: %s" % got)

    def mutated(key, **kw):
        return dict(listed, **{key: dict(listed[key], **kw)})
    for name, lst, rd in (
            ("feat field not in engine.rs", mutated("feature:tiered-kv", obs=["feat:no_such_field_xyz"]), read),
            ("metric not in metrics.rs", mutated("feature:prometheus-metrics", obs=["metric:no_such_metric_xyz"]), read),
            ("stats leaf not in metrics.rs", mutated("feature:radix-nvme-offload", obs=["stats:a.no_such_leaf_xyz"]), read),
            ("missing anchor", mutated("feature:tiered-kv", anchor=[]), read),
            ("env not in force.env",
             mutated("feature:cascade-attention", force={"argv": [], "env": []}), read),
            ("tracing-only literal", listed, lambda rel: read(rel).replace(
                "eprintln!(\n        \"DROPKV_EVICT", "tracing::info!(\n        \"DROPKV_EVICT").replace(
                "eprintln!(\n        \"DROPKV_ROUND", "tracing::info!(\n        \"DROPKV_ROUND")
                if rel.endswith("dropkv_round.rs") else read(rel)),
            ("log literal absent", mutated("feature:dflash-speculative-decoding",
                                           obs=[r"log:\[dflash\] no_such_marker_xyz"]), read)):
        if not anchor_problems(lst, rd):
            fail("anchor positive control not flagged: %s" % name)
    row("registry sources anchored in engine source")


def idle_row(td):
    """RT-2: idle engine values never print REACH_OK for the seven guarded keys; active values (positive control) do."""
    write_gguf(Path(td) / "llama.gguf", 15, "llama")
    write_gguf(Path(td) / "g4.gguf", 15, "gemma4")
    keys = ["feature:kv-lifecycle-placement-hints", "feature:gdn-snapshot-retention-policy", "feature:gdn-hybrid",
            "feature:swa-ring-radix-interaction", "feature:smoe-cpu-expert-compute", "feature:cascade-attention",
            "feature:gemma4-mtp-speculative-decoding"]
    sargs = "--gdn-snapshot-policy GEOMETRIC --moe-cpu-experts --mtp-gguf m.gguf --max-concurrent 2"
    base = {"prefill_chunk_count": 2, "m3_batched_decode_steps": 0, "m3_batched_draft_steps": 0,
            "m5_mtp_drafted": 3, "mem_gdn_state_mb": 12, "m1_state_tier": 4, "gdn_snapshot_policy": "GEOMETRIC"}
    idle = dict(base, hint_tier_applied=255, gdn_snapshot_policy_src="server_default")
    idle_log = ["[moe_cpu] init state=off source=none mode=x",
                "[DRAFT_CASCADE] n=2 cascade_enabled=false shared_len=0 draft_start_pos=[]"]
    rc, out = run(td, "head", reach=",".join(keys), sargs=sargs, gguf="llama.gguf",
                  FAKE_FEATURES=json.dumps(idle), FAKE_LOG_LINES=json.dumps(idle_log))
    if rc != 0 or "REACH_OK" in out or "REACH_UNFORCED" in out:
        fail("idle engine values must print no REACH_OK (and no UNFORCED): rc=%s\n%s" % (rc, out))
    act = dict(base, hint_tier_applied=2, gdn_snapshot_policy_src="evict_policy")
    act_log = ["[moe_cpu] stats windows=3 experts_cpu=4 experts_gpu=8 combines=1",
               "[DRAFT_CASCADE] n=2 cascade_enabled=true shared_len=64 draft_start_pos=[]"]
    rc, out = run(td, "head", reach=",".join(keys), sargs=sargs, gguf="llama.gguf",
                  FAKE_FEATURES=json.dumps(act), FAKE_LOG_LINES=json.dumps(act_log))
    want = {"feature:kv-lifecycle-placement-hints", "feature:gdn-snapshot-retention-policy",
            "feature:smoe-cpu-expert-compute", "feature:cascade-attention"}
    ok = set(re.findall(r"^REACH_OK (\S+)$", out, re.M))
    if ok != want:
        fail("active llama run: REACH_OK %s want %s\n%s" % (sorted(ok), sorted(want), out))
    rc, out = run(td, "head", reach=",".join(keys), sargs=sargs, gguf="g4.gguf",
                  FAKE_FEATURES=json.dumps(act), FAKE_LOG_LINES=json.dumps(act_log))
    want = {"feature:kv-lifecycle-placement-hints", "feature:swa-ring-radix-interaction",
            "feature:smoe-cpu-expert-compute", "feature:cascade-attention",
            "feature:gemma4-mtp-speculative-decoding"}
    ok = set(re.findall(r"^REACH_OK (\S+)$", out, re.M))
    if ok != want:
        fail("active gemma4 run: REACH_OK %s want %s\n%s" % (sorted(ok), sorted(want), out))
    rc, out = run(td, "head", reach="feature:multi-lora,feature:test-metadata-registry,feature:priority-scheduling",
                  FAKE_FEATURES=json.dumps(base))
    if "REACH_UNTRACEABLE feature:multi-lora kind=gap" not in out \
            or "REACH_UNTRACEABLE feature:priority-scheduling kind=gap" not in out \
            or "REACH_UNTRACEABLE feature:test-metadata-registry kind=offline" not in out or "REACH_OK" in out:
        fail("gap / offline kinds:\n" + out)
    row("idle engine values print no REACH_OK")


def stim_rows(td):
    """R9 stimuli: digests in both roles, only when requested, session handle, hint plan_id, failed stimulus."""
    rec = Path(td) / "rec.jsonl"

    def sent():
        out = [json.loads(x) for x in rec.read_text(encoding="utf-8").splitlines()] if rec.exists() else []
        if rec.exists():
            rec.unlink()
        return out

    two = "feature:radix-attention,feature:xgrammar-integration"
    rc, out = run(td, "base", reach=two)
    for sid in ("stim-repeat", "stim-grammar"):
        got = re.findall(r"^PARITY_BASE %s run=(\d) digest=[0-9a-f]{64} kind=bytes$" % sid, out, re.M)
        if rc != 0 or got != ["1", "2"] or "PARITY_BASE_DIVERGE %s pos=none" % sid not in out:
            fail("base %s: want run=1 and run=2 digests, rc=%s\n%s" % (sid, rc, out))
    if "PARITY_HEAD" in out or "REACH_" in out:
        fail("base printed head lines for a stimulus:\n" + out)
    rc, out = run(td, "head", reach=two)
    for sid in ("stim-repeat", "stim-grammar"):
        if len(re.findall(r"^PARITY_HEAD %s digest=[0-9a-f]{64} kind=bytes$" % sid, out, re.M)) != 1 \
                or "PARITY_TEXT %s leak=0 rep=0" % sid not in out:
            fail("head %s: want one PARITY_HEAD and PARITY_TEXT rep=0, rc=%s\n%s" % (sid, rc, out))
    if rc != 0 or out.index("PARITY_HEAD stim-repeat") < out.index("PARITY_HEAD 2K") \
            or "REACH_OK feature:xgrammar-integration" not in out:
        fail("head stimuli come after the prompt digests; grammar stimulus observes m6_grammar_active:\n" + out)
    row("stimulus digests printed in both roles")

    rc, out = run(td, "head", reach="Gemma4:ar")
    if "stim-" in out:
        fail("no key lists a stimulus, yet one ran:\n" + out)
    rc, out = run(td, "head", reach="feature:qwen3vl-vision-support", sargs="--max-concurrent 1")
    if "stim-image" in out:
        fail("image stimulus without --mmproj must not run:\n" + out)
    rc, out = run(td, "head", reach="feature:qwen3vl-vision-support", sargs="--mmproj m.gguf", FAKE_REC=rec)
    parts = [p for r in sent() if isinstance(r["body"]["messages"][0]["content"], list)
             for p in r["body"]["messages"][0]["content"]]
    urls = [p["image_url"]["url"] for p in parts if p.get("type") == "image_url"]
    if "PARITY_HEAD stim-image" not in out or len(urls) != 1 or not urls[0].startswith("data:image/png;base64,"):
        fail("image stimulus with --mmproj: want one data: URL part\n%s\n%s" % (urls, out))
    row("stimulus only when requested")

    rc, out = run(td, "head", reach="feature:session-management-api", FAKE_REC=rec)
    seen = sent()
    chat = [r for r in seen if r["path"].endswith("/chat/completions") and r["body"].get("extras")]
    verbs = [(r["path"].rsplit("/", 1)[-1], r["body"].get("handle")) for r in seen if "/admin/cache/" in r["path"]]
    if rc != 0 or "REACH_EXERCISED feature:session-management-api via=session" not in out \
            or len(chat) != 1 or chat[0]["body"]["extras"] != {"engine.cache_session": "7"} \
            or verbs != [("open_session", None), ("set_priority", "7"), ("release", "7")]:
        fail("session stimulus must join the issued handle: rc=%s %s %s\n%s" % (rc, chat, verbs, out))
    rc, out = run(td, "head", reach="feature:session-management-api", FAKE_FAIL_VERB="release")
    if rc != 1 or "PARITY_REQUEST_FAILED stim-session release 503" not in out or "FAIL_ITEM stim-session" not in out \
            or "REACH_EXERCISED" in out:
        fail("a non-2xx verb is a failed stimulus (positive control): rc=%s\n%s" % (rc, out))
    row("session stimulus uses the issued handle")

    hk = "feature:kv-lifecycle-placement-hints"
    rc, out = run(td, "head", reach=hk, FAKE_REC=rec)
    plans = [r["body"]["execution_plan"] for r in sent() if "execution_plan" in r["body"]]
    if rc != 0 or len(plans) != 1 or not plans[0].get("plan_id") or not plans[0].get("placement_hints") \
            or "REACH_OK " + hk not in out:
        fail("hint stimulus needs a non-empty plan_id and an applied tier: rc=%s %s\n%s" % (rc, plans, out))
    rc, out = run(td, "head", reach=hk, FAKE_DROP_PLAN_ID=1)
    if "REACH_OK" in out:
        fail("a hint the server does not apply (no plan_id) must not be REACH_OK (positive control):\n" + out)
    row("hint without plan_id not applied")

    rc, out = run(td, "head", reach="feature:xgrammar-integration", FAKE_FAIL_STIM="grammar")
    if rc != 1 or "PARITY_REQUEST_FAILED stim-grammar" not in out or "FAIL_ITEM stim-grammar" not in out \
            or "REACH_OK" in out:
        fail("a 500 on the grammar stimulus must be FAIL_ITEM stim-grammar, exit 1: rc=%s\n%s" % (rc, out))
    rc, out = run(td, "head", reach="feature:xgrammar-integration")
    if rc != 0 or "FAIL_ITEM" in out:
        fail("without the failure switch the same run passes (positive control): rc=%s\n%s" % (rc, out))
    row("failed stimulus is FAIL_ITEM")


def main():
    driver_guard()
    prompts = json.loads((REPO / "workloads" / "perf-sweep" / "prompts.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as td:
        grammar_unit(td)
        (Path(td) / "fake_server.py").write_text(FAKE, encoding="utf-8")
        (Path(td) / "ptok.json").write_text(
            json.dumps({str(len(prompts[k]["content"])): prompts[k]["target_tokens"] for k in ("1K", "2K")}),
            encoding="utf-8")

        rc, out = run(td, "base")
        base = re.findall(r"^PARITY_BASE (\S+) run=(\d) digest=([0-9a-f]{64}) kind=bytes$", out, re.M)
        if rc != 0 or len(base) != 4 or "PARITY_BASE_DIVERGE 1K pos=none" not in out \
                or "PARITY_BASE_DIVERGE 2K pos=none" not in out:
            fail("base stable run: rc=%s\n%s" % (rc, out))
        if "PARITY_HEAD" in out or "REACH_" in out or "match" in out.lower():
            fail("base printed head lines or a verdict:\n" + out)
        row("base role: two digests per prompt, equal runs -> pos=none")

        rc, out = run(td, "base", FAKE_DIVERGE=1)
        if not re.search(r"^PARITY_BASE_DIVERGE 1K pos=5$", out, re.M):
            fail("diverging base runs did not report pos=5:\n" + out)
        row("base role: differing runs -> PARITY_BASE_DIVERGE pos=5 (positive control)")

        rc, out = run(td, "head", FAKE_FEATURES=json.dumps({
            "prefill_chunk_count": 2, "m3_batched_decode_steps": 0, "m3_batched_draft_steps": 0,
            "m5_mtp_drafted": None}))  # real plain-AR wire shape: MTP off = null
        if rc != 0 or not re.search(r"^PARITY_HEAD 1K digest=[0-9a-f]{64} kind=bytes$", out, re.M) \
                or "PARITY_TEXT 1K leak=0 rep=0" not in out or "REACH_OK Gemma4:ar" not in out:
            fail("head run: rc=%s\n%s" % (rc, out))
        if "PARITY_BASE" in out or "PARITY_MATCH" in out:
            fail("head printed base or match lines:\n" + out)
        row("head role: PARITY_HEAD / PARITY_TEXT / REACH_OK, no verdict")

        rc, out = run(td, "head", FAKE_FEATURES=json.dumps({"prefill_chunk_count": 0}))
        if "REACH_OK" in out or "REACH_UNTRACEABLE" in out:
            fail("absent trace field must print neither REACH_OK nor REACH_UNTRACEABLE:\n" + out)
        rc, out = run(td, "head", reach="Gemma4:weird_part,feature:unknown",
                      FAKE_FEATURES=json.dumps({"prefill_chunk_count": 2}))
        if "REACH_UNTRACEABLE Gemma4:weird_part" not in out or "REACH_UNTRACEABLE feature:unknown" not in out \
                or "REACH_OK" in out:
            fail("key without REGISTRY entry:\n" + out)
        rc, out = run(td, "head", FAKE_FEATURES=json.dumps({"prefill_chunk_count": 0}))
        if "REACH_MISS Gemma4:ar kind=counter" not in out or "REACH_OK" in out:
            fail("unobserved key must print REACH_MISS kind=counter and no REACH_OK:\n" + out)
        row("trace field observed -> REACH_OK; key without entry -> REACH_UNTRACEABLE; unobserved -> REACH_MISS")

        dk = "feature:dflash-speculative-decoding"
        rc, out = run(td, "head", reach=dk, sargs="--dflash2-draft d.gguf",
                      FAKE_LOG_LINES=json.dumps(["[dflash2] done: rounds=1 acceptance_lengths=[2]"]))
        if "REACH_OK " + dk not in out or "REACH_MISS" in out:
            fail("a [dflash2] done log line must be REACH_OK for the dflash key:\n" + out)
        rc, out = run(td, "head", reach=dk, sargs="--dflash2-draft d.gguf")
        if "REACH_OK" in out or "REACH_MISS %s kind=counter" % dk not in out:
            fail("no dflash log line: REACH_MISS (positive control):\n" + out)
        row("dflash2 log line observed -> REACH_OK feature:dflash-speculative-decoding")

        with tempfile.TemporaryDirectory() as td2:  # a server that prints one line and exits: never ready
            (Path(td2) / "fake_server.py").write_text("print('boom-line-xyz', flush=True)\nraise SystemExit(3)\n",
                                                      encoding="utf-8")
            rc, out = run(td2, "head")
        if rc != 1 or "PARITY_SERVER_NOT_READY" not in out or "SERVER_LOG| boom-line-xyz" not in out:
            fail("not-ready server: the log tail must be in stdout: rc=%s\n%s" % (rc, out))
        rc, out = run(td, "head", FAKE_FEATURES=json.dumps({"prefill_chunk_count": 2, "m3_batched_decode_steps": 0,
                                                            "m3_batched_draft_steps": 0, "m5_mtp_drafted": None}))
        if rc != 0 or "SERVER_LOG|" in out:
            fail("a passing run must print no SERVER_LOG tail: rc=%s\n%s" % (rc, out))
        row("failed or missed run carries SERVER_LOG| tail; passing run prints none")

        rc, out = run(td, "head", FAKE_LOGPROBS=0, FAKE_FEATURES=json.dumps({"prefill_chunk_count": 1}))
        if "kind=text" not in out or "kind=bytes" in out:
            fail("no logprobs must digest the text:\n" + out)
        row("no logprob bytes -> kind=text")

        rc, out = run(td, "head", FAKE_PTOK_SHORT=1)
        if rc == 75 or "PARITY_PROMPT_TOKENS" not in out or "PARITY_HEAD" not in out:
            fail("a positive prompt_tokens below target_tokens is not a driver error: rc=%s\n%s" % (rc, out))
        row("served prompt_tokens below target_tokens label -> accepted, printed as PARITY_PROMPT_TOKENS served=<n>")

        (Path(td) / "missing-key.json").write_text(json.dumps({"parity": {"prompt_keys": ["NO_SUCH_KEY"]}}),
                                                   encoding="utf-8")
        rc, out = run(td, "head", policy="missing-key.json")
        if rc != 75 or "PARITY_PROMPTS_MISSING" not in out:
            fail("missing prompt key must exit 75: rc=%s\n%s" % (rc, out))
        row("missing prompt key -> PARITY_PROMPTS_MISSING exit 75")

        feat_ar = {"prefill_chunk_count": 2, "m3_batched_decode_steps": 0, "m3_batched_draft_steps": 0,
                   "m5_mtp_drafted": 0}
        rc, out = run(td, "head", FAKE_FEATURES=json.dumps(dict(feat_ar, m5_mtp_drafted=3)))
        if "REACH_OK Gemma4:ar" in out:
            fail("every request MTP-drafted: ar must not be reached:\n" + out)
        rc, out = run(td, "head", FAKE_FEATURES=json.dumps(feat_ar), FAKE_CT=5)
        if "REACH_OK Gemma4:ar" not in out:
            fail("plain AR request (all three 0, completion_tokens 5) must reach ar:\n" + out)
        # real wire (engine.rs:126, handler.rs:761): m5_mtp_drafted is null when MTP is off
        rc, out = run(td, "head", FAKE_FEATURES=json.dumps(dict(feat_ar, m5_mtp_drafted=None)), FAKE_CT=5)
        if "REACH_OK Gemma4:ar" not in out:
            fail("plain AR request with m5_mtp_drafted null (real wire) must reach ar:\n" + out)
        no_draft = {k: v for k, v in feat_ar.items() if k != "m3_batched_draft_steps"}
        rc, out = run(td, "head", FAKE_FEATURES=json.dumps(no_draft), FAKE_CT=5)
        if "REACH_OK Gemma4:ar" in out:
            fail("an absent m3_batched_draft_steps is no AR evidence:\n" + out)
        rc, out = run(td, "head", FAKE_FEATURES=json.dumps(feat_ar), FAKE_CT=0)
        if "REACH_OK Gemma4:ar" in out:
            fail("completion_tokens 0 must not reach ar:\n" + out)
        rc, out = run(td, "head", reach="Gemma4:ar,Gemma4:cb_ar", sargs="--max-concurrent 2",
                      FAKE_FEATURES=json.dumps(dict(feat_ar, m3_batched_decode_steps=2)))
        if "REACH_OK Gemma4:cb_ar" not in out or "REACH_OK Gemma4:ar" in out:
            fail("batched observation: cb_ar yes, ar never:\n" + out)
        row("ar reach needs a plain AR request (RA-4): MTP/batched/zero-token requests never yield REACH_OK :ar")

        (Path(td) / "rep2.json").write_text(json.dumps({"parity": {"rep_min": 2}}), encoding="utf-8")
        rc, out = run(td, "head", FAKE_REPEAT=1, FAKE_FEATURES=json.dumps(feat_ar))
        if "PARITY_TEXT 1K leak=0 rep=0" not in out:
            fail("default policy: a twice-repeated 3-gram must be rep=0:\n" + out)
        rc, out = run(td, "head", policy="rep2.json", FAKE_REPEAT=1, FAKE_FEATURES=json.dumps(feat_ar))
        if "PARITY_TEXT 1K leak=0 rep=1" not in out or rc != 1 or "FAIL_ITEM 1K" not in out:
            fail("rep_min 2 policy: the repeat must be rep=1, FAIL_ITEM, exit 1: rc=%s\n%s" % (rc, out))
        row("parity.rep_min from the policy changes rep (positive control), default stays rep=0")

        rc, out = run(td, "head", FAKE_LEAK=1, FAKE_FEATURES=json.dumps({"prefill_chunk_count": 1}))
        if rc != 1 or "FAIL_ITEM 1K" not in out or "leak=1" not in out:
            fail("marker leak must print FAIL_ITEM and exit 1: rc=%s\n%s" % (rc, out))
        row("marker leak -> PARITY_TEXT leak=1, FAIL_ITEM per prompt, exit 1 (positive control)")

        # R9 echo: SERVER_ARGV = argv after the (here two-word) server binary, minus --gguf/--host/--port + values
        sargs = "--foo 'a b' --bar 3"
        rc, out = run(td, "head", sargs=sargs, FAKE_FEATURES=json.dumps(feat_ar))
        lines = re.findall(r"^SERVER_ARGV (.*)$", out, re.M)
        if rc != 0 or len(lines) != 1:
            fail("want exactly one SERVER_ARGV line: rc=%s\n%s" % (rc, out))
        toks, rest, i = shlex.split(lines[0]), [], 0
        if sys.executable in toks or "fake_server.py" in lines[0]:
            fail("SERVER_ARGV carries the server binary prefix: %s" % lines[0])
        while i < len(toks):
            if toks[i] in ("--gguf", "--host", "--port"):
                i += 2
            else:
                rest.append(toks[i])
                i += 1
        if rest != shlex.split(sargs) or "--gguf" not in toks or "--port" not in toks:
            fail("SERVER_ARGV minus gguf/host/port != --server-args: %s vs %s" % (rest, shlex.split(sargs)))
        if "--enable-admin" in toks:
            fail("--enable-admin echoed for a binary whose --help lacks it: %s" % lines[0])
        row("SERVER_ARGV echo matches server-args")

        # the admin flag is appended (before --server-args) only when the binary lists it in --help
        (Path(td) / "admin_wrap.py").write_text(
            "import runpy, sys\nif '--help' in sys.argv:\n    print('--enable-admin')\n    sys.exit(0)\n"
            "runpy.run_path(%r, run_name='__main__')\n"
            % str(Path(td) / "fake_server.py"), encoding="utf-8")
        rc, out = run(td, "head", sargs="--tokenize-reuse", FAKE_FEATURES=json.dumps(feat_ar),
                      LAIATH_PERF_SERVER_BIN=json.dumps([sys.executable, str(Path(td) / "admin_wrap.py")]))
        lines = re.findall(r"^SERVER_ARGV (.*)$", out, re.M)
        if rc != 0 or len(lines) != 1 or "--enable-admin" not in shlex.split(lines[0])                 or not lines[0].endswith("--tokenize-reuse"):
            fail("admin flag must be echoed before --server-args when listed: rc=%s lines=%s\n%s" % (rc, lines, out))
        row("admin flag appended only when --help lists it (positive and negative control)")

        # a lone leading-dash value in the two-token form (argparse alone exits 2 on it)
        rc, out = run(td, "head", sargs="--tokenize-reuse", two_token=True, FAKE_FEATURES=json.dumps(feat_ar))
        lines = re.findall(r"^SERVER_ARGV (.*)$", out, re.M)
        if rc != 0 or len(lines) != 1 or not lines[0].endswith("--tokenize-reuse"):
            fail("two-token --server-args with a dash-led value: rc=%s lines=%s\n%s" % (rc, lines, out))
        row("server-args single leading-dash token")

        # cascade-attention is reached only on the batched MTP draft path
        casc = "feature:cascade-attention"
        casc_log = json.dumps(["[DRAFT_CASCADE] n=2 cascade_enabled=true shared_len=64 draft_start_pos=[]"])
        rc, out = run(td, "head", reach=casc, FAKE_FEATURES=json.dumps(feat_ar), FAKE_LOG_LINES=casc_log)
        if "REACH_UNFORCED %s needs=--mtp-gguf" % casc not in out or "REACH_OK" in out:
            fail("cascade without --mtp-gguf: REACH_UNFORCED, no REACH_OK:\n" + out)
        rc, out = run(td, "head", reach=casc, sargs="--mtp-gguf m.gguf --max-concurrent 2",
                      FAKE_FEATURES=json.dumps(feat_ar), FAKE_LOG_LINES=casc_log)
        if "REACH_OK " + casc not in out or "REACH_UNFORCED" in out:
            fail("cascade with batched MTP argv and an active log line: REACH_OK:\n" + out)
        row("cascade-attention needs batched MTP argv")

        # R1-C: the gdn policy key is reached by a per-request evict_policy, not the server-default flag
        write_gguf(Path(td) / "llama_pol.gguf", 15, "llama")
        gdn = "feature:gdn-snapshot-retention-policy"
        rec_pol = Path(td) / "rec_policy.jsonl"
        if rec_pol.exists():
            rec_pol.unlink()
        rc, out = run(td, "head", reach=gdn, gguf="llama_pol.gguf", FAKE_REC=rec_pol,
                      FAKE_FEATURES=json.dumps({"m1_state_tier": 4}))
        posts = [json.loads(x) for x in rec_pol.read_text(encoding="utf-8").splitlines()]
        pol = [r["body"]["execution_plan"] for r in posts
               if isinstance(r["body"].get("execution_plan"), dict)
               and r["body"]["execution_plan"].get("workload", {}).get("evict_policy") == "LRU"]
        if rc != 0 or len(pol) != 1 or "REACH_OK " + gdn not in out or "REACH_UNFORCED" in out:
            fail("gdn policy stimulus: one LRU request, REACH_OK, no UNFORCED: rc=%s %s\n%s" % (rc, pol, out))
        rc, out = run(td, "head", reach=gdn, gguf="llama_pol.gguf", FAKE_FAIL_STIM="policy",
                      FAKE_FEATURES=json.dumps({"m1_state_tier": 4}))
        if "PARITY_REQUEST_FAILED stim-policy" not in out or "REACH_OK" in out:
            fail("a 500 on the policy stimulus: PARITY_REQUEST_FAILED stim-policy, no REACH_OK (positive control):\n"
                 + out)
        row("gdn policy reached through policy stimulus")

        # R1-C: prompt-reuse is off by default (laiath-api.rs:290-294): forced by --tokenize-reuse
        tk = "feature:prompt-reuse-tokenize-table"
        tk_feat = json.dumps({"tokenize_reused_tokens": 7})
        rc, out = run(td, "head", reach=tk, FAKE_FEATURES=tk_feat)
        if "REACH_UNFORCED %s needs=--tokenize-reuse" % tk not in out or "REACH_OK" in out:
            fail("prompt-reuse without --tokenize-reuse: REACH_UNFORCED, no REACH_OK:\n" + out)
        rc, out = run(td, "head", reach=tk, sargs="--tokenize-reuse", two_token=True, FAKE_FEATURES=tk_feat)
        if "REACH_OK " + tk not in out or "REACH_UNFORCED" in out:
            fail("prompt-reuse with --tokenize-reuse (two-token form): REACH_OK:\n" + out)
        row("prompt-reuse needs --tokenize-reuse")

        # the echoed SERVER_ARGV compared by validation_status's own comparator
        sys.path.insert(0, str(SCRIPTS))
        import validation_status as vs
        declared = ["--kv-cache-dtype", "turboquant_k3v4", "--mtp-gguf", "C:/m/mtp model.gguf",
                    "--max-concurrent=2", "--model-root", "C:/a", "--model-root", "C:/b"]
        sargs = shlex.join(declared)
        rc, out = run(td, "head", sargs=sargs, FAKE_FEATURES=json.dumps(feat_ar))
        m = vs._SERVER_ARGV_RE.search(out)
        if rc != 0 or not m:
            fail("no SERVER_ARGV line for the comparator: rc=%s\n%s" % (rc, out))
        logged_map, logged_dups = vs._argv_map(shlex.split(m.group(1).strip()))
        declared_map, _dups = vs._argv_map(declared)
        for flag in vs._LAUNCHER_FLAGS:
            if flag not in declared_map:
                logged_map.pop(flag, None)
        if logged_dups or logged_map != declared_map or "--model-root" not in declared_map:
            fail("comparator: dups=%s logged=%s declared=%s" % (logged_dups, logged_map, declared_map))
        row("SERVER_ARGV through validation_status comparator")

        gk = "feature:xgrammar-integration"
        rc, out = run(td, "head", reach=gk, FAKE_FEATURES=json.dumps({"m6_grammar_active": True}))
        if "REACH_OK " + gk not in out:
            fail("bool true must count as observed:\n" + out)
        rc, out = run(td, "head", reach=gk, FAKE_FEATURES=json.dumps({"m6_grammar_active": False}))
        if "REACH_OK" in out:
            fail("bool false must not count as observed (positive control):\n" + out)
        rc, out = run(td, "head", reach="feature:grammar", FAKE_FEATURES=json.dumps({"m6_grammar_active": True}))
        if "REACH_OK feature:grammar" not in out:
            fail("alias feature:grammar must resolve and keep the key as given:\n" + out)
        row("bool feature true counts as observed")

        # stats / metrics / log sources (delta of the fake counters; zero delta = positive control)
        rk = "feature:radix-attention"
        rc, out = run(td, "head", reach=rk, FAKE_STATS_PARTIAL=1)
        if "REACH_OK " + rk not in out:
            fail("stats hits+partial delta > 0 must be REACH_OK:\n" + out)
        rc, out = run(td, "head", reach=rk)
        if "REACH_OK" in out:
            fail("zero stats delta must print no REACH_OK:\n" + out)
        rc, out = run(td, "head", reach=rk, FAKE_STATS_PARTIAL=1, FAKE_NO_STATS=1)
        if rc != 0 or "REACH_OK" in out:
            fail("unreachable /v1/stats = source not observed, no crash: rc=%s\n%s" % (rc, out))
        mk = "feature:moe-expert-loading,feature:prometheus-metrics"
        rc, out = run(td, "head", reach=mk, FAKE_METRICS=1)
        if "REACH_OK feature:moe-expert-loading" not in out or "REACH_OK feature:prometheus-metrics" not in out:
            fail("labelled metric samples (two label sets) summed, delta > 0 and presence:\n" + out)
        rc, out = run(td, "head", reach=mk, FAKE_METRICS=1, FAKE_METRICS_STEP=0)
        if "REACH_OK feature:moe-expert-loading" in out or "REACH_OK feature:prometheus-metrics" not in out:
            fail("zero metric delta: moe none, prometheus-metrics (presence) yes:\n" + out)
        rc, out = run(td, "head", reach=mk)
        if "REACH_OK" in out:
            fail("unreachable /v1/metrics must print no REACH_OK:\n" + out)
        lk = "feature:dropkv-kv-eviction"
        rc, out = run(td, "head", reach=lk, sargs="--dropkv-budget 8", FAKE_LOG_MARKER=1)
        if "REACH_OK " + lk not in out:
            fail("log marker in the server log must be REACH_OK:\n" + out)
        rc, out = run(td, "head", reach=lk, sargs="--dropkv-budget 8")
        if "REACH_OK" in out:
            fail("no log marker must print no REACH_OK:\n" + out)
        row("stats metrics and log sources observed")

        # static and exercised kinds never print REACH_OK
        write_gguf(Path(td) / "q4.gguf", 15)
        write_gguf(Path(td) / "q5.gguf", 17)
        sk = "feature:quant-q4-k-m,feature:session-management-api"
        rc, out = run(td, "head", reach=sk, gguf="q4.gguf")
        if "REACH_STATIC feature:quant-q4-k-m via=gguf:general.file_type=15" not in out or "REACH_OK" in out:
            fail("q4 gguf: REACH_STATIC via the file_type term, never REACH_OK:\n" + out)
        if "REACH_EXERCISED feature:session-management-api via=session" not in out \
                or "REACH_OK feature:session-management-api" in out:
            fail("an exercised key prints REACH_EXERCISED via=session, never REACH_OK:\n" + out)
        rc, out = run(td, "head", reach=sk, gguf="q5.gguf")
        if "REACH_STATIC" in out:
            fail("file_type 17 must not match Q4_K_M (positive control):\n" + out)
        rc, out = run(td, "head", reach=sk, gguf="x.gguf")
        if rc != 0 or "REACH_STATIC" in out:
            fail("unreadable GGUF = term false, no crash: rc=%s\n%s" % (rc, out))
        row("static and exercised never print REACH_OK")

        # force flags: a missing flag (or a value below N) is UNFORCED and suppresses REACH_OK
        cbf = json.dumps(dict(feat_ar, m3_batched_decode_steps=2))
        rc, out = run(td, "head", reach="Gemma4:cb_ar", FAKE_FEATURES=cbf)
        if "REACH_UNFORCED Gemma4:cb_ar needs=--max-concurrent>=2" not in out or "REACH_OK" in out:
            fail("cb key without --max-concurrent: REACH_UNFORCED, no REACH_OK:\n" + out)
        rc, out = run(td, "head", reach="Gemma4:cb_ar", sargs="--max-concurrent 1", FAKE_FEATURES=cbf)
        if "REACH_UNFORCED" not in out:
            fail("--max-concurrent 1 is below >=2:\n" + out)
        rc, out = run(td, "head", reach="Gemma4:cb_ar", sargs="--max-concurrent=3", FAKE_FEATURES=cbf)
        if "REACH_OK Gemma4:cb_ar" not in out or "REACH_UNFORCED" in out:
            fail("--max-concurrent=3 satisfies >=2:\n" + out)
        row("unforced key prints REACH_UNFORCED")

        # --list-keys: no server, no --gguf; every entry has the six fields
        e = dict(os.environ)
        p = subprocess.run([sys.executable, str(DRIVER), "--list-keys"], cwd=td, env=e, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, encoding="utf-8", errors="replace", timeout=60)
        listed = json.loads(p.stdout)
        fields = {"kind", "obs", "force", "stim", "anchor", "why"}
        if p.returncode != 0 or not listed or any(set(v) != fields for v in listed.values()) \
                or any(v["kind"] not in ("counter", "static", "exercised", "gap", "offline") or
                       set(v["force"]) != {"argv", "env"} for v in listed.values()):
            fail("--list-keys: rc=%s keys=%s" % (p.returncode, sorted(listed)))
        p = subprocess.run([sys.executable, str(DRIVER)], cwd=td, env=e, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, encoding="utf-8", errors="replace", timeout=60)
        if p.returncode == 0 or "--gguf" not in p.stderr:
            fail("no --gguf without --list-keys must be refused: rc=%s %s" % (p.returncode, p.stderr))
        row("list-keys json")
        registry_rows(listed)
        idle_row(td)
        stim_rows(td)

        rc, out = run(td, "head", FAKE_FEATURES=json.dumps(feat_ar))
        logs = re.findall(r"^PARITY_SERVER_LOG (.+)$", out, re.M)
        if len(logs) != 1 or not Path(logs[0]).is_file():
            fail("want one PARITY_SERVER_LOG path that exists: %s\n%s" % (logs, out))
        held = Path(logs[0]).read_text(encoding="utf-8", errors="replace")
        os.unlink(logs[0])
        if "fake-server-started" not in held:
            fail("server log lacks the fake server's stdout: %r" % held)
        row("server log written")
    print("SUITE regress_parity OK")


if __name__ == "__main__":
    main()
