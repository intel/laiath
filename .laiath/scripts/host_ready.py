#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Host readiness check (A): runs gpu_env_probe.sh plus one read-only command on the task's target box and
writes <task>/host-ready.json (schema laiath.host-ready/v1). The check is recorded, never gated: exit 0
whenever the record was written. Everything goes through ExecTarget.run only (no put/get), so a run-only
wrapper target works.

  python host_ready.py check --task <dir> [--exec local|remote:<ref>|<wrapper>] [--weights-dir P] [--weights-need-gb N]
                             [--repo-dir P]

Besides the probe items it records two path items: `weights-dir` (only with --weights-dir: the directory exists and
has N GB free when --weights-need-gb is given) and `model-dir` ($LAIATH_MODEL_DIR exists and is not empty), so scope and plan learn a missing path before a stage fails.
"""
from __future__ import annotations

import argparse
import base64
import gzip
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from exec_adapter import from_gpu_exec, resolve_target  # noqa: E402
from exec_target import make_target  # noqa: E402
import remote_guard  # noqa: E402

SCHEMA = "laiath.host-ready/v1"
DEFAULT_MIN_FREE_INODES = 200000

# Single source of the needed_for tag per item id; an id not listed here gets "other".
NEEDED_FOR = {
    "python": "platform-measure", "python3": "platform-measure", "ssh": "platform-measure",
    "git": "platform-measure", "kernel-optimizer": "platform-measure",
    "cargo": "build", "cargo-fetch": "build", "rust-pin": "build", "oneapi": "build", "dnnl": "build",
    "cmake": "build", "disk": "build", "tmp-inodes": "build",
    "gpu-runtime": "run", "gpu-groups": "run", "gpu-packages": "run", "gpu-dri": "run",
    "proxy": "download", "weights-dir": "weights", "model-dir": "model",
}
LINUX_ONLY = ("gpu-groups", "gpu-runtime", "gpu-packages", "gpu-dri")
EXPECTED = ["python3", "python", "cargo", "cargo-fetch", "rust-pin", "oneapi", "dnnl", "cmake",
            "kernel-optimizer", "gpu-runtime", "gpu-groups", "proxy", "disk"]

# Read-only: RAM, disk (repo, optional weights dir), toolchain, Linux driver lines (scope.md items 4,5).
EXTRA_SCRIPT = r"""
if [ -r /proc/meminfo ]; then m=$(awk '/^MemTotal/ {print int($2/1048576)}' /proc/meminfo)
elif command -v sysctl >/dev/null 2>&1; then m=$(sysctl -n hw.memsize 2>/dev/null | awk '{print int($1/1073741824)}'); fi
echo "X ram ${m:-}"
echo "X disk repo $(df -Pk . 2>/dev/null | awk 'NR==2 {print int($4/1048576)}')"
if [ -n "$1" ]; then echo "X disk weights $(df -Pk "$1" 2>/dev/null | awk 'NR==2 {print int($4/1048576)}')"; fi
echo "X tmp_inodes $(df -i -P /tmp 2>/dev/null | awk 'NR==2 && $4 ~ /^[0-9]+$/ {print $4}')"
m="$LAIATH_MODEL_DIR"
if [ -z "$m" ]; then echo "X model unset"
elif [ ! -d "$m" ]; then echo "X model missing $m"
elif [ -z "$(ls -A "$m" 2>/dev/null)" ]; then echo "X model empty $m"
else echo "X model ok $m"; fi
for t in cargo icpx cmake; do echo "X tool $t $(command -v $t 2>/dev/null)"; done
if [ "$(uname -s)" = Linux ]; then
  echo "X dpkg $(dpkg -l intel-opencl-icd libze-intel-gpu1 libze1 2>/dev/null | awk '/^ii/ {print $2"="$3}' | tr '\n' ' ')"
  echo "X groups $(id -nG 2>/dev/null)"
  echo "X groupdb $(id -nG "$(id -un)" 2>/dev/null)"
  if [ -r /dev/dri/renderD128 ]; then echo "X dri ok"; else echo "X dri fail"; fi
fi
case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*)
  r="${LAIATH_ONEAPI:-C:/Program Files (x86)/Intel/oneAPI}"
  if [ -f "$r/compiler/latest/bin/icpx.exe" ]; then echo "X winoneapi ok $r"; else echo "X winoneapi missing $r"; fi
  if [ -f "$r/dnnl/latest/bin/dnnl.dll" ]; then echo "X windnnl ok $r"; else echo "X windnnl missing $r"; fi
  if command -v powershell >/dev/null 2>&1; then
    echo "X wingpu $(powershell -NoProfile -Command "(Get-CimInstance Win32_VideoController).Name" 2>/dev/null | tr -d '\r' | tr '\n' ';')"
  fi ;;
esac
"""


def _sh_payload_argv(script: bytes, label: str, args=()) -> list:
    """argv that runs `script` under sh on any target, whatever shell layer the transport adds.

    The script travels as a gzip+base64 blob piped into `sh -s`, so the one command-line argument holds only
    [A-Za-z0-9+/=|. -]: no quote, `$`, backslash or parenthesis that an ssh login shell, cmd.exe or a
    list2cmdline / shlex quoting layer could reinterpret (a nested-quoted `eval "$(...)"` or a raw `sh -c
    <script>` broke on a POSIX remote reached from Windows). Arguments go into the payload as a `set --` line;
    the body runs as one `{ ...; } </dev/null` group so no command in it reads the rest of the script from stdin.
    Hazards kept from the earlier transport on a Windows (MSYS sh) target: a CRLF checkout breaks parsing, so
    ship LF bytes; a ~8.8 KB argv is mangled by MSYS command-line handling, so gzip first."""
    import shlex
    body = script.replace(b"\r\n", b"\n")
    head = ("set -- " + " ".join(shlex.quote(str(a)) for a in args)).rstrip() + "\n"
    payload = head.encode("utf-8") + b"{\n" + body + b"\n} </dev/null\n"
    b64 = base64.b64encode(gzip.compress(payload, mtime=0)).decode("ascii")
    return ["sh", "-c", "echo %s | base64 -d | gzip -dc | sh -s %s" % (b64, label)]


def _probe_argv() -> list:
    # No probe logic here; gpu_env_probe.sh is reused as is (validation_status is not import-safe: heavy module).
    return _sh_payload_argv((HERE / "gpu_env_probe.sh").read_bytes(), "gpu_env_probe.sh")


def _extra_argv(weights_dir) -> list:
    return _sh_payload_argv(EXTRA_SCRIPT.encode("utf-8"), "host_ready_extra", [weights_dir or ""])


def _item(i, status, detail, fix="") -> dict:
    return {"id": i, "status": status, "detail": detail, "fix": fix, "needed_for": NEEDED_FOR.get(i, "other")}


def parse_probe(out: str) -> dict:
    """`PROBE <name> ok|fail <detail>` lines -> {id: item}; ` | fix: ...` goes into fix."""
    items = {}
    for line in (out or "").splitlines():
        p = line.strip().split(" ", 3)
        if len(p) < 3 or p[0] != "PROBE" or p[2] not in ("ok", "fail"):
            continue
        name = p[1][5:] if p[1].startswith("host:") else p[1]
        detail, fix = (p[3] if len(p) > 3 else ""), ""
        if " | fix: " in detail:
            detail, fix = detail.split(" | fix: ", 1)
        items[name] = _item(name, p[2], detail.strip(), fix.strip() if p[2] == "fail" else "")
    return items


def parse_extra(out: str) -> dict:
    r = {"ram": None, "disk": {}, "tmp_inodes": None, "tool": {}, "dpkg": None, "groups": None, "groupdb": None,
         "dri": None, "winoneapi": None, "windnnl": None, "wingpu": None, "model": None}
    for line in (out or "").splitlines():
        if not line.startswith("X "):
            continue
        p = line[2:].rstrip("\n").split(" ", 2)
        k, rest = p[0], p[1:]
        try:
            if k == "ram" and rest and rest[0]:
                r["ram"] = int(rest[0])
            elif k == "disk" and len(rest) == 2 and rest[1].strip():
                r["disk"][rest[0]] = int(rest[1])
            elif k == "tmp_inodes" and rest and rest[0].strip():
                r["tmp_inodes"] = int(rest[0].strip())
            elif k == "tool" and rest:
                r["tool"][rest[0]] = rest[1].strip() if len(rest) > 1 else ""
            elif k in ("dpkg", "groups", "groupdb", "dri", "winoneapi", "windnnl", "wingpu", "model"):
                r[k] = " ".join(rest).strip()
        except ValueError:
            pass
    return r


def _detect_os(target) -> str:
    try:
        rc, out, _e = target.run(["uname", "-s"], timeout=30)
        if rc == 0 and out.strip():
            return out.strip().splitlines()[0]
    except Exception:
        pass
    return "Windows"


def _is_windows(os_name: str) -> bool:
    return os_name.upper().startswith(("MINGW", "MSYS", "CYGWIN", "WINDOWS"))


def _local_tool(name: str) -> bool:
    import shutil
    return shutil.which(name) is not None


def _windows_overrides(items, x, os_name) -> None:
    """Windows target: pkg-config rules do not apply; oneapi/dnnl/gpu-runtime come from the Windows extra probe."""
    new = {}
    for i in ("cmake", "dnnl"):
        new[i] = _item(i, "unknown", "check depends on pkg-config, not applicable on a %s target" % os_name)
    v = (x["winoneapi"] or "").split(" ", 1)
    if v[0] == "ok":
        new["oneapi"] = _item("oneapi", "ok", "installed under %s (PATH not checked)" % v[1].strip())
    elif v[0] == "missing":
        new["oneapi"] = _item("oneapi", "fail", "icpx.exe not found under %s (PATH not checked)" % v[1].strip(),
                              "install the oneAPI toolkit (Windows: manual); append its <component>/latest/bin dirs to PATH manually, never setvars.bat")
    v = (x["windnnl"] or "").split(" ", 1)
    if v[0] == "ok":
        new["dnnl"] = _item("dnnl", "ok", "dnnl.dll installed under %s (PATH not checked)" % v[1].strip())
    elif v[0] == "missing":
        new["dnnl"] = _item("dnnl", "fail", "dnnl.dll not found under %s (PATH not checked)" % v[1].strip(),
                            "install oneDNN with the oneAPI toolkit; append dnnl/latest/bin to PATH manually")
    if x["wingpu"] is not None:
        names = [n.strip() for n in x["wingpu"].split(";") if n.strip()]
        if any("intel" in n.lower() for n in names):
            new["gpu-runtime"] = _item("gpu-runtime", "ok", "adapters: " + "; ".join(names))
        else:
            new["gpu-runtime"] = _item("gpu-runtime", "unknown", "no Intel adapter listed: " + ("; ".join(names) or "none"))
    for k, e in enumerate(items):
        if e["id"] in new:
            items[k] = new.pop(e["id"])
    items.extend(new.values())


_MODEL_FIX = "install by hand as in docs/setup/PREFLIGHT_GUIDE.md (Linux steps 7-8) (create the model dir and ~/.config/laiath/env.sh, which exports LAIATH_MODEL_DIR; source it), then place the GGUFs the task names in it; an empty dir is reported as empty, an unset variable as not set"


def _path_items(x, weights_dir, need_gb) -> list:
    """Path items of the target box: weights-dir (only when a dir was named), model-dir."""
    out = []
    if weights_dir is not None:
        free = x["disk"].get("weights")
        if free is None:
            out.append(_item("weights-dir", "fail", "weights dir missing or unreadable: %s" % weights_dir,
                             "create the directory, or pass the folder that holds the gguf as --weights-dir"))
        elif need_gb is not None and free < need_gb:
            out.append(_item("weights-dir", "fail", "%d GB free at %s, below the %s GB the task names"
                             % (free, weights_dir, need_gb), "free disk space or name a larger volume as --weights-dir"))
        else:
            out.append(_item("weights-dir", "ok", "%d GB free at %s" % (free, weights_dir)))
    for key, item_id, var, fix, texts in (
            ("model", "model-dir", "LAIATH_MODEL_DIR", _MODEL_FIX,
             {"ok": "%s exists and is not empty", "missing": "%s is not a directory", "empty": "%s is empty"}),):
        state, _, path = (x.get(key) or "").partition(" ")
        if not state:
            out.append(_item(item_id, "unknown", "probe printed no line for %s" % item_id))
        elif state == "unset":
            out.append(_item(item_id, "fail", "%s is not set" % var, fix))
        elif state == "ok":
            out.append(_item(item_id, "ok", texts["ok"] % path))
        else:
            out.append(_item(item_id, "fail", texts.get(state, "%s: " + state) % path, fix))
    return out


def _min_free_inodes() -> int:
    raw = (os.environ.get("LAIATH_MIN_FREE_INODES") or "").strip()
    if raw:
        try:
            v = int(raw)
            if v >= 0:
                return v
        except ValueError:
            pass
    return DEFAULT_MIN_FREE_INODES


def _tmp_inode_item(x: dict) -> dict:
    """Report /tmp free inodes against LAIATH_MIN_FREE_INODES (default 200000); cleanup is a user/main action."""
    free = x.get("tmp_inodes")
    threshold = _min_free_inodes()
    if free is None:
        return _item("tmp-inodes", "unknown", "df -i /tmp returned no free-inode count")
    if free < threshold:
        return _item(
            "tmp-inodes",
            "fail",
            "%d free inodes on /tmp, below LAIATH_MIN_FREE_INODES (%d)" % (free, threshold),
            "user/main action: inspect df -i /tmp and clean up stale retained directories under /tmp "
            "(such as old /tmp/claude-* or pytest-of-* dirs), or adjust LAIATH_MIN_FREE_INODES",
        )
    return _item("tmp-inodes", "ok", "%d free inodes on /tmp (min %d)" % (free, threshold))


def build_record(target, source, os_name, probe_out, extra_out, remote, have_ssh=None, have_git=None,
                 weights_dir=None, weights_need_gb=None, skew=None) -> dict:
    # skew: None = not measured (local target, no item); (skew_s, rtt_s) = measured; str = the read failed (error text).
    spec = target.spec() if target is not None else {"kind": "unnamed", "ref": "unnamed"}
    rec = {"schema": SCHEMA,
           "target": {"os": os_name, "exec": spec.get("kind"), "ref": spec.get("ref") or "local", "source": source},
           "checked_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "items": [], "ram_gb": None, "free_disk_gb": {"repo": None, "weights_dir": None},
           "toolchain": {"cargo": "", "icpx": "", "cmake": ""},
           "submodules": {"kernel_optimizer": "unknown"}}
    items = rec["items"]
    if target is None:
        for i in EXPECTED + ["ssh", "git"]:
            items.append(_item(i, "unknown", "target box: unnamed"))
        return rec
    linux = os_name.lower().startswith("linux")
    probed = parse_probe(probe_out)
    for i in EXPECTED:
        if i in LINUX_ONLY and not linux:
            probed.pop(i, None)  # a stray probe line must not add a second (failing) row for this id
            items.append(_item(i, "unknown", "Linux-only check on a %s target" % os_name))
        elif i in probed:
            items.append(probed.pop(i))
        else:
            items.append(_item(i, "unknown", "probe printed no line for %s" % i))
    items.extend(probed.values())
    x = parse_extra(extra_out)
    if _is_windows(os_name):
        _windows_overrides(items, x, os_name)
    rec["ram_gb"] = x["ram"]
    rec["free_disk_gb"] = {"repo": x["disk"].get("repo"), "weights_dir": x["disk"].get("weights")}
    if weights_dir is None:
        del rec["free_disk_gb"]["weights_dir"]
    rec["toolchain"] = {k: x["tool"].get(k, "") for k in ("cargo", "icpx", "cmake")}
    if linux:
        v = x["dpkg"]
        need = ["intel-opencl-icd", "libze-intel-gpu1", "libze1"]
        # dpkg -l names a Multi-Arch: same package with its arch (libze1:amd64); compare the bare name.
        lost = [n for n in need if n not in [s.split("=")[0].split(":")[0] for s in (v or "").split()]]
        items.append(_item("gpu-packages", "ok", v) if v and not lost else _item(
            "gpu-packages", "fail", "missing: %s" % " ".join(lost or need),
            "the user installs by hand as in docs/setup/PREFLIGHT_GUIDE.md (Linux step 4) (apt packages intel-opencl-icd libze-intel-gpu1 libze1 libze-dev intel-ocloc clinfo)"))
        v = x["dri"]
        items.append(_item("gpu-dri", "unknown", "no /dev/dri result") if not v else
                     _item("gpu-dri", "ok", "/dev/dri/renderD128 readable") if v == "ok" else
                     _item("gpu-dri", "fail", "/dev/dri/renderD128 not readable",
                           "the user adds the account to render,video by hand as in docs/setup/PREFLIGHT_GUIDE.md (Linux step 4), then logs in again")
                     if "render" not in (x["groups"] or "").split() and "render" not in (x["groupdb"] or "").split() else
                     _item("gpu-dri", "fail", "/dev/dri/renderD128 not readable: the user is in group render in the group database but this login session predates it (pending re-login)",
                           "run each GPU command as `sg render -c '<command>'` until the user logs out and in again, and tell the user the re-login is pending"))
    else:
        for i in ("gpu-packages", "gpu-dri"):
            items.append(_item(i, "unknown", "Linux-only check on a %s target" % os_name))
    by = {e["id"]: e for e in items}
    rec["submodules"] = {"kernel_optimizer": by["kernel-optimizer"]["status"]}
    items.extend(_path_items(x, weights_dir, weights_need_gb))
    items.append(_tmp_inode_item(x))
    # ssh / git: checked on the machine running host_ready.py (the probe does not print them).
    if have_git is None:
        have_git = _local_tool("git")
    items.append(_item("git", "ok" if have_git else "fail", "git on PATH" if have_git else "git not on PATH",
                       "" if have_git else "install git"))
    if remote:
        if have_ssh is None:
            have_ssh = _local_tool("ssh")
        items.append(_item("ssh", "ok" if have_ssh else "fail", "ssh on PATH" if have_ssh else "ssh not on PATH",
                           "" if have_ssh else "install an OpenSSH client"))
    else:
        items.append(_item("ssh", "unknown", "target is not remote"))
    if skew is not None:
        if isinstance(skew, str):
            items.append(_item("clock-skew", "unknown", skew))
        else:
            s, rtt = skew
            if abs(s) > remote_guard.SKEW_WARN_S:
                items.append(_item("clock-skew", "ok", "warn: skew_s=%+.1f above %d s rtt_s=%.1f"
                                   % (s, remote_guard.SKEW_WARN_S, rtt)))
                print("host_ready: WARNING clock skew %+.1f s on %s (threshold %d s)"
                      % (s, spec.get("ref") or "local", remote_guard.SKEW_WARN_S), file=sys.stderr)
            else:
                items.append(_item("clock-skew", "ok", "skew_s=%+.1f rtt_s=%.1f" % (s, rtt)))
    return rec


def _run(target, argv, timeout, cwd):
    try:
        rc, out, err = target.run(argv, timeout=timeout, cwd=cwd)[:3]
        if rc != 0 and not (out or "").strip():
            print("host_ready: probe rc=%s: %s" % (rc, (err or "").strip()[:300]), file=sys.stderr)
        return out or ""
    except Exception as e:  # recorded, not gated: the items become unknown
        print("host_ready: run failed: %s" % e, file=sys.stderr)
        return ""


# What a failed item of each needed_for tag blocks. The record is never a gate (exit 0): S0 to S4 run whatever it holds, so the
# verdict names the first work that needs the failed capability instead of leaving the agent to guess.
BLOCKS = {
    "platform-measure": "S1 platform profile (platform_measure.py)",
    "build": "building laiath on this box (S8 implement, S9 validate)",
    "run": "running on the GPU (S9 validate, perf measurement)",
    "model": "model files for S2 intake and S9 validate",
    "weights": "weights placement (S2 intake)",
    "download": "downloads (S2 intake from a url)",
}


def verdict_line(rec) -> str:
    """One line: which stages the failed checks block, or that none is blocked. Pure function of the record."""
    groups = {}
    for i in rec.get("items", []):
        if i.get("status") == "fail":
            groups.setdefault(i.get("needed_for") or "other", []).append(i["id"])
    if not groups:
        return "verdict: no check failed; no stage is blocked by this box"
    parts = ["%s (%s) blocks %s" % (k, ",".join(v), BLOCKS.get(k, "work that needs it")) for k, v in sorted(groups.items())]
    return ("verdict: S0b is satisfied (the record is never a gate); failed checks: " + "; ".join(parts)
            + "; run the blocked stage on another box (--exec remote:<ref>) or name one")


def _is_pr_review(task_dir) -> bool:
    try:
        import task_types
        return task_types.pipeline(task_types.task_type(task_dir)) == "pr-review"
    except Exception:
        return False


def _probe_record(target, source, args) -> dict:
    cwd = args.repo_dir or (str(HERE.parent.parent) if target.is_local else None)
    os_name = _detect_os(target)
    probe_out = _run(target, _probe_argv(), 180, cwd)
    extra_out = _run(target, _extra_argv(args.weights_dir), 60, cwd)
    skew = None
    if not target.is_local:
        try:
            skew = remote_guard.clock_skew(lambda c: target.run(["bash", "-c", c], timeout=30)[:2])
            if skew is None:
                skew = "clock read failed (no usable remote date output or ssh rc 255)"
        except Exception as e:  # recorded as unknown, never a gate
            skew = "clock read failed: %s" % e
    return build_record(target, source, os_name, probe_out, extra_out, not target.is_local,
                        weights_dir=args.weights_dir, weights_need_gb=args.weights_need_gb, skew=skew)


def _api_present() -> bool:
    rel = HERE.parent.parent / "laiath" / "target" / "release"
    return (rel / "laiath-api.exe").exists() or (rel / "laiath-api").exists()


def _local_capable(rec) -> tuple:
    """(capable, evidence): cargo present AND (gpu-runtime ok OR a built laiath-api binary)."""
    st = {i["id"]: i["status"] for i in rec["items"]}
    cargo = (rec.get("toolchain") or {}).get("cargo") or ""
    cargo_ok = st.get("cargo") == "ok" or bool(cargo)
    api = _api_present()
    gpu = st.get("gpu-runtime", "unknown")
    ev = "cargo=%s; gpu=%s; laiath-api=%s" % ("ok" if cargo_ok else st.get("cargo", "unknown"), gpu,
                                              "present" if api else "absent")
    if cargo_ok and (gpu == "ok" or api):
        return True, ev
    return False, ev


def _prior_ok_count(path):
    """Passed-item count of an existing host-ready.json, None when absent or unreadable."""
    try:
        old = json.loads(Path(path).read_text(encoding="utf-8"))
        return sum(1 for i in old["items"] if i.get("status") == "ok")
    except (OSError, ValueError, KeyError, TypeError):
        return None


def cmd_check(args) -> int:
    task_dir = Path(args.task)
    if not task_dir.is_dir():
        print("host_ready: task dir not found: %s" % task_dir, file=sys.stderr)
        return 2
    default_msg = None
    rejected = None
    if args.exec:
        s = args.exec.strip()
        target = make_target(s) if s == "local" or s.startswith(("remote:", "{")) else from_gpu_exec(s)
        source = "--exec"
    else:
        target, source = resolve_target(task_dir)
    rec = None
    if target is None and not args.exec and _is_pr_review(task_dir):
        # pr-review only (user decision Q2): nothing names a box -> try this box before asking.
        target = make_target("local")
        rec = _probe_record(target, "--exec", args)
        ok, evidence = _local_capable(rec)
        if ok:
            rec["target"]["source"] = "default-local: " + evidence
            default_msg = "host_ready: default target local (%s)" % evidence
        else:
            target, rec = None, None
            rejected = evidence
            default_msg = "host_ready: local box not capable (%s); target unnamed" % evidence
    if rec is None and target is None:
        rec = build_record(None, source, "unknown", "", "", False)
        if rejected:
            rec["target"]["default_local_rejected"] = rejected
    elif rec is None:
        rec = _probe_record(target, source, args)
    prior_ok = _prior_ok_count(task_dir / "host-ready.json")
    try:
        (task_dir / "host-ready.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8", newline="\n")
    except OSError as e:
        print("host_ready: cannot write host-ready.json: %s" % e, file=sys.stderr)
        return 2
    bad = [i["id"] for i in rec["items"] if i["status"] == "fail"]
    now_ok = sum(1 for i in rec["items"] if i["status"] == "ok")
    if prior_ok is not None and now_ok < prior_ok:
        print("host_ready: WARNING this run passes %d items, the record it replaced passed %d: a re-run overwrites the earlier "
              "record; if the earlier one was the better result, restore it before continuing" % (now_ok, prior_ok),
              file=sys.stderr)
    if default_msg:
        print(default_msg)
    if target is None:
        print("host_ready: WARNING no target box named: nothing was checked, every item is unknown, and the S0b stage gate "
              "rejects this record; re-run with --exec <local|remote:<ref>|wrapper>", file=sys.stderr)
        print("host_ready: wrote %s (checked: nothing, no target)" % (task_dir / "host-ready.json"))
    else:
        print("host_ready: wrote %s (fail: %s)" % (task_dir / "host-ready.json", ",".join(bad) or "none"))
        print("host_ready: " + verdict_line(rec))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--task", required=True)
    c.add_argument("--exec", default=None)
    c.add_argument("--weights-dir", default=None)
    c.add_argument("--weights-need-gb", type=int, default=None)
    c.add_argument("--repo-dir", default=None)
    return cmd_check(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
