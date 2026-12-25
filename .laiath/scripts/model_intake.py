#!/usr/bin/env python
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Model intake (C-16): `model_intake.py <input> --task-dir <d> [--gguf <f>] [--converter-cmd "<cmd {src} {out}>"]`.

<input> is a local .gguf, a directory holding one GGUF (first shard when sharded), a GGUF download url, or an HF
source (dir or url, safetensors). No converter is
built here: an HF source needs a user-supplied `--gguf <converted>` or `--converter-cmd`, else exit 3.
Writes `<d>/intake.json {form, source, gguf_path, converted, converter_cmd, sha256}` last (tmp + rename);
any failure removes the partial .gguf and leaves no intake.json.
Exit: 0 ok, 2 failure, 3 `no GGUF: pass --gguf ... or --converter-cmd ...`.

A paper-only request: `<input>` may be an arXiv url (`https://arxiv.org/abs/<id>` or `/pdf/<id>`). The PDF is fetched into
`<d>/paper/<id>.pdf`, its text is extracted when `pypdf` is importable (`.venv/bin/python`), and every Hugging Face or GitHub link
found (PDF link annotations first, then the text, then the raw bytes) is written to `<d>/paper-intake.json
{form: paper, source, arxiv_id, pdf_path, sha256, candidates: [{kind, url, via}]}`. It is NOT `intake.json`, because that
file marks the task as a GGUF task (scope_validate.gguf_task); run intake again on a chosen candidate (an HF url) once one is picked.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path

NO_CONVERTER_MSG = (
    "no GGUF: pass --gguf <local .gguf file> (a download from an outside host needs the "
    "user's authorization: record it with decide.py record --escalate), "
    "or --converter-cmd <cmd>"
)
INTAKE_FILE = "intake.json"
MODEL_DIR = "model"


class IntakeError(Exception):
    def __init__(self, msg: str, code: int = 2):
        super().__init__(msg)
        self.code = code


def is_url(s: str) -> bool:
    return urllib.parse.urlparse(s).scheme in ("http", "https")


def is_gguf_source(s: str) -> bool:
    path = urllib.parse.urlparse(s).path if is_url(s) else s
    return path.lower().endswith(".gguf")


ARXIV_RE = re.compile(r"^https?://(?:www\.)?arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})(?:v\d+)?(?:\.pdf)?/?$")
LINK_RE = re.compile(r"https?://(?:www\.)?(?:huggingface\.co|github\.com)/[A-Za-z0-9_.\-]+(?:/[A-Za-z0-9_.\-]+)*")
PAPER_FILE = "paper-intake.json"


def arxiv_id(s: str):
    m = ARXIV_RE.match(s.strip())
    return m.group(1) if m else None


def _link_kind(url: str) -> str:
    return "hf" if "huggingface.co" in url else "github"


def paper_links(pdf: Path):
    """(text or None, [(url, via)]) of the PDF: link annotations and text through pypdf when importable, else raw-byte `/URI (..)` strings."""
    found, text = [], None
    try:
        import pypdf  # noqa: PLC0415 (optional; the harness venv carries it)
        reader = pypdf.PdfReader(str(pdf))
        parts = []
        for page in reader.pages:
            parts.append(page.extract_text() or "")
            for ann in page.get("/Annots") or []:
                a = ann.get_object().get("/A")
                uri = a.get_object().get("/URI") if a is not None else None
                if uri and LINK_RE.match(str(uri)):
                    found.append((str(uri), "annotation"))
        text = "\n".join(parts)
        found += [(m.group(0), "text") for m in LINK_RE.finditer(text)]
    except ImportError:
        pass
    except Exception:  # noqa: BLE001 - a PDF pypdf cannot parse still has its raw URI strings
        pass
    raw = pdf.read_bytes().decode("latin-1")
    found += [(m.group(0), "raw") for m in LINK_RE.finditer(raw)]
    return text, found


def paper_intake(input_: str, task_dir, fetcher=None) -> dict:
    """Fetch the arXiv paper, list its HF and GitHub links in <task_dir>/paper-intake.json; IntakeError(2) on any failure."""
    aid = arxiv_id(input_)
    if aid is None:
        raise IntakeError(f"not an arXiv url: {input_}")
    task_dir = Path(task_dir)
    pdir = task_dir / "paper"
    pdir.mkdir(parents=True, exist_ok=True)
    pdf = pdir / f"{aid}.pdf"
    cleanup = [pdf, pdir / f"{aid}.txt", task_dir / (PAPER_FILE + ".tmp")]
    try:
        try:
            data = (fetcher or default_fetcher)(f"https://arxiv.org/pdf/{aid}")
        except Exception as e:  # noqa: BLE001
            raise IntakeError(f"fetch failed: {e}")
        if not data.startswith(b"%PDF"):
            raise IntakeError(f"arxiv.org/pdf/{aid} did not return a PDF")
        pdf.write_bytes(data)
        text, found = paper_links(pdf)
        if text is not None:
            (pdir / f"{aid}.txt").write_text(text, encoding="utf-8")
        seen, cands = set(), []
        for url, via in found:
            url = url.rstrip(".,;)")
            if url not in seen:
                seen.add(url)
                cands.append({"kind": _link_kind(url), "url": url, "via": via})
        rec = {"form": "paper", "source": input_, "arxiv_id": aid, "pdf_path": str(pdf),
               "text_path": str(pdir / f"{aid}.txt") if text is not None else None,
               "sha256": sha256_file(pdf), "candidates": cands}
        tmp = task_dir / (PAPER_FILE + ".tmp")
        tmp.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, task_dir / PAPER_FILE)
        return rec
    except BaseException:
        for p in cleanup:
            try:
                Path(p).unlink()
            except OSError:
                pass
        raise


def default_fetcher(url: str) -> bytes:
    scheme = urllib.parse.urlsplit(url).scheme.lower()
    if scheme != "https":
        raise IntakeError(f"refusing to fetch {url.split('?')[0]!r}: scheme {scheme or 'none'!r} is not https")
    from common.secure_url import InsecureRedirect, SecureRedirectHandler

    class _HttpsOnlyRedirect(SecureRedirectHandler):
        https_only = True  # a redirect to http:// is refused even to loopback

    opener = urllib.request.build_opener(_HttpsOnlyRedirect())
    try:
        with opener.open(url, timeout=600) as r:  # noqa: S310 (user-supplied url)
            return r.read()
    except InsecureRedirect as e:
        raise IntakeError(f"refusing to fetch {url.split('?')[0]!r}: {e.reason}") from None


def default_runner(cmd: list) -> int:
    return subprocess.run(cmd, check=False).returncode


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _require_gguf(p: Path) -> None:
    if not p.is_file():
        raise IntakeError(f"gguf not found: {p}")
    with open(p, "rb") as f:
        if f.read(4) != b"GGUF":
            raise IntakeError(f"not a GGUF file (bad magic): {p}")


def pick_gguf(d) -> Path | None:
    """The model GGUF inside directory `d`: `mmproj-*.gguf` excluded; a `*-00001-of-*.gguf` wins; else exactly
    one `*.gguf`. None when the directory holds no candidate; IntakeError(2) naming the candidates when it is
    ambiguous (several non-sharded files, or only non-first shards)."""
    cands = sorted(p for p in Path(d).glob("*.gguf") if p.is_file() and not p.name.lower().startswith("mmproj-"))
    if not cands:
        return None
    firsts = [p for p in cands if "-00001-of-" in p.name]
    if len(firsts) == 1:
        return firsts[0]
    if len(cands) == 1 and not firsts:
        return cands[0]
    raise IntakeError(f"ambiguous gguf in directory {d}: " + ", ".join(p.name for p in cands))


def _run(input_: str, task_dir: Path, gguf, converter_cmd, fetcher, runner, cleanup: list) -> dict:
    model_dir = task_dir / MODEL_DIR
    dir_gguf = pick_gguf(input_) if not is_url(input_) and Path(input_).is_dir() else None
    if dir_gguf is not None:
        gpath, converted, form, cmd_used = dir_gguf, False, "gguf", None
    elif is_gguf_source(input_):
        if is_url(input_):
            model_dir.mkdir(parents=True, exist_ok=True)
            out = model_dir / (Path(urllib.parse.urlparse(input_).path).name or "model.gguf")
            cleanup.append(out)
            try:
                data = fetcher(input_)
            except Exception as e:  # noqa: BLE001 - any fetcher failure is an intake failure
                raise IntakeError(f"fetch failed: {e}")
            tmp = out.with_name(out.name + ".part")
            cleanup.append(tmp)
            tmp.write_bytes(data)
            os.replace(tmp, out)
            gpath, converted = out, False
        else:
            gpath, converted = Path(input_), False
        form, cmd_used = "gguf", None
    else:
        form = "hf"
        if gguf:
            gpath, converted, cmd_used = Path(gguf), False, None
        elif converter_cmd:
            model_dir.mkdir(parents=True, exist_ok=True)
            out = model_dir / "converted.gguf"
            cleanup.append(out)
            try:
                parts = [p.replace("{src}", input_).replace("{out}", str(out))
                         for p in shlex.split(converter_cmd, posix=True)]
            except ValueError as e:
                raise IntakeError(f"bad --converter-cmd: {e}")
            try:
                rc = runner(parts)
            except Exception as e:  # noqa: BLE001
                raise IntakeError(f"converter failed to run: {e}")
            if rc != 0:
                raise IntakeError(f"converter exited {rc}")
            gpath, converted, cmd_used = out, True, converter_cmd
        else:
            raise IntakeError(NO_CONVERTER_MSG, 3)
    _require_gguf(gpath)
    return {"form": form, "source": input_, "gguf_path": str(gpath), "converted": converted,
            "converter_cmd": cmd_used, "sha256": sha256_file(gpath)}


def run_intake(input_: str, task_dir, gguf=None, converter_cmd=None, fetcher=None, runner=None) -> dict:
    """Return the intake record after writing intake.json; raise IntakeError (no intake.json, partial files removed)."""
    task_dir = Path(task_dir)
    task_dir.mkdir(parents=True, exist_ok=True)
    cleanup: list = []
    try:
        rec = _run(input_, task_dir, gguf, converter_cmd, fetcher or default_fetcher,
                   runner or default_runner, cleanup)
        final = task_dir / INTAKE_FILE
        tmp = task_dir / (INTAKE_FILE + ".tmp")
        cleanup.append(tmp)
        tmp.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, final)
        return rec
    except BaseException:
        for p in cleanup:
            try:
                Path(p).unlink()
            except OSError:
                pass
        try:
            (task_dir / INTAKE_FILE).unlink()
        except OSError:
            pass
        raise


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input")
    ap.add_argument("--task-dir", required=True)
    ap.add_argument("--gguf")
    ap.add_argument("--converter-cmd")
    a = ap.parse_args(argv)
    try:
        if arxiv_id(a.input):
            rec = paper_intake(a.input, a.task_dir)
            print(f"INTAKE form=paper arxiv={rec['arxiv_id']} candidates={len(rec['candidates'])} sha256={rec['sha256']}")
            for c in rec["candidates"]:
                print(f"  candidate {c['kind']} {c['url']} (via {c['via']})")
            print("  next: pick one candidate and run intake on it (HF url or GGUF); paper-intake.json is not intake.json")
            return 0
        rec = run_intake(a.input, a.task_dir, a.gguf, a.converter_cmd)
    except IntakeError as e:
        print(f"INTAKE-FAIL {e}", file=sys.stderr)
        return e.code
    print(f"INTAKE form={rec['form']} converted={str(rec['converted']).lower()} sha256={rec['sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
