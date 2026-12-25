# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Render the final monitor page (embedded snapshot). Stdlib only."""
import argparse
import json
import shutil
import sys
from pathlib import Path

INDEX = Path(__file__).resolve().parent / 'static' / 'index.html'
EMPTY = '<script id="snapshot" type="application/json"></script>'
VENDOR = INDEX.parent / 'vendor'
WRAP_MAX = 2 * 1024 * 1024  # a stored file larger than this gets no .js wrapper (the page shows "not embedded")


def render_snapshot(snapshot_path):
    text = INDEX.read_text(encoding='utf-8')
    snap = json.loads(Path(snapshot_path).read_text(encoding='utf-8'))
    hist = {}
    ids = {p.get('id') for p in snap.get('problems') or [] if isinstance(p, dict)}
    for f in sorted((Path(snapshot_path).parent / 'graph-history').glob('*.json')):
        if f.stem not in ids:
            continue
        try:
            hist[f.stem] = json.loads(f.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            pass
    if hist:
        snap['graph_history'] = hist
    data = json.dumps(snap, ensure_ascii=False)
    data = data.replace('</', '<\\/')
    if EMPTY not in text:
        raise SystemExit('index.html has no empty snapshot script element')
    return text.replace(EMPTY, '<script id="snapshot" type="application/json">' + data + '</script>', 1)


def copy_vendor(out_dir):
    """Copy static/vendor/* to <out_dir>/vendor/ so the final page's relative vendor/ URLs resolve; no source dir = no-op."""
    if not VENDOR.is_dir():
        return
    dest = Path(out_dir) / 'vendor'
    dest.mkdir(parents=True, exist_ok=True)
    for f in sorted(VENDOR.iterdir()):
        if f.is_file():
            shutil.copyfile(f, dest / f.name)


def iter_file_wrappers(files_dir):
    """Yield (rel path of the wrapper under `files_dir`, wrapper text) for every UTF-8 text file of 2 MB or less
    under `files_dir` (not index.json): window.__monFile&&window.__monFile(<key>,<text>); the key is "files/" + the
    posix path under `files_dir`, which is byte-equal to the snapshot href. A page that cannot fetch (a strict CSP,
    a file:// page) loads text through these."""
    root = Path(files_dir)
    if not root.is_dir():
        return
    for f in sorted(p for p in root.rglob('*') if p.is_file()):
        rel = f.relative_to(root)
        if rel.as_posix() == 'index.json':
            continue
        if f.suffix == '.js' and f.with_suffix('').is_file():  # a wrapper from an earlier run
            continue
        try:
            if f.stat().st_size > WRAP_MAX:
                continue
            data = f.read_bytes()
            if b'\x00' in data[:8192]:
                continue
            text = data.decode('utf-8')
        except (OSError, UnicodeDecodeError):
            continue
        key = 'files/' + rel.as_posix()
        yield rel.as_posix() + '.js', ('window.__monFile&&window.__monFile(%s,%s);' % (
            json.dumps(key, ensure_ascii=True), json.dumps(text, ensure_ascii=True)))


def write_file_wrappers(files_dir):
    """Write each wrapper of iter_file_wrappers next to its file."""
    root = Path(files_dir)
    for rel, body in iter_file_wrappers(files_dir):
        (root / rel).write_text(body, encoding='utf-8')


# single-file mode: anchors in static/index.html that load a sibling file; each must occur exactly once.
_LOAD_JS = ("var t=(window.__bundleVendor||{})[%s];"
            "if(t==null){setTimeout(s.onerror,0);return;}"
            "s.textContent=t;document.head.appendChild(s);setTimeout(s.onload,0);")
SINGLE_PATCHES = (
    ('artJs vendor script', "s.src=u;document.head.appendChild(s);", _LOAD_JS % 'u'),
    ('ensureVendor diff2html css',
     "var l=document.createElement('link');l.rel='stylesheet';l.href='vendor/diff2html.min.css';document.head.appendChild(l);",
     "var l=document.createElement('style');l.textContent=(window.__bundleVendor||{})['vendor/diff2html.min.css']||'';"
     "document.head.appendChild(l);"),
    ('loadText file wrapper', "s.src=href+'.js';document.head.appendChild(s);", _LOAD_JS % "href+'.js'"),
)


def make_single_file(page, files_dir=None):
    """Inline every vendor js/css and the files wrappers into `page` (loaders read window.__bundleVendor).
    Raises SystemExit naming the anchor when one is not found exactly once."""
    for label, old, new in SINGLE_PATCHES:
        if page.count(old) != 1:
            raise SystemExit('single-file: index.html anchor not found exactly once: ' + label)
        page = page.replace(old, new)
    bundle = {}
    if VENDOR.is_dir():
        for f in sorted(VENDOR.iterdir()):
            if f.is_file() and f.suffix in ('.js', '.css'):
                bundle['vendor/' + f.name] = f.read_text(encoding='utf-8')
    if files_dir:
        for rel, body in iter_file_wrappers(files_dir):
            bundle[rel] = body
    data = json.dumps(bundle, ensure_ascii=True).replace('</', '<\\/')
    tag = '<script id="bundle-vendor">window.__bundleVendor=' + data + ';</script>'
    if EMPTY not in page and '<script id="snapshot"' not in page:
        raise SystemExit('single-file: index.html anchor not found: snapshot script element')
    i = page.index('<script id="snapshot"')
    return page[:i] + tag + page[i:]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--snapshot', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--files-dir')
    ap.add_argument('--single-file', action='store_true', dest='single_file')
    a = ap.parse_args(argv)
    page = render_snapshot(a.snapshot)
    if a.single_file:
        page = make_single_file(page, a.files_dir)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding='utf-8')
    if not a.single_file:
        copy_vendor(out.parent)
        if a.files_dir:
            write_file_wrappers(a.files_dir)
    return 0


if __name__ == '__main__':
    sys.exit(main())
