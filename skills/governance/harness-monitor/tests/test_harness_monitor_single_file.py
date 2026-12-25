# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""render_static --single-file: one html, vendor + files wrappers inlined, no sibling files (WP-MON-FINAL)."""
import json
import re
import sys
import uuid
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent / 'scripts'
sys.path.insert(0, str(SCRIPTS))
import render_static  # noqa: E402

REPO = HERE.parents[3]
MARK = 'SINGLE-FILE-MARK-91c2'


def _tmp():
    d = REPO / '.laiath' / 'tmp' / 'run' / ('single-file-' + uuid.uuid4().hex[:8])
    d.mkdir(parents=True)
    return d


def _fixture(d):
    snap = d / 'in' / 'snapshot.json'
    snap.parent.mkdir()
    snap.write_text(json.dumps({'problems': [], 'note': MARK}), encoding='utf-8')
    files = d / 'in' / 'files'
    (files / 'current').mkdir(parents=True)
    (files / 'current' / 'a.md').write_text('hello </script> FILE-BODY-55', encoding='utf-8')
    return snap, files


def test_single_file_only_html_and_inlined():
    d = _tmp()
    snap, files = _fixture(d)
    out = d / 'out' / 'index.html'
    assert render_static.main(['--snapshot', str(snap), '--out', str(out), '--files-dir', str(files),
                               '--single-file']) == 0
    assert [p.name for p in out.parent.iterdir()] == ['index.html']
    assert not list(files.rglob('*.js'))  # no wrapper written next to the source files
    html = out.read_text(encoding='utf-8')
    assert not re.search(r'(src|href)="vendor/', html)
    assert MARK in html
    marked = (render_static.VENDOR / 'marked.umd.js').read_text(encoding='utf-8')
    assert marked[:200].replace('</', '<\\/') in html or marked[:200] in html or json.dumps(marked[:200])[1:-1] in html
    assert 'FILE-BODY-55' in html and 'window.__bundleVendor' in html
    # an embedded `</script>` must not close the data script early
    assert 'hello </script> FILE-BODY-55' not in html


def test_default_mode_unchanged():
    d = _tmp()
    snap, files = _fixture(d)
    out = d / 'out' / 'index.html'
    assert render_static.main(['--snapshot', str(snap), '--out', str(out), '--files-dir', str(files)]) == 0
    assert (out.parent / 'vendor').is_dir()
    assert 'window.__bundleVendor=' not in out.read_text(encoding='utf-8')


def test_missing_anchor_fails_loudly(monkeypatch):
    d = _tmp()
    snap, _ = _fixture(d)
    idx = d / 'index.html'
    idx.write_text(render_static.INDEX.read_text(encoding='utf-8').replace("l.href='vendor/diff2html.min.css';", ''),
                   encoding='utf-8')
    monkeypatch.setattr(render_static, 'INDEX', idx)
    with pytest.raises(SystemExit) as e:
        render_static.main(['--snapshot', str(snap), '--out', str(d / 'out' / 'index.html'), '--single-file'])
    assert 'diff2html css' in str(e.value)
    assert not (d / 'out' / 'index.html').exists()


# --- reference guard: a future feature cannot silently miss the single-file page ---------------------------------
LIVE_ONLY = ('poll',)  # functions that run only on the live page (boot block calls poll() solely in the else branch)
_FIX = ('embed it (vendor glob / snapshot), or add a SINGLE_PATCHES row in render_static.py, or add a staticMode '
        'branch')


def _guard_problems(index_text, single_text):
    """Reference problems of a page and its single-file output; [] when the single file stays complete."""
    out = []
    m = re.search(r'window\.__bundleVendor=(\{.*?\});</script>', single_text, re.S)
    bundle = json.loads(m.group(1)) if m else {}
    # (a) every vendor/<name> literal or src/href value of the page is a key of the embedded bundle
    refs = set(re.findall(r'''['"]vendor/([^'"]+)['"]''', index_text))
    for ref in sorted(refs):
        if 'vendor/' + ref not in bundle:
            out.append(f"vendor/{ref} is not in window.__bundleVendor: {_FIX}")
    # (b) every script/link element created in the single-file page reads the bundle (bundle data itself excluded)
    page = re.sub(r'<script id="bundle-vendor">.*?</script>', '', single_text, flags=re.S)
    for m in re.finditer(r'''createElement\(\s*['"](script|link)['"]\s*\)''', page):
        if '__bundleVendor' not in page[m.end():m.end() + 400]:
            out.append(f"createElement('{m.group(1)}') near char {m.start()} does not load from __bundleVendor: {_FIX}")
    # (c) every live call sits in a function that mentions staticMode first, except the LIVE_ONLY functions
    funcs = [(f.start(), f.group(1)) for f in re.finditer(r'\bfunction\s+(\w+)\s*\(', index_text)]
    for c in re.finditer(r'(?<![\w.])fetch\(|new\s+EventSource\(|new\s+WebSocket\(|XMLHttpRequest', index_text):
        owner = [f for f in funcs if f[0] < c.start()]
        start, name = owner[-1] if owner else (0, '<top level>')
        if name in LIVE_ONLY:
            continue
        if 'staticMode' not in index_text[start:c.start()]:
            out.append(f"live call {c.group(0)} in {name}() has no staticMode branch: {_FIX}")
    boot = re.search(r'if\(raw\)\{\s*staticMode=true;.*?\}else\{\s*poll\(\);\s*\}', index_text, re.S)
    calls = re.findall(r'(?<!function )(?<![\w])poll\(\)', index_text)
    if not boot or len(calls) != 1:
        out.append("poll() is called outside the else branch of the staticMode boot block, so LIVE_ONLY is invalid: "
                   "guard the call with staticMode or drop poll from LIVE_ONLY")
    return out


def test_single_file_reference_guard():
    index = render_static.INDEX.read_text(encoding='utf-8')
    single = render_static.make_single_file(index)
    assert _guard_problems(index, single) == []


@pytest.mark.parametrize('label,old,new,needle', [
    ('vendor literal', 'function poll(){', "var xf='vendor/x.woff';\nfunction poll(){", 'vendor/x.woff'),
    ('new loader', 'function poll(){',
     "var xs=document.createElement('script');xs.src='extra.js';document.head.appendChild(xs);\nfunction poll(){",
     "createElement('script')"),
    ('live call', 'function poll(){', "function f(){fetch('api/x')}\nfunction poll(){", 'in f()'),
])
def test_single_file_reference_guard_catches(label, old, new, needle):
    index = render_static.INDEX.read_text(encoding='utf-8')
    assert index.count(old) == 1
    mutated = index.replace(old, new)
    problems = _guard_problems(mutated, render_static.make_single_file(mutated))
    assert any(needle in p for p in problems), (label, problems)
