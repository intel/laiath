# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""R9 PR line counter (task 11-06-harness-monitor-local-llm WP5, V07): pr_lines.count / for_path (plan C-PR) and the `pr`
key of collect.build_snapshot. `llm_backend.server_load` is stubbed in every snapshot test: no socket opens.
Names start `test_prlines_`.

Hand counts of tests/fixtures/pr_sample.diff (8 files; per file total/effective/tests/comments/blank/deleted):
  src/mod.py        12 / 4 / 0 / 5 / 3 / 1   source, `#` comments, a docstring block, blanks, one deleted line
  tests/test_x.py    5 / 0 / 5 / 0 / 0 / 0   test path: every added line is a test line (blank and comment included)
  src/lib.rs        17 / 9 / 6 / 1 / 1 / 0   hunk 1 holds a `#[cfg(test)] mod t {...}` region (6 test lines) plus 4
                                             production lines; hunk 2 adds 5 production lines (new hunk, region reset)
  src/other.rs       3 / 0 / 3 / 0 / 0 / 0   the `@@` context names `mod tests {`: the hunk is test code
  README.md          4 / 3 / 0 / 0 / 1 / 0   no rule for the extension: non-blank lines are effective (`+++ plus` is content)
  img/logo.png       binary patch: counted as a binary file, no lines
  img/a.bin          `Binary files ... differ`: counted as a binary file, no lines
  old.txt            0 added, 3 deleted (one of them `--- dashes` is content, not a header)
Totals: total 41, effective 16, tests 14, comments 6, blank 5, deleted 4, files 8, binary_files 2.
"""
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
HM = HERE.parent / 'scripts'
sys.path.insert(0, str(HM))
sys.path.insert(0, str(HERE))
import collect  # noqa: E402
import harness_sim  # noqa: E402
import llm_backend  # noqa: E402
import pr_lines  # noqa: E402

FIXTURE = HERE / 'fixtures' / 'pr_sample.diff'
BASE_URL = 'http://h.example:8123'
STUB_OK = {'state': 'ok', 'reason': None, 'url': BASE_URL + '/metrics', 'sampled_at': 1.0, 'elapsed_ms': 3,
           'running': 0, 'waiting': 0, 'kv_pct': 1.0, 'gen_tps': 1.0}
KEYS = ('total', 'effective', 'code', 'other', 'tests', 'comments', 'blank', 'deleted', 'files', 'binary_files')
EXPECT = dict(total=41, effective=16, code=13, other=3, tests=14, comments=6, blank=5, deleted=4, files=8, binary_files=2)
PER_FILE = {  # path -> (total, effective, tests, comments, blank, deleted)
    'src/mod.py': (12, 4, 0, 5, 3, 1), 'tests/test_x.py': (5, 0, 5, 0, 0, 0), 'src/lib.rs': (17, 9, 6, 1, 1, 0),
    'src/other.rs': (3, 0, 3, 0, 0, 0), 'README.md': (4, 3, 0, 0, 1, 0), 'img/logo.png': (0, 0, 0, 0, 0, 0),
    'img/a.bin': (0, 0, 0, 0, 0, 0), 'old.txt': (0, 0, 0, 0, 0, 3)}


def _stub(monkeypatch):
    monkeypatch.setattr(llm_backend, 'server_load', lambda base_url, now, *a, **kw: dict(STUB_OK))


def _ctx(sim, flush=True):
    if flush:
        sim.flush()
    import server
    ctx = collect.load_ctx(server.parse_args(['--once', '--out', str(sim.root / 'out'), *sim.args()]))
    assert ctx.mode == 'live'
    return ctx


def _diff(path, *hunks):
    """Build one-file diff bytes; each hunk is (context text, [content lines with their +/-/space tag])."""
    out = [f'diff --git a/{path} b/{path}', 'index 1111111..2222222 100644', f'--- a/{path}', f'+++ b/{path}']
    for ctx, lines in hunks:
        out.append(f'@@ -1,1 +1,{len(lines)} @@ {ctx}')
        out.extend(lines)
    return ('\n'.join(out) + '\n').encode()


def _sum(c):
    assert c['total'] == c['effective'] + c['tests'] + c['comments'] + c['blank'], c
    assert c['effective'] == c['code'] + c['other'], c
    return c


def _segments():
    text = FIXTURE.read_text(encoding='utf-8')
    return {s.split('\n', 1)[0].split(' b/')[-1]: 'diff --git ' + s for s in text.split('diff --git ')[1:]}


def test_prlines_counts_fixture():
    rules = pr_lines.load_rules()
    assert pr_lines.load_rules() is rules  # cached
    assert {'test_path_globs', 'by_ext', 'test_region', 'test_hunk_context'} <= set(rules)
    c = _sum(pr_lines.count(FIXTURE.read_bytes(), rules))
    assert c == EXPECT, c
    segs = _segments()
    assert set(segs) == set(PER_FILE)
    got = {}
    for path, seg in segs.items():
        f = _sum(pr_lines.count(seg.encode(), rules))
        got[path] = (f['total'], f['effective'], f['tests'], f['comments'], f['blank'], f['deleted'])
    assert got == PER_FILE, got
    md = pr_lines.count(segs['README.md'].encode(), rules)
    assert md['effective'] == md['total'] - md['blank'] == 3 and md['tests'] == md['comments'] == 0  # md lines are effective
    assert (md['code'], md['other']) == (0, 3), md  # .md is not code
    assert sum(got[p][0] for p in got) == EXPECT['total']


def test_prlines_rust_inline_test_region():
    rules = pr_lines.load_rules()
    prod = [f'+fn p{i}() {{}}' for i in range(1, 6)]
    # (a) hunk 1 adds a closed `#[cfg(test)] mod t {...}`; a later hunk of the same file adds 5 production lines
    a = pr_lines.count(_diff('a.rs', ('fn x() {', ['+#[cfg(test)]', '+mod t {', '+    fn y() {}', '+}']),
                             ('fn z() {', [' ctx'] + prod)), rules)
    assert (a['tests'], a['effective'], a['total']) == (4, 5, 9), a
    # (a2) the region is still open at the end of hunk 1: the next hunk resets it
    a2 = pr_lines.count(_diff('a.rs', ('fn x() {', ['+#[cfg(test)]', '+mod t {', '+    fn y() {}']),
                              ('fn z() {', [' ctx'] + prod)), rules)
    assert (a2['tests'], a2['effective']) == (3, 5), a2
    # (b) `#[cfg(test)] fn helper() {}` then production lines in the same hunk: only the item is test code
    b = pr_lines.count(_diff('b.rs', ('', ['+#[cfg(test)]', '+fn helper() {}', '+fn prod1() {}', '+fn prod2() {}'])), rules)
    assert (b['tests'], b['effective']) == (2, 2), b
    # (b2) an `end_stmt` at depth 0 before any open ends the region too
    b2 = pr_lines.count(_diff('b.rs', ('', ['+#[cfg(test)]', '+use foo::bar;', '+fn prod() {}'])), rules)
    assert (b2['tests'], b2['effective']) == (2, 1), b2
    # a region started on a context line covers the added lines that follow it
    c = pr_lines.count(_diff('c.rs', ('', [' #[cfg(test)]', ' mod t {', '+    fn added() {}', ' }', '+fn prod() {}'])), rules)
    assert (c['tests'], c['effective']) == (1, 1), c
    # the `mod tests` hunk context makes the whole hunk test code (fixture file src/other.rs)
    assert pr_lines.count(_segments()['src/other.rs'].encode(), rules)['tests'] == 3
    # accepted risk (plan.md Accepted risks): a hunk inside an existing test module whose context does not name it is
    # counted effective; asserted so that a change of behaviour is seen
    risk = pr_lines.count(_diff('d.rs', ('fn it() {', [' ctx', '+    assert!(true);'])), rules)
    assert (risk['tests'], risk['effective']) == (0, 1), risk
    # python hunk context rule
    py = pr_lines.count(_diff('d.py', ('def test_a():', [' ctx', '+    assert 1'])), rules)
    assert (py['tests'], py['effective']) == (1, 0), py


def test_prlines_python_code_string_and_risks():
    """RT-22 (code string must not invert the count; hunk-starts-mid-docstring is an accepted risk) and RT-25."""
    rules = pr_lines.load_rules()
    # (a) a triple-quoted code string opened after code: its lines, its closing line and the code after it are effective
    a = _sum(pr_lines.count(_diff('a.py', ('', ['+X = """', '+a', '+"""', '+y = 1'])), rules))
    assert (a['total'], a['effective'], a['comments']) == (4, 4, 0), a
    #     a docstring that starts its line after the code string is still a comment
    a2 = _sum(pr_lines.count(_diff('a.py', ('', ['+X = """', '+a', '+"""', '+def f():', '+    """doc"""', '+    return 1'])), rules))
    assert (a2['total'], a2['effective'], a2['comments']) == (6, 5, 1), a2
    #     the code-string state resets at the next hunk
    a3 = _sum(pr_lines.count(_diff('a.py', ('', ['+X = """', '+a']), ('', ['+"""doc', '+more', '+"""', '+z = 1'])), rules))
    assert (a3['effective'], a3['comments']) == (3, 3), a3
    # (b) accepted risk (reference.md, pr counting paragraph, "hunk starts inside a docstring"): the first added line is the
    # closing triple quote of a docstring opened before the hunk; the diff cannot show that, so it is read as an opener and
    # the lines after it count as comments. Asserted so that a change of behaviour is seen.
    b = _sum(pr_lines.count(_diff('b.py', ('', ['+"""', '+x = 1', '+y = 2'])), rules))
    assert (b['total'], b['effective'], b['comments']) == (3, 0, 3), b
    # (c) RT-25: a binary-only diff counts as a file only; the card reads `0 / 0` (reference.md)
    c = pr_lines.count(b'diff --git a/x.png b/x.png\nBinary files a/x.png and b/x.png differ\n', rules)
    assert (c['total'], c['files'], c['binary_files']) == (0, 1, 1), c


def test_prlines_globs_root_and_nested():
    """RT-21: a glob is matched against '/' + path, so a root-level `tests/x` and a nested one both match."""
    rules = pr_lines.load_rules()
    for path in ('tests/x.txt', 'a/b/tests/x.txt', 'test_y.txt', 'pkg/test_y.txt', 'pkg/y_test.txt', 'pkg/y.test.txt'):
        c = pr_lines.count(_diff(path, ('', ['+one', '+two'])), rules)
        assert (c['tests'], c['effective']) == (2, 0), (path, c)
    for path in ('src/contest_y.txt', 'attests/x.txt', 'src/y.txt'):
        c = pr_lines.count(_diff(path, ('', ['+one', '+two'])), rules)
        assert (c['tests'], c['effective']) == (0, 2), (path, c)


def test_prlines_rules_data_driven():
    data = FIXTURE.read_bytes()
    bare = _sum(pr_lines.count(data, {'test_path_globs': []}))
    assert bare['effective'] == bare['total'] - bare['blank'] and bare['tests'] == bare['comments'] == 0, bare
    assert (bare['total'], bare['blank']) == (41, 6), bare  # positive control: the shipped rules give 16 effective
    assert pr_lines.count(data, pr_lines.load_rules())['effective'] == 16
    zz = _sum(pr_lines.count(_diff('a.zz', ('', ['+;; one', '+   ;;two', '+code', '+'])),
                             {'by_ext': {'.zz': {'line': [';;']}}}))
    assert (zz['comments'], zz['effective'], zz['blank']) == (2, 1, 1), zz
    other = pr_lines.count(_diff('a.zz', ('', ['+;; one', '+code'])), {'by_ext': {'.yy': {'line': [';;']}}})
    assert other['comments'] == 0 and other['effective'] == 2, other  # the rule is keyed by extension
    src = (HM / 'pr_lines.py').read_text(encoding='utf-8')
    for lit in ('.py', '.rs', '.md', '.zz', 'tests', 'test_', '#', '//'):
        for q in ("'", '"'):
            assert f'{q}{lit}{q}' not in src, f'literal {q}{lit}{q} in pr_lines.py (DA-15)'


def _sim_with_diff(tmp_path, monkeypatch, with_diff=True):
    _stub(monkeypatch)
    sim = harness_sim.llm_local(tmp_path, BASE_URL)
    sim.flush()
    if with_diff:
        sim.art.mkdir(parents=True, exist_ok=True)
        (sim.art / 'resolve.diff').write_bytes(FIXTURE.read_bytes())
    return sim


def test_prlines_section_once(tmp_path, monkeypatch):
    sim = _sim_with_diff(tmp_path, monkeypatch)
    path = sim.art / 'resolve.diff'
    r0 = pr_lines.STATS['reads']
    for _ in range(3):
        snap = collect.build_snapshot(_ctx(sim, flush=False))
    delta = pr_lines.STATS['reads'] - r0
    assert delta == 1, delta
    pr = snap['pr']
    assert pr['state'] == 'ok' and pr['source'] == 'resolve.diff', pr
    assert {k: pr[k] for k in KEYS} == EXPECT, pr
    assert not [w for w in snap['warnings'] if w.startswith('pr')]
    print(f'\nPRLINES-ONCE reads={delta} collects=3')
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 10 ** 9))  # a new file version: counted again
    collect.build_snapshot(_ctx(sim, flush=False))
    assert pr_lines.STATS['reads'] - r0 == 2


def test_prlines_section_pending_no_diff(tmp_path, monkeypatch):
    sim = _sim_with_diff(tmp_path, monkeypatch, with_diff=False)
    ctx = _ctx(sim, flush=False)
    snap = collect.build_snapshot(ctx)
    assert 'pr' in snap and snap['pr'] is None
    assert collect.DEFAULTS['pr'](ctx) is None
    (sim.art / 'resolve.diff').write_bytes(b'')  # zero-byte patch: no PR
    pr = collect.build_snapshot(_ctx(sim, flush=False))['pr']
    assert pr['state'] == 'empty' and pr['total'] == 0 and pr['files'] == 0, pr
    names = [k for k, _ in collect.SECTIONS]
    assert names[-2:] == ['pr', 'llm'] and names.count('pr') == 1, names


def test_prlines_cost():
    rules = pr_lines.load_rules()
    chunks = []
    per_file, n_files = 2000, 50
    body = ['+x = 1', '+# note', '+', '+def f():', '+    return 2'] * (per_file // 5)
    for i in range(n_files):
        chunks.append(_diff(f'pkg/m{i}.py', ('', body)))
    data = b''.join(chunks)
    t0 = time.perf_counter()
    c = _sum(pr_lines.count(data, rules))
    ms = (time.perf_counter() - t0) * 1000
    assert c['total'] == per_file * n_files == 100000 and c['files'] == n_files, c
    assert ms < 3000, f'pr_lines.count over {c["total"]} added lines took {ms:.0f} ms (RA-6 bound 3000)'
    print(f'\nPRLINES-COST lines={c["total"]} ms={ms:.0f}')
