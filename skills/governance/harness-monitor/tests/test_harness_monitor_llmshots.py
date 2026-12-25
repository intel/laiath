# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""LLM backend panel end to end (V03) and against a real vLLM server (V05).

`test_llmshots_e2e`: five harness_sim runs (local-ok, cloud, local-down, local-nonvllm, local-stall) collected in
process through `server.State.collect_once` (twice, 1 s apart, so the generation-token counter has a delta), served
through `server.make_handler`, rendered with `render_static.py`, probed in real Chrome (`harness_sim.dom_probe`) and
screenshotted with the chrome-headless-shot skill (`shot.py`; never a hand-started Chrome). PNGs land in env
`LLM_SHOTS_OUT` (default: the pytest tmp dir). Every check prints its evidence line; a failed check prints `FAIL <what>`.

`test_llmlive_vllm`: `llm_backend.server_load` twice, 5 s apart, against env `LLM_LIVE_URL` (skips without it).
"""
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'scripts'))
import harness_sim as hs  # noqa: E402
import llm_backend  # noqa: E402
import pr_lines  # noqa: E402
import server  # noqa: E402

RENDER = HERE.parent / 'scripts' / 'render_static.py'
METRICS_FIXTURE = HERE / 'fixtures' / 'vllm_metrics.txt'
SHOT_PY = (Path(os.environ['LAIATH_HEADLESS_SHOT']) / 'shot.py' if os.environ.get('LAIATH_HEADLESS_SHOT')
           else Path('LAIATH_HEADLESS_SHOT-unset') / 'shot.py')  # opt-in: unset -> missing -> tests skip
GEN_RE = re.compile(r'^(vllm:generation_tokens_total(?:\{[^}]*\})?\s+)(\S+)', re.M)
SNAP_RE = re.compile(r'<script id="snapshot" type="application/json">(.*?)</script>', re.S)
RUNS = ('local-ok', 'cloud', 'local-down', 'local-nonvllm', 'local-stall')
# local-ok only: the PR patch (artifacts/resolve.diff). Added lines: src/app.py 1 comment + 1 blank + 2 code,
# tests/test_app.py 2 test lines -> total 6, effective 2.
PR_DIFF = (
    b'diff --git a/src/app.py b/src/app.py\n'
    b'index 1111111..2222222 100644\n'
    b'--- a/src/app.py\n'
    b'+++ b/src/app.py\n'
    b'@@ -1,1 +1,5 @@\n'
    b' import os\n'
    b'+# helper\n'
    b'+def f(x):\n'
    b'+\n'
    b'+    return x + 1\n'
    b'diff --git a/tests/test_app.py b/tests/test_app.py\n'
    b'new file mode 100644\n'
    b'index 0000000..3333333\n'
    b'--- /dev/null\n'
    b'+++ b/tests/test_app.py\n'
    b'@@ -0,0 +1,2 @@\n'
    b'+def test_f():\n'
    b'+    assert f(1) == 2\n'
)


def _check(cond, what):
    if not cond:
        print('FAIL ' + what, flush=True)
        pytest.fail(what)


class _Metrics(ThreadingHTTPServer):
    """Fake vLLM: /metrics serves the fixture, every generation_tokens_total value +600 per scrape; counts requests."""
    hits = 0

    def __init__(self):
        self.text = METRICS_FIXTURE.read_text(encoding='utf-8')
        self.lock = threading.Lock()
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                with outer.lock:
                    outer.hits += 1
                    n = outer.hits
                body = GEN_RE.sub(lambda m: m.group(1) + repr(float(m.group(2)) + 600.0 * n), outer.text)
                data = body.encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', 'text/plain; version=0.0.4')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        super().__init__(('127.0.0.1', 0), H)


class _Html(ThreadingHTTPServer):
    """A non-vLLM endpoint: answers every GET with an HTML page."""

    def __init__(self):
        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                data = b'<html><body>not metrics</body></html>'
                self.send_response(200)
                self.send_header('Content-Type', 'text/html')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        super().__init__(('127.0.0.1', 0), H)


def _start(httpd):
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return f'http://127.0.0.1:{httpd.server_address[1]}'


def _get_json(url):
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.load(r)


def _shot(url, png, size='1600,1400'):
    if not SHOT_PY.is_file():
        pytest.skip('SKIP: LAIATH_HEADLESS_SHOT not set (headless screenshot helper missing)')
    r = subprocess.run([sys.executable, str(SHOT_PY), url, str(png), '--size', size],
                       capture_output=True, text=True, timeout=120)
    _check(r.returncode == 0, f'shot.py {url} exit {r.returncode}: {r.stderr.strip()[-200:]}')
    size = Path(png).stat().st_size if Path(png).is_file() else 0
    _check(size > 10000, f'shot {png} only {size} bytes')
    return size


# Injected after render, before PROBE_JS: the probe's own POST (300 ms) is wrapped so that, right before it is sent, the
# page jumps to #s-llm (what shot.py does with `<file>#s-llm`) and the id line / header positions ride along as `anchor`.
_ANCHOR_JS = """<script>(function(){var of=window.fetch;window.fetch=function(u,o){try{
var b=JSON.parse(o.body);location.hash='#s-llm';var i=document.querySelector('#llm .llmid'),h=document.getElementById('hdr');
b.anchor={idtop:i?Math.round(i.getBoundingClientRect().top):null,hdrbottom:h?Math.round(h.getBoundingClientRect().bottom):null,
scrolly:Math.round(window.scrollY)};o=Object.assign({},o,{body:JSON.stringify(b)});}catch(e){}return of.call(window,u,o);};})();</script>"""


def _with_anchor(page):
    return page.replace('</body>', _ANCHOR_JS + '</body>', 1)


def _num(text):
    return str(text).replace(',', '').strip()


def _fmt_tok(n):
    """Same rounding as index.html fmtTok."""
    n = n or 0
    return f'{n / 1e6:.2f}M' if n >= 1e6 else (f'{n / 1e3:.1f}k' if n >= 1e3 else str(int(n)))


def _state_line(name, llm):
    srv = llm.get('server')
    s = srv or {}
    print(f"STATE {name} kind={llm['backend']['kind']} server={s.get('state') if srv else 'none'} "
          f"running={s.get('running')} waiting={s.get('waiting')} kv={s.get('kv_pct')} gen_tps={s.get('gen_tps')} "
          f"reason={s.get('reason')} elapsed_ms={s.get('elapsed_ms')}", flush=True)


def _same_llm(a, b):
    a, b = deepcopy(a), deepcopy(b)
    for d in (a, b):
        if isinstance(d.get('server'), dict):
            for k in ('sampled_at', 'gen_tps', 'elapsed_ms'):
                d['server'].pop(k, None)
    return a == b


def test_llmshots_e2e(tmp_path):
    print('')
    out_root = Path(os.environ.get('LLM_SHOTS_OUT') or (tmp_path / 'shots'))
    out_root.mkdir(parents=True, exist_ok=True)
    fake = _Metrics()
    fake_url = _start(fake)
    html = _Html()
    html_url = _start(html)
    s = socket.socket()
    s.bind(('127.0.0.1', 0))
    closed_url = f'http://127.0.0.1:{s.getsockname()[1]}'
    s.close()
    stall = socket.socket()
    stall.bind(('127.0.0.1', 0))
    stall.listen(8)  # accepts TCP connections in the backlog, never accept()s or answers
    stall_url = f'http://127.0.0.1:{stall.getsockname()[1]}'
    urls = {'local-ok': fake_url, 'local-down': closed_url, 'local-nonvllm': html_url, 'local-stall': stall_url}
    llms = {}
    try:
        for name in RUNS:
            root = tmp_path / name
            sim = hs.llm_cloud(root) if name == 'cloud' else hs.llm_local(root, urls[name])
            if name == 'local-ok':
                sim.art.mkdir(parents=True, exist_ok=True)
                (sim.art / 'resolve.diff').write_bytes(PR_DIFF)
            sim.flush()
            out = out_root / name
            out.mkdir(parents=True, exist_ok=True)
            llm_backend._PREV.clear()
            hits0 = fake.hits
            state = server.State(server.parse_args(['--out', str(out), '--port', '0', '--host', '127.0.0.1',
                                                    *sim.args()]))
            state.collect_once()
            time.sleep(1.0)
            state.collect_once()
            httpd = ThreadingHTTPServer(('127.0.0.1', 0), server.make_handler(state))
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            try:
                base = f'http://127.0.0.1:{httpd.server_address[1]}/'
                st = _get_json(base + 'api/state')
                llm, pr = st['llm'], st.get('pr')
                llms[name] = llm
                _state_line(name, llm)
                if name == 'local-ok':
                    want = pr_lines.count(PR_DIFF, pr_lines.load_rules())
                    _check(pr and pr['state'] == 'ok' and (pr['effective'], pr['total']) ==
                           (want['effective'], want['total']), f'{name}: pr {pr} vs counted {want}')
                    _check((want['effective'], want['total']) == (2, 6), f'{name}: counted {want}')
                    print(f'STATE local-ok-final pr=ok effective={pr["effective"]} total={pr["total"]}', flush=True)
                else:
                    _check(pr is None, f'{name}: pr {pr} without a resolve.diff')
                kind = llm['backend']['kind']
                srv = llm.get('server')
                if name == 'local-ok':
                    _check(kind == 'local' and srv and srv['state'] == 'ok', f'{name}: kind/server {kind} {srv}')
                    _check((srv['running'], srv['waiting'], srv['kv_pct']) == (3, 1, 37.0), f'{name}: load {srv}')
                    _check(isinstance(srv['gen_tps'], (int, float)) and srv['gen_tps'] > 0, f'{name}: gen_tps {srv}')
                elif name == 'cloud':
                    _check(kind == 'cloud' and srv is None, f'{name}: kind/server {kind} {srv}')
                    print(f'CLOUD-NO-POLL hits={fake.hits - hits0}', flush=True)
                    _check(fake.hits == hits0, f'cloud run polled the fake server {fake.hits - hits0}x')
                else:
                    _check(kind == 'local' and srv and srv['state'] == 'unavailable', f'{name}: {kind} {srv}')
                    if name == 'local-down':
                        _check(srv['reason'].startswith('unreachable'), f'{name}: reason {srv["reason"]}')
                        print(f'DOWN-FAST elapsed_ms={srv["elapsed_ms"]}', flush=True)
                        _check(srv['elapsed_ms'] <= 3500, f'{name}: elapsed_ms {srv["elapsed_ms"]} > 3500')
                    elif name == 'local-nonvllm':
                        _check(srv['reason'] == 'not a vLLM /metrics endpoint', f'{name}: reason {srv["reason"]}')
                    else:
                        _check(srv['reason'] == 'timeout after 3.0s', f'{name}: reason {srv["reason"]}')
                        print(f'STALL-BOUNDED elapsed_ms={srv["elapsed_ms"]}', flush=True)
                        _check(3000 <= srv['elapsed_ms'] < 4500, f'{name}: elapsed_ms {srv["elapsed_ms"]}')

                snap_path = out / 'snapshot.json'
                static = out / 'static' / 'index.html'
                r = subprocess.run([sys.executable, str(RENDER), '--snapshot', str(snap_path), '--out', str(static)],
                                   capture_output=True, text=True, timeout=120)
                _check(r.returncode == 0, f'{name}: render_static exit {r.returncode}: {r.stderr.strip()[-200:]}')

                o = hs.dom_probe(snap_path, out / 'probe', page_edit=_with_anchor)
                _check(o is not None, f'{name}: dom_probe returned nothing')
                anc = o.get('anchor') or {}
                idtop, hdrbottom = anc.get('idtop'), anc.get('hdrbottom')
                _check(idtop is not None and hdrbottom is not None, f'{name}: anchor probe {anc}')
                if idtop < hdrbottom:
                    print(f'FAIL {name}: panel id line under header idtop={idtop} hdrbottom={hdrbottom}', flush=True)
                _check(idtop >= hdrbottom, f'{name}: panel id line under header idtop={idtop} hdrbottom={hdrbottom}')

                if name in ('local-ok', 'cloud'):
                    p = o.get('llm')
                    _check(bool(p) and p.get('shown'), f'{name}: llm panel not shown {p}')
                    b = llm['backend']
                    idtxt = p['id']
                    _check(('Local' if kind == 'local' else 'Cloud') in idtxt, f'{name}: id line {idtxt!r}')
                    _check(b['model'] and b['model'] in idtxt, f'{name}: model {b["model"]!r} not in {idtxt!r}')
                    cards = {k.strip().lower(): _num(v) for k, v in (p.get('cards') or {}).items()}
                    if kind == 'local':
                        _check(b['host'] and b['host'] in idtxt, f'{name}: host {b["host"]!r} not in {idtxt!r}')
                        if b.get('context_tokens'):
                            _check(str(b['context_tokens']) in _num(idtxt), f'{name}: context not in {idtxt!r}')
                        _check(cards.get('running') == str(srv['running']), f'{name}: running card {cards}')
                        _check(cards.get('waiting') == str(srv['waiting']), f'{name}: waiting card {cards}')
                        _check(cards.get('kv cache') == f'{srv["kv_pct"]:.1f}%', f'{name}: KV card {cards}')
                    else:
                        _check(not ({'running', 'waiting', 'kv cache'} & set(cards)), f'{name}: server cards {cards}')
                    req = llm.get('requests') or {}
                    _check(cards.get('requests') == str(req.get('n')), f'{name}: requests card {cards} vs {req.get("n")}')
                    types = len(req.get('by_type') or [])
                    want_rows = types if types <= 12 else 13
                    _check(p.get('rows') == want_rows, f'{name}: rows {p.get("rows")} != {want_rows}')
                    print(f'STATIC-DOM llm {name}', flush=True)

                    tn = llm['turns']
                    cc = o.get('cardcols') or {}
                    t_cols, k_cols = cc.get('api turns') or {}, cc.get('tokens') or {}
                    _check(t_cols.get('main') == str(tn['main']['turns']), f'{name}: api turns main {cc}')
                    _check(t_cols.get('sub') == str(tn['sub']['turns']), f'{name}: api turns sub {cc}')
                    _check(k_cols.get('in') == _fmt_tok(tn['in_tokens']), f'{name}: tokens in {cc}')
                    _check(k_cols.get('out') == _fmt_tok(tn['out_tokens']), f'{name}: tokens out {cc}')
                    pr_card = (o.get('cards') or {}).get('lines of code')
                    if name == 'local-ok':
                        _check(pr_card is not None and pr_card.startswith(f'lines of code{pr["total"]}')
                               and f'effective {pr["effective"]} (code {pr["code"]})' in pr_card,
                               f'{name}: lines of code card {pr_card!r}')
                    else:
                        _check(pr_card is None, f'{name}: lines of code card {pr_card!r}')
                    print(f'STATIC-DOM header-cards {name}', flush=True)

                n = _shot(base, out_root / f'{name}-live.png')
                print(f'SHOT {name}-live {out_root / (name + "-live.png")} {n}', flush=True)
                n = _shot(static.resolve().as_uri() + '#s-llm', out_root / f'{name}-panel.png')
                print(f'SHOT {name}-panel {out_root / (name + "-panel.png")} {n} idtop={idtop} hdrbottom={hdrbottom}', flush=True)

                if name == 'local-ok':
                    n = _shot(static.resolve().as_uri(), out_root / 'local-ok-final-top.png')
                    print(f'SHOT local-ok-final-top {out_root / "local-ok-final-top.png"} {n}', flush=True)
                    page = static.read_text(encoding='utf-8')
                    m = SNAP_RE.search(page)
                    _check(m is not None, 'local-ok: no embedded snapshot in static page')
                    emb = json.loads(m.group(1).replace('<\\/', '</'))['llm']
                    _check(_same_llm(emb, llm), 'local-ok: static llm differs from live llm')
                    print('STATIC-SAME llm', flush=True)
            finally:
                httpd.shutdown()
                httpd.server_close()
    finally:
        stall.close()
        fake.shutdown()
        fake.server_close()
        html.shutdown()
        html.server_close()
    print('LLM-SHOTS-OK', flush=True)


def test_llmshots_hybrid(tmp_path):
    """V03 hybrid: one harness_sim hybrid run (llm_hybrid: local runner x5, cloud plan x3 / research x1 / runner x1)
    collected twice through server.State, rendered, probed in real Chrome at 1600 / 1280 / 900 px and screenshotted."""
    print('')
    out_root = Path(os.environ.get('LLM_SHOTS_OUT') or (tmp_path / 'shots')).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    fake = _Metrics()
    fake_url = _start(fake)
    try:
        sim = hs.llm_hybrid(tmp_path / 'hybrid', fake_url)
        sim.flush()
        out = out_root / 'hybrid'
        out.mkdir(parents=True, exist_ok=True)
        llm_backend._PREV.clear()
        hits0 = fake.hits
        state = server.State(server.parse_args(['--out', str(out), '--port', '0', '--host', '127.0.0.1', *sim.args()]))
        state.collect_once()
        time.sleep(1.0)
        state.collect_once()
        httpd = ThreadingHTTPServer(('127.0.0.1', 0), server.make_handler(state))
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            st = _get_json(f'http://127.0.0.1:{httpd.server_address[1]}/api/state')
            llm = st['llm']
            b, srv, rq = llm['backend'], llm.get('server'), llm.get('requests') or {}
            bb = rq.get('by_backend') or {}
            polled = fake.hits - hits0
            _check(b['kind'] == 'hybrid', f'kind {b["kind"]}')
            _check(b['cloud_model'] == 'claude-opus-sim' and b['model'] == 'Served-Model-X',
                   f'models cloud={b["cloud_model"]} local={b["model"]}')
            _check(bool(srv) and srv['state'] == 'ok', f'server {srv}')
            _check(polled >= 1, f'fake vLLM polled {polled}x')
            _check(bb.get('cloud', {}).get('n') == 5 and bb.get('local', {}).get('n') == 5, f'by_backend {bb}')
            print(f'HYBRID-STATE kind=hybrid cloud_model={b["cloud_model"]} local_model={b["model"]} server=ok '
                  f'polled={polled} cloud_n={bb["cloud"]["n"]} local_n={bb["local"]["n"]}', flush=True)

            snap_path = out / 'snapshot.json'
            static = out / 'static' / 'index.html'
            r = subprocess.run([sys.executable, str(RENDER), '--snapshot', str(snap_path), '--out', str(static)],
                               capture_output=True, text=True, timeout=120)
            _check(r.returncode == 0, f'render_static exit {r.returncode}: {r.stderr.strip()[-200:]}')

            for w in (1600, 1280, 900):
                o = hs.dom_probe(snap_path, out / f'probe{w}', width=w, page_edit=_with_anchor)
                _check(o is not None, f'width {w}: dom_probe returned nothing')
                p = o.get('llm')
                _check(bool(p) and p.get('shown'), f'width {w}: llm panel not shown {p}')
                panes = p.get('panes') or []
                _check(len(panes) == 2, f'width {w}: {len(panes)} panes')
                p0, p1 = panes
                if w == 900:
                    _check(p1['top'] >= p0['top'] + p0['h'], f'width {w}: panes not stacked {p0} {p1}')
                    print('HYBRID-LAYOUT width=900 panes=2 stacked=1', flush=True)
                else:
                    _check(abs(p0['top'] - p1['top']) <= 2, f'width {w}: tops differ {p0["top"]} {p1["top"]}')
                    _check(p1['left'] >= p0['left'] + p0['w'], f'width {w}: panes overlap {p0} {p1}')
                    print(f'HYBRID-LAYOUT width={w} panes=2 side_by_side=1', flush=True)
                if w != 1600:
                    continue
                th, trows = p.get('th') or [], p.get('trows') or []
                _check(p.get('rows') == 4 and p.get('chips') == 4 and len(th) > 1 and th[1] == 'model',
                       f'table rows={p.get("rows")} chips={p.get("chips")} th={th}')
                print('HYBRID-TABLE rows=4 chips=4 model_col=2', flush=True)
                got = '; '.join(f'{t[0]}|{t[1]}|{_num(t[2])}' for t in trows)
                want = ('runner|local Served-Model-X|5; plan|cloud claude-opus-sim|3; '
                        'research|cloud claude-sonnet-sim|1; runner|cloud claude-sonnet-sim|1')
                _check(got == want, f'rows {got!r} != {want!r}')
                print(f'HYBRID-ROWS {got}', flush=True)
                _check(p0['head'].startswith('cloud') and p1['head'].startswith('local'), f'pane heads {p0["head"]!r} {p1["head"]!r}')
                for side, pn in (('cloud', p0), ('local', p1)):
                    c = pn['cards']
                    _check(c.get('requests') == f'{bb[side]["n"]:,}' and c.get('tokens out') == f'{bb[side]["out_tokens"]:,}',
                           f'{side} pane cards {c} vs by_backend {bb[side]}')
                print(f'HYBRID-PANES cloud_requests={bb["cloud"]["n"]} cloud_out={bb["cloud"]["out_tokens"]} '
                      f'local_requests={bb["local"]["n"]} local_out={bb["local"]["out_tokens"]}', flush=True)
                want_c = 'cloud claude-opus-sim (alias cloud-alias-sim)'
                want_l = f'local Served-Model-X @ {b["host"]} · context 65,536'
                _check(b['host'].startswith('127.0.0.1:') and p0['head'] == want_c and p1['head'] == want_l,
                       f'heads {p0["head"]!r} / {p1["head"]!r} != {want_c!r} / {want_l!r}')
                print(f'HYBRID-HEAD cloud={p0["head"]} local={p1["head"]}', flush=True)

            for w in (1600, 1280):
                png = out_root / f'hybrid-{w}.png'
                n = _shot(static.resolve().as_uri() + '#s-llm', png, size=f'{w},1400')
                print(f'SHOT hybrid-{w} {png} {n}', flush=True)
        finally:
            httpd.shutdown()
            httpd.server_close()
    finally:
        fake.shutdown()
        fake.server_close()
    print('LLM-SHOTS-HYBRID-OK', flush=True)


def test_llmshots_hybrid_header(tmp_path):
    """V05 hybrid header: cost counts cloud requests only, api turns / tokens split cloud / local; probed in real Chrome
    (seeded profile helpers only) and screenshotted at 1600 / 1280 px."""
    print('')
    out_root = Path(os.environ.get('LLM_SHOTS_OUT') or (tmp_path / 'shots')).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    fake = _Metrics()
    fake_url = _start(fake)
    try:
        sim = hs.llm_hybrid(tmp_path / 'hyb', fake_url, cloud_cost=0.2)
        sim.flush()
        reqs = [e['attributes'] for e in sim.events if e['event'] == 'api_request']
        all_cost = round(sum(a['cost_usd'] for a in reqs), 2)
        local_cost = round(sum(a['cost_usd'] for a in reqs if a['model'] == 'Served-Model-X'), 2)
        out = out_root / 'hybrid-hdr'
        out.mkdir(parents=True, exist_ok=True)
        llm_backend._PREV.clear()
        state = server.State(server.parse_args(['--out', str(out), '--port', '0', '--host', '127.0.0.1', *sim.args()]))
        state.collect_once()
        httpd = ThreadingHTTPServer(('127.0.0.1', 0), server.make_handler(state))
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            st = _get_json(f'http://127.0.0.1:{httpd.server_address[1]}/api/state')
            cost = round(st['header']['cost_usd'], 2)
            bb = st['llm']['turns']['by_backend']
            _check(cost == 1.0 and all_cost == 4.0 and local_cost == 3.0, f'cost {cost} all {all_cost} local {local_cost}')
            _check(bb['cloud']['turns'] == 5 and bb['local']['turns'] == 5, f'turns {bb}')
            _check(bb['cloud']['out_tokens'] == 530 and bb['local']['out_tokens'] == 600, f'out tokens {bb}')
            print(f'HYBRID-HDR-STATE cost={cost:.2f} all_req_cost={all_cost:.2f} local_req_cost={local_cost:.2f} '
                  f'turns_cloud={bb["cloud"]["turns"]} turns_local={bb["local"]["turns"]} '
                  f'tok_cloud_out={bb["cloud"]["out_tokens"]} tok_local_out={bb["local"]["out_tokens"]}', flush=True)

            snap_path = out / 'snapshot.json'
            static = out / 'static' / 'index.html'
            r = subprocess.run([sys.executable, str(RENDER), '--snapshot', str(snap_path), '--out', str(static)],
                               capture_output=True, text=True, timeout=120)
            _check(r.returncode == 0, f'render_static exit {r.returncode}: {r.stderr.strip()[-200:]}')

            want_tok = {'cloud in': _fmt_tok(bb['cloud']['in_tokens']), 'cloud out': _fmt_tok(bb['cloud']['out_tokens']),
                        'local in': _fmt_tok(bb['local']['in_tokens']), 'local out': _fmt_tok(bb['local']['out_tokens'])}
            for w in (1600, 1280):
                o = hs.dom_probe(snap_path, out / f'probe{w}', width=w)
                _check(o is not None, f'width {w}: dom_probe returned nothing')
                cols = o.get('cardcols') or {}
                _check(cols.get('api turns') == {'cloud': '5', 'local': '5'}, f'width {w}: api turns {cols.get("api turns")}')
                _check(cols.get('tokens') == want_tok, f'width {w}: tokens {cols.get("tokens")} != {want_tok}')
                cc = (o.get('cards') or {}).get('cost') or ''
                _check('$1.00' in cc and 'cloud only' in cc, f'width {w}: cost card {cc!r}')
                print(f'HYBRID-HDR width={w} cost=$1.00 turns=cloud:5,local:5 tokens='
                      + ','.join(want_tok[k] for k in ('cloud in', 'cloud out', 'local in', 'local out')), flush=True)

            for w in (1600, 1280):
                png = out_root / f'hybrid-hdr-{w}.png'
                n = _shot(static.resolve().as_uri(), png, size=f'{w},900')
                print(f'SHOT hybrid-hdr-{w} {png} {n}', flush=True)
        finally:
            httpd.shutdown()
            httpd.server_close()
    finally:
        fake.shutdown()
        fake.server_close()
    print('LLM-SHOTS-HYBRID-HDR-OK', flush=True)


def test_llmlive_vllm():
    url = os.environ.get('LLM_LIVE_URL')
    if not url:
        pytest.skip('SKIP: LLM_LIVE_URL not set')
    memo = {}
    first = llm_backend.server_load(url, time.time(), memo)
    _check(first['state'] == 'ok', f'first poll {first}')
    time.sleep(5.0)
    second = llm_backend.server_load(url, time.time(), memo)
    _check(second['state'] == 'ok', f'second poll {second}')
    for d in (first, second):
        for k in ('running', 'waiting', 'kv_pct'):
            _check(d[k] is not None, f'{k} is None in {d}')
    _check(isinstance(second['gen_tps'], (int, float)) and second['gen_tps'] >= 0, f'gen_tps {second["gen_tps"]}')
    print(f'LIVE-VLLM ok running={second["running"]} waiting={second["waiting"]} kv={second["kv_pct"]} '
          f'gen_tps={second["gen_tps"]}', flush=True)
