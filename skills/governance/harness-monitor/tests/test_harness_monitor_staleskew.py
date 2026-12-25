# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Live-page STALE badge ages the snapshot on the server's clock, not the viewer's (build 79: viewer 8 min ahead)."""
import json
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
PAGE = HERE.parent / 'scripts' / 'static' / 'index.html'
sys.path.insert(0, str(HERE))
import test_harness_monitor_page as tp  # noqa: E402
import test_harness_monitor_server as ts  # noqa: E402

# Live-mode page in node: fetch answers one snapshot with the given headers; prints the STALE badge state.
_STALE_STUB = tp._COST_STUB.split('const out=[];')[0] + r"""
(async()=>{
const snap=JSON.parse(process.argv[2]),hdrs=JSON.parse(process.argv[3]);
const ids={};['hdr','drift','flowwrap','leg-sub','t-sub','leg-vc','t-vc','t-vp','t-prob','t-ag','dg'].forEach(i=>ids[i]=new N('div'));
ids.snapshot={textContent:''};
const headers=hdrs===null?undefined:{get:k=>{for(const h in hdrs)if(h.toLowerCase()===k.toLowerCase())return hdrs[h];return null;}};
vm.runInNewContext(js,{document:{createElement:t=>new N(t),createElementNS:(n,t)=>new N(t),
 createTextNode:t=>{const n=new N('#');n._t=t;return n;},getElementById:i=>ids[i]},window:{},
 fetch:()=>Promise.resolve({headers,json:()=>snap}),setInterval:()=>0,setTimeout:()=>0,
 Date,JSON,Math,Number,String,isNaN,Object});
for(let i=0;i<20;i++)await new Promise(r=>setImmediate(r));
let b=null;walk(ids.hdr,n=>{if(n.className==='badge b-stale')b=n;});
console.log(JSON.stringify(b?{shown:b.style.display!=='none',text:b.textContent}:null));
})();
"""


def _badge(gen_age_s, viewer_ahead_s, headers):
    node = shutil.which('node')
    if not node:
        pytest.skip('node not on PATH')
    server_now = time.time() - viewer_ahead_s
    snap = json.loads(tp._cost_snap('telemetry'))
    snap['generated_at'] = server_now - gen_age_s
    hdrs = None if headers is None else {k: (f'{server_now:.3f}' if v == 'served' else v) for k, v in headers.items()}
    r = subprocess.run([node, '-e', _STALE_STUB, str(PAGE), json.dumps(snap), json.dumps(hdrs)],
                       capture_output=True, text=True, encoding='utf-8', timeout=60)
    assert r.returncode == 0, r.stderr
    b = json.loads(r.stdout)
    assert b is not None, 'no STALE badge element on the live page'
    return b


def test_fresh_snapshot_viewer_clock_ahead_not_stale():
    # build 79: viewer 8 min ahead of the agent box, snapshot 30 s old on the server clock -> not STALE
    assert _badge(30, 480, {'X-Served-At': 'served'})['shown'] is False


def test_old_snapshot_on_server_clock_is_stale():
    # collector stalled: the server keeps answering but generated_at lags 400 s behind its own clock
    b = _badge(400, 480, {'X-Served-At': 'served'})
    assert b['shown'] is True and b['text'].startswith('STALE 6m'), b


def test_viewer_clock_behind_does_not_hide_stall():
    b = _badge(400, -480, {'X-Served-At': 'served'})
    assert b['shown'] is True and b['text'].startswith('STALE 6m'), b


def test_date_header_fallback():
    # an older server without X-Served-At: the standard Date header (1 s resolution) gives the skew
    server_now = time.time() - 480
    date = time.strftime('%a, %d %b %Y %H:%M:%S GMT', time.gmtime(server_now))
    assert _badge(30, 480, {'Date': date})['shown'] is False


def test_no_headers_falls_back_to_viewer_clock():
    assert _badge(30, 0, None)['shown'] is False
    assert _badge(400, 0, None)['shown'] is True


def test_api_state_sends_served_at(tmp_path):
    ts.mf.build(tmp_path, 'debugging', time.time())
    state = ts.server.State(ts.server.parse_args(ts._cli(tmp_path, tmp_path / 'out')[2:]))
    httpd = ts.server.ThreadingHTTPServer(('127.0.0.1', 0), ts.server.make_handler(state))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        base = f'http://127.0.0.1:{httpd.server_address[1]}'
        with urllib.request.urlopen(base + '/api/state') as r:  # placeholder before the first collect
            t0 = float(r.headers['X-Served-At'])
            ph = json.load(r)
        assert abs(t0 - time.time()) < 5 and abs(ph['generated_at'] - t0) < 5
        state.collect_once()
        with urllib.request.urlopen(base + '/api/state') as r:
            gen = json.load(r)['generated_at']
        time.sleep(1.1)
        with urllib.request.urlopen(base + '/api/state') as r:
            t2 = float(r.headers['X-Served-At'])
            assert json.load(r)['generated_at'] == gen  # snapshot unchanged, served_at moves on: a stall still ages
        assert t2 - gen >= 1.0
        with urllib.request.urlopen(base + '/api/health') as r:
            assert r.headers['X-Served-At'] is None
    finally:
        httpd.shutdown()
