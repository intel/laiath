# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Markdown / JSON views of the Artifacts modal (task 10-28-harness-monitor-artifacts-ux, WP2; plan.md D-C / D-D).

Runs index.html in the artpage node stub DOM (imported, not copied). Real marked is evaluated; DOMPurify and
JSONFormatter are faked by the stub's vendor loader (cfg flags fakePurify / purifyUnsupported / fakeJson), because the
stub DOM has no real DOM. The real sanitizer and the real JSON tree run in headless Chrome under a strict CSP
(test_harness_monitor_artfinal.py). Every test spawns node, so every test is `heavy`.
"""
import json

from test_harness_monitor_artpage import _file, _nodes, _overlay, _run, base, heavy  # noqa: F401  (base is a fixture)

LOC = {'origin': 'http://h:1'}

MD_TEXT = """# h

- item one
- item two

| a | b |
|---|---|
| 1 | 2 |

```js
let x = 1;
```

<script>alert(1)</script>

A paragraph with an inline <img src=x onerror=alert(1)> tag.
"""
JSON_OBJ = {'name': 'cfg', 'n': 3, 'o': {'a': [1, 2, {'b': 'c'}], 's': 'str'}}
JSON_TEXT = json.dumps(JSON_OBJ, indent=2) + '\n'
BAD_JSON = '{"a": 1,'
TXT = 'plain text\nline two\n'
PY = 'print(1)\n'

# shared driver prelude: open a file's last version from the All files tab, read the modal state
_JS = r"""
const modal=()=>ids['art-modal'];
const body=()=>byCls(modal(),'am-b')[0];
const btn=(root,t)=>find(root,n=>n.tag==='button'&&n.textContent===t)[0];
const rowFor=(p)=>{tab('All files');return rowOf(ids.art,p);};
const open=async(p)=>{click(btn(rowFor(p),'open'));await settle();};
const view=async(t)=>{click(btn(modal(),t));await settle();};
const filesFetched=()=>fetched.filter(u=>u.startsWith('files/'));
const st=()=>{const b=body(),pre=find(b,n=>n.tag==='pre')[0],md=byCls(b,'art-md')[0],js=byCls(b,'art-json')[0];
  const vb=byCls(modal(),'art-view');
  return {views:vb.map(x=>x.textContent),on:vb.filter(x=>hasCls(x,'on')).map(x=>x.textContent),
   pre:pre?pre.textContent:null,md:md?md.htmls.slice():null,json:js?find(js,n=>hasCls(n,'jf-fake')).length:null,
   text:b.textContent,ins:find(b,n=>true).reduce((a,n)=>a+n.htmls.length,0)};};
"""


def _snap(base):
    n0, n1 = _nodes(base)
    fs = [_file('notes.md', [1, 2], n0), _file('cfg.json', [1, 2], n0), _file('bad.json', [1], n0),
          _file('a.txt', [1], n0), _file('b.py', [1], n0), _file('two.md', [1, 2], n0)]
    snap = _overlay(base, n0, n1, files=fs)
    by = {f['path']: f for f in snap['artifacts']['files']}
    top = {p: f['versions'][-1]['href'] for p, f in by.items()}
    files = {top['notes.md']: MD_TEXT, top['cfg.json']: JSON_TEXT, top['bad.json']: BAD_JSON, top['a.txt']: TXT,
             top['b.py']: PY, by['two.md']['versions'][0]['href']: 'one\n', top['two.md']: 'two\n'}
    return snap, top, files


def _go(tmp_path, base, driver, live, name, **cfg):
    snap, top, files = _snap(base)
    d = _run(tmp_path, snap, _JS + driver, live=live, files=files, location=LOC, name=name, **cfg)
    return d, top


@heavy
def test_md_view_static_and_live(tmp_path, base):
    driver = r"""
await open('notes.md');
return {s:st(),calls:calls.length,files:filesFetched(),js:loaded.filter(u=>u.startsWith('files/')&&u.endsWith('.js'))};
"""
    for live in (False, True):
        d, top = _go(tmp_path, base, driver, live, f'md{live}', fakePurify=True)
        s = d['s']
        assert s['views'] == ['rendered', 'raw'] and s['on'] == ['rendered'], (live, s)
        assert s['md'] is not None and len(s['md']) == 1, (live, s)
        html = s['md'][0]
        assert html.startswith('SANITIZED:'), html
        for tag in ('<h1', '<li', '<table', '<pre><code'):
            assert tag in html, (live, tag, html)
        assert s['pre'] is None and d['calls'] == 1
        if live:
            assert d['files'] == [top['notes.md']]  # fetch of the version href
        else:
            assert d['files'] == [] and d['js'] == [top['notes.md'] + '.js']  # loadText via the .js wrapper, no fetch


@heavy
def test_md_html_escaped_then_sanitized(tmp_path, base):
    driver = r"""
await open('notes.md');
return {s:st(),calls:calls.map(x=>({h:x.h,c:x.c}))};
"""
    for live in (False, True):
        d, _ = _go(tmp_path, base, driver, live, f'esc{live}', fakePurify=True)
        assert len(d['calls']) == 1
        h, c = d['calls'][0]['h'], d['calls'][0]['c']
        assert '&lt;script&gt;' in h and '&lt;img' in h, h  # raw HTML escaped to text by real marked (RT-A2)
        assert '<script' not in h and '<img' not in h, h
        assert '<h1' in h and '<table' in h
        assert c['USE_PROFILES']['html'] is True, c
        assert d['s']['md'] == ['SANITIZED:' + h]  # the inserted html is exactly the sanitize return value


@heavy
def test_md_purify_unsupported_falls_back(tmp_path, base):
    driver = r"""
await open('notes.md');
return {s:st()};
"""
    for live in (False, True):
        for flag in ({'purifyUnsupported': True}, {'vendorFail': True}):
            d, _ = _go(tmp_path, base, driver, live, f'fb{live}{"".join(flag)}', **flag)
            s = d['s']
            assert s['pre'] == MD_TEXT, (live, flag, s)
            assert 'markdown view not available' in s['text'], (live, flag, s)
            assert s['ins'] == 0 and s['md'] is None, (live, flag, s)  # never unsanitized html


@heavy
def test_md_raw_toggle_and_live_links(tmp_path, base):
    driver = r"""
const res={};
const links=()=>find(rowFor('notes.md'),n=>n.tag==='a'&&n.textContent!=='ext').map(a=>({t:a.textContent,h:a.href,tg:a.target||null,dl:a.attrs.download!==undefined}));
res.links=links();
res.openBtn=find(rowFor('notes.md'),n=>n.tag==='button'&&n.textContent==='open').length;
await open('notes.md');
res.first=st();
await view('raw');res.raw=st();
await view('rendered');res.back=st();
res.files=filesFetched();
return res;
"""
    for live in (True, False):
        d, top = _go(tmp_path, base, driver, live, f'raw{live}', fakePurify=True)
        assert d['raw']['pre'] == MD_TEXT and d['raw']['on'] == ['raw'] and d['raw']['md'] is None, (live, d['raw'])
        assert d['first']['md'] and d['back']['md'] and d['back']['on'] == ['rendered'], (live, d)
        assert d['openBtn'] == 1
        if live:
            href = top['notes.md']
            assert d['links'] == [{'t': 'raw', 'h': href, 'tg': '_blank', 'dl': False},
                                  {'t': 'download', 'h': href, 'tg': None, 'dl': True}], d['links']
            assert d['files'] == [href]  # the toggles re-render from the loaded text, no second fetch (DA-10)
        else:
            assert d['links'] == [] and d['files'] == []  # static: no raw / download link, the toggle is in the modal


@heavy
def test_views_lazy_load(tmp_path, base):
    driver = r"""
const vv=()=>loaded.filter(u=>/vendor\/(marked|purify|json-formatter)/.test(u));
const res={first:vv()};
await open('cfg.json');res.json=vv();
await open('notes.md');res.md=vv();
await open('cfg.json');await open('notes.md');res.again=vv();
return res;
"""
    d, _ = _go(tmp_path, base, driver, True, 'lazy', fakePurify=True, fakeJson=True)
    assert d['first'] == []  # first paint loads no view library
    assert d['json'] == ['vendor/json-formatter.umd.js']  # a .json view loads only the tree library
    assert d['md'] == ['vendor/json-formatter.umd.js', 'vendor/purify.min.js', 'vendor/marked.umd.js']  # purify before marked
    assert d['again'] == d['md']  # memoised, loaded once


@heavy
def test_json_view_static_and_live(tmp_path, base):
    driver = r"""
const res={};
await open('cfg.json');
res.tree=st();res.calls=jfcalls.map(x=>({obj:x.obj,open:x.open,cfg:x.cfg}));
await view('raw');res.raw=st();
await view('tree');res.back=st();
res.vendor=loaded.filter(u=>/vendor\/(marked|purify|json-formatter)/.test(u));
return res;
"""
    for live in (False, True):
        d, _ = _go(tmp_path, base, driver, live, f'json{live}', fakePurify=True, fakeJson=True)
        t = d['tree']
        assert t['views'] == ['tree', 'raw'] and t['on'] == ['tree'], (live, t)
        assert len(d['calls']) == 1, d['calls']
        c = d['calls'][0]
        assert c['obj'] == JSON_OBJ and c['open'] == 2 and c['cfg']['theme'] == 'dark', c
        assert t['json'] == 1 and t['ins'] == 0 and t['md'] is None, t  # node inside div.art-json, no inserted html
        assert d['raw']['pre'] == JSON_TEXT and d['raw']['on'] == ['raw'] and d['raw']['json'] is None, d['raw']
        assert d['back']['json'] == 1 and d['back']['on'] == ['tree'], d['back']  # tree button brings div.art-json back
        assert d['vendor'] == ['vendor/json-formatter.umd.js']


@heavy
def test_json_invalid_falls_back(tmp_path, base):
    driver = r"""
await open('bad.json');
return {s:st(),calls:jfcalls.length};
"""
    for live in (False, True):
        d, _ = _go(tmp_path, base, driver, live, f'bad{live}', fakeJson=True)
        s = d['s']
        assert 'invalid JSON' in s['text'] and s['pre'] == BAD_JSON, (live, s)
        assert d['calls'] == 0 and s['json'] is None, (live, d)


@heavy
def test_other_files_unchanged(tmp_path, base):
    live_driver = r"""
const res={};
for(const p of ['a.txt','b.py']){const r=rowFor(p);
  res[p]={btn:find(r,n=>n.tag==='button'&&n.textContent==='open').length,
   links:find(r,n=>n.tag==='a'&&n.textContent!=='ext').map(a=>({t:a.textContent,h:a.href,tg:a.target||null,dl:a.attrs.download!==undefined}))};}
// two selected .md versions: the text diff, no md view
click(find(rowFor('two.md'),n=>hasCls(n,'art-diff'))[0]);await settle();
res.diff={dview:byCls(modal(),'art-dview').length,md:byCls(modal(),'art-md').length,views:byCls(modal(),'art-view').length,
  patches:patches.length};
res.vendor=loaded.filter(u=>/vendor\/(marked|purify|json-formatter)/.test(u));
res.calls=calls.length+jfcalls.length;
return res;
"""
    d, top = _go(tmp_path, base, live_driver, True, 'oth', fakePurify=True, fakeJson=True)
    for p in ('a.txt', 'b.py'):
        r = d[p]
        assert r['btn'] == 0, (p, r)  # a plain file keeps its new-tab link, not a modal button
        assert r['links'] == [{'t': 'open', 'h': top[p], 'tg': '_blank', 'dl': False},
                              {'t': 'download', 'h': top[p], 'tg': None, 'dl': True}], (p, r)
    assert d['diff']['dview'] == 1 and d['diff']['md'] == 0 and d['diff']['views'] == 0 and d['diff']['patches'] >= 1, d['diff']
    assert d['vendor'] == [] and d['calls'] == 0

    static_driver = r"""
const res={};
for(const p of ['a.txt','b.py']){await open(p);res[p]=st();}
res.vendor=loaded.filter(u=>/vendor\/(marked|purify|json-formatter)/.test(u));
res.calls=calls.length+jfcalls.length;
return res;
"""
    d, _ = _go(tmp_path, base, static_driver, False, 'oths', fakePurify=True, fakeJson=True)
    for p, text in (('a.txt', TXT), ('b.py', PY)):
        assert d[p]['pre'] == text and d[p]['views'] == [] and d[p]['md'] is None and d[p]['json'] is None, (p, d[p])
    assert d['vendor'] == [] and d['calls'] == 0
