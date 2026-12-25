# Render N frames of a KO flow HTML (render(t) is a pure function of t) and pack them into one
# CSS-animated SVG flipbook ("fast-forward" preview) usable as a README <img>.
import sys, re, html, pathlib
from playwright.sync_api import sync_playwright
src, out, N, D = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])  # frames, cycle seconds
s = pathlib.Path(src).read_text()
hook = "requestAnimationFrame(frame);\n})();"
assert s.count(hook) == 1, src
s = s.replace(hook, "window.__R=t=>{render(t);if(typeof caption==='function')caption(t);};window.__T=T;S.playing=false;\n})();")
tmp = pathlib.Path(out).with_suffix(".tmp.html"); tmp.write_text(s)
title = re.search(r"<h1>Kernel Optimizer <small>(.*?)</small>", s).group(1)
with sync_playwright() as p:
    b = p.chromium.launch(); pg = b.new_page(viewport={"width": 1600, "height": 1028})
    pg.goto(tmp.resolve().as_uri()); pg.wait_for_timeout(300)
    end = pg.evaluate("window.__T.end")
    ts = [end * i / (N - 1) for i in range(N)]
    frames = []
    for t in ts:
        pg.evaluate(f"window.__R({t})")
        svg = pg.evaluate("""()=>{const s=document.getElementById('stage').cloneNode(true);
          s.querySelectorAll('[opacity="0"]').forEach(e=>e.remove());
          const M=window.__M||(window.__M={map:new Map(),defs:[]});
          const walk=e=>{for(const c of [...e.children]){ if(c.tagName==='defs')continue;
            if(c.childElementCount>=8){ const k=c.innerHTML; let id=M.map.get(k);
              if(!id){ id='d'+M.map.size; M.map.set(k,id); M.defs.push(`<g id="${id}">${k}</g>`); }
              c.innerHTML=`<use href="#${id}"/>`; } else walk(c);} };
          walk(s); return [...s.childNodes].map(n=>n.outerHTML||'');}""")
        cap = pg.evaluate("()=>{const b=document.querySelector('#caption b');return b?b.textContent:''}")
        frames.append((svg, cap))
    shared = pg.evaluate("(window.__M?window.__M.defs:[]).join('')")
    b.close()
tmp.unlink()
from collections import Counter
defs = next((x for x in frames[0][0] if x.startswith("<defs")), "")
cnt = Counter(x for f, _ in frames for x in set(f) if not x.startswith("<defs"))
sid = {}
def ref(x):
    if cnt[x] < 2 or len(x) < 40: return x
    if x not in sid: sid[x] = f"s{len(sid)}"
    return f'<use href="#{sid[x]}"/>'
frames = [("".join(ref(x) for x in f if not x.startswith("<defs")), c) for f, c in frames]
shared += "".join(f'<g id="{i}">{x}</g>' for x, i in sid.items())
num = re.compile(r"(\d+\.\d{2,})")
def clean(x):
    x = re.sub(r"<defs>.*?</defs>", "", x, flags=re.S)
    return num.sub(lambda m: f"{float(m.group(1)):.1f}", x)

RECT = re.compile(r'<rect x="([-\d.]+)" y="([-\d.]+)" width="([\d.]+)" height="([\d.]+)" fill="(#\w+)" opacity="([\d.]+)"></rect>')
def merge_rects(x):
    # inside each shared group, merge plain bars of the same fill/opacity into one path
    def per_group(m):
        g = m.group(2); buckets = {}
        def take(r):
            k = (r.group(5), r.group(6)); buckets.setdefault(k, []).append(r.groups()[:4]); return ""
        rest = RECT.sub(take, g)
        if not buckets: return m.group(0)
        f = lambda v: ("%.1f" % float(v)).rstrip("0").rstrip(".")
        paths = "".join(f'<path fill="{k[0]}" opacity="{k[1]}" d="' + "".join(f"M{f(a)} {f(b)}h{f(w)}v{f(h)}h-{f(w)}z" for a, b, w, h in v) + '"/>' for k, v in buckets.items())
        return m.group(1) + paths + rest + "</g>"
    return re.sub(r'(<g id="d\d+">)(.*?)</g>(?=<g id="[ds]|$)', per_group, x, flags=re.S)
# slots: each frame one slot, last frame held 4 slots
slots = list(range(N)) + [N - 1] * 3
S = len(slots); per = 100.0 / S
css = [f".f{{opacity:0;animation:{D}s steps(1,end) infinite}}"]
body = []
for i, (svg, cap) in enumerate(frames):
    on = [k for k, f in enumerate(slots) if f == i]
    a, z = on[0] * per, (on[-1] + 1) * per
    kf = f"@keyframes k{i}{{0%{{opacity:0}}{a:.3f}%{{opacity:1}}{z:.3f}%{{opacity:0}}100%{{opacity:0}}}}" if a > 0 else \
         f"@keyframes k{i}{{0%{{opacity:1}}{z:.3f}%{{opacity:0}}100%{{opacity:0}}}}"
    css.append(kf + f".f{i}{{animation-name:k{i}}}")
    capt = f'<text x="800" y="896" text-anchor="middle" fill="#e8ecf8" font-size="22">{html.escape(cap)}</text>' if cap else ""
    body.append(f'<g class="f f{i}">{clean(svg)}{capt}</g>')
o = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1600 960" width="800" font-family="Inter,Segoe UI,Noto Sans,sans-serif">
<style>{"".join(css)}</style>
<defs><radialGradient id="bgG" cx="40%" cy="0%" r="90%"><stop offset="0" stop-color="#18224a"/><stop offset=".62" stop-color="#0b1020"/></radialGradient></defs>{defs}
<defs>{merge_rects(clean(shared))}</defs>
<rect width="1600" height="960" fill="url(#bgG)"/>
<text x="28" y="34" fill="#e8ecf8" font-size="22" font-weight="700">Kernel Optimizer <tspan fill="#8a96b8" font-size="15" font-weight="500">{title}</tspan></text>
<text x="1572" y="34" text-anchor="end" fill="#ffb703" font-size="14">fast-forward preview · click for the full animation</text>
<g transform="translate(0,46)">{"".join(body)}</g>
</svg>'''
pathlib.Path(out).write_text(o)
print(out, f"{len(o)/1024:.0f} KB", f"end={end:.1f}s frames={N}")
