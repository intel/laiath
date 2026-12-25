#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""SWSB slack per producer type in an IGC .asm dump: issue cycles (SIMD32 = 2) between a
send/dpas token {$N} and its first consumer ($N.dst wait). usage: isa_slack.py kernel.asm
Small slack on a long-latency producer (slm/ugm/L2D) = exposed latency."""
import re,sys
from collections import defaultdict
prod={};dist=defaultdict(list);cyc=0
for l in open(sys.argv[1]):
    m=re.match(r'\s*(?:\([^)]*\)\s*)?([a-z][a-z0-9_.]*)\s*(?:\((\d+)\|)?',l)
    if not m: continue
    op=m.group(1); es=int(m.group(2) or 1)
    sw=re.search(r'\{([^}]*)\}',l)
    toks=re.findall(r'\$(\d+)(\.src|\.dst)?',sw.group(1)) if sw else []
    issend=op.startswith(('load','store','send','dpas'))
    kind=('slm' if '.slm' in op else 'L2D' if 'block2d' in op else 'ugm' if 'ugm' in op else op.split('.')[0])
    for t,suf in toks:
        if suf=='.dst' or (suf=='' and not issend) or (suf=='' and op.startswith('dpas') and prod.get(t,(0,''))[1]=='dpas'):
            if t in prod: dist[prod[t][1]].append(cyc-prod[t][0])
    for t,suf in toks:
        if suf=='' and issend: prod[t]=(cyc,kind)
    if not op.startswith('sync'): cyc+= 2 if es>=32 else 1
for k,v in dist.items():
    v=sorted(v); print(f'  {k}: n={len(v)} mean={sum(v)/len(v):.1f} p10={v[len(v)//10]} med={v[len(v)//2]}')
