#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# flagcheck.py <asm...>: list flag subregisters written by a narrow (1|M0) compare and then used as the predicate of a
# wider SIMD instruction before being rewritten (stale upper flag bits; see esimd-codegen-hygiene section 1).
import re, sys
wr = re.compile(r'\((\d+)\|M\d+\)\s+\((?:eq|ne|lt|le|gt|ge)\)(f\d\.\d)')
pr = re.compile(r'^\s*\((?:W&)?~?(f\d\.\d)(?:\.any\w*|\.all\w*)?\)\s+\w+[\w.]*\s+\((\d+)\|M\d+\)')
for fn in sys.argv[1:]:
    width = {}; hits = 0
    for ln, line in enumerate(open(fn, errors='replace'), 1):
        code = line.split('//')[0]
        m = pr.search(code)
        if m:
            f, w = m.group(1), int(m.group(2))
            if w > 1 and width.get(f, 99) < w and '(W' not in code[:6]:
                hits += 1; print(f'{fn.split("/")[-1][-60:]}:{ln}: {f} written at width {width[f]} used at width {w}: {code.strip()[:90]}')
        m = wr.search(code)
        if m and not code.lstrip().startswith('sel') and ' sel ' not in code.split(')')[0]:
            if re.search(r'\bsel\b', code) and '(ge)' in code or re.search(r'\bsel\b', code) and '(lt)' in code: pass
            else: width[m.group(2)] = int(m.group(1))
    print(f'{fn.split("/")[-1][-60:]}: {hits} suspicious uses')
