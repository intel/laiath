#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Opcode histogram + ALU issue-cycle estimate of an IGC .asm dump (IGC_ShaderDumpEnable=1).

usage: isa_stats.py kernel.asm [more.asm ...]
  * instr / compacted / bytes  -- code size (16 B per instruction, 8 B when {Compacted})
  * alu issue-cycles           -- SIMD16 int/fp32 op = 1, SIMD32 = 2 (sends/dpas/sync excluded);
                                  compare ESIMD (VC, SIMD32-heavy) vs SYCL (SIMD16) fairly.
  * top opcodes
"""
import re, sys
from collections import Counter

NON_ALU = ('load', 'store', 'send', 'sends', 'load_block2d', 'store_block2d', 'sync', 'dpas', 'barrier')
for path in sys.argv[1:]:
    ops, cyc = Counter(), Counter()
    n = comp = 0
    for l in open(path):
        m = re.match(r'\s*(?:\([^)]*\)\s*)?([a-z][a-z0-9_]*)(?:\.[^ ]*)?\s+\((\d+)\|', l)
        if not m:
            continue
        op, es = m.group(1), int(m.group(2))
        n += 1
        comp += 'Compacted' in l
        ops[op] += 1
        if op not in NON_ALU:
            cyc[op] += 2 if es >= 32 else 1
    print(f'== {path}')
    print(f'   instr {n}  compacted {comp}  bytes {(n - comp) * 16 + comp * 8}')
    print(f'   alu issue-cycles {sum(cyc.values())}  top: {cyc.most_common(10)}')
    print(f'   opcodes: {ops.most_common(16)}')
