#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""List the device modules (embedded zebin ELFs) in a host .so and the kernels in each.
usage: zebin_modules.py lib.so [filter-substring]"""
import struct, sys, re, subprocess
data = open(sys.argv[1], 'rb').read()
# compressed offload images (--offload-compress): append every decompressed zstd frame
for m in re.finditer(re.escape(b'\x28\xb5\x2f\xfd'), data[:]):
    r = subprocess.run(['zstd', '-dc', '--no-check'], input=data[m.start():], capture_output=True)
    if r.stdout.startswith(b'\x7fELF') or b'\x7fELF' in r.stdout[:64]:
        data += b'PAD!' + r.stdout
filt = sys.argv[2] if len(sys.argv) > 2 else None
def sections(off):
    if data[off+4] != 2: return None  # ELF64 only
    shoff, = struct.unpack_from('<Q', data, off+0x28)
    shentsize, shnum, shstrndx = struct.unpack_from('<HHH', data, off+0x3A)
    if shnum == 0 or shentsize != 64: return None
    hdrs = [struct.unpack_from('<IIQQQQIIQQ', data, off+shoff+i*64) for i in range(shnum)]
    so = hdrs[shstrndx][4]
    out = {}
    for h in hdrs:
        nm = data[off+so+h[0]: data.index(b'\0', off+so+h[0])].decode(errors='replace')
        out[nm] = (off+h[4], h[5])
    return out
mods = []
for m in re.finditer(b'\x7fELF', data):
    off = m.start()
    if off == 0: continue
    try:
        s = sections(off)
    except Exception:
        continue
    if not s or '.ze_info' not in s: continue
    zo, zl = s['.ze_info']
    zi = data[zo:zo+zl].decode(errors='replace')
    names = re.findall(r'^\s*- name:\s*(\S+)', zi, re.M)
    grf = re.findall(r'grf_count:\s*(\d+)', zi)
    kern = list(dict.fromkeys(n for n in names if n.startswith("_Z")))
    mods.append((off, kern, grf))
dem = lambda n: subprocess.run(['c++filt'], input=n, capture_output=True, text=True).stdout.strip()
shown = 0
for i, (off, kern, grf) in enumerate(mods):
    if filt and not any(filt in k for k in kern): continue
    shown += 1
    print(f"module {i} @0x{off:x}: {len(kern)} kernels, grf {sorted(set(grf))}")
    for k in kern[:12]:
        print("   ", dem(k)[:150])
    if len(kern) > 12: print(f"    ... +{len(kern)-12}")
print(f"total modules: {len(mods)}, shown: {shown}")
