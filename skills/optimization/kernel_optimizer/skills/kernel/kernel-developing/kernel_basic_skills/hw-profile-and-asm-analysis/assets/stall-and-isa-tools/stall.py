#!/usr/bin/env python3
# Map unitrace --stall-sampling IP samples of one kernel onto its IGC .asm dump.
# usage: stall.py <st.metrics.csv> <kernel.asm> <kernel-substring> <variant-name> <out_extract.txt>
import csv, re, sys, collections

csvp, asmp, ksub, vname, outp = sys.argv[1:6]
CATS = ["Active", "ControlStall", "PipeStall", "SendStall", "DistStall", "SbidStall", "SyncStall", "InstrFetchStall", "OtherStall", "Tdr"]
SHORT = {"Active": "act", "ControlStall": "ctl", "PipeStall": "pipe", "SendStall": "send", "DistStall": "dist", "SbidStall": "sbid",
         "SyncStall": "sync", "InstrFetchStall": "ifet", "OtherStall": "oth", "Tdr": "tdr"}

lines = open(csvp).read().splitlines()
hi = next(k for k, l in enumerate(lines) if l.strip().startswith("Kernel,"))
hdr = [h.strip() for h in next(csv.reader([lines[hi]]))]
samp = collections.defaultdict(lambda: collections.Counter())
for r in csv.reader(lines[hi + 1:], skipinitialspace=True):
    if len(r) != len(hdr) or ksub not in r[0]:
        continue
    d = dict(zip(hdr, r))
    ip = int(d["IP[Address]"].strip(), 16)
    for c in CATS:
        k = c + "[Events]"
        if k in d:
            samp[ip][c] += int(d[k].strip() or 0)

# asm -> ip (unitrace rule: non-comment lines containing "//"; Compacted = 8 B else 16 B)
ins = []  # (ip, lineno, text)
labels = {}
ip = 0
for n, row in enumerate(open(asmp), 1):
    row = row.rstrip("\n")
    m = re.match(r"^([A-Za-z_][\w]*):", row)
    if m:
        labels[m.group(1)] = n
    if not row.startswith("//") and "//" in row:
        ins.append((ip, n, row))
        ip += 8 if "Compacted" in row else 16
ipmap = {a: (n, t) for a, n, t in ins}

def opcode(t):
    s = re.sub(r"^\s*(\([^)]*\)\s*)*", "", t)
    return s.split()[0] if s.split() else "?"

def klass(t):
    op = opcode(t)
    c = t.split("//", 1)[1] if "//" in t else ""
    if op.startswith("dpas"): return "dpas"
    if op.startswith("load_block2d"): return "2d load (qs)"
    if op.startswith("store_block2d"): return "2d store (act)"
    if op.startswith("load.slm"): return "slm load"
    if op.startswith("store.slm"): return "slm store"
    if op.startswith("load.ugm"): return "global gather"
    if op.startswith("store.ugm"): return "global store"
    if op == "sync.bar": return "barrier wait"
    if op.startswith("send.gtwy"): return "barrier signal"
    if op.startswith("send.slm") and "fence" in c: return "fence"
    if op.startswith("send"): return "other send"
    if op.startswith("sync.allwr") or op.startswith("sync.allrd"): return "sync.all*"
    if op.startswith("sync.nop"): return "sync.nop"
    if op.startswith("math"): return "math"
    if op in ("jmpi", "goto", "join", "if", "else", "endif", "while", "brd", "call", "ret"): return "control"
    return "alu " + op.split(".")[0]

total = collections.Counter()
for a, c in samp.items():
    total.update(c)
T = sum(total.values())
unmapped = sum(sum(c.values()) for a, c in samp.items() if a not in ipmap)

# loops: back-edge jmpi/goto/while to an earlier label
loops = []
for a, n, t in ins:
    op = opcode(t)
    if op in ("jmpi", "goto", "while"):
        m = re.search(r"\b(BB_\d+|_L\w+)\b", t)
        if m and m.group(1) in labels and labels[m.group(1)] < n:
            loops.append((labels[m.group(1)], n, m.group(1)))

def in_range(n, lo, hi): return lo <= n <= hi
out = []
P = lambda s="": out.append(s)
P(f"variant {vname}  kernel substring '{ksub}'  asm {asmp.split('/')[-1][:60]}...")
P(f"samples {T}  (unmapped IPs {unmapped})")
P("category breakdown (% of all samples, Active = thread issued):")
P("  " + "  ".join(f"{SHORT[c]} {100.0 * total[c] / T:.1f}" for c in CATS if total[c]))
stalls = T - total["Active"]
P("stall-only breakdown (% of stall samples):")
P("  " + "  ".join(f"{SHORT[c]} {100.0 * total[c] / stalls:.1f}" for c in CATS if c != "Active" and total[c]))

P("\nsamples per loop (back-edge ranges in the asm; nested ranges overlap):")
for lo, hi, lab in loops:
    s = sum(sum(c.values()) for a, c in samp.items() if a in ipmap and in_range(ipmap[a][0], lo, hi))
    nd = sum(1 for a, n, t in ins if in_range(n, lo, hi) and opcode(t).startswith("dpas"))
    P(f"  {lab:7s} lines {lo}-{hi}: {100.0 * s / T:5.1f}% of samples, {nd} dpas")

# by instruction class
byk = collections.defaultdict(collections.Counter)
for a, c in samp.items():
    if a in ipmap:
        byk[klass(ipmap[a][1])].update(c)
P("\nsamples by instruction class (% of all samples; columns = % of that class's samples):")
P(f"  {'class':18s} {'%all':>6s} " + " ".join(f"{SHORT[c]:>5s}" for c in CATS[:-1]))
for k, c in sorted(byk.items(), key=lambda kv: -sum(kv[1].values())):
    s = sum(c.values())
    if 100.0 * s / T < 0.2: continue
    P(f"  {k:18s} {100.0 * s / T:6.1f} " + " ".join(f"{100.0 * c[x] / s:5.0f}" for x in CATS[:-1]))

def fmt(a, c):
    n, t = ipmap[a]
    s = sum(c.values())
    top = ", ".join(f"{SHORT[x]} {100.0 * c[x] / s:.0f}%" for x, v in c.most_common(3) if v)
    txt = re.sub(r"\s+", " ", t.strip())[:150]
    return f"{100.0 * s / T:5.2f}%  L{n:<6d} [{top}]  {txt}"

P("\ntop 15 instructions by samples (% of all; [top categories within the instruction]; asm line):")
for a, c in sorted(((a, c) for a, c in samp.items() if a in ipmap), key=lambda kv: -sum(kv[1].values()))[:15]:
    P("  " + fmt(a, c))
P("\ntop 10 instructions by stall samples (excluding Active):")
for a, c in sorted(((a, c) for a, c in samp.items() if a in ipmap), key=lambda kv: -(sum(kv[1].values()) - kv[1]["Active"]))[:10]:
    P("  " + fmt(a, c))


# SBID stall attribution to the producer of the awaited token (backward linear search in program order,
# wrapping around the enclosing loop; approximate across control flow)
def swsb(t):
    m = re.findall(r"\{([^}]*)\}", t.split("//", 1)[0])
    return ",".join(m)
def prod_label(t):
    op = opcode(t)
    if op.startswith("dpas"): return "dpas"
    if op.startswith("math"): return "math"
    if op.startswith("load") or op.startswith("store") or op.startswith("send"):
        c = t.split("//", 1)[1] if "//" in t else ""
        if "fence" in c: return "fence"
        return op
    return "alu " + op
idx_of_line = {n: i for i, (a, n, t) in enumerate(ins)}
def enclosing_loop(n):
    best = None
    for lo, hi, lab in loops:
        if lo <= n <= hi and (best is None or hi - lo < best[1] - best[0]): best = (lo, hi)
    return best
prodsb = collections.Counter()
prodcons = collections.defaultdict(collections.Counter)
for a, c in samp.items():
    if a not in ipmap or not c["SbidStall"]: continue
    n, t = ipmap[a]
    sw = swsb(t)
    op = opcode(t)
    toks = []
    if op.startswith("sync.allwr") or op.startswith("sync.allrd"):
        m = re.search(r"sync\.all\w+\s+\(([^)]*)\)", t)
        if m: toks = [int(x) for x in re.findall(r"\$(\d+)", m.group(1))]
        elif "null" in t.split("//")[0]: toks = ["ALL"]
    toks += [int(x) for x in re.findall(r"\$(\d+)\.(?:dst|src)", sw)]
    # a send that allocates a token may stall because that SBID is still busy (token reuse)
    if not toks:
        toks = [("reuse", int(x)) for x in re.findall(r"\$(\d+)(?![.\d])", sw)]
    if not toks:
        prodsb["(no token in swsb)"] += c["SbidStall"]; continue
    w = c["SbidStall"] / len(toks)
    i0 = idx_of_line[n]
    lp = enclosing_loop(n)
    for tk in toks:
        if tk == "ALL": prodsb["full drain (sync.all* null)"] += w; continue
        reuse = isinstance(tk, tuple)
        tnum = tk[1] if reuse else tk
        found = None
        seq = list(range(i0 - 1, -1, -1))
        if lp:
            lo_i = idx_of_line.get(lp[0]) or next(i for i, (a2, n2, t2) in enumerate(ins) if n2 >= lp[0])
            hi_i = next(i for i, (a2, n2, t2) in enumerate(ins) if n2 >= lp[1])
            seq = list(range(i0 - 1, lo_i - 1, -1)) + list(range(hi_i, i0, -1))
        for j in seq[:3000]:
            tj = ins[j][2]
            if re.search(r"\$%d(?![.\d])" % tnum, swsb(tj)) and not opcode(tj).startswith("sync"):
                found = tj; break
        lab = prod_label(found) if found else "?"
        prodsb[("token reuse: " if reuse else "") + lab] += w
        prodcons[("token reuse: " if reuse else "") + lab][n] += w

P("\nSBID stall samples by producer of the awaited token (% of SBID stall samples / % of all samples):")
SB = sum(prodsb.values())
for k, v in prodsb.most_common(14):
    P(f"  {k:45s} {100.0 * v / SB:5.1f}%  {100.0 * v / T:5.1f}%")
P("\ntop consumers (stalled instruction) for the 6 largest producers:")
for k, v in prodsb.most_common(6):
    P(f"  {k}:")
    for n, w in prodcons[k].most_common(3):
        t = next(t for a, nn, t in ins if nn == n)
        P(f"     {100.0 * w / T:5.2f}%  L{n:<6d} {re.sub(r'\s+', ' ', t.strip())[:120]}")
summary = "\n".join(out)
print(summary)

# annotated hot-loop extract: every loop that holds >= 5% of samples; instructions with >= 0.05% of samples,
# plus every dpas / send / sync / control line (so the block structure stays readable)
with open(outp, "w") as f:
    f.write(summary + "\n\n=== annotated hot-loop ISA (pct of all kernel samples, then top categories) ===\n")
    f.write("    format: pct  [cat pct of this instr]  asm line  text;  instructions <0.05% shown only if dpas/send/sync/control\n")
    shown = set()
    for lo, hi, lab in loops:
        s = sum(sum(c.values()) for a, c in samp.items() if a in ipmap and in_range(ipmap[a][0], lo, hi))
        if s < 0.05 * T: continue
        f.write(f"\n--- loop {lab} lines {lo}-{hi} ({100.0 * s / T:.1f}% of samples) ---\n")
        for a, n, t in ins:
            if not in_range(n, lo, hi) or n in shown: continue
            c = samp.get(a, collections.Counter())
            sc = sum(c.values())
            k = klass(t)
            keep = sc >= 0.0005 * T or k in ("dpas", "2d load (qs)", "slm load", "slm store", "global gather", "barrier wait",
                                              "barrier signal", "fence", "sync.all*", "control", "2d store (act)", "global store")
            if not keep: continue
            shown.add(n)
            if sc:
                f.write("  " + fmt(a, c) + "\n")
            else:
                f.write(f"  {'':5s}   L{n:<6d} {re.sub(chr(92) + 's+', ' ', t.strip())[:150]}\n")
