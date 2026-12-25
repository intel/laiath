import numpy as np, sys
TT, N = 96, 16
a = np.fromfile(sys.argv[1], dtype=np.uint64).reshape(64, TT, 32, N).astype(np.int64)
valid = a[:, :, :, 12] != 0
print("WGs with data:", np.unique(np.nonzero(valid)[0]).size, "tiles total:", valid[:, :, 0].sum())
t0 = a[valid][:, 0].min()
v = a[valid[:, :, 0]]            # (tiles, 32, N)
print("stamp sample", v[0, 0, :13] - v[0, 0, 0])
# per tile (per thread): block durations: wait-entry of b+1 - wait-entry of b ; total tile; epilogue
blk = np.diff(v[:, :, 1:9], axis=2)          # tiles,32,7
tile = v[:, :, 12] - v[:, :, 0]
epi = v[:, :, 12] - v[:, :, 11]
b7 = v[:, :, 11] - v[:, :, 8]                # block 7 (from its wait entry to end of min term)
pre = v[:, :, 1] - v[:, :, 0]
w6 = v[:, :, 9] - v[:, :, 7]; w7 = v[:, :, 10] - v[:, :, 8]   # wait time for blocks 6, 7 (bi&1: 9 holds even=6, 10 holds odd=7)
ng = (v[:, 0, 13] >> 32)
full = ng == 8
def st(x, n): print(f"{n:28s} med {np.median(x):9.0f}  p10 {np.percentile(x,10):9.0f}  p90 {np.percentile(x,90):9.0f}  mean {x.mean():9.0f}")
print("tiles with ng=8:", full.sum(), "of", len(ng))
st(tile[full], "tile (per thread)")
for b in range(7): st(blk[full][:, :, b], f"block {b}")
st(b7[full], "block 7 (to min-term end)")
st(epi[full], "epilogue")
st(pre[full], "tile start -> block0 wait")
st(w6[full], "wait time block 6")
st(w7[full], "wait time block 7")
# phase spread: within a tile, threads on the same EU (k%8) : spread of block-0 wait-entry stamp
e0 = v[full][:, :, 1]
sp_all = e0.max(1) - e0.min(1)
st(sp_all, "spread of block0 entry, WG")
eu = np.stack([e0[:, i::8] for i in range(8)], 1)   # tiles, 8 EUs, 4 threads
spe = eu.max(2) - eu.min(2)
st(spe, "spread within EU (k%8)")
eu2 = np.stack([e0[:, 4*i:4*i+4] for i in range(8)], 1)
st(eu2.max(2) - eu2.min(2), "spread within k/4 group")
# gaps between consecutive tiles of a WG (thread 0): end of tile n -> start of tile n+1
g = []
for w in range(64):
    for k in [0]:
        rows = a[w, :, k]
        ok = rows[:, 12] != 0
        r = rows[ok]
        if len(r) > 1: g += list(r[1:, 0] - r[:-1, 12])
if g: st(np.array(g), "gap tile end->next start t0")
# kernel span
print("span WG (first start -> last end) med:", np.median([a[w][valid[w]][:, 12].max() - a[w][valid[w]][:, 0].min() for w in range(64) if valid[w].any()]))
ends = [a[w][valid[w]][:, 12].max() for w in range(64) if valid[w].any()]
print("WG end spread (max-min):", max(ends) - min(ends))
