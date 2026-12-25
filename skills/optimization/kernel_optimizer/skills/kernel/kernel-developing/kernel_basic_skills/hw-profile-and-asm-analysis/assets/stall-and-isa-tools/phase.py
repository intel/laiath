import numpy as np, sys
TT, N = 96, 16
a = np.fromfile(sys.argv[1], dtype=np.uint64).reshape(64, TT, 32, N).astype(np.int64)
cls_fn = sys.argv[2]
k = np.arange(32)
cls = (k >> 4) & 1 if cls_fn == '5' else (((k >> 3) + k) & 3)
# per WG, per tile index n: block-0 entry stamp per thread; offset of each thread vs class-0 threads on the same EU (k%8)
for n in [0, 1, 2, 5, 10, 20, 40, 60]:
    offs = {c: [] for c in range(4)}
    for w in range(32):
        r = a[w, n]
        if r[0, 12] == 0: continue
        e0 = r[:, 1]
        for eu in range(8):
            ks = [kk for kk in range(32) if kk % 8 == eu]
            ref = min(e0[kk] for kk in ks)
            for kk in ks: offs[cls[kk]].append(e0[kk] - ref)
    print(f"tile#{n:3d} " + "  ".join(f"cls{c}: {np.median(v):7.0f}" for c, v in offs.items() if v))
