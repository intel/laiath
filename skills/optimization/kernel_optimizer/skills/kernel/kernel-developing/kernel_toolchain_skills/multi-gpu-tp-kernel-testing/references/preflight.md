# TP preflight: cards, links, bandwidth, clocks

Run before any multi-GPU measurement (director_agent step 2.7 does exactly this).

## 1. Foreign processes

```bash
xpu-smi ps                      # per-device process list (also shows itself)
docker ps --format '{{.Names}} {{.Status}}'
for p in /proc/[0-9]*; do ls -l $p/fd 2>/dev/null | grep -q /dev/dri/renderD && echo "${p#/proc/} $(cat $p/comm)"; done
```

A process holding a card (even "idle") can change clocks and memory traffic. One sentinel kernel
ran ~12x slower next to one, with no sign in power readings. Tell active from idle holders by
their per-fd busy counters, sampled twice >= 5 s apart:

```bash
for fd in /proc/$PID/fd/*; do l=$(readlink $fd); case $l in /dev/dri/render*)
  echo "$l $(grep -E '^drm-cycles-|^drm-resident-vram0' /proc/$PID/fdinfo/${fd##*/} | tr '\n' ' ')";; esac; done
```

`drm-cycles-<engine>` is busy time (`drm-total-cycles-*` is a timestamp total). Active (busy
delta > 0, or > 256 MiB resident VRAM on the card) => do not measure there. Idle holder => go
ahead only if bandwidth/XMX probes on that card are inside their band, and record it. Do not stop
other people's processes: wait, or use other cards.

## 2. PCIe link

```bash
bash tools/p2p_probe/link_check.sh            # all Intel GPU cards
bash tools/p2p_probe/link_check.sh 3 4        # DRM card numbers of the ranks
```

B60/B70 sit behind their own PCIe switch: the endpoint shows a virtual 2.5 GT/s x1 link, the
switch upstream port (8086:e2ff) carries the real one. The script walks up to the first ancestor
with max width > 1 and compares its current speed/width with the lower maximum of that port and
the port above it (a x16 card in a x8 slot trains to x8 and is healthy). Map a GPU index to its
card with `tools/xpu_card/xpu_card.exe <index>` or `ls -l /sys/class/drm/`.

Trap (observation, 59 box, 2026-11-02): after a series of GT/engine resets (killed servers whose
kernels were spinning on a peer mailbox) one card stayed at 5.0 GT/s x8. Peer copies fell to
2.9-3.6 GB/s, H2D 3.6 GB/s; a TP2 monokernel TPOT rose +15%, stock kernels +4%. Nothing in the
kernel log. Check the link after every forced kill.

## 3. Bandwidth and latency

```bash
source /opt/intel/oneapi/setvars.sh --force
bash tools/p2p_probe/build.sh bmg
ZE_AFFINITY_MASK=2,3 ./tools/p2p_probe/p2p_probe.exe 256 10
```

Output lines: `P2P_PROBE_H2D` per device, `P2P_PROBE_PAIR r->s access atomics write_gbps
oneway_us read copy copy_gbps`, three summary lines. The probe is ONE process with SYCL peer
access; the golden ULT and serving use Level Zero IPC (checked by the ULT at start-up).

Measured (observations, 2x Arc Pro B70, oneAPI 2025.3):

| | local box, driver 25.44, Gen5 x16 | 59 box, driver 25.48, Gen5 x8 slots |
|---|---|---|
| H2D / D2H | 24.5-26.5 / 9.9-15.8 GB/s | 28.1 / 28.4 GB/s |
| peer write (kernel stores) | 13.7-31.1 GB/s, the slow direction changes between runs | 22.5 GB/s both ways |
| one-way flag latency | 6-35 us (includes kernel start skew) | 2.4 us |
| peer read (kernel loads) | WRONG (zeros), every run | OK |
| copy-engine peer copy | OK 7.4-31 GB/s; once zeros in an earlier sequence | OK 22.6 GB/s |
| peer atomics | not supported | not supported |

Thresholds used by director: peer write and H2D >= 8 GB/s (a degraded link measured
2.9-3.6). Do not gate on direction symmetry.

## 4. Clocks

Lock every rank's card (one state file per card) and restore all of them at the end; run the
bandwidth probe (`tools/bw_probe`) on each card -- the slowest card sets the TP step.

## 5. Launch hygiene

- Give back-to-back multi-rank launches ~15-20 s; a rank that starts while the previous group's
  kernels are still being torn down can see stale mailboxes.
- Bound every run (`ULT_TIMEOUT_S`). A forced kill of a spinning kernel may reset the GPU: run
  `link_check.sh` again before the next number.
