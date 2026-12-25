# Branch I — Startup Failure / Unhealthy At Launch

**Status: items 0 and 1 hardened (#1490, 10-20 CPU-expert), rest direction-only.** Promote a bullet in the
"Directions to check" list to a hardened ruling the first time a real LAIATH
incident confirms it with file:line evidence.

## Symptom
`laiath-api` fails to start, exits non-zero during load, or `/health` never
turns green (as opposed to going green then later failing — see
[Branch H](branch-h-hang-timeout.md) for the "was healthy, now stuck" shape).

## Item 0 (hardened, #1490) — config/driver bugs, cheapest-first

#1490's C13 case took 8 layers / 26 debug-graph experiments to reach its real
engine bug; layers 1-7 were ALL config/driver bugs of this shape, each found
by a full ~300s scenario rerun where a 10s canary/minimal probe would have
sufficed. Check these, in this order, before treating a startup failure as a
new/unknown bug:

1. Stub build missing `--features sycl,http`.
2. Missing/stale rpath (a stale `laiath_engine.dll` from a previous build).
3. Windows `engines.toml` path resolution.
4. Client base-URL double prefix (e.g. `/v1/v1`) between the driver's
   `ApiClient` and the server route.
5. A required request field missing from the driver's payload (e.g.
   `pin_ttl_ms`).
6. A duplicate CLI flag surviving profile-default merge (e.g. two
   `--max-concurrent` values).
7. Pool-capacity arithmetic: `pool_blocks * block_size_tokens >= max_ctx` not
   holding for the profile in use — run `validation_status.py lint` (the
   config lint from R4) before a GPU run to catch this statically.
8. `CANARY_GPU` enumerates no GPU (audit: newtest2 graph-base): the canary itself ran without a device, so a
   canary pass or fail says nothing about the engine; check `sycl-ls` / the device selector in the canary env first.
9. The engine manifest points at a missing engine library (audit: newtest2 resolve_session:1264): check that
   every path in the manifest exists before reading any load log.
10. `host_budget` off-table (audit: newtest0 -3): the configured budget is not a row the profile table knows.
11. Startup refusal text lives in the server log. Before any rerun, read the case log `SERVER_EXIT` /
    `SERVER_TAIL` lines (me_client) or the server-log tail; a `ConfigUnsupported` text such as
    `inkling2_loop: LAIATH_POOL_BLOCKS=128 is below the minimum 129` is a case-argument finding (Branch 0 env /
    TESTSET-WRONG), not an engine bug. Incident: S2Q V05h 20261216T045426Z.
12. Counter-example (audit): Decision-model V10 canary 400 was a real engine defect, not config. Items 1-11 are
    cheapest-first, not exhaustive; when the raw 400 body names an engine field, do not stop at Branch I.

**Rule: for any item-0 match, rerun ONLY the canary/minimal probe to confirm
the fix — never the full scenario** (Step 3.5 of the `debug` agent).

## Item 1 (hardened, task 10-20 V22/V20) — order-10 fragmentation guard refusal

Shape: the box guard refuses boot (`GUARD ... ok=0 order10_mib=X need_mib=Y`)
while MemFree is ample, usually after long uptime or after heavy runs.

1. This is a host precondition, not a product bug: do not edit product code.
   (Check first that the guard code is byte-identical to the last passing
   task's, and that the need matches the rung: `guard_need_bytes` = rung
   pinned + margin.)
2. Look at what pins the blocks: `/proc/buddyinfo` order-10 count, a page-frame
   scan (`/proc/kpageflags`) per order-10 block. V20: 1649 near-free blocks
   held only by about 25 MB of LRU pages; `pgmigrate_success` 3428 vs 38417
   fails, so plain compaction is not moving them.
3. Action, cheapest-first: `sync; drop_caches; compact_memory`; then a short
   1 GiB hugepage allocate-and-release; then fill 2 MiB hugepages to
   (MemFree − 2 GiB) and release them (V20: order-10 5004 → 6399 in 2 s);
   then if swap is in use, a swapoff/swapon cycle so swap-used is under the
   TTM lease limit (64 MiB). Never with a server alive; no reboot; no
   `--force`.
4. The defrag lives in the box tool (`hp_wd.py` `do_prep`); an edit there makes
   the probe key stale: run `validation_status.py probe` (never `--force`),
   then the case.
5. A heavy rung that then fails `host_budget` / `table off` with the guard green
   is a different defect: the reference data's precondition (raised TTM limit
   per rung) was never established by the driver or plan: [Branch 0 VS1](branch-0-signal-test-env.md).

## Further directions to check, roughly cheapest-first (not yet hardened)

1. **Known build/launch footguns.** Missing cargo feature, a stale
   `laiath_engine.dll` left from a previous build, `icpx` not on `PATH`,
   `setvars.bat` failing, or MSYS stripping `System32` from `PATH` — these
   are already documented, named failure modes (see the `debug` agent's
   build/run fallback note). Invoke `laiath:build-laiath-api` /
   `laiath:start-laiath-api` via the `Skill` tool and check its documented
   footgun list BEFORE treating this as a new bug — most "won't start"
   reports are one of these.

2. **Weight-load failure.** GGUF path wrong, sha mismatch, or a quant/dtype
   combination the engine build doesn't support (dead dispatch arm, a
   sibling-tensor dtype-symmetry assumption that doesn't hold for this
   model) — see [new-model-dtype-enablement.md](new-model-dtype-enablement.md)
   if this is a newly-enabled model rather than a previously-working one.

3. **SYCL / Level-Zero init failure.** `sycl-ls` returns empty, or picks the
   wrong device (iGPU vs dGPU) — check `xpu-smi discovery` and compare
   against the intended `--device`/engine-select config.

4. **Port or lock conflict.** A previous `laiath-api` process still holds
   the port (`pgrep -a laiath-api`), or a stale lock/marker file from a
   crashed prior instance blocks re-init.

5. **Request guard refusal.** `403 forbidden: Host ... not allowed` or
   `Origin ... not allowed`: the client sends a non-loopback `Host` or a browser
   `Origin`. Use a loopback URL, add `--allowed-host <HOST>`, or allow the origin
   with `--cors-origin <origin>`.

6. **Admin route 404.** `404 ... (admin routes need --enable-admin)`: the server
   was started without `--enable-admin`; restart with it, or stop calling the
   admin route.

## Delegates
- `laiath:build-laiath-api` / `laiath:start-laiath-api` skills for the
  known-footgun list (direction 1).
- `debug-decision-tree` [new-model-dtype-enablement.md](new-model-dtype-enablement.md)
  for direction 2 on a new-model enablement.
- `laiath-prod-incident-triage` Step 0 — if `/health` fails, that skill
  says to skip straight to its Step 1 crash-bundle collection rather than
  live-signal reads (there's no live server to read from yet).
