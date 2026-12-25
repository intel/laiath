# Branch H — Hang / Timeout (Process Alive, No Response)

**Status: PARTIALLY HARDENED.** Item 1 has a confirmed root cause from a real
LAIATH incident (file:line-backed). Items 2-4 are direction-only — check them in order, and
promote a bullet to a full ruling the first time an incident confirms it.
Items 5-6 come from the decision-tree audit (historical, file:line-backed).

## Symptom
A request never completes: no crash, no error, no wrong output — just no
reply. `/health` (and usually `/ready`) still return alive. CPU flat
(`blocked` / `gpu-wait`) or busy (`spinning`).

**Capture the stacks first (live-capture, audit fix: hang incidents were solved by hand-sampling
`/proc/<tid>/wchan`).** Run `proc_snapshot.py hang --tree <PID> --out <DIR>` (or `--case-tag <T>`;
`skills/debug/live_capture/SKILL.md`), or read the harness `CAPTURE kind=hang ... dir=... summary=...` line
when the timeout path already captured it, then open `<DIR>/summary.json`. Each thread and each group of
identical stacks carries a `class` token:
- `gpu-wait` (GPU-wait) — a top frame is a Level Zero / SYCL wait (`urEventWait`, `zeEventHostSynchronize`,
  `queueFinish`, ...). It looks like a spin in `/proc` (state R); only the stack separates it. The host is
  waiting for the GPU: look at GPU-side causes (item 5, [Branch J](branch-j-tdr-gpu-crash.md)).
- `blocked` — state S/D in futex / poll / read / WaitForSingleObject: a host deadlock or a wait on another
  thread (items 1, 2, 3, 6).
- `spinning` — state R in >= 2 samples with a changing or user-code top frame: a busy loop, not a wait.
- `unknown` — read the raw `s<k>-<pid>.*.txt` artifacts yourself.
Never attach on the race path of a timing race, to an external host process, or for a criterion/numerics failure
(`SKILL.md`); a capture triggered after the event fired (any signal) is allowed and does not perturb the race before it.
A deadline or join miss that was handled (the process kept running) is the Branch G paragraph in `SKILL.md`: read its
`CAPTURE kind=moment` dump first.
Linux DEVICE_LOST with no TDR: see Branch J `Linux: no TDR` (`proc_snapshot.py gpu`).

This is distinct from a Windows TDR/driver hang (`gather_tdr_info_skill`) —
that shape is a GPU-side crash/watchdog event with a dump artifact. This
branch is a host-side deadlock or silent stall with the process otherwise
healthy.

## Directions, in the order to check them

1. **Radix-replay deadlock — CONFIRMED (2026-06-26).** Symptom signature:
   flat CPU, `/ready` still alive, request just never returns. Root-caused to
   a deadlock in the Qwen3.6 radix prefix-cache **replay** path (not a
   generic scheduler stall). `LAIATH_FORCE_DISABLE_RADIX=1` fixes it —
   confirm by A/B: if the hang disappears with radix off, this is the cause,
   full stop, do not keep investigating. Reproduces via full in-order
   radix-ON replay of a real session (does NOT reproduce when the engine
   self-drives in a closed loop) — if you can't get radix-off to be
   decisive, capture the full request/response chain and replay it
   externally rather than trusting a live warm-server repeat.
   **Check this FIRST** — it's the only hang shape in this tree with a
   confirmed mechanism, and the fix is a one-line env var.

2. **GDN snapshot-pool exhaustion (direction only).** A starved snapshot
   slot can stall a request waiting on an eviction that never resolves.
   Enable `LAIATH_GDN_TRACE` and check `LAIATH_GDN_SNAPSHOT_{SLOTS,INTERVAL,POLICY}`
   / `LAIATH_GDN_RESERVED_LIVE` (see `laiath-env-flag-reference`,
   `skills/debug/laiath_env_flag_reference/SKILL.md`).

3. **NVMe-offload / expert-SSD-store stall (direction only).** Writers can
   block silently when the offload budget is exhausted. Check
   `offload_stats` from `/v1/stats` (Step 0 of `laiath-prod-incident-triage`)
   BEFORE assuming this is compute-side — `restore_misses` or
   `budget_evictions` climbing without bound is the tell.

5. **Batched-decode SSD hang (historical, fixed at HEAD; audit section 4,
   `cpu_buffer/newtest2/.../10-26-issue-1662/debug-graph-3.json:25` exp-v13-1, newtest0 -4).** The batched
   decode path (`batched_decode_n_sessions_lp_qwen`) lacked the `moe_forward_streaming_qwen` SSD branch, so
   the first batch of 2 read NULL+offset expert planes: a hang followed by DEVICE_LOST when
   `moe_ssd_enabled()`. The fix is present: `laiath/crates/laiath-engine-base/src/model/forward/qwen/batched_decode.rs:244-248`.
   Live signature if it recurs on a similar new batched path: every decode thread is `gpu-wait` in the
   batched-decode submit, and the first batch_size=2 never returns. Check that the new path takes the same
   streaming MoE branch as single-row decode.

6. **Join with a deadline that latches a fallback (audit section 4, newtest2 -8, -12).** A join with a deadline
   that times out latches its path off (a late party, an abandoned join leaves the waiting thread `blocked`). Walk
   Branch 0 VS7 first (the bound's source, the run environment against the reference, a bound A/B and an env A/B)
   before any instrumentation of the join. Then check the log line for the latch (for example
   `[moe_cpu] latched off reason=`): if it is present, the stall is the join and the latch, not the GPU. Find the
   join guard at the site where the branch's join is, not at a fixed file.

4. **Lock-file left by a crashed writer (historical shape, generalized).**
   The tier-3 SSD KV cache this was originally diagnosed against was removed
   (ABI v0.7), but the general failure mode — a crashed writer's cleanup
   path never running, silently defeating an eviction/lock mechanism — can
   recur in any new on-disk store. Check for stray lock/marker files under
   the configured `LAIATH_NVME_OFFLOAD_DIR` / `LAIATH_MOE_SSD_STORE_DIR`.

## Delegates
- `laiath-prod-incident-triage` (`skills/governance/laiath-prod-incident-triage.md`)
  Step 0 for the live `/v1/stats` read (items 2-3), Steps 1-3 for
  bundle/replay mechanics.
- `gather_tdr_info_skill` instead, if there's a Windows crash dump / driver
  event — that's a different symptom class, not this branch.
- `skills/debug/live_capture/SKILL.md` (`proc_snapshot.py hang`, the `CAPTURE` / `LIVE-CAPTURE` lines).
- `debug-decision-tree` [Branch F](branch-f-inconsistent-repeated-requests-radix.md)
  for the adjacent "inconsistent, not hung" radix-replay shape.

## Related
- Issue/incident: agent-client session hang, 2026-06-25/26 — the confirmed
  radix-replay deadlock in item 1.
