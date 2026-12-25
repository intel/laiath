---
wl_id: WL-15
wl_name: QWEN3.6-35B-A3B Weekly Soak -- 16-Session Sequential 96K Climb
last_reviewed: 2026-07-31
---

# WL-15: Weekly Soak Stress Test (16-Session Sequential 96K Climb)

## Summary

| Aspect | Value |
|--------|-------|
| **Model** | Qwen3.6-35B-A3B Q4_K_M + MTP (project convention: MTP K>=2) |
| **Server lifetime** | ONE process, never restarted for the duration of the case |
| **Sessions** | 16, SEQUENTIAL (not concurrent), each independent |
| **Per-session climb** | small context -> up to ~96K (source-dependent) via real conversation-history accumulation |
| **Trigger** | weekly, not nightly |
| **Budget** | ~4-4.5h projected (16 x ~15-16min/session, scaled down from the 128K estimate), 6h hard timeout as backstop |
| **Hardware** | Intel Panther Lake iGPU, Q4_K_M-RADIX-MTP-SOAK-96K profile |

## Why this WL exists

Every other WL case (WL-01..WL-13) is a burst: even WL-11, the deepest-context
case (128K), completes in ~15 minutes and restarts the server per case. Nothing
in CI keeps one server alive for hours, so degradation classes that only show
up after sustained state accumulation -- radix tree growth/fragmentation, GDN
pool drain, KV block leaks, and rare quality-garbage bugs that only manifest
deep into a long-running server's history -- have no coverage. This
case implements the soak design (one server process across 16 sessions).

## Why 96K, not the original 128K design (2026-07-31 revision)

The original design targeted a literal 128K climb. Deriving the CI profile's
capacity via `wl_capacity_model.py`'s inverse mode left only **+1.1MB**
headroom under the 27600MB safety target (`TOTAL PEAK 27598.9MB`) -- too
close to the hard ceiling for a production weekly job, and confirmed
practically risky by a live smoke run on this box (see below). The inverse
mode's `--pool-blocks` recommendation (3804) does not shrink with a smaller
`--max-ctx`, so lowering the target alone would not have freed memory --
`workloads/ci-profiles/Q4_K_M-RADIX-MTP-SOAK-96K.json` instead re-derives
`--pool-blocks 2000` against a `--max-ctx 108000` (still >= the FA-pool floor
for 96K, `pool_blocks*64=128000 >= 108000`), which drops `TOTAL PEAK` to
~25118MB -- **~2.5GB of real headroom**, not a razor's edge.

This was confirmed, not just calculated: a live smoke run (3 sessions, 20K
target) on this box, first with the inverse mode's flat `--pool-blocks 3804`
at a shrunk `--max-ctx`, hit a real `level_zero ... UR_RESULT_ERROR_OUT_OF_RESOURCES`
GPU kernel failure mid-decode -- because reducing `--max-ctx` alone does not
reduce the actual KV-pool memory footprint (that's controlled by
`--pool-blocks`, not `--max-ctx`). A properly re-derived `--pool-blocks`
(sized for the actual target, with real headroom) fixed it immediately.

Bonus: `meridian-archive` (~115K unique tokens) now comfortably clears the
96K target -- under the original 128K target, even meridian fell short
(~119K reachable at best, under conservative reply-size assumptions),
meaning literally NO source could satisfy `reached_target` in production.
At 96K, meridian reliably does.

## What it does

`SoakClimbRunner` runs 16
sessions back to back on the SAME server process. Each session:

1. Starts with a fresh anti-cache prefix (deliberate -- without it session N
   would radix-hit session 1 and the tree would never grow, the exact leak
   class under test).
2. Is assigned ONE of 4 distinct source documents round-robin
   (`corpus_sources[(session_idx-1) % 4]`) -- `meridian-archive`,
   `edge-computing-doc`, `autonomous-vehicle-report`, `code-handler-module`
   (all VERBATIM extracts of existing repo fixtures, mechanically chopped
   into ~15 non-repeating chunks per source -- see
   `gen_wl-15_soak_prompts.py`). Content diversity across sessions catches
   content-dependent quality-garbage bugs that testing one document's shape
   16 times would miss.
3. Sends turns that each append the NEXT un-consumed chunk of its assigned
   source plus a fixed grounding question. Real conversation history
   accumulates turn over turn, so context climbs -- but a session NEVER
   repeats a chunk: once its source's ~15 chunks are exhausted the session
   ends cleanly (`corpus_exhausted`) instead of wrapping back to earlier
   (already-summarized) content, which would otherwise contradict the
   runner's own "don't repeat" prompt instruction. `meridian-archive`
   (~115K unique tokens) comfortably clears the ~96K climb; the 3 smaller
   sources (~20K-43K tokens each) are EXPECTED to end via `corpus_exhausted`
   well under 96K -- see `soak_climb.py`'s module docstring for the exact
   arithmetic on why finer chunking cannot fix this (a source's total
   unique-token budget is fixed regardless of how it's chunked).
4. After EVERY turn (clean or not), pulls `GET /v1/admin/debug/dump?level=summary`
   (an admin route, mounted only when the server is launched with `--enable-admin`; off by default, no authentication)
   and attaches it to that turn's already-recorded interaction -- the PRIMARY
   observability mechanism (not periodic-only, not error-only), because most
   quality-garbage output is a clean HTTP 200 with wrong tokens, not an engine
   error.
5. On any non-clean turn classification (503/capacity_exhausted/context_overflow/
   hard_error), escalates to `level=full` before ending the session early.

## Success definition (coordinator decision, 2026-07-31)

A session counts toward `sessions_completed_min` if it climbed CLEANLY all
the way through its assigned source's available content — `reached_target`
(hit the literal 96K number) OR `corpus_exhausted` (ran cleanly out of its
source's unique chunks first) — with zero non-clean turns. It does NOT need
to hit a fixed 96K token count: given the real, fixed content budgets above
(~20K/43K/43K/115K tokens depending on source), requiring every session to
literally reach 96K is not achievable for 3 of the 4 sources, and isn't the
honest success criterion here. Only a non-clean classification (hard_error,
capacity_exhausted, context_overflow, ...) or the safety-valve turn cap
excludes a session — genuine failure/truncation signals, not "this source is
smaller than 96K." `sessions_reaching_target_ctx` (the literal-96K-only
count) remains separately tracked as a useful signal, but is NOT the gate.
This is intentional given the content-diversity design (Content diversity
section above), not a bug to fix later.

Gates: `sessions_completed_min` (as redefined above) / `graceful_rejection_or_completed`
/ `no_hang` are hard-failing. Matched-context-bucket TTFT/TPS drift ratios
(session N vs session 1 at the same context depth) and session-start
GDN-free/KV-free/radix-node-count scalars are WARN-only until real weekly
runs establish real spread (locked decision, prd.md sec.5.3) -- an absolute
TPS floor can't see "session 10 got slower at the same depth as session 1,"
which is the actual point of this test.

## Local smoke testing

`LAIATH_WL15_SESSION_COUNT=2` (or 3) overrides the production 16-session
default for fast local iteration (does not change the locked production
default). A real live smoke run (3 sessions, scaled-down 20K target,
`--pool-blocks` shrunk further for speed) on this box validated the full
mechanism end to end: per-turn debug-dump capture (rich, correlated to each
turn's interaction) and `replay_trace.py`'s slice-a-middle-range-and-replay
workflow both work correctly. That run also caught and fixed a real bug in
`replay_trace.py` (a status-line regex that didn't tolerate the `http` crate's
`"200 OK"`-style reason phrase, silently breaking all response-body parsing)
-- found only because it was run against a real trace, not offline mocks.

A 16-session offline mock (round-robin over the real 4-source fixture, all
turns clean, at the production 96K target) was re-run against the actual
shipped fixture after this revision and confirmed real: `sessions_attempted=16`,
`sessions_cleanly_completed=16`, `sessions_reaching_target_ctx=4` (exactly
the 4 meridian-assigned sessions, `final_prompt_tokens~=100898` each, all via
`reached_target=True` at turn 13; the other 12 sessions end via
`corpus_exhausted` at their source's real ceiling: `~43839`/`~43867`/`~21426`
tokens for edge-computing-doc/autonomous-vehicle-report/code-handler-module
respectively). `sessions_cleanly_completed=16 >= 14` (the gate threshold)
would PASS on its own -- confirming the gate is neither vacuous (every
session made real clean progress through 13-15 turns) nor impossible to
satisfy for every source (meridian genuinely can hit the literal target now,
unlike under the original 128K design, where it fell short).
