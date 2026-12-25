# Debug Decision Tree — Directions, Adjacent Rulings & Related Skills

Extracted from [../SKILL.md](../SKILL.md) to keep the entry skill compact.

## Directions (sparse coverage — not yet hardened)

The branches in `SKILL.md` are deterministic *phenomenon → next action* rulings,
each backed by a real LAIATH incident with file:line evidence — that's the
strongest form this tree can take, and it's why it beats a generic tree for
the correctness-bug space it covers. But a deterministic ruling only exists
where an incident has already hardened it. For symptom classes LAIATH
hasn't yet accumulated enough incidents in, a *phenomenon → candidate
directions* entry — weaker than a hardened branch, but strictly better than
no routing at all — closes the gap until a real incident promotes one of its
bullets to a full branch. These (G, H, I) are written against LAIATH's actual
knobs/endpoints; **promote a bullet to a lettered branch above the first
time an incident confirms it**, don't leave the promotion for later.

Status of the direction-only rows in the routing table: G item 0 hardened (per-layer added cost), rest direction-only;
H item 1 hardened, rest direction-only (now with live stacks); I items 0-1 hardened
(#1490, order-10 guard), rest direction-only.

---

## Adjacent rulings (same category, not in the core tree)

These belong to GAP-05 and frequently co-occur — consult when the core branches don't fit.
Full text: [../branches/adjacent-rulings.md](../branches/adjacent-rulings.md) (hang-vs-idle
classification, memory-footprint three-way comparison, TQ divergence isolation, 2-session
MTP vs single-session AR).

### New-model / new-dtype-combination enablement (codified from #1004, #1006/#1014→#1015)

Bugs specific to enabling a model whose tensors combine quant dtypes in a combination never
exercised before (dead dispatch arms going live, sibling-tensor dtype-symmetry assumptions,
use-after-free guards missing a populated-field variant, scalar-fallback perf gaps). Full
text: [../branches/new-model-dtype-enablement.md](../branches/new-model-dtype-enablement.md).

---

## How to apply

1. **Name the symptom precisely** — AR vs MTP, early vs late divergence, uniform vs positional,
   step-at-a-boundary vs gradual, consistent-wrong vs inconsistent-across-repeats.
2. **Walk the tree to the FIRST suspect** — do not open a component the tree didn't route to.
3. **Reproduce with the exact failing config** (right args/profile that hit the failing path —
   different args may miss the code path and give false confidence). If the symptom only shows
   up on a persistent server across repeated requests, reproduce on a **fresh process** first
   (Branch F) before trusting any warm-server repeat as a clean trial.
4. **Read the complete reference** for the suspect module before concluding.
5. If routed to Branch E, find G1/G2 as two separate conditions and run the bisection
   (compare the suspect stateful component's own output at a coincidence point) before
   guessing which buffer is stale.
6. State the root cause with file:line evidence — then fix.

## Related skills

- `laiath-env-flag-reference` (`skills/debug/laiath_env_flag_reference/SKILL.md`) —
  lookup table for which `LAIATH_*` env var to flip once you already have a
  direction from this tree. Load on demand only when you need the exact flag name.
- `skills/debug/live_capture/SKILL.md` — live-process stacks / GPU dump capture (Read it; Branch H and J).
- `embargo/skills/debug/gather_tdr_info_skill/SKILL.md` (internal only) — crash / hang / TDR dump analysis (different symptom class from Branch H's host-side hang).
- `skills/pipeline/laiath-decision-handbook.md` — the classify-then-resolve handbook (AR-1); this tree IS its GAP-05 branch.
- `/laiath:quality-debug-flow` (`.claude/commands/laiath/quality-debug-flow.md`) —
  the upstream ordered procedure that enters this tree at Branch A (MTP-verify, step 3)
  or Branch B (KV, step 2); use that skill as the entry point for multi-turn quality
  investigations.
- `laiath-prod-incident-triage` (`skills/governance/laiath-prod-incident-triage.md`) —
  Branches G/H/I lean on its Step 0 live `/v1/stats`/`/v1/metrics` reads and its
  bundle/replay steps; use that skill as the entry point for a live-server incident,
  which then routes into this tree once the symptom class is known.
