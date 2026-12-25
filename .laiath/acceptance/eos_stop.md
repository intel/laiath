---
type: reference
---
# eos_stop design record

## Requirement
S1/S2/S3 (stop-semantics contract, prd Decision 2026-10-28): a token in the model's stop set ends generation at every position (S1); no positional dependence unless the request sets `min_tokens` (S2); every decode site decides stop through the one masking function `eos_mask_min_tokens` (S3).
Engine decision under test: EOS masking default is OFF for every arch, an arch opts in with a recorded reason. Current default `unwrap_or(4)` at `laiath/crates/laiath-engine/src/state.rs:15027`.

## Key technique
Option B' (plan Q12): a static site scan (A5). The engine has no shared stop fn (the check is inline at 7 sites), so the scan enumerates every decode site that reads the mask env and reports routed=yes/no.
Axes: A5 decode sites (from the engine source tree, anchor files state.rs and mtp_qwen.rs must yield sites, so the scan cannot be vacuous); A2 stop ids (from the GGUF special-token table, registry guard).
Reference: the source text itself; the gate (V10) enumerates, the strict twin (V12) expects red until the fix task lands.

## Trade-off
rejected: a runtime property test over stop ids x positions x non-stop tokens now, because it needs the shared stop function, which only the production refactor creates.
The refactor, the S1/S2 property tests and the default change to 0 belong to the separate EOS fix task (Q10); this task lists S1/S2 as uncovered with that task as owner.
rejected: a positional mask by default (the old 4-token window): it was a workaround for a numerics symptom, so it hides a real stop token.
Not caught here (owner: EOS fix task): S1, S2

## Catches
S3 @ A5 unrouted decode site: `eos_stop_sites_enumerated` (routing state printed per site; the strict routed=no failure is case V12)
S4 @ A2 x A5 stop-set coverage: every id the GGUF declares as end-of-generation (`tokenizer.ggml.eos_token_id` plus every vocab token whose text is in the registry eos_like_texts) must be in the engine stop set (eos_token_id + `eos_like_ids()` + `extra_stop_tokens()`), else the row's `accepted_diffs["A2.stop_set"]` records it with a reason; bos must not stop. Key technique: read the GGUF-declared set and compare it with the production accessors (registry_stop_set_covers_eos_like, `STOP-CHECK` lines). Rejected weaker alternatives: re-deriving the stop set in Python (a second copy of the derive fn passes while the engine is wrong) and asserting only the primary eos (ca8556705: Qwen `<|endoftext|>` leaked because only one eos was declared). Eot, pad and generation_config are report-only.

## Negative control
`mutate_a5_unrouted_site` feeds the scan a synthetic source where one read of the mask env sits outside the routing fn; the scan must report it routed=no.
`mutate_a5_field_init` feeds the scan a struct-literal field init and a field declaration; only the init is a site.
`mutate_a5_positional_mask` (a position-dependent mask added to the stop fn, S1 must fail) is dropped: it needs the shared fn, fix-task scope.

## Cases
ULT: `cargo test -p laiath-engine eos_stop` in `laiath/crates/laiath-engine/src/eos_stop_scan.rs`
Strict twin: `LAIATH_STOP_SITES_STRICT=1` (V12, expected red until the fix task); gate V10 enumerates.
Design guard: `.laiath/scripts/tests/_test_feature_design_records.py`
