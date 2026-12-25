---
type: reference
---
# Invariant checklist (plan reads this for every ME/FE/BF task)

Principle: a feature test states `for all x in AXES(model): contract(engine(x), reference(x))`. AXES are enumerated from the GGUF (and HF dir), never typed. The reference is independent of the code under test (HF tokenizer, Python Jinja2, HF forward, a noise model, the byte count of the tensor list). A new model runs the same generic cases; a case is added only for a NEW contract, never for a new bug or model. A negative control is a generic mutation of one axis (`mutate_<axis>`), not a replay of a past bug.

## Axes
| axis | enumerated from | consumed by |
|---|---|---|
| A1 template input grid | jinja AST free variables (`enable_thinking`, `tools`, roles, `tool_calls`, `reasoning_content`, `add_generation_prompt`) x {omitted, falsy, truthy, typed} | R1, TH1 |
| A2 token table | `tokenizer.ggml.token_type`, bos/eos/pad/eot ids, `add_bos/add_eos`, HF `added_tokens`, `generation_config.eos_token_id` | T1, T2, S1, SM1 |
| A3 pre-tokenizer and normaliser | `tokenizer.ggml.pre`, `add_space_prefix`, byte-fallback presence | T1, T3 |
| A4 layer inventory | probe `layer_kinds`/`block_kinds`, tensor type per role, head dim, GQA ratio, tied embedding, `expert_used_count`, recurrent state dtype | N1, RF1..RF3, D1, MR |
| A5 stop set and decode sites | A2 stop ids; the engine token-emitting sites (listed from source) | S1..S3, MR |
| A6 template identity | sha of the rendered-template text, never the arch string (qwen35moe is shared) | registry key, R1, R2, TH1 |
| A7 schema algebra | JSON-schema type set {bool,int,number,string,enum,null,array,object,nested,optional}; tool-format parsers present | P1..P5 |
| A8 outcome algebra | the engine finish/outcome enum variants (listed from source) | F1, ST1 |
| A9 split points | every byte/char boundary of a generated string (exhaustive <= 256 B, seeded sample above) | ST1, P2, TH2 |

## Invariants (id | contract | axes | rejected weaker alternative | GPU-free)
| id | contract (any model) | axes | rejected weaker alternative | GPU-free |
|---|---|---|---|---|
| T1 | `encode_engine(s) == encode_ref(s)` and `decode(encode(s)) == s` for non-special text | A2, A3 | fixed fixtures per model | yes |
| T2 | special-token table (ids, types, bos/eos/pad/eot, add flags) of GGUF == HF | A2 | spot check of eos only | yes |
| T3 | pre-tokenizer family and normaliser are in the implemented set; unknown fails closed | A3 | silent default | yes |
| R1 | `render_engine(msgs, vars) == render_ref(msgs, vars)` byte-equal over the grid | A1 | corpus whose generator always writes the key (hid the omitted cell) | yes |
| R2 | GGUF template text == HF template text modulo declared normalisation (line endings) | A6 | golden taken from the GGUF itself | yes |
| TH1 | thinking default is a function of the rendered generation prompt, never the arch string; omitted key defers to the template; reasoning split is a partition (`reasoning ++ markers ++ content == raw`) | A1, A6, A9 | per-arch default table | yes (live check is MR) |
| S1 | `stop_decision(token, pos, stop_set, request)`: stop token stops at every pos; non-stop token never stops; no positional dependence without `min_tokens` | A2, A5 | single-position example | yes if CPU-callable |
| S2 | mask never changes a token not masked by design: `select(logits, mask) == argmax(logits)` unless argmax is in the mask set | A5 | none beyond the property | yes |
| S3 | every token-emitting site routes through the shared stop function and the shared constrained-decoding mask | A5 | testing one site | yes (source-level) |
| S4 | every id the GGUF declares as end-of-generation (primary eos plus vocab tokens whose text is a registry `eos_like_texts` entry) is in the engine stop set, else the registry row's `accepted_diffs["A2.stop_set"]` records it with a reason; bos never stops | A2, A5 | re-deriving the stop set in a second copy; asserting only the primary eos | yes (GGUF-bound, GPU-free) |
| P5 | constrained decoding never emits outside the grammar language at any state incl. terminal (mask error is an error, never "unconstrained") | A7 | none beyond the property | yes if callable |
| D1 | dtype x role x head-dim x GQA dispatch is total: every used combination selects a kernel or load fails closed; no default arm | A4 | none (guard = RF3 counter + load check) | partly |
| F1 | finish_reason is a total function of the outcome enum; error outcomes never map to `stop`; tool-call promotion explicit | A8 | asserting the 3 known values | yes |
| ST1 | `assemble(stream(x)) == nonstream(x)` for content, reasoning, tool_calls, finish_reason, usage; frames validate; terminal ordering | A9, A8 | one canned stream | yes (mock engine) |
| P1 | `parse(render_ref(tool_calls)) == tool_calls`, types preserved | A7 | hand-written fixtures per model | yes |
| P2 | parse is split-invariant: stream parse == whole parse | A9 | none beyond the property | yes |
| P3 | grammar language is a subset of the parser language and constrains every schema type | A7 | only bool/int checked | yes |
| P4 | `supports_tools(arch)` equals (a parser exists and P1 passes), else `GUARD-NA reason=` | A7 | assumption recorded as fact | yes |
| N1 | per-layer cosine to HF >= `floor_l = 1 - k*(u_act^2*c_l + e_w^2*n_l)`; final top-1 equals HF or the top1-top2 gap is below the noise bound (`k` PROXY until measured; interim floor 0.98) | A4 | hand-set 0.98/0.999 | no |
| MR | greedy output equal: solo == batched, chunked == unchunked, prefix hit == miss, spec on == off, stream == non-stream (live) | A4, A5 | separate per-feature end-to-end cases | no |
| SM1 | output validity: no control-token text, no n-gram repetition above a bound, stop within max tokens, short answers terminate | A2, A5 | hard-coded marker list | no |
| LB1 | not an ME tier: the ME 2c tier is structural (C-TIERS 2c), no task score | per task | a task-score bar as an ME gate | no |
| RF1 | bytes per token = sum over tensors touched (active experts, tied embedding once for the head, recurrent state read+write, KV bytes) from the GGUF tensor list | A4 | typed bandwidth or per-model byte table | yes |
| RF2 | measured decode tok/s <= bound * (1 + tolerance); exceeding means the basis undercounts | A4 | none (impossibility check) | no |
| RF3 | kernel-fallback counter is 0 across the dtype x head-dim x GQA combinations used | A4 | none | no |
| RF4 | decode is graded against the tier-penalized roofline (per-card raw TPOT tier, batch x verify-width decay, multi-card take-the-larger; S-311 achievable-roofline-penalty.md) | A4 | flat percent of the raw roofline (no-penalty roofline) | no |
| RF5 | prefill is graded at the clock of the same run's real prefill (PERF_CLOCK, card auto-detected from the server process); no valid clock -> PERF_CLOCK_WARN, assumed factor 0.75, still graded | A4 | nominal-clock prefill bound; silent factor 1 | no |

## Questions plan answers in plan.md (ME/FE/BF)
1. Per axis A1..A9: which axis values does this model introduce that no generic case enumerates (new template variable, token type, pre-tokenizer family, layer kind, dtype, head dim, tied embedding, stop id, template shared with another arch string, new outcome variant, new tool format)?
2. Per invariant id above: `applies` or `GUARD-NA reason` (file:line or printed line).
3. Is the reference independent of the code under test?
4. Does every bound come from a derivation, a spec or a measurement on the shipping path (state which)? A fixed floor, window or threshold is never changed to make a test pass.
5. Which uncovered invariant below does this model exercise, and who owns it?
6. A violated invariant that no row covers is added to the table by plan, never patched with a bespoke case.

Anti-waiver: "unlikely", "same as Qwen" and "covered by BFCL" are not reasons for N/A.

## Uncovered invariants (named, with owner; not OK)
- capacity, no OOM within the memory formula (7d746e58c, 9d052524c, 38df21b64, 6076a4485): owner task 05-14-pool-radix-lifecycle-test-matrix
- kernel memory safety and sibling-dtype asymmetry (b6c1a9670, 0a5c8c4e0, UAF): owner kernel-design-impl tests
- tokenizer throughput (70a151a5c): owner perf, no invariant yet
- client-SDK compatibility of streams (real SDK absent): owner none yet
- wiring completeness, capability advertised but unreachable (8f79e0806, e8e95ee3e, b79339321; P4 covers only tools): owner none yet
- spec-decode live behaviour beyond MR; TurboQuant write path (d95d4d997 and 5 more): owner outside the Level-1/2 set
- test-oracle misreads (31ce0d488, 380d98da9, bb8039681, ced79df2c, e0bc3cb2f): addressed by principle 3 above, not by a test

## Appendix: sha to invariant matrix (subject-line evidence; use: a past fix with no row signals a missing invariant)
| shas (class) | invariant @ axis |
|---|---|
| 26c083f78, 153dc44d3, ed1426312, 9edb35eac, ea4c90228, 65efedb22, 8fe1a076c, 985bc45f0 (stop mask per decode site) | S1, S2, S3 @ A5 |
| 0ad76dc07 (grammar terminal -> unconstrained), a68776867 (MTP skips grammar) | P5, S3 @ A5/A7 |
| 321232c7a, c91481198, ddfd4e415, 8ec84e8a0, e0bc3cb2f, cef925393 (thinking default/split) | TH1 @ A1, A6, A9 |
| 359acd37d, 91c77bfb4, a49b29aa4, 233d61d5a, 2963581c3, d2cf7cd0b (template port, tojson, undefined) | R1 @ A1 |
| 447833f01, OBS-2 CRLF, gemma4 CRLF twin, Unsloth 8057 vs 7764 B | R2, P4 @ A6 |
| 14e70aff8, 63747c0f7, 056278d59, d4b222c5f, Tekken, MiniCPM Thai/Bengali merges, Bug 2a, Qwen3-8B mask_token | T1, T2, T3 @ A2, A3 (d4b222c5f also ST1 @ A9) |
| 19825c8c2, f15fac0b7, 7e91e6933 (coercion, grammar bool/int) | P1, P3 @ A7 |
| a81de6c5a, 00f9fc3c4, 834e1014b, d2993e9b1, 6065b2cd3 (finish_reason, admission) | F1 @ A8 |
| 95efdc90d, dc8938ecd, hermes JSON->qwen_xml (stream vs non-stream parser) | ST1, P2 @ A9 |
| 60fc07c29, 8ad7482d0, de48aea2c (SSE shape, chunk boundary) | ST1 @ A9 |
| 7f4b5bdba, f0935eed3, fe79b3568, 7069f5720, ca6daf285, b560cf60e, d19cc3511, f450f0280, be10dc7ac, 231f0e6ec, 438f03c8e, ef4be66d5 (carrier/recurrent precision, tail chunk) | MR, N1 @ A4 |
| 1637ca050, d327d09b0, f092b40fc, 6f5c2fa2d, bcd7ce5c8, 3090fef9b, 52b89215c, df29ca906, fb781446a (per-arch math) | N1 @ A4 |
| 5a3134057, d3cbfeb3c, 36fb34847, c60030ad8, 6c8a25206, 2269cce6a (nondeterminism) | MR |
| 3162a49ea, 4c0254a63, fd63f023f, 9069af823 and ~30 more (radix/snapshot) | MR @ A4 (partial; owner 05-14 task) |
| 21815a934, c8a5bfbe7, 4ce73d5f2, 0077594d4, ee4e7f073 (roofline basis) | RF1, RF2 @ A4 |
| 550bb0e20, 34543e4b9, 02c20311e, 3f2314312, 6c7fff91c (scalar fallback); #1004 four sites, #1006/#1014, 21f92f4d0 (dtype dispatch) | RF3, D1 @ A4 (D1 partly uncovered) |
| sanity_smoke HTTP-only gate, G02, G05, B00, c06e20ff5, 8b9842db5, c57aca424 (criterion too weak/wrong) | SM1, N1, LB1 |
| 31aaf0a0c, 438f03c8e, 606e6a691 (numerics misread as EOS/tokenizer) | N1, MR run before any mask or tokenizer change; S2 separates the cases |
