---
type: arch_decision
---
# Capability model: per-subject capability table, staged roadmap, epic handoff

Status: design reference. Authoritative sources are the files named in each section; this page only explains how they fit together. It is not a feature-registry row (`docs/features/feature-registry.yaml` semantics are unchanged).

## Why

Enabling a model used to leave capabilities (tools, logprobs, batched decode, radix cache, ...) without an explicit decision. The capability table makes every capability of a subject carry one recorded decision, the roadmap splits the work into stages, and the epic structure runs each stage as its own task in its own session.

## 1. Capability table (`scope.json`)

Optional top-level keys of `scope.json` (schema `laiath.scope/v2`; absent keys validate unchanged). They are sealed by the scope digest, so `plan` cannot change them.

- `capabilities[]`: row `{id, state, evidence, stage?, user_quote?, user_quote_source?, platform_sensitive?, platform_overrides?, evidence_kind?, method?, method_reason?}`.
  - `state`: `n/a` (subject lacks it), `include` (default when the subject has it), `deferred` (needs a `stage` that exists in `roadmap` and lists the capability), `excluded` (only with a verbatim `user_quote`, except an `opt_in` node, which may be `excluded` without one; `user_quote_source: chat` means the quote is in `scope/request.md`, otherwise it must appear in the prd text).
  - `evidence`: GGUF analysis (tensors, chat template, special tokens) or engine code (`engine:<anchor>`).
  - `platform_overrides[]`: `{platform, state, stage?, user_quote?}`; the platform id must exist in `platforms[]`.
- `roadmap[]`: stage `{id (^S\d+$), title, depends_on, exit_criteria, capabilities}`.
- `platforms[]`: open set `{id, kind iGFX|dGFX, offload_tiers derived from kind (iGFX 2, dGFX 3; not an input), memory_gb?, compute_tops?, bandwidth_gbs?, eu_count?, pcie_link?, source user|tool}`. Never numeric limits; those are plan-derived per platform.
- `capabilities_subject`: `{kind: model|feature, id}`. Model subjects are fully designed; a feature subject carries a path roadmap (stages with `path`, `path_parts`, `score`; top-level `feature_modules`, `paths_dropped`), see `docs/architecture/feature-enable-paths.md` (no probe, no per-feature state file).

Rules: a capability the model has is `include` by default; thinking and tool calling are required whenever the model has them; scope never invents `excluded` (except for opt-in nodes, which are `excluded` by default); the opt-in row (`turboquant_kv` only; vision is staged by default when the model has it) is staged (`include` or `deferred`) only when the user explicitly asks, with the request copied verbatim into `user_quote`; the user reviews and overrides the drafted table. `mtp_spec` names exactly one speculative-decode method in `method` (one of the graph node's `methods`: mtp, dflash, dspark); mtp when the model has an MTP head; otherwise scope chooses from the evidence and writes why in `method_reason`; a method the user names is copied verbatim into `user_quote` and wins.

Validator: `.laiath/scripts/scope_validate.py`, function `capability_findings`, rules `scope-capability-form`, `scope-capability-quote`, `scope-capability-optin` (an opt-in row include/deferred without a found `user_quote`; only for model scopes created after `ROADMAP_RULES_SINCE`), `scope-capability-incomplete` (every graph capability has a row), `scope-capability-platform`, `scope-roadmap-form`, `scope-roadmap-order`, `scope-roadmap-platform`, `scope-roadmap-deviation`, `scope-fit-unsettled`, `scope-spec-method` (the `mtp_spec` row include/deferred needs a graph method, and a non-mtp method needs a `user_quote` or `method_reason`; only for model scopes created after `SPEC_METHOD_SINCE`). They fire only when the keys are present. Ids are namespaced (`cap:`, `stage:`, `plat:`) for duplicate detection.

## 2. Capability dependency graph

`docs/architecture/capability-graph.json` (schema `laiath.capability-graph/v1`) is the single source of capability ids: 17 nodes (ar_decode, thinking, tool_calling, logprobs, streaming, completions_api, mtp_spec, radix_cache, batched_decode, max_concurrency, long_context, turboquant_kv, vision, plus the four M4 nodes moe_expert_offload, chunk_prefill, cascaded_decode, scheduler). Each node has `layer`, `depends_on`, `preconditions` (text plus `path:line` anchor), `platform_sensitive`, `probe_signal`; optional `opt_in: true` (turboquant_kv only: staged only on an explicit user request) and `stage_after: [ids]` (soft stage order: when a listed node is already staged, its stage is added to this node's stage `depends_on`; unlike `depends_on` it is never a hard prerequisite and is not checked by `scope-roadmap-order`; each id must exist and sit in an earlier layer, checked by `validate_graph`). `batched_decode` has `stage_after: ["mtp_spec"]`. `mtp_spec` also carries `methods: [mtp, dflash, dspark]` (priority order): it stands for one spec method, not one engine path.

M4 nodes: `moe_expert_offload` (layer `offload`), `chunk_prefill`, `cascaded_decode` and `scheduler` (layer `concurrency`) carry `api_gated: false`: no request-level gate exists for them. Only `cascaded_decode` is `status: planned` (no engine code exists; it probes `n/a`); the other three are implemented in the engine and probe `include` with `engine:<anchor>` evidence.

Directions: the top-level `directions` map groups layers into the directions the analysis summary reports: `ar` = api, core, context; `spec` = spec, spec_draft (an empty reserved layer; dflash and dspark are `mtp_spec` methods, not nodes, so nothing is staged there); `cache`, `concurrency`, `concurrency`, `kv`, `offload`, `vision` = the layer of the same name. `capabilities.directions()` returns the map; the analysis summary (see `docs/architecture/epic-summary.md`) repeats it.

Helper `.laiath/scripts/capabilities.py`: `load_graph`, `validate_graph` (unique ids, existing deps, acyclic, anchor files exist), `CAPABILITY_IDS`, `derive_roadmap(rows, graph, platform_ids, fit_verdict, *, stage_rules=True)`.

Finding recorded in the graph: batched decode and radix cache share a layer-type classification (Mamba2/MoE collapse to `LayerType::Gdn`, `config.rs:637`) but not a precondition. Radix needs Mamba snapshot slots; batched decode needs an arch batched-N host. There is no edge between them; both depend on `ar_decode`.

`derive_roadmap`: stage S1 = the `include` and `deferred` rows of the `core`, `api` and `context` layers (ar_decode, thinking, tool_calling, logprobs, streaming, completions_api, long_context: a single session must work through the whole client API and at long context, and the e2e pools test it; long context under concurrency is a case of the concurrency stage); then one stage per remaining graph `layer` (in layer order: cache, spec, concurrency, spec_draft, kv, vision; MTP is staged before batched decode because enabling MTP removes the AR-path batch decode; the spec stage stages the one chosen method with its quality and perf session, because batched decode does batch verify on it; the order is a default, the user can reorder at roadmap confirmation) holding `include` or `deferred` rows (a deferred row is staged work); `depends_on` follows the graph plus the `stage_after` edges of already-staged nodes (the concurrency stage depends on the spec stage when both exist); the opt-in row (turboquant_kv) is `excluded` unless the user asked, so it gets no stage by default; vision is staged by default when the probe finds a signal; scopes created before `ROADMAP_RULES_SINCE` (`scope_validate.py`) are validated against the legacy derivation (`stage_rules=False`: layer order cache, concurrency, spec, ..., no `stage_after`); a stage holding a platform-sensitive row names the platform ids in `exit_criteria`. Rows that are not `include` get no stage and are listed as "not in scope" in the last stage's `exit_criteria`. The validator re-checks the result.

DSpark serves one session (no co-batching, `--max-concurrent` clamped to 1, `docs/features/dspark-speculative-decoding.md`), so it gives batched decode no batch verify: scope does not choose it by default when batched_decode is staged (mtp and dflash have batched verify). When the user names dspark the user wins, and the `batched_decode` row evidence says its stage has no batch verify on dspark.

## 3. Probe

`python .laiath/scripts/capability_probe.py <model.gguf> [--roadmap] [--facts] [--platform ID ...]` reads GGUF v3 metadata and tensor names with `struct` only and prints deterministic JSON `{"capabilities":[...], "roadmap":[...]?, "platforms":[...]?}`; exit 0, exit 2 on an unreadable GGUF.

Signals: tool_calling = chat template contains a `tool_call` marker or token `<tool_call>`; thinking = `<think>` and `</think>` tokens; mtp_spec = `<arch>.nextn_predict_layers` > 0 or `blk.*.nextn.*` tensors; vision = `v.`/`mm.` tensors, clip architecture or a sibling `mmproj-*.gguf`; long_context = `<arch>.context_length` (evidence only). The probe emits `include`, `n/a`, or `excluded` for opt-in nodes only (engine-level capabilities are `include` with `engine:<anchor>` evidence; an opt-in node that would be `include` is drafted `excluded` with evidence `opt-in: not requested; <signal or anchor>`, and scope flips it to `include` with the user's quote when the user asked); it never emits `deferred`, which needs the user or the roadmap. The scope agent uses the output as the draft table. `--facts` adds a `facts` key (arch, block_count, block mix such as ssm/attn/moe, distinct expert counts, tensor types) as evidence only; it never changes a state, and engine-level rows stay `engine-graph` evidence, not proof the engine supports the arch.

Caveat: a probe `include` says the model has the feature, not that the engine supports it for that arch (e.g. tools on an arch without a tool-call path). Runtime gating is section 6.

## 4. Per-arch capability file

`docs/models/<m>/capabilities.json` (schema `laiath.capabilities/v1`: the same row and platform shapes plus `arch`, `model`) is the long-lived state after enable; the scope.json rows are the seed. `epic.py seed-caps <parent> [--model M] [--arch A]` creates it; `stage-exit` updates the rows. The same `capability_findings` check validates it. A feature subject has no such file (`seed-caps` prints it is unsupported and exits 0).

## 5. Epic and stage handoff

`.laiath/scripts/epic.py` subcommands: `confirm`, `create`, `seed-caps`, `summary`, `prompts`, `context`, `stage-exit`, `show`, `validate`. `summary <parent> [--check]` writes or diffs the analysis summary; see `docs/architecture/epic-summary.md` for the summary, the orchestration modes and the stage input/output table.

1. Scope proposes the roadmap; the user confirms it once: `epic.py confirm <parent> --by user` (records `roadmap_confirmed` in the handoff). `create` refuses before that.
2. `epic.py create <parent>` creates one child task per roadmap stage via the `task.py create --parent` path, writing each child's prd (stage title, capability rows, exit criteria, depends_on, pointer to the handoff, and a frozen copy of the parent plan's `## Shared decisions`, `## Baseline inheritance` and `## Platform data` sections, recorded as `shared_sha` in the handoff root and per entry; `create --refresh-shared` rewrites the copy in non-done children) and `meta.stage_id`, then writes `<parent>/session-prompts.md` (one paste-ready prompt per stage session; `epic.py prompts <parent>` rewrites it from the handoff). Lifecycle: the parent stays thin (`plan.md` <= 8 KB, roadmap and shared decisions, no testset, no WPs; `validate` reports `parent-plan-thick`, `parent-plan-heading`, `shared-decisions-drift`, `stage-row-drift`); each child runs the full flow (scope, plan, implement, validate) for its own capabilities. `create` is the single writer of the parent `meta.base_commit` (HEAD at create when absent, never overwritten) and gives S1 the same value.
3. Handoff `<parent>/handoff.json`, schema `laiath.epic-handoff/v1`: per stage `{stage, task, status, commit, finished, capability_rows_changed:[{id,from,to}], known_limits, inherits:{testset, smoke_cases}, smoke_rerun:{result, cases}}`.
4. Stage start: SessionStart for a stage child (task has a `parent`) injects an `<epic-stage>` block with the handoff entries of its `depends_on` stages and the child's own prd, never the parent plan, jsonl or history (`.claude/hooks/session-start.py`, via `epic.render_stage_context`). SessionStart also accepts task status `done` as well as `completed`.
5. Stage exit: `epic.py stage-exit <child> --commit <sha> [--row CAP=STATE] [--known-limit T] [--smoke-case ID]` does not re-run earlier stages (each passed its own result gate; `smoke_rerun` is recorded as `skipped`), writes the handoff entry, updates the per-arch file, and prints the next session's prompt (the matching entry of `session-prompts.md`, which it writes first when absent) for the first stage whose dependencies are done; the user pastes it into a new, empty Claude session. Inside that session the prompt's first step is `epic.py context <child>` (read-only: stage-io S6 check, stage session flow, stage context). The next stage's `meta.base_commit` is set to `--commit` only when the exiting stage is in its `depends_on` and its task.json status is `planning`; an empty `--commit` exits 1 with no write. Each stage measures its own `new:false` baselines `--at-base` on that base; no baseline is inherited. Per-platform numeric limits are derived in the stage plan that owns the capability (E-7), not in the parent. Automatic session chaining is not part of this design: the user pastes each prompt.

## 6. Runtime visibility of excluded, deferred and degraded capabilities

Inventory: `docs/architecture/capability-gates.md` (one row per graph capability: gate location or the negative testset case).

- Request-level opt-in to an unsupported capability: explicit HTTP 400, code `capability_unsupported_for_model` (`laiath-api/src/protocol/capability_gate.rs`: `CapId`, `CapabilityQuery`, `ArchCaps`, `require_capability`; answers come from string-keyed `laiath_model::arches` helpers, so a new arch changes only those helpers).
- Server-level correct fallback (e.g. an arch whose rows fall back to solo decode): never silent. `protocol/degrade.rs` `report_degrade` logs `[capability] id=<id> state=degraded reason=<r>` (warn, once per model and id), increments `laiath_capability_degraded_total{id}`, and the handlers set response header `x-laiath-capability-degraded: <id>[,<id>]`. The set per arch comes from `laiath_model::arches::degraded_capabilities(arch)`.

## 7. Measuring platforms

`.laiath/scripts/platform_measure.py` parses device-query text into schema-valid `platforms[]` entries with `source: tool`. It is the platform step: the user's platform is declared at S1 (`platform_measure.py declare`, before scope); measurement/confirm is needed before S7.

`.laiath/scripts/platform_profile.py` (subcommands `measure`, `show`, `check-fingerprint`, `confirm`) measures bandwidth and XMX throughput. Every probe command runs through an `ExecTarget` (`.laiath/scripts/exec_target.py`: local by default, `--exec-target remote:<ssh alias>` or a JSON `{kind, ref[, os]}`), so a remote host is measured the same way. Windows and Linux targets are measured (Linux: ssh target `remote:<user@host> --os linux`); a target os other than windows or linux is refused (exit 2) unless the user supplies the platform data (a `platforms[]` row with `source: user`). A fresh profile is `trusted: false` until a live run meets the trust rule below, and the user confirms it once (`platform_profile.py confirm <id>`); only then is `confirmed_at` set. In a headless run (`LAIATH_HEADLESS_GOAL=1`) main runs the same `platform_profile.py confirm <id>`, which records `confirmed_by: headless-auto` (an untrusted or fingerprint-changed profile is refused).

The measured platform profile lives at `.laiath/platforms/<platform_id>.json` (local, gitignored), written by `.laiath/scripts/platform_profile.py measure`. A profile is reusable only when `check-fingerprint` exits 0, `trusted` is true and `confirmed_at` is set (trust rule: bandwidth spread over N runs <= 5%, XMX sustained = median of the last 3 runs with spread <= 5%, the first XMX run (`first_run_tflops`, measured after the bandwidth phase so not a cold-start peak) and live clock never gate). It is measured once per machine; scope asks the user one confirmation and references it as `platforms[].profile: {id, sha}`.

## Adding a capability

1. Add the node to `capability-graph.json` (anchors must exist; `validate_graph` checks).
2. Add the Rust `CapId` variant (an id-match test compares with the graph) and, if request-level, the arch helper and gate site.
3. Add a probe signal if one exists in GGUF metadata.
4. Existing scope files without the new row stay valid; new tasks get `scope-capability-incomplete` until the row is added.

## Tools by task type

- `task_types.py`: types model-enable, feature-enable (heavy), debug, doc, experiment (light); `orchestration(task_dir)` derives the mode.
- `context_load.py render|more`: context injected per task type (`.laiath/context-types.json`).
- `model_intake.py <input> --task-dir <d>`: local GGUF, GGUF url or HF source. An HF source needs the user to supply a GGUF (`--gguf`) or `--converter-cmd`; otherwise it exits 3 with `no GGUF: pass --gguf <local .gguf file> (a download from an outside host needs the user's authorization: record it with decide.py record --escalate), or --converter-cmd <cmd>`. It writes `intake.json` last. An arXiv url (`arxiv.org/abs/<id>` or `/pdf/<id>`) is a paper input: it fetches the PDF, lists the HF and GitHub links (annotations, text, raw bytes) in `paper-intake.json` (never `intake.json`, which marks a GGUF task) and exits 0; run intake again on the chosen link.
- `roofline_basis.py --platform <id> --model-info <json|md> [--ctx N] --out <file>`: decode and prefill bounds from a confirmed profile. Weight bytes per token for a MoE model need per-layer `expert_used_count`; the default acceptance pass is 60% of the measured roofline basis.
- `acceptance_catalog.py`: `select(task_type, caps, platforms, user_tests)` and `feature_entry(obj)` return entries that point at validation pool slugs (`.laiath/acceptance-catalog.json`).
- `stage_io.py check <stage> <task-dir>`: stage input/output standard (see `epic-summary.md`).
