# LAIATH environment variable registry

Every `LAIATH_*` environment variable read by the engine crates is listed here, one row per name. The table is parsed by `laiath-diag` (`registry()`) and checked by the source-scan lint in `src/lint.rs`, which runs with `cargo test -p laiath-diag`.

## Rule: debug variables are read only through diag (SDL)

Why. A shipped build must not change behaviour because of a leftover or hostile environment variable. Experiment, fault, dump and trace switches therefore take effect ONLY in a build with the cargo feature `diagnostics`. Without it they behave as if unset (see the `debug-*` paragraph below and `diag_env_var` in `laiath-diag/src/lib.rs`).

What. A `debug-*` name is read with `laiath_diag::diag_env!("NAME")` or `diag_env_os!("NAME")` (Rust; the macro is on the same source line as the literal), or with `laiath_diag_getenv("NAME")` (native). It must NEVER be read with `std::env::var`, `std::env::var_os`, `std::getenv`, `getenv` or any wrapper that bypasses diag.

Which class. Decide in this order:

1. Writes tensors or files: `debug-dump`.
2. Adds logging, timing or profiling output: `debug-trace`.
3. Injects a fault, forces a fallback or legacy path for A/B, skips a stage, or selects an experiment variant: `debug-fault`.
4. A production limit or selector, or a documented rollback switch a deployment may set: `tuning` or `config`. Only these may use `std::env`.

Never choose `tuning` just to avoid the diag requirement or to pass the lint.

Consequence. A workflow that sets a debug-class variable (A/B runs, timing diagnostics) needs a binary built with `--features diagnostics`. With a plain release build the variable is silently ignored. `GET /version` reports `diagnostics`.

Enforcement. `cargo test -p laiath-diag` runs two tests. `lint::registered_names_only` checks that every name read by code is registered. `lint::debug_names_read_through_diag_env` checks that every debug-class name is read only through diag. Registering a name is NOT enough: the second test also fails a debug name read with `std::env`. Fix a failure by changing the read site, not the class.

Classes:

- `config`: documented runtime configuration (paths, limits, switches a deployment may set).
- `tuning`: performance or numerics selection that does not change what is exposed.
- `debug-dump`: writes prompts, logits, hidden states or other tensors to a file or directory.
- `debug-trace`: extra logging, tracing or profiling output.
- `debug-fault`: fault injection, forced fallbacks, skipped stages, tensor injection and similar experiment switches.
- `test-only`: read only by tests or build-time test tooling.

The `debug-*` classes are read only through `laiath_diag::diag_env!` (or `diag_env_os!`) and only in builds with the `diagnostics` cargo feature; a build without the feature behaves as if the variable were unset, so a debug variable set in the environment of a shipped build has no effect.

Native sources (`crates/*/sycl`, `crates/*/cpu`, `.cpp`, `.h`, `.hpp`) are scanned by the same lint. A debug-class name is read there only through `laiath_diag_getenv(...)`, which returns the variable only after `laiath_set_diagnostics` turned the native gate on. `GpuDevice::init_device` sets that gate from `laiath_diag::ENABLED`, so in a server the engine library sets it. Tuning reads in native code (`std::getenv`) are not gated.

`GET /version` reports `diagnostics` (the effective value: the api value when no engine is loaded, `api && engine` when the engine reported, `false` when the engine verb failed), `diagnostics_api` (this binary's feature) and `diagnostics_engine` (the engine library's feature, `null` when no engine is loaded or the query failed).

Adding a variable: add a row in name order with the six columns below, using one of the classes above, `crates` as a comma-separated list of crate names, `default` as the documented default (else `unset`), and `path` as `no`, `r`, `w` or `rw` (whether the value names a file or directory the code reads or writes). Pick the class with the decision list in the rule section above. A debug-class name is read with `laiath_diag::diag_env!("NAME")` on the same source line as the literal (native: `laiath_diag_getenv`), never with `std::env`. The lint in `src/lint.rs` fails when a `"LAIATH_..."` literal has no row, when a row is no longer used in the sources, when a debug-class name is read without `diag_env`, and when the table is malformed.

| name | class | crates | default | path | description |
|---|---|---|---|---|---|
| LAIATH_ALLOW_HTTP_PROXY | config | laiath-api | unset | no | `1` accepts an `http://` HTTPS_PROXY/ALL_PROXY for remote image and document fetches (the hop to the proxy is plaintext, the tunnelled TLS session is still verified); any other value refuses it |
| LAIATH_AOSPARITY_VECACC | debug-fault | laiath-engine-base | unset | no | vec-acc variant of the GDN QKV AoS-parity path |
| LAIATH_ARENA_SHARED | tuning | laiath-engine-base,laiath-kernels | unset | no | share one USM arena |
| LAIATH_ASYNC_COPY_ORDERED | tuning | laiath-kernels | lazy external event | no | ordering of async copies (native); default = lazy external event when the build has SYCL_EXT_ONEAPI_IN_ORDER_QUEUE_EVENTS, else the lazy anchor (3); 3 = empty-kernel lazy anchor (rollback: also closes the raw-first command window, gpu_runtime.cpp O3), 2 = per-copy anchor, 1 = copy kernel, 0 = raw |
| LAIATH_BACKUP_QUEUE_CAP | tuning | laiath-engine-base | unset | no | KV backup queue cap |
| LAIATH_BACKUP_TRIGGER | tuning | laiath-engine-base | unset | no | KV backup trigger policy |
| LAIATH_BATCHED_DECODE_ORDER | tuning | laiath-engine-base | unset | no | batched decode ordering |
| LAIATH_BATCHED_MOE_BF16 | tuning | laiath-engine-base | unset | no | bf16 batched MoE path |
| LAIATH_BATCHED_MOE_FUSED_M | tuning | laiath-engine-base | unset | no | fused-M batched MoE |
| LAIATH_BF16W_GRAIN | debug-fault | laiath-kernels | 0 | no | A/B tile grain for the bf16 weight prefill GEMM (native); 0 = caller grain |
| LAIATH_BF16W_MV | tuning | laiath-kernels | auto | no | bf16 weight decode/m-row GEMV body (auto = mvr rr2, old = pre-t207 mv; rows bit-identical) (native) |
| LAIATH_BF16_GDN_AB | tuning | laiath-engine-base | unset | no | bf16 GDN alpha/beta |
| LAIATH_BF16_NORM_DIRECT | tuning | laiath-engine-base | unset | no | direct bf16 norm |
| LAIATH_BF16_ROUTER | tuning | laiath-engine-base | unset | no | bf16 MoE router |
| LAIATH_CASCADE_DIAG | debug-trace | laiath-engine,laiath-engine-base | unset | no | cascade diagnostics output |
| LAIATH_CASCADE_DRAFT | tuning | laiath-engine | unset | no | cascade draft mode |
| LAIATH_CASCADE_SDP | tuning | laiath-engine-base | on | no | cascade SDP path: co-batched inkling2 rows sharing leading global KV blocks attend in one cascade call; `0`/`off`/`false`/`no` disables. Same function as the solo path (bitwise per row), not an approximation |
| LAIATH_COV_TRACE_CHILD | test-only | laiath-kernels | unset | no | coverage-test child marker |
| LAIATH_COV_X | test-only | laiath-api | unset | no | set inside a test (HTTP trace header test) |
| LAIATH_CRATES_DIR | test-only | laiath-test-meta | unset | r | dir holding the crate folders (`<checkout>/laiath/crates`); when set, tests read fixtures and sources of a crate from `$LAIATH_CRATES_DIR/<crate>` instead of the build-time `CARGO_MANIFEST_DIR` (prebuilt test exes run from another checkout, nightly Kernel ULT) |
| LAIATH_DBG_AOSPARITY | debug-trace | laiath-engine-base | unset | no | AoS-parity debug (inferred) |
| LAIATH_DBG_DECODE_GDN | debug-trace | laiath-engine-base | unset | no | eprintln of GDN decode state |
| LAIATH_DBG_DISPATCH | debug-trace | laiath-engine-base | unset | no | dispatch debug print |
| LAIATH_DBG_GDN_QKV_AOSPARITY | debug-trace | laiath-engine-base | unset | no | GDN QKV parity debug (inferred) |
| LAIATH_DBG_LAYER_L2 | debug-trace | laiath-engine-base | unset | no | per-layer L2 print with gpu.sync |
| LAIATH_DBG_MOE_LAYER | debug-trace | laiath-engine-base | unset | no | MoE per-layer debug |
| LAIATH_DBG_NANCHECK | debug-fault | laiath-engine-base | unset | no | NaN checks in GDN |
| LAIATH_DBG_OSCAR_PAGED | debug-trace | laiath-engine-base | unset | no | OSCAR paged debug |
| LAIATH_DBG_SHEXP_Q4K | debug-trace | laiath-kernels | unset | no | stderr prints of the shared-expert Q4K path (native) |
| LAIATH_DEBUG_DROPKV_KEEP | debug-fault | laiath-engine | unset | rw | dir passed to DropKV eviction emulation `emu_run` (reads/writes dir not read in full) |
| LAIATH_DEBUG_DUMP_FILE | debug-dump | laiath-api,laiath-engine-base | unset | w | appends GDN state trace lines to a file |
| LAIATH_DEBUG_FOLD_LAYERS | debug-fault | laiath-engine-base | unset | no | fold N layers (alters model) |
| LAIATH_DEBUG_PRIO_REFUSE_CAPTURE | debug-fault | laiath-engine | unset | no | 1 makes a preempt checkpoint take the GDN final-capture refused arm (validation of the replay fallback) |
| LAIATH_DECISIONS_BATCHED | tuning | laiath-api | unset | no | batched decisions mode |
| LAIATH_DECISIONS_CACHE | config | laiath-api | unset | no | decisions cache on/off |
| LAIATH_DECISIONS_CACHE_DEFAULT_TTL_S | config | laiath-api | unset | no | cache default TTL |
| LAIATH_DECISIONS_CACHE_MAX_ENTRIES | config | laiath-api | unset | no | cache max entries |
| LAIATH_DECISIONS_CACHE_MAX_MB | config | laiath-api | unset | no | cache max MB |
| LAIATH_DECISIONS_CACHE_MAX_TTL_S | config | laiath-api | unset | no | cache max TTL |
| LAIATH_DECISIONS_THINK_BUDGET | tuning | laiath-api | unset | no | per-request think-token budget |
| LAIATH_DECISION_CONFIG | config | laiath-api | unset | r | path of decisions config file |
| LAIATH_DECODE_EXPERT_CACHE_MB | tuning | laiath-engine-base | unset | no | decode expert cache size |
| LAIATH_DECODE_EXPERT_OFFLOAD | tuning | laiath-engine-base | unset | no | enable decode expert offload |
| LAIATH_DECODE_ORDER_Q8_WR | tuning | laiath-kernels | on | no | decode-order Q8 write variant (native) |
| LAIATH_DEFAULT_THINKING | config | laiath-api | unset | no | default thinking on/off |
| LAIATH_DENSE_ACT_ALIAS | tuning | laiath-engine-base | unset | no | dense activation buffer aliasing |
| LAIATH_DENSE_FFN_M64 | tuning | laiath-engine-base | unset | no | dense FFN M64 kernel |
| LAIATH_DEVICE_PIN_BUDGET_BYTES | config | laiath-api,laiath-engine | unset | no | device-only pin budget |
| LAIATH_DF2_DRAFT_VOCAB | tuning | laiath-engine-base | unset | no | q4m-dec D: path of a sorted u32 token-id list; the DFlash2 drafter LM head scores only these ids (subset head; ids outside the list are never drafted, verify stays exact) |
| LAIATH_DF2_DRAFT_VOCAB_CHECK | debug-trace | laiath-engine-base | unset | no | q4m-dec D: `1` prints, for the first 3 drafter rounds, the subset draft head pick vs the full-vocab head (check of `LAIATH_DF2_DRAFT_VOCAB`) |
| LAIATH_DF2_DRAFT_VOCAB_TAIL | tuning | laiath-engine-base | 248044 | no | q4m-dec D: first id of the always-included vocab tail added to `LAIATH_DF2_DRAFT_VOCAB` (special / control tokens) |
| LAIATH_DF2_FUSE | tuning | laiath-engine-base | off | no | q4m-dec D: `1` = drafter small-op fusion (q/k norm2, rope + bf16 stores, add + norm; bit-identical) |
| LAIATH_DF2_FUSE_CONV | debug-fault | laiath-engine-base | off | no | q4m-dec D experiment: drafter conv-finish fusion on top of `LAIATH_DF2_FUSE` (not bitwise) |
| LAIATH_DF2_GEMV_DP | tuning | laiath-engine-base | off | no | q4m-dec D: `1` = DFlash2 drafter m <= 8 Q4_K / Q6_K GEMV on XMX with exact operands (LGRF DLL) |
| LAIATH_DF2_GEMV_DP_CPT | tuning | laiath-kernels | 0 | no | q4m-dec D: chunks per thread override of the `LAIATH_DF2_GEMV_DP` GEMV (0 = auto) |
| LAIATH_DF2_GEMV_DP_L2D | tuning | laiath-kernels | 0 | no | q4m-dec D: 0 = 2D block loads when aligned, -1 = gathers, for the `LAIATH_DF2_GEMV_DP` GEMV |
| LAIATH_DF2_GEMV_DP_NT | tuning | laiath-kernels | 0 | no | q4m-dec D: threads per row override of the `LAIATH_DF2_GEMV_DP` GEMV (0 = auto, 1) |
| LAIATH_DF2_STRICT_ROUTE | tuning | laiath-engine-base | off | no | `1`/`true`/`on`/`yes` (case-insensitive; any other non-empty value is a startup error) = a Qwen4Moe `--dflash2-draft` start on a PTL iGPU with `--max-concurrent` > 1 is refused at init instead of falling back to the batched AR route (default: warn and serve AR) |
| LAIATH_DFLASH2_ADAPT_POLICY | tuning | laiath-engine-base | unset (= rate) | no | adaptive width rule (q4m-dec F): `rate` = tokens/ms argmax with a flat-tail accept prior for draft positions past the held width, unmeasured widths costed from a width measured in the current request plus a fitted ms/width slope, an explore of `cur+1` every `rexplore` drafter rounds while within `rtol` of `cur`, hold `rhold`, margin `rmargin` (tune keys, defaults 8 / 0.92 / 4 / 0.02); `legacy` = the t290/t312 rule (prior 0.6 for unobserved positions, `cur+2` explore only when it already wins, hold 32, margin 0.10); any other value is an error at server start; also settable as tune key `policy=` (the env var wins) |
| LAIATH_DFLASH2_ADAPT_TRACE | debug-trace | laiath-engine-base | unset | no | `1` prints one `DF2-RTRACE r= m= cur= acc= ms= cut= exp= rate=` line per adaptive drafter round (verified width, held width, accepted drafts, round wall ms, cut / explore flags, estimated tokens/ms per width 2..=block_size) |
| LAIATH_DFLASH2_CAPTURE | tuning | laiath-engine-base | hcin | no | qwen4moe DFlash2 capture value: hcin, mean or s0 (invalid value is an error) |
| LAIATH_DFLASH2_COBATCH_WIDTH | tuning | laiath-api,laiath-engine-base | unset | no | DFlash2 co-batch width |
| LAIATH_DFLASH2_FORCE_SCHEDULER | tuning | laiath-engine | unset | no | force the DFlash2 scheduler |
| LAIATH_DFLASH2_CONF_DIAG | debug-trace | laiath-engine-base | unset | no | `1` computes the draft chain confidence (top-16-renormalised, an upper bound of the vocabulary probability) and, with `LAIATH_DFLASH2_STATS=1`, prints `DF2-CONF-CAL bins=10 prop= acc=` per request: verified draft positions and accepted ones per confidence bin floor(10*c) |
| LAIATH_DFLASH2_DUMP_SELH | debug-dump | laiath-engine-base | unset | rw | diag-only count run, never a timing run: with `LAIATH_DFLASH2_TRACE_HASH` >= 1, a directory that receives the draft step's `sel_hidden` rows raw bf16 little-endian as `selh-r<round>-s<sel>.bin` (sel x hidden u16); stops after 2048 files (diag-only cap) |
| LAIATH_DFLASH2_HOST_CONV | debug-fault | laiath-engine-base | unset | no | host-side conv fallback (inferred) |
| LAIATH_DFLASH2_HOST_TOPK | debug-fault | laiath-engine-base | unset | no | host-side top-k fallback (inferred) |
| LAIATH_DFLASH2_RADIX | tuning | laiath-api,laiath-engine-base | unset = default on for a Qwen4Moe target on a discrete GPU (ragged engine at mc > 1; at mc 1 the mc 1 solo route serves radix itself: rung cap `prompt_len - 2047`, `seed_radix_replay_base` + replay ingest, chunk-end rungs, prompt-key publish, echo `[dflash2_solo] radix ...`); off on the PTL iGPU for Qwen4Moe; also default on for a Qwen3.8-27B (`qwen35`) target at any `--max-concurrent` when it fits device memory (else off; see the fit gate in dflash-speculative-decoding.md) (at mc 1 the N=1 bypass serves radix itself, as the Qwen4Moe solo route, image requests stay cold; above 1 the scheduler slots serve radix, discrete GPU and PTL iGPU; allocates the shared KV backing + GDN pool, about 4-6.5 GB), at mc 1 the N=1 bypass serves it; off for other DFlash2 targets; 0 = off (memory opt-out); 1 = on (not on a Qwen4Moe target with no radix route, the PTL iGPU at mc 1) | no | DFlash2 radix reuse |
| LAIATH_DFLASH2_SNAP | debug-trace | laiath-engine-base | unset | no | snapshot knob (inferred debug) |
| LAIATH_DFLASH2_STATS | debug-trace | laiath-engine-base | unset | no | `1` prints one `DF2-ACCEPT-HIST` line per request |
| LAIATH_DFLASH2_ADAPTIVE | tuning | laiath-engine-base | unset (= 1) | no | solo qwen4moe DFlash2 adaptive verify width (unset or 1 on, 0 off = fixed width 3); also applies to the batched qwen4moe DFlash2 round (S2): 0 = each session verifies `block_size` (no per-session width pick); 0 also disables prompt lookup; any other value is an error at server start; a set `LAIATH_DFLASH2_VERIFY_WIDTH` fixes the width |
| LAIATH_DFLASH2_ADAPT_TUNE | tuning | laiath-engine-base | unset (margin=0.10,hold=32,explore=16,conf=0.3,c0=14.1:1.86,free=0; for a qwen4moe target on an integrated GPU (q4m_igpu_batch_kernels) c0=56.0:6.55,free=5) | no | adaptive width tunables, comma list of key=value (margin, hold, explore; positive numbers; `c0=<base>:<slope>` cost shape of a width with no trusted sample, base > 0, slope >= 0; `free=<n>`, integer 0..=8: an upward switch to a width <= n needs no margin while the candidate's or the current width's cost is extrapolated, 0 = margin always; every `explore`-th drafter round verifies `min(cur+2, max_w)` only when that width beats `cur` on E/c, `explore_can_win`; `conf=<x>`, x in (0, 1], default 0.3 (0.2 under the rate rule, LAIATH_DFLASH2_ADAPT_POLICY, when no `conf=` key is given); `conf=off` disables the cut; `conf=0` is an error: a drafter round verifies only the draft positions whose chain confidence is strictly greater than x, at least 1 draft, never an explore round; adaptive route only (`LAIATH_DFLASH2_ADAPTIVE=0` or a set `LAIATH_DFLASH2_VERIFY_WIDTH` never cuts); test hook `lookup=force` or `lookup=off`, never set in production; rate-rule keys `policy=rate or legacy`, `rmargin`, `rtol` in [0, 2], `rhold`, `rexplore` positive integers, see LAIATH_DFLASH2_ADAPT_POLICY); unknown key or bad value is an error at server start |
| LAIATH_DFLASH2_LOOKUP | tuning | laiath-engine-base | unset (= 4) | no | prompt-lookup drafting n-gram length for the solo qwen4moe adaptive route: unset 4, `0` off, `2..=8` n, anything else is an error at server start; a round whose request text holds an n-token match proposes the following tokens and skips the draft pass when its scored yield per ms beats the drafter's; inactive with `LAIATH_DFLASH2_ADAPTIVE=0` or a set `LAIATH_DFLASH2_VERIFY_WIDTH`; `LAIATH_DFLASH2_STATS=1` prints `DF2-LOOKUP rounds= used= accepted= yield=` per request. After t290 V11's `PERF_RATIO` is a w=3-basis per-round rate (platform-derived.json `spec_width` 3), quoted beside decode tok/s, and `DF2-ACCEPT-HIST` per_pos is read with the `DF2-ADAPT` m_hist beside it (RT-98) |
| LAIATH_DFLASH2_TAP_RAW | debug-trace | laiath-engine-base | unset | no | `1` keeps the GGUF `dflash.target_layers` values as tap layer ids (no minus-one correction); diagnostics only |
| LAIATH_DFLASH2_TRACE_HASH | debug-trace | laiath-engine-base | unset | no | hash trace |
| LAIATH_DFLASH2_TRANSIENT_HEADROOM_MB | tuning | laiath-engine,laiath-engine-base | unset | no | transient memory headroom, whole MiB, an unparsable value is refused (DFlash2 request pre-flight and the Qwen3.8-27B radix fit check) |
| LAIATH_DFLASH2_VERIFY_WIDTH | tuning | laiath-engine-base | 3 (V14 `runs/V14-20261212T220435Z.log` @3a0b7d87b: `PERF_WIDTH_BEST w=3 rule=none`; SCORE w3..w8 ratio_med_min 0.7101/0.6763/0.6331/0.5720/0.5800/0.5214, geomean 95.2488/96.2295/93.3490/91.2194/89.6926/86.6977, spread 0.0802/0.0476/0.1854/0.1514/0.1465/0.1169, ratio_lo_min 0.6900/0.6467/0.5612/0.5537/0.5344/0.5052, pct_min 0.3396/0.3336/0.3046/0.3101/0.2980/0.3059) | no | solo qwen4moe and muse-glimmer DFlash2 verify rows W (2..=block_size, invalid is an error at server start); 3 is also the adaptive start width and the `LAIATH_DFLASH2_ADAPTIVE=0` width (RT-105); draft stays at block_size; `m5_mtp_drafted` (state.rs) still counts block_size-1 drafts per round |
| LAIATH_DFLASH2_VERBOSE | debug-trace | laiath-engine-base, laiath-engine | unset | no | verbose log |
| LAIATH_DFLASH_DEBUG | debug-trace | laiath-engine-base | unset | no | DFlash debug |
| LAIATH_DISABLE_CB | tuning | laiath-engine-base | unset | no | disable continuous batching |
| LAIATH_DISABLE_R95_PREFILL_HD256 | tuning | laiath-engine-base | unset | no | disable a prefill kernel path |
| LAIATH_DIVERGENCE_PROBE | debug-trace | laiath-engine-base | unset | no | divergence probe |
| LAIATH_DIVERGENCE_PROBE_ROUND | debug-trace | laiath-engine-base | unset | no | probe round selector |
| LAIATH_DPAS_GEMV_M | tuning | laiath-engine-base | unset | no | DPAS GEMV M threshold |
| LAIATH_DPAS_GGEMV | tuning | laiath-api,laiath-engine-base | unset | no | DPAS GGEMV MoE path (server sets 1 if unset) |
| LAIATH_DPAS_GGEMV_M32 | tuning | laiath-engine-base | unset | no | DPAS GGEMV M32 |
| LAIATH_DRAFT_PREMISE_LOG | debug-trace | laiath-engine | unset | no | draft premise logging |
| LAIATH_DRIVER_TICK_TRACE | debug-trace | laiath-engine | unset | no | driver tick trace |
| LAIATH_DROPKV_DFLASH2_FAULT | debug-fault | laiath-engine | unset | no | fault injection: `window` mode |
| LAIATH_DROPKV_MTP_FAULT | debug-fault | laiath-engine | unset | no | fault injection: `delta` mode |
| LAIATH_DROP_TOKEN_EMBD_ARENA | tuning | laiath-engine-base | 0 | no | experimental, opt-in: `1` frees the device token_embd arena (~515 MB on qwen35moe) after load when MTP is the only device consumer; the MTP draft then reads the same rows from the host table (one blocking token read per draft step); refused (logged, arena kept) with DFlash2/DSpark/DSpine, `LAIATH_KEEP_TOKEN_EMBD`, non-qwen35moe or no MTP head |
| LAIATH_DSPARK_BLOCK_SIZE | tuning | laiath-api,laiath-engine-base | unset | no | DSpark block size |
| LAIATH_DSPARK_CONFIDENCE_THRESHOLD | tuning | laiath-api,laiath-engine-base | unset | no | DSpark confidence truncation |
| LAIATH_DSPARK_DRAFT_Q8 | tuning | laiath-engine-base | unset | no | quantize draft to Q8 |
| LAIATH_DSPARK_GDN_REPLAY | tuning | laiath-engine-base | unset | no | GDN replay |
| LAIATH_DSPARK_GDN_REPLAY_LOG | debug-trace | laiath-engine-base | unset | no | replay log (presence check only) |
| LAIATH_DSPARK_GQA_NATIVE | tuning | laiath-engine-base | unset | no | native GQA kernel |
| LAIATH_DSPARK_HEAD_DUMP | debug-dump | laiath-engine-base | unset | w | dump draft head data |
| LAIATH_DSPARK_HEAD_DUMP_ROUNDS | debug-dump | laiath-engine-base | unset | no | rounds to dump |
| LAIATH_DSPARK_RADIX | tuning | laiath-engine-base | `1` on MiniCPM5, otherwise unset | no | DSpark cross-request prefix reuse through the radix cache; `0` disables everywhere, `1` enables on any model |
| LAIATH_DSPARK_RADIX_CAP_MB | tuning | laiath-engine-base | unset | no | cap in MiB for the DSpark draft-context pool used by radix reuse |
| LAIATH_DSPARK_VERIFY_K | tuning | laiath-api,laiath-engine-base | unset | no | verify K |
| LAIATH_DSPINE_STATE_CHECK | debug-trace | laiath-engine-base | unset | no | state check (inferred) |
| LAIATH_DSPINE_VERBOSE | debug-trace | laiath-engine-base | unset | no | verbose log |
| LAIATH_DUMP_ATTN_NORM | debug-dump | laiath-engine-base | unset | w | dump attn-norm tensors to dir |
| LAIATH_DUMP_BATCHED_VERIFY | debug-dump | laiath-engine-base | unset | w | dump batched verify tensors to dir |
| LAIATH_DUMP_DECODE | debug-dump | laiath-engine-base | unset | w | dump decode tensors to dir |
| LAIATH_DUMP_DECODE_LOGITS | debug-dump | laiath-engine | unset | w | append decode-step logit stats JSON lines to file |
| LAIATH_DUMP_DENSE_FFN_RAW | debug-dump | laiath-engine-base | unset | w | dump dense FFN raw tensors to dir |
| LAIATH_DUMP_FA_GATE | debug-dump | laiath-engine-base | unset | w | dump FA gate to dir |
| LAIATH_DUMP_FA_K | debug-dump | laiath-engine-base | unset | w | dump FA K to dir |
| LAIATH_DUMP_FA_Q | debug-dump | laiath-engine-base | unset | w | dump FA Q to dir |
| LAIATH_DUMP_FA_TAIL | debug-dump | laiath-engine-base | unset | no | tail length (number) |
| LAIATH_DUMP_FA_V | debug-dump | laiath-engine-base | unset | w | dump FA V to dir |
| LAIATH_DUMP_FINAL_HIDDEN | debug-dump | laiath-engine-base | unset | w | llama decode: write the post-final-norm f32 hidden (lm_head input) per decode call as hidden_pos<pos>.f32 into this dir |
| LAIATH_DUMP_FINAL_HIDDEN_POS | debug-dump | laiath-engine-base | unset | w | optional comma list of absolute positions to dump (unset = every decode call) |
| LAIATH_DUMP_GDN_RAW | debug-dump | laiath-engine-base | unset | w | dump GDN raw tensors to dir |
| LAIATH_DUMP_HIDDEN | debug-dump | laiath-engine-base,laiath-multicard | unset | w | dump hidden states per layer to dir |
| LAIATH_DUMP_INTERMEDIATES | debug-dump | laiath-engine-base | unset | no | flag: also dump intermediates into the DUMP_HIDDEN dir |
| LAIATH_DUMP_LOGITS | debug-dump | laiath-engine-base | unset | w | dump logits to dir |
| LAIATH_DUMP_LOGITS_MODE | debug-dump | laiath-engine-base | unset | no | ids-only vs full |
| LAIATH_DUMP_MTP | debug-dump | laiath-engine-base | unset | w | dump MTP tensors to dir |
| LAIATH_DUMP_MTP_VS_AR | debug-dump | laiath-engine | unset | w | dump MTP vs autoregressive comparison to file |
| LAIATH_DUMP_PREFILL | debug-dump | laiath-engine-base | unset | w | dump prefill tensors to dir |
| LAIATH_DUMP_PROMPT_IDS | debug-dump | laiath-engine | unset | w | append every admitted request's prompt token ids to file |
| LAIATH_DUMP_QKV | debug-dump | laiath-engine-base | unset | w | dump QKV tensors to dir |
| LAIATH_DUMP_SUBSTAGE | debug-dump | laiath-engine-base | unset | w | dump sub-stage tensors to dir |
| LAIATH_EMB_DEV | tuning | laiath-engine-base | on | no | Qwen4-MoE prefill: gather the embedding rows on device; 0 = host gather |
| LAIATH_EMB_GATHER_MT | tuning | laiath-engine-base | on | no | Qwen4-MoE prefill: multithreaded host embedding gather for m >= 512; 0 = off |
| LAIATH_EOS_MASK_MIN_TOKENS | tuning | laiath-engine,laiath-engine-base | 4 | no | minimum tokens before EOS allowed (default 4) |
| LAIATH_ESIMD_SIGMOID_WIDE | tuning | laiath-kernels | on unless "0" | no | laiath_esimd_sigmoid runs the n % 64 tail one element per work-item (same bits); "0" = the legacy one-work-item tail (rollback) (native) |
| LAIATH_EVICT_COUPLING | tuning | laiath-cache | unset | no | eviction coupling policy |
| LAIATH_EVICT_MIN_RESIDENCY_TICKS | tuning | laiath-cache | unset | no | eviction min residency |
| LAIATH_EVICT_PROTECT_THRESHOLD | tuning | laiath-cache | unset | no | eviction protect threshold |
| LAIATH_EXIT_ON_SHUTDOWN | tuning | laiath-api | unset | no | skip clean shutdown, detach runtime (profiling) |
| LAIATH_EXIT_SETTLE_S | tuning | laiath-api | 20 | no | sleep seconds at exit (default 20) |
| LAIATH_FAST_DISPATCH_HIST | tuning | laiath-kernels | unset | no | `1` prints the decode GEMV FAST_DISPATCH histogram (one line per distinct nrows/ncols/config with call count) at process exit; read by `std::getenv` in the native Q6K dispatch note, so it is not a diag-gated name |
| LAIATH_FAST_ROLLBACK | tuning | laiath-engine-base | unset | no | fast rollback path |
| LAIATH_FA_KV_2LAUNCH_FALLBACK | debug-fault | laiath-engine-base | unset | no | force the two-launch fallback kernel |
| LAIATH_FA_KV_FUSED | tuning | laiath-engine-base | unset | no | fused FA KV path |
| LAIATH_FA_KV_FUSED_M | tuning | laiath-engine-base | unset | no | fused FA KV, M variant |
| LAIATH_FA_OPROJ_BF16OUT | tuning | laiath-engine-base | unset | no | bf16 O-proj output |
| LAIATH_FIXED_OVERHEAD_MB | tuning | laiath-engine-base | unset | no | memory model fixed overhead |
| LAIATH_FN_GGUF | test-only | laiath-engine-base | unset | r | first Flash Next (qwen4exp) GGUF shard for the ignored from_gguf_real_headers test |
| LAIATH_FORCE_CAUSAL_PROMPT | debug-fault | laiath-api,laiath-engine-base | unset | no | force causal prompt masking for A/B debugging |
| LAIATH_FORCE_DISABLE_RADIX | tuning | laiath-api,laiath-engine | unset | no | disable radix prefix reuse |
| LAIATH_FORCE_SCALAR_SDP | debug-fault | laiath-engine-base | unset | no | force scalar SDP path |
| LAIATH_FUSED_FA_OUT | tuning | laiath-engine-base | unset | no | "0" disables the prefill FA output fold (sigmoid(gate) * f32(O bf16) + o_proj input rotate + bf16 X stage in one kernel; m > 64, RI off) and runs the unfused chain |
| LAIATH_FUSED_GDN_OUT | tuning | laiath-engine-base | unset | no | "0" disables the prefill GDN output fold (rms_norm + swiglu + grouped ssm_out input rotate + bf16 X stage in one kernel; m > 64, RI off) and runs the unfused chain |
| LAIATH_FUSED_NORM_ROT | tuning | laiath-engine-base | unset | no | "0" disables the fused prefill add + rms_norm + bf16 + rotate kernel (m > 64) and runs the unfused chain |
| LAIATH_FUSED_STAGE_X | tuning | laiath-engine-base | unset | no | "0" disables the prefill bf16 X-stage fold (fused norm/swiglu rotate kernels also write the next PTQ1_0 LGRF GEMM's bf16 X stage; m > 64, RI off) and the GEMM stages X itself |
| LAIATH_FWD_MARKERS | debug-trace | laiath-kernels | unset | no | forward-pass markers |
| LAIATH_G3_ATTN_THD | tuning | laiath-engine-base | off | no | q4m-dec G3: `1` = drafter attention thread mapping variant (bit-identical) |
| LAIATH_G3_CHECK | debug-trace | laiath-engine-base | unset | no | q4m-dec G3: `1` compares the G3 fast paths (PLE raw verify, drafter variants) against the reference path for the first calls and prints the max difference |
| LAIATH_G3_CONV_DYN | debug-fault | laiath-engine-base | off | no | q4m-dec G3 experiment: dynamic conv path in the DF2 drafter (slower) |
| LAIATH_G3_NORM_MT | tuning | laiath-engine-base | off | no | q4m-dec G3: `1` = multi-thread drafter norm kernel (bit-identical) |
| LAIATH_G3_PLE_RAW_VERIFY | tuning | laiath-engine-base | off | no | q4m-dec G3: `1` = verify PLE rows from the raw table without the host staging pass (bit-identical) |
| LAIATH_G4_INGEST_BATCH | tuning | laiath-engine-base | off | no | q4m-dec G4: `1` = the drafter 5-layer context ingest k/v as one job-table GEMV + multi k_norm + multi rope (bit-identical) |
| LAIATH_G4_JT_NT | tuning | laiath-kernels | 1 | no | q4m-dec G4: threads per row of the `LAIATH_G4_INGEST_BATCH` job-table GEMV (1; 2 is unverified) |
| LAIATH_G4_Q8_VERIFY_GEMV | tuning | laiath-engine-base | unset | no | "0" is the rollback switch of the Gemma 4 dense Q8_0 m-row verify GEMV (batched verify / draft, unbatched decode and solo verify) and runs the aosparity kernels |
| LAIATH_G4_QKV_JT | debug-fault | laiath-engine-base | off | no | q4m-dec G4 experiment: drafter q + k/v projections in one launch (bitwise, slower at NT 1) |
| LAIATH_G4_SEL_ILP | tuning | laiath-engine-base | off | no | q4m-dec G4: `1` = interleaved dot chains in the DF2 candidate selector (bit-identical) |
| LAIATH_GDN_AB_FUSED | tuning | laiath-api,laiath-engine-base | unset | no | fused GDN alpha+beta (server sets 1 if unset) |
| LAIATH_GDN_BF16_STATE | tuning | laiath-engine-base | unset | no | bf16 GDN state |
| LAIATH_GDN_BOUNDARY_CAP | tuning | laiath-api,laiath-engine-base | unset | no | GDN boundary snapshot cap; unset: min(4, cache region / max_concurrent) |
| LAIATH_GDN_CHUNKED | tuning | laiath-engine-base | on | no | chunked GDN prefill path; 0 = previous path |
| LAIATH_GDN_CHUNKED_MIN_M | tuning | laiath-engine-base | 2 | no | minimum prefill rows for the chunked GDN path |
| LAIATH_GDN_CHUNKED_OUT_F32 | debug-fault | laiath-engine-base | unset | no | 1 = force f32 output of the chunked GDN path |
| LAIATH_GDN_CHUNKED_STAGE1 | tuning | laiath-engine-base | on | no | chunked GDN stage-1 kernel; 0 = previous stage 1 |
| LAIATH_GDN_CKPT_BF16 | tuning | laiath-engine-base | unset | no | bf16 GDN checkpoint |
| LAIATH_GDN_DECODE_RESIDENT_CAP | tuning | laiath-engine | unset | no | GDN decode resident cap |
| LAIATH_GDN_ESIMD_RESHAPE | tuning | laiath-engine-base | unset | no | ESIMD reshape kernel |
| LAIATH_GDN_F32_RECUR_STATE | tuning | laiath-kernels | on | no | f32 recurrent state in the GDN kernels (native) |
| LAIATH_GDN_FINALIZE_RESIDENT_KEEP | tuning | laiath-engine | unset | no | keep GDN resident at finalize |
| LAIATH_GDN_FUSED_4PROJ | tuning | laiath-engine-base | unset | no | fused 4-projection |
| LAIATH_GDN_LIVE_ROW | tuning | laiath-engine-base | 1 | no | the batched rotated verify keeps each session's final GDN state in its pool row (skip-final kernel, no f32 rollback copy); on when unset, `0` disables; output bit-identical |
| LAIATH_GDN_DEFERRED_REPLAY | tuning | laiath-engine-base | 1 | no | the batched rotated verify keeps no per-token f32 GDN state snapshots: each session keeps the previous round's committed q/k/v/g/beta rows and the next verify (or a materialize) replays them before the new rows; default on, `0` disables, supersedes LAIATH_GDN_LIVE_ROW there; output bit-identical |
| LAIATH_GDN_PF_V2 | tuning | laiath-kernels | on | no | Qwen4-MoE GDN prefill kernel v2 (native); 0 = v1 |
| LAIATH_GDN_PIN_CAP | tuning | laiath-engine | unset | no | GDN pin cap |
| LAIATH_GDN_PIN_KV_BLOCKS | tuning | laiath-engine | unset | no | pinned KV blocks |
| LAIATH_GDN_PREFETCH | tuning | laiath-kernels | unset | no | prefetch in the GDN kernels (native) |
| LAIATH_GDN_PREFILL_BF16 | tuning | laiath-engine-base | unset | no | bf16 GDN prefill |
| LAIATH_GDN_PREFILL_BF16OUT | tuning | laiath-engine-base | unset | no | bf16 output |
| LAIATH_GDN_PREFILL_BF16_FADONOR | tuning | laiath-engine-base | unset | no | bf16 FA donor |
| LAIATH_GDN_PREFILL_BF16_RESIDUAL | tuning | laiath-engine-base | unset | no | bf16 residual |
| LAIATH_GDN_PREFILL_QKVGATE_BF16OUT | tuning | laiath-engine-base | unset | no | bf16 QKV gate output |
| LAIATH_GDN_PREP_FUSED | tuning | laiath-engine-base | on unless "0" | no | fused GDN conv1d+prep A/B switch; "0" forces the unfused chain |
| LAIATH_GDN_QKV_FORCE_AOSPARITY | debug-fault | laiath-engine-base | unset | no | force AoS-parity QKV path |
| LAIATH_GDN_RESERVED_LIVE | tuning | laiath-engine-base | unset | no | reserved live GDN slots |
| LAIATH_GDN_SNAPSHOT_POLICY | tuning | laiath-api,laiath-engine-base | unset | no | snapshot retention policy |
| LAIATH_GDN_SNAPSHOT_SLOTS | tuning | laiath-api,laiath-engine-base | unset | no | snapshot slot count |
| LAIATH_GDN_SPARE | tuning | laiath-engine-base | on | no | spare GDN state buffer in the session cache; 0 = off |
| LAIATH_GDN_SPILL_POLICY | tuning | laiath-cache | unset | no | GDN spill policy |
| LAIATH_GDN_TRACE | debug-trace | laiath-cache,laiath-engine,laiath-engine-base | unset | no | GDN trace logging |
| LAIATH_ROUTE_TRACE | debug-trace | laiath-engine | unset | no | "1" logs per request a route_decision event (arch, needs_grammar, grammar_kind, route, req_disable_radix, radix match) and a route_radix_match event on the solo MTP routes |
| LAIATH_GDN_VERIFY_F32STATE | tuning | laiath-engine-base | unset | no | f32 state in verify |
| LAIATH_GDN_ZERO_INIT | tuning | laiath-engine-base | on | no | zero-init of the GDN state in session-cache prefill; 0 = off |
| LAIATH_GEMMA4_BATCHED_OPROJ | tuning | laiath-engine-base | unset | no | batched O-proj |
| LAIATH_GEMMA4_BF16_ROUTER | tuning | laiath-engine-base | unset | no | bf16 router |
| LAIATH_GEMMA4_DECODE_GEGLU_ROWS4 | tuning | laiath-engine-base | unset | no | GEGLU rows4 kernel |
| LAIATH_GEMMA4_FA_FLASH2 | tuning | laiath-engine-base | unset | no | flash2 attention |
| LAIATH_GEMMA4_FULLSEQ_MOE | tuning | laiath-engine-base | unset | no | full-seq MoE |
| LAIATH_GEMMA4_INJECT_INPUT_DIR | debug-fault | laiath-engine-base | unset | r | read tensors from a dir and inject them as layer inputs |
| LAIATH_GEMMA4_INJECT_LAYERS | debug-fault | laiath-engine-base | unset | no | which layers to inject |
| LAIATH_GEMMA4_INJECT_STAGES | debug-fault | laiath-engine-base | unset | no | which stages to inject |
| LAIATH_GEMMA4_KQ_MIN_NT | tuning | laiath-engine-base | unset | no | K-quant min NT |
| LAIATH_GEMMA4_MAIN_PER_LAYER_DUMP | debug-dump | laiath-engine-base | unset | w | dump per-layer data to dir |
| LAIATH_GEMMA4_MOE_TRACE | debug-trace | laiath-engine-base | unset | no | MoE trace |
| LAIATH_GEMMA4_MTP_DUMP | debug-dump | laiath-engine-base | unset | w | dump MTP data to dir |
| LAIATH_GEMMA4_MTP_K | tuning | laiath-engine | unset | no | Gemma4 MTP K |
| LAIATH_GEMMA4_MTP_PREV_HIDDEN_PRENORM | tuning | laiath-engine-base | unset | no | MTP prev-hidden pre-norm |
| LAIATH_GEMMA4_MTP_USE_MAIN_EMBED | tuning | laiath-engine | unset | no | MTP uses main embedding |
| LAIATH_GEMMA4_PAGED_DUMP_TAG | debug-dump | laiath-engine-base | unset | no | file tag for paged dump |
| LAIATH_GEMMA4_PAGED_SUBSTAGE_DUMP | debug-dump | laiath-engine-base | unset | w | dump paged sub-stage to dir |
| LAIATH_GEMMA4_PREFILL_M_BUCKET | tuning | laiath-engine-base | unset | no | prefill M bucket |
| LAIATH_GEMMA4_RAW_DUMP | debug-dump | laiath-engine-base | unset | no | flag: raw dump into DUMP_HIDDEN dir |
| LAIATH_GEMMA4_ROUTER_DUMP | debug-dump | laiath-engine-base | unset | no | flag: router dump into DUMP_HIDDEN dir |
| LAIATH_GEMMA4_STOP_AFTER_LAYER | debug-fault | laiath-engine-base | unset | no | stop prefill after layer N |
| LAIATH_GEMMA4_SWA_SNAPSHOT_CAP | tuning | laiath-engine-base | unset | no | SWA snapshot cap |
| LAIATH_GEMMA4_SWA_TIP_CAP | tuning | laiath-engine-base | unset | no | resident turn-tip budget, carved out of the SWA snapshot cap (default cap/4) when tail snapshots are on |
| LAIATH_GEMMA4_SWA_TAIL_SNAPSHOTS | tuning | laiath-api,laiath-engine-base | unset | no | Gemma4 SWA tail snapshots (turn tips + hint keys; grid 12/hint 3/tip 4 of cap 16); set by --gemma4-swa-tail-snapshots |
| LAIATH_GEMMA4_TOMBSTONE_KV_DONOR | tuning | laiath-engine | unset (on) | no | default on for Gemma 4 without GDN layers; 0/false/off disables. Lets a Gemma4 radix match that ends on an entry-less routing node reuse a descendant entry's KV for the shared prefix |
| LAIATH_GEMMA4_WS_DPAS_DOWN | tuning | laiath-engine-base | unset | no | WS DPAS down |
| LAIATH_GEMMA4_WS_DPAS_GU | tuning | laiath-engine-base | unset | no | WS DPAS gate/up |
| LAIATH_GEMMA4_WS_MREUSE_DOWN | tuning | laiath-engine-base | unset | no | WS M-reuse down |
| LAIATH_GPU | config | laiath-engine-base | unset | no | GPU device selector |
| LAIATH_GPU_MEMCPY_BACKTRACE | debug-trace | laiath-kernels | unset | no | backtrace on GPU memcpy |
| LAIATH_GU2 | tuning | laiath-kernels | 1 | no | 0 = rollback to the K2 grouped IQ gate/up kernel instead of the bit-equal GV2 kernel, for the decode and the m-row verify entries (native, read per call) |
| LAIATH_GU2_RGW | tuning | laiath-kernels | 16 | no | rows (threads) per work-group of the GV2 grouped IQ gate/up kernel: 8, 16 or 32; outputs are identical, launch shape only (native, read per call) |
| LAIATH_GU2_PIPE | tuning | laiath-kernels | 0 | no | 1 = opt in to the pipelined GV3 variant of the GV2 grouped IQ gate/up kernel (esimd_dequant_iq2.cpp); bit-equal to K2 in kernel tests but the engine output diverged (t656), do not enable (native, read per call) |
| LAIATH_GU_Q8 | tuning | laiath-kernels | 0 | no | 1 = opt in to the GQ8 IQ2_S verify-row gate/up kernel with q8 activations and dp4a dots (esimd_dequant_iq2.cpp); numerics differ from GV2/K2 (native, read per call) |
| LAIATH_GU_Q8_RGW | tuning | laiath-kernels | 8 | no | rows per work-group of the GQ8 gate/up kernel: 8 or 16 (any other value uses 8); launch shape only, takes effect with LAIATH_GU_Q8=1 (esimd_dequant_iq2.cpp, native, read per call) |
| LAIATH_GUARD_GGUF_DIR | test-only | laiath-engine-base,laiath-model | unset | r | test GGUF dir for guard tests |
| LAIATH_G_ADAPT_NOSYNC | debug-fault | laiath-engine-base | off | no | q4m-dec G experiment: adaptive DF2 route without the post-verify queue drain |
| LAIATH_G_ANCHOR_ASYNC | tuning | laiath-engine-base | off | no | q4m-dec G: `1` = the drafter anchor id goes up through a pinned word and an in-queue copy instead of a blocking copy |
| LAIATH_G_EMB_DEV | tuning | laiath-engine-base | off | no | q4m-dec G: `1` = verify embedding rows gathered packed into pinned staging and dequantised on the device (bit-identical) |
| LAIATH_G_EMB_FAST | tuning | laiath-engine-base | off | no | q4m-dec G: `1` = fast host Q5_K dequant of the verify embedding rows (bit-identical) |
| LAIATH_G_EMB_FAST_CHECK | debug-trace | laiath-engine-base | unset | no | q4m-dec G: `1` checks every row of the `LAIATH_G_EMB_FAST` Q5_K dequant against the reference once and prints the count of differing values |
| LAIATH_G_HOSTPROF | debug-trace | laiath-engine-base | unset | no | q4m-dec G: `1` prints per-phase host time medians of the DF2 draft -> verify path every 200 rounds (`[g_hostprof]` line) |
| LAIATH_G_PLE_ADVISE_WORKER | debug-fault | laiath-engine-base | off | no | q4m-dec G experiment: PLE table madvise on a worker thread |
| LAIATH_G_PLE_POPULATE | tuning | laiath-engine-base | off | no | q4m-dec G: `1` = PLE table pages populated up front (no first-touch faults on the verify path) |
| LAIATH_G_SEL_PF | debug-fault | laiath-engine-base | off | no | q4m-dec G experiment: prefetch in the DF2 candidate selector |
| LAIATH_G_SPIN_NS | debug-fault | laiath-kernels | 0 | no | q4m-dec G: inject a host spin of this many ns at the phases selected by `LAIATH_G_SPIN_PHASE` (host-bound sensitivity experiments) |
| LAIATH_G_SPIN_PHASE | debug-fault | laiath-kernels | 3 | no | q4m-dec G: phase bit mask for `LAIATH_G_SPIN_NS` |
| LAIATH_G_TS | debug-trace | laiath-engine-base | unset | no | q4m-dec G3: `1` enqueues in-order device timestamps at DF2 round phases and prints per-transition device-time medians every 200 rounds (`[g_ts]` line) |
| LAIATH_HC_BCDE_FUSED | tuning | laiath-kernels | 1 | no | qwen4exp hc steps B-E as two fused launches (bit-identical); 0 = rollback to the four-launch chain |
| LAIATH_HC_MROW_DEBUG | debug-fault | laiath-kernels | unset | no | `1` prints the qwen4moe hc mix m-row residency bitmask (64-WG grid, 16-WG small-device grid, row-tiled grid) once per device to stderr; on an integrated GPU also the line `hc_mix_mrow residency effective=0x<hex> onepass_m2_8=<0 or 1>` after the counter gate (bits 9-15: the one-pass grid of m = 2..8, task 12-13 KD4) |
| LAIATH_HC_UPC_VARIANT | debug-fault | laiath-kernels | 0 | no | hyper-connection up-collapse launch-shape variant (native); 0 = default |
| LAIATH_HF_DIR | test-only | laiath-engine-base | unset | r | test HF reference dir |
| LAIATH_HTTP_TRACE_FILE | debug-dump | laiath-api | unset | w | writes every inbound request/response trace line plus launch argv and all LAIATH_* env values to a file |
| LAIATH_H_DRAFT_HEAD_DPAS | tuning | laiath-engine-base | off | no | q4m-dec-H: `1` runs the subset draft head (`LAIATH_DF2_DRAFT_VOCAB`) on the XMX m-row Q8_0 kernel `laiath_q8_0_dpas_rows_bf16in` (subset padded to a multiple of 64 real ids); draft logits only, tolerance vs the SOA head |
| LAIATH_H_GDNIN_GS | tuning | laiath-kernels | 5 | no | q4m-dec-H: rows per row group (4 or 6) of the dGPU m-row GDN in-proj at m = 6..8 (default 5: 5 + 1..3); bit-identical per row |
| LAIATH_H_GDN_K2ONE | tuning | laiath-kernels | off | no | q4m-dec-H: 1 = the dGPU GDN core1 m = 6..8 K2R (ssm_out) as one 8-row group (one weight pass, 128 KiB SLM / WG) instead of two 4-row groups; bit-identical rows |
| LAIATH_H_IQ4_DPAS | tuning | laiath-kernels | 0 | no | q4m-dec-H: 1 = XMX launch 2 (IQ4_XS gate/up, x as 3 bf16 parts, codes as exact bf16) of the dGPU IQ4_XS verify MoE union-major path (m 2..8); verify contract (row-invariant, tolerance vs m = 1) |
| LAIATH_H_IQ4_XDUMP | debug-dump | laiath-engine-base | unset | no | q4m-dec-H: file to append the input rows of the first 2400 IQ4_XS m-row MoE calls (bench replay; blocking D2H per call, never a timing run) |
| LAIATH_H_MOE_DEFER | tuning | laiath-engine-base | off | no | q4m-dec H4: `1` = the routed MoE prefill combine is deferred into the next layer hc_combine_norm (bit-identical) |
| LAIATH_H_UPC_ST | tuning | laiath-kernels | off | no | q4m-dec-H: `1` = prefill `hc_up_collapse` epilogue staged in SLM, whole-line 1D block stores of mixed f32 / bf16 per token row (no half-line scatters); bit-identical |
| LAIATH_INKLING2_EXPERT_POOL_MARGIN_MIB | config | laiath-api,laiath-engine-base | 512 | no | Inkling-2 routed-expert slot pool safety margin in MiB (set from `--expert-pool-margin-mib`; explicit env wins) |
| LAIATH_INKLING2_EXPERT_RESIDENT_GIB | config | laiath-api,laiath-engine-base | unset | no | Inkling-2 routed-expert resident budget in GiB, `auto` or a number (set from `--expert-resident-gib`; explicit env wins) |
| LAIATH_INKLING2_TAP_DUMP | debug-dump | laiath-engine-base | unset | w | diag-only: a directory that receives, at the next Inkling-2 prefill, the target taps `taps.npy` [rows,4,2304] (application ids 5, 23, 41 inputs and the final-norm output), `head_in.npy` (LM-head input row of each prefill row) and `logits_argmax.npy` (argmax of each row's all-row logits); the draft side is written by the same writer when a draft is loaded; computes all-row logits, never a timing run |
| LAIATH_INT4_DEBUG_LAYERS | debug-trace | laiath-engine-base | unset | no | INT4 per-layer debug (inferred) |
| LAIATH_INT4_DEBUG_LM | debug-trace | laiath-engine-base | unset | no | INT4 LM debug (inferred) |
| LAIATH_INT4_DEBUG_LM_CPUREF | debug-fault | laiath-engine-base | unset | no | CPU reference LM head path |
| LAIATH_IQ4XS_GEMV | tuning | laiath-kernels | auto | no | IQ4_XS GEMV variant (base, r1, r2) (native) |
| LAIATH_IQ4XS_MROW | tuning | laiath-kernels | auto | no | IQ4_XS m-row GEMV rows per sub-group (auto, old, r1, r2, r4; rows bit-identical) (native) |
| LAIATH_KD12 | tuning | laiath-kernels | 1 | no | 0 keeps the K2 / 4-row kernel instead of the KD-12 row-tiled kernel (native) |
| LAIATH_KD12_GU | tuning | laiath-kernels | 0 | no | 1 opts in the KD-12 row-tiled grouped gate/up IQ kernel (native) |
| LAIATH_KEEP_TOKEN_EMBD | tuning | laiath-engine-base | unset | no | keep token embedding resident |
| LAIATH_KQUANT_MOE_CHUNKED | tuning | laiath-engine-base | unset | no | chunked K-quant MoE |
| LAIATH_KQUANT_MOE_OPTA | tuning | laiath-engine-base | unset | no | K-quant MoE opt A |
| LAIATH_KQUANT_MOE_OPTA_MIN_NT | tuning | laiath-engine-base | unset | no | opt A min NT |
| LAIATH_KV_FORMAT | config | laiath-api,laiath-engine,laiath-engine-base | unset | no | KV cache dtype |
| LAIATH_KV_SPILL_POLICY | tuning | laiath-api,laiath-cache | unset | no | KV spill policy |
| LAIATH_KV_TIERS | config | laiath-api,laiath-cache | unset | no | number of KV tiers |
| LAIATH_LAYER_TRACE | debug-trace | laiath-engine-base | unset | no | per-layer trace |
| LAIATH_LAYER_TRACE_TAG | debug-trace | laiath-engine-base | unset | no | trace tag |
| LAIATH_LLAMA_FUSED_QKV | tuning | laiath-engine-base | 1 (on) | no | `0` opts out of the llama fused Q+K(+V) m=1 decode launch (`laiath_dequant_matvec_q4_k_soa_m1_qkv_seg`) and runs the separate Q/K/V GEMVs |
| LAIATH_LLAMA_PREFILL_G8 | tuning | laiath-engine-base | 1 (on) | no | `0` opts out of the group-8 hd128 paged prefill attention route for llama (K/V-sharing flash kernel, f32 accumulate) and uses the fallback path |
| LAIATH_LM_HEAD_BF16IN | tuning | laiath-engine-base | unset | no | bf16 LM-head input |
| LAIATH_LOG_DIR | config | laiath-api | unset | w | log directory |
| LAIATH_LOG_FORMAT | config | laiath-api | unset | no | text/json log format |
| LAIATH_MARGINAL_PER_CACHED_MB | tuning | laiath-engine-base | unset | no | memory model per cached layer |
| LAIATH_MARKERS_PATH | test-only | laiath-test-macros | unset | r | path of test_markers.yaml read by build.rs |
| LAIATH_MARKER_STRICT | test-only | laiath-test-macros | unset | no | proc-macro strictness at compile time |
| LAIATH_MAX_CACHED_LAYERS | tuning | laiath-engine-base | unset | no | max cached layers |
| LAIATH_MAX_DECODE_LATENCY_MS | tuning | laiath-engine-base | unset | no | decode latency cap |
| LAIATH_MC5_DK2_OFF | tuning | laiath-engine-base | unset | no | disable MC5 DK2 optimization |
| LAIATH_MC5_PF4A_OFF | tuning | laiath-engine-base | unset | no | disable PF4A |
| LAIATH_MC5_PF4_OFF | tuning | laiath-engine-base | unset | no | disable PF4 |
| LAIATH_MC5_PF5R_OFF | tuning | laiath-engine-base | unset | no | disable PF5R |
| LAIATH_MC5_PF5W_OFF | tuning | laiath-engine-base | unset | no | disable PF5W |
| LAIATH_MC5_PREDICTOR_GGUF | config | laiath-engine-base | unset | r | MiniCPM5 router-predictor GGUF path for S5 expert prefetch |
| LAIATH_MC5_PREFETCH | tuning | laiath-engine-base | unset | no | MiniCPM5 S5 predictor prefetch switch (needs expert offload on) |
| LAIATH_MC5_PREFETCH_VERIFY | tuning | laiath-engine-base | unset | no | prefetch on DSpark verify rows (needs LAIATH_MC5_PREFETCH on) |
| LAIATH_MC_CACHE_DIR | config | laiath-engine | `<gguf dir>/mc-rank-cache` | rw | multi-card rank-file cache directory |
| LAIATH_MC_CHECK_REPLICATED | debug-dump | laiath-engine | unset | no | `1`: rank 1 also dumps its replicated tensors for the compare tool |
| LAIATH_MC_ERROR_DRAIN_S | config | laiath-multicard | 600 | no | multi-card barrier and error-drain bound in seconds |
| LAIATH_MC_FAULT_INJECT | debug-fault | laiath-multicard | unset | no | `rank<r>:coll<k>` or `rank<r>:sync`: inject a rank fault (error-path tests) |
| LAIATH_MC_POOL_TRACE | debug-trace | laiath-engine | unset | no | `1`: print MC-POOL / MC-GDN-REFS lines after each 2-card call |
| LAIATH_MEMPROF_HZ | config | laiath-engine-base | unset | no | host memory sampler rate in Hz (positive float; needs LAIATH_MEMTRACE_LOG; unset = sampler off) |
| LAIATH_MEMTRACE_LOG | config | laiath-engine-base | unset | w | memory trace log file; also the memprof sink, read with plain env::var so a release build without `diagnostics` still writes it |
| LAIATH_MEM_BUDGET_GIB | config | laiath-engine-base | unset | no | total-memory budget in GiB for UMA boxes: load-time fit check and KV gate (unset = off) |
| LAIATH_MMPROJ_GGUF | test-only | laiath-engine-base | unset | r | mmproj GGUF path read by the video ViT tests in `vit_forward.rs` (unset = the tests' built-in path) |
| LAIATH_MODEL_DIR | test-only | laiath-test-meta | unset | r | model root folder of every test that reads a model or model-share fixture (set by the CI kernel-ULT and e2e scripts); tests name files relative to it through `laiath_test_meta::model_path("<dir>/<file>")`, and an unset variable or a missing file panics (no skip, no absolute fallback) |
| LAIATH_MOE_BATCHED_DEQUANT | tuning | laiath-engine-base | unset | no | batched dequant |
| LAIATH_MOE_CPU_EXPERTS | tuning | laiath-engine-base | unset | no | CPU experts gate |
| LAIATH_MOE_CPU_EXPERTS_CPUS | tuning | laiath-engine-base | unset | no | CPU list for CPU experts |
| LAIATH_MOE_CPU_EXPERTS_DIAG | debug-trace | laiath-engine-base | unset | no | CPU experts diag |
| LAIATH_MOE_CPU_EXPERTS_NUMERICS | tuning | laiath-engine-base | unset | no | CPU experts numerics mode |
| LAIATH_MOE_CPU_EXPERTS_PROMOTE_AFTER | tuning | laiath-engine-base | unset | no | CPU experts promote on the Nth host hit |
| LAIATH_MOE_DEVICE_GATHER | tuning | laiath-engine-base | unset | no | device gather |
| LAIATH_MOE_DGPU_TIERS | tuning | laiath-engine-base | unset | no | dGPU tiers |
| LAIATH_MOE_DN_P | tuning | laiath-kernels | unset | no | q4m-dec I: `2` = latency-hiding Q5_K / Q6_K MoE prefill down (bit-identical to v1) |
| LAIATH_MOE_DN_V2 | tuning | laiath-kernels | 0 | no | Qwen4-MoE prefill fused down+combine v2 (native, opt-in: hung the GPU with MTP at 32K); 0 = v1 down + combine |
| LAIATH_MOE_DRAIN_N | tuning | laiath-engine-base | unset | no | drain interval |
| LAIATH_MOE_EXPERT_STREAM | tuning | laiath-engine-base | unset | no | expert streaming |
| LAIATH_MOE_EXPERT_STREAM_GROUPS | tuning | laiath-engine-base | unset | no | stream groups |
| LAIATH_MOE_GGEMM_MIN_SEQ_LEN | tuning | laiath-engine-base | unset | no | GGEMM min seq len |
| LAIATH_MOE_GU_B7 | tuning | laiath-kernels | off | no | q4m-dec I: `1` = Q4_K MoE prefill gate/up on the g_b7 kernel (persistent + block-tiled; bf16 act rounding may differ at ties) |
| LAIATH_MOE_GU_OPT | tuning | laiath-kernels | 1 | no | Qwen4-MoE prefill gate/up optimized kernel (native); 0 = previous |
| LAIATH_MOE_HOST_TIER_MB | tuning | laiath-engine-base | unset | no | host tier size |
| LAIATH_MOE_KV_BONUS_MB | tuning | laiath-engine-base | unset | no | KV bonus MB |
| LAIATH_MOE_OPTA_MIN_NT | tuning | laiath-engine-base | unset | no | opt A min NT |
| LAIATH_MOE_PF_ABLATE | debug-fault | laiath-engine-base | unset | no | prefetch ablation |
| LAIATH_MOE_PF_DIAG | debug-trace | laiath-engine-base | unset | no | prefetch diag |
| LAIATH_MOE_PF_V1 | tuning | laiath-kernels | on | no | Qwen4-MoE prefill v1 down + combine (native); 0 = round-P1 path |
| LAIATH_MOE_PREFETCH_PROBE | debug-trace | laiath-engine-base | unset | no | prefetch probe |
| LAIATH_MOE_PREFILL_FROM_TIERS | tuning | laiath-engine-base | unset | no | prefill from tiers |
| LAIATH_MOE_PREFILL_PROF | debug-trace | laiath-engine-base | unset | no | prefill profiling |
| LAIATH_MOE_PREFILL_STAGING_SLOTS | tuning | laiath-engine-base | unset | no | staging slots |
| LAIATH_MOE_RECYCLE_N | tuning | laiath-engine-base | unset | no | recycle interval |
| LAIATH_MOE_RT_V2 | tuning | laiath-kernels | on | no | Qwen4-MoE prefill router/top-k/placement v2 (native); 0 = previous |
| LAIATH_MOE_SCATTER_V2 | tuning | laiath-engine-base | unset | no | scatter v2 kernel |
| LAIATH_MOE_SLOT_TABLE | tuning | laiath-engine-base | unset | no | slot table |
| LAIATH_MOE_SSD_ENABLE | config | laiath-api,laiath-engine-base | unset | no | enable SSD MoE offload |
| LAIATH_MOE_SSD_POOL_FRACTION | tuning | laiath-engine-base | unset | no | SSD pool fraction |
| LAIATH_MOE_SSD_STORE_DIR | config | laiath-engine-base | unset | rw | directory of the SSD expert store |
| LAIATH_MOE_TABLE_MAINT_EVERY | tuning | laiath-engine-base | unset | no | table maintenance interval in steps (default 2 on qwen4exp with `LAIATH_Q4E_MAINT_OVERLAP` on, else 4; unset, 0 or non-numeric = default) |
| LAIATH_MOE_TABLE_PREFETCH | tuning | laiath-api,laiath-engine-base | unset | no | table prefetch |
| LAIATH_MOE_TABLE_PROMOTE_MAX | tuning | laiath-engine-base | unset | no | promote max |
| LAIATH_MOE_TABLE_SPARE_HOST | tuning | laiath-engine-base | unset | no | spare host slots of the expert table (default 32; clamp 0..=2048) |
| LAIATH_MOE_TABLE_SEED_MAX | tuning | laiath-engine-base | unset | no | seed max |
| LAIATH_MOE_TABLE_PROFILE | tuning | laiath-engine-base | unset | no | table boot placement profile file (LAIATH format written by LAIATH_MOE_TABLE_PROFILE_SAVE; shape-checked only, use the file of the same model) |
| LAIATH_MOE_TABLE_PROFILE_SAVE | tuning | laiath-engine-base | unset | no | write table decode-hit profile at request end (disabled when equal to LAIATH_MOE_TABLE_PROFILE) |
| LAIATH_MOE_TIERS_SLOW_COPY_MB | tuning | laiath-engine-base | unset | no | slow-copy threshold |
| LAIATH_MOE_TIERS_VERIFY | debug-trace | laiath-engine-base | unset | no | verify tier copies (inferred) |
| LAIATH_MOMENT_CHILD | test-only | laiath-engine-base | unset | no | child-process marker in a test |
| LAIATH_MTP_BATCHED_PREFILL | tuning | laiath-engine-base | unset | no | batched MTP prefill |
| LAIATH_MTP_BATCHED_PREFILL_MIN_M | tuning | laiath-engine-base | unset | no | min M |
| LAIATH_MTP_CHAINED_DRAFT | tuning | laiath-engine-base | unset | no | chained draft |
| LAIATH_MTP_DEBUG | debug-trace | laiath-engine-base | unset | no | MTP debug output |
| LAIATH_MTP_DIAG | debug-trace | laiath-engine-base | unset | no | MTP diag |
| LAIATH_MTP_DRAFT_SIZE | tuning | laiath-api,laiath-engine,laiath-engine-base | unset | no | MTP draft size |
| LAIATH_MTP_FAST_DRAFT | tuning | laiath-engine-base | unset | no | fast draft |
| LAIATH_MTP_MODE | tuning | laiath-engine-base | unset | no | MTP scratch mode |
| LAIATH_MTP_OVERLAY | tuning | laiath-engine-base | unset | no | MTP overlay |
| LAIATH_MTP_PHASE | debug-trace | laiath-engine-base | unset | no | MTP phase print |
| LAIATH_MTP_PREFILL_SKIP_LM | tuning | laiath-engine-base | unset | no | skip LM head in MTP prefill (perf; inferred) |
| LAIATH_MTP_PROFILE | debug-trace | laiath-engine-base | unset | no | MTP profiling |
| LAIATH_MTP_RADIX_HIT_DISABLE | tuning | laiath-engine | unset | no | disable radix hit for MTP |
| LAIATH_MTP_SCHEDULER | tuning | laiath-engine | unset | no | MTP scheduler mode |
| LAIATH_MTP_SKIP_BISECT | debug-fault | laiath-engine-base | unset | no | skip-bisect debugging |
| LAIATH_MTP_SKIP_DECODER | debug-fault | laiath-engine-base | unset | no | skip MTP decoder |
| LAIATH_MTP_SWAP | tuning | laiath-engine-base | unset | no | MTP swap |
| LAIATH_MULTI_M_GEMV | tuning | laiath-engine-base | unset | no | multi-M GEMV |
| LAIATH_MUSE_GLIMMER_SPEC_ADAPTIVE | tuning | laiath-engine-base | unset (= 0, off) | no | opt-in per-round verify width on the muse-glimmer DFlash2 spec route from the drafter's chain confidence and the per-width round cost; unset or 0 = fixed width 3, 1 = on, other values refused at server start; a set LAIATH_DFLASH2_VERIFY_WIDTH fixes the width; widths 2..8; no lookup |
| LAIATH_MUSE_GLIMMER_SPEC_EXPLORE | tuning | laiath-engine-base | 32 | no | with the muse-glimmer adaptive width on: every Nth drafter round verifies at the widest width so low-confidence positions keep being measured; 0 = off; non-integers refused at server start |
| LAIATH_MUSE_GLIMMER_VERIFY_DPAS_MIN_M | tuning | laiath-engine-base | unset (= 5 on the muse-glimmer adaptive width, off otherwise) | no | muse-glimmer spec verify: from this many rows per verify call the IQ3_XXS projections use the matrix-unit (DPAS) entries; 0 = off on every route; 1..16 applies on every muse spec route; rows equal the exact entries' rows only outside near ties; other values refused at server start |
| LAIATH_NO_MTP | config | laiath-api,laiath-engine-base | unset | no | disable MTP entirely |
| LAIATH_NPU_ARTIFACT_DIR | config | laiath-npu-engine | unset | r | NPU artifact directory |
| LAIATH_NPU_DEVICE_DLL | config | laiath-npu-engine | unset | r | path of the NPU device DLL (the load call itself was not read) |
| LAIATH_NPU_PREFILL_CHUNK | tuning | laiath-npu-engine | unset | no | NPU prefill chunk |
| LAIATH_NPU_TEST_GGUF | test-only | laiath-npu-engine | unset | r | GGUF path in a test |
| LAIATH_NVME_OFFLOAD_BUDGET_GB | config | laiath-engine-base | unset | no | NVMe offload budget |
| LAIATH_NVME_OFFLOAD_DIR | config | laiath-api,laiath-engine-base,laiath-npu-engine | unset | rw | directory for KV/GDN spill files (master switch for offload) |
| LAIATH_OFFLOAD_DIR | config | laiath-engine-base | unset | rw | alias of NVME_OFFLOAD_DIR |
| LAIATH_OFFLOAD_DURABLE | tuning | laiath-engine-base | unset | no | durable (fsync) offload writes |
| LAIATH_OFFLOAD_TIMING | debug-trace | laiath-cache,laiath-engine,laiath-engine-base | unset | no | offload timing logs |
| LAIATH_OSCAR_BATCHED_OFFLOAD_MOE | tuning | laiath-engine-base | unset | no | OSCAR batched offload MoE |
| LAIATH_OSCAR_FUSED_DECODE | tuning | laiath-engine,laiath-engine-base | unset | no | OSCAR fused decode |
| LAIATH_OSCAR_MIN_CONTEXT | tuning | laiath-engine-base | unset | no | OSCAR min context |
| LAIATH_OSCAR_MTP | tuning | laiath-engine | unset | no | OSCAR MTP |
| LAIATH_OSCAR_PREFILL_BF16SDP | tuning | laiath-engine-base | unset | no | OSCAR bf16 SDP |
| LAIATH_OSCAR_ROT_K | tuning | laiath-engine-base | unset | no | OSCAR K rotation |
| LAIATH_OSCAR_ROT_V | tuning | laiath-engine-base | unset | no | OSCAR V rotation |
| LAIATH_PF_LAYER_TIMING | debug-trace | laiath-engine-base,laiath-engine | unset | no | 1 = per-layer prefill timing output |
| LAIATH_PGQ_GRAIN | debug-fault | laiath-kernels | 0 | no | A/B tile grain for the quantized prefill GEMM (native); 0 = caller grain |
| LAIATH_PGQ_Q8_WOQ | debug-fault | laiath-kernels | unset | no | 1 = Q8 weight-only-quant arm of the quantized prefill GEMM (native) |
| LAIATH_PIN_BUDGET_PCT | config | laiath-engine | unset | no | pin budget percent |
| LAIATH_PLE_GGUF | test-only | laiath-engine-base | unset | r | first qwen4exp GGUF shard for the PLE prefetch test |
| LAIATH_PLE_RAW | tuning | laiath-engine-base | on | no | Qwen4-MoE prefill per-layer-embedding raw path; 0 = previous |
| LAIATH_POOL_BLOCKS | config | laiath-api,laiath-engine-base | unset | no | KV pool blocks |
| LAIATH_POOL_CUSHION | config | laiath-api,laiath-engine-base | unset | no | KV pool cushion |
| LAIATH_PRED_GGUF | test-only | laiath-engine-base | unset | r | predictor GGUF path in an ignored test |
| LAIATH_PRED_TARGET_GGUF | test-only | laiath-engine-base | unset | r | target GGUF path in an ignored predictor test |
| LAIATH_PREFILL_BUF_REUSE | tuning | laiath-engine-base | unset | no | prefill buffer reuse |
| LAIATH_PREFILL_CHUNK | tuning | laiath-runtime | unset | no | prefill chunk (scheduler) |
| LAIATH_PREFILL_CHUNK_SIZE | config | laiath-api,laiath-engine-base | unset | no | prefill chunk size |
| LAIATH_PREFILL_DPAS_PAGED | tuning | laiath-engine-base | unset | no | DPAS paged prefill |
| LAIATH_PREFILL_DPAS_PAGED_HP_SPLIT_PAIRS | tuning | laiath-engine-base | unset | no | HP split pairs |
| LAIATH_PREFILL_DPAS_PAGED_LONGSEQ | tuning | laiath-engine-base | unset | no | long-seq path |
| LAIATH_PREFILL_DPAS_PAGED_MAX_SEQ_K | tuning | laiath-engine-base | unset | no | max seq K |
| LAIATH_PREFILL_M64_BF16IN | tuning | laiath-engine-base | unset | no | M64 bf16 input |
| LAIATH_PREFILL_M64_ONEDNN | tuning | laiath-engine-base | unset | no | oneDNN M64 |
| LAIATH_PREFILL_M64_ONEDNN_Q4K | tuning | laiath-engine-base | unset | no | oneDNN M64 Q4K |
| LAIATH_PREFILL_M64_ONEDNN_Q4_0 | tuning | laiath-engine-base | unset | no | oneDNN M64 Q4_0 |
| LAIATH_PREFILL_M64_ONEDNN_Q5K | tuning | laiath-engine-base | unset | no | oneDNN M64 Q5K |
| LAIATH_PREFILL_M64_ONEDNN_Q6K | tuning | laiath-engine-base | unset | no | oneDNN M64 Q6K |
| LAIATH_PREFILL_M64_ONEDNN_Q8_0 | tuning | laiath-engine-base | unset | no | oneDNN M64 Q8_0 |
| LAIATH_PREFILL_M64_ONEDNN_Q8_0_SOA | tuning | laiath-engine-base | unset | no | oneDNN M64 Q8_0 SoA |
| LAIATH_PREFILL_ONEDNN_DETERMINISTIC | tuning | laiath-engine-base,laiath-kernels | unset | no | deterministic oneDNN prefill. C++ dense prefill primitives (`prefill_gemm_quant.cpp`, incl. the qwen4moe pair GEMM) are deterministic by default since issue 301; `0`/`off` opts out to the old split-K kernels. The Rust bf16-input `_det` GEMM (`onednn_bf16_bt_prefill`) follows the same default (on unless `0`/`off`); `1` additionally skips the f32-input oneDNN fallback, which stays opt-in |
| LAIATH_PREFILL_POOL_PROFILE | debug-trace | laiath-engine-base | unset | no | prefill pool profiling |
| LAIATH_PREFILL_SOA_KQ | tuning | laiath-engine-base | unset | no | SoA K-quant prefill |
| LAIATH_PREFILL_SOA_KQ_Q4K | tuning | laiath-engine-base | unset | no | SoA Q4K |
| LAIATH_PREFILL_SOA_KQ_Q5K | tuning | laiath-engine-base | unset | no | SoA Q5K |
| LAIATH_PREFILL_SOA_KQ_Q6K | tuning | laiath-engine-base | unset | no | SoA Q6K |
| LAIATH_PREFILL_SOA_KQ_Q8_0 | tuning | laiath-engine-base | unset | no | SoA Q8_0 |
| LAIATH_QWEN4_SMALLM_MGRID | tuning | laiath-engine-base | unset | no | Qwen4 Q8_0 m=2..64 one-launch route; 0 = off |
| LAIATH_QWEN4_SMALLM_ONEDNN | tuning | laiath-engine-base | unset | no | Qwen4 chunk-major prefill chunks with m >= N (default 10) take the m > 64 oneDNN / bf16-staged arms (dense, shared expert, FA glue); not row-invariant, so prefill logits differ from the m-row path within the m > 64 tolerance class; verify/decode and row-invariant scopes unchanged; 0 = off |
| LAIATH_PREFIX_WAIT | tuning | laiath-api,laiath-engine | unset | no | prefix wait |
| LAIATH_PROBE_NAN | debug-fault | laiath-engine-base | unset | no | NaN probe |
| LAIATH_PROFILE | debug-trace | laiath-engine-base | unset | no | decode profiling |
| LAIATH_PROFILE_CHUNK | debug-trace | laiath-engine-base | unset | no | chunk profiling |
| LAIATH_PROFILE_GDN_SUBSTEPS | debug-trace | laiath-engine-base | unset | no | GDN substep profiling |
| LAIATH_PROFILE_LAYERS | debug-trace | laiath-engine-base | unset | no | per-layer profiling with gpu.sync |
| LAIATH_PROFILE_MOE | debug-trace | laiath-engine-base | unset | no | MoE profiling |
| LAIATH_PROFILE_PGQ_BUILD | debug-trace | laiath-kernels | unset | no | timing prints of the prefill quant GEMM build (native) |
| LAIATH_PROFILE_PREFILL | debug-trace | laiath-engine-base | unset | no | prefill profiling |
| LAIATH_PROFILE_PREFILL_LAYERS | debug-trace | laiath-engine-base | unset | no | prefill per-layer profiling |
| LAIATH_PROFILE_RELOAD | debug-trace | laiath-engine-base | unset | no | expert reload profiling |
| LAIATH_PROMPT_IDS_HASH | debug-trace | laiath-engine | unset | no | prompt-ids hash logging |
| LAIATH_PTQ1_0_GEMM_FUSED | tuning | laiath-kernels | on unless "0"/"off" | no | fused PTQ1_0 prefill GEMM; "0"/"off" forces the oneDNN path for every shape (native) |
| LAIATH_PTQ1_0_GEMV_DPAS | tuning | laiath-kernels | on unless "0"/"off" | no | PTQ1_0 decode GEMV DPAS path; "0"/"off" selects the XVE ladder for every shape (native) |
| LAIATH_Q4E_GDN_FUSED | tuning | laiath-engine-base | on unless "0" | no | qwen4exp GDN decode core (alpha/beta, conv1d .. gated norm) in one launch per layer for AR decode and MTP verify rows (bit-equal to the chain); "0" = the per-launch F32 chain (rollback) |
| LAIATH_Q4E_GGUF | test-only | laiath-engine-base | unset | r | first Qwen3.8 Flash (qwen4exp) trunk GGUF shard for the ignored MTP and rows real-model tests |
| LAIATH_Q4E_LOSSY_ARM | test-only | laiath-engine-base | unset | r | arm label printed by the lossy-probe tests `q4e_lossy_record` / `q4e_lossy_compare` (B, P75, P100, GQ8, CTL-M) |
| LAIATH_Q4E_LOSSY_EXTRA_IDS | test-only | laiath-engine-base | unset | r | optional token-id file (any non-digit separator) adding the `doc32k` prompt to the lossy-probe tests |
| LAIATH_Q4E_LOSSY_REF | test-only | laiath-engine-base | unset | r | path of the lossy-probe reference JSON written by `q4e_lossy_record` and read by `q4e_lossy_compare` |
| LAIATH_Q4E_MAINT_OVERLAP | tuning | laiath-engine-base | on | no | default on (unset or any value but `0`): qwen4exp MTP: run the table maintenance scan, selection and tier copy submits after the next draft chain is submitted (pre step at the verify drained point keeps the hits and smoe-counter readbacks); with CPU experts armed, `LAIATH_Q4E_SMOE=1`, or table prefetch on it falls back to the serial step (one `q4e maint_overlap fallback reason=<r>` line); `0` = serial maintenance inside verify |
| LAIATH_Q4E_MTP_GGUF | test-only | laiath-engine-base | unset | r | Qwen3.8 Flash MTP head GGUF for the ignored MTP head, draft and verify tests |
| LAIATH_Q4E_MTP_RT | test-only | laiath-engine-base | unset | r | oracle dir (`dense.bin`, `dense.txt`) for the ignored MTP head_loads test |
| LAIATH_Q4E_MTP_SRC | test-only | laiath-engine-base | unset | r | BF16 source checkpoint of the MTP head for the ignored q2_0_experts_match_bf16_source test |
| LAIATH_Q4E_MTP_TRACE | debug-trace | laiath-engine-base | unset | no | one `[q4e_mtp] win` line per qwen4exp MTP verify window (Strata comparison) |
| LAIATH_Q4E_PF_LAYER_MS | debug-trace | laiath-engine-base | unset | no | per qwen4exp prefill call a `[q4e_prefill_layer_ms]` line (per-layer host ms: route / stage / compute / total) and a `[q4e_prefill_call_ms]` line; host stamps only, no device sync |
| LAIATH_Q4E_ROUND_HITS | debug-trace | laiath-engine-base | unset | no | one `[q4e_round]` line per qwen4exp MTP round with per-layer table entries / VRAM hits / host misses (one blocking `hits` D2H per round) and the round's host ms split (`ms_total/draft/verify/tier/other/diag`) |
| LAIATH_Q4E_SCAN_LOG | debug-trace | laiath-engine-base | unset | no | one `[q4e_scan]` line per q4e table phase-A scan: candidates, top scores, victim scores, promotions started, stop reason (diagnostics build only) |
| LAIATH_Q4E_SERVER_ARGS | test-only | laiath-engine-base | unset | no | server tier args echoed by the qwen4exp rows test fixture (applied through the process env of the run) |
| LAIATH_Q4E_SMOE | config | laiath-engine-base | unset | no | 1 = qwen4exp table mode: the table resolve runs the SMOE substitution variant on decode and verify rows (prefill never); opt-in, quality-gated (V27, WP-S1q35f); unset or any other value = base resolve; read once at table activation, independent of the generic `smoe_enabled()` (dGPU default on); logs `SMOE substitution on (qwen4exp LAIATH_Q4E_SMOE=1, ...)` or `off (qwen4exp base resolve)` |
| LAIATH_Q4K_BMG_BATCHED_META | tuning | laiath-engine-base | unset | no | Q4K BMG batched meta |
| LAIATH_Q4M_CB_ROW_CAP | test-only | laiath-engine-base | unset | no | test hook: caps the qwen4moe batched (cb) FA write / indexer / sparse-FA row ranges to the given rows (unset = the kernels' own `Q4M_ROWS_FA_CAP`) |
| LAIATH_Q4M_CB_TALLY | test-only | laiath-engine-base | unset | no | test hook: `1` counts every kernel FFI call site of the qwen4moe batched body for the tests' tally snapshot |
| LAIATH_Q4M_DRAFT_HEAD_Q4 | tuning | laiath-engine-base | on | no | Qwen4 MoE MTP draft head ranks rows with a 4-bit shadow of the output weight and rescores the near-maximum rows exactly (`0` disables); verify still decides every output token |
| LAIATH_Q4M_DRAFT_HEAD_Q4_CHECK | tuning | laiath-kernels | unset | no | `1` also runs the Q8_0 head and counts argmax mismatches on the host (blocking; experiments only; native read) |
| LAIATH_Q4M_DRAFT_HEAD_Q4_TAU | tuning | laiath-engine-base | 2.0 | no | rescore window of the 4-bit draft head: rows within this of the coarse maximum get the exact logit |
| LAIATH_Q4M_DRAFT_HEAD_ROWS | tuning | laiath-engine-base | on | no | draft head runs the m-row lm_head kernel at m = 1 instead of the per-row aosparity matvec + argmax (`0` disables) |
| LAIATH_Q4M_DRAFT_VOCAB | debug-fault | laiath-engine-base | 0 | no | low token ids the qwen4moe MTP draft argmax searches besides the special-token tail (`0` = full head, subset off by default: the 49152 subset misses CJK/Cyrillic tokens); acceptance only, verify decides every token |
| LAIATH_Q4M_EXPERT_UNION | debug-trace | laiath-engine-base | unset | no | `1` counts the distinct routed experts per MoE layer per verify call (m > 1) of a qwen4moe DFlash2 request and prints `Q4M-EXPERT-UNION m= verifies= layers= mean= min= max= q4k= q5k= iq4xs=` per verify width with `LAIATH_DFLASH2_STATS=1`; the probe adds blocking syncs, so a run with it on is a count run, never a timing run (the probe's f32 router can differ from the K-quant route's bf16-shadow router at near ties) |
| LAIATH_Q4M_FA_GLUE | tuning | laiath-engine-base | on | no | Qwen4-MoE prefill attention glue kernels; 0 = previous |
| LAIATH_Q4M_FA_MASK_DUMP | debug-dump | laiath-engine-base | unset | no | q4m-dec I: directory that receives the prefill sparse-attention selection masks (ULT replay input) |
| LAIATH_Q4M_FA_PREFILL_LEGACY | debug-fault | laiath-engine-base | unset | no | 1 = legacy Qwen4-MoE prefill flash attention |
| LAIATH_Q4M_FA_SKIP | tuning | laiath-kernels | off | no | q4m-dec I: `1` = masked prefill FA skips KV chunks no row of the work-group selected (same bits) |
| LAIATH_Q4M_FA_SKIP_STATS | debug-trace | laiath-engine-base | unset | no | q4m-dec I: `1` prints per-call statistics of the KV chunks a masked prefill FA launch could skip |
| LAIATH_Q4M_FA_SPARSE | tuning | laiath-engine-base | off | no | q4m-dec I: `1` = prefill FA over the union of indexer-selected key groups only (sparse, 16 tokens x 8 heads per work-group) |
| LAIATH_Q4M_FA_SP_NB1 | tuning | laiath-kernels | on | no | q4m-dec I: sparse prefill FA NB1 K/V loads (bit-identical); `0` = the original NBlocks = 2 loads |
| LAIATH_Q4M_FA_V2 | tuning | laiath-engine-base | on | no | Qwen4-MoE prefill flash attention v2; 0 = previous |
| LAIATH_Q4M_FORCE_DGPU_KERNELS | debug-fault | laiath-kernels | unset | no | `1` makes an integrated GPU (PTL) take the dGPU (B70) answer of `gpu::q4m_igpu_batch_kernels`: main's per-session Qwen4Moe MTP route (no batch engine) and main's exact qwen4moe row kernels (`*_dgpu` symbols), to test them on PTL |
| LAIATH_Q4M_GDN1_CHUNK | debug-fault | laiath-kernels | unset | no | `1` runs the Qwen4MoE GDN core1 lazy verify K1 (`laiath_qwen4moe_gdn_core1_rows_lazy` and `_sess`) in the chunked (WY) form with coalesced stores and no ssm_out prefetch (impl bits 240): tolerance vs the AR chain (not bit-equal), row m-invariant and R2R bitwise; unset = the row-loop K1, bit-equal to the AR chain; read once per process |
| LAIATH_Q4M_GDN1_K2RW | debug-fault | laiath-kernels | 3 | no | Qwen4MoE GDN core1 K2 form. Default `3` (df2-gdn-int r6): K2R, 2 rows per thread with 32-lane explicit-fma accumulators at 128 GRF, m = 2..5 single group, m = 6..8 as 2 groups of 4, batched `_sess` K2 with the same per-row order (tolerance vs AR / core_rows, rows bitwise m-invariant over m = 2..8, `_sess` = solo bitwise, R2R bitwise). `4`: K2R with 4 rows per thread (spills at m = 6..8). `0` / `1`: the K-M12 RW 1 K2 (bit-equal to core_rows), `2`: RW 2 (r3 form, bit-equal to `1`) |
| LAIATH_Q4M_GDN1_V2 | debug-fault | laiath-kernels | unset | no | Qwen4MoE GDN core1 experiment bits for A/B timing (bit 0 = K2V3 lane-per-row K2, bit 1 = full early ssm_out prefetch in K1, bit 2 = fused K1 + K2 launch, bit 3 = K1 with 4 state rows per thread); measured slower, unset = default path; read once per process |
| LAIATH_Q4M_GDN_LAZY | debug-fault | laiath-engine-base | on | no | lazy GDN commit of the qwen4moe snapshot verify: one state store per layer and verify instead of m (needs `LAIATH_Q4M_VERIFY_GDN_COMMIT`; `0` disables) |
| LAIATH_Q4M_GGUF | test-only | laiath-engine-base,laiath-model | unset | r | first Qwen4-35B-A3B GGUF shard for the ignored real-model tests |
| LAIATH_Q4M_HC_BF16OUT | tuning | laiath-engine-base | on | no | Qwen4-MoE hyper-connection bf16 output; 0 = previous |
| LAIATH_Q4M_HC_DOWN_SK | tuning | laiath-engine-base | 2 | no | Qwen4-MoE hyper-connection down split-K factor (capped); 0/1 = previous |
| LAIATH_Q4M_HC_FUSED | tuning | laiath-engine-base | on | no | Qwen4-MoE fused hyper-connection prefill; 0 = previous |
| LAIATH_Q4M_HC_MROW_DPAS | tuning | laiath-kernels | on (off in a DFlash2 process) | no | dGPU solo-verify qwen4moe hc mix m-row calls (`laiath_qwen4moe_hc_mix_mrow_verify_q8`, `hc_mix_rows`) run the XMX kernel `laiath_qwen4moe_hc_mix_mrow_dpas_q8_dgpu` (tolerance vs the m = 1 mix, row bits independent of m, R2R deterministic); `0` selects the `_dgpu` m-row kernel (bit-identical to m = 1); a -5 of the XMX kernel falls back to it; unset in a DFlash2 process (`--dflash2-draft` at engine start, or a DFlash2 drafter load): `0`, so the batched ragged verify rows stay bit-equal to the solo verify rows (Rule 9, `qwen4moe::q4m_request_exact_verify`, process-wide, prints `Q4M-EXACT-VERIFY`; engine start refuses with a config error when a knob was read before it); an explicit value wins, but the three MoE `*_ROWS_FMA` knobs see an explicit value only in `diagnostics` builds (`laiath_diag_getenv`) while `LAIATH_Q4M_HC_MROW_DPAS` follows `std::env` in every build; setting any of the four to `1` in a DFlash2 process defeats Rule 9 (unsupported); cost: solo DFlash2 at `--max-concurrent 1` and the batched AR body also lose the upstream relaxed speedup (t602: n=4 solo verify 79.2 vs 70.4 ms) |
| LAIATH_Q4M_HC_MROW_ROWLOOP | debug-fault | laiath-kernels | unset | no | `1` makes every qwen4moe hc mix m-row call (`laiath_qwen4moe_hc_mix_mrow_q8`, `laiath_qwen4moe_hc_mix_decode_q8` m >= 2) take the no-co-residency fallback (the m = 1 mix per row, bit-identical), the branch a device without room for the persistent grid (Arc 130V) takes; native read |
| LAIATH_Q4M_IDX_CMP | debug-trace | laiath-engine-base | 0 | no | q4m-dec I: `<v>` runs indexer score variant v next to the default on real data and prints the top-k agreement (blocking, never a timing run) |
| LAIATH_Q4M_IDX_DPAS | tuning | laiath-engine-base | off | no | q4m-dec I: indexer score on XMX with fp32 q split into bf16 terms: 32 (recommended) / 31 = 3 terms, 22 / 21 = 2 terms; unset = the XVE score |
| LAIATH_Q4M_IDX_V2 | tuning | laiath-engine-base | on | no | Qwen4-MoE prefill index kernel v2; 0 = previous |
| LAIATH_Q4M_IDX_V3 | debug-fault | laiath-engine-base | off | no | q4m-dec I experiment: indexer score3 variant (bitwise vs score2, slower) |
| LAIATH_Q4M_MOE_IQ4_ROWS_FMA | debug-fault | laiath-kernels | on (off in a DFlash2 process) | no | dGPU qwen4moe MoE IQ4_XS rows kernel (layers 0-7), 2 <= m <= 8: union-major dequant-once path (verify contract: tolerance vs m = 1, row m-invariant, R2R); `0` restores the bit-equal-to-m = 1 path; unset in a DFlash2 process (`--dflash2-draft` at engine start, or a DFlash2 drafter load): `0`, so the batched ragged verify rows stay bit-equal to the solo verify rows (Rule 9, `qwen4moe::q4m_request_exact_verify`, process-wide, prints `Q4M-EXACT-VERIFY`; engine start refuses with a config error when a knob was read before it); an explicit value wins, but the three MoE `*_ROWS_FMA` knobs see an explicit value only in `diagnostics` builds (`laiath_diag_getenv`) while `LAIATH_Q4M_HC_MROW_DPAS` follows `std::env` in every build; setting any of the four to `1` in a DFlash2 process defeats Rule 9 (unsupported); cost: solo DFlash2 at `--max-concurrent 1` and the batched AR body also lose the upstream relaxed speedup (t602: n=4 solo verify 79.2 vs 70.4 ms) |
| LAIATH_Q4M_MOE_IQ4_ROWS_FMVAR | debug-fault | laiath-kernels | 0 | no | dGPU qwen4moe MoE IQ4_XS rows union-major path A/B variant bits (bit 1 = the bit-equal path's launch 3 instead of the union-major down + combine); diagnostics only |
| LAIATH_Q4M_MOE_Q5K_ROWS_FMA | debug-fault | laiath-kernels | on (off in a DFlash2 process) | no | dGPU qwen4moe MoE Q5_K rows kernel (layers 32-39), 2 <= m <= 8: union-major dequant-once path (verify contract: tolerance vs m = 1, row m-invariant, R2R); `0` restores the bit-equal-to-m = 1 path; unset in a DFlash2 process (`--dflash2-draft` at engine start, or a DFlash2 drafter load): `0`, so the batched ragged verify rows stay bit-equal to the solo verify rows (Rule 9, `qwen4moe::q4m_request_exact_verify`, process-wide, prints `Q4M-EXACT-VERIFY`; engine start refuses with a config error when a knob was read before it); an explicit value wins, but the three MoE `*_ROWS_FMA` knobs see an explicit value only in `diagnostics` builds (`laiath_diag_getenv`) while `LAIATH_Q4M_HC_MROW_DPAS` follows `std::env` in every build; setting any of the four to `1` in a DFlash2 process defeats Rule 9 (unsupported); cost: solo DFlash2 at `--max-concurrent 1` and the batched AR body also lose the upstream relaxed speedup (t602: n=4 solo verify 79.2 vs 70.4 ms) |
| LAIATH_Q4M_MOE_Q5K_ROWS_FMVAR | debug-fault | laiath-kernels | 0 | no | dGPU qwen4moe MoE Q5_K rows union-major path A/B variant bits (bit 0 = the bit-equal path's launch 1, bit 1 = union-major Q6_K down + combine, bit 4 = launch 2 in the FMA form instead of DPAS); diagnostics only |
| LAIATH_Q4M_MOE_ROWS_A | tuning | laiath-kernels | unset | no | q4m-dec A/H: `3593` = Q4_K MoE verify m-row variant (m <= 5 rows, bit-identical per row); unset = default kernels |
| LAIATH_Q4M_MOE_ROWS_L3SPLIT | debug-fault | laiath-kernels | on | no | qwen4moe MoE rows launch 3 at m <= 5 runs one thread per (output element, row); `0` restores the per-element row loop (r3 form, bit-equal; the 6..20-row group form always splits) |
| LAIATH_Q4M_MOE_ROWS_FMA | debug-fault | laiath-kernels | on (off in a DFlash2 process) | no | dGPU qwen4moe MoE rows kernel, 2 <= m <= 8: union-major dequant-once path (L1 x-reuse head, DPAS gate/up, FMA down, combine; verify contract: tolerance vs m = 1, row m-invariant, R2R); `0` restores the bit-equal-to-m = 1 path; unset in a DFlash2 process (`--dflash2-draft` at engine start, or a DFlash2 drafter load): `0`, so the batched ragged verify rows stay bit-equal to the solo verify rows (Rule 9, `qwen4moe::q4m_request_exact_verify`, process-wide, prints `Q4M-EXACT-VERIFY`; engine start refuses with a config error when a knob was read before it); an explicit value wins, but the three MoE `*_ROWS_FMA` knobs see an explicit value only in `diagnostics` builds (`laiath_diag_getenv`) while `LAIATH_Q4M_HC_MROW_DPAS` follows `std::env` in every build; setting any of the four to `1` in a DFlash2 process defeats Rule 9 (unsupported); cost: solo DFlash2 at `--max-concurrent 1` and the batched AR body also lose the upstream relaxed speedup (t602: n=4 solo verify 79.2 vs 70.4 ms) |
| LAIATH_Q4M_MOE_XDUMP | debug-dump | laiath-engine-base | unset | w | q4m-dec A: file to append the input rows of the first Q4_K m-row MoE verify calls (bench replay; blocking D2H per call, never a timing run) |
| LAIATH_Q4M_MTP_B2_ATTN | tuning | laiath-engine-base | on | no | draft-call FA layer in m-row launches (part of MTP_BATCHED2; ANDed with it) (`0` disables) |
| LAIATH_Q4M_MTP_B2_DEV | tuning | laiath-engine-base | on | no | draft-call `h` rows stay on the device instead of a d2h + h2d round trip (part of MTP_BATCHED2) (`0` disables) |
| LAIATH_Q4M_MTP_B2_HC | tuning | laiath-engine-base | on | no | draft-call hc mixes as per-row AR decode mixes (part of MTP_BATCHED2) (`0` disables) |
| LAIATH_Q4M_MTP_B2_PLE | tuning | laiath-engine-base | on | no | PLE table rows of the next verify's tokens faulted in on a helper thread (part of MTP_BATCHED2) (`0` disables) |
| LAIATH_Q4M_MTP_B2_UPLOAD | tuning | laiath-engine-base | on | no | draft-call positions + embedding rows uploaded from a pinned staging buffer without a queue drain (part of MTP_BATCHED2) (`0` disables) |
| LAIATH_Q4M_MTP_BATCHED | tuning | laiath-engine-base | on | no | MTP block runs its row work without blocking copies and with fewer launches, bit-identical to the per-row route (`0` disables) |
| LAIATH_Q4M_MTP_BATCHED2 | tuning | laiath-engine-base | on | no | master knob of the round-4 MTP draft route (attn, hc, upload, dev, ple parts) (`0` disables) |
| LAIATH_Q4M_MTP_HC_Q8 | debug-fault | laiath-engine-base | on | no | Q5_K hc weights of the embedded qwen4moe MTP block are requantized to Q8_0 SOA at load instead of widened to BF16 (draft values change slightly; verify stays exact; `0` keeps them off the Q8_0 SOA load path) |
| LAIATH_Q4M_MTP_K | tuning | laiath-engine-base | 1 | no | Qwen4 MoE MTP draft depth per round, `1` to `4` (any other value is an error) |
| LAIATH_Q4M_MTP_MOE3 | tuning | laiath-engine-base | on | no | MTP block MoE as three launches of `laiath_qwen4moe_mtp_moe_q5k` (m <= 3) instead of 13, bit-identical (`0` disables) |
| LAIATH_Q4M_MTP_REPLAY | tuning | laiath-engine-base | unset | no | `1` rolls a rejected MTP round back by snapshot + replay of the accepted tokens (pre-round-2 route) instead of the per-row verify snapshots |
| LAIATH_Q4M_MTP_TAIL | tuning | laiath-engine-base | on | no | MTP draft FA gate + output projection fused into one launch, bit-identical to the shared path (`0` disables) |
| LAIATH_Q4M_OFFLOAD_HEADROOM_MB | debug-fault | laiath-engine-base | 1024 | no | Qwen4MoE expert SSD offload: GPU memory (MB) kept free when the pool slot count is computed from the remaining budget; lower it to fit a longer `--max-ctx` (fewer than 120 slots refuses to load) |
| LAIATH_Q4M_PAIR_GEMM | tuning | laiath-engine-base | on | no | Qwen4-MoE pair GEMM in the MoE prefill; 0 = previous |
| LAIATH_Q4M_PF_M | tuning | laiath-engine-base | 4096 | no | Qwen4-MoE prefill chunk rows (values below 64 ignored) |
| LAIATH_Q4M_PF_PIN | tuning | laiath-engine-base | on | no | Qwen4-MoE prefill buffer pinning; 0 = off |
| LAIATH_Q4M_PF_SMALL | tuning | laiath-engine-base | on | no | Qwen4-MoE small-prefill path in the session cache; 0 = off |
| LAIATH_Q4M_PLE_CONV_TB | tuning | laiath-engine-base | on | no | Qwen4-MoE per-layer-embedding conv tiled kernel; 0 = previous |
| LAIATH_Q4M_PLE_GGUF | test-only | laiath-engine-base | unset | r | Qwen4-35B-A3B GGUF shard holding the PLE table for the SSD-vs-mmap rows test |
| LAIATH_Q4M_PREFILL_DIRECT_IO | tuning | laiath-engine-base | 1 (Linux x86_64) | no | Qwen4MoE offload prefill whole-layer store reads with O_DIRECT (bypass the page cache so decode-hot expert blocks stay cached); 0 = buffered |
| LAIATH_Q4M_PREFILL_ONDEMAND_M | tuning | laiath-engine-base | 256 | no | Qwen4MoE offload prefill chunks of at most this many rows load only the routed experts (the decode offload arm) instead of staging the whole layer; same operation over all experts; 0 = always stage |
| LAIATH_Q4M_SEG_GOLDEN | test-only | laiath-model | unset | r | segment golden JSON for the Qwen4-35B-A3B segments test |
| LAIATH_Q4M_SHEXP_GLUE | tuning | laiath-engine-base | on | no | Qwen4-MoE shared-expert glue path for m > 64; 0 = previous chain |
| LAIATH_Q4M_SHEXP_GLUE_DBG | debug-trace | laiath-engine-base | unset | no | 1 = sync and print per-stage timing in the shared-expert glue |
| LAIATH_Q4M_STEP_TIMING | debug-trace | laiath-engine-base | unset | no | Qwen4MoE offload arm per-call timing split ([q4m_step]) and GDN snapshot pool peak ([gdn_pool]) |
| LAIATH_Q4M_VDEV_FIXTURE | test-only | laiath-engine-base | unset | r | prompt fixture JSON (relative to the crate dir) for the qwen4moe verify-deviation real-model test |
| LAIATH_Q4M_VDEV_TALLY | test-only | laiath-engine-base | unset | no | `1` runs the kernel-tally mode of the qwen4moe verify-deviation test |
| LAIATH_Q4M_VERIFY_ATTN_MROW | tuning | laiath-engine-base | on | no | per-row snapshot MTP verify runs the FA-layer indexer group + sparse FA of its rows in one m-row call (`0` disables) |
| LAIATH_Q4M_VERIFY_FAULT | debug-fault | laiath-engine-base | unset | no | comma list of verify op names whose m-row call is forced to rc -99 (test-only positive control of the iGPU strict refuse) |
| LAIATH_Q4M_VERIFY_FA_AR | tuning | laiath-engine-base | off | no | `1` makes the per-row snapshot verify run every FA-layer row as the AR decode step in position order |
| LAIATH_Q4M_VERIFY_FA_DO | tuning | laiath-engine-base | on | no | snapshot verify runs the FA layers through the m-row verify launches, row t bit-equal to the AR decode FA step (`0` disables) |
| LAIATH_Q4M_VERIFY_FA_DUAL | debug-fault | laiath-engine-base | on | no | qwen4moe verify FA bf16 input rounding pair and o_proj + propagate each in one launch, byte-identical (`0` disables the dual-schedule path) |
| LAIATH_Q4M_VERIFY_FA_TAIL | tuning | laiath-engine-base | on | no | m-row verify shared gate + output projection (Q8_0 attn_output bf16-in arm) as one fused sigmoid-mul launch, bit-identical (`0` disables) |
| LAIATH_Q4M_VERIFY_GDN_COMMIT | tuning | laiath-engine-base | on | no | no-replay rollback swaps GDN state buffer handles and copies conv / PLE states in one launch instead of per-layer copies (`0` disables) |
| LAIATH_Q4M_VERIFY_GDN_CORE1 | tuning | laiath-engine-base | on | no | m-row GDN core as one recurrence launch walking the m rows + m-row ssm_out instead of m + 1 launches (`0` disables) |
| LAIATH_Q4M_VERIFY_GDN_MROW | tuning | laiath-engine-base | on | no | GDN verify rows run through the m-row kernels instead of m AR decode steps, bit-identical (`0` disables) |
| LAIATH_Q4M_VERIFY_HC_MROW | tuning | laiath-engine-base | on | no | hc mix of all m rows (Q8_0) in one m-row launch instead of m AR decode mixes (`0` disables) |
| LAIATH_Q4M_VERIFY_HEAD_DPAS | debug-fault | laiath-engine-base | off | no | qwen4moe verify LM head + argmax (m <= 8) on the dGPU XMX kernel (`1` enables; verify-row contract, tolerance vs AR) |
| LAIATH_Q4M_VERIFY_HEAD_ROWS | tuning | laiath-engine-base | on | no | verify LM head as one m-row pass instead of m per-row matvec + argmax pairs (`0` disables) |
| LAIATH_Q4M_VERIFY_IDX2 | tuning | laiath-engine-base | on | no | m-row verify indexer calls the `idx_attn_mrow2` schedule (more work-groups, split-K combine own launch), same output bits (`0` disables) |
| LAIATH_Q4M_VERIFY_IDXV | tuning | laiath-engine-base | off | no | `1`: m-row verify indexer + sparse FA as ONE `idx_attn_vrow` call for m <= 8 (positional XMX FA shared by all rows); tolerance vs AR m=1 (not bit-equal), row m-invariant + R2R bitwise; rejected in batched mode |
| LAIATH_Q4M_VERIFY_MOE_MROW | tuning | laiath-engine-base | on | no | MoE layers of an MTP verify (Q4_K, IQ4_XS, Q5_K gate/up) in one m-row call instead of m AR calls (`0` disables) |
| LAIATH_Q4M_VERIFY_PERROW_GDN | tuning | laiath-engine-base | on | no | per-row snapshot verify runs every GDN row through the AR fused decode kernels (`0` disables) |
| LAIATH_Q4M_VERIFY_PERROW_HC | tuning | laiath-engine-base | on | no | per-row snapshot verify runs every hc mix as m AR decode mixes (`0` disables) |
| LAIATH_Q4M_VERIFY_PERROW_MOE | tuning | laiath-engine-base | on | no | per-row snapshot verify runs every row through the AR fused decode MoE (`0` disables) |
| LAIATH_Q4M_VERIFY_PIN | tuning | laiath-engine-base | on | no | snapshot verify uploads token embedding rows, PLE rows and positions via a pinned staging buffer with in-queue copies (`0` disables) |
| LAIATH_Q4M_VERIFY_PLE_MROW | debug-fault | laiath-engine-base | on | no | per-row snapshot verify runs the PLE key / value projections as one m-row call and the mixes plus conv-state slot copies as one `laiath_ple_mix_rows_snap_f32` (`0` runs the verify PLE mix per row) |
| LAIATH_Q4M_VERIFY_PLE_ROWS | tuning | laiath-engine-base | on | no | per-row snapshot verify runs PLE key/value projections per row as the AR m = 1 BF16 matvec instead of the m-row GEMM (`0` disables) |
| LAIATH_Q4M_VERIFY_PROJ_DPAS | debug-fault | laiath-engine-base | off | no | qwen4moe verify FA Q+gate / K-V / o_proj m-row projections (m <= 8) on the dGPU XMX kernels (`1` enables; verify-row contract, tolerance vs AR) |
| LAIATH_Q4M_VERIFY_PTL_KERNELS | debug-fault | laiath-engine-base | off | no | `1` makes the qwen4moe verify hc mix use the PTL m-row decode kernel (`laiath_qwen4moe_hc_mix_decode_q8_m`) instead of the `*_mrow` hc mix, for A/B measurement |
| LAIATH_Q4M_VERIFY_Q8_MROW | tuning | laiath-engine-base | on | no | m-row verify Q+gate / K / V Q8_0 projections in one `laiath_qwen4moe_q8_0_mrow` launch instead of 3 x m M=1 launches (also needs the SOA K-quant prefill arms on) (`0` disables) |
| LAIATH_Q4M_VERIFY_SMALLFUSE | tuning | laiath-engine-base | on | no | m-row verify FA glue (Q/gate split, norm+RoPE, K/V pool writes) and gate apply fused into single launches, bit-identical (`0` disables) |
| LAIATH_Q4M_VROW_L1T | tuning | laiath-kernels | on | no | `idx_attn_vrow` (`LAIATH_Q4M_VERIFY_IDXV=1`) runs the L1 tails (q_prep, raw / pooled index keys) as a separate launch, one work-group per (row, q head) and per row key; `0` keeps them in the last-arriving L1 work-group of each class (bit-equal outputs) |
| LAIATH_Q4V_TEST_DELTA_ZERO | debug-trace | laiath-engine-base | unset | no | diagnostics only: prints one startup line and forces the Qwen4Moe decode M-RoPE position delta to 0 (V07 delta-leg sensitivity check) |
| LAIATH_Q5K_SHUFFLE | tuning | laiath-engine-base,laiath-kernels | unset | no | Q5K shuffle |
| LAIATH_Q6K_M_SUB | tuning | laiath-kernels | 8 | no | Q6K matvec sub-block cap, clamped to [2,8] (native) |
| LAIATH_QD2 | tuning | laiath-kernels | 0 | no | 1 = opt in to the bit-equal QD2 Q2_0 MoE down kernel (whole-region loads, cross-slot expert dedup for verify rows) at ncols 640; default 0 keeps the KD-12 row-tiled kernel (QD2 measured slower than KD-12 with RT2 on) (native, read per call) |
| LAIATH_QD3 | tuning | laiath-kernels | 1 | no | 0 = restore the KD-12 Q2_0 MoE down kernel instead of the bit-equal QD3 kernel (cross-slot dedup, shared decode) for verify-row calls at ncols 640 (esimd_q2_0.cpp, native, read per call) |
| LAIATH_QD2_R | tuning | laiath-kernels | 8 | no | rows per thread of the QD2 Q2_0 MoE down kernel: 4 or 8; outputs are identical, launch shape only (native, read per call) |
| LAIATH_QUEUE_PROFILING | tuning | laiath-engine-base,laiath-kernels | unset | no | `1` keeps SYCL event profiling on the main and MoE queues of the serving engine (off by default, saves about 14 us per submit); kernel tests keep it on (or call laiath_test_set_queue_profiling(1)); needed by the test/bench device-ns readers; read when the queues are created |
| LAIATH_QWEN4EXP_IDX_SCRATCH_MB | tuning | laiath-engine-base | 64 | no | qwen4exp indexer sub-batch scratch budget in MiB |
| LAIATH_QWEN4EXP_LAYER_MAJOR | tuning | laiath-engine-base | 1 | no | 0 = chunk-major qwen4exp prefill instead of layer-major |
| LAIATH_QWEN4EXP_PF_UNION | tuning | laiath-engine-base | 1 | no | 0 = no phase union of the qwen4exp prefill scratch |
| LAIATH_QWEN4EXP_PLE_PREFETCH | tuning | laiath-engine-base | 1 | no | 0 = synchronous qwen4exp PLE gather instead of async prefetch |
| LAIATH_QWEN4EXP_PREFILL_BCS | tuning | laiath-engine-base | 0 | no | 1 opts in the BCS copy queue for qwen4exp prefill MoE |
| LAIATH_QWEN4EXP_PREFILL_M | tuning | laiath-engine-base | 2048 | no | qwen4exp prefill body chunk rows |
| LAIATH_QWEN4EXP_PREFILL_PRELOAD_MIN_M | tuning | laiath-engine-base | unset | no | minimum prefill rows for the qwen4exp expert preload (0 = always) |
| LAIATH_QWEN4EXP_SHEXP_GATE_ROW | tuning | laiath-engine-base | 1 | no | 0 = disable the qwen4exp shared-expert gate row path |
| LAIATH_QWEN4MOE_DECODE_LEAN | tuning | laiath-engine-base | 1 | no | `0` keeps the blocking positions/embedding H2D copies and the device argmax + D2H read at the qwen4moe token boundary (default: pinned async copies and argmax into host USM) |
| LAIATH_QWEN4MOE_FA_GLUE_FUSED | tuning | laiath-engine-base | 1 | no | `0` keeps the five FA decode glue launches (split, rope Q/K, K/V writes) instead of the fused one (idx key write stays in idx_attn_decode) |
| LAIATH_QWEN4MOE_GDN_INPROJ_FUSED | tuning | laiath-engine-base | 1 | no | `0` keeps the shared gdn_forward instead of the fused Q8_0 GDN input projections |
| LAIATH_QWEN4MOE_GDN_SHORT_CONV | tuning | laiath-engine-base | 1 | no | `0` turns the device-conv path for short M-row GDN verify (no snapshot) off and falls back to the generic path |
| LAIATH_QWEN4MOE_HC_Q8 | tuning | laiath-engine-base | 1 | no | `0` loads the qwen4moe hc weights widened to BF16 and uses the BF16 hc_mix / prefill path (default: Q8_0 SOA, decode reads Q8_0, prefill widens per group) |
| LAIATH_QWEN4MOE_PLE_PREFETCH | tuning | laiath-engine-base | on | no | `0` turns the Qwen4 MoE PLE prefetch off (synchronous PLE read) |
| LAIATH_QWEN4MOE_PLE_ROWHASH | debug-trace | laiath-engine-base | unset | no | `1` appends rows_fnv= (FNV hash of accepted PLE rows) to the [ple_prefetch] stats line |
| LAIATH_QWEN4MOE_PLE_SOURCE | config | laiath-engine-base | auto | no | Qwen4 MoE PLE table source: auto, ssd or mmap (auto = ssd on an integrated UMA GPU) |
| LAIATH_QWEN4MOE_PLE_SSD_CACHE_MB | tuning | laiath-engine-base | 128 | no | PLE SSD reader row cache size in MiB |
| LAIATH_QWEN4MOE_PLE_SSD_THREADS | tuning | laiath-engine-base | 8 | no | PLE SSD reader threads (1 = inline reads) |
| LAIATH_QWEN4_SMALLM_SHAPE_STATS | debug-trace | laiath-engine-base | unset | no | `1` counts Qwen4 Q8_0 GEMV calls at m 2..64 per shape/arm with gpu.sync-bracketed wall time and prints `[q8-shape-stats]` tables every 3 s while changed |
| LAIATH_RADIX_MIDFLIGHT_SHARE | tuning | laiath-api,laiath-engine | unset | no | mid-flight radix publish |
| LAIATH_RADIX_TAIL_DIAG | debug-trace | laiath-engine-base | unset | no | radix tail diag |
| LAIATH_RAW_COMPLETIONS | config | laiath-api | unset | no | raw (no chat template) /v1/completions |
| LAIATH_READBACK_COPY_ENGINE | tuning | laiath-kernels | unset | no | small d2h/d2d readback route: `1` forces the copy-engine memcpy, `0` forces the main-queue copy kernel (eu); unset = eu on a dGPU, memcpy on an iGPU (eu once the MoE prefetch worker starts) |
| LAIATH_REAL_GGUF | test-only | laiath-engine-base | unset | r | real GGUF path in a test |
| LAIATH_REQUIRE_GUARDS | test-only | laiath-engine-base | unset | no | test requirement flag |
| LAIATH_ROT_CB_TALLY | test-only | laiath-engine-base | unset | no | "1" turns on the batched rotated-forward launch tally (`rot_cb_tally`), set by the N x M verify equivalence test |
| LAIATH_ROT_VERIFY_SEQ | tuning | laiath-engine-base | unset | no | "1" forces the sequential rotated-verify route (M >= 2) instead of the batched one |
| LAIATH_ROUTE_CAPTURE_DUMP | debug-dump | laiath-engine-base | unset | w | file the MiniCPM5 router capture writes (read only in a `diagnostics` build) |
| LAIATH_RT2 | tuning | laiath-kernels | 1 | no | 0 = rollback to the SYCL router matvec (`laiath_matvec_f32_batched`) and per-row top-k instead of the bit-equal RT2 ESIMD router and m-row top-k (native, read per call) |
| LAIATH_RT2_RT | tuning | laiath-kernels | 1 | no | rows per thread of the RT2 router matvec: 1, 2 or 4; outputs are identical, launch shape only (native, read per call) |
| LAIATH_SAFE_USM_MB | tuning | laiath-engine,laiath-engine-base | unset | no | safe USM memory margin (whole MiB; a DFlash2 pre-flight refuses an unparsable value) |
| LAIATH_SDP_BF16IO | tuning | laiath-api,laiath-kernels | unset | no | bf16io HD256 SDP (server sets 1 if unset) |
| LAIATH_SDP_RELBIAS_DECODE_SPLIT | tuning | laiath-kernels | on | no | `0` keeps the flash kernel for q_len == 1 calls of the HD128 relbias+sink paged SDP instead of the split-KV decode path (native) |
| LAIATH_SHARD_GGUF | test-only | laiath-engine-base | unset | r | first qwen4exp GGUF shard for the expert shard source tests |
| LAIATH_SHEXP_RPT | tuning | laiath-kernels | 2 | no | shared-expert rows per thread in the batched MoE kernels (native) |
| LAIATH_SKIP_ATTN | debug-fault | laiath-engine-base | unset | no | skip attention in prefill |
| LAIATH_SKIP_LM_HEAD | debug-fault | laiath-engine-base | unset | no | skip LM head in prefill |
| LAIATH_SKIP_MOE | debug-fault | laiath-engine-base | unset | no | skip MoE in prefill |
| LAIATH_SKIP_MTP_HIDDEN | tuning | laiath-engine-base | unset | no | skip a bf16 round trip of MTP hidden |
| LAIATH_SKIP_ROUNDTRIP | tuning | laiath-api,laiath-engine-base | unset | no | drop bf16 activation round trips (server sets 1 if unset) |
| LAIATH_SMOE_DECODE_POOL_EXT_MB | tuning | laiath-engine-base | off | no | experimental, opt-in: decode-time SSD expert pool extension funded by the scratch freed at prefill-to-decode; unset or 0 = off, N (positive) = on with a cap of N MB; built for `lean_16gb_profile && qwen35moe && ssd_moe && !dgpu_tiers_active` (an explicit N skips only the lean-profile check); shrunk before the next prefill; same experts and function, resident slot count differs (SMOE substitution may differ from a control run, not bit-identical); M1 A/B: decode +1.35 tok/s within spread, peak equal |
| LAIATH_SMOE_ENABLE | config | laiath-api,laiath-engine-base | unset | no | SSD-MoE substitution |
| LAIATH_SMOE_PREFILL_ARENA | tuning | laiath-api,laiath-engine-base | unset | no | SSD-MoE prefill arena |
| LAIATH_SMOE_PREFILL_ZERO_COPY | tuning | laiath-engine-base | unset | no | zero-copy prefill arena |
| LAIATH_SPARE_SCRATCH_KEEP | tuning | laiath-engine-base | 1 (on) | no | `0` opts out of keeping the released prefill chunk scratch (~1 GB shared USM) between requests for the arches that request it (llama); the scratch is then freed after each request outside dGPU 3-tier |
| LAIATH_SPARSE_LM_HEAD | debug-fault | laiath-engine-base | unset | no | sparse (approximate) LM head |
| LAIATH_SPILL_FRESH_FINALIZE | tuning | laiath-api,laiath-cache | unset | no | spill fresh finalize leaf |
| LAIATH_SPILL_RATE_MBPS | tuning | laiath-engine-base | unset | no | spill rate limit |
| LAIATH_SSD_IO_THREADS | tuning | laiath-engine-base | unset | no | SSD IO threads |
| LAIATH_SSD_POOL_EVICT_BATCH | tuning | laiath-engine-base | unset | no | evict batch |
| LAIATH_SSD_POOL_EVICT_THREAD_BATCH | tuning | laiath-engine-base | unset | no | evict thread batch |
| LAIATH_SSD_POOL_EVICT_THREAD_ENABLE | tuning | laiath-engine-base | unset | no | evict thread |
| LAIATH_SSD_POOL_EVICT_TRACE | debug-trace | laiath-engine-base | unset | no | evict trace |
| LAIATH_SSD_POOL_FREE_RESERVE | tuning | laiath-engine-base | unset | no | free reserve |
| LAIATH_SSD_POOL_LFRU | tuning | laiath-engine-base | unset | no | LFRU policy |
| LAIATH_SSD_POOL_PARTIAL_FRAC | tuning | laiath-engine-base | unset | no | partial fraction |
| LAIATH_SSD_POOL_PREDICT_PREFETCH | tuning | laiath-engine-base | unset | no | predictive prefetch |
| LAIATH_SSD_POOL_PREDICT_PREFETCH_P | tuning | laiath-engine-base | unset | no | prefetch probability |
| LAIATH_SSD_POOL_PREFETCH_RESERVE_SLOTS | tuning | laiath-engine-base | unset | no | reserve slots |
| LAIATH_SSD_POOL_STATS | config | laiath-api,laiath-engine-base | unset | no | pool stats logging |
| LAIATH_STOP_SITES_STRICT | test-only | laiath-engine | unset | no | source-scan lint test strictness |
| LAIATH_STREAM_PINNED_PROBE | debug-fault | laiath-kernels | unset | no | throwaway pinned-stream copy-route probe (native) |
| LAIATH_STREAM_WEIGHTS | tuning | laiath-engine-base | unset | no | stream weights |
| LAIATH_SWIGLU_HAD_FUSED | tuning | laiath-engine-base | on unless "0" | no | fused SwiGLU + ffn_down-input Hadamard rotate on the Qwen35Dense prefill FFN; "0" runs the swiglu + hadamard_rotate_oop chain |
| LAIATH_SYNC_FREQ | tuning | laiath-engine-base | unset | no | GPU sync frequency |
| LAIATH_SYSMAN | config | laiath-engine | unset | no | sysman telemetry enable |
| LAIATH_TEST_DECISION_CONFIG_4B | test-only | laiath-api | unset | r | test input path |
| LAIATH_TEST_EOS_ZERO_MODEL_NAMES | test-only | laiath-engine-base | unset | r | comma list of general.name values expected at EOS min 0 |
| LAIATH_TEST_GGUF | test-only | laiath-engine,laiath-model | unset | r | test GGUF path |
| LAIATH_TEST_GGUF_DIR | test-only | laiath-model | unset | r | test GGUF dir |
| LAIATH_TEST_GGUF_MINICPM_V47 | test-only | laiath-model | unset | r | test GGUF path |
| LAIATH_TEST_GGUF_DECISION_08B | test-only | laiath-model | unset | r | test GGUF path |
| LAIATH_TEST_GGUF_DECISION_4B | test-only | laiath-api,laiath-model | unset | r | test GGUF path |
| LAIATH_TEST_GPU | test-only | laiath-engine-base | unset | no | enable GPU tests |
| LAIATH_TEST_PREFLIGHT_REAL | test-only | laiath-api | unset | r | path of the real-model preflight layout JSON |
| LAIATH_THINKING_BUDGET_HIGH | config | laiath-api | 2048 | no | token budget for thinking=high (default 2048) |
| LAIATH_THINKING_BUDGET_LOW | config | laiath-api | unset | no | token budget low (128) |
| LAIATH_THINKING_BUDGET_MEDIUM | config | laiath-api | unset | no | token budget medium (512) |
| LAIATH_TICK_PROFILE | debug-trace | laiath-engine | unset | no | scheduler tick profiling |
| LAIATH_TLS_CA_BUNDLE | config | laiath-api | unset | r | PEM file of extra CA certificates added to the built-in roots for outbound HTTPS fetches (same as `--tls-ca-bundle`); an unreadable or empty file is a startup error |
| LAIATH_TOKENIZE_REUSE | tuning | laiath-api,laiath-engine | unset | no | tokenize-reuse table |
| LAIATH_TOKENIZE_REUSE_BUDGET_MB | tuning | laiath-engine | unset | no | table budget |
| LAIATH_TOKENIZE_REUSE_TTL_S | tuning | laiath-engine | unset | no | table TTL |
| LAIATH_TQ_MIN_CONTEXT | tuning | laiath-api,laiath-engine,laiath-engine-base | unset | no | TurboQuant min context |
| LAIATH_TQ_PREFILL_BF16SDP | tuning | laiath-engine-base | unset | no | TQ bf16 SDP |
| LAIATH_TQ_SKIP_LAYERS | tuning | laiath-api,laiath-engine-base | unset | no | TQ layer skip list |
| LAIATH_TQ_TRACE | debug-trace | laiath-kernels | unset | no | TQ trace |
| LAIATH_TRACE_FA_TIER | debug-trace | laiath-engine-base | unset | no | FA tier trace |
| LAIATH_TRACE_FILE | debug-trace | laiath-engine-base,laiath-kernels | unset | w | kernel trace output file |
| LAIATH_TRACE_KERNELS | debug-trace | laiath-kernels | unset | no | kernel tracing on |
| LAIATH_TRACE_PAGED_KV | debug-trace | laiath-engine-base | unset | no | paged KV trace |
| LAIATH_TRACE_SPLICE_ROWS | debug-trace | laiath-engine-base | unset | no | log a per-position hash of the ViT rows spliced into prefill (event vit_splice_rows; V08 SPLICE-ROWS-EQUAL) |
| LAIATH_TRACE_SYNC | debug-trace | laiath-kernels | unset | no | sync trace |
| LAIATH_USM_DEVICE_ONLY | tuning | laiath-kernels | unset | no | device-only USM allocations |
| LAIATH_USM_DEVICE_ONLY_MATCH | tuning | laiath-kernels | unset | no | name match for device-only |
| LAIATH_USM_TRACE | debug-trace | laiath-kernels | unset | no | USM alloc trace; read in native code (gpu_runtime.cpp, through the native gate) and in Rust (diag_env) |
| LAIATH_VERBOSE | debug-trace | laiath-engine-base | unset | no | verbose eprintln across engine |
| LAIATH_VERIFY_EVENT_PROF | debug-trace | laiath-kernels | unset | no | t359: with LAIATH_TRACE_KERNELS=1 and LAIATH_QUEUE_PROFILING=1, device start/end of every traced kernel (no per-kernel sync), dumped once per round |
| LAIATH_VERIFY_EVENT_PROF_FILE | debug-trace | laiath-kernels | kernel-devtime.txt | no | output file of LAIATH_VERIFY_EVENT_PROF |
| LAIATH_VERIFY_MEGAFUSE | tuning | laiath-engine-base | unset | no | megafuse verify (inferred) |
| LAIATH_VIDEO_ORACLE_DIR | test-only | laiath-engine-base,laiath-model | unset | r | directory of the HF video oracle fixtures read by the video ViT and video preprocess oracle tests (unset = those tests skip) |
| LAIATH_VISION_FROM_CONFIG_CHILD | test-only | laiath-engine-base | unset | no | child-process marker in a test |
| LAIATH_VIT_CACHE_DTYPE | tuning | laiath-api,laiath-engine-base | unset | no | ViT cache dtype |
| LAIATH_VIT_CACHE_IMAGES | tuning | laiath-api,laiath-engine-base | unset | no | ViT cache image count |
| LAIATH_VIT_DUMP_DIR | debug-dump | laiath-engine-base | unset | w | directory that receives the ViT merged embeddings of each image as vit-<k>.npy (f32 [rows, out_hidden]) and its input pixel patches as pix-<k>.npy (f32 [t*h*w, row_len]); k = image index in the request |
