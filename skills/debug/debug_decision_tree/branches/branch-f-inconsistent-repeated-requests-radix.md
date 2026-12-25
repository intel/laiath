# Branch F — Same request repeated on a persistent (warm) server gives INCONSISTENT results → suspect radix/prefix-cache reuse, and re-test cold

> Codified from the pruned-v2 8k-prompt investigation during
> #1017: a kernel A/B initially looked
> "R2R-flaky" (same kernel, same server, sometimes coherent, sometimes garbage) purely because
> the comparison was done via repeat requests to one long-lived server process.

- **Symptom**: Sending the identical prompt twice (or more) to the SAME running server gives
  *different* outputs, and the difference correlates with `prefill_ms` / latency (the faster
  response is the one that differs) or with a "cached_tokens" / "radix_hit" field in the
  response metrics.
- **Decision**: Before concluding anything about kernel/model determinism, check whether the
  radix/prefix-cache (KV reuse across requests, `laiath_cache::radix`, `session_cache.rs`,
  telemetry fields `m2_radix_hit`/`m2_radix_matched_tokens` in `engine.rs`) is reusing state
  from an earlier request. It is ON by default (opt-out via a `disable_radix`-style flag).
- **Why**: a persistent server's 2nd+ identical request is NOT an independent trial — it can
  hit a KV/prefix cache populated by the 1st request (or by an even earlier, unrelated request),
  producing a *different* computation than a genuinely fresh run. Treating "request 2 differs
  from request 1" as evidence about kernel/model correctness conflates two different variables
  (which computation path ran) with one (is the math right).
- **How to test cleanly**: kill and restart the server **before every single request** (fully
  independent fresh processes) when you actually want to know whether a computation is
  deterministic. Only after confirming the *cold* path's own determinism (or lack of it) should
  you separately investigate the *warm*/cache-reuse path as its own question. In the case that
  motivated this branch, the cold path was 100% deterministically WRONG on every fresh run
  (proving a real, reproducible bug — later root-caused as [Branch E](branch-e-step-function-decoupled-gate.md)),
  while the warm path's apparent "sometimes correct" results were a confusing side effect of
  cache reuse, not evidence the underlying computation was ever actually right.
- **Related methodology gap this also closes**: when A/B-testing two code paths (e.g. old vs
  new kernel dispatch) by editing source and rebuilding, do not trust `cargo build` exit code
  or a binary file-hash change alone as proof the intended code path is what's running. Rust
  crates that wrap C++/SYCL kernels often build the kernel code into a **DLL/shared object**
  distinct from the linked import stub (`.lib`) — hashing the wrong artifact can look like "the
  build changed" when the actually-loaded code didn't, or vice versa. Insert a distinct, live
  runtime marker (e.g. one `stderr` print per branch under test) and **confirm it fires during
  the actual reproduction run** before trusting any A/B differential. This is what caught a
  false "kernel A/B looks R2R-flaky" conclusion in #1017 and led straight to Branch F/E instead.
