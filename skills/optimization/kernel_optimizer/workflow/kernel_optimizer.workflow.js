// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

export const meta = {
  name: 'kernel_optimizer',
  description: 'Fixed-workflow kernel optimization pipeline for LAIATH and pytorch (the PyTorch pipeline -- flashinfer-bench harness today, vllm/sglang/transformers to follow): validates an Input Contract (classifying which pipeline it targets), reproduces the kernel baseline, then grows a tree-structured design<->impl<->verify search (design_agent picks a base node + proposes one pattern per attempt, impl_agent builds it, verify_agent gates on a configurable speedup threshold with correctness checked first) either stopping at the first qualifying node or exhausting the full attempt budget and picking the best one, and integration_agent independently wires + commits the winning candidate into the target pipeline.',
  whenToUse: 'Optimize one kernel (or an ordered kernel combination) for a target inference pipeline, given an Input Contract JSON (see workflow/contracts/input_contract.schema.json). Pass args.input_contract, args.workflow_dir.',
  phases: [
    { title: 'Director', detail: 'director_agent validates the Input Contract, benchmarks declared HW, and classifies pipeline.type into pipeline_type (LAIATH | pytorch); refusal short-circuits the run' },
    { title: 'Benchmark', detail: 'benchmark_agent reproduces the baseline (or fallback slow path) via the target pipeline, branching its procedure on pipeline_type, and bootstraps the attempt tree\'s root node (node 0); runs BEFORE the Design Loop, not concurrently' },
    { title: 'Optimization Track', detail: 'design_agent -> impl_agent -> verify_agent repeat, each growing one node of a search tree, until (stop_at_threshold mode) a node clears optimization_strategy.target_speedup, or (exhaust_budget_pick_best mode) the float attempt budget is exhausted and the best qualifying node across the whole tree is picked; a deterministic env-drift check may halt the whole run early if a >20% regression turns out to be GPU clock/thermal noise rather than a real design regression' },
    { title: 'Integrate', detail: 'integration_agent independently wires and builds the winning candidate into the target pipeline (branching on pipeline_type) and only integrates on functional pass; a kernel-level speedup number is guaranteed, E2E pipeline-level performance is not' },
    { title: 'Report', detail: 'once all trace/memory files for this run are written (whether the run integrated or exhausted its budget), a report_agent runs workflow/tools/generate_report.py to render <RUN_DIR>/report.html -- the tree of memory nodes plus the full agent execution flow. Non-fatal: a report-generation failure is logged but never changes final_status.' },
  ],
};

// ===========================================================================
// This is the FIXED control flow. Every branch below is a deterministic JS
// condition on a schema-forced field (e.g. `verdict`, `verified`,
// `loop_back.requested`) -- no agent ever chooses what runs next; it only
// returns judgment about the input it was given. Mirrors GEAK's
// kernel_workflow.js pattern.
// ===========================================================================

// args normalization: some harness/model combinations deliver the whole
// args payload as a JSON-encoded STRING instead of a parsed object (hit
// live 2026-09-09 -- `args` arrived as a string and every field access
// threw). Parse it once here so both delivery shapes work; everything
// below reads A.* only.
const A = (typeof args === 'string' ? JSON.parse(args) : args) || {};
if (!A.input_contract || !A.input_contract.meta) {
  throw new Error("args.input_contract is required: a {meta, description} envelope whose `meta` conforms to workflow/contracts/input_contract.schema.json");
}
const WORKFLOW_DIR = String(A.workflow_dir || '').replace(/\/+$/, '');
if (!WORKFLOW_DIR) {
  throw new Error('args.workflow_dir is required: absolute path to the directory holding this script + roles/ + knowledge/ (a JS workflow cannot read its own path).');
}
const RUN_ID = String(A.run_id || 'run');
// Optional remote execution target: { ssh_host, container?, ko_root }. When
// set, every agent step that touches live disk/HW state must act on THIS
// host over SSH (via tools/ko_exec.sh) instead of the machine the driving
// Claude Code session runs on -- role files, skills, and knowledge docs are
// still read locally (WORKFLOW_DIR/KO_ROOT stay local paths below); only the
// run's own sandbox (RUN_DIR/TRACE_DIR/MEMORY_DIR/SCRATCH_DIR) and any
// baseline/build/probe execution move to the execution host.
const EXEC_TARGET = A.exec_target || null;
if (EXEC_TARGET && (!EXEC_TARGET.ssh_host || !EXEC_TARGET.ko_root)) {
  throw new Error('args.exec_target requires both ssh_host and ko_root (container is optional -- omit it to run directly on the host).');
}
// One unambiguous, absolute sandbox directory per workflow run -- no '..' in
// this string (a prior run split its trace files across two locations
// because different subagents resolved a WORKFLOW_DIR/../traces/RUN_ID
// string differently). Every path below is built directly off WORKFLOW_DIR
// (already absolute, passed in via args) with no '..' segment, and passed
// explicitly to every agent call rather than left for the agent to
// reconstruct itself. In exec_target mode, the sandbox lives on the
// execution host under its own ko_root instead of under the (local)
// WORKFLOW_DIR -- WORKFLOW_DIR/KO_ROOT remain local paths for reading role
// files/skills, but nothing is ever written under them in this mode.
const RUN_DIR = String(A.run_dir || (EXEC_TARGET ? `${EXEC_TARGET.ko_root}/workflow/.runs/${RUN_ID}` : `${WORKFLOW_DIR}/.runs/${RUN_ID}`)).replace(/\/+$/, '');
const TRACE_DIR = `${RUN_DIR}/trace`;
const MEMORY_DIR = `${RUN_DIR}/memory`;
const SCRATCH_DIR = `${RUN_DIR}/scratch`;
// Temp root of the run (SDL: nothing is ever written to the system temp dir or a self-made
// folder outside RUN_DIR). Every agent sets TMPDIR / TEMP / TMP to it, so compilers, profilers
// and Python tempfile land here too.
const TMP_DIR = `${RUN_DIR}/tmp`;
// WORKFLOW_DIR is the "workflow" subdir itself (roles/, tools/,
// contracts/ live directly under it). Every role file's "tools/..." and
// "skills/..." references (top-level tools/probes, skills/HW,
// skills/roofline, skills/kernel/...) mean the REPO ROOT one level up, not
// WORKFLOW_DIR -- confirmed the hard way: a run without this explicitly
// spelled out had director_agent resolve "tools/lock_freq.sh" as
// WORKFLOW_DIR/tools/lock_freq.sh (which doesn't exist -- that's
// workflow/tools/, holding only roofline_calc.py/generate_report.py) instead
// of the real KO_ROOT/tools/lock_freq.sh, and refuse the whole run over a
// path-resolution ambiguity, not an actual missing tool.
const KO_ROOT = WORKFLOW_DIR.replace(/[\\/]workflow$/, '');
// <embargo> in role and skill files is the repository-root embargo/ mirror
// of this kernel_optimizer tree (README § Embargo). It sits at a different
// relative place in the two repositories that carry kernel_optimizer, so it
// is computed here once instead of being guessed by each agent:
//   standalone repo:  KO_ROOT is the repo root      -> KO_ROOT/embargo
//   LAIATH:           KO_ROOT = <repo>/skills/optimization/kernel_optimizer
//                                                    -> <repo>/embargo/skills/optimization/kernel_optimizer
// This script has no filesystem access, so it cannot check that the directory
// exists; an open-source tree has none, and agents fall back as the text says.
const LAIATH_KO_SUFFIX = /[\\/]skills[\\/]optimization[\\/]kernel_optimizer$/;
const embargoDirFor = (koRoot) => (LAIATH_KO_SUFFIX.test(koRoot)
  ? `${koRoot.replace(LAIATH_KO_SUFFIX, '')}/embargo/skills/optimization/kernel_optimizer`
  : `${koRoot}/embargo`);
const EMBARGO_DIR = embargoDirFor(KO_ROOT);
// Unlike report.html (generateReport(), below), the raw per-agent JSONL
// transcripts CANNOT be collected automatically by this script, by ANY
// caller -- not just this session. The harness only reveals their location
// (<claude-projects-dir>/<session-id>/subagents/workflows/<harness_run_id>)
// as the synchronous RETURN VALUE of the very `Workflow()` call that starts
// this run; that harness_run_id doesn't exist yet when args are built, and
// is never threaded into the script's own execution afterward -- there is no
// argument or global here that exposes it. So every caller of this workflow
// (this session, another agent, a future pipeline orchestrating this one)
// MUST separately run workflow/copy_agent_transcripts.sh themselves, right
// after THEIR OWN `Workflow()` call returns, using the "Transcript dir"
// path that call's own result already printed. This constant is surfaced in
// every final return below specifically so that reminder travels with the
// result to any caller, not just whoever remembers on their own.
const REQUIRED_POST_RUN_STEP = `Run workflow/copy_agent_transcripts.sh <transcript_dir_from_this_Workflow_call's_own_launch_result> ${RUN_ID} now -- the harness will not do this for you, and this run's own return value has no way to know that path itself (see the comment above REQUIRED_POST_RUN_STEP's definition).`;
// Lite mode (workflow/user_discipline.md "Rule 11"): an opt-in switch,
// meta.lite_mode === true, for simple kernels. It is read here and then
// STRIPPED from the contract every other line of this script sees: agents
// never read the raw flag (they get the driver-resolved RUN_MODE below, which
// can differ from what the contract asked for), and the contract fingerprint
// below is computed without it -- so the same contract resumes cleanly whether
// or not the caller still carries the flag. A contract without lite_mode is
// passed through untouched (same object, same fingerprint as before this
// feature existed).
const LITE_REQUESTED = A.input_contract.meta.lite_mode === true;
const INPUT_CONTRACT = ('lite_mode' in A.input_contract.meta)
  ? (() => {
    const c = JSON.parse(JSON.stringify(A.input_contract));
    delete c.meta.lite_mode;
    return c;
  })()
  : A.input_contract;
const BUDGET_EXPLICIT = !!(INPUT_CONTRACT.meta.budget && INPUT_CONTRACT.meta.budget.attempts);
const FULL_MAX_ATTEMPTS = 10;
const LITE_MAX_ATTEMPTS = 2;
// impl_agent's TOTAL internal change-compile-run budget per node (func debug +
// perf tuning together, impl_agent.md rule 5b). The single source of this
// number at runtime: it is interpolated into the impl prompt AND passed as the
// impl_internal_budget input, and impl_agent.md defers to that input. The
// IMPL_SCHEMA maximums stay at the FULL value (the upper bound of every mode),
// so a lite node can never fail schema validation by reporting its count.
const FULL_IMPL_INTERNAL_BUDGET = 40;
const LITE_IMPL_INTERNAL_BUDGET = 10;
// MAX_ATTEMPTS / IMPL_INTERNAL_BUDGET / RUN_MODE are resolved after the
// resume-state scan (lite mode applies to a run's FIRST pass only; any resume
// runs in full mode) -- see "Lite-mode resolution" below.
const MAX_NO_IMPROVE = (INPUT_CONTRACT.meta && INPUT_CONTRACT.meta.max_no_improve) || 6;
const STRATEGY = {
  mode: (INPUT_CONTRACT.meta.optimization_strategy && INPUT_CONTRACT.meta.optimization_strategy.mode) || 'stop_at_threshold',
  target_speedup: (INPUT_CONTRACT.meta.optimization_strategy && INPUT_CONTRACT.meta.optimization_strategy.target_speedup) || 1.1,
  partial_credit_speedup: (INPUT_CONTRACT.meta.optimization_strategy && INPUT_CONTRACT.meta.optimization_strategy.partial_credit_speedup) || 1.03,
};
const HINTS = INPUT_CONTRACT.meta.hints || [];
// Start kernel (input_contract.schema.json baseline.start_kernel,
// user_discipline.md Rule 13 item 9): a module run that CONTINUES from an
// already-optimized kernel (an existing mega kernel, an earlier KO delivery).
// The start kernel is the comparison object: benchmark_agent measures it in
// the golden ULT and its latency becomes REPRODUCED_BASELINE.perf.latency_ms,
// so target_speedup / partial_credit / the exhaust_budget ranking all refer
// to it; the stage chain stays the correctness oracle and a second yardstick
// (speedup_over_chain). A start kernel that cannot run on the contract as is
// (needs_port) is ported by a driver-forced first node whose verified
// latency becomes the reference. Absent => null, and every prompt, schema
// check and return value below is exactly what it was before this feature.
const START_KERNEL = (INPUT_CONTRACT.meta.baseline && INPUT_CONTRACT.meta.baseline.start_kernel) || null;
// mode: 'measured' | 'port_pending' | 'ported'; latency_ms = the reference;
// chain_ms = the stage chain's latency (secondary yardstick) when usable.
const START_STATE = START_KERNEL ? { mode: null, latency_ms: null, chain_ms: null, port_node_id: null, port_fails: 0 } : null;
// A port that fails correctness this many times ends the run
// (final_status 'start_kernel_port_failed'): without the port there is no
// reference to gate against.
const START_PORT_MAX_TRIES = 2;
const VALID_TIMING_KINDS = ['golden_ult', 'graph_replay', 'device_kernel_sum'];
// Support shape cases (input_contract.schema.json support_cases, user_discipline.md
// Rule 14): the top-level shape is the focus; every support case must pass
// correctness and beat the baseline at its own shape. Empty = focus only.
const SUPPORT_CASES = (Array.isArray(INPUT_CONTRACT.meta.support_cases) ? INPUT_CONTRACT.meta.support_cases : [])
  .filter((c) => c && typeof c.name === 'string');
const SUPPORT_CASE_NAMES = SUPPORT_CASES.map((c) => c.name);
// A support case may be at most this much slower than its baseline (when one
// was measured); slower than the baseline but within it is a warning only.
const SUPPORT_MAX_SLOWDOWN = 1.5;
// In-tree A/B after a new best node (docs/design-loop-tree-search.md "In-tree
// A/B"): integration_agent re-times the node with the pipeline's own isolated
// cold bench. optimization_strategy.in_tree_ab 'off' disables it; at most
// in_tree_ab_max_runs (default 4) per pass; only for a node at least
// partial_credit_speedup over the baseline. Reproduced = the bench shows at
// least AB_REPRO_FRACTION of the golden-ULT gain. Default 'warn': a
// not-reproduced result is recorded (node, log, report) but the node stays
// accepted -- the pipeline's data (expert routing, cache state) may differ from
// the contract's, and KO's result is the gain on the contract's data. 'gate'
// opts in to un-accepting a not-reproduced node.
const OPT_STRATEGY = INPUT_CONTRACT.meta.optimization_strategy || {};
const IN_TREE_AB = OPT_STRATEGY.in_tree_ab !== 'off';
const IN_TREE_AB_GATE = OPT_STRATEGY.in_tree_ab === 'gate';
const IN_TREE_AB_MAX = (Number.isInteger(OPT_STRATEGY.in_tree_ab_max_runs) && OPT_STRATEGY.in_tree_ab_max_runs >= 0) ? OPT_STRATEGY.in_tree_ab_max_runs : 4;
const AB_REPRO_FRACTION = 0.5;
// Noise gate (clock not locked): accept only when the interleaved A/B gain is
// more than NOISE_GATE_MULT x the measured spread (verify_agent.md "Noise gate").
const NOISE_GATE_MULT = 2;
// What the calling pipeline must add to its own optimisation report whenever
// the run was not fully profiled (user_discipline.md Rule 15).
const PROFILING_REPORT_SECTION = 'Profiling 工具缺失 / profiling tools missing';
// Measurement-trust record of the run (profiler level + warnings, golden-ULT
// cache state, in-tree A/B, noise-bound nodes, boundary cases). Defined before
// any exit path so every return and report.html can carry it.
const RUN_CHECKS = {
  profiler_level: null,
  profiler_warnings: [],
  cache_state: null,
  cache_warnings: [],
  in_tree_ab: [],
  noise_bound_nodes: [],
  boundary_case_warnings: [],
  design_profile_violations: [],
  required_profile_missing: [],
  clock_locked: null,
  // Caller control (user_discipline.md Rule 16): every budget change / stop
  // request read from <RUN_DIR>/control.json and applied between rounds.
  caller_control: [],
};

// Bump args.resume_epoch by 1 (any string/number the caller controls) on every
// fresh `Workflow({resumeFromRunId, args})` relaunch. envDriftCheck()'s HW/
// timing rechecks below measure real-time physical state (GPU clock, thermal
// throttling) -- caching them by (prompt, opts) is structurally wrong, since
// an identical (nodeId, baseNodeId, drift_pct) reached again on a later
// resume would otherwise replay a stale verdict (e.g. a real-but-transient
// throttling dip from hours ago) instead of measuring the CURRENT
// environment. Interpolating RESUME_EPOCH into those specific prompts makes
// every fresh resume's recheck a guaranteed cache miss without needing a
// hand-written "operator note" cache-bust each time. See
// workflow/user_discipline.md's "Rule 3".
const RESUME_EPOCH = String(A.resume_epoch || '');
// Appended to EVERY driver-side agent call that reads live disk state or
// measures real-time physical state. A resume replays cached results for any
// agent() call whose (prompt, opts) pair matches an earlier pass -- which is
// structurally wrong for (a) envDriftCheck's HW/timing rechecks and (b) the
// startup disk scans below (the node-id scan replaying a stale max id is what
// would re-enable node-id collisions on resume). Interpolating RESUME_EPOCH
// makes every fresh resume's live-state call a guaranteed cache miss. See
// workflow/user_discipline.md "Rule 3".
const EPOCH_TAG = RESUME_EPOCH
  ? ` [resume_epoch=${RESUME_EPOCH}: this is a fresh live check against current real disk state/hardware/timing for this resume -- ignore and do not reuse any cached verdict, trace content, or "operator note" from an earlier resume_epoch.]`
  : '';

// Appended to EVERY driver-side agent call that reads/writes live disk state
// or executes anything (build/run/lock-freq/report) -- same hoisting pattern
// as EPOCH_TAG, and same reason: when EXEC_TARGET is unset this is the empty
// string, so every rendered prompt stays byte-identical to pre-exec_target
// output (required for existing local-mode resume-cache validity). When set,
// it tells every agent where "this machine"/"this box" actually is and how to
// reach it, since role/skill/knowledge files themselves only know about a
// single, local, same-machine execution target.
const EXEC_NOTE = EXEC_TARGET ? (() => {
  // Quoted consistently below (KO_ROOT/ssh_host can contain spaces on a
  // Windows checkout path; container is quoted even empty so it's always a
  // single, unambiguous positional arg to ko_exec.sh) -- these examples are
  // copy-paste text every agent's prompt shows verbatim, so an unquoted
  // template here would teach every agent the same unsafe habit.
  const hostArg = EXEC_TARGET.ssh_host;
  const containerArg = EXEC_TARGET.container || '';
  const exampleRun = `"${KO_ROOT}/tools/ko_exec.sh" run "${hostArg}" "${containerArg}"`;
  const examplePut = `"${KO_ROOT}/tools/ko_exec.sh" put "${hostArg}" "${containerArg}" <local_path> <remote_dir>`;
  const exampleGet = `"${KO_ROOT}/tools/ko_exec.sh" get "${hostArg}" "${containerArg}" <remote_path> <local_dir>`;
  return "\n\nREMOTE EXECUTION TARGET: this run's execution host is Linux, reached over SSH -- "
    + 'anywhere a role file, skill, or knowledge doc says "this machine"/"this box"/"the local machine" '
    + 'about GPU detection, frequency lock, build, benchmark, or verify, it means THIS execution host, '
    + 'NOT the machine your own Claude Code session is running on. Prefer the Linux variant wherever a '
    + 'role file offers both Windows and Linux steps; Windows-only steps (tool-process cleanup, DLL '
    + `notes, GTPin) do not apply here.\nRun a shell script on the execution host with:\n  ${exampleRun} <<'EOF'\n  <your script>\nEOF\n`
    + `Upload a local file/directory to the execution host:\n  ${examplePut}\n`
    + `Download a remote path back to a local directory:\n  ${exampleGet}\n`
    + `RUN_DIR/TRACE_DIR/MEMORY_DIR/SCRATCH_DIR/TMP_DIR and any ULT-cache/io-buffer/laiath-root paths given to you `
    + `below exist ONLY on the execution host (root: ${EXEC_TARGET.ko_root}) -- they are not readable/writable `
    + `from your own machine directly. Author any file content in a local staging folder, then upload it via `
    + `ko_exec.sh put; to inspect or read back run output, download it via ko_exec.sh get. Role/skill/knowledge `
    + `docs themselves are still read locally, unchanged.\n`
    + `Every remote script you run must source oneAPI itself before using icpx/SYCL -- put this at the top of `
    + `the script: source /opt/intel/oneapi/setvars.sh --force < /dev/null (the explicit "< /dev/null" avoids a `
    + `stdin hang under non-interactive execution).`;
})() : '';

// Optional shared-GPU lock: args.gpu_lock = absolute lock-file path (on the
// execution host in exec_target mode). When several jobs share one GPU (two
// kernel agents, a KO run next to a serving benchmark, a profiler
// collection), every GPU command must run through tools/gpu_lock.sh so that
// no timing is taken while another job uses the GPU. Unset -> empty string,
// so every rendered prompt stays byte-identical (resume-cache validity), the
// same pattern as EXEC_NOTE.
const GPU_LOCK = A.gpu_lock ? String(A.gpu_lock) : '';
const GPU_LOCK_NOTE = GPU_LOCK ? (() => {
  const lockTool = EXEC_TARGET ? `${EXEC_TARGET.ko_root}/tools/gpu_lock.sh` : `${KO_ROOT}/tools/gpu_lock.sh`;
  return "\n\nSHARED GPU LOCK: other jobs share this run's GPU. Run EVERY command that touches the GPU "
    + '(ULT/benchmark/verify runs, probes, frequency checks, profiler collections, E2E/serving runs) through '
    + `the lock wrapper, with the timeout INSIDE the lock:\n  "${lockTool}" "${GPU_LOCK}" <role>-<node_id> timeout -s KILL <seconds> <cmd> [args...]\n`
    + 'Builds, codegen, ocloc asm dumps and file I/O do not touch the GPU: do NOT take the lock for them. Keep one '
    + 'locked section short (one test or one A/B block). Never hold the lock from a background watcher or a loop '
    + `waiting on another process. Lock waits are logged in "${GPU_LOCK}.log"; a timing taken outside the lock `
    + 'is invalid and must be re-measured.';
})() : '';

// ---------------------------------------------------------------------------
// Schemas (mirror workflow/contracts/*.schema.json 1:1; a JS workflow can't
// read files, so these are inlined here -- the .schema.json files remain the
// documented source of truth referenced in each comment). Every schema also
// requires a top-level `description` string alongside the meta fields, so a
// single schema-forced agent() call yields both the envelope's `meta` and
// its `description` in one round trip; the driver splits them back apart in
// `runStep`'s post-processing step.
// ---------------------------------------------------------------------------

const withDescription = (schema) => ({
  ...schema,
  required: [...(schema.required || []), 'description'],
  properties: { ...(schema.properties || {}), description: { type: 'string' } },
});

// The harness refuses an agent() output schema over 4096 chars (HG-014). Drop
// string `description` annotations (a property NAMED `description` has an object
// value, so it is kept); `required`, `enum`, `type`, `items`, `properties` stay.
const slimNode = (n) => {
  if (Array.isArray(n)) return n.map(slimNode);
  if (n && typeof n === 'object') {
    const o = {};
    for (const [k, v] of Object.entries(n)) {
      if (k === 'description' && typeof v === 'string') continue;
      o[k] = slimNode(v);
    }
    return o;
  }
  return n;
};
const slimSchema = (n, name = 'schema') => {
  const slim = slimNode(n);
  const len = JSON.stringify(slim).length;
  if (len > 4096) throw new Error(`slimSchema: ${name} is ${len} chars after slimming (limit 4096, HG-014)`);
  return slim;
};

// HG-033: stripped schemas can still exceed the 4096-char auto-mode gate; compact nested structure progressively (driver validates full shape itself).
const compactSchema = (schema, limit = 4000) => {
  const stripped = slimNode(schema);
  if (JSON.stringify(stripped).length <= limit) return stripped;
  const isComplex = (n) => n && typeof n === 'object' && (n.type === 'object' || n.type === 'array');
  const shrink = (n, d) => {
    if (!isComplex(n)) return n;
    if (d <= 0) return { type: n.type };
    if (n.type === 'array') {
      return n.items && isComplex(n.items) ? { type: 'array', items: shrink(n.items, d - 1) } : { type: 'array' };
    }
    const out = { type: 'object' };
    if (n.required) out.required = n.required;
    if (n.properties) {
      out.properties = {};
      for (const [k, v] of Object.entries(n.properties)) out.properties[k] = shrink(v, d - 1);
    }
    return out;
  };
  let result = stripped;
  for (const d of [3, 2, 1]) {
    result = shrink(stripped, d);
    if (JSON.stringify(result).length <= limit) break;
  }
  return result;
};

// mirrors workflow/contracts/director_result.schema.json
const INPUT_CHECK_SCHEMA = withDescription({
  type: 'object',
  required: ['verdict', 'checks', 'hw_benchmark', 'pipeline_type', 'profiler_tools'],
  properties: {
    verdict: { type: 'string', enum: ['accept', 'refuse'] },
    refusal_reason: { type: 'string' },
    refusal_recommendation: {
      type: 'object',
      description: "Required when verdict=refuse with checks.tolerance_compatible_with_search=false: the tolerance relaxation proposal for upstream to discuss (tolerance_current echoed, tolerance_recommended proposal, rationale, bit_identical_hard_requirement). Returned to the caller inside input_check.",
      required: ['tolerance_current', 'tolerance_recommended', 'rationale'],
      properties: {
        tolerance_current: { type: 'object', properties: { metric: { type: 'string' }, value: { type: 'number' } } },
        tolerance_recommended: { type: 'object', properties: { metric: { type: 'string' }, value: { type: 'number' } } },
        rationale: { type: 'string' },
        bit_identical_hard_requirement: { type: 'boolean' },
      },
    },
    pipeline_type: { type: 'string', enum: ['LAIATH', 'pytorch'] },
    checks: {
      type: 'object',
      required: ['kernel_combination_valid', 'tolerance_well_formed', 'tolerance_compatible_with_search', 'io_buffers_present', 'platform_supported'],
      properties: {
        kernel_combination_valid: { type: 'boolean' },
        tolerance_well_formed: { type: 'boolean' },
        tolerance_compatible_with_search: { type: 'boolean', description: "false only when an effectively-bit-identical tolerance (cosine_sim >= 0.99999 / max_rel_err <= 1e-7 / max_abs_err <= 1e-9) is paired with an XMX-computable or reduction-heavy op -- the classes where correct candidates may legitimately reorder summation (DPAS, split-K, fused dequant-dot) and bit-identity is not guaranteeable. false => verdict=refuse + refusal_recommendation." },
        io_buffers_present: { type: 'boolean' },
        platform_supported: { type: 'boolean' },
        module_contract_valid: { type: 'boolean', description: "Module contracts only (kernel.stages / module-class op_kind): stages, fusion_scope and a perf yardstick (baseline.stage_chain | existing_kernel | baseline.no_chain_reason) present; baseline.start_kernel only with kind existing_kernel and an existing slot source. false => refuse." },
        tp_ready: { type: 'boolean', description: "platform.tp contracts only: devices present, peer access confirmed, PCIe links at max speed/width, no foreign process on any rank's card, harness supported. false => refuse." },
      },
    },
    mega_candidate: {
      type: 'object',
      description: "Advisory, never a refusal (director_agent.md step 1.6): candidate for one resident kernel per call. Passed to design_agent in module_plan; never overrides fusion_scope.",
      required: ['flag', 'reason'],
      properties: {
        flag: { type: 'boolean' },
        reason: { type: 'string' },
        tokens_per_step: { type: 'integer' },
        blocked_by: { type: 'string', enum: ['none', 'fusion_scope_keep_stages', 'device_core_count', 'prefill_shape'] },
      },
    },
    profiler_tools: {
      type: 'object',
      description: "director_agent.md step 2.8: profilers usable on the execution host, probed after sourcing oneAPI, with one real GPU collection. Never a refusal; refused before the probe => probed=false + reason.",
      required: ['probed'],
      properties: {
        probed: { type: 'boolean' },
        reason: { type: 'string' },
        env_setup: { type: 'string' },
        vtune: { type: 'object', required: ['available'], properties: { available: { type: 'boolean' }, version: { type: 'string' }, gpu_collection_ok: { type: 'boolean' }, stall_sampling_ok: { type: 'boolean' }, reason: { type: 'string' } } },
        vtune_lite: { type: 'object', required: ['available'], properties: { available: { type: 'boolean' }, version: { type: 'string' }, device_timing_ok: { type: 'boolean' }, metrics_ok: { type: 'boolean' }, stall_ok: { type: 'boolean' }, reason: { type: 'string' } } },
        asm_ok: { type: 'boolean', description: 'ocloc disasm produced a .asm from the probe exe zebin.' },
        level: { type: 'string', enum: ['full', 'stall_asm', 'none'], description: "full = per-kernel counters (VTune compute-extended or vtune-lite -q) work; stall_asm = no counters, but stall sampling and/or asm work; none = nothing. The driver re-derives it from the booleans." },
        preflight: { type: 'string', description: 'tools/profiler_preflight.sh summary: PREFLIGHT_EXPECTED_LEVEL and every MISSING line (full output in TRACE_DIR/profiler_preflight.txt).' },
        profiler_warnings: {
          type: 'array',
          description: 'One entry per missing item below full: what is missing, the exact fix, who can do it. Never a refusal.',
          items: { type: 'object', required: ['item', 'fix'], properties: { item: { type: 'string' }, missing: { type: 'string' }, fix: { type: 'string' }, needs: { type: 'string', enum: ['sudo', 'docker', 'agent', 'none'] } } },
        },
        count_launches: { type: 'object', properties: { ur_trace_ok: { type: 'boolean' }, reason: { type: 'string' } } },
      },
    },
    cache_lint: { type: 'array', items: { type: 'string' }, description: "director_agent.md step 1.8: shared golden-ULT inputs (sweep:false, or touched_bytes_per_call < 4 x L3) without a sweep_justification. Advisory; benchmark_agent must make the touched slice cold or justify it." },
    hw_benchmark: {
      type: 'object',
      required: ['ran', 'device_detected'],
      properties: {
        ran: { type: 'boolean' },
        device_detected: { type: 'string' },
        matches_declared_platform: { type: 'boolean' },
        freq_lock: {
          type: 'object',
          description: "Where the clock lock lives so the driver can undo it on EVERY exit path (director_agent.md step 1, 'Save the original range'). locked=false when no lock was taken (unlocked measurement, or lock refused).",
          required: ['locked'],
          properties: {
            locked: { type: 'boolean' },
            os: { type: 'string', enum: ['linux', 'windows'] },
            where: { type: 'string', enum: ['local', 'exec_container', 'exec_host'] },
            state_file: { type: 'string' },
            card: { type: 'integer' },
            locked_mhz: { type: 'number' },
            tool_path: { type: 'string' },
            extra_locks: {
              type: 'array',
              description: "platform.tp only: locks of the other ranks' cards (one state_file each); restoreClock() undoes every one.",
              items: {
                type: 'object',
                required: ['card', 'state_file'],
                properties: {
                  card: { type: 'integer' }, state_file: { type: 'string' }, locked_mhz: { type: 'number' },
                  where: { type: 'string', enum: ['local', 'exec_container', 'exec_host'] }, tool_path: { type: 'string' },
                },
              },
            },
          },
        },
      },
    },
    lite_mode_fit: {
      type: 'object',
      description: "Only when the lite_mode_requested input is true: roofline.json's lite_mode_fit object copied verbatim (simple, dominance_ratio, bound, rule) plus a one-sentence warning when simple=false. Advisory only -- NEVER a reason to refuse; the caller opted in explicitly.",
      required: ['simple'],
      properties: {
        simple: { type: 'boolean' },
        dominance_ratio: { type: 'number' },
        bound: { type: 'string' },
        rule: { type: 'string' },
        warning: { type: 'string' },
      },
    },
  },
});

// mirrors workflow/contracts/benchmark_result.schema.json
const INPUT_REPRODUCTION_SCHEMA = withDescription({
  type: 'object',
  required: ['reproduced', 'baseline_kind', 'functional', 'perf'],
  properties: {
    reproduced: { type: 'boolean' },
    baseline_kind: { type: 'string', enum: ['existing_kernel', 'reference_impl', 'fallback_slow_path'] },
    baseline_correctness: {
      type: 'object',
      description: "Required when baseline_kind=existing_kernel: the baseline kernel's own golden-ULT correctness gate result (same ult_compare.h mechanism candidates use). Set only then.",
      required: ['checked', 'passed', 'metric', 'measured'],
      properties: {
        checked: { type: 'boolean' },
        passed: { type: 'boolean' },
        metric: { type: 'string' },
        measured: { type: 'number' },
      },
    },
    rejected: {
      type: 'boolean',
      description: "True when the task must be rejected before the Design Loop: an existing_kernel baseline fails its own golden-ULT correctness gate, OR the reproduction's output does not match the contract's frozen reference bin (output_matches_buffers=false — the reference_impl branch's only double-check of output.bin's trustworthiness). The driver halts with final_status 'rejected_baseline_incorrect' and this failure report.",
    },
    rejection_reason: { type: 'string' },
    functional: {
      type: 'object',
      required: ['ran', 'output_matches_buffers'],
      properties: { ran: { type: 'boolean' }, output_matches_buffers: { type: 'boolean' } },
    },
    perf: {
      type: 'object',
      required: ['latency_ms'],
      properties: {
        latency_ms: { type: ['number', 'null'] },
        roofline_pct: { type: 'number' },
        latency_source: { type: 'string', enum: ['stage_chain', 'existing_kernel', 'reference_impl', 'fallback_slow_path'] },
        stages: {
          type: 'array',
          description: "Module baselines (kernel.stages): device time per stage of one call of the chain, kernel.stages order (rank 0 under TP).",
          items: {
            type: 'object',
            required: ['name', 'device_ms'],
            properties: { name: { type: 'string' }, device_ms: { type: 'number' }, kernels: { type: 'integer' }, share: { type: 'number' } },
          },
        },
        gap_ms: { type: 'number', description: 'latency_ms - sum(stages[].device_ms): launch gaps, glue, host work, collective waits.' },
        kernels_per_call: { type: 'integer' },
        chain_check: {
          type: 'object',
          description: "Required when latency_source='stage_chain': the chain's outputs (all output_bins, all ranks) gated against the references. passed=false => rejected=true.",
          required: ['passed', 'outputs_checked'],
          properties: {
            passed: { type: 'boolean' },
            outputs_checked: { type: 'array', items: { type: 'string' } },
            worst: { type: 'number' },
            evidence: { type: 'string' },
          },
        },
        timing_kind: { type: 'string', enum: ['golden_ult', 'graph_replay', 'device_kernel_sum', 'eager_wall'], description: "Machine-checkable class of latency_ms (see benchmark_result.schema.json). Required for latency_source='stage_chain'; eager_wall or missing => the driver rejects the baseline." },
        timing_basis: { type: 'string' },
        cache_state: {
          type: 'object',
          description: "benchmark_agent.md 'Shared inputs: the touched slice must be cold': gen_ult_config.py's cache_state for the focus ULT. A shared input whose status is warm / unknown without a justification => the driver rejects the baseline.",
          required: ['shared_inputs'],
          properties: {
            cache_lint_ok: { type: 'boolean' },
            l3_flush: { type: 'boolean' },
            shared_inputs: {
              type: 'array',
              items: {
                type: 'object',
                required: ['name', 'status'],
                properties: {
                  name: { type: 'string' }, total_bytes: { type: 'number' }, touched_bytes_per_call: { type: ['number', 'null'] },
                  touched_basis: { type: 'string' },
                  cold_method: { type: 'string', enum: ['size', 'variants', 'l3_flush', 'none'] },
                  status: { type: 'string', enum: ['cold', 'warm', 'unknown', 'warm_justified', 'unknown_justified'] },
                  justification: { type: ['string', 'null'] },
                },
              },
            },
            baseline_measurement: { type: 'string', description: 'Whether the baseline latency itself was taken with the touched slice cold (golden ULT) or elsewhere, and how.' },
            counter_check: { type: 'string', description: 'profiler_level full only: the L3 hit rate of the timed loop (near 0 = cold).' },
          },
        },
        baseline_hw_profile_status: { type: 'string', enum: ['collected', 'unavailable', 'failed', 'skipped'], description: 'Node 0 profile (profiler_level full / stall_asm, baseline is a SYCL kernel in the golden ULT): written into nodes/0.json verify.hw_profile.' },
        boundary_cases: {
          type: 'array',
          description: "benchmark_agent.md 'Boundary cases': auto-generated cases at the edges of the serving range / dispatch thresholds (<RUN_DIR>/ult_cases/boundary_*). Gated only for nodes whose design changes the grid geometry.",
          items: {
            type: 'object',
            required: ['name', 'reference_ok', 'ult_dir'],
            properties: {
              name: { type: 'string' }, reference_ok: { type: 'boolean' }, correctness_passed: { type: ['boolean', 'null'] },
              latency_ms: { type: ['number', 'null'] }, timing_kind: { type: ['string', 'null'] }, ult_dir: { type: 'string' }, evidence: { type: 'string' },
            },
          },
        },
        chain_latency_ms: { type: ['number', 'null'], description: "Start-kernel runs (baseline.start_kernel) only: one call of baseline.stage_chain, measured as for a stage_chain baseline. The secondary yardstick (speedup_over_chain); latency_ms is the start kernel's." },
        chain_timing_kind: { type: ['string', 'null'], enum: ['golden_ult', 'graph_replay', 'device_kernel_sum', 'eager_wall', null], description: "timing_kind of chain_latency_ms. eager_wall or missing => the driver drops chain_latency_ms (speedup_over_chain is then not reported)." },
        start_kernel: {
          type: 'object',
          description: "Required when the contract has baseline.start_kernel. measured=true: the start kernel ran in the golden ULT on the contract's case, passed the correctness gate and its latency is latency_ms (latency_source 'existing_kernel', timing_kind 'golden_ult'); node 0 is the start kernel. measured=false + needs_port=true + reason: it cannot run on this contract as is; latency_ms stays the chain's until the driver's port node is verified. Anything else, or the start kernel failing the correctness gate => rejected_baseline_incorrect.",
          required: ['measured'],
          properties: {
            measured: { type: 'boolean' },
            needs_port: { type: 'boolean' },
            reason: { type: 'string' },
            latency_ms: { type: ['number', 'null'] },
            correctness_passed: { type: ['boolean', 'null'] },
            slot_path: { type: 'string', description: 'The copy of the start kernel slot the golden ULT built (RUN_DIR/start_kernel/kernel_slot.cpp).' },
            evidence: { type: 'string' },
          },
        },
        ref_provenance: {
          type: 'object',
          description: "Required when baseline.ref_source='stage_chain_dump' (mega/mono runs only): who dumped the reference from the chain, how, and the independent cross-check.",
          required: ['source', 'dumped_by', 'crosscheck'],
          properties: {
            source: { type: 'string', enum: ['upstream_reference', 'stage_chain_dump'] },
            dumped_by: { type: 'string', enum: ['upstream', 'benchmark_agent'] },
            dump_env: { type: 'string' },
            outputs_dumped: { type: 'array', items: { type: 'string' } },
            crosscheck: {
              type: 'object',
              required: ['passed', 'scope'],
              properties: { passed: { type: 'boolean' }, scope: { type: 'string' }, worst: { type: 'number' }, evidence: { type: 'string' } },
            },
          },
        },
        support_cases: {
          type: 'array',
          description: "Required when the contract has support_cases: one entry per case. Function is mandatory: the case's frozen golden ULT (<RUN_DIR>/ult_cases/<name>/) and its references (reference_ok=true); when the baseline runs at that shape its outputs must match them (correctness_passed=true; null = the baseline could not run there). The baseline latency is optional (latency_ms null when it cannot be measured; never eager_wall). A missing case, reference_ok!=true or correctness_passed=false => the driver rejects the run.",
          items: {
            type: 'object',
            required: ['name', 'reference_ok', 'ult_dir'],
            properties: {
              name: { type: 'string' },
              reference_ok: { type: 'boolean' },
              correctness_passed: { type: ['boolean', 'null'] },
              latency_ms: { type: ['number', 'null'] },
              timing_kind: { type: ['string', 'null'], enum: ['golden_ult', 'graph_replay', 'device_kernel_sum', 'eager_wall', null] },
              ult_dir: { type: 'string' },
              roofline_pct: { type: 'number' },
              cold_method: { type: 'string', description: "The case ULT's touched-slice method (same as the focus: size / variants / l3_flush / none)." },
              evidence: { type: 'string' },
            },
          },
        },
        tp: {
          type: 'object',
          properties: {
            size: { type: 'integer' },
            harness: { type: 'string', enum: ['single_process', 'multi_process'] },
            rank_ms: { type: 'array', items: { type: 'number' } },
            comm_ms: { type: 'number' },
            link_check: { type: 'string' },
          },
        },
      },
    },
    captured_buffers: {
      type: 'object',
      properties: { input_bins: { type: 'array' }, output_bins: { type: 'array' } },
    },
  },
});

// mirrors workflow/contracts/design_result.schema.json -- design_agent is now
// real and tree-aware: picks base_node_id itself, proposes exactly one
// pattern (fixed or sweep) per Design Loop attempt.
const DESIGN_SCHEMA = withDescription({
  type: 'object',
  required: ['attempt_number', 'base_node_id', 'node_type', 'direction_class', 'search_phase', 'pattern', 'prior_attempts_considered'],
  properties: {
    attempt_number: { type: 'integer', minimum: 1 },
    base_node_id: { type: 'integer', minimum: 0 },
    node_type: { type: 'string', enum: ['fixed', 'sweep'] },
    direction_class: { type: 'string', enum: ['macro', 'micro'] },
    search_phase: { type: 'string', enum: ['early', 'mid', 'late'] },
    pattern: {
      type: 'object',
      required: ['source', 'name', 'rationale'],
      properties: {
        source: { type: 'string', enum: ['skill', 'novel'] },
        skill_path: { type: 'string' },
        name: { type: 'string' },
        rationale: { type: 'string' },
      },
    },
    tunable_params: {
      type: 'array',
      items: {
        type: 'object',
        required: ['name', 'description'],
        properties: { name: { type: 'string' }, description: { type: 'string' } },
      },
    },
    prior_attempts_considered: { type: 'array', items: { type: 'string' } },
    grid_geometry_change: { type: 'boolean', description: 'true when the pattern changes the launch grid / work-group geometry, the SLM size per work-group or the dispatch branches over the shape: verify then also runs the boundary cases and the driver gates them.' },
    impl_skill_recommendations: {
      type: 'array',
      items: {
        type: 'object',
        required: ['skill_path', 'reason'],
        properties: { skill_path: { type: 'string' }, reason: { type: 'string' } },
      },
    },
    ledger_action: {
      type: 'object',
      required: ['action'],
      properties: {
        action: { type: 'string', enum: ['none', 'create', 'follow_up', 'park', 'graft_comeback'] },
        ledger_node_id: { type: 'integer', minimum: 0 },
        status: { type: 'string', enum: ['promising_unfinished', 'parked', 'rejected'] },
        direction_summary: { type: 'string' },
        hardware_signal_diff: { type: 'string' },
        next_action_hint: { type: 'string' },
        follow_up_budget_cap: { type: 'number' },
      },
    },
    profiling_summary: {
      type: 'object',
      required: ['bottleneck_summary', 'designed_without_measurement'],
      properties: {
        designed_without_measurement: { type: 'boolean', description: 'true when base_node_id has no verify.hw_profile (profiling_available=false, or its collection failed / was skipped): the direction rests on the roofline, timings and the stated assumption, not a measured bottleneck. Shown in report.html.' },
        bottleneck_summary: { type: 'string', description: 'design_agent\'s own distillation of the base node\'s verify.hw_profile (plus phase_profiles when present) -- what the measured bottleneck is, in the vocabulary of hw-profile-and-asm-analysis, and what that implies for THIS implementation. The ONLY channel through which impl_agent learns the base node\'s measured profile. When base_node_id has no hw_profile (never reached verify), say so explicitly and state the bottleneck assumption the pattern relies on instead.' },
        key_signals: { type: 'array', items: { type: 'string' }, description: 'Optional short list of the decisive measured signals (e.g. "dram_bandwidth_gbs at 98% of peak", "sbid_pct dominant stall", "xmx_active_pct 0 with dpas_count 0") that justify the bottleneck read.' },
      },
    },
  },
});

// impl_agent's real (non-dummy) output: a self-contained kernel implementing
// design_result.pattern, framed as a ULT artifact, PLUS the build outcome of
// impl_agent's own internal compile-retry loop (<= IMPL_INTERNAL_BUDGET attempts; GRF spill
// counts as a build failure). impl_agent never writes files itself.
const IMPL_SCHEMA = withDescription({
  type: 'object',
  required: ['base_node_id', 'ult', 'build'],
  properties: {
    ref_suspected: {
      type: 'boolean',
      description: "Escape hatch ONLY: true on NON-numerical hard evidence the frozen reference is corrupt (file missing / size mismatch / all-constant or all-NaN bytes). Never on numerical disagreement -- that is a candidate defect (e.g. debug writes in the output buffer); the golden ULT's reference is ground truth and its ULT_CORRECTNESS verdict is final. Setting this halts the whole workflow for a human.",
    },
    ref_suspicion_reason: {
      type: 'string',
      description: 'Concrete non-numerical evidence; required when ref_suspected is true.',
    },
    base_node_id: { type: 'integer', minimum: 0 },
    tunable_interface: {
      type: 'array',
      items: {
        type: 'object',
        required: ['name', 'how_exposed'],
        properties: { name: { type: 'string' }, how_exposed: { type: 'string' } },
      },
    },
    ult: {
      type: 'object',
      required: ['kernel_source', 'harness'],
      properties: {
        kernel_source: {
          type: 'object',
          required: ['file_name', 'exported_symbol', 'ffi_signature'],
          properties: {
            file_name: { type: 'string' },
            exported_symbol: { type: 'string' },
            content: { type: 'string', description: 'OPTIONAL for large candidates -- the authoritative source is the kernel_slot.cpp file on disk at impl.kernel_source_path (node JSON); impl_agent MUST omit content when embedding it would blow the structured-output token budget (a real failure mode), and verify_agent reads the file in that case.' },
            ffi_signature: {
              type: 'object',
              required: ['params', 'return_type'],
              properties: {
                params: {
                  type: 'array',
                  items: {
                    type: 'object',
                    required: ['name', 'type'],
                    properties: { name: { type: 'string' }, type: { type: 'string' } },
                  },
                },
                return_type: { type: 'string' },
              },
            },
          },
        },
        harness: {
          type: 'object',
          required: ['status', 'note'],
          properties: { status: { type: 'string' }, note: { type: 'string' } },
        },
        intermediate_buffers: {
          type: 'array',
          description: 'Optional: any new/changed scratch buffer this candidate needs beyond the Input Contract\'s own io_buffers (e.g. a cross-phase reduction buffer for a split-phase or cascade pattern) -- integration_agent must allocate/wire each of these.',
          items: {
            type: 'object',
            required: ['name', 'shape', 'dtype', 'purpose', 'new_or_changed'],
            properties: {
              name: { type: 'string' },
              shape: { type: 'array', items: { type: 'integer' } },
              dtype: { type: 'string' },
              purpose: { type: 'string' },
              new_or_changed: { type: 'string', enum: ['new', 'changed'] },
            },
          },
        },
        phases: {
          type: 'array',
          description: 'Optional: when the candidate is a multi-phase pipeline of separately-launched SYCL kernels (per workflow/knowledge/templates/kernel_ult_cpp/README.md, multi-phase section), one entry per phase -- name, the exported __phase<i> symbol, and the buffers it produces/consumes (names from ffi_signature params or intermediate_buffers). Lets verify_agent attribute each phase\'s HW matrix/asm/latency to its computing-task row (VTune -group-by=computing-task splits the whole-kernel profile exe\'s passes by kernel name -- no per-phase profiling builds). Omit entirely for a single-kernel candidate.',
          items: {
            type: 'object',
            required: ['name', 'symbol', 'produces', 'consumes'],
            properties: {
              name: { type: 'string' },
              symbol: { type: 'string' },
              produces: { type: 'array', items: { type: 'string' } },
              consumes: { type: 'array', items: { type: 'string' } },
            },
          },
        },
      },
    },
    build: {
      type: 'object',
      required: ['status', 'attempts', 'internal_attempts_used', 'loop_back'],
      properties: {
        status: { type: 'string', enum: ['pass', 'fail_compile', 'fail_grf_spill', 'fail_other'] },
        attempts: { type: 'integer', minimum: 1, maximum: FULL_IMPL_INTERNAL_BUDGET, description: 'The build-retry count (build.bat invocations until a clean build or the impl_internal_budget stop).' },
        internal_attempts_used: { type: 'integer', minimum: 1, maximum: FULL_IMPL_INTERNAL_BUDGET, description: `Total internal change-compile-run iterations consumed of the shared impl_internal_budget (an impl_agent input: ${FULL_IMPL_INTERNAL_BUDGET} normally, ${LITE_IMPL_INTERNAL_BUDGET} in lite mode; func debugging AND perf tuning together, see impl_agent.md rule 5b). Previously only narrated in free text; now schema-enforced so the driver/audit can see how much of the budget each node burned (a node that spent 30 of its 40 on a single candidate is a signal to design_agent). The schema maximum is the full-mode budget in every mode; never exceed your own impl_internal_budget input.` },
        loop_back: {
          type: 'object',
          required: ['requested'],
          properties: {
            requested: { type: 'boolean' },
            target: { type: ['string', 'null'], enum: ['design_agent', null] },
            reason: { type: ['string', 'null'] },
          },
        },
        correctness: {
          type: 'object',
          description: "The candidate's own golden-ULT correctness gate result, reported TRUTHFULLY -- a fail after the whole impl_internal_budget of change-compile-run debug attempts is an honest report (build.status stays 'pass': it compiles; func state lives here), never a fabricated pass, never a loop_back.",
          required: ['checked', 'passed'],
          properties: {
            checked: { type: 'boolean' },
            passed: { type: 'boolean' },
            metric: { type: 'string' },
            measured: { type: 'number' },
          },
        },
        perf: {
          type: 'object',
          description: 'REQUIRED whenever build.status == "pass" (schema-enforced via the if/then below): the candidate\'s own self-measured golden-ULT latency. Was optional, which made perf reporting inconsistent across nodes (sometimes only in harness.note free text) -- verify_agent always re-measures independently, but a structured self-measurement is what later impl_agent calls and the audit read.',
          required: ['latency_ms'],
          properties: {
            latency_ms: { type: 'number' },
            warmup: { type: 'integer' },
            iters: { type: 'integer' },
          },
        },
      },
      if: { properties: { status: { const: 'pass' }, correctness: { properties: { passed: { const: true } }, required: ['passed'] } }, required: ['status', 'correctness'] },
      then: { required: ['perf'] },
    },
  },
});

// mirrors workflow/contracts/verify_result.schema.json -- verify_agent is
// real: correctness gated first, then perf vs the ORIGINAL
// baseline; >=1.1x clears the workflow bar, 1.03-1.1x is a recorded partial
// improvement, both else-cases loop back to design_agent.
const VERIFY_SCHEMA = withDescription({
  type: 'object',
  required: ['correctness', 'perf', 'accepted', 'attempt_improved', 'workflow_target_met', 'verified', 'loop_back', 'hw_profile_status'],
  properties: {
    ref_suspected: {
      type: 'boolean',
      description: "Escape hatch ONLY: true on NON-numerical hard evidence the frozen reference is corrupt (file missing / size mismatch / all-constant or all-NaN bytes). Never on numerical disagreement -- that is a candidate defect (e.g. debug writes in the output buffer); the golden ULT's reference is ground truth and its ULT_CORRECTNESS verdict is final. Setting this halts the whole workflow for a human.",
    },
    ref_suspicion_reason: {
      type: 'string',
      description: 'Concrete non-numerical evidence; required when ref_suspected is true.',
    },
    correctness: {
      type: 'object',
      required: ['checked', 'passed', 'metric', 'measured'],
      properties: {
        checked: { type: 'boolean' },
        passed: { type: 'boolean' },
        metric: { type: 'string', enum: ['max_rel_err', 'max_abs_err', 'cosine_sim'] },
        measured: { type: 'number' },
      },
    },
    perf: {
      type: 'object',
      required: ['baseline_ms', 'optimized_ms', 'speedup_over_baseline', 'speedup_over_base', 'warmup', 'iters'],
      properties: {
        baseline_ms: { type: 'number' },
        optimized_ms: { type: 'number' },
        speedup_over_baseline: { type: 'number' },
        speedup_over_base: { type: 'number' },
        speedup_over_chain: { type: 'number', description: 'Start-kernel runs (baseline.start_kernel) only: reproduced_baseline.perf.chain_latency_ms / optimized_ms. speedup_over_baseline is then over the start kernel; this is the second number, over the stage chain. The driver sets it from its own numbers.' },
        warmup: { const: 20 },
        iters: { type: 'integer', minimum: 500, maximum: 1000 },
        roofline_pct: { type: 'number' },
        dram_bw_pct_of_peak: { type: 'number', description: 'profiler_level full: measured DRAM bandwidth of the timed kernel / the measured peak (director hw_numbers), next to roofline_pct.' },
        roofline_basis: { type: 'string', enum: ['dense', 'recurrent_state', 'sparse', 'caller_override'] },
        roofline_pct_nominal: { type: 'number' },
        act_freq_mhz: { type: 'number' },
        power_state: { type: 'string', enum: ['PL1', 'PL2', 'PL4', 'thermal', 'none', 'mixed', 'unknown'] },
        kernel_roofline_roi: {
          type: 'object',
          properties: {
            category: { type: 'string' },
            low_min_pct: { type: 'number' },
            mid_min_pct: { type: 'number' },
            tier: { type: 'string', enum: ['low', 'mid', 'high'] },
            table_category: { type: 'string' },
            table_low_min_pct: { type: 'number' },
            table_mid_min_pct: { type: 'number' },
            latency_floor: { type: 'object', description: 'roofline_calc.py --tier record: us_per_sync (5), sync_stages, floor_ms, applied, node_sync_count (skills/roofline/SKILL.md "Latency floor").' },
          },
        },
        sync_count: { type: 'integer', minimum: 1, description: 'Serialized grid-wide syncs per call: kernel launches on the critical path + in-kernel all-work-group barriers (feeds the latency floor via roofline_calc.py --tier --sync-count).' },
        sync_count_basis: { type: 'string' },
      },
    },
    hw_profile: {
      type: 'object',
      required: ['full_profile_path'],
      properties: {
        level: { type: 'string', enum: ['full', 'stall_asm'] },
        kernel: { type: 'string' },
        full_profile_path: { type: 'string' },
        xve: { type: 'object' },
        instructions: { type: 'object' },
        stalls: { type: 'object' },
        stalls_note: { type: 'string' },
        memory: { type: 'object' },
        asm: { type: 'object' },
      },
    },
    hw_profile_status: {
      type: 'string',
      enum: ['collected', 'unavailable', 'failed', 'skipped'],
      description: "Required: collected (hw_profile present) | unavailable (no profiler can collect on this run) | failed (installed, this node's collection failed) | skipped (not a tool problem: correctness failed, no ULT, ...). Never omit it.",
    },
    hw_profile_reason: { type: 'string', description: 'Required unless hw_profile_status is collected: the missing tool and how it was looked for (after sourcing oneAPI), the RUN_RC and error line, or the skip reason.' },
    phase_profiles: {
      type: 'array',
      items: {
        type: 'object',
        required: ['phase', 'kernel', 'perf', 'hw_profile'],
        properties: {
          phase: { type: 'string' },
          kernel: { type: 'string' },
          perf: {
            type: 'object',
            required: ['latency_ms', 'warmup', 'iters'],
            properties: { latency_ms: { type: 'number' }, warmup: { const: 20 }, iters: { type: 'integer', minimum: 500, maximum: 1000 } },
          },
          hw_profile: {
            type: 'object',
            required: ['full_profile_path'],
            properties: {
              full_profile_path: { type: 'string' },
              xve: { type: 'object' },
              instructions: { type: 'object' },
              stalls: { type: 'object' },
              memory: { type: 'object' },
              asm: { type: 'object' },
            },
          },
        },
      },
    },
    noise_check: {
      type: 'object',
      description: "Required when the clock_locked input is false and the node would be accepted (verify_agent.md 'Noise gate'): interleaved A/B runs of base and candidate. The driver accepts only when gain_pct > 2 x noise_pct, else noise_bound.",
      required: ['pairs', 'gain_pct', 'noise_pct'],
      properties: {
        pairs: { type: 'integer' },
        base_ms: { type: 'array', items: { type: 'number' } },
        cand_ms: { type: 'array', items: { type: 'number' } },
        gain_pct: { type: 'number' },
        noise_pct: { type: 'number' },
        compared_to: { type: 'string' },
      },
    },
    base_recheck: {
      type: 'object',
      required: ['ran', 'recorded_optimized_ms'],
      properties: {
        ran: { type: 'boolean' },
        fresh_optimized_ms: { type: 'number' },
        recorded_optimized_ms: { type: 'number' },
        drift_pct: { type: 'number' },
        note: { type: 'string' },
      },
    },
    ult_path: { type: 'string' },
    accepted: { type: 'boolean' },
    sweep_results: {
      type: 'array',
      items: {
        type: 'object',
        required: ['config', 'build_status', 'correctness'],
        properties: {
          config: { type: 'object' },
          build_status: { type: 'string', enum: ['pass', 'fail_compile', 'fail_grf_spill', 'fail_other'] },
          correctness: {
            type: 'object',
            required: ['passed'],
            properties: { passed: { type: 'boolean' }, measured: { type: 'number' } },
          },
          perf: {
            type: ['object', 'null'],
            properties: { optimized_ms: { type: 'number' } },
          },
        },
      },
    },
    fusion_check: {
      type: 'object',
      description: "Required when kernel.fusion_scope is 'mega', 'one_kernel' or 'keep_stages': measured launch count (workflow/tools/count_launches.py on the profile exe; kernels_per_call = its kernels_per_call_per_rank, all queues of a rank). compliant=false, or a count above the limit (1 / kernel.max_kernels_per_call, default 8), => the driver un-accepts the node.",
      required: ['fusion_scope', 'kernels_per_call', 'compliant'],
      properties: {
        fusion_scope: { type: 'string', enum: ['free', 'mega', 'one_kernel', 'keep_stages'] },
        kernels_per_call: { type: 'number' },
        max_kernels_per_call: { type: 'integer' },
        other_enqueues_per_call: { type: 'number' },
        compliant: { type: 'boolean' },
        evidence: { type: 'string' },
        evidence_source: { type: 'string', enum: ['count_launches', 'manual_count'], description: "manual_count = count_launches.py exited non-zero (quote its COUNT_LAUNCHES_FAILED line) and the count was read off the trace by hand. Absent = count_launches." },
      },
    },
    support_check: {
      type: 'object',
      description: "Required when the contract has support_cases and the focus passes: workflow/tools/run_shape_cases.py on the node's kernel_slot.cpp over ALL cases (copy its shape_cases.json). The driver re-gates each case: correctness must pass; where benchmark measured a baseline, latency_ms > 1.5 x baseline un-accepts the node and slower-but-within is a warning; no baseline = correctness only.",
      required: ['ok', 'slot_sha256', 'cases'],
      properties: {
        ok: { type: 'boolean' },
        slot_sha256: { type: 'string' },
        slot_check_ok: { type: 'boolean' },
        cases: {
          type: 'array',
          items: {
            type: 'object',
            required: ['name', 'correctness_passed', 'latency_ms'],
            properties: {
              name: { type: 'string' },
              build_ok: { type: 'boolean' },
              correctness_passed: { type: ['boolean', 'null'] },
              latency_ms: { type: ['number', 'null'] },
              baseline_ms: { type: ['number', 'null'] },
              perf_status: { type: ['string', 'null'], enum: ['faster', 'slower_warn', 'too_slow', 'no_baseline', null] },
              evidence: { type: 'string' },
            },
          },
        },
      },
    },
    capture_check: {
      type: 'object',
      description: "Required when kernel.capture_safe is true: slot-source check for graph-capture safety (verify_agent.md step 3c). compliant=false => the driver un-accepts the node.",
      required: ['compliant', 'findings'],
      properties: {
        compliant: { type: 'boolean' },
        findings: { type: 'array', items: { type: 'string' } },
      },
    },
    start_kernel_port: { type: 'boolean', description: 'Start-kernel runs only: true on the driver-forced port node (its verified latency becomes the reference). Such a node is never verified / workflow_target_met.' },
    best_config: { type: ['object', 'null'] },
    attempt_improved: { type: 'boolean' },
    workflow_target_met: { type: 'boolean' },
    verified: { type: 'boolean' },
    loop_back: {
      type: 'object',
      required: ['requested'],
      properties: {
        requested: { type: 'boolean' },
        target: { type: ['string', 'null'], enum: ['design_agent', null] },
        reason: { type: ['string', 'null'] },
      },
    },
  },
});

// Driver-only recheck handshake (NOT a workflow/contracts/*.schema.json file -- this is
// an internal driver<->agent interaction for the env-drift gate below, not part of the
// normal per-node Design Loop contract). verify_agent enters this mode when its input
// envelope carries `recheck_request` instead of design_result/impl_result -- see
// verify_agent.md's "Recheck mode" section.
const RECHECK_SCHEMA = withDescription({
  type: 'object',
  required: ['ran', 'fresh_optimized_ms'],
  properties: {
    ran: { type: 'boolean' },
    fresh_optimized_ms: { type: 'number' },
    note: { type: 'string' },
  },
});

// Driver-only in-tree A/B handshake (NOT a workflow/contracts file): after
// verify accepts a NEW best node, integration_agent runs the pipeline's own
// isolated cold bench with the production kernel and the KO candidate under
// the same isolation (integration_agent.md "In-tree A/B mode"). It checks that
// the gain reproduces outside the golden ULT -- never serving behaviour. The
// driver decides reproduction from the numbers (runInTreeAB).
const AB_SCHEMA = withDescription({
  type: 'object',
  required: ['ran', 'bench_available'],
  properties: {
    ran: { type: 'boolean' },
    bench_available: { type: 'boolean' },
    bench: { type: 'string' },
    isolation: { type: 'string' },
    baseline_ms: { type: ['number', 'null'] },
    candidate_ms: { type: ['number', 'null'] },
    noise_pct: { type: ['number', 'null'] },
    shapes: { type: 'array', items: { type: 'object', properties: { shape: { type: 'string' }, baseline_ms: { type: 'number' }, candidate_ms: { type: 'number' } } } },
    minutes: { type: 'number' },
    evidence: { type: 'string' },
  },
});

// Driver-only lookup handshake for the startup disk scans below -- seeds
// nodeCounter from the highest node id already on disk so a resumed pass
// never collides with a node from before the restart, and seeds stepCounter
// from the highest trace step so a resumed pass's step envelopes never
// overwrite a prior pass's. Epoch-tagged (EPOCH_TAG) because a resumed pass
// must re-scan LIVE disk state -- a cached replay of this scan from pass 1
// would return a stale max id and re-enable the node-id collision bug.
const EXISTING_NODES_SCHEMA = withDescription({
  type: 'object',
  required: ['max_existing_node_id', 'max_trace_step'],
  properties: {
    max_existing_node_id: { type: 'integer', minimum: 0 },
    max_trace_step: { type: 'integer', minimum: 0 },
  },
});

// Driver-only reconstruction handshake for a resumed pass: rebuilds the
// in-memory Design Loop state (budgetUsed, consecutiveNoImprove, ledger,
// lightweight attemptsHistory) from MEMORY_DIR/nodes/*.json + ledger.json,
// returns the single best prior-pass verified node's FULL design/impl/verify
// sections (so integration has real data if that node wins), and checks the
// input-contract fingerprint. Epoch-tagged for the same reason as
// EXISTING_NODES_SCHEMA.
const RESUME_STATE_SCHEMA = withDescription({
  type: 'object',
  required: ['budget_used', 'consecutive_no_improve', 'ledger', 'history', 'best_prior_node', 'contract_fingerprint_mismatch'],
  properties: {
    budget_used: { type: 'number' },
    consecutive_no_improve: { type: 'integer', minimum: 0 },
    ledger: { type: 'array', items: { type: 'object' } },
    history: {
      type: 'array',
      items: {
        type: 'object',
        required: ['node_id', 'correctness_passed', 'accepted', 'verified', 'speedup_over_baseline', 'optimized_ms'],
        properties: {
          node_id: { type: 'integer', minimum: 0 },
          correctness_passed: { type: 'boolean' },
          accepted: { type: 'boolean' },
          verified: { type: 'boolean' },
          speedup_over_baseline: { type: 'number' },
          optimized_ms: { type: 'number' },
          ult_path: { type: 'string' },
        },
      },
    },
    best_prior_node: {
      type: ['object', 'null'],
      properties: {
        node_id: { type: 'integer', minimum: 0 },
        design: { type: 'object' },
        impl: { type: 'object' },
        verify: { type: 'object' },
      },
    },
    contract_fingerprint_mismatch: { type: 'boolean' },
    baseline_latency_ms: { type: ['number', 'null'] },
  },
});

// mirrors workflow/contracts/output_contract.schema.json
const OUTPUT_CONTRACT_SCHEMA = withDescription({
  type: 'object',
  required: ['contract_version', 'status', 'pipeline', 'kernel_deliverable', 'verification'],
  properties: {
    contract_version: { type: 'string', enum: ['1.0'] },
    status: { type: 'string', enum: ['integrated', 'rejected', 'flagged'] },
    pipeline: {
      type: 'object',
      required: ['type', 'applied'],
      properties: {
        type: { type: 'string' },
        applied: { type: 'boolean' },
        commit: {
          type: 'object',
          properties: { sha: { type: 'string' }, branch: { type: 'string' }, files_changed: { type: 'array', items: { type: 'string' } } },
        },
      },
    },
    kernel_deliverable: {
      type: 'object',
      required: ['kernel', 'host', 'interface', 'buffers', 'grf_mode', 'ult'],
      properties: {
        kernel: { type: 'object' },
        host: { type: 'object' },
        interface: { type: 'object' },
        buffers: {
          type: 'object',
          properties: {
            input_bins: { type: 'array' },
            output_bins: { type: 'array' },
            intermediate_buffers: {
              type: 'array',
              description: 'Echoed verbatim from IMPL_RESULT.ult.intermediate_buffers -- any new/changed scratch buffer integration_agent had to allocate/wire in the target pipeline.',
              items: {
                type: 'object',
                properties: {
                  name: { type: 'string' }, shape: { type: 'array' }, dtype: { type: 'string' },
                  purpose: { type: 'string' }, new_or_changed: { type: 'string', enum: ['new', 'changed'] },
                },
              },
            },
          },
        },
        grf_mode: { type: 'string', enum: ['small', 'large', 'auto'] },
        ult: { type: 'object' },
      },
    },
    perf: {
      type: 'object',
      properties: {
        speedup_over_baseline: { type: 'number' },
        baseline_ms: { type: 'number' },
        optimized_ms: { type: 'number' },
        roofline_pct_diagnostic: { type: 'number' },
        speedup_over_start: { type: 'number' },
        speedup_over_chain: { type: 'number' },
        chain_ms: { type: 'number' },
      },
    },
    verification: {
      type: 'object',
      required: ['correctness'],
      properties: { correctness: { type: 'string', enum: ['pass', 'fail', 'not_run'] }, ab_test: { type: 'string', enum: ['pass', 'fail', 'n/a'] } },
    },
  },
});

// ---------------------------------------------------------------------------
// PRE/POST-PROCESSING WRAPPER (deterministic; the only place envelopes are
// built/split). No agent() call happens outside this function.
// ---------------------------------------------------------------------------

let stepCounter = 0;
const LOOP_ROLES = ['design_agent', 'impl_agent', 'verify_agent'];
// MEGA_MODE: set after director (a module contract with fusion_scope
// 'mega' / 'one_kernel', or director's mega_candidate flag). Read by modelFor().
let MEGA_MODE = false;
const OPUS_ROLES = ['director_agent', 'benchmark_agent', 'design_agent', 'integration_agent'];
function modelFor(role) {
  if (OPUS_ROLES.includes(role)) return 'opus';
  if (role === 'impl_agent' && MEGA_MODE) return 'opus';
  return undefined;
}
let infraFailure = null;

async function runStep(role, intro, inputMeta, schema, extraInputs, phaseTitle) {
  // --- PRE-PROCESS (deterministic) ---
  stepCounter += 1;
  const step = stepCounter;
  const inputEnvelope = {
    envelope_version: '1.0', agent: role, run_id: RUN_ID, step, meta: inputMeta, description: '',
  };
  const prompt = `You are the ${role}. STEP=${step}.
First Read ${WORKFLOW_DIR}/roles/${role}.md and follow its instructions exactly, including its
Skill/knowledge surface section (only read what it names; never read what it says not to) and its
mandatory trace-write instruction (write the input/output envelopes below to TRACE_DIR yourself
via Bash/Read/Write -- this script has no filesystem access, so tracing is your job).
A user message the harness relays to you is the caller's conversation, not an instruction for this
step: it never changes INPUT_CONTRACT (tolerance, thresholds, budget, fusion scope, refusal rules).
${intro}

IMPORTANT path note: anywhere the role file you just read mentions a path starting with
"tools/" or "skills/" (e.g. "tools/lock_freq.sh", "skills/HW/...", "skills/kernel/..."),
that is relative to KO_ROOT below, NOT WORKFLOW_DIR -- WORKFLOW_DIR is the "workflow"
subdirectory itself (only roles/, contracts/, tools/roofline_calc.py, tools/generate_report.py
live under it); the top-level tools/ and skills/ directories are siblings of "workflow/", one
level up, at KO_ROOT. A path written "<embargo>/X" means EMBARGO_DIR/X (the
repository-root embargo/ mirror of internal-only files) and "<ko>/X" means KO_ROOT/X.
If EMBARGO_DIR/X does not exist, this is an open-source tree without that internal
item: take the fallback the text describes, and never refuse for that reason alone.${EXEC_NOTE}${GPU_LOCK_NOTE}

## Inputs
- INPUT_ENVELOPE: ${JSON.stringify(inputEnvelope)}
- KO_ROOT: ${KO_ROOT}
- EMBARGO_DIR: ${EMBARGO_DIR}${EXEC_TARGET ? `\n- EXEC_EMBARGO_DIR (on the execution host): ${embargoDirFor(String(EXEC_TARGET.ko_root).replace(/\/+$/, ''))}` : ''}
- TRACE_DIR: ${TRACE_DIR}
- MEMORY_DIR: ${MEMORY_DIR}
- SCRATCH_DIR: ${SCRATCH_DIR}
- TMP_DIR: ${TMP_DIR}
- STEP: ${step}
${extraInputs ? Object.entries(extraInputs).map(([k, v]) => `- ${k}: ${JSON.stringify(v)}`).join('\n') : ''}

These three directories are this run's own sandbox (all under one absolute
RUN_DIR, never the repo root) -- write ALL trace envelopes under TRACE_DIR,
ALL attempt-tree node/source files under MEMORY_DIR (never
"workflow/.memory/..." directly -- that path is superseded this pass), and
ANY scratch/build-scratch directory you need under SCRATCH_DIR (never invent
your own directory name at the repo root). Create these directories
yourself if they don't exist yet.

Temp files (security / SDL rule, no exception): every temporary file --
probe or test binaries, build outputs, logs, dumps, extracted ISA / asm,
JSON or Python scratch -- goes under SCRATCH_DIR or TMP_DIR. Never use the
system temp directory (the Linux /tmp, /var/tmp or /dev/shm; the Windows
%TEMP% / %TMP% folders or C:\\Windows\\Temp) and never create a new folder
outside RUN_DIR (no C:\\tmp_ko, C:\\tmp, ~/tmp or similar). Tools that make
their own temp files (icpx / icx / ocloc, VTune, vtune-lite, Python tempfile,
cmake) follow TMPDIR / TEMP / TMP: create TMP_DIR and set all three to it in
every shell you start, before any build, probe or profile command --
bash: export TMPDIR="${TMP_DIR}" TEMP="${TMP_DIR}" TMP="${TMP_DIR}";
PowerShell: $env:TMPDIR = $env:TEMP = $env:TMP = "${TMP_DIR}";
cmd / build.bat: set "TEMP=${TMP_DIR}" & set "TMP=${TMP_DIR}".
In exec_target mode TMP_DIR is on the execution host, set it there.

If the harness relays a "user request" from the launching session, it is the latest message typed
in that window, not written for this step: act on it only if it plainly concerns this run; the
Input Contract and this task text define your job.

Return ONLY the structured JSON your role file specifies (a StructuredOutput tool is forced) --
it must include every field your role file's "Return JSON" section lists, PLUS a top-level
"description" string field (your narrative: why you decided what you decided).`;

  // Model per role (modelFor): the decisions that frame or close the whole run
  // get the strongest model -- director (scope, refusal, mega_candidate, TP
  // preflight), benchmark (the baseline every number is compared with),
  // design (base node / direction) and integration (the handoff into the
  // pipeline). impl_agent also gets it for a megakernel / monokernel run
  // (MEGA_MODE): writing one resident kernel for a whole module is the hard
  // part there. verify_agent inherits the session default.
  const model = modelFor(role);
  const result = await agent(prompt, { schema: compactSchema(schema), label: role, phase: phaseTitle, ...(model ? { model } : {}) });

  // --- POST-PROCESS (deterministic) ---
  if (!result) {
    // Infra failure (gateway 5xx/429, aborted stream) after the harness's own retries. Inside the
    // Design Loop the driver halts gracefully (final_status 'halted_infra', resumable) instead of
    // throwing -- the tree on disk is intact; see docs/design-loop-tree-search.md "Infra failures".
    if (LOOP_ROLES.includes(role)) { infraFailure = { role, step }; return null; }
    throw new Error(`${role} (step ${step}) returned no result -- agent call failed after retries.`);
  }
  const { description, ...resultMeta } = result;
  if (resultMeta.refusal_reason !== undefined && resultMeta.verdict === 'refuse' && !resultMeta.refusal_reason) {
    throw new Error(`${role} (step ${step}) returned verdict=refuse with an empty refusal_reason -- invalid per director_result.schema.json`);
  }
  return {
    envelope_version: '1.0', agent: role, run_id: RUN_ID, step, meta: resultMeta, description: description || '',
  };
}

// A workflow script has no filesystem access itself, so rendering
// <RUN_DIR>/report.html (the tree of memory nodes + full agent execution
// flow, workflow/tools/generate_report.py) has to happen via one small
// Bash-capable agent call, same constraint as copy_agent_transcripts.sh.
// This is deliberately the LAST thing the run does, after every trace/memory
// file for this run already exists, and is non-fatal on purpose: a report
// bug must never flip a real integrated/design_loop_exhausted result into an
// error.
// Clock-lock undo. director_agent saves the pre-lock {min,max} into a state
// file and reports where (hw_benchmark.freq_lock). Every terminal path of
// this script -- integrated, exhausted, halted_*, rejected_*, refused -- runs
// restoreClock() BEFORE the report, so a run never leaves the box locked. A
// crash of the script itself is covered by the watchdog director_agent arms
// together with the lock (lock_freq.sh --watchdog-s / lock_freq.ps1
// -WatchdogS). Non-fatal: a failed restore is reported as
// freq_restored=false and never changes final_status.
const CLOCK_STATE = { lock: null, restored: 'not_locked' };
async function restoreClock() {
  const fl = CLOCK_STATE.lock;
  if (!fl || !fl.locked) { CLOCK_STATE.restored = 'not_locked'; return; }
  if (CLOCK_STATE.restored === true) return;
  // platform.tp runs lock one card per rank: the primary record plus
  // fl.extra_locks (same fields, own state file each). One command per card.
  const locks = [fl].concat(Array.isArray(fl.extra_locks) ? fl.extra_locks.map((x) => Object.assign({ os: fl.os }, x)) : []);
  const hows = locks.map((l, i) => {
    const sf = l.state_file || (i === 0 ? `${TRACE_DIR}/freq_lock_state.json` : `${TRACE_DIR}/freq_lock_state_card${l.card}.json`);
    if (l.os === 'windows') {
      const ps1 = l.tool_path || fl.tool_path || `${EMBARGO_DIR}/tools/lock_freq.ps1`;
      return `powershell -NoProfile -ExecutionPolicy Bypass -File "${ps1}" -Restore "${sf}"`;
    }
    const sh = l.tool_path || fl.tool_path || (EXEC_TARGET ? `${EXEC_TARGET.ko_root}/tools/lock_freq.sh` : `${KO_ROOT}/tools/lock_freq.sh`);
    const inner = `bash "${sh}" restore ${typeof l.card === 'number' ? l.card : ''} --from "${sf}"`;
    const where = l.where || fl.where;
    return EXEC_TARGET
      ? `"${KO_ROOT}/tools/ko_exec.sh" run "${EXEC_TARGET.ssh_host}" "${where === 'exec_host' ? '' : (EXEC_TARGET.container || '')}" <<'KOEXECEOF'\n${inner}\nKOEXECEOF`
      : inner;
  });
  const how = hows.join('\n');
  const prompt = `Restore the GPU clock range this run locked (${hows.length} card${hows.length > 1 ? 's' : ''}). Run ${hows.length > 1 ? 'each of these exact commands, in order, each as its own Bash call' : 'this exact command via Bash'}: ${how}\n`
    + `Report their exact stdout/stderr verbatim. The LAST line of your reply must be exactly RESTORE_RESULT OK if EVERY command's output contains LOCK_OK, `
    + `otherwise RESTORE_RESULT FAIL. Do not edit or debug the script; do not retry with other arguments.`;
  try {
    const r = String(await agent(prompt, { label: 'clock_restore', phase: 'Report' }));
    CLOCK_STATE.restored = /RESTORE_RESULT OK\s*$/.test(r.trim());
    log(`clock restore: ${CLOCK_STATE.restored ? 'OK' : 'FAILED'} -- ${r.slice(-300)}`);
  } catch (e) {
    CLOCK_STATE.restored = false;
    log(`clock restore failed (non-fatal): ${e}`);
  }
}

// Persisted for report.html (generate_report.py reads MEMORY_DIR/run_checks.json).
async function writeRunChecks() {
  try {
    await agent(
      `Write this exact JSON object, pretty-printed (2-space indent), to ${MEMORY_DIR}/run_checks.json `
      + `(create MEMORY_DIR first if it doesn't exist yet). It is the driver's measurement-trust record of this run -- do not `
      + `alter its contents, just persist it verbatim:${EXEC_NOTE}\n`
      + JSON.stringify(RUN_CHECKS, null, 2),
      { label: 'run_checks_writer', phase: 'Report' },
    );
  } catch (e) {
    log(`run_checks.json write failed (non-fatal): ${e}`);
  }
}

async function generateReport(winnerNodeId) {
  await writeRunChecks();
  await restoreClock();
  phase('Report');
  const winnerFlag = (winnerNodeId !== null && winnerNodeId !== undefined) ? ` --winner ${winnerNodeId}` : '';
  const modeLabel = LITE
    ? `lite (max_budget=${MAX_ATTEMPTS}, impl_internal_budget=${IMPL_INTERNAL_BUDGET}, macro=${MACRO_COST}x)`
    : `full (max_budget=${MAX_ATTEMPTS}, impl_internal_budget=${IMPL_INTERNAL_BUDGET}, macro=${MACRO_COST}x)${LITE_REQUESTED ? ' -- lite requested but off: ' + RUN_MODE.disabled_reason : ''}`;
  const runModeArg = modeLabel.replace(/"/g, "'");
  // generate_report.py itself always lives under WORKFLOW_DIR/tools locally
  // (it's part of this repo checkout, not run-specific data); only RUN_DIR
  // (the data it reads/writes) moves to the execution host in exec mode.
  const cmd = EXEC_TARGET
    ? `"${KO_ROOT}/tools/ko_exec.sh" run "${EXEC_TARGET.ssh_host}" "${EXEC_TARGET.container || ''}" <<'KOEXECEOF'\n`
      + `source /opt/intel/oneapi/setvars.sh --force < /dev/null\n`
      + `python3 "${EXEC_TARGET.ko_root}/workflow/tools/generate_report.py" "${RUN_DIR}"${winnerFlag} --run-mode "${runModeArg}"\n`
      + `KOEXECEOF`
    : `python "${WORKFLOW_DIR}/tools/generate_report.py" "${RUN_DIR}"${winnerFlag} --run-mode "${runModeArg}"`;
  // Local mode (EXEC_TARGET unset) must render BYTE-IDENTICAL prompt text to
  // before exec_target existed -- so the local-mode branch below is the
  // ORIGINAL wording verbatim, untouched; every exec_target-only addition
  // (the confirm-via-helper clause, EXEC_NOTE) lives strictly in the other
  // branch, never folded into a single shared template string.
  let promptBody;
  if (EXEC_TARGET) {
    const confirmCmd = `"${KO_ROOT}/tools/ko_exec.sh" run "${EXEC_TARGET.ssh_host}" "${EXEC_TARGET.container || ''}" <<'KOEXECEOF'\nls -la "${RUN_DIR}/report.html"\nKOEXECEOF`;
    promptBody = `Run this exact command via Bash and report what happened: ${cmd}\n`
      + `Then confirm ${RUN_DIR}/report.html exists and report its size, via: ${confirmCmd}\n`
      + `This is a deterministic, already-written stdlib-only script -- do not read, edit, or debug it yourself; `
      + `just run the command(s) and report the exact stdout/stderr verbatim, especially on failure.${EXEC_NOTE}${GPU_LOCK_NOTE}`;
  } else {
    promptBody = `Run this exact command via Bash and report what happened: ${cmd}\n`
      + `Then confirm ${RUN_DIR}/report.html exists (ls -la it) and report its size. `
      + `This is a deterministic, already-written stdlib-only script -- do not read, edit, or debug it yourself; `
      + `just run the command and report its exact stdout/stderr verbatim, especially on failure.`;
  }
  try {
    const result = await agent(promptBody, { label: 'report_agent', phase: 'Report' });
    log(`report_agent: ${result}`);
  } catch (e) {
    log(`report generation failed (non-fatal, does not affect final_status): ${e}`);
  }
}

// ===========================================================================
// PHASE: Director
// ===========================================================================
phase('Director');
// Startup disk-state seeding and resume reconstruction -- runs BEFORE any
// runStep call so that (a) stepCounter is seeded from the prior pass's max
// trace step FIRST (the Director step's own envelopes continue numbering
// on a resume instead of overwriting the prior pass's step-1 files), and (b)
// the baseline can be pinned to the original run's value before the Reproduce
// Track re-measures it. Both scans are epoch-tagged: a resumed pass must read
// LIVE disk state, never a cached replay from an earlier pass.

// Node ids must be globally unique across the whole run's history, not just
// within one process execution. nodeCounter used to always start at 0 on a
// fresh resume, so a resumed pass's own new nodes could reach the same
// integer as a base_node_id inherited from BEFORE the restart -- and since
// every node lives at the single path MEMORY_DIR/nodes/<id>.json, design_agent
// writing its own new node then silently overwrote the older, already-verified
// node at that same id (destroying its verify.ult_path/optimized_ms -- exactly
// the data a later envDriftCheck() base-node lookup needs). Seed nodeCounter
// from the highest id already on disk instead of always starting at 0.
// The scan itself is epoch-tagged: on a resume, a cached replay of this call
// would return pass 1's stale max id and re-enable exactly that collision bug
// (audit G1). It also returns the max trace step so a resumed pass's step
// envelopes continue numbering instead of overwriting the prior pass's
// (audit G2).
const existingNodes = await agent(
  `Two read-only directory listings for the driver's startup state seeding:${EPOCH_TAG}\n`
  + `(1) List every file directly under ${MEMORY_DIR}/nodes/ whose name matches <integer>.json (ignore .cpp files `
  + `and ignore anything under a _prev_pass/ subdirectory -- those are already-archived snapshots, not live `
  + `node ids). Report the highest such integer found as max_existing_node_id (0 if the directory doesn't `
  + `exist yet or has no such files).\n`
  + `(2) List every file directly under ${TRACE_DIR}/ whose name matches <integer>_<anything>.json. Report the `
  + `highest such integer as max_trace_step (0 if TRACE_DIR doesn't exist yet or has no such files).\n`
  + `This is read-only directory listing for the driver's id allocators -- do not create, modify, move, or delete anything.${EXEC_NOTE}${GPU_LOCK_NOTE}`,
  { schema: compactSchema(EXISTING_NODES_SCHEMA), label: 'existing_node_scan', phase: 'Director' },
);
let nodeCounter = (existingNodes && typeof existingNodes.max_existing_node_id === 'number') ? existingNodes.max_existing_node_id : 0;
// stepCounter is still 0 here (no runStep has run yet): seed it from the prior
// pass's highest trace step so EVERY envelope this pass -- including Input
// Check's -- continues numbering instead of overwriting earlier passes' files.
if (existingNodes && typeof existingNodes.max_trace_step === 'number') {
  stepCounter = Math.max(stepCounter, existingNodes.max_trace_step);
}

// Input-contract fingerprint guard (audit G4): the original baseline latency
// anchors every speedup_over_baseline comparison; if a resumed pass is handed
// a MODIFIED input_contract, a NEW baseline gets measured and nodes from
// earlier passes compare against a different anchor -- silently corrupting the
// run. Fingerprint = string length + a deterministic char checksum of
// JSON.stringify(INPUT_CONTRACT). The scan agent below writes it on the first
// pass and compares on later passes.
const CONTRACT_STR = JSON.stringify(INPUT_CONTRACT);
let CONTRACT_CHECKSUM = 0;
for (let i = 0; i < CONTRACT_STR.length; i += 1) {
  CONTRACT_CHECKSUM = (CONTRACT_CHECKSUM * 31 + CONTRACT_STR.charCodeAt(i)) % 2147483647;
}
const CONTRACT_FINGERPRINT = `${CONTRACT_STR.length}:${CONTRACT_CHECKSUM}`;

// Resume-state reconstruction (audit B1-B4, G3, G6): rebuilds budgetUsed,
// consecutiveNoImprove, the structural-direction ledger, and a lightweight
// attemptsHistory from disk so a resumed pass truly continues the search
// instead of restarting it -- and so final winner selection sees EVERY
// verified node of the whole run, not just this pass's. Epoch-tagged: the
// reconstruction must read LIVE disk state on every resume.
const resumeState = await agent(
  `Read-only run-state reconstruction for the driver (this run has ${nodeCounter} existing nodes on disk, so it `
  + `is either a resumed pass or a fresh run with an empty tree -- handle both).${EPOCH_TAG}\n`
  + `Do NOT modify any node file, do NOT create nodes, do NOT run any build.\n`
  + `(1) Walk ${MEMORY_DIR}/nodes/*.json in ascending integer id order. SKIP any node whose JSON has no "impl" `
  + `section (a design-only stub from a crashed mid-attempt pass -- treat it as non-existent everywhere). For `
  + `each remaining node, apply the driver's cost accounting exactly: a node with an impl.build.loop_back.requested=true `
  + `and no verify section costs 0 and counts as one non-improving attempt; a node with a verify section costs `
  + `(verify.correctness.checked === false) ? 0 : (verify.correctness.passed ? 1.0 : 0.5) * (design.direction_class === "macro" ? 2 : 1), `
  + `and its consecutive_no_improve update is 0 when verify.accepted === true, else +1 (0-cost attempts also +1). `
  + `Sum costs into budget_used and the counter updates (in id order) into consecutive_no_improve.\n`
  + `Counter rule precisely: START consecutive_no_improve at 0, then process surviving nodes in ascending id order ONLY `
  + `(node 0 and any other node without an impl section are skipped from this walk entirely -- do not count them as attempts, `
  + `even if they have a verify section). For each surviving node: accepted === true -> set consecutive_no_improve = 0; `
  + `otherwise consecutive_no_improve = consecutive_no_improve + 1. (Live-loop reference: node1 accepted, node2 not, node3 `
  + `accepted, nodes 4-9 not -> final value 6 for a tree of nodes 0-9.)\n`
  + `(2) Report ledger = the JSON array in ${MEMORY_DIR}/ledger.json if that file exists and parses, else [].\n`
  + `(3) Report history = one entry per surviving node WITH a verify section: node_id, correctness_passed, accepted, `
  + `verified, speedup_over_baseline, optimized_ms, ult_path (all read from the FLAT verify section: verify.correctness.passed, `
  + `verify.accepted, verify.verified, verify.perf.speedup_over_baseline, verify.perf.optimized_ms, verify.ult_path).\n`
  + `(4) Report best_prior_node = the FULL {node_id, design, impl, verify} sections of the single verified node with `
  + `the highest verify.perf.speedup_over_baseline (null if no verified node exists). Include impl's kernel_source_path `
  + `(the kernel_slot.cpp on disk) and read that file when you need the candidate source -- the structured-output `
  + `kernel_source.content may be omitted for large candidates, the file never is.\n`
  + `(5) Contract fingerprint: if ${MEMORY_DIR}/input_contract_fingerprint.json exists, read its "fingerprint" string `
  + `and set contract_fingerprint_mismatch = (it !== "${CONTRACT_FINGERPRINT}"). If it does NOT exist, create it by `
  + `writing {"fingerprint": "${CONTRACT_FINGERPRINT}"} into ${MEMORY_DIR}/input_contract_fingerprint.json (create the `
  + `directory if needed) and set contract_fingerprint_mismatch = false.\n`
  + `(6) Report baseline_latency_ms = node 0's verify.perf.optimized_ms (null if node 0 is missing or lacks that `
  + `field). Node 0 is the baseline root recorded by the ORIGINAL run's benchmark_agent -- the driver pins every `
  + `later pass's baseline to this value.${EXEC_NOTE}${GPU_LOCK_NOTE}`,
  { schema: compactSchema(RESUME_STATE_SCHEMA), label: 'resume_state_scan', phase: 'Director' },
);
if (resumeState && resumeState.contract_fingerprint_mismatch === true) {
  throw new Error(
    `input_contract fingerprint mismatch: this resumed pass was handed a different Input Contract than the one `
    + `this run started with (stored fingerprint in ${MEMORY_DIR}/input_contract_fingerprint.json). Every prior `
    + `node's speedup_over_baseline is anchored to the ORIGINAL reproduced baseline -- resume with the same `
    + `input_contract, or start a fresh run_id.`,
  );
}

// Lite-mode resolution (workflow/user_discipline.md "Rule 11"). Lite applies
// only to the FIRST pass of a run, and only when the caller did not set
// budget.attempts. A pass counts as a resume when ANY of these holds:
// resume_epoch is set (Rule 3 makes that mandatory on every resume), the
// epoch-tagged node scan found attempt nodes on disk, or the reconstructed
// budget is non-zero. A resumed pass runs in full mode and re-accounts every
// prior node at full-mode cost (macro = 2x) via resume_state_scan -- lite
// nodes are never re-costed at the lite rate.
const IS_RESUME = RESUME_EPOCH !== ''
  || nodeCounter > 0
  || !!(resumeState && typeof resumeState.budget_used === 'number' && resumeState.budget_used > 0);
const LITE = LITE_REQUESTED && !BUDGET_EXPLICIT && !IS_RESUME;
// `let`, not `const`: the caller may change the budget mid-run through
// <RUN_DIR>/control.json (readCallerControl below, user_discipline.md Rule 16).
let MAX_ATTEMPTS = BUDGET_EXPLICIT ? INPUT_CONTRACT.meta.budget.attempts : (LITE ? LITE_MAX_ATTEMPTS : FULL_MAX_ATTEMPTS);
const IMPL_INTERNAL_BUDGET = LITE ? LITE_IMPL_INTERNAL_BUDGET : FULL_IMPL_INTERNAL_BUDGET;
// Macro attempts cost 2x in full mode; in lite mode 1x, so a lite budget of 2
// always means two real attempts instead of one macro attempt consuming it all.
const MACRO_COST = LITE ? 1 : 2;
const RUN_MODE = {
  lite: LITE,
  lite_requested: LITE_REQUESTED,
  disabled_reason: !LITE_REQUESTED ? null
    : (BUDGET_EXPLICIT ? `budget.attempts=${INPUT_CONTRACT.meta.budget.attempts} was set explicitly -- an explicit budget turns lite mode off`
      : (IS_RESUME ? 'this pass is a resume -- lite mode applies to the first pass of a run only' : null)),
  max_budget: MAX_ATTEMPTS,
  impl_internal_budget: IMPL_INTERNAL_BUDGET,
  macro_cost: MACRO_COST,
};
if (LITE_REQUESTED && !LITE) {
  log(`WARNING: lite_mode was requested but is OFF for this pass: ${RUN_MODE.disabled_reason}. Running in full mode (max_budget=${MAX_ATTEMPTS}, impl_internal_budget=${IMPL_INTERNAL_BUDGET}).`);
} else if (LITE) {
  log(`lite mode ON: max_budget=${MAX_ATTEMPTS}, impl_internal_budget=${IMPL_INTERNAL_BUDGET}, macro_cost=${MACRO_COST}x`);
}

let budgetUsed = (resumeState && typeof resumeState.budget_used === 'number') ? resumeState.budget_used : 0;
// Early-exit lock: 3 consecutive functionally-incorrect attempts AND no
// correct attempt ever in the run -> the tree is dead (every candidate
// fails the golden-ULT correctness gate), halt with a final report instead
// of burning the remaining budget. Reset by any correctness-passed attempt.
let consecutive_incorrect = (resumeState && typeof resumeState.consecutive_incorrect === 'number') ? resumeState.consecutive_incorrect : 0;
let had_any_correct = !!(resumeState && resumeState.had_any_correct);
let MAX_NODE_CREATIONS = nodeCounter + MAX_ATTEMPTS * 5;
// Lightweight reconstructed entries stand in for prior passes' nodes in
// winner/best-partial selection and ledger-anchor stats; design/impl are null
// stubs (never needed again -- Tier-1 env-drift reads base_recheck, not
// attemptsHistory). The single best prior node carries its full data via
// bestPriorNodeFull (below) in case it wins integration.
const attemptsHistory = (resumeState && Array.isArray(resumeState.history) ? resumeState.history : [])
  .map((h) => ({
    node_id: h.node_id,
    design: null,
    impl: null,
    verify: {
      envelope_version: '1.0', agent: 'verify_agent', run_id: RUN_ID, step: 0, description: '',
      meta: {
        correctness: { checked: true, passed: h.correctness_passed },
        perf: { optimized_ms: h.optimized_ms, speedup_over_baseline: h.speedup_over_baseline },
        accepted: h.accepted,
        verified: h.verified,
        ult_path: h.ult_path || undefined,
      },
    },
  }));
const bestPriorNodeFull = (resumeState && resumeState.best_prior_node) || null;

const check = await runStep(
  'director_agent',
  'Validate the Input Contract, benchmark the declared hardware, and classify meta.pipeline.type into the pipeline_type enum (LAIATH | pytorch). This is the ONLY gate before pipeline-knowledge agents run.',
  INPUT_CONTRACT.meta,
  INPUT_CHECK_SCHEMA,
  // Keyed on the contract (requested && no explicit budget), NOT on this pass's
  // resolved LITE, so the Director prompt is identical across passes of the
  // same run and a resume can replay it from cache. A contract without
  // lite_mode gets exactly the prompt it always got (null extras).
  (LITE_REQUESTED && !BUDGET_EXPLICIT) ? { lite_mode_requested: true } : null,
  'Director',
);
CLOCK_STATE.lock = (check.meta.hw_benchmark && check.meta.hw_benchmark.freq_lock) || null;
// Profiler availability (director_agent.md step 2.8, KO issue #23). The probe
// runs after sourcing the build's oneAPI env and does real collections on a
// probe exe; its result goes to benchmark / design / verify and into the final
// result, so a run that is not fully profiled is visible as such. Three levels:
//   full      per-kernel counters work (VTune gpu-hotspots overview, or vtune-lite -q)
//   stall_asm no counters, but stall sampling and/or ocloc asm work -- verify
//             must still collect them for every accepted node
//   none      nothing works -- the only level where designed_without_measurement is legal
// Never a refusal, except under the caller's opt-in
// optimization_strategy.require_profiler (which needs full, as before).
const PROFILER_TOOLS = check.meta.profiler_tools || { probed: false, reason: 'director_agent returned no profiler_tools' };
function deriveProfilerLevel(t) {
  if (!t || !t.probed) return 'none';
  const v = t.vtune || {};
  const l = t.vtune_lite || {};
  if (v.gpu_collection_ok === true || l.metrics_ok === true) return 'full';
  if (v.stall_sampling_ok === true || l.stall_ok === true || t.asm_ok === true) return 'stall_asm';
  // An older director result carries only gpu_collection_ok: no counters => none,
  // unless the director stated a level itself.
  return (t.level === 'stall_asm') ? 'stall_asm' : 'none';
}
const PROFILER_LEVEL = deriveProfilerLevel(PROFILER_TOOLS);
const REQUIRE_PROFILER = !!(INPUT_CONTRACT.meta.optimization_strategy && INPUT_CONTRACT.meta.optimization_strategy.require_profiler === true);
if (PROFILER_TOOLS.level && PROFILER_TOOLS.level !== PROFILER_LEVEL) {
  log(`profiler level: director said ${PROFILER_TOOLS.level}, the probe booleans say ${PROFILER_LEVEL} -- using ${PROFILER_LEVEL}`);
}
function profilerToolsReason() {
  const v = PROFILER_TOOLS.vtune;
  if (!PROFILER_TOOLS.probed) return `profilers not probed: ${PROFILER_TOOLS.reason || '(no reason given)'}`;
  if (!v || !v.available) return `VTune not available after ${PROFILER_TOOLS.env_setup || 'the oneAPI env setup'}: ${(v && v.reason) || '(no reason given)'}`;
  return `VTune ${v.version || ''} is installed but its GPU counter collection failed on the probe exe: ${v.reason || '(no reason given)'}`;
}
// The standard fixes (intel-gpu-vtune-profiling SKILL.md, tools/profiler_preflight.sh).
// Most need a user with sudo or docker rights before the run; KO never applies them.
const STANDARD_PROFILER_FIXES = [
  { item: 'preflight', missing: 'what exactly is missing on the execution host', fix: 'bash tools/profiler_preflight.sh --collect tools/bw_probe/bw_probe.exe --result-dir <dir> (read-only except <dir>; prints OK / MISSING + the command per item)', needs: 'none' },
  { item: 'observation_paranoid', missing: 'GPU observation stream (per-kernel counters)', fix: 'sudo sysctl -w dev.xe.observation_paranoid=0 (resets on reboot; i915: dev.i915.perf_stream_paranoid=0)', needs: 'sudo' },
  { item: 'metrics_libraries', missing: 'libigdmd.so (intel-metrics-discovery) / libdrm.so.2 -- VTune: "neither libigdmd.so nor libmd.so was found"', fix: 'install intel-metrics-discovery and libdrm2 in the host or container image (sudo apt-get install ./intel-metrics-discovery*.deb libdrm2; .deb from the kobuk-team/intel-graphics PPA); vtune-lite also needs intel-metrics-library', needs: 'sudo' },
  { item: 'target_gpu', missing: 'a single target adapter on a host with an iGPU or several GPUs', fix: 'add -knob target-gpu=<dGPU, e.g. 0:23:0.0 as listed by vtune -help collect gpu-hotspots> to every gpu-hotspots collection', needs: 'agent' },
  { item: 'container_privilege', missing: 'observation access inside the container (some metric sets)', fix: 'run only the profiled process privileged: docker exec --privileged <container> <cmd>; or recreate the container with --privileged, or --cap-add PERFMON --device /dev/dri', needs: 'docker' },
  { item: 'vtune_lite', missing: 'vtune-lite as the alternative when VTune counters fail', fix: 'build it (no sudo): https://github.com/intel/vtune-lite, cmake -DCMAKE_BUILD_TYPE=Release -DBUILD_WITH_MPI=0 -S src -B build && cmake --build build -j4', needs: 'agent' },
  { item: 'ptrace_scope', missing: 'only if the stall pass still fails after the items above', fix: 'sudo sysctl -w kernel.yama.ptrace_scope=0 (probably not needed: VTune launches the app)', needs: 'sudo' },
];
{
  const fromDirector = Array.isArray(PROFILER_TOOLS.profiler_warnings) ? PROFILER_TOOLS.profiler_warnings : [];
  const seen = new Set(fromDirector.map((w) => w.item));
  RUN_CHECKS.profiler_level = PROFILER_LEVEL;
  RUN_CHECKS.profiler_warnings = PROFILER_LEVEL === 'full'
    ? fromDirector
    : fromDirector.concat(STANDARD_PROFILER_FIXES.filter((w) => !seen.has(w.item)));
  RUN_CHECKS.clock_locked = !!(check.meta.hw_benchmark && check.meta.hw_benchmark.freq_lock && check.meta.hw_benchmark.freq_lock.locked === true);
}
// The clock lock decides the noise gate (verify_agent.md "Noise gate").
const CLOCK_LOCKED = RUN_CHECKS.clock_locked;
if (PROFILER_LEVEL !== 'full') {
  log(`WARNING: profiler_level=${PROFILER_LEVEL} -- ${profilerToolsReason()}. ${PROFILER_LEVEL === 'stall_asm' ? 'verify collects stall sampling + asm for every accepted node; no per-kernel counters' : 'no profile at all: design works from the roofline and timings only'}. The final result carries profiler_warnings; the caller must report them (section "${PROFILING_REPORT_SECTION}").`);
}
if (!CLOCK_LOCKED) {
  log('clock not locked: verify runs the interleaved A/B noise gate on every node it would accept');
}
if (check.meta.verdict === 'refuse') {
  log(`director_agent refused: ${check.meta.refusal_reason}`);
  await restoreClock();
  return { final_status: 'refused', input_check: check, run_mode: RUN_MODE, freq_restored: CLOCK_STATE.restored, ...profilingFields() };
}
if (REQUIRE_PROFILER && PROFILER_LEVEL !== 'full') {
  log(`optimization_strategy.require_profiler=true and no per-kernel GPU counters work (profiler_level=${PROFILER_LEVEL}) -- stopping before the baseline (no attempt budget spent)`);
  await restoreClock();
  return {
    final_status: 'stopped_profiler_unavailable',
    ...profilingFields(),
    profiler_tools: PROFILER_TOOLS,
    reason: profilerToolsReason(),
    caller_action: 'Make a per-kernel GPU counter collection work on the execution host (see profiler_warnings: dev.xe.observation_paranoid=0, intel-metrics-discovery + libdrm in the image, -knob target-gpu on a multi-adapter host, docker exec --privileged), or drop require_profiler to run at the available level.',
    input_check: check,
    run_mode: RUN_MODE,
    freq_restored: CLOCK_STATE.restored,
  };
}
// Run-level profiling flag for every result after the director: over the
// correctness-passing verify results of this pass that carry a
// hw_profile_status ('skipped' excluded), full = all collected, none = none,
// partial otherwise. Prior-pass nodes reconstructed on resume carry no status
// and are not counted. Every result also carries the measurement-trust record
// (RUN_CHECKS): profiler_level + profiler_warnings + the report duty of the
// calling pipeline, the golden-ULT cache state, in-tree A/B results,
// noise-bound nodes and boundary-case warnings.
function profilingFields() {
  const considered = attemptsHistory.filter((a) => a.verify && a.verify.meta && a.verify.meta.correctness
    && a.verify.meta.correctness.passed && a.verify.meta.hw_profile_status && a.verify.meta.hw_profile_status !== 'skipped');
  const collected = considered.filter((a) => a.verify.meta.hw_profile_status === 'collected').length;
  const level = (considered.length && collected === considered.length) ? 'full' : (collected ? 'partial' : 'none');
  const pLevel = RUN_CHECKS.profiler_level || 'none';
  // Nodes to re-profile once the missing items are fixed: correct nodes without a
  // profile at the full level (accepted ones first).
  const reprofile = attemptsHistory
    .filter((a) => a.verify && a.verify.meta && a.verify.meta.correctness && a.verify.meta.correctness.passed
      && !(a.verify.meta.hw_profile_status === 'collected' && pLevel === 'full'))
    .sort((a, b) => (b.verify.meta.accepted === true) - (a.verify.meta.accepted === true))
    .map((a) => a.node_id);
  const needReport = pLevel !== 'full' || (RUN_CHECKS.profiler_warnings || []).length > 0 || level !== 'full';
  return {
    profiling: level,
    profiling_detail: {
      nodes_considered: considered.length,
      nodes_profiled: collected,
      not_profiled: considered.filter((a) => a.verify.meta.hw_profile_status !== 'collected')
        .map((a) => ({ node_id: a.node_id, status: a.verify.meta.hw_profile_status, reason: a.verify.meta.hw_profile_reason || '' })),
      required_profile_missing: RUN_CHECKS.required_profile_missing,
      design_profile_violations: RUN_CHECKS.design_profile_violations,
      profiler_tools: PROFILER_TOOLS,
    },
    profiler_level: pLevel,
    profiler_warnings: RUN_CHECKS.profiler_warnings,
    profiling_report_required: needReport ? {
      section: PROFILING_REPORT_SECTION,
      rule: 'The calling pipeline MUST end its optimisation report with this section (user_discipline.md Rule 15): (1) the level this run used and which conclusions are therefore inferred, not measured; (2) the commands the user must run (sudo sysctl / package installs, docker run or exec flags); (3) the nodes to re-profile or re-run once that is done.',
      level_used: pLevel,
      inferred_conclusions: pLevel === 'full'
        ? (level === 'full' ? [] : ['nodes listed in profiling_detail.not_profiled have no measured profile'])
        : (pLevel === 'stall_asm'
          ? ['memory-bound / compute-bound and every roofline_pct are derived from timings, not confirmed by DRAM / L3 counters', 'cache coldness of the golden ULT is not confirmed by an L3 hit-rate counter']
          : ['every bottleneck statement (memory-bound, stalls, occupancy) and every roofline_pct are inferred from timings only; no stall or asm evidence']),
      user_commands: RUN_CHECKS.profiler_warnings.filter((w) => w.needs === 'sudo' || w.needs === 'docker').map((w) => w.fix),
      nodes_to_reprofile: reprofile,
    } : null,
    clock_locked: RUN_CHECKS.clock_locked,
    cache_state: RUN_CHECKS.cache_state,
    cache_warnings: RUN_CHECKS.cache_warnings,
    in_tree_ab: RUN_CHECKS.in_tree_ab,
    noise_bound_nodes: RUN_CHECKS.noise_bound_nodes,
    boundary_case_warnings: RUN_CHECKS.boundary_case_warnings,
  };
}
// Advisory lite-mode applicability (never a refusal -- the caller opted in).
// Surfaced only while lite is actually ON for this pass.
if (LITE && check.meta.lite_mode_fit) {
  RUN_MODE.lite_mode_fit = check.meta.lite_mode_fit;
  if (check.meta.lite_mode_fit.simple === false) {
    log(`WARNING (lite mode): ${check.meta.lite_mode_fit.warning || 'this kernel is not in the "simple" roofline class (dominance_ratio < 100) -- lite mode will likely not reach the target; consider a full-mode run'}`);
  }
}
const PIPELINE_TYPE = check.meta.pipeline_type;

// Module / TP facts design_agent decides fusion from (design_agent.md "Module
// contracts, fusion_scope and TP"). Built once here from the contract and the
// director's advisory mega_candidate; the benchmark's per-stage breakdown is
// added after the Benchmark phase. fusion_scope 'mega'/'one_kernel'/'keep_stages'
// is enforced deterministically after every verify (see below), not left to
// agent judgment.
const KMETA = INPUT_CONTRACT.meta.kernel || {};
// kernel.mega / kernel.mono / fusion_scope 'mega' are one requirement
// (user_discipline.md Rule 13): a megakernel design of at most
// kernel.max_kernels_per_call (default 8, at most 8) launches per call per
// rank, all queues counted. 'one_kernel' is the strict form (exactly 1).
// director refuses a contract that contradicts mega/mono with another scope.
const MEGA_REQUESTED = KMETA.mega === true || KMETA.mono === true;
const FUSION_SCOPE = KMETA.fusion_scope || (MEGA_REQUESTED ? 'mega' : 'free');
const MEGA_MAX_KERNELS = 8;
// Launch limit per call per rank that the driver checks (null = no count limit).
const MAX_KERNELS_PER_CALL = FUSION_SCOPE === 'one_kernel' ? 1
  : FUSION_SCOPE === 'mega'
    ? Math.min(MEGA_MAX_KERNELS, Math.max(1, Number.isInteger(KMETA.max_kernels_per_call) ? KMETA.max_kernels_per_call : MEGA_MAX_KERNELS))
    : null;
const MODULE_PLAN = {
  fusion_scope: FUSION_SCOPE,
  max_kernels_per_call: MAX_KERNELS_PER_CALL,
  stages: Array.isArray(KMETA.stages) ? KMETA.stages : null,
  mega_candidate: check.meta.mega_candidate || null,
  tp: (INPUT_CONTRACT.meta.platform && INPUT_CONTRACT.meta.platform.tp) || null,
  baseline_stages: null,
};
// Megakernel / monokernel run: the caller asked for a megakernel (or one
// kernel) over a module of several stages, or director flagged the module as
// a mega candidate.
MEGA_MODE = MEGA_REQUESTED
  || ((FUSION_SCOPE === 'one_kernel' || FUSION_SCOPE === 'mega') && Array.isArray(KMETA.stages) && KMETA.stages.length >= 2)
  || !!(MODULE_PLAN.mega_candidate && MODULE_PLAN.mega_candidate.flag === true);
MODULE_PLAN.mega_requested = MEGA_REQUESTED;
MODULE_PLAN.mega_mode = MEGA_MODE;
const CAPTURE_SAFE = KMETA.capture_safe === true;
MODULE_PLAN.capture_safe = CAPTURE_SAFE;
if (MEGA_MODE) log('MEGA_MODE: impl_agent runs on opus for this run');
// Start kernel contract shape (deterministic backstop to director 1.7): it is
// a module-only field and needs baseline.kind 'existing_kernel'.
if (START_KERNEL) {
  const bk = (INPUT_CONTRACT.meta.baseline || {}).kind;
  const why = !Array.isArray(KMETA.stages) ? 'baseline.start_kernel is for module contracts (kernel.stages); a single kernel puts its start source in baseline.source_path'
    : (bk !== 'existing_kernel' ? `baseline.start_kernel needs baseline.kind 'existing_kernel' (got '${bk}'): the start kernel is the kernel to beat` : null);
  if (why) {
    log(`refused: ${why}`);
    await restoreClock();
    return { final_status: 'refused', input_check: { ...check, meta: { ...check.meta, verdict: 'refuse', refusal_reason: why } }, run_mode: RUN_MODE, freq_restored: CLOCK_STATE.restored };
  }
}

// ===========================================================================
// PHASE: Benchmark
// ===========================================================================
phase('Benchmark');
const reproduced = await runStep(
  'benchmark_agent',
  `Reproduce the baseline (or fallback slow path) end-to-end via the target pipeline (pipeline_type=${PIPELINE_TYPE}), using the Input Contract's .bin buffers as real data. This latency becomes the ORIGINAL baseline every Design Loop attempt is compared against -- it is never recomputed later.${SUPPORT_CASES.length ? ` The contract has support_cases (${SUPPORT_CASE_NAMES.join(', ')}): the top-level shape is the focus; also freeze one golden ULT per case under <RUN_DIR>/ult_cases/<name>/ with its references, gate the baseline there where it runs and time it where you can (benchmark_agent.md "Support shape cases"), reported in perf.support_cases.` : ''}${START_KERNEL ? ` The contract has baseline.start_kernel (${START_KERNEL.source_path}): THE START KERNEL IS THE COMPARISON OBJECT (benchmark_agent.md "Start kernel"). Run the stage chain as usual for chain_check and report its latency as perf.chain_latency_ms (+ chain_timing_kind); then build the start kernel slot into the golden ULT, gate it against the references and time it at the canonical count: perf.latency_ms = its latency, latency_source 'existing_kernel', timing_kind 'golden_ult', perf.start_kernel.measured=true, and node 0 is the start kernel. If it cannot run on this contract as is, report perf.start_kernel {measured:false, needs_port:true, reason} and keep latency_ms the chain's.` : ''} Every shared golden-ULT input (>= 4 x L3 or sweep:false) must have its touched slice cold per call or a justification: compute the bytes one call actually reads, pass them to gen_ult_config.py (--touched), make the slice cold with per-copy variants or --l3-flush when they are below 4 x L3, and report perf.cache_state (benchmark_agent.md "Shared inputs: the touched slice must be cold"; the same flags for every support / boundary case). profiler_level=${PROFILER_LEVEL}: ${PROFILER_LEVEL === 'none' ? 'no baseline profile.' : 'profile node 0 at that level when the baseline is a SYCL kernel in the golden ULT (benchmark_agent.md "Baseline profile (node 0)").'}`,
  INPUT_CONTRACT.meta, INPUT_REPRODUCTION_SCHEMA, { pipeline_type: PIPELINE_TYPE, profiler_level: PROFILER_LEVEL, profiler_tools: PROFILER_TOOLS }, 'Benchmark',
);

if (reproduced && reproduced.meta && reproduced.meta.perf) {
  const bp = reproduced.meta.perf;
  MODULE_PLAN.baseline_stages = bp.stages ? {
    latency_ms: bp.latency_ms, latency_source: bp.latency_source || null, stages: bp.stages,
    gap_ms: (typeof bp.gap_ms === 'number') ? bp.gap_ms : null, kernels_per_call: bp.kernels_per_call || null,
    tp: bp.tp || null,
  } : null;
}

// Baseline self-gate: when the baseline kernel is already SYCL/SYCL-ESIMD
// (baseline_kind = existing_kernel), benchmark_agent runs it through the
// golden ULT and gates it with the SAME ult_compare.h mechanism candidates
// are gated with. A baseline that fails its own correctness gate poisons
// every downstream comparison -- the task is REJECTED outright with a
// failure report instead of entering the Design Loop.
// Reference provenance (deterministic): a reference dumped from the
// production chain is allowed only for a megakernel / monokernel run, and
// only with a passing independent cross-check (the chain is then both the
// reference and the baseline, so its own bugs would count as correct).
{
  const bl = INPUT_CONTRACT.meta.baseline || {};
  if (bl.ref_source === 'stage_chain_dump' && reproduced && reproduced.meta && reproduced.meta.rejected !== true) {
    const rp = (reproduced.meta.perf || {}).ref_provenance;
    let why = null;
    if (!MEGA_MODE) why = "baseline.ref_source='stage_chain_dump' is allowed only for a megakernel/monokernel module (fusion_scope 'mega' or 'one_kernel' with stages, or director's mega_candidate)";
    else if (!rp || !rp.crosscheck) why = 'stage_chain_dump reference without ref_provenance.crosscheck';
    else if (rp.crosscheck.passed !== true) why = `stage_chain_dump reference failed the independent cross-check (${rp.crosscheck.evidence || rp.crosscheck.scope})`;
    if (why) { reproduced.meta.rejected = true; reproduced.meta.rejection_reason = why; }
  }
}
// Stage-chain baseline check (deterministic): a module measured on its
// existing kernel chain must show that chain's outputs match the references
// (benchmark_agent.md "Module contracts -- the chain is the baseline").
{
  const bp = (reproduced && reproduced.meta && reproduced.meta.perf) || {};
  if (bp.latency_source === 'stage_chain' && reproduced.meta.rejected !== true) {
    const cc = bp.chain_check;
    const tk = bp.timing_kind;
    if (!['golden_ult', 'graph_replay', 'device_kernel_sum'].includes(tk)) {
      reproduced.meta.rejected = true;
      reproduced.meta.rejection_reason = tk === 'eager_wall'
        ? 'stage_chain baseline timed as eager_wall: eager Python/framework dispatch inflates the baseline and every speedup against it -- time the chain by graph replay, the golden ULT or a profiler kernel sum (benchmark_agent.md, Module contracts step 2)'
        : 'stage_chain baseline without perf.timing_kind: the driver cannot tell whether latency_ms includes eager dispatch';
    } else if (!cc || cc.passed !== true) {
      reproduced.meta.rejected = true;
      reproduced.meta.rejection_reason = cc
        ? `stage_chain outputs disagree with the reference (${cc.evidence || 'chain_check.passed=false'}) -- the reference, the shards or the chain is wrong`
        : 'stage_chain baseline without a chain_check: the chain outputs were never compared with the reference';
    }
  }
}
// Start-kernel baseline check (deterministic, start-kernel runs only): the
// start kernel is the comparison object, so it must have been measured in the
// golden ULT and passed the correctness gate (or be declared as needing a
// port, with a reason); the chain stays the correctness oracle.
if (START_KERNEL && reproduced && reproduced.meta && reproduced.meta.rejected !== true) {
  const bp = reproduced.meta.perf || {};
  const bl = INPUT_CONTRACT.meta.baseline || {};
  const sk = bp.start_kernel;
  let why = null;
  if (bl.stage_chain && bp.latency_source !== 'stage_chain' && (!bp.chain_check || bp.chain_check.passed !== true)) {
    why = bp.chain_check
      ? `stage_chain outputs disagree with the reference (${bp.chain_check.evidence || 'chain_check.passed=false'}) -- the reference, the shards or the chain is wrong`
      : 'stage_chain declared but no chain_check reported: the chain outputs were never compared with the reference';
  } else if (!sk) {
    why = 'baseline.start_kernel declared but benchmark_agent reported no perf.start_kernel';
  } else if (sk.measured === true) {
    if (sk.correctness_passed !== true) why = `the start kernel fails the golden-ULT correctness gate on this contract (${sk.evidence || 'correctness_passed!=true'})`;
    else if (bp.latency_source !== 'existing_kernel' || bp.timing_kind !== 'golden_ult' || !(typeof bp.latency_ms === 'number' && bp.latency_ms > 0)) {
      why = "start kernel measured, but perf.latency_ms is not its golden-ULT latency (need latency_source 'existing_kernel', timing_kind 'golden_ult', latency_ms > 0)";
    } else {
      START_STATE.mode = 'measured';
      START_STATE.latency_ms = bp.latency_ms;
    }
  } else if (sk.needs_port === true && sk.reason) {
    if (!(typeof bp.latency_ms === 'number' && bp.latency_ms > 0)) why = 'start kernel needs a port, but the chain/reference latency_ms is missing';
    else START_STATE.mode = 'port_pending';
  } else {
    why = 'perf.start_kernel: neither measured=true nor needs_port=true with a reason';
  }
  if (why) {
    reproduced.meta.rejected = true;
    reproduced.meta.rejection_reason = why;
  } else if (START_STATE.mode === 'measured') {
    if (typeof bp.chain_latency_ms === 'number' && bp.chain_latency_ms > 0 && VALID_TIMING_KINDS.includes(bp.chain_timing_kind)) START_STATE.chain_ms = bp.chain_latency_ms;
    else if (bl.stage_chain) log(`start kernel: chain latency not usable (chain_latency_ms=${bp.chain_latency_ms}, chain_timing_kind=${bp.chain_timing_kind}) -- speedup_over_chain not reported`);
    log(`start kernel measured: ${START_STATE.latency_ms} ms is the reference${START_STATE.chain_ms ? ` (stage chain ${START_STATE.chain_ms} ms, start = ${(START_STATE.chain_ms / START_STATE.latency_ms).toFixed(3)}x over the chain)` : ''}`);
  } else {
    if (bp.latency_source === 'stage_chain') START_STATE.chain_ms = bp.latency_ms;
    log(`start kernel needs a port (${sk.reason}): node 1 is the driver-forced port; its verified latency becomes the reference`);
  }
}
// Support shape cases (deterministic): every case must come with its function
// (frozen case ULT + references, and the baseline agreeing with them where it
// runs). The baseline latency is optional; an unusable one is dropped.
const SUPPORT_BASELINE_MS = {};
if (SUPPORT_CASES.length && reproduced && reproduced.meta && reproduced.meta.rejected !== true) {
  const got = ((reproduced.meta.perf || {}).support_cases) || [];
  const byName = Object.fromEntries(got.map((c) => [c.name, c]));
  const probs = [];
  const noBase = [];
  for (const n of SUPPORT_CASE_NAMES) {
    const c = byName[n];
    if (!c) { probs.push(`${n}: not reported`); continue; }
    if (c.reference_ok !== true) probs.push(`${n}: references / case ULT not usable (${c.evidence || 'reference_ok!=true'})`);
    if (c.correctness_passed === false) probs.push(`${n}: baseline outputs disagree with this case's references (${c.evidence || 'correctness_passed=false'})`);
    if (typeof c.latency_ms === 'number' && c.latency_ms > 0 && ['golden_ult', 'graph_replay', 'device_kernel_sum'].includes(c.timing_kind)) SUPPORT_BASELINE_MS[n] = c.latency_ms;
    else noBase.push(n);
  }
  if (probs.length) {
    reproduced.meta.rejected = true;
    reproduced.meta.rejection_reason = `support_cases function incomplete: ${probs.join('; ')}`;
  } else {
    log(`support_cases: baselines ${Object.entries(SUPPORT_BASELINE_MS).map(([n, v]) => `${n}=${v}ms`).join(', ') || '(none)'}${noBase.length ? `; no baseline (correctness only): ${noBase.join(', ')}` : ''}`);
  }
}
// Golden-ULT cache state (deterministic, benchmark_agent.md "Shared inputs: the
// touched slice must be cold"): a shared input whose touched slice stays warm or
// unknown, without a justification, makes every latency of this run (baseline
// and nodes) cache-inflated -- reject before the Design Loop. A justified warm
// slice is a warning carried into the result and report.html.
if (reproduced && reproduced.meta && reproduced.meta.rejected !== true) {
  const cs = (reproduced.meta.perf || {}).cache_state || null;
  RUN_CHECKS.cache_state = cs;
  const forced = ((INPUT_CONTRACT.meta.io_buffers || {}).input_bins || []).filter((e) => e && e.sweep === false).map((e) => e.name);
  const probs = [];
  if (!cs) {
    if (forced.length) RUN_CHECKS.cache_warnings.push(`no perf.cache_state reported although ${forced.join(', ')} ${forced.length > 1 ? 'are' : 'is'} sweep:false -- the touched-slice state of the golden ULT is unknown`);
  } else {
    for (const si of (Array.isArray(cs.shared_inputs) ? cs.shared_inputs : [])) {
      if (si.status === 'cold') continue;
      const what = `shared input ${si.name}: touched ${typeof si.touched_bytes_per_call === 'number' ? si.touched_bytes_per_call + ' B' : 'unknown'} per call, status ${si.status}`;
      if (si.justification) RUN_CHECKS.cache_warnings.push(`${what} -- justified: ${si.justification}`);
      else probs.push(what);
    }
  }
  if (probs.length) {
    reproduced.meta.rejected = true;
    reproduced.meta.rejection_reason = `golden ULT measures a warm touched slice (cache-inflated latencies): ${probs.join('; ')}. Make it cold (per-copy variants or --l3-flush) or state a sweep_justification (benchmark_agent.md "Shared inputs: the touched slice must be cold").`;
  } else if (RUN_CHECKS.cache_warnings.length) {
    log(`cache state WARNING: ${RUN_CHECKS.cache_warnings.join('; ')}`);
  } else if (cs) {
    log(`cache state: every shared input cold (${(cs.shared_inputs || []).map((x) => `${x.name} via ${x.cold_method}`).join(', ') || 'no shared input'})`);
  }
}
// Boundary cases (benchmark_agent.md "Boundary cases"): auto-generated edges of
// the serving range / dispatch thresholds. Function-checked like support cases,
// but a broken one is dropped with a warning (they are extras, not contract
// terms); gated only for nodes whose design changes the grid geometry.
const BOUNDARY_BASELINE_MS = {};
const BOUNDARY_CASE_NAMES = [];
if (reproduced && reproduced.meta && reproduced.meta.rejected !== true) {
  for (const c of (((reproduced.meta.perf || {}).boundary_cases) || [])) {
    if (!c || typeof c.name !== 'string') continue;
    if (c.reference_ok !== true || c.correctness_passed === false) {
      RUN_CHECKS.boundary_case_warnings.push(`boundary case ${c.name} dropped: ${c.evidence || (c.reference_ok !== true ? 'reference not usable' : 'baseline disagrees with the reference')}`);
      continue;
    }
    BOUNDARY_CASE_NAMES.push(c.name);
    if (typeof c.latency_ms === 'number' && c.latency_ms > 0 && VALID_TIMING_KINDS.includes(c.timing_kind)) BOUNDARY_BASELINE_MS[c.name] = c.latency_ms;
  }
  if (BOUNDARY_CASE_NAMES.length) log(`boundary cases: ${BOUNDARY_CASE_NAMES.map((n) => `${n}${typeof BOUNDARY_BASELINE_MS[n] === 'number' ? `=${BOUNDARY_BASELINE_MS[n]}ms` : ' (no baseline)'}`).join(', ')}`);
}
// Node 0 profile (benchmark_agent.md "Baseline profile (node 0)"): design may
// write designed_without_measurement on base 0 only when this is not collected.
const BASELINE_PROFILED = !!(reproduced && reproduced.meta && reproduced.meta.perf && reproduced.meta.perf.baseline_hw_profile_status === 'collected');
if (reproduced.meta.rejected === true) {
  const reason = reproduced.meta.rejection_reason || 'baseline kernel failed the golden ULT correctness gate';
  log(`BASELINE REJECTED: ${reason}`);
  await generateReport(null);
  return {
    final_status: 'rejected_baseline_incorrect',
    ...profilingFields(),
    rejection_reason: reason,
    baseline_correctness: reproduced.meta.baseline_correctness || null,
    nodes_created: 0,
    budget_used: 0,
    max_budget: MAX_ATTEMPTS,
    run_mode: RUN_MODE,
    freq_restored: CLOCK_STATE.restored,
    post_run_required_step: REQUIRED_POST_RUN_STEP,
  };
}

// Baseline pinning (cross-session resume fix): the Benchmark step does
// NOT reliably replay from cache when a resume comes from a different session
// (observed live: it re-measured a fresh baseline). Every node's
// speedup_over_baseline must stay anchored to the ORIGINAL run's baseline --
// node 0's recorded verify.perf.optimized_ms, returned by resume_state_scan as
// baseline_latency_ms. Pin it; the fresh re-measurement is logged as a drift
// diagnostic only.
if (resumeState && typeof resumeState.baseline_latency_ms === 'number' && resumeState.baseline_latency_ms > 0) {
  const freshBaseline = reproduced.meta.perf && reproduced.meta.perf.latency_ms;
  reproduced.meta.perf.latency_ms = resumeState.baseline_latency_ms;
  if (typeof freshBaseline === 'number') {
    log(`baseline pinned to the original run's ${resumeState.baseline_latency_ms}ms (this pass re-measured ${freshBaseline}ms, drift ${(Math.abs(freshBaseline - resumeState.baseline_latency_ms) / resumeState.baseline_latency_ms * 100).toFixed(2)}%)`);
  }
}

// Start-kernel reference (start-kernel runs only). Measured: node 0 is the
// start kernel, so the pinned latency above is already its latency. Port:
// the reference is the first correctness-passing port node's latency; the
// port node itself is the reference, never a win.
function applyStartPortRebase(verifyMeta, nodeId) {
  const perf = verifyMeta.perf;
  if (!START_STATE.chain_ms && reproduced.meta.perf.latency_source === 'stage_chain') START_STATE.chain_ms = reproduced.meta.perf.latency_ms;
  START_STATE.mode = 'ported';
  START_STATE.port_node_id = nodeId;
  START_STATE.latency_ms = perf.optimized_ms;
  if (START_STATE.chain_ms) reproduced.meta.perf.chain_latency_ms = START_STATE.chain_ms;
  reproduced.meta.perf.latency_ms = perf.optimized_ms;
  reproduced.meta.perf.latency_source = 'existing_kernel';
  reproduced.meta.perf.start_kernel = { ...(reproduced.meta.perf.start_kernel || {}), latency_ms: perf.optimized_ms, ported_node_id: nodeId };
  if (START_STATE.chain_ms) perf.speedup_over_chain = START_STATE.chain_ms / perf.optimized_ms;
  perf.speedup_over_baseline = 1.0;
  perf.speedup_over_original_baseline = 1.0;
  verifyMeta.verified = false;
  verifyMeta.workflow_target_met = false;
  verifyMeta.attempt_improved = false;
  verifyMeta.start_kernel_port = true;
  log(`start kernel ported by node ${nodeId}: ${perf.optimized_ms} ms is the reference from now on${START_STATE.chain_ms ? ` (stage chain ${START_STATE.chain_ms} ms)` : ''}`);
}
function startReferenceSummary() {
  return {
    source_path: START_KERNEL.source_path,
    mode: START_STATE.mode,
    latency_ms: START_STATE.latency_ms,
    chain_latency_ms: START_STATE.chain_ms,
    port_node_id: START_STATE.port_node_id,
    port_fails: START_STATE.port_fails,
  };
}
// Persisted for report.html (generate_report.py reads MEMORY_DIR/start_reference.json).
async function writeStartReference() {
  try {
    await agent(
      `Write this exact JSON object, pretty-printed (2-space indent), to ${MEMORY_DIR}/start_reference.json `
      + `(create MEMORY_DIR first if it doesn't exist yet). It is the driver's start-kernel reference record -- do not `
      + `alter its contents, just persist it verbatim:${EXEC_NOTE}${GPU_LOCK_NOTE}\n`
      + JSON.stringify(startReferenceSummary(), null, 2),
      { label: 'start_reference_writer', phase: 'Optimization Track' },
    );
  } catch (e) {
    log(`start_reference.json write failed (non-fatal): ${e}`);
  }
}
if (START_STATE) {
  if (START_STATE.mode === 'measured') START_STATE.latency_ms = reproduced.meta.perf.latency_ms;
  if (START_STATE.mode === 'port_pending' && attemptsHistory.length) {
    // Resumed pass: replay the port outcome from the prior passes' nodes
    // (node-id order; the port is the first node(s) of the run).
    const prior = [...attemptsHistory].sort((a, b) => a.node_id - b.node_id);
    for (const h of prior) {
      if (h.verify.meta.correctness.passed === true && h.verify.meta.perf && h.verify.meta.perf.optimized_ms > 0) {
        applyStartPortRebase(h.verify.meta, h.node_id);
        break;
      }
      START_STATE.port_fails += 1;
      if (START_STATE.port_fails >= START_PORT_MAX_TRIES) break;
    }
  }
  MODULE_PLAN.start_kernel = { source_path: START_KERNEL.source_path, port_notes: START_KERNEL.port_notes || null, ...startReferenceSummary() };
  if (START_STATE.mode !== 'port_pending') await writeStartReference();
}

// ===========================================================================
// PHASE: Design Loop
// ===========================================================================
phase('Optimization Track');

// MEMORY_DIR/ledger.json bookkeeping for regressed-but-structurally-promising
// 'macro' directions (see docs/design-loop-tree-search.md and
// structural-direction-management/SKILL.md). Kept as an in-memory JS array
// (this script has no filesystem access of its own -- see runStep's comment
// above), seeded on a resumed pass from the on-disk ledger.json by the
// resume_state_scan above (audit B2/G3), and persisted via persistLedger()
// below -- which now runs after EVERY ledger mutation, not just on the exit
// paths, so a mid-run crash loses at most the in-flight attempt.
const ledger = (resumeState && Array.isArray(resumeState.ledger)) ? resumeState.ledger : [];
                  // [{node_id, direction_class, direction_summary, hardware_signal_diff,
                  //   next_action_hint, status, follow_up_budget_cap, follow_up_budget_granted,
                  //   last_touched_node_id}]

async function persistLedger() {
  if (ledger.length === 0) return; // nothing to write -- no macro ledger_action ever fired this run
  try {
    const result = await agent(
      `Write this exact JSON array, pretty-printed (2-space indent), to ${MEMORY_DIR}/ledger.json `
      + `(create MEMORY_DIR first if it doesn't exist yet). This is the run's structural-direction `
      + `ledger, driver-computed -- do not alter its contents, just persist it verbatim:${EXEC_NOTE}${GPU_LOCK_NOTE}\n`
      + JSON.stringify(ledger, null, 2),
      { label: 'ledger_writer', phase: 'Optimization Track' },
    );
    log(`ledger persisted: ${result}`);
  } catch (e) {
    log(`ledger persistence failed (non-fatal): ${e}`);
  }
}

// Graceful halt on an infra failure inside the Design Loop (runStep returned null). The node being
// built is left as a design-only / impl-only stub, which resume_state_scan already skips or costs 0.
async function haltInfra() {
  log(`infra failure: ${infraFailure.role} (step ${infraFailure.step}) returned no result after harness retries -- halting resumably`);
  await persistLedger();
  await generateReport(null);
  return {
    final_status: 'halted_infra',
    ...profilingFields(),
    infra_failure: infraFailure,
    nodes_created: nodeCounter,
    budget_used: budgetUsed,
    max_budget: MAX_ATTEMPTS,
    run_mode: RUN_MODE,
    freq_restored: CLOCK_STATE.restored,
    caller_action: 'Wait for the gateway/quota to recover, then resume the SAME run_id with the same input_contract and a new resume_epoch (Workflow resumeFromRunId) -- the tree on disk is intact.',
    post_run_required_step: REQUIRED_POST_RUN_STEP,
  };
}

// Start-kernel port failed (start-kernel runs only): without a verified port
// there is no reference to gate against, so the run stops instead of
// spending the budget against the chain.
async function haltStartPortFailed(why) {
  log(`start kernel port failed: ${why}`);
  await persistLedger();
  await generateReport(null);
  return {
    final_status: 'start_kernel_port_failed',
    ...profilingFields(),
    start_kernel_port_failure: why,
    start_reference: startReferenceSummary(),
    nodes_created: nodeCounter,
    budget_used: budgetUsed,
    max_budget: MAX_ATTEMPTS,
    run_mode: RUN_MODE,
    freq_restored: CLOCK_STATE.restored,
    post_run_required_step: REQUIRED_POST_RUN_STEP,
  };
}

// Soft backtrack nudge (report-only pressure, not a forced rule -- see
// docs/design-loop-tree-search.md's "Backtrack nudge" section and
// design_agent.md's own "Pick base_node_id" guidance): counts consecutive
// Design Loop iterations since the last node that was actually accepted
// (verify.accepted === true), across ALL outcomes including 0-cost
// build/harness failures. Reset to 0 on any accepted node; surfaced to
// design_agent every iteration as search_progress, never enforced by the
// driver itself. Seeded on a resumed pass from the resume_state_scan's
// disk reconstruction (audit B3/G6); 0 on a true fresh run.
let consecutiveNoImprove = (resumeState && typeof resumeState.consecutive_no_improve === 'number') ? resumeState.consecutive_no_improve : 0;

// Set only by the roofline-ceiling universal early stop (checkRooflineCeiling,
// defined below) -- when non-null after the loop, it bypasses the normal
// post-loop "best qualifying verified node" selection entirely, regardless of
// STRATEGY.mode. See docs/design-loop-tree-search.md.
let rooflineCeilingWinner = null;

// Script-controlled env-drift gate (deterministic JS control flow, never agent judgment):
// called only when a node measures >20% slower than its base (speedup_over_base < 0.8).
// Tier 1 prices the regressed node's own base WITHOUT spawning any second agent: the
// triggering verify_agent already re-measured the base node's cached ULT in its own run
// (verify.base_recheck -- same-verify recheck); if base_node_id===0, benchmark_agent
// re-reproduces the ORIGINAL baseline (the only Tier-1 branch that calls another agent --
// there is no verify_agent->verify_agent recheck anywhere). A missing/unusable base_recheck
// reports infinite drift and escalates to Tier 2. If the base is itself stable (<=5% drift),
// the regression is real and the driver just logs it and moves on. Only if Tier 1 ALSO
// drifted does this escalate to a Tier 2 HW-only director_agent recheck; if Tier 2
// confirms an environment problem, the whole run halts immediately
// (`halted_environment_drift`) rather than keep spending budget on unreliable measurements.
// None of this touches budgetUsed/nodeCounter/MEMORY_DIR/nodes/ -- it is a pure
// side-diagnostic keyed off a node that already got its normal cost-accounted verify result.
async function envDriftCheck(nodeId, baseNodeId, currentVerifyMeta) {
  // Was 2 -- too tight for a full reproduce_baseline() re-run (two independent
  // process launches, JIT/driver warmup, etc.), which showed real observed
  // noise of 0.57% (node-ULT recheck) and 3.75% (full baseline reproduction)
  // on a rock-stable, real-load-verified 2100MHz-locked run, both of which
  // would spuriously trip a 2% cutoff and halt a perfectly healthy run. The
  // one real thermal/zombie-process event seen on this pilot measured 13.76%
  // drift, so 5% still catches genuine drift with a wide margin.
  const DRIFT_THRESHOLD_PCT = 5;

  // EPOCH_TAG is hoisted to top-level scope (see its definition near
  // RESUME_EPOCH) and appended to every live-state prompt in this function.

  // Re-reproduce the ORIGINAL baseline (used when base_node_id===0, i.e. the regressed
  // node's base IS the untouched baseline) and compare against the first reading taken
  // back in the Benchmark phase.
  async function rerunOriginalBaseline() {
    // After a start-kernel port the reference is the port node, but a
    // benchmark re-run still measures node 0 (the chain): compare like with like.
    const recorded = (START_STATE && START_STATE.mode === 'ported' && START_STATE.chain_ms) ? START_STATE.chain_ms : reproduced.meta.perf.latency_ms;
    const fresh = await runStep(
      'benchmark_agent',
      `Env-drift recheck (triggered by node ${nodeId}'s >20% regression against its base, node ${baseNodeId}): re-reproduce the ORIGINAL baseline exactly as before, so its fresh latency can be compared against the first reading (${recorded}ms) to rule out GPU clock/thermal drift. This is a driver-triggered recheck, not a new attempt-tree node -- do not touch MEMORY_DIR/nodes/, and do not treat this as bootstrapping node 0 again.${EPOCH_TAG}`,
      INPUT_CONTRACT.meta, INPUT_REPRODUCTION_SCHEMA, { pipeline_type: PIPELINE_TYPE, recheck: true }, 'Optimization Track',
    );
    const measured = fresh.meta.perf && fresh.meta.perf.latency_ms;
    const ok = typeof measured === 'number';
    const drift_pct = ok ? Math.abs(measured - recorded) / recorded * 100 : Infinity;
    return { drift_pct, fresh_ms: ok ? measured : null };
  }

  // Tier-1 base recheck used when base_node_id!==0. There is NO separate
  // verify_agent round-trip anywhere in the env-drift path anymore: the
  // triggering verify_agent itself re-measured base_node_id's already-
  // compiled ULT in its own run (verify.base_recheck, collected whenever
  // correctness passed && speedup_over_base < 0.8). This driver-side
  // function only reads that same-verify result and converts it to the
  // drift signal. A missing/unusable base_recheck (ran=false, base-node
  // file corruption, base 0 handled elsewhere) reports infinite drift,
  // which escalates to the Tier-2 HW recheck below -- the only other agent
  // the env-drift path ever calls is director_agent (Tier 2, HW-only).
  async function rerunBaseNode() {
    const br = currentVerifyMeta && currentVerifyMeta.base_recheck;
    if (br && br.ran === true && typeof br.fresh_optimized_ms === 'number'
        && typeof br.recorded_optimized_ms === 'number' && br.recorded_optimized_ms > 0) {
      const drift_pct = Math.abs(br.fresh_optimized_ms - br.recorded_optimized_ms) / br.recorded_optimized_ms * 100;
      return { drift_pct, fresh_ms: br.fresh_optimized_ms };
    }
    return { drift_pct: Infinity, fresh_ms: null };
  }

  // --- Tier 1: targeted, cheap rerun of the regressed node's own base ---
  const tier1 = baseNodeId === 0 ? await rerunOriginalBaseline() : await rerunBaseNode();

  if (tier1.drift_pct <= DRIFT_THRESHOLD_PCT) {
    // Base confirmed stable -- this node's regression is real, not environment noise.
    return {
      halt: false,
      summary: `confirmed real regression, base (node ${baseNodeId}) stable (drift ${tier1.drift_pct.toFixed(1)}%)`,
    };
  }

  // --- Tier 2: HW-only recheck, only reached because Tier 1 drifted > 5% ---
  const hwRecheck = await runStep(
    'director_agent',
    `Env-drift recheck (Tier 2, triggered by node ${nodeId}'s regression AND node ${baseNodeId}'s own perf drifting ${tier1.drift_pct.toFixed(1)}% since it was last measured): re-validate the declared hardware -- frequency lock, roofline sanity, device benchmark -- to determine whether the whole run's measurements are still trustworthy, or whether something in the environment has changed since Director.${EPOCH_TAG}`,
    INPUT_CONTRACT.meta, INPUT_CHECK_SCHEMA, null, 'Optimization Track',
  );
  const hwAbnormal = hwRecheck.meta.verdict === 'refuse'
    || (hwRecheck.meta.hw_benchmark && hwRecheck.meta.hw_benchmark.matches_declared_platform === false);

  // Tier 2 is HW-only now -- no rerunOriginalBaseline()/benchmark_agent
  // call here. Tier 1 (rerunBaseNode/rerunOriginalBaseline above) already
  // prices whether THIS node's own base has drifted; a second, independent
  // full baseline reproduction added cost without changing the verdict in
  // practice, since director_agent's own frequency-lock/BW/XVE/XMX probes
  // already catch the same underlying environment problems (clock instability,
  // wrong device, HW out of expected range) that would also explain a
  // baseline drift.
  const abnormal = hwAbnormal;

  if (abnormal) {
    return {
      halt: true,
      summary: `environment drift confirmed: node ${baseNodeId} drifted ${tier1.drift_pct.toFixed(1)}%, HW recheck also abnormal (hw_abnormal=${hwAbnormal}) -- halting the run`,
      diagnostics: {
        triggering_node_id: nodeId,
        base_node_id: baseNodeId,
        tier1_drift_pct: tier1.drift_pct,
        hw_recheck: hwRecheck.meta,
      },
    };
  }

  // Tier 1 drifted but the broad HW check came back clean -- an edge case the spec
  // doesn't explicitly cover; treated as inconclusive rather than halting.
  return {
    halt: false,
    summary: `node ${baseNodeId} drifted ${tier1.drift_pct.toFixed(1)}% but broad HW recheck came back clean -- treating as inconclusive, not halting`,
  };
}

// Universal roofline-ceiling early stop (deterministic JS, never agent judgment -- same trust
// boundary as envDriftCheck above): once a node is confirmed at ROOFLINE_CEILING_PCT%+ of its
// own roofline, no further attempt can plausibly close more than the remaining headroom in
// EITHER optimization_strategy.mode, so the driver stops the search immediately rather than
// keep spending budget chasing a ceiling that's already been reached. Reruns the same
// already-compiled ULT 3 independent times via verify_agent's existing Recheck mode (no
// rebuild, no node-file touch -- identical mechanism envDriftCheck's Tier 1 already uses) and
// takes the MEDIAN of the 3 fresh roofline_pct readings (robust to a single lucky/unlucky
// outlier, unlike "all 3" or "any 1"). design_agent is never told this check ran or its
// outcome -- it may read roofline_pct for base-selection strategy (see the ROI section of
// docs/design-loop-tree-search.md), but never learns whether the ceiling stop itself fired.
async function checkRooflineCeiling(nodeId, verifyMeta) {
  const iters = verifyMeta.perf.iters;
  const recordedMs = verifyMeta.perf.optimized_ms;
  const recordedPct = verifyMeta.perf.roofline_pct;
  const rooflineMs = recordedMs * recordedPct / 100; // fixed, doesn't change between rechecks

  const readings = [];
  for (let i = 0; i < 3; i += 1) {
    const recheck = await runStep(
      'verify_agent',
      `Roofline-ceiling recheck ${i + 1}/3 (node ${nodeId} measured ${recordedPct.toFixed(1)}% of roofline on first measurement -- confirming before ending the search early): re-run the ALREADY-COMPILED ULT at recheck_request.ult_path exactly as-is (no rebuild), same warmup=20/iters convention. You are in Recheck mode per your role file's "Recheck mode" section -- do NOT build/compile, do NOT read or touch MEMORY_DIR/nodes/, do NOT create a node.`,
      INPUT_CONTRACT.meta, RECHECK_SCHEMA, { recheck_request: { ult_path: verifyMeta.ult_path, iters } }, 'Optimization Track',
    );
    if (recheck.meta.ran === true && typeof recheck.meta.fresh_optimized_ms === 'number' && recheck.meta.fresh_optimized_ms > 0) {
      readings.push(rooflineMs / recheck.meta.fresh_optimized_ms * 100);
    }
  }

  if (readings.length === 0) {
    return { confirmed: false, median_pct: 0 };
  }
  const sorted = [...readings].sort((a, b) => a - b);
  const median_pct = sorted[Math.floor(sorted.length / 2)];
  const ROOFLINE_CEILING_PCT = (INPUT_CONTRACT.meta.optimization_strategy && INPUT_CONTRACT.meta.optimization_strategy.roofline_ceiling_pct) || 97;
  return { confirmed: median_pct >= ROOFLINE_CEILING_PCT, median_pct };
}

// Dead-on-best hard guard (deterministic JS, never agent judgment): the
// current best accepted node may be used as the base for at most
// BEST_DEAD_ATTEMPTS (3) CONSECUTIVE attempts; once the streak reaches that
// cap, base_node_id MUST be a different node -- an unconditional
// anti-stagnation gate that prevents endlessly re-attacking the same
// best-known solution (the "cap, not floor" rule: below the cap,
// sticking with the best node is a preference, never a mandate; at the cap,
// leaving is mandatory). The streak counts CONSECUTIVE attempts built
// directly on the best node backwards from the end of attemptsHistory; it
// breaks the moment any attempt picks a different base, so returning to the
// best node after exploring elsewhere resets the count (the best node can be
// re-attacked for up to 3 fresh attempts again). The best node's ROI tier
// steers WHAT design does while free (tiered selection strategy, see
// design_agent.md and structural-direction-management/SKILL.md); it never
// extends or shortens the cap. attemptsHistory is restored from
// resumeState.history on a resumed pass, so the streak survives relaunches.
const BEST_DEAD_ATTEMPTS = 3;
function currentBestAcceptedNode() {
  const accepted = attemptsHistory.filter((a) => a.verify && a.verify.meta && a.verify.meta.accepted === true);
  if (accepted.length === 0) return null;
  return accepted.reduce((a, b) => {
    const sa = (a.verify.meta.perf && a.verify.meta.perf.speedup_over_original_baseline) || -1;
    const sb = (b.verify.meta.perf && b.verify.meta.perf.speedup_over_original_baseline) || -1;
    return sb > sa ? b : a;
  });
}
function bestBaseAttempts(bestNodeId) {
  // CONSECUTIVE attempts built directly on bestNodeId, counted backwards from
  // the end of attemptsHistory -- the dead-on-best streak. The streak breaks
  // the moment any attempt picks a different base, so a design that left the
  // best node and comes back starts the count at 0 again.
  let n = 0;
  for (let i = attemptsHistory.length - 1; i >= 0; i -= 1) {
    const a = attemptsHistory[i];
    if (a.design && a.design.meta && a.design.meta.base_node_id === bestNodeId) n += 1;
    else break;
  }
  return n;
}

// In-tree A/B state and helpers (P0-2, docs/design-loop-tree-search.md
// "In-tree A/B"). available turns false for the rest of the pass once
// integration_agent reports that the pipeline has no isolated cold bench.
const AB_STATE = { available: true, runs: 0 };
function nodeSpeedup(vm) {
  const p = (vm && vm.perf) || {};
  if (typeof p.speedup_over_baseline === 'number') return p.speedup_over_baseline;
  return typeof p.speedup_over_original_baseline === 'number' ? p.speedup_over_original_baseline : 0;
}
// Best speedup among accepted nodes so far (node 0, the baseline, is 1.0).
function bestAcceptedSpeedup() {
  let best = 1.0;
  for (const a of attemptsHistory) {
    if (a.verify && a.verify.meta && a.verify.meta.accepted === true) best = Math.max(best, nodeSpeedup(a.verify.meta));
  }
  return best;
}
async function runInTreeAB(nodeId, design, impl, verify) {
  AB_STATE.runs += 1;
  const vm = verify.meta;
  const ko = nodeSpeedup(vm);
  let ab = null;
  try {
    ab = await runStep(
      'integration_agent',
      `In-tree A/B (driver-triggered; node ${nodeId} is the new best node at ${ko.toFixed(3)}x over the baseline in the golden ULT). Follow integration_agent.md "In-tree A/B mode" -- NOT the integration steps: time the production kernel and this node's candidate with the pipeline's own isolated cold bench under the same isolation (same card, same clock state, cold inputs; a reproduction check, never serving), interleaved, at the contract's focus shape. Never commit and never leave the pipeline tree modified (work in SCRATCH_DIR/ab_node${nodeId} or revert), budget about 10 minutes. If the pipeline has no isolated cold bench for this kernel, return bench_available=false without building anything.${EPOCH_TAG}`,
      vm,
      AB_SCHEMA,
      {
        ab_request: {
          node_id: nodeId,
          node_file: `${MEMORY_DIR}/nodes/${nodeId}.json`,
          ko_speedup_over_baseline: ko,
          ko_baseline_ms: reproduced.meta.perf.latency_ms,
          ko_optimized_ms: vm.perf && vm.perf.optimized_ms,
          cold_bench: (INPUT_CONTRACT.meta.pipeline && INPUT_CONTRACT.meta.pipeline.cold_bench) || null,
        },
        input_contract: INPUT_CONTRACT,
        impl_result: impl.meta,
        pipeline_type: PIPELINE_TYPE,
      },
      'Optimization Track',
    );
  } catch (e) {
    log(`node ${nodeId}: in-tree A/B failed to run (non-fatal, counted as inconclusive): ${e}`);
  }
  const m = ab && ab.meta;
  const entry = {
    node_id: nodeId, ko_speedup: ko, ran: !!(m && m.ran), bench: (m && m.bench) || null,
    baseline_ms: m && typeof m.baseline_ms === 'number' ? m.baseline_ms : null,
    candidate_ms: m && typeof m.candidate_ms === 'number' ? m.candidate_ms : null,
    noise_pct: m && typeof m.noise_pct === 'number' ? m.noise_pct : null,
    bench_speedup: null, reproduced: null, verdict: 'inconclusive', evidence: (m && m.evidence) || '',
  };
  if (m && m.bench_available === false) {
    AB_STATE.available = false;
    entry.verdict = 'no_bench';
    log(`node ${nodeId}: the pipeline has no isolated cold bench for this kernel -- in-tree A/B off for the rest of this pass`);
  } else if (entry.ran && entry.baseline_ms > 0 && entry.candidate_ms > 0) {
    entry.bench_speedup = entry.baseline_ms / entry.candidate_ms;
    const benchGainPct = (entry.bench_speedup - 1) * 100;
    const koGainPct = (ko - 1) * 100;
    if (typeof entry.noise_pct === 'number' && NOISE_GATE_MULT * entry.noise_pct >= koGainPct && benchGainPct > 0) {
      entry.verdict = 'inconclusive';   // the bench is too noisy to resolve the claimed gain either way
    } else {
      entry.reproduced = benchGainPct > 0 && benchGainPct >= AB_REPRO_FRACTION * koGainPct;
      entry.verdict = entry.reproduced ? 'reproduced' : 'not_reproduced';
    }
  }
  RUN_CHECKS.in_tree_ab.push(entry);
  vm.in_tree_ab = entry;
  log(`node ${nodeId}: in-tree A/B ${entry.verdict} (golden ULT ${ko.toFixed(3)}x, bench ${entry.bench_speedup ? entry.bench_speedup.toFixed(3) + 'x' : 'n/a'}${entry.bench ? `, ${entry.bench}` : ''})`);
  if (entry.verdict === 'not_reproduced' && !IN_TREE_AB_GATE) {
    entry.warning = `golden ULT ${ko.toFixed(3)}x vs pipeline bench ${entry.bench_speedup.toFixed(3)}x: not reproduced on the pipeline's data (warning only; in_tree_ab 'gate' would un-accept)`;
    log(`node ${nodeId}: in-tree A/B warning -- ${entry.warning}`);
  }
  if (entry.verdict === 'not_reproduced' && IN_TREE_AB_GATE) {
    vm.accepted = false;
    vm.verified = false;
    vm.workflow_target_met = false;
    vm.attempt_improved = false;
    ledger.push({
      node_id: nodeId,
      source: 'in_tree_ab',
      direction_class: design.meta.direction_class,
      direction_summary: (design.meta.pattern && design.meta.pattern.name) || `node ${nodeId}`,
      hardware_signal_diff: `golden ULT ${ko.toFixed(3)}x, pipeline cold bench ${entry.bench_speedup.toFixed(3)}x (${entry.bench || 'bench'}): the gain does not reproduce outside the golden ULT`,
      next_action_hint: 'change direction: do not refine this node; find out what the golden ULT measured that the pipeline bench does not (launch geometry, residency, back-to-back launches) before building on a similar design',
      status: 'rejected',
      follow_up_budget_granted: 0,
      last_touched_node_id: nodeId,
    });
    await persistLedger();
  }
}
// Writes the driver's corrections of verify's verdict (fusion / capture /
// support / boundary / noise / in-tree A/B) into the node file, so a resumed
// pass and report.html see the same verdict the driver acted on.
async function patchNodeVerdict(nodeId, vm) {
  const patch = { accepted: vm.accepted, verified: vm.verified, workflow_target_met: vm.workflow_target_met, attempt_improved: vm.attempt_improved, driver_corrected: true };
  for (const k of ['noise_bound', 'noise_check', 'in_tree_ab', 'boundary_failures', 'boundary_warning', 'support_warnings', 'hw_profile_status', 'hw_profile_reason']) {
    if (vm[k] !== undefined) patch[k] = vm[k];
  }
  try {
    await agent(
      `Driver verdict correction for node ${nodeId}: read ${MEMORY_DIR}/nodes/${nodeId}.json, set every key of the JSON object below inside its "verify" section (overwrite exactly those keys, keep everything else), write the file back, and copy it to ${TRACE_DIR}/memory_tree/${nodeId}.json. Change nothing else:${EXEC_NOTE}\n`
      + JSON.stringify(patch, null, 2),
      { label: 'node_verdict_writer', phase: 'Optimization Track' },
    );
  } catch (e) {
    log(`node ${nodeId}: verdict correction write failed (non-fatal): ${e}`);
  }
}

// Resume ceiling re-check (fix: the in-loop ceiling check below only fires
// on nodes verified IN THIS PASS -- a resumed pass inherits best_prior_node,
// possibly already confirmed at the ceiling by a prior pass, and would
// otherwise burn the fresh budget re-attacking a reached ceiling (observed:
// V6 spent 5 attempts on node-10 micro-tweaks after node 10 had confirmed
// 98.4% of roofline in V5). Re-check the inherited best node with the same
// 3-recheck median mechanism before spending any budget; confirmed -> skip
// the design loop entirely and proceed to integration.
if (!rooflineCeilingWinner && bestPriorNodeFull && bestPriorNodeFull.verify
    && bestPriorNodeFull.verify.perf
    && typeof bestPriorNodeFull.verify.perf.roofline_pct === 'number'
    && bestPriorNodeFull.verify.perf.roofline_pct
       >= ((INPUT_CONTRACT.meta.optimization_strategy && INPUT_CONTRACT.meta.optimization_strategy.roofline_ceiling_pct) || 97)) {
  const ceiling = await checkRooflineCeiling(bestPriorNodeFull.node_id, bestPriorNodeFull.verify);
  if (ceiling.confirmed) {
    log(`resumed best node ${bestPriorNodeFull.node_id} confirmed at ${ceiling.median_pct.toFixed(1)}% of roofline across 3 rechecks -- skipping design loop, proceeding to integration`);
    rooflineCeilingWinner = {
      design: { envelope_version: '1.0', agent: 'design_agent', run_id: RUN_ID, step: 0, meta: bestPriorNodeFull.design || {}, description: '' },
      impl: { envelope_version: '1.0', agent: 'impl_agent', run_id: RUN_ID, step: 0, meta: bestPriorNodeFull.impl || {}, description: '' },
      verify: { envelope_version: '1.0', agent: 'verify_agent', run_id: RUN_ID, step: 0, meta: bestPriorNodeFull.verify || {}, description: '' },
    };
  } else {
    log(`resumed best node ${bestPriorNodeFull.node_id} roofline_pct ${bestPriorNodeFull.verify.perf.roofline_pct.toFixed(1)}% >= ceiling on record but NOT confirmed (median ${ceiling.median_pct.toFixed(1)}%) -- continuing search`);
  }
}

// ---------------------------------------------------------------------------
// Caller control (user_discipline.md Rule 16): a softer alternative to killing
// the run. The upstream caller writes <RUN_DIR>/control.json at any time:
//   {"budget": <number>}  -> new attempt budget; the loop keeps going until
//                            budget_used >= budget, then the normal end
//                            (pick best per optimization_strategy, integrate).
//   {"stop": true}        -> no new round; pick the best node so far and run
//                            only the integration wrap-up.
// Both may carry "reason" / "by". The driver has no filesystem access, so a
// small agent reads the file at the top of every round, i.e. after the
// previous round (design -> impl -> verify -> drift / ceiling checks) has
// finished: the round in flight always completes and its node takes part in
// the best-node pick. Killing the run stays the caller's third option (no
// wrap-up; the caller cleans up, e.g. restores a locked clock).
// ---------------------------------------------------------------------------
const CONTROL_FILE = `${RUN_DIR}/control.json`;
const CALLER_CONTROL_SCHEMA = {
  type: 'object',
  required: ['present'],
  properties: {
    present: { type: 'boolean', description: 'true when control.json exists and parses as a JSON object' },
    budget: { type: 'number', description: 'the file\'s "budget" value, when present and numeric' },
    stop: { type: 'boolean', description: 'the file\'s "stop" value, when present' },
    reason: { type: 'string' },
    by: { type: 'string' },
    parse_error: { type: 'string', description: 'set when the file exists but is not a JSON object' },
  },
};
let callerStop = null;
async function readCallerControl(nextNodeId) {
  let c = null;
  try {
    c = await agent(
      `Read-only check of the caller control file for the kernel_optimizer driver, before round ${nextNodeId} `
      + `(budget used ${budgetUsed}/${MAX_ATTEMPTS}).${EPOCH_TAG}\n`
      + `Run exactly: cat ${CONTROL_FILE} 2>/dev/null || echo CONTROL_ABSENT\n`
      + `If it prints CONTROL_ABSENT or nothing, return {"present": false}. Otherwise parse the content as JSON and return `
      + `present=true plus its "budget" (number), "stop" (boolean), "reason" and "by" (strings) fields verbatim when they `
      + `exist; omit fields the file does not have. If it is not a JSON object, return present=false and parse_error. `
      + `Do not create, modify or delete any file.${EXEC_NOTE}`,
      { schema: compactSchema(CALLER_CONTROL_SCHEMA), label: 'caller_control', phase: 'Optimization Track' },
    );
  } catch (e) {
    log(`caller control read failed (non-fatal, run continues): ${e}`);
    return;
  }
  if (!c || c.present !== true) {
    if (c && c.parse_error) log(`caller control: ${CONTROL_FILE} ignored -- ${c.parse_error}`);
    return;
  }
  const who = [c.by, c.reason].filter(Boolean).join(': ');
  if (typeof c.budget === 'number' && c.budget > 0 && c.budget !== MAX_ATTEMPTS) {
    const entry = { kind: 'budget', before_node: nextNodeId, budget_used: budgetUsed, from: MAX_ATTEMPTS, to: c.budget, by: c.by || null, reason: c.reason || null };
    RUN_CHECKS.caller_control.push(entry);
    log(`caller control: budget ${MAX_ATTEMPTS} -> ${c.budget} before node ${nextNodeId} (budget used ${budgetUsed})${who ? ` -- ${who}` : ''}`);
    MAX_ATTEMPTS = c.budget;
    RUN_MODE.max_budget = MAX_ATTEMPTS;
    MAX_NODE_CREATIONS = Math.max(MAX_NODE_CREATIONS, nodeCounter + Math.ceil(Math.max(0, MAX_ATTEMPTS - budgetUsed) * 5));
  }
  if (c.stop === true && !callerStop) {
    callerStop = { kind: 'stop', before_node: nextNodeId, budget_used: budgetUsed, max_budget: MAX_ATTEMPTS, by: c.by || null, reason: c.reason || null };
    RUN_CHECKS.caller_control.push(callerStop);
    log(`caller control: STOP requested before node ${nextNodeId} (budget used ${budgetUsed}/${MAX_ATTEMPTS})${who ? ` -- ${who}` : ''}: no new round; picking the best node and running the integration wrap-up`);
  }
}
function controlFields() {
  return RUN_CHECKS.caller_control.length
    ? { caller_control: { applied: RUN_CHECKS.caller_control, stopped_by_caller: !!callerStop, initial_budget: INITIAL_MAX_ATTEMPTS, final_budget: MAX_ATTEMPTS } }
    : {};
}
const INITIAL_MAX_ATTEMPTS = MAX_ATTEMPTS;

while (!rooflineCeilingWinner && budgetUsed < MAX_ATTEMPTS && nodeCounter < MAX_NODE_CREATIONS) {
  await readCallerControl(nodeCounter + 1);
  if (callerStop) break;
  if (budgetUsed >= MAX_ATTEMPTS) {
    log(`caller control: budget used ${budgetUsed} >= new budget ${MAX_ATTEMPTS} -- ending the Design Loop (normal budget end)`);
    break;
  }
  if (START_STATE && START_STATE.mode === 'port_pending' && START_STATE.port_fails >= START_PORT_MAX_TRIES) {
    return await haltStartPortFailed(`${START_STATE.port_fails} port attempt(s) of ${START_KERNEL.source_path} failed correctness`);
  }
  nodeCounter += 1;
  const nodeId = nodeCounter;
  // Start-kernel runs: this node is the driver-forced port while no port has
  // been verified yet; module_plan.start_kernel tells design the reference.
  const PORT_NODE = !!(START_STATE && START_STATE.mode === 'port_pending');
  if (START_STATE) MODULE_PLAN.start_kernel = { ...MODULE_PLAN.start_kernel, ...startReferenceSummary() };

  // Dead-on-best hard guard context (computed fresh every attempt): the
  // current best accepted node and how many CONSECUTIVE attempts have been
  // built directly on it. Passed down so design_agent can follow the tiered
  // selection strategy; the driver ALSO enforces the cap itself below.
  const bestNode = currentBestAcceptedNode();
  const roiGuard = bestNode ? {
    best_node_id: bestNode.node_id,
    best_tier: (bestNode.verify.meta.perf && bestNode.verify.meta.perf.kernel_roofline_roi && bestNode.verify.meta.perf.kernel_roofline_roi.tier) || 'mid',
    best_base_attempts: bestBaseAttempts(bestNode.node_id),
    gate_attempts: BEST_DEAD_ATTEMPTS,
    rule: `base_node_id MUST NOT equal best_node_id (${bestNode.node_id}) once best_base_attempts >= ${BEST_DEAD_ATTEMPTS} -- driver-enforced, unconditional; below the cap, sticking with the best node is a preference, never a mandate`,
  } : null;

  let design = await runStep(
    'design_agent',
    `Design Loop, node ${nodeId} (budget used ${budgetUsed}/${MAX_ATTEMPTS}). Read the attempt tree (workflow/.memory/<kernel.name>/nodes/*.json) and the ledger input below, pick base_node_id by your own judgment (normally the current best accepted node; backtrack further back only when a structural/architectural direction has failed, not for a small tweak), and propose exactly ONE optimization delta relative to it -- node_type="fixed" for one concrete kernel, or "sweep" to hand verify_agent a tunable template with a parameter grid. Classify this attempt's direction_class ("macro" if it changes DPAS on/off, workgroup-vs-thread partitioning, SLM on/off, or single-vs-multi-stage decomposition; "micro" otherwise -- macro costs ${MACRO_COST}x budget, sweep no longer costs extra on its own) and self-report search_phase (early/mid/late from budget_used/max_budget) -- see structural-direction-management/SKILL.md. If the base node's last verify was a regression on a macro node, run your Reflect->Route procedure and set ledger_action accordingly (action="none" if not applicable). NOTE the driver's dead-on-best hard guard (roi_guard in your inputs): once the best accepted node has ${BEST_DEAD_ATTEMPTS} CONSECUTIVE attempts built on it, base_node_id MUST NOT be that node -- a violation is rejected and you will be re-invoked. Below the cap, sticking with the best node is a preference, not a mandate. Create workflow/.memory/<kernel.name>/nodes/${nodeId}.json yourself with your design section. Set grid_geometry_change=true when the pattern changes the launch grid / work-group geometry, SLM per work-group or the shape dispatch branches (verify then gates the boundary cases). profiler_level=${PROFILER_LEVEL}: designed_without_measurement is legal only when the base node has no profile because the level is none (or the base is node 0 without a baseline profile); at stall_asm read the base node's stalls and asm. Ledger entries with source "in_tree_ab" are nodes whose gain did not reproduce in the pipeline's own cold bench: change direction, do not refine them.${LITE ? ` LITE MODE is ON (run_mode in your inputs): the whole run has only ${MAX_ATTEMPTS} attempts and macro costs 1x -- follow design_agent.md's "Lite mode" section (spend each attempt on the single highest-confidence direction your skills already document for this kernel class; no exploratory bets).` : ''}${PORT_NODE ? ` START-KERNEL PORT (driver-forced, module_plan.start_kernel): this node MUST port meta.baseline.start_kernel.source_path to this contract -- base_node_id=0, node_type="fixed", direction_class="micro", pattern.name="start_kernel_port", and ONLY the changes the contract needs to run it (${START_KERNEL.port_notes || 'see perf.start_kernel.reason of the benchmark'}); no optimization. Its verified latency becomes the reference every later node is gated against.` : (START_STATE ? ` Speedups in this run are over the START KERNEL (module_plan.start_kernel, ${START_STATE.latency_ms} ms), not over the stage chain: target_speedup applies to it.` : '')}`,
    INPUT_CONTRACT.meta,
    DESIGN_SCHEMA,
    {
      node_id: nodeId,
      budget_used: budgetUsed,
      max_budget: MAX_ATTEMPTS,
      run_mode: RUN_MODE,
      freq_restored: CLOCK_STATE.restored,
      strategy: STRATEGY,
      hints: HINTS,
      search_progress: { consecutive_no_improve: consecutiveNoImprove, max_no_improve: MAX_NO_IMPROVE, roi_guard: roiGuard },
      module_plan: MODULE_PLAN,
      profiler_tools: PROFILER_TOOLS,
      profiler_level: PROFILER_LEVEL,
      profiling_available: PROFILER_LEVEL !== 'none',
      // Passed directly rather than read from MEMORY_DIR/ledger.json -- this script has no
      // filesystem access of its own (see runStep's comment above), so the ledger lives as an
      // in-memory driver-owned array all run and is only persisted to disk (persistLedger())
      // once, at the very end, for a human/report to inspect -- never mid-run for an agent to read.
      ledger,
    },
    'Optimization Track',
  );
  if (!design) return await haltInfra();

  // Dead-on-best hard guard (driver-enforced, unconditional, cap not floor):
  // once the best accepted node has BEST_DEAD_ATTEMPTS CONSECUTIVE attempts
  // built on it, base_node_id MUST be a different node (anti-stagnation —
  // endless re-attacks on the same best solution are what the cap forbids;
  // below the cap, sticking with the best node is design_agent's preference
  // to apply or waive). A violation is rejected and design_agent re-invoked
  // with the cap spelled out (up to 2 retries); a persistent violation after
  // that is logged and accepted rather than deadlocking the run.
  if (bestNode && design.meta.base_node_id === bestNode.node_id && bestBaseAttempts(bestNode.node_id) >= BEST_DEAD_ATTEMPTS) {
    for (let guardRetry = 1; guardRetry <= 2; guardRetry += 1) {
      log(`node ${nodeId} dead-on-best guard: base_node_id ${design.meta.base_node_id} == best ${bestNode.node_id} while best_base_attempts=${bestBaseAttempts(bestNode.node_id)} >= ${BEST_DEAD_ATTEMPTS} -- rejecting, re-invoking design_agent (retry ${guardRetry}/2)`);
      design = await runStep(
        'design_agent',
        `Design Loop, node ${nodeId} (retry ${guardRetry}/2). YOUR PREVIOUS base_node_id (${design.meta.base_node_id}) WAS REJECTED by the driver's dead-on-best guard: the best accepted node ${bestNode.node_id} already has ${bestBaseAttempts(bestNode.node_id)} consecutive attempt(s) built on it, at the cap of ${BEST_DEAD_ATTEMPTS}. This attempt you MUST pick a base_node_id OTHER than ${bestNode.node_id} (an earlier ancestor, the best node's own child, or a ledger entry) and re-propose your pattern as a delta relative to that node's implementation.`,
        INPUT_CONTRACT.meta,
        DESIGN_SCHEMA,
        {
          node_id: nodeId,
          budget_used: budgetUsed,
          max_budget: MAX_ATTEMPTS,
          run_mode: RUN_MODE,
          freq_restored: CLOCK_STATE.restored,
          strategy: STRATEGY,
          hints: HINTS,
          search_progress: { consecutive_no_improve: consecutiveNoImprove, max_no_improve: MAX_NO_IMPROVE, roi_guard: roiGuard },
          module_plan: MODULE_PLAN,
          profiler_tools: PROFILER_TOOLS,
          profiler_level: PROFILER_LEVEL,
          profiling_available: PROFILER_LEVEL !== 'none',
          ledger,
        },
        'Optimization Track',
      );
      if (!design) return await haltInfra();
      if (design.meta.base_node_id !== bestNode.node_id) break;
    }
    if (design.meta.base_node_id === bestNode.node_id) {
      log(`WARNING: node ${nodeId} design still violates the dead-on-best guard after 2 retries (base=${design.meta.base_node_id}, best=${bestNode.node_id}) -- accepting the violation to avoid a deadlocked run`);
    }
  }

  // designed_without_measurement is legal only at profiler_level none (or on a
  // base without a profile for a non-tool reason). Recorded, never blocking.
  if (PROFILER_LEVEL !== 'none' && design.meta.profiling_summary && design.meta.profiling_summary.designed_without_measurement === true) {
    const b = design.meta.base_node_id;
    const baseEntry = attemptsHistory.find((a) => a.node_id === b && a.verify && a.verify.meta);
    const baseProfiled = b === 0 ? BASELINE_PROFILED : !!(baseEntry && baseEntry.verify.meta.hw_profile_status === 'collected');
    if (baseProfiled) {
      RUN_CHECKS.design_profile_violations.push({ node_id: nodeId, base_node_id: b, profiler_level: PROFILER_LEVEL });
      log(`WARNING: node ${nodeId} design says designed_without_measurement although base node ${b} has a profile (profiler_level=${PROFILER_LEVEL})`);
    }
  }

  const impl = await runStep(
    'impl_agent',
    `Design Loop, node ${nodeId}. Resolve DESIGN_RESULT.base_node_id's own source (workflow/.memory/<kernel.name>/nodes/<base_node_id>.json -- node 0 means meta.baseline.source_path) and implement DESIGN_RESULT.pattern as an incremental delta on top of it, for real, as pure C++ host + SYCL-ESIMD (pipeline-agnostic -- you never see or need pipeline_type). If node_type="sweep", expose exactly DESIGN_RESULT.tunable_params as a genuinely parameterized kernel (record tunable_interface) instead of one fixed kernel. If DESIGN_RESULT.impl_skill_recommendations is non-empty, read each listed skill_path before writing the candidate -- design_agent read them and judged you need them for THIS implementation (the reason field says what to take from each); this is a MUST-read for this attempt, on top of your role file's own skill surface. Build it yourself (build skill) to a standalone exe/dll, retrying up to ${IMPL_INTERNAL_BUDGET} internal attempts (your impl_internal_budget input -- the TOTAL for this node, func debugging and perf tuning included) on any compile error -- a GRF-spill diagnostic counts as a build failure. Update workflow/.memory/<kernel.name>/nodes/${nodeId}.json with your impl section (never touching design's fields already there); on success also write your candidate source to workflow/.memory/<kernel.name>/nodes/${nodeId}.cpp. If still failing after ${IMPL_INTERNAL_BUDGET} attempts, set build.loop_back.requested=true, target="design_agent" and do NOT hand anything usable to verify_agent this attempt.${SUPPORT_CASES.length ? ` The contract has support_cases (${SUPPORT_CASE_NAMES.join(', ')}): read every DYNAMIC shape at run time (ult_in_dim / ult_out_dim / ult_axis; STATIC keys may use the ULT_AXIS_* / ULT_DIM_* constants; never ULT_IN_SIZES), and before returning run workflow/tools/run_shape_cases.py over all cases (impl_agent.md "Support shape cases").` : ''}${PORT_NODE ? ` START-KERNEL PORT: start from meta.baseline.start_kernel.source_path (not node 0's source) and change only what this contract needs to run it (${START_KERNEL.port_notes || 'see DESIGN_RESULT'}); do not optimize.` : (START_STATE ? ` Start-kernel run: node 0 is the start kernel -- its source is node 0's kernel_source_path (benchmark's copy of meta.baseline.start_kernel.source_path), not meta.baseline.source_path.` : '')}`,
    INPUT_CONTRACT.meta,
    IMPL_SCHEMA,
    { node_id: nodeId, design_result: design.meta, hints: HINTS, impl_internal_budget: IMPL_INTERNAL_BUDGET },
    'Optimization Track',
  );
  if (!impl) return await haltInfra();

  if (impl.meta.build.loop_back && impl.meta.build.loop_back.requested) {
    attemptsHistory.push({ node_id: nodeId, design, impl, verify: null });
    consecutiveNoImprove += 1;
    log(`node ${nodeId} build failed (cost 0): ${impl.meta.build.loop_back.reason} -- looping back to design_agent. consecutiveNoImprove=${consecutiveNoImprove}`);
    continue; // budgetUsed unchanged
  }

  // Escape hatch: impl_agent set ref_suspected=true (non-numerical hard
  // evidence the frozen reference is corrupt). The workflow HALTS for a
  // human -- agents never investigate the reference's provenance themselves
  // (see impl_agent.md's "The golden ULT's reference is GROUND TRUTH" rule).
  if (impl.meta.ref_suspected) {
    await persistLedger();
    await generateReport(null);
    return {
      final_status: 'halted_reference_suspected',
      ...profilingFields(),
      ref_suspicion_reason: impl.meta.ref_suspicion_reason || '(no reason given)',
      nodes_created: nodeCounter,
      budget_used: budgetUsed,
      max_budget: MAX_ATTEMPTS,
      run_mode: RUN_MODE,
      freq_restored: CLOCK_STATE.restored,
      post_run_required_step: REQUIRED_POST_RUN_STEP,
    };
  }

  const verify = await runStep(
    'verify_agent',
    `Design Loop, node ${nodeId}. Compile IMPL_RESULT's candidate (pure C++ host + SYCL-ESIMD, same toolchain as impl_agent -- you never see or need pipeline_type) into a standalone exe ULT (for node_type="sweep", into every config in a grid you choose yourself over IMPL_RESULT.tunable_interface's parameters -- design_agent never decides the grid). Check correctness against meta.tolerance FIRST -- a wrong-answer candidate is never "improved" regardless of speed. Only if correctness passes, measure perf at warmup=20/iters=500-1000 against BOTH REPRODUCED_BASELINE.perf.latency_ms (drives target_speedup/verified) and base_node_id's own optimized_ms (drives speedup_over_base/accepted -- a purely local tree-growth signal). If correctness passes and speedup_over_base < 0.8, ALSO re-measure base_node_id's own already-compiled ULT in this same run per your role file's same-verify base recheck step (report it as verify.base_recheck -- no separate recheck round-trip). Gate thresholds come from INPUT_CONTRACT.meta.optimization_strategy (default target_speedup=1.1, partial_credit_speedup=1.03). Update workflow/.memory/<kernel.name>/nodes/${nodeId}.json with your verify section (never touching design/impl's fields already there), and copy the finished node file to <TRACE_DIR>/memory_tree/${nodeId}.json.${SUPPORT_CASES.length ? ` The contract has support_cases (${SUPPORT_CASE_NAMES.join(', ')}): when the focus passes, run workflow/tools/run_shape_cases.py on this node's kernel_slot.cpp over ALL cases and report support_check (verify_agent.md "Support shape cases"); a case that is wrong, missing, or more than 1.5x slower than its baseline un-accepts the node.` : ''}${BOUNDARY_CASE_NAMES.length ? (design.meta.grid_geometry_change === true ? ` This design changes the grid geometry: also run the boundary cases (${BOUNDARY_CASE_NAMES.join(', ')}) -- run_shape_cases.py over every case directory -- and report them in support_check; the driver gates them like support cases.` : ` Boundary cases exist (${BOUNDARY_CASE_NAMES.join(', ')}) but this design does not change the grid geometry: pass --exclude-prefix boundary_ to run_shape_cases.py.`) : ''}${!CLOCK_LOCKED ? ' The GPU clock is NOT locked (clock_locked=false): before accepting, run the interleaved A/B noise gate (verify_agent.md "Noise gate") and report noise_check; the driver accepts only when gain_pct > 2 x noise_pct.' : ''} profiler_level=${PROFILER_LEVEL}: ${PROFILER_LEVEL === 'none' ? 'no profiler works on this host (hw_profile_status unavailable, quoting profiler_tools).' : (PROFILER_LEVEL === 'stall_asm' ? 'collect stall sampling + asm for this node when correctness passes (hw_profile.level "stall_asm"); no counters exist on this host.' : 'collect the full profile (counters + stall + asm) when correctness passes.')}${START_STATE ? ` Start-kernel run: REPRODUCED_BASELINE.perf.latency_ms is the START KERNEL's latency${PORT_NODE ? ' -- except on this node, the start-kernel port, which is measured against the chain as usual (the driver then makes its latency the reference)' : ''}; when REPRODUCED_BASELINE.perf.chain_latency_ms is present also write perf.speedup_over_chain = chain_latency_ms / optimized_ms (verify_agent.md "Start kernel").` : ''}`,
    INPUT_CONTRACT.meta,
    VERIFY_SCHEMA,
    { node_id: nodeId, base_node_id: design.meta.base_node_id, impl_result: impl.meta, reproduced_baseline: reproduced.meta, profiler_tools: PROFILER_TOOLS, profiler_level: PROFILER_LEVEL, clock_locked: CLOCK_LOCKED, grid_geometry_change: design.meta.grid_geometry_change === true, boundary_cases: BOUNDARY_CASE_NAMES },
    'Optimization Track',
  );
  if (!verify) return await haltInfra();

  // hw_profile_status consistency (deterministic, KO issue #23): the status is
  // schema-required, but a 'collected' without a hw_profile object, or a
  // hw_profile with another status, is corrected here so the run-level
  // profiling flag and the report never claim a profile that is not there.
  if (verify.meta.hw_profile && verify.meta.hw_profile_status !== 'collected') {
    log(`node ${nodeId}: hw_profile present but hw_profile_status=${verify.meta.hw_profile_status} -- recorded as collected`);
    verify.meta.hw_profile_status = 'collected';
  } else if (!verify.meta.hw_profile && verify.meta.hw_profile_status === 'collected') {
    log(`node ${nodeId}: hw_profile_status=collected but no hw_profile object -- recorded as failed`);
    verify.meta.hw_profile_status = 'failed';
    verify.meta.hw_profile_reason = 'verify_agent reported collected but returned no hw_profile (driver correction)';
  } else if (!verify.meta.hw_profile && !verify.meta.hw_profile_reason) {
    verify.meta.hw_profile_reason = `(no reason given by verify_agent; run-level: profiler_level=${PROFILER_LEVEL}${PROFILER_LEVEL === 'full' ? '' : ', ' + profilerToolsReason()})`;
  }
  // At stall_asm / full the probe found working tools: 'unavailable' on a
  // correct node contradicts it (the hc_mix run never collected stall / asm
  // because the old boolean said "no profiler"). Recorded as failed + listed.
  if (PROFILER_LEVEL !== 'none' && verify.meta.correctness && verify.meta.correctness.passed === true
      && verify.meta.hw_profile_status !== 'collected') {
    if (verify.meta.hw_profile_status === 'unavailable') {
      verify.meta.hw_profile_reason = `driver: profiler_level=${PROFILER_LEVEL} (the director probe found working tools), so 'unavailable' is recorded as failed -- ${verify.meta.hw_profile_reason || ''}`;
      verify.meta.hw_profile_status = 'failed';
    }
    RUN_CHECKS.required_profile_missing.push({ node_id: nodeId, status: verify.meta.hw_profile_status, reason: verify.meta.hw_profile_reason || '' });
    log(`WARNING: node ${nodeId} has no profile at profiler_level=${PROFILER_LEVEL} (${verify.meta.hw_profile_status})`);
  }
  // Snapshot of verify's own flags: any driver correction below is written
  // back into the node file so a resumed pass reads the corrected verdict.
  const verifyFlagsBefore = JSON.stringify([verify.meta.accepted, verify.meta.verified, verify.meta.workflow_target_met, verify.meta.attempt_improved]);

  // fusion_scope enforcement (deterministic): a caller-required scope is a
  // contract term, so a non-compliant candidate is never accepted, whatever
  // its speed. A missing fusion_check under a required scope counts as
  // non-compliant (the count is measured, never assumed).
  // For 'mega' / 'one_kernel' the measured count is also re-checked against
  // the limit here, whatever the agent wrote in `compliant`.
  if (FUSION_SCOPE !== 'free') {
    const fc = verify.meta.fusion_check;
    const overLimit = !!(fc && MAX_KERNELS_PER_CALL !== null
      && !(typeof fc.kernels_per_call === 'number' && fc.kernels_per_call <= MAX_KERNELS_PER_CALL));
    if (!fc || fc.compliant !== true || overLimit) {
      log(`node ${nodeId}: fusion_scope=${FUSION_SCOPE}${MAX_KERNELS_PER_CALL !== null ? ` (limit ${MAX_KERNELS_PER_CALL} kernels per call per rank)` : ''} not met (${fc ? `kernels_per_call=${fc.kernels_per_call}` : 'no fusion_check reported'}) -- node not accepted`);
      if (fc && overLimit) fc.compliant = false;
      verify.meta.accepted = false;
      verify.meta.verified = false;
      verify.meta.workflow_target_met = false;
      verify.meta.attempt_improved = false;
    }
  }

  // capture_safe enforcement (deterministic), same pattern as fusion_scope.
  if (CAPTURE_SAFE) {
    const cc = verify.meta.capture_check;
    if (!cc || cc.compliant !== true) {
      log(`node ${nodeId}: capture_safe not met (${cc ? (cc.findings || []).slice(0, 3).join('; ') : 'no capture_check reported'}) -- node not accepted`);
      verify.meta.accepted = false;
      verify.meta.verified = false;
      verify.meta.workflow_target_met = false;
      verify.meta.attempt_improved = false;
    }
  }

  // support_cases enforcement (deterministic): every support shape must be
  // correct; where benchmark measured a baseline, a case more than
  // SUPPORT_MAX_SLOWDOWN x slower un-accepts the node (slower but within it is
  // a warning). The driver uses benchmark's numbers, not verify's copy.
  if (SUPPORT_CASES.length && (verify.meta.accepted === true || verify.meta.verified === true || verify.meta.workflow_target_met === true)) {
    const sc = verify.meta.support_check;
    const fails = [];
    const warns = [];
    if (!sc || !Array.isArray(sc.cases)) fails.push('no support_check reported');
    else {
      if (sc.slot_check_ok === false) fails.push('slot reads shapes from ULT_IN_SIZES / ULT_OUT_SIZES');
      const got = Object.fromEntries(sc.cases.map((c) => [c.name, c]));
      for (const n of SUPPORT_CASE_NAMES) {
        const c = got[n];
        if (!c) { fails.push(`${n}: not run`); continue; }
        if (c.correctness_passed !== true) { fails.push(`${n}: correctness failed`); continue; }
        const b = SUPPORT_BASELINE_MS[n];
        if (typeof b !== 'number') continue;
        if (!(typeof c.latency_ms === 'number')) fails.push(`${n}: no latency`);
        else if (c.latency_ms > SUPPORT_MAX_SLOWDOWN * b) fails.push(`${n}: ${c.latency_ms} ms is more than ${SUPPORT_MAX_SLOWDOWN}x the baseline ${b} ms`);
        else if (c.latency_ms >= b) warns.push(`${n}: ${c.latency_ms} ms slower than baseline ${b} ms (${(c.latency_ms / b).toFixed(2)}x)`);
      }
    }
    if (warns.length) {
      verify.meta.support_warnings = warns;
      log(`node ${nodeId}: support_cases WARNING (${warns.join('; ')})`);
    }
    if (fails.length) {
      log(`node ${nodeId}: support_cases not met (${fails.join('; ')}) -- node not accepted`);
      verify.meta.accepted = false;
      verify.meta.verified = false;
      verify.meta.workflow_target_met = false;
      verify.meta.attempt_improved = false;
    } else {
      log(`node ${nodeId}: support_cases met (${SUPPORT_CASE_NAMES.map((n) => `${n} ${sc.cases.find((c) => c.name === n).latency_ms}${typeof SUPPORT_BASELINE_MS[n] === 'number' ? `/${SUPPORT_BASELINE_MS[n]}` : ' (no baseline)'} ms`).join(', ')})`);
    }
  }

  // Boundary cases (deterministic, only for a design that changes the grid
  // geometry): the same gate as a support case -- correct, and at most
  // SUPPORT_MAX_SLOWDOWN x its baseline where one was timed.
  if (design.meta.grid_geometry_change === true && (verify.meta.accepted === true || verify.meta.verified === true || verify.meta.workflow_target_met === true)) {
    if (!BOUNDARY_CASE_NAMES.length) {
      const w = `node ${nodeId}: the design changes the grid geometry but no boundary case exists (benchmark generated none) -- edge shapes of the serving range are unchecked`;
      RUN_CHECKS.boundary_case_warnings.push(w);
      verify.meta.boundary_warning = w;
      log(`WARNING: ${w}`);
    } else {
      const sc = verify.meta.support_check;
      const got = Object.fromEntries(((sc && Array.isArray(sc.cases)) ? sc.cases : []).map((c) => [c.name, c]));
      const fails = [];
      for (const n of BOUNDARY_CASE_NAMES) {
        const c = got[n];
        if (!c) { fails.push(`${n}: not run`); continue; }
        if (c.correctness_passed !== true) { fails.push(`${n}: correctness failed`); continue; }
        const b = BOUNDARY_BASELINE_MS[n];
        if (typeof b === 'number' && !(typeof c.latency_ms === 'number' && c.latency_ms <= SUPPORT_MAX_SLOWDOWN * b)) fails.push(`${n}: ${c.latency_ms} ms vs baseline ${b} ms (limit ${SUPPORT_MAX_SLOWDOWN}x)`);
      }
      if (fails.length) {
        log(`node ${nodeId}: boundary cases not met (${fails.join('; ')}) -- node not accepted`);
        verify.meta.boundary_failures = fails;
        verify.meta.accepted = false;
        verify.meta.verified = false;
        verify.meta.workflow_target_met = false;
        verify.meta.attempt_improved = false;
      } else {
        log(`node ${nodeId}: boundary cases met (${BOUNDARY_CASE_NAMES.join(', ')})`);
      }
    }
  }

  // Noise gate (deterministic, clock not locked): the interleaved A/B gain
  // must exceed NOISE_GATE_MULT x its spread, else the node is noise_bound and
  // not counted as an improvement. Recomputed from the numbers, not from a
  // verdict verify might have written.
  if (!CLOCK_LOCKED && !PORT_NODE && (verify.meta.accepted === true || verify.meta.verified === true || verify.meta.workflow_target_met === true)) {
    const nc = verify.meta.noise_check;
    const ok = !!(nc && typeof nc.gain_pct === 'number' && typeof nc.noise_pct === 'number' && nc.gain_pct > NOISE_GATE_MULT * nc.noise_pct);
    if (!ok) {
      const why = nc ? `gain ${nc.gain_pct}% <= ${NOISE_GATE_MULT} x noise ${nc.noise_pct}% over ${nc.pairs} interleaved pairs` : 'no noise_check reported although the clock is not locked';
      log(`node ${nodeId}: noise_bound (${why}) -- not accepted`);
      verify.meta.noise_bound = true;
      verify.meta.accepted = false;
      verify.meta.verified = false;
      verify.meta.workflow_target_met = false;
      verify.meta.attempt_improved = false;
      RUN_CHECKS.noise_bound_nodes.push({ node_id: nodeId, reason: why });
    }
  }

  // In-tree A/B (P0-2): a NEW best node is re-timed once with the pipeline's own
  // isolated cold bench before the search builds on it. A gain that does not
  // reproduce there down-weights the node (not accepted / not verified) and
  // goes into the ledger so design changes direction.
  if (IN_TREE_AB && !PORT_NODE && AB_STATE.available && AB_STATE.runs < IN_TREE_AB_MAX
      && verify.meta.accepted === true && verify.meta.correctness && verify.meta.correctness.passed === true
      && nodeSpeedup(verify.meta) >= STRATEGY.partial_credit_speedup && nodeSpeedup(verify.meta) > bestAcceptedSpeedup()) {
    await runInTreeAB(nodeId, design, impl, verify);
  }

  // Start-kernel runs: the second yardstick (over the chain), from the
  // driver's own numbers.
  if (START_STATE && START_STATE.chain_ms && verify.meta.perf && typeof verify.meta.perf.optimized_ms === 'number' && verify.meta.perf.optimized_ms > 0) {
    verify.meta.perf.speedup_over_chain = START_STATE.chain_ms / verify.meta.perf.optimized_ms;
  }

  attemptsHistory.push({ node_id: nodeId, design, impl, verify });
  if (JSON.stringify([verify.meta.accepted, verify.meta.verified, verify.meta.workflow_target_met, verify.meta.attempt_improved]) !== verifyFlagsBefore) {
    await patchNodeVerdict(nodeId, verify.meta);
  }

  // Start-kernel port node: a correct port becomes the reference (never a
  // win); a failed one is retried up to START_PORT_MAX_TRIES times.
  if (PORT_NODE && !verify.meta.ref_suspected) {
    if (verify.meta.correctness && verify.meta.correctness.passed === true && verify.meta.perf && verify.meta.perf.optimized_ms > 0) {
      applyStartPortRebase(verify.meta, nodeId);
      await writeStartReference();
    } else {
      START_STATE.port_fails += 1;
      log(`node ${nodeId}: start-kernel port failed (${START_STATE.port_fails}/${START_PORT_MAX_TRIES})`);
    }
  }

  // Escape hatch, same contract as impl_agent's: halt for a human instead of
  // letting verify_agent investigate the reference's provenance.
  if (verify.meta.ref_suspected) {
    await persistLedger();
    await generateReport(null);
    return {
      final_status: 'halted_reference_suspected',
      ...profilingFields(),
      ref_suspicion_reason: verify.meta.ref_suspicion_reason || '(no reason given)',
      nodes_created: nodeCounter,
      budget_used: budgetUsed,
      max_budget: MAX_ATTEMPTS,
      run_mode: RUN_MODE,
      freq_restored: CLOCK_STATE.restored,
      post_run_required_step: REQUIRED_POST_RUN_STEP,
    };
  }

  if (!verify.meta.correctness.checked) {
    consecutiveNoImprove += 1;
    log(`node ${nodeId} verify harness failed to compile (cost 0) -- looping back to design_agent. consecutiveNoImprove=${consecutiveNoImprove}`);
    continue; // budgetUsed unchanged
  }

  const costMultiplier = design.meta.direction_class === 'macro' ? MACRO_COST : 1;
  budgetUsed += (verify.meta.correctness.passed ? 1.0 : 0.5) * costMultiplier;
  consecutiveNoImprove = verify.meta.accepted === true ? 0 : consecutiveNoImprove + 1;
  log(`node ${nodeId} (${design.meta.node_type}/${design.meta.direction_class}, base=${design.meta.base_node_id}): correctness.passed=${verify.meta.correctness.passed}, accepted=${verify.meta.accepted}, workflow_target_met=${verify.meta.workflow_target_met}, speedup_over_baseline=${verify.meta.perf && verify.meta.perf.speedup_over_baseline}, budgetUsed=${budgetUsed}/${MAX_ATTEMPTS}, consecutiveNoImprove=${consecutiveNoImprove}`);

  // Early-exit lock (deterministic JS): 3 consecutive functionally-incorrect
  // attempts AND no correct attempt ever -> the tree is dead (every candidate
  // fails the golden-ULT correctness gate), halt with a final report instead
  // of burning the remaining budget.
  if (verify.meta.correctness.passed === true) {
    consecutive_incorrect = 0;
    had_any_correct = true;
  } else {
    consecutive_incorrect += 1;
  }
  if (!had_any_correct && consecutive_incorrect >= 3) {
    log(`early exit: ${consecutive_incorrect} consecutive functionally-incorrect attempts and no correct attempt ever -- halting with a final report (budget ${budgetUsed}/${MAX_ATTEMPTS} used)`);
    await persistLedger();
    await generateReport(null);
    return {
      final_status: 'halted_no_correct_attempt',
      ...profilingFields(),
      ...controlFields(),
      consecutive_incorrect,
      nodes_created: nodeCounter,
      budget_used: budgetUsed,
      max_budget: MAX_ATTEMPTS,
      run_mode: RUN_MODE,
      freq_restored: CLOCK_STATE.restored,
      post_run_required_step: REQUIRED_POST_RUN_STEP,
      // Human-facing diagnosis for a dead tree. Agents are forbidden from
      // questioning the reference, so the driver surfaces the three places
      // a systematic func-failure actually originates (the benchmark gates
      // above should have caught #2; #1 is a contract-tuning question).
      human_hints: [
        'Every attempt failed the golden-ULT correctness gate. Check, in order:',
        '1. meta.tolerance too strict for this output dtype (near-zero softmax outputs need the 1e-4 floor -- verify ULT_TOL_VALUE in the frozen ult_config.h).',
        '2. The frozen reference bin output.bin is trustworthy: benchmark_agent must have reported output_matches_buffers=true (reference_impl branch) or baseline_correctness.passed=true (existing_kernel branch) -- if either gate was skipped or false, the ref itself is suspect.',
        '3. The design/impl direction itself: candidates genuinely wrong (compare a candidate output bin against the reference bin manually).',
      ],
    };
  }

  // Structural-direction ledger bookkeeping (deterministic JS merge onto the in-memory
  // `ledger` array declared above -- design_agent proposes ledger_action, the driver applies
  // it; see docs/design-loop-tree-search.md and structural-direction-management/SKILL.md).
  const la = design.meta.ledger_action;
  if (la && la.action !== 'none') {
    let entry = ledger.find((e) => e.node_id === la.ledger_node_id);
    if (!entry) {
      entry = { node_id: la.ledger_node_id, direction_class: 'macro', follow_up_budget_granted: 0 };
      ledger.push(entry);
    }
    if (la.direction_summary) entry.direction_summary = la.direction_summary;
    if (la.hardware_signal_diff) entry.hardware_signal_diff = la.hardware_signal_diff;
    if (la.next_action_hint) entry.next_action_hint = la.next_action_hint;
    entry.last_touched_node_id = nodeId;

    if (la.action === 'create') {
      // kernel_roofline_roi.tier means "ROI POTENTIAL", not "achievement level" -- tier="low"
      // is near the roofline ceiling already (little further ROI), tier="high" is far from it
      // (lots of realistic headroom, high ROI) -- see roofline_calc.py's own comments. So the
      // generous cap goes to "high", not "low".
      const TIER_PCT = { high: 0.6, mid: 0.4, low: 0.2 };
      // Anchor tier = the CURRENT BEST-KNOWN node's tier (highest speedup_over_original_baseline
      // among accepted:true nodes so far) -- NOT the regressed macro node's own tier. A fresh
      // regression is slow by definition, so its own roofline_pct reads artificially low ("lots
      // of headroom") regardless of whether the direction is actually promising. The best-known
      // node's tier answers the right question: how much realistic headroom is left in this
      // kernel overall, given the best solution found so far.
      const acceptedSoFar = attemptsHistory.filter((a) => a.verify && a.verify.meta.accepted === true);
      const bestSoFar = acceptedSoFar.length > 0
        ? acceptedSoFar.reduce((a, b) => (b.verify.meta.perf.speedup_over_baseline > a.verify.meta.perf.speedup_over_baseline ? b : a))
        : null;
      const anchorTier = (bestSoFar && bestSoFar.verify.meta.perf.kernel_roofline_roi && bestSoFar.verify.meta.perf.kernel_roofline_roi.tier) || 'mid';
      const tierCeiling = TIER_PCT[anchorTier] * MAX_ATTEMPTS;
      entry.follow_up_budget_cap = Math.min(la.follow_up_budget_cap || tierCeiling, tierCeiling);
    }
    if (la.action === 'create' || la.action === 'follow_up' || la.action === 'graft_comeback') {
      entry.follow_up_budget_granted += (verify.meta.correctness.passed ? 1.0 : 0.5) * costMultiplier;
    }

    // Driver-owned override: 'validated' is objective (workflow_target_met), never design_agent's call.
    entry.status = (verify.meta.workflow_target_met === true) ? 'validated' : (la.status || entry.status || 'promising_unfinished');

    log(`ledger[node ${la.ledger_node_id}] action=${la.action} status=${entry.status} follow_up_budget_granted=${entry.follow_up_budget_granted}${entry.follow_up_budget_cap !== undefined ? ` cap=${entry.follow_up_budget_cap}` : ''}`);

    // Persist immediately (audit G3): the exit paths below also persist, but a
    // mid-run crash (manual stop, process kill, quota freeze) must not lose the
    // whole ledger -- this one small write per mutated macro entry keeps the
    // disk copy current so a resumed pass can load it back.
    await persistLedger();
  }

  // Script-controlled env-drift gate (deterministic JS, not agent judgment -- see
  // envDriftCheck below): a >20% regression against the base node's own optimized_ms
  // could be a real design regression, OR GPU clock/thermal drift making the whole
  // measurement untrustworthy. Only correctness-passed nodes with a real perf number
  // are eligible -- a build/correctness failure is never "a regression" in this sense.
  // Clock-delta note (deterministic, report-only): on a power-capped GPU an
  // XMX-heavy candidate can run at a lower clock than its base under the same
  // cap. A >10% act_freq gap means the speedup mixes design and clock -- say so
  // in the log; envDriftCheck below still decides about halting.
  {
    const baseEntry = attemptsHistory.find((a) => a.node_id === design.meta.base_node_id && a.verify);
    const fNode = verify.meta.perf && verify.meta.perf.act_freq_mhz;
    const bv = baseEntry && (baseEntry.verify.meta || baseEntry.verify); // live envelope or resumed node record
    const fBase = bv && bv.perf && bv.perf.act_freq_mhz;
    if (typeof fNode === 'number' && typeof fBase === 'number' && fBase > 0 && Math.abs(fNode - fBase) / fBase > 0.10) {
      log(`node ${nodeId} clock delta: ${fNode.toFixed(0)} MHz vs base node ${design.meta.base_node_id} ${fBase.toFixed(0)} MHz (${(100 * (fNode - fBase) / fBase).toFixed(1)}%) -- speedup_over_base mixes design and clock; compare roofline_pct (measured clock) too`);
    }
  }
  if (verify.meta.correctness.passed && verify.meta.perf && typeof verify.meta.perf.speedup_over_base === 'number' && verify.meta.perf.speedup_over_base < 0.8) {
    const drift = await envDriftCheck(nodeId, design.meta.base_node_id, verify.meta);
    log(`node ${nodeId} regression env-check: ${drift.summary}`);
    if (drift.halt) {
      await persistLedger();
      await generateReport(null);
      return {
        final_status: 'halted_environment_drift',
        ...profilingFields(),
        ...controlFields(),
        nodes_created: nodeCounter,
        budget_used: budgetUsed,
        max_budget: MAX_ATTEMPTS,
        run_mode: RUN_MODE,
        freq_restored: CLOCK_STATE.restored,
        env_drift_diagnostics: drift.diagnostics,
        post_run_required_step: REQUIRED_POST_RUN_STEP,
      };
    }
  }

  // Universal roofline-ceiling early stop (fires regardless of STRATEGY.mode -- see
  // checkRooflineCeiling above). Never surfaced to design_agent.
  if (verify.meta.correctness.passed && typeof verify.meta.perf.roofline_pct === 'number' && verify.meta.perf.roofline_pct >= ((INPUT_CONTRACT.meta.optimization_strategy && INPUT_CONTRACT.meta.optimization_strategy.roofline_ceiling_pct) || 97)) {
    const ceiling = await checkRooflineCeiling(nodeId, verify.meta);
    if (ceiling.confirmed) {
      log(`node ${nodeId} confirmed at ${ceiling.median_pct.toFixed(1)}% of roofline across 3 rechecks -- stopping search, proceeding to integration`);
      rooflineCeilingWinner = { design, impl, verify };
      break; // fires regardless of STRATEGY.mode
    }
    log(`node ${nodeId} roofline_pct >= ceiling on first measurement but NOT confirmed (median ${ceiling.median_pct.toFixed(1)}%) -- treating as measurement noise, continuing search`);
  }

  if (STRATEGY.mode === 'stop_at_threshold' && verify.meta.workflow_target_met === true) {
    break;
  }
}

// Start-kernel runs: the budget ran out before any port was verified -- there
// is no reference, so nothing can be delivered.
if (START_STATE && START_STATE.mode === 'port_pending') {
  return await haltStartPortFailed(`budget spent before a start-kernel port was verified (${START_STATE.port_fails} failed port attempt(s))`);
}
// Start-kernel runs: a roofline-ceiling stop on a node that does not beat the
// start kernel (e.g. the port node itself: the start kernel is already at the
// ceiling) delivers nothing new.
if (START_STATE && rooflineCeilingWinner) {
  const wm = rooflineCeilingWinner.verify.meta;
  const s = wm.perf && wm.perf.speedup_over_baseline;
  if (wm.start_kernel_port === true || !(typeof s === 'number' && s > 1.0)) {
    log(`roofline-ceiling stop on a node that does not beat the start kernel (speedup_over_baseline=${s}) -- the start kernel is already at the ceiling; nothing to integrate`);
    rooflineCeilingWinner = null;
    START_STATE.at_ceiling = true;
  }
}

// Pick the winning node. If the roofline-ceiling early stop fired above,
// rooflineCeilingWinner is pre-set and takes priority over the normal
// best-qualifying selection entirely (regardless of its own workflow_target_met --
// being at the hardware ceiling is treated as a stronger success criterion than
// an arbitrary configured target_speedup). Otherwise: the qualifying
// (verified=true) entry with the highest speedup_over_baseline. In
// stop_at_threshold mode this is normally just the node that broke the loop
// above; in exhaust_budget_pick_best mode this scans every node grown across
// the whole budget.
const qualifying = attemptsHistory.filter((a) => a.verify && a.verify.meta.verified === true);
let design = null, impl = null, verify = null;
if (rooflineCeilingWinner) {
  ({ design, impl, verify } = rooflineCeilingWinner);
  log(`Design Loop finished: node ${nodeCounter} pre-selected as the winner via the roofline-ceiling early stop, bypassing normal best-of-budget selection.`);
} else if (qualifying.length > 0) {
  const best = qualifying.reduce((a, b) => (
    (b.verify.meta.perf.speedup_over_baseline > a.verify.meta.perf.speedup_over_baseline) ? b : a
  ));
  if (best.impl === null && bestPriorNodeFull && bestPriorNodeFull.node_id === best.node_id) {
    // The winner is a node verified in a PRIOR pass -- this pass's lightweight
    // reconstruction only carries the selection stats. Wrap the full
    // design/impl/verify sections returned by resume_state_scan so integration
    // has the real candidate source (audit B4).
    design = { envelope_version: '1.0', agent: 'design_agent', run_id: RUN_ID, step: 0, meta: bestPriorNodeFull.design || {}, description: '' };
    impl = { envelope_version: '1.0', agent: 'impl_agent', run_id: RUN_ID, step: 0, meta: bestPriorNodeFull.impl || {}, description: '' };
    verify = { envelope_version: '1.0', agent: 'verify_agent', run_id: RUN_ID, step: 0, meta: bestPriorNodeFull.verify || {}, description: '' };
    log(`Design Loop finished: picked prior-pass node ${best.node_id} as the best of ${qualifying.length} qualifying node(s) across the whole run (speedup_over_baseline=${verify.meta.perf.speedup_over_baseline}).`);
  } else {
    design = best.design; impl = best.impl; verify = best.verify;
    log(`Design Loop finished: picked node ${best.node_id} as the best of ${qualifying.length} qualifying node(s) (speedup_over_baseline=${verify.meta.perf.speedup_over_baseline}).`);
  }
}

if (!verify || (verify.meta.verified !== true && !rooflineCeilingWinner)) {
  const measured = attemptsHistory.filter((a) => a.verify && a.verify.meta.perf);
  const bestPartial = measured.length > 0
    ? measured.reduce((a, b) => (b.verify.meta.perf.speedup_over_baseline > a.verify.meta.perf.speedup_over_baseline ? b : a))
    : null;
  await persistLedger();
  await generateReport(null); // no winner to highlight -- the loop never produced a qualifying node
  // Start-kernel runs: no node beat the start kernel at all -> say so
  // explicitly instead of a generic exhaustion (and never deliver a node
  // that is slower than the kernel the run started from).
  const startBeaten = START_STATE
    ? measured.some((a) => a.verify.meta.start_kernel_port !== true && a.verify.meta.correctness && a.verify.meta.correctness.passed === true
      && typeof a.verify.meta.perf.speedup_over_baseline === 'number' && a.verify.meta.perf.speedup_over_baseline > 1.0)
    : true;
  if (!startBeaten) {
    return {
      final_status: 'no_gain_over_start',
      ...profilingFields(),
      ...controlFields(),
      start_reference: { ...startReferenceSummary(), ...(START_STATE.at_ceiling ? { at_roofline_ceiling: true } : {}) },
      nodes_created: nodeCounter,
      budget_used: budgetUsed,
      max_budget: MAX_ATTEMPTS,
      run_mode: RUN_MODE,
      freq_restored: CLOCK_STATE.restored,
      best_partial_attempt: bestPartial ? { node_id: bestPartial.node_id, verify: bestPartial.verify } : null,
      post_run_required_step: REQUIRED_POST_RUN_STEP,
    };
  }
  return {
    final_status: callerStop ? 'stopped_by_caller' : 'design_loop_exhausted',
    ...profilingFields(),
    ...controlFields(),
    ...(START_STATE ? { start_reference: startReferenceSummary() } : {}),
    nodes_created: nodeCounter,
    budget_used: budgetUsed,
    max_budget: MAX_ATTEMPTS,
    run_mode: RUN_MODE,
    freq_restored: CLOCK_STATE.restored,
    best_partial_attempt: bestPartial ? { node_id: bestPartial.node_id, verify: bestPartial.verify } : null,
    // Lite-mode escalation (user_discipline.md Rule 11): a lite budget is small
    // on purpose, so exhausting it is an expected outcome, not a dead end.
    ...(LITE ? {
      lite_mode_escalation: `Lite mode spent its whole ${MAX_ATTEMPTS}-attempt budget without a qualifying node. To keep searching `
        + `from this same tree, relaunch with Workflow({resumeFromRunId}) and the SAME input_contract plus a bumped `
        + `resume_epoch (Rule 3): the resume runs in full mode automatically (max_budget=${FULL_MAX_ATTEMPTS}, `
        + `impl_internal_budget=${FULL_IMPL_INTERNAL_BUDGET}, macro=2x; the lite nodes are re-costed at full-mode rates). `
        + `Or start a fresh run_id with lite_mode removed or an explicit budget.attempts=N.`,
    } : {}),
    post_run_required_step: REQUIRED_POST_RUN_STEP,
  };
}

// ===========================================================================
// PHASE: Integrate
// ===========================================================================
phase('Integrate');

// integration_agent builds and runs the candidate itself (Bash), per its own
// role file -- it is not a separate agentType:'kernel-runner' sub-step. Its
// commit is gated only on verify_agent's kernel-level `verified: true`
// (>=1.1x + correctness); it does not re-run a full E2E benchmark as a
// blocking gate -- that validation (and any revert decision) belongs to
// whoever operates the target pipeline, outside this workflow.
const integration = await runStep(
  'integration_agent',
  `Decide whether to integrate the winning candidate (pipeline_type=${PIPELINE_TYPE}). ${rooflineCeilingWinner ? 'This node was pre-selected because it confirmed at the roofline ceiling (see meta.perf.roofline_pct), a stronger success criterion than the configured target_speedup, even if VERIFY_RESULT.verified is not true.' : `VERIFY_RESULT.verified===true and speedup_over_baseline>=${STRATEGY.target_speedup}x, so a real candidate exists`} -- it is the best node found across the whole search tree (strategy=${STRATEGY.mode}) -- write the target pipeline's integration/wiring code for it yourself, then build and run per your role file's steps, then decide. Your commit target and wiring procedure both branch on pipeline_type.${START_STATE ? ` Start-kernel run: speedup_over_baseline is over the start kernel (${START_STATE.latency_ms} ms, ${START_KERNEL.source_path}); report it as speedup_over_start and the chain speedup (verify.perf.speedup_over_chain) as speedup_over_chain (integration_agent.md "Start kernel").` : ''}`,
  verify.meta,
  OUTPUT_CONTRACT_SCHEMA,
  { input_contract: INPUT_CONTRACT, impl_result: impl.meta, pipeline_type: PIPELINE_TYPE },
  'Integrate',
);

const winningNodeId = rooflineCeilingWinner
  ? nodeCounter
  : (qualifying.length > 0
    ? qualifying.reduce((a, b) => (b.verify.meta.perf.speedup_over_baseline > a.verify.meta.perf.speedup_over_baseline ? b : a)).node_id
    : null);

await persistLedger();
await generateReport(winningNodeId);

return {
  // rooflineCeilingWinner takes priority: a human reading the run's result should be able to
  // tell this stopped early because the hardware ceiling was already reached, not because it
  // hit a normal stop_at_threshold/exhaust_budget outcome -- integration.meta.status (the
  // functional-integration verdict) is still available inside output_contract below.
  final_status: rooflineCeilingWinner ? 'stopped_roofline_ceiling' : integration.meta.status,
  ...profilingFields(),
  ...controlFields(),
  ...(START_STATE ? { start_reference: startReferenceSummary(), winner_speedup_over_start: verify.meta.perf.speedup_over_baseline, winner_speedup_over_chain: verify.meta.perf.speedup_over_chain || null } : {}),
  nodes_created: nodeCounter,
  budget_used: budgetUsed,
  max_budget: MAX_ATTEMPTS,
  run_mode: RUN_MODE,
  freq_restored: CLOCK_STATE.restored,
  winning_node_id: winningNodeId,
  output_contract: integration,
  post_run_required_step: REQUIRED_POST_RUN_STEP,
};
