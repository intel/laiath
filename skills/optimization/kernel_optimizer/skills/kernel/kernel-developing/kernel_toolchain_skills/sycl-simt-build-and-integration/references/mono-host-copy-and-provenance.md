# Mono host-copy gaps and evidence from the actual run

Source: 2026-11-16 session 6, FP8 mono, TP2, FP16/BF16, short/long context, normal XPU
Graph. An A/B/A with the same native code/framework, changing only the launch environment, gained in
these configs, and the workers' actual environment, state and generated output were checked. It is not
a universal gain for every driver/model.

## 1. When the kernel gains but E2E still has a large gap, look at input H2D

When freezing the reference implementation, put platform initialization, worker startup and input
copies into the coverage table together. The requested path of one public reference uses the process
settings below; the path of another local model did not hit that initialization code:

```bash
NEOReadDebugKeys=1 ExperimentalCopyThroughLock=0 <original test command>
```

This is a **process-level** config still to be verified. It must enter the worker environment before
XPU/driver initialization. Keep any value the user set explicitly, and record the original value. Do not
modify shared global driver config or other services. Log only the needed keys; avoid dumping the whole
environment.

Reference: the platform-initialization source in [vLLM PR65566](https://github.com/vllm-project/vllm/pull/65566).
Its historical comment attributes the problem to waits on small in-order CPU copies, and points to the
compute-runtime fix `eb81cf6`. This does not state whether the currently installed package already
contains the fix; first check the actual driver version/source and the effective path. An environment
that contains the fix or uses a different copy path may not need this setting; re-compare in that case.
The mechanism explanation from the reference source and the local causal A/B/A support each other, but
that is not the same as having a local hardware queue trace.

## 2. Verify the environment variables separately, so the gain is not misattributed

1. Fix the same library, framework, checkpoint/config, prompt, Graph, worker/card mapping and sampling
   conditions, and change only these two keys. In every leg, check the actual values on all workers.
2. Original environment A1 → new environment B → original environment A2, with the same warmup and
   measured round counts. Keep the raw values, outputs and baseline drift. If kernel/framework changes
   also came before or after, do a separate direct cumulative comparison of start point → final
   combination.
3. In the new environment, additionally verify representative changed-input Graph/mixed states, the
   actual complete JIT ISA and model quality. Old tests not re-run in the new environment must be
   marked explicitly as historical evidence; do not call it "the full suite passed again".

This kind of gain belongs to the host submission/driver path; do not relabel it as a kernel L1 gain. A
device event interval may contain submission gaps. Frontend TPOT and the event times of a decoder frozen
in another process cannot be strictly subtracted to get CPU scheduling time. When hardware counters are
unavailable, keep unknown.

## 3. Confirm that what is loaded is the version you tested

- Record the actual Python import, native SO/dependencies, ABI, source closure, build arguments and hash.
  AOT/JIT dumps must correspond to the actually selected complete kernel, not an unselected candidate
  with the same name.
- Compare the complete code and resources. Only regions declared before the comparison and proven not to
  affect execution may be normalized. Do not ignore argument offsets, and do not widen the mask after a
  control fails.
- A control template with unchanged source may be rescheduled; a control with identical complete code may
  also regress when measured. For the former, look at the real scope of impact; the latter must not be
  attributed to noise without locating the cause.
- The user may choose FP16 first, accept a small BF16 regression, or keep the best per dtype separately.
  Deliver according to the current choice, and bind each set of performance numbers to its exact
  artifact. A unified version does not inherit another version's best numbers.
- If the released source was rewritten by a formatter, build arguments or ABI, re-check whether it is
  still the qualified code. A successful build/commit and historical verification cannot replace
  verifying the actually loaded version.

## 4. Experiment boundaries on shared cards

Confirm the physical device and the in-process logical index, and wait for occupied resources to be
released. On some stacks, Sysman enumeration still opens other DRM nodes after the affinity mask is set.
Opening a node does not mean compute runs there, but the mask alone also cannot support a claim that the
process touches only the selected device.

Only when strict isolation is needed and enumeration really goes out of bounds, evaluate a process-private
mount namespace; the implementation tested before needed a recursive bind to keep nested device mounts.
Before use, verify that the target card is visible and the physical mapping; do not change global device
nodes. Ordinary experiments do not adopt this mechanism by default. Stop only your own jobs. At the end,
keep the source/scalar/ISA evidence the next round really needs; do not copy large libraries or models
again.
