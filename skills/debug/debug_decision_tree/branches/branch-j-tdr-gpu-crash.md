# Branch J — GPU crash / Windows TDR / driver watchdog → gather-tdr-info, not this tree

- **Symptom**: GPU-side crash, a Windows TDR, or a driver watchdog event —
  with a dump artifact present (`C:\Windows\LiveKernelReports\WATCHDOG\*.dmp`
  or a `WER\ReportQueue\Kernel_*` report). Distinct from a **host-side** hang
  where the process is otherwise alive and `/health`/`/ready` still respond
  ([Branch H](branch-h-hang-timeout.md)) — that's a different symptom with a
  different owner.
- **Decision**: Do NOT walk the rest of this tree. Invoke
  `gather_tdr_info_skill` (`embargo/skills/debug/gather_tdr_info_skill/SKILL.md` (internal only))
  directly on the dump.
- **Why**: The ruling for this symptom class doesn't live in this tree — it
  lives in `gather_tdr_info_skill`, which produces the structured
  `analysis_report.json`/`.md` (classification, faulting engine, fences,
  INSTDONE, faulting instruction, page-fault details) that is ground truth
  for a GPU crash. That's a different analysis engine (OS/driver dump
  parsing) than anything this tree's branches reason about (model forward-
  pass state). Conflating "GPU crashed" with a host-side hang and walking
  Branch H instead sends you down the wrong tool entirely.
- **Windows: user-mode dump + correlation (live-capture, audit R2)**: the WATCHDOG dump only shows the
  kernel side; the host side is the laiath-api **user-mode** dump taken by `capture_windows` before the
  process is killed (`procdump64 -accepteula -mm|-ma`, then offline `cdb -z`). The harness records it as a
  `CAPTURE kind=hang|devlost|crash ... dir=<capture dir>` line. Join the two:
  `python embargo/skills/debug/gather_tdr_info_skill/gather_tdr_info.py auto --since <epoch> --host-capture <capture dir>` (internal only)
  (the capture DIR, which holds `summary.json`; `<epoch>` = the run start). The report gains a
  `correlation` block with keys `image_match` (`faulting_engine.ProcessImageName` vs the laiath-api image),
  `pid_match` (`page_fault_details.process_id` vs the captured pid), `host_last_submission` (the host's last
  submission frame) against `faulting_instruction` / `compute_walker_index` (COMPUTE_WALKER #n), and
  `kernel_name` (null unless a host trace exists). Only a matching `image_match` / `pid_match` makes the
  dump this run's; a WATCHDOG dump older than `--since` is not.
- **Linux: no TDR (devcoredump)**: there is no WATCHDOG dump on Linux. On DEVICE_LOST or a suspected GPU
  hang run `proc_snapshot.py gpu --since <epoch> [--tree <PID> | --case-tag <T>] --out <DIR>`; it reads the
  xe devcoredump (`/sys/class/devcoredump/devcd*/data`, readable by root; first dump wins and expires (60 min on recent xe
  per the driver; the generic devcoredump default is 5 min, so collect promptly and do not rely on 60) and never write to `data`) and joins its `Process: <comm> [<pid>]` header to the
  host stacks. Status tokens: `ok`, `partial` (e.g. no-root), `none`, `blocking-old-dump` (an older dump
  holds the slot; clearing is host-side root, report it), `gpu-spin`. A never-ending SYCL kernel produces
  NO dump (xe long-running queues have timeout 0): `gpu-spin` (fdinfo `drm-cycles-*` growth between two reads)
  plus host stacks in `queueFinish` / wait is the evidence. Not possible: EU-level kernel debugging on xe.
- **Linux: which buffer / kernel faulted** (most xe faults leave NO devcoredump, only journal lines): use
  `skills/debug/xe_gpu_fault/SKILL.md`. Run the workload under `run_with_trace.sh` (L0 tracing shim records USM
  alloc/free + launches), then `xe_fault.py --trace <jsonl> --since <epoch> --pid <host pid>`. It places the journal
  `Faulted Address` (48-bit GPU VA) on a buffer (out-of-bounds distance, before/after, UAF, wild) and ranks the
  launched kernels. `proc_snapshot.py gpu` runs it too (`xe_fault` key in `gpu.json`). Small overruns hit the
  neighbour buffer silently and do not fault.
- **Caveat**: Treat the skill's own `analysis`/`root_cause_hypothesis`
  fields as one more input to weigh, not an authoritative verdict — the same
  "is the failure signal itself trustworthy" scrutiny applies to its
  heuristics as to any other gate (see `debug.md`'s Step 1 note on this).

- **Faults without a dump artifact (kernel journal / tripwire only).** When a
  new feature's case shows GPU page faults in the kernel journal:
  1. **Reproduce with the new knob OFF first.** Same fault with the feature
     off means it is pre-existing and the feature is not the cause (10-20 V24:
     AR with 2 concurrent sessions under SSD offload faulted at NULL+offset
     with the CPU path off; the batched-decode path lacked the SSD streaming
     branch that single decode and both verify paths have). Then compare the
     sibling code paths for the missing branch (invariant sweep).
  2. **Attribute journal fault lines by timestamp.** The box journal is UTC;
     convert before matching a line to a case window. 10-20 V30: 198 `Fault
     response` lines blamed on V30 were V24's, 3 hours earlier. Nothing after
     the engine reset line.
  3. Cross-check the tripwire event log and trip file with the journal before
     treating a fault as real or as a tripwire false positive.

**Neighbour reset leaves a hung process (Linux xe).** A process stuck in `zeEventHostSynchronize` with no `Faulted Address`/`Timedout job` for its own pid may be the victim of another process's engine reset. Capture it first (`proc_snapshot.py hang --tree <PID>`; never kill before that), then analyse the *other* pid's `Timedout job` with `skills/debug/xe_gpu_fault/SKILL.md` (section "A GPU process that hangs instead of faulting").
