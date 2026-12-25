# Debug decision tree: choosing a method, did the code reach this point

Moved from `skills/debug/debug_decision_tree/SKILL.md`, unchanged; original heading below.

### Choosing a method: did the code reach this point

When the question is "did the code reach this point", pick the cheapest method that
answers it without disturbing what you are chasing:

- **Existing logs or counters**: read them first. Free, no timing change; use when a
  log line, metric or counter already sits on the path.
- **Log line + rebuild**: add a print at the point and rebuild. The cost of a rebuild
  (minutes for a Rust or SYCL target, longer when it needs the GPU box or a fresh
  image) is paid once and the line stays in the run; use when the failure
  reproduces on every run and the process is not live, or when attaching is not
  allowed. It changes timing slightly and needs a re-run.
- **`proc_snapshot.py probe`** (live_capture SKILL): a gdb `dprintf` or cdb
  print-and-continue breakpoint on the running process, bounded by hit count and
  duration, detaches cleanly. No rebuild; use when the process is live or the
  rebuild is costly. Each hit stops a thread for one print, so it is
  timing sensitive: never attach on the race path where attaching hides or moves the bug
  (use logs, counters and the race branches there; at the failure-handling point after
  the event fired it is allowed), and it needs symbols for the
  location. It attaches only to a process we started (one we started via `launch
  --case-tag` or the case's own tree); never a tenant's or a system process.

Order: existing logs or counters, then a probe on a live process we started, then
a log line + rebuild; reverse the last two when timing sensitivity rules out
attaching. `end=duration` with zero hits only says "not reached in that window".
