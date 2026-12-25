# platform-measure

Fill the `platforms[]` entry of a task's `scope/scope.json` from the local GPU instead of by hand.

## Device query (implemented)

```
python .laiath/scripts/platform_measure.py --id <id> --kind iGFX|dGFX [--input sycl.txt] [--device N]
```

- `python .laiath/scripts/platform_measure.py declare --task <task-dir> --id <id> --os linux|windows --exec local|remote:<ref> --quote <text> [--measure]` writes `<task>/platforms-input.json` (never confirms). It runs before scope (S1 precedes S3); `--measure` merges this device query.
- Runs `sycl-ls --verbose` (or reads `--input`), picks the Nth `Type: gpu` device block, prints one JSON entry.
- Entry shape: `{id, kind, offload_tiers (derived from kind: iGFX 2, dGFX 3), source: "tool", memory_gb?, eu_count?, pcie_link?}`; it follows the `platforms[]` schema in `.laiath/scripts/scope_validate.py`.
- `declare` reuses an existing profile id from `.laiath/platforms/`; an unknown id exits 2 unless `--new-profile` (first-time platform).
- A field whose key is absent from the sycl-ls text is left out, never written as 0.
- Exit 2: no GPU device block, or `sycl-ls` not on PATH (source the oneAPI env first).
- Keys parsed: `Global memory size`, `Max compute units`, `PCI express link`. The last key is an assumption; check it against real `sycl-ls --verbose` output on the target box.
- Test: `python .laiath/scripts/tests/_test_platform_measure.py` (case V11).

## Bandwidth / compute microbenchmark (not implemented)

`bandwidth_gbs` and `compute_tops` need a GPU microbenchmark. It is a `kernel-design-impl` item with its own build and run, outside the validation testset. Until it lands, put those two values in by hand with `source: user`.

## Platform profile

Measure the local GPU once (bandwidth, XMX throughput, clock behaviour) into `.laiath/platforms/<id>.json` (gitignored). Windows and Linux are measured; a target os other than windows or linux is refused (supply the data with `source: user` instead). Needs the in-tree `skills/optimization/kernel_optimizer`. In an interactive run `confirm <id>` is the user's step (main asks, naming `user-confirm platform-confirm`). In a headless run (`LAIATH_HEADLESS_GOAL=1`) main runs the same `confirm <id>` (with the measure's `--exec-target`, `--os`, `--device`, `--card` and PATH route) when S7 reports the profile not confirmed; it records `confirmed_by: headless-auto`, refuses an untrusted or fingerprint-changed profile, and the final report names the auto-confirm.

```
python .laiath/scripts/platform_profile.py measure --id <id> [--kind iGFX|dGFX] [--lock-clock] [--lock-mhz 2100] [--runs 5] [--sysman PATH]
python .laiath/scripts/platform_profile.py show <id>
python .laiath/scripts/platform_profile.py check-fingerprint <id> [--card N]
python .laiath/scripts/platform_profile.py confirm <id> [--card N]
```

- `--lock-clock` locks the GPU clock (self-elevating) and always restores the saved range, printing `lock restore_ok=... range=min-max`; without it nothing is locked.
- SysmanToolCmd.exe default: `skills/optimization/kernel_optimizer/tools/DGTuner-Release-1056/SysmanToolCmd.exe` (a vendor tool the open kernel_optimizer tree does not carry; supply it with `--sysman` or env `SYSMAN_TOOL`), overridable by `--sysman` or env `SYSMAN_TOOL`.
- Exit 0 ok; 1 untrusted / fingerprint mismatch / confirm refused; 2 environment error; 3 probe output parse failure.
- `measure` prints a flushed `MEASURE-PHASE <name> <utc>` line at each phase (query, then on Linux stage, build-start, build-done, sampler, bw, xmx, then write), so a long run shows where it is. While it runs it keeps `.laiath/platforms/<id>.measuring` (pid and start time) and removes it when it ends; the S1 stage check reports `measure in flight since <t> (pid N): wait for it` while that pid lives and `stale measure marker (pid N gone): re-run measure` when it does not.
- A Linux listing with no GPU from a local `sycl-ls` and `SETVARS_COMPLETED` unset says the oneAPI environment is not loaded and gives the fix command.
- Reusable only when `check-fingerprint` exits 0, `trusted` is true and `confirmed_at` is set; scope.json references it as `profile: {id, sha}` (the sha on the `PLATFORM_PROFILE` line).
- Test: `python .laiath/scripts/tests/_test_platform_profile.py` (case V15); live case V16.

### Linux target

```
python .laiath/scripts/platform_profile.py measure --id <id> --exec-target remote:<user@host> --os linux [--raw-dir DIR] [--aot-device DEV] [--card N] [--watchdog-s S]
```

- The probes are built on the target (`--aot-device` selects the AOT device for the build).
- The clock is read and set through sysfs (`--card` picks the DRM card) with `sudo -n tee`; a watchdog (`--watchdog-s`) restores the saved clock range if the run stalls.
- `--raw-dir` keeps the raw probe output for inspection.
- The Linux fingerprint also reads memory type and speed through the best-effort read-only `sudo -n dmidecode -t memory` (a second privileged command beyond `sudo -n tee`, user-authorized 2026-10-27). If rc != 0 or sudo is unavailable the keys are absent with no error, so a memory reconfiguration changes `fingerprint_sha` only when the read works.
- The profile id rule is the same as on Windows; `confirm <id>` is the user's step in an interactive run; in a headless run main runs it with the measure's `--exec-target remote:<user@host> --os linux` and `--card N` (`confirmed_by: headless-auto`).
- Case V23 proves the Linux path (live, on the ssh target); the Windows path stays V16.

## Clock behaviour under power limits (fast and slow tier)

The platform profile's XMX figure is measured at a locked clock. A power-capped GPU does not hold it during a long
workload: an unlocked Xe3 PTL iGPU (Linux) ran a 7.7K-token prefill at ~1.65-1.7 GHz while PL2 (70 W, short-term)
applied and at ~1.42-1.45 GHz once PL1 (65 W, tau ~32 s) took over. Which tier a run lands in depends on how long the
GPU was already loaded. On Windows the power plan (AC or battery, OEM performance mode) changes the limits; record it
with the profile and with every benchmark. Per-benchmark clock capture, the PL1 steady-state protocol (warm up
>= 2x tau) and the acceptance rules are in `skills/profiling/laiath-prefill-clock-and-acceptance.md`
(`.laiath/scripts/prefill_freq.py`).

