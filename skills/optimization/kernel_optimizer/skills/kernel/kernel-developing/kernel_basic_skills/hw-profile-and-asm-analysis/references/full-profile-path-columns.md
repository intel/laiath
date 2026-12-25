# Full profile path: the complete VTune column set

Moved from `SKILL.md` of the hw-profile-and-asm-analysis skill; the section follows unchanged.

## `full_profile_path` — the complete VTune column set, for deep dives only

`hw_profile.full_profile_path` points at `hw_profile_full.json` in this node's verify
scratch dir, a much larger file containing every VTune column collected for this node
(Sampler excluded) — including several real signals that don't have a home in the
curated fields above: `xve.peak_occupancy_pct` (max achievable occupancy, vs. the
curated `occupancy_pct`'s actual), `xve.thread_dispatcher_active_pct`,
`xve.alu0_alu1_active_pct`/`alu0_xmx_active_pct`/`multiple_pipes_active_pct` (three
distinct pipe-overlap categories, where the curated summary only keeps one collapsed
`alu_xmx_overlap_pct`), `instructions.barrier_sync`, `stalls.other_pct` (the 8th VTune
stall reason), `instruction_cache_miss_ratio_pct`, and a full GPU-L3/DRAM saturation
breakdown (`l3_busy_pct`, `l3_stalled_pct`, `l3_sq_full_pct`, `l3_input_available_pct`,
`l3_output_ready_pct`, `l3_miss_ratio_pct`, `l3_tlb_misses`, Read/Write-split bandwidth
for both L3 and DRAM, `dram_busy_pct`).

**Default to the curated fields above for the normal per-attempt diff** (that's what
they exist for — fast, consistent, small enough to compare across every node in the
tree). Only open `full_profile_path` when a specific question the curated summary can't
answer comes up, e.g.: is a memory-bound stall actually caused by DRAM saturation or by
L3 queue-saturation upstream of it (`l3_busy_pct`/`l3_sq_full_pct`/
`l3_input_available_pct` vs. `dram_busy_pct`) — the curated `l3_bandwidth_gbs`/
`dram_bandwidth_gbs` alone can't distinguish "L3 itself is the bottleneck" from
"something upstream is starving it," which is exactly what `Busy%`/`SQ Full%`/
`Input Available%`/`Output Ready%` are for (see `intel-gpu-vtune-profiling`'s GPU L3
section); or whether occupancy is capped by launch shape vs. genuinely at its ceiling
(`peak_occupancy_pct` vs. the curated `occupancy_pct`).
