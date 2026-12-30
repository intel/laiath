# Optimization lessons from Qwen4-35B-A3B (prefill, decode, DFlash2 / MTP) on Arc Pro B70

Backs `../laiath-optimization-mandatory-items.md`. Model-level and process lessons only; kernel internals are in the
KO skills named per row (`skills/optimization/kernel_optimizer/skills/...`). Boxes: "59" = box 59 (driver 25.48,
290 W cap); "local" = the 3-card box (driver 25.44, 230 W cap); 75 = the box where the #360 bisect ran.
Sources: #298 / #315 (prefill 1155 -> 265 ms), #360 (hang), #363 (draft in the roofline), #382 (verify rows),
round 1 (2026-12-22) and round 2 (2026-12-23) of the DFlash2 decode / long-prompt prefill work (the Qwen4 DFlash2
round-2 integration PR carries the code and the full tables).

Scope: §1 (process), §4 (measurement traps) and §5 (accuracy protocol) are general for any model; rows tagged
[HW] are B70 / Xe2 (driver) specific. §2 and §3 are worked examples from this model; the general rule each one
supports is the item of the same phase and op class in `../laiath-optimization-mandatory-items.md` §3.

## 1. Process lessons

| lesson | evidence |
|---|---|
| Structure and host before kernels | 4K prefill: about half of the 890 ms gained was structural / host work; the earlier phase tuned kernels on the decode-born structure and stopped at 14.5% of roofline (`../laiath-new-arch-prefill-playbook.md` §1, §6) |
| Policy and integration before single-kernel limits | round 2 decode (31K, 59): width policy alone 315 -> 371.6 tok/s (+18%); all host, fusion and kernel switches of the round together added ~+3% on top (371.3 -> 383.3) |
| Size headroom with forced settings | forced verify widths 6 / 7 / 8 (349.6 / 366.0 / 366.5 tok/s) showed the policy gap before any code was written |
| Rank by remaining e2e ms, then predict and check the e2e gain | MoE down -11% per kernel predicted -37 ms; measured -16 ms (cause not found); a gain below the measured spread is "not proven" |
| Every switch default off until the A/B is accepted; a merged build with all switches off must equal the base | each round kept a single integration branch; contract tests ran on the merged binary (rows, R2R, ULT hashes) |
| Bitwise changes are proven by text md5; non-bitwise ones by the near-tie logit flip check (`docs/features/model-forward-contract.md` §5.6), not by a task-set run inside a round | G4 decode set: same md5 on 31K and sweep 4K; prefill set: text changed on every prompt, and round 2 then used BFCL 3 x 200 (§5, before the flip check was the rule) |
| One owner per GPU; serialize A/B across cards of one host | two cards at once slowed one run ~20% (17.98 vs 14.87 ms per round, 59) |
| Long agent tasks: hand off at ~250-300K context with a written state file; every GPU job has a timeout and a stall check | round 2 used 2-5 hand-offs per agent; one local card wedged twice (xe GT reset failed) and needed a driver rebind; select cards by PCI address / UUID after a rebind |
| KO skills as the reference for each kernel change, cited per decision; full KO runs for G4+ only | rounds 1-2 ran no KO workflow; every kernel change carried a HW matrix + stall + ISA row per iteration |

## 2. What worked (gain, condition, numerics)

| phase | change | gain | condition | numerics |
|---|---|---|---|---|
| prefill | process-wide scratch reuse; one 4096-row chunk | -122 ms; -33 ms | 4K, 59 | same |
| prefill | grouped GGUF MoE (device routing, per-format kernels) in the LGRF DLL | 1033 -> 890; 344 -> 302 ms | 4K, 59 | tolerance |
| prefill | FA prefill core; chunked GDN; Q8_0 dequant + oneDNN bf16 | 890 -> 721; 605 -> 474; 721 -> 640 ms | 4K, 59 | tolerance |
| prefill | sparse FA over the selected union (NB1 loads) | 4575-4588 -> 3964-3969 ms | 31K, 59 | deterministic, not bitwise vs masked |
| prefill | DPAS indexer score, exact 3-term bf16 split | score 336 -> ~46 ms; prefill -298..-313 ms | 31K, local | top-k differs only at exact ties |
| prefill | g_b7 Q4_K gate_up; DN_P down; HC whole-line stores + deferred combine | -25..-30 (59); -16; -64 ms (local) | 31K | B7 bf16-act rounding only; others bitwise |
| decode | readback of small values by a copy kernel into host USM | ~0.7 ms per copy-engine memcpy | #382, dGPU | same |
| decode | Q4_K MoE rows: list-driven WGs, batched router loads, block-loaded scales | 105.2 -> 99.15 µs per block | m = 5, local bench | bitwise |
| spec | verify rows on XMX (hc mix, MoE, indexer, Q8_0 projections + head) | #382 1.17-1.28x; round 1 adaptive +9-10% local | B70 | row-invariant bitwise |
| spec | rate width policy + confidence cut 0.2 | 315.2 -> 371.6 tok/s; cut +1.8% | 31K, 59 | text identical per build |
| spec | drafter XMX GEMV (exact operands) + glue fusion + subset head | +6.3% local; 59 wide subset 290.9 -> 295.5 | 20.5K sweep prompt | output identical |
| spec | host set (PLE populate, fast embedding, async anchor); light fusion set | +0.9%; +0.6% | 31K, 59 | bitwise text |

Final round-2 numbers (31K, 59, 3 runs each): decode P 293.7 -> 383.3 tok/s with decode switches (acceptance 4.257 ->
5.663); with all switches 371.9 (acceptance 5.481: a near-tie flip from the prefill set; equal ms per round);
prefill 4,587 -> 3,655 ms. Targets of 390 tok/s and 3,430 ms were not reached.

## 3. Tried and not kept (base named)

| phase | attempt | base | result | why |
|---|---|---|---|---|
| prefill | skip empty tiles in masked FA | masked FA | no gain | 99.7% of tiles active at 31K |
| prefill | 16-row loads for consecutive selected quads | sparse FA NB1 | +10..20% | per-load branch |
| prefill | bitwise XVE rewrite of the indexer score | XVE score | +28% | - |
| prefill | down + combine via last-arriver ticket | DN_P + combine | +540..640 µs | rows left L3 (hit ~9%), fence ~235 µs |
| prefill | fused down + combine with predecessor spin (`LAIATH_MOE_DN_V2`) | separate combine | faster, but hung MTP serving | #360; off by default |
| prefill | HC sub-chunks for L3 residency; combine_norm tokens per WG | HC chain; combine_norm at 89% BW | slower; not bitwise (oneDNN rows change with m) | - |
| prefill | Q5_K gate_up on g_b7; Q5_K / IQ4 gate_up OPT bits | v1 + OPT26 | -0.8% with numerics change; slower | qh load SBID |
| prefill | 6K / 8K chunks | 4K chunk | refused | spec-decode memory check, 32 GB card |
| prefill | oneDNN bf16 x s8 WOQ for Q8_0 | dequant + bf16 | 50 vs 169 TF, less precise | - |
| decode | combine fused into the MoE down kernel | separate | +11..14 µs | publish fence / evict |
| decode | IQ4_XS MoE on XMX; 8 inner-loop forms | XVE | slower / no gain | SLM lookup-rate bound; fixed cost dominates |
| decode | GDN in-proj in one pass | two passes | bitwise, 2.4x slower | second pass already in L3 |
| decode | conv dyn + prepare fused into one kernel | two kernels | slower | 16 WGs |
| spec | drafter megakernel | fused drafter | not started | ~2 µs per launch saved; <= 0.2 ms per round possible |
| spec | per-launch API tuning | SYCL submit | dropped | ~4 µs submit floor |
| spec | narrow (106K) draft vocabulary | full head | acceptance -5..-16% | dropped English / code ids |

## 4. Measurement traps (each one cost a wrong conclusion once)

| trap | what happened | do instead |
|---|---|---|
| per-kernel event profiling in the engine | +5.7 µs per kernel: MoE looked 55% vs 72% of roofline, HC 22 vs 15.3 µs | rank with it; size headroom on standalone benches |
| [HW] profilers attached to the server | VTune / unitrace `-q` hang with the L0 v2 adapter; `unitrace -d` / device logging attached to laiath-api hang | `SYCL_UR_USE_LEVEL_ZERO_V2=0`; counters on standalone ULTs only; counters need `ptrace_scope=0`, `observation_paranoid=0` |
| bench flag aliasing | a variant bit doubled as an ablation bit: fake -11% on wrong output | disjoint bit ranges; check outputs on every timed iteration |
| leftover runtime knob | a prefetch knob added 4-5 µs to every variant | diff the env of both arms |
| per-layer timing syncs | `LAIATH_PF_LAYER_TIMING=1` +1-2 ms | headline without it |
| [HW] clocks | B70 PL2 throttling (59 locked 2800 runs ~2400-2480 MHz under load) | report % at the measured clock |
| adaptive baseline bimodal | the base's first run after idle chose width 4 (262.7 vs 293 tok/s, same text) | report width histograms; compare like modes |
| acceptance luck | a non-bitwise change moved acceptance -2.7 .. +7.8% over 5 prompts at equal ms per round | several prompts; ms per round at fixed width |
| nondeterministic prompts | sweep 16K text differs run to run on every build | >= 5 runs or drop the point |
| TTFT field of a whole-generation return | bench TTFT = prefill + all decode on the DF2 path | prefill_ms / server-side stamp |
| bisect on a multi-turn case with numerics-changing switches | the crashing request was never sent: four switches falsely "cleared" | capture and replay the exact request; base build crashed too |
| two GGUF copies of one model | differed only in the MTP head tensor: MTP 187 vs 207.6 tok/s | sha256 of every model file in the run manifest |
| long greedy text as accuracy | one near-tie flip changes the trajectory | the §5.6 flip check (prefill + 32 teacher-forced decode steps), both builds same box, `LAIATH_PREFILL_ONEDNN_DETERMINISTIC=1` |
| short-request warm-up | the first request after start pays page faults (first request 265.9 vs 334.2 tok/s before PLE populate) | report the 2nd request of a cold server |

## 5. Accuracy protocol used for the round-2 decision

BFCL multi_turn_base, 200 cases, temperature 0, thinking high, both arms DFlash2 adaptive, radix off; 40 shards of 5
cases, arms interleaved in one queue over the same cards, 3 passes per arm. OPT 134.67 (sd 2.52) vs base 137.33 (sd
0.58): Welch 95% CI [-8.5, +3.2], p = 0.20; run-label permutation p = 0.30; paired case sign-flip p = 0.59.
Historical run-to-run sd ~2.9 cases, so 3 passes cannot exclude a true gap below ~5 cases. A server error mid-shard is
counted as the build's real result; a case rerun after a fix is allowed only when the fix changes no math (here the
MoE prefill tail-write guard, bitwise).

Why a BFCL p-value is not a per-round gate (batched DFlash2, `--max-concurrent 4`, 4 clients, multi_turn_base 200,
radix off, 3 passes per arm, 2026-12-25): exact kernels 136 / 136 / 136, the same verdict on every case at up to 21
verify rows and at a forced width 8 (up to 32 rows, 42% of rounds at 32); single stream 136 / 137 / 137 (8 vs 9
flips vs batched, p = 1.0). A faster non-bitwise verify kernel scored 147 / 147 / 147: the same 4 PASS -> FAIL and
15 FAIL -> PASS cases in every pass (p = 0.019), passes agreeing with each other. That is a fixed trajectory shift
from near-tie flips, not a kernel error; the same shift in the other direction would have failed a p-value gate. A
flip check on near-tie positions separates the two at a fraction of the cost.
