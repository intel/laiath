# Session 4/6 evidence boundaries and revisions of older lessons

Review date: 2026-11-16. Search scope covered the repo's skills, README/docs, workflow, examples,
experiments, and tool text. Each mono-related recommendation was rechecked. Historical measurements are kept; what is corrected are inferences that went beyond the
measured scope. This table is a summary of reusable mechanisms. It does not distribute raw models, intranet paths, or performance data.

## Experimental evidence

| Source and baseline | Actual observation | Conclusion that can be drawn / counter-example |
|---|---|---|
| session 4, FP8 FP16/BF16, TP1/TP2, real Graph | Added native dtypes, exact decoding, B1 dispatch, and per-stage diagnostics; several ported helpers did not bring a full-layer gain | Structural reuse does not mean equivalence on the current hot path; keep the reference B1 and batched implementations separate |
| session 4, unbalanced assignment in the original DPAS QKV | Balanced assignment that keeps canonical partials passed L0/full ISA and full-layer L1 | Look for the WG long tail first; L1 evidence is not directly called a model gain |
| session 4/6, candidates that change the K summation tree | Local math tolerance can pass, but routing/generation still change; after restoring canonical order, layout optimization continued | Tolerance cannot replace the routing/output contract the task requires |
| session 6, original row-major FP8 QKV | A one-time tiled pack first passed a standalone cold-operator comparison, then full-layer and model validation | Duplicating derived weights can be reasonable, but capacity, conversion, fallback, and reload must be accounted for |
| session 6, DEVICE workspace changed to aligned slab | A/B/A with the same full code and frozen working set showed no stable gain | The allocator entry point is not on-chip residency; this result only constrains this allocation experiment |
| session 6, TP2 M1 keeping the original synchronization | writer-cohort release, leader acquire+global/local barrier, and applicable tail specialization passed math/state/ISA and performance gates | Reducing synchronization requires data dependencies and a publication chain; do not copy another model's fence count |
| session 6, same native/framework, only the process launch environment changed | A driver setting for small H2D helped in independent A/B/A on both dtypes and short/long context; the worker's actual environment was checked and quality re-validated | Reference framework configuration is also part of the comparison scope; keep explanations from first principles separate from local hardware trace evidence |
| session 6, control version with the same BF16 full code and static resources | Measured regression remained; cause not fully located | Identical machine code does not exempt a performance control, and the difference cannot automatically be called noise |
| session 6, the same user then chose a unified FP16-first version | Accepted a small BF16 regression; the unified version got the corresponding correctness/actual-ISA checks | Follow the current trade-off; historical best-per-dtype performance must not be relabeled as a new result of the unified version |

## Superseded overstatements and current entry points

| Old claim (kept only as history) | Current practice |
|---|---|
| SIMT cannot do explicit pipelining; must switch to ESIMD | [Judge the window from the actual ISA](fp8-dataflow-and-layout.md#3-decide-where-to-preload-before-deciding-how-many-blocks); keep the old failed baseline |
| M1 always uses FMA; DPAS only at M≥4 | Choose by layout, repeat, dtype, shape, and full-layer gain; the threshold in the roofline script is a model assumption |
| xmx::dpas parameters are RC,SD and RC is fixed at 8 | Correction per the actual oneAPI header: SD,RC; in this case RC=8 does not restrict legal small repeats; related docs/skills corrected in sync |
| Never duplicate persistent weights | [Capacity trade-off of a one-time pack](fp8-dataflow-and-layout.md#2-change-the-physical-layout-not-just-move-the-pointer-into-c) |
| L2 prefetch does not help | Compare saturated demand streams and AR/handoff idle windows separately; more depth and more live registers are not always better |
| The first touch of the payload or UC polling can save an acquire | [Full writer→consumer publication chain](mono-correctness-contract.md#2-complete-visibility-from-the-actual-writer-to-all-consumers) |
| Removing a barrier must not add any compute or registers | First prove the dependency is safe, then measure the net gain; the old TP4 rejection does not constrain all TP2 tail protocols |
| Zero spill is the performance acceptance criterion; missing metadata can be recorded as zero | Separate private/GRF spill/flag spill; record missing as unknown; accept by performance and the actual resource contract |
| Same kernel code cannot regress; parameter offset differences can be ignored | Compare the full selected code and ABI exactly; only pre-declared regions with no execution effect may be normalized, and the control version is still timed |
| Every stage must reach 70%, and the ratio equals hardware utilization | [Distinguish reference levels, overlap, and timing boundaries](roofline-and-accounting.md#5-boundaries-between-mono-per-stage-and-model-level-references-2026-11-16) |
| All timeout diagnostics guarantee the kernel exits within bounds | [Waiting after diagnostics and coordinated abort are different contracts](mono-correctness-contract.md#4-wait-diagnostics-fail-stop-and-re-entry) |

## Attempts that did not form a general negative conclusion

Deeper raw prefetch, early O, parallel router/shared gather, NUMA binding, and workspace slab
missed the gate only under their recorded base/working set. Fused RMS pack and attention job reordering had candidates that
stopped at the full-code control gate (control build with the same full code) without a performance measurement, so they cannot be recorded as "optimization has no gain". The old attempt log's
DPAS, packing, tail barrier, and pipelining failures likewise cannot be used to judge later schemes on different baselines.

The repo workflow's single-op `M>=4` roofline model is still the existing tool behavior; its algorithm was not changed in this skills
cleanup. `roofline/SKILL.md` already states its limits of applicability. Historical charts for other architectures, dtypes, or operators
keep their own conditions and cannot be used as unified recommended parameters for mono.
