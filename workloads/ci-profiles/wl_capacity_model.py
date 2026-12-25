#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""wl_capacity_model.py -- predict LAIATH server-config -> GPU peak VRAM (and the
multi-turn turn ceiling) for WL-11-style concurrent runs on the Intel Arc B390
(Panther Lake, ~27.6 GB / 28,262 MB UMA shared memory).

Goal: let capacity tuning be PREDICTED, not blind GPU iteration. Given a server
config it prints the per-tag VRAM breakdown + total peak + FIT/NO-FIT verdict;
given a target it suggests pool-blocks + gdn-snapshot-slots that fit and maximize
the turn ceiling.

This is the calculator behind /laiath:memory-formula. Pure stdlib, py3.8+.
Importable (CapacityModel, ForwardResult, ...) AND a CLI.

==============================================================================
THE MODEL
==============================================================================
  total_peak_mb = weights
                + FA_KV            (= pool_blocks      x MB_per_block)
                + GDN_snapshot     (= gdn_snapshot_slots x MB_per_slot)
                + MTP              (= MTP_MB if mtp_on else 0)
                + per_session(m)   (= per_session_mb  x m)   [CALIBRATED]
                + baseline_scratch (init reserves + retag residue, "other" tag)

Cross-link (read first, do NOT duplicate): the UMA overcommit trap + budget
discipline that this calculator is a planning front-end for lives in
  skills/pipeline/laiath-uma-memory-management.md

==============================================================================
CALIBRATION PROVENANCE (every constant traces to a measured source)
==============================================================================
Primary sources, all for the SAME Qwen3.6-35B-A3B Q4_K_M model on Arc B390:

(A) workloads/def/wl-11-128k-3session-q4km-optimizations.md -- the mc=3 ledger.
    weights=21153.9; kv=4082.6 @ pool_blocks=2969 -> 1.375 MB/block;
    gdn 753.6 @ 12 slots / 439.7 @ 7 slots -> 62.8 MB/slot; mtp=455.9;
    27.6 GB (28262 MB) UMA physical ceiling.

(B) ci-reports-msnt-m3/WL-11-wl-11-56k8k-ms-nt.json -- the ms-nt m=3 GPU run
    (the SAME workload as the planned m=4 target). mem_peak_device_mb=26220 at
    m=3 during multi-turn decode; shared_prefix ~56,944-57,193; output 8000/turn.

(C) <scratch>/wl11_scratch/run_msnt_m3/server.log -- the vram_tracker.summary
    lines for run (B):
      turn-1 prefill peak (line 39):
        tag={weights:21153.9, kv:3300.0, gdn:439.7, mtp:455.9,
             other:231.1, scratch:130.8}  live_total=25711.5
      multi-turn decode PEAK (line 48):
        tag={weights:21153.9, kv:3300.2, gdn:816.6, mtp:455.9,
             other:236.9, scratch:257.5}  live_total=26220.9  <- mc=3 peak
    Server config for (B)/(C): --pool-blocks 2400 --max-ctx 132000
    --max-concurrent 3, GDN_SNAPSHOT_SLOTS=7, GDN_RESERVED_LIVE=4, mtp on.

Reconciliation (turn-1 prefill 25711.5 vs multi-turn decode 26220.9):
  the +509 MB delta is per-session/verify working buffers that GROW during
  concurrent batched decode (gdn 439.7->816.6 transient snapshot/restore churn
  + scratch 130.8->257.5 verify SoA). The resident GDN slab is the init value
  (7 x 62.8 = 439.7); the decode-time growth is folded into per_session(m).
  We bootstrap per_session_mb so the model reproduces the DECODE peak (the
  binding OOM peak), and report the residual it attributes to per_session(m).

HONEST LIMITS (read these before trusting a prediction):
  * per_session(m) is BOOTSTRAPPED from m=3 and VALIDATED out-of-sample at m=4
    (source (D): predicted 25884.4 vs measured 25983.5, +99 MB / 0.4%). It is
    NOT re-fit from the m=4 point -- the m=3 peak folded in transient GDN churn
    the m=4 peak did not, so a 2-point slope would track GDN-transient noise, not
    per-session growth. The m=4 hint is that per_session may grow ~+25 MB/session
    with m; for m>=6 predictions add ~300 MB safety margin (the model will
    slightly UNDER-predict). Treat per_session as calibrated-not-derived.
  * the cascade-N gate (CASCADE_MAX_CONCURRENT) and FA-pool floor are HARD config
    gates that block a run regardless of VRAM fit -- a "FIT" VRAM verdict is not
    sufficient; check the gate verdicts too (forward() reports both).
  * max_ctx does NOT add resident VRAM here -- ASSUMES --pool-blocks is pinned
    and NVMe offload is OFF. With offload on or pool auto-sizing, this breaks.
  * the turn ceiling is an ORDER-OF-MAGNITUDE estimate: shared prefix is
    radix-deduplicated (counted once) but LRU eviction + snapshot ladder depth
    complicate the exact block accounting.
  * the turn ceiling OVER-PREDICTS for multi-session shared-prefix probes. The
    formula predicted ~6-7 turns for 56k2k-s4t10 (2K output cap) but the GPU
    measured oom_ceiling=2 -- the SAME as the 8K case (56k8k-s4t10). Evidence:
    the binding constraint is the concurrent m x (shared_prefix + tail) FA-pool
    footprint at the grown turn (the ~56,944-tok shared prefix dominates each
    session, exhausting the 2000-block pool at turn-2 via `PoolExhausted
    {total:2000}`), ~INDEPENDENT of output_per_turn. The formula's
    output_per_turn scaling does NOT capture this regime. Measured data point:
    (m=4, shared_prefix~56,944, pool=2000) -> ceiling=2 for BOTH 2K and 8K caps.
  * only Q4_K_M weights are known precisely; other quants are placeholders that
    MUST be measured before use.
"""
from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass, field

# Force UTF-8 on Windows consoles (same fix as openai_client.py).
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    except Exception:
        pass

# ---------------------------------------------------------------------------
# Calibration constants (see CALIBRATION PROVENANCE above)
# ---------------------------------------------------------------------------

# Fixed weight footprint per quant (MB). Only Q4_K_M is MEASURED.
# Source (A) §4 + source (C) line 39: weights=21153.9 MB for Qwen3.6-35B-A3B.
WEIGHTS_MB: dict[str, float | None] = {
    "Q4_K_M": 21153.9,   # MEASURED (Qwen3.6-35B-A3B)
    "Q5_K_M": None,      # unknown/needs-measurement
    "Q6_K": None,        # unknown/needs-measurement
    "Q4_0": None,        # unknown/needs-measurement
    "BF16": None,        # unknown/needs-measurement
}

# FA KV pool: pre-allocated at init, independent of fill AND of max_ctx.
# Source (A): kv=4082.6 MB @ pool_blocks=2969 -> 1.375 MB/block.
# Source (C) line 39: kv=3300.0 @ pool_blocks=2400 -> 1.375 MB/block (confirms).
MB_PER_BLOCK = 1.375

# Each FA KV block holds 64 token-slots (source (A) §2: ceil(190000/64)=2969).
TOKENS_PER_BLOCK = 64

# GDN snapshot slab: one fixed malloc_shared slab sized for num_slots at init;
# independent of m and max_ctx. Source (A): 753.6 MB @ 12 slots, 439.7 @ 7 slots
# -> 62.8 MB/slot. Source (C) line 39: gdn=439.7 @ 7 slots (confirms).
MB_PER_SLOT = 62.8

# MTP draft-head arena: fixed when mtp on. Source (A)/(C): mtp=455.9 MB.
MTP_MB = 455.9

# Baseline scratch ("other" tag): init reserves (pgq scratch, h2d bounce) +
# retag residue. Source (C) line 39 prefill: other=231.1 MB.
BASELINE_SCRATCH_MB = 231.1

# Per-session live working + verify-scratch growth during concurrent batched
# decode. CALIBRATED, NOT first-principles. Bootstrapped from ONE point (m=3,
# source (B)/(C) decode peak 26220.9). See _bootstrap_per_session() + the
# HONEST LIMITS note. MUST be refined with a 2nd m point (the m=4 hunt).
PER_SESSION_MB = 213.5   # provisional; overwritten by _bootstrap below for exactness

# Engine cascade-N gate (NOT a memory limit -- a COUNT limit). The MTP
# draft+verify shared-prefix cascade allocates per-session "partials" regions
# bounded by MAX_CASCADE_N in laiath-engine-base/src/model/utils.rs. If
# max_concurrent (m) > MAX_CASCADE_N with MTP + cascade ON, every session dies
# exactly ONE decode token in with a DEFAULT finish_reason=CapacityExhausted
# (the draft-cascade `ensure_cascade_draft_part_ptrs` Errs -> all sessions pushed
# to to_complete with no reason). This is NOT a VRAM OOM -- VRAM can be far under
# the ceiling (iter3: m=4 died at 25.6 GB of 28.3). Source: <scratch>/wl11_scratch/
# m4_cascade_n4_decision.md (iter3 fail @ m=4 / MAX_CASCADE_N=3; iter4 cascade-OFF
# passes; fix = MAX_CASCADE_N 3->4 enables the pre-existing N=4 DPAS kernel).
CASCADE_MAX_CONCURRENT = 4   # = MAX_CASCADE_N in engine-base utils.rs (raised 3->4)

# Arc B390 (Panther Lake) UMA physical commit ceiling.
# Source (A) §1: 28262 MB (27.6 GB). Source (C) line 12: "Global memory: 25830 MB"
# is the *reported* device memory (lower than the BIOS UMA commit ceiling);
# the binding gate is the 28262 MB physical commit ceiling.
HARD_CEILING_MB = 28262

# Default safety target: leave ~500 MB headroom under the hard ceiling.
DEFAULT_TARGET_MB = 27600

# Self-test reference (source (B)/(C)): the measured mc=3 multi-turn decode peak.
MC3_MEASURED_PEAK_MB = 26220.9
MC3_SELFTEST_TOL_MB = 300.0   # task tolerance: reproduce within ~+/-300 MB

# The mc=3 config that produced MC3_MEASURED_PEAK_MB (source (B)/(C)).
MC3_CONFIG = dict(
    quant="Q4_K_M",
    m=3,
    max_ctx=132000,
    pool_blocks=2400,
    gdn_snapshot_slots=7,
    gdn_reserved_live=4,
    shared_prefix_tokens=56944,
    output_per_turn=8000,
    mtp_on=True,
)

# m=4 VALIDATION point (source (D)): the iter5 cascade-ON m=4 run AFTER the
# MAX_CASCADE_N 3->4 fix. ci-reports-msnt-m4-8kfirst-iter5 + run_msnt_m4_8kfirst_
# iter5/server.log: mem_peak_device_mb = 25983.5 at pool_blocks=2000, slots=7,
# m=4, cascade on, shared_prefix ~56832, output 8000/turn. This is a VALIDATION
# (not a re-fit): the m=3-bootstrapped PER_SESSION_MB predicts 25884.4 here, so
# the model holds at m=4 to +99 MB (0.4%). We do NOT re-fit a per-session slope
# from this 2nd point: the m=3 peak folded in a transient GDN churn (gdn 816.6 vs
# the 439.7 resident) that the iter5 m=4 peak did not (gdn ~439.7-533.9), so a
# 2-point slope would be confounded by GDN-transient noise, not pure per-session
# growth. Honest read: per_session MAY grow ~+25 MB/session with m (m=4 hint),
# partly GDN-transient artefact -> for m>=6 predictions add ~300 MB safety margin.
MC4_MEASURED_PEAK_MB = 25983.5
MC4_VALIDATE_TOL_MB = 200.0   # model must predict the m=4 point within +/-200 MB
MC4_CONFIG = dict(
    quant="Q4_K_M",
    m=4,
    max_ctx=128000,
    pool_blocks=2000,
    gdn_snapshot_slots=7,
    gdn_reserved_live=4,
    shared_prefix_tokens=56832,
    output_per_turn=8000,
    mtp_on=True,
)


def _bootstrap_per_session() -> float:
    """Derive PER_SESSION_MB so the model reproduces the mc=3 DECODE peak exactly.

    fixed = weights + FA_KV + GDN_snapshot + MTP + baseline_scratch
    residual = measured_peak - fixed   (all of it attributed to per_session(m))
    per_session_mb = residual / m
    """
    c = MC3_CONFIG
    fixed = (
        WEIGHTS_MB["Q4_K_M"]
        + c["pool_blocks"] * MB_PER_BLOCK
        + c["gdn_snapshot_slots"] * MB_PER_SLOT
        + (MTP_MB if c["mtp_on"] else 0.0)
        + BASELINE_SCRATCH_MB
    )
    residual = MC3_MEASURED_PEAK_MB - fixed
    return residual / c["m"]


# Lock PER_SESSION_MB to the exact single-point bootstrap at import time.
PER_SESSION_MB = _bootstrap_per_session()


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------

@dataclass
class Breakdown:
    """Per-tag VRAM breakdown (MB)."""
    weights: float
    fa_kv: float
    gdn_snapshot: float
    mtp: float
    per_session: float
    baseline_scratch: float

    @property
    def total(self) -> float:
        return (self.weights + self.fa_kv + self.gdn_snapshot
                + self.mtp + self.per_session + self.baseline_scratch)

    def as_rows(self) -> list[tuple[str, float]]:
        return [
            ("weights", self.weights),
            ("FA_KV", self.fa_kv),
            ("GDN_snapshot", self.gdn_snapshot),
            ("MTP", self.mtp),
            ("per_session(m)", self.per_session),
            ("baseline_scratch", self.baseline_scratch),
        ]


@dataclass
class ForwardResult:
    breakdown: Breakdown
    total_peak_mb: float
    target_mb: float
    hard_ceiling_mb: float
    fit_target: bool
    fit_hard: bool
    turn_ceiling: int
    cache_region: int
    cache_region_ok: bool
    ctx_overflow: bool
    ctx_required_tokens: int
    max_ctx: int
    fa_pool_floor_ok: bool = True
    cascade_gate_ok: bool = True
    warnings: list[str] = field(default_factory=list)


@dataclass
class InverseResult:
    pool_blocks: int
    gdn_snapshot_slots: int
    gdn_reserved_live: int
    forward: ForwardResult
    feasible: bool
    note: str = ""


# ---------------------------------------------------------------------------
# Core model
# ---------------------------------------------------------------------------

class CapacityModel:
    """Forward (config -> VRAM) and inverse (target -> config) for WL-11 fit."""

    def __init__(
        self,
        hard_ceiling_mb: float = HARD_CEILING_MB,
        target_mb: float = DEFAULT_TARGET_MB,
        per_session_mb: float = PER_SESSION_MB,
    ):
        self.hard_ceiling_mb = hard_ceiling_mb
        self.target_mb = target_mb
        self.per_session_mb = per_session_mb

    # -- forward ----------------------------------------------------------

    def breakdown(
        self,
        *,
        quant: str,
        m: int,
        pool_blocks: int,
        gdn_snapshot_slots: int,
        mtp_on: bool,
    ) -> Breakdown:
        w = WEIGHTS_MB.get(quant)
        if w is None:
            raise ValueError(
                f"weights for quant {quant!r} is unknown/needs-measurement. "
                f"Known: {[k for k, v in WEIGHTS_MB.items() if v is not None]}"
            )
        return Breakdown(
            weights=w,
            fa_kv=pool_blocks * MB_PER_BLOCK,
            gdn_snapshot=gdn_snapshot_slots * MB_PER_SLOT,
            mtp=MTP_MB if mtp_on else 0.0,
            per_session=self.per_session_mb * m,
            baseline_scratch=BASELINE_SCRATCH_MB,
        )

    def turn_ceiling(
        self,
        *,
        pool_blocks: int,
        m: int,
        shared_prefix_tokens: int,
        output_per_turn: int,
    ) -> int:
        """Approx multi-turn turn ceiling (order-of-magnitude).

        ceiling = floor((pool_blocks*64 - shared_prefix_tokens)
                        / (m * output_per_turn))
        Shared prefix is radix-deduplicated (counted ONCE). LRU eviction +
        snapshot-ladder depth complicate the exact accounting -> estimate only.
        """
        total_token_slots = pool_blocks * TOKENS_PER_BLOCK
        usable = total_token_slots - shared_prefix_tokens
        per_turn_cost = m * output_per_turn
        if per_turn_cost <= 0:
            return 0
        return max(0, usable // per_turn_cost)

    def forward(
        self,
        *,
        quant: str,
        m: int,
        max_ctx: int,
        pool_blocks: int,
        gdn_snapshot_slots: int,
        gdn_reserved_live: int,
        shared_prefix_tokens: int,
        output_per_turn: int,
        mtp_on: bool,
        cascade_on: bool = True,
    ) -> ForwardResult:
        warnings: list[str] = []

        bd = self.breakdown(
            quant=quant, m=m, pool_blocks=pool_blocks,
            gdn_snapshot_slots=gdn_snapshot_slots, mtp_on=mtp_on,
        )
        peak = bd.total

        fit_target = peak <= self.target_mb
        fit_hard = peak <= self.hard_ceiling_mb

        # cache_region = gdn_snapshot_slots - gdn_reserved_live, must be >= 1
        # (source (A) §3: the binding GDN invariant post-PR#696).
        cache_region = gdn_snapshot_slots - gdn_reserved_live
        cache_region_ok = cache_region >= 1
        if not cache_region_ok:
            warnings.append(
                f"cache_region = {gdn_snapshot_slots} - {gdn_reserved_live} = "
                f"{cache_region} < 1: GDN reuse boundary cannot stay resident "
                f"(prefix-reuse collapse risk; see optimizations.md sec.3)."
            )

        # Context overflow: shared_prefix + m*(output+question) addressable?
        # max_ctx adds no resident VRAM (pinned pool-blocks + offload off) but
        # binds as a reject if the addressable window is exceeded.
        ctx_required = shared_prefix_tokens + m * output_per_turn
        ctx_overflow = ctx_required > max_ctx
        if ctx_overflow:
            warnings.append(
                f"context overflow: shared_prefix({shared_prefix_tokens}) + "
                f"m({m})*output({output_per_turn}) = {ctx_required} > "
                f"max_ctx({max_ctx}); prompt_len>max_ctx reject would bind "
                f"BEFORE FA-KV. Raise --max-ctx (no resident-VRAM cost when "
                f"pool-blocks pinned + offload off)."
            )

        # FA-KV vs prefix sanity: shared prefix alone must fit in the pool.
        prefix_blocks_needed = math.ceil(shared_prefix_tokens / TOKENS_PER_BLOCK)
        if prefix_blocks_needed > pool_blocks:
            warnings.append(
                f"shared_prefix needs {prefix_blocks_needed} blocks but "
                f"pool_blocks={pool_blocks}: prefix alone exhausts FA pool "
                f"(0 decode headroom)."
            )

        # Engine FA-pool FLOOR: one session must be able to address max_ctx, so
        # the pool must hold >= ceil(max_ctx/64) blocks. Else the engine HARD-
        # REJECTS at init ("FA pool capacity 64*N=... < max_context") -- the iter1
        # failure (pool 1800 vs max_ctx 132000). This couples --pool-blocks and
        # --max-ctx: raising max_ctx with a pinned pool can violate the floor.
        fa_pool_capacity = pool_blocks * TOKENS_PER_BLOCK
        fa_pool_floor_ok = fa_pool_capacity >= max_ctx
        if not fa_pool_floor_ok:
            min_pool = math.ceil(max_ctx / TOKENS_PER_BLOCK)
            warnings.append(
                f"FA-pool FLOOR VIOLATION: pool_blocks({pool_blocks})*"
                f"{TOKENS_PER_BLOCK} = {fa_pool_capacity} < max_ctx({max_ctx}); "
                f"engine REJECTS at init (\"FA pool capacity ... < max_context\"). "
                f"Raise --pool-blocks to >= {min_pool} or lower --max-ctx."
            )

        # Engine CASCADE-N gate (a COUNT limit, NOT memory): with MTP + cascade
        # on, m must be <= CASCADE_MAX_CONCURRENT (= MAX_CASCADE_N in engine-base
        # utils.rs) or EVERY session dies one decode token in with a DEFAULT
        # CapacityExhausted, regardless of VRAM headroom (the iter3 m=4 failure).
        cascade_gate_ok = not (mtp_on and cascade_on and m > CASCADE_MAX_CONCURRENT)
        if not cascade_gate_ok:
            warnings.append(
                f"CASCADE-N gate VIOLATION: m({m}) > CASCADE_MAX_CONCURRENT"
                f"({CASCADE_MAX_CONCURRENT}) with MTP+cascade on. Sessions die 1 "
                f"decode token in with default CapacityExhausted (NOT a VRAM OOM). "
                f"Raise MAX_CASCADE_N in engine-base utils.rs (needs the per-N "
                f"cascade DPAS kernel for m), OR set --no-mtp / cascade off, OR "
                f"lower --max-concurrent to <= {CASCADE_MAX_CONCURRENT}."
            )

        ceiling = self.turn_ceiling(
            pool_blocks=pool_blocks, m=m,
            shared_prefix_tokens=shared_prefix_tokens,
            output_per_turn=output_per_turn,
        )

        if not fit_hard:
            warnings.append(
                f"NO-FIT: peak {peak:.1f} MB > hard ceiling "
                f"{self.hard_ceiling_mb:.0f} MB (UMA OOM)."
            )
        elif not fit_target:
            warnings.append(
                f"over safety target: peak {peak:.1f} MB > target "
                f"{self.target_mb:.0f} MB (fits hard ceiling but no headroom)."
            )

        return ForwardResult(
            breakdown=bd,
            total_peak_mb=peak,
            target_mb=self.target_mb,
            hard_ceiling_mb=self.hard_ceiling_mb,
            fit_target=fit_target,
            fit_hard=fit_hard,
            turn_ceiling=ceiling,
            cache_region=cache_region,
            cache_region_ok=cache_region_ok,
            ctx_overflow=ctx_overflow,
            ctx_required_tokens=ctx_required,
            max_ctx=max_ctx,
            fa_pool_floor_ok=fa_pool_floor_ok,
            cascade_gate_ok=cascade_gate_ok,
            warnings=warnings,
        )

    # -- inverse ----------------------------------------------------------

    def inverse(
        self,
        *,
        quant: str,
        m: int,
        shared_prefix_tokens: int,
        output_per_turn: int,
        mtp_on: bool,
        target_mb: float | None = None,
        max_ctx: int | None = None,
        gdn_snapshot_slots: int | None = None,
        gdn_reserved_live: int | None = None,
    ) -> InverseResult:
        """Suggest pool_blocks + gdn_snapshot_slots that FIT under target and
        MAXIMIZE the turn ceiling.

        Strategy: the GDN slab is the only safely-trimmable buffer, but we want
        the reuse boundary resident (cache_region >= 1) AND a deep-enough ladder.
        We pick the SMALLEST gdn_snapshot_slots that keeps cache_region >= 1 for
        the given/derived reserved_live (frees VRAM for FA-KV); then spend ALL
        remaining VRAM budget on pool_blocks (more blocks -> higher ceiling).
        """
        tgt = target_mb if target_mb is not None else self.target_mb

        # reserved_live default mirrors source (A): mc+1 keeps a 3-deep ladder
        # at slots=7 (cache_region=3). We default reserved_live = m+1.
        rl = gdn_reserved_live if gdn_reserved_live is not None else (m + 1)

        # gdn_snapshot_slots: default to reserved_live + 3 (cache_region=3, the
        # validated WL-11 depth) unless the caller pinned it.
        if gdn_snapshot_slots is not None:
            slots = gdn_snapshot_slots
        else:
            slots = rl + 3
        # Enforce cache_region >= 1 (clamp slots up if needed).
        if slots - rl < 1:
            slots = rl + 1

        w = WEIGHTS_MB.get(quant)
        if w is None:
            raise ValueError(
                f"weights for quant {quant!r} is unknown/needs-measurement."
            )

        # Budget remaining for FA-KV after every fixed term + per-session(m).
        fixed = (
            w
            + slots * MB_PER_SLOT
            + (MTP_MB if mtp_on else 0.0)
            + self.per_session_mb * m
            + BASELINE_SCRATCH_MB
        )
        budget_for_kv = tgt - fixed
        feasible = budget_for_kv > 0

        if not feasible:
            pool_blocks = math.ceil(shared_prefix_tokens / TOKENS_PER_BLOCK)
            note = (
                f"INFEASIBLE under target {tgt:.0f} MB: fixed terms alone "
                f"({fixed:.1f} MB) leave {budget_for_kv:.1f} MB for FA-KV. "
                f"Reduce m, drop MTP, or lower GDN slots."
            )
        else:
            pool_blocks = int(budget_for_kv // MB_PER_BLOCK)
            # Floor at the shared-prefix requirement so the prefix itself fits.
            min_blocks = math.ceil(shared_prefix_tokens / TOKENS_PER_BLOCK)
            note = ""
            if pool_blocks < min_blocks:
                feasible = False
                note = (
                    f"INFEASIBLE: budget allows only {pool_blocks} pool_blocks "
                    f"but shared_prefix needs {min_blocks}. No decode headroom."
                )
                pool_blocks = min_blocks

        # max_ctx: non-contributing to VRAM; size it to the addressable need
        # (or honor caller's value) so context-overflow does not bind first.
        ctx_required = shared_prefix_tokens + m * output_per_turn
        if max_ctx is None:
            mc = max(ctx_required, pool_blocks * TOKENS_PER_BLOCK)
        else:
            mc = max_ctx

        fwd = self.forward(
            quant=quant, m=m, max_ctx=mc, pool_blocks=pool_blocks,
            gdn_snapshot_slots=slots, gdn_reserved_live=rl,
            shared_prefix_tokens=shared_prefix_tokens,
            output_per_turn=output_per_turn, mtp_on=mtp_on,
        )

        return InverseResult(
            pool_blocks=pool_blocks,
            gdn_snapshot_slots=slots,
            gdn_reserved_live=rl,
            forward=fwd,
            feasible=feasible and fwd.fit_target,
            note=note,
        )


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def render_forward(r: ForwardResult, *, quant: str, m: int) -> str:
    lines: list[str] = []
    lines.append(f"=== WL capacity forward ({quant}, m={m}) ===")
    lines.append("")
    lines.append(f"{'tag':<20}{'MB':>12}")
    lines.append(f"{'-'*20}{'-'*12}")
    for name, mb in r.breakdown.as_rows():
        lines.append(f"{name:<20}{mb:>12.1f}")
    lines.append(f"{'-'*20}{'-'*12}")
    lines.append(f"{'TOTAL PEAK':<20}{r.total_peak_mb:>12.1f}")
    lines.append("")
    lines.append(f"safety target : {r.target_mb:>10.0f} MB  -> "
                 f"{'FIT' if r.fit_target else 'OVER'}")
    lines.append(f"hard ceiling  : {r.hard_ceiling_mb:>10.0f} MB  -> "
                 f"{'FIT' if r.fit_hard else 'NO-FIT (OOM)'}")
    headroom_t = r.target_mb - r.total_peak_mb
    headroom_h = r.hard_ceiling_mb - r.total_peak_mb
    lines.append(f"headroom      : target {headroom_t:+.1f} MB | "
                 f"hard {headroom_h:+.1f} MB")
    lines.append("")
    cr = "OK" if r.cache_region_ok else "VIOLATION (<1)"
    lines.append(f"GDN cache_region = slots - reserved_live = "
                 f"{r.cache_region}  [{cr}]")
    fp = "OK" if r.fa_pool_floor_ok else "VIOLATION (init reject)"
    lines.append(f"FA-pool floor   = pool_blocks*{TOKENS_PER_BLOCK} >= max_ctx "
                 f"[{fp}]")
    cg = "OK" if r.cascade_gate_ok else f"VIOLATION (m>{CASCADE_MAX_CONCURRENT})"
    lines.append(f"cascade-N gate  = m <= {CASCADE_MAX_CONCURRENT} (MTP+cascade) "
                 f"[{cg}]")
    lines.append(f"context required = {r.ctx_required_tokens} tokens "
                 f"(max_ctx={r.max_ctx})  -> "
                 f"{'OVERFLOW' if r.ctx_overflow else 'ok'}")
    lines.append(f"approx turn ceiling = {r.turn_ceiling} turns/session "
                 f"(order-of-magnitude estimate)")
    if r.warnings:
        lines.append("")
        lines.append("warnings:")
        for w in r.warnings:
            lines.append(f"  ! {w}")
    # A config can fit VRAM yet be BLOCKED by a hard engine gate (FA-pool floor,
    # cascade-N, or context overflow) -- those prevent the run regardless of
    # memory, so they must override a "FIT" verdict.
    gate_blocked = (not r.fa_pool_floor_ok) or (not r.cascade_gate_ok) or r.ctx_overflow
    if not r.fit_hard:
        verdict = "NO-FIT + BLOCKED" if gate_blocked else "NO-FIT (VRAM OOM)"
    elif gate_blocked:
        verdict = "BLOCKED (config gate)"
    elif not r.fit_target:
        verdict = "FITS-HARD-ONLY"
    else:
        verdict = "FIT"
    lines.append("")
    lines.append(f"VERDICT: {verdict}")
    return "\n".join(lines)


def render_inverse(r: InverseResult, *, quant: str, m: int) -> str:
    lines: list[str] = []
    lines.append(f"=== WL capacity inverse ({quant}, m={m}) ===")
    lines.append("")
    lines.append("suggested config:")
    lines.append(f"  --pool-blocks           {r.pool_blocks}")
    lines.append(f"  GDN_SNAPSHOT_SLOTS      {r.gdn_snapshot_slots}")
    lines.append(f"  GDN_RESERVED_LIVE       {r.gdn_reserved_live}  "
                 f"(cache_region={r.forward.cache_region})")
    if r.note:
        lines.append("")
        lines.append(f"  NOTE: {r.note}")
    lines.append("")
    lines.append(render_forward(r.forward, quant=quant, m=m))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

def run_selftest() -> int:
    """Reproduce the mc=3 measured peak within tolerance; print the residual
    attributed to per_session(m)."""
    model = CapacityModel()
    c = MC3_CONFIG
    fwd = model.forward(
        quant=c["quant"], m=c["m"], max_ctx=c["max_ctx"],
        pool_blocks=c["pool_blocks"], gdn_snapshot_slots=c["gdn_snapshot_slots"],
        gdn_reserved_live=c["gdn_reserved_live"],
        shared_prefix_tokens=c["shared_prefix_tokens"],
        output_per_turn=c["output_per_turn"], mtp_on=c["mtp_on"],
    )
    predicted = fwd.total_peak_mb
    measured = MC3_MEASURED_PEAK_MB
    residual = abs(predicted - measured)

    fixed = (
        WEIGHTS_MB["Q4_K_M"]
        + c["pool_blocks"] * MB_PER_BLOCK
        + c["gdn_snapshot_slots"] * MB_PER_SLOT
        + MTP_MB + BASELINE_SCRATCH_MB
    )
    per_session_total = fwd.breakdown.per_session

    print("=== wl_capacity_model selftest (mc=3) ===")
    print()
    print(render_forward(fwd, quant=c["quant"], m=c["m"]))
    print()
    print("--- calibration reconciliation ---")
    print(f"  measured mc=3 decode peak : {measured:.1f} MB "
          f"(ci-reports-msnt-m3 / server.log line 48)")
    print(f"  predicted peak            : {predicted:.1f} MB")
    print(f"  abs residual              : {residual:.1f} MB "
          f"(tolerance +/- {MC3_SELFTEST_TOL_MB:.0f} MB)")
    print(f"  fixed terms               : {fixed:.1f} MB "
          f"(weights+FA_KV+GDN+MTP+baseline)")
    print(f"  per_session(m) term       : {per_session_total:.1f} MB total "
          f"= {PER_SESSION_MB:.1f} MB/session x {c['m']}")
    print(f"  PER_SESSION_MB (bootstrap): {PER_SESSION_MB:.2f} MB/session "
          f"(ONE point -> refine with m=4)")
    print()
    print(f"  turn-1 prefill peak (ref) : 25711.5 MB (server.log line 39); "
          f"decode peak is +{measured-25711.5:.1f} MB "
          f"(per-session/verify growth folded into per_session(m))")
    print()

    # m=4 VALIDATION: predict the iter5 cascade-ON m=4 config and compare to the
    # measured peak. This is the 2nd (out-of-sample) point -- it confirms the
    # m=3-bootstrapped per_session generalizes to m=4 WITHOUT re-fitting.
    c4 = MC4_CONFIG
    fwd4 = model.forward(
        quant=c4["quant"], m=c4["m"], max_ctx=c4["max_ctx"],
        pool_blocks=c4["pool_blocks"], gdn_snapshot_slots=c4["gdn_snapshot_slots"],
        gdn_reserved_live=c4["gdn_reserved_live"],
        shared_prefix_tokens=c4["shared_prefix_tokens"],
        output_per_turn=c4["output_per_turn"], mtp_on=c4["mtp_on"],
    )
    resid4 = abs(fwd4.total_peak_mb - MC4_MEASURED_PEAK_MB)
    ok4 = resid4 <= MC4_VALIDATE_TOL_MB
    print("--- m=4 validation (out-of-sample, iter5 cascade-ON) ---")
    print(f"  measured m=4 peak         : {MC4_MEASURED_PEAK_MB:.1f} MB "
          f"(ci-reports-msnt-m4-8kfirst-iter5)")
    print(f"  predicted m=4 peak        : {fwd4.total_peak_mb:.1f} MB "
          f"(pool=2000, slots=7, m=4)")
    print(f"  abs residual              : {resid4:.1f} MB "
          f"(tolerance +/- {MC4_VALIDATE_TOL_MB:.0f} MB)  -> "
          f"{'PASS' if ok4 else 'FAIL'}")
    print(f"  m=4 ceiling (model)       : {fwd4.turn_ceiling} turns/session "
          f"(measured iter5 oom_ceiling=2)")
    print()
    ok3 = residual <= MC3_SELFTEST_TOL_MB
    ok = ok3 and ok4
    print(f"SELFTEST: {'PASS' if ok else 'FAIL'} "
          f"(m=3 residual {residual:.1f} MB {'<=' if ok3 else '>'} "
          f"{MC3_SELFTEST_TOL_MB:.0f}; m=4 residual {resid4:.1f} MB "
          f"{'<=' if ok4 else '>'} {MC4_VALIDATE_TOL_MB:.0f})")
    return 0 if ok else 1


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _add_forward_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--quant", default="Q4_K_M", help="weight quant (default Q4_K_M)")
    p.add_argument("--m", type=int, required=True, help="max_concurrent sessions")
    p.add_argument("--pool-blocks", type=int, required=True, dest="pool_blocks")
    p.add_argument("--gdn-snapshot-slots", type=int, required=True,
                   dest="gdn_snapshot_slots")
    p.add_argument("--gdn-reserved-live", type=int, required=True,
                   dest="gdn_reserved_live")
    p.add_argument("--shared-prefix-tokens", type=int, required=True,
                   dest="shared_prefix_tokens")
    p.add_argument("--output-per-turn", type=int, required=True,
                   dest="output_per_turn")
    p.add_argument("--max-ctx", type=int, default=132000, dest="max_ctx")
    p.add_argument("--mtp-on", dest="mtp_on", action="store_true", default=True)
    p.add_argument("--no-mtp", dest="mtp_on", action="store_false")
    p.add_argument("--cascade-on", dest="cascade_on", action="store_true",
                   default=True, help="MTP shared-prefix cascade on (default)")
    p.add_argument("--no-cascade", dest="cascade_on", action="store_false",
                   help="cascade off (bypasses the cascade-N gate; slow decode)")
    p.add_argument("--target", type=float, default=DEFAULT_TARGET_MB,
                   help=f"safety target MB (default {DEFAULT_TARGET_MB})")


def _add_inverse_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--quant", default="Q4_K_M", help="weight quant (default Q4_K_M)")
    p.add_argument("--m", type=int, required=True, help="max_concurrent sessions")
    p.add_argument("--shared-prefix-tokens", type=int, required=True,
                   dest="shared_prefix_tokens")
    p.add_argument("--output-per-turn", type=int, required=True,
                   dest="output_per_turn")
    p.add_argument("--mtp-on", dest="mtp_on", action="store_true", default=True)
    p.add_argument("--no-mtp", dest="mtp_on", action="store_false")
    p.add_argument("--target", type=float, default=DEFAULT_TARGET_MB,
                   help=f"safety target MB (default {DEFAULT_TARGET_MB})")
    p.add_argument("--max-ctx", type=int, default=None, dest="max_ctx",
                   help="optional: pin max_ctx (else auto-sized)")
    p.add_argument("--gdn-snapshot-slots", type=int, default=None,
                   dest="gdn_snapshot_slots", help="optional: pin GDN slots")
    p.add_argument("--gdn-reserved-live", type=int, default=None,
                   dest="gdn_reserved_live",
                   help="optional: pin reserved_live (default m+1)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Predict LAIATH WL-11 GPU peak VRAM + turn ceiling on Arc B390 UMA.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,   # so `--m 4` is NOT swallowed as `--mode` by the top parser
    )
    parser.add_argument(
        "--mode", required=True,
        choices=["forward", "inverse", "selftest"],
        help="forward: config->VRAM; inverse: target->config; selftest: reproduce mc=3",
    )
    args, rest = parser.parse_known_args(argv)

    if args.mode == "selftest":
        return run_selftest()

    sub = argparse.ArgumentParser(prog=f"wl_capacity_model --mode {args.mode}")
    if args.mode == "forward":
        _add_forward_args(sub)
        a = sub.parse_args(rest)
        model = CapacityModel(target_mb=a.target)
        fwd = model.forward(
            quant=a.quant, m=a.m, max_ctx=a.max_ctx,
            pool_blocks=a.pool_blocks, gdn_snapshot_slots=a.gdn_snapshot_slots,
            gdn_reserved_live=a.gdn_reserved_live,
            shared_prefix_tokens=a.shared_prefix_tokens,
            output_per_turn=a.output_per_turn, mtp_on=a.mtp_on,
            cascade_on=a.cascade_on,
        )
        print(render_forward(fwd, quant=a.quant, m=a.m))
        # Non-zero on VRAM OOM OR any hard config gate (floor / cascade-N / ctx).
        usable = fwd.fit_hard and fwd.fa_pool_floor_ok and fwd.cascade_gate_ok \
            and not fwd.ctx_overflow
        return 0 if usable else 1

    # inverse
    _add_inverse_args(sub)
    a = sub.parse_args(rest)
    model = CapacityModel(target_mb=a.target)
    inv = model.inverse(
        quant=a.quant, m=a.m, shared_prefix_tokens=a.shared_prefix_tokens,
        output_per_turn=a.output_per_turn, mtp_on=a.mtp_on,
        target_mb=a.target, max_ctx=a.max_ctx,
        gdn_snapshot_slots=a.gdn_snapshot_slots,
        gdn_reserved_live=a.gdn_reserved_live,
    )
    print(render_inverse(inv, quant=a.quant, m=a.m))
    return 0 if inv.feasible else 1


if __name__ == "__main__":
    sys.exit(main())
