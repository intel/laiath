// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! DFlash2 adaptive verify width controller (t290, plan.md `## t290 adaptive width + lookup`
//! sec. 3.1-3.4). Pure host code: no GPU, no kernel. The wiring into the round is WP-S1p10b.
//!
//! The round's verify width `m` in `2..=max_w` is chosen before the draft pass by expected
//! tokens per ms, `E(m) / c(m)`, with per-request accept rates `p` and an engine-wide cost table.
//! Index convention: `p[j-1]` is P(draft j accepted | drafts 1..j-1 accepted), `ms[m]` is the
//! round cost at width m (indexes 0 and 1 unused).

use anyhow::{anyhow, bail, Result};

/// Largest verify width (block_size cap of the DFlash2 verify path, lib.rs width check [2, 8]).
pub const ADAPT_MAX_W: usize = 8;
/// Accept-rate slots: drafts 1..=7 (plan 3.1).
const NP: usize = 7;

/// Accept-rate prior, engine-wide `g` start value (plan 3.1; B/src/core/batch_engine.cpp:1003-1016).
const PRIOR_P: f32 = 0.6;
/// Prior worth 4 observations: alpha = max(floor, 1/(4+n)) (plan 3.1).
const PRIOR_WEIGHT: f32 = 4.0;
/// Alpha floor of the per-request running mean (plan 3.1).
const ALPHA_FLOOR: f32 = 0.05;
/// Engine-wide `g` follows every observation with this alpha (plan 3.1).
const ALPHA_GLOBAL: f32 = 0.02;
/// Cost-table running-mean alpha (plan 3.2).
const COST_ALPHA: f64 = 0.1;
/// A cost entry is trusted after this many kept samples (plan 3.2).
const COST_TRUST: u32 = 3;
/// A sample above this multiple of the current estimate is clipped to it (plan 3.2, RT-95).
const COST_CLIP: f64 = 2.0;
/// Default hysteresis margin (plan 3.3; B/include/xenithium/core/batch_engine.hpp:461-463).
const DEF_MARGIN: f64 = 0.10;
/// Default hold, in drafter rounds within a request (plan 3.3; same reference).
const DEF_HOLD: u32 = 32;
/// Default explore cadence: every Nth drafter round is an explore candidate; it verifies `min(cur+2, max_w)` only when
/// that width beats `cur` on E/c (`explore_can_win`, t312; plan 3.3).
const DEF_EXPLORE: u32 = 16;
/// Default confidence cut (t365): on at 0.3 on the adaptive route; `conf=off` disables it.
const DEF_CONF: f32 = 0.3;
/// Explore overshoot above `cur` (plan 3.3: the cur+2 form).
const EXPLORE_STEP: usize = 2;
/// Rounds at the start of each request whose cost sample is not kept (t382/t386): round 1 of a request costs 57-100 ms
/// on the target box against 12-21 ms for the request's later rounds at the same m (runs/exp-t386-exp2-*.log
/// `DF2-ROUND`, 10 requests; round 2 is already at the held cost). Kept, its 2x-clipped sample raised the start width's
/// entry by ~10% per request (c(5) 18.13 -> 19.41), and the stale entry kept m=5 from being picked at 32K/64K.
const REQ_START_SKIP: u32 = 1;

/// Default lookup n-gram length (plan 4.1; `B/docs/server-env.md:178`).
const LOOKUP_DEFAULT_N: usize = 4;
/// Lookup yield running-mean alpha (plan 4.2; `B/src/core/batch_engine.cpp:1037-1050`).
const LOOKUP_ALPHA: f64 = 0.3;
/// Pending (undecided) proposals kept per request (plan 4.2).
const LOOKUP_MAX_PENDING: usize = 64;
/// Lookup rounds' prior cost is the drafter round cost minus this (plan 3.2: draft pass ~2.2 ms minus the ingest).
const LOOKUP_PRIOR_SAVING_MS: f64 = 2.0;

/// Default of `LAIATH_DFLASH2_ADAPT_TUNE` key `c0` / `free` for a qwen4moe target on an integrated
/// GPU. `c0` is the cost of a width with no trusted sample: ratios `c0(m)/c0(n)` scale a trusted neighbour; with no sample at
/// all `cost` returns `c0(m)` itself and `cost_lk` subtracts `LOOKUP_PRIOR_SAVING_MS` from it.
/// Source: EXP-W2 = case P01b, four fixed-width DFlash2 runs on the original BF16 drafter at 7a58082af on the PTL
/// box (`.laiath/tasks/12-13-qwen4-dflash2-ptl/runs/P01b-20261217T010740Z.log`, perfbase, prompt 631 tokens, 256 new tokens,
/// 3 timed reps), round_ms_W = 1000 x 256 / (decode tok/s x rounds per request) = 57.79 / 62.26 / 66.60 / 89.84 ms at W 3/4/5/8,
/// OLS of round_ms over W in {3,4,5,8} (the 3-point fit misranks W8 above W5; plan.md 19.15.13).
const IGPU_C0_BASE: f64 = 56.0;
/// Slope of the iGPU `c0` (ms per width step); source as `IGPU_C0_BASE` (EXP-W2 / P01b).
const IGPU_C0_SLOPE: f64 = 6.55;
/// Widest width measured contiguously from 3 in EXP-W2 (P01b): the fit overpredicts every upward cost ratio
/// inside 3..5; m6/m7 are unmeasured, so the margin is kept above this width (plan.md 19.15.13).
const IGPU_FREE_MAX: usize = 5;
/// PROXY cost shape `c0(m) = 14.1 + 1.86*(m-3)` ms: HEAD profile w=3 / w=8 points, linear between
/// (plan 3.2, inferred). Only ratios of `c0` are used. Default (B70 / dGPU / non-qwen4moe) base of `LAIATH_DFLASH2_ADAPT_TUNE` key `c0`.
const DEF_C0_BASE: f64 = 14.1;
/// Default slope of `c0`; see `DEF_C0_BASE`.
const DEF_C0_SLOPE: f64 = 1.86;

/// How a round picks between a lookup chain and the draft pass (plan 4.2). `Force` and `Off` are test hooks
/// (`lookup=force|off` in `LAIATH_DFLASH2_ADAPT_TUNE`); no production default sets either.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LookupMode {
    /// Scored yield per ms against the drafter's (plan 4.2).
    Auto,
    /// Take a lookup round whenever a proposal exists (U17).
    Force,
    /// Never take a lookup round (U17 comparison run).
    Off,
}

/// Tunables of `LAIATH_DFLASH2_ADAPT_TUNE` (plan 3.3, 4.2).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tune {
    pub margin: f64,
    pub hold: u32,
    pub explore: u32,
    pub lookup: LookupMode,
    /// R4-1 per-round confidence cut (`conf=<x>`, x in (0, 1]): a drafter round verifies only the draft positions whose
    /// chain confidence is strictly greater than x. Default 0.3; `conf=off` -> `None` = off.
    pub conf: Option<f32>,
    /// Base of the cost shape `c0(m) = c0_base + c0_slope * (m - 3)` (`c0=<base>:<slope>`).
    pub c0_base: f64,
    /// Slope of the cost shape (`c0=<base>:<slope>`).
    pub c0_slope: f64,
    /// An upward switch to a width <= `free_max` needs no margin while the candidate's or the current width's cost is
    /// extrapolated (`free=<n>`; 0 = margin always). The verify stays full-width; only the width choice changes.
    pub free_max: usize,
}

impl Default for Tune {
    fn default() -> Self {
        Tune {
            margin: DEF_MARGIN,
            hold: DEF_HOLD,
            explore: DEF_EXPLORE,
            lookup: LookupMode::Auto,
            conf: Some(DEF_CONF),
            c0_base: DEF_C0_BASE,
            c0_slope: DEF_C0_SLOPE,
            free_max: 0,
        }
    }
}

impl Tune {
    /// Cost shape for widths with no trusted sample (only ratios are used).
    pub fn c0(&self, m: usize) -> f64 {
        self.c0_base + self.c0_slope * (m as f64 - 3.0)
    }

    /// iGPU (qwen4moe target on an integrated GPU) calibration, else the default.
    pub fn for_platform(igpu: bool) -> Tune {
        if igpu {
            Tune { c0_base: IGPU_C0_BASE, c0_slope: IGPU_C0_SLOPE, free_max: IGPU_FREE_MAX, ..Tune::default() }
        } else {
            Tune::default()
        }
    }
}

/// The platform tune to install when the controller still holds the default tune (a tune a caller or test already set is
/// kept): `Some(for_platform(true))` iff `q4m_igpu` and `cur` is the default, else `None`.
pub fn platform_tune(cur: &Tune, q4m_igpu: bool) -> Option<Tune> {
    if q4m_igpu && *cur == Tune::default() {
        Some(Tune::for_platform(true))
    } else {
        None
    }
}

/// `LAIATH_DFLASH2_LOOKUP` (RT-102): the n-gram length of the lookup index. Unset -> 4 (reference default,
/// `B/docs/server-env.md:178`), `0` -> off, `2..=8` -> n, anything else is an error.
pub fn parse_lookup(raw: Option<&str>) -> Result<usize> {
    match raw {
        None => Ok(LOOKUP_DEFAULT_N),
        Some(s) => match s.parse::<usize>() {
            Ok(0) => Ok(0),
            Ok(n) if (2..=8).contains(&n) => Ok(n),
            _ => bail!("LAIATH_DFLASH2_LOOKUP={s:?} is invalid (use 0 for off, or 2..=8)"),
        },
    }
}

/// `LAIATH_DFLASH2_ADAPTIVE`: unset or `1` -> true, `0` -> false, anything else is an error (RT-102).
pub fn parse_adaptive(raw: Option<&str>) -> Result<bool> {
    match raw {
        None | Some("1") => Ok(true),
        Some("0") => Ok(false),
        Some(o) => bail!("LAIATH_DFLASH2_ADAPTIVE={o:?} is invalid (use 0 or 1)"),
    }
}

/// `LAIATH_DFLASH2_ADAPT_TUNE`: comma list of `key=value`, keys `margin`, `hold`, `explore`,
/// each a positive number (RT-102), `conf` a number in (0, 1], `c0=<base>:<slope>`, `free=<n>` (0..=8), `conf=off` and `lookup` a test hook.
/// Unset or empty -> defaults.
pub fn parse_adapt_tune(raw: Option<&str>) -> Result<Tune> {
    parse_adapt_tune_on(raw, Tune::default())
}

/// `parse_adapt_tune` starting from `base` instead of the default (the platform tune).
pub fn parse_adapt_tune_on(raw: Option<&str>, base: Tune) -> Result<Tune> {
    let mut t = base;
    let raw = match raw {
        Some(r) if !r.trim().is_empty() => r,
        _ => return Ok(t),
    };
    for item in raw.split(',') {
        let (k, v) = item
            .split_once('=')
            .ok_or_else(|| anyhow!("LAIATH_DFLASH2_ADAPT_TUNE item {item:?} is not key=value"))?;
        let (k, v) = (k.trim(), v.trim());
        match k {
            "margin" => {
                let x: f64 = v.parse().map_err(|_| anyhow!("margin={v:?} is not a number"))?;
                if !(x.is_finite() && x > 0.0) {
                    bail!("margin={v:?} must be a positive number");
                }
                t.margin = x;
            }
            "hold" | "explore" => {
                let x: u32 = v
                    .parse()
                    .map_err(|_| anyhow!("{k}={v:?} must be a positive integer"))?;
                if x == 0 {
                    bail!("{k}=0 must be a positive integer");
                }
                if k == "hold" {
                    t.hold = x;
                } else {
                    t.explore = x;
                }
            }
            "lookup" => {
                t.lookup = match v {
                    "force" => LookupMode::Force,
                    "off" => LookupMode::Off,
                    _ => bail!("lookup={v:?} must be force or off (test hooks)"),
                };
            }
            "conf" if v == "off" => t.conf = None,
            "conf" => {
                let x: f32 = v.parse().map_err(|_| anyhow!("conf={v:?} is not a number"))?;
                if !(x.is_finite() && x > 0.0 && x <= 1.0) {
                    bail!("conf={v:?} must be a number in (0, 1] or off (strict cut: a position is kept when its chain confidence is > conf)");
                }
                t.conf = Some(x);
            }
            "c0" => {
                let (b, s) = v.split_once(':').ok_or_else(|| anyhow!("c0={v:?} must be <base>:<slope>"))?;
                let b: f64 = b.trim().parse().map_err(|_| anyhow!("c0={v:?}: base is not a number"))?;
                let s: f64 = s.trim().parse().map_err(|_| anyhow!("c0={v:?}: slope is not a number"))?;
                if !(b.is_finite() && b > 0.0 && s.is_finite() && s >= 0.0) {
                    bail!("c0={v:?} needs a finite base > 0 and a finite slope >= 0");
                }
                t.c0_base = b;
                t.c0_slope = s;
            }
            "free" => {
                let x: usize = v.parse().map_err(|_| anyhow!("free={v:?} must be an integer 0..=8"))?;
                if x > ADAPT_MAX_W {
                    bail!("free={v:?} must be an integer 0..=8");
                }
                t.free_max = x;
            }
            other => bail!(
                "LAIATH_DFLASH2_ADAPT_TUNE unknown key {other:?} (known: margin, hold, explore, lookup, conf, c0, free)"
            ),
        }
    }
    Ok(t)
}

/// Per-request accept statistics (plan 3.1).
#[derive(Clone, Debug)]
pub struct ReqAccept {
    pub p: [f32; NP],
    pub n: [u32; NP],
}

impl ReqAccept {
    /// Seed `p` from the engine-wide prior `g`.
    pub fn new(ctl: &WidthCtl) -> ReqAccept {
        ReqAccept { p: ctl.g, n: [0; NP] }
    }
}

/// Per-session width state of a batched round (Q-S2-3 a): the per-request part of [`WidthCtl`] (`cur`, `since`,
/// `rounds`) plus the session's [`ReqAccept`]. Made by [`WidthCtl::begin_slot`], driven by `pick_slot`/`observe_slot`.
#[derive(Clone, Debug)]
pub struct SlotWidth {
    pub cur: usize,
    pub since: u32,
    pub rounds: u32,
    pub req: ReqAccept,
}

/// Engine-wide width controller (persists across requests).
#[derive(Clone, Debug)]
pub struct WidthCtl {
    pub g: [f32; NP],
    pub ms: [f64; ADAPT_MAX_W + 1],
    pub n_ms: [u32; ADAPT_MAX_W + 1],
    pub seen: [bool; ADAPT_MAX_W + 1],
    pub cur: usize,
    pub since: u32,
    pub rounds: u32,
    pub start: usize,
    pub tune: Tune,
    /// Lookup rounds' own cost table `c_lk(m)` (plan 3.2; same rules as `ms`).
    pub ms_lk: [f64; ADAPT_MAX_W + 1],
    pub n_lk: [u32; ADAPT_MAX_W + 1],
    pub seen_lk: [bool; ADAPT_MAX_W + 1],
    /// Lookup counters of the current request (RT-104), reset by `begin_request`.
    pub lk_stats: LookupStats,
    /// Confidence-cut counters of the current request (R4-1; set by the round loop at the end, reset by `begin_request`).
    pub cut_stats: CutStats,
    /// Rounds (drafter and lookup) observed in the current request, saturating; `begin_request` sets 0 and the first
    /// [`REQ_START_SKIP`] rounds keep no cost sample. `new` starts past the skip (no request open: every sample kept).
    pub req_round: u32,
}

/// Per-request confidence-cut counters (WP-S1p12): drafter rounds cut, and drafter rounds per verified width `m`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CutStats {
    pub cut: u32,
    pub m_hist: [u32; ADAPT_MAX_W + 1],
}

/// Per-request lookup counters behind the `DF2-LOOKUP` stats line (RT-104) and the U17 asserts.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LookupStats {
    /// Lookup rounds taken.
    pub used: u32,
    /// Drafts accepted in lookup rounds.
    pub accepted: u32,
    /// Drafter rounds whose previous round was a lookup round.
    pub draft_after_lookup: u32,
    /// Final scored yield of the request's `Lookup` (set by the round loop at the end).
    pub yield_final: f64,
}

impl WidthCtl {
    /// `start` = `DF2_VERIFY_WIDTH_DEFAULT` (plan 3.3).
    pub fn new(start: usize, tune: Tune) -> WidthCtl {
        WidthCtl {
            g: [PRIOR_P; NP],
            ms: [0.0; ADAPT_MAX_W + 1],
            n_ms: [0; ADAPT_MAX_W + 1],
            seen: [false; ADAPT_MAX_W + 1],
            cur: start,
            since: 0,
            rounds: 0,
            start,
            tune,
            ms_lk: [0.0; ADAPT_MAX_W + 1],
            n_lk: [0; ADAPT_MAX_W + 1],
            seen_lk: [false; ADAPT_MAX_W + 1],
            lk_stats: LookupStats::default(),
            cut_stats: CutStats::default(),
            req_round: REQ_START_SKIP,
        }
    }

    /// Counts a round of the current request; true when its cost sample is kept (past the request-start rounds).
    fn count_round(&mut self) -> bool {
        self.req_round = self.req_round.saturating_add(1);
        self.req_round > REQ_START_SKIP
    }

    /// E(m) = 1 + sum_{j=1}^{m-1} prod_{i<=j} p[i] (plan 3.3).
    pub fn expected(&self, req: &ReqAccept, m: usize) -> f64 {
        let mut e = 1.0f64;
        let mut prod = 1.0f64;
        for j in 1..m.min(NP + 1) {
            prod *= req.p[j - 1] as f64;
            e += prod;
        }
        e
    }

    /// c(m): kept mean when trusted, else neighbour scaling by `c0` (plan 3.2 rules, RT-95).
    pub fn cost(&self, m: usize) -> f64 {
        if self.n_ms[m] >= COST_TRUST {
            return self.ms[m];
        }
        let mut best: Option<usize> = None;
        for n in 2..=ADAPT_MAX_W {
            if n != m && self.n_ms[n] >= COST_TRUST {
                let better = match best {
                    None => true,
                    Some(b) => n.abs_diff(m) < b.abs_diff(m),
                };
                if better {
                    best = Some(n);
                }
            }
        }
        if let Some(n) = best {
            return self.tune.c0(m) / self.tune.c0(n) * self.ms[n];
        }
        if self.n_ms[self.start] >= 1 {
            return self.tune.c0(m) / self.tune.c0(self.start) * self.ms[self.start];
        }
        self.tune.c0(m)
    }

    fn ratio(&self, req: &ReqAccept, m: usize) -> f64 {
        self.expected(req, m) / self.cost(m)
    }

    /// argmax over `2..=max_w` of E(m)/c(m); ties go to the lower m.
    pub fn argmax(&self, req: &ReqAccept, max_w: usize) -> usize {
        let mut best = 2;
        let mut br = self.ratio(req, 2);
        for m in 3..=max_w {
            let r = self.ratio(req, m);
            if r > br {
                br = r;
                best = m;
            }
        }
        best
    }

    /// Request start (RT-97): `cur` is the argmax on this request's prior, no hold: `since` starts at `hold`, so the
    /// request's own accept rates can move `cur` (by the margin) from its first round. t312: with `since = 0` a prose
    /// request after code requests started at cur=5 (prior from `g`) and stayed there 32+ rounds (t309/exp-3:
    /// m5 n=37, +4.5 ms per round against m=3 at the same accept).
    pub fn begin_request(&mut self, req: &ReqAccept, max_w: usize) {
        self.cur = self.argmax(req, max_w);
        self.since = self.tune.hold;
        self.rounds = 0;
        self.lk_stats = LookupStats::default();
        self.cut_stats = CutStats::default();
        self.req_round = 0;
    }

    /// c_lk(m): lookup round cost. Kept mean when trusted, else the nearest trusted lookup m scaled by `c0`, else
    /// the drafter cost minus the saved draft pass (plan 3.2), never below 1 ms.
    pub fn cost_lk(&self, m: usize) -> f64 {
        if self.n_lk[m] >= COST_TRUST {
            return self.ms_lk[m];
        }
        let mut best: Option<usize> = None;
        for n in 2..=ADAPT_MAX_W {
            if n != m && self.n_lk[n] >= COST_TRUST {
                let better = match best {
                    None => true,
                    Some(b) => n.abs_diff(m) < b.abs_diff(m),
                };
                if better {
                    best = Some(n);
                }
            }
        }
        if let Some(n) = best {
            return self.tune.c0(m) / self.tune.c0(n) * self.ms_lk[n];
        }
        (self.cost(m) - LOOKUP_PRIOR_SAVING_MS).max(1.0)
    }

    /// Record a finished lookup round (RT-104): counts it, adds its cost sample to `c_lk(m)` (first sample per m
    /// discarded, then clipped to 2x, as for `c(m)`). Request-start rounds (`count_round` false, `REQ_START_SKIP`) keep no
    /// cost sample. It never touches `p[j]`, `g`, `c(m)`, `rounds` or `since`.
    pub fn lookup_observe(&mut self, m: usize, accept_len: usize, round_ms: f64) {
        self.lk_stats.used += 1;
        self.lk_stats.accepted += accept_len as u32;
        if !self.count_round() {
            return;
        }
        if !self.seen_lk[m] {
            self.seen_lk[m] = true;
            return;
        }
        if !(round_ms.is_finite() && round_ms > 0.0) {
            return;
        }
        let s = round_ms.min(COST_CLIP * self.cost_lk(m));
        if self.n_lk[m] == 0 {
            self.ms_lk[m] = s;
        } else {
            let a = COST_ALPHA.max(1.0 / (self.n_lk[m] as f64 + 1.0));
            self.ms_lk[m] += a * (s - self.ms_lk[m]);
        }
        self.n_lk[m] += 1;
    }

    /// Width of the next drafter round (plan 3.3): hold, margin, explore.
    pub fn pick(&mut self, req: &ReqAccept, max_w: usize) -> usize {
        self.rounds += 1;
        self.since += 1;
        self.cur = self.cur.clamp(2, max_w);
        let best = self.argmax(req, max_w);
        // iGPU calibration (plan.md 19.14.9): an upward switch inside the measured range needs no margin while either
        // compared width's cost is still extrapolated. `free_max == 0` (B70, non-q4m) -> never free.
        let free = best > self.cur
            && best <= self.tune.free_max
            && (self.n_ms[best] < COST_TRUST || self.n_ms[self.cur] < COST_TRUST);
        let margin = if free { 0.0 } else { self.tune.margin };
        if best != self.cur
            && self.since >= self.tune.hold
            && self.ratio(req, best) > self.ratio(req, self.cur) * (1.0 + margin)
        {
            self.cur = best;
            self.since = 0;
        }
        if self.rounds % self.tune.explore == 0 {
            let m_e = (self.cur + EXPLORE_STEP).min(max_w);
            if m_e > self.cur && self.explore_can_win(req, m_e) {
                return m_e;
            }
        }
        self.cur
    }

    /// t312: an explore round is taken only when `m_e` already beats `cur` on the current estimates, E/c with the
    /// request's `p` (unobserved positions keep their prior from `g`) and the cost table. Explore rounds cost about 2x
    /// a held round at the same m on the target box (t309/exp-3: m5 verify 29.5 ms as an explore after m3 rounds vs
    /// 15.5 ms held; m7 46-51 ms), which made the fixed every-16th explore the whole def/fixed gap (prose 8 rounds x
    /// ~+18 ms, under 0.02 tokens gained each; code 4 x ~+33 ms). The cost table keeps the explore samples, so an m
    /// whose rounds are slow stops being explored by itself.
    fn explore_can_win(&self, req: &ReqAccept, m_e: usize) -> bool {
        self.ratio(req, m_e) > self.ratio(req, self.cur)
    }

    /// Accept-rate half of [`observe`](Self::observe): only j < m and j <= accept_len + 1 (plan 3.1). Updates the
    /// request's `p`/`n` and the engine-wide prior `g`; never the cost table.
    pub fn observe_accept(&mut self, req: &mut ReqAccept, m: usize, accept_len: usize) {
        for j in 1..m.min(NP + 1) {
            if j > accept_len + 1 {
                break;
            }
            let x = if j <= accept_len { 1.0f32 } else { 0.0 };
            let i = j - 1;
            let alpha = ALPHA_FLOOR.max(1.0 / (PRIOR_WEIGHT + req.n[i] as f32));
            req.p[i] += alpha * (x - req.p[i]);
            req.n[i] += 1;
            self.g[i] += ALPHA_GLOBAL * (x - self.g[i]);
        }
    }

    /// Q-S2-3 (a): width state of one batched session: its own `cur`/`since`/`rounds` and `ReqAccept`; the cost table
    /// stays the engine-wide solo one (no per-round `gpu.sync` sample in a batched round).
    pub fn begin_slot(&self, max_w: usize) -> SlotWidth {
        let req = ReqAccept::new(self);
        let cur = self.argmax(&req, max_w);
        SlotWidth { cur, since: self.tune.hold, rounds: 0, req }
    }

    /// `pick` for one session: runs the same hold/margin/explore rule on the session's own `cur`, `since`, `rounds`
    /// and `ReqAccept` (swapped into the controller for the call, so there is one implementation of the rule).
    pub fn pick_slot(&mut self, st: &mut SlotWidth, max_w: usize) -> usize {
        std::mem::swap(&mut self.cur, &mut st.cur);
        std::mem::swap(&mut self.since, &mut st.since);
        std::mem::swap(&mut self.rounds, &mut st.rounds);
        let m = self.pick(&st.req, max_w);
        std::mem::swap(&mut self.cur, &mut st.cur);
        std::mem::swap(&mut self.since, &mut st.since);
        std::mem::swap(&mut self.rounds, &mut st.rounds);
        m
    }

    /// Record a finished batched round of one session: accept rates only (no cost sample).
    pub fn observe_slot(&mut self, st: &mut SlotWidth, m: usize, accept_len: usize) {
        self.observe_accept(&mut st.req, m, accept_len);
    }

    /// Record a finished round: `accept_len` = accepted drafts (0..=m-1), `round_ms` = wall ms. `cut` (R4-1, RT-115): the
    /// round's draft head ran at the picked width but the verify at the narrower `m`, so its cost is not `c(m)`: the
    /// accept rates of the verified positions update, the cost table does not. Request-start rounds (`count_round`
    /// false, `REQ_START_SKIP`) keep no cost sample either.
    pub fn observe(&mut self, req: &mut ReqAccept, m: usize, accept_len: usize, round_ms: f64, cut: bool) {
        self.observe_accept(req, m, accept_len);
        // Request-start rounds (t386) count even when cut, so the skip is by round position in the request.
        let keep = self.count_round();
        if cut || !keep {
            return;
        }
        // Cost table: first sample per m discarded, then clipped to 2x the current estimate (RT-95).
        if !self.seen[m] {
            self.seen[m] = true;
            return;
        }
        if !(round_ms.is_finite() && round_ms > 0.0) {
            return;
        }
        let s = round_ms.min(COST_CLIP * self.cost(m));
        if self.n_ms[m] == 0 {
            self.ms[m] = s;
        } else {
            // Running mean until it is as slow as COST_ALPHA, then an EMA with COST_ALPHA.
            let a = COST_ALPHA.max(1.0 / (self.n_ms[m] as f64 + 1.0));
            self.ms[m] += a * (s - self.ms[m]);
        }
        self.n_ms[m] += 1;
    }
}

/// One proposal waiting for the committed tokens to decide it.
#[derive(Clone, Debug)]
struct PendingProp {
    /// Index in `toks` of the first proposed token.
    pos: usize,
    toks: Vec<u32>,
}

/// Per-request prompt-lookup state (plan 4.1-4.2; forms from `B/src/core/batch_engine.cpp:1019-1066`):
/// an n-gram index over the request's tokens, and the scored yield of its proposals.
#[derive(Clone, Debug)]
pub struct Lookup {
    n: usize,
    /// Hash of the n tokens ending at q-1 -> q, the latest q whose token `toks[q]` is known.
    map: std::collections::HashMap<u64, u32>,
    /// `toks[..indexed]` have been indexed: entries exist for every q in `n..indexed`.
    indexed: usize,
    pending: Vec<PendingProp>,
    /// Running mean of `1 + matched prefix` over decided proposals, start 1.0.
    pub yield_: f64,
}

fn lk_hash(w: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &t in w {
        h ^= t as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

impl Lookup {
    /// `n` = match length (`parse_lookup`; 0 is accepted and never proposes).
    pub fn new(n: usize) -> Lookup {
        Lookup { n, map: Default::default(), indexed: 0, pending: Vec::new(), yield_: 1.0 }
    }

    /// Index `toks` (prompt + committed tokens) incrementally: only the positions past the last call are added.
    pub fn index(&mut self, toks: &[u32]) {
        if self.n == 0 {
            return;
        }
        if toks.len() < self.indexed {
            // Not a prefix extension (never happens in the round loop): rebuild.
            self.map.clear();
            self.indexed = 0;
        }
        for q in self.indexed.max(self.n)..toks.len() {
            self.map.insert(lk_hash(&toks[q - self.n..q]), q as u32);
        }
        self.indexed = toks.len();
    }

    /// Up to `k` tokens that followed the latest earlier occurrence of the last `n` tokens of `toks`; empty when
    /// there is no (collision-free) match or fewer than 2 tokens would be proposed. A non-empty proposal is also
    /// kept as pending, to be scored by `score`. Call `index(toks)` first.
    pub fn propose(&mut self, toks: &[u32], k: usize) -> Vec<u32> {
        let len = toks.len();
        if self.n == 0 || len < self.n || k < 2 {
            return Vec::new();
        }
        let suffix = &toks[len - self.n..];
        let q = match self.map.get(&lk_hash(suffix)) {
            Some(&q) => q as usize,
            None => return Vec::new(),
        };
        if q >= len || q < self.n || &toks[q - self.n..q] != suffix {
            return Vec::new(); // hash collision costs a missed proposal only
        }
        let prop: Vec<u32> = toks[q..len.min(q + k)].to_vec();
        if prop.len() < 2 {
            return Vec::new();
        }
        if self.pending.len() >= LOOKUP_MAX_PENDING {
            self.pending.remove(0);
        }
        self.pending.push(PendingProp { pos: len, toks: prop.clone() });
        prop
    }

    /// Decide the pending proposals by the committed tokens `toks`: yield sample = 1 + matched prefix, running mean
    /// alpha 0.3. A proposal whose compared prefix is still all matching and not yet fully committed stays pending.
    pub fn score(&mut self, toks: &[u32]) {
        let mut keep = Vec::with_capacity(self.pending.len());
        for p in std::mem::take(&mut self.pending) {
            let mut matched = 0usize;
            let mut decided = false;
            while matched < p.toks.len() {
                let at = p.pos + matched;
                if at >= toks.len() {
                    break;
                }
                if toks[at] != p.toks[matched] {
                    decided = true;
                    break;
                }
                matched += 1;
            }
            if matched == p.toks.len() {
                decided = true;
            }
            if decided {
                self.yield_ += LOOKUP_ALPHA * ((1 + matched) as f64 - self.yield_);
            } else {
                keep.push(p);
            }
        }
        self.pending = keep;
    }

    /// Choice rule (plan 4.2): a lookup round when a proposal of `prop_len` tokens exists, `prop_len + 1 <= max_w`
    /// and its scored yield per ms beats the drafter's `E(m*)/c(m*)` at `m_star`.
    pub fn wins(&self, ctl: &WidthCtl, req: &ReqAccept, prop_len: usize, max_w: usize, m_star: usize) -> bool {
        let m_lk = prop_len + 1;
        if self.n == 0 || prop_len == 0 || m_lk > max_w {
            return false;
        }
        match ctl.tune.lookup {
            LookupMode::Off => false,
            LookupMode::Force => true,
            LookupMode::Auto => self.yield_ / ctl.cost_lk(m_lk) > ctl.expected(req, m_star) / ctl.cost(m_star),
        }
    }

    /// Number of undecided proposals (tests).
    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    /// Number of index entries (tests).
    pub fn index_len(&self) -> usize {
        self.map.len()
    }
}

// ---- WP-S1p12: chain confidence, the confidence cut, and the two count diagnostics ----

/// Chain confidence of the drafter's chosen ids (R4-1). Draft row j has `k` top-k raw logits `unary[j*k..(j+1)*k]` with
/// ids `candidates[j*k..(j+1)*k]`; `p_j` is the softmax over those k values (row max subtracted, no log-sum-exp)
/// evaluated at the slot whose id is `chosen[j]` (0.0 when absent). `c_j = p_0 * ... * p_j`. A top-16-renormalised
/// probability, an upper bound of the vocabulary probability (inferred): used only for ranking and the cut.
/// RT-119: a row with no finite value, or whose chosen value is not finite, gives p = 0; the result has no NaN.
pub fn chain_conf(unary: &[f32], candidates: &[u32], chosen: &[u32], k: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(chosen.len());
    let mut c = 1.0f32;
    for (j, &id) in chosen.iter().enumerate() {
        let (lo, hi) = (j * k, (j + 1) * k);
        let p = if k == 0 || hi > unary.len() || hi > candidates.len() {
            0.0
        } else {
            let (row, ids) = (&unary[lo..hi], &candidates[lo..hi]);
            let mx = row.iter().copied().filter(|v| v.is_finite()).fold(f32::NEG_INFINITY, f32::max);
            match ids.iter().position(|&x| x == id) {
                Some(s) if mx.is_finite() && row[s].is_finite() => {
                    let sum: f32 = row.iter().copied().filter(|v| v.is_finite()).map(|v| (v - mx).exp()).sum();
                    ((row[s] - mx).exp() / sum).clamp(0.0, 1.0)
                }
                _ => 0.0,
            }
        };
        c *= p;
        out.push(c);
    }
    out
}

/// Number of draft positions a drafter round verifies after the confidence cut: `None` -> `conf.len()`; else the largest
/// `n` in `1..=conf.len()` with `conf[n-1] > tau` (strict, RT-109), 1 when none (the verify width never drops below 2).
pub fn conf_cut_len(conf: &[f32], tau: Option<f32>) -> usize {
    let tau = match tau {
        None => return conf.len(),
        Some(t) => t,
    };
    (1..=conf.len()).rev().find(|&n| conf[n - 1] > tau).unwrap_or(1).min(conf.len())
}

/// `DF2-CONF-CAL` accumulator of one request (R4-1 calibration): per verified draft position, the confidence bin
/// `floor(10 * c)` (c = 1.0 in bin 9; a NaN or non-positive c in bin 0), proposed count and accepted count.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ConfCal {
    pub prop: [u64; 10],
    pub acc: [u64; 10],
}

impl ConfCal {
    pub fn bin(c: f32) -> usize {
        if !(c > 0.0) {
            0
        } else if c >= 1.0 {
            9
        } else {
            ((c * 10.0).floor() as usize).min(9)
        }
    }

    /// Add one drafter round: the first `verified` positions of `conf` (positions cut off are not verified and not
    /// counted); position j is accepted when `j < accepted`. An empty `conf` (a lookup round, RT-114) adds nothing.
    pub fn record(&mut self, conf: &[f32], verified: usize, accepted: usize) {
        for (j, &c) in conf.iter().take(verified).enumerate() {
            let b = Self::bin(c);
            self.prop[b] += 1;
            if j < accepted {
                self.acc[b] += 1;
            }
        }
    }

    pub fn line(&self) -> String {
        let f = |a: &[u64; 10]| a.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",");
        format!("DF2-CONF-CAL bins=10 prop={} acc={}", f(&self.prop), f(&self.acc))
    }
}

/// `Q4M-EXPERT-UNION` accumulator of one request (R4-2 input): per verify width m, the distinct routed experts of every
/// MoE layer of every verify call, overall and per gate dtype (GGML ids 12 Q4_K, 13 Q5_K, 23 IQ4_XS).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ExpertUnionStats {
    by_m: std::collections::BTreeMap<usize, EuAcc>,
}

#[derive(Clone, Debug, Default, PartialEq)]
struct EuAcc {
    layers: std::collections::BTreeSet<usize>,
    n: u64,
    sum: u64,
    min: u64,
    max: u64,
    /// (sum, count) for dtype 12, 13, 23.
    dt: [(u64, u64); 3],
}

impl ExpertUnionStats {
    /// One layer of one verify call: `distinct` experts among the `m * k` routed ids.
    pub fn add(&mut self, il: usize, dtype: u32, distinct: usize, m: usize) {
        let a = self.by_m.entry(m).or_default();
        let d = distinct as u64;
        if a.n == 0 {
            a.min = d;
            a.max = d;
        } else {
            a.min = a.min.min(d);
            a.max = a.max.max(d);
        }
        a.layers.insert(il);
        a.n += 1;
        a.sum += d;
        if let Some(i) = [12u32, 13, 23].iter().position(|&x| x == dtype) {
            a.dt[i].0 += d;
            a.dt[i].1 += 1;
        }
    }

    pub fn is_empty(&self) -> bool {
        self.by_m.is_empty()
    }

    /// One line per verify width m seen, in m order. `verifies` = records / distinct layers.
    pub fn lines(&self) -> Vec<String> {
        let mean = |s: u64, n: u64| if n == 0 { 0.0 } else { s as f64 / n as f64 };
        self.by_m
            .iter()
            .map(|(m, a)| {
                let l = a.layers.len().max(1) as u64;
                format!(
                    "Q4M-EXPERT-UNION m={m} verifies={} layers={} mean={:.3} min={} max={} q4k={:.3} q5k={:.3} iq4xs={:.3}",
                    a.n / l, a.layers.len(), mean(a.sum, a.n), a.min, a.max,
                    mean(a.dt[0].0, a.dt[0].1), mean(a.dt[1].0, a.dt[1].1), mean(a.dt[2].0, a.dt[2].1),
                )
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c0(m: usize) -> f64 {
        Tune::default().c0(m)
    }

    fn ctl() -> WidthCtl {
        WidthCtl::new(3, Tune::default())
    }

    /// Trusted cost table `f(m)`.
    fn trusted(c: &mut WidthCtl, f: impl Fn(usize) -> f64) {
        for m in 2..=ADAPT_MAX_W {
            c.ms[m] = f(m);
            c.n_ms[m] = COST_TRUST;
            c.seen[m] = true;
        }
    }

    fn req_p(c: &WidthCtl, p: f32) -> ReqAccept {
        let mut r = ReqAccept::new(c);
        r.p = [p; NP];
        r
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn adapt_expected_fixed_table() {
        let c = ctl();
        let r = req_p(&c, 0.5);
        assert!((c.expected(&r, 2) - 1.5).abs() < 1e-9);
        assert!((c.expected(&r, 3) - 1.75).abs() < 1e-9);
        assert!((c.expected(&r, 8) - (2.0 - 1.0 / 128.0)).abs() < 1e-6);
        let mut r2 = ReqAccept::new(&c);
        r2.p = [0.9, 0.8, 0.5, 0.5, 0.5, 0.5, 0.5];
        assert!((c.expected(&r2, 4) - 2.98).abs() < 1e-6);
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn adapt_argmax_over_cost() {
        let mut c = ctl();
        trusted(&mut c, c0);
        assert_eq!(c.argmax(&req_p(&c, 0.9), 8), 8);
        assert_eq!(c.argmax(&req_p(&c, 0.3), 8), 2);
        assert_eq!(c.argmax(&req_p(&c, 0.9), 5), 5);
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn adapt_hold_and_explore_schedule() {
        let mut c = ctl();
        trusted(&mut c, |_| 1.0);
        let r = req_p(&c, 0.9);
        c.begin_request(&r, 8);
        // A switch to 3 just happened (hold counter at 0); t312 starts a request with the hold already over.
        c.cur = 3;
        c.since = 0;
        let mut got = Vec::new();
        for _ in 0..32 {
            got.push(c.pick(&r, 8));
        }
        for (i, w) in got.iter().enumerate() {
            let round = i + 1;
            let want = match round {
                16 => 5,  // explore: min(cur+2, max_w)
                32 => 8,  // hold over: switch to the winner (explore is min(8+2, 8))
                _ => 3,   // held at cur
            };
            assert_eq!(*w, want, "round {round}");
        }
        assert_eq!(c.cur, 8);
        assert_eq!(c.since, 0);
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn adapt_margin_blocks_small_gain() {
        let mut c = ctl();
        // p = 1: E(m) = m. ms[3] = 1, ms[4] such that ratio(4) = 1.05 * ratio(3) (< margin 0.10).
        trusted(&mut c, |_| 100.0);
        c.ms[3] = 1.0;
        c.ms[4] = 4.0 / (3.0 * 1.05);
        let r = req_p(&c, 1.0);
        c.cur = 3;
        c.since = 100;
        assert_eq!(c.pick(&r, 4), 3, "5% gain is inside the margin");
        // 20% gain beats the margin.
        c.ms[4] = 4.0 / (3.0 * 1.20);
        c.since = 100;
        c.rounds = 0;
        assert_eq!(c.pick(&r, 4), 4);
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn adapt_neighbour_scaling() {
        let mut c = ctl();
        assert!((c.cost(6) - c0(6)).abs() < 1e-9, "no sample at all -> c0");
        c.ms[3] = 10.0;
        c.n_ms[3] = 1;
        assert!((c.cost(6) - c0(6) / c0(3) * 10.0).abs() < 1e-9, "start width kept sample");
        c.ms[5] = 20.0;
        c.n_ms[5] = COST_TRUST;
        assert!((c.cost(7) - c0(7) / c0(5) * 20.0).abs() < 1e-9, "nearest trusted n=5");
        assert!((c.cost(4) - c0(4) / c0(5) * 20.0).abs() < 1e-9);
        c.ms[3] = 10.0;
        c.n_ms[3] = COST_TRUST;
        // m = 4 is equidistant from 3 and 5: the lower trusted m wins.
        assert!((c.cost(4) - c0(4) / c0(3) * 10.0).abs() < 1e-9);
        assert!((c.cost(5) - 20.0).abs() < 1e-9, "trusted entry is its own mean");
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn adapt_first_sample_discarded() {
        let mut c = ctl();
        let mut r = ReqAccept::new(&c);
        c.observe(&mut r, 4, 0, 999.0, false);
        assert_eq!(c.n_ms[4], 0);
        assert!(c.seen[4]);
        c.observe(&mut r, 4, 0, 20.0, false);
        assert_eq!(c.n_ms[4], 1);
        assert!((c.ms[4] - 20.0).abs() < 1e-9);
        // The first sample of another m is discarded independently.
        c.observe(&mut r, 6, 0, 20.0, false);
        assert_eq!(c.n_ms[6], 0);
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn adapt_request_start_round_keeps_no_cost_sample() {
        // t386: round 1 of a request (57-100 ms vs ~18 ms held, exp-t386-exp2) leaves the cost tables unchanged; its
        // accept rates still update; round 2 is kept. Control: the same 4x sample outside a request start raises ms.
        let mut c = ctl();
        trusted(&mut c, |_| 18.0);
        let mut r = req_p(&c, 0.9);
        c.begin_request(&r, 8);
        let (ms, n_ms, seen) = (c.ms, c.n_ms, c.seen);
        let p_before = r.p;
        c.observe(&mut r, 5, 4, 72.0, false);
        assert_eq!((c.ms, c.n_ms, c.seen), (ms, n_ms, seen), "request-start round kept no cost sample");
        assert_ne!(r.p, p_before, "accept rates still update at request start");
        c.observe(&mut r, 5, 4, 18.0, false);
        assert_eq!(c.n_ms[5], COST_TRUST + 1, "round 2 is kept");
        assert!((c.ms[5] - 18.0).abs() < 1e-9);
        // Lookup round as the request's first round: no c_lk sample either.
        c.begin_request(&r, 8);
        c.lookup_observe(4, 2, 72.0);
        assert!(!c.seen_lk[4] && c.n_lk[4] == 0, "request-start lookup round kept no sample");
        assert_eq!(c.lk_stats.used, 1);
        // A cut first round counts as the request-start round: the next uncut round is kept.
        c.begin_request(&r, 8);
        c.observe(&mut r, 2, 1, 72.0, true);
        c.observe(&mut r, 5, 4, 18.0, false);
        assert_eq!(c.n_ms[5], COST_TRUST + 2);
        // Control: mid-request the 4x sample is kept (clipped to 2x) and raises ms5.
        c.observe(&mut r, 5, 4, 72.0, false);
        assert!(c.ms[5] > 18.0 + 1.0, "ms5 = {}", c.ms[5]);
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn adapt_clip_3x_sample_to_2x() {
        let mut c = ctl();
        trusted(&mut c, |_| 10.0);
        let mut r = ReqAccept::new(&c);
        c.observe(&mut r, 5, 0, 30.0, false);
        // running mean with n=3 -> alpha 0.25: 10 + 0.25 * (20 - 10) = 12.5 (clipped to 2x = 20)
        assert!((c.ms[5] - 12.5).abs() < 1e-9, "ms5 = {}", c.ms[5]);
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn adapt_rt95_outlier_does_not_flip_pick() {
        let mut c = ctl();
        // clean table: m5 cost 14; m2,m3 20; m4 22; m6..8 40
        let clean = |m: usize| match m {
            2 | 3 => 20.0,
            4 => 22.0,
            5 => 14.0,
            _ => 40.0,
        };
        trusted(&mut c, clean);
        let r = req_p(&c, 0.95);
        assert_eq!(c.argmax(&r, 8), 5, "clean pick");
        // Unclipped contamination (10x first kept sample, then 3 clean) would flip the pick (positive control).
        let mut c_bad = c.clone();
        c_bad.ms[5] = (140.0 + 3.0 * 14.0) / 4.0;
        assert_ne!(c_bad.argmax(&r, 8), 5, "control: unclipped 10x sample must flip");
        // Real path: m5 unsampled, first sample discarded, first kept 10x, then 3 clean.
        let mut c2 = c.clone();
        c2.ms[5] = 0.0;
        c2.n_ms[5] = 0;
        c2.seen[5] = false;
        let mut scratch = ReqAccept::new(&c2);
        c2.observe(&mut scratch, 5, 0, 14.0, false); // discarded
        c2.observe(&mut scratch, 5, 0, 140.0, false); // 10x, clipped
        for _ in 0..3 {
            c2.observe(&mut scratch, 5, 0, 14.0, false);
        }
        assert!(c2.ms[5] < 25.0, "ms5 = {}", c2.ms[5]);
        assert_eq!(c2.argmax(&r, 8), 5);
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn adapt_rt97_request_start_reselects() {
        let mut c = ctl();
        trusted(&mut c, c0);
        c.cur = 5; // trained on a code-like table
        c.since = 40;
        c.rounds = 9;
        let mut prose = ReqAccept::new(&c);
        prose.p = [0.6, 0.27, 0.10, 0.05, 0.04, 0.02, 0.0];
        c.begin_request(&prose, 8);
        assert_ne!(c.cur, 5);
        assert_eq!(c.cur, 2);
        assert_eq!(c.since, c.tune.hold, "t312: no hold at request start");
        assert_eq!(c.rounds, 0);
        let code = req_p(&c, 0.95);
        c.begin_request(&code, 8);
        assert_eq!(c.cur, 8, "no hold at request start");
    }

    /// exp-3 cost table (d + v + post ms per round): m3 14.2, m4 15.7, m5 18.0, m6 20.5, m7 30.0; m2, m8 by c0.
    fn t312_costs(m: usize) -> f64 {
        match m {
            3 => 14.2,
            4 => 15.7,
            5 => 18.0,
            6 => 20.5,
            7 => 30.0,
            _ => c0(m),
        }
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn adapt_t312_explore_only_when_it_can_win() {
        let mut c = ctl();
        trusted(&mut c, t312_costs);
        // Prose-like request at cur = 3: m5 loses on E/c, so no explore round in 64 drafter rounds.
        let mut prose = ReqAccept::new(&c);
        prose.p = [0.6, 0.55, 0.6, 0.6, 0.6, 0.6, 0.6];
        assert!(c.ratio(&prose, 5) < c.ratio(&prose, 3), "premise: m5 loses on prose");
        c.cur = 3;
        c.since = 0;
        c.rounds = 0;
        for round in 1..=64 {
            assert_eq!(c.pick(&prose, 8), 3, "prose round {round}");
        }
        // Control, code-like request: m5 wins, so round 16 explores min(cur + 2, 8) while the hold keeps cur = 3.
        let mut code = ReqAccept::new(&c);
        code.p = [0.9, 0.84, 0.85, 0.9, 0.05, 0.05, 0.05];
        assert!(c.ratio(&code, 5) > c.ratio(&code, 3), "premise: m5 wins on code");
        c.cur = 3;
        c.since = 0;
        c.rounds = 0;
        let got: Vec<usize> = (0..16).map(|_| c.pick(&code, 8)).collect();
        assert_eq!(got[..15], [3; 15]);
        assert_eq!(got[15], 5, "explore at the 16th drafter round");
        // cur = max_w has nothing above it to explore.
        c.cur = 8;
        c.since = 0;
        c.rounds = 15;
        assert_eq!(c.pick(&code, 8), 8);
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn adapt_t312_request_start_leaves_prior_width_at_round_one() {
        let mut c = ctl();
        trusted(&mut c, t312_costs);
        // g trained by code requests -> the next request starts at the code width.
        c.g = [0.9, 0.84, 0.85, 0.9, 0.05, 0.05, 0.05];
        let mut req = ReqAccept::new(&c);
        c.begin_request(&req, 8);
        let start = c.cur;
        assert!(start >= 4, "start width from the code prior: {start}");
        // The request is prose: its own rates fall after a few rounds and its first pick after that leaves `start`
        // (control for the old `since = 0`: the hold would keep `start` for 32 rounds).
        req.p = [0.6, 0.45, 0.3, 0.2, 0.05, 0.05, 0.05];
        let w = c.pick(&req, 8);
        assert!(w < start, "left {start} at once, got {w}");
        assert_eq!(c.since, 0, "a switch restarts the hold");
        let mut held = c.clone();
        held.cur = start;
        held.since = 1;
        held.rounds = 1;
        assert_eq!(held.pick(&req, 8), start, "control: inside a hold the width stays");
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn adapt_prior_updates() {
        let mut c = ctl();
        let mut r = ReqAccept::new(&c);
        assert!(r.p.iter().all(|&p| (p - 0.6).abs() < 1e-6));
        // m=3, both drafts accepted: j=1,2 observed as 1 with alpha 1/4.
        c.observe(&mut r, 3, 2, 10.0, false);
        assert!((r.p[0] - 0.7).abs() < 1e-6 && (r.p[1] - 0.7).abs() < 1e-6);
        assert_eq!((r.n[0], r.n[1], r.n[2]), (1, 1, 0));
        assert!((c.g[0] - 0.608).abs() < 1e-6);
        // m=4, accept_len 0: only j=1 observed (rejected).
        let mut r2 = ReqAccept::new(&ctl());
        let mut c2 = ctl();
        c2.observe(&mut r2, 4, 0, 10.0, false);
        assert!((r2.p[0] - 0.45).abs() < 1e-6);
        assert!((r2.p[1] - 0.6).abs() < 1e-6 && r2.n[1] == 0);
        // alpha floor 0.05
        let mut r3 = ReqAccept::new(&ctl());
        r3.n[0] = 100;
        c2.observe(&mut r3, 2, 1, 10.0, false);
        assert!((r3.p[0] - 0.62).abs() < 1e-6);
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn adapt_parse_adaptive_rows() {
        assert!(parse_adaptive(None).unwrap());
        assert!(parse_adaptive(Some("1")).unwrap());
        assert!(!parse_adaptive(Some("0")).unwrap());
        for bad in ["2", "yes", "", "true"] {
            assert!(parse_adaptive(Some(bad)).is_err(), "{bad:?}");
        }
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn adapt_parse_tune_rows() {
        assert_eq!(parse_adapt_tune(None).unwrap(), Tune::default());
        let t = parse_adapt_tune(Some("margin=0.2,hold=8,explore=4")).unwrap();
        assert_eq!(t, Tune { margin: 0.2, hold: 8, explore: 4, lookup: LookupMode::Auto, conf: Some(0.3), ..Tune::default() });
        assert_eq!(parse_adapt_tune(Some("margin=0.2,conf=off")).unwrap().conf, None);
        assert_eq!(parse_adapt_tune(Some("hold=5")).unwrap().hold, 5);
        for bad in ["margin=-1", "foo=1", "hold=0", "explore=0", "margin=abc", "hold", "margin=0"] {
            assert!(parse_adapt_tune(Some(bad)).is_err(), "{bad:?}");
        }
    }

    // ---- WP-S1p11 lookup rows (U18) ----

    /// `[1,2,3,4]` occurs at q=4 (next 9) and q=10 (next 7); the suffix at the end is `[1,2,3,4]` again.
    fn lk_toks() -> Vec<u32> {
        vec![1, 2, 3, 4, 9, 9, 1, 2, 3, 4, 7, 8, 5, 5, 1, 2, 3, 4]
    }

    fn lk_ready(toks: &[u32]) -> Lookup {
        let mut l = Lookup::new(4);
        l.index(toks);
        l
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn lookup_latest_occurrence_wins() {
        let toks = lk_toks();
        let mut l = lk_ready(&toks);
        // The latest earlier match is q=10 (next 7), not q=4 (next 9); the proposal reads to the end of `toks`.
        assert_eq!(l.propose(&toks, 7), vec![7, 8, 5, 5, 1, 2, 3]);
        // Control: only the first occurrence indexed -> a different (older) proposal.
        let mut old = lk_ready(&toks[..10]);
        assert_eq!(old.propose(&toks[..10], 3), vec![9, 9, 1]);
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn lookup_proposal_capped_at_k() {
        let toks = lk_toks();
        let mut l = lk_ready(&toks);
        assert_eq!(l.propose(&toks, 3), vec![7, 8, 5]);
        assert_eq!(l.propose(&toks, 2), vec![7, 8]);
        assert!(l.propose(&toks, 1).is_empty(), "k = 1 gives < 2 tokens");
        assert!(l.propose(&toks, 0).is_empty());
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn lookup_fewer_than_two_tokens_is_none() {
        // Too short for the n-gram.
        let short = [1u32, 2, 3];
        assert!(lk_ready(&short).propose(&short, 7).is_empty());
        // A run of one token: the only earlier match ends one token before the end -> a 1-token proposal -> none.
        let run = [7u32; 5];
        assert!(lk_ready(&run).propose(&run, 7).is_empty());
        // Control: an earlier match followed by several tokens proposes them.
        let ctl_toks = [7u32, 7, 7, 7, 5, 7, 7, 7, 7];
        assert_eq!(lk_ready(&ctl_toks).propose(&ctl_toks, 7), vec![5, 7, 7, 7, 7]);
        // No match at all.
        let none = [1u32, 2, 3, 4, 5, 6, 7, 8];
        assert!(lk_ready(&none).propose(&none, 7).is_empty());
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn lookup_collision_is_rejected() {
        let toks = lk_toks();
        let suffix = toks[toks.len() - 4..].to_vec();
        let mut l = lk_ready(&toks);
        assert!(!l.propose(&toks, 4).is_empty(), "control: the right entry proposes");
        // Same hash slot, but the tokens before q=6 are [3,4,9,9], not the suffix.
        l.map.insert(lk_hash(&suffix), 6);
        assert!(l.propose(&toks, 4).is_empty(), "a hash collision must not propose");
        // An entry pointing at the suffix's own end (q >= len) is rejected too.
        l.map.insert(lk_hash(&suffix), toks.len() as u32);
        assert!(l.propose(&toks, 4).is_empty());
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn lookup_incremental_index_equals_rebuild() {
        let mut toks: Vec<u32> = Vec::new();
        let mut x = 12345u32;
        let mut inc = Lookup::new(4);
        for step in 0..40usize {
            for _ in 0..(1 + step % 5) {
                x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                toks.push((x >> 24) % 6); // small alphabet: many repeated n-grams
            }
            inc.index(&toks);
            let full = lk_ready(&toks);
            assert_eq!(inc.map, full.map, "step {step}");
            assert_eq!(inc.indexed, full.indexed);
        }
        assert!(inc.index_len() > 0);
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn lookup_score_decided_full_match() {
        let mut toks = lk_toks();
        let mut l = lk_ready(&toks);
        let prop = l.propose(&toks, 3); // [7, 8, 5]
        assert_eq!(l.pending_len(), 1);
        toks.extend_from_slice(&prop); // all three commit
        l.score(&toks);
        assert_eq!(l.pending_len(), 0);
        // sample = 1 + 3 = 4; yield 1.0 + 0.3 * (4 - 1.0)
        assert!((l.yield_ - 1.9).abs() < 1e-9, "yield {}", l.yield_);
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn lookup_score_mismatch_counts_prefix() {
        let mut toks = lk_toks();
        let mut l = lk_ready(&toks);
        l.propose(&toks, 3); // [7, 8, 5]
        toks.extend_from_slice(&[7, 99]); // one matched, then a miss
        l.score(&toks);
        assert_eq!(l.pending_len(), 0);
        // sample = 1 + 1 = 2
        assert!((l.yield_ - 1.3).abs() < 1e-9, "yield {}", l.yield_);
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn lookup_score_undecided_stays_pending() {
        let mut toks = lk_toks();
        let mut l = lk_ready(&toks);
        l.propose(&toks, 3); // [7, 8, 5]
        l.score(&toks); // nothing committed yet
        assert_eq!(l.pending_len(), 1);
        assert!((l.yield_ - 1.0).abs() < 1e-12);
        toks.push(7); // matches so far, not decided
        l.score(&toks);
        assert_eq!(l.pending_len(), 1);
        assert!((l.yield_ - 1.0).abs() < 1e-12, "an undecided proposal must not move the yield");
        toks.push(8);
        toks.push(5);
        l.score(&toks);
        assert_eq!(l.pending_len(), 0);
        assert!(l.yield_ > 1.0);
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn lookup_pending_capped_at_64() {
        let toks = lk_toks();
        let mut l = lk_ready(&toks);
        for _ in 0..100 {
            assert!(!l.propose(&toks, 3).is_empty());
        }
        assert_eq!(l.pending_len(), LOOKUP_MAX_PENDING);
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn lookup_choice_rule_vs_fixed_ctl() {
        let mut c = ctl();
        trusted(&mut c, c0); // drafter cost c0(m); lookup cost prior c0(m) - 2
        let r = req_p(&c, 0.5);
        let toks = lk_toks();
        let mut l = lk_ready(&toks);
        let prop = l.propose(&toks, 2);
        assert_eq!(prop.len(), 2);
        // m* = 3: E = 1.75, c = 14.1 -> 0.1241 per ms. A yield of 3.0 at 12.1 ms -> 0.2479: lookup wins.
        l.yield_ = 3.0;
        assert!(l.wins(&c, &r, prop.len(), 8, 3));
        // yield 1.0 -> 0.0826 per ms: the drafter wins.
        l.yield_ = 1.0;
        assert!(!l.wins(&c, &r, prop.len(), 8, 3));
        // A chain longer than max_w - 1 never qualifies (m_lk = 3 > max_w 2).
        l.yield_ = 3.0;
        assert!(!l.wins(&c, &r, prop.len(), 2, 2));
        // No proposal never qualifies.
        assert!(!l.wins(&c, &r, 0, 8, 3));
        // The test hooks: force always takes it, off never.
        l.yield_ = 1.0;
        c.tune.lookup = LookupMode::Force;
        assert!(l.wins(&c, &r, prop.len(), 8, 3));
        c.tune.lookup = LookupMode::Off;
        l.yield_ = 9.0;
        assert!(!l.wins(&c, &r, prop.len(), 8, 3));
        // n = 0 (LAIATH_DFLASH2_LOOKUP=0) never proposes.
        let mut off = Lookup::new(0);
        off.index(&toks);
        assert!(off.propose(&toks, 7).is_empty());
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn lookup_rt104_explore_counts_drafter_rounds_only() {
        let mut c = ctl();
        trusted(&mut c, |_| 1.0);
        let r = req_p(&c, 0.9);
        c.begin_request(&r, 8);
        // A switch to 3 just happened (hold counter at 0); t312 starts a request with the hold already over.
        c.cur = 3;
        c.since = 0;
        let p_before = r.p;
        let mut widths = Vec::new();
        for round in 1..=32 {
            // Two lookup rounds between every drafter round.
            c.lookup_observe(4, 1, 10.0);
            c.lookup_observe(4, 2, 10.0);
            widths.push((round, c.pick(&r, 8)));
        }
        for (round, w) in widths {
            // Hold keeps cur = 3 until round 32; explore is every 16th drafter round.
            let want = match round {
                16 => 5,
                32 => 8,
                _ => 3,
            };
            assert_eq!(w, want, "drafter round {round}");
        }
        assert_eq!(c.rounds, 32, "lookup rounds must not count as drafter rounds");
        assert_eq!(c.lk_stats.used, 64);
        assert_eq!(c.lk_stats.accepted, 96);
        assert_eq!(r.p, p_before, "lookup rounds never update p[j]");
        assert_eq!(c.n_ms[4], COST_TRUST, "lookup rounds never feed the drafter cost table");
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn lookup_rt104_new_request_starts_fresh() {
        let mut c = ctl();
        let mut r1 = ReqAccept::new(&c);
        c.observe(&mut r1, 4, 3, 10.0, false);
        c.lookup_observe(4, 3, 10.0);
        assert_eq!(c.lk_stats.used, 1);
        let mut l1 = lk_ready(&lk_toks());
        l1.propose(&lk_toks(), 3);
        l1.yield_ = 2.5;
        // Next request: empty Lookup, fresh ReqAccept seeded from g (not from the old request's p), counters reset.
        let l2 = Lookup::new(4);
        assert_eq!((l2.index_len(), l2.pending_len(), l2.yield_), (0, 0, 1.0));
        let r2 = ReqAccept::new(&c);
        assert_eq!(r2.n, [0; NP]);
        assert_eq!(r2.p, c.g);
        assert_ne!(r2.p, r1.p);
        c.begin_request(&r2, 8);
        assert_eq!(c.lk_stats, LookupStats::default());
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn lookup_cost_table_rules() {
        let mut c = ctl();
        trusted(&mut c, c0);
        // Prior: drafter cost minus the saved draft pass.
        assert!((c.cost_lk(3) - (c0(3) - 2.0)).abs() < 1e-9);
        // First sample per m discarded, then kept; the table is separate from `c(m)`.
        c.lookup_observe(3, 0, 999.0);
        assert_eq!(c.n_lk[3], 0);
        c.lookup_observe(3, 0, 8.0);
        assert_eq!(c.n_lk[3], 1);
        assert!((c.ms_lk[3] - 8.0).abs() < 1e-9);
        assert!((c.ms[3] - c0(3)).abs() < 1e-9, "drafter table untouched");
        // Clip at 2x the current estimate (the prior 12.1 ms while the entry has < 3 kept samples, as for `c(m)`).
        c.lookup_observe(3, 0, 80.0);
        let clip = 2.0 * (c0(3) - 2.0);
        assert!((c.ms_lk[3] - (8.0 + 0.5 * (clip - 8.0))).abs() < 1e-9, "ms_lk3 = {}", c.ms_lk[3]);
        // Neighbour scaling once an m is trusted.
        c.ms_lk[5] = 20.0;
        c.n_lk[5] = COST_TRUST;
        assert!((c.cost_lk(6) - c0(6) / c0(5) * 20.0).abs() < 1e-9);
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn lookup_parse_lookup_rows() {
        assert_eq!(parse_lookup(None).unwrap(), 4);
        assert_eq!(parse_lookup(Some("0")).unwrap(), 0);
        for (s, n) in [("2", 2usize), ("3", 3), ("4", 4), ("8", 8)] {
            assert_eq!(parse_lookup(Some(s)).unwrap(), n);
        }
        for bad in ["1", "9", "x", "", "-1", "4 ", "00x"] {
            assert!(parse_lookup(Some(bad)).is_err(), "{bad:?}");
        }
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn lookup_tune_force_key_rows() {
        assert_eq!(parse_adapt_tune(Some("lookup=force")).unwrap().lookup, LookupMode::Force);
        assert_eq!(parse_adapt_tune(Some("lookup=off")).unwrap().lookup, LookupMode::Off);
        let t = parse_adapt_tune(Some("hold=5,lookup=force,margin=0.3")).unwrap();
        assert_eq!((t.hold, t.lookup), (5, LookupMode::Force));
        assert_eq!(parse_adapt_tune(None).unwrap().lookup, LookupMode::Auto);
        for bad in ["lookup=on", "lookup=", "lookup"] {
            assert!(parse_adapt_tune(Some(bad)).is_err(), "{bad:?}");
        }
    }

    // ---- WP-S1p12 rows (U21) ----

    /// Top-16 rows: `n` rows, row j has ids `100*j + s` and logits `logit(j, s)`.
    fn cf_rows(n: usize, logit: impl Fn(usize, usize) -> f32) -> (Vec<f32>, Vec<u32>) {
        let mut u = Vec::new();
        let mut c = Vec::new();
        for j in 0..n {
            for s in 0..16 {
                u.push(logit(j, s));
                c.push((100 * j + s) as u32);
            }
        }
        (u, c)
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn conf_chain_conf_rows() {
        // Flat rows (all logits equal): p = 1/16 at any slot, so c_j = (1/16)^(j+1); chosen at slot 0 and slot 15.
        let (u, c) = cf_rows(2, |_, _| 3.0);
        let cc = chain_conf(&u, &c, &[0, 115], 16);
        assert!((cc[0] - 1.0 / 16.0).abs() < 1e-6 && (cc[1] - 1.0 / 256.0).abs() < 1e-7, "{cc:?}");
        // Chosen id absent from its row -> p = 0, c = 0 from there on; ties: equal logits give equal p.
        let cc = chain_conf(&u, &c, &[3, 999], 16);
        assert!((cc[0] - 1.0 / 16.0).abs() < 1e-6 && cc[1] == 0.0, "{cc:?}");
        // One dominant slot: p close to 1 at slot 0, near 0 at slot 15.
        let (u, c) = cf_rows(1, |_, s| if s == 0 { 20.0 } else { 0.0 });
        assert!(chain_conf(&u, &c, &[0], 16)[0] > 0.999);
        assert!(chain_conf(&u, &c, &[15], 16)[0] < 1e-6);
        // Logits around 1e4 (raw logits, row max subtracted): no NaN, p in [0, 1], saturated row p = 1.0 exactly.
        let (u, c) = cf_rows(3, |j, s| 1.0e4 + if s == 0 { 1.0e3 * (j + 1) as f32 } else { s as f32 });
        let cc = chain_conf(&u, &c, &[0, 100, 200], 16);
        assert!(cc.iter().all(|x| x.is_finite() && (0.0..=1.0).contains(x)), "{cc:?}");
        assert_eq!(cc, vec![1.0, 1.0, 1.0], "saturated rows");
        // RT-119: an all -inf row gives p = 0 (no NaN); so does a NaN-only row and a non-finite chosen value.
        let (u, c) = cf_rows(2, |j, s| if j == 0 { f32::NEG_INFINITY } else { s as f32 });
        let cc = chain_conf(&u, &c, &[0, 100], 16);
        assert_eq!(cc, vec![0.0, 0.0]);
        assert!(conf_cut_len(&cc, Some(0.5)) >= 1);
        let (u, c) = cf_rows(1, |_, s| if s == 0 { f32::NAN } else { 1.0 });
        assert_eq!(chain_conf(&u, &c, &[0], 16), vec![0.0]);
        assert!(chain_conf(&u, &c, &[1], 16)[0] > 0.0, "a finite chosen slot beside a NaN slot still has p");
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn conf_cut_len_strict_table() {
        let c = [0.9f32, 0.5, 0.2, 0.05];
        assert_eq!(conf_cut_len(&c, None), 4);
        assert_eq!(conf_cut_len(&c, Some(1e-9)), 4, "tau tiny keeps all");
        assert_eq!(conf_cut_len(&c, Some(0.3)), 2);
        assert_eq!(conf_cut_len(&c, Some(0.95)), 1, "never 0");
        // Strict: a row with c_{n-1} == tau is cut.
        assert_eq!(conf_cut_len(&c, Some(0.5)), 1);
        assert_eq!(conf_cut_len(&c, Some(0.2)), 2);
        // tau = 1.0 gives 1 for every input, saturated rows included.
        assert_eq!(conf_cut_len(&[1.0, 1.0, 1.0], Some(1.0)), 1);
        assert_eq!(conf_cut_len(&c, Some(1.0)), 1);
        // Monotone in tau and never 0 (positive control: a non-strict rule would give 2 at tau = 0.5).
        let mut last = usize::MAX;
        for t in [0.01f32, 0.1, 0.3, 0.5, 0.7, 0.95, 1.0] {
            let n = conf_cut_len(&c, Some(t));
            assert!(n >= 1 && n <= last, "tau {t}: {n} after {last}");
            last = n;
        }
        assert_eq!(conf_cut_len(&[], Some(0.5)), 0);
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn conf_parse_tune_rows() {
        assert_eq!(Tune::default().conf, Some(0.3));
        assert_eq!(parse_adapt_tune(None).unwrap().conf, Some(0.3));
        assert_eq!(parse_adapt_tune(Some("conf=off")).unwrap().conf, None);
        let t = parse_adapt_tune(Some("hold=5,conf=off")).unwrap();
        assert_eq!((t.hold, t.conf), (5, None));
        assert_eq!(parse_adapt_tune(Some("conf=off,conf=0.5")).unwrap().conf, Some(0.5));
        assert_eq!(parse_adapt_tune(Some("conf=0.3")).unwrap().conf, Some(0.3));
        assert_eq!(parse_adapt_tune(Some("conf=1")).unwrap().conf, Some(1.0));
        let t = parse_adapt_tune(Some("hold=5,conf=0.5,lookup=off")).unwrap();
        assert_eq!((t.hold, t.conf, t.lookup), (5, Some(0.5), LookupMode::Off));
        for bad in ["conf=0", "conf=1.5", "conf=-1", "conf=x", "conf=", "conf=nan", "conf=inf", "conf=OFF", "conf=none", "conf=Off"] {
            assert!(parse_adapt_tune(Some(bad)).is_err(), "{bad:?}");
        }
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn conf_default_on_rows() {
        // WP-S1p14 (t365): the cut is on by default at 0.3; `conf=off` gives `None`, which keeps every position.
        assert_eq!(Tune::default().conf, Some(0.3));
        assert_eq!(parse_adapt_tune(None).unwrap(), Tune::default(), "parse_adapt_tune(None) is the default");
        assert_eq!(parse_adapt_tune(Some("")).unwrap(), Tune::default(), "an empty tune is the default");
        assert_eq!(
            parse_adapt_tune(Some("conf=off")).unwrap(),
            Tune { conf: None, ..Tune::default() },
            "conf=off turns the cut off"
        );
        assert_eq!(conf_cut_len(&[0.9, 0.5, 0.2, 0.05], Tune::default().conf), 2, "default cuts at 0.3");
        let inputs: [&[f32]; 6] =
            [&[], &[0.0], &[1.0, 1.0, 1.0], &[0.9, 0.5, 0.2, 0.05], &[f32::NAN, 0.3], &[1e-9; 7]];
        for c in inputs {
            assert_eq!(conf_cut_len(c, None), c.len(), "None keeps all of {c:?}");
        }
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn conf_cal_bins_and_line() {
        let mut cal = ConfCal::default();
        // c = 1.0 -> bin 9; 0.95 -> 9; 0.05 -> 0; NaN and 0 -> bin 0 (RT-119); 0.5 -> 5.
        cal.record(&[1.0, 0.95, 0.5, 0.05, f32::NAN, 0.0], 6, 3);
        assert_eq!(cal.prop, [3, 0, 0, 0, 0, 1, 0, 0, 0, 2]);
        // accepted = 3: positions 0, 1, 2 (bins 9, 9, 5) are accepted.
        assert_eq!(cal.acc, [0, 0, 0, 0, 0, 1, 0, 0, 0, 2]);
        // Cut positions are not counted: only the first `verified` positions.
        let mut cut = ConfCal::default();
        cut.record(&[0.95, 0.6, 0.3], 1, 1);
        assert_eq!((cut.prop.iter().sum::<u64>(), cut.acc.iter().sum::<u64>()), (1, 1));
        // A lookup round (RT-114) has no confidence vector and adds nothing.
        let before = cut.clone();
        cut.record(&[], 4, 3);
        assert_eq!(cut, before);
        assert_eq!(
            before.line(),
            "DF2-CONF-CAL bins=10 prop=0,0,0,0,0,0,0,0,0,1 acc=0,0,0,0,0,0,0,0,0,1"
        );
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn conf_observe_cut_leaves_cost_table() {
        // A cut round updates p[j] of the verified positions and not the cost table (RT-115); control: uncut does.
        let mut c = ctl();
        trusted(&mut c, |_| 10.0);
        let mut r = ReqAccept::new(&c);
        let (ms, n_ms, seen) = (c.ms, c.n_ms, c.seen);
        c.observe(&mut r, 2, 1, 500.0, true);
        assert_eq!((c.ms, c.n_ms, c.seen), (ms, n_ms, seen), "cut round left the cost table alone");
        assert!(r.p[0] > 0.6 && r.n[0] == 1 && r.n[1] == 0, "p[0] observed, p[1] not: {:?} {:?}", r.p, r.n);
        c.observe(&mut r, 2, 1, 500.0, false);
        assert_ne!(c.ms[2], ms[2], "control: an uncut round feeds c(2)");
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn expert_union_stats_rows() {
        let mut s = ExpertUnionStats::default();
        assert!(s.is_empty() && s.lines().is_empty());
        // Two verify calls at m = 3 over layers 0 (iq4xs, 23) and 8 (q4k, 12); one call at m = 4 on layer 8 (q5k, 13).
        s.add(0, 23, 10, 3);
        s.add(8, 12, 20, 3);
        s.add(0, 23, 12, 3);
        s.add(8, 12, 22, 3);
        s.add(8, 13, 7, 4);
        let l = s.lines();
        assert_eq!(l.len(), 2);
        assert_eq!(
            l[0],
            "Q4M-EXPERT-UNION m=3 verifies=2 layers=2 mean=16.000 min=10 max=22 q4k=21.000 q5k=0.000 iq4xs=11.000"
        );
        assert_eq!(
            l[1],
            "Q4M-EXPERT-UNION m=4 verifies=1 layers=1 mean=7.000 min=7 max=7 q4k=0.000 q5k=7.000 iq4xs=0.000"
        );
    }

    // ---- iGPU width-controller calibration (WP-ADAPT, plan.md 19.14.9; V19 / DA-44) ----

    fn igpu() -> Tune {
        Tune::for_platform(true)
    }

    /// EXP-W2 (P01b, BF16 drafter) round ms at width m (m2..m8): m3/m4/m5/m8 measured, m2 = 2 x m3 - m4,
    /// m6/m7 linear between m5 and m8.
    fn meas(m: usize) -> f64 {
        [0.0, 0.0, 53.32, 57.79, 62.26, 66.60, 74.35, 82.09, 89.84][m]
    }

    /// Adaptive-route round ms at width m: `meas` x the Q4 EXP-W adaptive/fixed ratio per width.
    fn meas_a(m: usize) -> f64 {
        [0.0, 0.0, 54.01, 59.02, 64.02, 68.49, 76.45, 84.41, 92.39][m]
    }

    const W8: [usize; 59] = [
        6, 1, 1, 2, 2, 4, 1, 7, 6, 8, 1, 1, 1, 1, 6, 2, 4, 8, 3, 8, 3, 7, 1, 3, 4, 2, 4, 4, 7, 8, 4, 8, 4, 1, 1, 4, 2, 3, 8,
        2, 5, 2, 8, 7, 3, 8, 8, 3, 3, 3, 5, 2, 3, 8, 8, 6, 8, 8, 8,
    ];

    /// One request of `ntok` tokens at the adaptive-route cost; returns the histogram of picked widths.
    fn req(c: &mut WidthCtl, ntok: usize, cut: bool) -> [u32; 9] {
        let mut r = ReqAccept::new(c);
        c.begin_request(&r, 8);
        let mut h = [0u32; 9];
        let (mut i, mut t) = (0usize, 0usize);
        while t < ntok {
            let m = c.pick(&r, 8);
            let acc = (W8[i % 59] - 1).min(m - 1);
            c.observe(&mut r, m, acc, meas_a(m), cut);
            h[m] += 1;
            t += acc + 1;
            i += 1;
        }
        h
    }

    fn modal(h: &[u32; 9]) -> usize {
        (0..9).max_by_key(|&m| (h[m], std::cmp::Reverse(m))).unwrap()
    }

    fn bounded(h: &[u32; 9]) -> bool {
        let n: u32 = h.iter().sum();
        let r45 = h[4] + h[5];
        let r6 = h[6] + h[7] + h[8];
        r45 * 10 >= 9 * n && r6 * 16 <= n && (modal(h) == 4 || modal(h) == 5)
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn adapt_platform_default_rows() {
        assert_eq!(Tune::for_platform(false), Tune::default());
        for m in 2..=8usize {
            assert_eq!(Tune::default().c0(m).to_bits(), (14.1 + 1.86 * (m as f64 - 3.0)).to_bits(), "m={m}");
        }
        let (i, d) = (Tune::for_platform(true), Tune::default());
        assert_eq!(Tune { c0_base: d.c0_base, c0_slope: d.c0_slope, free_max: d.free_max, ..i }, d);
        assert_eq!(i.c0(3), 56.0);
        assert_eq!(i.c0(4), 56.0 + 6.55);
        assert_eq!(i.c0(8), 56.0 + 6.55 * 5.0);
        assert_eq!(i.free_max, 5);
        assert_eq!(d.free_max, 0);
        assert_eq!(WidthCtl::new(3, Tune::default()).cost_lk(3).to_bits(), (14.1f64 - 2.0).to_bits());
        assert_eq!(WidthCtl::new(3, igpu()).cost_lk(3), 56.0 - 2.0);
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn adapt_parse_tune_c0_free_rows() {
        let t = parse_adapt_tune(Some("c0=56.0:6.55,free=5")).unwrap();
        assert_eq!((t.c0_base, t.c0_slope, t.free_max), (56.0, 6.55, 5));
        assert_eq!(parse_adapt_tune(Some("free=0")).unwrap().free_max, 0);
        assert_eq!(parse_adapt_tune_on(None, igpu()).unwrap(), igpu());
        let t = parse_adapt_tune_on(Some("margin=0.2"), igpu()).unwrap();
        assert_eq!((t.c0_base, t.c0_slope, t.free_max, t.margin), (56.0, 6.55, 5, 0.2));
        for raw in [None, Some(""), Some("margin=0.2,hold=8"), Some("conf=off")] {
            assert_eq!(parse_adapt_tune(raw).unwrap(), parse_adapt_tune_on(raw, Tune::default()).unwrap(), "{raw:?}");
        }
        for bad in ["c0=0:1", "c0=1", "c0=a:b", "c0=1:-1", "c0=inf:1", "free=9", "free=x"] {
            assert!(parse_adapt_tune(Some(bad)).is_err(), "{bad:?}");
        }
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn adapt_free_untrusted_switch() {
        let p = [0.88f32, 0.83, 0.6, 0.6, 0.6, 0.6, 0.6];
        let mk = |tune: Tune| {
            let mut c = WidthCtl::new(3, tune);
            c.ms[3] = 57.79;
            c.n_ms[3] = COST_TRUST;
            c.seen[3] = true;
            c.cur = 3;
            c.since = 100;
            c
        };
        let rq = |c: &WidthCtl| {
            let mut r = ReqAccept::new(c);
            r.p = p;
            r
        };
        // Candidate untrusted: the small gain passes without the margin.
        let mut c = mk(igpu());
        let r = rq(&c);
        assert_eq!(c.argmax(&r, 8), 4);
        let g = c.ratio(&r, 4) / c.ratio(&r, 3);
        assert!(g > 1.0 && g < 1.10, "gain {g}");
        assert_eq!(c.pick(&r, 8), 4);
        // Control: free_max 0 keeps the margin.
        let mut c = mk(Tune { free_max: 0, ..igpu() });
        let r = rq(&c);
        for _ in 0..15 {
            assert_eq!(c.pick(&r, 8), 3);
        }
        // Both trusted: margin applies.
        let mut c = mk(igpu());
        let r = rq(&c);
        c.ms[4] = c.cost(4);
        c.n_ms[4] = COST_TRUST;
        assert_eq!(c.pick(&r, 8), 3);
        // Current untrusted, candidate trusted: still free.
        let mut c = WidthCtl::new(3, igpu());
        c.ms[4] = 64.02;
        c.n_ms[4] = COST_TRUST;
        c.seen[4] = true;
        c.cur = 3;
        c.since = 100;
        let r = rq(&c);
        assert_eq!(c.pick(&r, 8), 4);
        // Downward keeps the margin.
        let mut c = WidthCtl::new(3, igpu());
        c.ms[4] = 62.26;
        c.n_ms[4] = COST_TRUST;
        c.seen[4] = true;
        c.cur = 4;
        c.since = 100;
        let mut r = ReqAccept::new(&c);
        r.p = [0.88, 0.83, 0.4, 0.6, 0.6, 0.6, 0.6];
        assert_eq!(c.argmax(&r, 8), 3);
        let g = c.ratio(&r, 3) / c.ratio(&r, 4);
        assert!(g > 1.0 && g < 1.10, "gain {g}");
        assert_eq!(c.pick(&r, 8), 4);
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn adapt_igpu_p02_replay() {
        let run = |tune: Tune| {
            let mut c = WidthCtl::new(3, tune);
            let mut r = ReqAccept::new(&c);
            c.begin_request(&r, 8);
            let mut picks = Vec::new();
            for i in 0..81 {
                let m = c.pick(&r, 8);
                let acc = (W8[i % 59] - 1).min(m - 1);
                c.observe(&mut r, m, acc, meas(m), false);
                picks.push(m);
            }
            picks
        };
        let hist = |p: &[usize]| {
            let mut h = [0u32; 9];
            for &m in p {
                h[m] += 1;
            }
            h
        };
        let h = hist(&run(igpu()));
        assert!(h[4..].iter().sum::<u32>() >= 60, "{h:?}");
        assert!(modal(&h) == 4 || modal(&h) == 5, "{h:?}");
        assert!(h[6..].iter().sum::<u32>() <= 5, "{h:?}");
        let p = run(Tune::default());
        assert!(p[..15].iter().all(|&m| m == 3), "{p:?}");
        assert!(hist(&p)[4..].iter().sum::<u32>() <= 5, "{p:?}");
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn adapt_free_bounded_to_measured_widths() {
        let mk = |tune: Tune| {
            let mut c = WidthCtl::new(3, tune);
            for m in [2usize, 4, 5] {
                c.ms[m] = 100.0;
                c.n_ms[m] = COST_TRUST;
                c.seen[m] = true;
            }
            let r = req_p(&c, 1.0);
            let ms3 = 3.0 * 1.05 / (6.0 / c.cost(6));
            c.ms[3] = ms3;
            c.n_ms[3] = COST_TRUST;
            c.seen[3] = true;
            c.cur = 3;
            c.since = 100;
            (c, r)
        };
        let (mut c, r) = mk(igpu());
        assert_eq!(c.argmax(&r, 6), 6);
        assert_eq!(c.pick(&r, 6), 3, "width 6 is beyond free_max 5: margin kept");
        let (mut c, r) = mk(Tune { free_max: 6, ..igpu() });
        assert_eq!(c.pick(&r, 6), 6);
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn adapt_igpu_p02_boot_replay() {
        let mut c = WidthCtl::new(3, igpu());
        req(&mut c, 32, false);
        let h1 = req(&mut c, 256, false);
        let h2 = req(&mut c, 256, false);
        assert!(bounded(&h1), "{h1:?}");
        assert!(bounded(&h2), "{h2:?}");
        // Leg 2: every warm-up round cut, nothing trusted.
        let mut c = WidthCtl::new(3, igpu());
        req(&mut c, 32, true);
        let h1 = req(&mut c, 256, false);
        let h2 = req(&mut c, 256, false);
        assert!(bounded(&h1), "{h1:?}");
        assert!(bounded(&h2), "{h2:?}");
        // B70 control: the default tune stays at width 3.
        let mut c = WidthCtl::new(3, Tune::default());
        req(&mut c, 32, false);
        let h1 = req(&mut c, 256, false);
        assert!(h1[4..].iter().sum::<u32>() <= 5, "{h1:?}");
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn adapt_platform_select_rows() {
        assert_eq!(platform_tune(&Tune::default(), true), Some(Tune::for_platform(true)));
        assert_eq!(platform_tune(&Tune::default(), false), None);
        assert_eq!(platform_tune(&Tune { margin: 0.2, ..Tune::default() }, true), None);
        assert_eq!(platform_tune(&Tune::for_platform(true), true), None);
    }
}

/// S2 batched-decode tests (WP-S2q6, plan 9.6).
#[cfg(test)]
mod df2b_tests {
    use super::*;

    /// R7 (Q-S2-3 a): two sessions with different accept histories pick different widths from one controller; the
    /// engine-wide `cur` is untouched by `pick_slot`; the batched `effective_verify_width` returns each session's
    /// width (and `block_size` only when no slot width is given). Positive control: a session fed the other's history
    /// picks the other's width.
    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn df2_width_per_slot() {
        use crate::model::config::ModelArch;
        let mut c = WidthCtl::new(3, Tune::default());
        for m in 2..=ADAPT_MAX_W {
            c.ms[m] = Tune::default().c0(m);
            c.n_ms[m] = COST_TRUST;
            c.seen[m] = true;
        }
        let engine_cur = c.cur;
        let mut hi = c.begin_slot(8);
        let mut lo = c.begin_slot(8);
        let (mut w_hi, mut w_lo) = (0usize, 0usize);
        for _ in 0..40 {
            w_hi = c.pick_slot(&mut hi, 8);
            c.observe_slot(&mut hi, w_hi, w_hi - 1);
            w_lo = c.pick_slot(&mut lo, 8);
            c.observe_slot(&mut lo, w_lo, 0);
        }
        assert_eq!(c.cur, engine_cur, "pick_slot must leave the engine-wide cur alone");
        assert!(w_hi > w_lo, "full-accept session width {w_hi} must exceed all-reject session width {w_lo}");
        assert_eq!(w_lo, 2);
        // Control: the all-reject session fed the full-accept history converges to the full-accept width.
        let mut lo2 = c.begin_slot(8);
        lo2.req = hi.req.clone();
        let w_ctl = c.pick_slot(&mut lo2, 8);
        assert!(w_ctl > w_lo, "control: same history must give a wider pick ({w_ctl} vs {w_lo})");
        // Batched effective width honours the per-slot width; the solo knob is not read.
        assert_eq!(
            crate::spec_decode::dflash2::effective_verify_width(ModelArch::Qwen4Moe, true, 8, Some("1"), Some(w_hi)).unwrap(),
            w_hi
        );
        assert_eq!(
            crate::spec_decode::dflash2::effective_verify_width(ModelArch::Qwen4Moe, true, 8, None, Some(w_lo)).unwrap(),
            w_lo
        );
    }
}
