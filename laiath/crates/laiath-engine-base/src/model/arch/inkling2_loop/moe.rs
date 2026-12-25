// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Inkling-2 MoE host layer (WP4, plan.md section 3 item 4, C-PREFILL, C-WAVE, C-ORDER).
//!
//! Pure host routing math (grouping, chunk triples, wave filtering) plus the sycl-gated kernel call
//! wrappers. A nonzero kernel return is a forward error with the code in the message (-4
//! unsupported shape, -3 SYCL error); no fallback tier and no oneDNN route.
//!
//! Decode (m == 1) and prefill (m > 1) share the math: the 8 expert outputs of a token are summed
//! in router output slot order 0..7 with weights `w_k` (never by expert id or slot id).

pub const HIDDEN: usize = 2304;
pub const INTER: usize = 1152;
pub const N_USED: usize = 8;
pub const N_EXPERT: usize = 128;
pub const ROUTED_SCALE: f32 = 8.0;
pub const SITU_GATE_CAP: f32 = 4.0;
pub const SITU_UP_CAP: f32 = 25.0;
/// First physical layer with Q5_K / Q8_0 experts (layers 20-23); 0-19 are NVFP4.
pub const FIRST_Q5K_LAYER: usize = 20;
/// KD1 dtype of the NVFP4 expert planes.
pub const DTYPE_FP4: i32 = 40;
/// Layers 20-23: gate_up Q5_K (13), down Q8_0 (8).
pub const DTYPE_Q5K: i32 = 13;
pub const DTYPE_Q8_0: i32 = 8;

/// `(gate_up dtype, down dtype, is_fp4)` of physical layer `phys`.
pub fn expert_dtypes(phys: usize) -> (i32, i32, bool) {
    if phys < FIRST_Q5K_LAYER {
        (DTYPE_FP4, DTYPE_FP4, true)
    } else {
        (DTYPE_Q5K, DTYPE_Q8_0, false)
    }
}

/// Prefill routing layout for `m` tokens (`ids` = router indices `[m][8]`, slot order).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Grouping {
    /// Grouped row i -> token.
    pub perm_tok: Vec<i32>,
    /// Pair `(t, k)` at `t*8+k` -> grouped row.
    pub row_idx: Vec<i32>,
    /// `(eid, t0, nt)` per distinct expert in ascending id order; `t0` is the global grouped row.
    pub chunks: Vec<[i32; 3]>,
}

/// Group the `8*m` routed pairs by expert id (stable by pair order within an expert).
pub fn group_by_expert(ids: &[i32], n_expert: usize) -> Grouping {
    let n = ids.len();
    let mut counts = vec![0usize; n_expert];
    for &e in ids {
        counts[e as usize] += 1;
    }
    let mut start = vec![0usize; n_expert];
    let mut acc = 0;
    for e in 0..n_expert {
        start[e] = acc;
        acc += counts[e];
    }
    let mut next = start.clone();
    let mut perm_tok = vec![0i32; n];
    let mut row_idx = vec![0i32; n];
    for (p, &e) in ids.iter().enumerate() {
        let r = next[e as usize];
        next[e as usize] += 1;
        perm_tok[r] = (p / N_USED) as i32;
        row_idx[p] = r as i32;
    }
    let chunks = (0..n_expert).filter(|&e| counts[e] > 0).map(|e| [e as i32, start[e] as i32, counts[e] as i32]).collect();
    Grouping { perm_tok, row_idx, chunks }
}

/// The chunk triples of one wave (a set of expert ids, `split_waves` output) and the contiguous
/// grouped row range `[r0, r1)` they cover (waves are consecutive slices of the sorted distinct
/// ids, so the range is contiguous). Triples keep their global `t0`.
pub fn wave_chunks(g: &Grouping, wave_ids: &[i32]) -> (Vec<[i32; 3]>, usize, usize) {
    let sel: Vec<[i32; 3]> = g.chunks.iter().filter(|c| wave_ids.contains(&c[0])).copied().collect();
    let r0 = sel.iter().map(|c| c[1] as usize).min().unwrap_or(0);
    let r1 = sel.iter().map(|c| (c[1] + c[2]) as usize).max().unwrap_or(0);
    (sel, r0, r1)
}

/// True for the by-id matvec path: depends on `m` only (C-PREFILL), never on slots or residency.
pub fn use_decode_path(m: usize) -> bool {
    m == 1
}

/// True when the routed experts of a decode-rows call fit one pool wave (C-MOEROWS): only then the
/// one-wave `call_decode_rows` runs; otherwise the caller falls back to per-row `m == 1` calls.
pub fn decode_rows_one_wave(n_waves: usize) -> bool {
    n_waves == 1
}

/// Distinct routed expert ids over the rows of a batched step (`ids_per_row[r]` = row r's router
/// indices), ascending. The batched host makes these resident once per step (residency step only; the
/// per-row expert call stays the m=1 by-id path, so batch invariance holds).
pub fn union_of_routed_experts(ids_per_row: &[&[i32]]) -> Vec<usize> {
    let mut seen = [false; N_EXPERT];
    for row in ids_per_row {
        for &e in row.iter() {
            if e >= 0 && (e as usize) < N_EXPERT {
                seen[e as usize] = true;
            }
        }
    }
    (0..N_EXPERT).filter(|&e| seen[e]).collect()
}

/// Host round trips of the pool MoE calls (RT-157): every `call_with_pool` bumps it. Decode adds
/// d2h 1 and h2d `n_waves`; prefill adds d2h 1 and h2d `2 + n_waves`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SyncCount {
    pub d2h: u64,
    pub h2d: u64,
}

#[cfg(feature = "sycl")]
pub use device::*;

#[cfg(feature = "sycl")]
mod device {
    use anyhow::{bail, Result};
    use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

    use super::*;

    fn check(rc: i32, what: &str) -> Result<()> {
        if rc != 0 {
            bail!("inkling2_loop moe: {what} failed rc={rc}");
        }
        Ok(())
    }

    /// One expert plane (gate_up or down) as the kernels address it. Without offload: the layer's
    /// resident plane, `n_experts` 128, `scale` the plane's `.scale` (null on layers 20-23). With
    /// offload (WP7): `weight_base` = slot pool base, `n_experts` = n_slots, `scale` = `slot_scale`,
    /// and `expert_ids` / chunk eids passed to the calls below are device slot ids.
    #[derive(Clone, Copy)]
    pub struct ExpertPlane {
        pub weight_base: *const u8,
        pub expert_stride: i64,
        pub n_experts: i32,
        pub scale: *const f32,
    }

    /// F32 sigmoid router (KD4 mode 1, n=128, k=8, scale 8): `logits` `[m,128]` (F32 matvec
    /// output), `exp_probs_b` `[128]`, writes `idx` i32 `[m,8]` and `w` f32 `[m,8]` in slot order.
    ///
    /// # Safety
    /// Device pointers valid for the shapes.
    pub unsafe fn route(logits: *const f32, exp_probs_b: *const f32, idx: *mut i32, w: *mut f32, m: usize) -> Result<()> {
        let rc = unsafe {
            laiath_kernels::elementwise_q4_0::laiath_top_k_gating(
                logits, exp_probs_b, idx, w, m as i32, N_EXPERT as i32, N_USED as i32,
                laiath_kernels::elementwise_q4_0::TOP_K_GATING_SIGMOID_BIAS, ROUTED_SCALE,
            )
        };
        check(rc, "router top-k gating")
    }

    /// KD4 SITU on the fused gate_up `gu [rows, 2304]` (gate first half) -> `act [rows, 1152]`.
    ///
    /// # Safety
    /// Device pointers, 16-byte aligned, `act` not overlapping `gu`.
    pub unsafe fn situ(gu: *const f32, act: *mut f32, rows: usize) -> Result<()> {
        let rc = unsafe {
            laiath_kernels::elementwise_q4_0::laiath_esimd_gated_act(
                gu, gu.add(INTER), act, rows as i32, INTER as i32, (2 * INTER) as i32,
                laiath_kernels::elementwise_q4_0::GATED_ACT_SITU, SITU_GATE_CAP, SITU_UP_CAP,
            )
        };
        check(rc, "SITU gated act")
    }

    /// Decode experts (m == 1 path, `m` tokens already in (t,k) order): by-id gate_up, SITU, down.
    /// `x` f32 `[m,2304]` normed input, `gu` f32 `[8m,2304]`, `act` f32 `[8m,1152]`, `dn` f32
    /// `[8m,2304]`; `ids` i32 `[8m]` (expert or slot ids). `phys` selects NVFP4 vs Q5_K/Q8_0.
    ///
    /// # Safety
    /// Device pointers valid for the shapes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn experts_decode(
        phys: usize, gate_up: &ExpertPlane, down: &ExpertPlane, ids: *const i32, x: *const f32,
        gu: *mut f32, act: *mut f32, dn: *mut f32, m: usize,
    ) -> Result<()> {
        let (gu_dt, dn_dt, fp4) = expert_dtypes(phys);
        let n_pairs = (N_USED * m) as i32;
        let f = if fp4 {
            laiath_kernels::dequant::laiath_esimd_moe_fp4_matvec_byid
        } else {
            laiath_kernels::dequant::laiath_esimd_moe_q5k_q80_matvec_byid
        };
        let rc = unsafe {
            f(gate_up.weight_base, ids, gate_up.expert_stride, gate_up.n_experts, gate_up.scale, x,
              N_USED as i32, gu, (2 * INTER) as i32, HIDDEN as i32, n_pairs, gu_dt)
        };
        check(rc, "expert gate_up by-id")?;
        unsafe { situ(gu, act, n_pairs as usize)? };
        let rc = unsafe {
            f(down.weight_base, ids, down.expert_stride, down.n_experts, down.scale, act, 1,
              dn, HIDDEN as i32, INTER as i32, n_pairs, dn_dt)
        };
        check(rc, "expert down by-id")
    }

    /// Device buffers of the C-PREFILL chain for `n = 8*m` grouped rows.
    #[derive(Clone, Copy)]
    pub struct PrefillBufs {
        /// bf16 `[n,2304]`.
        pub xg: *mut u16,
        /// bf16 `[n,2304]`.
        pub gu_bf16: *mut u16,
        /// f32 `[n,2304]`.
        pub gu: *mut f32,
        /// f32 `[n,1152]`.
        pub act: *mut f32,
        /// bf16 `[n,1152]`.
        pub act_bf16: *mut u16,
        /// bf16 `[n,2304]`.
        pub dn_bf16: *mut u16,
        /// f32 `[n,2304]`.
        pub dn: *mut f32,
    }

    /// Reuse considered (C-NEWFFI, plan.md section 29.2): no existing entry takes bf16 in and out for
    /// the SITU step, so `laiath_esimd_gated_act_bf16io` is the one new entry.
    ///
    /// C-PREFILL steps (1)-(7) for ONE wave: `normed` f32 `[m,2304]`, `perm_tok` i32 `[n]` (device),
    /// `triples` i32 `[num_chunks,3]` (device; this wave's triples, global `t0`, eids already
    /// remapped to slot ids under offload), grouped rows `[r0, r1)` of the wave.
    ///
    /// # Safety
    /// Device pointers valid for the shapes; every buffer is indexed by the global grouped row.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn experts_prefill_wave(
        phys: usize, gate_up: &ExpertPlane, down: &ExpertPlane, normed: *const f32, perm_tok: *const i32,
        triples: *const i32, num_chunks: usize, r0: usize, r1: usize, b: &PrefillBufs,
    ) -> Result<()> {
        use laiath_kernels::{dequant_q4_0 as dq, elementwise_q4_0 as ew};
        let (gu_dt, dn_dt, fp4) = expert_dtypes(phys);
        let rows = r1 - r0;
        if rows == 0 || num_chunks == 0 {
            return Ok(());
        }
        // fp4: decode / verify waves (rows <= 8 * num_chunks) run the LGRF decode kernel, prefill
        // waves the main-DLL prefill kernel; both compute the same bytes (dequant route fn).
        let in_rows = rows as i32;
        let chunked = |tr: *const i32, nc: i32, wb: *const u8, es: i64, ne: i32, sc: *const f32,
                       inp: *const u16, out: *mut u16, nr: i32, ncl: i32, dt: i32| -> i32 {
            unsafe {
                if fp4 {
                    laiath_kernels::dequant::laiath_moe_fp4_chunked_bf16io_route(
                        tr, nc, wb, es, ne, sc, inp, out, nr, ncl, dt, in_rows)
                } else {
                    laiath_kernels::dequant::laiath_esimd_moe_q5k_q80_chunked_bf16io(
                        tr, nc, wb, es, ne, sc, inp, out, nr, ncl, dt)
                }
            }
        };
        unsafe {
            // (1) gather normed f32 -> xg bf16.
            check(dq::laiath_gather_rows_f32_to_bf16(normed, perm_tok.add(r0), b.xg.add(r0 * HIDDEN), rows as i32, HIDDEN as i32), "gather rows")?;
            // (2) chunked gate_up -> gu bf16.
            check(chunked(triples, num_chunks as i32, gate_up.weight_base, gate_up.expert_stride, gate_up.n_experts,
                gate_up.scale, b.xg, b.gu_bf16, (2 * INTER) as i32, HIDDEN as i32, gu_dt), "chunked gate_up")?;
            // (3)-(5) SITU straight from gu bf16 to act bf16 (one launch, no f32 round trip).
            #[cfg(test)]
            let use_ref = ref_moe_cast();
            #[cfg(not(test))]
            let use_ref = false;
            if !use_ref {
                #[cfg(test)]
                MOE_CAST_NEW.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                // S4 perf r8 R1: packed-word geometry, bitwise equal to the u16 entry (K-T1
                // test_inkling2_r8_gated_act_pk_bitwise); `GATED_ACT_GEOM_OFF` keeps the u16 entry (test reference).
                #[cfg(test)]
                let geom_off = GATED_ACT_GEOM_OFF.load(std::sync::atomic::Ordering::SeqCst);
                #[cfg(not(test))]
                let geom_off = false;
                #[cfg(test)]
                if !geom_off {
                    GATED_ACT_PK_LAUNCHES.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                }
                let act = if geom_off { ew::laiath_esimd_gated_act_bf16io } else { ew::laiath_esimd_gated_act_bf16io_pk };
                check(act(
                    b.gu_bf16.add(r0 * 2 * INTER), b.gu_bf16.add(r0 * 2 * INTER + INTER), b.act_bf16.add(r0 * INTER),
                    rows as i32, INTER as i32, (2 * INTER) as i32, ew::GATED_ACT_SITU, SITU_GATE_CAP, SITU_UP_CAP,
                ), "SITU gated act bf16io")?;
            }
            #[cfg(test)]
            if use_ref {
                MOE_CAST_REF.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                check(ew::laiath_esimd_bf16_to_f32_copy(b.gu_bf16.add(r0 * 2 * INTER), b.gu.add(r0 * 2 * INTER), (rows * 2 * INTER) as i32), "gu bf16->f32")?;
                situ(b.gu.add(r0 * 2 * INTER), b.act.add(r0 * INTER), rows)?;
                check(ew::laiath_esimd_f32_to_bf16_copy(b.act.add(r0 * INTER), b.act_bf16.add(r0 * INTER), (rows * INTER) as i32), "act f32->bf16")?;
            }
            // (6) chunked down (ncols 1152).
            check(chunked(triples, num_chunks as i32, down.weight_base, down.expert_stride, down.n_experts,
                down.scale, b.act_bf16, b.dn_bf16, HIDDEN as i32, INTER as i32, dn_dt), "chunked down")?;
            // (7) reference only: bf16 -> f32 (the new route combines straight from dn_bf16).
            #[cfg(test)]
            if use_ref {
                check(ew::laiath_esimd_bf16_to_f32_copy(b.dn_bf16.add(r0 * HIDDEN), b.dn.add(r0 * HIDDEN), (rows * HIDDEN) as i32), "dn bf16->f32")?;
            }
        }
        Ok(())
    }

    /// Test switch: true runs the HEAD cast chain (f32 round trip of gu/act/dn) as the reference.
    #[cfg(test)]
    pub(crate) static REF_MOE_CAST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    /// Test switch (S4 perf r8 R1): true keeps the u16-geometry `laiath_esimd_gated_act_bf16io` (reference run).
    #[cfg(test)]
    pub(crate) static GATED_ACT_GEOM_OFF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    /// Route control of the r8 R1 e2e check: packed-geometry launches.
    #[cfg(test)]
    pub(crate) static GATED_ACT_PK_LAUNCHES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    /// Path counters (RT-125): bumped once per `experts_prefill_wave` / combine call in each branch.
    #[cfg(test)]
    pub(crate) static MOE_CAST_NEW: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    #[cfg(test)]
    pub(crate) static MOE_CAST_REF: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    #[cfg(test)]
    pub(crate) fn ref_moe_cast() -> bool {
        REF_MOE_CAST.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// C-ORDER combine, decode: sums `dn [m,8,2304]` in slot order 0..7 with `w [m,8]`.
    ///
    /// # Safety
    /// Device pointers; `add` nullable (shared-expert addend), `dst_bf16` nullable.
    pub unsafe fn combine_decode(dn: *const f32, w: *const f32, add: *const f32, dst: *mut f32, dst_bf16: *mut u16, m: usize) -> Result<()> {
        let rc = unsafe { laiath_kernels::elementwise_q4_0::laiath_moe_weighted_sum_f32_m(dn, w, add, dst, dst_bf16, m as i32, N_USED as i32, HIDDEN as i32) };
        check(rc, "combine (decode)")
    }

    /// C-PREFILL step (8), once after all waves: gather form with `row_idx` i32 `[8m]`, reading the
    /// bf16 `dn_bf16` `[8m,2304]` grouped buffer directly (bit-identical to the f32 copy, C-WSBF).
    ///
    /// # Safety
    /// Device pointers as `combine_decode`; `dn_bf16` is the grouped `[8m,2304]` buffer.
    pub unsafe fn combine_prefill(dn_bf16: *const u16, row_idx: *const i32, w: *const f32, add: *const f32, dst: *mut f32, dst_bf16: *mut u16, m: usize) -> Result<()> {
        let rc = unsafe { laiath_kernels::elementwise_q4_0::laiath_moe_weighted_sum_m_rows_bf16src(dn_bf16, row_idx, w, add, dst, dst_bf16, m as i32, N_USED as i32, HIDDEN as i32) };
        check(rc, "combine (prefill rows bf16)")
    }

    /// Device scratch of one MoE application, sized for up to `max_m` tokens (`n = 8 * max_m`).
    /// Decode (m == 1) uses the first rows of every buffer.
    pub(crate) struct MoeScratch {
        /// Routed expert ids `[8 * max_m]`.
        pub idx: DeviceBuffer<i32>,
        /// Routing weights `[8 * max_m]` (stay on device).
        pub w: DeviceBuffer<f32>,
        /// Host copy of the routed ids.
        pub ids_host: Vec<i32>,
        xg: DeviceBuffer<u16>,
        gu_bf16: DeviceBuffer<u16>,
        gu: DeviceBuffer<f32>,
        act: DeviceBuffer<f32>,
        act_bf16: DeviceBuffer<u16>,
        dn_bf16: DeviceBuffer<u16>,
        dn: DeviceBuffer<f32>,
        /// Wave chunk triples `[3n]`.
        triples: DeviceBuffer<i32>,
        /// Grouped row -> token `[n]`.
        perm_tok: DeviceBuffer<i32>,
        /// Pair -> grouped row `[n]`.
        row_idx: DeviceBuffer<i32>,
        pub max_m: usize,
    }

    impl MoeScratch {
        /// Device bytes `alloc(gpu, max_m)` allocates for `n = N_USED * max_m` pairs; `n` is the pair count.
        pub(crate) fn device_bytes(n: usize) -> u64 {
            let n = n as u64;
            let (hid, inter) = (HIDDEN as u64, INTER as u64);
            // idx, w, perm_tok, row_idx (4 B each) + triples (3 x 4 B) = 28n; xg, gu_bf16 (2 x 2 inter), gu (2 x 4 inter),
            // act (4 inter), act_bf16 (2 inter), dn_bf16 (2 hid), dn (4 hid).
            n * 28 + n * hid * (2 + 2 + 4) + n * inter * (4 + 8 + 4 + 2)
        }

        pub(crate) fn alloc(gpu: &GpuDevice, max_m: usize) -> Result<Self> {
            let n = N_USED * max_m;
            if n == 0 {
                bail!("inkling2_loop: MoeScratch max_m must be > 0");
            }
            fn a<T: Copy>(gpu: &GpuDevice, count: usize, what: &str) -> Result<DeviceBuffer<T>> {
                gpu.alloc::<T>(count).map_err(|e| anyhow::anyhow!("inkling2_loop moe scratch {what}: {e:?}"))
            }
            Ok(Self {
                idx: a(gpu, n, "idx")?,
                w: a(gpu, n, "w")?,
                ids_host: vec![0; n],
                xg: a(gpu, n * HIDDEN, "xg")?,
                gu_bf16: a(gpu, n * 2 * INTER, "gu_bf16")?,
                gu: a(gpu, n * 2 * INTER, "gu")?,
                act: a(gpu, n * INTER, "act")?,
                act_bf16: a(gpu, n * INTER, "act_bf16")?,
                dn_bf16: a(gpu, n * HIDDEN, "dn_bf16")?,
                dn: a(gpu, n * HIDDEN, "dn")?,
                triples: a(gpu, 3 * n, "triples")?,
                perm_tok: a(gpu, n, "perm_tok")?,
                row_idx: a(gpu, n, "row_idx")?,
                max_m,
            })
        }

        /// The prefill wave buffers (C-PREFILL steps 1-7).
        pub(crate) fn bufs(&self) -> PrefillBufs {
            PrefillBufs {
                xg: self.xg.as_mut_ptr(),
                gu_bf16: self.gu_bf16.as_mut_ptr(),
                gu: self.gu.as_mut_ptr(),
                act: self.act.as_mut_ptr(),
                act_bf16: self.act_bf16.as_mut_ptr(),
                dn_bf16: self.dn_bf16.as_mut_ptr(),
                dn: self.dn.as_mut_ptr(),
            }
        }
    }

    /// One MoE application against the expert slot pool of physical layer `phys` (C-FWD (a), C-WAVE,
    /// C-PREFILL, C-ORDER): route on device, D2H the routed ids, host grouping and wave split, per
    /// wave `ensure_resident` + remap to slot ids + slot-id (decode) or chunk-triple (prefill)
    /// upload + expert kernels, then one combine in router slot order. `normed` f32 `[m,2304]`,
    /// `router_logits` f32 `[m,128]`, `add` nullable, `dst` f32 `[m,2304]`, `dst_bf16` nullable.
    ///
    /// # Safety
    /// Device pointers valid for the shapes above.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn call_with_pool(
        phys: usize, normed: *const f32, router_logits: *const f32, exp_probs_b: *const f32, m: usize,
        add: *const f32, dst: *mut f32, dst_bf16: *mut u16, scratch: &mut MoeScratch,
        pool: &std::sync::Mutex<crate::model::inkling2_slot_pool::Inkling2SlotPool>, sync: &mut SyncCount,
    ) -> Result<()> {
        use crate::model::inkling2_slot_pool::{split_waves, PLANE_DOWN, PLANE_GATE_UP};
        let werr = |what: &str, e: &dyn std::fmt::Debug| anyhow::anyhow!("inkling2_loop moe: {what}: {e:?}");
        if m == 0 || m > scratch.max_m {
            bail!("inkling2_loop: moe call m {m} outside 1..={}", scratch.max_m);
        }
        let n = N_USED * m;
        unsafe { route(router_logits, exp_probs_b, scratch.idx.as_mut_ptr(), scratch.w.as_mut_ptr(), m)? };
        scratch.idx.copy_to_host(&mut scratch.ids_host[..n]).map_err(|e| werr("routed ids D2H", &e))?;
        sync.d2h += 1;
        let ids: Vec<i32> = scratch.ids_host[..n].to_vec();
        if ids.iter().any(|&e| e < 0 || e as usize >= N_EXPERT) {
            bail!("inkling2_loop: router returned an expert id outside 0..{N_EXPERT}");
        }
        let g = group_by_expert(&ids, N_EXPERT);
        let distinct: Vec<usize> = g.chunks.iter().map(|c| c[0] as usize).collect();
        let mut p = pool.lock().map_err(|_| anyhow::anyhow!("inkling2_loop: expert pool lock poisoned"))?;
        let waves = split_waves(&distinct, p.n_slots(phys)?);
        if m == 1 && waves.len() != 1 {
            bail!("inkling2_loop: decode MoE call needs one wave, got {}", waves.len());
        }
        let plane = |p: &crate::model::inkling2_slot_pool::Inkling2SlotPool, pl: usize| -> Result<ExpertPlane> {
            Ok(ExpertPlane {
                weight_base: p.plane_base(phys, pl)? as *const u8,
                expert_stride: p.plane_stride(phys, pl)? as i64,
                n_experts: p.n_slots(phys)? as i32,
                scale: p.slot_scale(phys, pl)?,
            })
        };
        let (gate_up, down) = (plane(&p, PLANE_GATE_UP)?, plane(&p, PLANE_DOWN)?);
        let b = scratch.bufs();
        if m > 1 {
            scratch.perm_tok.copy_from_host(&g.perm_tok).map_err(|e| werr("perm_tok H2D", &e))?;
            scratch.row_idx.copy_from_host(&g.row_idx).map_err(|e| werr("row_idx H2D", &e))?;
            sync.h2d += 2;
        }
        let routed: Vec<usize> = ids.iter().map(|&e| e as usize).collect();
        for r in &waves {
            let wave_ids = &distinct[r.clone()];
            p.ensure_resident(phys, wave_ids)?;
            if m == 1 {
                let slots = p.remap(phys, &routed);
                if slots.iter().any(|&s| s < 0) {
                    bail!("inkling2_loop: routed expert not resident after ensure_resident");
                }
                let sid = p.upload_slot_ids(&slots)?;
                sync.h2d += 1;
                unsafe { experts_decode(phys, &gate_up, &down, sid, normed, b.gu, b.act, b.dn, 1)? };
            } else {
                let wave_i32: Vec<i32> = wave_ids.iter().map(|&e| e as i32).collect();
                let (tr, r0, r1) = wave_chunks(&g, &wave_i32);
                let mut flat = Vec::with_capacity(3 * tr.len());
                for c in &tr {
                    let s = p.remap(phys, &[c[0] as usize])[0];
                    if s < 0 {
                        bail!("inkling2_loop: wave expert {} not resident", c[0]);
                    }
                    flat.extend_from_slice(&[s, c[1], c[2]]);
                }
                scratch.triples.copy_from_host(&flat).map_err(|e| werr("triples H2D", &e))?;
                sync.h2d += 1;
                unsafe {
                    experts_prefill_wave(phys, &gate_up, &down, normed, scratch.perm_tok.as_ptr(), scratch.triples.as_ptr(), tr.len(), r0, r1, &b)?
                };
            }
        }
        if m == 1 {
            unsafe { combine_decode(b.dn, scratch.w.as_ptr(), add, dst, dst_bf16, 1)? };
        } else {
            #[cfg(test)]
            let use_ref = ref_moe_cast();
            #[cfg(not(test))]
            let use_ref = false;
            if !use_ref {
                #[cfg(test)]
                MOE_CAST_NEW.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                unsafe { combine_prefill(b.dn_bf16, scratch.row_idx.as_ptr(), scratch.w.as_ptr(), add, dst, dst_bf16, m)? };
            }
            #[cfg(test)]
            if use_ref {
                MOE_CAST_REF.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let rc = unsafe { laiath_kernels::elementwise_q4_0::laiath_moe_weighted_sum_f32_m_rows(b.dn, scratch.row_idx.as_ptr(), scratch.w.as_ptr(), add, dst, dst_bf16, m as i32, N_USED as i32, HIDDEN as i32) };
                check(rc, "combine (prefill rows)")?;
            }
        }
        p.note_moe_call(waves.len());
        Ok(())
    }

    /// Decode-rows MoE application (C-MOEROWS): ONE route, ONE routed-id D2H, ONE by-id expert chain
    /// and ONE combine for `m` stacked decode rows. Each row's output equals the `m == 1`
    /// `call_with_pool` output bitwise (the by-id kernel computes every (row, expert) pair
    /// independently and the combine sums each row's 8 products in the same order for any `m`).
    /// Returns `Ok(false)` having written nothing to `dst` / `dst_bf16` when the routed experts of the
    /// rows need more than one pool wave; the caller then runs `call_with_pool(.., 1, ..)` per row.
    ///
    /// Why a new entry and not a mode parameter on `call_with_pool`: its `m > 1` branch is the prefill
    /// wave path used by `layer_step_rows`; a parameter would touch every prefill caller and mix two
    /// reduction orders in one body. This entry reuses every kernel call of the `m == 1` branch.
    ///
    /// # Safety
    /// Device pointers valid for the shapes of `call_with_pool` (row i at base + i * row width).
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn call_decode_rows(
        phys: usize, normed: *const f32, router_logits: *const f32, exp_probs_b: *const f32, m: usize,
        add: *const f32, dst: *mut f32, dst_bf16: *mut u16, scratch: &mut MoeScratch,
        pool: &std::sync::Mutex<crate::model::inkling2_slot_pool::Inkling2SlotPool>, sync: &mut SyncCount,
    ) -> Result<bool> {
        use crate::model::inkling2_slot_pool::{split_waves, PLANE_DOWN, PLANE_GATE_UP};
        let werr = |what: &str, e: &dyn std::fmt::Debug| anyhow::anyhow!("inkling2_loop moe: {what}: {e:?}");
        if m == 0 || m > scratch.max_m {
            bail!("inkling2_loop: moe decode-rows m {m} outside 1..={}", scratch.max_m);
        }
        let n = N_USED * m;
        unsafe { route(router_logits, exp_probs_b, scratch.idx.as_mut_ptr(), scratch.w.as_mut_ptr(), m)? };
        scratch.idx.copy_to_host(&mut scratch.ids_host[..n]).map_err(|e| werr("routed ids D2H", &e))?;
        sync.d2h += 1;
        let ids: Vec<i32> = scratch.ids_host[..n].to_vec();
        if ids.iter().any(|&e| e < 0 || e as usize >= N_EXPERT) {
            bail!("inkling2_loop: router returned an expert id outside 0..{N_EXPERT}");
        }
        let g = group_by_expert(&ids, N_EXPERT);
        let distinct: Vec<usize> = g.chunks.iter().map(|c| c[0] as usize).collect();
        let mut p = pool.lock().map_err(|_| anyhow::anyhow!("inkling2_loop: expert pool lock poisoned"))?;
        let waves = split_waves(&distinct, p.n_slots(phys)?);
        if !decode_rows_one_wave(waves.len()) {
            return Ok(false);
        }
        let plane = |p: &crate::model::inkling2_slot_pool::Inkling2SlotPool, pl: usize| -> Result<ExpertPlane> {
            Ok(ExpertPlane {
                weight_base: p.plane_base(phys, pl)? as *const u8,
                expert_stride: p.plane_stride(phys, pl)? as i64,
                n_experts: p.n_slots(phys)? as i32,
                scale: p.slot_scale(phys, pl)?,
            })
        };
        let (gate_up, down) = (plane(&p, PLANE_GATE_UP)?, plane(&p, PLANE_DOWN)?);
        let b = scratch.bufs();
        let routed: Vec<usize> = ids.iter().map(|&e| e as usize).collect();
        p.ensure_resident(phys, &distinct)?;
        let slots = p.remap(phys, &routed);
        if slots.iter().any(|&s| s < 0) {
            bail!("inkling2_loop: routed expert not resident after ensure_resident");
        }
        let sid = p.upload_slot_ids(&slots)?;
        sync.h2d += 1;
        unsafe {
            experts_decode(phys, &gate_up, &down, sid, normed, b.gu, b.act, b.dn, m)?;
            combine_decode(b.dn, scratch.w.as_ptr(), add, dst, dst_bf16, m)?;
        }
        p.note_moe_call(1);
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn decode_rows_one_wave_rule() {
        use crate::model::inkling2_slot_pool::split_waves;
        assert!(decode_rows_one_wave(1));
        assert!(!decode_rows_one_wave(2));
        assert!(!decode_rows_one_wave(0));
        let ids: Vec<usize> = (0..32).collect();
        assert_eq!(split_waves(&ids, 128).len(), 1);
        assert_eq!(split_waves(&ids, 16).len(), 2);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn union_of_routed_experts_over_rows() {
        let a = [5, 3, 9, 1, 0, 7, 2, 4];
        let b = [3, 9, 127, 6, 8, 10, 11, 12];
        let u = union_of_routed_experts(&[&a, &b]);
        let mut want: Vec<usize> = a.iter().chain(b.iter()).map(|&e| e as usize).collect();
        want.sort_unstable();
        want.dedup();
        assert_eq!(u, want);
        assert_eq!(u.len(), 14);
        assert_eq!(union_of_routed_experts(&[&a]).len(), 8);
        assert!(union_of_routed_experts(&[]).is_empty());
        // out-of-range ids never enter the union
        assert_eq!(union_of_routed_experts(&[&[-1, 128, 2]]), vec![2]);
    }

    fn rnd(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    }

    fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    /// Router reference: sigmoid scores, top-k on score+bias (ties by lower index), weights from raw
    /// scores `s / (sum + 1e-20) * scale`; returned in descending selection-score order.
    fn router_ref(logits: &[f32], bias: &[f32], k: usize, scale: f32) -> (Vec<usize>, Vec<f32>) {
        let s: Vec<f32> = logits.iter().map(|l| sigmoid(*l)).collect();
        let mut order: Vec<usize> = (0..s.len()).collect();
        order.sort_by(|&a, &b| (s[b] + bias[b]).partial_cmp(&(s[a] + bias[a])).unwrap().then(a.cmp(&b)));
        let sel: Vec<usize> = order[..k].to_vec();
        let sum: f32 = sel.iter().map(|&i| s[i]).sum();
        (sel.clone(), sel.iter().map(|&i| s[i] / (sum + 1e-20) * scale).collect())
    }

    /// SITU: `cap_g*tanh(g/cap_g) * sigmoid(g) * (cap_u*tanh(u/cap_u))`.
    fn situ_ref(g: f32, u: f32) -> f32 {
        SITU_GATE_CAP * (g / SITU_GATE_CAP).tanh() * sigmoid(g) * (SITU_UP_CAP * (u / SITU_UP_CAP).tanh())
    }

    fn bf16(x: f32) -> f32 {
        let b = x.to_bits();
        let r = b.wrapping_add(0x7fff + ((b >> 16) & 1)) & 0xffff_0000;
        f32::from_bits(r)
    }

    /// Toy expert e: gate_up `[2*I][H]`, down `[H][I]`, dims H=6, I=4.
    struct Toy {
        h: usize,
        i: usize,
        gu: Vec<Vec<f32>>,
        dn: Vec<Vec<f32>>,
    }

    impl Toy {
        fn new(n: usize, seed: &mut u64) -> Self {
            let (h, i) = (6, 4);
            Toy { h, i, gu: (0..n).map(|_| (0..2 * i * h).map(|_| rnd(seed)).collect()).collect(), dn: (0..n).map(|_| (0..h * i).map(|_| rnd(seed)).collect()).collect() }
        }

        /// One expert on one input row; `rb` rounds the three bf16 steps (xg, act, dn).
        fn run(&self, e: usize, x: &[f32], rb: bool) -> Vec<f32> {
            let r = |v: f32| if rb { bf16(v) } else { v };
            let xg: Vec<f32> = x.iter().map(|v| r(*v)).collect();
            let gu: Vec<f32> = (0..2 * self.i).map(|o| (0..self.h).map(|c| self.gu[e][o * self.h + c] * xg[c]).sum()).collect();
            let act: Vec<f32> = (0..self.i).map(|j| r(situ_ref(gu[j], gu[self.i + j]))).collect();
            (0..self.h).map(|o| r((0..self.i).map(|c| self.dn[e][o * self.i + c] * act[c]).sum())).collect()
        }
    }

    /// Per-token decode emulation: slot order 0..7 combine.
    fn decode_emu(t: &Toy, ids: &[i32], w: &[f32], x: &[Vec<f32>]) -> Vec<Vec<f32>> {
        (0..x.len())
            .map(|tok| {
                let mut out = vec![0f32; t.h];
                for k in 0..N_USED {
                    let d = t.run(ids[tok * 8 + k] as usize, &x[tok], false);
                    for c in 0..t.h {
                        out[c] += w[tok * 8 + k] * d[c];
                    }
                }
                out
            })
            .collect()
    }

    /// C-PREFILL emulation: group, gather, per-wave chunked experts, one row_idx gather combine.
    fn prefill_emu(t: &Toy, ids: &[i32], w: &[f32], x: &[Vec<f32>], n_expert: usize, waves: usize, rb: bool) -> Vec<Vec<f32>> {
        let g = group_by_expert(ids, n_expert);
        let n = ids.len();
        let mut dn = vec![vec![0f32; t.h]; n];
        let distinct: Vec<i32> = g.chunks.iter().map(|c| c[0]).collect();
        let per = distinct.len().div_ceil(waves);
        for wv in distinct.chunks(per) {
            let (tr, r0, r1) = wave_chunks(&g, wv);
            // Rows outside [r0, r1) must stay untouched by this wave.
            for c in &tr {
                for r in c[1]..c[1] + c[2] {
                    dn[r as usize] = t.run(c[0] as usize, &x[g.perm_tok[r as usize] as usize], rb);
                }
            }
            assert!(tr.iter().all(|c| (c[1] as usize) >= r0 && ((c[1] + c[2]) as usize) <= r1));
        }
        (0..x.len())
            .map(|tok| {
                let mut out = vec![0f32; t.h];
                for k in 0..N_USED {
                    let d = &dn[g.row_idx[tok * 8 + k] as usize];
                    for c in 0..t.h {
                        out[c] += w[tok * 8 + k] * d[c];
                    }
                }
                out
            })
            .collect()
    }

    fn route_all(m: usize, n_expert: usize, seed: &mut u64) -> (Vec<i32>, Vec<f32>) {
        let bias: Vec<f32> = (0..n_expert).map(|_| rnd(seed) * 0.1).collect();
        let (mut ids, mut ws) = (Vec::new(), Vec::new());
        for _ in 0..m {
            let l: Vec<f32> = (0..n_expert).map(|_| rnd(seed) * 3.0).collect();
            let (s, w) = router_ref(&l, &bias, N_USED, ROUTED_SCALE);
            ids.extend(s.iter().map(|&i| i as i32));
            ws.extend(w);
        }
        (ids, ws)
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn router_selection_weights_and_situ() {
        let mut seed = 99u64;
        let l: Vec<f32> = (0..N_EXPERT).map(|_| rnd(&mut seed) * 3.0).collect();
        let zero = vec![0f32; N_EXPERT];
        let (s0, w0) = router_ref(&l, &zero, N_USED, ROUTED_SCALE);
        assert!((w0.iter().sum::<f32>() - 8.0).abs() < 1e-4);
        // Bias flips selection but weights stay from raw scores (sum still == scale).
        let mut bias = zero.clone();
        let loser = (0..N_EXPERT).find(|i| !s0.contains(i)).unwrap();
        bias[loser] = 10.0;
        let (s1, w1) = router_ref(&l, &bias, N_USED, ROUTED_SCALE);
        assert!(s1.contains(&loser) && s1 != s0);
        assert!((w1.iter().sum::<f32>() - 8.0).abs() < 1e-4);
        let sc = sigmoid(l[loser]);
        let sum: f32 = s1.iter().map(|&i| sigmoid(l[i])).sum();
        let pos = s1.iter().position(|&i| i == loser).unwrap();
        assert!((w1[pos] - sc / sum * 8.0).abs() < 1e-5);
        // SITU formula spot values: g=0 -> 0; large g saturates the cap; up cap bounds the product.
        assert_eq!(situ_ref(0.0, 3.0), 0.0);
        let v = situ_ref(100.0, 100.0);
        assert!((v - 4.0 * 1.0 * 25.0 * (4.0f32).tanh()).abs() < 1e-3, "{v}");
        assert!(situ_ref(1.0, 2.0) != situ_ref(1.0, 3.0));
        assert!(use_decode_path(1) && !use_decode_path(2));
        assert_eq!(expert_dtypes(19), (40, 40, true));
        assert_eq!(expert_dtypes(20), (13, 8, false));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn combine_slot_order_invariant_to_expert_slot_remap() {
        // Expert outputs keyed by an address (slot id): a permuted pool with remapped ids must give
        // the same bits when the sum order stays router slot order 0..7.
        let mut seed = 5u64;
        let toy = Toy::new(16, &mut seed);
        let x = vec![(0..6).map(|_| rnd(&mut seed)).collect::<Vec<f32>>()];
        let (ids, w) = route_all(1, 16, &mut seed);
        let base = decode_emu(&toy, &ids, &w, &x);
        // Remap expert e -> slot (e*7+3)%16; the pool is permuted the same way.
        let perm: Vec<usize> = (0..16).map(|e| (e * 7 + 3) % 16).collect();
        let mut pooled = Toy { h: toy.h, i: toy.i, gu: vec![Vec::new(); 16], dn: vec![Vec::new(); 16] };
        for e in 0..16 {
            pooled.gu[perm[e]] = toy.gu[e].clone();
            pooled.dn[perm[e]] = toy.dn[e].clone();
        }
        let slot_ids: Vec<i32> = ids.iter().map(|&e| perm[e as usize] as i32).collect();
        let remapped = decode_emu(&pooled, &slot_ids, &w, &x);
        assert_eq!(base, remapped);
        // Control: summing in descending-id order changes some bit (order matters).
        let mut o: Vec<usize> = (0..8).collect();
        o.sort_by_key(|&k| std::cmp::Reverse(ids[k]));
        let mut alt = vec![0f32; 6];
        for &k in &o {
            let d = toy.run(ids[k] as usize, &x[0], false);
            for c in 0..6 {
                alt[c] += w[k] * d[c];
            }
        }
        assert!(alt != base[0] || o == (0..8).collect::<Vec<_>>(), "order control did not differ");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefill_rows_match_decode() {
        let (m, ne) = (17usize, 16usize);
        let mut seed = 2024u64;
        let toy = Toy::new(ne, &mut seed);
        let x: Vec<Vec<f32>> = (0..m).map(|_| (0..6).map(|_| rnd(&mut seed)).collect()).collect();
        let (ids, w) = route_all(m, ne, &mut seed);
        let dec = decode_emu(&toy, &ids, &w, &x);
        // Identity conversions: bit-equal for 1 wave and for 3 waves.
        assert_eq!(prefill_emu(&toy, &ids, &w, &x, ne, 1, false), dec);
        assert_eq!(prefill_emu(&toy, &ids, &w, &x, ne, 3, false), dec);
        // bf16 rounding at steps 1, 5, 6: cosine >= 0.9999 against decode.
        let rb = prefill_emu(&toy, &ids, &w, &x, ne, 3, true);
        let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
        for (a, b) in rb.iter().flatten().zip(dec.iter().flatten()) {
            dot += *a as f64 * *b as f64;
            na += (*a as f64).powi(2);
            nb += (*b as f64).powi(2);
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        assert!(cos >= 0.9999, "cos {cos}");
        // Control: a corrupted row_idx (swap two rows of one token) breaks bit-equality.
        let g = group_by_expert(&ids, ne);
        assert_eq!(g.row_idx.len(), 8 * m);
        let mut bad = g.clone();
        bad.row_idx.swap(0, 1);
        assert_ne!(bad, g);
        // Grouped layout is a permutation and chunk triples tile [0, 8m).
        let mut seen = g.row_idx.clone();
        seen.sort();
        assert_eq!(seen, (0..8 * m as i32).collect::<Vec<_>>());
        assert_eq!(g.chunks.iter().map(|c| c[2]).sum::<i32>(), 8 * m as i32);
    }

    #[cfg(feature = "sycl")]
    mod pool_call {
        use super::super::*;
        use crate::model::inkling2_slot_pool::{Inkling2HostSource, Inkling2SlotBackend, Inkling2SlotPool, PLANE_DOWN, PLANE_GATE_UP};
        use anyhow::Result;
        use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
        use std::sync::{Arc, Mutex};

        const BACKED: usize = 9;

        /// Host source of one layer whose 128 experts are backed by 9 distinct byte images.
        struct SynthHost {
            phys: usize,
            mats: [Vec<u8>; 2],
            mat: [usize; 2],
            scaled: bool,
        }

        impl Inkling2HostSource for SynthHost {
            fn n_experts(&self) -> usize { N_EXPERT }
            fn layers(&self) -> Vec<usize> { vec![self.phys] }
            fn mat_bytes(&self, _l: usize, p: usize) -> usize { self.mat[p] }
            fn mat_ptr(&self, _l: usize, p: usize, e: usize) -> Result<*const u8> {
                Ok(unsafe { self.mats[p].as_ptr().add((e % BACKED) * self.mat[p]) })
            }
            fn scale(&self, _l: usize, _p: usize, e: usize) -> Option<f32> {
                self.scaled.then(|| 0.5 + 0.1 * e as f32)
            }
        }

        fn xs(seed: &mut u64) -> u8 {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 7;
            *seed ^= *seed << 17;
            (*seed >> 24) as u8
        }

        /// 9 experts of one plane. NVFP4 bytes are masked to finite values (UE4M3 scale and FP4
        /// nibbles); Q5_K / Q8_0 blocks get their f16 scale fields set to 0x2000.
        fn plane_bytes(phys: usize, plane: usize, mat: usize, seed: &mut u64) -> Vec<u8> {
            let mut v: Vec<u8> = (0..BACKED * mat).map(|_| xs(seed)).collect();
            let (gu_dt, dn_dt, fp4) = expert_dtypes(phys);
            if fp4 {
                v.iter_mut().for_each(|b| *b &= 0x37);
            } else {
                let (blk, fields): (usize, &[usize]) = if plane == PLANE_GATE_UP {
                    assert_eq!(gu_dt, DTYPE_Q5K);
                    (176, &[0, 2])
                } else {
                    assert_eq!(dn_dt, DTYPE_Q8_0);
                    (34, &[0])
                };
                for b in 0..v.len() / blk {
                    for &f in fields {
                        v[b * blk + f] = 0x00;
                        v[b * blk + f + 1] = 0x20;
                    }
                }
            }
            v
        }

        fn up<T: Copy>(gpu: &GpuDevice, d: &[T]) -> DeviceBuffer<T> {
            let b = gpu.alloc::<T>(d.len()).expect("alloc");
            b.copy_from_host(d).expect("h2d");
            b
        }

        fn maxabs(a: &[f32], b: &[f32]) -> f32 {
            a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
        }

        pub(super) fn run_cell(gpu: &GpuDevice, phys: usize) {
            let mut seed = 0x1234_5678_9abc_def1u64 ^ phys as u64;
            let (_, _, fp4) = expert_dtypes(phys);
            let mat = if fp4 { [2_985_984usize, 1_492_992] } else { [3_649_536usize, 2_820_096] };
            let mats = [plane_bytes(phys, 0, mat[0], &mut seed), plane_bytes(phys, 1, mat[1], &mut seed)];
            let host = Arc::new(SynthHost { phys, mats: [mats[0].clone(), mats[1].clone()], mat, scaled: fp4 });
            let pool = Inkling2SlotPool::new(host.clone(), Box::new(Inkling2SlotBackend), phys + 1, 9, u64::MAX, 8).expect("pool");
            let pool = Mutex::new(pool);
            // Prewarm in reverse order so the call's routed ids map to permuted slots with one miss.
            pool.lock().unwrap().ensure_resident(phys, &[7, 6, 5, 4, 3, 2, 1]).expect("prewarm");
            let before = pool.lock().unwrap().stats();

            let x: Vec<f32> = (0..HIDDEN).map(|_| (xs(&mut seed) as f32 / 255.0) * 2.0 - 1.0).collect();
            let logits: Vec<f32> = (0..N_EXPERT).map(|e| if e < 8 { 2.0 - 0.1 * e as f32 } else { -2.0 }).collect();
            let (normed, d_logits, d_bias) = (up(gpu, &x), up(gpu, &logits), up(gpu, &vec![0f32; N_EXPERT]));
            let mut scratch = MoeScratch::alloc(gpu, 1).expect("scratch");
            let dst = gpu.alloc::<f32>(HIDDEN).expect("dst");
            let mut sync = SyncCount::default();
            unsafe {
                call_with_pool(phys, normed.as_ptr(), d_logits.as_ptr(), d_bias.as_ptr(), 1, std::ptr::null(), dst.as_mut_ptr(),
                    std::ptr::null_mut(), &mut scratch, &pool, &mut sync).expect("call_with_pool")
            };
            let mut got = vec![0f32; HIDDEN];
            dst.copy_to_host(&mut got).expect("d2h");

            let after = pool.lock().unwrap().stats();
            assert_eq!(after.misses - before.misses, 1, "misses");
            assert_eq!(after.waves - before.waves, 1, "waves");
            assert_eq!((sync.d2h, sync.h2d), (1, 1), "SyncCount");
            let routed: Vec<usize> = (0..8).collect();
            let remapped = pool.lock().unwrap().remap(phys, &routed);
            assert!(routed.iter().zip(&remapped).filter(|(e, s)| **s != **e as i32).count() >= 4, "slot ids {remapped:?}");

            // Reference: a resident plane of the 9 experts addressed by expert id.
            let planes: Vec<(DeviceBuffer<u8>, Option<DeviceBuffer<f32>>)> = (0..2)
                .map(|p| (up(gpu, &mats[p]), fp4.then(|| up(gpu, &(0..BACKED).map(|e| 0.5 + 0.1 * e as f32).collect::<Vec<f32>>()))))
                .collect();
            let ex = |p: usize| ExpertPlane {
                weight_base: planes[p].0.as_ptr(),
                expert_stride: mat[p] as i64,
                n_experts: BACKED as i32,
                scale: planes[p].1.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
            };
            let (ridx, rw) = (gpu.alloc::<i32>(8).unwrap(), gpu.alloc::<f32>(8).unwrap());
            let (gu, act, dn) = (gpu.alloc::<f32>(8 * 2 * INTER).unwrap(), gpu.alloc::<f32>(8 * INTER).unwrap(), gpu.alloc::<f32>(8 * HIDDEN).unwrap());
            let rdst = gpu.alloc::<f32>(HIDDEN).unwrap();
            unsafe {
                route(d_logits.as_ptr(), d_bias.as_ptr(), ridx.as_mut_ptr(), rw.as_mut_ptr(), 1).expect("ref route");
                experts_decode(phys, &ex(0), &ex(1), ridx.as_ptr(), normed.as_ptr(), gu.as_mut_ptr(), act.as_mut_ptr(), dn.as_mut_ptr(), 1).expect("ref experts");
                combine_decode(dn.as_ptr(), rw.as_ptr(), std::ptr::null(), rdst.as_mut_ptr(), std::ptr::null_mut(), 1).expect("ref combine");
            }
            let mut want = vec![0f32; HIDDEN];
            rdst.copy_to_host(&mut want).expect("d2h");
            assert!(got.iter().all(|v| v.is_finite()), "non-finite output");
            let d = maxabs(&got, &want);
            assert!(d <= 1e-6, "pool call vs reference max abs {d}");

            // Control: expert ids passed as slot ids read the wrong planes.
            let cdst = gpu.alloc::<f32>(HIDDEN).unwrap();
            {
                let p = pool.lock().unwrap();
                let pl = |i: usize| ExpertPlane {
                    weight_base: p.plane_base(phys, i).unwrap() as *const u8,
                    expert_stride: p.plane_stride(phys, i).unwrap() as i64,
                    n_experts: 9,
                    scale: p.slot_scale(phys, i).unwrap(),
                };
                unsafe {
                    experts_decode(phys, &pl(PLANE_GATE_UP), &pl(PLANE_DOWN), scratch.idx.as_ptr(), normed.as_ptr(), gu.as_mut_ptr(), act.as_mut_ptr(), dn.as_mut_ptr(), 1).expect("ctl experts");
                    combine_decode(dn.as_ptr(), scratch.w.as_ptr(), std::ptr::null(), cdst.as_mut_ptr(), std::ptr::null_mut(), 1).expect("ctl combine");
                }
            }
            let mut ctl = vec![0f32; HIDDEN];
            cdst.copy_to_host(&mut ctl).expect("d2h");
            let c0 = ctl.iter().fold(0f32, |a, v| a.max(v.abs()));
            let cd = maxabs(&ctl, &want);
            assert!(c0 > 1e-2, "control output is ~zero ({c0}): check is vacuous");
            assert!(cd > 1e-3, "control equals reference ({cd}): check is vacuous");
            eprintln!("phys {phys}: pool-vs-ref {d:e}, control diff {cd:e}, max|out| {c0:e}");
        }

        /// U3 setup: the same 9-slot synthetic pool as `run_cell`, but with a pair cap of 16 and a
        /// scratch of `max_m` 2, so a 2-row decode-rows call fits the buffers. m = 2 with disjoint
        /// top-8 sets (16 distinct ids > 9 slots, 2 waves) must return `Ok(false)` untouched.
        pub(super) fn run_fallback(gpu: &GpuDevice, phys: usize) {
            let mut seed = 0x0bad_cafe_1234_5678u64 ^ phys as u64;
            let (_, _, fp4) = expert_dtypes(phys);
            let mat = if fp4 { [2_985_984usize, 1_492_992] } else { [3_649_536usize, 2_820_096] };
            let mats = [plane_bytes(phys, 0, mat[0], &mut seed), plane_bytes(phys, 1, mat[1], &mut seed)];
            let host = Arc::new(SynthHost { phys, mats: [mats[0].clone(), mats[1].clone()], mat, scaled: fp4 });
            let pool = Inkling2SlotPool::new(host, Box::new(Inkling2SlotBackend), phys + 1, 9, u64::MAX, 16).expect("pool");
            let pool = Mutex::new(pool);

            let x: Vec<f32> = (0..2 * HIDDEN).map(|_| (xs(&mut seed) as f32 / 255.0) * 2.0 - 1.0).collect();
            let mut logits = vec![-2.0f32; 2 * N_EXPERT];
            for r in 0..2 {
                for k in 0..8 {
                    logits[r * N_EXPERT + r * 8 + k] = 2.0 - 0.1 * k as f32;
                }
            }
            let (normed, d_logits, d_bias) = (up(gpu, &x), up(gpu, &logits), up(gpu, &vec![0f32; N_EXPERT]));
            let mut scratch = MoeScratch::alloc(gpu, 2).expect("scratch");
            let (c32, c16) = (f32::from_bits(0x7fc0_dead), 0xbeefu16);
            let dst = up(gpu, &vec![c32; 2 * HIDDEN]);
            let dst_bf16 = up(gpu, &vec![c16; 2 * HIDDEN]);
            let mut sync = SyncCount::default();
            let ok = unsafe {
                call_decode_rows(phys, normed.as_ptr(), d_logits.as_ptr(), d_bias.as_ptr(), 2, std::ptr::null(), dst.as_mut_ptr(),
                    dst_bf16.as_mut_ptr(), &mut scratch, &pool, &mut sync).expect("call_decode_rows")
            };
            assert!(!ok, "two disjoint top-8 sets over 9 slots must fall back");
            let (mut g32, mut g16) = (vec![0f32; 2 * HIDDEN], vec![0u16; 2 * HIDDEN]);
            dst.copy_to_host(&mut g32).expect("d2h");
            dst_bf16.copy_to_host(&mut g16).expect("d2h");
            assert!(g32.iter().all(|v| v.to_bits() == c32.to_bits()), "dst written on the fallback path");
            assert!(g16.iter().all(|&v| v == c16), "dst_bf16 written on the fallback path");
            assert_eq!((sync.d2h, sync.h2d), (1, 0), "SyncCount on fallback");

            // Caller-side fallback vs separate per-row reference calls.
            let (f32d, f16d) = (gpu.alloc::<f32>(2 * HIDDEN).unwrap(), gpu.alloc::<u16>(2 * HIDDEN).unwrap());
            let (r32d, r16d) = (gpu.alloc::<f32>(2 * HIDDEN).unwrap(), gpu.alloc::<u16>(2 * HIDDEN).unwrap());
            for r in 0..2 {
                unsafe {
                    call_with_pool(phys, normed.as_ptr().add(r * HIDDEN), d_logits.as_ptr().add(r * N_EXPERT), d_bias.as_ptr(), 1,
                        std::ptr::null(), f32d.as_mut_ptr().add(r * HIDDEN), f16d.as_mut_ptr().add(r * HIDDEN), &mut scratch, &pool, &mut sync)
                        .expect("fallback row");
                }
            }
            for r in 0..2 {
                let mut s2 = SyncCount::default();
                unsafe {
                    call_with_pool(phys, normed.as_ptr().add(r * HIDDEN), d_logits.as_ptr().add(r * N_EXPERT), d_bias.as_ptr(), 1,
                        std::ptr::null(), r32d.as_mut_ptr().add(r * HIDDEN), r16d.as_mut_ptr().add(r * HIDDEN), &mut scratch, &pool, &mut s2)
                        .expect("reference row");
                }
            }
            let (mut a32, mut a16, mut b32, mut b16) = (vec![0f32; 2 * HIDDEN], vec![0u16; 2 * HIDDEN], vec![0f32; 2 * HIDDEN], vec![0u16; 2 * HIDDEN]);
            f32d.copy_to_host(&mut a32).unwrap();
            f16d.copy_to_host(&mut a16).unwrap();
            r32d.copy_to_host(&mut b32).unwrap();
            r16d.copy_to_host(&mut b16).unwrap();
            assert!(a32.iter().all(|v| v.is_finite() && *v != c32), "fallback output not written");
            assert!(a32.iter().zip(&b32).all(|(x, y)| x.to_bits() == y.to_bits()), "fallback f32 rows differ from reference");
            assert_eq!(a16, b16, "fallback bf16 rows differ from reference");
        }
    }

    #[cfg(feature = "sycl")]
    #[laiath_test_macros::laiath_test(
        wl="WL-04", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn moe_call_with_pool_matches_host_combine() {
        let gpu = match laiath_kernels::gpu::GpuDevice::init() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("SKIP: no sycl device: {e:?}");
                return;
            }
        };
        pool_call::run_cell(&gpu, 3); // cell A: NVFP4 with per-expert scale
        pool_call::run_cell(&gpu, 20); // cell B: Q5_K / Q8_0, null scale
    }

    #[cfg(feature = "sycl")]
    #[laiath_test_macros::laiath_test(
        wl="WL-04", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn moe_decode_rows_fallback_bitwise() {
        let gpu = match laiath_kernels::gpu::GpuDevice::init() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("SKIP: no sycl device: {e:?}");
                return;
            }
        };
        pool_call::run_fallback(&gpu, 3); // NVFP4 with per-expert scale
        pool_call::run_fallback(&gpu, 20); // Q5_K / Q8_0, null scale
        println!("MOE-ROWS-FALLBACK ok=1");
    }

    // U2 helpers: copies of the private helpers of the prefill.rs test module (`gguf_path`,
    // `MAX_CTX`, prefill.rs:1239-1244); keep them in step with those.
    #[cfg(feature = "sycl")]
    fn gguf_path() -> std::path::PathBuf {
        std::env::var_os("INKLING2_GGUF").map(std::path::PathBuf::from).unwrap_or_else(|| {
            laiath_test_meta::model_path("Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_M.gguf")
        })
    }
    #[cfg(feature = "sycl")]
    const MAX_CTX: usize = 2048;
    /// Largest row count of the decode-rows test; the pool must hold `N_USED * ROWS_MAX_M` slots per
    /// layer so every m-row call is one wave.
    #[cfg(feature = "sycl")]
    const ROWS_MAX_M: usize = 4;
    /// Expert budget of the decode-rows test: `Auto` when the TTM limit is readable (Linux), else a
    /// forced budget. Unlike prefill.rs (2 GiB, 18 slots per layer on Inkling-2-Mini), this test needs
    /// `N_USED * ROWS_MAX_M` = 32 distinct experts in one wave: 32 slots are about 3.44 GiB over the 24
    /// MoE layers (about 110 MiB per slot), so 4 GiB gives 37 slots.
    #[cfg(feature = "sycl")]
    fn rows_knob() -> crate::model::inkling2_slot_pool::ResidentKnob {
        use crate::model::inkling2_slot_pool::ResidentKnob;
        if crate::model::expert_tiers::read_ttm_limit_bytes().is_some() {
            ResidentKnob::Auto
        } else {
            ResidentKnob::Gib(4.0)
        }
    }

    #[cfg(feature = "sycl")]
    #[laiath_test_macros::laiath_test(
        wl="WL-04", suite="CI", tier="T2", status="ignored", needs_gpu="inference",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore = "needs Inkling-2 weights; too slow for the CI Kernel ULT stage; run with --ignored"]
    fn moe_decode_rows_match_m1_bitwise_real_gguf() {
        use crate::model::arch::inkling2_loop::weights::init_inkling2_pool;
        use crate::model::gguf::GgufFile;
        use crate::model::weights::ModelWeights;
        use laiath_kernels::gpu::GpuDevice;
        use laiath_kernels::elementwise_q4_0 as ew;

        let path = gguf_path();
        if !path.exists() {
            eprintln!("SKIP: inkling2 gguf not found: {}", path.display());
            return;
        }
        let gpu = match GpuDevice::init() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("SKIP: no sycl device: {e:?}");
                return;
            }
        };
        let gguf = GgufFile::open(&path).expect("open gguf");
        let mut weights = ModelWeights::load(&gguf, &gpu).expect("load");
        weights.convert_layers_q8_to_soa(&gpu).expect("q8 soa");
        init_inkling2_pool(&weights, MAX_CTX, 512, rows_knob(), 512 << 20, 0, 0).expect("pool");
        let g = weights.inkling2.as_ref().expect("inkling2 globals");
        let pool = g.pool.get().expect("expert pool initialised");

        let n_layers = weights.layers.len();
        let layers = [0usize, n_layers / 2, n_layers - 1];
        for &phys in &layers {
            let n_slots = pool.lock().expect("pool lock").n_slots(phys).expect("n_slots");
            assert!(
                n_slots >= N_USED * ROWS_MAX_M,
                "layer {phys}: pool has {n_slots} slots, the m={ROWS_MAX_M} decode-rows call needs {} (rows_knob too small)",
                N_USED * ROWS_MAX_M
            );
        }
        let mut scratch = MoeScratch::alloc(&gpu, ROWS_MAX_M).expect("scratch");
        let mut seed = 0x5eed_0001_0203_0405u64;
        let (mut rows_equal, mut of) = (0usize, 0usize);
        for &phys in &layers {
            let lw = &weights.layers[phys];
            for m in 2..=ROWS_MAX_M {
                // m DISTINCT seeded rows.
                let x: Vec<f32> = (0..m * HIDDEN)
                    .map(|_| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        ((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
                    })
                    .collect();
                let normed = gpu.alloc::<f32>(m * HIDDEN).expect("alloc");
                normed.copy_from_host(&x).expect("h2d");
                let rl = gpu.alloc::<f32>(m * N_EXPERT).expect("alloc");
                for i in 0..m {
                    let rc = unsafe {
                        ew::laiath_matvec_f32(lw.moe.gate_inp.as_ptr(), normed.as_ptr().add(i * HIDDEN), rl.as_mut_ptr().add(i * N_EXPERT), N_EXPERT as i32, HIDDEN as i32)
                    };
                    assert_eq!(rc, 0, "router matvec");
                }
                let eb = lw.moe.exp_probs_b.as_ref().map(|d| d.as_ptr()).unwrap_or(std::ptr::null());
                let (r32, r16) = (gpu.alloc::<f32>(m * HIDDEN).expect("alloc"), gpu.alloc::<u16>(m * HIDDEN).expect("alloc"));
                let mut sync = SyncCount::default();
                for i in 0..m {
                    unsafe {
                        call_with_pool(phys, normed.as_ptr().add(i * HIDDEN), rl.as_ptr().add(i * N_EXPERT), eb, 1, std::ptr::null(),
                            r32.as_mut_ptr().add(i * HIDDEN), r16.as_mut_ptr().add(i * HIDDEN), &mut scratch, pool, &mut sync)
                            .expect("m=1 reference");
                    }
                }
                let (d32, d16) = (gpu.alloc::<f32>(m * HIDDEN).expect("alloc"), gpu.alloc::<u16>(m * HIDDEN).expect("alloc"));
                let d2h0 = sync.d2h;
                let ok = unsafe {
                    call_decode_rows(phys, normed.as_ptr(), rl.as_ptr(), eb, m, std::ptr::null(), d32.as_mut_ptr(), d16.as_mut_ptr(), &mut scratch, pool, &mut sync)
                        .expect("call_decode_rows")
                };
                assert!(ok, "layer {phys} m {m}: decode-rows call fell back (needs one wave)");
                assert_eq!(sync.d2h - d2h0, 1, "layer {phys} m {m}: one routed-id D2H for the m-row call");
                let (mut a32, mut a16, mut b32, mut b16) = (vec![0f32; m * HIDDEN], vec![0u16; m * HIDDEN], vec![0f32; m * HIDDEN], vec![0u16; m * HIDDEN]);
                d32.copy_to_host(&mut a32).unwrap();
                d16.copy_to_host(&mut a16).unwrap();
                r32.copy_to_host(&mut b32).unwrap();
                r16.copy_to_host(&mut b16).unwrap();
                assert!(b32.iter().all(|v| v.is_finite()), "layer {phys} m {m}: reference non-finite");
                for i in 0..m {
                    let r = i * HIDDEN..(i + 1) * HIDDEN;
                    of += 1;
                    let f_eq = a32[r.clone()].iter().zip(&b32[r.clone()]).all(|(x, y)| x.to_bits() == y.to_bits());
                    if f_eq && a16[r.clone()] == b16[r] {
                        rows_equal += 1;
                    }
                }
            }
        }
        assert!(of > 0, "no rows compared");
        assert_eq!(rows_equal, of, "decode-rows output differs from per-row m=1 output");
        println!("MOE-ROWS-BITWISE layers=3 m=2..4 rows_equal={rows_equal} of={of}");
    }
}
