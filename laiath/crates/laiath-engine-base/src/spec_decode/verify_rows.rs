// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Host access to the rows a multi-row verify left in `GpuSessionCache::verify_logits_batch` (row `i` predicts the
//! token after the first `i` drafts): a raw copy for the sampled accept, and the logprobs of greedy rows. The row
//! guard and the source choice are pure host logic; everything that touches the device needs `sycl`.
//!
//! Reuse before new: the single-session DSpine logprobs block (`spec_decode/dspine.rs`) runs the same kernel and the
//! same copies, but it is not called: it is private to DSpine's GPU round, writes into DSpine's round scratch, and its
//! single-session verify step has no production caller. The DSpine blocks stay as they are.

use anyhow::{bail, Result};

/// Refuses a read of rows `[row0, row0 + m)` unless the last writer of the verify-logits buffer reported them
/// (`written` = `GpuSessionCache::verify_rows_m`). A verify that leaves no rows must not hand out stale ones.
pub fn check_rows_written(written: Option<usize>, row0: usize, m: usize) -> Result<()> {
    match written {
        Some(rows) if rows >= row0 + m => Ok(()),
        _ => bail!("verify rows [{row0}, {}) were not written by the last verify (rows written: {written:?})", row0 + m),
    }
}

/// Refuses rows `[row0, row0 + m)` of a host copy that holds `rows` rows; an empty read is refused too.
pub fn check_rows_in(row0: usize, m: usize, rows: usize) -> Result<()> {
    if m == 0 || row0.checked_add(m).is_none_or(|end| end > rows) {
        bail!("verify rows: {m} rows at row {row0} are not within the {rows} host rows");
    }
    Ok(())
}

/// The logprob entries of one DFlash2 round's emit window. `entries[k]` belongs to output index
/// `start_of_round + 1 + k`; `window` is the range of output indices emitted, so a window cut by a stop or the length
/// cap takes the first entries of the round. Empty when the window is empty or there are no entries.
pub fn df2_round_entries<T>(window: std::ops::Range<usize>, start_of_round: usize, entries: &[T]) -> &[T] {
    let lo = window.start.saturating_sub(start_of_round + 1).min(entries.len());
    let hi = lo.saturating_add(window.len()).min(entries.len());
    &entries[lo..hi]
}

/// The verify logits of one call.
#[cfg(feature = "sycl")]
pub enum RowsSrc<'a> {
    /// A session cache's `verify_logits_batch`, behind the rows-written guard.
    Cache(&'a crate::model::session_cache::GpuSessionCache),
    /// Host rows, row-major: `len / vocab` rows.
    Host(&'a [f32]),
}

#[cfg(feature = "sycl")]
impl RowsSrc<'_> {
    fn check_host(rows: &[f32], row0: usize, m: usize, vocab: usize) -> Result<()> {
        check_rows_in(row0, m, rows.len().checked_div(vocab).unwrap_or(0))
    }

    /// Copy of rows `[row0, row0 + m)` into `out` (resized to `m * vocab`).
    fn to_host(&self, row0: usize, m: usize, vocab: usize, out: &mut Vec<f32>) -> Result<()> {
        match *self {
            RowsSrc::Cache(cache) => verify_rows_to_host(cache, row0, m, vocab, out),
            RowsSrc::Host(rows) => {
                Self::check_host(rows, row0, m, vocab)?;
                out.clear();
                out.extend_from_slice(&rows[row0 * vocab..(row0 + m) * vocab]);
                Ok(())
            }
        }
    }
}

/// The uniforms of `m` draws from a request's RNG and the RNG state after each draw. A seeded request
/// (`*rng != 0`) takes `xorshift64_f32` steps, as the host sampler does once per drawn token; an unseeded one takes
/// them from a thread RNG and `states` is empty.
pub fn draw_uniforms(rng: u64, m: usize) -> (Vec<f32>, Vec<u64>) {
    if rng != 0 {
        let mut s = rng;
        let mut states = Vec::with_capacity(m);
        let rand = (0..m)
            .map(|_| {
                let (next, r) = laiath_sampling::xorshift64_f32(s);
                s = next;
                states.push(s);
                r
            })
            .collect();
        return (rand, states);
    }
    thread_local! {
        static STATE: std::cell::Cell<u64> = std::cell::Cell::new(
            (std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos() as u64)
                | 1,
        );
    }
    let rand = STATE.with(|st| {
        (0..m)
            .map(|_| {
                let (next, r) = laiath_sampling::xorshift64_f32(st.get());
                st.set(next);
                r
            })
            .collect()
    });
    (rand, Vec::new())
}

/// The edits the host accept applies to row `i` of a sampled round, as `(id, sub)` pairs sorted by id: `sub` =
/// `f32::INFINITY` for an id of the row's stop mask `masked[i]` (the logit becomes `-inf`), else the penalty the host
/// subtracts (`presence + frequency * count` over `history ++ drafts[..i]`, the tokens drawn before the row).
/// Ids at or past `vocab` are dropped, as the host ignores them.
pub fn sampled_row_edits(
    params: &laiath_sampling::SamplingParams,
    history: &[u32],
    drafts: &[u32],
    masked: &[Vec<u32>],
    vocab: usize,
) -> Vec<Vec<(u32, f32)>> {
    use std::collections::BTreeMap;
    let penalties = !params.penalties_are_noop();
    let mut counts: BTreeMap<u32, u32> = BTreeMap::new();
    if penalties {
        for &t in history {
            *counts.entry(t).or_insert(0) += 1;
        }
    }
    let mut out = Vec::with_capacity(masked.len());
    for (i, mask) in masked.iter().enumerate() {
        if penalties && i > 0 {
            *counts.entry(drafts[i - 1]).or_insert(0) += 1;
        }
        let mut row: BTreeMap<u32, f32> = counts
            .iter()
            .map(|(&id, &c)| (id, params.presence_penalty + params.frequency_penalty * (c as f32)))
            .collect();
        for &id in mask {
            row.insert(id, f32::INFINITY);
        }
        out.push(row.into_iter().filter(|&(id, _)| (id as usize) < vocab).collect());
    }
    out
}

/// The accept of a sampled round from its per-row draws: the drafts the draws reproduce and the bonus.
pub fn accept_draws(draws: &[u32], drafts: &[u32]) -> (usize, u32) {
    let accepted = draws.iter().zip(drafts).take_while(|(d, t)| d == t).count();
    (accepted, draws[accepted])
}

/// Sampled round of one session over rows `[row0, row0 + drafts.len() + 1)`: the accepted draft count, the bonus
/// token and one entry per drawn token (empty without logprobs). `history` is the generated ids before row `row0`.
/// The draws run on the device ([`sampled_rows_device`]); host rows are uploaded first.
#[cfg(feature = "sycl")]
pub fn sampled_round(
    gpu: &laiath_kernels::gpu::GpuDevice,
    src: &RowsSrc,
    row0: usize,
    vocab: usize,
    drafts: &[u32],
    samp: &mut crate::spec_decode::dspark::DSparkSampling,
    history: &[u32],
) -> Result<(usize, u32, Vec<Option<laiath_sampling::RowLogprobs>>)> {
    let m = drafts.len() + 1;
    match *src {
        RowsSrc::Cache(cache) => {
            let logits = written_logits(cache, row0, m, vocab)?;
            // SAFETY: `written_logits` checked that the buffer holds rows [row0, row0 + m) of `vocab` values.
            let rows = unsafe { logits.as_ptr().add(row0 * vocab) };
            sampled_rows_device(gpu, rows, vocab, drafts, samp, history)
        }
        RowsSrc::Host(rows) => {
            RowsSrc::check_host(rows, row0, m, vocab)?;
            let dev = upload_rows(gpu, &rows[row0 * vocab..(row0 + m) * vocab])?;
            sampled_rows_device(gpu, dev.as_ptr(), vocab, drafts, samp, history)
        }
    }
}

/// A device copy of host rows.
#[cfg(feature = "sycl")]
pub fn upload_rows(gpu: &laiath_kernels::gpu::GpuDevice, rows: &[f32]) -> Result<laiath_kernels::gpu::DeviceBuffer<f32>> {
    let dev = gpu.alloc::<f32>(rows.len())?;
    dev.copy_from_host(rows).map_err(|e| anyhow::anyhow!("sampled rows H2D: {e:?}"))?;
    Ok(dev)
}

/// [`sampled_round`] drawn on the host (`laiath_sampling::sampled_accept`), for a caller without a device handle.
#[cfg(feature = "sycl")]
pub fn sampled_round_host(
    src: &RowsSrc,
    row0: usize,
    vocab: usize,
    drafts: &[u32],
    samp: &mut crate::spec_decode::dspark::DSparkSampling,
    history: &[u32],
) -> Result<(usize, u32, Vec<Option<laiath_sampling::RowLogprobs>>)> {
    let Some(params) = samp.params else {
        bail!("sampled round: the request is greedy");
    };
    let mut rows_host = Vec::new();
    src.to_host(row0, drafts.len() + 1, vocab, &mut rows_host)?;
    let stop_mask = &samp.stop_mask;
    let run = laiath_sampling::sampled_accept(
        &mut rows_host, vocab, drafts, &params, history, &mut samp.rng, samp.logprobs,
        &mut |i, row| crate::model::eos_mask::apply_stop_mask(row, &stop_mask.ids(history.len() + i)),
    );
    let Some((accept_len, bonus)) = run.accepted_bonus() else {
        bail!("sampled round: the run has no bonus (accepted {})", run.accepted);
    };
    Ok((accept_len, bonus, run.logprobs.into_iter().map(Some).collect()))
}

/// Sampled round over `drafts.len() + 1` device rows of `vocab` logits at `rows`, row `i` predicting the token after
/// `drafts[..i]`: each row is drawn as the AR sampler draws it (stop mask of its position, penalties over `history`
/// and the drafts before it, temperature, top-k, top-p, one uniform), on the device over the whole vocabulary
/// (`laiath_sample_rows`), and the round keeps the drafts up to the first draw that differs, plus that draw. A
/// seeded request advances its RNG once per kept token, as the host accept does. Logprobs (`samp.logprobs`) are
/// taken from the edited rows (`laiath_logprobs_topk_rows`), as the host takes them from the masked, penalised row.
#[cfg(feature = "sycl")]
pub fn sampled_rows_device(
    gpu: &laiath_kernels::gpu::GpuDevice,
    rows: *const f32,
    vocab: usize,
    drafts: &[u32],
    samp: &mut crate::spec_decode::dspark::DSparkSampling,
    history: &[u32],
) -> Result<(usize, u32, Vec<Option<laiath_sampling::RowLogprobs>>)> {
    let Some(params) = samp.params else {
        bail!("sampled round: the request is greedy");
    };
    let masked: Vec<Vec<u32>> = (0..=drafts.len()).map(|i| samp.stop_mask.ids(history.len() + i)).collect();
    let (accepted, bonus, entries) =
        sampled_draw_device(gpu, rows, vocab, drafts, &params, &mut samp.rng, samp.logprobs, history, &masked)?;
    Ok((accepted, bonus, entries.into_iter().map(Some).collect()))
}

/// [`sampled_rows_device`] with the request state given by parts: `rng` the request's xorshift state (0 =
/// unseeded), `logprobs` the top-k of the entries (`None`: no entries), `masked[i]` the stop mask of row `i`.
/// Returns the accepted draft count, the bonus and one entry per kept token (empty without logprobs).
/// Device buffers of [`sampled_draw_device`], grown on demand and kept for the life of the process (never freed, so
/// no free runs after the device is torn down). The draws run on the engine's one in-order queue; the lock covers a
/// call from start to the last read back.
#[cfg(feature = "sycl")]
struct DrawBufs {
    params: Option<laiath_kernels::gpu::DeviceBuffer<u32>>,
    out: Option<laiath_kernels::gpu::DeviceBuffer<u32>>,
    scratch: Option<laiath_kernels::gpu::DeviceBuffer<u8>>,
    work: Option<laiath_kernels::gpu::DeviceBuffer<f32>>,
    lse: Option<laiath_kernels::gpu::DeviceBuffer<f32>>,
    ids: Option<laiath_kernels::gpu::DeviceBuffer<i32>>,
    vals: Option<laiath_kernels::gpu::DeviceBuffer<f32>>,
}

#[cfg(feature = "sycl")]
static DRAW_BUFS: std::sync::Mutex<DrawBufs> = std::sync::Mutex::new(DrawBufs {
    params: None,
    out: None,
    scratch: None,
    work: None,
    lse: None,
    ids: None,
    vals: None,
});

/// `slot`'s buffer, replaced by a new one of `n` elements when it holds fewer.
#[cfg(feature = "sycl")]
fn grow<'a, T: Copy>(
    gpu: &laiath_kernels::gpu::GpuDevice,
    slot: &'a mut Option<laiath_kernels::gpu::DeviceBuffer<T>>,
    n: usize,
) -> Result<&'a laiath_kernels::gpu::DeviceBuffer<T>> {
    if slot.as_ref().is_none_or(|b| b.len() < n) {
        *slot = None;
        *slot = Some(gpu.alloc::<T>(n.max(1))?);
    }
    Ok(slot.as_ref().expect("set above"))
}

#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub fn sampled_draw_device(
    gpu: &laiath_kernels::gpu::GpuDevice,
    rows: *const f32,
    vocab: usize,
    drafts: &[u32],
    params: &laiath_sampling::SamplingParams,
    rng: &mut u64,
    logprobs: Option<usize>,
    history: &[u32],
    masked: &[Vec<u32>],
) -> Result<(usize, u32, Vec<laiath_sampling::RowLogprobs>)> {
    const TOPK: usize = crate::model::forward_result::MAX_TOP_LOGPROBS_K;
    if !(params.temperature > 0.0) || vocab == 0 || vocab > i32::MAX as usize {
        bail!("sampled round: temperature {} over {vocab} logits has no device draw", params.temperature);
    }
    let m = drafts.len() + 1;
    if masked.len() != m {
        bail!("sampled round: {m} rows, {} stop masks", masked.len());
    }
    let (rand, states) = draw_uniforms(*rng, m);
    let edits = sampled_row_edits(params, history, drafts, masked, vocab);
    let words = laiath_kernels::elementwise_q4_0::sample_rows_params(&rand, &edits);
    // The device buffers live across calls (`DRAW_BUFS`): an allocation and its free cost about 3 ms per round,
    // ten times the draw itself.
    let mut bufs = DRAW_BUFS.lock().unwrap_or_else(|e| e.into_inner());
    let bufs = &mut *bufs;
    // Rounded up: with penalties the words grow with the history, and an exact size would reallocate every round.
    let params_dev = grow(gpu, &mut bufs.params, words.len().next_power_of_two())?;
    params_dev.copy_from_host(&words).map_err(|e| anyhow::anyhow!("sampled rows params H2D: {e:?}"))?;
    // Without edits the kernel reads the rows in place and the logprobs read them too; with edits both read the
    // edited copy in `bufs.work`.
    let work: *const f32 = if edits.iter().all(Vec::is_empty) { rows } else { grow(gpu, &mut bufs.work, m * vocab)?.as_ptr() };
    let out_dev = grow(gpu, &mut bufs.out, 2 * m)?;
    let scratch = grow(
        gpu,
        &mut bufs.scratch,
        laiath_kernels::elementwise_q4_0::laiath_sample_rows_scratch_bytes(vocab as i32, m as i32),
    )?;
    // top_k past i32 keeps the whole row, as any top_k >= vocab does.
    let top_k = i32::try_from(params.top_k).unwrap_or(0);
    // SAFETY: `rows` holds m rows of `vocab` values on the device; `work` is either those rows (no edits: the kernel
    // then writes nothing there) or `bufs.work` of at least that size; `params_dev`, `out_dev` and `scratch` hold at
    // least what the kernel reads and writes.
    let rc = unsafe {
        laiath_kernels::elementwise_q4_0::laiath_sample_rows(
            rows, work as *mut f32, vocab as i32, m as i32, params_dev.as_ptr(),
            1.0 / params.temperature, params.top_p, top_k, out_dev.as_mut_ptr(), scratch.as_mut_ptr(),
        )
    };
    if rc != 0 {
        bail!("sampled draw over the verify rows failed (rc={rc})");
    }
    if logprobs.is_some() {
        let lse = grow(gpu, &mut bufs.lse, m)?.as_mut_ptr();
        let ids = grow(gpu, &mut bufs.ids, m * TOPK)?.as_mut_ptr();
        let vals = grow(gpu, &mut bufs.vals, m * TOPK)?.as_mut_ptr();
        // SAFETY: `work` holds the m edited rows; the outputs hold at least m rows of TOPK.
        let rc = unsafe {
            laiath_kernels::elementwise_q4_0::laiath_logprobs_topk_rows(
                work, vocab as i32, 0, 0, TOPK as i32, lse, ids, vals, m as i32,
            )
        };
        if rc != 0 {
            bail!("logprobs top-k over the sampled rows failed (rc={rc})");
        }
    }
    let out_dev = bufs.out.as_ref().expect("grown above");
    let mut out = vec![0u32; 2 * m];
    out_dev.copy_to_host(&mut out).map_err(|e| anyhow::anyhow!("sampled draws D2H: {e:?}"))?;
    let draws: Vec<u32> = out.chunks_exact(2).map(|w| w[0]).collect();
    let (accepted, bonus) = accept_draws(&draws, drafts);
    if let Some(&s) = states.get(accepted) {
        *rng = s;
    }
    let entries = match (bufs.lse.as_ref(), bufs.ids.as_ref(), bufs.vals.as_ref(), logprobs) {
        (Some(lse_dev), Some(ids_dev), Some(vals_dev), Some(k)) => {
            let mut lse = vec![0f32; m];
            let mut ids = vec![0i32; m * TOPK];
            let mut vals = vec![0f32; m * TOPK];
            lse_dev.copy_to_host(&mut lse).map_err(|e| anyhow::anyhow!("sampled rows lse D2H: {e:?}"))?;
            ids_dev.copy_to_host(&mut ids).map_err(|e| anyhow::anyhow!("sampled rows ids D2H: {e:?}"))?;
            vals_dev.copy_to_host(&mut vals).map_err(|e| anyhow::anyhow!("sampled rows logits D2H: {e:?}"))?;
            (0..=accepted)
                .map(|i| {
                    let chosen = f32::from_bits(out[2 * i + 1]);
                    laiath_sampling::RowLogprobs {
                        chosen_logprob: chosen - lse[i],
                        // Masked (-inf) entries are not alternatives, as on the AR path.
                        top: ids[i * TOPK..(i + 1) * TOPK]
                            .iter()
                            .zip(&vals[i * TOPK..(i + 1) * TOPK])
                            .take(k.min(TOPK))
                            .map(|(&id, &v)| (id as u32, v - lse[i]))
                            .filter(|&(_, lp)| lp.is_finite())
                            .collect(),
                    }
                })
                .collect()
        }
        _ => Vec::new(),
    };
    Ok((accepted, bonus, entries))
}

/// Entries of the greedy tokens `kept[i]` of rows `row0 + i`, under the AR stop mask of each position
/// (`history_len` = tokens generated before row `row0`). Empty without logprobs; `gpu` is unused for host rows.
#[cfg(feature = "sycl")]
pub fn greedy_round_logprobs(
    gpu: &laiath_kernels::gpu::GpuDevice,
    src: &RowsSrc,
    row0: usize,
    vocab: usize,
    kept: &[u32],
    samp: &crate::spec_decode::dspark::DSparkSampling,
    history_len: usize,
) -> Result<Vec<Option<laiath_sampling::RowLogprobs>>> {
    let Some(top_k) = samp.logprobs else {
        return Ok(Vec::new());
    };
    if let RowsSrc::Host(rows) = *src {
        RowsSrc::check_host(rows, row0, kept.len(), vocab)?;
    }
    let masked: Vec<Vec<u32>> = (0..kept.len()).map(|i| samp.stop_mask.ids(history_len + i)).collect();
    greedy_src_logprobs(gpu, src, row0, kept.len(), vocab, kept, top_k, samp.stop_mask.eos, &masked)
}

/// Where the logprobs of one kept greedy row come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowSrc {
    /// The chosen token is a masked stop id: it ends the request and carries no logprob entry.
    NoEntry,
    /// The device kernel, whose one eos mask expresses the row's masked set.
    Device,
    /// The row is copied to the host and masked there.
    Host,
}

/// Source of one greedy row. `masked` is the AR stop mask of the row's position, `device_covers` is
/// `eos_mask::device_mask_covers(masked, eos_id)`. A greedy argmax is not masked, so it may be a masked stop id.
pub fn greedy_row_src(chosen: u32, masked: &[u32], device_covers: bool) -> RowSrc {
    if masked.contains(&chosen) {
        RowSrc::NoEntry
    } else if masked.is_empty() || device_covers {
        RowSrc::Device
    } else {
        RowSrc::Host
    }
}

/// The verify-logits buffer, once rows `[row0, row0 + m)` of width `vocab` are known to be in it.
#[cfg(feature = "sycl")]
pub fn written_logits(
    cache: &crate::model::session_cache::GpuSessionCache,
    row0: usize,
    m: usize,
    vocab: usize,
) -> Result<&laiath_kernels::gpu::DeviceBuffer<f32>> {
    check_rows_written(cache.verify_rows_m, row0, m)?;
    let Some(logits) = cache.verify_logits_batch.as_ref() else {
        bail!("verify_logits_batch is not allocated");
    };
    if logits.len() < (row0 + m) * vocab {
        bail!("verify_logits_batch holds {} values, rows [{row0}, {}) of {vocab} need more", logits.len(), row0 + m);
    }
    Ok(logits)
}

/// Copy of rows `[row0, row0 + m)` into `out` (resized to `m * vocab`).
#[cfg(feature = "sycl")]
pub fn verify_rows_to_host(
    cache: &crate::model::session_cache::GpuSessionCache,
    row0: usize,
    m: usize,
    vocab: usize,
    out: &mut Vec<f32>,
) -> Result<()> {
    let logits = written_logits(cache, row0, m, vocab)?;
    out.clear();
    out.resize(m * vocab, 0.0);
    if out.is_empty() {
        return Ok(());
    }
    // SAFETY: `written_logits` checked that the buffer covers the rows; `out` has exactly their size.
    let rc = unsafe {
        laiath_kernels::gpu::laiath_gpu_memcpy_d2h(
            out.as_mut_ptr() as *mut u8,
            logits.as_ptr().add(row0 * vocab) as *const u8,
            std::mem::size_of_val(out.as_slice()) as i64,
        )
    };
    if rc != 0 {
        bail!("verify rows D2H failed (rc={rc})");
    }
    Ok(())
}

/// Logprobs of the greedy tokens `chosen[i]` of rows `row0 + i`, computed on the device; `mask_eos[i]` removes
/// `eos_id` from row `i`'s softmax. A chosen token outside its row's top-20 is an `Err`, never a dropped entry.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub fn verify_rows_logprobs(
    gpu: &laiath_kernels::gpu::GpuDevice,
    cache: &crate::model::session_cache::GpuSessionCache,
    row0: usize,
    m: usize,
    vocab: usize,
    chosen: &[u32],
    k: usize,
    eos_id: u32,
    mask_eos: &[bool],
) -> Result<Vec<laiath_sampling::RowLogprobs>> {
    // The kernel's row width limit. It is always asked for this many: it writes nothing at k = 0, and the chosen
    // token must be found even when the request wants fewer alternatives.
    const TOPK: usize = crate::model::forward_result::MAX_TOP_LOGPROBS_K;
    if chosen.len() != m || mask_eos.len() != m {
        bail!("verify rows logprobs: {m} rows, {} chosen ids, {} mask flags", chosen.len(), mask_eos.len());
    }
    let logits = written_logits(cache, row0, m, vocab)?;
    if m == 0 {
        return Ok(Vec::new());
    }
    let lse_dev = gpu.alloc::<f32>(m)?;
    let ids_dev = gpu.alloc::<i32>(m * TOPK)?;
    let vals_dev = gpu.alloc::<f32>(m * TOPK)?;
    // One kernel call per run of equal mask flags.
    let mut r0 = 0;
    while r0 < m {
        let mask = mask_eos[r0];
        let r1 = r0 + mask_eos[r0..].iter().take_while(|&&f| f == mask).count();
        // SAFETY: the input rows are inside the verify-logits buffer and the outputs hold `m` rows.
        let rc = unsafe {
            laiath_kernels::elementwise_q4_0::laiath_logprobs_topk_rows(
                logits.as_ptr().add((row0 + r0) * vocab),
                vocab as i32,
                if mask { eos_id as i32 } else { 0 },
                i32::from(mask),
                TOPK as i32,
                lse_dev.as_mut_ptr().add(r0),
                ids_dev.as_mut_ptr().add(r0 * TOPK),
                vals_dev.as_mut_ptr().add(r0 * TOPK),
                (r1 - r0) as i32,
            )
        };
        if rc != 0 {
            bail!("logprobs top-k over verify rows failed (rc={rc})");
        }
        r0 = r1;
    }
    let mut lse = vec![0f32; m];
    let mut ids = vec![0i32; m * TOPK];
    let mut vals = vec![0f32; m * TOPK];
    lse_dev.copy_to_host(&mut lse).map_err(|e| anyhow::anyhow!("verify rows lse D2H: {e:?}"))?;
    ids_dev.copy_to_host(&mut ids).map_err(|e| anyhow::anyhow!("verify rows ids D2H: {e:?}"))?;
    vals_dev.copy_to_host(&mut vals).map_err(|e| anyhow::anyhow!("verify rows logits D2H: {e:?}"))?;
    let mut out = Vec::with_capacity(m);
    for (j, &tok) in chosen.iter().enumerate() {
        let row_ids = &ids[j * TOPK..(j + 1) * TOPK];
        let row_vals = &vals[j * TOPK..(j + 1) * TOPK];
        let Some(p) = row_ids.iter().position(|&id| id as u32 == tok) else {
            bail!("chosen token {tok} is not in the top-{TOPK} of verify row {}", row0 + j);
        };
        out.push(laiath_sampling::RowLogprobs {
            chosen_logprob: row_vals[p] - lse[j],
            // Masked (-inf) entries are not alternatives, as on the AR path.
            top: row_ids
                .iter()
                .zip(row_vals)
                .take(k.min(TOPK))
                .map(|(&id, &v)| (id as u32, v - lse[j]))
                .filter(|&(_, lp)| lp.is_finite())
                .collect(),
        });
    }
    Ok(out)
}

/// One entry per kept greedy row `row0 + i` (`None` where [`greedy_row_src`] gives no entry). `masked[i]` is the AR
/// stop mask of the row's position; a row the device's single eos mask cannot express is computed on the host.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub fn greedy_rows_logprobs(
    gpu: &laiath_kernels::gpu::GpuDevice,
    cache: &crate::model::session_cache::GpuSessionCache,
    row0: usize,
    m: usize,
    vocab: usize,
    chosen: &[u32],
    k: usize,
    eos_id: u32,
    masked: &[Vec<u32>],
) -> Result<Vec<Option<laiath_sampling::RowLogprobs>>> {
    greedy_src_logprobs(gpu, &RowsSrc::Cache(cache), row0, m, vocab, chosen, k, eos_id, masked)
}

/// [`greedy_rows_logprobs`] over either source; host rows are never computed on the device.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
fn greedy_src_logprobs(
    gpu: &laiath_kernels::gpu::GpuDevice,
    rows: &RowsSrc,
    row0: usize,
    m: usize,
    vocab: usize,
    chosen: &[u32],
    k: usize,
    eos_id: u32,
    masked: &[Vec<u32>],
) -> Result<Vec<Option<laiath_sampling::RowLogprobs>>> {
    use crate::model::eos_mask::{apply_stop_mask, device_mask_covers};
    const TOPK: usize = crate::model::forward_result::MAX_TOP_LOGPROBS_K;
    if chosen.len() != m || masked.len() != m {
        bail!("greedy rows logprobs: {m} rows, {} chosen ids, {} masked sets", chosen.len(), masked.len());
    }
    let src: Vec<RowSrc> = chosen
        .iter()
        .zip(masked)
        .map(|(&tok, set)| match (rows, greedy_row_src(tok, set, device_mask_covers(set, eos_id))) {
            (RowsSrc::Host(_), RowSrc::Device) => RowSrc::Host,
            (_, from) => from,
        })
        .collect();
    let mut out = vec![None; m];
    let mut row = Vec::new();
    let mut i = 0;
    while i < m {
        match src[i] {
            RowSrc::NoEntry => i += 1,
            RowSrc::Host => {
                rows.to_host(row0 + i, 1, vocab, &mut row)?;
                apply_stop_mask(&mut row, &masked[i]);
                let mut lp = laiath_sampling::row_logprobs(&row, chosen[i], TOPK);
                if !lp.top.iter().any(|&(id, _)| id == chosen[i]) {
                    bail!("chosen token {} is not in the top-{TOPK} of verify row {}", chosen[i], row0 + i);
                }
                lp.top.truncate(k);
                out[i] = Some(lp);
                i += 1;
            }
            RowSrc::Device => {
                let RowsSrc::Cache(cache) = *rows else {
                    bail!("host verify rows have no device logprobs");
                };
                let end = i + src[i..].iter().take_while(|&&s| s == RowSrc::Device).count();
                let mask_eos: Vec<bool> = masked[i..end].iter().map(|set| !set.is_empty()).collect();
                let lps = verify_rows_logprobs(
                    gpu, cache, row0 + i, end - i, vocab, &chosen[i..end], k, eos_id, &mask_eos,
                )?;
                for (slot, lp) in out[i..end].iter_mut().zip(lps) {
                    *slot = Some(lp);
                }
                i = end;
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use laiath_test_macros::laiath_test;

    #[laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn rows_written_guard_table() {
        // (written, row0, m, readable)
        let table = [
            (None, 0, 1, false),
            (None, 0, 0, false),
            (Some(4), 0, 4, true),
            (Some(8), 0, 4, true),
            (Some(8), 4, 4, true),
            (Some(3), 0, 4, false),
            (Some(7), 4, 4, false),
        ];
        for (written, row0, m, ok) in table {
            assert_eq!(check_rows_written(written, row0, m).is_ok(), ok, "written={written:?} row0={row0} m={m}");
        }
    }

    #[laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn check_rows_in_table() {
        // (row0, m, rows, ok)
        let table = [
            (0, 1, 1, true),
            (0, 4, 4, true),
            (4, 4, 8, true),
            (0, 5, 4, false),
            (4, 4, 7, false),
            (0, 1, 0, false),
            (0, 0, 4, false),
            (4, 0, 4, false),
            (usize::MAX, 1, 4, false),
        ];
        for (row0, m, rows, ok) in table {
            assert_eq!(check_rows_in(row0, m, rows).is_ok(), ok, "row0={row0} m={m} rows={rows}");
        }
    }

    #[laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn df2_round_entries_table() {
        let entries = [10, 11, 12, 13];
        // (window of output indices, start of the round, entries of the window)
        let table: [(std::ops::Range<usize>, usize, &[i32]); 6] = [
            (21..25, 20, &[10, 11, 12, 13]),
            (21..23, 20, &[10, 11]),
            (21..22, 20, &[10]),
            (21..21, 20, &[]),
            (21..20, 20, &[]),
            (21..30, 20, &[10, 11, 12, 13]),
        ];
        for (window, start, want) in table {
            assert_eq!(df2_round_entries(window.clone(), start, &entries), want, "window={window:?}");
        }
        assert!(df2_round_entries::<i32>(21..25, 20, &[]).is_empty());
    }

    /// The device draw's edits reproduce the host accept's row transform bit for bit (stop mask, then penalties over
    /// the history and the drafts before the row), and its uniforms and RNG states are the host's xorshift chain.
    #[laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn sampled_row_edits_match_host_transform() {
        const VOCAB: usize = 300;
        let base: Vec<f32> = (0..VOCAB).map(|i| ((i * 37 % 101) as f32) * 0.173 - 8.0).collect();
        let history = [5u32, 9, 5, 250, 5, 17, 9999];
        let drafts = [9u32, 42, 5, 17];
        let masked: Vec<Vec<u32>> = (0..=drafts.len()).map(|i| if i % 2 == 0 { vec![2, 42, 7777] } else { Vec::new() }).collect();
        for (presence, frequency) in [(0.0f32, 0.0f32), (0.4, 0.0), (0.0, 0.3), (1.1, -0.7)] {
            let p = laiath_sampling::SamplingParams { temperature: 0.8, top_p: 1.0, top_k: 0, presence_penalty: presence, frequency_penalty: frequency };
            let edits = sampled_row_edits(&p, &history, &drafts, &masked, VOCAB);
            assert_eq!(edits.len(), drafts.len() + 1);
            for (i, e) in edits.iter().enumerate() {
                let mut host = base.clone();
                crate::model::eos_mask::apply_stop_mask(&mut host, &masked[i]);
                if !p.penalties_are_noop() {
                    let seen: Vec<u32> = history.iter().chain(&drafts[..i]).copied().collect();
                    laiath_sampling::apply_penalties(&mut host, &seen, presence, frequency);
                }
                let mut dev = base.clone();
                for &(id, sub) in e {
                    let x = &mut dev[id as usize];
                    *x = if sub == f32::INFINITY { f32::NEG_INFINITY } else { *x - sub };
                }
                assert!(
                    host.iter().zip(&dev).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "row {i} presence {presence} frequency {frequency}"
                );
                assert!(e.windows(2).all(|w| w[0].0 < w[1].0), "row {i}: ids sorted and unique");
            }
        }
        let (rand, states) = draw_uniforms(0x1234_5678_9ABC_DEF1, 4);
        let mut s = 0x1234_5678_9ABC_DEF1u64;
        for (r, st) in rand.iter().zip(&states) {
            let (next, want) = laiath_sampling::xorshift64_f32(s);
            s = next;
            assert_eq!((r.to_bits(), *st), (want.to_bits(), next));
        }
        let (rand, states) = draw_uniforms(0, 3);
        assert_eq!(rand.len(), 3);
        assert!(states.is_empty() && rand.iter().all(|r| (0.0..1.0).contains(r)));
        // (draws, drafts, accepted, bonus)
        let table: [(&[u32], &[u32], usize, u32); 4] =
            [(&[4], &[], 0, 4), (&[1, 2, 3], &[1, 2], 2, 3), (&[1, 9, 3], &[1, 2], 1, 9), (&[7, 2], &[1], 0, 7)];
        for (draws, drafts, accepted, bonus) in table {
            assert_eq!(accept_draws(draws, drafts), (accepted, bonus), "draws {draws:?} drafts {drafts:?}");
        }
    }

    #[laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn greedy_row_src_table() {
        for covers in [false, true] {
            assert_eq!(greedy_row_src(2, &[2], covers), RowSrc::NoEntry, "covers={covers}");
            assert_eq!(greedy_row_src(9, &[2, 9], covers), RowSrc::NoEntry, "covers={covers}");
        }
        assert_eq!(greedy_row_src(5, &[], true), RowSrc::Device);
        assert_eq!(greedy_row_src(5, &[], false), RowSrc::Device);
        assert_eq!(greedy_row_src(5, &[2], true), RowSrc::Device);
        assert_eq!(greedy_row_src(5, &[2, 9], false), RowSrc::Host);
    }
}
