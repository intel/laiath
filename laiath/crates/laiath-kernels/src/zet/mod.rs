// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Level Zero **Tools/Metrics** (`zet`) GPU memory-bandwidth profiler.
//!
//! Captures GPU memory read/write bandwidth from the OA / MDAPI hardware
//! performance counters — the same source VTune and unitrace
//! `--metric-sampling` use, and the one piece of memory telemetry that
//! `zes` (Sysman) `zesMemoryGetBandwidth` does NOT expose on the LNL
//! iGPU (verified 2026-06-17: returns unsupported there).
//!
//! ## Why this is a separate, on-demand pass (not the sysman sidecar)
//!
//! The `sysman` frequency/state surface is a zero-cost, lock-free,
//! any-thread, always-on sidecar sampled every 50 ms next to decode.
//! `zet` is the opposite: a metric streamer **exclusively owns the OA
//! unit** for its lifetime (`domain` is shared — you cannot run two
//! groups from the same domain, and it collides with unitrace's
//! `--metric-sampling`). Opening a streamer also perturbs timing. So
//! this profiler is a **bounded, on-demand profiling pass**: open →
//! sample for a fixed window → close → return the averaged bandwidth.
//! It is NOT wired into the per-request `engine_mem_sampler`.
//!
//! ## How it works
//!
//! `zet` needs CORE Level Zero handles, so this module runs its own
//! `zeInit` → `zeDriverGet` → `zeDeviceGet[0]` → `zeContextCreate`. The
//! OA counters are device-global, so this standalone context observes
//! the same physical traffic the engine's SYCL queue generates — no
//! `sycl::get_native<>` interop needed (the spike confirmed this by
//! enumerating all 25 metric groups via a plain `zeDeviceGet`).
//!
//! Per profiling pass:
//! 1. Find the `MemoryProfile` group with TIME_BASED sampling (falls
//!    back to `ComputeBasic` — both carry `GPU_MEMORY_BYTE_*_RATE`).
//! 2. Resolve the metric indices for `GPU_MEMORY_BYTE_READ_RATE` /
//!    `GPU_MEMORY_BYTE_WRITE_RATE` (units `GBpS`, driver-computed — no
//!    ×32 / rollover bookkeeping needed) and the raw byte counters.
//! 3. `zetContextActivateMetricGroups` + `zetMetricStreamerOpen`
//!    (time-based, fixed sampling period).
//! 4. Sleep the window, `zetMetricStreamerReadData`,
//!    `zetMetricGroupCalculateMetricValues`, average the rate metric
//!    across all reports in the window.
//! 5. Deactivate + destroy context (one-shot; nothing is cached).

pub mod ffi;

use std::ffi::c_void;
use std::mem::MaybeUninit;
use std::time::Duration;

use ffi::*;

/// Result of one memory-bandwidth profiling pass. Rates are in **GB/s**
/// (driver-computed from `GPU_MEMORY_BYTE_{READ,WRITE}_RATE`), averaged
/// across every report collected in the window. `*_bytes` are the raw
/// byte counters summed across the window (best-effort; `None` if the
/// group doesn't carry them). `reports` is how many OA reports the
/// window yielded — `0` means the streamer produced nothing (treat the
/// rates as "no observation").
#[derive(Debug, Clone, Copy)]
pub struct BwProfile {
    pub read_gbps: f64,
    pub write_gbps: f64,
    pub read_bytes: Option<u64>,
    pub write_bytes: Option<u64>,
    pub reports: u32,
    /// The metric group actually used (e.g. "MemoryProfile").
    pub group_used: [u8; ZET_MAX_METRIC_GROUP_NAME],
}

impl Default for BwProfile {
    fn default() -> Self {
        // `[u8; 256]` has no derived Default; zero-fill explicitly.
        Self {
            read_gbps: 0.0,
            write_gbps: 0.0,
            read_bytes: None,
            write_bytes: None,
            reports: 0,
            group_used: [0u8; ZET_MAX_METRIC_GROUP_NAME],
        }
    }
}

impl BwProfile {
    pub fn group_name(&self) -> String {
        cstr_buf(&self.group_used)
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ZetError {
    #[error("zet load failed: {0}")]
    Load(String),
    #[error("zeInit failed: 0x{0:x}")]
    Init(u32),
    #[error("no Level Zero driver/device (zeDriverGet/zeDeviceGet r=0x{0:x}, count={1})")]
    NoDevice(u32, u32),
    #[error("zeContextCreate failed: 0x{0:x}")]
    Context(u32),
    #[error("device exposes no usable time-based metric group with GPU_MEMORY_BYTE_*_RATE")]
    NoMemoryGroup,
    #[error("{0} failed: 0x{1:x}")]
    Call(&'static str, u32),
}

/// Indices (within the group's metric list) of the bandwidth metrics we
/// extract. Rate metrics are required; byte counters are optional.
struct MetricIdx {
    read_rate: usize,
    write_rate: usize,
    read_bytes: Option<usize>,
    write_bytes: Option<usize>,
    metric_count: usize,
}

/// Run one memory-bandwidth profiling pass over `window`.
///
/// Self-contained: initialises core L0, opens a streamer on a memory
/// metric group, samples for `window`, and tears everything down before
/// returning. Idempotent and safe to call repeatedly (though never
/// concurrently with itself or another OA consumer — the OA unit is
/// exclusive).
///
/// `sampling_period` is the requested per-report period; the driver may
/// round it (we read back whatever it picks). A 1 ms period over a
/// default ~200 ms window yields ~200 reports to average.
pub fn profile_memory_bandwidth(window: Duration) -> Result<BwProfile, ZetError> {
    profile_memory_bandwidth_with(window, Duration::from_millis(1))
}

pub fn profile_memory_bandwidth_with(
    window: Duration,
    sampling_period: Duration,
) -> Result<BwProfile, ZetError> {
    let ffi = load_ze_loader().map_err(ZetError::Load)?;

    let r = unsafe { (ffi.ze_init)(0) };
    if r != ZE_RESULT_SUCCESS {
        return Err(ZetError::Init(r));
    }

    // driver[0].device[0] — single-iGPU assumption, same as sysman.
    let (driver, device) = resolve_device(&ffi)?;

    // Create a core context for the streamer.
    let mut ctx_desc = ze_context_desc_t {
        stype: ZE_STRUCTURE_TYPE_CONTEXT_DESC,
        _pad: 0,
        pNext: std::ptr::null(),
        flags: 0,
        _tail: 0,
    };
    let mut context: ze_context_handle_t = std::ptr::null_mut();
    let r = unsafe { (ffi.ze_context_create)(driver, &mut ctx_desc, &mut context) };
    if r != ZE_RESULT_SUCCESS {
        return Err(ZetError::Context(r));
    }

    // Everything past context-create must destroy the context on the way
    // out. Run the body in a closure and clean up unconditionally.
    let result = run_pass(&ffi, context, device, window, sampling_period);

    // Best-effort teardown: deactivate all groups, then destroy context.
    unsafe {
        let _ = (ffi.zet_activate)(context, device, 0, std::ptr::null_mut());
        let _ = (ffi.ze_context_destroy)(context);
    }
    result
}

fn resolve_device(ffi: &ZetFfi) -> Result<(ze_driver_handle_t, ze_device_handle_t), ZetError> {
    let mut n_drv: u32 = 0;
    let r = unsafe { (ffi.ze_driver_get)(&mut n_drv, std::ptr::null_mut()) };
    if r != ZE_RESULT_SUCCESS || n_drv == 0 {
        return Err(ZetError::NoDevice(r, n_drv));
    }
    let mut drivers = vec![std::ptr::null_mut::<c_void>(); n_drv as usize];
    let r = unsafe { (ffi.ze_driver_get)(&mut n_drv, drivers.as_mut_ptr()) };
    if r != ZE_RESULT_SUCCESS {
        return Err(ZetError::NoDevice(r, n_drv));
    }

    // Walk drivers; take the first that exposes a GPU device. (LNL: one.)
    for &driver in &drivers {
        let mut n_dev: u32 = 0;
        let r = unsafe { (ffi.ze_device_get)(driver, &mut n_dev, std::ptr::null_mut()) };
        if r != ZE_RESULT_SUCCESS || n_dev == 0 {
            continue;
        }
        let mut devices = vec![std::ptr::null_mut::<c_void>(); n_dev as usize];
        let r = unsafe { (ffi.ze_device_get)(driver, &mut n_dev, devices.as_mut_ptr()) };
        if r != ZE_RESULT_SUCCESS {
            continue;
        }
        return Ok((driver, devices[0]));
    }
    Err(ZetError::NoDevice(ZE_RESULT_SUCCESS, 0))
}

/// The body of a profiling pass, with `context` already created. Split
/// out so the caller can guarantee context teardown regardless of how
/// this returns.
fn run_pass(
    ffi: &ZetFfi,
    context: ze_context_handle_t,
    device: ze_device_handle_t,
    window: Duration,
    sampling_period: Duration,
) -> Result<BwProfile, ZetError> {
    // 1. Enumerate metric groups, pick a time-based memory group.
    let mut n_grp: u32 = 0;
    let r = unsafe { (ffi.zet_group_get)(device, &mut n_grp, std::ptr::null_mut()) };
    if r != ZE_RESULT_SUCCESS || n_grp == 0 {
        return Err(ZetError::Call("zetMetricGroupGet", r));
    }
    let mut groups = vec![std::ptr::null_mut::<c_void>(); n_grp as usize];
    let r = unsafe { (ffi.zet_group_get)(device, &mut n_grp, groups.as_mut_ptr()) };
    if r != ZE_RESULT_SUCCESS {
        return Err(ZetError::Call("zetMetricGroupGet(2)", r));
    }

    let Some((group, group_name, idx)) = pick_memory_group(ffi, &groups) else {
        return Err(ZetError::NoMemoryGroup);
    };

    // 2. Activate the group on this context.
    let mut g = group;
    let r = unsafe { (ffi.zet_activate)(context, device, 1, &mut g) };
    if r != ZE_RESULT_SUCCESS {
        return Err(ZetError::Call("zetContextActivateMetricGroups", r));
    }

    // 3. Open a time-based streamer.
    let mut desc = zet_metric_streamer_desc_t {
        stype: ZET_STRUCTURE_TYPE_METRIC_STREAMER_DESC,
        _pad: 0,
        pNext: std::ptr::null(),
        notifyEveryNReports: 0,
        samplingPeriod: sampling_period.as_nanos().min(u32::MAX as u128) as u32,
    };
    let mut streamer: zet_metric_streamer_handle_t = std::ptr::null_mut();
    let r = unsafe {
        (ffi.zet_streamer_open)(
            context,
            device,
            group,
            &mut desc,
            std::ptr::null_mut(),
            &mut streamer,
        )
    };
    if r != ZE_RESULT_SUCCESS {
        return Err(ZetError::Call("zetMetricStreamerOpen", r));
    }

    // 4. Let the window elapse, then read raw reports.
    std::thread::sleep(window);

    let read_result = read_and_calculate(ffi, streamer, group, &idx);

    // Close streamer regardless of read outcome.
    unsafe {
        let _ = (ffi.zet_streamer_close)(streamer);
    }

    let (read_gbps, write_gbps, read_bytes, write_bytes, reports) = read_result?;

    Ok(BwProfile {
        read_gbps,
        write_gbps,
        read_bytes,
        write_bytes,
        reports,
        group_used: group_name,
    })
}

/// `(read_gbps, write_gbps, read_bytes, write_bytes, report_count)`.
type ReadCalc = (f64, f64, Option<u64>, Option<u64>, u32);

/// Read all available raw reports and reduce them to averaged rates +
/// summed byte counters. Returns
/// `(read_gbps, write_gbps, read_bytes, write_bytes, report_count)`.
fn read_and_calculate(
    ffi: &ZetFfi,
    streamer: zet_metric_streamer_handle_t,
    group: zet_metric_group_handle_t,
    idx: &MetricIdx,
) -> Result<ReadCalc, ZetError> {
    // First call with maxReportCount=UINT32_MAX and a generous buffer to
    // learn the raw size. The deprecated zero-size probe is unreliable;
    // size a buffer from the reported max instead by asking the driver
    // to fill as much as it has.
    let mut raw_size: usize = 0;
    let r = unsafe {
        (ffi.zet_streamer_read)(streamer, u32::MAX, &mut raw_size, std::ptr::null_mut())
    };
    if r != ZE_RESULT_SUCCESS {
        return Err(ZetError::Call("zetMetricStreamerReadData(size)", r));
    }
    if raw_size == 0 {
        // No reports landed in the window.
        return Ok((0.0, 0.0, None, None, 0));
    }
    let mut raw = vec![0u8; raw_size];
    let r = unsafe {
        (ffi.zet_streamer_read)(streamer, u32::MAX, &mut raw_size, raw.as_mut_ptr())
    };
    if r != ZE_RESULT_SUCCESS {
        return Err(ZetError::Call("zetMetricStreamerReadData", r));
    }
    raw.truncate(raw_size);
    if raw.is_empty() {
        return Ok((0.0, 0.0, None, None, 0));
    }

    // Calculate typed metric values from the raw blob. First learn the
    // count, then fill.
    let mut value_count: u32 = 0;
    let r = unsafe {
        (ffi.zet_calculate)(
            group,
            ZET_METRIC_GROUP_CALCULATION_TYPE_METRIC_VALUES,
            raw.len(),
            raw.as_ptr(),
            &mut value_count,
            std::ptr::null_mut(),
        )
    };
    if r != ZE_RESULT_SUCCESS || value_count == 0 {
        return Err(ZetError::Call("zetMetricGroupCalculateMetricValues(count)", r));
    }
    let mut values =
        vec![MaybeUninit::<zet_typed_value_t>::zeroed(); value_count as usize];
    let r = unsafe {
        (ffi.zet_calculate)(
            group,
            ZET_METRIC_GROUP_CALCULATION_TYPE_METRIC_VALUES,
            raw.len(),
            raw.as_ptr(),
            &mut value_count,
            values.as_mut_ptr() as *mut zet_typed_value_t,
        )
    };
    if r != ZE_RESULT_SUCCESS {
        return Err(ZetError::Call("zetMetricGroupCalculateMetricValues", r));
    }

    // The value buffer is row-major: report-by-report, each report has
    // `metric_count` values in metric-index order. Average the rate
    // metrics across reports; sum the byte counters.
    let metric_count = idx.metric_count;
    if metric_count == 0 {
        return Ok((0.0, 0.0, None, None, 0));
    }
    let n_reports = (value_count as usize) / metric_count;
    if n_reports == 0 {
        return Ok((0.0, 0.0, None, None, 0));
    }

    let get = |report: usize, metric: usize| -> f64 {
        // SAFETY: index in-bounds by construction; value was initialised
        // by the driver's calculate call.
        let i = report * metric_count + metric;
        unsafe { values[i].assume_init_ref().as_f64() }
    };

    let mut sum_read = 0.0f64;
    let mut sum_write = 0.0f64;
    let mut read_bytes_acc: u64 = 0;
    let mut write_bytes_acc: u64 = 0;
    for rpt in 0..n_reports {
        sum_read += get(rpt, idx.read_rate);
        sum_write += get(rpt, idx.write_rate);
        if let Some(rb) = idx.read_bytes {
            read_bytes_acc = read_bytes_acc.saturating_add(get(rpt, rb) as u64);
        }
        if let Some(wb) = idx.write_bytes {
            write_bytes_acc = write_bytes_acc.saturating_add(get(rpt, wb) as u64);
        }
    }
    let read_gbps = sum_read / n_reports as f64;
    let write_gbps = sum_write / n_reports as f64;

    Ok((
        read_gbps,
        write_gbps,
        idx.read_bytes.map(|_| read_bytes_acc),
        idx.write_bytes.map(|_| write_bytes_acc),
        n_reports as u32,
    ))
}

/// Find a metric group suitable for memory-bandwidth sampling: TIME_BASED
/// sampling and carrying `GPU_MEMORY_BYTE_READ_RATE` +
/// `GPU_MEMORY_BYTE_WRITE_RATE`. Prefers a group literally named
/// "MemoryProfile"; otherwise the first match (e.g. "ComputeBasic").
/// Returns the handle, its name buffer, and resolved metric indices.
fn pick_memory_group(
    ffi: &ZetFfi,
    groups: &[zet_metric_group_handle_t],
) -> Option<(zet_metric_group_handle_t, [u8; ZET_MAX_METRIC_GROUP_NAME], MetricIdx)> {
    let mut fallback: Option<(zet_metric_group_handle_t, [u8; ZET_MAX_METRIC_GROUP_NAME], MetricIdx)> =
        None;

    for &g in groups {
        let mut gp = MaybeUninit::<zet_metric_group_properties_t>::zeroed();
        unsafe {
            (*gp.as_mut_ptr()).stype = ZET_STRUCTURE_TYPE_METRIC_GROUP_PROPERTIES;
        }
        let r = unsafe { (ffi.zet_group_props)(g, gp.as_mut_ptr()) };
        if r != ZE_RESULT_SUCCESS {
            continue;
        }
        let gp = unsafe { gp.assume_init() };
        // Must support time-based sampling (continuous, no command-list).
        if gp.samplingType & ZET_METRIC_GROUP_SAMPLING_TYPE_FLAG_TIME_BASED == 0 {
            continue;
        }
        let Some(idx) = resolve_metric_indices(ffi, g, gp.metricCount as usize) else {
            continue;
        };
        let name_str = cstr_buf(&gp.name);
        let entry = (g, gp.name, idx);
        if name_str == "MemoryProfile" {
            return Some(entry);
        }
        if fallback.is_none() {
            fallback = Some(entry);
        }
    }
    fallback
}

/// Resolve the metric indices for the bandwidth metrics inside one group.
/// Requires both rate metrics; byte counters are optional.
fn resolve_metric_indices(
    ffi: &ZetFfi,
    group: zet_metric_group_handle_t,
    metric_count: usize,
) -> Option<MetricIdx> {
    let mut n: u32 = 0;
    let r = unsafe { (ffi.zet_metric_get)(group, &mut n, std::ptr::null_mut()) };
    if r != ZE_RESULT_SUCCESS || n == 0 {
        return None;
    }
    let mut metrics = vec![std::ptr::null_mut::<c_void>(); n as usize];
    let r = unsafe { (ffi.zet_metric_get)(group, &mut n, metrics.as_mut_ptr()) };
    if r != ZE_RESULT_SUCCESS {
        return None;
    }

    let mut read_rate = None;
    let mut write_rate = None;
    let mut read_bytes = None;
    let mut write_bytes = None;

    for (i, &m) in metrics.iter().enumerate() {
        let mut mp = MaybeUninit::<zet_metric_properties_t>::zeroed();
        unsafe {
            (*mp.as_mut_ptr()).stype = ZET_STRUCTURE_TYPE_METRIC_PROPERTIES;
        }
        let r = unsafe { (ffi.zet_metric_props)(m, mp.as_mut_ptr()) };
        if r != ZE_RESULT_SUCCESS {
            continue;
        }
        let mp = unsafe { mp.assume_init() };
        match cstr_buf(&mp.name).as_str() {
            "GPU_MEMORY_BYTE_READ_RATE" => read_rate = Some(i),
            "GPU_MEMORY_BYTE_WRITE_RATE" => write_rate = Some(i),
            "GPU_MEMORY_BYTE_READ" => read_bytes = Some(i),
            "GPU_MEMORY_BYTE_WRITE" => write_bytes = Some(i),
            _ => {}
        }
    }

    match (read_rate, write_rate) {
        (Some(read_rate), Some(write_rate)) => Some(MetricIdx {
            read_rate,
            write_rate,
            read_bytes,
            write_bytes,
            metric_count,
        }),
        _ => None,
    }
}
