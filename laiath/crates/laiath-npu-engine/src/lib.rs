// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "npu")]
//! LAIATH NPU engine cdylib (public side of the NPU path).
//!
//! Compiled only with `--features npu`. It reaches the separate, embargoed
//! device DLL exclusively by runtime loading (`device::NpuDevice::load`); there
//! is no link-time dependency on it. Plan: `.laiath/tasks/11-24-npu-path/plan.md`
//! §4.1 (C boundary), §4.2 (this crate).

#![allow(improper_ctypes_definitions)]

use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

use abi_stable::{
    export_root_module,
    prefix_type::PrefixTypeTrait,
    sabi_extern_fn,
    std_types::{ROption, RResult, RStr, RString},
};

use laiath_engine_abi::{
    catch_engine_panic, EngineCloseStats, EngineError, EngineErrorKindVariant, EngineRoot,
    EngineRootRef, RCacheControl, RCacheControlOutcome, RDebugDump, REngineConfig, REngineHandle,
    REngineLogCallback, REngineRequest, RGpuBwProfile, RLogLevel, ROffloadSnapshot, RPollOutcome,
    RRadixSnapshot, RSchedulerSnapshot, RSysmanStatus, RTqMetricsSnapshot, RVramSnapshot,
};

pub mod device;
pub mod driver;
pub mod request;

use device::{DeviceInfo, NpuDevice};
use driver::{DeviceEval, Driver, TokenText};
use laiath_model::tokenizer::Tokenizer;

#[export_root_module]
pub fn instantiate_root_module() -> EngineRootRef {
    EngineRoot {
        engine_id,
        engine_open,
        engine_poll_event,
        engine_cancel,
        engine_close,
        engine_init,
        engine_vram_snapshot,
        engine_tq_metrics_snapshot,
        engine_radix_snapshot,
        engine_sysman_set_enabled,
        engine_sysman_status,
        engine_offload_snapshot,
        engine_gpu_bw_profile,
        engine_set_log_callback,
        engine_debug_dump,
        engine_cache_control,
        engine_scheduler_snapshot,
        engine_diagnostics_enabled,
    }
    .leak_into_prefix()
}

// ---------------------------------------------------------------------------
// Logging: the host callback is stored once; `npu_log` forwards to it.
// ---------------------------------------------------------------------------

static LOG_CALLBACK: OnceLock<REngineLogCallback> = OnceLock::new();

/// Forward one line to the host's log sink (target `laiath_npu_engine`, no
/// fields). No-op before `engine_set_log_callback` registered a callback.
pub(crate) fn npu_log(level: RLogLevel, msg: &str) {
    if let Some(cb) = LOG_CALLBACK.get() {
        (cb.callback)(
            level,
            RStr::from_str("laiath_npu_engine"),
            RStr::from_str(msg),
            abi_stable::std_types::RSlice::EMPTY,
        );
    }
}

// ---------------------------------------------------------------------------
// Process-global engine (set once by `engine_init`).
// ---------------------------------------------------------------------------

/// The initialised engine: the GGUF it was opened for, the driver (its worker
/// thread owns the device), the tokenizer and the device's reported info.
pub(crate) struct Engine {
    pub gguf_path: String,
    pub driver: Driver,
    pub tokenizer: Arc<Tokenizer>,
    pub info: DeviceInfo,
    pub config: EngineLimits,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct EngineLimits {
    pub max_ctx: u32,
}

static ENGINE: OnceLock<Engine> = OnceLock::new();
static INIT_LOCK: Mutex<()> = Mutex::new(());

pub(crate) fn engine() -> Option<&'static Engine> {
    ENGINE.get()
}

// ---------------------------------------------------------------------------
// Init refusals (plan.md §4.2 step 1).
// ---------------------------------------------------------------------------

const DROPKV_EXTRA_KEY: &str = "engine.dropkv_budget";
/// Env knobs the api sets for offload / pool tiers (no `REngineConfig` field).
const REFUSED_ENVS: &[(&str, &str)] = &[
    ("LAIATH_NVME_OFFLOAD_DIR", "NVMe offload"),
    ("LAIATH_POOL_BLOCKS", "KV pool tier"),
    ("LAIATH_MOE_SSD_ENABLE", "SSD MoE offload"),
];

fn refused_message(option: &str) -> String {
    format!(
        "NPU engine: {option} is not supported on the NPU path (one sequence, append-only KV)"
    )
}

/// First refused option in `cfg` / the environment, as the full error text.
/// `env` is injected so tests do not touch the process environment.
fn refusal(cfg: &REngineConfig, env: &dyn Fn(&str) -> bool) -> Option<String> {
    let opt = if cfg.gguf_mtp_path.is_some() {
        "MTP / speculative decoding"
    } else if cfg.dspark_draft_path.is_some() {
        "DSpark draft"
    } else if cfg.dflash2_draft_path.is_some() {
        "DFlash2 draft"
    } else if cfg.dspine_draft_path.is_some() {
        "DSpine draft"
    } else if cfg.gguf_mmproj_path.is_some() {
        "mmproj (vision)"
    } else if cfg.extras.iter().any(|kv| kv.key.as_str() == DROPKV_EXTRA_KEY) {
        "DropKV"
    } else if let Some((_, name)) = REFUSED_ENVS.iter().find(|(var, _)| env(var)) {
        name
    } else {
        return None;
    };
    Some(refused_message(opt))
}

fn env_is_set(var: &str) -> bool {
    std::env::var_os(var).is_some_and(|v| !v.is_empty())
}

fn init_failed(msg: impl Into<String>) -> EngineError {
    EngineError {
        kind: EngineErrorKindVariant::EngineInitFailed_NE(),
        message: RString::from(msg.into()),
        source: ROption::RNone,
    }
}

fn do_init(cfg: &REngineConfig) -> Result<(), EngineError> {
    // 1. refused config, before any DLL load.
    if let Some(msg) = refusal(cfg, &env_is_set) {
        return Err(init_failed(msg));
    }
    let _guard = INIT_LOCK.lock().map_err(|_| error_internal("init lock poisoned"))?;
    if let Some(e) = ENGINE.get() {
        if e.gguf_path == cfg.gguf_path.as_str() {
            return Ok(());
        }
        return Err(EngineError {
            kind: EngineErrorKindVariant::ModelAlreadyInitialized_NE(),
            message: RString::from(format!(
                "NPU engine already initialised for {}; cannot re-init with {}",
                e.gguf_path,
                cfg.gguf_path.as_str()
            )),
            source: ROption::RNone,
        });
    }
    // 2/3. DLL path and load.
    let dll = device::resolve_dll_path();
    let mut dev = NpuDevice::load(&dll).map_err(init_failed)?;
    // 4. manifest.
    let manifest: PathBuf = device::resolve_artifact_dir().join("model.json");
    if !manifest.is_file() {
        return Err(init_failed(format!(
            "NPU engine: model.json not found at {} (set {})",
            device::absolute(&manifest).display(),
            device::ENV_ARTIFACT_DIR
        )));
    }
    // 5. lnd_open.
    dev.open(&manifest, cfg.gguf_path.as_str(), cfg.max_ctx, 0).map_err(|e| {
        init_failed(format!("NPU engine: device open failed ({}): {}", e.code, e.msg))
    })?;
    let info = dev
        .info()
        .map_err(|e| init_failed(format!("NPU engine: device open failed ({}): {}", e.code, e.msg)))?;
    // Tokenizer (and chat template) from the GGUF `engine_init` received.
    let gguf = laiath_model::gguf::GgufFile::open(cfg.gguf_path.as_str())
        .map_err(|e| init_failed(format!("NPU engine: cannot read GGUF {}: {e:?}", cfg.gguf_path)))?;
    let tokenizer = Arc::new(
        Tokenizer::from_gguf(&gguf)
            .map_err(|e| init_failed(format!("NPU engine: tokenizer from GGUF failed: {e:#}")))?,
    );
    drop(gguf);
    let driver = Driver::start(
        Box::new(dev) as Box<dyn DeviceEval>,
        tokenizer.clone() as Arc<dyn TokenText>,
        driver::prefill_chunk_env(),
    )
    .map_err(init_failed)?;
    let engine = Engine {
        gguf_path: cfg.gguf_path.to_string(),
        driver,
        tokenizer,
        info,
        config: EngineLimits { max_ctx: cfg.max_ctx },
    };
    let _ = ENGINE.set(engine);
    npu_log(RLogLevel::Info, &config_line(cfg.max_ctx, cfg.max_concurrent));
    Ok(())
}

fn config_line(max_ctx: u32, max_concurrent: u32) -> String {
    format!("NPU engine: config n_ctx={max_ctx} max_concurrent={max_concurrent}")
}

// ---------------------------------------------------------------------------
// EngineRoot fields.
// ---------------------------------------------------------------------------

#[sabi_extern_fn]
fn engine_id() -> RString {
    RString::from("npu")
}

#[sabi_extern_fn]
fn engine_init(cfg: REngineConfig) -> RResult<(), EngineError> {
    flatten(catch_engine_panic(move || do_init(&cfg)))
}

fn invalid_arg(msg: impl Into<String>) -> EngineError {
    EngineError {
        kind: EngineErrorKindVariant::InvalidArg_NE(),
        message: RString::from(msg.into()),
        source: ROption::RNone,
    }
}

fn ready_engine() -> Result<&'static Engine, EngineError> {
    engine().ok_or_else(|| error_internal("NPU engine: engine_init has not run"))
}

#[sabi_extern_fn]
fn engine_open(req: REngineRequest) -> RResult<REngineHandle, EngineError> {
    flatten(catch_engine_panic(move || -> Result<REngineHandle, EngineError> {
        let e = ready_engine()?;
        let n_ctx = match e.info.n_ctx {
            0 => e.config.max_ctx,
            dev => dev.min(e.config.max_ctx),
        };
        let spec = request::prepare(&req, &e.tokenizer, n_ctx).map_err(invalid_arg)?;
        e.driver.submit(spec)
    }))
}

#[sabi_extern_fn]
fn engine_poll_event(handle: REngineHandle, deadline_ms: u32) -> RResult<RPollOutcome, EngineError> {
    flatten(catch_engine_panic(move || -> Result<RPollOutcome, EngineError> {
        ready_engine()?.driver.poll(handle, deadline_ms)
    }))
}

#[sabi_extern_fn]
fn engine_cancel(handle: REngineHandle) -> RResult<(), EngineError> {
    flatten(catch_engine_panic(move || -> Result<(), EngineError> {
        ready_engine()?.driver.cancel(handle)
    }))
}

#[sabi_extern_fn]
fn engine_close(handle: REngineHandle) -> RResult<EngineCloseStats, EngineError> {
    flatten(catch_engine_panic(move || -> Result<EngineCloseStats, EngineError> {
        ready_engine()?.driver.close(handle);
        Ok(EngineCloseStats { flushed_sessions: 0 })
    }))
}

#[sabi_extern_fn]
fn engine_vram_snapshot() -> RResult<RVramSnapshot, EngineError> {
    flatten(catch_engine_panic(|| Ok(RVramSnapshot::default())))
}

#[sabi_extern_fn]
fn engine_tq_metrics_snapshot() -> RResult<RTqMetricsSnapshot, EngineError> {
    flatten(catch_engine_panic(|| Ok(RTqMetricsSnapshot::default())))
}

#[sabi_extern_fn]
fn engine_radix_snapshot() -> RResult<RRadixSnapshot, EngineError> {
    flatten(catch_engine_panic(|| Ok(RRadixSnapshot::default())))
}

#[sabi_extern_fn]
fn engine_scheduler_snapshot() -> RResult<RSchedulerSnapshot, EngineError> {
    flatten(catch_engine_panic(|| Ok(RSchedulerSnapshot::default())))
}

#[sabi_extern_fn]
fn engine_diagnostics_enabled() -> RResult<bool, EngineError> {
    flatten(catch_engine_panic(|| Ok(laiath_diag::ENABLED)))
}

#[sabi_extern_fn]
fn engine_offload_snapshot() -> RResult<ROffloadSnapshot, EngineError> {
    flatten(catch_engine_panic(|| Ok(ROffloadSnapshot::default())))
}

fn sysman_off() -> RSysmanStatus {
    RSysmanStatus { enabled: false, initialised: false, _pad: [0; 6], _reserved: [0; 4] }
}

#[sabi_extern_fn]
fn engine_sysman_set_enabled(enabled: bool) -> RResult<RSysmanStatus, EngineError> {
    flatten(catch_engine_panic(move || {
        let _ = enabled;
        Ok(sysman_off())
    }))
}

#[sabi_extern_fn]
fn engine_sysman_status() -> RResult<RSysmanStatus, EngineError> {
    flatten(catch_engine_panic(|| Ok(sysman_off())))
}

#[sabi_extern_fn]
fn engine_gpu_bw_profile(window_ms: u32) -> RResult<RGpuBwProfile, EngineError> {
    flatten(catch_engine_panic(move || {
        let _ = window_ms;
        Ok(RGpuBwProfile {
            ok: false,
            _pad: [0; 3],
            reports: 0,
            read_gbps: 0.0,
            write_gbps: 0.0,
            read_bytes: 0,
            write_bytes: 0,
            window_us: 0,
            group: RString::new(),
            error: ROption::RSome(RString::from("gpu bw profiling is not available on the NPU engine")),
            _reserved: [0; 2],
        })
    }))
}

#[sabi_extern_fn]
fn engine_set_log_callback(cb: REngineLogCallback) -> RResult<(), EngineError> {
    flatten(catch_engine_panic(move || -> Result<(), EngineError> {
        let _ = LOG_CALLBACK.set(cb);
        Ok(())
    }))
}

/// Schema version of the debug dump payload (the NPU engine has no state to
/// dump beyond readiness).
const DEBUG_DUMP_SCHEMA_VERSION: u32 = 1;

#[sabi_extern_fn]
fn engine_debug_dump(level: u32) -> RResult<RDebugDump, EngineError> {
    flatten(catch_engine_panic(move || -> Result<RDebugDump, EngineError> {
        let payload = format!(
            "{{\"contended\":false,\"meta\":{{\"schema_version\":{DEBUG_DUMP_SCHEMA_VERSION},\"level\":{level},\"engine_ready\":{}}}}}",
            engine().is_some()
        );
        Ok(RDebugDump {
            schema_version: DEBUG_DUMP_SCHEMA_VERSION,
            _pad: [0; 4],
            payload_json: RString::from(payload),
            _reserved: [0; 4],
        })
    }))
}

#[sabi_extern_fn]
fn engine_cache_control(req: RCacheControl) -> RResult<RCacheControlOutcome, EngineError> {
    flatten(catch_engine_panic(move || -> Result<RCacheControlOutcome, EngineError> {
        let _ = req;
        Ok(RCacheControlOutcome {
            schema_version: 1,
            _pad: [0; 4],
            handle: 0,
            payload_json: RString::from("{\"verb\":\"unknown\",\"outcome\":\"not_ready\"}"),
            _reserved: [0; 4],
        })
    }))
}

fn flatten<T>(rr: RResult<Result<T, EngineError>, EngineError>) -> RResult<T, EngineError> {
    match rr {
        RResult::ROk(Ok(v)) => RResult::ROk(v),
        RResult::ROk(Err(e)) | RResult::RErr(e) => RResult::RErr(e),
    }
}

pub(crate) fn error_internal(msg: impl Into<String>) -> EngineError {
    EngineError {
        kind: EngineErrorKindVariant::EngineInternal_NE(),
        message: RString::from(msg.into()),
        source: ROption::RNone,
    }
}

#[cfg(test)]
mod init_refusal {
    use super::*;
    use abi_stable::nonexhaustive_enum::NonExhaustive;
    use abi_stable::std_types::{ROption::RSome, RVec};
    use laiath_engine_abi::{RKv, RKvVariantVariant};
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn base_cfg() -> REngineConfig {
        REngineConfig {
            priority_scheduling: false,
            gguf_path: RString::from("m.gguf"),
            gguf_mtp_path: ROption::RNone,
            dspark_draft_path: ROption::RNone,
            dflash2_draft_path: ROption::RNone,
            dspine_draft_path: ROption::RNone,
            dspine_width: 0,
            gguf_mmproj_path: ROption::RNone,
            max_ctx: 4096,
            max_concurrent: 1,
            extras: RVec::new(),
        }
    }

    fn no_env(_: &str) -> bool {
        false
    }

    #[test]
    fn clean_config_is_not_refused() {
        assert_eq!(refusal(&base_cfg(), &no_env), None);
    }

    #[test]
    fn each_refused_option_names_itself() {
        let p = || RSome(RString::from("x"));
        let mut cases: Vec<(REngineConfig, &str)> = Vec::new();
        let mut c = base_cfg();
        c.gguf_mtp_path = p();
        cases.push((c, "MTP / speculative decoding"));
        let mut c = base_cfg();
        c.dspark_draft_path = p();
        cases.push((c, "DSpark draft"));
        let mut c = base_cfg();
        c.dflash2_draft_path = p();
        cases.push((c, "DFlash2 draft"));
        let mut c = base_cfg();
        c.dspine_draft_path = p();
        cases.push((c, "DSpine draft"));
        let mut c = base_cfg();
        c.gguf_mmproj_path = p();
        cases.push((c, "mmproj (vision)"));
        let mut c = base_cfg();
        c.extras.push(RKv {
            key: RString::from(DROPKV_EXTRA_KEY),
            value: NonExhaustive::new(RKvVariantVariant::String(RString::from("0.5"))),
        });
        cases.push((c, "DropKV"));
        for (cfg, name) in cases {
            let msg = refusal(&cfg, &no_env).unwrap_or_else(|| panic!("{name} not refused"));
            assert_eq!(
                msg,
                format!("NPU engine: {name} is not supported on the NPU path (one sequence, append-only KV)")
            );
        }
        // An unrelated extras key is not a refusal.
        let mut c = base_cfg();
        c.extras.push(RKv {
            key: RString::from("engine.gpu_device_index"),
            value: NonExhaustive::new(RKvVariantVariant::Int(0)),
        });
        assert_eq!(refusal(&c, &no_env), None);
    }

    #[test]
    fn offload_and_pool_envs_are_refused() {
        for (var, name) in REFUSED_ENVS {
            let msg = refusal(&base_cfg(), &|v: &str| v == *var).unwrap();
            assert!(msg.starts_with(&format!("NPU engine: {name} is not supported on the NPU path")), "{msg}");
        }
    }

    #[test]
    fn refusal_precedes_any_dll_load() {
        // do_init returns the refusal as EngineInitFailed without touching a DLL path.
        let mut c = base_cfg();
        c.gguf_mmproj_path = RSome(RString::from("mm.gguf"));
        let err = do_init(&c).unwrap_err();
        assert_eq!(err.kind, EngineErrorKindVariant::EngineInitFailed_NE());
        assert!(err.message.as_str().starts_with("NPU engine: mmproj (vision) is not supported on the NPU path"));
        assert!(engine().is_none());
    }

    static CAPTURED: AtomicUsize = AtomicUsize::new(0);
    static LAST: Mutex<String> = Mutex::new(String::new());

    extern "C" fn capture(
        level: RLogLevel,
        target: RStr<'_>,
        message: RStr<'_>,
        fields: abi_stable::std_types::RSlice<'_, laiath_engine_abi::RLogField>,
    ) {
        assert_eq!(level, RLogLevel::Info);
        assert_eq!(target.as_str(), "laiath_npu_engine");
        assert!(fields.is_empty());
        *LAST.lock().unwrap() = message.as_str().to_string();
        CAPTURED.fetch_add(1, Ordering::SeqCst);
    }

    #[test]
    fn npu_log_reaches_registered_callback_with_config_line() {
        // No callback yet: no-op, no panic.
        npu_log(RLogLevel::Info, "before registration");
        let r = engine_set_log_callback(REngineLogCallback { callback: capture });
        assert!(matches!(r, RResult::ROk(())));
        npu_log(RLogLevel::Info, &config_line(4096, 1));
        assert_eq!(CAPTURED.load(Ordering::SeqCst), 1);
        assert_eq!(*LAST.lock().unwrap(), "NPU engine: config n_ctx=4096 max_concurrent=1");
    }
}
