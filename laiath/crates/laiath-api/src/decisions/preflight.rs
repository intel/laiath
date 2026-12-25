// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Native preflight core for `POST /v1/admin/decisions/preflight` (ungated: no axum, no engine).
//!
//! `resolve` decides every 400/403 (body parsing + path containment), `run_with_limit` /
//! `run_preflight` run the shared `config::evaluate` off the async workers under a bounded
//! semaphore and time limit. Nothing here names the engine, its handles or a job channel.

use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use tokio::sync::Semaphore;

use super::config::{
    self, CHECK_NAMES, ConfigInput, ConfigSource, GateCheck, GateInputs,
    force_causal_from_env, model_id_for_gguf,
};
use super::schema::{DecisionError, invalid_request};

pub const PREFLIGHT_TIMEOUT: Duration = Duration::from_secs(30);
pub const PREFLIGHT_MAX_CONCURRENT: usize = 2;

const SIBLING_FILE: &str = "decision_config.json";

#[derive(Debug, Clone, serde::Serialize)]
pub struct PreflightResponse {
    pub supported: bool,
    /// `instant` or `autothink` when the model is supported (how `/v1/decisions` will read it), else absent.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mode: Option<config::DecisionMode>,
    pub model_id: String,
    pub reason: String,
    pub checks: Vec<GateCheck>,
}

pub struct Resolved {
    pub model_id: String,
    pub gguf_read_path: PathBuf,
    pub config: ConfigInput,
}

fn forbidden(msg: String, param: Option<&str>, code: &str) -> DecisionError {
    DecisionError {
        status: 403,
        message: msg,
        kind: "forbidden",
        param: param.map(str::to_string),
        code: code.to_string(),
    }
}

fn outside(field: &str) -> DecisionError {
    forbidden(
        format!("`{field}` is not inside any --model-root."),
        Some(field),
        "path_outside_model_root",
    )
}

/// Canonical path, or on failure the canonical nearest existing ancestor plus the remaining
/// components. A `..` among the remaining components cannot be resolved -> `None`.
fn canonical_or_joined(p: &Path) -> Option<PathBuf> {
    if let Ok(c) = p.canonicalize() {
        return Some(c);
    }
    let mut tail: Vec<&std::ffi::OsStr> = Vec::new();
    let mut cur = p;
    loop {
        let name = match cur.components().next_back()? {
            Component::Normal(n) => n,
            Component::CurDir => {
                cur = cur.parent()?;
                continue;
            }
            _ => return None, // `..` (or root/prefix) in the missing tail
        };
        if cur.symlink_metadata().is_ok() {
            return None; // exists but cannot canonicalize: dangling or looping symlink
        }
        tail.push(name);
        cur = cur.parent()?;
        if let Ok(c) = cur.canonicalize() {
            let mut out = c;
            out.extend(tail.iter().rev());
            return Some(out);
        }
    }
}

fn contained(p: &Path, roots: &[PathBuf]) -> Option<PathBuf> {
    let c = canonical_or_joined(p)?;
    roots
        .iter()
        .any(|r| c.starts_with(r.canonicalize().unwrap_or_else(|_| r.clone())))
        .then_some(c)
}

fn string_field(obj: &serde_json::Map<String, serde_json::Value>, key: &str, required: bool)
    -> Result<Option<PathBuf>, DecisionError>
{
    match obj.get(key) {
        None | Some(serde_json::Value::Null) if !required => Ok(None),
        None | Some(serde_json::Value::Null) => {
            Err(invalid_request(format!("`{key}` is required."), key, None))
        }
        Some(serde_json::Value::String(s)) => {
            let p = PathBuf::from(s);
            if p.is_absolute() {
                Ok(Some(p))
            } else {
                Err(invalid_request(format!("`{key}` must be an absolute path."), key, None))
            }
        }
        Some(_) => Err(invalid_request(format!("`{key}` must be a string."), key, None)),
    }
}

/// Raw body bytes + canonical model roots -> resolved request. Every 400/403 is decided here.
pub fn resolve(req_body: &[u8], roots: &[PathBuf]) -> Result<Resolved, DecisionError> {
    if roots.is_empty() {
        return Err(forbidden(
            "Preflight is disabled: no --model-root is configured on this server.".into(),
            None,
            "model_root_not_configured",
        ));
    }
    let v: serde_json::Value = serde_json::from_slice(req_body)
        .map_err(|_| invalid_request("Request body is not valid JSON.", "body", None))?;
    let obj = v
        .as_object()
        .ok_or_else(|| invalid_request("Request body must be a JSON object.", "body", None))?;
    let gguf = string_field(obj, "gguf_path", true)?.expect("required");
    let explicit = string_field(obj, "decision_config_path", false)?;

    let gguf_read_path = contained(&gguf, roots).ok_or_else(|| outside("gguf_path"))?;
    let config = match explicit {
        Some(p) => {
            let c = contained(&p, roots).ok_or_else(|| outside("decision_config_path"))?;
            ConfigInput::Located(c, ConfigSource::Explicit)
        }
        None => sibling_config(&gguf, roots),
    };
    Ok(Resolved { model_id: model_id_for_gguf(&gguf), gguf_read_path, config })
}

fn sibling_config(gguf: &Path, roots: &[PathBuf]) -> ConfigInput {
    let missing = || {
        ConfigInput::Missing(
            "no decision_config.json beside the GGUF and no decision_config_path in the request"
                .into(),
        )
    };
    let Some(sib) = gguf.parent().map(|d| d.join(SIBLING_FILE)) else {
        return missing();
    };
    if !sib.is_file() {
        return missing();
    }
    match contained(&sib, roots) {
        Some(c) => ConfigInput::Located(c, ConfigSource::Sibling),
        None => ConfigInput::Missing(format!(
            "sibling decision_config.json resolves outside every --model-root: {}",
            sib.canonicalize().unwrap_or(sib).display()
        )),
    }
}

pub fn preflight_semaphore() -> Arc<Semaphore> {
    static SEM: OnceLock<Arc<Semaphore>> = OnceLock::new();
    SEM.get_or_init(|| Arc::new(Semaphore::new(PREFLIGHT_MAX_CONCURRENT))).clone()
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Runs `job` on the blocking pool once a permit is free, all inside one `limit`. The permit
/// moves into the blocking closure, so an expired job keeps it until the closure returns.
/// Returns the 7 checks in `CHECK_NAMES` order; unfinished ones are `ok:false`.
pub async fn run_with_limit<F>(sem: Arc<Semaphore>, job: F, limit: Duration) -> Vec<GateCheck>
where
    F: FnOnce(&mut dyn FnMut(&GateCheck)) + Send + 'static,
{
    let done: Arc<Mutex<Vec<GateCheck>>> = Arc::default();
    let sink = done.clone();
    let run = async move {
        let Ok(permit) = sem.acquire_owned().await else { return };
        let _ = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            job(&mut |c: &GateCheck| lock(&sink).push(c.clone()));
        })
        .await;
    };
    let _ = tokio::time::timeout(limit, run).await;
    let finished = lock(&done).clone();
    CHECK_NAMES
        .iter()
        .map(|name| {
            finished.iter().find(|c| c.name == *name).cloned().unwrap_or_else(|| GateCheck {
                name,
                ok: false,
                detail: format!(
                    "not finished within the {} s preflight time limit",
                    limit.as_secs_f64()
                ),
            })
        })
        .collect()
}

pub async fn run_preflight(r: Resolved, limit: Duration) -> PreflightResponse {
    let start = Instant::now();
    let Resolved { model_id, gguf_read_path, config } = r;
    let force_causal = force_causal_from_env();
    let mode_slot: Arc<Mutex<Option<config::DecisionMode>>> = Arc::default();
    let mode_sink = mode_slot.clone();
    let checks = run_with_limit(
        preflight_semaphore(),
        move |on| {
            let inp = GateInputs { gguf_path: &gguf_read_path, config, force_causal };
            let report = config::evaluate(&inp, on);
            *lock(&mode_sink) = report.model.map(|m| m.mode);
        },
        limit,
    )
    .await;
    let mode = if checks.iter().all(|c| c.ok) { *lock(&mode_slot) } else { None };
    let supported = checks.iter().all(|c| c.ok);
    let reason = checks
        .iter()
        .find(|c| !c.ok)
        .map_or_else(|| "ok".to_string(), |c| c.detail.clone());
    tracing::info!(
        "decisions_preflight supported={supported} model_id={model_id} ms={} reason={reason}",
        start.elapsed().as_millis()
    );
    PreflightResponse { supported, mode, model_id, reason, checks }
}

/// Canonicalize every `--model-root`; each must be an existing directory.
pub fn canonical_model_roots(args: &[String]) -> anyhow::Result<Vec<PathBuf>> {
    args.iter()
        .map(|a| {
            let c = Path::new(a)
                .canonicalize()
                .map_err(|e| anyhow::anyhow!("--model-root {a}: {e}"))?;
            if !c.is_dir() {
                anyhow::bail!("--model-root {a}: not a directory");
            }
            Ok(c)
        })
        .collect()
}

#[cfg(all(feature = "sycl", feature = "http"))]
pub async fn preflight(
    axum::extract::State(state): axum::extract::State<crate::state::AppState>,
    body: axum::body::Bytes,
) -> axum::response::Response {
    use axum::response::IntoResponse;
    match resolve(&body, &state.model_roots) {
        Err(e) => {
            tracing::info!("decisions_preflight_rejected status={} code={}", e.status, e.code);
            e.into_response()
        }
        Ok(r) => axum::Json(run_preflight(r, PREFLIGHT_TIMEOUT).await).into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use config::test_support::ENV_LOCK;

    fn root() -> (tempfile::TempDir, Vec<PathBuf>) {
        let d = tempfile::tempdir().unwrap();
        let r = d.path().canonicalize().unwrap();
        (d, vec![r])
    }

    fn body(v: serde_json::Value) -> Vec<u8> {
        v.to_string().into_bytes()
    }

    fn all_ok(on: &mut dyn FnMut(&GateCheck)) {
        for name in CHECK_NAMES {
            on(&GateCheck { name, ok: true, detail: "x".into() });
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn model_roots_canonical_table() {
        let d = tempfile::tempdir().unwrap();
        let base = d.path().canonicalize().unwrap();
        let s = |p: &Path| p.to_str().unwrap().to_string();
        let missing = base.join("nope");
        let e = canonical_model_roots(&[s(&missing)]).unwrap_err().to_string();
        assert!(e.contains("--model-root"), "{e}");
        let file = base.join("f.txt");
        std::fs::write(&file, b"x").unwrap();
        let e = canonical_model_roots(&[s(&file)]).unwrap_err().to_string();
        assert!(e.contains("--model-root"), "{e}");
        #[cfg(unix)]
        {
            let real = base.join("real");
            std::fs::create_dir(&real).unwrap();
            let link = base.join("link");
            std::os::unix::fs::symlink(&real, &link).unwrap();
            assert_eq!(canonical_model_roots(&[s(&link)]).unwrap(), vec![real]);
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[cfg(unix)]
    #[test]
    fn preflight_paths_table() {
        let (_d, roots) = root();
        let r = roots[0].clone();
        let gguf = r.join("m.gguf");
        std::fs::write(&gguf, b"x").unwrap();
        let g = gguf.to_str().unwrap();

        let bad = |b: &[u8], status: u16, param: Option<&str>| {
            let e = resolve(b, &roots).err().expect("rejected");
            assert_eq!((e.status, e.param.as_deref()), (status, param), "{}", String::from_utf8_lossy(b));
            e
        };
        bad(b"not json", 400, Some("body"));
        bad(b"[1]", 400, Some("body"));
        bad(&body(json!({})), 400, Some("gguf_path"));
        bad(&body(json!({"gguf_path": 5})), 400, Some("gguf_path"));
        bad(&body(json!({"gguf_path": "rel/m.gguf"})), 400, Some("gguf_path"));
        bad(&body(json!({"gguf_path": g, "decision_config_path": "rel.json"})), 400, Some("decision_config_path"));
        bad(&body(json!({"gguf_path": g, "decision_config_path": 3})), 400, Some("decision_config_path"));

        let e = bad(&body(json!({"gguf_path": "/etc/hostname"})), 403, Some("gguf_path"));
        assert_eq!((e.kind, e.code.as_str()), ("forbidden", "path_outside_model_root"));
        bad(&body(json!({"gguf_path": g, "decision_config_path": "/etc/hostname"})), 403, Some("decision_config_path"));

        // missing inside the root continues; model_id is the stem as given
        let missing = r.join("none.gguf");
        let ok = resolve(&body(json!({"gguf_path": missing.to_str().unwrap()})), &roots).ok().unwrap();
        assert_eq!(ok.model_id, "none");
        assert!(matches!(ok.config, ConfigInput::Missing(_)));

        // empty roots
        let e = resolve(&body(json!({"gguf_path": g})), &[]).err().unwrap();
        assert_eq!((e.status, e.kind, e.code.as_str()), (403, "forbidden", "model_root_not_configured"));

        // null config = sibling lookup
        std::fs::write(r.join(SIBLING_FILE), b"{}").unwrap();
        let ok = resolve(&body(json!({"gguf_path": g, "decision_config_path": null})), &roots).ok().unwrap();
        assert!(matches!(ok.config, ConfigInput::Located(_, ConfigSource::Sibling)));

        // RT-10 rows
        let up = format!("{}/../../etc/hostname", r.display());
        bad(&body(json!({"gguf_path": up})), 403, Some("gguf_path"));
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink("/etc", r.join("linkdir")).unwrap();
            let p = format!("{}/linkdir/nonexistent.gguf", r.display());
            bad(&body(json!({"gguf_path": p})), 403, Some("gguf_path"));
        }
        let p = format!("{}/missing/../../../etc/hostname", r.display());
        bad(&body(json!({"gguf_path": p})), 403, Some("gguf_path"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[cfg(unix)]
    #[test]
    fn preflight_symlink_escape_403() {
        let (_d, roots) = root();
        let (_o, outside_dir) = root();
        let target = outside_dir[0].join("real.gguf");
        std::fs::write(&target, b"x").unwrap();
        let link = roots[0].join("link.gguf");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        let e = resolve(&body(json!({"gguf_path": link.to_str().unwrap()})), &roots).err().unwrap();
        assert_eq!((e.status, e.code.as_str()), (403, "path_outside_model_root"));

        // dangling symlinks (target absent) are 403, not "missing inside the root"
        let dangling = roots[0].join("dangling.gguf");
        std::os::unix::fs::symlink(outside_dir[0].join("not-yet.gguf"), &dangling).unwrap();
        let e = resolve(&body(json!({"gguf_path": dangling.to_str().unwrap()})), &roots).err().unwrap();
        assert_eq!((e.status, e.code.as_str()), (403, "path_outside_model_root"));
        std::os::unix::fs::symlink(outside_dir[0].join("nodir"), roots[0].join("dl")).unwrap();
        let p = format!("{}/dl/x.gguf", roots[0].display());
        let e = resolve(&body(json!({"gguf_path": p})), &roots).err().unwrap();
        assert_eq!((e.status, e.code.as_str()), (403, "path_outside_model_root"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[cfg(unix)]
    #[test]
    fn preflight_sibling_escape_not_read() {
        let (_d, roots) = root();
        let (_o, outside_dir) = root();
        let secret = outside_dir[0].join("secret.json");
        std::fs::write(&secret, b"{}").unwrap();
        std::os::unix::fs::symlink(&secret, roots[0].join(SIBLING_FILE)).unwrap();
        let gguf = roots[0].join("m.gguf");
        let r = resolve(&body(json!({"gguf_path": gguf.to_str().unwrap()})), &roots).ok().unwrap();
        match r.config {
            ConfigInput::Missing(d) => assert!(
                d.starts_with("sibling decision_config.json resolves outside every --model-root: "),
                "{d}"
            ),
            ConfigInput::Located(..) => panic!("escaping sibling must not be read"),
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn preflight_ignores_server_env_config() {
        let _g = ENV_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
        let (_d, roots) = root();
        let cfg = roots[0].join("env.json");
        std::fs::write(&cfg, b"{}").unwrap();
        // SAFETY: serialized by ENV_LOCK within this module; removed before return.
        unsafe { std::env::set_var(config::ENV_DECISION_CONFIG, &cfg) };
        let gguf = roots[0].join("m.gguf");
        let r = resolve(&body(json!({"gguf_path": gguf.to_str().unwrap()})), &roots);
        unsafe { std::env::remove_var(config::ENV_DECISION_CONFIG) };
        match r.ok().unwrap().config {
            ConfigInput::Missing(d) => assert!(d.contains("no decision_config_path in the request"), "{d}"),
            ConfigInput::Located(..) => panic!("server env config must be ignored"),
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn preflight_force_causal_env() {
        use config::test_support::{config_json, gguf_fixture_bytes};
        let _g = ENV_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
        let (_d, roots) = root();
        std::fs::write(roots[0].join("m.gguf"), gguf_fixture_bytes("qwen35", Some(false))).unwrap();
        std::fs::write(roots[0].join(SIBLING_FILE), config_json()).unwrap();
        let req = body(json!({"gguf_path": roots[0].join("m.gguf").to_str().unwrap()}));
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        // SAFETY: serialized by ENV_LOCK within this module; removed before any assertion.
        unsafe { std::env::set_var(config::ENV_FORCE_CAUSAL, "1") };
        let forced = resolve(&req, &roots).map(|r| rt.block_on(run_preflight(r, PREFLIGHT_TIMEOUT)));
        unsafe { std::env::remove_var(config::ENV_FORCE_CAUSAL) };
        let forced = forced.expect("resolve");
        assert!(!forced.supported);
        for c in &forced.checks {
            if c.name == "attention_mode" {
                assert!(!c.ok && c.detail.contains(config::ENV_FORCE_CAUSAL), "{}", c.detail);
            } else {
                assert!(c.ok, "{}: {}", c.name, c.detail);
            }
        }
        let plain = rt.block_on(run_preflight(resolve(&req, &roots).ok().unwrap(), PREFLIGHT_TIMEOUT));
        assert!(plain.supported, "{}", plain.reason);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn preflight_timeout_fills_unfinished() {
        let sem = Arc::new(Semaphore::new(PREFLIGHT_MAX_CONCURRENT));
        let checks = run_with_limit(
            sem,
            |on| {
                for name in &CHECK_NAMES[..2] {
                    on(&GateCheck { name, ok: true, detail: "x".into() });
                }
                std::thread::sleep(Duration::from_millis(300));
            },
            Duration::from_millis(50),
        )
        .await;
        assert_eq!(checks.len(), 7);
        assert!(checks[..2].iter().all(|c| c.ok));
        for (c, name) in checks.iter().zip(CHECK_NAMES) {
            assert_eq!(c.name, name);
        }
        assert!(checks[2..].iter().all(|c| !c.ok && c.detail.contains("not finished within the 0.05 s")));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn preflight_concurrency_cap() {
        let sem = Arc::new(Semaphore::new(PREFLIGHT_MAX_CONCURRENT));
        let (cur, max) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
        let mk = || {
            let (cur, max) = (cur.clone(), max.clone());
            move |on: &mut dyn FnMut(&GateCheck)| {
                let n = cur.fetch_add(1, Ordering::SeqCst) + 1;
                max.fetch_max(n, Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(100));
                cur.fetch_sub(1, Ordering::SeqCst);
                all_ok(on);
            }
        };
        let lim = Duration::from_secs(5);
        let (a, b, c) = tokio::join!(
            run_with_limit(sem.clone(), mk(), lim),
            run_with_limit(sem.clone(), mk(), lim),
            run_with_limit(sem.clone(), mk(), lim),
        );
        assert!([a, b, c].iter().all(|v| v.iter().all(|c| c.ok)));
        assert_eq!(max.load(Ordering::SeqCst), 2);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn preflight_expired_job_keeps_permit() {
        let sem = Arc::new(Semaphore::new(PREFLIGHT_MAX_CONCURRENT));
        let (cur, max) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
        let a_done = Arc::new(AtomicBool::new(false));
        let c_saw_a_done = Arc::new(AtomicBool::new(false));
        let mk = |ms: u64, after: Box<dyn FnOnce() + Send>| {
            let (cur, max) = (cur.clone(), max.clone());
            move |on: &mut dyn FnMut(&GateCheck)| {
                let n = cur.fetch_add(1, Ordering::SeqCst) + 1;
                max.fetch_max(n, Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(ms));
                cur.fetch_sub(1, Ordering::SeqCst);
                all_ok(on);
                after();
            }
        };
        let flag = a_done.clone();
        let a = run_with_limit(
            sem.clone(),
            mk(500, Box::new(move || flag.store(true, Ordering::SeqCst))),
            Duration::from_millis(50),
        )
        .await;
        assert!(a.iter().all(|c| !c.ok), "A expired");
        assert_eq!(sem.available_permits(), PREFLIGHT_MAX_CONCURRENT - 1, "A still holds its permit");

        let lim = Duration::from_secs(2);
        let (ad, saw) = (a_done.clone(), c_saw_a_done.clone());
        // C's closure checks at its start (before `mk`'s body runs) that A has returned.
        let c_job = {
            let inner = mk(50, Box::new(|| {}));
            move |on: &mut dyn FnMut(&GateCheck)| {
                saw.store(ad.load(Ordering::SeqCst), Ordering::SeqCst);
                inner(on);
            }
        };
        let (b, c) = tokio::join!(
            run_with_limit(sem.clone(), mk(600, Box::new(|| {})), lim),
            run_with_limit(sem.clone(), c_job, lim),
        );
        assert!(b.iter().all(|c| c.ok) && c.iter().all(|c| c.ok));
        assert!(c_saw_a_done.load(Ordering::SeqCst), "C started before A's closure returned");
        assert_eq!(max.load(Ordering::SeqCst), 2);
        assert_eq!(sem.available_permits(), PREFLIGHT_MAX_CONCURRENT);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[cfg(unix)]
    #[tokio::test]
    async fn preflight_real_files() {
        let Some(layout) = std::env::var_os("LAIATH_TEST_PREFLIGHT_REAL") else { return };
        let layout: serde_json::Value = serde_json::from_slice(&std::fs::read(layout).unwrap()).unwrap();
        let models = laiath_test_meta::model_root();
        let tmp = tempfile::tempdir().unwrap();
        let troot = tmp.path().canonicalize().unwrap();
        let roots = vec![models.canonicalize().unwrap(), troot.clone()];
        let m = |s: &str| models.join(s).to_str().unwrap().to_string();

        let g08 = m(layout["g08"].as_str().unwrap());
        let g2 = m(layout["g2"].as_str().unwrap());
        let g4 = m(layout["g4"].as_str().unwrap());
        let gq4 = m(layout["gq4"].as_str().unwrap());
        let gat = m(layout["gat"].as_str().unwrap());
        let gmm = m(layout["gmm"].as_str().unwrap());
        let readme = m(layout["readme"].as_str().unwrap());
        let gnone = m(layout["gnone"].as_str().unwrap());
        let c08 = m(layout["c08"].as_str().unwrap());
        let c2 = m(layout["c2"].as_str().unwrap());
        let c4 = m(layout["c4"].as_str().unwrap());

        // fixtures in the tempdir root
        let corrupt = troot.join("corrupt.json");
        std::fs::write(&corrupt, b"{not json").unwrap();
        let mut cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(&c4).unwrap()).unwrap();
        let ids = cfg["letter_token_ids"].as_array_mut().unwrap();
        ids.swap(0, 1);
        let mismatch = troot.join("mismatch.json");
        std::fs::write(&mismatch, cfg.to_string()).unwrap();
        let sib = troot.join("sib");
        std::fs::create_dir(&sib).unwrap();
        let link = sib.join(Path::new(&g08).file_name().unwrap());
        std::os::unix::fs::symlink(&g08, &link).unwrap();
        std::fs::copy(&c08, sib.join("decision_config.json")).unwrap();

        #[derive(Clone, Copy)]
        enum Want {
            Exact(&'static str, bool),
            Prefix(&'static str),
        }
        let s = |p: &Path| p.to_str().unwrap().to_string();
        let rows: Vec<(&str, String, Option<String>, Want)> = vec![
            ("i08", g08.clone(), Some(c08.clone()), Want::Exact("-", true)),
            ("i2", g2, Some(c2), Want::Exact("-", true)),
            ("i4", g4.clone(), Some(c4.clone()), Want::Exact("-", true)),
            ("q4", gq4, Some(c4.clone()), Want::Exact("-", true)),
            ("autothink", gat, Some(c4.clone()), Want::Exact("-", true)),
            ("mmproj", gmm, Some(c4.clone()), Want::Prefix("architecture_supported,")),
            (
                "readme",
                readme,
                Some(c4.clone()),
                Want::Exact("gguf_parse,architecture_supported,attention_mode,template_think_off,letter_tokens", true),
            ),
            ("noconfig", g4.clone(), None, Want::Exact("decision_config_valid,letter_tokens", false)),
            ("corrupt", g4.clone(), Some(s(&corrupt)), Want::Exact("decision_config_valid,letter_tokens", false)),
            ("mismatch", g4, Some(s(&mismatch)), Want::Exact("letter_tokens", true)),
            ("nonexistent", gnone, Some(c4), Want::Prefix("file_readable,gguf_parse,")),
            ("sibling", s(&link), None, Want::Exact("-", true)),
        ];
        for (name, gguf, cfg, want) in rows {
            let mut b = json!({"gguf_path": gguf});
            if let Some(c) = cfg {
                b["decision_config_path"] = json!(c);
            }
            let r = resolve(&body(b), &roots).ok().unwrap_or_else(|| panic!("{name}: resolve rejected"));
            let model_id = r.model_id.clone();
            let resp = run_preflight(r, PREFLIGHT_TIMEOUT).await;
            let failed: Vec<&str> = resp.checks.iter().filter(|c| !c.ok).map(|c| c.name).collect();
            let failed = if failed.is_empty() { "-".to_string() } else { failed.join(",") };
            let cv = resp.checks.iter().find(|c| c.name == "decision_config_valid").unwrap();
            println!(
                "PREFLIGHT_REAL case={name} supported={} failed={failed} config_ok={}",
                resp.supported, cv.ok
            );
            match want {
                Want::Exact(f, cfg_ok) => {
                    assert_eq!((failed.as_str(), cv.ok), (f, cfg_ok), "{name}");
                    assert_eq!(resp.supported, f == "-", "{name}");
                }
                Want::Prefix(p) => assert!(failed.starts_with(p) && !resp.supported, "{name}: {failed}"),
            }
            if name == "sibling" {
                assert!(cv.detail.starts_with("sibling "), "{}", cv.detail);
                assert_eq!(model_id, Path::new(&g08).file_stem().unwrap().to_str().unwrap());
            }
        }
    }
}

#[cfg(all(test, feature = "sycl", feature = "http"))]
mod cov_tests {
    // wp24c1 wave 2 (t148): the preflight route handler (only built with the server features).
    use super::*;

    #[tokio::test]
    async fn wp24c1_preflight_route_without_model_root_is_forbidden() {
        use crate::decisions::config::test_support::ready_gate;
        let st = crate::state::AppState {
            engine: Default::default(),
            ready: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true)),
            default_max_tokens: 256,
            max_ctx: 4096,
            default_system: Default::default(),
            model_aliases: Default::default(),
            virtual_profiles: Default::default(),
            metrics: std::sync::Arc::new(crate::metrics::ServerMetrics::new(None)),
            engine_root: None,
            shutdown: std::sync::Arc::new(tokio::sync::Notify::new()),
            request_log: None,
            response_store: std::sync::Arc::new(crate::protocol::responses::store::ResponseStore::new()),
            decisions: std::sync::Arc::new(ready_gate()),
            model_roots: std::sync::Arc::from(Vec::<PathBuf>::new()),
        };
        let resp = preflight(axum::extract::State(st), axum::body::Bytes::from("{}")).await;
        assert_eq!(resp.status().as_u16(), 403);
        let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20).await.expect("body");
        let v: serde_json::Value = serde_json::from_slice(&bytes).expect("json");
        assert_eq!(v["error"]["code"], "model_root_not_configured", "{v}");
    }
}
