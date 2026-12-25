// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Windows-specific pieces of the laiath-kernels SYCL build script.
//!
//! `build.rs` keeps the shared skeleton (which steps run, in what order) and
//! calls into this module only for the parts that are genuinely different on
//! Windows: PE import-lib linker flags, the default oneDNN install location,
//! and co-locating `dnnl.dll` next to the built executables.

use std::path::{Path, PathBuf};

use crate::{dnnl_dll_sycl_version, fmt_sycl};

pub fn shared_lib_filename(base: &str) -> String {
    format!("{base}.dll")
}

/// PE has no position-independent-code requirement, unlike ELF.
pub fn extra_compile_args() -> Vec<String> {
    Vec::new()
}

/// Host-side exploit-mitigation compile flags.
///
/// - `-fstack-protector-strong`: canary check stops stack buffer overwrites
///   from replacing return addresses.
/// - `-mguard=cf`: Control Flow Guard checks on indirect calls against
///   indirect-call hijacking.
///
/// All flags are host-only: each compile flag is preceded by `-Xarch_host` and
/// each link flag is passed through `-Wl,`, so the spir64/spir64_gen device
/// code and the device link are unchanged.
pub fn hardening_compile_args() -> Vec<String> {
    let mut args = Vec::new();
    for flag in ["-fstack-protector-strong", "-mguard=cf"] {
        args.push("-Xarch_host".to_string());
        args.push(flag.to_string());
    }
    args
}

/// Host-side exploit-mitigation link flags.
///
/// - `/DYNAMICBASE`: the image is relocatable, enabling ASLR.
/// - `/HIGHENTROPYVA`: 64-bit ASLR uses the high-entropy address range.
/// - `/NXCOMPAT`: data pages are non-executable (DEP).
/// - `/guard:cf`: emits the Control Flow Guard function table.
///
/// All flags are host-only: each compile flag is preceded by `-Xarch_host` and
/// each link flag is passed through `-Wl,`, so the spir64/spir64_gen device
/// code and the device link are unchanged.
pub fn hardening_link_args() -> Vec<String> {
    vec![
        "-Wl,/DYNAMICBASE".to_string(),
        "-Wl,/NXCOMPAT".to_string(),
        "-Wl,/HIGHENTROPYVA".to_string(),
        "-Wl,/guard:cf".to_string(),
    ]
}

/// Windows keeps the one-step `icpx -fsycl -shared` device link (the ELF
/// property-note problem the Linux split solves does not exist for PE).
pub const SPLIT_DEVICE_LINK: bool = false;

/// No extra host flags for the `-fsycl-link` steps on Windows.
pub fn devlink_host_args() -> Vec<String> {
    Vec::new()
}

/// ELF-only (x86 CET property note); nothing to do for PE.
pub fn mark_devlink_cet(_icpx: &str, _obj: &Path) -> Result<(), String> {
    Ok(())
}

pub fn icpx_exe_name() -> &'static str {
    "icpx.exe"
}

pub fn default_icpx_path() -> Option<PathBuf> {
    Some(PathBuf::from(
        r"C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin\icpx.exe",
    ))
}

/// The main DLL link needs `-Wl,/IMPLIB:` to produce the import library other
/// crates link against.
pub fn main_dll_extra_link_args(implib_file: &Path) -> Vec<String> {
    vec![format!("-Wl,/IMPLIB:{}", implib_file.display())]
}

/// Same import-lib requirement for the LGRF satellite DLL.
pub fn lgrf_extra_link_args(lgrf_implib: &Path) -> Vec<String> {
    vec![format!("-Wl,/IMPLIB:{}", lgrf_implib.display())]
}

/// LGRF's host link resolves `laiath_get_active_queue_ptr()` against the main
/// DLL's import library on Windows (there is no way to link a DLL directly).
pub fn main_link_target<'a>(main_implib: &'a Path, _main_dll_file: &'a Path) -> &'a Path {
    main_implib
}

/// RUNTIME: co-locate the build-matched `dnnl.dll` next to the built .exe so
/// the Windows loader can't pick a different oneDNN off PATH. The loader
/// searches the exe's own dir before PATH, so this copy wins regardless of
/// PATH order. Doing it here means both laiath-api.exe and laiath-bench.exe,
/// which share target/$profile/, get the right dnnl.dll automatically.
pub fn post_link_main_dll(target_dir: &Path, dnnl_root: &str, dnnl_version: &str, deps_dir: &Path) {
    let onednn_dll = PathBuf::from(dnnl_root).join("bin/dnnl.dll");
    if onednn_dll.exists() {
        let dnnl_dst = target_dir.join("dnnl.dll");
        match std::fs::copy(&onednn_dll, &dnnl_dst) {
            Ok(_) => {
                println!(
                    "cargo:warning=oneDNN: co-located dnnl.dll (v{dnnl_version}) -> {}",
                    dnnl_dst.display()
                );
                println!(
                    "cargo:warning=oneDNN co-located dnnl.dll imports {}",
                    fmt_sycl(dnnl_dll_sycl_version(&onednn_dll))
                );
                if deps_dir.exists() {
                    let _ = std::fs::copy(&onednn_dll, deps_dir.join("dnnl.dll"));
                }
                let examples_dir = target_dir.join("examples");
                if examples_dir.exists() {
                    let _ = std::fs::copy(&onednn_dll, examples_dir.join("dnnl.dll"));
                }
            }
            Err(e) => println!(
                "cargo:warning=oneDNN: FAILED to co-locate dnnl.dll to {}: {e} \
                 — server/bench may load a mismatched oneDNN off PATH at runtime",
                dnnl_dst.display()
            ),
        }
    } else {
        println!(
            "cargo:warning=oneDNN: dnnl.dll not found at {} — cannot co-locate it \
             next to the exe; runtime will need a compatible dnnl.dll on PATH",
            onednn_dll.display()
        );
    }
}

/// Standard install location for oneDNN under a Windows oneAPI toolkit
/// install, used when `ONEAPI_ROOT` is unset. Called only after
/// `find_dnnl_root()`'s `DNNL_ROOT` override and `ONEAPI_ROOT`-relative
/// checks have already come up empty.
pub fn default_dnnl_root() -> PathBuf {
    PathBuf::from(r"C:\Program Files (x86)\Intel\oneAPI\dnnl\latest")
}
