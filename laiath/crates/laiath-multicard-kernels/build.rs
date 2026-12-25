// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Build script of laiath-multicard-kernels: compiles `sycl/*.cpp` into ONE
//! shared library `laiath_mc_kernels` (Windows `.dll` + import lib, Linux
//! `.so`) linked against the single-card `laiath_kernels` library, whose
//! location comes from `laiath-kernels`' `links` metadata
//! (`DEP_LAIATH_KERNELS_{ROOT,IMPLIB,INCLUDE}`).
//!
//! Same icpx flags and device targets as the main DLL (`laiath-kernels/build.rs`:
//! deterministic fp, `-fsycl-targets=spir64_gen,spir64`, ptl AOT + spir64 JIT,
//! per_kernel split; no `bmg` AOT), plus `-fvisibility=hidden` so only
//! `LAIATH_MC_API` entries are exported. The OS-specific helpers are the
//! laiath-kernels modules themselves (`#[path]`-included); the compile helper
//! is a copy (a build script cannot import another crate's build script).

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

#[cfg(windows)]
#[path = "../laiath-kernels/build_windows.rs"]
#[allow(dead_code)]
mod os;
#[cfg(not(windows))]
#[path = "../laiath-kernels/build_linux.rs"]
#[allow(dead_code)]
mod os;

// `build_windows.rs` imports these from the crate root for its
// `post_link_main_dll` (dnnl.dll co-location of the main DLL), which this
// build script never calls.
#[cfg(windows)]
#[allow(dead_code)]
fn dnnl_dll_sycl_version(_dnnl_dll: &Path) -> Option<u32> {
    unreachable!("laiath-multicard-kernels never co-locates dnnl.dll")
}
#[cfg(windows)]
#[allow(dead_code)]
fn fmt_sycl(_v: Option<u32>) -> String {
    unreachable!("laiath-multicard-kernels never co-locates dnnl.dll")
}

const DLL_NAME: &str = "laiath_mc_kernels";

/// Single AOT backend option string handed to icpx as ONE argv entry (copy of
/// laiath-kernels/build.rs `PTL_DEVICE_ARG`).
const PTL_DEVICE_ARG: &str = "-device ptl";

fn build_jobs() -> usize {
    env::var("NUM_JOBS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n >= 1)
        .unwrap_or(8)
}

/// Copy of laiath-kernels/build.rs `deterministic_fp_args` (see the rationale
/// there): no reassociation, reciprocal rewriting or contraction in SYCL TUs.
fn deterministic_fp_args(src: &Path, sycl_dir: &Path) -> Vec<String> {
    if src.starts_with(sycl_dir) {
        ["-fno-associative-math", "-fno-reciprocal-math", "-ffp-contract=off"]
            .iter()
            .map(|s| s.to_string())
            .collect()
    } else {
        Vec::new()
    }
}

/// Copy of laiath-kernels/build.rs `compile_objects_parallel`, with two
/// differences: the include dirs are a list (this crate's `sycl/` and
/// laiath-kernels' headers; no oneDNN), and the export define is
/// `LAIATH_MC_BUILDING_DLL` instead of `BUILDING_DLL`, so laiath-kernels
/// headers keep `LAIATH_API` = dllimport inside this library.
fn compile_objects_parallel(
    icpx: &str,
    sources: &[PathBuf],
    out_dir: &Path,
    sycl_dir: &Path,
    include_dirs: &[PathBuf],
    extra_args: &[String],
    jobs: usize,
) -> Vec<PathBuf> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    let obj_paths: Vec<PathBuf> = sources
        .iter()
        .map(|src| {
            let stem = src.file_stem().unwrap().to_string_lossy();
            out_dir.join(format!("{stem}.o"))
        })
        .collect();

    let next = Arc::new(AtomicUsize::new(0));
    let n = sources.len();
    let n_threads = jobs.min(n).max(1);
    let obj_ref: &[PathBuf] = &obj_paths;

    std::thread::scope(|scope| {
        for _ in 0..n_threads {
            let next = Arc::clone(&next);
            scope.spawn(move || loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= n {
                    break;
                }
                let src = &sources[i];
                let obj = &obj_ref[i];
                let mut cmd = Command::new(icpx);
                cmd.arg("-fsycl")
                    .arg("-c")
                    .arg("-O2")
                    .arg("-DLAIATH_MC_BUILDING_DLL")
                    .arg("-fvisibility=hidden");
                for dir in include_dirs {
                    cmd.arg(format!("-I{}", dir.display()));
                }
                cmd.args(os::extra_compile_args());
                cmd.args(os::hardening_compile_args());
                cmd.args(deterministic_fp_args(src, sycl_dir));
                cmd.args(extra_args).arg(src).arg("-o").arg(obj);
                let output = cmd.output().unwrap_or_else(|e| {
                    panic!("Failed to run icpx (compile {}): {e}", src.display())
                });
                if !output.status.success() {
                    panic!(
                        "icpx -c compilation failed for {}:\nstdout: {}\nstderr: {}",
                        src.display(),
                        String::from_utf8_lossy(&output.stdout),
                        String::from_utf8_lossy(&output.stderr)
                    );
                }
            });
        }
    });

    obj_paths
}

/// `DEP_LAIATH_KERNELS_<key>`, or a panic naming the missing variable.
fn dep_var(key: &str) -> PathBuf {
    let name = format!("DEP_LAIATH_KERNELS_{key}");
    PathBuf::from(env::var(&name).unwrap_or_else(|_| {
        panic!(
            "{name} is not set: laiath-kernels must be built with its `sycl` feature \
             (links = \"laiath_kernels\", cargo:{} print in laiath-kernels/build.rs)",
            key.to_lowercase()
        )
    }))
}

fn main() {
    println!("cargo:rerun-if-changed=sycl/");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=../laiath-kernels/build_windows.rs");
    println!("cargo:rerun-if-changed=../laiath-kernels/build_linux.rs");
    // The DLL copied to target/$profile is shared across feature sets (mock vs
    // real): re-run on a feature change so the copy refreshes.
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_SYCL");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_MOCK_KERNELS");
    println!("cargo:rerun-if-env-changed=ONEAPI_ROOT");

    // Only compile SYCL code when the "sycl" feature is enabled (RC27: no
    // device compile in a featureless build).
    if env::var("CARGO_FEATURE_SYCL").is_err() {
        return;
    }

    let kernels_root = dep_var("ROOT");
    let kernels_implib = dep_var("IMPLIB");
    let kernels_include = dep_var("INCLUDE");

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let sycl_dir = manifest_dir.join("sycl");
    let icpx = find_icpx();
    let oneapi_lib = find_oneapi_lib();
    let jobs = build_jobs();

    let dll_file = out_dir.join(os::shared_lib_filename(DLL_NAME));
    let implib_file = out_dir.join(format!("{DLL_NAME}.lib"));

    // With mock-kernels only the mock sources are compiled: `mc_mock.cpp`
    // holds the failing (-1 / null) stubs of every `laiath_mc_*` export.
    let sources: Vec<PathBuf> = if env::var("CARGO_FEATURE_MOCK_KERNELS").is_ok() {
        eprintln!("[build.rs] MOCK KERNELS mode — compiling stubs only");
        vec![sycl_dir.join("mc_mock.cpp")]
    } else {
        vec![
            // Level Zero peer-push primitive and per-card context (KD1; moved
            // from laiath-kernels in KDLL-1b3).
            sycl_dir.join("mc_peer.cpp"),
            // qwen4moe GDN decode TP2 fork (KDLL-2a): laiath_mc_qwen4moe_gdn_inproj_tp2,
            // laiath_mc_qwen4moe_gdn_core_decode_tp2.
            sycl_dir.join("mc_qwen4moe_gdn.cpp"),
            // qwen4moe FA-layer indexer + sparse FA decode TP2 fork (KDLL-2b):
            // laiath_mc_qwen4moe_idx_attn_decode_tp2.
            sycl_dir.join("mc_qwen4moe_attn.cpp"),
            // qwen4moe fused MoE decode EP fork (KDLL-2c): laiath_mc_qwen4moe_moe_{iq4xs,q4k,q5k}_decode_ep.
            sycl_dir.join("mc_qwen4moe_moe_decode.cpp"),
            // qwen4moe grouped MoE prefill + Q5_K m-row decode EP fork (KDLL-2d):
            // laiath_mc_qwen4moe_moe_{iq4_prefill,kq_prefill,q5k_decode_rows}_ep.
            sycl_dir.join("mc_qwen4moe_moe_prefill.cpp"),
        ]
    };

    // Phase 1: per-TU compile, device IR tagged for ptl AOT + spir64 JIT.
    let objects = compile_objects_parallel(
        &icpx,
        &sources,
        &out_dir,
        &sycl_dir,
        &[sycl_dir.clone(), kernels_include],
        &["-fsycl-targets=spir64_gen,spir64".to_string()],
        jobs,
    );

    // Phase 2: device link + host link (same structure as the main DLL link).
    let mut cmd = Command::new(&icpx);
    if os::SPLIT_DEVICE_LINK {
        let dev_obj = out_dir.join(format!("{DLL_NAME}_dev.o"));
        let mut dev = Command::new(&icpx);
        dev.arg("-fsycl")
            .arg("-fsycl-link")
            .arg("-O2")
            .arg("-fsycl-device-code-split=per_kernel")
            .arg(format!("-fsycl-max-parallel-link-jobs={jobs}"))
            .arg("-fsycl-targets=spir64_gen,spir64")
            .arg("-Xsycl-target-backend=spir64_gen")
            .arg(PTL_DEVICE_ARG);
        dev.args(os::devlink_host_args());
        dev.args(&objects);
        dev.arg("-o").arg(&dev_obj);
        eprintln!("[build.rs] Device-linking MC DLL (ptl AOT + spir64 JIT, -fsycl-link): {dev:?}");
        let out = dev
            .output()
            .unwrap_or_else(|e| panic!("Failed to run icpx device-link at {icpx}: {e}"));
        if !out.status.success() {
            panic!(
                "icpx -fsycl-link (MC DLL) failed:\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        }
        os::mark_devlink_cet(&icpx, &dev_obj).unwrap_or_else(|e| panic!("{e}"));
        cmd.arg("-shared").arg("-O2");
        cmd.args(&objects);
        cmd.arg(&dev_obj);
    } else {
        cmd.arg("-fsycl")
            .arg("-shared")
            .arg("-O2")
            .arg("-fsycl-device-code-split=per_kernel")
            .arg(format!("-fsycl-max-parallel-link-jobs={jobs}"))
            .arg("-fsycl-targets=spir64_gen,spir64")
            .arg("-Xsycl-target-backend=spir64_gen")
            .arg(PTL_DEVICE_ARG);
        cmd.args(&objects);
    }
    cmd.arg("-o").arg(&dll_file);
    cmd.args(os::main_dll_extra_link_args(&implib_file));
    cmd.args(os::hardening_link_args());
    cmd.arg(format!("-L{oneapi_lib}"));
    if os::SPLIT_DEVICE_LINK {
        cmd.arg("-lsycl").arg("-lsycl-devicelib-host");
        // Link laiath_kernels by name, never by path: DT_NEEDED then records
        // the bare `liblaiath_kernels.so` (the main .so has no SONAME), found
        // next to this .so through RUNPATH $ORIGIN. --no-as-needed keeps the
        // NEEDED entry while no MC TU references a laiath_kernels symbol yet.
        cmd.arg(format!("-L{}", kernels_root.display()))
            .arg("-Wl,--push-state,--no-as-needed")
            .arg("-llaiath_kernels")
            .arg("-Wl,--pop-state")
            .arg("-Wl,-rpath,$ORIGIN");
    } else {
        // Windows: the main DLL's import library.
        cmd.arg(&kernels_implib);
    }

    eprintln!("[build.rs] Linking MC DLL (ptl AOT + spir64 JIT): {cmd:?}");
    let output = cmd
        .output()
        .unwrap_or_else(|e| panic!("Failed to run icpx linker at {icpx}: {e}"));
    if !output.status.success() {
        panic!(
            "icpx link (MC DLL) failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
    eprintln!("[build.rs] MC DLL compiled: {}", dll_file.display());

    // Copy to target/$profile (and deps/, examples/) next to laiath_kernels so
    // executables find it at runtime. OUT_DIR = target/$profile/build/<pkg-hash>/out.
    let target_dir = out_dir
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let file_name = os::shared_lib_filename(DLL_NAME);
    let dst = target_dir.join(&file_name);
    std::fs::copy(&dll_file, &dst)
        .unwrap_or_else(|e| panic!("Failed to copy MC DLL to {}: {}", dst.display(), e));
    eprintln!("[build.rs] MC DLL copied to: {}", dst.display());
    for sub in ["deps", "examples"] {
        let dir = target_dir.join(sub);
        if dir.exists() {
            let _ = std::fs::copy(&dll_file, dir.join(&file_name));
        }
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=dylib={DLL_NAME}");
}

/// Copy of laiath-kernels/build.rs `find_icpx`.
fn find_icpx() -> String {
    if let Ok(root) = env::var("ONEAPI_ROOT") {
        let icpx = PathBuf::from(&root)
            .join("compiler")
            .join("latest")
            .join("bin")
            .join(os::icpx_exe_name());
        if icpx.exists() {
            return icpx.to_string_lossy().into_owned();
        }
    }
    if let Some(default) = os::default_icpx_path() {
        if default.exists() {
            return default.to_string_lossy().into_owned();
        }
    }
    "icpx".to_string()
}

/// Copy of laiath-kernels/build.rs `find_oneapi_lib`.
fn find_oneapi_lib() -> String {
    if let Ok(root) = env::var("ONEAPI_ROOT") {
        let lib = PathBuf::from(&root).join("compiler").join("latest").join("lib");
        if lib.exists() {
            return lib.to_string_lossy().into_owned();
        }
    }
    let default = r"C:\Program Files (x86)\Intel\oneAPI\compiler\latest\lib";
    if PathBuf::from(default).exists() {
        return default.to_string();
    }
    panic!("Cannot find Intel oneAPI lib directory. Set ONEAPI_ROOT environment variable.");
}
