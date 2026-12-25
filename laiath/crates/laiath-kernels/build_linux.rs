// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Linux-specific pieces of the laiath-kernels SYCL build script.
//!
//! Mirrors `build_windows.rs`'s surface: `build.rs` keeps the shared
//! skeleton and calls into this module only for the parts that differ on
//! Linux — ELF shared-object naming/PIC, no import-lib concept, `$ORIGIN`
//! rpath for sibling `.so` resolution, and resolving oneDNN from the oneAPI
//! toolkit install rather than a committed prebuilt.

use std::path::{Path, PathBuf};

pub fn shared_lib_filename(base: &str) -> String {
    format!("lib{base}.so")
}

/// ELF shared objects need position-independent code at compile time.
pub fn extra_compile_args() -> Vec<String> {
    vec!["-fPIC".to_string()]
}

/// Host-side exploit-mitigation compile flags.
///
/// - `-fstack-protector-strong`: canary check stops stack buffer overwrites
///   from replacing return addresses.
/// - `-D_FORTIFY_SOURCE=2`: bounds-checks unchecked libc buffer calls
///   (memcpy, strcpy, ...) when the size is known; needs optimisation (-O2/-O3).
/// - `-fcf-protection=full`: indirect-branch and return-address tracking
///   (IBT/SHSTK) against indirect-call and return hijacking.
///
/// All flags are host-only: each compile flag is preceded by `-Xarch_host` and
/// each link flag is passed through `-Wl,`, so the spir64/spir64_gen device
/// code and the device link are unchanged.
pub fn hardening_compile_args() -> Vec<String> {
    let mut args = Vec::new();
    for flag in [
        "-fstack-protector-strong",
        "-D_FORTIFY_SOURCE=2",
        "-fcf-protection=full",
    ] {
        args.push("-Xarch_host".to_string());
        args.push(flag.to_string());
    }
    args
}

/// Host-side exploit-mitigation link flags.
///
/// - `-z relro` and `-z now`: resolve all symbols at load and make the GOT
///   read-only afterwards, so it cannot be overwritten.
/// - `-z noexecstack`: the stack is not executable.
///
/// All flags are host-only: each compile flag is preceded by `-Xarch_host` and
/// each link flag is passed through `-Wl,`, so the spir64/spir64_gen device
/// code and the device link are unchanged.
pub fn hardening_link_args() -> Vec<String> {
    vec![
        "-Wl,-z,relro".to_string(),
        "-Wl,-z,now".to_string(),
        "-Wl,-z,noexecstack".to_string(),
        // Fail the link if any input object lacks the IBT/SHSTK property: the
        // .so carries the x86 CET note only when every input does (ld ANDs it).
        "-Wl,-z,cet-report=error".to_string(),
    ]
}

/// Link the device images through `-fsycl-link` objects and then do a plain
/// host link (no `-fsycl`), instead of letting one `icpx -fsycl -shared` run
/// the device link.
///
/// Why: the SYCL driver wraps the device images in an LLVM-IR module
/// (`clang-offload-wrapper`) and compiles that module (`-x ir`) to the object
/// that registers the images. An IR input ignores `-fcf-protection` (the
/// property note comes from module flags the wrapper module does not carry),
/// so that object has no `.note.gnu.property`, and ld drops the IBT/SHSTK
/// property of the whole shared object (the property is the AND over all
/// inputs). In the one-step link the wrapper compile is a fixed
/// `clang -c wrapper.bc -fPIC` that takes no extra flags; a `-fsycl-link` step
/// forwards our flags to it (`devlink_host_args`) and leaves the object on
/// disk, so `mark_devlink_cet` can add the property. The device bundles in the
/// TU objects are `SHF_EXCLUDE` sections, so the plain host link drops them.
pub const SPLIT_DEVICE_LINK: bool = true;

/// Host flags for the `-fsycl-link` device-link steps. They reach only the x86
/// wrapper compile (the device sub-steps take no clang flags).
/// - `-fPIC`: else the wrapper is `-mrelocation-model static` and its absolute
///   relocations in `.text.startup` leave TEXTREL in the shared object.
/// - `-mllvm -x86-indirect-branch-tracking`: endbr64 at the entry of the
///   wrapper's two functions (`sycl.descriptor_reg` / `_unreg`, called through
///   `.init_array` / `.fini_array`); the backend pass runs on IR input, where
///   `-fcf-protection` does not.
pub fn devlink_host_args() -> Vec<String> {
    vec![
        "-fPIC".to_string(),
        "-mllvm".to_string(),
        "-x86-indirect-branch-tracking".to_string(),
    ]
}

/// Give a `-fsycl-link` output object the IBT/SHSTK property note:
/// `ld -r -z ibt -z shstk` over the one object, replacing it. Correct only
/// because the object's code is built with `devlink_host_args` (endbr64 at
/// every function entry; plain call/ret, so shadow-stack compatible), so the
/// pads are checked first (`check_endbr_entries`): if the compiler ever stops
/// honouring `-x86-indirect-branch-tracking`, the build fails instead of
/// marking code with no pads as IBT. `ld` and `objdump` are the ones icpx
/// itself uses (`icpx -print-prog-name=ld`).
pub fn mark_devlink_cet(icpx: &str, obj: &Path) -> Result<(), String> {
    let ld = icpx_prog(icpx, "ld");
    check_endbr_entries(&icpx_prog(icpx, "objdump"), obj)?;
    let tmp = obj.with_extension("cet.tmp");
    let out = std::process::Command::new(&ld)
        .args(["-r", "-z", "ibt", "-z", "shstk"])
        .arg(obj)
        .arg("-o")
        .arg(&tmp)
        .output()
        .map_err(|e| format!("cannot run {ld} -r for {}: {e}", obj.display()))?;
    if !out.status.success() {
        return Err(format!(
            "{ld} -r -z ibt -z shstk {} failed: {}",
            obj.display(),
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    std::fs::rename(&tmp, obj).map_err(|e| format!("rename {}: {e}", tmp.display()))
}

/// The binutils program `name` the compiler driver would run
/// (`icpx -print-prog-name=<name>`), or plain `name` from PATH if the driver
/// gives no answer.
pub fn icpx_prog(icpx: &str, name: &str) -> String {
    std::process::Command::new(icpx)
        .arg(format!("-print-prog-name={name}"))
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| name.to_string())
}

/// Every function in every executable section of `obj` must start with
/// `endbr64`; an object with no function at all is also an error (the
/// wrapper always has its register/unregister pair).
pub fn check_endbr_entries(objdump: &str, obj: &Path) -> Result<(), String> {
    let out = std::process::Command::new(objdump)
        .args(["-d", "--no-show-raw-insn"])
        .arg(obj)
        .output()
        .map_err(|e| format!("cannot run {objdump} -d for {}: {e}", obj.display()))?;
    if !out.status.success() {
        return Err(format!(
            "{objdump} -d {} failed: {}",
            obj.display(),
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let missing = functions_without_endbr(&String::from_utf8_lossy(&out.stdout));
    match missing {
        Ok(v) if v.is_empty() => Ok(()),
        Ok(v) => Err(format!(
            "{}: function(s) without endbr64 at entry: {} (refusing to mark the object IBT)",
            obj.display(),
            v.join(", ")
        )),
        Err(e) => Err(format!("{}: {e}", obj.display())),
    }
}

/// From `objdump -d --no-show-raw-insn` text: the functions whose first
/// instruction is not `endbr64`. Err when the text holds no function.
pub fn functions_without_endbr(dump: &str) -> Result<Vec<String>, String> {
    let mut missing = Vec::new();
    let mut seen = 0usize;
    let mut current: Option<String> = None;
    for line in dump.lines() {
        let t = line.trim();
        // "0000000000000000 <sycl.descriptor_reg>:"
        if t.ends_with(">:") && t.contains(" <") && !line.starts_with(char::is_whitespace) {
            if let Some(name) = current.take() {
                missing.push(name); // previous function had no instruction line
            }
            let name = t[t.find('<').unwrap_or(0) + 1..t.len() - 2].to_string();
            current = Some(name);
            seen += 1;
            continue;
        }
        // first instruction line of the current function: "   0:\tendbr64"
        if let Some(name) = current.as_ref() {
            if let Some((addr, insn)) = t.split_once(':') {
                if !addr.is_empty() && addr.chars().all(|c| c.is_ascii_hexdigit()) {
                    if insn.split_whitespace().next() != Some("endbr64") {
                        missing.push(name.clone());
                    }
                    current = None;
                }
            }
        }
    }
    if let Some(name) = current {
        missing.push(name);
    }
    if seen == 0 {
        return Err("objdump shows no function".to_string());
    }
    Ok(missing)
}

pub fn icpx_exe_name() -> &'static str {
    "icpx"
}

pub fn default_icpx_path() -> Option<PathBuf> {
    // No hardcoded default — Linux CI always sets ONEAPI_ROOT via
    // setvars.sh, and the final PATH lookup ("icpx") covers a bare-metal dev
    // box with the compiler already on PATH.
    None
}

/// ELF has no import-lib concept — nothing extra to link for the main .so.
pub fn main_dll_extra_link_args(_implib_file: &Path) -> Vec<String> {
    Vec::new()
}

/// The LGRF satellite .so needs `$ORIGIN` on its rpath so the dynamic linker
/// finds the main .so sitting next to it without requiring LD_LIBRARY_PATH.
pub fn lgrf_extra_link_args(_lgrf_implib: &Path) -> Vec<String> {
    vec!["-Wl,-rpath,$ORIGIN".to_string()]
}

/// LGRF's host link resolves `laiath_get_active_queue_ptr()` directly
/// against the main .so — ELF can link a shared object directly, no
/// import-lib indirection needed.
pub fn main_link_target<'a>(_main_implib: &'a Path, main_dll_file: &'a Path) -> &'a Path {
    main_dll_file
}

/// The oneAPI Docker image's own libdnnl.so resolves through the normal
/// dynamic linker path (rpath/LD_LIBRARY_PATH from setvars.sh) — no
/// co-location next to the binary needed, unlike Windows' DLL search order.
pub fn post_link_main_dll(
    _target_dir: &Path,
    _dnnl_root: &str,
    _dnnl_version: &str,
    _deps_dir: &Path,
) {
}

/// Standard install location for oneDNN under a Linux oneAPI toolkit
/// install, used when `ONEAPI_ROOT` is unset. Called only after
/// `find_dnnl_root()`'s `DNNL_ROOT` override and `ONEAPI_ROOT`-relative
/// checks have already come up empty.
pub fn default_dnnl_root() -> PathBuf {
    PathBuf::from("/opt/intel/oneapi/dnnl/latest")
}
