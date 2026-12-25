// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Runtime-loaded binding to the embargoed NPU device DLL (plan.md §4.1).
//!
//! The engine never links the device DLL: `NpuDevice::load` opens it with
//! `libloading` and resolves the six `lnd_*` symbols. The `#[repr(C)]` structs
//! below mirror `laiath_npu_device.h` (x64 layout).

use std::ffi::{c_char, c_void, OsStr, OsString};
use std::path::{Path, PathBuf};

pub const LND_ABI_VERSION: u32 = 1;

pub const LND_OK: i32 = 0;
pub const LND_EINVAL: i32 = -1;
pub const LND_EOPEN: i32 = -2;
pub const LND_EDEVICE: i32 = -3;
pub const LND_EPOISONED: i32 = -4;
pub const LND_ECTX: i32 = -5;

/// `lnd_open` flag: manifest + GGUF source matching only, no device.
pub const LND_OPEN_NO_DEVICE: u32 = 1;

pub const ENV_DLL: &str = "LAIATH_NPU_DEVICE_DLL";
pub const ENV_ARTIFACT_DIR: &str = "LAIATH_NPU_ARTIFACT_DIR";

#[cfg(windows)]
const DLL_NAME: &str = "laiath_npu_device.dll";
#[cfg(all(not(windows), target_os = "macos"))]
const DLL_NAME: &str = "liblaiath_npu_device.dylib";
#[cfg(all(not(windows), not(target_os = "macos")))]
const DLL_NAME: &str = "liblaiath_npu_device.so";

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LndOpenParams {
    pub struct_size: usize,
    pub manifest_path: *const c_char,
    pub gguf_path: *const c_char,
    pub n_ctx: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LndInfo {
    pub struct_size: usize,
    pub vocab: u32,
    pub n_ctx: u32,
    pub max_prefill_tokens: u32,
    pub n_sources: u32,
    pub arch: [c_char; 64],
    pub device: [c_char; 64],
}

impl LndInfo {
    fn zeroed() -> Self {
        LndInfo {
            struct_size: std::mem::size_of::<LndInfo>(),
            vocab: 0,
            n_ctx: 0,
            max_prefill_tokens: 0,
            n_sources: 0,
            arch: [0; 64],
            device: [0; 64],
        }
    }
}

/// Owned, safe copy of `lnd_info`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceInfo {
    pub vocab: u32,
    pub n_ctx: u32,
    pub max_prefill_tokens: u32,
    pub n_sources: u32,
    pub arch: String,
    pub device: String,
}

/// A device-side failure: the `LND_*` code plus the device message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceError {
    pub code: i32,
    pub msg: String,
}

impl std::fmt::Display for DeviceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "({}): {}", self.code, self.msg)
    }
}

type FnAbiVersion = unsafe extern "C" fn() -> u32;
type FnOpen = unsafe extern "C" fn(
    *const LndOpenParams,
    *mut *mut c_void,
    *mut c_char,
    usize,
) -> i32;
type FnGetInfo = unsafe extern "C" fn(*const c_void, *mut LndInfo) -> i32;
type FnEval = unsafe extern "C" fn(
    *mut c_void,
    *const u32,
    usize,
    usize,
    *mut f32,
    usize,
    *mut c_char,
    usize,
) -> i32;
type FnReset = unsafe extern "C" fn(*mut c_void) -> i32;
type FnClose = unsafe extern "C" fn(*mut c_void);

const ERR_BUF: usize = 512;

fn c_chars_to_string(buf: &[c_char]) -> String {
    let bytes: Vec<u8> = buf.iter().take_while(|&&c| c != 0).map(|&c| c as u8).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

fn err_text(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

/// Device DLL path: env `LAIATH_NPU_DEVICE_DLL` wins, else `<exe dir>/<dll name>`.
pub fn dll_path_from(env: Option<OsString>, exe_dir: &Path) -> PathBuf {
    match env {
        Some(v) if !v.is_empty() => PathBuf::from(v),
        _ => exe_dir.join(DLL_NAME),
    }
}

/// Artifact dir: env `LAIATH_NPU_ARTIFACT_DIR` wins, else `<exe dir>/npu`.
pub fn artifact_dir_from(env: Option<OsString>, exe_dir: &Path) -> PathBuf {
    match env {
        Some(v) if !v.is_empty() => PathBuf::from(v),
        _ => exe_dir.join("npu"),
    }
}

fn exe_dir() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("."))
}

pub fn resolve_dll_path() -> PathBuf {
    dll_path_from(std::env::var_os(ENV_DLL), &exe_dir())
}

pub fn resolve_artifact_dir() -> PathBuf {
    artifact_dir_from(std::env::var_os(ENV_ARTIFACT_DIR), &exe_dir())
}

/// Absolute form of `p` for error text (no filesystem access needed).
pub fn absolute(p: &Path) -> PathBuf {
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        std::env::current_dir().map(|d| d.join(p)).unwrap_or_else(|_| p.to_path_buf())
    }
}

pub fn missing_dll_message(path: &Path) -> String {
    format!(
        "NPU engine: device DLL not found at {} (set {})",
        absolute(path).display(),
        ENV_DLL
    )
}

pub fn cannot_load_message(path: &Path, reason: &str) -> String {
    format!("NPU engine: cannot load {}: {}", absolute(path).display(), reason)
}

pub fn abi_mismatch_reason(got: u32) -> String {
    format!("lnd_abi_version() returned {got}, expected {LND_ABI_VERSION}")
}

/// The loaded device DLL plus (after `open`) its one session.
pub struct NpuDevice {
    _lib: libloading::Library,
    open_fn: FnOpen,
    get_info_fn: FnGetInfo,
    eval_fn: FnEval,
    reset_fn: FnReset,
    close_fn: FnClose,
    session: *mut c_void,
}

// One worker thread owns the device (plan.md §4.3); the raw session pointer is
// never shared.
unsafe impl Send for NpuDevice {}

#[cfg(windows)]
fn open_library(path: &Path) -> Result<libloading::Library, libloading::Error> {
    // SAFETY: loading a DLL runs its initialisers; the path is the operator's
    // chosen device DLL.
    unsafe {
        libloading::os::windows::Library::load_with_flags(
            OsStr::new(absolute(path).as_os_str()),
            libloading::os::windows::LOAD_WITH_ALTERED_SEARCH_PATH,
        )
        .map(libloading::Library::from)
    }
}

#[cfg(not(windows))]
fn open_library(path: &Path) -> Result<libloading::Library, libloading::Error> {
    unsafe { libloading::Library::new(OsStr::new(path.as_os_str())) }
}

impl NpuDevice {
    /// Load the DLL, resolve the six symbols, check the ABI version. On
    /// failure returns the full `NPU engine: ...` message of plan.md §4.2.
    pub fn load(path: &Path) -> Result<NpuDevice, String> {
        if !path.is_file() {
            return Err(missing_dll_message(path));
        }
        let lib = open_library(path).map_err(|e| cannot_load_message(path, &e.to_string()))?;
        macro_rules! sym {
            ($name:literal, $ty:ty) => {{
                // SAFETY: the symbol type is the declared C signature of §4.1.
                let s: libloading::Symbol<'_, $ty> = unsafe { lib.get($name) }
                    .map_err(|e| cannot_load_message(path, &format!("missing symbol: {e}")))?;
                *s
            }};
        }
        let abi_fn: FnAbiVersion = sym!(b"lnd_abi_version\0", FnAbiVersion);
        let open_fn: FnOpen = sym!(b"lnd_open\0", FnOpen);
        let get_info_fn: FnGetInfo = sym!(b"lnd_get_info\0", FnGetInfo);
        let eval_fn: FnEval = sym!(b"lnd_eval\0", FnEval);
        let reset_fn: FnReset = sym!(b"lnd_reset\0", FnReset);
        let close_fn: FnClose = sym!(b"lnd_close\0", FnClose);
        let got = unsafe { abi_fn() };
        if got != LND_ABI_VERSION {
            return Err(cannot_load_message(path, &abi_mismatch_reason(got)));
        }
        Ok(NpuDevice {
            _lib: lib,
            open_fn,
            get_info_fn,
            eval_fn,
            reset_fn,
            close_fn,
            session: std::ptr::null_mut(),
        })
    }

    /// `lnd_open`; stores the session on success.
    pub fn open(
        &mut self,
        manifest_path: &Path,
        gguf_path: &str,
        n_ctx: u32,
        flags: u32,
    ) -> Result<(), DeviceError> {
        let to_c = |s: &str| {
            std::ffi::CString::new(s).map_err(|_| DeviceError {
                code: LND_EINVAL,
                msg: "path contains an interior NUL".to_string(),
            })
        };
        let manifest = to_c(&manifest_path.to_string_lossy())?;
        let gguf = to_c(gguf_path)?;
        let params = LndOpenParams {
            struct_size: std::mem::size_of::<LndOpenParams>(),
            manifest_path: manifest.as_ptr(),
            gguf_path: gguf.as_ptr(),
            n_ctx,
            flags,
        };
        let mut session: *mut c_void = std::ptr::null_mut();
        let mut err = [0u8; ERR_BUF];
        let code = unsafe {
            (self.open_fn)(&params, &mut session, err.as_mut_ptr() as *mut c_char, ERR_BUF)
        };
        if code != LND_OK {
            return Err(DeviceError { code, msg: err_text(&err) });
        }
        self.session = session;
        Ok(())
    }

    fn require_session(&self) -> Result<(), DeviceError> {
        if self.session.is_null() {
            Err(DeviceError { code: LND_EINVAL, msg: "device session is not open".to_string() })
        } else {
            Ok(())
        }
    }

    pub fn info(&self) -> Result<DeviceInfo, DeviceError> {
        self.require_session()?;
        let mut raw = LndInfo::zeroed();
        let code = unsafe { (self.get_info_fn)(self.session, &mut raw) };
        if code != LND_OK {
            return Err(DeviceError { code, msg: "lnd_get_info failed".to_string() });
        }
        Ok(DeviceInfo {
            vocab: raw.vocab,
            n_ctx: raw.n_ctx,
            max_prefill_tokens: raw.max_prefill_tokens,
            n_sources: raw.n_sources,
            arch: c_chars_to_string(&raw.arch),
            device: c_chars_to_string(&raw.device),
        })
    }

    /// Evaluate `tokens` at position `pos`; `logits` receives the last
    /// token's logits (`logits.len()` = vocab).
    pub fn eval(&mut self, tokens: &[u32], pos: usize, logits: &mut [f32]) -> Result<(), DeviceError> {
        self.require_session()?;
        let mut err = [0u8; ERR_BUF];
        let code = unsafe {
            (self.eval_fn)(
                self.session,
                tokens.as_ptr(),
                tokens.len(),
                pos,
                logits.as_mut_ptr(),
                logits.len(),
                err.as_mut_ptr() as *mut c_char,
                ERR_BUF,
            )
        };
        if code != LND_OK {
            return Err(DeviceError { code, msg: err_text(&err) });
        }
        Ok(())
    }

    pub fn reset(&mut self) -> Result<(), DeviceError> {
        self.require_session()?;
        let code = unsafe { (self.reset_fn)(self.session) };
        if code != LND_OK {
            return Err(DeviceError { code, msg: "lnd_reset failed".to_string() });
        }
        Ok(())
    }
}

impl Drop for NpuDevice {
    fn drop(&mut self) {
        if !self.session.is_null() {
            unsafe { (self.close_fn)(self.session) };
            self.session = std::ptr::null_mut();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn repr_c_layout_matches_header_x64() {
        #[cfg(target_pointer_width = "64")]
        {
            assert_eq!(size_of::<LndOpenParams>(), 32);
            assert_eq!(offset_of!(LndOpenParams, struct_size), 0);
            assert_eq!(offset_of!(LndOpenParams, manifest_path), 8);
            assert_eq!(offset_of!(LndOpenParams, gguf_path), 16);
            assert_eq!(offset_of!(LndOpenParams, n_ctx), 24);
            assert_eq!(offset_of!(LndOpenParams, flags), 28);
            assert_eq!(size_of::<LndInfo>(), 152);
            assert_eq!(offset_of!(LndInfo, struct_size), 0);
            assert_eq!(offset_of!(LndInfo, vocab), 8);
            assert_eq!(offset_of!(LndInfo, n_ctx), 12);
            assert_eq!(offset_of!(LndInfo, max_prefill_tokens), 16);
            assert_eq!(offset_of!(LndInfo, n_sources), 20);
            assert_eq!(offset_of!(LndInfo, arch), 24);
            assert_eq!(offset_of!(LndInfo, device), 88);
        }
    }

    #[test]
    fn codes_match_header() {
        assert_eq!(
            (LND_OK, LND_EINVAL, LND_EOPEN, LND_EDEVICE, LND_EPOISONED, LND_ECTX),
            (0, -1, -2, -3, -4, -5)
        );
        assert_eq!(LND_OPEN_NO_DEVICE, 1);
    }

    #[test]
    fn dll_path_env_wins_else_exe_dir() {
        let exe = Path::new("/some/exe/dir");
        assert_eq!(
            dll_path_from(Some(OsString::from("/x/custom.dll")), exe),
            PathBuf::from("/x/custom.dll")
        );
        assert_eq!(dll_path_from(None, exe), exe.join(DLL_NAME));
        assert_eq!(dll_path_from(Some(OsString::new()), exe), exe.join(DLL_NAME));
        assert_eq!(
            artifact_dir_from(Some(OsString::from("/art")), exe),
            PathBuf::from("/art")
        );
        assert_eq!(artifact_dir_from(None, exe), exe.join("npu"));
    }

    #[test]
    fn missing_dll_error_names_absolute_path() {
        let p = std::env::temp_dir().join("laiath_npu_no_such_dir").join("nope.dll");
        let err = match NpuDevice::load(&p) {
            Ok(_) => panic!("load of a missing DLL must fail"),
            Err(e) => e,
        };
        assert_eq!(
            err,
            format!(
                "NPU engine: device DLL not found at {} (set LAIATH_NPU_DEVICE_DLL)",
                p.display()
            )
        );
        assert!(absolute(&p).is_absolute());
        // A relative path is printed in absolute form.
        let rel = missing_dll_message(Path::new("rel/none.dll"));
        let shown = rel
            .strip_prefix("NPU engine: device DLL not found at ")
            .unwrap()
            .strip_suffix(" (set LAIATH_NPU_DEVICE_DLL)")
            .unwrap();
        assert!(Path::new(shown).is_absolute(), "{rel}");
    }

    #[test]
    fn abi_mismatch_message_text() {
        let p = Path::new("/d/dev.dll");
        let msg = cannot_load_message(p, &abi_mismatch_reason(7));
        assert!(msg.starts_with("NPU engine: cannot load "), "{msg}");
        assert!(msg.ends_with(": lnd_abi_version() returned 7, expected 1"), "{msg}");
    }

    #[test]
    fn err_buffer_decoding_stops_at_nul() {
        let mut b = [0u8; 16];
        b[..3].copy_from_slice(b"bad");
        assert_eq!(err_text(&b), "bad");
        assert_eq!(err_text(b"full"), "full");
    }
}
