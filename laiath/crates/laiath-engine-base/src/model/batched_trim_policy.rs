// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Pure, cfg-free policy functions of the batched-path trim task
//! (`10-30-batched-path-trim`). No GPU types: unit-testable without sycl.

use std::cell::Cell;

/// How a GPU session cache initialises its GDN recurrent/conv state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GdnInit {
    /// Upload the host Session state and convert the bf16 shadows (legacy).
    Upload,
    /// The first forward overwrites all GDN device state; skip upload/convert.
    DeviceOverwritten,
}

/// What the constructor must do for GDN state buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GdnInitPlan {
    pub upload_state: bool,
    pub upload_conv: bool,
    pub convert_bf16: bool,
}

pub fn gdn_init_plan(init: GdnInit, kv_is_bf16: bool) -> GdnInitPlan {
    match init {
        GdnInit::Upload => GdnInitPlan {
            upload_state: true,
            upload_conv: true,
            convert_bf16: kv_is_bf16,
        },
        GdnInit::DeviceOverwritten => GdnInitPlan {
            upload_state: false,
            upload_conv: false,
            convert_bf16: false,
        },
    }
}

/// Resident-GDN arm needs a non-empty group with every member `len >= conv_pad`.
pub fn resident_gdn_ok(lens: &[usize], conv_pad: usize) -> bool {
    !lens.is_empty() && lens.iter().all(|&l| l >= conv_pad)
}

/// Element offset of a member's last row in a `[m_total, hidden]` buffer.
pub fn last_row_elem_offset(row0: usize, len: usize, hidden: usize) -> usize {
    (row0 + len - 1) * hidden
}

/// Multi-row lm_head kernel limit (`m <= 15` SOA multi-m arm).
const LM_HEAD_MAX_M: usize = 15;

/// Multi-row lm_head is usable for 2..=15 members, a bf16 staging buffer and an
/// output region of at least `n_seq * vocab` floats.
pub fn lm_head_multi_ok(n_seq: usize, vocab: usize, region_len: usize, has_bf16: bool) -> bool {
    has_bf16 && (2..=LM_HEAD_MAX_M).contains(&n_seq) && region_len >= n_seq * vocab
}

/// Batched GDN projections: more than one member, all `len > 1`, and the bf16
/// GDN prefill path is possible.
pub fn gdn_proj_batch_ok(lens: &[usize], possible: bool) -> bool {
    possible && lens.len() > 1 && lens.iter().all(|&l| l > 1)
}

thread_local! {
    static GDN_PROJ_PREDONE: Cell<bool> = const { Cell::new(false) };
}

/// True while a [`PredoneGuard`] lives on this thread: the GDN projections
/// (steps 1-4) were already computed for the whole group.
pub fn gdn_proj_predone() -> bool {
    GDN_PROJ_PREDONE.with(|c| c.get())
}

/// RAII setter of the thread-local predone flag; Drop clears it (Ok, Err, panic).
pub struct PredoneGuard(());

impl PredoneGuard {
    pub fn set() -> Self {
        GDN_PROJ_PREDONE.with(|c| c.set(true));
        PredoneGuard(())
    }
}

impl Drop for PredoneGuard {
    fn drop(&mut self) {
        GDN_PROJ_PREDONE.with(|c| c.set(false));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn gdn_init_plan() {
        for bf in [false, true] {
            let u = super::gdn_init_plan(GdnInit::Upload, bf);
            assert!(u.upload_state && u.upload_conv);
            assert_eq!(u.convert_bf16, bf);
            let d = super::gdn_init_plan(GdnInit::DeviceOverwritten, bf);
            assert!(!d.upload_state && !d.upload_conv && !d.convert_bf16);
        }
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn resident_gdn_ok() {
        use super::resident_gdn_ok as f;
        assert!(f(&[89, 89, 89, 89], 3));
        assert!(f(&[517, 517, 517, 517], 3));
        assert!(!f(&[2, 517], 3));
        assert!(f(&[3, 517], 3));
        assert!(f(&[89], 3));
        assert!(!f(&[], 3));
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn last_row_elem_offset() {
        use super::last_row_elem_offset as f;
        assert_eq!(f(0, 89, 2560), 88 * 2560);
        assert_eq!(f(89, 89, 2560), 177 * 2560);
        assert_eq!(f(267, 517, 2560), 783 * 2560);
        assert_eq!(f(178, 1, 2560), 178 * 2560);
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn lm_head_multi_ok() {
        use super::lm_head_multi_ok as f;
        let v = 248320;
        assert!(f(4, v, 4 * v, true));
        assert!(f(4, v, 10 * v, true));
        assert!(!f(4, v, 4 * v - 1, true));
        assert!(!f(4, v, 4 * v, false));
        assert!(!f(1, v, 4 * v, true));
        assert!(!f(16, v, 100 * v, true));
        assert!(f(15, v, 15 * v, true));
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn gdn_proj_batch_ok() {
        use super::gdn_proj_batch_ok as f;
        assert!(f(&[89, 89, 89, 89], true));
        assert!(f(&[2, 517], true));
        assert!(!f(&[1, 517], true));
        assert!(!f(&[89, 89], false));
        assert!(!f(&[89], true));
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn gdn_proj_predone_guard() {
        assert!(!gdn_proj_predone());
        {
            let _g = PredoneGuard::set();
            assert!(gdn_proj_predone());
        }
        assert!(!gdn_proj_predone());

        let r: Result<(), ()> = {
            let _g = PredoneGuard::set();
            assert!(gdn_proj_predone());
            Err(())
        };
        assert!(r.is_err());
        assert!(!gdn_proj_predone());

        let caught = std::panic::catch_unwind(|| {
            let _g = PredoneGuard::set();
            panic!("boom");
        });
        assert!(caught.is_err());
        assert!(!gdn_proj_predone());
        // a following call on the same thread still sees false
        assert!(!gdn_proj_predone());
    }

    fn read_rs(p: &std::path::Path, out: &mut Vec<(std::path::PathBuf, String)>) {
        if p.is_dir() {
            for e in std::fs::read_dir(p).unwrap() {
                read_rs(&e.unwrap().path(), out);
            }
        } else if p.extension().is_some_and(|e| e == "rs") {
            out.push((p.to_path_buf(), std::fs::read_to_string(p).unwrap()));
        }
    }

    fn code_lines(s: &str) -> impl Iterator<Item = (usize, &str)> {
        s.lines().enumerate().filter(|(_, l)| !l.trim_start().starts_with("//"))
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn gdn_overwritten_callers_audit() {
        // Embedded at compile time: the nightly Kernel ULT runs this exe on another box, where the
        // CARGO_MANIFEST_DIR path baked into it can hold a different checkout.
        let src = include_str!("../../../laiath-engine/src/state.rs");
        let lines: Vec<&str> = src.lines().collect();
        let calls: Vec<usize> = code_lines(src)
            .filter(|(_, l)| l.contains("from_session_with_paged_gdn_overwritten("))
            .map(|(i, _)| i)
            .collect();
        assert_eq!(calls.len(), 1, "exactly one call, got {calls:?}");
        let c = calls[0];
        let start = (0..=c)
            .rev()
            .find(|&i| lines[i].trim_start().starts_with("impl ") && lines[i].contains("GroupHost for "))
            .expect("enclosing GroupHost impl");
        assert!(lines[start].contains("GroupDriverHost"), "call is in: {}", lines[start]);
        let indent = lines[start].len() - lines[start].trim_start().len();
        let end = (start + 1..lines.len())
            .find(|&i| lines[i].starts_with(&format!("{}}}", " ".repeat(indent))))
            .expect("impl end");
        assert!(c < end, "call outside the impl block");
        // park_cold_window keeps the upload constructor
        let pf = lines.iter().position(|l| l.contains("fn park_cold_window(")).expect("park_cold_window");
        let pind = lines[pf].len() - lines[pf].trim_start().len();
        let pend = (pf + 1..lines.len())
            .find(|&i| lines[i].starts_with(&format!("{}}}", " ".repeat(pind))))
            .expect("fn end");
        let body = lines[pf..pend].join("\n");
        assert!(body.contains("from_session_with_paged("));
        assert!(!body.contains("_gdn_overwritten"));
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn gdn_host_readers_audit() {
        let base = &laiath_test_meta::manifest_dir!();
        // This audit walks directories, so it reads the tree at the baked path (or $LAIATH_CRATES_DIR). On a
        // box that runs a prebuilt exe (nightly Kernel ULT) that path can hold another checkout:
        // scanning it would judge foreign code. Skip unless the tree is the one this exe was built from.
        let own = std::fs::read_to_string(base.join("src/model/batched_trim_policy.rs")).unwrap_or_default();
        if own != include_str!("batched_trim_policy.rs") {
            eprintln!("SKIP: source tree at {} is not the tree this test exe was built from", base.display());
            return;
        }
        let allow = [
            "forward/qwen/prefill.rs",
            "forward/qwen/prefill_multi.rs",
            "forward/qwen/decode.rs",
            "forward/qwen/streaming.rs",
            "session_cache.rs",
        ];
        let mut files = Vec::new();
        read_rs(&base.join("src"), &mut files);
        for (p, s) in &files {
            if p.ends_with("batched_trim_policy.rs") {
                continue; // this audit's own patterns
            }
            let hit = code_lines(s).any(|(_, l)| l.contains(".gdn_state(") || l.contains(".gdn_conv_state("));
            if hit {
                let ps = p.to_string_lossy().replace('\\', "/");
                assert!(allow.iter().any(|a| ps.ends_with(a)), "unlisted host GDN reader: {ps}");
            }
        }
        let mut eng = Vec::new();
        read_rs(&base.join("../laiath-engine/src"), &mut eng);
        assert!(!eng.is_empty());
        for (p, s) in &eng {
            assert!(
                !code_lines(s).any(|(_, l)| l.contains(".gdn_state(") || l.contains(".gdn_conv_state(")),
                "host GDN reader in laiath-engine: {}",
                p.display()
            );
        }
    }
}
