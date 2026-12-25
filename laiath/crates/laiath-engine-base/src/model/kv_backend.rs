// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Per-KV-format dispatch trait — PR-5 of the peer-arch decompose epic
//! (issue #643).
//!
//! Today (`main` baseline): forward.rs has 22+ inline ladders of the form
//!
//! ```ignore
//! let is_tq_paged = use_paged
//!     && gc.kv_format == laiath_cache::KvFormat::TurboQuantK3V4
//!     && !gc.tq_skip_layers.contains(&fa_idx)
//!     && gc.fa_backing_tq.is_some();
//! if is_tq_paged { /* TQ-specific kernel ladder */ }
//! else if is_oscar_paged { /* OSCAR-specific */ }
//! else if use_paged { /* bf16 paged */ }
//! else if gc.kv_is_bf16 { /* bf16 flat */ }
//! else { /* legacy f32 */ }
//! ```
//!
//! Adding a new KV format = grep + edit 22 places + hope none was missed.
//! Two recently-shipped formats (TurboQuant k3v4 in #481, OSCAR INT2 in
//! #528) hit this pain repeatedly across follow-up PRs.
//!
//! PR-5 introduces the dispatcher trait surface. The trait is intentionally
//! empty in this commit — it appears as the destination so that the
//! migrations in subsequent PRs read as "lift the X branch into
//! `Bf16Backend::X` / `TurboQuantBackend::X` / `OscarBackend::X`" rather
//! than "where did this go".
//!
//! After the migration:
//!
//! ```ignore
//! match kv_backend(gc) {
//!     KvBackendKind::Bf16        => Bf16Backend::paged_prefill(...),
//!     KvBackendKind::TurboQuantK3V4 => TurboQuantBackend::paged_prefill(...),
//!     KvBackendKind::OscarInt2   => OscarBackend::paged_prefill(...),
//! }
//! ```
//!
//! Acceptance (issue #643): adding a hypothetical 4th format like GptqInt4
//! becomes one new file `kv_backend/gptq.rs` + one match arm per phase
//! method, instead of touching 22 sites across 9 functions.

/// Per-KV-format dispatcher.
///
/// Concrete impls (deferred): `Bf16Backend`, `TurboQuantBackend`,
/// `OscarBackend`. Each one supplies four phase methods —
/// `paged_prefill`, `paged_decode_sdp`, `paged_write`, `paged_read` —
/// once they're lifted out of forward.rs's inline ladders.
pub trait KvBackend {}

/// Tag for the active KV-format on a [`crate::cache::Session`].
///
/// Exists alongside `laiath_cache::KvFormat` (which is the canonical
/// load-time / config-time tag). The redundant peer here will be
/// reconciled when the trait methods land — for now the engine code
/// continues to dispatch on `laiath_cache::KvFormat`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvBackendKind {
    Bf16,
    TurboQuantK3V4,
    OscarInt2,
    /// qwen4exp compressed layout (raw K/V + index key + pooled key per 4 tokens);
    /// layout and selection bookkeeping live in `arch::qwen4exp_kv`.
    Qwen4expCompressed,
}
