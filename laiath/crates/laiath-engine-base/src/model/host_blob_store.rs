// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Host-RAM blob store (L4) — the host-RAM tier for the radix prefix
//! cache's evicted KV objects, KV SWA-window objects, and GDN snapshots.
//! See `docs/architecture/adr-host-kv-tier.md` §4 for the full design.
//!
//! **Wave 2 (this file):** a standalone, unit-testable byte-budgeted store.
//! NOT wired into radix/spill/restore/`state.rs` yet — that is Waves 3-5.
//! This file has no `laiath-cache` import and no radix-visible behavior.
//!
//! Deliberately mirrors `DiskBackingStore`'s public surface
//! (`disk_backing.rs:1265`, `:1490`, `:1523`) so the two tiers are
//! interchangeable from a caller's point of view (ADR §4.4).
//!
//! What this deliberately is NOT (ADR §4.2, §5.1 rule 1):
//! - No internal eviction policy — a "dumb byte bucket"; radix picks victims
//!   in later waves.
//! - No topology gate (`PlatformKind::IntegratedUMA` check). That decision
//!   belongs to the CALLER (a later wave, near `shared_kv_backing.rs`'s
//!   `kv_alloc` dispatch) — this file is pure-construct-and-use.
//! - No content-address dedup (ADR §4.3 point 4) — deferred; the
//!   `HostBlobId` (here: raw `u64`) -> blob indirection lets it be added
//!   later without touching callers.
//! - **Not** built on `expert_host_pool.rs`'s allocator (`malloc_shared`,
//!   migratable) — ADR §4.1 explains why that would silently re-introduce
//!   the exact bug PR #1459 fixed for the KV pool. This uses `HostBuffer`
//!   (`sycl::malloc_host`, pinned, non-migrating) instead.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;

use laiath_kernels::gpu::{host_available_memory_bytes, GpuError, HostBuffer};

/// Fixed pinned-host budget of the host KV tier (OQ-A placeholder, ADR §9(10)).
/// Shared by engine init (`lib.rs`) and the dGPU 3-tier host budget (`[moe_tiers]`).
pub const HOST_BLOB_STORE_BUDGET_BYTES: usize = 2 * 1024 * 1024 * 1024;

/// Mirrors `DiskKind` (`disk_backing.rs:56-95`) one-for-one so a host blob
/// can never be fed to a restore expecting a different shape (ADR §4.3
/// point 1 / §6.5(4)).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum HostBlobKind {
    /// KV object (FA-layer KV bytes, full prefix-shared payload).
    KvObject,
    /// SWA-WINDOW-ONLY KV object (Gemma4 per-chunk-boundary spill).
    KvSwaWindow,
    /// GDN recurrent + conv snapshot (fixed-size per model geometry).
    GdnSnapshot,
}

struct HostBlob {
    kind: HostBlobKind,
    buf: HostBuffer,
    len: usize,
}

/// Byte-budgeted host-RAM store for evicted KV/GDN payloads (L4, ADR §4.4).
/// A "dumb byte bucket" — see module doc for what it deliberately does NOT
/// do. `budget_bytes` is fixed at construction and never grown at runtime
/// (§5.1 rule 2).
pub struct HostBlobStore {
    budget_bytes: usize,
    used_bytes: AtomicUsize,
    blobs: Mutex<HashMap<u64, HostBlob>>,
    next_id: AtomicU64,
}

impl HostBlobStore {
    /// Safety factor for the pre-flight probe against real available host
    /// RAM (§5.1 rule 3, OQ-A): refuse construction if `budget_bytes`
    /// exceeds this fraction of currently-available host RAM.
    /// PLACEHOLDER — TODO: tune via A/B (ADR §9(10), §10 OQ-A); chosen
    /// conservatively so this store alone can never claim a majority of
    /// free host RAM at construction time.
    const MAX_BUDGET_FRACTION_OF_AVAILABLE: f64 = 0.5;

    /// Construct a store with a fixed `budget_bytes` cap. Returns `None`
    /// (refuses to construct) if the host-memory pre-flight probe is
    /// available and `budget_bytes` grossly exceeds available host RAM
    /// (§5.1 rule 3) — the caller is expected to log and run 2-tier (no
    /// host store) in that case. If the probe itself is unavailable
    /// (unsupported platform, or the read failed), construction proceeds —
    /// this rule guards against gross over-commit, it is not a hard
    /// platform requirement. Topology gating (`IntegratedUMA` vs
    /// `DiscreteVRAM`, §5.1 rule 1) is intentionally NOT done here; see
    /// module doc.
    pub fn new(budget_bytes: usize) -> Option<Self> {
        if let Some(avail) = host_available_memory_bytes() {
            let cap = (avail as f64 * Self::MAX_BUDGET_FRACTION_OF_AVAILABLE) as u64;
            if budget_bytes as u64 > cap {
                tracing::warn!(
                    event = "host_blob_store_refused",
                    budget_bytes,
                    available_bytes = avail,
                    "HostBlobStore budget exceeds safety fraction of available host RAM; refusing to construct (caller falls back to 2-tier)",
                );
                return None;
            }
        }
        // Byte budget computed once at construction and logged (reuse of
        // the `expert_host_pool.rs:645-651` pattern, ADR §4.2).
        tracing::info!(
            event = "host_blob_store_init",
            budget_bytes,
            "HostBlobStore budget set",
        );
        Some(Self {
            budget_bytes,
            used_bytes: AtomicUsize::new(0),
            blobs: Mutex::new(HashMap::new()),
            next_id: AtomicU64::new(1),
        })
    }

    /// Store `bytes` under `kind`. Returns `None` if it would exceed the
    /// budget — never allocates speculatively (§5.1 rule 2: "never
    /// allocate-and-hope"). Race-free under concurrent callers: the budget
    /// check-and-reserve is a CAS loop over `used_bytes`, so two concurrent
    /// `store()` calls racing for the last headroom cannot both be
    /// admitted past the budget.
    pub fn store(&self, kind: HostBlobKind, bytes: &[u8]) -> Option<u64> {
        self.store_with(
            kind,
            bytes.len(),
            |dst: &mut [std::mem::MaybeUninit<u8>]| -> Result<(), std::convert::Infallible> {
                for (d, s) in dst.iter_mut().zip(bytes) {
                    d.write(*s);
                }
                Ok(())
            },
        )
    }

    /// Reserve `len` bytes of budget, allocate the pinned buffer and let
    /// `fill` write straight into it (no intermediate host copy), then insert.
    /// Budget semantics as `store`; over budget returns `None` without calling
    /// `fill`; a `fill` error releases the reservation and returns `None`.
    /// `fill` receives the still-uninitialised buffer and must write all of it
    /// before returning `Ok`.
    pub fn store_with<E>(
        &self,
        kind: HostBlobKind,
        len: usize,
        fill: impl FnOnce(&mut [std::mem::MaybeUninit<u8>]) -> Result<(), E>,
    ) -> Option<u64> {
        let mut current = self.used_bytes.load(Ordering::Acquire);
        loop {
            let new_used = current.checked_add(len)?;
            if new_used > self.budget_bytes {
                return None;
            }
            match self.used_bytes.compare_exchange_weak(
                current,
                new_used,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(actual) => current = actual,
            }
        }
        // Budget reserved. Now do the (possibly slow) pinned allocation; on
        // failure, release the reservation so `used_bytes` stays accurate —
        // never leave a phantom reservation with no backing blob.
        let buf = match HostBuffer::new(len.max(1)) {
            Ok(b) => b,
            Err(_) => {
                self.used_bytes.fetch_sub(len, Ordering::AcqRel);
                return None;
            }
        };
        if len > 0 {
            // SAFETY: `buf` was just allocated with size `len.max(1) >= len`
            // and is not yet shared, so this is the only reference to it.
            // The buffer is uninitialised, so it is exposed as `MaybeUninit<u8>`
            // (same size and alignment as `u8`).
            let dst = unsafe {
                std::slice::from_raw_parts_mut(buf.as_mut_ptr() as *mut std::mem::MaybeUninit<u8>, len)
            };
            if fill(dst).is_err() {
                self.used_bytes.fetch_sub(len, Ordering::AcqRel);
                return None;
            }
        }
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        self.blobs.lock().unwrap().insert(id, HostBlob { kind, buf, len });
        Some(id)
    }

    /// Fetch a copy of the stored bytes for `id`. Returns `None` if `id` is
    /// unknown, OR if its stored kind does not match `want_kind` — a
    /// correctness gate, not a convenience (ADR §6.5(4): cross-kind feed
    /// produces a well-formed restore of the WRONG bytes with no other
    /// guard to catch it), mirroring `DiskBackingStore::restore(id,
    /// want_kind)`.
    ///
    /// **Deviation from the ADR's `fetch(id, want_kind) -> Option<&[u8]>`
    /// shorthand:** this returns an owned `Vec<u8>` copy instead. A
    /// borrowed `&[u8]` tied to the internal `Mutex` guard's lifetime
    /// cannot outlive this call without also returning the guard (which
    /// leaks lock internals to every caller), and `DiskBackingStore::restore`
    /// — the very store this type is deliberately mirrored on (§4.4) —
    /// already returns an owned `Vec<u8>` for the identical reason. Kept
    /// consistent with that precedent rather than the ADR's own pseudocode.
    pub fn fetch(&self, id: u64, want_kind: HostBlobKind) -> Option<Vec<u8>> {
        let g = self.blobs.lock().unwrap();
        let blob = g.get(&id)?;
        if blob.kind != want_kind {
            return None;
        }
        let mut out = vec![0u8; blob.len];
        if blob.len > 0 {
            // SAFETY: `blob.buf` holds `blob.len` valid bytes written by
            // `store()`; `out` was just allocated with exactly that length.
            unsafe {
                std::ptr::copy_nonoverlapping(blob.buf.as_ptr(), out.as_mut_ptr(), blob.len);
            }
        }
        Some(out)
    }

    /// Copy the stored blob directly into a device pointer, skipping the
    /// host-buffer bounce a `fetch()` + separate H2D copy would otherwise
    /// need for T2 (ADR §4.4's "optional: skips the host bounce"). Returns
    /// `None` on unknown id or kind mismatch (same gate as `fetch`); `Some`
    /// carries the underlying async-copy result.
    pub fn copy_to_device(
        &self,
        id: u64,
        want_kind: HostBlobKind,
        dst: *mut u8,
    ) -> Option<Result<(), GpuError>> {
        let g = self.blobs.lock().unwrap();
        let blob = g.get(&id)?;
        if blob.kind != want_kind {
            return None;
        }
        Some(blob.buf.async_copy_to_device(dst, 0, blob.len))
    }

    /// Release a stored blob, freeing its pinned allocation and its budget
    /// reservation. No-op (not an error) if `id` is unknown — mirrors the
    /// disk tier's release-hook tolerance for an already-gone id.
    pub fn release(&self, id: u64) {
        let removed = self.blobs.lock().unwrap().remove(&id);
        if let Some(blob) = removed {
            self.used_bytes.fetch_sub(blob.len, Ordering::AcqRel);
        }
    }

    pub fn used_bytes(&self) -> usize {
        self.used_bytes.load(Ordering::Acquire)
    }

    pub fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use laiath_kernels::gpu::GpuDevice;

    // These tests exercise `HostBuffer::new` (`sycl::malloc_host`), which is
    // a real GPU-runtime FFI call requiring an initialized SYCL queue/context
    // (`GpuDevice::init()`). Per the codebase convention used by
    // `shared_kv_backing.rs`'s GPU-gated tests, skip gracefully without
    // `LAIATH_TEST_GPU=1` so this file is safe to build/test on a box with
    // no GPU driver present, but is fully exercised on the real dGPU box
    // (ADR §9.1). Returns the live `GpuDevice` handle — callers must keep it
    // alive for the duration of any `HostBlobStore` use (its `Drop` tears
    // down the SYCL queue that `malloc_host` depends on).
    fn gpu_test_enabled() -> Option<GpuDevice> {
        if std::env::var("LAIATH_TEST_GPU").ok().as_deref() != Some("1") {
            eprintln!("[host_blob_store] skipping GPU-touching test (set LAIATH_TEST_GPU=1)");
            return None;
        }
        match GpuDevice::init() {
            Ok(g) => Some(g),
            Err(e) => {
                eprintln!("[host_blob_store] GPU init failed, skipping: {e:?}");
                None
            }
        }
    }

    /// Guard (host-kv-tier): `HostBlobStore::new` refuses a budget above 50% of the available host
    /// RAM (the caller then runs 2-tier, no host store) and accepts one comfortably below it. No
    /// allocation happens in `new`, so this needs no GPU. Skips when the platform cannot report
    /// available memory (the constructor itself proceeds in that case).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn new_refuses_budget_over_half_of_available_ram() {
        let Some(avail) = host_available_memory_bytes() else {
            eprintln!("[host_blob_store] host_available_memory_bytes unavailable; skipping");
            return;
        };
        let avail = avail as usize;
        assert!(HostBlobStore::new(avail).is_none(), "budget == available RAM must be refused");
        assert!(HostBlobStore::new(avail / 2 + avail / 4).is_none(), "budget at 75% must be refused");
        let margin = 256usize << 20; // available RAM moves between the two reads
        if avail / 2 > margin {
            assert!(
                HostBlobStore::new(avail / 2 - margin).is_some(),
                "budget below 50% of available RAM must be accepted"
            );
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn budget_refusal_does_not_change_used_bytes() {
        let Some(_gpu) = gpu_test_enabled() else { return };
        // Bypass the pre-flight availability probe (which could legitimately
        // refuse a huge budget on a small box) by constructing directly with
        // a tiny in-process budget via `new` — a budget this small will
        // never trip the `MAX_BUDGET_FRACTION_OF_AVAILABLE` guard on any real
        // machine.
        let store = HostBlobStore::new(16).expect("construct with tiny budget");
        let payload = vec![0xABu8; 64]; // > budget
        let id = store.store(HostBlobKind::KvObject, &payload);
        assert_eq!(id, None, "store() must refuse a blob larger than budget");
        assert_eq!(store.used_bytes(), 0, "used_bytes must be unchanged on refusal");
    }

    /// `store_with` over budget returns `None` without calling `fill` (no GPU needed: the
    /// budget check precedes the pinned allocation).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn store_with_over_budget_skips_fill() {
        let store = HostBlobStore::new(16).expect("construct with tiny budget");
        let mut called = false;
        let id = store.store_with(HostBlobKind::GdnSnapshot, 64, |_dst| -> Result<(), ()> {
            called = true;
            Ok(())
        });
        assert_eq!(id, None);
        assert!(!called, "fill must not run when over budget");
        assert_eq!(store.used_bytes(), 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn store_with_fills_pinned_buffer_and_releases_on_error() {
        let Some(_gpu) = gpu_test_enabled() else { return };
        let store = HostBlobStore::new(1 << 20).expect("construct");
        let payload: Vec<u8> = (0..1024u32).map(|i| (i % 251) as u8).collect();
        let id = store
            .store_with(HostBlobKind::GdnSnapshot, payload.len(), |dst| -> Result<(), ()> {
                for (d, s) in dst.iter_mut().zip(&payload) {
                    d.write(*s);
                }
                Ok(())
            })
            .expect("store_with must admit under budget");
        assert_eq!(store.fetch(id, HostBlobKind::GdnSnapshot).unwrap(), payload);
        assert_eq!(store.used_bytes(), payload.len());
        let failed = store.store_with(HostBlobKind::GdnSnapshot, 512, |_dst| -> Result<(), ()> { Err(()) });
        assert_eq!(failed, None);
        assert_eq!(store.used_bytes(), payload.len(), "fill error must release the reservation");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn byte_exact_round_trip_per_kind() {
        let Some(_gpu) = gpu_test_enabled() else { return };
        let store = HostBlobStore::new(1 << 20).expect("construct");
        for kind in [
            HostBlobKind::KvObject,
            HostBlobKind::KvSwaWindow,
            HostBlobKind::GdnSnapshot,
        ] {
            let payload: Vec<u8> = (0..1024u32).map(|i| (i % 251) as u8).collect();
            let id = store.store(kind, &payload).expect("store must admit under budget");
            let got = store.fetch(id, kind).expect("fetch must return the stored bytes");
            assert_eq!(got, payload, "round trip must be byte-exact for {kind:?}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn kind_mismatch_is_rejected() {
        let Some(_gpu) = gpu_test_enabled() else { return };
        let store = HostBlobStore::new(1 << 20).expect("construct");
        let payload = vec![0x11u8; 128];
        let id = store.store(HostBlobKind::KvObject, &payload).expect("store");
        assert_eq!(
            store.fetch(id, HostBlobKind::GdnSnapshot),
            None,
            "fetch with the wrong kind must reject even though the id exists"
        );
        // The right kind still works — proves the mismatch above was a real
        // kind check, not a broken id.
        assert_eq!(store.fetch(id, HostBlobKind::KvObject), Some(payload));
    }

    /// Wave-3-audit Gap 3 regression (ADR §6.5 point 6): the specific
    /// KvObject-vs-KvSwaWindow pairing a `demote_leaf_kv_to_host_core`
    /// `swa_window_only=true` write and a full-object T2 restore
    /// (`state.rs::restore_kv_entry_from_host`) could otherwise collide on —
    /// a window-shaped blob must never be handed back to a caller that asked
    /// for a full KV object (or vice versa), even though both are stored
    /// under the SAME `HostBlobId` numbering space. Confirms this is already
    /// closed by `fetch`'s kind gate rather than by any caller-side
    /// discriminator on the radix entry itself.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn kind_mismatch_kvobject_vs_swawindow_is_rejected() {
        let Some(_gpu) = gpu_test_enabled() else { return };
        let store = HostBlobStore::new(1 << 20).expect("construct");
        let window_payload = vec![0x33u8; 96];
        let window_id = store
            .store(HostBlobKind::KvSwaWindow, &window_payload)
            .expect("store");
        assert_eq!(
            store.fetch(window_id, HostBlobKind::KvObject),
            None,
            "a KvSwaWindow blob must never be returned to a KvObject-typed fetch \
             (T2 full-object restore requesting the wrong kind must MISS, not \
             silently scatter window-shaped bytes as a full object)"
        );
        assert_eq!(
            store.fetch(window_id, HostBlobKind::KvSwaWindow),
            Some(window_payload.clone())
        );

        let object_payload = vec![0x44u8; 128];
        let object_id = store
            .store(HostBlobKind::KvObject, &object_payload)
            .expect("store");
        assert_eq!(
            store.fetch(object_id, HostBlobKind::KvSwaWindow),
            None,
            "a KvObject blob must never be returned to a KvSwaWindow-typed fetch"
        );
        assert_eq!(store.fetch(object_id, HostBlobKind::KvObject), Some(object_payload));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn release_frees_budget_and_invalidates_id() {
        let Some(_gpu) = gpu_test_enabled() else { return };
        let store = HostBlobStore::new(1 << 20).expect("construct");
        let payload = vec![0x22u8; 256];
        let id = store.store(HostBlobKind::KvObject, &payload).expect("store");
        assert_eq!(store.used_bytes(), 256);
        store.release(id);
        assert_eq!(store.used_bytes(), 0, "used_bytes must drop by the freed amount");
        assert_eq!(store.fetch(id, HostBlobKind::KvObject), None, "fetch after release must miss");
        // Double-release is a tolerated no-op, not a panic.
        store.release(id);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn concurrent_store_does_not_overrun_budget() {
        let Some(_gpu) = gpu_test_enabled() else { return };
        use std::sync::Arc;
        // Budget fits exactly ONE of the four racing 256-byte blobs.
        let store = Arc::new(HostBlobStore::new(256).expect("construct"));
        let mut handles = Vec::new();
        for _ in 0..4 {
            let store = Arc::clone(&store);
            handles.push(std::thread::spawn(move || {
                let payload = vec![0x33u8; 256];
                store.store(HostBlobKind::KvObject, &payload)
            }));
        }
        let results: Vec<Option<u64>> = handles.into_iter().map(|h| h.join().unwrap_or_else(|_| panic!("joined thread panicked"))).collect();
        let admitted = results.iter().filter(|r| r.is_some()).count();
        assert_eq!(admitted, 1, "exactly one of the four racing stores should fit under the 256-byte budget");
        assert_eq!(store.used_bytes(), 256, "used_bytes must equal exactly the one admitted blob, never more");
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;
    use laiath_kernels::gpu::GpuDevice;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp22c_copy_to_device_roundtrips_bytes_and_gates_kind_and_id() {
        let gpu = GpuDevice::init().unwrap_or_else(|e| panic!("GpuDevice::init() failed: {e:?}"));
        let store = HostBlobStore::new(1 << 20).expect("construct");
        let payload: Vec<u8> = (0..64u32).map(|i| (i * 3 + 1) as u8).collect();
        let id = store.store(HostBlobKind::KvObject, &payload).expect("store");
        let dst = gpu.alloc::<u8>(payload.len()).expect("alloc dst");
        let r = store
            .copy_to_device(id, HostBlobKind::KvObject, dst.as_mut_ptr())
            .expect("known id + matching kind must be Some");
        r.expect("async copy ok");
        gpu.sync();
        let mut back = vec![0u8; payload.len()];
        dst.copy_to_host(&mut back).expect("copy_to_host");
        assert_eq!(back, payload);
        // kind mismatch and unknown id both return None (same gate as fetch).
        assert!(store.copy_to_device(id, HostBlobKind::KvSwaWindow, dst.as_mut_ptr()).is_none());
        assert!(store.copy_to_device(id + 999, HostBlobKind::KvObject, dst.as_mut_ptr()).is_none());
    }
}
