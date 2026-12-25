// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Process-level cross-request cache of ViT-forward outputs (issue #1417
//! Track A, `.laiath/tasks/09-09-vision-prefix-cache/design-doc.md` §1
//! Q1/Q2/Q4). Multi-turn vision agents re-send the same image bytes every
//! turn; without this cache the ViT forward re-runs every turn even though
//! the output is a pure function of the image content.
//!
//! Keyed on `image_hash` (the 128-bit fingerprint (`laiath_model::crypto::fingerprint_u128`) of the raw image bytes,
//! already computed at admission — `laiath_engine::state`'s
//! `PendingImageSplice::image_hash`). Pure host-side logic — no GPU
//! dependency — so, like `forward::qwen::mrope`, it is unconditionally
//! compiled (not `#[cfg(feature = "sycl")]`) and unit-testable without the
//! sycl toolchain, even though its only production callers live behind that
//! feature.
//!
//! Storage is HOST (`Arc<Vec<f32>>`, or a bf16 `Vec<u16>` shadow per
//! `--vit-cache-dtype`), NOT GPU: the ViT output is consumed host-side in
//! the splice (`prefill.rs`'s `copy_from_slice` into `hidden_host`), so a
//! GPU allocation would add a needless d2h.
//!
//! Eviction (§1 Q2): byte-budgeted LRU with a refcount pin — an entry with
//! `refcount > 0` is skipped by the evictor (never evicted while an
//! in-flight request still needs it). Correctness rests on the `Arc`, not
//! the refcount: an entry evicted from the map while still pinned stays
//! alive for whoever holds the clone, so `release` is a soft hint (improves
//! hit-rate under concurrency) rather than a correctness requirement.

use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use lru::LruCache;

/// Storage dtype for cached ViT embeddings. Default `F32` is bit-exact with
/// the freshly-computed miss path (the splice does an exact
/// `copy_from_slice` of f32 rows). `Bf16` is an explicit opt-in for
/// memory-tight boxes — see design-doc §1 Q4 — that trades a small
/// per-token logit delta for half the host footprint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VitCacheDtype {
    F32,
    Bf16,
}

impl VitCacheDtype {
    /// Parse `--vit-cache-dtype` / `LAIATH_VIT_CACHE_DTYPE`. Unrecognized
    /// values fall back to the bit-exact `F32` default rather than failing
    /// engine init over a typo'd env var.
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "bf16" => VitCacheDtype::Bf16,
            _ => VitCacheDtype::F32,
        }
    }

    pub fn bytes_per_elem(self) -> usize {
        match self {
            VitCacheDtype::F32 => 4,
            VitCacheDtype::Bf16 => 2,
        }
    }
}

/// Typical image splice length (tokens); sizes the byte ceiling per image.
const TYPICAL_SPLICE_LEN_TOKENS: usize = 180;
/// Largest video embedding (rows) under the per-group cap; the budget floor
/// holds two of them (RT-35, RT-45).
const MAX_VIDEO_EMBEDDING_ROWS: usize = 16384;

/// Byte ceiling of the process ViT cache for `n_images` (`--vit-cache-images`).
/// 0 when `n_images == 0` (feature off), else
/// `max(n_images * 180, 2 * 16384) * hidden * elem_bytes`.
pub fn budget_bytes(n_images: usize, hidden: usize, elem_bytes: usize) -> usize {
    if n_images == 0 {
        return 0;
    }
    let rows = (n_images * TYPICAL_SPLICE_LEN_TOKENS).max(2 * MAX_VIDEO_EMBEDDING_ROWS);
    rows * hidden * elem_bytes
}

enum EntryData {
    F32(Arc<Vec<f32>>),
    Bf16(Arc<Vec<u16>>),
}

struct Entry {
    data: EntryData,
    bytes: usize,
    refcount: AtomicU32,
}

struct Inner {
    map: LruCache<u128, Entry>,
    cur_bytes: usize,
}

/// Process-level cross-request ViT-output cache. `budget_bytes = 0` builds
/// a shell that always misses (feature-off, `--vit-cache-images 0`) —
/// mirrors `GdnStatePool`'s zero-slot shell so the engine can always
/// construct one and let the internal no-op path handle "disabled".
pub struct VitOutputCache {
    inner: Mutex<Inner>,
    budget_bytes: usize,
    dtype: VitCacheDtype,
}

impl VitOutputCache {
    pub fn new(budget_bytes: usize, dtype: VitCacheDtype) -> Self {
        // Bounding is our own byte-budget logic (`evict_to_fit`), not
        // `lru::LruCache`'s entry-count cap — give the underlying map a
        // capacity no real workload will ever hit (`usize::MAX` overflows
        // hashbrown's internal capacity math).
        const EFFECTIVELY_UNBOUNDED_ENTRIES: usize = 1 << 20;
        let cap = NonZeroUsize::new(EFFECTIVELY_UNBOUNDED_ENTRIES).expect("nonzero");
        Self {
            inner: Mutex::new(Inner {
                map: LruCache::new(cap),
                cur_bytes: 0,
            }),
            budget_bytes,
            dtype,
        }
    }

    pub fn dtype(&self) -> VitCacheDtype {
        self.dtype
    }

    pub fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }

    /// Cache HIT: bump refcount, move to MRU, return an owned f32 buffer —
    /// a zero-copy `Arc` clone on the `F32` store, or a fresh f32
    /// upconversion on the `Bf16` store (that storage is a lossy opt-in;
    /// see module docs). Cache MISS (including the zero-budget shell):
    /// `None` — caller runs the ViT forward, then `insert`s the result.
    pub fn get_or_reserve(&self, image_hash: u128) -> Option<Arc<Vec<f32>>> {
        if self.budget_bytes == 0 {
            return None;
        }
        let mut guard = self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = guard.map.get(&image_hash)?;
        entry.refcount.fetch_add(1, Ordering::AcqRel);
        Some(match &entry.data {
            EntryData::F32(arc) => arc.clone(),
            EntryData::Bf16(bits) => {
                Arc::new(bits.iter().map(|&b| bf16_bits_to_f32(b)).collect())
            }
        })
    }

    /// Cache MISS write-back: insert the freshly-computed ViT output,
    /// evicting LRU unpinned entries until the budget is met. New entry
    /// starts at `refcount = 1` (the inserting caller's own reservation).
    /// No-op on the zero-budget shell, and a no-op if this single image
    /// alone exceeds the budget (never insert something that would have to
    /// evict itself; that image just recomputes every turn).
    pub fn insert(&self, image_hash: u128, emb: Arc<Vec<f32>>) {
        if self.budget_bytes == 0 {
            return;
        }
        let n_elems = emb.len();
        let (data, bytes) = match self.dtype {
            VitCacheDtype::F32 => (EntryData::F32(emb), n_elems * 4),
            VitCacheDtype::Bf16 => {
                let bits: Vec<u16> = emb.iter().copied().map(f32_to_bf16_bits).collect();
                (EntryData::Bf16(Arc::new(bits)), n_elems * 2)
            }
        };
        if bytes > self.budget_bytes {
            return;
        }
        let mut guard = self.inner.lock().unwrap();
        if let Some(existing) = guard.map.pop(&image_hash) {
            guard.cur_bytes -= existing.bytes;
        }
        let target_max = self.budget_bytes - bytes;
        Self::evict_to_fit(&mut guard, target_max);
        guard.cur_bytes += bytes;
        guard.map.put(
            image_hash,
            Entry {
                data,
                bytes,
                refcount: AtomicU32::new(1),
            },
        );
    }

    /// Soft-hint release (see module docs: not a correctness requirement).
    /// No-op if the entry was already evicted or never cached.
    pub fn release(&self, image_hash: u128) {
        let guard = self.inner.lock().unwrap();
        if let Some(entry) = guard.map.peek(&image_hash) {
            let _ = entry.refcount.fetch_update(
                Ordering::AcqRel,
                Ordering::Acquire,
                |c| Some(c.saturating_sub(1)),
            );
        }
    }

    /// Evict LRU-ordered unpinned entries until `cur_bytes <= target_max`.
    /// Pinned (`refcount > 0`) entries are skipped — popped off the LRU
    /// list during the scan but re-inserted (as MRU) rather than dropped,
    /// since `lru::LruCache` offers no in-place "skip and keep scanning"
    /// primitive. This can transiently re-order a pinned entry to MRU; the
    /// design accepts that as the cost of reusing `lru::LruCache` rather
    /// than hand-rolling an intrusive pin-aware list (pin is a soft hint,
    /// §1 Q2).
    fn evict_to_fit(guard: &mut Inner, target_max: usize) {
        let mut pinned_holdback: Vec<(u128, Entry)> = Vec::new();
        while guard.cur_bytes > target_max {
            let Some((hash, entry)) = guard.map.pop_lru() else {
                break;
            };
            if entry.refcount.load(Ordering::Acquire) > 0 {
                pinned_holdback.push((hash, entry));
                continue;
            }
            guard.cur_bytes -= entry.bytes;
        }
        for (hash, entry) in pinned_holdback {
            guard.map.put(hash, entry);
        }
    }
}

/// f32 -> bf16 (round-to-nearest-even), pure host-side truncation. Distinct
/// from `bf16_act`'s GPU round-trip kernel — this is the lossy storage
/// transform for the opt-in `Bf16` cache dtype, not the (always-on) device
/// activation simulation.
fn f32_to_bf16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let rounding_bias = 0x7fff + ((bits >> 16) & 1);
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn buf(n: usize, fill: f32) -> Arc<Vec<f32>> {
        Arc::new(vec![fill; n])
    }

    #[test]
    fn zero_budget_always_misses() {
        let cache = VitOutputCache::new(0, VitCacheDtype::F32);
        cache.insert(1, buf(16, 1.0));
        assert!(cache.get_or_reserve(1).is_none());
    }

    #[test]
    fn hit_returns_bit_identical_f32() {
        let cache = VitOutputCache::new(1 << 20, VitCacheDtype::F32);
        let original = buf(16, 3.5);
        cache.insert(1, original.clone());
        let hit = cache.get_or_reserve(1).expect("expected cache hit");
        assert_eq!(*hit, *original);
    }

    #[test]
    fn insert_past_budget_evicts_lru_unpinned_first() {
        // Each entry is 16 f32 = 64 bytes; budget fits exactly 2. `insert`
        // starts every entry at `refcount = 1` (the inserting caller's own
        // reservation) — production always pairs this with a `release`
        // once the caller is done with the buffer (see `state.rs`'s
        // per-chunk `vit_hashes` release loop), so tests mirror that here
        // rather than leaving entries permanently pinned.
        let cache = VitOutputCache::new(128, VitCacheDtype::F32);
        cache.insert(1, buf(16, 1.0));
        cache.release(1);
        cache.insert(2, buf(16, 2.0));
        cache.release(2);
        // image 1 is now LRU; inserting a 3rd must evict it.
        cache.insert(3, buf(16, 3.0));
        cache.release(3);
        assert!(cache.get_or_reserve(1).is_none(), "LRU entry should have been evicted");
        assert!(cache.get_or_reserve(2).is_some());
        assert!(cache.get_or_reserve(3).is_some());
    }

    #[test]
    fn pinned_entry_is_skipped_by_evictor() {
        let cache = VitOutputCache::new(128, VitCacheDtype::F32);
        cache.insert(1, buf(16, 1.0));
        cache.release(1);
        // Pin image 1 (refcount now 1: this hit's reservation).
        let _held = cache.get_or_reserve(1).unwrap();
        cache.insert(2, buf(16, 2.0));
        cache.release(2);
        // A 3rd insert would normally evict the LRU (image 1), but it's
        // pinned — image 2 (now LRU-ish after the re-queue) should be
        // evicted instead, and image 1 must survive.
        cache.insert(3, buf(16, 3.0));
        cache.release(3);
        assert!(cache.get_or_reserve(1).is_some(), "pinned entry must not be evicted");
    }

    #[test]
    fn bf16_roundtrip_is_lossy_but_close() {
        let cache = VitOutputCache::new(1 << 20, VitCacheDtype::Bf16);
        let original = buf(4, std::f32::consts::PI);
        cache.insert(1, original.clone());
        let hit = cache.get_or_reserve(1).expect("expected cache hit");
        for (a, b) in hit.iter().zip(original.iter()) {
            assert!((a - b).abs() < 0.02, "bf16 round-trip delta too large: {a} vs {b}");
        }
    }
}

#[cfg(test)]
mod vit_cache_budget_tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn vit_cache_budget_table() {
        assert_eq!(budget_bytes(0, 2048, 4), 0);
        // n=8: 8*180=1440 rows < video floor 32768 rows.
        assert_eq!(budget_bytes(8, 2048, 4), 268_435_456);
        // Large n above the floor keeps n*180 rows.
        assert_eq!(budget_bytes(1000, 2048, 4), 1000 * 180 * 2048 * 4);
        assert_eq!(budget_bytes(8, 2048, 2), 134_217_728);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn vit_cache_budget_two_max_videos() {
        let hidden = 2048usize;
        let cache = VitOutputCache::new(budget_bytes(8, hidden, 4), VitCacheDtype::F32);
        let a = Arc::new(vec![1.0f32; 16384 * hidden]);
        let b = Arc::new(vec![2.0f32; 16384 * hidden]);
        cache.insert(0xA, a);
        cache.release(0xA);
        cache.insert(0xB, b);
        cache.release(0xB);
        assert!(cache.get_or_reserve(0xA).is_some(), "A must still be a hit (RT-45)");
        assert!(cache.get_or_reserve(0xB).is_some());
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp22c_dtype_and_budget_accessors_report_constructor_args() {
        let f = VitOutputCache::new(4096, VitCacheDtype::F32);
        assert_eq!(f.dtype(), VitCacheDtype::F32);
        assert_eq!(f.budget_bytes(), 4096);
        let b = VitOutputCache::new(0, VitCacheDtype::Bf16);
        assert_eq!(b.dtype(), VitCacheDtype::Bf16);
        assert_eq!(b.budget_bytes(), 0);
    }
}
