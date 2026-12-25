// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! KV cache backend (ADR-13).
//!
//! Paged backend: shared pools + radix tree + chunked prefill + per-boundary
//! GDN snapshot. This is the sole backend after Flat removal (2026-05).
//!
//! Design note — `laiath-cache` tier compliance: backing device memory lives
//! in `laiath-engine-base` (which depends on `laiath-kernels`). This module
//! only holds shape descriptors (`SharedBlockPool` + `Arc<RadixTree>`) and
//! opaque correlation handles; the engine side performs the real K/V reads
//! and writes and looks the descriptors up by handle.

use std::sync::Arc;

use crate::radix::RadixTree;
use crate::shared_block_pool::SharedBlockPool;

/// Paged-KV backend: the two shared pools (FA + MTP per ADR-12 Q1) + a radix
/// tree handle for prefix reuse.
///
/// The FA pool is always present; the MTP pool is `Some` iff the loaded model
/// has an MTP head (`num_mtp_layers > 0`). Keeping the MTP pool optional
/// avoids forcing MTP-less models to reserve a pool they will never write to.
pub struct KvCacheBackend {
    pub shared_fa_pool: Arc<SharedBlockPool>,
    pub shared_mtp_pool: Option<Arc<SharedBlockPool>>,
    pub radix_tree: Arc<RadixTree>,
}

impl std::fmt::Debug for KvCacheBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KvCacheBackend")
            .field("shared_fa_pool", &self.shared_fa_pool)
            .field("shared_mtp_pool", &self.shared_mtp_pool)
            .field("radix_tree", &"<RadixTree>")
            .finish()
    }
}

impl KvCacheBackend {
    /// Construct the backend. Caller must have already instantiated both
    /// pools + radix tree (engine-init sequencing).
    pub fn new(
        shared_fa_pool: Arc<SharedBlockPool>,
        shared_mtp_pool: Option<Arc<SharedBlockPool>>,
        radix_tree: Arc<RadixTree>,
    ) -> Self {
        Self {
            shared_fa_pool,
            shared_mtp_pool,
            radix_tree,
        }
    }

    /// Access the radix tree.
    #[inline]
    pub fn radix_tree(&self) -> &Arc<RadixTree> {
        &self.radix_tree
    }
}
