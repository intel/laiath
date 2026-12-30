// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Model weight loading: GGUF tensors → GPU memory.
//
// Qwen3.5-35B-A3B: 40 layers (30 GDN + 10 FA), 733 tensors total.
// Uses arena allocation: one malloc_shared per layer (~42 total) instead of
// one per tensor (~733), avoiding Level Zero OUT_OF_RESOURCES.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::time::Instant;

use super::gguf::{GgufFile, TensorInfo};

// Platform-specific upload helpers.
// On Linux: CPU write into malloc_shared arena + madvise(MADV_DONTNEED).
// On Windows: GPU queue memcpy into malloc_device_only arena.
// Pattern mirrors laiath-kernels build.rs → build_linux.rs / build_windows.rs.
#[cfg(unix)]
#[path = "weights_linux.rs"]
pub(crate) mod platform;
#[cfg(not(unix))]
#[path = "weights_windows.rs"]
pub(crate) mod platform;

/// CPU-side cache of all GGUF tensor data, avoiding repeated file I/O.
///
/// Reads the entire tensor data region (from data_offset to EOF) into a Vec<u8>.
/// On Intel UMA, this lives in the shared 32GB LPDDR5X and costs ~20GB for Q4_K_M.
/// Subsequent `load_layer()` calls read from this cache instead of the filesystem.
pub struct WeightCache {
    /// Memory-mapped GGUF shards (one entry for a single-file model). The OS pages tensor data in on
    /// demand and shares those pages with its file cache, so this consumes near-zero committed RAM,
    /// unlike a `Vec<u8>` heap copy which required ~21 GB and OOM-ed alongside device arenas on a
    /// 31.5 GB UMA box (#528). Each entry holds the mmap and the byte offset where that shard's
    /// tensor data begins, so a tensor of shard `s` reads `mmap[data_offset + o ..]`.
    shards: Vec<(memmap2::Mmap, usize)>,
}

impl WeightCache {
    /// Memory-map the tensor data section of every shard. No bulk read: pages fault in lazily.
    pub fn load(gguf: &GgufFile) -> Result<Self, anyhow::Error> {
        let t0 = Instant::now();
        let mut shards = Vec::with_capacity(gguf.shards.len().max(1));
        let mut data_size = 0u64;
        for sh in &gguf.shards {
            let file = File::open(&sh.path)?;
            data_size += file.metadata()?.len().saturating_sub(sh.data_offset);
            // SAFETY: the GGUF file is opened read-only and not mutated for the
            // lifetime of the cache; the mmap is treated as immutable `&[u8]`.
            let mmap = unsafe { memmap2::Mmap::map(&file)? };
            shards.push((mmap, sh.data_offset as usize));
        }
        eprintln!(
            "[weight_cache] Memory-mapped {:.1} GB tensor data in {:.2}s over {} shard(s) (lazy page-in)",
            data_size as f64 / 1024.0 / 1024.0 / 1024.0,
            t0.elapsed().as_secs_f64(),
            shards.len(),
        );
        Ok(Self { shards })
    }

    /// Number of mapped shards.
    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    /// Raw bytes of a shard-0 tensor. `tensor_offset` is relative to shard 0 data_offset.
    /// Split-aware callers use `slice_tensor`.
    pub fn slice(&self, tensor_offset: u64, byte_size: usize) -> &[u8] {
        let (mmap, data_offset) = &self.shards[0];
        let start = data_offset + tensor_offset as usize;
        &mmap[start..start + byte_size]
    }

    /// Raw bytes of `info`, read from its owning shard.
    pub fn slice_tensor(&self, info: &TensorInfo, byte_size: usize) -> &[u8] {
        let (mmap, data_offset) = &self.shards[info.shard as usize];
        let start = data_offset + info.offset as usize;
        &mmap[start..start + byte_size]
    }

    /// Upload raw tensor bytes from mmap to a GPU arena pointer using the
    /// platform-appropriate method, then release the mmap page cache for the
    /// uploaded range.
    ///
    /// On Linux: CPU write into malloc_shared arena (no GPU queue) +
    /// MADV_DONTNEED. On Windows: GPU queue memcpy; no page release needed.
    ///
    /// SAFETY: `dst` must point into an arena with at least `byte_size` bytes
    ///         and must be allocated with the correct type for this platform.
    ///         `shared` must reflect whether that arena is CPU-writable
    ///         (`DeviceArena::is_shared`) -- a device-only arena requires the
    ///         GPU-queue path, not a raw CPU memcpy.
    #[cfg(feature = "sycl")]
    pub unsafe fn upload_to(&self, dst: *mut u8, info: &TensorInfo, byte_size: usize, shared: bool) {
        let src = self.slice_tensor(info, byte_size);
        unsafe { platform::upload_raw(dst, src, shared) };
        let (mmap, data_offset) = &self.shards[info.shard as usize];
        platform::madvise_range(mmap, data_offset + info.offset as usize, byte_size);
    }

    /// Release the mmap page cache for a tensor raw byte range.
    ///
    /// Used after uploading decoded data (e.g., BF16 to F32 widened tensors)
    /// where the upload source is a decoded heap buffer, not the mmap slice
    /// directly, so the raw mmap range must be released separately.
    pub fn release_mmap_range(&self, info: &TensorInfo, raw_byte_len: usize) {
        let (mmap, data_offset) = &self.shards[info.shard as usize];
        platform::madvise_range(mmap, data_offset + info.offset as usize, raw_byte_len);
    }

    /// Advise random access on the tensor's byte range (start rounded down, end rounded up to the page
    /// size; never the whole mmap). Failure is logged and ignored: the gather still works, only slower.
    pub fn advise_random(&self, info: &TensorInfo, raw_byte_len: usize) {
        if let Err(e) = self.try_advise_random(info, raw_byte_len) {
            tracing::warn!("[ple_prefetch] madvise(MADV_RANDOM) on {} failed: {e}", info.name);
        }
    }

    fn try_advise_random(&self, info: &TensorInfo, raw_byte_len: usize) -> std::io::Result<()> {
        let (mmap, data_offset) = &self.shards[info.shard as usize];
        let (start, len) = advise_page_range(data_offset + info.offset as usize, raw_byte_len, ADVISE_PAGE, mmap.len());
        platform::advise_random_range(mmap, start, len)
    }
}

const ADVISE_PAGE: usize = 4096;

/// `[start, start + len)` widened to `page` boundaries (start down, end up). The end is clamped to the
/// mapping length when the unrounded end fits in it (the last page of a file is partial); a range that
/// is out of the mapping stays out of it, so the advise call reports the error.
fn advise_page_range(start: usize, len: usize, page: usize, map_len: usize) -> (usize, usize) {
    let end = start.saturating_add(len);
    let a = start / page * page;
    let mut e = end.div_ceil(page).saturating_mul(page);
    if end <= map_len {
        e = e.min(map_len);
    }
    (a, e - a)
}

/// Read `buf.len()` bytes of `info` data. `shard0` is the caller open handle on shard 0 (reused across
/// tensors); a tensor of another shard opens its owning shard file.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(super) fn read_tensor_into(gguf: &GgufFile, info: &TensorInfo, shard0: &mut File, buf: &mut [u8]) -> std::io::Result<()> {
    if info.shard == 0 {
        shard0.seek(SeekFrom::Start(gguf.tensor_data_offset(info)))?;
        shard0.read_exact(buf)
    } else {
        let (path, off) = gguf.tensor_location(info);
        let mut f = File::open(path)?;
        f.seek(SeekFrom::Start(off))?;
        f.read_exact(buf)
    }
}

#[cfg(feature = "sycl")]
use laiath_kernels::gpu::{DeviceArena, DeviceView, GpuDevice};

/// Share of the scratch bytes freed at the prefill-to-decode transition that the SSD expert pool may take
/// as decode-time slots (issue 312 WP-MEM1). PROXY constant: the margin left for decode-time allocations;
/// source = cell C-MEM-0 (decode-live bytes vs scratch freed), not yet measured. Tunable only through the
/// `LAIATH_SMOE_DECODE_POOL_EXT_MB` cap.
const SMOE_DECODE_EXT_SCRATCH_FRACTION: f64 = 0.75;

pub use super::weight_util::{tensor_byte_size, tensor_byte_size_for_dtype, tensor_dtype};
#[cfg(feature = "sycl")]
use super::weight_util::try_host_zeroed;

pub use laiath_cache::LayerType;

/// Q4_K SOA layout for aligned ESIMD access (MoE experts).
///
/// Splits the packed 144-byte Q4_K blocks into separate contiguous arrays so
/// that ESIMD block_load<uint8_t, 128> can read the nibble data without the
/// 2-byte `d` / 2-byte `dmin` / 12-byte `scales` header breaking alignment.
///
/// Memory layout for a single expert weight matrix of shape [nrows, ncols]:
///   blocks_per_row = ncols / 256  (QK_K = 256)
///   total_blocks   = nrows * blocks_per_row
///
/// Arrays stored in "block-major" order: block index is (row * blocks_per_row + b).
#[cfg(feature = "sycl")]
pub struct Q4kSoaExperts {
    /// fp16 super-block scales — [n_experts * nrows * blocks_per_row * 2] bytes
    pub d: DeviceView<u8>,
    /// fp16 super-block mins   — [n_experts * nrows * blocks_per_row * 2] bytes
    pub dmin: DeviceView<u8>,
    /// packed 6-bit sub-block scales (12 bytes / block)
    /// [n_experts * nrows * blocks_per_row * 12] bytes
    pub scales: DeviceView<u8>,
    /// packed nibbles (128 bytes / block)
    /// [n_experts * nrows * blocks_per_row * 128] bytes
    pub qs: DeviceView<u8>,
    /// rows per expert (e.g. 512 for gate/up projections)
    pub nrows: usize,
    /// column dimension (e.g. 2048)
    pub ncols: usize,
    /// number of experts (e.g. 256)
    pub n_experts: usize,
    /// owns all four device arrays above
    pub _arena: DeviceArena,
}

#[cfg(feature = "sycl")]
impl Q4kSoaExperts {
    /// Convert packed Q4_K expert weights into SOA layout on the GPU.
    ///
    /// `packed` is the raw bytes of a tensor with shape
    /// [n_experts, nrows, blocks_per_row] × 144 bytes/block.
    ///
    /// Q4_K block layout (144 bytes):
    ///   [0..2]    d      (fp16)
    ///   [2..4]    dmin   (fp16)
    ///   [4..16]   scales (12 bytes, packed 6-bit)
    ///   [16..144] qs     (128 bytes, nibble-packed)
    pub fn convert_moe_q4k_to_soa(
        packed: &[u8],
        n_experts: usize,
        nrows: usize,
        ncols: usize,
        gpu: &laiath_kernels::gpu::GpuDevice,
    ) -> Result<Self, anyhow::Error> {
        const Q4K_BLOCK_BYTES: usize = 144;
        const QK_K: usize = 256;
        const D_BYTES: usize = 2;
        const DMIN_BYTES: usize = 2;
        const SCALES_BYTES: usize = 12;
        const QS_BYTES: usize = 128;

        let blocks_per_row = ncols / QK_K;
        let total_blocks = n_experts * nrows * blocks_per_row;

        assert_eq!(
            packed.len(),
            total_blocks * Q4K_BLOCK_BYTES,
            "Q4K SOA: packed byte size mismatch"
        );

        let d_total    = total_blocks * D_BYTES;
        let dmin_total = total_blocks * DMIN_BYTES;
        let sc_total   = total_blocks * SCALES_BYTES;
        let qs_total   = total_blocks * QS_BYTES;
        // Extra 256 bytes: arena alignment headroom
        let arena_bytes = d_total + dmin_total + sc_total + qs_total + 256;

        let mut d_buf    = try_host_zeroed(d_total, "Q4_K SOA d plane")?;
        let mut dmin_buf = try_host_zeroed(dmin_total, "Q4_K SOA dmin plane")?;
        let mut sc_buf   = try_host_zeroed(sc_total, "Q4_K SOA scales plane")?;
        let mut qs_buf   = try_host_zeroed(qs_total, "Q4_K SOA qs plane")?;

        for blk in 0..total_blocks {
            let src = &packed[blk * Q4K_BLOCK_BYTES..];
            d_buf   [blk * D_BYTES    ..blk * D_BYTES     + D_BYTES   ].copy_from_slice(&src[0..2]);
            dmin_buf[blk * DMIN_BYTES ..blk * DMIN_BYTES  + DMIN_BYTES].copy_from_slice(&src[2..4]);
            sc_buf  [blk * SCALES_BYTES..blk * SCALES_BYTES + SCALES_BYTES].copy_from_slice(&src[4..16]);
            qs_buf  [blk * QS_BYTES   ..blk * QS_BYTES    + QS_BYTES  ].copy_from_slice(&src[16..144]);
        }

        let mut arena = laiath_kernels::gpu::DeviceArena::new(gpu, arena_bytes)?;
        let d      = arena.alloc::<u8>(d_total)?;
        let dmin   = arena.alloc::<u8>(dmin_total)?;
        let scales = arena.alloc::<u8>(sc_total)?;
        let qs     = arena.alloc::<u8>(qs_total)?;

        d.copy_from_host(&d_buf)?;
        dmin.copy_from_host(&dmin_buf)?;
        scales.copy_from_host(&sc_buf)?;
        qs.copy_from_host(&qs_buf)?;

        Ok(Self { d, dmin, scales, qs, nrows, ncols, n_experts, _arena: arena })
    }

    /// Build directly from the on-disk SOA-only store's per-expert-concatenated
    /// record buffer (`expert_prefill_pool::PrefillLayerSoa.gate`/`.up`, sourced
    /// via `expert_ssd_store::read_layer_soa_concat`) — **no AOS anywhere, no
    /// GPU round-trip**.
    ///
    /// `soa_concat` layout: `n_experts` fixed-size records, each
    /// `[d_e][dmin_e][sc_e][qs_e]` (that one expert's own SOA planes,
    /// concatenated — exactly what `append_soa_only`'s dtype-12 arm writes per
    /// expert in `expert_ssd_store.rs`). This is a DIFFERENT grouping from
    /// `convert_moe_q4k_to_soa`'s expected plane-major-then-all-experts layout
    /// (`[d_e0..eN][dmin_e0..eN][sc_e0..eN][qs_e0..eN]`), so a host-side
    /// "transpose" gather (per-expert record -> plane-major buffers) is
    /// required before upload — cheap memcpy reorder, no bit manipulation.
    pub fn from_prefetched_soa(
        soa_concat: &[u8],
        n_experts: usize,
        nrows: usize,
        ncols: usize,
        gpu: &laiath_kernels::gpu::GpuDevice,
    ) -> Result<Self, anyhow::Error> {
        const D_BYTES: usize = 2;
        const DMIN_BYTES: usize = 2;
        const SCALES_BYTES: usize = 12;
        const QS_BYTES: usize = 128;
        const QK_K: usize = 256;

        let blocks_per_row = ncols / QK_K;
        let blocks_per_expert = nrows * blocks_per_row;
        let d_len_e = blocks_per_expert * D_BYTES;
        let dmin_len_e = blocks_per_expert * DMIN_BYTES;
        let sc_len_e = blocks_per_expert * SCALES_BYTES;
        let qs_len_e = blocks_per_expert * QS_BYTES;
        let record_len = d_len_e + dmin_len_e + sc_len_e + qs_len_e;

        assert_eq!(
            soa_concat.len(),
            n_experts * record_len,
            "Q4K prefetched SOA: byte size mismatch (record_len={record_len}, n_experts={n_experts})"
        );

        let d_total = n_experts * d_len_e;
        let dmin_total = n_experts * dmin_len_e;
        let sc_total = n_experts * sc_len_e;
        let qs_total = n_experts * qs_len_e;
        let arena_bytes = d_total + dmin_total + sc_total + qs_total + 256;

        let mut d_buf = try_host_zeroed(d_total, "Q4_K SOA d plane")?;
        let mut dmin_buf = try_host_zeroed(dmin_total, "Q4_K SOA dmin plane")?;
        let mut sc_buf = try_host_zeroed(sc_total, "Q4_K SOA scales plane")?;
        let mut qs_buf = try_host_zeroed(qs_total, "Q4_K SOA qs plane")?;

        for e in 0..n_experts {
            let rec = &soa_concat[e * record_len..(e + 1) * record_len];
            let (d_e, rest) = rec.split_at(d_len_e);
            let (dmin_e, rest) = rest.split_at(dmin_len_e);
            let (sc_e, qs_e) = rest.split_at(sc_len_e);
            d_buf[e * d_len_e..(e + 1) * d_len_e].copy_from_slice(d_e);
            dmin_buf[e * dmin_len_e..(e + 1) * dmin_len_e].copy_from_slice(dmin_e);
            sc_buf[e * sc_len_e..(e + 1) * sc_len_e].copy_from_slice(sc_e);
            qs_buf[e * qs_len_e..(e + 1) * qs_len_e].copy_from_slice(qs_e);
        }

        let mut arena = laiath_kernels::gpu::DeviceArena::new(gpu, arena_bytes)?;
        let d = arena.alloc::<u8>(d_total)?;
        let dmin = arena.alloc::<u8>(dmin_total)?;
        let scales = arena.alloc::<u8>(sc_total)?;
        let qs = arena.alloc::<u8>(qs_total)?;

        d.copy_from_host(&d_buf)?;
        dmin.copy_from_host(&dmin_buf)?;
        scales.copy_from_host(&sc_buf)?;
        qs.copy_from_host(&qs_buf)?;

        Ok(Self { d, dmin, scales, qs, nrows, ncols, n_experts, _arena: arena })
    }

    /// Allocate an EMPTY (uninitialized) `n_slots`-expert arena — a "slot
    /// arena" for `expert_slot_pool::Gemma4SlotPool`. Same per-plane byte
    /// layout as `convert_moe_q4k_to_soa`'s real arena (so existing kernel
    /// `expert_id * stride` offset math is unaffected by feeding it a slot
    /// id instead of a real expert id), but with no host source data — the
    /// caller is responsible for filling each slot's byte range via its own
    /// H2D copy (`Gemma4SlotPool::ensure_resident`) before any kernel reads
    /// it.
    pub fn alloc_slots(
        n_slots: usize,
        nrows: usize,
        ncols: usize,
        gpu: &laiath_kernels::gpu::GpuDevice,
    ) -> Result<Self, anyhow::Error> {
        const QK_K: usize = 256;
        const D_BYTES: usize = 2;
        const DMIN_BYTES: usize = 2;
        const SCALES_BYTES: usize = 12;
        const QS_BYTES: usize = 128;

        let blocks_per_row = ncols / QK_K;
        let total_blocks = n_slots * nrows * blocks_per_row;

        let d_total    = total_blocks * D_BYTES;
        let dmin_total = total_blocks * DMIN_BYTES;
        let sc_total   = total_blocks * SCALES_BYTES;
        let qs_total   = total_blocks * QS_BYTES;
        let arena_bytes = d_total + dmin_total + sc_total + qs_total + 256;

        let mut arena = laiath_kernels::gpu::DeviceArena::new(gpu, arena_bytes)?;
        let d      = arena.alloc::<u8>(d_total)?;
        let dmin   = arena.alloc::<u8>(dmin_total)?;
        let scales = arena.alloc::<u8>(sc_total)?;
        let qs     = arena.alloc::<u8>(qs_total)?;

        Ok(Self { d, dmin, scales, qs, nrows, ncols, n_experts: n_slots, _arena: arena })
    }

    /// Shallow-alias: views borrow `self`'s device memory, `_arena` is an
    /// empty placeholder (no ownership). Must not outlive `self`.
    pub(crate) fn alias(&self) -> Self {
        Self {
            d: self.d.borrow_raw(), dmin: self.dmin.borrow_raw(),
            scales: self.scales.borrow_raw(), qs: self.qs.borrow_raw(),
            nrows: self.nrows, ncols: self.ncols, n_experts: self.n_experts,
            _arena: DeviceArena::empty(),
        }
    }
}

/// Q5_K SOA layout for aligned ESIMD access (MoE experts).
///
/// Splits the packed 176-byte Q5_K blocks into separate contiguous arrays.
/// Q5_K block layout per K-080 (deleted, no replacement, issue #1177) §4:
///   [0..2]    d      (fp16 super-block scale)
///   [2..4]    dmin   (fp16 super-block min scale)
///   [4..16]   scales (12 bytes, packed 6-bit)
///   [16..48]  qh     (32 bytes, high bit per weight)
///   [48..176] qs     (128 bytes, nibble-packed lo 4 bits)
///
/// Memory layout for a single expert weight matrix of shape [nrows, ncols]:
///   blocks_per_row = ncols / 256  (QK_K = 256)
///   total_blocks   = nrows * blocks_per_row
///
/// Arrays stored in "block-major" order: block index is (row * blocks_per_row + b).
/// `qh` is stored VERBATIM — the Q5_K SOA kernels in esimd_moe_batched.cpp
/// read bits `(chunk*2)` (lo) and `(chunk*2+1)` (hi) directly.
#[cfg(feature = "sycl")]
pub struct Q5kSoaExperts {
    /// fp16 super-block scales — [n_experts * nrows * blocks_per_row * 2] bytes
    pub d: DeviceView<u8>,
    /// fp16 super-block mins   — [n_experts * nrows * blocks_per_row * 2] bytes
    pub dmin: DeviceView<u8>,
    /// packed 6-bit sub-block scales (12 bytes / block)
    pub scales: DeviceView<u8>,
    /// 32 bytes of high bits per block (1 bit per weight in super-block)
    pub qh: DeviceView<u8>,
    /// packed nibbles (128 bytes / block)
    pub qs: DeviceView<u8>,
    /// rows per expert
    pub nrows: usize,
    /// column dimension
    pub ncols: usize,
    /// number of experts
    pub n_experts: usize,
    /// owns all five device arrays above
    pub _arena: DeviceArena,
}

#[cfg(feature = "sycl")]
impl Q5kSoaExperts {
    /// Convert packed Q5_K expert weights into SOA layout on the GPU.
    ///
    /// `packed` is the raw bytes of a tensor with shape
    /// [n_experts, nrows, blocks_per_row] × 176 bytes/block.
    pub fn convert_moe_q5k_to_soa(
        packed: &[u8],
        n_experts: usize,
        nrows: usize,
        ncols: usize,
        gpu: &laiath_kernels::gpu::GpuDevice,
    ) -> Result<Self, anyhow::Error> {
        const Q5K_BLOCK_BYTES: usize = 176;
        const QK_K: usize = 256;
        const D_BYTES: usize = 2;
        const DMIN_BYTES: usize = 2;
        const SCALES_BYTES: usize = 12;
        const QH_BYTES: usize = 32;
        const QS_BYTES: usize = 128;

        let blocks_per_row = ncols / QK_K;
        let total_blocks = n_experts * nrows * blocks_per_row;

        assert_eq!(
            packed.len(),
            total_blocks * Q5K_BLOCK_BYTES,
            "Q5K SOA: packed byte size mismatch"
        );

        let d_total    = total_blocks * D_BYTES;
        let dmin_total = total_blocks * DMIN_BYTES;
        let sc_total   = total_blocks * SCALES_BYTES;
        let qh_total   = total_blocks * QH_BYTES;
        let qs_total   = total_blocks * QS_BYTES;
        let arena_bytes = d_total + dmin_total + sc_total + qh_total + qs_total + 256;

        let mut d_buf    = try_host_zeroed(d_total, "Q5_K SOA d plane")?;
        let mut dmin_buf = try_host_zeroed(dmin_total, "Q5_K SOA dmin plane")?;
        let mut sc_buf   = try_host_zeroed(sc_total, "Q5_K SOA scales plane")?;
        let mut qh_buf   = try_host_zeroed(qh_total, "Q5_K SOA qh plane")?;
        let mut qs_buf   = try_host_zeroed(qs_total, "Q5_K SOA qs plane")?;

        // Host SOA writer must match the kernel-side qh layout. Default OFF
        // on B390/Xe3 (measured slower than legacy in production AR); set
        // LAIATH_Q5K_SHUFFLE=1 to opt in for A/B testing.
        let preshuffle_qh = std::env::var("LAIATH_Q5K_SHUFFLE").map(|v| {
            matches!(v.as_str(), "1" | "y" | "Y" | "t" | "T" | "true" | "TRUE")
        }).unwrap_or(false);

        for blk in 0..total_blocks {
            let src = &packed[blk * Q5K_BLOCK_BYTES..];
            d_buf   [blk * D_BYTES     ..blk * D_BYTES     + D_BYTES     ].copy_from_slice(&src[0..2]);
            dmin_buf[blk * DMIN_BYTES  ..blk * DMIN_BYTES  + DMIN_BYTES  ].copy_from_slice(&src[2..4]);
            sc_buf  [blk * SCALES_BYTES..blk * SCALES_BYTES + SCALES_BYTES].copy_from_slice(&src[4..16]);
            qs_buf  [blk * QS_BYTES    ..blk * QS_BYTES    + QS_BYTES    ].copy_from_slice(&src[48..176]);

            let qh_orig = &src[16..48];
            let qh_dst = &mut qh_buf[blk * QH_BYTES..blk * QH_BYTES + QH_BYTES];
            if !preshuffle_qh {
                // Legacy layout: store qh verbatim, kernel stride-shifts.
                qh_dst.copy_from_slice(qh_orig);
            } else {
                // Pre-shuffle qh bytes (gemv-gguf-quant Stage 2):
                //   original: bit `b` of qh_orig[j]  = high-bit of element 32*b + j
                //   shuffled: byte qh_shuf[c*8 + half*4 + u] packs 8 "lo" or "hi"
                //             bits for chunk c (c in 0..3, half in 0..1 = lo/hi,
                //             u in 0..3 spans 32 elements of the half).
                // Kernel reads two 32-bit values per chunk (lo bits + hi bits)
                // instead of stride-shift bit-plane extraction across the full
                // 32-byte qh — each decode-path Q5_K down block saves ~16 XVE ops.
                for c in 0..4 {
                    for half in 0..2 {
                        let bit = (2 * c + half) as u32;
                        for u in 0..4 {
                            let mut b: u8 = 0;
                            for k in 0..8 {
                                let src_byte = qh_orig[u * 8 + k];
                                let bit_val = (src_byte >> bit) & 1;
                                b |= bit_val << k;
                            }
                            qh_dst[c * 8 + half * 4 + u] = b;
                        }
                    }
                }
            }
        }

        let mut arena = laiath_kernels::gpu::DeviceArena::new(gpu, arena_bytes)?;
        let d      = arena.alloc::<u8>(d_total)?;
        let dmin   = arena.alloc::<u8>(dmin_total)?;
        let scales = arena.alloc::<u8>(sc_total)?;
        let qh     = arena.alloc::<u8>(qh_total)?;
        let qs     = arena.alloc::<u8>(qs_total)?;

        d.copy_from_host(&d_buf)?;
        dmin.copy_from_host(&dmin_buf)?;
        scales.copy_from_host(&sc_buf)?;
        qh.copy_from_host(&qh_buf)?;
        qs.copy_from_host(&qs_buf)?;

        Ok(Self { d, dmin, scales, qh, qs, nrows, ncols, n_experts, _arena: arena })
    }

    /// Build directly from the on-disk SOA-only store's per-expert-concatenated
    /// record buffer — see `Q4kSoaExperts::from_prefetched_soa` for the general
    /// rationale (transpose gather, no AOS, no GPU round-trip).
    ///
    /// `soa_concat` record layout: `[d_e][dmin_e][sc_e][qh_e][qs_e]` per
    /// expert — matches `append_soa_only`'s dtype-13 arm (`split_q5k_to_soa`),
    /// which is always the verbatim-qh (non-preshuffled) layout: that free
    /// function has no `LAIATH_Q5K_SHUFFLE` branch, so the on-disk data is
    /// always verbatim-qh regardless of that env var (which only affects the
    /// AOS-sourced `convert_moe_q5k_to_soa` path above). This constructor
    /// therefore only ever produces the verbatim-qh layout, matching what's
    /// actually on disk.
    pub fn from_prefetched_soa(
        soa_concat: &[u8],
        n_experts: usize,
        nrows: usize,
        ncols: usize,
        gpu: &laiath_kernels::gpu::GpuDevice,
    ) -> Result<Self, anyhow::Error> {
        const D_BYTES: usize = 2;
        const DMIN_BYTES: usize = 2;
        const SCALES_BYTES: usize = 12;
        const QH_BYTES: usize = 32;
        const QS_BYTES: usize = 128;
        const QK_K: usize = 256;

        let blocks_per_row = ncols / QK_K;
        let blocks_per_expert = nrows * blocks_per_row;
        let d_len_e = blocks_per_expert * D_BYTES;
        let dmin_len_e = blocks_per_expert * DMIN_BYTES;
        let sc_len_e = blocks_per_expert * SCALES_BYTES;
        let qh_len_e = blocks_per_expert * QH_BYTES;
        let qs_len_e = blocks_per_expert * QS_BYTES;
        let record_len = d_len_e + dmin_len_e + sc_len_e + qh_len_e + qs_len_e;

        assert_eq!(
            soa_concat.len(),
            n_experts * record_len,
            "Q5K prefetched SOA: byte size mismatch (record_len={record_len}, n_experts={n_experts})"
        );

        let d_total = n_experts * d_len_e;
        let dmin_total = n_experts * dmin_len_e;
        let sc_total = n_experts * sc_len_e;
        let qh_total = n_experts * qh_len_e;
        let qs_total = n_experts * qs_len_e;
        let arena_bytes = d_total + dmin_total + sc_total + qh_total + qs_total + 256;

        let mut d_buf = try_host_zeroed(d_total, "Q5_K SOA d plane")?;
        let mut dmin_buf = try_host_zeroed(dmin_total, "Q5_K SOA dmin plane")?;
        let mut sc_buf = try_host_zeroed(sc_total, "Q5_K SOA scales plane")?;
        let mut qh_buf = try_host_zeroed(qh_total, "Q5_K SOA qh plane")?;
        let mut qs_buf = try_host_zeroed(qs_total, "Q5_K SOA qs plane")?;

        for e in 0..n_experts {
            let rec = &soa_concat[e * record_len..(e + 1) * record_len];
            let (d_e, rest) = rec.split_at(d_len_e);
            let (dmin_e, rest) = rest.split_at(dmin_len_e);
            let (sc_e, rest) = rest.split_at(sc_len_e);
            let (qh_e, qs_e) = rest.split_at(qh_len_e);
            d_buf[e * d_len_e..(e + 1) * d_len_e].copy_from_slice(d_e);
            dmin_buf[e * dmin_len_e..(e + 1) * dmin_len_e].copy_from_slice(dmin_e);
            sc_buf[e * sc_len_e..(e + 1) * sc_len_e].copy_from_slice(sc_e);
            qh_buf[e * qh_len_e..(e + 1) * qh_len_e].copy_from_slice(qh_e);
            qs_buf[e * qs_len_e..(e + 1) * qs_len_e].copy_from_slice(qs_e);
        }

        let mut arena = laiath_kernels::gpu::DeviceArena::new(gpu, arena_bytes)?;
        let d = arena.alloc::<u8>(d_total)?;
        let dmin = arena.alloc::<u8>(dmin_total)?;
        let scales = arena.alloc::<u8>(sc_total)?;
        let qh = arena.alloc::<u8>(qh_total)?;
        let qs = arena.alloc::<u8>(qs_total)?;

        d.copy_from_host(&d_buf)?;
        dmin.copy_from_host(&dmin_buf)?;
        scales.copy_from_host(&sc_buf)?;
        qh.copy_from_host(&qh_buf)?;
        qs.copy_from_host(&qs_buf)?;

        Ok(Self { d, dmin, scales, qh, qs, nrows, ncols, n_experts, _arena: arena })
    }

    /// Shallow-alias (see `Q4kSoaExperts::alias`).
    pub(crate) fn alias(&self) -> Self {
        Self {
            d: self.d.borrow_raw(), dmin: self.dmin.borrow_raw(),
            scales: self.scales.borrow_raw(), qh: self.qh.borrow_raw(), qs: self.qs.borrow_raw(),
            nrows: self.nrows, ncols: self.ncols, n_experts: self.n_experts,
            _arena: DeviceArena::empty(),
        }
    }
}

/// Q8_0 SOA layout for aligned ESIMD access (MoE routed-down experts).
///
/// Used by the 3 anomalous Q5_K_M layers whose routed ffn_down is Q8_0
/// instead of Q6_K. Splits packed 34-byte GGUF Q8_0 blocks into two
/// contiguous arrays so the batched-perbatch SOA kernel can read scales
/// and int8 values with natural alignment.
///
/// Block layout (34 bytes):
///   [0..2]   d    (fp16 scale)
///   [2..34]  qs   (32 int8 quantized values)
///
/// Memory layout for a single expert weight matrix of shape [nrows, ncols]:
///   blocks_per_row = ncols / 32   (QK8_0 = 32)
///   total_blocks   = nrows * blocks_per_row
#[cfg(feature = "sycl")]
pub struct Q8SoaExperts {
    /// fp16 scales — [n_experts * nrows * blocks_per_row * 2] bytes
    pub scales: DeviceView<u8>,
    /// int8 values — [n_experts * nrows * blocks_per_row * 32] bytes
    pub values: DeviceView<u8>,
    pub nrows: usize,
    pub ncols: usize,
    pub n_experts: usize,
    pub _arena: DeviceArena,
}

#[cfg(feature = "sycl")]
impl Q8SoaExperts {
    /// Convert packed Q8_0 expert weights into SOA layout on the GPU.
    ///
    /// `packed` is the raw bytes of a tensor with shape
    /// [n_experts, nrows, blocks_per_row] × 34 bytes/block.
    pub fn convert_moe_q8_0_to_soa(
        packed: &[u8],
        n_experts: usize,
        nrows: usize,
        ncols: usize,
        gpu: &laiath_kernels::gpu::GpuDevice,
    ) -> Result<Self, anyhow::Error> {
        const Q8_BLOCK_BYTES: usize = 34;
        const QK8_0: usize = 32;
        const SCALE_BYTES: usize = 2;
        const VALUE_BYTES: usize = 32;

        let blocks_per_row = ncols / QK8_0;
        let total_blocks = n_experts * nrows * blocks_per_row;

        assert_eq!(
            packed.len(),
            total_blocks * Q8_BLOCK_BYTES,
            "Q8_0 SOA experts: packed byte size mismatch"
        );

        let scales_total = total_blocks * SCALE_BYTES;
        let values_total = total_blocks * VALUE_BYTES;
        let arena_bytes = scales_total + values_total + 128;

        let mut scales_buf = try_host_zeroed(scales_total, "Q8_0 SOA scales plane")?;
        let mut values_buf = try_host_zeroed(values_total, "Q8_0 SOA values plane")?;

        for blk in 0..total_blocks {
            let src = &packed[blk * Q8_BLOCK_BYTES .. (blk + 1) * Q8_BLOCK_BYTES];
            scales_buf[blk * SCALE_BYTES .. blk * SCALE_BYTES + SCALE_BYTES]
                .copy_from_slice(&src[0..2]);
            values_buf[blk * VALUE_BYTES .. blk * VALUE_BYTES + VALUE_BYTES]
                .copy_from_slice(&src[2..34]);
        }

        let mut arena = laiath_kernels::gpu::DeviceArena::new(gpu, arena_bytes)?;
        let scales = arena.alloc::<u8>(scales_total)?;
        let values = arena.alloc::<u8>(values_total)?;

        scales.copy_from_host(&scales_buf)?;
        values.copy_from_host(&values_buf)?;

        Ok(Self { scales, values, nrows, ncols, n_experts, _arena: arena })
    }

    /// Build directly from the on-disk SOA-only store's per-expert-concatenated
    /// record buffer — see `Q4kSoaExperts::from_prefetched_soa` for the general
    /// rationale. `soa_concat` record layout: `[scales_e][values_e]` per
    /// expert, matching `append_soa_only`'s dtype-8 arm.
    pub fn from_prefetched_soa(
        soa_concat: &[u8],
        n_experts: usize,
        nrows: usize,
        ncols: usize,
        gpu: &laiath_kernels::gpu::GpuDevice,
    ) -> Result<Self, anyhow::Error> {
        const QK8_0: usize = 32;
        const SCALE_BYTES: usize = 2;
        const VALUE_BYTES: usize = 32;

        let blocks_per_row = ncols / QK8_0;
        let blocks_per_expert = nrows * blocks_per_row;
        let scales_len_e = blocks_per_expert * SCALE_BYTES;
        let values_len_e = blocks_per_expert * VALUE_BYTES;
        let record_len = scales_len_e + values_len_e;

        assert_eq!(
            soa_concat.len(),
            n_experts * record_len,
            "Q8_0 prefetched SOA: byte size mismatch (record_len={record_len}, n_experts={n_experts})"
        );

        let scales_total = n_experts * scales_len_e;
        let values_total = n_experts * values_len_e;
        let arena_bytes = scales_total + values_total + 128;

        let mut scales_buf = try_host_zeroed(scales_total, "Q8_0 SOA scales plane")?;
        let mut values_buf = try_host_zeroed(values_total, "Q8_0 SOA values plane")?;

        for e in 0..n_experts {
            let rec = &soa_concat[e * record_len..(e + 1) * record_len];
            let (sc_e, val_e) = rec.split_at(scales_len_e);
            scales_buf[e * scales_len_e..(e + 1) * scales_len_e].copy_from_slice(sc_e);
            values_buf[e * values_len_e..(e + 1) * values_len_e].copy_from_slice(val_e);
        }

        let mut arena = laiath_kernels::gpu::DeviceArena::new(gpu, arena_bytes)?;
        let scales = arena.alloc::<u8>(scales_total)?;
        let values = arena.alloc::<u8>(values_total)?;

        scales.copy_from_host(&scales_buf)?;
        values.copy_from_host(&values_buf)?;

        Ok(Self { scales, values, nrows, ncols, n_experts, _arena: arena })
    }

    /// Shallow-alias (see `Q4kSoaExperts::alias`).
    pub(crate) fn alias(&self) -> Self {
        Self {
            scales: self.scales.borrow_raw(), values: self.values.borrow_raw(),
            nrows: self.nrows, ncols: self.ncols, n_experts: self.n_experts,
            _arena: DeviceArena::empty(),
        }
    }
}

/// Q5_1 SOA layout for aligned ESIMD access (MoE experts).
///
/// GGML Q5_1 block layout (24 bytes / 32 elements):
///   [0..2]    d  (fp16 super-block scale)
///   [2..4]    m  (fp16 super-block min)
///   [4..8]    qh (4 bytes — 32 high bits, one per element)
///   [8..24]   qs (16 bytes — nibble-packed low 4 bits, 32 elements)
///
/// Dequant: `value = qs_4bit[i] * d + (qh_bit[i] ? d : 0) + m`.
///
/// Memory layout for a single expert weight matrix [nrows, ncols]:
///   blocks_per_row = ncols / 32  (QK5_1 = 32)
///   total_blocks   = nrows * blocks_per_row
///
/// Used by Gemma 4 26B-A4B's `ffn_down_exps.weight` on layers 0..28
/// (layer 29 ships Q8_0). Loader picks the right SOA struct per layer
/// based on the GGUF tensor's dtype.
#[cfg(feature = "sycl")]
pub struct Q5_1SoaExperts {
    /// fp16 d (super-block scale) — [n_experts * nrows * blocks_per_row * 2] bytes
    pub d: DeviceView<u8>,
    /// fp16 m (super-block min)   — [n_experts * nrows * blocks_per_row * 2] bytes
    pub m: DeviceView<u8>,
    /// 4-byte qh (high bits)      — [n_experts * nrows * blocks_per_row * 4] bytes
    pub qh: DeviceView<u8>,
    /// 16-byte qs (low nibbles)   — [n_experts * nrows * blocks_per_row * 16] bytes
    pub qs: DeviceView<u8>,
    pub nrows: usize,
    pub ncols: usize,
    pub n_experts: usize,
    pub _arena: DeviceArena,
}

#[cfg(feature = "sycl")]
impl Q5_1SoaExperts {
    /// Convert packed Q5_1 expert weights into SOA layout on the GPU.
    ///
    /// `packed` is the raw bytes of a tensor with shape
    /// `[n_experts, nrows, blocks_per_row] × 24 bytes/block`.
    pub fn convert_moe_q5_1_to_soa(
        packed: &[u8],
        n_experts: usize,
        nrows: usize,
        ncols: usize,
        gpu: &laiath_kernels::gpu::GpuDevice,
    ) -> Result<Self, anyhow::Error> {
        const Q5_1_BLOCK_BYTES: usize = 24;
        const QK5_1: usize = 32;
        const D_BYTES: usize = 2;
        const M_BYTES: usize = 2;
        const QH_BYTES: usize = 4;
        const QS_BYTES: usize = 16;

        assert_eq!(ncols % QK5_1, 0,
            "Q5_1 SOA experts: ncols={ncols} not multiple of {QK5_1}");
        let blocks_per_row = ncols / QK5_1;
        let total_blocks = n_experts * nrows * blocks_per_row;

        assert_eq!(packed.len(), total_blocks * Q5_1_BLOCK_BYTES,
            "Q5_1 SOA experts: packed byte size mismatch (got {}, expected {})",
            packed.len(), total_blocks * Q5_1_BLOCK_BYTES);

        let d_total  = total_blocks * D_BYTES;
        let m_total  = total_blocks * M_BYTES;
        let qh_total = total_blocks * QH_BYTES;
        let qs_total = total_blocks * QS_BYTES;
        let arena_bytes = d_total + m_total + qh_total + qs_total + 256;

        let (d_buf, m_buf, qh_buf, qs_buf) = split_q5_1_to_soa(packed);

        let mut arena = laiath_kernels::gpu::DeviceArena::new(gpu, arena_bytes)?;
        let d  = arena.alloc::<u8>(d_total)?;
        let m  = arena.alloc::<u8>(m_total)?;
        let qh = arena.alloc::<u8>(qh_total)?;
        let qs = arena.alloc::<u8>(qs_total)?;

        d.copy_from_host(&d_buf)?;
        m.copy_from_host(&m_buf)?;
        qh.copy_from_host(&qh_buf)?;
        qs.copy_from_host(&qs_buf)?;

        Ok(Self { d, m, qh, qs, nrows, ncols, n_experts, _arena: arena })
    }

    /// Allocate an EMPTY (uninitialized) `n_slots`-expert arena — see
    /// `Q4kSoaExperts::alloc_slots`'s doc comment (same slot-arena idea,
    /// Q5_1 plane layout `d, m, qh, qs`).
    pub fn alloc_slots(
        n_slots: usize,
        nrows: usize,
        ncols: usize,
        gpu: &laiath_kernels::gpu::GpuDevice,
    ) -> Result<Self, anyhow::Error> {
        const QK5_1: usize = 32;
        const D_BYTES: usize = 2;
        const M_BYTES: usize = 2;
        const QH_BYTES: usize = 4;
        const QS_BYTES: usize = 16;

        assert_eq!(ncols % QK5_1, 0,
            "Q5_1 SOA experts: ncols={ncols} not multiple of {QK5_1}");
        let blocks_per_row = ncols / QK5_1;
        let total_blocks = n_slots * nrows * blocks_per_row;

        let d_total  = total_blocks * D_BYTES;
        let m_total  = total_blocks * M_BYTES;
        let qh_total = total_blocks * QH_BYTES;
        let qs_total = total_blocks * QS_BYTES;
        let arena_bytes = d_total + m_total + qh_total + qs_total + 256;

        let mut arena = laiath_kernels::gpu::DeviceArena::new(gpu, arena_bytes)?;
        let d  = arena.alloc::<u8>(d_total)?;
        let m  = arena.alloc::<u8>(m_total)?;
        let qh = arena.alloc::<u8>(qh_total)?;
        let qs = arena.alloc::<u8>(qs_total)?;

        Ok(Self { d, m, qh, qs, nrows, ncols, n_experts: n_slots, _arena: arena })
    }

    /// Shallow-alias (see `Q4kSoaExperts::alias`).
    pub(crate) fn alias(&self) -> Self {
        Self {
            d: self.d.borrow_raw(), m: self.m.borrow_raw(),
            qh: self.qh.borrow_raw(), qs: self.qs.borrow_raw(),
            nrows: self.nrows, ncols: self.ncols, n_experts: self.n_experts,
            _arena: DeviceArena::empty(),
        }
    }
}

/// Q6_K SOA layout for aligned ESIMD access (MoE experts).
///
/// Splits the packed 210-byte Q6_K blocks into separate contiguous arrays.
/// Q6_K block layout per K-080 (deleted, no replacement, issue #1177) section 5:
///   [0..128]    ql      (128 bytes, lower 4 bits per weight)
///   [128..192]  qh      (64 bytes, upper 2 bits, 4 weights per byte)
///   [192..208]  scales  (16 bytes, signed int8, 16 sub-blocks)
///   [208..210]  d       (2 bytes, fp16 super-block scale) -- at TAIL
///
/// Memory layout for a single expert weight matrix of shape [nrows, ncols]:
///   blocks_per_row = ncols / 256  (QK_K = 256)
///   total_blocks   = nrows * blocks_per_row
///
/// Arrays stored in "block-major" order: block index is (row * blocks_per_row + b).
#[cfg(feature = "sycl")]
pub struct Q6kSoaExperts {
    /// lower 4 bits — [n_experts * nrows * blocks_per_row * 128] bytes
    pub ql: DeviceView<u8>,
    /// upper 2 bits — [n_experts * nrows * blocks_per_row * 64] bytes
    pub qh: DeviceView<u8>,
    /// signed int8 sub-block scales (16 sub-blocks per block)
    /// [n_experts * nrows * blocks_per_row * 16] bytes
    pub scales: DeviceView<u8>,
    /// fp16 super-block scale — [n_experts * nrows * blocks_per_row * 2] bytes
    pub d: DeviceView<u8>,
    /// rows per expert (e.g. 2048 for down projection = hidden_size)
    pub nrows: usize,
    /// column dimension (e.g. 512 for down projection = intermediate)
    pub ncols: usize,
    /// number of experts (e.g. 256)
    pub n_experts: usize,
    /// owns all four device arrays above
    pub _arena: DeviceArena,
}

#[cfg(feature = "sycl")]
impl Q6kSoaExperts {
    /// Convert packed Q6_K expert weights into SOA layout on the GPU.
    ///
    /// `packed` is the raw bytes of a tensor with shape
    /// [n_experts, nrows, blocks_per_row] x 210 bytes/block.
    ///
    /// Q6_K block layout (210 bytes):
    ///   [0..128]   ql     (128 bytes)
    ///   [128..192] qh     (64 bytes)
    ///   [192..208] scales (16 bytes, signed int8)
    ///   [208..210] d      (fp16)
    pub fn convert_moe_q6k_to_soa(
        packed: &[u8],
        n_experts: usize,
        nrows: usize,
        ncols: usize,
        gpu: &laiath_kernels::gpu::GpuDevice,
    ) -> Result<Self, anyhow::Error> {
        const Q6K_BLOCK_BYTES: usize = 210;
        const QK_K: usize = 256;
        const QL_BYTES: usize = 128;
        const QH_BYTES: usize = 64;
        const SCALES_BYTES: usize = 16;
        const D_BYTES: usize = 2;

        let blocks_per_row = ncols / QK_K;
        let total_blocks = n_experts * nrows * blocks_per_row;

        assert_eq!(
            packed.len(),
            total_blocks * Q6K_BLOCK_BYTES,
            "Q6K SOA: packed byte size mismatch"
        );

        let ql_total     = total_blocks * QL_BYTES;
        let qh_total     = total_blocks * QH_BYTES;
        let scales_total = total_blocks * SCALES_BYTES;
        let d_total      = total_blocks * D_BYTES;
        // Extra 256 bytes: arena alignment headroom
        let arena_bytes = ql_total + qh_total + scales_total + d_total + 256;

        let mut ql_buf     = try_host_zeroed(ql_total, "Q6_K SOA ql plane")?;
        let mut qh_buf     = try_host_zeroed(qh_total, "Q6_K SOA qh plane")?;
        let mut scales_buf = try_host_zeroed(scales_total, "Q6_K SOA scales plane")?;
        let mut d_buf      = try_host_zeroed(d_total, "Q6_K SOA d plane")?;

        for blk in 0..total_blocks {
            let src = &packed[blk * Q6K_BLOCK_BYTES .. (blk + 1) * Q6K_BLOCK_BYTES];
            ql_buf    [blk * QL_BYTES     .. blk * QL_BYTES     + QL_BYTES     ].copy_from_slice(&src[0..128]);
            qh_buf    [blk * QH_BYTES     .. blk * QH_BYTES     + QH_BYTES     ].copy_from_slice(&src[128..192]);
            scales_buf[blk * SCALES_BYTES .. blk * SCALES_BYTES + SCALES_BYTES ].copy_from_slice(&src[192..208]);
            d_buf     [blk * D_BYTES      .. blk * D_BYTES      + D_BYTES      ].copy_from_slice(&src[208..210]);
        }

        let mut arena = laiath_kernels::gpu::DeviceArena::new(gpu, arena_bytes)?;
        let ql     = arena.alloc::<u8>(ql_total)?;
        let qh     = arena.alloc::<u8>(qh_total)?;
        let scales = arena.alloc::<u8>(scales_total)?;
        let d      = arena.alloc::<u8>(d_total)?;

        ql.copy_from_host(&ql_buf)?;
        qh.copy_from_host(&qh_buf)?;
        scales.copy_from_host(&scales_buf)?;
        d.copy_from_host(&d_buf)?;

        Ok(Self { ql, qh, scales, d, nrows, ncols, n_experts, _arena: arena })
    }

    /// Build directly from the on-disk SOA-only store's per-expert-concatenated
    /// record buffer — see `Q4kSoaExperts::from_prefetched_soa` for the general
    /// rationale. `soa_concat` record layout: `[ql_e][qh_e][sc_e][d_e]` per
    /// expert, matching `append_soa_only`'s dtype-14 arm (`split_q6k_to_soa`).
    pub fn from_prefetched_soa(
        soa_concat: &[u8],
        n_experts: usize,
        nrows: usize,
        ncols: usize,
        gpu: &laiath_kernels::gpu::GpuDevice,
    ) -> Result<Self, anyhow::Error> {
        const QL_BYTES: usize = 128;
        const QH_BYTES: usize = 64;
        const SCALES_BYTES: usize = 16;
        const D_BYTES: usize = 2;
        const QK_K: usize = 256;

        let blocks_per_row = ncols / QK_K;
        let blocks_per_expert = nrows * blocks_per_row;
        let ql_len_e = blocks_per_expert * QL_BYTES;
        let qh_len_e = blocks_per_expert * QH_BYTES;
        let sc_len_e = blocks_per_expert * SCALES_BYTES;
        let d_len_e = blocks_per_expert * D_BYTES;
        let record_len = ql_len_e + qh_len_e + sc_len_e + d_len_e;

        assert_eq!(
            soa_concat.len(),
            n_experts * record_len,
            "Q6K prefetched SOA: byte size mismatch (record_len={record_len}, n_experts={n_experts})"
        );

        let ql_total = n_experts * ql_len_e;
        let qh_total = n_experts * qh_len_e;
        let scales_total = n_experts * sc_len_e;
        let d_total = n_experts * d_len_e;
        let arena_bytes = ql_total + qh_total + scales_total + d_total + 256;

        let mut ql_buf = try_host_zeroed(ql_total, "Q6_K SOA ql plane")?;
        let mut qh_buf = try_host_zeroed(qh_total, "Q6_K SOA qh plane")?;
        let mut scales_buf = try_host_zeroed(scales_total, "Q6_K SOA scales plane")?;
        let mut d_buf = try_host_zeroed(d_total, "Q6_K SOA d plane")?;

        for e in 0..n_experts {
            let rec = &soa_concat[e * record_len..(e + 1) * record_len];
            let (ql_e, rest) = rec.split_at(ql_len_e);
            let (qh_e, rest) = rest.split_at(qh_len_e);
            let (sc_e, d_e) = rest.split_at(sc_len_e);
            ql_buf[e * ql_len_e..(e + 1) * ql_len_e].copy_from_slice(ql_e);
            qh_buf[e * qh_len_e..(e + 1) * qh_len_e].copy_from_slice(qh_e);
            scales_buf[e * sc_len_e..(e + 1) * sc_len_e].copy_from_slice(sc_e);
            d_buf[e * d_len_e..(e + 1) * d_len_e].copy_from_slice(d_e);
        }

        let mut arena = laiath_kernels::gpu::DeviceArena::new(gpu, arena_bytes)?;
        let ql = arena.alloc::<u8>(ql_total)?;
        let qh = arena.alloc::<u8>(qh_total)?;
        let scales = arena.alloc::<u8>(scales_total)?;
        let d = arena.alloc::<u8>(d_total)?;

        ql.copy_from_host(&ql_buf)?;
        qh.copy_from_host(&qh_buf)?;
        scales.copy_from_host(&scales_buf)?;
        d.copy_from_host(&d_buf)?;

        Ok(Self { ql, qh, scales, d, nrows, ncols, n_experts, _arena: arena })
    }

    /// Shallow-alias (see `Q4kSoaExperts::alias`).
    pub(crate) fn alias(&self) -> Self {
        Self {
            ql: self.ql.borrow_raw(), qh: self.qh.borrow_raw(),
            scales: self.scales.borrow_raw(), d: self.d.borrow_raw(),
            nrows: self.nrows, ncols: self.ncols, n_experts: self.n_experts,
            _arena: DeviceArena::empty(),
        }
    }
}

/// SOA storage for a standalone (non-MoE) 2-D K-quant tensor or a Q8_0 tensor
/// on the fast decode path. Replaces the Q4_0-era 2-view tuple
/// `Option<(DeviceView<u8>, DeviceView<u8>)>` for dtypes that need more than
/// 2 views per block.
///
/// Per-variant layout (K-080 (deleted, no replacement, issue #1177) §§3-5):
/// - Q4K: d (fp16), dmin (fp16), scales (12 B packed), qs (128 B) = 144 B/block
/// - Q5K: d, dmin, scales (12 B), qh_pre (32 B pre-shuffled per K-080 (deleted, no replacement, issue #1177) §4),
///   qs (128 B) = 176 B/block
/// - Q6K: ql (128 B), qh (64 B), scales (16 B i8), d (fp16) = 210 B/block
///   (note: d is at the TAIL of the block; signed int8 scales; no dmin)
/// - Q8_0: scales (fp16), values (i8) = 34 B/block — included so a single
///   `MatvecBf16InF32OutFn` signature covers all four dtypes uniformly
///   (research.md §2.5 / post-synth P3-3 unified enum decision).
///
/// Phase 1b plumbing: variants are populated by `convert_layers_to_soa`;
/// consumer (forward dispatch) wiring lands in Phase-2 step 1+.
///
/// Lifetime: views borrow from the per-tensor `DeviceArena` allocated by
/// `upload_soa_quad` / `upload_soa_pent`; the arena is retained in the
/// layer's `_kq_soa_arenas` vec and released when the layer drops.
#[cfg(feature = "sycl")]
#[allow(non_camel_case_types)]
pub enum KQuantSoa {
    Q4K {
        d: DeviceView<u8>,
        dmin: DeviceView<u8>,
        scales: DeviceView<u8>,
        qs: DeviceView<u8>,
    },
    Q5K {
        d: DeviceView<u8>,
        dmin: DeviceView<u8>,
        scales: DeviceView<u8>,
        qh: DeviceView<u8>,
        qs: DeviceView<u8>,
    },
    Q6K {
        ql: DeviceView<u8>,
        qh: DeviceView<u8>,
        scales: DeviceView<u8>,
        d: DeviceView<u8>,
    },
    Q8_0 {
        scales: DeviceView<u8>,
        values: DeviceView<u8>,
    },
}

#[cfg(feature = "sycl")]
impl KQuantSoa {
    /// Shallow-alias every `DeviceView` field: the returned value borrows the
    /// same device memory as `self` and must not outlive it (enforced by the
    /// `PrefillLayer<'a>` wrapper around `load_layer_prefill`'s alias path).
    pub(crate) fn borrow_raw(&self) -> Self {
        match self {
            KQuantSoa::Q4K { d, dmin, scales, qs } => KQuantSoa::Q4K {
                d: d.borrow_raw(), dmin: dmin.borrow_raw(), scales: scales.borrow_raw(), qs: qs.borrow_raw(),
            },
            KQuantSoa::Q5K { d, dmin, scales, qh, qs } => KQuantSoa::Q5K {
                d: d.borrow_raw(), dmin: dmin.borrow_raw(), scales: scales.borrow_raw(),
                qh: qh.borrow_raw(), qs: qs.borrow_raw(),
            },
            KQuantSoa::Q6K { ql, qh, scales, d } => KQuantSoa::Q6K {
                ql: ql.borrow_raw(), qh: qh.borrow_raw(), scales: scales.borrow_raw(), d: d.borrow_raw(),
            },
            KQuantSoa::Q8_0 { scales, values } => KQuantSoa::Q8_0 {
                scales: scales.borrow_raw(), values: values.borrow_raw(),
            },
        }
    }
}

/// Zero-copy byte-slicer for a single Q4_K block (research.md §2.2 /
/// beta §(a)): returns `(d:2, dmin:2, scales:12, qs:128)` slices into the
/// packed 144-byte block. Single source of truth for the byte offsets
/// (avoids the historical K-080 (deleted, no replacement, issue #1177) §8 cross-byte bug).
#[inline]
fn split_q4k_block(packed: &[u8]) -> (&[u8], &[u8], &[u8], &[u8]) {
    debug_assert_eq!(packed.len(), 144, "Q4_K block must be 144 B");
    (&packed[0..2], &packed[2..4], &packed[4..16], &packed[16..144])
}

/// Split packed Q4_K bytes into SOA: (d, dmin, scales, qs).
///
/// Block layout per K-080 (deleted, no replacement, issue #1177) §3: 144 B = [d:fp16, dmin:fp16, scales:u8[12], qs:u8[128]].
/// The `scales[12]` packed layout is preserved (not pre-expanded to 16 B) —
/// K-080 (deleted, no replacement, issue #1177) §8 warns against re-introducing the cross-byte-boundary bug. The
/// in-kernel `decode_q4k_scales` decoder (research.md §1.1 / K-080 (deleted, no replacement, issue #1177) §3) will
/// consume the packed layout verbatim.
pub fn split_q4k_to_soa(packed: &[u8]) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    const BLOCK: usize = 144;
    let n_blocks = packed.len() / BLOCK;
    debug_assert_eq!(packed.len(), n_blocks * BLOCK, "Q4_K: packed size must be a multiple of 144");
    let mut d_buf    = Vec::with_capacity(n_blocks * 2);
    let mut dmin_buf = Vec::with_capacity(n_blocks * 2);
    let mut sc_buf   = Vec::with_capacity(n_blocks * 12);
    let mut qs_buf   = Vec::with_capacity(n_blocks * 128);
    for blk in 0..n_blocks {
        let src = &packed[blk * BLOCK .. (blk + 1) * BLOCK];
        let (d, dmin, sc, qs) = split_q4k_block(src);
        d_buf.extend_from_slice(d);
        dmin_buf.extend_from_slice(dmin);
        sc_buf.extend_from_slice(sc);
        qs_buf.extend_from_slice(qs);
    }
    (d_buf, dmin_buf, sc_buf, qs_buf)
}

/// Split packed Q5_K bytes into SOA: (d, dmin, scales, qh_pre, qs).
///
/// Block layout per K-080 (deleted, no replacement, issue #1177) §4: 176 B = [d:fp16, dmin:fp16, scales:u8[12],
/// qh:u8[32], qs:u8[128]].
///
/// **qh PRE-SHUFFLE** (research.md §1.3 host-pre-shuffle + K-080 (deleted, no replacement, issue #1177) §4
/// qh-bit-transpose): each 32-weight sub-block's 32 high bits are collected
/// into a contiguous 4-byte lane so the in-kernel read collapses to one
/// `block_load<uint32_t,1>` instead of 32 scatter-gather bit tests.
///
/// **Design decision (2026-05-04, Q5_K_M enablement follow-up)**: the
/// verbatim copy is retained as the final layout. The current LAIATH Q5_K
/// SOA GEMV kernels (`esimd_q5k_dot_soa` in `esimd_moe_batched.cpp` and the
/// three fused MoE variants) use a 4-chunk × 32-wide structure that already
/// reads the qh bytes stride-1 via a single
/// `block_load<uint8_t,32>(qh_ptr, alignment<32>)` per block — the qh
/// vector then stays in L1 across the 4 per-block chunks, and each chunk
/// extracts its lo/hi bits with two vector ops. The skill's
/// `preshuffle_qh5` targets a monolithic VL=512 algorithm that folds
/// 8 × 64-wide extraction into a stride-1 load; adapting LAIATH's
/// chunk-major kernels to consume pre-shuffled qh would require the
/// monolithic rewrite without changing the bandwidth profile. Per K-080 (deleted, no replacement, issue #1177)
/// §4 analysis, pre-shuffle is deferred until (if ever) the kernels are
/// rewritten to VL=512 monolithic form.
#[allow(clippy::type_complexity)] // one Vec per SOA plane; pub signature kept
pub fn split_q5k_to_soa(packed: &[u8]) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    const BLOCK: usize = 176;
    let n_blocks = packed.len() / BLOCK;
    debug_assert_eq!(packed.len(), n_blocks * BLOCK, "Q5_K: packed size must be a multiple of 176");
    let mut d_buf    = Vec::with_capacity(n_blocks * 2);
    let mut dmin_buf = Vec::with_capacity(n_blocks * 2);
    let mut sc_buf   = Vec::with_capacity(n_blocks * 12);
    let mut qh_buf   = Vec::with_capacity(n_blocks * 32);
    let mut qs_buf   = Vec::with_capacity(n_blocks * 128);
    for blk in 0..n_blocks {
        let src = &packed[blk * BLOCK .. (blk + 1) * BLOCK];
        d_buf   .extend_from_slice(&src[0..2]);
        dmin_buf.extend_from_slice(&src[2..4]);
        sc_buf  .extend_from_slice(&src[4..16]);
        // Verbatim copy retained — the current Q5_K SOA kernels are already
        // stride-1 in qh (one aligned `block_load<uint8_t,32>` per block,
        // then stride-1 bit extraction across 4 chunks) and don't benefit
        // from pre-shuffle per K-080 (deleted, no replacement, issue #1177) §4 analysis 2026-05-04. A VL=512
        // monolithic rewrite would be required to consume pre-shuffled qh
        // and is deferred.
        qh_buf  .extend_from_slice(&src[16..48]);
        qs_buf  .extend_from_slice(&src[48..176]);
    }
    (d_buf, dmin_buf, sc_buf, qh_buf, qs_buf)
}

/// Split packed Q6_K bytes into SOA: (ql, qh, scales, d).
///
/// Block layout per K-080 (deleted, no replacement, issue #1177) §5: 210 B = [ql:u8[128], qh:u8[64], scales:i8[16], d:fp16].
/// Note order difference from other K-quants: ql+qh first, scales+d at the TAIL.
/// `scales` is **signed int8** (16 sub-blocks per super-block — no dmin).
/// The fp16 `d` sits at bytes [208..210].
pub fn split_q6k_to_soa(packed: &[u8]) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    const BLOCK: usize = 210;
    let n_blocks = packed.len() / BLOCK;
    debug_assert_eq!(packed.len(), n_blocks * BLOCK, "Q6_K: packed size must be a multiple of 210");
    let mut ql_buf = Vec::with_capacity(n_blocks * 128);
    let mut qh_buf = Vec::with_capacity(n_blocks * 64);
    let mut sc_buf = Vec::with_capacity(n_blocks * 16);
    let mut d_buf  = Vec::with_capacity(n_blocks * 2);
    for blk in 0..n_blocks {
        let src = &packed[blk * BLOCK .. (blk + 1) * BLOCK];
        ql_buf.extend_from_slice(&src[0..128]);
        qh_buf.extend_from_slice(&src[128..192]);
        sc_buf.extend_from_slice(&src[192..208]);
        d_buf .extend_from_slice(&src[208..210]);
    }
    (ql_buf, qh_buf, sc_buf, d_buf)
}

/// Split packed Q5_1 bytes into SOA: (d, m, qh, qs).
///
/// Block layout: 24 B = [d:fp16, m:fp16, qh:u8[4], qs:u8[16]] (see
/// `Q5_1SoaExperts` doc comment for the full field description). Field
/// order matches `Q5_1SoaExperts`'s `d, m, qh, qs` layout.
pub fn split_q5_1_to_soa(packed: &[u8]) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    const BLOCK: usize = 24;
    let n_blocks = packed.len() / BLOCK;
    debug_assert_eq!(packed.len(), n_blocks * BLOCK, "Q5_1: packed size must be a multiple of 24");
    let mut d_buf  = Vec::with_capacity(n_blocks * 2);
    let mut m_buf  = Vec::with_capacity(n_blocks * 2);
    let mut qh_buf = Vec::with_capacity(n_blocks * 4);
    let mut qs_buf = Vec::with_capacity(n_blocks * 16);
    for blk in 0..n_blocks {
        let src = &packed[blk * BLOCK .. (blk + 1) * BLOCK];
        d_buf .extend_from_slice(&src[0..2]);
        m_buf .extend_from_slice(&src[2..4]);
        qh_buf.extend_from_slice(&src[4..8]);
        qs_buf.extend_from_slice(&src[8..24]);
    }
    (d_buf, m_buf, qh_buf, qs_buf)
}

/// Upload SOA quad (Q4_K / Q6_K) to GPU: four host buffers → four device views
/// + the owning arena. Uses one `DeviceArena` per call (research.md §2.4);
/// the caller retains the arena in the per-layer `_kq_soa_arenas` vec.
#[cfg(feature = "sycl")]
fn upload_soa_quad(
    a: &[u8], b: &[u8], c: &[u8], d: &[u8], gpu: &GpuDevice,
) -> Result<(DeviceView<u8>, DeviceView<u8>, DeviceView<u8>, DeviceView<u8>, DeviceArena), anyhow::Error> {
    let total = a.len() + b.len() + c.len() + d.len() + 256;
    let mut arena = DeviceArena::new(gpu, total)?;
    let va = arena.alloc::<u8>(a.len())?;
    va.copy_from_host(a)?;
    let vb = arena.alloc::<u8>(b.len())?;
    vb.copy_from_host(b)?;
    let vc = arena.alloc::<u8>(c.len())?;
    vc.copy_from_host(c)?;
    let vd = arena.alloc::<u8>(d.len())?;
    vd.copy_from_host(d)?;
    Ok((va, vb, vc, vd, arena))
}

/// Upload SOA pent (Q5_K only) to GPU: five host buffers → five device views.
#[cfg(feature = "sycl")]
fn upload_soa_pent(
    a: &[u8], b: &[u8], c: &[u8], d: &[u8], e: &[u8], gpu: &GpuDevice,
) -> Result<(DeviceView<u8>, DeviceView<u8>, DeviceView<u8>, DeviceView<u8>, DeviceView<u8>, DeviceArena), anyhow::Error> {
    let total = a.len() + b.len() + c.len() + d.len() + e.len() + 256;
    let mut arena = DeviceArena::new(gpu, total)?;
    let va = arena.alloc::<u8>(a.len())?;
    va.copy_from_host(a)?;
    let vb = arena.alloc::<u8>(b.len())?;
    vb.copy_from_host(b)?;
    let vc = arena.alloc::<u8>(c.len())?;
    vc.copy_from_host(c)?;
    let vd = arena.alloc::<u8>(d.len())?;
    vd.copy_from_host(d)?;
    let ve = arena.alloc::<u8>(e.len())?;
    ve.copy_from_host(e)?;
    Ok((va, vb, vc, vd, ve, arena))
}

/// Split packed Q4_0 bytes into SOA: (scales_bytes, nibbles_bytes).
/// Input: packed Q4_0 blocks, each 18 bytes = [d:fp16(2), qs:u8[16](16)]
/// Output: (scales: Vec<u8> of fp16 bytes, nibbles: Vec<u8> of 16 B per block)
/// Per-block intra-layout is preserved: qs[i] lo -> weight[i], hi -> weight[i+16].
/// Sycl-only consumer (the streaming weight uploader at line ~1745).
#[cfg(feature = "sycl")]
fn split_q4_0_to_soa(packed: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let block_bytes = 18;
    let n_blocks = packed.len() / block_bytes;
    let mut scales  = Vec::with_capacity(n_blocks * 2);
    let mut nibbles = Vec::with_capacity(n_blocks * 16);
    for b in 0..n_blocks {
        let off = b * block_bytes;
        scales.extend_from_slice(&packed[off..off + 2]);
        nibbles.extend_from_slice(&packed[off + 2..off + 18]);
    }
    (scales, nibbles)
}

/// Split packed Q8_0 bytes into SOA: (scales_bytes, values_bytes).
/// Input: packed Q8_0 blocks, each 34 bytes = [d:fp16(2), qs:int8[32](32)]
/// Output: (scales: Vec<u8> of fp16, values: Vec<u8> of int8)
/// Sycl-only consumer (the streaming weight uploader at line ~1746).
#[cfg(feature = "sycl")]
pub(crate) fn split_q8_to_soa(packed: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let block_bytes = 34;
    let n_blocks = packed.len() / block_bytes;
    let mut scales = Vec::with_capacity(n_blocks * 2);
    let mut values = Vec::with_capacity(n_blocks * 32);
    for b in 0..n_blocks {
        let off = b * block_bytes;
        scales.extend_from_slice(&packed[off..off + 2]);
        values.extend_from_slice(&packed[off + 2..off + 34]);
    }
    (scales, values)
}

/// Upload SOA pair to GPU, returning (scales_view, values_view, arena).
#[cfg(feature = "sycl")]
fn upload_soa_pair(
    scales: &[u8], values: &[u8], gpu: &GpuDevice,
) -> Result<(DeviceView<u8>, DeviceView<u8>, DeviceArena), anyhow::Error> {
    let total = scales.len() + values.len() + 256;
    let mut arena = DeviceArena::new(gpu, total)?;
    let sv = arena.alloc::<u8>(scales.len())?;
    sv.copy_from_host(scales)?;
    let vv = arena.alloc::<u8>(values.len())?;
    vv.copy_from_host(values)?;
    Ok((sv, vv, arena))
}

/// Module-level Q4_0/Q8_0 SOA converter (hoisted from `convert_layers_q8_to_soa`
/// so the offload path `load_layer` can reuse it). Downloads the packed tensor,
/// splits to (scales, values), re-uploads. Returns the 2-view pair + its arena.
#[cfg(feature = "sycl")]
pub(crate) fn soa_convert_one(dv: &DeviceView<u8>, dtype: u32, gpu: &GpuDevice)
    -> Result<((DeviceView<u8>, DeviceView<u8>), DeviceArena), anyhow::Error>
{
    let mut host = vec![0u8; dv.len()];
    dv.copy_to_host(&mut host)?;
    let (s, v) = match dtype {
        2 => split_q4_0_to_soa(&host),  // Q4_0
        8 => split_q8_to_soa(&host),    // Q8_0
        other => return Err(anyhow::anyhow!("soa_convert_one: unsupported dtype {other}")),
    };
    let (sv, vv, arena) = upload_soa_pair(&s, &v, gpu)?;
    Ok(((sv, vv), arena))
}

/// WP-DK1 (preferred path): convert a Q4_K gate + up pair
/// into ONE arena laid out plane-major `[d_g,d_u | dmin_g,dmin_u | sc_g,sc_u |
/// qs_g,qs_u]`, so each plane of `gate` is immediately followed by the same
/// plane of `up` (the arena alloc is sequential, align 1). The two returned
/// `KQuantSoa::Q4K` are the ordinary per-tensor views (bit-identical content);
/// `moe_forward_minicpm5` runs gate+up as one `[gate rows; up rows]` m=1 launch
/// from gate's plane bases when it verifies that adjacency. No extra memory.
#[cfg(feature = "sycl")]
fn soa_convert_q4k_pair(gate: &DeviceView<u8>, up: &DeviceView<u8>, gpu: &GpuDevice)
    -> Result<(KQuantSoa, KQuantSoa, DeviceArena), anyhow::Error>
{
    let mut hg = vec![0u8; gate.len()];
    gate.copy_to_host(&mut hg)?;
    let mut hu = vec![0u8; up.len()];
    up.copy_to_host(&mut hu)?;
    let (gd, gm, gs, gq) = split_q4k_to_soa(&hg);
    let (ud, um, us, uq) = split_q4k_to_soa(&hu);
    let total = gd.len() + gm.len() + gs.len() + gq.len()
        + ud.len() + um.len() + us.len() + uq.len() + 256;
    let mut arena = DeviceArena::new(gpu, total)?;
    fn plane(arena: &mut DeviceArena, g: &[u8], u: &[u8])
        -> Result<(DeviceView<u8>, DeviceView<u8>), anyhow::Error>
    {
        let vg = arena.alloc::<u8>(g.len())?;
        vg.copy_from_host(g)?;
        let vu = arena.alloc::<u8>(u.len())?;
        vu.copy_from_host(u)?;
        Ok((vg, vu))
    }
    let (g_d, u_d) = plane(&mut arena, &gd, &ud)?;
    let (g_m, u_m) = plane(&mut arena, &gm, &um)?;
    let (g_s, u_s) = plane(&mut arena, &gs, &us)?;
    let (g_q, u_q) = plane(&mut arena, &gq, &uq)?;
    Ok((
        KQuantSoa::Q4K { d: g_d, dmin: g_m, scales: g_s, qs: g_q },
        KQuantSoa::Q4K { d: u_d, dmin: u_m, scales: u_s, qs: u_q },
        arena,
    ))
}

/// Module-level K-quant SOA converter (hoisted; see `soa_convert_one`).
#[cfg(feature = "sycl")]
pub(crate) fn soa_convert_kquant(dv: &DeviceView<u8>, dtype: u32, gpu: &GpuDevice)
    -> Result<(KQuantSoa, DeviceArena), anyhow::Error>
{
    let mut host = vec![0u8; dv.len()];
    dv.copy_to_host(&mut host)?;
    match dtype {
        12 => {
            let (d, dmin, scales, qs) = split_q4k_to_soa(&host);
            let (dv_d, dv_dmin, dv_scales, dv_qs, arena) = upload_soa_quad(&d, &dmin, &scales, &qs, gpu)?;
            Ok((KQuantSoa::Q4K { d: dv_d, dmin: dv_dmin, scales: dv_scales, qs: dv_qs }, arena))
        }
        13 => {
            let (d, dmin, scales, qh, qs) = split_q5k_to_soa(&host);
            let (dv_d, dv_dmin, dv_scales, dv_qh, dv_qs, arena) = upload_soa_pent(&d, &dmin, &scales, &qh, &qs, gpu)?;
            Ok((KQuantSoa::Q5K { d: dv_d, dmin: dv_dmin, scales: dv_scales, qh: dv_qh, qs: dv_qs }, arena))
        }
        14 => {
            let (ql, qh, scales, d) = split_q6k_to_soa(&host);
            let (dv_ql, dv_qh, dv_scales, dv_d, arena) = upload_soa_quad(&ql, &qh, &scales, &d, gpu)?;
            Ok((KQuantSoa::Q6K { ql: dv_ql, qh: dv_qh, scales: dv_scales, d: dv_d }, arena))
        }
        other => Err(anyhow::anyhow!("soa_convert_kquant: unsupported dtype {other}")),
    }
}

/// Decode expert-offload policy (#528). DEFAULT-ON; opt out with
/// `LAIATH_DECODE_EXPERT_OFFLOAD=0`. This is the path that delivers <1 s/token
/// decode (offloaded layers run the resident expert-skipped layer + per-token
/// ExpertCache instead of a full per-step reload).
///
/// History: after the rebase onto current main (post Flat-removal / decode +
/// cache rewrite) this path produced garbage "!!!!" tokens and was briefly
/// gated default-OFF. Root cause was NOT a compute bug — it was device-USM
/// over-commit: `cache_all_layers` cached too many base layers, so the
/// expert-offload path's resident-layer builds + ExpertCache pushed peak device
/// USM past the B390's ~14.7 GB corruption threshold (the OpenCL/UMA backend
/// corrupts adjacent allocations via bad page migration instead of failing).
/// Fixed by the expert-offload-aware budget in `cache_all_layers` (caps the
/// modeled peak at a conservative 13.0 GB → ~15 cached layers), verified clean
/// + 0.28 s/token decode with OSCAR INT2 on B390/35B-A3B (2026-06-02).
#[cfg(feature = "sycl")]
pub(crate) fn expert_offload_default_on() -> bool {
    std::env::var("LAIATH_DECODE_EXPERT_OFFLOAD").as_deref() != Ok("0")
}

/// Drop one SOA-converted layer's raw source arenas and clear the AOS views whose SOA / KQuantSoa copy exists.
/// Shared by `convert_layers_q8_to_soa` (trunk, per layer) and the MTP head layer (`Qwen4MoeMtpHead::load`).
/// Returns the freed arena bytes.
#[cfg(feature = "sycl")]
pub(crate) fn drop_layer_source_arenas(layer: &mut LayerWeights) -> usize {
    let mut freed = 0usize;
    let shexp_needs_aos = false;

    if !shexp_needs_aos {
        if let Some(ref soa_source) = layer._soa_source_arena {
            freed += soa_source.capacity();
            memtrace_free!(scope = "weights.layer_arena", bytes = soa_source.capacity(), device = "gpu");
        }
        layer._soa_source_arena = None;
    }
    // Drop the MoE routed-expert K-quant AOS arena. Routed MoE
    // experts AND the dense-FFN AOS trio (`dense_mlp.gate/up/down`,
    // see `load_layer_body`'s dense arm) both go into
    // `_kq_source_arena` (see `split_arena_sizes`); their AOS
    // views (`moe.gate_exps` / `up_exps` / `down_exps`)
    // are read only by the default-path streaming MoE fallback,
    // which is gated out on the int4-pure bf16 fused path. The
    // fused C kernel consumes `Q{4,5,6}kSoaExperts` SOA views
    // — never the AOS pointer. Non-MoE K-quants (attn, shexp,
    // LM head, ssm_out) stay in `_arena` and are NOT dropped,
    // because `gdn_forward`/`attention` prefill reads their AOS
    // via `quant_matvec` → K-quant matvec-wrap.
    if let Some(ref kq_source) = layer._kq_source_arena {
        freed += kq_source.capacity();
        memtrace_free!(scope = "weights.layer_arena", bytes = kq_source.capacity(), device = "gpu");
    }
    layer._kq_source_arena = None;

    // Helper: all K-quant dtypes (Q4_K=12, Q5_K=13, Q6_K=14)
    // now have bit-identical SOA aosparity kernels, so the AOS
    // pointer can be cleared safely. Matches `split_arena_sizes`.
    let kq_droppable_non_moe = |dtype: u32| matches!(dtype, 12 | 13 | 14);
    if let Some(ref mut gdn) = layer.gdn {
        if gdn.attn_qkv_soa.is_some() { gdn.attn_qkv = DeviceView::empty(); }
        else if kq_droppable_non_moe(gdn.attn_qkv_dtype) {
            gdn.attn_qkv = DeviceView::empty();
        }
        if gdn.attn_gate_soa.is_some() { gdn.attn_gate = DeviceView::empty(); }
        else if kq_droppable_non_moe(gdn.attn_gate_dtype) {
            gdn.attn_gate = DeviceView::empty();
        }
        if gdn.ssm_alpha_soa.is_some() { gdn.ssm_alpha = DeviceView::empty(); }
        if gdn.ssm_beta_soa.is_some() { gdn.ssm_beta = DeviceView::empty(); }
        if gdn.ssm_out_soa.is_some() { gdn.ssm_out = DeviceView::empty(); }
        else if kq_droppable_non_moe(gdn.ssm_out_dtype) {
            gdn.ssm_out = DeviceView::empty();
        }
    }
    if let Some(ref mut fa) = layer.fa {
        if fa.attn_q_soa.is_some() { fa.attn_q = DeviceView::empty(); }
        else if kq_droppable_non_moe(fa.attn_q_dtype) {
            fa.attn_q = DeviceView::empty();
        }
        if fa.attn_gate.is_some() {
            if fa.attn_gate_soa.is_some() { fa.attn_gate = Some(DeviceView::empty()); }
            else if kq_droppable_non_moe(fa.attn_gate_dtype) {
                fa.attn_gate = Some(DeviceView::empty());
            }
        }
        if fa.attn_k_soa.is_some() { fa.attn_k = DeviceView::empty(); }
        else if kq_droppable_non_moe(fa.attn_k_dtype) {
            fa.attn_k = DeviceView::empty();
        }
        if fa.attn_v_soa.is_some() { fa.attn_v = DeviceView::empty(); }
        else if kq_droppable_non_moe(fa.attn_v_dtype) {
            fa.attn_v = DeviceView::empty();
        }
        if fa.attn_output_soa.is_some() { fa.attn_output = DeviceView::empty(); }
        else if kq_droppable_non_moe(fa.attn_output_dtype) {
            fa.attn_output = DeviceView::empty();
        }
    }
    if let Some(ref mut dense_mlp) = layer.dense_mlp {
        if dense_mlp.gate_soa.is_some() || dense_mlp.gate_kq_soa.is_some() { dense_mlp.gate = DeviceView::empty(); }
        else if kq_droppable_non_moe(dense_mlp.gate_dtype) {
            dense_mlp.gate = DeviceView::empty();
        }
        if dense_mlp.up_soa.is_some() || dense_mlp.up_kq_soa.is_some() { dense_mlp.up = DeviceView::empty(); }
        else if kq_droppable_non_moe(dense_mlp.up_dtype) {
            dense_mlp.up = DeviceView::empty();
        }
        if dense_mlp.down_soa.is_some() || dense_mlp.down_kq_soa.is_some() { dense_mlp.down = DeviceView::empty(); }
        else if kq_droppable_non_moe(dense_mlp.down_dtype) {
            dense_mlp.down = DeviceView::empty();
        }
    }
    {
        let moe = &mut layer.moe;
        // Q4_0 SOA:     gate_exps_soa / up_exps_soa / down_exps_soa
        // Q4_K SOA:     gate_exps_q4k_soa / up_exps_q4k_soa / down_exps_q4k_soa
        // Q5_K SOA:     gate_exps_q5k_soa / up_exps_q5k_soa / down_exps_q5k_soa
        // Q6_K SOA:     down_exps_q6k_soa (down only)
        // Q8_0 SOA:     down_exps_q8_0_soa (down only, Q5_K_M 3/40 layers)
        // Clear the AOS handle to `empty()` for every covered
        // dtype — both matches the just-freed `_kq_source_arena`
        // (MoE K-quants) and the existing `_soa_source_arena`
        // (Q4_0/Q8_0) which is dropped above.
        let gate_covered = moe.gate_exps_soa.is_some()
            || moe.gate_exps_q4k_soa.is_some()
            || moe.gate_exps_q5k_soa.is_some()
            // Gemma 4 fused gate+up Q4_K SOA covers `gate_exps`.
            || moe.gate_up_exps_q4k_soa.is_some();
        // Gemma 4: `up_exps` was loaded as `DeviceView::empty()`
        // (the fused tensor lives in `gate_exps`); treat it as
        // covered so the dedup path doesn't try to clear it.
        let up_covered = moe.up_exps_soa.is_some()
            || moe.up_exps_q4k_soa.is_some()
            || moe.up_exps_q5k_soa.is_some()
            || moe.gate_up_exps_q4k_soa.is_some();
        let down_covered = moe.down_exps_soa.is_some()
            || moe.down_exps_q4k_soa.is_some()
            || moe.down_exps_q5k_soa.is_some()
            || moe.down_exps_q6k_soa.is_some()
            || moe.down_exps_q8_0_soa.is_some()
            // Gemma 4 Q5_1 down SOA.
            || moe.down_exps_q5_1_soa.is_some();
        if gate_covered { moe.gate_exps = DeviceView::empty(); }
        if up_covered { moe.up_exps = DeviceView::empty(); }
        if down_covered { moe.down_exps = DeviceView::empty(); }
        if !shexp_needs_aos {
            if moe.gate_shexp_soa.is_some() { moe.gate_shexp = DeviceView::empty(); }
            if moe.up_shexp_soa.is_some() { moe.up_shexp = DeviceView::empty(); }
            if moe.down_shexp_soa.is_some() || moe.down_shexp_kq_soa.is_some() { moe.down_shexp = DeviceView::empty(); }
        }
    }
    freed
}

/// SOA-convert ONE layer's GDN + FA **attention** tensors in place (the same
/// transform `convert_layers_q8_to_soa` applies to cached layers, restricted to
/// the attention/GDN-projection weights). Offloaded layers loaded on-demand by
/// `load_layer` lack these SOA shadows, which forced decode down the generic
/// `gdn_forward` fallback instead of the validated `gdn_forward_batched_decode`
/// — producing coherent prefill but degraded decode (#528 chassis finding). The
/// MoE expert tensors are intentionally NOT converted here (decode's MoE path
/// consumes AOS directly); only the GDN/FA projections that gate the decode
/// kernel selection need the shadow.
#[cfg(feature = "sycl")]
pub(crate) fn convert_layer_soa(
    layer: &mut LayerWeights,
    gpu: &GpuDevice,
    n_experts: usize,
    intermediate: usize,
    hidden: usize,
    prefetched: Option<&super::expert_prefill_pool::PrefillLayerSoa>,
) -> Result<(), anyhow::Error>
{
    const Q8_0: u32 = 8;
    const Q4_0: u32 = 2;
    const Q4_K: u32 = 12;
    const Q5_K: u32 = 13;
    const Q6_K: u32 = 14;
    const Q5_1: u32 = 7;
    let soa_ok = |d: u32| d == Q4_0 || d == Q8_0;
    let is_kquant = |d: u32| matches!(d, 12 | 13 | 14);
    let q8_0_kq_view = |pair: &(DeviceView<u8>, DeviceView<u8>)| -> KQuantSoa {
        KQuantSoa::Q8_0 { scales: pair.0.borrow_raw(), values: pair.1.borrow_raw() }
    };

    if let Some(ref mut gdn) = layer.gdn {
        let mut arenas = Vec::new();
        let mut kq_arenas: Vec<DeviceArena> = Vec::new();
        // QKV + gate projections gate the decode kernel selection
        // (`has_bf16_matvec_input` on attn_qkv / attn_gate). Convert all four
        // GDN projections for completeness/parity with the cached path.
        // Fields with both a 2-view `_soa` and a `_kq_soa` sibling.
        macro_rules! conv_field {
            ($w:expr, $dt:expr, $soa:expr, $kq:expr) => {
                if soa_ok($dt) {
                    let (pair, a) = soa_convert_one(&$w, $dt, gpu)?;
                    if $dt == Q8_0 { $kq = Some(q8_0_kq_view(&pair)); }
                    $soa = Some(pair);
                    arenas.push(a);
                } else if is_kquant($dt) {
                    let (kq, a) = soa_convert_kquant(&$w, $dt, gpu)?;
                    $kq = Some(kq);
                    kq_arenas.push(a);
                }
            };
        }
        // Fields with only a 2-view `_soa` (ssm_alpha/beta — f32 on Qwen3.6, so
        // this is a no-op there; Q4_0/Q8_0 on other models).
        macro_rules! conv_soa_only {
            ($w:expr, $dt:expr, $soa:expr) => {
                if soa_ok($dt) {
                    let (pair, a) = soa_convert_one(&$w, $dt, gpu)?;
                    $soa = Some(pair);
                    arenas.push(a);
                }
            };
        }
        conv_field!(gdn.attn_qkv, gdn.attn_qkv_dtype, gdn.attn_qkv_soa, gdn.attn_qkv_kq_soa);
        conv_field!(gdn.attn_gate, gdn.attn_gate_dtype, gdn.attn_gate_soa, gdn.attn_gate_kq_soa);
        conv_soa_only!(gdn.ssm_alpha, gdn.ssm_alpha_dtype, gdn.ssm_alpha_soa);
        conv_soa_only!(gdn.ssm_beta, gdn.ssm_beta_dtype, gdn.ssm_beta_soa);
        conv_field!(gdn.ssm_out, gdn.ssm_out_dtype, gdn.ssm_out_soa, gdn.ssm_out_kq_soa);
        gdn._soa_arenas.extend(arenas);
        gdn._kq_soa_arenas.extend(kq_arenas);
    }
    if let Some(ref mut fa) = layer.fa {
        let mut arenas = Vec::new();
        let mut kq_arenas: Vec<DeviceArena> = Vec::new();
        macro_rules! conv_field {
            ($w:expr, $dt:expr, $soa:expr, $kq:expr) => {
                if soa_ok($dt) {
                    let (pair, a) = soa_convert_one(&$w, $dt, gpu)?;
                    if $dt == Q8_0 { $kq = Some(q8_0_kq_view(&pair)); }
                    $soa = Some(pair);
                    arenas.push(a);
                } else if is_kquant($dt) {
                    let (kq, a) = soa_convert_kquant(&$w, $dt, gpu)?;
                    $kq = Some(kq);
                    kq_arenas.push(a);
                }
            };
        }
        conv_field!(fa.attn_q, fa.attn_q_dtype, fa.attn_q_soa, fa.attn_q_kq_soa);
        conv_field!(fa.attn_k, fa.attn_k_dtype, fa.attn_k_soa, fa.attn_k_kq_soa);
        conv_field!(fa.attn_v, fa.attn_v_dtype, fa.attn_v_soa, fa.attn_v_kq_soa);
        conv_field!(fa.attn_output, fa.attn_output_dtype, fa.attn_output_soa, fa.attn_output_kq_soa);
        if let Some(g) = fa.attn_gate.as_ref().map(DeviceView::borrow_raw) {
            conv_field!(g, fa.attn_gate_dtype, fa.attn_gate_soa, fa.attn_gate_kq_soa);
        }
        fa._soa_arenas.extend(arenas);
        fa._kq_soa_arenas.extend(kq_arenas);
    }

    // Gemma 4 always-on dense MLP SOA (Q8_0). Mirrors
    // `convert_layers_q8_to_soa`'s "Gemma 4 dense MLP SOA" arm exactly —
    // without this, `load_layer`-produced Gemma4 layers keep `gate_soa`/
    // `up_soa`/`down_soa` as `None`, forcing `dense_mlp_forward` onto the
    // AOS scalar kernel instead of the SOA kernel (drift not bit-identical
    // to the cached/resident path).
    if let Some(ref mut mlp) = layer.dense_mlp {
        let mut arenas = Vec::new();
        let mut kq_arenas: Vec<DeviceArena> = Vec::new();
        if soa_ok(mlp.gate_dtype) && mlp.gate.len() > 0 {
            let (pair, a) = soa_convert_one(&mlp.gate, mlp.gate_dtype, gpu)?;
            mlp.gate_soa = Some(pair);
            arenas.push(a);
        } else if is_kquant(mlp.gate_dtype) && mlp.gate.len() > 0 {
            let (kq, a) = soa_convert_kquant(&mlp.gate, mlp.gate_dtype, gpu)?;
            mlp.gate_kq_soa = Some(kq);
            kq_arenas.push(a);
        }
        if soa_ok(mlp.up_dtype) && mlp.up.len() > 0 {
            let (pair, a) = soa_convert_one(&mlp.up, mlp.up_dtype, gpu)?;
            mlp.up_soa = Some(pair);
            arenas.push(a);
        } else if is_kquant(mlp.up_dtype) && mlp.up.len() > 0 {
            let (kq, a) = soa_convert_kquant(&mlp.up, mlp.up_dtype, gpu)?;
            mlp.up_kq_soa = Some(kq);
            kq_arenas.push(a);
        }
        if soa_ok(mlp.down_dtype) && mlp.down.len() > 0 {
            let (pair, a) = soa_convert_one(&mlp.down, mlp.down_dtype, gpu)?;
            mlp.down_soa = Some(pair);
            arenas.push(a);
        } else if is_kquant(mlp.down_dtype) && mlp.down.len() > 0 {
            let (kq, a) = soa_convert_kquant(&mlp.down, mlp.down_dtype, gpu)?;
            mlp.down_kq_soa = Some(kq);
            kq_arenas.push(a);
        }
        mlp._soa_arenas = arenas;
        mlp._kq_soa_arenas = kq_arenas;
    }

    // MoE routed experts + shared experts. The decode MoE kernels select on
    // the presence of these SOA shadows, so an offloaded layer that lacks them
    // runs a DIFFERENT (AOS) MoE kernel than the cached layer — producing a
    // divergent layer output (the #528 offload-decode root cause, isolated to
    // the first offloaded GDN layer's MoE). Mirror `convert_layers_q8_to_soa`'s
    // expert conversion exactly so offloaded == cached.
    {
        let moe = &mut layer.moe;
        let mut arenas = Vec::new();
        // Routed gate/up experts: [n_experts, intermediate, hidden].
        if moe.gate_exp_dtype == Q4_0 {
            let (pair, a) = soa_convert_one(&moe.gate_exps, Q4_0, gpu)?;
            moe.gate_exps_soa = Some(pair); arenas.push(a);
        }
        if moe.up_exp_dtype == Q4_0 {
            let (pair, a) = soa_convert_one(&moe.up_exps, Q4_0, gpu)?;
            moe.up_exps_soa = Some(pair); arenas.push(a);
        }
        if moe.down_exp_dtype == Q4_0 {
            let (pair, a) = soa_convert_one(&moe.down_exps, Q4_0, gpu)?;
            moe.down_exps_soa = Some(pair); arenas.push(a);
        }
        moe._exps_soa_arenas.extend(arenas);
        // K-quant routed experts (host download → SOA split → re-upload).
        let to_host = |dv: &DeviceView<u8>| -> Result<Vec<u8>, anyhow::Error> {
            let mut h = try_host_zeroed(dv.len(), "MoE warm-start SOA staging")?; dv.copy_to_host(&mut h)?; Ok(h)
        };
        // Detect Gemma 4's fused gate+up Q4_K tensor (stashed in `gate_exps`
        // with `up_exps` empty — see `load_layer_body_gemma4`) so the generic
        // Q4_K gate arm below doesn't convert it with the wrong (halved)
        // nrows. Mirrors the cold-load path's `is_gemma_fused_q4k` detection
        // exactly (weights.rs ~3712-3715).
        let is_gemma_fused_q4k =
            moe.gate_exp_dtype == Q4_K
            && moe.gate_exps.len() > 0
            && moe.up_exps.len() == 0;
        if !is_gemma_fused_q4k && moe.gate_exp_dtype == Q4_K && moe.gate_exps.len() > 0 {
            moe.gate_exps_q4k_soa = Some(Q4kSoaExperts::convert_moe_q4k_to_soa(
                &to_host(&moe.gate_exps)?, n_experts, intermediate, hidden, gpu)?);
        }
        if moe.up_exp_dtype == Q4_K && moe.up_exps.len() > 0 {
            moe.up_exps_q4k_soa = Some(Q4kSoaExperts::convert_moe_q4k_to_soa(
                &to_host(&moe.up_exps)?, n_experts, intermediate, hidden, gpu)?);
        }
        if moe.gate_exp_dtype == Q5_K && moe.gate_exps.len() > 0 {
            moe.gate_exps_q5k_soa = Some(Q5kSoaExperts::convert_moe_q5k_to_soa(
                &to_host(&moe.gate_exps)?, n_experts, intermediate, hidden, gpu)?);
        }
        if moe.up_exp_dtype == Q5_K && moe.up_exps.len() > 0 {
            moe.up_exps_q5k_soa = Some(Q5kSoaExperts::convert_moe_q5k_to_soa(
                &to_host(&moe.up_exps)?, n_experts, intermediate, hidden, gpu)?);
        }
        // Down experts: shape is [n_experts, hidden, intermediate] (reversed).
        if moe.down_exp_dtype == Q4_K && moe.down_exps.len() > 0 {
            moe.down_exps_q4k_soa = Some(Q4kSoaExperts::convert_moe_q4k_to_soa(
                &to_host(&moe.down_exps)?, n_experts, hidden, intermediate, gpu)?);
        }
        if moe.down_exp_dtype == Q6_K && moe.down_exps.len() > 0 {
            moe.down_exps_q6k_soa = Some(Q6kSoaExperts::convert_moe_q6k_to_soa(
                &to_host(&moe.down_exps)?, n_experts, hidden, intermediate, gpu)?);
        }
        if moe.down_exp_dtype == Q5_K && moe.down_exps.len() > 0 {
            moe.down_exps_q5k_soa = Some(Q5kSoaExperts::convert_moe_q5k_to_soa(
                &to_host(&moe.down_exps)?, n_experts, hidden, intermediate, gpu)?);
        }
        if moe.down_exp_dtype == Q8_0 && moe.down_exps.len() > 0 {
            moe.down_exps_q8_0_soa = Some(Q8SoaExperts::convert_moe_q8_0_to_soa(
                &to_host(&moe.down_exps)?, n_experts, hidden, intermediate, gpu)?);
        }

        // Gemma 4 fused gate+up Q4_K conversion (mirrors the cold-load path's
        // dedicated arm at weights.rs ~3812-3823 exactly: same target field,
        // same `2 * intermediate` row-count formula). The fused tensor's
        // real nrows is 2*intermediate (gate half + up half stacked).
        if is_gemma_fused_q4k {
            let fused_nrows = 2 * intermediate;
            moe.gate_up_exps_q4k_soa = Some(Q4kSoaExperts::convert_moe_q4k_to_soa(
                &to_host(&moe.gate_exps)?, n_experts, fused_nrows, hidden, gpu)?);
        }
        // Gemma 4 Q5_1 routed down-expert conversion (dtype 7). Down shape is
        // [n_experts, hidden, intermediate] — same orientation as the
        // Q4_K/Q5_K/Q6_K/Q8_0 down arms above. Mirrors the cold-load path's
        // Q5_1 down arm exactly (weights.rs ~3835-3841).
        if moe.down_exp_dtype == Q5_1 && moe.down_exps.len() > 0 {
            moe.down_exps_q5_1_soa = Some(Q5_1SoaExperts::convert_moe_q5_1_to_soa(
                &to_host(&moe.down_exps)?, n_experts, hidden, intermediate, gpu)?);
        }

        // SOA-only correction (MoE SSD-offload Task #6): when `prefetched` is
        // present (i.e. `moe_ssd_enabled()`), `gate_exps`/`up_exps`/`down_exps`
        // above are ALWAYS empty (`load_layer_body` skipped their AOS upload
        // entirely — see `load_layer_impl_qwen`), so every branch above was a
        // guaranteed no-op. Build the SOA views directly from the on-disk
        // SOA-only store's bytes instead — no AOS anywhere, no GPU round-trip.
        if let Some(pf) = prefetched {
            convert_routed_soa_from_prefetched(
                moe, gpu, n_experts, intermediate, hidden, is_gemma_fused_q4k, pf,
            )?;
        }
        // Shared-expert trio. gate/up share `shexp_dtype`; down_shexp has its
        // OWN dtype (`down_shexp_dtype`) — pruned-v2 requantizes it to a
        // different K-quant than gate/up_shexp, so the two must never be
        // converted using the same dtype value.
        // gate and up are converted with their own dtypes (`shexp_dtype` /
        // `up_shexp_dtype`): qwen4exp mixes them per layer.
        let mut shexp_pair_done = false;
        if soa_ok(moe.shexp_dtype) {
            let (pg, a1) = soa_convert_one(&moe.gate_shexp, moe.shexp_dtype, gpu)?;
            if moe.shexp_dtype == Q8_0 {
                moe.gate_shexp_kq_soa = Some(q8_0_kq_view(&pg));
            }
            moe.gate_shexp_soa = Some(pg);
            moe._shexp_soa_arenas.push(a1);
        } else if moe.shexp_dtype == 12 && moe.up_shexp_dtype == 12 {
            // Q4_K: plane-adjacent gate+up in one arena (WP-DK1 merged m=1 launch).
            let (kg, ku, a) = soa_convert_q4k_pair(&moe.gate_shexp, &moe.up_shexp, gpu)?;
            moe.gate_shexp_kq_soa = Some(kg);
            moe.up_shexp_kq_soa = Some(ku);
            moe._shexp_kq_soa_arenas.push(a);
            shexp_pair_done = true;
        } else if is_kquant(moe.shexp_dtype) {
            let (kg, a1) = soa_convert_kquant(&moe.gate_shexp, moe.shexp_dtype, gpu)?;
            moe.gate_shexp_kq_soa = Some(kg);
            moe._shexp_kq_soa_arenas.push(a1);
        }
        if shexp_pair_done {
        } else if soa_ok(moe.up_shexp_dtype) {
            let (pu, a2) = soa_convert_one(&moe.up_shexp, moe.up_shexp_dtype, gpu)?;
            if moe.up_shexp_dtype == Q8_0 {
                moe.up_shexp_kq_soa = Some(q8_0_kq_view(&pu));
            }
            moe.up_shexp_soa = Some(pu);
            moe._shexp_soa_arenas.push(a2);
        } else if is_kquant(moe.up_shexp_dtype) {
            let (ku, a2) = soa_convert_kquant(&moe.up_shexp, moe.up_shexp_dtype, gpu)?;
            moe.up_shexp_kq_soa = Some(ku);
            moe._shexp_kq_soa_arenas.push(a2);
        }
        if soa_ok(moe.down_shexp_dtype) {
            let (pd, a3) = soa_convert_one(&moe.down_shexp, moe.down_shexp_dtype, gpu)?;
            if moe.down_shexp_dtype == Q8_0 {
                moe.down_shexp_kq_soa = Some(q8_0_kq_view(&pd));
            }
            moe.down_shexp_soa = Some(pd);
            moe._shexp_soa_arenas.push(a3);
        } else if is_kquant(moe.down_shexp_dtype) {
            let (kd, a3) = soa_convert_kquant(&moe.down_shexp, moe.down_shexp_dtype, gpu)?;
            moe.down_shexp_kq_soa = Some(kd);
            moe._shexp_kq_soa_arenas.push(a3);
        }
    }
    Ok(())
}

/// Build routed-expert SOA views directly from the on-disk SOA-only store's
/// pre-fetched bytes (`PrefillPrefetchPool`) — no AOS anywhere, no GPU
/// round-trip. Extracted from `convert_layer_soa`'s `prefetched` arm so the
/// resident-layer alias fast path (`ModelWeights::load_layer_prefill`) can
/// call it directly on an aliased `MoeWeights` whose AOS `gate_exps`/
/// `up_exps` fields are `empty()` (so `is_gemma_fused_q4k` cannot be
/// re-derived in-place — the caller must supply it).
///
/// Any dtype without a SOA-only kernel path returns an explicit "unsupported"
/// error rather than silently falling back to AOS, mirroring
/// `expert_ssd_store::append_soa_only`'s `other` arm.
#[cfg(feature = "sycl")]
pub(crate) fn convert_routed_soa_from_prefetched(
    moe: &mut MoeWeights,
    gpu: &GpuDevice,
    n_experts: usize,
    intermediate: usize,
    hidden: usize,
    is_gemma_fused_q4k: bool,
    pf: &super::expert_prefill_pool::PrefillLayerSoa,
) -> Result<(), anyhow::Error> {
    const Q4_K: u32 = 12;
    const Q5_K: u32 = 13;
    const Q6_K: u32 = 14;
    const Q8_0: u32 = 8;

    // Gemma 4's fused gate+up Q4_K tensor is stored under the `Gate`
    // SOA-only record (`expert_ssd_store::kind_tensor_name` maps
    // `ExpertKind::Gate` to `ffn_gate_up_exps.weight` for arch
    // "gemma4"); `Up` is a by-design zero-length record (`pf.up` is
    // empty) — see `convert_layer_direct_to_combined`. `is_gemma_fused_q4k`
    // (caller-supplied — same in-memory invariant: `up_exps` empty, fused
    // tensor in `gate_exps`) routes into `gate_up_exps_q4k_soa` with
    // `2 * intermediate` rows instead of matching the generic Q4_K
    // gate/up arms, which would either use the wrong (halved) row
    // count (gate) or panic on the empty `pf.up` buffer (up).
    if is_gemma_fused_q4k {
        let fused_nrows = 2 * intermediate;
        moe.gate_up_exps_q4k_soa = Some(Q4kSoaExperts::from_prefetched_soa(
            &pf.gate, n_experts, fused_nrows, hidden, gpu)?);
    } else {
        match moe.gate_exp_dtype {
            Q4_K => moe.gate_exps_q4k_soa = Some(Q4kSoaExperts::from_prefetched_soa(
                &pf.gate, n_experts, intermediate, hidden, gpu)?),
            Q5_K => moe.gate_exps_q5k_soa = Some(Q5kSoaExperts::from_prefetched_soa(
                &pf.gate, n_experts, intermediate, hidden, gpu)?),
            other => return Err(anyhow::anyhow!(
                "moe-ssd-offload: unsupported gate_exps dtype {other} (no SOA-only kernel path)")),
        }
        match moe.up_exp_dtype {
            Q4_K => moe.up_exps_q4k_soa = Some(Q4kSoaExperts::from_prefetched_soa(
                &pf.up, n_experts, intermediate, hidden, gpu)?),
            Q5_K => moe.up_exps_q5k_soa = Some(Q5kSoaExperts::from_prefetched_soa(
                &pf.up, n_experts, intermediate, hidden, gpu)?),
            other => return Err(anyhow::anyhow!(
                "moe-ssd-offload: unsupported up_exps dtype {other} (no SOA-only kernel path)")),
        }
    }
    // Q5_1 (Gemma 4 down experts, dtype 7) has no SOA-only reader-side
    // constructor (`Q5_1SoaExperts` lacks a `from_prefetched_soa`
    // equivalent, unlike Q4kSoaExperts/Q5kSoaExperts/Q6kSoaExperts/
    // Q8SoaExperts) even though the writer side
    // (`expert_ssd_store::append_soa_only`, dtype arm `7`) already
    // supports it — falls through to the `other` arm below and
    // errors loudly rather than silently mis-converting. Out of
    // scope for this fix; flagged in the task report.
    match moe.down_exp_dtype {
        Q4_K => moe.down_exps_q4k_soa = Some(Q4kSoaExperts::from_prefetched_soa(
            &pf.down, n_experts, hidden, intermediate, gpu)?),
        Q5_K => moe.down_exps_q5k_soa = Some(Q5kSoaExperts::from_prefetched_soa(
            &pf.down, n_experts, hidden, intermediate, gpu)?),
        Q6_K => moe.down_exps_q6k_soa = Some(Q6kSoaExperts::from_prefetched_soa(
            &pf.down, n_experts, hidden, intermediate, gpu)?),
        Q8_0 => moe.down_exps_q8_0_soa = Some(Q8SoaExperts::from_prefetched_soa(
            &pf.down, n_experts, hidden, intermediate, gpu)?),
        other => return Err(anyhow::anyhow!(
            "moe-ssd-offload: unsupported down_exps dtype {other} (no SOA-only kernel path)")),
    }
    Ok(())
}

/// Per-layer MoE weights (shared between GDN and FA layers).
#[cfg(feature = "sycl")]
pub struct MoeWeights {
    pub gate_inp: DeviceView<f32>,         // [n_experts, hidden] F32 router
    /// bf16 copy of gate_inp for bf16 decode path. Populated at weight load
    /// time when LAIATH_BF16_ACT is set. Halves router bandwidth. (int4 only)
    pub gate_inp_bf16: Option<laiath_kernels::gpu::DeviceBuffer<u16>>,
    pub gate_exps: DeviceView<u8>,         // [n_experts, intermediate, hidden] Q4_K or Q8_0
    pub up_exps: DeviceView<u8>,           // [n_experts, intermediate, hidden] Q4_K or Q8_0
    pub down_exps: DeviceView<u8>,         // [n_experts, hidden, intermediate] Q5_K (3.5) / Q6_K (3.6) / Q8_0
    /// GGML dtype for routed expert tensors (Q4_K=12, Q5_K=13, Q6_K=14, Q8_0=8).
    /// Per-tensor because Qwen3.6 Q4_K_M mixes dtypes across gate/up/down.
    pub gate_exp_dtype: u32,
    pub up_exp_dtype: u32,
    pub down_exp_dtype: u32,
    pub gate_shexp: DeviceView<u8>,        // [intermediate, hidden] — Q8_0 or Q6_K
    pub up_shexp: DeviceView<u8>,          // [intermediate, hidden] — Q8_0 or Q6_K
    pub down_shexp: DeviceView<u8>,        // [hidden, intermediate] — Q8_0 or Q6_K
    /// GGML dtype for gate_shexp/up_shexp (and down_shexp too, on models where
    /// all three switch together — Qwen3.6 Q4_K_M: Q8_0 in blk.0, Q6_K from
    /// blk.5+). Qwen3.6-pruned-v2 breaks that assumption: gate/up_shexp are
    /// uniformly Q4_K while down_shexp is a per-layer Q6_K/Q4_K mix — use
    /// `down_shexp_dtype` for down_shexp, never this field.
    pub shexp_dtype: u32,
    /// GGML dtype for up_shexp. Equal to `shexp_dtype` on most models; qwen4exp
    /// (Qwen3.8 Flash Next IQ2_XS) mixes them per layer (e.g. blk.15 gate IQ3_S,
    /// up Q6_K), so convert and decode up_shexp with this field.
    pub up_shexp_dtype: u32,
    /// GGML dtype for down_shexp specifically. Independent of `shexp_dtype`
    /// because pruned-v2 requantizes down_shexp to a different K-quant than
    /// gate/up_shexp (mirrors `down_exp_dtype` vs `gate_exp_dtype`/`up_exp_dtype`
    /// for the routed experts, which already handle this asymmetry).
    pub down_shexp_dtype: u32,
    pub gate_inp_shexp: DeviceView<f32>,   // [hidden] F32
    // SOA versions of shared expert Q8_0 tensors (None when shexp_dtype != Q8_0).
    pub gate_shexp_soa: Option<(DeviceView<u8>, DeviceView<u8>)>,
    pub up_shexp_soa: Option<(DeviceView<u8>, DeviceView<u8>)>,
    pub down_shexp_soa: Option<(DeviceView<u8>, DeviceView<u8>)>,
    pub _shexp_soa_arenas: Vec<DeviceArena>,
    // K-quant SOA (Q4_K / Q5_K / Q6_K) shadows for shexp trio, per research.md
    // §2.5. Populated by `convert_layers_to_soa` when `shexp_dtype` is Q6_K
    // (Qwen3.6 Q4_K_M has 20 Q8_0 + 20 Q6_K shexp layers per GGUF facts).
    // Parallel to `*_shexp_soa` — only ONE of the two is `Some` for any
    // given layer. Phase 1b plumbing only — no forward-pass consumer yet.
    pub gate_shexp_kq_soa: Option<KQuantSoa>,
    pub up_shexp_kq_soa: Option<KQuantSoa>,
    pub down_shexp_kq_soa: Option<KQuantSoa>,
    pub _shexp_kq_soa_arenas: Vec<DeviceArena>,
    // SOA versions of routed expert tensors (populated for Q4_0-pure models).
    pub gate_exps_soa: Option<(DeviceView<u8>, DeviceView<u8>)>,
    pub up_exps_soa: Option<(DeviceView<u8>, DeviceView<u8>)>,
    pub down_exps_soa: Option<(DeviceView<u8>, DeviceView<u8>)>,
    pub _exps_soa_arenas: Vec<DeviceArena>,
    // Q4_K SOA for routed gate/up experts (4-view: d, dmin, scales, qs).
    // Populated by `convert_layers_to_soa` when `gate_exp_dtype == Q4_K`.
    // Consumed by the fused MoE kernel's Q4_K SOA bf16in path
    // (`laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_bf16in`).
    // Parallel to `gate_exps_soa` (Q4_0 2-view) — only ONE is `Some`.
    pub gate_exps_q4k_soa: Option<Q4kSoaExperts>,
    pub up_exps_q4k_soa: Option<Q4kSoaExperts>,
    // Q4_K / Q6_K SOA for routed down experts. Populated by
    // `convert_layers_to_soa` when `down_exp_dtype` is Q4_K or Q6_K.
    // Consumed by the fused MoE kernel's SOA per-batch down path
    // (`laiath_esimd_dequant_matvec_q{4,6}_k_soa_batched_perbatch`).
    // GGUF facts: ffn_down_exps is Q4_K x 20 + Q6_K x 20 layers.
    pub down_exps_q4k_soa: Option<Q4kSoaExperts>,
    pub down_exps_q6k_soa: Option<Q6kSoaExperts>,
    // Q5_K SOA for routed gate/up experts (5-view: d, dmin, scales, qh, qs).
    // Populated by `convert_layers_to_soa` when `gate_exp_dtype == Q5_K` (Q5_K_M).
    // Consumed by the fused MoE kernel's Q5_K SOA bf16in path
    // (`laiath_esimd_moe_gate_up_swiglu_q5_k_soa_fused_bf16in`).
    // Parallel to `gate_exps_q4k_soa` — only ONE is `Some`.
    pub gate_exps_q5k_soa: Option<Q5kSoaExperts>,
    pub up_exps_q5k_soa: Option<Q5kSoaExperts>,
    // Q5_K SOA for routed down experts (forward compat — Q5_K_M uses Q6_K down,
    // but included for future Q5_K-only model variants).
    pub down_exps_q5k_soa: Option<Q5kSoaExperts>,
    // Q8_0 SOA for routed down experts. Populated when `down_exp_dtype == Q8_0`
    // (3/40 Q5_K_M layers). Consumed by `laiath_esimd_dequant_matvec_q8_0_soa_batched_perbatch{,_m}`
    // via `laiath_moe_fused_int4` / `laiath_moe_fused_q4km_m` — replaces the
    // per-expert AOS `laiath_esimd_dequant_matvec_q8_0` loop that previously
    // required a host-side `q.wait()` before each Q8_0-down MoE call.
    pub down_exps_q8_0_soa: Option<Q8SoaExperts>,

    // ----- Gemma 4 additions -----
    /// Gemma 4 ships routed gate+up as a single fused tensor
    /// `ffn_gate_up_exps.weight` (Q4_K, shape [hidden, 2*moe_intermediate, n_experts]).
    /// When loaded, this field holds the SOA conversion of that fused tensor;
    /// Qwen-style `gate_exps_q4k_soa`/`up_exps_q4k_soa` are left None.
    /// The fused MoE GeGLU kernel reads gate (first half) and up (second half)
    /// from the same SOA buffers.
    pub gate_up_exps_q4k_soa: Option<Q4kSoaExperts>,
    /// Gemma 4: Q5_1 SOA shadow for ffn_down_exps when down_exp_dtype == Q5_1
    /// (29/30 layers in 26B-A4B). Layer 29 ships Q8_0 → uses down_exps_q8_0_soa.
    pub down_exps_q5_1_soa: Option<Q5_1SoaExperts>,
    /// Gemma 4: per-expert scale for the down projection
    /// (`ffn_down_exps.scale`, F32 shape [n_experts]). Folded into the routing
    /// weights at runtime (multiply each top-k weight by the scale of its
    /// chosen expert). None for non-Gemma archs.
    pub down_exps_per_expert_scale: Option<DeviceView<f32>>,
    /// MiniCPM5: `blk.N.exp_probs_b.bias` (F32 [n_experts]), the
    /// e_score_correction_bias added to the sigmoid router scores for expert
    /// selection only. None when the layer ships no such tensor.
    pub exp_probs_b: Option<DeviceView<f32>>,
}

#[cfg(feature = "sycl")]
impl MoeWeights {
    /// Shallow-alias every field: views/arenas borrow `self`'s device memory
    /// (or are emptied), so the returned value must not outlive `self`. Used
    /// by `LayerWeights::alias` for the SMOE resident-layer prefill fast path.
    pub(crate) fn alias(&self) -> Self {
        let soa2 = |p: &Option<(DeviceView<u8>, DeviceView<u8>)>| {
            p.as_ref().map(|(a, b)| (a.borrow_raw(), b.borrow_raw()))
        };
        Self {
            gate_inp: self.gate_inp.borrow_raw(),
            // Non-owning alias of the bf16 router shadow: without it the SSD-mode prefill
            // fast path (kquant hybrid / group GEMM) silently ran the f32 batched router,
            // ~10 ms per layer-chunk at 4096 tokens on the B70 (task 10-10 Step 0). dGPU 3-tier
            // only: on the iGPU SMoE path the f32 router stays (unchanged outputs, plan 10-10
            // R9 / V17; switching it is a separate, separately validated change).
            gate_inp_bf16: if super::expert_ssd_store::dgpu_tiers_active() {
                self.gate_inp_bf16
                    .as_ref()
                    .map(|b| laiath_kernels::gpu::DeviceBuffer::<u16>::borrow_bytes(b, 0, b.len()))
            } else {
                None
            },
            gate_exps: self.gate_exps.borrow_raw(),
            up_exps: self.up_exps.borrow_raw(),
            down_exps: self.down_exps.borrow_raw(),
            gate_exp_dtype: self.gate_exp_dtype,
            up_exp_dtype: self.up_exp_dtype,
            down_exp_dtype: self.down_exp_dtype,
            gate_shexp: self.gate_shexp.borrow_raw(),
            up_shexp: self.up_shexp.borrow_raw(),
            down_shexp: self.down_shexp.borrow_raw(),
            shexp_dtype: self.shexp_dtype,
            up_shexp_dtype: self.up_shexp_dtype,
            down_shexp_dtype: self.down_shexp_dtype,
            gate_inp_shexp: self.gate_inp_shexp.borrow_raw(),
            gate_shexp_soa: soa2(&self.gate_shexp_soa),
            up_shexp_soa: soa2(&self.up_shexp_soa),
            down_shexp_soa: soa2(&self.down_shexp_soa),
            _shexp_soa_arenas: Vec::new(),
            gate_shexp_kq_soa: self.gate_shexp_kq_soa.as_ref().map(KQuantSoa::borrow_raw),
            up_shexp_kq_soa: self.up_shexp_kq_soa.as_ref().map(KQuantSoa::borrow_raw),
            down_shexp_kq_soa: self.down_shexp_kq_soa.as_ref().map(KQuantSoa::borrow_raw),
            _shexp_kq_soa_arenas: Vec::new(),
            gate_exps_soa: soa2(&self.gate_exps_soa),
            up_exps_soa: soa2(&self.up_exps_soa),
            down_exps_soa: soa2(&self.down_exps_soa),
            _exps_soa_arenas: Vec::new(),
            gate_exps_q4k_soa: self.gate_exps_q4k_soa.as_ref().map(Q4kSoaExperts::alias),
            up_exps_q4k_soa: self.up_exps_q4k_soa.as_ref().map(Q4kSoaExperts::alias),
            down_exps_q4k_soa: self.down_exps_q4k_soa.as_ref().map(Q4kSoaExperts::alias),
            down_exps_q6k_soa: self.down_exps_q6k_soa.as_ref().map(Q6kSoaExperts::alias),
            gate_exps_q5k_soa: self.gate_exps_q5k_soa.as_ref().map(Q5kSoaExperts::alias),
            up_exps_q5k_soa: self.up_exps_q5k_soa.as_ref().map(Q5kSoaExperts::alias),
            down_exps_q5k_soa: self.down_exps_q5k_soa.as_ref().map(Q5kSoaExperts::alias),
            down_exps_q8_0_soa: self.down_exps_q8_0_soa.as_ref().map(Q8SoaExperts::alias),
            gate_up_exps_q4k_soa: self.gate_up_exps_q4k_soa.as_ref().map(Q4kSoaExperts::alias),
            down_exps_q5_1_soa: self.down_exps_q5_1_soa.as_ref().map(Q5_1SoaExperts::alias),
            down_exps_per_expert_scale: self.down_exps_per_expert_scale.as_ref().map(DeviceView::borrow_raw),
            exp_probs_b: self.exp_probs_b.as_ref().map(DeviceView::borrow_raw),
        }
    }
}

/// GDN-specific layer weights.
///
/// The `*_dtype` fields carry the GGML quant type (8=Q8_0, 14=Q6_K, 12=Q4_K, 0=F32).
/// Qwen3.5 uses Q8_0 for all of attn_qkv/attn_gate/ssm_alpha/ssm_beta/ssm_out, while
/// Qwen3.6 mixes in Q6_K (attn_qkv), Q4_K (attn_gate), and F32 (ssm_alpha/ssm_beta).
/// Dispatchers in forward.rs must check these to pick the right kernel and skip
/// SOA conversion for non-Q8_0 tensors.
#[cfg(feature = "sycl")]
pub struct GdnWeights {
    pub attn_qkv: DeviceView<u8>,     // [hidden, qkv_dim]
    pub attn_qkv_dtype: u32,
    pub attn_gate: DeviceView<u8>,    // [hidden, gate_dim]
    pub attn_gate_dtype: u32,
    pub ssm_alpha: DeviceView<u8>,    // [hidden, n_v_heads]
    pub ssm_alpha_dtype: u32,
    pub ssm_beta: DeviceView<u8>,     // [hidden, n_v_heads]
    pub ssm_beta_dtype: u32,
    pub ssm_a: DeviceView<f32>,       // [n_v_heads] F32
    pub ssm_dt_bias: DeviceView<f32>, // [n_v_heads] F32
    pub ssm_conv1d: DeviceView<f32>,  // [kernel_size, channels] F32
    pub ssm_norm: DeviceView<f32>,    // [head_dim] F32
    pub ssm_out: DeviceView<u8>,      // [d_inner, hidden] — dtype-varying in Qwen3.6
    pub ssm_out_dtype: u32,
    // SOA versions of Q8_0 tensors for aligned ESIMD block_load.
    // Always None when the tensor's dtype is not Q8_0.
    pub attn_qkv_soa: Option<(DeviceView<u8>, DeviceView<u8>)>,  // (scales, values)
    pub attn_gate_soa: Option<(DeviceView<u8>, DeviceView<u8>)>,
    pub ssm_alpha_soa: Option<(DeviceView<u8>, DeviceView<u8>)>,
    pub ssm_beta_soa: Option<(DeviceView<u8>, DeviceView<u8>)>,
    pub ssm_out_soa: Option<(DeviceView<u8>, DeviceView<u8>)>,
    pub _soa_arenas: Vec<DeviceArena>,
    // K-quant SOA (Q4_K / Q5_K / Q6_K) shadows, populated by
    // `convert_layers_to_soa` when the tensor's dtype is one of those.
    // Parallel to `*_soa` — only ONE of the two is `Some` for any tensor.
    // Per GGUF facts (phase1-gguf-facts.md, non-UD Qwen3.6 Q4_K_M build):
    //   - attn_qkv:  Q6_K in Qwen3.6 Q4_K_M (all 40 layers)
    //   - attn_gate: Q4_K in Qwen3.6 Q4_K_M (all 40 layers)
    //   - ssm_out:   Q4_K × 20 + Q8_0 × 20 irregular across layers
    //   - ssm_alpha/ssm_beta: F32, no K-quant SOA needed
    // NOTE: the production UD-Q4_K_M build (unsloth dynamic quant) differs —
    // attn_qkv/attn_gate/ssm_out are Q8_0 throughout (all 40 layers), so
    // *_kq_soa is None and *_soa (Q8_0) is populated instead for that build.
    // Verified via parse_gguf.py against Qwen3.6-35B-A3B-UD-Q4_K_M.gguf.
    pub attn_qkv_kq_soa: Option<KQuantSoa>,
    pub attn_gate_kq_soa: Option<KQuantSoa>,
    pub ssm_out_kq_soa: Option<KQuantSoa>,
    // #992: pruned-v2 (and any build that K-quants the SSM α/β projections —
    // Q4_K here, not the F32 assumed for stock Qwen3.6) needs a K-quant SOA
    // shadow for ssm_alpha/ssm_beta too, so the bf16 GDN decode path can
    // dispatch them via `matvec_kquant_bf16io` like attn_qkv/attn_gate/ssm_out.
    // None on F32 α/β builds (the `ssm_alpha_bf16`/fused path handles those).
    pub ssm_alpha_kq_soa: Option<KQuantSoa>,
    pub ssm_beta_kq_soa: Option<KQuantSoa>,
    pub _kq_soa_arenas: Vec<DeviceArena>,
    /// bf16 truncated copy of `ssm_alpha` / `ssm_beta` (f32, Qwen3.6 only) for
    /// the prefill oneDNN bf16 GEMM path. Populated at weight finalize time
    /// when LAIATH_BF16_ACT is set AND the dtype is f32 (0). None otherwise.
    /// Halves DRAM traffic for these projections at large M (≥64) where the
    /// oneDNN matmul amortizes its launch overhead and dispatches to XMX bf16.
    pub ssm_alpha_bf16: Option<laiath_kernels::gpu::DeviceBuffer<u16>>,
    pub ssm_beta_bf16:  Option<laiath_kernels::gpu::DeviceBuffer<u16>>,
    /// Fused α+β bf16 weight [2*n_v_heads, hidden] = concat([α; β]).
    /// Populated when LAIATH_GDN_AB_FUSED=1 AND both ssm_alpha_bf16/ssm_beta_bf16
    /// exist. Enables one N=64 matmul instead of two N=32 matmuls, eliminating
    /// 50% of the dominant gemm_kernel SIMD16 calls in WL-04 iter-2 prefill.
    pub ssm_alphabeta_bf16: Option<laiath_kernels::gpu::DeviceBuffer<u16>>,
}

#[cfg(feature = "sycl")]
impl GdnWeights {
    /// Shallow-alias (see `MoeWeights::alias`). bf16 shadow buffers
    /// (`ssm_alpha_bf16`/`ssm_beta_bf16`/`ssm_alphabeta_bf16`) are `DeviceBuffer`s
    /// that own+free their memory on drop, so they cannot be aliased — set to
    /// `None`, matching what the pre-existing `load_layer_prefill` path already
    /// produces for these fields.
    pub(crate) fn alias(&self) -> Self {
        let soa2 = |p: &Option<(DeviceView<u8>, DeviceView<u8>)>| {
            p.as_ref().map(|(a, b)| (a.borrow_raw(), b.borrow_raw()))
        };
        Self {
            attn_qkv: self.attn_qkv.borrow_raw(),
            attn_qkv_dtype: self.attn_qkv_dtype,
            attn_gate: self.attn_gate.borrow_raw(),
            attn_gate_dtype: self.attn_gate_dtype,
            ssm_alpha: self.ssm_alpha.borrow_raw(),
            ssm_alpha_dtype: self.ssm_alpha_dtype,
            ssm_beta: self.ssm_beta.borrow_raw(),
            ssm_beta_dtype: self.ssm_beta_dtype,
            ssm_a: self.ssm_a.borrow_raw(),
            ssm_dt_bias: self.ssm_dt_bias.borrow_raw(),
            ssm_conv1d: self.ssm_conv1d.borrow_raw(),
            ssm_norm: self.ssm_norm.borrow_raw(),
            ssm_out: self.ssm_out.borrow_raw(),
            ssm_out_dtype: self.ssm_out_dtype,
            attn_qkv_soa: soa2(&self.attn_qkv_soa),
            attn_gate_soa: soa2(&self.attn_gate_soa),
            ssm_alpha_soa: soa2(&self.ssm_alpha_soa),
            ssm_beta_soa: soa2(&self.ssm_beta_soa),
            ssm_out_soa: soa2(&self.ssm_out_soa),
            _soa_arenas: Vec::new(),
            attn_qkv_kq_soa: self.attn_qkv_kq_soa.as_ref().map(KQuantSoa::borrow_raw),
            attn_gate_kq_soa: self.attn_gate_kq_soa.as_ref().map(KQuantSoa::borrow_raw),
            ssm_out_kq_soa: self.ssm_out_kq_soa.as_ref().map(KQuantSoa::borrow_raw),
            ssm_alpha_kq_soa: self.ssm_alpha_kq_soa.as_ref().map(KQuantSoa::borrow_raw),
            ssm_beta_kq_soa: self.ssm_beta_kq_soa.as_ref().map(KQuantSoa::borrow_raw),
            _kq_soa_arenas: Vec::new(),
            ssm_alpha_bf16: None,
            ssm_beta_bf16: None,
            ssm_alphabeta_bf16: None,
        }
    }
}

/// Full Attention layer weights.
///
/// Qwen3.5: all four attn_* tensors are Q8_0. Qwen3.6: attn_q is Q6_K,
/// attn_output is Q5_K, while attn_k / attn_v remain Q8_0.
#[cfg(feature = "sycl")]
pub struct FaWeights {
    pub attn_q: DeviceView<u8>,       // [hidden, n_heads*head_dim*2] (includes gate)
    pub attn_q_dtype: u32,
    pub attn_k: DeviceView<u8>,       // [hidden, n_kv_heads*head_dim]
    /// GGML dtype for attn_k (Q8_0=8 in default, may vary in int4-pure).
    pub attn_k_dtype: u32,
    pub attn_v: DeviceView<u8>,       // [hidden, n_kv_heads*head_dim]
    /// GGML dtype for attn_v (Q8_0=8 in default, may vary in int4-pure).
    pub attn_v_dtype: u32,
    pub attn_output: DeviceView<u8>,  // [n_heads*head_dim, hidden]
    pub attn_output_dtype: u32,
    pub attn_q_norm: DeviceView<f32>, // [head_dim] F32
    pub attn_k_norm: DeviceView<f32>, // [head_dim] F32
    // SOA versions for aligned ESIMD
    pub attn_q_soa: Option<(DeviceView<u8>, DeviceView<u8>)>,
    pub attn_k_soa: Option<(DeviceView<u8>, DeviceView<u8>)>,
    pub attn_v_soa: Option<(DeviceView<u8>, DeviceView<u8>)>,
    pub attn_output_soa: Option<(DeviceView<u8>, DeviceView<u8>)>,
    pub _soa_arenas: Vec<DeviceArena>,
    // K-quant SOA shadows for FA layers. Per GGUF facts:
    //   - attn_q:      Q6_K × 5 + Q4_K × 5 layers (MIXED — dispatch must
    //                  resolve per-layer)
    //   - attn_output: Q5_K × 10 layers
    //   - attn_k / attn_v: Q8_0 × 10 — Phase-2 step 1 populates these
    //                  as `KQuantSoa::Q8_0 { scales, values }` alongside
    //                  the legacy `*_soa` 2-tuple so the bf16-in → f32-out
    //                  dispatcher (`matvec_bf16in_f32out`) can consume the
    //                  unified enum (research.md §2.5 P3-3 unified enum).
    pub attn_q_kq_soa: Option<KQuantSoa>,
    pub attn_k_kq_soa: Option<KQuantSoa>,
    pub attn_v_kq_soa: Option<KQuantSoa>,
    pub attn_output_kq_soa: Option<KQuantSoa>,
    pub _kq_soa_arenas: Vec<DeviceArena>,
    /// MiniCPM5: separate output-gate projection `attn_gate.weight`
    /// (`sigmoid(attn_gate @ x)` scales the attention output before
    /// `attn_output`). None on archs whose `attn_q` already includes the gate.
    pub attn_gate: Option<DeviceView<u8>>,
    pub attn_gate_dtype: u32,
    /// SOA shadows of `attn_gate` (Q4_0/Q8_0 pair, or K-quant enum), populated
    /// by SOA conversion like `attn_q_soa` / `attn_q_kq_soa`.
    pub attn_gate_soa: Option<(DeviceView<u8>, DeviceView<u8>)>,
    pub attn_gate_kq_soa: Option<KQuantSoa>,
}

#[cfg(feature = "sycl")]
impl FaWeights {
    /// Shallow-alias (see `MoeWeights::alias`).
    pub(crate) fn alias(&self) -> Self {
        let soa2 = |p: &Option<(DeviceView<u8>, DeviceView<u8>)>| {
            p.as_ref().map(|(a, b)| (a.borrow_raw(), b.borrow_raw()))
        };
        Self {
            attn_q: self.attn_q.borrow_raw(),
            attn_q_dtype: self.attn_q_dtype,
            attn_k: self.attn_k.borrow_raw(),
            attn_k_dtype: self.attn_k_dtype,
            attn_v: self.attn_v.borrow_raw(),
            attn_v_dtype: self.attn_v_dtype,
            attn_output: self.attn_output.borrow_raw(),
            attn_output_dtype: self.attn_output_dtype,
            attn_q_norm: self.attn_q_norm.borrow_raw(),
            attn_k_norm: self.attn_k_norm.borrow_raw(),
            attn_q_soa: soa2(&self.attn_q_soa),
            attn_k_soa: soa2(&self.attn_k_soa),
            attn_v_soa: soa2(&self.attn_v_soa),
            attn_output_soa: soa2(&self.attn_output_soa),
            _soa_arenas: Vec::new(),
            attn_q_kq_soa: self.attn_q_kq_soa.as_ref().map(KQuantSoa::borrow_raw),
            attn_k_kq_soa: self.attn_k_kq_soa.as_ref().map(KQuantSoa::borrow_raw),
            attn_v_kq_soa: self.attn_v_kq_soa.as_ref().map(KQuantSoa::borrow_raw),
            attn_output_kq_soa: self.attn_output_kq_soa.as_ref().map(KQuantSoa::borrow_raw),
            _kq_soa_arenas: Vec::new(),
            attn_gate: self.attn_gate.as_ref().map(DeviceView::borrow_raw),
            attn_gate_dtype: self.attn_gate_dtype,
            attn_gate_soa: soa2(&self.attn_gate_soa),
            attn_gate_kq_soa: self.attn_gate_kq_soa.as_ref().map(KQuantSoa::borrow_raw),
        }
    }
}

/// Per-layer weights.
#[cfg(feature = "sycl")]
pub struct LayerWeights {
    pub layer_type: LayerType,

    /// Per-layer head_dim. For Qwen-style uniform models this equals
    /// `weights.head_dim`; for Gemma 4 it's per-layer-type
    /// (256 for SWA, 512 for FA). Forward path reads this instead of
    /// the model-global `weights.head_dim`.
    pub head_dim: usize,
    /// Per-layer n_kv_heads. Same per-layer-type story as `head_dim`
    /// for Gemma 4 (8 SWA, 2 FA); equal to `weights.n_kv_heads` for
    /// uniform models.
    pub n_kv_heads: usize,

    pub attn_norm: DeviceView<f32>,           // [hidden] F32
    pub post_attention_norm: DeviceView<f32>,  // [hidden] F32
    pub moe: MoeWeights,
    pub gdn: Option<GdnWeights>,
    pub fa: Option<FaWeights>,

    // ----- Gemma 4 additions -----
    /// Pre-MLP RMS norm (`blk.{i}.ffn_norm.weight`). `None` for non-Gemma archs
    /// (Qwen reuses `post_attention_norm` as the pre-FFN norm).
    pub ffn_norm: Option<DeviceView<f32>>,
    /// Post-MLP RMS norm (`blk.{i}.post_ffw_norm_1.weight`). Gemma-only.
    pub post_ffw_norm_1: Option<DeviceView<f32>>,
    /// Pre-MoE RMS norm (`blk.{i}.pre_ffw_norm_2.weight`). Gemma-only.
    pub pre_ffw_norm_2: Option<DeviceView<f32>>,
    /// Post-MoE RMS norm (`blk.{i}.post_ffw_norm_2.weight`). Gemma-only.
    pub post_ffw_norm_2: Option<DeviceView<f32>>,
    /// Post-merge RMS norm (`blk.{i}.post_ffw_norm.weight`). Gemma-only.
    pub post_ffw_norm: Option<DeviceView<f32>>,
    /// Per-layer learned scalar (`blk.{i}.layer_output_scale.weight`),
    /// applied as `x *= layer_scalar` at the end of each Gemma layer.
    /// `None` for archs that don't use it.
    pub layer_scalar: Option<f32>,
    /// Always-on dense MLP weights. Populated for two archs: Gemma 4
    /// 26B-A4B (a dense MLP running in parallel with an MoE block per
    /// layer) and Qwen3.8-27B-Dense (ADR-007; the dense MLP is the layer's
    /// only FFN, no MoE block). `None` for archs without a dense-MLP branch.
    pub dense_mlp: Option<DenseMlpWeights>,
    /// Gemma 4's router preprocessing tensors (per-dim norm scale +
    /// router projection in F32). `None` for non-Gemma archs.
    pub gemma4_router: Option<Gemma4RouterWeights>,
    /// qwen4exp extra tensors (hc down/up/inject, indexer, PLE; plan C-Q4W). `None` for other archs.
    pub qwen4exp: Option<super::arch::qwen4exp::Qwen4ExpLayerWeights>,
    /// Qwen4-35B-A3B extra tensors (hc BF16, indexer, PLE). `None` for other archs.
    pub qwen4moe: Option<super::arch::qwen4moe::Qwen4MoeLayerWeights>,
    /// Inkling-2 per-layer extras (rel/clip/sink/conv/res_query/router/loop ctrl). `None` for other archs.
    pub inkling2: Option<Box<crate::model::arch::inkling2_loop::weights::Inkling2LayerWeights>>,

    pub(crate) _arena: Option<DeviceArena>, // owns all memory for this layer (None when externally owned)
    /// Owns all SOA-eligible (Q4_0/Q8_0) AOS weight data. Dropped after
    /// `convert_layers_q8_to_soa()` creates the SOA copies, freeing the
    /// redundant packed data and reclaiming ~50% of per-layer VRAM. (int4 only)
    pub(crate) _soa_source_arena: Option<DeviceArena>,
    /// Owns all K-quant (Q4_K/Q5_K/Q6_K) AOS weight data. Dropped after
    /// `convert_layers_q8_to_soa()` creates the KQuantSoa / Q{4,5,6}kSoaExperts
    /// copies. Without this split, K-quant AOS would live in `_arena` forever
    /// alongside the SOA copies, producing a ~2x weight-memory peak
    /// (~52 GB on Q5_K_M vs ~28 GB after fix). (int4 only)
    pub(crate) _kq_source_arena: Option<DeviceArena>,
}

#[cfg(feature = "sycl")]
impl LayerWeights {
    /// Shallow-alias every field: the returned `LayerWeights` borrows device
    /// memory owned by `self` and must NOT outlive it — enforced by the
    /// `PrefillLayer<'a>` wrapper around `load_layer_prefill`'s alias path,
    /// which ties the returned value's lifetime to `&'a self`/`&'a
    /// ModelWeights`. All arena-owning fields (`_arena`/`_soa_source_arena`/
    /// `_kq_source_arena`) are set to `None` since the alias owns nothing.
    pub(crate) fn alias(&self) -> Self {
        Self {
            layer_type: self.layer_type,
            head_dim: self.head_dim,
            n_kv_heads: self.n_kv_heads,
            attn_norm: self.attn_norm.borrow_raw(),
            post_attention_norm: self.post_attention_norm.borrow_raw(),
            moe: self.moe.alias(),
            gdn: self.gdn.as_ref().map(GdnWeights::alias),
            fa: self.fa.as_ref().map(FaWeights::alias),
            ffn_norm: self.ffn_norm.as_ref().map(DeviceView::borrow_raw),
            post_ffw_norm_1: self.post_ffw_norm_1.as_ref().map(DeviceView::borrow_raw),
            pre_ffw_norm_2: self.pre_ffw_norm_2.as_ref().map(DeviceView::borrow_raw),
            post_ffw_norm_2: self.post_ffw_norm_2.as_ref().map(DeviceView::borrow_raw),
            post_ffw_norm: self.post_ffw_norm.as_ref().map(DeviceView::borrow_raw),
            layer_scalar: self.layer_scalar,
            dense_mlp: self.dense_mlp.as_ref().map(DenseMlpWeights::alias),
            gemma4_router: self.gemma4_router.as_ref().map(Gemma4RouterWeights::alias),
            qwen4exp: self.qwen4exp.as_ref().map(super::arch::qwen4exp::Qwen4ExpLayerWeights::alias),
            qwen4moe: self.qwen4moe.as_ref().map(super::arch::qwen4moe::Qwen4MoeLayerWeights::alias),
            inkling2: self.inkling2.as_ref().map(|w| Box::new(w.alias())),
            _arena: None,
            _soa_source_arena: None,
            _kq_source_arena: None,
        }
    }
}

/// Always-on dense MLP weights, shared by Gemma 4's parallel dense MLP
/// and Qwen3.8-27B-Dense's (ADR-007) plain SwiGLU FFN.
///
/// Gemma 4: runs in parallel with the MoE block on the same residual input;
/// tensors are all Q8_0 in the 26B-A4B unsloth Q4_K_M GGUF (2-view SOA only).
/// Qwen3.8-27B-Dense: the layer's ONLY FFN (no MoE block); tensors are
/// Q4_K/Q4_K/Q6_K (ADR-007 §4.4), so the K-quant SOA shadow below is
/// required for the dispatcher to avoid falling back to the AOS kernel.
#[cfg(feature = "sycl")]
pub struct DenseMlpWeights {
    pub gate: DeviceView<u8>,
    pub gate_dtype: u32,
    pub up: DeviceView<u8>,
    pub up_dtype: u32,
    pub down: DeviceView<u8>,
    pub down_dtype: u32,
    /// Q8_0 SOA shadows (only set when the source tensor is Q8_0;
    /// follows the existing `MoeWeights.gate_shexp_soa` convention).
    pub gate_soa: Option<(DeviceView<u8>, DeviceView<u8>)>,
    pub up_soa: Option<(DeviceView<u8>, DeviceView<u8>)>,
    pub down_soa: Option<(DeviceView<u8>, DeviceView<u8>)>,
    pub _soa_arenas: Vec<DeviceArena>,
    /// K-quant (Q4_K/Q5_K/Q6_K) SOA shadows — populated when the source
    /// tensor's dtype is a K-quant instead of Q8_0. Parallel to `*_soa`:
    /// only one of the two is `Some` for any given tensor. Qwen3.8-27B-Dense
    /// ships Q4_K/Q4_K/Q6_K; Gemma 4's dense MLP is Q8_0-only so these stay
    /// `None` there.
    pub gate_kq_soa: Option<KQuantSoa>,
    pub up_kq_soa: Option<KQuantSoa>,
    pub down_kq_soa: Option<KQuantSoa>,
    pub _kq_soa_arenas: Vec<DeviceArena>,
}

#[cfg(feature = "sycl")]
impl DenseMlpWeights {
    /// Shallow-alias (see `MoeWeights::alias`).
    pub(crate) fn alias(&self) -> Self {
        let soa2 = |p: &Option<(DeviceView<u8>, DeviceView<u8>)>| {
            p.as_ref().map(|(a, b)| (a.borrow_raw(), b.borrow_raw()))
        };
        Self {
            gate: self.gate.borrow_raw(),
            gate_dtype: self.gate_dtype,
            up: self.up.borrow_raw(),
            up_dtype: self.up_dtype,
            down: self.down.borrow_raw(),
            down_dtype: self.down_dtype,
            gate_soa: soa2(&self.gate_soa),
            up_soa: soa2(&self.up_soa),
            down_soa: soa2(&self.down_soa),
            _soa_arenas: Vec::new(),
            gate_kq_soa: self.gate_kq_soa.as_ref().map(KQuantSoa::borrow_raw),
            up_kq_soa: self.up_kq_soa.as_ref().map(KQuantSoa::borrow_raw),
            down_kq_soa: self.down_kq_soa.as_ref().map(KQuantSoa::borrow_raw),
            _kq_soa_arenas: Vec::new(),
        }
    }
}

/// Gemma 4 router preprocessing weights.
///
/// Routing path: input → RMSNorm (no learned weight) → multiply by
/// `1/sqrt(hidden_size)` → multiply by `norm_scale[hidden]` (per-dim) →
/// project through `proj[hidden, n_experts]` to get fp32 router logits.
///
/// `proj` and `norm_scale` are both F32 in the 26B-A4B GGUF.
#[cfg(feature = "sycl")]
pub struct Gemma4RouterWeights {
    /// Router projection matrix [hidden, n_experts]. F32 per the GGUF
    /// (`ffn_gate_inp.weight`).
    pub proj: DeviceView<f32>,
    /// Per-dim scale applied to the normed input before projection.
    /// F32 (`ffn_gate_inp.scale`, shape [hidden]).
    pub norm_scale: DeviceView<f32>,
    /// Optional bf16 copy of `proj`, materialized at load only when
    /// `LAIATH_GEMMA4_BF16_ROUTER=1`. Lets the prefill router run as a
    /// bf16-weight oneDNN GEMM (halves router weight DRAM traffic). `None`
    /// by default → router stays on the f32 `proj` matvec.
    pub proj_bf16: Option<laiath_kernels::gpu::DeviceBuffer<u16>>,
}

#[cfg(feature = "sycl")]
impl Gemma4RouterWeights {
    /// Shallow-alias (see `MoeWeights::alias`). `proj_bf16` is a
    /// `DeviceBuffer` (owns+frees on drop) and cannot be aliased — set `None`.
    pub(crate) fn alias(&self) -> Self {
        Self {
            proj: self.proj.borrow_raw(),
            norm_scale: self.norm_scale.borrow_raw(),
            proj_bf16: None,
        }
    }
}

/// Persistent VRAM allocation for all layers' non-expert weights (streaming mode).
/// Used by `pin_streaming_layers()` to eliminate per-layer H2D transfers.
#[cfg(feature = "sycl")]
pub struct PinnedLayers {
    pub layers: Vec<LayerWeights>,
    pub(crate) _arena: DeviceArena,
}

/// MiniCPM5 expert-offload runtime state (S1 quality WP3): the AoS slot pool and the device
/// slot-id buffer the offload arm uploads remapped ids to (never `moe_g_topk_idx`, DA-13).
#[cfg(feature = "sycl")]
pub struct Mc5OffloadState {
    pub pool: super::expert_slot_pool::Mc5AosSlotPool,
    /// Device `[slot_ids_cap]` i32 buffer (raw USM; freed on drop).
    pub slot_ids: *mut i32,
    pub slot_ids_cap: usize,
}

// Access is serialized by the owner's Mutex; the pointer is device USM.
#[cfg(feature = "sycl")]
unsafe impl Send for Mc5OffloadState {}

#[cfg(feature = "sycl")]
impl Drop for Mc5OffloadState {
    fn drop(&mut self) {
        if !self.slot_ids.is_null() {
            laiath_kernels::gpu::raw_free_tracked(self.slot_ids as *mut u8, self.slot_ids_cap * 4);
        }
    }
}

/// Rows per offload sub-chunk: the CHUNK of `moe_forward_minicpm5`.
#[cfg(feature = "sycl")]
pub const MC5_OFFLOAD_CHUNK_ROWS: usize = 32;

/// Build the MiniCPM5 offload state at load (store -> host pool -> slot pool -> slot-id buffer)
/// and print the one-line `MC5-OFFLOAD-STATE` report (V09, V13). The AoS store must already
/// exist in `LAIATH_MOE_SSD_STORE_DIR` (laiath-api and the bench convert it before the load).
#[cfg(feature = "sycl")]
fn build_mc5_offload_state(
    gguf: &GgufFile,
    n_layers: usize,
    n_experts: usize,
    n_used: usize,
) -> Result<Mc5OffloadState, anyhow::Error> {
    use super::expert_slot_pool::{mc5_slots_per_block, Mc5AosSlotPool, Mc5DeviceBackend, Mc5HostAos};
    let store_env = std::env::var("LAIATH_MOE_SSD_STORE_DIR").ok();
    let store_dir = super::expert_ssd_store::resolve_mc5_offload(true, Some("1"), store_env.as_deref())?
        .ok_or_else(|| anyhow::anyhow!("MiniCPM5 offload: no store dir resolved"))?;
    let slots = mc5_slots_per_block(super::expert_ssd_store::moe_ssd_pool_fraction(), n_experts, n_used)?;
    let moe_layers: Vec<usize> = (0..n_layers)
        .filter(|i| gguf.tensor_map.contains_key(format!("blk.{i}.ffn_gate_exps.weight").as_str()))
        .collect();
    let host = std::sync::Arc::new(Mc5HostAos::load(&store_dir, n_layers, &moe_layers)?);
    let record_bytes = host.record_bytes();
    let pool = Mc5AosSlotPool::new(host, Box::new(Mc5DeviceBackend), n_layers, &moe_layers, slots, false)?;
    let cap = MC5_OFFLOAD_CHUNK_ROWS * n_used;
    let slot_ids = laiath_kernels::gpu::raw_malloc_device(cap * 4) as *mut i32;
    if slot_ids.is_null() {
        anyhow::bail!("MiniCPM5 offload: slot-id buffer alloc of {} B failed", cap * 4);
    }
    let prefetch = super::expert_prefetch::mc5_prefetch_on();
    eprintln!(
        "[LAIATH] MC5-OFFLOAD-STATE slots={slots} host_bytes={} device_expert_bytes={} prefetch={} verify_prefetch={}",
        moe_layers.len() * n_experts * record_bytes,
        moe_layers.len() * slots * record_bytes,
        prefetch as u8,
        super::expert_prefetch::mc5_vpf_on() as u8,
    );
    Ok(Mc5OffloadState { pool, slot_ids, slot_ids_cap: cap })
}

/// Full model weights on GPU.
#[cfg(feature = "sycl")]
pub struct ModelWeights {
    pub gguf_path: std::path::PathBuf,    // Path to GGUF file for CPU-side reads
    /// Human-readable model identifier from GGUF general.name (e.g. "Qwen3.6 35B A3B").
    /// Falls back to general.architecture when name is missing.
    pub model_name: String,
    pub token_embd: DeviceView<u8>,       // Q8_0
    pub output: DeviceView<u8>,           // Q6_K or Q8_0 (varies by quant)
    pub output_norm: DeviceView<f32>,     // F32
    /// Actual ggml dtype for output.weight (Q6_K=14, Q8_0=8, etc.)
    pub output_dtype: u32,
    /// Per-width Hadamard sign vectors on device (uploaded once at load); `None` when the
    /// GGUF has no `prism.hadamard.*` spec.
    pub hadamard: Option<super::hadamard::HadamardDevice>,
    /// CPU-cached embedding bytes for fast decode_step lookup.
    /// Avoids re-opening and re-reading 17.8MB from GGUF on every decode step.
    pub token_embd_cpu: Vec<u8>,
    pub layers: Vec<LayerWeights>,
    /// Authoritative model configuration parsed from GGUF metadata.
    /// All numerical constants (head counts, rope params, intermediate size,
    /// GDN dims, MoE layout, ...) live here. The plain fields below (`n_layers`,
    /// `hidden_size`, ...) are legacy accessors kept for source compatibility
    /// and are populated from `config` during load.
    pub config: super::config::ModelConfig,
    pub n_layers: usize,
    pub hidden_size: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub n_experts: usize,
    pub n_experts_used: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub layer_types: Vec<LayerType>,
    pub gguf: super::gguf::GgufFile,
    /// `true` ONLY under the `LAIATH_DEBUG_FOLD_LAYERS=N` perf hack: `layers`
    /// holds the first N layers and the forward pass *aliases* layer `il` to
    /// `layers[il % N]` (semantically garbage output, perf numbers only).
    ///
    /// This MUST be distinguished from the legitimate partial-cache offload
    /// state — where `layers.len() < n_layers` because `cache_all_layers`
    /// could only fit some layers in device memory and the remainder are
    /// loaded on demand via `load_layer`. Both states have
    /// `layers.len() < n_layers`, so the forward loops cannot infer "fold vs
    /// offload" from the length alone (doing so aliased an FA layer onto a
    /// cached GDN layer and panicked in `gdn_state`). This flag is the
    /// authoritative discriminator: `false` → load the remainder on demand.
    pub fold_mode: bool,
    _global_arena: DeviceArena, // owns output_norm (+ qwen4exp output_hc_{down,up})
    /// qwen4exp globals (output_hc_{down,up}, PLE params + host table handle; plan C-Q4W). `None` for other archs.
    pub qwen4exp: Option<super::arch::qwen4exp::Qwen4ExpGlobals>,
    /// Qwen4-35B-A3B globals (output_hc_{down,up} BF16, PLE params + host table handle); separate path from `qwen4exp`.
    pub qwen4moe: Option<super::arch::qwen4moe::Qwen4MoeGlobals>,
    /// Inkling-2 globals (token_embd_norm, output_res_query). `None` for other archs.
    pub inkling2: Option<Box<crate::model::arch::inkling2_loop::weights::Inkling2GlobalWeights>>,
    /// CPU-side cache of all tensor data. When present, load_layer() reads from
    /// memory instead of seeking the GGUF file, eliminating ~20GB/step file I/O.
    /// DROP ORDER: must stay declared AFTER `qwen4exp` and `qwen4moe` (fields drop in declaration order): the PLE
    /// prefetch worker in `qwen4exp` / `qwen4moe` reads this mapping through a raw pointer and is joined first.
    weight_cache: Option<WeightCache>,
    /// Separate arena for token_embd.weight (LM head bytes when tied).
    /// Dropped after SOA conversion produces `output_kq_soa` and the host-
    /// side `token_embd_cpu` is populated for embed_lookup. Saves ~415 MB
    /// on tied-embedding archs (Gemma 4) where the device-side AOS is
    /// otherwise redundant after SOA conversion.
    _token_embd_arena: Option<DeviceArena>,
    /// True once `drop_token_embd_arena_if_requested` freed the device `token_embd` bytes
    /// (opt-in `LAIATH_DROP_TOKEN_EMBD_ARENA`); the MTP draft then reads rows from `token_embd_cpu`.
    pub token_embd_dropped: bool,
    /// Separate arena for output.weight (lm_head). Dropped after SOA conversion
    /// when output_kq_soa is populated (all decode paths then use SOA).
    _output_packed_arena: Option<DeviceArena>,
    // int4-pure port: additive, zero-cost on default path. Set to None unless
    // the pure-Q4_0 loader converts the output projection into SOA form.
    pub output_soa: Option<(DeviceView<u8>, DeviceView<u8>)>,
    pub _output_soa_arena: Option<DeviceArena>,
    /// K-quant SOA shadow for LM head when `output_dtype` is Q6_K
    /// (Qwen3.6 Q4_K_M has `output.weight = Q6_K` per GGUF facts). Parallel
    /// to `output_soa` — only one of the two is `Some`. Populated by
    /// `convert_layers_to_soa`; forward-pass dispatch wiring lands in
    /// Phase-2 step 2 (Q6_K SOA LM head kernel).
    pub output_kq_soa: Option<KQuantSoa>,
    pub _output_kq_soa_arena: Option<DeviceArena>,
    /// Decode expert-offload caches (#528 perf, gated by
    /// `LAIATH_DECODE_EXPERT_OFFLOAD=1`). Profiling showed offloaded-layer
    /// decode is ~99% reload: ~60% re-uploading + ~40% re-converting weights
    /// that are mostly unused experts (A3B fires ~8 of 256/token).
    ///
    /// `decode_resident_layers` keeps each offloaded layer's *converted*
    /// non-expert weights (attn norms + GDN/FA SOA, routed experts skipped)
    /// resident on the device, built once and reused every token (#2 — skips
    /// the per-token re-upload + re-convert). Feasible within the device cap
    /// only because the routed experts (75% of each layer) are no longer
    /// stored here.
    ///
    /// `decode_expert_cache` is the per-expert LRU VRAM cache that serves the
    /// ~8 routed experts/token from host RAM via `moe_forward_streaming` (#1 —
    /// only the experts that actually fire are uploaded). Lazily built on the
    /// first offloaded decode layer. `Mutex` (not `RefCell`) so `ModelWeights`
    /// stays usable through the `Arc<EngineState>` shared handle; the driver is
    /// single-threaded so contention is nil.
    pub decode_resident_layers: std::sync::Mutex<std::collections::HashMap<usize, LayerWeights>>,
    pub decode_expert_cache: std::sync::Mutex<Option<super::expert_cache::ExpertCache>>,
    /// MoE SSD-offload prototype (`docs/features/moe-expert-ssd-offload.md`
    /// §C): the bounded host-RAM LRU pool that serves routed experts on
    /// demand from the on-disk SOA store. Lazily built on first decode use,
    /// same pattern as `decode_expert_cache`. Only constructed/consulted when
    /// `LAIATH_MOE_SSD_ENABLE=1` — experts are never resident via
    /// `weight_cache` on that path, only fetched into this bounded pool.
    pub decode_ssd_pool: std::sync::Mutex<Option<super::expert_host_pool::HostSoaPool>>,
    /// Gemma4 SSD-offload (issue #1172), slot-window + expert-id remap
    /// design: a fixed-size per-layer arena of "slots" (real `Q4kSoaExperts`/
    /// `Q5_1SoaExperts` layout, sized to `moe_ssd_pool_fraction()` of the
    /// expert count) that existing Gemma4 MoE kernels index via a slot id in
    /// place of the real expert id — see `expert_slot_pool::Gemma4SlotPool`.
    /// Distinct from `decode_ssd_pool` (Qwen's scattered-pointer-array
    /// `HostSoaPool` design); Gemma4 uses this pool instead, never
    /// `HostSoaPool`. Lazily built on first use, same pattern as
    /// `decode_ssd_pool`. NOT YET WIRED into any MoE forward call site (a
    /// later task).
    pub gemma4_slot_pool: std::sync::Mutex<Option<super::expert_slot_pool::Gemma4SlotPool>>,
    /// MiniCPM5 expert offload (S1 quality WP3): AoS slot pool + device slot-id buffer; `Some`
    /// only when `mc5_offload_enabled()` and the pools were built at load.
    pub mc5_offload: std::sync::Mutex<Option<Mc5OffloadState>>,
    /// MoE SSD-offload Task #6: full-layer (all experts) SOA read-ahead
    /// double buffer, shared by every `load_layer` caller (prefill's
    /// per-layer loop AND decode's offloaded/uncached-layer path) — both
    /// need a COMPLETE layer's expert set, unlike `decode_ssd_pool`'s
    /// partial (60%) per-expert LRU used by the cached-layer micro-dispatch
    /// path. Lazily built on first `load_layer` call under
    /// `LAIATH_MOE_SSD_ENABLE=1`.
    pub prefill_pool: std::sync::Mutex<Option<super::expert_prefill_pool::PrefillPrefetchPool>>,
    /// SMOE (SSD expert-offload) prefill pipelining — task
    /// `smoe-pruned-v2-wl14-gaps` Step 1: reusable double-buffered pinned
    /// staging + `DeviceArena` for `load_layer_prefill_pipelined`'s routed-
    /// expert SOA upload. Lazily built on first use, same pattern as
    /// `prefill_pool`. Only constructed/consulted when
    /// `prefill_soa_arena::prefill_arena_enabled()` (`LAIATH_SMOE_PREFILL_ARENA=1`)
    /// — stays `None` (zero cost) on the default path.
    pub prefill_soa_pipeline: std::sync::Mutex<Option<super::prefill_soa_arena::PrefillSoaPipeline>>,
    /// MoE SSD-offload Task #6: per-(layer, expert) selection-frequency
    /// heatmap tallied during prefill routing (see
    /// `moe_qwen::moe_forward_prefill_kquant_hybrid`), consumed once by
    /// `generate.rs` right before decode starts to warm-seed
    /// `decode_ssd_pool` with the hottest experts instead of starting cold.
    /// Flat `n_layers * n_experts`, lazily allocated; stays `None` (zero
    /// cost) when `LAIATH_MOE_SSD_ENABLE` is unset.
    pub prefill_expert_heat: std::sync::Mutex<Option<Vec<std::sync::atomic::AtomicU64>>>,
    /// Qwen4Moe expert offload gate (C-GATE): `Some` only when the resolved offload decision is on
    /// and the arch is Qwen4Moe. Per-layer test: `Qwen4Offload::is_offloaded`.
    pub qwen4_offload: Option<Qwen4Offload>,
}

/// Process-global pool fraction derived by `lib.rs` from the memory budget (C-POOL); installed only
/// when `LAIATH_MOE_SSD_POOL_FRACTION` is unset.
#[cfg(feature = "sycl")]
static Q4M_POOL_FRACTION: std::sync::OnceLock<f64> = std::sync::OnceLock::new();

/// Install the budget-derived pool fraction (first call wins).
#[cfg(feature = "sycl")]
pub fn install_q4m_pool_fraction(fraction: f64) {
    let _ = Q4M_POOL_FRACTION.set(fraction);
}

/// C-GATE: Qwen4Moe expert-offload state held in `ModelWeights`.
#[cfg(feature = "sycl")]
pub(crate) struct Qwen4Offload {
    pub(crate) store_dir: std::path::PathBuf,
    pub(crate) n_layers: usize,
}

#[cfg(feature = "sycl")]
impl Qwen4Offload {
    /// True iff `il < n_layers` and the layer's routed views are empty (trunk skip took them, no SOA
    /// views). Block 40 (outside `layers`) and any resident layer take the resident arms.
    pub(crate) fn is_offloaded(&self, il: usize, layers: &[LayerWeights]) -> bool {
        il < self.n_layers
            && layers.get(il).is_some_and(|l| {
                let m = &l.moe;
                m.gate_exps.len() == 0
                    && m.up_exps.len() == 0
                    && m.down_exps.len() == 0
                    && m.gate_exps_q4k_soa.is_none()
                    && m.up_exps_q4k_soa.is_none()
                    && m.down_exps_q4k_soa.is_none()
                    && m.down_exps_q6k_soa.is_none()
                    && m.gate_exps_q5k_soa.is_none()
                    && m.up_exps_q5k_soa.is_none()
                    && m.down_exps_q5k_soa.is_none()
            })
    }
}

/// Q8_0 SOA (Structure of Arrays) weight layout for aligned ESIMD access.
///
/// Converts from packed 34-byte blocks [d:fp16(2), qs:int8[32]] to two
/// contiguous arrays: scales (fp16) and values (int8). This allows ESIMD
/// block_load to use naturally aligned addresses without the 34-byte stride
/// penalty of the interleaved GGUF format.
#[cfg(feature = "sycl")]
pub struct Q8SoaWeight {
    /// fp16 scales, contiguous [nrows * blocks_per_row] fp16 values = [nrows * blocks_per_row * 2] bytes
    pub scales: DeviceView<u8>,
    /// int8 values, contiguous [nrows * blocks_per_row * 32] bytes
    pub values: DeviceView<u8>,
    pub nrows: usize,
    pub ncols: usize,
    pub _arena: DeviceArena,
}

#[cfg(feature = "sycl")]
impl ModelWeights {
    /// Host-only metadata view for the multi-card driver (WP7a): no device arena, no device upload.
    /// Fills `config`, the legacy size fields, `layer_types`, the model name, a GGUF handle and the
    /// host embedding table `token_embd_cpu`; `layers` is empty and every device view is `empty()`.
    /// A device read on the AR driver path is routed to the card workers by the driver, never served here.
    pub fn host_meta(gguf: &GgufFile) -> Result<Self, anyhow::Error> {
        let model_name = read_model_name(gguf);
        let config = super::config::ModelConfig::from_gguf(gguf)?;
        let (n_layers, hidden_size, n_heads, n_kv_heads, head_dim, layer_types) =
            (config.n_layers, config.hidden_size, config.n_heads,
             config.n_kv_heads, config.head_dim, config.layer_types.clone());
        let (n_experts, n_experts_used, intermediate_size) = match &config.moe {
            Some(m) => (m.n_experts, m.n_experts_used, m.intermediate_size),
            None => (0, 0, 0),
        };
        let vocab_size = config.vocab_size;
        let token_embd_cpu = {
            let idx = *gguf.tensor_map.get("token_embd.weight")
                .ok_or_else(|| anyhow::anyhow!("token_embd.weight not found"))?;
            let info = &gguf.tensors[idx];
            let mut buf = vec![0u8; tensor_byte_size(info)];
            let mut file = File::open(&gguf.path)?;
            read_tensor_into(gguf, info, &mut file, &mut buf)?;
            buf
        };
        let output_dtype = if gguf.tensor_map.contains_key("output.weight") {
            tensor_dtype(gguf, "output.weight")
        } else {
            tensor_dtype(gguf, "token_embd.weight")
        };
        Ok(Self {
            gguf_path: gguf.path.clone(),
            model_name,
            token_embd: DeviceView::empty(),
            output: DeviceView::empty(),
            output_norm: DeviceView::empty(),
            output_dtype,
            hadamard: None,
            token_embd_cpu,
            layers: Vec::new(),
            config,
            n_layers, hidden_size, n_heads, n_kv_heads, head_dim,
            n_experts, n_experts_used, intermediate_size, vocab_size,
            layer_types,
            gguf: GgufFile::open(&gguf.path)?,
            fold_mode: false,
            _global_arena: DeviceArena::empty(),
            qwen4exp: None,
            qwen4moe: None,
            inkling2: None,
            weight_cache: None,
            _token_embd_arena: None,
            token_embd_dropped: false,
            _output_packed_arena: None,
            output_soa: None,
            _output_soa_arena: None,
            output_kq_soa: None,
            _output_kq_soa_arena: None,
            decode_resident_layers: std::sync::Mutex::new(std::collections::HashMap::new()),
            decode_expert_cache: std::sync::Mutex::new(None),
            decode_ssd_pool: std::sync::Mutex::new(None),
            gemma4_slot_pool: std::sync::Mutex::new(None),
            mc5_offload: std::sync::Mutex::new(None),
            qwen4_offload: None,
            prefill_pool: std::sync::Mutex::new(None),
            prefill_soa_pipeline: std::sync::Mutex::new(None),
            prefill_expert_heat: std::sync::Mutex::new(None),
        })
    }

    /// Resident bytes of the dedicated `token_embd.weight` arena, or 0 if it
    /// was already dropped post-SOA-conversion (or never separately arena'd).
    /// ADR-007 §2.2 excludes `token_embd` from the decode-path resident-bytes
    /// budget — decode reads one row, not the whole table — so callers
    /// computing `decode_bytes_per_token` must subtract this from the
    /// `vram_tracker` `Tag::Weights` total, which does not distinguish it.
    pub fn token_embd_resident_bytes(&self) -> u64 {
        self._token_embd_arena.as_ref().map_or(0, |a| a.capacity() as u64)
    }

    /// Read raw tensor bytes from GGUF file (CPU side).
    pub fn read_tensor_bytes(&self, name: &str) -> Result<Vec<u8>, anyhow::Error> {
        use anyhow::Context;

        let idx = *self.gguf.tensor_map.get(name)
            .with_context(|| format!("tensor not found: {name}"))?;
        let info = &self.gguf.tensors[idx];
        let byte_size = tensor_byte_size(info);

        let mut file = File::open(&self.gguf_path)?;
        let mut buf = vec![0u8; byte_size];
        read_tensor_into(&self.gguf, info, &mut file, &mut buf)?;
        Ok(buf)
    }

    /// Convert a Q8_0 tensor from packed GGUF block format to SOA layout.
    ///
    /// GGUF Q8_0 format: each 34-byte block = [d:fp16(2 bytes), qs:int8[32](32 bytes)]
    /// SOA layout: scales[nrows * blocks_per_row * 2] bytes (fp16) + values[nrows * blocks_per_row * 32] bytes (int8)
    ///
    /// The contiguous layout allows ESIMD block_load<int8_t, 64/128> with natural alignment.
    pub fn convert_q8_to_soa(&self, name: &str, gpu: &GpuDevice) -> Result<Q8SoaWeight, anyhow::Error> {
        use anyhow::Context;

        let idx = *self.gguf.tensor_map.get(name)
            .with_context(|| format!("tensor not found: {name}"))?;
        let info = &self.gguf.tensors[idx];
        assert_eq!(info.dtype, 8, "convert_q8_to_soa: expected Q8_0 (dtype=8) for {name}, got {}", info.dtype);

        let n_elements = info.n_elements as usize;
        // GGUF stores dims in column-major order: dims[0]=ncols, dims[1]=nrows for 2D tensors.
        // For weight matrix [nrows, ncols]: dims[0]=ncols, dims[1]=nrows.
        let ncols = info.dims[0] as usize;
        let nrows = n_elements / ncols;
        let blocks_per_row = ncols / 32; // QK8_0 = 32
        let n_blocks = nrows * blocks_per_row;

        // Read raw GGUF bytes (packed blocks)
        let byte_size = tensor_byte_size(info);
        let raw: Vec<u8> = if let Some(cache) = &self.weight_cache {
            cache.slice_tensor(info, byte_size).to_vec()
        } else {
            let mut file = File::open(&self.gguf_path)?;
            let mut buf = vec![0u8; byte_size];
            read_tensor_into(&self.gguf, info, &mut file, &mut buf)?;
            buf
        };

        // Split into SOA: scales (fp16, 2 bytes per block) and values (int8, 32 bytes per block)
        let scales_bytes = n_blocks * 2;
        let values_bytes = n_blocks * 32;

        let mut scales_cpu = vec![0u8; scales_bytes];
        let mut values_cpu = vec![0u8; values_bytes];

        for b in 0..n_blocks {
            let src = &raw[b * 34..];
            // First 2 bytes: fp16 scale
            scales_cpu[b * 2]     = src[0];
            scales_cpu[b * 2 + 1] = src[1];
            // Next 32 bytes: int8 quantized values
            values_cpu[b * 32..b * 32 + 32].copy_from_slice(&src[2..34]);
        }

        // Allocate a single arena for both arrays
        let total_bytes = scales_bytes + values_bytes + 64; // 64 bytes padding for alignment
        let mut arena = DeviceArena::new(gpu, total_bytes)?;
        let scales = arena.alloc::<u8>(scales_bytes)?;
        let values = arena.alloc::<u8>(values_bytes)?;

        scales.copy_from_host(&scales_cpu)?;
        values.copy_from_host(&values_cpu)?;

        Ok(Q8SoaWeight { scales, values, nrows, ncols, _arena: arena })
    }
}

/// Helper: compute total byte size for a list of tensor names in GGUF.
#[cfg(feature = "sycl")]
/// Estimate GPU bytes needed for one layer (arena size).
fn estimate_layer_bytes(gguf: &GgufFile, i: usize, layer_type: LayerType) -> usize {
    let names = layer_tensor_names_qwen(gguf, i, layer_type);
    sum_tensor_bytes(gguf, &names) + 4096
}

const PTQ1_0_ARENA_ALIGN: usize = 64;

/// C-ALIGN (RT-45/RT-51, DA-24): `off` rounded up to 64 B. `DeviceArena::alloc::<u8>`
/// aligns to 1 and K1 returns -2 on `packed % 4 != 0`, so dtype-143 tensors start
/// on a 64-B arena offset.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn ptq1_0_arena_offset(off: usize) -> usize {
    (off + PTQ1_0_ARENA_ALIGN - 1) & !(PTQ1_0_ARENA_ALIGN - 1)
}

/// Partition tensor names into permanent (non-SOA) and SOA-eligible (Q4_0/Q8_0) sets.
/// Returns (permanent_bytes, soa_bytes) including alignment padding.
/// Bucket tensor sizes by post-SOA disposition:
///   perm — tensors that stay in the permanent arena forever. F32 weights
///          and anything that doesn't have an AOS-parity SOA kernel path.
///   soa  — Q4_0/Q8_0 AOS tensors that `convert_layers_q8_to_soa` replaces
///          with 2-view SOA copies; the AOS arena is dropped afterwards.
///          (Q8_0 shexp is guarded — see `shexp_needs_aos` in the SOA
///          convert loop; the arena is kept alive there.)
///   kq   — All K-quant (Q4_K/Q5_K/Q6_K) AOS tensors — both routed MoE
///          experts AND non-MoE tensors (attn_q/k/v/output, attn_qkv,
///          attn_gate, ssm_out, shexp trio, LM head). All have SOA kernels
///          that are bit-identical to their AOS counterparts (verified 0-diff
///          under LAIATH_DBG_AOSPARITY=1):
///            Q4_K → `laiath_dequant_matvec_q4_k_soa_aosparity`    (scalar)
///            Q5_K → `laiath_dequant_matvec_q5_k_soa_aosparity`    (scalar)
///            Q6_K → `laiath_esimd_dequant_matvec_q6_k_soa_aosparity` (ESIMD)
///          After SOA conversion the AOS bytes are unreachable and the
///          arena is dropped.
#[cfg(feature = "sycl")]
pub(super) fn split_arena_sizes(gguf: &GgufFile, names: &[String]) -> (usize, usize, usize) {
    let mut perm = 0usize;
    let mut soa = 0usize;
    let mut kq = 0usize;
    for name in names {
        if let Some(&idx) = gguf.tensor_map.get(name.as_str()) {
            let info = &gguf.tensors[idx];
            let sz = arena_tensor_bytes(info);
            let mut aligned = (sz + 15) & !15;
            let dtype = info.dtype;
            // PTQ1_0 (143): C-ALIGN, `load_tensor_into_arena` rounds the arena offset
            // up to 64 B before the alloc, so reserve 64 B of padding per tensor.
            if dtype == 143 {
                aligned += PTQ1_0_ARENA_ALIGN;
            }
            // dtype: 2=Q4_0, 7=Q5_1, 8=Q8_0 → soa (dropped after SOA convert)
            //        12=Q4_K, 13=Q5_K, 14=Q6_K → kq (dropped after KQuantSoa convert)
            //        everything else (F32, F16, ...) → perm (kept forever)
            if dtype == 2 || dtype == 7 || dtype == 8 {
                soa += aligned;
            } else if dtype == 12 || dtype == 13 || dtype == 14 {
                kq += aligned;
            } else {
                perm += aligned;
            }
        }
    }
    (perm, soa, kq)
}

/// Drop the Gemma4 routed-expert tensor names (`ffn_gate_up_exps.weight` and
/// `ffn_down_exps.weight`) from a per-layer tensor-name list when
/// `skip_routed_experts` is true, so `split_arena_sizes` doesn't over-size the
/// arena for tensors `load_layer_body_gemma4` won't actually load. Matches by
/// suffix since `names` entries are already prefixed with `blk.{i}.`.
/// Gemma4-path only — the Qwen path's equivalent over-allocation is out of
/// scope here.
#[cfg(feature = "sycl")]
fn filter_skipped_routed(names: Vec<String>, skip: bool) -> Vec<String> {
    if !skip {
        return names;
    }
    names
        .into_iter()
        .filter(|n| {
            !(n.ends_with(".ffn_gate_up_exps.weight") || n.ends_with(".ffn_down_exps.weight"))
        })
        .collect()
}

/// Device arena bytes of one tensor: its file bytes, except a BF16 tensor that `load_f32_into_arena` widens
/// to F32 (norms, `ffn_gate_inp*`, `ssm_a`, `ssm_dt.bias`, `ssm_conv1d`: the `load_f32` / `load_norm_role`
/// roles), which takes 4 bytes per element in the arena. Raw-loaded BF16 tensors (hc_*, ssm_alpha/beta,
/// indexer proj, ple_key/value) keep 2.
#[cfg(feature = "sycl")]
fn arena_tensor_bytes(info: &TensorInfo) -> usize {
    const DTYPE_BF16: u32 = 30;
    let n = &info.name;
    let widened = info.dtype == DTYPE_BF16
        && (n.contains("norm")
            || n.ends_with(".ffn_gate_inp.weight")
            || n.ends_with(".ffn_gate_inp_shexp.weight")
            || n.ends_with(".ssm_a")
            || n.ends_with(".ssm_dt.bias")
            || n.ends_with(".ssm_conv1d.weight"));
    if widened { info.n_elements as usize * 4 } else { tensor_byte_size(info) }
}

/// Sycl-only consumer (`estimate_layer_bytes` + `partition_layer_tensor_sizes`).
#[cfg(feature = "sycl")]
fn sum_tensor_bytes(gguf: &GgufFile, names: &[String]) -> usize {
    let mut total = 0usize;
    for name in names {
        if let Some(&idx) = gguf.tensor_map.get(name.as_str()) {
            total += arena_tensor_bytes(&gguf.tensors[idx]);
            // Add alignment padding (16 bytes)
            total = (total + 15) & !15;
        }
    }
    total
}

/// Per-layer loader helper: bundles the prefix `"blk.{i}"` with the GGUF
/// handle + optional CPU weight cache so each tensor load is a one-liner
/// instead of `load_tensor_into_arena(&format!("{prefix}.X.weight"), gguf,
/// &mut file, &mut arena, c)?` repeated 20+ times per function.
///
/// Crucially, `load_quant` returns the tensor's GGML dtype together with the
/// device view. Previously we called `tensor_dtype(gguf, &format!(...))` a
/// second time right after each `load_tensor_into_arena` — doubling the
/// boilerplate. Adding a new per-layer tensor with dtype used to mean editing
/// three separate functions × two lines each. Now it's three functions × one
/// line each, and the tensor name string appears exactly once per site.
#[cfg(feature = "sycl")]
pub(super) struct LayerLoader<'a> {
    pub(super) prefix: String,        // e.g. "blk.7"
    pub(super) gguf: &'a GgufFile,
    pub(super) cache: Option<&'a WeightCache>,
}

#[cfg(feature = "sycl")]
impl<'a> LayerLoader<'a> {
    pub(super) fn new(i: usize, gguf: &'a GgufFile, cache: Option<&'a WeightCache>) -> Self {
        Self { prefix: format!("blk.{i}"), gguf, cache }
    }
    /// Load an F32 tensor.
    pub(super) fn load_f32(&self, file: &mut File, arena: &mut DeviceArena, rel: &str)
        -> Result<DeviceView<f32>, anyhow::Error>
    {
        let full = format!("{}.{}", self.prefix, rel);
        load_f32_into_arena(&full, self.gguf, file, arena, self.cache)
    }
    /// `load_f32` that also returns the uploaded host vector (WP21 readback check).
    fn load_f32_keep(&self, file: &mut File, arena: &mut DeviceArena, rel: &str)
        -> Result<(DeviceView<f32>, Vec<f32>), anyhow::Error>
    {
        let full = format!("{}.{}", self.prefix, rel);
        load_f32_into_arena_keep(&full, self.gguf, file, arena, self.cache)
    }
    /// Get a tensor's dtype without loading — used by the streaming path
    /// which tracks dtypes for expert tensors that live in an ExpertCache.
    fn has(&self, rel: &str) -> bool {
        self.gguf.tensor_map.contains_key(&format!("{}.{}", self.prefix, rel))
    }
    fn dtype_of(&self, rel: &str) -> u32 {
        let full = format!("{}.{}", self.prefix, rel);
        tensor_dtype(self.gguf, &full)
    }
    /// Load a quantized tensor, routing by dtype:
    ///   Q4_0/Q8_0      → `soa_arena` (dropped after SOA conversion)
    ///   Q4_K/Q5_K/Q6_K → `kq_arena`  (dropped after KQuantSoa conversion)
    ///   other          → `arena`     (permanent)
    /// Returns the view + dtype.
    pub(super) fn load_quant_split(&self, file: &mut File, arena: &mut DeviceArena,
                        soa_arena: &mut DeviceArena, kq_arena: &mut DeviceArena,
                        rel: &str)
        -> Result<(DeviceView<u8>, u32), anyhow::Error>
    {
        let full = format!("{}.{}", self.prefix, rel);
        let dtype = tensor_dtype(self.gguf, &full);
        let target = if dtype == 2 || dtype == 8 {
            soa_arena
        } else if dtype == 12 || dtype == 13 || dtype == 14 {
            kq_arena
        } else {
            arena
        };
        let view = load_tensor_into_arena(&full, self.gguf, file, target, self.cache)?;
        Ok((view, dtype))
    }
    /// Load a u8-backed tensor, routing by dtype (see `load_quant_split`).
    fn load_u8_split(&self, file: &mut File, arena: &mut DeviceArena,
                     soa_arena: &mut DeviceArena, kq_arena: &mut DeviceArena,
                     rel: &str)
        -> Result<DeviceView<u8>, anyhow::Error>
    {
        let full = format!("{}.{}", self.prefix, rel);
        let dtype = tensor_dtype(self.gguf, &full);
        let target = if dtype == 2 || dtype == 8 {
            soa_arena
        } else if dtype == 12 || dtype == 13 || dtype == 14 {
            kq_arena
        } else {
            arena
        };
        load_tensor_into_arena(&full, self.gguf, file, target, self.cache)
    }
}

/// Bytes of `per_layer_token_embd.weight` uploaded to the device during this process's loads (DA-6).
#[cfg(feature = "sycl")]
pub(super) static PLE_DEVICE_BYTES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Counting hook of every name-taking device upload (`load_tensor_into_arena`, `load_f32_into_arena`;
/// `load_raw_role` and the layer role loaders funnel through the first): adds `bytes` when `name` is the PLE table.
#[cfg(feature = "sycl")]
fn count_ple_device_upload(name: &str, bytes: usize) {
    if name == super::arch::qwen4exp_ple::Qwen4ExpPle::TENSOR {
        PLE_DEVICE_BYTES.fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Fill `ple.bytes_device` from the upload counter and print `[mem] ple placement=host bytes_device=<n>`
/// (qwen4exp only; `None` for other archs prints nothing).
#[cfg(feature = "sycl")]
fn report_ple_placement(qwen4exp: &mut Option<super::arch::qwen4exp::Qwen4ExpGlobals>) {
    if let Some(g) = qwen4exp.as_mut() {
        g.ple.bytes_device = PLE_DEVICE_BYTES.load(std::sync::atomic::Ordering::Relaxed);
        eprintln!("[mem] ple placement=host bytes_device={}", g.ple.bytes_device);
        eprintln!("[mem] iq4xs_align misaligned={} total={}",
            IQ4XS_MISALIGNED.load(std::sync::atomic::Ordering::Relaxed),
            IQ4XS_TOTAL.load(std::sync::atomic::Ordering::Relaxed));
    }
}

/// IQ4_XS tensors uploaded by `load_tensor_into_arena` and how many ended up not 8-byte aligned (KD-5).
#[cfg(feature = "sycl")]
pub(super) static IQ4XS_TOTAL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(feature = "sycl")]
pub(super) static IQ4XS_MISALIGNED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Build the decode PLE prefetcher over the mapped table and print `[ple_prefetch] mode=<async|sync> source=<..>`
/// (qwen4exp with a weight cache only). `LAIATH_QWEN4EXP_PLE_PREFETCH=0` keeps the synchronous gather.
#[cfg(feature = "sycl")]
fn attach_ple_prefetch(qwen4exp: &mut Option<super::arch::qwen4exp::Qwen4ExpGlobals>, wc: Option<&WeightCache>) {
    let (Some(g), Some(wc)) = (qwen4exp.as_mut(), wc) else { return };
    let (async_mode, source) = super::arch::qwen4exp_ple::ple_prefetch_mode();
    let table = wc.slice_tensor(&g.ple.info, g.ple.table_bytes());
    // SAFETY: the table is a slice of the WeightCache mmap, which `ModelWeights` drops after `qwen4exp`
    // (field order), i.e. after the prefetcher joined its worker.
    g.ple_prefetch = Some(unsafe {
        super::arch::qwen4exp_ple::PlePrefetcher::new(table.as_ptr(), table.len(), g.ple.row_bytes, async_mode)
    });
    eprintln!("[ple_prefetch] mode={} source={source}", if async_mode { "async" } else { "sync" });
}

/// Helper: read tensor and allocate a view in the arena.
/// If `cache` is Some, reads from the in-memory cache (fast).
/// Otherwise reads from the GGUF file (slow, requires seek + read).
#[cfg(feature = "sycl")]
pub(super) fn load_tensor_into_arena(
    name: &str,
    gguf: &GgufFile,
    file: &mut File,
    arena: &mut DeviceArena,
    cache: Option<&WeightCache>,
) -> Result<DeviceView<u8>, anyhow::Error> {
    use anyhow::Context;

    let idx = *gguf.tensor_map.get(name)
        .with_context(|| format!("tensor not found: {name}"))?;
    let info = &gguf.tensors[idx];
    let byte_size = tensor_byte_size(info);

    // KD-5: the IQ4_XS bf16 staging kernel needs an 8-byte aligned weight pointer; the arena's u8
    // alloc is byte-aligned, so pad the offset first (<= 7 bytes per tensor, inside the arena headroom).
    if info.dtype == 23 {
        let cur = arena.alloc::<u8>(0)?.as_ptr() as usize;
        let pad = (8 - (cur & 7)) & 7;
        if pad > 0 { arena.alloc::<u8>(pad)?; }
    }
    if info.dtype == 143 {
        // C-ALIGN: advance the arena to a 64-B offset before the alloc.
        let pad = ptq1_0_arena_offset(arena.used()) - arena.used();
        if pad > 0 {
            arena.alloc::<u8>(pad)?;
        }
    }
    let view = arena.alloc::<u8>(byte_size)?;
    count_ple_device_upload(name, byte_size);
    if info.dtype == 23 {
        IQ4XS_TOTAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if (view.as_ptr() as usize) & 7 != 0 {
            IQ4XS_MISALIGNED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
    if info.dtype == 143 && (view.as_ptr() as usize) % 4 != 0 {
        anyhow::bail!("ptq1_0 tensor {name} device pointer not 4-byte aligned");
    }

    if let Some(c) = cache {
        // SAFETY: view.as_mut_ptr() points into an arena whose type matches
        // the current platform (malloc_shared on Linux, malloc_device_only on
        // Windows); upload_to selects the correct write path accordingly.
        unsafe { c.upload_to(view.as_mut_ptr(), info, byte_size, arena.is_shared()) };
    } else {
        let mut buf = vec![0u8; byte_size];
        read_tensor_into(gguf, info, file, &mut buf)?;
        view.copy_from_host(&buf)?;
    }

    Ok(view)
}

/// Helper: read F32 tensor and allocate a view in the arena.
#[cfg(feature = "sycl")]
pub(super) fn load_f32_into_arena(
    name: &str,
    gguf: &GgufFile,
    file: &mut File,
    arena: &mut DeviceArena,
    cache: Option<&WeightCache>,
) -> Result<DeviceView<f32>, anyhow::Error> {
    load_f32_into_arena_keep(name, gguf, file, arena, cache).map(|(view, _)| view)
}

/// `load_f32_into_arena` that also returns the host f32 vector it uploaded (WP21 readback check).
#[cfg(feature = "sycl")]
fn load_f32_into_arena_keep(
    name: &str,
    gguf: &GgufFile,
    file: &mut File,
    arena: &mut DeviceArena,
    cache: Option<&WeightCache>,
) -> Result<(DeviceView<f32>, Vec<f32>), anyhow::Error> {
    use anyhow::Context;

    let idx = *gguf.tensor_map.get(name)
        .with_context(|| format!("tensor not found: {name}"))?;
    let info = &gguf.tensors[idx];
    // Accept F32 (dtype 0) directly, or BF16 (dtype 30) widened to F32 on the
    // host. Unsloth Dynamic (UD-*) quants store small/sensitive tensors — most
    // notably the MoE router `ffn_gate_inp.weight` — as BF16 rather than F32.
    // BF16→F32 is exact (the f32 mantissa is a strict superset), so this is a
    // lossless widen, not a downcast.
    const DTYPE_F32: u32 = 0;
    const DTYPE_BF16: u32 = 30;
    assert!(
        info.dtype == DTYPE_F32 || info.dtype == DTYPE_BF16,
        "expected F32 or BF16 for {name}, got {}",
        info.dtype_name()
    );
    let n = info.n_elements as usize;
    let elem_size = if info.dtype == DTYPE_BF16 { 2 } else { 4 };

    let raw: &[u8] = if let Some(c) = cache {
        c.slice_tensor(info, n * elem_size)
    } else {
        // Fallback: read from file into a temporary buffer
        // (handled below since we can't return a borrow from a local)
        &[]
    };

    // Decode `n * elem_size` raw bytes into `n` f32 values, widening BF16.
    let decode = |bytes: &[u8]| -> Vec<f32> {
        if info.dtype == DTYPE_BF16 {
            bytes.chunks_exact(2)
                .map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16))
                .collect()
        } else {
            bytes.chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect()
        }
    };

    let floats: Vec<f32>;
    if !raw.is_empty() {
        // From cache — parse directly.
        floats = decode(raw);
    } else {
        // From file.
        let mut bytes = vec![0u8; n * elem_size];
        read_tensor_into(gguf, info, file, &mut bytes)?;
        floats = decode(&bytes);
    }

    let view = arena.alloc::<f32>(n)?;
    count_ple_device_upload(name, n * 4);
    // Upload decoded floats using the platform write path (CPU memcpy on Linux,
    // GPU queue on Windows), then release the raw mmap range. The raw byte count
    // may differ from the decoded size (BF16 raw = n*2, decoded f32 = n*4).
    // SAFETY: view.as_mut_ptr() is a valid arena pointer for this platform.
    unsafe {
        platform::upload_raw(
            view.as_mut_ptr() as *mut u8,
            std::slice::from_raw_parts(floats.as_ptr() as *const u8, n * 4),
            arena.is_shared(),
        )
    };
    if let Some(c) = cache {
        c.release_mmap_range(info, n * elem_size);
    }
    Ok((view, floats))
}

/// WP21: layers whose `ffn_gate_inp` / `ffn_gate_inp_shexp` pair was checked / failed the
/// contiguity assert or the readback check (qwen4exp only; read by `qwen4exp_moe`).
#[cfg(feature = "sycl")]
static SHEXP_GATE_LAYERS_CHECKED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(feature = "sycl")]
static SHEXP_GATE_LAYERS_FAILED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// `(checked, failed)` layer counts of the shexp-gate router-row layout check.
#[cfg(feature = "sycl")]
pub(crate) fn shexp_gate_layout_counts() -> (usize, usize) {
    use std::sync::atomic::Ordering::Relaxed;
    (SHEXP_GATE_LAYERS_CHECKED.load(Relaxed), SHEXP_GATE_LAYERS_FAILED.load(Relaxed))
}

/// True when `shexp` is row `n_experts` of the router block that starts at `router` (pure pointer math).
#[cfg(feature = "sycl")]
pub(crate) fn shexp_gate_contiguous(router: *const f32, shexp: *const f32, n_experts: usize, hidden: usize) -> bool {
    !router.is_null() && shexp == router.wrapping_add(n_experts * hidden)
}

/// Read back rows 0 and `n_experts - 1` and row `n_experts` (read through the router pointer, i.e. the
/// 513th row) and compare `to_bits` with the host vectors that were uploaded.
#[cfg(feature = "sycl")]
pub(crate) fn shexp_gate_readback_ok(
    router: *const f32, host_router: &[f32], host_shexp: &[f32], n_experts: usize, hidden: usize,
) -> bool {
    if n_experts == 0 || host_router.len() != n_experts * hidden || host_shexp.len() != hidden {
        return false;
    }
    let rows: [(usize, &[f32]); 3] = [
        (0, &host_router[..hidden]),
        (n_experts - 1, &host_router[(n_experts - 1) * hidden..]),
        (n_experts, host_shexp),
    ];
    for (row, want) in rows {
        let mut got = vec![0f32; hidden];
        let rc = laiath_kernels::gpu::raw_memcpy_d2h(
            got.as_mut_ptr() as *mut u8,
            router.wrapping_add(row * hidden) as *const u8,
            hidden * 4,
        );
        if rc != 0 || got.iter().zip(want).any(|(a, b)| a.to_bits() != b.to_bits()) {
            return false;
        }
    }
    true
}

/// Record one layer's check (contiguity assert, then readback) in the process-wide counters.
#[cfg(feature = "sycl")]
fn shexp_gate_record_layer(
    router: &DeviceView<f32>, shexp: &DeviceView<f32>, host_router: &[f32], host_shexp: &[f32],
) {
    use std::sync::atomic::Ordering::Relaxed;
    let hidden = host_shexp.len();
    let n_experts = if hidden == 0 { 0 } else { host_router.len() / hidden };
    let ok = shexp_gate_contiguous(router.as_ptr(), shexp.as_ptr(), n_experts, hidden)
        && shexp_gate_readback_ok(router.as_ptr(), host_router, host_shexp, n_experts, hidden);
    SHEXP_GATE_LAYERS_CHECKED.fetch_add(1, Relaxed);
    if !ok {
        SHEXP_GATE_LAYERS_FAILED.fetch_add(1, Relaxed);
    }
}

/// Extract a human-readable model identifier from GGUF metadata.
/// Prefers `general.name` (e.g. "Qwen3.6 35B A3B"), falls back to `general.architecture`,
/// then to the literal "unknown".
pub fn read_model_name(gguf: &GgufFile) -> String {
    use super::gguf::GgufValue;
    let pick = |key: &str| -> Option<String> {
        match gguf.metadata.get(key) {
            Some(GgufValue::String(s)) if !s.is_empty() => Some(s.clone()),
            _ => None,
        }
    };
    pick("general.name")
        .or_else(|| pick("general.basename"))
        .or_else(|| pick("general.architecture"))
        .unwrap_or_else(|| "unknown".to_string())
}

// `read_model_params` has been replaced by `super::config::ModelConfig::from_gguf`
// which returns a single struct with all numerical / structural parameters.
// See `model/config.rs` for the design rationale.

/// Resolve per-layer head_dim from GGUF metadata.
///
/// For Gemma 4 the FA arm reads `gemma4.attention.key_length` (= 512) and
/// the SWA arm reads `gemma4.attention.key_length_swa` (= 256). Other
/// archs use the single `{arch}.attention.key_length` value (Qwen-style
/// uniform), defaulting to 256.
#[cfg(feature = "sycl")]
fn gguf_head_dim_for_layer(gguf: &GgufFile, lt: LayerType) -> usize {
    use crate::model::config::ModelArch;
    let arch = gguf.get_str("general.architecture").unwrap_or("");
    let k = |k: &str| format!("{arch}.{k}");
    match ModelArch::from_arch_str(arch) {
        ModelArch::Gemma4 => match lt {
            LayerType::SlidingWindow => gguf
                .get_u32(&k("attention.key_length_swa"))
                .map(|v| v as usize)
                .unwrap_or(256),
            LayerType::FullAttention => gguf
                .get_u32(&k("attention.key_length"))
                .map(|v| v as usize)
                .unwrap_or(512),
            LayerType::Gdn => 256, // not expected for gemma4
        },
        // Inkling-2: all layers key_length 128 (global and SWA alike). The key is required at
        // inkling2_loop/config.rs:121 (config load fails without it), so this default is
        // unreachable for a loaded model; this fn returns usize, not Result.
        ModelArch::Inkling2Loop => gguf
            .get_u32(&k("attention.key_length"))
            .map(|v| v as usize)
            .unwrap_or(128),
        // Muse-Glimmer: all layers key_length 128 (global and sliding alike).
        ModelArch::MuseGlimmer => gguf
            .get_u32(&k("attention.key_length"))
            .map(|v| v as usize)
            .unwrap_or(128),
        ModelArch::Qwen35Moe
        | ModelArch::Qwen35Dense
        | ModelArch::MiniCpm5
        | ModelArch::Qwen4Exp
        // Unreachable: `from_arch_str` never yields `Qwen4Moe` (plan.md §20 L2-3);
        // arm is compile-forced only.
        | ModelArch::Qwen4Moe
        | ModelArch::Llama
        | ModelArch::Other => gguf
            .get_u32(&k("attention.key_length"))
            .map(|v| v as usize)
            .unwrap_or(256),
    }
}

/// Resolve per-layer num_kv_heads from GGUF metadata.
///
/// Gemma 4 ships a per-layer ARRAY (e.g. [8,8,8,8,8,2,...]) — read the
/// SWA-arm value (8) for SlidingWindow layers and the FA-arm value (2)
/// for FullAttention layers. Other archs ship a scalar.
#[cfg(feature = "sycl")]
fn gguf_n_kv_heads_for_layer(gguf: &GgufFile, lt: LayerType) -> usize {
    let arch = gguf.get_str("general.architecture").unwrap_or("");
    let k = |k: &str| format!("{arch}.{k}");
    let key = k("attention.head_count_kv");
    match gguf.metadata.get(&key) {
        Some(crate::model::gguf::GgufValue::Array(arr)) if !arr.is_empty() => {
            // Find the first element matching our layer type.
            let pat: Vec<bool> = gguf
                .metadata
                .get(&k("attention.sliding_window_pattern"))
                .and_then(|v| v.as_bool_array())
                .unwrap_or_default();
            for (idx, val) in arr.iter().enumerate() {
                let elt_swa = pat.get(idx).copied().unwrap_or(false);
                let matches = match lt {
                    LayerType::SlidingWindow => elt_swa,
                    LayerType::FullAttention => !elt_swa,
                    LayerType::Gdn => true,
                };
                if matches {
                    if let Some(v) = val.as_u32() {
                        return v as usize;
                    }
                }
            }
            // Fallback: first element.
            arr[0].as_u32().unwrap_or(0) as usize
        }
        _ => gguf.get_u32(&key).unwrap_or(0) as usize,
    }
}

/// Global tensor name that stands in for `output_norm.weight`: qwen4exp has no
/// `output_norm`, its final norm is `output_hc_norm.weight` (D3).
#[cfg(feature = "sycl")]
fn output_norm_name(gguf: &GgufFile) -> &'static str {
    if is_qwen4exp(gguf) {
        super::arch::qwen4exp::QWEN4EXP_OUTPUT_NORM
    } else if super::weights_qwen4moe::is_qwen4moe(gguf) {
        super::arch::qwen4moe::OUTPUT_NORM
    } else {
        "output_norm.weight"
    }
}

/// Per-layer (pre-mixer, pre-FFN) norm tensor names of the Qwen-shaped layer loader; the
/// qwen4exp hc norms replace `attn_norm` / `post_attention_norm` (D3).
#[cfg(feature = "sycl")]
fn qwen_layer_norm_roles(gguf: &GgufFile) -> (&'static str, &'static str) {
    if is_qwen4exp(gguf) {
        ("hc_attn_norm.weight", "hc_ffn_norm.weight")
    } else if super::weights_qwen4moe::is_qwen4moe(gguf) {
        super::arch::qwen4moe::LAYER_NORM_ROLES
    } else {
        ("attn_norm.weight", pre_ffn_norm_name(gguf))
    }
}

/// Collect tensor names for a given layer.
///
/// ADR-007 §4.4: `Qwen35Dense` (GGUF `general.architecture == "qwen35"`)
/// has no MoE tensors at all (no `ffn_gate_inp` / `*_exps` / `*_shexp`) —
/// its FFN is a single dense `ffn_{gate,up,down}.weight` trio per layer.
/// This is the single source of truth for `estimate_layer_bytes` /
/// `split_arena_sizes` arena sizing, so the dense branch must emit exactly
/// (and only) the tensors `load_layer_body`'s dense arm actually loads.
/// Whether layer `i` has a dense FFN (`ffn_{gate,up,down}.weight`) instead of
/// MoE tensors: every layer of a Qwen35Dense GGUF, and the first
/// `{arch}.leading_dense_block_count` blocks of a MiniCPM5 GGUF (block 0).
#[cfg(feature = "sycl")]
fn layer_is_dense(gguf: &GgufFile, i: usize) -> bool {
    let arch = gguf.get_str("general.architecture").unwrap_or("");
    match crate::model::config::ModelArch::from_arch_str(arch) {
        crate::model::config::ModelArch::Qwen35Dense => true,
        crate::model::config::ModelArch::MiniCpm5 => {
            let lead = gguf
                .get_u32(&format!("{arch}.leading_dense_block_count"))
                .map(|v| v as usize)
                .unwrap_or(0);
            i < lead
        }
        // qwen4exp is MoE on every layer (like its peer qwen35moe).
        crate::model::config::ModelArch::Qwen4Exp => false,
        _ => false,
    }
}

/// Per-layer pre-FFN norm tensor: Qwen names it `post_attention_norm`,
/// MiniCPM5 names it `ffn_norm` (same role, loaded into `post_attention_norm`).
#[cfg(feature = "sycl")]
fn pre_ffn_norm_name(gguf: &GgufFile) -> &'static str {
    let arch = gguf.get_str("general.architecture").unwrap_or("");
    match crate::model::config::ModelArch::from_arch_str(arch) {
        crate::model::config::ModelArch::MiniCpm5 => "ffn_norm.weight",
        _ => "post_attention_norm.weight",
    }
}

#[cfg(feature = "sycl")]
fn layer_tensor_names_qwen(gguf: &GgufFile, i: usize, layer_type: LayerType) -> Vec<String> {
    let prefix = format!("blk.{i}");
    let arch = gguf.get_str("general.architecture").unwrap_or("");
    let is_qwen35_dense = matches!(
        crate::model::config::ModelArch::from_arch_str(arch),
        crate::model::config::ModelArch::Qwen35Dense
    );
    let is_dense = layer_is_dense(gguf, i);
    // config.rs's `ModelConfig::from_gguf` gates the MoE-placeholder-vs-real
    // `MoeConfig` decision on `arch == Qwen35Dense && moe.is_none()` — i.e. a
    // "qwen35"-arch GGUF that ALSO carries `expert_count` gets a real
    // `MoeConfig` there. If this function's dense/MoE tensor-name branch
    // disagreed (arch string alone), the dense list would be emitted while
    // config.rs believes the model has real MoE tensors, and
    // `sum_tensor_bytes` silently skips the missing names — arenas mis-size
    // with no error surfaced. Fail loudly at load time instead.
    assert!(
        !(is_qwen35_dense && gguf.metadata.contains_key(&format!("{arch}.expert_count"))),
        "arch \"{arch}\" resolves to Qwen35Dense (dense tensor-name list) but \
         GGUF also declares `{arch}.expert_count` — ambiguous dense-vs-MoE \
         model, refusing to guess the tensor layout",
    );
    if crate::model::config::ModelArch::from_arch_str(arch) == crate::model::config::ModelArch::Llama {
        return super::weights_llama::llama_layer_tensor_names(i);
    }
    if crate::model::config::ModelArch::from_arch_str(arch) == crate::model::config::ModelArch::MuseGlimmer {
        return super::weights_muse_glimmer::muse_glimmer_layer_tensor_names(i);
    }
    if super::weights_qwen4moe::is_qwen4moe(gguf) {
        return super::weights_qwen4moe::layer_tensor_names(gguf, i, layer_type);
    }
    // qwen4exp: the hc norms replace attn_norm / post_attention_norm (D3).
    let (n_attn, n_post) = qwen_layer_norm_roles(gguf);
    let mut names: Vec<String> = vec![
        format!("{prefix}.{n_attn}"),
        format!("{prefix}.{n_post}"),
    ];
    if is_dense {
        names.extend([
            format!("{prefix}.ffn_gate.weight"),
            format!("{prefix}.ffn_up.weight"),
            format!("{prefix}.ffn_down.weight"),
        ]);
    } else {
        names.extend([
            format!("{prefix}.ffn_gate_inp.weight"),
            format!("{prefix}.ffn_gate_exps.weight"),
            format!("{prefix}.ffn_up_exps.weight"),
            format!("{prefix}.ffn_down_exps.weight"),
            format!("{prefix}.ffn_gate_shexp.weight"),
            format!("{prefix}.ffn_up_shexp.weight"),
            format!("{prefix}.ffn_down_shexp.weight"),
            format!("{prefix}.ffn_gate_inp_shexp.weight"),
        ]);
    }
    match layer_type {
        LayerType::Gdn => {
            names.extend([
                format!("{prefix}.attn_qkv.weight"),
                format!("{prefix}.attn_gate.weight"),
                format!("{prefix}.ssm_alpha.weight"),
                format!("{prefix}.ssm_beta.weight"),
                format!("{prefix}.ssm_a"),
                format!("{prefix}.ssm_dt.bias"),
                format!("{prefix}.ssm_conv1d.weight"),
                format!("{prefix}.ssm_norm.weight"),
                format!("{prefix}.ssm_out.weight"),
            ]);
        }
        LayerType::FullAttention | LayerType::SlidingWindow => {
            names.extend([
                format!("{prefix}.attn_q.weight"),
                format!("{prefix}.attn_k.weight"),
                format!("{prefix}.attn_v.weight"),
                format!("{prefix}.attn_output.weight"),
                format!("{prefix}.attn_q_norm.weight"),
                format!("{prefix}.attn_k_norm.weight"),
                // MiniCPM5 output gate (absent tensors are skipped by the size sums).
                format!("{prefix}.attn_gate.weight"),
            ]);
        }
    }
    // qwen4exp extra tensors (C-Q4W): sized into the permanent arena (`load_qwen4exp_layer`).
    if arch == "qwen4exp" {
        for hc in ["hc_attn", "hc_ffn"] {
            for r in ["down", "up", "inject"] {
                names.push(format!("{prefix}.{hc}_{r}.weight"));
            }
        }
        if matches!(layer_type, LayerType::FullAttention | LayerType::SlidingWindow) {
            for r in ["q_proj", "k_proj", "q_norm", "k_norm"] {
                names.push(format!("{prefix}.indexer.{r}.weight"));
            }
        }
        if i == super::arch::qwen4exp::QWEN4EXP_PLE_LAYER {
            for r in ["key", "value", "conv1d", "norm_key", "norm_query", "norm_conv"] {
                names.push(format!("{prefix}.ple_{r}.weight"));
            }
        }
    }
    names
}

/// Collect tensor names for a Gemma 4 layer.
///
/// Different from `layer_tensor_names_qwen` because Gemma layers have:
/// - 5 extra norm tensors (ffn_norm, post_ffw_norm{,1,2}, pre_ffw_norm_2)
/// - 1 fused gate+up routed-experts tensor (`ffn_gate_up_exps.weight`),
///   not separate `ffn_gate_exps` + `ffn_up_exps`
/// - Per-expert F32 down scale (`ffn_down_exps.scale`)
/// - Per-dim router scale (`ffn_gate_inp.scale`)
/// - Per-layer learned scalar (`layer_output_scale.weight`)
/// - Always-on dense MLP (`ffn_gate`/`ffn_up`/`ffn_down`)
/// - NO shared-expert tensors (Gemma's "shared" is the dense MLP, separate)
///
/// `has_attn_v` controls whether `attn_v.weight` is included — FA layers
/// in 26B-A4B (5/11/17/23/29) don't ship attn_v (K=V folded).
#[cfg(feature = "sycl")]
fn layer_tensor_names_gemma4(i: usize, has_attn_v: bool) -> Vec<String> {
    let prefix = format!("blk.{i}");
    let mut names: Vec<String> = vec![
        // Norms (8 total — 7 on residual hidden + 1 each on Q/K per-head).
        format!("{prefix}.attn_norm.weight"),
        format!("{prefix}.post_attention_norm.weight"),
        format!("{prefix}.attn_q_norm.weight"),
        format!("{prefix}.attn_k_norm.weight"),
        format!("{prefix}.ffn_norm.weight"),
        format!("{prefix}.post_ffw_norm.weight"),
        format!("{prefix}.post_ffw_norm_1.weight"),
        format!("{prefix}.pre_ffw_norm_2.weight"),
        format!("{prefix}.post_ffw_norm_2.weight"),
        // Per-layer scalar (single F32 element).
        format!("{prefix}.layer_output_scale.weight"),
        // Attention.
        format!("{prefix}.attn_q.weight"),
        format!("{prefix}.attn_k.weight"),
        format!("{prefix}.attn_output.weight"),
        // Always-on dense MLP.
        format!("{prefix}.ffn_gate.weight"),
        format!("{prefix}.ffn_up.weight"),
        format!("{prefix}.ffn_down.weight"),
        // Router — F32 proj + F32 per-dim scale.
        format!("{prefix}.ffn_gate_inp.weight"),
        format!("{prefix}.ffn_gate_inp.scale"),
        // Routed experts — fused gate+up (Q4_K) + down (Q5_1/Q8_0) + per-expert scale.
        format!("{prefix}.ffn_gate_up_exps.weight"),
        format!("{prefix}.ffn_down_exps.weight"),
        format!("{prefix}.ffn_down_exps.scale"),
    ];
    if has_attn_v {
        names.push(format!("{prefix}.attn_v.weight"));
    } else {
        // K=V folded: loader will read attn_k.weight a SECOND time into the
        // V slot. List it twice so arena sizing accounts for both copies.
        names.push(format!("{prefix}.attn_k.weight"));
    }
    names
}

/// The single list of tensors a layer consists of, plus the decision whether
/// the routed-expert tensors (`ffn_{gate,up,down}_exps`) should be loaded into
/// the arena or left as empty views (because they will be served from an
/// ExpertCache at inference time). Previously this logic was copy-pasted three
/// times — once for each of `load_layer_impl` / `load_layer_streaming_impl` /
/// `load_layer_streaming_into_arena` — so adding a tensor meant editing three
/// functions and any drift would silently diverge. Now the three entry points
/// just manage arena ownership; the actual sequence of tensor loads lives here.
///
/// Default (non-int4-pure): all tensors go into `arena`.

/// SOA-path variant: Q4_0/Q8_0 tensors are routed to `soa_arena` (freed after
/// SOA conversion), while permanent (F32/Q4_K/Q6_K) tensors go to `arena`.
#[cfg(feature = "sycl")]
fn load_layer_body(
    ld: &LayerLoader,
    file: &mut File,
    arena: &mut DeviceArena,
    soa_arena: &mut DeviceArena,
    kq_arena: &mut DeviceArena,
    layer_type: LayerType,
    skip_routed_experts: bool,
    is_dense: bool,
) -> Result<(DeviceView<f32>, DeviceView<f32>, MoeWeights, Option<GdnWeights>, Option<FaWeights>, Option<DenseMlpWeights>),
             anyhow::Error> {
    let (n_attn, n_post) = qwen_layer_norm_roles(ld.gguf);
    let attn_norm = ld.load_f32(file, arena, n_attn)?;
    let post_attn_norm = ld.load_f32(file, arena, n_post)?;

    // ADR-007 §4.4: Qwen35Dense ships no MoE tensors at all (no
    // `ffn_gate_inp` / `*_exps` / `*_shexp` in the GGUF). Skip the MoE loads
    // entirely — the empty-view shape here mirrors the proven
    // `skip_routed_experts` pattern above (empty `DeviceView`s, dtype 0) —
    // and populate `dense_mlp` from the plain `ffn_{gate,up,down}.weight`
    // trio instead, routed through the same K-quant-aware `load_quant_split`
    // used everywhere else so Q4_K/Q4_K/Q6_K land in `kq_arena`.
    let dense_mlp = if is_dense {
        let (gate_dense, gate_dense_dtype) = ld.load_quant_split(file, arena, soa_arena, kq_arena, "ffn_gate.weight")?;
        let (up_dense,   up_dense_dtype)   = ld.load_quant_split(file, arena, soa_arena, kq_arena, "ffn_up.weight")?;
        let (down_dense, down_dense_dtype) = ld.load_quant_split(file, arena, soa_arena, kq_arena, "ffn_down.weight")?;
        Some(DenseMlpWeights {
            gate: gate_dense, gate_dtype: gate_dense_dtype,
            up:   up_dense,   up_dtype:   up_dense_dtype,
            down: down_dense, down_dtype: down_dense_dtype,
            gate_soa: None, up_soa: None, down_soa: None,
            _soa_arenas: Vec::new(),
            gate_kq_soa: None, up_kq_soa: None, down_kq_soa: None,
            _kq_soa_arenas: Vec::new(),
        })
    } else {
        None
    };

    let moe = if is_dense {
        MoeWeights {
            gate_inp: DeviceView::empty(), gate_inp_bf16: None,
            gate_exps: DeviceView::empty(), up_exps: DeviceView::empty(), down_exps: DeviceView::empty(),
            gate_exp_dtype: 0, up_exp_dtype: 0, down_exp_dtype: 0,
            gate_shexp: DeviceView::empty(), up_shexp: DeviceView::empty(), down_shexp: DeviceView::empty(),
            shexp_dtype: 0, up_shexp_dtype: 0, down_shexp_dtype: 0, gate_inp_shexp: DeviceView::empty(),
            gate_shexp_soa: None, up_shexp_soa: None, down_shexp_soa: None,
            _shexp_soa_arenas: Vec::new(),
            gate_shexp_kq_soa: None, up_shexp_kq_soa: None, down_shexp_kq_soa: None,
            _shexp_kq_soa_arenas: Vec::new(),
            gate_exps_soa: None, up_exps_soa: None, down_exps_soa: None,
            _exps_soa_arenas: Vec::new(),
            gate_exps_q4k_soa: None, up_exps_q4k_soa: None,
            down_exps_q4k_soa: None, down_exps_q6k_soa: None,
            gate_exps_q5k_soa: None, up_exps_q5k_soa: None,
            down_exps_q5k_soa: None,
            down_exps_q8_0_soa: None,
            gate_up_exps_q4k_soa: None,
            down_exps_q5_1_soa: None,
            down_exps_per_expert_scale: None,
            exp_probs_b: None,
        }
    } else {
        // WP21 (qwen4exp only): load `ffn_gate_inp_shexp` right after `ffn_gate_inp` so the two f32
        // arena allocations are contiguous (bump pointer, 4-byte align): row n_experts of the router
        // block is the shared-expert gate. Other archs keep today's order.
        let (gate_inp, early_shexp_gate) = if is_qwen4exp(ld.gguf) {
            let (gi, gi_h) = ld.load_f32_keep(file, arena, "ffn_gate_inp.weight")?;
            let (gs, gs_h) = ld.load_f32_keep(file, arena, "ffn_gate_inp_shexp.weight")?;
            shexp_gate_record_layer(&gi, &gs, &gi_h, &gs_h);
            (gi, Some(gs))
        } else {
            (ld.load_f32(file, arena, "ffn_gate_inp.weight")?, None)
        };
        // MiniCPM5 ships a per-layer selection bias and no shared-expert gate.
        let exp_probs_b = if ld.has("exp_probs_b.bias") {
            Some(ld.load_f32(file, arena, "exp_probs_b.bias")?)
        } else {
            None
        };
        let gate_exp_dtype = ld.dtype_of("ffn_gate_exps.weight");
        let up_exp_dtype = ld.dtype_of("ffn_up_exps.weight");
        let (gate_exps, up_exps, down_exps, down_exp_dtype) = if skip_routed_experts {
            (DeviceView::empty(), DeviceView::empty(), DeviceView::empty(),
             ld.dtype_of("ffn_down_exps.weight"))
        } else {
            let gate = ld.load_u8_split(file, arena, soa_arena, kq_arena, "ffn_gate_exps.weight")?;
            let up = ld.load_u8_split(file, arena, soa_arena, kq_arena, "ffn_up_exps.weight")?;
            let (down, dt) = ld.load_quant_split(file, arena, soa_arena, kq_arena, "ffn_down_exps.weight")?;
            (gate, up, down, dt)
        };
        let (gate_shexp, shexp_dtype) = ld.load_quant_split(file, arena, soa_arena, kq_arena, "ffn_gate_shexp.weight")?;
        let up_shexp_dtype = ld.dtype_of("ffn_up_shexp.weight");
        let up_shexp = ld.load_u8_split(file, arena, soa_arena, kq_arena, "ffn_up_shexp.weight")?;
        let down_shexp_dtype = ld.dtype_of("ffn_down_shexp.weight");
        let down_shexp = ld.load_u8_split(file, arena, soa_arena, kq_arena, "ffn_down_shexp.weight")?;
        let gate_inp_shexp = match early_shexp_gate {
            Some(v) => v,
            None => {
                if ld.has("ffn_gate_inp_shexp.weight") {
                    ld.load_f32(file, arena, "ffn_gate_inp_shexp.weight")?
                } else {
                    DeviceView::empty()
                }
            }
        };

        MoeWeights {
            gate_inp, gate_inp_bf16: None,
            gate_exps, up_exps, down_exps,
            gate_exp_dtype, up_exp_dtype, down_exp_dtype,
            gate_shexp, up_shexp, down_shexp, shexp_dtype, up_shexp_dtype, down_shexp_dtype, gate_inp_shexp,
            gate_shexp_soa: None, up_shexp_soa: None, down_shexp_soa: None,
            _shexp_soa_arenas: Vec::new(),
            gate_shexp_kq_soa: None, up_shexp_kq_soa: None, down_shexp_kq_soa: None,
            _shexp_kq_soa_arenas: Vec::new(),
            gate_exps_soa: None, up_exps_soa: None, down_exps_soa: None,
            _exps_soa_arenas: Vec::new(),
            gate_exps_q4k_soa: None, up_exps_q4k_soa: None,
            down_exps_q4k_soa: None, down_exps_q6k_soa: None,
            gate_exps_q5k_soa: None, up_exps_q5k_soa: None,
            down_exps_q5k_soa: None,
            down_exps_q8_0_soa: None,
            // Gemma 4 fields default to None on the Qwen path; the Gemma loader
            // body populates them.
            gate_up_exps_q4k_soa: None,
            down_exps_q5_1_soa: None,
            down_exps_per_expert_scale: None,
            exp_probs_b,
        }
    };

    let (gdn, fa) = match layer_type {
        LayerType::Gdn => {
            let ((attn_qkv, attn_qkv_dtype), (attn_gate, attn_gate_dtype),
                 (ssm_alpha, ssm_alpha_dtype), (ssm_beta, ssm_beta_dtype)) =
                if super::weights_qwen4moe::is_qwen4moe(ld.gguf) {
                    // Qwen4-35B-A3B fused roles: row-range byte slices, no reorder.
                    let [qkv, gate, alpha, beta] =
                        super::weights_qwen4moe::load_gdn_fused(ld, file, arena, soa_arena, kq_arena)?;
                    (qkv, gate, alpha, beta)
                } else {
                    (
                        ld.load_quant_split(file, arena, soa_arena, kq_arena, "attn_qkv.weight")?,
                        ld.load_quant_split(file, arena, soa_arena, kq_arena, "attn_gate.weight")?,
                        ld.load_quant_split(file, arena, soa_arena, kq_arena, "ssm_alpha.weight")?,
                        ld.load_quant_split(file, arena, soa_arena, kq_arena, "ssm_beta.weight")?,
                    )
                };
            let (ssm_out,   ssm_out_dtype)   = ld.load_quant_split(file, arena, soa_arena, kq_arena, "ssm_out.weight")?;
            let ssm_a       = ld.load_f32(file, arena, "ssm_a")?;
            let ssm_dt_bias = ld.load_f32(file, arena, "ssm_dt.bias")?;
            let ssm_conv1d  = ld.load_f32(file, arena, "ssm_conv1d.weight")?;
            let ssm_norm    = ld.load_f32(file, arena, "ssm_norm.weight")?;
            (Some(GdnWeights {
                attn_qkv, attn_qkv_dtype,
                attn_gate, attn_gate_dtype,
                ssm_alpha, ssm_alpha_dtype,
                ssm_beta, ssm_beta_dtype,
                ssm_out, ssm_out_dtype,
                ssm_a, ssm_dt_bias, ssm_conv1d, ssm_norm,
                attn_qkv_soa: None, attn_gate_soa: None,
                ssm_alpha_soa: None, ssm_beta_soa: None, ssm_out_soa: None,
                _soa_arenas: Vec::new(),
                attn_qkv_kq_soa: None, attn_gate_kq_soa: None, ssm_out_kq_soa: None,
                ssm_alpha_kq_soa: None, ssm_beta_kq_soa: None,
                _kq_soa_arenas: Vec::new(),
                ssm_alpha_bf16: None, ssm_beta_bf16: None,
                ssm_alphabeta_bf16: None,
            }), None)
        }
        LayerType::FullAttention | LayerType::SlidingWindow => {
            let (attn_q, attn_q_dtype) = ld.load_quant_split(file, arena, soa_arena, kq_arena, "attn_q.weight")?;
            let (attn_k, attn_k_dtype) = ld.load_quant_split(file, arena, soa_arena, kq_arena, "attn_k.weight")?;
            let (attn_v, attn_v_dtype) = ld.load_quant_split(file, arena, soa_arena, kq_arena, "attn_v.weight")?;
            let (attn_output, attn_output_dtype) = ld.load_quant_split(file, arena, soa_arena, kq_arena, "attn_output.weight")?;
            // MiniCPM5 has no QK-norm tensors: leave the views empty.
            let attn_q_norm = if ld.has("attn_q_norm.weight") {
                ld.load_f32(file, arena, "attn_q_norm.weight")?
            } else {
                DeviceView::empty()
            };
            let attn_k_norm = if ld.has("attn_k_norm.weight") {
                ld.load_f32(file, arena, "attn_k_norm.weight")?
            } else {
                DeviceView::empty()
            };
            // MiniCPM5 separate output-gate projection; SOA-converted like attn_q.
            let (attn_gate, attn_gate_dtype) = if ld.has("attn_gate.weight") {
                let (v, dt) = ld.load_quant_split(file, arena, soa_arena, kq_arena, "attn_gate.weight")?;
                (Some(v), dt)
            } else {
                (None, 0)
            };
            (None, Some(FaWeights {
                attn_gate, attn_gate_dtype,
                attn_gate_soa: None, attn_gate_kq_soa: None,
                attn_q, attn_q_dtype,
                attn_k, attn_k_dtype,
                attn_v, attn_v_dtype,
                attn_output, attn_output_dtype,
                attn_q_norm, attn_k_norm,
                attn_q_soa: None, attn_k_soa: None, attn_v_soa: None,
                attn_output_soa: None,
                _soa_arenas: Vec::new(),
                attn_q_kq_soa: None, attn_k_kq_soa: None,
                attn_v_kq_soa: None, attn_output_kq_soa: None,
                _kq_soa_arenas: Vec::new(),
            }))
        }
    };

    Ok((attn_norm, post_attn_norm, moe, gdn, fa, dense_mlp))
}

/// True for `general.architecture == "qwen4exp"`.
#[cfg(feature = "sycl")]
fn is_qwen4exp(gguf: &GgufFile) -> bool {
    use crate::model::config::ModelArch;
    ModelArch::from_gguf(gguf) == ModelArch::Qwen4Exp
}

/// Load a tensor's raw file bytes (BF16 / F16 keep their dtype, no widening) into the permanent arena.
#[cfg(feature = "sycl")]
fn load_raw_role(ld: &LayerLoader, file: &mut File, arena: &mut DeviceArena, rel: &str)
    -> Result<DeviceView<u8>, anyhow::Error>
{
    let full = format!("{}.{}", ld.prefix, rel);
    load_tensor_into_arena(&full, ld.gguf, file, arena, ld.cache)
}

/// F32 norm (file dtype F32; `load_f32_into_arena` only widens BF16) into the permanent arena.
#[cfg(feature = "sycl")]
fn load_norm_role(ld: &LayerLoader, file: &mut File, arena: &mut DeviceArena, rel: &str)
    -> Result<DeviceView<f32>, anyhow::Error>
{
    let full = format!("{}.{}", ld.prefix, rel);
    load_f32_into_arena(&full, ld.gguf, file, arena, ld.cache)
}

/// qwen4exp extra per-layer tensors (plan C-Q4W); `None` for every other arch. Everything lands in the
/// permanent `arena` (sized by `layer_tensor_names_qwen`).
#[cfg(feature = "sycl")]
fn load_qwen4exp_layer(
    ld: &LayerLoader,
    file: &mut File,
    arena: &mut DeviceArena,
    i: usize,
    layer_type: LayerType,
) -> Result<Option<super::arch::qwen4exp::Qwen4ExpLayerWeights>, anyhow::Error> {
    if !is_qwen4exp(ld.gguf) {
        return Ok(None);
    }
    let is_fa = matches!(layer_type, LayerType::FullAttention | LayerType::SlidingWindow);
    let has_ple = i == super::arch::qwen4exp::QWEN4EXP_PLE_LAYER;
    let hc_attn_down = load_raw_role(ld, file, arena, "hc_attn_down.weight")?;
    let hc_attn_up = load_raw_role(ld, file, arena, "hc_attn_up.weight")?;
    let hc_attn_inject = load_raw_role(ld, file, arena, "hc_attn_inject.weight")?;
    let hc_ffn_down = load_raw_role(ld, file, arena, "hc_ffn_down.weight")?;
    let hc_ffn_up = load_raw_role(ld, file, arena, "hc_ffn_up.weight")?;
    let hc_ffn_inject = load_raw_role(ld, file, arena, "hc_ffn_inject.weight")?;
    let (indexer_q_proj, indexer_k_proj, indexer_q_norm, indexer_k_norm) = if is_fa {
        (
            Some(load_raw_role(ld, file, arena, "indexer.q_proj.weight")?),
            Some(load_raw_role(ld, file, arena, "indexer.k_proj.weight")?),
            Some(load_norm_role(ld, file, arena, "indexer.q_norm.weight")?),
            Some(load_norm_role(ld, file, arena, "indexer.k_norm.weight")?),
        )
    } else {
        (None, None, None, None)
    };
    let (ple_key, ple_value, ple_conv1d, ple_norm_key, ple_norm_query, ple_norm_conv) = if has_ple {
        (
            Some(load_raw_role(ld, file, arena, "ple_key.weight")?),
            Some(load_raw_role(ld, file, arena, "ple_value.weight")?),
            Some(load_raw_role(ld, file, arena, "ple_conv1d.weight")?),
            Some(load_norm_role(ld, file, arena, "ple_norm_key.weight")?),
            Some(load_norm_role(ld, file, arena, "ple_norm_query.weight")?),
            Some(load_norm_role(ld, file, arena, "ple_norm_conv.weight")?),
        )
    } else {
        (None, None, None, None, None, None)
    };
    Ok(Some(super::arch::qwen4exp::Qwen4ExpLayerWeights {
        hc_attn_down, hc_attn_up, hc_attn_inject,
        hc_ffn_down, hc_ffn_up, hc_ffn_inject,
        indexer_q_proj, indexer_k_proj, indexer_q_norm, indexer_k_norm,
        ple_key, ple_value, ple_conv1d, ple_norm_key, ple_norm_query, ple_norm_conv,
    }))
}

/// Global tensor names the `_global_arena` must hold: the output norm, plus `output_hc_{down,up}` on qwen4exp.
#[cfg(feature = "sycl")]
fn global_arena_names(gguf: &GgufFile) -> Vec<String> {
    let mut names: Vec<String> = vec![output_norm_name(gguf).into()];
    if is_qwen4exp(gguf) {
        names.push("output_hc_down.weight".into());
        names.push("output_hc_up.weight".into());
    }
    names
}

/// qwen4exp globals: `output_hc_{down,up}` into `global_arena`, the PLE params and the host-only PLE table
/// handle (no device allocation, DA-6). `None` for other archs. The `[mem] ple placement=...` line is
/// printed by `report_ple_placement` after the full weight load.
#[cfg(feature = "sycl")]
fn load_qwen4exp_globals(
    gguf: &GgufFile,
    file: &mut File,
    global_arena: &mut DeviceArena,
) -> Result<Option<super::arch::qwen4exp::Qwen4ExpGlobals>, anyhow::Error> {
    if !is_qwen4exp(gguf) {
        return Ok(None);
    }
    let output_hc_down = load_tensor_into_arena("output_hc_down.weight", gguf, file, global_arena, None)?;
    let output_hc_up = load_tensor_into_arena("output_hc_up.weight", gguf, file, global_arena, None)?;
    let ple_params = super::arch::qwen4exp_ple::PleParams::from_meta(gguf).map_err(|e| anyhow::anyhow!(e))?;
    let ple = super::arch::qwen4exp_ple::Qwen4ExpPle::from_gguf(gguf).map_err(|e| anyhow::anyhow!(e))?;
    Ok(Some(super::arch::qwen4exp::Qwen4ExpGlobals { output_hc_down, output_hc_up, ple_params, ple, ple_prefetch: None, mtp: None }))
}

/// Bundled output of the Gemma 4 layer-load body. Larger than the
/// Qwen-shaped (attn_norm, post_attn_norm, moe, gdn, fa) tuple because
/// Gemma layers carry 5 extra norms, a per-layer scalar, an always-on
/// dense MLP, and a router with its own preprocessing scale.
#[cfg(feature = "sycl")]
pub(crate) struct Gemma4LayerLoadOut {
    pub attn_norm: DeviceView<f32>,
    pub post_attention_norm: DeviceView<f32>,
    pub ffn_norm: DeviceView<f32>,
    pub post_ffw_norm_1: DeviceView<f32>,
    pub pre_ffw_norm_2: DeviceView<f32>,
    pub post_ffw_norm_2: DeviceView<f32>,
    pub post_ffw_norm: DeviceView<f32>,
    pub layer_scalar: f32,
    pub fa: FaWeights,
    pub moe: MoeWeights,
    pub mlp: DenseMlpWeights,
    pub router: Gemma4RouterWeights,
}

/// Gemma 4 layer load body. See `Gemma4LayerLoadOut` for the bundled
/// return values. Reads tensors per-layer and resolves K=V at FA layers
/// (when `attn_v.weight` is missing, populate FaWeights.attn_v from
/// `attn_k` bytes — vLLM's pattern).
///
/// SOA conversion of the Q4_K fused gate+up tensor and the Q5_1 down
/// tensor happens later in `convert_layers_q8_to_soa` (or its Gemma
/// equivalent); this function loads packed AOS bytes only.
#[cfg(feature = "sycl")]
fn load_layer_body_gemma4(
    ld: &LayerLoader,
    file: &mut File,
    arena: &mut DeviceArena,
    soa_arena: &mut DeviceArena,
    kq_arena: &mut DeviceArena,
    layer_type: LayerType,
    skip_routed_experts: bool,
) -> Result<Gemma4LayerLoadOut, anyhow::Error> {
    use anyhow::Context;

    // Norms (all F32, all permanent in `arena`).
    let attn_norm           = ld.load_f32(file, arena, "attn_norm.weight")?;
    let post_attention_norm = ld.load_f32(file, arena, "post_attention_norm.weight")?;
    let ffn_norm            = ld.load_f32(file, arena, "ffn_norm.weight")?;
    let post_ffw_norm_1     = ld.load_f32(file, arena, "post_ffw_norm_1.weight")?;
    let pre_ffw_norm_2      = ld.load_f32(file, arena, "pre_ffw_norm_2.weight")?;
    let post_ffw_norm_2     = ld.load_f32(file, arena, "post_ffw_norm_2.weight")?;
    let post_ffw_norm       = ld.load_f32(file, arena, "post_ffw_norm.weight")?;

    // Per-layer learned scalar — single F32 element.
    let layer_scalar = {
        let name = format!("{}.layer_output_scale.weight", ld.prefix);
        let bytes = read_tensor_bytes_via_loader(ld, file, &name)?;
        anyhow::ensure!(bytes.len() == 4,
            "layer_output_scale.weight: expected 4 bytes (f32), got {}", bytes.len());
        f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
    };

    // ----- Attention -----
    // Gemma's Q has no fused gate (shape [hidden, n_q*head_dim]); the
    // existing FaWeights struct carries it as `attn_q` (the loader doesn't
    // care about the gate-vs-no-gate semantics — that lives in the
    // forward path's `gemma4_attn_forward_with_idx`).
    let (attn_q,      attn_q_dtype)      = ld.load_quant_split(file, arena, soa_arena, kq_arena, "attn_q.weight")?;
    let (attn_k,      attn_k_dtype)      = ld.load_quant_split(file, arena, soa_arena, kq_arena, "attn_k.weight")?;
    let (attn_output, attn_output_dtype) = ld.load_quant_split(file, arena, soa_arena, kq_arena, "attn_output.weight")?;
    let attn_q_norm = ld.load_f32(file, arena, "attn_q_norm.weight")?;
    let attn_k_norm = ld.load_f32(file, arena, "attn_k_norm.weight")?;

    // K=V handling. FA layers in 26B-A4B's GGUF (5,11,17,23,29) ship
    // attn_k.weight ONLY — no attn_v.weight. SWA layers ship both.
    // When attn_v is absent, populate FaWeights.attn_v from a SECOND read
    // of attn_k.weight's bytes (loader-side double-load, no aliasing trick
    // — the forward path stays uniform across K=V and standard layers).
    let attn_v_name = format!("{}.attn_v.weight", ld.prefix);
    let has_attn_v = ld.gguf.tensor_map.contains_key(&attn_v_name);
    let (attn_v, attn_v_dtype) = if has_attn_v {
        ld.load_quant_split(file, arena, soa_arena, kq_arena, "attn_v.weight")?
    } else {
        // K=V layer — load attn_k bytes a second time into the V slot.
        let v = ld.load_quant_split(file, arena, soa_arena, kq_arena, "attn_k.weight")
            .context("k_eq_v: failed to re-load attn_k for V slot")?;
        v
    };

    let fa = FaWeights {
        attn_q, attn_q_dtype,
        attn_k, attn_k_dtype,
        attn_v, attn_v_dtype,
        attn_output, attn_output_dtype,
        attn_q_norm, attn_k_norm,
        attn_q_soa: None, attn_k_soa: None, attn_v_soa: None, attn_output_soa: None,
        _soa_arenas: Vec::new(),
        attn_q_kq_soa: None, attn_k_kq_soa: None,
        attn_v_kq_soa: None, attn_output_kq_soa: None,
        _kq_soa_arenas: Vec::new(),
        attn_gate: None, attn_gate_dtype: 0,
        attn_gate_soa: None, attn_gate_kq_soa: None,
    };

    // ----- Always-on dense MLP -----
    // Q8_0 weights per the GGUF dump.
    let (gate_dense, gate_dense_dtype) = ld.load_quant_split(file, arena, soa_arena, kq_arena, "ffn_gate.weight")?;
    let (up_dense,   up_dense_dtype)   = ld.load_quant_split(file, arena, soa_arena, kq_arena, "ffn_up.weight")?;
    let (down_dense, down_dense_dtype) = ld.load_quant_split(file, arena, soa_arena, kq_arena, "ffn_down.weight")?;
    let mlp = DenseMlpWeights {
        gate: gate_dense, gate_dtype: gate_dense_dtype,
        up:   up_dense,   up_dtype:   up_dense_dtype,
        down: down_dense, down_dtype: down_dense_dtype,
        gate_soa: None, up_soa: None, down_soa: None,
        _soa_arenas: Vec::new(),
        gate_kq_soa: None, up_kq_soa: None, down_kq_soa: None,
        _kq_soa_arenas: Vec::new(),
    };

    // ----- Router -----
    // ffn_gate_inp.weight is F32 [hidden, n_experts]. ffn_gate_inp.scale is
    // F32 [hidden] per-dim scale used in router preprocessing.
    let router_proj = ld.load_f32(file, arena, "ffn_gate_inp.weight")?;
    let router_norm_scale = ld.load_f32(file, arena, "ffn_gate_inp.scale")?;

    // ----- Routed-expert tensors -----
    // Gemma ships gate+up as a SINGLE fused Q4_K tensor `ffn_gate_up_exps.weight`
    // of shape [hidden, 2*moe_intermediate, n_experts]. We load it into
    // MoeWeights.gate_exps for backward-compat with the plumbing; the SOA
    // conversion later splits it into the new `gate_up_exps_q4k_soa` field.
    // SOA-only correction (docs/features/moe-expert-ssd-offload.md): when
    // SSD-offload is on, routed gate-up/down AOS bytes are NEVER read here —
    // the caller sources pre-split SOA bytes from the on-disk store instead.
    // Mirrors the Qwen `skip_routed_experts=true` shape (empty `DeviceView`s,
    // dtype still populated via `ld.dtype_of`).
    let gate_up_exps_dtype = ld.dtype_of("ffn_gate_up_exps.weight");
    let down_exps_name = format!("{}.ffn_down_exps.weight", ld.prefix);
    let down_exps_dtype = tensor_dtype(ld.gguf, &down_exps_name);
    let (gate_up_exps, down_exps) = if skip_routed_experts {
        (DeviceView::empty(), DeviceView::empty())
    } else {
        let gate_up_exps = ld.load_u8_split(file, arena, soa_arena, kq_arena, "ffn_gate_up_exps.weight")?;
        // ffn_down_exps is Q5_1 (most layers) or Q8_0 (layer 29). Both routed
        // through the existing load_quant_split which puts Q8_0 into soa_arena
        // and Q4_K/Q5_K/Q6_K into kq_arena. Q5_1 (dtype=7) falls through to
        // permanent `arena` today; we route it to `soa_arena` since its source
        // bytes are dropped after Q5_1 SOA conversion.
        let down_exps_target = match down_exps_dtype {
            2 | 7 | 8 => &mut *soa_arena,                  // Q4_0, Q5_1, Q8_0 → drop after SOA
            12 | 13 | 14 => &mut *kq_arena,                // K-quants → drop after KQuant SOA
            _ => &mut *arena,
        };
        let down_exps = load_tensor_into_arena(&down_exps_name, ld.gguf, file, down_exps_target, ld.cache)?;
        (gate_up_exps, down_exps)
    };

    // Per-expert F32 down scale.
    let down_exps_per_expert_scale = ld.load_f32(file, arena, "ffn_down_exps.scale")?;

    // The router's proj is logically the same tensor as the existing
    // MoeWeights.gate_inp slot (both are the [hidden, n_experts] F32
    // routing projection). Stash a `clone_view` into MoeWeights.gate_inp
    // so the existing kernel surface that reads `moe.gate_inp` keeps
    // working unchanged on Gemma; the router struct keeps the canonical
    // owning view.
    let router = Gemma4RouterWeights {
        proj: router_proj.borrow_raw(),
        norm_scale: router_norm_scale,
        proj_bf16: None,
    };
    let moe = MoeWeights {
        gate_inp: router_proj,
        gate_inp_bf16: None,
        // Stash the fused gate+up tensor in `gate_exps` for now; convert_layers
        // populates `gate_up_exps_q4k_soa` from it. `up_exps` stays empty (Gemma
        // does not ship a separate up tensor).
        gate_exps: gate_up_exps,
        up_exps: DeviceView::empty(),
        down_exps,
        gate_exp_dtype: gate_up_exps_dtype,
        up_exp_dtype: gate_up_exps_dtype, // mirror — same fused tensor
        down_exp_dtype: down_exps_dtype,
        // Gemma has no shared expert (the always-on MLP is a separate sibling,
        // not folded into MoeWeights). Plug the shared-expert slots with empty
        // views so the existing kernel surface compiles, but the Gemma forward
        // path must NOT call shared-expert kernels.
        gate_shexp: DeviceView::empty(),
        up_shexp: DeviceView::empty(),
        down_shexp: DeviceView::empty(),
        shexp_dtype: 0,
        up_shexp_dtype: 0,
        down_shexp_dtype: 0,
        gate_inp_shexp: DeviceView::<f32>::empty(),
        gate_shexp_soa: None, up_shexp_soa: None, down_shexp_soa: None,
        _shexp_soa_arenas: Vec::new(),
        gate_shexp_kq_soa: None, up_shexp_kq_soa: None, down_shexp_kq_soa: None,
        _shexp_kq_soa_arenas: Vec::new(),
        gate_exps_soa: None, up_exps_soa: None, down_exps_soa: None,
        _exps_soa_arenas: Vec::new(),
        gate_exps_q4k_soa: None, up_exps_q4k_soa: None,
        down_exps_q4k_soa: None, down_exps_q6k_soa: None,
        gate_exps_q5k_soa: None, up_exps_q5k_soa: None,
        down_exps_q5k_soa: None,
        down_exps_q8_0_soa: None,
        gate_up_exps_q4k_soa: None,        // populated post-load by convert_layers
        down_exps_q5_1_soa: None,
        down_exps_per_expert_scale: Some(down_exps_per_expert_scale),
        exp_probs_b: None,
    };

    // layer_type is captured to allow Gemma SWA vs FA paths to diverge in
    // future commits; today it has no effect inside this function.
    let _ = layer_type;

    Ok(Gemma4LayerLoadOut {
        attn_norm,
        post_attention_norm,
        ffn_norm,
        post_ffw_norm_1,
        pre_ffw_norm_2,
        post_ffw_norm_2,
        post_ffw_norm,
        layer_scalar,
        fa,
        moe,
        mlp,
        router,
    })
}

/// Helper: read a tensor's raw bytes via the LayerLoader's cache or file.
/// Used for the per-layer learned scalar (1 f32 element) where allocating
/// a DeviceView would be wasteful.
#[cfg(feature = "sycl")]
pub(super) fn read_tensor_bytes_via_loader(
    ld: &LayerLoader,
    file: &mut File,
    full_name: &str,
) -> Result<Vec<u8>, anyhow::Error> {
    use anyhow::Context;
    let idx = *ld.gguf.tensor_map.get(full_name)
        .with_context(|| format!("tensor not found: {full_name}"))?;
    let info = &ld.gguf.tensors[idx];
    let byte_size = tensor_byte_size(info);
    if let Some(c) = ld.cache {
        Ok(c.slice_tensor(info, byte_size).to_vec())
    } else {
        let mut buf = vec![0u8; byte_size];
        read_tensor_into(ld.gguf, info, file, &mut buf)?;
        Ok(buf)
    }
}

/// Load a single layer's weights into a new arena.
/// If `cache` is provided, reads from CPU memory cache; otherwise from GGUF file.
/// If `shared_file` is provided, reuses it instead of opening a new file handle.
///
/// Default path: single arena for all tensors.

/// SOA-path variant: split arena — permanent tensors go to `arena`, Q4_0/Q8_0 to `soa_arena`.
#[cfg(feature = "sycl")]
/// Per-arch layer-load dispatcher. Preserved as `load_layer_impl` so the
/// `loader_presence.rs` LOADER_PATTERNS invariant continues to match.
/// PR-0 of the peer-arch decompose epic (issue #643) extracted the Qwen
/// body into `load_layer_impl_qwen`; this becomes a 2-arm `match`-style
/// dispatcher in PR-1 once `ModelArch` is the typed enum.
fn load_layer_impl(
    i: usize,
    layer_type: LayerType,
    gguf: &GgufFile,
    gpu: &GpuDevice,
    cache: Option<&WeightCache>,
    shared_file: Option<&mut File>,
    skip_routed_experts: bool,
) -> Result<LayerWeights, anyhow::Error> {
    // A freshly loaded layer's device memory may reuse addresses of a layer
    // freed earlier (on-demand offloaded layers under LAIATH_STREAM_WEIGHTS
    // partial caching). Drop the address-keyed prefill caches so they cannot
    // serve the old layer's data for the new one.
    invalidate_address_keyed_prefill_caches();
    let arch = gguf.get_str("general.architecture").unwrap_or("").to_string();
    match crate::model::config::ModelArch::from_arch_str(&arch) {
        crate::model::config::ModelArch::Gemma4 => {
            load_layer_impl_gemma4(i, layer_type, gguf, gpu, cache, shared_file, skip_routed_experts)
        }
        crate::model::config::ModelArch::Llama => {
            load_layer_impl_llama(i, layer_type, gguf, gpu, cache, shared_file)
        }
        crate::model::config::ModelArch::Inkling2Loop => {
            crate::model::arch::inkling2_loop::weights::load_layer(
                i, layer_type, gguf, gpu, cache, shared_file, skip_routed_experts,
            )
        }
        crate::model::config::ModelArch::MuseGlimmer => {
            load_layer_impl_muse_glimmer(i, layer_type, gguf, gpu, cache, shared_file)
        }
        _ => load_layer_impl_qwen(i, layer_type, gguf, gpu, cache, shared_file, skip_routed_experts),
    }
}

/// Clears every prefill cache keyed by device weight addresses: the oneDNN
/// scale-transpose cache in `prefill_gemm_quant.cpp`, keyed by
/// (scales ptr, N, bpr) and used by the Q8_0/Q4_0 dense prefill GEMMs
/// (m > 64). Freed device memory is reused by later allocations, so an entry
/// keyed by a freed tensor's address would return stale transposed scales for
/// whatever tensor lands there next. Called before any freshly loaded layer is
/// used. The prefill loops' `moe_ssd_enabled()`-gated per-layer clears cover
/// the SSD pool slots, which reuse addresses without loading a new layer.
#[cfg(feature = "sycl")]
fn invalidate_address_keyed_prefill_caches() {
    unsafe { laiath_kernels::onednn::laiath_pgq_clear_scale_cache(); }
}

/// Qwen35Moe-arch layer-load entry point — peer of [`load_layer_impl_gemma4`].
#[cfg(feature = "sycl")]
pub(crate) fn load_layer_impl_qwen(
    i: usize,
    layer_type: LayerType,
    gguf: &GgufFile,
    gpu: &GpuDevice,
    cache: Option<&WeightCache>,
    shared_file: Option<&mut File>,
    skip_routed_experts: bool,
) -> Result<LayerWeights, anyhow::Error> {
    let mut layer_names = layer_tensor_names_qwen(gguf, i, layer_type);
    // Arena-sizing optimization: when routed experts are skipped (SMOE
    // offload / streaming), don't size the arena for tensors `load_layer_body`
    // won't actually load — mirrors `filter_skipped_routed`'s Gemma4-path
    // fix for the same over-allocation (~300MB/layer of a ~397MB arena was
    // being allocated and never written). Matches the retain-filter already
    // applied at this function's streaming-path siblings
    // (`load_layer_streaming_impl` / `load_layer_streaming_into_arena`).
    if skip_routed_experts {
        layer_names.retain(|n| {
            !n.ends_with("ffn_gate_exps.weight")
            && !n.ends_with("ffn_up_exps.weight")
            && !n.ends_with("ffn_down_exps.weight")
        });
    }
    let (perm_size, soa_size, kq_size) = if super::weights_qwen4moe::is_qwen4moe(gguf) {
        super::weights_qwen4moe::split_arena_sizes(gguf, i, &layer_names)
    } else {
        split_arena_sizes(gguf, &layer_names)
    };
    let mut arena = DeviceArena::new(gpu, perm_size + 4096)?;
    memtrace_alloc!(scope = "weights.layer_arena", bytes = arena.capacity(), device = "gpu");
    // SOA-source arena: only allocated when there are SOA-eligible tensors.
    let mut soa_arena = if soa_size > 0 {
        let a = DeviceArena::new(gpu, soa_size + 4096)?;
        memtrace_alloc!(scope = "weights.layer_arena", bytes = a.capacity(), device = "gpu");
        a
    } else {
        DeviceArena::empty()
    };
    // K-quant source arena: dropped after KQuantSoa conversion.
    let mut kq_arena = if kq_size > 0 {
        let a = DeviceArena::new(gpu, kq_size + 4096)?;
        memtrace_alloc!(scope = "weights.layer_arena", bytes = a.capacity(), device = "gpu");
        a
    } else {
        DeviceArena::empty()
    };
    let mut owned_file;
    let file: &mut File = if let Some(f) = shared_file {
        f
    } else {
        owned_file = File::open(&gguf.path)?;
        &mut owned_file
    };
    let ld = LayerLoader::new(i, gguf, cache);
    let is_dense = layer_is_dense(gguf, i);
    // SOA-only correction (docs/features/moe-expert-ssd-offload.md): when
    // SSD-offload is on, routed gate/up/down AOS bytes are NEVER read here —
    // `load_layer`'s caller sources pre-split SOA bytes from the on-disk
    // store instead (`PrefillPrefetchPool` + `from_prefetched_soa`). This
    // mirrors the `skip_routed_experts=true` shape already used elsewhere
    // (empty `DeviceView`s, dtype still populated via `ld.dtype_of`).
    let (attn_norm, post_attn_norm, moe, gdn, fa, dense_mlp) =
        load_layer_body(&ld, file, &mut arena, &mut soa_arena, &mut kq_arena, layer_type,
            /*skip_routed_experts=*/skip_routed_experts, is_dense)?;
    let qwen4exp = load_qwen4exp_layer(&ld, file, &mut arena, i, layer_type)?;
    let qwen4moe = super::weights_qwen4moe::load_layer_extras(&ld, file, &mut arena, i, layer_type)?;

    Ok(LayerWeights {
        layer_type,
        head_dim: gguf_head_dim_for_layer(gguf, layer_type),
        n_kv_heads: gguf_n_kv_heads_for_layer(gguf, layer_type),
        attn_norm,
        post_attention_norm: post_attn_norm,
        moe, gdn, fa,
        ffn_norm: None,
        post_ffw_norm_1: None,
        pre_ffw_norm_2: None,
        post_ffw_norm_2: None,
        post_ffw_norm: None,
        layer_scalar: None,
        dense_mlp,
        gemma4_router: None,
        qwen4exp,
        qwen4moe,
        inkling2: None,
        _arena: Some(arena),
        _soa_source_arena: if soa_size > 0 { Some(soa_arena) } else { None },
        _kq_source_arena: if kq_size > 0 { Some(kq_arena) } else { None },
    })
}

/// Llama-arch (dense, all full attention) layer-load entry point — peer of
/// [`load_layer_impl_qwen`]. Tensor loading and the q/k row un-permute live in
/// `weights_llama.rs`; this wrapper owns the arenas and assembles `LayerWeights`
/// from the existing `fa` / `dense_mlp` / `ffn_norm` slots (no new fields).
#[cfg(feature = "sycl")]
pub(crate) fn load_layer_impl_llama(
    i: usize,
    layer_type: LayerType,
    gguf: &GgufFile,
    gpu: &GpuDevice,
    cache: Option<&WeightCache>,
    shared_file: Option<&mut File>,
) -> Result<LayerWeights, anyhow::Error> {
    let layer_names = super::weights_llama::llama_layer_tensor_names(i);
    let (perm_size, soa_size, kq_size) = split_arena_sizes(gguf, &layer_names);
    let mut arena = DeviceArena::new(gpu, perm_size + 4096)?;
    memtrace_alloc!(scope = "weights.layer_arena", bytes = arena.capacity(), device = "gpu");
    let mut soa_arena = if soa_size > 0 {
        let a = DeviceArena::new(gpu, soa_size + 4096)?;
        memtrace_alloc!(scope = "weights.layer_arena", bytes = a.capacity(), device = "gpu");
        a
    } else {
        DeviceArena::empty()
    };
    let mut kq_arena = if kq_size > 0 {
        let a = DeviceArena::new(gpu, kq_size + 4096)?;
        memtrace_alloc!(scope = "weights.layer_arena", bytes = a.capacity(), device = "gpu");
        a
    } else {
        DeviceArena::empty()
    };
    let mut owned_file;
    let file: &mut File = if let Some(f) = shared_file {
        f
    } else {
        owned_file = File::open(&gguf.path)?;
        &mut owned_file
    };
    let ld = LayerLoader::new(i, gguf, cache);
    let d = super::weights_llama::load_llama_layer(&ld, file, &mut arena, &mut soa_arena, &mut kq_arena)?;

    Ok(LayerWeights {
        layer_type,
        head_dim: gguf_head_dim_for_layer(gguf, layer_type),
        n_kv_heads: gguf_n_kv_heads_for_layer(gguf, layer_type),
        attn_norm: d.attn_norm,
        post_attention_norm: DeviceView::empty(),
        moe: empty_moe_placeholder(),
        gdn: None,
        fa: Some(d.fa),
        ffn_norm: Some(d.ffn_norm),
        post_ffw_norm_1: None,
        pre_ffw_norm_2: None,
        post_ffw_norm_2: None,
        post_ffw_norm: None,
        layer_scalar: None,
        dense_mlp: Some(d.mlp),
        gemma4_router: None,
        _arena: Some(arena),
        _soa_source_arena: if soa_size > 0 { Some(soa_arena) } else { None },
        _kq_source_arena: if kq_size > 0 { Some(kq_arena) } else { None },
        qwen4exp: None,
        qwen4moe: None,
        inkling2: None,
    })
}

/// Muse-Glimmer (dense, sliding + NoPE global attention, sandwich norms) layer-load entry point — peer of
/// [`load_layer_impl_llama`]. Tensor loading and the q/k row un-permute live in
/// `weights_muse_glimmer.rs`; this wrapper owns the arenas and assembles `LayerWeights`
/// from the existing `fa` / `dense_mlp` / `ffn_norm` slots (no new fields).
#[cfg(feature = "sycl")]
pub(crate) fn load_layer_impl_muse_glimmer(
    i: usize,
    layer_type: LayerType,
    gguf: &GgufFile,
    gpu: &GpuDevice,
    cache: Option<&WeightCache>,
    shared_file: Option<&mut File>,
) -> Result<LayerWeights, anyhow::Error> {
    let layer_names = super::weights_muse_glimmer::muse_glimmer_layer_tensor_names(i);
    super::weights_muse_glimmer::first_missing_tensor(&layer_names, |n| gguf.tensor_map.contains_key(n))?;
    let (perm_size, soa_size, kq_size) = split_arena_sizes(gguf, &layer_names);
    let mut arena = DeviceArena::new(gpu, perm_size + 4096)?;
    memtrace_alloc!(scope = "weights.layer_arena", bytes = arena.capacity(), device = "gpu");
    let mut soa_arena = if soa_size > 0 {
        let a = DeviceArena::new(gpu, soa_size + 4096)?;
        memtrace_alloc!(scope = "weights.layer_arena", bytes = a.capacity(), device = "gpu");
        a
    } else {
        DeviceArena::empty()
    };
    let mut kq_arena = if kq_size > 0 {
        let a = DeviceArena::new(gpu, kq_size + 4096)?;
        memtrace_alloc!(scope = "weights.layer_arena", bytes = a.capacity(), device = "gpu");
        a
    } else {
        DeviceArena::empty()
    };
    let mut owned_file;
    let file: &mut File = if let Some(f) = shared_file {
        f
    } else {
        owned_file = File::open(&gguf.path)?;
        &mut owned_file
    };
    let ld = LayerLoader::new(i, gguf, cache);
    let d = super::weights_muse_glimmer::load_muse_glimmer_layer(&ld, file, &mut arena, &mut soa_arena, &mut kq_arena)?;

    Ok(LayerWeights {
        layer_type,
        head_dim: gguf_head_dim_for_layer(gguf, layer_type),
        n_kv_heads: gguf_n_kv_heads_for_layer(gguf, layer_type),
        attn_norm: d.attn_norm,
        post_attention_norm: d.post_attention_norm,
        moe: empty_moe_placeholder(),
        gdn: None,
        fa: Some(d.fa),
        ffn_norm: Some(d.ffn_norm),
        post_ffw_norm_1: None,
        pre_ffw_norm_2: None,
        post_ffw_norm_2: None,
        post_ffw_norm: Some(d.post_ffw_norm),
        layer_scalar: None,
        dense_mlp: Some(d.mlp),
        gemma4_router: None,
        _arena: Some(arena),
        _soa_source_arena: if soa_size > 0 { Some(soa_arena) } else { None },
        _kq_source_arena: if kq_size > 0 { Some(kq_arena) } else { None },
        qwen4exp: None,
        qwen4moe: None,
        inkling2: None,
    })
}

/// All-empty `MoeWeights` for dense layers that carry no MoE block (mirrors the
/// `is_dense` arm of `load_layer_body`).
#[cfg(feature = "sycl")]
fn empty_moe_placeholder() -> MoeWeights {
    MoeWeights {
        gate_inp: DeviceView::empty(), gate_inp_bf16: None,
        exp_probs_b: None,
        gate_exps: DeviceView::empty(), up_exps: DeviceView::empty(), down_exps: DeviceView::empty(),
        gate_exp_dtype: 0, up_exp_dtype: 0, down_exp_dtype: 0,
        gate_shexp: DeviceView::empty(), up_shexp: DeviceView::empty(), down_shexp: DeviceView::empty(),
        shexp_dtype: 0, up_shexp_dtype: 0, down_shexp_dtype: 0, gate_inp_shexp: DeviceView::empty(),
        gate_shexp_soa: None, up_shexp_soa: None, down_shexp_soa: None,
        _shexp_soa_arenas: Vec::new(),
        gate_shexp_kq_soa: None, up_shexp_kq_soa: None, down_shexp_kq_soa: None,
        _shexp_kq_soa_arenas: Vec::new(),
        gate_exps_soa: None, up_exps_soa: None, down_exps_soa: None,
        _exps_soa_arenas: Vec::new(),
        gate_exps_q4k_soa: None, up_exps_q4k_soa: None,
        down_exps_q4k_soa: None, down_exps_q6k_soa: None,
        gate_exps_q5k_soa: None, up_exps_q5k_soa: None,
        down_exps_q5k_soa: None,
        down_exps_q8_0_soa: None,
        gate_up_exps_q4k_soa: None,
        down_exps_q5_1_soa: None,
        down_exps_per_expert_scale: None,
    }
}

/// Gemma 4 layer-load entry point — sibling of `load_layer_impl` for
/// `general.architecture == "gemma4"`.
///
/// Routes through `load_layer_body_gemma4` (which loads the 5 extra norms,
/// dense MLP, router, fused gate+up routed experts, Q5_1 down experts, and
/// per-layer scalar) and assembles a `LayerWeights` with all Gemma fields
/// populated.
#[cfg(feature = "sycl")]
pub(crate) fn load_layer_impl_gemma4(
    i: usize,
    layer_type: LayerType,
    gguf: &GgufFile,
    gpu: &GpuDevice,
    cache: Option<&WeightCache>,
    shared_file: Option<&mut File>,
    skip_routed_experts: bool,
) -> Result<LayerWeights, anyhow::Error> {
    // Detect K=V at FA layer index — drives both arena sizing AND the
    // loader's attn_v handling.
    let attn_v_name = format!("blk.{i}.attn_v.weight");
    let has_attn_v = gguf.tensor_map.contains_key(&attn_v_name);

    let layer_names = layer_tensor_names_gemma4(i, has_attn_v);
    let layer_names = filter_skipped_routed(layer_names, skip_routed_experts);
    let (perm_size, soa_size, kq_size) = split_arena_sizes(gguf, &layer_names);
    let mut arena = DeviceArena::new(gpu, perm_size + 4096)?;
    memtrace_alloc!(scope = "weights.layer_arena", bytes = arena.capacity(), device = "gpu");
    let mut soa_arena = if soa_size > 0 {
        let a = DeviceArena::new(gpu, soa_size + 4096)?;
        memtrace_alloc!(scope = "weights.layer_arena", bytes = a.capacity(), device = "gpu");
        a
    } else {
        DeviceArena::empty()
    };
    let mut kq_arena = if kq_size > 0 {
        let a = DeviceArena::new(gpu, kq_size + 4096)?;
        memtrace_alloc!(scope = "weights.layer_arena", bytes = a.capacity(), device = "gpu");
        a
    } else {
        DeviceArena::empty()
    };
    let mut owned_file;
    let file: &mut File = if let Some(f) = shared_file {
        f
    } else {
        owned_file = File::open(&gguf.path)?;
        &mut owned_file
    };
    let ld = LayerLoader::new(i, gguf, cache);
    let out = load_layer_body_gemma4(&ld, file, &mut arena, &mut soa_arena, &mut kq_arena, layer_type,
        /*skip_routed_experts=*/skip_routed_experts)?;

    Ok(LayerWeights {
        layer_type,
        head_dim: gguf_head_dim_for_layer(gguf, layer_type),
        n_kv_heads: gguf_n_kv_heads_for_layer(gguf, layer_type),
        attn_norm: out.attn_norm,
        post_attention_norm: out.post_attention_norm,
        moe: out.moe,
        gdn: None,
        fa: Some(out.fa),
        ffn_norm: Some(out.ffn_norm),
        post_ffw_norm_1: Some(out.post_ffw_norm_1),
        pre_ffw_norm_2: Some(out.pre_ffw_norm_2),
        post_ffw_norm_2: Some(out.post_ffw_norm_2),
        post_ffw_norm: Some(out.post_ffw_norm),
        layer_scalar: Some(out.layer_scalar),
        dense_mlp: Some(out.mlp),
        gemma4_router: Some(out.router),
        qwen4exp: None,
        qwen4moe: None,
        inkling2: None,
        _arena: Some(arena),
        _soa_source_arena: if soa_size > 0 { Some(soa_arena) } else { None },
        _kq_source_arena: if kq_size > 0 { Some(kq_arena) } else { None },
    })
}

/// Load a single layer WITHOUT routed expert weights (gate_exps, up_exps, down_exps).
/// These are served from the ExpertCache instead. Saves ~75% of per-layer VRAM.
///
/// Default path: single arena.

/// SOA-path variant: split arena for streaming layer load.
#[cfg(feature = "sycl")]
fn load_layer_streaming_impl(
    i: usize,
    layer_type: LayerType,
    gguf: &GgufFile,
    gpu: &GpuDevice,
    cache: Option<&WeightCache>,
) -> Result<LayerWeights, anyhow::Error> {
    let arch = gguf.get_str("general.architecture").unwrap_or("");
    anyhow::ensure!(
        !matches!(crate::model::config::ModelArch::from_arch_str(arch), crate::model::config::ModelArch::Gemma4 | crate::model::config::ModelArch::Llama | crate::model::config::ModelArch::MuseGlimmer | crate::model::config::ModelArch::Inkling2Loop),
        "{arch} streaming layer load is not implemented (Stage A AR-path uses eager load only)"
    );
    // Fresh layer memory may reuse freed addresses: see load_layer_impl.
    invalidate_address_keyed_prefill_caches();
    let mut names = layer_tensor_names_qwen(gguf, i, layer_type);
    names.retain(|n| {
        !n.ends_with("ffn_gate_exps.weight")
        && !n.ends_with("ffn_up_exps.weight")
        && !n.ends_with("ffn_down_exps.weight")
    });

    let (perm_size, soa_size, kq_size) = split_arena_sizes(gguf, &names);
    let mut arena = DeviceArena::new(gpu, perm_size + 4096)?;
    memtrace_alloc!(scope = "weights.layer_arena_streaming", bytes = arena.capacity(), device = "gpu");
    let mut soa_arena = if soa_size > 0 {
        let a = DeviceArena::new(gpu, soa_size + 4096)?;
        memtrace_alloc!(scope = "weights.layer_arena_streaming", bytes = a.capacity(), device = "gpu");
        a
    } else {
        DeviceArena::empty()
    };
    let mut kq_arena = if kq_size > 0 {
        let a = DeviceArena::new(gpu, kq_size + 4096)?;
        memtrace_alloc!(scope = "weights.layer_arena_streaming", bytes = a.capacity(), device = "gpu");
        a
    } else {
        DeviceArena::empty()
    };
    let mut file = File::open(&gguf.path)?;
    let ld = LayerLoader::new(i, gguf, cache);
    let is_dense = layer_is_dense(gguf, i);
    let (attn_norm, post_attn_norm, moe, gdn, fa, dense_mlp) =
        load_layer_body(&ld, &mut file, &mut arena, &mut soa_arena, &mut kq_arena, layer_type, /*skip_routed_experts=*/true, is_dense)?;
    let qwen4exp = load_qwen4exp_layer(&ld, &mut file, &mut arena, i, layer_type)?;

    Ok(LayerWeights {
        layer_type,
        head_dim: gguf_head_dim_for_layer(gguf, layer_type),
        n_kv_heads: gguf_n_kv_heads_for_layer(gguf, layer_type),
        attn_norm,
        post_attention_norm: post_attn_norm,
        moe, gdn, fa,
        ffn_norm: None,
        post_ffw_norm_1: None,
        pre_ffw_norm_2: None,
        post_ffw_norm_2: None,
        post_ffw_norm: None,
        layer_scalar: None,
        dense_mlp,
        gemma4_router: None,
        qwen4exp,
        qwen4moe: None,
        inkling2: None,
        _arena: Some(arena),
        _soa_source_arena: if soa_size > 0 { Some(soa_arena) } else { None },
        _kq_source_arena: if kq_size > 0 { Some(kq_arena) } else { None },
    })
}

/// Load a single layer's streaming tensors into an externally-owned arena.
///
/// Default path: all tensors go into the shared external arena.

/// SOA-path variant: permanent tensors go to the shared external arena,
/// SOA-eligible tensors get their own per-layer soa_source_arena.
#[cfg(feature = "sycl")]
fn load_layer_streaming_into_arena(
    i: usize,
    layer_type: LayerType,
    gguf: &GgufFile,
    arena: &mut DeviceArena,
    gpu: &GpuDevice,
    cache: Option<&WeightCache>,
) -> Result<LayerWeights, anyhow::Error> {
    let arch = gguf.get_str("general.architecture").unwrap_or("");
    anyhow::ensure!(
        !matches!(crate::model::config::ModelArch::from_arch_str(arch), crate::model::config::ModelArch::Gemma4 | crate::model::config::ModelArch::Llama | crate::model::config::ModelArch::MuseGlimmer | crate::model::config::ModelArch::Inkling2Loop),
        "{arch} streaming layer load is not implemented (Stage A AR-path uses eager load only)"
    );
    // Compute SOA-eligible size for streaming tensors (excluding routed experts).
    let mut names = layer_tensor_names_qwen(gguf, i, layer_type);
    names.retain(|n| {
        !n.ends_with("ffn_gate_exps.weight")
        && !n.ends_with("ffn_up_exps.weight")
        && !n.ends_with("ffn_down_exps.weight")
    });
    let (_perm_size, soa_size, kq_size) = split_arena_sizes(gguf, &names);
    let mut soa_arena = if soa_size > 0 {
        DeviceArena::new(gpu, soa_size + 4096)?
    } else {
        DeviceArena::empty()
    };
    let mut kq_arena = if kq_size > 0 {
        DeviceArena::new(gpu, kq_size + 4096)?
    } else {
        DeviceArena::empty()
    };

    let mut file = File::open(&gguf.path)?;
    let ld = LayerLoader::new(i, gguf, cache);
    let is_dense = layer_is_dense(gguf, i);
    let (attn_norm, post_attn_norm, moe, gdn, fa, dense_mlp) =
        load_layer_body(&ld, &mut file, arena, &mut soa_arena, &mut kq_arena, layer_type, /*skip_routed_experts=*/true, is_dense)?;
    let qwen4exp = load_qwen4exp_layer(&ld, &mut file, arena, i, layer_type)?;

    Ok(LayerWeights {
        layer_type,
        head_dim: gguf_head_dim_for_layer(gguf, layer_type),
        n_kv_heads: gguf_n_kv_heads_for_layer(gguf, layer_type),
        attn_norm,
        post_attention_norm: post_attn_norm,
        moe, gdn, fa,
        ffn_norm: None,
        post_ffw_norm_1: None,
        pre_ffw_norm_2: None,
        post_ffw_norm_2: None,
        post_ffw_norm: None,
        layer_scalar: None,
        dense_mlp,
        gemma4_router: None,
        qwen4exp,
        qwen4moe: None,
        inkling2: None,
        _arena: None, // externally owned (permanent tensors)
        _soa_source_arena: if soa_size > 0 { Some(soa_arena) } else { None },
        _kq_source_arena: if kq_size > 0 { Some(kq_arena) } else { None },
    })
}

/// ADR-007 §4.4 (N) / R1b: refuse MoE-streaming/expert-offload on a
/// dense-FFN arch. `REngineState::new` (lib.rs) runs this same check before
/// calling into `ModelWeights::load`/`load_global`, but `laiath-bench`
/// binaries and `model::generate` build `ModelWeights` directly and bypass
/// that init path entirely — so the check is duplicated here, at the single
/// choke point every caller (server + bench + generate) actually goes
/// through, to make it unconditional regardless of caller.
/// Pure predicate of the refusal: dense-FFN archs (Qwen35Dense, Llama) and the
/// single-expert placeholder MoeConfig cannot MoE-stream / expert-offload.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn dense_refuses_streaming(
    arch: super::config::ModelArch,
    moe: Option<&super::config::MoeConfig>,
) -> bool {
    matches!(
        arch,
        super::config::ModelArch::Qwen35Dense
            | super::config::ModelArch::Llama
            | super::config::ModelArch::MuseGlimmer
    )
        // Direct field access, not the `moe()` accessor: `moe()` `.expect()`s
        // on `None`, which would panic for every non-MoE model reaching this check.
        || moe.map(|m| m.n_experts == 1).unwrap_or(false)
}

/// Inkling2Loop is a real MoE, but its experts offload through
/// `--expert-resident-gib`, never through the generic Qwen streaming path
/// (`layer_tensor_names_qwen` / `moe_forward_streaming_qwen`).
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn arch_refuses_generic_streaming(arch: super::config::ModelArch) -> bool {
    matches!(arch, super::config::ModelArch::Inkling2Loop)
}

/// Inkling2Loop keeps its packed (AOS) weights: `convert_layers_q8_to_soa` is a no-op for it,
/// because its forward passes no SOA view and would read the emptied AOS pointers.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn arch_keeps_aos_weights(arch: super::config::ModelArch) -> bool {
    matches!(arch, super::config::ModelArch::Inkling2Loop)
}

#[cfg(feature = "sycl")]
fn refuse_moe_streaming_on_dense(config: &super::config::ModelConfig) -> Result<(), anyhow::Error> {
    let is_dense = dense_refuses_streaming(config.arch_tag(), config.moe.as_ref());
    let stream_weights = std::env::var("LAIATH_STREAM_WEIGHTS").as_deref() == Ok("1");
    let ssd_offload = super::expert_ssd_store::moe_ssd_enabled();
    if arch_refuses_generic_streaming(config.arch_tag()) && (stream_weights || ssd_offload) {
        anyhow::bail!(
            "inkling2_loop: the generic MoE-streaming/expert-offload path is not supported ({}{}{}); \
             unset it for this model, this arch offloads experts with --expert-resident-gib",
            if stream_weights { "LAIATH_STREAM_WEIGHTS=1" } else { "" },
            if stream_weights && ssd_offload { " + " } else { "" },
            if ssd_offload { "LAIATH_MOE_SSD_ENABLE=1 / --ssd-moe-enable" } else { "" },
        );
    }
    if is_dense && (stream_weights || ssd_offload) {
        anyhow::bail!(
            "dense-FFN arch ({}) does not support MoE-streaming/\
             expert-offload ({}{}{}): dense layers have no real \
             experts, and the placeholder MoeConfig would \
             route through moe_forward_streaming_qwen over empty \
             device views, corrupting output silently. Unset \
             LAIATH_STREAM_WEIGHTS and LAIATH_MOE_SSD_ENABLE for this \
             model.",
            match config.arch_tag() {
                super::config::ModelArch::Llama => "Llama",
                super::config::ModelArch::MuseGlimmer => "MuseGlimmer",
                super::config::ModelArch::Qwen35Dense => "Qwen35Dense",
                _ => "single-expert MoeConfig",
            },
            if stream_weights { "LAIATH_STREAM_WEIGHTS=1" } else { "" },
            if stream_weights && ssd_offload { " + " } else { "" },
            if ssd_offload { "LAIATH_MOE_SSD_ENABLE=1" } else { "" },
        );
    }
    Ok(())
}

/// #579 item 3 — derived inputs to the decode peak-USM budget + pre-flight
/// guard. All three are computed from queryable sizes (see
/// `ModelWeights::decode_peak_usm_model`), replacing the former hand-fit
/// `SAFE_PEAK_MB / FIXED_OVERHEAD_MB / MARGINAL_PER_CACHED_MB` literals.
#[cfg(feature = "sycl")]
struct PeakUsmModel {
    /// Safe device-USM ceiling (fraction of queried global mem, or
    /// `LAIATH_SAFE_USM_MB`). Above this the UMA backend corrupts instead of
    /// failing, so it is a hard refuse-line, not a target.
    safe_ceiling_bytes: usize,
    /// Standing cost independent of cached-layer count: global arena in use
    /// + ExpertCache pool + KV/SDP-scratch reserve.
    fixed_overhead_bytes: usize,
    /// Per-cached-layer resident device bytes (real `layer0_size`).
    marginal_per_cached_bytes: usize,
}

/// Lifetime-tied wrapper around a `LayerWeights` returned by
/// `ModelWeights::load_layer_prefill`. Two of that function's return paths
/// (the `load_layer`/fallback delegation) own their memory outright, but the
/// resident-layer alias fast path returns a `LayerWeights` whose non-routed
/// AOS/SOA views borrow device memory owned by `weights.layers[i]` (via
/// `LayerWeights::alias`) — this wrapper ties the returned value's lifetime
/// to `&'a ModelWeights` so it cannot outlive the resident layer it borrows
/// from, at compile time, rather than relying on a doc-comment invariant.
#[cfg(feature = "sycl")]
pub struct PrefillLayer<'a> {
    layer: LayerWeights,
    _borrow: std::marker::PhantomData<&'a ModelWeights>,
}

#[cfg(feature = "sycl")]
impl<'a> PrefillLayer<'a> {
    fn new(layer: LayerWeights) -> Self {
        Self { layer, _borrow: std::marker::PhantomData }
    }
}

#[cfg(feature = "sycl")]
impl<'a> std::ops::Deref for PrefillLayer<'a> {
    type Target = LayerWeights;
    fn deref(&self) -> &LayerWeights {
        &self.layer
    }
}

#[cfg(feature = "sycl")]
impl ModelWeights {
    /// Load only global tensors (token_embd, output, output_norm) + metadata.
    /// Layers are loaded on-demand via `load_layer()` during forward pass.
    /// This reduces peak GPU memory from ~21GB to ~1.3GB.
    pub fn load_global(gguf: &GgufFile, gpu: &GpuDevice) -> Result<Self, anyhow::Error> {
        let model_name = read_model_name(gguf);
        let config = super::config::ModelConfig::from_gguf(gguf)?;
        // Sign vectors upload once per width; nothing when the GGUF has no rotation spec.
        let hadamard = match config.hadamard.as_ref() {
            Some(spec) => Some(super::hadamard::HadamardDevice::upload(spec, gpu)?),
            None => None,
        };
        refuse_moe_streaming_on_dense(&config)?;
        let (n_layers, hidden_size, n_heads, n_kv_heads, head_dim, layer_types) =
            (config.n_layers, config.hidden_size, config.n_heads,
             config.n_kv_heads, config.head_dim, config.layer_types.clone());
        let (n_experts, n_experts_used, intermediate_size) = match &config.moe {
            Some(m) => (m.n_experts, m.n_experts_used, m.intermediate_size),
            None    => (0, 0, 0),
        };
        let vocab_size = config.vocab_size;

        eprintln!("[weights] Model: \"{}\"", model_name);
        let n_swa = layer_types.iter().filter(|t| **t == LayerType::SlidingWindow).count();
        eprintln!("[weights] Layer offloading mode: {} layers ({} GDN + {} FA + {} SWA), hidden={}, head_dim={}, experts={}/{}",
            n_layers,
            layer_types.iter().filter(|t| **t == LayerType::Gdn).count(),
            layer_types.iter().filter(|t| **t == LayerType::FullAttention).count(),
            n_swa,
            hidden_size, head_dim, n_experts_used, n_experts);

        let mut file = File::open(&gguf.path)?;

        let out_norm_name = output_norm_name(gguf);
        let global_names: Vec<String> = vec![
            "token_embd.weight".into(),
            out_norm_name.into(),
        ];
        let _ = global_names;

        // Split the historical "global arena" into TWO arenas:
        //   _token_embd_arena: holds token_embd.weight only
        //   _global_arena:     holds output_norm.weight (+ any future globals)
        //
        // The split lets tied-embedding archs (e.g. Gemma 4) drop the
        // token_embd.weight bytes from device memory after SOA conversion of
        // the LM head completes — `convert_layers_q8_to_soa` builds a fresh
        // `output_kq_soa` arena from `self.output` (which is `token_embd`'s
        // borrow_raw), so once that lands and `token_embd_cpu` is populated
        // for the embed_lookup path, the device-side token_embd AOS bytes
        // are redundant. Saves ~415 MB on Gemma 4 26B-A4B-it (Q4_K
        // [262144,2816] = ~414 MB).
        let token_embd_size = sum_tensor_bytes(gguf, &["token_embd.weight".into()]) + 256;
        let global_size = sum_tensor_bytes(gguf, &global_arena_names(gguf)) + 256
            + super::weights_qwen4moe::global_hc_bytes(gguf);
        if laiath_diag::diag_env!("LAIATH_VERBOSE").is_ok() {
            eprintln!(
                "[weights] Token-embd arena: {:.1} MB; Global (output_norm) arena: {:.1} MB",
                token_embd_size as f64 / 1024.0 / 1024.0,
                global_size as f64 / 1024.0 / 1024.0,
            );
        }
        let mut token_embd_arena = DeviceArena::new(gpu, token_embd_size)?;
        memtrace_alloc!(scope = "weights.token_embd_arena", bytes = token_embd_size, device = "gpu");
        let mut global_arena = DeviceArena::new(gpu, global_size)?;
        memtrace_alloc!(scope = "weights.global_arena", bytes = global_size, device = "gpu");

        let token_embd = load_tensor_into_arena("token_embd.weight", gguf, &mut file, &mut token_embd_arena, None)?;
        let output_norm = load_f32_into_arena(out_norm_name, gguf, &mut file, &mut global_arena, None)?;
        let mut qwen4exp = load_qwen4exp_globals(gguf, &mut file, &mut global_arena)?;
        let mut qwen4moe = super::weights_qwen4moe::load_globals(gguf, &mut file, &mut global_arena)?;
        super::weights_qwen4moe::attach_mtp_head(&mut qwen4moe, gguf, gpu, &mut file, &config);
        let inkling2 = crate::model::arch::inkling2_loop::weights::load_globals(gguf, gpu, &mut file, vocab_size)?;

        // Some archs (Gemma 4 with tied embeddings) don't ship a separate
        // `output.weight` — the LM head is `token_embd.weight` reused. When
        // missing, alias `output` to `token_embd` and skip the dedicated
        // output_packed_arena.
        let has_output_weight = gguf.tensor_map.contains_key("output.weight");
        let (output, output_packed_arena_opt) = if has_output_weight {
            let output_packed_names: Vec<String> = vec!["output.weight".into()];
            let output_packed_size = sum_tensor_bytes(gguf, &output_packed_names) + 256;
            let mut output_packed_arena = DeviceArena::new(gpu, output_packed_size)?;
            memtrace_alloc!(scope = "weights.output_packed_arena", bytes = output_packed_size, device = "gpu");
            let output = load_tensor_into_arena("output.weight", gguf, &mut file, &mut output_packed_arena, None)?;
            (output, Some(output_packed_arena))
        } else {
            // Tied embeddings: reuse token_embd as a non-owning view.
            (token_embd.borrow_raw(), None)
        };

        // Pre-cache embedding bytes on CPU to avoid re-reading 17.8MB from GGUF on every decode step.
        let token_embd_cpu = {
            let idx = *gguf.tensor_map.get("token_embd.weight")
                .ok_or_else(|| anyhow::anyhow!("token_embd.weight not found"))?;
            let info = &gguf.tensors[idx];
            let byte_size = tensor_byte_size(info);
            let mut buf = vec![0u8; byte_size];
            read_tensor_into(gguf, info, &mut file, &mut buf)?;
            buf
        };

        if laiath_diag::diag_env!("LAIATH_VERBOSE").is_ok() {
            eprintln!("[weights] Global tensors loaded ({:.1} MB). Layers will be loaded on-demand.",
                global_arena.used() as f64 / 1024.0 / 1024.0);
        }

        if config.arch_tag() == super::config::ModelArch::Qwen4Exp {
            // global tensors loaded; layers load on demand
            eprintln!("MODEL-LOADED arch=qwen4exp shards={}", gguf.shards.len());
            report_ple_placement(&mut qwen4exp);
        } else if config.arch_tag() == super::config::ModelArch::Qwen4Moe {
            eprintln!("MODEL-LOADED arch=qwen4moe shards={}", gguf.shards.len());
            super::weights_qwen4moe::report_ple_placement(&mut qwen4moe);
            super::weights_qwen4moe::set_ple_source(&mut qwen4moe, gguf, gpu.platform_kind())?;
        }

        let gguf_clone = GgufFile::open(&gguf.path)?;

        // Tied embeddings (Gemma 4): output dtype = token_embd dtype.
        let output_dtype = if has_output_weight {
            tensor_dtype(gguf, "output.weight")
        } else {
            tensor_dtype(gguf, "token_embd.weight")
        };

        Ok(Self {
            gguf_path: gguf.path.clone(),
            model_name,
            token_embd, output, output_norm, output_dtype, token_embd_cpu,
            layers: Vec::new(), // empty — layers loaded on demand
            config,
            n_layers, hidden_size, n_heads, n_kv_heads, head_dim,
            n_experts, n_experts_used, intermediate_size, vocab_size,
            layer_types, gguf: gguf_clone,
            // Offload path: `layers` fills via cache_all_layers up to the device
            // budget; any remainder is loaded on demand. Never the fold hack.
            fold_mode: false,
            weight_cache: None,
            _global_arena: global_arena,
            qwen4exp,
            qwen4moe,
            inkling2,
            _token_embd_arena: Some(token_embd_arena),
            token_embd_dropped: false,
            _output_packed_arena: output_packed_arena_opt,
            output_soa: None,
            _output_soa_arena: None,
            output_kq_soa: None,
            _output_kq_soa_arena: None,
            decode_resident_layers: std::sync::Mutex::new(std::collections::HashMap::new()),
            decode_expert_cache: std::sync::Mutex::new(None),
            decode_ssd_pool: std::sync::Mutex::new(None),
            gemma4_slot_pool: std::sync::Mutex::new(None),
            mc5_offload: std::sync::Mutex::new(None),
            prefill_pool: std::sync::Mutex::new(None),
            prefill_soa_pipeline: std::sync::Mutex::new(None),
            prefill_expert_heat: std::sync::Mutex::new(None),
            qwen4_offload: None,
            hadamard,
        })
    }

    /// Pre-load all GGUF tensor data into CPU memory for fast layer loading.
    ///
    /// After calling this, `load_layer()` reads from the in-memory cache instead
    /// of seeking the GGUF file. This eliminates ~20GB of file I/O per decode step.
    /// Uses ~20GB of CPU memory (on UMA, from the shared 32GB pool).
    pub fn preload_weights(&mut self) -> Result<(), anyhow::Error> {
        let weight_cache = WeightCache::load(&self.gguf)?;

        // MoE SSD-offload prototype (docs/features/moe-expert-ssd-offload.md
        // §B): one-time AOS→(AOS+SOA) conversion to disk, gated behind
        // LAIATH_MOE_SSD_ENABLE so today's behavior is byte-identical when
        // unset. Blocking, at load time, right after the mmap succeeds.
        // qwen4exp builds no store (the tiered pool reads the shard mmaps, WP8c).
        if super::expert_ssd_store::moe_ssd_enabled()
            && self.n_experts > 0
            && !matches!(self.config.arch_tag(), super::config::ModelArch::Qwen4Exp)
        {
            // MiniCPM5 (D22): the store dir must be explicit, no GGUF-adjacent default.
            let is_mc5 = self.gguf.get_str("general.architecture").ok() == Some("minicpm5");
            let store_dir_env = std::env::var("LAIATH_MOE_SSD_STORE_DIR").ok();
            let store_dir = match super::expert_ssd_store::resolve_mc5_offload(
                is_mc5,
                Some("1"),
                store_dir_env.as_deref(),
            )? {
                Some(d) => d,
                None => super::expert_ssd_store::moe_ssd_store_dir(&self.gguf_path),
            };
            std::fs::create_dir_all(&store_dir)?;
            super::expert_ssd_store::convert_if_needed(
                &store_dir,
                &self.gguf,
                &weight_cache,
                self.n_layers,
                self.n_experts,
            )?;
        }

        // A prefetcher over a previous mapping must not outlive it.
        if let Some(g) = self.qwen4exp.as_mut() {
            g.ple_prefetch = None;
        }
        if let Some(g) = self.qwen4moe.as_mut() {
            g.ple_prefetch = None;
        }
        self.weight_cache = Some(weight_cache);
        attach_ple_prefetch(&mut self.qwen4exp, self.weight_cache.as_ref());
        // `ple_source` was selected in `load_global` (`gpu` is not reachable here).
        super::weights_qwen4moe::attach_ple_prefetch(&mut self.qwen4moe, self.weight_cache.as_ref(), &self.gguf)?;
        Ok(())
    }

    /// Opt-in drop of the device `token_embd` arena (`LAIATH_DROP_TOKEN_EMBD_ARENA=1`, default off).
    /// Call after the SOA conversion and after every spec-decode feature is known; the caller passes
    /// which ones are configured. The only device consumer left on qwen35moe is the MTP draft gather,
    /// which then reads the same rows from `token_embd_cpu` (host path). Returns true when freed.
    pub fn drop_token_embd_arena_if_requested(
        &mut self,
        mtp_attached: bool,
        dflash2: bool,
        dspark: bool,
        dspine: bool,
    ) -> bool {
        let env_on = std::env::var("LAIATH_DROP_TOKEN_EMBD_ARENA").map(|v| v == "1").unwrap_or(false);
        let lm_head_separate = self.output_kq_soa.is_some() || self.output_soa.is_some();
        let d = token_embd_drop_decision(
            env_on,
            self.config.is_qwen35moe(),
            mtp_attached,
            lm_head_separate,
            dflash2,
            dspark,
            dspine,
            std::env::var("LAIATH_KEEP_TOKEN_EMBD").is_ok(),
        );
        match d {
            TokenEmbdDrop::Off => false,
            TokenEmbdDrop::Keep(why) => {
                eprintln!("[weights] LAIATH_DROP_TOKEN_EMBD_ARENA refused, arena kept: {why}");
                false
            }
            TokenEmbdDrop::Drop => {
                self.token_embd = DeviceView::empty();
                if let Some(a) = self._token_embd_arena.take() {
                    memtrace_free!(scope = "weights.token_embd_arena", bytes = a.capacity(), device = "gpu");
                    eprintln!("[weights] token_embd arena dropped: {:.1} MB (MTP draft uses host rows)",
                        a.capacity() as f64 / 1024.0 / 1024.0);
                }
                self.token_embd_dropped = true;
                true
            }
        }
    }

    /// Convert Q8_0 (and Q4_0 on int4-pure) tensors in loaded layers to SOA
    /// layout for faster ESIMD kernel. Call after cache_all_layers() or load().
    pub fn convert_layers_q8_to_soa(&mut self, gpu: &GpuDevice) -> Result<(), anyhow::Error> {
        // Inkling2Loop reads every attention / LM-head weight through its packed (AOS) pointer
        // with no SOA view (inkling2_loop/driver.rs, prefill.rs); the conversion below empties those
        // views, so the forward would read a null pointer on the device (U5c DEVICE_LOST).
        if arch_keeps_aos_weights(self.config.arch_tag()) {
            return Ok(());
        }
        let t0 = Instant::now();
        let mut gdn_count = 0usize;
        let mut fa_count = 0usize;

        // Helper: download DeviceView, split to SOA based on dtype, upload.
        // Returns (scales_view, values_view, arena).
        fn convert_one(dv: &DeviceView<u8>, dtype: u32, gpu: &GpuDevice)
            -> Result<((DeviceView<u8>, DeviceView<u8>), DeviceArena), anyhow::Error>
        {
            let mut host = try_host_zeroed(dv.len(), "SOA convert_one staging")?;
            dv.copy_to_host(&mut host)?;
            let (s, v) = match dtype {
                2 => split_q4_0_to_soa(&host),  // Q4_0
                8 => split_q8_to_soa(&host),    // Q8_0
                other => {
                    return Err(anyhow::anyhow!(
                        "convert_one: SOA split unsupported for dtype {}", other));
                }
            };
            let (sv, vv, arena) = upload_soa_pair(&s, &v, gpu)?;
            Ok(((sv, vv), arena))
        }

        // K-quant SOA converter (research.md §2.2 convert_kquant helper).
        // Downloads the packed tensor, splits per K-080 (deleted, no replacement, issue #1177) layout, uploads the
        // multi-view SOA arrays, returns `(KQuantSoa, DeviceArena)`. The
        // arena must be retained in the owning layer's `_kq_soa_arenas`.
        fn convert_kquant(dv: &DeviceView<u8>, dtype: u32, gpu: &GpuDevice)
            -> Result<(KQuantSoa, DeviceArena), anyhow::Error>
        {
            let mut host = try_host_zeroed(dv.len(), "K-quant SOA convert staging")?;
            dv.copy_to_host(&mut host)?;
            match dtype {
                12 => {  // Q4_K
                    let (d, dmin, scales, qs) = split_q4k_to_soa(&host);
                    let (dv_d, dv_dmin, dv_scales, dv_qs, arena) =
                        upload_soa_quad(&d, &dmin, &scales, &qs, gpu)?;
                    Ok((KQuantSoa::Q4K {
                        d: dv_d, dmin: dv_dmin, scales: dv_scales, qs: dv_qs,
                    }, arena))
                }
                13 => {  // Q5_K
                    let (d, dmin, scales, qh, qs) = split_q5k_to_soa(&host);
                    let (dv_d, dv_dmin, dv_scales, dv_qh, dv_qs, arena) =
                        upload_soa_pent(&d, &dmin, &scales, &qh, &qs, gpu)?;
                    Ok((KQuantSoa::Q5K {
                        d: dv_d, dmin: dv_dmin, scales: dv_scales, qh: dv_qh, qs: dv_qs,
                    }, arena))
                }
                14 => {  // Q6_K
                    let (ql, qh, scales, d) = split_q6k_to_soa(&host);
                    let (dv_ql, dv_qh, dv_scales, dv_d, arena) =
                        upload_soa_quad(&ql, &qh, &scales, &d, gpu)?;
                    Ok((KQuantSoa::Q6K {
                        ql: dv_ql, qh: dv_qh, scales: dv_scales, d: dv_d,
                    }, arena))
                }
                other => Err(anyhow::anyhow!(
                    "convert_kquant: unsupported dtype {other}")),
            }
        }

        // SOA-eligible dtypes (research.md §8 Phase-1b item 3 / §2.6 rename):
        //   Q4_0 (2), Q8_0 (8): 2-view tuple via `convert_one`.
        //   Q4_K (12), Q5_K (13), Q6_K (14): KQuantSoa via `convert_kquant`.
        //   F32 (0): not SOA-eligible.
        const Q8_0: u32 = 8;
        const Q4_0: u32 = 2;
        const Q4_K: u32 = 12;
        #[allow(dead_code)]
        const Q5_K: u32 = 13;
        const Q6_K: u32 = 14;
        let soa_ok = |d: u32| d == Q4_0 || d == Q8_0;
        let is_kquant = |d: u32| matches!(d, Q4_K | Q5_K | Q6_K);

        // Phase-2 step 1: build a `KQuantSoa::Q8_0 { scales, values }` enum
        // variant that borrows the same arena-owned memory as the legacy
        // 2-tuple `(scales, values)` pair. Enables dispatch through the
        // unified `matvec_bf16in_f32out` hook (research.md §2.5 P3-3).
        // Safe: the arena owns the memory; both the tuple and enum variant
        // are non-owning views into the same region.
        let q8_0_kq_view = |pair: &(DeviceView<u8>, DeviceView<u8>)| -> KQuantSoa {
            KQuantSoa::Q8_0 {
                scales: pair.0.borrow_raw(),
                values: pair.1.borrow_raw(),
            }
        };

        let mut q8_tensors = 0usize;
        let mut q4_0_tensors = 0usize;
        let mut freed_bytes = 0usize;
        let mut kquant_tensors = 0usize;
        // Capture model dimensions before the mutable layers loop to avoid
        // self-borrowing issues (self.layers is borrowed mutably by the loop;
        // these fields are read-only and disjoint, but pre-capture is clearer).
        let model_n_experts = self.n_experts;
        let model_intermediate = self.intermediate_size;
        let model_hidden = self.hidden_size;

        for layer in &mut self.layers {
            if let Some(ref mut gdn) = layer.gdn {
                let mut arenas = Vec::new();
                let mut kq_arenas: Vec<DeviceArena> = Vec::new();
                {
                    if soa_ok(gdn.attn_qkv_dtype) {
                        let (pair, a) = convert_one(&gdn.attn_qkv, gdn.attn_qkv_dtype, gpu)?;
                        // Phase-2 step 1: also carry Q8_0 through KQuantSoa::Q8_0
                        // so the bf16-in → f32-out dispatcher can consume it.
                        if gdn.attn_qkv_dtype == Q8_0 {
                            gdn.attn_qkv_kq_soa = Some(q8_0_kq_view(&pair));
                        }
                        gdn.attn_qkv_soa = Some(pair);
                        arenas.push(a);
                        if gdn.attn_qkv_dtype == Q4_0 { q4_0_tensors += 1; } else { q8_tensors += 1; }
                    } else if is_kquant(gdn.attn_qkv_dtype) {
                        let (kq, a) = convert_kquant(&gdn.attn_qkv, gdn.attn_qkv_dtype, gpu)?;
                        gdn.attn_qkv_kq_soa = Some(kq);
                        kq_arenas.push(a);
                        kquant_tensors += 1;
                    }
                    if soa_ok(gdn.attn_gate_dtype) {
                        let (pair, a) = convert_one(&gdn.attn_gate, gdn.attn_gate_dtype, gpu)?;
                        if gdn.attn_gate_dtype == Q8_0 {
                            gdn.attn_gate_kq_soa = Some(q8_0_kq_view(&pair));
                        }
                        gdn.attn_gate_soa = Some(pair);
                        arenas.push(a);
                        if gdn.attn_gate_dtype == Q4_0 { q4_0_tensors += 1; } else { q8_tensors += 1; }
                    } else if is_kquant(gdn.attn_gate_dtype) {
                        let (kq, a) = convert_kquant(&gdn.attn_gate, gdn.attn_gate_dtype, gpu)?;
                        gdn.attn_gate_kq_soa = Some(kq);
                        kq_arenas.push(a);
                        kquant_tensors += 1;
                    }
                    if soa_ok(gdn.ssm_alpha_dtype) {
                        let (pair, a) = convert_one(&gdn.ssm_alpha, gdn.ssm_alpha_dtype, gpu)?;
                        // Q8_0 α/β (Qwen3.5-family dense, e.g. 4B) need the KQuantSoa
                        // view too, or the batched bf16 GDN decode path has no matvec.
                        if gdn.ssm_alpha_dtype == Q8_0 {
                            gdn.ssm_alpha_kq_soa = Some(q8_0_kq_view(&pair));
                        }
                        gdn.ssm_alpha_soa = Some(pair);
                        arenas.push(a);
                        if gdn.ssm_alpha_dtype == Q4_0 { q4_0_tensors += 1; } else { q8_tensors += 1; }
                    } else if is_kquant(gdn.ssm_alpha_dtype) {
                        // #992: pruned-v2 K-quants α/β (Q4_K). Build a K-quant SOA
                        // so the bf16 decode path can dispatch via matvec_kquant_bf16io.
                        let (kq, a) = convert_kquant(&gdn.ssm_alpha, gdn.ssm_alpha_dtype, gpu)?;
                        gdn.ssm_alpha_kq_soa = Some(kq);
                        kq_arenas.push(a);
                        kquant_tensors += 1;
                    }
                    // ssm_alpha/ssm_beta are F32 in stock Qwen3.6 (handled by the
                    // ssm_alpha_bf16 / fused path); K-quant α/β (pruned-v2) take the
                    // is_kquant branches above/below.
                    if soa_ok(gdn.ssm_beta_dtype) {
                        let (pair, a) = convert_one(&gdn.ssm_beta, gdn.ssm_beta_dtype, gpu)?;
                        if gdn.ssm_beta_dtype == Q8_0 {
                            gdn.ssm_beta_kq_soa = Some(q8_0_kq_view(&pair));
                        }
                        gdn.ssm_beta_soa = Some(pair);
                        arenas.push(a);
                        if gdn.ssm_beta_dtype == Q4_0 { q4_0_tensors += 1; } else { q8_tensors += 1; }
                    } else if is_kquant(gdn.ssm_beta_dtype) {
                        let (kq, a) = convert_kquant(&gdn.ssm_beta, gdn.ssm_beta_dtype, gpu)?;
                        gdn.ssm_beta_kq_soa = Some(kq);
                        kq_arenas.push(a);
                        kquant_tensors += 1;
                    }
                    // ssm_out is Q8_0 in Qwen3.5 blk.0 but Q4_K × 20 + Q8_0 × 20
                    // in Qwen3.6 Q4_K_M (irregular per GGUF facts). Handle both.
                    if soa_ok(gdn.ssm_out_dtype) {
                        let (pair, a) = convert_one(&gdn.ssm_out, gdn.ssm_out_dtype, gpu)?;
                        if gdn.ssm_out_dtype == Q8_0 {
                            gdn.ssm_out_kq_soa = Some(q8_0_kq_view(&pair));
                        }
                        gdn.ssm_out_soa = Some(pair);
                        arenas.push(a);
                        if gdn.ssm_out_dtype == Q4_0 { q4_0_tensors += 1; } else { q8_tensors += 1; }
                    } else if is_kquant(gdn.ssm_out_dtype) {
                        let (kq, a) = convert_kquant(&gdn.ssm_out, gdn.ssm_out_dtype, gpu)?;
                        gdn.ssm_out_kq_soa = Some(kq);
                        kq_arenas.push(a);
                        kquant_tensors += 1;
                    }
                }
                gdn._soa_arenas = arenas;
                {
                    gdn._kq_soa_arenas = kq_arenas;
                }
                gdn_count += 1;
            }
            if let Some(ref mut fa) = layer.fa {
                let mut arenas = Vec::new();
                let mut kq_arenas: Vec<DeviceArena> = Vec::new();
                {
                    // attn_q: Q6_K × 5 + Q4_K × 5 in Qwen3.6 Q4_K_M (mixed per layer).
                    if soa_ok(fa.attn_q_dtype) {
                        let (pair, a) = convert_one(&fa.attn_q, fa.attn_q_dtype, gpu)?;
                        if fa.attn_q_dtype == Q8_0 {
                            fa.attn_q_kq_soa = Some(q8_0_kq_view(&pair));
                        }
                        fa.attn_q_soa = Some(pair);
                        arenas.push(a);
                        if fa.attn_q_dtype == Q4_0 { q4_0_tensors += 1; } else { q8_tensors += 1; }
                    } else if is_kquant(fa.attn_q_dtype) {
                        let (kq, a) = convert_kquant(&fa.attn_q, fa.attn_q_dtype, gpu)?;
                        fa.attn_q_kq_soa = Some(kq);
                        kq_arenas.push(a);
                        kquant_tensors += 1;
                    }
                    // MiniCPM5 separate output gate (None elsewhere).
                    if let Some(g) = fa.attn_gate.as_ref().map(DeviceView::borrow_raw) {
                        if soa_ok(fa.attn_gate_dtype) {
                            let (pair, a) = convert_one(&g, fa.attn_gate_dtype, gpu)?;
                            if fa.attn_gate_dtype == Q8_0 {
                                fa.attn_gate_kq_soa = Some(q8_0_kq_view(&pair));
                            }
                            fa.attn_gate_soa = Some(pair);
                            arenas.push(a);
                            if fa.attn_gate_dtype == Q4_0 { q4_0_tensors += 1; } else { q8_tensors += 1; }
                        } else if is_kquant(fa.attn_gate_dtype) {
                            let (kq, a) = convert_kquant(&g, fa.attn_gate_dtype, gpu)?;
                            fa.attn_gate_kq_soa = Some(kq);
                            kq_arenas.push(a);
                            kquant_tensors += 1;
                        }
                    }
                    if soa_ok(fa.attn_k_dtype) {
                        let (pair, a) = convert_one(&fa.attn_k, fa.attn_k_dtype, gpu)?;
                        // attn_k is Q8_0 × 10 in Q4_K_M — populate the enum variant
                        // so the Phase-2-step-1 bf16in dispatcher can consume it.
                        if fa.attn_k_dtype == Q8_0 {
                            fa.attn_k_kq_soa = Some(q8_0_kq_view(&pair));
                        }
                        fa.attn_k_soa = Some(pair);
                        arenas.push(a);
                        if fa.attn_k_dtype == Q4_0 { q4_0_tensors += 1; } else { q8_tensors += 1; }
                    } else if is_kquant(fa.attn_k_dtype) {
                        // Qwen3.6-pruned-v2 is the first GGUF that ships attn_k as a
                        // K-quant (Q4_K/Q5_K/Q6_K) rather than Q8_0. Without this arm
                        // `attn_k_kq_soa` stayed None while the AOS drop below emptied
                        // the packed pointer (kq_droppable_non_moe), leaving the K/V
                        // projection with no valid weight → null-ptr GPU page fault.
                        let (kq, a) = convert_kquant(&fa.attn_k, fa.attn_k_dtype, gpu)?;
                        fa.attn_k_kq_soa = Some(kq);
                        kq_arenas.push(a);
                        kquant_tensors += 1;
                    }
                    if soa_ok(fa.attn_v_dtype) {
                        let (pair, a) = convert_one(&fa.attn_v, fa.attn_v_dtype, gpu)?;
                        if fa.attn_v_dtype == Q8_0 {
                            fa.attn_v_kq_soa = Some(q8_0_kq_view(&pair));
                        }
                        fa.attn_v_soa = Some(pair);
                        arenas.push(a);
                        if fa.attn_v_dtype == Q4_0 { q4_0_tensors += 1; } else { q8_tensors += 1; }
                    } else if is_kquant(fa.attn_v_dtype) {
                        // See attn_k above — pruned-v2 ships attn_v as a K-quant too.
                        let (kq, a) = convert_kquant(&fa.attn_v, fa.attn_v_dtype, gpu)?;
                        fa.attn_v_kq_soa = Some(kq);
                        kq_arenas.push(a);
                        kquant_tensors += 1;
                    }
                    // attn_output: Q5_K × 10 in Qwen3.6 Q4_K_M.
                    if soa_ok(fa.attn_output_dtype) {
                        let (pair, a) = convert_one(&fa.attn_output, fa.attn_output_dtype, gpu)?;
                        if fa.attn_output_dtype == Q8_0 {
                            fa.attn_output_kq_soa = Some(q8_0_kq_view(&pair));
                        }
                        fa.attn_output_soa = Some(pair);
                        arenas.push(a);
                        if fa.attn_output_dtype == Q4_0 { q4_0_tensors += 1; } else { q8_tensors += 1; }
                    } else if is_kquant(fa.attn_output_dtype) {
                        let (kq, a) = convert_kquant(&fa.attn_output, fa.attn_output_dtype, gpu)?;
                        fa.attn_output_kq_soa = Some(kq);
                        kq_arenas.push(a);
                        kquant_tensors += 1;
                    }
                }
                fa._soa_arenas = arenas;
                {
                    fa._kq_soa_arenas = kq_arenas;
                }
                fa_count += 1;
            }

            // MoE routed expert tensors (gate_exps / up_exps / down_exps).
            // Q4_0-pure => SOA-split into 2-view (scales, values).
            // Q4_K => `Q4kSoaExperts` (4-view: d, dmin, scales, qs).
            // Q6_K => `Q6kSoaExperts` (4-view: ql, qh, scales, d).
            {
                let moe = &mut layer.moe;
                let mut arenas = Vec::new();
                if moe.gate_exp_dtype == Q4_0 {
                    let (pair, a) = convert_one(&moe.gate_exps, Q4_0, gpu)?;
                    moe.gate_exps_soa = Some(pair);
                    arenas.push(a);
                    q4_0_tensors += 1;
                }
                if moe.up_exp_dtype == Q4_0 {
                    let (pair, a) = convert_one(&moe.up_exps, Q4_0, gpu)?;
                    moe.up_exps_soa = Some(pair);
                    arenas.push(a);
                    q4_0_tensors += 1;
                }
                if moe.down_exp_dtype == Q4_0 {
                    let (pair, a) = convert_one(&moe.down_exps, Q4_0, gpu)?;
                    moe.down_exps_soa = Some(pair);
                    arenas.push(a);
                    q4_0_tensors += 1;
                }
                moe._exps_soa_arenas = arenas;

                // Q4_K SOA conversion for routed gate/up experts. Downloads AOS
                // bytes from GPU to host, splits into 4-view SOA via
                // `Q4kSoaExperts::convert_moe_q4k_to_soa`, and re-uploads.
                // One-time init cost (only at model load). The SOA layout
                // enables `laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_bf16in`
                // on the decode hot path (aligned block_load vs AOS stride).
                // Detect Gemma 4's fused gate+up Q4_K tensor by the
                // empty `up_exps` view; skip the Qwen split-Q4_K paths in
                // that case so they don't convert the fused tensor with
                // the wrong (halved) dims. The fused arm runs further down.
                let is_gemma_fused_q4k =
                    moe.gate_exp_dtype == Q4_K
                    && moe.gate_exps.len() > 0
                    && moe.up_exps.len() == 0;
                if !is_gemma_fused_q4k && moe.gate_exp_dtype == Q4_K && moe.gate_exps.len() > 0 {
                    let mut host_buf = try_host_zeroed(moe.gate_exps.len(), "MoE gate_exps AOS staging")?;
                    moe.gate_exps.copy_to_host(&mut host_buf)?;
                    moe.gate_exps_q4k_soa = Some(Q4kSoaExperts::convert_moe_q4k_to_soa(
                        &host_buf, model_n_experts, model_intermediate, model_hidden, gpu)?);
                    kquant_tensors += 1;
                }
                if moe.up_exp_dtype == Q4_K && moe.up_exps.len() > 0 {
                    let mut host_buf = try_host_zeroed(moe.up_exps.len(), "MoE up_exps AOS staging")?;
                    moe.up_exps.copy_to_host(&mut host_buf)?;
                    moe.up_exps_q4k_soa = Some(Q4kSoaExperts::convert_moe_q4k_to_soa(
                        &host_buf, model_n_experts, model_intermediate, model_hidden, gpu)?);
                    kquant_tensors += 1;
                }

                // Q5_K SOA conversion for routed gate/up experts (Q5_K_M models).
                // Mirrors the Q4_K path but uses the 5-view SOA layout
                // (d, dmin, scales, qh, qs). Qwen3.6 Q5_K_M ships 40 layers ×
                // {gate, up} as Q5_K.
                if moe.gate_exp_dtype == Q5_K && moe.gate_exps.len() > 0 {
                    let mut host_buf = try_host_zeroed(moe.gate_exps.len(), "MoE gate_exps AOS staging")?;
                    moe.gate_exps.copy_to_host(&mut host_buf)?;
                    moe.gate_exps_q5k_soa = Some(Q5kSoaExperts::convert_moe_q5k_to_soa(
                        &host_buf, model_n_experts, model_intermediate, model_hidden, gpu)?);
                    kquant_tensors += 1;
                }
                if moe.up_exp_dtype == Q5_K && moe.up_exps.len() > 0 {
                    let mut host_buf = try_host_zeroed(moe.up_exps.len(), "MoE up_exps AOS staging")?;
                    moe.up_exps.copy_to_host(&mut host_buf)?;
                    moe.up_exps_q5k_soa = Some(Q5kSoaExperts::convert_moe_q5k_to_soa(
                        &host_buf, model_n_experts, model_intermediate, model_hidden, gpu)?);
                    kquant_tensors += 1;
                }

                // Q4_K / Q6_K SOA conversion for routed down experts.
                // Down projection shape: [hidden_size, intermediate] = [2048, 512]
                // per expert (nrows=hidden_size, ncols=intermediate — REVERSED
                // from gate/up which are [intermediate, hidden]).
                // GGUF facts: ffn_down_exps is Q4_K x 20 + Q6_K x 20 layers.
                if moe.down_exp_dtype == Q4_K && moe.down_exps.len() > 0 {
                    let mut host_buf = try_host_zeroed(moe.down_exps.len(), "MoE down_exps AOS staging")?;
                    moe.down_exps.copy_to_host(&mut host_buf)?;
                    moe.down_exps_q4k_soa = Some(Q4kSoaExperts::convert_moe_q4k_to_soa(
                        &host_buf, model_n_experts, model_hidden, model_intermediate, gpu)?);
                    kquant_tensors += 1;
                }
                if moe.down_exp_dtype == Q6_K && moe.down_exps.len() > 0 {
                    let mut host_buf = try_host_zeroed(moe.down_exps.len(), "MoE down_exps AOS staging")?;
                    moe.down_exps.copy_to_host(&mut host_buf)?;
                    moe.down_exps_q6k_soa = Some(Q6kSoaExperts::convert_moe_q6k_to_soa(
                        &host_buf, model_n_experts, model_hidden, model_intermediate, gpu)?);
                    kquant_tensors += 1;
                }
                // Q5_K SOA conversion for routed down experts. Needed on
                // UD-Q4_K_M where ffn_down_exps is shipped as Q5_K instead
                // of the Q6_K used by the reference Q4_K_M quant.
                // Down shape matches gate/up orientation reversed:
                // [n_experts, hidden, intermediate] per GGUF.
                if moe.down_exp_dtype == Q5_K && moe.down_exps.len() > 0 {
                    let mut host_buf = try_host_zeroed(moe.down_exps.len(), "MoE down_exps AOS staging")?;
                    moe.down_exps.copy_to_host(&mut host_buf)?;
                    moe.down_exps_q5k_soa = Some(Q5kSoaExperts::convert_moe_q5k_to_soa(
                        &host_buf, model_n_experts, model_hidden, model_intermediate, gpu)?);
                    kquant_tensors += 1;
                }
                // Q8_0 SOA conversion for routed down experts — the 3 anomalous
                // Q5_K_M layers with Q8_0-down (instead of Q6_K). Converts to the
                // batched SOA layout consumed by
                // `laiath_esimd_dequant_matvec_q8_0_soa_batched_perbatch{,_m}`,
                // replacing the per-expert AOS `laiath_esimd_dequant_matvec_q8_0`
                // loop that previously required a host-side `q.wait()`.
                if moe.down_exp_dtype == Q8_0 && moe.down_exps.len() > 0 {
                    let mut host_buf = try_host_zeroed(moe.down_exps.len(), "MoE down_exps AOS staging")?;
                    moe.down_exps.copy_to_host(&mut host_buf)?;
                    moe.down_exps_q8_0_soa = Some(Q8SoaExperts::convert_moe_q8_0_to_soa(
                        &host_buf, model_n_experts, model_hidden, model_intermediate, gpu)?);
                    q8_tensors += 1;
                }

                // ----- Gemma 4 routed-expert SOA conversion -----
                //
                // Gemma 4 26B-A4B ships:
                //   ffn_gate_up_exps.weight: Q4_K, fused [hidden, 2*moe_intermediate, n_experts]
                //   ffn_down_exps.weight:    Q5_1 on layers 0..28 / Q8_0 on layer 29
                //
                // The Q4_K loader stashed the fused tensor in `moe.gate_exps`
                // with `gate_exp_dtype == Q4_K` AND `up_exps` empty (Gemma's
                // `gate_exp_dtype == up_exp_dtype` invariant). Detect this
                // Gemma layout by the empty `up_exps` view to avoid colliding
                // with the Qwen split-Q4_K path above (which sets gate_exps
                // and up_exps separately).
                const Q5_1: u32 = 7;
                let is_gemma_fused_gate_up =
                    moe.gate_exp_dtype == Q4_K
                    && moe.gate_exps.len() > 0
                    && moe.up_exps.len() == 0;
                if is_gemma_fused_gate_up {
                    // The fused tensor's nrows is 2*moe_intermediate (gate
                    // half + up half stacked). Read the dense_mlp_intermediate
                    // from the gemma4 config; for the routed experts we want
                    // the MoE intermediate (= moe.intermediate_size = 704).
                    let routed_intermediate = model_intermediate;
                    let fused_nrows = 2 * routed_intermediate;
                    let mut host_buf = try_host_zeroed(moe.gate_exps.len(), "MoE gate_exps AOS staging")?;
                    moe.gate_exps.copy_to_host(&mut host_buf)?;
                    moe.gate_up_exps_q4k_soa = Some(Q4kSoaExperts::convert_moe_q4k_to_soa(
                        &host_buf, model_n_experts, fused_nrows, model_hidden, gpu)?);
                    kquant_tensors += 1;
                    // Take care: `gate_covered`/`down_covered` below currently
                    // does NOT recognize `gate_up_exps_q4k_soa` as covering the
                    // fused tensor. We skip the AOS-drop for gate_exps in this
                    // case by clearing manually here so the dedup loop's
                    // gate_covered check passes.
                    // (We do that explicitly below — see Gemma fused arm.)
                }
                // Q5_1 SOA conversion for routed down experts (Gemma 4 layers
                // 0..28). Down shape is [n_experts, hidden, intermediate]
                // (nrows=hidden_size, ncols=intermediate — same orientation as
                // the existing Q4_K/Q6_K down arm above).
                if moe.down_exp_dtype == Q5_1 && moe.down_exps.len() > 0 {
                    let mut host_buf = try_host_zeroed(moe.down_exps.len(), "MoE down_exps AOS staging")?;
                    moe.down_exps.copy_to_host(&mut host_buf)?;
                    moe.down_exps_q5_1_soa = Some(Q5_1SoaExperts::convert_moe_q5_1_to_soa(
                        &host_buf, model_n_experts, model_hidden, model_intermediate, gpu)?);
                    q8_tensors += 1; // count under the Q4_0/Q8_0 family for telemetry
                }
            }

            // ----- Gemma 4 dense MLP SOA (Q8_0) -----
            //
            // The always-on dense MLP ships {ffn_gate, ffn_up, ffn_down}.weight
            // as Q8_0 in the unsloth UD-Q4_K_M GGUF. Convert each to the same
            // 2-view SOA layout used by `convert_one` so dense_mlp_forward can
            // call the existing Q8_0 SOA matvec dispatcher. The packed AOS
            // bytes get dropped together with the other Q8_0 sources via the
            // existing `_soa_source_arena` deduplication step.
            if let Some(ref mut mlp) = layer.dense_mlp {
                let mut arenas = Vec::new();
                let mut kq_arenas: Vec<DeviceArena> = Vec::new();
                if soa_ok(mlp.gate_dtype) && mlp.gate.len() > 0 {
                    let (pair, a) = convert_one(&mlp.gate, mlp.gate_dtype, gpu)?;
                    mlp.gate_soa = Some(pair);
                    arenas.push(a);
                    if mlp.gate_dtype == Q4_0 { q4_0_tensors += 1; } else { q8_tensors += 1; }
                } else if is_kquant(mlp.gate_dtype) && mlp.gate.len() > 0 {
                    let (kq, a) = convert_kquant(&mlp.gate, mlp.gate_dtype, gpu)?;
                    mlp.gate_kq_soa = Some(kq);
                    kq_arenas.push(a);
                    kquant_tensors += 1;
                }
                if soa_ok(mlp.up_dtype) && mlp.up.len() > 0 {
                    let (pair, a) = convert_one(&mlp.up, mlp.up_dtype, gpu)?;
                    mlp.up_soa = Some(pair);
                    arenas.push(a);
                    if mlp.up_dtype == Q4_0 { q4_0_tensors += 1; } else { q8_tensors += 1; }
                } else if is_kquant(mlp.up_dtype) && mlp.up.len() > 0 {
                    let (kq, a) = convert_kquant(&mlp.up, mlp.up_dtype, gpu)?;
                    mlp.up_kq_soa = Some(kq);
                    kq_arenas.push(a);
                    kquant_tensors += 1;
                }
                if soa_ok(mlp.down_dtype) && mlp.down.len() > 0 {
                    let (pair, a) = convert_one(&mlp.down, mlp.down_dtype, gpu)?;
                    mlp.down_soa = Some(pair);
                    arenas.push(a);
                    if mlp.down_dtype == Q4_0 { q4_0_tensors += 1; } else { q8_tensors += 1; }
                } else if is_kquant(mlp.down_dtype) && mlp.down.len() > 0 {
                    let (kq, a) = convert_kquant(&mlp.down, mlp.down_dtype, gpu)?;
                    mlp.down_kq_soa = Some(kq);
                    kq_arenas.push(a);
                    kquant_tensors += 1;
                }
                mlp._soa_arenas = arenas;
                mlp._kq_soa_arenas = kq_arenas;
            }

            // MoE shared expert trio: Q8_0 / Q6_K / Q4_0 depending on model.
            // SOA only for Q4_0 / Q8_0; Q6_K stays packed and uses its own kernel.
            // gate/up share `shexp_dtype`; down_shexp has its OWN dtype
            // (`down_shexp_dtype`) since pruned-v2 requantizes it to a
            // different K-quant than gate/up_shexp — never reuse `shexp_dtype`
            // for down_shexp's conversion.
            let moe = &mut layer.moe;
            {
                let mut shexp_arenas = Vec::new();
                let mut shexp_kq_arenas = Vec::new();
                // gate and up each use their own dtype (`shexp_dtype` /
                // `up_shexp_dtype`): qwen4exp mixes them per layer.
                let mut shexp_pair_done = false;
                if soa_ok(moe.shexp_dtype) {
                    let (pair_gate, a1) = convert_one(&moe.gate_shexp, moe.shexp_dtype, gpu)?;
                    if moe.shexp_dtype == Q8_0 {
                        moe.gate_shexp_kq_soa = Some(q8_0_kq_view(&pair_gate));
                    }
                    moe.gate_shexp_soa = Some(pair_gate);
                    shexp_arenas.push(a1);
                    if moe.shexp_dtype == Q4_0 { q4_0_tensors += 1; } else { q8_tensors += 1; }
                } else if moe.shexp_dtype == 12 && moe.up_shexp_dtype == 12 {
                    // Q4_K: plane-adjacent gate+up in one arena (WP-DK1 merged m=1 launch).
                    let (kq_gate, kq_up, a1) = soa_convert_q4k_pair(&moe.gate_shexp, &moe.up_shexp, gpu)?;
                    moe.gate_shexp_kq_soa = Some(kq_gate);
                    moe.up_shexp_kq_soa = Some(kq_up);
                    shexp_kq_arenas.push(a1);
                    kquant_tensors += 2;
                    shexp_pair_done = true;
                } else if is_kquant(moe.shexp_dtype) {
                    let (kq_gate, a1) = convert_kquant(&moe.gate_shexp, moe.shexp_dtype, gpu)?;
                    moe.gate_shexp_kq_soa = Some(kq_gate);
                    shexp_kq_arenas.push(a1);
                    kquant_tensors += 1;
                }
                if shexp_pair_done {
                } else if soa_ok(moe.up_shexp_dtype) {
                    let (pair_up, a2) = convert_one(&moe.up_shexp, moe.up_shexp_dtype, gpu)?;
                    if moe.up_shexp_dtype == Q8_0 {
                        moe.up_shexp_kq_soa = Some(q8_0_kq_view(&pair_up));
                    }
                    moe.up_shexp_soa = Some(pair_up);
                    shexp_arenas.push(a2);
                    if moe.up_shexp_dtype == Q4_0 { q4_0_tensors += 1; } else { q8_tensors += 1; }
                } else if is_kquant(moe.up_shexp_dtype) {
                    let (kq_up, a2) = convert_kquant(&moe.up_shexp, moe.up_shexp_dtype, gpu)?;
                    moe.up_shexp_kq_soa = Some(kq_up);
                    shexp_kq_arenas.push(a2);
                    kquant_tensors += 1;
                }
                if soa_ok(moe.down_shexp_dtype) {
                    let (pair_down, a3) = convert_one(&moe.down_shexp, moe.down_shexp_dtype, gpu)?;
                    if moe.down_shexp_dtype == Q8_0 {
                        moe.down_shexp_kq_soa = Some(q8_0_kq_view(&pair_down));
                    }
                    moe.down_shexp_soa = Some(pair_down);
                    shexp_arenas.push(a3);
                    if moe.down_shexp_dtype == Q4_0 { q4_0_tensors += 1; } else { q8_tensors += 1; }
                } else if is_kquant(moe.down_shexp_dtype) {
                    let (kq_down, a3) = convert_kquant(&moe.down_shexp, moe.down_shexp_dtype, gpu)?;
                    moe.down_shexp_kq_soa = Some(kq_down);
                    shexp_kq_arenas.push(a3);
                    kquant_tensors += 1;
                }
                moe._shexp_soa_arenas = shexp_arenas;
                moe._shexp_kq_soa_arenas = shexp_kq_arenas;
            }

            // int4-pure: release this layer's AOS source arena immediately after its SOA copies are built
            // (peak memory ~1x + one layer instead of 2x); see `drop_layer_source_arenas`.
            freed_bytes += drop_layer_source_arenas(layer);
        }

        // lm_head (output.weight) — the single largest matvec per decode step.
        // [vocab_size, hidden_size] e.g. [248320, 2048] -> ~272 MB Q4_0 or
        // ~407 MB Q6_K. Qwen3.6 Q4_K_M has `output.weight = Q6_K` per GGUF facts.
        {
            if soa_ok(self.output_dtype) {
                let (pair, arena) = convert_one(&self.output, self.output_dtype, gpu)?;
                // Q8_0 LM head → populate KQuantSoa::Q8_0 variant for bf16in dispatch.
                // (Q4_K_M's LM head is Q6_K, but other models may ship Q8_0 LM heads;
                // forward-compat for Phase-2 step 1.)
                if self.output_dtype == Q8_0 {
                    self.output_kq_soa = Some(q8_0_kq_view(&pair));
                }
                self.output_soa = Some(pair);
                self._output_soa_arena = Some(arena);
                if self.output_dtype == Q4_0 { q4_0_tensors += 1; } else { q8_tensors += 1; }
            } else if is_kquant(self.output_dtype) {
                let (kq, arena) = convert_kquant(&self.output, self.output_dtype, gpu)?;
                self.output_kq_soa = Some(kq);
                self._output_kq_soa_arena = Some(arena);
                kquant_tensors += 1;
            }
            // Drop packed lm_head — all decode paths now use SOA.
            if self.output_kq_soa.is_some() || self.output_soa.is_some() {
                self.output = DeviceView::empty();
                if let Some(a) = self._output_packed_arena.take() {
                    freed_bytes += a.capacity();
                    memtrace_free!(scope = "weights.output_packed_arena", bytes = a.capacity(), device = "gpu");
                }
                // Tied-embedding archs (e.g. Gemma 4): the LM-head AOS bytes
                // ARE the token_embd bytes (output was a borrow_raw of
                // token_embd at load time), held in `_token_embd_arena`. Once
                // the SOA shadow is built, the host-side `token_embd_cpu` Vec
                // is the only path the embed_lookup function reads (forward
                // path uses CPU dequant + a single H2D). The device-side AOS
                // is dead weight after this point. Saves ~415 MB on Gemma 4.
                //
                // Gated to Gemma 4 only because:
                //   - Qwen has a separate `output.weight` (not tied) →
                //     `_token_embd_arena.is_some()` but token_embd is NOT
                //     the LM head; freeing it would break embed_lookup if
                //     any future code reads device-side token_embd.
                //   - MTP path (mtp.rs:1809+, not used by Gemma 4) reads
                //     `main_weights.token_embd.as_ptr()` directly on device.
                //     Gemma 4 has no MTP head so this does not fire today.
                //
                // Override with `LAIATH_KEEP_TOKEN_EMBD=1` if a future change
                // re-introduces a device-side token_embd consumer.
                let is_gemma4_tied = self.config.is_gemma4()
                    && self._output_packed_arena.is_none()
                    && self._token_embd_arena.is_some()
                    && std::env::var("LAIATH_KEEP_TOKEN_EMBD").is_err();
                if is_gemma4_tied {
                    self.token_embd = DeviceView::empty();
                    if let Some(a) = self._token_embd_arena.take() {
                        freed_bytes += a.capacity();
                        memtrace_free!(scope = "weights.token_embd_arena", bytes = a.capacity(), device = "gpu");
                    }
                }
            }
        }

        // Task 2: convert gate_inp (f32 router) to bf16 for decode bf16 path.
        //
        // Skipped on Gemma 4: the Gemma 4 MoE router (moe_gemma4.rs:188)
        // reads the f32 proj directly via `router.proj.as_ptr()`, never
        // touching `gate_inp_bf16`. The bf16 shadow is dead weight there
        // (~720 KB × 30 layers ≈ 21 MB resident, plus the per-layer
        // `gpu.alloc + f32_to_bf16_copy` cost at load).
        let want_gate_inp_bf16 = crate::model::bf16_act::is_enabled()
            && !self.config.is_gemma4();
        if want_gate_inp_bf16 {
            for layer in self.layers.iter_mut() {
                let n = layer.moe.gate_inp.len();
                if n > 0 {
                    let bf16_buf = gpu.alloc::<u16>(n)?;
                    let rc = unsafe {
                        laiath_kernels::elementwise_q4_0::laiath_esimd_f32_to_bf16_copy(
                            layer.moe.gate_inp.as_ptr() as *const f32,
                            bf16_buf.as_mut_ptr(),
                            n as i32,
                        )
                    };
                    if rc != 0 { return Err(anyhow::anyhow!("gate_inp bf16 conversion failed")); }
                    layer.moe.gate_inp_bf16 = Some(bf16_buf);
                }
            }
        }

        // Gemma 4 bf16 router: convert each layer's f32 router `proj`
        // ([hidden, n_experts]) to a bf16 copy so prefill can run the router
        // as a bf16-weight oneDNN GEMM (halves router weight DRAM traffic —
        // measured #4 prefill kernel, 7.49% of device time). Gated behind
        // `LAIATH_GEMMA4_BF16_ROUTER=1` so the default path stays on the f32
        // matvec (proj_bf16 == None → no extra resident memory, dispatch
        // unchanged). bf16 router weight is LOSSY vs f32; accepted because the
        // router is an argmax-of-top-8 selector and bf16 rounding rarely flips
        // expert picks.
        let want_gemma4_bf16_router = self.config.is_gemma4()
            && std::env::var("LAIATH_GEMMA4_BF16_ROUTER").ok().as_deref() == Some("1");
        if want_gemma4_bf16_router {
            for layer in self.layers.iter_mut() {
                if let Some(router) = layer.gemma4_router.as_mut() {
                    let n = router.proj.len(); // f32 element count = hidden * n_experts
                    if n > 0 {
                        let bf16_buf = gpu.alloc::<u16>(n)?;
                        let rc = unsafe {
                            laiath_kernels::elementwise_q4_0::laiath_esimd_f32_to_bf16_copy(
                                router.proj.as_ptr(),
                                bf16_buf.as_mut_ptr(),
                                n as i32,
                            )
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("Gemma4 router proj bf16 conversion failed")); }
                        router.proj_bf16 = Some(bf16_buf);
                    }
                }
            }
        }

        // Round-9 Phase 9B: convert ssm_alpha / ssm_beta (f32, Qwen3.6) to
        // bf16 for the prefill oneDNN bf16 GEMM path. Truncation is lossless
        // when the input is already bf16-round-tripped. Decode path reads f32
        // ssm_alpha/ssm_beta unmodified — only added on Qwen3.6 (dtype==0).
        // Disabled by setting LAIATH_BF16_GDN_AB=0 (skip bf16 weight alloc;
        // dispatch falls back to f32 batched matvec).
        let bf16_gdn_ab_enabled = crate::model::bf16_act::is_enabled()
            && std::env::var("LAIATH_BF16_GDN_AB").ok().as_deref() != Some("0");
        if bf16_gdn_ab_enabled {
            for layer in self.layers.iter_mut() {
                if let Some(gdn) = layer.gdn.as_mut() {
                    if gdn.ssm_alpha_dtype == 0 {
                        let n = gdn.ssm_alpha.len() / 4; // f32 bytes → elements
                        if n > 0 {
                            let bf16_buf = gpu.alloc::<u16>(n)?;
                            let rc = unsafe {
                                laiath_kernels::elementwise_q4_0::laiath_esimd_f32_to_bf16_copy(
                                    gdn.ssm_alpha.as_ptr() as *const f32,
                                    bf16_buf.as_mut_ptr(),
                                    n as i32,
                                )
                            };
                            if rc != 0 { return Err(anyhow::anyhow!("ssm_alpha bf16 conversion failed")); }
                            gdn.ssm_alpha_bf16 = Some(bf16_buf);
                        }
                    }
                    if gdn.ssm_beta_dtype == 0 {
                        let n = gdn.ssm_beta.len() / 4;
                        if n > 0 {
                            let bf16_buf = gpu.alloc::<u16>(n)?;
                            let rc = unsafe {
                                laiath_kernels::elementwise_q4_0::laiath_esimd_f32_to_bf16_copy(
                                    gdn.ssm_beta.as_ptr() as *const f32,
                                    bf16_buf.as_mut_ptr(),
                                    n as i32,
                                )
                            };
                            if rc != 0 { return Err(anyhow::anyhow!("ssm_beta bf16 conversion failed")); }
                            gdn.ssm_beta_bf16 = Some(bf16_buf);
                        }
                    }
                    // Round-71: fuse α+β into single bf16 weight for N=64 matmul.
                    // Only when BOTH ssm_alpha_bf16 and ssm_beta_bf16 exist AND
                    // LAIATH_GDN_AB_FUSED=1 is set.
                    let ab_fused_enabled = std::env::var("LAIATH_GDN_AB_FUSED")
                        .map(|v| v == "1")
                        .unwrap_or(false);
                    if ab_fused_enabled && gdn.ssm_alpha_bf16.is_some() && gdn.ssm_beta_bf16.is_some() {
                        let alpha_buf = gdn.ssm_alpha_bf16.as_ref().unwrap();
                        let beta_buf = gdn.ssm_beta_bf16.as_ref().unwrap();
                        let n_alpha = alpha_buf.len();
                        let n_beta = beta_buf.len();
                        if n_alpha == n_beta {
                            // Allocate fused buffer: [2*n_v_heads, hidden] bf16.
                            let fused = gpu.alloc::<u16>(n_alpha + n_beta)?;
                            // Copy α into first half, β into second half via D2D memcpy.
                            unsafe {
                                let rc1 = laiath_kernels::gpu::laiath_gpu_memcpy_d2d(
                                    fused.as_mut_ptr() as *mut u8,
                                    alpha_buf.as_ptr() as *const u8,
                                    (n_alpha * std::mem::size_of::<u16>()) as i64,
                                );
                                if rc1 != 0 { anyhow::bail!("R71 alphabeta α D2D rc={rc1}"); }
                                let rc2 = laiath_kernels::gpu::laiath_gpu_memcpy_d2d(
                                    fused.as_mut_ptr().add(n_alpha) as *mut u8,
                                    beta_buf.as_ptr() as *const u8,
                                    (n_beta * std::mem::size_of::<u16>()) as i64,
                                );
                                if rc2 != 0 { anyhow::bail!("R71 alphabeta β D2D rc={rc2}"); }
                            }
                            gdn.ssm_alphabeta_bf16 = Some(fused);
                        }
                    }
                }
            }
        }

        // --- Weight deduplication (int4-pure): per-layer dedup already done above ---
        // The loop body releases each layer's _soa_source_arena immediately after
        // SOA conversion (with the `shexp_needs_aos` Q4_K_M Q8_0-shexp guard to
        // prevent dangling AOS pointers), keeping peak memory at ~1x model size
        // + 1 layer overhead instead of 2x. Only the freed_bytes summary log
        // remains here.
        {
            if freed_bytes > 0 {
                eprintln!("[weights] Freed {:.1} MB of redundant AOS weight data (SOA copies retained)",
                    freed_bytes as f64 / 1024.0 / 1024.0);
            }
        }

        eprintln!(
            "[weights] SOA-converted {} GDN + {} FA layers + shexp trio + lm_head \
             ({} Q8_0 tensors, {} Q4_0 tensors, {} K-quant tensors, {:.1}s)",
            gdn_count, fa_count, q8_tensors, q4_0_tensors, kquant_tensors,
            t0.elapsed().as_secs_f64());

        // Bulk retag: SOA-converted weight buffers were allocated via
        // GpuDevice::alloc (Tag::Other) without per-callsite memtrace_alloc!
        // coverage. After all loading + SOA conversion + arena dedup, the
        // remaining `Tag::Other` current bytes minus a small baseline (~100 MB
        // for runtime scratch) is all permanent weight data. Retag it to
        // Tag::Weights so the per-tag breakdown is accurate.
        {
            use laiath_kernels::vram_tracker::{self, Tag};
            let per_tag = vram_tracker::snapshot_by_tag();
            let weights_cur = per_tag[Tag::Weights as usize].1;
            let other_cur = per_tag[Tag::Other as usize].1;
            // Everything in Other at this point (post-dedup) is permanent
            // weight data (SOA buffers, K-quant SOA, etc.) that should be
            // classified as Weights.
            if other_cur > 0 {
                vram_tracker::retag(other_cur, Tag::Other, Tag::Weights);
            }
            let total_weights_mb = (weights_cur + other_cur) as f64 / 1048576.0;
            eprintln!("[weights] vram_tracker retag: {:.1} MB classified as Tag::Weights", total_weights_mb);
        }

        Ok(())
    }

    /// Load a single layer on-demand. Uses CPU cache if preload_weights() was called.
    pub fn load_layer(&self, i: usize, gpu: &GpuDevice) -> Result<LayerWeights, anyhow::Error> {
        let t0 = Instant::now();
        let mut layer = load_layer_impl(i, self.layer_types[i], &self.gguf, gpu, self.weight_cache.as_ref(), None, /*skip_routed_experts=*/false)?;
        // Prefill always needs full expert weights; convert SOA directly from AOS.
        convert_layer_soa(&mut layer, gpu, self.n_experts, self.intermediate_size, self.hidden_size, None)?;
        let ms = t0.elapsed().as_millis();
        if laiath_diag::diag_env!("LAIATH_VERBOSE").is_ok() {
            eprintln!("[weights] Layer {i}/{} ({:?}) loaded ({:.1} MB, {}ms)",
                self.n_layers, self.layer_types[i],
                layer._arena.as_ref().map_or(0, |a| a.used()) as f64 / 1024.0 / 1024.0, ms);
        }
        Ok(layer)
    }

    /// Prefill layer load under MoE SSD-offload: routed experts come from the
    /// on-disk SOA store via `PrefillPrefetchPool` (no GGUF AOS read, no D2H
    /// round-trip), replacing the flat full-expert AOS reload that
    /// `load_layer` pays on every prefill chunk. Falls back to `load_layer`
    /// when SSD-offload is off.
    ///
    /// `seq_len`: the caller's chunk length. When short enough that
    /// `moe_forward_qwen` will NOT take the K-quant hybrid prefill path
    /// (`seq_len < moe_group_gemm_min_seq_len()`, utils.rs:1495 — the
    /// env-aware accessor, NOT the raw `MOE_GROUP_GEMM_MIN_SEQ_LEN` const, so
    /// `LAIATH_MOE_GGEMM_MIN_SEQ_LEN` answers the same question the consumer
    /// in `moe_forward_qwen` asks), whether the
    /// routed AOS bytes are still required depends on the routed gate/up
    /// dtype: dtypes with a fused SOA-capable kernel arm (Q4_0/Q4_K/Q5_K, see
    /// `moe_qwen::routed_gate_up_fused_ok`) reach the fused per-token arm at
    /// any seq_len and never dereference AOS; only dtypes without a fused arm
    /// fall to the per-expert dispatch arm, which reads routed AOS pointers
    /// directly and genuinely needs them loaded. For a non-resident layer
    /// (`self.layers.get(i) == None`) we conservatively require full AOS,
    /// since this is dead code in production today (all SMOE layers are
    /// resident) and not worth dtype-caching for.
    ///
    /// Resident-layer alias fast path: when `i` indexes an already-resident
    /// cached layer (`i < self.layers.len()`) and we're not in fold-debug mode
    /// or on the Gemma 4 arch (see the alias-branch guard below), the
    /// non-routed attn/GDN/FA/norm/shared-expert tensors are BYTE-IDENTICAL to
    /// what's already uploaded in `self.layers[i]` — reloading them from GGUF
    /// every prefill chunk is pure waste (measured ~35% of prefill_ms at 32K,
    /// ~70% at 1K). Instead of re-reading+re-uploading+re-converting, shallow-
    /// alias the resident layer's device views (`LayerWeights::alias`, borrows
    /// only, no H2D) and convert JUST the routed experts from the SOA
    /// prefetch pool. The returned `PrefillLayer<'a>` ties the borrow's
    /// lifetime to `&'a self` so the aliased views cannot outlive the
    /// resident layer they point into.
    pub fn load_layer_prefill(
        &self, i: usize, gpu: &GpuDevice, seq_len: usize,
    ) -> Result<PrefillLayer<'_>, anyhow::Error> {
        let short_chunk = seq_len < super::utils::moe_group_gemm_min_seq_len();
        let need_routed_aos = short_chunk && match self.layers.get(i) {
            Some(l) => !super::layers::moe_qwen::routed_gate_up_fused_ok(
                l.moe.gate_exp_dtype, l.moe.up_exp_dtype),
            None => true,
        };
        if !super::expert_ssd_store::moe_ssd_enabled() || need_routed_aos {
            return Ok(PrefillLayer::new(self.load_layer(i, gpu)?));
        }
        let t0 = Instant::now();
        if i < self.layers.len() && !self.fold_mode && !self.config.is_gemma4()
            && self.layers[i].moe.gate_exps.len() == 0 {
            // Alias path: borrow the resident layer's non-routed device
            // memory (no GGUF read, no H2D) and convert only the routed
            // experts from the pool — exactly the non-routed dispatch state
            // SMOE-off prefill already consumes today via
            //
            // The extra `gate_exps.len() == 0` guard makes explicit what was
            // otherwise only true because ModelWeights::load() happens to be
            // the loader in production: under LAIATH_STREAM_WEIGHTS (load_global
            // + cache_all_layers), resident layers can carry populated routed
            // AOS. This branch must only alias layers that were genuinely
            // loaded skip-routed, or `convert_routed_soa_from_prefetched`
            // would be attaching pooled SOA on top of a layer whose routed
            // AOS state the rest of this function doesn't expect.
            // `convert_layers_q8_to_soa` (run once at startup).
            let mut layer = self.layers[i].alias();
            let t_take = Instant::now();
            let soa = self.with_prefill_pool(|pool| {
                pool.request(i);
                pool.request(i + 1);
                pool.take(i)
            })?;
            let take_wait_ms = t_take.elapsed().as_millis();
            let t_convert = Instant::now();
            convert_routed_soa_from_prefetched(
                &mut layer.moe, gpu, self.n_experts, self.intermediate_size, self.hidden_size,
                /*is_gemma_fused_q4k=*/false, &soa,
            )?;
            let convert_ms = t_convert.elapsed().as_millis();
            let ms = t0.elapsed().as_millis();
            if laiath_diag::diag_env!("LAIATH_VERBOSE").is_ok() {
                eprintln!("[weights] Layer {i}/{} ({:?}) aliased resident non-routed + pooled routed SOA ({ms}ms)",
                    self.n_layers, self.layer_types[i]);
                eprintln!("[prefill-pool] layer={i} chunk_seq_len={seq_len} take_wait_ms={take_wait_ms} convert_ms={convert_ms}");
            }
            return Ok(PrefillLayer::new(layer));
        }
        // Fallback: streaming/fold/gemma4 (or non-resident `i`) — full reload
        // of non-routed tensors + pooled routed SOA conversion, same as before
        // this change.
        let mut layer = load_layer_impl(i, self.layer_types[i], &self.gguf, gpu, self.weight_cache.as_ref(), None, /*skip_routed_experts=*/true)?;
        let t_take = Instant::now();
        let soa = self.with_prefill_pool(|pool| {
            pool.request(i);
            pool.request(i + 1);
            pool.take(i)
        })?;
        let take_wait_ms = t_take.elapsed().as_millis();
        let t_convert = Instant::now();
        convert_layer_soa(&mut layer, gpu, self.n_experts, self.intermediate_size, self.hidden_size, Some(&soa))?;
        let convert_ms = t_convert.elapsed().as_millis();
        let ms = t0.elapsed().as_millis();
        if laiath_diag::diag_env!("LAIATH_VERBOSE").is_ok() {
            eprintln!("[weights] Layer {i}/{} ({:?}) loaded via prefill prefetch pool ({:.1} MB, {}ms)",
                self.n_layers, self.layer_types[i],
                layer._arena.as_ref().map_or(0, |a| a.used()) as f64 / 1024.0 / 1024.0, ms);
            eprintln!("[prefill-pool] layer={i} chunk_seq_len={seq_len} take_wait_ms={take_wait_ms} convert_ms={convert_ms}");
        }
        Ok(PrefillLayer::new(layer))
    }

    /// Like `load_layer`, but separately times the two phases the offloaded
    /// decode path pays every token: (1) the GGUF read + H2D weight upload
    /// (`load_layer_impl`), and (2) the AOS->SOA re-conversion of attention +
    /// all MoE experts (`convert_layer_soa`). A `gpu.sync()` is inserted between
    /// them so each duration reflects retired GPU work, not just enqueue time.
    /// Used only by the `LAIATH_PROFILE` decode profiler to attribute the
    /// offload-reload cost (#528 perf investigation). Adds one extra sync vs
    /// `load_layer`; do NOT use on the non-profiled hot path.
    ///
    /// Intentionally NOT updated with `load_layer_prefill`'s resident-layer
    /// alias fast path: this profiler always measures the full reload +
    /// pooled-SOA-conversion cost (deliberately a different path from what
    /// prefill now actually takes for resident layers), so its numbers keep
    /// meaning as an upper-bound offload-reload baseline.
    pub fn load_layer_timed(
        &self, i: usize, gpu: &GpuDevice,
    ) -> Result<(LayerWeights, std::time::Duration, std::time::Duration), anyhow::Error> {
        let t0 = Instant::now();
        // Pass `moe_ssd_enabled()` here (not a hardcoded `false`): the
        // `prefetched` arm below assumes the AOS routed-expert views are
        // always empty (weights.rs:1537-1542 contract), which is only true
        // when `load_layer_impl` was told to skip them. Profiling with a
        // hardcoded `false` measured a different (AOS-populated) path than
        // prefill actually runs under SSD-offload.
        let mut layer = load_layer_impl(i, self.layer_types[i], &self.gguf, gpu, self.weight_cache.as_ref(), None, super::expert_ssd_store::moe_ssd_enabled())?;
        gpu.sync();
        let upload = t0.elapsed();
        let t1 = Instant::now();
        if super::expert_ssd_store::moe_ssd_enabled() {
            let soa = self.with_prefill_pool(|pool| {
                pool.request(i);
                pool.request(i + 1);
                pool.take(i)
            })?;
            convert_layer_soa(&mut layer, gpu, self.n_experts, self.intermediate_size, self.hidden_size, Some(&soa))?;
        } else {
            convert_layer_soa(&mut layer, gpu, self.n_experts, self.intermediate_size, self.hidden_size, None)?;
        }
        gpu.sync();
        let soa = t1.elapsed();
        Ok((layer, upload, soa))
    }

    /// #579 item 3 — computed decode peak-USM accounting for the
    /// expert-offload path. Replaces the former magic constants
    /// (`3967 + 645·C` over a `12_800` MB ceiling, hand-fit to the B390).
    /// Each term is derived from sizes queryable before decode:
    ///
    ///   marginal_per_cached  = real per-cached-layer resident device bytes
    ///                          (`layer0_size`, from GGUF tensor metadata +
    ///                          SOA-shadow disposition — same figure the budget
    ///                          already uses), NOT a literal 645 MB.
    ///   fixed_overhead       = global arena already in use
    ///                          + the ExpertCache VRAM pool
    ///                          (`LAIATH_DECODE_EXPERT_CACHE_MB`, default 1024)
    ///                          + a documented KV/SDP-scratch reserve. The KV
    ///                          pool + per-step decode scratch depend on
    ///                          max_ctx / kv_format / page_size, which are NOT
    ///                          known at `cache_all_layers` time, so this one
    ///                          term stays an explicit, named reserve
    ///                          (`LAIATH_DECODE_SCRATCH_RESERVE_MB`, default
    ///                          sized to the measured B390 transient) rather
    ///                          than being silently folded into a lump constant.
    ///   safe_ceiling         = a safe FRACTION of the queried device global
    ///                          memory (`LAIATH_SAFE_USM_MB` override), treating
    ///                          the per-GPU corruption cliff as a capability,
    ///                          not the literal 12_800.
    ///
    /// VALIDATION ANCHOR (must stay consistent): on B390 with the default
    /// 1024 MB ExpertCache, the measured peak was C=10 → 10417 MB … C=15 →
    /// 13643 MB (≈ 3967 + 645·C), clean at C≤13, corrupting at C=15. The
    /// computed terms below reproduce that fit to within the per-layer size
    /// (layer0_size ≈ 645 MB for 35B-A3B UD-Q4_K_M) and a ~2.3 GB combined
    /// arena+ExpertCache+scratch overhead, and the 12_800 ceiling falls out as
    /// ~0.78 × the 16.4 GB reported global memory.
    fn decode_peak_usm_model(
        &self,
        gpu: &GpuDevice,
        layer0_size: usize,
        global_used: usize,
    ) -> PeakUsmModel {
        let mb = 1024 * 1024usize;
        // Safe ceiling: fraction of queried device memory, env-overridable.
        // 0.78 reproduces the B390's empirically-safe ~12.8 GB of its ~16.4 GB.
        let global = gpu.global_mem_size() as usize;
        let safe_ceiling_bytes = std::env::var("LAIATH_SAFE_USM_MB")
            .ok().and_then(|v| v.parse::<usize>().ok())
            .map(|m| m * mb)
            .unwrap_or((global as f64 * 0.78) as usize);

        // Per-cached-layer marginal device cost. This is NOT `layer0_size` (the
        // raw GGUF weight bytes, ~504 MB for 35B-A3B): each cached layer also
        // keeps a resident SOA shadow (convert_layer_soa — "Freed redundant AOS,
        // SOA copies retained") plus its share of the per-step transient, which
        // the B390 measurement captured as ~645 MB/layer (slope of C=10→10417 /
        // C=15→13643). Using the raw 504 MB here UNDER-budgets and re-creates
        // the silent-corruption bug #3 exists to kill. So the marginal cost is
        // `max(layer0_size, measured_floor)`: the GGUF-derived size scales to
        // other models, but it can never drop below the validated B390 floor.
        // (#3's value is the GUARD + queryable ceiling + named terms — not
        // discarding a correct calibration for a smaller naive number.)
        let measured_floor_per_layer = std::env::var("LAIATH_MARGINAL_PER_CACHED_MB")
            .ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(645) * mb;
        let marginal_per_cached_bytes = layer0_size.max(measured_floor_per_layer);

        // ExpertCache pool (same default the lazy builder uses).
        let expert_cache_bytes = std::env::var("LAIATH_DECODE_EXPERT_CACHE_MB")
            .ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1024) * mb;
        // KV pool + per-step decode/OSCAR SDP scratch + driver/OS base: depends
        // on max_ctx/kv_format/page_size (NOT known at cache time), so it is an
        // explicit named reserve. The B390 fit puts total fixed overhead at
        // ~3967 MB (intercept of the peak line); subtracting the live arena and
        // the ExpertCache pool leaves the KV/scratch/driver remainder. Floor the
        // *total* fixed overhead at the measured 3967 MB so the queryable parts
        // can only push it HIGHER, never below the validated calibration.
        let measured_fixed_floor = std::env::var("LAIATH_FIXED_OVERHEAD_MB")
            .ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(3967) * mb;
        let derived_fixed = global_used + expert_cache_bytes;
        PeakUsmModel {
            safe_ceiling_bytes,
            fixed_overhead_bytes: derived_fixed.max(measured_fixed_floor),
            marginal_per_cached_bytes,
        }
    }

    /// Cache as many layers as possible into GPU shared memory for fast decode.
    ///
    /// Uses GPU global memory size to compute a safe budget, reserving headroom
    /// for scratch buffers and one offload layer during inference.
    /// Drops the CPU weight cache afterward to reclaim ~20GB of CPU RAM.
    pub fn cache_all_layers(&mut self, gpu: &GpuDevice) -> Result<(), anyhow::Error> {
        if !self.layers.is_empty() {
            return Ok(()); // already cached (full-load mode)
        }
        let t0 = Instant::now();

        // Estimate per-layer size from GGUF tensor metadata
        let layer0_size = estimate_layer_bytes(&self.gguf, 0, self.layer_types[0]);
        // Reserve: global arena + scratch (~400MB) + 1 offload layer + OS/driver
        // headroom. The headroom must cover everything allocated AFTER layer
        // caching: the GDN state pool (~1.6 GB), and — under the paged backend —
        // the shared KV pools + per-step decode/OSCAR scratch. The flat 2 GB was
        // tuned before those pools grew; under paged it under-reserved, pushing
        // peak device USM past the B390's hard ~16.4 GB cap, where allocations
        // corrupt via bad page migration instead of failing (#528 garbage-token
        // bug). Reserve 4 GB when the paged backend is active. The flat path
        // keeps the original 2 GB so its residency (and decode speed) is
        // unchanged.
        let gpu_mem = gpu.global_mem_size() as usize;
        let global_used = self._global_arena.used();
        // 4 GB headroom: `cache_all_layers` is the streaming/offload path (paged
        // is the only backend post-Flat-removal). The offloaded-decode path
        // allocates KV pools + per-step scratch AFTER layer caching; 4 GB keeps
        // peak device USM under the B390's ~16.4 GB cap (#528).
        let headroom = 4 * 1024 * 1024 * 1024;

        // #528 — expert-offload-aware budget. When decode expert-offload is ON,
        // the decode path keeps a resident expert-skipped layer per OFFLOADED
        // layer (built lazily DURING decode) plus a ~1 GB ExpertCache pool that
        // the flat `headroom` above never accounted for. On B390 those lazily
        // built residents pushed peak device USM past the corruption threshold
        // (garbage "!!!!" tokens). The EO branch below sizes the cached-layer
        // count from an empirical peak model instead; the legacy-reload path
        // (no persistent residents) keeps the original layer0-cost budget.
        let eo = expert_offload_default_on();
        let mut max_layers = if eo {
            // Empirically-grounded peak model (B390, #528, 2026-06). Peak device
            // USM grows ~linearly with the cached-layer count C. Measured (bf16
            // KV + expert-offload, the WORST-CASE transient — its per-step SDP
            // part_out scratch + 130 MB bf16 KV pool exceed OSCAR's INT2 path):
            //   C=10 → 10417 MB   C=12 → 12360 MB
            //   C=13 → 12787 MB   C=15 → 13643 MB
            // => peak(MB) ≈ 3967 + 645*C. The B390's effective safe ceiling is
            // ~12.8 GB: at C=13 (peak 12787) bf16 decode is clean across runs;
            // at C=15 (peak 13643) it corrupts to garbage ("AllocAlloc…"/CJK) —
            // the OpenCL/UMA backend corrupts adjacent allocations via bad page
            // migration instead of failing. (OSCAR's INT2 path has a lower
            // transient and survived C=15, but the budget must be safe for the
            // common bf16 path too — an earlier 13.0 GB ceiling shipped garbage
            // for stock bf16; this is the regression that ceiling caused.)
            // Pick the largest C whose MODELED peak stays under the ceiling.
            // Caching fewer base layers is cheap: offloaded layers run the fast
            // expert-offload path (resident expert-skipped layer + per-token
            // ExpertCache, no full reload), so decode stays well under 1 s/tok.
            //
            // #579 item 3 — COMPUTED peak-USM model (replaces the former magic
            // constants `SAFE_PEAK_MB=12_800 / FIXED_OVERHEAD_MB=3_967 /
            // MARGINAL_PER_CACHED_MB=645`). Each term is now derived from real
            // sizes the engine can query up front, so the model self-corrects
            // for a different model/dtype/GPU instead of carrying B390-specific
            // literals. See `decode_peak_usm_model()`; the old empirical fit
            // (peak ≈ 3967 + 645·C, calibrated C=10..15 on B390) is retained in
            // that function's doc as the validation anchor.
            let m = self.decode_peak_usm_model(gpu, layer0_size, global_used);
            // Largest C with modeled peak <= safe ceiling.
            let budget = m.safe_ceiling_bytes.saturating_sub(m.fixed_overhead_bytes);
            std::cmp::min(budget / m.marginal_per_cached_bytes.max(1), self.n_layers)
        } else {
            // Legacy reload offload: each offloaded layer is loaded+freed per
            // step (no persistent resident), so the only standing cost is the
            // cached layers themselves. Keep the original layer0-cost budget.
            let reserve = global_used + layer0_size + headroom;
            let budget = gpu_mem.saturating_sub(reserve);
            std::cmp::min(budget / layer0_size, self.n_layers)
        };

        // LAIATH_MAX_CACHED_LAYERS=N: override the number of resident layers,
        // up to `n_layers`. Both directions are supported:
        //   - LOWER than the budget: force the rest through on-demand offload
        //     (trades decode I/O for device headroom).
        //   - HIGHER than the budget: force-cache N layers regardless of the
        //     device-USM budget. Only safe with `LAIATH_ARENA_SHARED=1`, which
        //     backs arenas with migratable `malloc_shared` spanning the full
        //     UMA system RAM rather than the device's `global_mem_size` cap.
        //     This is how a weight set larger than the ~16.4 GB device cap is
        //     made fully resident on a 31.5 GB UMA box (avoids the offload path,
        //     whose freed layer USM is not reclaimed by the runtime allocator
        //     and accumulates to OOM).
        if let Ok(cap) = std::env::var("LAIATH_MAX_CACHED_LAYERS") {
            if let Ok(n) = cap.parse::<usize>() {
                let n = n.min(self.n_layers);
                eprintln!("[weights] LAIATH_MAX_CACHED_LAYERS={n}: overriding cached-layer count {max_layers} -> {n}");
                max_layers = n;
            }
        }

        // #579 item 3 — PRE-FLIGHT over-commit guard. The B390's UMA backend
        // does NOT fail an over-commit: it succeeds the alloc then corrupts
        // adjacent allocations via bad page migration, surfacing as
        // nondeterministic garbage tokens (the worst failure mode — looks like
        // a model bug, not an OOM). So we must refuse BEFORE allocating, not
        // rely on `gpu.alloc` returning Err. Compute the modeled peak for the
        // chosen residency and hard-error if it exceeds the safe ceiling. This
        // can only fire when `LAIATH_MAX_CACHED_LAYERS` (or
        // `LAIATH_ARENA_SHARED`) forces residency past the computed budget;
        // the auto-budget above already stays under it. With
        // LAIATH_ARENA_SHARED=1 (migratable malloc_shared spanning full UMA
        // RAM) the device cap doesn't apply, so the guard is skipped.
        if eo && std::env::var("LAIATH_ARENA_SHARED").is_err() {
            let m = self.decode_peak_usm_model(gpu, layer0_size, global_used);
            let modeled_peak = m.fixed_overhead_bytes
                + m.marginal_per_cached_bytes.saturating_mul(max_layers);
            if modeled_peak > m.safe_ceiling_bytes {
                anyhow::bail!(
                    "decode peak-USM over-commit refused (#579-3): {max_layers} cached layers \
                     model to {:.0} MB peak device USM > safe ceiling {:.0} MB \
                     (fixed {:.0} MB + {:.0} MB/layer). The B390 UMA backend corrupts \
                     adjacent allocations past this point instead of failing, producing \
                     garbage tokens. Lower LAIATH_MAX_CACHED_LAYERS, raise \
                     LAIATH_SAFE_USM_MB if your GPU's safe cap is higher, or set \
                     LAIATH_ARENA_SHARED=1 to back arenas with migratable system RAM.",
                    modeled_peak as f64 / 1024.0 / 1024.0,
                    m.safe_ceiling_bytes as f64 / 1024.0 / 1024.0,
                    m.fixed_overhead_bytes as f64 / 1024.0 / 1024.0,
                    m.marginal_per_cached_bytes as f64 / 1024.0 / 1024.0,
                );
            }
        }

        eprintln!("[weights] GPU: {:.1} GB, expert_offload={}, layer size: {:.0} MB, ~{} of {} layers cached",
            gpu_mem as f64 / 1024.0 / 1024.0 / 1024.0,
            eo,
            layer0_size as f64 / 1024.0 / 1024.0,
            max_layers, self.n_layers);

        // Reuse a single file handle across all layer loads (avoids repeated opens)
        let mut file = File::open(&self.gguf.path)?;

        for i in 0..max_layers {
            match load_layer_impl(i, self.layer_types[i], &self.gguf, gpu, self.weight_cache.as_ref(), Some(&mut file), false) {
                Ok(layer) => self.layers.push(layer),
                Err(e) => {
                    eprintln!("[weights] GPU alloc failed at layer {}: {}", i, e);
                    break;
                }
            }
        }
        let cached = self.layers.len();
        let uncached = self.n_layers - cached;
        // Drop CPU weight cache to free ~20GB RAM (no-op if never loaded, e.g.
        // hicache mode). EXCEPTION: when layers were OFFLOADED (`uncached > 0`)
        // and expert-offload decode is enabled (default-on; opt out with
        // LAIATH_DECODE_EXPERT_OFFLOAD=0), the decode path serves routed experts
        // and builds resident non-expert layers FROM this host cache, so it must
        // stay resident — it IS the host RAM tier the ExpertCache pulls from
        // (#1/#2, validated token-identical to baseline 2026-06-02). With zero
        // offload there's nothing to expert-offload, so keep the original drop.
        if uncached > 0 && expert_offload_default_on() {
            eprintln!("[weights] retaining host WeightCache for decode expert-offload ({uncached} offloaded layers)");
        } else {
            // The PLE prefetcher points into this mapping: join it before the mapping goes away.
            if let Some(g) = self.qwen4exp.as_mut() {
                g.ple_prefetch = None;
            }
            // Only an Mmap prefetcher points into the mapping; an Ssd one owns its file handle.
            if let Some(g) = self.qwen4moe.as_mut() {
                if g.ple_source != super::arch::qwen4moe_ple::PleSourceKind::Ssd {
                    g.ple_prefetch = None;
                }
            }
            self.weight_cache = None;
        }
        let elapsed = t0.elapsed();
        eprintln!("[weights] {}/{} layers cached in {:.1}s ({} offload from GGUF, ~{:.0} MB I/O per decode step)",
            cached, self.n_layers, elapsed.as_secs_f64(), uncached,
            uncached as f64 * layer0_size as f64 / 1024.0 / 1024.0);
        Ok(())
    }

    /// Load all model weights upfront (original behavior, requires ~21GB GPU memory).
    pub fn load(gguf: &GgufFile, gpu: &GpuDevice) -> Result<Self, anyhow::Error> {
        let model_name = read_model_name(gguf);
        let config = super::config::ModelConfig::from_gguf(gguf)?;
        // Sign vectors upload once per width; nothing when the GGUF has no rotation spec.
        let hadamard = match config.hadamard.as_ref() {
            Some(spec) => Some(super::hadamard::HadamardDevice::upload(spec, gpu)?),
            None => None,
        };
        refuse_moe_streaming_on_dense(&config)?;
        let (n_layers, hidden_size, n_heads, n_kv_heads, head_dim, layer_types) =
            (config.n_layers, config.hidden_size, config.n_heads,
             config.n_kv_heads, config.head_dim, config.layer_types.clone());
        let (n_experts, n_experts_used, intermediate_size) = match &config.moe {
            Some(m) => (m.n_experts, m.n_experts_used, m.intermediate_size),
            None    => (0, 0, 0),
        };
        let vocab_size = config.vocab_size;

        eprintln!("[weights] Model: \"{}\"", model_name);
        eprintln!("[weights] Loading {} layers ({} GDN + {} FA), hidden={}, head_dim={}, experts={}/{}",
            n_layers,
            layer_types.iter().filter(|t| **t == LayerType::Gdn).count(),
            layer_types.iter().filter(|t| **t == LayerType::FullAttention).count(),
            hidden_size, head_dim, n_experts_used, n_experts);

        let mut file = File::open(&gguf.path)?;

        // Split global arena: token_embd in its own arena so tied-embedding
        // archs (Gemma 4) can free it after SOA conversion produces
        // `output_kq_soa`. See the matching split in `from_gguf` for context.
        let out_norm_name = output_norm_name(gguf);
        let _ = std::vec![
            "token_embd.weight".to_string(),
            out_norm_name.to_string(),
        ];
        let token_embd_size = sum_tensor_bytes(gguf, &["token_embd.weight".into()]) + 256;
        let global_size = sum_tensor_bytes(gguf, &global_arena_names(gguf)) + 256
            + super::weights_qwen4moe::global_hc_bytes(gguf);
        let verbose = laiath_diag::diag_env!("LAIATH_VERBOSE").is_ok();
        if verbose {
            eprintln!(
                "[weights] Token-embd arena: {:.1} MB; Global (output_norm) arena: {:.1} MB",
                token_embd_size as f64 / 1024.0 / 1024.0,
                global_size as f64 / 1024.0 / 1024.0,
            );
        }
        let mut token_embd_arena = DeviceArena::new(gpu, token_embd_size)?;
        memtrace_alloc!(scope = "weights.token_embd_arena", bytes = token_embd_size, device = "gpu");
        let mut global_arena = DeviceArena::new(gpu, global_size)?;
        memtrace_alloc!(scope = "weights.global_arena", bytes = global_size, device = "gpu");

        let token_embd = load_tensor_into_arena("token_embd.weight", gguf, &mut file, &mut token_embd_arena, None)?;
        let output_norm = load_f32_into_arena(out_norm_name, gguf, &mut file, &mut global_arena, None)?;
        let mut qwen4exp = load_qwen4exp_globals(gguf, &mut file, &mut global_arena)?;
        let mut qwen4moe = super::weights_qwen4moe::load_globals(gguf, &mut file, &mut global_arena)?;
        super::weights_qwen4moe::attach_mtp_head(&mut qwen4moe, gguf, gpu, &mut file, &config);
        let inkling2 = crate::model::arch::inkling2_loop::weights::load_globals(gguf, gpu, &mut file, vocab_size)?;

        // Some archs (Gemma 4 with tied embeddings) don't ship a separate
        // `output.weight` — the LM head IS `token_embd.weight` reused. Mirrors
        // the guard already in `load_global` (lazy-loaded path); production
        // eager-load `load` was missing it.
        let has_output_weight = gguf.tensor_map.contains_key("output.weight");
        let (output, output_packed_arena_opt) = if has_output_weight {
            let output_packed_names: Vec<String> = vec!["output.weight".into()];
            let output_packed_size = sum_tensor_bytes(gguf, &output_packed_names) + 256;
            let mut output_packed_arena = DeviceArena::new(gpu, output_packed_size)?;
            memtrace_alloc!(scope = "weights.output_packed_arena", bytes = output_packed_size, device = "gpu");
            let output = load_tensor_into_arena("output.weight", gguf, &mut file, &mut output_packed_arena, None)?;
            (output, Some(output_packed_arena))
        } else {
            (token_embd.borrow_raw(), None)
        };

        // Pre-cache embedding bytes on CPU to avoid re-reading 17.8MB from GGUF on every decode step.
        let token_embd_cpu = {
            let idx = *gguf.tensor_map.get("token_embd.weight")
                .ok_or_else(|| anyhow::anyhow!("token_embd.weight not found"))?;
            let info = &gguf.tensors[idx];
            let byte_size = tensor_byte_size(info);
            let mut buf = vec![0u8; byte_size];
            read_tensor_into(gguf, info, &mut file, &mut buf)?;
            buf
        };

        if verbose {
            eprintln!("[weights] Global tensors loaded ({:.1} MB used)", global_arena.used() as f64 / 1024.0 / 1024.0);
        }

        // LAIATH_DEBUG_FOLD_LAYERS=N: load only the first N layers; the remaining
        // n_layers-N iterations in the forward pass reuse weights.layers[i % N].
        // Used to isolate compute-bound vs memory-pressure-bound behavior — same
        // number of kernel launches and activation/KV traffic, but tiny weight
        // footprint (N/n_layers of the full model). Output is semantically
        // garbage; perf numbers only.
        let fold_layers: usize = laiath_diag::diag_env!("LAIATH_DEBUG_FOLD_LAYERS")
            .ok()
            .and_then(|s| s.parse().ok())
            .filter(|&n: &usize| n > 0 && n < n_layers)
            .unwrap_or(n_layers);
        if fold_layers != n_layers {
            eprintln!("[weights] LAIATH_DEBUG_FOLD_LAYERS={fold_layers}: loading only {fold_layers}/{n_layers} layers (rest will alias layer i % {fold_layers} in forward)");
        }

        // MoE SSD-offload only skip-loads a layer's routed experts if
        // `Gemma4SlotPool` can actually pool them back in during decode.
        // `Gemma4SlotPool` is Q5_1-down-only (issue #1172) — a layer whose
        // down-experts use a different dtype (e.g. layer 29's Q8_0 in the
        // UD-Q4_K_M quant) has no slot arena there, so skip-loading it would
        // leave `moe_forward_gemma4` with an empty gate-up SOA and no pool
        // fallback. Qwen has no such mixed-dtype layer and keeps its
        // existing behavior unchanged (just `moe_ssd_enabled()`).
        let arch = gguf.get_str("general.architecture").unwrap_or("");
        let is_gemma4 = arch == "gemma4";
        let ssd_enabled = super::expert_ssd_store::moe_ssd_enabled();
        // MiniCPM5 expert offload (RT-1): `moe_ssd_enabled()` is masked off, so OR the flag in here.
        let mc5_offload = arch == "minicpm5" && super::expert_ssd_store::mc5_offload_enabled();
        // S5 predictor prefetch gate (S1 quality WP4): knobs read once here; off loads no predictor,
        // on loads + validates it (error when offload is off or the file is missing/invalid).
        if arch == "minicpm5" {
            let first_moe_block = (0..n_layers)
                .find(|i| gguf.tensor_map.contains_key(format!("blk.{i}.ffn_gate_exps.weight").as_str()))
                .unwrap_or(0);
            super::expert_prefetch::mc5_prefetch_init(
                mc5_offload,
                n_layers,
                super::router_predictor::TargetDims {
                    n_embd: hidden_size,
                    n_expert: n_experts,
                    top_k: n_experts_used,
                    first_moe_block,
                    n_blocks: n_layers,
                },
            )?;
            super::expert_prefetch::mc5_prefetch_verify_init(super::expert_prefetch::mc5_prefetch_on())?;
        }
        let mut layers = Vec::with_capacity(fold_layers);
        for i in 0..fold_layers {
            if verbose {
                eprintln!("[weights] Loading layer {i}/{n_layers} ({:?})...", layer_types[i]);
            }
            let skip_routed_experts = (ssd_enabled
                && (!is_gemma4 || super::expert_ssd_store::layer_down_dtype_is_poolable(gguf, i)))
                || mc5_offload;
            layers.push(load_layer_impl(i, layer_types[i], gguf, gpu, None, Some(&mut file), skip_routed_experts)?);
        }

        eprintln!("[weights] {} of {} layers loaded successfully", fold_layers, n_layers);
        if config.arch_tag() == super::config::ModelArch::Qwen4Exp {
            eprintln!("MODEL-LOADED arch=qwen4exp shards={}", gguf.shards.len());
            report_ple_placement(&mut qwen4exp);
        } else if config.arch_tag() == super::config::ModelArch::Qwen4Moe {
            eprintln!("MODEL-LOADED arch=qwen4moe shards={}", gguf.shards.len());
            super::weights_qwen4moe::report_ple_placement(&mut qwen4moe);
        }

        // MiniCPM5 offload: host pool (whole AoS store) + device slot pool, then the state line.
        let mc5_state = if mc5_offload {
            Some(build_mc5_offload_state(gguf, n_layers, n_experts, n_experts_used)?)
        } else {
            None
        };

        let gguf_clone = GgufFile::open(&gguf.path)?;

        // C-GATE: set only when the resolved decision is offload and the arch is Qwen4Moe (trunk
        // routed views were skipped above); `ssd_enabled` is that resolved decision.
        let qwen4_offload = if ssd_enabled && config.arch_tag() == super::config::ModelArch::Qwen4Moe {
            Some(Qwen4Offload {
                store_dir: super::expert_ssd_store::moe_ssd_store_dir(&gguf.path),
                n_layers,
            })
        } else {
            None
        };

        let output_dtype = if has_output_weight {
            tensor_dtype(gguf, "output.weight")
        } else {
            tensor_dtype(gguf, "token_embd.weight")
        };

        // qwen4exp reads the host-placed PLE table from the mmap at prefill and decode
        // (forward/qwen4exp*.rs); the mmap is lazy, no bulk read.
        let weight_cache = if qwen4exp.is_some() || qwen4moe.is_some() || inkling2.is_some() { Some(WeightCache::load(gguf)?) } else { None };
        if let (Some(wc), Some(g)) = (weight_cache.as_ref(), qwen4exp.as_ref()) {
            // PLE rows are gathered sparsely: switch read-ahead off for the table range only.
            wc.advise_random(&g.ple.info, g.ple.table_bytes());
        }
        attach_ple_prefetch(&mut qwen4exp, weight_cache.as_ref());
        super::weights_qwen4moe::set_ple_source(&mut qwen4moe, gguf, gpu.platform_kind())?;
        if let (Some(wc), Some(g)) = (weight_cache.as_ref(), qwen4moe.as_ref()) {
            // An SSD-sourced table is never mapped for reads: no advise.
            if g.ple_source != super::arch::qwen4moe_ple::PleSourceKind::Ssd {
                wc.advise_random(&g.ple.info, g.ple.table_bytes());
            }
        }
        super::weights_qwen4moe::attach_ple_prefetch(&mut qwen4moe, weight_cache.as_ref(), gguf)?;

        Ok(Self {
            gguf_path: gguf.path.clone(),
            model_name,
            token_embd, output, output_norm, output_dtype, token_embd_cpu, layers,
            config,
            n_layers, hidden_size, n_heads, n_kv_heads, head_dim,
            n_experts, n_experts_used, intermediate_size, vocab_size,
            layer_types, gguf: gguf_clone,
            // fold_layers != n_layers iff LAIATH_DEBUG_FOLD_LAYERS is in effect.
            fold_mode: fold_layers != n_layers,
            weight_cache,
            _global_arena: global_arena,
            qwen4exp,
            qwen4moe,
            inkling2,
            _token_embd_arena: Some(token_embd_arena),
            token_embd_dropped: false,
            _output_packed_arena: output_packed_arena_opt,
            output_soa: None,
            _output_soa_arena: None,
            output_kq_soa: None,
            _output_kq_soa_arena: None,
            decode_resident_layers: std::sync::Mutex::new(std::collections::HashMap::new()),
            decode_expert_cache: std::sync::Mutex::new(None),
            decode_ssd_pool: std::sync::Mutex::new(None),
            gemma4_slot_pool: std::sync::Mutex::new(None),
            mc5_offload: std::sync::Mutex::new(mc5_state),
            prefill_pool: std::sync::Mutex::new(None),
            prefill_soa_pipeline: std::sync::Mutex::new(None),
            prefill_expert_heat: std::sync::Mutex::new(None),
            qwen4_offload,
            hadamard,
        })
    }

    // -----------------------------------------------------------------
    // Expert streaming support
    // -----------------------------------------------------------------

    /// Load a single layer WITHOUT routed expert weights (for expert cache streaming).
    pub fn load_layer_streaming(&self, i: usize, gpu: &GpuDevice) -> Result<LayerWeights, anyhow::Error> {
        let t0 = Instant::now();
        let layer = load_layer_streaming_impl(i, self.layer_types[i], &self.gguf, gpu, self.weight_cache.as_ref())?;
        let ms = t0.elapsed().as_millis();
        eprintln!("[weights] Layer {i}/{} ({:?}) loaded streaming ({:.1} MB, {}ms)",
            self.n_layers, self.layer_types[i],
            layer._arena.as_ref().map_or(0, |a| a.used()) as f64 / 1024.0 / 1024.0, ms);
        Ok(layer)
    }

    /// Get the CPU weight cache (required for ExpertCache).
    pub fn weight_cache(&self) -> Option<&WeightCache> {
        self.weight_cache.as_ref()
    }

    /// Get the GGUF file reference (for ExpertCache tensor lookups).
    pub fn gguf(&self) -> &super::gguf::GgufFile {
        &self.gguf
    }

    /// Compute per-expert byte sizes for `ExpertCacheConfig` — the SLOT
    /// reservation, which must be the MAX per-expert size across all MoE layers
    /// for each projection. The cache slot is a fixed `[gate | up | down]`
    /// layout, so if any layer's expert is larger than the reservation it would
    /// overflow its region and corrupt the slot.
    ///
    /// Critically, the down projection's dtype is NOT uniform in
    /// Unsloth-Dynamic (UD) quants: most layers are Q5_K but some (e.g. blk.34,
    /// 38, 39 in Qwen3.6-35B-A3B-UD-Q4_K_M) are Q6_K. Hardcoding Q5_K (176
    /// bytes/superblock) under-sized the slot and — combined with the matching
    /// stride bug in `read_expert_host` — fed the kernel mis-strided Q6_K bytes,
    /// producing NaN expert outputs from the first Q6_K layer onward (#528). So
    /// derive the sizes from the actual GGUF tensors rather than assuming a
    /// fixed dtype.
    pub fn expert_byte_sizes(&self) -> (usize, usize, usize) {
        let n_exp = self.n_experts.max(1);
        // Max actual per-expert byte size for a given suffix across all layers.
        let max_per_expert = |suffix: &str| -> usize {
            let mut max_bytes = 0usize;
            for i in 0..self.n_layers {
                let name = format!("blk.{i}.ffn_{suffix}.weight");
                if let Some(&idx) = self.gguf.tensor_map.get(&name) {
                    let info = &self.gguf.tensors[idx];
                    let per = tensor_byte_size(info) / n_exp;
                    max_bytes = max_bytes.max(per);
                }
            }
            max_bytes
        };
        let gate_exp_bytes = max_per_expert("gate_exps");
        let up_exp_bytes = max_per_expert("up_exps");
        let down_exp_bytes = max_per_expert("down_exps");
        // Fallback to the historical Q4_K/Q4_K/Q5_K geometry if no expert
        // tensors were found (e.g. a non-MoE model — defensive only).
        if gate_exp_bytes == 0 {
            let g = self.intermediate_size * (self.hidden_size / 256) * 144;
            let d = self.hidden_size * (self.intermediate_size / 256) * 176;
            return (g, g, d);
        }
        (gate_exp_bytes, up_exp_bytes, down_exp_bytes)
    }

    /// True when decode should serve offloaded layers via the expert-offload
    /// path: resident non-expert weights + per-expert ExpertCache, instead of
    /// re-loading the whole layer (all 256 experts + full SOA conversion) every
    /// token (#1/#2). Default-ON (opt out with `LAIATH_DECODE_EXPERT_OFFLOAD=0`)
    /// since it was validated token-identical to baseline (2026-06-02: 8/8
    /// prompts, 104/104 tokens) at ~75-100x the decode speed. Requires a
    /// preloaded `weight_cache` (the host RAM tier the ExpertCache pulls from),
    /// which `cache_all_layers` only retains when layers were actually offloaded
    /// — so this is naturally false on the all-resident path.
    pub fn decode_expert_offload_enabled(&self) -> bool {
        expert_offload_default_on() && self.weight_cache.is_some()
    }

    /// Build a resident, converted, expert-skipped layer for an offloaded index
    /// (#1 + #2). The routed experts are omitted (served by the ExpertCache);
    /// only the small non-expert weights (~25% of the layer) are uploaded, then
    /// SOA-converted so the decode attention/GDN kernels match the resident
    /// layers' kernels. The caller inserts the result into
    /// `decode_resident_layers` and keeps it resident for all later tokens, so
    /// this upload+convert is paid once per layer, not once per token.
    pub fn build_decode_resident_layer(
        &self, il: usize, gpu: &GpuDevice,
    ) -> Result<LayerWeights, anyhow::Error> {
        let mut layer = load_layer_streaming_impl(
            il, self.layer_types[il], &self.gguf, gpu, self.weight_cache.as_ref(),
        )?;
        // Routed experts are omitted here regardless (served by ExpertCache,
        // a separate decode-only VRAM LRU) — never sourced from the SSD
        // prefetch pool on this path.
        convert_layer_soa(&mut layer, gpu, self.n_experts, self.intermediate_size, self.hidden_size, None)?;
        Ok(layer)
    }

    /// Run the closure with the lazily-built decode ExpertCache (#1). The cache
    /// holds the ~8 routed experts/token in a VRAM LRU pool, served from host
    /// RAM. Built on first use; budget LAIATH_DECODE_EXPERT_CACHE_MB (default
    /// 1024). Errors if no `weight_cache` (the host tier it reads from).
    pub fn with_decode_expert_cache<R>(
        &self,
        f: impl FnOnce(&mut super::expert_cache::ExpertCache) -> Result<R, anyhow::Error>,
    ) -> Result<R, anyhow::Error> {
        let mut guard = self.decode_expert_cache.lock().unwrap();
        if guard.is_none()
            && (super::expert_ssd_store::table_active() || super::expert_ssd_store::moe_ssd_enabled())
        {
            // Table mode (plan §3.4): experts are resolved from the device table; the cache's
            // 1 GiB VRAM pool and pointer scratch are not used. A zero-slot placeholder satisfies the
            // callers' signature.
            // SSD offload (non-table): experts come from HostSoaPool; `moe_forward_streaming_qwen`
            // uses only the lazily-allocated pointer scratch (no WeightCache exists to fill
            // slots from), so the slot pool would be ~1 GiB of dead USM.
            *guard = Some(super::expert_cache::ExpertCache::new_unused()?);
        }
        if guard.is_none() {
            let (gate_b, up_b, down_b) = self.expert_byte_sizes();
            let budget_mb: usize = std::env::var("LAIATH_DECODE_EXPERT_CACHE_MB")
                .ok().and_then(|v| v.parse().ok()).unwrap_or(1024);
            let cache = super::expert_cache::ExpertCache::new(
                &super::expert_cache::ExpertCacheConfig {
                    vram_budget: budget_mb * 1024 * 1024,
                    gate_exp_bytes: gate_b,
                    up_exp_bytes: up_b,
                    down_exp_bytes: down_b,
                    n_experts: self.n_experts,
                    n_layers: self.n_layers,
                },
            )?;
            *guard = Some(cache);
        }
        f(guard.as_mut().unwrap())
    }

    /// Run the closure with the lazily-built `HostSoaPool` (MoE SSD-offload
    /// §C). Bounded to `LAIATH_MOE_SSD_POOL_FRACTION` (default 0.6) of each
    /// layer's expert count, reading from the on-disk SOA store built by
    /// `preload_weights`'s `convert_if_needed` call. Only meaningful when
    /// `LAIATH_MOE_SSD_ENABLE=1`; callers gate on that flag before calling
    /// this so the default path never touches it.
    pub fn with_decode_ssd_pool<R>(
        &self,
        f: impl FnOnce(&mut super::expert_host_pool::HostSoaPool) -> Result<R, anyhow::Error>,
    ) -> Result<R, anyhow::Error> {
        // Lock-contention instrumentation (LAIATH_SSD_POOL_STATS=1 only —
        // zero cost otherwise, `t0` stays `None` and the elapsed/record calls
        // below are skipped). Attributes wait time to the main decode/verify
        // thread vs. the SSD prefetch/evict background workers so the
        // "does prefetch's own SSD read block the real decode path" question
        // (see `expert_host_pool::lock_wait_stats` doc) can be answered
        // directly instead of inferred from miss-rate/TPS alone.
        let t0 = if super::expert_ssd_store::ssd_pool_stats_enabled() {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let mut guard = self.decode_ssd_pool.lock().unwrap();
        let is_prefetch = t0.is_some() && super::expert_host_pool::current_thread_is_ssd_prefetch();
        let is_evict = t0.is_some() && super::expert_host_pool::current_thread_is_ssd_evict();
        if let Some(t0) = t0 {
            let wait_ns = t0.elapsed().as_nanos() as u64;
            if is_prefetch {
                super::expert_host_pool::record_prefetch_lock_wait(wait_ns);
            } else if is_evict {
                super::expert_host_pool::record_evict_lock_wait(wait_ns);
            } else {
                super::expert_host_pool::record_main_lock_wait(wait_ns);
            }
        }
        if guard.is_none() {
            let store_dir = super::expert_ssd_store::moe_ssd_store_dir(&self.gguf_path);
            // C-POOL: Qwen4Moe offload without `LAIATH_MOE_SSD_POOL_FRACTION` uses the fraction lib.rs
            // derived from the memory budget (installed only in the auto case); else the env/default.
            let installed = self.qwen4_offload.as_ref().and_then(|_| Q4M_POOL_FRACTION.get().copied());
            let fraction = installed.unwrap_or_else(super::expert_ssd_store::moe_ssd_pool_fraction);
            if self.qwen4_offload.is_some() {
                // RT-98: slots by the pool constructor's own formula (`HostSoaPool::new`).
                let slots = (((self.n_layers * self.n_experts) as f64 * fraction).floor() as usize).max(1);
                let source = if installed.is_some() {
                    "installed"
                } else if std::env::var_os("LAIATH_MOE_SSD_POOL_FRACTION").is_some() {
                    "env"
                } else {
                    "default"
                };
                eprintln!("[q4m_offload] pool_built slots={slots} fraction={fraction} source={source}");
            }
            *guard = Some(super::expert_host_pool::HostSoaPool::new(
                store_dir, self.n_layers, self.n_experts, fraction,
            ));
        }
        // Hold-time instrumentation: how long THIS call keeps the lock (i.e.
        // how long it makes every other caller wait). This is the direct
        // counterpart to the wait-time stat above — a high prefetch hold time
        // is literally the mechanism by which main's wait time above is caused.
        let t1 = if super::expert_ssd_store::ssd_pool_stats_enabled() {
            Some(std::time::Instant::now())
        } else {
            None
        };
        // RT-108: while the first request's working-set window is open, count the tracker growth inside the pool
        // closure (expert-pool slot allocations) so `req_ws_live` can leave it out.
        #[cfg(feature = "sycl")]
        let ws_before = super::forward::qwen4moe_prefill::REQ_WS_WINDOW
            .load(std::sync::atomic::Ordering::Relaxed)
            .then(super::forward::qwen4moe_prefill::tracked_now);
        let result = f(guard.as_mut().unwrap());
        #[cfg(feature = "sycl")]
        if let Some(b) = ws_before {
            super::forward::qwen4moe_prefill::REQ_WS_POOL_BYTES
                .fetch_add(super::forward::qwen4moe_prefill::tracked_now().saturating_sub(b), std::sync::atomic::Ordering::Relaxed);
        }
        if let Some(t1) = t1 {
            let hold_ns = t1.elapsed().as_nanos() as u64;
            if is_prefetch {
                super::expert_host_pool::record_prefetch_lock_hold(hold_ns);
            } else if is_evict {
                super::expert_host_pool::record_evict_lock_hold(hold_ns);
            } else {
                super::expert_host_pool::record_main_lock_hold(hold_ns);
            }
        }
        result
    }

    /// Issue 312 WP-MEM1: grow the SSD expert pool for the decode phase with the scratch bytes the
    /// prefill-to-decode transition just freed. Slots added = `min(freed_bytes * SMOE_DECODE_EXT_SCRATCH_FRACTION,
    /// env cap) / slot bytes`. `LAIATH_SMOE_DECODE_POOL_EXT_MB`: OPT-IN (
    /// M1 A/B showed decode within spread and equal peak). Unset or `0` = off, N (positive) = on with a cap of
    /// N MB. The scenario it was built for is `lean_16gb_profile && qwen35moe && ssd_moe && !dgpu_tiers_active`;
    /// an explicit N is not gated on the lean profile (same arch/offload conditions still apply). Same experts, same
    /// function; only the resident slot count differs, so SMOE substitution may pick a different resident
    /// expert than a control run (not bit-identical). Returns the slots added (0 = nothing done).
    pub fn smoe_pool_decode_ext_grow(&self, _gpu: &GpuDevice, freed_bytes: u64) -> usize {
        let cap_mb = std::env::var("LAIATH_SMOE_DECODE_POOL_EXT_MB").ok().and_then(|v| v.trim().parse::<u64>().ok());
        // One line per prefill-to-decode transition naming why the grow did nothing (or what it did).
        let skip = |reason: &str, extra: String| {
            eprintln!("[ssd_pool] decode_ext skip reason={reason} cap_mb={cap_mb:?} freed_bytes={freed_bytes} {extra}");
            0usize
        };
        if matches!(cap_mb, None | Some(0)) {
            return skip("env_off", String::new());
        }
        if freed_bytes == 0 {
            return skip("freed_zero", String::new());
        }
        let is_q35 = matches!(self.config.arch_tag(), super::config::ModelArch::Qwen35Moe);
        let dgpu = super::expert_ssd_store::dgpu_tiers_active();
        if !is_q35 || dgpu {
            return skip("arch_or_dgpu", format!("is_q35={is_q35} dgpu_tiers={dgpu}"));
        }
        let ssd_on = super::expert_ssd_store::moe_ssd_enabled();
        if !ssd_on {
            return skip("moe_ssd_off", String::new());
        }
        let mut bytes = (freed_bytes as f64 * SMOE_DECODE_EXT_SCRATCH_FRACTION) as u64;
        if let Some(mb) = cap_mb {
            bytes = bytes.min(mb.saturating_mul(1024 * 1024));
        }
        // The pool is built lazily by its first `with_decode_ssd_pool` use, which with the prefill arena
        // off (lean 16 GB profile) is the first decode step, i.e. AFTER this transition on a cold server.
        // Building it here is the same constructor call moments earlier (slots allocate lazily, no USM).
        let slot_and_added = self.with_decode_ssd_pool(|pool| {
            let slot = pool.slot_len_bytes() as u64;
            if slot == 0 {
                return Ok((0u64, 0usize, 0usize));
            }
            let want = (bytes / slot) as usize;
            Ok((slot, want, pool.grow_decode_ext(want)))
        });
        let (slot, want, added) = match slot_and_added {
            Ok(v) => v,
            Err(e) => return skip("pool_err", format!("err={e:#}")),
        };
        if added > 0 {
            eprintln!(
                "[ssd_pool] decode_ext grow slots={added} freed_scratch={:.1}_MB ext={:.1}_MB",
                freed_bytes as f64 / 1048576.0, (added as u64 * slot) as f64 / 1048576.0,
            );
        } else {
            skip("grow_refused", format!("bytes={bytes} slot={slot} want_slots={want}"));
        }
        added
    }

    /// Issue 312 WP-MEM1: drop the decode-time pool extension before a prefill allocates scratch.
    /// Cheap when nothing is grown (pool lock + one field read). Syncs the device first, under the pool
    /// lock (no kernel may hold a slot pointer); a `Pending` tail slot defers the shrink (see
    /// `HostSoaPool::shrink_decode_ext`). Returns the slots removed.
    pub fn smoe_pool_decode_ext_shrink(&self, gpu: &GpuDevice) -> usize {
        let Ok(mut guard) = self.decode_ssd_pool.lock() else { return 0 };
        let Some(pool) = guard.as_mut() else { return 0 };
        if pool.decode_ext_slots() == 0 {
            return 0;
        }
        gpu.sync();
        let t0 = std::time::Instant::now();
        let n = pool.shrink_decode_ext();
        eprintln!(
            "[ssd_pool] decode_ext shrink slots={n} ms={:.2} remaining_ext={}",
            t0.elapsed().as_secs_f64() * 1e3, pool.decode_ext_slots(),
        );
        n
    }

    /// dGPU 3-tier eager init (plan §3.2/§3.8, task 10-08-dgpu-smoe-3tier): allocate the
    /// device-only slab of `budget.vram_slots * S` bytes, build the tiered `HostSoaPool`
    /// into `decode_ssd_pool` and flip the process-wide `dgpu_tiers_active()` flag.
    /// Must run before the first `with_decode_ssd_pool` (which would lazily build the
    /// legacy malloc_shared pool). Never called on `IntegratedUMA`.
    pub fn init_decode_ssd_pool_tiered(
        &self, _gpu: &GpuDevice, budget: &super::expert_tiers::TierBudget, host_budget_ok: bool,
    ) -> Result<(), anyhow::Error> {
        use super::expert_host_pool::{HostSoaPool, PinnedHostAlloc, SyclTierIo, TableInitOpts, store_slot_bytes};
        let mut guard = self.decode_ssd_pool.lock().unwrap();
        anyhow::ensure!(guard.is_none(), "decode_ssd_pool already initialised");
        // qwen4exp (split GGUF): cold tier = shard mmaps, no combined store, no store file to open direct.
        let shard_src = if matches!(self.config.arch_tag(), super::config::ModelArch::Qwen4Exp) {
            Some(std::sync::Arc::new(super::expert_shard_source::ShardSource::open(
                &self.gguf, self.n_layers, self.n_experts,
            )?))
        } else {
            None
        };
        let store_dir = super::expert_ssd_store::moe_ssd_store_dir(&self.gguf_path);
        let s = match &shard_src {
            Some(src) => src.slot_bytes(),
            None => store_slot_bytes(&store_dir, self.n_layers),
        };
        anyhow::ensure!(
            s > 0,
            "tiered pool: no expert slots (store dir {}, shard source: {})",
            store_dir.display(), shard_src.is_some()
        );
        let bytes = budget.vram_slots * s;
        let slab = laiath_kernels::gpu::raw_malloc_device_only(bytes);
        anyhow::ensure!(
            !slab.is_null(),
            "tiered pool: device-only slab alloc of {bytes} B ({} slots x {s} B) failed; lower LAIATH_MOE_SSD_POOL_FRACTION",
            budget.vram_slots
        );
        let built = match shard_src {
            Some(src) => HostSoaPool::new_tiered_shard(
                src, self.n_layers, self.n_experts, budget, slab,
                Box::new(SyclTierIo::new()), Box::new(PinnedHostAlloc::new()),
            ),
            None => {
                super::expert_ssd_store::set_store_direct_io(true); // F-TTM: tier store reads bypass the page cache
                HostSoaPool::new_tiered(
                    store_dir, self.n_layers, self.n_experts, budget, slab,
                    Box::new(SyclTierIo::new()), Box::new(PinnedHostAlloc::new()),
                )
            }
        };
        match built {
            Ok(mut pool) => {
                // Device-resident expert table (task 10-10-dgpu-smoe-perf, plan §3.4): fill every expert
                // once so decode/verify never fetches per layer. `table off` keeps today's streaming path.
                // The MTP head's MoE never goes through the SSD store (mtp_qwen.rs uses the head's own
                // resident `moe_*` tensors), so it is not covered by the table: `mtp_moe=resident`.
                // qwen4exp (C-A3): IQ gate/up (IQ2_S 22 / IQ2_XXS 16 / IQ1_M 29) + Q2_0 (42) down, 3 planes.
                let is_q4e = matches!(self.config.arch_tag(), super::config::ModelArch::Qwen4Exp);
                let weights_dtype_ok = if is_q4e {
                    self.layers.iter().all(|l| {
                        super::expert_table::qwen4exp_layer_table_ok(
                            l.moe.gate_exp_dtype,
                            l.moe.up_exp_dtype,
                            l.moe.down_exp_dtype,
                        )
                    })
                } else {
                    self.layers
                        .iter()
                        .all(|l| l.moe.gate_exp_dtype == 12 && l.moe.up_exp_dtype == 12)
                };
                let mode = pool.init_table(&TableInitOpts {
                    env_enabled: super::expert_ssd_store::slot_table_enabled(),
                    weights_dtype_ok,
                    mtp_moe: "resident",
                    host_budget_ok,
                    coverage_full: budget.coverage_full,
                    host_slots: budget.host_slots_max,
                    maint_every: super::expert_ssd_store::table_maint_every(super::expert_tiers::table_maint_default(is_q4e, super::expert_host_pool::maint_overlap_on())),
                });
                if is_q4e {
                    eprintln!(
                        "{}",
                        super::expert_table::table_mode_echo(
                            mode, 3, budget.coverage_full, budget.vram_slots, budget.host_slots_max,
                        )
                    );
                }
                if mode == super::expert_table::TableMode::On {
                    super::expert_ssd_store::set_table_active();
                    if is_q4e {
                        pool.set_q4e_smoe(super::expert_ssd_store::q4e_smoe_enabled());
                    }
                    eprintln!(
                        "[moe_tiers] table mode: SMOE substitution {}, ExpertCache not built",
                        if is_q4e {
                            if super::expert_ssd_store::q4e_smoe_enabled() {
                                "on (qwen4exp LAIATH_Q4E_SMOE=1, decode and verify rows)"
                            } else {
                                "off (qwen4exp base resolve)"
                            }
                        } else if super::expert_ssd_store::smoe_enabled() {
                            "on"
                        } else {
                            "off"
                        },
                    );
                }
                // 10-20: CPU experts for host-tier slots; qwen4moe without a device table runs them in stream mode.
                let stream_ok = matches!(self.config.arch_tag(), super::config::ModelArch::Qwen4Moe)
                    && mode != super::expert_table::TableMode::On;
                super::cpu_expert::init_at_table_activation(self, Some(&mut pool), stream_ok);
                *guard = Some(pool);
                super::expert_ssd_store::set_dgpu_tiers_active();
                Ok(())
            }
            Err(e) => {
                super::expert_ssd_store::set_store_direct_io(false);
                laiath_kernels::gpu::raw_free_tracked(slab, bytes);
                Err(e)
            }
        }
    }

    /// Run the closure with the lazily-built `Gemma4SlotPool` (issue #1172,
    /// slot-window + expert-id remap design — see the field doc on
    /// `gemma4_slot_pool`). Lazily constructs on first use, mirroring
    /// `with_decode_ssd_pool`'s pattern; unlike that pool, `Gemma4SlotPool`
    /// allocates its per-layer slot arenas eagerly at construction (fixed
    /// `Q4kSoaExperts`/`Q5_1SoaExperts` shape), so this accessor takes `gpu`.
    /// Only meaningful when `LAIATH_MOE_SSD_ENABLE=1`; callers gate on that
    /// flag before calling this so the default (fully-resident) path never
    /// touches it. NOT YET WIRED into any MoE forward call site (a later
    /// task) — this accessor exists so that task's call-site wiring has
    /// somewhere to plug in.
    pub fn with_gemma4_slot_pool<R>(
        &self,
        gpu: &GpuDevice,
        f: impl FnOnce(&mut super::expert_slot_pool::Gemma4SlotPool) -> Result<R, anyhow::Error>,
    ) -> Result<R, anyhow::Error> {
        let mut guard = self.gemma4_slot_pool.lock().unwrap();
        if guard.is_none() {
            let store_dir = super::expert_ssd_store::moe_ssd_store_dir(&self.gguf_path);
            *guard = Some(super::expert_slot_pool::Gemma4SlotPool::new(
                &store_dir, self.n_layers, self.n_experts,
                self.hidden_size, self.intermediate_size, gpu,
            )?);
        }
        f(guard.as_mut().unwrap())
    }

    /// Run the closure with the lazily-built `PrefillPrefetchPool` (MoE
    /// SSD-offload Task #6). Shared by every `load_layer` caller — the
    /// double buffer is keyed purely by layer index, so a prefill call and a
    /// later decode-offload call for the same layer both hit the same
    /// resident/in-flight bookkeeping. Only constructed/consulted when
    /// `LAIATH_MOE_SSD_ENABLE=1`.
    pub fn with_prefill_pool<R>(
        &self,
        f: impl FnOnce(&super::expert_prefill_pool::PrefillPrefetchPool) -> R,
    ) -> R {
        let mut guard = self.prefill_pool.lock().unwrap();
        if guard.is_none() {
            let store_dir = super::expert_ssd_store::moe_ssd_store_dir(&self.gguf_path);
            *guard = Some(super::expert_prefill_pool::PrefillPrefetchPool::new(
                store_dir, self.n_layers,
            ));
        }
        f(guard.as_ref().unwrap())
    }

    /// Run the closure with the lazily-built `PrefillSoaPipeline` (task
    /// `smoe-pruned-v2-wl14-gaps` Step 1). Only constructed when
    /// `prefill_soa_arena::prefill_arena_enabled()` — callers must check
    /// that flag before calling this accessor (mirrors `with_prefill_pool`'s
    /// `LAIATH_MOE_SSD_ENABLE` gating convention). Capacity is the EXACT max,
    /// over every already-resident layer's ACTUAL routed-expert dtypes
    /// (`gate_exp_dtype`/`up_exp_dtype`/`down_exp_dtype` — already-loaded
    /// metadata, no file/header scan), of `exact_layer_capacity_bytes`; only
    /// falls back to the closed-form `conservative_capacity_bytes` bound in
    /// the degenerate case where `self.layers` is empty (no resident-dtype
    /// sample exists yet — not expected on the resident-alias fast path this
    /// pipeline targets, but kept as a safety net rather than panicking).
    pub fn with_prefill_soa_pipeline<R>(
        &self,
        gpu: &GpuDevice,
        f: impl FnOnce(&mut super::prefill_soa_arena::PrefillSoaPipeline) -> Result<R, anyhow::Error>,
    ) -> Result<R, anyhow::Error> {
        let mut guard = self.prefill_soa_pipeline.lock().unwrap();
        if guard.is_none() {
            let capacity_bytes = self.layers.iter()
                .map(|l| super::prefill_soa_arena::exact_layer_capacity_bytes(
                    l.moe.gate_exp_dtype, l.moe.up_exp_dtype, l.moe.down_exp_dtype,
                    self.n_experts, self.intermediate_size, self.hidden_size,
                ))
                .collect::<Result<Vec<usize>, _>>()?
                .into_iter()
                .max()
                .unwrap_or_else(|| super::prefill_soa_arena::conservative_capacity_bytes(
                    self.n_experts, self.intermediate_size, self.hidden_size,
                ));
            // Device-gather path (plan 10-10 §3.3): SSD misses are read into the slot's pinned
            // buffer, one 4 KiB-aligned block each -> slack for the alignment padding.
            let ssd_slack = if Self::prefill_device_gather_on() { self.n_experts * 4160 + 4096 } else { 0 };
            *guard = Some(super::prefill_soa_arena::PrefillSoaPipeline::new_with_ssd_slack(gpu, capacity_bytes, ssd_slack)?);
        }
        f(guard.as_mut().unwrap())
    }

    /// Drop the lazily-built `PrefillSoaPipeline` (its 2 device-arena +
    /// pinned-host slots — task `smoe-pruned-v2-wl14-gaps` Step 1) once
    /// prefill is genuinely, fully done for this request — freeing the
    /// ~0.7GB device + ~0.7GB pinned-host it would otherwise hold resident
    /// as dead weight through the whole decode loop (UMA budget concern,
    /// `docs/architecture/authoritative-architecture.md` §6 invariant 1).
    /// No-op when `prefill_soa_arena::prefill_arena_enabled()` is false or
    /// the pipeline was never constructed (e.g. this request never took the
    /// fast path). Callers MUST only call this once the whole (possibly
    /// chunked) prefill for a request has finished — calling it between
    /// chunks of the SAME request would defeat the pipeline's cross-chunk
    /// device-arena reuse (see call sites in `laiath-engine`'s
    /// `run_prefill_chunk` post-prefill-state branches and the DFlash2
    /// bypass driver, both of which only reach this point once the request
    /// has actually transitioned out of prefill).
    pub fn release_prefill_soa_pipeline(&self) {
        if !super::prefill_soa_arena::prefill_arena_enabled() {
            return;
        }
        self.release_prefill_rings();
        // dGPU 3-tier: the pipeline (2 device arenas + gather staging + 2 pinned host buffers)
        // is already reserved in the KV budget (`prefill_arena_reserve`) and the host budget, so
        // freeing it buys no memory; re-building it every request churned ~1.5 GB of device and
        // ~1 GB of pinned host allocations per request (fdinfo oscillation of the pooled
        // staging, TTM churn). Keep it; only the rings' pins are released (task 10-10 V13).
        if super::expert_ssd_store::dgpu_tiers_active() {
            return;
        }
        *self.prefill_soa_pipeline.lock().unwrap() = None;
    }

    /// `release_prefill_soa_pipeline` for an ERROR path that unwound from the
    /// MIDDLE of a prefill layer loop (the `ChunkClass::Fatal` arm in
    /// `laiath-engine`'s `run_prefill_chunk` driver — e.g. an
    /// `expert_prefill_pool::take()` failure).
    ///
    /// The plain release is only safe where prefill's own end-of-layer-loop
    /// fence has already drained the device: `Slot::arena` is a
    /// `DeviceArena`, whose `Drop` frees device USM IMMEDIATELY, so dropping
    /// the pipeline while a slot's H2D copy is issued and its consuming MoE
    /// kernels are still in flight is a device use-after-free, not merely an
    /// early reclaim (the same hazard `forward::qwen::prefill`'s per-layer
    /// arena-free drain guards against). An error unwind has no such fence,
    /// so drain here before dropping.
    ///
    /// The `gpu.sync()` is paid only when a pipeline actually exists (flag on
    /// AND already built), so the default arena-off path is unchanged.
    pub fn release_prefill_soa_pipeline_drained(&self, gpu: &GpuDevice) {
        if !super::prefill_soa_arena::prefill_arena_enabled() {
            return;
        }
        self.release_prefill_rings();
        if let Ok(mut guard) = self.prefill_soa_pipeline.lock() {
            if guard.is_none() {
                return;
            }
            gpu.sync();
            *guard = None;
        }
    }

    /// Tell the lazily-built `PrefillSoaPipeline` (if any) that the device
    /// is now fully idle — the caller just did its OWN `gpu.sync()` for an
    /// unrelated reason (e.g. `prefill_from_pos_qwen`'s end-of-layer-loop
    /// R97c fence), which also proves every pipeline-slot reader has
    /// retired. Lets the pipeline's NEXT `prepare()` call skip a redundant
    /// per-slot drain. No-op when the flag is off or the pipeline was never
    /// built.
    ///
    /// SAFETY-CRITICAL caller precondition: only valid at a point where
    /// every already-prepared slot's CONSUMING compute kernels have been
    /// ENQUEUED — see `PrefillSoaPipeline::note_device_idle`'s doc comment.
    /// In particular it must NOT be called from a drain that sits after a
    /// lookahead `prepare(N+1)` whose reader is only submitted in the next
    /// loop iteration.
    pub fn note_prefill_pipeline_device_idle(&self) {
        self.prefill_device_idle();
    }

    /// Request-end hook (engine_close): print the cumulative `[moe_tiers] table stats` line when
    /// the device expert table is active (plan 10-10 §3.7; the pool is never dropped at exit).
    pub fn log_table_stats_if_active(&self) {
        // qwen4exp decode PLE prefetch stats (request end; no-op for other archs / no decode steps).
        if let Some(pf) = self.qwen4exp.as_ref().and_then(|g| g.ple_prefetch.as_ref()) {
            pf.log_stats();
        }
        // qwen4moe PLE prefetch stats (+ `[ple_ssd] stats` for the SSD source), same request-end point.
        if let Some(pf) = self.qwen4moe.as_ref().and_then(|g| g.ple_prefetch.as_ref()) {
            pf.log_stats();
        }
        // Streaming tiered pool: cumulative `[moe_tiers] stats` line per finished request (no-op without tiers / in table mode).
        if let Ok(mut guard) = self.decode_ssd_pool.lock() {
            if let Some(pool) = guard.as_mut() {
                pool.log_stream_tier_stats();
            }
        }
        if let Some(r) = super::cpu_expert::rt() {
            if r.mode() == super::cpu_expert::CpuMode::Stream {
                super::cpu_expert::print_lines();
                return;
            }
        }
        if !super::expert_ssd_store::table_active() {
            return;
        }
        if let Ok(guard) = self.decode_ssd_pool.lock() {
            if let Some(pool) = guard.as_ref() {
                pool.log_table_stats();
            }
            super::cpu_expert::print_lines();
        }
    }

    /// Request-end fold hook (driver thread, `finalize`): drains the prefetch side queue and folds the overlay
    /// counters (plan §10.1). Same gate / lock pattern as `log_table_stats_if_active`.
    pub fn table_request_end_if_active(&self) {
        if let Some(r) = super::cpu_expert::rt() {
            if r.mode() == super::cpu_expert::CpuMode::Stream {
                super::cpu_expert::print_lines();
                return;
            }
        }
        if !super::expert_ssd_store::table_active() {
            return;
        }
        if let Ok(mut guard) = self.decode_ssd_pool.lock() {
            if let Some(pool) = guard.as_mut() {
                pool.table_prefetch_request_end();
            }
            super::cpu_expert::print_lines();
        }
    }

    /// End-of-prefill / device-idle notification: hands the device-gather rings' pins and SSD
    /// reads back to the host pool (waits each ring's event, never `gpu.sync()`; plan 10-10
    /// §3.3 step 5) and tells the legacy slot fence the device is idle. Same caller
    /// precondition as `PrefillSoaPipeline::note_device_idle`.
    pub fn prefill_device_idle(&self) {
        if !super::prefill_soa_arena::prefill_arena_enabled() {
            return;
        }
        self.release_prefill_rings();
        if let Ok(mut guard) = self.prefill_soa_pipeline.lock() {
            if let Some(pipeline) = guard.as_mut() {
                pipeline.note_device_idle();
            }
        }
    }

    /// Device gather gate: `dgpu_tiers_active() && prefill_from_tiers_enabled() && device_gather_enabled()`.
    fn prefill_device_gather_on() -> bool {
        super::expert_ssd_store::dgpu_tiers_active()
            && super::expert_ssd_store::prefill_from_tiers_enabled()
            && super::expert_ssd_store::device_gather_enabled()
    }

    /// Wait both gather rings' events and release their pins / insert their SSD reads into
    /// free host slots (pipeline lock and pool lock are taken one at a time, never nested).
    pub fn release_prefill_rings(&self) {
        let holds = match self.prefill_soa_pipeline.lock() {
            Ok(mut g) => g.as_mut().map(|p| p.take_all_rings()).unwrap_or_default(),
            Err(_) => return,
        };
        if holds.is_empty() {
            return;
        }
        let _ = self.with_decode_ssd_pool(|pool| {
            for (ring, h) in &holds {
                pool.release_prefill_pins(h.layer, *ring, &h.ssd_read());
            }
            Ok(())
        });
    }

    /// Whether layer `i` qualifies for `load_layer_prefill_pipelined`'s
    /// resident-layer alias + `PrefillSoaPipeline` fast path at this
    /// `seq_len` — extracted from `load_layer_prefill_pipelined` so
    /// `prefill.rs`'s lookahead loop can check eligibility for layer `i+1`
    /// BEFORE calling `prepare_prefill_layer_pipelined(i+1, ...)` ahead of
    /// time (while layer `i`'s compute is still in flight), without
    /// duplicating this predicate.
    pub fn prefill_pipeline_fast_path_eligible(&self, i: usize, seq_len: usize) -> bool {
        if !super::prefill_soa_arena::prefill_arena_enabled()
            || !super::expert_ssd_store::moe_ssd_enabled()
        {
            return false;
        }
        let short_chunk = seq_len < super::utils::moe_group_gemm_min_seq_len();
        let need_routed_aos = short_chunk && match self.layers.get(i) {
            Some(l) => !super::layers::moe_qwen::routed_gate_up_fused_ok(
                l.moe.gate_exp_dtype, l.moe.up_exp_dtype),
            None => true,
        };
        !need_routed_aos
            && i < self.layers.len() && !self.fold_mode && !self.config.is_gemma4()
            && self.layers[i].moe.gate_exps.len() == 0
    }

    /// dGPU 3-tier prefill image (plan §3.6b): snapshot+pin under the pool lock, build the
    /// `PrefillLayerSoa` with the lock released (D2H from VRAM slots, memcpy from host
    /// slots, SSD for misses), then unpin and insert SSD-read experts into FREE host
    /// slots only (prefill never evicts). Pins are always released, also on error.
    fn assemble_prefill_layer_from_tiers(
        &self, i: usize,
    ) -> Result<super::expert_prefill_pool::PrefillLayerSoa, anyhow::Error> {
        let t0 = Instant::now();
        let (sources, slot_bytes) = self.with_decode_ssd_pool(|pool| {
            let src = pool.snapshot_layer_sources(i, 0)?;
            Ok((src, pool.tier_slot_bytes()))
        })?;
        let store_dir = super::expert_ssd_store::moe_ssd_store_dir(&self.gguf_path);
        let res = super::expert_prefill_pool::assemble_layer_from_tiers_gpu(
            &store_dir, i, self.n_experts, &sources, slot_bytes,
        );
        let ssd_read: Vec<(usize, *const u8)> = match &res {
            Ok(a) => a.ssd_read.clone(),
            Err(_) => Vec::new(),
        };
        let inserted = self.with_decode_ssd_pool(|pool| Ok(pool.release_prefill_pins(i, 0, &ssd_read)))?;
        let asm = res?;
        let us = t0.elapsed().as_micros() as u64;
        tracing::debug!(
            "[moe_tiers] prefill layer={i} src vram={} host={} ssd={} inserted_host={inserted} evicted=0 us={us}",
            asm.n_vram, asm.n_host, asm.n_ssd
        );
        self.note_prefill_chunk_layer(i, "host", asm.n_vram, asm.n_host, asm.n_ssd, inserted, us, 0, 0);
        Ok(asm.soa)
    }

    /// Per-chunk `[moe_tiers] prefill_chunk` summary: accumulate over layers 0..=last (prefill is
    /// serialized per engine); `mode` = `host` (legacy assembly) or `gather` (device gather).
    #[allow(clippy::too_many_arguments)]
    fn note_prefill_chunk_layer(
        &self, i: usize, mode: &str, n_vram: usize, n_host: usize, n_ssd: usize, inserted: usize, us: u64,
        staged: usize, zerocopy: usize,
    ) {
        static ACC: std::sync::Mutex<[u64; 8]> = std::sync::Mutex::new([0; 8]);
        static CHUNK_T0: std::sync::Mutex<Option<Instant>> = std::sync::Mutex::new(None);
        let mut acc = ACC.lock().unwrap_or_else(|e| e.into_inner());
        if i == 0 {
            *acc = [0; 8];
            *CHUNK_T0.lock().unwrap_or_else(|e| e.into_inner()) = Some(Instant::now());
        }
        if i + 1 == self.layers.len() && super::prefill_soa_arena::prefill_profile_enabled() {
            // wall from layer 0's prepare to the last layer's prepare (diagnostic)
            if let Some(t) = *CHUNK_T0.lock().unwrap_or_else(|e| e.into_inner()) {
                eprintln!("[prefill-prof] stage=chunk mode={mode} wall_us={} prep_us_sum={}", t.elapsed().as_micros(), acc[5] + us);
            }
        }
        acc[0] += 1;
        acc[1] += n_vram as u64;
        acc[2] += n_host as u64;
        acc[3] += n_ssd as u64;
        acc[4] += inserted as u64;
        acc[5] += us;
        acc[6] += staged as u64;
        acc[7] += zerocopy as u64;
        if i + 1 == self.layers.len() {
            eprintln!(
                "[moe_tiers] prefill_chunk layers={} src vram={} host={} ssd={} inserted_host={} evicted=0 us={} mode={mode} staged={} zerocopy={}",
                acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7]
            );
        }
    }

    /// Device-gather prefill layer (plan 10-10 §3.3): pipeline lock (wait ring event) / pool lock
    /// (release the ring's previous pins, snapshot+pin layer `i`) / pipeline lock (gather) —
    /// never nested. Every `Err` after the snapshot waits the ring and releases its pins (RT-05).
    fn prepare_prefill_layer_gather(
        &self, i: usize, gpu: &GpuDevice, moe: &mut MoeWeights,
    ) -> Result<(), anyhow::Error> {
        let t0 = Instant::now();
        // Staged one layer ahead (`stage_prefill_layer_pipelined`): only the gather phase is left.
        let staged = self.prefill_soa_pipeline.lock().ok()
            .and_then(|g| g.as_ref().and_then(|p| p.staged_layer())) == Some(i);
        if staged {
            let store_dir = super::expert_ssd_store::moe_ssd_store_dir(&self.gguf_path);
            let ring = self.prefill_soa_pipeline.lock().ok().and_then(|g| g.as_ref().map(|p| p.peek_ring())).unwrap_or(0);
            let res = self.with_prefill_soa_pipeline(gpu, |p| {
                p.gather_staged(i, moe, self.n_experts, self.intermediate_size, self.hidden_size, &store_dir)
            });
            let rep = match res {
                Ok(r) => r,
                Err(e) => {
                    self.release_prefill_ring(ring, i);
                    return Err(e);
                }
            };
            let (n_host, inserted) = (rep.host, rep.inserted);
            eprintln!(
                "[moe_tiers] prefill_gather layer={i} ring={} vram={} staged={} zerocopy={} ssd={} h2d_bytes={} gather_bytes={} planes_bytes={} host_us={}",
                rep.ring, rep.vram, rep.staged, rep.zerocopy, rep.ssd, rep.h2d_bytes, rep.gather_bytes, rep.planes_bytes, rep.host_us
            );
            self.note_prefill_chunk_layer(
                i, "gather", rep.vram, n_host, rep.ssd, inserted, rep.host_us, rep.staged, rep.zerocopy,
            );
            return Ok(());
        }
        // 1. pipeline lock: ring r's previous gather is done -> its pins/SSD reads are free to release.
        let (ring, hold) = self.with_prefill_soa_pipeline(gpu, |p| {
            let r = p.peek_ring();
            Ok((r, p.take_ring(r)))
        })?;
        let ring_wait_us = t0.elapsed().as_micros();
        // 2. pool lock: release, then snapshot + pin layer i under ring r.
        let (sources, slot_bytes, inserted) = self.with_decode_ssd_pool(|pool| {
            let inserted = hold.as_ref().map_or(0, |h| pool.release_prefill_pins(h.layer, ring, &h.ssd_read()));
            let src = pool.snapshot_layer_sources(i, ring)?;
            Ok((src, pool.tier_slot_bytes(), inserted))
        })?;
        // 3. no pool lock: stage + gather.
        let store_dir = super::expert_ssd_store::moe_ssd_store_dir(&self.gguf_path);
        let res = self.with_prefill_soa_pipeline(gpu, |p| {
            p.prepare_from_tiers(i, moe, self.n_experts, self.intermediate_size, self.hidden_size,
                                 &store_dir, &sources, slot_bytes)
        });
        let rep = match res {
            Ok(r) => r,
            Err(e) => {
                let hold = self.prefill_soa_pipeline.lock().ok()
                    .and_then(|mut g| g.as_mut().and_then(|p| p.take_ring(ring)));
                let _ = self.with_decode_ssd_pool(|pool| {
                    let ssd = hold.as_ref().map(|h| h.ssd_read()).unwrap_or_default();
                    pool.release_prefill_pins(i, ring, &ssd);
                    Ok(())
                });
                return Err(e);
            }
        };
        let n_host = sources.iter().filter(|s| matches!(s, super::expert_host_pool::ExpertSource::Host(_))).count();
        if super::prefill_soa_arena::prefill_profile_enabled() {
            eprintln!("[prefill-prof] stage=gather_layer layer={i} ring_wait_us={ring_wait_us} total_us={}", t0.elapsed().as_micros());
        }
        eprintln!(
            "[moe_tiers] prefill_gather layer={i} ring={} vram={} staged={} zerocopy={} ssd={} h2d_bytes={} gather_bytes={} planes_bytes={} host_us={}",
            rep.ring, rep.vram, rep.staged, rep.zerocopy, rep.ssd, rep.h2d_bytes, rep.gather_bytes, rep.planes_bytes, rep.host_us
        );
        self.note_prefill_chunk_layer(
            i, "gather", rep.vram, n_host, rep.ssd, inserted, t0.elapsed().as_micros() as u64, rep.staged, rep.zerocopy,
        );
        Ok(())
    }

    /// RT-05 cleanup of one ring: wait its gather event / staged copies (`take_ring`) and
    /// release the pins it owes for `layer` (plus its SSD reads, insert-if-free).
    fn release_prefill_ring(&self, ring: usize, layer: usize) {
        let hold = self.prefill_soa_pipeline.lock().ok()
            .and_then(|mut g| g.as_mut().and_then(|p| p.take_ring(ring)));
        let _ = self.with_decode_ssd_pool(|pool| {
            let ssd = hold.as_ref().map(|h| h.ssd_read()).unwrap_or_default();
            pool.release_prefill_pins(hold.as_ref().map_or(layer, |h| h.layer), ring, &ssd);
            Ok(())
        });
    }

    /// dGPU device gather, one layer ahead (task 10-10 Step 0): right after layer `i-1` was
    /// prepared (its gather kernel enqueued), pin layer `i`'s sources on the next ring and
    /// SUBMIT its staged H2D copies, so they run under layer `i-1`'s compute instead of
    /// stalling layer `i`'s attention behind the gather barrier. `prepare_prefill_layer_pipelined(i)`
    /// then only attaches views and launches the gather. No-op unless the device gather is on
    /// and layer `i` qualifies for the pipeline at `seq_len`.
    pub fn stage_prefill_layer_pipelined(&self, i: usize, gpu: &GpuDevice, seq_len: usize) -> Result<(), anyhow::Error> {
        if !Self::prefill_device_gather_on()
            || i >= self.n_layers
            || !self.prefill_pipeline_fast_path_eligible(i, seq_len)
        {
            return Ok(());
        }
        // 1. pipeline lock: the next ring's previous gather (layer i-2) retired long ago.
        let (ring, hold, already) = self.with_prefill_soa_pipeline(gpu, |p| {
            let r = p.peek_ring();
            if p.staged_layer() == Some(i) {
                return Ok((r, None, true));
            }
            Ok((r, p.take_ring(r), false))
        })?;
        if already {
            return Ok(());
        }
        // 2. pool lock: release, then snapshot + pin layer i under ring r.
        let (sources, slot_bytes, inserted) = self.with_decode_ssd_pool(|pool| {
            let inserted = hold.as_ref().map_or(0, |h| pool.release_prefill_pins(h.layer, ring, &h.ssd_read()));
            let src = pool.snapshot_layer_sources(i, ring)?;
            Ok((src, pool.tier_slot_bytes(), inserted))
        })?;
        // 3. no pool lock: SSD reads + staged H2D submit.
        let store_dir = super::expert_ssd_store::moe_ssd_store_dir(&self.gguf_path);
        let moe = &self.layers[i].moe;
        let res = self.with_prefill_soa_pipeline(gpu, |p| {
            p.stage_from_tiers(i, moe, self.n_experts, self.intermediate_size, self.hidden_size,
                               &store_dir, &sources, slot_bytes)?;
            p.note_staged_inserted(inserted);
            Ok(())
        });
        if let Err(e) = res {
            self.release_prefill_ring(ring, i);
            return Err(e);
        }
        Ok(())
    }

    /// Do the resident-layer alias + pool.take + `PrefillSoaPipeline::prepare`
    /// work for layer `i` RIGHT NOW. Callers MUST have already confirmed
    /// `prefill_pipeline_fast_path_eligible(i, seq_len)` — this function does
    /// not re-check it, so it can be called either synchronously (for the
    /// "current" layer, e.g. the very first layer of a request) or AHEAD OF
    /// TIME for layer `i+1` while layer `i`'s compute kernels are still
    /// in-flight on the GPU (the real Lever B overlap — see `prefill.rs`'s
    /// lookahead loop and `prefill_soa_arena::PrefillSoaPipeline::prepare`'s
    /// per-slot `pending` fence, which transparently syncs instead of
    /// overlapping when the target slot isn't proven idle yet).
    ///
    /// Logs `take_wait_ms`/`convert_ms` under `LAIATH_PREFILL_POOL_PROFILE`
    /// (same env var + log line shape as `load_layer_prefill`'s own
    /// instrumentation) so the pipelined path's per-layer convert cost is
    /// observable during an A/B benchmark — this path used to silently drop
    /// that log line before this fix.
    pub fn prepare_prefill_layer_pipelined(&self, i: usize, gpu: &GpuDevice) -> Result<PrefillLayer<'_>, anyhow::Error> {
        let t_take = Instant::now();
        let mut layer = self.layers[i].alias();
        // dGPU device gather (plan 10-10 §3.3): the arena is built on device from the tiers;
        // no host image, no PrefillLayerSoa. `LAIATH_MOE_DEVICE_GATHER=0` -> the path below.
        if Self::prefill_device_gather_on() {
            self.prepare_prefill_layer_gather(i, gpu, &mut layer.moe)?;
            if laiath_diag::diag_env!("LAIATH_PREFILL_POOL_PROFILE").is_ok() {
                eprintln!("[prefill-pool] layer={i} (gather) convert_ms={}", t_take.elapsed().as_millis());
            }
            return Ok(PrefillLayer::new(layer));
        }
        // dGPU 3-tier (WP5): source the layer image from VRAM/host tiers (SSD only for
        // misses). This branch must skip request(i)/request(i+1)/take(i): a request(i+1)
        // would start a whole-layer background SSD read the tiered path never uses.
        // iGPU / LAIATH_MOE_PREFILL_FROM_TIERS=0: the PrefillPrefetchPool path, unchanged.
        let soa = if super::expert_ssd_store::dgpu_tiers_active()
            && super::expert_ssd_store::prefill_from_tiers_enabled()
        {
            std::sync::Arc::new(self.assemble_prefill_layer_from_tiers(i)?)
        } else {
            self.with_prefill_pool(|pool| {
                pool.request(i);
                pool.request(i + 1);
                pool.take(i)
            })?
        };
        let take_wait_ms = t_take.elapsed().as_millis();
        let t_convert = Instant::now();
        self.with_prefill_soa_pipeline(gpu, |pipeline| {
            pipeline.prepare(
                i, &mut layer.moe, gpu, self.n_experts, self.intermediate_size, self.hidden_size,
                /*is_gemma_fused_q4k=*/false, &soa,
            )
        })?;
        let convert_ms = t_convert.elapsed().as_millis();
        if laiath_diag::diag_env!("LAIATH_PREFILL_POOL_PROFILE").is_ok() {
            eprintln!("[prefill-pool] layer={i} (pipelined) take_wait_ms={take_wait_ms} convert_ms={convert_ms}");
        }
        Ok(PrefillLayer::new(layer))
    }

    /// Pipelined variant of `load_layer_prefill` (task `smoe-pruned-v2-wl14-gaps`
    /// Step 1, Lever A/B). When `prefill_soa_arena::prefill_arena_enabled()`
    /// is false (default), delegates UNCHANGED to `load_layer_prefill` — the
    /// default path is byte-identical to today. When enabled AND
    /// `prefill_pipeline_fast_path_eligible`, routes through
    /// `prepare_prefill_layer_pipelined`. Falls back to the unpipelined path
    /// for any layer that doesn't qualify for the resident-layer alias
    /// (streaming/fold/gemma4/non-resident `i`, or `need_routed_aos`) — the
    /// pipeline only replaces the hot steady-state case.
    ///
    /// This is the SYNCHRONOUS entry point (no lookahead) — used for the
    /// very first layer of a request (nothing was prepared ahead of time
    /// yet) and as `prefill.rs`'s fallback whenever a lookahead-prepared
    /// slot doesn't match the layer actually being consumed. The real
    /// overlap comes from `prefill.rs` calling `prepare_prefill_layer_pipelined`
    /// directly, ahead of time, for `i+1` while `i`'s compute is in flight —
    /// see that call site's comments.
    pub fn load_layer_prefill_pipelined(
        &self, i: usize, gpu: &GpuDevice, seq_len: usize,
    ) -> Result<PrefillLayer<'_>, anyhow::Error> {
        if !self.prefill_pipeline_fast_path_eligible(i, seq_len) {
            return self.load_layer_prefill(i, gpu, seq_len);
        }
        self.prepare_prefill_layer_pipelined(i, gpu)
    }

    /// MoE SSD-offload Task #6 heatmap: lazily allocates a flat
    /// `n_layers * n_experts` atomic counter array on first use (only when
    /// `LAIATH_MOE_SSD_ENABLE` is on) and hands it to `f`. `AtomicU64` has no
    /// `Clone`, so the vec is built via `.map(...).collect()`.
    pub fn with_prefill_expert_heat<R>(
        &self,
        f: impl FnOnce(&Vec<std::sync::atomic::AtomicU64>) -> R,
    ) -> R {
        let mut guard = self.prefill_expert_heat.lock().unwrap();
        if guard.is_none() {
            *guard = Some(
                (0..self.n_layers * self.n_experts)
                    .map(|_| std::sync::atomic::AtomicU64::new(0))
                    .collect(),
            );
        }
        f(guard.as_ref().unwrap())
    }

    /// MoE SSD-offload Task #6 warm-start: for each layer, take that layer's
    /// hottest experts (by the prefill selection-frequency heatmap, up to
    /// decode's pool capacity for that layer) and pre-fetch them into
    /// `decode_ssd_pool` so the first decode step starts warm instead of
    /// cold. No-op if the heatmap was never allocated (SSD-offload off, or
    /// no prefill ran this session). Call once, right before the first
    /// decode step of a request/generation session — not per token.
    pub fn warm_start_decode_pool_from_heat(&self) {
        if !super::expert_ssd_store::moe_ssd_enabled() {
            return;
        }
        if super::expert_ssd_store::table_active() {
            // Device table (10-10 P4): seed the VRAM/host placement from this prefill's heat through the
            // table's own A/B/C maintenance protocol (prior = 64 decode tokens' worth of lookups per layer).
            let max_swaps = super::expert_ssd_store::table_seed_max();
            if max_swaps == 0 {
                return;
            }
            let snap: Vec<u64> = {
                let g = self.prefill_expert_heat.lock().unwrap();
                match g.as_ref() {
                    Some(h) => h.iter().map(|a| a.load(std::sync::atomic::Ordering::Relaxed)).collect(),
                    None => return,
                }
            };
            let prior = 64 * self.n_experts_used.max(1) as u64;
            if let Err(e) = self.with_decode_ssd_pool(|pool| pool.table_seed_from_heat(&snap, prior, max_swaps)) {
                eprintln!("[moe_tiers] table seed failed: {e:#}");
            }
            return;
        }
        let heat_guard = self.prefill_expert_heat.lock().unwrap();
        let heat = match heat_guard.as_ref() {
            Some(h) => h,
            None => return,
        };
        for layer in 0..self.n_layers {
            let capacity = self
                .with_decode_ssd_pool(|pool| Ok(pool.capacity(layer)))
                .unwrap_or(0);
            if capacity == 0 {
                continue;
            }
            let base = layer * self.n_experts;
            let mut counts: Vec<(usize, u64)> = (0..self.n_experts)
                .map(|e| (e, heat[base + e].load(std::sync::atomic::Ordering::Relaxed)))
                .collect();
            counts.sort_unstable_by(|a, b| b.1.cmp(&a.1));
            let hottest: Vec<usize> = counts
                .into_iter()
                .filter(|&(_, c)| c > 0)
                .take(capacity)
                .map(|(e, _)| e)
                .collect();
            if hottest.is_empty() {
                continue;
            }
            if let Err(e) = self.with_decode_ssd_pool(|pool| pool.warm_seed(layer, &hottest)) {
                eprintln!(
                    "[moe-ssd-offload] warm-start: layer {layer} warm_seed failed: {e:#}"
                );
            }
        }
        drop(heat_guard);
    }

    /// Pin all layers' non-expert weights persistently in VRAM.
    /// Allocates one shared arena for all layers' attention/norm/shared-expert tensors.
    /// Eliminates per-layer H2D transfers during forward passes.
    ///
    /// Default path: one shared arena for all tensors.

    /// SOA-path variant: shared arena for permanent tensors, per-layer SOA arenas.
    pub fn pin_streaming_layers(&self, gpu: &GpuDevice) -> Result<PinnedLayers, anyhow::Error> {
        let t0 = Instant::now();

        // Calculate permanent-only size for the shared arena.
        // SOA-eligible tensors go into per-layer _soa_source_arena instead.
        let mut perm_total = 0usize;
        for i in 0..self.n_layers {
            let mut names = layer_tensor_names_qwen(&self.gguf, i, self.layer_types[i]);
            names.retain(|n| {
                !n.ends_with("ffn_gate_exps.weight")
                && !n.ends_with("ffn_up_exps.weight")
                && !n.ends_with("ffn_down_exps.weight")
            });
            let (perm, _soa, _kq) = split_arena_sizes(&self.gguf, &names);
            perm_total += perm + 4096; // padding per layer
        }

        eprintln!("[weights] Pinning {} layers' streaming weights: {:.1} MB permanent arena",
            self.n_layers, perm_total as f64 / 1024.0 / 1024.0);

        let mut arena = DeviceArena::new(gpu, perm_total)?;
        let cache = self.weight_cache.as_ref();

        let verbose = laiath_diag::diag_env!("LAIATH_VERBOSE").is_ok();
        let mut cum_soa_kq_mb = 0f64;
        let mut layers = Vec::with_capacity(self.n_layers);
        for i in 0..self.n_layers {
            if verbose {
                let mut names = layer_tensor_names_qwen(&self.gguf, i, self.layer_types[i]);
                names.retain(|n| {
                    !n.ends_with("ffn_gate_exps.weight")
                    && !n.ends_with("ffn_up_exps.weight")
                    && !n.ends_with("ffn_down_exps.weight")
                });
                let (_p, soa, kq) = split_arena_sizes(&self.gguf, &names);
                cum_soa_kq_mb += (soa + kq) as f64 / 1024.0 / 1024.0;
                eprintln!("[weights]   pin layer {i} ({:?}): soa={:.1}MB kq={:.1}MB cum_soa_kq={:.1}MB",
                    self.layer_types[i],
                    soa as f64 / 1024.0 / 1024.0, kq as f64 / 1024.0 / 1024.0, cum_soa_kq_mb);
            }
            let layer = load_layer_streaming_into_arena(
                i, self.layer_types[i], &self.gguf, &mut arena, gpu, cache,
            )?;
            layers.push(layer);
        }

        let ms = t0.elapsed().as_millis();
        eprintln!("[weights] All {} layers pinned in VRAM ({:.1} MB used, {}ms)",
            self.n_layers, arena.used() as f64 / 1024.0 / 1024.0, ms);

        Ok(PinnedLayers { layers, _arena: arena })
    }
}

#[cfg(feature = "sycl")]
impl super::config::ModelParams for ModelWeights {
    fn hidden_size(&self) -> usize { self.hidden_size }
    fn n_heads(&self) -> usize { self.n_heads }
    fn n_kv_heads(&self) -> usize { self.n_kv_heads }
    fn head_dim(&self) -> usize { self.head_dim }
    fn config(&self) -> &super::config::ModelConfig { &self.config }
}

/// Q3_K CPU reference (ggml `dequantize_row_q3_K`) used as the oracle for the
/// Q3_K GPU kernels. Block layout (110 B / 256 values): hmask[32], qs[64],
/// scales[12], d: f16.
/// Outcome of the `LAIATH_DROP_TOKEN_EMBD_ARENA` decision.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum TokenEmbdDrop {
    Off,
    Keep(&'static str),
    Drop,
}

/// Pure decision: drop the device `token_embd` arena only when opted in, on qwen35moe, with an MTP
/// head as the sole device consumer (no DFlash2 / DSpark / DSpine, whose accepted-token gathers read
/// `weights.token_embd` on device), and a LM head that does not alias the table.
#[allow(clippy::too_many_arguments)]
pub fn token_embd_drop_decision(
    env_on: bool,
    is_qwen35moe: bool,
    mtp_attached: bool,
    lm_head_separate: bool,
    dflash2: bool,
    dspark: bool,
    dspine: bool,
    keep_env: bool,
) -> TokenEmbdDrop {
    if !env_on {
        return TokenEmbdDrop::Off;
    }
    if keep_env {
        return TokenEmbdDrop::Keep("LAIATH_KEEP_TOKEN_EMBD set");
    }
    if !is_qwen35moe {
        return TokenEmbdDrop::Keep("not qwen35moe");
    }
    if dflash2 || dspark || dspine {
        return TokenEmbdDrop::Keep("DFlash2/DSpark/DSpine configured (device token_embd consumer)");
    }
    if !mtp_attached {
        return TokenEmbdDrop::Keep("no MTP head attached (nothing to gain or verify)");
    }
    if !lm_head_separate {
        return TokenEmbdDrop::Keep("LM head SOA not built");
    }
    TokenEmbdDrop::Drop
}

#[cfg(test)]
mod tests {

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn token_embd_drop_decision_table() {
        use super::{token_embd_drop_decision as d, TokenEmbdDrop::*};
        // d(env_on, qwen35moe, mtp, lm_head_separate, dflash2, dspark, dspine, keep_env)
        assert_eq!(d(false, true, true, true, false, false, false, false), Off);
        assert_eq!(d(true, true, true, true, false, false, false, false), Drop);
        // positive control: each refusal flips the Drop outcome
        assert!(matches!(d(true, true, true, true, true, false, false, false), Keep(_)));
        assert!(matches!(d(true, true, true, true, false, true, false, false), Keep(_)));
        assert!(matches!(d(true, true, true, true, false, false, true, false), Keep(_)));
        assert!(matches!(d(true, false, true, true, false, false, false, false), Keep(_)));
        assert!(matches!(d(true, true, false, true, false, false, false, false), Keep(_)));
        assert!(matches!(d(true, true, true, false, false, false, false, false), Keep(_)));
        assert!(matches!(d(true, true, true, true, false, false, false, true), Keep(_)));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn token_embd_drop_refused_when_spec_decode_configured() {
        use super::{token_embd_drop_decision as d, TokenEmbdDrop::*};
        for (a, b, c) in [(true, false, false), (false, true, false), (false, false, true), (true, true, true)] {
            assert!(matches!(d(true, true, true, true, a, b, c, false), Keep(_)), "{a} {b} {c}");
        }
        assert_eq!(d(true, true, true, true, false, false, false, false), Drop);
    }
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefill_heat_lxpf_roundtrip() {
        use super::super::expert_table::{encode_table_profile, parse_table_profile};
        let counts: Vec<u64> = vec![0, 5, 9, 1, 700, 0, 3, 42];
        let bytes = encode_table_profile(2, 4, 64, &counts);
        let (got, steps) = parse_table_profile(&bytes, 2, 4).unwrap();
        assert_eq!(got, counts);
        assert_eq!(steps, 64);
        // positive control: a mutated count must differ after the round trip.
        let mut mutated = counts.clone();
        mutated[4] += 1;
        let (got_m, _) = parse_table_profile(&encode_table_profile(2, 4, 64, &mutated), 2, 4).unwrap();
        assert_ne!(got_m, counts);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ptq1_0_arena_offset_rounds_up_to_64() {
        use super::ptq1_0_arena_offset as r;
        assert_eq!(r(0), 0);
        assert_eq!(r(1), 64);
        assert_eq!(r(63), 64);
        assert_eq!(r(64), 64);
        assert_eq!(r(65), 128);
        let n: usize = 28 * 402;
        let want = n.div_ceil(64) * 64;
        assert_eq!(r(n), want);
        assert_eq!(r(n) % 64, 0);
    }

    /// ggml-style reference: unpack the 16 six-bit scales via the aux words.
    fn q3k_dequant_ggml(block: &[u8; 110], d_all: f32) -> [f32; 256] {
        let hm = &block[0..32];
        let qs = &block[32..96];
        let sc = &block[96..108];
        let mut aux = [0u32; 4];
        for i in 0..3 {
            aux[i] = u32::from_le_bytes([sc[4 * i], sc[4 * i + 1], sc[4 * i + 2], sc[4 * i + 3]]);
        }
        let (k1, k2) = (0x0303_0303u32, 0x0f0f_0f0fu32);
        let tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & k2) | (((tmp >> 4) & k1) << 4);
        aux[3] = ((aux[1] >> 4) & k2) | (((tmp >> 6) & k1) << 4);
        aux[0] = (aux[0] & k2) | ((tmp & k1) << 4);
        aux[1] = (aux[1] & k2) | (((tmp >> 2) & k1) << 4);
        let mut scales = [0i8; 16];
        for i in 0..4 {
            for (j, b) in aux[i].to_le_bytes().iter().enumerate() {
                scales[4 * i + j] = *b as i8;
            }
        }
        let mut out = [0f32; 256];
        let mut is = 0;
        let mut m = 1u8;
        let mut o = 0;
        for n in 0..2 {
            let q = &qs[n * 32..n * 32 + 32];
            let mut shift = 0;
            for _ in 0..4 {
                for half in 0..2 {
                    let dl = d_all * (scales[is] as i32 - 32) as f32;
                    is += 1;
                    for l in 0..16 {
                        let li = half * 16 + l;
                        let qv = ((q[li] >> shift) & 3) as i32 - if hm[li] & m != 0 { 0 } else { 4 };
                        out[o] = dl * qv as f32;
                        o += 1;
                    }
                }
                shift += 2;
                m <<= 1;
            }
        }
        out
    }

    /// Independent closed-form index formula for the same layout.
    fn q3k_value_closed_form(block: &[u8; 110], d_all: f32, i: usize) -> f32 {
        let g = i / 16;
        let low = if g < 8 { block[96 + g] & 0x0f } else { block[96 + g - 8] >> 4 };
        let high = (block[96 + 8 + (g % 4)] >> (2 * (g / 4))) & 3;
        let scale = (low | (high << 4)) as i32 - 32;
        let chunk = i / 128;
        let j = (i % 128) / 32;
        let l = i % 32;
        let q = ((block[32 + chunk * 32 + l] >> (2 * j)) & 3) as i32;
        let hm = block[l] & (1u8 << (chunk * 4 + j));
        d_all * scale as f32 * (q - if hm != 0 { 0 } else { 4 }) as f32
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn minicpm5_q3k_dequant_reference() {
        let mut block = [0u8; 110];
        // Deterministic hand-built pattern covering every field.
        for (i, b) in block.iter_mut().enumerate().take(32) { *b = (i as u8).wrapping_mul(37).wrapping_add(11); }
        for (i, b) in block[32..96].iter_mut().enumerate() { *b = (i as u8).wrapping_mul(91).wrapping_add(5); }
        for (i, b) in block[96..108].iter_mut().enumerate() { *b = (i as u8).wrapping_mul(53).wrapping_add(29); }
        let d_all = 0.5f32; // f16 0x3800
        block[108] = 0x00;
        block[109] = 0x38;
        let r = q3k_dequant_ggml(&block, d_all);
        for (i, &v) in r.iter().enumerate().take(256) {
            assert_eq!(v, q3k_value_closed_form(&block, d_all, i), "value {i}");
        }
        // Hand-checked anchor: all-zero hmask/qs/scales gives scale -32, q -4.
        let z = [0u8; 110];
        let rz = q3k_dequant_ggml(&z, d_all);
        assert!(rz.iter().all(|v| *v == 0.5 * -32.0 * -4.0));
    }
}

#[cfg(all(test, feature = "sycl"))]
mod ple_device_counter_tests {
    use super::*;
    use std::sync::atomic::Ordering;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4exp-ple", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ple_device_counter_counts_named_upload() {
        let before = PLE_DEVICE_BYTES.load(Ordering::Relaxed);
        count_ple_device_upload(super::super::arch::qwen4exp_ple::Qwen4ExpPle::TENSOR, 1024);
        let mid = PLE_DEVICE_BYTES.load(Ordering::Relaxed);
        assert_eq!(mid - before, 1024, "positive control: the PLE table name counts");
        count_ple_device_upload("blk.0.attn_q.weight", 4096);
        assert_eq!(PLE_DEVICE_BYTES.load(Ordering::Relaxed), mid, "another tensor name adds nothing");
    }

    fn info(name: &str, dtype: u32, n: u64) -> TensorInfo {
        TensorInfo { name: name.into(), n_dims: 1, dims: vec![n], dtype, offset: 0, n_elements: n, shard: 0 }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4exp-arch", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn arena_sizes_bf16_f32_loaded_roles_at_four_bytes() {
        // qwen4exp blk.0 router: BF16 [2560,512], loaded by `load_f32` -> 4 B/elem in the arena.
        assert_eq!(arena_tensor_bytes(&info("blk.0.ffn_gate_inp.weight", 30, 2560 * 512)), 2560 * 512 * 4);
        assert_eq!(arena_tensor_bytes(&info("blk.0.ffn_gate_inp_shexp.weight", 30, 2560)), 2560 * 4);
        assert_eq!(arena_tensor_bytes(&info("blk.0.hc_attn_norm.weight", 30, 10240)), 10240 * 4);
        // controls: raw-loaded BF16 keeps 2 B/elem; an F32 norm keeps its file bytes.
        assert_eq!(arena_tensor_bytes(&info("blk.0.hc_ffn_up.weight", 30, 320 * 10240)), 320 * 10240 * 2);
        assert_eq!(arena_tensor_bytes(&info("blk.0.ssm_alpha.weight", 30, 2560 * 48)), 2560 * 48 * 2);
        assert_eq!(arena_tensor_bytes(&info("blk.0.hc_ffn_norm.weight", 0, 10240)), 10240 * 4);
    }
}

#[cfg(all(test, feature = "sycl"))]
mod q5_1_soa_split_tests {
    use super::split_q5_1_to_soa;

    /// Build a synthetic packed Q5_1 AOS buffer for `n_blocks` blocks (24
    /// bytes/block: 2B d + 2B m + 4B qh + 16B qs). Each plane gets a
    /// recognizable, PER-BLOCK-DISTINCT byte pattern (base tag + block index)
    /// so a mis-split OR a reordering bug (e.g. block N's bytes landing at
    /// block M's slot) would both be caught — a uniform fill would only catch
    /// mis-split, not reordering.
    fn synth_q5_1_packed(n_blocks: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(n_blocks * 24);
        for blk in 0..n_blocks {
            let tag = blk as u8;
            // d: 2 bytes, tagged 0xA0 + blk (low nibble varies by block).
            out.push(0xA0u8.wrapping_add(tag));
            out.push(0xA1u8.wrapping_add(tag));
            // m: 2 bytes, tagged 0xB0 + blk.
            out.push(0xB0u8.wrapping_add(tag));
            out.push(0xB1u8.wrapping_add(tag));
            // qh: 4 bytes, tagged 0xC0 + blk (+ byte-within-plane offset).
            for k in 0..4u8 {
                out.push(0xC0u8.wrapping_add(tag).wrapping_add(k));
            }
            // qs: 16 bytes, tagged 0xD0 + blk (+ byte-within-plane offset).
            for k in 0..16u8 {
                out.push(0xD0u8.wrapping_add(tag).wrapping_add(k));
            }
        }
        out
    }

    #[test]
    fn split_q5_1_to_soa_round_trip_lengths_and_block_order() {
        let n_blocks = 5;
        let packed = synth_q5_1_packed(n_blocks);
        let (d, m, qh, qs) = split_q5_1_to_soa(&packed);

        // Lengths per plane.
        assert_eq!(d.len(), n_blocks * 2);
        assert_eq!(m.len(), n_blocks * 2);
        assert_eq!(qh.len(), n_blocks * 4);
        assert_eq!(qs.len(), n_blocks * 16);

        // Content, block-by-block (catches both mis-split AND reordering,
        // since each block's tag byte is distinct).
        for blk in 0..n_blocks {
            let tag = blk as u8;
            assert_eq!(d[blk * 2], 0xA0u8.wrapping_add(tag), "d plane block {blk} byte 0");
            assert_eq!(d[blk * 2 + 1], 0xA1u8.wrapping_add(tag), "d plane block {blk} byte 1");

            assert_eq!(m[blk * 2], 0xB0u8.wrapping_add(tag), "m plane block {blk} byte 0");
            assert_eq!(m[blk * 2 + 1], 0xB1u8.wrapping_add(tag), "m plane block {blk} byte 1");

            for k in 0..4 {
                assert_eq!(
                    qh[blk * 4 + k],
                    0xC0u8.wrapping_add(tag).wrapping_add(k as u8),
                    "qh plane block {blk} byte {k}"
                );
            }
            for k in 0..16 {
                assert_eq!(
                    qs[blk * 16 + k],
                    0xD0u8.wrapping_add(tag).wrapping_add(k as u8),
                    "qs plane block {blk} byte {k}"
                );
            }
        }
    }
}

#[cfg(all(test, feature = "sycl"))]
mod cov_tests {
    use super::*;
    use crate::model::gguf::{GgufValue, TensorInfo};
    use std::collections::HashMap;
    use std::path::PathBuf;

    /// `GpuDevice` drop shuts the process-wide runtime down, so the GPU tests of
    /// this module run one at a time (pattern: gpu_router_dual_pred_ult.rs).
    fn gpu_serial() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A missing device fails the test; it never self-skips.
    fn open_gpu() -> GpuDevice {
        GpuDevice::init().expect("GpuDevice::init failed: this test needs a GPU device")
    }

    fn pat(n: usize, seed: usize) -> Vec<u8> {
        (0..n).map(|i| ((i * 13 + seed * 7 + 5) % 251) as u8).collect()
    }

    /// Upload `bytes` into a fresh arena; the arena must outlive the view.
    fn upload(gpu: &GpuDevice, bytes: &[u8]) -> (DeviceArena, DeviceView<u8>) {
        let mut arena = DeviceArena::new(gpu, bytes.len() + 4096).unwrap();
        let v = arena.alloc::<u8>(bytes.len()).unwrap();
        v.copy_from_host(bytes).unwrap();
        (arena, v)
    }

    fn dl(v: &DeviceView<u8>) -> Vec<u8> {
        let mut out = vec![0u8; v.len()];
        v.copy_to_host(&mut out).unwrap();
        out
    }

    fn ti(name: &str, dtype: u32, n: u64, offset: u64) -> TensorInfo {
        TensorInfo { name: name.to_string(), n_dims: 1, dims: vec![n], dtype, offset, n_elements: n, shard: 0 }
    }

    fn fake_gguf(path: PathBuf, data_offset: u64, tensors: Vec<TensorInfo>, arch: Option<&str>) -> GgufFile {
        let tensor_map: HashMap<String, usize> =
            tensors.iter().enumerate().map(|(i, t)| (t.name.clone(), i)).collect();
        let mut metadata = HashMap::new();
        if let Some(a) = arch {
            metadata.insert("general.architecture".to_string(), GgufValue::String(a.to_string()));
        }
        let shards = vec![crate::model::gguf::GgufShard { path: path.clone(), data_offset }];
        GgufFile { path, version: 3, metadata, tensors, tensor_map, data_offset, alignment: 32, shards }
    }

    fn write_tmp(tag: &str, bytes: &[u8]) -> PathBuf {
        let p = std::env::temp_dir().join(format!("wcov13b_{}_{tag}.bin", std::process::id()));
        std::fs::write(&p, bytes).unwrap();
        p
    }

    /// Expected plane `p` of a per-expert-concatenated record buffer.
    fn gather(concat: &[u8], n_experts: usize, lens: &[usize], p: usize) -> Vec<u8> {
        let rec: usize = lens.iter().sum();
        let off: usize = lens[..p].iter().sum();
        let mut out = Vec::new();
        for e in 0..n_experts {
            out.extend_from_slice(&concat[e * rec + off..e * rec + off + lens[p]]);
        }
        out
    }

    fn assert_planes(concat: &[u8], n_experts: usize, lens: &[usize], views: &[&DeviceView<u8>], what: &str) {
        assert_eq!(views.len(), lens.len());
        for (p, v) in views.iter().enumerate() {
            assert_eq!(v.len(), n_experts * lens[p], "{what} plane {p} len");
            assert_eq!(dl(v), gather(concat, n_experts, lens, p), "{what} plane {p} content");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn split_q4_0_to_soa_block_layout() {
        let mut packed = Vec::new();
        for b in 0..2u8 {
            packed.push(0xA0 + b);
            packed.push(0xB0 + b);
            for k in 0..16u8 {
                packed.push(0x10 * (b + 1) + k);
            }
        }
        assert_eq!(packed.len(), 36);
        let (scales, nibbles) = split_q4_0_to_soa(&packed);
        assert_eq!(scales, vec![0xA0, 0xB0, 0xA1, 0xB1]);
        assert_eq!(nibbles.len(), 32);
        assert_eq!(&nibbles[..16], &packed[2..18]);
        assert_eq!(&nibbles[16..], &packed[20..36]);
        assert_eq!(nibbles[0], 0x10);
        assert_eq!(nibbles[16], 0x20);
        let (s0, n0) = split_q4_0_to_soa(&[]);
        assert!(s0.is_empty() && n0.is_empty());
    }

    #[laiath_test_macros::laiath_test(
        wl="WL-04", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn soa_convert_one_q4_0_and_q8_0_roundtrip_and_rejects_dtype_12() {
        let _g = gpu_serial();
        let gpu = open_gpu();

        // Q4_0: 2 blocks x 18 B.
        let q4 = pat(36, 1);
        let (_a4, dv4) = upload(&gpu, &q4);
        let ((sv, vv), _arena) = soa_convert_one(&dv4, 2, &gpu).unwrap();
        let (es, ev) = split_q4_0_to_soa(&q4);
        assert_eq!(dl(&sv), es);
        assert_eq!(dl(&vv), ev);
        assert_eq!(sv.len(), 4);
        assert_eq!(vv.len(), 32);

        // Q8_0: 2 blocks x 34 B.
        let q8 = pat(68, 2);
        let (_a8, dv8) = upload(&gpu, &q8);
        let ((sv8, vv8), _arena8) = soa_convert_one(&dv8, 8, &gpu).unwrap();
        let mut es8 = Vec::new();
        let mut ev8 = Vec::new();
        for b in 0..2 {
            es8.extend_from_slice(&q8[b * 34..b * 34 + 2]);
            ev8.extend_from_slice(&q8[b * 34 + 2..b * 34 + 34]);
        }
        assert_eq!(dl(&sv8), es8);
        assert_eq!(dl(&vv8), ev8);

        // Any other dtype is refused.
        let e = soa_convert_one(&dv8, 12, &gpu).err().expect("dtype 12 must be rejected");
        assert!(e.to_string().contains("soa_convert_one: unsupported dtype 12"), "{e}");
    }

    #[laiath_test_macros::laiath_test(
        wl="WL-04", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn soa_convert_kquant_q4k_q5k_q6k_plane_lens() {
        let _g = gpu_serial();
        let gpu = open_gpu();

        // Q4_K: one 144 B block -> d 2, dmin 2, scales 12, qs 128.
        let p = pat(144, 3);
        let (_a, dv) = upload(&gpu, &p);
        let (kq, _arena) = soa_convert_kquant(&dv, 12, &gpu).unwrap();
        match &kq {
            KQuantSoa::Q4K { d, dmin, scales, qs } => {
                assert_eq!(dl(d), &p[0..2]);
                assert_eq!(dl(dmin), &p[2..4]);
                assert_eq!(dl(scales), &p[4..16]);
                assert_eq!(dl(qs), &p[16..144]);
            }
            _ => panic!("dtype 12 must give KQuantSoa::Q4K"),
        }

        // Q5_K: 176 B -> d 2, dmin 2, scales 12, qh 32, qs 128.
        let p = pat(176, 4);
        let (_a, dv) = upload(&gpu, &p);
        let (kq, _arena) = soa_convert_kquant(&dv, 13, &gpu).unwrap();
        match &kq {
            KQuantSoa::Q5K { d, dmin, scales, qh, qs } => {
                assert_eq!(dl(d), &p[0..2]);
                assert_eq!(dl(dmin), &p[2..4]);
                assert_eq!(dl(scales), &p[4..16]);
                assert_eq!(dl(qh), &p[16..48]);
                assert_eq!(dl(qs), &p[48..176]);
            }
            _ => panic!("dtype 13 must give KQuantSoa::Q5K"),
        }

        // Q6_K: 210 B -> ql 128, qh 64, scales 16, d 2 (tail).
        let p = pat(210, 5);
        let (_a, dv) = upload(&gpu, &p);
        let (kq, _arena) = soa_convert_kquant(&dv, 14, &gpu).unwrap();
        match &kq {
            KQuantSoa::Q6K { ql, qh, scales, d } => {
                assert_eq!(dl(ql), &p[0..128]);
                assert_eq!(dl(qh), &p[128..192]);
                assert_eq!(dl(scales), &p[192..208]);
                assert_eq!(dl(d), &p[208..210]);
            }
            _ => panic!("dtype 14 must give KQuantSoa::Q6K"),
        }

        // borrow_raw aliases the same device memory.
        let alias = kq.borrow_raw();
        match (&kq, &alias) {
            (KQuantSoa::Q6K { ql: a, .. }, KQuantSoa::Q6K { ql: b, .. }) => {
                assert_eq!(a.as_ptr(), b.as_ptr());
                assert_eq!(a.len(), b.len());
            }
            _ => panic!("borrow_raw must keep the variant"),
        }

        let e = soa_convert_kquant(&dv, 99, &gpu).err().expect("dtype 99 must be rejected");
        assert!(e.to_string().contains("soa_convert_kquant: unsupported dtype 99"), "{e}");
    }

    #[laiath_test_macros::laiath_test(
        wl="WL-04", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn weight_cache_slice_and_upload_to_release_range() {
        let _g = gpu_serial();
        let gpu = open_gpu();

        let data = pat(64, 6);
        let mut file_bytes = vec![0xEEu8; 16];
        file_bytes.extend_from_slice(&data);
        let path = write_tmp("wc", &file_bytes);
        let gguf = fake_gguf(path.clone(), 16, vec![], None);
        let cache = WeightCache::load(&gguf).unwrap();

        assert_eq!(cache.slice(0, 8), &data[0..8]);
        assert_eq!(cache.slice(8, 16), &data[8..24]);

        let mut arena = DeviceArena::new(&gpu, 4096).unwrap();
        let view = arena.alloc::<u8>(32).unwrap();
        // SAFETY: `view` is a 32-byte allocation of `arena`; `shared` is the arena's own flag.
        let t4 = TensorInfo { name: "t4".to_string(), n_dims: 1, dims: vec![32], dtype: 0, offset: 4, n_elements: 32, shard: 0 };
        unsafe { cache.upload_to(view.as_mut_ptr(), &t4, 32, arena.is_shared()) };
        assert_eq!(dl(&view), &data[4..36]);

        cache.release_mmap_range(&t4, 32);
        assert_eq!(cache.slice(4, 32), &data[4..36], "released pages re-fault from the file");
        let _ = std::fs::remove_file(&path);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn estimate_layer_bytes_sums_layer_tensors_plus_4096() {
        // MoE arch, GDN layer 0: attn_norm F32 x10 = 40 B (->48), ffn_gate_inp F32 x7 = 28 B
        // (48+28=76 -> 80). Layer-1 and unlisted tensors are ignored.
        let tensors = vec![
            ti("blk.0.attn_norm.weight", 0, 10, 0),
            ti("blk.0.ffn_gate_inp.weight", 0, 7, 64),
            ti("blk.1.attn_norm.weight", 0, 100, 128),
            ti("blk.0.unlisted.weight", 0, 100, 512),
        ];
        let g = fake_gguf(PathBuf::from("none"), 0, tensors, Some("qwen35moe"));
        assert_eq!(estimate_layer_bytes(&g, 0, LayerType::Gdn), 80 + 4096);
        assert_eq!(estimate_layer_bytes(&g, 2, LayerType::Gdn), 4096, "no tensors of layer 2");

        // Dense arch uses the dense FFN names: attn_norm 48 + Q8_0 x64 (68 B) = 116 -> 128.
        let tensors = vec![
            ti("blk.0.attn_norm.weight", 0, 10, 0),
            ti("blk.0.ffn_gate.weight", 8, 64, 64),
            ti("blk.0.ffn_gate_inp.weight", 0, 7, 256),
        ];
        let g = fake_gguf(PathBuf::from("none"), 0, tensors, Some("qwen35"));
        assert_eq!(estimate_layer_bytes(&g, 0, LayerType::FullAttention), 128 + 4096);
    }

    #[laiath_test_macros::laiath_test(
        wl="WL-04", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn q8_soa_experts_alloc_slots_alias_from_prefetched() {
        let _g = gpu_serial();
        let gpu = open_gpu();

        // Q8_0 from_prefetched_soa: 2 experts, nrows 1, ncols 64 -> 2 blocks/expert,
        // record = scales 4 + values 64.
        let lens = [4usize, 64];
        let concat = pat(2 * 68, 7);
        let q8 = Q8SoaExperts::from_prefetched_soa(&concat, 2, 1, 64, &gpu).unwrap();
        assert_eq!((q8.nrows, q8.ncols, q8.n_experts), (1, 64, 2));
        assert_planes(&concat, 2, &lens, &[&q8.scales, &q8.values], "q8");
        {
            let al = q8.alias();
            assert_eq!((al.nrows, al.ncols, al.n_experts), (1, 64, 2));
            assert_eq!(al.scales.as_ptr(), q8.scales.as_ptr());
            assert_eq!(al.values.as_ptr(), q8.values.as_ptr());
            assert_eq!(al.values.len(), q8.values.len());
        }
        assert_eq!(dl(&q8.scales), gather(&concat, 2, &lens, 0), "owner still valid after alias drop");

        // Q4_K alloc_slots: 2 slots, nrows 1, ncols 256 -> 2 blocks.
        let q4 = Q4kSoaExperts::alloc_slots(2, 1, 256, &gpu).unwrap();
        assert_eq!((q4.nrows, q4.ncols, q4.n_experts), (1, 256, 2));
        assert_eq!(q4.d.len(), 4);
        assert_eq!(q4.dmin.len(), 4);
        assert_eq!(q4.scales.len(), 24);
        assert_eq!(q4.qs.len(), 256);

        // Q5_1 alloc_slots: 3 slots, nrows 2, ncols 64 -> 12 blocks; then alias.
        let q51 = Q5_1SoaExperts::alloc_slots(3, 2, 64, &gpu).unwrap();
        assert_eq!((q51.nrows, q51.ncols, q51.n_experts), (2, 64, 3));
        assert_eq!(q51.d.len(), 24);
        assert_eq!(q51.m.len(), 24);
        assert_eq!(q51.qh.len(), 48);
        assert_eq!(q51.qs.len(), 192);
        let al = q51.alias();
        assert_eq!(al.d.as_ptr(), q51.d.as_ptr());
        assert_eq!(al.qs.as_ptr(), q51.qs.as_ptr());
        assert_eq!(al.n_experts, 3);
    }

    #[laiath_test_macros::laiath_test(
        wl="WL-04", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn q4k_q5k_q6k_soa_experts_from_prefetched_alias() {
        let _g = gpu_serial();
        let gpu = open_gpu();

        // Q4_K: 2 experts, nrows 1, ncols 256 -> 1 block/expert; record 2+2+12+128 = 144.
        let lens = [2usize, 2, 12, 128];
        let concat = pat(2 * 144, 8);
        let q4 = Q4kSoaExperts::from_prefetched_soa(&concat, 2, 1, 256, &gpu).unwrap();
        assert_eq!((q4.nrows, q4.ncols, q4.n_experts), (1, 256, 2));
        assert_planes(&concat, 2, &lens, &[&q4.d, &q4.dmin, &q4.scales, &q4.qs], "q4k");
        {
            let al = q4.alias();
            assert_eq!(al.d.as_ptr(), q4.d.as_ptr());
            assert_eq!(al.dmin.as_ptr(), q4.dmin.as_ptr());
            assert_eq!(al.scales.as_ptr(), q4.scales.as_ptr());
            assert_eq!(al.qs.as_ptr(), q4.qs.as_ptr());
            assert_eq!((al.nrows, al.ncols, al.n_experts), (1, 256, 2));
        }

        // Q5_K: record 2+2+12+32+128 = 176.
        let lens = [2usize, 2, 12, 32, 128];
        let concat = pat(2 * 176, 9);
        let q5 = Q5kSoaExperts::from_prefetched_soa(&concat, 2, 1, 256, &gpu).unwrap();
        assert_eq!((q5.nrows, q5.ncols, q5.n_experts), (1, 256, 2));
        assert_planes(&concat, 2, &lens, &[&q5.d, &q5.dmin, &q5.scales, &q5.qh, &q5.qs], "q5k");
        {
            let al = q5.alias();
            assert_eq!(al.qh.as_ptr(), q5.qh.as_ptr());
            assert_eq!(al.qs.as_ptr(), q5.qs.as_ptr());
            assert_eq!(al.d.len(), q5.d.len());
            assert_eq!(al.n_experts, 2);
        }

        // Q6_K: record 128+64+16+2 = 210.
        let lens = [128usize, 64, 16, 2];
        let concat = pat(2 * 210, 10);
        let q6 = Q6kSoaExperts::from_prefetched_soa(&concat, 2, 1, 256, &gpu).unwrap();
        assert_eq!((q6.nrows, q6.ncols, q6.n_experts), (1, 256, 2));
        assert_planes(&concat, 2, &lens, &[&q6.ql, &q6.qh, &q6.scales, &q6.d], "q6k");
        {
            let al = q6.alias();
            assert_eq!(al.ql.as_ptr(), q6.ql.as_ptr());
            assert_eq!(al.d.as_ptr(), q6.d.as_ptr());
            assert_eq!(al.scales.len(), q6.scales.len());
            assert_eq!(al.n_experts, 2);
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="WL-04", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn load_tensor_into_arena_and_f32_from_temp_gguf() {
        let _g = gpu_serial();
        let gpu = open_gpu();

        // Layout after a 16 B header: u8 tensor F32 x8 (32 B) at 0; f32 tensor x4 (16 B) at 32;
        // bf16 tensor x4 (8 B) at 48.
        let u8_data = pat(32, 11);
        let f32_vals = [1.0f32, 2.0, -3.5, 4.25];
        let bf16_bits = [0x3F80u16, 0x4000, 0xC060, 0x3F00];
        let bf16_vals = [1.0f32, 2.0, -3.5, 0.5];
        let mut bytes = vec![0xEEu8; 16];
        bytes.extend_from_slice(&u8_data);
        for v in f32_vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        for b in bf16_bits {
            bytes.extend_from_slice(&b.to_le_bytes());
        }
        let path = write_tmp("arena", &bytes);
        let tensors = vec![
            ti("t.u8", 0, 8, 0),
            ti("t.f32", 0, 4, 32),
            ti("t.bf16", 30, 4, 48),
            ti("t.past_eof", 0, 8, 1000),
        ];
        let g = fake_gguf(path.clone(), 16, tensors, None);
        let cache = WeightCache::load(&g).unwrap();
        let mut file = File::open(&path).unwrap();
        let mut arena = DeviceArena::new(&gpu, 1 << 16).unwrap();

        // load_tensor_into_arena: file path, then cache path.
        let v = load_tensor_into_arena("t.u8", &g, &mut file, &mut arena, None).unwrap();
        assert_eq!(dl(&v), u8_data);
        let v = load_tensor_into_arena("t.u8", &g, &mut file, &mut arena, Some(&cache)).unwrap();
        assert_eq!(dl(&v), u8_data);

        // Missing tensor -> context error; offset past EOF -> read_exact io error.
        let e = load_tensor_into_arena("nope", &g, &mut file, &mut arena, None).err().expect("missing");
        assert!(format!("{e:#}").contains("tensor not found: nope"), "{e:#}");
        let e = load_tensor_into_arena("t.past_eof", &g, &mut file, &mut arena, None).err().expect("past EOF");
        assert_eq!(
            e.downcast_ref::<std::io::Error>().map(|x| x.kind()),
            Some(std::io::ErrorKind::UnexpectedEof)
        );

        // load_f32_into_arena: F32 and BF16 (widened), each via file and via cache.
        let rd = |v: &DeviceView<f32>| {
            let mut out = vec![0f32; v.len()];
            v.copy_to_host(&mut out).unwrap();
            out
        };
        let v = load_f32_into_arena("t.f32", &g, &mut file, &mut arena, None).unwrap();
        assert_eq!(rd(&v), f32_vals);
        let v = load_f32_into_arena("t.f32", &g, &mut file, &mut arena, Some(&cache)).unwrap();
        assert_eq!(rd(&v), f32_vals);
        let v = load_f32_into_arena("t.bf16", &g, &mut file, &mut arena, None).unwrap();
        assert_eq!(rd(&v), bf16_vals);
        let v = load_f32_into_arena("t.bf16", &g, &mut file, &mut arena, Some(&cache)).unwrap();
        assert_eq!(rd(&v), bf16_vals);

        let e = load_f32_into_arena("nope", &g, &mut file, &mut arena, None).err().expect("missing");
        assert!(format!("{e:#}").contains("tensor not found: nope"), "{e:#}");
        let e = load_f32_into_arena("t.past_eof", &g, &mut file, &mut arena, None).err().expect("past EOF");
        assert_eq!(
            e.downcast_ref::<std::io::Error>().map(|x| x.kind()),
            Some(std::io::ErrorKind::UnexpectedEof)
        );
        let _ = std::fs::remove_file(&path);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn read_model_name_fallback_chain() {
        let mut g = fake_gguf(PathBuf::from("none"), 0, vec![], None);
        assert_eq!(read_model_name(&g), "unknown");
        g.metadata.insert("general.architecture".into(), GgufValue::String("qwen35".into()));
        assert_eq!(read_model_name(&g), "qwen35");
        g.metadata.insert("general.basename".into(), GgufValue::String("Qwen3.8".into()));
        assert_eq!(read_model_name(&g), "Qwen3.8");
        g.metadata.insert("general.name".into(), GgufValue::String(String::new()));
        assert_eq!(read_model_name(&g), "Qwen3.8", "empty name falls through");
        g.metadata.insert("general.name".into(), GgufValue::String("Qwen3.6 35B A3B".into()));
        assert_eq!(read_model_name(&g), "Qwen3.6 35B A3B");
    }
}

#[cfg(test)]
mod dense_streaming_tests {
    use super::*;
    use crate::model::config::{ModelArch, MoeConfig};

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dense_refuses_streaming_by_arch() {
        assert!(dense_refuses_streaming(ModelArch::Llama, None));
        assert!(dense_refuses_streaming(ModelArch::Qwen35Dense, None));
        assert!(!dense_refuses_streaming(ModelArch::Qwen35Moe, None));
        let one = MoeConfig { n_experts: 1, n_experts_used: 1, intermediate_size: 1, shared_intermediate: 0 };
        let many = MoeConfig { n_experts: 256, n_experts_used: 8, intermediate_size: 512, shared_intermediate: 512 };
        assert!(dense_refuses_streaming(ModelArch::Qwen35Moe, Some(&one)));
        assert!(!dense_refuses_streaming(ModelArch::Qwen35Moe, Some(&many)));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn inkling2_refuses_generic_streaming() {
        assert!(arch_refuses_generic_streaming(ModelArch::Inkling2Loop));
        assert!(!arch_refuses_generic_streaming(ModelArch::Qwen35Moe));
        assert!(!arch_refuses_generic_streaming(ModelArch::Qwen4Moe));
        assert!(!arch_refuses_generic_streaming(ModelArch::Gemma4));
        assert!(!arch_refuses_generic_streaming(ModelArch::MiniCpm5));
        assert!(arch_keeps_aos_weights(ModelArch::Inkling2Loop));
        assert!(!arch_keeps_aos_weights(ModelArch::Qwen35Moe));
        assert!(!arch_keeps_aos_weights(ModelArch::Gemma4));
    }
}

#[cfg(test)]
mod tests_qwen4exp {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4exp-ple", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn madvise_error_is_logged() {
        // Range arithmetic: start down, end up to the page, clamped to the mapping when the end fits.
        assert_eq!(advise_page_range(4100, 100, 4096, 1 << 20), (4096, 4096));
        assert_eq!(advise_page_range(4096, 4096, 4096, 1 << 20), (4096, 4096));
        assert_eq!(advise_page_range(5000, 4000, 4096, 1 << 20), (4096, 8192)); // 5000..9000 -> 4096..12288
        assert_eq!(advise_page_range(4100, 100, 4096, 4300), (4096, 204)); // clamped to the map length
        assert_eq!(advise_page_range(0, 10_000, 4096, 5000).0, 0);
        // Positive control: a wrong rounding would not equal the page-aligned start.
        assert_ne!(advise_page_range(4100, 100, 4096, 1 << 20).0, 4100);

        // Out-of-range advise: Err from the platform helper, logged (not panicked) by `advise_random`.
        let path = std::env::temp_dir().join(format!("laiath_madvise_test_{}.bin", std::process::id()));
        std::fs::write(&path, vec![7u8; 3 * ADVISE_PAGE]).expect("write temp file");
        let file = File::open(&path).expect("open temp file");
        // SAFETY: private temp file, read-only, not mutated while mapped.
        let mmap = unsafe { memmap2::Mmap::map(&file).expect("mmap") };
        let n = mmap.len();
        #[cfg(unix)]
        {
            assert!(platform::advise_random_range(&mmap, 0, ADVISE_PAGE).is_ok(), "in-range advise succeeds");
            assert!(platform::advise_random_range(&mmap, 0, n + 10 * ADVISE_PAGE).is_err(), "out-of-range advise errors");
        }
        let wc = WeightCache { shards: vec![(mmap, 0)] };
        let info = TensorInfo { name: "t".into(), n_dims: 1, dims: vec![1], dtype: 0, offset: 0, n_elements: 1, shard: 0 };
        wc.advise_random(&info, n + 10 * ADVISE_PAGE); // must log and return
        #[cfg(unix)]
        assert!(wc.try_advise_random(&info, n + 10 * ADVISE_PAGE).is_err());
        assert!(wc.try_advise_random(&info, n).is_ok());
        drop(wc);
        let _ = std::fs::remove_file(&path);
    }
}
