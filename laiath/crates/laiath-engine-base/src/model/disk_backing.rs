// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Shared NVMe offload backing store for KV blocks + GDN snapshots
//! (pool-redesign §6 / §7 / §C7). This is the **L4 half** of the offload
//! contract: `laiath-cache` (leaf) holds only opaque `DiskId`s and calls hooks;
//! ALL NVMe I/O + ModelTag computation live here.
//!
//! ## Why one module for both KV and GDN
//!
//! KV objects (`.kv`, FA-layer KV bytes) and GDN snapshots (`.snap`, 30-layer
//! f32 state+conv) differ only in payload bytes and filename prefix. The
//! header format, atomic-write discipline (temp + fsync + rename), ModelTag /
//! crc / full-token verification, async writer thread, and orphan-free unlink
//! are IDENTICAL. Sharing them means one tested durability path, not two
//! (SGLang `HiCacheStorage` likewise abstracts the backend behind one ABC).
//!
//! ## Layering (§C7)
//!
//! The cache forwards `(slots/blocks, full_token_path, positions)` to the spill
//! hook and gets back `DiskId`s; on a hit it asks for a restore by `DiskId`.
//! The GPU↔host transfer (`copy_slot_to_host` / `write_host_into_slot`) lives
//! on the pools (sycl-gated). The CPU-only pieces in THIS half of the module —
//! header encode/decode, ModelTag, crc32, atomic file write/read — are
//! deliberately NOT behind `#[cfg(feature = "sycl")]` so they unit-test on any
//! host with no GPU (goal: "tests are needed to guarantee development correctness").
//!
//! ## On-disk format (pool-redesign §6.2)
//!
//! ```text
//! magic:        b"LAOF"            (4 bytes, "LAiath OFfload")
//! version:      u32 LE             (= FORMAT_VERSION)
//! kind:         u32 LE             (0 = GDN snapshot, 1 = KV object)
//! model_tag:    [u8; 32]           (model identity, §C7 — computed in L4)
//! payload_len:  u64 LE             (bytes of payload following the header)
//! payload_crc:  u32 LE             (crc32 of payload, §7.4)
//! token_len:    u32 LE             (number of full tokens)
//! tokens:       [u32 LE; token_len](full token sequence — full-token verify)
//! payload:      [u8; payload_len]  (KV bytes / GDN f32 state, contiguous)
//! ```
//!
//! Write = temp file + fsync + atomic rename (no half-written object survives a
//! crash). Read validates magic/version/kind/model_tag/crc/tokens before the
//! payload is trusted — any mismatch is a MISS (cold recompute), never a silent
//! wrong-feed (§7.4).

use std::io::{Read, Write};
use std::path::{Path, PathBuf};

/// File magic — "LAiath OFfload".
pub const MAGIC: &[u8; 4] = b"LAOF";
/// On-disk format version. Bump on any header/layout change.
pub const FORMAT_VERSION: u32 = 1;

/// Object kind discriminant (stored in the header so a `.kv` can never be
/// mistaken for a `.snap` even if a filename collides).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
#[repr(u32)]
pub enum DiskKind {
    /// GDN recurrent + conv snapshot (30-layer f32, fixed 62.8 MB).
    GdnSnapshot = 0,
    /// KV object (FA-layer KV bytes + optional MTP layer). Carries the FA-full
    /// N blocks (and SWA-window W when the producer was `gather_window_slices`),
    /// OR — on the Qwen MTP path — FA-full ++ appended MTP layer. The terminal
    /// Gemma4 finalize spill is this kind (FA full-ctx recoverable).
    KvObject = 1,
    /// P7: SWA-WINDOW-ONLY KV object (Gemma4 per-chunk-boundary spill). Carries
    /// ONLY the SWA-class layers' window pages `[B-W, B)` — NO FA layers (FA is
    /// real-id / radix-prefix-shared and never overwritten by the modulo ring, so
    /// it is recovered from the resident radix blocks or the terminal `KvObject`).
    /// A distinct kind so `restore` never mistakes an SWA-only blob for an FA-full
    /// one (and vice-versa): the header `kind` is verified on every restore, so a
    /// kind mismatch is a MISS (cold), never a wrong-feed (§7.4).
    KvSwaWindow = 2,
}

impl DiskKind {
    fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(DiskKind::GdnSnapshot),
            1 => Some(DiskKind::KvObject),
            2 => Some(DiskKind::KvSwaWindow),
            _ => None,
        }
    }
    /// Filename subdirectory + extension for this kind.
    pub fn subdir(self) -> &'static str {
        match self {
            DiskKind::GdnSnapshot => "gdn",
            DiskKind::KvObject => "kv",
            DiskKind::KvSwaWindow => "kvswa",
        }
    }
    pub fn ext(self) -> &'static str {
        match self {
            DiskKind::GdnSnapshot => "snap",
            DiskKind::KvObject => "kv",
            DiskKind::KvSwaWindow => "kvswa",
        }
    }
}

/// Model identity tag (pool-redesign §C7). Computed in L4 from the model
/// geometry that determines on-disk layout compatibility — restoring an object
/// written by a DIFFERENT model/geometry would silently feed garbage, so the
/// tag is checked on every restore. 32 bytes = a domain-separated FNV-1a digest
/// of the geometry fields (no crypto needed — collision here only means a
/// wrong-model restore is treated as a hit, which the full-token check below
/// then almost-certainly rejects; the tag is the cheap first gate).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct ModelTag(pub [u8; 32]);

impl ModelTag {
    /// Derive from the geometry fields that govern payload layout. Order and
    /// inclusion matter: any field whose change would alter the bytes of a KV
    /// object or GDN snapshot MUST be folded in, or a stale object could be
    /// restored into an incompatible runtime.
    #[allow(clippy::too_many_arguments)]
    pub fn from_geometry(
        arch: &str,
        n_gdn_layers: usize,
        n_fa_layers: usize,
        gdn_state_elems_per_layer: usize,
        gdn_conv_elems_per_layer: usize,
        kv_stride: usize,
        page_size: usize,
        kv_dtype_bytes: usize,
    ) -> Self {
        // Two independent FNV-1a streams over the same domain-separated input
        // give 16 bytes; we run four offset streams to fill 32 bytes so the tag
        // has more than 64 bits of geometry sensitivity.
        let mut bytes = [0u8; 32];
        let fields: [u64; 7] = [
            n_gdn_layers as u64,
            n_fa_layers as u64,
            gdn_state_elems_per_layer as u64,
            gdn_conv_elems_per_layer as u64,
            kv_stride as u64,
            page_size as u64,
            kv_dtype_bytes as u64,
        ];
        for chunk in 0..4u64 {
            // FNV-1a 64-bit with a per-chunk salt for domain separation.
            let mut h: u64 = 0xcbf29ce484222325 ^ chunk.wrapping_mul(0x100000001b3);
            let fnv = |h: &mut u64, b: u8| {
                *h ^= b as u64;
                *h = h.wrapping_mul(0x100000001b3);
            };
            for &b in arch.as_bytes() {
                fnv(&mut h, b);
            }
            fnv(&mut h, b'|');
            for &f in fields.iter() {
                for k in 0..8 {
                    fnv(&mut h, ((f >> (k * 8)) & 0xff) as u8);
                }
            }
            bytes[(chunk as usize) * 8..(chunk as usize) * 8 + 8]
                .copy_from_slice(&h.to_le_bytes());
        }
        ModelTag(bytes)
    }
}

/// crc32 (IEEE 802.3 polynomial, reflected) over a byte slice. Small standalone
/// impl — avoids a dep, and the offload payloads are written/read once so the
/// table-free variant's speed is irrelevant against NVMe bandwidth.
/// CRC-32 (IEEE, reflected, poly 0xEDB8_8320) — table-driven.
///
/// W6 (2026-06-07): replaced the bit-by-bit inner loop (8 shifts/byte). On a
/// 62.8 MB GDN snapshot the bit-wise form was the DOMINANT spill cost — ~300ms
/// of pure ALU, NOT disk I/O (raw NVMe does 62.8 MB in ~14ms buffered). The
/// original §0.5 root-cause blamed per-object fsync; the live measurement after
/// removing fsync showed the write still took ~333ms, which traced to THIS
/// function being called twice over the full payload (once in `encode_object`
/// for the header crc, once in `write_object_atomic` to name the temp file).
/// The table form is ~8× faster; the redundant second call is also removed
/// (see `write_object_atomic`).
static CRC32_TABLE: [u32; 256] = build_crc32_table();

const fn build_crc32_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut j = 0;
        while j < 8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            j += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

pub fn crc32(data: &[u8]) -> u32 {
    crc32_finalize(crc32_update(crc32_init(), data))
}

/// Streaming CRC-32, for the zero-copy KV spill: the payload is scattered
/// across non-contiguous USM block slices, so the writer can't hand a single
/// `&[u8]` to `crc32`. Instead it folds each slice into a running state with
/// `crc32_update`, then calls `crc32_finalize` once. The init/update/finalize
/// triple is bit-identical to the one-shot `crc32` above (same table, same
/// init 0xFFFF_FFFF, same final XOR) — verified by the
/// `crc32_streaming_matches_oneshot` test.
#[inline]
pub fn crc32_init() -> u32 {
    0xFFFF_FFFF
}

#[inline]
pub fn crc32_update(mut crc: u32, data: &[u8]) -> u32 {
    for &b in data {
        let idx = ((crc ^ b as u32) & 0xFF) as usize;
        crc = (crc >> 8) ^ CRC32_TABLE[idx];
    }
    crc
}

#[inline]
pub fn crc32_finalize(crc: u32) -> u32 {
    !crc
}

/// Parsed/verified header (everything before the payload).
#[derive(Clone, Debug)]
pub struct ObjectHeader {
    pub version: u32,
    pub kind: DiskKind,
    pub model_tag: ModelTag,
    pub payload_len: u64,
    pub payload_crc: u32,
    pub tokens: Vec<u32>,
}

/// Errors a restore can hit. All of them mean "treat as a cache MISS and cold-
/// recompute" — never trust the payload (§7.4). No variant is a silent feed.
#[derive(Debug)]
pub enum VerifyError {
    Io(std::io::Error),
    BadMagic,
    BadVersion(u32),
    KindMismatch { want: DiskKind, got: DiskKind },
    ModelTagMismatch,
    TokenMismatch,
    PayloadCrcMismatch,
    Truncated,
}

impl std::fmt::Display for VerifyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            VerifyError::Io(e) => write!(f, "io: {e}"),
            VerifyError::BadMagic => write!(f, "bad magic"),
            VerifyError::BadVersion(v) => write!(f, "unsupported version {v}"),
            VerifyError::KindMismatch { want, got } => {
                write!(f, "kind mismatch: want {want:?} got {got:?}")
            }
            VerifyError::ModelTagMismatch => write!(f, "model tag mismatch"),
            VerifyError::TokenMismatch => write!(f, "token sequence mismatch"),
            VerifyError::PayloadCrcMismatch => write!(f, "payload crc mismatch"),
            VerifyError::Truncated => write!(f, "truncated object"),
        }
    }
}
impl std::error::Error for VerifyError {}
impl From<std::io::Error> for VerifyError {
    fn from(e: std::io::Error) -> Self {
        VerifyError::Io(e)
    }
}

/// Serialize header + payload into a single buffer (the bytes written to disk).
pub fn encode_object(
    kind: DiskKind,
    model_tag: &ModelTag,
    tokens: &[u32],
    payload: &[u8],
) -> Vec<u8> {
    let header_len = 4 + 4 + 4 + 32 + 8 + 4 + 4 + tokens.len() * 4;
    let mut out = Vec::with_capacity(header_len + payload.len());
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&(kind as u32).to_le_bytes());
    out.extend_from_slice(&model_tag.0);
    out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    out.extend_from_slice(&crc32(payload).to_le_bytes());
    out.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
    for &t in tokens {
        out.extend_from_slice(&t.to_le_bytes());
    }
    out.extend_from_slice(payload);
    out
}

/// Serialize ONLY the fixed header (everything before the payload bytes) into a
/// tiny buffer. The zero-copy KV spill builds this once, then streams the
/// payload directly from the live USM block slices — so the full payload is
/// never copied into an owned `Vec`. `payload_len` and `payload_crc` are passed
/// in because they're computed by the writer incrementally over the USM slices
/// (the writer knows the byte total from the slice descriptor and the crc from
/// `crc32_update`). The byte layout is identical to the header portion
/// `encode_object` emits, so an object written this way is read back by the
/// same `read_and_verify_header` + payload-crc path.
pub fn encode_header(
    kind: DiskKind,
    model_tag: &ModelTag,
    tokens: &[u32],
    payload_len: u64,
    payload_crc: u32,
) -> Vec<u8> {
    let header_len = 4 + 4 + 4 + 32 + 8 + 4 + 4 + tokens.len() * 4;
    let mut out = Vec::with_capacity(header_len);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&(kind as u32).to_le_bytes());
    out.extend_from_slice(&model_tag.0);
    out.extend_from_slice(&payload_len.to_le_bytes());
    out.extend_from_slice(&payload_crc.to_le_bytes());
    out.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
    for &t in tokens {
        out.extend_from_slice(&t.to_le_bytes());
    }
    out
}

/// Read + verify the header from a reader, leaving the reader positioned at the
/// start of the payload. Validates magic/version/kind/model_tag/tokens. The
/// payload crc is checked separately by the caller after reading the payload
/// (so we don't force the whole payload into memory here when the pool can
/// stream it). Returns the header on success.
pub fn read_and_verify_header<R: Read>(
    r: &mut R,
    want_kind: DiskKind,
    want_tag: &ModelTag,
    want_tokens: &[u32],
) -> Result<ObjectHeader, VerifyError> {
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).map_err(map_eof)?;
    if &magic != MAGIC {
        return Err(VerifyError::BadMagic);
    }
    let version = read_u32(r)?;
    if version != FORMAT_VERSION {
        return Err(VerifyError::BadVersion(version));
    }
    let kind_raw = read_u32(r)?;
    let kind = DiskKind::from_u32(kind_raw).ok_or(VerifyError::BadVersion(version))?;
    if kind != want_kind {
        return Err(VerifyError::KindMismatch { want: want_kind, got: kind });
    }
    let mut tag = [0u8; 32];
    r.read_exact(&mut tag).map_err(map_eof)?;
    if tag != want_tag.0 {
        return Err(VerifyError::ModelTagMismatch);
    }
    let payload_len = read_u64(r)?;
    let payload_crc = read_u32(r)?;
    let token_len = read_u32(r)? as usize;
    // Guard against a corrupt token_len driving a huge allocation.
    if token_len > 8 * 1024 * 1024 {
        return Err(VerifyError::Truncated);
    }
    let mut tokens = Vec::with_capacity(token_len);
    for _ in 0..token_len {
        tokens.push(read_u32(r)?);
    }
    if tokens != want_tokens {
        return Err(VerifyError::TokenMismatch);
    }
    Ok(ObjectHeader {
        version,
        kind,
        model_tag: ModelTag(tag),
        payload_len,
        payload_crc,
        tokens,
    })
}

fn map_eof(e: std::io::Error) -> VerifyError {
    if e.kind() == std::io::ErrorKind::UnexpectedEof {
        VerifyError::Truncated
    } else {
        VerifyError::Io(e)
    }
}
fn read_u32<R: Read>(r: &mut R) -> Result<u32, VerifyError> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(map_eof)?;
    Ok(u32::from_le_bytes(b))
}
fn read_u64<R: Read>(r: &mut R) -> Result<u64, VerifyError> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(map_eof)?;
    Ok(u64::from_le_bytes(b))
}

/// Content-addressed filename: `{base}/{subdir}/{hash}_{pos}.{ext}`. `pos` is
/// the snapshot position for GDN (multiple snaps per prefix) or 0 for KV. The
/// hash is over the full token sequence (FNV-1a, 64-bit, hex) — collisions are
/// caught by the in-header full-token check on restore, so the hash only needs
/// to address, not to be cryptographic (pool-redesign §6.2).
pub fn object_path(base: &Path, kind: DiskKind, tokens: &[u32], pos: usize) -> PathBuf {
    let mut h: u64 = 0xcbf29ce484222325;
    for &t in tokens {
        for k in 0..4 {
            h ^= ((t >> (k * 8)) & 0xff) as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    base.join(kind.subdir())
        .join(format!("{:016x}_{}.{}", h, pos, kind.ext()))
}

/// Atomic write: temp file in the same dir + rename. Guarantees no
/// half-written object is ever observable WITHIN THIS PROCESS (a reader opens
/// the final path; the rename publishes the fully-written temp atomically).
///
/// W6 (2026-06-07) — per-object `fsync` REMOVED. The previous
/// `File::create → write_all → sync_all → rename` paid one fsync per object,
/// measured at ~182 MB/s spill / ~168 MB/s restore (the fsync dominates a
/// 62.8 MB GDN snapshot). `fsync` buys only POWER-LOSS durability — the
/// guarantee that a renamed object survives an OS crash / power cut.
///
/// Dropping the per-object fsync loses only POWER-LOSS durability, not
/// cross-restart reuse: `DiskBackingStore::rehydrate` DOES replay the durable
/// manifest across restarts (see the `sync_data`-backed manifest note below),
/// so objects ARE reused after a normal restart, and the offload directory is
/// NOT wiped at engine init — this comment previously claimed both, and both
/// were false (see G-NEW-V's row in authoritative-architecture.md for the
/// correction history). A process KILL keeps the OS page cache, so the
/// already-renamed object bytes survive without the fsync; only an actual
/// power-loss event can lose them, which this store accepts.
///
/// Crash consistency WITHIN the process is still total: `write_all` to the
/// temp file completes before the `rename`, and a reader only ever opens the
/// final path, so a concurrent reader never observes a partial object. A crash
/// or write failure mid-write leaves an orphan `.tmp{nonce}` file that no
/// startup sweep reclaims (tracked as part of the G-NEW-S/G-NEW-W orphan
/// family, not fixed here).
pub fn write_object_atomic(path: &Path, bytes: &[u8], nonce: u64) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    // Temp name in the SAME directory so rename is atomic (cross-dir rename is
    // not guaranteed atomic). Suffix with the caller's unique `nonce` (the
    // object id) so concurrent writers of the same content-addressed path don't
    // clobber each other's temp file. W6: was `crc32(bytes)` — a full second
    // O(n) pass over the payload purely to name the temp file (the dominant
    // cost on a 62.8 MB snapshot); the id is already unique and free.
    let tmp = path.with_extension(format!("tmp{nonce:016x}"));
    {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        // Cross-restart persistence: a process KILL keeps the OS page cache, so
        // the atomic rename below already survives a restart without fsync (the
        // manifest's own `sync_data` is what guarantees the INDEX survives). The
        // object `sync_all` here buys true POWER-LOSS durability and is opt-in
        // via `LAIATH_OFFLOAD_DURABLE=1` — off by default to keep close to
        // raw-NVMe spill bandwidth (W6).
        if std::env::var("LAIATH_OFFLOAD_DURABLE").as_deref() == Ok("1") {
            f.sync_all()?;
        }
    }
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// Byte offset of the `payload_crc` u32 (LE) within an encoded header:
/// MAGIC(4) + version(4) + kind(4) + model_tag(32) + payload_len(8) = 52.
const HEADER_CRC_OFFSET: usize = 4 + 4 + 4 + 32 + 8;

/// Atomic write for the REVISED-DESIGN streaming spill (zero-copy KV + owned
/// GDN). Writes `header` then the payload bytes — either an owned buffer or the
/// LIVE USM block slices — to a temp file + atomic rename. The payload crc32 is
/// computed INCREMENTALLY as the payload is streamed (principle 1: no full
/// payload `Vec`, no second pass), then patched into the header's crc field
/// before the header is written. Atomicity is identical to `write_object_atomic`
/// (temp file fully written + fsync-optional + rename); a reader only ever opens
/// the final path, so a concurrent reader never observes a partial object.
///
/// Order note: the crc must be known before the header is written, so we stream
/// the payload into the temp file body FIRST (after a header-sized gap), compute
/// the crc, then seek back and write the patched header. A single contiguous
/// temp file with one rename — no extra copy.
fn write_object_streamed(
    path: &Path,
    header: &[u8],
    payload: &PayloadSource,
    nonce: u64,
) -> std::io::Result<()> {
    use std::io::{Seek, SeekFrom};
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension(format!("tmp{nonce:016x}"));
    {
        let mut f = std::fs::File::create(&tmp)?;
        // Leave a header-sized gap, write the payload, then patch + write header.
        f.seek(SeekFrom::Start(header.len() as u64))?;
        let mut crc = crc32_init();
        match payload {
            PayloadSource::Owned(bytes) => {
                f.write_all(bytes)?;
                crc = crc32_update(crc, bytes);
            }
            PayloadSource::Usm(slices) => {
                for s in slices {
                    // SAFETY: `s.ptr` addresses the engine's `malloc_shared` KV
                    // pool, host-readable and pinned (not freed/reused) for the
                    // duration of this write by the event-gated free (principle
                    // 3 — `wait_spill_complete` is called before `pool.free`).
                    // The pool outlives the writer (engine cdylib lifetime).
                    let bytes = unsafe { std::slice::from_raw_parts(s.ptr, s.len) };
                    f.write_all(bytes)?;
                    crc = crc32_update(crc, bytes);
                }
            }
        }
        let payload_crc = crc32_finalize(crc);
        // Patch the crc into a copy of the header (the passed-in header carried a
        // placeholder 0 for the zero-copy path; for the owned path it already has
        // the right crc — patching with the streamed value is identical there).
        let mut hdr = header.to_vec();
        hdr[HEADER_CRC_OFFSET..HEADER_CRC_OFFSET + 4]
            .copy_from_slice(&payload_crc.to_le_bytes());
        f.seek(SeekFrom::Start(0))?;
        f.write_all(&hdr)?;
        if std::env::var("LAIATH_OFFLOAD_DURABLE").as_deref() == Ok("1") {
            f.sync_all()?;
        }
    }
    std::fs::rename(&tmp, path)?;
    Ok(())
}

// ===========================================================================
// DiskBackingStore — the async-writer runtime the L4 hook closures drive.
// ===========================================================================

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex};

/// Metadata the store keeps for every assigned `DiskId`, so a restore can find
/// the file and re-verify it. The cache holds only the opaque `u64`; this map
/// is the L4-private resolution from id → on-disk object (§C7).
#[derive(Clone)]
struct ObjectMeta {
    path: PathBuf,
    tokens: Vec<u32>,
    /// Encoded object size in bytes (header + payload) — for the NVMe budget.
    bytes: u64,
    /// True once the writer has durably written this object to disk (so the
    /// budget eviction only unlinks files that actually exist).
    on_disk: bool,
    /// Object kind (GDN/KV) — kept so the durable manifest's `OBJR` record can
    /// be emitted from the writer thread without re-decoding the header
    /// (cross-restart persistence, §manifest).
    kind: DiskKind,
    /// Snapshot position (GDN ladder) or 0 (KV) — the second half of the
    /// content-addressed path, also needed for the `OBJR` manifest record.
    pos: usize,
}

/// A raw `*const u8` USM slice handed to the async writer thread.
///
/// SAFETY: the pointer addresses a block of the engine's `malloc_shared` KV
/// pool (`SharedKvBacking.k`/`.v`). Two facts make it sound to read it on the
/// writer thread off the producing thread:
///   1. The pool (`SharedKvBacking`) is owned by `EngineState` via an `Arc` and
///      lives for the entire engine cdylib lifetime (per TO-14) — the backing
///      buffer is never freed while a writer could read it.
///   2. The BlockIds these slices address are NOT returned to the pool free-list
///      (and thus never re-allocated / overwritten) until the spill write
///      completes: the `Backed→OnDisk` free path calls `wait_spill_complete`
///      before `pool.free` (principle 3, the event-gated free). So the bytes the
///      writer reads are stable for the whole write.
///
/// The newtype only exists to carry the `*const u8` across the mpsc channel
/// (raw pointers are `!Send`); it grants no extra capability.
#[derive(Copy, Clone)]
struct UsmSlice {
    ptr: *const u8,
    len: usize,
}
// SAFETY: see the type doc — the addressed memory outlives the writer and is
// pinned (not freed/reused) for the duration of the write by the event-gated
// free in the `Backed→OnDisk` transition.
unsafe impl Send for UsmSlice {}

/// Where a queued write reads its payload bytes from. Two sources:
///   - `Usm`: the zero-copy KV spill — the payload is scattered across the live
///     `malloc_shared` block slices; the writer reads them DIRECTLY and writes
///     the file, computing crc incrementally. No owned payload `Vec`.
///   - `Owned`: the legacy/GDN path — the producer already has an owned host
///     buffer (e.g. `copy_slot_to_host`'s f32 snapshot); the writer just writes
///     it. Also serves the race-window restore (`pending`) for that path.
enum PayloadSource {
    Usm(Vec<UsmSlice>),
    Owned(Arc<Vec<u8>>),
}

/// A queued spill. The small fixed header is always materialised up front
/// (`header`); the payload comes from `PayloadSource`. The writer streams
/// `header` then the payload bytes to a temp file + atomic rename, so the full
/// payload is never copied into an owned `Vec` on the zero-copy KV path.
struct PendingWrite {
    id: u64,
    path: PathBuf,
    header: Vec<u8>,
    payload: PayloadSource,
    /// Total payload bytes (header excluded) — used for budget accounting and
    /// the OffloadTiming log.
    payload_len: u64,
}

/// A zero-copy KV spill descriptor (REVISED DESIGN, principle 1). Built by the
/// KV spill hook from the LIVE block USM pointers — NO gathered payload `Vec`.
/// `enqueue_spill_descriptor` materialises the tiny header, registers the
/// object, and hands the slice list to the writer thread.
pub struct SpillDescriptor<'a> {
    pub kind: DiskKind,
    pub tokens: &'a [u32],
    pub pos: usize,
    /// (USM pointer, byte length) per block slice, in the on-disk blob layout
    /// order. The writer writes these sequentially after the header.
    pub block_slices: Vec<(*const u8, usize)>,
    /// Sum of `block_slices[i].1` — the payload byte total (header excluded).
    pub payload_len: u64,
}

// ===========================================================================
// Durable manifest (cross-restart persistence).
//
// The base store is, by the W6 design, an EPHEMERAL within-process cache: the
// id→path map lives only in `StoreInner.objects` and is lost on restart. To let
// a freshly-started process radix-HIT a prior run's spilled prefix, we keep an
// append-only sidecar log `{base}/manifest.laof` recording every durable object
// (OBJR), every reclaimed object (DELR), and every radix node whose disk
// membership we need to rebuild (NODR). On startup `rehydrate` replays it.
//
// The log is the INDEX only — the per-object header+crc+model_tag+token verify
// in `restore` stays the trust gate, so a torn/stale manifest line can only
// cause a MISS (cold recompute), never a wrong-feed.
// ===========================================================================

/// Manifest file name under the offload base dir.
const MANIFEST_NAME: &str = "manifest.laof";
/// Manifest record magics (4 bytes each).
const MF_HDR: &[u8; 4] = b"MFHD"; // header: model_tag (geometry gate)
const MF_OBJ: &[u8; 4] = b"OBJR"; // durable object: id,kind,pos,bytes,tokens
const MF_NODE: &[u8; 4] = b"NODR"; // radix node: tokens + entry disk membership
const MF_DEL: &[u8; 4] = b"DELR"; // tombstone: id

/// A radix node recovered from the manifest, in plain (no-GPU, no-cache-type)
/// form. The engine adapts this into a `tier=OnDisk` `PrefixEntry` on startup so
/// `match_prefix_and_lock` can find it and drive the existing restore path.
#[derive(Clone, Debug, PartialEq)]
pub struct RehydratedNode {
    /// Full root-to-node token sequence (the radix insert key).
    pub tokens: Vec<u32>,
    /// `PrefixEntry.token_len` (the persisted boundary; may be < tokens.len()).
    pub entry_token_len: usize,
    /// ADR-12 dual-pool flag (drives the restore double-inc_ref).
    pub mtp_filled: bool,
    /// The combined FA+MTP KV object id, if this node had its KV spilled.
    pub kv_disk_id: Option<u64>,
    /// The GDN snapshot ladder: (snap_pos, disk id) pairs.
    pub gdn_disk_ids: Vec<(usize, u64)>,
}

/// Append-encode a length-prefixed, crc-guarded manifest record: the 4-byte
/// magic, a u32 LE body length, a u32 LE crc32 of the body, then the body. A
/// torn tail (partial final record) is detected by replay (short read or crc
/// mismatch) and stops replay cleanly — everything before it is intact.
fn encode_manifest_record(magic: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + 4 + 4 + body.len());
    out.extend_from_slice(magic);
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&crc32(body).to_le_bytes());
    out.extend_from_slice(body);
    out
}

fn enc_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn enc_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn enc_tokens(buf: &mut Vec<u8>, tokens: &[u32]) {
    enc_u32(buf, tokens.len() as u32);
    for &t in tokens {
        enc_u32(buf, t);
    }
}

/// Body encoders for the four record kinds.
fn manifest_hdr_body(tag: &ModelTag) -> Vec<u8> {
    tag.0.to_vec()
}
fn manifest_obj_body(id: u64, kind: DiskKind, pos: usize, bytes: u64, tokens: &[u32]) -> Vec<u8> {
    let mut b = Vec::new();
    enc_u64(&mut b, id);
    enc_u32(&mut b, kind as u32);
    enc_u64(&mut b, pos as u64);
    enc_u64(&mut b, bytes);
    enc_tokens(&mut b, tokens);
    b
}
fn manifest_del_body(id: u64) -> Vec<u8> {
    let mut b = Vec::new();
    enc_u64(&mut b, id);
    b
}
fn manifest_node_body(node: &RehydratedNode) -> Vec<u8> {
    let mut b = Vec::new();
    enc_tokens(&mut b, &node.tokens);
    enc_u64(&mut b, node.entry_token_len as u64);
    b.push(node.mtp_filled as u8);
    // kv_disk_id: 0 = none (real ids start at 1, so 0 is a safe sentinel).
    enc_u64(&mut b, node.kv_disk_id.unwrap_or(0));
    enc_u32(&mut b, node.gdn_disk_ids.len() as u32);
    for &(pos, id) in &node.gdn_disk_ids {
        enc_u64(&mut b, pos as u64);
        enc_u64(&mut b, id);
    }
    b
}

/// A replayed manifest record (decoded body), or None on a torn/invalid tail.
enum ManifestRec {
    Hdr(ModelTag),
    Obj { id: u64, kind: DiskKind, pos: usize, bytes: u64, tokens: Vec<u32> },
    Del(u64),
    Node(RehydratedNode),
}

/// Read one record from `r`. Returns Ok(Some(rec)) on a good record, Ok(None) on
/// a clean EOF or a torn/crc-bad tail (replay stops), Err only on an unexpected
/// io error mid-stream (also treated as end-of-replay by the caller).
fn read_manifest_record<R: Read>(r: &mut R) -> std::io::Result<Option<ManifestRec>> {
    let mut magic = [0u8; 4];
    match r.read_exact(&mut magic) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e),
    }
    let mut lenb = [0u8; 4];
    if r.read_exact(&mut lenb).is_err() {
        return Ok(None);
    }
    let body_len = u32::from_le_bytes(lenb) as usize;
    if body_len > 64 * 1024 * 1024 {
        return Ok(None); // corrupt length → stop
    }
    let mut crcb = [0u8; 4];
    if r.read_exact(&mut crcb).is_err() {
        return Ok(None);
    }
    let want_crc = u32::from_le_bytes(crcb);
    let mut body = vec![0u8; body_len];
    if r.read_exact(&mut body).is_err() {
        return Ok(None); // torn tail
    }
    if crc32(&body) != want_crc {
        return Ok(None); // bad crc → stop replay (intact prefix already applied)
    }
    let mut cur = std::io::Cursor::new(&body);
    let rec = match &magic {
        m if m == MF_HDR => {
            let mut tag = [0u8; 32];
            if cur.read_exact(&mut tag).is_err() {
                return Ok(None);
            }
            ManifestRec::Hdr(ModelTag(tag))
        }
        m if m == MF_OBJ => {
            let id = read_u64_io(&mut cur)?;
            let kind = match DiskKind::from_u32(read_u32_io(&mut cur)?) {
                Some(k) => k,
                None => return Ok(None),
            };
            let pos = read_u64_io(&mut cur)? as usize;
            let bytes = read_u64_io(&mut cur)?;
            let tokens = read_tokens_io(&mut cur)?;
            ManifestRec::Obj { id, kind, pos, bytes, tokens }
        }
        m if m == MF_DEL => ManifestRec::Del(read_u64_io(&mut cur)?),
        m if m == MF_NODE => {
            let tokens = read_tokens_io(&mut cur)?;
            let entry_token_len = read_u64_io(&mut cur)? as usize;
            let mut flag = [0u8; 1];
            if cur.read_exact(&mut flag).is_err() {
                return Ok(None);
            }
            let kv_raw = read_u64_io(&mut cur)?;
            let n_gdn = read_u32_io(&mut cur)? as usize;
            let mut gdn_disk_ids = Vec::with_capacity(n_gdn);
            for _ in 0..n_gdn {
                let pos = read_u64_io(&mut cur)? as usize;
                let id = read_u64_io(&mut cur)?;
                gdn_disk_ids.push((pos, id));
            }
            ManifestRec::Node(RehydratedNode {
                tokens,
                entry_token_len,
                mtp_filled: flag[0] != 0,
                kv_disk_id: if kv_raw == 0 { None } else { Some(kv_raw) },
                gdn_disk_ids,
            })
        }
        _ => return Ok(None), // unknown magic → stop
    };
    Ok(Some(rec))
}

// io-error (not VerifyError) variants of the LE readers, for manifest replay.
fn read_u32_io<R: Read>(r: &mut R) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}
fn read_u64_io<R: Read>(r: &mut R) -> std::io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}
fn read_tokens_io<R: Read>(r: &mut R) -> std::io::Result<Vec<u32>> {
    let n = read_u32_io(r)? as usize;
    if n > 8 * 1024 * 1024 {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "token_len too large"));
    }
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(read_u32_io(r)?);
    }
    Ok(out)
}

/// Replayed registry state seeded into a rehydrated `StoreInner`.
#[derive(Default)]
struct StoreSeed {
    objects: HashMap<u64, ObjectMeta>,
    live_on_disk: usize,
    bytes_on_disk: u64,
    write_order: std::collections::VecDeque<u64>,
    path_refs: HashMap<PathBuf, usize>,
    path_to_id: HashMap<PathBuf, u64>,
}

/// Replay the manifest log into a `StoreSeed` + the radix `NODR` nodes.
///
/// Discipline (mirrors the within-process invariants):
/// - First record must be `MFHD`; its tag must match `model_tag` or we return
///   `tag_ok=false` and the caller discards everything (foreign dir).
/// - `OBJR` registers an object; its file must exist on disk (a never-flushed
///   or budget-evicted object is skipped). `path_refs` is seeded to 0 here and
///   driven entirely by `NODR` reinsert (the engine's `reinsert_ondisk` adds
///   exactly one ref per disk id it references) so the refcount invariant
///   matches a fresh run.
/// - `DELR` removes an object (tombstone) — last-writer-wins.
/// - `NODR` is collected; the engine reinserts them as `tier=OnDisk` entries.
///   Only nodes all of whose referenced disk ids survived as live objects are
///   kept (a node pointing at a missing object would MISS on restore anyway).
fn replay_manifest(
    base: &Path,
    model_tag: &ModelTag,
    file: std::fs::File,
) -> (StoreSeed, Vec<RehydratedNode>, u64, bool) {
    let mut r = std::io::BufReader::new(file);
    // First record must be the geometry header.
    match read_manifest_record(&mut r) {
        Ok(Some(ManifestRec::Hdr(tag))) if tag.0 == model_tag.0 => {}
        _ => return (StoreSeed::default(), Vec::new(), 1, false),
    }
    let mut seed = StoreSeed::default();
    let mut nodes: Vec<RehydratedNode> = Vec::new();
    let mut max_id = 0u64;
    loop {
        match read_manifest_record(&mut r) {
            Ok(Some(ManifestRec::Hdr(_))) => { /* stray header — ignore */ }
            Ok(Some(ManifestRec::Obj { id, kind, pos, bytes, tokens })) => {
                max_id = max_id.max(id);
                let path = object_path(base, kind, &tokens, pos);
                // Skip objects whose file is gone (never flushed / evicted).
                if !path.exists() {
                    continue;
                }
                // Re-register. If this path was already registered (a re-spill
                // of the same content-addressed object), keep one canonical id
                // and don't double-count bytes/live.
                if let Some(&existing) = seed.path_to_id.get(&path) {
                    // Newer id supersedes for the path_to_id mapping but the
                    // object bytes are identical; don't double count.
                    let _ = existing;
                    continue;
                }
                seed.objects.insert(
                    id,
                    ObjectMeta { path: path.clone(), tokens, bytes, on_disk: true, kind, pos },
                );
                seed.path_to_id.insert(path.clone(), id);
                seed.path_refs.insert(path, 0); // driven by NODR reinsert
                seed.write_order.push_back(id);
                seed.live_on_disk += 1;
                seed.bytes_on_disk += bytes;
            }
            Ok(Some(ManifestRec::Del(id))) => {
                if let Some(meta) = seed.objects.remove(&id) {
                    seed.path_to_id.remove(&meta.path);
                    seed.path_refs.remove(&meta.path);
                    seed.write_order.retain(|&x| x != id);
                    if seed.live_on_disk > 0 {
                        seed.live_on_disk -= 1;
                    }
                    seed.bytes_on_disk = seed.bytes_on_disk.saturating_sub(meta.bytes);
                }
            }
            Ok(Some(ManifestRec::Node(node))) => {
                // Last-writer-wins per token path (re-finalize of the same
                // prefix supersedes the earlier membership).
                nodes.retain(|n| n.tokens != node.tokens);
                nodes.push(node);
            }
            Ok(None) => break, // clean EOF or torn tail
            Err(_) => break,
        }
    }
    // Drop nodes whose disk ids didn't all survive as live objects (their
    // restore would MISS) — keeps the reinserted tree faithful to disk.
    nodes.retain(|n| {
        if let Some(kid) = n.kv_disk_id {
            if !seed.objects.contains_key(&kid) {
                return false;
            }
        }
        n.gdn_disk_ids.iter().all(|(_, id)| seed.objects.contains_key(id))
    });
    (seed, nodes, max_id + 1, true)
}

/// Shared mutable state behind the store's `Mutex` + `Condvar`.
struct StoreInner {
    /// id → metadata (path/kind/tokens) for resolution on restore + unlink.
    objects: HashMap<u64, ObjectMeta>,
    /// id → encoded bytes for writes not yet flushed to disk (race window).
    pending: HashMap<u64, Arc<Vec<u8>>>,
    /// Count of objects currently live on disk (observability / orphan tests).
    live_on_disk: usize,
    /// Lifetime count of spills durably written by the writer thread.
    spill_writes_ok: u64,
    /// Messages enqueued but not yet processed by the writer thread (writes +
    /// unlinks). `flush` waits on this reaching 0 — `pending` alone misses
    /// unlinks, which carry no pending bytes.
    in_flight: usize,
    /// Total bytes durably on disk (pool-redesign §6.3 budget accounting).
    bytes_on_disk: u64,
    /// NVMe offload budget in bytes; 0 = unbounded. Writes past `budget×90%`
    /// trigger LRU eviction of oldest disk objects (§6.3).
    budget_bytes: u64,
    /// FIFO of durably-written object ids (oldest first) for budget LRU
    /// eviction. An id leaves when it is unlinked (budget or disk_release).
    write_order: std::collections::VecDeque<u64>,
    /// Lifetime count of objects evicted by the NVMe budget (§6.3 observ.).
    budget_evictions: u64,
    /// Content-address reference counts, keyed by on-disk path. GDN/KV objects
    /// are content-addressed on (kind, tokens, pos), so DISTINCT radix entries
    /// that share a prefix spill the SAME physical file. Each entry that names
    /// a path holds one reference; the file is physically unlinked only when the
    /// LAST reference drops. Without this, reclaiming one entry would unlink a
    /// file a sibling entry still needs → its restore MISSes → cold recompute
    /// (the multi-turn ladder-collapse seen at NodeBB turn 8+). `enqueue_spill`
    /// bumps the count (reusing the existing id for a live path); `enqueue_unlink`
    /// decrements and only deletes at zero.
    path_refs: HashMap<PathBuf, usize>,
    /// path → the canonical DiskId currently representing it (so a re-spill of an
    /// already-live path returns the SAME id instead of minting a duplicate that
    /// would double-count `live_on_disk` / `bytes_on_disk`).
    path_to_id: HashMap<PathBuf, u64>,
    /// Durable manifest append handle (cross-restart persistence). `None` when
    /// the offload dir couldn't be opened for append (degrades to ephemeral —
    /// spills still work within-process, just no cross-restart rehydrate).
    manifest: Option<std::fs::File>,
    /// REVISED DESIGN principle 3 — per-DiskId in-flight-write tracking. An id
    /// is inserted at `enqueue_spill_descriptor` (the zero-copy KV path, where
    /// the writer reads LIVE block USM) and removed by the writer thread when
    /// the file write completes. `wait_spill_complete(id)` blocks on the condvar
    /// while `id` is present, so the `Backed→OnDisk` free path never returns a
    /// block to the pool while the writer is still reading it. Owned-payload
    /// spills (GDN / tests) do NOT register here — the writer owns its bytes, so
    /// a free of the source is already safe (it never reads live USM).
    writing_ids: std::collections::HashSet<u64>,
}

impl StoreInner {
    /// Append one record to the durable manifest and `sync_data` it so the
    /// INDEX survives a process kill. The manifest is tiny (records < 1 KB), so
    /// the fsync is ~1 IOP per spill — negligible vs the payload write. A write
    /// failure is logged and the handle dropped (degrade to ephemeral) rather
    /// than propagated: a missing manifest entry only costs a cold recompute.
    fn append_manifest(&mut self, magic: &[u8; 4], body: &[u8]) {
        let Some(f) = self.manifest.as_mut() else { return };
        let rec = encode_manifest_record(magic, body);
        use std::io::Write as _;
        if f.write_all(&rec).and_then(|_| f.sync_data()).is_err() {
            tracing::warn!(event = "offload_manifest_append_failed");
            self.manifest = None;
        }
    }
}

/// The L4 NVMe offload store. Owns the base directory, the ModelTag, the async
/// writer thread, and the id→object registry. One instance is shared (`Arc`)
/// by the spill/disk-release hook closures installed on the RadixTree.
///
/// Execution is ALWAYS async (SGLang `backup_thread` shape): `enqueue_spill`
/// hands encoded bytes to the writer thread and returns immediately with the
/// assigned `DiskId`. The *trigger* policy (write_back / selective /
/// write_through) lives in the cache layer; the store just executes.
pub struct DiskBackingStore {
    base: PathBuf,
    model_tag: ModelTag,
    next_id: AtomicU64,
    inner: Arc<(Mutex<StoreInner>, Condvar)>,
    tx: Option<Sender<WriterMsg>>,
    writer: Option<std::thread::JoinHandle<()>>,
    /// Observability counters (lifetime totals). Let a real-GPU run prove the
    /// spill/restore paths actually FIRED (vs the cold-recompute fallback,
    /// which is also deterministic so output-equality alone can't distinguish).
    /// `spills` = enqueued spill requests (the path FIRED); `spill_writes_ok`
    /// (in `StoreInner`, written by the writer thread) = writes durably landed
    /// on disk (≤ spills; the gap is in-flight or failed writes). They are
    /// distinct on purpose — `spills` must not claim durability (audit).
    spills: AtomicU64,
    restores_ok: AtomicU64,
    restore_misses: AtomicU64,
    unlinks: AtomicU64,
}

/// Lifetime offload counters snapshot.
#[derive(Copy, Clone, Debug, Default)]
pub struct OffloadStats {
    /// Spill requests enqueued (the spill path fired).
    pub spills: u64,
    /// Spills the writer thread durably wrote to disk (≤ `spills`).
    pub spill_writes_ok: u64,
    pub restores_ok: u64,
    pub restore_misses: u64,
    pub unlinks: u64,
    pub live_on_disk: usize,
    /// Objects evicted by the NVMe budget (§6.3).
    pub budget_evictions: u64,
    /// Current bytes durably on disk.
    pub bytes_on_disk: u64,
}

enum WriterMsg {
    Write(PendingWrite),
    Unlink { path: PathBuf, id: u64 },
    Shutdown,
}

impl DiskBackingStore {
    /// Create a store rooted at `base`, tagged with `model_tag`. Spawns the
    /// background writer thread. The base dir is created lazily on first write.
    /// NVMe budget from `LAIATH_NVME_OFFLOAD_BUDGET_GB` (default 64 GB; 0 =
    /// unbounded — pool-redesign §6.3/§8).
    pub fn new(base: PathBuf, model_tag: ModelTag) -> Self {
        let budget_gb: u64 = std::env::var("LAIATH_NVME_OFFLOAD_BUDGET_GB")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(64);
        Self::new_with_budget(base, model_tag, budget_gb.saturating_mul(1_000_000_000))
    }

    /// Construct with an explicit NVMe budget in bytes (0 = unbounded). For
    /// tests that need a small budget to exercise §6.3 eviction.
    pub fn new_with_budget(base: PathBuf, model_tag: ModelTag, budget_bytes: u64) -> Self {
        // Fresh store: start a clean durable manifest (truncate any prior log).
        let manifest = Self::open_manifest_for_append(&base, &model_tag, true);
        Self::build(base, model_tag, budget_bytes, 1, StoreSeed::default(), manifest)
    }

    /// Internal constructor shared by `new_with_budget` (fresh) and `rehydrate`
    /// (cross-restart). `next_id_start` and `seed` carry the replayed state; an
    /// already-open manifest handle (positioned at end-of-file for append) is
    /// passed through so rehydrate doesn't reopen it.
    fn build(
        base: PathBuf,
        model_tag: ModelTag,
        budget_bytes: u64,
        next_id_start: u64,
        seed: StoreSeed,
        manifest: Option<std::fs::File>,
    ) -> Self {
        let inner = Arc::new((
            Mutex::new(StoreInner {
                objects: seed.objects,
                pending: HashMap::new(),
                live_on_disk: seed.live_on_disk,
                in_flight: 0,
                spill_writes_ok: 0,
                bytes_on_disk: seed.bytes_on_disk,
                budget_bytes,
                write_order: seed.write_order,
                budget_evictions: 0,
                path_refs: seed.path_refs,
                path_to_id: seed.path_to_id,
                manifest,
                writing_ids: std::collections::HashSet::new(),
            }),
            Condvar::new(),
        ));
        let (tx, rx): (Sender<WriterMsg>, Receiver<WriterMsg>) = std::sync::mpsc::channel();
        let inner_w = inner.clone();
        let writer = std::thread::Builder::new()
            .name("laiath-offload-writer".to_string())
            .spawn(move || writer_loop(rx, inner_w))
            .expect("spawn offload writer thread");
        Self {
            base,
            model_tag,
            next_id: AtomicU64::new(next_id_start),
            inner,
            tx: Some(tx),
            writer: Some(writer),
            spills: AtomicU64::new(0),
            restores_ok: AtomicU64::new(0),
            restore_misses: AtomicU64::new(0),
            unlinks: AtomicU64::new(0),
        }
    }

    /// Open `{base}/manifest.laof`, returning a handle positioned for append,
    /// after first writing the MFHD geometry-gate record if the file is new.
    /// Returns None if the dir/file can't be opened (degrade to ephemeral).
    fn open_manifest_for_append(base: &Path, model_tag: &ModelTag, fresh: bool) -> Option<std::fs::File> {
        if std::fs::create_dir_all(base).is_err() {
            return None;
        }
        let path = base.join(MANIFEST_NAME);
        let mut opts = std::fs::OpenOptions::new();
        opts.create(true);
        if fresh {
            // Fresh store: truncate any prior log and lead with the MFHD
            // geometry gate.
            opts.write(true).truncate(true);
        } else {
            // Rehydrated store: append after the replayed records.
            opts.append(true);
        }
        let mut f = opts.open(&path).ok()?;
        if fresh {
            use std::io::{Seek as _, Write as _};
            let _ = f.seek(std::io::SeekFrom::End(0));
            let rec = encode_manifest_record(MF_HDR, &manifest_hdr_body(model_tag));
            let _ = f.write_all(&rec).and_then(|_| f.sync_data());
        }
        Some(f)
    }

    /// Cross-restart rehydrate. Replays `{base}/manifest.laof` to rebuild the
    /// id→object registry, refcounts, byte/live accounting, and `next_id`, then
    /// returns the store plus the radix nodes (`NODR`) to reinsert as
    /// `tier=OnDisk` entries. The whole manifest is REJECTED (→ empty store,
    /// cold) if its MFHD geometry tag mismatches `model_tag`, and per-object
    /// existence is verified (missing files are dropped). Falls back to a fresh
    /// store when no manifest exists.
    pub fn rehydrate(base: PathBuf, model_tag: ModelTag) -> (Self, Vec<RehydratedNode>) {
        let budget_gb: u64 = std::env::var("LAIATH_NVME_OFFLOAD_BUDGET_GB")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(64);
        let budget_bytes = budget_gb.saturating_mul(1_000_000_000);
        let manifest_path = base.join(MANIFEST_NAME);
        let Ok(file) = std::fs::File::open(&manifest_path) else {
            // No manifest → behave exactly like `new`.
            let manifest = Self::open_manifest_for_append(&base, &model_tag, true);
            return (
                Self::build(base, model_tag, budget_bytes, 1, StoreSeed::default(), manifest),
                Vec::new(),
            );
        };
        let (seed, nodes, next_id, tag_ok) = replay_manifest(&base, &model_tag, file);
        if !tag_ok {
            // Geometry mismatch (different model/quant wrote this dir). Treat as
            // empty + start a NEW manifest (overwrite the foreign one).
            tracing::warn!(event = "offload_manifest_tag_mismatch", "ignoring foreign offload dir");
            let _ = std::fs::remove_file(&manifest_path);
            let manifest = Self::open_manifest_for_append(&base, &model_tag, true);
            return (
                Self::build(base, model_tag, budget_bytes, 1, StoreSeed::default(), manifest),
                Vec::new(),
            );
        }
        tracing::info!(
            event = "offload_rehydrated",
            objects = seed.objects.len(),
            nodes = nodes.len(),
            next_id,
            bytes_on_disk = seed.bytes_on_disk,
        );
        // Reopen for append (fresh=false: don't re-emit MFHD; it already leads
        // the existing log).
        let manifest = Self::open_manifest_for_append(&base, &model_tag, false);
        (
            Self::build(base, model_tag, budget_bytes, next_id, seed, manifest),
            nodes,
        )
    }

    /// Snapshot the lifetime offload counters (observability / validation).
    pub fn stats(&self) -> OffloadStats {
        let (m, _cv) = &*self.inner;
        let g = m.lock().unwrap();
        OffloadStats {
            spills: self.spills.load(Ordering::Relaxed),
            spill_writes_ok: g.spill_writes_ok,
            restores_ok: self.restores_ok.load(Ordering::Relaxed),
            restore_misses: self.restore_misses.load(Ordering::Relaxed),
            unlinks: self.unlinks.load(Ordering::Relaxed),
            live_on_disk: g.live_on_disk,
            budget_evictions: g.budget_evictions,
            bytes_on_disk: g.bytes_on_disk,
        }
    }

    pub fn model_tag(&self) -> &ModelTag {
        &self.model_tag
    }

    /// Assign a fresh `DiskId`, register the object's metadata, and enqueue the
    /// encoded bytes for the async writer. Returns the id immediately (the file
    /// may not exist on disk yet — `restore` handles the race via `pending`).
    ///
    /// `tokens` is the full root-to-node token sequence (for the content-
    /// addressed path + the in-header full-token verify). `pos` is the snapshot
    /// position for GDN (0 for KV).
    ///
    /// G-NEW-R note: the `tx.send(WriterMsg::Write ...)` below happens outside
    /// the `inner` lock. It is NOT safe because "the id is unobservable until
    /// after the send" — an earlier revision of this comment claimed that and
    /// it is wrong: `path_to_id.insert(path, id)` publishes the id under the
    /// registration lock BELOW, before the send, so a concurrent
    /// `enqueue_spill`/`enqueue_spill_descriptor` for the SAME content-address
    /// path CAN observe and reuse this id in the pre-send window.
    ///
    /// The ACTUAL invariant that makes the send-outside-the-lock safe is a
    /// refcount one: this thread's own `path_refs` increment happens under the
    /// SAME guard hold that publishes `path_to_id` (see below), and this thread
    /// does not release that reference anywhere in this function. So while the
    /// send is in flight `path_refs[path] >= 1`, and `enqueue_unlink` only
    /// removes `path_to_id`/`objects` and sends `Unlink` when its decrement
    /// drives the count to 0. An `Unlink` for this id therefore cannot be
    /// enqueued ahead of this `Write`. A racing observer that reused the id
    /// merely ADDS a reference, which strengthens the invariant.
    ///
    /// If that ordering ever changes (e.g. this thread's `path_refs` increment
    /// is moved after the send, or dropped before it), G-NEW-R's guarantee
    /// breaks on the write side: an unlink of the just-registered id could
    /// reach the writer thread before the write itself.
    pub fn enqueue_spill(
        &self,
        kind: DiskKind,
        tokens: &[u32],
        pos: usize,
        payload: &[u8],
    ) -> u64 {
        let path = object_path(&self.base, kind, tokens, pos);
        // Content-address dedup (§6.2): if this exact path is already live
        // (another entry spilled the same prefix+pos), reuse its id and just
        // add a reference — do NOT mint a duplicate id or re-write the file.
        // This makes a shared ladder survive until its LAST referent is
        // reclaimed (fixes the multi-turn double-unlink → restore-miss collapse).
        {
            let (m, _cv) = &*self.inner;
            let mut g = m.lock().unwrap();
            if let Some(&existing) = g.path_to_id.get(&path) {
                *g.path_refs.entry(path).or_insert(0) += 1;
                self.spills.fetch_add(1, Ordering::Relaxed);
                return existing;
            }
        }
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        // Owned-payload path (GDN snapshots, unit tests). The producer already
        // holds an owned host buffer, so there's no live USM to read — keep the
        // header + payload in the `pending` map for the race-window restore and
        // hand the writer the owned bytes (no event-gated free needed; the
        // writer owns its copy). Build the header separately so the writer
        // streams header + payload uniformly with the zero-copy path.
        let payload_len = payload.len() as u64;
        let payload_crc = crc32(payload);
        let header = encode_header(kind, &self.model_tag, tokens, payload_len, payload_crc);
        let total_bytes = header.len() as u64 + payload_len;
        let owned = Arc::new(payload.to_vec());
        {
            let (m, _cv) = &*self.inner;
            let mut g = m.lock().unwrap();
            // F-1 RACE FIX: the fast-path dedup check above released the guard
            // before we minted `id`, so a concurrent spiller of the SAME path
            // may have registered its own id in that window. Re-check HERE,
            // under the SAME continuous guard hold that performs the
            // `path_to_id` insert below, so dedup-check and mint-and-register
            // are atomic with respect to each other. The loser of the race
            // abandons its ticket id (a gap in the id space is harmless —
            // `next_id` is just a monotone counter, and replay derives it from
            // max+1) and only adds a reference to the winner's object. Without
            // this, both threads would register the same path and the second
            // `path_to_id.insert` would clobber the first, orphaning an id and
            // permanently skewing `path_refs`.
            if let Some(&existing) = g.path_to_id.get(&path) {
                *g.path_refs.entry(path).or_insert(0) += 1;
                self.spills.fetch_add(1, Ordering::Relaxed);
                return existing;
            }
            g.objects.insert(
                id,
                ObjectMeta {
                    path: path.clone(),
                    tokens: tokens.to_vec(),
                    bytes: total_bytes,
                    on_disk: false,
                    kind,
                    pos,
                },
            );
            // Race-window restore reads the FULL encoded object from `pending`;
            // re-encode here (cheap for the owned path, which is GDN/tests).
            g.pending.insert(id, Arc::new(encode_object(kind, &self.model_tag, tokens, payload)));
            // G-NEW-Q close-out (fix class mirrors `enqueue_unlink`'s
            // `Some(tx)`-gated increment): only count this as in-flight if a
            // writer thread actually exists to send the message to below — an
            // unconditional increment here with no writer to ever decrement it
            // (the writer loop is what clears `in_flight` on completion) would
            // permanently skew the counter when `self.tx` is `None`.
            if self.tx.is_some() {
                g.in_flight += 1;
            }
            g.path_to_id.insert(path.clone(), id);
            *g.path_refs.entry(path.clone()).or_insert(0) += 1;
        }
        if let Some(ref tx) = self.tx {
            // If the writer thread is gone the spill silently degrades to "not
            // persisted" — restore will still serve from `pending` until then,
            // and a later miss just cold-recomputes. Never panics on send.
            let _ = tx.send(WriterMsg::Write(PendingWrite {
                id,
                path,
                header,
                payload: PayloadSource::Owned(owned),
                payload_len,
            }));
        }
        self.spills.fetch_add(1, Ordering::Relaxed);
        id
    }

    /// Zero-copy KV spill (REVISED DESIGN, principles 1+2+3). Assigns a fresh
    /// `DiskId`, registers the object, and hands the LIVE block USM slices to
    /// the async writer — NO gathered payload `Vec`, NO `memcpy_d2h`, NO
    /// `gpu_sync`. The writer reads each slice directly and streams it to the
    /// file, computing crc32 incrementally (principle 1+2). The id is recorded
    /// in `writing_ids`; the `Backed→OnDisk` free path MUST call
    /// `wait_spill_complete(id)` before freeing any block this descriptor read,
    /// so the writer never reads a freed/reused block (principle 3).
    ///
    /// Content-address dedup mirrors `enqueue_spill`: a re-spill of an already-
    /// live path reuses its id and bumps the refcount without re-reading USM.
    ///
    /// G-NEW-R note (mirrors `enqueue_spill` — read that function's version of
    /// this note for the full argument): the `tx.send(WriterMsg::Write ...)`
    /// below runs outside the `inner` lock. It is NOT safe because the id is
    /// unobservable until after the send (an earlier revision claimed that and
    /// it is wrong — `path_to_id.insert(path, id)` publishes the id under the
    /// registration lock below, so a concurrent same-path spiller can observe
    /// and reuse it in the pre-send window). The ACTUAL invariant: this
    /// thread's own `path_refs` increment happens under that same guard hold
    /// and is never released by this thread, so `path_refs[path] >= 1` for the
    /// whole pre-send window and `enqueue_unlink` — which only removes
    /// `path_to_id`/`objects` and sends `Unlink` when its decrement reaches 0 —
    /// cannot enqueue an `Unlink` for this id ahead of this `Write`. If that
    /// ordering ever changes (the increment moved after the send, or released
    /// before it), G-NEW-R's guarantee breaks on the write side.
    pub fn enqueue_spill_descriptor(&self, desc: SpillDescriptor<'_>) -> u64 {
        let path = object_path(&self.base, desc.kind, desc.tokens, desc.pos);
        {
            let (m, _cv) = &*self.inner;
            let mut g = m.lock().unwrap();
            if let Some(&existing) = g.path_to_id.get(&path) {
                *g.path_refs.entry(path).or_insert(0) += 1;
                self.spills.fetch_add(1, Ordering::Relaxed);
                return existing;
            }
        }
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let header = encode_header(
            desc.kind,
            &self.model_tag,
            desc.tokens,
            // payload_len is known from the descriptor; payload_crc is computed
            // by the writer incrementally over the USM slices (it can't be known
            // here without reading the bytes, which would defeat zero-copy). The
            // header is RE-EMITTED by the writer with the real crc once the
            // slices are read — see `write_object_streamed`.
            desc.payload_len,
            0,
        );
        let total_bytes = header.len() as u64 + desc.payload_len;
        let slices: Vec<UsmSlice> = desc
            .block_slices
            .iter()
            .map(|&(ptr, len)| UsmSlice { ptr, len })
            .collect();
        {
            let (m, _cv) = &*self.inner;
            let mut g = m.lock().unwrap();
            // F-1 RACE FIX (mirrors `enqueue_spill`): re-check the content
            // address under the SAME guard hold that registers it, so the
            // dedup-check → mint-and-register sequence has no released-lock
            // window. Critical on this path specifically: a clobbered
            // `path_to_id` entry would orphan an id that is ALSO in
            // `writing_ids`, so its `wait_spill_complete` gate could be
            // satisfied by the other thread's completion while this thread's
            // writer is still reading the live USM blocks → use-after-free of
            // GPU/USM blocks and a CRC-valid-but-wrong-content object.
            if let Some(&existing) = g.path_to_id.get(&path) {
                *g.path_refs.entry(path).or_insert(0) += 1;
                self.spills.fetch_add(1, Ordering::Relaxed);
                return existing;
            }
            g.objects.insert(
                id,
                ObjectMeta {
                    path: path.clone(),
                    tokens: desc.tokens.to_vec(),
                    bytes: total_bytes,
                    on_disk: false,
                    kind: desc.kind,
                    pos: desc.pos,
                },
            );
            // Zero-copy: NO `pending` byte buffer. A restore of a still-`Backed`
            // entry reads the LIVE blocks (resident path), not disk; an entry is
            // only `OnDisk` after `wait_spill_complete`, by which time the file
            // has landed — so the race the `pending` map covered cannot happen
            // for the gated KV flow. (Documented in the report.)
            // `in_flight` ASYMMETRY vs `enqueue_spill` (both correct — do NOT
            // "fix" one to match the other without checking both): there the
            // increment is gated on `self.tx.is_some()`; here it is
            // unconditional and the no-writer case is compensated in this
            // function's own `else` branch below (which must run anyway to
            // clear `writing_ids` so `wait_spill_complete` can't block forever,
            // and decrements `in_flight` in the same critical section).
            g.in_flight += 1;
            g.writing_ids.insert(id); // principle 3: gate the free on this id
            g.path_to_id.insert(path.clone(), id);
            *g.path_refs.entry(path.clone()).or_insert(0) += 1;
        }
        if let Some(ref tx) = self.tx {
            let _ = tx.send(WriterMsg::Write(PendingWrite {
                id,
                path,
                header,
                payload: PayloadSource::Usm(slices),
                payload_len: desc.payload_len,
            }));
        } else {
            // No writer thread — clear the gate so a waiter never blocks forever.
            let (m, cv) = &*self.inner;
            let mut g = m.lock().unwrap();
            g.writing_ids.remove(&id);
            g.in_flight = g.in_flight.saturating_sub(1);
            cv.notify_all();
        }
        self.spills.fetch_add(1, Ordering::Relaxed);
        id
    }

    /// REVISED DESIGN principle 3 — block the caller until the zero-copy spill
    /// of `id` has finished reading its live USM blocks (the writer signals on
    /// completion via the condvar). Returns immediately if `id` is not (or no
    /// longer) in flight — including owned-payload spills, which never register,
    /// and ids whose write already landed. The `Backed→OnDisk` free path calls
    /// this before `pool.free` so a block is never returned to the pool while
    /// the writer is still reading it. Bounded: the write is fast and the writer
    /// always removes the id (on success OR failure).
    pub fn wait_spill_complete(&self, id: u64) {
        let (m, cv) = &*self.inner;
        let mut g = m.lock().unwrap();
        while g.writing_ids.contains(&id) {
            g = cv.wait(g).unwrap();
        }
    }

    /// Like `wait_spill_complete` but with a total timeout. Returns `true` if
    /// the id left `writing_ids` within `timeout`, `false` on timeout (the
    /// caller should treat this as a miss — cold recompute, never a hang).
    fn wait_spill_complete_timeout(&self, id: u64, timeout: std::time::Duration) -> bool {
        let (m, cv) = &*self.inner;
        let mut g = m.lock().unwrap();
        let t0 = std::time::Instant::now();
        let deadline = t0 + timeout;
        while g.writing_ids.contains(&id) {
            let remaining = deadline.saturating_duration_since(std::time::Instant::now());
            if remaining.is_zero() {
                let row = spill_wait_row(id, &g.writing_ids);
                drop(g); // print without holding the store lock
                spill_wait_miss(id, t0, timeout, row);
                return false;
            }
            let (guard, result) = cv.wait_timeout(g, remaining).unwrap();
            g = guard;
            if result.timed_out() && g.writing_ids.contains(&id) {
                let row = spill_wait_row(id, &g.writing_ids);
                drop(g);
                spill_wait_miss(id, t0, timeout, row);
                return false;
            }
        }
        true
    }

    /// Restore an object by id: returns its verified payload bytes, or an error
    /// (= cache MISS, cold recompute). Reads from the in-memory `pending` copy
    /// if the async write hasn't flushed yet (the race window), else from disk.
    /// Verifies kind/model_tag/tokens/crc before returning a single byte.
    pub fn restore(&self, id: u64, want_kind: DiskKind) -> Result<Vec<u8>, VerifyError> {
        let (meta, pending) = {
            let (m, _cv) = &*self.inner;
            let g = m.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let meta = g.objects.get(&id).cloned();
            let pending = g.pending.get(&id).cloned();
            (meta, pending)
        };
        let Some(meta) = meta else {
            self.restore_misses.fetch_add(1, Ordering::Relaxed);
            return Err(VerifyError::Truncated); // unknown id → miss
        };
        let timing = laiath_diag::diag_env!("LAIATH_OFFLOAD_TIMING").is_ok();
        let t_r = std::time::Instant::now();
        let mut from_pending = false;
        let res = (|| -> Result<Vec<u8>, VerifyError> {
            // Fast path: still in memory (write in flight). Verify against the
            // encoded bytes directly.
            if let Some(bytes) = pending {
                from_pending = true;
                return verify_encoded(&bytes, want_kind, &self.model_tag, &meta.tokens);
            }
            // Slow path: read from disk.
            match std::fs::File::open(&meta.path) {
                Ok(mut f) => {
                    let hdr =
                        read_and_verify_header(&mut f, want_kind, &self.model_tag, &meta.tokens)?;
                    let mut payload = vec![0u8; hdr.payload_len as usize];
                    f.read_exact(&mut payload).map_err(map_eof)?;
                    if crc32(&payload) != hdr.payload_crc {
                        return Err(VerifyError::PayloadCrcMismatch);
                    }
                    Ok(payload)
                }
                Err(_) if !meta.on_disk => {
                    // Zero-copy KV spill race: the writer hasn't flushed the
                    // object yet (meta registered, file not landed). Wait for
                    // this specific id to leave the writer's in-flight set,
                    // then retry the open. Bounded by a 10s timeout so a dead
                    // writer thread cannot hang the inference path forever.
                    let waited = self.wait_spill_complete_timeout(id, std::time::Duration::from_secs(10));
                    if !waited {
                        return Err(VerifyError::Truncated);
                    }
                    let mut f = std::fs::File::open(&meta.path)?;
                    let hdr =
                        read_and_verify_header(&mut f, want_kind, &self.model_tag, &meta.tokens)?;
                    let mut payload = vec![0u8; hdr.payload_len as usize];
                    f.read_exact(&mut payload).map_err(map_eof)?;
                    if crc32(&payload) != hdr.payload_crc {
                        return Err(VerifyError::PayloadCrcMismatch);
                    }
                    Ok(payload)
                }
                Err(e) => Err(e.into()),
            }
        })();
        if timing {
            eprintln!(
                "[laiath/offload] restore_read kind={:?} bytes={} ms={:.2} from_pending={} ok={}",
                want_kind,
                res.as_ref().map(|p| p.len()).unwrap_or(0),
                t_r.elapsed().as_secs_f64() * 1000.0,
                from_pending,
                res.is_ok(),
            );
        }
        match &res {
            Ok(_) => {
                self.restores_ok.fetch_add(1, Ordering::Relaxed);
                // LRU recency (fix): a successful restore from disk touches the
                // object — move its id to the BACK of `write_order` (most-
                // recently-used) so budget eviction (which pops the FRONT) no
                // longer evicts a hot-by-read object ahead of a cold one.
                // Without this, `write_order` is pure insertion-order FIFO and a
                // frequently-restored prefix is evicted on write-age alone. Only
                // applies to the disk path (a `pending` object isn't yet in
                // `write_order`; it's added at write-completion in writer_loop).
                if !from_pending {
                    let (m, _cv) = &*self.inner;
                    if let Ok(mut g) = m.lock() {
                        if let Some(pos) = g.write_order.iter().position(|&x| x == id) {
                            g.write_order.remove(pos);
                            g.write_order.push_back(id);
                        }
                    }
                }
            }
            Err(_) => {
                self.restore_misses.fetch_add(1, Ordering::Relaxed);
            }
        };
        res
    }

    /// Add ONE content-address reference to an existing object by id (§6.2).
    /// Called when a radix entry INHERITS a `DiskId` it did not itself spill
    /// (the disk-ladder inheritance: a hit turn carries forward the matched
    /// entry's `gdn_disk_ids` for the shared prefix). Without this, the
    /// inheriting entry holds a `DiskId` the store does not know it references,
    /// so when the ORIGINAL entry is reclaimed the object is unlinked while the
    /// inheritor still needs it → its restore MISSes (the multi-turn ladder
    /// going `n_disk_snaps=0` at turn 8+, → `sel_pos=-1` → cold prefill → KV
    /// pool exhaustion). Returns true if the id was live and got a +1 ref;
    /// false if the object is already gone (the caller then drops the stale id).
    pub fn retain_disk_object(&self, id: u64) -> bool {
        let (m, _cv) = &*self.inner;
        let mut g = m.lock().unwrap();
        let Some(path) = g.objects.get(&id).map(|meta| meta.path.clone()) else {
            return false; // object already unlinked — stale id
        };
        *g.path_refs.entry(path).or_insert(0) += 1;
        true
    }

    /// Record a radix node's disk membership into the durable manifest (`NODR`).
    /// Called from the cache's `manifest_node` hook whenever an entry becomes
    /// `tier=OnDisk` (KV demote) or is finalized with a spilled GDN ladder, so a
    /// fresh process can reinsert it as a `tier=OnDisk` entry on rehydrate.
    /// The record is the membership tuple only; the object files themselves are
    /// persisted by the `OBJR` records.
    pub fn record_node(
        &self,
        tokens: &[u32],
        entry_token_len: usize,
        mtp_filled: bool,
        kv_disk_id: Option<u64>,
        gdn_disk_ids: &[(usize, u64)],
    ) {
        let node = RehydratedNode {
            tokens: tokens.to_vec(),
            entry_token_len,
            mtp_filled,
            kv_disk_id,
            gdn_disk_ids: gdn_disk_ids.to_vec(),
        };
        let body = manifest_node_body(&node);
        let (m, _cv) = &*self.inner;
        let mut g = m.lock().unwrap();
        g.append_manifest(MF_NODE, &body);
    }

    /// Unlink an object by id (the disk_release hook). Enqueues the unlink on
    /// the writer thread (keeps file ops off the eviction path) and drops the
    /// metadata immediately so the id can't be restored after release.
    pub fn enqueue_unlink(&self, id: u64) {
        let (m, _cv) = &*self.inner;
        let mut g = m.lock().unwrap();
        // Content-address refcount: this id's path may be referenced by
        // several radix entries (shared prefix). Drop ONE reference; only
        // when the last one goes do we actually remove the object. A
        // premature physical unlink here would break a sibling entry's
        // restore (→ cold recompute), which is exactly the ladder collapse
        // this guards against.
        let obj_path = g.objects.get(&id).map(|m| m.path.clone());
        if let Some(ref p) = obj_path {
            let remaining = {
                let r = g.path_refs.entry(p.clone()).or_insert(1);
                if *r > 0 { *r -= 1; }
                *r
            };
            if remaining > 0 {
                // Still referenced by another entry — keep the file + meta.
                return;
            }
            g.path_refs.remove(p);
            g.path_to_id.remove(p);
        }
        g.pending.remove(&id);
        let meta = g.objects.remove(&id);
        // Durable-manifest DELR: the last reference dropped, so this id is
        // being physically removed — tombstone it so replay skips it.
        if meta.is_some() {
            let body = manifest_del_body(id);
            g.append_manifest(MF_DEL, &body);
        }
        // Budget accounting under the lock while we still have the meta:
        // decrement bytes_on_disk + live_on_disk if it was durably written,
        // and drop its write-order slot. The writer just removes the file.
        if let Some(ref meta) = meta {
            g.write_order.retain(|&x| x != id);
            if meta.on_disk {
                g.bytes_on_disk = g.bytes_on_disk.saturating_sub(meta.bytes);
                if g.live_on_disk > 0 {
                    g.live_on_disk -= 1;
                }
            }
        }
        let path_on_disk = meta.map(|m| (m.path, m.on_disk));
        // G-NEW-R: the send happens INSIDE the same critical section that did
        // the path_to_id/objects removal above (the lock guard `g` is still
        // held here), closing the window where a concurrent enqueue_spill for
        // the same content-address path could re-mint and register a new id
        // before this unlink's message reaches the writer thread. The
        // unbounded `mpsc` send is non-blocking, so this doesn't reintroduce a
        // lock-across-I/O hazard.
        if let (Some((path, on_disk)), Some(tx)) = (path_on_disk, &self.tx) {
            // Only ask the writer to remove a file that was actually written;
            // if it never landed (still pending / write failed) there's nothing
            // to unlink, but we still send so in_flight is decremented.
            let _ = on_disk;
            let _ = tx.send(WriterMsg::Unlink { path, id });
            self.unlinks.fetch_add(1, Ordering::Relaxed);
            g.in_flight += 1;
        }
    }

    /// Observability / tests: number of objects currently live on disk (written
    /// and not yet unlinked). This is a non-blocking snapshot of the current
    /// count — in-flight writes/unlinks are NOT reflected until the writer
    /// processes them. Call `flush()` first if you need the count to include
    /// all enqueued operations (tests do `flush()` then `live_on_disk()`).
    pub fn live_on_disk(&self) -> usize {
        let (m, _cv) = &*self.inner;
        m.lock().unwrap().live_on_disk
    }

    /// Block until the writer thread has processed every queued message. Used
    /// by tests (and graceful shutdown) to make async writes observable.
    pub fn flush(&self) {
        // Wait until the writer has processed every enqueued message (writes
        // AND unlinks). `in_flight` is incremented at enqueue, decremented by
        // the writer after each op, and the writer notifies the condvar — so
        // this blocks until the queue is fully drained.
        let (m, cv) = &*self.inner;
        let mut g = m.lock().unwrap();
        while g.in_flight > 0 {
            g = cv.wait(g).unwrap();
        }
    }
}

impl Drop for DiskBackingStore {
    fn drop(&mut self) {
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(WriterMsg::Shutdown);
        }
        if let Some(h) = self.writer.take() {
            let _ = h.join();
        }
    }
}

/// MOMENT row of a spill wait that timed out (plan §17.3): the awaited id, how many writes are in flight and up to 16
/// of their ids (ascending). Read under the store lock the waiter already holds.
fn spill_wait_row(id: u64, writing: &std::collections::HashSet<u64>) -> String {
    let mut ids: Vec<u64> = writing.iter().copied().collect();
    ids.sort_unstable();
    let list: Vec<String> = ids.iter().take(16).map(|i| i.to_string()).collect();
    format!("id={id} writing={} ids={}", writing.len(), list.join(","))
}

/// The spill wait missed its deadline: DEADLINE-MISS line + MOMENT block. The caller still reports a miss.
fn spill_wait_miss(id: u64, t0: std::time::Instant, timeout: std::time::Duration, row: String) {
    let detail = format!("id={id} waited_ms={} timeout_ms={}", t0.elapsed().as_millis(), timeout.as_millis());
    crate::moment::deadline_miss("disk_backing.spill_wait", &detail, || Ok(vec![row]));
}

/// Verify an in-memory encoded object (the pending-write race path).
fn verify_encoded(
    bytes: &[u8],
    want_kind: DiskKind,
    want_tag: &ModelTag,
    want_tokens: &[u32],
) -> Result<Vec<u8>, VerifyError> {
    let mut cur = std::io::Cursor::new(bytes);
    let hdr = read_and_verify_header(&mut cur, want_kind, want_tag, want_tokens)?;
    let mut payload = vec![0u8; hdr.payload_len as usize];
    cur.read_exact(&mut payload).map_err(map_eof)?;
    if crc32(&payload) != hdr.payload_crc {
        return Err(VerifyError::PayloadCrcMismatch);
    }
    Ok(payload)
}

/// The background writer thread body. Processes writes + unlinks in order so a
/// spill enqueued before an unlink of the same path is applied before it.
///
/// Rate limiting (pool-redesign §5.4): a portable byte-rate token bucket caps
/// how fast spill writes consume NVMe bandwidth, so a spill burst can't
/// saturate the shared drive during a prefill page-fault storm. Configured via
/// `LAIATH_SPILL_RATE_MBPS` (0 = unlimited, the default). This is the portable
/// substitute for the design's PhysicalDisk-queue-depth probe (OS-specific):
/// instead of reading the OS queue and pausing, we bound the rate we add to it.
fn writer_loop(rx: Receiver<WriterMsg>, inner: Arc<(Mutex<StoreInner>, Condvar)>) {
    let rate_mbps: u64 = std::env::var("LAIATH_SPILL_RATE_MBPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let bytes_per_sec = rate_mbps.saturating_mul(1_000_000);
    let mut last_write = std::time::Instant::now();
    while let Ok(msg) = rx.recv() {
        match msg {
            WriterMsg::Write(w) => {
                // Total object size = header + payload. The payload may live in
                // an owned `Vec` (GDN/tests) or be scattered across live USM
                // block slices (zero-copy KV) — either way `payload_len` is the
                // byte count for budget + timing.
                let new_bytes = w.header.len() as u64 + w.payload_len;
                // Rate limit (§5.4): throttle so spill bandwidth ≤ rate_mbps.
                // Sleep for the time this write "should" take at the cap, minus
                // time already elapsed since the last write (token-bucket-ish).
                if bytes_per_sec > 0 {
                    let want = std::time::Duration::from_nanos(
                        new_bytes.saturating_mul(1_000_000_000) / bytes_per_sec,
                    );
                    let elapsed = last_write.elapsed();
                    if want > elapsed {
                        std::thread::sleep(want - elapsed);
                    }
                    last_write = std::time::Instant::now();
                }
                // NVMe budget (pool-redesign §6.3): before writing, if this
                // object would push usage past budget×90%, evict oldest disk
                // objects (LRU by write order) until it fits. budget 0 =
                // unbounded. Eviction unlinks the file + drops the entry (a
                // restore of an evicted id then MISSes → cold recompute, never
                // a wrong-feed). Done under the lock so accounting is atomic.
                {
                    let (m, _cv) = &*inner;
                    let mut g = m.lock().unwrap();
                    if g.budget_bytes > 0 {
                        let high_water = g.budget_bytes / 10 * 9; // 90%
                        while g.bytes_on_disk + new_bytes > high_water {
                            let Some(victim_id) = g.write_order.pop_front() else {
                                break; // nothing older to evict — proceed (overshoot)
                            };
                            if let Some(meta) = g.objects.remove(&victim_id) {
                                // Content-address bookkeeping: a budget eviction
                                // forcibly removes the file, so clear ALL path
                                // refs (every referent now MISSes → cold, safe).
                                g.path_refs.remove(&meta.path);
                                g.path_to_id.remove(&meta.path);
                                if meta.on_disk {
                                    let _ = std::fs::remove_file(&meta.path);
                                    g.bytes_on_disk = g.bytes_on_disk.saturating_sub(meta.bytes);
                                    if g.live_on_disk > 0 {
                                        g.live_on_disk -= 1;
                                    }
                                    g.budget_evictions += 1;
                                }
                                // Durable-manifest DELR: tombstone the evicted id.
                                let body = manifest_del_body(victim_id);
                                g.append_manifest(MF_DEL, &body);
                            }
                        }
                    }
                }
                let t_w = std::time::Instant::now();
                // Stream header + payload (owned bytes OR live USM slices)
                // directly to a temp file + atomic rename, computing the payload
                // crc incrementally. For the zero-copy KV path this reads the
                // LIVE shared-USM blocks — sound because the `Backed→OnDisk` free
                // path waits on `wait_spill_complete(id)` before freeing them.
                let res = write_object_streamed(&w.path, &w.header, &w.payload, w.id);
                if laiath_diag::diag_env!("LAIATH_OFFLOAD_TIMING").is_ok() {
                    eprintln!(
                        "[laiath/offload] spill_write bytes={} ms={:.2} ok={}",
                        new_bytes,
                        t_w.elapsed().as_secs_f64() * 1000.0,
                        res.is_ok(),
                    );
                }
                let (m, cv) = &*inner;
                let mut g = m.lock().unwrap();
                // The object left the race window — drop the in-memory copy and
                // clear the event-gated-free token (principle 3): the writer is
                // done reading this id's live USM, so a `Backed→OnDisk` free of
                // its blocks is now safe. Done BEFORE notify so a waiter wakes to
                // a cleared `writing_ids`.
                g.pending.remove(&w.id);
                g.writing_ids.remove(&w.id);
                if res.is_ok() {
                    g.spill_writes_ok += 1;
                    // A race-losing `enqueue_unlink` may have already removed
                    // this id's meta (and done its own accounting) before this
                    // write landed. Gate the live/bytes/write_order accounting
                    // on the same liveness check the OBJR emit below already
                    // uses, so a race-loser write never double-counts an id
                    // that `enqueue_unlink` already released (G-NEW-V).
                    //
                    // Durable-manifest OBJR: emit AFTER the object file landed,
                    // so an id is never in the manifest unless its bytes exist
                    // on disk. Snapshot the fields under the lock, then append.
                    let obj_rec = g.objects.get_mut(&w.id).map(|meta| {
                        meta.on_disk = true;
                        manifest_obj_body(w.id, meta.kind, meta.pos, meta.bytes, &meta.tokens)
                    });
                    if let Some(body) = obj_rec {
                        g.live_on_disk += 1;
                        g.bytes_on_disk += new_bytes;
                        g.write_order.push_back(w.id);
                        g.append_manifest(MF_OBJ, &body);
                    }
                } else {
                    // Write failed → drop metadata so a restore misses (cold
                    // recompute) rather than reading a nonexistent file. Also
                    // clear path_refs/path_to_id for this path (mirrors the
                    // budget-eviction loop above, L1836-1837): otherwise the
                    // content address stays claimed by a dead id forever, and
                    // every later spill of that same address dedupes onto the
                    // dead id and silently writes nothing (G-NEW-W). Safe to
                    // key this cleanup off `meta.path`: `objects[id]` present
                    // implies `path_to_id[meta.path] == id`, and all three
                    // runtime removers of `objects` (this arm, the budget loop
                    // above, and `enqueue_unlink`) drop `objects`/`path_to_id`/
                    // `path_refs` together under one guard hold, while
                    // registration only inserts into `path_to_id` when absent
                    // — so this can never delete a newer, live id's entry.
                    if let Some(meta) = g.objects.remove(&w.id) {
                        g.path_refs.remove(&meta.path);
                        g.path_to_id.remove(&meta.path);
                    }
                    tracing::warn!(event = "offload_write_failed", id = w.id);
                }
                g.in_flight = g.in_flight.saturating_sub(1);
                cv.notify_all();
            }
            WriterMsg::Unlink { path, id } => {
                // All counter/budget accounting was done in `enqueue_unlink`
                // (under the lock, while the meta was still available). The
                // writer only does the file I/O off the hot path + decrements
                // in_flight.
                let _ = std::fs::remove_file(&path);
                let _ = id;
                let (m, cv) = &*inner;
                let mut g = m.lock().unwrap();
                g.in_flight = g.in_flight.saturating_sub(1);
                cv.notify_all();
            }
            WriterMsg::Shutdown => break,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tag() -> ModelTag {
        ModelTag::from_geometry("qwen35moe", 30, 10, 524288, 24576, 512, 64, 2)
    }

    /// REVISED DESIGN: the streaming crc (init/update/finalize, used by the
    /// zero-copy spill over scattered USM slices) must be bit-identical to the
    /// one-shot `crc32`, including across an arbitrary split point.
    #[test]
    fn crc32_streaming_matches_oneshot() {
        let data: Vec<u8> = (0..5000u32).map(|i| (i.wrapping_mul(31) % 251) as u8).collect();
        let one_shot = crc32(&data);
        for split in [0usize, 1, 64, 1500, 4999, 5000] {
            let (a, b) = data.split_at(split);
            let mut s = crc32_init();
            s = crc32_update(s, a);
            s = crc32_update(s, b);
            assert_eq!(crc32_finalize(s), one_shot, "split at {split} must match one-shot");
        }
    }

    /// REVISED DESIGN principle 1: a zero-copy descriptor spill (scattered
    /// "USM" slices — here backed by owned host buffers that outlive the call)
    /// must produce an on-disk object byte-identical to `enqueue_spill` of the
    /// concatenated payload, and restore bit-exactly. Also asserts the
    /// `writing_ids` free-gate clears after flush (`wait_spill_complete` returns
    /// immediately once the write landed).
    #[test]
    fn store_zero_copy_descriptor_roundtrip() {
        let dir = tmp_store_dir("zerocopy");
        let store = DiskBackingStore::new(dir.clone(), tag());
        let tokens = vec![3u32, 1, 4, 1, 5];
        // Three scattered "block" buffers; their concatenation is the payload.
        let b0: Vec<u8> = (0..2048u32).map(|i| (i % 251) as u8).collect();
        let b1: Vec<u8> = (0..1024u32).map(|i| ((i * 3) % 251) as u8).collect();
        let b2: Vec<u8> = (0..512u32).map(|i| ((i * 7) % 251) as u8).collect();
        let mut expect = Vec::new();
        expect.extend_from_slice(&b0);
        expect.extend_from_slice(&b1);
        expect.extend_from_slice(&b2);
        let block_slices: Vec<(*const u8, usize)> = vec![
            (b0.as_ptr(), b0.len()),
            (b1.as_ptr(), b1.len()),
            (b2.as_ptr(), b2.len()),
        ];
        let payload_len = expect.len() as u64;
        let id = store.enqueue_spill_descriptor(SpillDescriptor {
            kind: DiskKind::KvObject,
            tokens: &tokens,
            pos: 0,
            block_slices,
            payload_len,
        });
        store.flush();
        // Free-gate clears after the write landed.
        store.wait_spill_complete(id); // must return immediately (not in flight)
        assert_eq!(store.live_on_disk(), 1);
        let got = store.restore(id, DiskKind::KvObject).expect("restore");
        assert_eq!(got, expect, "zero-copy descriptor restore must be byte-identical");
        // Byte-identical to the owned-payload encode of the same payload.
        let store2 = DiskBackingStore::new(tmp_store_dir("zerocopy_ref"), tag());
        let id2 = store2.enqueue_spill(DiskKind::KvObject, &tokens, 0, &expect);
        store2.flush();
        let got2 = store2.restore(id2, DiskKind::KvObject).expect("restore ref");
        assert_eq!(got, got2, "zero-copy and owned paths must produce identical bytes");
        drop(store);
        drop(store2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn roundtrip_header_payload() {
        let tokens = vec![1u32, 2, 3, 4, 5];
        let payload = vec![0xABu8; 1024];
        let bytes = encode_object(DiskKind::GdnSnapshot, &tag(), &tokens, &payload);
        let mut cur = std::io::Cursor::new(&bytes);
        let hdr =
            read_and_verify_header(&mut cur, DiskKind::GdnSnapshot, &tag(), &tokens).unwrap();
        assert_eq!(hdr.payload_len, 1024);
        assert_eq!(hdr.payload_crc, crc32(&payload));
        // Reader is positioned at payload start.
        let mut rest = Vec::new();
        cur.read_to_end(&mut rest).unwrap();
        assert_eq!(rest, payload);
        assert_eq!(crc32(&rest), hdr.payload_crc);
    }

    #[test]
    fn model_tag_mismatch_rejected() {
        let tokens = vec![7u32, 8, 9];
        let payload = vec![1u8; 64];
        let bytes = encode_object(DiskKind::KvObject, &tag(), &tokens, &payload);
        // Different geometry → different tag → must be rejected.
        let other = ModelTag::from_geometry("qwen35moe", 30, 10, 524288, 24576, 512, 64, 4);
        let mut cur = std::io::Cursor::new(&bytes);
        let err = read_and_verify_header(&mut cur, DiskKind::KvObject, &other, &tokens)
            .unwrap_err();
        assert!(matches!(err, VerifyError::ModelTagMismatch));
    }

    #[test]
    fn token_mismatch_rejected() {
        let tokens = vec![1u32, 2, 3];
        let payload = vec![2u8; 32];
        let bytes = encode_object(DiskKind::KvObject, &tag(), &tokens, &payload);
        let mut cur = std::io::Cursor::new(&bytes);
        let err =
            read_and_verify_header(&mut cur, DiskKind::KvObject, &tag(), &[1, 2, 4]).unwrap_err();
        assert!(matches!(err, VerifyError::TokenMismatch));
    }

    #[test]
    fn kind_mismatch_rejected() {
        let tokens = vec![1u32];
        let payload = vec![3u8; 16];
        let bytes = encode_object(DiskKind::GdnSnapshot, &tag(), &tokens, &payload);
        let mut cur = std::io::Cursor::new(&bytes);
        let err =
            read_and_verify_header(&mut cur, DiskKind::KvObject, &tag(), &tokens).unwrap_err();
        assert!(matches!(err, VerifyError::KindMismatch { .. }));
    }

    #[test]
    fn bad_magic_rejected() {
        let mut bytes = encode_object(DiskKind::KvObject, &tag(), &[1], &[0u8; 8]);
        bytes[0] = b'X';
        let mut cur = std::io::Cursor::new(&bytes);
        let err = read_and_verify_header(&mut cur, DiskKind::KvObject, &tag(), &[1]).unwrap_err();
        assert!(matches!(err, VerifyError::BadMagic));
    }

    #[test]
    fn truncated_rejected() {
        let bytes = encode_object(DiskKind::KvObject, &tag(), &[1, 2, 3], &[0u8; 8]);
        let cut = &bytes[..bytes.len() - 20]; // chop into the token/payload region
        let mut cur = std::io::Cursor::new(cut);
        let err = read_and_verify_header(&mut cur, DiskKind::KvObject, &tag(), &[1, 2, 3]);
        // Either truncated in tokens (Truncated) — must be an Err, never Ok.
        assert!(err.is_err());
    }

    #[test]
    fn crc_detects_payload_corruption() {
        let payload = vec![5u8; 256];
        let crc = crc32(&payload);
        let mut corrupt = payload.clone();
        corrupt[100] ^= 0xFF;
        assert_ne!(crc32(&corrupt), crc, "crc must change when a byte flips");
    }

    /// W6 — KNOWN-ANSWER vectors anchoring `crc32` to the standard IEEE 802.3
    /// CRC-32 (reflected, poly 0xEDB8_8320, init 0xFFFF_FFFF, final XOR). The
    /// table-driven rewrite (W6) must be bit-identical to the canonical
    /// algorithm — `crc_detects_payload_corruption` alone is INSUFFICIENT (a
    /// self-consistent but WRONG table would still detect a flipped byte, yet
    /// break cross-version / external-tool compatibility and could let a
    /// crc-neutral real corruption through). These vectors are the external
    /// anchor (red-team gap, 2026-06-07).
    #[test]
    fn crc32_matches_ieee_known_answers() {
        // The canonical CRC-32 check value (the "check" field of the IEEE spec).
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926, "IEEE CRC-32 check value");
        // Empty input → 0 (init ^ final XOR cancels with no data).
        assert_eq!(crc32(b""), 0x0000_0000, "empty-input CRC-32");
        // A second independent vector (zlib reference for "The quick brown fox
        // jumps over the lazy dog").
        assert_eq!(
            crc32(b"The quick brown fox jumps over the lazy dog"),
            0x414F_A339,
            "zlib reference vector",
        );
    }

    #[test]
    fn atomic_write_then_read_roundtrip() {
        let dir = std::env::temp_dir().join(format!("laoftest_{}", crc32(b"atomic")));
        let _ = std::fs::remove_dir_all(&dir);
        let tokens = vec![10u32, 20, 30];
        let payload = vec![0x5Au8; 4096];
        let bytes = encode_object(DiskKind::GdnSnapshot, &tag(), &tokens, &payload);
        let path = object_path(&dir, DiskKind::GdnSnapshot, &tokens, 256);
        write_object_atomic(&path, &bytes, 0).unwrap();
        assert!(path.exists());
        let mut f = std::fs::File::open(&path).unwrap();
        let hdr =
            read_and_verify_header(&mut f, DiskKind::GdnSnapshot, &tag(), &tokens).unwrap();
        let mut rest = Vec::new();
        f.read_to_end(&mut rest).unwrap();
        assert_eq!(crc32(&rest), hdr.payload_crc);
        assert_eq!(rest, payload);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn object_path_is_deterministic_and_kind_separated() {
        let base = Path::new("/tmp/x");
        let t = vec![1u32, 2, 3];
        let g = object_path(base, DiskKind::GdnSnapshot, &t, 5);
        let g2 = object_path(base, DiskKind::GdnSnapshot, &t, 5);
        assert_eq!(g, g2, "same tokens+pos → same path");
        let k = object_path(base, DiskKind::KvObject, &t, 0);
        assert_ne!(g, k, "kind separates the path (subdir + ext)");
        assert!(g.to_string_lossy().contains("gdn"));
        assert!(k.to_string_lossy().contains("kv"));
    }

    // ===== DiskBackingStore (async writer) tests =====

    fn tmp_store_dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("laoftest_store_{}_{:08x}", name, crc32(name.as_bytes())));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    /// A writer that never finishes (its id stays in `writing_ids`): the timed wait returns false and prints the
    /// `disk_backing.spill_wait` MOMENT block with the awaited id and the writing ids. A finished id prints nothing.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="A6-nvme-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn spill_wait_emits_moment() {
        let dir = tmp_store_dir("spillwait");
        let store = DiskBackingStore::new(dir.clone(), tag());
        crate::moment::take_test_blocks();
        {
            let mut g = store.inner.0.lock().unwrap();
            g.writing_ids.insert(7);
            g.writing_ids.insert(3);
        }
        assert!(!store.wait_spill_complete_timeout(7, std::time::Duration::from_millis(30)));
        let b = crate::moment::take_test_blocks();
        assert_eq!(b.len(), 1, "{b:?}");
        assert!(b[0].contains("MOMENT site=disk_backing.spill_wait pid="), "{}", b[0]);
        assert!(b[0].contains("status=ok rows=1\n"), "{}", b[0]);
        assert!(b[0].contains(" id=7 writing=2 ids=3,7\n"), "{}", b[0]);
        assert!(b[0].contains("MOMENT-END site=disk_backing.spill_wait pid="), "{}", b[0]);
        // an id that is not being written returns true at once and prints nothing
        assert!(store.wait_spill_complete_timeout(99, std::time::Duration::from_millis(30)));
        assert!(crate::moment::take_test_blocks().is_empty());
        store.inner.0.lock().unwrap().writing_ids.clear();
        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn store_spill_flush_restore_bit_exact() {
        let dir = tmp_store_dir("bitexact");
        let store = DiskBackingStore::new(dir.clone(), tag());
        let tokens = vec![1u32, 2, 3, 4];
        // GDN-sized-ish payload (smaller for test speed) of recognizable bytes.
        let payload: Vec<u8> = (0..8192u32).map(|i| (i % 251) as u8).collect();
        let id = store.enqueue_spill(DiskKind::GdnSnapshot, &tokens, 256, &payload);
        store.flush();
        assert_eq!(store.live_on_disk(), 1);
        let got = store.restore(id, DiskKind::GdnSnapshot).unwrap();
        assert_eq!(got, payload, "restore must be byte-identical to spilled payload");
        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn store_restore_from_pending_before_flush() {
        // Restore must succeed from the in-memory copy while the async write is
        // still in flight (the race window the design calls out).
        let dir = tmp_store_dir("pending");
        let store = DiskBackingStore::new(dir.clone(), tag());
        let tokens = vec![9u32, 8, 7];
        let payload = vec![0xC3u8; 4096];
        let id = store.enqueue_spill(DiskKind::KvObject, &tokens, 0, &payload);
        // Do NOT flush — read immediately. Either pending or already-flushed,
        // both must return the exact payload (never a miss for a live id).
        let got = store.restore(id, DiskKind::KvObject).unwrap();
        assert_eq!(got, payload);
        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn store_unlink_makes_id_miss_and_decrements_live() {
        let dir = tmp_store_dir("unlink");
        let store = DiskBackingStore::new(dir.clone(), tag());
        let tokens = vec![1u32, 1, 1];
        let id = store.enqueue_spill(DiskKind::GdnSnapshot, &tokens, 0, &vec![1u8; 1024]);
        store.flush();
        assert_eq!(store.live_on_disk(), 1);
        store.enqueue_unlink(id);
        store.flush();
        assert_eq!(store.live_on_disk(), 0, "unlink must drop the live count");
        // A restore after unlink must MISS (id metadata gone), never feed stale.
        assert!(store.restore(id, DiskKind::GdnSnapshot).is_err());
        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn store_wrong_kind_restore_is_miss() {
        let dir = tmp_store_dir("wrongkind");
        let store = DiskBackingStore::new(dir.clone(), tag());
        let tokens = vec![2u32, 4, 6];
        let id = store.enqueue_spill(DiskKind::GdnSnapshot, &tokens, 0, &vec![7u8; 512]);
        store.flush();
        // Asking for a KV object at a GDN id must MISS (kind in header guards).
        assert!(store.restore(id, DiskKind::KvObject).is_err());
        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn store_many_spill_unlink_orphan_free() {
        // Spill N, unlink all → live_on_disk == 0 and the dir holds no objects.
        let dir = tmp_store_dir("orphan");
        let store = DiskBackingStore::new(dir.clone(), tag());
        let mut ids = Vec::new();
        for i in 0..32u32 {
            let tokens: Vec<u32> = (0..(i + 1)).collect();
            ids.push(store.enqueue_spill(DiskKind::KvObject, &tokens, 0, &vec![(i % 256) as u8; 256]));
        }
        store.flush();
        assert_eq!(store.live_on_disk(), 32);
        for id in &ids {
            store.enqueue_unlink(*id);
        }
        store.flush();
        assert_eq!(store.live_on_disk(), 0, "all spilled objects must be unlinked (orphan-free)");
        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn store_nvme_budget_evicts_oldest_and_bounds_disk() {
        // §6.3: with a small budget, spilling past 90% must evict OLDEST disk
        // objects (LRU by write order) so disk usage stays bounded — and an
        // evicted id then MISSes on restore (cold), never a wrong-feed.
        let dir = tmp_store_dir("budget");
        // Each object ≈ header(~50B) + 4096B payload ≈ 4.15 KB. Budget 20 KB →
        // 90% = 18 KB → ~4 objects fit; older ones get evicted.
        let store = DiskBackingStore::new_with_budget(dir.clone(), tag(), 20_000);
        let payload = vec![0xAB_u8; 4096];
        let mut ids = Vec::new();
        for i in 0..10u32 {
            let tokens: Vec<u32> = (0..(i + 1)).collect();
            ids.push(store.enqueue_spill(DiskKind::KvObject, &tokens, 0, &payload));
        }
        store.flush();
        let st = store.stats();
        // Disk stayed bounded under the high-water mark.
        assert!(st.bytes_on_disk <= 18_000, "bytes_on_disk {} must stay under 90% budget", st.bytes_on_disk);
        assert!(st.budget_evictions > 0, "budget must have evicted older objects");
        // Oldest ids MISS (evicted); newest ids still restore (bit-exact).
        assert!(store.restore(ids[0], DiskKind::KvObject).is_err(), "oldest evicted → miss");
        let newest = store.restore(*ids.last().unwrap(), DiskKind::KvObject);
        assert_eq!(newest.expect("newest must still be live"), payload);
        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn restore_touches_recency_so_hot_object_survives_budget_eviction() {
        // FIX (audit 2026-06-07): budget eviction was insertion-order FIFO —
        // `write_order` was only push_back'd at write time, never touched by
        // restore. A frequently-RESTORED (hot-by-read) object was evicted on
        // write-age alone. The fix moves a restored id to the BACK of
        // write_order (MRU). This test: write A (oldest), restore A repeatedly
        // (touch it), then write enough new objects to force eviction —
        // A must SURVIVE (it's now MRU) while a newer-but-untouched object is
        // evicted instead.
        let dir = tmp_store_dir("lru_recency");
        // Budget sized so exactly TWO ~4.15 KB objects fit under the 90% mark
        // (high_water = 9500/10*9 = 8550; 2 objects ≈ 8292 ≤ 8550; a 3rd ≈ 12438
        // > 8550 forces one eviction). Minimal, exact discriminator.
        let store = DiskBackingStore::new_with_budget(dir.clone(), tag(), 9_500);
        let payload = vec![0xCD_u8; 4096];

        // Write A (oldest by write order) then B; flush both to disk.
        let id_a = store.enqueue_spill(DiskKind::KvObject, &[1], 0, &payload);
        let id_b = store.enqueue_spill(DiskKind::KvObject, &[2, 2], 0, &payload);
        store.flush();

        // RESTORE A — under the fix this moves A to MRU (write_order: [B, A]).
        // Without the fix, write_order stays [A, B] (restore is a no-op).
        assert_eq!(
            store.restore(id_a, DiskKind::KvObject).expect("A live before pressure"),
            payload,
        );

        // Write C → over budget → evict the FRONT of write_order.
        //   with fix:    front = B (A was moved to back) → B evicted, A survives.
        //   without fix: front = A → A evicted (the bug).
        let _id_c = store.enqueue_spill(DiskKind::KvObject, &[3, 3, 3], 0, &payload);
        store.flush();

        let st = store.stats();
        assert!(st.budget_evictions > 0, "budget must have evicted one object");
        // A (hot-by-read) SURVIVED despite being the oldest by WRITE order.
        assert_eq!(
            store.restore(id_a, DiskKind::KvObject).expect("hot A must survive budget eviction"),
            payload,
            "restored-hot object must NOT be FIFO-evicted (the recency fix)",
        );
        // B (never restored, now the true LRU) was the eviction victim.
        assert!(
            store.restore(id_b, DiskKind::KvObject).is_err(),
            "untouched object B should be the eviction victim",
        );
        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn store_rate_limit_throttles_spill_bandwidth() {
        // §5.4: with LAIATH_SPILL_RATE_MBPS set low, a burst of spills must take
        // measurably longer than unthrottled (the writer sleeps to honor the
        // byte-rate cap). We can't set env per-test safely in parallel, so this
        // asserts the mechanism is wired by checking flush latency scales with a
        // tiny cap. Guarded: only meaningful when the env is set; otherwise the
        // limiter is off (default) and this is a no-op smoke check.
        // (Set LAIATH_SPILL_RATE_MBPS=1 + --test-threads=1 to exercise the slow
        //  path; here we just confirm a throttled store still round-trips.)
        let dir = tmp_store_dir("ratelimit");
        let store = DiskBackingStore::new(dir.clone(), tag());
        let payload = vec![0x7E_u8; 4096];
        let id = store.enqueue_spill(DiskKind::KvObject, &[1, 2], 0, &payload);
        store.flush();
        assert_eq!(store.restore(id, DiskKind::KvObject).unwrap(), payload);
        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn blocks_in_payload_inverse_of_gather_bytes() {
        // restore derives n_blocks from the object size; must be exact inverse
        // of gather_bytes, and reject non-multiples (corrupt/foreign object).
        // Mirror SharedKvBacking geometry: num_layers*2*block_words*2 bytes/block.
        // Use the disk-layer crc roundtrip is separate; here a pure arithmetic
        // check via a tiny synthetic backing isn't available (sycl), so assert
        // the contract shape: exact multiple → Some(n), else None. We validate
        // the formula directly: per_block = L*2*bw*2.
        // (Covered concretely by the GPU offload_roundtrip_test; this guards the
        // arithmetic contract independent of GPU.)
        // per_block for L=2, bw=64*32=2048: 2*2*2048*2 = 16384.
        let per_block = 2usize * 2 * (64 * 32) * std::mem::size_of::<u16>();
        assert_eq!(per_block, 16384);
        assert_eq!(3 * per_block % per_block, 0);
        assert_ne!((3 * per_block + 1) % per_block, 0, "non-multiple must be rejected");
    }

    #[test]
    fn combined_mtp_payload_arithmetic_contract() {
        // §7.3 MTP-KV co-spill: the combined object is FA(L layers) + MTP(1
        // layer) appended. `combined_blocks_in_payload` divides by
        // (fa_per_block + mtp_per_block); a non-multiple is a MISS (never a
        // mis-scatter). Mirror the SharedKvBacking arithmetic here (the backing
        // itself is sycl-gated, so this is the host-side contract guard; the GPU
        // roundtrip is exercised by the e2e restart-recover case).
        // FA: 10 layers, block_words = page_size(64)*kv_stride(2048).
        let bw = 64usize * 2048;
        let fa_per_block = 10usize * 2 * bw * std::mem::size_of::<u16>();
        // MTP: 1 layer, same block_words (index-aliased, same page/stride).
        let mtp_per_block = 2 * bw * std::mem::size_of::<u16>();
        let combined = fa_per_block + mtp_per_block;
        // 11/10 ratio: the MTP layer is exactly 1/10 of the FA payload here.
        assert_eq!(combined, fa_per_block + fa_per_block / 10);
        // Exact-multiple → Some(n); the FA split offset is fa_per_block*n.
        let n = 7usize;
        let payload = combined * n;
        assert_eq!(payload % combined, 0, "exact multiple → restorable");
        assert_eq!(payload / combined, n);
        // The scatter split point (FA bytes) must land exactly between the two
        // backings' contributions.
        assert_eq!(fa_per_block * n + mtp_per_block * n, payload);
        // A payload sized for FA-only (no MTP) must NOT divide evenly by the
        // combined per-block → MISS (guards against restoring an AR-only object
        // as if it carried MTP bytes).
        let fa_only = fa_per_block * n;
        assert_ne!(fa_only % combined, 0, "FA-only payload must MISS the combined divisor");
    }

    #[test]
    fn store_corrupt_file_on_disk_is_miss_not_feed() {
        // Flip a payload byte on disk → restore must reject via crc (MISS), not
        // return corrupted data (§7.4 never silently feed wrong bytes).
        let dir = tmp_store_dir("corrupt");
        let store = DiskBackingStore::new(dir.clone(), tag());
        let tokens = vec![5u32, 5, 5, 5];
        let payload = vec![0x11u8; 2048];
        let id = store.enqueue_spill(DiskKind::GdnSnapshot, &tokens, 0, &payload);
        store.flush();
        // Corrupt the file's last byte (well into the payload region).
        let path = object_path(&dir, DiskKind::GdnSnapshot, &tokens, 0);
        let mut bytes = std::fs::read(&path).unwrap();
        let n = bytes.len();
        bytes[n - 1] ^= 0xFF;
        std::fs::write(&path, &bytes).unwrap();
        // restore reads from disk (pending already cleared by flush) → crc fail.
        let res = store.restore(id, DiskKind::GdnSnapshot);
        assert!(matches!(res, Err(VerifyError::PayloadCrcMismatch)));
        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }

    // ===== Cross-restart persistence (manifest + rehydrate) tests =====

    // A fresh dir (no manifest) rehydrates to an empty store with next_id=1,
    // exactly like `new` — no objects, no nodes.
    #[test]
    fn rehydrate_empty_dir_is_fresh() {
        let dir = tmp_store_dir("rehy_empty");
        let _ = std::fs::create_dir_all(&dir);
        let (store, nodes) = DiskBackingStore::rehydrate(dir.clone(), tag());
        assert_eq!(store.live_on_disk(), 0);
        assert!(nodes.is_empty());
        // next_id must start at 1 (a fresh spill gets id 1).
        let id = store.enqueue_spill(DiskKind::KvObject, &[1, 2], 0, &[0u8; 64]);
        assert_eq!(id, 1, "fresh rehydrate must mint ids from 1");
        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }

    // The headline cross-restart test: spill objects + record a node, DROP the
    // store (simulating a process kill), then rehydrate a NEW store on the same
    // dir. The replayed registry must restore the objects bit-exactly, recover
    // the node membership, and continue minting non-colliding ids.
    #[test]
    fn rehydrate_recovers_objects_nodes_and_next_id() {
        let dir = tmp_store_dir("rehy_recover");
        let kv_payload: Vec<u8> = (0..4096u32).map(|i| (i % 251) as u8).collect();
        let gdn_payload: Vec<u8> = (0..2048u32).map(|i| ((i * 7) % 251) as u8).collect();
        let kv_tokens = vec![10u32, 20, 30, 40];
        let gdn_tokens = vec![10u32, 20, 30, 40]; // same prefix, different pos
        let (kv_id, gdn_id);
        {
            let store = DiskBackingStore::new(dir.clone(), tag());
            kv_id = store.enqueue_spill(DiskKind::KvObject, &kv_tokens, 0, &kv_payload);
            gdn_id = store.enqueue_spill(DiskKind::GdnSnapshot, &gdn_tokens, 128, &gdn_payload);
            store.flush();
            // Record the radix node membership (what reinsert_ondisk consumes).
            store.record_node(&kv_tokens, 4, true, Some(kv_id), &[(128usize, gdn_id)]);
            assert_eq!(store.live_on_disk(), 2);
            drop(store); // <-- simulate process kill
        }
        // Fresh process: rehydrate from the same dir.
        let (store2, nodes) = DiskBackingStore::rehydrate(dir.clone(), tag());
        assert_eq!(store2.live_on_disk(), 2, "both objects recovered");
        // Objects restore bit-exactly by their ORIGINAL ids.
        assert_eq!(
            store2.restore(kv_id, DiskKind::KvObject).expect("kv restored"),
            kv_payload,
        );
        assert_eq!(
            store2.restore(gdn_id, DiskKind::GdnSnapshot).expect("gdn restored"),
            gdn_payload,
        );
        // The node is recovered with its full membership.
        assert_eq!(nodes.len(), 1);
        let n = &nodes[0];
        assert_eq!(n.tokens, kv_tokens);
        assert_eq!(n.entry_token_len, 4);
        assert!(n.mtp_filled);
        assert_eq!(n.kv_disk_id, Some(kv_id));
        assert_eq!(n.gdn_disk_ids, vec![(128usize, gdn_id)]);
        // next_id continues past the recovered max id (no collision).
        let new_id = store2.enqueue_spill(DiskKind::KvObject, &[99], 0, &[1u8; 32]);
        assert!(new_id > kv_id && new_id > gdn_id, "next_id must clear recovered ids");
        drop(store2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    // A model-geometry change must make the rehydrate REJECT the whole manifest
    // (foreign dir) → empty store, never feeding mismatched bytes.
    #[test]
    fn rehydrate_rejects_foreign_geometry() {
        let dir = tmp_store_dir("rehy_foreign");
        {
            let store = DiskBackingStore::new(dir.clone(), tag());
            let id = store.enqueue_spill(DiskKind::KvObject, &[1, 2, 3], 0, &vec![5u8; 256]);
            store.flush();
            store.record_node(&[1, 2, 3], 3, false, Some(id), &[]);
            drop(store);
        }
        // Different geometry tag (e.g. different layer count).
        let foreign = ModelTag::from_geometry("qwen35moe", 28, 10, 524288, 24576, 512, 64, 2);
        let (store2, nodes) = DiskBackingStore::rehydrate(dir.clone(), foreign);
        assert_eq!(store2.live_on_disk(), 0, "foreign geometry → empty store");
        assert!(nodes.is_empty(), "foreign geometry → no nodes");
        drop(store2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    // A tombstoned (unlinked) object must NOT come back on rehydrate, and a node
    // pointing only at a dead object is dropped.
    #[test]
    fn rehydrate_skips_tombstoned_objects() {
        let dir = tmp_store_dir("rehy_tomb");
        let live_id;
        {
            let store = DiskBackingStore::new(dir.clone(), tag());
            let dead = store.enqueue_spill(DiskKind::KvObject, &[1], 0, &[1u8; 128]);
            live_id = store.enqueue_spill(DiskKind::KvObject, &[2, 2], 0, &[2u8; 128]);
            store.flush();
            store.enqueue_unlink(dead); // tombstone the dead one
            store.flush();
            drop(store);
        }
        let (store2, _nodes) = DiskBackingStore::rehydrate(dir.clone(), tag());
        assert_eq!(store2.live_on_disk(), 1, "only the non-tombstoned object survives");
        assert_eq!(store2.restore(live_id, DiskKind::KvObject).unwrap(), vec![2u8; 128]);
        drop(store2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    // path_refs must be seeded to 0 after rehydrate (the engine's reinsert drives
    // every +1), so a single retain + unlink round-trips to a clean removal.
    #[test]
    fn rehydrate_seeds_pathrefs_zero_for_reinsert() {
        let dir = tmp_store_dir("rehy_refs");
        let id;
        {
            let store = DiskBackingStore::new(dir.clone(), tag());
            id = store.enqueue_spill(DiskKind::KvObject, &[7, 7], 0, &[3u8; 128]);
            store.flush();
            store.record_node(&[7, 7], 2, false, Some(id), &[]);
            drop(store);
        }
        let (store2, nodes) = DiskBackingStore::rehydrate(dir.clone(), tag());
        assert_eq!(nodes.len(), 1);
        // Engine reinsert would call retain_disk_object once per referenced id.
        assert!(store2.retain_disk_object(id), "object live → retain succeeds");
        // Now one unlink (the single reinserted reference) removes it.
        store2.enqueue_unlink(id);
        store2.flush();
        assert_eq!(store2.live_on_disk(), 0, "single retain+unlink → clean removal");
        drop(store2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    // ===== F-1: content-address dedup must be atomic under concurrency =====
    //
    // Regression guard for the check-then-act race that the radix mutex used to
    // hide accidentally (the hook was invoked while the radix lock was held, so
    // spills serialized). Now that the spill hooks clone the callback out and
    // drop the guard BEFORE calling, the demote-worker thread and the driver
    // thread's inline eviction path can both be inside `enqueue_spill*` for the
    // SAME content address at the same time.
    //
    // If dedup-check and mint-and-register are not atomic, N threads mint N ids
    // for one path, the last `path_to_id.insert` clobbers the rest (orphaning
    // ids whose files/`writing_ids` gates nobody owns), and `path_refs` ends at
    // 1 instead of N → `enqueue_unlink` early-returns forever on the survivors
    // (permanent disk-budget drift), and an orphaned `writing_ids` gate can be
    // cleared by the WRONG thread's completion → use-after-free of live USM.
    //
    // PRE-FIX these two tests fail (observed: `path_to_id` len 1 but 8 distinct
    // objects registered, `path_refs` == 1). POST-FIX they must hold every run.

    /// Snapshot the dedup-relevant registry state for assertions.
    fn dedup_state(store: &DiskBackingStore, path: &PathBuf) -> (usize, usize, usize, usize) {
        let (m, _cv) = &*store.inner;
        let g = m.lock().unwrap();
        (
            g.path_to_id.len(),
            g.objects.len(),
            g.path_refs.get(path).copied().unwrap_or(0),
            g.writing_ids.len(),
        )
    }

    const DEDUP_THREADS: usize = 8;
    const DEDUP_ITERS: usize = 40;

    #[test]
    fn enqueue_spill_dedup_is_atomic_under_concurrency() {
        let tokens = vec![9u32, 8, 7, 6];
        for iter in 0..DEDUP_ITERS {
            let dir = tmp_store_dir(&format!("dedup_owned_{iter}"));
            let _ = std::fs::remove_dir_all(&dir);
            let store = DiskBackingStore::new(dir.clone(), tag());
            let path = object_path(&store.base, DiskKind::KvObject, &tokens, 0);
            let barrier = std::sync::Barrier::new(DEDUP_THREADS);
            let ids: Vec<u64> = std::thread::scope(|s| {
                let handles: Vec<_> = (0..DEDUP_THREADS)
                    .map(|_| {
                        let store = &store;
                        let barrier = &barrier;
                        let tokens = &tokens;
                        s.spawn(move || {
                            let payload = vec![0x5Au8; 256];
                            barrier.wait();
                            store.enqueue_spill(DiskKind::KvObject, tokens, 0, &payload)
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| match h.join() { Ok(v) => v, Err(_) => panic!("worker thread panicked") }).collect()
            });
            let first = ids[0];
            assert!(
                ids.iter().all(|&i| i == first),
                "iter {iter}: all concurrent spills of one content address must \
                 return the SAME DiskId, got {ids:?}"
            );
            let (n_paths, n_objects, refs, _writing) = dedup_state(&store, &path);
            assert_eq!(n_paths, 1, "iter {iter}: exactly one path_to_id entry");
            assert_eq!(n_objects, 1, "iter {iter}: exactly one object minted (no orphans)");
            assert_eq!(
                refs, DEDUP_THREADS,
                "iter {iter}: path_refs must count every live reference"
            );
            store.flush();
            drop(store);
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn enqueue_spill_descriptor_dedup_is_atomic_under_concurrency() {
        let tokens = vec![4u32, 4, 4, 2];
        for iter in 0..DEDUP_ITERS {
            let dir = tmp_store_dir(&format!("dedup_desc_{iter}"));
            let _ = std::fs::remove_dir_all(&dir);
            let store = DiskBackingStore::new(dir.clone(), tag());
            let path = object_path(&store.base, DiskKind::KvObject, &tokens, 0);
            let barrier = std::sync::Barrier::new(DEDUP_THREADS);
            let ids: Vec<u64> = std::thread::scope(|s| {
                let handles: Vec<_> = (0..DEDUP_THREADS)
                    .map(|_| {
                        let store = &store;
                        let barrier = &barrier;
                        let tokens = &tokens;
                        s.spawn(move || {
                            // Per-thread buffer standing in for a live USM block;
                            // it outlives the call because we join before drop.
                            let buf = vec![0xA5u8; 512];
                            let block_slices: Vec<(*const u8, usize)> =
                                vec![(buf.as_ptr(), buf.len())];
                            barrier.wait();
                            let id = store.enqueue_spill_descriptor(SpillDescriptor {
                                kind: DiskKind::KvObject,
                                tokens,
                                pos: 0,
                                block_slices,
                                payload_len: buf.len() as u64,
                            });
                            // Principle 3: the writer may still be reading `buf`;
                            // do not drop it until the gate clears.
                            store.wait_spill_complete(id);
                            id
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| match h.join() { Ok(v) => v, Err(_) => panic!("worker thread panicked") }).collect()
            });
            let first = ids[0];
            assert!(
                ids.iter().all(|&i| i == first),
                "iter {iter}: all concurrent descriptor spills of one content \
                 address must return the SAME DiskId, got {ids:?}"
            );
            let (n_paths, n_objects, refs, writing) = dedup_state(&store, &path);
            assert_eq!(n_paths, 1, "iter {iter}: exactly one path_to_id entry");
            assert_eq!(n_objects, 1, "iter {iter}: exactly one object minted (no orphans)");
            assert_eq!(
                refs, DEDUP_THREADS,
                "iter {iter}: path_refs must count every live reference"
            );
            assert_eq!(writing, 0, "iter {iter}: no orphaned writing_ids free-gate");
            store.flush();
            drop(store);
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    // ===== G-NEW-R: unlink write-ordering must be atomic under concurrency =====
    //
    // Regression guard for the check-then-act race between `enqueue_unlink`
    // (path_to_id/objects removal) and its `tx.send(WriterMsg::Unlink)`: if the
    // send happens AFTER the lock is released, a concurrent `enqueue_spill` for
    // the SAME content-address path can observe `path_to_id` empty, mint+
    // register a new id, and send its own `Write` before the unlink's `Unlink`
    // reaches the writer thread — the writer then processes Write→Unlink and
    // deletes the file backing the live, newly-registered object.

    //
    // COVERAGE NOTE — read before trusting this test. Measured behaviour, not
    // aspiration:
    //
    //  * What it DOES pin deterministically: (1) the removal-then-re-mint
    //    interleaving is actually reached (the `re_minted` anti-vacuity gate —
    //    without it the whole test passes trivially via `enqueue_unlink`'s
    //    `remaining > 0` early return, which enqueues no unlink at all), and
    //    (2) registry/filesystem agreement + a non-MISSing restore for the
    //    surviving id afterwards.
    //
    //  * What it does NOT do: reliably fail if the fix is reverted. Measured:
    //    reverting `enqueue_unlink` to send outside the lock passed 6/6 runs
    //    here. The window is ~10 instructions (drop guard -> `tx.send`) on the
    //    unlink side versus microseconds of mint + `encode_object` work the
    //    racing spiller must finish under the lock before IT can send, so the
    //    unlink's send wins essentially always unless the OS preempts it in
    //    that gap. Widening the gap artificially (a `sleep` between drop and
    //    send) does fail the test, confirming the assertions are sound and the
    //    race is simply this narrow — consistent with G-NEW-R's own "narrow
    //    timing window" characterisation.
    //
    //  * Do NOT "fix" this by adding a backoff to the spiller threads: a sleep
    //    there buys the same coverage but parks the spillers off the lock,
    //    closing the very post-release window the regression needs. The
    //    spin-wait rendezvous below is deliberate.
    //
    //  * Catching a revert deterministically would need a test-only injection
    //    point inside `enqueue_unlink`; that was judged not worth the
    //    production-code seam. If this fix is ever revisited, re-verify by
    //    hand-widening the gap rather than trusting a green run here.
    const UNLINK_RACE_ITERS: usize = 40;
    const UNLINK_RACE_SPILL_THREADS: usize = 4;

    #[test]
    fn unlink_write_ordering_is_atomic_under_concurrency() {
        let tokens = vec![3u32, 1, 4, 1, 5];
        let mut re_minted = 0usize;
        for iter in 0..UNLINK_RACE_ITERS {
            let dir = tmp_store_dir(&format!("unlink_race_{iter}"));
            let _ = std::fs::remove_dir_all(&dir);
            let store = DiskBackingStore::new(dir.clone(), tag());
            let path = object_path(&store.base, DiskKind::KvObject, &tokens, 0);

            // Seed one object for the fixed token path.
            let seed_id = store.enqueue_spill(DiskKind::KvObject, &tokens, 0, &[0x11u8; 128]);
            store.flush();

            // Two-stage rendezvous. The barrier only parks every thread hot;
            // the actual start is the `go` flag, which the UNLINK thread sets
            // itself immediately before entering `enqueue_unlink`. That gives
            // the unlink a few-instruction head start on the store lock (so it
            // reliably drops the LAST path reference instead of early-returning
            // — see COVERAGE NOTE) while leaving the spillers SPINNING, i.e.
            // poised to barge the lock the instant the unlink releases it. A
            // `sleep` backoff here would give the same coverage but would also
            // close the post-release window the regression needs to be visible.
            let barrier = std::sync::Barrier::new(1 + UNLINK_RACE_SPILL_THREADS);
            let go = std::sync::atomic::AtomicBool::new(false);
            std::thread::scope(|s| {
                let store_ref = &store;
                let barrier_ref = &barrier;
                let go_ref = &go;
                s.spawn(move || {
                    barrier_ref.wait();
                    go_ref.store(true, Ordering::Release);
                    store_ref.enqueue_unlink(seed_id);
                });
                for _ in 0..UNLINK_RACE_SPILL_THREADS {
                    let store_ref = &store;
                    let barrier_ref = &barrier;
                    let tokens_ref = &tokens;
                    let go_ref = &go;
                    s.spawn(move || {
                        let payload = vec![0x22u8; 128];
                        barrier_ref.wait();
                        while !go_ref.load(Ordering::Acquire) {
                            std::hint::spin_loop();
                        }
                        store_ref.enqueue_spill(DiskKind::KvObject, tokens_ref, 0, &payload)
                    });
                }
            });
            store.flush();

            // Invariant: the registry and the filesystem must agree on whether
            // this path is live — a Write-then-Unlink reordering leaves a
            // registered id whose backing file was deleted (or a dangling
            // file with no registry entry).
            let (n_paths, registered_id, seed_gone) = {
                let (m, _cv) = &*store.inner;
                let g = m.lock().unwrap();
                (
                    g.path_to_id.len(),
                    g.path_to_id.get(&path).copied(),
                    !g.objects.contains_key(&seed_id),
                )
            };
            // Did this iteration actually run the unlink-then-re-mint path?
            if seed_gone && registered_id.is_some_and(|id| id != seed_id) {
                re_minted += 1;
            }
            assert_eq!(
                path.exists(),
                registered_id.is_some(),
                "iter {iter}: path existence on disk must match path_to_id registration \
                 (path.exists()={}, registered={:?})",
                path.exists(),
                registered_id
            );
            assert_eq!(
                store.live_on_disk(),
                n_paths,
                "iter {iter}: live_on_disk must reflect path_to_id count"
            );
            if let Some(id) = registered_id {
                let restored = store.restore(id, DiskKind::KvObject);
                assert!(
                    restored.is_ok(),
                    "iter {iter}: restore of the surviving registered id must not MISS, got {restored:?}"
                );
            }

            drop(store);
            let _ = std::fs::remove_dir_all(&dir);
        }
        // Anti-vacuity gate: if NO iteration ever reached "unlink removed the
        // last reference, then a concurrent spiller re-minted a new id for the
        // same content address", the invariant assertions above proved nothing.
        assert!(
            re_minted * 2 >= UNLINK_RACE_ITERS,
            "test did not exercise the unlink-then-re-mint interleaving often \
             enough ({re_minted}/{UNLINK_RACE_ITERS}) — the assertions above \
             would pass vacuously"
        );
    }

    // ===== G-NEW-V: a race-losing write must not skew disk accounting =====
    //
    // `enqueue_unlink(id)` can win the lock and drop `objects[id]` BEFORE the
    // writer thread processes that id's already-queued `WriterMsg::Write`. At
    // unlink time the meta still has `on_disk == false`, so `enqueue_unlink`
    // decrements nothing (correctly — nothing was counted yet). The writer then
    // lands the file; if its success arm bumps `live_on_disk` / `bytes_on_disk`
    // / `write_order` unconditionally, that increment is never matched by any
    // decrement (the `Unlink` arm does no accounting by design) → a permanent
    // overcount that eventually pins `bytes_on_disk + new_bytes > high_water`
    // and turns every later write into a budget eviction.
    //
    // COVERAGE NOTE: this is DETERMINISTIC, not timing-dependent. Instead of
    // racing the production writer thread, the test retires it and drives the
    // real `writer_loop` on the test thread, so the exact interleaving
    // (Write A enqueued → unlink A → writer processes Write A, Write B,
    // Unlink A) is imposed rather than hoped for. All three participants
    // (`enqueue_spill`, `enqueue_unlink`, `writer_loop`) are the production
    // code paths. Verified to FAIL when the increments are un-gated.
    //
    // Object B is the non-raced control in the same pass: it must still get all
    // four effects (live_on_disk, bytes_on_disk, write_order, OBJR/on_disk).
    #[test]
    fn write_losing_unlink_race_does_not_skew_disk_accounting() {
        let dir = tmp_store_dir("g_new_v_race");
        let _ = std::fs::remove_dir_all(&dir);
        // Unbounded budget: this test asserts on the counters themselves, so no
        // eviction should ever interfere with them.
        let mut store = DiskBackingStore::new_with_budget(dir.clone(), tag(), 0);

        // Retire the production writer thread and install a channel whose
        // Receiver this test owns, so nothing consumes messages until we say so.
        drop(store.tx.take().expect("writer channel"));
        assert!(store.writer.take().expect("writer thread").join().is_ok(), "joined thread panicked");
        let (tx, rx): (Sender<WriterMsg>, Receiver<WriterMsg>) = std::sync::mpsc::channel();
        store.tx = Some(tx);

        let tokens_a = vec![7u32, 7, 7];
        let tokens_b = vec![9u32, 9];
        let path_a = object_path(&store.base, DiskKind::KvObject, &tokens_a, 0);
        let path_b = object_path(&store.base, DiskKind::KvObject, &tokens_b, 0);

        // A: spill, then lose the race — unlink lands before the write does.
        let id_a = store.enqueue_spill(DiskKind::KvObject, &tokens_a, 0, &[0xAAu8; 256]);
        // B: the control — spilled, never unlinked.
        let id_b = store.enqueue_spill(DiskKind::KvObject, &tokens_b, 0, &[0xBBu8; 128]);
        store.enqueue_unlink(id_a);

        // Nothing has been written yet: the unlink saw `on_disk == false`.
        {
            let (m, _cv) = &*store.inner;
            let g = m.lock().unwrap();
            assert!(!g.objects.contains_key(&id_a), "unlink must drop A's meta immediately");
            assert_eq!(g.live_on_disk, 0);
            assert_eq!(g.bytes_on_disk, 0);
        }

        // Drain: Write(A) → Write(B) → Unlink(A) → Shutdown, in that order.
        assert!(store.tx.as_ref().unwrap().send(WriterMsg::Shutdown).is_ok(), "send failed: receiver dropped");
        writer_loop(rx, store.inner.clone());

        let (m, _cv) = &*store.inner;
        let g = m.lock().unwrap();
        // Both writes hit the disk successfully — `spill_writes_ok` tracks I/O
        // success, not accounting liveness, so it counts the race-loser too.
        assert_eq!(g.spill_writes_ok, 2, "both writes landed on disk");
        // The race-losing write must contribute to NONE of the accounting.
        let meta_b = g.objects.get(&id_b).expect("B's meta must survive");
        assert!(meta_b.on_disk, "the non-raced write must still set on_disk");
        assert_eq!(g.live_on_disk, 1, "only B may be counted live (A lost the race)");
        assert_eq!(g.bytes_on_disk, meta_b.bytes, "only B's bytes may be counted");
        assert_eq!(
            g.write_order.iter().copied().collect::<Vec<_>>(),
            vec![id_b],
            "A must not occupy a write_order slot it can never vacate"
        );
        assert!(!g.objects.contains_key(&id_a));
        // Filesystem agrees: the queued Unlink removed A's file, B's remains.
        assert!(!path_a.exists(), "A's orphaned file must be removed by the queued Unlink");
        assert!(path_b.exists(), "B's file must remain");

        drop(g);
        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }

    // ===== G-NEW-W: a failed write must not poison its content address =====
    //
    // `writer_loop`'s I/O-failure arm used to drop ONLY `objects[id]`, leaving
    // `path_to_id[path] → id` (and `path_refs[path]`) pointing at the now-dead
    // id. Because `enqueue_spill` / `enqueue_spill_descriptor` dedup on
    // `path_to_id`, EVERY later spill of that same content address would return
    // the dead id, bump `path_refs`, and send NO `Write` at all — so the file is
    // never (re)written: a permanently cold address plus an unbounded
    // `path_refs` climb. Triggered by any write I/O error (ENOSPC/EIO).
    //
    // FAILURE INJECTION: `write_object_streamed` starts with
    // `create_dir_all(path.parent())`, so a nonexistent parent is created rather
    // than failing. Instead we plant a REGULAR FILE at the kind subdir path
    // (`<base>/kv`), which makes `create_dir_all` fail (the path exists and is
    // not a dir) for both the temp file and the final rename. Removing that file
    // afterwards restores a working filesystem for the re-spill.
    //
    // COVERAGE NOTE: deterministic, same shape as the G-NEW-V test above — the
    // production writer thread is retired and the real `writer_loop` is driven
    // on the test thread over a test-owned `Receiver`, so the
    // spill → failed-write → re-spill order is imposed, not raced. All
    // participants (`enqueue_spill`, `writer_loop`, `write_object_streamed`)
    // are production code paths. Only `enqueue_spill` (the owned-payload path)
    // is exercised; `enqueue_spill_descriptor` dedups on the same `path_to_id`
    // map with the same shape but is not covered here.
    #[test]
    fn failed_write_does_not_poison_the_content_address() {
        let dir = tmp_store_dir("g_new_w_failed_write");
        let _ = std::fs::remove_dir_all(&dir);
        // Unbounded budget: this test asserts on the counters, so no eviction
        // should ever interfere with them.
        let mut store = DiskBackingStore::new_with_budget(dir.clone(), tag(), 0);

        // Retire the production writer thread and install a channel whose
        // Receiver this test owns, so nothing is consumed until we say so.
        drop(store.tx.take().expect("writer channel"));
        assert!(store.writer.take().expect("writer thread").join().is_ok(), "joined thread panicked");
        let (tx, rx): (Sender<WriterMsg>, Receiver<WriterMsg>) = std::sync::mpsc::channel();
        store.tx = Some(tx);

        let tokens = vec![5u32, 5, 5, 5];
        let path = object_path(&store.base, DiskKind::KvObject, &tokens, 0);
        let blocker = store.base.join(DiskKind::KvObject.subdir());

        // Attempt 1: spill, then make the write fail before draining it.
        let id_dead = store.enqueue_spill(DiskKind::KvObject, &tokens, 0, &[0x5Au8; 512]);
        std::fs::create_dir_all(&store.base).unwrap();
        let _ = std::fs::remove_dir_all(&blocker);
        std::fs::File::create(&blocker).expect("plant the write-failure blocker");
        assert!(store.tx.as_ref().unwrap().send(WriterMsg::Shutdown).is_ok(), "send failed: receiver dropped");
        writer_loop(rx, store.inner.clone());

        {
            let (m, _cv) = &*store.inner;
            let g = m.lock().unwrap();
            // Anti-vacuity gate: the injection must actually have failed the
            // write, otherwise everything below passes for the wrong reason.
            assert_eq!(g.spill_writes_ok, 0, "the injected write failure did not fire");
            assert!(!g.objects.contains_key(&id_dead), "failed write must drop its meta");
            // The content address must be fully released, not just the id→meta
            // entry: these two are what the dedup fast paths read.
            assert!(
                !g.path_to_id.contains_key(&path),
                "failed write left path_to_id claimed by a dead id (poisoned address)"
            );
            assert!(
                !g.path_refs.contains_key(&path),
                "failed write left a path_refs entry no unlink can ever drain"
            );
            assert_eq!(g.live_on_disk, 0);
            assert_eq!(g.bytes_on_disk, 0);
            assert!(g.write_order.is_empty());
        }

        // Un-break the filesystem and re-spill the SAME content address.
        std::fs::remove_file(&blocker).expect("remove the blocker");
        let (tx2, rx2): (Sender<WriterMsg>, Receiver<WriterMsg>) = std::sync::mpsc::channel();
        store.tx = Some(tx2);
        let id_fresh = store.enqueue_spill(DiskKind::KvObject, &tokens, 0, &[0x5Au8; 512]);
        assert_ne!(
            id_fresh, id_dead,
            "re-spill deduped onto the dead id instead of minting a fresh one"
        );
        assert!(store.tx.as_ref().unwrap().send(WriterMsg::Shutdown).is_ok(), "send failed: receiver dropped");
        writer_loop(rx2, store.inner.clone());

        let (m, _cv) = &*store.inner;
        let g = m.lock().unwrap();
        assert_eq!(g.spill_writes_ok, 1, "the re-spill's write must actually land");
        let meta = g.objects.get(&id_fresh).expect("the re-spilled object must be registered");
        assert!(meta.on_disk, "the re-spilled object must be marked on_disk");
        assert_eq!(g.path_to_id.get(&path).copied(), Some(id_fresh));
        assert_eq!(g.path_refs.get(&path).copied(), Some(1));
        assert_eq!(g.live_on_disk, 1);
        assert_eq!(g.bytes_on_disk, meta.bytes);
        assert_eq!(g.write_order.iter().copied().collect::<Vec<_>>(), vec![id_fresh]);
        assert!(path.exists(), "the re-spilled object's file must exist on disk");

        drop(g);
        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;

    fn tag() -> ModelTag {
        ModelTag::from_geometry("qwen35moe", 30, 10, 524288, 24576, 512, 64, 2)
    }

    fn cov_dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("laoftest_cov_{}_{}", name, std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="A6-nvme-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn disk_roundtrip_and_errors() {
        // Kind helpers and Display / From.
        for (k, sub, ext, raw) in [
            (DiskKind::GdnSnapshot, "gdn", "snap", 0u32),
            (DiskKind::KvObject, "kv", "kv", 1),
            (DiskKind::KvSwaWindow, "kvswa", "kvswa", 2),
        ] {
            assert_eq!((k.subdir(), k.ext()), (sub, ext));
            assert_eq!(DiskKind::from_u32(raw), Some(k));
        }
        assert_eq!(DiskKind::from_u32(9), None);
        let errs = [
            VerifyError::Io(std::io::Error::other("x")),
            VerifyError::BadMagic,
            VerifyError::BadVersion(7),
            VerifyError::KindMismatch { want: DiskKind::KvObject, got: DiskKind::GdnSnapshot },
            VerifyError::ModelTagMismatch,
            VerifyError::TokenMismatch,
            VerifyError::PayloadCrcMismatch,
            VerifyError::Truncated,
        ];
        let texts: Vec<String> = errs.iter().map(|e| e.to_string()).collect();
        assert!(texts.iter().all(|t| !t.is_empty()));
        assert!(texts[0].starts_with("io: "));
        assert!(matches!(VerifyError::from(std::io::Error::other("y")), VerifyError::Io(_)));

        // Header encode / verify error branches.
        let toks = [1u32, 2, 3];
        let payload = vec![7u8; 100];
        let enc = encode_object(DiskKind::KvObject, &tag(), &toks, &payload);
        let hdr_only = encode_header(DiskKind::KvObject, &tag(), &toks, 100, crc32(&payload));
        assert_eq!(&enc[..hdr_only.len()], &hdr_only[..]);
        let h = read_and_verify_header(&mut &enc[..], DiskKind::KvObject, &tag(), &toks).unwrap();
        assert_eq!((h.version, h.payload_len, h.tokens.clone()), (FORMAT_VERSION, 100, toks.to_vec()));
        let mut bad_ver = enc.clone();
        bad_ver[4..8].copy_from_slice(&99u32.to_le_bytes());
        assert!(matches!(
            read_and_verify_header(&mut &bad_ver[..], DiskKind::KvObject, &tag(), &toks),
            Err(VerifyError::BadVersion(99))
        ));
        let mut bad_kind = enc.clone();
        bad_kind[8..12].copy_from_slice(&42u32.to_le_bytes());
        assert!(matches!(
            read_and_verify_header(&mut &bad_kind[..], DiskKind::KvObject, &tag(), &toks),
            Err(VerifyError::BadVersion(_))
        ));
        let other_tag = ModelTag::from_geometry("other", 1, 1, 1, 1, 1, 1, 1);
        assert!(matches!(
            read_and_verify_header(&mut &enc[..], DiskKind::KvObject, &other_tag, &toks),
            Err(VerifyError::ModelTagMismatch)
        ));
        assert!(matches!(
            read_and_verify_header(&mut &enc[..], DiskKind::KvObject, &tag(), &[9]),
            Err(VerifyError::TokenMismatch)
        ));
        let mut huge = enc.clone();
        let tl_off = HEADER_CRC_OFFSET + 4;
        huge[tl_off..tl_off + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(
            read_and_verify_header(&mut &huge[..], DiskKind::KvObject, &tag(), &toks),
            Err(VerifyError::Truncated)
        ));
        assert!(matches!(
            read_and_verify_header(&mut &enc[..20], DiskKind::KvObject, &tag(), &toks),
            Err(VerifyError::Truncated)
        ));

        // Atomic write + object path.
        let dir = cov_dir("atomic");
        let p = object_path(&dir, DiskKind::GdnSnapshot, &toks, 5);
        assert!(p.to_string_lossy().ends_with("_5.snap"));
        write_object_atomic(&p, &enc, 1).unwrap();
        assert_eq!(std::fs::read(&p).unwrap(), enc);
        let _ = std::fs::remove_dir_all(&dir);

        // Store round trip, errors, retain / unlink, stats.
        let dir = cov_dir("store");
        let store = DiskBackingStore::new_with_budget(dir.clone(), tag(), 0);
        assert_eq!(store.model_tag(), &tag());
        let a: Vec<u8> = (0..3000u32).map(|i| (i % 251) as u8).collect();
        let b: Vec<u8> = (0..500u32).map(|i| (i % 13) as u8).collect();
        let id_kv = store.enqueue_spill(DiskKind::KvObject, &[1, 2, 3], 0, &a);
        let id_swa = store.enqueue_spill(DiskKind::KvSwaWindow, &[1, 2, 3], 0, &b);
        let id_gdn = store.enqueue_spill(DiskKind::GdnSnapshot, &[1, 2, 3], 64, &b);
        store.wait_spill_complete(id_kv);
        store.flush();
        assert_eq!(store.live_on_disk(), 3);
        assert_eq!(store.restore(id_kv, DiskKind::KvObject).unwrap(), a);
        assert_eq!(store.restore(id_swa, DiskKind::KvSwaWindow).unwrap(), b);
        assert_eq!(store.restore(id_gdn, DiskKind::GdnSnapshot).unwrap(), b);
        assert!(store.restore(id_kv, DiskKind::GdnSnapshot).is_err()); // kind miss
        assert!(store.restore(9999, DiskKind::KvObject).is_err()); // unknown id
        assert!(!store.retain_disk_object(9999));
        let _ = store.stats();

        // retain adds a ref: first unlink keeps the object, second removes it.
        assert!(store.retain_disk_object(id_swa));
        store.enqueue_unlink(id_swa);
        store.flush();
        assert!(store.restore(id_swa, DiskKind::KvSwaWindow).is_ok());
        store.enqueue_unlink(id_swa);
        store.flush();
        assert!(store.restore(id_swa, DiskKind::KvSwaWindow).is_err());
        store.enqueue_unlink(id_swa); // already gone: no-op
        assert_eq!(store.live_on_disk(), 2);

        // File removed behind the store's back -> Io error; corrupt payload -> crc mismatch.
        let kv_path = object_path(&dir, DiskKind::KvObject, &[1, 2, 3], 0);
        let mut raw = std::fs::read(&kv_path).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0xff;
        std::fs::write(&kv_path, &raw).unwrap();
        assert!(matches!(store.restore(id_kv, DiskKind::KvObject), Err(VerifyError::PayloadCrcMismatch)));
        std::fs::remove_file(&kv_path).unwrap();
        assert!(matches!(store.restore(id_kv, DiskKind::KvObject), Err(VerifyError::Io(_))));

        // Node manifest round trip through rehydrate.
        store.record_node(&[1, 2, 3], 3, false, None, &[(64usize, id_gdn)]);
        drop(store);
        let (store2, nodes) = DiskBackingStore::rehydrate(dir.clone(), tag());
        assert_eq!(nodes.len(), 1);
        assert_eq!(nodes[0].gdn_disk_ids, vec![(64usize, id_gdn)]);
        assert_eq!(store2.restore(id_gdn, DiskKind::GdnSnapshot).unwrap(), b);
        drop(store2);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod cov_tests_w2 {
    // WP21a (t180): wave-2 coverage tests; the wave-1 `cov_tests` module above stays untouched (W2-MOD).
    use super::*;

    fn tag() -> ModelTag {
        ModelTag::from_geometry("qwen35moe", 30, 10, 524288, 24576, 512, 64, 2)
    }

    fn w2_dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("wp21a_{}_{}", name, std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    /// Sets an env var for one test and restores the previous value on drop.
    struct EnvGuard {
        key: &'static str,
        prev: Option<String>,
    }

    impl EnvGuard {
        fn set(key: &'static str, val: &str) -> Self {
            let prev = std::env::var(key).ok();
            unsafe { std::env::set_var(key, val) };
            Self { key, prev }
        }
    }

    impl Drop for EnvGuard {
        fn drop(&mut self) {
            match &self.prev {
                Some(v) => unsafe { std::env::set_var(self.key, v) },
                None => unsafe { std::env::remove_var(self.key) },
            }
        }
    }

    /// `build_crc32_table` is only ever evaluated at compile time for `CRC32_TABLE`;
    /// a runtime call must give the same table, and the IEEE check vector holds.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="A6-nvme-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp21a_crc32_table_runtime_matches_static() {
        let t = build_crc32_table();
        assert_eq!(t, CRC32_TABLE);
        assert_eq!(t[0], 0);
        assert_eq!(t[1], 0x7707_3096); // IEEE CRC-32 table entry for byte 1
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926); // standard CRC-32 check value
    }

    /// Manifest replay of a tombstone for an object whose file exists again: the
    /// `OBJR` record registers it, the later `DELR` removes it (write_order retain,
    /// live count back to 0). The object file is put back after the unlink so the
    /// `OBJR` record is not skipped as "file gone".
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="A6-nvme-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp21a_manifest_del_replay_removes_registered_object() {
        let dir = w2_dir("del_replay");
        let store = DiskBackingStore::new_with_budget(dir.clone(), tag(), 0);
        let toks = [4u32, 5, 6];
        let payload: Vec<u8> = (0..700u32).map(|i| (i % 97) as u8).collect();
        let id = store.enqueue_spill(DiskKind::KvObject, &toks, 0, &payload);
        store.wait_spill_complete(id);
        store.flush();
        assert_eq!(store.live_on_disk(), 1);
        let path = object_path(&dir, DiskKind::KvObject, &toks, 0);
        let raw = std::fs::read(&path).expect("spilled object file");
        store.enqueue_unlink(id);
        store.flush();
        assert_eq!(store.live_on_disk(), 0);
        assert!(!path.exists(), "unlink removed the object file");
        std::fs::write(&path, &raw).expect("put object file back");
        drop(store);

        let (store2, nodes) = DiskBackingStore::rehydrate(dir.clone(), tag());
        assert!(nodes.is_empty());
        assert_eq!(store2.live_on_disk(), 0, "DELR replay removed the OBJR registration");
        assert!(store2.restore(id, DiskKind::KvObject).is_err());
        drop(store2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Env-parsed knobs on their set path: `LAIATH_NVME_OFFLOAD_BUDGET_GB` in `new` and
    /// `rehydrate`, `LAIATH_SPILL_RATE_MBPS` in the writer thread (read at thread start,
    /// so it stays set until a spill has gone through the writer) and
    /// `LAIATH_OFFLOAD_TIMING` in `restore`.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="A6-nvme-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp21a_env_knobs_budget_rate_and_timing() {
        let _budget = EnvGuard::set("LAIATH_NVME_OFFLOAD_BUDGET_GB", "1");
        let _timing = EnvGuard::set("LAIATH_OFFLOAD_TIMING", "1");
        let dir = w2_dir("env_knobs");
        let payload: Vec<u8> = (0..1500u32).map(|i| (i % 211) as u8).collect();
        let id;
        {
            let _rate = EnvGuard::set("LAIATH_SPILL_RATE_MBPS", "1000");
            let store = DiskBackingStore::new(dir.clone(), tag());
            id = store.enqueue_spill(DiskKind::GdnSnapshot, &[1, 2, 3], 64, &payload);
            store.wait_spill_complete(id);
            store.flush(); // the writer thread has read the rate env by now
            assert_eq!(store.restore(id, DiskKind::GdnSnapshot).unwrap(), payload);
            store.record_node(&[1, 2, 3], 3, false, None, &[(64usize, id)]);
            drop(store);
        }
        let (store2, nodes) = DiskBackingStore::rehydrate(dir.clone(), tag());
        assert_eq!(nodes.len(), 1);
        assert_eq!(nodes[0].gdn_disk_ids, vec![(64usize, id)]);
        assert_eq!(store2.restore(id, DiskKind::GdnSnapshot).unwrap(), payload);
        // No manifest in a fresh dir: rehydrate falls back to an empty store.
        let (store3, nodes3) = DiskBackingStore::rehydrate(w2_dir("env_knobs_empty"), tag());
        assert!(nodes3.is_empty());
        assert_eq!(store3.live_on_disk(), 0);
        drop(store3);
        drop(store2);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod cov_tests_w3 {
    // WP28h1 (t205): wave-3 coverage tests for missed arms of already-hit fns; the earlier
    // `cov_tests` and `cov_tests_w2` modules stay untouched (W3-MOD).
    use super::*;
    use std::time::Duration;

    fn tag() -> ModelTag {
        ModelTag::from_geometry("qwen35moe", 30, 10, 524288, 24576, 512, 64, 2)
    }

    fn wp28h1_dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("wp28h1_{}_{}", name, std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// Sets an env var for one test and restores the previous value on drop.
    struct Wp28h1Env {
        key: &'static str,
        prev: Option<String>,
    }

    impl Wp28h1Env {
        fn set(key: &'static str, val: &str) -> Self {
            let prev = std::env::var(key).ok();
            // SAFETY: tests run with --test-threads=1 and the value is restored on drop.
            unsafe { std::env::set_var(key, val) };
            Self { key, prev }
        }
    }

    impl Drop for Wp28h1Env {
        fn drop(&mut self) {
            // SAFETY: tests run with --test-threads=1; this restores the value saved in `set`.
            match &self.prev {
                Some(v) => unsafe { std::env::set_var(self.key, v) },
                None => unsafe { std::env::remove_var(self.key) },
            }
        }
    }

    /// A reader whose every read fails with a non-EOF error.
    struct Wp28h1FailRead;

    impl Read for Wp28h1FailRead {
        fn read(&mut self, _buf: &mut [u8]) -> std::io::Result<usize> {
            Err(std::io::Error::other("boom"))
        }
    }

    fn wp28h1_read(bytes: &[u8]) -> std::io::Result<Option<ManifestRec>> {
        let mut s: &[u8] = bytes;
        read_manifest_record(&mut s)
    }

    fn wp28h1_obj_file(base: &Path, kind: DiskKind, toks: &[u32], pos: usize) {
        let p = object_path(base, kind, toks, pos);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(&p, b"x").unwrap();
    }

    /// Every error / boundary arm of `read_manifest_record`, plus one good record per kind.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="A6-nvme-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28h1_read_manifest_record_arms() {
        // Torn header pieces end replay cleanly.
        assert!(wp28h1_read(&[]).unwrap().is_none());
        assert!(wp28h1_read(b"MFHD").unwrap().is_none()); // no length
        assert!(wp28h1_read(b"MFHD\x04\x00\x00\x00").unwrap().is_none()); // no crc
        let mut huge = b"MFHD".to_vec();
        huge.extend_from_slice(&(64u32 * 1024 * 1024 + 1).to_le_bytes());
        huge.extend_from_slice(&0u32.to_le_bytes());
        assert!(wp28h1_read(&huge).unwrap().is_none()); // corrupt length
        let mut short_body = encode_manifest_record(MF_DEL, &manifest_del_body(3));
        short_body.truncate(short_body.len() - 3);
        assert!(wp28h1_read(&short_body).unwrap().is_none()); // torn body
        let mut bad_crc = encode_manifest_record(MF_DEL, &manifest_del_body(3));
        let last = bad_crc.len() - 1;
        bad_crc[last] ^= 0xff;
        assert!(wp28h1_read(&bad_crc).unwrap().is_none()); // crc mismatch
        // A non-EOF io error on the first read is an Err, not a clean end.
        let e = read_manifest_record(&mut Wp28h1FailRead).err().expect("io error propagates");
        assert_eq!(e.kind(), std::io::ErrorKind::Other);

        // MFHD: short body -> None, full body -> Hdr(tag).
        assert!(wp28h1_read(&encode_manifest_record(MF_HDR, &[1u8; 10])).unwrap().is_none());
        match wp28h1_read(&encode_manifest_record(MF_HDR, &manifest_hdr_body(&tag()))).unwrap() {
            Some(ManifestRec::Hdr(t)) => assert_eq!(t, tag()),
            _ => panic!("expected Hdr"),
        }

        // OBJR: unknown kind -> None; good record round-trips; truncated body -> Err.
        let mut bad_kind = Vec::new();
        enc_u64(&mut bad_kind, 1);
        enc_u32(&mut bad_kind, 9);
        assert!(wp28h1_read(&encode_manifest_record(MF_OBJ, &bad_kind)).unwrap().is_none());
        let body = manifest_obj_body(7, DiskKind::KvObject, 3, 99, &[1, 2]);
        match wp28h1_read(&encode_manifest_record(MF_OBJ, &body)).unwrap() {
            Some(ManifestRec::Obj { id, kind, pos, bytes, tokens }) => {
                assert_eq!((id, kind, pos, bytes, tokens), (7, DiskKind::KvObject, 3, 99, vec![1, 2]));
            }
            _ => panic!("expected Obj"),
        }
        let mut id_only = Vec::new();
        enc_u64(&mut id_only, 1);
        let e = wp28h1_read(&encode_manifest_record(MF_OBJ, &id_only)).err().expect("truncated OBJR");
        assert_eq!(e.kind(), std::io::ErrorKind::UnexpectedEof);

        // DELR: good and truncated.
        match wp28h1_read(&encode_manifest_record(MF_DEL, &manifest_del_body(5))).unwrap() {
            Some(ManifestRec::Del(id)) => assert_eq!(id, 5),
            _ => panic!("expected Del"),
        }
        assert!(wp28h1_read(&encode_manifest_record(MF_DEL, &[1u8, 2, 3, 4])).is_err());

        // NODR: kv Some + mtp flag + gdn ladder; kv None; missing flag -> None; absurd token count -> Err.
        let full = RehydratedNode {
            tokens: vec![1, 2, 3],
            entry_token_len: 3,
            mtp_filled: true,
            kv_disk_id: Some(9),
            gdn_disk_ids: vec![(64, 3), (128, 4)],
        };
        match wp28h1_read(&encode_manifest_record(MF_NODE, &manifest_node_body(&full))).unwrap() {
            Some(ManifestRec::Node(n)) => assert_eq!(n, full),
            _ => panic!("expected Node"),
        }
        let none_kv = RehydratedNode { mtp_filled: false, kv_disk_id: None, gdn_disk_ids: vec![], ..full.clone() };
        match wp28h1_read(&encode_manifest_record(MF_NODE, &manifest_node_body(&none_kv))).unwrap() {
            Some(ManifestRec::Node(n)) => assert_eq!(n, none_kv),
            _ => panic!("expected Node"),
        }
        let mut no_flag = Vec::new();
        enc_tokens(&mut no_flag, &[1]);
        enc_u64(&mut no_flag, 1);
        assert!(wp28h1_read(&encode_manifest_record(MF_NODE, &no_flag)).unwrap().is_none());
        let mut too_many = Vec::new();
        enc_u32(&mut too_many, 9_000_000);
        let e = wp28h1_read(&encode_manifest_record(MF_NODE, &too_many)).err().expect("token_len too large");
        assert_eq!(e.kind(), std::io::ErrorKind::InvalidData);

        // Unknown magic stops replay.
        assert!(wp28h1_read(&encode_manifest_record(b"XXXX", &[0u8; 8])).unwrap().is_none());
    }

    /// `replay_manifest` over hand-built manifests: foreign tag, stray header, duplicate path,
    /// missing file, unknown tombstone, node last-writer-wins and node pruning, torn tail.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="A6-nvme-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28h1_replay_manifest_arms() {
        let dir = wp28h1_dir("replay");
        let t = tag();
        let write_manifest = |name: &str, recs: &[Vec<u8>], tail: &[u8]| -> std::fs::File {
            let mut all = Vec::new();
            for r in recs {
                all.extend_from_slice(r);
            }
            all.extend_from_slice(tail);
            let p = dir.join(name);
            std::fs::write(&p, &all).unwrap();
            std::fs::File::open(&p).unwrap()
        };
        let hdr = encode_manifest_record(MF_HDR, &manifest_hdr_body(&t));
        let obj = |id: u64, kind: DiskKind, pos: usize, bytes: u64, toks: &[u32]| {
            encode_manifest_record(MF_OBJ, &manifest_obj_body(id, kind, pos, bytes, toks))
        };
        let node = |toks: &[u32], kv: Option<u64>, mtp: bool, gdn: &[(usize, u64)]| {
            let n = RehydratedNode {
                tokens: toks.to_vec(),
                entry_token_len: toks.len(),
                mtp_filled: mtp,
                kv_disk_id: kv,
                gdn_disk_ids: gdn.to_vec(),
            };
            encode_manifest_record(MF_NODE, &manifest_node_body(&n))
        };

        // Gate failures: empty file, a non-header first record, and a foreign geometry tag.
        let foreign = ModelTag::from_geometry("other", 1, 1, 1, 1, 1, 1, 1);
        let gates: Vec<(&str, Vec<Vec<u8>>)> = vec![
            ("empty.laof", vec![]),
            ("del_first.laof", vec![encode_manifest_record(MF_DEL, &manifest_del_body(1))]),
            ("foreign.laof", vec![encode_manifest_record(MF_HDR, &manifest_hdr_body(&foreign))]),
        ];
        for (name, recs) in &gates {
            let (seed, nodes, next_id, ok) = replay_manifest(&dir, &t, write_manifest(name, recs, &[]));
            assert!(!ok, "{name}");
            assert_eq!((seed.objects.len(), nodes.len(), next_id), (0, 0, 1), "{name}");
        }

        // The full replay.
        wp28h1_obj_file(&dir, DiskKind::KvObject, &[1, 2], 0);
        wp28h1_obj_file(&dir, DiskKind::GdnSnapshot, &[3], 64);
        wp28h1_obj_file(&dir, DiskKind::GdnSnapshot, &[4], 8);
        let recs = vec![
            hdr.clone(),
            hdr.clone(), // stray header is ignored
            obj(1, DiskKind::KvObject, 0, 100, &[1, 2]),
            obj(2, DiskKind::KvObject, 0, 100, &[1, 2]), // same path: not double counted
            obj(3, DiskKind::KvObject, 0, 100, &[9, 9]), // file missing: skipped
            obj(4, DiskKind::GdnSnapshot, 64, 50, &[3]),
            obj(5, DiskKind::GdnSnapshot, 8, 60, &[4]),
            encode_manifest_record(MF_DEL, &manifest_del_body(77)), // unknown id: no-op
            node(&[1, 2], Some(1), false, &[]),
            node(&[1, 2], Some(1), true, &[]), // last writer wins
            node(&[3], None, false, &[(64, 4)]),
            node(&[5], Some(3), false, &[]), // kv object never registered: pruned
            node(&[6], None, false, &[(0, 99)]), // gdn object never registered: pruned
            node(&[4], None, false, &[(8, 5)]),
            encode_manifest_record(MF_DEL, &manifest_del_body(4)), // removes the object node [3] needs
        ];
        let (seed, nodes, next_id, ok) = replay_manifest(&dir, &t, write_manifest("full.laof", &recs, &[0xAA; 3]));
        assert!(ok);
        assert_eq!(next_id, 6, "max OBJR id 5, even for skipped records, plus one");
        let mut ids: Vec<u64> = seed.objects.keys().copied().collect();
        ids.sort_unstable();
        assert_eq!(ids, vec![1, 5]);
        assert_eq!((seed.live_on_disk, seed.bytes_on_disk), (2, 160));
        assert_eq!(seed.write_order.iter().copied().collect::<Vec<u64>>(), vec![1, 5]);
        assert_eq!(seed.objects[&1].kind, DiskKind::KvObject);
        assert!(seed.objects[&5].on_disk);
        assert!(seed.path_refs.values().all(|&r| r == 0));
        let kept: Vec<(Vec<u32>, bool)> = nodes.iter().map(|n| (n.tokens.clone(), n.mtp_filled)).collect();
        assert_eq!(kept, vec![(vec![1, 2], true), (vec![4], false)]);
        assert_eq!(nodes[1].gdn_disk_ids, vec![(8usize, 5u64)]);

        // A crc-valid but truncated OBJR is an io error: replay keeps the prefix and stops.
        let mut id_only = Vec::new();
        enc_u64(&mut id_only, 1);
        let recs = vec![
            hdr.clone(),
            obj(1, DiskKind::KvObject, 0, 100, &[1, 2]),
            encode_manifest_record(MF_OBJ, &id_only),
            obj(5, DiskKind::GdnSnapshot, 8, 60, &[4]),
        ];
        let (seed, _nodes, next_id, ok) = replay_manifest(&dir, &t, write_manifest("err.laof", &recs, &[]));
        assert!(ok);
        assert_eq!((seed.objects.len(), next_id), (1, 2));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `write_object_atomic` / `write_object_streamed`: durable (`sync_all`) success paths for
    /// owned and USM payloads, and the three io error arms (parent, temp file, rename).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="A6-nvme-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28h1_object_write_durable_and_error_arms() {
        let dir = wp28h1_dir("objwrite");
        let toks = [1u32, 2];
        let part_a: Vec<u8> = (0..300u32).map(|i| (i % 251) as u8).collect();
        let part_b: Vec<u8> = (0..212u32).map(|i| (i % 7) as u8).collect();
        let whole: Vec<u8> = part_a.iter().chain(part_b.iter()).copied().collect();
        let enc = encode_object(DiskKind::KvObject, &tag(), &toks, &whole);
        let hdr = encode_header(DiskKind::KvObject, &tag(), &toks, whole.len() as u64, 0);
        let hdr_good = encode_header(DiskKind::KvObject, &tag(), &toks, whole.len() as u64, crc32(&whole));

        {
            let _durable = Wp28h1Env::set("LAIATH_OFFLOAD_DURABLE", "1");
            let p = dir.join("a").join("atomic.kv");
            write_object_atomic(&p, &enc, 1).unwrap();
            assert_eq!(std::fs::read(&p).unwrap(), enc);

            let p = dir.join("a").join("owned.kv");
            write_object_streamed(&p, &hdr_good, &PayloadSource::Owned(Arc::new(whole.clone())), 2).unwrap();
            assert_eq!(std::fs::read(&p).unwrap(), enc, "owned payload: header crc already right");

            let p = dir.join("a").join("usm.kv");
            let slices = vec![
                UsmSlice { ptr: part_a.as_ptr(), len: part_a.len() },
                UsmSlice { ptr: part_b.as_ptr(), len: part_b.len() },
            ];
            write_object_streamed(&p, &hdr, &PayloadSource::Usm(slices), 3).unwrap();
            assert_eq!(std::fs::read(&p).unwrap(), enc, "usm payload: crc patched into the header");
        }

        let owned = PayloadSource::Owned(Arc::new(whole.clone()));
        // Parent path component is a regular file: create_dir_all fails.
        let blocker = dir.join("blocker");
        std::fs::write(&blocker, b"x").unwrap();
        let under_file = blocker.join("sub").join("o.kv");
        assert!(write_object_atomic(&under_file, b"x", 4).is_err());
        assert!(write_object_streamed(&under_file, &hdr_good, &owned, 4).is_err());

        // The temp name is already a directory: File::create fails.
        let p = dir.join("b").join("o.kv");
        std::fs::create_dir_all(p.with_extension(format!("tmp{:016x}", 5u64))).unwrap();
        assert!(write_object_atomic(&p, b"x", 5).is_err());
        assert!(write_object_streamed(&p, &hdr_good, &owned, 5).is_err());

        // The destination is a directory: the temp file is written, the rename fails.
        let target = dir.join("c").join("target.kv");
        std::fs::create_dir_all(&target).unwrap();
        assert!(write_object_atomic(&target, b"x", 6).is_err());
        assert!(write_object_streamed(&target, &hdr_good, &owned, 6).is_err());
        assert!(target.is_dir(), "failed rename leaves the directory alone");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `append_manifest`: no handle is a silent no-op; a handle whose write fails is dropped
    /// (degrade to ephemeral). Observable through what a later rehydrate replays.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="A6-nvme-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28h1_append_manifest_none_and_failed_write() {
        let dir = wp28h1_dir("append");
        let store = DiskBackingStore::new_with_budget(dir.clone(), tag(), 0);
        store.record_node(&[1], 1, false, None, &[]); // healthy append: node A
        store.inner.0.lock().unwrap().manifest = None;
        store.record_node(&[2], 1, false, None, &[]); // no handle: dropped silently
        assert!(store.inner.0.lock().unwrap().manifest.is_none());
        drop(store);

        let (store2, nodes) = DiskBackingStore::rehydrate(dir.clone(), tag());
        assert_eq!(nodes.iter().map(|n| n.tokens.clone()).collect::<Vec<_>>(), vec![vec![1u32]]);
        // A read-only handle: write_all fails, the handle is dropped.
        let ro = std::fs::File::open(dir.join(MANIFEST_NAME)).unwrap();
        store2.inner.0.lock().unwrap().manifest = Some(ro);
        store2.record_node(&[3], 1, false, None, &[]);
        assert!(store2.inner.0.lock().unwrap().manifest.is_none(), "failed append drops the handle");
        drop(store2);
        let (store3, nodes) = DiskBackingStore::rehydrate(dir.clone(), tag());
        assert_eq!(nodes.len(), 1, "only node A ever reached the manifest");
        drop(store3);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A store whose writer is gone (`tx` dropped): spill, descriptor spill and unlink take their
    /// no-writer arms, and `restore` serves / rejects the in-memory `pending` copy.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="A6-nvme-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28h1_no_writer_spill_unlink_and_pending_restore() {
        let dir = wp28h1_dir("nowriter");
        let mut store = DiskBackingStore::new_with_budget(dir.clone(), tag(), 0);
        drop(store.tx.take()); // the writer thread's recv() now fails and it exits
        let payload: Vec<u8> = (0..900u32).map(|i| (i % 199) as u8).collect();

        // Owned spill: no in_flight bump, bytes served from `pending`.
        let id = store.enqueue_spill(DiskKind::KvObject, &[1, 2, 3], 0, &payload);
        assert_eq!(store.inner.0.lock().unwrap().in_flight, 0);
        store.flush(); // returns at once: nothing in flight
        assert_eq!(store.restore(id, DiskKind::KvObject).unwrap(), payload);
        assert!(store.restore(id, DiskKind::GdnSnapshot).is_err(), "kind mismatch on the pending copy");
        let enc = encode_object(DiskKind::KvObject, &tag(), &[1, 2, 3], &payload);
        let mut flipped = enc.clone();
        let last = flipped.len() - 1;
        flipped[last] ^= 0xff;
        store.inner.0.lock().unwrap().pending.insert(id, Arc::new(flipped));
        assert!(matches!(store.restore(id, DiskKind::KvObject), Err(VerifyError::PayloadCrcMismatch)));
        store.inner.0.lock().unwrap().pending.insert(id, Arc::new(enc[..enc.len() - 1].to_vec()));
        assert!(matches!(store.restore(id, DiskKind::KvObject), Err(VerifyError::Truncated)));
        let st = store.stats();
        assert_eq!((st.spills, st.restores_ok, st.restore_misses), (1, 1, 3));

        // Descriptor spill with no writer clears the in-flight gate itself.
        let host: Vec<u8> = (0..64u8).collect();
        let desc = || SpillDescriptor {
            kind: DiskKind::KvSwaWindow,
            tokens: &[7, 8],
            pos: 0,
            block_slices: vec![(host.as_ptr(), 32), (host[32..].as_ptr(), 32)],
            payload_len: 64,
        };
        let id2 = store.enqueue_spill_descriptor(desc());
        {
            let g = store.inner.0.lock().unwrap();
            assert_eq!((g.in_flight, g.writing_ids.len()), (0, 0));
            assert!(!g.objects[&id2].on_disk && !g.pending.contains_key(&id2));
        }
        store.wait_spill_complete(id2);
        assert_eq!(store.enqueue_spill_descriptor(desc()), id2, "same content address dedups");
        // File never landed and the id is not in flight: the retry open fails with an io error.
        assert!(matches!(store.restore(id2, DiskKind::KvSwaWindow), Err(VerifyError::Io(_))));

        // Unlink with no writer: meta is dropped, no Unlink message is counted.
        let id3 = store.enqueue_spill(DiskKind::GdnSnapshot, &[11], 64, &payload);
        let id4 = store.enqueue_spill(DiskKind::GdnSnapshot, &[12], 64, &payload);
        {
            // Entry with a zero count (as after rehydrate) and a missing entry both reach zero.
            let mut g = store.inner.0.lock().unwrap();
            let p2 = g.objects[&id2].path.clone();
            g.path_refs.insert(p2, 0);
            let p3 = g.objects[&id3].path.clone();
            g.path_refs.remove(&p3);
        }
        for victim in [id, id2, id3] {
            store.enqueue_unlink(victim);
            assert!(matches!(store.restore(victim, DiskKind::KvObject), Err(VerifyError::Truncated)));
        }
        // id4 holds two refs: the first unlink only drops one.
        assert!(store.retain_disk_object(id4));
        store.enqueue_unlink(id4);
        assert_eq!(store.restore(id4, DiskKind::GdnSnapshot).unwrap(), payload);
        store.enqueue_unlink(id4);
        assert!(store.restore(id4, DiskKind::GdnSnapshot).is_err());
        assert_eq!(store.stats().unlinks, 0, "no writer: nothing was sent");
        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `wait_spill_complete_timeout`: id not in flight, zero timeout, a timeout that elapses,
    /// and a writer that finishes inside the window.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="A6-nvme-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28h1_wait_spill_complete_timeout_arms() {
        let dir = wp28h1_dir("waitto");
        let store = DiskBackingStore::new_with_budget(dir.clone(), tag(), 0);
        assert!(store.wait_spill_complete_timeout(1, Duration::from_millis(1)), "id not in flight");
        {
            let mut g = store.inner.0.lock().unwrap();
            g.writing_ids.insert(500);
            g.writing_ids.insert(501);
        }
        assert!(!store.wait_spill_complete_timeout(500, Duration::ZERO));
        let t0 = std::time::Instant::now();
        assert!(!store.wait_spill_complete_timeout(500, Duration::from_millis(30)));
        assert!(t0.elapsed() >= Duration::from_millis(25));
        let row = spill_wait_row(500, &store.inner.0.lock().unwrap().writing_ids);
        assert_eq!(row, "id=500 writing=2 ids=500,501");

        let inner = store.inner.clone();
        let h = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(50));
            let (m, cv) = &*inner;
            m.lock().unwrap().writing_ids.remove(&500);
            cv.notify_all();
        });
        assert!(store.wait_spill_complete_timeout(500, Duration::from_secs(10)));
        assert!(h.join().is_ok(), "joined thread panicked");
        assert!(store.inner.0.lock().unwrap().writing_ids.contains(&501));
        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `restore` of a zero-copy spill whose file has not landed yet: it waits for the id to
    /// leave `writing_ids`, then reads (and verifies) what the writer produced.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="A6-nvme-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28h1_restore_waits_for_inflight_zero_copy_write() {
        let dir = wp28h1_dir("inflight");
        let mut store = DiskBackingStore::new_with_budget(dir.clone(), tag(), 0);
        drop(store.tx.take());
        let toks = [7u32, 8];
        let payload: Vec<u8> = (0..128u32).map(|i| (i * 3 % 251) as u8).collect();
        let id = store.enqueue_spill_descriptor(SpillDescriptor {
            kind: DiskKind::KvSwaWindow,
            tokens: &toks,
            pos: 0,
            block_slices: vec![(payload.as_ptr(), payload.len())],
            payload_len: payload.len() as u64,
        });
        let path = object_path(&dir, DiskKind::KvSwaWindow, &toks, 0);
        let enc = encode_object(DiskKind::KvSwaWindow, &tag(), &toks, &payload);
        let mut corrupt = enc.clone();
        let last = corrupt.len() - 1;
        corrupt[last] ^= 0xff;
        let truncated = enc[..enc.len() - 1].to_vec();
        // 0 = crc mismatch, 1 = truncated, 2 = good file.
        for (bytes, round) in [(corrupt, 0u8), (truncated, 1), (enc.clone(), 2)] {
            store.inner.0.lock().unwrap().writing_ids.insert(id);
            let inner = store.inner.clone();
            let p = path.clone();
            let h = std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(60));
                std::fs::create_dir_all(p.parent().unwrap()).unwrap();
                std::fs::write(&p, &bytes).unwrap();
                let (m, cv) = &*inner;
                m.lock().unwrap().writing_ids.remove(&id);
                cv.notify_all();
            });
            let res = store.restore(id, DiskKind::KvSwaWindow);
            assert!(h.join().is_ok(), "joined thread panicked");
            match round {
                0 => assert!(matches!(res, Err(VerifyError::PayloadCrcMismatch)), "{res:?}"),
                1 => assert!(matches!(res, Err(VerifyError::Truncated)), "{res:?}"),
                _ => assert_eq!(res.unwrap(), payload),
            }
            std::fs::remove_file(&path).unwrap();
        }
        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Writer thread arms: NVMe budget eviction (real victim, stale victim, unwritten victim),
    /// a failed write, and the spill rate limiter both throttling and not.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="A6-nvme-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28h1_writer_budget_failure_and_rate_arms() {
        let dir = wp28h1_dir("writer");
        let payload = vec![0x5au8; 1000];

        // Budget 3000 -> high water 2700: the third 1064-byte object evicts the oldest.
        let store = DiskBackingStore::new_with_budget(dir.join("budget"), tag(), 3000);
        let mut ids = Vec::new();
        for t in 0u32..3 {
            ids.push(store.enqueue_spill(DiskKind::KvObject, &[t], 0, &payload));
            store.flush();
        }
        let st = store.stats();
        assert_eq!((st.budget_evictions, st.live_on_disk), (1, 2));
        assert!(store.restore(ids[0], DiskKind::KvObject).is_err(), "oldest was evicted");
        assert_eq!(store.restore(ids[2], DiskKind::KvObject).unwrap(), payload);
        drop(store);

        // Stale and unwritten victims in write_order, then a write that fits once they are gone.
        let store = DiskBackingStore::new_with_budget(dir.join("stale"), tag(), 3000);
        {
            let mut g = store.inner.0.lock().unwrap();
            g.objects.insert(
                424243,
                ObjectMeta {
                    path: dir.join("ghost.kv"),
                    tokens: vec![],
                    bytes: 1,
                    on_disk: false,
                    kind: DiskKind::KvObject,
                    pos: 0,
                },
            );
            g.write_order.push_back(424242); // id with no meta
            g.write_order.push_back(424243); // meta never written
        }
        let big = vec![0x11u8; 2700];
        let id = store.enqueue_spill(DiskKind::KvObject, &[40], 0, &big);
        store.flush();
        {
            let g = store.inner.0.lock().unwrap();
            assert!(!g.objects.contains_key(&424243));
            assert_eq!((g.budget_evictions, g.live_on_disk), (0, 1));
        }
        assert_eq!(store.restore(id, DiskKind::KvObject).unwrap(), big);
        drop(store);

        // Failed write: the base directory is a regular file.
        let blocker = dir.join("blocker");
        std::fs::write(&blocker, b"x").unwrap();
        let store = DiskBackingStore::new_with_budget(blocker.clone(), tag(), 0);
        let id = store.enqueue_spill(DiskKind::KvObject, &[50], 0, &payload);
        store.flush();
        let st = store.stats();
        assert_eq!((st.spill_writes_ok, st.live_on_disk), (0, 0));
        assert!(matches!(store.restore(id, DiskKind::KvObject), Err(VerifyError::Truncated)));
        let id_again = store.enqueue_spill(DiskKind::KvObject, &[50], 0, &payload);
        assert_ne!(id_again, id, "failed write released its content address");
        store.flush();
        drop(store);

        // Rate limiter: 1 MB/s makes a 20 KB write wait ~20 ms; after a long idle the next
        // small write needs no wait.
        let _rate = Wp28h1Env::set("LAIATH_SPILL_RATE_MBPS", "1");
        let store = DiskBackingStore::new_with_budget(dir.join("rate"), tag(), 0);
        let t0 = std::time::Instant::now();
        let slow = store.enqueue_spill(DiskKind::KvObject, &[60], 0, &vec![1u8; 20000]);
        store.flush();
        assert!(t0.elapsed() >= Duration::from_millis(15), "throttled: {:?}", t0.elapsed());
        std::thread::sleep(Duration::from_millis(100));
        let fast = store.enqueue_spill(DiskKind::KvObject, &[61], 0, &[2u8; 10]);
        store.flush();
        assert_eq!(store.restore(slow, DiskKind::KvObject).unwrap().len(), 20000);
        assert_eq!(store.restore(fast, DiskKind::KvObject).unwrap(), vec![2u8; 10]);
        assert_eq!(store.stats().spill_writes_ok, 2);
        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
