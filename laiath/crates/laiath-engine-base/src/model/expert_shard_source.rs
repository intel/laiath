// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Shard-mmap expert source: the cold tier of the dGPU 3-tier expert offload for split GGUF models
//! (qwen4exp). Expert `e` of `blk.<l>.ffn_{gate,up,down}_exps.weight` is a contiguous byte range of the
//! owning shard (`tensor_byte_size / n_experts` bytes at `e * per_expert`); the source copies those ranges
//! out of the shard mmaps, so no full host copy of the model exists and no prepared SSD store is needed.
//! Design: LAIATH PR #1795 (task 11-10-qwen38-flash-next-iq2xs-s1-quality, plan.md) §6.2 C-TIER, WP8b.
//!
//! sycl-free. Counters stay the existing `TierCounters` (`ssd_reads` counts shard reads); this module
//! prints `SHARD-READ` only from its tests.

use std::fs::File;
use std::sync::Arc;

use anyhow::{ensure, Context};

use super::expert_tiers::TierIo;
use super::gguf::{GgufFile, TensorInfo};
use super::weight_util::tensor_byte_size;

/// Slot sizes are rounded up to this so every slot of a slab starts page-aligned.
pub const SLOT_ALIGN: usize = 4096;

const PLANES: [&str; 3] = ["gate", "up", "down"];

fn plane_info<'a>(gguf: &'a GgufFile, layer: usize, plane: &str) -> Option<&'a TensorInfo> {
    gguf.tensor_info(&format!("blk.{layer}.ffn_{plane}_exps.weight"))
}

/// Per-expert bytes of the three planes of `layer`, or `None` when the layer has no routed experts.
fn layer_plane_bytes(gguf: &GgufFile, layer: usize, n_experts: usize) -> Option<[usize; 3]> {
    let mut out = [0usize; 3];
    for (i, p) in PLANES.iter().enumerate() {
        out[i] = tensor_byte_size(plane_info(gguf, layer, p)?) / n_experts.max(1);
    }
    Some(out)
}

/// Slot size `S` for the tiered pool: max over layers of gate+up+down per-expert bytes, rounded up to
/// `SLOT_ALIGN`. 0 when the GGUF has no routed expert tensors. Needs only the parsed headers.
pub fn expert_slot_bytes(gguf: &GgufFile, n_layers: usize, n_experts: usize) -> usize {
    let max = (0..n_layers)
        .filter_map(|l| layer_plane_bytes(gguf, l, n_experts))
        .map(|p| p.iter().sum::<usize>())
        .max()
        .unwrap_or(0);
    max.div_ceil(SLOT_ALIGN) * SLOT_ALIGN
}

/// Max over layers of one layer's whole gate+up+down expert image (native GGUF bytes, all `n_experts`).
/// The prefill-arena capacity term of the tier budget for split GGUF models, whose expert dtypes the
/// SOA `exact_layer_capacity_bytes` table does not list. 0 when the GGUF has no routed expert tensors.
pub fn layer_image_bytes(gguf: &GgufFile, n_layers: usize) -> usize {
    (0..n_layers)
        .filter_map(|l| PLANES.iter().map(|p| plane_info(gguf, l, p).map(tensor_byte_size)).sum::<Option<usize>>())
        .max()
        .unwrap_or(0)
}

#[derive(Clone, Copy)]
struct PlaneLoc {
    shard: usize,
    /// Offset of expert 0 inside the shard's tensor-data section.
    base: usize,
    per_expert: usize,
    /// ggml dtype id of the plane tensor.
    dtype: u32,
}

/// Per-layer plane layout of one expert slot: ggml dtype id and per-expert bytes of gate, up, down
/// (laid out back to back by `read_expert`, native GGUF AOS bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShardLayout {
    pub dtypes: [u32; 3],
    pub lens: [usize; 3],
}

impl ShardLayout {
    /// Unpadded gate+up+down bytes of one expert.
    pub fn block_len(&self) -> usize {
        self.lens.iter().sum()
    }
}

/// Read-only mmap view of every shard plus the expert plane table.
pub struct ShardSource {
    shards: Vec<(memmap2::Mmap, usize)>,
    layers: Vec<Option<[PlaneLoc; 3]>>,
    n_experts: usize,
    slot_bytes: usize,
}

impl ShardSource {
    pub fn open(gguf: &GgufFile, n_layers: usize, n_experts: usize) -> anyhow::Result<Self> {
        ensure!(n_experts > 0, "shard source: n_experts must be > 0");
        let mut shards = Vec::with_capacity(gguf.shards.len().max(1));
        for sh in &gguf.shards {
            let file = File::open(&sh.path).with_context(|| format!("open shard {}", sh.path.display()))?;
            // SAFETY: read-only mapping of a model file that is not mutated while mapped.
            let mmap = unsafe { memmap2::Mmap::map(&file)? };
            shards.push((mmap, sh.data_offset as usize));
        }
        let mut layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let locs = (|| {
                let mut locs = [PlaneLoc { shard: 0, base: 0, per_expert: 0, dtype: 0 }; 3];
                for (i, p) in PLANES.iter().enumerate() {
                    let info = plane_info(gguf, l, p)?;
                    locs[i] = PlaneLoc {
                        shard: info.shard as usize,
                        base: info.offset as usize,
                        per_expert: tensor_byte_size(info) / n_experts,
                        dtype: info.dtype,
                    };
                }
                Some(locs)
            })();
            if let Some(locs) = &locs {
                for loc in locs {
                    let (mmap, data_off) = &shards[loc.shard];
                    ensure!(
                        data_off + loc.base + loc.per_expert * n_experts <= mmap.len(),
                        "shard source: layer {l} expert tensor runs past the end of shard {}",
                        loc.shard
                    );
                }
            }
            layers.push(locs);
        }
        Ok(Self { shards, layers, n_experts, slot_bytes: expert_slot_bytes(gguf, n_layers, n_experts) })
    }

    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    pub fn n_experts(&self) -> usize {
        self.n_experts
    }

    /// Unpadded gate+up+down bytes of one expert of `layer` (0 for a layer with no routed experts).
    pub fn expert_bytes(&self, layer: usize) -> usize {
        self.layers.get(layer).and_then(|l| l.as_ref()).map_or(0, |p| p.iter().map(|x| x.per_expert).sum())
    }

    /// Plane dtypes and per-expert byte lengths of `layer`; `None` for a layer with no routed experts.
    pub fn layout(&self, layer: usize) -> Option<ShardLayout> {
        let p = self.layers.get(layer)?.as_ref()?;
        Some(ShardLayout {
            dtypes: [p[0].dtype, p[1].dtype, p[2].dtype],
            lens: [p[0].per_expert, p[1].per_expert, p[2].per_expert],
        })
    }

    /// Copy gate, up, down of expert `expert` of `layer` back to back into `dst`; returns the bytes copied.
    /// Bytes past the returned length are untouched.
    pub fn read_expert(&self, layer: usize, expert: usize, dst: &mut [u8]) -> anyhow::Result<usize> {
        ensure!(expert < self.n_experts, "shard source: expert {expert} >= {}", self.n_experts);
        let planes = self
            .layers
            .get(layer)
            .and_then(|l| l.as_ref())
            .with_context(|| format!("shard source: layer {layer} has no routed expert tensors"))?;
        let total: usize = planes.iter().map(|p| p.per_expert).sum();
        ensure!(dst.len() >= total, "shard source: dst {} < expert bytes {total}", dst.len());
        let mut at = 0usize;
        for p in planes {
            let (mmap, data_off) = &self.shards[p.shard];
            let start = data_off + p.base + expert * p.per_expert;
            dst[at..at + p.per_expert].copy_from_slice(&mmap[start..start + p.per_expert]);
            at += p.per_expert;
        }
        Ok(total)
    }
}

/// `TierIo` that owns the shard source next to the copy engine: copies delegate to `inner`, and
/// `fetch_into_host` fills a host-tier slot from the shard mmap (the cold-tier read).
pub struct ShardTierIo {
    inner: Box<dyn TierIo>,
    source: Arc<ShardSource>,
}

impl ShardTierIo {
    pub fn new(inner: Box<dyn TierIo>, source: Arc<ShardSource>) -> Self {
        Self { inner, source }
    }

    pub fn source(&self) -> &Arc<ShardSource> {
        &self.source
    }

    /// Read expert `(layer, expert)` from the shard into the host slot at `host` (`slot_bytes` long).
    ///
    /// # Safety
    /// `host` must point at `slot_bytes` writable bytes (a `HostTier` slot or staging slot).
    pub unsafe fn fetch_into_host(
        &self, layer: usize, expert: usize, host: *mut u8, slot_bytes: usize,
    ) -> anyhow::Result<usize> {
        // SAFETY: caller contract above.
        let dst = unsafe { std::slice::from_raw_parts_mut(host, slot_bytes) };
        self.source.read_expert(layer, expert, dst)
    }
}

impl TierIo for ShardTierIo {
    fn h2d(&mut self, dev: *mut u8, host: *const u8, n: usize) -> anyhow::Result<()> {
        self.inner.h2d(dev, host, n)
    }
    fn swap(&mut self, dev: *mut u8, host_out: *mut u8, host_in: *const u8, n: usize) -> anyhow::Result<()> {
        self.inner.swap(dev, host_out, host_in, n)
    }
    fn wait_copies(&mut self) -> anyhow::Result<()> {
        self.inner.wait_copies()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::super::expert_tiers::{HostAlloc, HostTier};
    use super::*;
    use std::io::{Read, Seek, SeekFrom};
    use std::path::{Path, PathBuf};

    const N_EXP: usize = 4;
    /// Per-expert bytes of every synthetic plane (2x2 F32).
    const PER: usize = 16;

    fn put_str(b: &mut Vec<u8>, s: &str) {
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    }

    /// Minimal GGUF v3 shard: u16 split KVs, F32 `[2,2,N_EXP]` tensors `(name, offset)`, payload bytes
    /// `(seed + i) % 251` for the whole data section.
    fn write_shard(path: &Path, no: u16, tensors: &[(&str, u64)], seed: usize) {
        let t: Vec<(&str, u64, u32)> = tensors.iter().map(|&(n, o)| (n, o, 0u32)).collect();
        write_shard_dt(path, no, &t, seed);
    }

    /// `write_shard` with a ggml dtype id per tensor `(name, offset, dtype)`; payload is sized for F32.
    pub(crate) fn write_shard_dt(path: &Path, no: u16, tensors: &[(&str, u64, u32)], seed: usize) {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&(tensors.len() as i64).to_le_bytes());
        b.extend_from_slice(&2i64.to_le_bytes());
        for (k, v) in [("split.no", no), ("split.count", 2u16)] {
            put_str(&mut b, k);
            b.extend_from_slice(&2u32.to_le_bytes()); // UINT16
            b.extend_from_slice(&v.to_le_bytes());
        }
        for (name, off, dt) in tensors {
            put_str(&mut b, name);
            b.extend_from_slice(&3u32.to_le_bytes());
            for d in [2i64, 2, N_EXP as i64] {
                b.extend_from_slice(&d.to_le_bytes());
            }
            b.extend_from_slice(&dt.to_le_bytes());
            b.extend_from_slice(&off.to_le_bytes());
        }
        let aligned = b.len().div_ceil(32) * 32;
        b.resize(aligned, 0);
        let data_len = tensors.len() * PER * N_EXP;
        b.extend((0..data_len).map(|i| ((seed + i) % 251) as u8));
        std::fs::write(path, b).unwrap();
    }

    fn fixture(tag: &str) -> (PathBuf, PathBuf) {
        let dir = std::env::temp_dir().join(format!("laiath-shard-src-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p1 = dir.join("m-00001-of-00002.gguf");
        let p2 = dir.join("m-00002-of-00002.gguf");
        // gate + up in shard 0, down in shard 1: an expert spans both shards.
        write_shard(&p1, 0, &[("blk.0.ffn_gate_exps.weight", 0), ("blk.0.ffn_up_exps.weight", 64)], 3);
        write_shard(&p2, 1, &[("blk.0.ffn_down_exps.weight", 0)], 101);
        (dir, p1)
    }

    /// Two layers x `N_EXP` experts over two shards with different dtypes: layer 0 F32 (16 B per plane per
    /// expert) in shard 1, layer 1 F16 (8 B per plane per expert) in shard 2. Returns (dir, path of shard 1).
    pub(crate) fn fixture_two_layers(tag: &str) -> (PathBuf, PathBuf) {
        let dir = std::env::temp_dir().join(format!("laiath-shard-src2-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p1 = dir.join("m-00001-of-00002.gguf");
        let p2 = dir.join("m-00002-of-00002.gguf");
        write_shard_dt(
            &p1, 0,
            &[("blk.0.ffn_gate_exps.weight", 0, 0), ("blk.0.ffn_up_exps.weight", 64, 0),
              ("blk.0.ffn_down_exps.weight", 128, 0)],
            3,
        );
        write_shard_dt(
            &p2, 1,
            &[("blk.1.ffn_gate_exps.weight", 0, 1), ("blk.1.ffn_up_exps.weight", 32, 1),
              ("blk.1.ffn_down_exps.weight", 64, 1)],
            101,
        );
        (dir, p1)
    }

    /// Expected bytes straight from the file through the tensor-info location (no mmap).
    pub(crate) fn expected_expert(gguf: &GgufFile, layer: usize, e: usize, per: [usize; 3]) -> Vec<u8> {
        let mut out = Vec::new();
        for (i, p) in PLANES.iter().enumerate() {
            let info = plane_info(gguf, layer, p).unwrap();
            let (path, off) = gguf.tensor_location(info);
            let mut f = File::open(path).unwrap();
            f.seek(SeekFrom::Start(off + (e * per[i]) as u64)).unwrap();
            let mut buf = vec![0u8; per[i]];
            f.read_exact(&mut buf).unwrap();
            out.extend(buf);
        }
        out
    }

    struct VecAlloc(Vec<Vec<u8>>);
    impl HostAlloc for VecAlloc {
        fn alloc_chunk(&mut self, bytes: usize) -> Option<*mut u8> {
            let mut v = vec![0u8; bytes];
            let p = v.as_mut_ptr();
            self.0.push(v);
            Some(p)
        }
        fn mem_available(&self) -> Option<u64> {
            None
        }
    }

    /// Copy engine on plain memory.
    struct MemIo;
    impl TierIo for MemIo {
        fn h2d(&mut self, dev: *mut u8, host: *const u8, n: usize) -> anyhow::Result<()> {
            unsafe { std::ptr::copy_nonoverlapping(host, dev, n) };
            Ok(())
        }
        fn swap(&mut self, dev: *mut u8, host_out: *mut u8, host_in: *const u8, n: usize) -> anyhow::Result<()> {
            unsafe {
                std::ptr::copy_nonoverlapping(dev as *const u8, host_out, n);
                std::ptr::copy_nonoverlapping(host_in, dev, n);
            }
            Ok(())
        }
        fn wait_copies(&mut self) -> anyhow::Result<()> {
            Ok(())
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn tier_read_equality() {
        let (dir, p1) = fixture("eq");
        let gguf = GgufFile::open(&p1).unwrap();
        assert_eq!(gguf.shards.len(), 2);
        let src = Arc::new(ShardSource::open(&gguf, 1, N_EXP).unwrap());
        assert_eq!(src.expert_bytes(0), 3 * PER);
        assert_eq!(src.slot_bytes(), SLOT_ALIGN);
        assert_eq!(expert_slot_bytes(&gguf, 1, N_EXP), SLOT_ALIGN);
        let s = src.slot_bytes();
        let mut io = ShardTierIo::new(Box::new(MemIo), src.clone());
        let mut host = HostTier::new(s, 4, 2, false, Box::new(VecAlloc(Vec::new()))).unwrap();

        for e in 0..N_EXP {
            let want = expected_expert(&gguf, 0, e, [PER; 3]);
            // shard -> "device" slot (the cold-tier read)
            let mut dev = vec![0u8; s];
            let n = unsafe { io.fetch_into_host(0, e, dev.as_mut_ptr(), s) }.unwrap();
            assert_eq!(n, want.len());
            assert_eq!(&dev[..n], &want[..], "shard read of expert {e}");
            // demote into the host tier and read it back
            let h = host.insert_demoted((0, e), 1, &mut io).unwrap();
            io.h2d(h, dev.as_ptr(), s).unwrap();
            host.begin_batch(&mut io).unwrap();
            let p = host.take_for_promotion((0, e)).expect("host-resident after demotion");
            let back = unsafe { std::slice::from_raw_parts(p as *const u8, n) };
            assert_eq!(back, &want[..], "host-tier bytes of expert {e}");
            host.begin_batch(&mut io).unwrap(); // recycle the pending-free slot
        }
        // bad requests fail rather than read garbage
        let mut small = vec![0u8; PER];
        assert!(src.read_expert(0, 0, &mut small).is_err());
        assert!(src.read_expert(0, N_EXP, &mut vec![0u8; s]).is_err());
        assert!(src.read_expert(1, 0, &mut vec![0u8; s]).is_err());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn layer_image_bytes_is_max_whole_layer() {
        // layer 0 F32: 3 planes x 16 B x N_EXP; layer 1 F16: half of that.
        let (dir, p1) = fixture_two_layers("img");
        let gguf = GgufFile::open(&p1).unwrap();
        assert_eq!(layer_image_bytes(&gguf, 2), 3 * PER * N_EXP);
        assert_eq!(layer_image_bytes(&gguf, 0), 0);
        let _ = std::fs::remove_dir_all(dir);
    }

    // ---- V06: real shards (LAIATH_SHARD_GGUF = path of shard 00001; fails, never skips, when unset) ----

    fn real_gguf() -> GgufFile {
        let p = std::env::var("LAIATH_SHARD_GGUF")
            .expect("LAIATH_SHARD_GGUF must be set to the path of the first qwen4exp shard");
        GgufFile::open(&p).unwrap_or_else(|e| panic!("open {p}: {e}"))
    }

    /// (layers in the file with expert tensors, n_experts, ordered layer ids)
    fn real_layout(gguf: &GgufFile) -> (usize, usize, Vec<usize>) {
        let mut layers: Vec<usize> = gguf
            .tensors
            .iter()
            .filter_map(|t| t.name.strip_prefix("blk.")?.strip_suffix(".ffn_gate_exps.weight")?.parse().ok())
            .collect();
        layers.sort_unstable();
        assert!(!layers.is_empty(), "no blk.N.ffn_gate_exps.weight tensors in the GGUF");
        let n_layers = layers.last().unwrap() + 1;
        let n_exp = plane_info(gguf, layers[0], "gate").unwrap().dims[2] as usize;
        (n_layers, n_exp, layers)
    }

    fn rss_anon_bytes() -> u64 {
        let s = std::fs::read_to_string("/proc/self/status").expect("/proc/self/status (Linux only)");
        let kb: u64 = s
            .lines()
            .find_map(|l| l.strip_prefix("RssAnon:"))
            .and_then(|v| v.trim().trim_end_matches("kB").trim().parse().ok())
            .expect("RssAnon line");
        kb * 1024
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="no",
        model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn reads_expert_range_from_real_shard() {
        let gguf = real_gguf();
        let (n_layers, n_exp, layers) = real_layout(&gguf);
        let src = ShardSource::open(&gguf, n_layers, n_exp).unwrap();
        let mut dst = vec![0u8; src.slot_bytes()];
        let (mut requested, mut read) = (0usize, 0usize);
        // first and last layer: covers both shards
        for &l in [layers[0], *layers.last().unwrap()].iter() {
            let per = layer_plane_bytes(&gguf, l, n_exp).unwrap();
            for e in 0..n_exp {
                let n = src.read_expert(l, e, &mut dst).unwrap();
                requested += per.iter().sum::<usize>();
                read += n;
                if e % 97 == 0 || e == n_exp - 1 {
                    assert_eq!(&dst[..n], &expected_expert(&gguf, l, e, per)[..], "layer {l} expert {e}");
                }
            }
        }
        println!("SHARD-READ requested={requested} read={read} ok={}", (requested == read) as u8);
        assert_eq!(requested, read);
        assert!(read > 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="no",
        model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn rss_stays_below_shard_size() {
        const BOUND: u64 = 64 << 20;
        let gguf = real_gguf();
        let (n_layers, n_exp, layers) = real_layout(&gguf);
        let src = ShardSource::open(&gguf, n_layers, n_exp).unwrap();
        let mut dst = vec![0u8; src.slot_bytes()];
        let l = layers[0];
        let before = rss_anon_bytes();
        let mut read = 0usize;
        for e in 0..n_exp {
            read += src.read_expert(l, e, &mut dst).unwrap();
        }
        let delta = rss_anon_bytes().saturating_sub(before);
        println!("SHARD-READ requested={read} read={read} ok=1 rss_anon_delta={delta} bound={BOUND}");
        assert!(read > 0);
        assert!(delta < BOUND, "RssAnon grew by {delta} B reading one layer (bound {BOUND})");
    }
}
