// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe MoE expert-offload prefill: whole-layer staging (task 12-10-qwen4-moe-offload-16g, WP4; contracts
//! C-GATE, C-EQ, C-LOG, RT-4).
//!
//! For an offloaded trunk layer `moe_prefill_layer` does not run the grouped prefill kernels on resident routed
//! views (there are none). A chunk of at most `LAIATH_Q4M_PREFILL_ONDEMAND_M` rows (default 256) takes the offload
//! arm (`moe_offload`, routed experts only) and never reaches this module; a longer chunk is staged here, which
//!
//! 1. takes the layer's records from the `PrefillPrefetchPool` (`PrefillLayerSoa { gate, up, down }`, per-kind
//!    concatenations of the per-expert store records) and asks for layer `il + 1` right after,
//! 2. drains the queue (`gpu.sync()`, the previous layer's kernels read the image) and writes the records into ONE
//!    process-lifetime shared-USM image in the resident layout (record-major -> plane-major, the layout
//!    `prefill_soa_arena::plane_descs` defines and `Q*kSoaExperts::from_prefetched_soa` builds),
//! 3. builds a non-owning `MoeWeights` view whose routed views point into the image and whose other fields alias the
//!    layer's, clears the address-keyed oneDNN scale cache (the image address repeats every layer) and
//! 4. runs the unchanged resident prefill body (`moe_prefill_resident`) on that view.
//!
//! Image layout: gate, up, down back to back; IQ4_XS gate/up are `[n_experts][record]` AOS (what `gate_exps` addresses),
//! K-quant tensors are plane-major across experts. The image is sized for the largest trunk layer (Q5_K band) and
//! never freed. No fallback: any size mismatch or rc != 0 is an error naming layer and op.

#![cfg(feature = "sycl")]

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use anyhow::{bail, Result};
use laiath_kernels::gpu::{DeviceArena, DeviceBuffer, DeviceView, GatherPlane, GpuDevice};

use super::qwen4moe_moe::{moe_prefill_resident, Qwen4MoeMoeScratch, DTYPE_IQ4_XS};
use super::qwen4moe_moe_offload::Band;
use crate::model::prefill_soa_arena::plane_descs;
use crate::model::scratch::ScratchBuffers;
use crate::model::weights::{ModelWeights, MoeWeights, Q4kSoaExperts, Q5kSoaExperts, Q6kSoaExperts};

const DTYPE_Q4_K: u32 = 12;
const DTYPE_Q5_K: u32 = 13;
const DTYPE_Q6_K: u32 = 14;
/// IQ4_XS block: 256 values in 136 bytes.
const IQ4XS_BLOCK_BYTES: usize = 136;
const QK_K: usize = 256;

/// The process-lifetime staging image (shared USM, host-writable). Created on first use, never dropped.
static IMAGE: Mutex<Option<DeviceArena>> = Mutex::new(None);

/// Placement of one routed tensor inside the image.
struct TensorPlan {
    dtype: u32,
    nrows: usize,
    ncols: usize,
    /// Per-plane (source offset in a record, per-expert length, destination offset in the image). IQ4_XS gate/up:
    /// one plane = the verbatim record (AOS).
    planes: Vec<GatherPlane>,
    /// Bytes of the whole tensor in the image (`n_experts` x record).
    bytes: usize,
}

struct LayerPlan {
    gate: TensorPlan,
    up: TensorPlan,
    down: TensorPlan,
    total: usize,
}

fn tensor_plan(dtype: u32, n_experts: usize, nrows: usize, ncols: usize, img_off: usize) -> Result<TensorPlan> {
    if ncols % QK_K != 0 {
        bail!("qwen4moe stage: ncols {ncols} not a multiple of {QK_K}");
    }
    let planes = if dtype == DTYPE_IQ4_XS {
        let rec = nrows * (ncols / QK_K) * IQ4XS_BLOCK_BYTES;
        vec![GatherPlane { src_off: 0, len: rec as u64, dst_off: img_off as u64 }]
    } else {
        plane_descs(dtype, n_experts, nrows, ncols, 0, img_off)?
    };
    let rec: usize = planes.iter().map(|p| p.len as usize).sum();
    Ok(TensorPlan { dtype, nrows, ncols, planes, bytes: n_experts * rec })
}

fn plan_layer(band: Band, n_experts: usize, hidden: usize, ffn: usize) -> Result<LayerPlan> {
    let (g, u, d) = band.dtypes();
    let gate = tensor_plan(g, n_experts, ffn, hidden, 0)?;
    let up = tensor_plan(u, n_experts, ffn, hidden, gate.bytes)?;
    let down = tensor_plan(d, n_experts, hidden, ffn, gate.bytes + up.bytes)?;
    let total = gate.bytes + up.bytes + down.bytes;
    Ok(LayerPlan { gate, up, down, total })
}

/// Bytes of the image: the largest layer over the three bands (the Q5_K band, 589,299,712 B on Qwen4-35B-A3B).
fn image_capacity(n_experts: usize, hidden: usize, ffn: usize) -> Result<usize> {
    let mut cap = 0usize;
    for band in [Band::Iq4xs, Band::Q4k, Band::Q5k] {
        cap = cap.max(plan_layer(band, n_experts, hidden, ffn)?.total);
    }
    Ok(cap)
}

/// Record-major -> plane-major write of one tensor: plane `p` of expert `e` goes to `dst_off + e * len`.
fn write_tensor(img: &mut [u8], t: &TensorPlan, concat: &[u8], n_experts: usize) -> Result<()> {
    let rec: usize = t.planes.iter().map(|p| p.len as usize).sum();
    if concat.len() != n_experts * rec {
        bail!("qwen4moe stage: dtype {} records hold {} B, expected {} experts x {rec} B", t.dtype, concat.len(), n_experts);
    }
    for e in 0..n_experts {
        for p in &t.planes {
            let len = p.len as usize;
            let src = e * rec + p.src_off as usize;
            let dst = p.dst_off as usize + e * len;
            img[dst..dst + len].copy_from_slice(&concat[src..src + len]);
        }
    }
    Ok(())
}

/// Write the three record sets of one layer into `img` (`plan.total` bytes at least).
fn stage_into(img: &mut [u8], plan: &LayerPlan, n_experts: usize, gate: &[u8], up: &[u8], down: &[u8]) -> Result<()> {
    if img.len() < plan.total {
        bail!("qwen4moe stage: image {} B smaller than the layer {} B", img.len(), plan.total);
    }
    write_tensor(img, &plan.gate, gate, n_experts)?;
    write_tensor(img, &plan.up, up, n_experts)?;
    write_tensor(img, &plan.down, down, n_experts)
}

/// Bump-allocate the plane views of one tensor in plane order and check each lands at its planned image offset.
fn plane_views(arena: &mut DeviceArena, t: &TensorPlan, n_experts: usize, il: usize) -> Result<Vec<DeviceView<u8>>> {
    let base = arena.base_ptr() as usize;
    let mut out = Vec::with_capacity(t.planes.len());
    for p in &t.planes {
        let v = arena.alloc::<u8>(n_experts * p.len as usize)?;
        if v.as_ptr() as usize != base + p.dst_off as usize {
            bail!("qwen4moe stage layer={il} dtype={}: plane view at +{} != planned +{}", t.dtype, v.as_ptr() as usize - base, p.dst_off);
        }
        out.push(v);
    }
    Ok(out)
}

fn take<const N: usize>(v: Vec<DeviceView<u8>>) -> [DeviceView<u8>; N] {
    match v.try_into() {
        Ok(a) => a,
        Err(_) => unreachable!("plane count checked by the dtype"),
    }
}

fn q4k_view(v: Vec<DeviceView<u8>>, n_experts: usize, t: &TensorPlan) -> Q4kSoaExperts {
    let [d, dmin, scales, qs] = take::<4>(v);
    Q4kSoaExperts { d, dmin, scales, qs, nrows: t.nrows, ncols: t.ncols, n_experts, _arena: DeviceArena::empty() }
}

fn q5k_view(v: Vec<DeviceView<u8>>, n_experts: usize, t: &TensorPlan) -> Q5kSoaExperts {
    let [d, dmin, scales, qh, qs] = take::<5>(v);
    Q5kSoaExperts { d, dmin, scales, qh, qs, nrows: t.nrows, ncols: t.ncols, n_experts, _arena: DeviceArena::empty() }
}

fn q6k_view(v: Vec<DeviceView<u8>>, n_experts: usize, t: &TensorPlan) -> Q6kSoaExperts {
    let [ql, qh, scales, d] = take::<4>(v);
    Q6kSoaExperts { ql, qh, scales, d, nrows: t.nrows, ncols: t.ncols, n_experts, _arena: DeviceArena::empty() }
}

fn band_name(band: Band) -> &'static str {
    match band {
        Band::Iq4xs => "iq4xs",
        Band::Q4k => "q4k",
        Band::Q5k => "q5k",
    }
}

/// C-LOG: one `[q4m_offload] layer=<L> route=<r> phase=prefill` line per (layer, route).
fn note_route(il: usize, band: Band) {
    static SEEN: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
    if il < 64 {
        let bit = 1u64 << il;
        if SEEN[band as usize].fetch_or(bit, Ordering::Relaxed) & bit != 0 {
            return;
        }
    }
    eprintln!("[q4m_offload] layer={il} route={} phase=prefill", band_name(band));
}

/// Base address of the staging image (`None` before the first staged layer). Test hook: one image for the process.
#[cfg(test)]
fn image_base() -> Option<usize> {
    IMAGE.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|a| a.base_ptr() as usize)
}

/// Prefill MoE of offloaded layer `il` over `m` rows: stage the layer into the image, run the resident prefill on the
/// staged view. `moe` is the layer's own (routed views empty) `MoeWeights`; its non-routed fields feed the view.
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_prefill_staged(
    moe: &MoeWeights, weights: &ModelWeights, il: usize, x: *const f32, out: *mut f32, m: usize,
    s: &mut Qwen4MoeMoeScratch, buf: &mut ScratchBuffers, gpu: &GpuDevice,
) -> Result<()> {
    let (hidden, ffn, n_experts) = (weights.hidden_size, weights.intermediate_size, weights.n_experts);
    let dtype = moe.gate_exp_dtype;
    let Some(band) = Band::of(dtype) else {
        bail!("qwen4moe stage layer={il} dtype={dtype} op=route: gate/up dtype has no offload route");
    };
    let dts = (moe.gate_exp_dtype, moe.up_exp_dtype, moe.down_exp_dtype);
    if dts != band.dtypes() {
        bail!("qwen4moe stage layer={il} dtype={dtype} op=route: gate/up/down dtypes {}/{}/{} not {}/{}/{}",
              dts.0, dts.1, dts.2, band.dtypes().0, band.dtypes().1, band.dtypes().2);
    }
    let plan = plan_layer(band, n_experts, hidden, ffn)?;
    note_route(il, band);

    // 1. records of this layer (blocking read overlaps the previous layer's kernels), then ask for the next layer.
    let pf = weights
        .with_prefill_pool(|p| {
            p.set_direct_io(crate::model::expert_prefill_pool::prefill_direct_io());
            p.request(il);
            let r = p.take(il);
            p.request(il + 1);
            r
        })
        .map_err(|e| anyhow::anyhow!("qwen4moe stage layer={il} op=prefill_pool take: {e}"))?;

    // 2. the image; the previous layer's kernels must retire before it is overwritten.
    let mut guard = IMAGE.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        let cap = image_capacity(n_experts, hidden, ffn)?;
        *guard = Some(DeviceArena::new_shared(cap)?);
    }
    let arena = guard.as_mut().expect("image allocated above");
    if plan.total > arena.capacity() {
        bail!("qwen4moe stage layer={il}: layer {} B exceeds the image {} B", plan.total, arena.capacity());
    }
    gpu.sync();
    arena.rewind();
    {
        // SAFETY: shared USM, host-dereferenceable, `plan.total <= capacity`, no kernel reads it (synced above).
        let img = unsafe { std::slice::from_raw_parts_mut(arena.base_ptr(), plan.total) };
        stage_into(img, &plan, n_experts, &pf.gate, &pf.up, &pf.down)
            .map_err(|e| anyhow::anyhow!("qwen4moe stage layer={il}: {e}"))?;
    }

    // 3. the staged view: routed views into the image, everything else aliases the layer's.
    let mut view = moe.alias();
    // RT-4 (a): `alias()` drops the bf16 router shadow on iGPU; the Q4_K / Q5_K arms need it.
    view.gate_inp_bf16 = moe.gate_inp_bf16.as_ref().map(|b| DeviceBuffer::<u16>::borrow_bytes(b, 0, b.len()));
    let gate_v = plane_views(arena, &plan.gate, n_experts, il)?;
    let up_v = plane_views(arena, &plan.up, n_experts, il)?;
    let down_v = plane_views(arena, &plan.down, n_experts, il)?;
    match band {
        Band::Iq4xs => {
            let [g] = take::<1>(gate_v);
            let [u] = take::<1>(up_v);
            view.gate_exps = g;
            view.up_exps = u;
            view.down_exps_q5k_soa = Some(q5k_view(down_v, n_experts, &plan.down));
        }
        Band::Q4k => {
            view.gate_exps_q4k_soa = Some(q4k_view(gate_v, n_experts, &plan.gate));
            view.up_exps_q4k_soa = Some(q4k_view(up_v, n_experts, &plan.up));
            view.down_exps_q5k_soa = Some(q5k_view(down_v, n_experts, &plan.down));
        }
        Band::Q5k => {
            // RT-4 (c): the SOA views are set, so m < 65 takes the fused SOA arm of `moe_forward_qwen`.
            view.gate_exps_q5k_soa = Some(q5k_view(gate_v, n_experts, &plan.gate));
            view.up_exps_q5k_soa = Some(q5k_view(up_v, n_experts, &plan.up));
            view.down_exps_q6k_soa = Some(q6k_view(down_v, n_experts, &plan.down));
        }
    }

    // RT-4 (b): the scale cache is keyed by device address and the image address repeats every layer.
    unsafe { laiath_kernels::onednn::laiath_pgq_clear_scale_cache() };

    // 4. the unchanged resident prefill on the staged view (the view drops here; the image stays).
    moe_prefill_resident(&view, weights, il, x, None, out, m, s, buf, gpu)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::bf16_act;
    use crate::model::expert_ssd_store::{convert_if_needed, install_offload_decision, moe_ssd_store_dir, prefill_read_bytes};
    use crate::model::forward::qwen4moe_moe::{moe_prefill_layer, set_prefill_ondemand_override};
    use crate::model::gguf::GgufFile;
    use crate::model::moe_offload_policy::OffloadDecision;
    use crate::model::weights::{split_q4k_to_soa, split_q5k_to_soa, split_q6k_to_soa, WeightCache};

    fn fill(seed: u64, n: usize) -> Vec<u8> {
        let mut st = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (0..n)
            .map(|_| {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (st >> 33) as u8
            })
            .collect()
    }

    /// Synthetic store records of one routed tensor (per-expert concatenation of the expert's own planes) and the
    /// resident plane-major bytes the resident split of ALL experts' blocks produces.
    fn synth(dtype: u32, n_experts: usize, nrows: usize, ncols: usize, seed: u64) -> (Vec<u8>, Vec<u8>) {
        let blocks = nrows * ncols / QK_K;
        fn iq4(p: &[u8]) -> Vec<Vec<u8>> {
            vec![p.to_vec()]
        }
        fn q4(p: &[u8]) -> Vec<Vec<u8>> {
            let (a, b, c, d) = split_q4k_to_soa(p);
            vec![a, b, c, d]
        }
        fn q5(p: &[u8]) -> Vec<Vec<u8>> {
            let (a, b, c, d, e) = split_q5k_to_soa(p);
            vec![a, b, c, d, e]
        }
        fn q6(p: &[u8]) -> Vec<Vec<u8>> {
            let (a, b, c, d) = split_q6k_to_soa(p);
            vec![a, b, c, d]
        }
        let (block, planes_of): (usize, fn(&[u8]) -> Vec<Vec<u8>>) = match dtype {
            DTYPE_IQ4_XS => (IQ4XS_BLOCK_BYTES, iq4),
            DTYPE_Q4_K => (144, q4),
            DTYPE_Q5_K => (176, q5),
            DTYPE_Q6_K => (210, q6),
            d => panic!("dtype {d}"),
        };
        let aos = fill(seed ^ dtype as u64, n_experts * blocks * block);
        let expected: Vec<u8> = planes_of(&aos).concat();
        let store: Vec<u8> = (0..n_experts)
            .flat_map(|e| planes_of(&aos[e * blocks * block..(e + 1) * blocks * block]).concat())
            .collect();
        (store, expected)
    }

    /// R7 / U1 (host only): the record-major -> plane-major write of every band's tensors equals the resident split of
    /// the same blocks (`split_q4k_to_soa` / `split_q5k_to_soa` / `split_q6k_to_soa`; IQ4_XS verbatim), per tensor and
    /// for the chained layer image. Control: one flipped record byte makes the image differ from the resident split.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn stage_layout_matches_resident_views() {
        let (n, hidden, ffn) = (4usize, 256usize, 256usize);
        for (bi, band) in [Band::Iq4xs, Band::Q4k, Band::Q5k].into_iter().enumerate() {
            let plan = plan_layer(band, n, hidden, ffn).expect("plan");
            let (gd, ud, dd) = band.dtypes();
            let (g_store, g_exp) = synth(gd, n, ffn, hidden, 11 + bi as u64);
            let (u_store, u_exp) = synth(ud, n, ffn, hidden, 22 + bi as u64);
            let (d_store, d_exp) = synth(dd, n, hidden, ffn, 33 + bi as u64);
            assert_eq!((g_exp.len(), u_exp.len(), d_exp.len()), (plan.gate.bytes, plan.up.bytes, plan.down.bytes));
            assert_eq!(plan.up.planes[0].dst_off as usize, plan.gate.bytes, "up follows gate");
            assert_eq!(plan.down.planes[0].dst_off as usize, plan.gate.bytes + plan.up.bytes, "down follows up");
            let expected: Vec<u8> = [g_exp, u_exp, d_exp].concat();
            assert_eq!(expected.len(), plan.total);

            // Pre-fill the image with a sentinel (the image is reused across layers: every byte must be rewritten).
            let mut img = vec![0xA5u8; plan.total + 64];
            stage_into(&mut img, &plan, n, &g_store, &u_store, &d_store).expect("stage_into");
            assert_eq!(&img[..plan.total], &expected[..], "band {band:?}: staged image != resident plane-major layout");
            assert!(img[plan.total..].iter().all(|b| *b == 0xA5), "band {band:?}: wrote past the layer");

            // Control: flip one byte of expert 2's gate record; the image must no longer equal the resident split.
            let mut bad = g_store.clone();
            let rec = bad.len() / n;
            bad[2 * rec + rec / 2] ^= 0xFF;
            let mut img2 = vec![0u8; plan.total];
            stage_into(&mut img2, &plan, n, &bad, &u_store, &d_store).expect("stage_into mutated");
            assert_ne!(&img2[..], &expected[..], "band {band:?}: control did not change the image (check is vacuous)");
            // A record set of the wrong size is an error, not a silent partial write.
            assert!(stage_into(&mut img2, &plan, n, &g_store[1..], &u_store, &d_store).is_err());
        }
        // The Q5_K band is the largest layer: 589,299,712 B at the real shape.
        assert_eq!(image_capacity(256, 2048, 512).expect("cap"), 589_299_712);
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|f| f.to_bits()).collect()
    }

    /// Sets the on-demand threshold on this thread and restores the previous value on drop.
    struct OndemandPin(Option<usize>);

    impl OndemandPin {
        fn new(v: usize) -> Self {
            OndemandPin(set_prefill_ondemand_override(Some(v)))
        }
    }

    impl Drop for OndemandPin {
        fn drop(&mut self) {
            set_prefill_ondemand_override(self.0);
        }
    }

    /// Short offloaded prefill chunks: on layers 0 (IQ4_XS), 8 (Q4_K), 32 (Q5_K) at m = 1, 5, 17, 38 the on-demand
    /// arm (threshold 256) equals the staged arm (threshold 0) per row within the bf16 GEMM tolerance and reads no
    /// whole layer; the staged arm does (control for the counter). Control: row 0 against row 1 is far off. A staged
    /// chunk after an on-demand chunk (layer 1, m = 300 / 5) is bit-equal to the fresh staged chunk.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn ondemand_prefill_matches_staged_per_band() {
        let path = std::env::var("LAIATH_Q4M_GGUF").expect("LAIATH_Q4M_GGUF must name the first GGUF shard");
        let gguf = GgufFile::open(&path).expect("open gguf");
        let _g = crate::model::forward::qwen4moe_prefill::QWEN4MOE_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let gpu = GpuDevice::init().expect("GPU init");

        install_offload_decision(OffloadDecision {
            offload: true, substitution: false, prefill_arena: false, legacy_substitution: false,
            source: "explicit", reason: "explicit",
        })
        .expect("install offload decision");
        crate::model::weights::install_q4m_pool_fraction(0.1);
        let mut weights = ModelWeights::load(&gguf, &gpu).expect("load offload weights");
        weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");
        let weights = weights;
        assert!(weights.qwen4_offload.is_some(), "offload weights expected (Qwen4Moe + offload decision)");

        let wc = WeightCache::load(&gguf).expect("weight cache");
        convert_if_needed(&moe_ssd_store_dir(&gguf.path), &gguf, &wc, weights.n_layers, weights.n_experts)
            .expect("convert_if_needed");

        let (hidden, ffn, k, n_experts) = (weights.hidden_size, weights.intermediate_size, weights.n_experts_used, weights.n_experts);
        let m_max = 300usize;
        let mut buf = ScratchBuffers::alloc_soa_opt(
            &gpu, crate::model::forward::gemma4::prefill_dense_m_bucket(m_max), 1, &weights, false, 0,
        )
        .expect("scratch");
        let mut s = Qwen4MoeMoeScratch::alloc(&gpu, n_experts, k, ffn, hidden).expect("moe scratch");
        let xdev = gpu.alloc::<f32>(m_max * hidden).unwrap();
        let odev = gpu.alloc::<f32>(m_max * hidden).unwrap();
        let rows = |m: usize, seed: u32| -> Vec<f32> {
            (0..(m * hidden) as u32)
                .map(|i| (((i.wrapping_mul(2654435761).wrapping_add(seed.wrapping_mul(7919))) >> 8) & 0xffff) as f32 / 32768.0 - 1.0)
                .collect()
        };
        let mut run = |il: usize, m: usize, seed: u32| -> Vec<f32> {
            xdev.copy_from_host(&rows(m, seed)).unwrap();
            moe_prefill_layer(&weights.layers[il].moe, &weights, il, xdev.as_ptr(), odev.as_mut_ptr(), m, &mut s, &mut buf, &gpu)
                .unwrap_or_else(|e| panic!("prefill layer {il} m={m}: {e}"));
            gpu.sync();
            let mut out = vec![0f32; m * hidden];
            odev.copy_to_host(&mut out).unwrap();
            out
        };
        let rel = |a: &[f32], b: &[f32]| -> f32 {
            let num: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
            let den: f32 = b.iter().map(|y| y * y).sum();
            (num / den.max(f32::MIN_POSITIVE)).sqrt()
        };

        let bands: [(usize, u32); 3] = [(0, DTYPE_IQ4_XS), (8, DTYPE_Q4_K), (32, DTYPE_Q5_K)];
        let ms = [1usize, 5, 17, 38];
        for (il, want_dtype) in bands {
            assert!(weights.qwen4_offload.as_ref().unwrap().is_offloaded(il, &weights.layers), "layer {il} must be offloaded");
            assert_eq!(weights.layers[il].moe.gate_exp_dtype, want_dtype, "layer {il} gate dtype");
        }

        // Every on-demand run comes before the first staged call: a staged call leaves a background read of the next
        // layer that would move the counter later.
        let mut ondemand: Vec<Vec<f32>> = Vec::new();
        {
            let _pin = OndemandPin::new(256);
            for (il, _) in bands {
                for m in ms {
                    let before = prefill_read_bytes();
                    ondemand.push(run(il, m, il as u32 + 1));
                    assert_eq!(prefill_read_bytes(), before, "layer {il} m={m}: the on-demand arm read a whole layer");
                }
            }
        }

        {
            let _pin = OndemandPin::new(0);
            let mut got_it = ondemand.iter();
            let mut first_staged = true;
            for (il, _) in bands {
                for m in ms {
                    let got = got_it.next().expect("one on-demand output per case");
                    let before = prefill_read_bytes();
                    let want = run(il, m, il as u32 + 1);
                    if std::mem::replace(&mut first_staged, false) {
                        assert!(prefill_read_bytes() > before, "layer {il} m={m}: staged read did not move the counter");
                    }
                    assert!(want.iter().any(|v| *v != 0.0), "layer {il} m={m}: staged output is all zero");
                    let mut worst = 0f32;
                    for r in 0..m {
                        let (g, w) = (&got[r * hidden..(r + 1) * hidden], &want[r * hidden..(r + 1) * hidden]);
                        assert!(g.iter().all(|v| v.is_finite()), "layer {il} m={m} row {r}: non-finite on-demand output");
                        let e = rel(g, w);
                        worst = worst.max(e);
                        assert!(e <= 2e-2, "layer {il} m={m} row {r}: rel_l2(on-demand, staged) = {e} > 2e-2");
                    }
                    if m > 1 {
                        let wrong = rel(&want[..hidden], &want[hidden..2 * hidden]);
                        assert!(wrong > 0.2, "layer {il} m={m} control: row 0 vs row 1 rel_l2 {wrong} <= 0.2 (check is vacuous)");
                    }
                    println!("on-demand layer={il} m={m} worst row rel_l2={worst}");
                }
            }
        }

        // Mixed sequence: m = 300 is above the threshold (staged), m = 5 below it (on-demand).
        let _pin = OndemandPin::new(256);
        let il = 1usize;
        assert!(weights.qwen4_offload.as_ref().unwrap().is_offloaded(il, &weights.layers), "layer {il} must be offloaded");
        let fresh = run(il, 300, 2);
        let short = run(il, 5, 3);
        assert!(short.iter().any(|v| *v != 0.0), "layer {il} m=5: on-demand output is all zero");
        let again = run(il, 300, 2);
        assert_eq!(bits(&again), bits(&fresh), "layer {il} m=300: staged after on-demand != fresh staged");
    }

    /// R7 / U2: per band (layers 8 Q4_K, 9 Q4_K, 32 / 33 Q5_K, 0 IQ4_XS) the staged prefill over the PRODUCTION store
    /// equals the resident prefill bit for bit: layers 8, 9, 32, 33 each at m = 17, 64, 130, 1500 (m < 65: fused SOA arm
    /// on the Q5_K band; m >= 65: grouped / hybrid arm), then layer 0 at m = 17 and 130, all through ONE image (its base
    /// address never changes). Control: row 0 and row 1 of one staged output differ.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn staged_prefill_bitequal_resident_per_band() {
        // This test compares the staged arm, so no chunk may take the on-demand arm.
        let _pin = OndemandPin::new(0);
        let path = std::env::var("LAIATH_Q4M_GGUF").expect("LAIATH_Q4M_GGUF must name the first GGUF shard");
        let gguf = GgufFile::open(&path).expect("open gguf");
        let _g = crate::model::forward::qwen4moe_prefill::QWEN4MOE_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let gpu = GpuDevice::init().expect("GPU init");

        install_offload_decision(OffloadDecision {
            offload: true, substitution: false, prefill_arena: false, legacy_substitution: false,
            source: "explicit", reason: "explicit",
        })
        .expect("install offload decision");
        crate::model::weights::install_q4m_pool_fraction(0.1);
        let mut weights = ModelWeights::load(&gguf, &gpu).expect("load offload weights");
        weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");
        let weights = weights;
        assert!(weights.qwen4_offload.is_some(), "offload weights expected (Qwen4Moe + offload decision)");

        // The PRODUCTION store (same call as lib.rs): first run on a box writes all layers, later runs skip.
        let wc = WeightCache::load(&gguf).expect("weight cache");
        convert_if_needed(&moe_ssd_store_dir(&gguf.path), &gguf, &wc, weights.n_layers, weights.n_experts)
            .expect("convert_if_needed");

        let (hidden, ffn, k, n_experts) = (weights.hidden_size, weights.intermediate_size, weights.n_experts_used, weights.n_experts);
        let m_max = 1500usize;
        let mut buf = ScratchBuffers::alloc_soa_opt(
            &gpu, crate::model::forward::gemma4::prefill_dense_m_bucket(m_max), 1, &weights, false, 0,
        )
        .expect("scratch");
        let mut s_off = Qwen4MoeMoeScratch::alloc(&gpu, n_experts, k, ffn, hidden).expect("offload scratch");
        let mut s_ref = Qwen4MoeMoeScratch::alloc(&gpu, n_experts, k, ffn, hidden).expect("reference scratch");
        let xdev = gpu.alloc::<f32>(m_max * hidden).unwrap();
        let o_off = gpu.alloc::<f32>(m_max * hidden).unwrap();
        let o_ref = gpu.alloc::<f32>(m_max * hidden).unwrap();
        let rows = |m: usize, seed: u32| -> Vec<f32> {
            (0..(m * hidden) as u32)
                .map(|i| (((i.wrapping_mul(2654435761).wrapping_add(seed.wrapping_mul(7919))) >> 8) & 0xffff) as f32 / 32768.0 - 1.0)
                .collect()
        };

        let plan: [(usize, u32, &[usize]); 5] = [
            (8, DTYPE_Q4_K, &[17, 64, 130, 1500]),
            (9, DTYPE_Q4_K, &[17, 64, 130, 1500]),
            (32, DTYPE_Q5_K, &[17, 64, 130, 1500]),
            (33, DTYPE_Q5_K, &[17, 64, 130, 1500]),
            (0, DTYPE_IQ4_XS, &[17, 130]),
        ];
        let mut base0: Option<usize> = None;
        for (il, want_dtype, ms) in plan {
            assert!(weights.qwen4_offload.as_ref().unwrap().is_offloaded(il, &weights.layers), "layer {il} must be offloaded");
            // Resident reference: the whole layer from the GGUF, AOS -> SOA (`load_layer` converts).
            let mut layer = weights.load_layer(il, &gpu).expect("load resident layer");
            let dtype = layer.moe.gate_exp_dtype;
            assert_eq!(dtype, want_dtype, "layer {il} gate dtype");
            if dtype != DTYPE_IQ4_XS && bf16_act::is_enabled() && layer.moe.gate_inp_bf16.is_none() {
                let n = layer.moe.gate_inp.len();
                let b = gpu.alloc::<u16>(n).expect("alloc gate_inp_bf16");
                let rc = unsafe {
                    laiath_kernels::elementwise_q4_0::laiath_esimd_f32_to_bf16_copy(layer.moe.gate_inp.as_ptr() as *const f32, b.as_mut_ptr(), n as i32)
                };
                assert_eq!(rc, 0, "gate_inp bf16 conversion");
                layer.moe.gate_inp_bf16 = Some(b);
            }
            for &m in ms {
                let x = rows(m, il as u32 + 1);
                xdev.copy_from_host(&x).unwrap();
                // Staged: the production gate (offloaded layer -> stage -> resident body on the staged view).
                moe_prefill_layer(&weights.layers[il].moe, &weights, il, xdev.as_ptr(), o_off.as_mut_ptr(), m, &mut s_off, &mut buf, &gpu)
                    .unwrap_or_else(|e| panic!("staged prefill layer {il} m={m}: {e}"));
                gpu.sync();
                let mut got = vec![0f32; m * hidden];
                o_off.copy_to_host(&mut got).unwrap();
                // Resident reference body on the resident layer.
                moe_prefill_resident(&layer.moe, &weights, il, xdev.as_ptr(), None, o_ref.as_mut_ptr(), m, &mut s_ref, &mut buf, &gpu)
                    .unwrap_or_else(|e| panic!("resident prefill layer {il} m={m}: {e}"));
                gpu.sync();
                let mut want = vec![0f32; m * hidden];
                o_ref.copy_to_host(&mut want).unwrap();

                assert!(want.iter().any(|v| *v != 0.0), "layer {il} m={m}: reference output is all zero");
                assert!(got.iter().all(|v| v.is_finite()), "layer {il} m={m}: staged output has a non-finite value");
                assert_eq!(bits(&got), bits(&want), "layer {il} m={m}: staged != resident");
                // Control: two rows of one staged output differ (the compare is not vacuous).
                assert_ne!(bits(&got[..hidden]), bits(&got[hidden..2 * hidden]), "layer {il} m={m} control: row 0 == row 1");
                let base = image_base().expect("image allocated");
                assert_eq!(*base0.get_or_insert(base), base, "layer {il} m={m}: the image moved (not one image)");
                println!("staged layer={il} dtype={dtype} m={m} bit-equal to resident");
            }
        }
    }
}
