// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <cstddef>

#ifdef _WIN32
  #ifdef BUILDING_DLL
    #define LAIATH_API __declspec(dllexport)
  #else
    #define LAIATH_API __declspec(dllimport)
  #endif
#else
  #define LAIATH_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

// ---------------------------------------------------------------------------
// K-084 (deleted, no replacement -- see issue #1177) §7 — ESIMD fallback counter (C++-owned, Rust polls)
// ---------------------------------------------------------------------------
//
// The counter lives in `sycl/gpu_runtime.cpp` (C++-side `std::atomic` per
// kind). The 5 ESIMD fallback sites call `laiath_kernel_fallback_event`
// directly (same DLL, no FFI). Rust's `laiath_kernels::fallback::snapshot()`
// polls `laiath_kernel_fallback_snapshot()` on each /v1/metrics scrape.
//
// History: K-084 (deleted, no replacement -- see issue #1177) §7 originally specified Rust-side ownership with C++
// directly linking Rust's `#[no_mangle]` symbol. That doesn't work because
// build.rs runs icpx (DLL link) before the Rust rlib is built. Issue #224
// moves the counter to C++ to remove the layering inversion (no C→Rust
// call) — see updated K-084 (deleted, no replacement -- see issue #1177) §7 for the current contract.

/// Increment the fallback counter for `kind`. Called from C++ ESIMD
/// fallback sites in the same DLL. `ncols` is reserved for future per-shape
/// histograms (ignored today).
/// kind: 0 = esimd_unsupported, 1 = esimd_alignment, 2 = esimd_shape.
LAIATH_API void laiath_kernel_fallback_event(uint32_t kind, uint32_t ncols);

/// Snapshot the per-kind counters + total into a caller-provided array.
/// out[0]=esimd_unsupported, [1]=esimd_alignment, [2]=esimd_shape, [3]=total.
/// Rust calls this from `laiath_kernels::fallback::snapshot()`.
LAIATH_API void laiath_kernel_fallback_snapshot(uint64_t out[4]);

// ---------------------------------------------------------------------------
// Kernel submit counter (qwen4moe MTP batch, RT-2 / DA-13)
// ---------------------------------------------------------------------------
//
// One process-wide std::atomic<uint64_t> (defined in sycl/gpu_runtime.cpp,
// main laiath_kernels DLL only) incremented by LAIATH_COUNT_SUBMIT() (below,
// C++ only) placed right before the q.submit of every batched / row-raised
// entry. Tests read it through laiath_kernel_submit_count() (Rust:
// laiath_kernels::submit_count()) to prove one device submission per call.

/// Total LAIATH_COUNT_SUBMIT() increments since DLL load (relaxed load).
LAIATH_API uint64_t laiath_kernel_submit_count(void);

// ---------------------------------------------------------------------------
// Diagnostics gate (debug-class environment reads)
// ---------------------------------------------------------------------------

/// Set the diagnostics gate from the Rust `diagnostics` feature of the binary
/// that calls GPU init (`GpuDevice::init_device`, before `laiath_gpu_init`).
/// The first call sets the gate to `on != 0`; every later call keeps it on
/// only when it is on and `on != 0` (AND of all callers: it can turn off, never
/// back on). Before any call the gate reads as off.
LAIATH_API void laiath_set_diagnostics(int on);

/// Internal to the DLL (not exported): `std::getenv(name)` when the
/// diagnostics gate is on, else `nullptr` (the variable-unset behaviour).
/// Every debug-class `LAIATH_*` read in the native sources goes through it.
const char* laiath_diag_getenv(const char* name);

/// request the exact (bit-equal to m = 1) qwen4moe verify kernels for this process. A DFlash2
/// server (and the DFlash2 drafter load) calls it before the first verify, so the relaxed-contract defaults of
/// LAIATH_Q4M_HC_MROW_DPAS / LAIATH_Q4M_MOE_ROWS_FMA / LAIATH_Q4M_MOE_IQ4_ROWS_FMA / LAIATH_Q4M_MOE_Q5K_ROWS_FMA
/// become 0 (an explicitly set variable still wins). Each knob is read once per process; returns how many of them
/// were already read (latched) before this call (0 = the request reaches every reader).
LAIATH_API int laiath_q4m_set_exact_verify(void);

/// Called by each of those knob readers on its one read when the variable is unset: 1 when the exact kernels were
/// requested, else 0 (the upstream default); counts the read for laiath_q4m_set_exact_verify's return value.
LAIATH_API int laiath_q4m_exact_verify_latch(void);

// ---------------------------------------------------------------------------
// GPU Runtime
// ---------------------------------------------------------------------------

/// Initialize GPU device and SYCL queue. Must be called before any other function.
/// `device_index`: -1 = default `gpu_selector_v` (unchanged legacy behavior);
/// >=0 = index into the Level-Zero-backend GPU list (see
/// laiath_gpu_device_count / laiath_gpu_enumerate_device for that list).
/// Returns 0 on success, negative on error (-4 = device index out of range).
LAIATH_API int laiath_gpu_init(int device_index);

/// Shutdown GPU device and free the SYCL queue.
LAIATH_API void laiath_gpu_shutdown(void);

/// Device-fault recovery: tear down and rebuild ALL SYCL queues + dependent
/// oneDNN state after a caught device-level GPU fault (e.g. a kernel/oneDNN
/// submission returned rc<0 with UR_RESULT_ERROR_OUT_OF_RESOURCES / L0 error
/// 40). The in-order compute queue is left unrecoverable after such a native
/// device fault; without this the NEXT request's first submission to the
/// poisoned queue faults with a native access violation (SEH, uncatchable).
///
/// The host MUST call this after a caught device-fault FFI return and BEFORE
/// submitting any further GPU work for a subsequent request. It is safe to
/// call at any time the GPU is initialized (it fully reuses the tested
/// shutdown+init lifecycle). Returns 0 on a clean rebuild, negative if the
/// device could not be re-initialized (device truly gone).
/// `device_index` is the device to rebuild on after the fault (same semantics as
/// laiath_gpu_init's device_index: -1 = default gpu_selector_v, >=0 = L0 index);
/// the Rust GpuDevice handle owns and passes back the originally-selected index.
LAIATH_API int laiath_gpu_reset(int device_index);

/// Wait for all pending GPU operations to complete.
LAIATH_API int laiath_gpu_sync(void);

/// Get device name string. Returns 0 on success.
LAIATH_API int laiath_gpu_device_name(char* buf, int buf_len);

/// Get device global memory size in bytes.
LAIATH_API long long laiath_gpu_global_mem_size(void);

/// Get max sub-group (warp) sizes supported. Returns count written.
LAIATH_API int laiath_gpu_sub_group_sizes(int* sizes, int max_count);

/// Count Level-Zero-backend GPUs (init-free; safe before laiath_gpu_init).
/// Same filter/index space as laiath_gpu_init(device_index). Returns 0 on error.
LAIATH_API int laiath_gpu_device_count(void);

/// Enumerate the index-th L0-backend GPU (init-free; safe before
/// laiath_gpu_init). Fills `name_buf` (truncated to buf_len-1, NUL-terminated);
/// if non-null, sets `*out_mem_bytes` = global_mem_size and
/// `*out_is_integrated` = host_unified_memory?1:0. Returns 0 on success, -1 on
/// bad args / out-of-range / exception.
LAIATH_API int laiath_gpu_enumerate_device(int index, char* name_buf, int buf_len,
                                           long long* out_mem_bytes, int* out_is_integrated);

/// Allocate device memory. Returns NULL on failure.
LAIATH_API void* laiath_gpu_malloc_device(long long bytes);

/// Free device memory previously allocated with laiath_gpu_malloc_device.
LAIATH_API void laiath_gpu_free(void* ptr);

/// Copy from host to device. Returns 0 on success.
LAIATH_API int laiath_gpu_memcpy_h2d(void* dst, const void* src, long long bytes);

/// Copy from device to host. Returns 0 on success.
LAIATH_API int laiath_gpu_memcpy_d2h(void* dst, const void* src, long long bytes);

/// Copy from device to device (both src and dst are GPU USM pointers).
/// Use this instead of `memcpy_h2d` when copying between two device
/// allocations — misusing h2d for a d2d pair triggers
/// UR_RESULT_ERROR_DEVICE_LOST on iGPU shared USM because the SYCL
/// runtime treats the src as a host pointer and walks into device
/// address space. Returns 0 on success.
LAIATH_API int laiath_gpu_memcpy_d2d(void* dst, const void* src, long long bytes);

/// Async D2D on main (in-order) queue. Returns immediately; next kernel on the
/// same queue orders itself after it. Used by the MoE expert-gather (#5) to
/// collapse many per-copy queue drains into one.
LAIATH_API int laiath_gpu_memcpy_d2d_async(void* dst, const void* src, long long bytes);

/// Forward-boundary marker (perf-visibility #606, gap G2 device half). Emits a
/// ~1µs no-op kernel on the active in-order queue so the unitrace DEVICE
/// timeline gains a distinctly named, greppable label at each forward boundary.
/// `kind` selects the forward TYPE → its named functor (stable demangled name
/// `LaiathFwdMarker_<type>`): 0=prefill_with_cache, 1=chunk_prefill,
/// 2=mtp_prefill, 3=mtp_verify, 4=decode. Fire-and-forget (no host sync).
/// Returns 0 on submit, negative on uninitialized queue / bad kind / alloc fail.
LAIATH_API int laiath_fwd_marker(int kind);

// ---------------------------------------------------------------------------
// Expert Streaming Infrastructure (copy queue, host memory, platform detection)
// ---------------------------------------------------------------------------

/// Returns 1 if integrated GPU (UMA/shared memory), 0 if discrete, -1 on error.
LAIATH_API int laiath_gpu_is_integrated(void);


/// Allocate pinned host memory (SYCL malloc_host). Returns NULL on failure.
LAIATH_API void* laiath_gpu_malloc_host(long long bytes);

/// Async H2D on main (in-order) queue. Returns immediately; next kernel waits.
LAIATH_API int laiath_gpu_memcpy_h2d_async(void* dst, const void* src, long long bytes);

/// Async H2D on dedicated copy queue. Tracks event for later synchronization.
LAIATH_API int laiath_gpu_memcpy_h2d_copy_queue(void* dst, const void* src, long long bytes);


/// Non-blocking: make compute queue depend on all pending copy events.
/// CPU returns immediately; GPU compute waits before executing next kernel.
LAIATH_API int laiath_gpu_depend_on_copies(void);

/// Device-only USM allocation (sycl::malloc_device). NULL on failure.
LAIATH_API void* laiath_gpu_malloc_device_only(long long bytes);

/// dGPU SMoE tier copies (tagged event list). D2H dev->host_out then H2D
/// host_in->dev, ordered by depends_on, both on the copy queue. Async.
LAIATH_API int laiath_gpu_copy_swap(void* dev, void* host_out, const void* host_in, long long bytes);

/// Async H2D on the copy queue; event tagged as a tier copy.
LAIATH_API int laiath_gpu_memcpy_h2d_copy_queue_tiers(void* dst, const void* src, long long bytes);

/// Async D2H on the copy queue; event goes to the legacy list.
LAIATH_API int laiath_gpu_memcpy_d2h_copy_queue(void* host, const void* dev, long long bytes);

/// Non-blocking compute-queue barrier on tier copies only (list not drained).
LAIATH_API int laiath_gpu_depend_on_copies_tiers(void);

/// Host-blocking wait on all tier copies; drains the tier list.
LAIATH_API int laiath_gpu_copy_queue_wait_tiers(void);

/// Host-blocking wait on the whole copy queue; prunes completed events.
LAIATH_API int laiath_gpu_copy_queue_wait(void);

/// WP-PF8: lazy copy-only (BCS) queue init for the prefill staged H2D.
/// 0 ok, -1 no copy-only queue group, -2 init failed (latched).
LAIATH_API int laiath_gpu_prefill_bcs_init(int* ordinal, unsigned* index, unsigned* engines);

/// WP-PF8: async H2D on the BCS queue, event in the legacy list. after_compute != 0:
/// the copy waits on every compute command enqueued so far. -3 = no BCS queue.
LAIATH_API int laiath_gpu_memcpy_h2d_bcs(void* dst, const void* src, long long bytes, int after_compute);

/// Test introspection: pending events in the legacy (0) or tier (1) list.
LAIATH_API long long laiath_gpu_copy_events_pending(int which);

/// Device free memory bytes (ext_intel_free_memory), -1 if unsupported.
LAIATH_API long long laiath_gpu_device_free_bytes(void);

// ---------------------------------------------------------------------------
// dGPU SMoE tier ops (moe_tier_ops.cpp + event registry in gpu_runtime.cpp).
// All return 0 / -1, submit on the main in-order compute queue and never block,
// except laiath_gpu_event_wait_release.
// ---------------------------------------------------------------------------

/// One plane of the prefill SoA gather.
typedef struct { uint64_t src_off; uint64_t len; uint64_t dst_off; } LaiathGatherPlane;

/// For e in [0,n_experts), p in [0,n_planes): copy len_p bytes
/// src_tab[e]+src_off_p -> dst_base+dst_off_p+e*len_p. src_tab: host/shared USM
/// array of n_experts device-accessible pointers; it and every source must stay
/// valid until *out_event is released. planes (n_planes <= 16) copied at submit;
/// plane dst ranges must not overlap. *out_event: runtime-owned handle (0 when
/// nothing was submitted).
LAIATH_API int laiath_moe_prefill_gather_soa(const uint8_t* const* src_tab, int n_experts,
                                             const LaiathGatherPlane* planes, int n_planes,
                                             uint8_t* dst_base, uint64_t* out_event);

/// Host wait on a handle from laiath_moe_prefill_gather_soa, then release it.
/// ev == 0 -> no-op 0; unknown / already released handle -> -1.
LAIATH_API int laiath_gpu_event_wait_release(uint64_t ev);

/// Test introspection: number of live (unreleased) kernel event handles.
LAIATH_API long long laiath_gpu_kernel_events_live(void);

/// i in [0,n_total): b = table_layer[topk_idx[i]];
/// out_ptrs[p*n_total+i] = b + plane_offs[p] (0 when b == 0 or idx < 0);
/// hits_layer[idx] += 1 (atomic, skipped when hits_layer == NULL or b == 0).
/// plane_offs (n_planes <= 13) copied at submit. idx < E is the caller's contract.
/// out_ptrs holds n_planes * cap_total entries; n_total > cap_total -> -1, no write.
LAIATH_API int laiath_moe_resolve_expert_ptrs(const uint64_t* table_layer, const int32_t* topk_idx,
                                              int n_total, const uint64_t* plane_offs, int n_planes,
                                              uint64_t* out_ptrs, int cap_total, uint32_t* hits_layer);

/// laiath_moe_resolve_expert_ptrs + table-mode SMOE substitution (10-16 plan §2.3). Entry i
/// (token t = i / n_used) whose b = table_layer[topk_idx[i]] is non-zero and outside the VRAM
/// slab [vram_lo, vram_hi) may take the base of the first expert c among token t's ranks
/// n_used+1..16 (raw router_logits [n_total/n_used x n_experts], top-k set excluded, ties ->
/// lower id) with table_layer[c] in the slab, provided max(L_miss - S, 0) <= ln(1+max_alpha)
/// and max(S - L_c, 0) <= -ln(1-max_alpha) (S = rank n_used+1 logit; S == 0 or non-finite ->
/// no substitution). hits_layer counts the expert actually read: the substituted-in expert for
/// a substituted entry, else the requested one (zero substitutions: identical to
/// laiath_moe_resolve_expert_ptrs); topk_idx is not modified.
/// subs_layer / host_demand_layer (single u32 each, nullable): +1 per substituted entry / per
/// entry with b != 0 outside the slab. Zero substitutions -> out_ptrs byte-identical to
/// laiath_moe_resolve_expert_ptrs. -1 (no submit) on the base guards, null router_logits,
/// n_experts < 1, n_used outside [1, n_experts], n_total % n_used != 0, vram_lo > vram_hi,
/// max_alpha outside [0, 1), logits_stride not 0 and below n_experts.
/// logits_stride: token t's logits row is router_logits + t * logits_stride; 0 = n_experts
/// (every pre-existing caller passes 0 and is unchanged).
LAIATH_API int laiath_moe_resolve_expert_ptrs_smoe(const uint64_t* table_layer, const int32_t* topk_idx,
                                                   int n_total, const uint64_t* plane_offs, int n_planes,
                                                   uint64_t* out_ptrs, int cap_total, uint32_t* hits_layer,
                                                   const float* router_logits, int n_experts, int n_used,
                                                   int logits_stride, uint64_t vram_lo, uint64_t vram_hi, float max_alpha,
                                                   uint32_t* subs_layer, uint32_t* host_demand_layer);

/// table[idx[k]] = val[k] for k in [0,n), n <= 512, idx >= 0, in order (last
/// write wins); applied before any compute submission made after this call
/// returns. idx/val copied at submit.
LAIATH_API int laiath_moe_table_apply(uint64_t* table, const int32_t* idx, const uint64_t* val, int n);

/// 10-20 CPU expert export (plan §C1/§C3). One single-work-group kernel on the main queue:
/// (1) copies x_f32[seq_len*hidden] (device) to the desc's x; (2) slot s in [0,n_total)
/// (t = s / n_used, j = s % n_used, n_used = n_total / seq_len) is a CPU slot iff select != 0
/// and p0 = ptrs[s] (plane 0) is non-zero, outside [vram_lo, vram_hi) and outside
/// [ring_lo, ring_hi); CPU slots are written in ascending s as CpuExpSlot {t, j, topk_idx[s],
/// topk_wgt[s], planes[p] = ptrs[p*n_total+s] (p < n_planes, else 0)} and n_slots set;
/// (3) every plane of a CPU slot is set to 0 in ptrs; (4) system-scope fence, then desc->seq =
/// seq LAST. desc = CpuExpDescHdr (cpu/cpu_expert.h), host/shared USM; its seq_len/hidden must
/// equal the call's, n_total <= cap_slots, and its x holds >= seq_len*hidden floats (caller).
/// -1 (no submit) on null pointers, n_planes outside [1,13], seq_len < 1, hidden < 1,
/// n_total % seq_len != 0 or n_total < seq_len, lo > hi for either range, seq == 0, a non-host
/// desc or a header mismatch.
LAIATH_API int laiath_moe_cpu_export(uint64_t* ptrs, int n_planes, int n_total,
                                     const int32_t* topk_idx, const float* topk_wgt, const float* x_f32,
                                     int seq_len, int hidden,
                                     uint64_t vram_lo, uint64_t vram_hi, uint64_t ring_lo, uint64_t ring_hi,
                                     int select, void* desc, uint32_t seq);

/// 10-20 CPU expert combine (plan §C5): accum_bf16[i] = bf16_rne(f32(accum_bf16[i]) + y[i]) for
/// i < seq_len*hidden; y is read in place (host USM). -1 (no submit) on null / non-USM pointers,
/// hidden < 1 or seq_len < 1.
LAIATH_API int laiath_moe_cpu_combine(const float* y, uint16_t* accum_bf16, int hidden, int seq_len);

/// 12-16 WP-S1q6 (C-NULL) f32 combine: out[i] += y[i] (one f32 add) for i < seq_len*hidden on the main in-order
/// queue; y is read in place (any USM). -1 (no submit) on null / non-USM pointers, hidden < 1 or seq_len < 1.
LAIATH_API int laiath_moe_cpu_combine_f32(const float* y, float* out, int hidden, int seq_len);

// ---------------------------------------------------------------------------
// dGPU SMoE next-layer expert prefetch (moe_prefetch.cpp; 10-18 plan §3.3 v2, §3.4, §13).
// Overlay rule and worker pipeline: see the moe_prefetch.cpp header. Device pointers except
// `plan` (host USM); arguments are copied at the call; nothing blocks the host.
// ---------------------------------------------------------------------------

/// Create the prefetch side compute queue and the copy-engine queue (an in-order queue on a
/// copy-only engine ordinal). 0 = available; < 0 = no copy-only ordinal / creation failed
/// (the engine prints `table prefetch off reason=no_copy_engine`; there is no EU fallback).
/// Engine thread. laiath_moe_prefetch_stage calls it on first use.
LAIATH_API int laiath_moe_prefetch_init(void);

/// After a successful init: 0 = the copy engine is the one g_copy_queue's tier copies share
/// (the copy-only ordinal has one engine), 1 = a distinct engine index; -1 = not initialized.
LAIATH_API int laiath_moe_prefetch_tier_engine(void);

/// Stage target layer T: records a main-queue marker and queues a job for the prefetch worker
/// (select on the worker host after the marker and the previous same-parity job's publish; copies + 8-byte
/// READY writes on the copy-engine queue). Never blocks. pred_idx/pred_wgt [n_tok x n_used]
/// (n_tok * n_used <= 64; 0 -> no-op 0), table_layer[E] (pred_idx < E is the caller's
/// contract), tags[2p], used[2p], plan = HOST-accessible USM [4p] u64 mirror ([src(2p),
/// ready_tag(2p)], else -1), slots[2p * slot_bytes], pf[4]; 1 <= p <= 8, parity in {0,1},
/// gen != 0, key_base <= 2^31 - 1. rc 0 = queued; 1 = skipped (job FIFO full: nothing
/// queued, tags untouched); -1 = rejected / error; -2 = latched off (worker error or drain
/// timeout). Every planned source and every buffer above must stay valid until a
/// laiath_moe_prefetch_drain returns 0 (never freed after a drain returned 1). A job that
/// fails after its select leaves PENDING tags unpublished (never used by a patch).
/// min_wgt (plan §12.4): a predicted key whose summed weight w < min_wgt (strict, IEEE: NaN
/// w / NaN min_wgt drop nothing) is not staged; 0.0 = v1 for non-negative weights. A job whose
/// successor job's marker already completed when the worker pops it is shed (I13: nothing
/// written, counted in the test stats).
typedef struct {
    const uint64_t* table_layer;
    const int32_t*  pred_idx;
    const float*    pred_wgt;
    uint64_t*       tags;
    uint32_t*       used;
    uint64_t*       plan;
    uint8_t*        slots;
    uint32_t*       pf;
    uint64_t        n_tok;
    uint64_t        n_used;
    uint64_t        vram_lo;
    uint64_t        vram_hi;
    uint64_t        slot_bytes;
    uint64_t        p;
    uint64_t        parity;
    uint32_t        key_base;
    uint32_t        gen;
    float           min_wgt;  /* appended last (WP-Ob) */
} LaiathPrefetchStage;
LAIATH_API int laiath_moe_prefetch_stage(const LaiathPrefetchStage* s);

/// Main queue, in order after the resolve: ptrs plane layout as laiath_moe_resolve_expert_ptrs
/// (ptrs + p * n_total, n_total <= cap_total, 1 <= n_planes <= 13). Writes only ptrs of
/// re-pointed entries, used[] and pf[1] / pf[2].
typedef struct {
    uint64_t*       ptrs;
    const int32_t*  topk_idx;
    const uint64_t* plane_offs;
    const uint64_t* tags;
    uint32_t*       used;
    const uint8_t*  slots;
    uint32_t*       pf;
    uint64_t        n_total;
    uint64_t        cap_total;
    uint64_t        n_planes;
    uint64_t        vram_lo;
    uint64_t        vram_hi;
    uint64_t        slot_bytes;
    uint64_t        p;
    uint64_t        parity;
    uint32_t        key_base;
    uint32_t        gen;
} LaiathPrefetchPatch;
LAIATH_API int laiath_moe_prefetch_patch(const LaiathPrefetchPatch* s);

/// Drain (plan §3.3 I7, §13.3 I11): returns 0 once every job queued before the call was
/// processed (or discarded by the latch) and the side and copy-engine queues are idle (0 at
/// once when no job was ever queued); returns 1 after PF_DRAIN_BOUND_MS = 1000 ms (prefetch
/// latched off, `reason=drain_timeout` printed; the caller must never free the ring / plan /
/// tag memory afterwards). Any thread.
LAIATH_API int laiath_moe_prefetch_drain(void);

/// TEST ONLY (never called by production code). Bit 0 drop the main-queue marker (captured at
/// the stage call), bit 1 make laiath_moe_prefetch_drain a no-op, bit 2 HOLD_WORKER: the worker
/// blocks before its next item (job or drain fence) while set, bit 3 HOLD_MID: the worker
/// blocks between a select's completion and its copies while set, bit 4 host gate on the MAIN
/// queue before every following laiath_moe_prefetch_test_hash reader (cleared bits open the
/// gates), bit 5 EU copy: the job copies with a kernel on the side compute queue and publishes
/// with a side-queue kernel (V12 row=neg), bits 8..31 slow EU copy (implies bit 5): each copy
/// work-item first spins (flags >> 8) * 256 LCG iterations. Bits 0, 5, 8..31 are captured per
/// job at the stage call; bits 2, 3 are read live by the worker.
#define LAIATH_PF_TEST_DROP_MARKER 1u
#define LAIATH_PF_TEST_DROP_DRAIN  2u
#define LAIATH_PF_TEST_HOLD_WORKER 4u
#define LAIATH_PF_TEST_HOLD_PRE    LAIATH_PF_TEST_HOLD_WORKER  /* v1 name */
#define LAIATH_PF_TEST_HOLD_MID    8u
#define LAIATH_PF_TEST_HOLD_MAIN   16u
#define LAIATH_PF_TEST_EU_COPY     32u
/* bit 6 RECORD (read live by the worker): record each copy-engine slot copy and the last publish
   (laiath_moe_prefetch_test_times / _copy_busy, V12 row=engine). */
#define LAIATH_PF_TEST_RECORD      64u
/* bit 7 PRE_FIX_SUBMIT (read live; V12 row=stress_neg child only): the process-wide Level Zero
   submission lock (WP-I5) is bypassed, restoring the 10-19 two-thread deadlock path. */
#define LAIATH_PF_TEST_PRE_FIX_SUBMIT 128u
LAIATH_API int laiath_moe_prefetch_test_set_flags(uint32_t flags);
/// TEST ONLY: 1 = the Level Zero submission lock is installed and in effect, 0 = pre-fix path.
LAIATH_API int laiath_moe_prefetch_test_submit_path(void);

/// TEST ONLY (V12): main-queue empty stamp kernel (recorded); 1 = the last recorded copy-engine
/// publish has not completed; device (start, end) ns pairs of the recorded events (kind 0 slot
/// copies, 1 stamps), taken and cleared, min(count, max_pairs) written, returns the count.
LAIATH_API int laiath_moe_prefetch_test_stamp(void);
LAIATH_API int laiath_moe_prefetch_test_copy_busy(void);
LAIATH_API int laiath_moe_prefetch_test_times(int kind, uint64_t* out, int max_pairs);
/// TEST ONLY: per processed job (RECORD) host ns: pop, marker + I4 wait done, reads done, table done,
/// submitted; taken and cleared, 5 values per job, returns the job count.
LAIATH_API int laiath_moe_prefetch_test_phases(uint64_t* out, int max_jobs);

/// TEST ONLY: worker counters of the current runtime instance; writes min(n, 11) values:
/// queued, skipped (rc 1), done (jobs processed, shed or discarded), discarded, copies, copy
/// bytes, publishes, latch bits (1 error, 2 drain timeout), jobs in FIFO, worker started, shed
/// (I13). Returns the count written.
LAIATH_API int laiath_moe_prefetch_test_stats(uint64_t* out, int n);

/// TEST ONLY reader (main queue): out[p * n_total + i] = sum_k mix64(w_k ^ (k * C1 + C2)) over
/// the 8-byte words of [ptrs[p * n_total + i], + plane_len[p]) (0 for a null / unaligned
/// pointer), after each work-item spins `spin` LCG iterations. plane_len % 8 == 0.
LAIATH_API int laiath_moe_prefetch_test_hash(const uint64_t* ptrs, int n_total, const uint64_t* plane_len,
                                             int n_planes, uint32_t spin, uint64_t* out);

/// Verify-dev hash (plan §13.1), MAIN queue, no dependency on another queue: out[i] = the word
/// hash above of [ptrs[i], + bytes) (0 for a null / unaligned pointer). ptrs: device-accessible
/// u64[n] (slot or source pointers); out: DEVICE USM u64[n] (written with atomics after a
/// memset on the same queue). bytes % 8 == 0, bytes > 0. 0 = enqueued, -1 = rejected / error.
LAIATH_API int laiath_moe_prefetch_hash_slots(const uint64_t* ptrs, int n, uint64_t bytes, uint64_t* out);

// ---------------------------------------------------------------------------
// Dequant-Matvec Kernels
// ---------------------------------------------------------------------------

/// Q8_0 dequant-matvec: output[nrows] = W_q8[nrows, ncols] × input[ncols]
/// weight, input, output must be device pointers.
LAIATH_API int laiath_dequant_matvec_q8_0(
    const void* weight, const float* input, float* output,
    int nrows, int ncols);

/// Q4_0 dequant-matvec.
LAIATH_API int laiath_dequant_matvec_q4_0(
    const void* weight, const float* input, float* output,
    int nrows, int ncols);

/// Q4_K dequant-matvec.
LAIATH_API int laiath_dequant_matvec_q4_k(
    const void* weight, const float* input, float* output,
    int nrows, int ncols);

/// Q5_K dequant-matvec.
LAIATH_API int laiath_dequant_matvec_q5_k(
    const void* weight, const float* input, float* output,
    int nrows, int ncols);

/// ESIMD Q5_K dense dequant-matvec (block_load + SIMD dequant, fast path).
/// Avoids async-lifetime page fault that scalar Q5_K triggers with layer offload.
LAIATH_API int laiath_esimd_dequant_matvec_q5_k(
    const void* weight, const float* input, float* output,
    int nrows, int ncols);

/// Q6_K dequant-matvec.
LAIATH_API int laiath_dequant_matvec_q6_k(
    const void* weight, const float* input, float* output,
    int nrows, int ncols);

/// Q6_K batched dequant-matvec for MoE down projection (Qwen3.6).
/// Each batch uses weight_base + expert_indices[batch] * expert_stride and
/// input_base + batch * ncols. Output: [n_batch * rows_per_batch] contiguous.
LAIATH_API int laiath_dequant_matvec_q6_k_batched(
    const void* weight_base, const int* expert_indices, long long expert_stride,
    const float* input_base, float* output,
    int rows_per_batch, int ncols, int n_batch);

/// ESIMD Q6_K dequant-matvec (block_load + SIMD dequant, higher BW).
LAIATH_API int laiath_esimd_dequant_matvec_q6_k(
    const void* weight, const float* input, float* output,
    int nrows, int ncols);


/// SOA "AOS-parity" scalar matvec for K-quants + Q8_0. These mirror the
/// AOS scalar `kernel_dequant_matvec_q*` implementations bit-for-bit — same
/// per-block math, same warp reduction order — but read (d, dmin, scales,
/// qh, qs) from separate SOA arrays. Bit-identical output to the AOS kernels
/// when inputs are the same, so replacing the AOS dispatch with these in
/// prefill does not disturb the MTP accept rate. Enables the non-MoE
/// K-quant source arenas to be freed after SOA conversion.
///
/// `input` is `const float*` to match the AOS kernel's signature exactly.
/// Its precision is whatever the caller wrote (typically bf16-rounded f32
/// under `LAIATH_BF16_ACT=1`); these kernels do not claim or enforce f32
/// precision semantics.
LAIATH_API int laiath_dequant_matvec_q4_k_soa_aosparity(
    const void* d_base,
    const void* dmin_base,
    const void* scales_base,
    const void* qs_base,
    const float* input, float* output,
    int nrows, int ncols);
/// One Q4_K SoA weight tensor of a segmented m=1 GEMV (d/dmin are fp16 planes).
typedef struct {
    const uint8_t* d;
    const uint8_t* dmin;
    const uint8_t* sc;
    const uint8_t* qs;
    float* out;
    int rows;
} LaiathQ4kSeg;
/// Up to 4 Q4_K SoA tensors sharing one f32 input, one launch. Equals one
/// laiath_dequant_matvec_q4_k_soa_aosparity call per segment bit for bit
/// when each of those lands on the m=1 fast path. Accepts only ncols == 2048,
/// 1 <= n_segs <= 4, rows % 16 == 0, sc 4 B / qs 16 B / input 16 B aligned;
/// otherwise returns non-zero and launches nothing (caller falls back).
LAIATH_API int laiath_dequant_matvec_q4_k_soa_m1_seg(
    const LaiathQ4kSeg* segs, int n_segs, const float* input, int ncols);
/// WP-R6-QKV: one layer's attention Q/K(/V) projections in ONE launch, bit-equal to the three separate
/// laiath_dequant_matvec_q4_k_soa_aosparity m=1 calls (Q 2048x2048 on the q4kk K-split body, K/V 256x2048 on the
/// one-thread-per-row body). segs[0] = Q (rows == 2048), segs[1..] = K (and V) with rows % 16 == 0.
/// Accepts only ncols == 2048, 1 <= n_segs <= 4, sc 4 B / qs 16 B / input 16 B aligned; otherwise returns non-zero
/// and launches nothing (caller runs the separate calls).
LAIATH_API int laiath_dequant_matvec_q4_k_soa_m1_qkv_seg(
    const LaiathQ4kSeg* segs, int n_segs, const float* input, int ncols);
LAIATH_API int laiath_dequant_matvec_q5_k_soa_aosparity(
    const void* d_base,
    const void* dmin_base,
    const void* scales_base,
    const void* qh_base,
    const void* qs_base,
    const float* input, float* output,
    int nrows, int ncols);

/// ESIMD SOA clone of `laiath_esimd_dequant_matvec_q6_k` — same ESIMD
/// structure (VL=512, ROWS=4, 8 rotating accumulators, SLM reduction)
/// and same inner compute, only the byte-load base pointers differ
/// (SOA ql/qh/sc/d row pointers instead of AOS blk+offset). Bit-identical
/// output to the AOS ESIMD kernel.
LAIATH_API int laiath_esimd_dequant_matvec_q6_k_soa_aosparity(
    const void* ql_base,
    const void* qh_base,
    const void* scales_base,
    const void* d_base,
    const float* input, float* output,
    int nrows, int ncols);

/// Caller-role flag of `laiath_esimd_dequant_matvec_q6_k_soa_aosparity_ex`: the caller is the llama-arch lm_head
/// (MiniCPM5-2B). It enables the <8,1> K-split lm_head config at ncols 2048 (REORDER numerics, WP-R6-LM). Mirrored by
/// `laiath_kernels::dequant::Q6K_M1_FLAG_LM_HEAD` (a Rust unit test checks this line).
#define Q6K_M1_FLAG_LM_HEAD 1
/// Same as the role-free entry above (which is this with flags = 0), plus a caller-role `flags` word. Unknown bits: -1, no launch.
LAIATH_API int laiath_esimd_dequant_matvec_q6_k_soa_aosparity_ex(
    const void* ql_base,
    const void* qh_base,
    const void* scales_base,
    const void* d_base,
    const float* input, float* output,
    int nrows, int ncols, int flags);

/// WP-PF4K m-grid variants: input [m, ncols], output [m, nrows], one launch.
/// Per token, bit-identical to the m=1 entry above for the same arguments.
/// Return non-zero (no launch) for any (shape, alignment) where the m=1 entry
/// would pick a kernel these do not copy; the caller then loops the m=1 entry.
LAIATH_API int laiath_dequant_matvec_q4_k_soa_aosparity_m(
    const void* d_base, const void* dmin_base, const void* scales_base, const void* qs_base,
    const float* input, float* output, int nrows, int ncols, int m);
LAIATH_API int laiath_esimd_dequant_matvec_q6_k_soa_aosparity_m(
    const void* ql_base, const void* qh_base, const void* scales_base, const void* d_base,
    const float* input, float* output, int nrows, int ncols, int m);
/// TEST ONLY: device ns of the last command on the main queue (-1 if none).
LAIATH_API long long laiath_test_last_kernel_device_ns(void);
/// TEST ONLY: force enable_profiling on the product queues created from now on (call before
/// laiath_gpu_init; default off, env LAIATH_QUEUE_PROFILING=1 does the same). 0 ok, -1 if queues
/// already exist with the other setting. Needed by laiath_test_last_kernel_device_ns and
/// laiath_moe_prefetch_test_times(1, ...).
LAIATH_API int laiath_test_set_queue_profiling(int on);

/// ESIMD SOA Q8_0 "aosparity" clone of `laiath_esimd_dequant_matvec_q8_0`.
/// Same per-block `sum += d * dot(w*x)` math and same scalar accumulator
/// as AOS — bit-identical output. Reads (scales, values) from SOA arrays
/// instead of interleaved AOS blocks. Distinct from the existing
/// `laiath_esimd_dequant_matvec_q8_0_soa` which uses 8 rotating partial
/// sums for throughput and does NOT produce the same bit pattern.
LAIATH_API int laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd(
    const void* scales_base,
    const void* values_base,
    const float* input, float* output,
    int nrows, int ncols);

/// Decode m=1 Q8_0 SOA matvec (same layout/contract as the aosparity entry),
/// K-split + rows-per-thread (esimd_q8_0_matvec_decode_m1_soa.cpp). Reorders
/// the reduction (not bit-identical to aosparity; fixed order, deterministic).
/// ncols 2304/3072 tuned; other ncols fall back to the aosparity kernel.
LAIATH_API int laiath_q8_0_matvec_decode_m1_soa(
    const void* scales_base,
    const void* values_base,
    const float* input, float* output,
    int nrows, int ncols);

/// m-row case of laiath_q8_0_matvec_decode_m1_soa (same .cpp): input f32 [m][ncols], output f32 [m][nrows],
/// m in 1..=16. Output row j is bit-identical to the m1 call on input row j (one weight read per launch for
/// all m rows). Non-tuned ncols, nrows < 4 and m == 1 run the m1 entry per row. Returns -4 on a bad shape or m.
LAIATH_API int laiath_q8_0_matvec_decode_m_soa(
    const void* scales_base,
    const void* values_base,
    const float* input, float* output,
    int nrows, int ncols, int m);

/// VECTOR-ACCUMULATE variant of the Q8_0 SOA aosparity kernel (round-2
/// LAIATH_AOSPARITY_VECACC). Per-block per-lane FMA into a running
/// simd<float,32> acc_vec, ONE final reduce — shorter per-block critical path
/// than the scalar-accumulate kernel above. Intentionally a DIFFERENT (but
/// still device-fixed) bit pattern; device-independence is preserved.
LAIATH_API int laiath_esimd_dequant_matvec_q8_0_soa_aosparity_vecacc_esimd(
    const void* scales_base,
    const void* values_base,
    const float* input, float* output,
    int nrows, int ncols);

/// ESIMD Q8_0 dequant-matvec (block_load + SIMD dequant).
LAIATH_API int laiath_esimd_dequant_matvec_q8_0(
    const void* weight, const float* input, float* output,
    int nrows, int ncols);

/// ESIMD Q8_0 SOA dequant-matvec (aligned block_load, SOA layout).
/// scales: fp16[], contiguous [nrows * blocks_per_row] scales (2 bytes each).
/// values: int8[], contiguous [nrows * blocks_per_row * 32] quantized values.
/// Both pointers must be device pointers from a Q8SoaWeight conversion.
LAIATH_API int laiath_esimd_dequant_matvec_q8_0_soa(
    const void* scales, const void* values,
    const float* input, float* output,
    int nrows, int ncols);

/// ESIMD Q8_0 SOA dequant-matvec, bf16 input → f32 output (Phase-2 step 1).
/// Used on the Q4_K_M FA attn_k/v decode path (seq_q=1).
LAIATH_API int laiath_esimd_dequant_matvec_q8_0_soa_bf16in(
    const void* scales, const void* values,
    const uint16_t* input, float* output,
    int nrows, int ncols);

/// ESIMD Q8_0 SOA dequant-matvec, bf16 input → bf16 output (bf16io variant).
/// Same math as _bf16in but stores the f32 result as bf16 (RTE rounding).
/// Eliminates the separate f32_to_bf16_copy kernel launch after the GEMV
/// in the GDN bf16 decode path.
LAIATH_API int laiath_esimd_dequant_matvec_q8_0_soa_bf16io(
    const void* scales, const void* values,
    const uint16_t* input, uint16_t* output,
    int nrows, int ncols);

/// ESIMD Q8_0 SOA dequant-matvec, bf16 input → f32 output, multi-M variant
/// (Phase-2 step 1). `input` is [m, ncols] bf16 row-major, `output` is
/// [m, nrows] f32 row-major. Loads weight ONCE per K-chunk and fans out M
/// activation rows; per-(row, m) result matches the seq=1 kernel called M
/// times. `m` must be in [1, 32]; m=1 forwards to the seq=1 kernel; m in
/// [16, 32] is one launch whose rows equal the <= 15-row leaves bit for bit.
LAIATH_API int laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m(
    const void* scales, const void* values,
    const uint16_t* input, float* output,
    int nrows, int ncols, int m);

/// ESIMD Q8_0 SOA dequant-matvec, bf16 input → bf16 output, multi-M variant.
/// Same math as _bf16in_m but stores the f32 result as bf16 (RTE rounding).
/// M=1 forwards to the seq=1 _bf16io kernel.
LAIATH_API int laiath_esimd_dequant_matvec_q8_0_soa_bf16io_m(
    const void* scales, const void* values,
    const uint16_t* input, uint16_t* output,
    int nrows, int ncols, int m);

/// ESIMD Q8_0 SOA batched-per-expert down projection (f32 input).
/// Replaces the per-expert per-token `laiath_esimd_dequant_matvec_q8_0` loop
/// in `laiath_moe_fused_int4` / `laiath_moe_fused_q4km_m` for the 3 Q5_K_M
/// layers with Q8_0 routed-down. Mirrors the Q6_K perbatch kernel pattern.
///
/// scales: fp16[n_experts * nrows * blocks_per_row] (per-block, 1 fp16/block)
/// values: int8[n_experts * nrows * blocks_per_row * 32] (per-block, 32 int8/block)
/// expert_indices: [n_batch] — one expert per batch slot.
/// input:  [n_batch, ncols] f32 row-major.
/// output: [n_batch * nrows] f32.
LAIATH_API int laiath_esimd_dequant_matvec_q8_0_soa_batched_perbatch(
    const void* scales, const void* values,
    const int* expert_indices,
    const float* input, float* output,
    int nrows, int ncols, int n_batch);

/// Multi-M variant for MTP verify path. Dispatches m * n_batch * nrows work
/// items; decomposes global_row into (tok, batch, local_row). expert_indices
/// is [m * n_batch] flat; input is [m * n_batch, ncols] f32; output is
/// [m * n_batch * nrows] f32.
LAIATH_API int laiath_esimd_dequant_matvec_q8_0_soa_batched_perbatch_m(
    const void* scales, const void* values,
    const int* expert_indices,
    const float* input, float* output,
    int nrows, int ncols, int n_batch, int m);

/// ESIMD Q6_K SOA dequant-matvec, bf16 input → f32 output (Phase-2 step 2,
/// task 04-28-q4km-fast-decode-mtp). Used on the Q4_K_M decode path:
///   * GDN attn_qkv        [8192, 2048] (all 40 layers)
///   * FA  attn_q (half)   [8192, 2048] (5 of 10 FA layers — Q6_K half)
///   * MoE shexp down      [2048,  512] (Q6_K half × 20 layers)
///   * LM head             [248320, 2048]
/// SOA layout per K-080 (deleted, no replacement -- see issue #1177) §5 (produced by `split_q6k_to_soa` in
/// `weights_int4.rs`):
///   ql:     u8  [total_blocks * 128]  (low 4 bits)
///   qh:     u8  [total_blocks *  64]  (upper 2 bits, 4 weights per byte)
///   scales: i8  [total_blocks *  16]  (16 SIGNED sub-block scales)
///   d:      fp16[total_blocks]        (super-block scale)
LAIATH_API int laiath_esimd_dequant_matvec_q6_k_soa_bf16in(
    const void* ql, const void* qh,
    const void* scales, const void* d,
    const uint16_t* input, float* output,
    int nrows, int ncols);

/// ESIMD Q6_K SOA dequant-matvec, bf16 input → bf16 output (bf16io variant).
/// Same math as _bf16in but stores the f32 result as bf16 (RTE rounding).
/// Eliminates the separate f32_to_bf16_copy kernel launch after the GEMV
/// in the GDN bf16 decode path.
LAIATH_API int laiath_esimd_dequant_matvec_q6_k_soa_bf16io(
    const void* ql, const void* qh,
    const void* scales, const void* d,
    const uint16_t* input, uint16_t* output,
    int nrows, int ncols);

/// ESIMD Q6_K SOA dequant-matvec, bf16 input → f32 output, multi-M variant.
/// `input` [m, ncols] bf16 row-major → `output` [m, nrows] f32 row-major.
/// Loads weight ONCE per K-chunk; per-(row, m) bit-identical to seq=1 × M.
/// `m` ∈ [1, 15]; m=1 forwards to the seq=1 kernel.
LAIATH_API int laiath_esimd_dequant_matvec_q6_k_soa_bf16in_m(
    const void* ql, const void* qh,
    const void* scales, const void* d,
    const uint16_t* input, float* output,
    int nrows, int ncols, int m);

/// ESIMD Q6_K SOA dequant-matvec, bf16 input → bf16 output, multi-M variant.
/// Same math as _bf16in_m but stores the f32 result as bf16 (RTE rounding).
/// M=1 forwards to the seq=1 _bf16io kernel.
LAIATH_API int laiath_esimd_dequant_matvec_q6_k_soa_bf16io_m(
    const void* ql, const void* qh,
    const void* scales, const void* d,
    const uint16_t* input, uint16_t* output,
    int nrows, int ncols, int m);

/// ESIMD Q4_K SOA dequant-matvec, bf16 input → f32 output (Phase-2 step 4).
/// SOA layout per K-080 (deleted, no replacement -- see issue #1177) §3: d (fp16), dmin (fp16), scales (12 B packed),
/// qs (128 B nibble-packed). 144 B/block = 4.5 BPW.
LAIATH_API int laiath_esimd_dequant_matvec_q4_k_soa_bf16in(
    const void* d, const void* dmin,
    const void* scales, const void* qs,
    const uint16_t* input, float* output,
    int nrows, int ncols);

/// ESIMD Q4_K SOA dequant-matvec, bf16 input → bf16 output (bf16io variant).
/// Same math as _bf16in but stores the f32 result as bf16 (RTE rounding).
/// Eliminates the separate f32_to_bf16_copy kernel launch after the GEMV
/// in the GDN bf16 decode path.
LAIATH_API int laiath_esimd_dequant_matvec_q4_k_soa_bf16io(
    const void* d, const void* dmin,
    const void* scales, const void* qs,
    const uint16_t* input, uint16_t* output,
    int nrows, int ncols);

/// ESIMD Q4_K SOA dequant-matvec, bf16 input → f32 output, multi-M variant.
/// `input` [m, ncols] bf16 row-major → `output` [m, nrows] f32 row-major.
/// `m` ∈ [1, 15]; m=1 forwards to the seq=1 kernel.
LAIATH_API int laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m(
    const void* d, const void* dmin,
    const void* scales, const void* qs,
    const uint16_t* input, float* output,
    int nrows, int ncols, int m);

/// ESIMD Q4_K SOA dequant-matvec, bf16 input → bf16 output, multi-M variant.
/// Same math as _bf16in_m but stores the f32 result as bf16 (RTE rounding).
/// M=1 forwards to the seq=1 _bf16io kernel.
LAIATH_API int laiath_esimd_dequant_matvec_q4_k_soa_bf16io_m(
    const void* d, const void* dmin,
    const void* scales, const void* qs,
    const uint16_t* input, uint16_t* output,
    int nrows, int ncols, int m);

/// Fused Q4_K SOA alpha+beta projection (GDN), bf16 in → f32 out, multi-M.
/// ONE launch computes both projections (which=group/nrows selects a/b),
/// mirroring the reference f32 `_m_esimd_k32_ab` grid. Output within K-quant
/// tolerance of two separate _bf16in_m calls (block-granular K-split differs).
LAIATH_API int laiath_esimd_dequant_matvec_q4_k_soa_ab_bf16in_m(
    const void* a_d, const void* a_dmin, const void* a_scales, const void* a_qs,
    const void* b_d, const void* b_dmin, const void* b_scales, const void* b_qs,
    const uint16_t* input, float* alpha_out, float* beta_out,
    int nrows, int ncols, int m);

/// Fused Q4_K SOA alpha+beta projection (GDN), bf16 in → bf16 out, multi-M.
/// bf16-out (RTE) twin of _ab_bf16in_m; for the batched-decode call site.
LAIATH_API int laiath_esimd_dequant_matvec_q4_k_soa_ab_bf16io_m(
    const void* a_d, const void* a_dmin, const void* a_scales, const void* a_qs,
    const void* b_d, const void* b_dmin, const void* b_scales, const void* b_qs,
    const uint16_t* input, uint16_t* alpha_out, uint16_t* beta_out,
    int nrows, int ncols, int m);

/// Chunked Q4_K GGEMV for MoE prefill: one submit covers all active experts.
/// Replaces the per-expert launch loop in the K-quant MoE Option A hybrid.
/// `chunks` is [num_chunks, 3] int32 device array of {eid, t0, nt} triples.
/// nt must be ≤ M_MAX=15 per chunk; caller splits larger per-expert nt.
LAIATH_API int laiath_esimd_ggemv_q4_k_soa_bf16io_chunked(
    const void* chunks_i32, int num_chunks,
    const void* d, const void* dmin,
    const void* scales, const void* qs,
    const uint16_t* input, uint16_t* output,
    int nrows, int ncols, int m_max_hint);

/// Chunked Q5_K GGEMV for MoE prefill — same contract as Q4_K variant,
/// plus the qh bit-plane (32 B/super-block per expert).
LAIATH_API int laiath_esimd_ggemv_q5_k_soa_bf16io_chunked(
    const void* chunks_i32, int num_chunks,
    const void* d, const void* dmin,
    const void* scales, const void* qh, const void* qs,
    const uint16_t* input, uint16_t* output,
    int nrows, int ncols, int m_max_hint);

/// ESIMD Q5_K SOA dequant-matvec, bf16 input → f32 output (Phase-2 step 3).
/// SOA layout per K-080 (deleted, no replacement -- see issue #1177) §4: d (fp16), dmin (fp16), scales (12 B packed),
/// qh (32 B high bits, raw), qs (128 B nibble-packed). 176 B/block = 5.5 BPW.
LAIATH_API int laiath_esimd_dequant_matvec_q5_k_soa_bf16in(
    const void* d, const void* dmin,
    const void* scales, const void* qh, const void* qs,
    const uint16_t* input, float* output,
    int nrows, int ncols);

/// ESIMD Q5_K SOA dequant-matvec, bf16 input → bf16 output (bf16io variant).
/// Same math as _bf16in but stores the f32 result as bf16 (RTE rounding).
/// Eliminates the separate f32_to_bf16_copy kernel launch after the GEMV
/// in the GDN bf16 decode path.
LAIATH_API int laiath_esimd_dequant_matvec_q5_k_soa_bf16io(
    const void* d, const void* dmin,
    const void* scales, const void* qh, const void* qs,
    const uint16_t* input, uint16_t* output,
    int nrows, int ncols);

/// ESIMD Q5_K SOA dequant-matvec, bf16 input → f32 output, multi-M variant.
/// `input` [m, ncols] bf16 row-major → `output` [m, nrows] f32 row-major.
/// `m` ∈ [1, 15]; m=1 forwards to the seq=1 kernel.
LAIATH_API int laiath_esimd_dequant_matvec_q5_k_soa_bf16in_m(
    const void* d, const void* dmin,
    const void* scales, const void* qh, const void* qs,
    const uint16_t* input, float* output,
    int nrows, int ncols, int m);

/// ESIMD Q5_K SOA dequant-matvec, bf16 input → bf16 output, multi-M variant.
/// Same math as _bf16in_m but stores the f32 result as bf16 (RTE rounding).
/// M=1 forwards to the seq=1 _bf16io kernel.
LAIATH_API int laiath_esimd_dequant_matvec_q5_k_soa_bf16io_m(
    const void* d, const void* dmin,
    const void* scales, const void* qh, const void* qs,
    const uint16_t* input, uint16_t* output,
    int nrows, int ncols, int m);

// ---------------------------------------------------------------------------
// Element-wise Kernels
// ---------------------------------------------------------------------------

/// RMSNorm: dst[i] = x[i] * rsqrt(mean(x^2) + eps) * weight[i]
/// x, weight, dst are device pointers. x/dst are [nrows, ncols], weight is [ncols].
LAIATH_API int laiath_rms_norm(
    const float* x, const float* weight, float* dst,
    int nrows, int ncols, float eps);

/// SiLU activation: dst[i] = x[i] / (1 + exp(-x[i]))
LAIATH_API int laiath_silu(const float* x, float* dst, int n);

/// Element-wise add: dst[i] = a[i] + b[i]
LAIATH_API int laiath_add(const float* a, const float* b, float* dst, int n);

/// Element-wise mul: dst[i] = a[i] * b[i]
LAIATH_API int laiath_mul(const float* a, const float* b, float* dst, int n);

/// SwiGLU: dst[i] = silu(gate[i]) * up[i]
LAIATH_API int laiath_swiglu(const float* gate, const float* up, float* dst, int n);

/// Softmax (row-wise): dst[i] = exp(x[i] - max) / sum(exp(x[j] - max))
/// x, dst are device [nrows, ncols]. Each row independently normalized.
LAIATH_API int laiath_softmax(const float* x, float* dst, int nrows, int ncols);
/// S4 perf r4 (F1): dst[t][c] = softmax over c of (src[c*m + t] * scale), src [ns][m], dst [m][ns].
/// Bitwise equal per row to transpose_htd_to_thd(src,tmp,ns,m,1) + esimd_mul_scalar(tmp,scale) +
/// laiath_softmax(tmp,dst,m,ns). src and dst must not overlap (-4).
LAIATH_API int laiath_softmax_cols_scaled(const float* src, float* dst, int m, int ns, float scale);

/// RoPE (NeoX-style): apply rotary position embedding with partial rotation.
/// x: device [n_tokens * n_heads, head_dim], positions: device [n_tokens]
/// n_rot dims are rotated, remaining dims passed through.
LAIATH_API int laiath_rope_neox(
    const float* x, float* dst, const int* positions,
    int n_tokens, int n_heads, int head_dim, int n_rot, float theta_base);

/// Sigmoid: dst[i] = 1 / (1 + exp(-x[i]))
LAIATH_API int laiath_sigmoid(const float* x, float* dst, int n);

// ESIMD element-wise ops (block_load vectorized)
LAIATH_API int laiath_esimd_add(const float* a, const float* b, float* dst, int n);
LAIATH_API int laiath_esimd_mul(const float* a, const float* b, float* dst, int n);
LAIATH_API int laiath_esimd_silu(const float* x, float* dst, int n);
LAIATH_API int laiath_esimd_sigmoid(const float* x, float* dst, int n);
// dst = sigmoid(gate) * x in one launch (gate not overwritten).
LAIATH_API int laiath_esimd_sigmoid_mul(const float* gate, const float* x, float* dst, int n);
// dst = f32_to_bf16_copy(sigmoid_mul(gate, x)) bit for bit, one launch; no f32 write.
LAIATH_API int laiath_esimd_sigmoid_mul_bf16out(const float* gate, const float* x, uint16_t* dst, int n);
// S4 perf r4 (F3): dst = sigmoid_mul(gate, bf16_to_f32_copy(x)) bit for bit, one launch; dst must not overlap x.
LAIATH_API int laiath_esimd_sigmoid_mul_bf16in(const float* gate, const uint16_t* x, float* dst, int n);
// laiath_fused_add_rms_norm_bf16 plus normed_f32[i] = (float)normed[i] exactly (bits << 16).
LAIATH_API int laiath_fused_add_rms_norm_bf16_f32out(uint16_t* hidden, const uint16_t* attn_out,
                                                     const float* weight, uint16_t* normed,
                                                     float* normed_f32, int nrows, int ncols, float eps);
// f32_to_bf16_copy(add_f32 -> add_bf16) then laiath_fused_add_rms_norm_bf16_f32out
// bit for bit, one launch (add_bf16 always written). ncols % 64 != 0 returns non-zero.
LAIATH_API int laiath_fused_add_rms_norm_f32add_bf16_f32out(uint16_t* hidden, const float* add_f32,
                                                            const float* weight, uint16_t* normed,
                                                            float* normed_f32, uint16_t* add_bf16,
                                                            int nrows, int ncols, float eps);
// dst[t,i] = sum_j w[t*k+j]*src[(t*k+j)*n+i] (+ add[t*n+i]); optional bf16 mirror.
LAIATH_API int laiath_moe_weighted_sum_f32_m(const float* src, const float* w, const float* add,
                                             float* dst, uint16_t* dst_bf16, int m, int k, int n);
// Same as laiath_moe_weighted_sum_f32_m but reads src row row_idx[t*k+j] (non-null, else -4).
LAIATH_API int laiath_moe_weighted_sum_f32_m_rows(const float* src, const int* row_idx,
                                                  const float* w, const float* add, float* dst,
                                                  uint16_t* dst_bf16, int m, int k, int n);
// Gemma 4 grouped MoE at T rows (esimd_moe_batched.cpp, element_wise_int4.cpp).
// laiath_moe_bucket_topk plus the hit-expert list written in its pass 3 (ascending
// expert id) and its length; both nullable. Same five submits.
LAIATH_API int laiath_moe_bucket_topk_active(const int* topk_idx, const float* topk_wgt,
                                             int* flat_tokidx, float* flat_wgt, int* inv_perm,
                                             float* inv_wgt, int* expert_offset, int* expert_counts,
                                             int* expert_indices_per_row, int* active_experts,
                                             int* active_count, int M, int K, int n_experts);
LAIATH_API int64_t laiath_moe_bucket_topk_active_items(int M, int K, int n_experts);
// Grouped gate+up+GeGLU (Q4_K fused SOA, bf16 in): output row p = bucket position p,
// each row byte-equal to the rows4 pair kernel row. -4 on bad args.
LAIATH_API int laiath_esimd_moe_grouped_gate_up_geglu_q4k_soa_bf16in(
    const void* fused_d, const void* fused_dmin, const void* fused_scales, const void* fused_qs,
    const uint16_t* x_bf16, const int* flat_tokidx, const int* expert_offset,
    const int* expert_counts, const int* active_experts, const int* active_count, float* output,
    int T, int top_k, int n_experts, int hidden, int rows_half);
LAIATH_API int64_t laiath_esimd_moe_grouped_gate_up_geglu_q4k_soa_bf16in_items(
    const void* fused_d, const void* fused_dmin, const void* fused_scales, const void* fused_qs,
    const uint16_t* x_bf16, const int* flat_tokidx, const int* expert_offset,
    const int* expert_counts, const int* active_experts, const int* active_count, float* output,
    int T, int top_k, int n_experts, int hidden, int rows_half);
// Grouped down, input/output rows at bucket position, each row byte-equal to the
// perbatch pair kernel row. -4 on bad args.
LAIATH_API int laiath_esimd_moe_grouped_down_q5_1_soa(
    const void* d, const void* m, const void* qh, const void* qs, const float* input,
    const int* expert_offset, const int* expert_counts, const int* active_experts,
    const int* active_count, float* output, int T, int top_k, int n_experts, int hidden, int inter);
LAIATH_API int64_t laiath_esimd_moe_grouped_down_q5_1_soa_items(
    const void* d, const void* m, const void* qh, const void* qs, const float* input,
    const int* expert_offset, const int* expert_counts, const int* active_experts,
    const int* active_count, float* output, int T, int top_k, int n_experts, int hidden, int inter);
LAIATH_API int laiath_esimd_moe_grouped_down_q8_0_soa(
    const void* scales, const void* values, const float* input, const int* expert_offset,
    const int* expert_counts, const int* active_experts, const int* active_count, float* output,
    int T, int top_k, int n_experts, int hidden, int inter);
LAIATH_API int64_t laiath_esimd_moe_grouped_down_q8_0_soa_items(
    const void* scales, const void* values, const float* input, const int* expert_offset,
    const int* expert_counts, const int* active_experts, const int* active_count, float* output,
    int T, int top_k, int n_experts, int hidden, int inter);
// Token x row tiled laiath_matvec_f32_batched; bit-identical output. -4 on bad args.
LAIATH_API int laiath_matvec_f32_batched_tiled(const float* weight, const float* input,
                                               float* output, int M, int nrows, int ncols);
// In-place M-RoPE of Q and K in one launch.
LAIATH_API int laiath_rope_neox_mrope_qk(float* q, float* k, const int* positions,
                                         const int* mrope_section, int n_tokens, int n_q_heads,
                                         int n_k_heads, int head_dim, int n_rot, float theta_base);
// N-session paged bf16 K+V write in one launch (element_wise_int4.cpp).
LAIATH_API int laiath_kv_write_pos_bf16_paged_m_nsess(const uint64_t* k_pool_arr,
                                                      const uint64_t* v_pool_arr,
                                                      const uint64_t* bt_arr,
                                                      const uint64_t* pos_arr,
                                                      const uint64_t* nblk_arr,
                                                      int n_sessions, int page_size,
                                                      int kv_stride, int m,
                                                      const float* k_src, const float* v_src);
// Gemma 4 batched speculative path (element_wise_int4.cpp). Ragged form of the
// N-session write: m_valid_arr / skip_row0_arr are nullable DEVICE u64 arrays of
// n_sessions; row j of session s is written only when j < m_valid[s] and not
// (j == 0 && skip_row0[s]). Sources are [n_sessions * mx, kv_stride].
// The pre-ragged entry above forwards here with both arrays null.
LAIATH_API int laiath_kv_write_pos_bf16_paged_m_nsess_ragged(
    const uint64_t* k_pool_arr, const uint64_t* v_pool_arr, const uint64_t* bt_arr,
    const uint64_t* pos_arr, const uint64_t* nblk_arr, const uint64_t* m_valid_arr,
    const uint64_t* skip_row0_arr, int n_sessions, int page_size, int kv_stride, int mx,
    const float* k_src, const float* v_src);
LAIATH_API int64_t laiath_kv_write_pos_bf16_paged_m_nsess_ragged_items(
    const uint64_t* k_pool_arr, const uint64_t* v_pool_arr, const uint64_t* bt_arr,
    const uint64_t* pos_arr, const uint64_t* nblk_arr, const uint64_t* m_valid_arr,
    const uint64_t* skip_row0_arr, int n_sessions, int page_size, int kv_stride, int mx,
    const float* k_src, const float* v_src);
// Q8_0 row gathers: dst[r*dst_ld + dst_col0 + c] = dequant(row ids[r])[c] * scale
// (f32), byte-equal to the host embed_lookup Q8_0 arm then `*= scale`. ids are a
// DEVICE int32 [n_rows]; an id outside [0, vocab) writes NaN. AOS: packed 34-byte
// blocks; SOA: split_q8_to_soa (f16 scales, i8 values). -4 on bad args.
LAIATH_API int laiath_gather_rows_q8_0_scaled_f32(const uint8_t* table_q8_0, const int32_t* ids,
                                                  int n_rows, int cols, int vocab, float scale,
                                                  float* dst, int dst_ld, int dst_col0);
LAIATH_API int64_t laiath_gather_rows_q8_0_scaled_f32_items(const uint8_t* table_q8_0,
                                                            const int32_t* ids, int n_rows,
                                                            int cols, int vocab, float scale,
                                                            float* dst, int dst_ld, int dst_col0);
LAIATH_API int laiath_gather_rows_q8_0_soa_scaled_f32(const uint8_t* scales_f16,
                                                      const uint8_t* qs_i8, const int32_t* ids,
                                                      int n_rows, int cols, int vocab, float scale,
                                                      float* dst, int dst_ld, int dst_col0);
LAIATH_API int64_t laiath_gather_rows_q8_0_soa_scaled_f32_items(
    const uint8_t* scales_f16, const uint8_t* qs_i8, const int32_t* ids, int n_rows, int cols,
    int vocab, float scale, float* dst, int dst_ld, int dst_col0);
// Strided f32 row copy: dst[r*dst_ld + dst_col0 + c] = src[(idx ? idx[r] : r)*src_ld + c].
LAIATH_API int laiath_gather_rows_f32_strided(const float* src, int src_ld,
                                              const int32_t* idx_or_null, int n_rows, int cols,
                                              float* dst, int dst_ld, int dst_col0);
LAIATH_API int64_t laiath_gather_rows_f32_strided_items(const float* src, int src_ld,
                                                        const int32_t* idx_or_null, int n_rows,
                                                        int cols, float* dst, int dst_ld,
                                                        int dst_col0);
// laiath_rope_neox_mrope_qk (n_tokens 1) then
// laiath_kv_write_pos_bf16_paged_m_nsess(n_sessions 1, m 1, k, v) in one launch,
// bit for bit (q, k in place; pool bytes). kv_stride must be n_k_heads * head_dim.
LAIATH_API int laiath_rope_neox_mrope_qk_kvw(float* q, float* k, const float* v,
                                             const int* positions, const int* mrope_section,
                                             int n_q_heads, int n_k_heads, int head_dim,
                                             int n_rot, float theta_base,
                                             const uint64_t* k_pool_arr,
                                             const uint64_t* v_pool_arr,
                                             const uint64_t* bt_arr,
                                             const uint64_t* pos_arr,
                                             const uint64_t* nblk_arr,
                                             int page_size, int kv_stride);
LAIATH_API int laiath_esimd_swiglu(const float* gate, const float* up, float* dst, int n);
/// Fused SwiGLU + forward signed blockwise-1024 FWHT, out of place (esimd_hadamard_rotate.cpp):
/// dst = rotate(SwiGLU(gate, up)); bit-identical to laiath_esimd_swiglu +
/// laiath_esimd_hadamard_rotate_oop(inverse=0, perm_rep=0). width % 1024 == 0, <= 32 blocks,
/// block == 1024, 16-byte aligned, dst disjoint from gate/up. Non-zero rc = caller falls back.
LAIATH_API int laiath_esimd_swiglu_hadamard_rotate(const float* gate, const float* up, float* dst,
                                                   const float* signs, int n_rows, int width,
                                                   int block);
/// Fused prefill residual add + RMSNorm + bf16 cast + forward K3 rotate (esimd_hadamard_rotate.cpp,
/// 12-10 S1 item B): bit-identical to laiath_esimd_add(hidden, delta -> hidden) +
/// laiath_esimd_rms_norm(hidden, weight -> normed) + laiath_esimd_f32_to_bf16_copy(normed -> normed_bf16)
/// + laiath_esimd_hadamard_rotate_oop(normed -> rot, rot_rows rows). delta / normed_bf16 nullable;
/// rows [nrows, rot_rows) rotate `normed` as-is. width % 1024 == 0, <= 32 blocks, 16-byte aligned,
/// written ranges disjoint. Non-zero rc = caller falls back to the chain.
LAIATH_API int laiath_esimd_add_rms_norm_hadamard(float* hidden, const float* delta, const float* weight,
                                                  float* normed, uint16_t* normed_bf16, float* rot,
                                                  const float* signs, int nrows, int rot_rows, int width,
                                                  float eps);
/// 12-10 S1 item C: laiath_esimd_add_rms_norm_hadamard + bf16 copy of rot rows [0, rot_rows) into
/// `stage` (row-major u16, the LGRF PTQ1_0 GEMM's stage_x_bf16 layout/conversion). stage non-null,
/// 16-byte aligned, disjoint from every other range.
LAIATH_API int laiath_esimd_add_rms_norm_hadamard_stage(float* hidden, const float* delta,
                                                        const float* weight, float* normed,
                                                        uint16_t* normed_bf16, float* rot,
                                                        uint16_t* stage, const float* signs,
                                                        int nrows, int rot_rows, int width, float eps);
/// 12-10 S1 item C: laiath_esimd_swiglu_hadamard_rotate + bf16 copy of dst into `stage`.
LAIATH_API int laiath_esimd_swiglu_hadamard_rotate_stage(const float* gate, const float* up, float* dst,
                                                         uint16_t* stage, const float* signs,
                                                         int n_rows, int width, int block);
// 12-10 S1 item D2 / D1 prefill output folds (esimd_hadamard_rotate.cpp).
LAIATH_API int laiath_esimd_fa_gate_hadamard_stage(const uint16_t* o_bf16, const float* gate, float* rot,
                                                   uint16_t* stage, const float* signs, int n_rows,
                                                   int width);
LAIATH_API int laiath_esimd_gdn_norm_swiglu_hadamard_stage(const float* x, const float* weight,
                                                           const float* gate, float* rot, uint16_t* stage,
                                                           const float* signs, int n_rows, int width,
                                                           int perm_hd, int perm_nk, int perm_rep,
                                                           float eps);
/// Row-strided gated activation with a mode (KD4): mode 0 = SwiGLU silu(g)*u,
/// mode 1 = SITU gate_cap*tanh(g/gate_cap)*sigmoid(g)*(up_cap>0 ? up_cap*tanh(u/up_cap) : u).
/// Row r reads gate/up + r*in_stride, writes dst + r*inter. Returns -4 on a bad call.
LAIATH_API int laiath_esimd_gated_act(const float* gate, const float* up, float* dst,
                                      int rows, int inter, int in_stride, int mode,
                                      float gate_cap, float up_cap);
/// Inkling-2 per-head L2 clip (KD6), f32, rows [n_tokens, n_heads, dim] contiguous:
/// y = x*(scale ? scale[h,:] : 1); y *= min(threshold/(||y||+1e-6), 1); out = tau ? y*tau[t] : y.
/// scale [n_heads, dim] and tau [n_tokens] nullable. dim 16 or 128; x/out/scale 16 B aligned;
/// out == x allowed, partial overlap refused. Returns -1 on a bad call (nothing launched).
LAIATH_API int laiath_inkling2_l2clip_scale_f32(const float* x, float* out, const float* scale,
                                                const float* tau, float threshold,
                                                int n_tokens, int n_heads, int dim);
/// S4 perf r4 (F4): laiath_inkling2_l2clip_scale_f32 then laiath_f32_to_bf16, bit for bit, one launch
/// (no f32 write). out 16 B aligned and must not overlap x. Returns -1 on a bad call.
LAIATH_API int laiath_inkling2_l2clip_scale_f32_bf16out(const float* x, uint16_t* out, const float* scale,
                                                        const float* tau, float threshold,
                                                        int n_tokens, int n_heads, int dim);
/// Inkling-2 MessageGate combine (S4 perf r2 K1): out = (tanh(gg)*msg + h) - tanh(gf)*h, bit-equal
/// to logit_softcap(gf,1), logit_softcap(gg,1), esimd_mul x2, scaled_add(+1), scaled_add(-1).
/// gf/gg are read only; out must not overlap any input. Returns -4 on a bad call.
LAIATH_API int laiath_inkling2_message_gate_combine_f32(const float* gf, const float* gg, const float* h,
                                                        const float* msg, float* out, int n);
LAIATH_API int laiath_esimd_rms_norm(
    const float* x, const float* weight, float* dst,
    int nrows, int ncols, float eps);
/// Multi-thread RMSNorm (f32 in/out): same math as laiath_esimd_rms_norm but
/// one workgroup per row with T threads collaborating via an SLM partial-sum
/// reduce. Fixes the decode anti-pattern where nrows=1 reduces all ncols on a
/// single EU thread. Drop-in for any ncols>0 / nrows>=1.
LAIATH_API int laiath_esimd_rms_norm_mt(
    const float* x, const float* weight, float* dst,
    int nrows, int ncols, float eps);
/// Muse-Glimmer decode RMSNorm (f32 in/out), only nrows == 1 and ncols == 6656 with
/// x, weight and dst 16-byte aligned; anything else returns -1 and launches nothing
/// (the caller then runs laiath_esimd_rms_norm_mt). One 16-thread work-group, x read
/// once, fixed reduction order (bit-exact run to run; the order differs from
/// rms_norm_mt). dst may alias x; dst must not overlap weight.
LAIATH_API int laiath_muse_glimmer_rms_norm_f32_6656(
    const float* x, const float* weight, float* dst,
    int nrows, int ncols, float eps);
/// S4 perf r4 (F2): rms_norm_mt of x0 rows into dst[r*dst_ld + c] and of x1 rows into
/// dst[r*dst_ld + ncols + c] (r < m), one launch; each row bitwise equal to laiath_esimd_rms_norm_mt.
/// dst_ld >= 2*ncols; x0 or x1 may be null (that half is skipped, not both); dst must not overlap a source.
LAIATH_API int laiath_esimd_rms_norm_mt_pair_ld(
    const float* x0, const float* x1, const float* weight, float* dst,
    int m, int ncols, float eps, int dst_ld);
/// Fused residual-add + RMSNorm (f32 in/out): one launch for
///   hidden[i] += addend[i]  (stored back);  normed[i] = hidden[i]*rms_inv*weight[i].
/// Bit-identical to laiath_esimd_add(hidden,addend,hidden) then
/// laiath_esimd_rms_norm_mt(hidden,weight,normed). `normed` may alias `hidden`.
LAIATH_API int laiath_esimd_fused_add_rms_norm_f32(
    float* hidden, const float* addend, const float* weight, float* normed,
    int nrows, int ncols, float eps);


/// Depthwise causal conv1d.
/// input: device [channels, seq_len], weight: device [channels, kernel_size]
/// output: device [channels, seq_len]. Causal (left zero-padded).
LAIATH_API int laiath_conv1d_depthwise(
    const float* input, const float* weight, float* output,
    int channels, int seq_len, int kernel_size);

/// GDN conv-state save: pack the last `conv_pad` columns of a channels-first
/// [channels, seq_len] buffer into a contiguous [channels, conv_pad] buffer.
/// When seq_len < conv_pad, leading slots in each channel are zero-padded.
/// Replaces the prefill-time full D->H of `qkv_conv` (215 MB at seq=26K),
/// which was followed by a CPU loop that only kept the last 3 cols (96 KB).
LAIATH_API int laiath_gdn_save_conv_state(
    const float* src, float* dst,
    int channels, int seq_len, int conv_pad);

/// Transpose seq-major [seq, qkv_dim] to channels-first [qkv_dim, seq] (f32).
/// Used by GDN prefill to prepare conv1d input on-GPU (replaces D->H + CPU
/// transpose + H->D round-trip).
LAIATH_API int laiath_transpose_seq_chfirst_f32(
    const float* src, float* dst, int seq, int qkv_dim);

/// Batched QKV split + 16->32 head expansion for GDN prefill (seq > 1).
/// Reads channels-first [qkv_dim, seq] conv output; writes seq-major
/// q_exp[seq, n_v, s_k], k_exp[seq, n_v, s_k], v_out[seq, n_v, s_v].
/// Replaces the CPU split+expand + 3x H->D in the legacy GDN prefill path.
LAIATH_API int laiath_qkv_split_expand_seq(
    const float* src, float* q_exp, float* k_exp, float* v_out,
    int seq, int n_qk, int n_v, int s_k);

/// ESIMD-vectorized variant of laiath_transpose_seq_chfirst_f32.
/// 64x64 SLM-tiled transpose; same API. Contiguous block_load on src side,
/// slm_gather + block_store on dst side. Replaces the naive 1-wi-per-element
/// kernel whose strided loads caused catastrophic slowdown under memory
/// pressure on iGPU.
LAIATH_API int laiath_esimd_transpose_seq_chfirst_f32(
    const float* src, float* dst, int seq, int qkv_dim);

/// ESIMD-vectorized variant of laiath_qkv_split_expand_seq.
/// One wi per (h, d, 64 tokens): 3x contiguous block_load from src, 3x scatter
/// to dst. Same API.
LAIATH_API int laiath_esimd_qkv_split_expand_seq(
    const float* src, float* q_exp, float* k_exp, float* v_out,
    int seq, int n_qk, int n_v, int s_k);

/// ESIMD v2: SLM-tiled transpose reused across Q/K/V. Both src and dst side
/// are fully coalesced block ops (no strided scatter). Requires n_v to be an
/// integer multiple of n_qk; falls back to v1 otherwise.
LAIATH_API int laiath_esimd_qkv_split_expand_seq_v2(
    const float* src, float* q_exp, float* k_exp, float* v_out,
    int seq, int n_qk, int n_v, int s_k);

/// Fused GDN f32 prefill prep: depthwise conv1d (kernel 4) + SiLU + Q/K/V
/// split with GQA expand, read straight from seq-major qkv [seq, qkv_dim].
/// Bit-exact with transpose -> conv1d_depthwise[_with_state] -> silu ->
/// qkv_split_expand_seq_v2. conv_state [qkv_dim, 3] is read as history when
/// has_state != 0 and is always replaced by the last 3 pre-conv tokens.
/// Returns 0 when launched, 1 when the shape is unsupported (seq < 3,
/// kernel_size != 4, n_v % n_qk, s_k % 32, qkv_dim mismatch): use the chain.
LAIATH_API int laiath_esimd_gdn_prep_f32(
    const float* qkv, const float* conv_w, float* conv_state, int has_state,
    float* q_exp, float* k_exp, float* v_out,
    int seq, int qkv_dim, int n_qk, int n_v, int s_k, int kernel_size);


// ---------------------------------------------------------------------------
// Attention Kernels
// ---------------------------------------------------------------------------

/// GQA Attention Prefill with DPAS/XMX (ESIMD).
/// Uses xmx::dpas<8,8> for QK^T and Score x V matrix multiplications.
/// FP16 inputs with FP32 accumulation. For seq_q >= 8.
LAIATH_API int laiath_gqa_attention_prefill_dpas(
    const float* q, const float* k, const float* v, float* dst,
    int seq_q, int seq_k, int n_q_heads, int n_kv_heads, int head_dim,
    float scale, int q_start_pos);

/// BF16 HD=256 GQA Flash Attention (prefill), with optional causal mask.
/// bf16 storage and compute. Supports arbitrary seq_q / seq_k (no SLM cap).
///   Q: [seq_q, n_q_heads, 256]   bf16 (packed as uint16_t)
///   K: [seq_k, n_kv_heads, 256]  bf16
///   V: [seq_k, n_kv_heads, 256]  bf16
///   norm_alpha: [n_q_heads, 256] f32 (pass all-ones for plain SDP)
///   O: [seq_q, n_q_heads, 256]   bf16
/// `scale` is fixed at 1/sqrt(256) = 0.0625 internally (HD=256 only).
/// `is_causal`: 0 = no mask; 1 = causal mask (kv_pos > q_pos -> -inf).
LAIATH_API int laiath_esimd_sdp_hd256_bf16_causal(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const float* norm_alpha, uint16_t* o,
    int q_len, int kv_len, int n_q_heads, int n_kv_heads,
    int is_causal);

/// GQA Attention (fused): Q*K^T → scale → causal mask → softmax → *V
/// Q:   device [seq_q, n_q_heads, head_dim]
/// K,V: device [seq_k, n_kv_heads, head_dim]   (seq_k >= seq_q)
/// dst: device [seq_q, n_q_heads, head_dim]
/// scale: typically 1/sqrt(head_dim)
/// q_start_pos: absolute position of first Q token in the full sequence.
///   For prefill: 0.  For decode step at position P: P.
LAIATH_API int laiath_gqa_attention(
    const float* q, const float* k, const float* v, float* dst,
    int seq_q, int seq_k, int n_q_heads, int n_kv_heads, int head_dim,
    float scale, int q_start_pos);

/// GQA Non-causal Cross-Attention for DFlash draft.
///
/// All Q positions attend to ALL K/V positions (no causal mask). Inputs
/// BF16 (u16 bit pattern); output F32. Layout head-major; caller must
/// pre-expand K/V from n_kv_heads to n_q_heads via laiath_repeat_kv_bf16.
///   Q:   device [n_q_heads, seq_q, head_dim]  BF16
///   K,V: device [n_q_heads, seq_k, head_dim]  BF16   (seq_k = ctx_len + seq_q)
///   dst: device [n_q_heads, seq_q, head_dim]  F32
/// `scale` typically 1/sqrt(head_dim).
LAIATH_API int laiath_gqa_attention_noncausal(
    const void* q_bf16, const void* k_bf16, const void* v_bf16, float* dst,
    int seq_q, int seq_k, int n_q_heads, int n_kv_heads, int head_dim,
    float scale);

/// Same as laiath_gqa_attention_noncausal plus a causal-tail parameter
/// (DSpine block-causal draft attention). causal_tail = 0: non-causal, the
/// exact launch sequence of laiath_gqa_attention_noncausal (which forwards
/// here with 0). causal_tail = seq_q (<= seq_k): the last seq_q K/V rows are
/// the query block; query row i sees K/V rows 0 .. (seq_k - seq_q) + i.
/// Any other value returns -2.
LAIATH_API int laiath_gqa_attention_noncausal_ct(
    const void* q_bf16, const void* k_bf16, const void* v_bf16, float* dst,
    int seq_q, int seq_k, int n_q_heads, int n_kv_heads, int head_dim,
    float scale, int causal_tail);

/// NeoX RoPE with asymmetric position offset.
/// Same as laiath_rope_neox but token position = pos_offset + t (instead of
/// positions[t] being provided externally). Used for DFlash draft's Q where
/// Q sees positions [ctx_len .. ctx_len + q_len) while K sees [0 .. k_len).
/// The existing laiath_rope_neox is equivalent to pos_offset=0 + explicit
/// positions array. Kept alongside, not a replacement.
LAIATH_API int laiath_rope_neox_asymmetric(
    const float* x, float* dst,
    int n_tokens, int n_heads, int head_dim, int n_rot,
    float theta_base, int pos_offset);

// ---------------------------------------------------------------------------
// Gated DeltaNet Kernel
// ---------------------------------------------------------------------------

/// Gated DeltaNet (recurrent, scalar gating).
/// Q, K: device [n_tokens, n_qk_heads, s_k]
/// V: device [n_tokens, n_v_heads, s_v]
/// g: device [n_tokens, n_v_heads] (log-space gate)
/// beta: device [n_tokens, n_v_heads]
/// state: device [n_v_heads, s_v, s_k] (read/write)
/// dst: device [n_tokens, n_v_heads, s_v]
LAIATH_API int laiath_gated_delta_net(
    const float* q, const float* k, const float* v,
    const float* g, const float* beta,
    float* state, float* dst,
    int n_tokens, int n_v_heads, int n_qk_heads,
    int s_k, int s_v, float scale);

/// ESIMD Gated DeltaNet (32 threads/head, V=4/thread, block_load, exp2).
LAIATH_API int laiath_esimd_gated_delta_net(
    const float* q, const float* k, const float* v,
    const float* g, const float* beta,
    float* state, float* dst,
    int n_tokens, int n_v_heads, int n_qk_heads,
    int s_k, int s_v, float scale);

// ---------------------------------------------------------------------------
// Q4_K SOA (Structure-of-Arrays) MoE Kernels
// ---------------------------------------------------------------------------


/// ESIMD Q4_K SOA fused gate+up+SwiGLU -- two independent SOA sets.
/// gate_* and up_* are separate pre-split SOA arrays for gate and up projections.
/// Computes: output[i] = silu(gate_dot(i)) * up_dot(i).
LAIATH_API int laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused(
    const void* gate_d,      const void* gate_dmin,
    const void* gate_scales, const void* gate_qs,
    const void* up_d,        const void* up_dmin,
    const void* up_scales,   const void* up_qs,
    const int* expert_indices,
    const float* input, float* output,
    int rows_per_batch, int ncols, int n_batch);

/// bf16-input variant of Q4_K AOS gate+up+SwiGLU batched.
/// Input is bf16 (uint16_t*), output is f32. Internal accumulation stays f32.
/// Reads the bf16 hidden state directly, eliminating the bf16->f32 sync on the
/// MoE decode hot path for Q4_K routed gate/up projections.
LAIATH_API int laiath_esimd_moe_gate_up_swiglu_q4k_batched_bf16in(
    const void* gate_base, const void* up_base,
    const int* expert_indices,
    long long gate_stride, long long up_stride,
    const uint16_t* input, float* output,
    int rows_per_batch, int ncols, int n_batch);

/// bf16-input variant of Q4_K SOA fused gate+up+SwiGLU.
/// Same as laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused but reads bf16 input.
LAIATH_API int laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_bf16in(
    const void* gate_d,      const void* gate_dmin,
    const void* gate_scales, const void* gate_qs,
    const void* up_d,        const void* up_dmin,
    const void* up_scales,   const void* up_qs,
    const int* expert_indices,
    const uint16_t* input, float* output,
    int rows_per_batch, int ncols, int n_batch);

/// K_SPLIT=2 variant of Q4_K SOA fused gate+up+SwiGLU (bf16 input).
/// Two threads collaborate per output row via SLM reduction, each processing
/// half the columns. Improves BW utilization on shapes with ncols >= 2048
/// (gate/up: 512 x 2048 for Qwen3.6). Same signature as the non-ksplit version.
LAIATH_API int laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_bf16in_ksplit(
    const void* gate_d,      const void* gate_dmin,
    const void* gate_scales, const void* gate_qs,
    const void* up_d,        const void* up_dmin,
    const void* up_scales,   const void* up_qs,
    const int* expert_indices,
    const uint16_t* input, float* output,
    int rows_per_batch, int ncols, int n_batch);

/// Q5_K SOA fused gate+up+SwiGLU MoE (f32 input).
/// 5-view SOA per tensor: (d, dmin, scales, qh, qs).
LAIATH_API int laiath_esimd_moe_gate_up_swiglu_q5_k_soa_fused(
    const void* gate_d,      const void* gate_dmin,
    const void* gate_scales, const void* gate_qh, const void* gate_qs,
    const void* up_d,        const void* up_dmin,
    const void* up_scales,   const void* up_qh,   const void* up_qs,
    const int* expert_indices,
    const float* input, float* output,
    int rows_per_batch, int ncols, int n_batch);

/// Q5_K SOA fused gate+up+SwiGLU MoE (bf16 input). AR seq=1 hot path.
LAIATH_API int laiath_esimd_moe_gate_up_swiglu_q5_k_soa_fused_bf16in(
    const void* gate_d,      const void* gate_dmin,
    const void* gate_scales, const void* gate_qh, const void* gate_qs,
    const void* up_d,        const void* up_dmin,
    const void* up_scales,   const void* up_qh,   const void* up_qs,
    const int* expert_indices,
    const uint16_t* input, float* output,
    int rows_per_batch, int ncols, int n_batch);

/// Multi-M K_SPLIT=2 variant of Q5_K SOA fused gate+up+SwiGLU (bf16 input).
/// Used on MTP verify path (seq > 1). Expert indices: [m * n_batch] flat.
LAIATH_API int laiath_esimd_moe_gate_up_swiglu_q5_k_soa_fused_bf16in_ksplit_m(
    const void* gate_d,      const void* gate_dmin,
    const void* gate_scales, const void* gate_qh, const void* gate_qs,
    const void* up_d,        const void* up_dmin,
    const void* up_scales,   const void* up_qh,   const void* up_qs,
    const int* expert_indices,
    const uint16_t* input, float* output,
    int rows_per_batch, int ncols, int n_batch, int m);


/// ESIMD Q6_K AOS batched matvec (per-batch input) for MoE down projection.
/// Replaces the scalar sub-group `laiath_dequant_matvec_q6_k_batched` with
/// ESIMD block_load + SIMD dequant. Each expert reads its own activation from
/// input_base[batch * ncols .. (batch+1) * ncols].
LAIATH_API int laiath_esimd_dequant_matvec_q6_k_batched_perbatch(
    const void* weight_base, const int* expert_indices,
    long long weight_stride,
    const float* input_base, float* output_base,
    int nrows, int ncols, int n_batch);


/// ESIMD Q4_K AOS batched matvec (per-batch input) for MoE down projection.
/// Replaces the scalar sub-group `laiath_dequant_matvec_q4_k_batched_perbatch`
/// with ESIMD block_load + SIMD dequant. Per-batch input: each expert reads
/// its own activation from input_base[batch * ncols].
LAIATH_API int laiath_esimd_dequant_matvec_q4_k_batched_perbatch(
    const void* weight_base, const int* expert_indices,
    long long weight_stride,
    const float* input_base, float* output_base,
    int nrows, int ncols, int n_batch);

/// K-quant AoS MoE kernels (esimd_moe_batched.cpp), dtype 11 = Q3_K, 12 = Q4_K.
/// GGUF block layout as-is; expert e row r at base + e*stride + r*(ncols/256)*block_bytes.
/// Return -4 on an unsupported dtype or ncols % 256 != 0. Expert ids outside
/// [0, n_experts) write 0 for their slot.
LAIATH_API int laiath_esimd_moe_gate_up_swiglu_kq_aos_m(
    const void* gate_base, const void* up_base, const int* expert_ids,
    long long gate_stride, long long up_stride, int n_experts,
    const float* input, float* output,
    int rows_per_batch, int ncols, int n_used, int m, int dtype);
LAIATH_API int laiath_esimd_dequant_matvec_kq_aos_batched_perbatch(
    const void* weight_base, const int* expert_ids, long long weight_stride, int n_experts,
    const float* input_base, float* output_base, int nrows, int ncols, int n_batch, int dtype);
LAIATH_API int laiath_dequant_matvec_q3_k(
    const void* weight, const float* input, float* output, int nrows, int ncols);

/// FP4 MoE expert kernels by expert id (esimd_moe_batched.cpp), dtype 40 = NVFP4
/// (64-element block of 36 bytes: 4 UE4M3 group scales + 32 nibble bytes).
/// Expert e row r at base + e*stride + r*(ncols/64)*36. `scale` is nullable:
/// non-null = f32 [n_experts], output row of expert e is multiplied by scale[e]
/// (slot ids index it like the weight); null = no scale. Expert ids outside
/// [0, n_experts) write 0. Return -4 on dtype != 40 or an unsupported shape
/// (ncols % 64, nrows % 8 for the chunked entry).
///   matvec_byid : output f32 [n_pairs, nrows]; pair p uses expert_ids[p] and input
///                 row p / in_div (in_div = n_used for a shared token input, 1 for down).
///   chunked     : chunks (eid, t0, nt) i32 [num_chunks, 3]; bf16 input [rows, ncols],
///                 bf16 output [rows, nrows]; rows outside every chunk are not touched.
LAIATH_API int laiath_esimd_moe_fp4_matvec_byid(
    const void* weight_base, const int* expert_ids, long long expert_stride, int n_experts,
    const float* scale, const float* input, int in_div, float* output,
    int nrows, int ncols, int n_pairs, int dtype);
LAIATH_API int laiath_esimd_moe_fp4_chunked_bf16io(
    const void* chunks_i32, int num_chunks,
    const void* weight_base, long long expert_stride, int n_experts, const float* scale,
    const uint16_t* input, uint16_t* output, int nrows, int ncols, int dtype);
/// Inkling-2-mini prefill NVFP4 chunked grouped GEMM (esimd_moe_fp4_chunked_prefill_bf16io.cpp):
/// same signature, layout and return codes as laiath_esimd_moe_fp4_chunked_bf16io; 8-row x
/// up to 64-token register tile, weight dequant once per token pass, fixed K order (deterministic).
LAIATH_API int laiath_moe_fp4_chunked_prefill_bf16io(
    const void* chunks_i32, int num_chunks,
    const void* weight_base, long long expert_stride, int n_experts, const float* scale,
    const uint16_t* input, uint16_t* output, int nrows, int ncols, int dtype);

// KD5: Q5_K (13) / Q8_0 (8) MoE experts by expert id, GGUF AoS rows, same
// contract as the fp4 pair above (nullable per-expert scale after the K
// reduction, bad id -> 0). Returns -4 for dtype not 8/13, ncols % 256 (Q5_K)
// or % 64 (Q8_0), in_div <= 0, base/stride % 4; prefill also nrows % 8.
LAIATH_API int laiath_esimd_moe_q5k_q80_matvec_byid(
    const void* weight_base, const int* expert_ids, long long expert_stride, int n_experts,
    const float* scale, const float* input, int in_div, float* output,
    int nrows, int ncols, int n_pairs, int dtype);
LAIATH_API int laiath_esimd_moe_q5k_q80_chunked_bf16io(
    const void* chunks_i32, int num_chunks,
    const void* weight_base, long long expert_stride, int n_experts, const float* scale,
    const uint16_t* input, uint16_t* output, int nrows, int ncols, int dtype);


// ---------------------------------------------------------------------------
// Fused shared-expert (shexp) SOA bf16in kernels for Q8_0 and Q6_K
// ---------------------------------------------------------------------------

/// Q8_0 SOA fused gate+up+SwiGLU + dot_sigmoid for shared expert (bf16 input).
/// Threads [0..rows): output[r] = silu(dot(gate_row_r, input)) * dot(up_row_r, input).
/// Thread rows: scalar[0] = sigmoid(dot(gate_inp_shexp, input)).
/// Fuses the standalone dot_sigmoid_bf16 call into the same kernel launch.
LAIATH_API int laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q8_0_soa_bf16in(
    const void* gate_scales, const void* gate_values,
    const void* up_scales,   const void* up_values,
    const uint16_t* input, float* output,
    const float* gate_inp_shexp, float* scalar,
    int rows, int ncols);

/// Q6_K SOA fused gate+up+SwiGLU + dot_sigmoid for shared expert (bf16 input).
/// Same pattern as Q8_0: extra thread at index `rows` computes dot_sigmoid.
LAIATH_API int laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q6_k_soa_bf16in(
    const void* gate_ql, const void* gate_qh,
    const void* gate_scales, const void* gate_d,
    const void* up_ql, const void* up_qh,
    const void* up_scales, const void* up_d,
    const uint16_t* input, float* output,
    const float* gate_inp_shexp, float* scalar,
    int rows, int ncols);

/// Q4_K SOA fused gate+up+SwiGLU + dot_sigmoid for shared expert (bf16 input).
/// Same pattern as Q6_K, but the per-block dequant is Q4_K's affine form
/// (nibble*d*sc - dmin*mn) via esimd_q4k_dot_soa_fused<bf16>.
LAIATH_API int laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q4_k_soa_bf16in(
    const void* gate_d, const void* gate_dmin,
    const void* gate_scales, const void* gate_qs,
    const void* up_d, const void* up_dmin,
    const void* up_scales, const void* up_qs,
    const uint16_t* input, float* output,
    const float* gate_inp_shexp, float* scalar,
    int rows, int ncols);

/// Q8_0 SOA down + scaled_accum_bf16 for shared expert (f32 input, bf16 accum).
/// Computes: accum_bf16[n] = bf16(f32(accum_bf16[n]) + scalar[0] * dot(down_n, input))
LAIATH_API int laiath_esimd_moe_shexp_down_scaled_accum_q8_0_soa_bf16(
    const void* down_scales, const void* down_values,
    const float* input, uint16_t* accum_bf16,
    const float* scalar,
    int nrows, int ncols);

/// Q6_K SOA down + scaled_accum_bf16 for shared expert (f32 input, bf16 accum).
/// Computes: accum_bf16[n] = bf16(f32(accum_bf16[n]) + scalar[0] * dot(down_n, input))
LAIATH_API int laiath_esimd_moe_shexp_down_scaled_accum_q6_k_soa_bf16(
    const void* down_ql, const void* down_qh,
    const void* down_scales, const void* down_d,
    const float* input, uint16_t* accum_bf16,
    const float* scalar,
    int nrows, int ncols);

/// Q4_K SOA down + scaled_accum_bf16 for shared expert (f32 input, bf16 accum).
/// Plane order (d, dmin, scales, qs) — matches the Q4_K gate+up/routed kernels.
LAIATH_API int laiath_esimd_moe_shexp_down_scaled_accum_q4_k_soa_bf16(
    const void*, const void*, const void*, const void*,
    const float*, uint16_t*, const float*, int, int);

// ---------------------------------------------------------------------------
// Multi-M variants of fused shexp SOA bf16in kernels (Q8_0 + Q6_K)
//
// Same math as the seq=1 variants above but processing M tokens in one launch.
// input is [m, ncols] bf16 contiguous; output is [m, rows] f32 contiguous.
// scalar is [m] f32 (one per token). gate_inp_shexp shared across M tokens.
// ---------------------------------------------------------------------------

/// Q8_0 SOA fused gate+up+SwiGLU + dot_sigmoid, multi-M (bf16 input).
/// Grid: m*(rows+1) threads. Threads [0..m*rows) do gate+up+SwiGLU per
/// (token,row); threads [m*rows..m*(rows+1)) do per-token dot_sigmoid.
LAIATH_API int laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q8_0_soa_bf16in_m(
    const void* gate_scales, const void* gate_values,
    const void* up_scales,   const void* up_values,
    const uint16_t* input, float* output,
    const float* gate_inp_shexp, float* scalar,
    int rows, int ncols, int m);

/// Q6_K SOA fused gate+up+SwiGLU + dot_sigmoid, multi-M (bf16 input).
/// Same pattern as Q8_0 _m variant.
LAIATH_API int laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q6_k_soa_bf16in_m(
    const void* gate_ql, const void* gate_qh,
    const void* gate_scales, const void* gate_d,
    const void* up_ql, const void* up_qh,
    const void* up_scales, const void* up_d,
    const uint16_t* input, float* output,
    const float* gate_inp_shexp, float* scalar,
    int rows, int ncols, int m);

/// Q4_K SOA fused gate+up+SwiGLU + dot_sigmoid, multi-M (bf16 input).
/// Same pattern as Q6_K _m variant.
LAIATH_API int laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q4_k_soa_bf16in_m(
    const void* gate_d, const void* gate_dmin,
    const void* gate_scales, const void* gate_qs,
    const void* up_d, const void* up_dmin,
    const void* up_scales, const void* up_qs,
    const uint16_t* input, float* output,
    const float* gate_inp_shexp, float* scalar,
    int rows, int ncols, int m);

/// Q8_0 SOA down + scaled_accum_bf16, multi-M (f32 input, bf16 accum).
/// Grid: m*nrows threads. scalar[tok] is per-token scale.
/// accum_bf16 layout: [m, nrows] bf16, read-modify-write per (token, row).
LAIATH_API int laiath_esimd_moe_shexp_down_scaled_accum_q8_0_soa_bf16_m(
    const void* down_scales, const void* down_values,
    const float* input, uint16_t* accum_bf16,
    const float* scalar,
    int nrows, int ncols, int m);

/// Q6_K SOA down + scaled_accum_bf16, multi-M (f32 input, bf16 accum).
/// Grid: m*nrows threads. scalar[tok] is per-token scale.
/// accum_bf16 layout: [m, nrows] bf16, read-modify-write per (token, row).
LAIATH_API int laiath_esimd_moe_shexp_down_scaled_accum_q6_k_soa_bf16_m(
    const void* down_ql, const void* down_qh,
    const void* down_scales, const void* down_d,
    const float* input, uint16_t* accum_bf16,
    const float* scalar,
    int nrows, int ncols, int m);

/// Q4_K SOA down + scaled_accum_bf16, multi-M (f32 input, bf16 accum).
LAIATH_API int laiath_esimd_moe_shexp_down_scaled_accum_q4_k_soa_bf16_m(
    const void*, const void*, const void*, const void*,
    const float*, uint16_t*, const float*, int, int, int);

// ---------------------------------------------------------------------------
// Multi-M fused MoE for Q4_K_M models (Q4_K SOA routed experts)
// ---------------------------------------------------------------------------

/// Fused multi-M MoE for Q4_K_M models. Processes M tokens' routed experts
/// in an M-loop of GPU kernel submits (gate+up+SwiGLU + down per token),
/// then batches the f32->bf16 conversion and weighted accumulate across all
/// M tokens. Shared expert is NOT handled here (caller uses _m shexp kernels).
///
/// Saves M-1 Rust->C FFI round-trips vs the per-token moe_forward loop.
/// Returns -3 if down_dtype is unsupported, -2 is unused, 0 on success.
LAIATH_API int laiath_moe_fused_q4km_m(
    // Q4_K SOA routed gate+up (from Q4kSoaExperts). Null when gate_up_dtype != 12.
    const void* gate_exps_q4k_d,      const void* gate_exps_q4k_dmin,
    const void* gate_exps_q4k_scales, const void* gate_exps_q4k_qs,
    const void* up_exps_q4k_d,        const void* up_exps_q4k_dmin,
    const void* up_exps_q4k_scales,   const void* up_exps_q4k_qs,
    // Q5_K SOA routed gate+up (from Q5kSoaExperts). Null when gate_up_dtype != 13.
    const void* gate_exps_q5k_d,      const void* gate_exps_q5k_dmin,
    const void* gate_exps_q5k_scales, const void* gate_exps_q5k_qh,
    const void* gate_exps_q5k_qs,
    const void* up_exps_q5k_d,        const void* up_exps_q5k_dmin,
    const void* up_exps_q5k_scales,   const void* up_exps_q5k_qh,
    const void* up_exps_q5k_qs,
    // Down-proj (AOS fallback; used when the SOA pointers below are null).
    const void* down_exps,         long long down_exp_bytes,
    // Q4_K SOA down (optional)
    const void* down_exps_q4k_d,      const void* down_exps_q4k_dmin,
    const void* down_exps_q4k_scales, const void* down_exps_q4k_qs,
    // Q6_K SOA down (optional)
    const void* down_exps_q6k_ql,     const void* down_exps_q6k_qh,
    const void* down_exps_q6k_scales, const void* down_exps_q6k_d,
    // Q8_0 SOA down (optional, 2-view: scales+values). Non-null when
    // down_dtype==8 AND the loader populated the SOA arrays — replaces the
    // per-expert AOS `laiath_esimd_dequant_matvec_q8_0` loop.
    const void* down_exps_q8_0_scales, const void* down_exps_q8_0_values,
    // Q5_K SOA down (optional, 5-view: d, dmin, scales, qh, qs). Non-null
    // when down_dtype==13 AND the loader populated Q5_K SOA (UD-Q4_K_M case).
    // Required because the K-quant AOS arena is dropped at dedup time, so
    // the AOS `down_exps` pointer is dangling — only the SOA path works.
    const void* down_exps_q5k_d,      const void* down_exps_q5k_dmin,
    const void* down_exps_q5k_scales, const void* down_exps_q5k_qh,
    const void* down_exps_q5k_qs,
    // bf16 I/O
    const uint16_t* input_bf16,    // [m, hidden_size]
    uint16_t* accum_bf16,          // [m, hidden_size]
    // Expert dispatch
    const int* expert_indices,     // [m, n_used]
    const float* expert_weights,   // [m, n_used]
    int n_used,
    // Dimensions
    int intermediate, int hidden_size,
    int gate_up_dtype,             // 12=Q4_K, 13=Q5_K
    int down_dtype,                // 8=Q8_0, 12=Q4_K, 14=Q6_K
    int m);

// ---------------------------------------------------------------------------
// Grammar Masking (slice-3 of llguidance integration)
// ---------------------------------------------------------------------------

/// Apply a grammar token-bitmask to logits in-place.
///
/// logits: device [n_positions, vocab_size] F32, row-major.
/// mask_bits: device [n_positions, (vocab_size + 31) / 32] U32, bit i in row p
///            indicates token i is ALLOWED at position p (llguidance
///            SimpleVob convention: set = allowed). Disallowed tokens have
///            their logit replaced with -INFINITY.
/// vocab_size: number of logit slots per row. May exceed model vocab (e.g. 248K
///            for Qwen3 tokenizer); caller pre-allocates.
/// n_positions: 1 for single-token decode; > 1 for MTP verify where K draft
///            positions share one dispatch.
///
/// Returns 0 on success, negative on SYCL error.
LAIATH_API int laiath_apply_token_bitmask(
    float* logits, const unsigned int* mask_bits,
    int vocab_size, int n_positions);

/// ESIMD (block_load + NEG_INF select) fast path. Same semantics.
LAIATH_API int laiath_esimd_apply_token_bitmask(
    float* logits, const unsigned int* mask_bits,
    int vocab_size, int n_positions);

// ---------------------------------------------------------------------------
// TurboQuant Decompression Kernels (Phase 2)
// ---------------------------------------------------------------------------

/// Decompress TurboQuant 3-bit packed key data to bf16 scratch buffer.
/// Input packed layout: [pos][head][96 bytes]. Output: [pos][head][head_dim] bf16.
/// scale_in: [pos][head] uint16_t fp16 per-vector scale (issue #481 adaptive).
/// Applies inverse FWHT, scales centroid lookup by per-vector fp16 scale.
/// Returns 0 on success, -1 on SYCL error, -2 on unsupported head_dim.
LAIATH_API int laiath_turboquant_decompress_keys(
    const uint8_t* packed,
    const uint16_t* scale_in,
    uint16_t* scratch_bf16,
    const float* centroids,
    int start_pos,
    int end_pos,
    int n_heads,
    int head_dim);

/// Decompress TurboQuant 4-bit uniform-quantized value data to bf16 scratch.
/// scale_in: 2 fp16 (scale, zero) per (pos, head) — affine dequant
///           val = idx * scale + zero. Index `(pos * n_heads + head) * 2`.
/// Returns 0 on success, -1 on SYCL error, -2 on unsupported head_dim.
LAIATH_API int laiath_turboquant_decompress_values(
    const uint8_t* packed,
    const uint16_t* scale_in,
    uint16_t* scratch_bf16,
    const float* centroids,
    int start_pos,
    int end_pos,
    int n_heads,
    int head_dim);

/// Compress f32 key vectors into TurboQuant 3-bit packed format with per-vector
/// fp16 scale (issue #481 adaptive). Computes scale = rms(rotated)/(1/16) per
/// (head, position) and writes both packed indices and scale.
/// Returns 0 on success, -1 on SYCL error, -2 on unsupported head_dim.
LAIATH_API int laiath_turboquant_compress_keys(
    const float* src,
    uint8_t* packed_out,
    uint16_t* scale_out,
    int start_pos,
    int n_positions,
    int n_heads,
    int head_dim,
    int kv_stride);

/// Compress f32 value vectors into TurboQuant 4-bit uniform-quantized packed
/// format with per-vector (scale, zero) fp16 pair (k3v4, vLLM-aligned). No
/// Hadamard for values; scale = (vmax - vmin) / 15, zero = vmin per vector.
/// scale_out layout: 2 fp16 per (pos, head) — index `(pos * n_heads + head) * 2`.
/// Returns 0 on success, -1 on SYCL error, -2 on unsupported head_dim.
LAIATH_API int laiath_turboquant_compress_values(
    const float* src,
    uint8_t* packed_out,
    uint16_t* scale_out,
    int start_pos,
    int n_positions,
    int n_heads,
    int head_dim,
    int kv_stride);

// ---------------------------------------------------------------------------
// TurboQuant Paged Kernels (Phase 5)
//
// Paged variants that read/write TQ-packed data in a paged KV pool via
// block-table indirection. Compress kernels process a single position;
// decompress kernels process a range [start_pos, end_pos).
// ---------------------------------------------------------------------------

/// Compress f32 key vector at a single position into TQ 3-bit packed format
/// in the paged pool, with per-vector fp16 scale (issue #481 adaptive).
/// scale_pool layout matches packed_pool: [physical_row * n_heads + head] uint16_t.
/// Returns 0 on success, -1 on SYCL error, -2 on bad params, -4 page overflow.
LAIATH_API int laiath_turboquant_compress_keys_paged(
    const float* src,
    uint8_t* packed_pool,
    uint16_t* scale_pool,
    const int32_t* block_table,
    int n_blocks_per_session,
    int page_size,
    int pos,
    int n_heads,
    int head_dim,
    int kv_stride);

/// Compress f32 value vector at a single position into TQ 4-bit uniform packed
/// format in the paged pool, with per-vector (scale, zero) fp16 pair (k3v4).
/// scale_pool layout: 2 fp16 per (token, head) — see decompress_values_paged.
/// Returns 0 on success, -1 on SYCL error, -2 on bad params, -4 page overflow.
LAIATH_API int laiath_turboquant_compress_values_paged(
    const float* src,
    uint8_t* packed_pool,
    uint16_t* scale_pool,
    const int32_t* block_table,
    int n_blocks_per_session,
    int page_size,
    int pos,
    int n_heads,
    int head_dim,
    int kv_stride);

/// Decompress TQ 3-bit packed keys from paged pool to contiguous bf16 scratch.
/// scale_pool: parallel uint16_t fp16 per-vector scale.
/// Reads [start_pos, end_pos) via block_table; writes [n_positions, n_heads, head_dim] bf16.
/// Returns 0 on success, -1 on SYCL error, -2 on bad params, -4 page overflow.
LAIATH_API int laiath_turboquant_decompress_keys_paged(
    const uint8_t* packed_pool,
    const uint16_t* scale_pool,
    const int32_t* block_table,
    uint16_t* scratch_bf16,
    const float* centroids,
    int n_blocks_per_session,
    int page_size,
    int start_pos,
    int end_pos,
    int n_heads,
    int head_dim);

/// Decompress TQ 4-bit uniform-quantized values from paged pool to bf16 scratch.
/// scale_pool: 2 fp16 (scale, zero) per (token, head) — affine dequant
///             val = idx * scale + zero. Index `(token_row * n_heads + head) * 2`.
/// Returns 0 on success, -1 on SYCL error, -2 on bad params, -4 page overflow.
LAIATH_API int laiath_turboquant_decompress_values_paged(
    const uint8_t* packed_pool,
    const uint16_t* scale_pool,
    const int32_t* block_table,
    uint16_t* scratch_bf16,
    const float* centroids,
    int n_blocks_per_session,
    int page_size,
    int start_pos,
    int end_pos,
    int n_heads,
    int head_dim);

// ---------------------------------------------------------------------------
// TurboQuant FP8-key Kernels (k8v4 preset)
//
// FP8 (E4M3) KEY compress/decompress. Per (token, head) the key payload is
// 256 bytes (HEAD_DIM=256 elements x 1 byte E4M3, element-contiguous) plus
// 1 fp16 (uint16_t) per-vector scale — IDENTICAL scale layout to the k3v4 K
// scale buffer. scale = maxabs / 448.0 (E4M3 max finite). NO Hadamard, NO
// centroids (decompress drops the `centroids` arg the k3v4 keys carry). The
// VALUE path is UNCHANGED from k3v4 (4-bit uniform) — reuse those kernels.
// ---------------------------------------------------------------------------

/// Compress f32 key vectors into TurboQuant FP8 (E4M3) packed format with
/// per-vector fp16 scale. 256 bytes/head payload + 1 fp16/head scale.
/// Returns 0 on success, -1 on SYCL error, -2 on unsupported head_dim.
LAIATH_API int laiath_turboquant_compress_keys_fp8(
    const float* src,
    uint8_t* packed_out,
    uint16_t* scale_out,
    int start_pos,
    int n_positions,
    int n_heads,
    int head_dim,
    int kv_stride);

/// Paged FP8 (E4M3) key compress (single position) into a paged pool.
/// scale_pool layout matches packed_pool: [physical_row * n_heads + head] u16.
/// Returns 0 on success, -1 on SYCL error, -2 on bad params, -4 page overflow.
LAIATH_API int laiath_turboquant_compress_keys_fp8_paged(
    const float* src,
    uint8_t* packed_pool,
    uint16_t* scale_pool,
    const int32_t* block_table,
    int n_blocks_per_session,
    int page_size,
    int pos,
    int n_heads,
    int head_dim,
    int kv_stride);

/// Decompress TurboQuant FP8 (E4M3) packed keys to bf16 scratch.
/// scale_in: 1 fp16 per (pos, head). Output: [pos][head][head_dim] bf16.
/// f32 = e4m3_to_f32(byte) * scale. NO inverse FWHT, NO centroids.
/// Returns 0 on success, -1 on SYCL error, -2 on unsupported head_dim.
LAIATH_API int laiath_turboquant_decompress_keys_fp8(
    const uint8_t* packed,
    const uint16_t* scale_in,
    uint16_t* scratch_bf16,
    int start_pos,
    int end_pos,
    int n_heads,
    int head_dim);

/// Paged FP8 (E4M3) key decompress from a paged pool to contiguous bf16 scratch.
/// Reads [start_pos, end_pos) via block_table; writes [n_positions, n_heads,
/// head_dim] bf16. Returns 0 on success, -1 SYCL error, -2 bad params, -4 overflow.
LAIATH_API int laiath_turboquant_decompress_keys_fp8_paged(
    const uint8_t* packed_pool,
    const uint16_t* scale_pool,
    const int32_t* block_table,
    uint16_t* scratch_bf16,
    int n_blocks_per_session,
    int page_size,
    int start_pos,
    int end_pos,
    int n_heads,
    int head_dim);

// ---------------------------------------------------------------------------
// Qwen3.5/3.6-VL ViT kernels (Phase 4). Design doc: kernel-design-impl,
// two-pass session 2026-07-20 (base + bf16-out-GEMM addendum). §2-§7 + §A4.
// ---------------------------------------------------------------------------

/// True LayerNorm (mean+var+affine; NOT RMSNorm, NOT the GGUF (1+w) convention).
/// x, dst: device [nrows, ncols]; weight(gamma), bias(beta): device [ncols].
LAIATH_API int laiath_vit_layer_norm(
    const float* x, const float* weight, const float* bias,
    float* dst, int nrows, int ncols, float eps);

/// Fused broadcast-bias-add + gelu_pytorch_tanh, bf16-src / f32-bias /
/// bf16-dst. dst[m,n] = gelu_tanh(src[m,n] + bias[n]). Keeps the ViT FFN
/// [P,4304] intermediate at bf16 width. dst may alias src.
LAIATH_API int laiath_gelu_tanh_bias_bf16(
    const uint16_t* src_bf16, const float* bias, uint16_t* dst_bf16, int m, int n);

/// Erf-based GELU: y = 0.5*x*(1 + erf(x/sqrt(2)))
LAIATH_API int laiath_gelu_erf(const float* x, float* dst, int n);

/// 2D vision RoPE (Qwen3.5/3.6-VL) fused with laiath_f32_to_bf16_transpose_thd_to_htd:
/// rotate_half over the full head_dim with precomputed cos/sin, cast to bf16 and stored
/// directly to the HTD (head-major) layout instead of a THD f32 buffer.
/// x: device [p, n_heads, head_dim] f32 (THD). dst: device
/// [n_heads, p, head_dim] bf16 (HTD). cos/sin: device [p, head_dim].
/// dst_head_stride_elems = p*head_dim for a fresh scratch destination.
LAIATH_API int laiath_vit_rope_2d_cast_htd(
    const float* x, uint16_t* dst, const float* cos, const float* sin,
    int p, int n_heads, int head_dim, int dst_head_stride_elems);

/// 4-tap bilinear position-embedding gather + in-place add.
/// hidden: device [p, width] (updated in place). pos_table: device
/// [num_pos, width] contiguous rows. indices/weights: device [4, p]
/// tap-major (idx[t*p+row], w[t*p+row]).
LAIATH_API int laiath_vit_pos_embed_gather_add(
    float* hidden, const float* pos_table,
    const int* indices, const float* weights,
    int p, int width, int num_pos);

/// Broadcast row-bias add: dst[m,n] = src[m,n] + bias[n]. dst may alias src.
LAIATH_API int laiath_add_row_bias(
    const float* src, const float* bias, float* dst, int m, int n);

/// bf16-src / f32-bias / f32-dst sibling of laiath_add_row_bias. Consumes a
/// bf16-out GEMM result (e.g. laiath_onednn_matmul_bf16_bt_f32in_bf16out)
/// directly. NOT in-place (src is bf16-width, dst is f32-width).
LAIATH_API int laiath_add_row_bias_bf16in(
    const uint16_t* src_bf16, const float* bias, float* dst, int m, int n);

/// Split concatenated [p, qkv_dim] f32 QKV matmul output into three
/// contiguous [p, hidden_size] f32 buffers (Q, K, V). Pure copy, no math,
/// no cast. qkv_dim = 3*hidden_size; column bands: [0,H)=Q, [H,2H)=K,
/// [2H,3H)=V.
LAIATH_API int laiath_vit_qkv_split_f32(
    const float* qkv, float* q_out, float* k_out, float* v_out,
    int p, int hidden_size);

/// WP-P16b: one exact DSpark markov step. Writes to *out_id (device) the id
/// that laiath_esimd_matvec_bf16(w2, h) -> laiath_scaled_add(base_row, bias,
/// 1.0f) -> laiath_argmax_f32_m(base_row, vocab, 0, 0, out_id, 1) would write,
/// without modifying base_row. Rows are pruned by the WP-P16a Cauchy-Schwarz
/// bound (w2_bound[v] = ||w2_v||_2, bound_kind 0 only). cap <= 0 forces the
/// dense path (every row evaluated); cap > 0 is accepted for ABI stability
/// (cost degrades smoothly to the dense cost, there is no |C| cliff).
/// rank must be 256, vocab <= 524288. All pointers are device pointers;
/// scratch is laiath_markov_pruned_scratch_bytes(vocab, cap) bytes. In-order
/// queue, no host sync. Scratch header (u32[16] at offset 0): [0] L, [1]
/// ||h||*(1+2^-12), [2] eps (f32 bits), [3] dense flag, [4] rows evaluated.
LAIATH_API int laiath_markov_pruned_argmax(
    const float* base_row, const uint16_t* w2_bf16, const float* w2_bound,
    const uint16_t* h_bf16, int vocab, int rank, int bound_kind, int cap,
    int* out_id, void* scratch);
LAIATH_API size_t laiath_markov_pruned_scratch_bytes(int vocab, int cap);

/// DropKV KD1 (sycl/dropkv_kernels.cpp): WRITES scores[n_kv][kv_len] for one
/// FA layer, scores[g][j] = sum over Q heads of group g and window queries t
/// that see j (j < kv_len - (w-1-t)) of (p/max(1-p,1e-6))^2 * ||a - v_j||^2.
/// q_win/a_win f32 [w, n_heads, 256]; k_pool/v_pool pre-offset to the layer
/// slice; head_dim 256, (n_heads/n_kv)*w <= 64, kv_len >= w. scratch is
/// laiath_dropkv_score_scratch_bytes(kv_len, n_kv) device bytes. In-order
/// queue, no host sync. 0 = ok, < 0 = rejected arguments.
LAIATH_API int laiath_dropkv_score_paged_bf16(
    const float* q_win, const float* a_win,
    const uint16_t* k_pool, const uint16_t* v_pool, const int32_t* block_table,
    int page_size, int total_pool_blocks, int kv_len, int w,
    int n_heads, int n_kv, int head_dim, float scale,
    float* scores, float* scratch);
LAIATH_API size_t laiath_dropkv_score_scratch_bytes(int kv_len, int n_kv);
/// DropKV KD2: per move i, (kv_head, src, dst) = moves[3i..3i+3] (device
/// i32); copies the head_dim K and V segments of slot src to slot dst in one
/// FA layer's pre-offset pool slice. Host guarantees per kv_head every
/// src >= L' > every dst, all distinct. Invalid entries are skipped.
LAIATH_API int laiath_kv_move_tokens_paged_bf16(
    uint16_t* k_pool, uint16_t* v_pool, const int32_t* block_table,
    int page_size, int total_pool_blocks, const int32_t* moves, int n_moves,
    int n_kv, int head_dim);

/// DSpine KB (sycl/dspine_bridge.cpp; contract
/// .laiath/tasks/11-09-dspine-qwen38-27b-s2-quality/kernel/KB-design.md).
/// In-order queue, no host sync. 0 = ok, -1 = rejected arguments,
/// -2/-3 = exception, -4 = inner oneDNN / convert call failed.
LAIATH_API int laiath_dspine_codebook_rows_bf16(const void* codebook, int dtype,
    int row_start, int n_rows, int C, float scale, uint16_t* out);
LAIATH_API size_t laiath_dspine_bridge_scratch_bytes(int T, int H, int C, int R);
LAIATH_API int laiath_dspine_bridge_write(
    const float* x, const uint16_t* read_w, const uint16_t* anchor_code,
    const uint16_t* packed_w, const float* gate_b, const uint16_t* write_w,
    const float* next_norm_w, float next_eps, float bridge_eps,
    int T, int H, int C, int R,
    float* raw_out, float* rms_out, float* packed_out, float* out_resid,
    uint16_t* normed_bf16, void* scratch);
LAIATH_API size_t laiath_dspine_tables_scratch_bytes(int chunk, int H, int C, int R);
LAIATH_API int laiath_dspine_build_tables(
    const uint8_t* head_ql, const uint8_t* head_qh, const int8_t* head_sc,
    const uint16_t* head_d, const float* norm_w, const uint16_t* write_last,
    const uint16_t* pv_w, const void* codebook, int codebook_dtype,
    int V, int H, int C, int R, int chunk,
    uint16_t* tg_out, uint16_t* tsv_out, void* scratch);
LAIATH_API int laiath_dspine_refine_idx(
    const float* raw, const float* rms, const float* packed, int T,
    const int* cand, int anchor,
    const uint8_t* head_ql, const uint8_t* head_qh, const int8_t* head_sc,
    const uint16_t* head_d, const float* norm_w, const uint16_t* tg,
    const uint16_t* tsv, const float* gate_b, int H, int R, int V,
    int* idx_out, float* score_out);
/// DSpine S3 KF (batch path; contract
/// .laiath/tasks/11-09-dspine-qwen38-27b-s3-quality/kernel/KF-design.md):
/// n co-batched sessions, session-major rows; S2 entries above = n 1.
LAIATH_API int laiath_dspine_codebook_gather_bf16(const void* codebook, int dtype,
    const int* ids, int n, int V, int C, float scale, uint16_t* out);
LAIATH_API int laiath_dspine_bridge_write_n(
    const float* x, const uint16_t* read_w, const uint16_t* anchor_codes,
    const uint16_t* packed_w, const float* gate_b, const uint16_t* write_w,
    const float* next_norm_w, float next_eps, float bridge_eps,
    int n, int T, int H, int C, int R,
    float* raw_out, float* rms_out, float* packed_out, float* out_resid,
    uint16_t* normed_bf16, void* scratch);
LAIATH_API int laiath_dspine_refine_idx_n(
    const float* raw, const float* rms, const float* packed, int n, int T,
    const int* cand, const int* anchors,
    const uint8_t* head_ql, const uint8_t* head_qh, const int8_t* head_sc,
    const uint16_t* head_d, const float* norm_w, const uint16_t* tg,
    const uint16_t* tsv, const float* gate_b, int H, int R, int V,
    int* idx_out, float* score_out);

/// qwen4moe FA decode glue (esimd_qwen4moe_fa_decode_glue.cpp, kernel_optimizer run
/// q4m_s1perf_fa_glue_r1): split + RMSNorm/M-RoPE Q and K + bf16 K/V cache write +
/// indexer raw-key write of one decoded position in one launch.
LAIATH_API int laiath_qwen4moe_fa_decode_glue(
    const float* qg, float* q_out, float* gate, float* k, const float* v,
    const float* q_norm, const float* k_norm, const int* positions, const int* mrope_section,
    uint16_t* k_pool, uint16_t* v_pool, const int32_t* block_table,
    int fa_rank, int n_blocks, int page_size, int pos,
    const float* idx_k_raw, uint16_t* idx_pool,
    int n_heads, int n_kv, int head_dim, int n_rot, float theta_base, float eps);
/// qwen4moe hc Q8_0 SOA -> BF16 widen (esimd_qwen4moe_hc_mix_decode.cpp, task item K1b):
/// out[r * n_in + k] = bf16_rne(f32(d[r * n_in / 32 + k / 32]) * f32(q[r * n_in + k])), bit-equal to the
/// engine loader's q8_0_rows_to_bf16. d fp16 [rows, n_in / 32], q int8 [rows, n_in], out bf16 [rows, n_in].
LAIATH_API int laiath_qwen4moe_hc_q8_widen_bf16(
    const uint16_t* d, const int8_t* q, uint16_t* out, int rows, int n_in);
/// qwen4exp indexer group pooling only (the second launch of
/// laiath_qwen4exp_idx_kwrite_pool_m; esimd_attention_qwen4exp_indexer.cpp).
LAIATH_API int laiath_qwen4exp_idx_pool_m(
    uint16_t* idx_pool, const int32_t* block_table, int fa_rank, int n_blocks, int page_size,
    int pos_start, int m, const float* k_norm, int n_rot, float freq_base, float eps);
// Gemma 4 N-session x M-row paged bf16 GQA SDP (sdp_gemma4_paged_nsess_lgrf.cpp, LGRF
// satellite DLL, so declared without LAIATH_API). Phase 1 + merge serve every session and
// every row; shapes (n_q, n_kv, hd) = (16, 8, 256) windowed and (16, 2, 512). The u64
// arrays of N are device memory: k/v pool base (layer pre-offset), int32 block table,
// kv_len0, m_valid, nblk. Row j < m_valid[s] attends [max(0, kv_len0+j-window), kv_len0+j);
// max_end >= kv_len0[s] + m_valid[s] - 1. Partials: part_slots(...) slots of head_dim
// floats (part_out) and of one float (part_max, part_lse). The _items queries return the
// global work-items the launch submits (same helper). Return 0 ok, 1 not served, <0 error.
int laiath_esimd_gemma4_sdp_paged_nsess_mrows(
    const float* q, float* part_out, float* part_max, float* part_lse,
    const uint64_t* k_pool_arr, const uint64_t* v_pool_arr, const uint64_t* bt_arr,
    const uint64_t* kv_len0_arr, const uint64_t* m_valid_arr, const uint64_t* nblk_arr,
    int n_sessions, int mx, int max_end, int page_size, int window,
    int n_q_heads, int n_kv_heads, int head_dim, float scale);
int64_t laiath_esimd_gemma4_sdp_paged_nsess_mrows_items(
    const float* q, float* part_out, float* part_max, float* part_lse,
    const uint64_t* k_pool_arr, const uint64_t* v_pool_arr, const uint64_t* bt_arr,
    const uint64_t* kv_len0_arr, const uint64_t* m_valid_arr, const uint64_t* nblk_arr,
    int n_sessions, int mx, int max_end, int page_size, int window,
    int n_q_heads, int n_kv_heads, int head_dim, float scale);
int laiath_esimd_gemma4_sdp_paged_nsess_merge(
    const float* part_out, const float* part_max, const float* part_lse, float* out,
    const uint64_t* kv_len0_arr, const uint64_t* m_valid_arr,
    int n_sessions, int mx, int max_end, int window, int n_q_heads, int head_dim);
int64_t laiath_esimd_gemma4_sdp_paged_nsess_merge_items(
    const float* part_out, const float* part_max, const float* part_lse, float* out,
    const uint64_t* kv_len0_arr, const uint64_t* m_valid_arr,
    int n_sessions, int mx, int max_end, int window, int n_q_heads, int head_dim);
int64_t laiath_esimd_gemma4_sdp_paged_nsess_part_slots(
    int n_sessions, int mx, int max_end, int window, int n_q_heads);
int laiath_esimd_gemma4_sdp_paged_nsess_row_group(void);
int64_t laiath_esimd_gemma4_sdp_paged_nsess_last_items(int which);

/// m-grid Q8_0 SOA AOS-parity matvec (esimd_dequant_matvec.cpp; Gemma 4 batched verify and draft dense route):
/// input f32 [m, ncols], output f32 [m, nrows], ONE launch at every m >= 1 (m = 1 included). Each row is
/// bit-identical to `laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd` on that input row, for both Q8_0 SOA
/// owners (KQuantSoa::Q8_0 and the (scales, values) tuple; same bytes). ND-range range<2>(ceil(m / TM), nrows);
/// TM = `..._tile(nrows)` (16 at nrows >= 65536, else 4); loops only over K blocks and the TM rows of the tile.
/// Refused (-4, no launch) only when m < 1, nrows < 1 or ncols is not a positive multiple of 32.
LAIATH_API int laiath_esimd_dequant_matvec_q8_0_soa_aosparity_m(
    const void* scales_base, const void* values_base,
    const float* input, float* output, int nrows, int ncols, int m);
/// Global work-items the entry above submits for the same arguments (-1 when it refuses).
LAIATH_API long long laiath_esimd_dequant_matvec_q8_0_soa_aosparity_m_items(
    const void* scales_base, const void* values_base,
    const float* input, float* output, int nrows, int ncols, int m);
/// Register tile TM (rows per work-item) the entry above uses at this nrows.
LAIATH_API long long laiath_esimd_dequant_matvec_q8_0_soa_aosparity_m_tile(int nrows);
/// Global work-items `laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m` submits for the same arguments (-1 when it
/// refuses). m > 32 is served by ceil(m / 32) tiles of 32 rows as extra work-groups of the same launch.
LAIATH_API long long laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m_items(
    const void* scales_base, const void* values_base,
    const uint16_t* input, float* output, int nrows, int ncols, int m);

/// Full-vocabulary sampled draw of m logits rows (sycl/sample_rows.cpp): per row, the token the host sampler
/// (temperature, top_k, top_p, one uniform) returns for the same edited row. logits [m, n] is read only; work
/// [m, n] receives each row after its edits (the row the host logprobs read). params (u32 words, device):
/// rand[m] (f32 bits) | off[m + 1] | ids[E] | sub[E] (f32 bits), E = off[m]; row i's edits are
/// [off[i], off[i + 1]), ids unique per row, sub = +inf masks the id to -inf, else the logit loses sub.
/// top_k <= 0 or >= n and top_p >= 1 disable the cut. out [2m] u32: token, then the edited logit bits of that
/// token. work may equal logits when no row has an edit (E = 0): the rows are then read in place. scratch:
/// laiath_sample_rows_scratch_bytes(n, m) device bytes, no initial content. In-order queue, no host
/// sync.
LAIATH_API int laiath_sample_rows(
    const float* logits, float* work, int n, int m, const uint32_t* params,
    float inv_t, float top_p, int top_k, uint32_t* out, void* scratch);
LAIATH_API size_t laiath_sample_rows_scratch_bytes(int n, int m);

#ifdef __cplusplus
}
#endif

#ifdef __cplusplus
#include <atomic>
// Kernel submit counter storage (sycl/gpu_runtime.cpp; main laiath_kernels DLL,
// not exported: the macro is for sources linked into that DLL).
extern std::atomic<uint64_t> g_laiath_kernel_submit_count;
// Put right before the single q.submit of a batched / row-raised entry (RT-2).
#define LAIATH_COUNT_SUBMIT() \
    g_laiath_kernel_submit_count.fetch_add(1, std::memory_order_relaxed)
#endif
