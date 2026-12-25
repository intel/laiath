// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// dGPU SMoE tier ops (10-10 dgpu-smoe-perf, WP-K; plan §3.3-3.5, §4).
//
//   laiath_moe_prefill_gather_soa  — (expert, plane) scatter of expert records into the plane-major
//                                    prefill SoA arena; returns a runtime-owned completion event.
//   laiath_moe_resolve_expert_ptrs — per-expert-slot pointer arrays for the *_scattered_m kernels,
//                                    built on the device from the device expert table.
//   laiath_moe_table_apply         — ordered device-table update (args copied at submit).
//   laiath_moe_cpu_export          — (10-20 CPU experts, plan §C1/§C3) x + host-tier slot list to the
//                                    pinned window descriptor, CPU slots nulled in the resolved arrays.
//   laiath_moe_cpu_combine         — (10-20, §C5) accum_bf16 += y (host USM), bf16 RNE.
//   laiath_moe_cpu_combine_f32     — (12-16 WP-S1q6, C-NULL) out_f32 += y (qwen4moe CPU-expert stream split).
//
// All submit on the main in-order compute queue through get_queue() (which also anchors any
// pending async copies) and never block. Pure data movement / pointer arithmetic: no SLM, no
// cross-work-item data dependencies; outputs are byte-exact and order-independent. The one
// exception is the export's slot compaction, done by ONE work-group with group scans so the slot
// order is fixed (ascending slot index s = t * n_used + j, §C4); its records are staged in SLM
// (barrier-ordered) so they reach host memory as whole 64 B lines.

#include <sycl/sycl.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include "ffi.h"
#include "../cpu/cpu_expert.h"  // §C1 window layout (single source of truth, WP-C1)

extern sycl::queue& get_queue();
// gpu_runtime.cpp: stores the event, returns a handle >= 1 for laiath_gpu_event_wait_release.
uint64_t laiath_internal_event_register(const sycl::event& e);

namespace {

constexpr int      kGatherMaxPlanes = 16;
constexpr int      kGatherWg        = 256;
constexpr int      kGatherVecs      = 4;                                   // uint4 per item per chunk
constexpr uint64_t kGatherChunk     = uint64_t(kGatherWg) * 16 * kGatherVecs;  // 16 KiB

struct GatherArgs {
    uint64_t src_off[kGatherMaxPlanes];
    uint64_t len[kGatherMaxPlanes];
    uint64_t dst_off[kGatherMaxPlanes];
    uint32_t chunk_begin[kGatherMaxPlanes + 1];   // prefix of per-plane chunk counts
    uint32_t n_planes;
    uint32_t chunks_per_expert;
};

constexpr int kResolveMaxPlanes = 13;
struct ResolveArgs {
    uint64_t off[kResolveMaxPlanes];
    int32_t  n_planes;
    int32_t  n_total;
};

// Table-mode SMOE substitution (10-16 WP-K, plan §2.3). See WP-K-design.md for the rule.
constexpr int kSmoeTopN = 16;  // ranks scanned per token (legacy SMOE top-16); candidates = 16 - n_used
struct SmoeArgs {
    uint64_t off[kResolveMaxPlanes];
    uint64_t vram_lo;
    uint64_t vram_hi;
    uint32_t t_miss_bits;  // ln(1 + max_alpha) as f32 bits
    uint32_t t_sub_bits;   // -ln(1 - max_alpha) as f32 bits
    int32_t  n_planes;
    int32_t  n_total;
    int32_t  n_experts;
    int32_t  n_used;
    int32_t  logits_stride;  // resolved row stride of router_logits (>= n_experts; host maps 0 -> n_experts)
};

// Comparisons are done on f32 bit patterns so the result does not depend on fast-math
// (icpx defaults to -fp-model=fast; NaN/inf checks and reassociation must not change it).
inline uint32_t f32_bits(float x) { return sycl::bit_cast<uint32_t>(x); }
inline bool bits_finite(uint32_t b) { return (b & 0x7F800000u) != 0x7F800000u; }
// Ranking key: larger key = higher rank. Descending float order with -0 == +0, NaN lowest.
inline uint32_t rank_key(uint32_t b) {
    if ((b & 0x7FFFFFFFu) > 0x7F800000u) return 0u;  // NaN
    if (b == 0x80000000u) b = 0u;                     // -0 -> +0
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
// max(x - y, 0) <= t for finite x, y and finite t >= 0 (given as bits); x - y is one IEEE op.
inline bool diff_le(float x, float y, uint32_t t_bits) {
    const uint32_t d = f32_bits(x - y);
    return (d & 0x80000000u) != 0u || d <= t_bits;
}

constexpr int kApplyBatch = 64;
constexpr int kApplyMax   = 512;
struct ApplyArgs {
    uint64_t val[kApplyBatch];
    int32_t  idx[kApplyBatch];
    int32_t  n;
};

bool is_usm(const void* p, const sycl::context& ctx, bool host_readable) {
    const sycl::usm::alloc t = sycl::get_pointer_type(p, ctx);
    if (host_readable) return t == sycl::usm::alloc::host || t == sycl::usm::alloc::shared;
    return t != sycl::usm::alloc::unknown;
}

}  // namespace

extern "C" LAIATH_API
int laiath_moe_prefill_gather_soa(const uint8_t* const* src_tab, int n_experts,
                                  const LaiathGatherPlane* planes, int n_planes,
                                  uint8_t* dst_base, uint64_t* out_event) {
    if (!out_event) return -1;
    *out_event = 0;
    if (!src_tab || !planes || !dst_base || n_experts < 0 ||
        n_planes < 1 || n_planes > kGatherMaxPlanes) {
        return -1;
    }
    if (n_experts == 0) return 0;
    try {
        sycl::queue& q = get_queue();
        const sycl::context ctx = q.get_context();
        if (!is_usm(src_tab, ctx, /*host_readable=*/true) || !is_usm(dst_base, ctx, false)) {
            std::fprintf(stderr, "[LAIATH] moe_prefill_gather_soa: src_tab must be host/shared USM, "
                                 "dst_base must be USM\n");
            return -1;
        }
        for (int e = 0; e < n_experts; ++e) {
            if (!src_tab[e]) return -1;
        }

        GatherArgs a{};
        a.n_planes = static_cast<uint32_t>(n_planes);
        uint64_t dst_end[kGatherMaxPlanes];
        uint64_t chunks = 0;
        const uint64_t ne = static_cast<uint64_t>(n_experts);
        for (int p = 0; p < n_planes; ++p) {
            const LaiathGatherPlane& d = planes[p];
            uint64_t span = 0, end = 0, src_end = 0;
            if (__builtin_mul_overflow(d.len, ne, &span) ||
                __builtin_add_overflow(d.dst_off, span, &end) ||
                __builtin_add_overflow(d.src_off, d.len, &src_end)) {
                return -1;
            }
            a.src_off[p] = d.src_off;
            a.len[p] = d.len;
            a.dst_off[p] = d.dst_off;
            a.chunk_begin[p] = static_cast<uint32_t>(chunks);
            chunks += (d.len + kGatherChunk - 1) / kGatherChunk;
            if (chunks > 0xFFFFFFFFull) return -1;
            dst_end[p] = end;
        }
        a.chunk_begin[n_planes] = static_cast<uint32_t>(chunks);
        a.chunks_per_expert = static_cast<uint32_t>(chunks);
        // Overlapping destination ranges would make two work-groups write the same bytes.
        for (int p = 0; p < n_planes; ++p) {
            if (a.len[p] == 0) continue;
            for (int r = p + 1; r < n_planes; ++r) {
                if (a.len[r] == 0) continue;
                if (a.dst_off[p] < dst_end[r] && a.dst_off[r] < dst_end[p]) return -1;
            }
        }
        if (chunks == 0) return 0;  // every plane empty: nothing to copy
        // Global ids must fit in int (DPC++ -fsycl-id-queries-fit-in-int default).
        const uint64_t groups = chunks * ne;
        if (groups > 0x7FFFFFFFull / kGatherWg) return -1;
        const size_t global = static_cast<size_t>(groups) * kGatherWg;

        sycl::event ev = q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(global, kGatherWg), [=](sycl::nd_item<1> it) {
                const uint32_t g = static_cast<uint32_t>(it.get_group(0));
                const uint32_t e = g / a.chunks_per_expert;
                const uint32_t c = g - e * a.chunks_per_expert;
                uint32_t p = 0;
                for (uint32_t k = 1; k < a.n_planes; ++k) {
                    if (c >= a.chunk_begin[k]) p = k;
                }
                const uint64_t len = a.len[p];
                const uint64_t local = uint64_t(c - a.chunk_begin[p]) * kGatherChunk;
                const uint64_t rem = len - local;
                const uint64_t n = rem < kGatherChunk ? rem : kGatherChunk;
                const uint8_t* src = src_tab[e] + a.src_off[p] + local;
                uint8_t* dst = dst_base + a.dst_off[p] + uint64_t(e) * len + local;
                const uint32_t lid = static_cast<uint32_t>(it.get_local_id(0));
                if (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst) | n) & 15) == 0) {
                    const sycl::uint4* s = reinterpret_cast<const sycl::uint4*>(src);
                    sycl::uint4* d = reinterpret_cast<sycl::uint4*>(dst);
                    const uint32_t nv = static_cast<uint32_t>(n >> 4);
                    sycl::uint4 v[kGatherVecs]{};  // lanes with i >= nv are never stored
#pragma unroll
                    for (int k = 0; k < kGatherVecs; ++k) {
                        const uint32_t i = uint32_t(k) * kGatherWg + lid;
                        if (i < nv) v[k] = s[i];
                    }
#pragma unroll
                    for (int k = 0; k < kGatherVecs; ++k) {
                        const uint32_t i = uint32_t(k) * kGatherWg + lid;
                        if (i < nv) d[i] = v[k];
                    }
                } else {
                    for (uint64_t b = lid; b < n; b += kGatherWg) dst[b] = src[b];
                }
            });
        });
        try {
            *out_event = laiath_internal_event_register(ev);
        } catch (...) {
            ev.wait();  // could not keep the handle: make the copy complete before returning
            return -1;
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_prefill_gather_soa error: %s\n", e.what());
        return -1;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] moe_prefill_gather_soa unknown exception\n");
        return -1;
    }
}

extern "C" LAIATH_API
int laiath_moe_resolve_expert_ptrs(const uint64_t* table_layer, const int32_t* topk_idx, int n_total,
                                   const uint64_t* plane_offs, int n_planes,
                                   uint64_t* out_ptrs, int cap_total, uint32_t* hits_layer) {
    // out_ptrs holds n_planes * cap_total entries (callers size it 13 * cap_total); every write
    // index p*n_total+i < n_planes*n_total, so n_total <= cap_total is the whole capacity guard.
    if (!table_layer || !topk_idx || !plane_offs || !out_ptrs || n_total < 0 || cap_total < 0 ||
        n_total > cap_total || n_planes < 1 || n_planes > kResolveMaxPlanes) {
        return -1;
    }
    if (n_total == 0) return 0;
    ResolveArgs a{};
    for (int p = 0; p < n_planes; ++p) a.off[p] = plane_offs[p];
    a.n_planes = n_planes;
    a.n_total = n_total;
    try {
        sycl::queue& q = get_queue();
        constexpr int WG = 64;
        const size_t global = (static_cast<size_t>(n_total) + WG - 1) / WG * WG;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(global, WG), [=](sycl::nd_item<1> it) {
                const int i = static_cast<int>(it.get_global_id(0));
                if (i >= a.n_total) return;
                const int32_t idx = topk_idx[i];
                const uint64_t b = idx >= 0 ? table_layer[idx] : 0;
                for (int p = 0; p < a.n_planes; ++p) {
                    out_ptrs[size_t(p) * size_t(a.n_total) + size_t(i)] = b ? b + a.off[p] : 0;
                }
                if (hits_layer && b) {
                    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                     sycl::access::address_space::global_space> hit(hits_layer[idx]);
                    hit.fetch_add(1u);
                }
            });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_resolve_expert_ptrs error: %s\n", e.what());
        return -1;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] moe_resolve_expert_ptrs unknown exception\n");
        return -1;
    }
}

extern "C" LAIATH_API
int laiath_moe_resolve_expert_ptrs_smoe(const uint64_t* table_layer, const int32_t* topk_idx, int n_total,
                                        const uint64_t* plane_offs, int n_planes,
                                        uint64_t* out_ptrs, int cap_total, uint32_t* hits_layer,
                                        const float* router_logits, int n_experts, int n_used,
                                        int logits_stride,
                                        uint64_t vram_lo, uint64_t vram_hi, float max_alpha,
                                        uint32_t* subs_layer, uint32_t* host_demand_layer) {
    // logits_stride: floats between consecutive tokens' router_logits rows; 0 = n_experts
    // (sentinel: every pre-existing caller passes 0 and is bit-identical). Needed because the
    // q4e verify rows carry the shared-gate row (stride n_experts + 1). One parameter on this
    // entry rather than a new entry (reuse-before-new, plan.md 35.4): a strided compaction copy
    // would add one launch per MoE layer per step (40 per step), and a second kernel would
    // duplicate the substitution rule.
    // Same guards as laiath_moe_resolve_expert_ptrs, plus the substitution inputs.
    if (!table_layer || !topk_idx || !plane_offs || !out_ptrs || n_total < 0 || cap_total < 0 ||
        n_total > cap_total || n_planes < 1 || n_planes > kResolveMaxPlanes) {
        return -1;
    }
    uint32_t alpha_bits = 0;
    std::memcpy(&alpha_bits, &max_alpha, sizeof(alpha_bits));
    if (!router_logits || n_experts < 1 || n_used < 1 || n_used > n_experts || n_total % n_used != 0 ||
        vram_lo > vram_hi || !bits_finite(alpha_bits) || !(max_alpha >= 0.0f) || !(max_alpha < 1.0f) ||
        !(logits_stride == 0 || logits_stride >= n_experts)) {
        return -1;
    }
    if (n_total == 0) return 0;
    SmoeArgs a{};
    for (int p = 0; p < n_planes; ++p) a.off[p] = plane_offs[p];
    a.vram_lo = vram_lo;
    a.vram_hi = vram_hi;
    a.t_miss_bits = f32_bits(static_cast<float>(std::log1p(static_cast<double>(max_alpha))));
    a.t_sub_bits = f32_bits(static_cast<float>(-std::log1p(-static_cast<double>(max_alpha))));
    a.n_planes = n_planes;
    a.n_total = n_total;
    a.n_experts = n_experts;
    a.n_used = n_used;
    a.logits_stride = logits_stride > 0 ? logits_stride : n_experts;
    try {
        sycl::queue& q = get_queue();
        constexpr int WG = 64;
        const size_t global = (static_cast<size_t>(n_total) + WG - 1) / WG * WG;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(global, WG), [=](sycl::nd_item<1> it) {
                const int i = static_cast<int>(it.get_global_id(0));
                if (i >= a.n_total) return;
                const int32_t idx = topk_idx[i];
                const uint64_t b = idx >= 0 ? table_layer[idx] : 0;
                auto in_vram = [&](uint64_t v) { return v != 0 && v >= a.vram_lo && v < a.vram_hi; };
                uint64_t base = b;
                int sub_e = -1;  // expert whose base was written by a substitution (< n_experts)
                if (b != 0 && !in_vram(b)) {
                    using CounterRef = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                                        sycl::memory_scope::device,
                                                        sycl::access::address_space::global_space>;
                    if (host_demand_layer) CounterRef(*host_demand_layer).fetch_add(1u);
                    // Host-resident request: scan token t's ranks n_used+1..16 (excluding its
                    // top-k set) for the first VRAM-resident expert within max_alpha.
                    const int ncand = kSmoeTopN - a.n_used;
                    const int t = i / a.n_used;
                    const float* lg = router_logits + size_t(t) * size_t(a.logits_stride);
                    const uint32_t miss_bits = idx < a.n_experts ? f32_bits(lg[idx]) : 0x7F800000u;
                    uint64_t sub = 0;
                    if (ncand > 0 && bits_finite(miss_bits)) {
                        int32_t tk[kSmoeTopN - 1];
#pragma unroll
                        for (int j = 0; j < kSmoeTopN - 1; ++j) {
                            tk[j] = j < a.n_used ? topk_idx[t * a.n_used + j] : -1;
                        }
                        const float l_miss = sycl::bit_cast<float>(miss_bits);
                        float s = 0.0f;
                        uint32_t prev_key = 0xFFFFFFFFu;  // above every rank_key value
                        int prev_e = -1;
                        for (int r = 0; r < ncand; ++r) {
                            // Next expert in (key desc, id asc) order after (prev_key, prev_e).
                            uint32_t best_key = 0;
                            int best_e = -1;
                            for (int e = 0; e < a.n_experts; ++e) {
                                const uint32_t k = rank_key(f32_bits(lg[e]));
                                if (k > prev_key || (k == prev_key && e <= prev_e)) continue;
                                if (best_e >= 0 && k <= best_key) continue;
                                bool in_topk = false;
#pragma unroll
                                for (int j = 0; j < kSmoeTopN - 1; ++j) in_topk |= (tk[j] == e);
                                if (in_topk) continue;
                                best_key = k;
                                best_e = e;
                            }
                            if (best_e < 0) break;  // fewer non-top-k experts than ranks
                            prev_key = best_key;
                            prev_e = best_e;
                            const uint32_t cb = f32_bits(lg[best_e]);
                            if (r == 0) {
                                // S_{k+1}: non-finite or zero -> no substitution (legacy outcome).
                                if (!bits_finite(cb) || (cb & 0x7FFFFFFFu) == 0u) break;
                                s = sycl::bit_cast<float>(cb);
                                if (!diff_le(l_miss, s, a.t_miss_bits)) break;  // alpha_miss > max_alpha
                            }
                            if (!bits_finite(cb)) continue;
                            // alpha_sub grows with rank (logits descend): first failure ends the scan.
                            if (!diff_le(s, sycl::bit_cast<float>(cb), a.t_sub_bits)) break;
                            const uint64_t bc = table_layer[best_e];
                            if (in_vram(bc)) {
                                sub = bc;
                                sub_e = best_e;
                                break;
                            }
                        }
                    }
                    if (sub != 0) {
                        base = sub;
                        if (subs_layer) CounterRef(*subs_layer).fetch_add(1u);
                    }
                }
                for (int p = 0; p < a.n_planes; ++p) {
                    out_ptrs[size_t(p) * size_t(a.n_total) + size_t(i)] = base ? base + a.off[p] : 0;
                }
                if (hits_layer && b) {
                    using HitRef = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                                    sycl::access::address_space::global_space>;
                    // The expert actually READ: the substituted-in expert for a substituted entry,
                    // else the requested one (plan §2.3a O2).
                    HitRef(hits_layer[sub_e >= 0 ? sub_e : idx]).fetch_add(1u);
                }
            });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_resolve_expert_ptrs_smoe error: %s\n", e.what());
        return -1;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] moe_resolve_expert_ptrs_smoe unknown exception\n");
        return -1;
    }
}

extern "C" LAIATH_API
int laiath_moe_table_apply(uint64_t* table, const int32_t* idx, const uint64_t* val, int n) {
    if (n < 0 || n > kApplyMax) return -1;
    if (n == 0) return 0;
    if (!table || !idx || !val) return -1;
    for (int k = 0; k < n; ++k) {
        if (idx[k] < 0) return -1;
    }
    try {
        sycl::queue& q = get_queue();
        for (int base = 0; base < n; base += kApplyBatch) {
            ApplyArgs a{};
            a.n = (n - base) < kApplyBatch ? (n - base) : kApplyBatch;
            for (int k = 0; k < a.n; ++k) {
                a.idx[k] = idx[base + k];
                a.val[k] = val[base + k];
            }
            // Sequential in one work-item: duplicate indices resolve as "last write wins", and the
            // in-order queue orders this before every later submission (plan §3.5, A-Q1).
            q.submit([&](sycl::handler& h) {
                h.single_task([=]() {
                    for (int k = 0; k < a.n; ++k) table[a.idx[k]] = a.val[k];
                });
            });
        }
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_table_apply error: %s\n", e.what());
        return -1;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] moe_table_apply unknown exception\n");
        return -1;
    }
}

// ---------------------------------------------------------------------------------------------
// 10-20 CPU-side expert compute (plan §3.2 §C1/§C3/§C5/§C6).
// ---------------------------------------------------------------------------------------------

static_assert(sizeof(CpuExpDescHdr) == 32 && offsetof(CpuExpDescHdr, seq) == 0 &&
              offsetof(CpuExpDescHdr, n_slots) == 4 && offsetof(CpuExpDescHdr, cap_slots) == 28,
              "§C1 CpuExpDescHdr layout");
static_assert(sizeof(CpuExpSlot) == 120 && offsetof(CpuExpSlot, weight) == 12 &&
              offsetof(CpuExpSlot, planes) == 16 && CPUEXP_NPLANES == kResolveMaxPlanes,
              "§C1 CpuExpSlot layout");

namespace {
constexpr int kExportWg = 256;  // one work-group: fixed compaction order, single "seq last" writer
constexpr int kExportSg = 16;   // sub-group width: one store message = 16 dwords = one 64 B line
constexpr int kSlotDw   = static_cast<int>(sizeof(CpuExpSlot) / 4);  // 30 dwords per slot record
static_assert(sizeof(CpuExpSlot) % 8 == 0 && kExportWg % kExportSg == 0, "export store mapping");
static_assert(offsetof(CpuExpSlot, tok) == 0 && offsetof(CpuExpSlot, j) == 4 && offsetof(CpuExpSlot, expert) == 8 &&
              kSlotDw == 4 + 2 * CPUEXP_NPLANES, "export SLM record dword map");

// Host-USM writes from the GPU must cover whole 64 B lines: a store message that straddles a line
// (or covers part of one) becomes partial-line PCIe writes, ~90x slower on B70 (an 8 KB x copy at
// the §C1 offset 32 + 120 * cap_slots == 32 mod 64 took ~130 us vs 1.4 us aligned, V23 / 10-20).
// Dword i of dst is written by work-item (i - h) mod kExportWg, h = dwords before the first line
// boundary: the h head dwords form one partial line, then every sub-group (16 lanes, consecutive
// dwords) writes exactly one aligned line. Each dword is written once, by one work-item.
// The stores are non-temporal: a plain store parks the line in the GPU cache, where an iGPU lets it
// drain to host memory after the seq store below (the fences do not order that drain), so the CPU
// pool saw seq with only part of the slots / x landed (about 1 window in 10 when consecutive windows
// on one desc carry different data). A streaming store reaches host memory ahead of the fences.
template <class Src>
inline void export_copy_lines(uint32_t* dst, uint64_t n, uint32_t lid, Src src) {
    const uint64_t head = ((64u - (reinterpret_cast<uintptr_t>(dst) & 63u)) & 63u) / 4u;
    const uint64_t h = n < head ? n : head;
    if (lid < h) __builtin_nontemporal_store(src(lid), &dst[lid]);
    for (uint64_t i = h + lid; i < n; i += kExportWg) __builtin_nontemporal_store(src(i), &dst[i]);
}

struct ExportArgs {
    uint64_t vram_lo, vram_hi, ring_lo, ring_hi;
    uint64_t n_x;       // seq_len * hidden
    int32_t  n_planes;
    int32_t  n_total;
    int32_t  n_used;
    uint32_t select;
    uint32_t seq;
};
}  // namespace

extern "C" LAIATH_API
int laiath_moe_cpu_export(uint64_t* ptrs, int n_planes, int n_total,
                          const int32_t* topk_idx, const float* topk_wgt, const float* x_f32,
                          int seq_len, int hidden,
                          uint64_t vram_lo, uint64_t vram_hi, uint64_t ring_lo, uint64_t ring_hi,
                          int select, void* desc, uint32_t seq) {
    if (!ptrs || !topk_idx || !topk_wgt || !x_f32 || !desc || n_planes < 1 || n_planes > kResolveMaxPlanes ||
        seq_len < 1 || hidden < 1 || n_total < seq_len || n_total % seq_len != 0 || vram_lo > vram_hi ||
        ring_lo > ring_hi || seq == 0) {
        return -1;
    }
    try {
        sycl::queue& q = get_queue();
        if (!is_usm(desc, q.get_context(), /*host_readable=*/true)) {
            std::fprintf(stderr, "[LAIATH] moe_cpu_export: desc must be host/shared USM\n");
            return -1;
        }
        // Host-written header fields (§C1: written at `begin`, before this call) bound the writes:
        // slots[n_slots <= n_total <= cap_slots]; x[seq_len * hidden] (x capacity = seq_cap * hidden
        // >= seq_len * hidden is the caller's contract, header seq_len/hidden must match the call).
        CpuExpDescHdr* hdr = static_cast<CpuExpDescHdr*>(desc);
        if (hdr->seq_len != static_cast<uint32_t>(seq_len) || hdr->hidden != static_cast<uint32_t>(hidden) ||
            static_cast<uint64_t>(n_total) > hdr->cap_slots) {
            std::fprintf(stderr, "[LAIATH] moe_cpu_export: desc header (seq_len %u hidden %u cap_slots %u) "
                                 "does not fit seq_len %d hidden %d n_total %d\n",
                         hdr->seq_len, hdr->hidden, hdr->cap_slots, seq_len, hidden, n_total);
            return -1;
        }
        CpuExpSlot* slots = cpuexp_slots(hdr);
        float* x_dst = const_cast<float*>(cpuexp_x(hdr));
        ExportArgs a{};
        a.vram_lo = vram_lo;
        a.vram_hi = vram_hi;
        a.ring_lo = ring_lo;
        a.ring_hi = ring_hi;
        a.n_x = static_cast<uint64_t>(seq_len) * static_cast<uint64_t>(hidden);
        a.n_planes = n_planes;
        a.n_total = n_total;
        a.n_used = n_total / seq_len;
        a.select = select != 0 ? 1u : 0u;
        a.seq = seq;
        q.submit([&](sycl::handler& h) {
            // One chunk's slot records (<= kExportWg), staged so they reach host memory as whole lines.
            sycl::local_accessor<uint32_t, 1> rec(sycl::range<1>(size_t(kExportWg) * kSlotDw), h);
            h.parallel_for(sycl::nd_range<1>(kExportWg, kExportWg),
                           [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kExportSg)]] {
                const auto g = it.get_group();
                const uint32_t lid = static_cast<uint32_t>(it.get_local_id(0));
                // (1) x rows (f32 gate/up input), line-aligned host stores, each dword by one work-item.
                export_copy_lines(reinterpret_cast<uint32_t*>(x_dst), a.n_x, lid,
                                  [=](uint64_t i) { return sycl::bit_cast<uint32_t>(x_f32[i]); });
                // (2)+(3) §C3 selection over every slot, compacted in ascending s; a CPU slot's
                // planes are captured into its record, then nulled in the resolved arrays. Each
                // work-item touches only column s of ptrs, so the read-then-null has no race.
                // Records go to SLM at their compacted position, then the chunk's tot * 120 B run
                // (contiguous after the previous chunks' records) is copied out line-aligned.
                uint32_t base = 0;
                for (int c0 = 0; c0 < a.n_total; c0 += kExportWg) {
                    const int s = c0 + static_cast<int>(lid);
                    uint32_t cpu = 0;
                    if (s < a.n_total && a.select) {
                        const uint64_t p0 = ptrs[s];  // plane 0 (gate d) of slot s
                        const bool in_vram = p0 >= a.vram_lo && p0 < a.vram_hi;
                        const bool in_ring = p0 >= a.ring_lo && p0 < a.ring_hi;
                        cpu = (p0 != 0 && !in_vram && !in_ring) ? 1u : 0u;
                    }
                    const uint32_t pos = sycl::exclusive_scan_over_group(g, cpu, sycl::plus<uint32_t>());
                    const uint32_t tot = sycl::reduce_over_group(g, cpu, sycl::plus<uint32_t>());
                    if (cpu) {
                        // §C1 CpuExpSlot as dwords (little endian): tok, j, expert, weight, planes[p] lo/hi.
                        const size_t r = size_t(pos) * kSlotDw;
                        rec[r + 0] = static_cast<uint32_t>(s / a.n_used);
                        rec[r + 1] = static_cast<uint32_t>(s % a.n_used);
                        rec[r + 2] = static_cast<uint32_t>(topk_idx[s]);
                        rec[r + 3] = sycl::bit_cast<uint32_t>(topk_wgt[s]);
                        for (int p = 0; p < kResolveMaxPlanes; ++p) {
                            uint64_t v = 0;
                            if (p < a.n_planes) {
                                uint64_t* cell = ptrs + (size_t(p) * size_t(a.n_total) + size_t(s));
                                v = *cell;
                                *cell = 0;
                            }
                            rec[r + 4 + 2 * p] = static_cast<uint32_t>(v);
                            rec[r + 5 + 2 * p] = static_cast<uint32_t>(v >> 32);
                        }
                    }
                    if (tot != 0) {  // tot is group-uniform: the barriers below are reached by all or none
                        sycl::group_barrier(g);  // records in SLM
                        export_copy_lines(reinterpret_cast<uint32_t*>(slots + base), uint64_t(tot) * kSlotDw, lid,
                                          [=](uint64_t i) { return rec[i]; });
                        sycl::group_barrier(g);  // SLM reads done before the next chunk overwrites it
                    }
                    base += tot;
                }
                // (4) Every work-item's host-USM writes are made system-visible before the group
                // barrier; then one item writes n_slots, fences again, and publishes seq LAST.
                // seq is a plain aligned 32-bit store (no PCIe atomic needed); the CPU side reads it
                // with an acquire load.
                sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
                sycl::group_barrier(g);
                if (lid == 0) {
                    hdr->n_slots = base;
                    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
                    *reinterpret_cast<volatile uint32_t*>(&hdr->seq) = a.seq;
                }
            });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_cpu_export error: %s\n", e.what());
        return -1;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] moe_cpu_export unknown exception\n");
        return -1;
    }
}

extern "C" LAIATH_API
int laiath_moe_cpu_combine(const float* y, uint16_t* accum_bf16, int hidden, int seq_len) {
    if (!y || !accum_bf16 || hidden < 1 || seq_len < 1) return -1;
    const uint64_t n = static_cast<uint64_t>(hidden) * static_cast<uint64_t>(seq_len);
    constexpr int WG = 256;
    if (n > 0x7FFFFFFFull - WG) return -1;  // global ids fit in int
    try {
        sycl::queue& q = get_queue();
        const sycl::context ctx = q.get_context();
        const sycl::usm::alloc y_type = sycl::get_pointer_type(y, ctx);
        if (y_type == sycl::usm::alloc::unknown || !is_usm(accum_bf16, ctx, false)) {
            std::fprintf(stderr, "[LAIATH] moe_cpu_combine: y and accum_bf16 must be USM\n");
            return -1;
        }
        if (y_type == sycl::usm::alloc::host || y_type == sycl::usm::alloc::shared) {
            cpuexp_flush_lines(y, static_cast<size_t>(n) * sizeof(float));
        }
        const uint32_t* y_u32 = reinterpret_cast<const uint32_t*>(y);
        const size_t global = (static_cast<size_t>(n) + WG - 1) / WG * WG;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(global, WG), [=](sycl::nd_item<1> it) {
                const size_t i = it.get_global_id(0);
                if (i >= n) return;
                // §C5: bf16_rne(f32(accum) + y); one IEEE add, RNE via the bfloat16 conversion.
                // Non-temporal load (paired with cpuexp_flush_lines above and export_copy_lines'
                // non-temporal stores) prevents stale host-USM cache hits on UMA iGPUs across
                // parity-reused windows.
                const float acc = sycl::bit_cast<float>(static_cast<uint32_t>(accum_bf16[i]) << 16);
                const float yi = sycl::bit_cast<float>(__builtin_nontemporal_load(&y_u32[i]));
                const sycl::ext::oneapi::bfloat16 r(acc + yi);
                accum_bf16[i] = sycl::bit_cast<uint16_t>(r);
            });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_cpu_combine error: %s\n", e.what());
        return -1;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] moe_cpu_combine unknown exception\n");
        return -1;
    }
}

// C-NULL f32 combine (task 12-16-qwen4-cpu-expert-enable WP-S1q6): out[i] += y[i] in f32 for i < seq_len*hidden, on
// the main in-order queue (after the experts kernel that skipped the CPU slots, before the residual). Reuse note:
// laiath_moe_cpu_combine above was considered and rejected: it accumulates into bf16 with RNE, a dtype flag would
// change its FFI signature and the Qwen3.6 cpu_combine_exact test, and the qwen4moe layer output is f32. y: any USM
// (host USM is read in place, same line flush + non-temporal load as the bf16 combine); out: USM. One IEEE add per
// element, no reduction: deterministic. -1 (no submit) on null / non-USM pointers, hidden < 1 or seq_len < 1.
extern "C" LAIATH_API
int laiath_moe_cpu_combine_f32(const float* y, float* out, int hidden, int seq_len) {
    if (!y || !out || hidden < 1 || seq_len < 1) return -1;
    const uint64_t n = static_cast<uint64_t>(hidden) * static_cast<uint64_t>(seq_len);
    constexpr int WG = 256;
    if (n > 0x7FFFFFFFull - WG) return -1;  // global ids fit in int
    try {
        sycl::queue& q = get_queue();
        const sycl::context ctx = q.get_context();
        const sycl::usm::alloc y_type = sycl::get_pointer_type(y, ctx);
        if (y_type == sycl::usm::alloc::unknown || !is_usm(out, ctx, false)) {
            std::fprintf(stderr, "[LAIATH] moe_cpu_combine_f32: y and out must be USM\n");
            return -1;
        }
        if (y_type == sycl::usm::alloc::host || y_type == sycl::usm::alloc::shared) {
            cpuexp_flush_lines(y, static_cast<size_t>(n) * sizeof(float));
        }
        const uint32_t* y_u32 = reinterpret_cast<const uint32_t*>(y);
        const size_t global = (static_cast<size_t>(n) + WG - 1) / WG * WG;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(global, WG), [=](sycl::nd_item<1> it) {
                const size_t i = it.get_global_id(0);
                if (i >= n) return;
                const float yi = sycl::bit_cast<float>(__builtin_nontemporal_load(&y_u32[i]));
                out[i] = out[i] + yi;
            });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] moe_cpu_combine_f32 error: %s\n", e.what());
        return -1;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] moe_cpu_combine_f32 unknown exception\n");
        return -1;
    }
}
