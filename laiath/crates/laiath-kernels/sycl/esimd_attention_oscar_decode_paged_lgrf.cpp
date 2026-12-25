// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// OSCAR fused dequant-in-attention decode kernel (#528 perf path) — STAGE 1.
//
// Goal: the OSCAR analog of esimd_attention_turboquant_decode_paged_v2_lgrf.cpp
// — read packed INT2 K/V directly inside attention, eliminating the
// decompress->bf16-scratch->SDP round-trip (measured at ~98% of OSCAR
// decode-attention on B390, see oscar_fused_perf_probe).
//
// FUSION MATH (proven in reference::oscar::oscar_fused_{score,av}):
//   K score: ⟨q, R_k c_k⟩ = ⟨q R_k, c_k⟩  — rotate the QUERY once by the
//            forward rotation, then dot against the stored rotated+dequant key
//            with NO per-key inverse rotation.
//   V out:   Σ_t w_t (R_v c_{v,t}) = R_v (Σ_t w_t c_{v,t}) — accumulate weighted
//            stored values in rotated space, apply R_v once at the end.
//
// STAGE 1 SCOPE (this file): the SIMPLEST correct shape — one work-item per
// (q_head), looping over all KV positions, single softmax pass (online). This
// is NOT yet the chunked/multi-phase fast path; it exists to (a) prove the
// dense 256×256 rotation is viable on the B390 doubleGRF target before
// investing in the chunked kernel, and (b) give a hardware parity target vs the
// CPU reference. SKIP_DEQUANT bypasses the INT2 unpack (LSC traffic preserved)
// to isolate the rotation+SDP shell cost. NOT wired into the engine decode loop
// — validated only by its ULT, so the in-progress decode bug-fix is untouched.
//
// head_dim is fixed at 256 (the OSCAR/Qwen3.6 geometry). INT2: 4 idx/byte, 64
// packed bytes/(token,head); scale buffer = 2 fp16 (scale, zero) per
// (token,head). Pools are block-table indexed exactly like oscar_paged.cpp.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>
#include <cmath>

#if defined(_WIN32)
  #define LAIATH_LGRF_API __declspec(dllexport)
#else
  #define LAIATH_LGRF_API __attribute__((visibility("default")))
#endif

extern "C" __declspec(dllimport) void* laiath_get_active_queue_ptr(void);

namespace esimd = sycl::ext::intel::esimd;
using namespace sycl::ext::intel::esimd;

static constexpr int HD = 256;            // head_dim
static constexpr int PACKED_BYTES = 64;   // 256 * 2 bits / 8

// fp16 (u16) -> f32 scalar helper (host-side fp16 layout, IEEE binary16).
static inline float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1F;
    uint32_t man  = h & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) { bits = sign; }
        else {
            // subnormal
            int e = -1;
            do { e++; man <<= 1; } while ((man & 0x400) == 0);
            man &= 0x3FF;
            bits = sign | ((uint32_t)(127 - 15 - e) << 23) | (man << 13);
        }
    } else if (exp == 0x1F) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (man << 13);
    }
    float f;
    __builtin_memcpy(&f, &bits, 4);
    return f;
}

extern "C" {

LAIATH_LGRF_API int laiath_esimd_gqa_attention_oscar_decode_paged_lgrf(
    const float*    q,
    float*          dst,
    const uint8_t*  packed_k,
    const uint8_t*  packed_v,
    const uint16_t* scale_k,
    const uint16_t* scale_v,
    const float*    rot_k,
    const float*    rot_v,
    const int32_t*  block_table,
    int page_size,
    int seq_k,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    float scale,
    int skip_dequant)
{
    if (head_dim != HD) return 1;            // shape miss
    if (n_q_heads % n_kv_heads != 0) return 1;
    sycl::queue* qp = static_cast<sycl::queue*>(laiath_get_active_queue_ptr());
    if (!qp) return -1;
    try {
        const int q_per_kv = n_q_heads / n_kv_heads;

        // STAGE 2 — split-K (flash-decoding) parallelization. STAGE 1 launched
        // only n_q_heads work-items, each serial over all seq_k → ~2x SLOWER
        // than decompress+SDP on the wide B390 (measured). Here phase 1 splits
        // the KV axis into CHUNK-sized blocks and launches n_q_heads*chunk_num
        // work-items, each running online-softmax over its chunk and emitting a
        // partial (acc[HD], m, l); phase 2 merges the chunk_num partials per
        // q-head and applies R_v once. q is rotated by R_k once per (head,chunk)
        // — still negligible vs the seq_k·HD² the decompress path re-rotates.
        constexpr int CHUNK = 256;
        const int chunk_num = (seq_k + CHUNK - 1) / CHUNK;

        // Partial scratch: [n_q_heads * chunk_num] of (HD acc + m + l).
        const size_t part_stride = (size_t)HD + 2;
        const size_t n_part = (size_t)n_q_heads * chunk_num;
        float* part = sycl::malloc_device<float>(n_part * part_stride, *qp);
        if (!part) return -1;

        auto run_phase1 = [&](auto skip_tag) {
            constexpr bool SKIP = decltype(skip_tag)::value;
            sycl::range<1> global((size_t)n_q_heads * chunk_num);
            qp->submit([&](sycl::handler& cgh) {
                cgh.parallel_for(sycl::nd_range<1>(global, sycl::range<1>(1)),
                    [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                        const int gid = (int)it.get_global_id(0);
                        const int qh = gid / chunk_num;
                        const int chunk = gid % chunk_num;
                        const int kvh = qh / q_per_kv;
                        const int pos0 = chunk * CHUNK;
                        const int pos1 = (pos0 + CHUNK < seq_k) ? (pos0 + CHUNK) : seq_k;
                        // rotate q by R_k once for this chunk
                        simd<float, HD> qv; qv.copy_from(q + qh * HD);
                        simd<float, HD> q_rot(0.0f);
                        for (int j = 0; j < HD; ++j) {
                            simd<float, HD> rrow; rrow.copy_from(rot_k + (size_t)j * HD);
                            float qj = qv[j];
                            q_rot += qj * rrow;
                        }
                        float m = -3.0e38f, l = 0.0f;
                        simd<float, HD> acc(0.0f);
                        for (int pos = pos0; pos < pos1; ++pos) {
                            const int phys = block_table[pos / page_size] * page_size + (pos % page_size);
                            const size_t koff = ((size_t)phys * n_kv_heads + kvh);
                            simd<float, HD> ck, cv;
                            if constexpr (SKIP) {
                                simd<uint8_t, PACKED_BYTES> pk; pk.copy_from(packed_k + koff * PACKED_BYTES);
                                simd<uint8_t, PACKED_BYTES> pv; pv.copy_from(packed_v + koff * PACKED_BYTES);
                                uint8_t pk0 = pk[0]; uint8_t pv0 = pv[0];
                                ck = (float)pk0; cv = (float)pv0;
                            } else {
                                float sk = f16_to_f32(scale_k[koff*2+0]), zk = f16_to_f32(scale_k[koff*2+1]);
                                float sv = f16_to_f32(scale_v[koff*2+0]), zv = f16_to_f32(scale_v[koff*2+1]);
                                simd<uint8_t, PACKED_BYTES> pk; pk.copy_from(packed_k + koff * PACKED_BYTES);
                                simd<uint8_t, PACKED_BYTES> pv; pv.copy_from(packed_v + koff * PACKED_BYTES);
                                #pragma unroll
                                for (int b = 0; b < PACKED_BYTES; ++b) {
                                    uint8_t bk = pk[b], bv = pv[b];
                                    ck[b*4+0]=((float)((bk>>0)&3)-zk)*sk; ck[b*4+1]=((float)((bk>>2)&3)-zk)*sk;
                                    ck[b*4+2]=((float)((bk>>4)&3)-zk)*sk; ck[b*4+3]=((float)((bk>>6)&3)-zk)*sk;
                                    cv[b*4+0]=((float)((bv>>0)&3)-zv)*sv; cv[b*4+1]=((float)((bv>>2)&3)-zv)*sv;
                                    cv[b*4+2]=((float)((bv>>4)&3)-zv)*sv; cv[b*4+3]=((float)((bv>>6)&3)-zv)*sv;
                                }
                            }
                            float score = esimd::reduce<float>(q_rot * ck, std::plus<>()) * scale;
                            float m_new = m > score ? m : score;
                            simd<float, 2> e_in; e_in[0] = m - m_new; e_in[1] = score - m_new;
                            simd<float, 2> e_out = esimd::exp(e_in);
                            float corr = e_out[0], p = e_out[1];
                            l = l * corr + p;
                            acc = acc * corr + p * cv;
                            m = m_new;
                        }
                        // emit partial (unnormalized acc, m, l)
                        float* po = part + (size_t)gid * part_stride;
                        acc.copy_to(po);
                        po[HD] = m; po[HD + 1] = l;
                    });
            });
        };
        if (skip_dequant) run_phase1(std::true_type{}); else run_phase1(std::false_type{});

        // Phase 2: one work-item per q-head merges its chunk_num partials
        // (online-softmax combine), normalizes, applies R_v once → dst.
        {
            sycl::range<1> global((size_t)n_q_heads);
            const int cn = chunk_num;
            const size_t ps = part_stride;
            const float* part_c = part;
            qp->submit([&](sycl::handler& cgh) {
                cgh.parallel_for(sycl::nd_range<1>(global, sycl::range<1>(1)),
                    [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                        const int qh = (int)it.get_global_id(0);
                        float m = -3.0e38f, l = 0.0f;
                        simd<float, HD> acc(0.0f);
                        for (int c = 0; c < cn; ++c) {
                            const float* po = part_c + ((size_t)qh * cn + c) * ps;
                            simd<float, HD> pacc; pacc.copy_from(po);
                            float pm = po[HD], pl = po[HD + 1];
                            if (pl <= 0.0f) continue; // empty chunk (pos0>=seq_k can't happen, guard anyway)
                            float m_new = m > pm ? m : pm;
                            simd<float, 2> e_in; e_in[0] = m - m_new; e_in[1] = pm - m_new;
                            simd<float, 2> e_out = esimd::exp(e_in);
                            float corr = e_out[0], pcorr = e_out[1];
                            l = l * corr + pl * pcorr;
                            acc = acc * corr + pacc * pcorr;
                            m = m_new;
                        }
                        acc = acc / l;
                        simd<float, HD> out(0.0f);
                        for (int i = 0; i < HD; ++i) {
                            simd<float, HD> rrow; rrow.copy_from(rot_v + (size_t)i * HD);
                            out[i] = esimd::reduce<float>(acc * rrow, std::plus<>());
                        }
                        out.copy_to(dst + qh * HD);
                    });
            });
        }
        qp->wait();
        sycl::free(part, *qp);
        return 0;
    } catch (sycl::exception const&) {
        return -1;
    } catch (const std::exception&) {
        return -2;
    } catch (...) {
        return -3;
    }
}

// ---------------------------------------------------------------------------
// Multi-query CAUSAL variant (#528 STAGE 2, MTP-verify path). seq_q query rows
// (the M draft tokens), query row r at absolute position pos_start + r attends
// causally to keys [0 .. pos_start + r]. Same fused identities + split-K
// two-phase structure as the decode kernel, with the q-axis widened to
// seq_q * n_q_heads and a causal cutoff per (row, chunk). Query layout matches
// the bf16 multiq SDP: q[(row * n_q_heads + qh) * HD]. Returns same rc codes.
LAIATH_LGRF_API int laiath_esimd_gqa_attention_oscar_decode_paged_lgrf_mq(
    const float*    q,
    float*          dst,
    const uint8_t*  packed_k,
    const uint8_t*  packed_v,
    const uint16_t* scale_k,
    const uint16_t* scale_v,
    const float*    rot_k,
    const float*    rot_v,
    const int32_t*  block_table,
    int page_size,
    int seq_q,
    int seq_k,
    int pos_start,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    float scale,
    int skip_dequant)
{
    if (head_dim != HD) return 1;
    if (n_q_heads % n_kv_heads != 0) return 1;
    if (seq_q < 1) return 1;
    sycl::queue* qp = static_cast<sycl::queue*>(laiath_get_active_queue_ptr());
    if (!qp) return -1;
    try {
        const int q_per_kv = n_q_heads / n_kv_heads;
        constexpr int CHUNK = 256;
        const int chunk_num = (seq_k + CHUNK - 1) / CHUNK;
        const int n_qrows = seq_q * n_q_heads;             // total query rows
        const size_t part_stride = (size_t)HD + 2;
        const size_t n_part = (size_t)n_qrows * chunk_num;
        float* part = sycl::malloc_device<float>(n_part * part_stride, *qp);
        if (!part) return -1;
        // q-HOIST (#584 level-2): pre-rotate every query row by R_k ONCE here,
        // instead of recomputing the dense HD×HD q·R_k inside phase 1 for every
        // (row, chunk). Phase 1 then just loads q_rot. This drops the rotation
        // count from n_qrows*chunk_num to n_qrows — decisive at prefill seq_q,
        // where the per-chunk recompute otherwise made fusion regress vs the
        // decompress path (which rotates each KEY once = seq_k*n_kv).
        float* q_rot_buf = sycl::malloc_device<float>((size_t)n_qrows * HD, *qp);
        if (!q_rot_buf) { sycl::free(part, *qp); return -1; }
        {
            sycl::range<1> grq((size_t)n_qrows);
            qp->submit([&](sycl::handler& cgh) {
                cgh.parallel_for(sycl::nd_range<1>(grq, sycl::range<1>(1)),
                    [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                        const int qrow = (int)it.get_global_id(0);
                        simd<float, HD> qv; qv.copy_from(q + (size_t)qrow * HD);
                        simd<float, HD> qr(0.0f);
                        for (int j = 0; j < HD; ++j) {
                            simd<float, HD> rrow; rrow.copy_from(rot_k + (size_t)j * HD);
                            float qj = qv[j];
                            qr += qj * rrow;
                        }
                        qr.copy_to(q_rot_buf + (size_t)qrow * HD);
                    });
            });
        }

        auto run_phase1 = [&](auto skip_tag) {
            constexpr bool SKIP = decltype(skip_tag)::value;
            sycl::range<1> global((size_t)n_qrows * chunk_num);
            qp->submit([&](sycl::handler& cgh) {
                cgh.parallel_for(sycl::nd_range<1>(global, sycl::range<1>(1)),
                    [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                        const int gid = (int)it.get_global_id(0);
                        const int qrow = gid / chunk_num;     // 0..n_qrows
                        const int chunk = gid % chunk_num;
                        const int row = qrow / n_q_heads;     // draft-token index
                        const int qh = qrow % n_q_heads;
                        const int kvh = qh / q_per_kv;
                        // causal: this query row attends to keys [0 .. key_max]
                        const int key_max = pos_start + row;
                        const int pos0 = chunk * CHUNK;
                        int pos1 = pos0 + CHUNK; if (pos1 > seq_k) pos1 = seq_k;
                        if (pos1 > key_max + 1) pos1 = key_max + 1;
                        float* po = part + (size_t)gid * part_stride;
                        if (pos0 >= pos1) { // chunk entirely masked
                            simd<float, HD> z(0.0f); z.copy_to(po);
                            po[HD] = -3.0e38f; po[HD + 1] = 0.0f;
                            return;
                        }
                        simd<float, HD> q_rot; q_rot.copy_from(q_rot_buf + (size_t)qrow * HD);
                        float m = -3.0e38f, l = 0.0f;
                        simd<float, HD> acc(0.0f);
                        for (int pos = pos0; pos < pos1; ++pos) {
                            const int phys = block_table[pos / page_size] * page_size + (pos % page_size);
                            const size_t koff = ((size_t)phys * n_kv_heads + kvh);
                            simd<float, HD> ck, cv;
                            if constexpr (SKIP) {
                                simd<uint8_t, PACKED_BYTES> pk; pk.copy_from(packed_k + koff * PACKED_BYTES);
                                simd<uint8_t, PACKED_BYTES> pv; pv.copy_from(packed_v + koff * PACKED_BYTES);
                                uint8_t pk0 = pk[0]; uint8_t pv0 = pv[0];
                                ck = (float)pk0; cv = (float)pv0;
                            } else {
                                float sk = f16_to_f32(scale_k[koff*2+0]), zk = f16_to_f32(scale_k[koff*2+1]);
                                float sv = f16_to_f32(scale_v[koff*2+0]), zv = f16_to_f32(scale_v[koff*2+1]);
                                simd<uint8_t, PACKED_BYTES> pk; pk.copy_from(packed_k + koff * PACKED_BYTES);
                                simd<uint8_t, PACKED_BYTES> pv; pv.copy_from(packed_v + koff * PACKED_BYTES);
                                #pragma unroll
                                for (int b = 0; b < PACKED_BYTES; ++b) {
                                    uint8_t bk = pk[b], bv = pv[b];
                                    ck[b*4+0]=((float)((bk>>0)&3)-zk)*sk; ck[b*4+1]=((float)((bk>>2)&3)-zk)*sk;
                                    ck[b*4+2]=((float)((bk>>4)&3)-zk)*sk; ck[b*4+3]=((float)((bk>>6)&3)-zk)*sk;
                                    cv[b*4+0]=((float)((bv>>0)&3)-zv)*sv; cv[b*4+1]=((float)((bv>>2)&3)-zv)*sv;
                                    cv[b*4+2]=((float)((bv>>4)&3)-zv)*sv; cv[b*4+3]=((float)((bv>>6)&3)-zv)*sv;
                                }
                            }
                            float score = esimd::reduce<float>(q_rot * ck, std::plus<>()) * scale;
                            float m_new = m > score ? m : score;
                            simd<float, 2> e_in; e_in[0] = m - m_new; e_in[1] = score - m_new;
                            simd<float, 2> e_out = esimd::exp(e_in);
                            float corr = e_out[0], p = e_out[1];
                            l = l * corr + p;
                            acc = acc * corr + p * cv;
                            m = m_new;
                        }
                        acc.copy_to(po);
                        po[HD] = m; po[HD + 1] = l;
                    });
            });
        };
        if (skip_dequant) run_phase1(std::true_type{}); else run_phase1(std::false_type{});

        {
            sycl::range<1> global((size_t)n_qrows);
            const int cn = chunk_num;
            const size_t ps = part_stride;
            const float* part_c = part;
            qp->submit([&](sycl::handler& cgh) {
                cgh.parallel_for(sycl::nd_range<1>(global, sycl::range<1>(1)),
                    [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                        const int qrow = (int)it.get_global_id(0);
                        float m = -3.0e38f, l = 0.0f;
                        simd<float, HD> acc(0.0f);
                        for (int c = 0; c < cn; ++c) {
                            const float* po = part_c + ((size_t)qrow * cn + c) * ps;
                            float pl = po[HD + 1];
                            if (pl <= 0.0f) continue;
                            simd<float, HD> pacc; pacc.copy_from(po);
                            float pm = po[HD];
                            float m_new = m > pm ? m : pm;
                            simd<float, 2> e_in; e_in[0] = m - m_new; e_in[1] = pm - m_new;
                            simd<float, 2> e_out = esimd::exp(e_in);
                            float corr = e_out[0], pcorr = e_out[1];
                            l = l * corr + pl * pcorr;
                            acc = acc * corr + pacc * pcorr;
                            m = m_new;
                        }
                        if (l <= 0.0f) l = 1.0f; // fully-masked guard (shouldn't happen: row sees >=1 key)
                        acc = acc / l;
                        simd<float, HD> out(0.0f);
                        for (int i = 0; i < HD; ++i) {
                            simd<float, HD> rrow; rrow.copy_from(rot_v + (size_t)i * HD);
                            out[i] = esimd::reduce<float>(acc * rrow, std::plus<>());
                        }
                        out.copy_to(dst + (size_t)qrow * HD);
                    });
            });
        }
        qp->wait();
        sycl::free(part, *qp);
        sycl::free(q_rot_buf, *qp);
        return 0;
    } catch (sycl::exception const&) {
        return -1;
    } catch (const std::exception&) {
        return -2;
    } catch (...) {
        return -3;
    }
}

} // extern "C"
