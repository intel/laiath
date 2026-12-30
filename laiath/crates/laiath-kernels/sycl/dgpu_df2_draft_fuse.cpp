// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// q4m_dec D (12-22): DFlash2 drafter small-op fusion (launch-count reduction, bit-identical outputs).
//
// The drafter's per-layer noise path ran 9 launches between the q/k/v projections and the attention:
//   rms_norm(q) + rms_norm(k) + rope(q) + rope(k) + 5 x f32->bf16 thd->htd transposes
//   (q -> q_bf16, k -> ctx cache, v -> ctx cache, k -> block scratch, v -> block scratch),
// and the ctx ingest ran rms_norm(k) + rope(k) + 2 transposes per layer. Every one of these kernels reads or writes
// a few KB, so their cost is launch latency. This file replaces them with
//   laiath_df2_rms_norm2   : ONE ESIMD launch for two independent row ranges (q rows with q_norm, k rows with
//                            k_norm). Body copied from laiath_esimd_rms_norm (esimd_elementwise.cpp), so every row
//                            is computed by the same instruction sequence -> bit-identical.
//   laiath_df2_rope_tr     : ONE SIMT launch doing neox RoPE on q/k (expression copied from
//                            kernel_rope_neox_asymmetric, element_wise.cpp) and the bf16 thd->htd stores of q, k, v
//                            to up to two destinations each (same f32_to_bf16_bits RNE as
//                            kernel_f32_to_bf16_thd_to_htd). The f32 rope result is not written back (no reader).
// Only n_rot == head_dim (full rotation) is supported; any other shape returns < 0 and the caller keeps the
// unfused chain.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include "ffi.h"
#include <cstdio>
#include <cstdint>

extern sycl::queue& get_queue();

namespace {
constexpr int EPT = 64;  // == esimd_elementwise.cpp EPT

inline unsigned short df2_f32_to_bf16_bits(float x) {
    unsigned int bits = sycl::bit_cast<unsigned int>(x);
    unsigned int bias = 0x7FFF + ((bits >> 16) & 1);
    return (unsigned short)((bits + bias) >> 16);
}
}  // namespace

extern "C" LAIATH_API int laiath_df2_rms_norm2(
    float* xa, const float* wa, int na,
    float* xb, const float* wb, int nb,
    int ncols, float eps)
{
    try {
        if (na < 0 || nb < 0 || ncols <= 0) return -4;
        if (na + nb == 0) return 0;
        auto& queue = get_queue();
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(na + nb),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;
                    int row = (int)idx[0];
                    float* x = xa;
                    const float* weight = wa;
                    if (row >= na) { row -= na; x = xb; weight = wb; }
                    const float* row_x = x + row * ncols;
                    float* row_dst = x + row * ncols;

                    float sq_sum = 0.0f;
                    for (int c = 0; c < ncols; c += EPT) {
                        int rem = ncols - c;
                        if (rem >= EPT) {
                            simd<float, EPT> v = block_load<float, EPT>(row_x + c);
                            sq_sum += detail::sum<float, float, EPT>(v * v);
                        } else {
                            for (int i = c; i < ncols; i++) sq_sum += row_x[i] * row_x[i];
                        }
                    }

                    float rms_inv = 1.0f / sycl::sqrt(sq_sum / (float)ncols + eps);

                    for (int c = 0; c < ncols; c += EPT) {
                        int rem = ncols - c;
                        if (rem >= EPT) {
                            simd<float, EPT> v = block_load<float, EPT>(row_x + c);
                            simd<float, EPT> w = block_load<float, EPT>(weight + c);
                            block_store<float, EPT>(row_dst + c, v * rms_inv * w);
                        } else {
                            for (int i = c; i < ncols; i++)
                                row_dst[i] = row_x[i] * rms_inv * weight[i];
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] df2_rms_norm2 error: %s\n", e.what());
        return -1;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] df2_rms_norm2 unknown exception\n");
        return -3;
    }
}

// q [T, hq, D] f32 (nullable when hq == 0) -> q_dst [hq, T, D] bf16 (head stride q_stride), rotated.
// k [T, hk, D] f32 -> k_dst0 (head stride s0), k_dst1 (nullable, head stride s1), rotated.
// v [T, hk, D] f32 (nullable) -> v_dst0 (stride s0), v_dst1 (nullable, stride s1), copied.
// Rotation position of row t is pos_offset + t; theta as laiath_rope_neox_asymmetric; n_rot must equal D.
extern "C" LAIATH_API int laiath_df2_rope_tr(
    const float* q, unsigned short* q_dst, int hq, int q_stride,
    const float* k, unsigned short* k_dst0, unsigned short* k_dst1,
    const float* v, unsigned short* v_dst0, unsigned short* v_dst1,
    int hk, int T, int D, int n_rot, int s0, int s1,
    float theta_base, int pos_offset)
{
    try {
        if (n_rot != D || (D & 1) != 0 || T <= 0 || hk < 0 || hq < 0) return -4;
        if (hq > 0 && (q == nullptr || q_dst == nullptr)) return -5;
        if (hk > 0 && (k == nullptr || k_dst0 == nullptr)) return -5;
        const int half = D / 2;
        const int hv = (v != nullptr) ? hk : 0;
        const int heads = hq + hk + hv;
        const int total = T * heads * half;
        if (total == 0) return 0;
        constexpr int block = 256;
        const int grid = (total + block - 1) / block * block;
        auto& queue = get_queue();
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block), [=](sycl::nd_item<1> item) {
                const int idx = (int)item.get_global_id(0);
                if (idx >= total) return;
                const int t = idx / (heads * half);
                const int rem = idx % (heads * half);
                int hh = rem / half;
                const int i = rem % half;
                if (hh < hq + hk) {
                    const float* x;
                    int nh;
                    int h;
                    if (hh < hq) { x = q; nh = hq; h = hh; } else { x = k; nh = hk; h = hh - hq; }
                    const int base = (t * nh + h) * D;
                    // == kernel_rope_neox_asymmetric (element_wise.cpp)
                    const float pos = static_cast<float>(pos_offset + t);
                    const float freq = pos * sycl::pow(theta_base,
                        -2.0f * static_cast<float>(i) / static_cast<float>(n_rot));
                    const float cos_t = sycl::cos(freq);
                    const float sin_t = sycl::sin(freq);
                    const float x0 = x[base + i];
                    const float x1 = x[base + i + half];
                    const float y0 = x0 * cos_t - x1 * sin_t;
                    const float y1 = x0 * sin_t + x1 * cos_t;
                    const unsigned short b0 = df2_f32_to_bf16_bits(y0);
                    const unsigned short b1 = df2_f32_to_bf16_bits(y1);
                    if (hh < hq) {
                        const int o = h * q_stride + t * D;
                        q_dst[o + i] = b0;
                        q_dst[o + i + half] = b1;
                    } else {
                        const int o0 = h * s0 + t * D;
                        k_dst0[o0 + i] = b0;
                        k_dst0[o0 + i + half] = b1;
                        if (k_dst1 != nullptr) {
                            const int o1 = h * s1 + t * D;
                            k_dst1[o1 + i] = b0;
                            k_dst1[o1 + i + half] = b1;
                        }
                    }
                } else {
                    const int h = hh - hq - hk;
                    const int base = (t * hk + h) * D;
                    const unsigned short b0 = df2_f32_to_bf16_bits(v[base + i]);
                    const unsigned short b1 = df2_f32_to_bf16_bits(v[base + i + half]);
                    const int o0 = h * s0 + t * D;
                    v_dst0[o0 + i] = b0;
                    v_dst0[o0 + i + half] = b1;
                    if (v_dst1 != nullptr) {
                        const int o1 = h * s1 + t * D;
                        v_dst1[o1 + i] = b0;
                        v_dst1[o1 + i + half] = b1;
                    }
                }
            });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] df2_rope_tr error: %s\n", e.what());
        return -1;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] df2_rope_tr unknown exception\n");
        return -3;
    }
}

// laiath_df2_conv_add_rms_norm_bf16out: the GroupedDynamicCausalConv "finish" (laiath_dflash2_grouped_dyn_conv_f32,
// phase 1, dflash2_dyn_conv.cpp) fused into the residual add + RMSNorm -> bf16 that consumes it
// (laiath_esimd_fused_add_rms_norm_f32_bf16out, esimd_elementwise.cpp). Per element the conv is evaluated with the
// same IEEE operations in the same order (w = base + dyn; prod = w * h; acc = acc + prod; no contraction: the SYCL
// TUs build with -ffp-contract=off), then Pass 1 / reduce / Pass 2 are copied from the fused add-norm kernel
// (RMSN_T = 8 threads per row, EPT = 64), so `hidden` and `normed` are bit-identical to the 2-launch chain.
// ncols % 64 == 0 and group_size in {16, 32, 64} required (else < 0, caller keeps the chain).
extern "C" LAIATH_API int laiath_df2_conv_add_rms_norm_bf16out(
    float* hidden, const float* sub, const float* dyn, const float* base, const float* weight,
    unsigned short* normed, int nrows, int ncols, int group_size, int kernel_size, float eps)
{
    try {
        constexpr int T = 8;
        if (ncols % EPT != 0 || !(group_size == 16 || group_size == 32 || group_size == 64)) return -4;
        if (kernel_size < 1 || kernel_size > 4 || nrows <= 0) return -4;
        const int n_full_chunks = ncols / EPT;
        const int groups = ncols / group_size;
        const int dyn_row_stride = 2 * kernel_size * groups;
        const int dyn_phase_off = 1 * kernel_size * groups;
        const int base_phase_off = 1 * kernel_size * ncols;
        auto& queue = get_queue();
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)nrows * T), sycl::range<1>(T)),
                [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;
                    constexpr int SLM_FLOATS = T + 1;
                    slm_init(SLM_FLOATS * (int)sizeof(float));
                    const int row = (int)it.get_group(0);
                    const int tid = (int)it.get_local_id(0);
                    float* row_hidden = hidden + (size_t)row * ncols;
                    unsigned short* row_normed = normed + (size_t)row * ncols;

                    float partial_sq = 0.0f;
                    for (int ci = tid; ci < n_full_chunks; ci += T) {
                        int c = ci * EPT;
                        simd<float, EPT> vh = block_load<float, EPT>(row_hidden + c);
                        simd<float, EPT> acc = 0.0f;
                        for (int o = 0; o < kernel_size; ++o) {
                            if (o > row) break;
                            simd<float, EPT> hv = block_load<float, EPT>(sub + (size_t)(row - o) * ncols + c);
                            simd<float, EPT> bw = block_load<float, EPT>(base + base_phase_off + o * ncols + c);
                            const float* drow = dyn + (size_t)row * dyn_row_stride + dyn_phase_off + o * groups;
                            simd<float, EPT> dv;
                            #pragma unroll
                            for (int j = 0; j < EPT; j += 16) {
                                // group of element c + j (group_size >= 16, so 16 lanes share one group)
                                dv.template select<16, 1>(j) = drow[(c + j) / group_size];
                            }
                            simd<float, EPT> w = bw + dv;
                            simd<float, EPT> prod = w * hv;
                            acc = acc + prod;
                        }
                        simd<float, EPT> s = vh + acc;
                        block_store<float, EPT>(row_hidden + c, s);
                        partial_sq += detail::sum<float, float, EPT>(s * s);
                    }
                    {
                        simd<float, 1> pv = partial_sq;
                        slm_block_store<float, 1>((uint32_t)(tid * sizeof(float)), pv);
                    }
                    barrier();
                    if (tid == 0) {
                        simd<float, T> parts = slm_block_load<float, T>(0);
                        float total = reduce<float>(parts, std::plus<>());
                        float rms_inv = 1.0f / sycl::sqrt(total / (float)ncols + eps);
                        simd<float, 1> rv = rms_inv;
                        slm_block_store<float, 1>((uint32_t)(T * sizeof(float)), rv);
                    }
                    barrier();
                    float rms_inv;
                    {
                        simd<float, 1> rv = slm_block_load<float, 1>((uint32_t)(T * sizeof(float)));
                        rms_inv = rv[0];
                    }
                    for (int ci = tid; ci < n_full_chunks; ci += T) {
                        int c = ci * EPT;
                        simd<float, EPT> s = block_load<float, EPT>(row_hidden + c);
                        simd<float, EPT> w = block_load<float, EPT>(weight + c);
                        simd<float, EPT> v = s * rms_inv * w;
                        simd<uint32_t, EPT> bits = v.template bit_cast_view<uint32_t>();
                        simd<uint32_t, EPT> bias = ((bits >> 16) & uint32_t(1)) + uint32_t(0x7FFFu);
                        simd<uint32_t, EPT> rounded = (bits + bias) >> 16;
                        simd<uint16_t, EPT> out = rounded.template bit_cast_view<uint16_t>().template select<EPT, 2>(0);
                        block_store<uint16_t, EPT>(row_normed + c, out);
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] df2_conv_add_rms_norm_bf16out error: %s\n", e.what());
        return -1;
    } catch (...) {
        return -3;
    }
}

// q4m_dec G3 (LAIATH_G3_NORM_MT, draft only): RMSNorm with RMSN_T = 8 threads per row (structure copied from
// laiath_esimd_fused_add_rms_norm_f32_bf16out without the residual add). The drafter's two single-thread-per-row
// norms (ingest hidden_norm, layer-0 input_norm) took ~19 us each for <= 16 rows x 2048 (one serial load/sum chain
// per row); this one takes ~3 us and also writes the bf16 copy (replaces the separate f32->bf16 launch).
// out_f32 may alias x (each thread reads its chunks in pass 2 before writing them); out_f32 / out_bf16 nullable.
// Not bit-identical to laiath_esimd_rms_norm (8 partial sums + tree instead of one serial sum) -> draft-only use;
// deterministic (fixed partition, fixed reduce order). ncols % 64 == 0 required (else -4, caller keeps the chain).
extern "C" LAIATH_API int laiath_df2_rms_norm_mt(
    const float* x, const float* w, float* out_f32, unsigned short* out_bf16,
    int nrows, int ncols, float eps)
{
    try {
        if (nrows <= 0) return 0;
        if (ncols <= 0 || (ncols % EPT) != 0) return -4;
        auto& queue = get_queue();
        constexpr int T = 8;
        const int nch = ncols / EPT;
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)nrows * T), sycl::range<1>(T)),
                [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;
                    slm_init((T + 1) * (int)sizeof(float));
                    const int row = (int)it.get_group(0);
                    const int tid = (int)it.get_local_id(0);
                    const float* rx = x + (size_t)row * ncols;
                    float partial = 0.0f;
                    for (int ci = tid; ci < nch; ci += T) {
                        simd<float, EPT> v = block_load<float, EPT>(rx + ci * EPT);
                        partial += detail::sum<float, float, EPT>(v * v);
                    }
                    { simd<float, 1> pv = partial; slm_block_store<float, 1>((uint32_t)(tid * sizeof(float)), pv); }
                    barrier();
                    if (tid == 0) {
                        simd<float, T> parts = slm_block_load<float, T>(0);
                        float total = reduce<float>(parts, std::plus<>());
                        simd<float, 1> rv = 1.0f / sycl::sqrt(total / (float)ncols + eps);
                        slm_block_store<float, 1>((uint32_t)(T * sizeof(float)), rv);
                    }
                    barrier();
                    const float rinv = slm_block_load<float, 1>((uint32_t)(T * sizeof(float)))[0];
                    for (int ci = tid; ci < nch; ci += T) {
                        const int c = ci * EPT;
                        simd<float, EPT> v = block_load<float, EPT>(rx + c);
                        simd<float, EPT> wv = block_load<float, EPT>(w + c);
                        simd<float, EPT> y = v * rinv * wv;
                        if (out_f32) block_store<float, EPT>(out_f32 + (size_t)row * ncols + c, y);
                        if (out_bf16) {
                            simd<uint32_t, EPT> b = y.template bit_cast_view<uint32_t>();
                            simd<uint32_t, EPT> r = (b + (0x7FFFu + ((b >> 16) & 1u))) >> 16;
                            block_store<uint16_t, EPT>(out_bf16 + (size_t)row * ncols + c, convert<uint16_t>(r));
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] df2_rms_norm_mt error: %s\n", e.what());
        return -1;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] df2_rms_norm_mt unknown exception\n");
        return -3;
    }
}

// q4m_dec G3 (LAIATH_G3_CONV_DYN, draft only): GroupedDynamicCausalConv "prepare" with its dynamic-kernel projection
// fused in. Replaces two launches per conv site (oneDNN matmul dyn = h @ conv_proj^T, ~7 us, then
// dflash2_grouped_dyn_conv<bf16> phase 0, ~2.9 us) by one launch: one work-group per channel group g, one sub-group
// (16 lanes) per dyn column (phase, o) of that group computing the q_len dot products (lanes split hidden, per-lane
// sequential sums, then a sub-group reduce: fixed order -> deterministic), all 2*K columns written to dyn (the
// "finish" launch later reads phase 1), then the phase-0 conv of the group's channels from SLM, with the same
// per-element expression / contract(off) / RNE as dflash2_grouped_dyn_conv_launch<true>. Only the dyn values differ
// from the oneDNN matmul (summation order), so this is draft-only. Requires 2*K == 4 sub-groups, q_len <= 16,
// hidden % 128 == 0 (else -4, caller keeps the two-launch path).
extern "C" LAIATH_API int laiath_df2_conv_dyn_prepare(
    const unsigned short* h_bf16, const unsigned short* conv_proj, float* dyn, const float* base,
    unsigned short* out_bf16, int q_len, int hidden, int group_size, int kernel_size)
{
    try {
        constexpr int SG = 16, MAXR = 16;
        if (kernel_size != 2 || q_len <= 0 || q_len > MAXR || hidden % (SG * 8) != 0 || hidden % group_size != 0) return -4;
        const int groups = hidden / group_size;
        const int K = kernel_size;
        const int ncol = 2 * K;            // dyn columns per group (phase, o)
        const int dyn_w = 2 * K * groups;  // dyn row stride
        auto& queue = get_queue();
        queue.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sd(sycl::range<1>(4 * MAXR), h);
            h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)groups * 4 * SG), sycl::range<1>(4 * SG)),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    const int g = (int)it.get_group(0);
                    const int lid = (int)it.get_local_id(0);
                    const int sgi = lid / SG, lane = lid % SG;
                    auto sg = it.get_sub_group();
                    // column j = sgi -> (phase = j / K, o = j % K); dyn index phase*K*groups + o*groups + g
                    const int ph = sgi / K, o = sgi % K;
                    const int col = ph * K * groups + o * groups + g;
                    const unsigned short* wrow = conv_proj + (size_t)col * hidden;
                    float acc[MAXR];
                    #pragma unroll
                    for (int t = 0; t < MAXR; ++t) acc[t] = 0.0f;
                    for (int k0 = lane * 8; k0 < hidden; k0 += SG * 8) {
                        sycl::vec<unsigned short, 8> wv = *reinterpret_cast<const sycl::vec<unsigned short, 8>*>(wrow + k0);
                        float wf[8];
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) wf[e] = sycl::bit_cast<float>((unsigned int)wv[e] << 16);
                        #pragma unroll
                        for (int t = 0; t < MAXR; ++t) {
                            if (t < q_len) {
                                sycl::vec<unsigned short, 8> hv = *reinterpret_cast<const sycl::vec<unsigned short, 8>*>(h_bf16 + (size_t)t * hidden + k0);
                                float s = acc[t];
                                #pragma unroll
                                for (int e = 0; e < 8; ++e) s += wf[e] * sycl::bit_cast<float>((unsigned int)hv[e] << 16);
                                acc[t] = s;
                            }
                        }
                    }
                    #pragma unroll
                    for (int t = 0; t < MAXR; ++t) {
                        if (t < q_len) {
                            const float v = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
                            if (lane == 0) { dyn[(size_t)t * dyn_w + col] = v; sd[sgi * MAXR + t] = v; }
                        }
                    }
                    sycl::group_barrier(it.get_group());
                    // phase-0 conv of this group's channels: == dflash2_grouped_dyn_conv_launch<true> (phase 0)
                    for (int i = lid; i < q_len * group_size; i += 4 * SG) {
#pragma clang fp contract(off)
                        const int t = i / group_size;
                        const int c = g * group_size + (i % group_size);
                        float a = 0.0f;
                        for (int oo = 0; oo < K; ++oo) {
                            if (oo > t) break;
                            const float hvv = sycl::bit_cast<float>((unsigned int)h_bf16[(size_t)(t - oo) * hidden + c] << 16);
                            const float w = base[oo * hidden + c] + sd[(0 * K + oo) * MAXR + t];
                            const float prod = w * hvv;
                            a = a + prod;
                        }
                        const unsigned int bits = sycl::bit_cast<unsigned int>(a);
                        out_bf16[(size_t)t * hidden + c] = (unsigned short)((bits + (0x7FFFu + ((bits >> 16) & 1u))) >> 16);
                    }
                });
        });
        (void)ncol;
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] df2_conv_dyn_prepare error: %s\n", e.what());
        return -1;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] df2_conv_dyn_prepare unknown exception\n");
        return -3;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// q4m_dec G4 (LAIATH_G4_INGEST_BATCH, 12-23): the drafter's ctx ingest ran, per draft layer, k_norm (ESIMD rms_norm)
// + rope_tr (k/v cache stores) = 2 x 5 launches of a few KB each. These two kernels do all layers in one launch each,
// with the per-row / per-element code of laiath_df2_rms_norm2 / laiath_df2_rope_tr unchanged -> bit-identical.
// ---------------------------------------------------------------------------------------------------------------
namespace { constexpr int G4_MAXR = 8; }
struct LaiathDf2NormRegions { float* x[G4_MAXR]; const float* w[G4_MAXR]; int rows[G4_MAXR]; int n; };

// In-place rms_norm of n regions (region i: rows[i] rows of ncols at x[i], weight w[i]); per row == rms_norm2.
extern "C" LAIATH_API int laiath_df2_rms_norm_multi(const LaiathDf2NormRegions* regs, int ncols, float eps)
{
    try {
        if (regs == nullptr || regs->n <= 0 || regs->n > G4_MAXR || ncols <= 0) return -4;
        LaiathDf2NormRegions R = *regs;
        int start[G4_MAXR + 1];
        start[0] = 0;
        for (int i = 0; i < R.n; ++i) { if (R.rows[i] < 0) return -4; start[i + 1] = start[i] + R.rows[i]; }
        const int total = start[R.n];
        if (total == 0) return 0;
        int st[G4_MAXR];
        for (int i = 0; i < G4_MAXR; ++i) st[i] = i < R.n ? start[i] : total;
        struct S { int st[G4_MAXR]; } ss;
        for (int i = 0; i < G4_MAXR; ++i) ss.st[i] = st[i];
        auto& queue = get_queue();
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<1>(total),
                [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
                    using namespace sycl::ext::intel::esimd;
                    int row = (int)idx[0];
                    float* x = R.x[0];
                    const float* weight = R.w[0];
                    int r0 = 0;
#pragma unroll
                    for (int i = 1; i < G4_MAXR; ++i)
                        if (i < R.n && row >= ss.st[i]) { x = R.x[i]; weight = R.w[i]; r0 = ss.st[i]; }
                    row -= r0;
                    const float* row_x = x + row * ncols;
                    float* row_dst = x + row * ncols;

                    float sq_sum = 0.0f;
                    for (int c = 0; c < ncols; c += EPT) {
                        int rem = ncols - c;
                        if (rem >= EPT) {
                            simd<float, EPT> v = block_load<float, EPT>(row_x + c);
                            sq_sum += detail::sum<float, float, EPT>(v * v);
                        } else {
                            for (int i = c; i < ncols; i++) sq_sum += row_x[i] * row_x[i];
                        }
                    }

                    float rms_inv = 1.0f / sycl::sqrt(sq_sum / (float)ncols + eps);

                    for (int c = 0; c < ncols; c += EPT) {
                        int rem = ncols - c;
                        if (rem >= EPT) {
                            simd<float, EPT> v = block_load<float, EPT>(row_x + c);
                            simd<float, EPT> w = block_load<float, EPT>(weight + c);
                            block_store<float, EPT>(row_dst + c, v * rms_inv * w);
                        } else {
                            for (int i = c; i < ncols; i++)
                                row_dst[i] = row_x[i] * rms_inv * weight[i];
                        }
                    }
                });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] df2_rms_norm_multi error: %s\n", e.what());
        return -1;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] df2_rms_norm_multi unknown exception\n");
        return -3;
    }
}

// rope_tr (k rotated + v copied, bf16 thd->htd cache stores, one destination each) for nl layers in one launch:
// layer l reads k[l] / v[l] [T, hk, D] f32 and writes k_dst[l] / v_dst[l] (head stride s0). Per element ==
// laiath_df2_rope_tr with hq = 0, k_dst1 = v_dst1 = nullptr.
struct LaiathDf2RopeLayers { const float* k[G4_MAXR]; const float* v[G4_MAXR]; unsigned short* kd[G4_MAXR]; unsigned short* vd[G4_MAXR]; int n; };
extern "C" LAIATH_API int laiath_df2_rope_tr_multi(const LaiathDf2RopeLayers* lay, int hk, int T, int D, int n_rot, int s0,
                                        float theta_base, int pos_offset)
{
    try {
        if (lay == nullptr || lay->n <= 0 || lay->n > G4_MAXR) return -4;
        if (n_rot != D || (D & 1) != 0 || T <= 0 || hk <= 0) return -4;
        LaiathDf2RopeLayers L = *lay;
        for (int l = 0; l < L.n; ++l)
            if (!L.k[l] || !L.v[l] || !L.kd[l] || !L.vd[l]) return -5;
        const int half = D / 2;
        const int heads = 2 * hk;
        const int per = T * heads * half;
        const int total = per * L.n;
        constexpr int block = 256;
        const int grid = (total + block - 1) / block * block;
        auto& queue = get_queue();
        queue.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(grid, block), [=](sycl::nd_item<1> item) {
                const int gidx = (int)item.get_global_id(0);
                if (gidx >= total) return;
                const int l = gidx / per;
                const int idx = gidx % per;
                const float* k = L.k[0]; const float* v = L.v[0];
                unsigned short* k_dst0 = L.kd[0]; unsigned short* v_dst0 = L.vd[0];
#pragma unroll
                for (int i = 1; i < G4_MAXR; ++i)
                    if (i == l) { k = L.k[i]; v = L.v[i]; k_dst0 = L.kd[i]; v_dst0 = L.vd[i]; }
                const int t = idx / (heads * half);
                const int rem = idx % (heads * half);
                int hh = rem / half;
                const int i = rem % half;
                if (hh < hk) {
                    const int h = hh;
                    const int base = (t * hk + h) * D;
                    // == laiath_df2_rope_tr (== kernel_rope_neox_asymmetric)
                    const float pos = static_cast<float>(pos_offset + t);
                    const float freq = pos * sycl::pow(theta_base,
                        -2.0f * static_cast<float>(i) / static_cast<float>(n_rot));
                    const float cos_t = sycl::cos(freq);
                    const float sin_t = sycl::sin(freq);
                    const float x0 = k[base + i];
                    const float x1 = k[base + i + half];
                    const float y0 = x0 * cos_t - x1 * sin_t;
                    const float y1 = x0 * sin_t + x1 * cos_t;
                    const int o0 = h * s0 + t * D;
                    k_dst0[o0 + i] = df2_f32_to_bf16_bits(y0);
                    k_dst0[o0 + i + half] = df2_f32_to_bf16_bits(y1);
                } else {
                    const int h = hh - hk;
                    const int base = (t * hk + h) * D;
                    const int o0 = h * s0 + t * D;
                    v_dst0[o0 + i] = df2_f32_to_bf16_bits(v[base + i]);
                    v_dst0[o0 + i + half] = df2_f32_to_bf16_bits(v[base + i + half]);
                }
            });
        });
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH] df2_rope_tr_multi error: %s\n", e.what());
        return -1;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH] df2_rope_tr_multi unknown exception\n");
        return -3;
    }
}
