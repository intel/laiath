// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// moe_xetla_gguf_ult.cpp — Variant B for GGUF quants Q4_K/Q5_K/Q6_K/Q8_0.
// ─────────────────────────────────────────────────────────────────────────────
// XeTLA-style persistent INT-quant MoE GEMM. Each format has its own dequant
// specialization inside a single persistent kernel template. Same outer loop
// (cumsum + ballot + atomic work-stealing) as the Q4_0 variant.
//
// Inner tile: wg_tile_m=64, wg_tile_n=32, DPAS 16×8 fp16×fp16.
// K tile = 32 elements (matches GS=32). For each group we dequant 32
// K-elements × wg_tile_n rows into a fp16 w_tile, then issue 2 DPAS-K=16 steps
// with that pre-dequantized tile.
// ─────────────────────────────────────────────────────────────────────────────

#include "moe_common_gguf.h"

namespace xmx_ns = sycl::ext::intel::esimd::xmx;

template <typename T, int N, int S>
static inline esimd_ns::simd<T, N> inc_psum_impl(esimd_ns::simd<T, N> src) {
    if constexpr (S >= N) return src;
    else {
        esimd_ns::simd<T, N> dst = src;
        dst.template select<N - S, 1>(S) += src.template select<N - S, 1>(0);
        return inc_psum_impl<T, N, S * 2>(dst);
    }
}
template <typename T, int N>
static inline esimd_ns::simd<T, N> inc_psum(esimd_ns::simd<T, N> src) {
    return inc_psum_impl<T, N, 1>(src);
}

// ─── Per-format inner dequant (returns simd<fp16, wg_tile_n*32> per group) ──
//
// Inputs:
//   w_base_ptr: pointer to ql/qs base for this expert's tile (N rows × K bytes)
//   qh_base_ptr: qh for this expert's tile, or nullptr
//   scale_base : fp16 scale for all N rows and all groups (stride = nblocks fp16)
//   min_base   : fp16 min (nullptr for Q8_0)
//   wg_tile_n  : rows per tile
//   scl_byte_off: [wg_tile_n] byte offsets to scale for this row
//   blk        : group index along K
//
// Output: simd<fp16, wg_tile_n * 32> w_tile (row-major: 32 K-elems × wg_tile_n rows)

// ─── Persistent MoE GEMM template ───────────────────────────────────────────
template <QFmt FMT>
static sycl::event moe_xetla_gguf_gemm(
    sycl::queue& q,
    const fp16* a_ptr,
    const uint8_t* ql, const uint8_t* qh, const uint8_t* qs,
    const fp16* scale, const fp16* min_,
    fp16* c_ptr,
    const int* rows_for_exp, int* atomic_buf,
    int num_experts, int gemm_n, int gemm_k)
{
    constexpr int wg_tile_m = 64;
    constexpr int wg_tile_n = 32;
    constexpr int sg_tile_m = 16;
    constexpr int sg_tile_n = 8;
    constexpr int MS        = wg_tile_m / sg_tile_m;
    constexpr int NS        = wg_tile_n / sg_tile_n;
    constexpr int K_DPAS    = 16;
    constexpr int BS        = GROUP_SIZE;
    constexpr int PERSISTENT_GROUPS = 20 * 16;
    constexpr int LOAD_EXP  = 8;
    constexpr int ACC_SZ    = MS * NS * 128;

    const int gemm_n_pad = (gemm_n + wg_tile_n - 1) / wg_tile_n * wg_tile_n;
    constexpr uint32_t SLM_SIZE = 16;

    return q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::nd_range<1>(PERSISTENT_GROUPS, 1),
            [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            using namespace esimd_ns;
            slm_init<SLM_SIZE>();

            const int group_range = (int)item.get_group_range(0);
            int group_id = (int)item.get_group_linear_id();
            int group_m_id = (group_id * wg_tile_n) / gemm_n_pad;

            if (group_id == 0) {
                simd<int, 1> zero = 0;
                simd<uint32_t, 1> off0 = 0;
                atomic_update<atomic_op::store>(atomic_buf, off0, zero);
            }

            int pre_rows = 0, pre_tiles = 0;
            for (int i = 0; i < num_experts; i += LOAD_EXP) {
                simd<int, LOAD_EXP> rows = block_load<int, LOAD_EXP>(rows_for_exp + i);
                simd<int, LOAD_EXP> cs_rows  = inc_psum(rows);
                simd<int, LOAD_EXP> cs_tiles =
                    inc_psum((rows + (int)wg_tile_m - 1) / (int)wg_tile_m);
                cs_rows  += pre_rows;
                cs_tiles += pre_tiles;

                if (group_m_id >= cs_tiles[LOAD_EXP - 1]) {
                    pre_rows  = cs_rows [LOAD_EXP - 1];
                    pre_tiles = cs_tiles[LOAD_EXP - 1];
                    continue;
                }

                while (group_m_id < cs_tiles[LOAD_EXP - 1]) {
                    simd<uint32_t, LOAD_EXP> mask = group_m_id >= cs_tiles;
                    uint32_t load_start = sycl::ext::intel::esimd::cbit(
                        sycl::ext::intel::esimd::ballot(mask));
                    int eid = (int)load_start + i;
                    int expert_m_id, skip_m;
                    if (load_start == 0) {
                        expert_m_id = group_m_id - pre_tiles;
                        skip_m      = pre_rows;
                    } else {
                        expert_m_id = group_m_id - cs_tiles[load_start - 1];
                        skip_m      = cs_rows[load_start - 1];
                    }
                    int gemm_m = rows[load_start];

                    int start_x = (group_id * wg_tile_n) % gemm_n_pad;
                    int start_y = skip_m + expert_m_id * wg_tile_m;
                    int valid_m = std::min(wg_tile_m, gemm_m - expert_m_id * wg_tile_m);

                    const fp16*    a_base = a_ptr + (size_t)start_y * gemm_k;
                    fp16*          c_base = c_ptr + (size_t)start_y * gemm_n;
                    const int nblocks = gemm_k / BS;

                    // Base pointers for this expert's tile (start_x rows)
                    const uint8_t* ql_base = ql ? (ql + (size_t)eid * gemm_n * (gemm_k/2)
                                                        + (size_t)start_x * (gemm_k/2)) : nullptr;
                    const uint8_t* qh_base = nullptr;
                    if constexpr (FMT == QFmt::Q5K)
                        qh_base = qh + (size_t)eid * gemm_n * (gemm_k/8)
                                     + (size_t)start_x * (gemm_k/8);
                    else if constexpr (FMT == QFmt::Q6K)
                        qh_base = qh + (size_t)eid * gemm_n * (gemm_k/4)
                                     + (size_t)start_x * (gemm_k/4);
                    const uint8_t* qs_base = (FMT == QFmt::Q8_0)
                        ? (qs + (size_t)eid * gemm_n * gemm_k
                              + (size_t)start_x * gemm_k) : nullptr;
                    const fp16* s_base = scale + (size_t)eid * gemm_n * nblocks
                                              + (size_t)start_x * nblocks;
                    // Q6_K and Q8_0 are symmetric in GGML and have no min term.
                    const fp16* m_base = (FMT == QFmt::Q4K || FMT == QFmt::Q5K)
                        ? (min_ + (size_t)eid * gemm_n * nblocks
                                + (size_t)start_x * nblocks) : nullptr;

                    simd<uint32_t, wg_tile_m> in_off =
                        min(simd<uint32_t, wg_tile_m>(0u, 1u),
                            simd<uint32_t, wg_tile_m>((uint32_t)(valid_m - 1)))
                        * (uint32_t)(gemm_k * sizeof(fp16));
                    simd<uint32_t, wg_tile_n> scl_byte_off =
                        simd<uint32_t, wg_tile_n>(0u, 1u) *
                        (uint32_t)(nblocks * sizeof(fp16));

                    simd<float, ACC_SZ> acc(0.f);

                    for (int blk = 0; blk < nblocks; blk++) {
                        // Load per-row scale and min for this group
                        simd<fp16, wg_tile_n> scl = gather<fp16, wg_tile_n>(
                            s_base + blk, scl_byte_off);
                        simd<fp16, wg_tile_n> mn;
                        if constexpr (FMT == QFmt::Q4K || FMT == QFmt::Q5K)
                            mn = gather<fp16, wg_tile_n>(m_base + blk, scl_byte_off);

                        // ── Load + dequant 32 K-elems × wg_tile_n rows ──
                        // Produce fp16 per-row tile: w_tile[ns*128 + r*16 + k] for
                        // the two DPAS-K halves (k=0..15 for half=0, 16..31 for half=1).
                        //
                        // We build an ns-parallel tile: per ns (8 rows), we reconstruct
                        // 32 uval bytes per row (or 16 if Q4_K) and dequant to fp16.
                        // Pre-produce "uval0[32]" (K-elems 0..15) and "uval1[32]" for
                        // each row; we'll select via nibble-interleave.

                        // For simplicity we produce fp16 per group, per row via loops
                        // (register heavy but functional).
                        // A: 16 rows × 16 K-elems per DPAS step × MS=4 blocks
                        // B: wg_tile_n=32 rows, each has 32 K-elems per group.
                        simd<fp16, wg_tile_n * BS> deq_grp;   // 32 rows × 32 K-elems = 1024 halfs

                        if constexpr (FMT == QFmt::Q4K) {
                            // ql: 32 rows × 16 bytes per group, interleaved nibbles
                            const int x_byte = blk * (BS / 2);
                            auto raw = xesimd::lsc_load_2d<uint8_t, 16, 32, 1, false, false,
                                xesimd::cache_hint::cached, xesimd::cache_hint::cached>(
                                ql_base, (unsigned)(gemm_k/2 - 1), (unsigned)(wg_tile_n - 1),
                                (unsigned)(gemm_k/2 - 1), x_byte, 0);
                            // For each row r, deq[r, 2j]   = scl[r] * (raw[r,j] & 0xF) - min[r]
                            //                 deq[r, 2j+1] = scl[r] * (raw[r,j]>>4) - min[r]
                            #pragma unroll
                            for (int r = 0; r < wg_tile_n; r++) {
                                simd<uint8_t, BS/2> p =
                                    raw.template select<BS/2, 1>(r * (BS/2));
                                simd<fp16, BS/2> lo = p & (uint8_t)0x0F;
                                simd<fp16, BS/2> hi = (p >> 4) & (uint8_t)0x0F;
                                simd<fp16, BS> row;
                                row.template select<BS/2, 2>(0) = lo;
                                row.template select<BS/2, 2>(1) = hi;
                                fp16 sr = scl[r], mr = mn[r];
                                row = row * sr - mr;
                                deq_grp.template select<BS, 1>(r * BS) = row;
                            }
                        } else if constexpr (FMT == QFmt::Q5K) {
                            // ql (16 B/row) + qh with 1-bit planes pre-shuffled.
                            // Chunk layout for qh: per 512-element super-chunk, qh bytes
                            // are ordered (chunk_base, 8*g + p) where g = bitplane, p = pos.
                            // Each group of 32 elems is a subset of one super-chunk.
                            const int x_byte = blk * (BS / 2);
                            auto raw_ql = xesimd::lsc_load_2d<uint8_t, 16, 32, 1, false, false,
                                xesimd::cache_hint::cached, xesimd::cache_hint::cached>(
                                ql_base, (unsigned)(gemm_k/2 - 1), (unsigned)(wg_tile_n - 1),
                                (unsigned)(gemm_k/2 - 1), x_byte, 0);
                            // qh byte layout (pre-shuffled):
                            //   super-chunk c = (blk * 32) / 512 = blk / 16
                            //   offset within super-chunk: (blk % 16) * 32 / 8 = ... for each element c in [0,31], the bit is from qh[chunk_base + (c%64)], bit b = c/64
                            //   For a group of 32 elems starting at K-offset blk*32:
                            //     chunk_offset (within super-chunk) = (blk*32) % 512  → this is c_off
                            //     For element c in [0,31]: overall position = c_off + c;
                            //       b = (c_off + c)/64;  p = (c_off + c)%64
                            //     qh[byte] = qh_base[super_chunk_off + p]
                            //     bit = (qh[byte] >> b) & 1
                            //   Simpler: load 32 qh bytes and extract bits by element.
                            //   For now use scalar-ish loops inside SIMD rows.
                            const int c_off = (blk * BS) % 512;
                            const int super_off = (blk * BS) / 512 * 64;
                            #pragma unroll
                            for (int r = 0; r < wg_tile_n; r++) {
                                simd<uint8_t, BS/2> p =
                                    raw_ql.template select<BS/2, 1>(r * (BS/2));
                                simd<uint8_t, BS/2> lo = p & (uint8_t)0x0F;
                                simd<uint8_t, BS/2> hi = (p >> 4) & (uint8_t)0x0F;
                                simd<uint8_t, BS> uval;
                                uval.template select<BS/2, 2>(0) = lo;
                                uval.template select<BS/2, 2>(1) = hi;
                                // qh (64 bytes of super-chunk) via block_load
                                simd<uint8_t, 64> qh_row = block_load<uint8_t, 64>(
                                    qh_base + (size_t)r * (gemm_k/8) + super_off);
                                simd<uint8_t, BS> add5;
                                #pragma unroll
                                for (int c = 0; c < BS; c++) {
                                    int ovr = c_off + c;
                                    int b  = ovr / 64;
                                    int p2 = ovr % 64;
                                    add5[c] = ((qh_row[p2] >> b) & 1) << 4;
                                }
                                uval += add5;
                                simd<fp16, BS> row = uval;
                                fp16 sr = scl[r], mr = mn[r];
                                row = row * sr - mr;
                                deq_grp.template select<BS, 1>(r * BS) = row;
                            }
                        } else if constexpr (FMT == QFmt::Q6K) {
                            const int x_byte = blk * (BS / 2);
                            auto raw_ql = xesimd::lsc_load_2d<uint8_t, 16, 32, 1, false, false,
                                xesimd::cache_hint::cached, xesimd::cache_hint::cached>(
                                ql_base, (unsigned)(gemm_k/2 - 1), (unsigned)(wg_tile_n - 1),
                                (unsigned)(gemm_k/2 - 1), x_byte, 0);
                            // qh pre-shuffled for 2-bit fields: per 512-element super-chunk,
                            //   byte j holds 4 2-bit fields p=0..3 at positions (128p + j).
                            //   For element c in [0,31] at offset c_off in super-chunk:
                            //     pos within super-chunk = c_off + c
                            //     p = pos / 128, j = pos % 128
                            //     qh byte = qh_super[j]; 2-bit value = (byte >> (2p)) & 3
                            const int c_off = (blk * BS) % 512;
                            const int super_off = (blk * BS) / 512 * 128;
                            #pragma unroll
                            for (int r = 0; r < wg_tile_n; r++) {
                                simd<uint8_t, BS/2> p =
                                    raw_ql.template select<BS/2, 1>(r * (BS/2));
                                simd<uint8_t, BS/2> lo = p & (uint8_t)0x0F;
                                simd<uint8_t, BS/2> hi = (p >> 4) & (uint8_t)0x0F;
                                simd<uint8_t, BS> uval;
                                uval.template select<BS/2, 2>(0) = lo;
                                uval.template select<BS/2, 2>(1) = hi;
                                simd<uint8_t, 128> qh_row = block_load<uint8_t, 128>(
                                    qh_base + (size_t)r * (gemm_k/4) + super_off);
                                simd<uint8_t, BS> add6;
                                #pragma unroll
                                for (int c = 0; c < BS; c++) {
                                    int ovr = c_off + c;
                                    int p2 = ovr / 128;
                                    int j  = ovr % 128;
                                    add6[c] = (((qh_row[j] >> (2*p2)) & 3) << 4);
                                }
                                uval += add6;
                                // GGML Q6_K: q = uval - 32 ∈ [-32, 31],  w = scale * q  (no min)
                                auto uval_s8 = uval.template bit_cast_view<int8_t>();
                                simd<int8_t, BS> sq = uval_s8 - (int8_t)32;
                                simd<fp16, BS> row = sq;
                                fp16 sr = scl[r];
                                row = row * sr;
                                deq_grp.template select<BS, 1>(r * BS) = row;
                            }
                        } else {  // Q8_0
                            // qs: 32 rows × 32 bytes per group
                            const int x_byte = blk * BS;
                            auto raw = xesimd::lsc_load_2d<uint8_t, 32, 32, 1, false, false,
                                xesimd::cache_hint::cached, xesimd::cache_hint::cached>(
                                qs_base, (unsigned)(gemm_k - 1), (unsigned)(wg_tile_n - 1),
                                (unsigned)(gemm_k - 1), x_byte, 0);
                            #pragma unroll
                            for (int r = 0; r < wg_tile_n; r++) {
                                simd<int8_t, BS> raw_i8 =
                                    raw.template select<BS, 1>(r * BS)
                                       .template bit_cast_view<int8_t>();
                                simd<fp16, BS> row = raw_i8;
                                fp16 sr = scl[r];
                                row = row * sr;
                                deq_grp.template select<BS, 1>(r * BS) = row;
                            }
                        }

                        // ── DPAS: 2 halves of 16 K-elems each ──────────────
                        #pragma unroll
                        for (int half = 0; half < 2; half++) {
                            const uint32_t k_off =
                                (uint32_t)(blk * BS + half * K_DPAS) * (uint32_t)sizeof(fp16);
                            simd<fp16, MS * 256> b_tile;
                            #pragma unroll
                            for (int ms = 0; ms < MS; ms++) {
                                b_tile.template select<256, 1>(ms * 256).template bit_cast_view<uint32_t>() =
                                    xesimd::lsc_gather<uint32_t, 8,
                                        xesimd::lsc_data_size::u32,
                                        xesimd::cache_hint::cached,
                                        xesimd::cache_hint::cached,
                                        16, uint32_t>(
                                        reinterpret_cast<const uint32_t*>(a_base),
                                        in_off.template select<16, 1>(ms * 16).read() + k_off);
                            }
                            #pragma unroll
                            for (int ns = 0; ns < NS; ns++) {
                                // 8 rows from ns*8 .. ns*8+7, half selects K-elems
                                simd<fp16, 128> w_tile;
                                #pragma unroll
                                for (int r = 0; r < 8; r++) {
                                    w_tile.template select<16, 1>(r * 16) =
                                        deq_grp.template select<16, 1>(
                                            (ns * 8 + r) * BS + half * K_DPAS);
                                }
                                #pragma unroll
                                for (int ms = 0; ms < MS; ms++) {
                                    const int idx = ms * NS * 128 + ns * 128;
                                    simd<fp16, 256> bv = b_tile.template select<256, 1>(ms * 256);
                                    simd<float, 128> a = acc.template select<128, 1>(idx);
                                    a = xmx_ns::dpas<8, 8, float, float, fp16, fp16>(a, bv, w_tile);
                                    acc.template select<128, 1>(idx) = a;
                                }
                            }
                        }
                    }

                    #pragma unroll
                    for (int ms = 0; ms < MS; ms++) {
                        #pragma unroll
                        for (int m = 0; m < 16; m++) {
                            int tok_local = ms * 16 + m;
                            if (tok_local >= valid_m) break;
                            simd<float, wg_tile_n> row_f;
                            #pragma unroll
                            for (int ns = 0; ns < NS; ns++)
                                row_f.template select<8, 1>(ns * 8) =
                                    acc.template select<8, 16>(ms * NS * 128 + ns * 128 + m);
                            block_store<fp16, wg_tile_n>(
                                c_base + (size_t)tok_local * gemm_n + start_x,
                                convert<fp16>(row_f));
                        }
                    }

                    simd<int, 1>      one = 1;
                    simd<uint32_t, 1> z   = 0;
                    int old = atomic_update<atomic_op::add>(atomic_buf, z, one)[0];
                    group_id   = old + group_range;
                    group_m_id = (group_id * wg_tile_n) / gemm_n_pad;
                }
                pre_rows  = cs_rows [LOAD_EXP - 1];
                pre_tiles = cs_tiles[LOAD_EXP - 1];
            }
        });
    });
}

// ─── Runner (format-parameterized) ──────────────────────────────────────────
struct Runner {
    QFmt fmt;
    sycl::queue q;
    MoeData d{};
    int* atomic_gu = nullptr;
    int* atomic_dn = nullptr;
    int* rows_dev  = nullptr;
    std::vector<int> rows_host;

    explicit Runner(QFmt f, int M_max) : fmt(f) {
        q = sycl::queue(sycl::gpu_selector_v,
                        sycl::property_list{sycl::property::queue::in_order{}});
        printf("Device : %s\n",
               q.get_device().get_info<sycl::info::device::name>().c_str());
        alloc_all(q, d, M_max, fmt);
        atomic_gu = usm_dev<int>(q, 1);
        atomic_dn = usm_dev<int>(q, 1);
        rows_dev  = usm_dev<int>(q, NUM_EXPERTS);
    }
    ~Runner() {
        sycl::free(atomic_gu, q); sycl::free(atomic_dn, q); sycl::free(rows_dev, q);
        free_all(q, d);
    }

    void build_routing(int M) {
        std::vector<int> h_ids((size_t)M * TOPK);
        q.memcpy(h_ids.data(), d.topk_ids, h_ids.size() * sizeof(int)).wait();
        rows_host.assign(NUM_EXPERTS, 0);
        for (int v : h_ids) if (v >= 0 && v < NUM_EXPERTS) rows_host[v]++;
        std::vector<int> off(NUM_EXPERTS + 1, 0);
        for (int e = 0; e < NUM_EXPERTS; e++) off[e+1] = off[e] + rows_host[e];
        int total_seq = off[NUM_EXPERTS];
        std::vector<int> cursor(NUM_EXPERTS, 0);
        std::vector<int> etok(total_seq, 0);
        std::vector<int> s2t((size_t)M * TOPK, 0);
        for (int m = 0; m < M; m++)
            for (int k = 0; k < TOPK; k++) {
                int e = h_ids[(size_t)m * TOPK + k];
                int pos = off[e] + cursor[e]++;
                etok[pos] = m;
                s2t[(size_t)m * TOPK + k] = pos;
            }
        q.memcpy(d.expert_offsets, off.data(), off.size() * sizeof(int)).wait();
        q.memcpy(d.expert_tokens,  etok.data(), etok.size() * sizeof(int)).wait();
        q.memcpy(d.seq_to_token,   s2t.data(),  s2t.size() * sizeof(int)).wait();
        q.memcpy(rows_dev, rows_host.data(), NUM_EXPERTS * sizeof(int)).wait();
    }

    template <QFmt F>
    void run_gemm_gu() {
        q.memset(atomic_gu, 0, sizeof(int));
        moe_xetla_gguf_gemm<F>(q, d.expert_states,
            d.w13.ql, d.w13.qh, d.w13.qs, d.w13.scale, d.w13.min_,
            d.gate_buf, rows_dev, atomic_gu,
            NUM_EXPERTS, FUSED_IM, HIDDEN);
    }
    template <QFmt F>
    void run_gemm_dn() {
        q.memset(atomic_dn, 0, sizeof(int));
        moe_xetla_gguf_gemm<F>(q, d.intermediate,
            d.w2.ql, d.w2.qh, d.w2.qs, d.w2.scale, d.w2.min_,
            d.down_out, rows_dev, atomic_dn,
            NUM_EXPERTS, HIDDEN, INTERMEDIATE);
    }

    void dispatch_pipe() {
        switch (fmt) {
          case QFmt::Q4K: run_gemm_gu<QFmt::Q4K>();  break;
          case QFmt::Q5K: run_gemm_gu<QFmt::Q5K>();  break;
          case QFmt::Q6K: run_gemm_gu<QFmt::Q6K>();  break;
          case QFmt::Q8_0: run_gemm_gu<QFmt::Q8_0>(); break;
        }
    }
    void dispatch_down() {
        switch (fmt) {
          case QFmt::Q4K: run_gemm_dn<QFmt::Q4K>();  break;
          case QFmt::Q5K: run_gemm_dn<QFmt::Q5K>();  break;
          case QFmt::Q6K: run_gemm_dn<QFmt::Q6K>();  break;
          case QFmt::Q8_0: run_gemm_dn<QFmt::Q8_0>(); break;
        }
    }

    double run_pipe(int M) {
        d.M = M;
        init_random(q, d, fmt, M, 12345);
        run_topk(q, d, M).wait();
        build_routing(M);
        double t0 = now_us();
        run_scatter(q, d, M);
        dispatch_pipe();
        run_silu_mul(q, d, M);
        dispatch_down();
        run_gather(q, d, M);
        q.wait();
        return now_us() - t0;
    }

    StageTiming bench(int M, int iters) {
        run_pipe(M);
        StageTiming st; st.M = M; st.total_seq = M * TOPK;
        init_random(q, d, fmt, M, 12345);
        run_topk(q, d, M).wait();
        build_routing(M);
        auto timer = [&](auto fn, int n) {
            double sum = 0;
            for (int i = 0; i < n; i++) { double t = now_us(); fn(); q.wait(); sum += now_us() - t; }
            return sum / n;
        };
        st.topk_us = timer([&]{ run_topk(q, d, M); }, iters);
        st.scat_us = timer([&]{ run_scatter(q, d, M); }, iters);
        st.gu_us   = timer([&]{ dispatch_pipe(); }, iters);
        st.silu_us = timer([&]{ run_silu_mul(q, d, M); }, iters);
        st.dn_us   = timer([&]{ dispatch_down(); }, iters);
        st.gath_us = timer([&]{ run_gather(q, d, M); }, iters);

        double t0 = now_us();
        for (int i = 0; i < iters; i++) {
            run_scatter(q, d, M);
            dispatch_pipe();
            run_silu_mul(q, d, M);
            dispatch_down();
            run_gather(q, d, M);
        }
        q.wait();
        st.total_us = (now_us() - t0) / iters;
        return st;
    }
};

static bool check(Runner& r, int M) {
    init_random(r.q, r.d, r.fmt, M, 12345);
    HostSnap hs; snapshot(r.q, r.d, r.fmt, M, hs);
    r.run_pipe(M); r.q.wait();
    int tok = std::min(3, M - 1);
    std::vector<float> ref; cpu_moe_reference(hs, r.fmt, tok, ref);
    std::vector<fp16> gpu((size_t)HIDDEN);
    r.q.memcpy(gpu.data(), r.d.output + (size_t)tok * HIDDEN,
               HIDDEN * sizeof(fp16)).wait();
    double num=0, den=0, mx=0;
    for (int i = 0; i < HIDDEN; i++) {
        float g = (float)gpu[i], rv = ref[i];
        num += (g-rv)*(g-rv); den += rv*rv; mx = std::max(mx, (double)std::fabs(g-rv));
    }
    double rel = (den > 0) ? std::sqrt(num/den) : 0.0;
    printf("  [correctness %s] M=%d tok=%d  L2-rel=%.4f  max_abs=%.4f  %s\n",
           qfmt_name(r.fmt), M, tok, rel, mx, (rel < 0.15) ? "PASS" : "FAIL");
    return rel < 0.15;
}

int main(int argc, char** argv) {
    int iters = (argc > 1) ? std::atoi(argv[1]) : 100;
    bool do_check = !(argc > 2 && std::strcmp(argv[2], "--no-check") == 0);
    std::vector<int> Ms = {200, 500, 1024, 2048, 4096, 8192, 16384, 32768, 65536};
    int M_max = *std::max_element(Ms.begin(), Ms.end());

    QFmt fmts[] = { QFmt::Q4K, QFmt::Q5K, QFmt::Q6K, QFmt::Q8_0 };
    for (QFmt f : fmts) {
        printf("\n==============================================================\n");
        printf("  MoE ULT GGUF — variant B : XeTLA-style persistent (%s)\n", qfmt_name(f));
        printf("==============================================================\n");
        Runner r(f, M_max);
        if (do_check) { printf("\n[Correctness]\n"); check(r, 200); }
        printf("\n[Perf]\n");
        std::vector<StageTiming> all;
        for (int M : Ms) {
            StageTiming st = r.bench(M, iters);
            std::string lab = std::string("B ") + qfmt_name(f);
            print_row(lab.c_str(), st);
            all.push_back(st);
        }
        for (const auto& t : all) {
            double f_tot = 2.0*t.total_seq*HIDDEN*FUSED_IM + 2.0*t.total_seq*INTERMEDIATE*HIDDEN;
            printf("CSV,B_%s,%d,%.4f,%.3f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f\n",
                   qfmt_name(f), t.M, t.total_us/1000.0, f_tot/t.total_us/1e6,
                   t.topk_us, t.scat_us, t.conv_us, t.gu_us, t.silu_us, t.dn_us, t.gath_us);
        }
    }
    return 0;
}
