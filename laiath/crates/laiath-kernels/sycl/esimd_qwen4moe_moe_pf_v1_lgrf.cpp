// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// qwen4moe MoE prefill v1 kernels (12-08 MoE round) for the LGRF DLL: x prep, gate/up (Q4_K, Q5_K, IQ4_XS), down
// (Q5_K, Q6_K) and the sorted-position combine of esimd_qwen4moe_moe_pf_v1.hpp, behind one entry point the three
// routed-MoE prefill TUs of the main DLL resolve with dlsym (after their router / top-k / placement launches, on the
// same in-order queue). This TU is in the LGRF DLL because its spir64 (JIT) image is linked from the TU objects
// directly, so the B70 JIT honours the kernels' grf_size<256> property; in the main DLL's -fsycl-link image it is
// dropped and the 256-GRF kernels spill (measured: Q4_K gate/up 7.2 ms instead of 1.1 ms per call).
#include <sycl/sycl.hpp>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include "esimd_qwen4moe_moe_pf_v1.hpp"
#include "esimd_qwen4moe_moe_dn_v2.hpp"

#if defined(_WIN32)
  #define LAIATH_LGRF_API __declspec(dllexport)
#else
  #define LAIATH_LGRF_API __attribute__((visibility("default")))
#endif

extern "C" __declspec(dllimport) void* laiath_get_active_queue_ptr(void);

static sycl::queue& pfv1_get_queue() {
    // No local device selection: the queue comes only from laiath_gpu_init
    // (device_selection_guard_test); a null queue is fatal, as in
    // sdp_hd128_bf16_causal_lgrf.cpp get_queue().
    void* ptr = laiath_get_active_queue_ptr();
    if (!ptr) {
        std::fprintf(stderr, "[LAIATH-LGRF-PFV1] FATAL: main DLL active queue is null "
                             "(laiath_gpu_init not called)\n");
        std::abort();
    }
    return *reinterpret_cast<sycl::queue*>(ptr);
}

// fmt 0: Q4_K gate/up (gp/up = d, dmin, scales, -, qs) + Q5_K down (dp = d, dmin, scales, qh, qs)
// fmt 1: IQ4_XS gate/up (gp[0] / up[0] = raw AOS) + Q5_K down
// fmt 2: Q5_K gate/up (d, dmin, scales, qh, qs) + Q6_K down (dp = ql, qh, scales, d)
// xs3 (fmt 0, 2): 512 B per row scratch for the min-term operand; the rest as in the calling TU's layout.
// LAIATH_MOE_GU_OPT=0 restores the plain v1 gate/up kernels (moe2 round A/B switch; default 1 = tuned variants:
// Q4_K OPT 26 = split-barrier triple-buffered x + per-block d/dmin loads + qs register prefetch, Q5_K OPT 2, IQ4 OPT 3).
static int pfv1_gu_opt() {
    static const int v = [] { const char* e = std::getenv("LAIATH_MOE_GU_OPT"); return e ? std::atoi(e) : 1; }();
    return v;
}

// LAIATH_MOE_DN_V2=1 opts in to the fused deterministic down + combine of esimd_qwen4moe_moe_dn_v2.hpp (moedn round:
// per (token, 32-col chunk) arrival counters in the (then unused) down region, zeroed by the x prep kernel; sum order =
// ascending expert, so the output differs from v1 combine in the last bits). Default 0 = v1 down + separate combine.
// The fused kernel makes work-groups spin on each other's counters; on B70 with MTP K=2 at 32K it hung the GPU
// (xe "Schedule disable failed guc_id=0", job timeout on the app queue too) in most runs, v1 never did. Gain was
// ~4 ms per 4K prefill, so it stays off until the hang is understood.
static int pfv1_dn_v2() {
    static const int v = [] { const char* e = std::getenv("LAIATH_MOE_DN_V2"); return e ? std::atoi(e) : 0; }();
    return v;
}

extern "C" LAIATH_LGRF_API int laiath_qwen4moe_moe_pf_v1_lgrf(
    int fmt, const float* x, const void* const* gp, const void* const* up, const void* const* dp, float* out,
    uint16_t* xb, uint32_t* xs3, float* xinv, const int* tiles, const int* list, const int* meta, uint16_t* act,
    float* asum, float* down, const int* pos, const float* wgt, int m, int maxt) {
    using namespace q4m_pfv1;
    try {
        sycl::queue& q = pfv1_get_queue();
        const bool dnv2 = pfv1_dn_v2() != 0;
        // dn v2 arrival counters [m][64] + ticket word: in the down region (unused in this mode), zeroed by the x prep
        uint32_t* cz = dnv2 ? (uint32_t*)down : nullptr;
        if (fmt == 0 || fmt == 2) {
            const KPlanes G{(const uint16_t*)gp[0], (const uint16_t*)gp[1], (const uint8_t*)gp[2], (const uint8_t*)gp[3],
                            (const uint8_t*)gp[4]};
            const KPlanes U{(const uint16_t*)up[0], (const uint16_t*)up[1], (const uint8_t*)up[2], (const uint8_t*)up[3],
                            (const uint8_t*)up[4]};
            launch_xprep_v1(q, x, xb, xs3, xinv, m, cz);
            if (fmt == 0) {
                if (pfv1_gu_opt()) launch_gate_up_kq_v1<false, false, 26>(q, G, U, xb, xs3, xinv, tiles, list, meta, act, asum, maxt);
                else launch_gate_up_kq_v1<false>(q, G, U, xb, xs3, xinv, tiles, list, meta, act, asum, maxt);
                if (dnv2) {
                    launch_down_q5k_dnv2<false>(q, (const uint16_t*)dp[0], (const uint16_t*)dp[1], (const uint8_t*)dp[2],
                                                (const uint8_t*)dp[3], (const uint8_t*)dp[4], act, asum, tiles, meta, list,
                                                pos, wgt, out, (uint32_t*)down, 1, maxt, m * 64);
                } else
                    launch_down_q5k_v1<false>(q, (const uint16_t*)dp[0], (const uint16_t*)dp[1], (const uint8_t*)dp[2],
                                              (const uint8_t*)dp[3], (const uint8_t*)dp[4], act, asum, tiles, meta, down, maxt);
            } else {
                if (pfv1_gu_opt()) launch_gate_up_kq_v1<true, true, 2>(q, G, U, xb, xs3, xinv, tiles, list, meta, act, asum, maxt);
                else launch_gate_up_kq_v1<true, true>(q, G, U, xb, xs3, xinv, tiles, list, meta, act, asum, maxt);
                if (dnv2) {
                    launch_down_q6k_dnv2(q, (const uint8_t*)dp[0], (const uint8_t*)dp[1], (const int8_t*)dp[2],
                                         (const uint16_t*)dp[3], act, asum, tiles, meta, list, pos, wgt, out,
                                         (uint32_t*)down, 1, maxt, m * 64);
                } else
                    launch_down_q6k_v1(q, (const uint8_t*)dp[0], (const uint8_t*)dp[1], (const int8_t*)dp[2],
                                       (const uint16_t*)dp[3], act, asum, tiles, meta, down, maxt);
            }
        } else if (fmt == 1) {
            launch_xprep_iq4_v1(q, x, xb, xinv, m, cz);
            if (pfv1_gu_opt())
                launch_gate_up_iq4_v1_t<3>(q, (const uint8_t*)gp[0], (const uint8_t*)up[0], xb, xinv, tiles, list, meta,
                                           act, asum, maxt);
            else
                launch_gate_up_iq4_v1(q, (const uint8_t*)gp[0], (const uint8_t*)up[0], xb, xinv, tiles, list, meta, act,
                                      asum, maxt);
            if (dnv2) {
                launch_down_q5k_dnv2<false>(q, (const uint16_t*)dp[0], (const uint16_t*)dp[1], (const uint8_t*)dp[2],
                                            (const uint8_t*)dp[3], (const uint8_t*)dp[4], act, asum, tiles, meta, list, pos,
                                            wgt, out, (uint32_t*)down, 1, maxt, m * 64);
            } else
                launch_down_q5k_v1<false>(q, (const uint16_t*)dp[0], (const uint16_t*)dp[1], (const uint8_t*)dp[2],
                                          (const uint8_t*)dp[3], (const uint8_t*)dp[4], act, asum, tiles, meta, down, maxt);
        } else {
            return -4;
        }
        if (!dnv2) launch_combine_v1(q, down, pos, wgt, out, m);
        return 0;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF] qwen4moe moe pf v1 error: %s\n", e.what()); return -1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[LAIATH-LGRF] qwen4moe moe pf v1 error: %s\n", e.what()); return -2;
    } catch (...) {
        std::fprintf(stderr, "[LAIATH-LGRF] qwen4moe moe pf v1 unknown foreign exception\n"); return -3;
    }
}
