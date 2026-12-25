// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// moe_onednn_gguf_ult.cpp — Variant A for GGUF quants Q4_K/Q5_K/Q6_K/Q8_0.
// ─────────────────────────────────────────────────────────────────────────────
// oneDNN-only path (no ESIMD GGEMV, since 4 formats × GGEMV × up_gate+down
// would triple code size). Per-iteration flow:
//
//   topk → scatter → convert-per-active-expert (SIMD, format-specific) →
//   oneDNN gate_up (fp16 or u8 weights depending on format) → silu*mul →
//   oneDNN down → gather
//
// Per user directive:
//   Q4_K, Q5_K  : have scale+min; oneDNN can't model min → dequant to fp16 scratch
//                 → oneDNN fp16×fp16 matmul
//   Q6_K        : GGML Q6_K is symmetric (no min). Merge ql(4b)|qh(2b), subtract 32
//                 → signed int8 in [-32, 31] → oneDNN fp16×s8 with 32-group scale (EXACT)
//   Q8_0        : already s8+scale; skip convert; oneDNN fp16×s8 with 32-group scale
//
// Scratch sized to full active-expert-weight volume (per-iter converted).
// ─────────────────────────────────────────────────────────────────────────────

#include "moe_common_gguf.h"
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_sycl.hpp>
#include <unordered_map>

// ─── oneDNN primitive cache: supports fp16×fp16 and fp16×u8(scale) ────────
struct OneDNNEntry {
    std::unique_ptr<dnnl::matmul::primitive_desc> pd;
    std::unique_ptr<dnnl::matmul> prim;
    dnnl::memory mem_src, mem_wt, mem_sc, mem_dst;
    std::unordered_map<int, dnnl::memory> args;
    bool has_scale = false;
};

struct OneDNNShapeCache {
    int K=0, N=0, BS=0;
    QFmt fmt;
    dnnl::engine eng;
    std::unordered_map<int, std::unique_ptr<OneDNNEntry>> entries;

    void init(dnnl::engine e, QFmt f, int K_, int N_, int BS_) {
        eng = e; fmt = f; K = K_; N = N_; BS = BS_;
    }

    OneDNNEntry* get(int M) {
        auto it = entries.find(M);
        if (it != entries.end()) return it->second.get();

        auto e = std::make_unique<OneDNNEntry>();
        auto dt_f16 = dnnl::memory::data_type::f16;
        dnnl::memory::desc x_desc({M, K}, dt_f16, dnnl::memory::format_tag::ab);
        dnnl::memory::desc o_desc({M, N}, dt_f16, dnnl::memory::format_tag::ab);
        dnnl::primitive_attr attr;
        attr.set_fpmath_mode(dnnl::fpmath_mode::any, true);

        dnnl::memory::desc w_desc, s_desc;
        // Both Q6_K and Q8_0 are signed int8 with K-grouped fp16 scale.
        // Q6_K: q = (ql|qh<<4) − 32 ∈ [-32,31]; Q8_0: native s8.
        bool s8_path = (fmt == QFmt::Q6K || fmt == QFmt::Q8_0);
        if (s8_path) {
            auto wdt = dnnl::memory::data_type::s8;
            w_desc = dnnl::memory::desc({K, N}, wdt,
                                         dnnl::memory::format_tag::ba);
            s_desc = dnnl::memory::desc({K / BS, N}, dt_f16,
                                         dnnl::memory::format_tag::ab);
            attr.set_scales(DNNL_ARG_WEIGHTS, (1<<1)|(1<<0), {BS, 1}, dt_f16);
            e->has_scale = true;
        } else {
            // fp16 × fp16, weights already dequantized
            w_desc = dnnl::memory::desc({K, N}, dt_f16,
                                         dnnl::memory::format_tag::ba);
        }

        e->pd   = std::make_unique<dnnl::matmul::primitive_desc>(
                     eng, x_desc, w_desc, o_desc, attr);
        e->prim = std::make_unique<dnnl::matmul>(*e->pd);
        e->mem_src = dnnl::memory(e->pd->src_desc(),     eng, DNNL_MEMORY_NONE);
        e->mem_wt  = dnnl::memory(e->pd->weights_desc(), eng, DNNL_MEMORY_NONE);
        e->mem_dst = dnnl::memory(e->pd->dst_desc(),     eng, DNNL_MEMORY_NONE);
        e->args = {
            {DNNL_ARG_SRC, e->mem_src},
            {DNNL_ARG_WEIGHTS, e->mem_wt},
            {DNNL_ARG_DST, e->mem_dst},
        };
        if (e->has_scale) {
            e->mem_sc = dnnl::memory(s_desc, eng, DNNL_MEMORY_NONE);
            e->args[DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS] = e->mem_sc;
        }
        auto* p = e.get();
        entries[M] = std::move(e);
        return p;
    }

    void execute(dnnl::stream& s, int M, void* src, void* wt, void* sc, void* dst) {
        auto* e = get(M);
        e->mem_src.set_data_handle(src);
        e->mem_wt .set_data_handle(wt);
        e->mem_dst.set_data_handle(dst);
        if (e->has_scale) e->mem_sc.set_data_handle(sc);
        e->prim->execute(s, e->args);
    }
};

struct Runner {
    QFmt fmt;
    sycl::queue q;
    dnnl::engine eng;
    OneDNNShapeCache gu_cache, dn_cache;
    MoeData d{};

    explicit Runner(QFmt f, int M_max) : fmt(f) {
        q = sycl::queue(sycl::gpu_selector_v,
                        sycl::property_list{sycl::property::queue::in_order{}});
        printf("Device : %s\n",
               q.get_device().get_info<sycl::info::device::name>().c_str());
        alloc_all(q, d, M_max, fmt);
        eng = dnnl::sycl_interop::make_engine(q.get_device(), q.get_context());
        gu_cache.init(eng, fmt, HIDDEN, FUSED_IM, GROUP_SIZE);
        dn_cache.init(eng, fmt, INTERMEDIATE, HIDDEN, GROUP_SIZE);
    }
    ~Runner() { free_all(q, d); }

    // ONE launch per tensor (covering all E*R rows of w13 and w2).
    // Rationale: the previous per-expert loop submitted up to 2*NUM_EXPERTS
    // kernels per iteration (~512 launches) — each launch carries ~10 µs of
    // SYCL dispatch overhead on Windows, so the convert floor was ~5 ms just
    // from queueing, long before any DRAM movement. A single launch covering
    // all expert rows amortises the overhead over the full weight stream and
    // lets BMG DRAM saturate. Scratch is still sized to entire expert weights
    // per the user's spec.
    void convert_active_weights(const std::vector<int>& /*off*/) {
        const QWeight& w13 = d.w13;
        const QWeight& w2  = d.w2;
        const size_t w13_rows = (size_t)NUM_EXPERTS * w13.R;
        const size_t w2_rows  = (size_t)NUM_EXPERTS * w2.R;
        switch (fmt) {
          case QFmt::Q4K:
            convert_q4k_to_fp16(q, w13.ql, w13.scale, w13.min_,
                                w13.scratch_fp16, w13_rows, w13.K);
            convert_q4k_to_fp16(q, w2.ql,  w2.scale,  w2.min_,
                                w2.scratch_fp16,  w2_rows,  w2.K);
            break;
          case QFmt::Q5K:
            convert_q5k_to_fp16(q, w13.ql, w13.qh, w13.scale, w13.min_,
                                w13.scratch_fp16, w13_rows, w13.K);
            convert_q5k_to_fp16(q, w2.ql,  w2.qh,  w2.scale,  w2.min_,
                                w2.scratch_fp16,  w2_rows,  w2.K);
            break;
          case QFmt::Q6K:
            convert_q6k_to_u8(q, w13.ql, w13.qh,
                              w13.scratch_u8, w13_rows, w13.K);
            convert_q6k_to_u8(q, w2.ql,  w2.qh,
                              w2.scratch_u8,  w2_rows,  w2.K);
            break;
          case QFmt::Q8_0:
            /* no convert — oneDNN reads native qs */
            break;
        }
    }

    // Dispatch oneDNN for all active experts (nt > 0). The weight buffer is
    // the converted scratch for Q4K/Q5K (fp16), scratch_u8 (stores s8 bytes)
    // for Q6K, or native qs for Q8_0. oneDNN expects weights packed [K,N]
    // with format tag "ba";
    // for our [E,R,K] layout (rows = output, K = reduction) we need to pass
    // the expert's row base with "ba" meaning K stride = 1, R stride = K.
    // For the scratch_fp16 layout that matches above (contiguous K per row).
    void run_gu(const std::vector<int>& off, dnnl::stream& s) {
        for (int e = 0; e < NUM_EXPERTS; e++) {
            int t0 = off[e], nt = off[e+1] - t0;
            if (nt <= 0) continue;
            const fp16* x_ptr = d.expert_states + (size_t)t0 * HIDDEN;
            fp16*       gb    = d.gate_buf      + (size_t)t0 * FUSED_IM;
            void* wptr  = nullptr;
            void* scptr = nullptr;
            switch (fmt) {
              case QFmt::Q4K: case QFmt::Q5K:
                wptr = (void*)(d.w13.scratch_fp16 + (size_t)e * FUSED_IM * HIDDEN);
                break;
              case QFmt::Q6K:
                wptr  = (void*)(d.w13.scratch_u8 + (size_t)e * FUSED_IM * HIDDEN);
                scptr = (void*)(d.w13.scale_t + (size_t)e * K_BLOCKS * FUSED_IM);
                break;
              case QFmt::Q8_0:
                wptr  = (void*)(d.w13.qs + (size_t)e * FUSED_IM * HIDDEN);
                scptr = (void*)(d.w13.scale_t + (size_t)e * K_BLOCKS * FUSED_IM);
                break;
            }
            gu_cache.execute(s, nt, (void*)x_ptr, wptr, scptr, (void*)gb);
        }
    }
    void run_dn(const std::vector<int>& off, dnnl::stream& s) {
        for (int e = 0; e < NUM_EXPERTS; e++) {
            int t0 = off[e], nt = off[e+1] - t0;
            if (nt <= 0) continue;
            fp16* in_ptr = d.intermediate + (size_t)t0 * INTERMEDIATE;
            fp16* op     = d.down_out     + (size_t)t0 * HIDDEN;
            void* wptr  = nullptr;
            void* scptr = nullptr;
            switch (fmt) {
              case QFmt::Q4K: case QFmt::Q5K:
                wptr = (void*)(d.w2.scratch_fp16 + (size_t)e * HIDDEN * INTERMEDIATE);
                break;
              case QFmt::Q6K:
                wptr  = (void*)(d.w2.scratch_u8 + (size_t)e * HIDDEN * INTERMEDIATE);
                scptr = (void*)(d.w2.scale_t + (size_t)e * N_BLOCKS * HIDDEN);
                break;
              case QFmt::Q8_0:
                wptr  = (void*)(d.w2.qs + (size_t)e * HIDDEN * INTERMEDIATE);
                scptr = (void*)(d.w2.scale_t + (size_t)e * N_BLOCKS * HIDDEN);
                break;
            }
            dn_cache.execute(s, nt, (void*)in_ptr, wptr, scptr, (void*)op);
        }
    }

    double run_pipe(int M) {
        d.M = M;
        init_random(q, d, fmt, M, 12345);
        run_topk(q, d, M).wait();
        build_routing_host(q, d, M);
        std::vector<int> off(NUM_EXPERTS + 1);
        q.memcpy(off.data(), d.expert_offsets, off.size() * sizeof(int)).wait();
        dnnl::stream s = dnnl::sycl_interop::make_stream(eng, q);

        double t0 = now_us();
        run_scatter(q, d, M);
        convert_active_weights(off);
        run_gu(off, s);
        run_silu_mul(q, d, M);
        run_dn(off, s);
        run_gather(q, d, M);
        q.wait();
        return now_us() - t0;
    }

    StageTiming bench(int M, int iters) {
        run_pipe(M);
        StageTiming st; st.M = M; st.total_seq = M * TOPK;
        init_random(q, d, fmt, M, 12345);
        run_topk(q, d, M).wait();
        build_routing_host(q, d, M);
        std::vector<int> off(NUM_EXPERTS + 1);
        q.memcpy(off.data(), d.expert_offsets, off.size() * sizeof(int)).wait();
        dnnl::stream s = dnnl::sycl_interop::make_stream(eng, q);

        auto timer = [&](auto fn, int n) {
            double sum = 0;
            for (int i = 0; i < n; i++) { double t = now_us(); fn(); q.wait(); sum += now_us() - t; }
            return sum / n;
        };
        st.topk_us = timer([&]{ run_topk(q, d, M); }, iters);
        st.scat_us = timer([&]{ run_scatter(q, d, M); }, iters);
        st.conv_us = timer([&]{ convert_active_weights(off); }, iters);
        st.gu_us   = timer([&]{ run_gu(off, s); }, iters);
        st.silu_us = timer([&]{ run_silu_mul(q, d, M); }, iters);
        st.dn_us   = timer([&]{ run_dn(off, s); }, iters);
        st.gath_us = timer([&]{ run_gather(q, d, M); }, iters);

        double t0 = now_us();
        for (int i = 0; i < iters; i++) {
            run_scatter(q, d, M);
            convert_active_weights(off);
            run_gu(off, s);
            run_silu_mul(q, d, M);
            run_dn(off, s);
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
    // Q6_K is EXACT (signed int8 with the −32 bias) — same threshold as others.
    double thresh = 0.15;
    printf("  [correctness %s] M=%d tok=%d  L2-rel=%.4f  max_abs=%.4f  %s\n",
           qfmt_name(r.fmt), M, tok, rel, mx, (rel < thresh) ? "PASS" : "FAIL");
    return rel < thresh;
}

int main(int argc, char** argv) {
    int iters = (argc > 1) ? std::atoi(argv[1]) : 100;
    bool do_check = !(argc > 2 && std::strcmp(argv[2], "--no-check") == 0);
    std::vector<int> Ms = {200, 500, 1024, 2048, 4096, 8192, 16384, 32768, 65536};
    int M_max = *std::max_element(Ms.begin(), Ms.end());

    QFmt fmts[] = { QFmt::Q4K, QFmt::Q5K, QFmt::Q6K, QFmt::Q8_0 };
    for (QFmt f : fmts) {
        printf("\n==============================================================\n");
        printf("  MoE ULT GGUF — variant A : oneDNN + convert (%s)\n", qfmt_name(f));
        printf("==============================================================\n");
        Runner r(f, M_max);
        if (do_check) { printf("\n[Correctness]\n"); check(r, 200); }
        printf("\n[Perf]\n");
        std::vector<StageTiming> all;
        for (int M : Ms) {
            StageTiming st = r.bench(M, iters);
            std::string lab = std::string("A ") + qfmt_name(f);
            print_row(lab.c_str(), st);
            all.push_back(st);
        }
        for (const auto& t : all) {
            double f_tot = 2.0*t.total_seq*HIDDEN*FUSED_IM + 2.0*t.total_seq*INTERMEDIATE*HIDDEN;
            printf("CSV,A_%s,%d,%.4f,%.3f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f\n",
                   qfmt_name(f), t.M, t.total_us/1000.0, f_tot/t.total_us/1e6,
                   t.topk_us, t.scat_us, t.conv_us, t.gu_us, t.silu_us, t.dn_us, t.gath_us);
        }
    }
    return 0;
}
