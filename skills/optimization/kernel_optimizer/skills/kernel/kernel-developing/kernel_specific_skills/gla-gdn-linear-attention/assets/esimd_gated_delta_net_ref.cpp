// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#define HEAD_DIM  128
template<typename XVE_TYPE, typename IN_OUT_DTYPE, bool use_qk_l2norm, int threads, int PRE_FETCH_DPT=0, int PRE_FETCH_CNT=1>
void esimd_gated_delta_rule_kernel(
  uint8_t*  query,
  uint8_t*  key,
  uint8_t*  value,
  uint8_t*  g,
  uint8_t*  beta,
  uint8_t*  initial_state,
  uint8_t*  output,
  int64_t   n_heads,
  int64_t   n_head_dim,
  int64_t   seq_len,
  int64_t   batch_num,
  float     attn_scale,
  float     eps,
  sycl::queue& dpcpp_queue
)
{
    // assume n_head_dim == 128
    if (n_head_dim != 128)
    {
      printf("---------- [gated_delta_rule] only support n_head_dim == 128 ----------\n");
      return;
    }
    constexpr int v_head_dim_per_t = 128 / threads; // 4

    sycl::range<3> global_size(batch_num, n_heads, threads);
    sycl::range<3> local_size(1, 1, threads);

    // printf("threads = %d, n_heads = %d\n", threads, n_heads);

    dpcpp_queue.submit([&](handler& cgh){
      cgh.parallel_for(
            sycl::nd_range<3>(global_size, local_size),
            [=](sycl::nd_item<3> item) SYCL_ESIMD_KERNEL {

            int b_idx = item.get_group(0);
            int head_idx = item.get_group(1);
            int head_dim_t_idx = item.get_local_id(2);

            simd<XVE_TYPE, v_head_dim_per_t * HEAD_DIM> cur_state_all;

            #pragma unroll
            for (int k = 0; k < v_head_dim_per_t; k++) {

              int v_head_dim_idx = head_dim_t_idx * v_head_dim_per_t + k;
              
              // read state (-2 dim)
              cur_state_all.template select<HEAD_DIM, 1>(HEAD_DIM*k) = block_load<IN_OUT_DTYPE, HEAD_DIM>((IN_OUT_DTYPE*)initial_state +
                b_idx * n_heads * HEAD_DIM * HEAD_DIM + head_idx * HEAD_DIM * n_head_dim + v_head_dim_idx * HEAD_DIM);
            }
            
            constexpr auto fm = fence_mask::local_barrier;
            // fence_mask::global_coherent_fence | fence_mask::l2_flush_instructions |
            // fence_mask::l2_flush_texture_data | fence_mask::l2_flush_constant_data |
            // fence_mask::l2_flush_rw_data | fence_mask::local_barrier |
            // fence_mask::l1_flush_ro_data;

            properties props_cache_load{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>};
            for (int s = 0; s < seq_len; s++) {

              // read g and beta
              XVE_TYPE beta_cur = block_load<IN_OUT_DTYPE, 1>((IN_OUT_DTYPE*)beta + b_idx * seq_len * n_heads + s * n_heads + head_idx);
              XVE_TYPE g_cur = block_load<IN_OUT_DTYPE, 1>((IN_OUT_DTYPE*)g + b_idx * seq_len * n_heads + s * n_heads + head_idx);
            
              if (PRE_FETCH_DPT)
              {
                if (/*s < (seq_len - PRE_FETCH_DPT - head_dim_t_idx) &&*/ (s % PRE_FETCH_CNT == 0) && head_dim_t_idx < PRE_FETCH_CNT)
                {
                  uint32_t byte_offset32 = (b_idx * seq_len * n_heads * HEAD_DIM + (s + PRE_FETCH_DPT + head_dim_t_idx) * n_heads * n_head_dim + head_idx * HEAD_DIM) * sizeof(IN_OUT_DTYPE);
                  simd<uint32_t, HEAD_DIM> ioffset_n32(byte_offset32, sizeof(IN_OUT_DTYPE));
                  prefetch((IN_OUT_DTYPE*)query, ioffset_n32, props_cache_load);
                  prefetch((IN_OUT_DTYPE*)key, ioffset_n32, props_cache_load);
                  prefetch((IN_OUT_DTYPE*)value, ioffset_n32, props_cache_load);
                }
              }

              // read q and k
              simd<XVE_TYPE, HEAD_DIM> q_cur = block_load<IN_OUT_DTYPE, HEAD_DIM>((IN_OUT_DTYPE*)query + b_idx * seq_len * n_heads * HEAD_DIM + s * n_heads * n_head_dim + head_idx * HEAD_DIM);
              simd<XVE_TYPE, HEAD_DIM> k_cur = block_load<IN_OUT_DTYPE, HEAD_DIM>((IN_OUT_DTYPE*)key + b_idx * seq_len * n_heads * HEAD_DIM + s * n_heads * n_head_dim + head_idx * HEAD_DIM);

              // l2 norm q and k
              if (use_qk_l2norm)
              {
                XVE_TYPE q_sum = sycl::ext::intel::esimd::reduce<XVE_TYPE, XVE_TYPE, HEAD_DIM, std::plus<>>(q_cur * q_cur, std::plus<>());
                q_cur = q_cur * sycl::ext::intel::esimd::rsqrt(q_sum + eps);
                XVE_TYPE k_sum = sycl::ext::intel::esimd::reduce<XVE_TYPE, XVE_TYPE, HEAD_DIM, std::plus<>>(k_cur * k_cur, std::plus<>());
                k_cur = k_cur * sycl::ext::intel::esimd::rsqrt(k_sum + eps);
              }
              
              // read v
              simd<XVE_TYPE, v_head_dim_per_t>  v_cur_full = block_load<IN_OUT_DTYPE, v_head_dim_per_t>((IN_OUT_DTYPE*)value + b_idx * seq_len * n_heads * HEAD_DIM +
               s * n_heads * n_head_dim + head_idx * n_head_dim + head_dim_t_idx * v_head_dim_per_t);

              if (PRE_FETCH_DPT)
              {
                if (s % 8 == 7)
                {

                  fence<fm>();
                }
                // barrier();
              }
              else
              {
                barrier();
              }

              simd<XVE_TYPE, v_head_dim_per_t> core_attn_out_full;
              simd<XVE_TYPE, v_head_dim_per_t> kv_mem_full;

              // * scale
              q_cur = q_cur * attn_scale;
              
              g_cur = std::exp(g_cur);
              #pragma unroll
              for (int k = 0; k < v_head_dim_per_t; k++) {
                
                // last_recurrent_state = last_recurrent_state * g_t
                cur_state_all.template select<HEAD_DIM, 1>(HEAD_DIM*k) = cur_state_all.template select<HEAD_DIM, 1>(HEAD_DIM*k) * g_cur;
                // kv_mem = (last_recurrent_state * k_t.unsqueeze(-1)).sum(dim=-2)
                kv_mem_full[k] = sycl::ext::intel::esimd::reduce<XVE_TYPE, XVE_TYPE, HEAD_DIM, std::plus<>>(cur_state_all.template select<HEAD_DIM, 1>(HEAD_DIM*k) * k_cur, std::plus<>());
              }

              // delta = (v_t - kv_mem) * beta_t
              simd<XVE_TYPE, v_head_dim_per_t> delta_full = (v_cur_full - kv_mem_full) * beta_cur;
              
              #pragma unroll
              for (int k = 0; k < v_head_dim_per_t; k++) {

                XVE_TYPE delta = delta_full[k];
                
                // last_recurrent_state = last_recurrent_state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
                cur_state_all.template select<HEAD_DIM, 1>(HEAD_DIM*k) = cur_state_all.template select<HEAD_DIM, 1>(HEAD_DIM*k) + k_cur * delta;
                // core_attn_out[:, :, i] = (last_recurrent_state * q_t.unsqueeze(-1)).sum(dim=-2)
                core_attn_out_full[k] = sycl::ext::intel::esimd::reduce<XVE_TYPE, XVE_TYPE, HEAD_DIM, std::plus<>>(cur_state_all.template select<HEAD_DIM, 1>(HEAD_DIM*k) * q_cur, std::plus<>());

              }
              // output the results and update states
              block_store<IN_OUT_DTYPE, v_head_dim_per_t>((IN_OUT_DTYPE*)output + b_idx * seq_len * n_heads * HEAD_DIM +
               s * n_heads * n_head_dim + head_idx * n_head_dim + head_dim_t_idx * v_head_dim_per_t, core_attn_out_full);
              

            } // seq loop
            #pragma unroll
            for (int k = 0; k < v_head_dim_per_t; k++) {

              int v_head_dim_idx = head_dim_t_idx * v_head_dim_per_t + k;
              block_store<IN_OUT_DTYPE, HEAD_DIM>((IN_OUT_DTYPE*)initial_state + b_idx * n_heads * HEAD_DIM * HEAD_DIM +
               head_idx * HEAD_DIM * n_head_dim + v_head_dim_idx * HEAD_DIM, cur_state_all.template select<HEAD_DIM, 1>(HEAD_DIM*k));
            }

        });
    });

}