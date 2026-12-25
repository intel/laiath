// SPDX-License-Identifier: Apache-2.0
#pragma once

struct LayerTail {
  HcArgs hc;
  moe_sycl::Inputs int4;
  moe_sycl::Workspace workspace;
  Fp8MoeArgs fp8;
  MonoPeers peers;
  half *local, *block, *injection;
  uint32_t* control;
  int tp;
#if QWEN38_MONO_VARIANT == 1
  bool awq_down_metadata=false;
#endif
  const half* next_prefetch_down=nullptr;
  int next_prefetch_policy=0;
};

#if QWEN38_MONO_VARIANT == 1
template <int MP, bool Fp8, int LocalSize, bool NativeNorm = false, bool Inflight = false, bool ExternalAR = false, bool Awq = false>
#elif QWEN38_MONO_VARIANT == 2

struct DraftMoeRows {
  const uint32_t* base;
  const int64_t* rows;
  int physical_rows;
  uint32_t* control;
  template<int N>
  sycl::vec<uint32_t,N> operator()(sycl::sub_group sg,
      const uint32_t* input,int offset) const {
    const int logical = int((input-base)/(H/2));
    const int64_t physical = rows[logical];
    if (physical < -1 || physical >= physical_rows) fail(control,310);
    if (physical < 0 || physical >= physical_rows)
      return sycl::vec<uint32_t,N>(0u);
    return block_io::load<uint32_t,N>(sg,base+physical*(H/2)+offset);
  }
};

template <int MP, bool Fp8, int LocalSize, bool NativeNorm = false>
#else
template <int MP, bool Fp8, int LocalSize, bool NativeNorm = false>
#endif
inline bool layer_tail_stage(
    sycl::nd_item<1> item,
    const LayerTail& p,
    uint32_t epoch,
    int phase,
#if QWEN38_MONO_VARIANT == 1
    float* slm, bool moe_float_magic = false, bool moe_front_overlap = false) {
#elif QWEN38_MONO_VARIANT == 2
    float* slm,
    const int64_t* selected_rows = nullptr, int selected_count = 0) {
#else
    float* slm) {
#endif
  if (!hc_stage<MP, true, LocalSize, 0, NativeNorm>(
          item, p.hc, epoch, phase, slm, nullptr, p.tp == 4) ||
      !rendezvous(item, p.control, epoch, phase + 2))
    return false;
  if constexpr (Fp8) {
    if (!moe_fp8_stage<true, LocalSize>(
            item, p.fp8, p.control, epoch, phase + 3, slm))
#if QWEN38_MONO_VARIANT == 2
      return false;
  } else if (p.tp == 4 && selected_rows && selected_count > 0 &&
             selected_count < p.hc.m) {
    // Only selected rows feed the next draft. All front/cache work and the
    // final HC remain full-sized. The existing first MoE grid orders these
    // zero stores before DOWN writes the selected rows, avoiding a new grid.
    for (int row=0; row<p.hc.m; ++row)
      for (int col=item.get_local_linear_id(); col<H/Groups; col+=LocalSize)
        p.local[row*H+item.get_group_linear_id()*(H/Groups)+col]=half(0);
    auto compact=p.int4;
    compact.m=selected_count;
    const DraftMoeRows reader{reinterpret_cast<const uint32_t*>(p.int4.x),
                              selected_rows,p.hc.m,p.control};
    if (!moe_stage<160,true,LocalSize,-1,DraftMoeRows>(
        item,compact,p.workspace,p.control,epoch,phase+3,slm,reader,selected_rows))
#else
#endif
      return false;
  } else if (p.tp == 4) {
    if (!moe_stage < 160,
        true,
        LocalSize,
        MP == 1
            ? 1
#if QWEN38_MONO_VARIANT == 1
            : -1, Inflight, MP, Awq >
                  (item, p.int4, p.workspace, p.control, epoch, phase + 3, slm,
                   moe_float_magic, moe_front_overlap, p.awq_down_metadata))
#else
            : -1 >
                  (item, p.int4, p.workspace, p.control, epoch, phase + 3, slm))
#endif
      return false;
  } else {
    if (!moe_stage < 80,
        true,
        LocalSize,
        MP == 1
            ? 1
            : -1 >
                  (item, p.int4, p.workspace, p.control, epoch, phase + 3, slm))
      return false;
  }
  const auto next_ar_work=[&] {
    if constexpr(MP==1&&!Fp8)
      return ArDownPrefetch<LocalSize>{p.next_prefetch_down,
          p.next_prefetch_down!=nullptr,p.next_prefetch_policy};
    else return mono_hc_down::NoSideWork{};
  }();
#if QWEN38_MONO_VARIANT == 1
  if constexpr (!ExternalAR)
#else
#endif
  if (!reduce_stage<true, 0, false>(
          item, p.local, p.block, p.hc.m, p.peers, p.control, epoch, 1, next_ar_work))
    return false;
  for (int index = item.get_global_linear_id(); index < p.hc.m * 4;
       index += Groups * LocalSize)
    p.injection[index] = p.hc.down[index / 4 * D + 320 + index % 4];
  return true;
}

LayerTail bind_layer_tail(
    const at::Tensor& hidden,
    at::TensorList weights,
    at::TensorList scratch,
    const at::Tensor& combined,
    const at::Tensor& attn_sum,
    const at::Tensor& attn_down,
    at::Tensor out_hidden,
    at::Tensor out_block,
    at::Tensor out_injection,
    int tp,
    int kind,
    MonoPeers peers) {
  const int m = hidden.size(0), i = 640 / tp;
  tensor(weights[14], hidden, at::kHalf, {W});
  tensor(weights[15], hidden, at::kHalf, {D, W});
  tensor(weights[16], hidden, at::kHalf, {W, R});
  tensor(scratch[15], hidden, at::kHalf, {m, W});
  tensor(scratch[16], hidden, at::kHalf, {m, D});
  tensor(scratch[17], hidden, at::kHalf, {m, H});
  tensor(scratch[24], hidden, at::kHalf, {m, H});
  tensor(scratch[25], hidden, at::kInt, {ControlWords});
  tensor(out_hidden, hidden, at::kHalf, {m, W});
  tensor(out_block, hidden, at::kHalf, {m, H});
  tensor(out_injection, hidden, at::kHalf, {m, 4});
  auto hp = [](const at::Tensor& t) { return (half*)t.data_ptr(); };
  auto bp = [](const at::Tensor& t) {
    return (const uint8_t*)t.const_data_ptr();
  };
  auto* control = (uint32_t*)scratch[25].data_ptr();
  HcArgs hc{
      hp(combined),
      hp(attn_sum),
      hp(attn_down) + 320,
      hp(weights[14]),
      hp(weights[15]),
      hp(weights[16]),
      hp(out_hidden),
      hp(scratch[15]),
      hp(scratch[16]),
      hp(scratch[17]),
      control,
      m,
      D};
  LayerTail tail{
      hc,
      {},
      {},
      {},
      peers,
      hp(scratch[24]),
      hp(out_block),
      hp(out_injection),
      control,
      tp};
  std::vector<at::Tensor> fs(scratch.begin() + 18, scratch.begin() + 24);
  if (kind == 1) {
    TORCH_CHECK(weights[18].numel() == 0, "FP8 router has no scale");
    std::vector<at::Tensor> fw{
        weights[17],
        weights[19],
        weights[20],
        weights[21],
        weights[22],
        weights[23],
        weights[24],
        weights[25],
        weights[26],
        weights[27]};
    tail.fp8 = bind_moe_fp8(scratch[17], fw, fs, tp, scratch[24]);
  } else {
    const int gs = kind == 2 ? 32 : 128;
    if (kind == 2) {
      tensor(weights[17], hidden, at::kHalf, {512, H});
      TORCH_CHECK(weights[18].numel() == 0, "AWQ router has no scale");
      tensor(weights[28], hidden, at::kByte, {512, i, H / gs});
      tensor(weights[29], hidden, at::kByte, {512, H / 2, i / gs});
    } else {
      tensor(weights[17], hidden, at::kByte, {512, H / 2});
      tensor(weights[18], hidden, at::kHalf, {512, 20});
    }
    tensor(
        weights[19],
        hidden,
        weights[19].scalar_type() == at::kChar ? at::kChar : at::kByte,
        {512, 2 * i, H / 2});
    tensor(weights[20], hidden, at::kHalf, {512, 2 * i, H / gs});
    tensor(
        weights[21],
        hidden,
        weights[21].scalar_type() == at::kChar ? at::kChar : at::kByte,
        {512, H, i / 2});
    tensor(weights[22], hidden, at::kHalf, {512, H, (i + gs - 1) / gs});
    tensor(weights[23], hidden, at::kHalf, {2 * i, H});
    tensor(weights[25], hidden, at::kHalf, {H, i});
    TORCH_CHECK(
        weights[24].numel() == 0 && weights[26].numel() == 0,
        "INT4 shared experts have no scales");
    tensor(weights[27], hidden, at::kHalf, {1, H});
    tensor(scratch[18], hidden, at::kHalf, {m, 512});
    tensor(scratch[19], hidden, at::kInt, {m, 10});
    tensor(scratch[20], hidden, at::kHalf, {m, 10});
    tensor(scratch[21], hidden, at::kHalf, {m * 10, i});
    tensor(scratch[22], hidden, at::kHalf, {m, i});
    tensor(scratch[23], hidden, at::kFloat, {m});
    tail.int4 = {
        hp(scratch[17]),
        nullptr,
        bp(weights[17]),
        kind == 2 ? nullptr : hp(weights[18]),
        bp(weights[19]),
        hp(weights[20]),
        bp(weights[21]),
        hp(weights[22]),
        hp(weights[23]),
        hp(weights[25]),
        hp(weights[27]),
        hp(scratch[24]),
        m,
        i,
        kind == 2 ? bp(weights[28]) : nullptr,
        kind == 2 ? bp(weights[29]) : nullptr};
    tail.workspace = {
        hp(scratch[18]),
        scratch[19].data_ptr<int>(),
        hp(scratch[20]),
        hp(scratch[21]),
        hp(scratch[22]),
        scratch[23].data_ptr<float>()};
  }
#if QWEN38_MONO_VARIANT == 1
  tail.awq_down_metadata=tp==4&&kind==2&&awq_down_metadata_enabled()&&
      (reinterpret_cast<uintptr_t>(weights[22].const_data_ptr())&3u)==0&&
      (reinterpret_cast<uintptr_t>(weights[29].const_data_ptr())&3u)==0;
#endif
  return tail;
}
