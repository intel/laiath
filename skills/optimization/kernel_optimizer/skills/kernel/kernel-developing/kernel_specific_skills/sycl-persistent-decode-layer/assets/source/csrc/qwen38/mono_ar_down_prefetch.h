// SPDX-License-Identifier: Apache-2.0
// Pure cache work, issued only after AR publication. No activation dependency.
inline bool ar_weight_prefetch_enabled() {
  const char* value=std::getenv("VLLM_XPU_QWEN38_AR_WEIGHT_PREFETCH");
  return value&&std::strcmp(value,"1")==0;
}
inline int ar_prefetch_policy(bool qsa=false) {
  const char* value=std::getenv("VLLM_XPU_QWEN38_AR_PREFETCH_POLICY");
  if(value&&std::strcmp(value,"C")==0)return qsa?1:2;
  if(value&&std::strcmp(value,"A")==0)return 1;
  if(value&&std::strcmp(value,"B")==0)return 2;
  return 0;
}
template<typename Work>
inline constexpr bool is_ar_l2_prefetch=requires {typename Work::ar_l2_prefetch;};

template<int LocalSize>
struct ArDownPrefetch {
  using ar_l2_prefetch=void;
  const half* down;
  bool active;
  int policy=0;
  [[clang::always_inline]] void operator()(sycl::nd_item<1> item)const {
    if(!active)return;
    if(policy==1) {
      const int bid=item.get_group_linear_id(),tid=item.get_local_linear_id();
      const int sub=tid/16,lane=tid%16;
      int worker,workers;
      if constexpr(LocalSize==1024) {
        // Original AR owns80 columns on SG0..4. Keep those exact5 SGs
        // dedicated to the unchanged send/poll/sum; no SG remapping.
        if(sub<5)return;
        worker=bid*(LocalSize/16-5)+sub-5;
        workers=Groups*(LocalSize/16-5);
      } else {
        // Existing QSA transport is entirely WG0. Keep all its SGs free.
        if(bid==0)return;
        worker=(bid-1)*(LocalSize/16)+sub;
        workers=(Groups-1)*(LocalSize/16);
      }
      namespace ex=sycl::ext::oneapi::experimental;
      for(int segment=worker;segment<324*W/256;segment+=workers) {
        const half* address=down+int64_t(segment)*256+lane*16;
        auto global=sycl::address_space_cast<
            sycl::access::address_space::global_space,
            sycl::access::decorated::yes>(address);
        ex::prefetch(global,16,ex::properties{ex::prefetch_hint_L2});
      }
      return;
    }
    namespace ex=sycl::ext::oneapi::experimental;
    constexpr int Columns=LocalSize==1024?2:1;
    constexpr int Teams=(LocalSize/16)/8;
    constexpr int Tasks=324/Columns;
    constexpr int Steps=(Tasks+Groups*Teams-1)/(Groups*Teams);
    const int tid=item.get_local_linear_id(),bid=item.get_group_linear_id();
    const int sub=tid/16,lane=tid%16,team=sub/8,split=sub%8;
    // Match mono_hc_down::project exactly, including all three QSA waves.
    // Padding rows324..335 are never fetched. Unique window is6,635,520B.
    for(int step=0;step<Steps;++step) {
      const int task=(step*Teams+team)*Groups+bid;
      if(task>=(policy==2?Tasks/2:Tasks))continue;
#pragma unroll
      for(int col=0;col<Columns;++col)
#pragma unroll
        for(int block=0;block<5;++block) {
          const half* address=down+int64_t(task*Columns+col)*W+
              split*1280+block*256+lane*16;
          auto global=sycl::address_space_cast<
              sycl::access::address_space::global_space,
              sycl::access::decorated::yes>(address);
          ex::prefetch(global,16,ex::properties{ex::prefetch_hint_L2});
        }
    }
  }
};

inline bool ar_prefetch_next_enabled() {
  const char* value=std::getenv("VLLM_XPU_QWEN38_AR_PREFETCH_NEXT");
  return value&&std::strcmp(value,"1")==0;
}

inline bool ar_prefetch_next_qkv_enabled() {
  const char* v=std::getenv("VLLM_XPU_QWEN38_AR_PREFETCH_NEXT_QKV");
  return v&&std::strcmp(v,"1")==0;
}
// Only GDN-source -> GDN-target. Retain3.31776MB DOWN and add half
// QKV packed rows/scales2.70336MB on nontransport SG5..63.
struct ArNextQkvPrefetch : ArDownPrefetch<1024> {
  using ar_l2_prefetch=void;
  const uint8_t* weight;
  const uint8_t* scale;
  [[clang::always_inline]] void operator()(sycl::nd_item<1> item)const {
    ArDownPrefetch<1024>::operator()(item);
    if(!weight)return;
    const int sub=item.get_local_linear_id()/16;
    if(sub<5)return;
    const int lane=item.get_local_linear_id()%16;
    const int worker=item.get_group_linear_id()*59+sub-5;
    constexpr int WeightSegments=2048*1280/512,ScaleSegments=2048*20*2/512;
    namespace ex=sycl::ext::oneapi::experimental;
    for(int segment=worker;segment<WeightSegments+ScaleSegments;segment+=Groups*59) {
      const uint8_t* address=segment<WeightSegments?
          weight+int64_t(segment)*512+lane*32:
          scale+int64_t(segment-WeightSegments)*512+lane*32;
      auto global=sycl::address_space_cast<sycl::access::address_space::global_space,
          sycl::access::decorated::yes>(address);
      ex::prefetch(global,32,ex::properties{ex::prefetch_hint_L2});
    }
  }
};
