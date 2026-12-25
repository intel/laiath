// SPDX-License-Identifier: Apache-2.0
// Layer-owned, stream-bound Level Zero regions. Included in mono namespace.
#pragma once

constexpr int IpcHeader = 64, IpcRows = 36, IpcStages = 4;
#if QWEN38_MONO_VARIANT == 1
constexpr int IpcWireVersion = 11;
#else
constexpr int IpcWireVersion = 3;
#endif
struct MonoPeers {
  uint32_t* own;
  uint32_t* peer[8];
  int world, rank;
  bool loopback;
#if QWEN38_MONO_VARIANT == 1
  bool canonical_one_shot=false;
#else
#endif
};
#if QWEN38_MONO_VARIANT == 1

template<bool ScalarPeers>
[[clang::always_inline]] inline uint32_t* peer_address(const MonoPeers& p,int i) {
  if constexpr(ScalarPeers)
    return i==0?p.peer[0]:i==1?p.peer[1]:i==2?p.peer[2]:i==3?p.peer[3]:
           i==4?p.peer[4]:i==5?p.peer[5]:i==6?p.peer[6]:p.peer[7];
  else return p.peer[i];
}
#else
#endif

class MonoRegion : public torch::CustomClassHolder {
  c10::xpu::XPUStream stream_;
  ze_context_handle_t context_;
  ze_device_handle_t device_;
  char* own_ = nullptr;
  std::array<char*, 8> peers_{};
  std::array<int, 8> fds_{};
  ze_ipc_mem_handle_t handle_{};
  uint64_t cookie_;
  int world_, rank_;
  bool exported_ = false, loopback_ = false;
  const void* layer_ = nullptr;
  std::vector<at::Tensor> prefetch_next_weights_;
  bool prefetch_next_registered_=false;
  std::vector<at::Tensor> prefetch_next_qkv_weights_;
  bool prefetch_next_qkv_registered_=false;



 public:
  MonoRegion(const at::Tensor& ref, int64_t world, int64_t rank)
      : stream_(stream_for(ref)), world_(world), rank_(rank) {
    TORCH_CHECK(
        (world == 2 || world == 4 || world == 8) && rank >= 0 && rank < world,
        "mono region requires two, four or eight peers and a valid rank");
    TORCH_CHECK(!stream_.is_capturing(), "create mono regions before capture");
    fds_.fill(-1);
    auto& q = stream_.queue();
    context_ =
        sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_context());
    device_ =
        sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_device());
    const int64_t bytes = IpcHeader + int64_t(2) * IpcStages * IpcRows * world *
                                          H * sizeof(uint32_t);
    ze_device_mem_alloc_desc_t desc{
        ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC,
        nullptr,
        ZE_DEVICE_MEM_ALLOC_FLAG_BIAS_UNCACHED,
        0};
    void* ptr = nullptr;
    ze_check(
        zeMemAllocDevice(context_, &desc, bytes, 4096, device_, &ptr),
        "mono IPC allocation");
    own_ = static_cast<char*>(ptr);
    cookie_ =
        (uint64_t(getpid()) << 32) ^ uintptr_t(own_) ^ 0x9e3779b97f4a7c15ull;
    try {
      q.memset(own_, 0, bytes).wait_and_throw();
      q.memcpy(own_, &cookie_, sizeof(cookie_)).wait_and_throw();
    } catch (...) {
      zeMemFree(context_, own_);
      own_ = nullptr;
      throw;
    }
    peers_[rank_] = own_;
  }
  ~MonoRegion() override {
    try {
      stream_.queue().wait_and_throw();
    } catch (...) {
    }
    for (int rank = 0; rank < world_; ++rank) {
      if (peers_[rank] && peers_[rank] != own_)
        zeMemCloseIpcHandle(context_, peers_[rank]);
      if (fds_[rank] >= 0) close(fds_[rank]);
    }
    if (exported_) zeMemPutIpcHandle(context_, handle_);
    if (own_) zeMemFree(context_, own_);
  }
  std::vector<int64_t> export_handle() {
    TORCH_CHECK(!loopback_, "loopback region cannot be exported");
    if (!exported_) {
      ze_check(zeMemGetIpcHandle(context_, own_, &handle_), "mono IPC export");
      exported_ = true;
    }
    int fd = -1;
    std::memcpy(&fd, handle_.data, sizeof(fd));
    std::vector<int64_t> info{
        world_,
        rank_,
        getpid(),
        fd,
        int64_t(uint32_t(cookie_)),
        int64_t(uint32_t(cookie_ >> 32)),
        IpcWireVersion};
    uint32_t words[ZE_MAX_IPC_HANDLE_SIZE / 4];
    std::memcpy(words, handle_.data, sizeof(words));
    for (uint32_t word : words)
      info.push_back(word);
    return info;
  }
  void open_peer(int64_t rank, std::vector<int64_t> info, int64_t local_fd) {
    TORCH_CHECK(
        !stream_.is_capturing() && !loopback_ && rank >= 0 && rank < world_ &&
            rank != rank_ && peers_[rank] == nullptr &&
            info.size() == 7 + ZE_MAX_IPC_HANDLE_SIZE / 4 &&
            info[6] == IpcWireVersion && info[0] == world_ && info[1] == rank,
        "invalid mono IPC peer");
    TORCH_CHECK(
        local_fd >= 0 && local_fd <= INT_MAX && info[2] > 0 &&
            info[2] <= INT_MAX,
        "pass peer dma-buf descriptor with SCM_RIGHTS");
    uint32_t words[ZE_MAX_IPC_HANDLE_SIZE / 4];
    for (int i = 0; i < ZE_MAX_IPC_HANDLE_SIZE / 4; ++i)
      words[i] = uint32_t(info[7 + i]);
    // The validated Linux B70 runtime encodes fd and exporter PID in words
    // zero and four. Refuse other layouts rather than rewriting opaque words
    // that merely happen to have the same value as a process identifier.
    TORCH_CHECK(
        words[4] == uint32_t(info[2]),
        "unsupported Level Zero IPC handle layout");
    const int fd = dup(int(local_fd));
    TORCH_CHECK(fd >= 0, "could not retain peer descriptor");
    words[0] = uint32_t(fd);
    words[4] = uint32_t(getpid());
    ze_ipc_mem_handle_t handle{};
    std::memcpy(handle.data, words, sizeof(words));
    void* pointer = nullptr;
    const auto result =
        zeMemOpenIpcHandle(context_, device_, handle, 0, &pointer);
    if (result != ZE_RESULT_SUCCESS) {
      close(fd);
      ze_check(result, "mono IPC import");
    }
    uint64_t cookie = 0;
    try {
      stream_.queue().memcpy(&cookie, pointer, sizeof(cookie)).wait_and_throw();
    } catch (...) {
      zeMemCloseIpcHandle(context_, pointer);
      close(fd);
      throw;
    }
    const uint64_t expected =
        uint64_t(uint32_t(info[4])) | (uint64_t(uint32_t(info[5])) << 32);
    if (cookie != expected) {
      zeMemCloseIpcHandle(context_, pointer);
      close(fd);
      TORCH_CHECK(false, "mono IPC peer cookie mismatch");
    }
    peers_[rank] = static_cast<char*>(pointer);
    fds_[rank] = fd;
  }
  void test_loopback() {
    TORCH_CHECK(
        layer_ == nullptr && !exported_,
        "prepare loopback before binding a layer");
    for (int rank = 0; rank < world_; ++rank) {
      TORCH_CHECK(
          peers_[rank] == nullptr || peers_[rank] == own_,
          "cannot replace IPC mappings");
      peers_[rank] = own_;
    }
    loopback_ = true;
  }
  void claim(const void* layer) {
    TORCH_CHECK(
        layer_ == nullptr || layer_ == layer,
        "one mono IPC region per layer is required");
    layer_ = layer;
  }
  MonoPeers bindings(const at::Tensor& ref) const {
    const auto stream = stream_for(ref);
    TORCH_CHECK(
        stream == stream_, "mono layer must use its region's original stream");
    MonoPeers p{};
    p.world = world_;
    p.rank = rank_;
    p.loopback = loopback_;
#if QWEN38_MONO_VARIANT == 1
    const char* option=std::getenv("VLLM_XPU_QWEN38_ONE_SHOT");
    p.canonical_one_shot=world_==4 && option && std::string(option)=="1";
#else
#endif
    p.own = reinterpret_cast<uint32_t*>(own_ + IpcHeader);
    for (int rank = 0; rank < world_; ++rank) {
      TORCH_CHECK(peers_[rank] != nullptr, "mono IPC peer is not connected");
      p.peer[rank] = reinterpret_cast<uint32_t*>(peers_[rank] + IpcHeader);
    }
    return p;
  }
  void set_prefetch_next(const at::Tensor& ref,std::vector<at::Tensor> weights) {
    TORCH_CHECK(!stream_.is_capturing()&&stream_for(ref)==stream_,
        "register next weights on the region stream before capture");
    TORCH_CHECK(world_==4&&(weights.empty()||weights.size()==2),
        "next HC prefetch requires TP4 and zero or two weight tensors");
    for(size_t index=0;index<weights.size();++index) {
      const auto& value=weights[index];
      const std::array<int64_t,2> dimensions=index==0?
          std::array<int64_t,2>{D,W}:std::array<int64_t,2>{W,R};
      const at::IntArrayRef shape(dimensions);
      TORCH_CHECK(value.device()==ref.device()&&value.scalar_type()==at::kHalf&&
          value.sizes()==shape&&value.is_contiguous()&&!value.requires_grad()&&
          !value.is_conj()&&!value.is_neg()&&
          (reinterpret_cast<uintptr_t>(value.const_data_ptr())&63u)==0,
          "next HC weights require aligned contiguous FP16 on the same device");
    }
    if(prefetch_next_registered_) {
      TORCH_CHECK(weights.size()==prefetch_next_weights_.size(),
          "captured next HC targets cannot be rebound");
      for(size_t i=0;i<weights.size();++i)
        TORCH_CHECK(weights[i].const_data_ptr()==prefetch_next_weights_[i].const_data_ptr(),
            "captured next HC target pointers must remain unchanged");
      return;
    }
    // Strong ownership covers every graph capturing the raw pointer.
    prefetch_next_weights_=std::move(weights);
    prefetch_next_registered_=true;
  }
  std::vector<int64_t> prefetch_next_state()const {
    return {prefetch_next_registered_?1:0,
        prefetch_next_weights_.empty()?0:int64_t(reinterpret_cast<uintptr_t>(prefetch_next_weights_[0].const_data_ptr())),
        prefetch_next_weights_.empty()?0:int64_t(reinterpret_cast<uintptr_t>(prefetch_next_weights_[1].const_data_ptr()))};
  }
  const half* prefetch_next_down(const at::Tensor& ref)const {
    TORCH_CHECK(stream_for(ref)==stream_&&prefetch_next_registered_,
        "register adjacent HC weights before capturing next-layer prefetch");
    return prefetch_next_weights_.empty()?nullptr:
        reinterpret_cast<const half*>(prefetch_next_weights_[0].const_data_ptr());
  }
  void set_prefetch_next_qkv(const at::Tensor& ref,std::vector<at::Tensor> weights) {
    TORCH_CHECK(!stream_.is_capturing()&&stream_for(ref)==stream_,
        "register next QKV on the region stream before capture");
    TORCH_CHECK(world_==4&&(weights.empty()||weights.size()==2),
        "next QKV prefetch requires TP4 and zero or two tensors");
    for(size_t i=0;i<weights.size();++i) {
      const auto& v=weights[i];
      TORCH_CHECK(v.device()==ref.device()&&v.is_contiguous()&&
          !v.requires_grad()&&!v.is_conj()&&!v.is_neg()&&
          !v.key_set().has(c10::DispatchKey::Python)&&
          v.scalar_type()==(i==0?at::kByte:at::kHalf)&&
          v.sizes()==(i==0?at::IntArrayRef({4096,1280}):at::IntArrayRef({4096,20}))&&
          (reinterpret_cast<uintptr_t>(v.const_data_ptr())&63u)==0,
          "next QKV requires aligned contiguous TP4 GDN INT4 weights/scales");
    }
    if(prefetch_next_qkv_registered_) {
      TORCH_CHECK(weights.size()==prefetch_next_qkv_weights_.size(),
          "captured next QKV arity cannot change");
      for(size_t i=0;i<weights.size();++i)
        TORCH_CHECK(weights[i].const_data_ptr()==prefetch_next_qkv_weights_[i].const_data_ptr(),
            "captured next QKV pointers cannot change");
      return;
    }
    prefetch_next_qkv_weights_=std::move(weights);
    prefetch_next_qkv_registered_=true;
  }
  std::vector<int64_t> prefetch_next_qkv_state()const {
    return {prefetch_next_qkv_registered_?1:0,
        prefetch_next_qkv_weights_.empty()?0:int64_t(reinterpret_cast<uintptr_t>(prefetch_next_qkv_weights_[0].const_data_ptr())),
        prefetch_next_qkv_weights_.empty()?0:int64_t(reinterpret_cast<uintptr_t>(prefetch_next_qkv_weights_[1].const_data_ptr()))};
  }
  std::array<const uint8_t*,2> prefetch_next_qkv(const at::Tensor& ref)const {
    TORCH_CHECK(stream_for(ref)==stream_&&prefetch_next_qkv_registered_,
        "register adjacent QKV before capturing next-QKV prefetch");
    if(prefetch_next_qkv_weights_.empty())return {nullptr,nullptr};
    return {reinterpret_cast<const uint8_t*>(prefetch_next_qkv_weights_[0].const_data_ptr()),
        reinterpret_cast<const uint8_t*>(prefetch_next_qkv_weights_[1].const_data_ptr())};
  }
  int64_t world() const { return world_; }
  bool loopback() const { return loopback_; }
};

using SystemCell = sycl::atomic_ref<
    uint32_t,
    sycl::memory_order::relaxed,
    sycl::memory_scope::system,
    sycl::access::address_space::global_space>;

// Experimental wire, all ranks must load this same isolated library.
// One aligned dword carries both the FP16 payload and its mailbox tag.
// A mailbox advances sequentially; tag zero is reserved for uninitialized data.
extern "C" SYCL_EXTERNAL uint32_t __builtin_IB_lsc_load_global_uint(
    __attribute__((opencl_global)) const uint32_t*, int, int);
inline uint32_t message_load(const uint32_t* address) {
  // IPC payloads are global. Explicit L1UC is independent of generic-AS
  // inference in callers; counter/flag/health atomic loads are unchanged.
#ifdef __SYCL_DEVICE_ONLY__
  namespace ex = sycl::ext::oneapi::experimental;
  const auto pointer = ex::static_address_cast<sycl::access::address_space::global_space>(address);
  asm volatile("" ::: "memory");
  return __builtin_IB_lsc_load_global_uint(pointer.get_decorated(), 0, 2);
#else
  return *address;
#endif
}

#if QWEN38_MONO_VARIANT == 1
template <bool EpochChecked, int World, typename SideWork=mono_hc_down::NoSideWork, bool ScalarPeers=false>
#else
template <bool EpochChecked, int World, typename SideWork=mono_hc_down::NoSideWork>
#endif
[[clang::always_inline]] inline bool reduce_tagged_message(
    sycl::nd_item<1> item,
    const half* input,
    half* output,
    int m,
    MonoPeers p,
    uint32_t* control,
    uint32_t epoch,
    int stage, SideWork side_work={}) {
  constexpr int Columns = H / Groups;
  static_assert(H % Groups == 0 && Columns % 16 == 0);
  const int tid = item.get_local_linear_id(), bid = item.get_group_linear_id();
  const auto sg = item.get_sub_group();
  const int lane = sg.get_local_linear_id();
  const int64_t base =
      ((int64_t(epoch & 1) * IpcStages + stage) * IpcRows + m * (m - 1) / 2) *
      World * H;
  if constexpr (EpochChecked) {
    // Dense output and MoE DOWN own this group's contiguous 80 columns.
    item.barrier(sycl::access::fence_space::global_and_local);
  } else if (!rendezvous(item, control, epoch, MaxPhases - 2 - stage)) {
    return false;
  }
  const uint32_t tag = epoch % 65535u + 1u;
  bool sent_early=false;
  if constexpr(is_ar_l2_prefetch<SideWork>) {
    if(side_work.active) {
      // Publish every local payload before issuing independent weight reads.
      // Wire/tag/owner/final FP16 accumulation order remain unchanged.
      for(int flat=tid;flat<m*Columns;flat+=item.get_local_range(0)) {
        const int row=flat/Columns,col=bid*Columns+flat%Columns;
        const int owner=col/(H/World);
        const uint32_t word=(tag<<16)|uint32_t(sycl::bit_cast<uint16_t>(input[row*H+col]));
        if(!p.loopback&&owner!=p.rank)
          *reinterpret_cast<volatile uint32_t*>(
#if QWEN38_MONO_VARIANT == 1
              peer_address<ScalarPeers>(p,owner)+base+(int64_t(row)*World+p.rank)*H+col)=word;
#else
              p.peer[owner]+base+(int64_t(row)*World+p.rank)*H+col)=word;
#endif
      }
      item.barrier(sycl::access::fence_space::local_space);
      // After publication: release fences must not wait on future weight loads.
      side_work(item);
      sent_early=true;
    }
  }
  for (int flat = tid; flat < m * Columns; flat += item.get_local_range(0)) {
    const int row = flat / Columns, col = bid * Columns + flat % Columns;
    const uint32_t word =
        (tag << 16) | uint32_t(sycl::bit_cast<uint16_t>(input[row * H + col]));
    constexpr int Chunk = H / World;
    static_assert(Chunk % Columns == 0);
    const int owner = col / Chunk;
    if (!sent_early && !p.loopback && owner != p.rank)
      *reinterpret_cast<volatile uint32_t*>(
#if QWEN38_MONO_VARIANT == 1
          peer_address<ScalarPeers>(p,owner) + base + (int64_t(row) * World + p.rank) * H + col) =
#else
          p.peer[owner] + base + (int64_t(row) * World + p.rank) * H + col) =
#endif
          word;
    const int start = (col / 120) & (World - 1);
    half sum = half(0);
    if (p.loopback || owner == p.rank) {
#pragma unroll
      for (int off = 0; off < World; ++off) {
        const int peer = (start + off) & (World - 1);
        const bool remote = !p.loopback && peer != p.rank;
        const auto* address =
            p.own + base + (int64_t(row) * World + peer) * H + col;
        uint32_t value = remote ? message_load(address) : word;
        unsigned polls = 0;
        // All lanes participate even when their cyclic peer happens to be self.
        while (sycl::any_of_group(sg, remote && (value >> 16) != tag)) {
          if (++polls == (1u << 18)) {
            if (lane == 0) fail(control, 200 + stage);
            break;
          }
          if ((polls & 1023u) == 0) {
            const uint32_t health =
                lane == 0
                    ? Flag(control[Health]).load(sycl::memory_order::relaxed)
                    : 0u;
            if (sycl::group_broadcast(sg, health, 0)) break;
          }
          if (remote && (value >> 16) != tag) value = message_load(address);
        }
        const half next = sycl::bit_cast<half>(uint16_t(value));
        sum = off == 0 ? next : rounded(float(sum) + float(next));
      }

      const uint32_t result =
          (tag << 16) | uint32_t(sycl::bit_cast<uint16_t>(sum));
      // The owner's sender slot was never used for partials in these columns.
      // Recipients therefore use it exclusively for the final reduced value.
      const uint32_t publish_health =
          lane == 0 ? Flag(control[Health]).load(sycl::memory_order::relaxed)
                    : 0u;
      const bool publish = sycl::group_broadcast(sg, publish_health, 0) == 0;
      if (!p.loopback && publish) {
#pragma unroll
        for (int peer = 0; peer < World; ++peer)
          if (peer != p.rank)
            *reinterpret_cast<volatile uint32_t*>(
#if QWEN38_MONO_VARIANT == 1
                peer_address<ScalarPeers>(p,peer) + base + (int64_t(row) * World + p.rank) * H +
#else
                p.peer[peer] + base + (int64_t(row) * World + p.rank) * H +
#endif
                col) = result;
      }
    } else {
      const auto* address =
          p.own + base + (int64_t(row) * World + owner) * H + col;
      uint32_t value = message_load(address);
      unsigned polls = 0;
      while (sycl::any_of_group(sg, (value >> 16) != tag)) {
        if (++polls == (1u << 18)) {
          if (lane == 0) fail(control, 220 + stage);
          break;
        }
        if ((polls & 1023u) == 0) {
          const uint32_t health =
              lane == 0
                  ? Flag(control[Health]).load(sycl::memory_order::relaxed)
                  : 0u;
          if (sycl::group_broadcast(sg, health, 0)) break;
        }
        if ((value >> 16) != tag) value = message_load(address);
      }
      sum = sycl::bit_cast<half>(uint16_t(value));
    }
    const uint32_t health =
        lane == 0 ? Flag(control[Health]).load(sycl::memory_order::relaxed)
                  : 0u;
    if (sycl::group_broadcast(sg, health, 0) == 0) output[row * H + col] = sum;
  }
  if constexpr (EpochChecked)
    return rendezvous_count(item, control, epoch, MaxPhases - 6 - stage);
  else
    return rendezvous(item, control, epoch, MaxPhases - 6 - stage);
}

#if QWEN38_MONO_VARIANT == 1
#include "qwen38/mono_ar_canonical.h"

#else
#endif
// Publish vector payloads with one system clean and per-peer ready words,
// following the native peer stage. Every group joins before publication and
// after consumption; waits remain bounded and never read a missing payload.
template <
    bool EpochChecked,
    int World,
    bool Compact = false,
    bool AllowMessage = true,
#if QWEN38_MONO_VARIANT == 1
    typename SideWork = mono_hc_down::NoSideWork, bool ScalarPeers = false>
#else
    typename SideWork = mono_hc_down::NoSideWork>
#endif
[[clang::always_inline]] inline bool reduce_stage_impl(
    sycl::nd_item<1> item,
    const half* input,
    half* output,
    int m,
    MonoPeers p,
    uint32_t* control,
    uint32_t epoch,
    int stage,
    SideWork side_work = {}) {
  if constexpr (!Compact && AllowMessage && World == 4) {
    if (m == 1 && stage < 2)
#if QWEN38_MONO_VARIANT == 1
      return reduce_tagged_message<EpochChecked, World, SideWork, ScalarPeers>(
#else
      return reduce_tagged_message<EpochChecked, World, SideWork>(
#endif
          item, input, output, m, p, control, epoch, stage, side_work);
  }
  const int tid = item.get_local_linear_id(), bid = item.get_group_linear_id();
  const int sub = tid / 16, lane = tid % 16;
  const int threads = sycl::min(128, int(item.get_local_range(0)));
  const int stride = (threads / 16) * 128;
  const auto sg = item.get_sub_group();
  const int64_t base =
      ((int64_t(epoch & 1) * IpcStages + stage) * IpcRows + m * (m - 1) / 2) *
      World * H;
  const int64_t flags = base + int64_t(m) * World * (H / 2);
  if constexpr (Compact) {
    // Producer kernel completion establishes visibility before this launch.
    if (group_health(item, control)) return false;
  } else {
    // Whole layers already checked every cohort before reaching this stage.
    // Keep the producer/consumer barriers, without rescanning immutable epochs.
    if constexpr (EpochChecked) {
      if (!rendezvous_count<true>(item, control, epoch, MaxPhases - 2 - stage))
        return false;
    } else if (!rendezvous(item, control, epoch, MaxPhases - 2 - stage))
      return false;
  }
  if (bid != 0) side_work(item);
  if (bid == 0) {
    if (tid < threads && !p.loopback)
      for (int flat = sub * 128; flat < m * H; flat += stride) {
        const int row = flat / H, begin = flat % H;
        sycl::vec<uint32_t, 4> words;
        const auto* source = input + row * H + begin;
        if ((reinterpret_cast<uintptr_t>(source) & 3u) == 0)
          words = block_io::load<uint32_t, 4>(
              sg, reinterpret_cast<const uint32_t*>(source));
        else
          for (int i = 0; i < 4; ++i)
            words[i] =
                uint32_t(
                    sycl::bit_cast<uint16_t>(source[2 * (lane + i * 16)])) |
                (uint32_t(
                     sycl::bit_cast<uint16_t>(source[2 * (lane + i * 16) + 1]))
                 << 16);
        for (int peer = 0; peer < World; ++peer)
          if (peer != p.rank)
            block_io::store(
                sg,
                words,
#if QWEN38_MONO_VARIANT == 1
                peer_address<ScalarPeers>(p,peer) + base +
#else
                p.peer[peer] + base +
#endif
                    (int64_t(row) * World + p.rank) * (H / 2) + begin / 2);
      }
    item.barrier(sycl::access::fence_space::global_and_local);
    if (tid == 0 && !p.loopback) {
#ifdef __SYCL_DEVICE_ONLY__
      asm volatile("lsc_fence.ugm.clean.sysrel" ::: "memory");
#endif
      sycl::atomic_fence(
          sycl::memory_order::release, sycl::memory_scope::system);
      // This release fence pairs with the receiver's acquire fence through
      // the ready atomic. Do not emit another system fence for each peer.
      for (int peer = 0; peer < World; ++peer)
        if (peer != p.rank)
          *reinterpret_cast<volatile uint32_t*>(
#if QWEN38_MONO_VARIANT == 1
              peer_address<ScalarPeers>(p,peer) + flags + p.rank * 16) = epoch;
#else
              p.peer[peer] + flags + p.rank * 16) = epoch;
#endif
    }
    if constexpr(is_ar_l2_prefetch<SideWork>) {
      if(side_work.active) {
        // Ready publication and its system release fence precede prefetch.
        item.barrier(sycl::access::fence_space::local_space);
        side_work(item);
      }
    }
    if (tid == 0 && !p.loopback) {
      for (int peer = 0; peer < World; ++peer) {
        if (peer == p.rank) continue;
        unsigned polls = 0;
        while (SystemCell(p.own[flags + peer * 16]).load() != epoch) {
          if (++polls == (1u << 24) || Flag(control[Health]).load()) {
            fail(control, 100 + stage);
            break;
          }
          if ((polls & 31u) == 0)
            sycl::atomic_fence(
                sycl::memory_order::acquire, sycl::memory_scope::device);
        }
        if (Flag(control[Health]).load()) break;
      }
#ifdef __SYCL_DEVICE_ONLY__
      asm volatile("lsc_fence.ugm.invalidate.sysacq" ::: "memory");
#endif
      sycl::atomic_fence(
          sycl::memory_order::acquire, sycl::memory_scope::system);
    }
    item.barrier(sycl::access::fence_space::global_and_local);
    if (tid < threads && subgroup_health(item, control) == 0)
      for (int flat = sub * 128; flat < m * H; flat += stride) {
        const int row = flat / H, begin = flat % H;
        const auto load_peer = [&]<int Peer>() {
          sycl::vec<uint32_t, 4> value(0);
          if constexpr (Peer < World) {
            const auto* source = input + row * H + begin;
            if (!p.loopback && Peer != p.rank)
              value = block_io::load<uint32_t, 4>(
                  sg,
                  p.own + base + (int64_t(row) * World + Peer) * (H / 2) +
                      begin / 2);
            else if ((reinterpret_cast<uintptr_t>(source) & 3u) == 0)
              value = block_io::load<uint32_t, 4>(
                  sg, reinterpret_cast<const uint32_t*>(source));
            else {
#pragma unroll
              for (int i = 0; i < 4; ++i)
                value[i] =
                    uint32_t(
                        sycl::bit_cast<uint16_t>(source[2 * (lane + i * 16)])) |
                    (uint32_t(
                         sycl::bit_cast<uint16_t>(
                             source[2 * (lane + i * 16) + 1]))
                     << 16);
            }
          }
          return value;
        };
        const auto w0 = load_peer.template operator()<0>();
        const auto w1 = load_peer.template operator()<1>();
        const auto w2 = load_peer.template operator()<2>();
        const auto w3 = load_peer.template operator()<3>();
        const auto w4 = load_peer.template operator()<4>();
        const auto w5 = load_peer.template operator()<5>();
        const auto w6 = load_peer.template operator()<6>();
        const auto w7 = load_peer.template operator()<7>();
        // Dynamic indexing of words creates private-memory arrays in IGC.
        // Select fixed-index registers while keeping the original cyclic
        // FP16 pair accumulation order for every output column.
        sycl::vec<uint32_t, 4> result;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int start = ((begin + 2 * (i * 16 + lane)) / 120) & (World - 1);
          if constexpr (World == 4) {
            // The native TP4 stage rotates four registers instead of
            // selecting a peer separately for every FP16 addition.
            uint32_t a = w0[i], b = w1[i], c = w2[i], d = w3[i];
            if (start & 2) {
              const uint32_t e = a, f = b;
              a = c;
              b = d;
              c = e;
              d = f;
            }
            if (start & 1) {
              const uint32_t first = a;
              a = b;
              b = c;
              c = d;
              d = first;
            }
            auto sum = sycl::bit_cast<sycl::vec<half, 2>>(a);
            sum += sycl::bit_cast<sycl::vec<half, 2>>(b);
            sum += sycl::bit_cast<sycl::vec<half, 2>>(c);
            sum += sycl::bit_cast<sycl::vec<half, 2>>(d);
            result[i] = sycl::bit_cast<uint32_t>(sum);
            continue;
          }
          const auto select_word = [&](int source) {
            auto value =
                sycl::select(w0[i], w1[i], uint32_t(0) - uint32_t(source == 1));
            if constexpr (World > 2) {
              value = sycl::select(
                  value, w2[i], uint32_t(0) - uint32_t(source == 2));
              value = sycl::select(
                  value, w3[i], uint32_t(0) - uint32_t(source == 3));
            }
            if constexpr (World > 4) {
              value = sycl::select(
                  value, w4[i], uint32_t(0) - uint32_t(source == 4));
              value = sycl::select(
                  value, w5[i], uint32_t(0) - uint32_t(source == 5));
              value = sycl::select(
                  value, w6[i], uint32_t(0) - uint32_t(source == 6));
              value = sycl::select(
                  value, w7[i], uint32_t(0) - uint32_t(source == 7));
            }
            return value;
          };
          auto sum = sycl::bit_cast<sycl::vec<half, 2>>(select_word(start));
#pragma unroll
          for (int peer = 1; peer < World; ++peer)
            sum += sycl::bit_cast<sycl::vec<half, 2>>(
                select_word((start + peer) & (World - 1)));
          result[i] = sycl::bit_cast<uint32_t>(sum);
        }
        auto* target = output + row * H + begin;
        if ((reinterpret_cast<uintptr_t>(target) & 3u) == 0)
          block_io::store(sg, result, reinterpret_cast<uint32_t*>(target));
        else
          for (int i = 0; i < 4; ++i) {
            target[2 * (lane + i * 16)] =
                sycl::bit_cast<half>(uint16_t(result[i]));
            target[2 * (lane + i * 16) + 1] =
                sycl::bit_cast<half>(uint16_t(result[i] >> 16));
          }
      }
  }
  if constexpr (Compact) {
    item.barrier(sycl::access::fence_space::global_and_local);
    return group_health(item, control) == 0;
  } else if constexpr (EpochChecked)
    return rendezvous_count(item, control, epoch, MaxPhases - 6 - stage);
  else
    return rendezvous(item, control, epoch, MaxPhases - 6 - stage);
}

template <
    bool EpochChecked = false,
    int FixedWorld = 0,
    bool AllowMessage = true,
    typename SideWork = mono_hc_down::NoSideWork>
[[clang::always_inline]] inline bool reduce_stage(
    sycl::nd_item<1> item,
    const half* input,
    half* output,
    int m,
    MonoPeers p,
    uint32_t* control,
    uint32_t epoch,
    int stage,
    SideWork side_work = {}) {
#if QWEN38_MONO_VARIANT == 1
  // Host qualifies the optional flag for world4. Intercept BEFORE World
  // dispatch so the copied reference retains its runtime peer-loop form.
  if(p.canonical_one_shot && m==1 && stage<2) {
    if constexpr(!EpochChecked)
      if(!rendezvous(item,control,epoch,MaxPhases-2-stage))return false;
    return reduce_canonical_m1(item,input,output,p,control,epoch,stage,side_work);
  }
#else
#endif
  if constexpr (FixedWorld != 0)
    return reduce_stage_impl<
        EpochChecked,
        FixedWorld,
        false,
        AllowMessage,
        SideWork>(item, input, output, m, p, control, epoch, stage, side_work);
  else if (p.world == 4)
    return reduce_stage_impl<EpochChecked, 4, false, AllowMessage, SideWork>(
        item, input, output, m, p, control, epoch, stage, side_work);
  if (p.world == 8)
    return reduce_stage_impl<EpochChecked, 8, false, AllowMessage, SideWork>(
        item, input, output, m, p, control, epoch, stage, side_work);
  return reduce_stage_impl<EpochChecked, 2, false, AllowMessage, SideWork>(
      item, input, output, m, p, control, epoch, stage, side_work);
}
