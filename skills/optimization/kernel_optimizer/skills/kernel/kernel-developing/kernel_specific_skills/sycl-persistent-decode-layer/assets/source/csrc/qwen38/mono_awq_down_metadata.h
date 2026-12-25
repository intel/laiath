// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace vllm::qwen38::moe_sycl::block::stages {
struct NoAwqDownMetadata {};
// Compact group32 DOWN has five scales per row and five packed zero bytes
// per row pair. Both tile origins are four-byte aligned for Tile8/16.
template <int Tile, int SG>
struct AwqDownMetadata {
  static_assert((Tile == 8 || Tile == 16) && SG == 16);
  static constexpr int Scales = Tile == 16 ? 4 : 2;
  static constexpr int Zeros = Tile == 16 ? 2 : 1;
  sycl::vec<uint16_t, Scales> scale_head;
  sycl::vec<uint8_t, Zeros> zero_head;
  uint16_t scale_tail = 0;
  uint8_t zero_tail = 0;

  void read(sycl::sub_group group, const sycl::half* scale,
            const uint8_t* zero) {
    const int lane = group.get_local_linear_id();
    scale_head = block_io::load<uint16_t, Scales>(
        group, reinterpret_cast<const uint16_t*>(scale));
    zero_head = block_io::load<uint8_t, Zeros>(group, zero);
    if (lane < Tile * 5 - Scales * SG)
      scale_tail = sycl::bit_cast<uint16_t>(scale[Scales * SG + lane]);
    if (lane < (Tile / 2) * 5 - Zeros * SG)
      zero_tail = zero[Zeros * SG + lane];
  }

  sycl::half scale(sycl::sub_group group, int row, int g) const {
    const int index = row * 5 + g;
    const uint16_t bits = index < Scales * SG
        ? sycl::select_from_group(group, scale_head[index / SG], index % SG)
        : sycl::select_from_group(group, scale_tail, index - Scales * SG);
    return sycl::bit_cast<sycl::half>(bits);
  }

  int zero(sycl::sub_group group, int row, int g) const {
    const int index = (row / 2) * 5 + g;
    const uint8_t bits = index < Zeros * SG
        ? sycl::select_from_group(group, zero_head[index / SG], index % SG)
        : sycl::select_from_group(group, zero_tail, index - Zeros * SG);
    return (bits >> (4 * (row % 2))) & 15;
  }
};
}  // namespace vllm::qwen38::moe_sycl::block::stages
