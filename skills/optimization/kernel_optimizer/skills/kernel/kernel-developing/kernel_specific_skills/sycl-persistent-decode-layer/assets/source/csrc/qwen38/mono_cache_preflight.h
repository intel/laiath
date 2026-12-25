// SPDX-License-Identifier: Apache-2.0
#pragma once

// The vLLM block pool overlays cache groups in one allocation. Validate the
// current device-resident leases before any of this launch's cache stores.
inline CacheRange qsa_write_range(const QsaFront& p, int row, bool compressed) {
  const int req = p.requests[row];
  if (req < 0 || req >= p.nr) return {};
  const int64_t slot = compressed ? p.compressed_slots[row] : p.slots[row];
  const int bs = compressed ? p.compressed_bs : p.kv_bs;
  const int pages = compressed ? p.compressed_pages : p.kv_pages;
  if (slot < 0 || slot >= int64_t(pages) * bs) return {};
  const half* base = compressed ? p.compressed_cache : p.kv;
  const int64_t stride =
      compressed ? p.compressed_page_stride : p.kv_page_stride;
  const int width = compressed ? 128 : 512;
  return {
      reinterpret_cast<uintptr_t>(
          base + (slot / bs) * stride + (slot % bs) * width),
      uint64_t(width) * 2};
}
inline CacheRange qsa_ring_range(const QsaFront& p, int req, bool positions) {
  if (req < 0 || req >= p.nr) return {};
  const int block = p.ring_blocks[req * p.ring_blocks_stride];
  if (block < 0 || block >= p.ring_pages) return {};
  if (positions)
    return {
        reinterpret_cast<uintptr_t>(
            p.ring_positions + int64_t(block) * p.position_page_stride),
        uint64_t((p.ring_size - 1) * p.position_row_stride + 3) * 8};
  return {
      reinterpret_cast<uintptr_t>(p.ring + int64_t(block) * p.ring_page_stride),
      uint64_t((p.ring_size - 1) * p.ring_row_stride + 128) * 2};
}
inline void qsa_cache_preflight(
    sycl::nd_item<1> item, const QsaFront& p, const QsaArgs& attention) {
  const int pages = sycl::max(
      (p.captured_blocks * 4 + p.kv_bs - 1) / p.kv_bs,
      (p.captured_blocks + p.compressed_bs - 1) / p.compressed_bs);
  for (int task = item.get_global_linear_id(); task < p.m * p.m * (pages + 1);
       task += Groups * item.get_local_range(0)) {
    const int page = task % (pages + 1), pair = task / (pages + 1),
              writer = pair % p.m, reader = pair / p.m;
    const int wr = p.requests[writer], rr = p.requests[reader];
    if (wr < 0 || wr >= p.nr || rr < 0 || rr >= p.nr) continue;
    const auto main_write = qsa_write_range(p, writer, false),
               comp_write = qsa_write_range(p, writer, true),
               raw_write = qsa_ring_range(p, wr, false),
               pos_write = qsa_ring_range(p, wr, true);
    if (page == pages) {
      for (const auto raw_read :
           {qsa_ring_range(p, rr, false), qsa_ring_range(p, rr, true)})
        if (cache_overlap(main_write, raw_read) ||
            cache_overlap(comp_write, raw_read))
          fail(p.control, 502);
      if (cache_overlap(main_write, qsa_write_range(p, reader, true)))
        fail(p.control, 502);
      continue;
    }
    const int64_t length = sycl::clamp(
        int64_t(p.lengths[rr]), int64_t(0), int64_t(p.captured_blocks) * 4);
    if (page < attention.nt && page < (length + p.kv_bs - 1) / p.kv_bs) {
      const int physical = attention.blocks[rr * attention.nt + page];
      if (physical >= 0 && physical < p.kv_pages) {
        const CacheRange read{
            reinterpret_cast<uintptr_t>(
                p.kv + int64_t(physical) * p.kv_page_stride),
            uint64_t(p.kv_bs) * 512 * 2};
        if (cache_overlap(raw_write, read) || cache_overlap(pos_write, read) ||
            cache_overlap(comp_write, read))
          fail(p.control, 502);
      }
    }
    if (page < p.compressed_nt &&
        page < (length / 4 + p.compressed_bs - 1) / p.compressed_bs) {
      const int physical = p.compressed_table[rr * p.compressed_nt + page];
      if (physical >= 0 && physical < p.compressed_pages) {
        const CacheRange read{
            reinterpret_cast<uintptr_t>(
                p.compressed_cache +
                int64_t(physical) * p.compressed_page_stride),
            uint64_t(p.compressed_bs) * 128 * 2};
        if (cache_overlap(raw_write, read) || cache_overlap(pos_write, read) ||
            cache_overlap(main_write, read))
          fail(p.control, 502);
      }
    }
  }
}
#if QWEN38_MONO_VARIANT == 1


// Identical relation set, independently checked main/compressed chains. The
// original rendezvous remains the only publication point before cache stores.
inline void qsa_cache_preflight_parallel(
    sycl::nd_item<1> item,const QsaFront& p,const QsaArgs& attention) {
  const int pages=sycl::max(
      (p.captured_blocks*4+p.kv_bs-1)/p.kv_bs,
      (p.captured_blocks+p.compressed_bs-1)/p.compressed_bs);
  const int stride=2*pages+1;
  const int first=item.get_local_linear_id()*Groups+item.get_group_linear_id();
  for(int task=first;task<p.m*p.m*stride;
      task+=Groups*item.get_local_range(0)) {
    const int op=task%stride,pair=task/stride;
    const int writer=pair%p.m,reader=pair/p.m;
    const int wr=p.requests[writer],rr=p.requests[reader];
    if(wr<0||wr>=p.nr||rr<0||rr>=p.nr)continue;
    if(op==2*pages) {
      const auto main_write=qsa_write_range(p,writer,false);
      const auto comp_write=qsa_write_range(p,writer,true);
      for(const auto raw_read:{qsa_ring_range(p,rr,false),qsa_ring_range(p,rr,true)})
        if(cache_overlap(main_write,raw_read)||cache_overlap(comp_write,raw_read))
          fail(p.control,502);
      if(cache_overlap(main_write,qsa_write_range(p,reader,true)))fail(p.control,502);
      continue;
    }
    const int page=op/2;
    const int64_t length=sycl::clamp(int64_t(p.lengths[rr]),int64_t(0),
        int64_t(p.captured_blocks)*4);
    const auto raw_write=qsa_ring_range(p,wr,false),pos_write=qsa_ring_range(p,wr,true);
    if((op&1)==0) {
      if(page<attention.nt&&page<(length+p.kv_bs-1)/p.kv_bs) {
        const int physical=attention.blocks[rr*attention.nt+page];
        if(physical>=0&&physical<p.kv_pages) {
          const CacheRange read{reinterpret_cast<uintptr_t>(
              p.kv+int64_t(physical)*p.kv_page_stride),uint64_t(p.kv_bs)*512*2};
          if(cache_overlap(raw_write,read)||cache_overlap(pos_write,read)||
              cache_overlap(qsa_write_range(p,writer,true),read))fail(p.control,502);
        }
      }
    } else {
      if(page<p.compressed_nt&&page<(length/4+p.compressed_bs-1)/p.compressed_bs) {
        const int physical=p.compressed_table[rr*p.compressed_nt+page];
        if(physical>=0&&physical<p.compressed_pages) {
          const CacheRange read{reinterpret_cast<uintptr_t>(p.compressed_cache+
              int64_t(physical)*p.compressed_page_stride),uint64_t(p.compressed_bs)*128*2};
          if(cache_overlap(raw_write,read)||cache_overlap(pos_write,read)||
              cache_overlap(qsa_write_range(p,writer,false),read))fail(p.control,502);
        }
      }
    }
  }
}
#else
#endif
