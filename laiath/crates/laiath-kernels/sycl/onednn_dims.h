// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// onednn_dims.h — oneDNN descriptor / attribute builders over zero-padded dims.
//
// The oneDNN C++ wrappers memory::desc(const dims&, ...) and
// primitive_attr::set_scales/set_zero_points(..., const dims& groups, ...) pass
// dims.data() (a std::vector of 1-4 entries here) to C parameters typed
// `const dnnl_dims_t` (an array of DNNL_MAX_NDIMS = 12 entries). Static analysis
// treats that as a 12-entry read of a shorter buffer (Coverity "Out-of-bounds
// access"). These helpers copy the dims into a zero-filled DNNL_MAX_NDIMS array
// and call the same C entry point with the same ndims, so oneDNN reads exactly
// the same values and builds the same descriptor / attribute. Validation and
// error text match the C++ wrappers (dnnl.hpp memory::desc, set_scales).
//
// Memory objects and primitive execution (second Coverity pass): the C++
// wrappers dnnl::sycl_interop::make_memory(md, eng, kind, void*) and
// dnnl::memory(md, eng) go through a std::vector<void*> of handles, and
// dnnl::primitive::execute(stream, std::unordered_map<int, memory>) hashes
// every argument key with std::hash<int> (MSVC: a byte-wise FNV-1a over the
// key's object representation, the expression the analyzer reported as an
// out-of-bounds read in DimKeyHash before that hash was replaced). The helpers
// below call the same oneDNN C entry points with a single handle / a
// fixed-capacity argument array instead, so no vector of handles and no hashed
// argument map is built on our call paths. oneDNN receives the same handle,
// the same (arg, memory) pairs and the same argument count; argument order in
// the C array does not matter to dnnl_primitive_execute.
#pragma once

#include "oneapi/dnnl/dnnl.hpp"
#include "oneapi/dnnl/dnnl_sycl.h"

#include <initializer_list>
#include <utility>

namespace laiath_dnnl {

struct PaddedDims {
    dnnl_dims_t v{};  // DNNL_MAX_NDIMS entries, zero beyond n
    int n = 0;
    PaddedDims(const dnnl::memory::dims& d, int min_size = 0) {
        dnnl::memory::validate_dims(d, min_size);  // throws if > DNNL_MAX_NDIMS
        // Local bound on the copy (same limit validate_dims enforces), so the
        // index into the DNNL_MAX_NDIMS-entry array is checked where it is used.
        if (d.size() > (size_t)DNNL_MAX_NDIMS)
            throw dnnl::error(dnnl_invalid_arguments, "dimensions are invalid");
        n = (int)d.size();
        for (int i = 0; i < n && i < DNNL_MAX_NDIMS; ++i) v[i] = d[(size_t)i];
    }
    // Same pointer the C++ wrapper passes for an empty vector (nullptr).
    const dnnl_dim_t* ptr() const { return n ? v : nullptr; }
};

// = dnnl::memory::desc(dims, data_type, format_tag)
inline dnnl::memory::desc md(const dnnl::memory::dims& dims,
                             dnnl::memory::data_type dt,
                             dnnl::memory::format_tag tag) {
    const PaddedDims d(dims);
    dnnl_memory_desc_t c_md = nullptr;
    dnnl::error::wrap_c_api(
        dnnl_memory_desc_create_with_tag(&c_md, d.n, d.ptr(),
                                         dnnl::memory::convert_to_c(dt),
                                         dnnl::memory::convert_to_c(tag)),
        "could not construct a memory descriptor using a format tag");
    return dnnl::memory::desc(c_md);
}

// = dnnl::memory::desc(dims, data_type, strides)
inline dnnl::memory::desc md(const dnnl::memory::dims& dims,
                             dnnl::memory::data_type dt,
                             const dnnl::memory::dims& strides) {
    const PaddedDims d(dims);
    const PaddedDims s(strides, strides.empty() ? 0 : d.n);
    dnnl_memory_desc_t c_md = nullptr;
    dnnl::error::wrap_c_api(
        dnnl_memory_desc_create_with_strides(&c_md, d.n, d.ptr(),
                                             dnnl::memory::convert_to_c(dt),
                                             s.ptr()),
        "could not construct a memory descriptor using strides");
    return dnnl::memory::desc(c_md);
}

// = attr.set_scales(arg, mask, groups, data_type) (is_on_host = false,
//   qmode = static_sazp: the C++ wrapper defaults)
inline void set_scales(dnnl::primitive_attr& attr, int arg, int mask,
                       const dnnl::memory::dims& groups,
                       dnnl::memory::data_type dt) {
    const PaddedDims g(groups);
    dnnl::error::wrap_c_api(
        dnnl_primitive_attr_set_scales_v3(attr.get(), arg, mask, g.n, g.ptr(),
                                          dnnl::memory::convert_to_c(dt),
                                          /*is_on_host=*/0,
                                          dnnl_quantization_mode_static_sazp),
        "could not set scales primitive attribute");
}

// = attr.set_zero_points(arg, mask, groups, data_type) (is_on_host = false)
inline void set_zero_points(dnnl::primitive_attr& attr, int arg, int mask,
                            const dnnl::memory::dims& groups,
                            dnnl::memory::data_type dt) {
    const PaddedDims g(groups);
    dnnl::error::wrap_c_api(
        dnnl_primitive_attr_set_zero_points_v2(attr.get(), arg, mask, g.n,
                                               g.ptr(),
                                               dnnl::memory::convert_to_c(dt),
                                               /*is_on_host=*/0),
        "could not set zero points primitive attribute");
}

// = dnnl::sycl_interop::make_memory(md, eng, memory_kind::usm, ptr): the C++
//   wrapper forwards {ptr} as a one-entry handle vector to
//   dnnl_sycl_interop_memory_create_v2; this is the single-handle C entry.
inline dnnl::memory usm_memory(const dnnl::memory::desc& md,
                               const dnnl::engine& eng, void* ptr) {
    dnnl_memory_t c_mem = nullptr;
    dnnl::error::wrap_c_api(
        dnnl_sycl_interop_memory_create(&c_mem, md.get(), eng.get(),
                                        dnnl_sycl_interop_usm, ptr),
        "could not create a memory");
    return dnnl::memory(c_mem);
}

// = dnnl::memory(md, eng): library-allocated buffer (DNNL_MEMORY_ALLOCATE).
inline dnnl::memory alloc_memory(const dnnl::memory::desc& md,
                                 const dnnl::engine& eng) {
    dnnl_memory_t c_mem = nullptr;
    dnnl::error::wrap_c_api(
        dnnl_memory_create(&c_mem, md.get(), eng.get(), DNNL_MEMORY_ALLOCATE),
        "could not create a memory object");
    return dnnl::memory(c_mem);
}

// = pd.scratchpad_desc() (primitive_desc_base::query_md(scratchpad_md, 0)),
//   without the wrapper's std::vector of valid query kinds.
inline dnnl::memory::desc scratchpad_desc(const dnnl::primitive_desc_base& pd) {
    const_dnnl_memory_desc_t c_md =
        dnnl_primitive_desc_query_md(pd.get(), dnnl_query_scratchpad_md, 0);
    if (!c_md) return dnnl::memory::desc();
    dnnl_memory_desc_t cloned = nullptr;
    dnnl::error::wrap_c_api(dnnl_memory_desc_clone(&cloned, c_md),
                            "could not clone a memory descriptor");
    return dnnl::memory::desc(cloned);
}

// Execute arguments: a fixed-capacity (arg, memory) list. Each memory is held
// by value until execute() so a temporary passed to add() stays alive (the
// role the std::unordered_map<int, memory> played). A repeated arg id keeps
// the first memory, as unordered_map::emplace / list-initialisation did.
class ExecArgs {
public:
    static constexpr int kMax = 8;
    ExecArgs() = default;
    ExecArgs(std::initializer_list<std::pair<int, dnnl::memory>> l) {
        for (const auto& a : l) add(a.first, a.second);
    }
    void add(int arg, const dnnl::memory& m) {
        for (int i = 0; i < n_; ++i)
            if (args_[i].arg == arg) return;
        if (n_ < 0 || n_ >= kMax)
            throw dnnl::error(dnnl_invalid_arguments,
                              "too many primitive execute arguments");
        mems_[n_] = m;
        args_[n_].arg = arg;
        args_[n_].memory = m.get(/*allow_empty=*/true);
        ++n_;
    }
    // = prim.execute(stream, args)
    void execute(const dnnl::primitive& prim, const dnnl::stream& s) const {
        dnnl::error::wrap_c_api(
            dnnl_primitive_execute(prim.get(), s.get(), n_, args_),
            "could not execute a primitive");
    }

private:
    dnnl::memory mems_[kMax];
    dnnl_exec_arg_t args_[kMax]{};
    int n_ = 0;
};

inline void execute(const dnnl::primitive& prim, const dnnl::stream& s,
                    const ExecArgs& args) {
    args.execute(prim, s);
}

}  // namespace laiath_dnnl
