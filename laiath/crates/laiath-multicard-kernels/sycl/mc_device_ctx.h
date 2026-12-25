// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Multi-card (2xB70 TP+EP) per-card peer state and the shared multi-device context (KD1; KDLL-1b2 split).
//
// Owned by mc_peer.cpp (creation, comm list, events, push / wait / reduce). The generic execution state of a card
// (queue, allocations, scratch, staging, per-TU ext list) is a LaiathExecCtx (laiath-kernels exec_ctx.h) that
// mc_peer.cpp creates and releases through the laiath_exec_ctx C API only; this header holds the Level Zero peer
// fields. Part of the laiath_mc_kernels library (KDLL-1b3); nothing in this header is used by the single-card path.
//
// Level Zero types are the opaque handles SYCL's level_zero backend header declares; the loader functions are
// resolved at run time (same pattern as gpu_runtime.cpp `pfze`), so the build needs no Level Zero headers.
#pragma once

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>

#include <cstdint>
#include <deque>
#include <utility>
#include <vector>

// laiath-kernels' sycl/ (DEP_LAIATH_KERNELS_INCLUDE): LaiathExecCtx; no LaiathExecCtx field is read here.
#include "exec_ctx.h"

// The generic execution-context C API exported by laiath_kernels (gpu_runtime.cpp, `// BEGIN laiath_exec_ctx C
// API`): the only way mc_peer.cpp reaches a LaiathExecCtx. Resolved through laiath_kernels' import library.
extern "C" {
void* laiath_exec_ctx_create(void* queue, void* context, void* device);
int laiath_exec_ctx_bind(void* ctx);
void* laiath_exec_ctx_bound(void);
void* laiath_exec_ctx_queue(void* ctx);
int laiath_exec_ctx_flush_pending(void* ctx);
int laiath_exec_ctx_pending_copies(void* ctx);
void* laiath_exec_ctx_scratch(const char* key, size_t bytes, int* fresh);
int64_t laiath_exec_ctx_alloc_bytes(void* ctx);
void laiath_exec_ctx_release(void* ctx);
}

typedef struct _ze_event_pool_handle_t* ze_event_pool_handle_t;

// One per multi-card runtime: a sycl::context spanning the distinct devices of the rank list and
// the host-visible multi-device event pool E[rank][coll_id] (plan 2.1, 2.3).
struct McShared {
    std::vector<int> l0_idx;                  // per rank, as passed (a repeated index = Loopback)
    std::vector<sycl::device> rank_dev;       // per rank
    std::vector<ze_device_handle_t> rank_zdev;
    std::vector<sycl::device> uniq_dev;       // de-duplicated (RT-32)
    sycl::context* ctx = nullptr;
    ze_context_handle_t zctx = nullptr;
    bool loopback = false;                    // created from a repeated device index
    ze_event_pool_handle_t pool = nullptr;
    int n_ev = 0;                             // events per rank; E[r][k] = ev[r * n_ev + k]
    std::vector<ze_event_handle_t> ev;
};

// One per card, created and used on that card's worker thread only (never migrates threads).
struct McCard {
    LaiathExecCtx* exec = nullptr;            // generic execution context (laiath_exec_ctx_create on q_compute)
    int l0_idx = -1;
    McShared* shared = nullptr;
    sycl::device dev;
    ze_device_handle_t zdev = nullptr;
    sycl::queue* q_compute = nullptr;         // in-order, on shared->ctx; exec holds a handle copy of it
    ze_command_list_handle_t comm = nullptr;  // immediate list on this (source) device (not in-order, see ctx_create)
    uint32_t comm_ordinal = 0;
    bool comm_is_copy = false;
    // Compute-queue barrier events a push's copy waits on, kept alive until that push is known to
    // have completed (its E[rank][coll_id] observed signalled) so the runtime cannot recycle the
    // native event while the copy still waits on it. (coll_id, event).
    std::deque<std::pair<int, sycl::event>> held;
};
