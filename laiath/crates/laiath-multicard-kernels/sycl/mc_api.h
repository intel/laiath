// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Export macro of the laiath_mc_kernels library. The library is compiled with
// -fvisibility=hidden, so only entries marked LAIATH_MC_API are exported; the
// Linux arm is required (laiath-kernels' LAIATH_API has none and would stay
// hidden here). LAIATH_MC_BUILDING_DLL is set by this crate's build.rs only,
// so laiath-kernels headers included by MC TUs keep LAIATH_API = dllimport.
#ifdef _WIN32
  #ifdef LAIATH_MC_BUILDING_DLL
    #define LAIATH_MC_API __declspec(dllexport)
  #else
    #define LAIATH_MC_API __declspec(dllimport)
  #endif
#else
  #define LAIATH_MC_API __attribute__((visibility("default")))
#endif
