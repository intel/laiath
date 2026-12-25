// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once
// ESIMD kernel DLL export/import macros
// When building the DLL (BUILD_ESIMD_KERNEL_LIB defined), exports symbols.
// When building the PYD (BUILD_ESIMD_KERNEL_LIB NOT defined), imports symbols.

#ifdef BUILD_ESIMD_KERNEL_LIB
  #define ESIMD_API __declspec(dllexport)
#else
  #define ESIMD_API __declspec(dllimport)
#endif
