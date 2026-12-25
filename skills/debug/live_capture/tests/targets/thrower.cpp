// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Linux C++ throw target: catch throw must name fake_gpu_free (copied from the laiath_gpu_free FFI repro).
#include <stdexcept>
#include <cstdio>
extern "C" __attribute__((noinline)) void fake_gpu_free(void* p) {
    fprintf(stderr, "fake_gpu_free(%p) throwing\n", p);
    throw std::runtime_error("device lost in fake_gpu_free");
}
int main() {
    fake_gpu_free(nullptr);
    return 0;
}
