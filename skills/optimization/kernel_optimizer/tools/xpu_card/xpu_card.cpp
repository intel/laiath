// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// xpu_card -- map SYCL/Level-Zero GPU device indices to Linux DRM cards.
//
// Why this exists: tools/lock_freq.sh and tools/lock_freq_checker.sh act on
// /sys/class/drm/card<N>, but a run selects its GPU by Level-Zero index
// (ZE_AFFINITY_MASK, contract `gpu_ids`, torch `xpu:<i>`). The two orders
// are NOT the same in general. Measured on the 2x Arc Pro B65 box
// (2026-11-04): xpu0 = PCI 0000:03:00.0 = card1, xpu1 = 0000:0a:00.0 = card0
// -- locking card0 there pins the clock of the OTHER card (confirmed by
// sampling act_freq of both cards while xmx_probe ran on xpu0: only card1
// was active). This tool resolves the mapping exactly, by PCI address.
//
// Output (one line per visible Level-Zero GPU, in SYCL index order; honours
// ZE_AFFINITY_MASK like every other probe):
//   XPU_CARD index=<i> pci=<dddd:bb:dd.f> devid=0x<id> card=<N|none> name="<name>"
// Usage:  tools/xpu_card/xpu_card.exe            (all visible GPUs)
//         tools/xpu_card/xpu_card.exe <index>    (just that index; exit 1 if absent)
// then:   tools/lock_freq.sh <mhz> <card>  /  FREQ_CARD=<card> tools/lock_freq_checker.sh ...
// Build:  bash build.sh   (icpx; host-only query, no device code target needed)

#include <sycl/sycl.hpp>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>

namespace fs = std::filesystem;

static std::string drm_card_for_pci(const std::string& pci) {
    for (int n = 0; n < 64; n++) {
        fs::path dev = "/sys/class/drm/card" + std::to_string(n) + "/device";
        std::error_code ec;
        if (!fs::exists(dev, ec)) continue;
        fs::path real = fs::canonical(dev, ec);
        if (!ec && real.filename().string() == pci) return std::to_string(n);
    }
    return "none";
}

int main(int argc, char** argv) {
    int want = (argc > 1) ? std::atoi(argv[1]) : -1;
    int idx = 0, found = 0;
    for (auto& p : sycl::platform::get_platforms()) {
        if (p.get_backend() != sycl::backend::ext_oneapi_level_zero) continue;
        for (auto& d : p.get_devices(sycl::info::device_type::gpu)) {
            std::string pci = d.has(sycl::aspect::ext_intel_pci_address)
                ? d.get_info<sycl::ext::intel::info::device::pci_address>() : "unknown";
            unsigned devid = d.has(sycl::aspect::ext_intel_device_id)
                ? d.get_info<sycl::ext::intel::info::device::device_id>() : 0;
            if (want < 0 || want == idx) {
                std::printf("XPU_CARD index=%d pci=%s devid=0x%x card=%s name=\"%s\"\n",
                            idx, pci.c_str(), devid, drm_card_for_pci(pci).c_str(),
                            d.get_info<sycl::info::device::name>().c_str());
                found++;
            }
            idx++;
        }
    }
    return found ? 0 : 1;
}
