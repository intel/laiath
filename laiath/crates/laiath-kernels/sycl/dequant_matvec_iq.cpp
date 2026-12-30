// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// IQ4_XS (ggml 23), IQ4_NL (ggml 20), IQ3_S (ggml 21) and IQ3_XXS (ggml 18) dequant kernels
// (task 11-10-qwen38-flash-next-iq2xs-s1-quality, plan.md s7 row K3).
//
// existing-entry-considered: the Q4_K/Q5_K/Q6_K matvec entries in
// esimd_dequant_matvec.cpp / dequant_matvec.cpp are per-format ESIMD/SIMT
// kernels with the block decoder inlined into the loop body, so there is no
// shared "decoder slot" to drop a new format into; the per-dtype FFI entry
// with the common `(weight, input, output, nrows, ncols)` signature IS the
// existing matvec entry contract that `QUANT_KERNELS` dispatches on. These
// three formats are codebook formats (16-entry non-linear table, 512-entry
// grid + sign bits), so the decoder is a per-lane table gather; this file
// therefore uses SIMT SYCL with SLM-resident tables instead of ESIMD
// block_load + vector select (ESIMD has no cheap register-indexed gather).
// The prefill GEMM reuses the existing pgq bf16 dequant + oneDNN path in
// prefill_gemm_quant.cpp (`laiath_onednn_prefill_dense_iq_f32in`, which calls
// `laiath_iq_dequant_launch` below) rather than a new GEMM.
//
// Work mapping (all three formats): one 16-lane sub-group per output row;
// each sub-group step consumes 256 weights (one IQ4_XS / IQ3_S super-block,
// or 8 IQ4_NL blocks); each lane decodes 16 weights as two 8-wide segments
// at columns c0 and c1 and accumulates in fp32. The row sum is a fixed-order
// sub-group reduction, so the result is run-to-run deterministic.
//
// Layout source: laiath-model/src/dequant_ref.rs (C-DEQ oracle, transcribed
// from llama.cpp ggml-common.h / ggml-quants.c); the IQ3_S grid below is the
// same 512-entry table, copied mechanically from that file.
//
// IQ3_XXS (ggml 18, 98 bytes per 256 weights: fp16 d, 64 B grid indices into
// the 256-entry IQ3_XXS grid, 32 B of 4-byte scale+sign words) is a variant of
// the same entries, not a new kernel family (reuse before new): every launcher
// here takes the format as a template parameter, so 18 adds an `IqFmt` value,
// its grid table, one `iq_decode16` arm and the dtype cases of the dispatch
// switches. Its lane mapping equals IQ3_S (lane owns 16 contiguous weights of
// one 32-weight unit). The 7-bit sign index expands to ggml `ksigns_iq2xs`,
// which is `k | parity(k) << 7`, computed with popcount instead of a table.
// Layout source: llama.cpp ggml-common.h `block_iq3_xxs` / `iq3xxs_grid` and
// ggml-quants.c `dequantize_row_iq3_xxs`; the grid was checked equal to the
// gguf-py `quants.IQ3_XXS` grid.

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <atomic>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <type_traits>
#include "ffi.h"

extern sycl::queue& get_queue();

namespace {

using bf16 = sycl::ext::oneapi::bfloat16;

enum class IqFmt : int { IQ3_XXS = 18, IQ4_NL = 20, IQ3_S = 21, IQ4_XS = 23 };

constexpr int IQ_SG = 16;          // sub-group size (lanes per row)
constexpr int IQ_STEP_ELEMS = 256; // weights per sub-group step
constexpr int IQ_GRID_N = 512;     // IQ3_S grid entries (largest grid)
constexpr int IQ_XXS_GRID_N = 256; // IQ3_XXS grid entries

template<IqFmt F> struct IqTraits;
template<> struct IqTraits<IqFmt::IQ3_XXS> { static constexpr int BE = 256; static constexpr int BB = 98;  };
template<> struct IqTraits<IqFmt::IQ4_NL> { static constexpr int BE = 32;  static constexpr int BB = 18;  };
template<> struct IqTraits<IqFmt::IQ3_S>  { static constexpr int BE = 256; static constexpr int BB = 110; };
template<> struct IqTraits<IqFmt::IQ4_XS> { static constexpr int BE = 256; static constexpr int BB = 136; };

// SLM grid entries a format needs (0: no grid). Every kernel static_asserts
// that its work-group size divides this, so the fill copies a whole number of
// entries per work-item.
template<IqFmt F>
constexpr int iq_grid_entries() {
    return F == IqFmt::IQ3_S ? IQ_GRID_N : (F == IqFmt::IQ3_XXS ? IQ_XXS_GRID_N : 0);
}
// SLM accessor size (a zero-size local accessor is avoided).
template<IqFmt F>
constexpr size_t iq_grid_slm_n() {
    return iq_grid_entries<F>() > 0 ? (size_t)iq_grid_entries<F>() : 1;
}

constexpr int8_t IQ_KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

constexpr uint32_t IQ_IQ3S_GRID[IQ_GRID_N] = {
    0x01010101u, 0x01010103u, 0x01010105u, 0x0101010bu, 0x0101010fu, 0x01010301u, 0x01010303u, 0x01010305u,
    0x01010309u, 0x0101030du, 0x01010501u, 0x01010503u, 0x0101050bu, 0x01010707u, 0x01010901u, 0x01010905u,
    0x0101090bu, 0x0101090fu, 0x01010b03u, 0x01010b07u, 0x01010d01u, 0x01010d05u, 0x01010f03u, 0x01010f09u,
    0x01010f0fu, 0x01030101u, 0x01030103u, 0x01030105u, 0x01030109u, 0x01030301u, 0x01030303u, 0x0103030bu,
    0x01030501u, 0x01030507u, 0x0103050fu, 0x01030703u, 0x0103070bu, 0x01030909u, 0x01030d03u, 0x01030d0bu,
    0x01030f05u, 0x01050101u, 0x01050103u, 0x0105010bu, 0x0105010fu, 0x01050301u, 0x01050307u, 0x0105030du,
    0x01050503u, 0x0105050bu, 0x01050701u, 0x01050709u, 0x01050905u, 0x0105090bu, 0x0105090fu, 0x01050b03u,
    0x01050b07u, 0x01050f01u, 0x01050f07u, 0x01070107u, 0x01070303u, 0x0107030bu, 0x01070501u, 0x01070505u,
    0x01070703u, 0x01070707u, 0x0107070du, 0x01070909u, 0x01070b01u, 0x01070b05u, 0x01070d0fu, 0x01070f03u,
    0x01070f0bu, 0x01090101u, 0x01090307u, 0x0109030fu, 0x01090503u, 0x01090509u, 0x01090705u, 0x01090901u,
    0x01090907u, 0x01090b03u, 0x01090f01u, 0x010b0105u, 0x010b0109u, 0x010b0501u, 0x010b0505u, 0x010b050du,
    0x010b0707u, 0x010b0903u, 0x010b090bu, 0x010b090fu, 0x010b0d0du, 0x010b0f07u, 0x010d010du, 0x010d0303u,
    0x010d0307u, 0x010d0703u, 0x010d0b05u, 0x010d0f03u, 0x010f0101u, 0x010f0105u, 0x010f0109u, 0x010f0501u,
    0x010f0505u, 0x010f050du, 0x010f0707u, 0x010f0b01u, 0x010f0b09u, 0x03010101u, 0x03010103u, 0x03010105u,
    0x03010109u, 0x03010301u, 0x03010303u, 0x03010307u, 0x0301030bu, 0x0301030fu, 0x03010501u, 0x03010505u,
    0x03010703u, 0x03010709u, 0x0301070du, 0x03010b09u, 0x03010b0du, 0x03010d03u, 0x03010f05u, 0x03030101u,
    0x03030103u, 0x03030107u, 0x0303010du, 0x03030301u, 0x03030309u, 0x03030503u, 0x03030701u, 0x03030707u,
    0x03030903u, 0x03030b01u, 0x03030b05u, 0x03030f01u, 0x03030f0du, 0x03050101u, 0x03050305u, 0x0305030bu,
    0x0305030fu, 0x03050501u, 0x03050509u, 0x03050705u, 0x03050901u, 0x03050907u, 0x03050b0bu, 0x03050d01u,
    0x03050f05u, 0x03070103u, 0x03070109u, 0x0307010fu, 0x03070301u, 0x03070307u, 0x03070503u, 0x0307050fu,
    0x03070701u, 0x03070709u, 0x03070903u, 0x03070d05u, 0x03070f01u, 0x03090107u, 0x0309010bu, 0x03090305u,
    0x03090309u, 0x03090703u, 0x03090707u, 0x03090905u, 0x0309090du, 0x03090b01u, 0x03090b09u, 0x030b0103u,
    0x030b0301u, 0x030b0307u, 0x030b0503u, 0x030b0701u, 0x030b0705u, 0x030b0b03u, 0x030d0501u, 0x030d0509u,
    0x030d050fu, 0x030d0909u, 0x030d090du, 0x030f0103u, 0x030f0107u, 0x030f0301u, 0x030f0305u, 0x030f0503u,
    0x030f070bu, 0x030f0903u, 0x030f0d05u, 0x030f0f01u, 0x05010101u, 0x05010103u, 0x05010107u, 0x0501010bu,
    0x0501010fu, 0x05010301u, 0x05010305u, 0x05010309u, 0x0501030du, 0x05010503u, 0x05010507u, 0x0501050fu,
    0x05010701u, 0x05010705u, 0x05010903u, 0x05010907u, 0x0501090bu, 0x05010b01u, 0x05010b05u, 0x05010d0fu,
    0x05010f01u, 0x05010f07u, 0x05010f0bu, 0x05030101u, 0x05030105u, 0x05030301u, 0x05030307u, 0x0503030fu,
    0x05030505u, 0x0503050bu, 0x05030703u, 0x05030709u, 0x05030905u, 0x05030b03u, 0x05050103u, 0x05050109u,
    0x0505010fu, 0x05050503u, 0x05050507u, 0x05050701u, 0x0505070fu, 0x05050903u, 0x05050b07u, 0x05050b0fu,
    0x05050f03u, 0x05050f09u, 0x05070101u, 0x05070105u, 0x0507010bu, 0x05070303u, 0x05070505u, 0x05070509u,
    0x05070703u, 0x05070707u, 0x05070905u, 0x05070b01u, 0x05070d0du, 0x05090103u, 0x0509010fu, 0x05090501u,
    0x05090507u, 0x05090705u, 0x0509070bu, 0x05090903u, 0x05090f05u, 0x05090f0bu, 0x050b0109u, 0x050b0303u,
    0x050b0505u, 0x050b070fu, 0x050b0901u, 0x050b0b07u, 0x050b0f01u, 0x050d0101u, 0x050d0105u, 0x050d010fu,
    0x050d0503u, 0x050d0b0bu, 0x050d0d03u, 0x050f010bu, 0x050f0303u, 0x050f050du, 0x050f0701u, 0x050f0907u,
    0x050f0b01u, 0x07010105u, 0x07010303u, 0x07010307u, 0x0701030bu, 0x0701030fu, 0x07010505u, 0x07010703u,
    0x07010707u, 0x0701070bu, 0x07010905u, 0x07010909u, 0x0701090fu, 0x07010b03u, 0x07010d07u, 0x07010f03u,
    0x07030103u, 0x07030107u, 0x0703010bu, 0x07030309u, 0x07030503u, 0x07030507u, 0x07030901u, 0x07030d01u,
    0x07030f05u, 0x07030f0du, 0x07050101u, 0x07050305u, 0x07050501u, 0x07050705u, 0x07050709u, 0x07050b01u,
    0x07070103u, 0x07070301u, 0x07070309u, 0x07070503u, 0x07070507u, 0x0707050fu, 0x07070701u, 0x07070903u,
    0x07070907u, 0x0707090fu, 0x07070b0bu, 0x07070f07u, 0x07090107u, 0x07090303u, 0x0709030du, 0x07090505u,
    0x07090703u, 0x07090b05u, 0x07090d01u, 0x07090d09u, 0x070b0103u, 0x070b0301u, 0x070b0305u, 0x070b050bu,
    0x070b0705u, 0x070b0909u, 0x070b0b0du, 0x070b0f07u, 0x070d030du, 0x070d0903u, 0x070f0103u, 0x070f0107u,
    0x070f0501u, 0x070f0505u, 0x070f070bu, 0x09010101u, 0x09010109u, 0x09010305u, 0x09010501u, 0x09010509u,
    0x0901050fu, 0x09010705u, 0x09010903u, 0x09010b01u, 0x09010f01u, 0x09030105u, 0x0903010fu, 0x09030303u,
    0x09030307u, 0x09030505u, 0x09030701u, 0x0903070bu, 0x09030907u, 0x09030b03u, 0x09030b0bu, 0x09050103u,
    0x09050107u, 0x09050301u, 0x0905030bu, 0x09050503u, 0x09050707u, 0x09050901u, 0x09050b0fu, 0x09050d05u,
    0x09050f01u, 0x09070109u, 0x09070303u, 0x09070307u, 0x09070501u, 0x09070505u, 0x09070703u, 0x0907070bu,
    0x09090101u, 0x09090105u, 0x09090509u, 0x0909070fu, 0x09090901u, 0x09090f03u, 0x090b010bu, 0x090b010fu,
    0x090b0503u, 0x090b0d05u, 0x090d0307u, 0x090d0709u, 0x090d0d01u, 0x090f0301u, 0x090f030bu, 0x090f0701u,
    0x090f0907u, 0x090f0b03u, 0x0b010105u, 0x0b010301u, 0x0b010309u, 0x0b010505u, 0x0b010901u, 0x0b010909u,
    0x0b01090fu, 0x0b010b05u, 0x0b010d0du, 0x0b010f09u, 0x0b030103u, 0x0b030107u, 0x0b03010bu, 0x0b030305u,
    0x0b030503u, 0x0b030705u, 0x0b030f05u, 0x0b050101u, 0x0b050303u, 0x0b050507u, 0x0b050701u, 0x0b05070du,
    0x0b050b07u, 0x0b070105u, 0x0b07010fu, 0x0b070301u, 0x0b07050fu, 0x0b070909u, 0x0b070b03u, 0x0b070d0bu,
    0x0b070f07u, 0x0b090103u, 0x0b090109u, 0x0b090501u, 0x0b090705u, 0x0b09090du, 0x0b0b0305u, 0x0b0b050du,
    0x0b0b0b03u, 0x0b0b0b07u, 0x0b0d0905u, 0x0b0f0105u, 0x0b0f0109u, 0x0b0f0505u, 0x0d010303u, 0x0d010307u,
    0x0d01030bu, 0x0d010703u, 0x0d010707u, 0x0d010d01u, 0x0d030101u, 0x0d030501u, 0x0d03050fu, 0x0d030d09u,
    0x0d050305u, 0x0d050709u, 0x0d050905u, 0x0d050b0bu, 0x0d050d05u, 0x0d050f01u, 0x0d070101u, 0x0d070309u,
    0x0d070503u, 0x0d070901u, 0x0d09050bu, 0x0d090907u, 0x0d090d05u, 0x0d0b0101u, 0x0d0b0107u, 0x0d0b0709u,
    0x0d0b0d01u, 0x0d0d010bu, 0x0d0d0901u, 0x0d0f0303u, 0x0d0f0307u, 0x0f010101u, 0x0f010109u, 0x0f01010fu,
    0x0f010501u, 0x0f010505u, 0x0f01070du, 0x0f010901u, 0x0f010b09u, 0x0f010d05u, 0x0f030105u, 0x0f030303u,
    0x0f030509u, 0x0f030907u, 0x0f03090bu, 0x0f050103u, 0x0f050109u, 0x0f050301u, 0x0f05030du, 0x0f050503u,
    0x0f050701u, 0x0f050b03u, 0x0f070105u, 0x0f070705u, 0x0f07070bu, 0x0f070b07u, 0x0f090103u, 0x0f09010bu,
    0x0f090307u, 0x0f090501u, 0x0f090b01u, 0x0f0b0505u, 0x0f0b0905u, 0x0f0d0105u, 0x0f0d0703u, 0x0f0f0101u,
};

// IQ3_XXS grid (llama.cpp ggml-common.h `iq3xxs_grid`, 256 x 4 bytes of {4..62}).
constexpr uint32_t IQ_IQ3XXS_GRID[IQ_XXS_GRID_N] = {
    0x04040404u, 0x04040414u, 0x04040424u, 0x04040c0cu, 0x04040c1cu, 0x04040c3eu, 0x04041404u, 0x04041414u,
    0x04041c0cu, 0x04042414u, 0x04043e1cu, 0x04043e2cu, 0x040c040cu, 0x040c041cu, 0x040c0c04u, 0x040c0c14u,
    0x040c140cu, 0x040c142cu, 0x040c1c04u, 0x040c1c14u, 0x040c240cu, 0x040c2c24u, 0x040c3e04u, 0x04140404u,
    0x04140414u, 0x04140424u, 0x04140c0cu, 0x04141404u, 0x04141414u, 0x04141c0cu, 0x04141c1cu, 0x04141c3eu,
    0x04142c0cu, 0x04142c3eu, 0x04143e2cu, 0x041c040cu, 0x041c043eu, 0x041c0c04u, 0x041c0c14u, 0x041c142cu,
    0x041c3e04u, 0x04240c1cu, 0x04241c3eu, 0x04242424u, 0x04242c3eu, 0x04243e1cu, 0x04243e2cu, 0x042c040cu,
    0x042c043eu, 0x042c1c14u, 0x042c2c14u, 0x04341c2cu, 0x04343424u, 0x043e0c04u, 0x043e0c24u, 0x043e0c34u,
    0x043e241cu, 0x043e340cu, 0x0c04040cu, 0x0c04041cu, 0x0c040c04u, 0x0c040c14u, 0x0c04140cu, 0x0c04141cu,
    0x0c041c04u, 0x0c041c14u, 0x0c041c24u, 0x0c04243eu, 0x0c042c04u, 0x0c0c0404u, 0x0c0c0414u, 0x0c0c0c0cu,
    0x0c0c1404u, 0x0c0c1414u, 0x0c14040cu, 0x0c14041cu, 0x0c140c04u, 0x0c140c14u, 0x0c14140cu, 0x0c141c04u,
    0x0c143e14u, 0x0c1c0404u, 0x0c1c0414u, 0x0c1c1404u, 0x0c1c1c0cu, 0x0c1c2434u, 0x0c1c3434u, 0x0c24040cu,
    0x0c24042cu, 0x0c242c04u, 0x0c2c1404u, 0x0c2c1424u, 0x0c2c2434u, 0x0c2c3e0cu, 0x0c34042cu, 0x0c3e1414u,
    0x0c3e2404u, 0x14040404u, 0x14040414u, 0x14040c0cu, 0x14040c1cu, 0x14041404u, 0x14041414u, 0x14041434u,
    0x14041c0cu, 0x14042414u, 0x140c040cu, 0x140c041cu, 0x140c042cu, 0x140c0c04u, 0x140c0c14u, 0x140c140cu,
    0x140c1c04u, 0x140c341cu, 0x140c343eu, 0x140c3e04u, 0x14140404u, 0x14140414u, 0x14140c0cu, 0x14140c3eu,
    0x14141404u, 0x14141414u, 0x14141c3eu, 0x14142404u, 0x14142c2cu, 0x141c040cu, 0x141c0c04u, 0x141c0c24u,
    0x141c3e04u, 0x141c3e24u, 0x14241c2cu, 0x14242c1cu, 0x142c041cu, 0x142c143eu, 0x142c240cu, 0x142c3e24u,
    0x143e040cu, 0x143e041cu, 0x143e0c34u, 0x143e242cu, 0x1c04040cu, 0x1c040c04u, 0x1c040c14u, 0x1c04140cu,
    0x1c04141cu, 0x1c042c04u, 0x1c04342cu, 0x1c043e14u, 0x1c0c0404u, 0x1c0c0414u, 0x1c0c1404u, 0x1c0c1c0cu,
    0x1c0c2424u, 0x1c0c2434u, 0x1c14040cu, 0x1c14041cu, 0x1c140c04u, 0x1c14142cu, 0x1c142c14u, 0x1c143e14u,
    0x1c1c0c0cu, 0x1c1c1c1cu, 0x1c241c04u, 0x1c24243eu, 0x1c243e14u, 0x1c2c0404u, 0x1c2c0434u, 0x1c2c1414u,
    0x1c2c2c2cu, 0x1c340c24u, 0x1c341c34u, 0x1c34341cu, 0x1c3e1c1cu, 0x1c3e3404u, 0x24040424u, 0x24040c3eu,
    0x24041c2cu, 0x24041c3eu, 0x24042c1cu, 0x24042c3eu, 0x240c3e24u, 0x24141404u, 0x24141c3eu, 0x24142404u,
    0x24143404u, 0x24143434u, 0x241c043eu, 0x241c242cu, 0x24240424u, 0x24242c0cu, 0x24243424u, 0x242c142cu,
    0x242c241cu, 0x242c3e04u, 0x243e042cu, 0x243e0c04u, 0x243e0c14u, 0x243e1c04u, 0x2c040c14u, 0x2c04240cu,
    0x2c043e04u, 0x2c0c0404u, 0x2c0c0434u, 0x2c0c1434u, 0x2c0c2c2cu, 0x2c140c24u, 0x2c141c14u, 0x2c143e14u,
    0x2c1c0414u, 0x2c1c2c1cu, 0x2c240c04u, 0x2c24141cu, 0x2c24143eu, 0x2c243e14u, 0x2c2c0414u, 0x2c2c1c0cu,
    0x2c342c04u, 0x2c3e1424u, 0x2c3e2414u, 0x34041424u, 0x34042424u, 0x34042434u, 0x34043424u, 0x340c140cu,
    0x340c340cu, 0x34140c3eu, 0x34143424u, 0x341c1c04u, 0x341c1c34u, 0x34242424u, 0x342c042cu, 0x342c2c14u,
    0x34341c1cu, 0x343e041cu, 0x343e140cu, 0x3e04041cu, 0x3e04042cu, 0x3e04043eu, 0x3e040c04u, 0x3e041c14u,
    0x3e042c14u, 0x3e0c1434u, 0x3e0c2404u, 0x3e140c14u, 0x3e14242cu, 0x3e142c14u, 0x3e1c0404u, 0x3e1c0c2cu,
    0x3e1c1c1cu, 0x3e1c3404u, 0x3e24140cu, 0x3e24240cu, 0x3e2c0404u, 0x3e2c0414u, 0x3e2c1424u, 0x3e341c04u,
};

inline float iq_ld_f16(const uint8_t* p) {
    uint16_t u = (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
    return (float)sycl::bit_cast<sycl::half>(u);
}

template<IqFmt F>
inline size_t iq_row_bytes(int ncols) {
    return (size_t)(ncols / IqTraits<F>::BE) * (size_t)IqTraits<F>::BB;
}

template<IqFmt F>
inline int iq_steps(int ncols) {
    // IQ4_NL: 8 blocks of 32 per step, last step may be partial.
    return (ncols + IQ_STEP_ELEMS - 1) / IQ_STEP_ELEMS;
}

// Copy the codebook tables into SLM. WG must divide the format's grid so every
// work-item copies the same number of entries (static_assert at the kernel).
template<IqFmt F, int WG>
inline void iq_fill_tables(int lid, float* kv, uint32_t* grid) {
    if (lid < 16) kv[lid] = (float)IQ_KVALUES_IQ4NL[lid];
    if constexpr (F == IqFmt::IQ3_S) {
#pragma unroll
        for (int i = 0; i < IQ_GRID_N / WG; ++i) grid[i * WG + lid] = IQ_IQ3S_GRID[i * WG + lid];
    } else if constexpr (F == IqFmt::IQ3_XXS) {
#pragma unroll
        for (int i = 0; i < IQ_XXS_GRID_N / WG; ++i) grid[i * WG + lid] = IQ_IQ3XXS_GRID[i * WG + lid];
    }
}

// Decode the 16 weights owned by `lane` in sub-group step `step` of one row.
// Writes w[0..8) for columns [c0, c0+8) and w[8..16) for [c1, c1+8).
// Returns false when the lane has no weights (IQ4_NL tail step).
template<IqFmt F>
inline bool iq_decode16(const uint8_t* row, int ncols, int step, int lane,
                        const float* kv, const uint32_t* grid,
                        float w[16], int& c0, int& c1) {
    if constexpr (F == IqFmt::IQ4_XS) {
        const uint8_t* blk = row + (size_t)step * IqTraits<F>::BB;
        const float d = iq_ld_f16(blk);
        const uint32_t sh = (uint32_t)blk[2] | ((uint32_t)blk[3] << 8);
        const int ib = lane >> 1;
        const int j0 = (lane & 1) * 8;
        const uint32_t sl = blk[4 + (ib >> 1)];
        const int ls = (int)(((sl >> (4 * (ib & 1))) & 0xfu) | (((sh >> (2 * ib)) & 3u) << 4));
        const float dl = d * (float)(ls - 32);
        const uint8_t* qs = blk + 8 + ib * 16 + j0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t q = qs[i];
            w[i]     = dl * kv[q & 0xfu];
            w[8 + i] = dl * kv[q >> 4];
        }
        c0 = step * IQ_STEP_ELEMS + ib * 32 + j0;
        c1 = c0 + 16;
        return true;
    } else if constexpr (F == IqFmt::IQ4_NL) {
        const int nb = ncols / 32;
        const int b = step * 8 + (lane >> 1);
        if (b >= nb) return false;
        const uint8_t* blk = row + (size_t)b * IqTraits<F>::BB;
        const float d = iq_ld_f16(blk);
        const int j0 = (lane & 1) * 8;
        const uint8_t* qs = blk + 2 + j0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t q = qs[i];
            w[i]     = d * kv[q & 0xfu];
            w[8 + i] = d * kv[q >> 4];
        }
        c0 = b * 32 + j0;
        c1 = c0 + 16;
        return true;
    } else if constexpr (F == IqFmt::IQ3_XXS) {
        // Block: d (2 B) | qs[64] grid indices, 8 per 32-weight unit | 8 x u32 scale+sign words.
        // Word bits: 4 x 7-bit sign indices (one per 8 weights), top 4 bits the unit scale.
        // Same arithmetic order as ggml dequantize_row_iq3_xxs (bit-identical f32 weights).
        const uint8_t* blk = row + (size_t)step * IqTraits<F>::BB;
        const float d = iq_ld_f16(blk);
        const int u = lane >> 1;          // 32-weight unit ib32
        const uint8_t* ss = blk + 66 + 4 * u;
        const uint32_t aux = (uint32_t)ss[0] | ((uint32_t)ss[1] << 8) | ((uint32_t)ss[2] << 16) | ((uint32_t)ss[3] << 24);
        const float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
        const uint8_t* qs = blk + 2 + 8 * u;
        const int lbase = (lane & 1) * 2;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int l = lbase + k;
            const uint32_t s7 = (aux >> (7 * l)) & 127u;
            const uint32_t sg = s7 | ((sycl::popcount(s7) & 1u) << 7);   // ksigns_iq2xs[s7]
            const uint32_t g1 = grid[qs[2 * l]];
            const uint32_t g2 = grid[qs[2 * l + 1]];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float va = db * (float)((g1 >> (8 * j)) & 0xffu);
                const float vc = db * (float)((g2 >> (8 * j)) & 0xffu);
                w[k * 8 + j]     = ((sg >> j) & 1u)       ? -va : va;
                w[k * 8 + 4 + j] = ((sg >> (j + 4)) & 1u) ? -vc : vc;
            }
        }
        c0 = step * IQ_STEP_ELEMS + u * 32 + (lane & 1) * 16;
        c1 = c0 + 8;
        return true;
    } else {  // IQ3_S
        const uint8_t* blk = row + (size_t)step * IqTraits<F>::BB;
        const float d = iq_ld_f16(blk);
        const int u = lane >> 1;          // 32-weight unit: pair = u>>1, half = u&1
        const int pair = u >> 1;
        const int half = u & 1;
        const uint32_t sc = blk[106 + pair];
        const float db = d * (float)(1u + 2u * ((sc >> (4 * half)) & 0xfu));
        const int q0 = pair * 16 + half * 8;
        const int s0 = pair * 8 + half * 4;
        const uint32_t h = blk[66 + u];   // qh[pair*2 + half]
        const int lbase = (lane & 1) * 2;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int l = lbase + k;
            const uint32_t i1 = (uint32_t)blk[2 + q0 + 2 * l]     | ((h << (8 - 2 * l)) & 256u);
            const uint32_t i2 = (uint32_t)blk[2 + q0 + 2 * l + 1] | ((h << (7 - 2 * l)) & 256u);
            const uint32_t g1 = grid[i1];
            const uint32_t g2 = grid[i2];
            const uint32_t sg = blk[74 + s0 + l];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float a = (float)((g1 >> (8 * j)) & 0xffu);
                const float c = (float)((g2 >> (8 * j)) & 0xffu);
                const float va = db * a;
                const float vc = db * c;
                w[k * 8 + j]     = ((sg >> j) & 1u)       ? -va : va;
                w[k * 8 + 4 + j] = ((sg >> (j + 4)) & 1u) ? -vc : vc;
            }
        }
        c0 = step * IQ_STEP_ELEMS + u * 32 + (lane & 1) * 16;
        c1 = c0 + 8;
        return true;
    }
}

// ---------------------------------------------------------------------------
// Decode GEMV: y[nrows] = dequant(W[nrows, ncols]) @ x[ncols], fp32 in/out.
// ---------------------------------------------------------------------------
template<IqFmt F, int ROWS>
struct IqGemvKernel {
    static constexpr int WG = ROWS * IQ_SG;
    static_assert(ROWS >= 1 && WG <= IQ_GRID_N && IQ_GRID_N % WG == 0 && iq_grid_entries<F>() % WG == 0,
                  "IqGemvKernel: work-group size ROWS*16 must divide the IQ3_S (512) and IQ3_XXS (256) grids");

    const uint8_t* w;
    const float* x;
    float* y;
    int nrows, ncols;
    sycl::local_accessor<float, 1> kv_slm;
    sycl::local_accessor<uint32_t, 1> grid_slm;

    [[sycl::reqd_sub_group_size(IQ_SG)]] void operator()(sycl::nd_item<1> it) const {
        const int lid = (int)it.get_local_id(0);
        float* kv = kv_slm.template get_multi_ptr<sycl::access::decorated::no>().get();
        uint32_t* grid = grid_slm.template get_multi_ptr<sycl::access::decorated::no>().get();
        iq_fill_tables<F, WG>(lid, kv, grid);
        sycl::group_barrier(it.get_group());

        auto sg = it.get_sub_group();
        const int lane = (int)sg.get_local_linear_id();
        const int row = (int)it.get_group(0) * ROWS + (int)sg.get_group_linear_id();
        float acc = 0.0f;
        if (row < nrows) {
            const uint8_t* rp = w + (size_t)row * iq_row_bytes<F>(ncols);
            const int nsteps = iq_steps<F>(ncols);
#pragma unroll 2
            for (int s = 0; s < nsteps; ++s) {
                float wv[16];
                int c0, c1;
                if (!iq_decode16<F>(rp, ncols, s, lane, kv, grid, wv, c0, c1)) continue;
                float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    a0 = sycl::fma(wv[i], x[c0 + i], a0);
                    a1 = sycl::fma(wv[8 + i], x[c1 + i], a1);
                }
                acc += a0 + a1;
            }
        }
        acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (row < nrows && lane == 0) y[row] = acc;
    }
};

// ---------------------------------------------------------------------------
// KD-5d IQ4_XS decode GEMV (task 11-10-qwen38-flash-next-iq2xs-s1-perf,
// kd/KD-5d-design.md). Reuse first: same entry, same signature, same lane
// mapping and per-lane arithmetic as IqGemvKernel<IQ4_XS> (lane owns sub-block
// ib = lane >> 1, half j0 = (lane & 1) * 8; wv = dl * kv[q]; two 8-long fma
// chains a0/a1; acc += a0 + a1 per step; fixed-order sub-group reduction), so
// every row's result is bit-identical to the base body. What changes is the
// memory side only: the 8-byte block header and the lane's 8 qs bytes are one
// 8-byte load each (instead of byte loads), x is read as four float4 loads per
// step and shared by the R rows of the sub-group, and the step loop is
// unrolled 4. Needs w 8-byte and x 16-byte aligned (checked by the launcher).
// ---------------------------------------------------------------------------
template<int R, int SGS>
struct IqXsGemvKernel {
    static_assert(R == 1 || R == 2, "IqXsGemvKernel: R rows per sub-group must be 1 or 2 (register budget)");
    static_assert(SGS >= 1 && SGS <= 16 && (SGS & (SGS - 1)) == 0,
                  "IqXsGemvKernel: SGS sub-groups per work-group must be a power of two <= 16");
    static constexpr int WG = SGS * IQ_SG;
    static constexpr int ROWS_PER_WG = R * SGS;
    static constexpr int BB = IqTraits<IqFmt::IQ4_XS>::BB;

    const uint8_t* w;
    const float* x;
    float* y;
    int nrows, ncols;
    sycl::local_accessor<float, 1> kv_slm;

    [[sycl::reqd_sub_group_size(IQ_SG)]] void operator()(sycl::nd_item<1> it) const {
        const int lid = (int)it.get_local_id(0);
        float* kv = kv_slm.template get_multi_ptr<sycl::access::decorated::no>().get();
        if (lid < 16) kv[lid] = (float)IQ_KVALUES_IQ4NL[lid];
        sycl::group_barrier(it.get_group());

        auto sg = it.get_sub_group();
        const int lane = (int)sg.get_local_linear_id();
        const int row0 = ((int)it.get_group(0) * SGS + (int)sg.get_group_linear_id()) * R;
        const int ib = lane >> 1;
        const int j0 = (lane & 1) * 8;
        const size_t rb = iq_row_bytes<IqFmt::IQ4_XS>(ncols);
        const int nsteps = ncols / IQ_STEP_ELEMS;  // iq_shape_ok: ncols % 256 == 0
        float acc[R];
#pragma unroll
        for (int r = 0; r < R; ++r) acc[r] = 0.0f;
#pragma unroll 4
        for (int s = 0; s < nsteps; ++s) {
            const int c0 = s * IQ_STEP_ELEMS + ib * 32 + j0;  // c1 = c0 + 16, as iq_decode16
            const sycl::vec<float, 4>* xp0 = reinterpret_cast<const sycl::vec<float, 4>*>(x + c0);
            const sycl::vec<float, 4>* xp1 = reinterpret_cast<const sycl::vec<float, 4>*>(x + c0 + 16);
            const sycl::vec<float, 4> x00 = xp0[0], x01 = xp0[1], x10 = xp1[0], x11 = xp1[1];
            const float xa[8] = {x00[0], x00[1], x00[2], x00[3], x01[0], x01[1], x01[2], x01[3]};
            const float xb[8] = {x10[0], x10[1], x10[2], x10[3], x11[0], x11[1], x11[2], x11[3]};
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int row = row0 + r;
                if (row < nrows) {
                    const uint8_t* blk = w + (size_t)row * rb + (size_t)s * BB;
                    // header: d (f16) | scales_h (u16) | scales_l[4]; qs[128] follows at +8
                    const sycl::vec<uint32_t, 2> hd = *reinterpret_cast<const sycl::vec<uint32_t, 2>*>(blk);
                    const sycl::vec<uint32_t, 2> qq =
                        *reinterpret_cast<const sycl::vec<uint32_t, 2>*>(blk + 8 + ib * 16 + j0);
                    const uint32_t h0 = hd[0], h1 = hd[1];
                    const float d = (float)sycl::bit_cast<sycl::half>((uint16_t)(h0 & 0xffffu));
                    const uint32_t sh = h0 >> 16;
                    const uint32_t sl = (h1 >> (8 * (ib >> 1))) & 0xffu;
                    const int ls = (int)(((sl >> (4 * (ib & 1))) & 0xfu) | (((sh >> (2 * ib)) & 3u) << 4));
                    const float dl = d * (float)(ls - 32);
                    float wv[16];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const uint32_t q = ((i < 4 ? qq[0] : qq[1]) >> (8 * (i & 3))) & 0xffu;
                        wv[i]     = dl * kv[q & 0xfu];
                        wv[8 + i] = dl * kv[q >> 4];
                    }
                    float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        a0 = sycl::fma(wv[i], xa[i], a0);
                        a1 = sycl::fma(wv[8 + i], xb[i], a1);
                    }
                    acc[r] += a0 + a1;
                }
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float v = sycl::reduce_over_group(sg, acc[r], sycl::plus<float>());
            if (row0 + r < nrows && lane == 0) y[row0 + r] = v;
        }
    }
};

// ---------------------------------------------------------------------------
// KD2 m-row decode GEMV (task 12-11-qwen38-flash-iq2-mtp, MTP verify of
// m = K + 1 <= 5 rows): Y[t, nrows] = dequant(W) @ X[t, ncols] for t < M.
//
// existing-entry-considered: the decode entries above take one activation
// row; the m-row callers (`quant_matvec_batched_g`) send m > 1 to the oneDNN
// bf16 GEMM, whose per-row result differs from the decode GEMV (bf16 rounding
// of x and w, other reduction order), so a verify row would not equal the AR
// decode row. Calling the decode entry m times keeps the bits but reads W m
// times. This kernel is IqGemvKernel with the activation dimension widened to
// M rows: the same lane mapping (one 16-lane sub-group per output row), the
// same `iq_decode16` weights, and for EVERY row t the same arithmetic as the
// decode body (two 8-long fma chains a0/a1 in i order, acc[t] += a0 + a1 per
// step in step order, fixed-order sub-group reduction), so row t of the
// output is bit-identical to the decode GEMV on X[t] (the KD-5d IQ4_XS
// variants are bit-identical to that body by construction, kd/KD-5d-design.md).
// W is decoded once per step for the M rows (one weight read for the M rows).
// ---------------------------------------------------------------------------
constexpr int IQ_MROW_MAX = 8;  // largest m of one launch (verify uses <= 5)

template<IqFmt F, int ROWS, int M>
struct IqGemvMKernel {
    static constexpr int WG = ROWS * IQ_SG;
    static_assert(ROWS >= 1 && WG <= IQ_GRID_N && IQ_GRID_N % WG == 0 && iq_grid_entries<F>() % WG == 0,
                  "IqGemvMKernel: work-group size ROWS*16 must divide the IQ3_S (512) and IQ3_XXS (256) grids");
    static_assert(M >= 2 && M <= IQ_MROW_MAX, "IqGemvMKernel: M rows must be in 2..IQ_MROW_MAX (m = 1 is the decode GEMV)");

    const uint8_t* w;
    const float* x;   // [M, ncols]
    float* y;         // [M, nrows]
    int nrows, ncols;
    sycl::local_accessor<float, 1> kv_slm;
    sycl::local_accessor<uint32_t, 1> grid_slm;

    [[sycl::reqd_sub_group_size(IQ_SG)]] void operator()(sycl::nd_item<1> it) const {
        const int lid = (int)it.get_local_id(0);
        float* kv = kv_slm.template get_multi_ptr<sycl::access::decorated::no>().get();
        uint32_t* grid = grid_slm.template get_multi_ptr<sycl::access::decorated::no>().get();
        iq_fill_tables<F, WG>(lid, kv, grid);
        sycl::group_barrier(it.get_group());

        auto sg = it.get_sub_group();
        const int lane = (int)sg.get_local_linear_id();
        const int row = (int)it.get_group(0) * ROWS + (int)sg.get_group_linear_id();
        float acc[M];
#pragma unroll
        for (int t = 0; t < M; ++t) acc[t] = 0.0f;
        if (row < nrows) {
            const uint8_t* rp = w + (size_t)row * iq_row_bytes<F>(ncols);
            const int nsteps = iq_steps<F>(ncols);
#pragma unroll 2
            for (int s = 0; s < nsteps; ++s) {
                float wv[16];
                int c0, c1;
                if (!iq_decode16<F>(rp, ncols, s, lane, kv, grid, wv, c0, c1)) continue;
#pragma unroll
                for (int t = 0; t < M; ++t) {
                    const float* xt = x + (size_t)t * ncols;
                    float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        a0 = sycl::fma(wv[i], xt[c0 + i], a0);
                        a1 = sycl::fma(wv[8 + i], xt[c1 + i], a1);
                    }
                    acc[t] += a0 + a1;
                }
            }
        }
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const float v = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
            if (row < nrows && lane == 0) y[(size_t)t * nrows + row] = v;
        }
    }
};

// ---------------------------------------------------------------------------
// IQ4_XS m-row decode GEMV with the KD-5d memory side (task 12-11-qwen38-flash-
// iq2-mtp, perf round, hotspot 1: the MTP verify trunk at m = 3). Reuse first:
// the per-row arithmetic is IqXsGemvKernel<1, SGS> (one 16-lane sub-group per
// output row; lane owns sub-block ib = lane >> 1, half j0 = (lane & 1) * 8;
// wv = dl * kv[q]; two 8-long fma chains a0 / a1 in i order; acc[t] += a0 + a1
// per step in step order; fixed-order sub-group reduction), which is
// bit-identical to the base decode body (kd/KD-5d-design.md), so row t of the
// output is bit-identical to the decode GEMV on X[t] whichever decode tier
// (base / r1 / r2) serves that shape. What IqGemvMKernel<IQ4_XS> changes here:
// the 8-byte block header and the lane's 8 qs bytes are one 8-byte load each
// (instead of byte loads through iq_decode16), wv is formed once per step for
// the M rows, and each row's x is four float4 loads. Needs w 8-byte and x
// 16-byte aligned (ncols % 256 == 0 keeps every row of x aligned); the launcher
// checks and keeps IqGemvMKernel otherwise. R output rows per sub-group (as
// KD-5d r2) share each x load: x is ~7.5x the weight bytes per output row and
// per activation row, so at M > 1 the x reads, not W, bound the narrow wide-K
// shapes (ssm_out); per-row arithmetic is unchanged by R. No SLM beyond the
// 16-entry table (one barrier, before any early exit), no atomics; a row past
// nrows does no load and no store.
// ---------------------------------------------------------------------------
// Perf round t207: R = 4 added (x is loaded once per step for 4 output rows instead of 2, halving the
// per-weight-byte L1 x traffic that bounds M = 3 at 311 GB/s; wv[4][16] = 64 floats/lane, no spill in
// the 128-GRF build). Per-row arithmetic is unchanged by R (bit-identical rows for every R).
template<int M, int R, int SGS>
struct IqXsGemvMKernel {
    static_assert(M >= 2 && M <= IQ_MROW_MAX, "IqXsGemvMKernel: M rows must be in 2..IQ_MROW_MAX (m = 1 is the decode GEMV)");
    static_assert(R == 1 || R == 2 || R == 4, "IqXsGemvMKernel: R rows per sub-group must be 1, 2 or 4 (register budget)");
    static_assert(SGS >= 1 && SGS <= 16 && (SGS & (SGS - 1)) == 0,
                  "IqXsGemvMKernel: SGS sub-groups per work-group must be a power of two <= 16");
    static constexpr int WG = SGS * IQ_SG;
    static constexpr int ROWS_PER_WG = R * SGS;
    static constexpr int BB = IqTraits<IqFmt::IQ4_XS>::BB;

    const uint8_t* w;
    const float* x;   // [M, ncols]
    float* y;         // [M, nrows]
    int nrows, ncols;
    sycl::local_accessor<float, 1> kv_slm;

    [[sycl::reqd_sub_group_size(IQ_SG)]] void operator()(sycl::nd_item<1> it) const {
        const int lid = (int)it.get_local_id(0);
        float* kv = kv_slm.template get_multi_ptr<sycl::access::decorated::no>().get();
        if (lid < 16) kv[lid] = (float)IQ_KVALUES_IQ4NL[lid];
        sycl::group_barrier(it.get_group());

        auto sg = it.get_sub_group();
        const int lane = (int)sg.get_local_linear_id();
        const int row0 = ((int)it.get_group(0) * SGS + (int)sg.get_group_linear_id()) * R;
        const int ib = lane >> 1;
        const int j0 = (lane & 1) * 8;
        const size_t rb = iq_row_bytes<IqFmt::IQ4_XS>(ncols);
        const int nsteps = ncols / IQ_STEP_ELEMS;  // iq_shape_ok: ncols % 256 == 0
        float acc[R][M];
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int t = 0; t < M; ++t) acc[r][t] = 0.0f;
#pragma unroll 2
        for (int s = 0; s < nsteps; ++s) {
            float wv[R][16];
            bool live[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                live[r] = row0 + r < nrows;
                if (!live[r]) continue;
                const uint8_t* blk = w + (size_t)(row0 + r) * rb + (size_t)s * BB;
                // header: d (f16) | scales_h (u16) | scales_l[4]; qs[128] follows at +8
                const sycl::vec<uint32_t, 2> hd = *reinterpret_cast<const sycl::vec<uint32_t, 2>*>(blk);
                const sycl::vec<uint32_t, 2> qq =
                    *reinterpret_cast<const sycl::vec<uint32_t, 2>*>(blk + 8 + ib * 16 + j0);
                const uint32_t h0 = hd[0], h1 = hd[1];
                const float d = (float)sycl::bit_cast<sycl::half>((uint16_t)(h0 & 0xffffu));
                const uint32_t sh = h0 >> 16;
                const uint32_t sl = (h1 >> (8 * (ib >> 1))) & 0xffu;
                const int ls = (int)(((sl >> (4 * (ib & 1))) & 0xfu) | (((sh >> (2 * ib)) & 3u) << 4));
                const float dl = d * (float)(ls - 32);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t q = ((i < 4 ? qq[0] : qq[1]) >> (8 * (i & 3))) & 0xffu;
                    wv[r][i]     = dl * kv[q & 0xfu];
                    wv[r][8 + i] = dl * kv[q >> 4];
                }
            }
            const int c0 = s * IQ_STEP_ELEMS + ib * 32 + j0;  // c1 = c0 + 16, as iq_decode16
#pragma unroll
            for (int t = 0; t < M; ++t) {
                const float* xt = x + (size_t)t * ncols;
                const sycl::vec<float, 4>* xp0 = reinterpret_cast<const sycl::vec<float, 4>*>(xt + c0);
                const sycl::vec<float, 4>* xp1 = reinterpret_cast<const sycl::vec<float, 4>*>(xt + c0 + 16);
                const sycl::vec<float, 4> x00 = xp0[0], x01 = xp0[1], x10 = xp1[0], x11 = xp1[1];
                const float xa[8] = {x00[0], x00[1], x00[2], x00[3], x01[0], x01[1], x01[2], x01[3]};
                const float xb[8] = {x10[0], x10[1], x10[2], x10[3], x11[0], x11[1], x11[2], x11[3]};
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (!live[r]) continue;
                    float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        a0 = sycl::fma(wv[r][i], xa[i], a0);
                        a1 = sycl::fma(wv[r][8 + i], xb[i], a1);
                    }
                    acc[r][t] += a0 + a1;
                }
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int t = 0; t < M; ++t) {
                const float v = sycl::reduce_over_group(sg, acc[r][t], sycl::plus<float>());
                if (row0 + r < nrows && lane == 0) y[(size_t)t * nrows + row0 + r] = v;
            }
    }
};

// ---------------------------------------------------------------------------
// M = 4 (MTP verify) lean IQ4_XS m-row body (kernel_optimizer run ko-q4e-iq4xs-mrow-m4-r1, node 2).
// Same lane mapping and per-(row, t) arithmetic as IqXsGemvMKernel: lane owns sub-block ib = lane >> 1, half
// j0 = (lane & 1) * 8; wv = dl * kv[q]; a0 = 8-long fma chain over the lo nibbles with x[c0..c0+7] in i order,
// a1 = 8-long fma chain over the hi nibbles with x[c0+16..c0+23]; acc += a0 + a1 once per step in step order;
// same 16-lane reduce_over_group at the end -> rows bit-identical to IqXsGemvMKernel (and to the m = 1 decode
// entry). What changes is the live range: the two 8-weight halves are processed one after the other, so only 8
// decoded weights are live at a time and the packed bytes (2 words + dl per row) are kept instead of wv[R][16];
// that frees registers for wider R (more output rows sharing each x load). x is read as one 8-float load per
// (t, half) and needs 32-byte alignment (checked by the dispatcher).
// ---------------------------------------------------------------------------
constexpr int IQ4XS_M4_SLOT_TARGET = 2048;  // resident sub-group slots of a B70 (32 Xe x 8 EU x 8 threads, std GRF)
constexpr int IQ4XS_M4_R_MAX = 5;           // widest R of the wave rule (R = 8 spills)
constexpr int IQ4XS_M4_R_MIN = 2;
constexpr int IQ4XS_M4_R_BIG = 4;           // R for nrows >= 65536 (lm_head)
constexpr int IQ4XS_M4_SGS = 8;             // sub-groups per WG

template<int M, int R, int SGS>
struct IqXsGemvMLeanKernel {
    static_assert(M >= 2 && M <= IQ_MROW_MAX, "IqXsGemvMLeanKernel: M rows must be in 2..IQ_MROW_MAX");
    static_assert(R >= 1 && R <= IQ4XS_M4_R_MAX, "IqXsGemvMLeanKernel: R must be 1..IQ4XS_M4_R_MAX (register budget)");
    static_assert(SGS >= 1 && SGS <= 16 && (SGS & (SGS - 1)) == 0, "IqXsGemvMLeanKernel: SGS power of two <= 16");
    static constexpr int WG = SGS * IQ_SG;
    static constexpr int ROWS_PER_WG = R * SGS;
    static constexpr int BB = IqTraits<IqFmt::IQ4_XS>::BB;

    const uint8_t* w;
    const float* x;   // [M, ncols]
    float* y;         // [M, nrows]
    int nrows, ncols;
    sycl::local_accessor<float, 1> kv_slm;

    [[sycl::reqd_sub_group_size(IQ_SG)]] void operator()(sycl::nd_item<1> it) const {
        const int lid = (int)it.get_local_id(0);
        float* kv = kv_slm.template get_multi_ptr<sycl::access::decorated::no>().get();
        if (lid < 16) kv[lid] = (float)IQ_KVALUES_IQ4NL[lid];
        sycl::group_barrier(it.get_group());

        auto sg = it.get_sub_group();
        const int lane = (int)sg.get_local_linear_id();
        const int row0 = ((int)it.get_group(0) * SGS + (int)sg.get_group_linear_id()) * R;
        const int ib = lane >> 1;
        const int j0 = (lane & 1) * 8;
        const size_t rb = iq_row_bytes<IqFmt::IQ4_XS>(ncols);
        const int nsteps = ncols / IQ_STEP_ELEMS;
        float acc[R][M];
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int t = 0; t < M; ++t) acc[r][t] = 0.0f;
#pragma unroll 2
        for (int s = 0; s < nsteps; ++s) {
            uint32_t q0[R], q1[R];
            float dl[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                // a row past nrows reads a clamped (valid) row; its result is never stored
                const int rr = row0 + r < nrows ? row0 + r : nrows - 1;
                const uint8_t* blk = w + (size_t)rr * rb + (size_t)s * BB;
                const sycl::vec<uint32_t, 2> hd = *reinterpret_cast<const sycl::vec<uint32_t, 2>*>(blk);
                const sycl::vec<uint32_t, 2> qq =
                    *reinterpret_cast<const sycl::vec<uint32_t, 2>*>(blk + 8 + ib * 16 + j0);
                const uint32_t h0 = hd[0], h1 = hd[1];
                const float d = (float)sycl::bit_cast<sycl::half>((uint16_t)(h0 & 0xffffu));
                const uint32_t sh = h0 >> 16;
                const uint32_t sl = (h1 >> (8 * (ib >> 1))) & 0xffu;
                const int ls = (int)(((sl >> (4 * (ib & 1))) & 0xfu) | (((sh >> (2 * ib)) & 3u) << 4));
                dl[r] = d * (float)(ls - 32);
                q0[r] = qq[0];
                q1[r] = qq[1];
            }
            const int c0 = s * IQ_STEP_ELEMS + ib * 32 + j0;
            float a0[R][M];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                float xv[M][8];
#pragma unroll
                for (int t = 0; t < M; ++t) {
                    const sycl::vec<float, 8> x8 =
                        *reinterpret_cast<const sycl::vec<float, 8>*>(x + (size_t)t * ncols + c0 + 16 * h);
#pragma unroll
                    for (int i = 0; i < 8; ++i) xv[t][i] = x8[i];
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    float wv[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const uint32_t q = ((i < 4 ? q0[r] : q1[r]) >> (8 * (i & 3))) & 0xffu;
                        wv[i] = dl[r] * kv[h == 0 ? (q & 0xfu) : (q >> 4)];
                    }
#pragma unroll
                    for (int t = 0; t < M; ++t) {
                        float a = 0.0f;
#pragma unroll
                        for (int i = 0; i < 8; ++i) a = sycl::fma(wv[i], xv[t][i], a);
                        if (h == 0) a0[r][t] = a;
                        else acc[r][t] += a0[r][t] + a;
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int t = 0; t < M; ++t) {
                const float v = sycl::reduce_over_group(sg, acc[r][t], sycl::plus<float>());
                if (row0 + r < nrows && lane == 0) y[(size_t)t * nrows + row0 + r] = v;
            }
    }
};

// ---------------------------------------------------------------------------
// M = 4 (MTP verify) ESIMD IQ4_XS m-row body (kernel_optimizer run ko-q4e-iq4xs-lean-r2, node 3, config
// WG_THREADS = 8, no lookahead), used for the R = 2..5 classes of iq4xs_m4_r (qkv 10240, q 12288, gate 6144,
// out 2560 x 6144, lm_head); the R = 1 class (nrows < 2048) keeps IqXsGemvMLeanKernel. One HW thread does the
// work of one IqXsGemvMLeanKernel sub-group: the 16 lanes become the 16 elements of simd<float, 16> vectors and
// element l owns sub-block ib = l >> 1, half j0 = (l & 1) * 8, exactly the lean lane mapping. Per element the math
// is the lean body's: dl = d * (ls - 32) in f32, wv = dl * kv[q] in f32 (kv from the same 16-entry SLM table),
// a0 / a1 = 8-long fused fma chains from 0.0f in i order over x[c0..c0+7] / x[c0+16..c0+23], acc += a0 + a1 once
// per step in step order, and the final 16 -> 1 sum is the halving tree (lanes i + 8, i + 4, i + 2, i + 1) of
// reduce_over_group on SIMD16 -> rows byte-identical to IqXsGemvMLeanKernel (and to the m = 1 decode entry). The
// gain is the explicit schedule: the qs bytes of a row-step are one 128-B block load and x arrives as one gather
// per (t, half), so more W bytes are in flight per thread than the SIMT body gets from IGC.
// A row past nrows reads the clamped row nrows - 1 and is never stored (nrows need not divide R * WGT).
// ---------------------------------------------------------------------------
namespace iq4xs_m4_esimd {
using namespace sycl::ext::intel::esimd;

constexpr int WGT = 8;  // HW threads per work-group (node 3 sweep: 2 / 4 / 6 / 8 / 16, 8 fastest)

template<typename T, int N>
ESIMD_INLINE simd<T, N> kfma(simd<T, N> a, simd<T, N> b, simd<T, N> c) {
    return simd<T, N>(__builtin_elementwise_fma(a.data(), b.data(), c.data()));
}

// 16-lane sum in the order of sycl::reduce_over_group(plus) on a 16-lane sub-group (halving tree). That order is
// IGC's SIMD16 lowering, not a SYCL guarantee; gpu_r2r_determinism_test::r2r_kd2_iq4xs_gemv_mrow (m-row bits ==
// decode bits) is the guard that catches a toolchain that lowers it differently (T684 LOW-2).
ESIMD_INLINE float reduce16(simd<float, 16> v) {
    simd<float, 8> a = v.template select<8, 1>(0) + v.template select<8, 1>(8);
    simd<float, 4> b = a.template select<4, 1>(0) + a.template select<4, 1>(4);
    simd<float, 2> c = b.template select<2, 1>(0) + b.template select<2, 1>(2);
    return c[0] + c[1];
}

template<int R, int WG_T, int D>
struct IqXsM4EsimdKernel {
    static_assert(R >= 2 && R <= IQ4XS_M4_R_MAX, "IqXsM4EsimdKernel: R must be 2..IQ4XS_M4_R_MAX (R = 1 stays lean)");
    // D = 0 only: with D > 0 the prologue load_slot(k, k) clamps sc to nsteps - 1, which is -1 when nsteps == 0
    // (a read before the row); no D > 0 config ships (T684 LOW-1).
    static_assert(WG_T >= 1 && WG_T <= 16 && D == 0, "IqXsM4EsimdKernel: WG_T in 1..16, D must be 0");
    static constexpr int M = 4;
    static constexpr int BB = IqTraits<IqFmt::IQ4_XS>::BB;
    static constexpr int ROWS_PER_WG = R * WG_T;
    const uint8_t* w;
    const float* x;   // [M, ncols]
    float* y;         // [M, nrows]
    int nrows, ncols;

    // dl = d * (ls - 32), per lane (ib = lane >> 1)
    ESIMD_INLINE simd<float, 16> make_dl(simd<uint32_t, 2> hd, simd<uint32_t, 16> shA, simd<uint32_t, 16> shB,
                                         simd<uint32_t, 16> shC) const {
        const uint32_t h0 = hd[0], h1 = hd[1];
        simd<uint16_t, 16> du((uint16_t)(h0 & 0xffffu));
        simd<float, 16> d = du.template bit_cast_view<sycl::half>().read();
        simd<uint32_t, 16> sl = (simd<uint32_t, 16>(h1) >> shA) & 0xffu;
        simd<uint32_t, 16> lo = (sl >> shB) & 0xfu;
        simd<uint32_t, 16> hi = (simd<uint32_t, 16>(h0 >> 16) >> shC) & 3u;
        simd<uint32_t, 16> lsv = lo | (hi << 4);
        return d * (convert<float>(lsv) - 32.0f);
    }

    SYCL_ESIMD_FUNCTION ESIMD_INLINE void load_slot(simd<uint32_t, 32> (&qb)[D + 1][R], simd<uint32_t, 2> (&hb)[D + 1][R],
                                                    const uint8_t* const (&rp)[R], int slot, int s, int nsteps) const {
        const int sc = s < nsteps ? s : nsteps - 1;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t* blk = rp[r] + (size_t)sc * BB;
            hb[slot][r] = block_load<uint32_t, 2>((const uint32_t*)blk, properties{alignment<8>});
            qb[slot][r] = block_load<uint32_t, 32>((const uint32_t*)(blk + 8), properties{alignment<8>});
        }
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        slm_init<64>();
        const int lid = (int)it.get_local_id(0);
        if (lid == 0) {
            simd<float, 16> kvv;
#pragma unroll
            for (int i = 0; i < 16; ++i) kvv[i] = (float)IQ_KVALUES_IQ4NL[i];
            slm_block_store<float, 16>(0, kvv);
        }
        barrier();

        const int row0 = ((int)it.get_group(0) * WG_T + lid) * R;
        simd<uint32_t, 16> lane(0, 1);
        simd<uint32_t, 16> ibv = lane >> 1;
        simd<uint32_t, 16> shA = (ibv >> 1) * 8u;
        simd<uint32_t, 16> shB = (ibv & 1u) * 4u;
        simd<uint32_t, 16> shC = ibv * 2u;
        // x byte offsets of a lane within a step: (32 * ib + 8 * (lane & 1)) floats
        simd<uint32_t, 16> xoff = (ibv * 32u + (lane & 1u) * 8u) * 4u;

        const size_t rb = (size_t)(ncols / IQ_STEP_ELEMS) * BB;
        const int nsteps = ncols / IQ_STEP_ELEMS;

        const uint8_t* rp[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int rr = row0 + r < nrows ? row0 + r : nrows - 1;
            rp[r] = w + (size_t)rr * rb;
        }

        simd<float, 16> acc[R][M];
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int t = 0; t < M; ++t) acc[r][t] = 0.0f;

        simd<uint32_t, 32> qb[D + 1][R];
        simd<uint32_t, 2> hb[D + 1][R];

#pragma unroll
        for (int k = 0; k < D; ++k) load_slot(qb, hb, rp, k, k, nsteps);

        for (int s0 = 0; s0 < nsteps; s0 += D + 1) {
#pragma unroll
            for (int k = 0; k < D + 1; ++k) {
                const int s = s0 + k;
                if (s < nsteps) {
                    load_slot(qb, hb, rp, (k + D) % (D + 1), s + D, nsteps);
                    const int slot = k;
                    simd<float, 16> dl[R];
#pragma unroll
                    for (int r = 0; r < R; ++r) dl[r] = make_dl(hb[slot][r], shA, shB, shC);
                    simd<float, 16> a0[R][M];
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        simd<float, 128> xv[M];
#pragma unroll
                        for (int t = 0; t < M; ++t)
                            xv[t] = gather<float, 128, 8>(x + (size_t)t * ncols + (size_t)s * IQ_STEP_ELEMS + 16 * h, xoff);
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            simd<float, 16> a[M];
#pragma unroll
                            for (int t = 0; t < M; ++t) a[t] = 0.0f;
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                simd<uint32_t, 16> dw = qb[slot][r].template select<16, 2>(i >> 2);
                                const int sh = 8 * (i & 3) + 4 * h - 2;
                                simd<uint32_t, 16> off;
                                if (sh >= 0) off = (dw >> (uint32_t)sh) & 0x3cu;
                                else off = (dw << 2u) & 0x3cu;
                                simd<float, 16> kvg = slm_gather<float, 16>(off);
                                simd<float, 16> wv = dl[r] * kvg;
#pragma unroll
                                for (int t = 0; t < M; ++t)
                                    a[t] = kfma<float, 16>(wv, xv[t].template select<16, 1>(i * 16), a[t]);
                            }
#pragma unroll
                            for (int t = 0; t < M; ++t) {
                                if (h == 0) a0[r][t] = a[t];
                                else acc[r][t] = acc[r][t] + (a0[r][t] + a[t]);
                            }
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int t = 0; t < M; ++t) {
                const float v = reduce16(acc[r][t]);
                if (row0 + r < nrows) y[(size_t)t * nrows + row0 + r] = v;
            }
    }
};

template<int R>
void launch(sycl::queue& q, const void* w, const float* x, float* y, int nrows, int ncols) {
    using KX = IqXsM4EsimdKernel<R, WGT, 0>;
    const size_t groups = (size_t)(nrows + KX::ROWS_PER_WG - 1) / KX::ROWS_PER_WG;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(groups * WGT, WGT), KX{(const uint8_t*)w, x, y, nrows, ncols});
    });
}

}  // namespace iq4xs_m4_esimd

// ---------------------------------------------------------------------------
// IQ3_XXS decode GEMV, ESIMD row-range body (kernel_optimizer round mg-s1p-r1, node 4:
// persistent row-range WGs, fp32 VS=4 grid gather, signs on the ALU, pre-permuted x).
//
// Work mapping: one work-group of KT = ncols / 512 threads owns `rpw` consecutive rows (a multiple of
// CHUNK); thread t owns the block pair t (columns [512 t, 512 t + 512)) of every row of the range. Per row a
// thread loads its 196 B as two 128-B block loads at byte 0 and byte 68 of the pair (the second ends exactly
// at the end of the pair, so the last thread of the last row reads no byte past the row), decodes both blocks
// with one slm_gather<float, 256, 4> each over the IQ3_XXS grid pre-converted to fp32 in SLM (256 x 4 floats,
// 4 KB), applies the signs as a sign-bit xor (sign index sg = s7 | parity(s7) << 7, ggml `ksigns_iq2xs`) and
// sums against its x slice, permuted once into the SoA order of the gather return. The 64-lane partial is
// reduced in-thread and stored to SLM at (row of chunk, t); at every chunk end (CHUNK rows) a barrier makes the
// partials visible and threads t, t + KT, ... sum row j over the KT threads in a fixed order and store y.
// Partials alternate between two SLM buffers by chunk parity; the barrier of chunk c + 1 orders the reads of
// chunk c before the writes of chunk c + 2 to the same buffer. Rows past nrows read the clamped row nrows - 1
// and are never stored. No atomics: the sum order of a row depends only on ncols, never on rpw or the device,
// so the result is run-to-run deterministic and the same for every launch geometry.
// Shapes: ncols / 256 even and ncols / 512 <= KTP, w and x 4-byte aligned (`ok`); every other shape keeps
// IqGemvKernel<IQ3_XXS>. fp32 throughout; only the summation order differs from IqGemvKernel.
// ---------------------------------------------------------------------------
namespace iq3xxs_rr_esimd {
using namespace sycl::ext::intel::esimd;

constexpr int KTP = 64;               // max threads per WG along K (block pairs per row)
constexpr uint32_t SLM_GRID = 0;      // fp32 grid: 256 entries x 4 floats
constexpr uint32_t SLM_PART = 4096;   // partial buffers start after the grid

template <int CHUNK>
constexpr uint32_t bufb() { return (uint32_t)(CHUNK * KTP + 64) * 4u; }  // CHUNK rows x KTS floats + 64 slack

// Quarter C of the grid: 64 entries, 4 weight bytes each, stored as floats.
template <int C>
ESIMD_INLINE void fill_grid() {
    simd<uint32_t, 64> g;
#pragma unroll
    for (int j = 0; j < 64; ++j) g[j] = IQ_IQ3XXS_GRID[C * 64 + j];
    simd<float, 256> o;
#pragma unroll
    for (int k = 0; k < 4; ++k) o.template select<64, 4>(k) = convert<float>((g >> (8 * k)) & 0xffu);
#pragma unroll
    for (int q = 0; q < 4; ++q)
        slm_block_store<float, 64>(SLM_GRID + C * 1024 + q * 256, o.template select<64, 1>(64 * q));
}

struct Consts {
    simd<uint32_t, 64> hs;   // 28 - 4 * (lane & 1): moves nibble h of the sign byte to bits 28..31
    simd<uint32_t, 32> sh;   // 7 * (j & 3): shift of the j-th 7-bit sign index in its unit word
};

// One 98 B block: D = dword view of the loaded data, OB = u16 index of d inside D.
template <int OB>
ESIMD_INLINE void blk(simd<float, 64>& acc, simd<uint32_t, 32>& D, simd<float, 512>& xr, int boff, const Consts& c) {
    simd<uint16_t, 64> S = D.template bit_cast_view<uint16_t>();
    simd<uint8_t, 64> qb = S.template select<32, 1>(OB + 1).template bit_cast_view<uint8_t>();
    simd<uint32_t, 64> goff = convert<uint32_t>(qb);

    simd<uint16_t, 8> aeh = S.template select<8, 2>(OB + 33);
    simd<uint16_t, 8> aoh = S.template select<8, 2>(OB + 34);
    simd<uint32_t, 8> aux = convert<uint32_t>(aeh) | (convert<uint32_t>(aoh) << 16);

    simd<sycl::half, 64> Sh = D.template bit_cast_view<sycl::half>();
    simd<sycl::half, 1> dh = Sh.template select<1, 1>(OB);
    simd<float, 8> dd = convert<float>(dh).template replicate_w<8, 1>(0);
    simd<float, 8> dbv = (convert<float>(aux >> 28) + 0.5f) * dd * 0.5f;
    simd<float, 64> db64 = dbv.template replicate_vs_w_hs<8, 1, 8, 0>(0);

    // sign byte of the 32 sign indices (index j = 4 * unit + l)
    simd<uint32_t, 32> aux32 = aux.template replicate_vs_w_hs<8, 1, 4, 0>(0);
    simd<uint32_t, 32> s7 = (aux32 >> c.sh) & 127u;
    simd<uint32_t, 32> sg = s7 | ((cbit(s7) & 1u) << 7);
    simd<uint32_t, 64> u = sg.template replicate_vs_w_hs<32, 1, 2, 0>(0) << c.hs;

    goff <<= 4;
    simd<float, 256> G = slm_gather<float, 256, 4>(goff);  // SoA: G[k][lane] = weight byte 4 * lane + k
    simd<float, 64> t;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        simd<uint32_t, 64> m = (u << (3 - k)) & 0x80000000u;
        simd<uint32_t, 64> gk = G.template select<64, 1>(64 * k).template bit_cast_view<uint32_t>();
        simd<uint32_t, 64> wi = gk ^ m;
        simd<float, 64> wk = wi.template bit_cast_view<float>();
        simd<float, 64> xs = xr.template select<64, 1>(boff + 64 * k);
        if (k == 0) t = wk * xs;
        else t += wk * xs;
    }
    acc += t * db64;
}

template <int ROWS>
struct Slot {
    simd<uint32_t, 32> a[ROWS];
    simd<uint32_t, 32> b[ROWS];
};

// Rows of ring item `itn` (ROWS rows each) start at row0 + itn * ROWS; rows past nrows clamp to the last row.
template <int ROWS>
ESIMD_INLINE void issue(Slot<ROWS>& s, int itn, const uint8_t* wp, int row0, int nr1, size_t rowbytes) {
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        int row = row0 + itn * ROWS + r;
        row = row < nr1 ? row : nr1;
        const uint32_t* p = (const uint32_t*)(wp + (size_t)row * rowbytes);
        s.a[r] = block_load<uint32_t, 32>(p);        // bytes [0, 128) of the block pair
        s.b[r] = block_load<uint32_t, 32>(p + 17);   // bytes [68, 196): ends at the end of the pair
    }
}

// itc = ring item inside the chunk; partial (row j of the chunk, thread t) lives at buf + (j * KTS + t) * 4.
template <int ROWS>
ESIMD_INLINE void compute(Slot<ROWS>& s, int itc, uint32_t buf, int KTS, simd<float, 512>& xr, const Consts& cs, int t) {
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        simd<float, 64> acc = 0.f;
        blk<0>(acc, s.a[r], xr, 0, cs);      // block 2t: d at byte 0 of the first load
        blk<15>(acc, s.b[r], xr, 256, cs);   // block 2t + 1: d at byte 98 = byte 30 of the second load
        float p = reduce<float>(acc, std::plus<>());
        slm_scalar_store<float>(buf + (uint32_t)((itc * ROWS + r) * KTS + t) * 4u, p);
    }
}

template <int ROWS, int CHUNK>
struct Iq3XxsRrKernel {
    static constexpr int ITC = CHUNK / ROWS;  // ring items per chunk
    static constexpr int PPC = ITC / 2;       // slot pairs per chunk
    static_assert(ROWS >= 1 && CHUNK % (2 * ROWS) == 0 && PPC >= 2 && (PPC & (PPC - 1)) == 0,
                  "Iq3XxsRrKernel: CHUNK / ROWS must be an even power-of-two count of >= 4 ring items");
    static constexpr uint32_t BUFB = bufb<CHUNK>();
    static constexpr uint32_t SLM_TOTAL = SLM_PART + 2 * BUFB;

    const uint8_t* w;
    const float* x;
    float* y;
    int nrows;
    int rpw;  // rows per WG (multiple of CHUNK)
    size_t rowbytes;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        slm_init<SLM_TOTAL>();
        const int t = (int)it.get_local_id(0);
        const int KT = (int)it.get_local_range(0);
        const int KTS = (KT + 3) & ~3;
        const int row0 = (int)it.get_group(0) * rpw;
        const int nr1 = nrows - 1;
        const int nit = rpw / ROWS;
        const int P = nit >> 1;  // rpw % CHUNK == 0, so P is a whole number of chunks of PPC pairs
        const uint8_t* wp = w + (size_t)t * 196;

        Slot<ROWS> sA, sB;
        issue<ROWS>(sA, 0, wp, row0, nr1, rowbytes);  // first DRAM loads do not wait for the table

        for (int c = t; c < 4; c += KT) {
            switch (c) {
                case 0: fill_grid<0>(); break;
                case 1: fill_grid<1>(); break;
                case 2: fill_grid<2>(); break;
                default: fill_grid<3>(); break;
            }
        }

        Consts cs;
        {
            simd<uint32_t, 64> e(0, 1);
            cs.hs = 28 - 4 * (e & 1);
            simd<uint32_t, 32> j(0, 1);
            cs.sh = (j & 3) * 7;
        }

        // x slice of this thread (columns [512 t, 512 t + 512), t < KT = ncols / 512), permuted once into the
        // SoA order of the grid gather: xr[b * 256 + k * 64 + i] = x[512 t + 256 b + 4 i + k].
        simd<float, 512> xr;
        {
            const float* xp = x + (size_t)t * 512;
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                simd<float, 256> xb;
#pragma unroll
                for (int q = 0; q < 4; ++q)
                    xb.template select<64, 1>(64 * q) = block_load<float, 64>(xp + b * 256 + 64 * q);
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    xr.template select<64, 1>(b * 256 + 64 * k) = xb.template select<64, 4>(k);
            }
        }
        simd<uint32_t, 64> lane(0, 1);
        simd_mask<64> live = lane < (uint32_t)KT;

        barrier();  // grid table visible

        // Ring of two slots: the loads of item n + 1 are in flight while item n is computed.
        compute<ROWS>(sA, 0, SLM_PART, KTS, xr, cs, t);
        issue<ROWS>(sB, 1, wp, row0, nr1, rowbytes);
        issue<ROWS>(sA, 2, wp, row0, nr1, rowbytes);
        compute<ROWS>(sB, 1, SLM_PART, KTS, xr, cs, t);
        for (int p = 1; p < P; ++p) {
            const int c = p / PPC;
            const int pp = p & (PPC - 1);
            const uint32_t buf = SLM_PART + (uint32_t)(c & 1) * BUFB;
            const int itn = 2 * p;
            issue<ROWS>(sB, itn + 1, wp, row0, nr1, rowbytes);
            compute<ROWS>(sA, 2 * pp, buf, KTS, xr, cs, t);
            if (itn + 2 < nit) issue<ROWS>(sA, itn + 2, wp, row0, nr1, rowbytes);
            compute<ROWS>(sB, 2 * pp + 1, buf, KTS, xr, cs, t);
            if (pp == PPC - 1) {
                // chunk end: partials of CHUNK rows complete; the next slot's loads are already in flight
                fence<memory_kind::local>();
                barrier();
                const int rb = row0 + c * CHUNK;
                for (int j = t; j < CHUNK; j += KT) {
                    // 64 floats from row j's first partial; lanes >= KT belong to the next row (or slack): masked
                    simd<float, 64> v = slm_block_load<float, 64>(buf + (uint32_t)(j * KTS) * 4u);
                    simd<float, 64> v2 = merge(v, simd<float, 64>(0.f), live);
                    float sum = reduce<float>(v2, std::plus<>());
                    if (rb + j < nrows) block_store<float, 1>(y + rb + j, simd<float, 1>(sum));
                }
            }
        }
    }
};

constexpr int ROWS = 1;    // rows per ring item (kernel_optimizer best config)
constexpr int CHUNK = 16;  // rows per deferred reduction

// Shapes this body serves: an even block count with at most KTP block pairs, 4-byte aligned w and x.
inline bool ok(const void* w, const float* x, int ncols) {
    const int nblk = ncols / 256;
    return nblk % 2 == 0 && nblk / 2 <= KTP && ((uintptr_t)w & 3u) == 0 && ((uintptr_t)x & 3u) == 0;
}

// Resident threads of the device, read once (the process uses one queue): WGs per Xe core x cores.
struct DevShape { int cores; int thr_per_core; };
inline DevShape dev_shape(const sycl::device& dev) {
    int eus = 256, eu_per_core = 8, thr_per_eu = 8;
    if (dev.has(sycl::aspect::ext_intel_gpu_eu_count) && dev.has(sycl::aspect::ext_intel_gpu_eu_count_per_subslice) &&
        dev.has(sycl::aspect::ext_intel_gpu_hw_threads_per_eu)) {
        eus = (int)dev.get_info<sycl::ext::intel::info::device::gpu_eu_count>();
        eu_per_core = (int)dev.get_info<sycl::ext::intel::info::device::gpu_eu_count_per_subslice>();
        thr_per_eu = (int)dev.get_info<sycl::ext::intel::info::device::gpu_hw_threads_per_eu>();
    }
    if (eu_per_core < 1) eu_per_core = 8;
    if (thr_per_eu < 1) thr_per_eu = 8;
    return DevShape{eus / eu_per_core > 0 ? eus / eu_per_core : 1, eu_per_core * thr_per_eu};
}

// Precondition: ok(w, x, ncols), nrows > 0. rpw only sizes the grid; it never changes a row's sum order.
inline void launch(sycl::queue& q, const void* w, const float* x, float* y, int nrows, int ncols) {
    static const DevShape ds = dev_shape(q.get_device());
    const int KT = ncols / 512;
    const int per_core = ds.thr_per_core / KT > 0 ? ds.thr_per_core / KT : 1;
    const long maxwg = (long)per_core * ds.cores;
    long rpw = ((long)nrows + maxwg - 1) / maxwg;
    rpw = (rpw + CHUNK - 1) / CHUNK * CHUNK;
    const size_t nwg = ((size_t)nrows + (size_t)rpw - 1) / (size_t)rpw;
    const size_t rowbytes = (size_t)(ncols / 256) * 98;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(nwg * KT, KT),
                       Iq3XxsRrKernel<ROWS, CHUNK>{(const uint8_t*)w, x, y, nrows, (int)rpw, rowbytes});
    });
}

}  // namespace iq3xxs_rr_esimd

// ---------------------------------------------------------------------------
// Dequant rows to OutT (bf16 for the prefill GEMM staging, f32 for the embed
// gather). Output row r = source row ids[r] (or r when ids == nullptr);
// an out-of-range id writes zeros instead of reading out of bounds.
// ---------------------------------------------------------------------------
template<IqFmt F, typename OutT, int ROWS>
struct IqDequantKernel {
    static constexpr int WG = ROWS * IQ_SG;
    static_assert(ROWS >= 1 && WG <= IQ_GRID_N && IQ_GRID_N % WG == 0 && iq_grid_entries<F>() % WG == 0,
                  "IqDequantKernel: work-group size ROWS*16 must divide the IQ3_S (512) and IQ3_XXS (256) grids");

    const uint8_t* w;
    const int32_t* ids;
    OutT* out;
    int nrows_out, nrows_src, ncols, nsteps;
    sycl::local_accessor<float, 1> kv_slm;
    sycl::local_accessor<uint32_t, 1> grid_slm;

    [[sycl::reqd_sub_group_size(IQ_SG)]] void operator()(sycl::nd_item<1> it) const {
        const int lid = (int)it.get_local_id(0);
        float* kv = kv_slm.template get_multi_ptr<sycl::access::decorated::no>().get();
        uint32_t* grid = grid_slm.template get_multi_ptr<sycl::access::decorated::no>().get();
        iq_fill_tables<F, WG>(lid, kv, grid);
        sycl::group_barrier(it.get_group());

        const size_t gid = it.get_global_id(0);
        const int lane = (int)(gid % IQ_SG);
        const size_t unit = gid / IQ_SG;
        const int s = (int)(unit % (size_t)nsteps);
        const size_t r = unit / (size_t)nsteps;
        if (r >= (size_t)nrows_out) return;
        const int src = ids ? ids[r] : (int)r;
        OutT* orow = out + r * (size_t)ncols;
        float wv[16];
        int c0, c1;
        if (src < 0 || src >= nrows_src) {
            // Same 16 columns as a valid decode would cover, written as zero.
            if constexpr (F == IqFmt::IQ4_NL) {
                const int b = s * 8 + (lane >> 1);
                if (b >= ncols / 32) return;
                c0 = b * 32 + (lane & 1) * 8; c1 = c0 + 16;
            } else if constexpr (F == IqFmt::IQ4_XS) {
                c0 = s * IQ_STEP_ELEMS + (lane >> 1) * 32 + (lane & 1) * 8; c1 = c0 + 16;
            } else {  // IQ3_S and IQ3_XXS share the lane mapping
                c0 = s * IQ_STEP_ELEMS + (lane >> 1) * 32 + (lane & 1) * 16; c1 = c0 + 8;
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) { orow[c0 + i] = OutT(0.0f); orow[c1 + i] = OutT(0.0f); }
            return;
        }
        const uint8_t* rp = w + (size_t)src * iq_row_bytes<F>(ncols);
        if (!iq_decode16<F>(rp, ncols, s, lane, kv, grid, wv, c0, c1)) return;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            orow[c0 + i] = OutT(wv[i]);
            orow[c1 + i] = OutT(wv[8 + i]);
        }
    }
};

// ---------------------------------------------------------------------------
// KD-5 (task 11-10-qwen38-flash-next-iq2xs-s1-perf, kd/KD-5-design.md): IQ4_XS
// -> bf16 staging decode for the prefill GEMM arm, contiguous rows, no ids.
//
// existing-entry-considered: `laiath_onednn_prefill_dense_iq_f32in` is the
// IQ4_XS prefill fast tier (oneDNN bf16 GEMM measured at 110-123 TFLOPS of
// 137.6 at m = 1024..8192); a fused decode+DPAS GEMM was rejected because it
// would have to beat that GEMM, and the best ESIMD bf16/fp16 GEMMs in the
// kernel skills reach ~114 TFLOPS without any decode. What the arm loses is
// its staging decode `IqDequantKernel` (140-185 GB/s written, 45 % of the arm
// at m = 1024): each lane writes 2 x 8 scalar bf16 at a 16-element stride.
// This kernel keeps the same arithmetic (d * (ls - 32) * kvalue, then the
// same bf16 RNE conversion: bit-identical output) but maps one sub-group to
// one 256-weight block with each lane producing 16 contiguous outputs, so the
// sub-group stores the block's 512 B as 32 B vector stores per lane.
// Contract: packed 8-byte aligned, out 16-byte aligned (else the caller uses
// IqDequantKernel); blocks are flat (row r's blocks follow row r-1's), so the
// launch is over nrows * ncols / 256 blocks.
// ---------------------------------------------------------------------------
template<int WG>
struct IqXsBf16Kernel {
    static_assert(WG >= IQ_SG && WG % IQ_SG == 0 && WG <= 1024,
                  "IqXsBf16Kernel: work-group size must be a multiple of the 16-lane sub-group");
    const uint8_t* w;
    uint32_t* out;      // bf16 pairs; block g starts at out + g * 128
    size_t nblocks;
    sycl::local_accessor<float, 1> kv_slm;

    [[sycl::reqd_sub_group_size(IQ_SG)]] void operator()(sycl::nd_item<1> it) const {
        const int lid = (int)it.get_local_id(0);
        float* kv = kv_slm.template get_multi_ptr<sycl::access::decorated::no>().get();
        if (lid < 16) kv[lid] = (float)IQ_KVALUES_IQ4NL[lid];
        sycl::group_barrier(it.get_group());   // no return before this barrier

        const size_t gid = it.get_global_id(0);
        const size_t g = gid / IQ_SG;
        if (g >= nblocks) return;
        const int lane = (int)(gid % IQ_SG);
        const uint8_t* blk = w + g * (size_t)IqTraits<IqFmt::IQ4_XS>::BB;
        const float d = iq_ld_f16(blk);
        const uint32_t sh = (uint32_t)blk[2] | ((uint32_t)blk[3] << 8);
        const int ib = lane >> 1;           // 32-weight sub-block
        const int hi = lane & 1;            // 0: low nibbles (cols 0..15), 1: high (16..31)
        const uint32_t sl = blk[4 + (ib >> 1)];
        const int ls = (int)(((sl >> (4 * (ib & 1))) & 0xfu) | (((sh >> (2 * ib)) & 3u) << 4));
        const float dl = d * (float)(ls - 32);
        // 136 * g + 8 + 16 * ib is a multiple of 8 when blk is 8-byte aligned.
        const uint64_t* qp = reinterpret_cast<const uint64_t*>(blk + 8 + ib * 16);
        const uint64_t qw[2] = {qp[0], qp[1]};
        const int nsh = 4 * hi;
        uint32_t pk[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint64_t q = qw[i >> 2];
            const int b = 2 * (i & 3);
            const uint32_t qa = (uint32_t)(q >> (8 * b)) & 0xffu;
            const uint32_t qb = (uint32_t)(q >> (8 * (b + 1))) & 0xffu;
            const float wa = dl * kv[(qa >> nsh) & 0xfu];
            const float wb = dl * kv[(qb >> nsh) & 0xfu];
            pk[i] = (uint32_t)sycl::bit_cast<uint16_t>(bf16(wa))
                  | ((uint32_t)sycl::bit_cast<uint16_t>(bf16(wb)) << 16);
        }
        sycl::vec<uint32_t, 4>* op =
            reinterpret_cast<sycl::vec<uint32_t, 4>*>(out + g * 128 + ib * 16 + hi * 8);
        op[0] = sycl::vec<uint32_t, 4>(pk[0], pk[1], pk[2], pk[3]);
        op[1] = sycl::vec<uint32_t, 4>(pk[4], pk[5], pk[6], pk[7]);
    }
};

constexpr int IQ_XS_BF16_WG = 256;  // 16 blocks per work-group

inline void iq4xs_launch_bf16_flat(sycl::queue& q, const void* w, void* out, int nrows, int ncols) {
    const size_t nblocks = (size_t)nrows * (size_t)(ncols / IQ_STEP_ELEMS);
    const size_t items = nblocks * IQ_SG;
    const size_t global = (items + IQ_XS_BF16_WG - 1) / IQ_XS_BF16_WG * IQ_XS_BF16_WG;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> kv(sycl::range<1>(16), h);
        h.parallel_for(sycl::nd_range<1>(global, IQ_XS_BF16_WG),
            IqXsBf16Kernel<IQ_XS_BF16_WG>{(const uint8_t*)w, (uint32_t*)out, nblocks, kv});
    });
}

#ifdef LAIATH_IQ4XS_BF16_NEGCTRL
// Negative control: 24 is not a multiple of the 16-lane sub-group.
template struct IqXsBf16Kernel<24>;
#endif

constexpr int IQ_ROWS = 8;  // 8 sub-groups x 16 lanes = 128 work-items per WG

inline bool iq_shape_ok(int dtype, int nrows, int ncols) {
    if (nrows <= 0 || ncols <= 0) return false;
    switch (dtype) {
        case 20: return ncols % 32 == 0;
        case 18: case 21: case 23: return ncols % 256 == 0;
        default: return false;
    }
}

constexpr int IQ_XS_GEMV_SGS = 8;  // KD-5d: 8 sub-groups per WG (U1 rows, design doc s4)

template<int R>
void iq4xs_launch_gemv_kd5d(sycl::queue& q, const void* w, const float* x, float* y, int nrows, int ncols) {
    using K = IqXsGemvKernel<R, IQ_XS_GEMV_SGS>;
    const size_t groups = (size_t)(nrows + K::ROWS_PER_WG - 1) / K::ROWS_PER_WG;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> kv(sycl::range<1>(16), h);
        h.parallel_for(sycl::nd_range<1>(groups * K::WG, K::WG), K{(const uint8_t*)w, x, y, nrows, ncols, kv});
    });
}

// KD-5d tunable LAIATH_IQ4XS_GEMV = auto (default) | base | r1 | r2, read per
// call (the LAIATH_KD12 precedent, so one process can A/B both paths). Every
// path gives bit-identical outputs, so the per-shape choice is speed only.
// auto rule, sourced from the U1 bench rows on card0 (kd/KD-5d-design.md s5):
// nrows <= 512 -> base; else r2 when ncols >= 4096 or nrows >= 12288, else r1.
// Returns 0 = base, 1 = r1, 2 = r2; *why = 0 auto, 1 env, 2 align.
inline int iq4xs_gemv_pick(const void* w, const float* x, int nrows, int ncols, int* why) {
    const char* e = std::getenv("LAIATH_IQ4XS_GEMV");
    int pick;
    *why = 0;
    if (e && std::strcmp(e, "base") == 0) { *why = 1; pick = 0; }
    else if (e && std::strcmp(e, "r1") == 0) { *why = 1; pick = 1; }
    else if (e && std::strcmp(e, "r2") == 0) { *why = 1; pick = 2; }
    else if (nrows <= 512) pick = 0;
    else pick = (ncols >= 4096 || nrows >= 12288) ? 2 : 1;
    if (pick != 0 && (((uintptr_t)w & 7u) != 0 || ((uintptr_t)x & 15u) != 0)) { *why = 2; pick = 0; }
    return pick;
}

template<IqFmt F>
void iq_launch_gemv(sycl::queue& q, const void* w, const float* x, float* y, int nrows, int ncols) {
    if constexpr (F == IqFmt::IQ4_XS) {
        int why = 0;
        const int pick = iq4xs_gemv_pick(w, x, nrows, ncols, &why);
        // One-shot KERNEL-TIER line per (tier, reason): engagement proof, never "fallback".
        static std::atomic<bool> logged[3][3];
        if (!logged[pick][why].exchange(true, std::memory_order_relaxed)) {
            static const char* const tier_s[3] = {"base", "kd5d_r1", "kd5d_r2"};
            static const char* const why_s[3] = {"auto", "env", "align"};
            std::fprintf(stderr, "[laiath] KERNEL-TIER op=iq4xs_gemv tier=%s reason=%s nrows=%d ncols=%d\n",
                         tier_s[pick], why_s[why], nrows, ncols);
        }
        if (pick == 1) { iq4xs_launch_gemv_kd5d<1>(q, w, x, y, nrows, ncols); return; }
        if (pick == 2) { iq4xs_launch_gemv_kd5d<2>(q, w, x, y, nrows, ncols); return; }
    }
    if constexpr (F == IqFmt::IQ3_XXS) {
        // ESIMD row-range body where its shape rule holds, IqGemvKernel otherwise; one-shot KERNEL-TIER line per tier.
        const bool rr = iq3xxs_rr_esimd::ok(w, x, ncols);
        static std::atomic<bool> logged[2];
        if (!logged[rr ? 1 : 0].exchange(true, std::memory_order_relaxed))
            std::fprintf(stderr, "[laiath] KERNEL-TIER op=iq3xxs_gemv tier=%s nrows=%d ncols=%d\n",
                         rr ? "esimd_rr" : "base reason=shape_or_align", nrows, ncols);
        if (rr) { iq3xxs_rr_esimd::launch(q, w, x, y, nrows, ncols); return; }
    }
    constexpr int WG = IqGemvKernel<F, IQ_ROWS>::WG;
    const size_t groups = (size_t)(nrows + IQ_ROWS - 1) / IQ_ROWS;
    const size_t grid_n = iq_grid_slm_n<F>();
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> kv(sycl::range<1>(16), h);
        sycl::local_accessor<uint32_t, 1> gr(sycl::range<1>(grid_n), h);
        h.parallel_for(sycl::nd_range<1>(groups * WG, WG),
            IqGemvKernel<F, IQ_ROWS>{(const uint8_t*)w, x, y, nrows, ncols, kv, gr});
    });
}

constexpr int IQ_XS_GEMV_M_SGS = 8;  // 8 sub-groups (128 work-items) per WG, as KD-5d

// Output rows per sub-group R for the m-row IQ4_XS body (speed only: rows are bit-identical for every R).
// t207: LAIATH_IQ4XS_MROW = auto (default) | old (the efc850351 rule) | r1 | r2 | r4, read per call (A/B in one process; the
// LAIATH_IQ4XS_GEMV precedent). auto rule from the card2 bench (.laiath/tasks/12-11-qwen38-flash-iq2-mtp
// perf round t207): R = 4 for ncols <= 2560 and nrows in [4096, 8192] (attn_gate 6144: -21 % at m = 3) or
// nrows >= 65536 (lm_head: -14 %); qkv 10240 / ssm_out (2560 x 6144) keep R = 2 (R = 4 was slower at m = 5 /
// every m); nrows < 2048 keeps R = 1 (the efc850351 rule).
// M = 4 (MTP verify) wave-balanced routing to IqXsGemvMLeanKernel (kernel_optimizer node 2), used when
// LAIATH_IQ4XS_MROW is unset or auto: R is chosen so the sub-group count nrows / R lands on about one whole wave of
// the 2048 resident sub-group slots, clamped to [R_MIN, R_MAX], so x (4 KB per 256-weight step per sub-group) is
// re-read from L1/L3 as rarely as the register file allows. nrows < 2048 keeps R = 1. Per-(row, t) math is unchanged
// by R, so every R gives bit-identical rows.
inline int iq4xs_m4_r(int nrows) {
    if (nrows < 2048) return 1;
    if (nrows >= 65536) return IQ4XS_M4_R_BIG;  // many whole waves: a wide R (>= 5) is slower here
    int k = nrows / IQ4XS_M4_SLOT_TARGET;       // SGs of R = 1 per resident-slot wave
    while (k > IQ4XS_M4_R_MAX) k = (k + 1) / 2; // keep SG count = nrows / R on a whole-wave multiple
    if (k < IQ4XS_M4_R_MIN) k = IQ4XS_M4_R_MIN;
    return k;
}

inline int iq4xs_mrow_r(int nrows, int ncols) {
    const char* e = std::getenv("LAIATH_IQ4XS_MROW");
    if (e && std::strcmp(e, "r1") == 0) return 1;
    if (e && std::strcmp(e, "r2") == 0) return 2;
    if (e && std::strcmp(e, "r4") == 0) return 4;
    if (e && std::strcmp(e, "old") == 0) return nrows >= 2048 ? 2 : 1;
    if (ncols <= 2560 && ((nrows >= 4096 && nrows <= 8192) || nrows >= 65536)) return 4;
    return nrows >= 2048 ? 2 : 1;
}

template<int M, int R, int SGS = IQ_XS_GEMV_M_SGS, bool LEAN = false>
void iq4xs_launch_gemv_m_kd5d(sycl::queue& q, const void* w, const float* x, float* y, int nrows, int ncols) {
    using KX = std::conditional_t<LEAN, IqXsGemvMLeanKernel<M, R, SGS>, IqXsGemvMKernel<M, R, SGS>>;
    const size_t groups = (size_t)(nrows + KX::ROWS_PER_WG - 1) / KX::ROWS_PER_WG;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> kv(sycl::range<1>(16), h);
        h.parallel_for(sycl::nd_range<1>(groups * KX::WG, KX::WG), KX{(const uint8_t*)w, x, y, nrows, ncols, kv});
    });
}

template<IqFmt F, int M>
void iq_launch_gemv_m(sycl::queue& q, const void* w, const float* x, float* y, int nrows, int ncols) {
    if constexpr (F == IqFmt::IQ4_XS) {
        // KD-5d memory side when aligned (bit-identical either way); one-shot KERNEL-TIER line per outcome
        // (the lean M = 4 body prints its own line per R instead, so its engagement is provable from the trace).
        const bool aligned = ((uintptr_t)w & 7u) == 0 && ((uintptr_t)x & 15u) == 0;
        static std::atomic<bool> logged[2];
        if (aligned) {
            if constexpr (M == 4) {
                const char* ev = std::getenv("LAIATH_IQ4XS_MROW");
                const bool forced = ev && (std::strcmp(ev, "r1") == 0 || std::strcmp(ev, "r2") == 0 ||
                                           std::strcmp(ev, "r4") == 0 || std::strcmp(ev, "old") == 0);
                if (!forced && ((uintptr_t)x & 31u) == 0) {
                    const int lr = iq4xs_m4_r(nrows);
                    // R = 1 (nrows < 2048): lean SIMT body; R = 2..5: ESIMD body (byte-identical rows, faster there)
                    static std::atomic<bool> lean_logged[IQ4XS_M4_R_MAX + 1];
                    if (lr >= 1 && lr <= IQ4XS_M4_R_MAX &&
                        !lean_logged[lr].exchange(true, std::memory_order_relaxed))
                        std::fprintf(stderr, "[laiath] KERNEL-TIER op=iq4xs_gemv_mrow tier=%s r=%d\n",
                                     lr == 1 ? "kd5d_m4_lean" : "kd5d_m4_esimd", lr);
                    switch (lr) {
                        case 1: iq4xs_launch_gemv_m_kd5d<M, 1, IQ4XS_M4_SGS, true>(q, w, x, y, nrows, ncols); return;
                        case 2: iq4xs_m4_esimd::launch<2>(q, w, x, y, nrows, ncols); return;
                        case 3: iq4xs_m4_esimd::launch<3>(q, w, x, y, nrows, ncols); return;
                        case 4: iq4xs_m4_esimd::launch<4>(q, w, x, y, nrows, ncols); return;
                        case 5: iq4xs_m4_esimd::launch<5>(q, w, x, y, nrows, ncols); return;
                        default: break;
                    }
                }
            }
        }
        if (!logged[aligned ? 1 : 0].exchange(true, std::memory_order_relaxed))
            std::fprintf(stderr, "[laiath] KERNEL-TIER op=iq4xs_gemv_mrow tier=%s\n",
                         aligned ? "kd5d_m reason=auto" : "base reason=align");
        if (aligned) {
            const int r = iq4xs_mrow_r(nrows, ncols);
            // R = 4 only for M <= 5: the B70 AOT check (bmg-g31) spills IqXsGemvMKernel<8, 4, 8> (acc 32 + wv 64
            // floats/lane); M = 6..8 keep R = 2 (verify uses M <= 5).
            if constexpr (M <= 5) {
                if (r == 4) { iq4xs_launch_gemv_m_kd5d<M, 4>(q, w, x, y, nrows, ncols); return; }
            }
            if (r >= 2) iq4xs_launch_gemv_m_kd5d<M, 2>(q, w, x, y, nrows, ncols);
            else iq4xs_launch_gemv_m_kd5d<M, 1>(q, w, x, y, nrows, ncols);
            return;
        }
    }
    if constexpr (F == IqFmt::IQ3_XXS) {
        // Row t must stay bit-identical to the decode entry on input row t: where the decode entry takes the ESIMD
        // row-range body (same shape rule; x + t * ncols keeps the alignment of x), run that body once per row.
        if (iq3xxs_rr_esimd::ok(w, x, ncols)) {
            for (int t = 0; t < M; ++t)
                iq3xxs_rr_esimd::launch(q, w, x + (size_t)t * ncols, y + (size_t)t * nrows, nrows, ncols);
            return;
        }
    }
    using K = IqGemvMKernel<F, IQ_ROWS, M>;
    const size_t groups = (size_t)(nrows + IQ_ROWS - 1) / IQ_ROWS;
    const size_t grid_n = iq_grid_slm_n<F>();
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> kv(sycl::range<1>(16), h);
        sycl::local_accessor<uint32_t, 1> gr(sycl::range<1>(grid_n), h);
        h.parallel_for(sycl::nd_range<1>(groups * K::WG, K::WG), K{(const uint8_t*)w, x, y, nrows, ncols, kv, gr});
    });
}

// m = 1 is the decode GEMV itself (same tier pick, same kernel); 2..IQ_MROW_MAX the m-row body.
template<IqFmt F>
void iq_launch_gemv_mrow(sycl::queue& q, const void* w, const float* x, float* y, int m, int nrows, int ncols) {
    switch (m) {
        case 1: iq_launch_gemv<F>(q, w, x, y, nrows, ncols); return;
        case 2: iq_launch_gemv_m<F, 2>(q, w, x, y, nrows, ncols); return;
        case 3: iq_launch_gemv_m<F, 3>(q, w, x, y, nrows, ncols); return;
        case 4: iq_launch_gemv_m<F, 4>(q, w, x, y, nrows, ncols); return;
        case 5: iq_launch_gemv_m<F, 5>(q, w, x, y, nrows, ncols); return;
        case 6: iq_launch_gemv_m<F, 6>(q, w, x, y, nrows, ncols); return;
        case 7: iq_launch_gemv_m<F, 7>(q, w, x, y, nrows, ncols); return;
        default: iq_launch_gemv_m<F, 8>(q, w, x, y, nrows, ncols); return;
    }
}

template<IqFmt F, typename OutT>
void iq_launch_dequant(sycl::queue& q, const void* w, const int32_t* ids, OutT* out,
                       int nrows_out, int nrows_src, int ncols) {
    constexpr int WG = IqDequantKernel<F, OutT, IQ_ROWS>::WG;
    const int nsteps = iq_steps<F>(ncols);
    const size_t items = (size_t)nrows_out * (size_t)nsteps * IQ_SG;
    const size_t global = (items + WG - 1) / WG * WG;
    const size_t grid_n = iq_grid_slm_n<F>();
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> kv(sycl::range<1>(16), h);
        sycl::local_accessor<uint32_t, 1> gr(sycl::range<1>(grid_n), h);
        h.parallel_for(sycl::nd_range<1>(global, WG),
            IqDequantKernel<F, OutT, IQ_ROWS>{(const uint8_t*)w, ids, out,
                                              nrows_out, nrows_src, ncols, nsteps, kv, gr});
    });
}

template<typename OutT>
int iq_dequant_dispatch(sycl::queue& q, int dtype, const void* packed, const int32_t* ids,
                        OutT* out, int nrows_out, int nrows_src, int ncols) {
    switch (dtype) {
        case 18: iq_launch_dequant<IqFmt::IQ3_XXS, OutT>(q, packed, ids, out, nrows_out, nrows_src, ncols); return 0;
        case 20: iq_launch_dequant<IqFmt::IQ4_NL, OutT>(q, packed, ids, out, nrows_out, nrows_src, ncols); return 0;
        case 21: iq_launch_dequant<IqFmt::IQ3_S,  OutT>(q, packed, ids, out, nrows_out, nrows_src, ncols); return 0;
        case 23: iq_launch_dequant<IqFmt::IQ4_XS, OutT>(q, packed, ids, out, nrows_out, nrows_src, ncols); return 0;
        default: return -4;
    }
}

#ifdef LAIATH_IQ_NEGATIVE_CONTROL
// Negative control: a work-group of 3*16 = 48 does not divide the 512-entry
// grid, so this instantiation must fail the static_assert above.
template struct IqGemvKernel<IqFmt::IQ3_S, 3>;
// KD-5d: R = 3 is not 1 or 2 and SGS = 6 is not a power of two (both static_asserts fire).
template struct IqXsGemvKernel<3, 6>;
// KD2: M = 9 exceeds IQ_MROW_MAX and M = 1 is the decode GEMV (both static_asserts fire).
template struct IqGemvMKernel<IqFmt::IQ4_XS, IQ_ROWS, 9>;
template struct IqGemvMKernel<IqFmt::IQ3_S, IQ_ROWS, 1>;
// IQ3_XXS: ROWS = 32 gives WG = 512, which does not divide the 256-entry IQ3_XXS grid (per-format assert fires).
template struct IqDequantKernel<IqFmt::IQ3_XXS, float, 32>;
// IQ4_XS m-row KD-5d: M = 1 is the decode GEMV, M = 9 exceeds IQ_MROW_MAX, R = 3 is not 1 or 2, SGS = 6 is not a power of two.
template struct IqXsGemvMKernel<1, 1, 8>;
template struct IqXsGemvMKernel<9, 1, 8>;
template struct IqXsGemvMKernel<3, 3, 8>;
template struct IqXsGemvMKernel<3, 8, 8>;   // t207: R = 8 is not 1, 2 or 4
template struct IqXsGemvMKernel<3, 1, 6>;
// IQ4_XS M = 4 lean body: R = 7 exceeds IQ4XS_M4_R_MAX, SGS = 6 is not a power of two.
template struct IqXsGemvMLeanKernel<4, 7, 8>;
template struct IqXsGemvMLeanKernel<4, 1, 6>;
// IQ4_XS M = 4 ESIMD body: R = 1 stays on the lean body, R = 6 exceeds IQ4XS_M4_R_MAX, D = 1 is not 0.
template struct iq4xs_m4_esimd::IqXsM4EsimdKernel<1, 8, 0>;
template struct iq4xs_m4_esimd::IqXsM4EsimdKernel<6, 8, 0>;
template struct iq4xs_m4_esimd::IqXsM4EsimdKernel<2, 8, 1>;
// IQ3_XXS row-range ESIMD body: CHUNK = 24 is not an even power-of-two count of ring items, CHUNK = 2 has < 4.
template struct iq3xxs_rr_esimd::Iq3XxsRrKernel<1, 24>;
template struct iq3xxs_rr_esimd::Iq3XxsRrKernel<1, 2>;
#endif

}  // namespace

// C++-linkage launcher shared with prefill_gemm_quant.cpp (prefill GEMM
// staging). `out_bf16` selects bf16 (true) or f32 (false) output.
int laiath_iq_dequant_launch(sycl::queue& q, int dtype, const void* packed, const int32_t* ids,
                             void* out, bool out_bf16, int nrows_out, int nrows_src, int ncols) {
    if (!packed || !out || !iq_shape_ok(dtype, nrows_src, ncols) || nrows_out <= 0) return -4;
    if (!ids && nrows_out > nrows_src) return -4;
    if (out_bf16 && dtype == 23 && !ids) {
        // KD-5 fast staging decode; one-shot KERNEL-TIER line per outcome (engagement proof).
        static std::atomic<bool> logged_fast{false}, logged_fb{false};
        if (((uintptr_t)packed & 7u) == 0 && ((uintptr_t)out & 15u) == 0) {
            if (!logged_fast.exchange(true, std::memory_order_relaxed))
                std::fprintf(stderr, "[laiath] KERNEL-TIER op=iq4xs_bf16_stage tier=fast\n");
            iq4xs_launch_bf16_flat(q, packed, out, nrows_out, ncols);
            return 0;
        }
        if (!logged_fb.exchange(true, std::memory_order_relaxed))
            std::fprintf(stderr, "[laiath] KERNEL-TIER op=iq4xs_bf16_stage tier=fallback reason=align packed=%p out=%p\n",
                         packed, out);
    }
    if (out_bf16) return iq_dequant_dispatch<bf16>(q, dtype, packed, ids, (bf16*)out, nrows_out, nrows_src, ncols);
    return iq_dequant_dispatch<float>(q, dtype, packed, ids, (float*)out, nrows_out, nrows_src, ncols);
}

#define IQ_FFI_TRY_BEGIN try {
#define IQ_FFI_TRY_END(name)                                                              \
    } catch (const sycl::exception& e) {                                                  \
        std::fprintf(stderr, "[LAIATH] " name " kernel error: %s\n", e.what()); return -1; \
    } catch (const std::exception& e) {                                                   \
        std::fprintf(stderr, "[LAIATH] " name " kernel error: %s\n", e.what()); return -2; \
    } catch (...) {                                                                       \
        std::fprintf(stderr, "[LAIATH] " name " unknown foreign exception\n"); return -3; \
    }

// Decode matvec entries (QUANT_KERNELS rows 18 / 20 / 21 / 23). Return -4 on a
// shape the block layout cannot express (ncols not a block multiple).
extern "C" LAIATH_API
int laiath_dequant_matvec_iq4_xs(const void* weight, const float* input, float* output, int nrows, int ncols) {
    if (!iq_shape_ok(23, nrows, ncols)) return -4;
    IQ_FFI_TRY_BEGIN
        iq_launch_gemv<IqFmt::IQ4_XS>(get_queue(), weight, input, output, nrows, ncols);
        return 0;
    IQ_FFI_TRY_END("iq4_xs matvec")
}

extern "C" LAIATH_API
int laiath_dequant_matvec_iq4_nl(const void* weight, const float* input, float* output, int nrows, int ncols) {
    if (!iq_shape_ok(20, nrows, ncols)) return -4;
    IQ_FFI_TRY_BEGIN
        iq_launch_gemv<IqFmt::IQ4_NL>(get_queue(), weight, input, output, nrows, ncols);
        return 0;
    IQ_FFI_TRY_END("iq4_nl matvec")
}

extern "C" LAIATH_API
int laiath_dequant_matvec_iq3_s(const void* weight, const float* input, float* output, int nrows, int ncols) {
    if (!iq_shape_ok(21, nrows, ncols)) return -4;
    IQ_FFI_TRY_BEGIN
        iq_launch_gemv<IqFmt::IQ3_S>(get_queue(), weight, input, output, nrows, ncols);
        return 0;
    IQ_FFI_TRY_END("iq3_s matvec")
}

// IQ3_XXS (ggml 18) decode matvec. Reuse before new: the IQ3_S entry contract
// and the shared IqGemvKernel<F> body with F = IQ3_XXS (one more IqFmt arm in
// iq_decode16), not a new kernel family. Shapes with an even block count (ncols % 512 == 0, ncols <= 32768)
// take the ESIMD row-range body `iq3xxs_rr_esimd` (speed; same fp32 function, different summation order).
extern "C" LAIATH_API
int laiath_dequant_matvec_iq3_xxs(const void* weight, const float* input, float* output, int nrows, int ncols) {
    if (!iq_shape_ok(18, nrows, ncols)) return -4;
    IQ_FFI_TRY_BEGIN
        iq_launch_gemv<IqFmt::IQ3_XXS>(get_queue(), weight, input, output, nrows, ncols);
        return 0;
    IQ_FFI_TRY_END("iq3_xxs matvec")
}

// KD2 m-row decode GEMV: output[m, nrows] = input[m, ncols] x dequant(W)^T for
// dtype 18 / 20 / 21 / 23, 1 <= m <= 8. Row t is bit-identical to the decode entry
// on input row t (m = 1 IS the decode entry). -4 on a bad dtype / shape / m.
extern "C" LAIATH_API
int laiath_dequant_matvec_iq_m(int dtype, const void* weight, const float* input, float* output,
                               int m, int nrows, int ncols) {
    if (!weight || !input || !output || m < 1 || m > IQ_MROW_MAX || !iq_shape_ok(dtype, nrows, ncols)) return -4;
    IQ_FFI_TRY_BEGIN
        auto& q = get_queue();
        static std::atomic<bool> logged{false};
        if (m > 1 && !logged.exchange(true, std::memory_order_relaxed))
            std::fprintf(stderr, "[laiath] KERNEL-TIER op=iq_gemv_mrow tier=fast\n");
        switch (dtype) {
            case 18: iq_launch_gemv_mrow<IqFmt::IQ3_XXS>(q, weight, input, output, m, nrows, ncols); return 0;
            case 20: iq_launch_gemv_mrow<IqFmt::IQ4_NL>(q, weight, input, output, m, nrows, ncols); return 0;
            case 21: iq_launch_gemv_mrow<IqFmt::IQ3_S>(q, weight, input, output, m, nrows, ncols); return 0;
            case 23: iq_launch_gemv_mrow<IqFmt::IQ4_XS>(q, weight, input, output, m, nrows, ncols); return 0;
            default: return -4;
        }
    IQ_FFI_TRY_END("iq m-row matvec")
}

// Dequantise a whole [nrows, ncols] IQ tensor to bf16 [nrows, ncols] (test
// and staging entry; the prefill GEMM calls laiath_iq_dequant_launch).
extern "C" LAIATH_API
int laiath_dequant_iq_to_bf16(int dtype, const void* packed, void* out_bf16, int nrows, int ncols) {
    IQ_FFI_TRY_BEGIN
        return laiath_iq_dequant_launch(get_queue(), dtype, packed, nullptr, out_bf16, true, nrows, nrows, ncols);
    IQ_FFI_TRY_END("iq dequant_to_bf16")
}

// Gather + dequantise rows ids[0..n_ids) of an IQ tensor to f32
// [n_ids, ncols] (embed gather on device; ids is a device pointer, or null
// for rows 0..n_ids). An id outside [0, nrows_src) yields a zero row.
extern "C" LAIATH_API
int laiath_dequant_iq_rows_f32(int dtype, const void* packed, const int32_t* ids, float* out,
                               int n_ids, int nrows_src, int ncols) {
    IQ_FFI_TRY_BEGIN
        return laiath_iq_dequant_launch(get_queue(), dtype, packed, ids, out, false, n_ids, nrows_src, ncols);
    IQ_FFI_TRY_END("iq dequant_rows_f32")
}
