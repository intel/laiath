# Third-party notices

This repository contains or links the third-party components below. Each
vendored component keeps its upstream licence file next to it; this page is the
index. Repository root licence: Apache-2.0 (see `LICENSE` at the repository root).

## Vendored front-end libraries

Path: `skills/governance/harness-monitor/scripts/static/vendor/` (provenance and
integrity hashes in `VENDOR.md` there; licence files are kept beside the code).

| Component | Version | Licence | Upstream | Licence file |
|---|---|---|---|---|
| diff2html | 3.4.56 | MIT (Copyright 2014-2016 Rodrigo Fernandes) | https://github.com/rtfpessoa/diff2html | `LICENSE.diff2html.md` |
| jsdiff (npm `diff`) | 8.0.4 | BSD-3-Clause (Copyright (c) 2009-2015, Kevin Decker) | https://github.com/kpdecker/jsdiff | `LICENSE.jsdiff` |
| marked | 18.1.2 | MIT (Copyright (c) 2018+, MarkedJS; Copyright (c) 2011-2018, Christopher Jeffrey) | https://github.com/markedjs/marked | `LICENSE.marked` |
| DOMPurify | 3.4.17 | MPL-2.0 OR Apache-2.0 (elected: Apache-2.0) | https://github.com/cure53/DOMPurify | `LICENSE.dompurify`, `LICENSE-MPL.dompurify` |
| json-formatter-js | 2.5.23 | MIT (Copyright (c) 2015 Mohsen Azimi) | https://github.com/mohsen1/json-formatter-js | `LICENSE.json-formatter-js` |

## Git submodules

| Component | Path | Upstream | Licence |
|---|---|---|---|
| vtune-lite (formerly unitrace in pti-gpu) | `skills/profiling/vtune-lite` | https://github.com/intel/vtune-lite | MIT (`LICENSE` at the pinned commit `f5ed98cb757acd71bacfc784af629a21826351c2`: "Copyright (C) 2026 Intel Corporation"; https://raw.githubusercontent.com/intel/vtune-lite/f5ed98cb757acd71bacfc784af629a21826351c2/LICENSE) |

The submodule is not copied into this repository; it is fetched from its
upstream URL (`.gitmodules`) and carries its own licence file.

## Cargo dependencies from crates.io

llguidance 1.9.1 and toktrie 1.9.1 (MIT, "Copyright (c) Microsoft Corporation";
upstream https://github.com/guidance-ai/llguidance) are fetched by Cargo from
crates.io (`laiath/Cargo.toml`). Caveat: 1.9.1 lacks upstream #390 (token-mask
cache not cleared on `Matcher::rollback`/`reset`); the engine does not call them.

## ggml quantization grid tables (llama.cpp)

`laiath/crates/laiath-model/src/dequant_ref.rs` (the IQ grid and sign tables in
its section "Grid tables transcribed from ggml-common.h") and the generated
`laiath/crates/laiath-kernels/sycl/esimd_iq2_grids.h` (derived from those tables)
contain data transcribed from `ggml-common.h` of
https://github.com/ggml-org/llama.cpp (commit 45c8ea83), licensed as follows:

```
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## kernel_optimizer

Files under `skills/optimization/kernel_optimizer/` copied or derived from other
projects (sycl-tla, cutlass-sycl, llama.cpp/ggml, vLLM, flash-linear-attention,
SGLang, BigDL/ipex-llm) are listed in
`skills/optimization/kernel_optimizer/THIRD_PARTY_NOTICES.md`. That file also
records the licence of HabanaAI vllm-fork (Apache-2.0); no file in the tree has
been identified as derived from it.
