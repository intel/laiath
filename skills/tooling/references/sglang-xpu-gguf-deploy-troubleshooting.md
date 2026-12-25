# Deploy sglang GGUF on Intel XPU — Troubleshooting, Config & RAM Failure Catalog

Companion reference for [`../sglang-xpu-gguf-deploy.md`](../sglang-xpu-gguf-deploy.md). Contains build-cache recovery procedures, CRLF/patch failure details, composite HF `config.json` crash diagnostics, and iGPU Level-Zero host-RAM leak behavior.

---

## 1. Source Line-Ending & Patch Application Pitfalls (§1 & §6)

- **Verify LF explicitly (`file <path>`):** Do not trust `core.autocrlf=false` alone when staging from Windows. `file <path>` reports `"with CRLF line terminators"` when wrong.
- **Re-clone beats `sed` on patches:** `sed -i 's/\r$//' <patchfile>` fixes CRLF in place, but re-cloning cleanly is safer because whitespace-damaged hunks can apply cleanly on context while misapplying or failing on test/workflow files (e.g. `.github/workflows/*` or `tests/*` hunks that touch non-runtime files and can be dropped if needed).
- **Launcher shell scripts inside the container (§6):** Even if patches applied cleanly, `scripts/*.sh` tarred from a Windows checkout fail at container startup with `$'\r': command not found` or `set: pipefail: invalid option name`. Fix inside the container with `sed -i 's/\r$//' scripts/*.sh`.

---

## 2. Docker BuildKit Cache, OOM & Layer-Invalidation Details (§2)

- **Tracking silent multi-hour SYCL compiles:** BuildKit caps per-step log capture around ~2 MiB, so the `docker build` log tail goes silent during the 2–3+ hour `-j2` kernel build. Confirm live progress on the host via:
  ```bash
  ps aux | grep -E '[c]c1plus|[c]lang -cc1'
  ```
  Watch `-main-file-name` advance through FMHA decode batches (`1 -> 2 -> 4 -> 8 -> 16`) and `GroupGemm*_inst` variants.
- **`DPCPP_SYCL_TARGET` silicon mismatch:** Xe2/Battlemage (including Panther Lake integrated Xe2) MUST use `DPCPP_SYCL_TARGET=bmg`. `cri` targets Xe3P, which compiles a non-overlapping kernel source list and leaves the MoE W4A16 GEMM kernel list empty on `bmg` hardware.
- **Aggressive BuildKit cache reclamation when `/` drops below ~5–10 GB:**
  Plain `docker builder prune -f` (without `-a`) often reclaims `0 B` because failed build layers are still referenced by the current context. Run:
  ```bash
  docker builder prune -af && docker image prune -af
  ```
  `-a` removes any image with zero active container references (leaving running containers untouched), including pre-pulled base images — immediately re-run `docker pull` on both `intel/omix` and `intel/pytorch` base images before restarting `docker build` (avoids `docker buildx` `auth.docker.io` metadata timeouts).
- **`COPY . .` invalidation:** Editing any patch or script inside the build context invalidates `COPY . .` and forces a full re-compile of downstream kernel wheels. Verify all patches before starting the multi-hour compile.

---

## 3. Why Auto-Derived or Flattened HF Configs Crash (§4)

1. **Silent wrong-family fallback without `SGLANG_GGUF_HF_CONFIG_DIR`:**
   `transformers` `AutoConfig.from_pretrained(gguf_file=...)` lacks a key-mapping table for custom GGUF architecture tags such as `qwen35moe`. It silently falls back to `qwen3_moe` instead of `qwen3_5_moe`, misreading GGUF metadata prefixes (e.g. defaulting `moe_intermediate_size` to `768` when `expert_feed_forward_length` is `512`). Weights load and the server starts, then the first request crashes with:
   ```text
   TypeError: 'NoneType' object is not subscriptable
   # inside _mamba_radix_cache_v2_req_prepare_for_extend
   ```
   Always verify the `"Load weight end"` startup log prints the real `type=<YourModelClass>` (e.g. `Qwen3_5MoeForConditionalGeneration`), never a generic fallback class.
2. **Why composite `config.json` MUST NOT be flattened to `text_config`:**
   Even for a text-only GGUF with no `mmproj`, flattening an upstream composite config (`model_type: "qwen3_5_moe"` wrapping `text_config` + `vision_config`) breaks instantiation two ways:
   - Multimodal processor init still reads `vision_start_token_id` off the outer config and crashes when absent.
   - The composite model class builds a vision submodule expecting `vision_config` to be a typed `PretrainedConfig` object (not a raw `dict`), which only the composite parent config class constructs automatically on load.
3. **Mandatory `model.safetensors.index.json`:**
   `_get_gguf_weights_map_xpu_qwen35` enumerates HF parameter names (`model.language_model.layers.N.*`, `lm_head.weight`) from `model.safetensors.index.json`. Omitting it raises `RuntimeError: No safetensors index or shard found in <dir>`.
4. **Reasoning special-token fragmentation (`<think>` / `</think>`):**
   Constrained-decoding grammar backends require `<think>` and `</think>` to encode to single token IDs. If `tokenizer.encode('</think>', add_special_tokens=False)` returns multiple IDs, run:
   ```python
   tokenizer.add_special_tokens({'additional_special_tokens': ['<think>', '</think>']})
   tokenizer.save_pretrained('/tmp/fixed-tok')
   ```
   (Reuses existing vocab IDs without changing `len(tokenizer)`; `docker cp` from `/tmp/fixed-tok` back to the host `GGUF_CFG_DIR` since `/models` is mounted `readonly`.)

---

## 4. iGPU Host-RAM Footprint & Post-SIGKILL Driver Leak (§9)

Observed RSS progression for a ~35B-A3B `Q4_K_M` GGUF (~22 GB on disk) on integrated Xe2 (shared host RAM = VRAM):

| Stage | Observed Memory |
| --- | --- |
| Weight load (correct GDN config) | `~24.4 GB` RSS |
| + Mamba/GDN cache | `~26.3 GB` RSS |
| + KV cache (small `max_running_requests`) | `~28.5 GB` `"avail"` reported by sglang |
| First-request ESIMD/Triton JIT compile spike | Up to `~38 GB` `total-vm` / `~23 GB` `anon-rss` on scheduler process |

- **Tuning `--mem-fraction-static`:**
  - `0.8` (script default) OOM-kills on 16–32 GB boxes.
  - `0.4` fails cleanly at pool sizing (`RuntimeError: Not enough memory. Please try to increase --mem-fraction-static.`) — signal to raise slightly.
  - `0.5–0.6` is the working window on a freshly booted `>= 40 GB` RAM box after stopping unrelated containers.
- **Level-Zero / SYCL leaked host RAM after `SIGKILL`:**
  When the sglang scheduler is OOM-killed or `SIGKILL`ed on an Intel iGPU, Level-Zero driver-held memory remains pinned in host RAM (`free -h` stays stuck at a ~28–32 GB `"used"` floor with no owning PID in `ps aux`), and neither `docker restart` nor `docker stop && docker start` reclaims it. **Only a full host reboot clears leaked iGPU driver memory** — reboot between failed OOM tuning attempts before trusting `free -h`.
