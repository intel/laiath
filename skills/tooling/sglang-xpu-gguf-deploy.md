# Deploy sglang (Intel analytics-zoo fork) with GGUF Q4_K_M on Intel XPU

Runbook for standing up Intel's `analytics-zoo/sglang` fork (`dev-bmg` branch) to serve a `Q4_K_M`
GGUF checkpoint (e.g. Qwen3.6-35B-A3B Gated-DeltaNet/GDN hybrid MoE) on Intel Xe2/BMG hardware from
a clean Docker + iGPU host. Deep build-cache recovery, composite-config crash traces, and iGPU driver
RAM-leak details live in
[`references/sglang-xpu-gguf-deploy-troubleshooting.md`](references/sglang-xpu-gguf-deploy-troubleshooting.md).

> **Fork requirement:** Do NOT use vanilla `sgl-project/sglang` + `sgl-project/sgl-kernel-xpu` —
> upstream lacks XPU GGML/GGUF dequant kernels (`sgl_kernel.quantization`). Only
> `analytics-zoo/sglang` (`dev-bmg`, paired with `intel/llm-scaler`'s `sglang/` patches) ships the
> custom ESIMD GGUF/GDN kernels and `SGLANG_GGUF_HF_CONFIG_DIR` loader path.

## 0. Prerequisites

- Linux host with Intel Xe2 (BMG or PTL-class) GPU exposing `/dev/dri/card0` + `/dev/dri/renderD128`.
- Working Docker daemon, **>= 40 GB free disk** before building, and **>= 40 GB free host RAM** (fresh
  boot, unrelated containers stopped) to serve a ~35B-A3B `Q4_K_M` GGUF (§9).
- Outbound access to Docker Hub and `pypi.org` / `download.pytorch.org` (via proxy if needed). When
  GitHub or `huggingface.co` is blocked on the target box, clone/tar on an internet-connected host and
  `scp` tarballs (§1), and use `https://hf-mirror.com/<org>/<repo>/raw/main/<file>` for small JSON configs (§4).

## 1. Pre-fetch LF-clean sources and transfer to the target box

`git apply` inside Docker requires **LF** line endings (`core.autocrlf=false`; verify with `file <path>`):

```bash
git clone -c core.autocrlf=false https://github.com/analytics-zoo/sglang.git sglang-upstream
cd sglang-upstream && git fetch origin dev-bmg --depth 1 && git checkout -b dev-bmg FETCH_HEAD && rm -rf .git

# Only if not already vendored by the fork's Dockerfile:
git clone -c core.autocrlf=false https://github.com/sgl-project/sgl-kernel-xpu.git
cd sgl-kernel-xpu && git checkout <pinned-commit-from-Dockerfile> && rm -rf .git

# Grab intel/llm-scaler (Dockerfile + patches) and the pinned oneCCL installer URL from Dockerfile:
git clone --depth 1 https://github.com/intel/llm-scaler.git
tar czf sglang-upstream.tar.gz sglang-upstream
tar czf sgl-kernel-xpu.tar.gz sgl-kernel-xpu
tar czf llm-scaler.tar.gz --exclude=llm-scaler/.git llm-scaler
scp *.tar.gz ops@<target-box>:~/sglang-build/
```

## 2. Build the Docker image safely (no in-Dockerfile `git clone`, `-j2` OOM cap)

1. **Pre-pull base images explicitly** (`docker pull intel/omix:...` and `docker pull intel/pytorch:xpu-...`)
   before `docker build` so `buildx` does not time out resolving metadata on `auth.docker.io`.
2. **Replace network fetches in `Dockerfile`:** Swap `git clone` and `curl` oneCCL steps with local
   `cp -r /llm-scaler/sglang/<pre-fetched-dir> <dir>` (avoiding self-copy when `WORKDIR` already matches).
3. **Mandatory build-time safety settings:**
   - **Cap Ninja/CMake parallelism to `2`:** Set `CMAKE_BUILD_PARALLEL_LEVEL=2` on the `sgl-kernel-xpu`
     wheel build and `MAX_JOBS=2 CMAKE_BUILD_PARALLEL_LEVEL=2` on custom ESIMD kernels (`-j4` and
     `nproc` OOM-kill `docker-buildx`; `-j2` takes 2–3+ hours safely).
   - **Match silicon target:** Pass `--config-settings=cmake.define.DPCPP_SYCL_TARGET=bmg` for Xe2/BMG/PTL
     (never `cri`, which is Xe3P and omits `bmg` MoE W4A16 GEMM kernels).
   - **Cache & layer hygiene:** Editing any file in the build context invalidates `COPY . .`. If disk
     falls below ~5–10 GB after a failed build, prune with `docker builder prune -af && docker image prune -af`
     and immediately re-pull both base images (see Troubleshooting § 2).

## 3. Stage the GGUF checkpoint on the host

Place the GGUF under a host directory mounted into the container, e.g.
`~/laiath-models/<Model>-UD-Q4_K_M/<Model>-UD-Q4_K_M.gguf`.

## 4. Build `SGLANG_GGUF_HF_CONFIG_DIR` (NEVER auto-derive from GGUF)

`AutoConfig.from_pretrained(gguf_file=...)` silently mis-maps custom GGUF tags like `qwen35moe` onto
`qwen3_moe` and crashes on first inference (`_mamba_radix_cache_v2_req_prepare_for_extend`). Create a
sibling directory (`GGUF_CFG_DIR`, exported as `SGLANG_GGUF_HF_CONFIG_DIR`) holding **three mandatory items**:

1. **Exact upstream HF `config.json` (unflattened):** Fetch verbatim from the base HF model repo
   (`curl -sL https://hf-mirror.com/<org>/<repo>/raw/main/config.json`), cross-checking dimensions against
   `gguf.GGUFReader` metadata. **Keep nested composite `text_config` + `vision_config` intact** even for
   text-only GGUFs (flattening crashes instantiation; see Troubleshooting § 3).
2. **Exact `model.safetensors.index.json`:** Fetch from the same HF repo (a few hundred KB, no weights).
   Required by `_get_gguf_weights_map_xpu_qwen35` to map GGUF tensors to HF parameter names.
3. **Tokenizer with single-token `<think>` / `</think>`:** Extract via
   `AutoTokenizer.from_pretrained(<gguf-dir>, gguf_file=<name>.gguf)`, verify
   `len(tokenizer.encode('</think>', add_special_tokens=False)) == 1`, and if `> 1`, register
   `tokenizer.add_special_tokens({'additional_special_tokens': ['<think>', '</think>']})` + `save_pretrained`
   (via container `/tmp` + `docker cp` out since `/models` is read-only).

## 5. Patch `mm_disabled_models` for text-only `ForConditionalGeneration` GGUF runs

`ModelConfig.__init__` defaults `enable_multimodal = True` unless the class is in `mm_disabled_models`
(and `--enable-multimodal` has no `=False` inverse). Patch inside the container (and `docker commit` to
a `-patched` tag if recreating containers):

```python
p = '/opt/venv/lib/python3.12/site-packages/sglang/srt/configs/model_config.py'
s = open(p).read()
s = s.replace(
    'mm_disabled_models = [\n                "Gemma3ForConditionalGeneration",\n                "Llama4ForConditionalGeneration",\n                "Step3VLForConditionalGeneration",\n            ]',
    'mm_disabled_models = [\n                "Gemma3ForConditionalGeneration",\n                "Llama4ForConditionalGeneration",\n                "Step3VLForConditionalGeneration",\n                "Qwen3_5MoeForConditionalGeneration",\n                "Qwen3_5ForConditionalGeneration",\n            ]',
)
open(p, 'w').write(s)
```

Confirm startup logs print `Multimodal is disabled for qwen3_5_moe.`

## 6. Launch the server

```bash
docker run -dit --name sglang-dev \
  --device=/dev/dri \
  --mount type=bind,src=/dev/dri/by-path,dst=/dev/dri/by-path,readonly \
  --shm-size 16g --net=host \
  --mount type=bind,src=<host-models-dir>,dst=/models,readonly \
  --entrypoint /bin/bash <image>:<tag> -i

# Inside the container (normalize CRLF on scripts/*.sh first if tarred from Windows: sed -i 's/\r$//' scripts/*.sh):
cd /llm-scaler/sglang
export ZE_AFFINITY_MASK=0                  # single-GPU box: "0", never "0,1"
export MODEL_PATH=/models/<Model>-UD-Q4_K_M/<Model>-UD-Q4_K_M.gguf
export GGUF_CFG_DIR=/models/<Model>-hfcfg   # built in §4
export TP_SIZE=1
export MEM_FRACTION_STATIC=0.5             # 0.5-0.6 safe range on >=40GB iGPU; 0.8 default OOMs
bash scripts/start_qwen3_6_service.sh > /tmp/sglang_server.log 2>&1
```

Expected log progression: `Load weight begin` -> `Load weight end...type=<YourModelClass>` (if `type=`
is a generic fallback class, fix §4 immediately!) -> `Mamba Cache is allocated...` -> `KV Cache is allocated...`
-> `Tree cache initialized...` -> `The server is fired up and ready to roll!`.

## 7. Verify `/v1/models` first, then run first-request JIT smoke test

1. **Cheap readiness check (`/v1/models`):** Always run `curl -s http://127.0.0.1:30000/v1/models`
   first to confirm the HTTP server and scheduler survived init.
2. **First completion (`--max-time 240`):** First inference JIT-compiles ESIMD/Triton kernels (3+ min
   and a transient RAM spike up to ~38 GB VM):
   ```bash
   curl -s --max-time 240 http://127.0.0.1:30000/v1/chat/completions \
     -H 'Content-Type: application/json' \
     -d '{"model": "<served-model-name>",
          "messages": [{"role": "user", "content": "Say hello in exactly 5 words."}],
          "max_tokens": 50, "temperature": 0}'
   ```
   `curl` exit `52` (empty reply) means the scheduler crashed mid-JIT — check
   `docker exec sglang-dev pgrep -af sglang.launch_server` and `/tmp/sglang_server.log`.

## 8. iGPU host-RAM budget & stopping rule (§9–§10)

- **Shared iGPU pool:** Host RAM and GPU VRAM are the same physical memory (`~24.4 GB` weights ->
  `~28.5 GB` with Mamba+KV caches -> `~38 GB` VM spike during first-request JIT; full table in
  [`references/sglang-xpu-gguf-deploy-troubleshooting.md`](references/sglang-xpu-gguf-deploy-troubleshooting.md) § 4).
- **Reboot after any `SIGKILL`/OOM:** A killed sglang scheduler on Intel iGPU leaks Level-Zero driver
  RAM at the OS level across container restarts; **reboot the host** before re-testing memory settings.
- **Well-evidenced stopping rule:** If a `< 40 GB` box still OOMs after tuning `MEM_FRACTION_STATIC`
  (`0.5–0.6`) on a clean boot, report the exact stage reached (weight load / cache alloc / server-ready /
  first-request JIT) and RSS at OOM — the architecture, config, and kernel path are proven; remaining
  headroom is a hardware capacity bound.
