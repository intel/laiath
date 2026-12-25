# llama.cpp Hidden-State Debug — Native C++ & Python ctypes Dumpers and Deep Recipes

Companion reference for [`../llama_debug.md`](../llama_debug.md). Contains the portable C++ `hs-dump.cpp` + `CMakeLists.txt` source (Paths 1 & 2), `qwen35moe` ggml node-naming internals, the `llama-cpp-python` `golden_dump.py` ctypes script + struct ABI notes (Path 3), and container/CUDA/AVX-512 build troubleshooting.

---

## 1. Native C++ Hidden-State Dumper (`examples/hs-dump/`) — Paths 1 & 2

Portable across Linux (`gcc`/CUDA, Path 1) and Windows (`MSVC`/CPU, Path 2). Place both files in `<llama.cpp>/examples/hs-dump/` and add `add_subdirectory(hs-dump)` right after `add_subdirectory(eval-callback)` in `<llama.cpp>/examples/CMakeLists.txt`.

### `examples/hs-dump/hs-dump.cpp`

```cpp
#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "ggml.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>
#ifdef _WIN32
#  include <direct.h>
#  define HS_MKDIR(path) _mkdir(path)
#else
#  include <sys/stat.h>
#  define HS_MKDIR(path) mkdir(path, 0755)
#endif

// Dumps residual-stream hidden states (model.input_embed, l_out-<il>, norm)
// from a single prefill pass to .npy files in $HS_DUMP_OUT.
static bool is_target(const std::string & name) {
    return name == "model.input_embed" ||
           name == "norm" ||
           (name.rfind("l_out-", 0) == 0);
}

struct captured {
    std::vector<float> data;
    int64_t n_tok  = 0;
    int64_t n_embd = 0;
};

static std::map<std::string, captured> g_cap;

static bool hs_cb_eval(struct ggml_tensor * t, bool ask, void * user_data) {
    (void) user_data;
    std::string name = t->name;
    if (ask) {
        return is_target(name);
    }
    if (!is_target(name) || g_cap.find(name) != g_cap.end() || t->type != GGML_TYPE_F32) {
        return true;  // keep first occurrence only (prefill pass, f32)
    }
    captured c;
    c.n_tok  = t->ne[1];
    c.n_embd = t->ne[0];
    c.data.resize((size_t) c.n_tok * (size_t) c.n_embd);
    ggml_backend_tensor_get(t, c.data.data(), 0, ggml_nbytes(t));  // CPU + CUDA safe
    g_cap[name] = std::move(c);
    return true;
}

static void save_npy_f32(const std::string & path, const float * data, int64_t n_tok, int64_t n_embd) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) { LOG_ERR("failed to open %s for writing\n", path.c_str()); return; }
    char header[256];
    int hlen = snprintf(header, sizeof(header),
        "{'descr': '<f4', 'fortran_order': False, 'shape': (%lld, %lld), }",
        (long long) n_tok, (long long) n_embd);
    int pad = (64 - ((10 + hlen + 1) % 64)) % 64;
    std::string hdr(header, hlen);
    hdr.append(pad, ' ');
    hdr += '\n';
    uint16_t hdr_len = (uint16_t) hdr.size();
    uint8_t ver[2] = {1, 0};
    fwrite("\x93NUMPY", 1, 6, f);
    fwrite(ver, 1, 2, f);
    fwrite(&hdr_len, 2, 1, f);
    fwrite(hdr.data(), 1, hdr.size(), f);
    fwrite(data, sizeof(float), (size_t) n_tok * (size_t) n_embd, f);
    fclose(f);
}

static void save_npy_i32(const std::string & path, const int32_t * data, int64_t n) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) { LOG_ERR("failed to open %s for writing\n", path.c_str()); return; }
    char header[256];
    int hlen = snprintf(header, sizeof(header),
        "{'descr': '<i4', 'fortran_order': False, 'shape': (%lld,), }", (long long) n);
    int pad = (64 - ((10 + hlen + 1) % 64)) % 64;
    std::string hdr(header, hlen);
    hdr.append(pad, ' ');
    hdr += '\n';
    uint16_t hdr_len = (uint16_t) hdr.size();
    uint8_t ver[2] = {1, 0};
    fwrite("\x93NUMPY", 1, 6, f);
    fwrite(ver, 1, 2, f);
    fwrite(&hdr_len, 2, 1, f);
    fwrite(hdr.data(), 1, hdr.size(), f);
    fwrite(data, sizeof(int32_t), (size_t) n, f);
    fclose(f);
}

int main(int argc, char ** argv) {
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    const char * out_dir_env = std::getenv("HS_DUMP_OUT");
    std::string out_dir = out_dir_env ? out_dir_env : "./hs_dump_out";
    HS_MKDIR(out_dir.c_str());

    llama_backend_init();
    llama_numa_init(params.numa);
    params.cb_eval           = hs_cb_eval;
    params.cb_eval_user_data = nullptr;
    params.warmup            = false;

    auto llama_init = common_init_from_params(params);
    auto * model = llama_init->model();
    auto * ctx   = llama_init->context();
    if (model == nullptr || ctx == nullptr) {
        LOG_ERR("failed to init\n");
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> tokens = common_tokenize(ctx, params.prompt, llama_vocab_get_add_bos(vocab), true);
    if (tokens.empty()) {
        LOG_ERR("no input tokens - provide a prompt with '-p'\n");
        return 1;
    }

    // Request outputs on all prompt positions so row-selected nodes never collapse to [1, n_embd]
    llama_batch batch = llama_batch_init((int32_t) tokens.size(), 0, 1);
    for (size_t i = 0; i < tokens.size(); ++i) {
        batch.token[i]     = tokens[i];
        batch.pos[i]       = (llama_pos) i;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i]    = 1;
    }
    batch.n_tokens = (int32_t) tokens.size();
    if (llama_decode(ctx, batch)) {
        LOG_ERR("failed to eval\n");
        llama_batch_free(batch);
        return 1;
    }
    llama_batch_free(batch);

    std::vector<int32_t> token_ids(tokens.begin(), tokens.end());
    save_npy_i32(out_dir + "/token_ids.npy", token_ids.data(), (int64_t) token_ids.size());

    int32_t n_layer = llama_model_n_layer(model);
    auto dump_one = [&](const std::string & key, const std::string & fname) {
        auto it = g_cap.find(key);
        if (it == g_cap.end()) { LOG_ERR("tensor '%s' was not captured\n", key.c_str()); return; }
        save_npy_f32(out_dir + "/" + fname, it->second.data.data(), it->second.n_tok, it->second.n_embd);
    };

    dump_one("model.input_embed", "input_embed.npy");
    for (int32_t il = 0; il < n_layer; ++il) {
        char key[64], fname[64];
        snprintf(key, sizeof(key), "l_out-%d", il);
        snprintf(fname, sizeof(fname), "layer_%02d.npy", il);
        dump_one(key, fname);
    }
    dump_one("norm", "final_norm.npy");
    llama_backend_free();
    return 0;
}
```

### `examples/hs-dump/CMakeLists.txt`

```cmake
set(TARGET llama-hs-dump)
add_executable(${TARGET} hs-dump.cpp)
install(TARGETS ${TARGET} RUNTIME)
target_link_libraries(${TARGET} PRIVATE llama-common llama ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)
```

### Why `norm` (NOT `result_norm` or `h_nextn`) is `final_norm` (Gotcha A.5.1)

In `build_norm()` (`src/llama-graph.cpp`), `llama.cpp` emits `"norm"` **before** multiplying by `model.output_norm.weight` (`std == 1.0000` exact), whereas `"h_nextn"` and `"result_norm"` (`qwen35moe.cpp`) are **post**-weight-scaled (`~2.5×` magnitude, `cos ~0.988` if mis-compared against pre-weight `final_norm`). General naming rule (`llama_context::graph_get_cb`): `cb(t, "base", il)` produces `"base-<il>"` (`il >= 0`) or `"base"` (`il == -1`).

---

## 2. Path 3 Python `ctypes` Dumper (`golden_dump.py`)

Hooks `cb_eval` via `libggml-base.so` (`.dll` on Windows). Note: `Llama.__init__` builds the context before `cb_eval` can be set, so `llama_new_context_with_model` MUST rebuild `llm._ctx.ctx` with `cb_eval` attached, and `TH` struct offsets match `ggml 0.15.x` (`llama-cpp-python 0.3.32`):

```python
import argparse, ctypes, os
import numpy as np
import llama_cpp
from llama_cpp import Llama

MODEL = "/path/to/your/model.gguf"
LIB = os.path.join(os.path.dirname(llama_cpp.__file__), "lib", "libggml-base.so")  # .dll on Windows
g = ctypes.CDLL(LIB)
g.ggml_get_name.restype = ctypes.c_char_p; g.ggml_get_name.argtypes = [ctypes.c_void_p]
g.ggml_nbytes.restype = ctypes.c_size_t; g.ggml_nbytes.argtypes = [ctypes.c_void_p]
g.ggml_backend_tensor_get.restype = None
g.ggml_backend_tensor_get.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]

class TH(ctypes.Structure):  # ggml_tensor header (ggml 0.15.x; switch to Path 1/2 if ABI shifts)
    _fields_ = [("type", ctypes.c_int), ("buffer", ctypes.c_void_p),
                ("ne", ctypes.c_int64 * 4), ("nb", ctypes.c_size_t * 4)]

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=MODEL)
ap.add_argument("--prompt", default="The capital of France is")
ap.add_argument("--chat", action="store_true")
ap.add_argument("--out", default="./golden.npz")
ap.add_argument("--n-ctx", type=int, default=8192)
ap.add_argument("--n-gpu-layers", type=int, default=0)  # 0 = CPU, -1 = CUDA
args = ap.parse_args()

TARGET = lambda n: n == "model.input_embed" or n.startswith("l_out-") or n == "norm"
cap = {}
def cb(t, ask, ud):
    name = g.ggml_get_name(t).decode("utf-8", "replace")
    if ask:
        return TARGET(name)
    if name in cap or not TARGET(name):
        return True
    h = ctypes.cast(t, ctypes.POINTER(TH)).contents
    if h.type != 0:  # GGML_TYPE_F32
        return True
    ne = [int(x) for x in h.ne]
    nb = g.ggml_nbytes(t)
    buf = (ctypes.c_char * nb)()
    g.ggml_backend_tensor_get(t, buf, 0, nb)
    cap[name] = np.frombuffer(buf, dtype=np.float32).copy().reshape(ne[1], ne[0])
    return True
CB = llama_cpp.ggml_backend_sched_eval_callback(cb)

llm = Llama(model_path=args.model, n_ctx=args.n_ctx, n_gpu_layers=args.n_gpu_layers, verbose=False)
llm.context_params.cb_eval = CB
llm.context_params.cb_eval_user_data = ctypes.c_void_p(0)
newctx = llama_cpp.llama_new_context_with_model(llm._model.model, llm.context_params)
assert newctx, "ctx rebuild failed"
llm._ctx.ctx = newctx
llm._ctx.memory = llama_cpp.llama_get_memory(newctx)

if args.chat:
    from llama_cpp.llama_chat_format import Jinja2ChatFormatter
    tmpl = llm.metadata["tokenizer.chat_template"]
    fmt = Jinja2ChatFormatter(template=tmpl, eos_token="<|im_end|>", bos_token="", add_generation_prompt=True)
    text = fmt(messages=[{"role": "user", "content": args.prompt}]).prompt
    toks = llm.tokenize(text.encode(), add_bos=False, special=True)
else:
    toks = llm.tokenize(args.prompt.encode(), add_bos=True)

llm.reset()
llm.eval(toks)

nlayer = llama_cpp.llama_model_n_layer(llm._model.model)
save = {"token_ids": np.array(toks, dtype=np.int32)}
if "model.input_embed" in cap:
    save["input_embed"] = cap["model.input_embed"]
for i in range(nlayer):
    if f"l_out-{i}" in cap:
        save[f"layer_{i:02d}"] = cap[f"l_out-{i}"]
if "norm" in cap:
    save["final_norm"] = cap["norm"]
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
np.savez(args.out, **save)
print("SAVED", args.out, "keys", len(save), "tokens", toks)
```

---

## 3. Environment & Build Troubleshooting Catalog

1. **Installing `cuda-toolkit-*` inside a running container revokes GPU cgroup access (A.3.1):**
   `nsight` dpkg triggers run host `systemctl daemon-reload`, causing `nvidia-smi` -> `Failed to initialize NVML` (`nvidia-container-toolkit` #1730) and silent CPU fallback. Always verify `nvidia-smi -L`; if lost, ask the host operator to `docker restart <container>` (files persist).
2. **`tools/ui` CMake download hangs without `https_proxy` (A.3.2):**
   In containers without `npm`, CMake `file(DOWNLOAD)` fetches the prebuilt webui tarball from `huggingface.co` and hangs indefinitely if `https_proxy` is unset during `cmake --build`. Kill stuck `cmake` and re-run with `https_proxy` exported.
3. **`pkill -f` kills its own SSH subshell (A.3.3 / C.3.1):**
   Use bracket character classes (`pkill -9 -f "[l]lama-server"` or `pkill -9 -f "[l]lama_cpp.server"`).
4. **`llama-cli -no-cnv` enters an infinite `> ` REPL loop on `/dev/null` (A.3.4):**
   Current `ggml-org/llama.cpp` removed `-no-cnv` from `llama-cli`; always use `llama-completion` for one-shot CLI generation.
5. **Silent exit `127` on `x @ y` in `compare.py` without AVX-512 (Part 2.3 / B.5):**
   On CPUs without AVX-512 (`HAS_AVX512_1 - Failed`), some conda OpenBLAS/NumPy builds execute illegal AVX-512 instructions on `x @ y` and exit `127` with zero output. Smoke-test `python -c "import numpy as np; print(np.random.rand(10240) @ np.random.rand(10240))"` and switch Python envs if it crashes.
6. **Cross-path equivalence baseline (A.6 / B.6):**
   Across Path 1 (CUDA `ggml-org/llama.cpp`), Path 2 (MSVC CPU), and Path 3 (`llama-cpp-python`), `input_embed` is bit-identical and all 40 layers + `final_norm` stay at `cos >= 0.9985` (`>= 0.9995` GPU-vs-GPU).
