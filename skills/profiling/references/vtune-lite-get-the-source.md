# vtune-lite: get the source

Moved from `skills/profiling/vtune-lite-setup-and-usage.md`; the original headings and text follow unchanged.

## 1. Get the Source

vtune-lite (https://github.com/intel/vtune-lite, MIT) is pinned as a git submodule at `skills/profiling/vtune-lite`:

```bash
git submodule update --init skills/profiling/vtune-lite
```

Pinned commit: `f5ed98cb757acd71bacfc784af629a21826351c2` ("VTune Lite first commit", 2026-12-07; `--version` prints `3.0.0 (f5ed98c...)`). The tool is at the submodule root (no `tools/unitrace/` subpath); the upstream README is `skills/profiling/vtune-lite/README.md`. Old history of the tool: https://github.com/intel/pti-gpu under `tools/unitrace`.

Name mapping from unitrace (no aliases for the old names exist; option flags such as `-d`, `-k`, `--chrome-kernel-logging`, `--device-timing`, `--output-dir-path` are unchanged):

| unitrace | vtune-lite |
|---|---|
| `unitrace` / `unitrace.exe` | `vtune-lite` / `vtune-lite.exe` |
| `libunitrace_tool.so` (`unitrace_tool.dll`) | `libvtune_lite_tool.so` (`vtune_lite_tool.dll`) |
| `UNITRACE_*` env vars | `VTUNE_LITE_*` |
| `PTI_ENABLE_COLLECTION`, `PTI_DEVICE_ID`, `PTI_SUB_DEVICE_ID` | `VTUNE_LITE_ENABLE_COLLECTION`, `VTUNE_LITE_DEVICE_ID`, `VTUNE_LITE_SUB_DEVICE_ID` |
| CMake `-DUNITRACE_*` | `-DVTUNE_LITE_*` |
| `uniview.py` | `vtune-lite-view` (command; module `vtune_lite_tools.view`) |
| `tracemerge/mergetrace.py` | `vtune-lite-mergetrace` |
| `metrics/analyzeperfmetrics.py` | `vtune-lite-perfmetrics` |
| `addrasm.py`, `summary/summary.py`, `summary/categorize.py` | `python3 -m vtune_lite_tools.addrasm` / `.summary.summary` / `.summary.categorize` (set `PYTHONPATH` to `scripts/` of the checkout) |

---
