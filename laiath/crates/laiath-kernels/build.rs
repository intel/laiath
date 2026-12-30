// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

// Windows- and Linux-specific logic lives in its own file; `os` re-exports
// whichever one matches the target so the rest of build.rs just calls
// `os::foo(...)` without any inline `cfg!(windows)` branching. Only one of
// the two files is even compiled in, via the `#[cfg]` on the `mod` itself.
#[cfg(windows)]
#[path = "build_windows.rs"]
mod os;
#[cfg(not(windows))]
#[path = "build_linux.rs"]
mod os;

/// Parallel-build degree for the SYCL compile/link stages.
///
/// `cargo` exports `NUM_JOBS` to build scripts (it tracks the `-j` value and
/// cooperates with the jobserver), so we use it as the worker count to avoid
/// oversubscribing the machine when cargo is already running other build
/// units in parallel. Falls back to a conservative default if unset/unparsable.
/// Shared-library filename for `base` on the current target: `<base>.dll` on
/// Windows, `lib<base>.so` on Linux -- the `lib`/`.so` form is required for
/// `cargo:rustc-link-lib=dylib=<base>` to resolve via `-l<base>` (the system
/// linker's default search convention on Unix).
fn shared_lib_filename(base: &str) -> String {
    os::shared_lib_filename(base)
}

fn build_jobs() -> usize {
    env::var("NUM_JOBS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n >= 1)
        .unwrap_or(8)
}

/// Deterministic floating point for every SYCL translation unit (`sycl/*.cpp`;
/// the host-only `cpu/*.cpp` TUs keep their own flags).
///
/// Many kernel pairs carry a bit-identity contract between two kernel
/// instances: the Q4_K / Q6_K m-grid GEMVs vs the m=1 rows, the Q8_0 vecacc TM
/// tile vs the M=1 kernel, the GDN batch-N / verify (snapshot or not) kernels
/// vs the 1-session kernel, the frozen 1-row `_kv` goldens.
///
/// icpx's default fp model is `fast`: the device compile gets
/// `-funsafe-math-optimizations -mreassociate -freciprocal-math
/// -ffp-contract=fast-honor-pragmas`, so every fadd/fmul in the SPIR-V carries
/// AllowReassoc | AllowContract | AllowRecip, and the GPU backend is free to
/// re-order the same source arithmetic differently in each kernel instance
/// (seen in the B70 JIT ISA of the m=1 Q4_K row: the accumulate chain starts
/// at chunk 2, not chunk 0). Which order it picks depends on the toolchain:
/// the pairs were bit-identical with the Windows driver and differed by a few
/// ulps with the Linux oneAPI 2026.1 stack on both B70 (JIT) and PTL (AOT).
/// Without reassociation, reciprocal rewriting and contraction, each kernel
/// keeps the order its source states: on B70 every pair is bit-identical, the
/// 1-row `_kv` kernels print the Windows PTL golden, and Q8_0 vecacc timings
/// are unchanged within 3%.
///
/// The flags must cover every SYCL TU, not only the TUs that define the
/// pairs: device code is linked across TUs before the per-kernel split, so a
/// shared `linkonce_odr` template (ESIMD operators, `detail::sum`) can come
/// from a TU compiled without them (applying them to bf16_gdn_kernels.cpp
/// alone left the GDN pairs failing with the same diff counts).
fn deterministic_fp_args(src: &Path, sycl_dir: &Path) -> Vec<String> {
    if src.starts_with(sycl_dir) {
        ["-fno-associative-math", "-fno-reciprocal-math", "-ffp-contract=off"]
            .iter()
            .map(|s| s.to_string())
            .collect()
    } else {
        Vec::new()
    }
}

/// Compile each `.cpp` translation unit to a `.o` in parallel, then return the
/// object paths (in the same order as `sources`).
///
/// This is the SYCL separate-compilation pattern: `-fsycl -c` per TU embeds the
/// device IR in each object, and the final `-fsycl -shared` link step performs
/// the device-link. Splitting the per-TU host+device front-end compile across
/// `NUM_JOBS` worker threads is what recovers the idle CPU that the old
/// single-`icpx`-with-N-sources invocation left on the table (clang drives the
/// TUs serially within one process).
///
/// `extra_args` is appended to every TU's compile command. For the AOT
/// (`spir64_gen`) LGRF DLL this carries `-fsycl-targets=spir64_gen` so the
/// emitted device IR is *tagged* for AOT — WITHOUT it the `.o` carries generic
/// `spir64` (JIT) IR and the link-step AOT silently finds no `spir64_gen`
/// images and produces a kernel-less DLL. CRITICAL: it must NOT include the
/// `-Xs "-device …"` AOT options — those would run ocloc per-TU at compile and
/// explode the build; the actual per-device AOT runs only at the link step.
///
/// Any TU failure panics with that TU's stderr (mirrors the old single-command
/// failure behavior — a compile error still fails the build loudly).
/// `obj_ext` is the output object extension (`"o"` for the normal/AOT set,
/// `"jit.o"` for the parallel spir64-JIT set) so the two compiles of the same
/// sources don't clobber each other's `<stem>.o` outputs.
/// Single AOT backend option string handed to icpx as ONE argv entry (icpx splits
/// it itself); intentionally contains a space.
const PTL_DEVICE_ARG: &str = "-device ptl";

#[allow(clippy::too_many_arguments)] // build-script helper; args are independent build inputs
fn compile_objects_parallel(
    icpx: &str,
    sources: &[PathBuf],
    out_dir: &Path,
    sycl_dir: &Path,
    dnnl_include: &Path,
    extra_args: &[String],
    obj_ext: &str,
    jobs: usize,
) -> Vec<PathBuf> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    let obj_paths: Vec<PathBuf> = sources
        .iter()
        .map(|src| {
            let stem = src.file_stem().unwrap().to_string_lossy();
            out_dir.join(format!("{stem}.{obj_ext}"))
        })
        .collect();

    let next = Arc::new(AtomicUsize::new(0));
    let n = sources.len();
    let n_threads = jobs.min(n).max(1);
    let obj_ref: &[PathBuf] = &obj_paths;

    std::thread::scope(|scope| {
        for _ in 0..n_threads {
            let next = Arc::clone(&next);
            scope.spawn(move || loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= n {
                    break;
                }
                let src = &sources[i];
                let obj = &obj_ref[i];
                let mut cmd = Command::new(icpx);
                cmd.arg("-fsycl")
                    .arg("-c")
                    .arg("-O2")
                    .arg("-DBUILDING_DLL")
                    .arg(format!("-I{}", sycl_dir.display()))
                    .arg(format!("-I{}", dnnl_include.display()));
                cmd.args(os::extra_compile_args());
                cmd.args(os::hardening_compile_args());
                cmd.args(deterministic_fp_args(src, sycl_dir));
                cmd.args(extra_args)
                    .arg(src)
                    .arg("-o")
                    .arg(obj);
                let output = cmd.output().unwrap_or_else(|e| {
                    panic!("Failed to run icpx (compile {}): {e}", src.display())
                });
                if !output.status.success() {
                    let stderr = String::from_utf8_lossy(&output.stderr);
                    let stdout = String::from_utf8_lossy(&output.stdout);
                    panic!(
                        "icpx -c compilation failed for {}:\nstdout: {}\nstderr: {}",
                        src.display(),
                        stdout,
                        stderr
                    );
                }
            });
        }
    });

    obj_paths
}

fn main() {
    // force-invalidate cargo's build-script fingerprint for round-7 IGC dump repro
    println!("cargo:rerun-if-changed=sycl/");
    println!("cargo:rerun-if-changed=sycl/element_wise.cpp");
    println!("cargo:rerun-if-changed=sycl/dflash2_dyn_conv.cpp");
    println!("cargo:rerun-if-changed=sycl/bf16_gdn_kernels.cpp");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=cpu");
    // Re-run whenever feature flags change. This is critical for the DLL
    // copy-to-target-dir side effect: cargo caches build-script output per
    // feature set, but the DLL we copy to `target/$profile/laiath_kernels.dll`
    // is *shared* across feature sets. Without re-running on feature change,
    // a stale `mock-kernels` DLL can sit in `target/release/` and be silently
    // loaded by a later `--features sycl` test binary (the test exe links
    // against the real import library but dlopen finds whichever DLL was
    // last copied). Re-running guarantees the copy step refreshes.
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_SYCL");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_MOCK_KERNELS");
    // DNNL_ROOT is a manual override for local A/B testing against a
    // different oneDNN build of your own (no example bundled in-repo);
    // ONEAPI_ROOT drives the default resolution. Re-run when either changes.
    println!("cargo:rerun-if-env-changed=DNNL_ROOT");
    println!("cargo:rerun-if-env-changed=ONEAPI_ROOT");

    // Emit `$OUT_DIR/sycl_sources.rs`: a `(basename, include_str!)` table of the
    // sycl/*.{cpp,h,hpp} sources, for host-side source-guard tests. Embedding
    // (instead of reading CARGO_MANIFEST_DIR at runtime) keeps prebuilt test
    // exes valid when they run on a node/path other than where they were built.
    {
        let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
        let out = PathBuf::from(env::var("OUT_DIR").unwrap());
        let mut names: Vec<String> = fs::read_dir(manifest.join("sycl"))
            .expect("read sycl dir")
            .filter_map(|e| e.ok())
            .filter(|e| e.path().is_file())
            .filter_map(|e| e.file_name().into_string().ok())
            .filter(|n| n.ends_with(".cpp") || n.ends_with(".h") || n.ends_with(".hpp"))
            .collect();
        names.sort();
        let mut table = String::from("&[
");
        for n in &names {
            let abs = manifest.join("sycl").join(n);
            table.push_str(&format!(
                "    ({:?}, include_str!({:?})),
",
                n,
                abs.to_string_lossy()
            ));
        }
        table.push_str("]
");
        fs::write(out.join("sycl_sources.rs"), table).expect("write sycl_sources.rs");
    }

    // Only compile SYCL kernels when the "sycl" feature is enabled
    if env::var("CARGO_FEATURE_SYCL").is_err() {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let sycl_dir = manifest_dir.join("sycl");

    // Find icpx compiler
    let icpx = find_icpx();

    let dll_name = "laiath_kernels";
    let dll_file = out_dir.join(shared_lib_filename(dll_name));
    // Windows-only import-lib artifact; ELF .so needs no such stub -- symbols
    // resolve directly from the .so's dynsym.
    let implib_file = out_dir.join(format!("{dll_name}.lib"));

    // `links = "laiath_kernels"` metadata for direct dependents' build scripts
    // (laiath-multicard-kernels reads DEP_LAIATH_KERNELS_{ROOT,IMPLIB,INCLUDE}):
    // root = the dir holding the main DLL / .so, implib = what a host link
    // names (import lib on Windows, the .so on Linux), include = the C headers.
    println!("cargo:root={}", out_dir.display());
    println!("cargo:implib={}", os::main_link_target(&implib_file, &dll_file).display());
    println!("cargo:include={}", sycl_dir.display());

    // Source files to compile together into one DLL.
    // With mock-kernels feature: only gpu_runtime (real infra) + mock stubs.
    let sources: Vec<PathBuf> = if env::var("CARGO_FEATURE_MOCK_KERNELS").is_ok() {
        eprintln!("[build.rs] MOCK KERNELS mode — compiling stubs only");
        vec![
            sycl_dir.join("gpu_runtime.cpp"),
            sycl_dir.join("mock_kernels.cpp"),
        ]
    } else {
        vec![
            sycl_dir.join("gpu_runtime.cpp"),
            sycl_dir.join("dequant_matvec.cpp"),
            sycl_dir.join("element_wise.cpp"),
            sycl_dir.join("dflash2_dyn_conv.cpp"),
            sycl_dir.join("attention.cpp"),
            sycl_dir.join("attention_noncausal.cpp"),
            sycl_dir.join("gated_delta_net.cpp"),
            sycl_dir.join("esimd_attention.cpp"),
            sycl_dir.join("esimd_dequant_matvec.cpp"),
            sycl_dir.join("esimd_gated_delta_net.cpp"),
            sycl_dir.join("esimd_elementwise.cpp"),
            sycl_dir.join("esimd_moe_batched.cpp"),
            sycl_dir.join("onednn_ops.cpp"),
            sycl_dir.join("apply_token_bitmask.cpp"),
            // Diagnostic: device-side region hash (integer, order-independent).
            // Lets a caller fingerprint a large device buffer with no D2H and
            // no synchronization. Never called on any inference path.
            sycl_dir.join("dev_hash_probe.cpp"),
            // New .cpp files for the --int4-pure
            // CLI flag. Safe to include unconditionally on the mergeback
            // branch: the files only define new laiath_* symbols and share
            // no linker names with the existing Q4_K / Q5_K / Q6_K / Q8_0
            // kernels.
            sycl_dir.join("gpu_runtime_int4.cpp"),
            sycl_dir.join("esimd_dequant_matvec_q4_0.cpp"),
            sycl_dir.join("esimd_moe_batched_q4_0.cpp"),
            sycl_dir.join("esimd_dpas_q4_0_gemm.cpp"),
            sycl_dir.join("moe_group_gemm_helpers.cpp"),
            sycl_dir.join("bf16_gdn_kernels.cpp"),
            sycl_dir.join("esimd_fused.cpp"),
            sycl_dir.join("esimd_elementwise_int4.cpp"),
            sycl_dir.join("esimd_attention_int4.cpp"),
            sycl_dir.join("element_wise_int4.cpp"),
            // Prefill-GEMM quant dispatch (M > 64 path). Exposes 5 FFIs for
            // Q4_0 / Q4_K / Q5_K / Q6_K / Q8_0 that dequant-or-shuffle SOA
            // weights into a shared 16 MB device scratch buffer and launch
            // oneDNN matmul. Used by utils::quant_matvec_batched_soa_kq
            // when M > 64. See tests_ult/prefill_gemm/ for ULT coverage.
            sycl_dir.join("prefill_gemm_quant.cpp"),
            // TurboQuant Phase 2: packed KV decompression (3-bit keys, 2-bit values)
            // to bf16 scratch for attention. Standalone kernels (not fused into SDP).
            sycl_dir.join("turboquant_decompress.cpp"),
            // TurboQuant Phase 3: KV compression (f32 -> FWHT -> quantize -> pack).
            sycl_dir.join("turboquant_compress.cpp"),
            // TurboQuant Phase 5: Paged compress/decompress (block-table indirection).
            sycl_dir.join("turboquant_paged.cpp"),
            // TurboQuant k8v4: FP8 (E4M3) KEY compress/decompress (flat + paged).
            // Value path is UNCHANGED from k3v4 (4-bit uniform) — keys only here.
            sycl_dir.join("turboquant_fp8.cpp"),
            // K3: blockwise-1024 signed FWHT (forward/inverse) + fused gdn_v_grouped permute.
            sycl_dir.join("esimd_hadamard_rotate.cpp"),
            // 12-10 WP-S1qK2 (C-K143G): PTQ1_0 (type 143) embedding row gather
            // for the MTP draft embed. New symbol only.
            sycl_dir.join("esimd_embed_gather_ptq1_0.cpp"),
            // OSCAR (#528): INT2 KV compress (f32 -> loaded-rotation matmul ->
            // INT2-asym quantize -> pack) + decompress (unpack -> INT2 dequant
            // -> inverse-rotation matmul -> bf16 scratch). The fused
            // dequant-in-attention LGRF variant is a perf follow-up.
            sycl_dir.join("oscar_compress.cpp"),
            sycl_dir.join("oscar_decompress.cpp"),
            // Paged variants (block-table indirection) — the engine path.
            sycl_dir.join("oscar_paged.cpp"),
            // kernel_optimizer run qwen38-verify-q4k-gateup-l1-002: Q4_K SOA
            // bf16in_m dequant-hoist variant, now the default dispatch for
            // the Q4_K arm of `quant_matvec_bf16in_kq_m`. Defines only the
            // `..._hoist` symbol — no linker-name overlap with the baseline
            // kernel in esimd_dequant_matvec.cpp.
            sycl_dir.join("esimd_dequant_matvec_q4_k_soa_bf16in_m_hoist.cpp"),
            // kernel_optimizer run g4p_r1_q8m_verify_ptl_v1: m-row Q8_0 SOA
            // f32-input GEMV for the Gemma 4 dense Q8_0 matvecs (batched
            // verify at every m >= 1, unbatched decode / solo verify at the
            // same arithmetic). Std GRF (the measured mode). Defines only the
            // `laiath_q8_0_soa_f32in_m_verify_gemv` symbol.
            sycl_dir.join("q8_0_soa_f32in_m_verify_gemv.cpp"),
            // seq=1 Q4_K SOA bf16in batched-metadata variant, dispatched only
            // on GpuFamily::BmgB70 (JIT via the spir64 image there). Defines
            // only the `..._batched_meta` symbol.
            sycl_dir.join("esimd_dequant_matvec_q4_k_soa_bf16in_batched_meta.cpp"),
            // GDN alpha+beta projection single-dispatch fuse. Defines only the
            // `..._m_ab_fused1` symbol, so no linker-name overlap with the
            // baseline `laiath_matvec_f32w_bf16io_m_ab` in
            // element_wise_int4.cpp (which is unchanged and still called, both
            // directly and via fused1's `ncols % 2048 == 0` delegation). See
            // the file header for why the baseline's ESIMD arm is unreachable
            // at ncols=5120.
            sycl_dir.join("gdn_matvec_f32w_ab_fused.cpp"),
            // dGPU SMoE tier ops (10-10 WP-K): prefill SoA gather, device
            // expert-table resolve, ordered table apply.
            sycl_dir.join("moe_tier_ops.cpp"),
            // 10-18 WP-K: next-layer expert prefetch on the side queue
            // (stage / patch / drain + test-only flag and reader FFIs).
            sycl_dir.join("moe_prefetch.cpp"),
            // WP-P16b: exact DSpark markov step with candidate pruning
            // (`laiath_markov_pruned_argmax`). New symbols only.
            sycl_dir.join("markov_pruned_argmax.cpp"),
            // Full-vocabulary sampled draw (temperature / top-k / top-p) of the speculative verify rows
            // (`laiath_sample_rows`). New symbols only.
            sycl_dir.join("sample_rows.cpp"),
            // DropKV (task 10-20-dropkv-ar-27b KD): per-(layer, KV head)
            // eviction scoring over the paged bf16 pool + per-head token
            // move. New symbols only.
            sycl_dir.join("dropkv_kernels.cpp"),
            // qwen38 IQ (plan.md s7 K3): IQ4_XS / IQ4_NL / IQ3_S decode
            // matvec + dequant-to-bf16 / embed-gather. New symbols only.
            sycl_dir.join("dequant_matvec_iq.cpp"),
            // qwen4moe KD1: IQ4_XS routed gate/up rows (decode + prefill small-nt).
            // New symbols only.
            sycl_dir.join("moe_iq4xs_rows.cpp"),
            // qwen4moe KD1: sparse paged GQA FA with runtime GQA (16/2). New symbols only.
            sycl_dir.join("esimd_attention_qwen4moe_sparse_fa.cpp"),
            sycl_dir.join("esimd_qwen4moe_hc_bcde.cpp"), // qwen4moe decode hc steps B-E fused (2 launches)
            sycl_dir.join("esimd_qwen4moe_gdn_inproj.cpp"), // qwen4moe decode GDN 4 input projections fused (1 launch)
            sycl_dir.join("esimd_qwen4moe_attn_decode.cpp"), // qwen4moe decode sparse FA GQA 8 + combine fused (1 launch)
            sycl_dir.join("esimd_qwen4moe_moe_decode.cpp"), // qwen4moe decode IQ4_XS MoE block fused (3 launches)
            sycl_dir.join("esimd_qwen4moe_moe_kq_decode.cpp"), // qwen4moe decode Q4_K/Q5_K/Q8_0 MoE block fused (3 launches)
            sycl_dir.join("esimd_qwen4moe_moe_kq_rows.cpp"), // qwen4moe MTP verify Q4_K MoE block, m = 2..5 rows, union of experts (3 launches)
            sycl_dir.join("esimd_qwen4moe_moe_iq4_rows.cpp"), // qwen4moe MTP verify IQ4_XS MoE block, m = 2..5 rows, union of experts (3 launches)
            sycl_dir.join("esimd_qwen4moe_moe_q5k_rows.cpp"), // qwen4moe MTP verify Q5_K MoE block, m = 2..5 rows, union of experts (3 launches)
            sycl_dir.join("esimd_qwen4moe_gdn_core_decode.cpp"), // qwen4moe decode GDN core (conv..ssm_out) fused (2 launches)
            sycl_dir.join("esimd_qwen4moe_hc_mix_decode.cpp"), // qwen4moe decode hc mix steps A-E fused (2 launches)
            sycl_dir.join("esimd_qwen4moe_moe_q5k_decode.cpp"), // qwen4moe decode Q5_K/Q6_K/Q8_0 MoE block fused (3 launches)
            sycl_dir.join("esimd_qwen4moe_idx_attn_decode.cpp"), // qwen4moe decode indexer group + sparse FA fused (4 launches, grf_size 256)
            sycl_dir.join("esimd_qwen4moe_moe_iq4_prefill.cpp"), // qwen4moe prefill IQ4_XS routed MoE, grouped XMX (6 launches, grf_size 256)
            sycl_dir.join("esimd_qwen4moe_moe_kq_prefill.cpp"), // qwen4moe prefill Q4_K routed MoE, grouped XMX (6 launches, 128 GRF)
            sycl_dir.join("esimd_qwen4moe_fa_decode_glue.cpp"), // qwen4moe decode FA glue (split, rope Q/K, K/V/idx writes) fused (1 launch)
            sycl_dir.join("esimd_qwen4moe_gdn_verify_rows.cpp"), // qwen4moe MTP verify GDN m-row in-proj + core (one weight read per projection)
            sycl_dir.join("esimd_qwen4moe_gdn_core1_rows.cpp"), // qwen4moe MTP verify GDN core, m rows walked in ONE recurrence launch + m-row ssm_out (2 launches)
            sycl_dir.join("esimd_qwen4exp_gdn_core_rows.cpp"), // qwen4exp GDN decode core (alpha/beta, conv..gated norm) over m rows, 1 launch, bit-equal to the chain
            sycl_dir.join("esimd_qwen4moe_fa_verify_glue.cpp"), // qwen4moe MTP verify FA glue (split, rope Q/K, K/V writes) over m rows (1 launch)
            sycl_dir.join("esimd_qwen4moe_lm_head_rows.cpp"), // qwen4moe MTP verify LM head, m <= 5 rows in one Q8_0 weight pass + fused argmax (2 launches)
            sycl_dir.join("esimd_qwen4moe_bf16w_rows.cpp"), // KD-MV: qwen4moe batched PLE key / value BF16 matvec over R rows, per row = m = 1 decode (1 launch)
            sycl_dir.join("esimd_qwen4moe_draft_head_subset.cpp"), // qwen4moe MTP draft LM head over a vocab row subset (low ids + special tail) + fused argmax (2 launches)
            sycl_dir.join("esimd_qwen4moe_hc_mix_mrow.cpp"), // qwen4moe MTP verify hc mix steps A-E, m = 2..5 rows fused (1 launch)
            sycl_dir.join("esimd_qwen4moe_idx_attn_mrow.cpp"), // qwen4moe MTP verify indexer group + sparse FA, m = 1..5 rows (4 launches)
            sycl_dir.join("esimd_qwen4moe_q8_mrow.cpp"), // qwen4moe MTP verify m-row Q8_0 matvec, up to 3 matrices sharing one input (1 launch)
            sycl_dir.join("qwen4moe_mtp_rows.cpp"), // qwen4moe MTP block (draft) m-row Q5_K matvec, enorm+cat rows, row broadcast, router+gate (no blocking copies)
            sycl_dir.join("qwen4moe_mtp_moe.cpp"), // qwen4moe MTP block (draft) all-Q5_K MoE, m <= 8 rows, 3 launches (round 5)
            sycl_dir.join("esimd_qwen4moe_draft_head_q4r.cpp"), // qwen4moe MTP draft LM head m = 1: 4-bit coarse pass + exact Q8_0 rescore (round 6, dhq4)
            sycl_dir.join("esimd_qwen4moe_verify_commit.cpp"), // qwen4moe MTP verify state commit: up to 40 f32 array copies in one launch (fagdn track)
            sycl_dir.join("esimd_qwen4moe_idx_attn_mrow2.cpp"), // qwen4moe MTP verify indexer group + sparse FA m rows, schedule variant 2 (L1 rpt, split combine; fagdn track)
            sycl_dir.join("esimd_qwen4moe_idx_attn_vrow.cpp"), // qwen4moe MTP verify indexer + sparse FA, m = 1..8 rows, positional XMX FA shared by all rows (df2-idx-opt)
            sycl_dir.join("esimd_qwen4moe_rows.cpp"), // qwen4moe N-row (R = N x M) GDN core / FA write / indexer / sparse FA (KD-1, cb_ar)
            // origin/main's exact qwen4moe row kernels under `*_dgpu` symbols (every device
            // but the PTL iGPU, `gpu::q4m_igpu_batch_kernels`); generated verbatim, see each file's header.
            sycl_dir.join("dgpu_esimd_qwen4moe_moe_kq_rows.cpp"),
            sycl_dir.join("dgpu_esimd_qwen4moe_moe_iq4_rows.cpp"),
            sycl_dir.join("dgpu_esimd_qwen4moe_moe_q5k_rows.cpp"),
            sycl_dir.join("dgpu_esimd_qwen4moe_hc_mix_mrow.cpp"),
            sycl_dir.join("dgpu_esimd_qwen4moe_hc_mix_mrow_dpas.cpp"), // df2-hc-opt: XMX m-row hc mix (<= 8 rows per launch), env LAIATH_Q4M_HC_MROW_DPAS
            // 12-11 S2 KR-K1c: B70 R-row hc mix (R 1..32 in ONE launch, the ragged DFlash2 verify); new symbol only.
            sycl_dir.join("dgpu_esimd_qwen4moe_hc_mix_rrow.cpp"),
            sycl_dir.join("dgpu_esimd_qwen4moe_lm_head_rows.cpp"),
            sycl_dir.join("dgpu_esimd_q8_0_dpas_rows.cpp"), // q4m-dec-E: XMX m-row Q8_0 verify projections + LM head (argmax)
            sycl_dir.join("dgpu_esimd_qwen4moe_gdn_verify_rows.cpp"),
            // 12-11 S2 KR-K1b: B70 dense R-row kernels (FA Q+gate/K/V + o, GDN in-proj, LM head; R 1..32, one weight
            // read for all rows, the ragged DFlash2 verify); new symbols only.
            sycl_dir.join("dgpu_esimd_qwen4moe_df2b_dense_rrow.cpp"),
            sycl_dir.join("dgpu_qwen4moe_mtp_rows.cpp"),
            sycl_dir.join("dgpu_qwen4moe_mtp_moe.cpp"),
            // 12-11 S2 KR-K1a: B70 MoE R-row kernels (q4k / iq4xs / q5k layers + the MTP block MoE; R 1..32 in one
            // entry call, the ragged DFlash2 verify); new symbols only.
            sycl_dir.join("dgpu_esimd_qwen4moe_moe_kq_rrow.cpp"),
            sycl_dir.join("dgpu_esimd_qwen4moe_moe_iq4_rrow.cpp"),
            sycl_dir.join("dgpu_esimd_qwen4moe_moe_q5k_rrow.cpp"),
            sycl_dir.join("dgpu_qwen4moe_mtp_moe_rrow.cpp"),
            sycl_dir.join("dgpu_esimd_qwen4moe_draft_head_subset.cpp"),
            sycl_dir.join("dgpu_esimd_qwen4moe_fa_verify_glue.cpp"),
            sycl_dir.join("dgpu_esimd_qwen4moe_idx_attn_mrow2.cpp"), // KD1 (12-13): PR #349's 5-row mrow2 for non-iGPU devices
            sycl_dir.join("dgpu_esimd_qwen4moe_gdn_core1_rows.cpp"), // KD2: PR #349 (c91df580d) GDN core1, B70 copy
            sycl_dir.join("dgpu_df2_draft_fuse.cpp"), // q4m_dec D: drafter norm2 + rope/transposes fusion (env LAIATH_DF2_FUSE)
            sycl_dir.join("esimd_muse_glimmer_verify_iq3xxs.cpp"), // muse-glimmer IQ3_XXS m-row verify GEMVs (q + gate, attn out, ffn gate + up, ffn down), rows bit-equal to the AR decode entries
            sycl_dir.join("esimd_muse_glimmer_verify_kv_head.cpp"), // muse-glimmer Q4_K lm_head m-row verify GEMV, rows invariant in m (K/V reuse laiath_q8_0_matvec_decode_m_soa)
            sycl_dir.join("esimd_q8_0_matvec_decode_m1_soa.cpp"), // inkling2 decode m=1 Q8_0 SOA matvec, K-split + rows-per-thread (s1p_decode4k_q8_matvec_r6)
            sycl_dir.join("esimd_moe_fp4_chunked_prefill_bf16io.cpp"), // inkling2 prefill MoE NVFP4 chunked GEMM, dequant once per token pass (s1p_prefill4k_moe_fp4_chunked_r7)
            sycl_dir.join("esimd_qwen4moe_moe_q5k_prefill.cpp"), // qwen4moe prefill Q5_K/Q6_K routed MoE, grouped XMX (6 launches, 128 GRF)
            sycl_dir.join("esimd_qwen4moe_shexp_glue.cpp"), // qwen4moe prefill shared-expert glue: swiglu -> bf16, gate row dot + sigmoid
            sycl_dir.join("esimd_qwen4moe_fa_glue.cpp"), // qwen4moe prefill FA-layer glue: bf16 staging, q rms/rope from q+gate, gate apply, bf16-in grained bf16w GEMM
            sycl_dir.join("esimd_qwen4moe_gdn_prefill.cpp"), // qwen4moe prefill GDN mixer core, chunked delta rule on XMX (1 + 1 launches, 128 GRF)
            // qwen38 Q2_0 (plan.md s7 K1): type-42 matvec, batched matvec,
            // scattered MoE down, chunked MoE grouped GEMM. New symbols only.
            sycl_dir.join("esimd_q2_0.cpp"),
            // qwen38 IQ2 family (plan.md s7 K2): IQ2_S / IQ2_XXS / IQ1_M
            // matvec + routed gate/up grouped SwiGLU. New symbols only.
            sycl_dir.join("esimd_dequant_iq2.cpp"),
            // qwen38 BF16-weight matvec / GEMM (plan.md s7 K4): hc, indexer,
            // router, ple key/value projections. New symbols only.
            sycl_dir.join("esimd_bf16w_matvec.cpp"),
            // qwen4exp PLE mix (plan.md s7 K7): grouped norms + gate +
            // dilated causal conv + SiLU. New symbols only.
            sycl_dir.join("ple_mix.cpp"),
            // KD3 (task 12-13-qwen4-dflash2-ptl): c91df580d's ple_mix.cpp verbatim, exported entries suffixed (every
            // device but the PTL iGPU, `gpu::q4m_igpu_batch_kernels`); see the file header.
            sycl_dir.join("dgpu_ple_mix.cpp"),
            // qwen4exp hc mix (plan.md s7 K5): combine + grouped norm +
            // inject, low-rank act, stream collapse. New symbols only.
            sycl_dir.join("esimd_hc_mix.cpp"),
            // qwen4exp k-pool indexer + sparse paged GQA FA (plan.md s7 K6).
            // New symbols only.
            sycl_dir.join("esimd_attention_qwen4exp_indexer.cpp"),
            // DSpine (task 11-09-dspine-qwen38-27b-s2 KB): code-bridge write,
            // TG/TSV table build, refinement scorer. New symbols only.
            sycl_dir.join("dspine_bridge.cpp"),
        ]
    };

    // Coverage guard: every `sycl/*.cpp` must be registered in one of the build
    // lists. A new kernel dropped into `sycl/` but forgotten here would
    // otherwise be silently omitted from the DLL — a green build, then an
    // unresolved-symbol link error when a Rust caller lands, or a runtime
    // `No kernel named …` for a name-dispatched kernel. Fail the build that
    // introduces the gap so the omission can never reach a consumer.
    check_source_coverage(&sycl_dir, &sources);

    // Find oneAPI lib directory for linking
    let oneapi_lib = find_oneapi_lib();
    // DNNL_ROOT is an optional override for oneDNN headers/libs (matmul BF16 /
    // softmax / etc.); defaults to resolving from the active oneAPI install.
    let dnnl_root = find_dnnl_root();
    let dnnl_include = PathBuf::from(&dnnl_root).join("include");
    let dnnl_lib = PathBuf::from(&dnnl_root).join("lib");

    // Report the exact oneDNN being linked into the build log for CI
    // provenance. Use the `cargo:warning=` channel (NOT eprintln!): cargo
    // renders it as a `warning: laiath-kernels@..: <text>` line in the
    // normal build output, unconditionally — same channel as rustc
    // diagnostics, no `-vv` needed. (eprintln! only surfaces on build-script
    // failure or `-vv`.) This runs whenever build.rs runs — i.e. every
    // clean/CI build, since CI wipes the workspace per build.
    let dnnl_version = std::fs::read_to_string(
        dnnl_include.join("oneapi/dnnl/dnnl_version.h"),
    )
    .ok()
    .map(|s| {
        let major = s.lines().find_map(|l| l.strip_prefix("#define DNNL_VERSION_MAJOR ")).unwrap_or("?").trim();
        let minor = s.lines().find_map(|l| l.strip_prefix("#define DNNL_VERSION_MINOR ")).unwrap_or("?").trim();
        format!("{major}.{minor}")
    })
    .unwrap_or_else(|| "unknown".to_string());
    println!("cargo:warning=oneDNN: linking version {dnnl_version} from {dnnl_root}");

    // Parallel-build degree for both the per-TU compile fan-out and the
    // SYCL device-link/AOT stage (`-fsycl-max-parallel-link-jobs`).
    let jobs = build_jobs();

    // ptl-only AOT job budget while the main DLL link and the LGRF AOT prelude
    // run CONCURRENTLY below. Each internally fans out to
    // `-fsycl-max-parallel-link-jobs`. Measured on this 16-core PTL box: running
    // both at the FULL `jobs` shows no oversubscription penalty (the ocloc
    // device-link interleaves serial spirv→ir phases with the parallel ocloc
    // sub-stage, so the two stages do not both saturate all cores at once —
    // parallel wall ≈ the LGRF stage alone). The latency-sensitive main link is
    // job-parallel-sensitive (halving its jobs to 8 cost it +50% wall), so we
    // keep both at full `jobs` rather than splitting the budget.
    let aot_jobs = jobs;

    // --- Phase 1: compile each TU to a .o in parallel (NUM_JOBS workers) ---
    // The old path was a single `icpx -fsycl -shared` over ~40 sources, which
    // drove the per-TU front-end serially inside one clang process — most of
    // the build's wall-time with the CPU mostly idle. Splitting to separate
    // `-fsycl -c` invocations across worker threads recovers that CPU.
    //
    // ptl-only AOT: tag every TU `-fsycl-targets=spir64_gen,spir64` so each
    // object carries BOTH an AOT-bound (spir64_gen) and a generic-JIT (spir64)
    // device IR. The per-device AOT option (`-Xs "-device ptl"`) lives ONLY at
    // the link step (putting it at `-c` would run ocloc per-TU and explode the
    // build). The spir64 IR keeps the JIT fallback so non-ptl GPUs (LNL, etc.)
    // still run — they JIT-finalize on first launch instead of failing
    // "No kernel". Only `ptl` is AOT'd: the Panther Lake CI box is the one the
    // cold-decode JIT penalty gates on; LNL stays on JIT by design.
    let t_compile = Instant::now();
    let objects = compile_objects_parallel(
        &icpx,
        &sources,
        &out_dir,
        &sycl_dir,
        &dnnl_include,
        &["-fsycl-targets=spir64_gen,spir64".to_string()],
        "o",
        jobs,
    );
    // Host-only CPU TUs (`cpu/*.cpp`, 10-20 CPU expert math): own flag set
    // (AVX2/FMA/F16C/AVX-VNNI, C++20), same compile helper, objects joined to
    // the main DLL link. Both the mock and the full source lists reach here.
    let cpu_dir = manifest_dir.join("cpu");
    let mut cpu_sources: Vec<PathBuf> = fs::read_dir(&cpu_dir)
        .map(|rd| {
            rd.filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| p.extension().map(|x| x == "cpp").unwrap_or(false))
                .collect()
        })
        .unwrap_or_default();
    cpu_sources.sort();
    // The SYCL TU objects alone (input of the Linux `-fsycl-link` step).
    let sycl_objects = objects.clone();
    let mut objects = objects;
    if !cpu_sources.is_empty() {
        let cpu_args: Vec<String> = ["-O3", "-mavx2", "-mfma", "-mf16c", "-mavxvnni", "-std=c++20"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        objects.extend(compile_objects_parallel(
            &icpx,
            &cpu_sources,
            &out_dir,
            &sycl_dir,
            &dnnl_include,
            &cpu_args,
            "o",
            jobs,
        ));
    }
    let compile_secs = t_compile.elapsed().as_secs_f64();

    // --- Phase 2 (PARALLEL): main DLL device-link ∥ LGRF compile+AOT prelude -
    // The main DLL device-link (ptl AOT + spir64 JIT) and the LGRF satellite's
    // expensive ocloc AOT prelude (lnl+ptl AOT + spir64 JIT) touch DISJOINT
    // object sets and DISJOINT outputs — the ONLY cross-dependency is the LGRF
    // *host* link, which needs the main DLL's import lib (`laiath_kernels.lib`)
    // to resolve `laiath_get_active_queue_ptr()`. That host link is cheap (~4 s)
    // and runs AFTER this scope. So we overlap the two slow stages: the main
    // link (~48 s standalone for the ptl AOT) is absorbed inside the longer LGRF
    // (lnl,ptl) AOT window, so adding the main-DLL AOT costs ≈ 0 extra
    // wall-time over the LGRF-already-AOTs baseline. (The LGRF window grew to
    // ~338 s when the AOT moved to ONE combined `-device lnl,ptl` ocloc call —
    // see the DO-NOT-SPLIT note in `compute_lgrf_prelude`; that only makes this
    // overlap more favourable, since the main link still fits well inside it.)
    //
    // DESIGN INTENT — DO NOT serialize this scope back. The two DLLs' link+AOT
    // run CONCURRENTLY on purpose: the main-DLL ptl-AOT (~48 s) is deliberately
    // tucked INSIDE the LGRF (lnl,ptl) AOT window, which is the actual
    // critical path. Adding the main-DLL AOT therefore costs ≈ 0 extra wall-time
    // (total ≈ max(48, 216) ≈ 250 s vs ≈ 280 s when the two stages ran serially
    // — measured on PTL, a ~30 s win). The temptation to "AOT is slow, run it
    // serially / drop it" is WRONG here: it un-overlaps the stages and adds back
    // the ~30 s the parallel structure exists to hide.
    let lgrf_prelude = std::sync::Mutex::new(None::<LgrfPrelude>);
    let t_link = Instant::now();
    let mut link_secs = 0.0_f64;
    std::thread::scope(|scope| {
        // Concurrent task: LGRF compile + lnl+ptl AOT prelude (no main-DLL dep).
        // Skipped on mock-kernels (no LGRF) — `compute_lgrf_prelude` returns
        // None when the canonical LGRF source is absent.
        let lgrf_handle = if env::var("CARGO_FEATURE_MOCK_KERNELS").is_err() {
            let icpx = &icpx;
            let sycl_dir = &sycl_dir;
            let dnnl_include = &dnnl_include;
            let out_dir = &out_dir;
            Some(scope.spawn(move || {
                compute_lgrf_prelude(icpx, sycl_dir, dnnl_include, out_dir, aot_jobs)
            }))
        } else {
            None
        };

        // This thread: main DLL device-link (ptl AOT + spir64 JIT fallback).
        // `-fsycl` at link runs the SYCL device-link over the IR embedded at
        // `-c`; `-Xsycl-target-backend=spir64_gen -device ptl` AOT-compiles the
        // ptl image, while the spir64 image stays JIT.
        //
        // `-fsycl-device-code-split=per_kernel` — LOAD-BEARING, not a tuning
        // knob. The driver default is `per_source`: one .cpp becomes one device
        // image, so every kernel in a TU is AOT-compiled by ocloc as ONE module
        // and they share module-scope codegen decisions (FP reassociation/FMA
        // contraction, SIMD-width auto-selection, inline-vs-stack-call, the IGC
        // retry/compile budget, constant-pool layout). Adding an unrelated
        // kernel to a TU can therefore change the ISA of untouched kernels in
        // the same TU. That is not hypothetical: #1274 added two never-called
        // kernels to `element_wise.cpp` (198 insertions, 0 deletions) and
        // shifted the numerics of the norm/RoPE/softmax/MoE-routing kernels that
        // already lived there, which under greedy decode (temperature=0, argmax)
        // flipped a token and broke WL-OFFLOAD-NODEBB 59 turns later on a
        // ~1936-token context margin. per_kernel gives every kernel its own
        // module, so a new kernel cannot perturb an existing one — a structural
        // fix in place of the "don't add kernels to hot TUs" discipline.
        //
        // Measured on this 16-core PTL box (see PR #1290): 62 -> 950 device
        // images, laiath_kernels.dll 32.6 -> 41.2 MB, and the full 59-turn
        // NodeBB replay produced a token trajectory IDENTICAL to the per_source
        // build turn-for-turn, so the switch itself is numerics-neutral here.
        //
        // Deliberately NOT applied to the LGRF satellite DLL below: its 14 TUs
        // average ~2.6 kernels each (max 7) versus element_wise.cpp's 58, so the
        // coupling surface is small, and its combined `-device lnl,ptl` ocloc
        // pass is the build's critical path (~338 s) — per_kernel there would
        // multiply modules across BOTH devices on exactly the slowest stage for
        // little benefit.
        // Linux (`os::SPLIT_DEVICE_LINK`): the same device link runs as a
        // `-fsycl-link` step into `<dll>_dev.o`, then a plain host link (see
        // build_linux.rs `SPLIT_DEVICE_LINK` for why).
        let mut cmd = Command::new(&icpx);
        if os::SPLIT_DEVICE_LINK {
            let dev_obj = out_dir.join(format!("{dll_name}_dev.o"));
            let mut dev = Command::new(&icpx);
            dev.arg("-fsycl")
                .arg("-fsycl-link")
                .arg("-O2")
                .arg("-fsycl-device-code-split=per_kernel")
                .arg(format!("-fsycl-max-parallel-link-jobs={aot_jobs}"))
                .arg("-fsycl-targets=spir64_gen,spir64")
                .arg("-Xsycl-target-backend=spir64_gen")
                .arg(PTL_DEVICE_ARG);
            dev.args(os::devlink_host_args());
            for obj in &sycl_objects {
                dev.arg(obj);
            }
            dev.arg("-o").arg(&dev_obj);
            eprintln!("[build.rs] Device-linking main DLL (ptl AOT + spir64 JIT, -fsycl-link): {dev:?}");
            let out = dev
                .output()
                .unwrap_or_else(|e| panic!("Failed to run icpx device-link at {icpx}: {e}"));
            if !out.status.success() {
                panic!(
                    "icpx -fsycl-link (main DLL) failed:\nstdout: {}\nstderr: {}",
                    String::from_utf8_lossy(&out.stdout),
                    String::from_utf8_lossy(&out.stderr)
                );
            }
            os::mark_devlink_cet(&icpx, &dev_obj).unwrap_or_else(|e| panic!("{e}"));
            cmd.arg("-shared").arg("-O2");
            for obj in &objects {
                cmd.arg(obj);
            }
            cmd.arg(&dev_obj);
        } else {
            cmd.arg("-fsycl")
                .arg("-shared")
                .arg("-O2")
                .arg("-fsycl-device-code-split=per_kernel")
                .arg(format!("-fsycl-max-parallel-link-jobs={aot_jobs}"))
                .arg("-fsycl-targets=spir64_gen,spir64")
                .arg("-Xsycl-target-backend=spir64_gen")
                .arg(PTL_DEVICE_ARG);
            for obj in &objects {
                cmd.arg(obj);
            }
        }
        cmd.arg("-o").arg(&dll_file);
        cmd.args(os::main_dll_extra_link_args(&implib_file));
        cmd.args(os::hardening_link_args());
        cmd.arg(format!("-L{oneapi_lib}"))
            .arg(format!("-L{}", dnnl_lib.display()))
            .arg("-ldnnl");
        if os::SPLIT_DEVICE_LINK {
            // The plain host link does not add the SYCL runtime libraries the
            // `-fsycl` link driver adds.
            cmd.arg("-lsycl").arg("-lsycl-devicelib-host");
        }

        eprintln!("[build.rs] Linking main DLL (ptl AOT + spir64 JIT): {cmd:?}");
        let output = cmd
            .output()
            .unwrap_or_else(|e| panic!("Failed to run icpx linker at {icpx}: {e}"));
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let stdout = String::from_utf8_lossy(&output.stdout);
            panic!(
                "icpx device-link failed:\nstdout: {stdout}\nstderr: {stderr}"
            );
        }
        link_secs = t_link.elapsed().as_secs_f64();

        // Join the LGRF prelude (its AOT typically outlasts the main link).
        if let Some(h) = lgrf_handle {
            let prelude = h.join().expect("LGRF AOT-prelude thread panicked");
            *lgrf_prelude.lock().unwrap() = prelude;
        }
    });
    let lgrf_prelude = lgrf_prelude.into_inner().unwrap();

    println!(
        "cargo:warning=kernels: main-DLL compile {:.1}s ({} TUs / {} jobs) / link {:.1}s (ptl AOT∥LGRF AOT, {} jobs each)",
        compile_secs,
        sources.len(),
        jobs,
        link_secs,
        aot_jobs,
    );

    eprintln!("[build.rs] SYCL DLL compiled: {}", dll_file.display());

    // Copy DLL to target/debug (or target/release) so executables can find it at runtime.
    // OUT_DIR = target/debug/build/<pkg-hash>/out
    //   → parent chain: out → <pkg-hash> → build → debug
    let target_dir = out_dir
        .parent().unwrap()  // out → <pkg-hash>
        .parent().unwrap()  // <pkg-hash> → build
        .parent().unwrap(); // build → debug (or release)

    let dst = target_dir.join(shared_lib_filename(dll_name));
    std::fs::copy(&dll_file, &dst)
        .unwrap_or_else(|e| panic!("Failed to copy DLL to {}: {}", dst.display(), e));

    eprintln!("[build.rs] DLL copied to: {}", dst.display());

    // Also copy to deps/ subdirectory for test executables
    let deps_dir = target_dir.join("deps");
    if deps_dir.exists() {
        let deps_dst = deps_dir.join(shared_lib_filename(dll_name));
        let _ = std::fs::copy(&dll_file, &deps_dst);
    }
    // And to examples/ for `cargo build --example` executables (their own dir
    // is target/$profile/examples, which the Windows loader searches first).
    let examples_dir = target_dir.join("examples");
    if examples_dir.exists() {
        let _ = std::fs::copy(&dll_file, examples_dir.join(shared_lib_filename(dll_name)));
    }

    // RUNTIME: co-locate the build-matched dnnl.dll next to the built .exe so
    // the Windows loader can't pick a different oneDNN off PATH. The loader
    // searches the exe's own dir before PATH, so this copy wins regardless of
    // PATH order. Doing it here means BOTH the server (laiath-api.exe) and the
    // bench (laiath-bench.exe), which share target/$profile/, get the right
    // dnnl.dll automatically — no separate manual copy step. Printed via
    // cargo:warning= so it shows in the normal (and CI) build log.
    //
    // Windows-only concern: the oneAPI Docker image's own libdnnl.so on Linux
    // is resolved through the normal dynamic linker path (LD_LIBRARY_PATH from
    // setvars.sh), same as every other oneAPI shared library it links, so no
    // co-location is needed there (see `post_link_main_dll` in
    // build_linux.rs).
    os::post_link_main_dll(target_dir, &dnnl_root, &dnnl_version, &deps_dir);

    // Tell Cargo to link against the import library
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=dylib={dll_name}");

    // --- doubleGRF (LGRF) satellite DLL: host-link ----------------------
    // The expensive part (compile + ptl AOT prelude) already ran CONCURRENTLY
    // with the main DLL device-link above (see `compute_lgrf_prelude`). All
    // that remains is the cheap (~4 s) host link that merges the combined
    // (lnl,ptl) AOT image + the spir64 JIT image into one DLL — and THIS step
    // needs the main DLL's import lib (now built) to resolve
    // `laiath_get_active_queue_ptr()`. Skip silently on mock-kernels builds
    // (no prelude was computed).
    if let Some(prelude) = lgrf_prelude {
        lgrf_host_link(&icpx, &out_dir, &implib_file, &dll_file, &oneapi_lib, target_dir, jobs, prelude);
    }
}

/// Products of the LGRF compile + AOT prelude, handed from the concurrent
/// Phase-2 thread to the post-join `lgrf_host_link`. Holds the paths the host
/// link consumes: the spir64 (JIT) TU objects and the ONE combined (lnl+ptl)
/// AOT device object, plus the candidate list (for the log line) and the
/// prelude wall-time.
struct LgrfPrelude {
    lgrf_jit_objects: Vec<PathBuf>,
    dev_obj: PathBuf,
    lgrf_candidates: Vec<PathBuf>,
    prelude_secs: f64,
}

/// The LGRF (doubleGRF / 256-GRF) satellite-DLL source set, kept as a module
/// const so `build_lgrf_dll` and the coverage guard share ONE source of truth.
/// Each file is included only if present on disk (optional-by-design).
const LGRF_SOURCES: &[&str] = &[
    "esimd_dpas_moe_ggemm_lgrf.cpp", // canonical (presence hard-checked in build_lgrf_dll)
    "sdp_hd256_bf16_causal_lgrf.cpp",
    "sdp_hd256_bf16io_causal_lgrf.cpp",
    // HD=128 paged GQA flash prefill (MiniCPM5 chunked prefill, group 16, page 64).
    "sdp_gqa_prefill_paged_hd128_lgrf.cpp",
    // HD=128 flash prefill (Llama-arch MiniCPM5: GQA 16/2), flat + paged;
    // sibling of the HD=256 kernel.
    "sdp_hd128_bf16_causal_lgrf.cpp",
    // HD=512 flash prefill (Gemma4 FA layers) — large-Q-tile online-softmax
    // paged kernel; sibling of the HD=256 kernel (P5(c)).
    "sdp_hd512_bf16_causal_lgrf.cpp",
    "sdp_decode_multiq_v2_lgrf.cpp",
    // Cascade shared-prefix multi-session decode SDP — reads the shared KV
    // prefix ONCE for all N sessions (3-session MTP cascade win).
    "sdp_cascade_shared_lgrf.cpp",
    // Gemma 4 N-session x M-row paged GQA SDP (batched verify / batched draft): phase 1 +
    // merge, sessions and rows in the ND-range, SWA hd256 windowed and FA hd512.
    "sdp_gemma4_paged_nsess_lgrf.cpp",
    // N-session-batched NON-CAUSAL GQA attention (DFlash2 MxN batched draft) —
    // one fused DPAS flash launch for all N draft sessions, replacing the
    // per-session 3-launch oneDNN `laiath_gqa_attention_noncausal` pipeline.
    "sdp_gqa_noncausal_nsess_lgrf.cpp",
    // GQA-native split-KV non-causal flash attention (DSpark draft, hd256, n_kv=2, group 4,
    // seq_q<=16): replaces repeat_kv x2 + oneDNN laiath_gqa_attention_noncausal.
    "sdp_gqa_noncausal_native_lgrf.cpp",
    // hd128 sibling (DSpark draft MiniCPM5: n_kv=2, group 16, seq_q<=8).
    "sdp_gqa_noncausal_native_hd128_lgrf.cpp",
    // Fused-dequant TurboQuant paged SDP — consumes TQ-K3V4 packed K/V
    // directly inside V2 LGRF chunked phase1.
    "esimd_attention_turboquant_decode_paged_v2_lgrf.cpp",
    // R97o: DPAS-based Q4_K GGEMV chunked kernel.
    "esimd_dpas_ggemv_q4k_lgrf.cpp",
    // R98: in-register-dequant DPAS GEMM for Q4_K MoE prefill (high-nt).
    "esimd_dpas_ggemm_q4k_lgrf.cpp",
    // Q3_K AOS in-register-dequant DPAS grouped GEMM (MiniCPM5 MoE prefill, WP-PF1K).
    "esimd_dpas_ggemm_q3k_lgrf.cpp",
    // R97p: DPAS-based Q5_K GGEMV chunked kernel (MoE down).
    "esimd_dpas_ggemv_q5k_lgrf.cpp",
    // DPAS-fp16 Q4_K / Q5_K FLAT m-batched GEMV (distinct from the two chunked
    // MoE kernels above — flat dense [m,ncols]->[m,nrows] f32, m up to 32).
    // These give Q4_K/Q5_K the "weight read ONCE for the whole m" property that
    // only Q8_0/Q6_K had, so DFlash2 co-batched verify (m_total>=16) is ONE
    // dispatch instead of a recursive <=15-row SOA split that re-streams the
    // 16.9 GB weight set per sub-call. Dispatched from utils.rs
    // quant_matvec_bf16in_kq_m's m>15 wide-DPAS arm.
    "esimd_dpas_ggemv_q4_k_m_lgrf.cpp",
    "esimd_dpas_ggemv_q5_k_m_lgrf.cpp",
    // DPAS-fp16 Q8_0 m-batched GEMV — wins the m>=6 verify-path wide-N shapes
    // (MTP verify attn/fc/shexp). Dispatched from utils.rs quant_matvec_bf16in_kq_m.
    "esimd_dpas_ggemv_q8_0_m_lgrf.cpp",
    // DPAS-fp16 Q6_K m-batched GEMV — wins the m>=6 lm_head/vocab projection
    // (N=248320 K=2048): SOA falls to 68% roofline at m=9 (dequant-ALU-bound
    // under throttle); XMX MACs sustain throughput. Dispatched from utils.rs
    // quant_matvec_bf16in_kq_m (Q6K arm).
    "esimd_dpas_ggemv_q6_k_m_lgrf.cpp",
    // OSCAR fused dequant-in-attention decode (#528 STAGE 2).
    "esimd_attention_oscar_decode_paged_lgrf.cpp",
    // ViT tiled/flash noncausal attention (Qwen3.5/3.6-VL vision Phase 4).
    "vit_flash_attn_noncausal_lgrf.cpp",
    // PTQ1_0 (type 143) M=1 decode GEMV: DPAS-offloaded trit decode, measured in doubleGRF
    // (kernel_optimizer run laiath_ptq1_0_matvec_17408x5120_s1perf_r4, node 6 c5).
    "esimd_dequant_matvec_ptq1_0_lgrf.cpp",
    // PTQ1_0 (type 143) prefill GEMM entry: fused decode + bf16 DPAS on long-K shapes, measured in
    // doubleGRF (kernel_optimizer run laiath_ptq1_0_gemm_5120x17408_s1perf_prefill_r2, node 7);
    // other shapes call laiath_esimd_gemm_ptq1_0_onednn in prefill_gemm_quant.cpp (main DLL).
    "prefill_gemm_ptq1_0_lgrf.cpp",
    // qwen4moe prefill attention core (fa_indexer_prefill): causal paged GQA flash attention HD 256
    // with the indexer group mask, f32 q / out (replaces sparse_fa_m on prefill rows).
    "sdp_q4m_fa_prefill_lgrf.cpp",
    // qwen4moe routed-MoE prefill v1 kernels (256 GRF via grf_size<256> in the directly-linked JIT image).
    "esimd_qwen4moe_moe_pf_v1_lgrf.cpp",
    // q4e MoE prefill KD-6 fused gate/up + SwiGLU (IQ2_S / IQ2_XXS / IQ1_M, grf_size<256>), called by
    // laiath_esimd_moe_gate_up_swiglu_iq_dpas in esimd_dequant_iq2.cpp (main DLL).
    "esimd_moe_gate_up_iq_dpas_lgrf.cpp",
    // q4e MoE prefill KD-6 Q2_0 down, 16-row thread tile (grf_size<256>), called by
    // laiath_esimd_moe_down_q2_0_dpas in esimd_q2_0.cpp (main DLL).
    "esimd_moe_down_q2_0_dpas_lgrf.cpp",
    // Inkling-2-mini NVFP4 chunked MoE GEMM, decode / verify calls (grf_size<256> fast walk + 128-GRF
    // node-0 body; kernel_optimizer run s3p_r8_decode4k_moe_fp4_chunked_g6, node 9); prefill calls stay
    // on laiath_moe_fp4_chunked_prefill_bf16io (main DLL).
    "esimd_moe_fp4_chunked_decode_lgrf.cpp",
    // q4m_dec D: the df2 drafter XMX GEMV needs 256 GRF; in the main (JIT) DLL it compiled at 128 GRF with an 8.8 KB
    // spill (ISA dump 12-22) and ran 1.6x slower than the FMA kernel for gate/up.
    "dgpu_esimd_df2_draft_gemv_dp.cpp",
    // q4m-dec-E: dGPU XMX verify LM head + argmax (256 GRF, NR 64 KS 8); the main DLL entry
    // laiath_qwen4moe_lm_head_rows_q8_0_dpas_dgpu reaches it by dlsym (the main DLL image drops grf_size<256>).
    "dgpu_esimd_q8_0_dpas_head_lgrf.cpp",
    // Muse-Glimmer decode attention (32/2/128, page 64, window 0 or 2048, sigmoid gate): GQA-on-M DPAS
    // split-K over pages + wide merge (grf_size<256>; kernel_optimizer run mg-s1p-r2-attn-a, node 2);
    // muse_glimmer/layer.rs calls it before the shared v2_lgrf gated entry.
    "esimd_muse_glimmer_decode_attn_gated_lgrf.cpp",
    // Muse-Glimmer prefill dense IQ3_XXS GEMM (dtype 18, the four layer shapes): IQ3 decode into SLM + bf16
    // DPAS, 512 M x 128 N WG tile (grf_size<256>; kernel_optimizer run mg-s1p-r3-prefill-gemm-a, node 3);
    // muse_glimmer/layer.rs proj() calls it before the shared oneDNN IQ entry at seq_q > 1.
    "esimd_muse_glimmer_prefill_iq3xxs_gemm_lgrf.cpp",
    // Muse-Glimmer m-row verify attention (m 1..16 rows at [pos, pos + m), 32/2/128, page 64, window 0 or 2048,
    // sigmoid gate, positions to 131072): the decode attention bodies plus a row axis and multi-page chunks
    // (grf_size<256>); muse_glimmer/layer.rs Verify mode calls it.
    "esimd_muse_glimmer_verify_attn_gated_lgrf.cpp",
    // Muse-Glimmer m-row verify attention, K / V of a chunk shared by the rows (rows bit-equal to the entry above; one
    // WG serves several rows of a (chunk, kv head), or the rows of a chunk run in adjacent WGs) (grf_size<256>);
    // muse_glimmer/layer.rs Verify mode calls it, single-token decode keeps the entry above.
    "esimd_muse_glimmer_verify_attn_rows_gated_lgrf.cpp",
    // Muse-Glimmer m-row verify IQ3_XXS GEMVs (q + gate 2 x 4096 x 6656, ffn gate + up 2 x 19968 x 6656, attn out
    // 6656 x 4096, ffn down 6656 x 19968, m 1..16): x-stationary input-row tiles kept in GRF (grf_size<256>);
    // muse_glimmer/layer.rs Verify mode calls it, unaligned outputs fall back to the main-DLL entries in
    // esimd_muse_glimmer_verify_iq3xxs.cpp.
    "esimd_muse_glimmer_verify_iq3xxs_pair_lgrf.cpp",
    // Muse-Glimmer m-row verify IQ3_XXS GEMVs on DPAS (same four shapes, m 1..16): weights as the B operand, x as an
    // exact-scaled fp16 hi / lo A operand, fixed-order block and slice combines; ffn down uses a caller scratch for its
    // three K slices (grf_size<256>). Its own numerics class (not bit-equal to the entries above); muse_glimmer/layer.rs
    // Verify mode calls it only when the verify options select it.
    "esimd_muse_glimmer_verify_iq3xxs_dpas_lgrf.cpp",
    // Muse-Glimmer DFlash2 drafter Q4_K m-row GEMV (19968 x 6656, 6656 x 19968, 1024 x 6656, 4096 x 6656,
    // 6656 x 4096 at m 1..16) plus its fp16 input pack: K split over up to 16 threads per 8-row tile with a fixed-order
    // SLM add (grf_size<256>); drafts/dflash.rs calls it for a muse-glimmer target only, before the shared
    // laiath_esimd_dpas_ggemv_q4_k_m_fp16_lgrf (its unaligned-output fallback).
    "esimd_muse_glimmer_draft_q4k_m16_lgrf.cpp",
];

/// Feature-gated sources that are NOT in the default `sources` list (they only
/// appear under `mock-kernels`). Listed so the coverage guard does not flag
/// them as orphans on a normal `sycl` build.
const FEATURE_GATED_SOURCES: &[&str] = &[
    "mock_kernels.cpp", // mock-kernels feature only
];

/// `.cpp` files intentionally `#include`d into another translation unit rather
/// than compiled standalone. Empty today (every `.cpp` is its own TU); add here
/// if that ever changes so the coverage guard does not false-positive.
const KNOWN_NON_TU: &[&str] = &[];

/// Standalone diagnostic/gating programs: each has its own `main()` and is built
/// and run MANUALLY via `icpx` (recipe in the file's own header comment), never
/// by cargo. They must stay OUT of the DLLs — linking a `main()` into a shared
/// library is wrong, and these are one-off gating tools, not runtime kernels.
const STANDALONE_TOOLS: &[&str] = &[
    "dpas_rc6_ult.cpp", // Gate-0 ESIMD dpas RepeatCount!=8 correctness probe
];

/// Fail the build if any `sycl/*.cpp` is not registered in some build list, so a
/// forgotten kernel can never be silently omitted from the DLLs. Skipped under
/// `mock-kernels` (that mode deliberately compiles only a stub subset).
fn check_source_coverage(sycl_dir: &Path, active_sources: &[PathBuf]) {
    if env::var("CARGO_FEATURE_MOCK_KERNELS").is_ok() {
        return;
    }
    let basename = |p: &Path| p.file_name().and_then(|s| s.to_str()).map(str::to_string);

    let mut known: HashSet<String> = active_sources.iter().filter_map(|p| basename(p)).collect();
    known.extend(LGRF_SOURCES.iter().map(|s| s.to_string()));
    known.extend(FEATURE_GATED_SOURCES.iter().map(|s| s.to_string()));
    known.extend(KNOWN_NON_TU.iter().map(|s| s.to_string()));
    known.extend(STANDALONE_TOOLS.iter().map(|s| s.to_string()));

    let mut orphans: Vec<String> = fs::read_dir(sycl_dir)
        .unwrap_or_else(|e| panic!("build.rs: cannot read {}: {e}", sycl_dir.display()))
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("cpp"))
        .filter_map(|p| basename(&p))
        .filter(|name| !known.contains(name))
        .collect();
    orphans.sort();

    if !orphans.is_empty() {
        panic!(
            "build.rs: {} SYCL source file(s) in sycl/ are NOT registered in any \
             build list and would be SILENTLY OMITTED from the kernel DLLs: {:?}. \
             Add each to the correct list — main `sources`, `LGRF_SOURCES`, or the \
             mock/experimental branch — or, if a file is intentionally \
             #include-only, add it to `KNOWN_NON_TU`, or, if it is a standalone \
             manually-built `main()` diagnostic, to `STANDALONE_TOOLS`. \
             See laiath-kernels/README.md \
             \"Adding a new kernel\".",
            orphans.len(),
            orphans,
        );
    }
}

/// LGRF Phase ① (compile) + Phase ② (ptl AOT prelude). Runs CONCURRENTLY with
/// the main DLL device-link — it touches NO main-DLL product, so it has no
/// dependency on the main `.lib`. Returns `None` when the canonical LGRF source
/// is absent (build stays green before the LGRF kernel lands). On a hard
/// compile/AOT failure it panics (same loud-fail as the original code).
///
/// Emits NO `cargo:` directives: this runs on a spawned thread, and all
/// link-lib bookkeeping (and the fallback-on-failure reuse) lives in the
/// post-join `lgrf_host_link` so it stays on the main thread in a deterministic
/// order.
fn compute_lgrf_prelude(
    icpx: &str,
    sycl_dir: &std::path::Path,
    dnnl_include: &std::path::Path,
    out_dir: &std::path::Path,
    jobs: usize,
) -> Option<LgrfPrelude> {
    // Skip if the canonical LGRF source is missing (keeps build green before
    // the LGRF kernel source is added).
    let lgrf_src = sycl_dir.join("esimd_dpas_moe_ggemm_lgrf.cpp");
    if !lgrf_src.exists() {
        eprintln!("[build.rs] Skipping LGRF DLL (source not found): {}", lgrf_src.display());
        return None;
    }
    // Additional LGRF sources — compiled into the same DLL so they share the
    // `laiath_get_active_queue_ptr()` bridge and the AOT -doubleGRF flag.
    // Each file's own `LAIATH_LGRF_API` exports stay independent.
    //
    // The candidate set lives in the module-level `LGRF_SOURCES` const (shared
    // with the coverage guard). Each file is included only if present on disk,
    // preserving the old per-file `.exists()` gates. Adding a new LGRF .cpp =
    // one line in `LGRF_SOURCES`, and it auto-parallelizes.
    //
    // Warn (don't fail) on a listed-but-missing LGRF source via eprintln! (not
    // cargo:warning=, since this runs off the main thread) — the set is
    // optional-by-design, but a vanished file should be visible.
    for f in LGRF_SOURCES {
        if !sycl_dir.join(f).exists() {
            eprintln!(
                "[build.rs] LGRF source {f} is listed but missing on disk — \
                 skipped (the LGRF DLL will lack its kernels)"
            );
        }
    }
    let lgrf_candidates: Vec<PathBuf> = LGRF_SOURCES
        .iter()
        .map(|f| sycl_dir.join(f))
        .filter(|p| p.exists())
        .collect();

    let lgrf_name = "laiath_kernels_lgrf";

    // --- LGRF Phase ①: front-end compile each TU to .o in parallel ---------
    // The `-c` step carries `-fsycl-targets=spir64_gen` (target TAG only) so
    // the emitted device IR is marked for AOT; the link step then finds the
    // `spir64_gen` images to AOT. WITHOUT this tag the objects hold generic
    // `spir64` (JIT) IR and the link-step AOT silently produces a kernel-less
    // DLL (verified: 4.7 MB no-device-image DLL + a `-Wsycl-target` "found
    // targets: spir64-unknown-unknown" warning).
    //
    // CRITICAL: the per-device AOT options (`-Xs "-device lnl,ptl -options
    // -doubleGRF"`) are NOT passed here — they live ONLY at the link step.
    // Putting `-Xs -device …` on the `-c` step would invoke ocloc per-TU per
    // device and explode the build. (Verified: `-fsycl-targets=spir64_gen`
    // alone at `-c` runs NO ocloc — front-end only, ~2 s/TU.)
    let t_lgrf_compile = Instant::now();
    let lgrf_objects = compile_objects_parallel(
        icpx,
        &lgrf_candidates,
        out_dir,
        sycl_dir,
        dnnl_include,
        &["-fsycl-targets=spir64_gen".to_string()],
        "o",
        jobs,
    );
    let lgrf_compile_secs = t_lgrf_compile.elapsed().as_secs_f64();

    // --- LGRF Phase ②: combined (lnl,ptl) AOT ∥ spir64-JIT-compile ----------
    // The build's slowest stage is the per-device AOT: ocloc compiles every
    // kernel image with -doubleGRF, once per device. `-Xs "-device lnl,ptl"`
    // does the two devices SERIALLY inside ONE ocloc call, which is slower in
    // wall-time than two concurrent single-device passes — but it is the ONLY
    // form that produces a CORRECT binary. See the DO-NOT-SPLIT note below.
    // Alongside it we run a second concurrent task that compiles the TUs again
    // with the generic `spir64` (JIT) tag for the offline-fallback image. Both
    // are merged into ONE fat DLL at the host link (Phase ②b): exactly two DLLs
    // total — no extra DLL, no runtime-loader change.
    //
    // DO NOT SPLIT THIS BACK INTO TWO PER-DEVICE `-fsycl-link` PASSES.
    // Two passes emit two SEPARATE single-device `spir64_gen` device images per
    // module, concatenated in link order. DPC++/UR's `urDeviceSelectBinary`
    // (L0 adapter) picks the FIRST image whose target-spec string is
    // `spir64_gen` — it does NOT compare the device product / IP version. So
    // whichever device was linked first won for BOTH devices, and the other
    // device silently got a wrong-architecture zebin, which NEO then had to
    // rebuild from the embedded IR at runtime (runtime IGC, no error, just
    // slow). Measured on Arc B390 (PTL, IP 30.0.4) with the old two-pass DLL:
    // all 49 lnl (IP 20.4.4) descriptors were registered BEFORE all 49 ptl
    // (IP 30.0.4) ones, every `urDeviceSelectBinary` returned index 0, and the
    // 41-kernel turboquant decode image cost ~232 s of runtime IGC on a cold
    // NEO compiler cache — which is what failed nightly #299 WL-12
    // (decode_tps 2.1 vs gate 25.0). A single `-device lnl,ptl` call instead
    // emits one multi-device fat zebin per module, which NEO selects from
    // correctly at load. The extra build wall-time is the accepted price.
    //
    // Why spir64: a DLL with only lnl+ptl AOT images has NO JIT fallback, so a
    // GPU that is neither lnl nor ptl fails with "No kernel". Re-adding the
    // generic spir64 image restores the JIT fallback the original single-pass
    // (lnl,ptl) DLL had. It is JIT (no ocloc), so its compile is cheap (~20 s)
    // and is fully ABSORBED inside the much longer AOT window — near-zero extra
    // wall-time (measured: spir64 TU compile finished at +23 s of a 193 s ②).
    //
    // KEY MECHANISM (verified the hard way): the spir64 image canNOT be a
    // `-fsycl-link` device object — host-linking a `sycl-spir64` partial-link
    // object crashes `spirv-to-ir-wrapper`. It MUST flow as ordinary
    // `spir64`-tagged TU objects passed DIRECTLY to the host link (which emits
    // the JIT image inline), alongside the combined AOT `-fsycl-link` object.
    // The AOT object comes from `spir64_gen`-tagged TUs (`lgrf_objects`); the
    // JIT image comes from separate `spir64`-tagged TUs (`lgrf_jit_objects`).
    //
    // Measured (8 LGRF TUs, this PTL box): single-pass lnl,ptl link+AOT ≈ 338 s;
    // the (incorrect) 2-way per-device split was ≈ 185-210 s. We pay the ~338 s:
    // correctness over build wall-time. All targets retained (lnl + ptl AOT,
    // -O2, -doubleGRF; spir64 JIT).
    //
    // LNL AOT IS LOAD-BEARING — DO NOT DROP IT: without the lnl image the TQ
    // decode doubleGRF kernels (submit_tq_paged_v2_lgrf_phase1 etc.) JIT-compile
    // on the LNL cold first request at heavy cost (measured). ptl-only here was
    // tried and reverted for exactly this LNL regression. (The MAIN DLL stays
    // ptl-only AOT: it is already JIT on LNL today, so omitting its lnl image is
    // no LNL regression.) STRICTLY DO NOT add `bmg` (Battlemage dGPU) — LAIATH
    // ships PTL with LNL as the dev platform; BMG is never exercised.
    let lgrf_devices = "lnl,ptl";
    let dev_obj: PathBuf = out_dir.join(format!("{lgrf_name}_dev_lnl_ptl.obj"));
    // spir64 (JIT) TU objects — distinct from the spir64_gen `lgrf_objects`.
    let lgrf_jit_objects: Vec<PathBuf> = lgrf_candidates
        .iter()
        .map(|src| {
            let stem = src.file_stem().unwrap().to_string_lossy();
            out_dir.join(format!("{stem}.jit.o"))
        })
        .collect();

    std::thread::scope(|scope| {
        // Combined (lnl,ptl) AOT device-link task — the expensive ocloc pass.
        // ONE `-device lnl,ptl` call → ONE multi-device fat zebin per module.
        {
            let icpx = icpx.to_string();
            let lgrf_objects = &lgrf_objects;
            let dev_obj = &dev_obj;
            scope.spawn(move || {
                let mut cmd = Command::new(&icpx);
                cmd.arg("-fsycl")
                    // Partially-linked AOT device object; merged at host link.
                    .arg("-fsycl-link")
                    .arg("-O2")
                    // Parallelize the per-image llvm-foreach/ocloc sub-stage.
                    .arg(format!("-fsycl-max-parallel-link-jobs={jobs}"));
                for obj in lgrf_objects {
                    cmd.arg(obj);
                }
                cmd.arg("-fsycl-targets=spir64_gen")
                    .arg("-Xs")
                    .arg(format!("-device {lgrf_devices} -options -doubleGRF"));
                // Linux: PIC + CET for the image-registration wrapper this
                // step emits (else TEXTREL and no IBT/SHSTK note in the .so).
                cmd.args(os::devlink_host_args());
                cmd.arg("-o").arg(dev_obj);
                let output = cmd.output().unwrap_or_else(|e| {
                    panic!("Failed to run icpx LGRF device-link ({lgrf_devices}): {e}")
                });
                if !output.status.success() {
                    let stderr = String::from_utf8_lossy(&output.stderr);
                    let stdout = String::from_utf8_lossy(&output.stdout);
                    panic!(
                        "LGRF device-link (AOT {lgrf_devices}) failed:\nstdout: {stdout}\nstderr: {stderr}"
                    );
                }
                os::mark_devlink_cet(&icpx, dev_obj).unwrap_or_else(|e| panic!("{e}"));
            });
        }
        // Second task: recompile TUs with the spir64 (JIT) tag → `<stem>.jit.o`
        // (distinct ext so it does not clobber the AOT `<stem>.o` the device-
        // link task is reading). Cheap (no ocloc); absorbed in the AOT window.
        scope.spawn(|| {
            let produced = compile_objects_parallel(
                icpx,
                &lgrf_candidates,
                out_dir,
                sycl_dir,
                dnnl_include,
                &["-fsycl-targets=spir64".to_string()],
                "jit.o",
                jobs,
            );
            debug_assert_eq!(produced, lgrf_jit_objects);
        });
    });
    // Total prelude wall = front-end compile + the (lnl,ptl) AOT ∥ spir64 JIT window.
    let prelude_secs = t_lgrf_compile.elapsed().as_secs_f64();
    let _ = lgrf_compile_secs; // (compile sub-phase timing folded into total)

    Some(LgrfPrelude {
        lgrf_jit_objects,
        dev_obj,
        lgrf_candidates,
        prelude_secs,
    })
}

/// LGRF Phase ②b: host-link the combined (lnl,ptl) AOT device object + the
/// spir64 JIT image into the satellite DLL, then place it + emit the
/// `cargo:rustc-link-*` directives.
/// Runs on the MAIN thread AFTER the main DLL device-link, because the host
/// link consumes a reference to the main DLL (`main_implib` on Windows, the
/// main `.so` itself on Linux) to resolve `laiath_get_active_queue_ptr()`.
#[allow(clippy::too_many_arguments)] // build-script helper; args are independent link inputs
fn lgrf_host_link(
    icpx: &str,
    out_dir: &std::path::Path,
    main_implib: &std::path::Path,
    main_dll_file: &std::path::Path,
    oneapi_lib: &str,
    target_dir: &std::path::Path,
    _jobs: usize,
    prelude: LgrfPrelude,
) {
    let lgrf_name = "laiath_kernels_lgrf";
    let lgrf_file = out_dir.join(shared_lib_filename(lgrf_name));
    let lgrf_implib = out_dir.join(format!("{lgrf_name}.lib"));
    let LgrfPrelude { lgrf_jit_objects, dev_obj, lgrf_candidates, prelude_secs } = prelude;

    let t_lgrf_link = Instant::now();
    // --- LGRF Phase ②b: host-link both images into ONE fat DLL -------------
    // Inputs: the spir64-tagged JIT TU objects (emit the JIT fallback image
    // inline) + the ONE combined (lnl,ptl) `-fsycl-link` AOT device object.
    // NOTE the host link consumes the JIT objects (`lgrf_jit_objects`), NOT the
    // AOT `lgrf_objects`: a spir64 partial-link object crashes
    // spirv-to-ir-wrapper, so the JIT image must arrive as ordinary
    // `spir64`-tagged TU objects. The AOT image arrives pre-linked, already
    // carrying BOTH device targets in one multi-device zebin per module — do
    // not go back to passing two single-device objects here (see the
    // DO-NOT-SPLIT note in `compute_lgrf_prelude`). Fast (~4 s) — no AOT here.
    //
    // Linux (`os::SPLIT_DEVICE_LINK`): the JIT image is device-linked by its own
    // `-fsycl-link` step into `<lgrf>_dev_jit.o` and everything is host-linked
    // WITHOUT `-fsycl` (the spir64 partial-link crash above is in the `-fsycl`
    // host link re-reading the bundle; a plain link never reads it). See
    // build_linux.rs `SPLIT_DEVICE_LINK`.
    let mut cmd = Command::new(icpx);
    if os::SPLIT_DEVICE_LINK {
        let jit_dev_obj = out_dir.join(format!("{lgrf_name}_dev_jit.o"));
        let mut dev = Command::new(icpx);
        dev.arg("-fsycl").arg("-fsycl-link").arg("-O2")
            .arg("-fsycl-targets=spir64");
        dev.args(os::devlink_host_args());
        for obj in &lgrf_jit_objects {
            dev.arg(obj);
        }
        dev.arg("-o").arg(&jit_dev_obj);
        eprintln!("[build.rs] Device-linking LGRF spir64 JIT image (-fsycl-link): {dev:?}");
        // Hard errors on this (Linux) path: a missing or stale LGRF library
        // must never pass as a green build.
        match dev.output() {
            Ok(o) if o.status.success() => {
                os::mark_devlink_cet(icpx, &jit_dev_obj).unwrap_or_else(|e| panic!("{e}"));
            }
            Ok(o) => panic!(
                "LGRF JIT -fsycl-link failed:\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&o.stdout),
                String::from_utf8_lossy(&o.stderr)
            ),
            Err(e) => panic!("LGRF JIT -fsycl-link could not start: {e}"),
        }
        cmd.arg("-shared").arg("-O2");
        for obj in &lgrf_jit_objects {
            cmd.arg(obj);
        }
        cmd.arg(&dev_obj).arg(&jit_dev_obj);
    } else {
        cmd.arg("-fsycl").arg("-shared").arg("-O2")
            .arg("-fsycl-targets=spir64");
        for obj in &lgrf_jit_objects {
            cmd.arg(obj);
        }
        cmd.arg(&dev_obj);
    }
    cmd.arg("-o").arg(&lgrf_file);
    cmd.args(os::lgrf_extra_link_args(&lgrf_implib));
    cmd.args(os::hardening_link_args());
    cmd.arg(format!("-L{oneapi_lib}"));
    if os::SPLIT_DEVICE_LINK {
        cmd.arg("-lsycl");
    }
    // Link against the main DLL so the LGRF kernel can call
    // laiath_get_active_queue_ptr() to share the SYCL queue. Windows links
    // against the import lib; Linux links the main .so directly (no implib).
    let main_link_target = os::main_link_target(main_implib, main_dll_file);
    cmd.arg(main_link_target.to_str().unwrap());

    eprintln!("[build.rs] Host-linking merged LGRF DLL (combined lnl,ptl AOT + spir64 JIT): {cmd:?}");
    let output = cmd.output().expect("Failed to run icpx for LGRF host link");
    let lgrf_link_secs = t_lgrf_link.elapsed().as_secs_f64();
    println!(
        "cargo:warning=kernels: LGRF-DLL compile+AOT {:.1}s ({} TUs) / host-link {:.1}s ((lnl,ptl)∥spir64, ran concurrent w/ main link)",
        prelude_secs,
        lgrf_candidates.len(),
        lgrf_link_secs
    );
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        if os::SPLIT_DEVICE_LINK {
            // Linux: a failed LGRF host link (incl. a cet-report error) fails
            // the build; the fallback below would ship without it or stale.
            panic!("LGRF host link failed:\nstdout: {stdout}\nstderr: {stderr}");
        }
        eprintln!("[build.rs] LGRF DLL build FAILED:\nstdout: {stdout}\nstderr: {stderr}");
        eprintln!("[build.rs] Continuing without LGRF DLL (main DLL still works).");
        eprintln!("[build.rs] Note: --int4-pure path will fail to link without this DLL.");
        eprintln!("[build.rs] Ensure llvm-foreach.exe and ocloc.exe are on PATH (see research.md).");
        // Fallback: the dependent rlib references a LGRF symbol and we must
        // emit rustc-link-lib every build. Reuse a previously-built .lib if
        // one exists on disk — otherwise linker failure is unavoidable.
        if lgrf_implib.exists() {
            eprintln!("[build.rs] Reusing prior LGRF .lib at {}", lgrf_implib.display());
            println!("cargo:rustc-link-search=native={}", out_dir.display());
            println!("cargo:rustc-link-lib=dylib={lgrf_name}");
        } else {
            eprintln!("[build.rs] No prior LGRF .lib found — linker will fail.");
        }
        return;
    }
    eprintln!("[build.rs] LGRF DLL compiled: {}", lgrf_file.display());

    // Copy to target/release next to the main DLL.
    let dst = target_dir.join(shared_lib_filename(lgrf_name));
    if let Err(e) = std::fs::copy(&lgrf_file, &dst) {
        if os::SPLIT_DEVICE_LINK {
            panic!("Failed to copy LGRF DLL to {}: {}", dst.display(), e);
        }
        eprintln!("[build.rs] Failed to copy LGRF DLL to {}: {}", dst.display(), e);
        return;
    }
    let deps_dir = target_dir.join("deps");
    if deps_dir.exists() {
        let _ = std::fs::copy(&lgrf_file, deps_dir.join(shared_lib_filename(lgrf_name)));
    }
    let examples_dir = target_dir.join("examples");
    if examples_dir.exists() {
        let _ = std::fs::copy(&lgrf_file, examples_dir.join(shared_lib_filename(lgrf_name)));
    }

    // Tell Cargo to link against the LGRF import library so Rust callers can
    // resolve `laiath_esimd_dpas_ggemm_q4_0_soa_chunked_lgrf`.
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=dylib={lgrf_name}");
}

fn find_icpx() -> String {
    // Check ONEAPI_ROOT environment variable first
    if let Ok(root) = env::var("ONEAPI_ROOT") {
        let bin = PathBuf::from(&root).join("compiler").join("latest").join("bin");
        let icpx = bin.join(os::icpx_exe_name());
        if icpx.exists() {
            return icpx.to_string_lossy().into_owned();
        }
    }

    // Default hardcoded install path (Windows only; Linux has none).
    if let Some(default) = os::default_icpx_path() {
        if default.exists() {
            return default.to_string_lossy().into_owned();
        }
    }

    // Try PATH -- on Linux the oneAPI Docker image's setvars.sh puts icpx here.
    "icpx".to_string()
}

fn find_oneapi_lib() -> String {
    if let Ok(root) = env::var("ONEAPI_ROOT") {
        let lib = PathBuf::from(&root).join("compiler").join("latest").join("lib");
        if lib.exists() {
            return lib.to_string_lossy().into_owned();
        }
    }

    let default = r"C:\Program Files (x86)\Intel\oneAPI\compiler\latest\lib";
    if PathBuf::from(default).exists() {
        return default.to_string();
    }

    panic!("Cannot find Intel oneAPI lib directory. Set ONEAPI_ROOT environment variable.");
}

/// Determine the active compiler's SYCL runtime major version by scanning
/// its bin dir for a `sycl<N>.dll` (e.g. `sycl8.dll` for oneAPI 2025,
/// `sycl9.dll` for oneAPI 2026). Uses the same resolution order as
/// `find_icpx()`: `ONEAPI_ROOT`/compiler/latest/bin first, then the default
/// system install. Returns `None` if the bin dir can't be read or no
/// matching DLL is found (callers must treat that as "unknown — don't
/// filter on version").
fn active_compiler_sycl_version() -> Option<u32> {
    let mut bin_dirs = Vec::new();
    if let Ok(root) = env::var("ONEAPI_ROOT") {
        bin_dirs.push(PathBuf::from(root).join("compiler").join("latest").join("bin"));
    }
    bin_dirs.push(PathBuf::from(
        r"C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin",
    ));

    for bin_dir in bin_dirs {
        let Ok(entries) = fs::read_dir(&bin_dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(name) = name.to_str() else { continue };
            // Match exactly `sycl<digits>.dll` — reject `sycl-jit.dll`,
            // `sycl9-preview.dll`, `sycl9d.dll`, etc.
            let Some(rest) = name.strip_prefix("sycl") else { continue };
            let Some(digits) = rest.strip_suffix(".dll") else { continue };
            if !digits.is_empty() && digits.chars().all(|c| c.is_ascii_digit()) {
                if let Ok(n) = digits.parse::<u32>() {
                    return Some(n);
                }
            }
        }
    }
    None
}

/// Read `dnnl.dll` and find the SYCL runtime major version it imports, by
/// scanning the raw file bytes for the ASCII literal `sycl<digits>.dll`
/// (e.g. the import-table string `sycl9.dll`). This is a simple byte-window
/// scan, not a proper PE import-table parse — it assumes the only
/// `sycl<digits>.dll`-shaped ASCII substring in the file is the actual DLL
/// import name, which holds for oneDNN's dnnl.dll in practice. Returns
/// `None` if the file is missing/unreadable or no match is found.
fn dnnl_dll_sycl_version(dnnl_dll: &Path) -> Option<u32> {
    let bytes = fs::read(dnnl_dll).ok()?;
    let needle = b"sycl";
    let mut i = 0;
    while i + needle.len() < bytes.len() {
        if &bytes[i..i + needle.len()] != needle {
            i += 1;
            continue;
        }
        let mut j = i + needle.len();
        let digits_start = j;
        while j < bytes.len() && bytes[j].is_ascii_digit() {
            j += 1;
        }
        if j > digits_start && bytes[j..].starts_with(b".dll") {
            if let Ok(n) = std::str::from_utf8(&bytes[digits_start..j]).unwrap_or("").parse::<u32>()
            {
                return Some(n);
            }
        }
        i += 1;
    }
    None
}

/// Format a SYCL major version for a log line, e.g. `Some(9)` -> `"sycl9.dll"`,
/// `None` -> `"unknown"`.
fn fmt_sycl(v: Option<u32>) -> String {
    v.map(|n| format!("sycl{n}.dll")).unwrap_or_else(|| "unknown".into())
}

/// Unconditionally log (via `cargo:warning=`, so it's always visible in the
/// build log / CI console) the active compiler's SYCL runtime version
/// alongside the SYCL version imported by the selected dnnl.dll, so a
/// mismatch is diagnosable straight from the build log without re-running
/// `dnnl_dll_sycl_version` by hand.
fn log_sycl_versions(compiler_ver: Option<u32>, root: &str) {
    let dll_ver = dnnl_dll_sycl_version(&PathBuf::from(root).join("bin/dnnl.dll"));
    println!(
        "cargo:warning=SYCL runtime: compiler={}, selected dnnl={} (root={root})",
        fmt_sycl(compiler_ver),
        fmt_sycl(dll_ver),
    );
}

fn find_dnnl_root() -> String {
    let compiler_sycl_ver = active_compiler_sycl_version();

    // Explicit DNNL_ROOT wins — manual override for local A/B testing against
    // a different oneDNN build of your own (no example bundled in-repo),
    // independent of whatever the active oneAPI install ships.
    if let Ok(root) = env::var("DNNL_ROOT") {
        if PathBuf::from(&root).join("include").join("oneapi/dnnl/dnnl.hpp").exists() {
            if let Some(compiler_ver) = compiler_sycl_ver {
                let dll_ver = dnnl_dll_sycl_version(&PathBuf::from(&root).join("bin/dnnl.dll"));
                if let Some(dll_ver) = dll_ver {
                    if dll_ver != compiler_ver {
                        println!(
                            "cargo:warning=DNNL_ROOT={root} dnnl.dll imports sycl{dll_ver}.dll \
                             but active compiler uses sycl{compiler_ver}.dll — proceeding anyway \
                             since DNNL_ROOT is an explicit override, but this may fail to load \
                             at runtime."
                        );
                    }
                }
            }
            log_sycl_versions(compiler_sycl_ver, &root);
            return root;
        }
        eprintln!(
            "[build.rs] warning: DNNL_ROOT={root} has no include/oneapi/dnnl/dnnl.hpp, falling back"
        );
    }

    // Default: resolve oneDNN from the active oneAPI install. Release
    // packages are now self-contained (SYCL/UR/TBB/oneDNN all copied from the
    // SAME build-time install), so there is no version-skew risk between the
    // build machine's oneDNN and its SYCL runtime — always use whatever
    // oneDNN ships alongside the active oneAPI toolkit rather than preferring
    // a separately-pinned tree.
    let mut checked: Vec<PathBuf> = Vec::new();
    if let Ok(oneapi_root) = env::var("ONEAPI_ROOT") {
        let candidate = PathBuf::from(&oneapi_root).join("dnnl").join("latest");
        if candidate.join("include").join("oneapi/dnnl/dnnl.hpp").exists() {
            let root = candidate.to_string_lossy().into_owned();
            log_sycl_versions(compiler_sycl_ver, &root);
            return root;
        }
        checked.push(candidate);
    }
    let default = os::default_dnnl_root();
    if default.join("include").join("oneapi/dnnl/dnnl.hpp").exists() {
        let root = default.to_string_lossy().into_owned();
        log_sycl_versions(compiler_sycl_ver, &root);
        return root;
    }
    checked.push(default);

    panic!(
        "Cannot find oneDNN. Checked: {}. Install the oneAPI oneDNN component \
         (part of the Intel oneAPI Base Toolkit), or set DNNL_ROOT explicitly \
         to an oneDNN install dir.",
        checked
            .iter()
            .map(|p| p.display().to_string())
            .collect::<Vec<_>>()
            .join(", "),
    );
}
