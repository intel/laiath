// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Architecture registry -- the one place that maps `general.architecture`
//! (from GGUF) to per-arch defaults.
//!
//! Today this just picks the chat template; as the framework grows, any other
//! "this constant depends on the arch" lookups should land here too (e.g.
//! default RoPE style, specific MTP topology, tokenizer quirks). The goal is
//! that registering a new supported architecture is a single entry in this
//! file plus any new variants the entry references.
//!
//! Entries are keyed by the raw architecture string; unknown archs fall back
//! to conservative defaults with a warning so we fail loud rather than silently
//! running a wrong chat template.

use crate::crypto;

/// Archs LAIATH can load as a model; the decisions preflight architecture_supported check reads this.
pub const SUPPORTED_ARCHES: &[&str] = &["qwen35", "qwen35moe", "gemma4", "minicpm5", "llama", "inkling2_loop", "muse-glimmer"];

/// Family key of MiniCPM5-2B: GGUF arch `llama` with `tokenizer.ggml.pre = minicpm5`.
pub const MINICPM5_DENSE: &str = "minicpm5-dense";

/// Resolve the family key a GGUF is dispatched on: [`MINICPM5_DENSE`] only for
/// (`"llama"`, `Some("minicpm5")`), else the raw GGUF arch. `supports_tools`,
/// `supports_logprobs`, `supports_thinking`, `thinking_default_when_unset` and
/// `blessed_template_hashes` (and the tokenizer's tool marker and extra-EOS
/// rules) key on it; `SUPPORTED_ARCHES`, `default_prefill_chunk_size` and
/// `ModelArch` stay on the raw GGUF arch.
pub fn family_key<'a>(gguf_arch: &'a str, pre: Option<&str>) -> &'a str {
    if gguf_arch == "llama" && pre == Some("minicpm5") {
        MINICPM5_DENSE
    } else {
        gguf_arch
    }
}

/// Whether `arch` (a `general.architecture` value) is in [`SUPPORTED_ARCHES`].
pub fn is_supported_arch(arch: &str) -> bool {
    SUPPORTED_ARCHES.contains(&arch)
}

/// Phase-5 (ADR-10): whether this architecture supports `<think>...</think>` CoT.
/// Returns true for Qwen3 archs (which have `<think>` in their template).
/// Non-Qwen3 archs return false; requests with `thinking` field against
/// such models return 422 `thinking_unsupported_for_model`.
/// Whether this arch can serve tool-calling requests (`tools` non-empty).
/// Returns true for arches that have a tool-call rendering surface in the
/// GGUF's own minijinja `tokenizer.chat_template` AND a tool-call extraction
/// parser (`laiath-api::tool_support` etc.) for the model's tool-call
/// surface.
///
/// `qwen35moe` has both (XML-in-XML `<tool_call>...</tool_call>` extraction
/// and minijinja tool-call rendering, structurally verified per-request by
/// `Tokenizer::apply_chat_template_with_tools_checked`'s guard). `gemma4`
/// has both too: its GGUF template renders `tools` (`<|tool>` declarations,
/// `<|tool_call>` / `<|tool_response>` turns) and `Gemma4ToolCallParser`
/// extracts `<|tool_call>call:name{...}<tool_call|>`. Other arches return
/// false until added.
///
/// The OpenAI / Anthropic HTTP handlers use this to emit a 422
/// `tools_unsupported_for_model` BEFORE the request reaches the engine,
/// rather than silently dropping `tools` on the prompt floor.
pub fn supports_tools(arch: &str) -> bool {
    match arch {
        "qwen35moe" => true,
        // ADR-007: same tool-call rendering + extraction parser as
        // `qwen35moe` (assumption, not yet independently verified for
        // this arch).
        "qwen35" => true,
        // qwen4exp: Qwen XML tool_call template, same parser (D23).
        "qwen4exp" => true,
        // minicpm5: `<function name><param name>` surface (minicpm5_xml parser).
        "minicpm5" => true,
        // MiniCPM5-2B (family key MINICPM5_DENSE: arch llama + pre minicpm5): XML
        // `<function name=..>` tool calls, served by the `minicpm5_xml` parser.
        MINICPM5_DENSE => true,
        "gemma4" => true,
        // inkling2_loop: `<|content_invoke_tool_json|>` blocks, `invoke_tool_json` parser.
        "inkling2_loop" => true,
        // muse-glimmer: `to=<recipient>` tool-call headers in the embedded template.
        "muse-glimmer" => true,
        _ => false,
    }
}

/// Whether this arch serves per-request `logprobs`. Archs outside the
/// allowlist do not (logprobs requests finish with error).
pub fn supports_logprobs(arch: &str) -> bool {
    matches!(arch, "qwen35moe" | "qwen35" | "qwen4exp" | "gemma4" | "minicpm5" | "inkling2_loop" | "muse-glimmer" | MINICPM5_DENSE)
}

/// Whether this arch has a wired vision path (Qwen3-VL tower + mmproj splice,
/// Inkling-2 ViT + mmproj splice; mirrors engine-base `ModelConfig::supports_vision`).
/// `qwen4exp` is true at the arch-string level (Qwen4-35B-A3B shares it with
/// Flash Next); engine admission rejects Flash Next via `ModelArch::Qwen4Exp`.
pub fn supports_vision(arch: &str) -> bool {
    matches!(arch, "qwen35moe" | "qwen35" | "qwen4exp" | "inkling2_loop")
}

/// (arch, graph ids) rows of capabilities served through a correct but
/// degraded server-level fallback. No arch degrades on this branch.
const DEGRADED_TABLE: &[(&str, &[&str])] = &[];

/// Look up `arch` in `table`; empty when absent.
pub fn degraded_in(
    table: &'static [(&'static str, &'static [&'static str])],
    arch: &str,
) -> &'static [&'static str] {
    table
        .iter()
        .find(|(a, _)| *a == arch)
        .map(|(_, ids)| *ids)
        .unwrap_or(&[])
}

/// The production degrade table.
pub fn degraded_table() -> &'static [(&'static str, &'static [&'static str])] {
    DEGRADED_TABLE
}

/// Capability ids (graph ids) the arch serves through a degraded fallback.
/// No arch degrades on this branch.
pub fn degraded_capabilities(arch: &str) -> &'static [&'static str] {
    degraded_in(DEGRADED_TABLE, arch)
}

/// Default `prefill_chunk_size` (in tokens) for this arch. Used by the
/// engine to set up the runtime scheduler at startup before any request
/// arrives. The env var `LAIATH_PREFILL_CHUNK` overrides this — see
/// `Scheduler::new`.
///
/// Per-arch tuning rationale:
///   * `qwen35moe` → 512. Historical default. Fits Qwen3.5/3.6 head shape
///     (HD=128 FA, n_kv=4) where prefill bandwidth scales sublinearly past
///     this size — bigger chunks don't pay back the latency tail.
///   * `gemma4` → 2048. Gemma 4's attention is heavier per token (HD=512
///     FA / HD=256 SWA, more matmul per token) and the chunked-prefill
///     overhead per chunk (one paged KV write + one SDP launch) is larger
///     in absolute terms. 2048 amortizes the per-chunk overhead 4× over
///     the Qwen default while still keeping the SDP-mask / Q/K/V scratch
///     allocations bounded under 16 GB on Arc 140V.
///
/// Other archs return the workspace default (512) until tuned.
pub fn default_prefill_chunk_size(arch: &str) -> usize {
    match arch {
        "gemma4" => 2048,
        // qwen35moe (Qwen3.5/3.6-MoE incl. the GDN+FA hybrid): the TTFT
        // optimization (PR #609) raised the default prefill chunk to 4096.
        // The buffer-reuse overlay keeps the larger-chunk activation scratch
        // within the UMA budget; @4096 TTFT is -40~58% vs the historical 512.
        "qwen35moe" => 4096,
        // qwen35 (Qwen3.8-27B dense, GDN+FA hybrid): was previously
        // unregistered and fell through to the 512 workspace default by
        // accident, not by design. Registered to match qwen35moe's 4096 —
        // per 2026-08-19-qwen38-27b-radix-cache-design
        // Phase B, this model's memory working set is smaller than the
        // qwen35moe incumbent's, so the same 4096 chunk fits.
        "qwen35" => 4096,
        "qwen4exp" => 4096,
        // minicpm5 (15B-A2.5B MoE): after PF1 each chunk reads every expert
        // once (5.8 GB), so 2048 cuts the pass from 15 to 4 chunks (MoE weight
        // floor 0.83 -> 0.22 s). Source: s1-perf plan-prefill.md section 1,
        // P01 (2048) vs P02 (4096) prefill medians, gemma4 precedent above.
        "minicpm5" => 2048,
        _ => 512,
    }
}

pub fn supports_thinking(arch: &str) -> bool {
    match arch {
        "qwen35moe" => true,
        // ADR-007: same ChatML `<think>...</think>` channel as `qwen35moe`.
        // Verified 2026-08-29 against the Qwen3.8-27B GGUF chat template
        // (`enable_thinking` undefined → `<think>\n` ⇒ default thinking ON;
        // `defined && false` → empty `<think></think>`), matching vLLM/SGLang
        // "Qwen3 series enabled by default".
        "qwen35" => true,
        // qwen4exp: same ChatML `<think>` template (enable_thinking default on).
        "qwen4exp" => true,
        // minicpm5: textual `<think>`/`</think>` (ordinary vocab ids 8/9).
        "minicpm5" => true,
        // MiniCPM5-2B thinking=on is not admitted (Q4_K_M greedy reasons to max_tokens, review RV-11; revisit with a reasoning guard).
        // Gemma 4: the `<|channel>thought\n...<channel|>` reasoning channel is
        // split by the API Router (not by the engine, see
        // `engine_splits_reasoning`), so the capability is admitted.
        "gemma4" => true,
        // inkling2_loop: `<|content_thinking|>...<|end_message|>` message, split by the API
        // Router (not the engine, see `engine_splits_reasoning`); template default is ON.
        "inkling2_loop" => true,
        // muse-glimmer: the template renders `Reasoning strength: N.` (default on).
        "muse-glimmer" => true,
        _ => false,
    }
}

/// Arches that refuse `thinking=on` (`supports_thinking` is false) but still
/// render an explicit `enable_thinking=false` for a thinking-off default.
/// MiniCPM5-2B: "off ... unchanged" (minicpm5-2b.requirements.md:73).
pub fn thinking_off_only(arch: &str) -> bool {
    arch == MINICPM5_DENSE
}

/// The single bridge mapping for the `None` ("client/env left `enable_thinking`
/// unset, defer to the template") boundary of the tri-state
/// `Option<bool>` `enable_thinking` (issue #1402 minijinja-sole migration,
/// C2). Used at every remaining site that still needs a concrete `bool`
/// instead of the tri-state:
///   - `laiath-engine/src/state.rs`'s output-classification bookkeeping
///     (`seen_think_end` init, `<think>` budget) reading the `engine.thinking`
///     extras KV, which is genuinely ABSENT (not `false`) when the client
///     left thinking unset post-#1402 flip. This is the ONLY surviving
///     consumer after #1402 D3 retired the hand-rolled chat-template
///     fallback that used to be this fn's other call site.
///
/// This now differs from `supports_thinking`: `qwen35moe | qwen35` default
/// ON, every other arch (gemma4 included) OFF. The gemma4 template default is
/// `enable_thinking | default(false)` (gemma4_26b_chat_template.jinja:180) and
/// `Tokenizer::thinking_default_when_unset` (tokenizer.rs) falls back to this
/// arch default when its `<think>` probe cannot classify the gemma4 prompt, so
/// a default of true would route every unset reply to reasoning_content.
pub fn thinking_default_when_unset(arch: &str) -> bool {
    // minicpm5: with `enable_thinking` omitted the template emits nothing
    // after `<|im_start|>assistant\n` (model decides): not default-ON.
    // gemma4: template default is OFF (see above).
    if matches!(arch, "minicpm5" | MINICPM5_DENSE | "gemma4") {
        return false;
    }
    supports_thinking(arch)
}

/// Arches whose `</think>` boundary the ENGINE classifies. gemma4 is split
/// by the API Router (WP10b); every other arch is split by the engine
///.
pub fn engine_splits_reasoning(arch: &str) -> bool {
    !matches!(arch, "gemma4" | "inkling2_loop" | "muse-glimmer")
}

/// ADVISORY ONLY (#1402 D4, ADR-1 amendment): return the set of
/// fingerprints of GGUF `tokenizer.chat_template` strings that were
/// previously known-good for `arch` under ADR-1's byte-exactness policy
/// (design.md S2.3 step 6). This is now consumed ONLY for load-time
/// logging (`tokenizer.rs::compute_template_fingerprint_and_gate`,
/// surfaced via `Tokenizer::tools_unsupported()`/`chat_template_hash()`) --
/// it is NOT consulted by any tool-calling admission gate any more. The
/// real per-request admission check is
/// `Tokenizer::apply_chat_template_with_tools_checked`'s runtime structural
/// guard (does the rendered tools-prompt actually contain the `<tool_call>`
/// marker the response parser requires?), because a byte-level hash
/// mismatch is frequently harmless (whitespace/line-ending/comment
/// repackaging by a different GGUF quantizer) and was producing
/// false-positive tool-calling rejections.
///
/// The load-time fingerprint hashes the **GGUF-embedded** template string
/// (`gguf.get_str("tokenizer.chat_template")`). That may differ from the
/// upstream HF `chat_template.jinja` because the quantizer's packaging step
/// can mutate line endings, whitespace, etc. Both flavours are therefore
/// blessed when they differ: the GGUF-embedded hash handles what ships
/// today, and the HF `.jinja` hash covers GGUFs packaged by a different
/// quantizer whose embed matches the HF bytes verbatim. Provenance for each
/// entry is in `laiath-core/tests/fixtures/fixtures_sources.md`.
///
/// Adding a new blessed fingerprint is a one-line edit: append a
/// `crypto::Fingerprint` literal to the appropriate arm below. Regenerate
/// HF-file and GGUF-embedded hashes via
/// `cargo run --bin print_gguf_embedded_template_hash -- <path>`.
pub fn blessed_template_hashes(arch: &str) -> &'static [crypto::Fingerprint] {
    match arch {
        // qwen35moe covers both Qwen3.5-35B-A3B and Qwen3.6-35B-A3B.
        "qwen35moe" => &QWEN35MOE_BLESSED,
        // qwen35 covers Qwen3.8-27B (dense GDN+FA hybrid, ADR-007).
        "qwen35" => &QWEN35_BLESSED,
        "qwen4exp" => &QWEN4EXP_BLESSED,
        // gemma4 covers google/gemma-4-26B-A4B-it (and its unsloth GGUF
        // variants, which embed the same Jinja modulo line endings).
        "gemma4" => &GEMMA4_BLESSED,
        // minicpm5 GGUF-embedded template (gguf-analysis.md, template_len 9060);
        // MINICPM5_DENSE covers MiniCPM5-2B (arch llama + pre minicpm5), whose
        // GGUF-embedded template has the same 32-byte fingerprint.
        "minicpm5" | MINICPM5_DENSE => &MINICPM5_BLESSED,
        // muse-glimmer GGUF-embedded template (sha256 of the embedded string).
        "muse-glimmer" => &MUSE_GLIMMER_BLESSED,
        _ => &[],
    }
}

const MUSE_GLIMMER_BLESSED: [crypto::Fingerprint; 1] = [[
    0xea, 0x99, 0x6e, 0x9c, 0x98, 0x30, 0xd7, 0x40,
    0xc1, 0x52, 0x7f, 0xbd, 0x51, 0xa3, 0xdd, 0x88,
    0xef, 0x26, 0x33, 0xbb, 0xfc, 0xe9, 0xa6, 0xe9,
    0x69, 0xb2, 0xd6, 0x17, 0xaf, 0x5f, 0x5b, 0xe3,
]];

const MINICPM5_BLESSED: [crypto::Fingerprint; 1] = [[
    0xcc, 0x94, 0x57, 0x52, 0xdb, 0x55, 0x5d, 0x60,
    0x94, 0x9b, 0x16, 0x98, 0x9d, 0xf4, 0xcc, 0xfe,
    0xb5, 0x2a, 0x31, 0x3d, 0x6b, 0x4b, 0x5c, 0x52,
    0x29, 0xdd, 0x78, 0x6e, 0x2e, 0x9f, 0xcf, 0x1c,
]];

/// Qwen3.5 and Qwen3.6 share arch `qwen35moe` but ship distinct chat
/// templates (two-line Jinja diff -- see `fixtures_sources.md S"Known diff"`).
///
/// All literals are SHA-256 of the raw template bytes. Each entry has a
/// committed source under `src/testdata/`, checked by the test
/// `blessed_literals_match_committed_templates`.
///
/// Dropped entry (no source file on any box when the literals moved from
/// the previous hash to SHA-256, so it cannot be re-hashed; the hashes are advisory, a
/// GGUF with this template now logs as unblessed and nothing else changes):
/// Qwen3.5 GGUF-embedded (CRLF, 7817 B, from Qwen3.5-35B-A3B-Q4_K_M.gguf).
/// Re-add with `print_gguf_embedded_template_hash` on that GGUF.
///
/// The runtime fingerprint comparison is exact; any addition must be
/// verified against the live GGUF using `print_gguf_embedded_template_hash`.
const QWEN35MOE_BLESSED: [crypto::Fingerprint; 4] = [
    // Qwen3.5-35B-A3B chat_template.jinja (HF .jinja; sha256 a4aee8af..28f715, 7756 bytes LF)
    [
        0xa4, 0xae, 0xe8, 0xaf, 0xcf, 0x2e, 0x07, 0x11,
        0x94, 0x2c, 0xf8, 0x48, 0x89, 0x9b, 0xe6, 0x60,
        0x16, 0xf8, 0xd1, 0x4a, 0x88, 0x9f, 0xf9, 0xed,
        0xe0, 0x7b, 0xca, 0x09, 0x9c, 0x28, 0xf7, 0x15,
    ],
    // Qwen3.6-35B-A3B HF chat_template.jinja (sha256 e84f32a2..574259, 7764 bytes)
    [
        0xe8, 0x4f, 0x32, 0xa2, 0x3f, 0xdd, 0xa2, 0x76,
        0x89, 0xf8, 0x68, 0xaa, 0x4a, 0x1a, 0x56, 0x21,
        0xf4, 0x11, 0x33, 0xe5, 0x1a, 0x48, 0xd7, 0xf3,
        0xef, 0xcb, 0xea, 0x28, 0x39, 0x57, 0x42, 0x59,
    ],
    // Qwen3.6-35B-A3B Unsloth pure-Q4_0 GGUF-embedded (sha256 55d49314..f9ea0c, 8057 bytes,
    // Unsloth packaging). From qwen3.6-35b-Q4_0-pure.gguf -- same Jinja logic as
    // standard Qwen3.6 with Unsloth-added comments (developer role, tool calling fixes)
    [
        0x55, 0xd4, 0x93, 0x14, 0x33, 0xfe, 0x50, 0x2b,
        0x79, 0x42, 0x26, 0xee, 0x7f, 0x4d, 0x20, 0x6a,
        0x6b, 0xdd, 0x43, 0x6a, 0xc9, 0xf8, 0x0e, 0xb7,
        0xd8, 0xeb, 0xb4, 0xc6, 0x39, 0xf9, 0xea, 0x0c,
    ],
    // MiniCPM-V-4.7-35B-A3B GGUF-embedded (tokenizer.chat_template; 7250
    // bytes, sha256 c4531cac...). Computed via `cargo run --bin
    // print_gguf_embedded_template_hash -- <MiniCPM-V-4_7-35B-A3B-Q4_K_M.gguf>`.
    // MiniCPM reuses the qwen35moe arch dispatch (S-586).
    [
        0xc4, 0x53, 0x1c, 0xac, 0xbf, 0x2a, 0x0a, 0xb6,
        0x51, 0x70, 0x43, 0x3d, 0x7a, 0x4f, 0x37, 0x1d,
        0x11, 0xb7, 0x59, 0x9c, 0xf9, 0x6c, 0x04, 0xb1,
        0x92, 0xe6, 0x37, 0x24, 0x32, 0x63, 0x6c, 0x70,
    ],
];

/// Qwen3.8-27B and the v1.1 4B AutoThink decision model (arch `qwen35`)
/// chat-template fingerprints (advisory-only, see `blessed_template_hashes`'s
/// doc comment). SHA-256 literals.
///
/// First entry: Qwen3.8-27B-Q4_K_M GGUF-embedded template (9993 B), same
/// bytes as `src/testdata/qwen38_chat_template.jinja`.
///
/// Second entry: the v1.1 4B AutoThink decision model (Q4_K_M and Q8_0 GGUFs),
/// GGUF-embedded template (7756 B, LF) -- byte-identical to the BF16 repo's
/// `chat_template.jinja` and to the Qwen3.5 upstream `.jinja`; HF-render
/// parity is covered by `render_matches_hf_golden_decision_4b`.
///
/// Third entry: the v1.1 0.8B Instant decision model (Q4_K_M and Q8_0 GGUFs),
/// GGUF-embedded template (7755 B, LF) -- byte-identical to the BF16 repo's
/// `tokenizer_config.json` `chat_template`; same Qwen3.5 template as the 4B
/// except the thinking default is inverted (non-thinking unless
/// `enable_thinking is true`). HF-render parity is covered by
/// `render_matches_hf_golden_decision_08b`.
///
/// Historically fixed a gap where `qwen35` had full tool-call support
/// wired in (`supports_tools` above) but no blessed hash, so the
/// (now-retired) runtime fingerprint gate rejected every `qwen35` template
/// and disabled tools (`tools_unsupported=hash_mismatch`, 727 decode
/// failures in the 2026-09-01 BFCL run against Qwen3.8-27B).
///
/// Single entry: GGUF-embedded `tokenizer.chat_template` fingerprint for
/// Qwen3.8-27B-Q4_K_M, sourced from the runtime gate log
/// (`compute_template_fingerprint_and_gate`, build 2026-09-01) -- same
/// hashing path the gate itself uses, so it's authoritative even without
/// an independent GGUF re-hash. The qwen35 ChatML template's tool-calling
/// surface was already verified 2026-08-29 (see the `supports_tools` qwen35
/// arm above). Re-verify with `cargo run --bin
/// print_gguf_embedded_template_hash -- <Qwen3.8-27B-Q4_K_M.gguf>` if a
/// GGUF is available.
///
/// 4th entry: Ternary-Bonsai-2.5-27B (GGUF `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf`,
/// sha256 e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431),
/// embedded template engine hash 2c33f8cd...a2f09c7487e2620a. Blessed after
/// `render_matches_hf_golden_bonsai27b` (jinja_render.rs) passed.
const QWEN35_BLESSED: [crypto::Fingerprint; 4] = [
    [
        0x12, 0x82, 0x7f, 0x24, 0xb7, 0x42, 0xea, 0x4e,
        0x80, 0xcd, 0xc1, 0x2d, 0xbc, 0xf9, 0x62, 0x22,
        0x27, 0x05, 0x6b, 0x9f, 0x79, 0x72, 0x52, 0xa3,
        0x14, 0x92, 0x63, 0xd4, 0xf9, 0xaa, 0xad, 0xce,
    ],
    [
        0xa4, 0xae, 0xe8, 0xaf, 0xcf, 0x2e, 0x07, 0x11,
        0x94, 0x2c, 0xf8, 0x48, 0x89, 0x9b, 0xe6, 0x60,
        0x16, 0xf8, 0xd1, 0x4a, 0x88, 0x9f, 0xf9, 0xed,
        0xe0, 0x7b, 0xca, 0x09, 0x9c, 0x28, 0xf7, 0x15,
    ],
    [
        0x27, 0x3d, 0x8e, 0x0e, 0x68, 0x3b, 0x88, 0x50,
        0x71, 0xfb, 0x17, 0xe0, 0x8d, 0x71, 0xe5, 0xf2,
        0xa5, 0xdd, 0xfb, 0x53, 0x09, 0x75, 0x61, 0x81,
        0x68, 0x1d, 0xe4, 0xf5, 0xa1, 0x82, 0x2d, 0x80,
    ],
    [
        0xc3, 0xcf, 0x9e, 0x34, 0xab, 0xf4, 0xf9, 0xe3,
        0x6c, 0x2d, 0x72, 0x16, 0x5a, 0xa9, 0xc1, 0x32,
        0xd3, 0xe2, 0xa7, 0x25, 0xb6, 0xc2, 0x58, 0x6a,
        0xaa, 0x3a, 0x8a, 0xf9, 0xd7, 0xa8, 0x10, 0x41,
    ],
];

/// Qwen3.8-flash-next (arch `qwen4exp`) chat-template fingerprint: same
/// template bytes as the `qwen35` entry (sha256 12827f24...). The second
/// entry is the Qwen4-35B-A3B embedded template (sha256 50383841...).
const QWEN4EXP_BLESSED: [crypto::Fingerprint; 2] = [
    [
        0x12, 0x82, 0x7f, 0x24, 0xb7, 0x42, 0xea, 0x4e,
        0x80, 0xcd, 0xc1, 0x2d, 0xbc, 0xf9, 0x62, 0x22,
        0x27, 0x05, 0x6b, 0x9f, 0x79, 0x72, 0x52, 0xa3,
        0x14, 0x92, 0x63, 0xd4, 0xf9, 0xaa, 0xad, 0xce,
    ],
    QWEN4_35B_A3B_TEMPLATE_FINGERPRINT,
];

/// Qwen4-35B-A3B (arch `qwen4exp`) chat-template fingerprint, SHA-256 of the
/// GGUF-embedded `tokenizer.chat_template` (402f3a95...c37d45ac).
pub const QWEN4_35B_A3B_TEMPLATE_FINGERPRINT: crypto::Fingerprint = [
    0x50, 0x38, 0x38, 0x41, 0xda, 0x44, 0xf2, 0x07,
    0xc2, 0x96, 0x3a, 0x78, 0x51, 0x71, 0xaf, 0x04,
    0x35, 0x76, 0xcd, 0x16, 0x0e, 0x90, 0x51, 0x40,
    0x87, 0x85, 0x37, 0xcf, 0x72, 0xdd, 0x4e, 0x78,
];

/// True when `template` is byte-identical to the Qwen4-35B-A3B chat template
/// (same fingerprint as `chat_template_hash()`).
pub fn is_qwen4_35b_a3b_template_text(template: &str) -> bool {
    crypto::fingerprint(template.as_bytes()) == QWEN4_35B_A3B_TEMPLATE_FINGERPRINT
}

/// Gemma 4 26B-A4B-it chat-template fingerprints (SHA-256). The runtime gate
/// hashes the GGUF-embedded `tokenizer.chat_template` string.
///
/// Two entries:
/// 1. Unsloth GGUF-embedded (16934 bytes, LF) -- what
///    `gemma-4-26B-A4B-it-UD-Q4_K_M.gguf` actually embeds.
/// 2. GGUF-embedded template of the tool-calling GGUF (18924 bytes) =
///    `GEMMA4_CORRECTED_TEMPLATE`.
///
/// Dropped entries (no source file on any box when the literals moved from
/// the previous hash to SHA-256; advisory only, a GGUF with such a template logs as
/// unblessed): google/gemma-4-26B-A4B-it HF `chat_template.jinja` (17466
/// bytes, LF) and the same HF Jinja with CRLF line endings (17828 bytes).
/// Re-add with `print_gguf_embedded_template_hash` on a GGUF that embeds it.
const GEMMA4_BLESSED: [crypto::Fingerprint; 2] = [
    // Unsloth gemma-4-26B-A4B-it-UD-Q4_K_M.gguf GGUF-embedded
    // (tokenizer.chat_template; 16934 bytes LF). Computed 2026-06-04.
    [
        0x94, 0x89, 0x9c, 0x0f, 0x91, 0x7d, 0x93, 0xf6,
        0xfe, 0x81, 0xc9, 0x57, 0x44, 0xd1, 0xe8, 0xdd,
        0xab, 0x2d, 0x21, 0xd3, 0x92, 0x28, 0xd2, 0xe4,
        0xae, 0xc1, 0xfb, 0x2a, 0x25, 0xbf, 0xf4, 0x13,
    ],
    // GGUF-embedded template served for tool calling (18924 bytes).
    [
        0x84, 0x5f, 0x1e, 0xe4, 0x8e, 0x39, 0xfc, 0x94,
        0x2f, 0xe1, 0x90, 0xda, 0x9d, 0xf6, 0xa1, 0xc5,
        0xdb, 0x22, 0x9e, 0x17, 0xa9, 0x6e, 0xa0, 0x89,
        0x66, 0xad, 0x1c, 0x92, 0x74, 0xe7, 0x3d, 0x1b,
    ],
];

/// The corrected gemma4 chat template (18924 bytes, `GEMMA4_BLESSED` entry 2): HF
/// `apply_chat_template` parity on the `hf_apply_goldens.json` cases, plus the
/// `<|channel>thought\n` tail after a tool result with thinking on.
pub const GEMMA4_CORRECTED_TEMPLATE: &str = include_str!("testdata/gemma4_26b_chat_template.jinja");

/// Template the tokenizer renders in place of a GGUF-embedded one, keyed by the
/// embedded template's fingerprint. The unsloth
/// `gemma-4-26B-A4B-it-UD-Q4_K_M.gguf` embeds the 16934-byte template
/// (`GEMMA4_BLESSED` entry 1, 94899c0f...), which leaves a content-less tool-call model
/// turn unclosed before a later user turn (HF closes it with `<turn|>\n`) and renders no
/// thought tail after a tool result; for it the server renders
/// [`GEMMA4_CORRECTED_TEMPLATE`]. The `inkling2_loop` arm: the upstream HF template (= the
/// GGUF-embedded one, `INKLING2_BLESSED[0]`, 53a9035f...) has no `add_generation_prompt` tail;
/// the server renders [`INKLING2_SERVED_TEMPLATE`], which adds `<|message_model|>` as an
/// engine-side generation opener. Every other template is rendered as embedded.
pub fn served_template_override(arch: &str, fingerprint: &crypto::Fingerprint) -> Option<&'static str> {
    match arch {
        "gemma4" if fingerprint == &GEMMA4_BLESSED[0] => Some(GEMMA4_CORRECTED_TEMPLATE),
        "inkling2_loop" if fingerprint == &INKLING2_BLESSED[0] => Some(INKLING2_SERVED_TEMPLATE),
        _ => None,
    }
}

/// SHA-256 of the Inkling-2-Mini GGUF-embedded chat template (6868 bytes; the Q8_0 draft embeds
/// the same text), gguf-analysis.md:181-182.
pub const INKLING2_BLESSED: [crypto::Fingerprint; 1] = [[
    0x53, 0xa9, 0x03, 0x5f, 0x32, 0x55, 0x94, 0x57,
    0x04, 0xb5, 0x85, 0x76, 0x57, 0xcf, 0xb0, 0x0c,
    0x11, 0x65, 0x09, 0x0c, 0x06, 0x41, 0xc4, 0xf7,
    0x82, 0xa0, 0xcb, 0xf2, 0x68, 0xcc, 0x16, 0xdc,
]];

/// The embedded Inkling-2-Mini chat template plus the engine's `<|message_model|>` generation tail.
pub const INKLING2_SERVED_TEMPLATE: &str = include_str!("testdata/inkling2_mini_chat_template.jinja");

#[cfg(test)]
mod tests {
    // `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: this file's tests are framework-level and have
    // no workload coupling -- `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption. (Stage 2 audit: 2026-04-29)

    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn qwen4_template_text_identity() {
        const FLASH_NEXT: &str = include_str!("testdata/qwen38_chat_template.jinja");
        const QWEN4: &str = include_str!("testdata/qwen4_35b_a3b_chat_template.jinja");
        assert!(is_qwen4_35b_a3b_template_text(QWEN4));
        assert!(!is_qwen4_35b_a3b_template_text(FLASH_NEXT));
        assert!(!is_qwen4_35b_a3b_template_text(""));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gemma4_thinking_gate_true_default_false() {
        assert!(supports_thinking("gemma4"));
        assert!(!supports_thinking("llama"));
        assert!(thinking_default_when_unset("qwen35moe"));
        assert!(thinking_default_when_unset("qwen35"));
        assert!(!thinking_default_when_unset("llama"));
        assert!(!thinking_default_when_unset("gemma4"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn thinking_off_only_table() {
        assert!(thinking_off_only(MINICPM5_DENSE));
        for arch in ["llama", "minicpm5", "qwen35moe", "qwen35", "qwen4exp", "gemma4", ""] {
            assert!(!thinking_off_only(arch), "arch={arch}");
        }
        // Off-only and thinking-capable are disjoint.
        assert!(!supports_thinking(MINICPM5_DENSE));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn engine_splits_reasoning_table() {
        assert!(engine_splits_reasoning("qwen35moe"));
        assert!(engine_splits_reasoning("qwen35"));
        assert!(engine_splits_reasoning("minicpm5"));
        assert!(!engine_splits_reasoning("gemma4"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn minicpm5_reasoning_split_partition() {
        use crate::chat_template::split_think;
        assert!(supports_thinking("minicpm5") && supports_tools("minicpm5") && supports_logprobs("minicpm5"));
        assert!(!thinking_default_when_unset("minicpm5"));
        assert_eq!(blessed_template_hashes("minicpm5").len(), 1);
        assert!(
            !supports_thinking(MINICPM5_DENSE) && supports_tools(MINICPM5_DENSE) && supports_logprobs(MINICPM5_DENSE)
        );
        assert!(!thinking_default_when_unset(MINICPM5_DENSE));
        assert_eq!(blessed_template_hashes(MINICPM5_DENSE).len(), 1);
        // The split is textual: dropping the markers and newlines they carry,
        // reasoning + content is exactly the raw output (a partition).
        let strip = |t: &str| t.replace("<think>", "").replace("</think>", "").replace('\n', "");
        let raws = [
            "<think>\nplan A\n</think>\n\nanswer",          // enable_thinking=true
            "\n\nanswer",                                    // enable_thinking=false (prefilled empty think)
            "answer",                                          // omitted, model skips thinking
            "plan B\n</think>\n\nanswer",                   // omitted, model closes a think
            "<think>\nnever closed, still reasoning",         // unterminated
        ];
        for raw in raws {
            let (reasoning, content) = split_think(raw);
            assert_eq!(strip(&format!("{reasoning}{content}")), strip(raw), "raw={raw:?}");
        }
        let (r, c) = split_think("<think>\nnever closed");
        assert!(r.is_empty() && c == "<think>\nnever closed");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn family_key_cells() {
        assert_eq!(family_key("llama", Some("minicpm5")), MINICPM5_DENSE);
        assert_eq!(family_key("llama", Some("llama-bpe")), "llama");
        assert_eq!(family_key("llama", None), "llama");
        assert_eq!(family_key("minicpm5", Some("minicpm5")), "minicpm5");
        assert_eq!(family_key("qwen35", None), "qwen35");
        // Negative control: a bare llama GGUF gets no MiniCPM5 rules.
        assert!(!supports_tools("llama") && !supports_thinking("llama") && !supports_logprobs("llama"));
        assert!(blessed_template_hashes("llama").is_empty());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn supported_arches_table() {
        for a in ["qwen35", "qwen35moe", "gemma4", "minicpm5", "llama", "inkling2_loop", "muse-glimmer"] {
            assert!(is_supported_arch(a), "{a}");
        }
        for a in ["clip", ""] {
            assert!(!is_supported_arch(a), "{a:?}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn inkling2_arch_row_supported() {
        assert!(is_supported_arch("inkling2_loop"));
        assert_eq!(family_key("inkling2_loop", Some("inkling2")), "inkling2_loop");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn inkling2_loop_engine_splits_reasoning_false() {
        assert!(supports_thinking("inkling2_loop"));
        assert!(!engine_splits_reasoning("inkling2_loop"));
        // Default ON when unset (template default effort 0.9).
        assert!(thinking_default_when_unset("inkling2_loop"));
        // Negative control: a qwen arch is still split by the engine.
        assert!(engine_splits_reasoning("qwen35"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn llama_arm_flags_and_hash() {
        assert!(!supports_thinking(MINICPM5_DENSE));
        assert!(supports_tools(MINICPM5_DENSE));
        assert!(supports_logprobs(MINICPM5_DENSE));
        assert_eq!(default_prefill_chunk_size("llama"), 512);
        let hashes = blessed_template_hashes(MINICPM5_DENSE);
        assert_eq!(hashes.len(), 1);
        let hex: String = hashes[0].iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(
            hex,
            "cc945752db555d60949b16989df4ccfeb52a313d6b4b5c5229dd786e2e9fcf1c"
        );
        // Negative control: other arches do not inherit the llama hash.
        assert!(!blessed_template_hashes("qwen35").contains(&hashes[0]));
        assert!(blessed_template_hashes("clip").is_empty());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn default_prefill_chunk_size_per_arch() {
        // Gemma 4 → 2048 (its FA + SWA hybrid layers run heavier per-token
        // matmul than Qwen, so larger chunks amortize per-chunk paged-SDP
        // overhead more efficiently). qwen35moe → 4096 (PR #609 TTFT
        // optimization; buffer-reuse overlay keeps scratch in UMA budget).
        // qwen35 (Qwen3.8-27B dense) → 4096, registered to match qwen35moe
        // (previously fell through to the 512 default unregistered).
        // All other archs → 512 (workspace default).
        assert_eq!(default_prefill_chunk_size("gemma4"), 2048);
        assert_eq!(default_prefill_chunk_size("qwen35moe"), 4096);
        assert_eq!(default_prefill_chunk_size("qwen35"), 4096);
        assert_eq!(default_prefill_chunk_size("minicpm5"), 2048);
        assert_eq!(default_prefill_chunk_size("unknown"), 512);
        assert_eq!(default_prefill_chunk_size(""), 512);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn qwen35_has_blessed_hash_and_full_tool_support() {
        // Regression guard for the 2026-09-01 BFCL Qwen3.8-27B
        // `tools_unsupported=hash_mismatch` bug: qwen35 had tool support
        // wired up but no blessed template hash, so the (now-retired,
        // #1402 D4) runtime fingerprint gate rejected the template and
        // disabled tools. `blessed_template_hashes` is advisory-only now
        // (see its doc comment), so this only re-asserts the advisory
        // entry + `supports_tools` capability flag still hold.
        // Qwen3.8-27B (GGUF-embedded template).
        const QWEN38_27B_HASH: crate::crypto::Fingerprint = [
            0x12, 0x82, 0x7f, 0x24, 0xb7, 0x42, 0xea, 0x4e,
            0x80, 0xcd, 0xc1, 0x2d, 0xbc, 0xf9, 0x62, 0x22,
            0x27, 0x05, 0x6b, 0x9f, 0x79, 0x72, 0x52, 0xa3,
            0x14, 0x92, 0x63, 0xd4, 0xf9, 0xaa, 0xad, 0xce,
        ];
        // The v1.1 4B AutoThink decision model (GGUF-embedded template).
        const DECISION_4B_HASH: crate::crypto::Fingerprint = [
            0xa4, 0xae, 0xe8, 0xaf, 0xcf, 0x2e, 0x07, 0x11,
            0x94, 0x2c, 0xf8, 0x48, 0x89, 0x9b, 0xe6, 0x60,
            0x16, 0xf8, 0xd1, 0x4a, 0x88, 0x9f, 0xf9, 0xed,
            0xe0, 0x7b, 0xca, 0x09, 0x9c, 0x28, 0xf7, 0x15,
        ];
        // The v1.1 0.8B Instant decision model (GGUF-embedded template).
        const DECISION_08B_HASH: crate::crypto::Fingerprint = [
            0x27, 0x3d, 0x8e, 0x0e, 0x68, 0x3b, 0x88, 0x50,
            0x71, 0xfb, 0x17, 0xe0, 0x8d, 0x71, 0xe5, 0xf2,
            0xa5, 0xdd, 0xfb, 0x53, 0x09, 0x75, 0x61, 0x81,
            0x68, 0x1d, 0xe4, 0xf5, 0xa1, 0x82, 0x2d, 0x80,
        ];
        let hashes = blessed_template_hashes("qwen35");
        assert!(!hashes.is_empty());
        assert!(hashes.contains(&QWEN38_27B_HASH));
        assert!(hashes.contains(&DECISION_4B_HASH));
        assert!(hashes.contains(&DECISION_08B_HASH));

        assert!(supports_tools("qwen35"));
    }


    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gemma4_blessed_includes_served_template() {
        const SERVED: crypto::Fingerprint = [
            0x84, 0x5f, 0x1e, 0xe4, 0x8e, 0x39, 0xfc, 0x94,
            0x2f, 0xe1, 0x90, 0xda, 0x9d, 0xf6, 0xa1, 0xc5,
            0xdb, 0x22, 0x9e, 0x17, 0xa9, 0x6e, 0xa0, 0x89,
            0x66, 0xad, 0x1c, 0x92, 0x74, 0xe7, 0x3d, 0x1b,
        ];
        let hashes = blessed_template_hashes("gemma4");
        assert_eq!(hashes.len(), 2);
        assert!(hashes.contains(&SERVED));
    }

    /// V24: the corrected template the server renders is the blessed "served" entry (so the
    /// testdata copy and the hash cannot drift), and it replaces only the unsloth embed.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gemma4_served_template_override() {
        let corrected = crypto::fingerprint(GEMMA4_CORRECTED_TEMPLATE.as_bytes());
        let hex: String = corrected.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(GEMMA4_CORRECTED_TEMPLATE.len(), 18924);
        assert_eq!(corrected, GEMMA4_BLESSED[1], "corrected template sha256 {hex}");
        assert_eq!(served_template_override("gemma4", &GEMMA4_BLESSED[0]), Some(GEMMA4_CORRECTED_TEMPLATE));
        for h in &GEMMA4_BLESSED[1..] {
            assert_eq!(served_template_override("gemma4", h), None);
        }
        assert_eq!(served_template_override("qwen35moe", &GEMMA4_BLESSED[0]), None);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn inkling2_served_template_override() {
        assert_eq!(
            served_template_override("inkling2_loop", &INKLING2_BLESSED[0]),
            Some(INKLING2_SERVED_TEMPLATE)
        );
        // None controls: another fingerprint, another arch with that fingerprint, gemma4 unchanged.
        assert_eq!(served_template_override("inkling2_loop", &GEMMA4_BLESSED[0]), None);
        assert_eq!(served_template_override("gemma4", &INKLING2_BLESSED[0]), None);
        assert_eq!(served_template_override("qwen35moe", &INKLING2_BLESSED[0]), None);
        assert_eq!(served_template_override("gemma4", &GEMMA4_BLESSED[0]), Some(GEMMA4_CORRECTED_TEMPLATE));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn inkling2_served_prompt_ends_with_message_model() {
        use crate::jinja_render::{build_environment, render};
        use crate::tokenizer::ChatMessage;
        let msgs = [ChatMessage::user("q")];
        let env = build_environment(INKLING2_SERVED_TEMPLATE).unwrap();
        let with_tail = render(&env, &msgs, &[], true, None).unwrap();
        assert!(with_tail.ends_with("<|message_model|>"), "tail: {with_tail:?}");
        let without = render(&env, &msgs, &[], false, None).unwrap();
        assert!(!without.ends_with("<|message_model|>"), "no-prompt tail: {without:?}");
        // Mutation control: the tail is what the served template adds; stripping it from the
        // template text removes it from the rendered prompt.
        let stripped = INKLING2_SERVED_TEMPLATE.replace("<|message_model|>", "");
        let env2 = build_environment(&stripped).unwrap();
        let no_tail = render(&env2, &msgs, &[], true, None).unwrap();
        assert!(!no_tail.ends_with("<|message_model|>"), "mutated tail: {no_tail:?}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn supports_tools_gemma4() {
        assert!(supports_tools("gemma4"));
        assert!(!supports_tools("llama"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn supports_vision_inkling2() {
        assert!(supports_vision("inkling2_loop"));
        assert!(supports_vision("qwen35moe"));
        assert!(supports_vision("qwen35"));
        assert!(supports_vision("qwen4exp"));
        assert!(!supports_vision("gemma4"));
    }

    mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
}

#[cfg(test)]
mod cov_tests {
    use super::*;

    // Oracle: DEGRADED_TABLE is empty by construction ("No arch degrades on this branch").
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp26_degraded_capabilities_empty_for_qwen_archs() {
        assert!(degraded_capabilities("qwen35moe").is_empty());
        assert!(degraded_capabilities("qwen35").is_empty());
        assert!(degraded_capabilities("unknown-arch").is_empty());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn qwen4exp_flash_next_no_vision() {
        // The arch string `qwen4exp` is shared by Qwen4-35B-A3B and Flash Next, so the
        // string-level gate is true; Flash Next is rejected at engine admission
        // (`ModelConfig::supports_vision`, Qwen4Exp arm false). Other arches stay false.
        assert!(supports_vision("qwen4exp"));
        assert!(!supports_vision("gemma4"));
        assert!(!supports_vision("llama"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn qwen4exp_blessed_hash_and_capabilities() {
        // sha256 12827f24...: same template bytes as the qwen35 entry.
        const QWEN4EXP_HASH: crypto::Fingerprint = [
            0x12, 0x82, 0x7f, 0x24, 0xb7, 0x42, 0xea, 0x4e,
            0x80, 0xcd, 0xc1, 0x2d, 0xbc, 0xf9, 0x62, 0x22,
            0x27, 0x05, 0x6b, 0x9f, 0x79, 0x72, 0x52, 0xa3,
            0x14, 0x92, 0x63, 0xd4, 0xf9, 0xaa, 0xad, 0xce,
        ];
        let hashes = blessed_template_hashes("qwen4exp");
        assert_eq!(hashes.len(), 2);
        assert!(hashes.contains(&QWEN4EXP_HASH));
        assert!(hashes.contains(&QWEN4_35B_A3B_TEMPLATE_FINGERPRINT));
        assert!(supports_tools("qwen4exp"));
        assert!(supports_thinking("qwen4exp"));
        assert!(thinking_default_when_unset("qwen4exp"));
        assert!(supports_logprobs("qwen4exp"));
        assert!(supports_vision("qwen4exp"));
        assert_eq!(default_prefill_chunk_size("qwen4exp"), 4096);
    }
}
