// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Qwen4-35B-A3B template only (plan.md §40): per-segment prompt encode; separate from
//! handle_open so Flash Next is not touched.

use crate::tokenize_reuse::{ReuseOutcome, ReuseSource, TokenizeTrace};
use laiath_cache::cache::ReqId;
use laiath_model::tokenizer::{ChatMessage, Tokenizer};

/// Encode a rendered Qwen4-35B-A3B chat prompt per segment. Returns the prompt ids, the
/// tokenize trace and `Some(no_gen_len)` on the segment path (`None` on the fallback path,
/// where today's whole-string encode ran). Never panics.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn encode_prompt(
    tokenizer: &Tokenizer,
    rendered: &str,
    core_messages: &[ChatMessage],
    thinking_opt: Option<bool>,
    tools_refs: &[&str],
    effort_opt: Option<&str>,
    extras: &abi_stable::std_types::RVec<laiath_engine_abi::RKv>,
    req_id: ReqId,
) -> (Vec<u32>, TokenizeTrace, Option<usize>) {
    let t0 = std::time::Instant::now();
    let res = tokenizer.encode_qwen4moe_segments(
        rendered, core_messages, true, thinking_opt, tools_refs, effort_opt);
    let us = t0.elapsed().as_micros() as u64;
    match res {
        Ok(s) => {
            let outcome = ReuseOutcome {
                ids: s.ids,
                reused_tokens: 0,
                source: ReuseSource::Off,
                tokenize_us: us,
            };
            let trace = TokenizeTrace::from_outcome(&outcome);
            tracing::info!(event = "qwen4moe_segment_encode", req_id = req_id, ids = outcome.ids.len(), no_gen = s.no_gen_len, us = us);
            (outcome.ids, trace, Some(s.no_gen_len))
        }
        Err(reason) => {
            tracing::warn!(event = "qwen4moe_segment_encode_fallback", req_id = req_id, reason = %reason);
            let reuse_keys = crate::tokenize_reuse::ReuseKeys::from_extras(extras);
            let outcome = crate::tokenize_reuse::encode_rendered(tokenizer, rendered, &reuse_keys);
            let trace = TokenizeTrace::from_outcome(&outcome);
            (outcome.ids, trace, None)
        }
    }
}
