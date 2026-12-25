// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Request-level capability gate (plan C-8, L2-1).
//!
//! `CapId` mirrors the ids of `docs/architecture/capability-graph.json`.
//! `require_capability` is general: it asks a `CapabilityQuery` and never
//! matches on an arch name; adding an arch changes only the string-keyed
//! helpers in `laiath_model::arches`.

use crate::error::ApiError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CapId {
    ArDecode,
    Thinking,
    ToolCalling,
    Logprobs,
    Streaming,
    CompletionsApi,
    MtpSpec,
    RadixCache,
    BatchedDecode,
    MaxConcurrency,
    LongContext,
    TurboquantKv,
    Vision,
}

impl CapId {
    /// One entry per graph id, in graph order.
    pub const ALL: [CapId; 13] = [
        CapId::ArDecode,
        CapId::Thinking,
        CapId::ToolCalling,
        CapId::Logprobs,
        CapId::Streaming,
        CapId::CompletionsApi,
        CapId::MtpSpec,
        CapId::RadixCache,
        CapId::BatchedDecode,
        CapId::MaxConcurrency,
        CapId::LongContext,
        CapId::TurboquantKv,
        CapId::Vision,
    ];

    /// Request-level opt-in capabilities (rows marked `gate` in
    /// `docs/architecture/capability-gates.md`).
    pub const GATED: [CapId; 4] = [
        CapId::Thinking,
        CapId::ToolCalling,
        CapId::Logprobs,
        CapId::Vision,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            CapId::ArDecode => "ar_decode",
            CapId::Thinking => "thinking",
            CapId::ToolCalling => "tool_calling",
            CapId::Logprobs => "logprobs",
            CapId::Streaming => "streaming",
            CapId::CompletionsApi => "completions_api",
            CapId::MtpSpec => "mtp_spec",
            CapId::RadixCache => "radix_cache",
            CapId::BatchedDecode => "batched_decode",
            CapId::MaxConcurrency => "max_concurrency",
            CapId::LongContext => "long_context",
            CapId::TurboquantKv => "turboquant_kv",
            CapId::Vision => "vision",
        }
    }

    pub fn from_id(id: &str) -> Option<CapId> {
        CapId::ALL.iter().copied().find(|c| c.as_str() == id)
    }
}

/// Answers whether the served model supports a capability.
pub trait CapabilityQuery {
    fn supports(&self, id: CapId) -> bool;
    /// Model label used in the error message.
    fn model(&self) -> &str;
}

/// Production query: string-keyed `laiath_model::arches` helpers.
pub struct ArchCaps<'a>(pub &'a str);

impl CapabilityQuery for ArchCaps<'_> {
    fn supports(&self, id: CapId) -> bool {
        use laiath_model::arches;
        match id {
            CapId::ToolCalling => arches::supports_tools(self.0),
            CapId::Thinking => arches::supports_thinking(self.0),
            CapId::Logprobs => arches::supports_logprobs(self.0),
            CapId::Vision => arches::supports_vision(self.0),
            // Not request-level gated: always answered supported.
            _ => true,
        }
    }
    fn model(&self) -> &str {
        self.0
    }
}

/// Engine id of laiath-npu-engine (`[engines.npu]` in `laiath/engines.npu.toml`).
pub const NPU_ENGINE_ID: &str = "npu";

/// Arch key of the qwen4exp GGUF served by laiath-npu-engine. Listed in no
/// `laiath_model::arches` table, so every gated capability answers false.
pub const QWEN4EXP_NPU_KEY: &str = "qwen4exp@npu";

/// Arch key the API gates on for the loaded engine. The GGUF arch `qwen4exp`
/// names two models: Qwen3.8-Flash-Next on the GPU engine (tools / thinking /
/// logprobs on) and the base qwen4-4b-dsl with a pass-through template on the
/// NPU engine (none of them). On `--engine npu` it maps to [`QWEN4EXP_NPU_KEY`];
/// every other (family, engine) pair keeps the family key.
pub fn engine_arch_key(family: &str, engine_id: Option<&str>) -> String {
    if family == "qwen4exp" && engine_id == Some(NPU_ENGINE_ID) {
        QWEN4EXP_NPU_KEY.to_string()
    } else {
        family.to_string()
    }
}

pub fn require_capability(caps: &dyn CapabilityQuery, id: CapId) -> Result<(), ApiError> {
    if caps.supports(id) {
        Ok(())
    } else {
        Err(ApiError::CapabilityUnsupported {
            cap: id.as_str(),
            model: caps.model().to_string(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    use std::path::PathBuf;

    struct Fake {
        yes: bool,
    }
    impl CapabilityQuery for Fake {
        fn supports(&self, _id: CapId) -> bool {
            self.yes
        }
        fn model(&self) -> &str {
            "fake-model"
        }
    }

    fn docs_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../docs")
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn capability_gate_keyed_on_graph() {
        for id in CapId::ALL {
            assert!(require_capability(&Fake { yes: true }, id).is_ok());
            let err = require_capability(&Fake { yes: false }, id).unwrap_err();
            assert_eq!(err.code(), "capability_unsupported_for_model");
            assert_eq!(err.status_code(), 400);
            let msg = err.to_string();
            assert!(msg.contains("fake-model") && msg.contains(id.as_str()), "{msg}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn capability_ids_match_graph() {
        let p = docs_dir().join("architecture/capability-graph.json");
        let v: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&p).expect("graph json")).unwrap();
        let graph: BTreeSet<String> = v["nodes"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|n| n["api_gated"].as_bool().unwrap_or(true))
            .map(|n| n["id"].as_str().unwrap().to_string())
            .collect();
        let rust: BTreeSet<String> = CapId::ALL.iter().map(|c| c.as_str().to_string()).collect();
        assert_eq!(rust, graph);
        assert_eq!(CapId::ALL.len(), graph.len());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn capability_gate_negative_all() {
        for id in CapId::GATED {
            let err = require_capability(&Fake { yes: false }, id).unwrap_err();
            assert_eq!(err.code(), "capability_unsupported_for_model");
            assert!(require_capability(&Fake { yes: true }, id).is_ok());
        }
        // Production helpers answer unsupported / supported for known archs.
        assert!(require_capability(&ArchCaps("gemma4"), CapId::ToolCalling).is_ok());
        assert!(require_capability(&ArchCaps("qwen35moe"), CapId::ToolCalling).is_ok());
        assert!(require_capability(&ArchCaps("llama"), CapId::Thinking).is_err());
        assert!(require_capability(&ArchCaps("synthetic_arch_x"), CapId::Thinking).is_err());
        assert!(require_capability(&ArchCaps("synthetic_arch_x"), CapId::Logprobs).is_err());
        assert!(require_capability(&ArchCaps("synthetic_arch_x"), CapId::Vision).is_err());
        assert!(require_capability(&ArchCaps("qwen35moe"), CapId::Logprobs).is_ok());
        assert!(require_capability(&ArchCaps("gemma4"), CapId::Vision).is_err());
        assert!(require_capability(&ArchCaps("qwen35"), CapId::Vision).is_ok());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn qwen4exp_gate_is_per_engine() {
        let gated = [CapId::ToolCalling, CapId::Thinking, CapId::Logprobs, CapId::Vision];
        // NPU engine (qwen4-4b-dsl, pass-through template): every gated capability refused.
        let npu = engine_arch_key("qwen4exp", Some(NPU_ENGINE_ID));
        assert_eq!(npu, QWEN4EXP_NPU_KEY);
        for id in gated {
            assert!(require_capability(&ArchCaps(&npu), id).is_err(), "{id:?} on npu");
        }
        // GPU engine: tools / thinking / logprobs / vision all admitted at the API gate
        // (Qwen4-35B-A3B has vision; the shared arch string's Flash Next variant is
        // rejected at engine admission, not here).
        for eng in [Some("laiath"), None] {
            let gpu = engine_arch_key("qwen4exp", eng);
            assert_eq!(gpu, "qwen4exp");
            for id in gated {
                assert!(require_capability(&ArchCaps(&gpu), id).is_ok(), "{id:?} on {eng:?}");
            }
        }
        // Other families keep their key on any engine.
        assert_eq!(engine_arch_key("qwen35", Some(NPU_ENGINE_ID)), "qwen35");
        assert_eq!(engine_arch_key("gemma4", Some("laiath")), "gemma4");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gemma4_tool_calling_supported() {
        assert!(require_capability(&ArchCaps("gemma4"), CapId::ToolCalling).is_ok());
        // Thinking is admitted (R16); vision stays refused for gemma4.
        assert!(require_capability(&ArchCaps("gemma4"), CapId::Thinking).is_ok());
        assert!(require_capability(&ArchCaps("gemma4"), CapId::Vision).is_err());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gemma4_thinking_supported() {
        assert!(require_capability(&ArchCaps("gemma4"), CapId::Thinking).is_ok());
        assert!(require_capability(&ArchCaps("llama"), CapId::Thinking).is_err());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn capability_gate_inventory_matches() {
        let p = docs_dir().join("architecture/capability-gates.md");
        let text = std::fs::read_to_string(&p).expect("gates md");
        let mut gated: BTreeSet<String> = BTreeSet::new();
        let mut ids = BTreeSet::new();
        for line in text.lines() {
            let cols: Vec<&str> = line.split('|').map(|c| c.trim()).collect();
            if cols.len() < 3 || !cols[1].starts_with('`') || !cols[1].ends_with('`') {
                continue;
            }
            let id = cols[1].trim_matches('`').to_string();
            ids.insert(id.clone());
            if cols[2] == "gate" {
                gated.insert(id);
            }
        }
        let all: BTreeSet<String> = CapId::ALL.iter().map(|c| c.as_str().to_string()).collect();
        assert_eq!(ids, all, "inventory must have one row per capability id");
        let rust: BTreeSet<String> = CapId::GATED.iter().map(|c| c.as_str().to_string()).collect();
        assert_eq!(gated, rust);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn capability_gate_sites_use_require() {
        let openai = include_str!("openai/handler.rs");
        let anthropic = include_str!("anthropic/handler.rs");
        let responses = include_str!("responses/handler.rs");
        for (name, src) in [("openai", openai), ("anthropic", anthropic), ("responses", responses)] {
            for id in ["ToolCalling", "Thinking"] {
                let needle = format!("require_capability(&ArchCaps(&engine.arch), CapId::{id})");
                assert!(src.contains(&needle), "{name} handler lacks {needle}");
            }
        }
        for id in ["Logprobs", "Vision"] {
            let needle = format!("require_capability(&ArchCaps(&engine.arch), CapId::{id})");
            assert!(openai.contains(&needle), "openai handler lacks {needle}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn capability_gate_consistent_with_rows() {
        // (arch, id, state) fixture rows plus any docs/models/*/capabilities.json.
        let mut rows: Vec<(String, String, String)> = vec![
            ("gemma4".into(), "tool_calling".into(), "include".into()),
            ("gemma4".into(), "vision".into(), "excluded".into()),
            ("synthetic_arch_x".into(), "logprobs".into(), "excluded".into()),
        ];
        if let Ok(rd) = std::fs::read_dir(docs_dir().join("models")) {
            for ent in rd.flatten() {
                let f = ent.path().join("capabilities.json");
                let Ok(s) = std::fs::read_to_string(&f) else { continue };
                let v: serde_json::Value = serde_json::from_str(&s).unwrap();
                let arch = v["arch"].as_str().unwrap_or_default().to_string();
                let list = v["capabilities"].as_array().or(v["rows"].as_array());
                for r in list.into_iter().flatten() {
                    rows.push((
                        arch.clone(),
                        r["id"].as_str().unwrap_or_default().into(),
                        r["state"].as_str().unwrap_or_default().into(),
                    ));
                }
            }
        }
        for (arch, id, state) in rows {
            let Some(cap) = CapId::from_id(&id) else { continue };
            if state == "excluded" && CapId::GATED.contains(&cap) {
                assert!(
                    require_capability(&ArchCaps(&arch), cap).is_err(),
                    "arch {arch} excluded {id} but helper says supported"
                );
            }
            if state == "include" && CapId::GATED.contains(&cap) {
                assert!(
                    require_capability(&ArchCaps(&arch), cap).is_ok(),
                    "arch {arch} includes {id} but helper says unsupported"
                );
            }
        }
    }
}
