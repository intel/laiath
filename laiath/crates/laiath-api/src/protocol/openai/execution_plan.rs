// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! `execution_plan` request carrier: pure parse / resolve logic (no response report).
//!
//! Wire values are exactly the spec's and matched case-sensitively:
//! `evict_policy` in {`LRU`, `uniform`}, `topology` in {`single_agent`,
//! `multi_agent`}, `agent_type` in {`main_agent`, `subagent_leader`,
//! `subagent_follower`, `subagent_independent`}. The backend names `RECENT` /
//! `UNIFORM_PREFIX` are never accepted on the wire; they appear only in the
//! engine-extras transport pairs. No engine / abi imports (usable without sycl).

use std::collections::HashMap;

use serde::{Deserialize, Deserializer};
use serde_json::{Map, Value};

/// Extras keys only a parsed plan may produce; a client's raw copies are stripped.
pub const PLAN_EXTRAS_KEYS: [&str; 11] = [
    "engine.evict_policy",
    "engine.evict_policy_src",
    "engine.agent_type",
    "engine.topology",
    "engine.plan_id",
    "engine.hint_tier",
    "engine.hint_scope",
    "engine.lineage_session_id",
    "engine.lineage_request_id",
    "engine.cpw_session_id",
    "engine.cpw_request_id",
];

/// Every spec action is accepted; prefetch/share/bypass add no effect beyond
/// `priority` (the tier), `evict` forces tier 0.
const HINT_ACTIONS: [&str; 6] = ["prefetch", "retain", "pin", "share", "evict", "bypass"];
const HINT_SCOPES: [&str; 2] = ["GLOBAL", "SESSION"];

const EVICT_POLICIES: [&str; 2] = ["LRU", "uniform"];
const TOPOLOGIES: [&str; 2] = ["single_agent", "multi_agent"];
const AGENT_TYPES: [&str; 4] = [
    "main_agent",
    "subagent_leader",
    "subagent_follower",
    "subagent_independent",
];

#[derive(Debug, Clone, Default, PartialEq)]
pub struct ResolvedPlan {
    pub topology: Option<String>,
    pub agent_type: Option<String>,
    pub evict_policy: Option<String>,
    /// (`RECENT`|`UNIFORM_PREFIX`, `evict_policy`|`topology`)
    pub policy: Option<(&'static str, &'static str)>,
    /// (field e.g. `workload.evict_policy`, offending value) for unrecognised
    /// `evict_policy` / `topology` values (surfaced as warnings).
    pub ignored: Vec<(String, String)>,
    /// `execution_plan.plan_id`; set only together with `hint`.
    pub plan_id: Option<String>,
    /// (tier 0..=3, `GLOBAL`|`SESSION`) of the last valid `kv_prefix` hint.
    pub hint: Option<(u8, &'static str)>,
    /// `lineage.session_id` / `lineage.request_id` (non-empty strings only).
    pub lineage_session_id: Option<String>,
    pub lineage_request_id: Option<String>,
    /// `workload.common_prefix_with.session_id` / `.request_id` (non-empty strings only).
    /// `common_prefix_length` is deliberately not carried.
    pub cpw_session_id: Option<String>,
    pub cpw_request_id: Option<String>,
}

/// Non-empty string field of an optional object; anything else -> None.
fn nonempty_str(o: Option<&Value>, key: &str) -> Option<String> {
    match o?.get(key) {
        Some(Value::String(s)) if !s.is_empty() => Some(s.clone()),
        _ => None,
    }
}

/// Parse one hint object; `Ok(None)` = ignored object_class, `Err` = invalid (reason).
fn parse_hint(h: &Value) -> Result<Option<(u8, &'static str)>, String> {
    let o = h.as_object().ok_or("hint must be an object")?;
    match o.get("object_class") {
        None | Some(Value::Null) => {}
        Some(Value::String(s)) if s == "kv_prefix" => {}
        Some(Value::String(s)) => {
            tracing::warn!(event = "placement_hint_object_class_ignored", object_class = %s);
            return Ok(None);
        }
        Some(_) => return Err("object_class must be a string".to_string()),
    }
    let action = match o.get("action") {
        None | Some(Value::Null) => "retain",
        Some(Value::String(s)) => HINT_ACTIONS
            .iter()
            .copied()
            .find(|a| *a == s.as_str())
            .ok_or_else(|| format!("unsupported action {s}"))?,
        Some(_) => return Err("action must be a string".to_string()),
    };
    let prio = match o.get("priority") {
        None | Some(Value::Null) => 1,
        Some(p) => match p.as_u64() {
            Some(n) if n <= 3 => n as u8,
            _ => return Err(format!("priority {p} out of range 0..3")),
        },
    };
    let scope = match o.get("share_scope") {
        None | Some(Value::Null) => HINT_SCOPES[0],
        Some(Value::String(s)) => HINT_SCOPES
            .iter()
            .copied()
            .find(|a| *a == s.as_str())
            .ok_or_else(|| format!("unsupported share_scope {s}"))?,
        Some(_) => return Err("share_scope must be a string".to_string()),
    };
    if let Some(t) = o.get("ttl_ms") {
        tracing::debug!(event = "placement_hint_ttl_ignored", ttl_ms = %t);
    }
    Ok(Some((if action == "evict" { 0 } else { prio }, scope)))
}

/// Read an optional string field: absent/null -> None, string -> Some, else Err.
fn opt_str(obj: &Map<String, Value>, key: &str, label: &str) -> Result<Option<String>, String> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(_) => Err(format!("{label} must be a string")),
    }
}

/// Validate against the exact value set; unrecognised -> recorded in `ignored`.
fn checked(
    plan: &mut ResolvedPlan,
    field: &str,
    raw: Option<String>,
    allowed: &[&str],
) -> Option<String> {
    let v = raw?;
    if allowed.contains(&v.as_str()) {
        Some(v)
    } else {
        plan.ignored.push((format!("workload.{field}"), v));
        None
    }
}

/// `Err` = structural error (handler maps to 400); unrecognised values only warn.
/// Every field outside the three `workload` policy fields is accepted unread.
pub fn parse(v: &Value) -> Result<ResolvedPlan, String> {
    let obj = v
        .as_object()
        .ok_or_else(|| "execution_plan must be an object".to_string())?;
    let mut plan = ResolvedPlan::default();
    let empty = Map::new();
    let wl = match obj.get("workload") {
        None => &empty,
        Some(Value::Object(m)) => m,
        Some(_) => return Err("execution_plan.workload must be an object".to_string()),
    };
    let topo = opt_str(wl, "topology", "execution_plan.workload.topology")?;
    let agent = opt_str(wl, "agent_type", "execution_plan.workload.agent_type")?;
    let evict = opt_str(wl, "evict_policy", "execution_plan.workload.evict_policy")?;
    let evict_present = evict.is_some();
    plan.evict_policy = checked(&mut plan, "evict_policy", evict, &EVICT_POLICIES);
    plan.topology = checked(&mut plan, "topology", topo, &TOPOLOGIES);
    if let Some(a) = agent {
        if AGENT_TYPES.contains(&a.as_str()) {
            plan.agent_type = Some(a);
        } else {
            tracing::warn!(event = "exec_plan_value_ignored", field = "workload.agent_type", value = %a);
        }
    }

    plan.policy = match (plan.evict_policy.as_deref(), plan.topology.as_deref()) {
        (Some("LRU"), _) => Some(("RECENT", "evict_policy")),
        (Some(_), _) => Some(("UNIFORM_PREFIX", "evict_policy")),
        // a present-but-unrecognised evict_policy keeps the server default
        (None, _) if evict_present => None,
        (None, Some("single_agent")) => Some(("RECENT", "topology")),
        (None, Some(_)) => Some(("UNIFORM_PREFIX", "topology")),
        (None, None) => None,
    };

    let lineage = obj.get("lineage");
    plan.lineage_session_id = nonempty_str(lineage, "session_id");
    plan.lineage_request_id = nonempty_str(lineage, "request_id");
    let cpw = wl.get("common_prefix_with");
    plan.cpw_session_id = nonempty_str(cpw, "session_id");
    plan.cpw_request_id = nonempty_str(cpw, "request_id");

    let plan_id = match obj.get("plan_id") {
        Some(Value::String(s)) if !s.is_empty() => Some(s.clone()),
        _ => None,
    };
    match obj.get("placement_hints") {
        None | Some(Value::Null) => {}
        Some(Value::Array(hints)) => {
            let mut last = None;
            for (i, h) in hints.iter().enumerate() {
                match parse_hint(h) {
                    Ok(Some(t)) => last = Some(t),
                    Ok(None) => {}
                    Err(why) => {
                        plan.ignored.push((format!("placement_hints[{i}]"), why));
                    }
                }
            }
            if last.is_some() && plan_id.is_none() {
                tracing::warn!(event = "placement_hint_no_plan_id");
            } else if let (Some(id), Some(t)) = (plan_id, last) {
                plan.plan_id = Some(id);
                plan.hint = Some(t);
            }
        }
        Some(other) => {
            plan.ignored
                .push(("placement_hints".to_string(), format!("not a list: {other}")));
        }
    }
    Ok(plan)
}

impl ResolvedPlan {
    /// Engine-extras transport pairs (empty when nothing was resolved).
    pub fn extras_pairs(&self) -> Vec<(String, String)> {
        let mut out = Vec::new();
        if let Some((name, src)) = self.policy {
            out.push((PLAN_EXTRAS_KEYS[0].to_string(), name.to_string()));
            out.push((PLAN_EXTRAS_KEYS[1].to_string(), src.to_string()));
        }
        if let Some(a) = &self.agent_type {
            out.push((PLAN_EXTRAS_KEYS[2].to_string(), a.clone()));
        }
        if let Some(t) = &self.topology {
            out.push((PLAN_EXTRAS_KEYS[3].to_string(), t.clone()));
        }
        if let (Some(id), Some((tier, scope))) = (&self.plan_id, self.hint) {
            out.push((PLAN_EXTRAS_KEYS[4].to_string(), id.clone()));
            out.push((PLAN_EXTRAS_KEYS[5].to_string(), tier.to_string()));
            out.push((PLAN_EXTRAS_KEYS[6].to_string(), scope.to_string()));
        }
        for (i, v) in [
            &self.lineage_session_id,
            &self.lineage_request_id,
            &self.cpw_session_id,
            &self.cpw_request_id,
        ]
        .into_iter()
        .enumerate()
        {
            if let Some(v) = v {
                out.push((PLAN_EXTRAS_KEYS[7 + i].to_string(), v.clone()));
            }
        }
        out
    }
}

/// serde helper for `ChatCompletionRequest.execution_plan`: an explicit `null`
/// becomes `Some(Value::Null)` (a structure error in [`parse`]); absent -> None.
pub fn de_raw_plan<'de, D>(d: D) -> Result<Option<Value>, D::Error>
where
    D: Deserializer<'de>,
{
    Value::deserialize(d).map(Some)
}

/// serde helper for `ChatCompletionRequest.extras`: drops [`PLAN_EXTRAS_KEYS`].
pub fn de_client_extras<'de, D>(d: D) -> Result<Option<HashMap<String, String>>, D::Error>
where
    D: Deserializer<'de>,
{
    let mut m = Option::<HashMap<String, String>>::deserialize(d)?;
    if let Some(m) = m.as_mut() {
        for k in PLAN_EXTRAS_KEYS {
            m.remove(k);
        }
        m.remove(crate::protocol::prompt_hint_wire::HINT_EXTRAS_KEY);
        m.remove(crate::protocol::prompt_hint_wire::HINTS_EXTRAS_KEY);
        m.remove(crate::protocol::prompt_hint_wire::TIP_EXTRAS_KEY);
    }
    Ok(m)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn pairs(p: &ResolvedPlan) -> HashMap<String, String> {
        p.extras_pairs().into_iter().collect()
    }

    const SPEC2_EXAMPLE: &str = r#"{
    "schema_version":  "1.0",
    "plan_id":         "<uuid>",
    "idempotency_key": "<uuid>",
    "tenant":   { "id": "t-001", "privacy_domain": "internal" },
    "lineage":  { "request_id": "req-abc", "session_id": "sub-agent-42" },
    "workload": {
      "phase":        "decode",
      "task_class":   "interactive",
      "fanout_group": "main-agent-01",
      "topology":     "multi_agent",
      "agent_type":   "subagent_leader",
      "evict_policy": "uniform"
    },
    "placement_hints": [
      {
        "object_class": "kv_prefix",
        "action":       "pin",
        "priority":     3,
        "ttl_ms":       600000,
        "share_scope":  "GLOBAL"
      }
    ]
  }"#;

    #[test]
    fn full_spec_plan_parses() {
        let v = json!({
            "schema_version": "1", "plan_id": "p1", "idempotency_key": "k", "tenant": "t",
            "lineage": {"request_id": "r"},
            "workload": {"topology": "multi_agent", "agent_type": "main_agent",
                         "evict_policy": "uniform", "phase": "x", "task_class": "y", "fanout_group": "g"},
            "placement_hints": [{"a": 1}, {"b": 2}],
            "lifecycle_hooks": [{"c": 3}],
            "deadline": 5, "route": {}, "input": [], "generation_config": {}, "fallback_policy": "x",
            "unknown": [1, 2]
        });
        let p = parse(&v).unwrap();
        let wl_only = parse(&json!({"workload": {"topology": "multi_agent", "agent_type": "main_agent",
                         "evict_policy": "uniform"}})).unwrap();
        let mut got = pairs(&p);
        assert_eq!(got.remove("engine.lineage_request_id").as_deref(), Some("r"));
        // two default list hints (priority 1, scope GLOBAL) bind under plan_id "p1"
        assert_eq!(got.remove("engine.plan_id").as_deref(), Some("p1"));
        assert_eq!(got.remove("engine.hint_tier").as_deref(), Some("1"));
        assert_eq!(got.remove("engine.hint_scope").as_deref(), Some("GLOBAL"));
        assert_eq!(got, pairs(&wl_only));
        assert_eq!(pairs(&p)["engine.evict_policy"], "UNIFORM_PREFIX");
        assert!(p.ignored.is_empty());
    }

    #[test]
    fn spec2_example_plan_parses() {
        let v: Value = serde_json::from_str(SPEC2_EXAMPLE).unwrap();
        let p = parse(&v).unwrap();
        let m = pairs(&p);
        assert_eq!(m["engine.evict_policy"], "UNIFORM_PREFIX");
        assert_eq!(m["engine.evict_policy_src"], "evict_policy");
        assert_eq!(m["engine.agent_type"], "subagent_leader");
        assert_eq!(m["engine.topology"], "multi_agent");
        assert_eq!(m["engine.plan_id"], "<uuid>");
        assert_eq!(m["engine.hint_tier"], "3");
        assert_eq!(m["engine.hint_scope"], "GLOBAL");
        assert_eq!(m["engine.lineage_session_id"], "sub-agent-42");
        assert_eq!(m["engine.lineage_request_id"], "req-abc");
        assert_eq!(m.len(), 9);
        assert!(p.ignored.is_empty());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn lineage_and_cpw_carried_as_extras() {
        let p = parse(&json!({
            "lineage": {"session_id": "s1", "request_id": "r1"},
            "workload": {"common_prefix_with": {"session_id": "s0", "request_id": "r0", "common_prefix_length": 123}}
        }))
        .unwrap();
        let m = pairs(&p);
        assert_eq!(m["engine.lineage_session_id"], "s1");
        assert_eq!(m["engine.lineage_request_id"], "r1");
        assert_eq!(m["engine.cpw_session_id"], "s0");
        assert_eq!(m["engine.cpw_request_id"], "r0");
        assert_eq!(m.len(), 4);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cpw_absent_emits_no_key() {
        let m = pairs(&parse(&json!({"lineage": {"session_id": "s1"}, "workload": {"common_prefix_with": {"session_id": ""}}})).unwrap());
        assert_eq!(m.len(), 1);
        assert_eq!(m["engine.lineage_session_id"], "s1");
        assert!(pairs(&parse(&json!({})).unwrap()).is_empty());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn client_lineage_keys_stripped() {
        let body = json!({"extras": {
            "engine.lineage_session_id": "x", "engine.lineage_request_id": "x",
            "engine.cpw_session_id": "x", "engine.cpw_request_id": "x", "keep": "y"
        }});
        let m = de_client_extras(body["extras"].clone()).unwrap().unwrap();
        assert_eq!(m.len(), 1);
        assert_eq!(m["keep"], "y");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cpl_not_carried() {
        let p = parse(&json!({"workload": {"common_prefix_with": {"common_prefix_length": 99}}})).unwrap();
        assert!(p.extras_pairs().is_empty());
        assert!(p.cpw_session_id.is_none() && p.cpw_request_id.is_none());
    }

    #[test]
    fn status_only_plan_parses() {
        let v = json!({
            "plan_id": "<orig plan_id>",
            "idempotency_key": "<new uuid>",
            "placement_hints": [{"action": "evict", "priority": 0, "ttl_ms": 0}]
        });
        let p = parse(&v).unwrap();
        let m = pairs(&p);
        assert_eq!(m["engine.plan_id"], "<orig plan_id>");
        assert_eq!(m["engine.hint_tier"], "0");
        assert_eq!(m["engine.hint_scope"], "GLOBAL");
        assert_eq!(m.len(), 3);
        assert!(p.ignored.is_empty());
    }

    #[test]
    fn placement_hints_any_shape_ignored() {
        // non-list / invalid-element hints are dropped (non-list and invalid ones warn), request served
        let base = json!({"plan_id": "p", "workload": {"evict_policy": "LRU", "agent_type": "main_agent"}});
        let want = pairs(&parse(&base).unwrap());
        let rows = [
            ("placement_hints", json!({}), true),
            ("placement_hints", json!("x"), true),
            ("placement_hints", json!([1]), true),
            ("placement_hints", Value::Null, false),
            ("lifecycle_hooks", json!({}), false),
            ("plan_id", json!(5), false),
            ("plan_id", json!({}), false),
        ];
        for (k, v, warns) in rows {
            let mut plan = base.clone();
            plan.as_object_mut().unwrap().insert(k.to_string(), v.clone());
            let p = parse(&plan).unwrap_or_else(|e| panic!("{k}={v}: {e}"));
            let mut got = pairs(&p);
            if k == "plan_id" {
                // non-string plan_id: no binding, workload pairs unchanged
                assert!(!got.contains_key("engine.plan_id"), "{k}={v}");
            }
            got.retain(|key, _| !key.starts_with("engine.plan_id"));
            let mut w = want.clone();
            w.retain(|key, _| !key.starts_with("engine.plan_id"));
            assert_eq!(got, w, "{k}={v}");
            assert_eq!(!p.ignored.is_empty(), warns, "{k}={v}");
            assert!(p.hint.is_none(), "{k}={v}");
        }
    }

    fn hint_pairs(plan_id: Option<&str>, hints: Value) -> (ResolvedPlan, HashMap<String, String>) {
        let mut v = json!({ "placement_hints": hints });
        if let Some(id) = plan_id {
            v["plan_id"] = json!(id);
        }
        let p = parse(&v).unwrap();
        let m = pairs(&p);
        (p, m)
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="A4-session-mgmt", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn hint_defaults_and_evict() {
        let (_, m) = hint_pairs(Some("a"), json!([{}]));
        assert_eq!((m["engine.hint_tier"].as_str(), m["engine.hint_scope"].as_str()), ("1", "GLOBAL"));
        let (_, m) = hint_pairs(Some("a"), json!([{"action": "evict", "priority": 3, "share_scope": "SESSION", "ttl_ms": 5}]));
        assert_eq!((m["engine.hint_tier"].as_str(), m["engine.hint_scope"].as_str()), ("0", "SESSION"));
        let (_, m) = hint_pairs(Some("a"), json!([{"action": "pin", "priority": 2}]));
        assert_eq!(m["engine.hint_tier"], "2");
        for t in 0..=3u8 {
            let (_, m) = hint_pairs(Some("a"), json!([{"priority": t}]));
            assert_eq!(m["engine.hint_tier"], t.to_string());
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="A4-session-mgmt", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn invalid_hint_dropped_with_warning() {
        for bad in [
            json!({"priority": 4}),
            json!({"priority": -1}),
            json!({"priority": "2"}),
            json!({"action": "bogus"}),
            json!({"share_scope": "global"}),
            json!(7),
        ] {
            let (p, m) = hint_pairs(Some("a"), json!([bad.clone()]));
            assert!(m.is_empty(), "{bad}");
            assert_eq!(p.ignored.len(), 1, "{bad}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="A4-session-mgmt", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn spec_actions_accepted() {
        for action in ["share", "prefetch", "bypass"] {
            let (p, m) = hint_pairs(Some("a"), json!([{"action": action, "priority": 3}]));
            assert_eq!(m["engine.hint_tier"], "3", "{action}");
            assert!(p.ignored.is_empty(), "{action}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="A4-session-mgmt", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn no_plan_id_no_keys() {
        let (p, m) = hint_pairs(None, json!([{"action": "pin", "priority": 3}]));
        assert!(m.is_empty());
        assert!(p.plan_id.is_none() && p.hint.is_none());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="A4-session-mgmt", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn last_valid_hint_wins() {
        let tier = |hints: Value| hint_pairs(Some("a"), hints).1["engine.hint_tier"].clone();
        assert_eq!(tier(json!([{"priority": 3}, {"priority": 1}])), "1");
        assert_eq!(tier(json!([{"priority": 3}, {"action": "evict"}])), "0");
        assert_eq!(tier(json!([{"action": "evict"}, {"priority": 2}])), "2");
        // an invalid last hint does not override the last valid one
        assert_eq!(tier(json!([{"priority": 3}, {"priority": 9}])), "3");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="A4-session-mgmt", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn object_class_filter() {
        let (p, m) = hint_pairs(Some("a"), json!([{"object_class": "gdn_state", "priority": 3}]));
        assert!(m.is_empty());
        assert!(p.hint.is_none());
        let (_, m) = hint_pairs(
            Some("a"),
            json!([{"object_class": "kv_prefix", "priority": 2}, {"object_class": "gdn_state", "priority": 3}]),
        );
        assert_eq!(m["engine.hint_tier"], "2");
        let (_, m) = hint_pairs(Some("a"), json!([{"priority": 3}]));
        assert_eq!(m["engine.hint_tier"], "3");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="A4-session-mgmt", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn no_hints_pushes_no_hint_keys() {
        let hint_keys = ["engine.plan_id", "engine.hint_tier", "engine.hint_scope"];
        let cases = [
            json!({"plan_id": "p", "workload": {"evict_policy": "LRU"}}),
            json!({"workload": {"evict_policy": "LRU"}}),
            json!({"plan_id": "p", "placement_hints": []}),
            json!({}),
        ];
        for c in cases {
            let m = pairs(&parse(&c).unwrap());
            for k in hint_keys {
                assert!(!m.contains_key(k), "{c}: {k}");
            }
        }
    }

    #[test]
    fn uppercase_table_labels_ignored() {
        for (f, v) in [("topology", "MULTI_AGENT"), ("evict_policy", "UNIFORM")] {
            let p = parse(&json!({"workload": {f: v}})).unwrap();
            assert_eq!(p.ignored, [(format!("workload.{f}"), v.to_string())]);
            assert_eq!(p.policy, None);
            assert!(p.extras_pairs().is_empty());
        }
        for v in ["MULTI_AGENT_LEADER", "SUB_AGENT", "sub_agent"] {
            let p = parse(&json!({"workload": {"agent_type": v}})).unwrap();
            assert!(p.ignored.is_empty(), "{v}");
            assert_eq!(p.agent_type, None);
            assert!(!pairs(&p).contains_key("engine.agent_type"));
        }
    }

    #[test]
    fn spec_values_exact() {
        let p = parse(&json!({"workload": {"evict_policy": "LRU"}})).unwrap();
        assert_eq!(p.policy, Some(("RECENT", "evict_policy")));
        let p = parse(&json!({"workload": {"evict_policy": "uniform"}})).unwrap();
        assert_eq!(p.policy, Some(("UNIFORM_PREFIX", "evict_policy")));
        for a in AGENT_TYPES {
            let p = parse(&json!({"workload": {"agent_type": a}})).unwrap();
            assert_eq!(p.agent_type.as_deref(), Some(a));
            assert!(p.ignored.is_empty());
        }
    }

    #[test]
    fn internal_names_rejected() {
        for (f, v) in [
            ("evict_policy", "RECENT"),
            ("evict_policy", "UNIFORM_PREFIX"),
            ("evict_policy", "lru"),
            ("evict_policy", "Uniform"),
            ("topology", "Single_Agent"),
        ] {
            let p = parse(&json!({"workload": {f: v}})).unwrap();
            assert_eq!(p.policy, None, "{f}={v}");
            assert!(p.extras_pairs().is_empty());
            assert_eq!(p.ignored, [(format!("workload.{f}"), v.to_string())]);
        }
        // agent_type: unrecognised is log-only (no ignored entry, no pair)
        let p = parse(&json!({"workload": {"agent_type": "MAIN_AGENT"}})).unwrap();
        assert!(p.ignored.is_empty());
        assert!(p.extras_pairs().is_empty());
    }

    #[test]
    fn topology_mapping() {
        let p = parse(&json!({"workload": {"topology": "single_agent"}})).unwrap();
        assert_eq!(p.policy, Some(("RECENT", "topology")));
        let p = parse(&json!({"workload": {"topology": "multi_agent"}})).unwrap();
        assert_eq!(p.policy, Some(("UNIFORM_PREFIX", "topology")));
        let m = pairs(&p);
        assert_eq!(m["engine.evict_policy"], "UNIFORM_PREFIX");
        assert_eq!(m["engine.evict_policy_src"], "topology");
        assert_eq!(m["engine.topology"], "multi_agent");
    }

    #[test]
    fn precedence_evict_over_topology() {
        let p = parse(&json!({"workload": {"evict_policy": "LRU", "topology": "multi_agent"}})).unwrap();
        assert_eq!(p.policy, Some(("RECENT", "evict_policy")));
        assert!(p.ignored.is_empty());
        assert_eq!(pairs(&p)["engine.evict_policy_src"], "evict_policy");
    }

    #[test]
    fn unknown_value_warns() {
        // unrecognised evict_policy + valid topology: server default, topology still carried
        let p = parse(&json!({"workload": {"evict_policy": "bogus", "topology": "multi_agent"}})).unwrap();
        assert_eq!(p.ignored.len(), 1);
        assert_eq!(p.policy, None);
        let m = pairs(&p);
        assert!(!m.contains_key("engine.evict_policy"));
        assert_eq!(m["engine.topology"], "multi_agent");
        // unrecognised topology alone
        let p = parse(&json!({"workload": {"topology": "bogus"}})).unwrap();
        assert_eq!(p.ignored.len(), 1);
        assert_eq!(p.policy, None);
        assert!(p.extras_pairs().is_empty());
    }

    #[test]
    fn structure_error_is_bad_request() {
        assert!(parse(&Value::Null).is_err());
        assert!(parse(&json!("x")).is_err());
        assert!(parse(&json!({"workload": "x"})).is_err());
        assert!(parse(&json!({"workload": null})).is_err());
        assert!(parse(&json!({"workload": {"evict_policy": 1}})).is_err());
        assert!(parse(&json!({"workload": {"topology": true}})).is_err());
        assert!(parse(&json!({"workload": {"agent_type": []}})).is_err());
    }

    #[test]
    fn absent_plan_pushes_nothing() {
        let p = parse(&json!({})).unwrap();
        assert!(p.extras_pairs().is_empty());
        assert!(p.ignored.is_empty());
        assert_eq!(p.policy, None);
    }

    #[test]
    fn client_extras_strip_fn() {
        let j = r#"{"engine.evict_policy":"UNIFORM_PREFIX","engine.evict_policy_src":"topology",
            "engine.agent_type":"a","engine.topology":"t","engine.plan_id":"p","engine.hint_tier":"3",
            "engine.hint_scope":"GLOBAL","engine.other":"keep","foo":"bar"}"#;
        let m = de_client_extras(&mut serde_json::Deserializer::from_str(j))
            .unwrap()
            .unwrap();
        assert_eq!(m.len(), 2);
        assert_eq!(m["engine.other"], "keep");
        assert_eq!(m["foo"], "bar");
        let n = de_client_extras(&mut serde_json::Deserializer::from_str("null")).unwrap();
        assert!(n.is_none());
    }
}
