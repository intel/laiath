// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! From letter log-probabilities to probabilities and confidences (plan C-5, DA-2), plus the
//! answer shapes. All f64. Inputs are in each test.

use serde_json::{json, Value};

use super::schema::{QType, Question};

/// softmax(z / temperature) over the listed options.
pub fn probabilities(z: &[f64], temperature: f64) -> Vec<f64> {
    let m = z.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = z.iter().map(|x| ((x - m) / temperature).exp()).collect();
    let s: f64 = e.iter().sum();
    e.into_iter().map(|x| x / s).collect()
}

/// (p_max - 1/n) / (1 - 1/n), clamped to [0, 1].
pub fn choice_confidence(p: &[f64]) -> f64 {
    let n = p.len();
    if n < 2 {
        return 1.0;
    }
    let pmax = p.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    ((n as f64 * pmax - 1.0) / (n as f64 - 1.0)).clamp(0.0, 1.0)
}

fn first_argmax(p: &[f64]) -> usize {
    let mut m = 0;
    for (i, v) in p.iter().enumerate() {
        if *v > p[m] {
            m = i;
        }
    }
    m
}

/// 1 minus the probability-weighted level distance from the likeliest level, relative to the same
/// distance for an even spread measured from the middle level, floored at 0.
pub fn score_confidence(p: &[f64]) -> f64 {
    let n = p.len();
    if n == 0 {
        return 1.0;
    }
    let m = first_argmax(p);
    let spread: f64 = p.iter().enumerate().map(|(i, v)| v * (i as f64 - m as f64).abs()).sum();
    let mid = (n as f64 - 1.0) / 2.0;
    let even: f64 = (0..n).map(|i| (i as f64 - mid).abs()).sum::<f64>() / n as f64;
    if even != 0.0 {
        (1.0 - spread / even).max(0.0)
    } else {
        1.0
    }
}

/// Pick the option letters' logprobs out of the engine's `(token_text, token_id, logprob)` top list.
/// `None` if any letter is missing or NaN: a partial read-out would silently renormalise over
/// fewer options.
pub fn letter_logprobs(top: &[(String, u32, f32)], ids: &[u32]) -> Option<Vec<f64>> {
    let mut out = Vec::with_capacity(ids.len());
    for id in ids {
        let (_, _, lp) = top.iter().find(|(_, t, _)| t == id)?;
        if lp.is_nan() {
            return None;
        }
        out.push(f64::from(*lp));
    }
    Some(out)
}

/// What one read-out engine job reports for the `x_meta.coalesce` receipt (CT-4, CT-6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JobStat {
    pub prompt_tokens: u32,
    pub actual_prefill_tokens: u32,
    pub prefill_forwards: u32,
    /// Id of the group forward the job ran in; 0 = not grouped.
    pub prefill_group_fwd_id: u64,
    /// The job was a member of a `Job::Group`.
    pub is_group: bool,
}

/// `x_meta.coalesce` of a computed response. `jobs` are the read-out jobs (one per question); `other_jobs` and
/// `other_forwards` count the AutoThink think chunks and after-thought reads, which are engine jobs and prefill
/// forwards but not State reads. A `Job::Group` is one engine job however many members it has.
pub fn coalesce_receipt(questions: usize, jobs: &[JobStat], other_jobs: u32, other_forwards: u32) -> Value {
    let grouped = jobs.iter().any(|j| j.is_group);
    let engine_jobs = other_jobs + jobs.iter().filter(|j| !j.is_group).count() as u32 + u32::from(grouped);
    // A grouped job with fwd id 0 (the leader, or a declined member) ran its own forwards; the others share one
    // forward per distinct non-zero id (CT-A6).
    let mut fwd_ids: Vec<u64> = jobs.iter().filter(|j| j.prefill_group_fwd_id != 0).map(|j| j.prefill_group_fwd_id).collect();
    fwd_ids.sort_unstable();
    let shared = fwd_ids.windows(2).any(|w| w[0] == w[1]);
    fwd_ids.dedup();
    let forwards = other_forwards
        + jobs.iter().filter(|j| j.prefill_group_fwd_id == 0).map(|j| j.prefill_forwards).sum::<u32>()
        + fwd_ids.len() as u32;
    let state_tokens: u64 = jobs.iter().map(|j| u64::from(j.prompt_tokens)).sum();
    let cached_tokens: u64 = jobs.iter().map(|j| u64::from(j.prompt_tokens.saturating_sub(j.actual_prefill_tokens))).sum();
    let mode = if shared {
        "batched_forward"
    } else if cached_tokens > 0 {
        "prefix_cache"
    } else {
        "none"
    };
    json!({
        "questions": questions,
        "engine_jobs": engine_jobs,
        "prefill_forwards": forwards,
        "state_tokens": state_tokens,
        "cached_tokens": cached_tokens,
        "mode": mode,
    })
}

/// `x_meta.coalesce` of a response replayed from the result cache: no engine job ran.
pub fn coalesce_hit(questions: usize) -> Value {
    json!({"questions": questions, "engine_jobs": 0, "prefill_forwards": 0, "state_tokens": 0, "cached_tokens": 0, "mode": "none"})
}

fn name_json(q: &Question) -> Value {
    q.name.as_ref().map_or(Value::Null, |n| Value::String(n.clone()))
}

/// The OpenAI answer for `q` given option probabilities `p` (option order, sums to 1).
pub fn answer(q: &Question, p: &[f64]) -> Value {
    match q.qtype {
        QType::Predicate => json!({"type": "predicate", "name": name_json(q), "probability": p[0]}),
        QType::Choice => {
            let mut top = 0;
            for i in 1..p.len() {
                if p[i] > p[top] {
                    top = i;
                }
            }
            let probs: Vec<Value> = q
                .choices
                .iter()
                .zip(p)
                .map(|(c, v)| json!({"value": c.value.to_json(), "probability": v}))
                .collect();
            json!({
                "type": "choice",
                "name": name_json(q),
                "choice": q.choices[top].value.to_json(),
                "confidence": choice_confidence(p),
                "probabilities": probs,
            })
        }
        QType::Score => {
            let score: f64 = p.iter().enumerate().map(|(i, v)| i as f64 * v).sum();
            let probs: Vec<Value> = q
                .levels
                .iter()
                .zip(p)
                .enumerate()
                .map(|(i, (l, v))| json!({"value": i, "label": l.label, "probability": v}))
                .collect();
            json!({
                "type": "score",
                "name": name_json(q),
                "score": score,
                "confidence": score_confidence(p),
                "probabilities": probs,
            })
        }
    }
}

pub fn refusal(q: &Question) -> Value {
    json!({"type": "refusal", "name": name_json(q)})
}

pub fn usage(prompt_tokens: u32, cached_tokens: u32) -> Value {
    json!({
        "input_tokens": prompt_tokens,
        "input_tokens_details": {"cached_tokens": cached_tokens, "cache_write_tokens": 0},
        "output_tokens": 0,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": prompt_tokens,
    })
}

/// Usage of an AutoThink request: `thought_tokens` are the tokens generated while thinking (reported both as
/// output and as reasoning tokens, as the OpenAI shape does for reasoning models).
pub fn usage_with_thinking(prompt_tokens: u32, cached_tokens: u32, thought_tokens: u32) -> Value {
    json!({
        "input_tokens": prompt_tokens,
        "input_tokens_details": {"cached_tokens": cached_tokens, "cache_write_tokens": 0},
        "output_tokens": thought_tokens,
        "output_tokens_details": {"reasoning_tokens": thought_tokens},
        "total_tokens": prompt_tokens.saturating_add(thought_tokens),
    })
}

/// Probabilities read at `temperature`, re-read at `think_temperature`: `p ** (temperature / think_temperature)`,
/// normalised.
pub fn retemper(p: &[f64], temperature: f64, think_temperature: f64) -> Vec<f64> {
    let q: Vec<f64> = p.iter().map(|v| v.max(1e-300).powf(temperature / think_temperature)).collect();
    let s: f64 = q.iter().sum();
    q.into_iter().map(|v| v / s).collect()
}

/// `(1 - weight) * first + weight * after`: weight 0 keeps the first read-out, 1 the read-out after the thought.
pub fn mixture(first: &[f64], after: &[f64], weight: f64) -> Vec<f64> {
    first.iter().zip(after).map(|(x, y)| (1.0 - weight) * x + weight * y).collect()
}

#[cfg(test)]
mod tests {
    use super::super::schema::{Choice, ChoiceValue, Level};
    use super::*;

    fn close(a: f64, b: f64) {
        assert!((a - b).abs() <= 1e-12, "{a} vs {b}");
    }
    fn close_all(a: &[f64], b: &[f64]) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            close(*x, *y);
        }
    }

    fn stat(prompt: u32, actual: u32, fwds: u32, fwd_id: u64, group: bool) -> JobStat {
        JobStat { prompt_tokens: prompt, actual_prefill_tokens: actual, prefill_forwards: fwds, prefill_group_fwd_id: fwd_id, is_group: group }
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL",
        suite = "Pre-Checkin,CI",
        tier = "T1",
        status = "active",
        needs_gpu = "no",
        model = "model-agnostic",
        feature = "none",
        exe = "laiath-api",
        api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn coalesce_receipt_table() {
        let serial: Vec<JobStat> = (0..4).map(|_| stat(519, 519, 1, 0, false)).collect();
        let grouped: Vec<JobStat> = (0..4).map(|_| stat(519, 519, 1, 7, true)).collect();
        let distinct: Vec<JobStat> = (0..4).map(|i| stat(519, 519, 1, 7 + i, true)).collect();
        let auto = [stat(1745, 1745, 1, 0, false), stat(1745, 300, 1, 0, false), stat(1745, 300, 1, 0, false), stat(1745, 300, 1, 0, false)];
        let shared: Vec<JobStat> = std::iter::once(stat(1500, 1500, 5, 0, true)).chain((0..3).map(|_| stat(1500, 476, 1, 7, true))).collect();
        let declined: Vec<JobStat> = (0..4).map(|_| stat(1500, 476, 1, 0, true)).collect();
        let rows: Vec<(Value, [u64; 5], &str)> = vec![
            (coalesce_receipt(4, &shared, 0, 0), [4, 1, 6, 6000, 3072], "batched_forward"),
            (coalesce_receipt(4, &shared, 2, 3), [4, 3, 9, 6000, 3072], "batched_forward"),
            (coalesce_receipt(4, &declined, 0, 0), [4, 1, 4, 6000, 4096], "prefix_cache"),
            (coalesce_receipt(4, &serial, 0, 0), [4, 4, 4, 2076, 0], "none"),
            (coalesce_receipt(4, &grouped, 0, 0), [4, 1, 1, 2076, 0], "batched_forward"),
            (coalesce_receipt(4, &distinct, 0, 0), [4, 1, 4, 2076, 0], "none"),
            (coalesce_receipt(1, &serial[..1], 0, 0), [1, 1, 1, 519, 0], "none"),
            (coalesce_receipt(4, &auto, 0, 0), [4, 4, 4, 6980, 4335], "prefix_cache"),
            (coalesce_receipt(4, &auto, 2, 3), [4, 6, 7, 6980, 4335], "prefix_cache"),
            (coalesce_hit(4), [4, 0, 0, 0, 0], "none"),
        ];
        for (i, (v, [q, jobs, fwds, state, cached], mode)) in rows.into_iter().enumerate() {
            assert_eq!(v["questions"], q, "row {i}");
            assert_eq!(v["engine_jobs"], jobs, "row {i}");
            assert_eq!(v["prefill_forwards"], fwds, "row {i}");
            assert_eq!(v["state_tokens"], state, "row {i}");
            assert_eq!(v["cached_tokens"], cached, "row {i}");
            assert_eq!(v["mode"], mode, "row {i}");
        }
    }

    // Inputs z = [-0.3, -1.7, -2.2, -4.0].
    #[laiath_test_macros::laiath_test(
        wl = "ALL",
        suite = "Pre-Checkin,CI",
        tier = "T1",
        status = "active",
        needs_gpu = "no",
        model = "model-agnostic",
        feature = "none",
        exe = "laiath-api",
        api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn readout_probabilities_matches_python() {
        let z = [-0.3, -1.7, -2.2, -4.0];
        close_all(
            &probabilities(&z, 1.0),
            &[0.7037846889101546, 0.17355116755383213, 0.10526410415032357, 0.017400039385689778],
        );
        close_all(
            &probabilities(&z, 0.5),
            &[0.9226861976306684, 0.05610860546134519, 0.020641202422028597, 0.0005639944859578923],
        );
        close_all(
            &probabilities(&z, 0.8),
            &[0.7833355773057282, 0.13612331231344743, 0.07286155860363253, 0.007679551777191701],
        );
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL",
        suite = "Pre-Checkin,CI",
        tier = "T1",
        status = "active",
        needs_gpu = "no",
        model = "model-agnostic",
        feature = "none",
        exe = "laiath-api",
        api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn readout_choice_confidence_cases() {
        // p = probabilities(z above, 0.5)
        close(choice_confidence(&probabilities(&[-0.3, -1.7, -2.2, -4.0], 0.5)), 0.8969149301742245);
        close(choice_confidence(&[1.0]), 1.0);
        close(choice_confidence(&[0.25; 4]), 0.0);
        close(choice_confidence(&[1.0, 0.0, 0.0]), 1.0);
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL",
        suite = "Pre-Checkin,CI",
        tier = "T1",
        status = "active",
        needs_gpu = "no",
        model = "model-agnostic",
        feature = "none",
        exe = "laiath-api",
        api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn readout_score_confidence_cases() {
        close(score_confidence(&[0.1, 0.2, 0.4, 0.2, 0.1]), 0.33333333333333326);
        // p = probabilities([-1.0, -0.5, -2.0, -3.0, -0.1], 0.7): argmax is the last level -> 0.0
        let p = probabilities(&[-1.0, -0.5, -2.0, -3.0, -0.1], 0.7);
        close_all(
            &p,
            &[0.1437388469814933, 0.29361923377793914, 0.03444716365606069, 0.008255298472654413, 0.5199394571118524],
        );
        close(score_confidence(&p), 0.0);
        close(score_confidence(&[0.25; 4]), 0.0);
        close(score_confidence(&[1.0]), 1.0);
        close(score_confidence(&[0.0, 0.0, 1.0]), 1.0);
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL",
        suite = "Pre-Checkin,CI",
        tier = "T1",
        status = "active",
        needs_gpu = "no",
        model = "model-agnostic",
        feature = "none",
        exe = "laiath-api",
        api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn readout_letter_logprobs_missing_is_none() {
        let top = vec![
            ("A".to_string(), 10u32, -0.5f32),
            ("B".to_string(), 11, -1.5),
            ("C".to_string(), 12, f32::NAN),
        ];
        assert_eq!(letter_logprobs(&top, &[10, 11]), Some(vec![-0.5f64, -1.5f64]));
        assert_eq!(letter_logprobs(&top, &[11, 10]), Some(vec![-1.5f64, -0.5f64]));
        assert_eq!(letter_logprobs(&top, &[10, 99]), None);
        assert_eq!(letter_logprobs(&top, &[10, 12]), None);
        assert_eq!(letter_logprobs(&[], &[10]), None);
    }

    fn q(qtype: QType, name: Option<&str>) -> Question {
        Question { qtype, name: name.map(String::from), instructions: "i".into(), choices: vec![], levels: vec![] }
    }

    fn ch(v: ChoiceValue) -> Choice {
        Choice { value: v, description: None }
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL",
        suite = "Pre-Checkin,CI",
        tier = "T1",
        status = "active",
        needs_gpu = "no",
        model = "model-agnostic",
        feature = "none",
        exe = "laiath-api",
        api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn assemble_answer_shapes() {
        // predicate, no name
        let a = answer(&q(QType::Predicate, None), &[0.7, 0.3]);
        assert_eq!(a.to_string(), r#"{"type":"predicate","name":null,"probability":0.7}"#);

        // choice with a bool value; p = probabilities([-1.0,-0.5,-2.0], 0.5)
        let mut c = q(QType::Choice, Some("c"));
        c.choices = vec![
            ch(ChoiceValue::Str("a".into())),
            ch(ChoiceValue::Bool(true)),
            ch(ChoiceValue::Str("c".into())),
        ];
        let p = probabilities(&[-1.0, -0.5, -2.0], 0.5);
        let a = answer(&c, &p);
        let keys: Vec<&str> = a.as_object().unwrap().keys().map(String::as_str).collect();
        assert_eq!(keys, ["type", "name", "choice", "confidence", "probabilities"]);
        assert_eq!(a["choice"], json!(true));
        close(a["confidence"].as_f64().unwrap(), 0.5580767690473618);
        assert_eq!(a["probabilities"][0]["value"], json!("a"));
        assert_eq!(a["probabilities"][1]["value"], json!(true));
        close(a["probabilities"][1]["probability"].as_f64().unwrap(), 0.7053845126982412);

        // choice tie goes to the first listed
        let mut t = q(QType::Choice, None);
        t.choices = vec![ch(ChoiceValue::Str("a".into())), ch(ChoiceValue::Str("b".into()))];
        let a = answer(&t, &[0.5, 0.5]);
        assert_eq!(a["choice"], json!("a"));
        assert_eq!(a["name"], Value::Null);
        close(a["confidence"].as_f64().unwrap(), 0.0);

        // score; p = probabilities([-2.0,-0.4,-1.0], 0.9)
        let mut s = q(QType::Score, Some("s"));
        s.levels = ["low", "mid", "hi"].iter().map(|l| Level { label: l.to_string(), description: None }).collect();
        let p = probabilities(&[-2.0, -0.4, -1.0], 0.9);
        let a = answer(&s, &p);
        let keys: Vec<&str> = a.as_object().unwrap().keys().map(String::as_str).collect();
        assert_eq!(keys, ["type", "name", "score", "confidence", "probabilities"]);
        close(a["score"].as_f64().unwrap(), 1.2047061183492178);
        close(a["confidence"].as_f64().unwrap(), 0.3915673238522185);
        assert_eq!(a["probabilities"][2]["value"], json!(2));
        assert_eq!(a["probabilities"][2]["label"], json!("hi"));
        close(a["probabilities"][1]["probability"].as_f64().unwrap(), 0.5943782159014791);

        assert_eq!(refusal(&s).to_string(), r#"{"type":"refusal","name":"s"}"#);
        assert_eq!(usage(10, 4)["input_tokens_details"]["cached_tokens"], json!(4));
        assert_eq!(usage(10, 4)["total_tokens"], json!(10));
    }
}
