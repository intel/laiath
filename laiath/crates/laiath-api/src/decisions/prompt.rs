// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! The prompt format the decision models were trained on (plan C-4, DA-9).
//!
//! Every string below is part of the trained format: changing any of them changes the answers.
//! Only the one-pass (Instant) path is implemented.

use std::sync::OnceLock;

use laiath_model::tokenizer::ChatMessage;
use regex::Regex;

use super::schema::py_space;

use super::schema::{ChoiceValue, QType, Question};

pub const SYSTEM: &str =
    "Apply the criterion to the evidence. Choose exactly one listed option. Answer with its letter only.";
pub const LETTERS: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
pub const MAX_OPTIONS: usize = 26;
pub const NOUL_INSTRUCTIONS: &str = "Which answer fits the evidence?";
/// The end of every one-pass prompt.
pub const THINK_OFF_SUFFIX: &str = "<think>\n\n</think>\n\n";

fn bare() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)^(?:\(?[A-Za-zİı][\).]?|\(?\d{1,3}[\).]?|opt[iİı]on[_ ]?\d{1,3}|opt[_ ]?\d{1,3})$")
            .expect("static regex")
    })
}

/// `re.sub(r"[\s_\-]+", " ", s).strip().lower()`
fn norm(s: &str) -> String {
    let mut out = String::new();
    let mut in_run = false;
    for ch in s.chars() {
        if py_space(ch) || ch == '_' || ch == '-' {
            if !in_run {
                out.push(' ');
                in_run = true;
            }
        } else {
            out.push(ch);
            in_run = false;
        }
    }
    out.trim_matches(py_space).to_lowercase()
}

fn text(v: Option<&str>) -> Option<String> {
    let t = v?.trim_matches(py_space);
    if t.is_empty() {
        None
    } else {
        Some(t.to_string())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowKind {
    Noul,
    Choice,
    Score,
}

/// A rendered question: `options` are `(id, criterion)` in listed order.
#[derive(Debug, Clone, PartialEq)]
pub struct Row {
    pub kind: RowKind,
    pub state: String,
    pub instructions: String,
    pub options: Vec<(String, Option<String>)>,
}

/// One OpenAI question -> the rendered question the model was trained on. A boolean choice value
/// is shown as `true`/`false`; score levels get the ids `"0".."n-1"` with `label[: description]`.
pub fn row_from_question(state: &str, q: &Question) -> Row {
    match q.qtype {
        QType::Predicate => Row {
            kind: RowKind::Noul,
            state: state.to_string(),
            instructions: text(Some(&q.instructions)).unwrap_or_else(|| NOUL_INSTRUCTIONS.to_string()),
            options: vec![("true".into(), None), ("false".into(), None)],
        },
        QType::Choice => Row {
            kind: RowKind::Choice,
            state: state.to_string(),
            instructions: q.instructions.clone(),
            options: q
                .choices
                .iter()
                .map(|c| {
                    let id = match &c.value {
                        ChoiceValue::Bool(b) => (if *b { "true" } else { "false" }).to_string(),
                        ChoiceValue::Str(s) => s.clone(),
                    };
                    (id, text(c.description.as_deref()))
                })
                .collect(),
        },
        QType::Score => Row {
            kind: RowKind::Score,
            state: state.to_string(),
            instructions: q.instructions.clone(),
            options: q
                .levels
                .iter()
                .enumerate()
                .map(|(i, lv)| {
                    let label = lv.label.trim_matches(py_space);
                    let crit = match text(lv.description.as_deref()) {
                        Some(d) => format!("{label}: {d}"),
                        None => label.to_string(),
                    };
                    (i.to_string(), Some(crit))
                })
                .collect(),
        },
    }
}

/// The lettered option lines of a rendered question, in the order of its options.
pub fn option_lines(row: &Row) -> Vec<String> {
    let hide = row.kind == RowKind::Choice
        && row.options.iter().all(|(id, _)| bare().is_match(id))
        && row.options.iter().all(|(_, c)| c.as_deref().is_some_and(|c| !c.is_empty()));
    let letters: Vec<char> = LETTERS.chars().collect();
    row.options
        .iter()
        .enumerate()
        .map(|(k, (id, crit))| {
            let name = if row.kind == RowKind::Noul {
                if id == "true" { "yes" } else { "no" }
            } else {
                id.as_str()
            };
            let body = if hide {
                crit.clone().unwrap_or_default()
            } else {
                match crit.as_deref() {
                    Some(c) if !c.trim_matches(py_space).is_empty() && norm(c) != norm(name) => format!("{name}: {c}"),
                    _ => name.to_string(),
                }
            };
            format!("{}) {}", letters[k], body)
        })
        .collect()
}

/// The chat messages (system and user turn) of a rendered question.
pub fn messages(row: &Row) -> Result<Vec<ChatMessage>, String> {
    if !(2..=MAX_OPTIONS).contains(&row.options.len()) {
        return Err(format!("a question needs 2 to {MAX_OPTIONS} options in one pass"));
    }
    let state = if row.state.trim_matches(py_space).is_empty() { "(none)" } else { row.state.as_str() };
    let content = format!(
        "Evidence:\n{state}\n\nQuestion: {}\nOptions:\n{}",
        row.instructions.trim_matches(py_space),
        option_lines(row).join("\n")
    );
    Ok(vec![ChatMessage::system(SYSTEM), ChatMessage::user(content)])
}

/// The one-pass prompt: the chat template rendered with thinking off, which must end with the
/// empty think block.
pub fn render_prompt(
    render: &dyn Fn(&[ChatMessage]) -> Result<String, String>,
    row: &Row,
) -> Result<String, String> {
    let text = render(&messages(row)?)?;
    if !text.ends_with(THINK_OFF_SUFFIX) {
        return Err("the chat template does not end with the thinking-off prefix; \
                    not a decision-model tokenizer"
            .to_string());
    }
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(kind: RowKind, state: &str, ins: &str, opts: &[(&str, Option<&str>)]) -> Row {
        Row {
            kind,
            state: state.into(),
            instructions: ins.into(),
            options: opts.iter().map(|(i, c)| (i.to_string(), c.map(String::from))).collect(),
        }
    }

    fn lines(r: &Row) -> Vec<String> {
        option_lines(r)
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
    fn prompt_option_lines_table() {
        use RowKind::*;
        // bare ids all with criteria -> ids hidden
        assert_eq!(lines(&row(Choice, "s", "I", &[("A", Some("alpha")), ("B", Some("beta"))])), ["A) alpha", "B) beta"]);
        assert_eq!(
            lines(&row(Choice, "s", "I", &[("(1)", Some("one")), ("opt_2", Some("two"))])),
            ["A) one", "B) two"]
        );
        // Python re.I folds dotted/dotless i
        assert_eq!(lines(&row(Choice, "s", "I", &[("İ", Some("x")), ("ı", Some("y"))])), ["A) x", "B) y"]);
        assert_eq!(
            lines(&row(Choice, "s", "I", &[("optıon1", Some("x")), ("OPTİON2", Some("y"))])),
            ["A) x", "B) y"]
        );
        // bare id but one criterion missing -> no hide
        assert_eq!(lines(&row(Choice, "s", "I", &[("a", Some("alpha")), ("B", None)])), ["A) a: alpha", "B) B"]);
        // criterion == name (after _norm) collapses; non-bare id
        assert_eq!(
            lines(&row(Choice, "s", "I", &[("red", Some("red")), ("Blue_x", Some("blue x")), ("g", Some("green"))])),
            ["A) red", "B) Blue_x", "C) g: green"]
        );
        // blank criterion -> name only
        assert_eq!(
            lines(&row(Choice, "s", "I", &[("red", Some("  ")), ("green", Some("great"))])),
            ["A) red", "B) green: great"]
        );
        // noul yes/no
        assert_eq!(lines(&row(Noul, "", "Which?", &[("true", None), ("false", None)])), ["A) yes", "B) no"]);
        // score labels + descriptions
        assert_eq!(
            lines(&row(Score, "s", "I", &[("0", Some("low: bad")), ("1", Some("mid"))])),
            ["A) 0: low: bad", "B) 1: mid"]
        );
        // non-ASCII criterion row
        assert_eq!(
            lines(&row(Choice, "s", "I", &[("日本", Some("日本語の基準")), ("é", Some("é"))])),
            ["A) 日本: 日本語の基準", "B) é"]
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
    fn prompt_messages_layout() {
        let r = row(RowKind::Choice, "  ", "  Which? ", &[("a", Some("x")), ("日本", Some("基準"))]);
        let m = messages(&r).unwrap();
        assert_eq!(m.len(), 2);
        assert_eq!((m[0].role.as_str(), m[0].content.as_str()), ("system", SYSTEM));
        assert_eq!(m[1].role, "user");
        assert_eq!(m[1].content, "Evidence:\n(none)\n\nQuestion: Which?\nOptions:\nA) a: x\nB) 日本: 基準");
        let c = row(RowKind::Choice, "\u{1c}", "q", &[("a", Some("x")), ("b", Some("y"))]);
        assert!(messages(&c).unwrap()[1].content.starts_with("Evidence:\n(none)\n"));
        let one = row(RowKind::Choice, "s", "i", &[("a", None)]);
        assert!(messages(&one).is_err());
        let many = Row { options: (0..27).map(|i| (i.to_string(), None)).collect(), ..one };
        assert!(messages(&many).is_err());
        // render_prompt checks the suffix
        let ok = render_prompt(&|_m| Ok(format!("x{THINK_OFF_SUFFIX}")), &r).unwrap();
        assert!(ok.ends_with(THINK_OFF_SUFFIX));
        assert!(render_prompt(&|_m| Ok("x".into()), &r).is_err());
    }
}

#[cfg(test)]
mod cov_tests_w2 {
    // wp24c1 wave 2 (t148): rows of the V15 lcov that `tests` left cold.
    use super::*;
    use crate::decisions::schema::{Choice, Level};

    fn q(qtype: QType, ins: &str) -> Question {
        Question { qtype, name: None, instructions: ins.into(), choices: vec![], levels: vec![] }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp24c1_row_from_question_predicate_default_instructions() {
        let r = row_from_question("st", &q(QType::Predicate, "   "));
        assert_eq!(r.kind, RowKind::Noul);
        assert_eq!(r.instructions, NOUL_INSTRUCTIONS);
        assert_eq!(r.options, vec![("true".to_string(), None), ("false".to_string(), None)]);
        let r = row_from_question("st", &q(QType::Predicate, " Is it? "));
        assert_eq!(r.instructions, "Is it?");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp24c1_row_from_question_choice_ids_and_descriptions() {
        let mut qq = q(QType::Choice, "pick");
        qq.choices = vec![
            Choice { value: ChoiceValue::Bool(true), description: Some(" yes it is ".into()) },
            Choice { value: ChoiceValue::Bool(false), description: None },
            Choice { value: ChoiceValue::Str("x".into()), description: Some("  ".into()) },
        ];
        let r = row_from_question("st", &qq);
        assert_eq!(r.kind, RowKind::Choice);
        assert_eq!(r.instructions, "pick");
        assert_eq!(
            r.options,
            vec![
                ("true".to_string(), Some("yes it is".to_string())),
                ("false".to_string(), None),
                ("x".to_string(), None)
            ]
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp24c1_row_from_question_score_levels() {
        let mut qq = q(QType::Score, "rate");
        qq.levels = vec![
            Level { label: " low ".into(), description: Some("bad".into()) },
            Level { label: "high".into(), description: None },
        ];
        let r = row_from_question("st", &qq);
        assert_eq!(r.kind, RowKind::Score);
        assert_eq!(r.options, vec![("0".to_string(), Some("low: bad".to_string())), ("1".to_string(), Some("high".to_string()))]);
    }
}
