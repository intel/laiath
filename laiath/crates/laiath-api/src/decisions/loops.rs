// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Loop detector for AutoThink thoughts.
//!
//! A decision model that has reached its answer sometimes cannot close its thought: it repeats the
//! answer letter, a value, a sentence or a paragraph until the token budget is used. The thought is
//! generated in chunks; between chunks `looping(text)` tells whether the END of the text is such a
//! loop and `loop_cut(text)` returns the length (in characters) of the shortest prefix that already
//! ends in the loop, so the reasoning and the first repeats are kept and the rest is dropped.
//!
//! Rules, applied to the tail of the text (all positions are characters, as in the Python source):
//! short (a unit of at most 80 characters repeated max(4, ceil(60/unit)) times in a 400 character
//! window, digit runs replaced by `#`, with and without whitespace normalised), digits (the last 150
//! characters are at least 90% digits), long (a unit of 81..=400 characters repeated 3 times in a
//! 1,600 character window), lines (the last 20 non-empty lines are at most 8 distinct lines) and
//! words (the last 60 words are at most 6 distinct words).
//!
//! Python `\d` and `\s` are Unicode-aware; here `char::is_numeric` / `char::is_whitespace` stand in
//! for them. The two differ only on exotic scripts, which do not occur in thought text.

use std::collections::HashSet;

const SHORT_WINDOW: usize = 400;
const SHORT_MAX_UNIT: usize = 80;
const SHORT_MIN_REPEATS: usize = 4;
const SHORT_MIN_SPAN: usize = 60;
const DIGIT_RUN: usize = 150;
const LONG_WINDOW: usize = 1600;
const LONG_MAX_UNIT: usize = 400;
const LONG_MIN_REPEATS: usize = 3;
const LINES: usize = 20;
const MAX_DISTINCT_LINES: usize = 8;
const WORDS: usize = 60;
const MAX_DISTINCT_WORDS: usize = 6;

fn tail(chars: &[char], n: usize) -> &[char] {
    &chars[chars.len().saturating_sub(n)..]
}

fn is_digit(c: char) -> bool {
    c.is_numeric()
}

/// `re.sub(r"\d+", "#", s)`
fn replace_digits(s: &[char]) -> Vec<char> {
    let mut out = Vec::with_capacity(s.len());
    let mut in_run = false;
    for &c in s {
        if is_digit(c) {
            if !in_run {
                out.push('#');
                in_run = true;
            }
        } else {
            out.push(c);
            in_run = false;
        }
    }
    out
}

/// `re.sub(r"\s+", " ", s)`
fn collapse_ws(s: &[char]) -> Vec<char> {
    let mut out = Vec::with_capacity(s.len());
    let mut in_run = false;
    for &c in s {
        if c.is_whitespace() {
            if !in_run {
                out.push(' ');
                in_run = true;
            }
        } else {
            out.push(c);
            in_run = false;
        }
    }
    out
}

/// `t` ends in a unit of `lo..=hi` characters repeated at least `max(min_rep, ceil(min_span/unit))` times.
fn periodic(t: &[char], lo: usize, hi: usize, min_rep: usize, min_span: usize) -> bool {
    let n = t.len();
    for p in lo..=hi {
        let r = min_rep.max(min_span.div_ceil(p));
        if n >= r * p {
            let unit = &t[n - p..];
            if (1..r).all(|j| &t[n - (j + 1) * p..n - j * p] == unit) {
                return true;
            }
        }
    }
    false
}

/// `text.split("\n")` on the last `80 * LINES` characters, spacing normalised, empty lines dropped.
fn recent_lines(text: &[char]) -> Vec<String> {
    let t: String = tail(text, 80 * LINES).iter().collect();
    t.split('\n')
        .map(|l| collapse_ws(&l.chars().collect::<Vec<_>>()).into_iter().collect::<String>().trim().to_string())
        .filter(|l| !l.is_empty())
        .collect()
}

fn few_lines(text: &[char]) -> bool {
    let ls = recent_lines(text);
    // `> LINES`: the first line of the window may be cut.
    ls.len() > LINES && ls[ls.len() - LINES..].iter().collect::<HashSet<_>>().len() <= MAX_DISTINCT_LINES
}

fn low_diversity(text: &[char]) -> bool {
    let w: String = replace_digits(tail(text, 12 * WORDS)).into_iter().collect();
    let w: Vec<&str> = w.split_whitespace().collect();
    w.len() > WORDS && w[w.len() - WORDS..].iter().collect::<HashSet<_>>().len() <= MAX_DISTINCT_WORDS
}

fn looping_chars(text: &[char]) -> bool {
    let u = replace_digits(tail(text, SHORT_WINDOW));
    for t in [u.clone(), collapse_ws(&u)] {
        if periodic(&t, 1, SHORT_MAX_UNIT, SHORT_MIN_REPEATS, SHORT_MIN_SPAN) {
            return true;
        }
    }
    let d = tail(text, DIGIT_RUN);
    if d.len() == DIGIT_RUN && d.iter().filter(|c| is_digit(**c)).count() * 10 >= 9 * DIGIT_RUN {
        return true;
    }
    let v = collapse_ws(&replace_digits(tail(text, LONG_WINDOW)));
    if periodic(&v, SHORT_MAX_UNIT + 1, LONG_MAX_UNIT, LONG_MIN_REPEATS, 0) {
        return true;
    }
    few_lines(text) || low_diversity(text)
}

/// True when the text ends in a loop.
pub fn looping(text: &str) -> bool {
    looping_chars(&text.chars().collect::<Vec<_>>())
}

/// Length in characters of the shortest prefix that already ends in the loop (found by bisection to
/// within 8 characters), or `None` when the text does not end in one.
pub fn loop_cut(text: &str) -> Option<usize> {
    let chars: Vec<char> = text.chars().collect();
    if !looping_chars(&chars) {
        return None;
    }
    let (mut lo, mut hi) = (0usize, chars.len());
    while hi - lo > 8 {
        let mid = (lo + hi) / 2;
        if looping_chars(&chars[..mid]) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    Some(hi)
}

/// `text[:loop_cut(text)]` when looping, else the text unchanged.
pub fn cut_loop(text: &str) -> String {
    match loop_cut(text) {
        Some(n) => text.chars().take(n).collect(),
        None => text.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn plain_reasoning_is_not_a_loop() {
        let text = "Let me work through this carefully. The evidence says the invoice was paid on March 3, \
                    which is before the due date of March 10. The criterion asks whether payment was on time, \
                    and it was. Option B matches. However, I should check the other options: A claims late \
                    payment, which is false; C claims no payment, which is false. So B.";
        assert!(!looping(text));
        assert_eq!(loop_cut(text), None);
        assert_eq!(cut_loop(text), text);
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
    fn repeated_unit_is_cut_after_first_repeats() {
        let head = "The answer is B because the payment preceded the due date.\n";
        let text = format!("{head}{}", "So the answer is B. ".repeat(30));
        assert!(looping(&text));
        let cut = loop_cut(&text).expect("loop");
        assert!(cut >= head.chars().count(), "reasoning is kept");
        assert!(cut < text.chars().count() / 2, "the loop is mostly dropped: {cut}");
        assert!(looping(&cut_loop(&text)), "the kept prefix still ends in the loop");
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
    fn endless_digits_and_shuffled_lines_and_words_loop() {
        assert!(looping(&format!("The value is {}", "1234567890".repeat(20))));
        let lines = ["A is likely", "B is likely", "C is unlikely"];
        let shuffled: String = (0..40).map(|i| format!("{}\n", lines[(i * 7 + i / 3) % 3])).collect();
        assert!(looping(&shuffled));
        let words = ["yes", "no", "maybe"];
        let text: String = (0..80).map(|i| format!("{} ", words[(i * 5 + i / 2) % 3])).collect();
        assert!(looping(&text));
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
    fn positions_are_characters_not_bytes() {
        let text = format!("é{}", "ü ".repeat(60));
        assert!(looping(&text));
        let cut = loop_cut(&text).expect("loop");
        assert_eq!(cut_loop(&text).chars().count(), cut);
    }
}
