// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Pure parts of the AutoThink path (no engine access): the think prompt, the prompt of the read-out
//! after a thought, the per-thought seed and how a finished thought is reported.

use laiath_model::tokenizer::ChatMessage;

use super::config::{AutoThink, THINK_OPEN};

/// A thought that reached its budget or looped is closed with this sentence, so the second read-out is told
/// that the thought was cut.
pub const CUT: &str = "\n\nI have to decide now with what I have worked out so far.\n</think>\n\n";
/// A thought that closed by itself is followed by the end of the think block.
pub const CLOSE: &str = "\n</think>\n\n";
/// The thought stops where the model closes the think block.
pub const STOP: &str = "</think>";
/// The engine refuses prompt + max_tokens over its context; keep this many tokens of margin.
pub const CONTEXT_MARGIN: usize = 64;
/// No thought when fewer tokens than this are left.
pub const MIN_ROOM: usize = 32;

/// Why a thought ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ended {
    /// The model closed its think block (or ended its turn).
    Closed,
    /// The token budget ran out first.
    Budget,
    /// The loop detector cut the thought.
    Loop,
}

/// The thinking prompt without the forced prefix: the chat template with thinking on, ending with the opened
/// think block. The thought (forced prefix first) is generated after it and the read-out after the thought starts
/// with it.
pub fn think_prompt(render: &dyn Fn(&[ChatMessage]) -> Result<String, String>, msgs: &[ChatMessage]) -> Result<String, String> {
    let mut text = render(msgs)?;
    if !text.trim_end().ends_with(THINK_OPEN.trim_end()) {
        text.push_str(THINK_OPEN);
    }
    Ok(text)
}

/// Seed of a question's thought: a fixed function of its prompt (the first 4 bytes, big-endian, of its fingerprint, `crypto::FINGERPRINT_ALG`), so a repeated request thinks the same thought on the same engine. Chunk `n` of the thought uses
/// `seed + 7919 * n`.
pub fn seed_of(prompt: &str) -> u64 {
    let d = laiath_model::crypto::fingerprint(prompt.as_bytes());
    u64::from(u32::from_be_bytes([d[0], d[1], d[2], d[3]]))
}

/// Seed of chunk number `round` of a thought.
pub fn chunk_seed(seed: u64, round: u64) -> u64 {
    (seed + 7919 * round) % (1u64 << 31)
}

/// The thought as the read-out sees it: forced prefix plus generated text, without think tags, trimmed.
pub fn clean_thought(auto: &AutoThink, generated: &str) -> String {
    format!("{}{generated}", auto.prefix)
        .replacen("<think>", "", 1)
        .replace("</think>", "")
        .trim()
        .to_string()
}

/// The prompt of the read-out after the thought: `base` + the last `tail_chars` characters of the thought
/// + the closing text (cut or closed).
pub fn read_prompt(auto: &AutoThink, base: &str, thought: &str, ended: Ended) -> String {
    let n = thought.chars().count();
    let seen: String = if auto.tail_chars > 0 && n > auto.tail_chars {
        format!("[...]\n{}", thought.chars().skip(n - auto.tail_chars).collect::<String>())
    } else {
        thought.to_string()
    };
    let close = if ended == Ended::Budget { CUT } else { CLOSE };
    format!("{base}{seen}{close}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decisions::readout::{mixture, retemper};

    macro_rules! t1 {
        ($($item:item)*) => {$(
            #[laiath_test_macros::laiath_test(
                wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
                model = "model-agnostic", feature = "none", exe = "laiath-api", api = "none",
                judgment = "deterministic-assert"
            )]
            #[test]
            $item
        )*};
    }

    fn close(a: f64, b: f64) {
        assert!((a - b).abs() <= 1e-12, "{a} vs {b}");
    }

    t1! {
        fn think_prompt_opens_the_think_block() {
            let opened = |_: &[ChatMessage]| Ok("<|im_start|>assistant\n<think>\n".to_string());
            assert_eq!(think_prompt(&opened, &[]).unwrap(), "<|im_start|>assistant\n<think>\n");
            let bare = |_: &[ChatMessage]| Ok("<|im_start|>assistant\n".to_string());
            assert_eq!(think_prompt(&bare, &[]).unwrap(), "<|im_start|>assistant\n<think>\n");
            let failing = |_: &[ChatMessage]| Err("no template".to_string());
            assert_eq!(think_prompt(&failing, &[]).unwrap_err(), "no template");
        }
    }

    t1! {
        fn read_prompt_closes_or_cuts_and_keeps_the_tail() {
            let mut a = AutoThink::release();
            let thought = clean_thought(&a, "B fits.\n</think>");
            assert_eq!(thought, "Let me work through this carefully, step by step.\nB fits.");
            assert_eq!(read_prompt(&a, "BASE", &thought, Ended::Closed), format!("BASE{thought}\n</think>\n\n"));
            assert_eq!(read_prompt(&a, "BASE", &thought, Ended::Loop), format!("BASE{thought}\n</think>\n\n"));
            assert_eq!(
                read_prompt(&a, "BASE", &thought, Ended::Budget),
                format!("BASE{thought}\n\nI have to decide now with what I have worked out so far.\n</think>\n\n")
            );
            a.tail_chars = 4;
            assert_eq!(read_prompt(&a, "BASE", "abcdefgh", Ended::Closed), "BASE[...]\nefgh\n</think>\n\n");
            a.tail_chars = 0;
            assert_eq!(read_prompt(&a, "BASE", "abcdefgh", Ended::Closed), "BASEabcdefgh\n</think>\n\n");
        }
    }

    t1! {
        fn seeds_are_stable_and_in_range() {
            assert_eq!(seed_of("abc"), seed_of("abc"));
            assert_ne!(seed_of("abc"), seed_of("abd"));
            // fingerprint (SHA-256) prefixes: "abc" = ba7816bf..., "" = e3b0c442...
            assert_eq!(seed_of("abc"), 0xba78_16bf);
            assert_eq!(seed_of(""), 0xe3b0_c442);
            assert_eq!(seed_of(&"a".repeat(1000)), 0x41ed_ece4);
            for r in 0..5 {
                assert!(chunk_seed(seed_of("x"), r) < (1 << 31));
            }
        }
    }

    t1! {
        fn retemper_and_mixture_match_the_package() {
            let p = [0.7, 0.2, 0.1];
            let r = retemper(&p, 0.9276, 1.0);
            close(r.iter().sum::<f64>(), 1.0);
            let e: Vec<f64> = p.iter().map(|v: &f64| v.powf(0.9276)).collect();
            let s: f64 = e.iter().sum();
            for (x, y) in r.iter().zip(e.iter().map(|v| v / s)) {
                close(*x, y);
            }
            assert!(retemper(&p, 1.0, 1.0).iter().zip(p).all(|(a, b)| (a - b).abs() < 1e-12));
            let m = mixture(&[1.0, 0.0], &[0.0, 1.0], 0.75);
            close(m[0], 0.25);
            close(m[1], 0.75);
            assert_eq!(mixture(&[0.3, 0.7], &[0.9, 0.1], 0.0), vec![0.3, 0.7]);
        }
    }
}
