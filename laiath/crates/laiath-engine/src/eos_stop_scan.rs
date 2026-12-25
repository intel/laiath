// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Static scan of every decode-site EOS-mask read/assignment (stop invariant S3).
//!
//! Reuse considered: no existing scan or shared stop fn exists (Grep of the
//! designated fn name over laiath/ was empty), so this module scans sources.
//! Decision 2026-10-28 (task prd): the production refactor and the S1/S2
//! property tests belong to the separate stop-semantics fix task.
//! Dropped by decision: `eos_stop_decision_property`,
//! `eos_stop_select_equals_argmax_off_mask`, `mutate_a5_positional_mask`
//! (no production fn to call; a test-local copy is a tautology) and
//! `eos_stop_mock_finish_reason_stop` (the mock hard-codes FinishReason::Stop).
//!
//! A site is a non-comment line containing the env var name, an assignment to
//! one of the mask flags, a `/*<flag>=*/` named argument, or the token
//! `eos_mask_min_tokens` (not on a `use` line). Rules (plan-v15-v12.md "V12
//! decision", revision 2), first match wins:
//! - `routed=no` triggers: env name outside the designated fn; a numeric
//!   literal >= 1 or an ALL_CAPS named const as threshold; the call result
//!   discarded (`let _ =`), floored (`.max(`/`.min(`) or used in arithmetic.
//! - R1 inside the designated fn `fn eos_mask_min_tokens`.
//! - R2 the call is the sole value (`= CALL;`, `x < CALL`, `CALL > 64`).
//! - R3 literal `false`/`0` only with pragma `// eos-mask-off: <reason, >= 10
//!   chars>` on the line or the previous line (printed `pragma=off`).
//! - R4 forward of a flag: a same-file local assigned on a routed line routes;
//!   a flag received as a parameter/field is `routed=no` unless the line has
//!   `// eos-mask-via-caller: <file:fn>` (printed `pragma=caller`).
//!
//! Lexer limits: tracks `/* */` block comments across lines (not nested) and
//! `"..."` strings per line (escape-aware, a string does not span lines);
//! `//` starts a comment only outside a string; char literals `'"'` are
//! skipped; raw strings (`r"..."`, `r#"..."#`) are NOT handled. Brace-tracked
//! `#[cfg(test)] mod ... { }` blocks are excluded as non-production (printed
//! `STOP_SITES_EXCLUDED test_mod_lines=<n>`); `#[cfg(test)] mod x;` is not.
//! This scanner is test-only code.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

const ENV_NAME: &str = "LAIATH_EOS_MASK_MIN_TOKENS";
const FLAGS: [&str; 4] = ["mask_eos", "mask_eos_flags", "draft_mask_eos", "eos_stop_suppressed"];
const DESIGNATED_FN: &str = "fn eos_mask_min_tokens";
const TOKEN: &str = "eos_mask_min_tokens";
const SELF_FILE: &str = "eos_stop_scan.rs";

#[derive(Debug, Clone)]
struct Site {
    file: String,
    line: usize,
    routed: bool,
    /// `off` or `caller` when a pragma routed the site.
    pragma: Option<&'static str>,
}

struct Scan {
    sites: Vec<Site>,
    excluded: usize,
}

fn is_ident(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// Returns `(flag, rhs)` when the line assigns one of the mask flags.
fn flag_assignment(line: &str) -> Option<(&'static str, String)> {
    for flag in FLAGS {
        let mut from = 0;
        while let Some(pos) = line[from..].find(flag) {
            let start = from + pos;
            let end = start + flag.len();
            from = end;
            if line[..start].chars().next_back().is_some_and(is_ident) {
                continue;
            }
            if line[end..].chars().next().is_some_and(is_ident) {
                continue;
            }
            let rest = line[end..].trim_start();
            if rest.starts_with('=') && !rest.starts_with("==") && !rest.starts_with("=>") {
                return Some((flag, rest[1..].to_string()));
            }
            // Struct-literal field init `flag: <expr>`; a bare type is a declaration.
            if let Some(after) = rest.strip_prefix(':') {
                let before = line[..start].trim_end();
                let typed_let = (before.ends_with("let") || before.ends_with("let mut")) && after.contains('=');
                if typed_let {
                    let eq = after.find('=').unwrap_or(0);
                    return Some((flag, after[eq + 1..].to_string()));
                }
                if !after.starts_with(':') && !is_bare_type(after) {
                    return Some((flag, after.to_string()));
                }
            }
        }
    }
    None
}

fn line_assigns_flag(line: &str) -> bool {
    flag_assignment(line).is_some()
}

fn is_bare_type(after_colon: &str) -> bool {
    let t = after_colon.trim().trim_end_matches([',', ')', '{', ';']).trim();
    t.is_empty()
        || t == "bool"
        || t.starts_with('&')
        || t.starts_with('[')
        || t.starts_with("Vec<")
        || t.starts_with("Option<")
}

struct Lexed {
    /// Non-comment text, string contents kept (env-name detection).
    code: String,
    /// Non-comment text, string contents blanked (structure / braces).
    skel: String,
    /// Comment text of this line (line + block comment parts).
    comment: String,
    /// Raw line carries a `/*<flag>=*/` named argument.
    named_arg: bool,
}

fn lex_line(raw: &str, in_block: &mut bool) -> Lexed {
    let named_arg = FLAGS.iter().any(|f| raw.contains(&format!("/*{f}=*/")));
    let chars: Vec<char> = raw.chars().collect();
    let (mut code, mut skel, mut comment) = (String::new(), String::new(), String::new());
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        let next = chars.get(i + 1).copied();
        if *in_block {
            if c == '*' && next == Some('/') {
                *in_block = false;
                i += 2;
                code.push(' ');
                skel.push(' ');
            } else {
                comment.push(c);
                i += 1;
            }
            continue;
        }
        if c == '/' && next == Some('*') {
            *in_block = true;
            i += 2;
            continue;
        }
        if c == '/' && next == Some('/') {
            comment.extend(chars[i..].iter());
            break;
        }
        if c == '"' {
            code.push('"');
            skel.push('"');
            i += 1;
            while i < chars.len() && chars[i] != '"' {
                if chars[i] == '\\' && i + 1 < chars.len() {
                    code.push(chars[i]);
                    skel.push(' ');
                    i += 1;
                }
                code.push(chars[i]);
                skel.push(' ');
                i += 1;
            }
            if i < chars.len() {
                code.push('"');
                skel.push('"');
                i += 1;
            }
            continue;
        }
        if c == '\'' {
            let close = if next == Some('\\') {
                (i + 2..chars.len()).find(|&j| chars[j] == '\'')
            } else if chars.get(i + 2) == Some(&'\'') {
                Some(i + 2)
            } else {
                None
            };
            if let Some(j) = close {
                for _ in i..=j {
                    code.push(' ');
                    skel.push(' ');
                }
                i = j + 1;
                continue;
            }
        }
        code.push(c);
        skel.push(c);
        i += 1;
    }
    Lexed { code, skel, comment, named_arg }
}

fn braces(s: &str) -> i64 {
    s.matches('{').count() as i64 - s.matches('}').count() as i64
}

fn contains_token(s: &str, tok: &str) -> bool {
    find_token(s, tok, 0).is_some()
}

fn find_token(s: &str, tok: &str, from: usize) -> Option<usize> {
    let mut at = from;
    while let Some(p) = s[at..].find(tok) {
        let start = at + p;
        let end = start + tok.len();
        let pre = s[..start].chars().next_back().is_some_and(is_ident);
        let post = s[end..].chars().next().is_some_and(is_ident);
        if !pre && !post {
            return Some(start);
        }
        at = end;
    }
    None
}

fn is_mod_open(skel_trim: &str) -> bool {
    let mut t = skel_trim;
    if let Some(r) = t.strip_prefix("pub(crate) ") {
        t = r;
    } else if let Some(r) = t.strip_prefix("pub ") {
        t = r;
    }
    t.starts_with("mod ") && t.contains('{')
}

fn pragma_off(comment: &str) -> bool {
    comment.find("eos-mask-off:").is_some_and(|p| comment[p + 13..].trim().chars().count() >= 10)
}

fn pragma_caller(comment: &str) -> bool {
    comment.find("eos-mask-via-caller:").is_some_and(|p| !comment[p + 20..].trim().is_empty())
}

fn tokens(s: &str) -> Vec<&str> {
    s.split(|c: char| !is_ident(c)).filter(|t| !t.is_empty()).collect()
}

/// A numeric literal >= 1 or an ALL_CAPS named const appears in the text.
fn has_threshold_literal(s: &str) -> bool {
    tokens(s).iter().any(|t| {
        let first = t.chars().next().unwrap_or(' ');
        if first.is_ascii_digit() {
            let digits: String = t.chars().take_while(|c| c.is_ascii_digit()).collect();
            digits.parse::<u64>().map_or(true, |v| v >= 1)
        } else {
            t.len() >= 2
                && first.is_ascii_uppercase()
                && t.chars().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')
        }
    })
}

/// The call is the sole value: not discarded, floored or used in arithmetic.
fn call_is_sole_value(rhs: &str) -> bool {
    let mut at = 0;
    while let Some(pos) = find_token(rhs, TOKEN, at) {
        let end = pos + TOKEN.len();
        let before = rhs[..pos].trim_end();
        if before.ends_with(".max(") || before.ends_with(".min(") || before.ends_with("let _ =") {
            return false;
        }
        if before.chars().next_back().is_some_and(|c| "+-*/%".contains(c)) {
            return false;
        }
        let Some(open) = rhs[end..].find('(').map(|o| end + o) else { return false };
        let mut depth = 0i64;
        let mut close = None;
        for (j, c) in rhs[open..].char_indices() {
            match c {
                '(' => depth += 1,
                ')' => {
                    depth -= 1;
                    if depth == 0 {
                        close = Some(open + j);
                        break;
                    }
                }
                _ => {}
            }
        }
        let Some(close) = close else { return false };
        let after = rhs[close + 1..].trim_start();
        if after.chars().next().is_some_and(|c| c == '.' || "+-*/%?".contains(c)) {
            return false;
        }
        at = close + 1;
    }
    true
}

fn let_ident(skel_trim: &str) -> Option<String> {
    let t = skel_trim.strip_prefix("let ")?;
    let t = t.strip_prefix("mut ").unwrap_or(t);
    let id: String = t.chars().take_while(|c| is_ident(*c)).collect();
    if id.is_empty() { None } else { Some(id) }
}

/// Classifies one site line. `locals` holds same-file names assigned on routed lines.
fn classify(lines: &[Lexed], i: usize, locals: &mut HashSet<String>) -> (bool, Option<&'static str>) {
    let l = &lines[i];
    if l.code.contains(ENV_NAME) {
        return (false, None);
    }
    let assign = flag_assignment(&l.skel);
    let mut rhs = assign.as_ref().map_or_else(|| l.skel.clone(), |(_, r)| r.clone());
    if rhs.trim().is_empty() {
        if let Some(n) = lines.get(i + 1) {
            rhs = n.skel.clone();
        }
    }
    let register = |locals: &mut HashSet<String>| {
        if let Some((f, _)) = &assign {
            locals.insert((*f).to_string());
        }
        if let Some(id) = let_ident(l.skel.trim()) {
            locals.insert(id);
        }
    };
    if contains_token(&rhs, TOKEN) {
        if call_is_sole_value(&rhs) {
            register(locals);
            return (true, None);
        }
        return (false, None);
    }
    let rhs_t = rhs.trim().trim_end_matches(|c| ";,{".contains(c)).trim();
    let prev_comment = if i > 0 { lines[i - 1].comment.as_str() } else { "" };
    if rhs_t == "false" || rhs_t == "0" {
        if pragma_off(&l.comment) || pragma_off(prev_comment) {
            register(locals);
            return (true, Some("off"));
        }
        return (false, None);
    }
    if has_threshold_literal(&rhs) {
        return (false, None);
    }
    if pragma_caller(&l.comment) {
        return (true, Some("caller"));
    }
    if tokens(&rhs).iter().any(|t| locals.contains(*t)) {
        register(locals);
        return (true, None);
    }
    (false, None)
}

fn scan(sources: &[(String, String)]) -> Scan {
    let mut out = Vec::new();
    let mut excluded = 0usize;
    for (path, text) in sources {
        if path.ends_with(SELF_FILE) {
            continue;
        }
        let mut in_block = false;
        let lines: Vec<Lexed> = text.lines().map(|raw| lex_line(raw, &mut in_block)).collect();
        let mut locals: HashSet<String> = HashSet::new();
        let mut pending_cfg_test = false;
        let mut excl_depth: Option<i64> = None;
        let mut depth: i64 = 0;
        let mut inside = false;
        for (i, l) in lines.iter().enumerate() {
            if let Some(d) = excl_depth {
                excluded += 1;
                let d = d + braces(&l.skel);
                excl_depth = if d <= 0 { None } else { Some(d) };
                continue;
            }
            let t = l.skel.trim();
            let mut mod_part: Option<&str> = None;
            if let Some(p) = t.find("#[cfg(test)]") {
                pending_cfg_test = true;
                mod_part = Some(t[p + 12..].trim());
            } else if pending_cfg_test && !t.is_empty() && !t.starts_with("#[") {
                mod_part = Some(t);
            }
            if let Some(m) = mod_part {
                if !m.is_empty() {
                    pending_cfg_test = false;
                    if is_mod_open(m) {
                        excluded += 1;
                        let d = braces(m);
                        excl_depth = if d > 0 { Some(d) } else { None };
                        continue;
                    }
                }
            }
            if !inside && l.skel.contains(DESIGNATED_FN) {
                inside = true;
                depth = 0;
            }
            let is_use = t.starts_with("use ") || t.starts_with("pub use ");
            let is_site = !is_use
                && (l.code.contains(ENV_NAME)
                    || line_assigns_flag(&l.skel)
                    || contains_token(&l.skel, TOKEN)
                    || l.named_arg);
            if is_site {
                let (routed, pragma) = if inside { (true, None) } else { classify(&lines, i, &mut locals) };
                out.push(Site { file: path.clone(), line: i + 1, routed, pragma });
            }
            if inside {
                depth += braces(&l.skel);
                if depth <= 0 && l.skel.contains('}') {
                    inside = false;
                }
            }
        }
    }
    Scan { sites: out, excluded }
}

fn scan_sites(sources: &[(String, String)]) -> Vec<Site> {
    scan(sources).sites
}

fn collect_rs(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            collect_rs(&p, out);
        } else if p.extension().is_some_and(|x| x == "rs") {
            out.push(p);
        }
    }
}

/// True when the tree at the manifest dir (baked, or $LAIATH_CRATES_DIR) is the one this exe was built from. A
/// prebuilt exe run on another box (nightly Kernel ULT) can find another checkout there.
fn own_tree() -> bool {
    let manifest = laiath_test_meta::manifest_dir!();
    let own = std::fs::read_to_string(manifest.join("src/eos_stop_scan.rs")).unwrap_or_default();
    if own != include_str!("eos_stop_scan.rs") {
        eprintln!("SKIP: source tree at {} is not the tree this test exe was built from", manifest.display());
        return false;
    }
    true
}

fn load_real_sources() -> Vec<(String, String)> {
    let manifest = laiath_test_meta::manifest_dir!();
    let roots = [manifest.join("src"), manifest.join("../laiath-engine-base/src/model")];
    let mut files = Vec::new();
    for r in &roots {
        collect_rs(r, &mut files);
    }
    files.sort();
    files
        .into_iter()
        .filter_map(|p| {
            let text = std::fs::read_to_string(&p).ok()?;
            let name = p.to_string_lossy().replace('\\', "/");
            Some((name, text))
        })
        .collect()
}

/// Scans the real tree, prints one line per site and the totals.
fn scan_real_tree() -> (usize, usize, usize) {
    let sources = load_real_sources();
    let result = scan(&sources);
    let sites = &result.sites;
    for s in sites {
        let pragma = s.pragma.map_or(String::new(), |p| format!(" pragma={p}"));
        println!("STOP_SITE {}:{} routed={}{}", s.file, s.line, if s.routed { "yes" } else { "no" }, pragma);
    }
    let yes = sites.iter().filter(|s| s.routed).count();
    let no = sites.len() - yes;
    println!("STOP_SITES total={} routed_yes={} routed_no={}", sites.len(), yes, no);
    println!("STOP_SITES_EXCLUDED test_mod_lines={}", result.excluded);
    for anchor in ["state.rs", "mtp_qwen.rs"] {
        assert!(
            sites.iter().any(|s| s.file.ends_with(anchor)),
            "anchor file {anchor} yields no stop site: the scan is vacuous"
        );
    }
    assert!(!sites.is_empty(), "no stop sites found: the scan is vacuous");
    let mask_file_no: Vec<_> = sites.iter().filter(|s| s.file.ends_with("model/eos_mask.rs") && !s.routed).collect();
    assert!(mask_file_no.is_empty(), "eos_mask.rs has routed=no site(s): {mask_file_no:?}");
    assert!(
        sites.iter().any(|s| s.file.ends_with("model/eos_mask.rs") && s.routed),
        "eos_mask.rs yields no routed site: the designated fn is not scanned"
    );
    (sites.len(), yes, no)
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
#[test]
fn eos_stop_sites_enumerated() {
    if !own_tree() {
        return;
    }
    scan_real_tree();
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
#[test]
fn eos_stop_sites_routed() {
    if std::env::var("LAIATH_STOP_SITES_STRICT").as_deref() != Ok("1") || !own_tree() {
        return;
    }
    let (_, _, no) = scan_real_tree();
    assert_eq!(no, 0, "{no} decode site(s) are not routed through eos_mask_min_tokens");
}

fn sites_of(src: &str) -> Vec<Site> {
    scan_sites(&[("synthetic.rs".to_string(), src.to_string())])
}

/// Every site of the synthetic source is routed=no and at least one exists.
fn assert_all_no(name: &str, src: &str) {
    let sites = sites_of(src);
    assert!(!sites.is_empty(), "{name}: no site found in {src:?}");
    assert!(sites.iter().all(|s| !s.routed), "{name}: expected routed=no: {sites:?}");
    println!("MUTANT-CAUGHT mutate_a5_{name}");
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
#[test]
fn mutate_a5_unrouted_site() {
    let src = format!(
        "fn eos_mask_min_tokens() -> u32 {{\n    std::env::var(\"{ENV_NAME}\").ok();\n    4\n}}\nfn other() {{\n    let v = std::env::var(\"{ENV_NAME}\");\n}}\n"
    );
    let sites = scan_sites(&[("synthetic.rs".to_string(), src)]);
    assert!(sites.len() >= 2, "{sites:?}");
    let (last, inside) = sites.split_last().unwrap();
    assert!(inside.iter().all(|s| s.routed && s.line <= 4), "inside reads must be routed=yes: {sites:?}");
    assert!(!last.routed && last.line == 6, "outside read must be routed=no: {sites:?}");
    println!("MUTANT-CAUGHT mutate_a5_unrouted_site");
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
#[test]
fn mutate_a5_field_init() {
    let init = "        mask_eos: generated_so_far < 4,";
    let decl = "    mask_eos: bool,";
    let decl2 = "    mask_eos_flags: &[bool],";
    let let_site = "    let mask_eos_flags: Vec<bool> = vec![];";
    assert!(line_assigns_flag(init), "field init must be a site");
    assert!(!line_assigns_flag(decl), "field declaration must not be a site");
    assert!(!line_assigns_flag(decl2), "slice declaration must not be a site");
    assert!(line_assigns_flag(let_site), "let with type and `=` must stay a site");
    let sites = scan_sites(&[("synthetic.rs".to_string(), format!("{init}\n{decl}\n"))]);
    assert_eq!(sites.len(), 1, "{sites:?}");
    assert!(!sites[0].routed, "{sites:?}");
    println!("MUTANT-CAUGHT mutate_a5_field_init");
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
#[test]
fn mutate_a5_inline_four() {
    assert_all_no("inline_four", "fn f() {\n    let mask_eos = gen_len < 4;\n}\n");
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
#[test]
fn mutate_a5_comment_ignored() {
    let src = format!("// let v = std::env::var(\"{ENV_NAME}\");\n/* mask_eos = 4; */\nfn f() {{}}\n");
    let sites = sites_of(&src);
    assert!(sites.is_empty(), "comments must not be sites: {sites:?}");
    println!("MUTANT-CAUGHT mutate_a5_comment_ignored");
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
#[test]
fn mutate_a5_call_result_discarded() {
    assert_all_no(
        "call_result_discarded",
        "fn f(a: &ModelArch) {\n    let _ = eos_mask_min_tokens(a);\n    let mask_eos = gen_len < 4;\n}\n",
    );
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
#[test]
fn mutate_a5_call_with_floor() {
    assert_all_no("call_with_floor", "fn f() {\n    let mask_eos = gen_len < eos_mask_min_tokens(&a).max(1);\n}\n");
    assert_all_no("call_with_floor", "fn f() {\n    let mask_eos = gen_len < eos_mask_min_tokens(&a) + 1;\n}\n");
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
#[test]
fn mutate_a5_named_const_threshold() {
    assert_all_no("named_const_threshold", "fn f() {\n    let mask_eos = gen_len < MASK_MIN_TOKENS;\n}\n");
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
#[test]
fn mutate_a5_literal_false_on_decode_site() {
    assert_all_no("literal_false_on_decode_site", "fn f() {\n    let mask_eos = false;\n}\n");
    let short = sites_of("fn f() {\n    // eos-mask-off: short\n    let mask_eos = false;\n}\n");
    assert!(short.iter().all(|s| !s.routed), "a reason under 10 chars must not route: {short:?}");
    let ok = sites_of("fn f() {\n    // eos-mask-off: probe never stops early\n    let mask_eos = false;\n}\n");
    assert!(ok.len() == 1 && ok[0].routed && ok[0].pragma == Some("off"), "pragma off must route: {ok:?}");
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
#[test]
fn mutate_a5_test_mod_env_ignored() {
    let src = format!("#[cfg(test)]\nmod tests {{\n    fn t() {{ std::env::var(\"{ENV_NAME}\").ok(); }}\n}}\n");
    let r = scan(&[("synthetic.rs".to_string(), src)]);
    assert!(r.sites.is_empty(), "test-mod env read must not be a site: {:?}", r.sites);
    assert!(r.excluded >= 3, "excluded count {}", r.excluded);
    println!("MUTANT-CAUGHT mutate_a5_test_mod_env_ignored");
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
#[test]
fn mutate_a5_non_test_mod_env_stays_no() {
    let src = format!("mod inner {{\n    fn t() {{ std::env::var(\"{ENV_NAME}\").ok(); }}\n}}\n");
    assert_all_no("non_test_mod_env_stays_no", &src);
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
#[test]
fn mutate_a5_block_comment() {
    let src = format!("/*\nlet v = std::env::var(\"{ENV_NAME}\");\nmask_eos = 4;\n*/\nlet ok = 1;\n");
    let sites = sites_of(&src);
    assert!(sites.is_empty(), "block comment must hide sites: {sites:?}");
    let after = format!("/* c */ let v = std::env::var(\"{ENV_NAME}\");\n");
    assert_all_no("block_comment", &after);
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
#[test]
fn mutate_a5_slash_in_string() {
    let src = format!("let u = \"http://x\"; let v = std::env::var(\"{ENV_NAME}\");\n");
    assert_all_no("slash_in_string", &src);
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
#[test]
fn mutate_a5_forward_local_unrouted() {
    assert_all_no("forward_local_unrouted", "fn f() {\n    let n = 4;\n    let mask_eos = n;\n}\n");
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
#[test]
fn mutate_a5_forward_param_no_pragma() {
    let bare = "fn g() {\n    call(/*mask_eos=*/ draft_mask_eos,\n    );\n}\n";
    assert_all_no("forward_param_no_pragma", bare);
    let tagged = "fn g() {\n    call(/*mask_eos=*/ draft_mask_eos, // eos-mask-via-caller: a.rs:f\n    );\n}\n";
    let sites = sites_of(tagged);
    assert!(sites.len() == 1 && sites[0].routed && sites[0].pragma == Some("caller"), "{sites:?}");
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
#[test]
fn routed_shapes_are_yes() {
    let src = "fn f(a: &ModelArch) {\n    let n = eos_mask_min_tokens(a);\n    let mask_eos = gen_len < n;\n    let m2 = gen_len < eos_mask_min_tokens(a);\n    let p = if eos_mask_min_tokens(a) > 64 { 1 } else { 0 };\n}\n";
    let sites = sites_of(src);
    assert!(sites.len() >= 3 && sites.iter().all(|s| s.routed), "{sites:?}");
}

/// Body of the fn whose signature line contains `sig`: text up to the next line that starts with
/// `    fn ` (same indent), or the end of the source.
fn fn_body<'a>(src: &'a str, sig: &str) -> Option<&'a str> {
    let start = src.find(sig)?;
    let rest = &src[start..];
    let end = rest[sig.len()..].find("\n    fn ").map_or(rest.len(), |e| e + sig.len());
    Some(&rest[..end])
}

/// Text of the statement starting at `head` up to its terminating `;`.
fn stmt_from<'a>(body: &'a str, head: &str) -> Option<&'a str> {
    let s = body.find(head)?;
    let e = body[s..].find(';')?;
    Some(&body[s..s + e])
}

/// RT-63 wiring checker over a state.rs text; Err names the first broken requirement.
fn check_eos_force_wiring(state_src: &str) -> Result<(), String> {
    let run = fn_body(state_src, "fn run_decode_step(").ok_or("no run_decode_step")?;
    let first = fn_body(state_src, "fn sample_first_decode_token(").ok_or("no sample_first_decode_token")?;
    let can_fast = stmt_from(run, "let can_fast").ok_or("no can_fast statement")?;
    if !can_fast.contains("device_mask_covers(") {
        return Err("can_fast lacks device_mask_covers(".into());
    }
    let call = stmt_from(run, "masked_stop_ids(").ok_or("run_decode_step lacks masked_stop_ids(")?;
    if !call.contains("generated_history.len()") || !call.contains("extra_stop_tokens()") {
        return Err("run_decode_step masked_stop_ids( call lacks generated_history.len() or extra_stop_tokens()".into());
    }
    if !run.contains("masked.contains(&eos)") {
        return Err("run_decode_step lacks masked.contains(&eos)".into());
    }
    if !run.contains("apply_stop_mask(") {
        return Err("run_decode_step lacks apply_stop_mask(".into());
    }
    if run.contains("eos_mask_min_tokens_for_model(") {
        return Err("run_decode_step still calls eos_mask_min_tokens_for_model(".into());
    }
    let fcall = stmt_from(first, "masked_stop_ids(").ok_or("sample_first_decode_token lacks masked_stop_ids(")?;
    if !fcall.contains("extra_stop_tokens()") {
        return Err("sample_first_decode_token masked_stop_ids( call lacks extra_stop_tokens()".into());
    }
    if !first.contains("apply_stop_mask(") {
        return Err("sample_first_decode_token lacks apply_stop_mask(".into());
    }
    if first.contains("first_token_masks_eos(") {
        return Err("sample_first_decode_token still calls first_token_masks_eos(".into());
    }
    Ok(())
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
#[test]
fn eos_force_wiring_routed() {
    if !own_tree() {
        return;
    }
    let manifest = laiath_test_meta::manifest_dir!();
    let src = std::fs::read_to_string(manifest.join("src/state.rs")).expect("read state.rs");
    if let Err(e) = check_eos_force_wiring(&src) {
        panic!("eos force wiring broken: {e}");
    }
}

/// Positive control: the pre-WP shape must be rejected, so the checker is not vacuous.
#[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
#[test]
fn eos_force_wiring_rejects_old_shape() {
    let old = "    fn sample_first_decode_token(\n        let m = first_token_masks_eos(&a, &b);\n    }\n    fn run_decode_step(\n        let eos = slot.eos_token_id;\n        let can_fast = matches!(slot.sampling, Sampling::Greedy)\n            && slot.grammar.is_none();\n        if can_fast {\n            let eos_mask_min = eos_mask_min_tokens_for_model(&a, &b);\n            let mask_eos = slot.generated_history.len() < eos_mask_min;\n        }\n    }\n    fn other() {}\n";
    assert!(check_eos_force_wiring(old).is_err(), "old shape was accepted: the checker is vacuous");
}
