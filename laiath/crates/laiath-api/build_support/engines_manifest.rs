// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// engines.toml rewriting for non-Windows targets (pure std; included by
// build.rs via `#[path]` and unit-testable standalone with
// `rustc --edition 2021 --test`).
//
// The checked-in manifest uses Windows cdylib names (`laiath_engine.dll`).
// For non-Windows targets each `path = "<stem>.dll"` value is rewritten to
// the target's cdylib naming (`lib<stem>.so` / `lib<stem>.dylib`).

#![allow(dead_code)]

/// Manifest text for `target_os` (`CARGO_CFG_TARGET_OS`, the build target).
pub fn manifest_for_target(text: &str, target_os: &str) -> String {
    match target_os {
        "windows" => text.to_owned(),
        "macos" | "ios" => rewrite_dll_paths(text, "dylib"),
        _ => rewrite_dll_paths(text, "so"),
    }
}

/// Rewrite every `path = "<dir/><stem>.dll"` line to
/// `path = "<dir/>lib<stem>.<suffix>"`. Line-based (no TOML dep) so the
/// manifest's comments and layout are preserved; the manifest format keeps
/// each engine's `path` as a single-line basic string. Other lines, and
/// `path` values not ending in `.dll`, are left untouched.
pub fn rewrite_dll_paths(text: &str, suffix: &str) -> String {
    let mut out = String::with_capacity(text.len() + 16);
    for line in text.split_inclusive('\n') {
        out.push_str(&rewrite_line(line, suffix).unwrap_or_else(|| line.to_owned()));
    }
    out
}

fn rewrite_line(line: &str, suffix: &str) -> Option<String> {
    let indent_len = line.len() - line.trim_start().len();
    let rest = line[indent_len..].strip_prefix("path")?;
    let rest = rest.trim_start().strip_prefix('=')?;
    let open = line.len() - rest.trim_start().len();
    let after_open = line[open..].strip_prefix('"')?;
    let close = after_open.find('"')?;
    let value = &after_open[..close];
    let stem_path = value.strip_suffix(".dll")?;
    let (dir, stem) = match stem_path.rfind(['/', '\\']) {
        Some(i) => (&stem_path[..=i], &stem_path[i + 1..]),
        None => ("", stem_path),
    };
    let tail = &after_open[close..]; // closing quote + anything after it
    Some(format!("{}\"{dir}lib{stem}.{suffix}{tail}", &line[..open]))
}

#[cfg(test)]
mod tests {
    use super::*;

    const DEFAULT: &str = include_str!("../../../engines.toml");

    #[test]
    fn default_manifest_linux() {
        let out = manifest_for_target(DEFAULT, "linux");
        assert!(out.contains("path = \"liblaiath_engine.so\""), "{out}");
        assert!(!out.contains("path = \"laiath_engine.dll\""));
    }

    #[test]
    fn default_manifest_macos() {
        let out = manifest_for_target(DEFAULT, "macos");
        assert!(out.contains("path = \"liblaiath_engine.dylib\""));
    }

    #[test]
    fn default_manifest_windows_identical() {
        assert_eq!(manifest_for_target(DEFAULT, "windows"), DEFAULT);
    }

    #[test]
    fn dir_prefixed() {
        assert_eq!(
            rewrite_dll_paths("path = \"dir/x.dll\"\n", "so"),
            "path = \"dir/libx.so\"\n"
        );
    }

    #[test]
    fn backslash_dir() {
        assert_eq!(
            rewrite_dll_paths("path = \"dir\\\\x.dll\"\n", "so"),
            "path = \"dir\\\\libx.so\"\n"
        );
    }

    #[test]
    fn non_dll_untouched() {
        let s = "path = \"libfoo.so\"\nname = \"a.dll\"\n";
        assert_eq!(rewrite_dll_paths(s, "so"), s);
    }

    #[test]
    fn comments_untouched() {
        let s = "# path = \"x.dll\"\n#   see laiath_engine.dll here\n";
        assert_eq!(rewrite_dll_paths(s, "so"), s);
    }

    #[test]
    fn indentation_preserved() {
        assert_eq!(
            rewrite_dll_paths("    path = \"x.dll\"\n", "dylib"),
            "    path = \"libx.dylib\"\n"
        );
    }

    #[test]
    fn crlf_preserved() {
        assert_eq!(
            rewrite_dll_paths("a = 1\r\npath = \"x.dll\"\r\nb = 2\r\n", "so"),
            "a = 1\r\npath = \"libx.so\"\r\nb = 2\r\n"
        );
    }
}
