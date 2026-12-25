// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Print the fingerprint (`crypto::FINGERPRINT_ALG`) of a GGUF's embedded `tokenizer.chat_template`
//! string, in the array-literal style used by `arches.rs`'s
//! `blessed_template_hashes` tables (see that fn's doc comment).
//!
//! Usage:
//!   cargo run -p laiath-model --bin print_gguf_embedded_template_hash -- <path.gguf>

use laiath_model::crypto;
use laiath_model::gguf::GgufFile;

fn main() {
    let path = std::env::args().nth(1).unwrap_or_else(|| {
        eprintln!("usage: print_gguf_embedded_template_hash <path.gguf>");
        std::process::exit(1);
    });

    let gguf = GgufFile::open(&path).unwrap_or_else(|e| {
        eprintln!("failed to open GGUF '{path}': {e}");
        std::process::exit(1);
    });

    let template = gguf.get_str("tokenizer.chat_template").unwrap_or_else(|e| {
        eprintln!("failed to read tokenizer.chat_template: {e}");
        std::process::exit(1);
    });

    let bytes = template.as_bytes();
    let hash: crypto::Fingerprint = crypto::fingerprint(bytes);

    println!("path: {path}");
    println!("template_len: {}", bytes.len());
    println!("fingerprint array literal:");
    print!("    [\n");
    for chunk in hash.chunks(8) {
        print!("        ");
        for b in chunk {
            print!("0x{b:02x}, ");
        }
        println!();
    }
    println!("    ],");
}
