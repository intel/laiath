// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Dump GGUF metadata for any model file. Used to verify Qwen3.5/3.6 compatibility.
//
// Usage:
//   cargo run -p laiath-core --release --bin inspect_gguf -- <path-to-gguf>

use laiath_core::model::gguf::{GgufFile, GgufValue};
use std::env;

fn main() -> anyhow::Result<()> {
    let path = env::args()
        .nth(1)
        .ok_or_else(|| anyhow::anyhow!("usage: inspect_gguf <path-to-gguf>"))?;

    let gguf = GgufFile::open(&path)?;
    println!("File: {path}");
    println!("Version: {}", gguf.version);
    println!("Tensors: {}", gguf.tensors.len());
    println!("KV pairs: {}\n", gguf.metadata.len());

    let interesting = [
        "general.architecture",
        "general.name",
        "general.basename",
        "general.type",
        "general.size_label",
        "general.quantization_version",
        "general.file_type",
    ];
    println!("=== Top-level metadata ===");
    for key in interesting {
        match gguf.metadata.get(key) {
            Some(GgufValue::String(s)) => println!("  {key} = \"{s}\""),
            Some(v) => println!("  {key} = {v:?}"),
            None => println!("  {key} = <missing>"),
        }
    }

    let arch = gguf
        .metadata
        .get("general.architecture")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    println!("\n=== Architecture-prefixed keys (\"{arch}.*\") ===");
    let mut keys: Vec<_> = gguf
        .metadata
        .keys()
        .filter(|k| k.starts_with(&format!("{arch}.")))
        .collect();
    keys.sort();
    for key in keys {
        let val = &gguf.metadata[key];
        match val {
            GgufValue::String(s) => println!("  {key} = \"{s}\""),
            GgufValue::U32(v) => println!("  {key} = {v} (u32)"),
            GgufValue::I32(v) => println!("  {key} = {v} (i32)"),
            GgufValue::U64(v) => println!("  {key} = {v} (u64)"),
            GgufValue::F32(v) => println!("  {key} = {v} (f32)"),
            GgufValue::Bool(v) => println!("  {key} = {v} (bool)"),
            GgufValue::Array(arr) => println!("  {key} = [array, len={}]", arr.len()),
            other => println!("  {key} = {other:?}"),
        }
    }

    println!("\n=== Tokenizer keys ===");
    let mut tk_keys: Vec<_> = gguf
        .metadata
        .keys()
        .filter(|k| k.starts_with("tokenizer."))
        .collect();
    tk_keys.sort();
    for key in tk_keys {
        let val = &gguf.metadata[key];
        match val {
            GgufValue::String(s) => {
                let preview: String = s.chars().take(60).collect();
                let trail = if s.chars().count() > 60 { "…" } else { "" };
                println!("  {key} = \"{preview}{trail}\"");
            }
            GgufValue::U32(v) => println!("  {key} = {v} (u32)"),
            GgufValue::Array(arr) => println!("  {key} = [array, len={}]", arr.len()),
            other => println!("  {key} = {other:?}"),
        }
    }

    println!("\n=== Global tensors (non-blk.*) ===");
    for t in gguf.tensors.iter().filter(|t| !t.name.starts_with("blk.")) {
        println!("  {}  dims={:?}  dtype={}", t.name, t.dims, t.dtype_name());
    }
    println!("\n=== blk.0.* tensor names ===");
    for t in gguf.tensors.iter().filter(|t| t.name.starts_with("blk.0.")) {
        println!("  {}  dims={:?}  dtype={}", t.name, t.dims, t.dtype_name());
    }
    println!("\n=== blk.3.* tensor names (first FA layer) ===");
    for t in gguf.tensors.iter().filter(|t| t.name.starts_with("blk.3.")) {
        println!("  {}  dims={:?}  dtype={}", t.name, t.dims, t.dtype_name());
    }

    for blk in ["blk.33.", "blk.34.", "blk.35.", "blk.39.", "blk.40."] {
        println!("\n=== {blk}* tensor names ===");
        for t in gguf.tensors.iter().filter(|t| t.name.starts_with(blk)) {
            println!("  {}  dims={:?}  dtype={}", t.name, t.dims, t.dtype_name());
        }
    }

    // Per-layer expert dtype summary — spot any layer whose MoE experts differ.
    println!("\n=== per-layer expert dtypes (gate/up/down) ===");
    for i in 0..41 {
        let g = gguf.tensors.iter().find(|t| t.name == format!("blk.{i}.ffn_gate_exps.weight"));
        let u = gguf.tensors.iter().find(|t| t.name == format!("blk.{i}.ffn_up_exps.weight"));
        let d = gguf.tensors.iter().find(|t| t.name == format!("blk.{i}.ffn_down_exps.weight"));
        if g.is_some() || u.is_some() || d.is_some() {
            println!("  blk.{i:>2}: gate={} up={} down={}",
                g.map(|t| t.dtype_name()).unwrap_or("-"),
                u.map(|t| t.dtype_name()).unwrap_or("-"),
                d.map(|t| t.dtype_name()).unwrap_or("-"));
        }
    }

    Ok(())
}
