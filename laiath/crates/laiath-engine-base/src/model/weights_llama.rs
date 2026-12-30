// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Llama-arch (dense, all full attention; MiniCPM5-2B) per-layer weight load.
//!
//! The llama GGUF converter permutes the HF q/k output rows so that
//! adjacent-pair RoPE applies. The engine has only the NEOX (rotate_half)
//! RoPE kernel, so `unpermute_qk_rows` restores the HF row order at load time,
//! on raw quant rows and before any SOA / K-quant shadow split (plan.md
//! Design 6.2, contract C-WEIGHTS).

#![cfg_attr(not(feature = "sycl"), allow(dead_code))]

/// GGUF row `h*hd + 2*i + j` (j in {0,1}, i < hd/2) moves to row
/// `h*hd + j*(hd/2) + i`. `bytes` is a row-major matrix of `n_head * head_dim`
/// quantized rows of `row_bytes` bytes each; a row is moved whole, so the
/// result holds for every block-quantized dtype.
pub(crate) fn unpermute_qk_rows(bytes: &[u8], n_head: usize, head_dim: usize, row_bytes: usize) -> Vec<u8> {
    assert!(head_dim % 2 == 0, "head_dim must be even, got {head_dim}");
    assert_eq!(
        bytes.len(),
        n_head * head_dim * row_bytes,
        "unpermute_qk_rows: {} bytes != n_head {n_head} * head_dim {head_dim} * row_bytes {row_bytes}",
        bytes.len()
    );
    let half = head_dim / 2;
    let mut out = vec![0u8; bytes.len()];
    for h in 0..n_head {
        for i in 0..half {
            for j in 0..2 {
                let src = h * head_dim + 2 * i + j;
                let dst = h * head_dim + j * half + i;
                out[dst * row_bytes..(dst + 1) * row_bytes]
                    .copy_from_slice(&bytes[src * row_bytes..(src + 1) * row_bytes]);
            }
        }
    }
    out
}

/// Tensor names one llama layer consists of (arena sizing + load).
pub(crate) fn llama_layer_tensor_names(i: usize) -> Vec<String> {
    let p = format!("blk.{i}");
    [
        "attn_norm.weight", "ffn_norm.weight",
        "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
        "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
    ]
    .iter()
    .map(|n| format!("{p}.{n}"))
    .collect()
}

#[cfg(feature = "sycl")]
mod load {
    use std::fs::File;

    use laiath_kernels::gpu::{DeviceArena, DeviceView};

    use super::unpermute_qk_rows;
    use crate::model::weights::{
        read_tensor_bytes_via_loader, tensor_dtype, DenseMlpWeights, FaWeights, LayerLoader,
    };

    /// One loaded llama layer (dense FFN, full attention, no q/k norm).
    pub(in crate::model) struct DenseFa {
        pub attn_norm: DeviceView<f32>,
        pub ffn_norm: DeviceView<f32>,
        pub fa: FaWeights,
        pub mlp: DenseMlpWeights,
    }

    /// Load a q/k projection with its rows un-permuted, routed to the arena
    /// its dtype selects (same routing as `LayerLoader::load_quant_split`).
    /// Also used by the muse-glimmer loader (its GGUF converter permutes q/k the same way).
    pub(in crate::model) fn load_unpermuted(
        ld: &LayerLoader,
        file: &mut File,
        arena: &mut DeviceArena,
        soa_arena: &mut DeviceArena,
        kq_arena: &mut DeviceArena,
        rel: &str,
        n_head: usize,
        head_dim: usize,
    ) -> Result<(DeviceView<u8>, u32), anyhow::Error> {
        let full = format!("{}.{}", ld.prefix, rel);
        let dtype = tensor_dtype(ld.gguf, &full);
        let raw = read_tensor_bytes_via_loader(ld, file, &full)?;
        let rows = n_head * head_dim;
        anyhow::ensure!(
            rows > 0 && raw.len() % rows == 0,
            "{full}: {} bytes not divisible into {rows} rows",
            raw.len()
        );
        let bytes = unpermute_qk_rows(&raw, n_head, head_dim, raw.len() / rows);
        let target = if dtype == 2 || dtype == 8 {
            soa_arena
        } else if dtype == 12 || dtype == 13 || dtype == 14 {
            kq_arena
        } else {
            arena
        };
        let view = target.alloc::<u8>(bytes.len())?;
        view.copy_from_host(&bytes)?;
        Ok((view, dtype))
    }

    /// Load layer `ld.prefix` of a `general.architecture == "llama"` GGUF.
    pub(in crate::model) fn load_llama_layer(
        ld: &LayerLoader,
        file: &mut File,
        arena: &mut DeviceArena,
        soa_arena: &mut DeviceArena,
        kq_arena: &mut DeviceArena,
    ) -> Result<DenseFa, anyhow::Error> {
        let u = |k: &str| ld.gguf.get_u32(&format!("llama.{k}")).map(|v| v as usize);
        let n_head = u("attention.head_count")?;
        let n_kv = u("attention.head_count_kv")?;
        let head_dim = u("attention.key_length").or_else(|_| {
            Ok::<usize, anyhow::Error>(u("embedding_length")? / n_head)
        })?;

        let attn_norm = ld.load_f32(file, arena, "attn_norm.weight")?;
        let ffn_norm = ld.load_f32(file, arena, "ffn_norm.weight")?;

        let (attn_q, attn_q_dtype) =
            load_unpermuted(ld, file, arena, soa_arena, kq_arena, "attn_q.weight", n_head, head_dim)?;
        let (attn_k, attn_k_dtype) =
            load_unpermuted(ld, file, arena, soa_arena, kq_arena, "attn_k.weight", n_kv, head_dim)?;
        let (attn_v, attn_v_dtype) = ld.load_quant_split(file, arena, soa_arena, kq_arena, "attn_v.weight")?;
        let (attn_output, attn_output_dtype) =
            ld.load_quant_split(file, arena, soa_arena, kq_arena, "attn_output.weight")?;
        let (gate, gate_dtype) = ld.load_quant_split(file, arena, soa_arena, kq_arena, "ffn_gate.weight")?;
        let (up, up_dtype) = ld.load_quant_split(file, arena, soa_arena, kq_arena, "ffn_up.weight")?;
        let (down, down_dtype) = ld.load_quant_split(file, arena, soa_arena, kq_arena, "ffn_down.weight")?;

        Ok(DenseFa {
            attn_norm,
            ffn_norm,
            fa: FaWeights {
                attn_q, attn_q_dtype,
                attn_k, attn_k_dtype,
                attn_v, attn_v_dtype,
                attn_output, attn_output_dtype,
                // Llama has no per-head q/k norm: empty views (never read).
                attn_q_norm: DeviceView::empty(),
                attn_k_norm: DeviceView::empty(),
                attn_q_soa: None, attn_k_soa: None, attn_v_soa: None,
                attn_output_soa: None,
                _soa_arenas: Vec::new(),
                attn_q_kq_soa: None, attn_k_kq_soa: None,
                attn_v_kq_soa: None, attn_output_kq_soa: None,
                _kq_soa_arenas: Vec::new(),
                // No separate attn_gate tensor on the llama arch: None keeps
                // attention off the MiniCPM5-MoE gated path (attention_qwen.rs).
                attn_gate: None, attn_gate_dtype: 0,
                attn_gate_soa: None, attn_gate_kq_soa: None,
            },
            mlp: DenseMlpWeights {
                gate, gate_dtype,
                up, up_dtype,
                down, down_dtype,
                gate_soa: None, up_soa: None, down_soa: None,
                _soa_arenas: Vec::new(),
                gate_kq_soa: None, up_kq_soa: None, down_kq_soa: None,
                _kq_soa_arenas: Vec::new(),
            },
        })
    }
}

#[cfg(feature = "sycl")]
pub(in crate::model) use load::load_llama_layer;
#[cfg(feature = "sycl")]
pub(in crate::model) use load::load_unpermuted;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::gguf::GgufFile;
    use std::path::PathBuf;

    const GGUF_FILE: &str = "MiniCPM5-2B-Q4_K_M.gguf";

    /// Locate the GGUF under `$LAIATH_GUARD_GGUF_DIR` (dir itself or a
    /// direct subdirectory). `None` when the env var is unset; panics when
    /// it is set but the file is absent.
    fn find_gguf() -> Option<PathBuf> {
        let dir = std::env::var_os("LAIATH_GUARD_GGUF_DIR").filter(|v| !v.is_empty())?;
        let dir = PathBuf::from(dir);
        let mut cands = vec![dir.join(GGUF_FILE)];
        if let Ok(rd) = std::fs::read_dir(&dir) {
            let mut subs: Vec<_> = rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
            subs.sort();
            cands.extend(subs.into_iter().map(|p| p.join(GGUF_FILE)));
        }
        Some(
            cands
                .into_iter()
                .find(|p| p.is_file())
                .unwrap_or_else(|| panic!("{GGUF_FILE} not found under '{}'", dir.display())),
        )
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn unpermute_qk_rows_roundtrip() {
        let (n_head, hd, row_bytes) = (16usize, 128usize, 144usize);
        let half = hd / 2;
        let rows = n_head * hd;
        // Each row is a distinct 144-byte pattern (row id in the first two bytes).
        let mut orig = vec![0u8; rows * row_bytes];
        for r in 0..rows {
            let row = &mut orig[r * row_bytes..(r + 1) * row_bytes];
            row[0] = (r & 0xff) as u8;
            row[1] = (r >> 8) as u8;
            for (b, v) in row.iter_mut().enumerate().skip(2) {
                *v = ((r * 31 + b * 17) % 251) as u8;
            }
        }
        // llama converter permutation (reshape(n_head, 2, hd/2).swapaxes(1, 2)):
        // new row (h, i, j) = old row (h, j, i).
        let mut permuted = vec![0u8; orig.len()];
        for h in 0..n_head {
            for j in 0..2 {
                for i in 0..half {
                    let old = h * hd + j * half + i;
                    let new = h * hd + 2 * i + j;
                    permuted[new * row_bytes..(new + 1) * row_bytes]
                        .copy_from_slice(&orig[old * row_bytes..(old + 1) * row_bytes]);
                }
            }
        }
        // Positive control: the permutation really changed the bytes, so an
        // identity "un-permute" could not pass the equality below.
        assert_ne!(permuted, orig, "converter permutation must differ from identity");
        let got = unpermute_qk_rows(&permuted, n_head, hd, row_bytes);
        assert!(got == orig, "unpermute_qk_rows(permute(W)) != W");
        // Known pair: GGUF row 1 (h0, i0, j1) -> row 64 of head 0.
        assert_eq!(&got[64 * row_bytes..65 * row_bytes], &permuted[row_bytes..2 * row_bytes]);
        println!("UNPERMUTE-ROUNDTRIP rows={rows} row_bytes={row_bytes} ok");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn llama_layer_tensor_names_and_dtypes() {
        let Some(path) = find_gguf() else {
            eprintln!("SKIP: gguf absent (LAIATH_GUARD_GGUF_DIR unset)");
            return;
        };
        let gguf = GgufFile::open(&path).expect("open GGUF header");
        let dtype = |n: &str| {
            let idx = *gguf.tensor_map.get(n).unwrap_or_else(|| panic!("tensor missing: {n}"));
            gguf.tensors[idx].dtype
        };
        for i in [0usize, 5, 41] {
            for n in llama_layer_tensor_names(i) {
                assert!(gguf.tensor_map.contains_key(&n), "missing {n}");
            }
        }
        assert_eq!(dtype("blk.0.attn_v.weight"), 14, "layer 0 attn_v must be Q6_K");
        assert_eq!(dtype("blk.5.attn_v.weight"), 12, "layer 5 attn_v must be Q4_K");
        assert!(
            !gguf.tensor_map.contains_key("blk.0.attn_q_norm.weight"),
            "llama has no attn_q_norm"
        );
        assert_eq!(dtype("output.weight"), 14, "untied output.weight must be Q6_K");
        println!("LLAMA-NAMES-OK layer0.attn_v=Q6_K layer5.attn_v=Q4_K no attn_q_norm");
    }

    fn cos(a: &[f64], b: &[f64]) -> f64 {
        let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
        for (x, y) in a.iter().zip(b) {
            ab += x * y;
            aa += x * x;
            bb += y * y;
        }
        ab / (aa.sqrt() * bb.sqrt() + 1e-30)
    }

    /// Dequantize a row-major Q4_K / Q6_K matrix to f64 rows.
    fn dequant_rows(bytes: &[u8], dtype: u32, rows: usize, cols: usize) -> Vec<Vec<f64>> {
        use laiath_model::reference::dequant::{dequantize_q4_k, dequantize_q6_k};
        #[allow(clippy::type_complexity)] // (block size, dequant fn) pair, local to this test helper
        let (blk, f): (usize, fn(&[u8], &mut [f64])) = match dtype {
            12 => (144, dequantize_q4_k),
            14 => (210, dequantize_q6_k),
            d => panic!("unsupported q/k dtype {d}"),
        };
        let row_bytes = cols / 256 * blk;
        assert_eq!(bytes.len(), rows * row_bytes);
        (0..rows)
            .map(|r| {
                let mut out = vec![0f64; cols];
                for b in 0..cols / 256 {
                    let s = r * row_bytes + b * blk;
                    f(&bytes[s..s + blk], &mut out[b * 256..(b + 1) * 256]);
                }
                out
            })
            .collect()
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn llama_qk_unpermute_matches_hf_rows() {
        use crate::model::safetensors::SafetensorsIndex;
        // Asset-dependent: skip when either env var is unset (CI unit stage);
        // V22 sets both, and a set-but-absent path still panics below / in find_gguf.
        let Some(hf_dir) = std::env::var_os("LAIATH_HF_DIR").filter(|v| !v.is_empty()).map(PathBuf::from) else {
            eprintln!("SKIP: HF dir absent (LAIATH_HF_DIR unset)");
            return;
        };
        let Some(gguf_path) = find_gguf() else {
            eprintln!("SKIP: gguf absent (LAIATH_GUARD_GGUF_DIR unset)");
            return;
        };
        let gguf = GgufFile::open(&gguf_path).expect("open GGUF");
        let n_head = gguf.get_u32("llama.attention.head_count").unwrap() as usize;
        let n_kv = gguf.get_u32("llama.attention.head_count_kv").unwrap() as usize;
        let hd = gguf.get_u32("llama.attention.key_length").unwrap() as usize;

        let single = hf_dir.join("model.safetensors");
        let mut st = if single.is_file() {
            SafetensorsIndex::load_single(&single).expect("load safetensors")
        } else {
            SafetensorsIndex::load_multi_shard(hf_dir.join("model.safetensors.index.json"))
                .expect("load sharded safetensors")
        };
        let mut file = std::fs::File::open(&gguf_path).unwrap();
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        let mut failures: Vec<String> = Vec::new();

        for layer in [0usize, 41] {
            for (proj, gname, heads) in [("q_proj", "attn_q", n_head), ("k_proj", "attn_k", n_kv)] {
                let name = format!("blk.{layer}.{gname}.weight");
                let idx = *gguf.tensor_map.get(&name).unwrap_or_else(|| panic!("missing {name}"));
                let info = &gguf.tensors[idx];
                let (cols, rows) = (info.dims[0] as usize, info.dims[1] as usize);
                assert_eq!(rows, heads * hd, "{name} rows");
                let nbytes = crate::model::weight_util::tensor_byte_size(info);
                let mut raw = vec![0u8; nbytes];
                {
                    use std::io::{Read, Seek, SeekFrom};
                    file.seek(SeekFrom::Start(gguf.tensor_data_offset(info))).unwrap();
                    file.read_exact(&mut raw).unwrap();
                }
                let fixed = unpermute_qk_rows(&raw, heads, hd, nbytes / rows);
                let w_fixed = dequant_rows(&fixed, info.dtype, rows, cols);
                let w_raw = dequant_rows(&raw, info.dtype, rows, cols);

                let hf_name = format!("model.layers.{layer}.self_attn.{proj}.weight");
                let hf_bf16 = st.read_tensor_bf16(&hf_name).unwrap_or_else(|e| panic!("{hf_name}: {e}"));
                assert_eq!(hf_bf16.len(), rows * cols, "{hf_name} size");
                let hf_rows: Vec<Vec<f64>> = hf_bf16
                    .chunks_exact(cols)
                    .map(|r| r.iter().map(|&b| f32::from_bits((b as u32) << 16) as f64).collect())
                    .collect();

                let half = hd / 2;
                // Under the llama-converter permutation, raw GGUF row r = (h, 2i+j)
                // holds HF row (h, j*half+i). Rows with old(r) == r (o == 0 and
                // o == hd-1) are not moved and are left out of the raw-order stats.
                let old = |r: usize| {
                    let (h, o) = (r / hd, r % hd);
                    h * hd + (o % 2) * half + o / 2
                };
                let nrm = |m: &[Vec<f64>]| m.iter().map(|v| dot(v, v).sqrt()).collect::<Vec<f64>>();
                let (n_hf, n_fix, n_raw) = (nrm(&hf_rows), nrm(&w_fixed), nrm(&w_raw));

                // Per-head cosine (the case's "per-head row cosine"): all rows of a
                // head flattened into one vector. Unpermuted: every row; raw order:
                // moved rows only, |cos| so an anti-correlated head also counts.
                let mut unperm_min = f64::INFINITY;
                let mut raw_max = f64::NEG_INFINITY;
                // Row-level diagnostics.
                let mut row_unperm_min = f64::INFINITY;
                let (mut row_raw_max, mut row_raw_max_at) = (f64::NEG_INFINITY, 0usize);
                let (mut row_raw_sum, mut moved) = (0f64, 0usize);
                // Argmax rule: within the head, which HF row is each row closest to?
                let (mut self_match, mut raw_ident, mut raw_perm) = (0usize, 0usize, 0usize);
                // Pair structure (Q: is the GGUF permuted?): mean |cos| of row pairs.
                let (mut hf_adj, mut hf_half, mut gg_adj) = (0f64, 0f64, 0f64);
                for h in 0..heads {
                    let base = h * hd;
                    let (mut fx_d, mut fx_a, mut fx_b) = (0f64, 0f64, 0f64);
                    let (mut rw_d, mut rw_a, mut rw_b) = (0f64, 0f64, 0f64);
                    for r in base..base + hd {
                        let d = dot(&w_fixed[r], &hf_rows[r]);
                        fx_d += d;
                        fx_a += n_fix[r] * n_fix[r];
                        fx_b += n_hf[r] * n_hf[r];
                        row_unperm_min = row_unperm_min.min(d / (n_fix[r] * n_hf[r] + 1e-30));
                        let best = |w: &[f64], nw: f64| {
                            (base..base + hd)
                                .map(|c| (c, dot(w, &hf_rows[c]) / (nw * n_hf[c] + 1e-30)))
                                .fold((base, f64::NEG_INFINITY), |a, b| if b.1 > a.1 { b } else { a })
                                .0
                        };
                        if best(&w_fixed[r], n_fix[r]) == r {
                            self_match += 1;
                        }
                        if old(r) != r {
                            let dr = dot(&w_raw[r], &hf_rows[r]);
                            rw_d += dr;
                            rw_a += n_raw[r] * n_raw[r];
                            rw_b += n_hf[r] * n_hf[r];
                            let c = dr / (n_raw[r] * n_hf[r] + 1e-30);
                            row_raw_sum += c;
                            moved += 1;
                            if c > row_raw_max {
                                (row_raw_max, row_raw_max_at) = (c, r);
                            }
                            let b = best(&w_raw[r], n_raw[r]);
                            raw_ident += usize::from(b == r);
                            raw_perm += usize::from(b == old(r));
                        }
                    }
                    unperm_min = unperm_min.min(fx_d / (fx_a.sqrt() * fx_b.sqrt() + 1e-30));
                    raw_max = raw_max.max((rw_d / (rw_a.sqrt() * rw_b.sqrt() + 1e-30)).abs());
                    for i in 0..half {
                        hf_adj += cos(&hf_rows[base + 2 * i], &hf_rows[base + 2 * i + 1]).abs();
                        hf_half += cos(&hf_rows[base + i], &hf_rows[base + i + half]).abs();
                        gg_adj += cos(&w_raw[base + 2 * i], &w_raw[base + 2 * i + 1]).abs();
                    }
                }
                let npairs = (heads * half) as f64;
                let self_rate = self_match as f64 / rows as f64;
                let ident_rate = raw_ident as f64 / moved as f64;
                let perm_rate = raw_perm as f64 / moved as f64;
                println!(
                    "QK-ORACLE layer={layer} unpermuted_min_cos={unperm_min:.5} raw_max_cos={raw_max:.5} tensor={gname} \
                     row_unperm_min_cos={row_unperm_min:.5} row_raw_mean_cos={:.5} row_raw_max_cos={row_raw_max:.5} \
                     (gguf row {row_raw_max_at} = hf row {}) self_match={self_rate:.4} raw_identity_match={ident_rate:.4} \
                     raw_perm_match={perm_rate:.4} moved_rows={moved}",
                    row_raw_sum / moved as f64,
                    old(row_raw_max_at)
                );
                println!(
                    "QK-PAIRS layer={layer} tensor={gname} hf_adjacent_abs_cos={:.4} hf_half_abs_cos={:.4} \
                     gguf_adjacent_abs_cos={:.4}",
                    hf_adj / npairs,
                    hf_half / npairs,
                    gg_adj / npairs
                );
                // V22 threshold: per-head cosine >= 0.99 after un-permute, < 0.9 in raw order.
                if unperm_min < 0.99 {
                    failures.push(format!("{name}: per-head unpermuted_min_cos {unperm_min} < 0.99"));
                }
                if raw_max >= 0.9 {
                    failures.push(format!("{name}: per-head raw_max_cos {raw_max} >= 0.9; control vacuous"));
                }
                // Argmax control: the two row-order hypotheses predict 1.0 vs 0.0 for
                // each rate, so 0.99 / 0.05 leave a margin on both sides.
                if self_rate < 0.99 || perm_rate < 0.99 {
                    failures.push(format!("{name}: self_match {self_rate} / raw_perm_match {perm_rate} < 0.99"));
                }
                if ident_rate > 0.05 {
                    failures.push(format!("{name}: raw_identity_match {ident_rate} > 0.05; GGUF rows not permuted?"));
                }
            }
        }
        assert!(failures.is_empty(), "QK oracle failures:\n{}", failures.join("\n"));
    }
}
