// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Debug-only DropKV eviction emulation (Gate v2, plan.md C-10 / C-11).
//!
//! Off unless `LAIATH_DEBUG_DROPKV_KEEP=<dir>` is set. At prefill complete of
//! an AR request the engine host-copies the kept K/V rows of every (FA layer,
//! KV head) set to rows [0, B) of the same paged blocks, poisons the V rows
//! [B, n) with a finite bf16 value, and shifts `session.pos` /
//! `mrope_position_delta` so `pos + mrope_position_delta` is unchanged.
//!
//! The helpers below are pure (host-testable without `sycl`); the
//! `#[cfg(feature = "sycl")]` apply fn only issues the copies they plan.

use std::path::Path;

/// Finite bf16 poison written to V rows [B, n) (= 9984.0, RT-31).
pub const EMU_POISON_BF16: u16 = 0x461C;

/// Parsed + validated `keep_meta.json`.
#[derive(Debug, Clone)]
pub struct KeepMeta {
    pub n_tokens: usize,
    pub budget_tokens: usize,
    pub fa_layers: Vec<usize>,
    pub n_kv: usize,
    pub variant: String,
    pub probe: String,
}

/// A validated keep set: `rows[layer_idx][g]` = B source token indices.
#[derive(Debug, Clone)]
pub struct KeepSet {
    pub meta: KeepMeta,
    pub rows: Vec<Vec<Vec<i32>>>,
}

/// Why the hook skipped (state unchanged). `reason` is one of
/// `len-mismatch | missing | invalid`; `probe` is `-` when unknown.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmuSkip {
    pub probe: String,
    pub reason: &'static str,
}

fn ident_ok(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 32
        && s.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-')
}

/// Read and validate the C-10 keep files in `dir` for a prompt of
/// `prompt_len` tokens.
pub fn emu_load_keep(dir: &Path, prompt_len: usize) -> Result<KeepSet, EmuSkip> {
    let skip = |probe: &str, reason: &'static str| EmuSkip { probe: probe.to_string(), reason };
    let meta_txt = std::fs::read_to_string(dir.join("keep_meta.json")).map_err(|_| skip("-", "missing"))?;
    let v: serde_json::Value = serde_json::from_str(&meta_txt).map_err(|_| skip("-", "invalid"))?;
    let probe = v.get("probe").and_then(|x| x.as_str()).unwrap_or("-").to_string();
    let pr = if ident_ok(&probe) { probe.as_str() } else { "-" };
    let get_u = |k: &str| v.get(k).and_then(|x| x.as_u64()).map(|x| x as usize);
    let variant = v.get("variant").and_then(|x| x.as_str()).unwrap_or("").to_string();
    let layers: Option<Vec<usize>> = v
        .get("fa_layers")
        .and_then(|x| x.as_array())
        .and_then(|a| a.iter().map(|e| e.as_u64().map(|e| e as usize)).collect());
    let (Some(n), Some(b), Some(n_kv), Some(fa_layers)) =
        (get_u("n_tokens"), get_u("budget_tokens"), get_u("n_kv"), layers)
    else {
        return Err(skip(pr, "invalid"));
    };
    if pr == "-" || !ident_ok(&variant) || fa_layers.is_empty() || n_kv == 0 {
        return Err(skip(pr, "invalid"));
    }
    if n != prompt_len {
        return Err(skip(pr, "len-mismatch"));
    }
    if b == 0 || b > n {
        return Err(skip(pr, "invalid"));
    }
    let mut rows = Vec::with_capacity(fa_layers.len());
    let mut seen = vec![false; n];
    for &l in &fa_layers {
        let bytes = std::fs::read(dir.join(format!("keep_L{l:02}.i32"))).map_err(|_| skip(pr, "missing"))?;
        if bytes.len() != n_kv * b * 4 {
            return Err(skip(pr, "invalid"));
        }
        let all: Vec<i32> = bytes
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let mut sets = Vec::with_capacity(n_kv);
        for g in 0..n_kv {
            let row = &all[g * b..(g + 1) * b];
            seen.iter_mut().for_each(|s| *s = false);
            for &t in row {
                if t < 0 || (t as usize) >= n || std::mem::replace(&mut seen[t as usize], true) {
                    return Err(skip(pr, "invalid"));
                }
            }
            sets.push(row.to_vec());
        }
        rows.push(sets);
    }
    Ok(KeepSet {
        meta: KeepMeta { n_tokens: n, budget_tokens: b, fa_layers, n_kv, variant, probe },
        rows,
    })
}

/// Copy plan for the first `n_rows` logical rows of a slab addressed through
/// `block_table` (never assumes contiguous ids). Each entry is
/// `(dev_word_off, host_word_off, words)`; `dev_word_off` is relative to the
/// rank slab base. Returns an empty plan if the table is too short or holds a
/// negative id.
pub fn emu_block_copies(
    block_table: &[i32],
    n_rows: usize,
    page_size: usize,
    row_words: usize,
) -> Vec<(usize, usize, usize)> {
    let nblk = n_rows.div_ceil(page_size);
    if nblk > block_table.len() || block_table[..nblk].iter().any(|&b| b < 0) {
        return Vec::new();
    }
    (0..nblk)
        .map(|i| {
            let rows = page_size.min(n_rows - i * page_size);
            (
                block_table[i] as usize * page_size * row_words,
                i * page_size * row_words,
                rows * row_words,
            )
        })
        .collect()
}

/// Build the post-eviction logical buffer of one slab (`[n, n_kv*head_dim]`
/// words): rows [0, B) of head g = source row `keep[g][i]`; with
/// `poison = Some(w)` every word of rows [B, n) is `w` (V slab), with `None`
/// rows [B, n) stay as in `src` (K slab).
pub fn emu_gather_rows(
    src: &[u16],
    n: usize,
    n_kv: usize,
    head_dim: usize,
    keep: &[Vec<i32>],
    poison: Option<u16>,
) -> Vec<u16> {
    let rw = n_kv * head_dim;
    let mut out = src[..n * rw].to_vec();
    let b = keep[0].len();
    for (g, keep_g) in keep.iter().enumerate().take(n_kv) {
        for (i, &kv) in keep_g.iter().enumerate().take(b) {
            let s = kv as usize * rw + g * head_dim;
            let d = i * rw + g * head_dim;
            out[d..d + head_dim].copy_from_slice(&src[s..s + head_dim]);
        }
        if let Some(p) = poison {
            for i in b..n {
                let d = i * rw + g * head_dim;
                out[d..d + head_dim].fill(p);
            }
        }
    }
    out
}

/// D-2: `pos -= n - b; mrope_position_delta += n - b`.
pub fn emu_shift_pos(pos: &mut usize, delta: &mut i64, n: usize, b: usize) {
    *pos -= n - b;
    *delta += (n - b) as i64;
}

/// Env hook entry: load + apply, printing the `DROPKV_EMU` line. `Ok(())`
/// also covers a skip (state unchanged). `Err` only after the first H2D
/// (RT-45), which must fail the request.
#[cfg(feature = "sycl")]
pub fn emu_run(
    dir: &Path,
    req_id: u64,
    gc: &crate::model::session_cache::GpuSessionCache,
    session: &mut crate::cache::Session,
    n_kv: usize,
    head_dim: usize,
) -> Result<(), anyhow::Error> {
    let t0 = std::time::Instant::now();
    let n = session.pos;
    let skip = |e: EmuSkip| {
        eprintln!("DROPKV_EMU skip req={} probe={} reason={}", req_id, e.probe, e.reason);
    };
    let keep = match emu_load_keep(dir, n) {
        Ok(k) => k,
        Err(e) => {
            skip(e);
            return Ok(());
        }
    };
    let pr = keep.meta.probe.clone();
    let invalid = || EmuSkip { probe: pr.clone(), reason: "invalid" };
    let rw = n_kv * head_dim;
    let page = gc.page_size;
    let (Some(backing), Some(tables)) = (gc.fa_backing.as_ref(), gc.fa_block_tables.as_ref()) else {
        skip(invalid());
        return Ok(());
    };
    if !gc.kv_is_bf16 || page == 0 || keep.meta.n_kv != n_kv {
        skip(invalid());
        return Ok(());
    }
    // Plan everything before the first copy; any failure here is a skip.
    let b = keep.meta.budget_tokens;
    let mut plans = Vec::with_capacity(keep.rows.len());
    for &l in &keep.meta.fa_layers {
        let ok = l < gc.layer_map.len() && gc.layer_map[l].0 == crate::model::weights::LayerType::FullAttention;
        if !ok {
            skip(invalid());
            return Ok(());
        }
        let r = gc.sub_idx(l);
        let (Some(tab), true) = (tables.get(r), r < backing.num_layers) else {
            skip(invalid());
            return Ok(());
        };
        let d2h = emu_block_copies(tab, n, page, rw);
        let h2d_k = emu_block_copies(tab, b, page, rw);
        if d2h.is_empty() || h2d_k.is_empty() || backing.kv_stride_for(r) != rw {
            skip(invalid());
            return Ok(());
        }
        plans.push((r, d2h, h2d_k));
    }
    let copy = |rc: i32, what: &str, r: usize| -> Result<(), anyhow::Error> {
        if rc != 0 {
            anyhow::bail!("dropkv_emu: {what} rc={rc} rank={r}");
        }
        Ok(())
    };
    let mut first_h2d_done = false;
    for (li, (r, d2h, h2d_k)) in plans.iter().enumerate() {
        let r = *r;
        let mut host_k = vec![0u16; n * rw];
        let mut host_v = vec![0u16; n * rw];
        for &(dev, host, words) in d2h {
            let bytes = (words * 2) as i64;
            let rc = unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_d2h(
                    host_k[host..].as_mut_ptr() as *mut u8,
                    backing.k_mut_ptr(r).add(dev) as *const u8,
                    bytes,
                )
            };
            if rc != 0 && !first_h2d_done {
                skip(invalid());
                return Ok(());
            }
            copy(rc, "K d2h", r)?;
            let rc = unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_d2h(
                    host_v[host..].as_mut_ptr() as *mut u8,
                    backing.v_mut_ptr(r).add(dev) as *const u8,
                    bytes,
                )
            };
            if rc != 0 && !first_h2d_done {
                skip(invalid());
                return Ok(());
            }
            copy(rc, "V d2h", r)?;
        }
        let new_k = emu_gather_rows(&host_k, n, n_kv, head_dim, &keep.rows[li], None);
        let new_v = emu_gather_rows(&host_v, n, n_kv, head_dim, &keep.rows[li], Some(EMU_POISON_BF16));
        // K: rows [0, B) only. V: rows [0, n) (gathered + poison), same table.
        let h2d_v = if b < n { emu_block_copies(&tables[r], n, page, rw) } else { h2d_k.clone() };
        first_h2d_done = true;
        for &(dev, host, words) in h2d_k {
            let rc = unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_h2d(
                    backing.k_mut_ptr(r).add(dev) as *mut u8,
                    new_k[host..].as_ptr() as *const u8,
                    (words * 2) as i64,
                )
            };
            copy(rc, "K h2d", r)?;
        }
        for &(dev, host, words) in &h2d_v {
            let rc = unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_h2d(
                    backing.v_mut_ptr(r).add(dev) as *mut u8,
                    new_v[host..].as_ptr() as *const u8,
                    (words * 2) as i64,
                )
            };
            copy(rc, "V h2d", r)?;
        }
    }
    emu_shift_pos(&mut session.pos, &mut session.mrope_position_delta, n, b);
    eprintln!(
        "DROPKV_EMU applied req={} probe={} n={} kept={} sets={} variant={} pos_after={} rope_next={} ms={}",
        req_id,
        keep.meta.probe,
        n,
        b,
        keep.meta.fa_layers.len() * n_kv,
        keep.meta.variant,
        session.pos,
        session.pos as i64 + session.mrope_position_delta,
        t0.elapsed().as_millis()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmpdir(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("dropkv_emu_{}_{}", name, std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[allow(clippy::too_many_arguments)] // test fixture writer; each arg is one meta field
    fn write_keep(d: &Path, n: usize, b: usize, layers: &[usize], n_kv: usize, rows: &dyn Fn(usize, usize) -> Vec<i32>, meta_n: usize, probe: &str) {
        let meta = serde_json::json!({
            "n_tokens": meta_n, "budget_tokens": b, "fa_layers": layers,
            "n_kv": n_kv, "variant": "kvhead", "probe": probe,
        });
        std::fs::write(d.join("keep_meta.json"), meta.to_string()).unwrap();
        for &l in layers {
            let mut bytes = Vec::new();
            for g in 0..n_kv {
                for t in rows(l, g) {
                    bytes.extend_from_slice(&t.to_le_bytes());
                }
            }
            std::fs::write(d.join(format!("keep_L{l:02}.i32")), bytes).unwrap();
        }
        let _ = n;
    }

    fn good(_l: usize, g: usize) -> Vec<i32> {
        (0..4).map(|i| (i * 2 + g as i32 % 2).min(15)).collect::<Vec<_>>()
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="dropkv", exe="none",
        api="none", judgment="deterministic-assert",
    )]
    #[test]
    fn dropkv_emu_keep_file_validation() {
        let layers = [3usize, 7];
        let d = tmpdir("val");
        let reason = |r: Result<KeepSet, EmuSkip>| r.err().map(|e| (e.reason, e.probe));
        // valid; probe round-trips
        write_keep(&d, 16, 4, &layers, 2, &|l, g| good(l, g), 16, "p-A_1");
        let k = emu_load_keep(&d, 16).unwrap();
        assert_eq!(k.meta.probe, "p-A_1");
        assert_eq!(k.meta.variant, "kvhead");
        assert_eq!(k.rows.len(), 2);
        assert_eq!(k.rows[1][1], good(7, 1));
        // meta n_tokens != prompt_len
        assert_eq!(reason(emu_load_keep(&d, 17)), Some(("len-mismatch", "p-A_1".to_string())));
        write_keep(&d, 16, 4, &layers, 2, &|l, g| good(l, g), 15, "p1");
        assert_eq!(reason(emu_load_keep(&d, 16)).unwrap().0, "len-mismatch");
        // duplicate index
        write_keep(&d, 16, 4, &layers, 2, &|_, _| vec![0, 1, 1, 5], 16, "p1");
        assert_eq!(reason(emu_load_keep(&d, 16)).unwrap().0, "invalid");
        // index outside [0, n)
        write_keep(&d, 16, 4, &layers, 2, &|_, g| vec![0, 1, 2, if g == 1 { 16 } else { 3 }], 16, "p1");
        assert_eq!(reason(emu_load_keep(&d, 16)).unwrap().0, "invalid");
        write_keep(&d, 16, 4, &layers, 2, &|_, _| vec![-1, 1, 2, 3], 16, "p1");
        assert_eq!(reason(emu_load_keep(&d, 16)).unwrap().0, "invalid");
        // row length != budget_tokens
        write_keep(&d, 16, 4, &layers, 2, &|_, _| vec![0, 1, 2], 16, "p1");
        assert_eq!(reason(emu_load_keep(&d, 16)).unwrap().0, "invalid");
        // bad probe id
        write_keep(&d, 16, 4, &layers, 2, &|l, g| good(l, g), 16, "bad probe!");
        assert_eq!(reason(emu_load_keep(&d, 16)), Some(("invalid", "-".to_string())));
        // missing layer file / missing dir
        write_keep(&d, 16, 4, &layers, 2, &|l, g| good(l, g), 16, "p1");
        std::fs::remove_file(d.join("keep_L07.i32")).unwrap();
        assert_eq!(reason(emu_load_keep(&d, 16)).unwrap().0, "missing");
        assert_eq!(reason(emu_load_keep(&d.join("nope"), 16)), Some(("missing", "-".to_string())));
        let _ = std::fs::remove_dir_all(&d);
    }

    fn src_val(layer: usize, kv: u16, t: usize, c: usize) -> u16 {
        // never equals the poison
        let h = (layer * 7919 + t * 31 + c * 17) as u16 ^ kv;
        if h == EMU_POISON_BF16 { 1 } else { h }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="dropkv", exe="none",
        api="none", judgment="deterministic-assert",
    )]
    #[test]
    fn dropkv_emu_gather_and_rope_shift() {
        let (n_kv, hd) = (4usize, 256usize);
        let rw = n_kv * hd;
        for &n in &[4000usize, 32000] {
            let b = (n as f64 * 0.25).ceil() as usize;
            for layer in 0..16usize {
                let sel = |_g: usize| -> Vec<i32> {
                    // ascending, distinct, contains [n-8, n); identical for every head (the
                    // former `(g % 2) * 0` per-head term was always zero)
                    let m = b - 8;
                    let mut v: Vec<i32> = (0..m).map(|i| ((i * (n - 8)) / m) as i32).collect();
                    v.extend((n - 8..n).map(|t| t as i32));
                    v
                };
                // heads 0,1 reversed identity prefix is not possible at B<n; use identity in a
                // separate check below; here: selector rows, one head reversed order.
                let mut keep: Vec<Vec<i32>> = (0..n_kv).map(sel).collect();
                keep[2].reverse();
                let mk = |kv: u16| -> Vec<u16> {
                    let mut s = vec![0u16; n * rw];
                    for t in 0..n {
                        for c in 0..rw {
                            s[t * rw + c] = src_val(layer, kv, t, c);
                        }
                    }
                    s
                };
                let (k, v) = (mk(0), mk(0x5555));
                let nk = emu_gather_rows(&k, n, n_kv, hd, &keep, None);
                let nv = emu_gather_rows(&v, n, n_kv, hd, &keep, Some(EMU_POISON_BF16));
                for g in 0..n_kv {
                    for i in [0usize, 1, b / 2, b - 1] {
                        let t = keep[g][i] as usize;
                        for c in [0usize, hd - 1] {
                            assert_eq!(nk[i * rw + g * hd + c], k[t * rw + g * hd + c]);
                            assert_eq!(nv[i * rw + g * hd + c], v[t * rw + g * hd + c]);
                        }
                    }
                    for i in [b, b + 1, (b + n) / 2, n - 1] {
                        for c in [0usize, hd - 1] {
                            assert_eq!(nv[i * rw + g * hd + c], EMU_POISON_BF16);
                            assert_eq!(nk[i * rw + g * hd + c], k[i * rw + g * hd + c]);
                        }
                    }
                }
            }
            // identity reversed (B = n): nothing poisoned, rows reversed
            let small_n = n.min(4000);
            let rev: Vec<i32> = (0..small_n as i32).rev().collect();
            let keep: Vec<Vec<i32>> = vec![rev.clone(); n_kv];
            let s: Vec<u16> = (0..small_n * rw).map(|i| src_val(0, 0, i / rw, i % rw)).collect();
            let nv = emu_gather_rows(&s, small_n, n_kv, hd, &keep, Some(EMU_POISON_BF16));
            for g in 0..n_kv {
                for i in [0usize, 7, small_n - 1] {
                    assert_eq!(nv[i * rw + g * hd + 3], s[(small_n - 1 - i) * rw + g * hd + 3]);
                }
            }
            assert!(!nv.contains(&EMU_POISON_BF16));
            // pos / rope shift
            let (mut pos, mut delta) = (n, 0i64);
            emu_shift_pos(&mut pos, &mut delta, n, b);
            assert_eq!(pos, b);
            assert_eq!(pos as i64 + delta, n as i64);
            let (mut pos, mut delta) = (n, 5i64);
            emu_shift_pos(&mut pos, &mut delta, n, n);
            assert_eq!((pos, delta), (n, 5));
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="dropkv", exe="none",
        api="none", judgment="deterministic-assert",
    )]
    #[test]
    fn dropkv_emu_block_copies_permuted_table() {
        let (page, rw, n, pool) = (64usize, 4usize, 32000usize, 1184usize);
        let nblk = n.div_ceil(page); // 500
        let table: Vec<i32> = (0..nblk as i32).map(|i| 1183 - 2 * i).collect();
        assert!(table.windows(2).all(|w| w[0] > w[1] + 1));
        let plan = emu_block_copies(&table, n, page, rw);
        assert_eq!(plan.len(), nblk);
        // device pool: word = f(block, slot, c)
        let word = |blk: usize, slot: usize, c: usize| -> u16 { (blk * 977 + slot * 13 + c) as u16 };
        let mut dev = vec![0u16; pool * page * rw];
        for blk in 0..pool {
            for s in 0..page {
                for c in 0..rw {
                    dev[(blk * page + s) * rw + c] = word(blk, s, c);
                }
            }
        }
        let orig = dev.clone();
        // D2H
        let mut host = vec![0u16; n * rw];
        for &(d, h, w) in &plan {
            host[h..h + w].copy_from_slice(&dev[d..d + w]);
        }
        for t in [0usize, 63, 64, 999, n - 1] {
            assert_eq!(host[t * rw + 1], word(table[t / 64] as usize, t % 64, 1));
        }
        // gather B = n/4 rows (every 4th row) + poison the rest, H2D through the same helper
        let b = n / 4;
        let keep: Vec<Vec<i32>> = vec![(0..b as i32).map(|i| i * 4).collect()];
        let newh = emu_gather_rows(&host, n, 1, rw, &keep, Some(EMU_POISON_BF16));
        for &(d, h, w) in &emu_block_copies(&table, n, page, rw) {
            dev[d..d + w].copy_from_slice(&newh[h..h + w]);
        }
        let in_table: std::collections::HashSet<usize> = table.iter().map(|&b| b as usize).collect();
        for blk in 0..pool {
            if !in_table.contains(&blk) {
                assert_eq!(&dev[blk * page * rw..(blk + 1) * page * rw], &orig[blk * page * rw..(blk + 1) * page * rw]);
            }
        }
        for i in [0usize, 1, b - 1] {
            let (blk, s) = (table[i / 64] as usize, i % 64);
            assert_eq!(dev[(blk * page + s) * rw + 2], host[(i * 4) * rw + 2]);
        }
        let t = b + 5;
        assert_eq!(dev[(table[t / 64] as usize * page + t % 64) * rw], EMU_POISON_BF16);
        // partial range: only B rows planned, last block short
        let p = emu_block_copies(&table, b, page, rw);
        assert_eq!(p.len(), b.div_ceil(page));
        assert_eq!(p.iter().map(|x| x.2).sum::<usize>(), b * rw);
        // bad tables yield an empty plan
        assert!(emu_block_copies(&table[..3], n, page, rw).is_empty());
        assert!(emu_block_copies(&[-1], 10, page, rw).is_empty());
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;

    fn dir(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("dropkv_emu_cov_{}_{}", name, std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn reason(r: Result<KeepSet, EmuSkip>) -> (&'static str, String) {
        let e = r.expect_err("expected skip");
        (e.reason, e.probe)
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="dropkv", exe="none",
        api="none", judgment="deterministic-assert",
    )]
    #[test]
    fn emu_drop_and_restore() {
        let d = dir("meta");
        let put = |s: &str| std::fs::write(d.join("keep_meta.json"), s).unwrap();
        // non-JSON meta
        put("not json");
        assert_eq!(reason(emu_load_keep(&d, 8)), ("invalid", "-".to_string()));
        // missing required keys (probe kept)
        put(r#"{"probe":"p1","variant":"v"}"#);
        assert_eq!(reason(emu_load_keep(&d, 8)), ("invalid", "p1".to_string()));
        let meta = |n: usize, b: usize, layers: &str, n_kv: usize, variant: &str| {
            format!(
                r#"{{"n_tokens":{n},"budget_tokens":{b},"fa_layers":{layers},"n_kv":{n_kv},"variant":"{variant}","probe":"p1"}}"#
            )
        };
        put(&meta(8, 2, "[]", 1, "kvhead")); // empty layers
        assert_eq!(reason(emu_load_keep(&d, 8)).0, "invalid");
        put(&meta(8, 2, "[0]", 0, "kvhead")); // n_kv 0
        assert_eq!(reason(emu_load_keep(&d, 8)).0, "invalid");
        put(&meta(8, 2, "[0]", 1, "bad variant")); // bad variant
        assert_eq!(reason(emu_load_keep(&d, 8)).0, "invalid");
        put(&meta(8, 0, "[0]", 1, "kvhead")); // b == 0
        assert_eq!(reason(emu_load_keep(&d, 8)).0, "invalid");
        put(&meta(8, 9, "[0]", 1, "kvhead")); // b > n
        assert_eq!(reason(emu_load_keep(&d, 8)).0, "invalid");
        put(&meta(8, 2, r#"["x"]"#, 1, "kvhead")); // non-integer layer
        assert_eq!(reason(emu_load_keep(&d, 8)).0, "invalid");
        put(&meta(8, 2, "[0]", 1, "kvhead"));
        assert_eq!(reason(emu_load_keep(&d, 8)).0, "missing"); // no layer file
        std::fs::write(d.join("keep_L00.i32"), [0u8; 4]).unwrap(); // wrong byte length
        assert_eq!(reason(emu_load_keep(&d, 8)).0, "invalid");
        let mut ok = Vec::new();
        for t in [1i32, 5] {
            ok.extend_from_slice(&t.to_le_bytes());
        }
        std::fs::write(d.join("keep_L00.i32"), &ok).unwrap();
        let k = emu_load_keep(&d, 8).unwrap();
        assert_eq!(k.rows, vec![vec![vec![1, 5]]]);
        let _ = std::fs::remove_dir_all(&d);

        // drop (gather + poison) and restore of positions.
        let (n, n_kv, hd) = (4usize, 2usize, 2usize);
        let rw = n_kv * hd;
        let src: Vec<u16> = (0..(n * rw) as u16).collect();
        let keep = vec![vec![3, 1], vec![2, 0]];
        let k_out = emu_gather_rows(&src, n, n_kv, hd, &keep, None);
        assert_eq!(&k_out[0..2], &src[3 * rw..3 * rw + 2]); // head 0 row 0 <- token 3
        assert_eq!(&k_out[2..4], &src[2 * rw + 2..2 * rw + 4]); // head 1 row 0 <- token 2
        assert_eq!(&k_out[2 * rw..], &src[2 * rw..]); // rows >= B untouched for K
        let v_out = emu_gather_rows(&src, n, n_kv, hd, &keep, Some(EMU_POISON_BF16));
        assert!(v_out[2 * rw..].iter().all(|&w| w == EMU_POISON_BF16));
        let (mut pos, mut delta) = (10usize, 3i64);
        emu_shift_pos(&mut pos, &mut delta, 10, 4);
        assert_eq!((pos, delta, pos as i64 + delta), (4, 9, 13));

        // block copies: contiguous ids, partial last page, short and negative tables.
        assert_eq!(emu_block_copies(&[2, 0], 5, 4, 3), vec![(24, 0, 12), (0, 12, 3)]);
        assert!(emu_block_copies(&[0], 5, 4, 3).is_empty());
        assert!(emu_block_copies(&[0, -1], 5, 4, 3).is_empty());
    }
}
