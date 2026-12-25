// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4exp MTP head: host-only header validation (no `sycl`).
//!
//! The head file is a separately packed GGUF (arch `qwen4exp-mtp`, HF-style `mtp.*` tensor names). `check_head`
//! compares its measured header against the trunk config before any device work, so a wrong head fails at startup
//! with a named error and a different pack format is never half-loaded. Dims are ggml order (reversed manifest shape).

use super::config::ModelConfig;

pub const DT_F32: u32 = 0;
pub const DT_BF16: u32 = 30;
pub const DT_Q2_0: u32 = 42;

/// Head arch string the file must carry.
pub const Q4E_MTP_ARCH: &str = "qwen4exp-mtp";

/// Hyper-connection streams of the head (same as the trunk).
const HC_STREAMS: usize = 4;
/// Low rank of the hyper-connection mixers (same as the trunk).
const HC_RANK: usize = 320;
/// Head indexer split of `index_qk_proj` (q 512, k 128).
const IDX_Q_DIM: usize = 512;
const IDX_K_DIM: usize = 128;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeadDims {
    pub hidden: usize,
    pub hc: usize,
    pub hc_rank: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub n_experts: usize,
    pub expert_ffn: usize,
    pub shexp_ffn: usize,
    pub idx_q_dim: usize,
    pub idx_k_dim: usize,
}

impl HeadDims {
    /// Dims the head must have for this trunk. Hc streams, hc rank and the indexer split are fixed by the arch.
    pub fn from_trunk(cfg: &ModelConfig) -> Result<Self, String> {
        let moe = cfg.moe.ok_or_else(|| "qwen4exp mtp head: trunk config has no moe block".to_string())?;
        Ok(Self {
            hidden: cfg.hidden_size,
            hc: HC_STREAMS,
            hc_rank: HC_RANK,
            n_q_heads: cfg.n_heads,
            n_kv_heads: cfg.n_kv_heads,
            head_dim: cfg.head_dim,
            n_experts: moe.n_experts,
            expert_ffn: moe.intermediate_size,
            shexp_ffn: moe.shared_intermediate,
            idx_q_dim: IDX_Q_DIM,
            idx_k_dim: IDX_K_DIM,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    FcEmbedding,
    FcHidden,
    PreFcNormEmbedding,
    PreFcNormHidden,
    MixerHcNorm,
    MixerDown,
    MixerUp,
    AttnHcNorm,
    AttnDown,
    AttnUp,
    AttnInject,
    MlpHcNorm,
    MlpDown,
    MlpUp,
    MlpInject,
    QProj,
    KProj,
    VProj,
    OProj,
    QNorm,
    KNorm,
    IndexQkProj,
    IndexQNorm,
    IndexKNorm,
    Router,
    ShexpGate,
    ShexpUp,
    ShexpDown,
    ShexpGateScalar,
    ExpertsGateUp,
    ExpertsDown,
}

pub type DimsFn = fn(&HeadDims) -> Vec<u64>;

fn u(v: usize) -> u64 {
    v as u64
}

pub const Q4E_MTP_ROLES: &[(Role, &str, u32, DimsFn)] = &[
    (Role::FcEmbedding, "mtp.fc_embedding.weight", DT_BF16, |d| vec![u(d.hidden), u(d.hidden)]),
    (Role::FcHidden, "mtp.fc_hidden.weight", DT_BF16, |d| vec![u(d.hidden), u(d.hidden)]),
    (Role::PreFcNormEmbedding, "mtp.pre_fc_norm_embedding.weight", DT_F32, |d| vec![u(d.hidden)]),
    (Role::PreFcNormHidden, "mtp.pre_fc_norm_hidden.weight", DT_F32, |d| vec![u(d.hc * d.hidden)]),
    (Role::MixerHcNorm, "mtp.hyper_connection_mixer.hc_norm.weight", DT_F32, |d| vec![u(d.hc * d.hidden)]),
    (Role::MixerDown, "mtp.hyper_connection_mixer.input_mix_weight_down.weight", DT_BF16, |d| vec![u(d.hc * d.hidden), u(d.hc_rank)]),
    (Role::MixerUp, "mtp.hyper_connection_mixer.input_mix_weight_up.weight", DT_BF16, |d| vec![u(d.hc_rank), u(d.hc * d.hidden)]),
    (Role::AttnHcNorm, "mtp.layers.0.attn_hyper_connection.hc_norm.weight", DT_F32, |d| vec![u(d.hc * d.hidden)]),
    (Role::AttnDown, "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight", DT_BF16, |d| vec![u(d.hc * d.hidden), u(d.hc_rank)]),
    (Role::AttnUp, "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight", DT_BF16, |d| vec![u(d.hc_rank), u(d.hc * d.hidden)]),
    (Role::AttnInject, "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight", DT_BF16, |d| vec![u(d.hc * d.hidden), u(d.hc)]),
    (Role::MlpHcNorm, "mtp.layers.0.mlp_hyper_connection.hc_norm.weight", DT_F32, |d| vec![u(d.hc * d.hidden)]),
    (Role::MlpDown, "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight", DT_BF16, |d| vec![u(d.hc * d.hidden), u(d.hc_rank)]),
    (Role::MlpUp, "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight", DT_BF16, |d| vec![u(d.hc_rank), u(d.hc * d.hidden)]),
    (Role::MlpInject, "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight", DT_BF16, |d| vec![u(d.hc * d.hidden), u(d.hc)]),
    (Role::QProj, "mtp.layers.0.self_attn.q_proj.weight", DT_BF16, |d| vec![u(d.hidden), u(d.n_q_heads * 2 * d.head_dim)]),
    (Role::KProj, "mtp.layers.0.self_attn.k_proj.weight", DT_BF16, |d| vec![u(d.hidden), u(d.n_kv_heads * d.head_dim)]),
    (Role::VProj, "mtp.layers.0.self_attn.v_proj.weight", DT_BF16, |d| vec![u(d.hidden), u(d.n_kv_heads * d.head_dim)]),
    (Role::OProj, "mtp.layers.0.self_attn.o_proj.weight", DT_BF16, |d| vec![u(d.n_q_heads * d.head_dim), u(d.hidden)]),
    (Role::QNorm, "mtp.layers.0.self_attn.q_norm.weight", DT_F32, |d| vec![u(d.head_dim)]),
    (Role::KNorm, "mtp.layers.0.self_attn.k_norm.weight", DT_F32, |d| vec![u(d.head_dim)]),
    (Role::IndexQkProj, "mtp.layers.0.self_attn.indexer.index_qk_proj.weight", DT_BF16, |d| vec![u(d.hidden), u(d.idx_q_dim + d.idx_k_dim)]),
    (Role::IndexQNorm, "mtp.layers.0.self_attn.indexer.q_layernorm.weight", DT_F32, |d| vec![u(d.idx_k_dim)]),
    (Role::IndexKNorm, "mtp.layers.0.self_attn.indexer.k_layernorm.weight", DT_F32, |d| vec![u(d.idx_k_dim)]),
    (Role::Router, "mtp.layers.0.mlp.gate.weight", DT_BF16, |d| vec![u(d.hidden), u(d.n_experts)]),
    (Role::ShexpGate, "mtp.layers.0.mlp.shared_expert.gate_proj.weight", DT_BF16, |d| vec![u(d.hidden), u(d.shexp_ffn)]),
    (Role::ShexpUp, "mtp.layers.0.mlp.shared_expert.up_proj.weight", DT_BF16, |d| vec![u(d.hidden), u(d.shexp_ffn)]),
    (Role::ShexpDown, "mtp.layers.0.mlp.shared_expert.down_proj.weight", DT_BF16, |d| vec![u(d.shexp_ffn), u(d.hidden)]),
    (Role::ShexpGateScalar, "mtp.layers.0.mlp.shared_expert_gate.weight", DT_BF16, |d| vec![u(d.hidden), 1]),
    (Role::ExpertsGateUp, "mtp.layers.0.mlp.experts.gate_up_proj", DT_Q2_0, |d| vec![u(d.hidden), u(2 * d.expert_ffn), u(d.n_experts)]),
    (Role::ExpertsDown, "mtp.layers.0.mlp.experts.down_proj", DT_Q2_0, |d| vec![u(d.expert_ffn), u(d.hidden), u(d.n_experts)]),
];

/// The F32 norm roles: the file stores the raw RMSNorm weight `w`, the loader uploads `w + 1.0` for each.
pub const Q4E_NORM_PLUS_ONE: &[Role] = &[
    Role::PreFcNormEmbedding,
    Role::PreFcNormHidden,
    Role::MixerHcNorm,
    Role::AttnHcNorm,
    Role::MlpHcNorm,
    Role::QNorm,
    Role::KNorm,
    Role::IndexQNorm,
    Role::IndexKNorm,
];

fn dtype_name(dt: u32) -> String {
    match dt {
        0 => "F32".into(),
        1 => "F16".into(),
        8 => "Q8_0".into(),
        30 => "BF16".into(),
        42 => "Q2_0".into(),
        n => format!("dtype{n}"),
    }
}

/// Rows of the tiles one K/V draft pass cuts `n` call rows into (WP-S1q19d G1): `[k*t, min((k+1)*t, n))` from the
/// call start; a last tile of 1 row (with `n > t`) is merged with the tile before it and the pair is split in two
/// near-equal tiles, so the pass never ends on a 1-row tile unless `n == 1` or `t < 3`.
pub fn fill_tiles(n: usize, t: usize) -> Vec<usize> {
    let t = t.max(1);
    let mut out = Vec::new();
    let mut left = n;
    while left > 0 {
        let take = left.min(t);
        out.push(take);
        left -= take;
    }
    if n > t && out.last() == Some(&1) {
        out.pop();
        out.pop();
        let pair = t + 1;
        out.push(pair.div_ceil(2));
        out.push(pair / 2);
    }
    out
}

/// Decision of the K/V draft pass invariants (G2 / G3), taken before the first launch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FillGuard {
    Fill,
    /// The message names the broken term.
    Invariant(String),
}

/// Pure invariant decision of `kv_draft_pass`: `cap` is the row capacity the borrowed trunk scratch really has
/// (G2), `base_ok` says the attn base scratch exists with `max_ctx >= kv.max_ctx`, `pf_m_cap` is `None` when the
/// trunk `pf` scratch is absent, `need_sub_rows` the index sub-batch rows the pass needs (G3).
pub fn fill_guard(
    n: usize, max_tile: usize, cap: usize, base_ok: bool, pf_m_cap: Option<usize>, pf_sub_rows: usize, need_sub_rows: usize,
) -> FillGuard {
    let bad = |m: String| FillGuard::Invariant(m);
    if n == 0 {
        return bad("kv draft pass: n == 0".into());
    }
    if max_tile > cap {
        return bad(format!("kv draft pass: max_tile {max_tile} > cap {cap} (borrowed rows)"));
    }
    if !base_ok {
        return bad("kv draft pass: attn base scratch missing or max_ctx too small".into());
    }
    let Some(m_cap) = pf_m_cap else {
        return bad("kv draft pass: pf scratch missing".into());
    };
    if m_cap < max_tile {
        return bad(format!("kv draft pass: pf m_cap {m_cap} < max_tile {max_tile}"));
    }
    if pf_sub_rows < need_sub_rows {
        return bad(format!("kv draft pass: pf sub_rows {pf_sub_rows} < need {need_sub_rows}"));
    }
    FillGuard::Fill
}

/// Validate the head file header (`arch`, tensors as `(name, ggml dims, dtype)`) against the trunk dims.
pub fn check_head(trunk: &HeadDims, arch: &str, file: &[(String, Vec<u64>, u32)]) -> Result<(), String> {
    if arch != Q4E_MTP_ARCH {
        return Err(format!("mtp head arch `{arch}`: only `{Q4E_MTP_ARCH}` is served"));
    }
    // K/V draft pass contract (WP-S1q19d): the batched pass reads BF16 / Q2_0 attn q/k/v and has no `attn_gate` arm.
    for (name, _, _) in file {
        if name.contains("attn_gate") {
            return Err(format!("mtp head tensor `{name}`: attn_gate is not served by the K/V draft pass"));
        }
        if !Q4E_MTP_ROLES.iter().any(|(_, n, _, _)| n == name) {
            return Err(format!("mtp head: unknown tensor `{name}` (a different pack format is not loaded)"));
        }
    }
    for (role, name, dtype, dims_fn) in Q4E_MTP_ROLES {
        let (_, dims, dt) = file
            .iter()
            .find(|(n, _, _)| n == name)
            .ok_or_else(|| format!("mtp head: missing tensor `{name}` ({role:?})"))?;
        let is_expert = matches!(role, Role::ExpertsGateUp | Role::ExpertsDown);
        if is_expert && *dt != DT_Q2_0 {
            return Err(format!("experts dtype {}: only Q2_0 is served ({name})", dtype_name(*dt)));
        }
        if matches!(role, Role::QProj | Role::KProj | Role::VProj) && *dt != DT_Q2_0 && *dt != DT_BF16 {
            return Err(format!(
                "mtp head tensor `{name}`: attn dtype {} is not served by the K/V draft pass (BF16 or Q2_0)",
                dtype_name(*dt)
            ));
        }
        if dt != dtype {
            return Err(format!("mtp head tensor `{name}`: dtype {} expected {}", dtype_name(*dt), dtype_name(*dtype)));
        }
        let want = dims_fn(trunk);
        if *dims != want {
            return Err(format!("mtp head tensor `{name}`: dims {dims:?} expected {want:?}"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn trunk() -> HeadDims {
        HeadDims {
            hidden: 2560, hc: 4, hc_rank: 320, n_q_heads: 24, n_kv_heads: 2, head_dim: 256,
            n_experts: 512, expert_ffn: 640, shexp_ffn: 640, idx_q_dim: 512, idx_k_dim: 128,
        }
    }

    /// The measured 31-tensor header of `mtp-q2_0.gguf` (ggml dims), written out independently of the role table.
    const MEASURED: &[(&str, &[u64], u32)] = &[
        ("mtp.fc_embedding.weight", &[2560, 2560], 30),
        ("mtp.fc_hidden.weight", &[2560, 2560], 30),
        ("mtp.hyper_connection_mixer.hc_norm.weight", &[10240], 0),
        ("mtp.hyper_connection_mixer.input_mix_weight_down.weight", &[10240, 320], 30),
        ("mtp.hyper_connection_mixer.input_mix_weight_up.weight", &[320, 10240], 30),
        ("mtp.layers.0.attn_hyper_connection.block_inject_weight.weight", &[10240, 4], 30),
        ("mtp.layers.0.attn_hyper_connection.hc_norm.weight", &[10240], 0),
        ("mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight", &[10240, 320], 30),
        ("mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight", &[320, 10240], 30),
        ("mtp.layers.0.mlp.experts.down_proj", &[640, 2560, 512], 42),
        ("mtp.layers.0.mlp.experts.gate_up_proj", &[2560, 1280, 512], 42),
        ("mtp.layers.0.mlp.gate.weight", &[2560, 512], 30),
        ("mtp.layers.0.mlp.shared_expert.down_proj.weight", &[640, 2560], 30),
        ("mtp.layers.0.mlp.shared_expert.gate_proj.weight", &[2560, 640], 30),
        ("mtp.layers.0.mlp.shared_expert.up_proj.weight", &[2560, 640], 30),
        ("mtp.layers.0.mlp.shared_expert_gate.weight", &[2560, 1], 30),
        ("mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight", &[10240, 4], 30),
        ("mtp.layers.0.mlp_hyper_connection.hc_norm.weight", &[10240], 0),
        ("mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight", &[10240, 320], 30),
        ("mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight", &[320, 10240], 30),
        ("mtp.layers.0.self_attn.indexer.index_qk_proj.weight", &[2560, 640], 30),
        ("mtp.layers.0.self_attn.indexer.k_layernorm.weight", &[128], 0),
        ("mtp.layers.0.self_attn.indexer.q_layernorm.weight", &[128], 0),
        ("mtp.layers.0.self_attn.k_norm.weight", &[256], 0),
        ("mtp.layers.0.self_attn.k_proj.weight", &[2560, 512], 30),
        ("mtp.layers.0.self_attn.o_proj.weight", &[6144, 2560], 30),
        ("mtp.layers.0.self_attn.q_norm.weight", &[256], 0),
        ("mtp.layers.0.self_attn.q_proj.weight", &[2560, 12288], 30),
        ("mtp.layers.0.self_attn.v_proj.weight", &[2560, 512], 30),
        ("mtp.pre_fc_norm_embedding.weight", &[2560], 0),
        ("mtp.pre_fc_norm_hidden.weight", &[10240], 0),
    ];

    fn measured() -> Vec<(String, Vec<u64>, u32)> {
        MEASURED.iter().map(|(n, d, t)| (n.to_string(), d.to_vec(), *t)).collect()
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn check_head_rejects_each_mismatch() {
        let t = trunk();
        assert_eq!(MEASURED.len(), 31);
        assert_eq!(Q4E_MTP_ROLES.len(), 31);
        assert_eq!(Q4E_NORM_PLUS_ONE.len(), 9);
        check_head(&t, "qwen4exp-mtp", &measured()).expect("measured header passes");

        let e = check_head(&t, "qwen4exp", &measured()).unwrap_err();
        assert!(e.contains("qwen4exp-mtp"), "{e}");

        for i in 0..MEASURED.len() {
            let mut f = measured();
            let last = f[i].1.len() - 1;
            f[i].1[last] += 1;
            let e = check_head(&t, "qwen4exp-mtp", &f).expect_err(MEASURED[i].0);
            assert!(e.contains(MEASURED[i].0), "{e}");

            let mut f = measured();
            f.remove(i);
            let e = check_head(&t, "qwen4exp-mtp", &f).expect_err(MEASURED[i].0);
            assert!(e.contains("missing") && e.contains(MEASURED[i].0), "{e}");
        }

        for name in ["mtp.layers.0.mlp.experts.gate_up_proj", "mtp.layers.0.mlp.experts.down_proj"] {
            let mut f = measured();
            f.iter_mut().find(|x| x.0 == name).unwrap().2 = 8;
            let e = check_head(&t, "qwen4exp-mtp", &f).unwrap_err();
            assert!(e.contains("only Q2_0 is served"), "{e}");
        }

        let mut f = measured();
        f.iter_mut().find(|x| x.0 == "mtp.fc_hidden.weight").unwrap().2 = 0;
        assert!(check_head(&t, "qwen4exp-mtp", &f).unwrap_err().contains("mtp.fc_hidden.weight"));

        let mut f = measured();
        f.push(("blk.40.nextn.eh_proj.weight".into(), vec![1], 0));
        let e = check_head(&t, "qwen4exp-mtp", &f).unwrap_err();
        assert!(e.contains("blk.40.nextn.eh_proj.weight"), "{e}");

        // WP-S1q19d head contract of the K/V draft pass: a Q4_K (12) attn q/k/v and an `attn_gate` tensor are refused.
        for name in [
            "mtp.layers.0.self_attn.q_proj.weight",
            "mtp.layers.0.self_attn.k_proj.weight",
            "mtp.layers.0.self_attn.v_proj.weight",
        ] {
            let mut f = measured();
            f.iter_mut().find(|x| x.0 == name).unwrap().2 = 12;
            let e = check_head(&t, "qwen4exp-mtp", &f).unwrap_err();
            assert!(e.contains(name) && e.contains("K/V draft pass"), "{e}");
        }
        let mut f = measured();
        f.push(("mtp.layers.0.self_attn.attn_gate.weight".into(), vec![2560, 6144], 30));
        let e = check_head(&t, "qwen4exp-mtp", &f).unwrap_err();
        assert!(e.contains("attn_gate") && e.contains("K/V draft pass"), "{e}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn fill_tiles_rule() {
        let cases: &[(usize, usize, &[usize])] = &[
            (300, 2048, &[300]),
            (4096, 2048, &[2048, 2048]),
            (4097, 2048, &[2048, 1025, 1024]),
            (2049, 2048, &[1025, 1024]),
            (200, 64, &[64, 64, 64, 8]),
            (200, 199, &[100, 100]),
            (2, 2048, &[2]),
            (1, 2048, &[1]),
            (3, 2, &[2, 1]),
        ];
        for (n, t, want) in cases {
            let got = fill_tiles(*n, *t);
            assert_eq!(&got[..], *want, "fill_tiles({n}, {t})");
            assert_eq!(got.iter().sum::<usize>(), *n, "sum = n ({n}, {t})");
            assert!(got.iter().all(|&x| x >= 1), "empty tile ({n}, {t}): {got:?}");
            if *n > *t && *t >= 3 {
                assert!(got.iter().all(|&x| x <= *t), "no tile above t ({n}, {t}): {got:?}");
                assert!(got.iter().all(|&x| x >= 2), "no 1-row tile for t >= 3 ({n}, {t}): {got:?}");
            }
        }
        // Positive control: the naive cut (no last-tile rule) differs on a case the rule exists for.
        assert_ne!(fill_tiles(2049, 2048), vec![2048, 1], "control: the rule must change the 1-row tail");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn fill_guard_decisions() {
        let ok = |n, mt, cap, base, m_cap, sub, need| fill_guard(n, mt, cap, base, m_cap, sub, need);
        assert_eq!(ok(300, 300, 2048, true, Some(2048), 512, 512), FillGuard::Fill);
        let bad = [
            ok(300, 2049, 2048, true, Some(4096), 512, 512),
            ok(300, 300, 2048, true, None, 512, 512),
            ok(300, 300, 2048, true, Some(299), 512, 512),
            ok(300, 300, 2048, true, Some(2048), 511, 512),
            ok(300, 300, 2048, false, Some(2048), 512, 512),
            ok(0, 300, 2048, true, Some(2048), 512, 512),
        ];
        for (i, b) in bad.iter().enumerate() {
            assert!(matches!(b, FillGuard::Invariant(m) if m.contains("kv draft pass")), "arm {i}: {b:?}");
        }
        assert!(matches!(&bad[0], FillGuard::Invariant(m) if m.contains("borrowed rows")));
        assert!(matches!(&bad[1], FillGuard::Invariant(m) if m.contains("pf")));
    }

    fn bf16_to_f32(b: &[u8]) -> Vec<f32> {
        b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect()
    }

    fn cosine(a: &[f32], b: &[f32]) -> f64 {
        let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
        for (x, y) in a.iter().zip(b) {
            ab += (*x as f64) * (*y as f64);
            aa += (*x as f64).powi(2);
            bb += (*y as f64).powi(2);
        }
        ab / (aa.sqrt() * bb.sqrt()).max(1e-30)
    }

    /// Reads 8 rows of each fused expert tensor from the GGUF through the reference dequantiser and compares with
    /// the same rows of the BF16 source. A wrong layout gives cosine about 0; the neighbour-row control checks that
    /// the comparison can fail.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn q2_0_experts_match_bf16_source() {
        use std::io::{Read, Seek, SeekFrom};
        let (Ok(gguf_path), Ok(src)) = (std::env::var("LAIATH_Q4E_MTP_GGUF"), std::env::var("LAIATH_Q4E_MTP_SRC")) else {
            println!("SKIP: LAIATH_Q4E_MTP_SRC unset");
            return;
        };
        let g = laiath_model::gguf::GgufFile::open(&gguf_path).expect("open head gguf");
        let mut rows_done = 0;
        for (name, rows, cols) in [
            ("mtp.layers.0.mlp.experts.gate_up_proj", 512u64 * 1280, 2560usize),
            ("mtp.layers.0.mlp.experts.down_proj", 512u64 * 2560, 640usize),
        ] {
            let ti = g.tensor_info(name).expect(name);
            let (path, base) = g.tensor_location(ti);
            let row_bytes = cols / 64 * 18;
            let mut gf = std::fs::File::open(path).unwrap();
            let mut sf = std::fs::File::open(format!("{src}/tensors/{name}.bin")).unwrap();
            let read_row = |gf: &mut std::fs::File, r: u64| {
                let mut b = vec![0u8; row_bytes];
                gf.seek(SeekFrom::Start(base + r * row_bytes as u64)).unwrap();
                gf.read_exact(&mut b).unwrap();
                let mut out = vec![0f32; cols];
                laiath_model::dequant_ref::dequant_row(DT_Q2_0, &b, &mut out).unwrap();
                out
            };
            let read_src = |sf: &mut std::fs::File, r: u64| {
                let mut b = vec![0u8; cols * 2];
                sf.seek(SeekFrom::Start(r * cols as u64 * 2)).unwrap();
                sf.read_exact(&mut b).unwrap();
                bf16_to_f32(&b)
            };
            for k in 0..8u64 {
                let r = k * (rows / 8) + k * 37 + 5;
                let got = read_row(&mut gf, r);
                let want = read_src(&mut sf, r);
                let c = cosine(&got, &want);
                assert!(c >= 0.85, "{name} row {r}: cosine {c}");
                let other = read_src(&mut sf, (r + 1) % rows);
                let cw = cosine(&got, &other);
                assert!(cw < 0.5, "{name} row {r}: control (neighbour row) cosine {cw} not low");
                rows_done += 1;
            }
        }
        assert_eq!(rows_done, 16);
        println!("RAN q2_0_oracle rows={rows_done}");
    }
}
