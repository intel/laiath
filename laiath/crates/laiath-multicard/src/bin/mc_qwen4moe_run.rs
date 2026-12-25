// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! `mc_qwen4moe_run` (WP6a): one harness for the 1-card golden, the 2-card run and the 2-rank Loopback run.
//! Outputs under `--dump`: the C-DUMP tree (`LAIATH_DUMP_HIDDEN=<dump>/hidden`, exported by the caller),
//! `tokens.jsonl` and `logits/` (`LAIATH_DUMP_LOGITS` format). Plan 6.1-6.6, C-STEP.
//! The argument parsing and the pure checks live in `laiath_multicard::harness_cli` (no sycl types).

#[cfg(not(feature = "sycl"))]
fn main() {
    println!("mc_qwen4moe_run needs --features sycl");
}

#[cfg(feature = "sycl")]
fn main() {
    if let Err(e) = real::run_main() {
        eprintln!("mc_qwen4moe_run: {e:#}");
        std::process::exit(1);
    }
}

#[cfg(feature = "sycl")]
mod real {
    use std::path::{Path, PathBuf};
    use std::sync::{Arc, Mutex};

    use anyhow::{anyhow, bail, ensure, Context, Result};
    use laiath_cache::memory::BlockPool;
    use laiath_engine_base::cache::{KVCacheCoordinator, Session};
    use laiath_engine_base::model::forward::qwen4moe::decode_step_qwen4moe;
    use laiath_engine_base::model::forward::qwen4moe_prefill::prefill_qwen4moe;
    use laiath_engine_base::model::forward_result::DecodeOpts;
    use laiath_engine_base::model::gguf::GgufFile;
    use laiath_engine_base::model::logits_dump::{LogitsDump, Phase};
    use laiath_engine_base::model::session_cache::GpuSessionCache;
    use laiath_engine_base::model::weights::{LayerType, ModelWeights};
    use laiath_kernels::gpu::GpuDevice;
    use laiath_multicard::control::{McCmd, McConfig, McRuntime, RankBackend, RankShared, StepOpts};
    use laiath_multicard::harness_cli::{self, Args, CallKind, Cards};
    use laiath_multicard::memory::{expert_hist_line, join_idx_lines, join_moe_lines, McChecks, PAGE};
    use laiath_multicard::shard::{ModelGeometry, ShardSpec};

    const LAYERS: usize = 40;

    /// One forward driver (single card or two ranks). `decode` returns the next token and, when the path has
    /// them, the full-vocabulary logits of the step.
    trait Stepper {
        fn prefill(&mut self, ids: &[u32]) -> Result<Vec<f32>>;
        fn decode(&mut self, token: u32, pos: usize) -> Result<(u32, Option<Vec<f32>>)>;
        fn end_prompt(&mut self) -> Result<()>;
    }

    fn argmax(v: &[f32]) -> u32 {
        let mut best = 0usize;
        for (i, x) in v.iter().enumerate() {
            if x.total_cmp(&v[best]).is_gt() {
                best = i;
            }
        }
        best as u32
    }

    /// `--cards 0`: the unmodified single-card path (as mtp_qwen4moe.rs tests, without the MTP assert).
    /// Field order = drop order: session and cache, then the weights, then the device.
    struct Single {
        cur: Option<(Session, GpuSessionCache)>,
        weights: ModelWeights,
        gpu: GpuDevice,
        max_ctx: usize,
    }

    impl Single {
        fn new(shard1: &Path, max_ctx: usize) -> Result<Self> {
            let gguf = GgufFile::open(shard1).with_context(|| format!("open {}", shard1.display()))?;
            let gpu = GpuDevice::init().map_err(|e| anyhow!("GpuDevice::init: {e:?}"))?;
            let mut weights = ModelWeights::load(&gguf, &gpu)?;
            weights.convert_layers_q8_to_soa(&gpu)?;
            Ok(Self { cur: None, weights, gpu, max_ctx })
        }
    }

    impl Stepper for Single {
        fn prefill(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
            let w = &self.weights;
            let mut session = Session::new(&w.layer_types, w.n_kv_heads, w.head_dim, self.max_ctx, w.config.gdn_geometry());
            let mut gc = GpuSessionCache::from_session_standalone(&session, w, &self.gpu)?;
            gc.ensure_paged_block_capacity_self(ids.len() - 1)?;
            let r = prefill_qwen4moe(w, ids, &mut session, &self.gpu, Some(&mut gc), 0)?;
            self.cur = Some((session, gc));
            Ok(r.logits)
        }

        fn decode(&mut self, token: u32, _pos: usize) -> Result<(u32, Option<Vec<f32>>)> {
            let (s, gc) = self.cur.as_mut().ok_or_else(|| anyhow!("decode before prefill"))?;
            gc.ensure_paged_block_capacity_self(s.pos)?;
            let logits = decode_step_qwen4moe(&self.weights, token, s, &self.gpu, Some(gc), DecodeOpts::default())?.logits;
            Ok((argmax(&logits), Some(logits)))
        }

        fn end_prompt(&mut self) -> Result<()> {
            self.cur = None;
            Ok(())
        }
    }

    /// 2-card and Loopback: `McRuntime` (C-STEP), slot 0 reused per prompt.
    struct Multi {
        rt: McRuntime<RankBackend>,
        checks: [McChecks; 2],
        /// Decode returns rank 0's full-vocabulary row (set when a logits dump is written, i.e. comparison modes).
        want_logits: bool,
    }

    impl Stepper for Multi {
        fn prefill(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
            Ok(self.rt.prefill(0, ids, 0, StepOpts::default())?.out.logits)
        }

        fn decode(&mut self, token: u32, pos: usize) -> Result<(u32, Option<Vec<f32>>)> {
            let st = self.rt.decode(0, token, pos, StepOpts { want_logits: self.want_logits, ..StepOpts::default() })?;
            if let Some([a, b]) = st.checks {
                self.checks[0].merge(a);
                self.checks[1].merge(b);
            }
            let next = st.out.next_token.ok_or_else(|| anyhow!("decode step returned no next token"))?;
            let row = if self.want_logits { Some(st.out.logits) } else { None };
            Ok((next, row))
        }

        fn end_prompt(&mut self) -> Result<()> {
            self.rt.slot_cmd(McCmd::SlotFree { slot: 0 })
        }
    }

    fn build_multi(args: &Args, shard1: &Path, want_logits: bool) -> Result<Multi> {
        let geo = ModelGeometry::from_gguf(&GgufFile::open(shard1)?)?;
        let specs = [ShardSpec::for_rank(0, 2, &geo)?, ShardSpec::for_rank(1, 2, &geo)?];
        let total_blocks = args.max_ctx.div_ceil(PAGE) + 16;
        let mk_cfg = || McConfig {
            devices: args.cards.devices(),
            model: shard1.to_path_buf(),
            cache_dir: args.cache_dir.clone(),
            max_ctx: args.max_ctx,
            total_blocks,
            gdn_slots: 4,
            coord: None,
            loopback: matches!(args.cards, Cards::Loopback(_)),
            check_replicated: args.check_replicated,
        };
        // The coordinator only hands out block ids: the 40 layer types are FA at l % 4 == 3 (10 FA layers, qwen4moe).
        let layer_types: Vec<LayerType> = (0..LAYERS).map(|l| if l % 4 == 3 { LayerType::FullAttention } else { LayerType::Gdn }).collect();
        let pool = BlockPool::with_blocks(total_blocks.max(64), PAGE, PAGE);
        let coord = Arc::new(Mutex::new(KVCacheCoordinator::new(pool, layer_types)));
        let rs = RankShared::new(&mk_cfg(), specs.clone(), coord);
        let mut files: Option<Vec<PathBuf>> = None;
        let rt = McRuntime::<RankBackend>::new(
            mk_cfg(),
            |rank, cfg| {
                if files.is_none() {
                    files = Some(laiath_multicard::loader::prepare_rank_files(&specs, shard1, &cfg.cache_dir, None)?);
                }
                Ok(files.as_ref().map(|f| f[rank].clone()).unwrap_or_default())
            },
            |rank, l0, file, shared| RankBackend::new(rank, l0, file, shared, rs.clone()),
        )?;
        Ok(Multi { rt, checks: [McChecks::default(), McChecks::default()], want_logits })
    }

    struct Outcome {
        tokens_total: usize,
        calls: Vec<CallKind>,
    }

    fn drive(
        st: &mut dyn Stepper, args: &Args, prompts: &[(String, Vec<u32>)], forced: &std::collections::BTreeMap<String, Vec<u32>>,
        ld: Option<&LogitsDump>, tokens_out: &mut Vec<String>, multi: bool,
    ) -> Result<Outcome> {
        let mut out = Outcome { tokens_total: 0, calls: Vec::new() };
        for (seq, (id, ids)) in prompts.iter().enumerate() {
            ensure!(ids.len() + args.decode < args.max_ctx, "prompt {id}: {} + {} tokens exceed --max-ctx {}", ids.len(), args.decode, args.max_ctx);
            let force = if args.force_tokens.is_some() {
                let f = forced.get(id).ok_or_else(|| anyhow!("--force-tokens has no row for prompt {id}"))?;
                ensure!(f.len() >= args.decode.max(1), "--force-tokens row {id} has {} tokens, --decode needs {}", f.len(), args.decode.max(1));
                Some(f)
            } else {
                None
            };
            let logits = st.prefill(ids)?;
            if multi {
                out.calls.push(CallKind::Prefill(ids.len()));
            }
            let chosen = argmax(&logits);
            if let Some(d) = ld {
                d.write_row(Phase::Prefill, seq as u64, ids.len() - 1, &logits, chosen);
            }
            let mut cur = force.map(|f| f[0]).unwrap_or(chosen);
            let mut toks = vec![cur];
            for i in 0..args.decode {
                let pos = ids.len() + i;
                let (next, lg) = st.decode(cur, pos)?;
                if multi {
                    out.calls.push(CallKind::Decode);
                }
                if let Some(d) = ld {
                    d.write_row(Phase::Decode, seq as u64, pos, lg.as_deref().unwrap_or(&[]), next);
                }
                cur = match force {
                    Some(f) if i + 1 < args.decode => f[i + 1],
                    _ => next,
                };
                toks.push(cur);
            }
            st.end_prompt()?;
            out.tokens_total += toks.len();
            tokens_out.push(harness_cli::token_row(id, &toks));
        }
        Ok(out)
    }

    /// Captures the `MC-COLL` lines both rank threads print to fd 1 (RT-34) while forwarding every line unchanged.
    #[cfg(unix)]
    struct Tap {
        saved: i32,
        reader: std::thread::JoinHandle<Vec<(u64, u32)>>,
    }

    #[cfg(unix)]
    impl Tap {
        fn start() -> Result<Tap> {
            use std::io::{BufRead, Write};
            use std::os::fd::FromRawFd;
            let _ = std::io::stdout().flush();
            let mut fds = [0i32; 2];
            // SAFETY: plain fd plumbing on this process' own descriptors; every fd is closed or owned by a File below.
            let (saved, rd) = unsafe {
                ensure!(libc::pipe(fds.as_mut_ptr()) == 0, "pipe failed");
                let saved = libc::dup(1);
                ensure!(saved >= 0 && libc::dup2(fds[1], 1) >= 0, "dup2 failed");
                libc::close(fds[1]);
                (saved, fds[0])
            };
            // SAFETY: `fwd` owns a fresh duplicate of the original stdout, `rd` is the pipe read end.
            let (mut fwd, rdf) = unsafe { (std::fs::File::from_raw_fd(libc::dup(saved)), std::fs::File::from_raw_fd(rd)) };
            let reader = std::thread::spawn(move || {
                let mut seen = Vec::new();
                for line in std::io::BufReader::new(rdf).lines().map_while(|l| l.ok()) {
                    if let Some(c) = harness_cli::parse_coll(&line) {
                        seen.push(c);
                    }
                    let _ = writeln!(fwd, "{line}");
                }
                seen
            });
            Ok(Tap { saved, reader })
        }

        fn finish(self) -> Vec<(u64, u32)> {
            use std::io::Write;
            let _ = std::io::stdout().flush();
            // SAFETY: restores fd 1 (closing the pipe's last write end, which ends the reader) and closes the saved fd.
            unsafe {
                libc::dup2(self.saved, 1);
                libc::close(self.saved);
            }
            self.reader.join().unwrap_or_default()
        }
    }

    fn read_idx(dump: &Path) -> String {
        std::fs::read_to_string(dump.join("hidden").join("index.jsonl")).unwrap_or_default()
    }

    pub fn run_main() -> Result<()> {
        let argv: Vec<String> = std::env::args().skip(1).collect();
        let args = harness_cli::parse(&argv)?;
        if let Some(d) = &args.dump {
            harness_cli::check_dump_env(d, laiath_diag::diag_env!("LAIATH_DUMP_HIDDEN").ok().as_deref())?;
            std::fs::create_dir_all(d)?;
        }
        let prompts = harness_cli::parse_prompts(&std::fs::read_to_string(&args.prompts).with_context(|| format!("read {}", args.prompts.display()))?)?;
        let forced = match &args.force_tokens {
            Some(p) => harness_cli::parse_forced(&std::fs::read_to_string(p).with_context(|| format!("read {}", p.display()))?)?,
            None => Default::default(),
        };
        let shard1 = harness_cli::resolve_first_shard(&args.model_dir)?;
        let ld = match &args.dump {
            Some(d) => Some(LogitsDump::open(&d.join("logits"), false)?),
            None => None,
        };
        let multi = !matches!(args.cards, Cards::Single(_));

        #[cfg(unix)]
        let tap = if multi { Some(Tap::start()?) } else { None };

        let mut tokens_out = Vec::new();
        let mut checks: Option<[McChecks; 2]> = None;
        let result = (|| -> Result<Outcome> {
            if multi {
                let mut m = build_multi(&args, &shard1, ld.is_some())?;
                let o = drive(&mut m, &args, &prompts, &forced, ld.as_ref(), &mut tokens_out, true);
                checks = Some(std::mem::take(&mut m.checks));
                drop(m); // joins both workers: every MC-COLL line is out
                o
            } else {
                let mut s = Single::new(&shard1, args.max_ctx)?;
                drive(&mut s, &args, &prompts, &forced, ld.as_ref(), &mut tokens_out, false)
            }
        })();
        #[cfg(unix)]
        let seen = tap.map(|t| t.finish());
        #[cfg(not(unix))]
        let seen: Option<Vec<(u64, u32)>> = None;
        let out = result?;

        if let Some(d) = &args.dump {
            std::fs::write(d.join("tokens.jsonl"), tokens_out.join("\n") + "\n")?;
        }
        let mut ok = true;
        if let Some([c0, c1]) = &checks {
            if args.check_replicated {
                let (lines, _, _) = join_idx_lines(c0, c1);
                lines.iter().for_each(|l| println!("{l}"));
                let (lines, _) = join_moe_lines(c0, c1);
                lines.iter().for_each(|l| println!("{l}"));
                let r0: Vec<(u32, u64, bool)> = c0.idx.iter().map(|r| (r.layer, r.hash, r.sparse)).collect();
                let r1: Vec<(u32, u64)> = c1.idx.iter().map(|r| (r.layer, r.hash)).collect();
                let (equal, sparse) = harness_cli::layer_summary(&r0, &r1);
                println!("MC-IDX-HASH-SUMMARY equal={equal} sparse={sparse}");
                let m0: Vec<(u32, u64, bool)> = c0.moe.iter().map(|r| (r.layer, r.hash, false)).collect();
                let m1: Vec<(u32, u64)> = c1.moe.iter().map(|r| (r.layer, r.hash)).collect();
                println!("MC-MOE-IDS-SUMMARY equal={}", harness_cli::layer_summary(&m0, &m1).0);
                println!("{}", expert_hist_line(0, &c0.expert_counts));
                println!("{}", expert_hist_line(1, &c1.expert_counts));
            }
        }
        if let Some(seen) = seen {
            let (calls, bad) = harness_cli::coll_schedule(&out.calls, &seen);
            println!("MC-COLL-SCHEDULE {} calls={calls} mismatched={bad}", if bad == 0 { "ok" } else { "FAIL" });
            ok &= bad == 0;
        }
        let replicated = match (&args.dump, args.check_replicated) {
            (Some(d), true) => {
                if harness_cli::replicated_identical(&d.join("hidden"))? { "yes" } else { "no" }
            }
            _ => "n/a",
        };
        let layers = args.dump.as_deref().map(|d| harness_cli::count_layers(&read_idx(d))).unwrap_or(LAYERS);
        if ok {
            println!("MC-RUN PASS layers={layers} replicated_identical={replicated} tokens={}", out.tokens_total);
            Ok(())
        } else {
            println!("MC-RUN FAIL layers={layers} replicated_identical={replicated} tokens={}", out.tokens_total);
            bail!("collective schedule mismatch")
        }
    }
}
