// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! One card of the 2-card runtime: a per-card Level Zero context (`CardDevice`) and the OS thread that owns it
//! (`CardWorker`). Plan.md section 3 (S10) and 5.2. The context is created, bound and used on the worker
//! thread only and never migrates; the thread's `GpuDevice` is a non-owning `bound_view` with its own fault flag.
//! Block functions keep `gpu: &GpuDevice`: their allocations reach the bound context through the routed
//! entry points of laiath-kernels (C-CTX).

use std::sync::mpsc::{sync_channel, Receiver, RecvError, SyncSender};
use std::thread::JoinHandle;

use anyhow::{anyhow, Result};
use laiath_kernels::gpu::GpuDevice;
use laiath_multicard_kernels::mc_peer::{ctx_unbind, DeviceCtx, SharedCtx};

/// Per-card result of one command. `pos` is the post-step session position (plan 5.2).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RankOut {
    pub pos: usize,
    /// Sampled / logits payload of the step, if any (filled by the backend).
    pub tokens: Vec<u32>,
}

/// Reply of one worker for one command.
pub struct CardReply {
    pub rank: usize,
    pub result: Result<RankOut>,
}

/// Command sent to a worker. `Run` carries the backend's own command; `Shutdown` ends the thread.
pub enum CardCmd<C> {
    Run(C),
    Shutdown,
}

/// Per-card context handle. Destroys only its own context (drop); the shared context outlives it.
pub struct CardDevice {
    ctx: DeviceCtx,
    l0_index: i32,
}

impl CardDevice {
    /// Creates the per-card context for `l0_index`. Call on the worker thread of that card.
    pub fn create(l0_index: i32, shared: &SharedCtx) -> Result<Self> {
        let ctx = DeviceCtx::new(l0_index, shared).map_err(|rc| anyhow!("laiath_mc_ctx_create(l0={l0_index}) rc={rc}"))?;
        Ok(Self { ctx, l0_index })
    }

    /// Binds the context to the calling thread.
    pub fn bind(&self) -> Result<()> {
        self.ctx.bind().map_err(|rc| anyhow!("laiath_mc_ctx_bind(l0={}) rc={rc}", self.l0_index))
    }

    pub fn ctx(&self) -> &DeviceCtx {
        &self.ctx
    }

    pub fn l0_index(&self) -> i32 {
        self.l0_index
    }
}

/// What a worker runs. Production: `GpuBackend`; tests: a fake.
pub trait CardBackend: Send + 'static {
    /// Backend command (token ids, positions, slot / block ids, ...).
    type Cmd: Send + 'static;

    /// Runs on the worker thread before anything else: create the card's context. `None` for a backend with
    /// no device (tests). A returned device is bound to the worker thread by the worker.
    fn make_device(&mut self, _rank: usize, _l0_index: i32) -> Result<Option<CardDevice>> {
        Ok(None)
    }

    /// Runs once after the context is bound: load the shard, allocate pools.
    fn init(&mut self, _rank: usize, _gpu: &GpuDevice) -> Result<()> {
        Ok(())
    }

    /// Runs one command. An `Err` is sent back as the reply; the worker keeps serving.
    fn exec(&mut self, rank: usize, gpu: &GpuDevice, cmd: Self::Cmd) -> Result<RankOut>;
}

/// One OS thread per card with a bounded command channel (capacity 4) and a reply channel.
pub struct CardWorker<B: CardBackend> {
    rank: usize,
    tx: Option<SyncSender<CardCmd<B::Cmd>>>,
    rx: Receiver<CardReply>,
    join: Option<JoinHandle<()>>,
}

impl<B: CardBackend> CardWorker<B> {
    /// Spawns the card thread: make device, bind, `bound_view(l0_index)`, `init`, then serve commands.
    /// The init result is the first reply (`recv` it once before sending commands).
    pub fn spawn(rank: usize, l0_index: i32, mut backend: B) -> CardWorker<B> {
        let (tx, cmd_rx) = sync_channel::<CardCmd<B::Cmd>>(4);
        let (reply_tx, rx) = std::sync::mpsc::channel::<CardReply>();
        let join = std::thread::Builder::new()
            .name(format!("mc-card-{rank}"))
            .spawn(move || {
                let device = match backend.make_device(rank, l0_index) {
                    Ok(d) => d,
                    Err(e) => {
                        let _ = reply_tx.send(CardReply { rank, result: Err(e) });
                        return;
                    }
                };
                if let Some(d) = &device {
                    if let Err(e) = d.bind() {
                        let _ = reply_tx.send(CardReply { rank, result: Err(e) });
                        return;
                    }
                }
                let gpu = GpuDevice::bound_view(l0_index);
                let init = backend.init(rank, &gpu).map(|_| RankOut::default());
                let failed = init.is_err();
                let _ = reply_tx.send(CardReply { rank, result: init });
                if !failed {
                    while let Ok(cmd) = cmd_rx.recv() {
                        match cmd {
                            CardCmd::Shutdown => break,
                            CardCmd::Run(c) => {
                                let result = backend.exec(rank, &gpu, c);
                                if reply_tx.send(CardReply { rank, result }).is_err() {
                                    break;
                                }
                            }
                        }
                    }
                }
                // Drop order: view, backend (frees its pools while the context is alive), then unbind and
                // destroy the context.
                drop(gpu);
                drop(backend);
                if device.is_some() {
                    let _ = ctx_unbind();
                }
                drop(device);
            })
            .expect("spawn card worker thread");
        CardWorker { rank, tx: Some(tx), rx, join: Some(join) }
    }

    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Queues a command; blocks while 4 commands are already queued. `Err` when the worker thread is gone.
    pub fn send(&self, cmd: B::Cmd) -> Result<()> {
        self.tx
            .as_ref()
            .ok_or_else(|| anyhow!("rank {} worker already shut down", self.rank))?
            .send(CardCmd::Run(cmd))
            .map_err(|_| anyhow!("rank {} worker thread exited", self.rank))
    }

    /// Waits for the next reply (the init reply first, then one per command).
    pub fn recv(&self) -> std::result::Result<CardReply, RecvError> {
        self.rx.recv()
    }

    /// Asks the thread to exit and joins it.
    pub fn shutdown(&mut self) {
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(CardCmd::Shutdown);
        }
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

impl<B: CardBackend> Drop for CardWorker<B> {
    fn drop(&mut self) {
        self.shutdown();
    }
}
