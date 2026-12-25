// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Collectives for the 2-card layer (plan.md 2.3 / 2.4, contract C-COLL): per-call ids, the `Collective` trait,
//! `PeerLink` (Level Zero push, sycl only) and the test-only `HostLink`.

use anyhow::{Result, bail};

/// Which devices the two ranks use. `Loopback` = both ranks on one card (same FFI, repeated device index).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transport {
    Peer,
    Loopback,
}

impl Transport {
    /// Level Zero index per rank for cards `a` (rank 0) and `b` (rank 1).
    pub fn l0_pair(self, a: i32, b: i32) -> [i32; 2] {
        match self {
            Transport::Peer => [a, b],
            Transport::Loopback => [a, a],
        }
    }
}

/// Per-call collective ids. One call = one decode step or one prefill call; ids restart at 0 each call.
pub struct StepComm {
    n_ev: u32,
    next: u32,
    call: u64,
    max_ids: u32,
    overflow: bool,
    /// A gather was issued in the current call (rank 1's gather does not wait, so no all-reduce may follow it).
    gathered: bool,
}

impl StepComm {
    /// `n_ev = 2 * n_layers * (ceil(max_ctx / m_cap) + 1) + 1`: one extra chunk per call for the snapshot split
    /// (`snap_at` ends a chunk at the snapshot position); 1361 at 40 layers, 32768, 2048.
    pub fn new(n_layers: usize, max_ctx: usize, m_cap: usize) -> Self {
        let m_cap = m_cap.max(1);
        let n_ev = (2 * n_layers * (max_ctx.div_ceil(m_cap) + 1) + 1) as u32;
        Self { n_ev, next: 0, call: 0, max_ids: 0, overflow: false, gathered: false }
    }
    /// Marks a gather in this call.
    pub fn note_gather(&mut self) {
        self.gathered = true;
    }
    /// An all-reduce after a gather in the same call is refused: rank 1's gather pushes and does not wait, so a
    /// same-slot push of the next all-reduce could overwrite rank 0's receive buffer while rank 0 still reads it.
    pub fn check_reduce_allowed(&self) -> Result<()> {
        if self.gathered {
            bail!("all_reduce2 after gather_rows in the same call is not allowed (the gather is the last collective of a call)");
        }
        Ok(())
    }
    pub fn n_ev(&self) -> u32 {
        self.n_ev
    }
    /// Next collective id of this call; an error at `k >= n_ev` (never wraps).
    pub fn next_id(&mut self) -> Result<u32> {
        if self.next >= self.n_ev {
            self.overflow = true;
            bail!("collective id overflow: id {} >= n_ev {}", self.next, self.n_ev);
        }
        let k = self.next;
        self.next += 1;
        Ok(k)
    }
    /// Receive-buffer slot of collective `id`.
    pub fn slot(id: u32) -> usize {
        (id & 1) as usize
    }
    /// Ids handed out so far in the current call.
    pub fn ids(&self) -> u32 {
        self.next
    }
    /// Last id of the current call (for the drain), `None` when no collective ran.
    pub fn last_id(&self) -> Option<u32> {
        self.next.checked_sub(1)
    }
    /// Prints `MC-COLL call=<c> ids=<n> max_ids=<m> overflow=<0|1>` and resets the id counter.
    pub fn end_call(&mut self) {
        self.max_ids = self.max_ids.max(self.next);
        println!(
            "MC-COLL call={} ids={} max_ids={} overflow={}",
            self.call, self.next, self.max_ids, self.overflow as u8
        );
        self.call += 1;
        self.next = 0;
        self.gathered = false;
    }
}

pub trait Collective: Send {
    fn rank(&self) -> usize;
    /// In place `buf = rank0_partial + rank1_partial` (operand order by rank, so both ranks hold equal bits).
    fn all_reduce2(&self, sc: &mut StepComm, buf: *mut f32, n: usize) -> Result<()>;
    /// Rank 1 sends `bytes` from `src_rank1` to rank 0, which stores them at `dst_rank0`.
    /// Both ranks call it; the pointer of the other rank is ignored (null allowed).
    fn gather_rows(&self, sc: &mut StepComm, src_rank1: *const f32, dst_rank0: *mut f32, bytes: usize) -> Result<()>;
}

#[cfg(feature = "sycl")]
pub use peer::{McSync, PeerLink};

#[cfg(feature = "sycl")]
mod peer {
    use super::*;
    use core::ffi::c_void;
    use laiath_multicard_kernels::mc_peer::{DeviceCtx, WaitMode};

    /// Sync mode. `M2` (host wait, default) = wait mode 1; `M1` = wait mode 0, only on a box whose V03 printed `m1=yes`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
    pub enum McSync {
        M1,
        #[default]
        M2,
    }

    impl McSync {
        fn mode(self) -> WaitMode {
            match self {
                McSync::M1 => WaitMode::Device,
                McSync::M2 => WaitMode::Host,
            }
        }
    }

    /// Level Zero push link of one rank. The receive buffers are allocated by the owner of this card
    /// (`DeviceCtx::rx_alloc`); `peer_rx` are the peer's receive buffers, used only as push destinations.
    pub struct PeerLink {
        pub rank: usize,
        pub ctx: DeviceCtx,
        pub sync: McSync,
        pub own_rx: [*mut c_void; 2],
        pub peer_rx: [*mut c_void; 2],
        /// Gather receive buffers (>= logits half bytes on rank 0; >= 4 bytes on rank 1).
        pub own_gather_rx: *mut c_void,
        pub peer_gather_rx: *mut c_void,
    }
    // Raw pointers are USM addresses owned by the card setup; the link is moved to its worker thread once.
    unsafe impl Send for PeerLink {}

    fn ck(r: std::result::Result<(), i32>, what: &str) -> Result<()> {
        r.map_err(|e| anyhow::anyhow!("{what} failed: code {e}"))
    }

    impl Collective for PeerLink {
        fn rank(&self) -> usize {
            self.rank
        }

        fn all_reduce2(&self, sc: &mut StepComm, buf: *mut f32, n: usize) -> Result<()> {
            sc.check_reduce_allowed()?;
            let id = sc.next_id()?;
            let slot = StepComm::slot(id);
            let (r, k) = (self.rank as i32, id as i32);
            unsafe { ck(self.ctx.push(self.peer_rx[slot], buf as *const c_void, n * 4, r, k), "mc_push")? };
            ck(self.ctx.wait_coll(r, k, self.sync.mode()), "mc_wait_coll")?;
            let rx = self.own_rx[slot] as *const f32;
            let (a, b) = if self.rank == 0 { (buf as *const f32, rx) } else { (rx, buf as *const f32) };
            unsafe { ck(self.ctx.add_f32(buf, a, b, n), "mc_add_f32") }
        }

        fn gather_rows(&self, sc: &mut StepComm, src_rank1: *const f32, dst_rank0: *mut f32, bytes: usize) -> Result<()> {
            let id = sc.next_id()?;
            sc.note_gather();
            let (r, k) = (self.rank as i32, id as i32);
            if self.rank == 1 {
                unsafe { ck(self.ctx.push(self.peer_gather_rx, src_rank1 as *const c_void, bytes, r, k), "mc_push")? };
                Ok(())
            } else {
                // wait_coll needs both E[0][k] and E[1][k] signalled: rank 0 pushes a 4-byte token (nothing reads it).
                unsafe {
                    ck(self.ctx.push(self.peer_gather_rx, self.own_gather_rx as *const c_void, 4, r, k), "mc_push")?
                };
                ck(self.ctx.wait_coll(r, k, self.sync.mode()), "mc_wait_coll")?;
                unsafe { ck(self.ctx.copy_d2d(dst_rank0 as *mut c_void, self.own_gather_rx, bytes), "mc_copy_d2d") }
            }
        }
    }
}

/// Test-only in-process link: two threads exchange partials through shared memory.
#[cfg(test)]
pub(crate) mod host {
    use super::*;
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Condvar, Mutex, PoisonError};

    #[derive(Default)]
    struct Mailbox {
        // [rank] -> generation -> data. The reader removes its entry, so a rank that runs one call ahead
        // never overwrites a partial the peer has not read yet (a single cell per slot deadlocked: the
        // peer's wait for an exact generation never matched once the cell held the next one).
        ar: [HashMap<u64, Vec<f32>>; 2],
        gather: (u64, Vec<f32>),
    }
    struct Bus {
        m: Mutex<Mailbox>,
        cv: Condvar,
    }

    pub struct HostLink {
        rank: usize,
        bus: Arc<Bus>,
        ar_gen: AtomicU64,
        g_gen: AtomicU64,
    }

    impl HostLink {
        pub fn pair() -> (HostLink, HostLink) {
            let bus = Arc::new(Bus { m: Mutex::new(Mailbox::default()), cv: Condvar::new() });
            let mk = |rank| HostLink { rank, bus: bus.clone(), ar_gen: AtomicU64::new(0), g_gen: AtomicU64::new(0) };
            (mk(0), mk(1))
        }
    }

    /// `rank0_operand + rank1_operand`, fixed operand order (DA-1): `own` is this rank's operand.
    pub fn add_by_rank(rank: usize, own: f32, peer: f32) -> f32 {
        if rank == 0 { own + peer } else { peer + own }
    }

    impl Collective for HostLink {
        fn rank(&self) -> usize {
            self.rank
        }
        fn all_reduce2(&self, sc: &mut StepComm, buf: *mut f32, n: usize) -> Result<()> {
            sc.check_reduce_allowed()?;
            sc.next_id()?;
            let gen_ = self.ar_gen.fetch_add(1, Ordering::Relaxed) + 1;
            let own = unsafe { std::slice::from_raw_parts_mut(buf, n) };
            let mut g = self.bus.m.lock().unwrap_or_else(PoisonError::into_inner);
            g.ar[self.rank].insert(gen_, own.to_vec());
            self.bus.cv.notify_all();
            let peer = 1 - self.rank;
            let theirs = loop {
                if let Some(v) = g.ar[peer].remove(&gen_) {
                    break v;
                }
                g = self.bus.cv.wait(g).unwrap_or_else(PoisonError::into_inner);
            };
            for (o, p) in own.iter_mut().zip(theirs.iter()) {
                *o = add_by_rank(self.rank, *o, *p);
            }
            Ok(())
        }
        fn gather_rows(&self, sc: &mut StepComm, src_rank1: *const f32, dst_rank0: *mut f32, bytes: usize) -> Result<()> {
            sc.next_id()?;
            sc.note_gather();
            let gen_ = self.g_gen.fetch_add(1, Ordering::Relaxed) + 1;
            let n = bytes / 4;
            let mut g = self.bus.m.lock().unwrap_or_else(PoisonError::into_inner);
            if self.rank == 1 {
                g.gather = (gen_, unsafe { std::slice::from_raw_parts(src_rank1, n) }.to_vec());
                self.bus.cv.notify_all();
            } else {
                while g.gather.0 != gen_ {
                    g = self.bus.cv.wait(g).unwrap_or_else(PoisonError::into_inner);
                }
                unsafe { std::slice::from_raw_parts_mut(dst_rank0, n) }.copy_from_slice(&g.gather.1);
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::host::{HostLink, add_by_rank};
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn id_sequence_slots_and_overflow() {
        let mut sc = StepComm::new(40, 32768, 2048);
        assert_eq!(sc.n_ev(), 2 * 40 * 17 + 1);
        assert_eq!(sc.n_ev(), 1361);
        for want in 0..sc.n_ev() {
            let id = sc.next_id().unwrap();
            assert_eq!(id, want);
            assert_eq!(StepComm::slot(id), (want % 2) as usize);
        }
        assert!(sc.next_id().is_err());
        assert!(sc.next_id().is_err(), "never wraps");
        assert_eq!(sc.ids(), 1361);
        sc.end_call();
        assert_eq!(sc.next_id().unwrap(), 0, "ids restart at end_call");
        assert_eq!(sc.last_id(), Some(0));
        assert_eq!(sc.ids(), 1);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn n_ev_rounds_up() {
        assert_eq!(StepComm::new(1, 2049, 2048).n_ev(), 7);
        assert_eq!(StepComm::new(40, 1, 2048).n_ev(), 161);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn n_ev_counts_snapshot_split() {
        // 4000 tokens, max_ctx 4096, snap_at 1000: chunks [0,1000) [1000,3048) [3048,4000) = 3 chunks, 2 ids per
        // layer per chunk (+1 gather) = 241 ids, which fit n_ev = 2*40*(2+1)+1 = 241 with no overflow.
        let mut sc = StepComm::new(40, 4096, 2048);
        assert_eq!(sc.n_ev(), 241);
        let chunks = [1000usize, 2048, 952];
        assert_eq!(chunks.iter().sum::<usize>(), 4000);
        for _ in 0..chunks.len() * 2 * 40 + 1 {
            sc.next_id().expect("no overflow within one call");
        }
        assert_eq!(sc.ids(), 241);
        assert!(sc.next_id().is_err(), "id 241 would overflow");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn reduce_after_gather_refused() {
        let (l0, l1) = HostLink::pair();
        let run = |l: HostLink| {
            std::thread::spawn(move || {
                let mut sc = StepComm::new(4, 2048, 2048);
                let mut buf = vec![1f32; 4];
                let mut dst = vec![0f32; 4];
                l.gather_rows(&mut sc, buf.as_ptr(), dst.as_mut_ptr(), 16).unwrap();
                let refused = l.all_reduce2(&mut sc, buf.as_mut_ptr(), 4).is_err();
                sc.end_call();
                // After end_call the flag is cleared; the peer's refused call never touched the bus.
                (refused, sc.check_reduce_allowed().is_ok())
            })
        };
        let (h0, h1) = (run(l0), run(l1));
        assert_eq!(h0.join().unwrap(), (true, true), "rank 0 refuses, then allows after end_call");
        assert_eq!(h1.join().unwrap(), (true, true), "rank 1 refuses, then allows after end_call");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn transport_loopback_repeats_index() {
        assert_eq!(Transport::Peer.l0_pair(0, 1), [0, 1]);
        assert_eq!(Transport::Loopback.l0_pair(1, 0), [1, 1]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn add_order_rank_symmetric() {
        // rank 0 computes a + b, rank 1 computes b + a: equal bits for values where rounding matters.
        let (a, b) = (0.1f32, 1.0e8f32 + 0.3);
        let r0 = add_by_rank(0, a, b);
        let r1 = add_by_rank(1, b, a);
        assert_eq!(r0.to_bits(), r1.to_bits());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn loopback_allreduce() {
        let (l0, l1) = HostLink::pair();
        let run = |l: HostLink| {
            std::thread::spawn(move || {
                let r = l.rank();
                let mut sc = StepComm::new(40, 32768, 2048);
                let mut buf = vec![0f32; 16];
                for call in 0..1000u32 {
                    let s = call as f32 + 1.0;
                    for (i, v) in buf.iter_mut().enumerate() {
                        *v = s * if r == 0 { 0.1 } else { 0.7 } + i as f32;
                    }
                    let want: Vec<f32> =
                        (0..16).map(|i| add_by_rank(0, s * 0.1 + i as f32, s * 0.7 + i as f32)).collect();
                    l.all_reduce2(&mut sc, buf.as_mut_ptr(), 16).unwrap();
                    assert_eq!(buf, want);
                    if call % 100 == 0 {
                        let mut dst = vec![0f32; 16];
                        l.gather_rows(&mut sc, buf.as_ptr(), dst.as_mut_ptr(), 64).unwrap();
                        if r == 0 {
                            assert_eq!(dst, buf);
                        }
                    }
                    sc.end_call();
                }
                buf
            })
        };
        let (h0, h1) = (run(l0), run(l1));
        let (b0, b1) = (h0.join().unwrap(), h1.join().unwrap());
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&b0), bits(&b1));
    }
}
