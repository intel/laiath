// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Card discovery for the 2-card layer (plan.md section 4): Level Zero GPU list and `zeDeviceCanAccessPeer`.

use anyhow::Result;
use laiath_kernels::gpu::GpuDevice;

#[derive(Clone, Debug)]
pub struct CardInfo {
    /// Level Zero GPU index.
    pub l0_index: i32,
    pub name: String,
    /// `zeDeviceCanAccessPeer(this -> every other card)`; always false without the `sycl` feature.
    pub can_access_peer: bool,
}

#[derive(Clone, Debug)]
pub struct Topology {
    pub cards: Vec<CardInfo>,
}

#[cfg(feature = "sycl")]
fn peer_ok(i: i32, all: &[i32]) -> bool {
    use laiath_multicard_kernels::mc_peer::can_access_peer;
    let mut any = false;
    for &j in all {
        if j != i {
            any = true;
            if !matches!(can_access_peer(i, j), Ok(true)) {
                return false;
            }
        }
    }
    any
}

#[cfg(not(feature = "sycl"))]
fn peer_ok(_i: i32, _all: &[i32]) -> bool {
    false
}

/// Enumerates the visible GPUs and prints one `MC-TOPO card=<i> l0=<idx> name=<s> peer=<0|1>` line per card.
pub fn probe() -> Result<Topology> {
    let n = GpuDevice::device_count();
    let idx: Vec<i32> = (0..n.max(0)).collect();
    let mut cards = Vec::with_capacity(idx.len());
    for (card, &l0) in idx.iter().enumerate() {
        let (name, _, _) =
            GpuDevice::enumerate_device(l0).ok_or_else(|| anyhow::anyhow!("enumerate_device({l0}) failed"))?;
        let can_access_peer = peer_ok(l0, &idx);
        println!("MC-TOPO card={card} l0={l0} name={name} peer={}", can_access_peer as u8);
        cards.push(CardInfo { l0_index: l0, name, can_access_peer });
    }
    Ok(Topology { cards })
}
