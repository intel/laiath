// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Criterion microbenchmarks for the per-tag vram_tracker counters.
//
// PR-1 bench gate (unified-memory-tracking plan): the alloc/free fast
// path is now 6×3 atomic arrays + 1×3 global atomics on every call.
// We need p99 < 100 ns/op on `record_alloc_tagged` + `record_free_tagged`
// before PR-3 starts double-writing through the macro facade.
//
// Run:  cargo bench -p laiath-kernels --bench vram_tracker_bench

use criterion::{black_box, criterion_group, criterion_main, Criterion};

use laiath_kernels::vram_tracker::{
    record_alloc, record_alloc_tagged, record_free, record_free_tagged, snapshot_by_tag, Tag,
    TAG_COUNT,
};

// ---------------------------------------------------------------------------
// Bench 1: tagged alloc + free pair, rotating across all 6 tags.
// Measures the fast path that PR-3 will double-write into.
// ---------------------------------------------------------------------------
fn bench_tagged_alloc_free(c: &mut Criterion) {
    let tags = Tag::ALL;
    let mut idx: usize = 0;

    c.bench_function("vram_tracker/tagged_alloc_free_1024", |b| {
        b.iter(|| {
            let tag = tags[idx % TAG_COUNT];
            idx = idx.wrapping_add(1);
            record_alloc_tagged(black_box(1024), tag);
            record_free_tagged(black_box(1024), tag);
        });
    });
}

// ---------------------------------------------------------------------------
// Bench 2: untagged alloc + free (back-compat path, delegates to Tag::Other).
// Must be no slower than the tagged path — this verifies the delegation
// shim doesn't introduce visible overhead.
// ---------------------------------------------------------------------------
fn bench_untagged_alloc_free(c: &mut Criterion) {
    c.bench_function("vram_tracker/untagged_alloc_free_1024", |b| {
        b.iter(|| {
            record_alloc(black_box(1024));
            record_free(black_box(1024));
        });
    });
}

// ---------------------------------------------------------------------------
// Bench 3: snapshot_by_tag — 6×3 atomic loads. Operators / /v1/metrics
// scrape this; sub-microsecond is plenty but we want to know if it
// regresses.
// ---------------------------------------------------------------------------
fn bench_snapshot_by_tag(c: &mut Criterion) {
    c.bench_function("vram_tracker/snapshot_by_tag", |b| {
        b.iter(|| {
            let snap = snapshot_by_tag();
            black_box(snap);
        });
    });
}

criterion_group!(
    benches,
    bench_tagged_alloc_free,
    bench_untagged_alloc_free,
    bench_snapshot_by_tag,
);
criterion_main!(benches);
