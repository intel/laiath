// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Prompt-offset hint resolution (plan K2): turns the `engine.prompt_offset_hint`
//! extras value into an aligned token position P, or a reason to ignore it.
//!
//! Pure functions only; no engine state is touched here. The hint is advisory:
//! every failure maps to a `HintIgnore` reason and never to an error.
#![allow(dead_code)]

use laiath_model::tokenizer::ChatMessage;

/// Parsed hint: message index into the engine message list and a byte offset
/// into that message's text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct HintSpec {
    pub msg_index: usize,
    pub byte_offset: usize,
}

/// Reason a hint is ignored (log `reason=`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HintIgnore {
    Malformed,
    MsgOutOfRange,
    ByteOutOfRange,
    NotCharBoundary,
    Unmappable,
    SubChunk,
    BeyondPersist,
    NoGdn,
    RadixOff,
    PastStart,
    NearStart,
    PinCapFull,
    PinKvBudget,
    Grouped,
    InReplay,
    SnapCap,
    MtpBypass,
    Q4mBatch,
}

impl HintIgnore {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            HintIgnore::Malformed => "malformed",
            HintIgnore::MsgOutOfRange => "msg_out_of_range",
            HintIgnore::ByteOutOfRange => "byte_out_of_range",
            HintIgnore::NotCharBoundary => "not_char_boundary",
            HintIgnore::Unmappable => "unmappable",
            HintIgnore::SubChunk => "sub_chunk",
            HintIgnore::BeyondPersist => "beyond_persist",
            HintIgnore::NoGdn => "no_gdn",
            HintIgnore::RadixOff => "radix_off",
            HintIgnore::PastStart => "past_start",
            HintIgnore::NearStart => "near_start",
            HintIgnore::PinCapFull => "pin_cap_full",
            HintIgnore::PinKvBudget => "pin_kv_budget",
            HintIgnore::Grouped => "grouped",
            HintIgnore::InReplay => "in_replay",
            HintIgnore::SnapCap => "snap_cap",
            HintIgnore::MtpBypass => "mtp_bypass",
            HintIgnore::Q4mBatch => "q4m_batch",
        }
    }
}

/// Parse `"<engine_msg_index>:<byte_offset>"`.
pub(crate) fn parse_hint(s: &str) -> Result<HintSpec, HintIgnore> {
    let (a, b) = s.trim().split_once(':').ok_or(HintIgnore::Malformed)?;
    let msg_index = a.trim().parse::<usize>().map_err(|_| HintIgnore::Malformed)?;
    let byte_offset = b.trim().parse::<usize>().map_err(|_| HintIgnore::Malformed)?;
    Ok(HintSpec { msg_index, byte_offset })
}

/// Where one `engine.prompt_offset_hints` entry points.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HintPoint {
    Message(HintSpec),
    /// End of the prompt history (the persist length).
    End,
}

/// One `engine.prompt_offset_hints` entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct HintEntry {
    pub point: HintPoint,
    /// Pin the snapshot in the radix tree (else keep it only through this
    /// request's snapshot thinning).
    pub hard: bool,
}

/// Parse `"<msg>:<byte>:<hard|none>"` / `"end:<hard|none>"` entries joined by `;`
/// (at most 4).
pub(crate) fn parse_hints(s: &str) -> Result<Vec<HintEntry>, HintIgnore> {
    let v = s
        .split(';')
        .map(|e| {
            let f: Vec<&str> = e.trim().split(':').map(str::trim).collect();
            let (point, rest) = match f.as_slice() {
                ["end", rest @ ..] => (HintPoint::End, rest),
                [a, b, rest @ ..] => (
                    HintPoint::Message(HintSpec {
                        msg_index: a.parse().map_err(|_| HintIgnore::Malformed)?,
                        byte_offset: b.parse().map_err(|_| HintIgnore::Malformed)?,
                    }),
                    rest,
                ),
                _ => return Err(HintIgnore::Malformed),
            };
            let hard = match rest {
                ["hard"] => true,
                ["none"] => false,
                _ => return Err(HintIgnore::Malformed),
            };
            Ok(HintEntry { point, hard })
        })
        .collect::<Result<Vec<_>, _>>()?;
    if v.is_empty() || v.len() > 4 {
        return Err(HintIgnore::Malformed);
    }
    Ok(v)
}

/// The hint the single-hint plan resolves and pins, and the remaining entries
/// (snapshot boundaries only). `list` (from `engine.prompt_offset_hints`) wins over
/// `single` (`engine.prompt_offset_hint`), except when the list has no `hard` entry:
/// then `single` is the pinned point and every list entry stays a boundary. Only the
/// first `hard` entry pins; a later `hard` entry is kept as a boundary.
pub(crate) fn split_hints(
    single: Option<&str>,
    list: Option<&str>,
) -> Result<(Option<HintEntry>, Vec<HintEntry>), HintIgnore> {
    if let Some(l) = list {
        let mut v = parse_hints(l)?;
        let primary = match (v.iter().position(|e| e.hard), single) {
            (Some(i), _) => Some(v.remove(i)),
            (None, Some(s)) => Some(HintEntry { point: HintPoint::Message(parse_hint(s)?), hard: true }),
            (None, None) => None,
        };
        return Ok((primary, v));
    }
    match single {
        Some(s) => Ok((Some(HintEntry { point: HintPoint::Message(parse_hint(s)?), hard: true }), Vec::new())),
        None => Ok((None, Vec::new())),
    }
}

/// Echo reason when a request sends both the singular hint and an array:
/// `array_no_hard` (the singular is used) or `array_hard` (the array overrides it).
/// None unless both are present and the array parses.
pub(crate) fn single_with_array(single: bool, list: Option<&str>) -> Option<&'static str> {
    let v = parse_hints(list.filter(|_| single)?).ok()?;
    Some(if v.iter().any(|e| e.hard) { "array_hard" } else { "array_no_hard" })
}

/// Rows a forced boundary must leave before it (past the resume point) and after it
/// (to the prompt end), so no 1..=64-row prefill window is created around it.
pub(crate) const BOUNDARY_MIN_WINDOW: usize = 65;

/// Whether boundary `p` can be forced in a prompt of `prompt_len` tokens that resumes
/// at `done` (0 = cold).
pub(crate) fn boundary_ok(p: usize, done: usize, prompt_len: usize) -> bool {
    p >= done + BOUNDARY_MIN_WINDOW && p + BOUNDARY_MIN_WINDOW <= prompt_len
}

/// First char of U+E000..U+F8FF that occurs in no message.
fn pick_sentinel(msgs: &[ChatMessage]) -> Option<char> {
    (0xE000u32..=0xF8FF)
        .filter_map(char::from_u32)
        .find(|c| !msgs.iter().any(|m| m.content.contains(*c)))
}

/// Rendered byte offset R of the hinted point.
///
/// `raw` (raw completions): the prompt is the last message and R = byte_offset.
/// Otherwise a sentinel char is inserted at `byte_offset` of message
/// `msg_index`, the conversation is rendered, and R is the sentinel's byte index;
/// the text before it must equal the unmodified render (else `unmappable`).
///
/// `clamp_trailing_ws` (map-only archs): when the exact attempt is `Unmappable` and the
/// point lies past the trimmed content end, retry once at the trimmed end. Map-only pins
/// nothing, so the logged point may move up to the trimmed end; Force archs keep the
/// exact point and the existing `Unmappable` outcome.
pub(crate) fn rendered_offset<F>(
    render: F,
    msgs: &[ChatMessage],
    spec: &HintSpec,
    raw: bool,
    clamp_trailing_ws: bool,
) -> Result<usize, HintIgnore>
where
    F: Fn(&[ChatMessage]) -> Result<String, String>,
{
    let res = rendered_offset_exact(&render, msgs, spec, raw);
    if !raw && clamp_trailing_ws && res == Err(HintIgnore::Unmappable) {
        if let Some(msg) = msgs.get(spec.msg_index) {
            let end = msg.content.trim_end().len();
            if spec.byte_offset > end {
                let clamped = HintSpec { msg_index: spec.msg_index, byte_offset: end };
                return rendered_offset_exact(&render, msgs, &clamped, raw);
            }
        }
    }
    res
}

fn rendered_offset_exact<F>(
    render: F,
    msgs: &[ChatMessage],
    spec: &HintSpec,
    raw: bool,
) -> Result<usize, HintIgnore>
where
    F: Fn(&[ChatMessage]) -> Result<String, String>,
{
    let idx = if raw {
        msgs.len().checked_sub(1).ok_or(HintIgnore::MsgOutOfRange)?
    } else {
        spec.msg_index
    };
    let msg = msgs.get(idx).ok_or(HintIgnore::MsgOutOfRange)?;
    if spec.byte_offset > msg.content.len() {
        return Err(HintIgnore::ByteOutOfRange);
    }
    if !msg.content.is_char_boundary(spec.byte_offset) {
        return Err(HintIgnore::NotCharBoundary);
    }
    if raw {
        return Ok(spec.byte_offset);
    }
    let sentinel = pick_sentinel(msgs).ok_or(HintIgnore::Unmappable)?;
    let mut marked: Vec<ChatMessage> = msgs.to_vec();
    marked[idx].content.insert(spec.byte_offset, sentinel);
    let orig = render(msgs).map_err(|_| HintIgnore::Unmappable)?;
    let with_mark = render(&marked).map_err(|_| HintIgnore::Unmappable)?;
    let r = with_mark.find(sentinel).ok_or(HintIgnore::Unmappable)?;
    if with_mark.matches(sentinel).count() != 1 || orig.len() < r || orig.as_bytes()[..r] != with_mark.as_bytes()[..r] {
        return Err(HintIgnore::Unmappable);
    }
    Ok(r)
}

/// Token index T: the largest t such that the bytes of `ids[..t]` are a prefix of
/// `rendered[..r]` (verified byte-equal). Ids whose bytes diverge from the rendered
/// text before `r` (for example a spliced prompt) give `unmappable`.
pub(crate) fn token_index(
    ids: &[u32],
    token_bytes: &[Vec<u8>],
    rendered: &str,
    r: usize,
) -> Result<usize, HintIgnore> {
    let text = rendered.as_bytes();
    if r > text.len() {
        return Err(HintIgnore::Unmappable);
    }
    let mut pos = 0usize;
    for (t, &id) in ids.iter().enumerate() {
        if pos == r {
            return Ok(t);
        }
        let b = token_bytes.get(id as usize).ok_or(HintIgnore::Unmappable)?;
        if pos + b.len() > r {
            // token straddles R: T is the start of that token
            return Ok(t);
        }
        if text[pos..pos + b.len()] != b[..] {
            return Err(HintIgnore::Unmappable);
        }
        pos += b.len();
    }
    if pos == r {
        Ok(ids.len())
    } else {
        Err(HintIgnore::Unmappable)
    }
}

/// Align T down to the global snapshot grid `c`.
pub(crate) fn align_down(
    t: usize,
    c: usize,
    page_size: usize,
    persist_len: usize,
) -> Result<usize, HintIgnore> {
    if c == 0 {
        return Err(HintIgnore::Unmappable);
    }
    let p = t / c * c;
    if p == 0 {
        return Err(HintIgnore::SubChunk);
    }
    if p > persist_len {
        return Err(HintIgnore::BeyondPersist);
    }
    if page_size > 0 && p % page_size != 0 {
        return Err(HintIgnore::Unmappable);
    }
    Ok(p)
}

/// Grid the hint aligns to: a map-only arch pins nothing, so the KV page is enough
/// (a hint below one prefill chunk still resolves); every other arch uses `chunk`.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn hint_grid(map_only: bool, chunk: usize, page: usize) -> usize {
    if map_only && page > 0 {
        page
    } else {
        chunk
    }
}

/// The request starts from a radix snapshot at `done` and P is 1..=64 rows past it.
pub(crate) fn near_start(done: usize, p: usize) -> bool {
    p > done && p - done <= 64
}

/// Forced chunk ends at the end of every image or video block (`spans` = (start, len): a pad run for an
/// image, the whole envelope for a video) of a GDN prompt that starts at `start` (0 cold, else the radix
/// snapshot it replays from), ascending. GDN rungs exist only at chunk ends, so a vision prompt that fits
/// one chunk has no rung past its blocks and a repeat, a shared-prefix request or the next conversation
/// turn replays from 0 or from an earlier block. Every request of the prompt (radix on or off) cuts at
/// every block end, so a hit's replay from one block end runs the same chunk shapes as the cold prefill.
/// An end is left out when the chunk before it would be 1..=64 rows past `start` (the scheduler drops
/// those, and drops such an end past each later chunk start too) or the tail after it under 2 rows.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn vision_block_ends(
    spans: impl IntoIterator<Item = (usize, usize)>,
    prompt_len: usize,
    start: usize,
) -> Vec<usize> {
    let mut ends: Vec<usize> = spans
        .into_iter()
        .map(|(s, len)| s + len)
        .filter(|&p| p > start + 64 && p + 2 <= prompt_len)
        .collect();
    ends.sort_unstable();
    ends.dedup();
    ends
}

/// KV block budget for pinned prefixes: the env value when it parses, else
/// `min(pool/4, pool - n * ctx_blocks)` with `n` the full-length sessions the pool can
/// hold at once (`max(1, max_concurrent)`, at most `pool / ctx_blocks`). Reserving more
/// sessions than the pool holds protects nothing and left no budget (2 x 256K on 4544
/// blocks gave 0, so no pin ever fit); now the pins fit next to one full-length session.
pub(crate) fn pin_kv_budget_blocks(
    pool_blocks: usize,
    max_concurrent: usize,
    ctx_blocks: usize,
    env: Option<&str>,
) -> usize {
    if let Some(v) = env.and_then(|s| s.trim().parse::<usize>().ok()) {
        return v;
    }
    let n = max_concurrent.max(1).min(pool_blocks / ctx_blocks.max(1));
    (pool_blocks / 4).min(pool_blocks.saturating_sub(n * ctx_blocks))
}

/// Hints are ignored when the model has no GDN state to pin, has sliding-window
/// layers, the request bypasses the radix tree, or it is a prefill-group member.
pub(crate) fn hint_static_ignore(
    gdn: bool,
    swa: bool,
    radix_on: bool,
    grouped: bool,
) -> Option<HintIgnore> {
    if !gdn || swa {
        Some(HintIgnore::NoGdn)
    } else if !radix_on {
        Some(HintIgnore::RadixOff)
    } else if grouped {
        Some(HintIgnore::Grouped)
    } else {
        None
    }
}

/// True when a warm replay covers boundary `p`: a radix resume (`done > 0`) replays up
/// to the forced pin cut, or to the end without one, in one forward call that captures
/// only at its end.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn boundary_in_replay(p: usize, done: usize, cut: Option<usize>) -> bool {
    done > 0 && cut.map_or(true, |c| p < c)
}

/// Chunk-grid point of an unpinned boundary at token `t`, or why it gets none.
pub(crate) fn boundary_point(
    t: usize,
    chunk: usize,
    page: usize,
    persist_len: usize,
    prompt_len: usize,
    done: usize,
    cut: Option<usize>,
) -> Result<usize, HintIgnore> {
    let p = align_down(t, chunk, page, persist_len)?;
    if p <= done {
        Err(HintIgnore::PastStart)
    } else if !boundary_ok(p, done, prompt_len) {
        Err(HintIgnore::NearStart)
    } else if boundary_in_replay(p, done, cut) {
        Err(HintIgnore::InReplay)
    } else {
        Ok(p)
    }
}

/// Non-pin boundaries a request may keep under retention cap `k`. The ladder evicts
/// only an unprotected rung, so at most `k - 1` positions may be protected; the pin P,
/// the DFlash2 anchor and the resume point (disk-tier thinning protects `snap_pos`)
/// take one each.
pub(crate) fn boundary_room(k: usize, pin: bool, anchor: bool, resumed: bool) -> usize {
    (k.max(1) - 1).saturating_sub(pin as usize + anchor as usize + resumed as usize)
}

/// Why the boundary entries of a request are ignored, or None when they apply.
/// Qwen4Moe MTP batch rows (`q4m_row`) run `q4m_prefill_chunk`, which never splits
/// at a boundary nor protects it, so boundaries are ignored there (never echoed
/// resolved).
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn boundary_unsupported(
    gdn: bool,
    swa: bool,
    radix_on: bool,
    grouped: bool,
    q4m_row: bool,
) -> Option<&'static str> {
    if grouped {
        Some("grouped")
    } else if q4m_row {
        Some(HintIgnore::Q4mBatch.as_str())
    } else if !radix_on {
        Some("radix_off")
    } else if !gdn || swa {
        Some("no_gdn")
    } else {
        None
    }
}

/// Static decision of the hint gate (plan C-HINT).
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HintStatic {
    Ignore(HintIgnore),
    /// Map the hint and log it, pin nothing (sliding-window arch without GDN state).
    MapOnly,
    /// Continue to the admission step.
    Proceed,
}

/// `hint_static_ignore` plus the map-only arm: an arch with `map_only_arch` and no GDN
/// layer maps the hint (ignoring sliding-window layers) but never pins; every other
/// arch decides exactly as `hint_static_ignore`.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn hint_static_mode(
    gdn: bool,
    swa: bool,
    radix_on: bool,
    grouped: bool,
    map_only_arch: bool,
) -> HintStatic {
    if map_only_arch && !gdn {
        if !radix_on {
            HintStatic::Ignore(HintIgnore::RadixOff)
        } else if grouped {
            HintStatic::Ignore(HintIgnore::Grouped)
        } else {
            HintStatic::MapOnly
        }
    } else {
        match hint_static_ignore(gdn, swa, radix_on, grouped) {
            Some(r) => HintStatic::Ignore(r),
            None => HintStatic::Proceed,
        }
    }
}

/// Facts the admission step knows once P and the radix match are resolved.
#[derive(Debug, Clone, Copy)]
pub(crate) struct HintAdmissionFacts {
    pub gdn: bool,
    pub swa: bool,
    pub radix_on: bool,
    pub grouped: bool,
    /// The matched path already holds a resident snapshot at P.
    pub matched_has_p: bool,
    /// The request starts from a radix snapshot at or past P.
    pub start_ge_p: bool,
    /// `near_start(done, P)`.
    pub near_start: bool,
    /// `gdn_pin_kv_fits(ceil(P / tokens_per_block))`.
    pub kv_fits: bool,
}

/// Admission outcome (plan K5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HintAdmission {
    Ignored(HintIgnore),
    /// The matched path holds P: refresh the pin, protect P, force no boundary.
    Refresh,
    /// Force a chunk boundary at P and pin once the snapshot entry is resident.
    Force,
}

pub(crate) fn hint_admission_decision(f: &HintAdmissionFacts) -> HintAdmission {
    if let Some(r) = hint_static_ignore(f.gdn, f.swa, f.radix_on, f.grouped) {
        return HintAdmission::Ignored(r);
    }
    if f.matched_has_p {
        HintAdmission::Refresh
    } else if f.start_ge_p {
        HintAdmission::Ignored(HintIgnore::PastStart)
    } else if f.near_start {
        HintAdmission::Ignored(HintIgnore::NearStart)
    } else if !f.kv_fits {
        HintAdmission::Ignored(HintIgnore::PinKvBudget)
    } else {
        HintAdmission::Force
    }
}

/// GDN pin cap: the env value when it parses, else `max(1, cache_capacity / 4)`
/// for `cache_capacity >= 2`, else 0 (plan K4).
pub(crate) fn gdn_pin_cap(cache_capacity: usize, env: Option<&str>) -> usize {
    if let Some(v) = env.and_then(|s| s.trim().parse::<usize>().ok()) {
        return v;
    }
    if cache_capacity >= 2 {
        (cache_capacity / 4).max(1)
    } else {
        0
    }
}

/// What a hinted follower does at the prefill partition this tick (plan K6).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HintFollow {
    /// Prefill as usual (cancelled, or already past its first chunk).
    Run,
    /// The leader's save lock is still live: skip this tick.
    Defer,
    /// The lock is gone and the request holds the snapshot at P: prefill from it.
    Seed,
    /// The lock is gone and no snapshot at P was harvested: save it itself.
    Takeover,
    /// The lock is gone, no snapshot at P, and the leader's publish did not land:
    /// stop following and prefill unaided (plan K6-c).
    Skip,
}

/// Token-bytes table of the served vocabulary, decoded once per process (plan K2,
/// F7); `build` runs on the first hinted request only. One model per engine
/// process, so a process-wide cell equals a per-engine one.
pub(crate) fn cached_token_bytes(build: impl FnOnce() -> Vec<Vec<u8>>) -> &'static [Vec<u8>] {
    static TABLE: std::sync::OnceLock<Vec<Vec<u8>>> = std::sync::OnceLock::new();
    TABLE.get_or_init(build)
}

/// Does a Force plan take the save lock? Only with `--prefix-wait`
/// (`LAIATH_PREFIX_WAIT`, issue #101: the dedup is opt-in) and `max_concurrent > 1`
/// (plan K6-d: no lock and no publish at `max_concurrent` 1). Without the lock a
/// hinted request keeps its forced boundary and pin but never leads or follows.
pub(crate) fn hint_takes_save_lock(force: bool, max_concurrent: usize, prefix_wait: bool) -> bool {
    prefix_wait && force && max_concurrent > 1
}

/// Pure follower decision. `harvested_p` = the request's snapshot start is exactly P.
/// A cancelled request or one past its first chunk never waits.
pub(crate) fn hint_follower_decision(
    cancelled: bool,
    started: bool,
    lock_in_flight: bool,
    harvested_p: bool,
    lead_gave_up: bool,
) -> HintFollow {
    if cancelled || started {
        HintFollow::Run
    } else if lock_in_flight {
        HintFollow::Defer
    } else if harvested_p {
        HintFollow::Seed
    } else if lead_gave_up {
        HintFollow::Skip
    } else {
        HintFollow::Takeover
    }
}

/// Does a hinted request wait on the `prompt_len/2` pending-reservation rule?
/// Never: a leader waiting on a reservation held by a follower that waits on the
/// leader's lock would be a cycle (plan K6).
pub(crate) fn hint_waits_on_reservation(hinted: bool) -> bool {
    !hinted
}

/// Why a leader slot left before publishing (plan K6, RT-55).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HintReleaseReason {
    Cancel,
    PrefillError,
    AdmissionReject,
    FinalizeError,
    /// Ignored after the lock, no GDN slot at P, cap_full or kv_budget at P.
    NotPinned,
    Shutdown,
    /// The request was preempted (priority scheduling): its checkpoint is published first.
    Preempt,
}

impl HintReleaseReason {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Cancel => "cancel",
            Self::PrefillError => "prefill_error",
            Self::AdmissionReject => "admission_reject",
            Self::FinalizeError => "finalize_error",
            Self::NotPinned => "not_pinned",
            Self::Shutdown => "shutdown",
            Self::Preempt => "preempt",
        }
    }
}

/// Per-slot hint save state: the leader's lock guard, or the follower marker.
/// Dropping a holder that still owns an unpublished guard emits exactly one
/// `prompt_hint_save role=lead outcome=released` line and releases the lock.
#[derive(Default)]
pub(crate) struct HintSaveHolder {
    guard: Option<laiath_cache::radix::HintSaveGuard>,
    follower: bool,
    /// The leader's publish did not land (plan K6-c); a follower then skips.
    lead_gave_up: bool,
    p: usize,
    reason: Option<(HintReleaseReason, usize)>,
}

impl HintSaveHolder {
    /// Leader at admission: until `admitted()` the reason is `admission_reject`.
    pub(crate) fn lead(guard: laiath_cache::radix::HintSaveGuard, p: usize) -> Self {
        Self { guard: Some(guard), follower: false, lead_gave_up: false, p, reason: Some((HintReleaseReason::AdmissionReject, 0)) }
    }

    pub(crate) fn follow(p: usize) -> Self {
        Self { guard: None, follower: true, lead_gave_up: false, p, reason: None }
    }

    /// The slot is registered: a later drop without a reason is a shutdown.
    pub(crate) fn admitted(&mut self) {
        if self.reason.is_some_and(|(r, _)| r == HintReleaseReason::AdmissionReject) {
            self.reason = None;
        }
    }

    pub(crate) fn is_follower(&self) -> bool {
        self.follower
    }

    pub(crate) fn is_lead(&self) -> bool {
        self.guard.is_some()
    }

    /// A follower took the save over: it now owns `guard`.
    pub(crate) fn take_over(&mut self, guard: laiath_cache::radix::HintSaveGuard) {
        self.guard = Some(guard);
        self.follower = false;
        self.reason = None;
    }

    /// A follower stops waiting (the snapshot was harvested or is present).
    pub(crate) fn stop_following(&mut self) {
        self.follower = false;
    }

    pub(crate) fn p(&self) -> usize {
        self.p
    }

    /// Leader gave up: mark this follower so it skips instead of taking over.
    pub(crate) fn mark_lead_gave_up(&mut self) {
        self.lead_gave_up = true;
    }

    pub(crate) fn lead_gave_up(&self) -> bool {
        self.lead_gave_up
    }

    /// Record why the slot leaves before publishing (first call wins); `pos` is
    /// the slot's `session.pos`. Does nothing for a holder without a guard.
    pub(crate) fn release_reason(&mut self, reason: HintReleaseReason, pos: usize) {
        if self.guard.is_some() && self.reason.is_none() {
            self.reason = Some((reason, pos));
        }
    }

    /// `(reason, pos, p)` of the release line `Drop` would emit; `None` when no
    /// unpublished guard is owned.
    pub(crate) fn release_record(&self) -> Option<(HintReleaseReason, usize, usize)> {
        self.guard.as_ref()?;
        let (r, pos) = self.reason.unwrap_or((HintReleaseReason::Shutdown, 0));
        Some((r, pos, self.p))
    }

    /// The publish landed (or the entry was already present): release the lock.
    pub(crate) fn publish_done(&mut self) {
        if let Some(g) = self.guard.take() {
            g.publish_done();
        }
        self.reason = None;
    }
}

impl Drop for HintSaveHolder {
    fn drop(&mut self) {
        if let Some((reason, pos, p)) = self.release_record() {
            tracing::info!(
                event = "prompt_hint_save",
                role = "lead",
                outcome = "released",
                reason = reason.as_str(),
                pos = pos,
                p = p,
            );
        }
    }
}

#[cfg(test)]
mod dedup_tests {
    use super::*;
    use laiath_cache::radix::{HintSaveDecision, RadixTree};
    use std::sync::Arc;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn follower_decision_rows() {
        use HintFollow::*;
        let d = hint_follower_decision;
        // (cancelled, started, in flight, harvested == P, lead gave up)
        assert_eq!(d(true, false, true, false, false), Run);
        assert_eq!(d(true, false, false, true, false), Run);
        assert_eq!(d(false, true, true, false, false), Run);
        assert_eq!(d(false, true, false, false, false), Run);
        assert_eq!(d(false, false, true, false, false), Defer);
        assert_eq!(d(false, false, true, true, false), Defer);
        assert_eq!(d(false, false, false, true, false), Seed);
        assert_eq!(d(false, false, false, false, false), Takeover);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn follower_give_up_rows() {
        use HintFollow::*;
        let d = hint_follower_decision;
        // lock gone, P not harvested, leader gave up -> Skip
        assert_eq!(d(false, false, false, false, true), Skip);
        // leader dropped without a publish attempt (flag unset) -> Takeover
        assert_eq!(d(false, false, false, false, false), Takeover);
        // leader published (harvested at P) -> Seed, even with the flag set
        assert_eq!(d(false, false, false, true, false), Seed);
        assert_eq!(d(false, false, false, true, true), Seed);
        // the lock still live or cancelled/started: the flag changes nothing
        assert_eq!(d(false, false, true, false, true), Defer);
        assert_eq!(d(true, false, false, false, true), Run);
        assert_eq!(d(false, true, false, false, true), Run);
        // two followers of one leader that gave up: both Skip, neither waits
        let tree = Arc::new(RadixTree::new());
        let prefix: Vec<laiath_cache::radix::TokenId> = vec![11, 12, 13, 14];
        let mut leader = HintSaveHolder::lead(lead_of(&tree, &prefix), prefix.len());
        leader.admitted();
        let mut f1 = HintSaveHolder::follow(prefix.len());
        let mut f2 = HintSaveHolder::follow(prefix.len());
        assert!(!f1.lead_gave_up() && !f2.lead_gave_up());
        // the leader marks every follower, then releases the lock
        f1.mark_lead_gave_up();
        f2.mark_lead_gave_up();
        leader.publish_done();
        assert!(!tree.hint_save_in_flight(&prefix));
        for f in [&f1, &f2] {
            assert!(f.is_follower() && f.lead_gave_up());
            let verdict = d(false, false, tree.hint_save_in_flight(&prefix), false, f.lead_gave_up());
            assert_eq!(verdict, Skip);
            // a follower of a gave-up leader is never subject to the reservation rule
            assert!(!hint_waits_on_reservation(true));
        }
        // positive control: without the mark the same state is a Takeover
        let f3 = HintSaveHolder::follow(prefix.len());
        assert_eq!(d(false, false, false, false, f3.lead_gave_up()), Takeover);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn save_lock_gate_rows() {
        // --prefix-wait on: the K6 rows.
        assert!(!hint_takes_save_lock(false, 1, true));
        assert!(!hint_takes_save_lock(true, 1, true));
        assert!(!hint_takes_save_lock(true, 0, true));
        assert!(hint_takes_save_lock(true, 2, true));
        assert!(!hint_takes_save_lock(false, 4, true));
        assert!(hint_takes_save_lock(true, 8, true));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn save_lock_gate_off_without_prefix_wait() {
        // Issue #101: with --prefix-wait off no hinted request takes the lock, at any
        // max_concurrent, so no leader, follower defer, seed or skip is ever created.
        for mc in [0usize, 1, 2, 4, 8, 64] {
            for force in [false, true] {
                assert!(!hint_takes_save_lock(force, mc, false), "force={force} mc={mc}");
            }
        }
        // positive control: the same Force plan locks once the flag is on
        assert!(hint_takes_save_lock(true, 2, true));
    }

    /// Wait-for graph of one arrival (reservation seq) order. Request i has a
    /// kind (hinted or plain); `leader` is the hinted request that holds the
    /// save lock: the first hinted arrival at admission, or any later hinted
    /// follower after a takeover (the first leader's slot dropped), so the lock
    /// holder need not be the earliest reservation. A hinted follower waits on
    /// the leader; a plain request waits on every earlier arrival (its
    /// reservation); a hinted request waits on reservations only when
    /// `hinted_waits_res`.
    fn has_cycle(
        order: &[usize],
        hinted: &[bool],
        leader: Option<usize>,
        hinted_waits_res: impl Fn(bool) -> bool,
    ) -> bool {
        let n = order.len();
        let mut edges: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (pos, &i) in order.iter().enumerate() {
            if let Some(l) = leader.filter(|&l| hinted[i] && i != l) {
                edges[i].push(l);
            }
            if hinted_waits_res(hinted[i]) {
                for &j in &order[..pos] {
                    edges[i].push(j);
                }
            }
        }
        // iterative DFS colouring
        let mut colour = vec![0u8; n];
        fn visit(u: usize, e: &[Vec<usize>], c: &mut [u8]) -> bool {
            c[u] = 1;
            for &v in &e[u] {
                if c[v] == 1 || (c[v] == 0 && visit(v, e, c)) {
                    return true;
                }
            }
            c[u] = 2;
            false
        }
        (0..n).any(|u| colour[u] == 0 && visit(u, &edges, &mut colour))
    }

    fn permutations(n: usize) -> Vec<Vec<usize>> {
        fn go(cur: &mut Vec<usize>, used: &mut [bool], out: &mut Vec<Vec<usize>>) {
            if cur.len() == used.len() {
                out.push(cur.clone());
                return;
            }
            for i in 0..used.len() {
                if !used[i] {
                    used[i] = true;
                    cur.push(i);
                    go(cur, used, out);
                    cur.pop();
                    used[i] = false;
                }
            }
        }
        let mut out = Vec::new();
        go(&mut Vec::new(), &mut vec![false; n], &mut out);
        out
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn no_wait_cycle_in_admission_order() {
        let perms = permutations(4);
        assert_eq!(perms.len(), 24);
        let mut mutated_cycles = 0usize;
        for mask in 0u32..16 {
            let hinted: Vec<bool> = (0..4).map(|i| mask & (1 << i) != 0).collect();
            // every hinted request can hold the lock (admission lead or takeover)
            let leaders: Vec<Option<usize>> = if hinted.iter().any(|&h| h) {
                (0..4).filter(|&i| hinted[i]).map(Some).collect()
            } else {
                vec![None]
            };
            for order in &perms {
                for &leader in &leaders {
                    assert!(
                        !has_cycle(order, &hinted, leader, hint_waits_on_reservation),
                        "cycle for mask {mask:04b} order {order:?} leader {leader:?}"
                    );
                    // positive control: if hinted requests also waited on
                    // reservations (the rule this change removes), a takeover
                    // leader would wait on an earlier follower's reservation
                    // while that follower waits on the leader's lock
                    if has_cycle(order, &hinted, leader, |_| true) {
                        mutated_cycles += 1;
                    }
                }
            }
        }
        assert!(mutated_cycles > 0, "the cycle detector never fires under the mutated rule");
    }

    fn lead_of(tree: &Arc<RadixTree>, prefix: &[laiath_cache::radix::TokenId]) -> laiath_cache::radix::HintSaveGuard {
        match tree.begin_hint_save(prefix) {
            HintSaveDecision::Lead(g) => g,
            _ => panic!("expected Lead"),
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn guard_release_rows() {
        use HintReleaseReason::*;
        let prefix: Vec<laiath_cache::radix::TokenId> = vec![11, 12, 13, 14];
        let p = prefix.len();
        // (row, reason given to release_reason or None, pos, expected reason)
        let rows: [(&str, Option<HintReleaseReason>, usize, HintReleaseReason); 10] = [
            ("ignored_near_start", Some(NotPinned), 0, NotPinned),
            ("ignored_past_start", Some(NotPinned), 0, NotPinned),
            ("ignored_pin_kv_budget", Some(NotPinned), 0, NotPinned),
            ("no_gdn_slot_at_p", Some(NotPinned), 3, NotPinned),
            ("cap_full_at_p", Some(NotPinned), 4, NotPinned),
            ("kv_budget_at_p", Some(NotPinned), 4, NotPinned),
            ("cancel", Some(Cancel), 2, Cancel),
            ("prefill_error", Some(PrefillError), 3, PrefillError),
            ("admission_reject", Some(AdmissionReject), 0, AdmissionReject),
            ("finalize_error", Some(FinalizeError), 7, FinalizeError),
        ];
        for (row, given, pos, want) in rows {
            let tree = Arc::new(RadixTree::new());
            let mut h = HintSaveHolder::lead(lead_of(&tree, &prefix), p);
            h.admitted();
            assert!(tree.hint_save_in_flight(&prefix), "{row}: lock not taken");
            h.release_reason(given.unwrap(), pos);
            assert_eq!(h.release_record(), Some((want, pos, p)), "{row}");
            assert_ne!(want, Shutdown, "{row}");
            drop(h);
            assert!(!tree.hint_save_in_flight(&prefix), "{row}: lock still live");
            assert!(matches!(tree.begin_hint_save(&prefix), HintSaveDecision::Lead(_)), "{row}");
        }
        // holder dropped with no release_reason call: shutdown
        {
            let tree = Arc::new(RadixTree::new());
            let mut h = HintSaveHolder::lead(lead_of(&tree, &prefix), p);
            h.admitted();
            assert_eq!(h.release_record(), Some((Shutdown, 0, p)));
            drop(h);
            assert!(!tree.hint_save_in_flight(&prefix));
            assert!(matches!(tree.begin_hint_save(&prefix), HintSaveDecision::Lead(_)));
        }
        // a first reason wins over a later one
        {
            let tree = Arc::new(RadixTree::new());
            let mut h = HintSaveHolder::lead(lead_of(&tree, &prefix), p);
            h.admitted();
            h.release_reason(Cancel, 5);
            h.release_reason(FinalizeError, 9);
            assert_eq!(h.release_record(), Some((Cancel, 5, p)));
        }
        // published: no record, lock gone
        {
            let tree = Arc::new(RadixTree::new());
            let mut h = HintSaveHolder::lead(lead_of(&tree, &prefix), p);
            h.admitted();
            h.publish_done();
            assert_eq!(h.release_record(), None);
            assert!(!tree.hint_save_in_flight(&prefix));
            drop(h);
        }
        // a follower holds no guard: no record
        assert_eq!(HintSaveHolder::follow(p).release_record(), None);
    }

    fn facts() -> HintAdmissionFacts {
        HintAdmissionFacts {
            gdn: true,
            swa: false,
            radix_on: true,
            grouped: false,
            matched_has_p: false,
            start_ge_p: false,
            near_start: false,
            kv_fits: true,
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn admission_decision_rows() {
        let base = facts();
        assert_eq!(hint_admission_decision(&base), HintAdmission::Force);
        let ign = |f: HintAdmissionFacts| hint_admission_decision(&f);
        // static gates, each alone
        assert_eq!(ign(HintAdmissionFacts { gdn: false, ..base }), HintAdmission::Ignored(HintIgnore::NoGdn));
        assert_eq!(ign(HintAdmissionFacts { swa: true, ..base }), HintAdmission::Ignored(HintIgnore::NoGdn));
        assert_eq!(ign(HintAdmissionFacts { radix_on: false, ..base }), HintAdmission::Ignored(HintIgnore::RadixOff));
        assert_eq!(ign(HintAdmissionFacts { grouped: true, ..base }), HintAdmission::Ignored(HintIgnore::Grouped));
        // static gates beat a matched snapshot at P
        assert_eq!(
            ign(HintAdmissionFacts { grouped: true, matched_has_p: true, ..base }),
            HintAdmission::Ignored(HintIgnore::Grouped)
        );
        // refresh beats past_start / near_start / kv budget
        assert_eq!(
            ign(HintAdmissionFacts { matched_has_p: true, start_ge_p: true, near_start: true, kv_fits: false, ..base }),
            HintAdmission::Refresh
        );
        // past_start, near_start, pin_kv_budget in order
        assert_eq!(
            ign(HintAdmissionFacts { start_ge_p: true, near_start: true, kv_fits: false, ..base }),
            HintAdmission::Ignored(HintIgnore::PastStart)
        );
        assert_eq!(
            ign(HintAdmissionFacts { near_start: true, kv_fits: false, ..base }),
            HintAdmission::Ignored(HintIgnore::NearStart)
        );
        assert_eq!(
            ign(HintAdmissionFacts { kv_fits: false, ..base }),
            HintAdmission::Ignored(HintIgnore::PinKvBudget)
        );
        // pin cap source
        assert_eq!(gdn_pin_cap(16, None), 4);
        assert_eq!(gdn_pin_cap(2, None), 1);
        assert_eq!(gdn_pin_cap(1, None), 0);
        assert_eq!(gdn_pin_cap(16, Some("3")), 3);
        assert_eq!(gdn_pin_cap(16, Some("x")), 4);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use laiath_model::jinja_render;

    const QWEN: &str = include_str!("../../laiath-model/src/testdata/qwen36_a3b_chat_template.jinja");
    const TOOL: &str = r#"{"type":"function","function":{"name":"f","description":"d","parameters":{"type":"object","properties":{}}}}"#;

    fn render_with(tools: &'static [&'static str]) -> impl Fn(&[ChatMessage]) -> Result<String, String> {
        let env = jinja_render::build_environment(QWEN).expect("qwen template compiles");
        move |m: &[ChatMessage]| jinja_render::render(&env, m, tools, true, None).map_err(|e| e.to_string())
    }

    fn spec(i: usize, b: usize) -> HintSpec {
        HintSpec { msg_index: i, byte_offset: b }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn vision_block_ends_multi_media() {
        assert_eq!(vision_block_ends([], 562, 0), Vec::<usize>::new());
        // An image prompt that fits one chunk is cut at its pad end.
        assert_eq!(vision_block_ends([(2, 540)], 557, 0), vec![542]);
        // Every block end, ascending, whatever the span order.
        assert_eq!(vision_block_ends([(170, 424), (2, 156)], 700, 0), vec![158, 594]);
        assert_eq!(vision_block_ends([(4, 424), (440, 156)], 700, 0), vec![428, 596]);
        // V13 twovid turn 3: video A, video B, video A; the replay from 428 keeps the two later ends.
        let twovid = [(4, 424), (464, 424), (922, 424)];
        assert_eq!(vision_block_ends(twovid, 1376, 0), vec![428, 888, 1346]);
        assert_eq!(vision_block_ends(twovid, 1376, 428), vec![888, 1346]);
        // The same image twice ends once per block; equal ends are deduplicated.
        assert_eq!(vision_block_ends([(4, 424), (4, 424)], 562, 0), vec![428]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn vision_block_ends_edges() {
        // A short clip: envelope [4, 428), prompt 562 cold -> cut at 428; the repeat replays from 428 -> no cut.
        assert_eq!(vision_block_ends([(4, 424)], 562, 0), vec![428]);
        assert_eq!(vision_block_ends([(4, 424)], 562, 428), Vec::<usize>::new());
        assert_eq!(vision_block_ends([(4, 424)], 553, 256), vec![428]);
        assert_eq!(vision_block_ends([(4, 424)], 553, 364), Vec::<usize>::new(), "64-row chunk before the cut");
        assert_eq!(vision_block_ends([(4, 424)], 429, 0), Vec::<usize>::new(), "1-row tail");
        assert_eq!(vision_block_ends([(4, 424)], 430, 0), vec![428]);
        assert_eq!(vision_block_ends([(4, 60)], 562, 0), Vec::<usize>::new());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn parse_hint_rows() {
        assert_eq!(parse_hint("0:12"), Ok(spec(0, 12)));
        assert_eq!(parse_hint(" 3 : 4500 "), Ok(spec(3, 4500)));
        for bad in ["", "7", "a:1", "1:b", "-1:2", "1:-2", "1:2:3", ":", "1:"] {
            assert_eq!(parse_hint(bad), Err(HintIgnore::Malformed), "{bad}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn parse_hints_and_split_rows() {
        let m = |i, b| HintPoint::Message(spec(i, b));
        let v = parse_hints("1:9210:hard;end:none").unwrap();
        assert_eq!(
            v,
            vec![
                HintEntry { point: m(1, 9210), hard: true },
                HintEntry { point: HintPoint::End, hard: false },
            ]
        );
        for bad in ["", "end", "1:2", "1:2:soft", "end:page:none", "1:2:chunk:hard", "x:2:hard",
                    "end:none;", "end:none;end:none;end:none;end:none;end:none"] {
            assert_eq!(parse_hints(bad), Err(HintIgnore::Malformed), "{bad}");
        }
        // The list wins over the single hint; the first hard entry is the pinned one.
        let (p, rest) = split_hints(Some("0:5"), Some("end:none;1:7:hard;2:3:hard")).unwrap();
        assert_eq!(p, Some(HintEntry { point: m(1, 7), hard: true }));
        assert_eq!(
            rest,
            vec![
                HintEntry { point: HintPoint::End, hard: false },
                HintEntry { point: m(2, 3), hard: true },
            ]
        );
        // Boundaries only.
        assert_eq!(split_hints(None, Some("end:none")).unwrap().0, None);
        // The single hint alone: pinned, as before.
        assert_eq!(
            split_hints(Some("0:5"), None).unwrap(),
            (Some(HintEntry { point: m(0, 5), hard: true }), Vec::new())
        );
        assert_eq!(split_hints(None, None).unwrap(), (None, Vec::new()));
        assert_eq!(split_hints(Some("x"), None), Err(HintIgnore::Malformed));
        // Boundary windows: 65 rows past the resume point and before the prompt end.
        assert!(boundary_ok(2752, 0, 2817));
        assert!(!boundary_ok(2752, 0, 2816));
        assert!(boundary_ok(2752, 2687, 3000));
        assert!(!boundary_ok(2752, 2688, 3000));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn split_hints_single_fallback_rows() {
        let m = |i, b| HintPoint::Message(spec(i, b));
        let end = HintEntry { point: HintPoint::End, hard: false };
        let none = "end:none;1:7:none";
        let (p, rest) = split_hints(Some("0:5"), Some(none)).unwrap();
        assert_eq!(p, Some(HintEntry { point: m(0, 5), hard: true }));
        assert_eq!(rest, vec![end, HintEntry { point: m(1, 7), hard: false }]);
        let (p, rest) = split_hints(Some("0:5"), Some("end:none;1:7:hard")).unwrap();
        assert_eq!(p, Some(HintEntry { point: m(1, 7), hard: true }));
        assert_eq!(rest, vec![end]);
        assert_eq!(split_hints(Some("x"), Some(none)), Err(HintIgnore::Malformed));
        assert_eq!(single_with_array(true, Some(none)), Some("array_no_hard"));
        assert_eq!(single_with_array(true, Some("1:7:hard")), Some("array_hard"));
        assert_eq!(single_with_array(true, Some("junk")), None);
        assert_eq!(single_with_array(true, None), None);
        assert_eq!(single_with_array(false, Some(none)), None);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn boundary_point_chunk_grid_rows() {
        let at = |t, prompt_len, done, cut| boundary_point(t, 4096, 64, 20000, prompt_len, done, cut);
        for (t, done, cut, want) in [
            (4096, 0, None, Ok(4096)),
            (8192, 0, None, Ok(8192)),
            (12288, 0, None, Ok(12288)),
            (8191, 0, None, Ok(4096)),
            (12300, 0, None, Ok(12288)),
            (4095, 0, None, Err(HintIgnore::SubChunk)),
            (8192, 4096, None, Err(HintIgnore::InReplay)),
            (4096, 4096, None, Err(HintIgnore::PastStart)),
            (12288, 4096, Some(8192), Ok(12288)),
            (8192, 4096, Some(8192), Ok(8192)),
            (12288, 12224, None, Err(HintIgnore::NearStart)),
        ] {
            let got = at(t, 20000, done, cut);
            assert_eq!(got, want, "t={t} done={done} cut={cut:?}");
            assert!(got.map_or(true, |p| p % 4096 == 0));
        }
        assert_eq!(at(12288, 12288 + 64, 0, None), Err(HintIgnore::NearStart));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn boundary_room_rows() {
        assert_eq!(boundary_room(4, false, false, false), 3);
        assert_eq!(boundary_room(4, true, false, false), 2);
        assert_eq!(boundary_room(4, true, true, true), 0);
        for (pin, anchor, resumed) in [(false, false, false), (true, true, true)] {
            assert_eq!(boundary_room(1, pin, anchor, resumed), 0);
        }
        assert_eq!(boundary_room(0, false, false, false), 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn boundary_unsupported_rows() {
        let f = boundary_unsupported;
        // (gdn, swa, radix_on, grouped, q4m_row)
        assert_eq!(f(true, false, true, false, false), None);
        assert_eq!(f(true, false, true, true, false), Some("grouped"));
        assert_eq!(f(true, false, true, false, true), Some("q4m_batch"));
        assert_eq!(f(true, false, false, false, false), Some("radix_off"));
        assert_eq!(f(false, false, true, false, false), Some("no_gdn"));
        assert_eq!(f(true, true, true, false, false), Some("no_gdn"));
        // precedence: grouped > q4m_batch > radix_off > no_gdn
        assert_eq!(f(false, true, false, true, true), Some("grouped"));
        assert_eq!(f(false, true, false, false, true), Some("q4m_batch"));
        assert_eq!(f(false, true, false, false, false), Some("radix_off"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn rendered_offset_qwen_trim_merge_tools_rows() {
        let render = render_with(&[]);
        let sys = ChatMessage::system("You are helpful");
        let user = ChatMessage::user("hi");
        let msgs = vec![sys.clone(), user.clone()];
        let full = render(&msgs).unwrap();
        let base = full.find("You are helpful").unwrap();
        // system offset
        assert_eq!(rendered_offset(&render, &msgs, &spec(0, 7), false, false), Ok(base + 7));
        assert_eq!(rendered_offset(&render, &msgs, &spec(0, 0), false, false), Ok(base));
        // user message offset
        let ub = full.find("hi").unwrap();
        assert_eq!(rendered_offset(&render, &msgs, &spec(1, 1), false, false), Ok(ub + 1));
        // trailing whitespace trimmed by the template: the point is not a rendered prefix
        let trail = vec![ChatMessage::system("abc  "), user.clone()];
        assert_eq!(rendered_offset(&render, &trail, &spec(0, 5), false, false), Err(HintIgnore::Unmappable));
        // leading whitespace trimmed: offset inside it maps to the start of the text,
        // offset past it maps to the same place inside the text
        let lead = vec![ChatMessage::system("  You are"), user.clone()];
        let lfull = render(&lead).unwrap();
        let lbase = lfull.find("You are").unwrap();
        assert_eq!(rendered_offset(&render, &lead, &spec(0, 1), false, false), Ok(lbase));
        assert_eq!(rendered_offset(&render, &lead, &spec(0, 4), false, false), Ok(lbase + 2));
        // two system messages merged
        let merged = vec![ChatMessage::system("first"), ChatMessage::system("second"), user.clone()];
        let mfull = render(&merged).unwrap();
        let sb = mfull.find("second").unwrap();
        assert_eq!(rendered_offset(&render, &merged, &spec(1, 3), false, false), Ok(sb + 3));
        // tools block present: rendered tools precede the system text
        let render_t = render_with(&[TOOL]);
        let tfull = render_t(&msgs).unwrap();
        let tb = tfull.find("You are helpful").unwrap();
        assert!(tb > base);
        assert_eq!(rendered_offset(&render_t, &msgs, &spec(0, 3), false, false), Ok(tb + 3));
        // range errors
        assert_eq!(rendered_offset(&render, &msgs, &spec(2, 0), false, false), Err(HintIgnore::MsgOutOfRange));
        assert_eq!(rendered_offset(&render, &msgs, &spec(0, 16), false, false), Err(HintIgnore::ByteOutOfRange));
        let mb = vec![ChatMessage::system("h\u{e9}llo"), user.clone()];
        assert_eq!(rendered_offset(&render, &mb, &spec(0, 2), false, false), Err(HintIgnore::NotCharBoundary));
        // a message that already contains U+E000 gets the next sentinel
        let with_pua = vec![ChatMessage::system("a\u{e000}b"), user];
        assert_eq!(pick_sentinel(&with_pua), Some('\u{e001}'));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn rendered_offset_raw_completion_rows() {
        // the render callback must not be called for a raw completion
        let render = |_: &[ChatMessage]| -> Result<String, String> { Err("unused".into()) };
        let msgs = vec![ChatMessage::user("h\u{e9}llo world")];
        assert_eq!(rendered_offset(render, &msgs, &spec(0, 0), true, false), Ok(0));
        assert_eq!(rendered_offset(render, &msgs, &spec(0, 6), true, false), Ok(6));
        assert_eq!(rendered_offset(render, &msgs, &spec(0, 12), true, false), Ok(12));
        assert_eq!(rendered_offset(render, &msgs, &spec(0, 13), true, false), Err(HintIgnore::ByteOutOfRange));
        assert_eq!(rendered_offset(render, &msgs, &spec(0, 2), true, false), Err(HintIgnore::NotCharBoundary));
        assert_eq!(rendered_offset(render, &[], &spec(0, 0), true, false), Err(HintIgnore::MsgOutOfRange));
    }

    fn byte_table() -> Vec<Vec<u8>> {
        let mut t: Vec<Vec<u8>> = (0u16..256).map(|b| vec![b as u8]).collect();
        t.push(b"ab".to_vec()); // 256: merged
        t.push(b"<|x|>".to_vec()); // 257: special
        t
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn token_index_byte_walk_rows() {
        let table = byte_table();
        let rendered = "ab<|x|>cd";
        let ids = [256u32, 257, b'c' as u32, b'd' as u32];
        assert_eq!(token_index(&ids, &table, rendered, 0), Ok(0));
        assert_eq!(token_index(&ids, &table, rendered, 2), Ok(1));
        // R inside the merged token "ab": T is the start of that token
        assert_eq!(token_index(&ids, &table, rendered, 1), Ok(0));
        // R inside the special token
        assert_eq!(token_index(&ids, &table, rendered, 4), Ok(1));
        assert_eq!(token_index(&ids, &table, rendered, 7), Ok(2));
        assert_eq!(token_index(&ids, &table, rendered, 9), Ok(4));
        // ids shorter than R
        assert_eq!(token_index(&ids[..2], &table, rendered, 8), Err(HintIgnore::Unmappable));
        // spliced ids whose bytes differ from the rendered text
        let spliced = [b'z' as u32, 257, b'c' as u32];
        assert_eq!(token_index(&spliced, &table, rendered, 7), Err(HintIgnore::Unmappable));
        // id outside the table
        assert_eq!(token_index(&[9999], &table, rendered, 1), Err(HintIgnore::Unmappable));
        // R beyond the rendered text
        assert_eq!(token_index(&ids, &table, rendered, 10), Err(HintIgnore::Unmappable));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn align_down_rows() {
        // sub chunk
        assert_eq!(align_down(4095, 4096, 64, 1 << 20), Err(HintIgnore::SubChunk));
        assert_eq!(align_down(0, 512, 64, 1 << 20), Err(HintIgnore::SubChunk));
        // 4.5k with chunk 4k -> 4k; 9.9k with chunk 512 -> 9.5k
        assert_eq!(align_down(4608, 4096, 64, 1 << 20), Ok(4096));
        assert_eq!(align_down(9900, 512, 64, 1 << 20), Ok(9728));
        // exact grid
        assert_eq!(align_down(8192, 4096, 64, 1 << 20), Ok(8192));
        // beyond persist
        assert_eq!(align_down(8192, 4096, 64, 4096), Err(HintIgnore::BeyondPersist));
        // page misalignment
        assert_eq!(align_down(1000, 500, 64, 1 << 20), Err(HintIgnore::Unmappable));
        // near_start boundary rows
        let p = 4096;
        for d in [p - 1, p - 10, p - 64] {
            assert!(near_start(d, p), "done={d}");
        }
        for d in [p - 65, p, p + 1] {
            assert!(!near_start(d, p), "done={d}");
        }
        // every reason string
        let all = [
            (HintIgnore::Malformed, "malformed"),
            (HintIgnore::MsgOutOfRange, "msg_out_of_range"),
            (HintIgnore::ByteOutOfRange, "byte_out_of_range"),
            (HintIgnore::NotCharBoundary, "not_char_boundary"),
            (HintIgnore::Unmappable, "unmappable"),
            (HintIgnore::SubChunk, "sub_chunk"),
            (HintIgnore::BeyondPersist, "beyond_persist"),
            (HintIgnore::NoGdn, "no_gdn"),
            (HintIgnore::RadixOff, "radix_off"),
            (HintIgnore::PastStart, "past_start"),
            (HintIgnore::NearStart, "near_start"),
            (HintIgnore::PinCapFull, "pin_cap_full"),
            (HintIgnore::PinKvBudget, "pin_kv_budget"),
            (HintIgnore::Grouped, "grouped"),
            (HintIgnore::InReplay, "in_replay"),
            (HintIgnore::SnapCap, "snap_cap"),
            (HintIgnore::MtpBypass, "mtp_bypass"),
            (HintIgnore::Q4mBatch, "q4m_batch"),
        ];
        for (r, s) in all {
            assert_eq!(r.as_str(), s);
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn boundary_in_replay_rows() {
        for (p, done, cut, want) in [
            (2048, 1536, None, true),
            (1024, 512, Some(2048), true),
            (2560, 1536, Some(2048), false),
            (2048, 0, None, false), // cold
            (2048, 0, Some(1024), false),
        ] {
            assert_eq!(boundary_in_replay(p, done, cut), want, "p={p} done={done} cut={cut:?}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pin_kv_budget_formula_rows() {
        assert_eq!(pin_kv_budget_blocks(340, 2, 136, None), 68);
        assert_eq!(pin_kv_budget_blocks(300, 2, 136, None), 28);
        assert_eq!(pin_kv_budget_blocks(200, 1, 128, None), 50);
        assert_eq!(pin_kv_budget_blocks(2400, 4, 320, None), 600);
        // max_concurrent 0 counts as 1
        assert_eq!(pin_kv_budget_blocks(200, 0, 128, None), 50);
        assert_eq!(pin_kv_budget_blocks(340, 2, 136, Some("77")), 77);
        assert_eq!(pin_kv_budget_blocks(340, 2, 136, Some("x")), 68);
        // The pool holds fewer full-length sessions than max_concurrent: reserve what fits.
        assert_eq!(pin_kv_budget_blocks(4544, 2, 4096, None), 448);
        assert_eq!(pin_kv_budget_blocks(300, 4, 136, None), 28);
        // Not even one full-length session fits: pool/4.
        assert_eq!(pin_kv_budget_blocks(1000, 2, 2000, None), 250);
    }

    const GEMMA4: &str = include_str!("../../laiath-model/src/testdata/gemma4_26b_chat_template.jinja");

    fn g4_render(tools: &'static [&'static str]) -> impl Fn(&[ChatMessage]) -> Result<String, String> {
        let env = jinja_render::build_environment(GEMMA4).expect("gemma4 template compiles");
        move |m: &[ChatMessage]| jinja_render::render(&env, m, tools, true, None).map_err(|e| e.to_string())
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn hint_static_mode_table() {
        for bits in 0u8..16 {
            let (gdn, swa, radix_on, grouped) = (bits & 1 != 0, bits & 2 != 0, bits & 4 != 0, bits & 8 != 0);
            let old = match hint_static_ignore(gdn, swa, radix_on, grouped) {
                Some(r) => HintStatic::Ignore(r),
                None => HintStatic::Proceed,
            };
            assert_eq!(hint_static_mode(gdn, swa, radix_on, grouped, false), old, "bits {bits}");
        }
        // gemma4: sliding-window layers, no GDN
        assert_eq!(hint_static_mode(false, true, true, false, true), HintStatic::MapOnly);
        assert_eq!(hint_static_mode(false, true, true, true, true), HintStatic::Ignore(HintIgnore::Grouped));
        assert_eq!(hint_static_mode(false, true, false, false, true), HintStatic::Ignore(HintIgnore::RadixOff));
        // a GDN-less arch that is not map-only stays ignored
        assert_eq!(hint_static_mode(false, true, true, false, false), HintStatic::Ignore(HintIgnore::NoGdn));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn hint_grid_map_only_is_the_page() {
        assert_eq!(hint_grid(true, 2048, 64), 64);
        assert_eq!(hint_grid(true, 2048, 0), 2048);
        assert_eq!(hint_grid(false, 2048, 64), 2048);
        assert_eq!(align_down(670, hint_grid(true, 2048, 64), 64, 1 << 20), Ok(640));
        // control: the chunk grid ignores the same hint
        assert_eq!(align_down(670, 2048, 64, 1 << 20), Err(HintIgnore::SubChunk));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn rendered_offset_clamp_trailing_ws_rows() {
        // gemma4-like test double: trims each message, joins with <turn>
        let render = |m: &[ChatMessage]| -> Result<String, String> {
            Ok(m.iter().map(|x| x.content.trim().to_string()).collect::<Vec<_>>().join("<turn>"))
        };
        let user = ChatMessage::user("hi");
        let msgs = vec![ChatMessage::system("abc  \n"), user.clone()];
        // control: the exact path cannot map a point past the trimmed end
        assert_eq!(rendered_offset(render, &msgs, &spec(0, 6), false, false), Err(HintIgnore::Unmappable));
        assert_eq!(rendered_offset(render, &msgs, &spec(0, 6), false, true), Ok(3));
        // exactly at the trimmed end: exact path resolves, clamp off
        assert_eq!(rendered_offset(render, &msgs, &spec(0, 3), false, false), Ok(3));
        // all whitespace: clamps to 0, no panic
        let ws = vec![ChatMessage::system("  \n "), user.clone()];
        let r = rendered_offset(render, &ws, &spec(0, 4), false, true);
        assert!(r == Ok(0) || r == Err(HintIgnore::Unmappable), "{r:?}");
        // multi-byte tail: clamps to a char boundary
        let mb = vec![ChatMessage::system("h\u{e9}llo \u{a0}"), user.clone()];
        let len = mb[0].content.len();
        let r = rendered_offset(render, &mb, &spec(0, len), false, true);
        assert_eq!(r, Ok("h\u{e9}llo".len()));
        // raw path is unchanged by the flag
        // (raw maps into the LAST message, "hi")
        assert_eq!(rendered_offset(render, &msgs, &spec(0, 2), true, true), Ok(2));
        assert_eq!(rendered_offset(render, &msgs, &spec(0, 6), true, true), rendered_offset(render, &msgs, &spec(0, 6), true, false));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn rendered_offset_clamp_off_keeps_exact() {
        let render = render_with(&[]);
        let trail = vec![ChatMessage::system("abc  "), ChatMessage::user("hi")];
        assert_eq!(rendered_offset(&render, &trail, &spec(0, 5), false, false), Err(HintIgnore::Unmappable));
        // control: the same row resolves with the clamp on
        assert!(rendered_offset(&render, &trail, &spec(0, 5), false, true).is_ok());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn rendered_offset_real_gemma4_trailing_ws() {
        let render = g4_render(&[]);
        let msgs = vec![ChatMessage::system("You are helpful \n\t "), ChatMessage::user("hi")];
        let untrimmed = msgs[0].content.len();
        let trimmed = msgs[0].content.trim_end().len();
        // control: the unfixed behaviour
        assert_eq!(
            rendered_offset(&render, &msgs, &spec(0, untrimmed), false, false),
            Err(HintIgnore::Unmappable)
        );
        let expect = rendered_offset(&render, &msgs, &spec(0, trimmed), false, false).unwrap();
        assert_eq!(rendered_offset(&render, &msgs, &spec(0, untrimmed), false, true), Ok(expect));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gemma4_hint_maps_system_end() {
        let render = g4_render(&[]);
        let msgs = vec![ChatMessage::system("You are helpful"), ChatMessage::user("hi")];
        let full = render(&msgs).unwrap();
        let base = full.find("You are helpful").unwrap();
        assert_eq!(rendered_offset(&render, &msgs, &spec(0, 15), false, false), Ok(base + 15));
        assert_eq!(rendered_offset(&render, &msgs, &spec(0, 7), false, false), Ok(base + 7));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gemma4_hint_maps_trailing_whitespace() {
        let render = g4_render(&[]);
        let msgs = vec![ChatMessage::system("abc  "), ChatMessage::user("hi")];
        let base = render(&msgs).unwrap().find("abc").unwrap();
        // main's rendered_offset has no trimmed-trailing-whitespace fallback: a point inside the
        // whitespace the template trims is not a rendered prefix (same rule as the qwen row above).
        assert_eq!(rendered_offset(&render, &msgs, &spec(0, 5), false, false), Err(HintIgnore::Unmappable));
        assert_eq!(rendered_offset(&render, &msgs, &spec(0, 4), false, false), Err(HintIgnore::Unmappable));
        assert_eq!(rendered_offset(&render, &msgs, &spec(0, 2), false, false), Ok(base + 2));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gemma4_hint_maps_leading_whitespace() {
        let render = g4_render(&[]);
        let msgs = vec![ChatMessage::system("  You are"), ChatMessage::user("hi")];
        let base = render(&msgs).unwrap().find("You are").unwrap();
        assert_eq!(rendered_offset(&render, &msgs, &spec(0, 1), false, false), Ok(base));
        assert_eq!(rendered_offset(&render, &msgs, &spec(0, 4), false, false), Ok(base + 2));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gemma4_hint_maps_with_tools() {
        let render = g4_render(&[TOOL]);
        let msgs = vec![ChatMessage::system("You are helpful"), ChatMessage::user("hi")];
        let full = render(&msgs).unwrap();
        let base = full.find("You are helpful").unwrap();
        let r = rendered_offset(&render, &msgs, &spec(0, 15), false, false).unwrap();
        assert_eq!(r, base + 15);
        // the tool declarations follow the system text
        assert!(full[r..].starts_with("<|tool>"), "{}", &full[r..]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gemma4_hint_maps_second_system() {
        let render = g4_render(&[]);
        let msgs = vec![ChatMessage::system("first"), ChatMessage::system("second"), ChatMessage::user("hi")];
        let full = render(&msgs).unwrap();
        let sb = full.find("second").unwrap();
        assert_eq!(rendered_offset(&render, &msgs, &spec(1, 3), false, false), Ok(sb + 3));
    }
}
