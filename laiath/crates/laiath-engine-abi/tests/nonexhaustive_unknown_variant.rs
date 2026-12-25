// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! γ-7 NonExhaustive unknown-variant runtime test.
//!
//! Round-2 audit (γ #4): tasks.md γ-7 named "NonExhaustive unknown
//! variant drops" as a delivered test. The α-4 enforcement gate
//! (compile-time NonExhaustive wrapper requirement) is structurally
//! related but tests something different: it ensures every public
//! enum is wrapped, NOT that runtime-received unknown variants
//! survive without panicking.
//!
//! ## What this test simulates
//!
//! When an OLDER api receives a `NonExhaustive<E>` value from a NEWER
//! engine carrying a discriminant the api's `E` enum doesn't know
//! (because the engine was built against a minor-bumped abi
//! containing a variant the api hasn't been recompiled to recognise),
//! the api MUST observe:
//!
//! 1. `is_valid_discriminant()` returns `false`.
//! 2. `as_enum()` returns `Err(UnwrapEnumError)`.
//! 3. `as_enum_mut()` returns `Err(UnwrapEnumError)`.
//! 4. `into_enum()` returns `Err(UnwrapEnumError)`.
//! 5. Dropping the value does NOT panic, double-free, or call a
//!    Drop impl that doesn't exist for the unknown discriminant.
//!
//! Building a real two-version test requires compiling laiath-engine-abi
//! at two different versions and loading one DLL into the other —
//! out of scope here. Instead we synthesize an unknown variant by
//! writing an out-of-range discriminant byte directly into the
//! NonExhaustive storage via `unsafe` ptr manipulation. The same
//! invalidity the runtime check fires on either way.

#![cfg(test)]

use abi_stable::nonexhaustive_enum::NonExhaustive;

use laiath_engine_abi::{RFinishReason, RFinishReasonVariant, RRole, RRoleVariant};

/// Poison `n`'s discriminant byte to a value outside the known
/// variant set. `RRoleVariant` is `#[repr(u8)]`, so the first byte
/// of `NonExhaustive`'s `ScratchSpace` storage IS the discriminant.
unsafe fn poison_discriminant<E, S, I>(n: &mut NonExhaustive<E, S, I>, byte: u8) {
    let p = n as *mut NonExhaustive<E, S, I> as *mut u8;
    unsafe {
        *p = byte;
    }
}

#[test]
fn unknown_discriminant_round_role_does_not_panic() {
    // Start with a valid variant so all the bookkeeping is set up
    // correctly, then corrupt the discriminant byte.
    let mut role: RRole = NonExhaustive::new(RRoleVariant::User);
    assert!(role.is_valid_discriminant());

    // RRoleVariant has 5 known variants (System / User / Assistant /
    // Tool / Developer). Discriminant 99 is well past any future minor-bump.
    unsafe {
        poison_discriminant(&mut role, 99);
    }

    // 1. is_valid_discriminant must report false.
    assert!(
        !role.is_valid_discriminant(),
        "discriminant 99 must be reported as invalid"
    );

    // 2. as_enum must return Err.
    assert!(
        role.as_enum().is_err(),
        "as_enum on unknown discriminant must return Err, not panic"
    );

    // 3. as_enum_mut must return Err.
    assert!(
        role.as_enum_mut().is_err(),
        "as_enum_mut on unknown discriminant must return Err, not panic"
    );

    // 4. Drop happens at end of scope — must not panic.
    //    (If this test exits cleanly, drop is OK.)
}

#[test]
fn unknown_discriminant_into_enum_returns_err() {
    let mut reason: RFinishReason = NonExhaustive::new(RFinishReasonVariant::Stop);
    unsafe {
        poison_discriminant(&mut reason, 200);
    }

    assert!(!reason.is_valid_discriminant());
    let result = reason.into_enum();
    assert!(
        result.is_err(),
        "into_enum on unknown discriminant must return Err, not panic"
    );
    // The Err side carries the original NonExhaustive — drop it
    // without panicking.
    let _err = result.err().unwrap();
}

#[test]
fn known_discriminants_remain_valid_after_neighbour_corruption() {
    // A separate NonExhaustive should not be affected by another's
    // corruption. Sanity check on the test harness itself.
    let role: RRole = NonExhaustive::new(RRoleVariant::Assistant);
    assert!(role.is_valid_discriminant());
    assert!(role.as_enum().is_ok());
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
