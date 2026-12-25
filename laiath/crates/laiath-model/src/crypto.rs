// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! The one module that owns every hash and RNG call of the workspace.
//!
//! Fingerprint algorithm is [`FINGERPRINT_ALG`]. To switch to SHA-384 change
//! `FINGERPRINT_ALG` and `FINGERPRINT_LEN`, then regenerate the blessed
//! literals in `arches.rs` (`print_gguf_embedded_template_hash`) and the seed
//! vectors in `think.rs`.
//!
//! `fingerprint*` is for internal keys and pinned fingerprints this repo
//! regenerates. `sha256*` is fixed SHA-256 for external contracts whose
//! algorithm is part of the wire or file format; it never follows
//! `FINGERPRINT_ALG`. Random values come from the OS CSPRNG; an error is
//! returned, never replaced by a weaker source.

use ring::digest;
use ring::rand::{SecureRandom, SystemRandom};

/// Switch point of the internal fingerprint algorithm.
pub const FINGERPRINT_ALG: &digest::Algorithm = &digest::SHA256;
/// Output length of [`FINGERPRINT_ALG`] in bytes.
pub const FINGERPRINT_LEN: usize = 32;
pub type Fingerprint = [u8; FINGERPRINT_LEN];

/// Lower-case hex, 2 chars per byte: the one hex encoder of the workspace.
pub fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push(DIGITS[(b >> 4) as usize] as char);
        s.push(DIGITS[(b & 0xf) as usize] as char);
    }
    s
}

fn to_fingerprint(d: &digest::Digest) -> Fingerprint {
    let mut out = [0u8; FINGERPRINT_LEN];
    out.copy_from_slice(d.as_ref());
    out
}

/// Streaming fingerprint context.
#[derive(Clone)]
pub struct Fingerprinter(digest::Context);

impl Fingerprinter {
    pub fn new() -> Self {
        Self(digest::Context::new(FINGERPRINT_ALG))
    }

    pub fn update(&mut self, b: &[u8]) {
        self.0.update(b);
    }

    pub fn finish(self) -> Fingerprint {
        to_fingerprint(&self.0.finish())
    }

    /// First 16 bytes of the fingerprint, little-endian.
    pub fn finish_u128(self) -> u128 {
        let f = self.finish();
        let mut b = [0u8; 16];
        b.copy_from_slice(&f[..16]);
        u128::from_le_bytes(b)
    }
}

impl Default for Fingerprinter {
    fn default() -> Self {
        Self::new()
    }
}

impl std::hash::Hasher for Fingerprinter {
    fn write(&mut self, b: &[u8]) {
        self.update(b);
    }

    /// Present only to satisfy the trait; key users call `finish_u128`.
    fn finish(&self) -> u64 {
        let f = self.clone().0.finish();
        let mut b = [0u8; 8];
        b.copy_from_slice(&f.as_ref()[..8]);
        u64::from_le_bytes(b)
    }
}

pub fn fingerprint(b: &[u8]) -> Fingerprint {
    to_fingerprint(&digest::digest(FINGERPRINT_ALG, b))
}

pub fn fingerprint_hex(b: &[u8]) -> String {
    hex(&fingerprint(b))
}

pub fn fingerprint_u128(b: &[u8]) -> u128 {
    let mut f = Fingerprinter::new();
    f.update(b);
    f.finish_u128()
}

/// Fixed SHA-256 for external contracts; never changes with `FINGERPRINT_ALG`.
pub fn sha256(b: &[u8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    out.copy_from_slice(digest::digest(&digest::SHA256, b).as_ref());
    out
}

pub fn sha256_hex(b: &[u8]) -> String {
    hex(&sha256(b))
}

/// The OS CSPRNG failed.
#[derive(Debug)]
pub struct RandomError;

impl std::fmt::Display for RandomError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OS random number generator failed")
    }
}

impl std::error::Error for RandomError {}

pub fn random_bytes(out: &mut [u8]) -> Result<(), RandomError> {
    SystemRandom::new().fill(out).map_err(|_| RandomError)
}

pub fn random_u64() -> Result<u64, RandomError> {
    let mut b = [0u8; 8];
    random_bytes(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

pub fn random_hex(n_bytes: usize) -> Result<String, RandomError> {
    let mut v = vec![0u8; n_bytes];
    random_bytes(&mut v)?;
    Ok(hex(&v))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::hash::Hasher;

    const EMPTY: &str = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
    const ABC: &str = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    const A1000: &str = "41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3";

    fn cases() -> [(Vec<u8>, &'static str); 3] {
        [
            (Vec::new(), EMPTY),
            (b"abc".to_vec(), ABC),
            (vec![b'a'; 1000], A1000),
        ]
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn sha256_and_fingerprint_kat() {
        for (input, want) in cases() {
            assert_eq!(sha256_hex(&input), want);
            assert_eq!(hex(&sha256(&input)), want);
            assert_eq!(hex(&fingerprint(&input)), want);
            assert_eq!(fingerprint_hex(&input), sha256_hex(&input));
        }
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn fingerprint_len_matches_alg() {
        assert_eq!(FINGERPRINT_LEN, FINGERPRINT_ALG.output_len());
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn streamed_equals_one_shot() {
        let data = vec![b'a'; 1000];
        let mut f = Fingerprinter::new();
        f.update(&data[..1]);
        f.update(&data[1..500]);
        f.update(&data[500..]);
        assert_eq!(f.clone().finish(), fingerprint(&data));
        assert_eq!(f.finish_u128(), fingerprint_u128(&data));
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn finish_u128_is_first_16_le() {
        let d = b"abc";
        let fp = fingerprint(d);
        let mut b = [0u8; 16];
        b.copy_from_slice(&fp[..16]);
        assert_eq!(fingerprint_u128(d), u128::from_le_bytes(b));
        assert_ne!(fingerprint_u128(d), fingerprint_u128(b"abd"));
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn hasher_write_equals_update() {
        let mut a = Fingerprinter::new();
        a.update(b"hello world");
        let mut h = Fingerprinter::new();
        h.write(b"hello ");
        h.write(b"world");
        let mut b8 = [0u8; 8];
        b8.copy_from_slice(&fingerprint(b"hello world")[..8]);
        assert_eq!(Hasher::finish(&h), u64::from_le_bytes(b8));
        assert_eq!(h.finish(), a.finish());
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn random_values() {
        assert_ne!(random_u64().unwrap(), random_u64().unwrap());
        let h = random_hex(16).unwrap();
        assert_eq!(h.len(), 32);
        assert!(h.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c)));
        random_bytes(&mut []).unwrap();
        assert_eq!(random_hex(0).unwrap(), "");
    }
}
