// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// OSCAR rotation-file loader (issue #528).
//
// OSCAR's reference repo emits per-layer rotation matrices as PyTorch `.pt`
// files (pickle/zip). LAIATH has no torch/pickle reader and must not pull one
// into the engine, so we define a tiny dependency-free binary format
// `.oscar_rot` that the offline pipeline (or a 5-line torch conversion script)
// produces, and load THAT here.
//
// Format `.oscar_rot` (little-endian):
//   magic:        u32  = 0x4F534352  ("OSCR")
//   version:      u32  = 1
//   target:       u32  (0 = K, 1 = V)
//   n_layers:     u32
//   head_dim:     u32
//   then n_layers records, each:
//     layer_id:   u32
//     matrix:     head_dim * head_dim  f32  (row-major; out[i]=sum_j x[j]*R[j][i])
//
// One file per {K, V}. Mirrors OSCAR's per-layer, per-{K,V} `.pt` split.
//
// Conversion from OSCAR `.pt` (run once, off-box, with torch):
//   import torch, struct
//   st = torch.load("k_rotation_qqt_r_h_pbr.pt", map_location="cpu")
//   layers = st["layers"]
//   ids = sorted(int(k) for k in layers)
//   d = layers[next(iter(layers))]["rotation"].shape[0]
//   with open("k.oscar_rot","wb") as f:
//       f.write(struct.pack("<IIIII", 0x4F534352, 1, 0, len(ids), d))
//       for lid in ids:
//           f.write(struct.pack("<I", lid))
//           f.write(layers.get(lid, layers[str(lid)])["rotation"].float()
//                   .contiguous().numpy().tobytes())

use std::io::Read;
use std::path::Path;

const OSCAR_ROT_MAGIC: u32 = 0x4F53_4352; // "OSCR"

/// Which KV side a rotation file is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RotationTarget {
    Key,
    Value,
}

/// A loaded set of per-layer rotation matrices for one KV side.
#[derive(Debug, Clone)]
pub struct OscarRotations {
    pub target: RotationTarget,
    pub head_dim: usize,
    /// Per-layer rotation, keyed by layer_id, row-major flat `[head_dim*head_dim]`.
    pub layers: std::collections::BTreeMap<u32, Vec<f32>>,
}

/// Errors from loading an `.oscar_rot` file.
#[derive(Debug, thiserror::Error)]
pub enum RotationLoadError {
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("bad magic: expected OSCR(0x4F534352), got {0:#010x}")]
    BadMagic(u32),
    #[error("unsupported version {0}")]
    UnsupportedVersion(u32),
    #[error("invalid target tag {0} (expected 0=K or 1=V)")]
    BadTarget(u32),
    #[error("truncated: expected {expected} bytes for matrix, got {got}")]
    Truncated { expected: usize, got: usize },
    #[error("layer {0} not present in rotation file")]
    MissingLayer(u32),
    #[error("rotation for layer {layer} is not orthogonal: max|RR^T - I| = {err:.2e}")]
    NotOrthogonal { layer: u32, err: f32 },
}

fn read_u32(r: &mut impl Read) -> Result<u32, RotationLoadError> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

impl OscarRotations {
    /// Load an `.oscar_rot` file. Validates magic, version, and that every
    /// matrix is square + the declared head_dim. Does NOT check orthogonality
    /// here (call `assert_all_orthogonal` separately — it's O(layers * d^2)).
    pub fn load(path: &Path) -> Result<Self, RotationLoadError> {
        let mut f = std::fs::File::open(path)?;
        let magic = read_u32(&mut f)?;
        if magic != OSCAR_ROT_MAGIC {
            return Err(RotationLoadError::BadMagic(magic));
        }
        let version = read_u32(&mut f)?;
        if version != 1 {
            return Err(RotationLoadError::UnsupportedVersion(version));
        }
        let target = match read_u32(&mut f)? {
            0 => RotationTarget::Key,
            1 => RotationTarget::Value,
            other => return Err(RotationLoadError::BadTarget(other)),
        };
        let n_layers = read_u32(&mut f)? as usize;
        let head_dim = read_u32(&mut f)? as usize;
        let elems = head_dim * head_dim;

        let mut layers = std::collections::BTreeMap::new();
        for _ in 0..n_layers {
            let layer_id = read_u32(&mut f)?;
            let mut buf = vec![0u8; elems * 4];
            let got = f.read(&mut buf)?;
            // read_exact-style guard with a precise error.
            if got != buf.len() {
                // Try to fill the remainder (a single read() may short-read).
                let mut filled = got;
                while filled < buf.len() {
                    let n = f.read(&mut buf[filled..])?;
                    if n == 0 {
                        return Err(RotationLoadError::Truncated {
                            expected: buf.len(),
                            got: filled,
                        });
                    }
                    filled += n;
                }
            }
            let mat: Vec<f32> = buf
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            layers.insert(layer_id, mat);
        }
        Ok(Self { target, head_dim, layers })
    }

    /// Borrow the rotation matrix for a layer (row-major flat).
    pub fn layer(&self, layer_id: u32) -> Result<&[f32], RotationLoadError> {
        self.layers
            .get(&layer_id)
            .map(|v| v.as_slice())
            .ok_or(RotationLoadError::MissingLayer(layer_id))
    }

    /// Check every loaded matrix is orthogonal within `tol` (max|R R^T - I|).
    /// OSCAR's runtime correctness depends on R being orthogonal; a corrupt or
    /// wrong-format file is caught here rather than producing silent garbage.
    pub fn assert_all_orthogonal(&self, tol: f32) -> Result<(), RotationLoadError> {
        let d = self.head_dim;
        for (&layer, mat) in &self.layers {
            // max over (i,k) of |sum_j R[i][j]*R[k][j] - (i==k)|
            let mut max_err = 0.0f32;
            for i in 0..d {
                let ri = &mat[i * d..(i + 1) * d];
                for k in 0..d {
                    let rk = &mat[k * d..(k + 1) * d];
                    let mut dot = 0.0f32;
                    for j in 0..d {
                        dot += ri[j] * rk[j];
                    }
                    let target = if i == k { 1.0 } else { 0.0 };
                    max_err = max_err.max((dot - target).abs());
                }
            }
            if max_err >= tol {
                return Err(RotationLoadError::NotOrthogonal { layer, err: max_err });
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// Write a minimal valid .oscar_rot with `n` identity matrices of size d.
    fn write_identity_file(path: &Path, target: u32, layer_ids: &[u32], d: usize) {
        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(&OSCAR_ROT_MAGIC.to_le_bytes()).unwrap();
        f.write_all(&1u32.to_le_bytes()).unwrap();
        f.write_all(&target.to_le_bytes()).unwrap();
        f.write_all(&(layer_ids.len() as u32).to_le_bytes()).unwrap();
        f.write_all(&(d as u32).to_le_bytes()).unwrap();
        for &lid in layer_ids {
            f.write_all(&lid.to_le_bytes()).unwrap();
            for i in 0..d {
                for j in 0..d {
                    let v: f32 = if i == j { 1.0 } else { 0.0 };
                    f.write_all(&v.to_le_bytes()).unwrap();
                }
            }
        }
    }

    #[test]
    fn load_roundtrip_identity() {
        let dir = std::env::temp_dir().join("oscar_rot_test_load");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("k.oscar_rot");
        write_identity_file(&path, 0, &[3, 7, 11], 8);

        let rot = OscarRotations::load(&path).unwrap();
        assert_eq!(rot.target, RotationTarget::Key);
        assert_eq!(rot.head_dim, 8);
        assert_eq!(rot.layers.len(), 3);
        let m = rot.layer(7).unwrap();
        assert_eq!(m.len(), 64);
        // identity: diag 1, off 0
        assert_eq!(m[0], 1.0);
        assert_eq!(m[1], 0.0);
        assert_eq!(m[9], 1.0); // [1][1]
    }

    #[test]
    fn missing_layer_errs() {
        let dir = std::env::temp_dir().join("oscar_rot_test_missing");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("v.oscar_rot");
        write_identity_file(&path, 1, &[0, 1], 4);
        let rot = OscarRotations::load(&path).unwrap();
        assert!(matches!(rot.layer(99), Err(RotationLoadError::MissingLayer(99))));
    }

    #[test]
    fn identity_is_orthogonal() {
        let dir = std::env::temp_dir().join("oscar_rot_test_ortho");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("k.oscar_rot");
        write_identity_file(&path, 0, &[0], 16);
        let rot = OscarRotations::load(&path).unwrap();
        rot.assert_all_orthogonal(1e-5).unwrap();
    }

    #[test]
    fn bad_magic_errs() {
        let dir = std::env::temp_dir().join("oscar_rot_test_magic");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("bad.oscar_rot");
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(&0xDEAD_BEEFu32.to_le_bytes()).unwrap();
        f.write_all(&[0u8; 16]).unwrap();
        assert!(matches!(
            OscarRotations::load(&path),
            Err(RotationLoadError::BadMagic(_))
        ));
    }
}

#[cfg(test)]
mod cov_tests_w3 {
    use super::*;

    fn tmp(name: &str, bytes: &[u8]) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join("wp28q_oscar_rot");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join(name);
        std::fs::write(&p, bytes).unwrap();
        p
    }

    fn header(magic: u32, version: u32, target: u32, n_layers: u32, d: u32) -> Vec<u8> {
        let mut b = Vec::new();
        for v in [magic, version, target, n_layers, d] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28q_load_rejects_bad_magic_version_target() {
        let p = tmp("magic.bin", &header(0x1234_5678, 1, 0, 0, 2));
        assert!(matches!(OscarRotations::load(&p), Err(RotationLoadError::BadMagic(0x1234_5678))));
        let p = tmp("ver.bin", &header(OSCAR_ROT_MAGIC, 2, 0, 0, 2));
        assert!(matches!(OscarRotations::load(&p), Err(RotationLoadError::UnsupportedVersion(2))));
        let p = tmp("tgt.bin", &header(OSCAR_ROT_MAGIC, 1, 5, 0, 2));
        assert!(matches!(OscarRotations::load(&p), Err(RotationLoadError::BadTarget(5))));
        let missing = std::env::temp_dir().join("wp28q_oscar_rot").join("absent.bin");
        assert!(matches!(OscarRotations::load(&missing), Err(RotationLoadError::Io(_))));
        // header cut short: read_u32 fails with an io error
        let p = tmp("short.bin", &OSCAR_ROT_MAGIC.to_le_bytes());
        assert!(matches!(OscarRotations::load(&p), Err(RotationLoadError::Io(_))));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28q_load_truncated_matrix_and_value_target() {
        // d=2 -> 4 f32 = 16 bytes expected; give layer id + 6 bytes only
        let mut b = header(OSCAR_ROT_MAGIC, 1, 1, 1, 2);
        b.extend_from_slice(&9u32.to_le_bytes());
        b.extend_from_slice(&[0u8; 6]);
        let p = tmp("trunc.bin", &b);
        match OscarRotations::load(&p) {
            Err(RotationLoadError::Truncated { expected, got }) => {
                assert_eq!(expected, 16);
                assert_eq!(got, 6);
            }
            other => panic!("expected Truncated, got {other:?}"),
        }
        // a complete non-identity matrix with the Value target loads and fails orthogonality
        let mut b = header(OSCAR_ROT_MAGIC, 1, 1, 1, 2);
        b.extend_from_slice(&4u32.to_le_bytes());
        for v in [2.0f32, 0.0, 0.0, 2.0] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        let p = tmp("scaled.bin", &b);
        let rot = OscarRotations::load(&p).unwrap();
        assert_eq!(rot.target, RotationTarget::Value);
        assert_eq!(rot.layer(4).unwrap(), &[2.0, 0.0, 0.0, 2.0][..]);
        assert!(matches!(
            rot.assert_all_orthogonal(1e-3),
            Err(RotationLoadError::NotOrthogonal { layer: 4, .. })
        ));
    }
}
