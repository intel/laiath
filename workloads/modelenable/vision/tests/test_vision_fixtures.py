# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""WP5 U1: fixtures, fetch_hf_vision range/rebase/skip rule, oracle pure helpers and --compare (no torch, no network)."""

import hashlib
import importlib.util
import json
import os
import struct
import sys
import tempfile
import unittest

import numpy as np

VISION = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(VISION, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


mf = load("make_fixtures")
fh = load("fetch_hf_vision")
orc = load("inkling2_vit_oracle")


def dir_bytes(d):
    return {f: open(os.path.join(d, f), "rb").read() for f in sorted(os.listdir(d))}


class Fixtures(unittest.TestCase):
    def test_deterministic_and_sized(self):
        from PIL import Image
        with tempfile.TemporaryDirectory(dir=os.environ.get("LAIATH_TEST_TMP")) as a, tempfile.TemporaryDirectory(dir=os.environ.get("LAIATH_TEST_TMP")) as b:
            mf.write_fixtures(a, True)
            mf.write_fixtures(b, True)
            ba, bb = dir_bytes(a), dir_bytes(b)
            self.assertEqual(ba, bb)
            self.assertEqual(len(ba), 7)  # 5 png + 2 json
            want = {"img256": ((320, 320), "RGB", 64), "img576": ((480, 480), "RGB", 144), "img1024": ((640, 640), "RGB", 256),
                    "img_pad": ((300, 220), "RGB", 48), "img_rgba": ((100, 60), "RGBA", 6)}
            total = 0
            for n, (size, mode, nm) in want.items():
                with Image.open(os.path.join(a, n + ".png")) as im:
                    self.assertEqual((im.size, im.mode), (size, mode), n)
                self.assertEqual(mf.n_merged(*size), nm, n)
                total += nm
            self.assertEqual(total, 518)
            fx = json.load(open(os.path.join(a, "fixtures.json")))
            self.assertEqual([r["name"] for r in fx], ["img256", "img576", "img1024"])
            self.assertTrue(all(r["prompt"] and r["expect_regex"] for r in fx))
            geo = json.load(open(os.path.join(a, "geometry.json")))
            self.assertEqual([(r["name"], r["n_merged"]) for r in geo], [("img_pad", 48), ("img_rgba", 6)])
            # the oracle's table reader sees all 5 in order
            self.assertEqual([r["name"] for r in orc.read_image_table(a)], list(want))

    def test_no_geometry_without_flag(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get("LAIATH_TEST_TMP")) as a:
            mf.write_fixtures(a, False)
            self.assertFalse(os.path.exists(os.path.join(a, "geometry.json")))
            self.assertEqual(len(orc.read_image_table(a)), 3)

    def test_images_differ(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get("LAIATH_TEST_TMP")) as a:
            mf.write_fixtures(a, True)
            blobs = {f: hashlib.sha256(open(os.path.join(a, f), "rb").read()).hexdigest() for f in os.listdir(a) if f.endswith(".png")}
            self.assertEqual(len(set(blobs.values())), 5)


def make_st(tensors):
    """tensors: [(name, nbytes)] in file order -> (bytes of a safetensors file, header dict)."""
    hdr, off, data = {}, 0, b""
    for i, (n, nb) in enumerate(tensors):
        hdr[n] = {"dtype": "BF16", "shape": [nb // 2], "data_offsets": [off, off + nb]}
        data += bytes([i + 1]) * nb
        off += nb
    raw = json.dumps(hdr).encode()
    raw += b" " * (-len(raw) % 8)
    return struct.pack("<Q", len(raw)) + raw + data, hdr


class Fetch(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory(dir=os.environ.get("LAIATH_TEST_TMP"))
        self.addCleanup(self.td.cleanup)

    def file_reader(self, blob):
        p = os.path.join(self.td.name, "src.safetensors")
        open(p, "wb").write(blob)
        f = open(p, "rb")
        self.addCleanup(f.close)
        return lambda a, b: (f.seek(a), f.read(b - a + 1))[1]

    def test_range_select_and_rebase(self):
        blob, _ = make_st([("model.lm.w", 8), ("model.visual.a", 16), ("model.visual.b", 8), ("model.zz", 8)])
        out = os.path.join(self.td.name, "vision.safetensors")
        n, nb = fh.write_slice(self.file_reader(blob), out)
        self.assertEqual((n, nb), (2, 24))
        raw = open(out, "rb").read()
        hl = struct.unpack("<Q", raw[:8])[0]
        self.assertEqual(hl % 8, 0)
        h = json.loads(raw[8:8 + hl])
        self.assertEqual(h["model.visual.a"]["data_offsets"], [0, 16])
        self.assertEqual(h["model.visual.b"]["data_offsets"], [16, 24])
        self.assertEqual(raw[8 + hl:], bytes([2]) * 16 + bytes([3]) * 8)

    def test_non_contiguous_raises(self):
        blob, _ = make_st([("model.visual.a", 8), ("model.lm.w", 8), ("model.visual.b", 8)])
        with self.assertRaises(ValueError):
            fh.write_slice(self.file_reader(blob), os.path.join(self.td.name, "o.safetensors"))

    def test_no_match_raises(self):
        blob, _ = make_st([("model.lm.w", 8)])
        with self.assertRaises(ValueError):
            fh.write_slice(self.file_reader(blob), os.path.join(self.td.name, "o.safetensors"))

    def test_skip_rule_needs_sha(self):
        blob, _ = make_st([("model.visual.a", 16), ("model.visual.b", 8)])
        out = os.path.join(self.td.name, "vision.safetensors")
        fh.write_slice(self.file_reader(blob), out)
        good = fh.sha256_file(out)
        self.assertTrue(fh.staged_ok(out, 2, good))
        self.assertFalse(fh.staged_ok(out, 2, "0" * 64))  # positive control: same size and keys, wrong sha
        self.assertFalse(fh.staged_ok(out, 3, good))  # wrong key count
        self.assertFalse(fh.staged_ok(os.path.join(self.td.name, "missing"), 2, good))
        # corrupt one data byte: size and key count unchanged, sha differs -> no skip
        raw = bytearray(open(out, "rb").read())
        raw[-1] ^= 1
        open(out, "wb").write(raw)
        self.assertFalse(fh.staged_ok(out, 2, good))

    def test_default_sha_is_the_staged_one(self):
        self.assertEqual(fh.EXPECT_SHA256, "2d1341e9933ac4821c9b1665892f8f7bf55acde532e5704dc5dd0f5f804e9027")
        self.assertEqual(fh.EXPECT_KEYS, 422)


class OracleHelpers(unittest.TestCase):
    def test_pix_from_patches_roundtrip_and_shape_check(self):
        rows, cols = 2, 3
        img = np.random.RandomState(0).rand(3, rows * 40, cols * 40).astype(np.float32)
        pv = img.reshape(3, rows, 40, cols, 40).transpose(1, 3, 2, 4, 0).reshape(rows * cols, 40, 40, 3)
        np.testing.assert_array_equal(orc.pix_from_patches(pv, rows, cols), img)
        with self.assertRaises(ValueError):
            orc.pix_from_patches(pv[:-1], rows, cols)  # wrong tile count
        with self.assertRaises(ValueError):
            orc.pix_from_patches(pv, cols, rows * 2)  # wrong grid

    def test_grid_pad_rule(self):
        self.assertEqual(orc.grid_of(300, 220), (6, 8))
        self.assertEqual(orc.grid_of(100, 60), (2, 3))
        self.assertEqual(orc.grid_of(320, 320), (8, 8))

    def test_key_map(self):
        m = orc.hf_module_key
        p = "model.visual.backbone."
        self.assertEqual(m(p + "layers.3.ls_1.gamma"), "layers.3.lambda_1")
        self.assertEqual(m(p + "layers.22.ls_2.gamma"), "layers.22.lambda_2")
        self.assertEqual(m(p + "layers.0.ln_1.weight"), "layers.0.layernorm_before.weight")
        self.assertEqual(m(p + "layers.0.ln_2.bias"), "layers.0.layernorm_after.bias")
        self.assertEqual(m(p + "layers.5.mlp.c_fc.weight"), "layers.5.mlp.fc1.weight")
        self.assertEqual(m(p + "layers.5.mlp.c_proj.bias"), "layers.5.mlp.fc2.bias")
        self.assertEqual(m(p + "layers.7.self_attn.q_proj.weight"), "layers.7.self_attn.q_proj.weight")
        self.assertEqual(m(p + "ln_pre.weight"), "pre_layernorm.weight")
        self.assertEqual(m(p + "embeddings.position_embedding"), "embeddings.position_embedding.weight")
        self.assertEqual(m(p + "embeddings.patch_embedding.weight"), "embeddings.patch_embedding.weight")
        self.assertEqual(m("model.visual.proj_in.weight"), "merger.linear_1.weight")
        self.assertEqual(m("model.visual.proj_out.weight"), "merger.linear_2.weight")
        with self.assertRaises(KeyError):
            m("model.language_model.layers.0.w")

    def test_math_helpers(self):
        a = np.array([[1.0, 0.0], [0.0, 2.0]], np.float32)
        np.testing.assert_allclose(orc.cos_rows(a, a), [1, 1])
        np.testing.assert_allclose(orc.cos_rows(a, a[::-1]), [0, 0], atol=1e-7)
        self.assertLess(orc.rel_rows(a, a).max(), 1e-12)
        self.assertGreater(orc.rel_rows(a, a * 1.1).min(), 0.05)
        np.testing.assert_allclose(orc.gelu(np.array([0.0, 1.0, -1.0])), [0.0, 0.8413447, -0.1586553], atol=1e-5)


class Compare(unittest.TestCase):
    """--compare on a synthetic dump: passes on a faithful dump, fails when one ViT row is perturbed (positive control)."""

    @staticmethod
    def tilt(emb, c, seed=7):
        """Rows with cosine exactly c to `emb` and equal norm (so max_rel = sqrt(2 - 2c))."""
        r = np.random.RandomState(seed).randn(*emb.shape).astype(np.float64)
        e = emb.astype(np.float64)
        u = e / np.linalg.norm(e, axis=1, keepdims=True)
        o = r - (r * u).sum(1, keepdims=True) * u
        o = o / np.linalg.norm(o, axis=1, keepdims=True)
        n = np.linalg.norm(e, axis=1, keepdims=True)
        return (n * (c * u + np.sqrt(1 - c * c) * o)).astype(np.float32)

    def build(self, d, perturb=False, vit_cos=None, splice_cos=None):
        rs = np.random.RandomState(1)
        n, h = 4, 8
        emb = rs.randn(n, h).astype(np.float32)
        orc_dir, dump = os.path.join(d, "orc"), os.path.join(d, "dump")
        fx = os.path.join(d, "fx")
        for p in (orc_dir, dump, fx):
            os.makedirs(p)
        json.dump([{"name": "imgA"}], open(os.path.join(fx, "fixtures.json"), "w"))
        np.save(os.path.join(orc_dir, "imgA.emb.npy"), emb)
        eng = emb.copy()
        if perturb:
            eng[2] = -eng[2]
        if vit_cos is not None:
            eng = self.tilt(emb, vit_cos)
        np.save(os.path.join(dump, "vit-0.npy"), eng)
        pre = rs.randn(n + 2, h).astype(np.float32)
        post = pre.copy()
        post[1:1 + n] = eng if splice_cos is None else self.tilt(eng, splice_cos, seed=9)
        s = 3
        for j, (lo, hi) in enumerate([(0, 3), (3, 6)]):
            np.save(os.path.join(dump, f"splice-0-c{j}.pre.npy"), pre[lo:hi])
            np.save(os.path.join(dump, f"splice-0-c{j}.post.npy"), post[lo:hi])
            json.dump({"s": s, "n": n, "chunk": j, "row0": (s - 1) + lo, "rows": hi - lo}, open(os.path.join(dump, f"splice-0-c{j}.json"), "w"))
        ids = os.path.join(d, "ids.jsonl")
        open(ids, "w").write(json.dumps({"i": 0, "n": 9, "ids": [5, 6, 7] + [orc.IMAGE_TOKEN] * n + [8, 9]}) + "\n")
        return ["--compare", "--oracle", orc_dir, "--dump", dump, "--ids", ids, "--fixtures", fx]

    def run_cmp(self, args):
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = orc.main(args)
        return rc, buf.getvalue()

    def test_pass_and_mutation_fails(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get("LAIATH_TEST_TMP")) as d:
            os.makedirs(os.path.join(d, "ok"))
            rc, out = self.run_cmp(self.build(os.path.join(d, "ok")))
            self.assertEqual(rc, 0, out)
            self.assertIn("VIT-PARITY image=imgA engine_rows=4 oracle_rows=4 ok", out)
            self.assertIn("SPLICE images=1 rows=4 ok", out)
            self.assertEqual(out.strip().splitlines()[-1], "VIT-PARITY PASS")
            os.makedirs(os.path.join(d, "bad"))
            rc, out = self.run_cmp(self.build(os.path.join(d, "bad"), perturb=True))
            self.assertEqual(rc, 1, out)
            self.assertNotIn("VIT-PARITY PASS", out)

    def test_rule_median_and_splice(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get("LAIATH_TEST_TMP")) as d:
            # (i) every row cos 0.995 (>= 0.99, max_rel 0.1) but median < 0.998: FAIL
            os.makedirs(os.path.join(d, "lowmed"))
            rc, out = self.run_cmp(self.build(os.path.join(d, "lowmed"), vit_cos=0.995))
            self.assertEqual(rc, 1, out)
            self.assertIn("p50_cos", out)
            self.assertNotIn("VIT-PARITY PASS", out)
            # (ii) positive control: cos 0.9995, max_rel 0.032: PASS
            os.makedirs(os.path.join(d, "good"))
            rc, out = self.run_cmp(self.build(os.path.join(d, "good"), vit_cos=0.9995))
            self.assertEqual(rc, 0, out)
            self.assertEqual(out.strip().splitlines()[-1], "VIT-PARITY PASS")
            # (iii) ViT rows equal the oracle, post-splice rows at cos 0.995 to the ViT dump: splice check FAILs
            os.makedirs(os.path.join(d, "splice"))
            rc, out = self.run_cmp(self.build(os.path.join(d, "splice"), splice_cos=0.995))
            self.assertEqual(rc, 1, out)
            self.assertIn("VIT-PARITY image=imgA engine_rows=4 oracle_rows=4 ok", out)
            self.assertIn("spliced rows differ from the ViT dump", out)


if __name__ == "__main__":
    unittest.main()
