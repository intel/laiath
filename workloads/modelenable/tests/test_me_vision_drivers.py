# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests of the vision drivers (me_client image helpers, me_2a_smoke --vision)."""
import base64
import json
import sys
from pathlib import Path

ME = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ME))
sys.path.insert(0, str(ME / "vision"))
import me_2a_smoke  # noqa: E402
import me_client  # noqa: E402
import qwen4_hf_oracle as q4o  # noqa: E402

MANIFEST = json.loads((ME / "manifests" / "inkling2_mini.json").read_text(encoding="utf-8"))
PNG = b"\x89PNG\r\n\x1a\n" + bytes(range(64))


def _fixtures(tmp_path, with_geometry=False):
    names = [p["name"] for p in MANIFEST["vision"]["prompts"]]
    for n in names:
        (tmp_path / f"{n}.png").write_bytes(PNG)
    (tmp_path / "fixtures.json").write_text(json.dumps([{"name": n} for n in names]), encoding="utf-8")
    if with_geometry:
        (tmp_path / "img_pad.png").write_bytes(PNG)
        (tmp_path / "geometry.json").write_text(json.dumps([{"name": "img_pad", "w": 300, "h": 220, "n_merged": 48}]), encoding="utf-8")


def test_data_url_roundtrip(tmp_path):
    p = tmp_path / "x.png"
    p.write_bytes(PNG)
    url = me_client.data_url(p)
    assert url.startswith("data:image/png;base64,")
    assert base64.b64decode(url.split(",", 1)[1]) == PNG
    msg = me_client.image_message(p, "what?")
    assert msg["content"][0] == {"type": "text", "text": "what?"}
    assert msg["content"][1] == {"type": "image_url", "image_url": {"url": url}}


def test_manifest_vision_section_parsed(tmp_path):
    _fixtures(tmp_path, with_geometry=True)
    rows = me_client.read_fixture_table(tmp_path, MANIFEST)
    assert [r["name"] for r in rows] == ["img256", "img576", "img1024"]
    assert all(r["expect_regex"] and r["prompt"] and r["path"].endswith(".png") for r in rows)
    assert MANIFEST["vision"]["image_token_id"] == 200054
    assert [r["name"] for r in me_client.read_geometry_table(tmp_path)] == ["img_pad"]
    prompts = me_2a_smoke.image_prompts(MANIFEST, tmp_path)
    assert len(prompts) == 3 and prompts[0]["messages"][0]["content"][1]["type"] == "image_url"
    assert me_2a_smoke.answer_ok({"expect_regex": r"(?i)\bred\b"}, "It is Red.")
    assert not me_2a_smoke.answer_ok({"expect_regex": r"(?i)\bred\b"}, "It is blue.")


def test_2a_vision_line_inputs(tmp_path):
    ids = tmp_path / "ids.jsonl"
    ids.write_text(json.dumps({"i": 0, "n": 5, "ids": [1, 200054, 200054, 2, 3]}) + "\n"
                   + json.dumps({"i": 1, "n": 3, "ids": [1, 2, 3]}) + "\n", encoding="utf-8")
    assert me_2a_smoke.image_token_count(ids, 0, 200054) == 2
    assert me_2a_smoke.image_token_count(ids, 1, 200054) == 0
    assert me_2a_smoke.image_token_count(ids, 7, 200054) == 0
    assert me_2a_smoke.image_token_count(tmp_path / "absent.jsonl", 0, 200054) == 0


def _vit_cos(n=400, tail_frac=0.0, tail=0.981, med=0.9998):
    import numpy as np
    cos = np.full(n, med)
    cos[: int(round(n * tail_frac))] = tail
    return cos


def _vit_rel(cos):
    import numpy as np
    return np.full(cos.shape, 0.2)


def test_vit_verdict_measured_profiles_pass():
    import pytest
    pytest.importorskip("numpy")
    for n, tf in ((400, 0.0), (900, 0.0), (1600, 0.005), (800, 0.005)):
        cos = _vit_cos(n, tf)
        ok, mc, mr, p50, frac = q4o.vit_verdict(cos, _vit_rel(cos))
        assert ok and frac <= 0.02 and mc >= 0.95


def test_vit_verdict_tail_fails():
    import pytest
    pytest.importorskip("numpy")
    cos = _vit_cos(400, 0.05, tail=0.2)
    assert not q4o.vit_verdict(cos, _vit_rel(cos))[0]


def test_vit_verdict_min_floor_fails():
    import pytest
    pytest.importorskip("numpy")
    cos = _vit_cos(1000)
    cos[0] = 0.2
    assert not q4o.vit_verdict(cos, _vit_rel(cos))[0]


def test_vit_verdict_p50_floor_fails():
    import pytest
    pytest.importorskip("numpy")
    import numpy as np
    cos = np.full(400, 0.99)
    assert not q4o.vit_verdict(cos, _vit_rel(cos))[0]


def test_vit_verdict_nan_fails():
    import pytest
    pytest.importorskip("numpy")
    cos = _vit_cos(400)
    cos[3] = float("nan")
    assert not q4o.vit_verdict(cos, _vit_rel(cos))[0]
