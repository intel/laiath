# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`docs/features/platform-properties.json` keeps its schema and lists the model-level property ids that scope
conclusions name (attention causality, tied embeddings, hybrid gated delta net)."""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PROPS = REPO / "docs" / "features" / "platform-properties.json"
MODEL_IDS = {"attention-causality", "tied-embeddings", "hybrid-gdn"}
KEYS = {"id", "label", "kind", "code_refs", "applies_if", "added_by"}


def _load() -> dict:
    return json.loads(PROPS.read_text(encoding="utf-8"))


class PlatformProperties(unittest.TestCase):
    def test_model_level_ids_are_listed(self):
        ids = {p["id"] for p in _load()["properties"]}
        self.assertLessEqual(MODEL_IDS, ids, f"missing: {sorted(MODEL_IDS - ids)}")

    def test_existing_ids_stay(self):
        ids = {p["id"] for p in _load()["properties"]}
        self.assertLessEqual({"uma", "swa"}, ids)

    def test_model_ids_have_kind_model_and_the_full_row_shape(self):
        rows = {p["id"]: p for p in _load()["properties"]}
        for pid in MODEL_IDS:
            row = rows.get(pid)
            self.assertIsNotNone(row, pid)
            self.assertEqual(set(row), KEYS, pid)
            self.assertEqual(row["kind"], "model", pid)
            self.assertTrue(row["applies_if"].strip() and row["label"].strip(), pid)

    def test_every_row_has_a_kebab_id_unique_and_existing_code_refs(self):
        doc = _load()
        self.assertEqual(doc["schema"], "laiath.platform-properties/v1")
        seen = set()
        for p in doc["properties"]:
            self.assertRegex(p["id"], r"^[a-z][a-z0-9-]*$")
            self.assertNotIn(p["id"], seen)
            seen.add(p["id"])
            self.assertIn(p["kind"], {"platform", "model"})
            self.assertTrue(p["code_refs"], p["id"])
            for ref in p["code_refs"]:
                self.assertTrue((REPO / ref).is_file(), f"{p['id']}: {ref} does not exist")


if __name__ == "__main__":
    unittest.main()
