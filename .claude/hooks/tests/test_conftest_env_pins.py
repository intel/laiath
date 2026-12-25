# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The conftest env pins restore each pinned variable to its exact pre-test state."""
import os
import unittest

from conftest import _PINNED, pinned_env


class PinnedEnv(unittest.TestCase):
    def setUp(self):
        self._before = {k: os.environ.get(k) for k in _PINNED}
        self.addCleanup(self._restore)

    def _restore(self):
        for k, v in self._before.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_unset_variable_is_unset_again_after_the_block(self):
        os.environ.pop("LAIATH_CLAIM_AUDIT", None)
        with pinned_env():
            self.assertEqual(os.environ.get("LAIATH_CLAIM_AUDIT"), "full")
        self.assertNotIn("LAIATH_CLAIM_AUDIT", os.environ)

    def test_preset_value_survives_the_block(self):
        os.environ["LAIATH_CLAIM_AUDIT"] = "off"
        os.environ["LAIATH_HOOK_DETAIL_INLINE"] = "0"
        with pinned_env():
            self.assertEqual(os.environ["LAIATH_CLAIM_AUDIT"], "off")
            os.environ["LAIATH_CLAIM_AUDIT"] = "full"
            os.environ.pop("LAIATH_HOOK_DETAIL_INLINE")
        self.assertEqual(os.environ["LAIATH_CLAIM_AUDIT"], "off")
        self.assertEqual(os.environ["LAIATH_HOOK_DETAIL_INLINE"], "0")


if __name__ == "__main__":
    unittest.main()
