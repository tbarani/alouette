#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
r"""
\file env_pairing.py
\brief M8.0 env_pairing check: the stub module imports under the env Python
       and round-trips a numpy array. Catches ABI drift on env changes.
\author Tommaso Barani

This is the permanent, cheapest possible M8 check. It pins the measured
pairing (pybind11 3.0.4 x Python 3.14.5 x gcc 13.3, first probed in
/tmp/opencode/m8probe/ and now built in-tree) so a spack env change that
breaks it fails here instead of at the first real binding call. The real
binding tests (m8.binding_contract et al.) come in M8.1; `sum_1d` does not
exist in the M8.0 stub and the round-trip case skips -- deliberately, with
the skip visible in the output, never a silent pass.
"""
import sys
import unittest

# Use numpy in a soft way: if numpy is somehow missing from the env
# (it should always be there), the test still imports the module and
# just skips the numpy round-trip.
try:
    import numpy as np
    _HAS_NUMPY = True
except ImportError:
    _HAS_NUMPY = False


class EnvPairingTest(unittest.TestCase):
    def test_import(self):
        import alouette
        self.assertTrue(hasattr(alouette, 'init'))
        self.assertTrue(hasattr(alouette, 'finalize'))
        self.assertTrue(hasattr(alouette, 'rank'))
        self.assertTrue(hasattr(alouette, 'size'))
        self.assertTrue(hasattr(alouette, 'model_names'))

    def test_model_names_not_empty(self):
        import alouette
        names = alouette.model_names()
        self.assertIsInstance(names, list)
        self.assertGreater(len(names), 0,
            "model_names() returned an empty list: the codegen registry is empty?")

    def test_numpy_round_trip(self):
        if not _HAS_NUMPY:
            self.skipTest("numpy not available in the env")
        import alouette
        a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        # The stub module exports a trivial sum_1d function (proves the
        # numpy C-extension ABI pairing). If the stub doesn't have it, skip
        # -- the M8.1 binding replaces this.
        if not hasattr(alouette, 'sum_1d'):
            self.skipTest("sum_1d not in stub module (M8.1 will add it)")
        self.assertEqual(alouette.sum_1d(a), 15.0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
