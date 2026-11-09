#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
r"""
\file fission_gas_equivalence.py
\brief `fission_gas.python`: the `alouette.FissionGas` transfer is
       BYTE-EXACT against the C++ anchor, and its refusals map to the right
       Python exceptions.
\author Tommaso Barani

The binding adds no arithmetic: every double crossing the Python boundary is
a memcpy, and the solver, model and FFT layers are the same C++ objects in the
same sequence. So a serial Python run must agree with the C++ anchor
(tests/test_fission_gas_anchor.cxx) BIT FOR BIT. A tolerance would hide the
transfer bugs this check exists for: the interaction TABLE's row-major layout
and pair values, the two species' eight parabola parameters, and the
None-means-follow-D reference diffusivity.

WHAT IS COMPARED. The anchor writes the initial state and the final state as
raw doubles in the GLOBAL (Nz, Ny, Nx) C order, and prints `%a` diagnostics:
the Lyapunov, the five field means, and h / mu_g / chi_v at pinned cells.
This script runs the anchor, loads the IC (the state is DATA: numpy's
transcendentals do not match libm bit for bit, so the anchor ships the IC
rather than both sides re-evaluating it), constructs the SAME model through
the binding, runs the same 20 steps, gathers, and compares the five fields by
bytes. The means are accumulated with plain sequential addition in the
anchor's k -> j -> i order (numpy's pairwise sum rounds differently; np.sum
must NOT be used). The hexfloats are parsed with float.fromhex and compared
exactly; a MISSING diagnostic line is a failure, not a skip.

THE REFERENCE-DIFFUSIVITY PATH is pinned too: a second pair of one-step
models, one with `reference_diffusivity_* = None` and one with 2.0, must
produce DIFFERENT states. Without that, "the explicit value is honoured" and
"the explicit value is ignored and falls back to D" are indistinguishable,
because the pinned configuration has D_ref == D.

THE REFUSALS: a ragged, asymmetric or nonzero-diagonal interaction table, a
negative curvature and an unknown derived-field name map to ValueError; a bad
field index maps to IndexError.

SCOPE. np = 1 only. Until stage 5 lands, the fission-gas model has never run
above np = 1 in any check, and this one does not change that: the binding's
transfer layer is model-independent and already np-checked by
m8.rank_invariance_{2,4}, and the model's np > 1 correctness is the future
`fission_gas.rank_invariance_*` check (docs/DESIGN_STAGE5_MULTID.md).

Usage: fission_gas_equivalence.py `<anchor-binary>` (ctest `fission_gas.python`).
"""
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

import alouette

NX = 32          # the anchor's kNx/kNy/kNz
NY = 32
NZ = 1
DT = 0.01        # the anchor's kDt
STEPS = 20       # the anchor's kSteps
FIELDS = 5       # three order parameters + c_g + c_v
ANCHOR = None    # argv[1]


def make_kwargs(**overrides):
    """The anchor's pinned nondimensional configuration, as binding kwargs.

    Every value is passed EXPLICITLY: the binding's defaults are Kim's
    material set, and a silently missing kwarg would run a different model
    that still looks plausible (the mirror-default trap).

    :param overrides Keyword arguments that replace a pinned value.
    :return: The constructor keyword dictionary.
    """
    kwargs = dict(
        phases=3,
        barrier_coeff=1.0,
        kappa=1.0,
        interaction=[[0.0, 0.11, 0.22], [0.11, 0.0, 0.33],
                     [0.22, 0.33, 0.0]],
        mobility=1.0,
        stabilization=0.25,
        atomic_volume=1.0,
        gas_curvature_matrix=1.0,
        gas_curvature_bubble=4.0,
        gas_equilibrium_matrix=0.0,
        gas_equilibrium_bubble=0.5,
        vacancy_curvature_matrix=1.0,
        vacancy_curvature_bubble=4.0,
        vacancy_equilibrium_matrix=0.0,
        vacancy_equilibrium_bubble=0.5,
        diffusivity_gas=1.0,
        diffusivity_vacancy=1.0,
        production_gas=0.3,
        production_vacancy=0.2,
    )
    kwargs.update(overrides)
    return kwargs


def parse_anchor_stdout(text):
    """Parse the anchor's `%a` diagnostics into a dictionary.

    The keys are "F", ("mean", a), ("cell", name, i, j). A missing line is
    the caller's failure: the comparisons must not silently skip a quantity.

    :param text The anchor's stdout.
    :return: The dictionary of parsed hexfloats.
    """
    values = {}
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "F" and len(parts) == 2:
            values["F"] = float.fromhex(parts[1])
        elif parts[0] == "mean" and len(parts) == 3:
            values[("mean", int(parts[1]))] = float.fromhex(parts[2])
        elif parts[0] == "cell" and len(parts) == 5:
            values[("cell", parts[1], int(parts[2]), int(parts[3]))] = \
                float.fromhex(parts[4])
    return values


def sequential_mean(u):
    """The anchor's mean: plain addition in the k -> j -> i order.

    :param u The (Nz, Ny, Nx) array.
    :return: The arithmetic mean, rounded exactly as the anchor's loop.
    """
    total = 0.0
    nz, ny, nx = u.shape
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                total += float(u[k, j, i])
    return total / float(nx * ny * nz)


class FissionGasBindingTest(unittest.TestCase):
    """The binding against the C++ anchor."""

    @classmethod
    def setUpClass(cls):
        """Run the anchor once into a temp directory and load its output."""
        cls.dir = tempfile.mkdtemp(prefix="fission_gas_anchor_")
        proc = subprocess.run([ANCHOR, cls.dir], check=True,
                              capture_output=True, text=True)
        cls.anchor = parse_anchor_stdout(proc.stdout)
        cls.ic = np.fromfile(os.path.join(cls.dir, "ic.bin"),
                             dtype=np.float64)
        cls.final = np.fromfile(os.path.join(cls.dir, "final.bin"),
                                dtype=np.float64)
        # The blobs are five fields x (Nz, Ny, Nx) doubles, field-major.
        expected = FIELDS * NZ * NY * NX
        cls.ic = cls.ic.reshape(FIELDS, NZ, NY, NX)
        cls.final = cls.final.reshape(FIELDS, NZ, NY, NX)
        assert cls.ic.size == expected and cls.final.size == expected, \
            "the anchor's raw dumps have the wrong size"

        alouette.init()
        cls.grid = alouette.Grid(nx=NX, ny=NY, lx=2.0 * math.pi,
                                 ly=2.0 * math.pi)
        cls.model = alouette.FissionGas(**make_kwargs())
        cls.solver = alouette.Solver(cls.grid, cls.model, dt=DT)
        for a in range(FIELDS):
            cls.solver.set_field(a, np.array(cls.ic[a], copy=True))
        for _ in range(STEPS):
            cls.solver.step()
        cls.global_fields = [cls.solver.gather(a) for a in range(FIELDS)]
        # Every solver/view/model must be dropped before the strict
        # finalize(); the class-level objects are released in tearDownClass.
        cls.views = [cls.model.derived_field(name, cls.solver)
                     for name in ("h", "mu_g", "chi_v")]
        cls.F = cls.solver.lyapunov()

    @classmethod
    def tearDownClass(cls):
        """Drop every live object, then finalize the runtime."""
        cls.global_fields = None
        cls.views = None
        cls.solver = None
        cls.model = None
        cls.grid = None
        alouette.finalize()
        shutil.rmtree(cls.dir, ignore_errors=True)

    def test_the_factory_is_exposed_as_kwargs(self):
        """`kim_parameters` returns a constructible keyword dictionary."""
        kwargs = alouette.FissionGas.kim_parameters(3)
        self.assertEqual(kwargs["phases"], 4)
        self.assertEqual(len(kwargs["interaction"]), 4)
        model = alouette.FissionGas(**kwargs)
        self.assertEqual(model.n_nonconserved(), 4)
        self.assertEqual(model.n_conserved(), 2)
        self.assertEqual(model.n_fields(), 6)

    def test_the_five_fields_are_byte_identical(self):
        """The primary comparison: every field, byte for byte."""
        for a in range(FIELDS):
            self.assertEqual(
                self.global_fields[a].tobytes(),
                np.ascontiguousarray(self.final[a]).tobytes(),
                "field {0} is not bit-identical to the C++ anchor".format(a))

    def test_the_lyapunov_is_bit_identical(self):
        """The same C++ call on the same state: no tolerance."""
        self.assertIn("F", self.anchor, "the anchor printed no F line")
        self.assertEqual(self.F, self.anchor["F"])

    def test_the_means_use_the_anchor_loop_order(self):
        """Plain k -> j -> i addition, never numpy's pairwise sum."""
        for a in range(FIELDS):
            key = ("mean", a)
            self.assertIn(key, self.anchor, "the anchor printed no mean line")
            self.assertEqual(sequential_mean(self.global_fields[a]),
                             self.anchor[key])

    def test_the_derived_fields_match_the_anchor(self):
        """h, mu_g and chi_v at the pinned cells, through the model."""
        h = self.views[0]
        mu_g = self.views[1]
        chi_v = self.views[2]
        self.assertEqual(h[0, 5, 3], self.anchor[("cell", "h", 3, 5)])
        self.assertEqual(mu_g[0, 5, 3], self.anchor[("cell", "mu_g", 3, 5)])
        self.assertEqual(chi_v[0, 20, 10],
                         self.anchor[("cell", "chi_v", 10, 20)])

    def test_the_reference_diffusivity_is_honoured(self):
        """An explicit D_ref != D must change the state."""
        default = alouette.FissionGas(**make_kwargs())
        explicit = alouette.FissionGas(
            **make_kwargs(reference_diffusivity_gas=2.0,
                          reference_diffusivity_vacancy=2.0))
        s_default = alouette.Solver(self.grid, default, dt=DT)
        s_explicit = alouette.Solver(self.grid, explicit, dt=DT)
        for a in range(FIELDS):
            s_default.set_field(a, np.array(self.ic[a], copy=True))
            s_explicit.set_field(a, np.array(self.ic[a], copy=True))
        s_default.step()
        s_explicit.step()
        differs = False
        for a in range(FIELDS):
            got = s_default.gather(a)
            other = s_explicit.gather(a)
            if got.tobytes() != other.tobytes():
                differs = True
        self.assertTrue(differs,
                        "D_ref = 2.0 produced the same state as D_ref = D")
        s_default = None
        s_explicit = None
        default = None
        explicit = None

    def test_the_factory_dict_marshals_kims_table(self):
        """kim_parameters(2) must marshal Kim's Table 1 exactly.

        The C++ G0 check pins the FACTORY against the table; this pins the
        DICT COPY the binding hands to Python. A copy-paste bug in the
        marshaling (kappa receiving barrier_coeff, the gas and vacancy
        bubble equilibria swapped) constructs fine and runs a different
        model, and one step of it is too slow a physics amplification to
        see -- so every key is compared EXACTLY, and the constructed
        models' derived fields are compared byte for byte, which is the leg
        that proves the dict constructs the model it appears to.
        """
        expected = dict(
            phases=3, barrier_coeff=1.875e7, kappa=5.4e-7,
            interaction=[[0.0, 0.922, 0.922],
                         [0.922, 0.0, 1.5],
                         [0.922, 1.5, 0.0]],
            mobility=1.254e-16, stabilization=0.0,
            atomic_volume=4.09e-29,
            gas_curvature_matrix=2.57e9, gas_curvature_bubble=9.0e10,
            gas_equilibrium_matrix=0.0, gas_equilibrium_bubble=0.454,
            vacancy_curvature_matrix=2.57e9,
            vacancy_curvature_bubble=9.0e10,
            vacancy_equilibrium_matrix=0.0,
            vacancy_equilibrium_bubble=0.546,
            diffusivity_gas=6.4e-21, diffusivity_vacancy=6.4e-21,
            reference_diffusivity_gas=None,
            reference_diffusivity_vacancy=None,
            production_gas=0.0, production_vacancy=0.0)
        kwargs = alouette.FissionGas.kim_parameters(2)
        self.assertEqual(sorted(kwargs), sorted(expected),
                         "the marshaled keys differ")
        for key in expected:
            self.assertEqual(
                kwargs[key], expected[key],
                "kim_parameters marshals {0} wrongly".format(key))
        from_dict = alouette.FissionGas(**kwargs)
        from_literals = alouette.FissionGas(**expected)
        s_dict = alouette.Solver(self.grid, from_dict, dt=DT)
        s_literals = alouette.Solver(self.grid, from_literals, dt=DT)
        for a in range(FIELDS):
            s_dict.set_field(a, np.array(self.ic[a], copy=True))
            s_literals.set_field(a, np.array(self.ic[a], copy=True))
        for name in ("h", "chi_g", "chi_v", "mu_g", "mu_v"):
            left = np.asarray(from_dict.derived_field(name, s_dict))
            right = np.asarray(from_literals.derived_field(name, s_literals))
            self.assertEqual(
                left.tobytes(), right.tobytes(),
                "{0} differs between the factory dict and the "
                "literals".format(name))
        s_dict = None
        s_literals = None
        from_dict = None
        from_literals = None

    def test_the_refusals_map_to_python_exceptions(self):
        """ValueError for a bad configuration; IndexError for a bad index."""
        with self.assertRaises(ValueError):
            alouette.FissionGas(**make_kwargs(
                interaction=[[0.0, 0.1], [0.1, 0.0]]))  # ragged for 3
        with self.assertRaises(ValueError):
            alouette.FissionGas(**make_kwargs(
                interaction=[[0.0, 0.1, 0.2], [0.3, 0.0, 0.4],
                             [0.2, 0.4, 0.0]]))  # asymmetric
        with self.assertRaises(ValueError):
            alouette.FissionGas(**make_kwargs(
                interaction=[[1.0, 0.1, 0.2], [0.1, 0.0, 0.3],
                             [0.2, 0.3, 0.0]]))  # nonzero diagonal
        with self.assertRaises(ValueError):
            alouette.FissionGas(**make_kwargs(gas_curvature_matrix=-1.0))
        with self.assertRaises(ValueError):
            self.model.derived_field("not_a_fission_gas_field", self.solver)
        with self.assertRaises(IndexError):
            self.solver.field(FIELDS + 7)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: {0} <anchor-binary>".format(sys.argv[0]),
              file=sys.stderr)
        sys.exit(2)
    ANCHOR = sys.argv[1]
    # unittest.main() would otherwise read argv[1] as a test name.
    del sys.argv[1]
    unittest.main()
