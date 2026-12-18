#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
r"""
\file serial_equivalence.py
\brief M8.1 check 2: the Python binding reproduces the C++ serial solver
       BIT-FOR-BIT on spinodal_ch and gp_fixture.
\author Tommaso Barani

The binding adds no arithmetic (docs/DESIGN_M8_PYTHON.md Fact 3): every double
that crosses the Python boundary is a memcpy -- the zero-copy field view,
set_field's scatter, the raw anchor dump. The solver, model and FFT layers are
the same C++ objects driven in the same sequence, so a serial Python run must
agree with the C++ anchor (tests/test_m8_anchor.cxx) HEX-IDENTICALLY, not
merely closely. A tolerance here would not be caution, it would be a hole:
anything looser hides a transfer bug (dtype, stride, offset, stale buffer),
which is exactly what this check exists to catch.

What is compared, per configuration (spinodal_ch, gp_fixture):
  - the final Lyapunov F;
  - per field: mean, sum-of-squares l2 and a position-sensitive moment
    m1 = sum u * flat index -- the offset/transposition catcher (the
    m2.np_match_serial anchor pattern, deliberately reused);
  - the FULL final field, byte-for-byte against the anchor's raw dump.
The reductions are accumulated with plain Python float addition in the
anchor's loop order (k, then j, then i fastest). numpy's pairwise summation
rounds differently, so np.sum must NOT be used here. The accumulation order
is load-bearing and is documented normatively in the anchor's file header.

This script is a ctest check (m8.serial_equivalence); argv[1] is the anchor
binary. It exits non-zero on failure (unittest.main()). The atexit gap is
documented and acceptable at M8.1 (M8.2 adds the hook): a failure mid-way
leaves the solver alive at interpreter exit rather than masking the failure
with a teardown error, and the failure is what must be seen.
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

# The two configurations, mirroring tests/test_m8_anchor.cxx EXACTLY:
# (model name, uniform IC per field). Keep the two files in lockstep.
CONFIGS = (
    ("spinodal_ch", (0.3,)),
    ("gp_fixture", (0.4, 0.6)),
)

NX = 64          # grid extents; the anchor's kNx/kNy/kNz
NY = 64
NZ = 1
DT = 0.005       # the anchor's kDt
STEPS = 200      # the anchor's kSteps

# The anchor binary path from argv[1]; assigned in __main__ before
# unittest.main() runs (the path is deleted from sys.argv so unittest does
# not try to read it as a test name).
ANCHOR = None


def parse_anchor_stdout(text):
    """Parse `M8ANCHOR <model> <qty> <hexfloat>` lines into a dict.

    Hexfloat (`%a` in C, float.fromhex here) is exact: no decimal round-trip
    can lose a bit between the two processes.

    :param text: The anchor's captured stdout.
    :return: {(model, qty): float} for every parsed line.
    """
    ref = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 4 and parts[0] == "M8ANCHOR":
            ref[(parts[1], parts[2])] = float.fromhex(parts[3])
    return ref


def plain_reductions(u):
    """mean, l2, m1 of a (nz, ny, nx) view, in the anchor's exact order.

    Plain Python float accumulation, loop order k -> j -> i (i fastest),
    matching tests/test_m8_anchor.cxx::print_field_stats. Do not substitute
    np.sum: numpy's pairwise summation rounds differently from a sequential
    accumulation, and the comparison is bitwise.

    :param u: A solver field view of shape (nz, ny, nx).
    :return: (mean, l2, m1) with the anchor's definitions:
        mean = sum u / (nx*ny*nz), l2 = sum u^2,
        m1 = sum u * (i + nx*j + nx*ny*k).
    """
    nz, ny, nx = u.shape
    sum_mean = 0.0
    sum_l2 = 0.0
    sum_m1 = 0.0
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                v = float(u[k, j, i])
                sum_mean += v
                sum_l2 += v * v
                sum_m1 += v * (i + nx * j + nx * ny * k)
    cells = nx * ny * nz
    return sum_mean / cells, sum_l2, sum_m1


def hex_of(v):
    """Exact hex representation of a float, for failure messages.

    :param v: A float or numpy floating scalar.
    :return: The float.hex() string.
    """
    return float.hex(float(v))


class SerialEquivalenceTest(unittest.TestCase):
    """Hex-identical equivalence of the Python-driven and C++ solver paths."""

    maxDiff = None

    def fail_with_values(self, what, computed, reference):
        """Fail printing BOTH values in decimal and hex (house style).

        :param what: Quantity name, e.g. "spinodal_ch.mean0".
        :param computed: The Python-driven value.
        :param reference: The anchor's value.
        """
        self.fail(
            "{0}: computed {1!r} ({2}) != reference {3!r} ({4})".format(
                what, computed, hex_of(computed), reference,
                hex_of(reference)))

    def ref_value(self, ref, model_name, qty, stdout):
        """Look up an anchor value, failing loudly when it is absent.

        A missing line means the anchor changed shape (or crashed silently),
        which must be a failure, never a skipped comparison.

        :param ref: The parsed anchor dictionary.
        :param model_name: The model column.
        :param qty: The quantity column.
        :param stdout: The anchor's stdout, included in the failure message.
        :return: The reference float.
        """
        key = (model_name, qty)
        if key not in ref:
            self.fail(
                "the anchor printed no M8ANCHOR line for {0}; anchor stdout "
                "was:\n{1}".format(key, stdout))
        return ref[key]

    def assert_raw_field_identical(self, model_name, a, u, tmpdir):
        """Compare the full final field byte-for-byte with the anchor dump.

        This is the strongest transfer check: it pins every double, not a
        reduction of them. On a mismatch the first few differing elements are
        printed as decimal + hex.

        :param model_name: The model name (raw file prefix).
        :param a: Field index.
        :param u: The live solver view of shape (nz, ny, nx).
        :param tmpdir: The anchor's output directory.
        """
        raw_path = os.path.join(tmpdir, "anchor_{0}_u{1}.raw".format(
            model_name, a))
        with open(raw_path, "rb") as fh:
            ref_bytes = fh.read()
        # The view is C-contiguous (shape (nz, ny, nx), storage order
        # i + Nx*(j + Ny*k)), so ascontiguousarray is a no-op and tobytes()
        # is the exact storage order the anchor wrote.
        got_bytes = np.ascontiguousarray(u).tobytes()
        if len(ref_bytes) != len(got_bytes):
            self.fail(
                "{0}.u{1}: raw field size mismatch: the anchor wrote {2} "
                "bytes, the Python field is {3} bytes".format(
                    model_name, a, len(ref_bytes), len(got_bytes)))
        ref = np.frombuffer(ref_bytes, dtype="<f8")
        got = np.frombuffer(got_bytes, dtype="<f8")
        bad = np.nonzero(ref.view("<u8") != got.view("<u8"))[0]
        if bad.size:
            lines = [
                "{0}.u{1}: full-field byte comparison failed: {2} of {3} "
                "doubles differ (first {4} shown):".format(
                    model_name, a, bad.size, ref.size, min(int(bad.size), 4))
            ]
            for idx in bad[:4]:
                idx = int(idx)
                lines.append(
                    "  flat index {0}: computed {1!r} ({2}) != reference "
                    "{3!r} ({4})".format(
                        idx, float(got[idx]), hex_of(got[idx]),
                        float(ref[idx]), hex_of(ref[idx])))
            self.fail("\n".join(lines))

    def run_config(self, model_name, ic_values, ref, stdout, tmpdir):
        """Drive one configuration and compare every reported quantity.

        :param model_name: The registered model name.
        :param ic_values: The uniform initial value per field.
        :param ref: The parsed anchor dictionary.
        :param stdout: The anchor's stdout (for failure messages).
        :param tmpdir: The anchor's output directory.
        """
        model = alouette.Model(model_name)
        grid = alouette.Grid(nx=NX, ny=NY,
                             lx=2 * math.pi, ly=2 * math.pi)
        solver = alouette.Solver(grid, model, dt=DT)

        # set_field takes the GLOBAL array, shaped (Nz, Ny, Nx) -- the same
        # convention as the field view and gather(), so set_field(a,
        # gather(a)) round-trips. The same uniform array is passed on every
        # rank (here: one rank).
        for a, value in enumerate(ic_values):
            solver.set_field(a, np.full((NZ, NY, NX), value))

        for _ in range(STEPS):
            solver.step()

        energy = solver.lyapunov()
        self.fail_if_different(
            model_name, "F", energy,
            self.ref_value(ref, model_name, "F", stdout))

        for a in range(len(ic_values)):
            u = solver.field(a)
            mean, l2, m1 = plain_reductions(u)
            self.fail_if_different(
                model_name, "mean{0}".format(a), mean,
                self.ref_value(ref, model_name, "mean{0}".format(a), stdout))
            self.fail_if_different(
                model_name, "l2_{0}".format(a), l2,
                self.ref_value(ref, model_name, "l2_{0}".format(a), stdout))
            self.fail_if_different(
                model_name, "m1_{0}".format(a), m1,
                self.ref_value(ref, model_name, "m1_{0}".format(a), stdout))
            self.assert_raw_field_identical(model_name, a, u, tmpdir)
            del u

        # Drop the solver and the model so the strict alouette.finalize()
        # (which refuses while any Solver is alive) can run -- and so the
        # deletion is part of the check: keep_alive must not leak a live
        # object here.
        del solver
        del model

    def fail_if_different(self, model_name, qty, computed, reference):
        """Bitwise comparison with a decimal + hex failure message.

        :param model_name: The model name (message prefix).
        :param qty: The quantity name (message suffix).
        :param computed: The Python-driven value.
        :param reference: The anchor's value.
        """
        if not (computed == reference):
            self.fail_with_values(
                "{0}.{1}".format(model_name, qty), computed, reference)

    def test_serial_equivalence(self):
        """Run the anchor, drive the identical problem, compare bitwise."""
        tmpdir = tempfile.mkdtemp(prefix="m8_serial_equivalence_")
        try:
            proc = subprocess.run(
                [ANCHOR, tmpdir], check=True, capture_output=True, text=True)
            stdout = proc.stdout
            ref = parse_anchor_stdout(stdout)
            if not any(name in ("spinodal_ch", "gp_fixture") for name, _ in
                       ref):
                self.fail(
                    "no M8ANCHOR lines parsed from the anchor stdout; anchor "
                    "stdout was:\n" + stdout)

            alouette.init()
            for model_name, ic_values in CONFIGS:
                self.run_config(model_name, ic_values, ref, stdout, tmpdir)
            alouette.finalize()
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

        print("PASS: m8.serial_equivalence -- spinodal_ch and gp_fixture are "
              "hex-identical to the C++ anchor (scalars and full final "
              "fields)")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: {0} <anchor-binary>".format(sys.argv[0]),
              file=sys.stderr)
        sys.exit(2)
    ANCHOR = sys.argv[1]
    if not os.path.exists(ANCHOR):
        print("anchor binary not found: {0}".format(ANCHOR), file=sys.stderr)
        sys.exit(2)
    # unittest.main() would otherwise read argv[1] as a test name.
    del sys.argv[1]
    unittest.main(verbosity=2)
