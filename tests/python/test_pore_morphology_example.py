#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file test_pore_morphology_example.py
# \brief Analytic tests of example 17 plus its ctest drivers.
# \author Tommaso Barani

import csv
import importlib.util
import math
import os
import shutil
import subprocess
import sys
import types
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = REPO_ROOT / "examples" / "17_pore_morphology" / "pore_morphology.py"
VERIFY_VTI = REPO_ROOT / "scripts" / "verify_vti.sh"

# The CSV schema, pinned literally (the example's own tuple is checked against
# this in the end-to-end run).
CSV_COLUMNS = (
    "frame", "step", "time_s",
    "area_m2", "centroid_x_m", "centroid_y_m", "perimeter_tv_m",
    "semi_axis_major_m", "semi_axis_minor_m", "major_angle_rad",
    "semi_axis_x_m", "semi_axis_y_m", "axis_ratio_y_over_x",
    "phi_min", "phi_max", "collar_ok",
)
FRAME_ARRAYS = ("phi", "T", "rho", "psi", "mu", "rho_eq", "chi", "M_psi")

# The tiny end-to-end configuration (design note, ora-7): same physical
# spacings as the default box (dx = 3.125e-7, dy = 1.5625e-7 m, so eps/dx =
# 3.2 and eps/dy = 6.4), same nominal-area presets scaled by 1/8, and a
# collar that the preset semi-axes satisfy. steps = 2 with cadence 1 -> the
# three frames t = 0, dt, 2 dt.
TINY_LX = 3.0e-5
TINY_LY = 1.5e-5
TINY_N = 96
TINY_EPS = 1.0e-6
TINY_DT = 1.0e-12
TINY_SUBSTEPS = 4
TINY_STEPS = 2
TINY_CADENCE = 1
TINY_SHAPES = {
    "circle": (3.0e-6, 3.0e-6),
    "oblate": (3.75e-6, 2.4e-6),
    "prolate": (2.4e-6, 3.75e-6),
}
SCRATCH = Path("pore_morphology_example")

_example_module = None


def load_example():
    """Import the example by path, stubbing `alouette` only when it is ABSENT.

    The stub is for an interpreter that has numpy but not the built binding;
    it must never hide a BROKEN installed binding. `find_spec` decides: an
    importable module is imported for real (and a failure propagates), a
    genuinely missing one is stubbed for the duration of this import only
    (sys.modules is restored afterwards).

    :return: The imported example module.
    """
    global _example_module
    if _example_module is not None:
        return _example_module
    stub_added = False
    if "alouette" not in sys.modules:
        if importlib.util.find_spec("alouette") is None:
            sys.modules["alouette"] = types.ModuleType("alouette")
            stub_added = True
        # A findable module is left to the example's own `import alouette`,
        # so a binding that is installed but fails to import fails LOUDLY.
    try:
        spec = importlib.util.spec_from_file_location(
            "pore_morphology_example", EXAMPLE)
        if spec is None or spec.loader is None:
            raise ImportError("cannot load the example at {0}".format(EXAMPLE))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        if stub_added:
            sys.modules.pop("alouette", None)
    _example_module = module
    return module


class EllipseDistanceTest(unittest.TestCase):
    """The signed-distance function against analytic and independent values."""

    def setUp(self):
        self.example = load_example()

    def test_circle_reduces_exactly_to_radial_distance(self):
        """ax == ay must be the exact `hypot - R`, not an iteration limit."""
        rng = np.random.default_rng(20261111)
        x = rng.uniform(-3.0, 3.0, 400)
        y = rng.uniform(-3.0, 3.0, 400)
        got = self.example.ellipse_signed_distance(x, y, 0.25, -0.5, 2.0, 2.0)
        want = np.hypot(x - 0.25, y + 0.5) - 2.0
        self.assertTrue(np.array_equal(got, want))

    def test_centre_distance_is_minus_minor_semi_axis(self):
        """The nearest boundary point from the centre is on the minor axis."""
        for ax, ay in ((2.0, 1.0), (1.0, 2.0)):
            got = self.example.ellipse_signed_distance(
                np.array([0.5]), np.array([0.5]), 0.5, 0.5, ax, ay)
            self.assertEqual(float(got[0]), -min(ax, ay))

    def test_on_axis_distances_are_analytic(self):
        """The principal-axis points have closed-form distances (exact)."""
        ax, ay = 2.0, 1.0
        one = lambda x, y: float(self.example.ellipse_signed_distance(
            np.array([x]), np.array([y]), 0.0, 0.0, ax, ay)[0])
        # Vertices, outside.
        self.assertAlmostEqual(one(2.3, 0.0), 0.3, places=12)
        self.assertAlmostEqual(one(-2.3, 0.0), 0.3, places=12)
        self.assertAlmostEqual(one(0.0, 1.3), 0.3, places=12)
        self.assertAlmostEqual(one(0.0, -1.3), 0.3, places=12)
        # Inside, off the evolute cusp: the nearest point is NOT the vertex.
        # d^2 = ay^2 (1 - u^2/(ax^2 - ay^2)) = 1 - 0.25/3.
        self.assertAlmostEqual(one(0.5, 0.0), -math.sqrt(1.0 - 0.25 / 3.0),
                               places=12)
        # Inside, beyond the cusp: the vertex regime.
        self.assertAlmostEqual(one(1.8, 0.0), -0.2, places=12)
        # The oblate interior point: the vertex is the nearest boundary point.
        oblate = float(self.example.ellipse_signed_distance(
            np.array([0.5]), np.array([0.0]), 0.0, 0.0, 1.0, 2.0)[0])
        self.assertAlmostEqual(oblate, -0.5, places=12)

    def test_boundary_points_are_zero(self):
        """The zero level set is the exact ellipse (to roundoff)."""
        ax, ay = 2.5e-5, 1.6e-5
        t = np.linspace(0.0, 2.0 * math.pi, 200, endpoint=False)
        got = self.example.ellipse_signed_distance(
            ax * np.cos(t), ay * np.sin(t), 0.0, 0.0, ax, ay)
        self.assertLessEqual(float(np.max(np.abs(got))), 1e-12 * ax)

    def test_sign_is_negative_inside_and_positive_outside(self):
        """The sign follows the implicit ellipse, not the distance's slope."""
        ax, ay = 2.5e-5, 1.6e-5
        rng = np.random.default_rng(7)
        x = rng.uniform(-4e-5, 4e-5, 500)
        y = rng.uniform(-4e-5, 4e-5, 500)
        got = self.example.ellipse_signed_distance(x, y, 0.0, 0.0, ax, ay)
        implicit = (x / ax) ** 2 + (y / ay) ** 2
        self.assertTrue(np.all(got[implicit < 1.0] < 0.0))
        self.assertTrue(np.all(got[implicit > 1.0] > 0.0))
        # The distance is even: reflecting through the centre changes nothing.
        mirrored = self.example.ellipse_signed_distance(
            -x, -y, 0.0, 0.0, ax, ay)
        self.assertLessEqual(float(np.max(np.abs(got - mirrored))),
                             1e-12 * ax)

    def test_general_points_match_an_independent_dense_sampling(self):
        """Off-axis points vs a dense parametric sampling (a distinct method).

        The reference minimises the distance over 400000 uniformly spaced
        boundary points; its own discretisation error at these axes is below
        the 1e-6 * max-axis tolerance (measured ~1e-8 relative).
        """
        ax, ay = 2.5e-5, 1.6e-5
        rng = np.random.default_rng(11)
        u = rng.uniform(-4e-5, 4e-5, 60)
        v = rng.uniform(-4e-5, 4e-5, 60)
        got = np.abs(self.example.ellipse_signed_distance(
            u, v, 0.0, 0.0, ax, ay))
        t = np.linspace(0.0, 2.0 * math.pi, 200000, endpoint=False)
        qx = ax * np.cos(t)
        qy = ay * np.sin(t)
        reference = np.empty_like(u)
        for start in range(0, len(u), 20):
            stop = min(start + 20, len(u))
            d2 = ((u[start:stop, None] - qx[None, :]) ** 2
                  + (v[start:stop, None] - qy[None, :]) ** 2)
            reference[start:stop] = np.sqrt(d2.min(axis=1))
        self.assertLessEqual(float(np.max(np.abs(got - reference))),
                             1e-6 * max(ax, ay))


class PoreMorphologyTest(unittest.TestCase):
    """The moment/perimeter reduction on synthetic, analytically known masks."""

    def setUp(self):
        self.example = load_example()

    @staticmethod
    def plane(n, circle=None, ellipse=None, angle=0.0, offset=(0.0, 0.0)):
        """A `(n, n)` phi plane: 0 inside the shape, 1 outside.

        :param n: Grid size (unit spacing).
        :param circle: Radius [nodes], or None.
        :param ellipse: (a, b) semi-axes [nodes], or None.
        :param angle: The ellipse's major-axis angle [rad].
        :param offset: The shape's centre (x, y) [nodes].
        :return: The phi plane.
        """
        grid_x, grid_y = np.meshgrid(np.arange(n, dtype=float),
                                     np.arange(n, dtype=float))
        cx, cy = offset
        if circle is not None:
            inside = np.hypot(grid_x - cx, grid_y - cy) < circle
        else:
            a, b = ellipse
            c = math.cos(angle)
            s = math.sin(angle)
            along = (grid_x - cx) * c + (grid_y - cy) * s
            across = -(grid_x - cx) * s + (grid_y - cy) * c
            inside = (along / a) ** 2 + (across / b) ** 2 < 1.0
        return np.where(inside, 0.0, 1.0)

    def test_circle_moments(self):
        """A digital circle: isotropic moments, undefined angle, exact area."""
        phi = self.plane(256, circle=60.0, offset=(128.0, 128.0))
        row = self.example.pore_morphology(phi, 1.0, 1.0)
        self.assertAlmostEqual(row["semi_axis_x_m"], 60.0, delta=0.5)
        self.assertAlmostEqual(row["semi_axis_y_m"], 60.0, delta=0.5)
        self.assertAlmostEqual(row["axis_ratio_y_over_x"], 1.0, delta=0.005)
        self.assertTrue(math.isnan(row["major_angle_rad"]))
        self.assertEqual(row["area_m2"], float(np.count_nonzero(phi < 0.5)))
        self.assertAlmostEqual(row["centroid_x_m"], 128.0, delta=1e-9)
        self.assertAlmostEqual(row["centroid_y_m"], 128.0, delta=1e-9)

    def test_oblate_and_prolate_ordering(self):
        """The covariance axes follow the presets, not the grid."""
        for name, (a, b) in (("oblate", (60.0, 30.0)),
                             ("prolate", (30.0, 60.0))):
            phi = self.plane(256, ellipse=(a, b), offset=(128.0, 128.0))
            row = self.example.pore_morphology(phi, 1.0, 1.0)
            self.assertAlmostEqual(row["semi_axis_x_m"], a, delta=0.02 * a,
                                   msg=name + " semi_axis_x")
            self.assertAlmostEqual(row["semi_axis_y_m"], b, delta=0.02 * b,
                                   msg=name + " semi_axis_y")
            self.assertAlmostEqual(row["semi_axis_major_m"], max(a, b),
                                   delta=0.02 * max(a, b))
            self.assertAlmostEqual(row["semi_axis_minor_m"], min(a, b),
                                   delta=0.02 * min(a, b))
            expected_angle = 0.0 if name == "oblate" else 0.5 * math.pi
            self.assertAlmostEqual(row["major_angle_rad"] % math.pi,
                                   expected_angle, delta=1e-3)
            if name == "oblate":
                self.assertGreater(row["axis_ratio_y_over_x"], 0.495)
                self.assertLess(row["axis_ratio_y_over_x"], 0.505)
            else:
                self.assertGreater(row["axis_ratio_y_over_x"], 1.98)
                self.assertLess(row["axis_ratio_y_over_x"], 2.02)

    def test_rotated_ellipse_angle_and_modulo_pi(self):
        """The major-angle is the eigenvector direction, taken modulo pi."""
        for angle in (math.pi / 4.0, 3.0 * math.pi / 4.0):
            phi = self.plane(256, ellipse=(60.0, 30.0), angle=angle,
                             offset=(128.0, 128.0))
            row = self.example.pore_morphology(phi, 1.0, 1.0)
            self.assertAlmostEqual(row["major_angle_rad"] % math.pi,
                                   angle % math.pi, delta=1e-2)
            self.assertAlmostEqual(row["semi_axis_major_m"], 60.0,
                                   delta=1.2)

    def test_perimeter_is_the_diffuse_interface_total_variation(self):
        """The TV perimeter of a resolved tanh circle converges to 2 pi R.

        A binary mask is a staircase (measured +4.8% at R = 60); the tanh
        profile at eps = 2 nodes is within 0.1%. The 1% tolerance is the FD
        discretisation bound at this resolution, not an observed evolution.
        """
        n = 256
        radius = 60.0
        grid_x, grid_y = np.meshgrid(np.arange(n, dtype=float),
                                     np.arange(n, dtype=float))
        distance = np.hypot(grid_x - 128.0, grid_y - 128.0) - radius
        phi = 0.5 * (1.0 + np.tanh(2.0 * distance / 2.0))
        row = self.example.pore_morphology(phi, 1.0, 1.0)
        perimeter = 2.0 * math.pi * radius
        self.assertAlmostEqual(row["perimeter_tv_m"], perimeter,
                               delta=0.01 * perimeter)

    def test_empty_mask_is_a_clear_failure(self):
        """No zeros, no nan row: an exception that names the problem."""
        with self.assertRaises(RuntimeError):
            self.example.pore_morphology(np.ones((16, 16)), 1.0, 1.0)

    def test_degenerate_mask_is_a_clear_failure(self):
        """A single-node mask has zero extent; its moments are invalid."""
        phi = np.ones((16, 16))
        phi[8, 8] = 0.0
        with self.assertRaises(RuntimeError):
            self.example.pore_morphology(phi, 1.0, 1.0)

    def test_collinear_mask_is_a_clear_failure(self):
        """A four-node horizontal mask has a ZERO minor eigenvalue (no shape).

        The ora-8 rejection: a zero minor axis used to pass (the check was
        `lambda_minor < 0`) and produced a CSV row with a zero semi-axis.
        """
        phi = np.ones((16, 16))
        phi[8, 6:10] = 0.0
        with self.assertRaises(RuntimeError):
            self.example.pore_morphology(phi, 1.0, 1.0)

    def test_non_finite_phi_is_refused(self):
        """One NaN in a valid plane must not become a CSV row of nans."""
        phi = self.plane(32, circle=5.0, offset=(16.0, 16.0))
        phi[3, 3] = np.nan
        with self.assertRaises(RuntimeError):
            self.example.pore_morphology(phi, 1.0, 1.0)

    def test_non_finite_perimeter_is_refused(self):
        """A plane whose gradient overflows is refused, never recorded as inf.

        The extremes are finite (1e308), so the entry check passes; the
        centred difference between them overflows, and the descriptor
        validation must catch the resulting inf perimeter.
        """
        phi = np.ones((16, 16))
        phi[4:12, 4:12] = 0.0
        phi[0, 0] = 1.0e308
        phi[0, 2] = -1.0e308
        with np.errstate(over="ignore", invalid="ignore"):
            with self.assertRaises(RuntimeError):
                self.example.pore_morphology(phi, 1.0, 1.0)

    def test_non_2d_input_is_refused(self):
        """The plane convention is explicit, not guessed."""
        with self.assertRaises(ValueError):
            self.example.pore_morphology(np.ones((2, 8, 8)), 1.0, 1.0)

    def test_collar_rule_and_slack(self):
        """The collar test compares the measured gaps with R_c - slack."""
        phi = self.plane(200, circle=20.0, offset=(100.0, 100.0))
        # Measured semi-axes ~20, centroid ~100: every gap ~80.
        self.assertTrue(self.example.pore_morphology(
            phi, 1.0, 1.0, collar_radius=60.0)["collar_ok"])
        self.assertFalse(self.example.pore_morphology(
            phi, 1.0, 1.0, collar_radius=85.0)["collar_ok"])
        self.assertTrue(self.example.pore_morphology(
            phi, 1.0, 1.0, collar_radius=85.0,
            collar_slack=6.0)["collar_ok"])
        self.assertTrue(self.example.pore_morphology(
            phi, 1.0, 1.0)["collar_ok"])  # no radius -> no test

    def test_collar_uses_the_mask_bounds_not_the_covariance_axes(self):
        """A gas node on the periodic seam breaks the collar, centrally or not.

        The covariance axes are RMS extents, not bounds: this mask still has
        centroid ~100 and semi-axis_x ~20, so a centroid +/- axis test would
        pass (the ora-8 reproduction had `collar_ok=True` with a gas node on
        the seam). The occupied mask's min x is 0, so the collar must fail.
        """
        phi = self.plane(200, circle=20.0, offset=(100.0, 100.0))
        self.assertTrue(self.example.pore_morphology(
            phi, 1.0, 1.0, collar_radius=60.0)["collar_ok"])
        phi[100, 0] = 0.0  # one gas node exactly on the x = 0 seam
        row = self.example.pore_morphology(phi, 1.0, 1.0, collar_radius=60.0)
        self.assertFalse(row["collar_ok"])
        # The covariance descriptors stay meaningful (that is WHY they are
        # kept): the outlier moves the centroid and stretches the RMS extent.
        self.assertGreater(row["semi_axis_x_m"], 20.0)

    def test_phi_extremes_are_reported(self):
        """The row carries the actual field range, not the mask's."""
        phi = np.full((32, 32), 2.0)
        phi[10:20, 10:20] = -0.25
        row = self.example.pore_morphology(phi, 1.0, 1.0)
        self.assertEqual(row["phi_min"], -0.25)
        self.assertEqual(row["phi_max"], 2.0)
        self.assertEqual(row["area_m2"], 100.0)


# ---------------------------------------------------------------------------
# The ctest end-to-end driver (__main__ only).
# ---------------------------------------------------------------------------

def require(condition, label):
    """Print and count one end-to-end check.

    :param condition: The verdict.
    :param label: One-line description.
    :return: `condition`, coerced to bool.
    """
    ok = bool(condition)
    print("  {0} {1}".format("ok  " if ok else "FAIL", label), flush=True)
    return ok


def read_data_array(path, name):
    """Parse one named Float64 DataArray out of an ASCII .vti payload.

    The writer streams whitespace-separated `%.17g` values, so splitting on
    whitespace is the whole format assumption (the io_from_python.py reader,
    reused).

    :param path: The .vti file.
    :param name: The DataArray name.
    :return: The values, or None when the array is absent.
    """
    text = Path(path).read_text(encoding="ascii")
    needle = '<DataArray type="Float64" Name="{0}"'.format(name)
    at = text.find(needle)
    if at < 0:
        return None
    opened = text.find(">", at)
    closed = text.find("</DataArray>", opened)
    if opened < 0 or closed < 0:
        raise ValueError("{0}: malformed <DataArray Name=\"{1}\">".format(
            path, name))
    return [float(token) for token in text[opened + 1:closed].split()]


def pvd_timesteps(path):
    """The timestep values the .pvd collector lists, in order.

    :param path: The .pvd file.
    :return: A list of floats.
    """
    text = Path(path).read_text(encoding="ascii")
    return [float(part.split('"')[1]) for part in text.splitlines()
            if 'timestep="' in part]


def run_one_shape(shape, axes, problems):
    """Run the example for one shape in its own scratch directory, then check.

    :param shape: The --shape value.
    :param axes: (semi-axis x, semi-axis y) [m] for this shape.
    :param problems: The accumulated failure list.
    :return: True when every check of this leg passed.
    """
    directory = SCRATCH / shape
    directory.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, str(EXAMPLE),
        "--shape", shape,
        "--semi-axis-x", repr(axes[0]),
        "--semi-axis-y", repr(axes[1]),
        "--lx", repr(TINY_LX), "--ly", repr(TINY_LY),
        "--nx", str(TINY_N), "--ny", str(TINY_N),
        "--eps", repr(TINY_EPS),
        "--dt", repr(TINY_DT), "--substeps", str(TINY_SUBSTEPS),
        "--steps", str(TINY_STEPS), "--cadence", str(TINY_CADENCE),
    ]
    environment = os.environ.copy()
    environment["OMP_NUM_THREADS"] = "1"
    print("pore_morphology example: shape={0} in {1}".format(
        shape, directory.resolve()), flush=True)
    proc = subprocess.run(command, cwd=str(directory), env=environment,
                          capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        problems.append("{0}: the example exited with {1}".format(
            shape, proc.returncode))
        print(proc.stdout[-2000:])
        print(proc.stderr[-2000:], file=sys.stderr)
        return False
    ok = True
    out_dir = directory / "out_pore_morphology_py"
    csv_path = out_dir / "morphology.csv"
    collector = out_dir / "pore_morphology.pvd"
    ok &= require(csv_path.is_file(), "{0}: morphology.csv exists".format(
        shape))
    ok &= require(collector.is_file(), "{0}: the .pvd collector exists"
                  .format(shape))

    # ---- the CSV schema, rows and monotone times -------------------------
    with open(csv_path, newline="", encoding="ascii") as handle:
        reader = csv.DictReader(handle)
        header = tuple(reader.fieldnames or ())
        rows = list(reader)
    ok &= require(header == CSV_COLUMNS,
                  "{0}: the CSV header is the pinned 16-column schema"
                  .format(shape))
    ok &= require(len(rows) == TINY_STEPS + 1,
                  "{0}: {1} CSV rows (frame 0 plus every cadence step)"
                  .format(shape, len(rows)))
    times = []
    for index, row in enumerate(rows):
        ok &= require(int(row["frame"]) == index and int(row["step"]) == index,
                      "{0}: CSV row {1} carries frame=step={1}".format(
                          shape, index))
        times.append(float(row["time_s"]))
    ok &= require(all(b > a for a, b in zip(times, times[1:])),
                  "{0}: the CSV times are strictly increasing".format(shape))
    expected_times = [index * TINY_DT for index in range(len(times))]
    ok &= require(all(abs(got - want) <= 1e-12 * TINY_DT
                      for got, want in zip(times, expected_times)),
                  "{0}: times are frame * dt (0, dt, 2 dt) to 1e-12 of "
                  "dt".format(shape))
    ok &= require(all(row["collar_ok"] == "1" for row in rows),
                  "{0}: every snapshot satisfies the collar".format(shape))
    if shape == "circle":
        ok &= require(all(row["major_angle_rad"].strip() == "nan"
                          for row in rows),
                      "{0}: the circle's major angle is nan (undefined)"
                      .format(shape))
    names = ("area_m2", "perimeter_tv_m", "semi_axis_major_m",
             "semi_axis_minor_m", "semi_axis_x_m", "semi_axis_y_m")
    finite_positive = all(
        math.isfinite(float(row[name])) and float(row[name]) > 0.0
        for row in rows for name in names)
    ok &= require(finite_positive,
                  "{0}: area/perimeter/axes are finite and positive".format(
                      shape))

    # ---- the frames and the REAL VTK reader ------------------------------
    frames = sorted(out_dir.glob("pore_morphology_*.vti"))
    ok &= require(len(frames) == TINY_STEPS + 1,
                  "{0}: {1} .vti frames on disk".format(
                      shape, TINY_STEPS + 1))
    ok &= require(pvd_timesteps(collector) == times,
                  "{0}: the .pvd timesteps equal the CSV times".format(shape))
    for frame in frames:
        for name in FRAME_ARRAYS:
            values = read_data_array(frame, name)
            ok &= require(values is not None
                          and len(values) == TINY_N * TINY_N,
                          "{0}: {1} carries {2} with {3} values".format(
                              shape, frame.name, name, TINY_N * TINY_N))
    print("  running {0} {1}".format(VERIFY_VTI, out_dir), flush=True)
    verified = True
    try:
        subprocess.run(["bash", str(VERIFY_VTI), str(out_dir.resolve())],
                       check=True, cwd=str(REPO_ROOT))
    except subprocess.CalledProcessError:
        verified = False
    ok &= require(verified,
                  "{0}: the REAL VTK reader accepted every frame".format(
                      shape))

    # ---- the moments ------------------------------------------------------
    first = rows[0]
    if shape == "circle":
        semi_x = float(first["semi_axis_x_m"])
        semi_y = float(first["semi_axis_y_m"])
        ok &= require(abs(semi_x - semi_y) <= 0.03 * max(semi_x, semi_y),
                      "{0}: initial symmetry |a_x - a_y| <= 3%".format(shape))
        ok &= require(abs(float(first["centroid_x_m"]) - 0.5 * TINY_LX)
                      <= TINY_LX / TINY_N,
                      "{0}: centroid x is the box centre (one cell)".format(
                          shape))
        ok &= require(abs(float(first["centroid_y_m"]) - 0.5 * TINY_LY)
                      <= TINY_LY / TINY_N,
                      "{0}: centroid y is the box centre (one cell)".format(
                          shape))
    elif shape == "oblate":
        ok &= require(float(first["semi_axis_x_m"])
                      > 1.2 * float(first["semi_axis_y_m"]),
                      "{0}: a_x > a_y (the preset's ordering)".format(shape))
        ok &= require(abs(float(first["semi_axis_x_m"]) - axes[0])
                      <= 0.05 * axes[0],
                      "{0}: a_x is the preset within 5% (grid moments)"
                      .format(shape))
        ok &= require(abs(float(first["semi_axis_y_m"]) - axes[1])
                      <= 0.05 * axes[1],
                      "{0}: a_y is the preset within 5% (grid moments)"
                      .format(shape))
    else:
        ok &= require(float(first["semi_axis_y_m"])
                      > 1.2 * float(first["semi_axis_x_m"]),
                      "{0}: a_y > a_x (the preset's ordering)".format(shape))
        ok &= require(abs(float(first["semi_axis_x_m"]) - axes[0])
                      <= 0.05 * axes[0],
                      "{0}: a_x is the preset within 5% (grid moments)"
                      .format(shape))
        ok &= require(abs(float(first["semi_axis_y_m"]) - axes[1])
                      <= 0.05 * axes[1],
                      "{0}: a_y is the preset within 5% (grid moments)"
                      .format(shape))
    return ok


# ---------------------------------------------------------------------------
# The np = 2 failure-path regression (ctest pore_migration.morphology_failure_2).
# ---------------------------------------------------------------------------

# Both scenarios fail at frame 0, before any step, so a healthy run finishes
# in seconds; the bound exists to turn the regression (a HANG: rank 0 unwinds
# while its peer enters the next collective) into a FAIL instead of a hung
# ctest.
FAILURE_TIMEOUT = 60
FAILURE_PREFIX = "pore_morphology.py: "
# A scratch root of its own: a concurrent `ctest -j` could otherwise collide
# with the three-shape driver's SCRATCH (and ITS rmtree).
FAILURE_SCRATCH = Path("pore_morphology_failure")


def failure_command(mpirun, arguments):
    """The `mpirun -np 2` command line for one failure scenario.

    :param mpirun: The launcher (ctest passes MPIEXEC_EXECUTABLE).
    :param arguments: The example's arguments.
    :return: The argv list, OMP_NUM_THREADS pinned and PYTHONPATH forwarded.
    """
    command = [mpirun, "-x", "OMP_NUM_THREADS=1", "-np", "2"]
    if os.environ.get("PYTHONPATH"):
        command += ["-x", "PYTHONPATH"]
    return command + [sys.executable, str(EXAMPLE)] + list(arguments)


def failure_scenario(mpirun, label, arguments, prepare, expected, environment):
    """Run one scenario; assert BOTH ranks refuse the SAME way, promptly.

    :param mpirun: The launcher.
    :param label: The scenario name (also its scratch directory).
    :param arguments: The example's arguments.
    :param prepare: Called with the scratch directory before the run.
    :param expected: The cause substring each rank's refusal must carry.
    :param environment: The subprocess environment.
    :return: True when the scenario passed.
    """
    directory = FAILURE_SCRATCH / label
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    prepare(directory)
    command = failure_command(mpirun, arguments)
    print("pore_morphology failure path ({0}): {1}".format(
        label, " ".join(command)), flush=True)
    try:
        proc = subprocess.run(command, cwd=str(directory), env=environment,
                              capture_output=True, text=True,
                              timeout=FAILURE_TIMEOUT)
    except subprocess.TimeoutExpired:
        print("  FAIL {0}: HANG -- mpirun did not terminate within {1} s; a "
              "rank-0 failure stranded its peers".format(
                  label, FAILURE_TIMEOUT), flush=True)
        return False
    ok = True
    ok &= require(proc.returncode == 1,
                  "{0}: mpirun exits exactly rc=1 (got {1})".format(
                      label, proc.returncode))
    # Full-line comparison, not a substring count: the two ranks must emit
    # byte-identical COMPLETE refusal lines (the launcher may interleave
    # output, so collect every full line carrying the prefix).
    refusal_lines = sorted(
        line for line in proc.stderr.splitlines()
        if line.startswith(FAILURE_PREFIX))
    ok &= require(len(refusal_lines) == 2,
                  "{0}: exactly two refusal lines, one per rank (got {1})".format(
                      label, len(refusal_lines)))
    ok &= require(len(set(refusal_lines)) == 1 and expected in refusal_lines[0]
                  if refusal_lines else False,
                  "{0}: both ranks emit the SAME complete refusal line "
                  "carrying {1!r}".format(label, expected))
    if not ok:
        print(proc.stdout[-2000:], flush=True)
        print(proc.stderr[-2000:], file=sys.stderr, flush=True)
    return ok


def failure_mpi(argv):
    """The np = 2 regression: rank-0 failures terminate BOTH ranks promptly.

    Two scenarios, both failing at frame 0:
      * a DEGENERATE diagnostic: an 8x8 grid whose circle holds exactly one
        node, so the mask has no extent and `pore_morphology` raises on rank 0
        AFTER the collective gather;
      * an UNWRITABLE CSV: `morphology.csv` exists as a directory, so rank
        0's `open()` fails BEFORE the first snapshot.
    Without the coordinated provider refusal the first case would strand rank
    1 inside `out.write()` and the second inside the preceding `gather()`;
    both would hang instead of exiting.

    :param argv: [mpirun] (the launcher path).
    :return: 0 when every scenario passed, 1 otherwise, 2 on bad usage.
    """
    if len(argv) != 1:
        print("usage: {0} failure-mpi <mpirun>".format(
            Path(__file__).name), file=sys.stderr)
        return 2
    mpirun = argv[0]
    environment = os.environ.copy()
    environment["OMP_NUM_THREADS"] = "1"
    if FAILURE_SCRATCH.exists():
        shutil.rmtree(FAILURE_SCRATCH)
    FAILURE_SCRATCH.mkdir(parents=True)
    print("pore_migration.morphology_failure_2: rank-0 failures under np = 2",
          flush=True)
    # eps/dx = 3.2, the collar passes, and the one node inside the ellipse is
    # the centre: the mask is one cell, so its covariance has zero extent.
    degenerate = [
        "--shape", "circle",
        "--semi-axis-x", "3e-7", "--semi-axis-y", "3e-7",
        "--lx", "2.5e-6", "--ly", "2.5e-6",
        "--nx", "8", "--ny", "8", "--eps", "1e-6",
        "--dt", "1e-12", "--substeps", "1", "--steps", "1", "--cadence", "1",
    ]
    # The tiny preset config, with `morphology.csv` occupied by a directory.
    unwritable = [
        "--shape", "circle",
        "--semi-axis-x", "3e-6", "--semi-axis-y", "3e-6",
        "--lx", "3e-5", "--ly", "1.5e-5",
        "--nx", "96", "--ny", "96", "--eps", "1e-6",
        "--dt", "1e-12", "--substeps", "4", "--steps", "1",
        "--cadence", "1", "--out", "out_unwritable",
    ]
    ok = failure_scenario(
        mpirun, "degenerate_mask", degenerate, lambda directory: None,
        "the shape diagnostic failed", environment)
    ok &= failure_scenario(
        mpirun, "unwritable_csv", unwritable,
        lambda directory: (directory / "out_unwritable"
                           / "morphology.csv").mkdir(parents=True),
        "cannot write the CSV", environment)
    if not ok:
        print("FAIL: pore_migration.morphology_failure_2 -- a rank-0 failure "
              "did not terminate both ranks uniformly.", file=sys.stderr)
        return 1
    print("PASS: pore_migration.morphology_failure_2 -- a degenerate mask and "
          "an unwritable CSV on rank 0 each terminate BOTH ranks with the "
          "same refusal, no hang.")
    return 0


def main(argv):
    """Dispatch: the three-shape end-to-end driver, or the failure regression.

    :param argv: sys.argv[1:]; `failure-mpi <mpirun>` selects the np = 2
        failure-path regression.
    :return: 0 when every check passed, 1 otherwise, 2 on a missing tool.
    """
    if argv and argv[0] == "failure-mpi":
        return failure_mpi(argv[1:])
    if not EXAMPLE.is_file():
        print("FAIL: the example is missing at {0}".format(EXAMPLE),
              file=sys.stderr)
        return 2
    if not VERIFY_VTI.is_file():
        print("FAIL: the VTK verifier is missing at {0}".format(VERIFY_VTI),
              file=sys.stderr)
        return 2
    if SCRATCH.exists():
        shutil.rmtree(SCRATCH)
    SCRATCH.mkdir(parents=True)
    print("pore_migration.morphology_example: three shapes, tiny config "
          "({0}x{1} cells, {2} steps, dt={3:g} s)".format(
              TINY_N, TINY_N, TINY_STEPS, TINY_DT), flush=True)
    problems = []
    failed = []
    for shape in ("circle", "oblate", "prolate"):
        if not run_one_shape(shape, TINY_SHAPES[shape], problems):
            failed.append(shape)
            print("FAIL: {0} leg failed".format(shape), file=sys.stderr)
    if failed or problems:
        print("FAIL: pore_migration.morphology_example -- {0} leg(s) and "
              "{1} fatal error(s):".format(len(failed), len(problems)),
              file=sys.stderr)
        for problem in problems:
            print("      - {0}".format(problem), file=sys.stderr)
        return 1
    print("PASS: pore_migration.morphology_example -- three shapes, three "
          "frames and three CSV rows each, the real VTK reader accepted "
          "every frame, the moments follow the presets.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
