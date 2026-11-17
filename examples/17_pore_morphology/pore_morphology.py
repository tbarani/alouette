#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
# \file pore_morphology.py
# \brief Example 17: pore morphology diagnostics in a rectangular domain (Python only).
# \author Tommaso Barani

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np

import alouette

# ---- the frozen SI case, mirroring examples/16_pore_migration ---------------
# The box is RECTANGULAR: Lx = 2e-4 m, Ly = 1e-4 m, so the default circle keeps
# four radii of collar on each x side and one and a half on each y side (the
# collar rule needs max(a_x, a_y) = one radius). The spacings are example 16's
# (dx = 3.125e-7 m, dy = 1.5625e-7 m): y is the gradient direction and is
# refined, x is the "three cells per eps" one.
LX = 2.0e-4          # box length along x [m]
LY = 1.0e-4          # box length along y [m]
NX = 640             # cells along x (dx = 3.125e-7 m = eps/3.2)
NY = 640             # cells along y (dy = 1.5625e-7 m = eps/6.4)
EPS = 1.0e-6         # interface width [m]
TEMP_REF = 2000.0    # the profile's reference temperature [K]
GRAD_T = 1.0e5       # |dT/dy| at the pore centre [K/m]
DT = 1.0e-12         # inside the measured explicit window [s]
SUBSTEPS = 4         # internal updates per step
STEPS = 20           # t = 2e-11 s (a machinery window, not a migration one)
CADENCE = 5          # a frame every 5 steps (0, 5, 10, 15, 20)
MIN_CELLS_PER_EPS = 3.0  # the house "three cells across the interface" rule

OUT_DIR = "out_pore_morphology_py"  # relative to the CWD (the smoke's scratch)
LABEL = "pore_morphology"
CSV_NAME = "morphology.csv"
FIELDS = (("phi", 0), ("T", 1), ("rho", 2))
# The model-derived arrays, in the model's own names. "T" is already a field.
DERIVED = ("psi", "mu", "rho_eq", "chi", "M_psi")

# The single-pore collar: the thresholded pore's OCCUPIED CELLS must keep
# max(a_x, a_y) of clear space to every periodic seam, or its periodic images
# interact and the seam-free moment formulas below stop meaning what they say.
COLLAR_SLACK_CELLS = 0.5  # per-snapshot slack: the threshold mask's own scale

# Shape presets: (semi-axis x, semi-axis y) [m], same nominal area
# pi * 4e-10 m2. The names state the ROTATION relative to the fixed axes:
# oblate is wider along x, prolate is taller along y.
SHAPE_PRESETS = {
    "circle": (2.0e-5, 2.0e-5),
    "oblate": (2.5e-5, 1.6e-5),
    "prolate": (1.6e-5, 2.5e-5),
}

CSV_COLUMNS = (
    "frame", "step", "time_s",
    "area_m2", "centroid_x_m", "centroid_y_m", "perimeter_tv_m",
    "semi_axis_major_m", "semi_axis_minor_m", "major_angle_rad",
    "semi_axis_x_m", "semi_axis_y_m", "axis_ratio_y_over_x",
    "phi_min", "phi_max", "collar_ok",
)

# The ellipse distance solver: 64 angular samples locate the nearest local
# minimum, then a clamped Newton drives the closest-point parameter to
# machine precision. 24 iterations is overkill at this sample density (the
# measured worst-case error against a dense independent sampling is ~1e-8
# relative at the preset aspect ratios), and it costs one numpy pass per
# iteration, so it is cheap next to one solver step.
ELLIPSE_SAMPLES = 64
NEWTON_ITERATIONS = 24
TWO_PI = 2.0 * math.pi

# Below this axis ratio the major-axis ANGLE is the digital mask's own grid
# anisotropy, not a shape: a thresholded circle on these anisotropic grids
# (dx != dy) measures a ~0.7% axis difference. The angle is then written nan
# rather than as a meaningless direction.
CIRCULAR_AXIS_TOL = 0.02

# Rank 0's identity, set once init() has run; every print goes through say().
_rank = 0


def say(message):
    """Print one line on rank 0 only.

    Every rank runs the full flow (the collectives are never inside a rank-0
    branch); this branches around the USE of the values only.

    :param message: The line to print.
    """
    if _rank == 0:
        print(message, flush=True)


# ---------------------------------------------------------------------------
# The geometry: a signed Euclidean distance to an ellipse (pure numpy).
# ---------------------------------------------------------------------------


def _general_ellipse_magnitude(u, v, ax, ay):
    """Unsigned distance to the ellipse for points off both axes and centre.

    The closest point on `(ax cos t, ay sin t)` minimises
    `(ax cos t - u)^2 + (ay sin t - v)^2`; its stationarity condition is
    `f(t) = (ay^2 - ax^2) sin t cos t + ax u sin t - ay v cos t = 0`, and the
    minimum is an ascending root. A coarse angular sample finds the basin, then
    Newton on f (clamped to the sample bracket) refines it. The strict
    minimum against the sampled distance is kept as a safeguard: the result is
    never worse than the sampling itself.

    :param u: Centred x coordinates (any shape).
    :param v: Centred y coordinates (same shape as `u`).
    :param ax: Semi-axis along x [m], positive and != ay.
    :param ay: Semi-axis along y [m], positive.
    :return: The unsigned distance, same shape as `u`/`v`.
    """
    angles = np.linspace(0.0, TWO_PI, ELLIPSE_SAMPLES, endpoint=False)
    cosines = np.cos(angles)
    sines = np.sin(angles)
    best = None
    nearest = None
    for sample in range(ELLIPSE_SAMPLES):
        d2 = (u - ax * cosines[sample]) ** 2 + (v - ay * sines[sample]) ** 2
        if best is None:
            best = d2.copy()
            nearest = np.zeros(d2.shape, dtype=np.int16)
        else:
            better = d2 < best
            best = np.where(better, d2, best)
            nearest = np.where(better, sample, nearest)
    half_step = TWO_PI / ELLIPSE_SAMPLES
    lower = angles[nearest] - half_step
    upper = angles[nearest] + half_step
    t = angles[nearest].copy()
    ax2 = ax * ax
    ay2 = ay * ay
    for _ in range(NEWTON_ITERATIONS):
        c = np.cos(t)
        s = np.sin(t)
        f = (ay2 - ax2) * s * c + ax * u * s - ay * v * c
        df = (ay2 - ax2) * (c * c - s * s) + ax * u * c + ay * v * s
        step = np.where(np.abs(df) > 1e-300, f / df, 0.0)
        t = np.clip(t - step, lower, upper)
    candidate = np.sqrt((u - ax * np.cos(t)) ** 2 + (v - ay * np.sin(t)) ** 2)
    return np.minimum(candidate, np.sqrt(best))


def _axis_ellipse_magnitude(along, semi_along, semi_across):
    """Unsigned distance for a point on one of the ellipse's own axes.

    On the x-axis the stationary points are the two vertices and, when
    `|c| <= 1` with `c = ax u/(ax^2 - ay^2)`, the pair
    `(ax c, +/- ay sqrt(1 - c^2))`, whose distance squared is
    `ay^2 (1 - u^2/(ax^2 - ay^2))`. The smaller of the valid candidates is the
    exact nearest distance, which is why the axis case is handled
    analytically instead of by the general Newton pass (a point on an axis is
    common on a regular grid, and at the vertex the general derivative root is
    a double root).

    :param along: The coordinate along the axis [m].
    :param semi_along: The semi-axis along that axis [m].
    :param semi_across: The other semi-axis [m].
    :return: The unsigned distance, same shape as `along`.
    """
    magnitude = np.abs(np.abs(along) - semi_along)
    denominator = semi_along * semi_along - semi_across * semi_across
    if denominator != 0.0:
        c = semi_along * along / denominator
        valid = np.abs(c) <= 1.0
        if np.any(valid):
            candidate = semi_across * np.sqrt(np.maximum(
                0.0,
                1.0 - np.where(valid, along * along / denominator, 0.0)))
            magnitude = np.where(valid, np.minimum(magnitude, candidate),
                                 magnitude)
    return magnitude


def ellipse_signed_distance(x, y, cx, cy, ax, ay):
    """Signed Euclidean distance to an axis-aligned ellipse.

    Negative inside, positive outside, zero on the boundary. For a circle
    (`ax == ay`) this is EXACTLY `hypot(x-cx, y-cy) - ax` (the radial formula,
    no closest-point iteration). The centre and the principal-axis points are
    handled analytically; every other point goes through the safeguarded
    closest-point solver. It is an initialization tool: the level set
    `d = 0` is the exact ellipse even though `phi = tanh(...)` is a diffuse
    representation of it.

    :param x: x coordinates [m] (any shape; broadcast against `y`).
    :param y: y coordinates [m] (broadcast against `x`).
    :param cx: Ellipse centre x [m].
    :param cy: Ellipse centre y [m].
    :param ax: Semi-axis along x [m], positive.
    :param ay: Semi-axis along y [m], positive.
    :return: The signed distance [m], the broadcast shape of `x` and `y`.
    """
    u = np.asarray(x, dtype=float) - cx
    v = np.asarray(y, dtype=float) - cy
    u, v = np.broadcast_arrays(u, v)
    if ax == ay:
        return np.hypot(u, v) - ax
    inside = (u * u) / (ax * ax) + (v * v) / (ay * ay) < 1.0
    magnitude = _general_ellipse_magnitude(u, v, ax, ay)
    centre = (u == 0.0) & (v == 0.0)
    on_x = (v == 0.0) & ~centre
    on_y = (u == 0.0) & ~centre
    if np.any(centre):
        magnitude = np.where(centre, min(ax, ay), magnitude)
    if np.any(on_x):
        magnitude = np.where(on_x, _axis_ellipse_magnitude(u, ax, ay),
                             magnitude)
    if np.any(on_y):
        magnitude = np.where(on_y, _axis_ellipse_magnitude(v, ay, ax),
                             magnitude)
    return np.where(inside, -magnitude, magnitude)


# ---------------------------------------------------------------------------
# The morphology: one snapshot -> the shape descriptors of the CSV.
# ---------------------------------------------------------------------------


def pore_morphology(phi, dx, dy, collar_radius=None, collar_slack=0.0):
    """Reduce one gathered phi plane to its shape descriptors.

    The pore is the threshold set `phi < 0.5` (`phi = 0` is gas, `1` solid),
    so the interface's `phi = 0.5` nodes are excluded. `w` is that mask,
    `dA = dx dy`, and the same NODE coordinates as the initial condition
    (`i dx`, `j dy`) are used -- no seam-node reweighting: this mask is
    compact by construction, and the collar test is what keeps it away from
    its periodic images.

    :param phi: The `(Ny, Nx)` phi plane, gap-free (a gathered global plane).
    :param dx: The x node spacing [m].
    :param dy: The y node spacing [m].
    :param collar_radius: The required clearance from every periodic seam [m]
        to the OCCUPIED MASK'S BOUNDS (the mask cells' min/max node
        coordinates, not the covariance axes, which are RMS extents and not
        bounds); None skips the test.
    :param collar_slack: A slack subtracted from every required clearance
        [m]. The threshold mask carries pixel-scale noise, so a sub-cell
        shortfall is not a broken single-pore assumption.
    :return: A dict with the CSV's geometry columns plus `collar_ok`.
    :raises ValueError: `phi` is not a 2-D plane, or the grid is degenerate.
    :raises RuntimeError: `phi` is non-finite, the mask is empty or
        degenerate, or a descriptor is not finite and positive (a clear
        diagnostic failure, never a row of zeros, nans or infs).
    """
    if phi.ndim != 2:
        raise ValueError("pore_morphology: phi must be a 2-D plane; got a "
                         "{0}-D array".format(phi.ndim))
    if not (np.isfinite(dx) and np.isfinite(dy) and dx > 0.0 and dy > 0.0):
        raise ValueError("pore_morphology: dx and dy must be positive and "
                         "finite")
    if not np.all(np.isfinite(phi)):
        raise RuntimeError(
            "pore_morphology: phi carries non-finite values (nan or inf); "
            "the diagnostics need a finite plane, and the CSV never records "
            "a non-finite row")
    ny, nx = phi.shape
    mask = phi < 0.5
    count = int(np.count_nonzero(mask))
    if count == 0:
        raise RuntimeError(
            "pore_morphology: the thresholded pore is empty (no node has "
            "phi < 0.5); the shape descriptors are undefined")
    weights = mask.astype(float)
    x = np.arange(nx, dtype=float) * dx
    y = np.arange(ny, dtype=float) * dy
    centroid_x = float(np.sum(weights * x[None, :]) / count)
    centroid_y = float(np.sum(weights * y[:, None]) / count)
    cxx = float(np.sum(weights * (x[None, :] - centroid_x) ** 2) / count)
    cyy = float(np.sum(weights * (y[:, None] - centroid_y) ** 2) / count)
    cxy = float(np.sum(weights * (x[None, :] - centroid_x)
                       * (y[:, None] - centroid_y)) / count)
    if not (math.isfinite(cxx) and math.isfinite(cyy)
            and math.isfinite(cxy)):
        raise RuntimeError("pore_morphology: the mask's second moments are "
                           "not finite")
    half_trace = 0.5 * (cxx + cyy)
    radius = math.sqrt(max(0.25 * (cxx - cyy) ** 2 + cxy * cxy, 0.0))
    lambda_major = half_trace + radius
    lambda_minor = half_trace - radius
    # BOTH eigenvalues must be STRICTLY positive: a zero minor eigenvalue is
    # a one-node or collinear mask, which has no shape (semi-axis zero).
    if not (math.isfinite(lambda_major) and math.isfinite(lambda_minor)) \
            or lambda_major <= 0.0 or lambda_minor <= 0.0:
        raise RuntimeError(
            "pore_morphology: the covariance eigenvalues must be finite and "
            "strictly positive (lambda_major={0!r}, lambda_minor={1!r}); the "
            "mask is degenerate (one node or a collinear set has no shape)"
            .format(lambda_major, lambda_minor))
    # A uniform ellipse's covariance is diag(a^2/4, b^2/4), so 2 sqrt(eigen)
    # recovers the semi-axes. The same factor on C_xx/C_yy gives the
    # axis-aligned extents (equal to the semi-axes for an axis-aligned shape
    # and the RMS extents otherwise).
    semi_axis_major = 2.0 * math.sqrt(lambda_major)
    semi_axis_minor = 2.0 * math.sqrt(lambda_minor)
    semi_axis_x = 2.0 * math.sqrt(cxx)
    semi_axis_y = 2.0 * math.sqrt(cyy)
    if semi_axis_major - semi_axis_minor <= CIRCULAR_AXIS_TOL * semi_axis_major:
        major_angle = float("nan")
    else:
        major_angle = float((0.5 * math.atan2(2.0 * cxy, cxx - cyy)) % math.pi)
    # Total variation of phi, with periodic CENTRED differences at the
    # physical spacings. For a tanh interface integral |grad phi| dV equals
    # the contour length times the unit jump, so this is a diffuse-interface
    # perimeter estimate, not an exact contour length.
    grad_x = (np.roll(phi, 1, axis=1) - np.roll(phi, -1, axis=1)) / (2.0 * dx)
    grad_y = (np.roll(phi, 1, axis=0) - np.roll(phi, -1, axis=0)) / (2.0 * dy)
    perimeter = float(dx * dy * np.sum(np.hypot(grad_x, grad_y)))
    area = float(count) * dx * dy
    # The CSV never carries a zero, nan or inf descriptor: validate every
    # reported geometry column before the row exists.
    for name, value in (("area_m2", area),
                        ("perimeter_tv_m", perimeter),
                        ("semi_axis_major_m", semi_axis_major),
                        ("semi_axis_minor_m", semi_axis_minor),
                        ("semi_axis_x_m", semi_axis_x),
                        ("semi_axis_y_m", semi_axis_y)):
        if not (math.isfinite(value) and value > 0.0):
            raise RuntimeError(
                "pore_morphology: {0} must be finite and positive; got {1!r} "
                "(the plane is invalid; the CSV never records a zero or "
                "non-finite descriptor)".format(name, value))
    collar_ok = True
    if collar_radius is not None:
        lx = nx * dx
        ly = ny * dy
        # The clearance is measured from the OCCUPIED MASK'S BOUNDS. The
        # covariance semi-axes are RMS extents, not bounds: a deformed or
        # seam-touching mask can have a cell well outside centroid +/- axis,
        # which the old check missed (the ora-8 finding).
        rows, cols = np.nonzero(mask)
        gaps = (float(cols.min()) * dx,
                lx - float(cols.max()) * dx,
                float(rows.min()) * dy,
                ly - float(rows.max()) * dy)
        collar_ok = all(gap >= collar_radius - collar_slack for gap in gaps)
    return {
        "area_m2": area,
        "centroid_x_m": centroid_x,
        "centroid_y_m": centroid_y,
        "perimeter_tv_m": perimeter,
        "semi_axis_major_m": semi_axis_major,
        "semi_axis_minor_m": semi_axis_minor,
        "major_angle_rad": major_angle,
        "semi_axis_x_m": semi_axis_x,
        "semi_axis_y_m": semi_axis_y,
        "axis_ratio_y_over_x": float(semi_axis_y / semi_axis_x),
        "phi_min": float(phi.min()),
        "phi_max": float(phi.max()),
        "collar_ok": bool(collar_ok),
    }


# ---------------------------------------------------------------------------
# The frozen SI case.
# ---------------------------------------------------------------------------


def temperature_profile(y, temp_ref, grad_temp, ly):
    """The frozen profile T0(y) = T_ref - (dT/2) sin(2 pi (y - Ly/2)/Ly).

    The amplitude is fixed by the slope at the origin: there
    `dT/dy = -(dT/2)(2 pi/Ly) cos(0) = -grad_temp`, so `dT = grad_temp Ly/pi`.
    The sine is exactly periodic and smooth, unlike a linear ramp whose seam
    rings under the spectral derivative (example 16's derivation, reused).

    :param y: The global y coordinates [m] (any shape).
    :param temp_ref: The reference temperature [K].
    :param grad_temp: The gradient magnitude at the origin [K/m].
    :param ly: The periodic box length [m].
    :return: T0 [K], the same shape as `y`.
    """
    amplitude = grad_temp * ly / math.pi
    return temp_ref - 0.5 * amplitude * np.sin(
        2.0 * math.pi * (y - 0.5 * ly) / ly)


def initial_state(model, cfg):
    """The GLOBAL (1, NY, NX) initial (phi, T, rho).

    `phi` is the tanh of the signed distance to the ellipse, `T` is the frozen
    T0(y) broadcast over x, and `rho` is the model's own equilibrium
    `rho_eq(phi, T)`: the state starts on the constrained equilibrium of the
    frozen profile, so `psi = psi_eq(T0)` everywhere. T0 is BROADCAST to the
    full shape before the call (the binding pairs identical shapes only).
    This is an initialization, not a stationary curved-interface solution.

    :param model: The PoreMigration model (rho_eq is its own callable).
    :param cfg: The resolved configuration (see parse_args).
    :return: Three C-contiguous arrays of shape (1, NY, NX).
    """
    dx = cfg.lx / cfg.nx
    dy = cfg.ly / cfg.ny
    x = np.arange(cfg.nx, dtype=float) * dx
    y = np.arange(cfg.ny, dtype=float) * dy
    grid_x, grid_y = np.meshgrid(x, y)
    distance = ellipse_signed_distance(
        grid_x, grid_y, 0.5 * cfg.lx, 0.5 * cfg.ly,
        cfg.semi_axis_x, cfg.semi_axis_y)
    phi = 0.5 * (1.0 + np.tanh(2.0 * distance / cfg.eps))
    temperature = np.broadcast_to(
        temperature_profile(y, cfg.temp_ref, cfg.grad_temp, cfg.ly)[:, None],
        (cfg.ny, cfg.nx)).copy()
    rho = model.rho_eq(phi, temperature)
    return (np.ascontiguousarray(phi[None]),
            np.ascontiguousarray(temperature[None]),
            np.ascontiguousarray(rho[None]))


# ---------------------------------------------------------------------------
# Configuration: parse, resolve the shape, validate before touching the grid.
# ---------------------------------------------------------------------------


def parse_args(argv):
    """Parse the command line: an optional positional step override first.

    The positional form is what examples.python_smoke passes (`5`); it wins
    over `--steps`, so the smoke's tiny run cannot be lengthened by accident.
    Every other knob is a named option. The shape presets fill any axis not
    given explicitly; an explicit axis that contradicts the named shape is
    REFUSED, never silently swapped.

    :param argv: sys.argv[1:].
    :return: The argparse namespace, with the axes resolved from the preset.
    :raises SystemExit: argparse's own usage error (caller maps it to rc 2).
    """
    remaining = list(argv)
    positional_steps = None
    if remaining and not remaining[0].startswith("-"):
        try:
            positional_steps = int(remaining[0])
        except ValueError:
            raise ValueError(
                "the positional argument is the step count, and it must be "
                "an integer; got {0!r}".format(remaining[0])) from None
        remaining = remaining[1:]
    parser = argparse.ArgumentParser(
        description="The pore-shape diagnostics of the frozen pore-migration "
                    "case (examples/17_pore_morphology): frames + one "
                    "morphology CSV row per snapshot.")
    parser.add_argument("--shape", choices=sorted(SHAPE_PRESETS),
                        default="circle",
                        help="Preset shape (default circle): circle requires "
                             "equal axes, oblate a_x > a_y, prolate a_y > "
                             "a_x.")
    parser.add_argument("--semi-axis-x", type=float, default=None,
                        help="Override the shape preset's x semi-axis [m].")
    parser.add_argument("--semi-axis-y", type=float, default=None,
                        help="Override the shape preset's y semi-axis [m].")
    parser.add_argument("--lx", type=float, default=LX, help="Box x [m].")
    parser.add_argument("--ly", type=float, default=LY, help="Box y [m].")
    parser.add_argument("--nx", type=int, default=NX, help="Cells along x.")
    parser.add_argument("--ny", type=int, default=NY, help="Cells along y.")
    parser.add_argument("--eps", type=float, default=EPS,
                        help="Interface width [m].")
    parser.add_argument("--temp-ref", type=float, default=TEMP_REF,
                        help="Frozen profile reference temperature [K].")
    parser.add_argument("--grad-temp", type=float, default=GRAD_T,
                        help="Frozen profile gradient at the origin [K/m].")
    parser.add_argument("--dt", type=float, default=DT, help="Step [s].")
    parser.add_argument("--formulation", choices=("potential", "density"),
                        default="potential",
                        help="C++ field-2 formulation (default: potential).")
    parser.add_argument("--substeps", type=int, default=SUBSTEPS,
                        help="Internal updates per step.")
    parser.add_argument("--steps", type=int, default=STEPS,
                        help="Number of solver steps.")
    parser.add_argument("--cadence", type=int, default=CADENCE,
                        help="A frame every N steps (plus frame 0 and the "
                             "final state).")
    parser.add_argument("--out", default=OUT_DIR,
                        help="Output directory, relative to the CWD.")
    cfg = parser.parse_args(remaining)
    if positional_steps is not None:
        cfg.steps = positional_steps
    preset_x, preset_y = SHAPE_PRESETS[cfg.shape]
    if cfg.semi_axis_x is None:
        cfg.semi_axis_x = preset_x
    if cfg.semi_axis_y is None:
        cfg.semi_axis_y = preset_y
    return cfg


def validate_config(cfg):
    """Refuse a configuration the diagnostics could not read meaningfully.

    Runs identically on every rank BEFORE any collective (the command line is
    the same everywhere), so a refusal is safe to raise. The checks are the
    documentation: finite positive box, axes, eps and dt; positive integer
    counts; the shape's axis relation; three cells per eps on both axes; the
    single-pore collar; a strictly positive frozen profile.

    :param cfg: The resolved configuration (parse_args).
    :raises ValueError: The first violated condition, named with its value.
    """
    for name in ("lx", "ly", "eps", "dt", "temp_ref", "grad_temp",
                 "semi_axis_x", "semi_axis_y"):
        value = getattr(cfg, name)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError("{0} must be positive and finite; got {1!r}"
                             .format(name, value))
    for name in ("nx", "ny", "substeps", "steps", "cadence"):
        value = getattr(cfg, name)
        if not isinstance(value, int) or value <= 0:
            raise ValueError("{0} must be a positive integer; got {1!r}"
                             .format(name, value))
    if cfg.shape == "circle":
        if cfg.semi_axis_x != cfg.semi_axis_y:
            raise ValueError(
                "shape 'circle' requires equal semi-axes; got a_x={0!r} "
                "and a_y={1!r}. Pass equal --semi-axis-x/--semi-axis-y, or "
                "name the shape you mean (oblate: a_x > a_y, prolate: "
                "a_y > a_x). No silent swap.".format(cfg.semi_axis_x,
                                                     cfg.semi_axis_y))
    elif cfg.shape == "oblate":
        if not cfg.semi_axis_x > cfg.semi_axis_y:
            raise ValueError(
                "shape 'oblate' requires a_x > a_y; got a_x={0!r} and "
                "a_y={1!r} (no silent swap)".format(cfg.semi_axis_x,
                                                    cfg.semi_axis_y))
    else:
        if not cfg.semi_axis_y > cfg.semi_axis_x:
            raise ValueError(
                "shape 'prolate' requires a_y > a_x; got a_x={0!r} and "
                "a_y={1!r} (no silent swap)".format(cfg.semi_axis_x,
                                                    cfg.semi_axis_y))
    dx = cfg.lx / cfg.nx
    dy = cfg.ly / cfg.ny
    if cfg.eps / dx < MIN_CELLS_PER_EPS or cfg.eps / dy < MIN_CELLS_PER_EPS:
        raise ValueError(
            "the interface is under-resolved: eps/dx={0:.2f}, eps/dy={1:.2f} "
            "but at least {2:g} cells per eps are required (the house "
            "criterion; the 2/3 dealias otherwise moves the interface)"
            .format(cfg.eps / dx, cfg.eps / dy, MIN_CELLS_PER_EPS))
    collar = max(cfg.semi_axis_x, cfg.semi_axis_y)
    gaps = {
        "c_x - a_x": 0.5 * cfg.lx - cfg.semi_axis_x,
        "L_x - c_x - a_x": 0.5 * cfg.lx - cfg.semi_axis_x,
        "c_y - a_y": 0.5 * cfg.ly - cfg.semi_axis_y,
        "L_y - c_y - a_y": 0.5 * cfg.ly - cfg.semi_axis_y,
    }
    for label, gap in gaps.items():
        if gap < collar:
            raise ValueError(
                "the single-pore collar is violated at initialization: "
                "{0} = {1!r} m < max(a_x, a_y) = {2!r} m. The pore's "
                "periodic images would interact; enlarge --lx/--ly or shrink "
                "the axis.".format(label, gap, collar))
    y = np.arange(cfg.ny, dtype=float) * dy
    profile = temperature_profile(y, cfg.temp_ref, cfg.grad_temp, cfg.ly)
    if not np.all(np.isfinite(profile)) or np.min(profile) <= 0.0:
        raise ValueError(
            "the frozen profile must be positive everywhere; it spans "
            "[{0!r}, {1!r}] K. Lower --grad-temp or raise --temp-ref."
            .format(float(np.min(profile)), float(np.max(profile))))


def describe(cfg):
    """Print (rank 0) the resolved configuration and the achieved ratios.

    :param cfg: The validated configuration.
    """
    dx = cfg.lx / cfg.nx
    dy = cfg.ly / cfg.ny
    collar = max(cfg.semi_axis_x, cfg.semi_axis_y)
    say("pore_morphology.py: shape={0}, a_x={1:g} m, a_y={2:g} m, "
        "collar R_c={3:g} m".format(cfg.shape, cfg.semi_axis_x,
                                    cfg.semi_axis_y, collar))
    say("  box {0:g} x {1:g} m on {2} x {3} cells (dx={4:.4g}, dy={5:.4g} m)"
        .format(cfg.lx, cfg.ly, cfg.nx, cfg.ny, dx, dy))
    say("  interface eps={0:g} m: eps/dx={1:.2f}, eps/dy={2:.2f} cells "
        "(>= {3:g} required)".format(cfg.eps, cfg.eps / dx, cfg.eps / dy,
                                     MIN_CELLS_PER_EPS))
    y = np.arange(cfg.ny, dtype=float) * dy
    profile = temperature_profile(y, cfg.temp_ref, cfg.grad_temp, cfg.ly)
    say("  frozen T0: T_ref={0:g} K, centre gradient=-{1:g} K/m, T0 in "
        "[{2:.6g}, {3:.6g}] K".format(cfg.temp_ref, cfg.grad_temp,
                                       float(np.min(profile)),
                                       float(np.max(profile))))
    say("  dt={0:g} s x {1} substeps, {2} steps, a frame every {3} (plus 0 "
        "and the final state)".format(cfg.dt, cfg.substeps, cfg.steps,
                                      cfg.cadence))


# ---------------------------------------------------------------------------
# The run.
# ---------------------------------------------------------------------------


def format_row(row, frame, step, time):
    """One CSV record: the exact column order, full-precision floats.

    :param row: The `pore_morphology` dict.
    :param frame: The frame index.
    :param step: The solver step count at this snapshot.
    :param time: The solver time [s].
    :return: A list of strings/ints, one per CSV column.
    """
    return [
        frame, step, repr(time),
        repr(row["area_m2"]), repr(row["centroid_x_m"]),
        repr(row["centroid_y_m"]), repr(row["perimeter_tv_m"]),
        repr(row["semi_axis_major_m"]), repr(row["semi_axis_minor_m"]),
        repr(row["major_angle_rad"]), repr(row["semi_axis_x_m"]),
        repr(row["semi_axis_y_m"]), repr(row["axis_ratio_y_over_x"]),
        repr(row["phi_min"]), repr(row["phi_max"]),
        int(row["collar_ok"]),
    ]


def diagnose(solver, cfg, frame, step, record_failure):
    """Gather the phi plane (COLLECTIVE) and reduce it (rank 0).

    The gather must run on every rank; the moments and the print are rank 0's.
    A rank-0 reduction failure (an empty or degenerate mask, a non-finite
    plane) is RECORDED, not raised: the following `OutputSeries::write` is the
    next collective, and its provider carries the message to every rank.
    Raising here would unwind rank 0 alone and strand its peers. The CSV row
    of a failing snapshot is not written.

    :param solver: The Python Solver.
    :param cfg: The validated configuration.
    :param frame: The frame index of this snapshot.
    :param step: The solver step count at this snapshot.
    :param record_failure: Called with a message string on a rank-0 failure.
    :return: The `pore_morphology` dict on rank 0 (None when the reduction
        failed), None elsewhere.
    """
    phi = solver.gather(0)
    if _rank != 0:
        return None
    try:
        row = pore_morphology(phi[0], cfg.lx / cfg.nx, cfg.ly / cfg.ny,
                              collar_radius=max(cfg.semi_axis_x,
                                                cfg.semi_axis_y),
                              collar_slack=COLLAR_SLACK_CELLS
                              * max(cfg.lx / cfg.nx, cfg.ly / cfg.ny))
        say("  frame {0}  step {1:4d}  t={2:.3e} s  A={3:.6e} m2  "
            "a_x={4:.4e} a_y={5:.4e} m  P_tv={6:.6e} m  collar={7}".format(
                frame, step, solver.time(), row["area_m2"],
                row["semi_axis_x_m"], row["semi_axis_y_m"],
                row["perimeter_tv_m"],
                "ok" if row["collar_ok"] else "BROKEN"))
        return row
    except Exception as exc:  # noqa: BLE001 -- coordinated by the caller
        record_failure(
            "the shape diagnostic failed at frame {0} (step {1}, t={2:.3e} "
            "s): {3}. The CSV stops here; every rank exits through the "
            "collective provider refusal.".format(frame, step, solver.time(),
                                                  exc))
        return None


def run(cfg):
    """Set up the model, integrate, and write the frames and the CSV.

    :param cfg: The validated configuration.
    """
    params = alouette.PoreMigration.sloth_parameters()
    params.temp_ref = cfg.temp_ref
    params.grad_temp = cfg.grad_temp
    params.thickness = cfg.eps
    params.evolve_potential = cfg.formulation == "potential"
    model = alouette.PoreMigration(params)
    grid = alouette.Grid(nx=cfg.nx, ny=cfg.ny, lx=cfg.lx, ly=cfg.ly)
    solver = alouette.Solver(grid, model, dt=cfg.dt)
    solver.set_substeps(cfg.substeps)
    describe(cfg)
    say("  C++ formulation: {0}; field 2 is {1}".format(
        cfg.formulation, "psi" if params.evolve_potential else "rho"))

    phi, temperature, rho = initial_state(model, cfg)
    solver.set_field(0, phi)
    solver.set_field(1, temperature)
    # Field 2 is the formulation's choice: the equilibrium concentration in the
    # density path, and psi_eq(T0) in the potential path. Both start the run on
    # the constrained equilibrium of the frozen profile (psi == psi_eq), so the
    # two paths begin from the same physical state.
    solver.set_field(2, model.psi_eq(temperature)
                     if params.evolve_potential else rho)

    out = alouette.OutputSeries(cfg.out, LABEL, solver)
    # The same eight physical arrays either way; which of rho and psi is a
    # field and which is derived is what the formulation exchanges.
    if params.evolve_potential:
        evolved = (("phi", 0), ("T", 1), ("psi", 2))
        derived = ("rho", "mu", "rho_eq", "chi", "M_psi")
    else:
        evolved, derived = FIELDS, DERIVED
    for name, index in evolved:
        out.add(name, index)
    for name in derived:
        if name != "M_psi":  # registered below through its own provider
            out.add_derived(name, model)

    # The refusal record: the M_psi provider raises it on rank 0, and
    # OutputSeries::write coordinates that refusal across every rank (the
    # m8.output_provider_throw mechanism). EVERY rank-0 diagnostic and CSV
    # failure goes through this record -- a rank-0 exception raised directly
    # would unwind rank 0 while its peers entered the next collective (the
    # ora-8 finding).
    guard = {"message": None}

    def record_failure(message):
        """Keep the FIRST rank-0 failure message (the earliest is the cause).

        :param message: The failure, with its frame/step and the cause.
        """
        if guard["message"] is None:
            guard["message"] = message

    def mobility(view):
        view[...] = model.derived_field("M_psi", solver)
        if guard["message"] is not None:
            raise RuntimeError(guard["message"])
        return True

    out.add_derived("M_psi", mobility)

    csv_path = Path(cfg.out) / CSV_NAME
    csv_handle = None
    csv_writer = None
    if _rank == 0:
        try:
            csv_handle = open(csv_path, "w", newline="", encoding="ascii")
            csv_writer = csv.writer(csv_handle)
            csv_writer.writerow(CSV_COLUMNS)
        except Exception as exc:  # noqa: BLE001 -- coordinated below
            if csv_handle is not None:
                try:
                    csv_handle.close()
                except Exception:  # noqa: BLE001 -- the open failure wins
                    pass
            csv_handle = None
            csv_writer = None
            record_failure(
                "cannot write the CSV at {0}: {1}. The run stops at the "
                "first collective write; every rank exits through the same "
                "coordinated refusal.".format(csv_path, exc))

    first_row = [None]
    last_row = [None]
    frames = [0]

    def snapshot(frame_index, step_index):
        """Diagnose, record, and write one frame (COLLECTIVE)."""
        time = solver.time()
        row = diagnose(solver, cfg, frame_index, step_index, record_failure)
        if _rank == 0 and row is not None and csv_writer is not None:
            try:
                csv_writer.writerow(format_row(row, frame_index, step_index,
                                               time))
                csv_handle.flush()
                if first_row[0] is None:
                    first_row[0] = row
                last_row[0] = row
                if not row["collar_ok"]:
                    record_failure(
                        "the single-pore collar broke at frame {0} (step {1}, "
                        "t={2:.3e} s): the thresholded pore is within R_c={3:g} "
                        "m of a periodic seam, so its moments include the "
                        "periodic image. Ordinary moments across the seam are "
                        "not reported past this row; lower --steps/--dt, "
                        "enlarge --lx/--ly, or shrink the axis.".format(
                            frame_index, step_index, time,
                            max(cfg.semi_axis_x, cfg.semi_axis_y)))
            except Exception as exc:  # noqa: BLE001 -- coordinated below
                record_failure(
                    "the CSV write failed at frame {0} (step {1}, t={2:.3e} "
                    "s): {3}. The run stops at the first collective write; "
                    "every rank exits through the same coordinated "
                    "refusal.".format(frame_index, step_index, time, exc))
        # Out of the rank-0 branch on purpose: write() is COLLECTIVE, and its
        # provider carries every recorded rank-0 failure to every rank.
        out.write(time)
        frames[0] += 1

    try:
        snapshot(0, 0)
        for step in range(cfg.steps):
            solver.step()
            if (step + 1) % cfg.cadence == 0 or (step + 1) == cfg.steps:
                snapshot(frames[0], step + 1)
    finally:
        if _rank == 0 and csv_handle is not None:
            try:
                csv_handle.close()
            except Exception as exc:  # noqa: BLE001 -- never mask the
                # coordinated refusal: if a failure is already recorded the
                # close error is dropped, otherwise it becomes the record.
                if guard["message"] is None:
                    record_failure(
                        "cannot close the CSV at {0}: {1}".format(csv_path, exc))

    # ---- the final report (rank 0; no collective here) --------------------
    if _rank == 0:
        say("  wrote {0} frames + {1}".format(out.frame_count(),
                                              out.collector_path()))
        say("  CSV: {0} ({1} snapshots, header + one row each)".format(
            csv_path, frames[0]))
        say("  shape: area {0:.6e} -> {1:.6e} m2, perimeter {2:.6e} -> "
            "{3:.6e} m".format(first_row[0]["area_m2"],
                               last_row[0]["area_m2"],
                               first_row[0]["perimeter_tv_m"],
                               last_row[0]["perimeter_tv_m"]))
        say("  semi-axes (x, y): ({0:.4e}, {1:.4e}) -> ({2:.4e}, {3:.4e}) m"
            .format(first_row[0]["semi_axis_x_m"],
                    first_row[0]["semi_axis_y_m"],
                    last_row[0]["semi_axis_x_m"],
                    last_row[0]["semi_axis_y_m"]))
        say("  note: the thresholded moments have pixel-scale resolution, and "
            "this SI window ({0:g} s) is a MACHINERY demonstration: it does "
            "not establish a shape-change rate, a production SI migration "
            "rate, or a visible deformation.".format(solver.time()))
        say("  open in ParaView:  paraview {0}".format(out.collector_path()))


def main(argv):
    """Parse, validate, run, and finalise (collective).

    :param argv: The command line (sys.argv[1:]).
    :return: The process exit status: 0 on success, 1 on a run error, 2 on
        bad usage or an invalid configuration.
    """
    global _rank
    try:
        cfg = parse_args(argv)
        validate_config(cfg)
    except SystemExit as exit_error:
        return int(exit_error.code) if exit_error.code is not None else 2
    except ValueError as exc:
        sys.stderr.write("pore_morphology.py: {0}\n".format(exc))
        return 2
    alouette.init()
    _rank = alouette.rank()
    error = None
    rc = 0
    try:
        run(cfg)
    except Exception as exc:  # noqa: BLE001 -- mirror the C++ catch-all
        error = str(exc)
        rc = 1
    # Outside the handler on purpose: the exception (and the traceback that
    # would keep its frame, and any live Solver/OutputSeries it held, alive)
    # is released when `exc` goes out of scope, so the strict finalize()
    # below sees no live object (the coupled_thermal.py precedent).
    if error is not None:
        sys.stderr.write("pore_morphology.py: {0}\n".format(error))
    alouette.finalize()
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
