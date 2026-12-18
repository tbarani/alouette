#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
r"""
\file voxel_pipeline.py
\brief The voxel-input Python checks: `voxel.python_binding` (the whole bound
       contract) and `voxel.python_rank_invariance_{1,2,4}` (the binding's
       slice proof: np=1 anchor + np>1 comparison).
\author Tommaso Barani

THE AUTHORITY is docs/DESIGN_VOXEL_INPUT.md. Section 2 is the byte-level
format spec (extracted from Merope's source at commit 6aaaa00), section 5 is
the C++ check table whose values the laminate pipeline re-uses, and section 10
is the amendment that puts the voxel path into the Python surface (D9-D12)
and pre-registers exactly the two checks this file implements:

  - `voxel.python_binding`: np=1, the shapes/dtypes of `ids`/`values`/
    `to_lambda`, the OWNED-COPY semantics (D10: mutating a returned array
    must not change the structure), the `PhaseMap` line-index semantics, every
    refusal through the binding, and the LAMINATE pipeline -> the SAME pinned
    series/parallel analytic values at the SAME 1e-8 margin as
    `m4.laminate_2d` and `voxel.thermal_cell`, with the NOISY-ITERATE
    discipline exercised FROM PYTHON (`cell.gradient(a)` is a live local-slab
    view; a clean start on the parallel load sits on eps = E and would pass
    vacuously -- test_m4_laminate_2d.cxx:29-33, 228-240).
  - `voxel.python_rank_invariance_{1,2,4}`: the m4 recipe -- PLAIN scheme
    (`use_anderson=False`), FIXED iteration count (`eta_tol=0`, max_iter=50,
    test_m4_rank_invariance.cxx:153-159), the FULL pipeline re-run per rank
    from the same structure -- and lambda* compared against the np=1 anchor
    at the m4 tolerance: |computed - anchor| <= 1e-12 * scale with
    `scale = max(1, max|anchor|)` (the m4 check's own well-posed form: the
    structural zeros are cancellation residues whose np-dependence is
    absolute, not a fraction of their own value). The fields stay untouched
    here; the MPI_SUM order is the one documented non-bit comparison. This
    check is the binding's SLICE PROOF (D9): a wrong rank/size slicing in the
    binding is invisible at np=1 and must break lambda* at np=2/4.

FIXTURE PROVENANCE. Every fixture is authored IN-SCRIPT, to the byte level of
design section 2 (a fixture IS the file, so it must be readable where it is
used):
  - header layout: VTKStream.cxx:13-21 (BINARY is hardwired by the writer),
    :15-19 (arbitrary title line), :55 (DIMENSIONS are NODE counts, voxels
    + 1), :56 (ORIGIN literally "ORIGIN  0. 0. 0." -- two spaces; the reader
    tokenizes, so the count is fidelity, not contract), :57 (SPACING at the
    default ostream precision), :66 (CELL_DATA = the VOXEL count);
  - dtype tokens: VTK_adapter.ixx:14-25 ("unsigned_short" / "float" /
    "double"); LOOKUP_TABLE required, any table name accepted
    (VTKRead.cxx:128-132);
  - the 2D z-rule: the 2D printer delegates to the 3D one with nz = 0
    (VTKStream.cxx:47-50), so a 2D file carries `DIMENSIONS nx+1 ny+1 1`
    (and the reader's voxel z is max(DIM_z - 1, 1) = 1, VTKRead.cxx:66-73);
  - payload order: file position p -> (x = p mod nx, y = (p/nx) mod ny,
    z = p/(nx*ny)), x-fastest C order (section 2.3, VTKStream.ixx:106-110) --
    exactly the (Nz, Ny, Nx) numpy convention, so no transpose;
  - BINARY payloads are BIG-ENDIAN (VTKStream.ixx:30-95) and start at the
    byte after the LOOKUP_TABLE line's newline (VTK_adapter.ixx:59-60); the
    payloads here are built with numpy dtype ">u2" / ">f8", so the authored
    bytes are host-endianness-independent;
  - Coeffs.txt: line i (0-based) = the coefficient of phase i
    (VTK_adapter.ixx:78-84). The authored coefficients are DISTINCT per line
    so an off-by-one line index changes the filled array;
  - the ids are NON-PALINDROMIC where a byte swap must be detectable: the
    small fixture carries 1, 2 and 3 (byte-swapped: 256, 512, 768), the
    laminate carries 1 and 2 with 0 absent (0 and 0x0101 are the ids a swap
    cannot see -- design note D6).

SPMD (design section 10, docs/DESIGN_M8_PYTHON.md section 4.6): every rank
runs the SAME flow. `solve()` is COLLECTIVE and is called unconditionally on
all ranks; only the printing, the fixture AUTHORING DIRECTORIES (one per rank,
`voxel_py/<mode>/np<np>_rank<r>/`, so no two processes race on a file) and the
rank-0 anchor JSON write are rank-checked. `read_structure`/`to_lambda` are
serial and replicated. No mpi4py: a rank that fails exits 1 at the end of
main() and mpirun propagates the job's non-zero status; every rank still calls
`finalize()` (it is collective), so no rank is torn down early.

THE ANCHOR JSON (written by the `anchor` mode on rank 0, read by `compare`):

    {
      "check": "voxel.python_rank_invariance", "version": 1, "np": 1,
      "recipe": {"scheme": "plain", "use_anderson": false, "max_iter": 50,
                 "eta_tol": 0.0, "noise_amplitude": 0.3,
                 "nx": 64, "ny": 64, "nz": 1, "lam1": 1.0,
                 "lam2": [10.0, 1000.0]},
      "tolerance": 1e-12,
      "cases": [{"lam2": 10.0, "load": "series", "load_axis": 0,
                 "iterations": 50,
                 "effective": [[...], [...], [...]]},   # row-major 3x3
                ... one entry per (lam2, load) in the order below ...]
    }

`compare` REFUSES an anchor whose recipe differs from its own constants, so a
future recipe change cannot silently compare unlike runs.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

import alouette

# ---------------------------------------------------------------------------
# Constants: the fixtures and the pre-registered margins (design section 10).
# ---------------------------------------------------------------------------

# The m4 laminate fixture values (test_m4_laminate_2d.cxx): 64x64, h = 1,
# 50/50 split at i = 32, kLam1 = 1 and lam2 in {10, 1000}.
NX = 64
NY = 64
NZ = 1
SPACING = 1.0
SPLIT = NX // 2
LAM1 = 1.0
LAM2_VALUES = (10.0, 1000.0)

# The m4.laminate_2d / voxel.thermal_cell pre-registered solve controls and
# the relative margin (design section 5: "same discrete answer, same solver").
CONTRACT_MAX_ITER = 2000
CONTRACT_ETA_TOL = 1e-10
LAMINATE_REL_TOL = 1e-8

# The m4.rank_invariance recipe (test_m4_rank_invariance.cxx:153-159): the
# PLAIN scheme with a FIXED iteration count and eta_tol = 0 disables early
# exit, so every np runs exactly max_iter iterations -- that is what makes
# the iterates comparable. lambda_ref stays None (the NaN midpoint default).
RANK_MAX_ITER = 50
RANK_ETA_TOL = 0.0
RANK_TOL = 1e-12

# Amplitude of the deterministic noisy initial condition (the m4 checks'
# value): large enough that a clean start cannot be mistaken for a converged
# solve. Written AFTER set_applied_gradient, which resets eps to E.
NOISE_AMPLITUDE = 0.3
TWO_PI = 6.283185307179586

# The small integral fixture: 6 x 5 x 4 voxels, ids 1..3 varying along every
# axis (design section 5 rule (a): a fixture invariant along an axis makes a
# wrong-offset read on that axis look right). The unmapped variant carries one
# id-7 voxel so the D2 refusal names an unambiguous id.
SMALL_NX = 6
SMALL_NY = 5
SMALL_NZ = 4
SMALL_DX = 0.5
SMALL_DY = 1.0
SMALL_DZ = 2.0
UNMAPPED_ID = 7
UNMAPPED_VOXEL = (1, 0, 0)  # (x, y, z): the second voxel in payload order

# The real-valued fixture: 5 x 4 x 3 voxels of double SCALARS whose payload
# IS the conductivity field (what Merope's apply_coefficients bakes).
REAL_NX = 5
REAL_NY = 4
REAL_NZ = 3
REAL_DX = 0.5
REAL_DY = 1.0
REAL_DZ = 2.0

# The np div-extent refusal probe: an 8 x 63 2D structure. 63 is odd, so
# np in {2, 4, 8} does not divide it (the check trio is 1, 2, 4 + the optional
# 8); np in {1, 3, 7, 9, 21, 63} does, and the check skips there.
ODD_NX = 8
ODD_NY = 63

# ---------------------------------------------------------------------------
# Verdict plumbing: print every check, count failures, exit non-zero.
# ---------------------------------------------------------------------------

_rank = 0
_np = 1
_checks = 0
_failures = []
_check_label = ""  # the check label for the summary; set by the mode


def say(message):
    """Print a line on rank 0 only (SPMD: one interpreter per rank).

    :param message: The line to print.
    """
    if _rank == 0:
        print(message, flush=True)


def _record(ok, label):
    """Count a check and remember its label on failure (all ranks).

    :param ok: The verdict for this check.
    :param label: One-line description, also the failure summary entry.
    :return: `ok`, coerced to bool.
    """
    global _checks
    _checks += 1
    if not ok:
        _failures.append(label)
    return bool(ok)


def check(ok, label, detail=None):
    """Print one `ok`/`FAIL` verdict line and record it.

    :param ok: The verdict for this check.
    :param label: One-line description of what was checked.
    :param detail: Extra text, printed indented, when the check fails.
    :return: `ok`, coerced to bool.
    """
    _record(ok, label)
    if ok:
        say("ok    " + label)
    elif _rank == 0:
        print("FAIL  " + label, flush=True)
        if detail:
            print("      " + str(detail), flush=True)
    else:
        print("FAIL  {0} (rank {1}){2}".format(
            label, _rank, ": " + str(detail) if detail else ""),
            file=sys.stderr, flush=True)
    return bool(ok)


def check_eq(label, computed, reference):
    """Exact comparison (ints, strings, tuples, exact doubles), printed.

    :param label: One-line description of what was checked.
    :param computed: The value the binding produced.
    :param reference: The value the fixture authored.
    :return: True on exact equality.
    """
    ok = computed == reference
    say("  {0}: computed={1!r} reference={2!r} {3}".format(
        label, computed, reference, "ok" if ok else "MISMATCH"))
    return _record(ok, label)


def check_rel(label, computed, reference, tol, scale=None):
    """Relative comparison, printed as computed vs reference vs rel.

    :param label: One-line description of what was checked.
    :param computed: The value the solve produced.
    :param reference: The pinned reference value.
    :param tol: The pre-registered relative bound.
    :param scale: Denominator for the relative error. Defaults to
        `max(|reference|, tiny)` (a pure relative comparison); the
        rank-invariance check passes the matrix's magnitude scale instead,
        because the structural zeros are not well-posed relatively.
    :return: True when rel <= tol.
    """
    if scale is None:
        scale = max(abs(reference), sys.float_info.min)
    rel = abs(computed - reference) / scale
    ok = rel <= tol
    say("  {0}: computed={1!r} reference={2!r} rel={3:.3e} {4}".format(
        label, computed, reference, rel, "ok" if ok else "FAIL"))
    return _record(ok, "{0} (rel={1:.3e} > {2:g})".format(label, rel, tol))


def normalized(message):
    """A message with every whitespace run removed, for shape assertions.

    :param message: The exception message.
    :return: The whitespace-free string.
    """
    return "".join(str(message).split())


def expect_raises(exc_type, fn, label, msg_all=(), normalize=False,
                  exc_types=None):
    """PASS when fn() raises `exc_type` whose message contains `msg_all`.

    The observed message is PRINTED either way: a refusal with the wrong
    reason is a different defect wearing the same crash, and the log must
    show the reader's own words (the house refusal rule).

    :param exc_type: The required exception class.
    :param fn: Zero-argument callable expected to raise.
    :param label: Check label for the verdict line.
    :param msg_all: Substrings the message must contain.
    :param normalize: Strip whitespace before the substring test (for
        tuple-shaped messages whose spacing is a formatting choice).
    :param exc_types: An explicit tuple of accepted classes for the spots
        the M8 mapping (docs/DESIGN_M8_PYTHON.md sec 4.5) leaves a choice
        (std::out_of_range -> IndexError, std::invalid_argument ->
        ValueError). Defaults to `exc_type`.
    :return: The exception on success, otherwise None.
    """
    accepted = exc_types if exc_types is not None else exc_type
    try:
        fn()
    except accepted as exc:
        text = normalized(exc) if normalize else str(exc)
        missing = [part for part in msg_all if part not in text]
        ok = not missing
        say("  {0}: raised {1}: {2} {3}".format(
            label, type(exc).__name__, exc, "ok" if ok else "FAIL"))
        _record(ok, label)
        return exc if ok else None
    except Exception as exc:  # a different exception type: report, do not mask
        say("  {0}: raised {1} instead: {2}".format(
            label, type(exc).__name__, exc))
        _record(False, label)
        return None
    say("  {0}: nothing was raised".format(label))
    _record(False, label)
    return None


def finish(check_label):
    """Print the check's summary and return this rank's exit code.

    :param check_label: The check's name for the summary line.
    :return: 0 when no check failed on this rank, 1 otherwise.
    """
    if _failures:
        if _rank == 0:
            print("FAIL: {0} -- {1} of {2} checks failed:".format(
                check_label, len(_failures), _checks), flush=True)
            for label in _failures:
                print("      - " + label, flush=True)
        else:
            print("FAIL: {0} -- {1} of {2} checks failed on rank {3}".format(
                check_label, len(_failures), _checks, _rank),
                file=sys.stderr, flush=True)
        return 1
    say("PASS: {0} -- {1} checks".format(check_label, _checks))
    return 0


# ---------------------------------------------------------------------------
# Byte-level fixture authoring (design section 2).
# ---------------------------------------------------------------------------


def vtk_header(title, nx, ny, nz, dx, dy, dz, scalar_name, dtype):
    """The header of a Merope/VTK-legacy structured-points file.

    nx/ny/nz are VOXEL counts. DIMENSIONS are NODE counts: voxels + 1 per
    axis, except the z entry of a single-plane structure, which is 1 because
    the 2D printer delegates with internal nz = 0 (design section 2.2); the
    reader's voxel z is then max(DIM_z - 1, 1) = 1. CELL_DATA is the voxel
    count. SPACING is written with repr(), which round-trips every authored
    value exactly (the writer's own 6-significant-digit precision is
    fidelity, not contract: the reader tokenizes and parses).

    :param title: The arbitrary title line.
    :param nx: Voxel count along x.
    :param ny: Voxel count along y.
    :param nz: Voxel count along z (1 for the 2D convention).
    :param dx: The x pitch.
    :param dy: The y pitch.
    :param dz: The z pitch.
    :param scalar_name: The SCALARS name (carried, never interpreted, D5).
    :param dtype: "unsigned_short" or "double" (the writer's set, 2.4).
    :return: The header text, ending with the newline before the payload.
    """
    z_nodes = 1 if nz == 1 else nz + 1
    return (
        "# vtk DataFile Version 4.0\n"
        "{0}\n"
        "BINARY\n"
        "DATASET STRUCTURED_POINTS\n"
        "DIMENSIONS {1} {2} {3}\n"
        "ORIGIN  0. 0. 0.\n"
        "SPACING {4!r} {5!r} {6!r}\n"
        "CELL_DATA {7}\n"
        "SCALARS {8} {9}\n"
        "LOOKUP_TABLE default\n").format(
            title, nx + 1, ny + 1, z_nodes, float(dx), float(dy), float(dz),
            nx * ny * nz, scalar_name, dtype)


def structure_bytes(title, payload, nx, ny, nz, dx, dy, dz, scalar_name,
                    dtype, big_endian_dtype):
    """Author `<header><payload>` as a big-endian BINARY VTK-legacy file.

    :param title: The title line.
    :param payload: The (nz, ny, nx) array in x-fastest C order.
    :param nx: Voxel count along x.
    :param ny: Voxel count along y.
    :param nz: Voxel count along z.
    :param dx: The x pitch.
    :param dy: The y pitch.
    :param dz: The z pitch.
    :param scalar_name: The SCALARS name.
    :param dtype: The SCALARS dtype token.
    :param big_endian_dtype: ">u2" (unsigned_short) or ">f8" (double).
    :return: The complete file bytes.
    """
    header = vtk_header(title, nx, ny, nz, dx, dy, dz, scalar_name, dtype)
    body = np.ascontiguousarray(payload, dtype=big_endian_dtype).tobytes()
    return header.encode("ascii") + body


def write_fixture(path, data):
    """Write fixture bytes, creating the parent directory.

    :param path: The file to write.
    :param data: The complete file bytes.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def write_coeffs(path, lambdas):
    """Write a Merope Coeffs.txt: line i (0-based) = phase i (2.6).

    :param path: The file to write.
    :param lambdas: The coefficient of phase 0, phase 1, ... in order.
    """
    lines = "".join(repr(float(v)) + "\n" for v in lambdas)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(lines, encoding="ascii")


def laminate_ids():
    """The 64 x 64 2D laminate as ids: 1 for i < 32, 2 for i >= 32.

    Both ids are non-palindromic (a byte swap maps 1 -> 256 and 2 -> 512), so
    a swapped payload cannot read as this pattern. The value per id comes
    from Coeffs.txt (ids are opaque, design 2.7), which is what lets ONE file
    serve both contracts.

    :return: A (1, 64, 64) uint16 array in x-fastest C order.
    """
    ids = np.ones((NZ, NY, NX), dtype=np.uint16)
    ids[0, :, SPLIT:] = 2
    return ids


def small_ids(unmapped=False):
    """The 6 x 5 x 4 small fixture: ids 1..3 varying along every axis.

    id = 1 + ((x + 2y + 5z) mod 3); all three ids are non-palindromic. With
    `unmapped`, the voxel (1, 0, 0) -- the SECOND in payload order -- carries
    id 7 instead, so the D2 refusal names exactly one id.

    :param unmapped: Add the single id-7 voxel.
    :return: A (4, 5, 6) uint16 array.
    """
    z, y, x = np.meshgrid(np.arange(SMALL_NZ), np.arange(SMALL_NY),
                          np.arange(SMALL_NX), indexing="ij")
    ids = (1 + (x + 2 * y + 5 * z) % 3).astype(np.uint16)
    if unmapped:
        x0, y0, z0 = UNMAPPED_VOXEL
        ids[z0, y0, x0] = UNMAPPED_ID
    return ids


def real_values():
    """The 5 x 4 x 3 real fixture: v = 1 + x + 2y + 4z (exact in float64).

    Varies along every axis and is positive, so it is a valid conductivity
    field and a bit-preserving round trip is checkable with exact equality.

    :return: A (3, 4, 5) float64 array.
    """
    z, y, x = np.meshgrid(np.arange(REAL_NZ), np.arange(REAL_NY),
                          np.arange(REAL_NX), indexing="ij")
    return (1 + x + 2 * y + 4 * z).astype(np.float64)


def author_contract_fixtures(directory):
    """Author every fixture the contract check reads, under `directory`.

    :param directory: This rank's fixture directory.
    :return: A dict of paths: laminate, small, unmapped, real, and the
        Coeffs.txt files.
    """
    paths = {}
    paths["laminate"] = directory / "laminate_2d.vtk"
    write_fixture(paths["laminate"], structure_bytes(
        "alouette voxel.python_binding: 50/50 two-layer laminate",
        laminate_ids(), NX, NY, NZ, SPACING, SPACING, SPACING, "MaterialId",
        "unsigned_short", ">u2"))
    paths["small"] = directory / "small_3d.vtk"
    write_fixture(paths["small"], structure_bytes(
        "alouette voxel.python_binding: ids varying along all axes",
        small_ids(), SMALL_NX, SMALL_NY, SMALL_NZ, SMALL_DX, SMALL_DY,
        SMALL_DZ, "MaterialId", "unsigned_short", ">u2"))
    paths["unmapped"] = directory / "small_unmapped.vtk"
    write_fixture(paths["unmapped"], structure_bytes(
        "alouette voxel.python_binding: one unmapped id",
        small_ids(unmapped=True), SMALL_NX, SMALL_NY, SMALL_NZ, SMALL_DX,
        SMALL_DY, SMALL_DZ, "MaterialId", "unsigned_short", ">u2"))
    paths["real"] = directory / "real_baked.vtk"
    write_fixture(paths["real"], structure_bytes(
        "alouette voxel.python_binding: baked coefficients (Pure(real))",
        real_values(), REAL_NX, REAL_NY, REAL_NZ, REAL_DX, REAL_DY, REAL_DZ,
        "Lambda", "double", ">f8"))
    paths["coeffs"] = {}
    for lam2 in LAM2_VALUES:
        name = "laminate_coeffs_x{0:g}.txt".format(lam2)
        paths["coeffs"][lam2] = directory / name
        write_coeffs(paths["coeffs"][lam2], (11.0, LAM1, lam2))
    paths["small_coeffs"] = directory / "small_coeffs.txt"
    write_coeffs(paths["small_coeffs"], (50.0, 1.0, 10.0, 0.5))
    paths["partial_coeffs"] = directory / "small_coeffs_partial.txt"
    write_coeffs(paths["partial_coeffs"], (50.0, 1.0, 10.0))
    return paths


def author_rank_fixtures(directory):
    """Author the laminate + Coeffs.txt pair the rank-invariance modes use.

    :param directory: This rank's fixture directory.
    :return: (structure path, {lam2: coeffs path}).
    """
    structure = directory / "laminate_2d.vtk"
    write_fixture(structure, structure_bytes(
        "alouette voxel.python_rank_invariance: 50/50 two-layer laminate",
        laminate_ids(), NX, NY, NZ, SPACING, SPACING, SPACING, "MaterialId",
        "unsigned_short", ">u2"))
    coeffs = {}
    for lam2 in LAM2_VALUES:
        coeffs[lam2] = directory / "laminate_coeffs_x{0:g}.txt".format(lam2)
        write_coeffs(coeffs[lam2], (11.0, LAM1, lam2))
    return structure, coeffs


# ---------------------------------------------------------------------------
# The pipeline: noise, solve, references.
# ---------------------------------------------------------------------------


def fixture_dir(mode):
    """This rank's fixture directory under CWD (ctest CWD = build/tests).

    Both the rank AND np are in the path. The rank is what keeps the fixture
    AUTHORING race-free under mpirun (every process writes only its own
    directory); the np is for the case where two ctest entries (np=2, np=4)
    are launched concurrently by a `ctest -j` that did not honour the `mpi`
    label -- the bytes are identical either way, but a concurrent re-write
    could truncate a file another process is reading.

    :param mode: The mode name (a directory component).
    :return: The created Path.
    """
    directory = (Path("voxel_py") / mode
                 / "np{0}_rank{1}".format(_np, _rank))
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def local_y0(ny_global):
    """This rank's first owned global row under the house 2D split.

    The single-axis convention the m4 checks pin: a 2D structure splits y into
    `np` equal contiguous blocks, so rank r owns rows [r*ny_local,
    (r+1)*ny_local). The binding's own slice must agree, and the np>1
    comparison is what proves it (D9).

    :param ny_global: The global y extent.
    :return: The global index of this rank's first row.
    """
    return _rank * (ny_global // _np)


def perturbation(shape, nx, ny_global, y0):
    """The m4 checks' deterministic noisy iterate, on a LOCAL slab.

    A * sin(2 pi i / Nx) * cos(2 pi (y0 + j) / Ny) with A = NOISE_AMPLITUDE,
    computed in GLOBAL index space (the row of the function at any np is the
    same function of the global cell). Zero mean and periodic, so it moves
    the iterate off eps = E without disturbing the k = 0 bookkeeping.

    :param shape: The local view's shape (nz, ny_local, nx).
    :param nx: The global x extent (Nx of the fixture).
    :param ny_global: The global y extent.
    :param y0: The global index of the slab's first row.
    :return: A float64 array of `shape`.
    """
    i = np.arange(shape[2])
    j = np.arange(shape[1]) + y0
    slab = (NOISE_AMPLITUDE
            * np.sin(TWO_PI * i / nx)[None, None, :]
            * np.cos(TWO_PI * j / ny_global)[None, :, None])
    return np.ascontiguousarray(np.broadcast_to(slab, shape))


def perturb_and_verify(cell, load_axis, d, nx, ny_global, y0, label):
    """Write the noise through the LIVE views and prove the write landed.

    The proof is the D10 mechanism: `gradient(a)` must be a live local-slab
    view, so a fresh `gradient(a)` after the in-place write must read back
    the written values exactly (a view that secretly copied would leave the
    solver state at eps = E and fail here, and the solve would then start
    clean -- the vacuous-start pathology).

    :param cell: The ThermalCell (constructed, load applied).
    :param load_axis: The applied unit load's axis (eps = E before noise).
    :param d: The cell's dimensionality (2 for these Nz = 1 fixtures).
    :param nx: The global x extent.
    :param ny_global: The global y extent.
    :param y0: This rank's first owned row.
    :param label: The case label for verdict lines.
    :return: True when every axis' view round-tripped the write exactly.
    """
    ok = True
    for a in range(d):
        view = cell.gradient(a)
        shape = view.shape
        expected_shape = (NZ, ny_global // _np, nx)
        ok &= check(shape == expected_shape,
                    "{0}: gradient({1}) is the local slab {2}".format(
                        label, a, expected_shape),
                    "shape {0} (np={1})".format(shape, _np))
        noise = perturbation(shape, nx, ny_global, y0)
        view[...] += noise
        readback = cell.gradient(a)
        expected = np.full(shape, 1.0 if a == load_axis else 0.0) + noise
        ok &= check(np.array_equal(readback, expected),
                    "{0}: the write through gradient({1}) is visible to a "
                    "fresh view (live, not a copy)".format(label, a),
                    "max|readback - (E + noise)| = {0!r}".format(
                        float(np.max(np.abs(readback - expected)))))
    return ok


def load_noise_solve(cell, axis, d, nx, ny_global, y0, max_iter, eta_tol,
                     label, expect_converged):
    """set_applied_gradient -> noise -> solve, with the check's controls.

    :param cell: The ThermalCell.
    :param axis: The load axis (0 = series, 1 = parallel).
    :param d: The cell's dimensionality.
    :param nx: The global x extent.
    :param ny_global: The global y extent.
    :param y0: This rank's first owned row.
    :param max_iter: The pre-registered iteration budget.
    :param eta_tol: The pre-registered monitor tolerance.
    :param label: The case label.
    :param expect_converged: True in the contract mode (check the solve's
        return); False in the rank-invariance modes (the plain fixed schedule
        is expected NOT to converge early, and the iteration count is the
        check instead).
    :return: True when this leg's own checks passed.
    """
    cell.set_applied_gradient(axis)
    ok = perturb_and_verify(cell, axis, d, nx, ny_global, y0, label)
    # Keywords, the design note's own calling form (section 10).
    converged = bool(cell.solve(max_iter=max_iter, eta_tol=eta_tol))
    say("  {0}: iterations={1} residual={2:.6e} converged={3}".format(
        label, cell.iterations(), cell.residual(), converged))
    if expect_converged:
        ok &= check(converged, label + ": solve() must converge from the "
                                   "noisy iterate")
        ok &= check(cell.iterations() >= 1,
                    label + ": the noisy start must force at least one "
                            "iteration")
    else:
        ok &= check(cell.iterations() == max_iter,
                    label + ": the plain fixed schedule must run the full "
                            "budget",
                    "iterations() = {0}, expected {1}".format(
                        cell.iterations(), max_iter))
    return ok


def effective_matrix(cell):
    """The 3x3 effective-conductivity storage, queried entry by entry.

    The binding exposes `effective(i, j)`; the full matrix is read so a
    rank-invariance comparison also covers the structural zeros, where a
    slicing bug's residue shows.

    :param cell: The solved ThermalCell.
    :return: Nested 3x3 lists (row i, column j).
    """
    return [[float(cell.effective(i, j)) for j in range(3)] for i in range(3)]


def matrix_scale(cases):
    """The m4 magnitude scale: max(1, max|reference|) over every entry.

    :param cases: The anchor's `cases` list.
    :return: The scale the rank-invariance tolerance is measured against.
    """
    scale = 1.0
    for case in cases:
        for row in case["effective"]:
            for value in row:
                scale = max(scale, abs(float(value)))
    return scale


# ---------------------------------------------------------------------------
# Mode `contract`: the whole bound contract at np = 1.
# ---------------------------------------------------------------------------


def run_contract():
    """The `voxel.python_binding` check body (sets the summary label)."""
    global _check_label
    _check_label = "voxel.python_binding"
    say("voxel.python_binding: the bound voxel contract (np={0})".format(_np))
    if NY % _np != 0:
        # The check is wired np=1 (and supports np=2/4); an np that does not
        # divide the fixture's y extent cannot construct the cell at all.
        check(False, "np={0} must divide the 64x64 fixture's y extent".format(
            _np))
        return
    directory = fixture_dir("contract")
    paths = author_contract_fixtures(directory)
    say("  authored fixtures under {0}".format(directory))

    # ---- 1. read_structure: the 2D laminate -------------------------------
    s = alouette.read_structure(str(paths["laminate"]))
    check_eq("laminate voxel dims (nx, ny, nz)",
             (s.nx, s.ny, s.nz), (NX, NY, NZ))
    check_eq("laminate SPACING (dx, dy, dz) parses exactly",
             (s.dx, s.dy, s.dz), (SPACING, SPACING, 1.0))
    check_eq("laminate scalar_name is carried (D5)", s.scalar_name,
             "MaterialId")
    check(s.integral is True, "laminate unsigned_short SCALARS -> integral")
    authored = laminate_ids()
    ids = s.ids
    check(ids.shape == (NZ, NY, NX) and ids.dtype == np.dtype(np.uint16)
          and ids.flags["C_CONTIGUOUS"],
          "ids is a C-contiguous (Nz, Ny, Nx) uint16 array",
          "shape {0}, dtype {1}".format(ids.shape, ids.dtype))
    check(np.array_equal(ids, authored),
          "the full id array equals the authored laminate (x-fastest order)")
    check(int((ids == 1).sum()) == NX * NY // 2
          and int((ids == 2).sum()) == NX * NY // 2,
          "the laminate histogram is 2048/2048",
          "id1={0}, id2={1}".format(int((ids == 1).sum()),
                                    int((ids == 2).sum())))

    # ---- 2. read_structure: the 3D fixture (axis order + byte swap) -------
    s3 = alouette.read_structure(str(paths["small"]))
    check_eq("small voxel dims (nx, ny, nz)", (s3.nx, s3.ny, s3.nz),
             (SMALL_NX, SMALL_NY, SMALL_NZ))
    check_eq("small SPACING parses exactly", (s3.dx, s3.dy, s3.dz),
             (SMALL_DX, SMALL_DY, SMALL_DZ))
    small = small_ids()
    check(s3.ids.shape == (SMALL_NZ, SMALL_NY, SMALL_NX)
          and s3.ids.dtype == np.dtype(np.uint16),
          "small ids is a (Nz, Ny, Nx) uint16 array -- the axis order proof",
          "shape {0}".format(s3.ids.shape))
    check(np.array_equal(s3.ids, small),
          "the full 3D id array equals the authored pattern (all axes vary; "
          "non-palindromic ids)")

    # ---- 3. PhaseMap: from_coeffs line-index semantics --------------------
    pm = alouette.PhaseMap.from_coeffs(str(paths["small_coeffs"]))
    check_eq("from_coeffs defines one phase per line", len(pm), 4)
    check_eq("line 0 -> phase 0 (at(0))", pm.at(0), 50.0)
    check_eq("line 1 -> phase 1 (at(1))", pm.at(1), 1.0)
    check_eq("line 2 -> phase 2 (at(2))", pm.at(2), 10.0)
    check_eq("line 3 -> phase 3 (at(3))", pm.at(3), 0.5)
    check(pm.covers(3) is True and pm.covers(7) is False,
          "covers() reports exactly the mapped ids")

    # ---- 4. to_lambda: integral through the map ---------------------------
    lam = s3.to_lambda(pm)
    check(lam.shape == (SMALL_NZ, SMALL_NY, SMALL_NX)
          and lam.dtype == np.dtype(np.float64)
          and lam.flags["C_CONTIGUOUS"],
          "to_lambda() on the small structure is a C-contiguous "
          "(Nz, Ny, Nx) float64 array",
          "shape {0}, dtype {1}".format(lam.shape, lam.dtype))
    expected = np.where(small == 1, 1.0, np.where(small == 2, 10.0, 0.5))
    check(np.array_equal(lam, expected),
          "to_lambda() places each phase's value on every voxel of that id",
          "differing voxels: {0}".format(
              int((lam != expected).sum())))
    check(float(lam.max()) == 10.0 and float(lam.min()) == 0.5,
          "no line-0 value (50.0) leaks onto the grid: max=10.0, min=0.5",
          "max={0!r}, min={1!r}".format(float(lam.max()), float(lam.min())))

    # ---- 5. the unmapped id refuses THROUGH to_lambda (D2) ----------------
    # Design section 10's inline API comment says "unmapped id -> ValueError";
    # the reader throws std::out_of_range, whose M8 mapping (docs/
    # DESIGN_M8_PYTHON.md sec 4.5) is IndexError, and the landed binding says
    # IndexError in its own docstring. The SUBSTANCE checked here is the refusal
    # itself naming the id -- never a silent default -- so both classes are
    # accepted; the class is the M8 mapping's business, and section 10's
    # parenthetical is the text to reconcile (reported, not checked).
    pm_partial = alouette.PhaseMap.from_coeffs(str(paths["partial_coeffs"]))
    s_unmapped = alouette.read_structure(str(paths["unmapped"]))
    expect_raises(ValueError,
                  lambda: s_unmapped.to_lambda(pm_partial),
                  "to_lambda refuses the unmapped id 7, naming it",
                  msg_all=("7",), exc_types=(ValueError, IndexError))
    expect_raises(ValueError, lambda: pm_partial.at(7),
                  "PhaseMap.at(7) refuses an unmapped id",
                  msg_all=("7",), exc_types=(ValueError, IndexError))
    pm_partial.define(3, 15.0)
    check_eq("define(3, 15.0) grows the map", len(pm_partial), 4)
    check_eq("at(3) after define", pm_partial.at(3), 15.0)
    completed = s3.to_lambda(pm_partial)
    expected_completed = np.where(small == 1, 1.0,
                                  np.where(small == 2, 10.0, 15.0))
    check(np.array_equal(completed, expected_completed),
          "the define()-completed map fills the structure correctly")

    # ---- 6. the real-valued structure (D4/D5: dtype selects the path) -----
    s_real = alouette.read_structure(str(paths["real"]))
    check_eq("real voxel dims (nx, ny, nz)", (s_real.nx, s_real.ny, s_real.nz),
             (REAL_NX, REAL_NY, REAL_NZ))
    check_eq("real SPACING parses exactly", (s_real.dx, s_real.dy,
                                             s_real.dz),
             (REAL_DX, REAL_DY, REAL_DZ))
    check_eq("real scalar_name is carried, never interpreted (D5)",
             s_real.scalar_name, "Lambda")
    check(s_real.integral is False,
          "double SCALARS -> not integral (the dtype, not the name)")
    values = s_real.values
    check(values.shape == (REAL_NZ, REAL_NY, REAL_NX)
          and values.dtype == np.dtype(np.float64),
          "values is a (Nz, Ny, Nx) float64 array",
          "shape {0}, dtype {1}".format(values.shape, values.dtype))
    check(np.array_equal(values, real_values()),
          "the full real payload is bit-preserving (double SCALARS)")
    lam_real = s_real.to_lambda()
    check(lam_real.shape == (REAL_NZ, REAL_NY, REAL_NX)
          and lam_real.dtype == np.dtype(np.float64),
          "to_lambda() on a real structure is a (Nz, Ny, Nx) float64 array")
    check(np.array_equal(lam_real, real_values()),
          "to_lambda() (map-free) fills 1:1")

    # ---- 7. the integral-without-map and real-with-map refusals -----------
    expect_raises(ValueError, lambda: s.to_lambda(),
                  "to_lambda() on an integral structure is refused")
    expect_raises(ValueError, lambda: s_real.to_lambda(pm),
                  "to_lambda(pm) on a real-valued structure is refused")

    # ---- 8. OWNED-COPY semantics (D10) ------------------------------------
    # Mutate every array the binding handed out; the STRUCTURE must be
    # unchanged, which a later to_lambda() re-reads. A view would poison the
    # structure here and the re-read would differ.
    before_ids_lam = s3.to_lambda(pm)
    ids_copy = s3.ids
    ids_copy[...] = 30000
    check(np.array_equal(s3.to_lambda(pm), before_ids_lam),
          "mutating the returned ids array leaves the structure unchanged")
    check(np.array_equal(s3.ids, small),
          "a fresh ids read still yields the authored payload")
    before_real_lam = s_real.to_lambda()
    values_copy = s_real.values
    values_copy[...] = -1.0
    check(np.array_equal(s_real.to_lambda(), before_real_lam),
          "mutating the returned values array leaves the structure unchanged")
    check(np.array_equal(s_real.values, real_values()),
          "a fresh values read still yields the authored payload")
    owned = s3.to_lambda(pm)
    owned[...] = -5.0
    check(np.array_equal(s3.to_lambda(pm), before_ids_lam),
          "mutating a previous to_lambda() output does not change the "
          "structure")

    # ---- 9. ThermalCell refusals ------------------------------------------
    grid = alouette.Grid(nx=NX, ny=NY, lx=float(NX), ly=float(NY))
    pm_lam = alouette.PhaseMap.from_coeffs(
        str(paths["coeffs"][LAM2_VALUES[0]]))
    lam_lam = s.to_lambda(pm_lam)
    expect_raises(ValueError,
                  lambda: alouette.ThermalCell(grid, lam_lam, kind="bogus"),
                  "kind='bogus' is refused, listing the accepted values",
                  msg_all=("willot_fd", "classical"))
    expect_raises(ValueError,
                  lambda: alouette.ThermalCell(grid, lam_lam,
                                               face_rule="bogus"),
                  "face_rule='bogus' is refused, listing the accepted values",
                  msg_all=("harmonic", "arithmetic"))
    wrong = np.zeros((NZ, NY, NX // 2), dtype=np.float64)
    expect_raises(ValueError,
                  lambda: alouette.ThermalCell(grid, wrong),
                  "a global array of the wrong shape is refused, naming both "
                  "shapes",
                  msg_all=("(1,64,32)", "(1,64,64)"), normalize=True)

    # A05 (the 2026-11-09 audit): a non-physical voxel conductivity is
    # refused at construction, also when an explicit positive lambda_ref
    # would have hidden it from the midpoint test. The C++ scan is rank-local
    # and coordinated, so the binding sees one ValueError naming the first
    # bad voxel of the first failing rank. At np=1 the global (0,0,0) voxel
    # is local (0,0,0).
    negative = np.full((NZ, NY, NX), -2.0, dtype=np.float64)
    expect_raises(ValueError,
                  lambda: alouette.ThermalCell(grid, negative,
                                               lambda_ref=2.0),
                  "a uniform lambda = -2 is refused even with lambda_ref=2",
                  msg_all=("lambda_voxels(0, 0, 0)",
                           "not positive and finite"))
    zero_lam = np.zeros((NZ, NY, NX), dtype=np.float64)
    expect_raises(ValueError,
                  lambda: alouette.ThermalCell(grid, zero_lam,
                                               lambda_ref=2.0),
                  "a uniform lambda = 0 is refused",
                  msg_all=("lambda_voxels(0, 0, 0)",
                           "not positive and finite"))
    nan_lam = np.full((NZ, NY, NX), 2.0, dtype=np.float64)
    nan_lam[0, 0, 0] = np.nan
    expect_raises(ValueError,
                  lambda: alouette.ThermalCell(grid, nan_lam,
                                               lambda_ref=2.0),
                  "a single NaN lambda voxel is refused",
                  msg_all=("lambda_voxels(0, 0, 0)",
                           "not positive and finite"))
    check_np_extent_refusal()

    # ---- 10. the laminate pipeline: both directions, both contrasts -------
    # nz = 1 -> d = 2 (the bound surface of design section 10 does not list
    # cell.d(); the fixture's own dimensionality stands in).
    d = 2
    y0 = local_y0(NY)
    for lam2 in LAM2_VALUES:
        pm = alouette.PhaseMap.from_coeffs(str(paths["coeffs"][lam2]))
        lam = s.to_lambda(pm)
        check(np.array_equal(
                  lam, np.where(authored == 1, LAM1, lam2)),
              "to_lambda (lam2={0:g}) places the full laminate".format(lam2))
        ref_series = 2.0 * LAM1 * lam2 / (LAM1 + lam2)
        ref_parallel = 0.5 * (LAM1 + lam2)
        cell = alouette.ThermalCell(
            grid, lam, kind="willot_fd", face_rule="harmonic",
            lambda_ref=None, use_anderson=True)
        # A bad axis is an INDEX-shaped refusal: IndexError, the M8
        # set_field field-index precedent (P1's binding follows it; the
        # value-shaped refusals -- enums, shapes -- are ValueError).
        expect_raises(IndexError, lambda: cell.set_applied_gradient(3),
                      "set_applied_gradient(3) is refused (axis out of "
                      "range)")
        for name, axis in (("series", 0), ("parallel", 1)):
            label = "lam2={0:g} {1}".format(lam2, name)
            load_noise_solve(cell, axis, d, NX, NY, y0, CONTRACT_MAX_ITER,
                             CONTRACT_ETA_TOL, label, expect_converged=True)
            reference = ref_series if axis == 0 else ref_parallel
            check_rel(label + " lambda*[{0}][{0}]".format(axis),
                      float(cell.effective(axis, axis)), reference,
                      LAMINATE_REL_TOL)
    # Verify set_gradient honours non-contiguous / Fortran-order arrays rather
    # than memcpying raw unstrided bytes.
    local_shape = (NZ, NY // _np, NX)
    c_ref = np.arange(int(np.prod(local_shape)),
                      dtype=np.float64).reshape(local_shape)
    f_arr = np.asfortranarray(c_ref)
    check(not f_arr.flags["C_CONTIGUOUS"] and f_arr.flags["F_CONTIGUOUS"],
          "set_gradient Fortran-order probe is F-contiguous, not C-contiguous")
    cell.set_gradient(0, f_arr)
    check(np.array_equal(cell.gradient_snapshot(0), f_arr),
          "set_gradient copies Fortran-order array values accurately")
    nc_base = np.zeros((NZ, NY // _np, NX + 1), dtype=np.float64)
    nc_arr = nc_base[:, :, :NX]
    nc_arr[...] = c_ref + 0.5
    check(not nc_arr.flags["C_CONTIGUOUS"] and not nc_arr.flags["F_CONTIGUOUS"],
          "set_gradient strided probe is non-contiguous")
    cell.set_gradient(1, nc_arr)
    check(np.array_equal(cell.gradient_snapshot(1), nc_arr),
          "set_gradient copies strided non-contiguous array values accurately")
    # The summary (finish) runs in main, AFTER the final collective
    # finalize(), so its verdict covers every check including that one.


def check_np_extent_refusal():
    """The np-does-not-divide-the-split-extent refusal (D9).

    Under mpirun the binding must refuse np that does not divide the split
    extent LOUDLY, before construction, rather than filling the wrong rows
    (the m4 checks' own refusal). At np=1 every extent divides: the check is
    skipped and said so -- never silently weakened.
    """
    if ODD_NY % _np == 0:
        say("  skip: np={0} divides the probe's y extent {1}; the np-must-"
            "divide refusal needs an mpirun with np not dividing it".format(
                _np, ODD_NY))
        return
    grid = alouette.Grid(nx=ODD_NX, ny=ODD_NY, lx=float(ODD_NX),
                         ly=float(ODD_NY))
    lam = np.ones((NZ, ODD_NY, ODD_NX), dtype=np.float64)
    expect_raises(ValueError, lambda: alouette.ThermalCell(grid, lam),
                  "np={0} not dividing the split extent {1} is refused "
                  "loudly".format(_np, ODD_NY),
                  msg_all=(str(_np), str(ODD_NY), "divide"))


# ---------------------------------------------------------------------------
# Modes `anchor` / `compare`: the rank-invariance trio (the m4 recipe).
# ---------------------------------------------------------------------------


def recipe_dict():
    """The rank-invariance recipe, as stored in (and checked against) the JSON.

    :return: The recipe dict.
    """
    return {
        "scheme": "plain",
        "use_anderson": False,
        "max_iter": RANK_MAX_ITER,
        "eta_tol": RANK_ETA_TOL,
        "noise_amplitude": NOISE_AMPLITUDE,
        "nx": NX,
        "ny": NY,
        "nz": NZ,
        "lam1": LAM1,
        "lam2": list(LAM2_VALUES),
    }


def run_rank_pipeline():
    """The full per-rank pipeline: author, read, to_lambda, solve (all ranks).

    Every rank authors its own fixture copy (no file races), reads it,
    builds the global lambda array through the map -- the SAME global array
    on every rank, which the ThermalCell constructor slices internally (the
    set_field precedent, D9) -- and runs the four solves (2 contrasts x 2
    loads) with the plain scheme and the fixed iteration count.

    :return: (cases, scale) where `cases` is a list of dicts in the order
        (`lam2`, "series"), (`lam2`, "parallel") for each contrast, and every
        rank's cases are the same values.
    """
    d = 2
    y0 = local_y0(NY)
    directory = fixture_dir("rank_invariance")
    structure_path, coeffs_paths = author_rank_fixtures(directory)
    s = alouette.read_structure(str(structure_path))
    grid = alouette.Grid(nx=s.nx, ny=s.ny, lx=float(s.nx) * s.dx,
                         ly=float(s.ny) * s.dy)
    cases = []
    for lam2 in LAM2_VALUES:
        pm = alouette.PhaseMap.from_coeffs(str(coeffs_paths[lam2]))
        lam = s.to_lambda(pm)
        cell = alouette.ThermalCell(
            grid, lam, kind="willot_fd", face_rule="harmonic",
            lambda_ref=None, use_anderson=False)
        for name, axis in (("series", 0), ("parallel", 1)):
            label = "rank_invariance lam2={0:g} {1}".format(lam2, name)
            load_noise_solve(cell, axis, d, NX, NY, y0, RANK_MAX_ITER,
                             RANK_ETA_TOL, label, expect_converged=False)
            cases.append({
                "lam2": lam2,
                "load": name,
                "load_axis": axis,
                "iterations": int(cell.iterations()),
                "effective": effective_matrix(cell),
            })
    return cases


def run_anchor(json_path):
    """The np=1 anchor: run the pipeline, write the lambda* JSON.

    :param json_path: Where rank 0 writes the anchor JSON.
    """
    global _check_label
    _check_label = "voxel.python_rank_invariance (anchor, np=1)"
    say("voxel.python_rank_invariance --anchor (np={0})".format(_np))
    if _np != 1:
        check(False, "--anchor must run at np=1 (it is the anchor)")
        return
    cases = run_rank_pipeline()
    payload = {
        "check": "voxel.python_rank_invariance",
        "version": 1,
        "np": _np,
        "recipe": recipe_dict(),
        "tolerance": RANK_TOL,
        "cases": cases,
    }
    if _rank == 0:
        path = Path(json_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                        encoding="ascii")
        say("  wrote {0} ({1} cases, scale={2!r})".format(
            path, len(cases), matrix_scale(cases)))
        for case in cases:
            say("    lam2={0:g} {1}: lambda*[{2}][{2}]={3!r}".format(
                case["lam2"], case["load"], case["load_axis"],
                case["effective"][case["load_axis"]][case["load_axis"]]))


def run_compare(json_path):
    """The np>1 comparison: reload the anchor, re-run, compare lambda*.

    :param json_path: The anchor JSON written by the np=1 setup entry.
    """
    global _check_label
    _check_label = "voxel.python_rank_invariance (np={0})".format(_np)
    say("voxel.python_rank_invariance (np={0}): the binding's slice "
        "proof".format(_np))
    path = Path(json_path)
    if not path.is_file():
        check(False, "the anchor JSON exists at {0}".format(path),
              "the np=1 FIXTURES_SETUP entry (`anchor`) must run first, with "
              "CWD = build/tests")
        return
    anchor = json.loads(path.read_text(encoding="ascii"))
    recipe_ok = True
    for key, value in recipe_dict().items():
        stored = anchor.get("recipe", {}).get(key)
        recipe_ok &= check_eq("anchor recipe[{0}]".format(key), stored, value)
    cases = run_rank_pipeline()
    if not recipe_ok or len(anchor.get("cases", [])) != len(cases):
        check(False, "the anchor matches this run's recipe and case count",
              "anchor cases: {0}, this run: {1}".format(
                  len(anchor.get("cases", [])), len(cases)))
        return
    scale = matrix_scale(anchor["cases"])
    say("  lambda* vs the np=1 anchor: |d| <= {0:g} * scale with "
        "scale={1!r} (max(1, max|anchor|)); the MPI_Allreduce summation "
        "order is the one documented non-bit comparison".format(
            RANK_TOL, scale))
    for index, (got_case, want_case) in enumerate(zip(cases,
                                                      anchor["cases"])):
        check_eq("case {0} lam2".format(index), got_case["lam2"],
                 want_case["lam2"])
        check_eq("case {0} load".format(index), got_case["load"],
                 want_case["load"])
        for i in range(3):
            for j in range(3):
                check_rel(
                    "np={0} lam2={1:g} {2} lambda*[{3}][{4}]".format(
                        _np, got_case["lam2"], got_case["load"], i, j),
                    got_case["effective"][i][j],
                    float(want_case["effective"][i][j]), RANK_TOL,
                    scale=scale)


# ---------------------------------------------------------------------------
# Entry point.
# ---------------------------------------------------------------------------


def main(argv):
    """Dispatch the mode, then finalise (collective) on every rank.

    :param argv: The command-line arguments (sys.argv[1:]).
    :return: The process exit code (0 pass, non-zero failure/usage).
    """
    global _rank, _np
    parser = argparse.ArgumentParser(
        description="The voxel-input Python checks: voxel.python_binding "
                    "(mode `contract`) and the voxel.python_rank_invariance "
                    "trio (modes `anchor` / `compare`).")
    parser.add_argument("mode", choices=("contract", "anchor", "compare"),
                        help="contract: the np=1 bound contract (ctest "
                             "voxel.python_binding). anchor: the np=1 "
                             "FIXTURES_SETUP run that writes the lambda* "
                             "JSON. compare: re-run and compare against it.")
    parser.add_argument("json", nargs="?",
                        help="anchor/compare: the anchor JSON path (required "
                             "in those modes; ignored by `contract`).")
    args = parser.parse_args(argv)
    if args.mode in ("anchor", "compare") and args.json is None:
        parser.error("{0} requires the anchor JSON path as argv[2]".format(
            args.mode))

    alouette.init()
    _rank = alouette.rank()
    _np = alouette.size()
    if args.mode == "contract":
        run_contract()
    elif args.mode == "anchor":
        run_anchor(args.json)
    else:
        run_compare(args.json)

    # The mode's objects are gone with its frame; finalize is COLLECTIVE and
    # must run on every rank, so it is not rank-checked. The summary runs after
    # it, so the finalize verdict is part of the check's outcome.
    try:
        alouette.finalize()
        check(True, "finalize() succeeds once every live object is dropped")
    except Exception as exc:
        check(False, "finalize() succeeds once every live object is dropped",
              "raised {0}: {1}".format(type(exc).__name__, exc))
    return finish(_check_label)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
