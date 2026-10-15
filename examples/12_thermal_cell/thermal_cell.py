#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Tommaso Barani
r"""
\file thermal_cell.py
\brief The Python mirror of examples/12_thermal_cell: the steady cell problem
       on the two analytic fixtures and on a Merope voxelized structure
       (--structure), through the M8 binding.
\author Tommaso Barani

The C++ example (thermal_cell.cxx) runs the disk and the laminate fixtures,
prints the effective-conductivity matrix with the Wiener bracket as the
reference and the self-adjointness symmetry, and optionally writes ONE
ParaView frame; its --structure path reads a Merope voxelization instead of
the analytic fixtures. This mirror runs the SAME two fixtures through the
bound alouette.ThermalCell (docs/DESIGN_VOXEL_INPUT.md section 10), prints
the same quantities, and mirrors the structure path end to end:
read_structure -> the phase map (--coeffs | --phase-map | --lambdas) ->
to_lambda -> the cell -> the unit-load sweep.

THE STRUCTURE PATH (--structure)
--------------------------------
`--structure <file.vtk>` loads a Merope voxelization (the VTK-legacy format
of docs/DESIGN_VOXEL_INPUT.md section 2) instead of the analytic fixtures.
An INTEGRAL structure (unsigned_short ids) needs exactly ONE map source:

    --coeffs <Coeffs.txt>     the AMITEX convention, line i (0-based) = phase i;
    --phase-map <map.json>    explicit pairs, {"phases": [{"id": ..,
                              "lambda": ..}, ...]};
    --lambdas "0=1.0,1=50.0"  the inline id=lambda list (the no-file form).

A REAL-VALUED structure (float/double SCALARS) fills 1:1 through to_lambda()
and REFUSES every map source: the payload already IS the conductivity field
(design note D4). The grid is built FROM the file -- SPACING is the authority,
L = n*dx per axis -- and is 2D when the file's nz == 1, 3D otherwise; the
unit-load sweep then covers d = 2 or 3 axes. The Wiener bracket is evaluated
at the MEASURED fraction of the high-conductivity phase (the file's
voxelization is the authority, not a nominal target), with the usual two-phase
assumption that the array's min is the matrix and its max the inclusion
(load_and_solve.py's convention).

The real-Merope walkthrough -- the checked-in fixture, whose README
(tests/reference/merope_zone64/README.md) records the expected values:
64^3 voxels, 18121 of phase 1 (the spheres), Coeffs.txt phase 0 -> 1.0 and
phase 1 -> 50.0, lambda* = diag(1.208, 1.218, 1.215):

    PYTHONPATH=build/python python examples/12_thermal_cell/thermal_cell.py \
        --structure tests/reference/merope_zone64/Zone.vtk \
        --lambdas 0=1.0,1=50.0
    # or with the fixture's own Coeffs.txt:
    PYTHONPATH=build/python python examples/12_thermal_cell/thermal_cell.py \
        --structure tests/reference/merope_zone64/Zone.vtk \
        --coeffs tests/reference/merope_zone64/Coeffs.txt

SPMD, at ANY np (like the C++ tests and tests/python/voxel_pipeline.py):
every rank runs the SAME flow, and the cell constructor and solve() are
COLLECTIVE, so they are called unconditionally on every rank -- only the
PRINTING branches on alouette.rank() == 0. The binding slices the GLOBAL
lambda array per rank (a 2D grid splits y, a 3D one splits z) and refuses
loudly, on every rank, an np that does not divide the split extent (or an
np > nz on 3D); the default fixtures are 64 x 64, so their y extent requires
an np dividing 64.

WHAT THE MIRROR DELIBERATELY DOES NOT DO: write a frame. The Python
OutputSeries binds SOLVER fields (it is constructed from a Solver and takes
field indices), and ThermalCell is not a Solver -- its lambda/eps fields are
not reachable through that binding. The C++ example writes the frame with
the grid+comm OutputSeries overload, which the Python surface does not
expose. A frame-writing cell path from Python would need an
OutputSeries(grid, fields...) binding; that is an M8b-style follow-up, not a
mirror's job. The gated equivalents of this workflow live in
tests/python/voxel_pipeline.py (voxel.python_binding,
voxel.python_rank_invariance_{1,2,4}); this mirror is the rot alarm the
examples.python_smoke gate runs.

Usage (the env Python only; see AGENTS.md):
    PYTHONPATH=build/python python examples/12_thermal_cell/thermal_cell.py [max_iter]
    PYTHONPATH=build/python python examples/12_thermal_cell/thermal_cell.py \
        --structure <file.vtk> (--coeffs <Coeffs.txt> | --phase-map <map.json>
        | --lambdas "id=lambda,...")
    OMP_NUM_THREADS=1 mpirun -x OMP_NUM_THREADS=1 -np 4 python \
        examples/12_thermal_cell/thermal_cell.py [max_iter]

argv[1] overrides the per-solve iteration budget (default 2000; the smoke
gate passes 5, under which converged=False is EXPECTED -- a five-iteration
fixed point has not converged, and the mirror prints rather than asserts
exactly because of that).
"""
import argparse
import math
import sys

import numpy as np

import alouette

# The C++ example's fixture constants (examples/12_thermal_cell/thermal_cell.cxx).
K_NX = 64  # voxels along x (h = 1)
K_NY = 64  # voxels along y
K_LX = 64.0  # domain length along x
K_LY = 64.0  # domain length along y
K_DISK_LAM1 = 1.0  # matrix conductivity
K_DISK_LAM2 = 100.0  # disk conductivity
K_DISK_FRACTION = 0.25  # disk area fraction
K_LAM1 = 1.0  # laminate layer 1
K_LAM2 = 1000.0  # laminate layer 2
K_SPLIT = 32  # first layer's voxel width (of 64)
K_ETA_TOL = 1e-10  # the m4 gates' solve tolerance (both flows)
K_DEFAULT_MAX_ITER = 2000

# The PhaseMap key type: a uint16 phase id (PhaseMap.define's C++ signature).
K_MAX_PHASE_ID = 65535

# Rank 0's identity, set once alouette.init() has run; every print in this
# file goes through say() (SPMD: one interpreter per rank).
_rank = 0


def say(message: str) -> None:
    """Print one line on rank 0 only.

    Every rank computes the full flow (the collectives are never inside a
    rank-0 branch); this is the branch around the USE of the values.

    :param message: The line to print.
    """
    if _rank == 0:
        print(message, flush=True)


def disk_lambda() -> np.ndarray:
    """The disk fixture: a centred disk of K_DISK_LAM2 in a K_DISK_LAM1 matrix."""
    radius = K_NX * np.sqrt(K_DISK_FRACTION / np.pi)
    i = np.arange(K_NX)[None, :] - (K_NX // 2)
    j = np.arange(K_NY)[:, None] - (K_NY // 2)
    lam = np.where(np.sqrt(i * i + j * j) <= radius, K_DISK_LAM2, K_DISK_LAM1)
    return lam[None, :, :]  # (Nz, Ny, Nx) = (1, 64, 64), the M8 convention


def laminate_lambda() -> np.ndarray:
    """The two-layer laminate: i < K_SPLIT gets K_LAM1, the rest K_LAM2."""
    lam = np.where(np.arange(K_NX)[None, None, :] < K_SPLIT, K_LAM1, K_LAM2)
    return np.broadcast_to(lam, (1, K_NY, K_NX)).copy()


def solve_matrix(lam: np.ndarray, max_iter: int) -> list:
    """Sweep both unit loads and return the 2x2 effective-conductivity matrix.

    COLLECTIVE: the constructor and solve() are called on every rank (the
    binding slices the global array per rank); only the printing is rank-0.

    :param lam: The GLOBAL (Nz, Ny, Nx) conductivity array.
    :param max_iter: The per-solve iteration budget.
    :return: star[i][j] = <J_i> under the load E = e_j.
    """
    grid = alouette.Grid(nx=K_NX, ny=K_NY, lx=K_LX, ly=K_LY)
    cell = alouette.ThermalCell(grid, lam)
    star = [[0.0, 0.0], [0.0, 0.0]]
    for axis in (0, 1):
        cell.set_applied_gradient(axis)
        ok = cell.solve(max_iter=max_iter, eta_tol=K_ETA_TOL)
        say(f"   load E = e_{axis}  iterations = {cell.iterations():<6d}"
            f"  eta = {cell.residual():.3e}  converged = {ok}")
        for row in (0, 1):
            star[row][axis] = cell.effective(row, axis)
    return star


def print_matrix(tag: str, star: list) -> None:
    """Print the d x d matrix the way the C++ example does.

    :param tag: The fixture's (or the structure's) name.
    :param star: The d x d effective-conductivity matrix, star[i][j].
    """
    pad = " " * (len(tag) + 13)
    for row_index, row in enumerate(star):
        prefix = f"   {tag}: lambda* = " if row_index == 0 else pad
        say(prefix + "[ " + "  ".join(f"{value:.10g}" for value in row) + " ]")


def run_fixtures(max_iter: int) -> None:
    """The default flow: the two analytic fixtures on the 64 x 64 grid.

    :param max_iter: The per-solve iteration budget.
    """
    say(f"thermal_cell.py: the steady cell problem on the two analytic "
        f"fixtures (max_iter = {max_iter})")

    # The disk: the reference is the Wiener bracket (the arithmetic mean's
    # bounds), not an exact target -- the rasterised disk has no closed form.
    say("\n1. the disk fixture (lambda 1 vs 100, 25% area):")
    star = solve_matrix(disk_lambda(), max_iter)
    print_matrix("disk", star)
    fraction = K_DISK_FRACTION
    lo = 1.0 / (fraction / K_DISK_LAM2 + (1.0 - fraction) / K_DISK_LAM1)
    hi = fraction * K_DISK_LAM2 + (1.0 - fraction) * K_DISK_LAM1
    verdicts = []
    for entry in (star[0][0], star[1][1]):
        verdicts.append("yes" if lo <= entry <= hi else "NO")
    say(f"   lambda*_xx = {star[0][0]:.10g} in [{lo:.10g}, {hi:.10g}]: "
        f"{verdicts[0]}")
    say(f"   lambda*_yy = {star[1][1]:.10g} in [{lo:.10g}, {hi:.10g}]: "
        f"{verdicts[1]}")
    say(f"   symmetry: |lambda*_xy - lambda*_yx| = "
        f"{abs(star[0][1] - star[1][0]):.3e} (self-adjointness)")

    # The laminate: the exact discrete answers (the m4.laminate_2d anchors).
    say("\n2. the two-layer laminate (lambda 1 vs 1000, 50/50):")
    star = solve_matrix(laminate_lambda(), max_iter)
    print_matrix("laminate", star)
    series = 2.0 * K_LAM1 * K_LAM2 / (K_LAM1 + K_LAM2)
    parallel = (K_LAM1 + K_LAM2) / 2.0
    for name, computed, reference in (("lambda*_xx (series, harmonic)",
                                       star[0][0], series),
                                      ("lambda*_yy (parallel, arithmetic)",
                                       star[1][1], parallel)):
        rel = abs(computed - reference) / abs(reference)
        verdict = "yes" if rel <= 1e-8 else "NO"
        say(f"   {name} = {computed:.10g}  vs {reference:.10g} "
            f"(rel {rel:.2e}): {verdict}")

    say("\nno frame written from Python (OutputSeries binds Solver fields; "
        "see the header) -- the C++ example writes it.")


def map_sources(args: argparse.Namespace) -> list:
    """The map-source flags actually given, in a fixed order.

    :param args: The parsed command line.
    :return: The subset of ("--coeffs", "--phase-map", "--lambdas") present.
    """
    return [flag for flag, value in (("--coeffs", args.coeffs),
                                     ("--phase-map", args.phase_map),
                                     ("--lambdas", args.lambdas))
            if value is not None]


def validate_options(args: argparse.Namespace) -> None:
    """The flag-combination refusals that do not depend on the file.

    Two violations, each refused before anything is read or solved: a map
    source without --structure (it would be silently ignored -- the default
    flow has no ids), and more than one map source (they define the same
    id -> lambda table). The file-dependent half -- an integral structure
    needs exactly one map source, a real-valued one refuses all of them
    (D4) -- fires in run_structure, where the dtype is known.

    :param args: The parsed command line.
    :raises ValueError: On either violation.
    """
    sources = map_sources(args)
    if args.structure is None and sources:
        raise ValueError(
            " and ".join(sources) + " need --structure: without it the "
            "example runs its two analytic fixtures, and a map source would "
            "be silently ignored")
    if len(sources) > 1:
        raise ValueError(
            " and ".join(sources) + " are mutually exclusive: each defines "
            "the same id -> lambda table; give exactly one")


def parse_inline_lambdas(spec: str) -> list:
    """Parse "id=lambda,id=lambda" into validated (id, lambda) pairs.

    Refused: an empty spec, a chunk that is not exactly one `id=lambda`, a
    non-integer id, an id outside the uint16 range the PhaseMap keys on, a
    non-finite or non-positive lambda (a conductivity must be physical --
    the PhaseMap rule), and a repeated id.

    :param spec: The --lambdas argument.
    :return: [(id, lambda), ...], in the order given.
    :raises ValueError: On any malformed pair.
    """
    text = spec.strip()
    if not text:
        raise ValueError(
            "--lambdas is empty: give comma-separated id=lambda pairs, e.g. "
            "\"0=1.0,1=50.0\"")
    pairs = []
    seen = set()
    for chunk in text.split(","):
        item = chunk.strip()
        if item.count("=") != 1:
            raise ValueError(
                f"--lambdas pair '{item}' is malformed: expected exactly one "
                f"'id=lambda' (e.g. \"0=1.0,1=50.0\")")
        id_text, lam_text = item.split("=")
        try:
            phase_id = int(id_text)
        except ValueError:
            raise ValueError(
                f"--lambdas pair '{item}': '{id_text}' is not an integer "
                f"phase id") from None
        if not 0 <= phase_id <= K_MAX_PHASE_ID:
            raise ValueError(
                f"--lambdas pair '{item}': the phase id must be in "
                f"0..{K_MAX_PHASE_ID} (a uint16, the PhaseMap key type)")
        try:
            lam = float(lam_text)
        except ValueError:
            raise ValueError(
                f"--lambdas pair '{item}': '{lam_text}' is not a number"
            ) from None
        if not math.isfinite(lam) or lam <= 0.0:
            raise ValueError(
                f"--lambdas pair '{item}': lambda must be finite and positive "
                f"(a conductivity; the PhaseMap rule) -- got {lam_text}")
        if phase_id in seen:
            raise ValueError(
                f"--lambdas: phase id {phase_id} is given twice")
        seen.add(phase_id)
        pairs.append((phase_id, lam))
    return pairs


def inline_phase_map(pairs: list):
    """Build a PhaseMap from parsed inline (id, lambda) pairs.

    The binding exposes the default constructor, so the inline form is the
    direct one: define() per pair, the C++ PhaseMap as the single validation
    authority (the Python parse above only names a malformed pair; define()
    refuses non-finite and non-positive lambdas at the cause). An earlier
    revision bridged through a one-shot JSON file because the constructor was
    not bound; the binding gained it, and the bridge is gone.

    :param pairs: [(id, lambda), ...], already syntax-checked.
    :return: The PhaseMap.
    """
    phase_map = alouette.PhaseMap()
    for phase_id, lam in pairs:
        phase_map.define(phase_id, lam)
    return phase_map


def phase_map_from_args(args: argparse.Namespace) -> tuple:
    """The selected map source, as (PhaseMap, printable source text).

    Exactly one of the three flags is present (map_sources/validate_options
    have checked the combinations); --coeffs and --phase-map read the file
    directly, --lambdas defines the pairs inline.

    :param args: The parsed command line.
    :return: (phase_map, "--coeffs <path>" | "--phase-map <path>" |
        "--lambdas <spec>").
    :raises ValueError: On a malformed --lambdas list.
    """
    if args.coeffs is not None:
        return (alouette.PhaseMap.from_coeffs(args.coeffs),
                f"--coeffs {args.coeffs} (line i = phase i)")
    if args.phase_map is not None:
        return (alouette.PhaseMap.from_json(args.phase_map),
                f"--phase-map {args.phase_map} (explicit pairs)")
    return (inline_phase_map(parse_inline_lambdas(args.lambdas)),
            f"--lambdas \"{args.lambdas}\"")


def run_structure(args: argparse.Namespace, max_iter: int) -> None:
    """The structure flow: read a Merope .vtk and sweep the unit loads.

    Every rank reads the same file (the reader is serial and MPI-free),
    builds the same GLOBAL lambda array (to_lambda is replicated, D9) and
    calls the constructor/solve unconditionally (COLLECTIVE); only the
    report is rank-0. The grid comes from the file -- SPACING is the
    authority -- and is 2D when nz == 1, 3D otherwise, so the sweep covers
    d = 2 or 3 axes.

    :param args: The parsed command line (--structure and the map source).
    :param max_iter: The per-solve iteration budget.
    :raises ValueError: On a structure/map-source mismatch (an integral
        structure without a map, a real-valued one with one, a malformed
        --lambdas list).
    """
    path = args.structure
    structure = alouette.read_structure(path)
    sources = map_sources(args)

    # The dtype -- never the SCALARS name -- selects the path (D4/D5).
    if structure.integral and not sources:
        raise ValueError(
            f"the structure '{path}' carries unsigned_short ids, so it needs "
            f"exactly one map source: --coeffs <Coeffs.txt> (line i = phase "
            f"i), --phase-map <map.json> (explicit pairs) or --lambdas "
            f"\"0=1.0,1=50.0\" (inline). There is no default conductivity "
            f"(design note D2)")
    if not structure.integral and sources:
        raise ValueError(
            f"the structure '{path}' carries real SCALARS "
            f"({structure.scalar_name!r}): the payload IS the conductivity "
            f"field (design note D4), so {' and '.join(sources)} do(es) not "
            f"apply -- drop the map source")

    if structure.integral:
        phase_map, source_text = phase_map_from_args(args)
        lam = structure.to_lambda(phase_map)
    else:
        source_text = None  # no map source: the payload IS the field (D4)
        lam = structure.to_lambda()

    lz = "" if structure.nz == 1 else (
        f", Lz = {structure.nz} * {structure.dz:g} = "
        f"{structure.nz * structure.dz:.17g}")
    say(f"thermal_cell.py: structure input, {structure.nx}x{structure.ny}x"
        f"{structure.nz} voxels, dx/dy/dz = {structure.dx:g}/"
        f"{structure.dy:g}/{structure.dz:g}, SCALARS "
        f"\"{structure.scalar_name}\" "
        f"({'unsigned_short ids' if structure.integral else 'real values'}), "
        f"np = {alouette.size()}")
    say(f"   domain from the file (SPACING is the authority): Lx = "
        f"{structure.nx} * {structure.dx:g} = "
        f"{structure.nx * structure.dx:.17g}, Ly = {structure.ny} * "
        f"{structure.dy:g} = {structure.ny * structure.dy:.17g}{lz}")

    ids = structure.ids if structure.integral else None
    if structure.integral:
        used = {}
        for phase_id in np.unique(ids):
            used[int(phase_id)] = float(lam[ids == phase_id][0])
        say(f"   phase source: {source_text}")
        if len(used) <= 8:
            listing = "; ".join(f"{phase_id} -> {value:.10g}"
                                for phase_id, value in sorted(used.items()))
            say(f"   phases in use ({len(used)} distinct): {listing}")
        else:
            say(f"   phases in use: {len(used)} distinct ids, lambda in "
                f"[{float(lam.min()):.10g}, {float(lam.max()):.10g}]")

    if structure.nz == 1:
        grid = alouette.Grid(nx=structure.nx, ny=structure.ny,
                             lx=structure.nx * structure.dx,
                             ly=structure.ny * structure.dy)
        d = 2
    else:
        grid = alouette.Grid(nx=structure.nx, ny=structure.ny,
                             lx=structure.nx * structure.dx,
                             ly=structure.ny * structure.dy,
                             nz=structure.nz, lz=structure.nz * structure.dz)
        d = 3
    cell = alouette.ThermalCell(grid, lam)
    star = [[0.0] * d for _ in range(d)]
    for axis in range(d):
        cell.set_applied_gradient(axis)
        ok = cell.solve(max_iter=max_iter, eta_tol=K_ETA_TOL)
        say(f"   load E = e_{axis}  iterations = {cell.iterations():<6d}"
            f"  eta = {cell.residual():.3e}  converged = {ok}")
        for row in range(d):
            star[row][axis] = cell.effective(row, axis)

    # The Wiener bracket from the LOADED ARRAY, in the same form as the C++
    # example: [1/<1/lambda>, <lambda>] over the whole grid. That form holds
    # for ANY phase count (no two-phase min/max assumption), and every
    # diagonal entry of lambda* must lie inside it.
    wiener_lo = 1.0 / float(np.mean(1.0 / lam))
    wiener_hi = float(np.mean(lam))

    # The measured high-lambda fraction is printed as information only (the
    # bracket itself no longer depends on it).
    lam_hi = float(lam.max())
    total = int(structure.nx * structure.ny * structure.nz)
    if structure.integral:
        ids_hi = np.unique(ids[lam == lam_hi])
        n_hi = int(np.isin(ids, ids_hi).sum())
        fraction_note = ("the voxels of phase " +
                         "/".join(str(int(v)) for v in ids_hi))
    else:
        n_hi = int((lam == lam_hi).sum())
        fraction_note = f"the voxels holding the maximum lambda {lam_hi:.10g}"
    fraction = n_hi / total

    print_matrix("structure", star)
    say(f"   measured high-lambda fraction: {n_hi}/{total} = "
        f"{fraction:.10g} ({fraction_note})")
    say(f"   Wiener bracket from the loaded array: "
        f"[{wiener_lo:.10g}, {wiener_hi:.10g}]")
    for i in range(d):
        inside = wiener_lo <= star[i][i] <= wiener_hi
        axis = "xyz"[i]
        say(f"   lambda*_{axis}{axis} = {star[i][i]:.10g} in "
            f"[{wiener_lo:.10g}, {wiener_hi:.10g}]: "
            f"{'yes' if inside else 'NO'}")
    symmetry = max(abs(star[i][j] - star[j][i])
                   for i in range(d) for j in range(d))
    say(f"   symmetry: max|lambda*_ij - lambda*_ji| = {symmetry:.3e} "
        f"(self-adjointness)")

    say("\nno frame written from Python (OutputSeries binds Solver fields; "
        "see the header) -- the C++ example writes it.")


def build_parser() -> argparse.ArgumentParser:
    """The command line: an optional positional budget plus the flags.

    argv[1] stays the per-solve iteration budget (the smoke gate passes 5,
    under which converged=False is EXPECTED); the flags select the structure
    path.

    :return: The parser.
    """
    parser = argparse.ArgumentParser(
        prog="thermal_cell.py",
        description="The steady cell problem (M4) through the Python "
                    "binding: the two analytic fixtures, or a Merope "
                    "voxelized structure (--structure).")
    parser.add_argument(
        "max_iter", nargs="?", type=int, default=K_DEFAULT_MAX_ITER,
        help="per-solve iteration budget (default %(default)s; the smoke "
             "gate passes 5, under which converged=False is expected).")
    parser.add_argument(
        "--structure", metavar="file.vtk",
        help="read a Merope voxelized structure instead of the analytic "
             "fixtures.")
    parser.add_argument(
        "--coeffs", metavar="Coeffs.txt",
        help="the AMITEX Coeffs.txt for the structure's ids "
             "(line i = phase i).")
    parser.add_argument(
        "--phase-map", dest="phase_map", metavar="map.json",
        help="a JSON phase map ({'phases': [{'id': ..., 'lambda': ...}]}) "
             "for the structure's ids.")
    parser.add_argument(
        "--lambdas", metavar="'0=1.0,1=50.0'",
        help="the inline id=lambda map for the structure's ids, "
             "comma-separated.")
    return parser


def main(argv) -> int:
    """Parse the command line, dispatch, and finalise (collective).

    :param argv: The command-line arguments (sys.argv[1:]).
    :return: The process exit code (0, or 1 on a refusal/error).
    """
    global _rank
    parser = build_parser()
    args = parser.parse_args(argv)

    alouette.init()
    _rank = alouette.rank()

    rc = 0
    error = None
    try:
        validate_options(args)
        if args.structure is not None:
            run_structure(args, args.max_iter)
        else:
            run_fixtures(args.max_iter)
    except Exception as exc:  # noqa: BLE001 -- mirror the C++ catch-all
        error = str(exc)
        rc = 1
    # Outside the handler on purpose: the exception (and the traceback that
    # would keep its frame, and any live ThermalCell it held, alive) is
    # released when `exc` goes out of scope, so the strict finalize() below
    # sees no live object (the coupled_thermal.py precedent).
    if error is not None:
        sys.stderr.write(f"thermal_cell.py: {error}\n")
    alouette.finalize()
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
