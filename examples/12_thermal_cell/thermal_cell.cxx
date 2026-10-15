// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file thermal_cell.cxx
 * \brief Example 12: the M4 steady scalar cell problem -- a two-layer laminate
 *        and Willot's disk, each swept over both 2D unit loads, with the exact
 *        laminate references and the 2D Hashin-Shtrikman bounds.
 * \author Tommaso Barani
 *
 * WHAT THIS SHOWS
 * ---------------
 * M4 is not a time integrator. `alouette::thermal::ThermalCell` solves the
 * STEADY periodic cell problem
 *
 * \verbatim
 *   div( lambda(x) (grad theta + E) ) = 0 ,   <theta> = 0 ,
 *   lambda*_ij = < lambda (grad theta_j + e_j)_i > = < J_i^(j) > ,
 * \endverbatim
 *
 * on the same c2c pencil-decomposed grid as the rest of the code (2D is
 * Nz = 1), by the direct Lippmann-Schwinger fixed point in the GRADIENT form
 *
 * \verbatim
 *   P^k_i     = (lambda_face_i - lambda0) * eps^k_i        (pointwise)
 *   eps^{k+1} = E - G0 * P^k                              (one FFT pair)
 * \endverbatim
 *
 * accelerated by Anderson AA(5) on the fixed-point residual. The face
 * conductances are the HARMONIC mean of the two adjacent voxels, the rule that
 * makes a voxel-aligned laminate's series limit EXACT (the 1D bond-network
 * composition, design note section 3(b)); `lambda0` is the midpoint of the
 * field's extremes (Willot eq. 12); the stopping monitor is Willot 2014's
 * eta1 (current conservation), dimensionless and evaluated in the same FFT
 * pair as the operator application. There is no dealiasing: the fixed point
 * IS the definition of the discrete problem (design note section 3(f)).
 *
 * The seven-step skeleton of examples/README.md is kept where it applies and
 * says so where it does not:
 *
 *   1. model    N/A -- the "model" here is the conductivity field lambda(x):
 *               DATA built by the caller (a Field<double>), not a codegen
 *               free energy. No JSON is involved.
 *   2. grid     the GLOBAL box, SpectralGrid2D(64, 64, 64, 64), h = 1.
 *   3. solver   ThermalCell(grid, comm, lambda): WillotFD operator, harmonic
 *               faces, midpoint reference, Anderson on. It owns its own FFT
 *               backend (as the integrator does) and does NOT touch time/.
 *   4. initial state  set_applied_gradient(E) resets the iterate to eps = E;
 *               a deterministic zero-mean perturbation puts it OFF the answer,
 *               so the iteration has to FIND the solution (design note
 *               section 6: the parallel laminate's answer IS eps = E).
 *   5. output   ONE frame of the disk's lambda + converged gradient, written
 *               only when an output directory is passed on the command line.
 *   6. time loop  N/A -- solve(max_iter, eta_tol) runs the fixed-point
 *               iteration until the monitor reaches eta_tol.
 *   7. final report  the 2x2 lambda* of each fixture, the exact references,
 *               the Hashin-Shtrikman bounds and the iteration counts.
 *
 * THE TWO FIXTURES
 * ----------------
 *   * a two-layer laminate, 50/50 at i = 32, lam1 = 1, lam2 = 1000. The load
 *     normal to the layers (E = e_x) must reproduce the voxel-weighted
 *     HARMONIC mean of the conductivity array; the load tangent to them
 *     (E = e_y) the ARITHMETIC mean. Both are recomputed here from the
 *     decomposed voxel array, independently of the solver, exactly as the
 *     `m4.laminate_2d` gate does.
 *   * Willot's disk: radius `64 sqrt(0.25/pi)` centred (32, 32), lam1 = 1,
 *     lam2 = 100 (contrast 100). The 2x2 lambda* matrix is filled by sweeping
 *     both loads; the 2D Hashin-Shtrikman bounds (design note section 3(e))
 *     are evaluated with the MEASURED voxel fraction and printed around each
 *     diagonal entry; the asymmetry |lambda*_xy - lambda*_yx| is printed as
 *     the self-adjointness line (section 3(d)).
 *
 * THE STRUCTURE PATH (--structure)
 * --------------------------------
 * The optional flags read a Merope voxelization instead of the analytic
 * fixtures -- the example's own stated extension point. `--structure
 * <Zone.vtk>` takes the structure, and its ids go through `--coeffs
 * <Coeffs.txt>` (line i = phase i, the AMITEX convention) or `--phase-map
 * <map.json>` (explicit id/lambda pairs, which is how a `removeUnusedPhase`
 * Coeffs.txt -- an id map, not coefficients -- must be consumed). The grid is
 * built FROM the file: L = n*dx per axis, because SPACING is the file's
 * authority (design note section 3), and the same two-load sweep then runs
 * on the loaded lambda(x). That path is 2D and serial -- one box, origin
 * (0, 0, 0), so it refuses np != 1 rather than handing every rank the same
 * corner slab. The reader contract is include/alouette/io/voxel.h; the design
 * authority is docs/DESIGN_VOXEL_INPUT.md.
 *
 * SPMD SAFETY AT ANY np
 * ---------------------
 * The cell builds its own FFT backend internally, so where this rank's slab
 * is cannot be asked before construction. The factory below is the one the
 * cell itself uses, and for fixed (extents, communicator) it is deterministic
 * (`choose_proc_grid` + `split_world`), so a probe of the same kind returns
 * the decomposition the cell will build. This is a CHECKED convention, not an
 * assumed one: the constructor compares the lambda field's local extents with
 * its own backend's box and throws a descriptive error on a mismatch, so a
 * drift here is loud, never a silently misindexed solve. Every value written
 * into the slabs is a function of the GLOBAL index (`low + local`), and every
 * reduction (the references, the inclusion count) is one MPI_Allreduce over
 * the full grid -- house rule 8. The 2D ceiling is np <= min(Nx, Ny) = 64.
 *
 * RUN IT
 * ------
 * \verbatim
 *   ./build/examples/thermal_cell                 # prints only
 *   ./build/examples/thermal_cell out_thermal_cell   # also writes one frame
 *   OMP_NUM_THREADS=1 mpirun -np 4 ./build/examples/thermal_cell out_np4
 *   ./build/examples/thermal_cell --structure Zone.vtk --coeffs Coeffs.txt
 *   ./build/examples/thermal_cell --structure Zone.vtk --phase-map map.json out_dir
 * \endverbatim
 *
 * The gated versions of the same solves are tests/test_m4_*.cxx (ctest entries
 * `m4.*`): this example prints, the tests assert.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/FftBackend.h"
#include "alouette/io/Output.h"
#include "alouette/io/voxel.h"
#include "alouette/thermal/ThermalCell.h"

// examples/support.h: the rank-0 guard and the global-reduction pattern.
#include "support.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <map>
#include <stdexcept>
#include <string>

namespace {

/// Cells along x; both fixtures live on this grid.
constexpr int kNx = 64;
/// Cells along y; the laminate is invariant along this axis.
constexpr int kNy = 64;
/// Domain length along x (h = 1 with kNx = 64).
constexpr double kLx = 64.0;
/// Domain length along y (h = 1 with kNy = 64).
constexpr double kLy = 64.0;

/// The two-layer laminate's split: i < 32 gets kLam1, the rest kLam2.
constexpr int kTwoLayerSplit = 32;
/// Conductivity of the first laminate layer (the low phase).
constexpr double kLam1 = 1.0;
/// Conductivity of the second laminate layer (contrast 10^3).
constexpr double kLam2 = 1000.0;

/// The disk fixture's target area fraction: pi r^2 = 0.25 Nx Ny.
constexpr double kDiskAreaFraction = 0.25;
/// The disk centre, in grid-index coordinates (Willot's "(32, 32)").
constexpr double kDiskCenter = 32.0;
/// Conductivity of the disk's matrix.
constexpr double kDiskLam1 = 1.0;
/// Conductivity of the disk's inclusion (contrast 100).
constexpr double kDiskLam2 = 100.0;

/// pi; a local constant because strict -std=c++20 has no M_PI.
constexpr double kPi = 3.14159265358979323846;
/// 2 pi; same reason.
constexpr double kTwoPi = 6.283185307179586;

/// Convergence tolerance on the monitor eta for the laminate (the
/// `m4.laminate_2d` gate's pre-registered value; the laminate is exact, so
/// the tolerance only has to be tight enough to expose a wrong face rule).
constexpr double kEtaTolLaminate = 1e-10;
/// Convergence tolerance for the disk (Willot's own trade-off value, the one
/// the `m4.anderson` gate uses).
constexpr double kEtaTolDisk = 1e-8;
/// Convergence tolerance for the structure path: the same trade-off value as
/// the disk, because an arbitrary microstructure has no analytic reference --
/// the file's own bracket is the Wiener interval, not an exact target.
constexpr double kEtaTolStructure = kEtaTolDisk;
/// Outer-iteration budget per solve; both fixtures converge far below it.
constexpr int kMaxIter = 20000;

/// Amplitude of the deterministic perturbation of the initial iterate. Large
/// enough that a clean start cannot be mistaken for a converged solve.
constexpr double kNoiseAmplitude = 0.3;

/// The disk radius in cells: `Nx sqrt(0.25 / pi)` (Willot's 25% fixture).
///
/// A function rather than a constexpr because `std::sqrt` is not constexpr
/// under -std=c++20.
///
/// \return The radius, in cells.
double disk_radius() {
  return static_cast<double>(kNx) * std::sqrt(kDiskAreaFraction / kPi);
}

/**
 * \brief Fill a slab with the two-layer laminate, by GLOBAL x index.
 *
 * The laminate is voxel-aligned along x with the split at i = 32, so a cell
 * belongs to layer 1 when its global x index is below the split. The global
 * index (`gx0 + i`) is what makes this decomposition-independent: under a
 * y-split pencil the local i already is global on every rank, but writing it
 * as `gx0 + i` keeps the rule true even if the split axis ever moves.
 *
 * \param f   The voxel conductivity slab to fill (a 2D field, Nz = 1).
 * \param gx0 Global x index of this rank's local i = 0.
 */
void fill_two_layer(alouette::Field<double>& f, int gx0) {
  const int nx = f.extent(0);
  const int ny = f.extent(1);
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      f.host(i, j) = ((gx0 + i) < kTwoLayerSplit) ? kLam1 : kLam2;
    }
  }
}

/**
 * \brief Fill a slab with Willot's disk fixture, by GLOBAL index.
 *
 * A cell is inclusion when its index-space distance from (32, 32) is at most
 * the radius. The radius is not voxel-aligned, so the outermost shell is
 * rounded by the `<=` test and the discretised area fraction is slightly off
 * 0.25 -- the example MEASURES it (global_count_equal) and feeds the measured
 * value to the Hashin-Shtrikman bounds rather than the nominal one.
 *
 * \param f   The voxel conductivity slab to fill (a 2D field, Nz = 1).
 * \param gx0 Global x index of this rank's local i = 0.
 * \param gy0 Global y index of this rank's local j = 0.
 */
void fill_disk(alouette::Field<double>& f, int gx0, int gy0) {
  const double radius = disk_radius();
  const int nx = f.extent(0);
  const int ny = f.extent(1);
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      const double dx = static_cast<double>(gx0 + i) - kDiskCenter;
      const double dy = static_cast<double>(gy0 + j) - kDiskCenter;
      f.host(i, j) =
          (std::sqrt(dx * dx + dy * dy) <= radius) ? kDiskLam2 : kDiskLam1;
    }
  }
}

/**
 * \brief Add the deterministic perturbation to every axis' iterate.
 *
 * `eps.host(i, j) += A sin(2 pi (gx0+i) / Nx) cos(2 pi (gy0+j) / Ny)` with
 * A = kNoiseAmplitude. Zero mean and periodic, so it moves the iterate OFF
 * the flat start without disturbing the k = 0 bookkeeping (`<eps> = E`, which
 * the driver pins exactly). Call AFTER `set_applied_gradient()`, which resets
 * the iterate to eps = E and clears the Anderson history.
 *
 * The perturbation is a function of the GLOBAL index for the usual reason: a
 * local-index formula would give every rank the same wave and the run would
 * silently change with np.
 *
 * \param cell The solver; its non-const gradient(axis) views are perturbed.
 * \param gx0  Global x index of this rank's local i = 0.
 * \param gy0  Global y index of this rank's local j = 0.
 */
void perturb_iterate(alouette::thermal::ThermalCell& cell, int gx0, int gy0) {
  for (int a = 0; a < cell.d(); ++a) {
    alouette::Field<double>& eps = cell.gradient(a);
    const int nx = eps.extent(0);
    const int ny = eps.extent(1);
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        eps.host(i, j) +=
            kNoiseAmplitude *
            std::sin(kTwoPi * static_cast<double>(gx0 + i) /
                     static_cast<double>(kNx)) *
            std::cos(kTwoPi * static_cast<double>(gy0 + j) /
                     static_cast<double>(kNy));
      }
    }
  }
}

/**
 * \brief Apply a unit load, perturb the iterate, solve, and print the outcome.
 *
 * Order matters: `set_applied_gradient()` resets eps to E and clears the
 * Anderson history, so the perturbation must follow it. The solve is
 * collective over the communicator (FFT pairs and global reductions), so
 * EVERY rank calls this function; only the printf is rank-0-guarded.
 *
 * \param cell    The solver (the load's column of lambda* is written in place).
 * \param E       The applied unit load (exactly one component 1.0).
 * \param gx0     Global x index of this rank's local i = 0.
 * \param gy0     Global y index of this rank's local j = 0.
 * \param eta_tol Convergence tolerance on the monitor eta.
 * \param label   Name of the loaded axis, for the printed line (e.g. "e_x").
 */
void load_solve_noisy(alouette::thermal::ThermalCell& cell,
                      const std::array<double, 3>& E, int gx0, int gy0,
                      double eta_tol, const char* label) {
  cell.set_applied_gradient(E);
  perturb_iterate(cell, gx0, gy0);
  const bool converged = cell.solve(kMaxIter, eta_tol);
  if (alouette_examples::is_rank0()) {
    std::printf("   load E = %-3s  iterations = %-6d  eta = %.3e  "
                "converged = %s\n",
                label, cell.iterations(), cell.residual(),
                converged ? "yes" : "no");
  }
}

/**
 * \brief Global arithmetic and reciprocal means of a decomposed voxel array.
 *
 * The laminate's two references come from the SAME array the solver sees:
 * `harmonic = N / Sum(1/lambda) = 1 / <1/lambda>` and
 * `arithmetic = Sum(lambda) / N`. The local sums run over this rank's slab and
 * are reduced with one MPI_Allreduce each (house rule 8: a per-rank sum is a
 * wrong number that looks like a right one), and the division uses the GLOBAL
 * cell count, which the caller supplies so the function serves both the fixed
 * 64x64 fixtures and a structure whose extents come from the file.
 *
 * COLLECTIVE: every rank must call this.
 *
 * \param f               The voxel conductivity slab.
 * \param cells           The GLOBAL cell count (Nx*Ny of the grid in use).
 * \param mean            OUT: `<lambda>` over the whole grid.
 * \param reciprocal_mean OUT: `<1/lambda>` over the whole grid.
 */
void global_lambda_means(const alouette::Field<double>& f, double cells,
                         double& mean, double& reciprocal_mean) {
  double local_sum = 0.0;
  double local_inv = 0.0;
  const int nx = f.extent(0);
  const int ny = f.extent(1);
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      const double v = f.host(i, j);
      local_sum += v;
      local_inv += 1.0 / v;
    }
  }
  double sum = 0.0;
  double inv = 0.0;
  MPI_Allreduce(&local_sum, &sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(&local_inv, &inv, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  mean = sum / cells;
  reciprocal_mean = inv / cells;
}

/**
 * \brief Global count of the voxels holding exactly `value`.
 *
 * The inclusion fraction that goes into the Hashin-Shtrikman bounds must be
 * the one the GRID realises, not the analytic target: the disk radius is not
 * voxel-aligned, so the two differ in the third decimal. The comparison is
 * exact on purpose -- every inclusion cell was assigned the same constant.
 *
 * COLLECTIVE: every rank must call this.
 *
 * \param f     The voxel conductivity slab.
 * \param value The conductivity to count (the inclusion's constant).
 * \return The global number of cells holding `value`.
 */
int global_count_equal(const alouette::Field<double>& f, double value) {
  int local = 0;
  const int nx = f.extent(0);
  const int ny = f.extent(1);
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      if (f.host(i, j) == value) {
        ++local;
      }
    }
  }
  int total = 0;
  MPI_Allreduce(&local, &total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  return total;
}

/**
 * \brief Print a 2x2 matrix in the two-line form the example's logs use.
 *
 * \param m The matrix; m[i][j] = lambda*_ij.
 */
void print_matrix(const double m[2][2]) {
  std::printf("   lambda* = [ %.10g  %.10g ]\n", m[0][0], m[0][1]);
  std::printf("             [ %.10g  %.10g ]\n", m[1][0], m[1][1]);
}

/// The command line: the output directory plus the optional structure input.
struct Options {
  /// Directory for the one-frame output (argv positional); empty = print only.
  std::string out_dir;
  /// The .vtk structure to read INSTEAD of the analytic fixtures; empty = the
  /// example's historical behaviour, byte-for-byte.
  std::string structure;
  /// The Coeffs.txt (line i = phase i) for the structure's ids.
  std::string coeffs;
  /// The JSON phase map for the structure's ids.
  std::string phase_map;
};

/**
 * \brief Parse the command line.
 *
 * The grammar is the design note's (section 3):
 * \verbatim
 *   thermal_cell [out_dir] [--structure file.vtk
 *                 [--coeffs Coeffs.txt | --phase-map map.json]]
 * \endverbatim
 * Without `--structure` nothing changes: the two analytic fixtures run and
 * print exactly what they always printed. `--coeffs` and `--phase-map` are
 * mutually exclusive (both define the same id -> lambda table) and both
 * require `--structure`. Whether a map is needed at all depends on the file's
 * dtype and is decided in run_structure, where the structure has been read
 * (an id structure needs one -- there is no default conductivity, D2 -- and a
 * real-valued one refuses one, D4).
 *
 * \param argc Argument count (argv[0] is the program name).
 * \param argv Argument vector.
 * \return The parsed options.
 * \throws std::runtime_error On an unknown flag, a flag without its value, a
 *         second positional argument, or an incompatible combination.
 */
Options parse_args(int argc, char** argv) {
  Options opt;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    // Consume the value of a flag, refusing a missing one at the cause rather
    // than letting an empty string travel into read_structure/PhaseMap.
    const auto value = [&i, argc, argv](const char* flag) {
      if (i + 1 >= argc) {
        throw std::runtime_error(std::string(flag) + " needs a file path");
      }
      return std::string(argv[++i]);
    };
    if (arg == "--structure") {
      opt.structure = value("--structure");
    } else if (arg == "--coeffs") {
      opt.coeffs = value("--coeffs");
    } else if (arg == "--phase-map") {
      opt.phase_map = value("--phase-map");
    } else if (!arg.empty() && arg[0] == '-') {
      throw std::runtime_error(
          "unknown option '" + arg +
          "' (usage: thermal_cell [out_dir] [--structure file.vtk "
          "[--coeffs Coeffs.txt | --phase-map map.json]])");
    } else if (opt.out_dir.empty()) {
      opt.out_dir = arg;
    } else {
      throw std::runtime_error("more than one output directory given ('" +
                               opt.out_dir + "' and '" + arg + "')");
    }
  }
  if (!opt.coeffs.empty() && !opt.phase_map.empty()) {
    throw std::runtime_error(
        "--coeffs and --phase-map are mutually exclusive: both define the "
        "same id -> lambda table");
  }
  if (opt.structure.empty() &&
      (!opt.coeffs.empty() || !opt.phase_map.empty())) {
    throw std::runtime_error(
        "--coeffs/--phase-map need --structure: without it the example runs "
        "its analytic fixtures");
  }
  return opt;
}

/**
 * \brief The structure path: read a Merope-format .vtk, build lambda(x) from
 *        it, and sweep the same two unit loads as the analytic fixtures.
 *
 * The file is the authority on the geometry: L = n*dx per axis, because
 * SPACING is what Merope writes (at its 6-significant-digit ostream
 * precision) and the derived L is printed. The grid, the field, the cell, the
 * probe and the output frame are all built from the read structure -- nothing
 * here assumes 64x64.
 *
 * SERIAL and 2D, stated rather than hidden: the whole structure is filled
 * into ONE box with origin (0, 0, 0) on every rank, so this path refuses
 * np != 1 instead of handing every rank the same corner slab (the `m4` gates
 * distribute a structure by giving each rank its own box -- that is the
 * extension point), and it refuses a 3D file because the example's fixtures,
 * references and output are 2D (Nz = 1).
 *
 * \param opt The parsed command line (structure, map and output directory).
 * \return 0 on success.
 * \throws std::runtime_error On np > 1, a 3D structure, a missing or
 *         inapplicable phase map; fill_local throws on an unmapped id (D2).
 */
int run_structure(const Options& opt) {
  int np = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &np);
  if (np != 1) {
    throw std::runtime_error(
        "the --structure path fills the whole file into one box with origin "
        "(0, 0, 0), so it is serial: run it without mpirun (got np = " +
        std::to_string(np) + ")");
  }

  const alouette::voxel::VoxelStructure s =
      alouette::voxel::read_structure(opt.structure);
  if (s.nz != 1) {
    throw std::runtime_error(
        "this example's solve is 2D (Nz = 1): '" + opt.structure +
        "' has nz = " + std::to_string(s.nz) +
        " (a 3D structure needs a 3D driver and its own reference)");
  }

  // L = n*dx per axis: the file's SPACING is the authority (design note
  // section 3). Printed below, because everything downstream (grid, h,
  // output geometry) is derived from it.
  const double lx = static_cast<double>(s.nx) * s.dx;
  const double ly = static_cast<double>(s.ny) * s.dy;

  // The map is required for an id structure (no default conductivity, D2) and
  // refused for a real-valued one (its payload IS the field, D4).
  const bool have_map = !opt.coeffs.empty() || !opt.phase_map.empty();
  if (s.integral && !have_map) {
    throw std::runtime_error(
        "the structure carries unsigned_short ids, so it needs "
        "--coeffs <Coeffs.txt> or --phase-map <map.json>: there is no default "
        "conductivity (design note D2)");
  }
  if (!s.integral && have_map) {
    throw std::runtime_error(
        "the structure carries real SCALARS (float/double): the payload IS "
        "the conductivity field (design note D4), so --coeffs/--phase-map do "
        "not apply");
  }
  alouette::voxel::PhaseMap map;
  const std::string map_path = opt.coeffs.empty() ? opt.phase_map : opt.coeffs;
  if (!opt.coeffs.empty()) {
    map = alouette::voxel::PhaseMap::from_coeffs(opt.coeffs);
  } else if (!opt.phase_map.empty()) {
    map = alouette::voxel::PhaseMap::from_json(opt.phase_map);
  }

  if (alouette_examples::is_rank0()) {
    std::printf("thermal_cell: structure input, %dx%dx%d voxels, "
                "dx/dy/dz = %g/%g/%g, SCALARS \"%s\" (%s)\n",
                s.nx, s.ny, s.nz, s.dx, s.dy, s.dz, s.scalar_name.c_str(),
                s.integral ? "unsigned_short ids" : "real values");
    std::printf("   domain from the file (SPACING is the authority): "
                "Lx = %d * %g = %.17g, Ly = %d * %g = %.17g\n",
                s.nx, s.dx, lx, s.ny, s.dy, ly);
    std::printf("   the file's voxels ARE the solver's cells: one box, "
                "origin (0, 0, 0), serial (np = 1)\n");
  }

  // NP = 1 above, so the box is the whole structure. The field IS the slab
  // (the m4 pattern: Field(name, nx, ny)).
  alouette::Field<double> lambda("lambda_structure", s.nx, s.ny);
  if (s.integral) {
    alouette::voxel::fill_local(s, map, 0, 0, 0, lambda);
  } else {
    alouette::voxel::fill_local(s, 0, 0, 0, lambda);
  }

  // The phase report, after fill_local: the unmapped-id refusal has already
  // fired on the production path (D2), so every map.at() below is covered by
  // construction.
  if (s.integral && alouette_examples::is_rank0()) {
    std::map<std::uint16_t, double> used;
    for (const std::uint16_t id : s.ids) {
      used.emplace(id, map.at(id));
    }
    std::printf("   phase map: %s (%zu phases)\n", map_path.c_str(),
                map.size());
    if (used.size() <= 8) {
      std::printf("   phases in use:");
      for (const auto& entry : used) {
        std::printf(" %u -> %.10g;", static_cast<unsigned>(entry.first),
                    entry.second);
      }
      std::printf("\n");
    } else {
      // The lambda range is computed over the lambdas, not read off the map's
      // id order: ids are opaque and carry no ordering contract.
      double lam_lo = used.begin()->second;
      double lam_hi = lam_lo;
      for (const auto& entry : used) {
        lam_lo = std::min(lam_lo, entry.second);
        lam_hi = std::max(lam_hi, entry.second);
      }
      std::printf("   phases in use: %zu distinct ids, lambda in [%.10g, "
                  "%.10g]\n",
                  used.size(), lam_lo, lam_hi);
    }
  }

  const alouette::SpectralGrid2D grid(s.nx, s.ny, lx, ly);
  auto probe = alouette::make_heffte_backend_2d_c2c(
      s.nx, s.ny, alouette::Runtime::mpi_comm());
  const std::array<int, 3> low = probe->inbox_low();
  const std::array<int, 3> high = probe->inbox_high();
  const int local_nx = high[0] - low[0] + 1;
  const int local_ny = high[1] - low[1] + 1;
  if (alouette_examples::is_rank0()) {
    std::printf("   solver: WillotFD Green operator, harmonic faces, "
                "lambda0 = midpoint of the extremes (D4), Anderson AA(5)\n");
    std::printf("   this rank's slab: %d x %d cells, local origin "
                "(x0 = %d, y0 = %d)\n",
                local_nx, local_ny, low[0], low[1]);
  }

  // The file's own bracket: the Wiener interval [1/<1/lambda>, <lambda>]
  // contains every diagonal entry of lambda* for ANY microstructure, so it
  // is the reference an arbitrary file can be held to (there is no analytic
  // target). Recomputed from the SAME array the solver sees.
  double lam_mean = 0.0;
  double lam_inv_mean = 0.0;
  global_lambda_means(lambda, static_cast<double>(s.nx) * static_cast<double>(s.ny),
                      lam_mean, lam_inv_mean);
  const double wiener_lo = 1.0 / lam_inv_mean;
  const double wiener_hi = lam_mean;

  alouette::thermal::ThermalCell cell(grid, alouette::Runtime::mpi_comm(),
                                      lambda);
  if (alouette_examples::is_rank0()) {
    std::printf("   Wiener bracket from the voxel array: "
                "harmonic = %.10g  arithmetic = %.10g\n",
                wiener_lo, wiener_hi);
    std::printf("   lambda0 (D4 midpoint of the extremes) = %g\n",
                cell.lambda0());
  }

  double star[2][2] = {{0.0, 0.0}, {0.0, 0.0}};
  for (int j = 0; j < 2; ++j) {
    std::array<double, 3> E{0.0, 0.0, 0.0};
    E[static_cast<std::size_t>(j)] = 1.0;
    load_solve_noisy(cell, E, low[0], low[1], kEtaTolStructure,
                     (j == 0) ? "e_x" : "e_y");
    for (int i = 0; i < 2; ++i) {
      star[i][j] = cell.effective(i, j);
    }
  }

  if (alouette_examples::is_rank0()) {
    print_matrix(star);
    std::printf("   lambda*_xx = %.10g in [%.10g, %.10g]: %s\n", star[0][0],
                wiener_lo, wiener_hi,
                (star[0][0] >= wiener_lo && star[0][0] <= wiener_hi) ? "yes"
                                                                     : "NO");
    std::printf("   lambda*_yy = %.10g in [%.10g, %.10g]: %s\n", star[1][1],
                wiener_lo, wiener_hi,
                (star[1][1] >= wiener_lo && star[1][1] <= wiener_hi) ? "yes"
                                                                     : "NO");
    std::printf("   symmetry: |lambda*_xy - lambda*_yx| = %.3e "
                "(self-adjointness, design note section 3(d))\n",
                std::abs(star[0][1] - star[1][0]));
  }

  if (!opt.out_dir.empty()) {
    const alouette::SpectralGrid2D slab_grid(s.nx, s.ny, lx, ly, low[0],
                                             low[1]);
    alouette::OutputSeries out(opt.out_dir, "thermal_cell",
                               alouette::output_grid(slab_grid),
                               alouette::Runtime::mpi_comm());
    out.add("lambda", lambda);
    out.add("eps_x", cell.gradient(0));
    out.add("eps_y", cell.gradient(1));
    out.write(0.0);
    if (alouette_examples::is_rank0()) {
      std::printf("\n   wrote ONE frame:  %s\n", out.frame_path(0).c_str());
      std::printf("   collector:         %s   (paraview %s)\n",
                  out.collector_path().c_str(), out.collector_path().c_str());
      std::printf("   independent check: ./scripts/verify_vti.sh %s\n",
                  opt.out_dir.c_str());
    }
  } else if (alouette_examples::is_rank0()) {
    std::printf("\n   no output directory given: nothing written "
                "(pass one as a positional argument for one frame)\n");
  }
  return 0;
}

/**
 * \brief The analytic-fixture body: the two fixtures, the output, the report.
 *
 * Split out of main() so the entry point stays the small driver every
 * alouette example has (Runtime::init, dispatch, Runtime::finalize). Only the
 * output directory of the command line is read here; the `--structure` flags
 * route to run_structure() before this function is ever called.
 *
 * \param opt The parsed command line (only opt.out_dir is used).
 * \return 0 on success.
 */
int run(const Options& opt) {
  const std::string& out_dir = opt.out_dir;
  // ---- 2. grid -------------------------------------------------------------
  // The GLOBAL box. The solver copies it and layers this rank's pencil
  // decomposition on top; every later query goes through the cell or the
  // probe, never through this object.
  const alouette::SpectralGrid2D grid(kNx, kNy, kLx, kLy);

  // ---- where is this rank's slab? -----------------------------------------
  // The cell owns its FFT backend internally, so the caller cannot ask it
  // where the slab is before constructing it. `make_heffte_backend_2d_c2c` is
  // the factory the cell uses (ThermalCell.cxx), and for fixed (extents,
  // communicator) the decomposition is deterministic, so the probe's inbox is
  // the slab the cell will build. The constructor CHECKS the lambda field's
  // extents against its own box and throws on a mismatch: this convention is
  // verbatim-checked, not assumed.
  auto probe = alouette::make_heffte_backend_2d_c2c(
      kNx, kNy, alouette::Runtime::mpi_comm());
  const std::array<int, 3> low = probe->inbox_low();
  const std::array<int, 3> high = probe->inbox_high();
  const int local_nx = high[0] - low[0] + 1;
  const int local_ny = high[1] - low[1] + 1;

  int np = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &np);
  if (alouette_examples::is_rank0()) {
    std::printf("thermal_cell: M4 steady cell problem, %dx%d cells, "
                "Lx = Ly = %g (h = %g), np = %d\n",
                kNx, kNy, kLx, kLx / static_cast<double>(kNx), np);
    std::printf("   solver: WillotFD Green operator, harmonic faces, "
                "lambda0 = midpoint of the extremes (D4), Anderson AA(5)\n");
    std::printf("   this rank's slab: %d x %d cells, local origin "
                "(x0 = %d, y0 = %d)\n",
                local_nx, local_ny, low[0], low[1]);
  }

  // ==========================================================================
  // Fixture 1: the two-layer laminate, 50/50 at i = 32, contrast 10^3.
  // ==========================================================================
  alouette::Field<double> lambda_lam("lambda_2layer", local_nx, local_ny);
  fill_two_layer(lambda_lam, low[0]);

  // The references, recomputed from the voxel array independently of the
  // solver. For the 50/50 laminate the harmonic mean is 2 lam1 lam2 /(lam1 +
  // lam2) = 1.998001998... and the arithmetic mean is 500.5.
  double lam_mean = 0.0;
  double lam_inv_mean = 0.0;
  global_lambda_means(lambda_lam,
                      static_cast<double>(kNx) * static_cast<double>(kNy),
                      lam_mean, lam_inv_mean);
  const double ref_harmonic = 1.0 / lam_inv_mean;
  const double ref_arithmetic = lam_mean;

  alouette::thermal::ThermalCell lam_cell(grid, alouette::Runtime::mpi_comm(),
                                          lambda_lam);
  if (alouette_examples::is_rank0()) {
    std::printf("\n-- Fixture 1: two-layer laminate, 50/50 at i = %d "
                "(lam1 = %g, lam2 = %g, contrast %g)\n",
                kTwoLayerSplit, kLam1, kLam2, kLam2 / kLam1);
    std::printf("   references from the voxel array: harmonic = %.17g  "
                "arithmetic = %.17g\n",
                ref_harmonic, ref_arithmetic);
    std::printf("   lambda0 (D4 midpoint of the extremes) = %g\n",
                lam_cell.lambda0());
  }

  // The lambda* matrix is filled by SWEEPING the loads: for the applied unit
  // load along axis j, solve() writes column j of lambda*, every row i =
  // <J_i>. One solve per load; the other columns hold what the previous solve
  // left there.
  double lam_star[2][2] = {{0.0, 0.0}, {0.0, 0.0}};
  for (int j = 0; j < 2; ++j) {
    std::array<double, 3> E{0.0, 0.0, 0.0};
    E[static_cast<std::size_t>(j)] = 1.0;
    load_solve_noisy(lam_cell, E, low[0], low[1], kEtaTolLaminate,
                     (j == 0) ? "e_x" : "e_y");
    for (int i = 0; i < 2; ++i) {
      lam_star[i][j] = lam_cell.effective(i, j);
    }
  }

  const double dev_xx = std::abs(lam_star[0][0] - ref_harmonic) /
                        ref_harmonic;
  const double dev_yy = std::abs(lam_star[1][1] - ref_arithmetic) /
                        ref_arithmetic;
  if (alouette_examples::is_rank0()) {
    print_matrix(lam_star);
    std::printf("   lambda*_xx = %.17g  vs harmonic   %.17g  "
                "(rel dev %.3e)\n",
                lam_star[0][0], ref_harmonic, dev_xx);
    std::printf("   lambda*_yy = %.17g  vs arithmetic %.17g  "
                "(rel dev %.3e)\n",
                lam_star[1][1], ref_arithmetic, dev_yy);
    std::printf("   off-diagonal (a laminate carries no shear coupling): "
                "%.3e  %.3e\n",
                lam_star[0][1], lam_star[1][0]);
  }

  // ==========================================================================
  // Fixture 2: Willot's disk, radius 64 sqrt(0.25/pi) at (32, 32),
  // contrast 100.
  // ==========================================================================
  alouette::Field<double> lambda_disk("lambda_disk", local_nx, local_ny);
  fill_disk(lambda_disk, low[0], low[1]);

  // The MEASURED inclusion fraction: the radius is not voxel-aligned, so the
  // grid's fraction is 1033/4096 = 0.252197..., not 0.25 exactly. The bounds
  // are evaluated with the measured one -- the reference must be derived from
  // the same bookkeeping as the thing measured.
  const int n_incl = global_count_equal(lambda_disk, kDiskLam2);
  const double f2 = static_cast<double>(n_incl) /
                    (static_cast<double>(kNx) * static_cast<double>(kNy));
  const double f1 = 1.0 - f2;

  // 2D Hashin-Shtrikman bounds (design note section 3(e)): lam1 < lam2,
  // d = 2, so
  //   HS- = lam1 + f2 / ( 1/(lam2-lam1) + f1/(d lam1) )
  //   HS+ = lam2 + f1 / ( 1/(lam1-lam2) + f2/(d lam2) )
  // With d = 1 both collapse to the harmonic mean and as d -> infinity both
  // tend to the arithmetic mean; using the wrong d widens the bracket
  // silently, which is the trap the design note calls out.
  constexpr double kDim = 2.0;
  const double hs_minus =
      kDiskLam1 +
      f2 / (1.0 / (kDiskLam2 - kDiskLam1) + f1 / (kDim * kDiskLam1));
  const double hs_plus =
      kDiskLam2 +
      f1 / (1.0 / (kDiskLam1 - kDiskLam2) + f2 / (kDim * kDiskLam2));

  alouette::thermal::ThermalCell disk_cell(grid, alouette::Runtime::mpi_comm(),
                                           lambda_disk);
  if (alouette_examples::is_rank0()) {
    std::printf("\n-- Fixture 2: Willot's disk, r = %.6f cells at "
                "(%.0f, %.0f), lam1 = %g, lam2 = %g (contrast %g)\n",
                disk_radius(), kDiskCenter, kDiskCenter, kDiskLam1, kDiskLam2,
                kDiskLam2 / kDiskLam1);
    std::printf("   measured voxel fraction: f2 = %d/%d = %.10g "
                "(analytic target %g; the radius is not voxel-aligned)\n",
                n_incl, kNx * kNy, f2, kDiskAreaFraction);
    std::printf("   2D Hashin-Shtrikman bounds (d = 2): HS- = %.10g  "
                "HS+ = %.10g\n",
                hs_minus, hs_plus);
    std::printf("   lambda0 (D4 midpoint of the extremes) = %g\n",
                disk_cell.lambda0());
  }

  double disk_star[2][2] = {{0.0, 0.0}, {0.0, 0.0}};
  for (int j = 0; j < 2; ++j) {
    std::array<double, 3> E{0.0, 0.0, 0.0};
    E[static_cast<std::size_t>(j)] = 1.0;
    load_solve_noisy(disk_cell, E, low[0], low[1], kEtaTolDisk,
                     (j == 0) ? "e_x" : "e_y");
    for (int i = 0; i < 2; ++i) {
      disk_star[i][j] = disk_cell.effective(i, j);
    }
  }

  const double asym =
      std::abs(disk_star[0][1] - disk_star[1][0]);
  if (alouette_examples::is_rank0()) {
    print_matrix(disk_star);
    std::printf("   lambda*_xx = %.10g in [HS-, HS+] = [%.10g, %.10g]: %s\n",
                disk_star[0][0], hs_minus, hs_plus,
                (disk_star[0][0] >= hs_minus && disk_star[0][0] <= hs_plus)
                    ? "yes"
                    : "NO");
    std::printf("   lambda*_yy = %.10g in [HS-, HS+] = [%.10g, %.10g]: %s\n",
                disk_star[1][1], hs_minus, hs_plus,
                (disk_star[1][1] >= hs_minus && disk_star[1][1] <= hs_plus)
                    ? "yes"
                    : "NO");
    std::printf("   symmetry: |lambda*_xy - lambda*_yx| = %.3e "
                "(self-adjointness, design note section 3(d))\n",
                asym);
  }

  // ---- 5. output (only when a directory was given) -------------------------
  // ONE frame of the disk fixture: lambda and the converged gradient of the
  // LAST solve (E = e_y). OutputSeries is the house writer and it takes
  // standalone fields -- this steady driver has no Model and no solver grid to
  // hand it, so the OutputGrid is built from the probe's slab origin. The
  // writer then picks .vti (serial) vs the .pvti mosaic (mpirun) by itself;
  // nothing here branches on np. `write(0.0)`: a steady solve has no time, the
  // timestamp is meaningless and the frame index is 0.
  if (!out_dir.empty()) {
    const alouette::SpectralGrid2D slab_grid(kNx, kNy, kLx, kLy, low[0],
                                             low[1]);
    alouette::OutputSeries out(out_dir, "thermal_cell",
                               alouette::output_grid(slab_grid),
                               alouette::Runtime::mpi_comm());
    out.add("lambda", lambda_disk);
    out.add("eps_x", disk_cell.gradient(0));
    out.add("eps_y", disk_cell.gradient(1));
    out.write(0.0);
    if (alouette_examples::is_rank0()) {
      std::printf("\n   wrote ONE frame:  %s\n", out.frame_path(0).c_str());
      std::printf("   collector:         %s   (paraview %s)\n",
                  out.collector_path().c_str(), out.collector_path().c_str());
      std::printf("   independent check: ./scripts/verify_vti.sh %s\n",
                  out_dir.c_str());
    }
  } else if (alouette_examples::is_rank0()) {
    std::printf("\n   no output directory given: nothing written "
                "(pass one as argv[1] for one frame of the disk)\n");
  }

  return 0;
}

}  // namespace

/**
 * \brief Example 12 entry point.
 *
 * Two paths, one dispatch: `--structure` routes to the Mérope voxel reader
 * (run_structure), anything else runs the analytic fixtures (run). Both are
 * inside the same try/catch, so a bad flag, an unreadable file or a bad
 * parameter is one clean message, never std::terminate.
 *
 * \param argc Argument count; forwarded to alouette::Runtime::init.
 * \param argv Argument vector. argv[1] is either an output directory or the
 *             first flag (`--structure`, `--coeffs`, `--phase-map`); see the
 *             usage line in the file header.
 * \return 0 on success, 1 if the run threw.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);

  int rc = 0;
  try {
    const Options opt = parse_args(argc, argv);
    rc = opt.structure.empty() ? run(opt) : run_structure(opt);
  } catch (const std::exception& e) {
    // Every failure path in alouette_core reports through exceptions; without
    // this catch a bad parameter aborts with std::terminate and hides the
    // message.
    std::fprintf(stderr, "thermal_cell: %s\n", e.what());
    rc = 1;
  }

  alouette::Runtime::finalize();
  return rc;
}
