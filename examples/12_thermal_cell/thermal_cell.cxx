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
 * M4 is not a time integrator. `alouette::homogenization::thermal::ThermalCell` solves the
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
 * The optional flags read a Merope voxelization -- or a grayscale PNG --
 * instead of the analytic fixtures: the example's own stated extension
 * point. `--structure` is dispatched BY EXTENSION, case-insensitively: a
 * `.vtk` goes through `alouette::voxel::read_structure` (the Merope
 * VTK-legacy reader) and a `.png` through `alouette::voxel::read_png_gray`
 * (the grayscale label image whose GRAY VALUE IS the phase id, design note
 * section 12); any other extension is refused up front, naming both readers
 * and their formats. The two readers produce the same `VoxelStructure`, so
 * everything downstream -- the map, the probe, fill_local, the solve, the
 * frames -- is shared and format-blind. The ids go through `--coeffs
 * <Coeffs.txt>` (line i = phase i, the AMITEX convention), `--phase-map
 * <map.json>` (explicit id/lambda pairs, which is how a `removeUnusedPhase`
 * Coeffs.txt -- an id map, not coefficients -- must be consumed) or
 * `--lambdas 0=1.0,1=50.0` (inline pairs, no file at all). Right after the
 * map, BOTH integral paths print the characteristics summary: the
 * dimensions, the scalar name (the bit-depth descriptor Gray8/Gray16 for a
 * PNG), the phase count, and each phase's surface fraction in decreasing
 * order (ties by ascending id), with the mapped lambda beside each row. The
 * grid is built FROM the file: L = n*dx per axis, because SPACING is the
 * file's authority (design note section 3) -- the stated (1, 1, 1) for a
 * PNG -- and a d-load sweep (2 or 3, from the file's own shape) then runs on
 * the loaded lambda(x). That path is PARALLEL: a probe backend tells each
 * rank its own box, and each rank fills its own slab through
 * voxel::fill_local -- np that does not divide the split extent (y for a 2D
 * file, z for a 3D one) is refused loudly on every rank. The reader
 * contracts are include/alouette/io/voxel.h and include/alouette/io/png.h;
 * the design authority is docs/DESIGN_VOXEL_INPUT.md.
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
 *   ./build/examples/thermal_cell --structure Zone.vtk --lambdas 0=1.0,1=50.0
 *   ./build/examples/thermal_cell --structure img.png --lambdas 0=1.0,255=10.0
 *       # gray = id: a grayscale label image, the same shared path
 *   OMP_NUM_THREADS=1 mpirun -np 4 ./build/examples/thermal_cell \
 *       --structure tests/reference/merope_zone64/Zone.vtk \
 *       --lambdas 0=1.0,1=50.0 out_merope_np4   # the real Merope file, parallel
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
#include "alouette/io/png.h"
#include "alouette/io/voxel.h"
#include "alouette/homogenization/thermal/ThermalCell.h"

// examples/support.h: the rank-0 guard and the global-reduction pattern.
#include "support.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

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

/// The characteristics summary's count column: the `        phase <id>:`
/// prefix is padded to this many characters, so every row's voxel count (and
/// therefore its percentage) starts at the same column whatever the id's
/// width. 22 fits the widest possible id (`phase 65535:` ends at 20).
constexpr std::size_t kSummaryCountColumn = 22;
/// Above this many phases in use the summary prints only the top rows: a
/// 4k image can carry hundreds of grays, and a wall of rows hides the shape
/// of the distribution instead of showing it.
constexpr std::size_t kSummaryPhaseLimit = 12;
/// The rows printed when the limit above is exceeded; the omitted ones are
/// summarised by a count and the lambda range over all phases in use.
constexpr std::size_t kSummaryTopRows = 10;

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
void perturb_iterate(alouette::homogenization::thermal::ThermalCell& cell, int gx0, int gy0,
                     int gz0, int Nx, int Ny, int Nz) {
  for (int a = 0; a < cell.d(); ++a) {
    alouette::Field<double>& eps = cell.gradient(a);
    const int nx = eps.extent(0);
    const int ny = eps.extent(1);
    const int nz = eps.extent(2);
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          // The z factor: EXACTLY 1.0 on a 2D slab (an explicit branch, so
          // the historical 2D noise -- and every number downstream of it --
          // is untouched); a genuinely 3D wave otherwise, so the noise moves
          // the iterate off the answer along every axis.
          const double zf =
              (Nz == 1)
                  ? 1.0
                  : std::sin(kTwoPi * static_cast<double>(gz0 + k) /
                             static_cast<double>(Nz));
          eps.host(i, j, k) +=
              kNoiseAmplitude *
              std::sin(kTwoPi * static_cast<double>(gx0 + i) /
                       static_cast<double>(Nx)) *
              std::cos(kTwoPi * static_cast<double>(gy0 + j) /
                       static_cast<double>(Ny)) *
              zf;
        }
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
 * \param gz0     Global z index of this rank's local k = 0 (0 on a 2D slab).
 * \param Nx      Global x extent (the noise's period along x).
 * \param Ny      Global y extent (the noise's period along y).
 * \param Nz      Global z extent (1 for 2D: the z factor is exactly 1.0).
 * \param eta_tol Convergence tolerance on the monitor eta.
 * \param label   Name of the loaded axis, for the printed line (e.g. "e_x").
 */
void load_solve_noisy(alouette::homogenization::thermal::ThermalCell& cell,
                      const std::array<double, 3>& E, int gx0, int gy0,
                      int gz0, int Nx, int Ny, int Nz, double eta_tol,
                      const char* label) {
  cell.set_applied_gradient(E);
  perturb_iterate(cell, gx0, gy0, gz0, Nx, Ny, Nz);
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
  const int nz = f.extent(2);
  // The k loop runs once on a 2D slab (nz = 1), so the accumulation order --
  // and therefore every historical 2D number -- is unchanged; on a 3D slab
  // it walks the planes in storage order.
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double v = f.host(i, j, k);
        local_sum += v;
        local_inv += 1.0 / v;
      }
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

/**
 * \brief Case-insensitive "does `path` end with `suffix`?" test.
 *
 * The `--structure` extension dispatch: `.png` and `.PNG` both select the
 * PNG reader. The suffix must be lowercase; the path's characters are
 * lowered one at a time through `std::tolower` with the `unsigned char`
 * cast the standard requires (passing a negative `char` is UB). The dispatch
 * is on the EXTENSION, not on the file's bytes: a misnamed file is a loud
 * extension refusal, never a guessed-and-misread structure.
 *
 * \param path   The argument to test.
 * \param suffix The lowercase suffix to compare against (e.g. ".png").
 * \return true when the last suffix.size() characters of path match,
 *         ignoring case.
 */
bool ends_with_ci(const std::string& path, const std::string& suffix) {
  if (path.size() < suffix.size()) {
    return false;
  }
  const std::size_t offset = path.size() - suffix.size();
  for (std::size_t i = 0; i < suffix.size(); ++i) {
    const char c = path[offset + i];
    const char lower = static_cast<char>(
        std::tolower(static_cast<unsigned char>(c)));
    if (lower != suffix[i]) {
      return false;
    }
  }
  return true;
}

/**
 * \brief Print one row of the characteristics summary.
 *
 * The row is
 * \verbatim
 *         phase <id>:    <count> voxels   <pct>%   lambda = <lambda>
 * \endverbatim
 * with the count column aligned at kSummaryCountColumn whatever the id's
 * width, and the `lambda =` column present only when the map covers the id
 * (on the production path every id in use IS covered -- fill_local threw
 * otherwise, D2 -- so the guard is the helper staying honest for any
 * caller, not a live branch).
 *
 * \param id    The phase id.
 * \param count Its voxel count.
 * \param total The total voxel count (the fraction's denominator).
 * \param map   The phase map (the lambda column's source).
 */
void print_phase_summary_row(std::uint16_t id, std::size_t count,
                             std::size_t total,
                             const alouette::voxel::PhaseMap& map) {
  std::string line =
      "        phase " + std::to_string(static_cast<unsigned>(id)) + ":";
  const std::size_t pad = (line.size() < kSummaryCountColumn)
                              ? kSummaryCountColumn - line.size()
                              : std::size_t{1};
  line.append(pad, ' ');
  line += std::to_string(count) + " voxels   ";
  std::printf("%s%.6f%%", line.c_str(),
              100.0 * static_cast<double>(count) /
                  static_cast<double>(total));
  if (map.covers(id)) {
    std::printf("   lambda = %g", map.at(id));
  }
  std::printf("\n");
}

/**
 * \brief The characteristics summary: what was read, and each phase's
 *        surface fraction, decreasingly ordered.
 *
 * The user requirement of design note section 12: right after reading, the
 * frontends print the dimensions, the scalar name (the bit depth's
 * descriptor: `Gray8`/`Gray16` for a PNG), the phase count, and every
 * phase's surface fraction in DECREASING order, with the mapped lambda
 * beside each row. The sort key is the VOXEL COUNT, not the floating-point
 * fraction: the denominator is the same for every row, so the two orders
 * coincide exactly and no roundoff can break a tie arbitrarily; equal counts
 * fall back to the ascending id (section 12's rule). With more than
 * kSummaryPhaseLimit phases in use only the top kSummaryTopRows rows print,
 * followed by the omitted count and the lambda range over ALL phases in use
 * (the same closing the VTK report always used for a large map).
 *
 * The header's wording follows the source: a PNG is reported in the image's
 * own frame (`WxH pixels`) because that is the user's summary's subject; a
 * VTK file keeps the voxel wording and does NOT repeat the dimensions, which
 * the structure print one line above already states. This function is
 * rank-0 only (the caller guards): every input is replicated data, so no
 * collective is involved.
 *
 * \param path The structure's path (named in the header line).
 * \param png  true when the structure came from read_png_gray (pixel
 *             wording); false for a VTK structure (voxel wording).
 * \param s    The structure (must be integral; every id in use must be
 *             covered by `map` -- fill_local has already enforced that on
 *             the production path).
 * \param map  The phase map (the lambda columns' source).
 */
void print_phase_summary(const std::string& path, bool png,
                         const alouette::voxel::VoxelStructure& s,
                         const alouette::voxel::PhaseMap& map) {
  std::map<std::uint16_t, std::size_t> counts;
  for (const std::uint16_t id : s.ids) {
    ++counts[id];
  }
  /// One summary row before sorting: the id and its voxel count.
  struct Row {
    /// The phase id.
    std::uint16_t id;
    /// How many voxels carry it.
    std::size_t count;
  };
  std::vector<Row> rows;
  rows.reserve(counts.size());
  for (const auto& entry : counts) {
    rows.push_back(Row{entry.first, entry.second});
  }
  std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) {
    if (a.count != b.count) {
      return a.count > b.count;  // decreasing surface fraction
    }
    return a.id < b.id;  // ties by ascending id (design note section 12)
  });

  if (png) {
    std::printf("   read %s: %dx%d pixels, %s, %zu phases in use\n",
                path.c_str(), s.nx, s.ny, s.scalar_name.c_str(), rows.size());
  } else {
    // The dims stay on the structure print above; repeating them here would
    // be noise (the note's "do not duplicate").
    std::printf("   read %s: %s, %zu phases in use\n", path.c_str(),
                s.scalar_name.c_str(), rows.size());
  }
  std::printf("   phase summary (decreasing surface fraction):\n");

  const std::size_t total = s.voxel_count();
  const bool truncated = rows.size() > kSummaryPhaseLimit;
  const std::size_t shown = truncated ? kSummaryTopRows : rows.size();
  for (std::size_t i = 0; i < shown; ++i) {
    print_phase_summary_row(rows[i].id, rows[i].count, total, map);
  }
  if (truncated) {
    std::printf("   ... %zu more phases\n", rows.size() - shown);
    // Over ALL phases in use, not only the shown rows: the range is the one
    // piece of information the truncation must not hide.
    double lam_lo = map.at(rows.front().id);
    double lam_hi = lam_lo;
    for (const Row& row : rows) {
      lam_lo = std::min(lam_lo, map.at(row.id));
      lam_hi = std::max(lam_hi, map.at(row.id));
    }
    std::printf("   lambda in [%.10g, %.10g] over all %zu phases in use\n",
                lam_lo, lam_hi, rows.size());
  }
}

/// The command line: the output directory plus the optional structure input.
struct Options {
  /// Directory for the one-frame output (argv positional); empty = print only.
  std::string out_dir;
  /// The .vtk/.png structure to read INSTEAD of the analytic fixtures;
  /// empty = the example's historical behaviour, byte-for-byte.
  std::string structure;
  /// The Coeffs.txt (line i = phase i) for the structure's ids.
  std::string coeffs;
  /// The JSON phase map for the structure's ids.
  std::string phase_map;
  /// Inline id=lambda pairs for the structure's ids (e.g. "0=1.0,1=50.0") --
  /// the no-file map source.
  std::string lambdas;
};

/**
 * \brief Parse the command line.
 *
 * The grammar is the design note's (section 3) plus the inline map source:
 * \verbatim
 *   thermal_cell [out_dir] [--structure file.vtk|file.png
 *                 [--coeffs Coeffs.txt | --phase-map map.json |
 *                  --lambdas 0=1.0,1=50.0]]
 * \endverbatim
 * Without `--structure` nothing changes: the two analytic fixtures run and
 * print exactly what they always printed. The structure's extension selects
 * the reader (`.vtk` or `.png`, case-insensitively; anything else is refused
 * in run_structure, naming both readers). `--coeffs`, `--phase-map` and
 * `--lambdas` are mutually exclusive (all three define the same id -> lambda
 * table) and all require `--structure`. Whether a map is needed at all
 * depends on the file's dtype and is decided in run_structure, where the
 * structure has been read (an id structure needs one -- there is no default
 * conductivity, D2 -- and a real-valued one refuses one, D4).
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
    } else if (arg == "--lambdas") {
      opt.lambdas = value("--lambdas");
    } else if (!arg.empty() && arg[0] == '-') {
      throw std::runtime_error(
          "unknown option '" + arg +
          "' (usage: thermal_cell [out_dir] [--structure file.vtk|file.png "
          "[--coeffs Coeffs.txt | --phase-map map.json | "
          "--lambdas 0=1.0,1=50.0]])");
    } else if (opt.out_dir.empty()) {
      opt.out_dir = arg;
    } else {
      throw std::runtime_error("more than one output directory given ('" +
                               opt.out_dir + "' and '" + arg + "')");
    }
  }
  const int n_maps = (opt.coeffs.empty() ? 0 : 1) +
                     (opt.phase_map.empty() ? 0 : 1) +
                     (opt.lambdas.empty() ? 0 : 1);
  if (n_maps > 1) {
    throw std::runtime_error(
        "--coeffs, --phase-map and --lambdas are mutually exclusive: all "
        "three define the same id -> lambda table");
  }
  if (opt.structure.empty() && n_maps != 0) {
    throw std::runtime_error(
        "--coeffs/--phase-map/--lambdas need --structure: without it the "
        "example runs its analytic fixtures");
  }
  return opt;
}

/**
 * \brief The structure path: read a Merope-format .vtk (or a grayscale .png
 *        label image), build lambda(x) from it, and sweep the d unit loads
 *        (2 or 3 -- the file's own shape).
 *
 * The extension selects the reader, case-insensitively: `.png` goes through
 * alouette::voxel::read_png_gray (gray value = phase id, design note section
 * 12), `.vtk` through read_structure; any other extension is refused up
 * front, naming both readers and their formats. The two produce the same
 * VoxelStructure, so everything below is format-blind.
 *
 * The file is the authority on the geometry: L = n*dx per axis, because
 * SPACING is what Merope writes (at its 6-significant-digit ostream
 * precision) and the derived L is printed; a PNG states (1, 1, 1). The grid,
 * the field, the cell, the probe and the output frames are all built from
 * the read structure -- nothing here assumes 64x64.
 *
 * PARALLEL and 2D/3D (the extension the previous revision documented as its
 * extension point): the slab layout comes from a PROBE BACKEND -- the
 * backend's inbox is the only authority on the decomposition -- and each rank
 * fills its own box through voxel::fill_local. A 2D grid splits y, a 3D one
 * splits z (the single-axis decomposition ThermalCell v1 supports); np that
 * does not divide the split extent is refused LOUDLY on every rank (a
 * replicated quantity: a rank that threw alone inside the collective cell
 * constructor would deadlock the others). The Python binding's slice proof
 * (`voxel.python_rank_invariance_{1,2,4}`) gates the same arithmetic.
 *
 * The phase map has three sources: `--coeffs` (the AMITEX Coeffs.txt, line i
 * = phase i), `--phase-map` (JSON pairs) and `--lambdas` (inline `id=lambda`
 * pairs on the command line -- the no-file form). An id structure needs one
 * (there is no default conductivity, D2); a real-valued structure refuses
 * all three (its payload IS the field, D4). Both integral paths print the
 * characteristics summary (dimensions, scalar name, phase count, and each
 * phase's surface fraction decreasingly ordered) at the phase-report
 * position; a real-valued structure has no phases and keeps the historical
 * prints only.
 *
 * \param opt The parsed command line (structure, map and output directory).
 * \return 0 on success.
 * \throws std::runtime_error On an unrecognised extension, an undecomposable
 *         np, a missing or inapplicable phase map; read_png_gray and
 *         read_structure throw on a malformed file; fill_local throws on an
 *         unmapped id (D2).
 */
int run_structure(const Options& opt) {
  // The extension dispatch (design note section 12). A wrong extension is
  // refused HERE, naming both readers -- never guessed from the file's bytes:
  // a misnamed file would otherwise be decoded by the wrong parser and could
  // silently produce a plausible-looking structure.
  const bool is_png = ends_with_ci(opt.structure, ".png");
  if (!is_png && !ends_with_ci(opt.structure, ".vtk")) {
    throw std::runtime_error(
        "unrecognised structure extension for '" + opt.structure +
        "': expected .vtk (the Merope VTK-legacy reader, "
        "alouette::voxel::read_structure) or .png (the grayscale PNG reader, "
        "alouette::voxel::read_png_gray); the extension test is "
        "case-insensitive");
  }
  const alouette::voxel::VoxelStructure s =
      is_png ? alouette::voxel::read_png_gray(opt.structure)
             : alouette::voxel::read_structure(opt.structure);
  const int d = (s.nz == 1) ? 2 : 3;

  // L = n*dx per axis: the file's SPACING is the authority (design note
  // section 3). Printed below, because everything downstream (grid, h,
  // output geometry) is derived from it.
  const double lx = static_cast<double>(s.nx) * s.dx;
  const double ly = static_cast<double>(s.ny) * s.dy;
  const double lz = static_cast<double>(s.nz) * s.dz;

  // The map is required for an id structure (no default conductivity, D2) and
  // refused for a real-valued one (its payload IS the field, D4).
  const bool have_map =
      !opt.coeffs.empty() || !opt.phase_map.empty() || !opt.lambdas.empty();
  if (s.integral && !have_map) {
    throw std::runtime_error(
        "the structure carries unsigned_short ids, so it needs one of "
        "--coeffs <Coeffs.txt>, --phase-map <map.json> or "
        "--lambdas <id=lambda,...>: there is no default conductivity "
        "(design note D2)");
  }
  if (!s.integral && have_map) {
    throw std::runtime_error(
        "the structure carries real SCALARS (float/double): the payload IS "
        "the conductivity field (design note D4), so --coeffs/--phase-map/"
        "--lambdas do not apply");
  }
  alouette::voxel::PhaseMap map;
  std::string map_path;
  if (!opt.coeffs.empty()) {
    map = alouette::voxel::PhaseMap::from_coeffs(opt.coeffs);
    map_path = opt.coeffs;
  } else if (!opt.phase_map.empty()) {
    map = alouette::voxel::PhaseMap::from_json(opt.phase_map);
    map_path = opt.phase_map;
  } else if (!opt.lambdas.empty()) {
    // The inline form: "0=1.0,1=50.0" -> define(0, 1.0), define(1, 50.0).
    // Split on ',', then each token on '='; anything else is refused at the
    // cause rather than silently skipped.
    map_path = "inline --lambdas";
    std::size_t pos = 0;
    while (pos <= opt.lambdas.size()) {
      const std::size_t comma = opt.lambdas.find(',', pos);
      const std::string token = opt.lambdas.substr(
          pos, (comma == std::string::npos) ? std::string::npos : comma - pos);
      if (!token.empty()) {
        const std::size_t eq = token.find('=');
        if (eq == std::string::npos || eq == 0 || eq + 1 >= token.size()) {
          throw std::runtime_error(
              "--lambdas expects id=lambda pairs (e.g. \"0=1.0,1=50.0\"); "
              "got '" + token + "'");
        }
        const long long id = std::stoll(token.substr(0, eq));
        if (id < 0 || id > 0xFFFF) {
          throw std::runtime_error("--lambdas: phase id '" + token +
                                   "' is not a 16-bit id");
        }
        map.define(static_cast<std::uint16_t>(id),
                   std::stod(token.substr(eq + 1)));
      }
      if (comma == std::string::npos) {
        break;
      }
      pos = comma + 1;
    }
    if (map.size() == 0) {
      throw std::runtime_error("--lambdas: no pairs given (e.g. "
                               "\"0=1.0,1=50.0\")");
    }
  }

  // np: the split is y for a 2D grid, z for a 3D one (the single-axis
  // decomposition ThermalCell v1 supports). np that does not divide the
  // split extent is a replicated refusal -- every rank throws, none enters
  // the collective constructor alone.
  int rank = 0;
  int np = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &np);
  const int split_extent = (d == 2) ? s.ny : s.nz;
  if (split_extent % np != 0) {
    throw std::runtime_error(
        "np = " + std::to_string(np) + " does not divide the " +
        ((d == 2) ? std::string("y") : std::string("z")) + " extent " +
        std::to_string(split_extent) +
        ": the uniform single-axis split (rank r owns " +
        ((d == 2) ? std::string("rows [r*") : std::string("planes [r*")) +
        std::to_string(split_extent / np) + ", (r+1)*" +
        std::to_string(split_extent / np) + ")) does not apply; refusing "
        "loudly on every rank");
  }

  if (alouette_examples::is_rank0()) {
    std::printf("thermal_cell: structure input, %dx%dx%d voxels, "
                "dx/dy/dz = %g/%g/%g, SCALARS \"%s\" (%s), d = %d\n",
                s.nx, s.ny, s.nz, s.dx, s.dy, s.dz, s.scalar_name.c_str(),
                s.integral ? "unsigned_short ids" : "real values", d);
    std::printf("   domain from the file (SPACING is the authority): "
                "Lx = %d * %g = %.17g, Ly = %d * %g = %.17g\n",
                s.nx, s.dx, lx, s.ny, s.dy, ly);
    if (d == 3) {
      std::printf("                             Lz = %d * %g = %.17g\n",
                  s.nz, s.dz, lz);
    }
    std::printf("   the file's voxels ARE the solver's cells; solving on "
                "%d rank(s)\n",
                np);
  }

  // The slab layout from a PROBE BACKEND: the backend's inbox is the only
  // authority on the decomposition, so the fill cannot disagree with the
  // solver about where this rank's box is.
  auto probe = alouette::make_heffte_backend_c2c(
      s.nx, s.ny, (d == 2) ? 1 : s.nz, alouette::Runtime::mpi_comm());
  const std::array<int, 3> low = probe->inbox_low();
  const std::array<int, 3> high = probe->inbox_high();
  const int local_nx = high[0] - low[0] + 1;
  const int local_ny = high[1] - low[1] + 1;
  const int local_nz = high[2] - low[2] + 1;

  // The field IS the slab (the m4 pattern: local extents from the probe).
  alouette::Field<double> lambda("lambda_structure", local_nx, local_ny,
                                 local_nz);
  if (s.integral) {
    alouette::voxel::fill_local(s, map, low[0], low[1], low[2], lambda);
  } else {
    alouette::voxel::fill_local(s, low[0], low[1], low[2], lambda);
  }

  // The characteristics summary, at the phase-report position and after
  // fill_local: the unmapped-id refusal has already fired on the production
  // path (D2), so every map lookup inside is covered by construction. Only
  // the integral path has phases: a real-valued structure IS the field (D4)
  // and has no table to report.
  if (s.integral && alouette_examples::is_rank0()) {
    std::printf("   phase map: %s (%zu phases)\n", map_path.c_str(),
                map.size());
    print_phase_summary(opt.structure, is_png, s, map);
  }

  // The grid carries the global extents AND this rank's origin: the origin
  // is what the output pieces' extents are built from.
  const alouette::SpectralGrid grid =
      (d == 2)
          ? alouette::SpectralGrid(s.nx, s.ny, lx, ly, low[0], low[1])
          : alouette::SpectralGrid(s.nx, s.ny, s.nz, lx, ly, lz, low[0],
                                   low[1], low[2]);
  if (alouette_examples::is_rank0()) {
    std::printf("   solver: WillotFD Green operator, harmonic faces, "
                "lambda0 = midpoint of the extremes (D4), Anderson AA(5)\n");
    std::printf("   this rank's slab: %d x %d x %d cells, local origin "
                "(x0 = %d, y0 = %d, z0 = %d)\n",
                local_nx, local_ny, local_nz, low[0], low[1], low[2]);
  }

  // The file's own bracket: the Wiener interval [1/<1/lambda>, <lambda>]
  // contains every diagonal entry of lambda* for ANY microstructure, so it
  // is the reference an arbitrary file can be held to (there is no analytic
  // target). Recomputed from the SAME array the solver sees.
  double lam_mean = 0.0;
  double lam_inv_mean = 0.0;
  global_lambda_means(
      lambda,
      static_cast<double>(s.nx) * static_cast<double>(s.ny) *
          static_cast<double>(s.nz),
      lam_mean, lam_inv_mean);
  const double wiener_lo = 1.0 / lam_inv_mean;
  const double wiener_hi = lam_mean;

  alouette::homogenization::thermal::ThermalCell cell(grid, alouette::Runtime::mpi_comm(),
                                      lambda);
  if (alouette_examples::is_rank0()) {
    std::printf("   Wiener bracket from the voxel array: "
                "harmonic = %.10g  arithmetic = %.10g\n",
                wiener_lo, wiener_hi);
    std::printf("   lambda0 (D4 midpoint of the extremes) = %g\n",
                cell.lambda0());
  }

  // The frames (when an output directory was given): ONE PER LOAD, so
  // ParaView can flip through the d responses. The series borrows the
  // fields, and write() reads them at call time -- the lambda field is the
  // microstructure, the eps fields are THAT solve's iterate.
  // Constructed ONLY when an output directory was given: an OutputSeries
  // creates its directory and collector as a side effect of construction, so
  // an always-built series would leave a stray empty .pvd beside a print-only
  // run (caught by the Python-mirror extension's review).
  const bool have_out = !opt.out_dir.empty();
  std::unique_ptr<alouette::OutputSeries> out;
  if (have_out) {
    out = std::unique_ptr<alouette::OutputSeries>(new alouette::OutputSeries(
        opt.out_dir, "thermal_cell", alouette::output_grid(grid),
        alouette::Runtime::mpi_comm()));
    out->add("lambda", lambda);
    out->add("eps_x", cell.gradient(0));
    out->add("eps_y", cell.gradient(1));
    if (d == 3) {
      out->add("eps_z", cell.gradient(2));
    }
  }

  double star[3][3] = {{0.0, 0.0, 0.0},
                       {0.0, 0.0, 0.0},
                       {0.0, 0.0, 0.0}};
  static const char* kAxisNames[3] = {"e_x", "e_y", "e_z"};
  static const char* kDiagNames[3] = {"xx", "yy", "zz"};
  for (int j = 0; j < d; ++j) {
    std::array<double, 3> E{0.0, 0.0, 0.0};
    E[static_cast<std::size_t>(j)] = 1.0;
    load_solve_noisy(cell, E, low[0], low[1], low[2], s.nx, s.ny, s.nz,
                     kEtaTolStructure, kAxisNames[j]);
    for (int i = 0; i < d; ++i) {
      star[i][j] = cell.effective(i, j);
    }
    if (have_out) {
      out->write(static_cast<double>(j));
    }
  }

  if (alouette_examples::is_rank0()) {
    std::printf("   lambda* =\n");
    for (int i = 0; i < d; ++i) {
      std::printf("             [");
      for (int j = 0; j < d; ++j) {
        std::printf(" %s%.10g", (j == 0) ? "" : "  ", star[i][j]);
      }
      std::printf(" ]\n");
    }
    for (int i = 0; i < d; ++i) {
      std::printf("   lambda*_%s = %.10g in [%.10g, %.10g]: %s\n",
                  kDiagNames[i], star[i][i], wiener_lo, wiener_hi,
                  (star[i][i] >= wiener_lo && star[i][i] <= wiener_hi)
                      ? "yes"
                      : "NO");
    }
    double asym = 0.0;
    for (int i = 0; i < d; ++i) {
      for (int j = 0; j < d; ++j) {
        asym = std::max(asym, std::abs(star[i][j] - star[j][i]));
      }
    }
    std::printf("   symmetry: max|lambda*_ij - lambda*_ji| = %.3e "
                "(self-adjointness, design note section 3(d))\n",
                asym);
  }

  if (have_out) {
    if (alouette_examples::is_rank0()) {
      std::printf("\n   wrote %d frame(s), one per load:  %s\n", d,
                  out->frame_path(0).c_str());
      std::printf("   collector:         %s   (paraview %s)\n",
                  out->collector_path().c_str(),
                  out->collector_path().c_str());
      std::printf("   independent check: ./scripts/verify_vti.sh %s\n",
                  opt.out_dir.c_str());
    }
  } else if (alouette_examples::is_rank0()) {
    std::printf("\n   no output directory given: nothing written "
                "(pass one as a positional argument for one frame per "
                "load)\n");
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

  alouette::homogenization::thermal::ThermalCell lam_cell(grid, alouette::Runtime::mpi_comm(),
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
    load_solve_noisy(lam_cell, E, low[0], low[1], 0, kNx, kNy, 1,
                     kEtaTolLaminate, (j == 0) ? "e_x" : "e_y");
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

  alouette::homogenization::thermal::ThermalCell disk_cell(grid, alouette::Runtime::mpi_comm(),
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
    load_solve_noisy(disk_cell, E, low[0], low[1], 0, kNx, kNy, 1,
                     kEtaTolDisk, (j == 0) ? "e_x" : "e_y");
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
 * Two paths, one dispatch: `--structure` routes to the structure reader
 * (run_structure: the Mérope VTK-legacy reader or the grayscale-PNG reader,
 * by extension), anything else runs the analytic fixtures (run). Both are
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
