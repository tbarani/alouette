// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file mechanics_cell.cxx
 * \brief Example 13: the M5 steady elastic cell problem -- a two-phase disk
 *        homogenized over the five 2D generalized-plane-strain unit loads,
 *        optionally with the same solve driven by an MFront/MGIS behaviour
 *        (`--mgis <lib>:<behaviour>`).
 * \author Tommaso Barani
 *
 * WHAT THIS SHOWS
 * ---------------
 * M5 is not a time integrator either. `alouette::homogenization::mechanics::
 * MechanicsCell` solves the STEADY periodic tensor cell problem
 *
 * \verbatim
 *   div( C(x) : eps(x) ) = 0 ,   <eps> = E ,
 *   C*_{ij,kl} = < sigma_ij >   for the applied unit strain load E = e_kl ,
 * \endverbatim
 *
 * on the same c2c pencil-decomposed grid as the rest of the code (2D is
 * Nz = 1, with the generalized-plane-strain component set: all six TFEL
 * components are carried, eps_zz is pinned to zero, and at kz = 0 the
 * in-plane {xx, yy, xy} and anti-plane {xz, yz} blocks decouple), by the
 * direct Lippmann-Schwinger fixed point in STRAIN form
 *
 * \verbatim
 *   sigma^k   = C(x) : eps^k                    (the local law, pointwise)
 *   tau^k     = sigma^k - C0 : eps^k            (the polarisation)
 *   eps^{k+1} = E - G'0 * tau^k                 (one FFT pair)
 * \endverbatim
 *
 * accelerated by core::Anderson AA(5) on the fixed-point residual. The Green
 * operator is Willot's HEX1 (the exact inverse of the 7-point scheme, so the
 * fixed point IS the discrete network); the reference C0 is the
 * per-component midpoint of the voxel extremes (design note D4); the
 * stopping monitor is the SPECTRAL stress divergence (physical units,
 * kind-independent). There is no dealiasing: the fixed point IS the
 * definition of the discrete problem (D5).
 *
 * The seven-step skeleton of examples/README.md is kept where it applies and
 * says so where it does not:
 *
 *   1. model    N/A in the JSON sense -- the "model" here is the stiffness
 *               field C(x). The built-in path takes per-voxel (lambda, mu)
 *               fields; the `--mgis` path takes a LocalLaw implementation
 *               (materials::MgisLaw) that evaluates the stress per voxel
 *               from a compiled MFront behaviour. Neither is a codegen free
 *               energy and no JSON is involved.
 *   2. grid     the GLOBAL box, SpectralGrid2D(64, 64, 64, 64), h = 1.
 *   3. solver   MechanicsCell(grid, comm, lambda, mu): WillotHEX1 operator,
 *               midpoint reference, Anderson on. It owns its own FFT backend
 *               (as the integrator and the M4 ThermalCell do) and does NOT
 *               touch time/.
 *   4. initial state  set_applied_strain(E) resets the iterate to eps = E; a
 *               deterministic zero-mean perturbation then puts it OFF the
 *               answer, so the iteration has to FIND the solution (the
 *               noisy-iterate discipline every m5 gate uses).
 *   5. output   N/A: this example prints and writes no files. There is no
 *               time axis to write frames along, and the interesting object
 *               is the 6x6 table, which ParaView cannot show.
 *   6. time loop  N/A -- solve(max_iter, eta_tol) runs the fixed-point
 *               iteration until the monitor reaches eta_tol.
 *   7. final report  the 6x6 C*, the per-load convergence evidence, and --
 *               under `--mgis` -- the two tables side by side with their
 *               entry-wise differences and worst deviation.
 *
 * THE FIXTURE
 * -----------
 * A two-phase disk on 64x64 cells, the m5 characterization fixture: radius
 * `64 sqrt(0.25/pi)` cells centred (32, 32), the cell-CENTRE raster rule, and
 * the Willot phase table (lambda, mu) = (0.4, 0.4) / (4, 4) -- nu = 0.25 on
 * both phases, contrast 10. The raster realises 1020/4096 inclusion voxels,
 * which the example MEASURES (a global reduction) and prints rather than
 * claiming the nominal 25 % (the reference must come from the same
 * bookkeeping as the thing measured). The five unit loads are the 2D
 * generalized plane-strain set {xx, yy, xy, xz, yz}; the zz load is refused
 * by the driver (eps_zz == 0 is a constraint, not an unknown).
 *
 * THE `--mgis` PATH
 * -----------------
 * The same fixture is solved a second time through
 * `alouette::materials::MgisLaw`: one MFront behaviour library, one MGIS
 * manager whose integration points ARE the slab's voxels (1:1, borrowed
 * buffers), driven through the LocalLaw seam. The (lambda, mu) phases are
 * converted per voxel to the Elasticity behaviour's material properties,
 * `YoungModulus` and `PoissonRatio` (`young = mu (3 lambda + 2 mu)/(lambda +
 * mu)`, `nu = lambda/(2 (lambda + mu))` -- both phases have nu = 0.25), and
 * the solve runs under the Tridimensional hypothesis, which on a 2D slab is
 * the generalized-plane-strain carrier the cell uses (the anti-plane loads
 * stay expressible; MGIS's PlaneStrain conjecture cannot carry them and is
 * refused by the adapter). The pseudo-time step is 1 (the behaviour is
 * rate-independent) and the Temperature external state variable is a
 * constant 293.15 K (MFront declares it on every behaviour; MGIS throws at
 * the first integration without it).
 *
 * C0 is EXPLICIT on the law path and pinned to the same midpoint the direct
 * path derives automatically (a law has no voxel moduli to read one from,
 * design note D4): with both paths on the same reference, the two tables
 * differ by floating-point only, and the example prints their entry-wise
 * difference with its worst value. Both paths run the SAME fixture and the
 * SAME deterministic perturbation, so the comparison is a test of the law,
 * not of the starting point.
 *
 * UNDER `ALOUETTE_WITH_MGIS=OFF`
 * -----------------------------
 * `--mgis` is REFUSED with a message naming the flag and the build option,
 * the built-in path runs unchanged, and the process exits 0: the refusal is
 * informative, not an error (design note D10/D14 -- the frontend exists in
 * both builds, the behaviour path only in the ON one). A MALFORMED
 * `<lib>:<behaviour>` value is a usage error in EITHER build and exits 2.
 *
 * SPMD SAFETY AT ANY np
 * ---------------------
 * The cell builds its own FFT backend internally, so where this rank's slab
 * is cannot be asked before construction. The factory below is the one the
 * cell itself uses, and for fixed (extents, communicator) it is
 * deterministic (`choose_proc_grid` + `split_world`), so a probe of the same
 * kind returns the decomposition the cell will build; the direct path's
 * constructor compares the fields' local extents with its own backend's box
 * and throws on a mismatch, so a drift is loud, never a silently misindexed
 * solve. Every value written into the slabs is a function of the GLOBAL
 * index (`low + local`), the perturbation is a function of the global index,
 * and the reduction (the inclusion count) is one MPI_Allreduce over the full
 * grid -- house rule 8. The 2D ceiling is np <= min(Nx, Ny) = 64.
 *
 * RUN IT
 * ------
 * \verbatim
 *   ./build/examples/mechanics_cell
 *   ./build/examples/mechanics_cell --mgis \
 *       $PWD/build/behaviours/Elasticity/src/libBehaviour.so:Elasticity
 *   OMP_NUM_THREADS=1 mpirun -np 4 ./build/examples/mechanics_cell
 * \endverbatim
 * The behaviour name is the one declared inside the library (Elasticity),
 * and the library path is whatever mfront wrote -- the build tree's
 * `build/behaviours/<Name>/src/` (design note D11, the absolute-path
 * discovery). If the loader cannot find the MFront/MGIS shared objects,
 * prefix `LD_LIBRARY_PATH=$PWD/.spack-env/view/lib` (same D11 note).
 *
 * The gated versions of the same solves are `tests/test_m5_*.cxx` (ctest
 * entries `m5.*`, plus `m5.mgis_elastic` under ALOUETTE_WITH_MGIS=ON): this
 * example prints, the tests assert.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/FftBackend.h"
#include "alouette/homogenization/mechanics/GreenOperator.h"
#include "alouette/homogenization/mechanics/LocalLaw.h"
#include "alouette/homogenization/mechanics/MechanicsCell.h"

#ifdef ALOUETTE_HAVE_MGIS
#include "alouette/materials/MgisLaw.h"

#include <map>
#endif

// examples/support.h: the rank-0 guard and the global-reduction pattern.
#include "support.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <string>

namespace {

/// Cells along x; the fixture lives on this grid.
constexpr int kNx = 64;
/// Cells along y.
constexpr int kNy = 64;
/// Domain length along x (h = 1 with kNx = 64).
constexpr double kLx = 64.0;
/// Domain length along y (h = 1 with kNy = 64).
constexpr double kLy = 64.0;

/// The disk fixture's target area fraction: pi r^2 = 0.25 Nx Ny.
constexpr double kDiskAreaFraction = 0.25;
/// The disk centre, in grid-index coordinates (the lattice centre, so the
/// cell-centre raster is exactly mirror-symmetric).
constexpr double kDiskCenter = 32.0;
/// First Lame coefficient of the matrix phase (Willot's nu = 0.25 table:
/// lambda == mu, which the mgis conversion turns into E = 1, nu = 0.25).
constexpr double kMatrixLambda = 0.4;
/// Shear modulus of the matrix phase.
constexpr double kMatrixMu = 0.4;
/// First Lame coefficient of the inclusion phase (contrast 10).
constexpr double kInclusionLambda = 4.0;
/// Shear modulus of the inclusion phase.
constexpr double kInclusionMu = 4.0;

/// The explicit C0 lambda of the `--mgis` path (D4: a law has no voxel
/// moduli to read a midpoint from), pinned to the same midpoint the direct
/// path derives automatically: 0.5 * (0.4 + 4.0) = 2.2.
constexpr double kC0Lambda = 0.5 * (kMatrixLambda + kInclusionLambda);
/// The explicit C0 mu of the `--mgis` path; the same rule.
constexpr double kC0Mu = 0.5 * (kMatrixMu + kInclusionMu);

/// The MGIS pseudo-time step: 1, because the Elasticity behaviour is
/// rate-independent (the adapter refuses to default a time step, so the
/// frontend states it).
constexpr double kMgisTimeStep = 1.0;
/// The Temperature external state variable MGIS requires on every
/// behaviour, written on every voxel (a constant).
constexpr double kMgisTemperature = 293.15;

/// pi; a local constant because strict -std=c++20 has no M_PI.
constexpr double kPi = 3.14159265358979323846;
/// 2 pi; same reason.
constexpr double kTwoPi = 6.283185307179586;

/// Convergence tolerance on the monitor eta (the m5 disk gates'
/// pre-registered value; the monitor is 1/length-dimensional and h = 1
/// here, so tolerances are quoted as h = 1 numbers).
constexpr double kEtaTol = 1e-8;
/// Outer-iteration budget per solve (the m5 gates' value; the disk fixture
/// converges far below it).
constexpr int kMaxIter = 20000;

/// Amplitude of the deterministic perturbation of the initial iterate (the
/// m5 fixtures' amplitude): large enough that a clean start cannot be
/// mistaken for a converged solve.
constexpr double kNoiseAmplitude = 0.3;
/// The per-component phase step of the noise pattern (the m5 fixtures'
/// convention): 2 pi / 12, so the six components carry six distinct
/// single-mode patterns.
constexpr double kNoisePhaseStep = kTwoPi / 12.0;

/// The FFT kind of the probe backend. It MUST equal the kind the cell is
/// constructed with -- the cell's own default, `FftKind::C2C`
/// (docs/DESIGN_R2C.md A5) -- because the probe's inbox is what the example
/// fills the modulus slabs from, and the cell's constructor checks those
/// slabs against its own box (a mismatch throws loudly, never a silent
/// reindex). Set this constant only together with an explicit `fft_kind`
/// argument on the cell.
constexpr alouette::FftKind kProbeFftKind = alouette::FftKind::C2C;

/// The five 2D generalized-plane-strain unit loads, in TFEL index order
/// (xx = 0, yy = 1, xy = 3, xz = 4, yz = 5): the zz load (2) is refused by
/// the driver, because eps_zz == 0 is the plane-strain constraint.
constexpr std::array<int, 5> kLoadComponents2d = {0, 1, 3, 4, 5};
/// The printed label of each unit load, in kLoadComponents2d order.
constexpr std::array<const char*, 5> kLoadLabels2d = {"e_xx", "e_yy", "e_xy",
                                                      "e_xz", "e_yz"};
/// The six TFEL component names, in index order, for the C* table's headers.
constexpr std::array<const char*, 6> kComponentNames = {"xx", "yy", "zz",
                                                        "xy", "xz", "yz"};
/// The zz column index. No 2D load exists for it, so its C* entries are
/// never written; the table prints `--` there instead of a stale number.
constexpr int kZzComponent = 2;

/**
 * \brief A command-line usage error: exit 2, distinct from a runtime
 *        failure.
 *
 * A malformed flag or an impossible flag combination is the USER's mistake
 * and is reported with exit 2; a behaviour library that fails to load, a
 * solve that throws, or any other runtime error keeps the house exit 1
 * (example 12's split, where the legacy flag errors stayed at 1). Both
 * paths print one clean message through the main() catch, never
 * std::terminate.
 */
class UsageError : public std::runtime_error {
 public:
  /**
   * \brief Construct from the refusal message.
   *
   * \param what The message, printed as `mechanics_cell: <what>`.
   */
  explicit UsageError(const std::string& what) : std::runtime_error(what) {}
};

/// The disk radius in cells: `Nx sqrt(0.25 / pi)` (Willot's 25 % fixture).
///
/// A function rather than a constexpr because `std::sqrt` is not constexpr
/// under -std=c++20.
///
/// \return The radius, in cells.
double disk_radius() {
  return static_cast<double>(kNx) * std::sqrt(kDiskAreaFraction / kPi);
}

/**
 * \brief Fill the (lambda, mu) slabs with the disk fixture, by GLOBAL index.
 *
 * The m5 raster convention (tests/reference/m5_fixtures.h): a voxel is
 * inclusion (phase 2) iff its CENTRE `(i + 0.5, j + 0.5)` lies within the
 * radius of `(32, 32)`. The radius is not voxel-aligned, so the realised
 * inclusion fraction is NOT the nominal 0.25 -- the example measures it.
 *
 * \param lambda      OUT: the per-voxel first Lame coefficient.
 * \param mu          OUT: the per-voxel shear modulus.
 * \param gx0         Global x index of this rank's local i = 0.
 * \param gy0         Global y index of this rank's local j = 0.
 */
void fill_disk(alouette::Field<double>& lambda, alouette::Field<double>& mu,
               int gx0, int gy0) {
  const double r2 = disk_radius() * disk_radius();
  const int nx = lambda.extent(0);
  const int ny = lambda.extent(1);
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      const double dx = (static_cast<double>(gx0 + i) + 0.5) - kDiskCenter;
      const double dy = (static_cast<double>(gy0 + j) + 0.5) - kDiskCenter;
      const bool inside = (dx * dx + dy * dy) <= r2;
      lambda.host(i, j) = inside ? kInclusionLambda : kMatrixLambda;
      mu.host(i, j) = inside ? kInclusionMu : kMatrixMu;
    }
  }
}

/**
 * \brief Global count of the voxels holding exactly `value`.
 *
 * The inclusion fraction that the example prints must be the one the GRID
 * realises, not the nominal target: the disk radius is not voxel-aligned,
 * so the two differ in the third decimal. The comparison is exact on
 * purpose -- every inclusion cell was assigned the same constant, so
 * `==` is a well-defined test (not an epsilon question).
 *
 * COLLECTIVE: every rank must call this.
 *
 * \param f     The per-voxel field (a 2D slab here).
 * \param value The value to count (the inclusion's shear modulus).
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
 * \brief Add the deterministic perturbation to every strain component.
 *
 * `eps_a(i, j) += A sin(2 pi (gx0+i)/Nx + a (2 pi/12)) cos(2 pi (gy0+j)/Ny)`
 * with A = kNoiseAmplitude. Zero mean and periodic, so it moves the iterate
 * OFF the flat start without disturbing the k = 0 bookkeeping
 * (`<eps> = E`). Call AFTER `set_applied_strain()`, which resets the
 * iterate to eps = E and clears the Anderson history; the phase step gives
 * the six components six distinct single-mode patterns (the m5 fixture
 * convention).
 *
 * The perturbation is a function of the GLOBAL index for the usual reason:
 * a local-index formula would give every rank the same wave and the run
 * would silently change with np.
 *
 * \param cell The solver; its six non-const `strain(a)` views are perturbed.
 * \param gx0  Global x index of this rank's local i = 0.
 * \param gy0  Global y index of this rank's local j = 0.
 * \param Nx   Global x extent (the noise's period along x).
 * \param Ny   Global y extent (the noise's period along y).
 */
void perturb_iterate(alouette::homogenization::mechanics::MechanicsCell& cell,
                     int gx0, int gy0, int Nx, int Ny) {
  for (int a = 0; a < alouette::homogenization::mechanics::kStrainComponents;
       ++a) {
    alouette::Field<double>& eps = cell.strain(a);
    const int nx = eps.extent(0);
    const int ny = eps.extent(1);
    const double phase = static_cast<double>(a) * kNoisePhaseStep;
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        eps.host(i, j) +=
            kNoiseAmplitude *
            std::sin(kTwoPi * static_cast<double>(gx0 + i) /
                         static_cast<double>(Nx) +
                     phase) *
            std::cos(kTwoPi * static_cast<double>(gy0 + j) /
                     static_cast<double>(Ny));
      }
    }
  }
}

/**
 * \brief The printed name of a Green operator kind.
 *
 * \param kind The operator kind (the cell's own report).
 * \return "WillotHEX1" or "Continuum".
 */
const char* operator_name(
    alouette::homogenization::mechanics::GreenOperatorKind kind) {
  switch (kind) {
    case alouette::homogenization::mechanics::GreenOperatorKind::WillotHEX1:
      return "WillotHEX1";
    case alouette::homogenization::mechanics::GreenOperatorKind::Continuum:
      return "Continuum";
  }
  return "unknown";
}

/**
 * \brief Apply a unit load, perturb the iterate, solve, and print the
 *        outcome.
 *
 * Order matters: `set_applied_strain()` resets eps to E and clears the
 * Anderson history, so the perturbation must follow it. The solve is
 * collective over the communicator (FFT pairs and global reductions), so
 * EVERY rank calls this function; only the printf is rank-0-guarded.
 *
 * \param cell      The solver (the load's C* column lands in its
 *                  `mean_stress`).
 * \param component The unit load's TFEL index (the zz load is refused by
 *                  the driver).
 * \param gx0       Global x index of this rank's local i = 0.
 * \param gy0       Global y index of this rank's local j = 0.
 * \param Nx        Global x extent (the noise's period along x).
 * \param Ny        Global y extent (the noise's period along y).
 * \param eta_tol   Convergence tolerance on the monitor eta.
 * \param label     Name of the loaded component, for the printed line.
 */
void run_load(alouette::homogenization::mechanics::MechanicsCell& cell,
              int component, int gx0, int gy0, int Nx, int Ny, double eta_tol,
              const char* label) {
  std::array<double, alouette::homogenization::mechanics::kSymComponents> E{};
  E[static_cast<std::size_t>(component)] = 1.0;
  cell.set_applied_strain(E);
  perturb_iterate(cell, gx0, gy0, Nx, Ny);
  const bool converged = cell.solve(kMaxIter, eta_tol);
  if (alouette_examples::is_rank0()) {
    std::printf("   load E = %-4s  iterations = %-6d  eta = %.3e  "
                "converged = %s\n",
                label, cell.iterations(), cell.residual(),
                converged ? "yes" : "no");
  }
}

/**
 * \brief Sweep the five 2D unit loads and assemble the measured C*.
 *
 * One `solve()` writes ONE column of the effective stiffness: for the
 * applied unit load along component kl, `mean_stress(ij)` holds
 * `C*_{ij,kl} = <sigma_ij>`. The matrix is assembled from the cell after
 * each solve, so the table and the printed per-load evidence describe the
 * same solves.
 *
 * COLLECTIVE: every rank must call this (each load's solve is).
 *
 * \param cell    The solver (reused across loads; a fresh load resets the
 *                iterate and the accelerator history).
 * \param gx0     Global x index of this rank's local i = 0.
 * \param gy0     Global y index of this rank's local j = 0.
 * \param Nx      Global x extent.
 * \param Ny      Global y extent.
 * \param eta_tol Convergence tolerance on the monitor eta.
 * \param cstar   OUT: the 6x6 measured stiffness; column kl is the load kl,
 *                and the zz column is left untouched (no 2D load exists
 *                for it).
 */
void sweep(alouette::homogenization::mechanics::MechanicsCell& cell, int gx0,
           int gy0, int Nx, int Ny, double eta_tol, double cstar[6][6]) {
  for (std::size_t l = 0; l < kLoadComponents2d.size(); ++l) {
    const int component = kLoadComponents2d[l];
    run_load(cell, component, gx0, gy0, Nx, Ny, eta_tol, kLoadLabels2d[l]);
    for (int ij = 0; ij < alouette::homogenization::mechanics::kStrainComponents;
         ++ij) {
      cstar[ij][component] = cell.mean_stress(ij);
    }
  }
}

/**
 * \brief Print a 6x6 C* table in the example's log form.
 *
 * Rows are the stress components, columns the unit strain loads, both in
 * the TFEL order (xx, yy, zz, xy, xz, yz). The zz column prints `--`: no 2D
 * load exists for it, so those entries are deliberately unwritten (a zero
 * there is the storage default, not a measurement). Rank-0 only (the caller
 * guards).
 *
 * \param c       The measured stiffness; c[ij][kl] = C*_{ij,kl}.
 * \param caption The table's title (the path that produced it).
 */
void print_cstar(const double c[6][6], const char* caption) {
  std::printf("   %s =\n", caption);
  std::printf("        %-6s", "load:");
  for (const char* name : kComponentNames) {
    std::printf("%15s", name);
  }
  std::printf("\n");
  for (int ij = 0; ij < alouette::homogenization::mechanics::kStrainComponents;
       ++ij) {
    std::printf("        %-6s", kComponentNames[static_cast<std::size_t>(ij)]);
    for (int kl = 0;
         kl < alouette::homogenization::mechanics::kStrainComponents; ++kl) {
      if (kl == kZzComponent) {
        std::printf("%15s", "--");
      } else {
        std::printf("%15.9g", c[ij][kl]);
      }
    }
    std::printf("\n");
  }
}

#ifdef ALOUETTE_HAVE_MGIS

/**
 * \brief Young's modulus from the (lambda, mu) pair (the isotropic
 *        relation the Elasticity behaviour's material properties need).
 *
 * `young = mu (3 lambda + 2 mu)/(lambda + mu)`. For the fixture's phases
 * this is exact: (0.4, 0.4) -> 1.0 and (4, 4) -> 10.0, the Willot table's
 * own E values.
 *
 * \param lambda The first Lame coefficient.
 * \param mu     The shear modulus.
 * \return Young's modulus.
 */
double lame_to_young(double lambda, double mu) {
  return mu * (3.0 * lambda + 2.0 * mu) / (lambda + mu);
}

/**
 * \brief Poisson's ratio from the (lambda, mu) pair.
 *
 * `nu = lambda/(2 (lambda + mu))`; both fixture phases give exactly 0.25
 * (the Willot convention), which is also the value the Elasticity
 * behaviour's anchors were verified with.
 *
 * \param lambda The first Lame coefficient.
 * \param mu     The shear modulus.
 * \return Poisson's ratio.
 */
double lame_to_poisson(double lambda, double mu) {
  return lambda / (2.0 * (lambda + mu));
}

/**
 * \brief Print the entry-wise comparison of the two measured C* tables.
 *
 * The direct path and the `--mgis` path solve the SAME fixture with
 * mathematically identical laws, so every entry must agree to the solve's
 * own tolerance (the monitor floor, kEtaTol). The function prints every
 * measured entry -- 6 stress rows x 5 load columns -- beside its
 * counterpart, then the worst absolute deviation and the deviation
 * normalised by the table's own scale (the dedicated-scheme dimensioning
 * the m5.symmetry gate uses: an absolute bound alone is meaningless when
 * the entries span orders of magnitude, and a pure relative bound is
 * ill-posed on the structural zeros). Rank-0 only (the caller guards).
 *
 * \param direct The direct path's measured stiffness.
 * \param mgis   The --mgis path's measured stiffness.
 */
void print_cstar_comparison(const double direct[6][6],
                            const double mgis[6][6]) {
  std::printf("   entry-wise comparison (direct vs --mgis; the 6 measured "
              "rows x 5 load columns):\n");
  std::printf("        %-10s %20s %20s %12s\n", "entry", "direct path",
              "--mgis path", "abs diff");
  double worst = 0.0;
  double scale = 0.0;
  for (int ij = 0; ij < alouette::homogenization::mechanics::kStrainComponents;
       ++ij) {
    for (std::size_t l = 0; l < kLoadComponents2d.size(); ++l) {
      const int kl = kLoadComponents2d[l];
      char name[16];
      std::snprintf(name, sizeof(name), "C*_%s,%s",
                    kComponentNames[static_cast<std::size_t>(ij)],
                    kComponentNames[static_cast<std::size_t>(kl)]);
      const double d = direct[ij][kl];
      const double m = mgis[ij][kl];
      const double diff = std::abs(m - d);
      worst = std::max(worst, diff);
      scale = std::max(scale, std::max(std::abs(d), std::abs(m)));
      std::printf("        %-10s %20.12g %20.12g %12.3e\n", name, d, m, diff);
    }
  }
  std::printf("   worst |C*_mgis - C*_direct| = %.3e; table scale (max |C*|) "
              "= %.12g\n",
              worst, scale);
  std::printf("   worst deviation / scale = %.3e  vs eta_tol = %g: %s\n",
              worst / scale, kEtaTol,
              (worst / scale <= kEtaTol) ? "within the solve tolerance"
                                         : "ABOVE the solve tolerance");
}

#endif  // ALOUETTE_HAVE_MGIS

/// The command line: the optional MFront/MGIS behaviour request.
struct Options {
  /// The `--mgis` value exactly as given (empty = not requested); printed in
  /// the OFF-build refusal, so the user sees what was ignored.
  std::string mgis_spec;
  /// The library path half of `mgis_spec` (the `<lib>` of `<lib>:<behaviour>`).
  std::string mgis_lib;
  /// The behaviour name half of `mgis_spec` (the `<behaviour>`).
  std::string mgis_behaviour;
};

/**
 * \brief Split a `<lib>:<behaviour>` spec at its LAST colon.
 *
 * The last colon, not the first: a library PATH may itself contain a colon
 * (mount points, Windows-style paths), while a behaviour NAME cannot, so
 * splitting at the right conserves the longer left-hand side. Both halves
 * must be non-empty -- `:Elasticity`, `lib.so:` and `lib.so` are all
 * refused here, at the cause, rather than travelling into the MGIS loader
 * as a nonsense path.
 *
 * \param spec      The raw value to split.
 * \param library   OUT: the library path half.
 * \param behaviour OUT: the behaviour name half.
 * \throws UsageError If the spec has no colon or an empty half.
 */
void parse_mgis_spec(const std::string& spec, std::string& library,
                     std::string& behaviour) {
  const std::size_t colon = spec.rfind(':');
  if (colon == std::string::npos || colon == 0 || colon + 1 >= spec.size()) {
    throw UsageError(
        "--mgis expects <library.so>:<behaviour> (e.g. "
        "/path/to/libBehaviour.so:Elasticity); got '" +
        spec + "'");
  }
  library = spec.substr(0, colon);
  behaviour = spec.substr(colon + 1);
}

/**
 * \brief Parse the command line.
 *
 * The grammar is
 * \verbatim
 *   mechanics_cell [--mgis <library.so>:<behaviour>]
 * \endverbatim
 * There is no positional argument: the example prints its tables and writes
 * no files (its stated scope), so an output directory has nothing to name.
 * A malformed `--mgis` value is refused here in EITHER build (grammar first,
 * feature second), so an OFF build diagnoses the same typo the ON build
 * would.
 *
 * \param argc Argument count (argv[0] is the program name).
 * \param argv Argument vector.
 * \return The parsed options.
 * \throws UsageError On an unknown option, a missing value, a repeated
 *         `--mgis`, a malformed `<lib>:<behaviour>` spec, or a positional
 *         argument.
 */
Options parse_args(int argc, char** argv) {
  Options opt;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--mgis") {
      if (i + 1 >= argc) {
        throw UsageError("--mgis needs its <library.so>:<behaviour> value");
      }
      if (!opt.mgis_spec.empty()) {
        throw UsageError("--mgis given twice ('" + opt.mgis_spec + "' and '" +
                         argv[i + 1] + "'): one behaviour per run");
      }
      opt.mgis_spec = argv[++i];
      parse_mgis_spec(opt.mgis_spec, opt.mgis_lib, opt.mgis_behaviour);
    } else if (!arg.empty() && arg[0] == '-') {
      throw UsageError("unknown option '" + arg +
                       "' (usage: mechanics_cell "
                       "[--mgis <library.so>:<behaviour>])");
    } else {
      throw UsageError(
          "unexpected positional argument '" + arg +
          "': mechanics_cell prints its tables and writes no files, so it "
          "takes no positional arguments (usage: mechanics_cell "
          "[--mgis <library.so>:<behaviour>])");
    }
  }
  return opt;
}

#ifdef ALOUETTE_HAVE_MGIS

/**
 * \brief The MFront/MGIS path: the same fixture through one MgisLaw, swept
 *        and printed beside the direct table.
 *
 * The behaviour library and name come from `--mgis`; the per-voxel
 * material properties (`YoungModulus`, `PoissonRatio`) are derived from the
 * SAME (lambda, mu) slab the direct path solved -- the reference comes from
 * the same bookkeeping as the thing measured. The adapter is
 * collective-free (each rank builds its own manager over its own slab), so
 * this function's only collectives are the solves themselves.
 *
 * The law is constructed before the cell (the cell BORROWS it) and
 * outlives it; the direct comparison uses the C* table the caller already
 * measured, not a re-run.
 *
 * \param opt         The parsed command line (the library and behaviour).
 * \param grid        The spectral grid (same box as the direct path).
 * \param lambda_disk The direct path's lambda slab (the conversion source).
 * \param mu_disk     The direct path's mu slab (the conversion source).
 * \param direct      The direct path's measured C* (the comparison left
 *                    side).
 * \param gx0         Global x index of this rank's local i = 0.
 * \param gy0         Global y index of this rank's local j = 0.
 * \param local_nx    This rank's slab extent along x.
 * \param local_ny    This rank's slab extent along y.
 * \return 0 on success.
 * \throws std::runtime_error On a failed library/behaviour load, a failed
 *         integration, or any other MGIS refusal (main maps it to exit 1:
 *         a bad library is a runtime failure, a bad FLAG was exit 2).
 */
int run_mgis(const Options& opt, const alouette::SpectralGrid& grid,
             const alouette::Field<double>& lambda_disk,
             const alouette::Field<double>& mu_disk, const double direct[6][6],
             int gx0, int gy0, int local_nx, int local_ny) {
  // The (lambda, mu) -> (E, nu) conversion, per voxel, from the same slabs:
  // the Elasticity behaviour is isotropic linear elastic, so the two
  // parameterisations describe the same medium exactly.
  alouette::Field<double> young("YoungModulus", local_nx, local_ny);
  alouette::Field<double> poisson("PoissonRatio", local_nx, local_ny);
  for (int j = 0; j < local_ny; ++j) {
    for (int i = 0; i < local_nx; ++i) {
      const double lam = lambda_disk.host(i, j);
      const double mu = mu_disk.host(i, j);
      young.host(i, j) = lame_to_young(lam, mu);
      poisson.host(i, j) = lame_to_poisson(lam, mu);
    }
  }
  std::map<std::string, alouette::Field<double>> properties;
  properties.emplace("YoungModulus", young);
  properties.emplace("PoissonRatio", poisson);

  if (alouette_examples::is_rank0()) {
    std::printf("\n-- MFront/MGIS path: --mgis %s\n", opt.mgis_spec.c_str());
    std::printf("   library:   %s\n", opt.mgis_lib.c_str());
    std::printf("   behaviour: %s (MgisHypothesis::Tridimensional, the 2D "
                "generalized-plane-strain carrier)\n",
                opt.mgis_behaviour.c_str());
    std::printf("   material properties per voxel, from the SAME (lambda, "
                "mu) slab: YoungModulus = mu (3 lambda + 2 mu)/(lambda + mu), "
                "PoissonRatio = lambda/(2 (lambda + mu))\n");
    std::printf("   pseudo-time step %g (rate-independent behaviour), "
                "Temperature %g K\n",
                kMgisTimeStep, kMgisTemperature);
    std::printf("   C0 explicit (a law has no voxel moduli to derive the "
                "midpoint from): (lambda0, mu0) = (%g, %g)\n",
                kC0Lambda, kC0Mu);
  }

  // The law first, the cell second: the cell BORROWS the law, and both are
  // scoped together so the borrow never dangles.
  alouette::materials::MgisLaw law(
      local_nx, local_ny, 1, opt.mgis_lib, opt.mgis_behaviour,
      alouette::materials::MgisHypothesis::Tridimensional, kMgisTimeStep,
      properties, kMgisTemperature);
  alouette::homogenization::mechanics::MechanicsCell cell(
      grid, alouette::Runtime::mpi_comm(), law,
      alouette::homogenization::mechanics::GreenOperatorKind::WillotHEX1,
      kC0Lambda, kC0Mu);

  double mgis[6][6] = {};
  sweep(cell, gx0, gy0, kNx, kNy, kEtaTol, mgis);

  if (alouette_examples::is_rank0()) {
    print_cstar(mgis, "C* (--mgis path)");
    print_cstar_comparison(direct, mgis);
  }
  return 0;
}

#endif  // ALOUETTE_HAVE_MGIS

/**
 * \brief The body: the fixture, the direct sweep, and (when requested) the
 *        MFront/MGIS repeat.
 *
 * Split out of main() so the entry point stays the small driver every
 * alouette example has (Runtime::init, dispatch, Runtime::finalize).
 *
 * \param opt The parsed command line.
 * \return 0 on success.
 */
int run(const Options& opt) {
  // ---- 2. grid -------------------------------------------------------------
  // The GLOBAL box. The solver copies it and layers this rank's pencil
  // decomposition on top; every later query goes through the cell or the
  // probe, never through this object.
  const alouette::SpectralGrid2D grid(kNx, kNy, kLx, kLy);

  // ---- where is this rank's slab? -----------------------------------------
  // The cell owns its FFT backend internally, so the caller cannot ask it
  // where the slab is before constructing it.
  // `make_heffte_backend(kProbeFftKind, ...)` is the factory the cell uses
  // (MechanicsCell.cxx, with the cell's own `fft_kind`, whose default
  // `kProbeFftKind` mirrors), and for fixed (extents, communicator) the
  // decomposition is deterministic, so the probe's inbox is the slab the cell
  // will build. The constructor CHECKS the fields' extents against its own
  // box and throws on a mismatch: this convention is checked, not assumed.
  auto probe = alouette::make_heffte_backend(
      kProbeFftKind, kNx, kNy, 1, alouette::Runtime::mpi_comm());
  const std::array<int, 3> low = probe->inbox_low();
  const std::array<int, 3> high = probe->inbox_high();
  const int local_nx = high[0] - low[0] + 1;
  const int local_ny = high[1] - low[1] + 1;

  int np = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &np);
  if (alouette_examples::is_rank0()) {
    std::printf("mechanics_cell: M5 steady elastic cell problem, %dx%d cells "
                "(2D), Lx = Ly = %g (h = %g), np = %d\n",
                kNx, kNy, kLx, kLx / static_cast<double>(kNx), np);
    std::printf("   solver: MechanicsCell, WillotHEX1 Green operator, C0 = "
                "midpoint of the voxel extremes (D4), Anderson AA(5)\n");
    std::printf("   this rank's slab: %d x %d cells, local origin "
                "(x0 = %d, y0 = %d)\n",
                local_nx, local_ny, low[0], low[1]);
  }

  // ---- the fixture ---------------------------------------------------------
  alouette::Field<double> lambda_disk("lambda_disk", local_nx, local_ny);
  alouette::Field<double> mu_disk("mu_disk", local_nx, local_ny);
  fill_disk(lambda_disk, mu_disk, low[0], low[1]);

  // The MEASURED inclusion fraction: the radius is not voxel-aligned, so the
  // grid's fraction is 1020/4096 = 0.2490234375, not 0.25 exactly.
  const int n_incl = global_count_equal(mu_disk, kInclusionMu);
  const double cells = static_cast<double>(kNx) * static_cast<double>(kNy);
  const double f2 = static_cast<double>(n_incl) / cells;
  const double f1 = 1.0 - f2;

  alouette::homogenization::mechanics::MechanicsCell cell(
      grid, alouette::Runtime::mpi_comm(), lambda_disk, mu_disk);
  if (alouette_examples::is_rank0()) {
    std::printf("\n-- Fixture: two-phase disk (cell-centre rule)\n");
    std::printf("   dims: %d x %d voxels, h = 1; disk r = %.9g cells at "
                "(%.0f, %.0f), nominal area fraction %g\n",
                kNx, kNy, disk_radius(), kDiskCenter, kDiskCenter,
                kDiskAreaFraction);
    std::printf("   phases (2): 1 (matrix) (lambda, mu) = (%g, %g);  2 "
                "(inclusion) (lambda, mu) = (%g, %g), contrast %g\n",
                kMatrixLambda, kMatrixMu, kInclusionLambda, kInclusionMu,
                kInclusionLambda / kMatrixLambda);
    std::printf("   measured fractions (global voxel counts): f1 = %d/%d = "
                "%.10g, f2 = %d/%d = %.10g\n",
                kNx * kNy - n_incl, kNx * kNy, f1, n_incl, kNx * kNy, f2);
    std::printf("   operator: %s;  C0 = (lambda0, mu0) = (%g, %g)  [the D4 "
                "midpoint of the voxel extremes]\n",
                operator_name(cell.kind()), cell.lambda0(), cell.mu0());
  }

  // ---- the direct sweep ----------------------------------------------------
  // The C* matrix is filled by SWEEPING the loads: for the applied unit load
  // along component kl, solve() writes column kl (every row ij =
  // <sigma_ij>). The zz column stays untouched -- 2D has no zz load.
  double direct[6][6] = {};
  sweep(cell, low[0], low[1], kNx, kNy, kEtaTol, direct);
  if (alouette_examples::is_rank0()) {
    print_cstar(direct, "C* (direct path, built-in IsotropicLaw)");
  }

  if (!opt.mgis_lib.empty()) {
#ifdef ALOUETTE_HAVE_MGIS
    run_mgis(opt, grid, lambda_disk, mu_disk, direct, low[0], low[1],
             local_nx, local_ny);
#endif
  }
  return 0;
}

}  // namespace

/**
 * \brief Example 13 entry point.
 *
 * One dispatch, two build shapes: both run(opt) and the same direct path;
 * under `ALOUETTE_WITH_MGIS=OFF` a well-formed `--mgis` is refused with an
 * informative message (naming the flag and the build option) and the run
 * continues on the built-in path with exit 0. A usage error (a malformed
 * flag) is exit 2 whatever the build; any other failure is exit 1.
 *
 * \param argc Argument count; forwarded to alouette::Runtime::init.
 * \param argv Argument vector; see the usage line in the file header.
 * \return 0 on success (including the OFF-build refusal), 2 on a usage
 *         error, 1 if the run threw.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);

  int rc = 0;
  try {
    const Options opt = parse_args(argc, argv);
#ifndef ALOUETTE_HAVE_MGIS
    if (!opt.mgis_spec.empty() && alouette_examples::is_rank0()) {
      std::fprintf(stderr,
                   "mechanics_cell: --mgis %s was given, but this build was "
                   "configured with MFront/MGIS support OFF "
                   "(ALOUETTE_WITH_MGIS=OFF; reconfigure with "
                   "-DALOUETTE_WITH_MGIS=ON for the behaviour path). "
                   "Continuing on the built-in isotropic path.\n",
                   opt.mgis_spec.c_str());
    }
#endif
    rc = run(opt);
  } catch (const UsageError& e) {
    // The user's mistake: bad flag, bad value, bad combination. Exit 2.
    std::fprintf(stderr, "mechanics_cell: %s\n", e.what());
    rc = 2;
  } catch (const std::exception& e) {
    // Every failure path in alouette_core reports through exceptions; without
    // this catch a bad parameter aborts with std::terminate and hides the
    // message. A failed behaviour load or integration lands here: exit 1.
    std::fprintf(stderr, "mechanics_cell: %s\n", e.what());
    rc = 1;
  }

  alouette::Runtime::finalize();
  return rc;
}
