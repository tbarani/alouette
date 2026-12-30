// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file test_mgis_collective_failures.cxx
 * \brief The P1 MGIS distributed-failure checks through the real MgisLaw.
 * \author Tommaso Barani
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/FftBackend.h"
#include "alouette/homogenization/mechanics/MechanicsCell.h"
#include "alouette/materials/MgisLaw.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "gold.h"
#include "m5_fixtures.h"

namespace {

namespace mech = alouette::homogenization::mechanics;

// ---------------------------------------------------------------------------
// The fixture (h = 1; a 2D cell is Nz = 1, the M5 convention)
// ---------------------------------------------------------------------------

/// Cells along x of the cell fixture.
constexpr int kNx = 16;
/// Cells along y of the cell fixture.
constexpr int kNy = 16;
/// Domain length along x (h = 1).
constexpr double kLx = static_cast<double>(kNx);
/// Domain length along y (h = 1).
constexpr double kLy = static_cast<double>(kNy);

/// Cells along x of the 3D fixture (small: the case is about slab indexing).
constexpr int kNx3 = 8;
/// Cells along y of the 3D fixture.
constexpr int kNy3 = 8;
/// Cells along z of the 3D fixture. 4 keeps np=2 within the r2c ceiling with
/// a non-empty pencil on both ranks (the probe asserts the actual layout).
constexpr int kNz3 = 4;

/// The Elasticity behaviour's per-voxel Young's modulus (O(1) so the
/// structural-zero floors below are plain roundoff floors).
constexpr double kYoung = 1.3;
/// The Elasticity behaviour's per-voxel Poisson's ratio (nu != 0.25, so
/// lambda != mu and a transposed tangent cannot hide).
constexpr double kPoisson = 0.3;
/// `lambda = E nu / ((1 + nu)(1 - 2 nu))` at (kYoung, kPoisson).
constexpr double kLambda = 0.75;
/// `mu = E / (2 (1 + nu))` at (kYoung, kPoisson).
constexpr double kMu = 0.5;

/// The pseudo-time step handed to the rate-independent Elasticity behaviour
/// (free; 1.0 keeps it visibly a step, not a physical scale).
constexpr double kTimeStep = 1.0;
/// The adapter's default Temperature external state variable.
constexpr double kTemperature = 293.15;

/// Outer-iteration budget of the direct (fixed-point) solves.
constexpr int kDirectMaxIter = 200;
/// Newton-step budget of the Newton solves (the linear fixture needs two).
constexpr int kNewtonMaxIter = 20;
/// The monitor tolerance of every valid solve.
constexpr double kEtaTol = 1e-10;

/// Relative margin on the nonzero mean-stress anchors. The fixture is
/// homogeneous, so the closed form IS the discrete answer and only the
/// adapter's repack roundoff remains; 1e-10 is several orders above the
/// measured roundoff and far below any convention error (O(1) at worst).
constexpr double kRelTol = 1e-10;
/// Absolute floor on the structural-zero mean stresses (measured at the
/// double-precision floor on this fixture; the physical scale is O(1), so a
/// dropped or extra term cannot hide under it).
constexpr double kZeroFloor = 1e-12;
/// Absolute floor on the mean strain vs the applied unit load (the k = 0
/// bookkeeping must reproduce E to roundoff).
constexpr double kMeanStrainFloor = 1e-12;

/// The rank whose local strain is poisoned. Rank 1 (not the lowest rank)
/// makes the first-failing-rank reduction's answer meaningful: "rank 1" can
/// only appear if the reduction actually located this rank.
constexpr int kPoisonedRank = 1;
/// A sanity bound on the coordinated message length (a truncated or runaway
/// broadcast must fail rather than allocate).
constexpr std::size_t kMaxMessageLength = 4096;

/// The exact uniform response of the fixture to the xx unit load, TFEL order
/// (xx, yy, zz, xy, xz, yz), with true tensor shear components.
constexpr std::array<double, mech::kStrainComponents> kExpectedStress = {
    kLambda + 2.0 * kMu, kLambda, kLambda, 0.0, 0.0, 0.0};

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

/**
 * \brief This process' rank in `MPI_COMM_WORLD`.
 * \return The rank.
 */
int worldRank() {
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  return rank;
}

/**
 * \brief The number of ranks in `MPI_COMM_WORLD`.
 * \return The rank count.
 */
int worldSize() {
  int size = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  return size;
}

/**
 * \brief Print one rank-tagged, flushed line (a hang's capture must show
 *        which path each rank reached).
 * \param rank The reporting rank.
 * \param text The message.
 */
void say(int rank, const std::string& text) {
  std::printf("[rank %d] %s\n", rank, text.c_str());
  std::fflush(stdout);
}

/**
 * \brief One boolean check; prints rank-tagged on failure and counts it.
 * \param ok   The condition under test.
 * \param what Human-readable description of the condition.
 * \param rank The reporting rank.
 * \return 0 if the check passed, 1 otherwise, so callers can sum failures.
 */
int check(bool ok, const std::string& what, int rank) {
  if (!ok) {
    std::fprintf(stderr, "[rank %d] FAIL: %s\n", rank, what.c_str());
    std::fflush(stderr);
    return 1;
  }
  return 0;
}

// ---------------------------------------------------------------------------
// The fixture builders
// ---------------------------------------------------------------------------

/// The local slab's real extents (the backend's inbox is the only authority).
struct Slab {
  int nx = 0;  ///< Local extent along the fast axis.
  int ny = 0;  ///< Local extent along the middle axis.
  int nz = 0;  ///< Local extent along the slow axis.
};

/**
 * \brief Probe the decomposition the cell will build, with the SAME factory
 *        and transform kind (`FftKind::R2C`, the MechanicsCell default).
 *
 * The probe is destroyed before the law and the cell exist, so only one FFT
 * plan is alive at a time. Its inbox is the only authority on this rank's
 * real slab -- computing extents from the rank number would encode a
 * decomposition assumption the backend never promised.
 *
 * \param nx Global extent along the fast axis.
 * \param ny Global extent along the middle axis.
 * \param nz Global extent along the slow axis (1 for a 2D cell).
 * \return The local slab extents.
 */
Slab probeSlab(int nx, int ny, int nz) {
  std::unique_ptr<alouette::FftBackend> probe = alouette::makeHeffteBackend(
      alouette::FftKind::R2C, nx, ny, nz, alouette::Runtime::mpiComm());
  const std::array<int, 3> low = probe->inboxLow();
  const std::array<int, 3> high = probe->inboxHigh();
  Slab slab;
  slab.nx = high[0] - low[0] + 1;
  slab.ny = high[1] - low[1] + 1;
  slab.nz = high[2] - low[2] + 1;
  return slab;
}

/**
 * \brief The per-voxel material properties of the uniform fixture, keyed by
 *        the Elasticity behaviour's MGIS names.
 * \param slab The local slab extents.
 * \return The property map (YoungModulus, PoissonRatio).
 */
std::map<std::string, alouette::Field<double>> uniformProperties(
    const Slab& slab) {
  alouette::Field<double> young("YoungModulus", slab.nx, slab.ny, slab.nz);
  alouette::Field<double> poisson("PoissonRatio", slab.nx, slab.ny, slab.nz);
  for (int k = 0; k < slab.nz; ++k) {
    for (int j = 0; j < slab.ny; ++j) {
      for (int i = 0; i < slab.nx; ++i) {
        young.host(i, j, k) = kYoung;
        poisson.host(i, j, k) = kPoisson;
      }
    }
  }
  std::map<std::string, alouette::Field<double>> properties;
  properties.emplace("YoungModulus", young);
  properties.emplace("PoissonRatio", poisson);
  return properties;
}

/**
 * \brief Check the solved cell's mean strain and mean stress against the
 *        uniform fixture's closed form (recomputed here, from the same
 *        (E, nu) pair the properties carry).
 * \param cell The solved cell.
 * \param E    The applied unit load (TFEL order).
 * \param tag  The gold-name prefix.
 * \param rank The reporting rank.
 * \return Number of failed checks.
 */
int checkElasticResponse(const mech::MechanicsCell& cell,
                           const std::array<double, mech::kStrainComponents>& E,
                           const std::string& tag, int rank) {
  int failures = 0;
  for (int a = 0; a < mech::kStrainComponents; ++a) {
    const std::string name =
        "mgis_collective." + tag + ".mean_strain_" + std::to_string(a);
    failures += gold::checkAbs(name.c_str(),
                                cell.meanStrain(a), E[static_cast<std::size_t>(a)],
                                kMeanStrainFloor);
  }
  for (int a = 0; a < mech::kStrainComponents; ++a) {
    const std::string name =
        "mgis_collective." + tag + ".mean_stress_" + std::to_string(a);
    const double expected = kExpectedStress[static_cast<std::size_t>(a)];
    if (expected == 0.0) {
      failures += gold::checkAbs(name.c_str(), cell.meanStress(a), 0.0,
                                  kZeroFloor);
    } else {
      failures += gold::check(name.c_str(), cell.meanStress(a), expected,
                              kRelTol);
    }
  }
  if (failures != 0) {
    say(rank, tag + ": the constitutive response check failed");
  }
  return failures;
}

// ---------------------------------------------------------------------------
// M1: the valid direct solve at np=1
// ---------------------------------------------------------------------------

/**
 * \brief M1: a valid elastic fixture solved by the fixed-point driver through
 *        the real `MgisLaw`.
 *
 * The noisy start (the m4/m5 discipline) forces at least one iteration; the
 * solved column must reproduce `C : E` and the mean strain must reproduce
 * `E`.
 *
 * \param elasticity_lib The Elasticity behaviour library path (argv).
 * \param rank           The reporting rank.
 * \param np             The world size (must be 1).
 * \return Number of failed checks.
 */
int runDirect(const std::string& elasticity_lib, int rank, int np) {
  if (np != 1) {
    if (rank == 0) {
      std::fprintf(stderr,
                   "FAIL: direct needs exactly 1 rank (got %d); the np=2 "
                   "failure path is a separate mode\n",
                   np);
    }
    return 1;
  }
  int failures = 0;
  const Slab slab = probeSlab(kNx, kNy, 1);
  std::map<std::string, alouette::Field<double>> properties =
      uniformProperties(slab);

  alouette::materials::MgisLaw law(
      slab.nx, slab.ny, slab.nz, elasticity_lib, "Elasticity",
      alouette::materials::MgisHypothesis::Tridimensional, kTimeStep,
      properties, kTemperature);
  const alouette::SpectralGrid grid(kNx, kNy, kLx, kLy);
  mech::MechanicsCell cell(grid, alouette::Runtime::mpiComm(), law,
                           mech::GreenOperatorKind::WillotHEX1, kLambda, kMu,
                           false);

  const std::array<double, mech::kStrainComponents> E = {1.0, 0.0, 0.0,
                                                         0.0, 0.0, 0.0};
  cell.setAppliedStrain(E);
  m5ref::perturbIterate(cell, m5ref::kNoiseAmplitude);

  bool converged = false;
  std::string error;
  try {
    converged = cell.solve(kDirectMaxIter, kEtaTol);
  } catch (const std::exception& caught) {
    error = caught.what();
  }
  failures += check(error.empty(),
                    "direct: the valid fixture must not throw (" + error + ")",
                    rank);
  failures += check(converged,
                    "direct: the fixed-point solve must converge", rank);
  failures += check(cell.iterations() >= 1,
                    "direct: the noisy start must force at least one "
                    "iteration",
                    rank);
  say(rank, "direct: converged=" + std::string(converged ? "yes" : "no") +
                " iterations=" + std::to_string(cell.iterations()) +
                " eta=" + std::to_string(cell.residual()));
  if (error.empty() && converged) {
    failures += checkElasticResponse(cell, E, "direct", rank);
  }
  return failures;
}

// ---------------------------------------------------------------------------
// M3: the valid Newton solve at np=1
// ---------------------------------------------------------------------------

/**
 * \brief M3: the homogeneous-tangent Newton fixture, within the documented
 *        D13 scope (a constant Elasticity tangent over the slab).
 *
 * The noisy start gives the Newton driver a nonzero residual to remove; the
 * solved column must reproduce the same closed-form `C : E` as M1.
 *
 * \param elasticity_lib The Elasticity behaviour library path (argv).
 * \param rank           The reporting rank.
 * \param np             The world size (must be 1).
 * \return Number of failed checks.
 */
int runNewton(const std::string& elasticity_lib, int rank, int np) {
  if (np != 1) {
    if (rank == 0) {
      std::fprintf(stderr,
                   "FAIL: newton needs exactly 1 rank (got %d); the np=2 "
                   "failure path is a separate mode\n",
                   np);
    }
    return 1;
  }
  int failures = 0;
  const Slab slab = probeSlab(kNx, kNy, 1);
  std::map<std::string, alouette::Field<double>> properties =
      uniformProperties(slab);

  alouette::materials::MgisLaw law(
      slab.nx, slab.ny, slab.nz, elasticity_lib, "Elasticity",
      alouette::materials::MgisHypothesis::Tridimensional, kTimeStep,
      properties, kTemperature);
  failures += check(law.supportsTangent(),
                    "newton: the MGIS adapter must expose a consistent "
                    "tangent",
                    rank);
  const alouette::SpectralGrid grid(kNx, kNy, kLx, kLy);
  mech::MechanicsCell cell(grid, alouette::Runtime::mpiComm(), law,
                           mech::GreenOperatorKind::WillotHEX1, kLambda, kMu,
                           false);

  const std::array<double, mech::kStrainComponents> E = {1.0, 0.0, 0.0,
                                                         0.0, 0.0, 0.0};
  cell.setAppliedStrain(E);
  m5ref::perturbIterate(cell, m5ref::kNoiseAmplitude);

  bool converged = false;
  std::string error;
  try {
    converged = cell.solveNewton(kNewtonMaxIter, kEtaTol);
  } catch (const std::exception& caught) {
    error = caught.what();
  }
  failures += check(error.empty(),
                    "newton: the valid fixture must stay inside the "
                    "homogeneous-tangent scope (" + error + ")",
                    rank);
  failures += check(converged, "newton: the Newton solve must converge",
                    rank);
  failures += check(cell.iterations() >= 2,
                    "newton: the A01 guard forces one extra projected "
                    "iteration beyond the one-step linear solve",
                    rank);
  say(rank, "newton: converged=" + std::string(converged ? "yes" : "no") +
                " iterations=" + std::to_string(cell.iterations()) +
                " eta=" + std::to_string(cell.residual()));
  if (error.empty() && converged) {
    failures += checkElasticResponse(cell, E, "newton", rank);
  }
  return failures;
}

// ---------------------------------------------------------------------------
// M2 / M4: the asymmetric rank-1-only refusal at np=2
// ---------------------------------------------------------------------------

/**
 * \brief The coordinated-refusal modes: the same fixture, with rank 1's local
 *        strain component 0 poisoned by a NaN before the solve.
 *
 * Both drivers call the law through `core::collectiveGuard`, so every rank
 * must catch the first failing rank's message BEFORE the next FFT. The test
 * counts the caught exceptions globally, compares the full diagnostic
 * byte-for-byte across ranks, requires it to name rank 1 and the adapter
 * operation, and then completes a world barrier -- the three together are
 * what a hang or a rank-local unwind cannot fake.
 *
 * \param elasticity_lib The Elasticity behaviour library path (argv).
 * \param rank           The reporting rank.
 * \param np             The world size (must be 2).
 * \param newton         true for `solveNewton` (M4), false for `solve` (M2).
 * \param three_d        true for the small 3D fixture (8x8x4), false for the
 *                       16x16 2D one. The 3D case exercises the local-slab
 *                       indexing of the refusal; the shipped Elasticity
 *                       tangent is constant, so the Newton scope also holds.
 * \return Number of failed checks.
 */
int runAsymmetricRefusal(const std::string& elasticity_lib, int rank, int np,
                           bool newton, bool three_d) {
  const std::string tag =
      three_d ? (newton ? "newton_3d_np2" : "direct_3d_np2")
              : (newton ? "newton_np2" : "direct_np2");
  if (np != 2) {
    if (rank == 0) {
      std::fprintf(stderr,
                   "FAIL: %s needs exactly 2 ranks (got %d); the asymmetric "
                   "failure is the point\n",
                   tag.c_str(), np);
    }
    return 1;
  }
  int failures = 0;
  const int nx = three_d ? kNx3 : kNx;
  const int ny = three_d ? kNy3 : kNy;
  const int nz = three_d ? kNz3 : 1;
  const Slab slab = probeSlab(nx, ny, nz);
  // Poison a nonzero local z-plane in 3D, so a first-z-plane-only scan cannot
  // miss it; the 2D cell keeps k=0.
  const int poison_k = three_d ? slab.nz - 1 : 0;
  std::map<std::string, alouette::Field<double>> properties =
      uniformProperties(slab);

  alouette::materials::MgisLaw law(
      slab.nx, slab.ny, slab.nz, elasticity_lib, "Elasticity",
      alouette::materials::MgisHypothesis::Tridimensional, kTimeStep,
      properties, kTemperature);
  const alouette::SpectralGrid grid =
      three_d ? alouette::SpectralGrid(nx, ny, nz, static_cast<double>(nx),
                                       static_cast<double>(ny),
                                       static_cast<double>(nz))
              : alouette::SpectralGrid(nx, ny, static_cast<double>(nx),
                                       static_cast<double>(ny));
  mech::MechanicsCell cell(grid, alouette::Runtime::mpiComm(), law,
                           mech::GreenOperatorKind::WillotHEX1, kLambda, kMu,
                           false);
  if (three_d) {
    failures += check(cell.d() == 3,
                      tag + ": the 3D fixture must select the 3D driver",
                      rank);
    // A replicated full box would make the 3D case vacuous: the point is a
    // distributed 3D local slab, split along z (or y and z) by the backend.
    const bool decomposed =
        slab.nx < kNx3 || slab.ny < kNy3 || slab.nz < kNz3;
    failures += check(decomposed,
                      tag + ": the 3D slab must be a distributed pencil, not "
                            "a replicated full box",
                      rank);
    say(rank, tag + ": local 3D slab " + std::to_string(slab.nx) + "x" +
                  std::to_string(slab.ny) + "x" + std::to_string(slab.nz) +
                  " of " + std::to_string(kNx3) + "x" +
                  std::to_string(kNy3) + "x" + std::to_string(kNz3));
  }

  const std::array<double, mech::kStrainComponents> E = {1.0, 0.0, 0.0,
                                                         0.0, 0.0, 0.0};
  cell.setAppliedStrain(E);

  // Snapshot committed values, not the manager's non-owning spans. The healthy
  // rank can already have evaluated trial stresses when its peer refuses.
  const auto& committed = law.manager().s0;
  const std::vector<double> gradients(committed.gradients.begin(), committed.gradients.end());
  const std::vector<double> forces(committed.thermodynamic_forces.begin(),
                                   committed.thermodynamic_forces.end());

  // The asymmetric datum: one voxel of ONE rank's own slab, at a nonzero local
  // z index in 3D. The value is unphysical on purpose: the adapter's
  // finite-strain refusal is the production branch under test, reached before
  // MGIS integrates anything.
  if (rank == kPoisonedRank) {
    cell.strain(0).host(0, 0, poison_k) =
        std::numeric_limits<double>::quiet_NaN();
  }

  bool caught = false;
  std::string message;
  try {
    if (newton) {
      cell.solveNewton(kNewtonMaxIter, kEtaTol);
    } else {
      cell.solve(kDirectMaxIter, kEtaTol);
    }
  } catch (const std::exception& refusal) {
    caught = true;
    message = refusal.what();
  }

  // Every rank must catch: a local unwind on the poisoned rank would leave
  // this reduction waiting on a peer stuck in the FFT (the ctest timeout).
  int caught_here = caught ? 1 : 0;
  int caught_total = 0;
  MPI_Allreduce(&caught_here, &caught_total, 1, MPI_INT, MPI_SUM,
                MPI_COMM_WORLD);
  failures += gold::checkAbs((tag + ".caught_ranks").c_str(),
                              static_cast<double>(caught_total),
                              static_cast<double>(np), 0.0);

  // The FULL diagnostic, broadcast from rank 0 and compared byte-for-byte
  // with each rank's own copy: the coordination's contract is one identical
  // string, not per-rank reconstructions that merely share substrings.
  int length = (rank == 0) ? static_cast<int>(message.size()) : 0;
  MPI_Bcast(&length, 1, MPI_INT, 0, MPI_COMM_WORLD);
  const bool plausible =
      length > 0 && static_cast<std::size_t>(length) < kMaxMessageLength;
  failures += check(plausible,
                    tag + ": the coordinated refusal is missing or "
                          "implausibly long",
                    rank);
  if (plausible) {
    std::vector<char> buffer(static_cast<std::size_t>(length) + 1, '\0');
    if (rank == 0) {
      std::memcpy(buffer.data(), message.data(),
                  static_cast<std::size_t>(length));
    }
    MPI_Bcast(buffer.data(), length, MPI_CHAR, 0, MPI_COMM_WORLD);
    const std::string shared(buffer.data(),
                             static_cast<std::size_t>(length));
    failures += check(shared == message,
                      tag + ": the coordinated refusal is not byte-identical "
                            "across ranks",
                      rank);
    say(rank, tag + " refusal: " + shared);
  }

  // The diagnostic must identify the failing rank and the adapter operation
  // (the plan's requirement). The outer frame names the cell operation, the
  // inner text is `MgisLaw`'s own.
  const std::string first_rank_needle =
      "rank " + std::to_string(kPoisonedRank) + ": ";
  const std::string adapter_base =
      newton ? "MgisLaw::stressAndTangent: non-finite strain component 0"
             : "MgisLaw::stress: non-finite strain component 0";
  const std::string adapter_needle =
      adapter_base + " at voxel (i=0, j=0, k=" + std::to_string(poison_k) + ")";
  const std::string cell_needle =
      newton ? "MechanicsCell::solveNewton:" : "MechanicsCell::assemble"
                                               "Polarisation:";
  failures += check(message.find(first_rank_needle) != std::string::npos,
                    tag + ": the diagnostic does not identify the failing "
                          "rank",
                    rank);
  failures += check(message.find(adapter_needle) != std::string::npos,
                    tag + ": the diagnostic does not identify the MgisLaw "
                          "operation",
                    rank);
  failures += check(message.find(cell_needle) != std::string::npos,
                    tag + ": the diagnostic does not name the guarded cell "
                          "operation",
                    rank);

  failures += check(std::equal(gradients.begin(), gradients.end(),
                               committed.gradients.begin(), committed.gradients.end()) &&
                        std::equal(forces.begin(), forces.end(),
                                   committed.thermodynamic_forces.begin(),
                                   committed.thermodynamic_forces.end()),
                    tag + ": refused trial changed committed material state", rank);

  // Retry on the same cell and law, not a freshly constructed fixture.
  cell.setAppliedStrain(E);
  const bool retried = newton ? cell.solveNewton(kNewtonMaxIter, kEtaTol)
                              : cell.solve(kDirectMaxIter, kEtaTol);
  failures += check(retried, tag + ": clean retry did not converge", rank);
  failures += checkElasticResponse(cell, E, tag + "_retry", rank);

  // The world still works after the refusal: a barrier that completes is the
  // proof no rank was left inside a collective.
  const double before = MPI_Wtime();
  MPI_Barrier(MPI_COMM_WORLD);
  say(rank, tag + ": world barrier completed after the refusal (" +
                std::to_string(MPI_Wtime() - before) + " s)");
  return failures;
}

}  // namespace

/**
 * \brief Test entry point: dispatch on `argv[1]` (the mode), then the
 *        Elasticity behaviour library path.
 * \param argc Forwarded to alouette::Runtime::init; must be >= 3.
 * \param argv `argv[1]` is direct|direct_np2|newton|newton_np2|direct_3d_np2|
 *             newton_3d_np2, `argv[2]` the built Elasticity behaviour library
 *             path (the tests/CMakeLists.txt contract).
 * \return 0 on success, 1 on a failed check, 2 on a usage error.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  const int rank = worldRank();
  const int np = worldSize();
  if (argc < 3) {
    if (rank == 0) {
      std::fprintf(stderr,
                   "usage: %s <direct|direct_np2|newton|newton_np2|"
                   "direct_3d_np2|newton_3d_np2> "
                   "<Elasticity behaviour library>\n",
                   argv[0]);
    }
    alouette::Runtime::finalize();
    return 2;
  }
  const std::string mode = argv[1];
  const std::string elasticity_lib = argv[2];

  int failures = 0;
  if (mode == "direct") {
    failures = runDirect(elasticity_lib, rank, np);
  } else if (mode == "direct_np2") {
    failures = runAsymmetricRefusal(elasticity_lib, rank, np, false, false);
  } else if (mode == "newton") {
    failures = runNewton(elasticity_lib, rank, np);
  } else if (mode == "newton_np2") {
    failures = runAsymmetricRefusal(elasticity_lib, rank, np, true, false);
  } else if (mode == "direct_3d_np2") {
    failures = runAsymmetricRefusal(elasticity_lib, rank, np, false, true);
  } else if (mode == "newton_3d_np2") {
    failures = runAsymmetricRefusal(elasticity_lib, rank, np, true, true);
  } else {
    if (rank == 0) {
      std::fprintf(stderr,
                   "usage: %s <direct|direct_np2|newton|newton_np2|"
                   "direct_3d_np2|newton_3d_np2> "
                   "<Elasticity behaviour library>\n",
                   argv[0]);
    }
    alouette::Runtime::finalize();
    return 2;
  }

  int rc = 0;
  MPI_Allreduce(&failures, &rc, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  if (rank == 0) {
    if (rc == 0) {
      std::printf("PASS: %s (real MgisLaw through MechanicsCell)\n",
                  mode.c_str());
    } else {
      std::fprintf(stderr, "FAIL: %s (%d check(s) failed)\n", mode.c_str(),
                   rc);
    }
  }
  alouette::Runtime::finalize();
  return rc == 0 ? 0 : 1;
}
