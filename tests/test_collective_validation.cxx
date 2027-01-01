// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file test_collective_validation.cxx
 * \brief F07 (the 2026-10-18 audit): rank-local pre-collective
 *        refusals become uniform, catchable ones -- pinned on
 *        `PhaseFieldMap::compute` and its constructor at np = 1 and np = 2,
 *        plus the F07b output-path conversions (`OutputSeries`' rank-0 mkdir
 *        and its per-rank derived-refresh Booleans). A03 (the 2026-11-09
 *        audit) adds the constitutive and provider paths: a NaN strain or a
 *        non-physical Lamé voxel on one rank, and a derived provider that
 *        THROWS instead of returning false. P0.2 adds the iterate preflight:
 *        a wrong-shaped component swapped through the mutable `strain(int)` /
 *        `gradient(int)` accessors on rank 0 (Case 11).
 * \author Tommaso Barani
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/FftBackend.h"
#include "alouette/homogenization/composite/PhaseFieldMap.h"
#include "alouette/homogenization/mechanics/IsotropicLaw.h"
#include "alouette/homogenization/mechanics/MechanicsCell.h"
#include "alouette/homogenization/thermal/ThermalCell.h"
#include "alouette/io/Output.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using alouette::Field;
using alouette::SpectralGrid;
using alouette::homogenization::composite::InterfaceGeometry;
using alouette::homogenization::composite::PhaseFieldMap;

/// The global grid of every case (the M6 checks' 64x64, h = 1 box).
constexpr int kN = 64;
/// The physical domain length (`L = N`, the m6ref convention).
constexpr double kL = 64.0;
/// The phase-1 coexistence composition (the `pfhub_bm1` wells the M6 checks
/// use).
constexpr double kC1 = 0.3;
/// The phase-2 coexistence composition.
constexpr double kC2 = 0.7;
/// The fixture's amplitude: every value stays in `(0.25, 0.75)`, crossing
/// both wells.
constexpr double kAmplitude = 0.25;
/// 2 pi (strict C++20 has no `M_PI`).
constexpr double kTwoPi = 6.283185307179586476925286766559;
/// The production `kGradFloor` (PhaseFieldMap.cxx), restated to defend the
/// fixture's `fallback_voxels == 0`.
constexpr double kGradFloor = 1e-10;

/// \brief This rank's local slab: extents (and the y-origin, for messages).
struct Slab {
  int nx{0};  ///< Local extent along x.
  int ny{0};  ///< Local extent along y.
  int nz{1};  ///< Local extent along z (1 in 2D).
  int y0{0};  ///< Global y index of local j = 0.
};

/**
 * \brief Read this rank's local slab from a backend built on the same grid
 *        and communicator.
 *
 * The backend's inbox is the only authority on the slab (the M2 rule, and
 * exactly what `PhaseFieldMap`'s constructor reads), so the test derives the
 * field shapes the same way production does -- without reaching into the
 * production class's private extents.
 *
 * \param grid The global grid.
 * \param comm The communicator (the house's opaque `void*`).
 * \return The local slab.
 */
Slab localSlab(const SpectralGrid& grid, void* comm) {
  const std::unique_ptr<alouette::FftBackend> backend =
      alouette::makeHeffteBackendC2c(grid.Nx, grid.Ny, grid.Nz, comm);
  const std::array<int, 3> low = backend->inboxLow();
  const std::array<int, 3> high = backend->inboxHigh();
  Slab slab;
  slab.nx = high[0] - low[0] + 1;
  slab.ny = high[1] - low[1] + 1;
  slab.nz = high[2] - low[2] + 1;
  slab.y0 = low[1];
  return slab;
}

/**
 * \brief Fill a field with the fixture (the file header's formula).
 *
 * The value at a voxel depends only on its x position, so every rank fills
 * the same global field under any decomposition.
 *
 * \param phi The field (overwritten; any local shape).
 */
void fillFixture(Field<double>& phi) {
  const double h = kL / kN;
  for (int k = 0; k < phi.extent(2); ++k) {
    for (int j = 0; j < phi.extent(1); ++j) {
      for (int i = 0; i < phi.extent(0); ++i) {
        const double x = (i + 0.5) * h;
        phi.host(i, j, k) = 0.5 + kAmplitude * std::sin(kTwoPi * x / kL);
      }
    }
  }
}

/**
 * \brief The strict band count over a local slab.
 *
 * An independent recount with the production predicate (`c1 < phi < c2`,
 * strictly), used to check that the geometry's monitor is the GLOBAL sum.
 *
 * \param phi The field.
 * \return The number of voxels with `c1 < phi < c2`.
 */
long countBand(const Field<double>& phi) {
  long count = 0;
  for (int k = 0; k < phi.extent(2); ++k) {
    for (int j = 0; j < phi.extent(1); ++j) {
      for (int i = 0; i < phi.extent(0); ++i) {
        const double value = phi.host(i, j, k);
        if (value > kC1 && value < kC2) {
          ++count;
        }
      }
    }
  }
  return count;
}

/**
 * \brief The analytic minimum of `|grad phi|` over the fixture's band.
 *
 * The fixture is a single Fourier mode, so the sampled spectral gradient
 * equals the analytic one exactly: `|grad phi| = A (2 pi / L) |cos|`. The
 * minimum defends `fallback_voxels == 0` -- it must stay far above the
 * production floor.
 *
 * \return The minimum over the columns whose value lies in the strict band.
 */
double minBandGradient() {
  const double h = kL / kN;
  double minimum = std::numeric_limits<double>::max();
  for (int i = 0; i < kN; ++i) {
    const double x = (i + 0.5) * h;
    const double value = 0.5 + kAmplitude * std::sin(kTwoPi * x / kL);
    if (!(value > kC1 && value < kC2)) {
      continue;
    }
    const double gradient =
        kAmplitude * (kTwoPi / kL) * std::cos(kTwoPi * x / kL);
    minimum = std::min(minimum, std::abs(gradient));
  }
  return minimum;
}

/**
 * \brief Print one rank-tagged line and flush it.
 *
 * The flush is load-bearing for the capture lane: under `timeout`, a killed
 * process's block-buffered stdout would lose its last lines.
 *
 * \param rank This rank.
 * \param text The line (no trailing newline needed).
 */
void say(int rank, const std::string& text) {
  std::printf("[rank %d] %s\n", rank, text.c_str());
  std::fflush(stdout);
}

/**
 * \brief One boolean assertion; prints on failure, counted by the caller.
 * \param ok   The condition.
 * \param what Human-readable description of the condition.
 * \param rank This rank (the failure print is rank-tagged).
 * \return 0 when `ok`, 1 otherwise.
 */
int check(bool ok, const std::string& what, int rank) {
  if (!ok) {
    std::fprintf(stderr, "[rank %d] FAIL: %s\n", rank, what.c_str());
    std::fflush(stderr);
    return 1;
  }
  return 0;
}

/// \brief The outcome of one expected refusal.
struct Refusal {
  bool threw{false};    ///< True when the call refused (the expected outcome).
  bool invalid{false};  ///< True when the refusal was `std::invalid_argument`.
  std::string message;  ///< The exception's `what()` (empty when none).
};

/**
 * \brief Run a call and record how it refused.
 * \tparam Fn The callable type (invoked with no arguments).
 * \param body The call.
 * \return The refusal record; a clean return leaves `threw == false`.
 */
template <typename Fn>
Refusal capture(Fn&& body) {
  Refusal refusal;
  try {
    body();
  } catch (const std::invalid_argument& error) {
    refusal.threw = true;
    refusal.invalid = true;
    refusal.message = error.what();
  } catch (const std::exception& error) {
    refusal.threw = true;
    refusal.invalid = false;
    refusal.message = error.what();
  }
  return refusal;
}

/**
 * \brief A local `string::contains`, for readable assertions.
 * \param haystack The string to search.
 * \param needle The substring.
 * \return True when `needle` occurs in `haystack`.
 */
bool contains(const std::string& haystack, const std::string& needle) {
  return haystack.find(needle) != std::string::npos;
}

/**
 * \brief FNV-1a over a message: a deterministic cross-rank fingerprint.
 * \param text The message.
 * \return Its 64-bit hash.
 */
unsigned long long messageHash(const std::string& text) {
  unsigned long long hash = 1469598103934665603ull;
  for (const char raw : text) {
    hash ^= static_cast<unsigned char>(raw);
    hash *= 1099511628211ull;
  }
  return hash;
}

/**
 * \brief Require the caught message to be identical on every rank.
 *
 * The check broadcasts the first failing rank's message, so the refusal text
 * must be char-for-char the same everywhere; a per-rank reconstruction would
 * pass the substring checks on the culprit rank alone and fail here.
 *
 * \param text The locally caught message.
 * \return 1 when the ranks disagree, 0 otherwise.
 */
int ranksDisagree(const std::string& text) {
  const unsigned long long local = messageHash(text);
  unsigned long long minimum = 0;
  unsigned long long maximum = 0;
  MPI_Allreduce(&local, &minimum, 1, MPI_UNSIGNED_LONG_LONG, MPI_MIN,
                MPI_COMM_WORLD);
  MPI_Allreduce(&local, &maximum, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX,
                MPI_COMM_WORLD);
  return (minimum == maximum) ? 0 : 1;
}

/**
 * \brief Case 1: a clean pass -- no throw, correct GLOBAL monitors.
 *
 * \param rank This rank.
 * \param np   The rank count.
 * \param map  The production precompute (a valid pair; constructed once).
 * \param slab This rank's slab.
 * \return The number of failed checks on this rank.
 */
int casePositive(int rank, int np, PhaseFieldMap& map, const Slab& slab) {
  int failures = 0;
  Field<double> phi("phi", slab.nx, slab.ny, slab.nz);
  fillFixture(phi);

  std::optional<InterfaceGeometry> geometry;
  const Refusal outcome = capture([&] { geometry.emplace(map.compute(phi)); });
  if (outcome.threw) {
    failures += check(false, "a clean fixture did not pass: " + outcome.message,
                      rank);
    say(rank, "CASE 1 positive: UNEXPECTED throw: " + outcome.message);
    return failures;
  }

  const InterfaceGeometry& g = *geometry;
  const Field<double>* const fields[4] = {&g.f2, &g.nx, &g.ny, &g.nz};
  const char* const names[4] = {"f2", "nx", "ny", "nz"};
  for (int a = 0; a < 4; ++a) {
    failures += check(fields[a]->extent(0) == slab.nx &&
                          fields[a]->extent(1) == slab.ny &&
                          fields[a]->extent(2) == slab.nz,
                      std::string("the geometry's ") + names[a] +
                          " is not this rank's slab",
                      rank);
  }

  const long local_band = countBand(phi);
  long global_band = 0;
  MPI_Allreduce(&local_band, &global_band, 1, MPI_LONG, MPI_SUM,
                MPI_COMM_WORLD);
  failures += check(g.band_voxels == global_band,
                    "bandVoxels is not the global band count", rank);
  if (np > 1) {
    failures += check(g.band_voxels != local_band,
                      "bandVoxels equals THIS rank's local count (the monitor "
                      "is not a global reduction)",
                      rank);
  }
  failures += check(g.band_voxels > 0 && g.band_voxels < kN * kN,
                    "the band is not a proper subset of the grid", rank);
  failures += check(g.fallback_voxels == 0,
                    "the fixture took a sub-floor fallback", rank);
  const double floor_min = minBandGradient();
  failures += check(floor_min > kGradFloor,
                    "the fixture's analytic minimum |grad| is below the floor "
                    "(fallbackVoxels == 0 is no longer defended)",
                    rank);

  say(rank, "CASE 1 positive: no throw; band=" + std::to_string(g.band_voxels) +
                " (this rank's recount " + std::to_string(local_band) +
                ", global " + std::to_string(global_band) + "), fallback=" +
                std::to_string(g.fallback_voxels) + ", min|grad|=" +
                std::to_string(floor_min));
  return failures;
}

/**
 * \brief Cases 2 and 3: a NaN planted in exactly ONE rank's local slab.
 *
 * All ranks call `compute` in the same order; the injecting rank's own voxel
 * `(1, 1, 0)` is a LOCAL index, so its peers' copies of that (different)
 * global voxel stay finite -- the asymmetric fault the F07 check exists for.
 * Every rank must catch, and the message must name the injecting rank and
 * that rank's local voxel.
 *
 * \param rank        This rank.
 * \param inject_rank The rank whose copy gets the NaN.
 * \param map         The production precompute.
 * \param slab        This rank's slab.
 * \return The number of failed checks on this rank.
 */
int caseNan(int rank, int inject_rank, PhaseFieldMap& map,
             const Slab& slab) {
  int failures = 0;
  Field<double> phi("phi", slab.nx, slab.ny, slab.nz);
  fillFixture(phi);
  if (rank == inject_rank) {
    phi.host(1, 1, 0) = std::numeric_limits<double>::quiet_NaN();
  }

  const Refusal outcome = capture([&] { map.compute(phi); });
  const std::string label = "CASE " +
                            std::to_string(inject_rank == 0 ? 2 : 3) +
                            " rank-" + std::to_string(inject_rank) + " NaN";
  failures += check(outcome.threw && outcome.invalid,
                    label + ": every rank must catch std::invalid_argument",
                    rank);
  failures += check(contains(outcome.message,
                             "rank " + std::to_string(inject_rank) +
                                 ": PhaseFieldMap::compute"),
                    label + ": the message does not name the failing rank",
                    rank);
  failures += check(contains(outcome.message, "phi(1, 1, 0)"),
                    label + ": the message does not name the offending voxel",
                    rank);
  failures += check(contains(outcome.message, "is not finite"),
                    label + ": the message is not the non-finite refusal",
                    rank);
  failures += ranksDisagree(outcome.message);
  say(rank, label +
                (outcome.threw ? ": caught std::invalid_argument: "
                               : ": DID NOT THROW: ") +
                outcome.message);
  return failures;
}

/**
 * \brief Case 4: an inverted coexistence pair on rank 0 only.
 *
 * The refusal must be coordinated BEFORE the backend is constructed (the
 * backend construction is itself a collective). Every rank must refuse with
 * rank 0's message.
 *
 * \param rank This rank.
 * \param grid The global grid.
 * \param comm The communicator.
 * \return The number of failed checks on this rank.
 */
int caseConstructor(int rank, const SpectralGrid& grid, void* comm) {
  int failures = 0;
  std::unique_ptr<PhaseFieldMap> map;
  const Refusal outcome = capture([&] {
    if (rank == 0) {
      map.reset(new PhaseFieldMap(grid, comm, kC2, kC1));  // inverted pair
    } else {
      map.reset(new PhaseFieldMap(grid, comm, kC1, kC2));
    }
  });
  failures += check(outcome.threw && outcome.invalid,
                    "CASE 4: an inverted pair on rank 0 did not refuse on "
                    "every rank",
                    rank);
  failures += check(
      contains(outcome.message,
               "rank 0: PhaseFieldMap: the coexistence pair must satisfy "
               "c1 < c2"),
      "CASE 4: the message is not rank 0's pair refusal", rank);
  say(rank, "CASE 4 constructor, inverted pair on rank 0: " +
                std::string(outcome.threw ? "caught: " : "DID NOT THROW: ") +
                outcome.message);
  return failures;
}

/**
 * \brief Case 5: a wrong-shaped field on rank 0 only.
 *
 * The extent refusal must be coordinated BEFORE the first FFT. Every rank
 * must refuse with rank 0's message.
 *
 * \param rank This rank.
 * \param map  The production precompute.
 * \param slab This rank's slab.
 * \return The number of failed checks on this rank.
 */
int caseExtent(int rank, PhaseFieldMap& map, const Slab& slab) {
  int failures = 0;
  const bool buildable = slab.ny >= 2;
  failures += check(buildable, "CASE 5 needs a slab at least 2 rows deep",
                    rank);
  if (!buildable) {
    return failures;
  }
  Field<double> phi("phi", slab.nx, rank == 0 ? slab.ny - 1 : slab.ny,
                    slab.nz);
  fillFixture(phi);

  const Refusal outcome = capture([&] { map.compute(phi); });
  failures += check(outcome.threw && outcome.invalid,
                    "CASE 5: a wrong-shaped field on rank 0 did not refuse on "
                    "every rank",
                    rank);
  failures += check(
      contains(outcome.message,
               "rank 0: PhaseFieldMap::compute: the phase field has local "
               "shape"),
      "CASE 5: the message is not rank 0's extent refusal", rank);
  say(rank, "CASE 5 wrong shape on rank 0: " +
                std::string(outcome.threw ? "caught: " : "DID NOT THROW: ") +
                outcome.message);
  return failures;
}

/**
 * \brief Case 6 (F07b): the output directory cannot be created -- rank 0 only.
 *
 * `OutputSeries` creates its directory inside the constructor on rank 0
 * alone, then every rank passes an `MPI_Barrier`; the creation failure is
 * filesystem-dependent (a bad `--out`), so pre-fix rank 0 refused while its
 * peers blocked in the barrier (the F07 shape, in the output path). The path
 * planted here is unwritable WITHOUT touching permissions: `/dev/null` is a
 * character device, not a directory, so a child of it makes `create_directories`
 * fail with ENOTDIR on any POSIX system -- no root, no chmod.
 *
 * \param rank This rank.
 * \param grid The global grid.
 * \param comm The communicator.
 * \return The number of failed checks on this rank.
 */
int caseOutputDir(int rank, const SpectralGrid& grid, void* comm) {
  int failures = 0;
  const std::string bad_dir = "/dev/null/alouette_output_series";
  std::optional<alouette::OutputSeries> series;
  const Refusal outcome = capture([&] {
    series.emplace(bad_dir, "collective6", alouette::outputGrid(grid), comm);
  });
  failures += check(outcome.threw && !outcome.invalid,
                    "CASE 6: an unwritable output directory did not refuse on "
                    "every rank",
                    rank);
  failures += check(
      contains(outcome.message, "rank 0: OutputSeries: cannot create " + bad_dir),
      "CASE 6: the message is not rank 0's directory refusal", rank);
  failures += ranksDisagree(outcome.message);
  say(rank, "CASE 6 rank-0-only mkdir (" + bad_dir + "): " +
                std::string(outcome.threw ? "caught: " : "DID NOT THROW: ") +
                outcome.message);
  return failures;
}

/**
 * \brief Case 7 (F07b): a derived-refresh provider refusing on ONE rank only.
 *
 * The providers registered with `addDerived` run per rank and return a
 * data-dependent Boolean, so pre-fix the refusing rank unwound while its
 * peers entered the .pvti writer's collective exchange (this check runs at
 * np = 2). Post-fix the verdict is collected BEFORE the writer is entered:
 * EVERY rank -- the ranks whose provider returned true included -- refuses
 * with the first failing rank's message, and no frame is written.
 *
 * \param rank This rank.
 * \param grid The global grid.
 * \param comm The communicator.
 * \param slab This rank's slab.
 * \return The number of failed checks on this rank.
 */
int caseDerived(int rank, const SpectralGrid& grid, void* comm,
                 const Slab& slab) {
  int failures = 0;
  constexpr int kFailRank = 0;
  const std::string scratch = "out_collective_case7";
  // A fresh directory per run, with the same rank-0-then-barrier convention
  // the series itself uses: residual files from a pre-fix hang must not be
  // mistaken for this run's output (the file-absence check below).
  if (rank == 0) {
    std::filesystem::remove_all(scratch);
  }
  MPI_Barrier(MPI_COMM_WORLD);

  std::string frame0_path;
  {
    // The constructor itself is expected to PASS here (its own rank-0 mkdir
    // check is case 6's tooth). It is captured so that a regression fails this
    // check instead of terminating the whole test through an escaping
    // exception.
    std::optional<alouette::OutputSeries> series;
    const Refusal opened = capture([&] {
      series.emplace(scratch, "collective7", alouette::outputGrid(grid), comm);
    });
    failures +=
        check(!opened.threw,
              "CASE 7: constructing the series refused unexpectedly: " +
                  opened.message,
              rank);
    if (!opened.threw) {
      Field<double> phi("phi", slab.nx, slab.ny, slab.nz);
      fillFixture(phi);
      series->add("phi", phi);
      series->addDerived("refusing", [rank](Field<double>& out) {
        if (rank == kFailRank) {
          return false;
        }
        for (int k = 0; k < out.extent(2); ++k) {
          for (int j = 0; j < out.extent(1); ++j) {
            for (int i = 0; i < out.extent(0); ++i) {
              out.host(i, j, k) = 1.0;
            }
          }
        }
        return true;
      });
      frame0_path = series->framePath(0);

      const Refusal outcome = capture([&] { series->write(0.0); });
      failures += check(outcome.threw && !outcome.invalid,
                        "CASE 7: a rank-local derived refusal did not refuse on "
                        "every rank",
                        rank);
      failures += check(
          contains(outcome.message,
                   "rank 0: OutputSeries::write: the derived field 'refusing' "
                   "is no longer provided"),
          "CASE 7: the message is not rank 0's derived refusal", rank);
      failures += ranksDisagree(outcome.message);
      failures += check(series->frameCount() == 0,
                        "CASE 7: the frame counter advanced despite the refusal "
                        "(a frame was written)",
                        rank);
      failures +=
          check(!std::filesystem::exists(frame0_path),
                "CASE 7: a frame file exists despite the refusal", rank);
      say(rank,
          "CASE 7 rank-0-only derived refusal: " +
              std::string(outcome.threw ? "caught: " : "DID NOT THROW: ") +
              outcome.message);
    }
  }

  if (rank == 0) {
    std::filesystem::remove_all(scratch);
  }
  MPI_Barrier(MPI_COMM_WORLD);
  return failures;
}

/**
 * \brief Case 8 (A03): a NaN strain planted in rank 1's slab, then solve().
 *
 * The built-in `IsotropicLaw` refuses a non-finite strain where the bad datum
 * is, i.e. on ONE rank. Pre-fix that rank unwound while its peer entered the
 * forward FFT, then the monitor's `MPI_Allreduce`: a hang, not an error.
 * Post-fix `assemblePolarisation` reduces the refusal before the FFT, so
 * every rank throws the SAME message. `runtime.mechanics_nan_coordinated`
 * runs this mode under a bounded ctest timeout: a deadlock is a FAIL.
 *
 * \param rank This rank.
 * \param np   The rank count.
 * \return The number of failed checks on this rank.
 */
int caseMechanicsNan(int rank, int np) {
  int failures = 0;
  if (np < 2) {
    say(rank, "CASE 8 skipped: needs np >= 2 (the rank-local fault)");
    return failures;
  }
  constexpr int kFailRank = 1;
  const SpectralGrid grid(kN, kN, kL, kL);
  void* const comm = alouette::Runtime::mpiComm();
  const Slab slab = localSlab(grid, comm);

  Field<double> lambda("lambda", slab.nx, slab.ny, slab.nz);
  Field<double> mu("mu", slab.nx, slab.ny, slab.nz);
  for (int k = 0; k < slab.nz; ++k) {
    for (int j = 0; j < slab.ny; ++j) {
      for (int i = 0; i < slab.nx; ++i) {
        lambda.host(i, j, k) = 2.0;
        mu.host(i, j, k) = 1.0;
      }
    }
  }

  std::unique_ptr<alouette::homogenization::mechanics::MechanicsCell> cell;
  const Refusal opened = capture([&] {
    cell = std::make_unique<
        alouette::homogenization::mechanics::MechanicsCell>(
        grid, comm, lambda, mu,
        alouette::homogenization::mechanics::GreenOperatorKind::WillotHEX1, 1.5,
        0.5, false);
  });
  failures += check(!opened.threw,
                    "CASE 8: constructing the mechanics cell refused: " +
                        opened.message,
                    rank);
  if (opened.threw) {
    return failures;
  }

  cell->setAppliedStrain({1.0, 0.0, 0.0, 0.0, 0.0, 0.0});
  if (rank == kFailRank) {
    cell->strain(0).host(0, 0, 0) =
        std::numeric_limits<double>::quiet_NaN();
  }

  // A deadlock here is the pre-fix signature: the peers never return from
  // solve(). ctest's TIMEOUT on runtime.mechanics_nan_coordinated bounds it.
  const Refusal outcome = capture([&] { cell->solve(10, 1e-12); });
  failures += check(outcome.threw && !outcome.invalid,
                    "CASE 8: a rank-1 NaN strain did not refuse on every rank",
                    rank);
  failures += check(
      contains(outcome.message,
               "rank 1: MechanicsCell::assemblePolarisation: IsotropicLaw"),
      "CASE 8: the message does not name rank 1's constitutive refusal", rank);
  failures += check(contains(outcome.message, "is not finite"),
                    "CASE 8: the message is not the non-finite strain refusal",
                    rank);
  failures += ranksDisagree(outcome.message);
  say(rank, "CASE 8 rank-1 NaN strain: " +
                std::string(outcome.threw ? "caught: " : "DID NOT THROW: ") +
                outcome.message);
  return failures;
}

/**
 * \brief Case 9 (A03): a `mu = -1` voxel supplied on rank 1's slab.
 *
 * `IsotropicLaw`'s constructor refuses the non-physical Lamé value where the
 * bad datum is; the `MechanicsCell` constructor must reduce that refusal
 * before it builds the Green operator (whose construction is collective).
 * Every rank throws rank 1's message.
 *
 * \param rank This rank.
 * \param np   The rank count.
 * \return The number of failed checks on this rank.
 */
int caseMechanicsProperty(int rank, int np) {
  int failures = 0;
  if (np < 2) {
    say(rank, "CASE 9 skipped: needs np >= 2 (the rank-local fault)");
    return failures;
  }
  constexpr int kFailRank = 1;
  const SpectralGrid grid(kN, kN, kL, kL);
  void* const comm = alouette::Runtime::mpiComm();
  const Slab slab = localSlab(grid, comm);

  Field<double> lambda("lambda", slab.nx, slab.ny, slab.nz);
  Field<double> mu("mu", slab.nx, slab.ny, slab.nz);
  for (int k = 0; k < slab.nz; ++k) {
    for (int j = 0; j < slab.ny; ++j) {
      for (int i = 0; i < slab.nx; ++i) {
        lambda.host(i, j, k) = 2.0;
        mu.host(i, j, k) = 2.0;
      }
    }
  }
  if (rank == kFailRank) {
    // One bad voxel among positive moduli: the auto midpoint is still
    // positive (0.5), so the refusal comes from IsotropicLaw's per-voxel
    // check, not from the midpoint resolution.
    mu.host(0, 0, 0) = -1.0;
  }

  std::unique_ptr<alouette::homogenization::mechanics::MechanicsCell> cell;
  const Refusal outcome = capture([&] {
    cell = std::make_unique<
        alouette::homogenization::mechanics::MechanicsCell>(
        grid, comm, lambda, mu,
        alouette::homogenization::mechanics::GreenOperatorKind::WillotHEX1,
        alouette::homogenization::mechanics::kAutoMidpoint,
        alouette::homogenization::mechanics::kAutoMidpoint, false);
  });
  failures += check(outcome.threw && !outcome.invalid,
                    "CASE 9: a rank-1 mu = -1 did not refuse on every rank",
                    rank);
  failures += check(
      contains(outcome.message,
               "rank 1: MechanicsCell: IsotropicLaw: mu_voxels(0, 0, 0)"),
      "CASE 9: the message does not name rank 1's non-physical voxel", rank);
  failures += check(contains(outcome.message, "is not positive and finite"),
                    "CASE 9: the message is not the Lamé-value refusal", rank);
  failures += ranksDisagree(outcome.message);
  say(rank, "CASE 9 rank-1 mu = -1: " +
                std::string(outcome.threw ? "caught: " : "DID NOT THROW: ") +
                outcome.message);
  return failures;
}

/**
 * \brief Case 11 (P0.2): a wrong-shaped iterate component swapped through the
 *        mutable accessors on rank 0 only, then solve() -- `strain(int)` on
 *        a MechanicsCell (a), `gradient(int)` on a ThermalCell (b).
 *
 * Pre-fix solve() consumed the mismatched extents: the culprit rank's kernels
 * misindexed (or threw inside the forward FFT) while its peers entered the
 * collective transforms -- a hang at np > 1. Post-fix both cells preflight
 * every component through `CellFft::checkIterate` inside their existing
 * collective guards, so every rank throws the SAME message naming rank 0
 * BEFORE the first FFT.
 *
 * \param rank This rank.
 * \return The number of failed checks on this rank.
 */
int caseIterateShape(int rank) {
  int failures = 0;
  const SpectralGrid grid(kN, kN, kL, kL);
  void* const comm = alouette::Runtime::mpiComm();
  const Slab slab = localSlab(grid, comm);

  Field<double> lambda("lambda", slab.nx, slab.ny, slab.nz);
  Field<double> mu("mu", slab.nx, slab.ny, slab.nz);
  for (int k = 0; k < slab.nz; ++k) {
    for (int j = 0; j < slab.ny; ++j) {
      for (int i = 0; i < slab.nx; ++i) {
        lambda.host(i, j, k) = 2.0;
        mu.host(i, j, k) = 1.0;
      }
    }
  }
  // One extra x plane: on the culprit rank this is NOT the cell's real slab.
  const Field<double> wrong("wrong_shape", slab.nx + 1, slab.ny, slab.nz);

  {
    alouette::homogenization::mechanics::MechanicsCell cell(
        grid, comm, lambda, mu,
        alouette::homogenization::mechanics::GreenOperatorKind::WillotHEX1,
        1.5, 0.5, false);
    cell.setAppliedStrain({1.0, 0.0, 0.0, 0.0, 0.0, 0.0});
    if (rank == 0) {
      cell.strain(0) = wrong;
    }
    const Refusal outcome = capture([&] { cell.solve(10, 1e-12); });
    failures += check(outcome.threw && !outcome.invalid,
                      "CASE 11a: a rank-0 wrong-shaped strain did not refuse "
                      "on every rank",
                      rank);
    failures += check(
        contains(outcome.message,
                 "rank 0: MechanicsCell::solve: strain component 0 has local "
                 "shape"),
        "CASE 11a: the message does not name rank 0's shape refusal", rank);
    failures += ranksDisagree(outcome.message);
    say(rank, "CASE 11a rank-0 wrong-shaped strain: " +
                  std::string(outcome.threw ? "caught: " : "DID NOT THROW: ") +
                  outcome.message);
  }

  {
    alouette::homogenization::thermal::ThermalCell cell(grid, comm, lambda);
    cell.setAppliedGradient({1.0, 0.0, 0.0});
    if (rank == 0) {
      cell.gradient(0) = wrong;
    }
    const Refusal outcome = capture([&] { cell.solve(10, 1e-12); });
    failures += check(outcome.threw && !outcome.invalid,
                      "CASE 11b: a rank-0 wrong-shaped gradient did not refuse "
                      "on every rank",
                      rank);
    failures += check(
        contains(outcome.message,
                 "rank 0: ThermalCell::solve: gradient component 0 has local "
                 "shape"),
        "CASE 11b: the message does not name rank 0's shape refusal", rank);
    failures += ranksDisagree(outcome.message);
    say(rank, "CASE 11b rank-0 wrong-shaped gradient: " +
                  std::string(outcome.threw ? "caught: " : "DID NOT THROW: ") +
                  outcome.message);
  }
  return failures;
}

/**
 * \brief Case 10 (A03): a C++ derived provider that THROWS on rank 1 only.
 *
 * `OutputSeries::write` used to coordinate only a provider's `false` return;
 * a provider exception unwound the failing rank while its peers entered the
 * writer's collective halo exchange. The catch is inside the per-entry loop,
 * so the coordinated message names the derived field. No frame is written.
 *
 * \param rank This rank.
 * \param np   The rank count.
 * \param grid The global grid.
 * \param comm The communicator.
 * \param slab This rank's slab.
 * \return The number of failed checks on this rank.
 */
int caseProviderThrow(int rank, int np, const SpectralGrid& grid,
                        void* comm, const Slab& slab) {
  int failures = 0;
  if (np < 2) {
    say(rank, "CASE 10 skipped: needs np >= 2 (the rank-local fault)");
    return failures;
  }
  constexpr int kFailRank = 1;
  const std::string scratch = "out_collective_case10";
  if (rank == 0) {
    std::filesystem::remove_all(scratch);
  }
  MPI_Barrier(MPI_COMM_WORLD);

  std::string frame0_path;
  {
    std::optional<alouette::OutputSeries> series;
    const Refusal opened = capture([&] {
      series.emplace(scratch, "collective10", alouette::outputGrid(grid), comm);
    });
    failures +=
        check(!opened.threw,
              "CASE 10: constructing the series refused unexpectedly: " +
                  opened.message,
              rank);
    if (!opened.threw) {
      Field<double> phi("phi", slab.nx, slab.ny, slab.nz);
      fillFixture(phi);
      series->add("phi", phi);
      series->addDerived("throwing", [rank](Field<double>& out) -> bool {
        if (rank == kFailRank) {
          throw std::runtime_error("provider exploded");
        }
        for (int k = 0; k < out.extent(2); ++k) {
          for (int j = 0; j < out.extent(1); ++j) {
            for (int i = 0; i < out.extent(0); ++i) {
              out.host(i, j, k) = 1.0;
            }
          }
        }
        return true;
      });
      frame0_path = series->framePath(0);

      // A deadlock here is the pre-fix signature (peer in the halo
      // exchange); ctest's TIMEOUT on runtime.output_provider_throw bounds it.
      const Refusal outcome = capture([&] { series->write(0.0); });
      failures += check(outcome.threw && !outcome.invalid,
                        "CASE 10: a rank-1 provider throw did not refuse on "
                        "every rank",
                        rank);
      failures += check(
          contains(outcome.message,
                   "rank 1: OutputSeries::write: the derived field 'throwing' "
                   "threw: provider exploded"),
          "CASE 10: the message does not name rank 1 and the derived field",
          rank);
      failures += ranksDisagree(outcome.message);
      failures += check(series->frameCount() == 0,
                        "CASE 10: the frame counter advanced despite the "
                        "refusal (a frame was written)",
                        rank);
      failures +=
          check(!std::filesystem::exists(frame0_path),
                "CASE 10: a frame file exists despite the refusal", rank);
      say(rank, "CASE 10 rank-1 provider throw: " +
                    std::string(outcome.threw ? "caught: " : "DID NOT THROW: ") +
                    outcome.message);
    }
  }

  if (rank == 0) {
    std::filesystem::remove_all(scratch);
  }
  MPI_Barrier(MPI_COMM_WORLD);
  return failures;
}

}  // namespace

/**
 * \brief Test entry point: `Runtime::init` first, then the cases.
 *
 * \param argc Forwarded to `Runtime::init`; `argv[1]` selects the mode
 *             (`full`, the default; `nan` for the case-2 capture lane; or one
 *             of the A03 focused modes `mechanics_nan_coordinated` /
 *             `mechanics_property_coordinated` / `output_provider_throw`, each
 *             registered as its own ctest entry with a bounded timeout).
 * \param argv The argument vector.
 * \return 0 when every rank's checks pass, 1 otherwise, 2 on a usage error.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  int rank = 0;
  int np = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &np);

  const std::string mode =
      (argc > 1) ? std::string(argv[1]) : std::string("full");
  say(rank, "test_collective_validation: np=" + std::to_string(np) +
                ", mode=" + mode);
  if (mode != "full" && mode != "nan" && mode != "mechanics_nan_coordinated" &&
      mode != "mechanics_property_coordinated" &&
      mode != "output_provider_throw") {
    if (rank == 0) {
      std::fprintf(stderr,
                   "usage: %s [full|nan|mechanics_nan_coordinated|"
                   "mechanics_property_coordinated|output_provider_throw]\n",
                   argc > 0 ? argv[0] : "test_collective_validation");
    }
    alouette::Runtime::finalize();
    return 2;
  }

  const SpectralGrid grid(kN, kN, kL, kL);
  void* const comm = alouette::Runtime::mpiComm();
  const Slab slab = localSlab(grid, comm);
  say(rank, "slab " + std::to_string(slab.nx) + "x" + std::to_string(slab.ny) +
                "x" + std::to_string(slab.nz) +
                ", y0=" + std::to_string(slab.y0));

  int failures = 0;
  if (mode == "nan") {
    PhaseFieldMap map(grid, comm, kC1, kC2);
    failures += caseNan(rank, 0, map, slab);
  } else if (mode == "mechanics_nan_coordinated") {
    failures += caseMechanicsNan(rank, np);
  } else if (mode == "mechanics_property_coordinated") {
    failures += caseMechanicsProperty(rank, np);
  } else if (mode == "output_provider_throw") {
    failures += caseProviderThrow(rank, np, grid, comm, slab);
  } else {
    PhaseFieldMap map(grid, comm, kC1, kC2);
    failures += casePositive(rank, np, map, slab);
    failures += caseNan(rank, 0, map, slab);
    if (np > 1) {
      failures += caseNan(rank, 1, map, slab);
    } else {
      say(rank, "CASE 3 skipped: needs np >= 2");
    }
    failures += caseConstructor(rank, grid, comm);
    failures += caseExtent(rank, map, slab);
    failures += caseOutputDir(rank, grid, comm);
    failures += caseDerived(rank, grid, comm, slab);
    failures += caseMechanicsNan(rank, np);
    failures += caseMechanicsProperty(rank, np);
    failures += caseIterateShape(rank);
    failures += caseProviderThrow(rank, np, grid, comm, slab);
  }

  int total = 0;
  MPI_Allreduce(&failures, &total, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  if (total == 0) {
    say(rank, "PASS: runtime.collective_validation (np=" +
                  std::to_string(np) + ")");
  } else {
    say(rank, "FAIL: runtime.collective_validation: this rank's checks failed " +
                  std::to_string(failures) + " time(s), worst rank " +
                  std::to_string(total));
  }
  alouette::Runtime::finalize();
  return total == 0 ? 0 : 1;
}
