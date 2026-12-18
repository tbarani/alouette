// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_m4_lambda_refusals.cxx
 * \brief A05 (the 2026-11-09 audit): `ThermalCell` refuses a non-physical
 *        conductivity voxel. Modes `negative`, `zero` and `nan` pin the
 *        single-rank refusals; mode `nan-mpi` plants the NaN on rank 1 only
 *        and requires the byte-identical refusal on every rank.
 * \author Tommaso Barani
 *
 * WHY THESE CHECKS EXIST. The constructor used to validate only the
 * reference: with an explicit positive `lambda_ref` a uniform `lambda = -2`
 * built a cell that solved and reported `effective(0,0) = -2.0` as converged.
 * The midpoint path was blind too: `global_minmax` compares with `<` / `>`,
 * and every comparison against NaN is false, so a NaN voxel was excluded
 * from the extents and then poisoned the solve. The fix scans the local slab
 * for `isfinite(v) && v > 0` before the first reduction and coordinates the
 * verdict, so every rank throws the same `std::invalid_argument`.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/FftBackend.h"
#include "alouette/homogenization/thermal/ThermalCell.h"

#include <mpi.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace {

using alouette::Field;

/// Cells along x (h = 1, L = N: the m4 fixture convention).
constexpr int kN = 16;
/// Domain length along x.
constexpr double kL = static_cast<double>(kN);
/// Domain length along y.
constexpr double kLy = static_cast<double>(kN);
/// The explicit positive reference of every case: the refusal must come from
/// the VOXELS, not from the reference validation.
constexpr double kLambdaRef = 2.0;
/// The physical conductivity filled around the planted fault.
constexpr double kGoodLambda = 2.0;

/// \brief This rank's local slab extents.
struct Slab {
  int nx{0};  ///< Local extent along x.
  int ny{0};  ///< Local extent along y.
  int nz{1};  ///< Local extent along z (1 in 2D).
};

/**
 * \brief Read this rank's local slab from a backend built on the same grid
 *        and communicator.
 *
 * The backend's inbox is the only authority on the slab (the M2 rule, the
 * same derivation the production constructor uses), so the test builds the
 * fields the constructor will accept as this rank's slab.
 *
 * \param grid The global grid.
 * \param comm The communicator (the house's opaque `void*`).
 * \return The local slab.
 */
Slab local_slab(const alouette::SpectralGrid& grid, void* comm) {
  const std::unique_ptr<alouette::FftBackend> backend =
      alouette::make_heffte_backend_c2c(grid.Nx, grid.Ny, grid.Nz, comm);
  const std::array<int, 3> low = backend->inbox_low();
  const std::array<int, 3> high = backend->inbox_high();
  Slab slab;
  slab.nx = high[0] - low[0] + 1;
  slab.ny = high[1] - low[1] + 1;
  slab.nz = high[2] - low[2] + 1;
  return slab;
}

/**
 * \brief Fill a field with a constant.
 * \param f     The field (overwritten).
 * \param value The constant.
 */
void fill(Field<double>& f, double value) {
  for (int k = 0; k < f.extent(2); ++k) {
    for (int j = 0; j < f.extent(1); ++j) {
      for (int i = 0; i < f.extent(0); ++i) {
        f.host(i, j, k) = value;
      }
    }
  }
}

/// \brief The outcome of one expected refusal.
struct Refusal {
  bool threw{false};    ///< True when the call refused (the expected outcome).
  bool invalid{false};  ///< True when the refusal was `std::invalid_argument`.
  std::string message;  ///< The exception's `what()` (empty when none).
};

/**
 * \brief Construct a cell and record how the construction refused.
 * \param grid   The global grid.
 * \param comm   The communicator.
 * \param lambda The voxel conductivity (this rank's local slab).
 * \return The refusal record; a clean construction leaves `threw == false`.
 */
Refusal construct(const alouette::SpectralGrid& grid, void* comm,
                  const Field<double>& lambda) {
  Refusal refusal;
  try {
    alouette::homogenization::thermal::ThermalCell cell(
        grid, comm, lambda,
        alouette::homogenization::thermal::GreenOperatorKind::WillotFD,
        alouette::homogenization::thermal::FaceRule::HarmonicMean, kLambdaRef,
        false);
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
 * \param needle   The substring.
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
unsigned long long message_hash(const std::string& text) {
  unsigned long long hash = 1469598103934665603ull;
  for (const char raw : text) {
    hash ^= static_cast<unsigned char>(raw);
    hash *= 1099511628211ull;
  }
  return hash;
}

/**
 * \brief Require the caught message to be identical on every rank.
 * \param text The locally caught message.
 * \return 1 when the ranks disagree, 0 otherwise.
 */
int ranks_disagree(const std::string& text) {
  const unsigned long long local = message_hash(text);
  unsigned long long minimum = 0;
  unsigned long long maximum = 0;
  MPI_Allreduce(&local, &minimum, 1, MPI_UNSIGNED_LONG_LONG, MPI_MIN,
                MPI_COMM_WORLD);
  MPI_Allreduce(&local, &maximum, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX,
                MPI_COMM_WORLD);
  return (minimum == maximum) ? 0 : 1;
}

/**
 * \brief Print one rank-tagged line and flush it.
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

/**
 * \brief Mode `negative`: a uniform lambda = -2 with an explicit lambda_ref.
 * \param rank This rank (for the messages).
 * \return The number of failed checks on this rank.
 */
int run_negative(int rank) {
  const alouette::SpectralGrid grid(kN, kN, kL, kLy);
  Field<double> lambda("lambda", kN, kN);
  fill(lambda, -2.0);
  const Refusal outcome =
      construct(grid, alouette::Runtime::mpi_comm(), lambda);
  int failures = check(outcome.threw && outcome.invalid,
                       "a uniform lambda = -2 did not refuse with "
                       "std::invalid_argument",
                       rank);
  failures += check(
      contains(outcome.message,
               "ThermalCell: lambda_voxels(0, 0, 0) = -2.000000 is not "
               "positive and finite"),
      "the message does not name the offending voxel and value", rank);
  say(rank, "negative: " +
                std::string(outcome.threw ? "caught: " : "DID NOT THROW: ") +
                outcome.message);
  return failures;
}

/**
 * \brief Mode `zero`: a uniform lambda = 0 with an explicit lambda_ref.
 * \param rank This rank (for the messages).
 * \return The number of failed checks on this rank.
 */
int run_zero(int rank) {
  const alouette::SpectralGrid grid(kN, kN, kL, kLy);
  Field<double> lambda("lambda", kN, kN);
  fill(lambda, 0.0);
  const Refusal outcome =
      construct(grid, alouette::Runtime::mpi_comm(), lambda);
  int failures = check(outcome.threw && outcome.invalid,
                       "a uniform lambda = 0 did not refuse with "
                       "std::invalid_argument",
                       rank);
  failures += check(
      contains(outcome.message,
               "ThermalCell: lambda_voxels(0, 0, 0) = 0.000000 is not "
               "positive and finite"),
      "the message does not name the offending voxel and value", rank);
  say(rank, "zero: " +
                std::string(outcome.threw ? "caught: " : "DID NOT THROW: ") +
                outcome.message);
  return failures;
}

/**
 * \brief Mode `nan`: ONE NaN voxel in an otherwise physical field.
 * \param rank This rank (for the messages).
 * \return The number of failed checks on this rank.
 */
int run_nan(int rank) {
  const alouette::SpectralGrid grid(kN, kN, kL, kLy);
  Field<double> lambda("lambda", kN, kN);
  fill(lambda, kGoodLambda);
  lambda.host(1, 1, 0) = std::numeric_limits<double>::quiet_NaN();
  const Refusal outcome =
      construct(grid, alouette::Runtime::mpi_comm(), lambda);
  int failures = check(outcome.threw && outcome.invalid,
                       "a single NaN voxel did not refuse with "
                       "std::invalid_argument",
                       rank);
  failures += check(
      contains(outcome.message,
               "ThermalCell: lambda_voxels(1, 1, 0) = nan is not positive "
               "and finite"),
      "the message does not name the NaN voxel", rank);
  say(rank, "nan: " +
                std::string(outcome.threw ? "caught: " : "DID NOT THROW: ") +
                outcome.message);
  return failures;
}

/**
 * \brief Mode `nan-mpi`: the NaN lives on rank 1's slab only.
 *
 * The scan reads rank-local data, so the refusal is coordinated before the
 * constructor's first reduction (global_minmax). Every rank must throw, with
 * the byte-identical message naming rank 1 and its LOCAL voxel.
 *
 * \param rank This rank.
 * \param np   The rank count (the entry is registered at np = 2).
 * \return The number of failed checks on this rank.
 */
int run_nan_mpi(int rank, int np) {
  if (np < 2) {
    std::fprintf(stderr,
                 "FAIL: nan-mpi needs np >= 2 (the rank-local fault); got "
                 "np=%d\n",
                 np);
    return 1;
  }
  const alouette::SpectralGrid grid(kN, kN, kL, kLy);
  const Slab slab = local_slab(grid, alouette::Runtime::mpi_comm());
  Field<double> lambda("lambda", slab.nx, slab.ny, slab.nz);
  fill(lambda, kGoodLambda);
  constexpr int kFailRank = 1;
  if (rank == kFailRank) {
    lambda.host(0, 0, 0) = std::numeric_limits<double>::quiet_NaN();
  }
  const Refusal outcome =
      construct(grid, alouette::Runtime::mpi_comm(), lambda);
  int failures = check(outcome.threw && outcome.invalid,
                       "a rank-1 NaN voxel did not refuse on every rank",
                       rank);
  failures += check(
      contains(outcome.message,
               "rank 1: ThermalCell: lambda_voxels(0, 0, 0) = nan is not "
               "positive and finite"),
      "the message does not name rank 1 and its local NaN voxel", rank);
  failures += ranks_disagree(outcome.message);
  say(rank, "nan-mpi: " +
                std::string(outcome.threw ? "caught: " : "DID NOT THROW: ") +
                outcome.message);
  return failures;
}

}  // namespace

/**
 * \brief Test entry point.
 * \param argc Forwarded to `Runtime::init`; `argv[1]` selects the mode
 *             (`negative`, `zero`, `nan` or `nan-mpi`).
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
      (argc > 1) ? std::string(argv[1]) : std::string("negative");
  say(rank, "test_m4_lambda_refusals: np=" + std::to_string(np) +
                ", mode=" + mode);

  int failures = 0;
  if (mode == "negative") {
    failures = run_negative(rank);
  } else if (mode == "zero") {
    failures = run_zero(rank);
  } else if (mode == "nan") {
    failures = run_nan(rank);
  } else if (mode == "nan-mpi") {
    failures = run_nan_mpi(rank, np);
  } else {
    if (rank == 0) {
      std::fprintf(stderr, "usage: %s [negative|zero|nan|nan-mpi]\n",
                   argc > 0 ? argv[0] : "test_m4_lambda_refusals");
    }
    alouette::Runtime::finalize();
    return 2;
  }

  int total = 0;
  MPI_Allreduce(&failures, &total, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  if (total == 0) {
    say(rank, "PASS: m4.lambda_refusal (mode " + mode + ", np=" +
                  std::to_string(np) + ")");
  } else {
    say(rank, "FAIL: m4.lambda_refusal (mode " + mode +
                  "): this rank's checks failed " + std::to_string(failures) +
                  " time(s), worst rank " + std::to_string(total));
  }
  alouette::Runtime::finalize();
  return total == 0 ? 0 : 1;
}
