// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_m4_iterate_guards.cxx
 * \brief A01 (the 2026-11-09 audit): the pre-projection monitor may not
 *        terminate a cell solve. Modes `mean` (`m4.iterate_mean_guard`: a
 *        divergence-free seed with the WRONG MEAN) and `curl`
 *        (`m4.iterate_curl_guard`: a divergence-free but curl-incompatible
 *        mode) must both be projected away before convergence is declared.
 * \author Tommaso Barani
 *
 * WHY THESE CHECKS EXIST. `ThermalCell::solve` documents the iterate as
 * writable (initial conditions) and evaluates the monitor BEFORE
 * `apply_operator_with_E_mode()`, the step that imposes the mean pin. A
 * seed satisfying `div J = 0` therefore passed `eta <= eta_tol` with
 * `iterations() == 1` and returned the wrong answer:
 *
 *   - the mean seed `gradient(0) = 2 E` is constant, so `div J = 0`; the
 *     reported `effective(0,0)` was 4 instead of 2;
 *   - the curl seed `E + 0.1 sin(2 pi y / L_y) e_x` has no x dependence, so
 *     `div J = 0` as well, and the non-compatible mode survived untouched.
 *
 * The implementation guard (option (a) of the audit: only a PROJECTED
 * iterate may declare convergence) makes both solves take at least one
 * projection; the converged answer is unchanged. The `iterations() >= 2`
 * assertion is the direct pin of that guard: these seeds converged at
 * `it == 0` before it.
 *
 * The fixture is the m4 convention: h = 1, a SERIAL local-slab grid, and
 * every reduction is an `MPI_Allreduce` over `MPI_COMM_WORLD` so the same
 * binary is meaningful if ever launched under mpirun.
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/homogenization/thermal/ThermalCell.h"

#include <mpi.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <optional>
#include <string>

#include "gold.h"

namespace {

using alouette::Field;

/// Cells along x (h = 1, L = N: the m4 fixture convention).
constexpr int kN = 16;
/// Domain length along x.
constexpr double kL = static_cast<double>(kN);
/// Domain length along y.
constexpr double kLy = static_cast<double>(kN);

/// The homogeneous conductivity of both guards.
constexpr double kLambda = 2.0;
/// Convergence tolerance on the monitor eta (tight: the homogeneous fixed
/// point is exact, so only roundoff remains).
constexpr double kEtaTol = 1e-12;
/// Outer-iteration budget (the guarded solve needs 2 in practice).
constexpr int kMaxIter = 50;
/// Absolute tolerance on the mean gradient, the mode amplitude and the
/// effective entry.
constexpr double kTol = 1e-12;

/// Amplitude of the curl guard's non-compatible mode.
constexpr double kCurlAmplitude = 0.1;
/// 2 pi; a local constant because strict -std=c++20 has no M_PI.
constexpr double kTwoPi = 6.283185307179586476925286766559;

/// The number of global cells, as a double.
constexpr double kCellCount = static_cast<double>(kN) * static_cast<double>(kN);

/**
 * \brief One boolean check: print on failure, count it in the caller.
 * \param ok   The condition.
 * \param what Human-readable description.
 * \return 0 when `ok`, 1 otherwise.
 */
int check(bool ok, const std::string& what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    return 1;
  }
  return 0;
}

/**
 * \brief Fill the local slab with a constant.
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

/**
 * \brief The global mean of one field (house rule 8: one Allreduce).
 *
 * The accumulation order matches `core::cell::global_mean` (k, then j, then
 * i) so the serial test's number is the production summation.
 *
 * \param f The field.
 * \return `<f>` over MPI_COMM_WORLD.
 */
double global_mean(const Field<double>& f) {
  double local = 0.0;
  for (int k = 0; k < f.extent(2); ++k) {
    for (int j = 0; j < f.extent(1); ++j) {
      for (int i = 0; i < f.extent(0); ++i) {
        local += f.host(i, j, k);
      }
    }
  }
  double total = 0.0;
  MPI_Allreduce(&local, &total, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  return total / kCellCount;
}

/**
 * \brief The discrete sine-mode coefficient of the x-gradient.
 *
 * Projects onto `sin(2 pi y / L_y)` at the cell centres
 * `y_j = (j + 1/2) h`, exactly the sampled seed: a surviving mode reads
 * `kCurlAmplitude`, a projected-away one reads roundoff.
 *
 * \param gx The x-gradient field.
 * \return The mode's amplitude, reduced over MPI_COMM_WORLD.
 */
double sine_mode_amplitude(const Field<double>& gx) {
  double local = 0.0;
  for (int k = 0; k < gx.extent(2); ++k) {
    for (int j = 0; j < gx.extent(1); ++j) {
      const double y = (static_cast<double>(j) + 0.5) * (kLy / kN);
      const double basis = std::sin(kTwoPi * y / kLy);
      for (int i = 0; i < gx.extent(0); ++i) {
        local += gx.host(i, j, k) * basis;
      }
    }
  }
  double total = 0.0;
  MPI_Allreduce(&local, &total, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  // <sin^2> = 1/2 over the cell-centred samples, so the coefficient is
  // 2 <g sin>.
  return 2.0 * total / kCellCount;
}

/**
 * \brief Mode `mean` (`m4.iterate_mean_guard`): the wrong-mean seed.
 * \return 0 on success, 1 on any failed check.
 */
int run_mean() {
  int failures = 0;
  const alouette::SpectralGrid grid(kN, kN, kL, kLy);
  Field<double> lambda("lambda", kN, kN);
  fill(lambda, kLambda);
  std::optional<alouette::homogenization::thermal::ThermalCell> cell;
  cell.emplace(grid, alouette::Runtime::mpi_comm(), lambda);
  cell->set_applied_gradient(std::array<double, 3>{1.0, 0.0, 0.0});

  fill(cell->gradient(0), 2.0);  // gradient(0) = 2 E (E_x = 1)
  const bool converged = cell->solve(kMaxIter, kEtaTol);
  failures += check(converged, "the wrong-mean solve must converge");
  // The direct A01 pin: this seed satisfied the pre-projection monitor at
  // it = 0, so the unguarded solve returned with iterations() == 1.
  failures += check(cell->iterations() >= 2,
                    "the convergence exit must not happen at the unprojected "
                    "seed (iterations() >= 2)");
  failures +=
      gold::check_abs("mean_guard.mean_gx", global_mean(cell->gradient(0)), 1.0,
                      kTol);
  failures += gold::check_abs("mean_guard.effective_xx", cell->effective(0, 0),
                              kLambda, kTol);
  std::printf(
      "  mean_guard: iterations=%d residual=%.3e effective(0,0)=%.17g\n",
      cell->iterations(), cell->residual(), cell->effective(0, 0));

  if (failures != 0) {
    std::fprintf(stderr, "FAIL: m4.iterate_mean_guard: %d check(s) failed\n",
                 failures);
    return 1;
  }
  std::printf(
      "PASS: m4.iterate_mean_guard (the it = 0 monitor exit is closed)\n");
  return 0;
}

/**
 * \brief Mode `curl` (`m4.iterate_curl_guard`): the non-compatible seed.
 * \return 0 on success, 1 on any failed check.
 */
int run_curl() {
  int failures = 0;
  const alouette::SpectralGrid grid(kN, kN, kL, kLy);
  Field<double> lambda("lambda", kN, kN);
  fill(lambda, kLambda);
  std::optional<alouette::homogenization::thermal::ThermalCell> cell;
  cell.emplace(grid, alouette::Runtime::mpi_comm(), lambda);
  cell->set_applied_gradient(std::array<double, 3>{1.0, 0.0, 0.0});

  Field<double>& gx = cell->gradient(0);
  for (int k = 0; k < gx.extent(2); ++k) {
    for (int j = 0; j < gx.extent(1); ++j) {
      const double y = (static_cast<double>(j) + 0.5) * (kLy / kN);
      const double mode = kCurlAmplitude * std::sin(kTwoPi * y / kLy);
      for (int i = 0; i < gx.extent(0); ++i) {
        gx.host(i, j, k) = 1.0 + mode;  // E_x + 0.1 sin(2 pi y / L_y)
      }
    }
  }
  // The seed really carries the mode (a guard against a fixture that cannot
  // bite: a projected-away mode reads roundoff).
  failures += gold::check_abs("curl_guard.seeded_amplitude",
                              sine_mode_amplitude(gx), kCurlAmplitude, kTol);

  const bool converged = cell->solve(kMaxIter, kEtaTol);
  failures += check(converged, "the curl-guard solve must converge");
  failures += check(cell->iterations() >= 2,
                    "the convergence exit must not happen at the unprojected "
                    "seed (iterations() >= 2)");
  const double residual_mode = sine_mode_amplitude(cell->gradient(0));
  failures +=
      gold::check_abs("curl_guard.mode_amplitude", residual_mode, 0.0, kTol);
  failures +=
      gold::check_abs("curl_guard.mean_gx", global_mean(cell->gradient(0)), 1.0,
                      kTol);
  failures += gold::check_abs("curl_guard.effective_xx", cell->effective(0, 0),
                              kLambda, kTol);
  std::printf("  curl_guard: iterations=%d residual=%.3e mode=%.3e "
              "effective(0,0)=%.17g\n",
              cell->iterations(), cell->residual(), residual_mode,
              cell->effective(0, 0));

  if (failures != 0) {
    std::fprintf(stderr, "FAIL: m4.iterate_curl_guard: %d check(s) failed\n",
                 failures);
    return 1;
  }
  std::printf("PASS: m4.iterate_curl_guard (the divergence-free "
              "non-compatible mode is projected away)\n");
  return 0;
}

}  // namespace

/**
 * \brief Test entry point.
 * \param argc Forwarded to `Runtime::init`; `argv[1]` selects the mode
 *             (`mean` or `curl`).
 * \param argv The argument vector.
 * \return 0 when every check passes, 1 otherwise, 2 on a usage error.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  const std::string mode =
      (argc > 1) ? std::string(argv[1]) : std::string("mean");
  int rc = 2;
  if (mode == "mean") {
    rc = run_mean();
  } else if (mode == "curl") {
    rc = run_curl();
  } else {
    std::fprintf(stderr, "usage: %s [mean|curl]\n",
                 argc > 0 ? argv[0] : "test_m4_iterate_guards");
  }
  alouette::Runtime::finalize();
  return rc;
}
