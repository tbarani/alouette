// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_anderson_history.cxx
 * \brief Anderson circular history, no-allocation steady state and rank fallback.
 * \author Tommaso Barani
 */
#include "alouette/core/Anderson.h"
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"

#include <cmath>
#include <cstdio>
#include <vector>

using alouette::Field;

namespace {

int failures = 0;

void check(bool ok, const char* what) {
  std::printf("  %-64s %s\n", what, ok ? "ok" : "FAIL");
  if (!ok) {
    ++failures;
  }
}

bool close(double a, double b, double tol = 1e-12) {
  return std::abs(a - b) <= tol;
}

void clear(Field<double>& f) {
  for (int k = 0; k < f.extent(2); ++k) {
    for (int j = 0; j < f.extent(1); ++j) {
      for (int i = 0; i < f.extent(0); ++i) {
        f.host(i, j, k) = 0.0;
      }
    }
  }
}

void set_component(Field<double>& f, int component, double value) {
  clear(f);
  f.host(component, 0, 0) = value;
}

// Drive one step with a single nonzero component in g and f. The vectors are
// rebuilt per call (small heap metadata, not Field slabs); the allocation gate
// counts Field backing stores, which is what the audit's "full-slab" wording
// means.
double drive(alouette::core::Anderson& aa, Field<double>& iterate,
             Field<double>& g, Field<double>& residual, int component,
             double g_value, double f_value) {
  set_component(g, component, g_value);
  set_component(residual, component, f_value);
  std::vector<Field<double>*> it{&iterate};
  std::vector<Field<double>*> gv{&g};
  std::vector<Field<double>*> rv{&residual};
  return aa.step(it, gv, rv);
}

// The constrained LS weights for a diagonal Gram G_ii = f_i^2:
// alpha_i = (1 / f_i^2) / sum_j (1 / f_j^2). This is the independent reference
// for the ordering test: it uses the live residuals the test supplied, not the
// accelerator's internal state.
std::vector<double> diagonal_weights(const std::vector<double>& f) {
  double sum = 0.0;
  for (double v : f) {
    sum += 1.0 / (v * v);
  }
  std::vector<double> alpha(f.size());
  for (std::size_t i = 0; i < f.size(); ++i) {
    alpha[i] = (1.0 / (f[i] * f[i])) / sum;
  }
  return alpha;
}

void test_circular_order() {
  std::printf("Circular history ordering\n");
  constexpr int kNx = 4;
  constexpr int kNy = 1;
  constexpr int kNz = 1;
  constexpr int kD = 1;
  constexpr int kM = 3;
  alouette::core::Anderson aa(kNx, kNy, kNz, kD, kM,
                               alouette::Runtime::mpi_comm());
  Field<double> iterate("iterate", kNx, kNy, kNz);
  Field<double> g("g", kNx, kNy, kNz);
  Field<double> residual("residual", kNx, kNy, kNz);

  check(aa.history_size() == 0, "a fresh accelerator has no live history");

  // f0 = 1 e0, f1 = 0.9 e1, f2 = 0.8 e2: orthogonal residuals with strictly
  // decreasing norms, so the stagnation policy does not fire and the Gram is
  // diagonal. g_i = e_i, so the mixed components ARE the LS weights.
  const std::vector<double> f_values = {1.0, 0.9, 0.8};
  for (int i = 0; i < 3; ++i) {
    drive(aa, iterate, g, residual, i, 1.0, f_values[static_cast<std::size_t>(i)]);
    check(aa.history_size() == i + 1, "history grows one live slot per step");
  }
  const std::vector<double> alpha3 = diagonal_weights(f_values);
  for (int i = 0; i < 3; ++i) {
    check(close(iterate.host(i, 0, 0), alpha3[static_cast<std::size_t>(i)]),
          "three live entries: the mix uses the inverse-variance weights");
  }

  // The fourth step overwrites the oldest slot (f0). The live residuals are
  // now f1, f2, f3 = 0.9, 0.8, 0.7; the live g's are e1, e2, e3. Component 0
  // must be exactly zero (e0 is gone), and components 1..3 carry the new
  // weights.
  drive(aa, iterate, g, residual, 3, 1.0, 0.7);
  check(aa.history_size() == kM, "the history stays full at m()");
  check(iterate.host(0, 0, 0) == 0.0,
        "the oldest entry is overwritten, not reused");
  const std::vector<double> alpha3_after = diagonal_weights({0.9, 0.8, 0.7});
  for (int i = 0; i < 3; ++i) {
    check(close(iterate.host(i + 1, 0, 0),
                alpha3_after[static_cast<std::size_t>(i)]),
          "the circular order is newest-first after the overwrite");
  }
}

void test_no_allocation_after_warmup() {
  std::printf("Steady-state allocation gate\n");
  constexpr int kNx = 8;
  constexpr int kNy = 1;
  constexpr int kNz = 1;
  constexpr int kD = 1;
  constexpr int kM = 5;
  alouette::core::Anderson aa(kNx, kNy, kNz, kD, kM,
                               alouette::Runtime::mpi_comm());
  Field<double> iterate("iterate", kNx, kNy, kNz);
  Field<double> g("g", kNx, kNy, kNz);
  Field<double> residual("residual", kNx, kNy, kNz);

  // Warm up past the history depth and through several mixes.
  double scale = 1.0;
  for (int n = 0; n < 2 * kM; ++n) {
    scale *= 0.99;
    drive(aa, iterate, g, residual, n % kNx, 1.0, scale);
  }
  const std::size_t before = Field<double>::total_allocations();
  const std::size_t live_before = Field<double>::live_allocations();
  for (int n = 0; n < 50; ++n) {
    scale *= 0.99;
    drive(aa, iterate, g, residual, n % kNx, 1.0, scale);
  }
  const std::size_t after = Field<double>::total_allocations();
  const std::size_t live_after = Field<double>::live_allocations();
  check(after == before,
        "no Field backing-store allocation after warm-up");
  check(live_after == live_before,
        "the steady state leaks no Field backing store");
}

void test_rank_deficient_history() {
  std::printf("Rank-deficient history\n");
  constexpr int kNx = 4;
  constexpr int kNy = 1;
  constexpr int kNz = 1;
  constexpr int kD = 1;
  constexpr int kM = 2;
  alouette::core::Anderson aa(kNx, kNy, kNz, kD, kM,
                               alouette::Runtime::mpi_comm());
  Field<double> iterate("iterate", kNx, kNy, kNz);
  Field<double> g("g", kNx, kNy, kNz);
  Field<double> residual("residual", kNx, kNy, kNz);

  // f0 = e0; f1 = 0.5 e0 + 1e-8 e1. The Gram is [[1, 0.5], [0.5, 0.25+1e-16]],
  // rank-deficient to double precision. The KKT constraint still makes the
  // system nonsingular: the constrained LS weights are alpha = (-1, 2), so the
  // mix is -g0 + 2 g1 = (0, 2e-8). The property that matters is that the solve
  // stays finite and bounded -- not a cancellation-dominated blow-up -- and the
  // backward-error check accepts it because the solved system is accurate.
  drive(aa, iterate, g, residual, 0, 1.0, 1.0);
  set_component(g, 0, 0.5);
  g.host(1, 0, 0) = 1e-8;
  set_component(residual, 0, 0.5);
  residual.host(1, 0, 0) = 1e-8;
  std::vector<Field<double>*> it{&iterate};
  std::vector<Field<double>*> gv{&g};
  std::vector<Field<double>*> rv{&residual};
  aa.step(it, gv, rv);
  check(close(iterate.host(0, 0, 0), 0.0),
        "a rank-deficient history gives the finite constrained-LS mix (0)");
  check(close(iterate.host(1, 0, 0), 2e-8),
        "a rank-deficient history gives the finite constrained-LS mix (2e-8)");
  check(std::fabs(iterate.host(0, 0, 0)) <= 10.0 &&
            std::fabs(iterate.host(1, 0, 0)) <= 10.0,
        "the rank-deficient mix is bounded, not a cancellation blow-up");

  // A zero residual row leaves the Gram singular but the KKT system solvable:
  // the constraint picks the newest entry. This exercises the zero-pivot row
  // without relying on the unobservable exact-singular fallback.
  alouette::core::Anderson zero(kNx, kNy, kNz, kD, kM,
                                alouette::Runtime::mpi_comm());
  Field<double> z_iterate("z_iterate", kNx, kNy, kNz);
  Field<double> z_g("z_g", kNx, kNy, kNz);
  Field<double> z_residual("z_residual", kNx, kNy, kNz);
  drive(zero, z_iterate, z_g, z_residual, 0, 1.0, 1.0);
  drive(zero, z_iterate, z_g, z_residual, 1, 1.0, 0.0);
  check(z_iterate.host(0, 0, 0) == 0.0 && z_iterate.host(1, 0, 0) == 1.0,
        "a zero residual row still yields the newest entry, not a NaN");
}

void test_reset() {
  std::printf("Reset\n");
  constexpr int kNx = 4;
  constexpr int kNy = 1;
  constexpr int kNz = 1;
  constexpr int kD = 1;
  constexpr int kM = 3;
  alouette::core::Anderson aa(kNx, kNy, kNz, kD, kM,
                               alouette::Runtime::mpi_comm());
  Field<double> iterate("iterate", kNx, kNy, kNz);
  Field<double> g("g", kNx, kNy, kNz);
  Field<double> residual("residual", kNx, kNy, kNz);
  for (int i = 0; i < kM; ++i) {
    drive(aa, iterate, g, residual, i, 1.0, 1.0 - 0.1 * i);
  }
  check(aa.history_size() == kM, "the history is full before reset");
  aa.reset();
  check(aa.history_size() == 0, "reset clears the live history");
  drive(aa, iterate, g, residual, 0, 1.0, 0.5);
  check(aa.history_size() == 1, "the first step after reset is live again");
}

}  // namespace

/**
 * \brief Test entry point.
 * \param argc Forwarded to alouette::Runtime::init.
 * \param argv Forwarded to alouette::Runtime::init.
 * \return 0 on success, non-zero if any check failed.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  std::printf("Anderson circular history\n");
  test_circular_order();
  test_no_allocation_after_warmup();
  test_rank_deficient_history();
  test_reset();
  alouette::Runtime::finalize();
  if (failures != 0) {
    std::printf("FAIL: %d check(s) failed\n", failures);
    return 1;
  }
  std::printf("PASS: Anderson circular history, allocation and fallback\n");
  return 0;
}
