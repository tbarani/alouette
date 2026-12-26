// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file test_equation_stage_history.cxx
 * \brief P3 verification: nonlinear multi-group ABM predictor/corrector stage
 *        recomputation, dt-change history reset, split/resume checkpoint parity,
 *        and instrumented FFT counts.
 * \author Tommaso Barani
 */

#include "alouette/assembly/SpectralAssembly.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/equations/Equation.h"
#include "alouette/equations/EquationSystem.h"
#include "alouette/time/AdamsBashforthMoulton.h"
#include "time/DeviceStep.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <stdexcept>
#include <string>

namespace {

constexpr double kTwoPi = 2.0 * std::numbers::pi;

/**
 * \brief Throw when an assertion fails.
 * \param condition Required condition.
 * \param msg       Diagnostic description.
 */
void require(bool condition, const std::string& msg) {
  if (!condition) {
    throw std::runtime_error("test_equation_stage_history failed: " + msg);
  }
}

/**
 * \brief Throw when two scalar values differ by more than `tol`.
 * \param got      Measured value.
 * \param expected Expected value.
 * \param tol      Maximum allowed absolute error.
 * \param msg      Check description.
 */
void requireClose(double got, double expected, double tol,
                  const std::string& msg) {
  const double err = std::fabs(got - expected);
  if (!(err <= tol)) {
    throw std::runtime_error(
        "test_equation_stage_history mismatch in " + msg + ": got " +
        std::to_string(got) + ", expected " + std::to_string(expected) +
        " (err=" + std::to_string(err) + ", tol=" + std::to_string(tol) + ")");
  }
}

/**
 * \brief Nonlinear reaction \verbatim r(c) = 0.3 - 0.4*c^2 + 0.1*c \endverbatim.
 * \param c Concentration value.
 * \return Reaction rate.
 */
double rxValue(double c) { return 0.3 - 0.4 * c * c + 0.1 * c; }

/**
 * \brief Independent scalar AB3/AM3 recurrence for a uniform field (`L(0) = 0`).
 * \param c0         Initial uniform concentration.
 * \param dts        Sequence of step sizes.
 * \param pred_order AB predictor order (1..3).
 * \param corr_order AM corrector order (1..3).
 * \param corr_steps Number of corrector iterations per step.
 * \return Final concentration after all steps.
 */
double scalarAbmOracle(double c0, const std::vector<double>& dts,
                       int pred_order, int corr_order, int corr_steps) {
  constexpr double kBeta[3][3] = {
      {1.0, 0.0, 0.0},
      {3.0 / 2.0, -1.0 / 2.0, 0.0},
      {23.0 / 12.0, -16.0 / 12.0, 5.0 / 12.0},
  };
  constexpr double kAlpha[3][3] = {
      {1.0, 0.0, 0.0},
      {0.5, 0.5, 0.0},
      {5.0 / 12.0, 8.0 / 12.0, -1.0 / 12.0},
  };

  double c = c0;
  std::array<double, 4> hist{};
  int hist_len = 0;
  double last_h = -1.0;

  for (double h : dts) {
    if (h != last_h) {
      hist_len = 0;
      last_h = h;
    }
    const double cn = c;
    const double rn = rxValue(cn);
    const int p_idx = std::min(hist_len, pred_order - 1);
    double sum = kBeta[p_idx][0] * rn;
    for (int i = 1; i <= p_idx; ++i) {
      sum += kBeta[p_idx][i] * hist[static_cast<std::size_t>(i - 1)];
    }
    c = cn + h * sum;

    if (hist_len < 4) {
      ++hist_len;
    }
    for (int i = hist_len - 1; i > 0; --i) {
      hist[static_cast<std::size_t>(i)] = hist[static_cast<std::size_t>(i - 1)];
    }
    hist[0] = rn;

    for (int it = 0; it < corr_steps; ++it) {
      const double r_cur = rxValue(c);
      const int c_ord = std::min(1 + hist_len, corr_order);
      double csum = kAlpha[c_ord - 1][0] * r_cur;
      for (int i = 1; i < c_ord; ++i) {
        csum += kAlpha[c_ord - 1][i] * hist[static_cast<std::size_t>(i - 1)];
      }
      c = cn + h * csum;
    }
  }
  return c;
}

/**
 * \brief Verify uniform nonlinear multi-group ABM against scalar oracle with dt change.
 */
void testUniformAbmScalarOracle() {
  alouette::EquationSystem sys("abm_multigroup");
  sys.addField("c", alouette::FieldLayout::Conserved);
  sys.addEquation(alouette::Equation("c", 1.0)
                      .add(alouette::biharmonic(0.09))
                      .add(alouette::scaledLaplacian(0.6, "0.8*c"))
                      .add(alouette::reaction("0.3 - 0.4*c*c + 0.1*c")));
  auto model = alouette::assembleSpectral(sys);
  alouette::SpectralGrid grid(16, 16, kTwoPi, kTwoPi);

  const std::vector<double> dts{0.1, 0.1, 0.1, 0.05, 0.05, 0.05};
  constexpr double kC0 = 0.4;

  double final_c[3]{};
  for (int csteps = 0; csteps <= 2; ++csteps) {
    alouette::AdamsBashforthMoulton abm(grid, *model, dts[0]);
    abm.setPredictorOrder(3);
    abm.setCorrectorOrder(3);
    abm.setCorrectorSteps(csteps);
    for (int j = 0; j < 16; ++j) {
      for (int i = 0; i < 16; ++i) {
        abm.field(0).host(i, j, 0) = kC0;
      }
    }
    for (double h : dts) {
      abm.setDt(h);
      abm.step();
    }
    final_c[csteps] = abm.field(0).host(0, 0, 0);
    const double expected = scalarAbmOracle(kC0, dts, 3, 3, csteps);
    requireClose(final_c[csteps], expected, 1e-12,
                 "ABM scalar oracle corr_steps=" + std::to_string(csteps));
  }
  require(std::fabs(final_c[2] - final_c[0]) > 1e-5,
          "corr_steps=2 differs from predictor-only");
  require(std::fabs(final_c[2] - final_c[1]) > 1e-7,
          "corr_steps=2 recomputes nonlinear RHS at second iteration");
}

/**
 * \brief Verify 2D multi-group ABM checkpoint split/resume and FFT counts on R2C/C2C.
 */
void testSpatialAbmSplitResumeAndCounts() {
  alouette::EquationSystem sys("abm_spatial_mg");
  sys.addField("c", alouette::FieldLayout::Conserved);
  sys.addEquation(alouette::Equation("c", 1.0)
                      .add(alouette::biharmonic(0.09))
                      .add(alouette::scaledLaplacian(0.6, "0.8*c"))
                      .add(alouette::reaction("0.3 - 0.4*c*c + 0.1*c")));
  auto model = alouette::assembleSpectral(sys);
  alouette::SpectralGrid grid(16, 16, kTwoPi, kTwoPi);

  for (const auto kind : {alouette::FftKind::R2C, alouette::FftKind::C2C}) {
    const std::string path =
        (kind == alouette::FftKind::R2C) ? "eq_stage_history_r2c.h5"
                                         : "eq_stage_history_c2c.h5";
    alouette::AdamsBashforthMoulton ref(grid, *model, 0.01, nullptr, kind);
    ref.setPredictorOrder(2);
    ref.setCorrectorOrder(2);
    ref.setCorrectorSteps(2);
    ref.setSubsteps(2);

    for (int j = 0; j < 16; ++j) {
      for (int i = 0; i < 16; ++i) {
        const double x = i * ref.grid().dx;
        const double y = j * ref.grid().dy;
        ref.field(0).host(i, j, 0) = 0.4 + 0.05 * std::cos(x + y);
      }
    }

    for (int step = 0; step < 3; ++step) {
      ref.step();
    }
    require(ref.integrationMetadata().history == "saved",
            "ABM history metadata reports saved after 3 steps");
    ref.saveCheckpoint(path);

    // Finish uninterrupted reference.
    ref.step();
    ref.step();

    // Resume into a fresh solver and finish steps 4-5.
    alouette::AdamsBashforthMoulton rst(grid, *model, 0.01, nullptr, kind);
    rst.setPredictorOrder(2);
    rst.setCorrectorOrder(2);
    rst.setCorrectorSteps(2);
    rst.setSubsteps(2);
    rst.loadCheckpoint(path);
    rst.step();
    rst.step();

    double max_diff = 0.0;
    for (int j = 0; j < 16; ++j) {
      for (int i = 0; i < 16; ++i) {
        max_diff = std::fmax(max_diff, std::fabs(ref.field(0).host(i, j, 0) -
                                                 rst.field(0).host(i, j, 0)));
      }
    }
    std::remove(path.c_str());
    require(max_diff <= 1e-12, "ABM split/resume matches uninterrupted <= 1e-12");

    // Instrumented FFT counts across corr_steps=0,1,2 and substeps=1,2.
    for (const int nsub : {1, 2}) {
      for (const int csteps : {0, 1, 2}) {
        alouette::AdamsBashforthMoulton cnt(grid, *model, 0.01, nullptr, kind);
        cnt.setSubsteps(nsub);
        cnt.setCorrectorSteps(csteps);
        alouette::detail::resetExecutedTransformCounts(cnt);
        cnt.step();
        const auto exec = alouette::detail::executedTransformCounts(cnt);
        require(exec.total() == cnt.workloadReport().exactTransformsPerStep(),
                "ABM instrumented count matches exactTransformsPerStep");
      }
    }
  }
}

}  // namespace

/**
 * \brief Entry point for P3 ABM stage-history and split-resume checks.
 * \param argc Argument count forwarded to Runtime::init.
 * \param argv Argument vector forwarded to Runtime::init.
 * \return 0 on success, 1 on failure.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  int rc = 0;
  try {
    testUniformAbmScalarOracle();
    testSpatialAbmSplitResumeAndCounts();
    std::printf("PASS: test_equation_stage_history\n");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    rc = 1;
  }
  alouette::Runtime::finalize();
  return rc;
}
