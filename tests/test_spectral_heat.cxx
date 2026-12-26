// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file test_spectral_heat.cxx
 * \brief P2 verification: heat/reaction-diffusion recipes, normalized mode
 *        oracles, no-energy refusal, frozen inputs, coupled matrix oracle,
 *        geometry coverage, residency, and Host timing baseline.
 * \author Tommaso Barani
 */

#include "alouette/assembly/SpectralAssembly.h"
#include "alouette/core/Execution.h"
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/equations/Equation.h"
#include "alouette/equations/EquationSystem.h"
#include "alouette/equations/Recipes.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
constexpr double kTwoPi = 2.0 * std::numbers::pi;

/**
 * \brief Throw on assertion failure.
 * \param condition Required condition.
 * \param msg       Diagnostic description.
 */
void require(bool condition, const std::string& msg) {
  if (!condition) {
    throw std::runtime_error("test_spectral_heat failed: " + msg);
  }
}

/**
 * \brief Throw when two scalar values differ by more than `tol`.
 * \param got      Measured value.
 * \param expected Reference value.
 * \param tol      Maximum allowed absolute error.
 * \param msg      Check description.
 */
void requireClose(double got, double expected, double tol,
                  const std::string& msg) {
  const double err = std::fabs(got - expected);
  if (!(err <= tol)) {
    throw std::runtime_error(
        "test_spectral_heat mismatch in " + msg + ": got " +
        std::to_string(got) + ", expected " + std::to_string(expected) +
        " (err=" + std::to_string(err) + ", tol=" + std::to_string(tol) + ")");
  }
}

/**
 * \brief Elapsed milliseconds since `t0`.
 * \param t0 Start timestamp.
 * \return Milliseconds elapsed.
 */
double elapsedMs(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

/**
 * \brief Short text label for an FFT kind.
 * \param kind Transform kind.
 * \return `"r2c"` or `"c2c"`.
 */
const char* fftLabel(alouette::FftKind kind) {
  return kind == alouette::FftKind::R2C ? "r2c" : "c2c";
}

/**
 * \brief Arithmetic mean over a local real slab.
 * \param f Input field.
 * \return Mean value.
 */
double fieldMean(const alouette::Field<double>& f) {
  double sum = 0.0;
  for (int k = 0; k < f.extent(2); ++k) {
    for (int j = 0; j < f.extent(1); ++j) {
      for (int i = 0; i < f.extent(0); ++i) {
        sum += f.host(i, j, k);
      }
    }
  }
  return sum / static_cast<double>(f.size());
}

/**
 * \brief Cosine-mode projection amplitude over a 2D slab (`Nz == 1`).
 * \param f  Input field.
 * \param g  Solver grid.
 * \param kx Physical x wavenumber.
 * \param ky Physical y wavenumber.
 * \return Projected cosine amplitude.
 */
double projectCos2d(const alouette::Field<double>& f,
                    const alouette::SpectralGrid& g, double kx, double ky) {
  double sum = 0.0;
  for (int j = 0; j < f.extent(1); ++j) {
    const double y = (g.oy0 + j) * g.dy;
    for (int i = 0; i < f.extent(0); ++i) {
      const double x = (g.ox0 + i) * g.dx;
      sum += f.host(i, j, 0) * std::cos(kx * x + ky * y);
    }
  }
  return (2.0 / static_cast<double>(g.Nx * g.Ny)) * sum;
}

/**
 * \brief Verify §6.1 heat mode oracle across recipe, hand-assembled, and split forms.
 */
void testHeatModeOracle() {
  constexpr int kNx = 32;
  constexpr int kNy = 24;
  constexpr double kLx = kTwoPi;
  constexpr double kLy = 2.0 * kTwoPi;
  constexpr double kKx = 2.0;
  constexpr double kKy = 1.5;
  constexpr double kQ = kKx * kKx + kKy * kKy;  // 6.25
  constexpr double kC = 2.5;
  constexpr double kD = 0.7;
  constexpr double kH = 0.01;
  constexpr double kSrc = 0.3;
  constexpr double kMean0 = 1.2;
  constexpr double kAmp0 = 0.4;
  requireClose(kQ, 6.25, 1e-15, "q == 6.25");

  const double expected_gain = 1.0 / (1.0 + kH * kD * kQ / kC);
  const double expected_shift = kH * kSrc / kC;

  alouette::EquationSystem sys_recipe("heat_oracle");
  sys_recipe.addField("T", alouette::FieldLayout::Conserved);
  sys_recipe.addEquation(
      alouette::heat("T", kC, kD).add(alouette::reaction("0.3")));

  alouette::EquationSystem sys_hand("heat_oracle");
  sys_hand.addField("T", alouette::FieldLayout::Conserved);
  sys_hand.addEquation(alouette::Equation("T", kC)
                           .add(alouette::selfDiffusion(kD))
                           .add(alouette::reaction("0.3")));

  alouette::EquationSystem sys_split("heat_split");
  sys_split.addField("T", alouette::FieldLayout::Conserved);
  sys_split.addEquation(alouette::Equation("T", kC)
                            .add(alouette::selfDiffusion(0.5 * kD))
                            .add(alouette::selfDiffusion(0.5 * kD))
                            .add(alouette::reaction("0.3")));

  alouette::EquationSystem sys_closed("heat_closed");
  sys_closed.addField("T", alouette::FieldLayout::Conserved);
  sys_closed.addEquation(alouette::heat("T", kC, kD));

  auto m_recipe = alouette::assembleSpectral(sys_recipe);
  auto m_hand = alouette::assembleSpectral(sys_hand);
  auto m_split = alouette::assembleSpectral(sys_split);
  auto m_closed = alouette::assembleSpectral(sys_closed);

  require(m_recipe->resolvedSystem().equivalentPhysics(m_hand->resolvedSystem()),
          "heat recipe equals hand-assembled physics");
  require(!m_recipe->conservesMass(0),
          "driven heat reports conservesMass(0) == false");
  require(m_closed->conservesMass(0),
          "closed heat reports conservesMass(0) == true");

  alouette::SpectralGrid grid(kNx, kNy, kLx, kLy);
  for (const auto kind : {alouette::FftKind::R2C, alouette::FftKind::C2C}) {
    alouette::StabilizedSemiImplicit s_r(grid, *m_recipe, kH, nullptr, kind);
    alouette::StabilizedSemiImplicit s_h(grid, *m_hand, kH, nullptr, kind);
    alouette::StabilizedSemiImplicit s_s(grid, *m_split, kH, nullptr, kind);
    alouette::StabilizedSemiImplicit s_c(grid, *m_closed, kH, nullptr, kind);

    for (auto* s : {&s_r, &s_h, &s_s, &s_c}) {
      const auto& g = s->grid();
      for (int j = 0; j < kNy; ++j) {
        const double y = j * g.dy;
        for (int i = 0; i < kNx; ++i) {
          const double x = i * g.dx;
          s->field(0).host(i, j, 0) =
              kMean0 + kAmp0 * std::cos(kKx * x + kKy * y);
        }
      }
    }
    s_r.step();
    s_h.step();
    s_s.step();

    const double mean_r = fieldMean(s_r.field(0));
    const double amp_r = projectCos2d(s_r.field(0), s_r.grid(), kKx, kKy);
    requireClose(mean_r - kMean0, expected_shift, 1e-13,
                 std::string("heat mean shift (") + fftLabel(kind) + ")");
    requireClose(amp_r / kAmp0, expected_gain, 1e-13,
                 std::string("heat mode gain (") + fftLabel(kind) + ")");

    double max_err = 0.0;
    double max_split = 0.0;
    for (int j = 0; j < kNy; ++j) {
      const double y = j * s_r.grid().dy;
      for (int i = 0; i < kNx; ++i) {
        const double x = i * s_r.grid().dx;
        const double exact = (kMean0 + expected_shift) +
                             kAmp0 * expected_gain * std::cos(kKx * x + kKy * y);
        max_err = std::fmax(max_err, std::fabs(s_r.field(0).host(i, j, 0) - exact));
        max_split = std::fmax(
            max_split,
            std::fabs(s_r.field(0).host(i, j, 0) - s_s.field(0).host(i, j, 0)));
      }
    }
    require(max_err <= 1e-12, "heat full-field max_abs_error <= 1e-12");
    require(max_split <= 1e-14, "two half-diffusions match whole <= 1e-14");

    // Closed pure heat over 3 steps (catches stale scratch on steps 2 and 3).
    for (int step = 0; step < 3; ++step) {
      s_c.step();
    }
    requireClose(fieldMean(s_c.field(0)), kMean0, 1e-14,
                 std::string("closed heat 3-step mean conserved (") +
                     fftLabel(kind) + ")");
    const double amp_c3 = projectCos2d(s_c.field(0), s_c.grid(), kKx, kKy);
    requireClose(amp_c3 / kAmp0,
                 expected_gain * expected_gain * expected_gain, 1e-12,
                 std::string("closed heat 3-step mode gain^3 (") +
                     fftLabel(kind) + ")");
  }
}

/**
 * \brief Verify no-energy refusal allocates zero scratch and zero extra slabs.
 */
void testNoEnergyRefusalAndZeroExtraBuffers() {
  alouette::EquationSystem sys("no_energy");
  sys.addField("T", alouette::FieldLayout::Conserved);
  sys.addEquation(alouette::heat("T", 1.0, 0.5));
  auto model = alouette::assembleSpectral(sys);
  alouette::SpectralGrid grid(16, 16, kTwoPi, kTwoPi);
  alouette::StabilizedSemiImplicit solver(grid, *model, 0.01);

  const auto w = solver.workloadReport();
  require(w.derivative_bytes == 0 && w.flux_bytes == 0,
          "zero derivative/flux bytes for pure heat");

  for (int j = 0; j < 16; ++j) {
    for (int i = 0; i < 16; ++i) {
      solver.field(0).host(i, j, 0) = 1.5;
    }
  }
  const auto bytes_before = alouette::fieldStorageBytes().host;
  bool threw = false;
  try {
    (void)solver.lyapunov();
  } catch (const std::logic_error& e) {
    const std::string msg = e.what();
    threw = msg.find("EnergyPolicy::None") != std::string::npos;
  }
  require(threw, "lyapunov() refuses EnergyPolicy::None");
  require(alouette::fieldStorageBytes().host == bytes_before,
          "lyapunov() refusal allocates zero lazy scratch");

  const auto diag = solver.stateDiagnostics(0);
  require(diag.finite, "stateDiagnostics succeeds without energy");
  requireClose(diag.mass, 1.5 * kTwoPi * kTwoPi, 1e-12,
               "stateDiagnostics exact mass");
}

/**
 * \brief Verify 1D line, odd 2D, 3D z-variation, residency, and CPU-only Device refusal.
 */
void testGeometryCoverageAndResidency() {
  auto model = alouette::assembleSpectral(
      alouette::EquationSystem("geom_heat")
          .addField("T", alouette::FieldLayout::Conserved)
          .addEquation(alouette::heat("T", 1.0, 0.4)));
  constexpr double kDt = 0.01;

  // 1D line grid (16x1x1), R2C & C2C.
  {
    alouette::SpectralGrid g1(16, 1, kTwoPi, 1.0);
    for (const auto kind : {alouette::FftKind::R2C, alouette::FftKind::C2C}) {
      alouette::StabilizedSemiImplicit s(g1, *model, kDt, nullptr, kind);
      for (int i = 0; i < 16; ++i) {
        s.field(0).host(i, 0, 0) = 0.5 + 0.2 * std::cos(2.0 * i * s.grid().dx);
      }
      s.step();
      const double gain = 1.0 / (1.0 + kDt * 0.4 * 4.0);
      for (int i = 0; i < 16; ++i) {
        const double expected = 0.5 + 0.2 * gain * std::cos(2.0 * i * s.grid().dx);
        requireClose(s.field(0).host(i, 0, 0), expected, 1e-12,
                     std::string("1D line heat (") + fftLabel(kind) + ")");
      }
    }
  }

  // Odd 2D grid (25x19x1), R2C & C2C.
  {
    alouette::SpectralGrid g_odd(25, 19, kTwoPi, 2.0 * kTwoPi);
    const double kx = 2.0;
    const double ky = 1.5;
    const double q = kx * kx + ky * ky;
    const double gain = 1.0 / (1.0 + kDt * 0.4 * q);
    for (const auto kind : {alouette::FftKind::R2C, alouette::FftKind::C2C}) {
      alouette::StabilizedSemiImplicit s(g_odd, *model, kDt, nullptr, kind);
      for (int j = 0; j < 19; ++j) {
        for (int i = 0; i < 25; ++i) {
          s.field(0).host(i, j, 0) =
              1.0 + 0.3 * std::cos(kx * i * s.grid().dx + ky * j * s.grid().dy);
        }
      }
      s.step();
      requireClose(projectCos2d(s.field(0), s.grid(), kx, ky) / 0.3, gain, 1e-12,
                   std::string("odd 2D heat (") + fftLabel(kind) + ")");
    }
  }

  // 3D grid (16x12x8) with actual z-variation, R2C & C2C.
  {
    alouette::SpectralGrid g3(16, 12, 8, kTwoPi, kTwoPi, kTwoPi);
    const double q = 1.0 + 1.0 + 4.0;  // mode (1, 1, 2)
    const double gain = 1.0 / (1.0 + kDt * 0.4 * q);
    for (const auto kind : {alouette::FftKind::R2C, alouette::FftKind::C2C}) {
      alouette::StabilizedSemiImplicit s(g3, *model, kDt, nullptr, kind);
      for (int k = 0; k < 8; ++k) {
        for (int j = 0; j < 12; ++j) {
          for (int i = 0; i < 16; ++i) {
            const double x = i * s.grid().dx;
            const double y = j * s.grid().dy;
            const double z = k * s.grid().dz;
            s.field(0).host(i, j, k) =
                0.7 + 0.25 * std::cos(x + y + 2.0 * z);
          }
        }
      }
      s.step();
      double max_err = 0.0;
      for (int k = 0; k < 8; ++k) {
        for (int j = 0; j < 12; ++j) {
          for (int i = 0; i < 16; ++i) {
            const double x = i * s.grid().dx;
            const double y = j * s.grid().dy;
            const double z = k * s.grid().dz;
            const double exact = 0.7 + 0.25 * gain * std::cos(x + y + 2.0 * z);
            max_err = std::fmax(max_err,
                                std::fabs(s.field(0).host(i, j, k) - exact));
          }
        }
      }
      require(max_err <= 1e-12, "3D heat z-variation max_abs_error <= 1e-12");
    }
  }

  // Warmed transfer/allocation check on 64x64x1.
  {
    alouette::SpectralGrid g64(64, 64, 64.0, 64.0);
    alouette::StabilizedSemiImplicit s(g64, *model, kDt, nullptr,
                                       alouette::FftKind::R2C);
    for (int i = 0; i < 3; ++i) {
      s.step();
    }
    const auto tx0 = alouette::fieldTransfers();
    const auto st0 = alouette::fieldStorageBytes();
    for (int i = 0; i < 10; ++i) {
      s.step();
    }
    const auto tx1 = alouette::fieldTransfers();
    const auto st1 = alouette::fieldStorageBytes();
    require(tx1.host_to_device_bytes == tx0.host_to_device_bytes &&
                tx1.device_to_host_bytes == tx0.device_to_host_bytes,
            "zero H2D/D2H transfers during warmed Host steps");
    require(st1.host == st0.host && st1.device == st0.device,
            "constant FieldStorageBytes during warmed Host steps");
  }

  // CPU-only Device refusal check.
  if (!alouette::deviceExecutionCompiled()) {
    alouette::SpectralGrid g16(16, 16, kTwoPi, kTwoPi);
    bool threw = false;
    try {
      alouette::StabilizedSemiImplicit s(g16, *model, kDt, nullptr,
                                         alouette::FftKind::R2C,
                                         alouette::ExecutionKind::Device);
      (void)s;
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    require(threw, "CPU-only build refuses Device execution for SpectralModel");
  }
}

/**
 * \brief Verify frozen external input and simultaneous two-field coupled-mode matrix oracle.
 */
void testFrozenInputAndCoupledMatrixOracle() {
  constexpr int kNx = 32;
  constexpr int kNy = 24;
  constexpr double kLx = kTwoPi;
  constexpr double kLy = 2.0 * kTwoPi;
  constexpr double kKx = 2.0;
  constexpr double kKy = 1.5;
  constexpr double kQ = kKx * kKx + kKy * kKy;  // 6.25
  constexpr double kH = 0.01;
  alouette::SpectralGrid grid(kNx, kNy, kLx, kLy);

  // Part A: frozen input T driving reactionDiffusion("u", 0.4, "0.5*(T - u)").
  {
    alouette::EquationSystem sys("frozen_drive");
    sys.addField("u", alouette::FieldLayout::Conserved);
    sys.addInput("T", alouette::FieldLayout::Nonconserved);
    sys.addEquation(alouette::reactionDiffusion("u", 0.4, "0.5*(T - u)"));
    auto model = alouette::assembleSpectral(sys);
    const int su = model->fieldSlot("u");
    const int st = model->fieldSlot("T");
    require(!model->conservesMass(su) && !model->conservesMass(st),
            "driven u and frozen T both report conservesMass == false");

    alouette::StabilizedSemiImplicit s(grid, *model, kH);
    for (int j = 0; j < kNy; ++j) {
      for (int i = 0; i < kNx; ++i) {
        s.field(st).host(i, j, 0) = 2.0;
        s.field(su).host(i, j, 0) = 0.4;
      }
    }
    for (int n = 0; n < 3; ++n) {
      s.step();
    }
    requireClose(s.field(st).host(5, 7, 0), 2.0, 0.0, "frozen T untouched");
    double u_exact = 0.4;
    for (int n = 0; n < 3; ++n) {
      u_exact = u_exact + kH * 0.5 * (2.0 - u_exact);
    }
    requireClose(s.field(su).host(5, 7, 0), u_exact, 1e-13,
                 "u driven by T=2.0");

    // Change frozen T between steps and verify response.
    for (int j = 0; j < kNy; ++j) {
      for (int i = 0; i < kNx; ++i) {
        s.field(st).host(i, j, 0) = -1.0;
      }
    }
    s.step();
    u_exact = u_exact + kH * 0.5 * (-1.0 - u_exact);
    requireClose(s.field(su).host(5, 7, 0), u_exact, 1e-13,
                 "u responds to changed frozen T=-1.0");
  }

  // Part B: two-field simultaneous coupled-mode matrix oracle, both registration orders.
  constexpr double kCu = 2.0, kDu = 0.6;
  constexpr double kCv = 1.5, kDv = 0.4;
  constexpr double kRuu = -0.3 / kCu, kRuv = 0.5 / kCu;
  constexpr double kRvu = 0.4 / kCv, kRvv = -0.2 / kCv;
  constexpr double kLu = -kDu * kQ / kCu;
  constexpr double kLv = -kDv * kQ / kCv;
  constexpr double kMu0 = 0.5, kAu0 = 0.2;
  constexpr double kMv0 = -0.3, kAv0 = 0.15;

  const double m_u1 = (1.0 + kH * kRuu) * kMu0 + (kH * kRuv) * kMv0;
  const double m_v1 = (kH * kRvu) * kMu0 + (1.0 + kH * kRvv) * kMv0;
  const double a_u1 =
      ((1.0 + kH * kRuu) * kAu0 + (kH * kRuv) * kAv0) / (1.0 - kH * kLu);
  const double a_v1 =
      ((kH * kRvu) * kAu0 + (1.0 + kH * kRvv) * kAv0) / (1.0 - kH * kLv);
  const double a_v1_gs =
      ((kH * kRvu) * a_u1 + (1.0 + kH * kRvv) * kAv0) / (1.0 - kH * kLv);
  require(std::fabs(a_v1 - a_v1_gs) > 1e-6,
          "oracle distinguishes simultaneous update from sequential Gauss-Seidel");

  auto run_order = [&](bool swap_order) {
    alouette::EquationSystem sys(swap_order ? "coupled_vu" : "coupled_uv");
    if (!swap_order) {
      sys.addField("u", alouette::FieldLayout::Conserved);
      sys.addField("v", alouette::FieldLayout::Conserved);
      sys.addEquation(
          alouette::reactionDiffusion("u", kCu, kDu, "-0.3*u + 0.5*v"));
      sys.addEquation(
          alouette::reactionDiffusion("v", kCv, kDv, "0.4*u - 0.2*v"));
    } else {
      sys.addField("v", alouette::FieldLayout::Conserved);
      sys.addField("u", alouette::FieldLayout::Conserved);
      sys.addEquation(
          alouette::reactionDiffusion("v", kCv, kDv, "0.4*u - 0.2*v"));
      sys.addEquation(
          alouette::reactionDiffusion("u", kCu, kDu, "-0.3*u + 0.5*v"));
    }
    auto model = alouette::assembleSpectral(sys);
    const int su = model->fieldSlot("u");
    const int sv = model->fieldSlot("v");
    alouette::StabilizedSemiImplicit s(grid, *model, kH);
    for (int j = 0; j < kNy; ++j) {
      const double y = j * s.grid().dy;
      for (int i = 0; i < kNx; ++i) {
        const double x = i * s.grid().dx;
        const double cs = std::cos(kKx * x + kKy * y);
        s.field(su).host(i, j, 0) = kMu0 + kAu0 * cs;
        s.field(sv).host(i, j, 0) = kMv0 + kAv0 * cs;
      }
    }
    s.step();
    double max_u = 0.0;
    double max_v = 0.0;
    for (int j = 0; j < kNy; ++j) {
      const double y = j * s.grid().dy;
      for (int i = 0; i < kNx; ++i) {
        const double x = i * s.grid().dx;
        const double cs = std::cos(kKx * x + kKy * y);
        max_u = std::fmax(
            max_u, std::fabs(s.field(su).host(i, j, 0) - (m_u1 + a_u1 * cs)));
        max_v = std::fmax(
            max_v, std::fabs(s.field(sv).host(i, j, 0) - (m_v1 + a_v1 * cs)));
      }
    }
    require(max_u <= 1e-12 && max_v <= 1e-12,
            swap_order ? "swapped coupled matrix oracle <= 1e-12"
                       : "coupled matrix oracle <= 1e-12");
    return std::pair{s.field(su).host(3, 5, 0), s.field(sv).host(3, 5, 0)};
  };

  const auto p_uv = run_order(false);
  const auto p_vu = run_order(true);
  requireClose(p_uv.first, p_vu.first, 1e-13, "order-independent u");
  requireClose(p_uv.second, p_vu.second, 1e-13, "order-independent v");
}

/**
 * \brief Measure warmed Host heat timings on 64^2 and 512^2 (P11 P2 slice).
 */
void testHostHeatBaselineTiming() {
  auto model = alouette::assembleSpectral(
      alouette::EquationSystem("timing_heat")
          .addField("T", alouette::FieldLayout::Conserved)
          .addEquation(alouette::heat("T", 1.0, 0.5)));

  constexpr int kTrials = 5;
  for (const auto [n, warm, steps] :
       {std::array<int, 3>{64, 3, 20}, std::array<int, 3>{512, 2, 6}}) {
    alouette::SpectralGrid grid(n, n, static_cast<double>(n),
                                static_cast<double>(n));
    const auto t_ctor = Clock::now();
    alouette::StabilizedSemiImplicit solver(grid, *model, 0.01, nullptr,
                                            alouette::FftKind::R2C);
    const double ctor_ms = elapsedMs(t_ctor);
    const auto w = solver.workloadReport();
    const auto tx0 = alouette::fieldTransfers();

    for (int j = 0; j < n; ++j) {
      for (int i = 0; i < n; ++i) {
        solver.field(0).host(i, j, 0) = 1.0 + 0.1 * std::sin(kTwoPi * i / n);
      }
    }
    const auto t_first = Clock::now();
    solver.step();
    const double first_ms = elapsedMs(t_first);

    std::array<double, kTrials> ms{};
    for (int t = 0; t < kTrials; ++t) {
      for (int s = 0; s < warm; ++s) solver.step();
      const auto t0 = Clock::now();
      for (int s = 0; s < steps; ++s) solver.step();
      ms[static_cast<std::size_t>(t)] = elapsedMs(t0) / steps;
    }
    const auto tx1 = alouette::fieldTransfers();
    std::sort(ms.begin(), ms.end());
    std::printf(
        "[P2 heat %dx%d r2c] ctor=%.3fms first=%.3fms step_med=%.4fms "
        "[%.4f,%.4f] xforms/step=%zu bytes=%zu h2d=%zu d2h=%zu\n",
        n, n, ctor_ms, first_ms, ms[kTrials / 2], ms.front(), ms.back(),
        w.transformsPerStep(), w.totalBytes(),
        tx1.host_to_device_bytes - tx0.host_to_device_bytes,
        tx1.device_to_host_bytes - tx0.device_to_host_bytes);
  }
}

}  // namespace

/**
 * \brief Entry point for P2 spectral heat and coupled-mode checks.
 * \param argc Argument count forwarded to Runtime::init.
 * \param argv Argument vector forwarded to Runtime::init.
 * \return 0 on success, 1 on failure.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  int rc = 0;
  try {
    testHeatModeOracle();
    testNoEnergyRefusalAndZeroExtraBuffers();
    testGeometryCoverageAndResidency();
    testFrozenInputAndCoupledMatrixOracle();
    testHostHeatBaselineTiming();
    std::printf("PASS: test_spectral_heat\n");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    rc = 1;
  }
  alouette::Runtime::finalize();
  return rc;
}
