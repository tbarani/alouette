// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file test_equation_groups.cxx
 * \brief P3 verification: exact-key density grouping, §6.1 group-modes analytic
 *        oracle (with negative control), multi-field coexistence, 3D/MPI,
 *        legacy-interface guards, and instrumented FFT counts.
 * \author Tommaso Barani
 */

#include "alouette/assembly/SpectralAssembly.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/equations/Equation.h"
#include "alouette/equations/EquationSystem.h"
#include "alouette/equations/Recipes.h"
#include "alouette/time/AdamsBashforthMoulton.h"
#include "alouette/time/StabilizedSemiImplicit.h"
#include "assembly/SpectralDeviceHooks.h"
#include "time/DeviceStep.h"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numbers>
#include <stdexcept>
#include <string>

namespace {

constexpr double kTwoPi = 2.0 * std::numbers::pi;

int derived_launches = 0;

/**
 * \brief Count actual derived materialization kernels through Kokkos Tools.
 * \param name Kernel label.
 * \param device Device identifier (unused).
 * \param id Kernel identifier (unused).
 */
void countDerivedLaunch(const char* name, [[maybe_unused]] std::uint32_t device,
                        [[maybe_unused]] std::uint64_t* id) {
  if (std::strcmp(name, "alouette::assembly::evalDerived") == 0) {
    ++derived_launches;
  }
}

/**
 * \brief Throw when an assertion fails.
 * \param condition Required condition.
 * \param msg       Diagnostic description.
 */
void require(bool condition, const std::string& msg) {
  if (!condition) {
    throw std::runtime_error("test_equation_groups failed: " + msg);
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
        "test_equation_groups mismatch in " + msg + ": got " +
        std::to_string(got) + ", expected " + std::to_string(expected) +
        " (err=" + std::to_string(err) + ", tol=" + std::to_string(tol) + ")");
  }
}

/**
 * \brief Global maximum across `comm`.
 * \param local_max Rank-local maximum.
 * \param comm      MPI communicator.
 * \return Global maximum.
 */
double globalMax(double local_max, MPI_Comm comm) {
  double out = 0.0;
  MPI_Allreduce(&local_max, &out, 1, MPI_DOUBLE, MPI_MAX, comm);
  return out;
}

/**
 * \brief Global mean of a distributed 2D field.
 * \param f     Local field slab.
 * \param cells Global cell count.
 * \param comm  MPI communicator.
 * \return Global mean.
 */
double globalMean(const alouette::Field<double>& f, std::size_t cells,
                  MPI_Comm comm) {
  double local_sum = 0.0;
  for (int k = 0; k < f.extent(2); ++k) {
    for (int j = 0; j < f.extent(1); ++j) {
      for (int i = 0; i < f.extent(0); ++i) {
        local_sum += f.host(i, j, k);
      }
    }
  }
  double global_sum = 0.0;
  MPI_Allreduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, comm);
  return global_sum / static_cast<double>(cells);
}

/// \brief Reject undefined gradients and invalid reference splits before stepping.
void testTransportResolution() {
  const auto resolve_term = [](const std::string& input, const std::string& coefficient,
                               double ref) {
    alouette::EquationSystem sys("transport_resolution");
    sys.addField("u").addInput("v").addDerived("square", "v*v");
    sys.addEquation(alouette::Equation("u").add(alouette::transport(input, coefficient, ref)));
    return alouette::resolve(sys);
  };
  const auto reject = [&](const std::string& input, const std::string& coefficient, double ref) {
    try {
      (void)resolve_term(input, coefficient, ref);
    } catch (const std::invalid_argument&) {
      return;
    }
    require(false, "invalid transport accepted: " + input + ", " + coefficient);
  };
  reject("square", "1", 0.0);
  reject("missing", "1", 0.0);
  reject("u", "missing", 0.0);
  reject("v", "1", 0.5);
  reject("u", "1", -0.5);
  const auto base = resolve_term("u", "square", 0.0);
  require(!base.equivalentPhysics(resolve_term("v", "square", 0.0)),
          "transport gradient operand affects identity");
  require(!base.equivalentPhysics(resolve_term("u", "square + 1", 0.0)),
          "transport coefficient affects identity");
}

/**
 * \brief Check filtered conservative fluxes against independent Fourier amplitudes.
 * \param comm MPI communicator.
 */
void testTransport(MPI_Comm comm) {
  constexpr int kN = 24;
  constexpr double kDt = 0.01;
  for (const double ref : {0.0, 0.75}) {
    alouette::EquationSystem sys("transport_modes");
    sys.addField("u").addField("w").addInput("a").addDerived("diff", "2 + a");
    sys.addEquation(alouette::Equation("u").add(alouette::transport("u", "diff", ref)))
        .addEquation(alouette::Equation("w")
                         .add(alouette::transport("u", "diff"))
                         .add(alouette::transport("u", "0.5")));
    auto model = alouette::assembleSpectral(sys);
    const auto u = model->fieldCapabilities(0);
    const auto w = model->fieldCapabilities(1);
    const auto a = model->fieldCapabilities(2);
    require(u.needs_gradient && u.has_flux && !w.needs_gradient && w.has_flux &&
                !a.needs_gradient && !a.has_flux && a.frozen,
            "two flux targets share only the gradient of u");
    alouette::SpectralGrid grid(kN, kN, kTwoPi, kTwoPi);
    alouette::StabilizedSemiImplicit solver(grid, *model, kDt,
                                           reinterpret_cast<void*>(comm));  // MPI_Comm as void*
    auto& field = solver.field(0);
    for (int j = 0; j < field.extent(1); ++j) {
      for (int i = 0; i < field.extent(0); ++i) {
        const double x = (solver.localX0() + i) * solver.grid().dx;
        field.host(i, j) = 1.0 + std::cos(3 * x);
        solver.field(1).host(i, j) = -0.5;
        solver.field(2).host(i, j) = 0.5 * (std::cos(x) + std::cos(6 * x) + std::cos(10 * x));
      }
    }
    solver.step();
    requireClose(globalMean(field, kN * kN, comm), 1.0, 2e-13, "transport mean");
    requireClose(globalMean(solver.field(1), kN * kN, comm), -0.5, 2e-13, "summed flux mean");
    double error = 0.0;
    for (int j = 0; j < field.extent(1); ++j) {
      for (int i = 0; i < field.extent(0); ++i) {
        const double x = (solver.localX0() + i) * solver.grid().dx;
        // cos(m x) sin(3x) gives signed frequencies 3 +/- m. Input mode 10
        // must not feed mode 7; output mode 9 from m=6 must be filtered.
        const auto increment = [x](double split, double extra) {
          const auto mode = [x, split](int k) {
            return std::cos(k * x) / (1.0 + kDt * split * k * k);
          };
          return kDt * (-1.5 * mode(2) + (-18.0 + 2.25 - 9 * extra) * mode(3) - 3 * mode(4));
        };
        const double expected = 1.0 + std::cos(3 * x) + increment(ref, 0.0);
        error = std::max(error, std::abs(field.host(i, j) - expected));
        error = std::max(error, std::abs(solver.field(1).host(i, j) + 0.5 - increment(0.0, 0.5)));
      }
    }
    requireClose(globalMax(error, comm), 0.0, 2e-12, "filtered flux and single split compensation");
  }
}

/**
 * \brief Exercise a frozen gradient and simultaneous local source along z.
 * \param comm MPI communicator.
 */
void testFrozenTransport3D(MPI_Comm comm) {
  alouette::EquationSystem sys("frozen_transport");
  sys.addField("u").addInput("v");
  sys.addEquation(alouette::Equation("u")
                      .add(alouette::transport("v", "2"))
                      .add(alouette::reaction("0.5")));
  auto model = alouette::assembleSpectral(sys);
  const auto v = model->fieldCapabilities(1);
  require(v.frozen && v.needs_gradient && !v.has_flux, "frozen transport operand");
  alouette::SpectralGrid grid(16, 12, 8, kTwoPi, kTwoPi, kTwoPi);
  alouette::StabilizedSemiImplicit solver(grid, *model, 0.01,
                                         reinterpret_cast<void*>(comm));  // MPI_Comm as void*
  auto& drive = solver.field(1);
  double error = 0.0;
  for (int step = 0; step <= 1; ++step) {
    if (step == 1) {
      solver.step();
    }
    for (int k = 0; k < drive.extent(2); ++k) {
      const double sample = std::sin((solver.localZ0() + k) * solver.grid().dz);
      for (int j = 0; j < drive.extent(1); ++j) {
        for (int i = 0; i < drive.extent(0); ++i) {
          if (step == 0) {
            drive.host(i, j, k) = sample;
            solver.field(0).host(i, j, k) = 0.0;
          } else {
            error = std::max(error, std::abs(drive.host(i, j, k) - sample));
            const double expected = 0.01 * (0.5 - 2.0 * sample);
            error = std::max(error, std::abs(solver.field(0).host(i, j, k) - expected));
          }
        }
      }
    }
  }
  requireClose(globalMax(error, comm), 0.0, 2e-13, "frozen z gradient plus local source");
}

/// \brief Check derived dependency diagnostics and the spatial-operator refusal.
void testDerivedResolution() {
  const auto reject = [](const alouette::EquationSystem& system, const std::string& diagnostic) {
    try {
      (void)alouette::resolve(system);
    } catch (const std::invalid_argument& err) {
      require(std::string(err.what()).find(diagnostic) != std::string::npos, err.what());
      return;
    }
    require(false, "resolve should reject: " + diagnostic);
  };
  alouette::EquationSystem sys("derived_errors");
  sys.addField("u").addEquation(alouette::Equation("u").add(alouette::reaction("u")));
  auto bad = sys;
  bad.addDerived("a", "missing + u");
  reject(bad, "derived['a'].deps: unknown dependency 'missing'");
  bad = sys;
  bad.addDerived("a", "b").addDerived("b", "a");
  reject(bad, "a -> b -> a");
  bad = sys;
  bad.addDerived("a", "a");
  reject(bad, "a -> a");
  bad = sys;
  bad.addDerived("u", "1");
  reject(bad, "shadows a field/input or parameter");
  bad = sys;
  bad.addDerived("a", "u*u").addDerived("b", "grad(a)");
  reject(bad, "derived['b']");
  bad = sys;
  bad.addDerived("a", "u*u").setGradientEnergy("a", 1.0);
  reject(bad, "unknown field 'a'");
}

/**
 * \brief Compare full-state reporting with the filtered sampling used by two targets.
 * \param comm MPI communicator.
 */
void testDerivedStages(MPI_Comm comm) {
  constexpr int kN = 16;
  constexpr double kDt = 0.125;
  alouette::EquationSystem sys("derived_stage");
  sys.addField("u").addField("v").addInput("drive").setParameter("gain", 2.0);
  sys.addDerived("source", "gain * squared")
      .addDerived("squared", "drive * drive")
      .addDerived("output_only", "drive + 1");
  sys.addEquation(alouette::Equation("u").add(alouette::reaction("source")))
      .addEquation(alouette::Equation("v").add(alouette::reaction("source + squared")));
  auto model = alouette::assembleSpectral(sys);
  const auto& resolved = model->resolvedSystem();
  require(resolved.nFields() == 3 && resolved.readFields() == std::vector<std::string>{"drive"},
          "derived slots do not alter layout and propagate physical reads");
  require(!model->needsGradients(), "local derived slots require no spatial derivatives");
  auto changed = sys;
  changed.setParameter("gain", 3.0);
  require(!resolved.equivalentPhysics(alouette::resolve(changed)), "derived binding affects identity");

  alouette::SpectralGrid grid(kN, kN, kTwoPi, kTwoPi);
  alouette::StabilizedSemiImplicit solver(grid, *model, kDt,
                                         reinterpret_cast<void*>(comm));  // MPI_Comm as void*
  auto& drive = solver.field(2);
  alouette::Field<double> report("report", drive.extent(0), drive.extent(1), drive.extent(2));
  double expected_u = 0.0;
  double expected_v = 0.0;
  for (const double base : {1.0, 2.0}) {
    for (int j = 0; j < drive.extent(1); ++j) {
      for (int i = 0; i < drive.extent(0); ++i) {
        const double x = (solver.localX0() + i) * solver.grid().dx;
        drive.host(i, j) = base + std::cos(7.0 * x);
      }
    }
    const alouette::ConstFields state{std::cref(solver.field(0)), std::cref(solver.field(1)),
                                     std::cref(drive)};
    require(!model->derivedField("absent", state, report), "unknown output is not provided");
    require(model->derivedField("source", state, report), "named output is provided");
    double local_error = 0.0;
    for (int j = 0; j < drive.extent(1); ++j) {
      for (int i = 0; i < drive.extent(0); ++i) {
        const double sample = drive.host(i, j);
        local_error = std::max(local_error, std::abs(report.host(i, j) - 2.0 * sample * sample));
      }
    }
    requireClose(globalMax(local_error, comm), 0.0, 2e-14, "output uses full-state samples");

    derived_launches = 0;
    Kokkos::Tools::Experimental::set_begin_parallel_for_callback(countDerivedLaunch);
    try {
      solver.step();
    } catch (...) {
      Kokkos::Tools::Experimental::set_begin_parallel_for_callback(nullptr);
      throw;
    }
    Kokkos::Tools::Experimental::set_begin_parallel_for_callback(nullptr);
    requireClose(globalMax(std::abs(derived_launches - 2), comm), 0.0, 0.0,
                 "stage samples each shared slot once and skips output-only slots");
    expected_u += kDt * 2.0 * base * base;
    expected_v += kDt * 3.0 * base * base;
    local_error = 0.0;
    for (int j = 0; j < drive.extent(1); ++j) {
      for (int i = 0; i < drive.extent(0); ++i) {
        local_error = std::max(local_error, std::abs(solver.field(0).host(i, j) - expected_u));
        local_error = std::max(local_error, std::abs(solver.field(1).host(i, j) - expected_v));
      }
    }
    requireClose(globalMax(local_error, comm), 0.0, 2e-13, "both targets consume fresh filtered chain");
  }
}

/**
 * \brief Verify exact-key grouping rules and multi-group legacy guards.
 */
void testPlanGroupingAndGuards() {
  // 1, -0.6q, 1 -> exactly 2 groups (Identity [0,2], ScaledLaplacian [1]).
  {
    alouette::EquationSystem sys("grp_merge");
    sys.addField("c", alouette::FieldLayout::Conserved);
    sys.addEquation(alouette::Equation("c", 1.0)
                        .add(alouette::reaction("0.1"))
                        .add(alouette::scaledLaplacian(0.6, "0.8*c"))
                        .add(alouette::reaction("0.2")));
    const auto r = alouette::resolve(sys);
    const auto& groups = r.equations()[0].density_groups;
    require(groups.size() == 2, "1, -0.6q, 1 produces exactly 2 groups");
    require(groups[0].multiplier_kind == alouette::MultiplierKind::Identity &&
                groups[0].rhs_indices.size() == 2 &&
                groups[0].rhs_indices[0] == 0 && groups[0].rhs_indices[1] == 2,
            "first group merges identity reactions in order");
    require(groups[1].multiplier_kind ==
                    alouette::MultiplierKind::ScaledLaplacian &&
                groups[1].k2_factor == -0.6 &&
                groups[1].rhs_indices.size() == 1 &&
                groups[1].rhs_indices[0] == 1,
            "second group is scaled Laplacian -0.6*k^2");

    auto model = alouette::assembleSpectral(r);
    require(model->hasMultiGroupDensity() && model->densityGroupCount() == 2,
            "SpectralModel reports multi-group density count 2");

    alouette::SpectralGrid grid(8, 8, kTwoPi, kTwoPi);
    alouette::Field<std::complex<double>> P("P", 8, 8, 1);
    bool threw_p = false;
    try {
      model->nonlinearSymbol(0, grid, P);
    } catch (const std::logic_error&) {
      threw_p = true;
    }
    require(threw_p, "multi-group nonlinearSymbol refuses legacy query");

    alouette::Field<double> u("u", 8, 8, 1);
    alouette::Field<double> N("N", 8, 8, 1);
    bool threw_rhs = false;
    try {
      model->explicitRhs({std::cref(u)}, {std::ref(N)});
    } catch (const std::logic_error&) {
      threw_rhs = true;
    }
    require(threw_rhs, "multi-group explicitRhs refuses legacy query");
  }

  // -0.6q, -0.4q -> 2 groups; -0.6q, -0.6q -> 1 group; pure linear -> 0 groups.
  {
    alouette::EquationSystem s_diff("grp_distinct");
    s_diff.addField("c", alouette::FieldLayout::Conserved);
    s_diff.addEquation(alouette::Equation("c")
                           .add(alouette::scaledLaplacian(0.6, "c"))
                           .add(alouette::scaledLaplacian(0.4, "c")));
    require(alouette::resolve(s_diff).equations()[0].density_groups.size() == 2,
            "-0.6q and -0.4q stay distinct");

    alouette::EquationSystem s_same("grp_same");
    s_same.addField("c", alouette::FieldLayout::Conserved);
    s_same.addEquation(alouette::Equation("c")
                           .add(alouette::scaledLaplacian(0.6, "0.3*c"))
                           .add(alouette::scaledLaplacian(0.6, "0.5*c")));
    require(alouette::resolve(s_same).equations()[0].density_groups.size() == 1,
            "-0.6q and -0.6q merge into 1 group");

    alouette::EquationSystem s_lin("grp_zero");
    s_lin.addField("c", alouette::FieldLayout::Conserved);
    s_lin.addEquation(alouette::Equation("c")
                          .add(alouette::selfDiffusion(0.5))
                          .add(alouette::biharmonic(0.09)));
    const auto r_lin = alouette::resolve(s_lin);
    require(r_lin.equations()[0].density_groups.empty() &&
                r_lin.equations()[0].balance == alouette::BalanceClass::Closed,
            "pure diffusion+biharmonic has 0 groups and Closed balance");
  }

  // Explicit Closed refuses LocalReaction, accepts ScaledLaplacian + Biharmonic.
  {
    alouette::EquationSystem s_closed("grp_closed_ok");
    s_closed.addField("c", alouette::FieldLayout::Conserved);
    s_closed.addEquation(alouette::Equation("c")
                             .setBalance(alouette::BalanceClass::Closed)
                             .add(alouette::biharmonic(0.09))
                             .add(alouette::scaledLaplacian(0.6, "0.8*c")));
    const auto r = alouette::resolve(s_closed);
    require(r.equations()[0].balance == alouette::BalanceClass::Closed,
            "Closed accepts biharmonic + scaledLaplacian");
  }

  // Anti-dissipative biharmonic refused.
  {
    alouette::EquationSystem s_bad("bad_bih");
    s_bad.addField("c", alouette::FieldLayout::Conserved);
    s_bad.addEquation(alouette::Equation("c").add(-alouette::biharmonic(0.1)));
    bool threw = false;
    try {
      (void)alouette::resolve(s_bad);
    } catch (const std::invalid_argument& e) {
      threw = std::string(e.what()).find("equations[0].rhs[0].coefficient") !=
              std::string::npos;
    }
    require(threw, "negative biharmonic coefficient refused with path");
  }
}

/**
 * \brief Verify density evaluation accepts the highest field slot and rejects missing inputs.
 */
void testDensityGroupInputBounds() {
  constexpr int kLastSlot = alouette::kMaxEquationFields - 1;
  constexpr double kInput = 0.25;
  constexpr double kSentinel = -1.0;
  alouette::Field<double> input("input", 1, 1, 1);
  alouette::Field<double> output("output", 1, 1, 1);
  input.host(0, 0) = kInput;
  alouette::ConstFields fields(alouette::kMaxEquationFields, std::cref(input));

  alouette::detail::ReactionGroupPackPod group{};
  group.n_terms = 2;
  auto& expr = group.terms[0].expr;
  expr.program = alouette::ScalarExpr::compile("u", {"u"}).program();
  expr.n_vars = 1;
  expr.field_idx[0] = kLastSlot;
  auto& bulk_term = group.terms[1];
  bulk_term.eval_kind = alouette::detail::LocalTermEvalKind::BulkDerivative;
  bulk_term.bulk_law_idx = 0;
  bulk_term.bulk_arg_idx = 0;
  std::vector<alouette::detail::BulkLawPod> bulk_laws(1);
  bulk_laws[0].n_fields = 1;
  bulk_laws[0].field_slots[0] = kLastSlot;

  const auto evaluate = [&] {
    alouette::detail::evalAssembledDensityGroup(group, bulk_laws, fields, output,
                                                alouette::ExecutionKind::Host);
  };
  evaluate();
  // u + 2*u*(1-u)*(1-2*u) for the default unit-height double well.
  requireClose(output.host(0, 0), 0.4375, 0.0, "density group at input capacity");

  const auto requireRejected = [&](const std::string& diagnostic) {
    output.host(0, 0) = kSentinel;
    bool rejected = false;
    try {
      evaluate();
    } catch (const std::invalid_argument& e) {
      rejected = std::string(e.what()).find(diagnostic) != std::string::npos;
    }
    require(rejected, "density group rejects " + diagnostic);
    requireClose(output.host(0, 0), kSentinel, 0.0, "rejected density leaves output untouched");
  };
  fields.push_back(std::cref(input));
  requireRejected("input field capacity exceeded");
  fields.pop_back();
  fields.pop_back();
  requireRejected("missing input field slot");  // Scalar expression references the missing slot.
  expr.field_idx[0] = 0;
  requireRejected("missing input field slot");  // Only the bulk derivative now needs that slot.
}

/**
 * \brief §6.1 group-modes analytic oracle across S=0/nonzero, two modes, R2C/C2C.
 * \param comm MPI communicator.
 */
void testGroupModesOracle(MPI_Comm comm) {
  void* opaque = reinterpret_cast<void*>(comm);  // MPI_Comm handle as void*
  constexpr int kNx = 32;
  constexpr int kNy = 24;
  constexpr double kLx = kTwoPi;
  constexpr double kLy = 2.0 * kTwoPi;
  constexpr double kM = 0.6;
  constexpr double kKappa = 0.15;
  constexpr double kAlpha = 0.8;
  constexpr double kBeta = -0.2;
  constexpr double kMean0 = 0.4;
  constexpr double kAmp0 = 0.05;
  constexpr double kR0 = 0.3;
  constexpr double kH = 0.01;

  struct Mode {
    int mx;
    int my;
    double kx;
    double ky;
    double q;
  };
  const Mode modes[] = {
      {2, 3, 2.0, 1.5, 6.25},
      {1, 1, 1.0, 0.5, 1.25},
  };

  for (const double S : {0.0, 0.25}) {
    alouette::EquationSystem sys("group_mode_oracle");
    sys.addField("c", alouette::FieldLayout::Conserved, S, kKappa);
    sys.addEquation(
        alouette::Equation("c", 1.0)
            .add(alouette::biharmonic(kM * kKappa))
            .add(alouette::scaledLaplacian(kM, "0.8*c"))
            .add(alouette::reaction("0.3 - 0.2*c")));
    auto model = alouette::assembleSpectral(sys);

    // Swapped order + split equal-key reactions.
    alouette::EquationSystem sys_sw("group_mode_swapped");
    sys_sw.addField("c", alouette::FieldLayout::Conserved, S, kKappa);
    sys_sw.addEquation(
        alouette::Equation("c", 1.0)
            .add(alouette::reaction("0.1 - 0.05*c"))
            .add(alouette::scaledLaplacian(kM, "0.8*c"))
            .add(alouette::reaction("0.2 - 0.15*c"))
            .add(alouette::biharmonic(kM * kKappa)));
    auto model_sw = alouette::assembleSpectral(sys_sw);
    require(model_sw->densityGroupCount() == 2,
            "swapped split reactions still form 2 groups");

    alouette::SpectralGrid grid(kNx, kNy, kLx, kLy);
    for (const auto kind : {alouette::FftKind::R2C, alouette::FftKind::C2C}) {
      for (const Mode& md : modes) {
        alouette::StabilizedSemiImplicit s1(grid, *model, kH, opaque, kind);
        alouette::StabilizedSemiImplicit s2(grid, *model_sw, kH, opaque, kind);
        for (auto* s : {&s1, &s2}) {
          auto& f = s->field(0);
          for (int j = 0; j < f.extent(1); ++j) {
            const double y = (s->localY0() + j) * s->grid().dy;
            for (int i = 0; i < f.extent(0); ++i) {
              const double x = (s->localX0() + i) * s->grid().dx;
              f.host(i, j, 0) = kMean0 + kAmp0 * std::cos(md.kx * x + md.ky * y);
            }
          }
        }
        s1.step();
        s2.step();

        const double expected_shift = kH * (kR0 + kBeta * kMean0) / (1.0 + kH * S);
        const double expected_gain =
            (1.0 + kH * S + kH * (kBeta - kM * md.q * kAlpha)) /
            (1.0 + kH * (S + kM * kKappa * md.q * md.q));
        const double wrong_gain =
            (1.0 + kH * S - kH * kM * md.q * (kAlpha + kBeta)) /
            (1.0 + kH * (S + kM * kKappa * md.q * md.q));

        const double obs_shift =
            globalMean(s1.field(0), kNx * kNy, comm) - kMean0;
        requireClose(obs_shift, expected_shift, 1e-13, "group mean shift");
        // Negative oracle: single -M*q on reaction misses mean shift & mode gain.
        require(std::fabs(obs_shift - 0.0) > 2e-3,
                "negative control separates mean shift from zero");
        require(std::fabs(expected_gain - wrong_gain) * kAmp0 > 1e-4,
                "negative control separates mode gain from wrong -M*q");

        double local_err = 0.0;
        double local_sw_diff = 0.0;
        const auto& f1 = s1.field(0);
        const auto& f2 = s2.field(0);
        for (int j = 0; j < f1.extent(1); ++j) {
          const double y = (s1.localY0() + j) * s1.grid().dy;
          for (int i = 0; i < f1.extent(0); ++i) {
            const double x = (s1.localX0() + i) * s1.grid().dx;
            const double exact = (kMean0 + expected_shift) +
                                 kAmp0 * expected_gain *
                                     std::cos(md.kx * x + md.ky * y);
            local_err = std::fmax(local_err, std::fabs(f1.host(i, j, 0) - exact));
            local_sw_diff = std::fmax(
                local_sw_diff, std::fabs(f1.host(i, j, 0) - f2.host(i, j, 0)));
          }
        }
        require(globalMax(local_err, comm) <= 1e-12,
                "group mode full-field max_abs_error <= 1e-12");
        require(globalMax(local_sw_diff, comm) <= 1e-14,
                "swapped split reactions match <= 1e-14");
      }
    }
  }

  // Zero-source control: mean conserved identically.
  {
    alouette::EquationSystem sys_zs("group_zero_src");
    sys_zs.addField("c", alouette::FieldLayout::Conserved, 0.0, kKappa);
    sys_zs.addEquation(alouette::Equation("c", 1.0)
                           .add(alouette::biharmonic(kM * kKappa))
                           .add(alouette::scaledLaplacian(kM, "0.8*c")));
    auto mzs = alouette::assembleSpectral(sys_zs);
    alouette::SpectralGrid grid(kNx, kNy, kLx, kLy);
    alouette::StabilizedSemiImplicit s(grid, *mzs, kH, opaque);
    for (int j = 0; j < s.field(0).extent(1); ++j) {
      const double y = (s.localY0() + j) * s.grid().dy;
      for (int i = 0; i < s.field(0).extent(0); ++i) {
        const double x = (s.localX0() + i) * s.grid().dx;
        s.field(0).host(i, j, 0) = kMean0 + kAmp0 * std::cos(2.0 * x + 1.5 * y);
      }
    }
    s.step();
    requireClose(globalMean(s.field(0), kNx * kNy, comm), kMean0, 1e-14,
                 "zero-source control conserves mean");
  }
}

/**
 * \brief Verify multi-field coexistence, 3D z-variation, and exact FFT counts.
 * \param comm MPI communicator.
 */
void testCoexistenceCountsAnd3D(MPI_Comm comm) {
  void* opaque = reinterpret_cast<void*>(comm);  // MPI_Comm handle as void*

  // Coexistence: c (2 groups), phi (1 group), w (0 groups), T (frozen input).
  alouette::EquationSystem sys("coexist_p3");
  sys.addField("phi", alouette::FieldLayout::Nonconserved);
  sys.addField("c", alouette::FieldLayout::Conserved);
  sys.addField("w", alouette::FieldLayout::Conserved);
  sys.addInput("T", alouette::FieldLayout::Nonconserved);
  sys.addEquation(
      alouette::Equation("phi").add(alouette::selfDiffusion(0.2)).add(
          alouette::reaction("0.1*(T - phi)")));
  sys.addEquation(alouette::Equation("c")
                      .add(alouette::biharmonic(0.09))
                      .add(alouette::scaledLaplacian(0.6, "0.8*c"))
                      .add(alouette::reaction("0.2*(T - c)")));
  sys.addEquation(alouette::Equation("w").add(alouette::selfDiffusion(0.5)));
  auto model = alouette::assembleSpectral(sys);
  require(model->densityGroupCount() == 3, "total density groups == 3");

  const int sphi = model->fieldSlot("phi");
  const int sc = model->fieldSlot("c");
  const int sw = model->fieldSlot("w");
  const int st = model->fieldSlot("T");

  // SSI substeps=1 and substeps=3 on R2C (hoisted) and C2C (unhoisted).
  alouette::SpectralGrid g2(16, 16, kTwoPi, kTwoPi);
  for (const auto kind : {alouette::FftKind::R2C, alouette::FftKind::C2C}) {
    for (const int nsub : {1, 3}) {
      alouette::StabilizedSemiImplicit s(g2, *model, 0.01, opaque, kind);
      s.setSubsteps(nsub);
      for (int j = 0; j < s.field(sw).extent(1); ++j) {
        const double y = (s.localY0() + j) * s.grid().dy;
        for (int i = 0; i < s.field(sw).extent(0); ++i) {
          const double x = (s.localX0() + i) * s.grid().dx;
          s.field(sphi).host(i, j, 0) = 0.5;
          s.field(sc).host(i, j, 0) = 0.4 + 0.05 * std::cos(x + y);
          s.field(sw).host(i, j, 0) = 1.0 + 0.2 * std::cos(x);
          s.field(st).host(i, j, 0) = 2.0;
        }
      }
      alouette::detail::resetExecutedTransformCounts(s);
      s.step();
      const auto exec = alouette::detail::executedTransformCounts(s);
      const auto w = s.workloadReport();
      require(w.grouped_density && w.density_groups == 3 &&
                  w.nonlinear_forward == 3,
              "workloadReport counts executed groups");
      require(exec.total() == w.exactTransformsPerStep(),
              "SSI instrumented FFT total matches exactTransformsPerStep");
      requireClose(s.field(st).host(0, 0, 0), 2.0, 0.0, "frozen T untouched");
    }
  }

  // Zero stale scratch on w over 3 steps.
  {
    alouette::StabilizedSemiImplicit s(g2, *model, 0.01, opaque);
    for (int j = 0; j < s.field(sw).extent(1); ++j) {
      for (int i = 0; i < s.field(sw).extent(0); ++i) {
        const double x = (s.localX0() + i) * s.grid().dx;
        s.field(sw).host(i, j, 0) = 1.0 + 0.2 * std::cos(x);
        s.field(st).host(i, j, 0) = 2.0;
      }
    }
    for (int n = 0; n < 3; ++n) {
      s.step();
    }
    const double g = 1.0 / (1.0 + 0.01 * 0.5);
    double local_err = 0.0;
    for (int j = 0; j < s.field(sw).extent(1); ++j) {
      for (int i = 0; i < s.field(sw).extent(0); ++i) {
        const double x = (s.localX0() + i) * s.grid().dx;
        const double exact = 1.0 + 0.2 * g * g * g * std::cos(x);
        local_err = std::fmax(local_err, std::fabs(s.field(sw).host(i, j, 0) - exact));
      }
    }
    require(globalMax(local_err, comm) <= 1e-12,
            "zero-group w has no stale scratch over 3 steps");
  }

  // 10 compatible reactions on CH still cost 2 density groups (NOT 11).
  {
    alouette::EquationSystem s10("ch_ten_rx");
    s10.addField("c", alouette::FieldLayout::Conserved);
    alouette::Equation eq("c");
    eq.add(alouette::biharmonic(0.09)).add(alouette::scaledLaplacian(0.6, "0.8*c"));
    for (int r = 0; r < 10; ++r) {
      eq.add(alouette::reaction("0.01"));
    }
    s10.addEquation(eq);
    auto m10 = alouette::assembleSpectral(s10);
    alouette::StabilizedSemiImplicit s(g2, *m10, 0.01, opaque);
    require(s.workloadReport().nonlinear_forward == 2,
            "CH + 10 compatible reactions reports 2 density forwards");
  }

  // ABM instrumented count agreement (corr_steps=0, corr_steps=2).
  for (const int csteps : {0, 2}) {
    alouette::AdamsBashforthMoulton abm(g2, *model, 0.01, opaque);
    abm.setCorrectorSteps(csteps);
    alouette::detail::resetExecutedTransformCounts(abm);
    abm.step();
    const auto exec = alouette::detail::executedTransformCounts(abm);
    require(exec.total() == abm.workloadReport().exactTransformsPerStep(),
            "ABM instrumented FFT total matches exactTransformsPerStep");
  }

  // 3D z-varying multi-group mode (16x12x8).
  {
    alouette::EquationSystem s3("grp_3d");
    s3.addField("c", alouette::FieldLayout::Conserved);
    s3.addEquation(alouette::Equation("c", 1.0)
                       .add(alouette::biharmonic(0.6 * 0.15))
                       .add(alouette::scaledLaplacian(0.6, "0.8*c"))
                       .add(alouette::reaction("0.3 - 0.2*c")));
    auto m3 = alouette::assembleSpectral(s3);
    alouette::SpectralGrid g3(16, 12, 8, kTwoPi, kTwoPi, kTwoPi);
    alouette::StabilizedSemiImplicit s(g3, *m3, 0.01, opaque);
    auto& f = s.field(0);
    for (int k = 0; k < f.extent(2); ++k) {
      const double z = (s.localZ0() + k) * s.grid().dz;
      for (int j = 0; j < f.extent(1); ++j) {
        const double y = (s.localY0() + j) * s.grid().dy;
        for (int i = 0; i < f.extent(0); ++i) {
          const double x = (s.localX0() + i) * s.grid().dx;
          f.host(i, j, k) = 0.4 + 0.05 * std::cos(x + y + 2.0 * z);
        }
      }
    }
    s.step();
    const double q = 6.0;
    const double shift = 0.01 * (0.3 - 0.2 * 0.4);
    const double gain = (1.0 + 0.01 * (-0.2 - 0.6 * q * 0.8)) /
                        (1.0 + 0.01 * 0.6 * 0.15 * q * q);
    double local_err = 0.0;
    for (int k = 0; k < f.extent(2); ++k) {
      const double z = (s.localZ0() + k) * s.grid().dz;
      for (int j = 0; j < f.extent(1); ++j) {
        const double y = (s.localY0() + j) * s.grid().dy;
        for (int i = 0; i < f.extent(0); ++i) {
          const double x = (s.localX0() + i) * s.grid().dx;
          const double exact =
              (0.4 + shift) + 0.05 * gain * std::cos(x + y + 2.0 * z);
          local_err = std::fmax(local_err, std::fabs(f.host(i, j, k) - exact));
        }
      }
    }
    require(globalMax(local_err, comm) <= 1e-12,
            "3D multi-group mode max_abs_error <= 1e-12");
  }
}

}  // namespace

/**
 * \brief Entry point for P3 density grouping checks.
 * \param argc Argument count forwarded to Runtime::init.
 * \param argv Argument vector forwarded to Runtime::init.
 * \return 0 on success, 1 on failure.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  MPI_Comm world = reinterpret_cast<MPI_Comm>(
      alouette::Runtime::mpiComm());  // MPI_Comm handle as void*
  int rank = 0;
  int np = 1;
  MPI_Comm_rank(world, &rank);
  MPI_Comm_size(world, &np);

  int rc = 0;
  try {
    if (rank == 0) {
      testPlanGroupingAndGuards();
      testDensityGroupInputBounds();
      testDerivedResolution();
      testTransportResolution();
      {
        alouette::EquationSystem sys("repeated");
        sys.addField("u", alouette::FieldLayout::Nonconserved)
            .addEquation(alouette::Equation("u", 1.0)
                             .add(alouette::reaction("u"))
                             .add(alouette::reaction("u"))
                             .add(alouette::reaction("2*u")));
        const auto resolved = alouette::resolve(sys);
        const auto& group = alouette::detail::resolvedData(resolved).reaction_groups.front();
        require(!group.repeated_reaction, "a repeated prefix cannot fuse a mixed group");
      }
    }
    testGroupModesOracle(world);
    testDerivedStages(world);
    testTransport(world);
    testFrozenTransport3D(world);
    testCoexistenceCountsAnd3D(world);
    if (rank == 0) {
      std::printf("PASS: test_equation_groups (np=%d)\n", np);
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL [rank %d]: %s\n", rank, e.what());
    rc = 1;
  }
  alouette::Runtime::finalize();
  return rc;
}
