// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_wave0_foundation.cxx
 * \brief Wave 0 checks: Parameters, ScalarExpr, Parallel, Coefficient, FieldState.
 * \author Tommaso Barani
 */

#include "alouette/core/BoundaryGrid.h"
#include "alouette/core/Coefficient.h"
#include "alouette/core/Execution.h"
#include "alouette/core/Field.h"
#include "alouette/core/FieldState.h"
#include "alouette/core/Parameters.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/ScalarExpr.h"
#include "alouette/core/SpectralGrid.h"
#include "core/FieldOps.h"

#include <mpi.h>

#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error("test_wave0_foundation failed: " + message);
  }
}

void require_close(double a, double b, double tol, const std::string& label) {
  if (!(std::fabs(a - b) <= tol)) {
    throw std::runtime_error("test_wave0_foundation mismatch in " + label +
                             ": got " + std::to_string(a) + ", expected " +
                             std::to_string(b));
  }
}

template <class Exc, class Fn>
void require_throws(Fn&& fn, const std::string& label) {
  try {
    fn();
  } catch (const Exc&) {
    return;
  }
  throw std::runtime_error("test_wave0_foundation expected exception in " +
                           label);
}

void test_aliases_and_staging() {
  static_assert(alouette::ExecutionKind::Device == alouette::ExecutionKind::Cuda);
  static_assert(alouette::FieldResidency::Device ==
                alouette::FieldResidency::Cuda);
  alouette::Field<double> f("host_f", 8, 4, 1);
  f.host(0, 0) = 3.0;
  f.release_host_staging();  // no-op on Host
  require_close(f.host(0, 0), 3.0, 0.0, "host release_host_staging");
}

void test_parameters(int rank, int size) {
  using alouette::MatrixParam;
  using alouette::Parameters;

  Parameters p{
      {"W", 2.5},
      {"steps", 10},
      {"enabled", true},
      {"label", "alpha"},
      {"weights", std::vector<double>{0.2, 0.8}},
      {"names", std::vector<std::string>{"phi", "c"}},
      {"gamma", MatrixParam{2, 2, {0.0, 1.5, 1.5, 0.0}}},
      {"nested", Parameters{{"kappa", 0.02}, {"flag", false}}},
  };

  require(p.contains("label"), "contains label");
  require(p.get<std::string>("label") == "alpha", "const char* -> string");
  require(p.get<bool>("enabled"), "bool preserved");
  require_close(p.get_double("steps"), 10.0, 0.0, "get_double on int");
  p.require_positive("W");
  p.require_non_negative("steps");
  p.require_finite("weights");
  p.require_in_range("W", 1.0, 5.0);
  p.require_symmetric_zero_diag("gamma");
  p.require_known_keys({"W", "enabled", "gamma", "label", "names", "nested",
                        "steps", "weights"});

  require_throws<std::invalid_argument>([&] { p.require_positive("missing"); },
                                        "require_positive missing");
  require_throws<std::invalid_argument>([&] { p.require_in_range("W", 3.0, 5.0); },
                                        "require_in_range out of bounds");
  require_throws<std::invalid_argument>(
      [&] { p.require_known_keys({"W"}); }, "require_known_keys extra");

  // Deep copy isolation
  Parameters copy = p;
  copy.apply_override("nested.kappa", "0.05");
  require_close(p.sub("nested").get<double>("kappa"), 0.02, 0.0,
                "deep copy original unchanged");
  require_close(copy.sub("nested").get<double>("kappa"), 0.05, 0.0,
                "override updated nested.kappa");

  // CLI override strict typing
  copy.apply_override("enabled", "false");
  require(!copy.get<bool>("enabled"), "bool override");
  copy.apply_override("extra.mode", "r2c");
  require(copy.sub("extra").get<std::string>("mode") == "r2c",
          "new nested override");
  require_throws<std::invalid_argument>(
      [&] { copy.apply_override("W", "not_a_number"); }, "bad double override");

  // JSON round-trip preserves MatrixParam and nested maps
  const std::string json = copy.to_json_string();
  const Parameters round = Parameters::from_json_string(json);
  require(round == copy, "JSON round-trip equality");

  // Recursive merge
  Parameters over{{"nested", Parameters{{"kappa", 0.1}}}};
  {
    Parameters merged = p;
    merged.merge(over);
    require_close(merged.sub("nested").get<double>("kappa"), 0.1, 0.0,
                  "merge override");
    require(!merged.sub("nested").get<bool>("flag"),
            "merge preserves sibling");
  }

  // Collective rank agreement
  p.verify_rank_agreement(alouette::Runtime::mpi_comm());
  if (size > 1) {
    Parameters bad = p;
    if (rank == 1) bad.set("W", 99.0);
    require_throws<std::invalid_argument>(
        [&] { bad.verify_rank_agreement(alouette::Runtime::mpi_comm()); },
        "verify_rank_agreement detects mismatch");
  }
}

void test_scalar_expr() {
  using alouette::ScalarExpr;
  const auto e1 = ScalarExpr::compile("2^3^2 + -2^2", {});
  require_close(e1.eval(nullptr), 508.0, 1e-12, "precedence & assoc");

  const auto e2 = ScalarExpr::compile(
      "W * g(phi) + mix(h3(phi), a, b) + clamp(h5(phi), 0.1, 0.9)",
      {"phi", "W", "a", "b"});
  const double phi = 0.25;
  const double h3 = phi * phi * (3.0 - 2.0 * phi);
  const double h5 = phi * phi * phi * (10.0 + phi * (-15.0 + 6.0 * phi));
  const double g = phi * phi * (1.0 - phi) * (1.0 - phi);
  const double expected = 2.0 * g + ((1.0 - h3) * 1.5 + h3 * 4.0) +
                          std::max(0.1, std::min(0.9, h5));
  require_close(e2.eval({phi, 2.0, 1.5, 4.0}), expected, 1e-13, "pf helpers");

  require_throws<std::invalid_argument>(
      [&] { (void)ScalarExpr::compile("unknown_var + 1", {"x"}); },
      "unknown symbol refused");
  require_throws<std::invalid_argument>(
      [&] { (void)ScalarExpr::compile("h3(x, y)", {"x", "y"}); },
      "wrong arity refused");
  require_throws<std::invalid_argument>(
      [&] { (void)ScalarExpr::compile("1 + (2", {}); }, "unmatched paren");
}

void test_parallel_host() {
  namespace par = alouette::detail;
  alouette::Field<double> a("a", 8, 4, 2);
  alouette::Field<double> b("b", 8, 4, 2);
  alouette::Field<double> c("c", 8, 4, 2);

  par::FieldOps::fill(a, 2.0);
  par::FieldOps::fill(b, 3.0);
  par::FieldOps::fill(c, -1.0);
  par::FieldOps::axpy(a, 0.5, b);  // a = 3.5
  require_close(par::FieldOps::sum(a), 3.5 * 64.0, 1e-12, "FieldOps::sum");
  require_close(par::FieldOps::sum_squares(a), 3.5 * 3.5 * 64.0, 1e-11,
                "FieldOps::sum_squares");
  require_close(par::FieldOps::dot(a, b), 3.5 * 3.0 * 64.0, 1e-11, "FieldOps::dot");
  const auto dp = par::FieldOps::dot_pair(a, b, c);
  require_close(dp[0], 3.5 * 3.0 * 64.0, 1e-11, "FieldOps::dot_pair[0]");
  require_close(dp[1], -3.5 * 64.0, 1e-11, "FieldOps::dot_pair[1]");

  par::FieldOps::combine(a, b, 2.0);  // a = 3.0 + 2.0 * 3.5 = 10.0
  require_close(par::FieldOps::sum(a), 10.0 * 64.0, 1e-12, "FieldOps::combine");
  require(par::FieldOps::finite(a), "FieldOps::finite true");
  const auto ex = par::FieldOps::positive_extrema(a);
  require_close(ex[0], 10.0, 0.0, "positive_extrema min");
  require_close(ex[1], 10.0, 0.0, "positive_extrema max");

  a.host(1, 1, 1) = std::numeric_limits<double>::quiet_NaN();
  require(!par::FieldOps::finite(a), "FieldOps::finite false");

  alouette::Field<std::complex<double>> spec("spec", 8, 4, 1);
  par::FieldOps::set_dc(spec, 7.5);
  require_close(spec.host(0, 0).real(), 7.5, 0.0, "FieldOps::set_dc real");
  require_close(spec.host(0, 0).imag(), 0.0, 0.0, "FieldOps::set_dc imag");
}

void test_coefficients_and_field_state(int rank, int size) {
  // 2D SpectralGrid first
  alouette::SpectralGrid g2(16, 16, 1.0, 1.0);
  alouette::FieldState s2(g2, alouette::ExecutionKind::Host);
  s2.add_field("phi", true);
  s2.add_field("c", true);
  s2.add_field("aux", false);
  require(s2.field_names().size() == 3, "field_names count");
  require(s2.has_history("phi") && !s2.has_history("aux"), "history flags");

  alouette::TanhCircleCoefficient circle(0.5, 0.5, 0.2, 0.05, 1.0, 0.0);
  s2.initialize_field("phi", circle);
  require_close(s2.current("phi").host(8, 8), s2.previous("phi").host(8, 8),
                0.0, "initialize_field mirrors history");
  require(s2.current("phi").host(8, 8) > 0.9, "circle center inside");
  require(s2.current("phi").host(0, 0) < 0.1, "circle corner outside");

  alouette::ExprCoefficient expr("base + scale * (x / Lx)",
                                 alouette::Parameters{{"base", 0.2}, {"scale", 0.6}});
  s2.project("c", expr);
  require_close(s2.current("c").host(0, 0), 0.2, 1e-13, "expr at x=0");
  require_close(s2.current("c").host(8, 0), 0.5, 1e-13, "expr at x=0.5");

  // Two-state update / revert
  const double old_phi_val = s2.previous("phi").host(0, 0);
  s2.project("phi", alouette::ConstantCoefficient(4.0));
  require_close(s2.current("phi").host(0, 0), 4.0, 0.0, "projected current");
  require_close(s2.previous("phi").host(0, 0), old_phi_val, 0.0,
                "previous untouched");
  s2.revert();
  require_close(s2.current("phi").host(0, 0), old_phi_val, 0.0, "revert");
  s2.project("phi", alouette::ConstantCoefficient(5.0));
  s2.update();
  require_close(s2.previous("phi").host(0, 0), 5.0, 0.0, "update");

  // Combinators & other coefficients (2D)
  auto c1 = std::make_shared<alouette::TanhCircleCoefficient>(0.3, 0.5, 0.1, 0.03);
  auto c2 = std::make_shared<alouette::TanhCircleCoefficient>(0.7, 0.5, 0.1, 0.03);
  alouette::UnionMaxCoefficient umax({c1, c2});
  s2.project("aux", umax);
  require(s2.current("aux").host(5, 8) > 0.8 && s2.current("aux").host(11, 8) > 0.8,
          "union_max two circles");

  alouette::NoiseCoefficient noise(0.5, 0.1, 42u);
  s2.project("aux", noise);
  require(s2.current("aux").host(3, 5) >= 0.4 &&
              s2.current("aux").host(3, 5) <= 0.6,
          "noise range");

  // 3D SpectralGrid
  alouette::SpectralGrid g3(8, 8, 8, 1.0, 1.0, 1.0);
  alouette::FieldState s3(g3, alouette::ExecutionKind::Host);
  s3.add_field("phi", true);
  alouette::TanhSphereCoefficient sphere(0.5, 0.5, 0.5, 0.25, 0.05);
  s3.initialize_field("phi", sphere);
  require(s3.current("phi").host(4, 4, 4) > 0.9, "3D sphere center");
  require(s3.current("phi").host(0, 0, 0) < 0.1, "3D sphere corner");

  // BoundaryGrid 2D cell-centered
  alouette::core::BoundaryGrid bg(8, 8, 1.0, 1.0, alouette::Runtime::mpi_comm());
  alouette::FieldState sb(bg, alouette::ExecutionKind::Host);
  sb.add_field("T", true);
  alouette::RampCoefficient ramp(2000.0, 0.0, -100.0);
  sb.initialize_field("T", ramp);
  const double expected_t0 = 2000.0 - 100.0 * bg.y_center(bg.local_y0());
  require_close(sb.current("T").host(0, 0), expected_t0, 1e-12,
                "BoundaryGrid cell-centered ramp");

  // Collective check_finite
  sb.check_finite(alouette::Runtime::mpi_comm());
  if (size > 1) {
    if (rank == 1) {
      sb.current("T").host(0, 0) = std::numeric_limits<double>::quiet_NaN();
    }
    require_throws<std::runtime_error>(
        [&] { sb.check_finite(alouette::Runtime::mpi_comm()); },
        "check_finite collective failure");
  }
}

}  // namespace

/**
 * \brief Entry point for the Wave 0 foundation test suite.
 * \param argc Argument count forwarded to Runtime::init.
 * \param argv Argument vector forwarded to Runtime::init.
 * \return 0 on success, 1 on failure.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  int rc = 0;
  try {
    test_aliases_and_staging();
    test_parameters(rank, size);
    test_scalar_expr();
    test_parallel_host();
    test_coefficients_and_field_state(rank, size);
    if (rank == 0) {
      std::printf("PASS: test_wave0_foundation (ranks=%d)\n", size);
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL (rank %d): %s\n", rank, e.what());
    rc = 1;
  }
  alouette::Runtime::finalize();
  return rc;
}
