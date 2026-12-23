// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file MaterialLaw.cxx
 * \brief Validation, parameter parsing, and Kokkos batch evaluation for MaterialLaw.
 * \author Tommaso Barani
 */
#include "alouette/physics/MaterialLaw.h"

#include "../core/ExecSpace.h"
#include "../core/FieldAccess.h"

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace alouette {

/// \cond ALOUETTE_INTERNAL
namespace material_detail {

void require_finite(double value, const char* name) {
  if (!std::isfinite(value)) {
    throw std::invalid_argument(std::string("MaterialLaw: '") + name +
                                "' must be finite");
  }
}

void require_positive(double value, const char* name) {
  if (!std::isfinite(value) || value <= 0.0) {
    throw std::invalid_argument(std::string("MaterialLaw: '") + name +
                                "' must be finite and strictly positive");
  }
}

void require_non_negative(double value, const char* name) {
  if (!std::isfinite(value) || value < 0.0) {
    throw std::invalid_argument(std::string("MaterialLaw: '") + name +
                                "' must be finite and non-negative");
  }
}

ExecutionKind execution_of(FieldResidency residency) {
  switch (residency) {
    case FieldResidency::Host:
      return ExecutionKind::Host;
    case FieldResidency::Device:
      return ExecutionKind::Device;
  }
  throw std::invalid_argument("MaterialLaw: unknown FieldResidency");
}

template <class Exec, class Functor>
struct UnaryFieldKernel {
  detail::ConstRealView<Exec> in;
  detail::RealView<Exec> out;
  Functor fn;

  KOKKOS_INLINE_FUNCTION void operator()(std::size_t idx) const noexcept {
    out(idx) = fn(in(idx));
  }
};

struct PropertyEvalOp {
  PropertyLaw law;
  KOKKOS_INLINE_FUNCTION double operator()(double phi) const noexcept {
    return law.eval(phi);
  }
};

struct InterpEvalOp {
  InterpolationSpec interp;
  KOKKOS_INLINE_FUNCTION double operator()(double phi) const noexcept {
    return interp.eval(phi);
  }
};

struct InterpDerivOp {
  InterpolationSpec interp;
  KOKKOS_INLINE_FUNCTION double operator()(double phi) const noexcept {
    return interp.deriv(phi);
  }
};

template <class Functor>
void launch_unary_field(const char* label, const Field<double>& phi,
                        Field<double>& out, const Functor& fn) {
  if (phi.shape3() != out.shape3()) {
    throw std::invalid_argument(std::string(label) +
                                ": input and output shapes must match");
  }
  if (phi.residency() != out.residency()) {
    throw std::invalid_argument(std::string(label) +
                                ": input and output residencies must match");
  }

  const ExecutionKind exec = execution_of(phi.residency());
  detail::dispatch_exec(exec, [&](auto tag) {
    using Exec = typename decltype(tag)::type;
    detail::FieldAccess::check<Exec>(phi);
    detail::FieldAccess::check<Exec>(out);
    auto in_v = detail::FieldAccess::view<Exec>(phi, true);
    auto out_v = detail::FieldAccess::view<Exec>(out, false);
    const std::size_t n = phi.size();
    if (n > 0) {
      UnaryFieldKernel<Exec, Functor> kernel{in_v, out_v, fn};
      Kokkos::parallel_for(label, detail::RangePolicy<Exec>(0, n), kernel);
      Exec().fence();
    }
    detail::FieldAccess::mark_written<Exec>(out);
  });
}

void validate_compiled_expr(const CompiledExpr& prog) {
  if (prog.n_ops <= 0 || prog.n_ops > CompiledExpr::kMaxOps) {
    throw std::invalid_argument(
        "ExprProperty: compiled program has invalid instruction count");
  }
  if (prog.n_vars < 0 || prog.n_vars > CompiledExpr::kMaxVars) {
    throw std::invalid_argument(
        "ExprProperty: compiled program has invalid variable count");
  }
  if (prog.n_consts < 0 || prog.n_consts > CompiledExpr::kMaxConsts) {
    throw std::invalid_argument(
        "ExprProperty: compiled program has invalid constant count");
  }
}

}  // namespace material_detail
/// \endcond

// =============================================================================
// 1. Interpolations
// =============================================================================

MultiPhaseSwitch::MultiPhaseSwitch(double epsilon) : eps(epsilon) {
  validate();
}

void MultiPhaseSwitch::validate() const {
  material_detail::require_non_negative(eps, "eps");
}

MultiPhaseSwitch MultiPhaseSwitch::from_parameters(const Parameters& params) {
  const double epsilon = params.get_double_or("eps", kDefaultEps);
  return MultiPhaseSwitch(epsilon);
}

InterpolationKind parse_interpolation_kind(const std::string& name) {
  if (name == "moelans_cubic" || name == "cubic") {
    return InterpolationKind::MoelansCubic;
  }
  if (name == "moelans_quintic" || name == "quintic") {
    return InterpolationKind::MoelansQuintic;
  }
  if (name == "linear") {
    return InterpolationKind::Linear;
  }
  throw std::invalid_argument(
      "MaterialLaw: unknown interpolation kind '" + name +
      "' (expected 'moelans_cubic', 'moelans_quintic', or 'linear')");
}

std::string to_string(InterpolationKind kind) {
  switch (kind) {
    case InterpolationKind::MoelansCubic:
      return "moelans_cubic";
    case InterpolationKind::MoelansQuintic:
      return "moelans_quintic";
    case InterpolationKind::Linear:
      return "linear";
  }
  throw std::invalid_argument("MaterialLaw: invalid InterpolationKind value");
}

void InterpolationSpec::validate() const {
  (void)to_string(kind);
}

InterpolationSpec InterpolationSpec::from_parameters(const Parameters& params) {
  InterpolationSpec spec{};
  if (params.contains("kind")) {
    spec.kind = parse_interpolation_kind(params.get<std::string>("kind"));
  }
  spec.clamp_input = params.get_or<bool>("clamp_input", false);
  spec.validate();
  return spec;
}

// =============================================================================
// 2. Potentials
// =============================================================================

DoubleWell::DoubleWell(double barrier_height) : W(barrier_height) {
  validate();
}

void DoubleWell::validate() const {
  material_detail::require_non_negative(W, "W");
}

DoubleWell DoubleWell::from_parameters(const Parameters& params) {
  return DoubleWell(params.get_double("W"));
}

MultiPhaseBarrier::MultiPhaseBarrier(double m_scale, int num_phases,
                                     double uniform_gamma)
    : m(m_scale), n_phases(num_phases) {
  material_detail::require_finite(uniform_gamma, "gamma");
  for (int i = 0; i < kMaxPhases; ++i) {
    for (int j = 0; j < kMaxPhases; ++j) {
      gamma[i][j] = (i != j && i < n_phases && j < n_phases) ? uniform_gamma
                                                             : 0.0;
    }
  }
  validate();
}

void MultiPhaseBarrier::set_gamma(int i, int j, double value) {
  if (i < 0 || i >= n_phases || j < 0 || j >= n_phases) {
    throw std::invalid_argument(
        "MultiPhaseBarrier::set_gamma: phase index out of range");
  }
  if (i == j) {
    throw std::invalid_argument(
        "MultiPhaseBarrier::set_gamma: diagonal entries must be zero");
  }
  material_detail::require_finite(value, "gamma");
  gamma[i][j] = value;
  gamma[j][i] = value;
}

void MultiPhaseBarrier::validate() const {
  material_detail::require_non_negative(m, "m");
  if (n_phases < 1 || n_phases > kMaxPhases) {
    throw std::invalid_argument(
        "MultiPhaseBarrier: 'n_phases' must be in [1, " +
        std::to_string(kMaxPhases) + "]");
  }
  constexpr double kSymTol = 1e-12;
  for (int i = 0; i < n_phases; ++i) {
    material_detail::require_finite(gamma[i][i], "gamma[i][i]");
    if (std::fabs(gamma[i][i]) > kSymTol) {
      throw std::invalid_argument(
          "MultiPhaseBarrier: diagonal entries of 'gamma' must be zero");
    }
    for (int j = i + 1; j < n_phases; ++j) {
      material_detail::require_finite(gamma[i][j], "gamma[i][j]");
      material_detail::require_finite(gamma[j][i], "gamma[j][i]");
      if (std::fabs(gamma[i][j] - gamma[j][i]) > kSymTol) {
        throw std::invalid_argument(
            "MultiPhaseBarrier: 'gamma' matrix must be symmetric");
      }
    }
  }
}

MultiPhaseBarrier MultiPhaseBarrier::from_parameters(const Parameters& params) {
  const double m_scale = params.get_double("m");
  if (params.contains("gamma") &&
      params.entries().at("gamma").is<MatrixParam>()) {
    params.require_symmetric_zero_diag("gamma");
    const MatrixParam& mat = params.get<MatrixParam>("gamma");
    if (mat.rows < 1 || mat.rows > kMaxPhases) {
      throw std::invalid_argument(
          "MultiPhaseBarrier: matrix 'gamma' size must be in [1, " +
          std::to_string(kMaxPhases) + "]");
    }
    if (params.contains("n_phases") &&
        params.get<int>("n_phases") != mat.rows) {
      throw std::invalid_argument(
          "MultiPhaseBarrier: 'n_phases' does not match 'gamma' dimensions");
    }
    MultiPhaseBarrier barrier(m_scale, mat.rows, 0.0);
    for (int i = 0; i < mat.rows; ++i) {
      for (int j = 0; j < mat.cols; ++j) {
        barrier.gamma[i][j] =
            mat.values[static_cast<std::size_t>(i * mat.cols + j)];
      }
    }
    barrier.validate();
    return barrier;
  }

  const int num_phases = params.get<int>("n_phases");
  const double uniform_gamma = params.get_double_or("gamma", 1.5);
  return MultiPhaseBarrier(m_scale, num_phases, uniform_gamma);
}

RegularSolution::RegularSolution(double interaction, double gas_constant,
                                 double temperature, double clamp_eps)
    : a(interaction), R(gas_constant), T(temperature), eps(clamp_eps) {
  validate();
}

void RegularSolution::validate() const {
  constexpr double kHalf = 0.5;
  material_detail::require_finite(a, "a");
  material_detail::require_positive(R, "R");
  material_detail::require_positive(T, "T");
  material_detail::require_positive(eps, "eps");
  if (eps >= kHalf) {
    throw std::invalid_argument(
        "RegularSolution: 'eps' must be strictly less than 0.5");
  }
}

RegularSolution RegularSolution::from_parameters(const Parameters& params) {
  const double interaction = params.get_double_or("a", 0.0);
  const double gas_constant = params.get_double_or("R", kGasConstant);
  const double temperature = params.get_double("T");
  const double clamp_eps = params.get_double_or("eps", kDefaultEps);
  return RegularSolution(interaction, gas_constant, temperature, clamp_eps);
}

ParabolicPhase::ParabolicPhase(double equilibrium_c, double susceptibility,
                               double offset)
    : c_eq(equilibrium_c), chi(susceptibility), K(offset) {
  validate();
}

void ParabolicPhase::validate() const {
  material_detail::require_finite(c_eq, "c_eq");
  material_detail::require_positive(chi, "chi");
  material_detail::require_finite(K, "K");
}

ParabolicPhase ParabolicPhase::from_parameters(const Parameters& params) {
  const double equilibrium_c = params.get_double("c_eq");
  const double susceptibility = params.get_double("chi");
  const double offset = params.get_double_or("K", 0.0);
  return ParabolicPhase(equilibrium_c, susceptibility, offset);
}

ClausiusClapeyron::ClausiusClapeyron(double latent_scale, double melting_temp,
                                     double heat_capacity,
                                     InterpolationSpec interpolation)
    : S_L(latent_scale),
      T_m(melting_temp),
      cp(heat_capacity),
      interp(interpolation) {
  validate();
}

void ClausiusClapeyron::validate() const {
  material_detail::require_finite(S_L, "S_L");
  material_detail::require_positive(T_m, "T_m");
  material_detail::require_positive(cp, "cp");
  interp.validate();
}

ClausiusClapeyron ClausiusClapeyron::from_parameters(const Parameters& params) {
  const double latent_scale = params.get_double("S_L");
  const double melting_temp = params.get_double("T_m");
  const double heat_capacity = params.get_double("cp");
  InterpolationSpec spec{};
  if (params.contains("interp")) {
    spec = InterpolationSpec::from_parameters(params.sub("interp"));
  } else {
    if (params.contains("interp_kind")) {
      spec.kind =
          parse_interpolation_kind(params.get<std::string>("interp_kind"));
    }
    spec.clamp_input = params.get_or<bool>("clamp_input", false);
  }
  return ClausiusClapeyron(latent_scale, melting_temp, heat_capacity, spec);
}

// =============================================================================
// 3. Properties & Mixtures
// =============================================================================

ConstantProperty::ConstantProperty(double constant_value)
    : value(constant_value) {
  validate();
}

void ConstantProperty::validate() const {
  material_detail::require_finite(value, "value");
}

ConstantProperty ConstantProperty::from_parameters(const Parameters& params) {
  return ConstantProperty(params.get_double("value"));
}

MixtureRule parse_mixture_rule(const std::string& name) {
  if (name == "voigt") {
    return MixtureRule::Voigt;
  }
  if (name == "reuss") {
    return MixtureRule::Reuss;
  }
  if (name == "moelans_cubic" || name == "cubic") {
    return MixtureRule::MoelansCubic;
  }
  if (name == "moelans_quintic" || name == "quintic") {
    return MixtureRule::MoelansQuintic;
  }
  if (name == "threshold") {
    return MixtureRule::Threshold;
  }
  throw std::invalid_argument(
      "MaterialLaw: unknown mixture rule '" + name +
      "' (expected 'voigt', 'reuss', 'moelans_cubic', 'moelans_quintic', or "
      "'threshold')");
}

std::string to_string(MixtureRule rule) {
  switch (rule) {
    case MixtureRule::Voigt:
      return "voigt";
    case MixtureRule::Reuss:
      return "reuss";
    case MixtureRule::MoelansCubic:
      return "moelans_cubic";
    case MixtureRule::MoelansQuintic:
      return "moelans_quintic";
    case MixtureRule::Threshold:
      return "threshold";
  }
  throw std::invalid_argument("MaterialLaw: invalid MixtureRule value");
}

InterpolatedProperty::InterpolatedProperty(MixtureRule mix_rule, double a,
                                           double b, double thresh, bool clamp)
    : rule(mix_rule),
      val_a(a),
      val_b(b),
      threshold(thresh),
      clamp_input(clamp) {
  validate();
}

void InterpolatedProperty::validate() const {
  (void)to_string(rule);
  material_detail::require_finite(val_a, "val_a");
  material_detail::require_finite(val_b, "val_b");
  material_detail::require_finite(threshold, "threshold");
  if (rule == MixtureRule::Reuss) {
    material_detail::require_positive(val_a, "val_a");
    material_detail::require_positive(val_b, "val_b");
  }
}

InterpolatedProperty InterpolatedProperty::from_parameters(
    const Parameters& params) {
  MixtureRule mix_rule = MixtureRule::MoelansCubic;
  if (params.contains("rule")) {
    mix_rule = parse_mixture_rule(params.get<std::string>("rule"));
  }
  const double a = params.get_double("val_a");
  const double b = params.get_double("val_b");
  const double thresh = params.get_double_or("threshold", 0.5);
  const bool clamp = params.get_or<bool>("clamp_input", true);
  return InterpolatedProperty(mix_rule, a, b, thresh, clamp);
}

ExprProperty::ExprProperty(const ScalarExpr& expr) : program(expr.program()) {
  validate();
}

ExprProperty::ExprProperty(const CompiledExpr& compiled_program)
    : program(compiled_program) {
  validate();
}

ExprProperty ExprProperty::compile(const std::string& formula,
                                   const std::vector<std::string>& var_names) {
  return ExprProperty(ScalarExpr::compile(formula, var_names));
}

void ExprProperty::validate() const {
  material_detail::validate_compiled_expr(program);
}

ExprProperty ExprProperty::from_parameters(const Parameters& params) {
  const std::string formula = params.get<std::string>("formula");
  const std::vector<std::string> var_names =
      params.get_or<std::vector<std::string>>("variables", {"phi"});
  return ExprProperty::compile(formula, var_names);
}

void PropertyLaw::validate() const {
  switch (kind) {
    case PropertyKind::Constant:
      constant.validate();
      return;
    case PropertyKind::Interpolated:
      interpolated.validate();
      return;
    case PropertyKind::Expr:
      expr.validate();
      return;
  }
  throw std::invalid_argument("PropertyLaw: invalid PropertyKind value");
}

PropertyLaw PropertyLaw::from_parameters(const Parameters& params) {
  const std::string kind_name = params.get<std::string>("kind");
  if (kind_name == "constant") {
    return PropertyLaw(ConstantProperty::from_parameters(params));
  }
  if (kind_name == "interpolated") {
    return PropertyLaw(InterpolatedProperty::from_parameters(params));
  }
  if (kind_name == "expr") {
    return PropertyLaw(ExprProperty::from_parameters(params));
  }
  throw std::invalid_argument(
      "PropertyLaw: unknown kind '" + kind_name +
      "' (expected 'constant', 'interpolated', or 'expr')");
}

// =============================================================================
// 4. Host+Device Batch Evaluation Helpers
// =============================================================================

void evaluate_property(const PropertyLaw& law, const Field<double>& phi,
                       Field<double>& out) {
  law.validate();
  if (law.kind == PropertyKind::Expr && law.expr.program.n_vars > 1) {
    throw std::invalid_argument(
        "evaluate_property: ExprProperty accepts at most 1 variable");
  }
  material_detail::launch_unary_field(
      "alouette::evaluate_property", phi, out,
      material_detail::PropertyEvalOp{law});
}

void evaluate_interpolation(const InterpolationSpec& interp,
                            const Field<double>& phi, Field<double>& out) {
  interp.validate();
  material_detail::launch_unary_field(
      "alouette::evaluate_interpolation", phi, out,
      material_detail::InterpEvalOp{interp});
}

void evaluate_interpolation_deriv(const InterpolationSpec& interp,
                                  const Field<double>& phi,
                                  Field<double>& out) {
  interp.validate();
  material_detail::launch_unary_field(
      "alouette::evaluate_interpolation_deriv", phi, out,
      material_detail::InterpDerivOp{interp});
}

}  // namespace alouette
