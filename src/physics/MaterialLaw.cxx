// SPDX-License-Identifier: BSD-3-Clause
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

void requireFinite(double value, const char* name) {
  if (!std::isfinite(value)) {
    throw std::invalid_argument(std::string("MaterialLaw: '") + name +
                                "' must be finite");
  }
}

void requirePositive(double value, const char* name) {
  if (!std::isfinite(value) || value <= 0.0) {
    throw std::invalid_argument(std::string("MaterialLaw: '") + name +
                                "' must be finite and strictly positive");
  }
}

void requireNonNegative(double value, const char* name) {
  if (!std::isfinite(value) || value < 0.0) {
    throw std::invalid_argument(std::string("MaterialLaw: '") + name +
                                "' must be finite and non-negative");
  }
}

ExecutionKind executionOf(FieldResidency residency) {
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
void launchUnaryField(const char* label, const Field<double>& phi,
                        Field<double>& out, const Functor& fn) {
  if (phi.shape3() != out.shape3()) {
    throw std::invalid_argument(std::string(label) +
                                ": input and output shapes must match");
  }
  if (phi.residency() != out.residency()) {
    throw std::invalid_argument(std::string(label) +
                                ": input and output residencies must match");
  }

  const ExecutionKind exec = executionOf(phi.residency());
  detail::dispatchExec(exec, [&](auto tag) {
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
    detail::FieldAccess::markWritten<Exec>(out);
  });
}

void validateCompiledExpr(const CompiledExpr& prog) {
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
  material_detail::requireNonNegative(eps, "eps");
}

MultiPhaseSwitch MultiPhaseSwitch::fromParameters(const Parameters& params) {
  const double epsilon = params.getDoubleOr("eps", kDefaultEps);
  return MultiPhaseSwitch(epsilon);
}

InterpolationKind parseInterpolationKind(const std::string& name) {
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

std::string toString(InterpolationKind kind) {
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
  (void)toString(kind);
}

InterpolationSpec InterpolationSpec::fromParameters(const Parameters& params) {
  InterpolationSpec spec{};
  if (params.contains("kind")) {
    spec.kind = parseInterpolationKind(params.get<std::string>("kind"));
  }
  spec.clamp_input = params.getOr<bool>("clamp_input", false);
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
  material_detail::requireNonNegative(W, "W");
}

DoubleWell DoubleWell::fromParameters(const Parameters& params) {
  return DoubleWell(params.getDouble("W"));
}

MultiPhaseBarrier::MultiPhaseBarrier(double m_scale, int num_phases,
                                     double uniform_gamma)
    : m(m_scale), n_phases(num_phases) {
  material_detail::requireFinite(uniform_gamma, "gamma");
  for (int i = 0; i < kMaxPhases; ++i) {
    for (int j = 0; j < kMaxPhases; ++j) {
      gamma[i][j] = (i != j && i < n_phases && j < n_phases) ? uniform_gamma
                                                             : 0.0;
    }
  }
  validate();
}

UniformMultiPhaseBarrier::UniformMultiPhaseBarrier(double m_scale,
                                                   int num_phases,
                                                   double uniform_gamma)
    : m(m_scale), gamma(uniform_gamma), n_phases(num_phases) {
  material_detail::requireNonNegative(m, "m");
  material_detail::requireFinite(gamma, "gamma");
  if (n_phases < 1) {
    throw std::invalid_argument(
        "UniformMultiPhaseBarrier: 'n_phases' must be >= 1");
  }
}

void MultiPhaseBarrier::setGamma(int i, int j, double value) {
  if (i < 0 || i >= n_phases || j < 0 || j >= n_phases) {
    throw std::invalid_argument(
        "MultiPhaseBarrier::setGamma: phase index out of range");
  }
  if (i == j) {
    throw std::invalid_argument(
        "MultiPhaseBarrier::setGamma: diagonal entries must be zero");
  }
  material_detail::requireFinite(value, "gamma");
  gamma[i][j] = value;
  gamma[j][i] = value;
}

void MultiPhaseBarrier::validate() const {
  material_detail::requireNonNegative(m, "m");
  if (n_phases < 1 || n_phases > kMaxPhases) {
    throw std::invalid_argument(
        "MultiPhaseBarrier: 'n_phases' must be in [1, " +
        std::to_string(kMaxPhases) + "]");
  }
  constexpr double kSymTol = 1e-12;
  for (int i = 0; i < n_phases; ++i) {
    material_detail::requireFinite(gamma[i][i], "gamma[i][i]");
    if (std::fabs(gamma[i][i]) > kSymTol) {
      throw std::invalid_argument(
          "MultiPhaseBarrier: diagonal entries of 'gamma' must be zero");
    }
    for (int j = i + 1; j < n_phases; ++j) {
      material_detail::requireFinite(gamma[i][j], "gamma[i][j]");
      material_detail::requireFinite(gamma[j][i], "gamma[j][i]");
      if (std::fabs(gamma[i][j] - gamma[j][i]) > kSymTol) {
        throw std::invalid_argument(
            "MultiPhaseBarrier: 'gamma' matrix must be symmetric");
      }
    }
  }
}

MultiPhaseBarrier MultiPhaseBarrier::fromParameters(const Parameters& params) {
  const double m_scale = params.getDouble("m");
  if (params.contains("gamma") &&
      params.entries().at("gamma").is<MatrixParam>()) {
    params.requireSymmetricZeroDiag("gamma");
    const MatrixParam& mat = params.get<MatrixParam>("gamma");
    if (mat.rows < 1 || mat.rows > kMaxPhases) {
      throw std::invalid_argument(
          "MultiPhaseBarrier: matrix 'gamma' size must be in [1, " +
          std::to_string(kMaxPhases) + "]");
    }
    if (params.contains("nPhases") &&
        params.get<int>("nPhases") != mat.rows) {
      throw std::invalid_argument(
          "MultiPhaseBarrier: 'nPhases' does not match 'gamma' dimensions");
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

  const int num_phases = params.get<int>("nPhases");
  const double uniform_gamma = params.getDoubleOr("gamma", 1.5);
  return MultiPhaseBarrier(m_scale, num_phases, uniform_gamma);
}

RegularSolution::RegularSolution(double interaction, double gas_constant,
                                 double temperature, double clamp_eps)
    : a(interaction), R(gas_constant), T(temperature), eps(clamp_eps) {
  validate();
}

void RegularSolution::validate() const {
  constexpr double kHalf = 0.5;
  material_detail::requireFinite(a, "a");
  material_detail::requirePositive(R, "R");
  material_detail::requirePositive(T, "T");
  material_detail::requirePositive(eps, "eps");
  if (eps >= kHalf) {
    throw std::invalid_argument(
        "RegularSolution: 'eps' must be strictly less than 0.5");
  }
}

RegularSolution RegularSolution::fromParameters(const Parameters& params) {
  const double interaction = params.getDoubleOr("a", 0.0);
  const double gas_constant = params.getDoubleOr("R", kGasConstant);
  const double temperature = params.getDouble("T");
  const double clamp_eps = params.getDoubleOr("eps", kDefaultEps);
  return RegularSolution(interaction, gas_constant, temperature, clamp_eps);
}

ParabolicPhase::ParabolicPhase(double equilibrium_c, double susceptibility,
                               double offset)
    : c_eq(equilibrium_c), chi(susceptibility), K(offset) {
  validate();
}

void ParabolicPhase::validate() const {
  material_detail::requireFinite(c_eq, "c_eq");
  material_detail::requirePositive(chi, "chi");
  material_detail::requireFinite(K, "K");
}

ParabolicPhase ParabolicPhase::fromParameters(const Parameters& params) {
  const double equilibrium_c = params.getDouble("c_eq");
  const double susceptibility = params.getDouble("chi");
  const double offset = params.getDoubleOr("K", 0.0);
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
  material_detail::requireFinite(S_L, "S_L");
  material_detail::requirePositive(T_m, "T_m");
  material_detail::requirePositive(cp, "cp");
  interp.validate();
}

ClausiusClapeyron ClausiusClapeyron::fromParameters(const Parameters& params) {
  const double latent_scale = params.getDouble("S_L");
  const double melting_temp = params.getDouble("T_m");
  const double heat_capacity = params.getDouble("cp");
  InterpolationSpec spec{};
  if (params.contains("interp")) {
    spec = InterpolationSpec::fromParameters(params.sub("interp"));
  } else {
    if (params.contains("interpKind")) {
      spec.kind =
          parseInterpolationKind(params.get<std::string>("interpKind"));
    }
    spec.clamp_input = params.getOr<bool>("clamp_input", false);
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
  material_detail::requireFinite(value, "value");
}

ConstantProperty ConstantProperty::fromParameters(const Parameters& params) {
  return ConstantProperty(params.getDouble("value"));
}

MixtureRule parseMixtureRule(const std::string& name) {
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

std::string toString(MixtureRule rule) {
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
  (void)toString(rule);
  material_detail::requireFinite(val_a, "val_a");
  material_detail::requireFinite(val_b, "val_b");
  material_detail::requireFinite(threshold, "threshold");
  if (rule == MixtureRule::Reuss) {
    material_detail::requirePositive(val_a, "val_a");
    material_detail::requirePositive(val_b, "val_b");
  }
}

InterpolatedProperty InterpolatedProperty::fromParameters(
    const Parameters& params) {
  MixtureRule mix_rule = MixtureRule::MoelansCubic;
  if (params.contains("rule")) {
    mix_rule = parseMixtureRule(params.get<std::string>("rule"));
  }
  const double a = params.getDouble("val_a");
  const double b = params.getDouble("val_b");
  const double thresh = params.getDoubleOr("threshold", 0.5);
  const bool clamp = params.getOr<bool>("clamp_input", true);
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
  material_detail::validateCompiledExpr(program);
}

ExprProperty ExprProperty::fromParameters(const Parameters& params) {
  const std::string formula = params.get<std::string>("formula");
  const std::vector<std::string> var_names =
      params.getOr<std::vector<std::string>>("variables", {"phi"});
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

PropertyLaw PropertyLaw::fromParameters(const Parameters& params) {
  const std::string kind_name = params.get<std::string>("kind");
  if (kind_name == "constant") {
    return PropertyLaw(ConstantProperty::fromParameters(params));
  }
  if (kind_name == "interpolated") {
    return PropertyLaw(InterpolatedProperty::fromParameters(params));
  }
  if (kind_name == "expr") {
    return PropertyLaw(ExprProperty::fromParameters(params));
  }
  throw std::invalid_argument(
      "PropertyLaw: unknown kind '" + kind_name +
      "' (expected 'constant', 'interpolated', or 'expr')");
}

// =============================================================================
// 4. Host+Device Batch Evaluation Helpers
// =============================================================================

void evaluateProperty(const PropertyLaw& law, const Field<double>& phi,
                       Field<double>& out) {
  law.validate();
  if (law.kind == PropertyKind::Expr && law.expr.program.n_vars > 1) {
    throw std::invalid_argument(
        "evaluateProperty: ExprProperty accepts at most 1 variable");
  }
  material_detail::launchUnaryField(
      "alouette::evaluateProperty", phi, out,
      material_detail::PropertyEvalOp{law});
}

void evaluateInterpolation(const InterpolationSpec& interp,
                            const Field<double>& phi, Field<double>& out) {
  interp.validate();
  material_detail::launchUnaryField(
      "alouette::evaluateInterpolation", phi, out,
      material_detail::InterpEvalOp{interp});
}

void evaluateInterpolationDeriv(const InterpolationSpec& interp,
                                  const Field<double>& phi,
                                  Field<double>& out) {
  interp.validate();
  material_detail::launchUnaryField(
      "alouette::evaluateInterpolationDeriv", phi, out,
      material_detail::InterpDerivOp{interp});
}

}  // namespace alouette
