// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file BoundaryEvolutionProblem.cxx
 * \brief Implementation of the generic 2D mixed-boundary semi-implicit
 *        diffusion-reaction problem (Host and resident Kokkos Device).
 * \author Tommaso Barani
 */
#include "alouette/problems/BoundaryEvolutionProblem.h"

#include "alouette/core/Collective.h"
#include "alouette/core/FVOperator2D.h"
#ifdef ALOUETTE_HAVE_GPU
#include "../thermal/DeviceFVEvolution2D.h"
#endif

#include <cmath>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>

namespace alouette {
namespace {

constexpr int kDefaultMaxIter = 500;
constexpr double kDefaultRtol = 1e-10;
constexpr double kDefaultAtol = 1e-12;

struct FaceState {
  bool set{false};
  core::FaceKind kind{core::FaceKind::Insulated};
  double value{0.0};
};

core::FaceKind toFaceKind(BoundaryKind kind) {
  switch (kind) {
    case BoundaryKind::Insulated:
      return core::FaceKind::Insulated;
    case BoundaryKind::Dirichlet:
      return core::FaceKind::Dirichlet;
  }
  throw std::invalid_argument("BoundaryEvolutionProblem: unknown BoundaryKind");
}

double evaluateBcValue(const BoundaryCondition& bc,
                       const core::BoundaryGrid& grid, double x, double y,
                       double t) {
  if (bc.kind == BoundaryKind::Insulated) {
    return 0.0;
  }
  if (bc.coefficient) {
    return bc.coefficient->evalPoint(x, y, 0.0, grid.lx(), grid.ly(), 1.0, t);
  }
  return bc.value;
}

void assignFace(FaceState& slot, const BoundaryCondition& bc,
                const core::BoundaryGrid& grid, double x, double y, double t) {
  slot.set = true;
  slot.kind = toFaceKind(bc.kind);
  slot.value = evaluateBcValue(bc, grid, x, y, t);
}

void validateAxis(const FaceState& lo, const FaceState& hi,
                  const char* axis_name, core::FaceKind& out_kind) {
  if (lo.set && hi.set && lo.kind != hi.kind) {
    throw std::invalid_argument(
        std::string("BoundaryEvolutionProblem: mismatched boundary condition "
                    "kinds on ") +
        axis_name + " faces");
  }
  if (lo.set) {
    out_kind = lo.kind;
  } else if (hi.set) {
    out_kind = hi.kind;
  } else {
    out_kind = core::FaceKind::Insulated;
  }
}

void fillField(Field<double>& f, double value) {
  double* data = f.hostData();
  const std::size_t n = f.size();
  for (std::size_t i = 0; i < n; ++i) {
    data[i] = value;
  }
}

}  // namespace

struct BoundaryEvolutionProblem::DeviceState {
#ifdef ALOUETTE_HAVE_GPU
  detail::DeviceFVEvolution2D solver;
  Field<double> d_dev;
  Field<double> r_dev;

  explicit DeviceState(const core::BoundaryGrid& g)
      : solver(g),
        d_dev("be_d_dev", g.nx(), g.localNy(), 1, FieldResidency::Device),
        r_dev("be_r_dev", g.nx(), g.localNy(), 1, FieldResidency::Device) {}
#endif
};

BoundaryEvolutionProblem::BoundaryEvolutionProblem(std::string name,
                                                   core::BoundaryGrid grid,
                                                   std::string target_field,
                                                   ExecutionKind execution)
    : name_(std::move(name)),
      grid_(grid),
      target_field_(std::move(target_field)),
      execution_(execution),
      coeff_grid_(CoefficientGrid::fromBoundary(grid_)),
      u_host_("be_u", grid_.nx(), grid_.localNy(), 1, FieldResidency::Host),
      d_host_("be_D", grid_.nx(), grid_.localNy(), 1, FieldResidency::Host),
      r_host_("be_R", grid_.nx(), grid_.localNy(), 1, FieldResidency::Host),
      mass_host_("be_mass", grid_.nx(), grid_.localNy(), 1,
                 FieldResidency::Host),
      rhs_host_("be_rhs", grid_.nx(), grid_.localNy(), 1,
                FieldResidency::Host),
      bc_rhs_host_("be_bc_rhs", grid_.nx(), grid_.localNy(), 1,
                   FieldResidency::Host),
      diag_host_("be_diag", grid_.nx(), grid_.localNy(), 1,
                 FieldResidency::Host),
      x_host_("be_x", grid_.nx(), grid_.localNy(), 1, FieldResidency::Host) {
  if (name_.empty()) {
    throw std::invalid_argument(
        "BoundaryEvolutionProblem: name must not be empty");
  }
  if (target_field_.empty()) {
    throw std::invalid_argument(
        "BoundaryEvolutionProblem: target_field must not be empty");
  }
  if (execution_ == ExecutionKind::Device) {
#ifdef ALOUETTE_HAVE_GPU
    device_state_ = std::make_unique<DeviceState>(grid_);
#else
    throw std::invalid_argument(
        "BoundaryEvolutionProblem: device execution requires "
        "ALOUETTE_WITH_GPU=ON (Host-only build)");
#endif
  }
}

BoundaryEvolutionProblem::~BoundaryEvolutionProblem() = default;

void BoundaryEvolutionProblem::setDiffusivity(double constant_D) {
  if (!std::isfinite(constant_D) || constant_D < 0.0) {
    throw std::invalid_argument(
        "BoundaryEvolutionProblem::setDiffusivity: constant_D must be finite "
        "and >= 0");
  }
  diff_mode_ = DiffusivityMode::Constant;
  diff_const_ = constant_D;
  diff_coeff_.reset();
  diff_fn_ = {};
  extra_reads_.clear();
}

void BoundaryEvolutionProblem::setDiffusivity(
    std::shared_ptr<const Coefficient> coeff) {
  if (!coeff) {
    throw std::invalid_argument(
        "BoundaryEvolutionProblem::setDiffusivity: coefficient must not be "
        "null");
  }
  diff_mode_ = DiffusivityMode::Coefficient;
  diff_coeff_ = std::move(coeff);
  diff_fn_ = {};
  extra_reads_.clear();
}

void BoundaryEvolutionProblem::setDiffusivityFn(
    std::function<double(double u)> fn, std::vector<std::string> extra_reads) {
  if (execution_ == ExecutionKind::Device) {
    throw std::invalid_argument(
        "BoundaryEvolutionProblem::setDiffusivityFn: Host-only diffusivity "
        "callback is unsupported on Device; use constant, Coefficient, or "
        "setDiffusivityExpr");
  }
  if (!fn) {
    throw std::invalid_argument(
        "BoundaryEvolutionProblem::setDiffusivityFn: fn must not be empty");
  }
  for (const auto& r : extra_reads) {
    if (r.empty()) {
      throw std::invalid_argument(
          "BoundaryEvolutionProblem::setDiffusivityFn: extra read name must "
          "not be empty");
    }
  }
  diff_mode_ = DiffusivityMode::Function;
  diff_coeff_.reset();
  diff_fn_ = std::move(fn);
  extra_reads_ = std::move(extra_reads);
}

void BoundaryEvolutionProblem::setDiffusivityExpr(const ScalarExpr& expr) {
  const CompiledExpr compiled = expr.program();
  if (compiled.n_vars > 1) {
    throw std::invalid_argument(
        "BoundaryEvolutionProblem::setDiffusivityExpr: expression accepts at "
        "most 1 input variable");
  }
  diff_mode_ = DiffusivityMode::Expr;
  diff_coeff_.reset();
  diff_fn_ = {};
  diff_expr_ = compiled;
  extra_reads_.clear();
}

void BoundaryEvolutionProblem::setReaction(
    std::shared_ptr<const Coefficient> coeff) {
  if (!coeff) {
    throw std::invalid_argument(
        "BoundaryEvolutionProblem::setReaction: coefficient must not be null");
  }
  reaction_coeff_ = std::move(coeff);
}

void BoundaryEvolutionProblem::setMassScale(double c) {
  if (!std::isfinite(c) || !(c > 0.0)) {
    throw std::invalid_argument(
        "BoundaryEvolutionProblem::setMassScale: mass scale must be finite and "
        "> 0");
  }
  mass_scale_ = c;
}

void BoundaryEvolutionProblem::addBoundaryCondition(
    const BoundaryCondition& bc) {
  bcs_.push_back(bc);
}

void BoundaryEvolutionProblem::setRequireHostResidency(bool require) noexcept {
  require_host_residency_ = require;
}

bool BoundaryEvolutionProblem::requiresHostResidency() const noexcept {
  return require_host_residency_;
}

std::string BoundaryEvolutionProblem::name() const { return name_; }

std::vector<std::string> BoundaryEvolutionProblem::reads() const {
  std::vector<std::string> list;
  std::unordered_set<std::string> seen;
  if (seen.insert(target_field_).second) {
    list.push_back(target_field_);
  }
  for (const auto& r : extra_reads_) {
    if (seen.insert(r).second) {
      list.push_back(r);
    }
  }
  return list;
}

std::vector<std::string> BoundaryEvolutionProblem::writes() const {
  return {target_field_};
}

void BoundaryEvolutionProblem::validateSlab(const Field<double>& field,
                                            const std::string& label) const {
  if (execution_ == ExecutionKind::Device &&
      field.residency() != FieldResidency::Device) {
    throw std::invalid_argument(
        "BoundaryEvolutionProblem: Device execution requires Device-resident "
        "FieldState (field '" +
        label + "' is not Device-resident; silent Host staging is refused)");
  }
  if (require_host_residency_ && field.residency() != FieldResidency::Host) {
    throw std::invalid_argument(
        "BoundaryEvolutionProblem (boundary_fv): field '" + label +
        "' is not Host-resident; silent Device-to-Host staging is refused");
  }
  const std::array<int, 3> want{grid_.nx(), grid_.localNy(), 1};
  if (field.shape3() != want) {
    throw std::invalid_argument(
        "BoundaryEvolutionProblem: field '" + label +
        "' local shape disagrees with BoundaryGrid slab");
  }
}

void BoundaryEvolutionProblem::initialize(FieldState& state) {
  for (const auto& r : reads()) {
    validateSlab(state.current(r), r);
  }
}

void BoundaryEvolutionProblem::beginTrial(const FieldState& state,
                                          double /*dt*/) {
  const Field<double>& target = state.current(target_field_);
  validateSlab(target, target_field_);
  const auto [nx, ny, nz] = target.shape3();
  Field<double> snapshot("be_accepted_u", nx, ny, nz, target.residency());
  snapshot.copyFrom(target);
  trial_ = std::make_unique<Trial>(Trial{std::move(snapshot), {}, false});
}

void BoundaryEvolutionProblem::update(FieldState& /*state*/) {
  if (trial_) {
    if (trial_->has_pending) {
      last_report_ = std::move(trial_->pending_report);
    }
    trial_.reset();
  }
}

void BoundaryEvolutionProblem::revert(FieldState& state) {
  if (trial_) {
    state.current(target_field_).copyFrom(trial_->accepted_u);
    trial_.reset();
  }
}

core::BoundaryData BoundaryEvolutionProblem::buildBoundaryData(
    double t) const {
  const double x_min = grid_.xOrigin();
  const double x_max = grid_.xOrigin() + grid_.lx();
  const double x_mid = grid_.xOrigin() + 0.5 * grid_.lx();
  const double y_min = grid_.yOrigin();
  const double y_max = grid_.yOrigin() + grid_.ly();
  const double y_mid = grid_.yOrigin() + 0.5 * grid_.ly();

  FaceState left;
  FaceState right;
  FaceState bottom;
  FaceState top;

  for (const auto& bc : bcs_) {
    switch (bc.side) {
      case BoundarySide::XMin:
        assignFace(left, bc, grid_, x_min, y_mid, t);
        break;
      case BoundarySide::XMax:
        assignFace(right, bc, grid_, x_max, y_mid, t);
        break;
      case BoundarySide::YMin:
        assignFace(bottom, bc, grid_, x_mid, y_min, t);
        break;
      case BoundarySide::YMax:
        assignFace(top, bc, grid_, x_mid, y_max, t);
        break;
      case BoundarySide::XBoth:
        assignFace(left, bc, grid_, x_min, y_mid, t);
        assignFace(right, bc, grid_, x_max, y_mid, t);
        break;
      case BoundarySide::YBoth:
        assignFace(bottom, bc, grid_, x_mid, y_min, t);
        assignFace(top, bc, grid_, x_mid, y_max, t);
        break;
      case BoundarySide::All:
        assignFace(left, bc, grid_, x_min, y_mid, t);
        assignFace(right, bc, grid_, x_max, y_mid, t);
        assignFace(bottom, bc, grid_, x_mid, y_min, t);
        assignFace(top, bc, grid_, x_mid, y_max, t);
        break;
    }
  }

  core::BoundaryData bdata;
  validateAxis(left, right, "x", bdata.x_faces);
  validateAxis(bottom, top, "y", bdata.y_faces);
  if (bdata.x_faces == core::FaceKind::Dirichlet) {
    bdata.left = left.set ? left.value : 0.0;
    bdata.right = right.set ? right.value : 0.0;
  }
  if (bdata.y_faces == core::FaceKind::Dirichlet) {
    bdata.bottom = bottom.set ? bottom.value : 0.0;
    bdata.top = top.set ? top.value : 0.0;
  }
  return bdata;
}

double BoundaryEvolutionProblem::boundaryFluxOut(int face,
                                                 const FieldState& state) const {
  if (!has_last_bdata_) {
    throw std::logic_error(
        "BoundaryEvolutionProblem::boundaryFluxOut: no solve executed yet");
  }
  const Field<double>& target = state.current(target_field_);
  validateSlab(target, target_field_);
#ifdef ALOUETTE_HAVE_GPU
  if (execution_ == ExecutionKind::Device) {
    return device_state_->solver.boundaryFluxOut(face, target, last_bdata_);
  }
#endif
  core::FVOperator2D op(grid_, last_bdata_);
  op.setConductivity(d_host_, /*allow_zero=*/true);
  if (target.residency() == FieldResidency::Host) {
    return op.boundaryFluxOut(face, target);
  }
  Field<double> u_copy("be_flux_u", grid_.nx(), grid_.localNy(), 1,
                       FieldResidency::Host);
  u_copy.copyFrom(target);
  return op.boundaryFluxOut(face, u_copy);
}

SolveReport BoundaryEvolutionProblem::solve(FieldState& state, double t,
                                            double dt) {
  if (!std::isfinite(t)) {
    throw std::invalid_argument(
        "BoundaryEvolutionProblem::solve: time t must be finite");
  }
  if (!(dt > 0.0) || !std::isfinite(dt)) {
    throw std::invalid_argument(
        "BoundaryEvolutionProblem::solve: dt must be positive and finite");
  }

  Field<double>& target = state.current(target_field_);
  validateSlab(target, target_field_);
  for (const auto& r : extra_reads_) {
    validateSlab(state.current(r), r);
  }

  const core::BoundaryData bdata = buildBoundaryData(t);
  const double m_val = mass_scale_ / dt;
  const int max_iter = solver_params_.getOr<int>("max_iter", kDefaultMaxIter);
  const double rtol = solver_params_.getDoubleOr("rtol", kDefaultRtol);
  const double atol = solver_params_.getDoubleOr("atol", kDefaultAtol);

#ifdef ALOUETTE_HAVE_GPU
  if (execution_ == ExecutionKind::Device) {
    const Field<double>& u_src = trial_ ? trial_->accepted_u : target;
    switch (diff_mode_) {
      case DiffusivityMode::Constant:
        device_state_->solver.setDiffusivityConstant(diff_const_, bdata);
        break;
      case DiffusivityMode::Coefficient:
        diff_coeff_->evaluate(coeff_grid_, t, device_state_->d_dev);
        device_state_->solver.setDiffusivity(device_state_->d_dev, bdata);
        break;
      case DiffusivityMode::Expr:
        device_state_->solver.evaluateDiffusivityExpr(diff_expr_, u_src, bdata);
        break;
      case DiffusivityMode::Function:
        throw std::invalid_argument(
            "BoundaryEvolutionProblem::solve: Host-only diffusivity callback "
            "unsupported on Device");
    }

    const Field<double>* react_ptr = nullptr;
    if (reaction_coeff_) {
      reaction_coeff_->evaluate(coeff_grid_, t, device_state_->r_dev);
      react_ptr = &device_state_->r_dev;
    }

    const auto stats = device_state_->solver.solveStep(
        u_src, react_ptr, m_val, bdata, target, max_iter, rtol, atol);

    last_bdata_ = bdata;
    has_last_bdata_ = true;

    SolveReport report;
    report.converged = true;
    report.iterations = stats.iterations;
    report.residual = stats.residual;
    const double tolerance = atol + rtol * stats.rhs_norm;
    report.tolerance = tolerance;
    report.failing_problem.clear();
    report.metrics.set("iterations", stats.iterations);
    report.metrics.set("residual", stats.residual);
    report.metrics.set("tolerance", tolerance);
    report.metrics.set("rtol", rtol);
    report.metrics.set("atol", atol);
    report.metrics.set("rhsNorm", stats.rhs_norm);
    if (trial_) {
      trial_->pending_report = report;
      trial_->has_pending = true;
    } else {
      last_report_ = report;
    }
    return report;
  }
#endif

  if (trial_) {
    u_host_.copyFrom(trial_->accepted_u);
  } else {
    u_host_.copyFrom(target);
  }

  const std::size_t n = u_host_.size();
  switch (diff_mode_) {
    case DiffusivityMode::Constant:
      fillField(d_host_, diff_const_);
      break;
    case DiffusivityMode::Coefficient:
      diff_coeff_->evaluate(coeff_grid_, t, d_host_);
      break;
    case DiffusivityMode::Function: {
      const double* u_data = u_host_.hostData();
      double* d_data = d_host_.hostData();
      for (std::size_t c = 0; c < n; ++c) {
        d_data[c] = diff_fn_(u_data[c]);
      }
      break;
    }
    case DiffusivityMode::Expr: {
      const double* u_data = u_host_.hostData();
      double* d_data = d_host_.hostData();
      for (std::size_t c = 0; c < n; ++c) {
        const double val = u_data[c];
        d_data[c] = diff_expr_.eval(&val);
      }
      break;
    }
  }

  core::FVOperator2D op(grid_, bdata);
  op.setConductivity(d_host_, /*allow_zero=*/true);
  fillField(mass_host_, m_val);
  op.boundaryRhs(bc_rhs_host_);

  if (reaction_coeff_) {
    reaction_coeff_->evaluate(coeff_grid_, t, r_host_);
  } else {
    fillField(r_host_, 0.0);
  }

  const double* u_data = u_host_.hostData();
  const double* r_data = r_host_.hostData();
  const double* bc_data = bc_rhs_host_.hostData();
  double* rhs_data = rhs_host_.hostData();
  for (std::size_t c = 0; c < n; ++c) {
    rhs_data[c] = m_val * u_data[c] + r_data[c] + bc_data[c];
  }

  const std::span<const double> mass_span(mass_host_.hostData(), n);
  const std::span<double> diag_span(diag_host_.hostData(), n);
  op.diagonal(mass_span, diag_span);

  bool diag_ok = true;
  for (std::size_t c = 0; c < n; ++c) {
    if (!(diag_span[c] > 0.0) || !std::isfinite(diag_span[c])) {
      diag_ok = false;
      break;
    }
  }
  const std::string diag_failure = core::collectiveFailure(
      diag_ok, "non-positive or non-finite Jacobi diagonal",
      grid_.communicator());
  if (!diag_failure.empty()) {
    throw std::runtime_error("BoundaryEvolutionProblem::solve: " +
                             diag_failure);
  }

  const core::PcgAction apply = [&op, mass_span](std::span<const double> in,
                                                 std::span<double> out) {
    op.apply(mass_span, in, out);
  };
  const core::PcgAction precond = [diag_span](std::span<const double> in,
                                              std::span<double> out) {
    const std::size_t count = in.size();
    for (std::size_t c = 0; c < count; ++c) {
      out[c] = in[c] / diag_span[c];
    }
  };

  x_host_.copyFrom(u_host_);

  core::PcgParams pcg_params;
  pcg_params.max_iter = max_iter;
  pcg_params.rtol = rtol;
  pcg_params.atol = atol;
  pcg_params.weight = grid_.cellMeasure();
  pcg_params.label = name_.c_str();

  const core::PcgStats stats = core::preconditionedCg(
      apply, precond, std::span<const double>(rhs_host_.hostData(), n),
      std::span<double>(x_host_.hostData(), n), grid_.communicator(),
      pcg_params, &pcg_ws_);

  target.copyFrom(x_host_);
  last_bdata_ = bdata;
  has_last_bdata_ = true;

  SolveReport report;
  report.converged = stats.converged;
  report.iterations = stats.iterations;
  report.residual = stats.residual;
  const double tolerance = atol + rtol * stats.rhs_norm;
  report.tolerance = tolerance;
  report.failing_problem = stats.converged ? std::string{} : name_;
  report.metrics.set("iterations", stats.iterations);
  report.metrics.set("residual", stats.residual);
  report.metrics.set("tolerance", tolerance);
  report.metrics.set("rtol", rtol);
  report.metrics.set("atol", atol);
  report.metrics.set("rhsNorm", stats.rhs_norm);
  if (trial_) {
    trial_->pending_report = report;
    trial_->has_pending = true;
  } else {
    last_report_ = report;
  }
  return report;
}

}  // namespace alouette
