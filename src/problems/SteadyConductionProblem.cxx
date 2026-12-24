// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file SteadyConductionProblem.cxx
 * \brief Implementation of the generic 2D mixed-boundary steady conduction problem.
 * \author Tommaso Barani
 */
#include "alouette/problems/SteadyConductionProblem.h"

#include <cmath>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>

namespace alouette {
namespace {

constexpr int kDefaultMaxIter = 500;
constexpr double kDefaultRtol = 1e-10;
constexpr double kDefaultAtol = 1e-12;

constexpr int kFaceBottom = 0;
constexpr int kFaceTop = 1;
constexpr int kFaceLeft = 2;
constexpr int kFaceRight = 3;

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
  throw std::invalid_argument("SteadyConductionProblem: unknown BoundaryKind");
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

bool sameBoundaryData(const thermal::BoundaryData& a,
                        const thermal::BoundaryData& b) noexcept {
  return a.x_faces == b.x_faces && a.y_faces == b.y_faces &&
         a.left == b.left && a.right == b.right && a.bottom == b.bottom &&
         a.top == b.top;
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
        std::string("SteadyConductionProblem: mismatched boundary condition kinds on ") +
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

void zeroField(Field<double>& f) {
  double* data = f.hostData();
  const std::size_t n = f.size();
  for (std::size_t i = 0; i < n; ++i) {
    data[i] = 0.0;
  }
}

}  // namespace

SteadyConductionProblem::SteadyConductionProblem(std::string name,
                                                 core::BoundaryGrid grid,
                                                 std::string target_field,
                                                 ExecutionKind execution)
    : name_(std::move(name)),
      grid_(grid),
      target_field_(std::move(target_field)),
      execution_(execution),
      coeff_grid_(CoefficientGrid::fromBoundary(grid_)),
      k_host_("sc_k", grid_.nx(), grid_.localNy(), 1, FieldResidency::Host),
      s_host_("sc_s", grid_.nx(), grid_.localNy(), 1, FieldResidency::Host),
      aux_host_("sc_aux", grid_.nx(), grid_.localNy(), 1,
                FieldResidency::Host) {
  if (name_.empty()) {
    throw std::invalid_argument(
        "SteadyConductionProblem: name must not be empty");
  }
  if (target_field_.empty()) {
    throw std::invalid_argument(
        "SteadyConductionProblem: target_field must not be empty");
  }
  (void)execution_;
}

void SteadyConductionProblem::setConductivity(
    std::shared_ptr<const Coefficient> coeff) {
  if (!coeff) {
    throw std::invalid_argument(
        "SteadyConductionProblem::setConductivity: coefficient must not be null");
  }
  k_mode_ = ConductivityMode::Coefficient;
  k_coeff_ = std::move(coeff);
  k_field_.clear();
  k_law_.reset();
  k_map_fn_ = {};
}

void SteadyConductionProblem::setConductivityField(
    const std::string& field_name) {
  if (field_name.empty()) {
    throw std::invalid_argument(
        "SteadyConductionProblem::setConductivityField: field_name must not be empty");
  }
  k_mode_ = ConductivityMode::Field;
  k_coeff_.reset();
  k_field_ = field_name;
  k_law_.reset();
  k_map_fn_ = {};
}

void SteadyConductionProblem::setConductivityField(
    const std::string& field_name, std::shared_ptr<const Coefficient> law) {
  if (field_name.empty()) {
    throw std::invalid_argument(
        "SteadyConductionProblem::setConductivityField: field_name must not be empty");
  }
  k_mode_ = ConductivityMode::Field;
  k_coeff_.reset();
  k_field_ = field_name;
  k_law_ = std::move(law);
  k_map_fn_ = {};
}

void SteadyConductionProblem::setConductivityField(
    const std::string& field_name, std::function<double(double)> map_fn) {
  if (field_name.empty()) {
    throw std::invalid_argument(
        "SteadyConductionProblem::setConductivityField: field_name must not be empty");
  }
  if (!map_fn) {
    throw std::invalid_argument(
        "SteadyConductionProblem::setConductivityField: map_fn must not be empty");
  }
  k_mode_ = ConductivityMode::Field;
  k_coeff_.reset();
  k_field_ = field_name;
  k_law_.reset();
  k_map_fn_ = std::move(map_fn);
}

void SteadyConductionProblem::setSource(
    std::shared_ptr<const Coefficient> coeff) {
  if (!coeff) {
    throw std::invalid_argument(
        "SteadyConductionProblem::setSource: coefficient must not be null");
  }
  s_mode_ = SourceMode::Coefficient;
  s_coeff_ = std::move(coeff);
  s_field_.clear();
}

void SteadyConductionProblem::setSourceField(const std::string& field_name) {
  if (field_name.empty()) {
    throw std::invalid_argument(
        "SteadyConductionProblem::setSourceField: fieldName must not be empty");
  }
  s_mode_ = SourceMode::Field;
  s_coeff_.reset();
  s_field_ = field_name;
}

void SteadyConductionProblem::addBoundaryCondition(
    const BoundaryCondition& bc) {
  bcs_.push_back(bc);
  has_cached_bdata_ = false;
}

std::string SteadyConductionProblem::name() const { return name_; }

std::vector<std::string> SteadyConductionProblem::reads() const {
  std::vector<std::string> list;
  std::unordered_set<std::string> seen;
  if (k_mode_ == ConductivityMode::Field && seen.insert(k_field_).second) {
    list.push_back(k_field_);
  }
  if (s_mode_ == SourceMode::Field && seen.insert(s_field_).second) {
    list.push_back(s_field_);
  }
  return list;
}

std::vector<std::string> SteadyConductionProblem::writes() const {
  return {target_field_};
}

void SteadyConductionProblem::validateSlab(const Field<double>& field,
                                            const std::string& label) const {
  const std::array<int, 3> want{grid_.nx(), grid_.localNy(), 1};
  if (field.shape3() != want) {
    throw std::invalid_argument(
        "SteadyConductionProblem: field '" + label +
        "' local shape disagrees with BoundaryGrid slab");
  }
}

void SteadyConductionProblem::initialize(FieldState& state) {
  validateSlab(state.current(target_field_), target_field_);
  for (const auto& r : reads()) {
    validateSlab(state.current(r), r);
  }
}

thermal::BoundaryData SteadyConductionProblem::buildBoundaryData(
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

  thermal::BoundaryData bdata;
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

void SteadyConductionProblem::ensureSolver(
    const thermal::BoundaryData& bdata) {
  if (solver_ && has_cached_bdata_ &&
      sameBoundaryData(cached_bdata_, bdata)) {
    return;
  }
  solver_ = std::make_unique<thermal::BoundaryConduction>(grid_, bdata);
  cached_bdata_ = bdata;
  has_cached_bdata_ = true;
}

SolveReport SteadyConductionProblem::solve(FieldState& state, double t,
                                           double dt) {
  if (!std::isfinite(t) || !std::isfinite(dt)) {
    throw std::invalid_argument(
        "SteadyConductionProblem::solve: t and dt must be finite");
  }
  if (k_mode_ == ConductivityMode::Unset) {
    throw std::logic_error(
        "SteadyConductionProblem::solve: conductivity has not been configured");
  }

  Field<double>& target = state.current(target_field_);
  validateSlab(target, target_field_);

  if (k_mode_ == ConductivityMode::Coefficient) {
    k_coeff_->evaluate(coeff_grid_, t, k_host_);
  } else {
    const Field<double>& src = state.current(k_field_);
    validateSlab(src, k_field_);
    aux_host_.copyFrom(src);
    const std::size_t n = k_host_.size();
    const double* in = aux_host_.hostData();
    double* out = k_host_.hostData();
    if (k_map_fn_) {
      for (std::size_t c = 0; c < n; ++c) {
        out[c] = k_map_fn_(in[c]);
      }
    } else if (k_law_) {
      const double lx = grid_.lx();
      const double ly = grid_.ly();
      for (std::size_t c = 0; c < n; ++c) {
        out[c] = k_law_->evalPoint(in[c], 0.0, 0.0, lx, ly, 1.0, t);
      }
    } else {
      for (std::size_t c = 0; c < n; ++c) {
        out[c] = in[c];
      }
    }
  }

  if (s_mode_ == SourceMode::Zero) {
    zeroField(s_host_);
  } else if (s_mode_ == SourceMode::Coefficient) {
    s_coeff_->evaluate(coeff_grid_, t, s_host_);
  } else {
    const Field<double>& src = state.current(s_field_);
    validateSlab(src, s_field_);
    s_host_.copyFrom(src);
  }

  const thermal::BoundaryData bdata = buildBoundaryData(t);
  ensureSolver(bdata);
  solver_->setConductivity(k_host_);
  solver_->setSource(s_host_);

  const int max_iter = solver_params_.getOr<int>("max_iter", kDefaultMaxIter);
  const double rtol = solver_params_.getDoubleOr("rtol", kDefaultRtol);
  const double atol = solver_params_.getDoubleOr("atol", kDefaultAtol);
  const int iters = solver_->solve(max_iter, rtol, atol);

  target.copyFrom(solver_->temperature());

  const double q_bottom = solver_->boundaryHeatOut(kFaceBottom);
  const double q_top = solver_->boundaryHeatOut(kFaceTop);
  const double q_left = solver_->boundaryHeatOut(kFaceLeft);
  const double q_right = solver_->boundaryHeatOut(kFaceRight);
  const double q_src = solver_->sourceIntegral();
  const double balance_error =
      (q_bottom + q_top + q_left + q_right) - q_src;

  SolveReport report;
  report.converged = true;
  report.iterations = iters;
  report.residual = solver_->residual();
  report.metrics.set("iterations", iters);
  report.metrics.set("residual", solver_->residual());
  report.metrics.set("rhsNorm", solver_->rhsNorm());
  report.metrics.set("sourceIntegral", q_src);
  report.metrics.set("heat_out_bottom", q_bottom);
  report.metrics.set("heat_out_top", q_top);
  report.metrics.set("heat_out_left", q_left);
  report.metrics.set("heat_out_right", q_right);
  report.metrics.set("balance_error", balance_error);
  last_report_ = report;
  return report;
}

}  // namespace alouette
