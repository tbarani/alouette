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

core::FaceKind to_face_kind(BoundaryKind kind) {
  switch (kind) {
    case BoundaryKind::Insulated:
      return core::FaceKind::Insulated;
    case BoundaryKind::Dirichlet:
      return core::FaceKind::Dirichlet;
  }
  throw std::invalid_argument("SteadyConductionProblem: unknown BoundaryKind");
}

double evaluate_bc_value(const BoundaryCondition& bc,
                         const core::BoundaryGrid& grid, double x, double y,
                         double t) {
  if (bc.kind == BoundaryKind::Insulated) {
    return 0.0;
  }
  if (bc.coefficient) {
    return bc.coefficient->eval_point(x, y, 0.0, grid.lx(), grid.ly(), 1.0, t);
  }
  return bc.value;
}

bool same_boundary_data(const thermal::BoundaryData& a,
                        const thermal::BoundaryData& b) noexcept {
  return a.x_faces == b.x_faces && a.y_faces == b.y_faces &&
         a.left == b.left && a.right == b.right && a.bottom == b.bottom &&
         a.top == b.top;
}

void assign_face(FaceState& slot, const BoundaryCondition& bc,
                 const core::BoundaryGrid& grid, double x, double y, double t) {
  slot.set = true;
  slot.kind = to_face_kind(bc.kind);
  slot.value = evaluate_bc_value(bc, grid, x, y, t);
}

void validate_axis(const FaceState& lo, const FaceState& hi,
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

void zero_field(Field<double>& f) {
  double* data = f.host_data();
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
      coeff_grid_(CoefficientGrid::from_boundary(grid_)),
      k_host_("sc_k", grid_.nx(), grid_.local_ny(), 1, FieldResidency::Host),
      s_host_("sc_s", grid_.nx(), grid_.local_ny(), 1, FieldResidency::Host),
      aux_host_("sc_aux", grid_.nx(), grid_.local_ny(), 1,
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

void SteadyConductionProblem::set_conductivity(
    std::shared_ptr<const Coefficient> coeff) {
  if (!coeff) {
    throw std::invalid_argument(
        "SteadyConductionProblem::set_conductivity: coefficient must not be null");
  }
  k_mode_ = ConductivityMode::Coefficient;
  k_coeff_ = std::move(coeff);
  k_field_.clear();
  k_law_.reset();
  k_map_fn_ = {};
}

void SteadyConductionProblem::set_conductivity_field(
    const std::string& field_name) {
  if (field_name.empty()) {
    throw std::invalid_argument(
        "SteadyConductionProblem::set_conductivity_field: field_name must not be empty");
  }
  k_mode_ = ConductivityMode::Field;
  k_coeff_.reset();
  k_field_ = field_name;
  k_law_.reset();
  k_map_fn_ = {};
}

void SteadyConductionProblem::set_conductivity_field(
    const std::string& field_name, std::shared_ptr<const Coefficient> law) {
  if (field_name.empty()) {
    throw std::invalid_argument(
        "SteadyConductionProblem::set_conductivity_field: field_name must not be empty");
  }
  k_mode_ = ConductivityMode::Field;
  k_coeff_.reset();
  k_field_ = field_name;
  k_law_ = std::move(law);
  k_map_fn_ = {};
}

void SteadyConductionProblem::set_conductivity_field(
    const std::string& field_name, std::function<double(double)> map_fn) {
  if (field_name.empty()) {
    throw std::invalid_argument(
        "SteadyConductionProblem::set_conductivity_field: field_name must not be empty");
  }
  if (!map_fn) {
    throw std::invalid_argument(
        "SteadyConductionProblem::set_conductivity_field: map_fn must not be empty");
  }
  k_mode_ = ConductivityMode::Field;
  k_coeff_.reset();
  k_field_ = field_name;
  k_law_.reset();
  k_map_fn_ = std::move(map_fn);
}

void SteadyConductionProblem::set_source(
    std::shared_ptr<const Coefficient> coeff) {
  if (!coeff) {
    throw std::invalid_argument(
        "SteadyConductionProblem::set_source: coefficient must not be null");
  }
  s_mode_ = SourceMode::Coefficient;
  s_coeff_ = std::move(coeff);
  s_field_.clear();
}

void SteadyConductionProblem::set_source_field(const std::string& field_name) {
  if (field_name.empty()) {
    throw std::invalid_argument(
        "SteadyConductionProblem::set_source_field: field_name must not be empty");
  }
  s_mode_ = SourceMode::Field;
  s_coeff_.reset();
  s_field_ = field_name;
}

void SteadyConductionProblem::add_boundary_condition(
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

void SteadyConductionProblem::validate_slab(const Field<double>& field,
                                            const std::string& label) const {
  const std::array<int, 3> want{grid_.nx(), grid_.local_ny(), 1};
  if (field.shape3() != want) {
    throw std::invalid_argument(
        "SteadyConductionProblem: field '" + label +
        "' local shape disagrees with BoundaryGrid slab");
  }
}

void SteadyConductionProblem::initialize(FieldState& state) {
  validate_slab(state.current(target_field_), target_field_);
  for (const auto& r : reads()) {
    validate_slab(state.current(r), r);
  }
}

thermal::BoundaryData SteadyConductionProblem::build_boundary_data(
    double t) const {
  const double x_min = grid_.x_origin();
  const double x_max = grid_.x_origin() + grid_.lx();
  const double x_mid = grid_.x_origin() + 0.5 * grid_.lx();
  const double y_min = grid_.y_origin();
  const double y_max = grid_.y_origin() + grid_.ly();
  const double y_mid = grid_.y_origin() + 0.5 * grid_.ly();

  FaceState left;
  FaceState right;
  FaceState bottom;
  FaceState top;

  for (const auto& bc : bcs_) {
    switch (bc.side) {
      case BoundarySide::XMin:
        assign_face(left, bc, grid_, x_min, y_mid, t);
        break;
      case BoundarySide::XMax:
        assign_face(right, bc, grid_, x_max, y_mid, t);
        break;
      case BoundarySide::YMin:
        assign_face(bottom, bc, grid_, x_mid, y_min, t);
        break;
      case BoundarySide::YMax:
        assign_face(top, bc, grid_, x_mid, y_max, t);
        break;
      case BoundarySide::XBoth:
        assign_face(left, bc, grid_, x_min, y_mid, t);
        assign_face(right, bc, grid_, x_max, y_mid, t);
        break;
      case BoundarySide::YBoth:
        assign_face(bottom, bc, grid_, x_mid, y_min, t);
        assign_face(top, bc, grid_, x_mid, y_max, t);
        break;
      case BoundarySide::All:
        assign_face(left, bc, grid_, x_min, y_mid, t);
        assign_face(right, bc, grid_, x_max, y_mid, t);
        assign_face(bottom, bc, grid_, x_mid, y_min, t);
        assign_face(top, bc, grid_, x_mid, y_max, t);
        break;
    }
  }

  thermal::BoundaryData bdata;
  validate_axis(left, right, "x", bdata.x_faces);
  validate_axis(bottom, top, "y", bdata.y_faces);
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

void SteadyConductionProblem::ensure_solver(
    const thermal::BoundaryData& bdata) {
  if (solver_ && has_cached_bdata_ &&
      same_boundary_data(cached_bdata_, bdata)) {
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
  validate_slab(target, target_field_);

  if (k_mode_ == ConductivityMode::Coefficient) {
    k_coeff_->evaluate(coeff_grid_, t, k_host_);
  } else {
    const Field<double>& src = state.current(k_field_);
    validate_slab(src, k_field_);
    aux_host_.copy_from(src);
    const std::size_t n = k_host_.size();
    const double* in = aux_host_.host_data();
    double* out = k_host_.host_data();
    if (k_map_fn_) {
      for (std::size_t c = 0; c < n; ++c) {
        out[c] = k_map_fn_(in[c]);
      }
    } else if (k_law_) {
      const double lx = grid_.lx();
      const double ly = grid_.ly();
      for (std::size_t c = 0; c < n; ++c) {
        out[c] = k_law_->eval_point(in[c], 0.0, 0.0, lx, ly, 1.0, t);
      }
    } else {
      for (std::size_t c = 0; c < n; ++c) {
        out[c] = in[c];
      }
    }
  }

  if (s_mode_ == SourceMode::Zero) {
    zero_field(s_host_);
  } else if (s_mode_ == SourceMode::Coefficient) {
    s_coeff_->evaluate(coeff_grid_, t, s_host_);
  } else {
    const Field<double>& src = state.current(s_field_);
    validate_slab(src, s_field_);
    s_host_.copy_from(src);
  }

  const thermal::BoundaryData bdata = build_boundary_data(t);
  ensure_solver(bdata);
  solver_->set_conductivity(k_host_);
  solver_->set_source(s_host_);

  const int max_iter = solver_params_.get_or<int>("max_iter", kDefaultMaxIter);
  const double rtol = solver_params_.get_double_or("rtol", kDefaultRtol);
  const double atol = solver_params_.get_double_or("atol", kDefaultAtol);
  const int iters = solver_->solve(max_iter, rtol, atol);

  target.copy_from(solver_->temperature());

  const double q_bottom = solver_->boundary_heat_out(kFaceBottom);
  const double q_top = solver_->boundary_heat_out(kFaceTop);
  const double q_left = solver_->boundary_heat_out(kFaceLeft);
  const double q_right = solver_->boundary_heat_out(kFaceRight);
  const double q_src = solver_->source_integral();
  const double balance_error =
      (q_bottom + q_top + q_left + q_right) - q_src;

  SolveReport report;
  report.converged = true;
  report.iterations = iters;
  report.residual = solver_->residual();
  report.metrics.set("iterations", iters);
  report.metrics.set("residual", solver_->residual());
  report.metrics.set("rhs_norm", solver_->rhs_norm());
  report.metrics.set("source_integral", q_src);
  report.metrics.set("heat_out_bottom", q_bottom);
  report.metrics.set("heat_out_top", q_top);
  report.metrics.set("heat_out_left", q_left);
  report.metrics.set("heat_out_right", q_right);
  report.metrics.set("balance_error", balance_error);
  last_report_ = report;
  return report;
}

}  // namespace alouette
