// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file BoundaryEvolutionProblem.cxx
 * \brief Implementation of the generic 2D mixed-boundary semi-implicit
 *        diffusion-reaction problem.
 * \author Tommaso Barani
 */
#include "alouette/problems/BoundaryEvolutionProblem.h"

#include "alouette/core/Collective.h"
#include "alouette/core/FVOperator2D.h"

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

core::FaceKind to_face_kind(BoundaryKind kind) {
  switch (kind) {
    case BoundaryKind::Insulated:
      return core::FaceKind::Insulated;
    case BoundaryKind::Dirichlet:
      return core::FaceKind::Dirichlet;
  }
  throw std::invalid_argument("BoundaryEvolutionProblem: unknown BoundaryKind");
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
        std::string("BoundaryEvolutionProblem: mismatched boundary condition kinds on ") +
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

void fill_field(Field<double>& f, double value) {
  double* data = f.host_data();
  const std::size_t n = f.size();
  for (std::size_t i = 0; i < n; ++i) {
    data[i] = value;
  }
}

}  // namespace

BoundaryEvolutionProblem::BoundaryEvolutionProblem(std::string name,
                                                   core::BoundaryGrid grid,
                                                   std::string target_field,
                                                   ExecutionKind execution)
    : name_(std::move(name)),
      grid_(grid),
      target_field_(std::move(target_field)),
      execution_(execution),
      coeff_grid_(CoefficientGrid::from_boundary(grid_)),
      u_host_("be_u", grid_.nx(), grid_.local_ny(), 1, FieldResidency::Host),
      d_host_("be_D", grid_.nx(), grid_.local_ny(), 1, FieldResidency::Host),
      r_host_("be_R", grid_.nx(), grid_.local_ny(), 1, FieldResidency::Host),
      mass_host_("be_mass", grid_.nx(), grid_.local_ny(), 1,
                 FieldResidency::Host),
      rhs_host_("be_rhs", grid_.nx(), grid_.local_ny(), 1,
                FieldResidency::Host),
      bc_rhs_host_("be_bc_rhs", grid_.nx(), grid_.local_ny(), 1,
                   FieldResidency::Host),
      diag_host_("be_diag", grid_.nx(), grid_.local_ny(), 1,
                 FieldResidency::Host),
      x_host_("be_x", grid_.nx(), grid_.local_ny(), 1, FieldResidency::Host) {
  if (name_.empty()) {
    throw std::invalid_argument(
        "BoundaryEvolutionProblem: name must not be empty");
  }
  if (target_field_.empty()) {
    throw std::invalid_argument(
        "BoundaryEvolutionProblem: target_field must not be empty");
  }
  (void)execution_;
}

void BoundaryEvolutionProblem::set_diffusivity(double constant_D) {
  if (!std::isfinite(constant_D) || constant_D < 0.0) {
    throw std::invalid_argument(
        "BoundaryEvolutionProblem::set_diffusivity: constant_D must be finite and >= 0");
  }
  diff_mode_ = DiffusivityMode::Constant;
  diff_const_ = constant_D;
  diff_coeff_.reset();
  diff_fn_ = {};
  extra_reads_.clear();
}

void BoundaryEvolutionProblem::set_diffusivity(
    std::shared_ptr<const Coefficient> coeff) {
  if (!coeff) {
    throw std::invalid_argument(
        "BoundaryEvolutionProblem::set_diffusivity: coefficient must not be null");
  }
  diff_mode_ = DiffusivityMode::Coefficient;
  diff_coeff_ = std::move(coeff);
  diff_fn_ = {};
  extra_reads_.clear();
}

void BoundaryEvolutionProblem::set_diffusivity_fn(
    std::function<double(double u)> fn, std::vector<std::string> extra_reads) {
  if (!fn) {
    throw std::invalid_argument(
        "BoundaryEvolutionProblem::set_diffusivity_fn: fn must not be empty");
  }
  for (const auto& r : extra_reads) {
    if (r.empty()) {
      throw std::invalid_argument(
          "BoundaryEvolutionProblem::set_diffusivity_fn: extra read name must not be empty");
    }
  }
  diff_mode_ = DiffusivityMode::Function;
  diff_coeff_.reset();
  diff_fn_ = std::move(fn);
  extra_reads_ = std::move(extra_reads);
}

void BoundaryEvolutionProblem::set_reaction(
    std::shared_ptr<const Coefficient> coeff) {
  if (!coeff) {
    throw std::invalid_argument(
        "BoundaryEvolutionProblem::set_reaction: coefficient must not be null");
  }
  reaction_coeff_ = std::move(coeff);
}

void BoundaryEvolutionProblem::set_mass_scale(double c) {
  if (!std::isfinite(c) || !(c > 0.0)) {
    throw std::invalid_argument(
        "BoundaryEvolutionProblem::set_mass_scale: mass scale must be finite and > 0");
  }
  mass_scale_ = c;
}

void BoundaryEvolutionProblem::add_boundary_condition(
    const BoundaryCondition& bc) {
  bcs_.push_back(bc);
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

void BoundaryEvolutionProblem::validate_slab(const Field<double>& field,
                                             const std::string& label) const {
  const std::array<int, 3> want{grid_.nx(), grid_.local_ny(), 1};
  if (field.shape3() != want) {
    throw std::invalid_argument(
        "BoundaryEvolutionProblem: field '" + label +
        "' local shape disagrees with BoundaryGrid slab");
  }
}

void BoundaryEvolutionProblem::initialize(FieldState& state) {
  for (const auto& r : reads()) {
    validate_slab(state.current(r), r);
  }
}

core::BoundaryData BoundaryEvolutionProblem::build_boundary_data(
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

  core::BoundaryData bdata;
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
  validate_slab(target, target_field_);
  for (const auto& r : extra_reads_) {
    validate_slab(state.current(r), r);
  }

  u_host_.copy_from(target);

  const std::size_t n = u_host_.size();
  switch (diff_mode_) {
    case DiffusivityMode::Constant:
      fill_field(d_host_, diff_const_);
      break;
    case DiffusivityMode::Coefficient:
      diff_coeff_->evaluate(coeff_grid_, t, d_host_);
      break;
    case DiffusivityMode::Function: {
      const double* u_data = u_host_.host_data();
      double* d_data = d_host_.host_data();
      for (std::size_t c = 0; c < n; ++c) {
        d_data[c] = diff_fn_(u_data[c]);
      }
      break;
    }
  }

  const core::BoundaryData bdata = build_boundary_data(t);
  core::FVOperator2D op(grid_, bdata);
  op.set_conductivity(d_host_, /*allow_zero=*/true);

  const double m_val = mass_scale_ / dt;
  fill_field(mass_host_, m_val);
  op.boundary_rhs(bc_rhs_host_);

  if (reaction_coeff_) {
    reaction_coeff_->evaluate(coeff_grid_, t, r_host_);
  } else {
    fill_field(r_host_, 0.0);
  }

  const double* u_data = u_host_.host_data();
  const double* r_data = r_host_.host_data();
  const double* bc_data = bc_rhs_host_.host_data();
  double* rhs_data = rhs_host_.host_data();
  for (std::size_t c = 0; c < n; ++c) {
    rhs_data[c] = m_val * u_data[c] + r_data[c] + bc_data[c];
  }

  const std::span<const double> mass_span(mass_host_.host_data(), n);
  const std::span<double> diag_span(diag_host_.host_data(), n);
  op.diagonal(mass_span, diag_span);

  bool diag_ok = true;
  for (std::size_t c = 0; c < n; ++c) {
    if (!(diag_span[c] > 0.0) || !std::isfinite(diag_span[c])) {
      diag_ok = false;
      break;
    }
  }
  const std::string diag_failure = core::collective_failure(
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

  x_host_.copy_from(u_host_);

  core::PcgParams pcg_params;
  pcg_params.max_iter =
      solver_params_.get_or<int>("max_iter", kDefaultMaxIter);
  pcg_params.rtol = solver_params_.get_double_or("rtol", kDefaultRtol);
  pcg_params.atol = solver_params_.get_double_or("atol", kDefaultAtol);
  pcg_params.weight = grid_.cell_measure();
  pcg_params.label = name_.c_str();

  const core::PcgStats stats = core::preconditioned_cg(
      apply, precond, std::span<const double>(rhs_host_.host_data(), n),
      std::span<double>(x_host_.host_data(), n), grid_.communicator(),
      pcg_params, &pcg_ws_);

  target.copy_from(x_host_);

  SolveReport report;
  report.converged = stats.converged;
  report.iterations = stats.iterations;
  report.residual = stats.residual;
  report.metrics.set("iterations", stats.iterations);
  report.metrics.set("residual", stats.residual);
  report.metrics.set("rhs_norm", stats.rhs_norm);
  last_report_ = report;
  return report;
}

}  // namespace alouette
