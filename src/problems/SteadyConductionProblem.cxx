// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file SteadyConductionProblem.cxx
 * \brief Implementation of the generic 2D mixed-boundary steady conduction problem.
 * \author Tommaso Barani
 */
#include "alouette/problems/SteadyConductionProblem.h"

#ifdef ALOUETTE_HAVE_GPU
#include "alouette/core/Collective.h"
#include "../core/ExecSpace.h"
#include "../core/FieldAccess.h"
#include "../core/MpiComm.h"
#include "../thermal/DeviceBoundaryConduction.h"
#include <mpi.h>
#endif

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

struct SteadyConductionProblem::DeviceState {
#ifdef ALOUETTE_HAVE_GPU
  std::unique_ptr<detail::DeviceBoundaryConduction> solver;
  Field<double> k_dev;
  Field<double> s_dev;
  Field<double> t_dev;

  explicit DeviceState(const core::BoundaryGrid& g)
      : k_dev("sc_k_dev", g.nx(), g.localNy(), 1, FieldResidency::Device),
        s_dev("sc_s_dev", g.nx(), g.localNy(), 1, FieldResidency::Device),
        t_dev("sc_t_dev", g.nx(), g.localNy(), 1, FieldResidency::Device) {}
#endif
};

#ifdef ALOUETTE_HAVE_GPU
namespace {

double deviceSourceIntegral(const core::BoundaryGrid& grid,
                            const Field<double>& source) {
  double local = 0.0;
  // The view acquisition and local reduction are rank-local and can fail on
  // one rank only; coordinate the refusal before the Allreduce so no rank is
  // stranded inside it.
  core::collectiveGuard(grid.communicator(),
                        "SteadyConductionProblem device source integral", [&] {
    const std::size_t n = source.size();
    if (n > 0) {
      const auto s = detail::FieldAccess::view<detail::DeviceExec>(source, true);
      const detail::DeviceExec exec;
      Kokkos::parallel_reduce(
          "steady conduction device source integral",
          detail::RangePolicy<detail::DeviceExec>(exec, 0, n),
          KOKKOS_LAMBDA(std::size_t c, double& acc) { acc += s(c); }, local);
    }
    local *= grid.cellMeasure();
  });
  double global = 0.0;
  MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM,
                core::toMpiComm(grid.communicator()));
  return global;
}

double deviceBoundaryHeatOut(const core::BoundaryGrid& grid,
                             const thermal::BoundaryData& faces,
                             int face, const Field<double>& k_field,
                             const Field<double>& t_field) {
  const bool y_face = (face == kFaceBottom || face == kFaceTop);
  const int nx = grid.nx();
  const int ny = grid.localNy();
  const int gj0 = grid.localY0();
  double local = 0.0;
  // Every rank runs the same guard + Allreduce sequence: the face kind and
  // the face ownership only gate the rank-local contribution, never the
  // collectives, so rank-local boundary data cannot strand a peer inside the
  // reduction, and a rank-local view/reduction failure is coordinated first.
  core::collectiveGuard(grid.communicator(),
                        "SteadyConductionProblem device boundary heat out", [&] {
    const bool applies = y_face ? (faces.y_faces == core::FaceKind::Dirichlet)
                                : (faces.x_faces == core::FaceKind::Dirichlet);
    if (!applies) {
      return;
    }
    const detail::DeviceExec exec;
    const auto k = detail::FieldAccess::view<detail::DeviceExec>(k_field, true);
    const auto u = detail::FieldAccess::view<detail::DeviceExec>(t_field, true);
    if (y_face) {
      const bool is_bottom = (face == kFaceBottom);
      const double t_face = is_bottom ? faces.bottom : faces.top;
      const int row = is_bottom ? 0 : ny - 1;
      const bool owns_face = is_bottom ? (gj0 == 0) : (gj0 + ny == grid.ny());
      if (owns_face && ny > 0 && nx > 0) {
        const double q_area = grid.hx() / (0.5 * grid.hy());
        const std::size_t row_off =
            static_cast<std::size_t>(nx) * static_cast<std::size_t>(row);
        Kokkos::parallel_reduce(
            "steady conduction device y heat flux",
            detail::RangePolicy<detail::DeviceExec>(exec, 0, static_cast<std::size_t>(nx)),
            KOKKOS_LAMBDA(std::size_t i, double& acc) {
              const std::size_t c = row_off + i;
              acc += q_area * k(c) * (u(c) - t_face);
            },
            local);
      }
    } else {
      const bool is_left = (face == kFaceLeft);
      const double t_face = is_left ? faces.left : faces.right;
      const int col = is_left ? 0 : nx - 1;
      if (ny > 0 && nx > 0) {
        const double q_area = grid.hy() / (0.5 * grid.hx());
        const std::size_t snx = static_cast<std::size_t>(nx);
        const std::size_t scol = static_cast<std::size_t>(col);
        Kokkos::parallel_reduce(
            "steady conduction device x heat flux",
            detail::RangePolicy<detail::DeviceExec>(exec, 0, static_cast<std::size_t>(ny)),
            KOKKOS_LAMBDA(std::size_t j, double& acc) {
              const std::size_t c = scol + snx * j;
              acc += q_area * k(c) * (u(c) - t_face);
            },
            local);
      }
    }
  });
  double global = 0.0;
  MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM,
                core::toMpiComm(grid.communicator()));
  return global;
}

}  // namespace
#endif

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
}

SteadyConductionProblem::~SteadyConductionProblem() = default;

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

  // Rank-local prologue: field lookup, slab validation, solver controls and
  // boundary data. Each step can fail on one rank only (user coefficients and
  // bound fields are rank-local), so the device path runs it inside
  // core::collectiveGuard before the first device collective; the host path
  // keeps its existing refusal behaviour and runs it directly.
  Field<double>* target_ptr = nullptr;
  int max_iter = kDefaultMaxIter;
  double rtol = kDefaultRtol;
  double atol = kDefaultAtol;
  thermal::BoundaryData bdata;
  const auto prologue = [&] {
    Field<double>& target = state.current(target_field_);
    validateSlab(target, target_field_);
    target_ptr = &target;
    max_iter = solver_params_.getOr<int>("max_iter", kDefaultMaxIter);
    rtol = solver_params_.getDoubleOr("rtol", kDefaultRtol);
    atol = solver_params_.getDoubleOr("atol", kDefaultAtol);
    bdata = buildBoundaryData(t);
  };

#ifdef ALOUETTE_HAVE_GPU
  if (execution_ == ExecutionKind::Device) {
    // Coordinate every rank-local setup failure before the solver's own
    // collectives. The solver construction, setConductivity and solveSpectral
    // below coordinate their internal validation themselves and must not be
    // wrapped in an outer guard.
    core::collectiveGuard(grid_.communicator(),
                          "SteadyConductionProblem::solve device setup", [&] {
      prologue();
      if (!device_state_) {
        device_state_ = std::make_unique<DeviceState>(grid_);
      }
      if (k_mode_ == ConductivityMode::Coefficient) {
        k_coeff_->evaluate(coeff_grid_, t, k_host_);
        device_state_->k_dev.copyFrom(k_host_);
      } else {
        const Field<double>& src = state.current(k_field_);
        validateSlab(src, k_field_);
        if (!k_map_fn_ && !k_law_) {
          device_state_->k_dev.copyFrom(src);
        } else {
          aux_host_.copyFrom(src);
          const std::size_t n = k_host_.size();
          const double* in = aux_host_.hostData();
          double* out = k_host_.hostData();
          if (k_map_fn_) {
            for (std::size_t c = 0; c < n; ++c) {
              out[c] = k_map_fn_(in[c]);
            }
          } else {
            const double lx = grid_.lx();
            const double ly = grid_.ly();
            for (std::size_t c = 0; c < n; ++c) {
              out[c] = k_law_->evalPoint(in[c], 0.0, 0.0, lx, ly, 1.0, t);
            }
          }
          device_state_->k_dev.copyFrom(k_host_);
        }
      }

      if (s_mode_ == SourceMode::Zero) {
        zeroField(s_host_);
        device_state_->s_dev.copyFrom(s_host_);
      } else if (s_mode_ == SourceMode::Coefficient) {
        s_coeff_->evaluate(coeff_grid_, t, s_host_);
        device_state_->s_dev.copyFrom(s_host_);
      } else {
        const Field<double>& src = state.current(s_field_);
        validateSlab(src, s_field_);
        device_state_->s_dev.copyFrom(src);
      }
    });

    Field<double>& target = *target_ptr;

    if (!device_state_->solver || !has_cached_bdata_ ||
        !sameBoundaryData(cached_bdata_, bdata)) {
      device_state_->solver = std::make_unique<detail::DeviceBoundaryConduction>(
          grid_, bdata, device_state_->k_dev);
      cached_bdata_ = bdata;
      has_cached_bdata_ = true;
    } else {
      device_state_->solver->setConductivity(device_state_->k_dev);
    }

    const auto dev_report = device_state_->solver->solveSpectral(
        device_state_->s_dev, device_state_->t_dev, max_iter, rtol, atol);

    // The writeback is rank-local and precedes the metric reductions below.
    core::collectiveGuard(grid_.communicator(),
                          "SteadyConductionProblem::solve device writeback", [&] {
      target.copyFrom(device_state_->t_dev);
    });

    const double q_bottom = deviceBoundaryHeatOut(
        grid_, bdata, kFaceBottom, device_state_->k_dev, device_state_->t_dev);
    const double q_top = deviceBoundaryHeatOut(
        grid_, bdata, kFaceTop, device_state_->k_dev, device_state_->t_dev);
    const double q_left = deviceBoundaryHeatOut(
        grid_, bdata, kFaceLeft, device_state_->k_dev, device_state_->t_dev);
    const double q_right = deviceBoundaryHeatOut(
        grid_, bdata, kFaceRight, device_state_->k_dev, device_state_->t_dev);
    const double q_src = deviceSourceIntegral(grid_, device_state_->s_dev);
    const double balance_error =
        (q_bottom + q_top + q_left + q_right) - q_src;

    SolveReport report;
    report.converged = true;
    report.iterations = dev_report.iterations;
    report.residual = dev_report.residual;
    report.tolerance = rtol;
    report.failing_problem.clear();
    report.metrics.set("iterations", dev_report.iterations);
    report.metrics.set("residual", dev_report.residual);
    report.metrics.set("rhsNorm", dev_report.rhs_norm);
    report.metrics.set("sourceIntegral", q_src);
    report.metrics.set("heat_out_bottom", q_bottom);
    report.metrics.set("heat_out_top", q_top);
    report.metrics.set("heat_out_left", q_left);
    report.metrics.set("heat_out_right", q_right);
    report.metrics.set("balance_error", balance_error);
    last_report_ = report;
    return report;
  }
#endif

  prologue();
  Field<double>& target = *target_ptr;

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

  ensureSolver(bdata);
  solver_->setConductivity(k_host_);
  solver_->setSource(s_host_);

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
  report.tolerance = rtol;
  report.failing_problem.clear();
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
