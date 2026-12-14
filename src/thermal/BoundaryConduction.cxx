// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file BoundaryConduction.cxx
 * \brief BoundaryConduction: the mixed-boundary finite-volume operator, the
 *        lift and boundary right-hand side, and the transform-preconditioned CG.
 * \author Tommaso Barani
 */
#include "alouette/thermal/BoundaryConduction.h"

#include "alouette/core/Collective.h"
#include "alouette/core/ConjugateGradient.h"
#include "alouette/core/FVOperator2D.h"
#include "../core/MpiComm.h"

#include <algorithm>
#include <cmath>
#include <mpi.h>
#include <span>
#include <stdexcept>
#include <string>

namespace alouette {
namespace thermal {
namespace {

constexpr int kFaceCount = 4;

}  // namespace

/// \cond INTERNAL
struct BoundaryConduction::Impl {
  core::FVOperator2D fv_op;
  std::unique_ptr<fft::DistributedRealTransform> unit_transform;
  core::PcgWorkspace pcg_ws;
  Field<double> ell;
  Field<double> a_ell;
  Field<double> rhs;
  Field<double> x;
  Field<double> trial_T;

  Impl(const core::BoundaryGrid& grid, const BoundaryData& faces,
       fft::RealBasis bx, fft::RealBasis by)
      : fv_op(grid, faces),
        unit_transform(std::make_unique<fft::DistributedRealTransform>(grid, bx, by)),
        ell("bc_lift", grid.nx(), grid.local_ny()),
        a_ell("bc_A_ell", grid.nx(), grid.local_ny()),
        rhs("bc_rhs", grid.nx(), grid.local_ny()),
        x("bc_theta", grid.nx(), grid.local_ny()),
        trial_T("bc_trial_T", grid.nx(), grid.local_ny()) {}
};
/// \endcond

BoundaryConduction::BoundaryConduction(core::BoundaryGrid grid,
                                       BoundaryData faces)
    : grid_(grid),
      faces_(faces),
      k_("k", grid.nx(), grid.local_ny()),
      source_("S", grid.nx(), grid.local_ny()),
      temperature_("T", grid.nx(), grid.local_ny()) {
  const bool x_dirichlet = (faces_.x_faces == FaceKind::Dirichlet);
  const bool y_dirichlet = (faces_.y_faces == FaceKind::Dirichlet);

  std::string local_error;
  try {
    if (x_dirichlet && y_dirichlet) {
      throw std::invalid_argument(
          "BoundaryConduction: Dirichlet data on BOTH axes is refused in v1. The "
          "lift that carries the inhomogeneous data is one-dimensional "
          "(ell = T_bottom + (T_top - T_bottom) (y - y_origin)/Ly); a box with "
          "prescribed temperatures on all four faces needs a bilinear lift and "
          "its own derivation, not a casual second term.");
    }
    if (!x_dirichlet && !y_dirichlet) {
      throw std::invalid_argument(
          "BoundaryConduction: an all-insulated box is singular. -div(k grad T) "
          "= S with k grad T . n = 0 everywhere needs the compatibility condition "
          "int S = 0 AND a gauge to fix the constant mode; inventing either "
          "silently would change the answer by an arbitrary constant, so this API "
          "refuses the configuration instead of exposing a pure-Neumann Poisson "
          "solve by accident.");
    }
    if (!x_dirichlet && (faces_.left != 0.0 || faces_.right != 0.0)) {
      throw std::invalid_argument(
          "BoundaryConduction: temperatures prescribed on INSULATED x faces "
          "(left = " +
          std::to_string(faces_.left) + ", right = " + std::to_string(faces_.right) +
          "). An insulated face carries zero flux and no temperature value.");
    }
    if (!y_dirichlet && (faces_.bottom != 0.0 || faces_.top != 0.0)) {
      throw std::invalid_argument(
          "BoundaryConduction: temperatures prescribed on INSULATED y faces "
          "(bottom = " +
          std::to_string(faces_.bottom) + ", top = " + std::to_string(faces_.top) +
          "). An insulated face carries zero flux and no temperature value.");
    }
    for (const double v : {faces_.left, faces_.right, faces_.bottom, faces_.top}) {
      if (!std::isfinite(v)) {
        throw std::invalid_argument(
            "BoundaryConduction: a prescribed face temperature is not finite");
      }
    }
  } catch (const std::exception& e) {
    local_error = e.what();
  }
  const std::string refusal = core::collective_failure(
      local_error.empty(), local_error, grid_.communicator());
  if (!refusal.empty()) {
    throw std::invalid_argument(refusal);
  }
  if (grid_.size() > 1) {
    const double local_faces[6] = {
        static_cast<double>(faces_.x_faces), static_cast<double>(faces_.y_faces),
        faces_.left, faces_.right, faces_.bottom, faces_.top};
    double root_faces[6] = {local_faces[0], local_faces[1], local_faces[2],
                            local_faces[3], local_faces[4], local_faces[5]};
    MPI_Bcast(root_faces, 6, MPI_DOUBLE, 0,
              core::to_mpi_comm(grid_.communicator()));
    bool same = true;
    for (int i = 0; i < 6; ++i) {
      if (local_faces[i] != root_faces[i]) {
        same = false;
        break;
      }
    }
    const std::string mismatch = core::collective_failure(
        same, "BoundaryConduction: face boundary data must match on all ranks",
        grid_.communicator());
    if (!mismatch.empty()) {
      throw std::invalid_argument(mismatch);
    }
  }

  const fft::RealBasis bx = x_dirichlet ? fft::RealBasis::SineII
                                        : fft::RealBasis::CosineII;
  const fft::RealBasis by = y_dirichlet ? fft::RealBasis::SineII
                                        : fft::RealBasis::CosineII;
  impl_ = std::make_unique<Impl>(grid_, faces_, bx, by);

  std::fill_n(temperature_.host_data(), temperature_.size(), 0.0);
}

BoundaryConduction::~BoundaryConduction() = default;
BoundaryConduction::BoundaryConduction(BoundaryConduction&&) noexcept = default;
BoundaryConduction& BoundaryConduction::operator=(BoundaryConduction&&) noexcept = default;

void BoundaryConduction::set_conductivity(const Field<double>& k) {
  const auto shape = k.shape3();
  const auto want = temperature_.shape3();
  bool local_ok = (shape == want && k.residency() == FieldResidency::Host);
  std::string why;
  if (!local_ok) {
    why = "conductivity has extents (" + std::to_string(shape[0]) + ", " +
          std::to_string(shape[1]) + ", " + std::to_string(shape[2]) +
          "), expected (" + std::to_string(want[0]) + ", " +
          std::to_string(want[1]) + ", 1) on this rank's slab";
  } else {
    const std::size_t n = k.size();
    const double* v = k.host_data();
    for (std::size_t c = 0; c < n; ++c) {
      if (!std::isfinite(v[c]) || v[c] <= 0.0) {
        local_ok = false;
        why = "thermal conductivity must be positive and finite at every cell "
              "(a zero or negative k makes the operator singular and the "
              "harmonic face rule divides by the sum); first offender at flat "
              "index " +
              std::to_string(c) + " = " + std::to_string(v[c]);
        break;
      }
    }
  }
  const std::string refusal =
      core::collective_failure(local_ok, why, grid_.communicator());
  if (!refusal.empty()) {
    throw std::invalid_argument("BoundaryConduction::set_conductivity: " + refusal);
  }
  k_.copy_from(k);
  impl_->fv_op.set_conductivity(k_, false);
  has_k_ = true;
}

void BoundaryConduction::set_source(const Field<double>& s) {
  const auto shape = s.shape3();
  const auto want = temperature_.shape3();
  bool local_ok = (shape == want && s.residency() == FieldResidency::Host);
  std::string why;
  if (!local_ok) {
    why = "source has extents (" + std::to_string(shape[0]) + ", " +
          std::to_string(shape[1]) + ", " + std::to_string(shape[2]) +
          "), expected (" + std::to_string(want[0]) + ", " +
          std::to_string(want[1]) + ", 1) on this rank's slab";
  } else {
    const std::size_t n = s.size();
    const double* v = s.host_data();
    for (std::size_t c = 0; c < n; ++c) {
      if (!std::isfinite(v[c])) {
        local_ok = false;
        why = "the heat source must be finite at every cell; first offender at "
              "flat index " +
              std::to_string(c) + " = " + std::to_string(v[c]);
        break;
      }
    }
  }
  const std::string refusal =
      core::collective_failure(local_ok, why, grid_.communicator());
  if (!refusal.empty()) {
    throw std::invalid_argument("BoundaryConduction::set_source: " + refusal);
  }
  source_.copy_from(s);
  has_source_ = true;
}

void BoundaryConduction::apply_operator(const Field<double>& u,
                                        Field<double>& out) const {
  const auto shape = u.shape3();
  const auto want = temperature_.shape3();
  const std::string refusal = core::collective_failure(
      shape == want && out.shape3() == want &&
          u.residency() == FieldResidency::Host &&
          out.residency() == FieldResidency::Host &&
          has_k_ && u.host_data() != out.host_data(),
      "operator requires matching local slab shapes, conductivity, and distinct buffers",
      grid_.communicator());
  if (!refusal.empty()) {
    throw std::invalid_argument(
        "BoundaryConduction::apply_operator: " + refusal);
  }
  impl_->fv_op.apply(nullptr, u, out);
}

int BoundaryConduction::solve(int max_iter, double rtol, double atol) {
  const std::string refusal = core::collective_failure(
      has_k_ && has_source_ && max_iter >= 1 && std::isfinite(rtol) && rtol >= 0.0 &&
          std::isfinite(atol) && atol > 0.0,
      "solve requires conductivity, source, max_iter >= 1, finite rtol >= 0 and atol > 0",
      grid_.communicator());
  if (!refusal.empty()) {
    throw std::invalid_argument("BoundaryConduction::solve: " + refusal);
  }
  if (grid_.size() > 1) {
    const double local_params[3] = {static_cast<double>(max_iter), rtol, atol};
    double root_params[3] = {local_params[0], local_params[1], local_params[2]};
    MPI_Bcast(root_params, 3, MPI_DOUBLE, 0,
              core::to_mpi_comm(grid_.communicator()));
    const bool same = (local_params[0] == root_params[0] &&
                       local_params[1] == root_params[1] &&
                       local_params[2] == root_params[2]);
    const std::string mismatch = core::collective_failure(
        same, "solve parameters must match on all ranks", grid_.communicator());
    if (!mismatch.empty()) {
      throw std::invalid_argument("BoundaryConduction::solve: " + mismatch);
    }
  }

  const double local_min = *std::min_element(k_.host_data(), k_.host_data() + k_.size());
  const double local_max = *std::max_element(k_.host_data(), k_.host_data() + k_.size());
  const double packed[2] = {local_min, -local_max};
  double reduced[2] = {0.0, 0.0};
  MPI_Allreduce(packed, reduced, 2, MPI_DOUBLE, MPI_MIN,
                core::to_mpi_comm(grid_.communicator()));
  k_min_ = reduced[0];
  k_max_ = -reduced[1];
  k0_ = 0.5 * (k_min_ + k_max_);

  const std::size_t n = temperature_.size();
  impl_->fv_op.boundary_rhs(impl_->rhs);
  impl_->fv_op.evaluate_lift(impl_->ell);
  impl_->fv_op.apply(nullptr, impl_->ell, impl_->a_ell);
  double* rhs_v = impl_->rhs.host_data();
  const double* s_v = source_.host_data();
  const double* ae_v = impl_->a_ell.host_data();
  for (std::size_t c = 0; c < n; ++c) {
    rhs_v[c] += s_v[c] - ae_v[c];
  }

  core::PcgParams pcg_params;
  pcg_params.max_iter = max_iter;
  pcg_params.rtol = rtol;
  pcg_params.atol = atol;
  pcg_params.weight = grid_.cell_measure();
  pcg_params.zero_initial_guess = true;
  pcg_params.check_initial_residual = true;
  pcg_params.verify_true_residual = true;
  pcg_params.throw_on_cap = true;
  pcg_params.throw_on_breakdown = true;
  pcg_params.label = "BoundaryConduction::solve";

  const core::PcgStats stats = core::preconditioned_cg(
      [&](std::span<const double> u, std::span<double> out) {
        impl_->fv_op.apply({}, u, out);
      },
      [&](std::span<const double> r, std::span<double> z) {
        impl_->unit_transform->apply_inverse(r.data(), z.data(), 0.0, k0_);
      },
      std::span<const double>(impl_->rhs.host_data(), n),
      std::span<double>(impl_->x.host_data(), n),
      grid_.communicator(),
      pcg_params,
      &impl_->pcg_ws);

  const double* ev = impl_->ell.host_data();
  const double* xv = impl_->x.host_data();
  double* trv = impl_->trial_T.host_data();
  bool finite = true;
  for (std::size_t c = 0; c < n; ++c) {
    trv[c] = ev[c] + xv[c];
    if (!std::isfinite(trv[c])) finite = false;
  }
  const std::string finite_refusal = core::collective_failure(
      finite,
      "accepted temperature is not finite at iteration " + std::to_string(stats.iterations),
      grid_.communicator());
  if (!finite_refusal.empty()) {
    throw std::runtime_error("BoundaryConduction::solve: " + finite_refusal);
  }
  temperature_.copy_from(impl_->trial_T);
  iterations_ = stats.iterations;
  residual_ = stats.residual;
  rhs_norm_ = stats.rhs_norm;
  has_solution_ = true;
  return iterations_;
}

double BoundaryConduction::source_integral() const {
  if (!has_source_) {
    throw std::invalid_argument(
        "BoundaryConduction::source_integral: no source has been set");
  }
  const std::size_t n = source_.size();
  const double* s = source_.host_data();
  double local = 0.0;
  for (std::size_t c = 0; c < n; ++c) local += s[c];
  local *= grid_.cell_measure();
  double global = 0.0;
  MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM,
                core::to_mpi_comm(grid_.communicator()));
  return global;
}

double BoundaryConduction::boundary_heat_out(int face) const {
  if (face < 0 || face >= kFaceCount) {
    throw std::invalid_argument(
        "BoundaryConduction::boundary_heat_out: face must be 0 bottom, 1 top, "
        "2 left, 3 right, got " + std::to_string(face));
  }
  if (!has_solution_) {
    throw std::invalid_argument(
        "BoundaryConduction::boundary_heat_out: no accepted solve yet");
  }
  return impl_->fv_op.boundary_flux_out(face, temperature_);
}

}  // namespace thermal
}  // namespace alouette
