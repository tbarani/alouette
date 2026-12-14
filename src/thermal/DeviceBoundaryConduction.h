// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file DeviceBoundaryConduction.h
 * \brief Resident PCG for the mixed-boundary heat solve.
 * \author Tommaso Barani
 */
#pragma once

#include "DeviceBoundaryStencil.h"

#include <functional>

namespace alouette::detail {

/// Internal CUDA conduction solve; caller owns the accepted temperature.
class DeviceBoundaryConduction {
 public:
  /// Diagnostics for a successful solve only.
  struct Report {
    int iterations;   ///< Accepted PCG iteration count.
    double residual;  ///< Volume-weighted true residual.
    double rhs_norm;  ///< Volume-weighted norm of the lifted right-hand side.
  };

  /// The alternative resident reference inverse, overwriting its destination.
  using Inverse = std::function<void(const Field<double>&, Field<double>&)>;

  /// \brief Create reusable device storage.
  /// \param grid Distributed physical grid.
  /// \param faces Mixed-boundary data.
  /// \param conductivity Initial conductivity slab, copied and cached.
  /// \param transport MPI buffer location (Staged default, Aware opt-in).
  DeviceBoundaryConduction(const core::BoundaryGrid& grid,
                         const thermal::BoundaryData& faces,
                         const Field<double>& conductivity,
                         DeviceTransport transport = DeviceTransport::Staged);

  /// \brief Replace conductivity for subsequent solves.
  /// \param conductivity Resident coefficient slab.
  void set_conductivity(const Field<double>& conductivity);

  /// \brief Solve with the explicitly selected bring-up Jacobi policy.
  /// \param source Finite resident source slab.
  /// \param temperature Resident destination, unchanged on failed solves.
  /// \param cap Maximum number of iterations.
  /// \param rtol Relative tolerance.
  /// \param atol Positive absolute tolerance.
  /// \return True residual and iteration count of the accepted solution.
  Report solve_jacobi(const Field<double>& source, Field<double>& temperature,
                      int cap, double rtol, double atol);

  /// \brief Solve with an externally supplied resident SPD reference inverse.
  /// \param source Finite resident source slab.
  /// \param temperature Resident destination, unchanged on failed solves.
  /// \param cap Maximum number of iterations.
  /// \param rtol Relative tolerance.
  /// \param atol Positive absolute tolerance.
  /// \param inverse Collective CUDA reference preconditioner, or empty for internal Jacobi.
  /// \return True residual and iteration count of the accepted solution.
  Report solve(const Field<double>& source, Field<double>& temperature,
               int cap, double rtol, double atol, const Inverse& inverse);

 private:
  void jacobi(const Field<double>& r, Field<double>& z) const;
  double inner(const Field<double>& a, const Field<double>& b) const;
  core::BoundaryGrid grid_;
  DeviceBoundaryStencil stencil_;
  Field<double> lift_, rhs_, x_, r_, z_, p_, ap_, diagonal_;
};

}  // namespace alouette::detail
