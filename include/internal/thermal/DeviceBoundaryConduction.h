// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file DeviceBoundaryConduction.h
 * \brief Resident PCG for the mixed-boundary heat solve.
 * \author Tommaso Barani
 */
#pragma once

#include "thermal/DeviceBoundaryStencil.h"
#include "core/ExecSpace.h"
#include "fft/FieldRealTransform.h"

#include <functional>
#include <memory>

namespace alouette::detail {

/// Diagnostics for a successful mixed-boundary conduction solve only.
struct BoundaryConductionReport {
  int iterations;   ///< Accepted PCG iteration count.
  double residual;  ///< Volume-weighted true residual.
  double rhs_norm;  ///< Volume-weighted norm of the lifted right-hand side.
};

/**
 * \brief Resident PCG driver for the mixed-boundary heat solve.
 * \tparam Exec Kokkos execution space (`HostExec` or `DeviceExec`).
 */
template <class Exec>
class BoundaryConductionDriver {
 public:
  /// Diagnostics for a successful solve only.
  using Report = BoundaryConductionReport;

  /// The alternative resident reference inverse, overwriting its destination.
  using Inverse = std::function<void(const Field<double>&, Field<double>&)>;

  /// \brief Create reusable resident storage.
  /// \param grid Distributed physical grid.
  /// \param faces Mixed-boundary data.
  /// \param conductivity Initial conductivity slab, copied and cached.
  /// \param transport MPI buffer location (Staged default, Aware opt-in).
  BoundaryConductionDriver(const core::BoundaryGrid& grid,
                           const thermal::BoundaryData& faces,
                           const Field<double>& conductivity,
                           DeviceTransport transport = DeviceTransport::Staged);

  /// \brief Replace conductivity for subsequent solves.
  /// \param conductivity Resident coefficient slab.
  void setConductivity(const Field<double>& conductivity);

  /// \brief Solve with the explicitly selected bring-up Jacobi policy.
  /// \param source Finite resident source slab.
  /// \param temperature Resident destination, unchanged on failed solves.
  /// \param cap Maximum number of iterations.
  /// \param rtol Relative tolerance.
  /// \param atol Positive absolute tolerance.
  /// \return True residual and iteration count of the accepted solution.
  Report solveJacobi(const Field<double>& source, Field<double>& temperature,
                      int cap, double rtol, double atol);

  /// \brief Solve with an externally supplied resident SPD reference inverse.
  /// \param source Finite resident source slab.
  /// \param temperature Resident destination, unchanged on failed solves.
  /// \param cap Maximum number of iterations.
  /// \param rtol Relative tolerance.
  /// \param atol Positive absolute tolerance.
  /// \param inverse Collective resident reference preconditioner, or empty for internal Jacobi.
  /// \return True residual and iteration count of the accepted solution.
  Report solve(const Field<double>& source, Field<double>& temperature,
               int cap, double rtol, double atol, const Inverse& inverse);

  /// \brief Solve with the built-in resident DCT-II/DST-II spectral preconditioner.
  /// \param source Finite resident source slab.
  /// \param temperature Resident destination, unchanged on failed solves.
  /// \param cap Maximum number of iterations.
  /// \param rtol Relative tolerance.
  /// \param atol Positive absolute tolerance.
  /// \return True residual and iteration count of the accepted solution.
  Report solveSpectral(const Field<double>& source, Field<double>& temperature,
                       int cap, double rtol, double atol);

  /// \brief Access cached resident conductivity slab.
  /// \return Const reference to the internal conductivity field.
  const Field<double>& conductivity() const noexcept { return stencil_.conductivity(); }

 private:
  void jacobi(const Field<double>& r, Field<double>& z) const;
  double inner(const Field<double>& a, const Field<double>& b) const;
  void updateSpectralReference();
  core::BoundaryGrid grid_;
  thermal::BoundaryData faces_;
  DeviceTransport transport_;
  BoundaryStencil<Exec> stencil_;
  std::unique_ptr<FieldRealTransform> spectral_;
  double k0_{0.0};
  bool k0_dirty_{true};
  Field<double> lift_, rhs_, x_, r_, z_, p_, ap_, diagonal_;
};

extern template class BoundaryConductionDriver<HostExec>;
#ifdef ALOUETTE_HAVE_GPU
extern template class BoundaryConductionDriver<DeviceExec>;
/// Compatibility alias for the device mixed-boundary conduction driver.
using DeviceBoundaryConduction = BoundaryConductionDriver<DeviceExec>;
#endif

}  // namespace alouette::detail
