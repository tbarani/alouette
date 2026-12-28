// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file DeviceBoundaryStencil.h
 * \brief Resident mixed-boundary finite-volume conduction stencil.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/thermal/BoundaryConduction.h"
#include "../core/FieldOps.h"
#include "../core/DevicePhysicalRows.h"

namespace alouette::detail {

/**
 * \brief Internal homogeneous operator and inhomogeneous face forcing on Exec slabs.
 * \tparam Exec Execution space (HostExec or DeviceExec).
 */
template <class Exec>
class BoundaryStencil {
 public:
  /// \brief Allocate workspace and cache the resident positive conductivity.
  /// \param grid Physical row layout (nonempty slabs).
  /// \param faces Boundary kinds and prescribed values, uniform across ranks.
  /// \param conductivity Resident local conductivity.
  /// \param transport MPI buffer location (Staged default, Aware opt-in).
  BoundaryStencil(const core::BoundaryGrid& grid,
                  const thermal::BoundaryData& faces,
                  const Field<double>& conductivity,
                  DeviceTransport transport = DeviceTransport::Staged);

  /// \brief Replace cached conductivity and refresh coefficient halos.
  /// \param conductivity Valid positive resident conductivity on this slab.
  void setConductivity(const Field<double>& conductivity);

  /// \brief Apply the homogeneous operator.
  /// \param input Resident iterate.
  /// \param output Distinct resident destination.
  void apply(const Field<double>& input, Field<double>& output);
  /// \brief Apply the homogeneous operator without collective input validation.
  /// \param input Pre-validated resident iterate matching the slab shape.
  /// \param output Distinct pre-validated resident destination.
  void applyUnchecked(const Field<double>& input, Field<double>& output);
  /// \brief Build the complete right-hand side before lift subtraction.
  /// \param source Resident volumetric source.
  /// \param output Distinct resident destination for source plus face forcing.
  void rhs(const Field<double>& source, Field<double>& output) const;
  /// \brief Extract the diagonal of the homogeneous operator.
  /// \param output Resident destination.
  void diagonal(Field<double>& output) const;

  /// \brief Sample the linear Dirichlet lift at physical cell centres.
  /// \param output Resident destination.
  void lift(Field<double>& output) const;

  /// \brief Access cached resident conductivity slab.
  /// \return Const reference to the internal conductivity field.
  const Field<double>& conductivity() const noexcept { return conductivity_; }

 private:
  using View = RealView<Exec>;
  void check(const Field<double>& field) const;
  void evaluate(const Field<double>* input, Field<double>& output) const;
  void rebuildCoefficients();

  core::BoundaryGrid grid_;
  thermal::BoundaryData faces_;
  Field<double> conductivity_;
  View k_halos_, u_halos_;
  View w_west_, w_south_, w_north_halo_, w_bc_, diag_;
  PhysicalRows<Exec> rows_;
};

extern template class BoundaryStencil<HostExec>;
#ifdef ALOUETTE_HAVE_GPU
extern template class BoundaryStencil<DeviceExec>;
/// Compatibility alias for the device boundary stencil.
using DeviceBoundaryStencil = BoundaryStencil<DeviceExec>;
#endif

}  // namespace alouette::detail
