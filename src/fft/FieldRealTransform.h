// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file FieldRealTransform.h
 * \brief Portable distributed 2D DCT-II/DST-II transforms across Host and Device spaces.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/BoundaryGrid.h"
#include "alouette/core/Execution.h"
#include "alouette/fft/RealTransform.h"

#include <memory>

namespace alouette::detail {

/// Single-source 2D mixed-BC real transform supporting Host and Device, Staged and Aware MPI.
class FieldRealTransform {
 public:
  /**
   * \brief Plan both axes and allocate reusable buffers.
   * \param grid      Distributed grid of nonempty row and column slabs.
   * \param bx        Basis along x.
   * \param by        Basis along y.
   * \param execution Target execution space (Host or Device).
   * \param transport MPI transpose buffer location on Device (Staged default, Aware opt-in).
   */
  FieldRealTransform(const core::BoundaryGrid& grid, fft::RealBasis bx, fft::RealBasis by,
                     ExecutionKind execution = ExecutionKind::Host,
                     DeviceTransport transport = DeviceTransport::Staged);
  ~FieldRealTransform();

  /// \brief Transform the physical row slab to the spectral column slab.
  /// \param rows    Input shape `(nx, local_ny, 1)` in the selected residency.
  /// \param columns Distinct output shape `(local_nx, ny, 1)` in the selected residency.
  void forward(const Field<double>& rows, Field<double>& columns);

  /// \brief Apply the normalized inverse transform.
  /// \param columns Input shape `(local_nx, ny, 1)` in the selected residency.
  /// \param rows    Distinct output shape `(nx, local_ny, 1)` in the selected residency.
  void inverse(const Field<double>& columns, Field<double>& rows);

  /// \brief Apply the inverse of `mass + scale * (-laplacian)` on resident slabs.
  /// \param rhs   Physical input slab.
  /// \param out   Physical output slab; may alias rhs.
  /// \param mass  Nonnegative, rank-uniform mass.
  /// \param scale Nonnegative, rank-uniform Laplacian coefficient.
  void apply_inverse(const Field<double>& rhs, Field<double>& out, double mass, double scale);

  /// \brief Apply the inverse of `mass + scale * (-laplacian)` on pre-validated slabs.
  /// \param rhs   Physical input slab.
  /// \param out   Physical output slab; may alias rhs.
  /// \param mass  Nonnegative, rank-uniform mass.
  /// \param scale Nonnegative, rank-uniform Laplacian coefficient.
  void apply_inverse_unchecked(const Field<double>& rhs, Field<double>& out,
                               double mass, double scale);

  /// \cond INTERNAL
  struct ImplBase;
  /// \endcond

 private:
  std::unique_ptr<ImplBase> impl_;
};

}  // namespace alouette::detail
