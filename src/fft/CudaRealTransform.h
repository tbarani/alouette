// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file CudaRealTransform.h
 * \brief Device-resident distributed DCT-II/DST-II transforms.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/BoundaryGrid.h"
#include "alouette/fft/RealTransform.h"

#include <memory>

namespace alouette::detail {

/// Mixed-BC transform with the same row and coefficient layouts as the Host transform.
class CudaRealTransform {
 public:
  /// \brief Plan both axes and allocate reusable buffers; MPI transposes use CUDA-aware MPI.
  /// \param grid Distributed grid of nonempty row and column slabs.
  /// \param bx Basis along x.
  /// \param by Basis along y.
  CudaRealTransform(const core::BoundaryGrid& grid, fft::RealBasis bx, fft::RealBasis by);
  ~CudaRealTransform();

  /// \brief Transform the physical row slab to the spectral column slab.
  /// \param rows CUDA input shape `(nx, local_ny, 1)`.
  /// \param columns Distinct CUDA output shape `(local_nx, ny, 1)`.
  void forward(const Field<double>& rows, Field<double>& columns);

  /// \brief Apply the normalized inverse transform.
  /// \param columns CUDA input shape `(local_nx, ny, 1)`.
  /// \param rows Distinct CUDA output shape `(nx, local_ny, 1)`.
  void inverse(const Field<double>& columns, Field<double>& rows);

  /// \brief Apply the inverse of `mass + scale * (-laplacian)` on resident slabs.
  /// \param rhs Physical CUDA input slab.
  /// \param out Physical CUDA output slab; may alias rhs.
  /// \param mass Nonnegative, rank-uniform mass.
  /// \param scale Nonnegative, rank-uniform Laplacian coefficient.
  void apply_inverse(const Field<double>& rhs, Field<double>& out, double mass, double scale);

  /// \brief Apply the inverse of `mass + scale * (-laplacian)` on pre-validated slabs.
  /// \param rhs Physical CUDA input slab.
  /// \param out Physical CUDA output slab; may alias rhs.
  /// \param mass Nonnegative, rank-uniform mass.
  /// \param scale Nonnegative, rank-uniform Laplacian coefficient.
  void apply_inverse_unchecked(const Field<double>& rhs, Field<double>& out, double mass, double scale);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace alouette::detail
