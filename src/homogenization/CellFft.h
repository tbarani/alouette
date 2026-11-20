// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file CellFft.h
 * \brief Internal field-aware FFT dispatch for periodic homogenization.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/fft/CudaFft.h"

namespace alouette::detail {

/// Own the selected FFT backend and dispatch transforms directly on Fields.
class CellFft {
 public:
  /// \brief Collectively select a periodic backend.
  /// \param kind Fourier representation.
  /// \param shape Global real grid dimensions in x, y, z order.
  /// \param comm Opaque MPI communicator.
  /// \param execution Execution backend.
  /// \param transport CUDA transpose transport.
  CellFft(FftKind kind, std::array<int, 3> shape, void* comm,
          ExecutionKind execution, CudaTransport transport);

  /// \return Global origin of this rank's real slab.
  std::array<int, 3> origin() const;
  /// \return Global origin of this rank's spectral slab.
  std::array<int, 3> spectral_origin() const;
  /// \return Local real extents.
  std::array<int, 3> real_shape() const;
  /// \return Local spectral extents.
  std::array<int, 3> spectral_shape() const;
  /// \return The half-spectrum axis, or -1 for the full spectrum.
  int half_axis() const;
  /// \return Required residency of both transform operands.
  FieldResidency residency() const noexcept;

  /// \brief Apply the unnormalized forward transform.
  /// \param in Real slab; preserved.
  /// \param out Spectral slab; overwritten.
  void forward(const Field<double>& in, Field<std::complex<double>>& out);
  /// \brief Apply the inverse transform with global normalization.
  /// \param in Spectral slab; preserved.
  /// \param out Real slab; overwritten.
  void inverse(const Field<std::complex<double>>& in, Field<double>& out);

 private:
  FftKind kind_;
  std::unique_ptr<FftBackend> host_;
  std::unique_ptr<CudaFft> cuda_;
};

}  // namespace alouette::detail
