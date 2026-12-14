// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file CellFft.h
 * \brief Internal field-aware FFT wrapper for periodic homogenization.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/fft/FieldFft.h"

namespace alouette::detail {

/// Thin homogenization wrapper around FieldFft.
class CellFft {
 public:
  /// \brief Collectively construct a periodic FFT backend.
  /// \param kind Fourier representation.
  /// \param shape Global real grid dimensions in x, y, z order.
  /// \param comm Opaque MPI communicator.
  /// \param execution Execution backend.
  /// \param transport Device transpose transport.
  CellFft(FftKind kind, std::array<int, 3> shape, void* comm,
          ExecutionKind execution, DeviceTransport transport);

  /// \return Global origin of this rank's real slab.
  std::array<int, 3> origin() const { return fft_.origin(); }
  /// \return Global origin of this rank's spectral slab.
  std::array<int, 3> spectral_origin() const { return fft_.origin(); }
  /// \return Local real extents.
  std::array<int, 3> real_shape() const { return fft_.real_shape(); }
  /// \return Local spectral extents.
  std::array<int, 3> spectral_shape() const { return fft_.spectral_shape(); }
  /// \return The half-spectrum axis, or -1 for the full spectrum.
  int half_axis() const { return fft_.half_axis(); }
  /// \return Required residency of both transform operands.
  FieldResidency residency() const noexcept { return fft_.residency(); }

  /// \brief Apply the unnormalized forward transform.
  /// \param in Real slab; preserved.
  /// \param out Spectral slab; overwritten.
  void forward(const Field<double>& in, Field<std::complex<double>>& out) {
    fft_.forward_unchecked(in, out);
  }
  /// \brief Apply the inverse transform with global normalization.
  /// \param in Spectral slab; preserved.
  /// \param out Real slab; overwritten.
  void inverse(const Field<std::complex<double>>& in, Field<double>& out) {
    fft_.inverse_unchecked(in, out);
  }

 private:
  FieldFft fft_;
};

}  // namespace alouette::detail
