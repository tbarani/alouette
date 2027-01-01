// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file CellFft.h
 * \brief Internal field-aware FFT wrapper for periodic homogenization.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/fft/FieldFft.h"

#include <span>
#include <stdexcept>
#include <string>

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
  std::array<int, 3> spectralOrigin() const { return fft_.origin(); }
  /// \return Local real extents.
  std::array<int, 3> realShape() const { return fft_.realShape(); }
  /// \return Local spectral extents.
  std::array<int, 3> spectralShape() const { return fft_.spectralShape(); }
  /// \return The half-spectrum axis, or -1 for the full spectrum.
  int halfAxis() const { return fft_.halfAxis(); }
  /// \return Required residency of both transform operands.
  FieldResidency residency() const noexcept { return fft_.residency(); }

  /**
   * \brief Preflight a mutable iterate component against this rank's real slab.
   *
   * Call inside the cell's collective guard before using an unchecked FFT.
   *
   * \param field     The component field.
   * \param kind      What the component is ("strain", "gradient").
   * \param component The component index, named on failure only.
   * \throws std::invalid_argument On a shape mismatch or a read-only field.
   */
  void checkIterate(const Field<double>& field, const char* kind,
                    int component) const {
    const std::array<int, 3> shape = field.shape3();
    const std::array<int, 3> slab = realShape();
    if (shape != slab) {
      throw std::invalid_argument(
          std::string(kind) + " component " + std::to_string(component) +
          " has local shape (" + std::to_string(shape[0]) + ", " +
          std::to_string(shape[1]) + ", " + std::to_string(shape[2]) +
          ") but this rank's backend slab is (" + std::to_string(slab[0]) +
          ", " + std::to_string(slab[1]) + ", " + std::to_string(slab[2]) +
          ")");
    }
    if (!field.writable()) {
      throw std::invalid_argument(
          std::string(kind) + " component " + std::to_string(component) +
          " is read-only but the iterate must be writable");
    }
  }

  /// \brief Apply the unnormalized forward transform.
  /// \param in Real slab; preserved.
  /// \param out Spectral slab; overwritten.
  void forward(const Field<double>& in, Field<std::complex<double>>& out) {
    fft_.forwardUnchecked(in, out);
  }
  /// \brief Apply the inverse transform with global normalization.
  /// \param in Spectral slab; preserved.
  /// \param out Real slab; overwritten.
  void inverse(const Field<std::complex<double>>& in, Field<double>& out) {
    fft_.inverseUnchecked(in, out);
  }
  /// \brief Apply unnormalized forward transforms over a matched batch.
  /// \param ins Real input slabs; preserved.
  /// \param outs Spectral output slabs; overwritten.
  void forwardBatch(std::span<const Field<double>* const> ins,
                    std::span<Field<std::complex<double>>* const> outs) {
    fft_.forwardBatchUnchecked(ins, outs);
  }
  /// \brief Apply 1/N-normalized inverse transforms over a matched batch.
  /// \param ins Spectral input slabs; preserved.
  /// \param outs Real output slabs; overwritten.
  void inverseBatch(std::span<const Field<std::complex<double>>* const> ins,
                    std::span<Field<double>* const> outs) {
    fft_.inverseBatchUnchecked(ins, outs);
  }

 private:
  FieldFft fft_;
};

}  // namespace alouette::detail
