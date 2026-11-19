// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file CudaFft.h
 * \brief Field-aware periodic CUDA Fourier transforms.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/Field.h"
#include "alouette/fft/FftBackend.h"

namespace alouette {

/// Synchronous, single-rank CUDA FFT. Existing raw-pointer FFTs remain Host-only.
class CudaFft {
 public:
  /**
   * \brief Construct a cuFFT plan with persistent workspace.
   * \param kind Transform representation.
   * \param shape Real-space extents (x, y, z), all positive.
   * \param mpi_comm Opaque communicator; currently must have exactly one rank.
   */
  CudaFft(FftKind kind, std::array<int, 3> shape, void* mpi_comm);
  ~CudaFft();

  /// \return Real-space extents (x, y, z).
  std::array<int, 3> real_shape() const noexcept { return real_shape_; }
  /// \return Spectral extents (x, y, z); x is shortened for r2c.
  std::array<int, 3> spectral_shape() const noexcept { return spectral_shape_; }

  /// \return Bytes of explicit device scratch/workspace, excluding opaque plan allocations.
  std::size_t workspace_bytes() const noexcept;

  /**
   * \brief Compute an unnormalized forward transform without modifying the input.
   * \param in Real CUDA field of shape real_shape().
   * \param out Complex CUDA field of shape spectral_shape().
   */
  void forward(const Field<double>& in, Field<std::complex<double>>& out);

  /**
   * \brief Compute the 1/N-normalized inverse without modifying the spectrum.
   * \param in Complex CUDA field of shape spectral_shape().
   * \param out Real CUDA field of shape real_shape().
   */
  void inverse(const Field<std::complex<double>>& in, Field<double>& out);

 private:
  struct Impl;
  std::array<int, 3> real_shape_;
  std::array<int, 3> spectral_shape_;
  std::unique_ptr<Impl> impl_;
};

}  // namespace alouette
