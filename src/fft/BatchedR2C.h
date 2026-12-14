// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file BatchedR2C.h
 * \brief Thin backend-isolated 1D batched real-to-complex / complex-to-real FFT shim.
 * \author Tommaso Barani
 */
#pragma once

#include "../core/ExecSpace.h"

#include <memory>

namespace alouette::detail {

/// Batched 1D D2Z/Z2D transform over contiguous lines of length M (half spectrum M/2+1).
template <class Exec>
class BatchedR2C {
 public:
  /**
   * \brief Plan a batched 1D real-to-complex and inverse complex-to-real transform.
   * \param exec  Execution space instance (stream/queue on Device).
   * \param m     Real line length (positive even integer).
   * \param batch Number of contiguous lines.
   */
  BatchedR2C(const Exec& exec, int m, int batch);
  ~BatchedR2C();

  BatchedR2C(const BatchedR2C&) = delete;
  BatchedR2C& operator=(const BatchedR2C&) = delete;

  /// \brief Execute unnormalized forward 1D D2Z over all batched lines.
  /// \param real    Input real buffer of size m * batch (may be overwritten on Host).
  /// \param complex Output complex buffer of size (m/2 + 1) * batch.
  void forward(double* real, Kokkos::complex<double>* complex) const;

  /// \brief Execute unnormalized backward 1D Z2D over all batched lines.
  /// \param complex Input complex buffer of size (m/2 + 1) * batch (may be overwritten).
  /// \param real    Output real buffer of size m * batch.
  void backward(Kokkos::complex<double>* complex, double* real) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace alouette::detail
