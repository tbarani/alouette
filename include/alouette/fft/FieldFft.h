// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file FieldFft.h
 * \brief Portable field-aware periodic Fourier transforms (Host and Device).
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/Execution.h"
#include "alouette/core/Field.h"
#include "alouette/fft/FftBackend.h"

#include <array>
#include <cstddef>
#include <memory>

namespace alouette {

/// Field-aware periodic 2D/3D FFT supporting both Host and Device execution via heFFTe.
class FieldFft {
 public:
  /**
   * \brief Construct a periodic FFT plan with persistent workspace.
   * \param kind      Transform representation (R2C or C2C).
   * \param shape     Global real-space extents (x, y, z), all positive.
   * \param mpi_comm  Opaque MPI communicator; distributed device plans require Runtime::configure_device.
   * \param execution Target execution space (Host or Device).
   * \param transport MPI buffer location for distributed device plans (default Staged).
   */
  FieldFft(FftKind kind, std::array<int, 3> shape, void* mpi_comm,
           ExecutionKind execution = ExecutionKind::Host,
           DeviceTransport transport = DeviceTransport::Staged);
  /// \brief Release the FFT plan and its scratch buffers.
  virtual ~FieldFft();

  /// \brief Move the plan and its buffers; the source is left empty.
  FieldFft(FieldFft&&) noexcept;
  /// \brief Move-assign the plan and its buffers; the source is left empty.
  /// \param other Source plan to move from.
  /// \return Reference to `*this`.
  FieldFft& operator=(FieldFft&& other) noexcept;

  /// \return Execution kind this plan was constructed for.
  ExecutionKind execution() const noexcept { return execution_; }
  /// \return Required Field residency for operands.
  FieldResidency residency() const noexcept {
    return execution_ == ExecutionKind::Host ? FieldResidency::Host : FieldResidency::Device;
  }
  /// \return Transform representation.
  FftKind kind() const noexcept { return kind_; }
  /// \return Half-spectrum axis (0 for R2C, -1 for C2C).
  int half_axis() const noexcept { return kind_ == FftKind::R2C ? 0 : -1; }
  /// \return Local real-space extents (x, y, z).
  std::array<int, 3> real_shape() const noexcept { return real_shape_; }
  /// \return Local spectral extents (x, y, z); x is shortened for r2c.
  std::array<int, 3> spectral_shape() const noexcept { return spectral_shape_; }
  /// \return Shared real and spectral lower corner in global coordinates.
  std::array<int, 3> origin() const noexcept { return origin_; }

  /// \return Bytes of explicit scratch/workspace, excluding opaque plan allocations.
  std::size_t workspace_bytes() const noexcept;

  /**
   * \brief Compute an unnormalized forward transform without modifying the input.
   * \param in  Real field of shape real_shape() and matching residency.
   * \param out Complex field of shape spectral_shape() and matching residency.
   */
  void forward(const Field<double>& in, Field<std::complex<double>>& out);

  /**
   * \brief Compute the 1/N-normalized inverse without modifying the spectrum.
   * \param in  Complex field of shape spectral_shape() and matching residency.
   * \param out Real field of shape real_shape() and matching residency.
   */
  void inverse(const Field<std::complex<double>>& in, Field<double>& out);

  /**
   * \brief Compute an unnormalized forward transform on pre-validated buffers.
   * \param in  Real field of shape real_shape() and matching residency.
   * \param out Complex field of shape spectral_shape() and matching residency.
   */
  void forward_unchecked(const Field<double>& in, Field<std::complex<double>>& out);

  /**
   * \brief Compute the 1/N-normalized inverse on pre-validated buffers.
   * \param in  Complex field of shape spectral_shape() and matching residency.
   * \param out Real field of shape real_shape() and matching residency.
   */
  void inverse_unchecked(const Field<std::complex<double>>& in, Field<double>& out);

  /// \cond INTERNAL
  struct ImplBase;
  /// \endcond

 private:
  FftKind kind_{FftKind::R2C};
  ExecutionKind execution_{ExecutionKind::Host};
  std::array<int, 3> real_shape_{};
  std::array<int, 3> spectral_shape_{};
  std::array<int, 3> origin_{};
  std::unique_ptr<ImplBase> impl_;
};

}  // namespace alouette
