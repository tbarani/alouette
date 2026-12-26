// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file FieldFftHostPlan.h
 * \brief Pimpl wrapper isolating host heFFTe plan instantiation from NVCC.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/fft/FftBackend.h"

#include <array>
#include <complex>
#include <cstddef>
#include <memory>

namespace alouette::detail {

/**
 * \brief Host periodic heFFTe plan compiled without CUDA device passes.
 *
 * Isolates `heffte::fft3d<heffte_backend_t>` and
 * `heffte::fft3d_r2c<heffte_backend_t>` away from `<Kokkos_Core.hpp>` so that
 * the owning translation unit can be compiled with `--host-only` under
 * `nvcc_wrapper` when heFFTe enables AVX-512 in its stock backend.
 */
class HostHefftePlan {
 public:
  /**
   * \brief Construct a host heFFTe plan for the given local pencil boxes.
   * \param kind          Transform representation (`R2C` or `C2C`).
   * \param real_low      Inclusive global low corner of the real-space inbox.
   * \param real_high     Inclusive global high corner of the real-space inbox.
   * \param spectral_low  Inclusive global low corner of the spectral outbox.
   * \param spectral_high Inclusive global high corner of the spectral outbox.
   * \param mpi_comm      Opaque `MPI_Comm` pointer.
   */
  HostHefftePlan(FftKind kind, const std::array<int, 3>& real_low,
                 const std::array<int, 3>& real_high,
                 const std::array<int, 3>& spectral_low,
                 const std::array<int, 3>& spectral_high, void* mpi_comm);

  /// \brief Destroy the host heFFTe plan, locking FFTW if active.
  ~HostHefftePlan() noexcept;

  HostHefftePlan(const HostHefftePlan&) = delete;
  HostHefftePlan& operator=(const HostHefftePlan&) = delete;
  HostHefftePlan(HostHefftePlan&&) noexcept;
  HostHefftePlan& operator=(HostHefftePlan&&) noexcept;

  /**
   * \brief Required complex workspace element count for this plan.
   * \return Number of `std::complex<double>` workspace elements.
   */
  std::size_t workspaceCount() const noexcept;

  /**
   * \brief Query whether this plan performs real-to-complex transforms.
   * \return True for `FftKind::R2C`, false for `FftKind::C2C`.
   */
  bool isR2c() const noexcept;

  /**
   * \brief Execute an unnormalized forward R2C transform.
   * \param real_in  Real-space input scratch buffer (may be overwritten by backend).
   * \param spec_out Complex half-spectrum output buffer.
   * \param work     Complex workspace buffer of size `workspaceCount()`.
   */
  void forwardR2c(double* real_in, std::complex<double>* spec_out,
                  std::complex<double>* work);

  /**
   * \brief Execute an unnormalized forward C2C transform.
   * \param spec_in  Complex input scratch buffer.
   * \param spec_out Complex full-spectrum output buffer.
   * \param work     Complex workspace buffer of size `workspaceCount()`.
   */
  void forwardC2c(std::complex<double>* spec_in, std::complex<double>* spec_out,
                  std::complex<double>* work);

  /**
   * \brief Execute a 1/N-normalized inverse R2C transform.
   * \param spec_in  Complex half-spectrum input scratch buffer.
   * \param real_out Real-space output buffer.
   * \param work     Complex workspace buffer of size `workspaceCount()`.
   */
  void backwardR2c(std::complex<double>* spec_in, double* real_out,
                   std::complex<double>* work);

  /**
   * \brief Execute a 1/N-normalized inverse C2C transform.
   * \param spec_in  Complex full-spectrum input scratch buffer.
   * \param spec_out Complex real-space output scratch buffer.
   * \param work     Complex workspace buffer of size `workspaceCount()`.
   */
  void backwardC2c(std::complex<double>* spec_in,
                   std::complex<double>* spec_out, std::complex<double>* work);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace alouette::detail
