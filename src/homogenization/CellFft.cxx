// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file CellFft.cxx
 * \brief Select and dispatch Host and CUDA cell transforms.
 * \author Tommaso Barani
 */
#include "CellFft.h"
#include "alouette/core/Collective.h"
#include "../core/MpiComm.h"

#include <mpi.h>

#include <stdexcept>

namespace alouette::detail {
namespace {
std::array<int, 3> extents(const std::array<int, 3>& low, std::array<int, 3> high) {
  for (int a = 0; a < 3; ++a) high[a] -= low[a] - 1;
  return high;
}
}  // namespace

CellFft::CellFft(FftKind kind, std::array<int, 3> shape, void* comm,
                 ExecutionKind execution, CudaTransport transport)
    : kind_(kind) {
  if (!comm) throw std::invalid_argument("Cell FFT: null communicator");
  const std::array local{shape[0], shape[1], shape[2], static_cast<int>(kind),
                         static_cast<int>(execution), static_cast<int>(transport)};
  auto root = local;
  // Keep ranks from entering incompatible Host and CUDA plan collectives.
  MPI_Bcast(root.data(), static_cast<int>(root.size()), MPI_INT, 0,
            core::to_mpi_comm(comm));
  const auto disagreement = core::collective_failure(local == root,
      "Cell FFT: ranks disagree on grid extents, execution, FFT kind or transport", comm);
  if (!disagreement.empty()) throw std::invalid_argument(disagreement);
  switch (execution) {
    case ExecutionKind::Host:
      if (transport != CudaTransport::Staged)
        throw std::invalid_argument("Cell FFT: CUDA transport requires CUDA execution");
      host_ = make_heffte_backend(kind_, shape[0], shape[1], shape[2], comm);
      break;
    case ExecutionKind::Cuda:
      cuda_ = std::make_unique<CudaFft>(kind_, shape, comm, transport);
      break;
    default:
      throw std::invalid_argument("Cell FFT: unknown execution kind");
  }
}

std::array<int, 3> CellFft::origin() const {
  return cuda_ ? cuda_->origin() : host_->inbox_low();
}

std::array<int, 3> CellFft::spectral_origin() const {
  return cuda_ ? cuda_->origin() : host_->outbox_low();
}

std::array<int, 3> CellFft::real_shape() const {
  return cuda_ ? cuda_->real_shape() : extents(host_->inbox_low(), host_->inbox_high());
}

std::array<int, 3> CellFft::spectral_shape() const {
  return cuda_ ? cuda_->spectral_shape() : extents(host_->outbox_low(), host_->outbox_high());
}

int CellFft::half_axis() const {
  return cuda_ ? (kind_ == FftKind::R2C ? 0 : -1) : host_->half_axis();
}

FieldResidency CellFft::residency() const noexcept {
  return cuda_ ? FieldResidency::Cuda : FieldResidency::Host;
}

void CellFft::forward(const Field<double>& in, Field<std::complex<double>>& out) {
  if (cuda_) cuda_->forward_unchecked(in, out);
  else host_->forward(in.data(), out.data());
}

void CellFft::inverse(const Field<std::complex<double>>& in, Field<double>& out) {
  if (cuda_) cuda_->inverse_unchecked(in, out);
  else host_->inverse(in.data(), out.data());
}

}  // namespace alouette::detail
