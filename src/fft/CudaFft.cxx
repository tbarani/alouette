// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file CudaFft.cxx
 * \brief Synchronous cuFFT plans and their device-resident scratch buffers.
 * \author Tommaso Barani
 */
#include "alouette/fft/CudaFft.h"

#include <stdexcept>

#ifdef ALOUETTE_HAVE_GPU
#include "../core/FieldOps.h"
#include <heffte.h>
#include <mpi.h>

#include <limits>
#endif

namespace alouette {
#ifdef ALOUETTE_HAVE_GPU
namespace {
using Real = Kokkos::View<double*, Kokkos::CudaSpace>;
using Complex = Kokkos::View<cufftDoubleComplex*, Kokkos::CudaSpace>;
using Range = Kokkos::RangePolicy<Kokkos::Cuda, Kokkos::IndexType<std::size_t>>;
using Backend = heffte::backend::cufft;

void validate_shape(const std::array<int, 3>& shape) {
  int count = 1;
  for (const auto extent : shape) {
    if (extent <= 0 || count > std::numeric_limits<int>::max() / extent) {
      throw std::invalid_argument("CudaFft: shape must be positive and fit the plan index type");
    }
    count *= extent;
  }
}

heffte::box3d<int> box(const std::array<int, 3>& shape) {
  return {{0, 0, 0}, {shape[0] - 1, shape[1] - 1, shape[2] - 1}, {0, 1, 2}};
}
}  // namespace

struct CudaFft::Impl {
  Impl(FftKind kind, const heffte::box3d<int>& real, const heffte::box3d<int>& spectral,
       MPI_Comm comm) {
    auto opts = heffte::default_options<Backend>();
    opts.use_gpu_aware = false;
    std::size_t work = 0;
    if (kind == FftKind::R2C) {
      r2c = std::make_unique<heffte::fft3d_r2c<Backend>>(
          exec.cuda_stream(), real, spectral, 0, comm, opts);
      real_scratch = Real("cuda_fft_real_scratch", real.count());
      work = r2c->size_workspace();
    } else {
      c2c = std::make_unique<heffte::fft3d<Backend>>(exec.cuda_stream(), real, spectral, comm, opts);
      inverse_scratch = Complex("cuda_fft_inverse_scratch", real.count());
      work = c2c->size_workspace();
    }
    spectral_scratch = Complex("cuda_fft_spectral_scratch", spectral.count());
    workspace = Complex("cuda_fft_workspace", work);
  }

  Kokkos::Cuda exec;
  std::unique_ptr<heffte::fft3d_r2c<Backend>> r2c;
  std::unique_ptr<heffte::fft3d<Backend>> c2c;
  Real real_scratch;
  Complex spectral_scratch, inverse_scratch, workspace;
};
#else
struct CudaFft::Impl {};
#endif

CudaFft::CudaFft(FftKind kind, std::array<int, 3> shape, void* mpi_comm)
    : real_shape_(shape), spectral_shape_(shape) {
#ifdef ALOUETTE_HAVE_GPU
  if (!Runtime::usable() || mpi_comm == nullptr) {
    throw std::invalid_argument("CudaFft: initialize Runtime and provide a communicator");
  }
  validate_shape(shape);
  if (kind == FftKind::R2C) {
    spectral_shape_[0] = shape[0] / 2 + 1;
  } else if (kind != FftKind::C2C) {
    throw std::invalid_argument("CudaFft: unknown transform kind");
  }
  // Opaque communicator boundary keeps mpi.h out of the public FFT API.
  const MPI_Comm comm = reinterpret_cast<MPI_Comm>(mpi_comm);
  int ranks = 0;
  MPI_Comm_size(comm, &ranks);
  if (ranks != 1) throw std::invalid_argument("CudaFft: only single-rank plans are qualified");
  impl_ = std::make_unique<Impl>(kind, box(real_shape_), box(spectral_shape_), comm);
#else
  (void)kind;
  (void)mpi_comm;
  throw std::invalid_argument("CudaFft: requires ALOUETTE_WITH_GPU=ON");
#endif
}

CudaFft::~CudaFft() = default;

std::size_t CudaFft::workspace_bytes() const noexcept {
#ifdef ALOUETTE_HAVE_GPU
  return impl_->real_scratch.size() * sizeof(double) +
      (impl_->spectral_scratch.size() + impl_->inverse_scratch.size() +
       impl_->workspace.size()) * sizeof(cufftDoubleComplex);
#else
  return 0;
#endif
}

void CudaFft::forward(const Field<double>& in, Field<std::complex<double>>& out) {
#ifdef ALOUETTE_HAVE_GPU
  if (in.shape3() != real_shape_ || out.shape3() != spectral_shape_) {
    throw std::invalid_argument("CudaFft::forward: field shapes do not match plan");
  }
  using Access = detail::FieldOps;
  Access::check(in);
  Access::check(out);
  const Real::const_type input = Access::view(in, true);
  const auto output = Access::view(out, false);
  const auto& exec = impl_->exec;
  if (impl_->r2c) {
    Kokkos::deep_copy(exec, impl_->real_scratch, input);
    impl_->r2c->forward(impl_->real_scratch.data(), output.data(), impl_->workspace.data());
  } else {
    const auto scratch = impl_->spectral_scratch;
    Kokkos::parallel_for("cuda_fft_embed", Range(exec, 0, in.size()),
                         KOKKOS_LAMBDA(std::size_t i) { scratch(i) = {input(i), 0.0}; });
    impl_->c2c->forward(scratch.data(), output.data(), impl_->workspace.data());
  }
  exec.fence();
  Access::device_written(out);
#else
  (void)in;
  (void)out;
  throw std::logic_error("CudaFft: CUDA capability unavailable");
#endif
}

void CudaFft::inverse(const Field<std::complex<double>>& in, Field<double>& out) {
#ifdef ALOUETTE_HAVE_GPU
  if (in.shape3() != spectral_shape_ || out.shape3() != real_shape_) {
    throw std::invalid_argument("CudaFft::inverse: field shapes do not match plan");
  }
  using Access = detail::FieldOps;
  Access::check(in);
  Access::check(out);
  const Complex::const_type input = Access::view(in, true);
  const auto output = Access::view(out, false);
  const auto& exec = impl_->exec;
  const auto scratch = impl_->spectral_scratch;
  Kokkos::deep_copy(exec, scratch, input);
  if (impl_->r2c) {
    impl_->r2c->backward(scratch.data(), output.data(), impl_->workspace.data(),
                         heffte::scale::full);
  } else {
    const auto inverse = impl_->inverse_scratch;
    impl_->c2c->backward(scratch.data(), inverse.data(), impl_->workspace.data(),
                         heffte::scale::full);
    Kokkos::parallel_for("cuda_fft_extract", Range(exec, 0, out.size()),
                         KOKKOS_LAMBDA(std::size_t i) { output(i) = inverse(i).x; });
  }
  exec.fence();
  Access::device_written(out);
#else
  (void)in;
  (void)out;
  throw std::logic_error("CudaFft: CUDA capability unavailable");
#endif
}

}  // namespace alouette
