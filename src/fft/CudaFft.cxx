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
#include "../core/MpiComm.h"
#include "PencilBoxes.h"
#include "alouette/core/Collective.h"
#include <heffte.h>
#include <mpi.h>
#if defined(OMPI_MAJOR_VERSION)
#include <mpi-ext.h>
#endif

#include <limits>
#include <optional>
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

bool has_cuda_mpi() {
#if defined(MPIX_CUDA_AWARE_SUPPORT) && MPIX_CUDA_AWARE_SUPPORT
  return MPIX_Query_cuda_support() != 0;
#else
  return false;
#endif
}

void embed_real(const Kokkos::Cuda& exec, const Real::const_type& input,
                const Complex& scratch, std::size_t count) {
  Kokkos::parallel_for("cuda_fft_embed", Range(exec, 0, count),
                       KOKKOS_LAMBDA(std::size_t i) { scratch(i) = {input(i), 0.0}; });
}

void extract_real(const Kokkos::Cuda& exec, const Complex::const_type& inverse,
                  const Real& output, std::size_t count) {
  Kokkos::parallel_for("cuda_fft_extract", Range(exec, 0, count),
                       KOKKOS_LAMBDA(std::size_t i) { output(i) = inverse(i).x; });
}
}  // namespace

struct CudaFft::Impl {
  void plan(FftKind kind, const heffte::box3d<int>& real, const heffte::box3d<int>& spectral,
            MPI_Comm comm, CudaTransport transport) {
    auto opts = heffte::default_options<Backend>();
    opts.use_gpu_aware = transport == CudaTransport::Aware;
    if (kind == FftKind::R2C) {
      r2c.emplace(exec.cuda_stream(), real, spectral, 0, comm, opts);
    } else {
      c2c.emplace(exec.cuda_stream(), real, spectral, comm, opts);
    }
  }

  void allocate(const heffte::box3d<int>& real, const heffte::box3d<int>& spectral) {
    if (r2c) {
      real_scratch = Real("cuda_fft_real_scratch", real.count());
    } else {
      inverse_scratch = Complex("cuda_fft_inverse_scratch", real.count());
    }
    spectral_scratch = Complex("cuda_fft_spectral_scratch", spectral.count());
    workspace = Complex("cuda_fft_workspace", r2c ? r2c->size_workspace() : c2c->size_workspace());
  }

  template<class Fn>
  void preflight(const char* action, Fn&& local) const {
    if (distributed_comm) core::collective_guard(distributed_comm, action, std::forward<Fn>(local));
    else local();
  }

  void run_forward(const Field<double>& in, Field<std::complex<double>>& out,
                   const std::array<int, 3>& real_shape,
                   const std::array<int, 3>& spectral_shape, bool guarded) {
    using Access = detail::FieldOps;
    decltype(Access::view(out, false)) output;
    auto prepare = [&] {
      if (in.shape3() != real_shape || out.shape3() != spectral_shape)
        throw std::invalid_argument("CudaFft::forward: field shapes do not match plan");
      Access::check(in);
      Access::check(out);
      const Real::const_type input = Access::view(in, true);
      output = Access::view(out, false);
      if (r2c) Kokkos::deep_copy(exec, real_scratch, input);
      else embed_real(exec, input, spectral_scratch, in.size());
    };
    if (guarded) preflight("CUDA FFT forward buffers", prepare);
    else prepare();
    if (r2c) {
      r2c->forward(real_scratch.data(), output.data(), workspace.data());
    } else {
      c2c->forward(spectral_scratch.data(), output.data(), workspace.data());
    }
    Access::device_written(out);
  }

  void run_inverse(const Field<std::complex<double>>& in, Field<double>& out,
                   const std::array<int, 3>& real_shape,
                   const std::array<int, 3>& spectral_shape, bool guarded) {
    using Access = detail::FieldOps;
    decltype(Access::view(out, false)) output;
    const auto scratch = spectral_scratch;
    auto prepare = [&] {
      if (in.shape3() != spectral_shape || out.shape3() != real_shape)
        throw std::invalid_argument("CudaFft::inverse: field shapes do not match plan");
      Access::check(in);
      Access::check(out);
      const Complex::const_type input = Access::view(in, true);
      output = Access::view(out, false);
      Kokkos::deep_copy(exec, scratch, input);
    };
    if (guarded) preflight("CUDA FFT inverse buffers", prepare);
    else prepare();
    if (r2c) {
      r2c->backward(scratch.data(), output.data(), workspace.data(),
                    heffte::scale::full);
    } else {
      const auto inverse = inverse_scratch;
      c2c->backward(scratch.data(), inverse.data(), workspace.data(),
                    heffte::scale::full);
      extract_real(exec, inverse, output, out.size());
    }
    Access::device_written(out);
  }

  Kokkos::Cuda exec;
  void* distributed_comm = nullptr;
  std::optional<heffte::fft3d_r2c<Backend>> r2c;
  std::optional<heffte::fft3d<Backend>> c2c;
  Real real_scratch;
  Complex spectral_scratch, inverse_scratch, workspace;
};
#else
struct CudaFft::Impl {};
#endif

CudaFft::CudaFft(FftKind kind, std::array<int, 3> shape, void* mpi_comm,
                 CudaTransport transport) {
#ifdef ALOUETTE_HAVE_GPU
  if (!Runtime::usable() || mpi_comm == nullptr) {
    throw std::invalid_argument("CudaFft: initialize Runtime and provide a communicator");
  }
  // Opaque communicator boundary keeps mpi.h out of the public FFT API.
  const MPI_Comm comm = core::to_mpi_comm(mpi_comm);
  int ranks = 0;
  MPI_Comm_size(comm, &ranks);
  if (ranks > 1) {
    const std::array local{shape[0], shape[1], shape[2], static_cast<int>(kind),
                           static_cast<int>(transport)};
    auto root = local;
    MPI_Bcast(root.data(), static_cast<int>(root.size()), MPI_INT, 0, comm);
    core::collective_guard(mpi_comm, "CUDA FFT agreement", [&] {
      if (local != root) throw std::invalid_argument("ranks disagree on grid, FFT kind or transport");
    });
  }
  std::optional<std::pair<heffte::box3d<int>, heffte::box3d<int>>> boxes;
  auto prepare = [&] {
    validate_shape(shape);
    if (ranks > 1 && !Runtime::cuda_configured())
      throw std::invalid_argument("CudaFft: distributed plans require Runtime::configure_cuda before Runtime::init");
    if (transport != CudaTransport::Staged && transport != CudaTransport::Aware)
      throw std::invalid_argument("CudaFft: unknown CUDA transport");
    if (ranks > 1 && transport == CudaTransport::Aware && !has_cuda_mpi())
      throw std::invalid_argument("CUDA-aware MPI unavailable; select staged transport");
    boxes.emplace(detail::pencil_boxes(kind, shape, mpi_comm));
    impl_ = std::make_unique<Impl>();
    if (ranks > 1) impl_->distributed_comm = mpi_comm;
  };
  if (ranks > 1) core::collective_guard(mpi_comm, "CUDA FFT preflight", prepare);
  else prepare();
  const auto& [real, spectral] = *boxes;
  origin_ = real.low;
  real_shape_ = real.size;
  spectral_shape_ = spectral.size;
  impl_->preflight("CUDA FFT plan", [&] { impl_->plan(kind, real, spectral, comm, transport); });
  impl_->preflight("CUDA FFT scratch allocation", [&] { impl_->allocate(real, spectral); });
#else
  (void)kind;
  (void)shape;
  (void)mpi_comm;
  (void)transport;
  throw std::invalid_argument("CudaFft: requires ALOUETTE_WITH_GPU=ON");
#endif
}

CudaFft::~CudaFft() = default;
CudaFft::CudaFft(CudaFft&&) noexcept = default;

std::size_t CudaFft::workspace_bytes() const noexcept {
#ifdef ALOUETTE_HAVE_GPU
  if (!impl_) return 0;
  return impl_->real_scratch.size() * sizeof(double) +
      (impl_->spectral_scratch.size() + impl_->inverse_scratch.size() +
       impl_->workspace.size()) * sizeof(cufftDoubleComplex);
#else
  return 0;
#endif
}

void CudaFft::forward(const Field<double>& in, Field<std::complex<double>>& out) {
#ifdef ALOUETTE_HAVE_GPU
  if (!impl_) throw std::logic_error("CudaFft: moved-from object");
  impl_->run_forward(in, out, real_shape_, spectral_shape_, true);
#else
  (void)in;
  (void)out;
  throw std::logic_error("CudaFft: CUDA capability unavailable");
#endif
}

void CudaFft::inverse(const Field<std::complex<double>>& in, Field<double>& out) {
#ifdef ALOUETTE_HAVE_GPU
  if (!impl_) throw std::logic_error("CudaFft: moved-from object");
  impl_->run_inverse(in, out, real_shape_, spectral_shape_, true);
#else
  (void)in;
  (void)out;
  throw std::logic_error("CudaFft: CUDA capability unavailable");
#endif
}

void CudaFft::forward_unchecked(const Field<double>& in, Field<std::complex<double>>& out) {
#ifdef ALOUETTE_HAVE_GPU
  if (!impl_) throw std::logic_error("CudaFft: moved-from object");
  impl_->run_forward(in, out, real_shape_, spectral_shape_, false);
#else
  (void)in;
  (void)out;
  throw std::logic_error("CudaFft: CUDA capability unavailable");
#endif
}

void CudaFft::inverse_unchecked(const Field<std::complex<double>>& in, Field<double>& out) {
#ifdef ALOUETTE_HAVE_GPU
  if (!impl_) throw std::logic_error("CudaFft: moved-from object");
  impl_->run_inverse(in, out, real_shape_, spectral_shape_, false);
#else
  (void)in;
  (void)out;
  throw std::logic_error("CudaFft: CUDA capability unavailable");
#endif
}

}  // namespace alouette
