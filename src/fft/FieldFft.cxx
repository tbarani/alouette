// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file FieldFft.cxx
 * \brief Single-source periodic FFT backed by heFFTe across Host and Device execution spaces.
 * \author Tommaso Barani
 */
#include "alouette/fft/FieldFft.h"

#include "../core/ExecSpace.h"
#include "../core/FieldAccess.h"
#include "../core/MpiComm.h"
#include "FftwLock.h"
#include "PencilBoxes.h"
#include "alouette/core/Collective.h"

#include <heffte.h>
#include <mpi.h>
#if defined(OMPI_MAJOR_VERSION)
#include <mpi-ext.h>
#endif

#include <algorithm>
#include <complex>
#include <limits>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace alouette {
namespace {

void validate_shape(const std::array<int, 3>& shape) {
  int count = 1;
  for (const auto extent : shape) {
    if (extent <= 0 || count > std::numeric_limits<int>::max() / extent) {
      throw std::invalid_argument("FieldFft: shape must be positive and fit the plan index type");
    }
    count *= extent;
  }
}

bool has_gpu_aware_mpi() {
#if defined(ALOUETTE_GPU_BACKEND_CUDA)
#if defined(MPIX_CUDA_AWARE_SUPPORT) && MPIX_CUDA_AWARE_SUPPORT
  return MPIX_Query_cuda_support() != 0;
#elif defined(MPIX_GPU_SUPPORT_CUDA)
  int supported = 0;
  return MPIX_GPU_query_support(MPIX_GPU_SUPPORT_CUDA, &supported) == MPI_SUCCESS &&
         supported != 0;
#else
  return false;
#endif
#elif defined(ALOUETTE_GPU_BACKEND_HIP)
#if defined(MPIX_ROCM_AWARE_SUPPORT) && MPIX_ROCM_AWARE_SUPPORT
  return MPIX_Query_rocm_support() != 0;
#elif defined(MPIX_GPU_SUPPORT_HIP)
  int supported = 0;
  return MPIX_GPU_query_support(MPIX_GPU_SUPPORT_HIP, &supported) == MPI_SUCCESS &&
         supported != 0;
#else
  return false;
#endif
#elif defined(ALOUETTE_GPU_BACKEND_SYCL)
#if defined(MPIX_ZE_AWARE_SUPPORT) && MPIX_ZE_AWARE_SUPPORT
  return MPIX_Query_ze_support() != 0;
#elif defined(MPIX_GPU_SUPPORT_ZE)
  int supported = 0;
  return MPIX_GPU_query_support(MPIX_GPU_SUPPORT_ZE, &supported) == MPI_SUCCESS &&
         supported != 0;
#else
  return false;
#endif
#else
  return false;
#endif
}

template <class Exec>
struct HeffteTraits;

template <>
struct HeffteTraits<detail::HostExec> {
  using Backend = heffte::backend::fftw;
  using ComplexPtr = std::complex<double>*;
  using ConstComplexPtr = const std::complex<double>*;

  static auto make_options(DeviceTransport) {
    return heffte::default_options<Backend>();
  }

  static void emplace_r2c(std::optional<heffte::fft3d_r2c<Backend>>& plan,
                          const detail::HostExec&, const heffte::box3d<int>& real,
                          const heffte::box3d<int>& spectral, MPI_Comm comm,
                          const heffte::plan_options& opts) {
    std::lock_guard<std::mutex> lock(fft::fftw_planner_mutex());
    plan.emplace(real, spectral, 0, comm, opts);
  }

  static void emplace_c2c(std::optional<heffte::fft3d<Backend>>& plan,
                          const detail::HostExec&, const heffte::box3d<int>& real,
                          const heffte::box3d<int>& spectral, MPI_Comm comm,
                          const heffte::plan_options& opts) {
    std::lock_guard<std::mutex> lock(fft::fftw_planner_mutex());
    plan.emplace(real, spectral, comm, opts);
  }
};

#ifdef ALOUETTE_HAVE_GPU
template <>
struct HeffteTraits<detail::DeviceExec> {
#if defined(ALOUETTE_GPU_BACKEND_CUDA)
  using Backend = heffte::backend::cufft;
#elif defined(ALOUETTE_GPU_BACKEND_HIP)
  using Backend = heffte::backend::rocfft;
#elif defined(ALOUETTE_GPU_BACKEND_SYCL)
  using Backend = heffte::backend::onemkl;
#else
#error "Unsupported GPU backend for heFFTe"
#endif
  using ComplexPtr = std::complex<double>*;
  using ConstComplexPtr = const std::complex<double>*;

  static auto make_options(DeviceTransport transport) {
    auto opts = heffte::default_options<Backend>();
    opts.use_gpu_aware = (transport == DeviceTransport::Aware);
    return opts;
  }

  static void emplace_r2c(std::optional<heffte::fft3d_r2c<Backend>>& plan,
                          const detail::DeviceExec& exec, const heffte::box3d<int>& real,
                          const heffte::box3d<int>& spectral, MPI_Comm comm,
                          const heffte::plan_options& opts) {
#if defined(ALOUETTE_GPU_BACKEND_CUDA)
    plan.emplace(exec.cuda_stream(), real, spectral, 0, comm, opts);
#elif defined(ALOUETTE_GPU_BACKEND_HIP)
    plan.emplace(exec.hip_stream(), real, spectral, 0, comm, opts);
#elif defined(ALOUETTE_GPU_BACKEND_SYCL)
    auto queue = exec.sycl_queue();
    plan.emplace(queue, real, spectral, 0, comm, opts);
#endif
  }

  static void emplace_c2c(std::optional<heffte::fft3d<Backend>>& plan,
                          const detail::DeviceExec& exec, const heffte::box3d<int>& real,
                          const heffte::box3d<int>& spectral, MPI_Comm comm,
                          const heffte::plan_options& opts) {
#if defined(ALOUETTE_GPU_BACKEND_CUDA)
    plan.emplace(exec.cuda_stream(), real, spectral, comm, opts);
#elif defined(ALOUETTE_GPU_BACKEND_HIP)
    plan.emplace(exec.hip_stream(), real, spectral, comm, opts);
#elif defined(ALOUETTE_GPU_BACKEND_SYCL)
    auto queue = exec.sycl_queue();
    plan.emplace(queue, real, spectral, comm, opts);
#endif
  }
};
#endif

template <class Exec>
void embed_real(const Exec& exec, const detail::ConstRealView<Exec>& input,
                const detail::ComplexView<Exec>& scratch, std::size_t count) {
  Kokkos::parallel_for("field_fft_embed", detail::RangePolicy<Exec>(exec, 0, count),
                       KOKKOS_LAMBDA(std::size_t i) {
                         scratch(i) = Kokkos::complex<double>(input(i), 0.0);
                       });
}

template <class Exec>
void extract_real(const Exec& exec, const detail::ConstComplexView<Exec>& inverse,
                  const detail::RealView<Exec>& output, std::size_t count) {
  Kokkos::parallel_for("field_fft_extract", detail::RangePolicy<Exec>(exec, 0, count),
                       KOKKOS_LAMBDA(std::size_t i) { output(i) = inverse(i).real(); });
}

}  // namespace

/// \cond INTERNAL
struct FieldFft::ImplBase {
  virtual ~ImplBase() = default;
  virtual std::size_t workspace_bytes() const noexcept = 0;
  virtual void forward(const Field<double>& in, Field<std::complex<double>>& out,
                       const std::array<int, 3>& real_shape,
                       const std::array<int, 3>& spectral_shape, bool guarded) = 0;
  virtual void inverse(const Field<std::complex<double>>& in, Field<double>& out,
                       const std::array<int, 3>& real_shape,
                       const std::array<int, 3>& spectral_shape, bool guarded) = 0;
};
/// \endcond

namespace {

template <class Exec>
struct FieldFftImpl final : FieldFft::ImplBase {
  using Traits = HeffteTraits<Exec>;
  using Backend = typename Traits::Backend;
  using ComplexPtr = typename Traits::ComplexPtr;

  template <class E = Exec, std::enable_if_t<detail::is_device_exec_v<E>, int> = 0>
  static ComplexPtr as_heffte_complex(Kokkos::complex<double>* ptr) noexcept {
    static_assert(sizeof(Kokkos::complex<double>) == sizeof(std::remove_pointer_t<ComplexPtr>));
    static_assert(alignof(Kokkos::complex<double>) >= alignof(std::remove_pointer_t<ComplexPtr>));
    return reinterpret_cast<ComplexPtr>(ptr);
  }

  FieldFftImpl(FftKind kind, const heffte::box3d<int>& real, const heffte::box3d<int>& spectral,
               void* mpi_comm, MPI_Comm comm, int ranks, DeviceTransport transport)
      : distributed_comm(ranks > 1 ? mpi_comm : nullptr) {
    preflight("FieldFft plan", [&] {
      const auto opts = Traits::make_options(transport);
      if (kind == FftKind::R2C) {
        Traits::emplace_r2c(r2c, exec, real, spectral, comm, opts);
      } else {
        Traits::emplace_c2c(c2c, exec, real, spectral, comm, opts);
      }
    });
    preflight("FieldFft scratch allocation", [&] {
      const std::size_t workspace_count = r2c ? r2c->size_workspace() : c2c->size_workspace();
      if constexpr (!detail::is_device_exec_v<Exec>) {
        if (r2c) {
          real_scratch = detail::RealView<Exec>("field_fft_real_scratch", real.count());
        } else {
          host_inverse_scratch.resize(real.count());
        }
        host_spectral_scratch.resize(spectral.count());
        host_workspace.resize(workspace_count);
      } else {
        if (r2c) {
          real_scratch = detail::RealView<Exec>("field_fft_real_scratch", real.count());
        } else {
          inverse_scratch = detail::ComplexView<Exec>("field_fft_inverse_scratch", real.count());
        }
        spectral_scratch = detail::ComplexView<Exec>("field_fft_spectral_scratch", spectral.count());
        workspace = detail::ComplexView<Exec>("field_fft_workspace", workspace_count);
      }
    });
  }

  ~FieldFftImpl() override {
    if constexpr (!detail::is_device_exec_v<Exec>) {
      std::lock_guard<std::mutex> lock(fft::fftw_planner_mutex());
      r2c.reset();
      c2c.reset();
    } else {
      exec.fence();
    }
  }

  template <class Fn>
  void preflight(const char* action, Fn&& local) const {
    if (distributed_comm) {
      core::collective_guard(distributed_comm, action, std::forward<Fn>(local));
    } else {
      local();
    }
  }

  std::size_t workspace_bytes() const noexcept override {
    if constexpr (!detail::is_device_exec_v<Exec>) {
      return real_scratch.size() * sizeof(double) +
             (host_spectral_scratch.size() + host_inverse_scratch.size() +
              host_workspace.size()) *
                 sizeof(std::complex<double>);
    } else {
      return real_scratch.size() * sizeof(double) +
             (spectral_scratch.size() + inverse_scratch.size() + workspace.size()) *
                 sizeof(Kokkos::complex<double>);
    }
  }

  void forward(const Field<double>& in, Field<std::complex<double>>& out,
               const std::array<int, 3>& real_shape,
               const std::array<int, 3>& spectral_shape, bool guarded) override {
    if constexpr (!detail::is_device_exec_v<Exec>) {
      auto prepare = [&] {
        if (in.shape3() != real_shape || out.shape3() != spectral_shape)
          throw std::invalid_argument("FieldFft::forward: field shapes do not match plan");
        detail::FieldAccess::check<Exec>(in);
        detail::FieldAccess::check<Exec>(out);
        if (r2c) {
          std::copy_n(in.host_data(), in.size(), real_scratch.data());
        } else {
          const double* src = in.host_data();
          const std::size_t n = in.size();
          for (std::size_t i = 0; i < n; ++i) {
            host_spectral_scratch[i] = std::complex<double>(src[i], 0.0);
          }
        }
      };
      if (guarded) preflight("FieldFft forward buffers", prepare);
      else prepare();
      exec.fence();
      if (r2c) {
        r2c->forward(real_scratch.data(), out.host_data(), host_workspace.data());
      } else {
        c2c->forward(host_spectral_scratch.data(), out.host_data(), host_workspace.data());
      }
      detail::FieldAccess::mark_written<Exec>(out);
    } else {
      detail::ComplexView<Exec> output;
      auto prepare = [&] {
        if (in.shape3() != real_shape || out.shape3() != spectral_shape)
          throw std::invalid_argument("FieldFft::forward: field shapes do not match plan");
        detail::FieldAccess::check<Exec>(in);
        detail::FieldAccess::check<Exec>(out);
        const detail::ConstRealView<Exec> input = detail::FieldAccess::view<Exec>(in, true);
        output = detail::FieldAccess::view<Exec>(out, false);
        if (r2c) {
          Kokkos::deep_copy(exec, real_scratch, input);
        } else {
          embed_real(exec, input, spectral_scratch, in.size());
        }
      };
      if (guarded) preflight("FieldFft forward buffers", prepare);
      else prepare();
      if (r2c) {
        r2c->forward(real_scratch.data(), as_heffte_complex(output.data()),
                     as_heffte_complex(workspace.data()));
      } else {
        c2c->forward(as_heffte_complex(spectral_scratch.data()), as_heffte_complex(output.data()),
                     as_heffte_complex(workspace.data()));
      }
      detail::FieldAccess::mark_written<Exec>(out);
    }
  }

  void inverse(const Field<std::complex<double>>& in, Field<double>& out,
               const std::array<int, 3>& real_shape,
               const std::array<int, 3>& spectral_shape, bool guarded) override {
    if constexpr (!detail::is_device_exec_v<Exec>) {
      auto prepare = [&] {
        if (in.shape3() != spectral_shape || out.shape3() != real_shape)
          throw std::invalid_argument("FieldFft::inverse: field shapes do not match plan");
        detail::FieldAccess::check<Exec>(in);
        detail::FieldAccess::check<Exec>(out);
        std::copy_n(in.host_data(), in.size(), host_spectral_scratch.data());
      };
      if (guarded) preflight("FieldFft inverse buffers", prepare);
      else prepare();
      exec.fence();
      if (r2c) {
        r2c->backward(host_spectral_scratch.data(), out.host_data(), host_workspace.data(),
                      heffte::scale::full);
      } else {
        c2c->backward(host_spectral_scratch.data(), host_inverse_scratch.data(),
                      host_workspace.data(), heffte::scale::full);
        double* dst = out.host_data();
        const std::size_t n = out.size();
        for (std::size_t i = 0; i < n; ++i) {
          dst[i] = host_inverse_scratch[i].real();
        }
      }
      detail::FieldAccess::mark_written<Exec>(out);
    } else {
      detail::RealView<Exec> output;
      const auto scratch = spectral_scratch;
      auto prepare = [&] {
        if (in.shape3() != spectral_shape || out.shape3() != real_shape)
          throw std::invalid_argument("FieldFft::inverse: field shapes do not match plan");
        detail::FieldAccess::check<Exec>(in);
        detail::FieldAccess::check<Exec>(out);
        const detail::ConstComplexView<Exec> input = detail::FieldAccess::view<Exec>(in, true);
        output = detail::FieldAccess::view<Exec>(out, false);
        Kokkos::deep_copy(exec, scratch, input);
      };
      if (guarded) preflight("FieldFft inverse buffers", prepare);
      else prepare();
      if (r2c) {
        r2c->backward(as_heffte_complex(scratch.data()), output.data(),
                      as_heffte_complex(workspace.data()), heffte::scale::full);
      } else {
        c2c->backward(as_heffte_complex(scratch.data()),
                      as_heffte_complex(inverse_scratch.data()),
                      as_heffte_complex(workspace.data()), heffte::scale::full);
        extract_real(exec, inverse_scratch, output, out.size());
      }
      detail::FieldAccess::mark_written<Exec>(out);
    }
  }

  Exec exec;
  void* distributed_comm = nullptr;
  std::optional<heffte::fft3d_r2c<Backend>> r2c;
  std::optional<heffte::fft3d<Backend>> c2c;
  detail::RealView<Exec> real_scratch;
  detail::ComplexView<Exec> spectral_scratch, inverse_scratch, workspace;
  std::vector<std::complex<double>> host_spectral_scratch, host_inverse_scratch, host_workspace;
};

}  // namespace

FieldFft::FieldFft(FftKind kind, std::array<int, 3> shape, void* mpi_comm,
                   ExecutionKind execution, DeviceTransport transport)
    : kind_(kind), execution_(execution) {
  if (!Runtime::usable() || mpi_comm == nullptr) {
    throw std::invalid_argument("FieldFft: initialize Runtime and provide a communicator");
  }
  const MPI_Comm comm = core::to_mpi_comm(mpi_comm);
  int ranks = 0;
  MPI_Comm_size(comm, &ranks);
  if (ranks > 1) {
    const std::array local{shape[0], shape[1], shape[2], static_cast<int>(kind),
                           static_cast<int>(execution), static_cast<int>(transport)};
    auto root = local;
    MPI_Bcast(root.data(), static_cast<int>(root.size()), MPI_INT, 0, comm);
    core::collective_guard(mpi_comm, "FieldFft agreement", [&] {
      if (local != root)
        throw std::invalid_argument("ranks disagree on grid, FFT kind, execution or transport");
    });
  }
  std::optional<std::pair<heffte::box3d<int>, heffte::box3d<int>>> boxes;
  auto prepare = [&] {
    validate_shape(shape);
    if (execution != ExecutionKind::Host && execution != ExecutionKind::Device)
      throw std::invalid_argument("FieldFft: unknown execution kind");
    if (transport != DeviceTransport::Staged && transport != DeviceTransport::Aware)
      throw std::invalid_argument("FieldFft: unknown device transport");
    if (execution == ExecutionKind::Host) {
      if (transport != DeviceTransport::Staged)
        throw std::invalid_argument("FieldFft: device transport requires Device execution");
    } else {
      if (!device_execution_compiled())
        throw std::invalid_argument("FieldFft: Device execution requires ALOUETTE_WITH_GPU=ON");
      if (ranks > 1 && !Runtime::device_configured())
        throw std::invalid_argument(
            "FieldFft: distributed device plans require Runtime::configure_device before Runtime::init");
      if (ranks > 1 && transport == DeviceTransport::Aware && !has_gpu_aware_mpi())
        throw std::invalid_argument("GPU-aware MPI unavailable; select staged transport");
    }
    boxes.emplace(detail::pencil_boxes(kind, shape, mpi_comm));
  };
  if (ranks > 1) core::collective_guard(mpi_comm, "FieldFft preflight", prepare);
  else prepare();
  const auto& [real, spectral] = *boxes;
  origin_ = real.low;
  real_shape_ = real.size;
  spectral_shape_ = spectral.size;
  impl_ = detail::dispatch_exec(execution, [&](auto tag) -> std::unique_ptr<ImplBase> {
    using Exec = typename decltype(tag)::type;
    return std::make_unique<FieldFftImpl<Exec>>(kind, real, spectral, mpi_comm, comm, ranks,
                                                transport);
  });
}

FieldFft::~FieldFft() = default;
FieldFft::FieldFft(FieldFft&&) noexcept = default;
FieldFft& FieldFft::operator=(FieldFft&&) noexcept = default;

std::size_t FieldFft::workspace_bytes() const noexcept {
  return impl_ ? impl_->workspace_bytes() : 0;
}

void FieldFft::forward(const Field<double>& in, Field<std::complex<double>>& out) {
  if (!impl_) throw std::logic_error("FieldFft: moved-from object");
  impl_->forward(in, out, real_shape_, spectral_shape_, true);
}

void FieldFft::inverse(const Field<std::complex<double>>& in, Field<double>& out) {
  if (!impl_) throw std::logic_error("FieldFft: moved-from object");
  impl_->inverse(in, out, real_shape_, spectral_shape_, true);
}

void FieldFft::forward_unchecked(const Field<double>& in, Field<std::complex<double>>& out) {
  if (!impl_) throw std::logic_error("FieldFft: moved-from object");
  impl_->forward(in, out, real_shape_, spectral_shape_, false);
}

void FieldFft::inverse_unchecked(const Field<std::complex<double>>& in, Field<double>& out) {
  if (!impl_) throw std::logic_error("FieldFft: moved-from object");
  impl_->inverse(in, out, real_shape_, spectral_shape_, false);
}

}  // namespace alouette
