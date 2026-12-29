// SPDX-License-Identifier: BSD-3-Clause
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
#include "FieldFftHostPlan.h"
#include "PencilBoxes.h"
#include "alouette/core/Collective.h"

#include <heffte.h>
#include <mpi.h>
#if defined(OMPI_MAJOR_VERSION)
#include <mpi-ext.h>
#endif
#if defined(ALOUETTE_HAVE_GPU) && defined(ALOUETTE_GPU_BACKEND_CUDA)
#include <cufft.h>
#endif

#include <algorithm>
#include <complex>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace alouette {
namespace {

void validateShape(const std::array<int, 3>& shape) {
  int count = 1;
  for (const auto extent : shape) {
    if (extent <= 0 || count > std::numeric_limits<int>::max() / extent) {
      throw std::invalid_argument("FieldFft: shape must be positive and fit the plan index type");
    }
    count *= extent;
  }
}

bool hasGpuAwareMpi() {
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

  static auto makeOptions(DeviceTransport transport) {
    auto opts = heffte::default_options<Backend>();
    opts.use_gpu_aware = (transport == DeviceTransport::Aware);
    return opts;
  }

  static void emplaceR2c(std::optional<heffte::fft3d_r2c<Backend>>& plan,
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

  static void emplaceC2c(std::optional<heffte::fft3d<Backend>>& plan,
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
void embedReal(const Exec& exec, const detail::ConstRealView<Exec>& input,
                const detail::ComplexView<Exec>& scratch, std::size_t count) {
  Kokkos::parallel_for("field_fft_embed", detail::RangePolicy<Exec>(exec, 0, count),
                       KOKKOS_LAMBDA(std::size_t i) {
                         scratch(i) = Kokkos::complex<double>(input(i), 0.0);
                       });
}

template <class Exec>
void extractReal(const Exec& exec, const detail::ConstComplexView<Exec>& inverse,
                  const detail::RealView<Exec>& output, std::size_t count) {
  Kokkos::parallel_for("field_fft_extract", detail::RangePolicy<Exec>(exec, 0, count),
                       KOKKOS_LAMBDA(std::size_t i) { output(i) = inverse(i).real(); });
}

#if defined(ALOUETTE_HAVE_GPU) && defined(ALOUETTE_GPU_BACKEND_CUDA)
void cufftCheck(cufftResult code, const char* operation) {
  if (code != CUFFT_SUCCESS) {
    throw std::runtime_error(std::string("FieldFft: ") + operation +
                             " failed with cuFFT error " +
                             std::to_string(static_cast<int>(code)));
  }
}

template <class Exec, std::size_t MaxB>
void packRealBatch(const Exec& exec,
                   const Kokkos::Array<const double*, MaxB>& src,
                   const detail::RealView<Exec>& dst,
                   int b, std::size_t n_real) {
  if (n_real == 0 || b <= 0) return;
  Kokkos::parallel_for(
      "field_fft_pack_real_batch",
      detail::RangePolicy<Exec>(exec, 0, n_real),
      KOKKOS_LAMBDA(std::size_t idx) {
        for (int c = 0; c < b; ++c) {
          dst(static_cast<std::size_t>(c) * n_real + idx) = src[c][idx];
        }
      });
}

template <class Exec, std::size_t MaxB>
void unpackComplexBatch(const Exec& exec,
                        const detail::ConstComplexView<Exec>& src,
                        const Kokkos::Array<Kokkos::complex<double>*, MaxB>& dst,
                        int b, std::size_t n_spec) {
  if (n_spec == 0 || b <= 0) return;
  Kokkos::parallel_for(
      "field_fft_unpack_complex_batch",
      detail::RangePolicy<Exec>(exec, 0, n_spec),
      KOKKOS_LAMBDA(std::size_t idx) {
        for (int c = 0; c < b; ++c) {
          dst[c][idx] = src(static_cast<std::size_t>(c) * n_spec + idx);
        }
      });
}

template <class Exec, std::size_t MaxB>
void packComplexBatch(const Exec& exec,
                      const Kokkos::Array<const Kokkos::complex<double>*, MaxB>& src,
                      const detail::ComplexView<Exec>& dst,
                      int b, std::size_t n_spec) {
  if (n_spec == 0 || b <= 0) return;
  Kokkos::parallel_for(
      "field_fft_pack_complex_batch",
      detail::RangePolicy<Exec>(exec, 0, n_spec),
      KOKKOS_LAMBDA(std::size_t idx) {
        for (int c = 0; c < b; ++c) {
          dst(static_cast<std::size_t>(c) * n_spec + idx) = src[c][idx];
        }
      });
}

template <class Exec, std::size_t MaxB>
void unpackRealScaledBatch(const Exec& exec,
                           const detail::ConstRealView<Exec>& src,
                           const Kokkos::Array<double*, MaxB>& dst,
                           int b, std::size_t n_real, double inv_n) {
  if (n_real == 0 || b <= 0) return;
  Kokkos::parallel_for(
      "field_fft_unpack_real_scaled_batch",
      detail::RangePolicy<Exec>(exec, 0, n_real),
      KOKKOS_LAMBDA(std::size_t idx) {
        for (int c = 0; c < b; ++c) {
          dst[c][idx] = src(static_cast<std::size_t>(c) * n_real + idx) * inv_n;
        }
      });
}
#endif

}  // namespace

/// \cond INTERNAL
struct FieldFft::ImplBase {
  virtual ~ImplBase() = default;
  virtual std::size_t workspaceBytes() const noexcept = 0;
  virtual void forward(const Field<double>& in, Field<std::complex<double>>& out,
                       const std::array<int, 3>& real_shape,
                       const std::array<int, 3>& spectral_shape, bool guarded) = 0;
  virtual void inverse(const Field<std::complex<double>>& in, Field<double>& out,
                       const std::array<int, 3>& real_shape,
                       const std::array<int, 3>& spectral_shape, bool guarded) = 0;
  virtual void forwardBatch(std::span<const Field<double>* const> ins,
                            std::span<Field<std::complex<double>>* const> outs,
                            const std::array<int, 3>& real_shape,
                            const std::array<int, 3>& spectral_shape) {
    for (std::size_t i = 0; i < ins.size(); ++i) {
      forward(*ins[i], *outs[i], real_shape, spectral_shape, false);
    }
  }
  virtual void inverseBatch(std::span<const Field<std::complex<double>>* const> ins,
                            std::span<Field<double>* const> outs,
                            const std::array<int, 3>& real_shape,
                            const std::array<int, 3>& spectral_shape) {
    for (std::size_t i = 0; i < ins.size(); ++i) {
      inverse(*ins[i], *outs[i], real_shape, spectral_shape, false);
    }
  }
};
/// \endcond

namespace {

struct HostFieldFftImpl final : FieldFft::ImplBase {
  using Exec = detail::HostExec;

  HostFieldFftImpl(FftKind kind, const heffte::box3d<int>& real,
                   const heffte::box3d<int>& spectral, void* mpi_comm,
                   int ranks, int global_nz)
      : distributed_comm(ranks > 1 ? mpi_comm : nullptr) {
    preflight("FieldFft plan", [&] {
      plan.emplace(kind, real.low, real.high, spectral.low, spectral.high,
                   mpi_comm, global_nz);
    });
    preflight("FieldFft scratch allocation", [&] {
      const std::size_t workspace_count = plan->workspaceCount();
      if (plan->isR2c()) {
        if (!plan->isDirectPocketfft()) {
          real_scratch = detail::RealView<Exec>("field_fft_real_scratch", real.count());
        }
      } else {
        host_inverse_scratch.resize(real.count());
      }
      if (!(plan->isDirectPocketfft() && plan->isR2c() &&
            real.size[1] == 1 && real.size[2] == 1)) {
        host_spectral_scratch.resize(spectral.count());
      }
      host_workspace.resize(workspace_count);
    });
  }

  ~HostFieldFftImpl() override {
    plan.reset();
  }

  template <class Fn>
  void preflight(const char* action, Fn&& local) const {
    if (distributed_comm) {
      core::collectiveGuard(distributed_comm, action, std::forward<Fn>(local));
    } else {
      local();
    }
  }

  std::size_t workspaceBytes() const noexcept override {
    return real_scratch.size() * sizeof(double) +
           (host_spectral_scratch.size() + host_inverse_scratch.size() +
            host_workspace.size()) *
               sizeof(std::complex<double>);
  }

  void forward(const Field<double>& in, Field<std::complex<double>>& out,
               const std::array<int, 3>& real_shape,
               const std::array<int, 3>& spectral_shape, bool guarded) override {
    const double* input_real = nullptr;
    std::complex<double>* output = nullptr;
    const bool direct = plan->isDirectPocketfft();
    auto prepare = [&] {
      if (in.shape3() != real_shape || out.shape3() != spectral_shape) {
        throw std::invalid_argument("FieldFft::forward: field shapes do not match plan");
      }
      detail::FieldAccess::check<Exec>(in);
      detail::FieldAccess::check<Exec>(out);
      output = out.hostData();
      if (plan->isR2c()) {
        if (direct) {
          input_real = in.hostData();
        } else {
          std::copy_n(in.hostData(), in.size(), real_scratch.data());
        }
      } else {
        const double* src = in.hostData();
        const std::size_t n = in.size();
        for (std::size_t i = 0; i < n; ++i) {
          host_spectral_scratch[i] = std::complex<double>(src[i], 0.0);
        }
      }
    };
    if (guarded) {
      preflight("FieldFft forward buffers", prepare);
    } else {
      prepare();
    }
    if (plan->isR2c()) {
      if (direct) {
        plan->forwardR2cDirect(input_real, output);
      } else {
        plan->forwardR2c(real_scratch.data(), output, host_workspace.data());
      }
    } else {
      plan->forwardC2c(host_spectral_scratch.data(), output, host_workspace.data());
    }
    detail::FieldAccess::markWritten<Exec>(out);
  }

  void inverse(const Field<std::complex<double>>& in, Field<double>& out,
               const std::array<int, 3>& real_shape,
               const std::array<int, 3>& spectral_shape, bool guarded) override {
    const std::complex<double>* input_spec = nullptr;
    double* output = nullptr;
    const bool direct = plan->isDirectPocketfft();
    auto prepare = [&] {
      if (in.shape3() != spectral_shape || out.shape3() != real_shape) {
        throw std::invalid_argument("FieldFft::inverse: field shapes do not match plan");
      }
      detail::FieldAccess::check<Exec>(in);
      detail::FieldAccess::check<Exec>(out);
      output = out.hostData();
      if (direct) {
        input_spec = in.hostData();
      } else {
        std::copy_n(in.hostData(), in.size(), host_spectral_scratch.data());
      }
    };
    if (guarded) {
      preflight("FieldFft inverse buffers", prepare);
    } else {
      prepare();
    }
    if (plan->isR2c()) {
      if (direct) {
        plan->backwardR2cDirect(input_spec, output, host_spectral_scratch.data());
      } else {
        plan->backwardR2c(host_spectral_scratch.data(), output, host_workspace.data());
      }
    } else {
      if (direct) {
        plan->backwardC2cDirect(input_spec, host_inverse_scratch.data());
      } else {
        plan->backwardC2c(host_spectral_scratch.data(), host_inverse_scratch.data(),
                          host_workspace.data());
      }
      double* dst = output;
      const std::size_t n = out.size();
      for (std::size_t i = 0; i < n; ++i) {
        dst[i] = host_inverse_scratch[i].real();
      }
    }
    detail::FieldAccess::markWritten<Exec>(out);
  }

  Exec exec;
  void* distributed_comm = nullptr;
  std::optional<detail::HostHefftePlan> plan;
  detail::RealView<Exec> real_scratch;
  std::vector<std::complex<double>> host_spectral_scratch, host_inverse_scratch, host_workspace;
};

#ifdef ALOUETTE_HAVE_GPU
struct DeviceFieldFftImpl final : FieldFft::ImplBase {
  using Exec = detail::DeviceExec;
  using Traits = HeffteTraits<Exec>;
  using Backend = typename Traits::Backend;
  using ComplexPtr = typename Traits::ComplexPtr;

  static ComplexPtr asHeffteComplex(Kokkos::complex<double>* ptr) noexcept {
    static_assert(sizeof(Kokkos::complex<double>) == sizeof(std::remove_pointer_t<ComplexPtr>));
    static_assert(alignof(Kokkos::complex<double>) >= alignof(std::remove_pointer_t<ComplexPtr>));
    return reinterpret_cast<ComplexPtr>(ptr);
  }

  DeviceFieldFftImpl(FftKind kind, const heffte::box3d<int>& real,
                     const heffte::box3d<int>& spectral, void* mpi_comm,
                     MPI_Comm comm, int ranks, DeviceTransport transport)
      : distributed_comm(ranks > 1 ? mpi_comm : nullptr),
        real_dims(real.size),
        is_r2c(kind == FftKind::R2C),
        is_single_rank(ranks == 1) {
    preflight("FieldFft plan", [&] {
      const auto opts = Traits::makeOptions(transport);
      if (kind == FftKind::R2C) {
        Traits::emplaceR2c(r2c, exec, real, spectral, comm, opts);
      } else {
        Traits::emplaceC2c(c2c, exec, real, spectral, comm, opts);
      }
    });
    preflight("FieldFft scratch allocation", [&] {
      const std::size_t workspace_count = r2c ? r2c->size_workspace() : c2c->size_workspace();
      if (r2c) {
        real_scratch = detail::RealView<Exec>("field_fft_real_scratch", real.count());
      } else {
        inverse_scratch = detail::ComplexView<Exec>("field_fft_inverse_scratch", real.count());
      }
      spectral_scratch = detail::ComplexView<Exec>("field_fft_spectral_scratch", spectral.count());
      workspace = detail::ComplexView<Exec>("field_fft_workspace", workspace_count);
    });
  }

  ~DeviceFieldFftImpl() override {
    exec.fence();
#if defined(ALOUETTE_GPU_BACKEND_CUDA)
    batch_plan_.destroy();
#endif
  }

  template <class Fn>
  void preflight(const char* action, Fn&& local) const {
    if (distributed_comm) {
      core::collectiveGuard(distributed_comm, action, std::forward<Fn>(local));
    } else {
      local();
    }
  }

  std::size_t workspaceBytes() const noexcept override {
    std::size_t batch_bytes = 0;
#if defined(ALOUETTE_GPU_BACKEND_CUDA)
    batch_bytes = batch_plan_.real_buf.size() * sizeof(double) +
                  batch_plan_.spec_buf.size() * sizeof(Kokkos::complex<double>) +
                  batch_plan_.work.size();
#endif
    return real_scratch.size() * sizeof(double) +
           (spectral_scratch.size() + inverse_scratch.size() + workspace.size()) *
               sizeof(Kokkos::complex<double>) +
           batch_bytes;
  }

  void forward(const Field<double>& in, Field<std::complex<double>>& out,
               const std::array<int, 3>& real_shape,
               const std::array<int, 3>& spectral_shape, bool guarded) override {
    detail::ComplexView<Exec> output;
    auto prepare = [&] {
      if (in.shape3() != real_shape || out.shape3() != spectral_shape) {
        throw std::invalid_argument("FieldFft::forward: field shapes do not match plan");
      }
      detail::FieldAccess::check<Exec>(in);
      detail::FieldAccess::check<Exec>(out);
      const detail::ConstRealView<Exec> input = detail::FieldAccess::view<Exec>(in, true);
      output = detail::FieldAccess::view<Exec>(out, false);
      if (r2c) {
        // heFFTe 2.4.1 r2c forward can clobber a live real input when no
        // reshape intervenes (1D line grids, np == 1); always stage the
        // input (src/fft/AGENTS.md). Pinned by gpu.fft_field_contract.
        Kokkos::deep_copy(exec, real_scratch, input);
      } else {
        embedReal(exec, input, spectral_scratch, in.size());
      }
    };
    if (guarded) {
      preflight("FieldFft forward buffers", prepare);
    } else {
      prepare();
    }
    if (r2c) {
      r2c->forward(real_scratch.data(), asHeffteComplex(output.data()),
                   asHeffteComplex(workspace.data()));
    } else {
      c2c->forward(asHeffteComplex(spectral_scratch.data()), asHeffteComplex(output.data()),
                   asHeffteComplex(workspace.data()));
    }
    detail::FieldAccess::markWritten<Exec>(out);
  }

  void inverse(const Field<std::complex<double>>& in, Field<double>& out,
               const std::array<int, 3>& real_shape,
               const std::array<int, 3>& spectral_shape, bool guarded) override {
    detail::RealView<Exec> output;
    const auto scratch = spectral_scratch;
    auto prepare = [&] {
      if (in.shape3() != spectral_shape || out.shape3() != real_shape) {
        throw std::invalid_argument("FieldFft::inverse: field shapes do not match plan");
      }
      detail::FieldAccess::check<Exec>(in);
      detail::FieldAccess::check<Exec>(out);
      const detail::ConstComplexView<Exec> input = detail::FieldAccess::view<Exec>(in, true);
      output = detail::FieldAccess::view<Exec>(out, false);
      Kokkos::deep_copy(exec, scratch, input);
    };
    if (guarded) {
      preflight("FieldFft inverse buffers", prepare);
    } else {
      prepare();
    }
    if (r2c) {
      r2c->backward(asHeffteComplex(scratch.data()), output.data(),
                    asHeffteComplex(workspace.data()), heffte::scale::full);
    } else {
      c2c->backward(asHeffteComplex(scratch.data()),
                    asHeffteComplex(inverse_scratch.data()),
                    asHeffteComplex(workspace.data()), heffte::scale::full);
      extractReal(exec, inverse_scratch, output, out.size());
    }
    detail::FieldAccess::markWritten<Exec>(out);
  }

#if defined(ALOUETTE_GPU_BACKEND_CUDA)
  static constexpr int kMaxBatch = 8;

  struct BatchPlan {
    int batch{0};
    std::size_t n_real{0};
    std::size_t n_spec{0};
    cufftHandle fwd{};
    cufftHandle bwd{};
    bool has_fwd{false};
    bool has_bwd{false};
    detail::RealView<Exec> real_buf;
    detail::ComplexView<Exec> spec_buf;
    Kokkos::View<unsigned char*, detail::DeviceMem> work;

    void destroy() noexcept {
      if (has_bwd) {
        cufftDestroy(bwd);
        has_bwd = false;
      }
      if (has_fwd) {
        cufftDestroy(fwd);
        has_fwd = false;
      }
      batch = 0;
      n_real = 0;
      n_spec = 0;
      real_buf = {};
      spec_buf = {};
      work = {};
    }
  };

  bool canBatch(std::size_t count) const noexcept {
    if (!is_single_rank || !is_r2c || count <= 1) {
      return false;
    }
    const std::size_t nx = static_cast<std::size_t>(real_dims[0]);
    const std::size_t ny = static_cast<std::size_t>(real_dims[1]);
    const std::size_t nz = static_cast<std::size_t>(real_dims[2]);
    const std::size_t nx_half = nx / 2 + 1;
    const std::size_t max_int = static_cast<std::size_t>(std::numeric_limits<int>::max());
    return nx > 0 && ny > 0 && nz > 0 &&
           nx * ny <= max_int / nz &&
           nx_half * ny <= max_int / nz;
  }

  void ensureBatchPlan(int target_batch) {
    if (batch_plan_.batch == target_batch) {
      return;
    }
    exec.fence();
    batch_plan_.destroy();
    const int nx = real_dims[0];
    const int ny = real_dims[1];
    const int nz = real_dims[2];
    const int nx_half = nx / 2 + 1;
    int rank = 1;
    int n[3]{};
    int inembed[3]{};
    int onembed[3]{};
    if (nz > 1) {
      rank = 3;
      n[0] = nz; n[1] = ny; n[2] = nx;
      inembed[0] = nz; inembed[1] = ny; inembed[2] = nx;
      onembed[0] = nz; onembed[1] = ny; onembed[2] = nx_half;
    } else if (ny > 1) {
      rank = 2;
      n[0] = ny; n[1] = nx;
      inembed[0] = ny; inembed[1] = nx;
      onembed[0] = ny; onembed[1] = nx_half;
    } else {
      rank = 1;
      n[0] = nx;
      inembed[0] = nx;
      onembed[0] = nx_half;
    }
    const std::size_t n_real =
        static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny) *
        static_cast<std::size_t>(nz);
    const std::size_t n_spec =
        static_cast<std::size_t>(nx_half) * static_cast<std::size_t>(ny) *
        static_cast<std::size_t>(nz);
    const int idist = static_cast<int>(n_real);
    const int odist = static_cast<int>(n_spec);
    try {
      cufftCheck(cufftCreate(&batch_plan_.fwd), "cufftCreate(batch fwd)");
      batch_plan_.has_fwd = true;
      cufftCheck(cufftCreate(&batch_plan_.bwd), "cufftCreate(batch bwd)");
      batch_plan_.has_bwd = true;
      for (cufftHandle plan : {batch_plan_.fwd, batch_plan_.bwd}) {
        cufftCheck(cufftSetAutoAllocation(plan, 0), "cufftSetAutoAllocation(batch)");
        cufftCheck(cufftSetStream(plan, exec.cuda_stream()), "cufftSetStream(batch)");
      }
      std::size_t fbytes = 0;
      std::size_t bbytes = 0;
      cufftCheck(cufftMakePlanMany(batch_plan_.fwd, rank, n, inembed, 1, idist,
                                   onembed, 1, odist, CUFFT_D2Z, target_batch,
                                   &fbytes),
                 "cufftMakePlanMany(D2Z)");
      cufftCheck(cufftMakePlanMany(batch_plan_.bwd, rank, n, onembed, 1, odist,
                                   inembed, 1, idist, CUFFT_Z2D, target_batch,
                                   &bbytes),
                 "cufftMakePlanMany(Z2D)");
      const std::size_t work_bytes = std::max(fbytes, bbytes);
      batch_plan_.work = Kokkos::View<unsigned char*, detail::DeviceMem>(
          "field_fft_batch_work", work_bytes);
      batch_plan_.real_buf = detail::RealView<Exec>(
          "field_fft_batch_real", static_cast<std::size_t>(target_batch) * n_real);
      batch_plan_.spec_buf = detail::ComplexView<Exec>(
          "field_fft_batch_spec", static_cast<std::size_t>(target_batch) * n_spec);
      if (work_bytes > 0) {
        cufftCheck(cufftSetWorkArea(batch_plan_.fwd, batch_plan_.work.data()),
                   "cufftSetWorkArea(batch D2Z)");
        cufftCheck(cufftSetWorkArea(batch_plan_.bwd, batch_plan_.work.data()),
                   "cufftSetWorkArea(batch Z2D)");
      }
      batch_plan_.batch = target_batch;
      batch_plan_.n_real = n_real;
      batch_plan_.n_spec = n_spec;
    } catch (...) {
      batch_plan_.destroy();
      throw;
    }
  }

  void forwardBatch(std::span<const Field<double>* const> ins,
                    std::span<Field<std::complex<double>>* const> outs,
                    const std::array<int, 3>& real_shape,
                    const std::array<int, 3>& spectral_shape) override {
    const std::size_t count = ins.size();
    if (!canBatch(count)) {
      ImplBase::forwardBatch(ins, outs, real_shape, spectral_shape);
      return;
    }
    static_assert(sizeof(Kokkos::complex<double>) == sizeof(cufftDoubleComplex));
    static_assert(alignof(Kokkos::complex<double>) >= alignof(cufftDoubleComplex));
    const int active_batch = static_cast<int>(std::min<std::size_t>(count, kMaxBatch));
    ensureBatchPlan(active_batch);
    std::size_t pos = 0;
    while (pos + static_cast<std::size_t>(active_batch) <= count) {
      Kokkos::Array<const double*, kMaxBatch> src_ptrs{};
      Kokkos::Array<Kokkos::complex<double>*, kMaxBatch> dst_ptrs{};
      for (int c = 0; c < active_batch; ++c) {
        const Field<double>& in_f = *ins[pos + static_cast<std::size_t>(c)];
        Field<std::complex<double>>& out_f = *outs[pos + static_cast<std::size_t>(c)];
        if (in_f.shape3() != real_shape || out_f.shape3() != spectral_shape) {
          throw std::invalid_argument("FieldFft::forwardBatch: field shapes do not match plan");
        }
        detail::FieldAccess::check<Exec>(in_f);
        detail::FieldAccess::check<Exec>(out_f);
        src_ptrs[c] = detail::FieldAccess::view<Exec>(in_f, true).data();
        dst_ptrs[c] = detail::FieldAccess::view<Exec>(out_f, false).data();
      }
      packRealBatch(exec, src_ptrs, batch_plan_.real_buf, active_batch,
                    batch_plan_.n_real);
      cufftCheck(cufftExecD2Z(batch_plan_.fwd, batch_plan_.real_buf.data(),
                              reinterpret_cast<cufftDoubleComplex*>(
                                  batch_plan_.spec_buf.data())),
                 "cufftExecD2Z(batch)");
      unpackComplexBatch(exec, batch_plan_.spec_buf, dst_ptrs, active_batch,
                         batch_plan_.n_spec);
      for (int c = 0; c < active_batch; ++c) {
        detail::FieldAccess::markWritten<Exec>(*outs[pos + static_cast<std::size_t>(c)]);
      }
      pos += static_cast<std::size_t>(active_batch);
    }
    for (; pos < count; ++pos) {
      forward(*ins[pos], *outs[pos], real_shape, spectral_shape, false);
    }
  }

  void inverseBatch(std::span<const Field<std::complex<double>>* const> ins,
                    std::span<Field<double>* const> outs,
                    const std::array<int, 3>& real_shape,
                    const std::array<int, 3>& spectral_shape) override {
    const std::size_t count = ins.size();
    if (!canBatch(count)) {
      ImplBase::inverseBatch(ins, outs, real_shape, spectral_shape);
      return;
    }
    static_assert(sizeof(Kokkos::complex<double>) == sizeof(cufftDoubleComplex));
    static_assert(alignof(Kokkos::complex<double>) >= alignof(cufftDoubleComplex));
    const int active_batch = static_cast<int>(std::min<std::size_t>(count, kMaxBatch));
    ensureBatchPlan(active_batch);
    const double inv_n =
        batch_plan_.n_real > 0 ? 1.0 / static_cast<double>(batch_plan_.n_real) : 0.0;
    std::size_t pos = 0;
    while (pos + static_cast<std::size_t>(active_batch) <= count) {
      Kokkos::Array<const Kokkos::complex<double>*, kMaxBatch> src_ptrs{};
      Kokkos::Array<double*, kMaxBatch> dst_ptrs{};
      for (int c = 0; c < active_batch; ++c) {
        const Field<std::complex<double>>& in_f = *ins[pos + static_cast<std::size_t>(c)];
        Field<double>& out_f = *outs[pos + static_cast<std::size_t>(c)];
        if (in_f.shape3() != spectral_shape || out_f.shape3() != real_shape) {
          throw std::invalid_argument("FieldFft::inverseBatch: field shapes do not match plan");
        }
        detail::FieldAccess::check<Exec>(in_f);
        detail::FieldAccess::check<Exec>(out_f);
        src_ptrs[c] = detail::FieldAccess::view<Exec>(in_f, true).data();
        dst_ptrs[c] = detail::FieldAccess::view<Exec>(out_f, false).data();
      }
      packComplexBatch(exec, src_ptrs, batch_plan_.spec_buf, active_batch,
                       batch_plan_.n_spec);
      cufftCheck(cufftExecZ2D(batch_plan_.bwd,
                              reinterpret_cast<cufftDoubleComplex*>(
                                  batch_plan_.spec_buf.data()),
                              batch_plan_.real_buf.data()),
                 "cufftExecZ2D(batch)");
      unpackRealScaledBatch(exec, batch_plan_.real_buf, dst_ptrs, active_batch,
                            batch_plan_.n_real, inv_n);
      for (int c = 0; c < active_batch; ++c) {
        detail::FieldAccess::markWritten<Exec>(*outs[pos + static_cast<std::size_t>(c)]);
      }
      pos += static_cast<std::size_t>(active_batch);
    }
    for (; pos < count; ++pos) {
      inverse(*ins[pos], *outs[pos], real_shape, spectral_shape, false);
    }
  }
#endif

  Exec exec;
  void* distributed_comm = nullptr;
  std::array<int, 3> real_dims{};
  bool is_r2c{false};
  bool is_single_rank{false};
  std::optional<heffte::fft3d_r2c<Backend>> r2c;
  std::optional<heffte::fft3d<Backend>> c2c;
  detail::RealView<Exec> real_scratch;
  detail::ComplexView<Exec> spectral_scratch, inverse_scratch, workspace;
#if defined(ALOUETTE_GPU_BACKEND_CUDA)
  BatchPlan batch_plan_;
#endif
};
#endif

}  // namespace

FieldFft::FieldFft(FftKind kind, std::array<int, 3> shape, void* mpi_comm,
                   ExecutionKind execution, DeviceTransport transport)
    : kind_(kind), execution_(execution), global_shape_(shape), mpi_comm_(mpi_comm) {
  if (!Runtime::usable() || mpi_comm == nullptr) {
    throw std::invalid_argument("FieldFft: initialize Runtime and provide a communicator");
  }
  const MPI_Comm comm = core::toMpiComm(mpi_comm);
  int ranks = 0;
  MPI_Comm_size(comm, &ranks);
  if (ranks > 1) {
    const std::array local{shape[0], shape[1], shape[2], static_cast<int>(kind),
                           static_cast<int>(execution), static_cast<int>(transport)};
    auto root = local;
    MPI_Bcast(root.data(), static_cast<int>(root.size()), MPI_INT, 0, comm);
    core::collectiveGuard(mpi_comm, "FieldFft agreement", [&] {
      if (local != root)
        throw std::invalid_argument("ranks disagree on grid, FFT kind, execution or transport");
    });
  }
  std::optional<std::pair<heffte::box3d<int>, heffte::box3d<int>>> boxes;
  auto prepare = [&] {
    validateShape(shape);
    if (execution != ExecutionKind::Host && execution != ExecutionKind::Device)
      throw std::invalid_argument("FieldFft: unknown execution kind");
    if (transport != DeviceTransport::Staged && transport != DeviceTransport::Aware)
      throw std::invalid_argument("FieldFft: unknown device transport");
    if (execution == ExecutionKind::Host) {
      if (transport != DeviceTransport::Staged)
        throw std::invalid_argument("FieldFft: device transport requires Device execution");
    } else {
      if (!deviceExecutionCompiled())
        throw std::invalid_argument("FieldFft: Device execution requires ALOUETTE_WITH_GPU=ON");
      if (ranks > 1 && !Runtime::deviceConfigured())
        throw std::invalid_argument(
            "FieldFft: distributed device plans require Runtime::configureDevice before Runtime::init");
      if (ranks > 1 && transport == DeviceTransport::Aware && !hasGpuAwareMpi())
        throw std::invalid_argument("GPU-aware MPI unavailable; select staged transport");
    }
    boxes.emplace(detail::pencilBoxes(kind, shape, mpi_comm));
  };
  if (ranks > 1) core::collectiveGuard(mpi_comm, "FieldFft preflight", prepare);
  else prepare();
  const auto& [real, spectral] = *boxes;
  origin_ = real.low;
  real_shape_ = real.size;
  spectral_shape_ = spectral.size;
  if (execution == ExecutionKind::Host) {
    impl_ = std::make_unique<HostFieldFftImpl>(kind, real, spectral, mpi_comm,
                                               ranks, shape[2]);
  } else {
#ifdef ALOUETTE_HAVE_GPU
    impl_ = std::make_unique<DeviceFieldFftImpl>(kind, real, spectral, mpi_comm, comm, ranks,
                                                 transport);
#endif
  }
}

FieldFft::~FieldFft() = default;
FieldFft::FieldFft(FieldFft&&) noexcept = default;
FieldFft& FieldFft::operator=(FieldFft&&) noexcept = default;

bool FieldFft::valid() const noexcept { return impl_ != nullptr; }

std::size_t FieldFft::workspaceBytes() const noexcept {
  return impl_ ? impl_->workspaceBytes() : 0;
}

void FieldFft::forward(const Field<double>& in, Field<std::complex<double>>& out) {
  if (!impl_) throw std::logic_error("FieldFft: moved-from object");
  impl_->forward(in, out, real_shape_, spectral_shape_, true);
}

void FieldFft::inverse(const Field<std::complex<double>>& in, Field<double>& out) {
  if (!impl_) throw std::logic_error("FieldFft: moved-from object");
  impl_->inverse(in, out, real_shape_, spectral_shape_, true);
}

void FieldFft::forwardUnchecked(const Field<double>& in, Field<std::complex<double>>& out) {
  if (!impl_) throw std::logic_error("FieldFft: moved-from object");
  impl_->forward(in, out, real_shape_, spectral_shape_, false);
}

void FieldFft::inverseUnchecked(const Field<std::complex<double>>& in, Field<double>& out) {
  if (!impl_) throw std::logic_error("FieldFft: moved-from object");
  impl_->inverse(in, out, real_shape_, spectral_shape_, false);
}

void FieldFft::forwardBatchUnchecked(
    std::span<const Field<double>* const> ins,
    std::span<Field<std::complex<double>>* const> outs) {
  if (!impl_) throw std::logic_error("FieldFft: moved-from object");
  if (ins.size() != outs.size()) {
    throw std::invalid_argument(
        "FieldFft::forwardBatchUnchecked: input and output counts must match");
  }
  if (ins.empty()) return;
  for (std::size_t i = 0; i < ins.size(); ++i) {
    if (ins[i] == nullptr || outs[i] == nullptr) {
      throw std::invalid_argument(
          "FieldFft::forwardBatchUnchecked: null field pointer in batch");
    }
  }
  impl_->forwardBatch(ins, outs, real_shape_, spectral_shape_);
}

void FieldFft::inverseBatchUnchecked(
    std::span<const Field<std::complex<double>>* const> ins,
    std::span<Field<double>* const> outs) {
  if (!impl_) throw std::logic_error("FieldFft: moved-from object");
  if (ins.size() != outs.size()) {
    throw std::invalid_argument(
        "FieldFft::inverseBatchUnchecked: input and output counts must match");
  }
  if (ins.empty()) return;
  for (std::size_t i = 0; i < ins.size(); ++i) {
    if (ins[i] == nullptr || outs[i] == nullptr) {
      throw std::invalid_argument(
          "FieldFft::inverseBatchUnchecked: null field pointer in batch");
    }
  }
  impl_->inverseBatch(ins, outs, real_shape_, spectral_shape_);
}

}  // namespace alouette
