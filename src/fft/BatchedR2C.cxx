// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file BatchedR2C.cxx
 * \brief Backend-isolated 1D batched D2Z/Z2D implementations (FFTW on Host; cuFFT/rocFFT/oneMKL on Device).
 * \author Tommaso Barani
 */
#include "BatchedR2C.h"
#include "FftwLock.h"

#include <fftw3.h>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>

#if defined(ALOUETTE_HAVE_GPU) && defined(ALOUETTE_GPU_BACKEND_CUDA)
#include <cufft.h>
#elif defined(ALOUETTE_HAVE_GPU) && defined(ALOUETTE_GPU_BACKEND_HIP)
#include <rocfft/rocfft.h>

#include <mutex>
#elif defined(ALOUETTE_HAVE_GPU) && defined(ALOUETTE_GPU_BACKEND_SYCL)
#include <oneapi/mkl/dft.hpp>
#include <sycl/sycl.hpp>

#include <complex>
#include <cstdint>
#endif

namespace alouette::detail {
/// \cond INTERNAL

// ---------------------------------------------------------------------------
// Host implementation (FFTW3)
// ---------------------------------------------------------------------------
template <>
struct BatchedR2C<HostExec>::Impl {
  int m{0};
  int batch{0};
  fftw_plan fwd{nullptr};
  fftw_plan bwd{nullptr};

  Impl(int m_in, int batch_in) : m(m_in), batch(batch_in) {
    const int half = m / 2 + 1;
    std::lock_guard<std::mutex> lock(fft::fftw_planner_mutex());
    // Dummy aligned scratch for guru planning; execute uses fftw_execute_dft_r2c/c2r.
    auto* rbuf = fftw_alloc_real(static_cast<std::size_t>(m) * batch);
    auto* cbuf = fftw_alloc_complex(static_cast<std::size_t>(half) * batch);
    if (!rbuf || !cbuf) {
      if (rbuf) fftw_free(rbuf);
      if (cbuf) fftw_free(cbuf);
      throw std::runtime_error("BatchedR2C<HostExec>: FFTW scratch allocation failed");
    }
    int n_arr = m;
    int r_embed = m;
    int c_embed = half;
    fwd = fftw_plan_many_dft_r2c(1, &n_arr, batch, rbuf, &r_embed, 1, m,
                                 cbuf, &c_embed, 1, half, FFTW_ESTIMATE);
    bwd = fftw_plan_many_dft_c2r(1, &n_arr, batch, cbuf, &c_embed, 1, half,
                                 rbuf, &r_embed, 1, m, FFTW_ESTIMATE);
    fftw_free(rbuf);
    fftw_free(cbuf);
    if (!fwd || !bwd) {
      if (fwd) fftw_destroy_plan(fwd);
      if (bwd) fftw_destroy_plan(bwd);
      throw std::runtime_error("BatchedR2C<HostExec>: FFTW plan creation failed");
    }
  }

  ~Impl() {
    std::lock_guard<std::mutex> lock(fft::fftw_planner_mutex());
    if (fwd) fftw_destroy_plan(fwd);
    if (bwd) fftw_destroy_plan(bwd);
  }
};

template <>
BatchedR2C<HostExec>::BatchedR2C(const HostExec&, int m, int batch)
    : impl_(std::make_unique<Impl>(m, batch)) {}

template <>
BatchedR2C<HostExec>::~BatchedR2C() = default;

template <>
void BatchedR2C<HostExec>::forward(double* real, Kokkos::complex<double>* complex) const {
  static_assert(sizeof(Kokkos::complex<double>) == sizeof(fftw_complex));
  fftw_execute_dft_r2c(impl_->fwd, real, reinterpret_cast<fftw_complex*>(complex));
}

template <>
void BatchedR2C<HostExec>::backward(Kokkos::complex<double>* complex, double* real) const {
  static_assert(sizeof(Kokkos::complex<double>) == sizeof(fftw_complex));
  fftw_execute_dft_c2r(impl_->bwd, reinterpret_cast<fftw_complex*>(complex), real);
}

// ---------------------------------------------------------------------------
// Device implementation (cuFFT under CUDA, rocFFT under HIP, oneMKL under SYCL)
// ---------------------------------------------------------------------------
#ifdef ALOUETTE_HAVE_GPU
#if defined(ALOUETTE_GPU_BACKEND_CUDA)
namespace {
void cufft_check(cufftResult code, const char* operation) {
  if (code != CUFFT_SUCCESS) {
    throw std::runtime_error(std::string("BatchedR2C: ") + operation +
                             " returned cuFFT status " + std::to_string(code));
  }
}
}  // namespace

template <>
struct BatchedR2C<DeviceExec>::Impl {
  cufftHandle fwd{};
  cufftHandle bwd{};
  bool has_fwd{false};
  bool has_bwd{false};
  Kokkos::View<unsigned char*, DeviceMem> work;

  Impl(const DeviceExec& exec, int m, int batch) {
    const int half = m / 2 + 1;
    std::size_t fbytes = 0, bbytes = 0;
    try {
      cufft_check(cufftCreate(&fwd), "cufftCreate(fwd)");
      has_fwd = true;
      cufft_check(cufftCreate(&bwd), "cufftCreate(bwd)");
      has_bwd = true;
      for (const auto plan : {fwd, bwd}) {
        cufft_check(cufftSetAutoAllocation(plan, 0), "cufftSetAutoAllocation");
        cufft_check(cufftSetStream(plan, exec.cuda_stream()), "cufftSetStream");
      }
      int length = m, real_embed = m, complex_embed = half;
      cufft_check(cufftMakePlanMany(fwd, 1, &length, &real_embed, 1, m,
                                    &complex_embed, 1, half, CUFFT_D2Z, batch, &fbytes),
                  "plan D2Z");
      cufft_check(cufftMakePlanMany(bwd, 1, &length, &complex_embed, 1, half,
                                    &real_embed, 1, m, CUFFT_Z2D, batch, &bbytes),
                  "plan Z2D");
      const std::size_t work_bytes = std::max(fbytes, bbytes);
      if (work_bytes > 0) {
        work = Kokkos::View<unsigned char*, DeviceMem>(
            Kokkos::view_alloc(Kokkos::WithoutInitializing, "batched_r2c_work"), work_bytes);
        cufft_check(cufftSetWorkArea(fwd, work.data()), "set D2Z work area");
        cufft_check(cufftSetWorkArea(bwd, work.data()), "set Z2D work area");
      }
    } catch (...) {
      if (has_bwd) cufftDestroy(bwd);
      if (has_fwd) cufftDestroy(fwd);
      throw;
    }
  }

  ~Impl() {
    if (has_bwd) cufftDestroy(bwd);
    if (has_fwd) cufftDestroy(fwd);
  }
};

template <>
void BatchedR2C<DeviceExec>::forward(double* real, Kokkos::complex<double>* complex) const {
  static_assert(sizeof(Kokkos::complex<double>) == sizeof(cufftDoubleComplex));
  cufft_check(cufftExecD2Z(impl_->fwd, real, reinterpret_cast<cufftDoubleComplex*>(complex)),
              "execute D2Z");
}

template <>
void BatchedR2C<DeviceExec>::backward(Kokkos::complex<double>* complex, double* real) const {
  static_assert(sizeof(Kokkos::complex<double>) == sizeof(cufftDoubleComplex));
  cufft_check(cufftExecZ2D(impl_->bwd, reinterpret_cast<cufftDoubleComplex*>(complex), real),
              "execute Z2D");
}
#elif defined(ALOUETTE_GPU_BACKEND_HIP)
namespace {
std::once_flag g_rocfft_once;

void rocfft_check(rocfft_status code, const char* operation) {
  if (code != rocfft_status_success) {
    throw std::runtime_error(std::string("BatchedR2C: ") + operation +
                             " returned rocFFT status " + std::to_string(code));
  }
}

void ensure_rocfft_setup() {
  std::call_once(g_rocfft_once, [] {
    rocfft_check(rocfft_setup(), "rocfft_setup");
  });
}
}  // namespace

template <>
struct BatchedR2C<DeviceExec>::Impl {
  rocfft_plan fwd{nullptr};
  rocfft_plan bwd{nullptr};
  rocfft_execution_info exec_info{nullptr};
  Kokkos::View<unsigned char*, DeviceMem> work;

  Impl(const DeviceExec& exec, int m, int batch) {
    ensure_rocfft_setup();
    const std::size_t length = static_cast<std::size_t>(m);
    const std::size_t half = static_cast<std::size_t>(m / 2 + 1);
    const std::size_t n_batch = static_cast<std::size_t>(batch);
    const std::size_t stride = 1;
    rocfft_plan_description fwd_desc{nullptr};
    rocfft_plan_description bwd_desc{nullptr};
    try {
      rocfft_check(rocfft_plan_description_create(&fwd_desc),
                   "rocfft_plan_description_create(fwd)");
      rocfft_check(rocfft_plan_description_set_data_layout(
                       fwd_desc, rocfft_array_type_real, rocfft_array_type_hermitian_interleaved,
                       nullptr, nullptr, 1, &stride, length, 1, &stride, half),
                   "rocfft_plan_description_set_data_layout(fwd)");
      rocfft_check(rocfft_plan_create(&fwd, rocfft_placement_notinplace,
                                      rocfft_transform_type_real_forward, rocfft_precision_double,
                                      1, &length, n_batch, fwd_desc),
                   "rocfft_plan_create(fwd)");
      rocfft_plan_description_destroy(fwd_desc);
      fwd_desc = nullptr;

      rocfft_check(rocfft_plan_description_create(&bwd_desc),
                   "rocfft_plan_description_create(bwd)");
      rocfft_check(rocfft_plan_description_set_data_layout(
                       bwd_desc, rocfft_array_type_hermitian_interleaved, rocfft_array_type_real,
                       nullptr, nullptr, 1, &stride, half, 1, &stride, length),
                   "rocfft_plan_description_set_data_layout(bwd)");
      rocfft_check(rocfft_plan_create(&bwd, rocfft_placement_notinplace,
                                      rocfft_transform_type_real_inverse, rocfft_precision_double,
                                      1, &length, n_batch, bwd_desc),
                   "rocfft_plan_create(bwd)");
      rocfft_plan_description_destroy(bwd_desc);
      bwd_desc = nullptr;

      std::size_t fbytes = 0, bbytes = 0;
      rocfft_check(rocfft_plan_get_work_buffer_size(fwd, &fbytes), "get_work_buffer_size(fwd)");
      rocfft_check(rocfft_plan_get_work_buffer_size(bwd, &bbytes), "get_work_buffer_size(bwd)");
      const std::size_t work_bytes = std::max(fbytes, bbytes);

      rocfft_check(rocfft_execution_info_create(&exec_info), "rocfft_execution_info_create");
      rocfft_check(rocfft_execution_info_set_stream(exec_info, exec.hip_stream()),
                   "rocfft_execution_info_set_stream");
      if (work_bytes > 0) {
        work = Kokkos::View<unsigned char*, DeviceMem>(
            Kokkos::view_alloc(Kokkos::WithoutInitializing, "batched_r2c_work"), work_bytes);
        rocfft_check(rocfft_execution_info_set_work_buffer(exec_info, work.data(), work_bytes),
                     "rocfft_execution_info_set_work_buffer");
      }
    } catch (...) {
      if (fwd_desc) rocfft_plan_description_destroy(fwd_desc);
      if (bwd_desc) rocfft_plan_description_destroy(bwd_desc);
      if (exec_info) rocfft_execution_info_destroy(exec_info);
      if (bwd) rocfft_plan_destroy(bwd);
      if (fwd) rocfft_plan_destroy(fwd);
      throw;
    }
  }

  ~Impl() {
    if (exec_info) rocfft_execution_info_destroy(exec_info);
    if (bwd) rocfft_plan_destroy(bwd);
    if (fwd) rocfft_plan_destroy(fwd);
  }
};

template <>
void BatchedR2C<DeviceExec>::forward(double* real, Kokkos::complex<double>* complex) const {
  void* in_ptrs[1] = {real};
  void* out_ptrs[1] = {complex};
  rocfft_check(rocfft_execute(impl_->fwd, in_ptrs, out_ptrs, impl_->exec_info),
               "execute real_forward");
}

template <>
void BatchedR2C<DeviceExec>::backward(Kokkos::complex<double>* complex, double* real) const {
  void* in_ptrs[1] = {complex};
  void* out_ptrs[1] = {real};
  rocfft_check(rocfft_execute(impl_->bwd, in_ptrs, out_ptrs, impl_->exec_info),
               "execute real_inverse");
}
#elif defined(ALOUETTE_GPU_BACKEND_SYCL)
template <>
struct BatchedR2C<DeviceExec>::Impl {
  oneapi::mkl::dft::descriptor<oneapi::mkl::dft::precision::DOUBLE,
                               oneapi::mkl::dft::domain::REAL> desc;

  Impl(const DeviceExec& exec, int m, int batch)
      : desc(static_cast<std::int64_t>(m)) {
    desc.set_value(oneapi::mkl::dft::config_param::PLACEMENT,
                   oneapi::mkl::dft::config_value::NOT_INPLACE);
    desc.set_value(oneapi::mkl::dft::config_param::CONJUGATE_EVEN_STORAGE,
                   oneapi::mkl::dft::config_value::COMPLEX_COMPLEX);
    desc.set_value(oneapi::mkl::dft::config_param::NUMBER_OF_TRANSFORMS,
                   static_cast<std::int64_t>(batch));
    desc.set_value(oneapi::mkl::dft::config_param::FWD_DISTANCE,
                   static_cast<std::int64_t>(m));
    desc.set_value(oneapi::mkl::dft::config_param::BWD_DISTANCE,
                   static_cast<std::int64_t>(m / 2 + 1));
    sycl::queue queue = exec.sycl_queue();
    desc.commit(queue);
  }
};

template <>
void BatchedR2C<DeviceExec>::forward(double* real, Kokkos::complex<double>* complex) const {
  static_assert(sizeof(Kokkos::complex<double>) == sizeof(std::complex<double>) &&
                alignof(Kokkos::complex<double>) >= alignof(std::complex<double>));
  (void)oneapi::mkl::dft::compute_forward(
      impl_->desc, real, reinterpret_cast<std::complex<double>*>(complex));
}

template <>
void BatchedR2C<DeviceExec>::backward(Kokkos::complex<double>* complex, double* real) const {
  static_assert(sizeof(Kokkos::complex<double>) == sizeof(std::complex<double>) &&
                alignof(Kokkos::complex<double>) >= alignof(std::complex<double>));
  (void)oneapi::mkl::dft::compute_backward(
      impl_->desc, reinterpret_cast<std::complex<double>*>(complex), real);
}
#else
#error "BatchedR2C<DeviceExec>: implement backend shim for the enabled GPU FFT library"
#endif

template <>
BatchedR2C<DeviceExec>::BatchedR2C(const DeviceExec& exec, int m, int batch)
    : impl_(std::make_unique<Impl>(exec, m, batch)) {}

template <>
BatchedR2C<DeviceExec>::~BatchedR2C() = default;
#endif

/// \endcond
}  // namespace alouette::detail
