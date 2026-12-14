// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file BatchedR2C.cxx
 * \brief Backend-isolated 1D batched D2Z/Z2D implementations (FFTW on Host, cuFFT on CUDA).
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
// Device implementation (cuFFT under CUDA; extensible to rocFFT / oneMKL)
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
  Kokkos::View<unsigned char*, DeviceMem> work;

  Impl(const DeviceExec& exec, int m, int batch) {
    const int half = m / 2 + 1;
    cufft_check(cufftCreate(&fwd), "cufftCreate(fwd)");
    cufft_check(cufftCreate(&bwd), "cufftCreate(bwd)");
    std::size_t fbytes = 0, bbytes = 0;
    try {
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
      cufftDestroy(fwd);
      cufftDestroy(bwd);
      throw;
    }
  }

  ~Impl() {
    cufftDestroy(fwd);
    cufftDestroy(bwd);
  }
};

template <>
BatchedR2C<DeviceExec>::BatchedR2C(const DeviceExec& exec, int m, int batch)
    : impl_(std::make_unique<Impl>(exec, m, batch)) {}

template <>
BatchedR2C<DeviceExec>::~BatchedR2C() = default;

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
#else
#error "BatchedR2C<DeviceExec>: implement backend shim for the enabled GPU FFT library"
#endif
#endif

/// \endcond
}  // namespace alouette::detail
