// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file test_gpu_fft_complex.cxx
 * \brief Qualify the native device FFT complex representation with heFFTe.
 * \author Tommaso Barani
 */
#include "alouette/core/Runtime.h"

#include <Kokkos_Core.hpp>
#if defined(__NVCC__) && !defined(HEFFTE_BACKEND_STOCK_FFT_H)
#define HEFFTE_BACKEND_STOCK_FFT_H
#include <heffte_r2r_executor.h>
#endif
#include <heffte.h>
#include <mpi.h>

#include <cmath>
#include <complex>
#include <iostream>
#include <numbers>
#include <stdexcept>
#include <type_traits>

namespace {
#if defined(KOKKOS_ENABLE_CUDA)
using Backend = heffte::backend::cufft;
using Complex = cufftDoubleComplex;
#elif defined(KOKKOS_ENABLE_HIP)
using Backend = heffte::backend::rocfft;
using Complex = std::complex<double>;
#elif defined(KOKKOS_ENABLE_SYCL)
using Backend = heffte::backend::onemkl;
using Complex = std::complex<double>;
#else
#error "test_gpu_fft_complex requires CUDA, HIP, or SYCL Kokkos backend"
#endif

using DeviceExec = Kokkos::DefaultExecutionSpace;
using DeviceMem = DeviceExec::memory_space;
static_assert(!std::is_same_v<DeviceExec, Kokkos::DefaultHostExecutionSpace>,
              "test_gpu_fft_complex requires a GPU DefaultExecutionSpace");
using ComplexView = Kokkos::View<Complex*, DeviceMem>;
using RealView = Kokkos::View<double*, DeviceMem>;

constexpr int kNx = 7, kNy = 5, kX = 2, kY = 1;
constexpr double kTolerance = 1e-12;
static_assert(heffte::is_zcomplex<Complex>::value);

constexpr Complex makeComplex(double re, double im) noexcept {
#if defined(KOKKOS_ENABLE_CUDA)
  return Complex{re, im};
#else
  return Complex(re, im);
#endif
}

constexpr double realPart(const Complex& z) noexcept {
#if defined(KOKKOS_ENABLE_CUDA)
  return z.x;
#else
  return z.real();
#endif
}

constexpr double imagPart(const Complex& z) noexcept {
#if defined(KOKKOS_ENABLE_CUDA)
  return z.y;
#else
  return z.imag();
#endif
}

heffte::fft3d_r2c<Backend> makeR2cPlan(const DeviceExec& exec,
                                         const heffte::box3d<int>& full,
                                         const heffte::box3d<int>& half,
                                         const heffte::plan_options& opts) {
#if defined(KOKKOS_ENABLE_CUDA)
  return heffte::fft3d_r2c<Backend>(exec.cuda_stream(), full, half, 0, MPI_COMM_SELF, opts);
#elif defined(KOKKOS_ENABLE_HIP)
  return heffte::fft3d_r2c<Backend>(exec.hip_stream(), full, half, 0, MPI_COMM_SELF, opts);
#elif defined(KOKKOS_ENABLE_SYCL)
  auto queue = exec.sycl_queue();
  return heffte::fft3d_r2c<Backend>(queue, full, half, 0, MPI_COMM_SELF, opts);
#endif
}

heffte::fft3d<Backend> makeC2cPlan(const DeviceExec& exec,
                                     const heffte::box3d<int>& full,
                                     const heffte::plan_options& opts) {
#if defined(KOKKOS_ENABLE_CUDA)
  return heffte::fft3d<Backend>(exec.cuda_stream(), full, full, MPI_COMM_SELF, opts);
#elif defined(KOKKOS_ENABLE_HIP)
  return heffte::fft3d<Backend>(exec.hip_stream(), full, full, MPI_COMM_SELF, opts);
#elif defined(KOKKOS_ENABLE_SYCL)
  auto queue = exec.sycl_queue();
  return heffte::fft3d<Backend>(queue, full, full, MPI_COMM_SELF, opts);
#endif
}

void check(double actual, double expected, const char* message) {
  if (!(std::abs(actual - expected) <= kTolerance)) throw std::runtime_error(message);
}

void checkCoefficients(const ComplexView& spectrum, int width, double imag) {
  const auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, spectrum);
  for (int ky = 0; ky < kNy; ++ky) {
    for (int kx = 0; kx < width; ++kx) {
      const double angle = -2.0 * std::numbers::pi *
                          (double(kx * kX) / kNx + double(ky * kY) / kNy);
      const auto value = host(kx + width * ky);
      check(realPart(value), std::cos(angle) - imag * std::sin(angle),
            "incorrect real FFT component");
      check(imagPart(value), std::sin(angle) + imag * std::cos(angle),
            "incorrect imag FFT component");
    }
  }
}

void checkFft() {
  const DeviceExec exec;
  const heffte::box3d<int> full({0, 0, 0}, {kNx - 1, kNy - 1, 0});
  constexpr int kHalfWidth = kNx / 2 + 1;
  const heffte::box3d<int> half({0, 0, 0}, {kHalfWidth - 1, kNy - 1, 0});
  auto opts = heffte::default_options<Backend>();
  opts.use_gpu_aware = false;

  {
    auto plan = makeR2cPlan(exec, full, half, opts);
    RealView input("real", full.count()), result("real_inverse", full.count());
    ComplexView spectrum("half_spectrum", half.count()), scratch("r2c_work", plan.size_workspace());
    auto initial = Kokkos::create_mirror_view(input);
    initial(kX + kNx * kY) = 1.0;
    Kokkos::deep_copy(input, initial);
    plan.forward(input.data(), spectrum.data(), scratch.data());
    exec.fence();
    checkCoefficients(spectrum, kHalfWidth, 0.0);
    plan.backward(spectrum.data(), result.data(), scratch.data(), heffte::scale::full);
    exec.fence();
    const auto out = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, result);
    for (int i = 0; i < full.count(); ++i) check(out(i), initial(i), "incorrect r2c inverse");
  }
  {
    constexpr double kImag = -0.25;
    auto plan = makeC2cPlan(exec, full, opts);
    ComplexView input("complex", full.count()), result("complex_inverse", full.count());
    ComplexView spectrum("full_spectrum", full.count()), scratch("c2c_work", plan.size_workspace());
    auto initial = Kokkos::create_mirror_view(input);
    initial(kX + kNx * kY) = makeComplex(1.0, kImag);
    Kokkos::deep_copy(input, initial);
    plan.forward(input.data(), spectrum.data(), scratch.data());
    exec.fence();
    checkCoefficients(spectrum, kNx, kImag);
    plan.backward(spectrum.data(), result.data(), scratch.data(), heffte::scale::full);
    exec.fence();
    const auto out = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, result);
    for (int i = 0; i < full.count(); ++i) {
      check(realPart(out(i)), realPart(initial(i)), "incorrect c2c real inverse");
      check(imagPart(out(i)), imagPart(initial(i)), "incorrect c2c imag inverse");
    }
  }
}
}  // namespace

/**
 * \brief Check forward coefficients and normalized inverse with native storage.
 * \param argc Argument count forwarded to Runtime.
 * \param argv Argument vector forwarded to Runtime.
 * \return Zero on success.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  int result = 0;
  try {
    checkFft();
    std::cout << "PASS heFFTe device native complex storage, r2c and c2c\n";
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    result = 1;
  }
  alouette::Runtime::finalize();
  return result;
}
