// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_gpu_fft_complex.cxx
 * \brief Qualify the native cuFFT complex representation with heFFTe.
 * \author Tommaso Barani
 */
#include "alouette/core/Runtime.h"

#include <Kokkos_Core.hpp>
#include <heffte.h>
#include <mpi.h>

#include <cmath>
#include <iostream>
#include <numbers>
#include <stdexcept>

namespace {
using Backend = heffte::backend::cufft;
using Complex = cufftDoubleComplex;
using ComplexView = Kokkos::View<Complex*, Kokkos::CudaSpace>;
using RealView = Kokkos::View<double*, Kokkos::CudaSpace>;

constexpr int kNx = 7, kNy = 5, kX = 2, kY = 1;
constexpr double kTolerance = 1e-12;
static_assert(heffte::is_zcomplex<Complex>::value);

void check(double actual, double expected, const char* message) {
  if (!(std::abs(actual - expected) <= kTolerance)) throw std::runtime_error(message);
}

void check_coefficients(const ComplexView& spectrum, int width, double imag) {
  const auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, spectrum);
  for (int ky = 0; ky < kNy; ++ky) {
    for (int kx = 0; kx < width; ++kx) {
      const double angle = -2.0 * std::numbers::pi *
                          (double(kx * kX) / kNx + double(ky * kY) / kNy);
      const auto value = host(kx + width * ky);
      check(value.x, std::cos(angle) - imag * std::sin(angle), "incorrect real FFT component");
      check(value.y, std::sin(angle) + imag * std::cos(angle), "incorrect imag FFT component");
    }
  }
}

void check_fft() {
  const Kokkos::Cuda exec;
  const heffte::box3d<int> full({0, 0, 0}, {kNx - 1, kNy - 1, 0});
  constexpr int kHalfWidth = kNx / 2 + 1;
  const heffte::box3d<int> half({0, 0, 0}, {kHalfWidth - 1, kNy - 1, 0});
  auto opts = heffte::default_options<Backend>();
  opts.use_gpu_aware = false;

  {
    heffte::fft3d_r2c<Backend> plan(exec.cuda_stream(), full, half, 0, MPI_COMM_SELF, opts);
    RealView input("real", full.count()), result("real_inverse", full.count());
    ComplexView spectrum("half_spectrum", half.count()), scratch("r2c_work", plan.size_workspace());
    auto initial = Kokkos::create_mirror_view(input);
    initial(kX + kNx * kY) = 1.0;
    Kokkos::deep_copy(input, initial);
    plan.forward(input.data(), spectrum.data(), scratch.data());
    exec.fence();
    check_coefficients(spectrum, kHalfWidth, 0.0);
    plan.backward(spectrum.data(), result.data(), scratch.data(), heffte::scale::full);
    exec.fence();
    const auto out = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, result);
    for (int i = 0; i < full.count(); ++i) check(out(i), initial(i), "incorrect r2c inverse");
  }
  {
    constexpr double kImag = -0.25;
    heffte::fft3d<Backend> plan(exec.cuda_stream(), full, full, MPI_COMM_SELF, opts);
    ComplexView input("complex", full.count()), result("complex_inverse", full.count());
    ComplexView spectrum("full_spectrum", full.count()), scratch("c2c_work", plan.size_workspace());
    auto initial = Kokkos::create_mirror_view(input);
    initial(kX + kNx * kY) = Complex{1.0, kImag};
    Kokkos::deep_copy(input, initial);
    plan.forward(input.data(), spectrum.data(), scratch.data());
    exec.fence();
    check_coefficients(spectrum, kNx, kImag);
    plan.backward(spectrum.data(), result.data(), scratch.data(), heffte::scale::full);
    exec.fence();
    const auto out = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, result);
    for (int i = 0; i < full.count(); ++i) {
      check(out(i).x, initial(i).x, "incorrect c2c real inverse");
      check(out(i).y, initial(i).y, "incorrect c2c imag inverse");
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
    check_fft();
    std::cout << "PASS heFFTe cuFFT native complex storage, r2c and c2c\n";
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    result = 1;
  }
  alouette::Runtime::finalize();
  return result;
}
