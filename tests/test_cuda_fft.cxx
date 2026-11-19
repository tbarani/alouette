// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_cuda_fft.cxx
 * \brief Exercise the Field-aware CUDA FFT with an independent small DFT.
 * \author Tommaso Barani
 */
#include "alouette/fft/CudaFft.h"

#include <Kokkos_Core.hpp>
#include <mpi.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numbers>
#include <stdexcept>
#include <string_view>

namespace {
using alouette::CudaFft;
using alouette::FftKind;
using alouette::Field;
using alouette::FieldResidency;
using Complex = std::complex<double>;
using Shape = std::array<int, 3>;
constexpr double kCoeffTolerance = 1e-12;
constexpr double kRoundtripTolerance = 1e-13;

void require(bool condition, const char* what) {
  if (!condition) throw std::runtime_error(what);
}

std::atomic<int> allocations{0};
void count_allocation(Kokkos::Tools::SpaceHandle, const char*, const void*, std::uint64_t) {
  allocations.fetch_add(1, std::memory_order_relaxed);
}

struct AllocationProbe {
  AllocationProbe() {
    allocations.store(0, std::memory_order_relaxed);
    Kokkos::Tools::Experimental::set_allocate_data_callback(count_allocation);
  }
  ~AllocationProbe() { Kokkos::Tools::Experimental::set_allocate_data_callback(nullptr); }
  AllocationProbe(const AllocationProbe&) = delete;
  AllocationProbe& operator=(const AllocationProbe&) = delete;
};

void check_multi_rank_refusal() {
  int ranks = 0;
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  require(ranks == 2, "refusal gate must run with two ranks");
  try {
    CudaFft plan(FftKind::R2C, {8, 5, 1}, alouette::Runtime::mpi_comm());
  } catch (const std::invalid_argument& error) {
    require(std::string_view(error.what()).find("single-rank") != std::string_view::npos,
            "unexpected multi-rank refusal reason");
    return;
  }
  throw std::runtime_error("multi-rank CUDA FFT unexpectedly accepted");
}

template <class T>
Field<T> make_field(const char* name, const Shape& shape, FieldResidency residency) {
  return {name, shape[0], shape[1], shape[2], residency};
}

void check_transforms(FftKind kind, const Shape& shape) {
  constexpr auto host = FieldResidency::Host;
  constexpr auto cuda = FieldResidency::Cuda;
  CudaFft fft(kind, shape, alouette::Runtime::mpi_comm());
  const auto [nx, ny, nz] = shape;
  const int width = kind == FftKind::R2C ? nx / 2 + 1 : nx;
  const Shape spec{width, ny, nz};
  require(fft.real_shape() == shape && fft.spectral_shape() == spec, "incorrect FFT shapes");
  auto expected = make_field<double>("expected", shape, host);
  auto scratch = make_field<double>("host_real", shape, host);
  auto before_inverse = make_field<Complex>("host_spectrum", spec, host);
  auto after_inverse = make_field<Complex>("host_spectrum_after", spec, host);
  auto real = make_field<double>("input", shape, cuda);
  auto spectrum = make_field<Complex>("spectrum", spec, cuda);
  auto inverse = make_field<double>("inverse", shape, cuda);
  Field<double> wrong_shape("wrong_shape", nx + 1, ny, nz, cuda);
  double real_energy = 0.0;
  for (int z = 0; z < nz; ++z) {
    for (int y = 0; y < ny; ++y) {
      for (int x = 0; x < nx; ++x) {
        // Nonzero DC, even-x Nyquist excitation and a phase-sensitive impulse.
        const auto value = 0.5 + (x % 2 == 0 ? 0.125 : -0.125) +
                           (x == nx / 2 && y == ny / 2 && z == nz / 2 ? 1.0 : 0.0);
        expected.host(x, y, z) = value;
        real_energy += value * value;
      }
    }
  }
  real.copy_from(expected);
  try {
    fft.forward(expected, spectrum);
    throw std::runtime_error("Host input was accepted by CUDA transform");
  } catch (const std::logic_error&) {
  }
  try {
    fft.inverse(spectrum, wrong_shape);
    throw std::runtime_error("Wrong-shaped field was accepted by CUDA transform");
  } catch (const std::invalid_argument&) {
  }
  fft.forward(real, spectrum);
  scratch.copy_from(real);
  require(std::equal(expected.data(), expected.data() + expected.size(), scratch.data()),
          "CUDA forward mutated the input");
  before_inverse.copy_from(spectrum);  // Snapshot without populating the input mirror.
  fft.inverse(spectrum, inverse);
  const auto alloc = Field<double>::total_allocations();
  const auto transfers = alouette::field_transfers();
  {
    AllocationProbe probe;
    for (int i = 0; i < 3; ++i) {
      fft.forward(real, spectrum);
      fft.inverse(spectrum, inverse);
    }
  }
  require(allocations.load(std::memory_order_relaxed) == 0,
          "warm CUDA FFT allocated through Kokkos");
  const auto after = alouette::field_transfers();
  require(after.host_to_device_calls == transfers.host_to_device_calls &&
              after.device_to_host_calls == transfers.device_to_host_calls &&
              Field<double>::total_allocations() == alloc,
          "warmed transform performed bulk Field transfers or allocated Fields");
  after_inverse.copy_from(spectrum);
  require(std::equal(before_inverse.data(), before_inverse.data() + before_inverse.size(),
                     after_inverse.data()), "CUDA inverse mutated the spectrum");
  double spectral_energy = 0.0;
  for (int kz = 0; kz < nz; ++kz) {
    for (int ky = 0; ky < ny; ++ky) {
      for (int kx = 0; kx < width; ++kx) {
        Complex reference{};
        for (int z = 0; z < nz; ++z) {
          for (int y = 0; y < ny; ++y) {
            for (int x = 0; x < nx; ++x) {
              const double phase = -2.0 * std::numbers::pi *
                  (static_cast<double>(kx * x) / nx + static_cast<double>(ky * y) / ny +
                   static_cast<double>(kz * z) / nz);
              reference += expected.host(x, y, z) * Complex{std::cos(phase), std::sin(phase)};
            }
          }
        }
        const auto actual = before_inverse.host(kx, ky, kz);
        require(std::abs(actual - reference) < kCoeffTolerance * std::max(1.0, std::abs(reference)),
                "CUDA spectrum disagrees with independent DFT");
        const bool doubled = kind == FftKind::R2C && kx != 0 &&
                             !(nx % 2 == 0 && kx == nx / 2);
        spectral_energy += (doubled ? 2.0 : 1.0) * std::norm(actual);
      }
    }
  }
  require(std::abs(spectral_energy / expected.size() / real_energy - 1.0) < kRoundtripTolerance,
          "CUDA spectrum violates Parseval");
  scratch.copy_from(inverse);
  double err = 0.0;
  for (std::size_t i = 0; i < scratch.size(); ++i) {
    const double diff = scratch.data()[i] - expected.data()[i];
    err += diff * diff;
  }
  require(std::sqrt(err / real_energy) < kRoundtripTolerance, "incorrect CUDA roundtrip");
}
}  // namespace

/**
 * \brief Test both plans on line, asymmetric 2D and asymmetric 3D grids.
 * \param argc Argument count forwarded to Runtime.
 * \param argv Argument vector forwarded to Runtime.
 * \return Zero on success.
 */
int main(int argc, char** argv) {
  const bool multi_rank = argc == 2 && std::string_view(argv[1]) == "--refuse-mpi";
  alouette::Runtime::init(argc, argv);
  int result = 0;
  try {
    if (multi_rank) {
      check_multi_rank_refusal();
    } else {
      for (const auto kind : {FftKind::R2C, FftKind::C2C}) {
        for (const Shape shape : {Shape{8, 1, 1}, Shape{7, 5, 1}, Shape{8, 5, 3}}) {
          check_transforms(kind, shape);
        }
      }
    }
    std::cout << "PASS CUDA FFT Field contract\n";
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    result = 1;
  }
  alouette::Runtime::finalize();
  return result;
}
