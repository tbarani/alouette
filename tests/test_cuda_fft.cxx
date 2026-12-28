// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file test_cuda_fft.cxx
 * \brief Exercise the Field-aware CUDA FFT: independent DFT, input preservation, batch parity.
 * \author Tommaso Barani
 */
#include "alouette/fft/CudaFft.h"

#include <Kokkos_Core.hpp>
#include <mpi.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <string_view>
#include <vector>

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
void countAllocation(Kokkos::Tools::SpaceHandle, const char*, const void*, std::uint64_t) {
  allocations.fetch_add(1, std::memory_order_relaxed);
}

struct AllocationProbe {
  AllocationProbe() {
    allocations.store(0, std::memory_order_relaxed);
    Kokkos::Tools::Experimental::set_allocate_data_callback(countAllocation);
  }
  ~AllocationProbe() { Kokkos::Tools::Experimental::set_allocate_data_callback(nullptr); }
  AllocationProbe(const AllocationProbe&) = delete;
  AllocationProbe& operator=(const AllocationProbe&) = delete;
};

template <class T>
Field<T> makeField(const char* name, const Shape& shape, FieldResidency residency) {
  return {name, shape[0], shape[1], shape[2], residency};
}

void checkTransforms(FftKind kind, const Shape& shape) {
  constexpr auto host = FieldResidency::Host;
  constexpr auto cuda = FieldResidency::Cuda;
  CudaFft fft(kind, shape, alouette::Runtime::mpiComm());
  const auto [nx, ny, nz] = shape;
  const int width = kind == FftKind::R2C ? nx / 2 + 1 : nx;
  const Shape spec{width, ny, nz};
  require(fft.realShape() == shape && fft.spectralShape() == spec, "incorrect FFT shapes");
  auto expected = makeField<double>("expected", shape, host);
  auto scratch = makeField<double>("host_real", shape, host);
  auto before_inverse = makeField<Complex>("host_spectrum", spec, host);
  auto after_inverse = makeField<Complex>("host_spectrum_after", spec, host);
  auto real = makeField<double>("input", shape, cuda);
  auto spectrum = makeField<Complex>("spectrum", spec, cuda);
  auto inverse = makeField<double>("inverse", shape, cuda);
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
  real.copyFrom(expected);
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
  scratch.copyFrom(real);
  require(std::equal(expected.data(), expected.data() + expected.size(), scratch.data()),
          "CUDA forward mutated the input");
  before_inverse.copyFrom(spectrum);  // Snapshot without populating the input mirror.
  fft.inverse(spectrum, inverse);
  const auto alloc = Field<double>::totalAllocations();
  const auto transfers = alouette::fieldTransfers();
  {
    AllocationProbe probe;
    for (int i = 0; i < 3; ++i) {
      fft.forward(real, spectrum);
      fft.inverse(spectrum, inverse);
    }
  }
  require(allocations.load(std::memory_order_relaxed) == 0,
          "warm CUDA FFT allocated through Kokkos");
  const auto after = alouette::fieldTransfers();
  require(after.host_to_device_calls == transfers.host_to_device_calls &&
              after.device_to_host_calls == transfers.device_to_host_calls &&
              Field<double>::totalAllocations() == alloc,
          "warmed transform performed bulk Field transfers or allocated Fields");
  after_inverse.copyFrom(spectrum);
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
  scratch.copyFrom(inverse);
  double err = 0.0;
  for (std::size_t i = 0; i < scratch.size(); ++i) {
    const double diff = scratch.data()[i] - expected.data()[i];
    err += diff * diff;
  }
  require(std::sqrt(err / real_energy) < kRoundtripTolerance, "incorrect CUDA roundtrip");
}

// Byte-exact input preservation on the 1D line grid (Ny == Nz == 1, np == 1),
// the shape where heFFTe 2.4.1 r2c forward clobbers a live real input buffer
// (src/fft/AGENTS.md). Device counterpart of the host pin fft.r2c_input_preserved:
// the caller's bytes must survive forward AND the round trip must reproduce the
// ORIGINAL input, so a clobbered input cannot hide behind a self-consistent
// round trip.
void checkLineInputPreserved(FftKind kind) {
  constexpr auto host = FieldResidency::Host;
  constexpr auto cuda = FieldResidency::Cuda;
  const Shape shape{256, 1, 1};
  CudaFft fft(kind, shape, alouette::Runtime::mpiComm());
  const int width = kind == FftKind::R2C ? shape[0] / 2 + 1 : shape[0];
  const Shape spec{width, 1, 1};
  auto original = makeField<double>("line_original", shape, host);
  auto before = makeField<double>("line_before", shape, host);
  auto after = makeField<double>("line_after", shape, host);
  auto roundtrip = makeField<double>("line_roundtrip", shape, host);
  auto real = makeField<double>("line_input", shape, cuda);
  auto spectrum = makeField<Complex>("line_spectrum", spec, cuda);
  auto back = makeField<double>("line_back", shape, cuda);
  for (int x = 0; x < shape[0]; ++x) {
    original.host(x, 0, 0) = 0.25 + 0.5 * std::sin(2.0 * std::numbers::pi * x / shape[0]) +
                             (x % 3 == 0 ? 0.125 : -0.0625);
  }
  original.host(1, 0, 0) = -0.0;  // a signed zero must survive byte-exactly
  real.copyFrom(original);
  before.copyFrom(real);  // snapshot the exact device bytes BEFORE forward
  fft.forward(real, spectrum);
  after.copyFrom(real);
  require(std::memcmp(before.data(), after.data(), before.size() * sizeof(double)) == 0,
          "device forward mutated the 1D line input bytes");
  fft.inverse(spectrum, back);
  roundtrip.copyFrom(back);
  double err = 0.0;
  double energy = 0.0;
  for (std::size_t i = 0; i < before.size(); ++i) {
    const double diff = roundtrip.data()[i] - before.data()[i];
    err += diff * diff;
    energy += before.data()[i] * before.data()[i];
  }
  require(std::sqrt(err / energy) < kRoundtripTolerance,
          "1D line round trip disagrees with the ORIGINAL input");
}

// Batch parity: forwardBatchUnchecked / inverseBatchUnchecked must reproduce the
// per-field forward / inverse results and preserve every input byte. The field
// count exceeds one internal batch chunk, so the batched cuFFT path and the
// per-field fallback tail both run inside a single call.
void checkBatchParity() {
  constexpr auto host = FieldResidency::Host;
  constexpr auto cuda = FieldResidency::Cuda;
  const Shape shape{16, 4, 1};
  CudaFft fft(FftKind::R2C, shape, alouette::Runtime::mpiComm());
  const Shape spec{shape[0] / 2 + 1, shape[1], shape[2]};
  constexpr int kCount = 10;

  std::vector<std::unique_ptr<Field<double>>> host_in, before, in, ref_back, batch_back;
  std::vector<std::unique_ptr<Field<Complex>>> ref_spec, batch_spec;
  std::vector<const Field<double>*> in_ptrs(kCount, nullptr);
  std::vector<Field<Complex>*> batch_spec_ptrs(kCount, nullptr);
  std::vector<const Field<Complex>*> spec_ptrs(kCount, nullptr);
  std::vector<Field<double>*> batch_back_ptrs(kCount, nullptr);
  for (int c = 0; c < kCount; ++c) {
    auto h = std::make_unique<Field<double>>("batch_host_in", shape[0], shape[1], shape[2], host);
    for (int z = 0; z < shape[2]; ++z) {
      for (int y = 0; y < shape[1]; ++y) {
        for (int x = 0; x < shape[0]; ++x) {
          const std::size_t i = (static_cast<std::size_t>(z) * shape[1] + y) * shape[0] + x;
          h->host(x, y, z) = 0.2 + 0.05 * static_cast<double>(c) +
                             0.01 * static_cast<double>(i) +
                             ((i + static_cast<std::size_t>(c)) % 7 == 0 ? 0.5 : -0.125);
        }
      }
    }
    auto d = std::make_unique<Field<double>>("batch_in", shape[0], shape[1], shape[2], cuda);
    d->copyFrom(*h);
    auto b = std::make_unique<Field<double>>("batch_before", shape[0], shape[1], shape[2], host);
    b->copyFrom(*d);
    auto rs = std::make_unique<Field<Complex>>("batch_ref_spec", spec[0], spec[1], spec[2], cuda);
    fft.forward(*d, *rs);  // per-field reference transform
    auto bs = std::make_unique<Field<Complex>>("batch_spec", spec[0], spec[1], spec[2], cuda);
    auto rb = std::make_unique<Field<double>>("batch_ref_back", shape[0], shape[1], shape[2], cuda);
    auto bb = std::make_unique<Field<double>>("batch_back", shape[0], shape[1], shape[2], cuda);
    in_ptrs[c] = d.get();
    batch_spec_ptrs[c] = bs.get();
    spec_ptrs[c] = bs.get();
    batch_back_ptrs[c] = bb.get();
    host_in.push_back(std::move(h));
    before.push_back(std::move(b));
    in.push_back(std::move(d));
    ref_spec.push_back(std::move(rs));
    batch_spec.push_back(std::move(bs));
    ref_back.push_back(std::move(rb));
    batch_back.push_back(std::move(bb));
  }

  fft.forwardBatchUnchecked(in_ptrs, batch_spec_ptrs);

  for (int c = 0; c < kCount; ++c) {
    auto a = std::make_unique<Field<double>>("batch_after", shape[0], shape[1], shape[2], host);
    a->copyFrom(*in[c]);
    require(std::memcmp(before[c]->data(), a->data(), before[c]->size() * sizeof(double)) == 0,
            "device forwardBatch mutated an input field");
    auto href = std::make_unique<Field<Complex>>("batch_host_ref_spec", spec[0], spec[1], spec[2], host);
    auto hbatch = std::make_unique<Field<Complex>>("batch_host_spec", spec[0], spec[1], spec[2], host);
    href->copyFrom(*ref_spec[c]);
    hbatch->copyFrom(*batch_spec[c]);
    for (std::size_t i = 0; i < href->size(); ++i) {
      require(std::abs(hbatch->data()[i] - href->data()[i]) <=
                  kCoeffTolerance * std::max(1.0, std::abs(href->data()[i])),
              "device forwardBatch disagrees with per-field forward");
    }
  }

  for (int c = 0; c < kCount; ++c) {
    fft.inverse(*ref_spec[c], *ref_back[c]);
  }
  std::vector<std::unique_ptr<Field<Complex>>> spec_before;
  for (int c = 0; c < kCount; ++c) {
    auto s = std::make_unique<Field<Complex>>("batch_spec_before", spec[0], spec[1], spec[2], host);
    s->copyFrom(*batch_spec[c]);
    spec_before.push_back(std::move(s));
  }
  fft.inverseBatchUnchecked(spec_ptrs, batch_back_ptrs);

  for (int c = 0; c < kCount; ++c) {
    auto safter = std::make_unique<Field<Complex>>("batch_spec_after", spec[0], spec[1], spec[2], host);
    safter->copyFrom(*batch_spec[c]);
    require(std::memcmp(spec_before[c]->data(), safter->data(),
                        spec_before[c]->size() * sizeof(Complex)) == 0,
            "device inverseBatch mutated an input spectrum");
    auto href = std::make_unique<Field<double>>("batch_host_ref_back", shape[0], shape[1], shape[2], host);
    auto hbatch = std::make_unique<Field<double>>("batch_host_back", shape[0], shape[1], shape[2], host);
    href->copyFrom(*ref_back[c]);
    hbatch->copyFrom(*batch_back[c]);
    double err = 0.0;
    double energy = 0.0;
    double rt_err = 0.0;
    double rt_energy = 0.0;
    for (std::size_t i = 0; i < href->size(); ++i) {
      const double diff = hbatch->data()[i] - href->data()[i];
      err += diff * diff;
      energy += href->data()[i] * href->data()[i];
      const double rt_diff = href->data()[i] - host_in[c]->data()[i];
      rt_err += rt_diff * rt_diff;
      rt_energy += host_in[c]->data()[i] * host_in[c]->data()[i];
    }
    require(std::sqrt(err / std::max(energy, 1e-300)) < kCoeffTolerance,
            "device inverseBatch disagrees with per-field inverse");
    require(std::sqrt(rt_err / rt_energy) < kRoundtripTolerance,
            "per-field round trip inside the batch parity check failed");
  }
}
}  // namespace

/**
 * \brief Test both plans on line, asymmetric 2D and asymmetric 3D grids, plus the
 * 1D line-grid input-preservation pin and the batch-parity check.
 * \param argc Argument count forwarded to Runtime.
 * \param argv Argument vector forwarded to Runtime.
 * \return Zero on success.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  int result = 0;
  try {
    for (const auto kind : {FftKind::R2C, FftKind::C2C}) {
      for (const Shape shape : {Shape{8, 1, 1}, Shape{7, 5, 1}, Shape{8, 5, 3}}) {
        checkTransforms(kind, shape);
      }
      checkLineInputPreserved(kind);
    }
    checkBatchParity();
    std::cout << "PASS CUDA FFT Field contract\n";
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    result = 1;
  }
  alouette::Runtime::finalize();
  return result;
}
