// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file test_gpu_host_default.cxx
 * \brief Verify host field ownership and solver defaults in a CUDA-capable build.
 * \author Tommaso Barani
 */
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/time/StabilizedSemiImplicit.h"
#include "free_energy_registry.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <complex>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace {
void require(const bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

template <class T>
T valueAt(const int i, const int j, const int k) {
  const double code = i + 10 * j + 100 * k;
  if constexpr (std::is_same_v<T, std::complex<double>>) {
    return {code, -2.0 * code - 0.25};
  } else {
    return code;
  }
}

template <class T>
void checkField(const int nz) {
  using alouette::Field;
  const auto live_before = Field<T>::liveAllocations();
  {
    Field<T> field("host_default", 7, 5, nz);
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < 5; ++j) {
        for (int i = 0; i < 7; ++i) {
          field.host(i, j, k) = valueAt<T>(i, j, k);
        }
      }
    }
    const Field<T>& original = field;
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < 5; ++j) {
        for (int i = 0; i < 7; ++i) {
          require(original.data()[i + 7 * (j + 5 * k)] ==
                      valueAt<T>(i, j, k),
                  "asymmetric x-fastest host layout changed");
        }
      }
    }
    Field<T> copy(original);
    require(copy.hostData() != original.hostData(), "copy aliases source");
    copy.host(0, 0, 0) = T(-1);
    require(original.host(0, 0, 0) == valueAt<T>(0, 0, 0), "copy changed source");
    const auto allocations = Field<T>::totalAllocations();
    // Indirect self-assignment exercises the runtime path without compiler
    // self-assignment diagnostics.
    const Field<T>* same = &copy;
    copy = *same;
    require(Field<T>::totalAllocations() == allocations,
            "self-assignment allocated storage");
    const T* pointer = copy.hostData();
    Field<T> moved(std::move(copy));
    require(moved.hostData() == pointer, "move did not transfer ownership");
    require(Field<T>::totalAllocations() == allocations, "move allocated storage");
    Field<T> assigned("assigned", 1, 1);
    assigned = original;
    require(assigned.shape3() == original.shape3() &&
                assigned.host(6, 4, nz - 1) == valueAt<T>(6, 4, nz - 1),
            "copy assignment lost shape/content");
    Field<T> empty("empty", 7, 0, nz);
    require(empty.size() == 0 && empty.extent(1) == 0, "empty field contract changed");
    bool refused = false;
    try {
      Field<T> invalid("negative", 7, -1, nz);
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    require(refused, "negative extent was accepted");
  }
  require(Field<T>::liveAllocations() == live_before, "host field storage leaked");
}

void checkSolver(const int nz, const alouette::FftKind kind) {
  using namespace alouette;
  constexpr double kInitial = 0.3;
  constexpr double kConstantTolerance = 1e-14;
  auto model = generated::makeModel("spinodal_ch");
  const SpectralGrid grid(8, 6, nz, 8.0, 6.0, 4.0);
  StabilizedSemiImplicit solver(grid, *model, 0.01, nullptr, kind);
  require(solver.execution() == ExecutionKind::Host, "default solver chose CUDA");
#ifndef ALOUETTE_HAVE_GPU
  bool refused = false;
  try {
    StabilizedSemiImplicit unsupported(grid, *model, 0.01, nullptr, kind, ExecutionKind::Cuda);
  } catch (const std::invalid_argument& error) {
    refused = std::string(error.what()).find("ALOUETTE_WITH_GPU=ON") != std::string::npos;
  }
  require(refused, "CUDA-only execution did not refuse in a CPU build");
#endif
  auto& field = solver.field(0);
  for (std::size_t i = 0; i < field.size(); ++i) {
    field.hostData()[i] = kInitial;
  }
  solver.step();
  for (std::size_t i = 0; i < field.size(); ++i) {
    require(std::abs(field.hostData()[i] - kInitial) <= kConstantTolerance,
            "default host solver changed uniform conserved state");
  }
  const auto manifest = nlohmann::json::parse(solver.runManifest());
  const auto space = manifest["runtime"]["execution_space"].get<std::string>();
  require(space == "OpenMP" || space == "Serial" || space == "Threads",
          "default host solver is advertised as a device execution space");
  require(manifest["runtime"]["execution"] == "host" &&
          manifest["runtime"]["field_residency"] == "host",
          "default host solver must report host execution and field residency");
  require(manifest["fft"]["implementation"] == "heffte_fftw",
          "default FFT backend changed");
}
}  // namespace

/**
 * \brief Exercise public host APIs with the GPU build option enabled.
 * \param argc Arguments forwarded to Runtime.
 * \param argv Arguments forwarded to Runtime.
 * \return Zero on correct storage, solver results and execution provenance.
 */
int main(int argc, char** argv) {
  bool initialized = false;
  int result = EXIT_SUCCESS;
  try {
    alouette::Runtime::init(argc, argv);
    initialized = true;
    for (const int nz : {1, 3}) {
      checkField<double>(nz);
      checkField<std::complex<double>>(nz);
      checkSolver(nz, alouette::FftKind::C2C);
      checkSolver(nz, alouette::FftKind::R2C);
    }
    std::cout << "PASS host storage/solver defaults in "
#ifdef ALOUETTE_HAVE_GPU
                 "CUDA-capable"
#else
                 "Host"
#endif
                 " build\n";
  } catch (const std::exception& error) {
    std::cerr << "FAIL host default: " << error.what() << '\n';
    result = EXIT_FAILURE;
  }
  if (initialized) alouette::Runtime::finalize();
  return result;
}
