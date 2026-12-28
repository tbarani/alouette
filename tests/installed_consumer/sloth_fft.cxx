// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file sloth_fft.cxx
 * \brief Installed-public-header FFT-1 consumer checks for SLOTH spectral operators.
 * \author Tommaso Barani
 */

#include "alouette/assembly/SpectralAssembly.h"
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/equations/Equation.h"
#include "alouette/equations/EquationSystem.h"
#include "alouette/equations/Recipes.h"
#include "alouette/fft/FieldFft.h"
#include "alouette/fft/SpectralOperators.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdio>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using alouette::Field;
using alouette::FftKind;
using alouette::FieldFft;
using alouette::SpectralFilter;
using alouette::SpectralOperators;
using Complex = std::complex<double>;

constexpr double kTwoPi = 2.0 * std::numbers::pi_v<double>;
constexpr double kTolerance = 2.0e-10;
constexpr double kAdjointTolerance = 2.0e-9;

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error("sloth_fft: " + message);
  }
}

double globalMax(double local, MPI_Comm comm) {
  double global = 0.0;
  MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_MAX, comm);
  return global;
}

template <typename T, typename Fn>
void fillField(Field<T>& field, const std::array<int, 3>& origin, Fn&& value) {
  T* data = field.hostData();
  std::size_t flat = 0;
  for (int k = 0; k < field.extent(2); ++k) {
    for (int j = 0; j < field.extent(1); ++j) {
      for (int i = 0; i < field.extent(0); ++i) {
        data[flat++] = value(origin[0] + i, origin[1] + j, origin[2] + k);
      }
    }
  }
}

template <typename T, typename Fn>
double fieldError(const Field<T>& field, const std::array<int, 3>& origin,
                  Fn&& expected, MPI_Comm comm) {
  const T* data = field.hostData();
  std::size_t flat = 0;
  double local = 0.0;
  for (int k = 0; k < field.extent(2); ++k) {
    for (int j = 0; j < field.extent(1); ++j) {
      for (int i = 0; i < field.extent(0); ++i) {
        const double error = std::abs(
            data[flat++] - expected(origin[0] + i, origin[1] + j, origin[2] + k));
        local = std::isfinite(error) ? std::max(local, error) : HUGE_VAL;
      }
    }
  }
  return globalMax(local, comm);
}

template <typename T, typename Fn>
void expectField(const Field<T>& field, const std::array<int, 3>& origin,
                 Fn&& expected, MPI_Comm comm, const std::string& label) {
  const double error = fieldError(field, origin, expected, comm);
  require(error <= kTolerance,
          label + " error " + std::to_string(error) + " exceeds tolerance");
}

template <typename T>
void expectZero(const Field<T>& field, const std::array<int, 3>& origin,
                MPI_Comm comm, const std::string& label) {
  expectField(field, origin, [](int, int, int) { return T{0.0}; }, comm, label);
}

template <typename T>
void expectUnchanged(const Field<T>& field, const std::vector<T>& expected,
                     MPI_Comm comm, const std::string& label) {
  require(field.size() == expected.size(), label + " size changed");
  const T* data = field.hostData();
  double local = 0.0;
  for (std::size_t i = 0; i < field.size(); ++i) {
    const double error = std::abs(data[i] - expected[i]);
    local = std::isfinite(error) ? std::max(local, error) : HUGE_VAL;
  }
  const double error = globalMax(local, comm);
  require(error == 0.0, label + " was modified by a read-only operation");
}

template <typename T>
void expectSame(const Field<T>& first, const Field<T>& second, MPI_Comm comm,
                const std::string& label) {
  require(first.shape3() == second.shape3(), label + " shape mismatch");
  const T* a = first.hostData();
  const T* b = second.hostData();
  double local = 0.0;
  for (std::size_t i = 0; i < first.size(); ++i) {
    const double error = std::abs(a[i] - b[i]);
    local = std::isfinite(error) ? std::max(local, error) : HUGE_VAL;
  }
  const double error = globalMax(local, comm);
  require(error <= kTolerance, label + " difference " + std::to_string(error));
}

double globalDot(const Field<double>& first, const Field<double>& second,
                 MPI_Comm comm) {
  const double* a = first.hostData();
  const double* b = second.hostData();
  double local = 0.0;
  for (std::size_t i = 0; i < first.size(); ++i) {
    local += a[i] * b[i];
  }
  double global = 0.0;
  MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM, comm);
  return global;
}

double globalDot(const std::array<const Field<double>*, 3>& first,
                 const std::array<const Field<double>*, 3>& second,
                 MPI_Comm comm) {
  double local = 0.0;
  for (int component = 0; component < 3; ++component) {
    const double* a = first[static_cast<std::size_t>(component)]->hostData();
    const double* b = second[static_cast<std::size_t>(component)]->hostData();
    const std::size_t count =
        first[static_cast<std::size_t>(component)]->size();
    for (std::size_t i = 0; i < count; ++i) {
      local += a[i] * b[i];
    }
  }
  double global = 0.0;
  MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM, comm);
  return global;
}

template <typename Fn>
void expectCollectiveFailure(Fn&& operation, MPI_Comm comm,
                             const std::string& label) {
  int local_failed = 0;
  try {
    operation();
  } catch (const std::exception&) {
    local_failed = 1;
  }
  int all_failed = 0;
  MPI_Allreduce(&local_failed, &all_failed, 1, MPI_INT, MPI_MIN, comm);
  require(all_failed == 1, label + " did not throw collectively on every rank");
}

int localIndex(int axis, int global_i, int global_j, int global_k) {
  return axis == 0 ? global_i : (axis == 1 ? global_j : global_k);
}

void testCutoffPredicate() {
  require(!SpectralOperators::twoThirdsRejects(3, 9),
          "odd cutoff mode must be retained");
  require(SpectralOperators::twoThirdsRejects(4, 9),
          "odd mode above cutoff must be rejected");
  require(!SpectralOperators::twoThirdsRejects(2, 8),
          "even cutoff mode must be retained");
  require(SpectralOperators::twoThirdsRejects(4, 8),
          "even negative Nyquist mode must be rejected");
  bool threw = false;
  try {
    static_cast<void>(SpectralOperators::twoThirdsRejects(9, 9));
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  require(threw, "invalid cutoff index must throw");
}

void testRebindOffsetContract() {
  const std::array<int, 3> shape{2, 2, 1};
  const std::array<int, 3> offsets{3, 4, 0};
  const std::size_t count = alouette::fieldElementCount(shape);
  std::vector<double> first(count, 1.0);
  std::vector<double> second(count, 2.0);
  Field<double> field("sloth_rebind", shape[0], shape[1], shape[2]);

  field.rebind(alouette::FieldBinding::contiguous(
      "sloth_rebind", first.data(), shape, offsets,
      alouette::FieldAccessMode::ReadWrite));
  require(field.isBorrowed() && field.offsets() == offsets &&
              field.hostData() == first.data(),
          "initial owning-to-borrowed solver binding failed");

  field.rebind(alouette::FieldBinding::contiguous(
      "sloth_rebind", second.data(), shape, offsets,
      alouette::FieldAccessMode::ReadWrite));
  require(field.hostData() == second.data() && field.offsets() == offsets,
          "same-offset borrowed rebind did not replace the buffer");

  auto shifted_offsets = offsets;
  shifted_offsets[0] += 1;
  bool threw = false;
  try {
    field.rebind(alouette::FieldBinding::contiguous(
        "sloth_rebind", first.data(), shape, shifted_offsets,
        alouette::FieldAccessMode::ReadWrite));
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  require(threw, "borrowed rebind changed global offsets");
  require(field.hostData() == second.data() && field.offsets() == offsets,
          "rejected borrowed rebind modified the current binding");
}

void runSuite(FftKind kind, const std::array<int, 3>& shape,
              const std::array<double, 3>& lengths, MPI_Comm comm, int rank) {
  FieldFft plan(kind, shape, alouette::Runtime::mpiComm(),
                alouette::ExecutionKind::Host);
  SpectralOperators operators(plan, lengths);
  require(&operators.plan() == &plan, "operator facade replaced the existing plan");
  require(operators.globalShape() == shape, "global shape accessor mismatch");
  require(operators.lengths() == lengths, "physical lengths accessor mismatch");

  const auto real_shape = plan.realShape();
  const auto spectral_shape = plan.spectralShape();
  const auto origin = plan.origin();
  const std::size_t spectral_count =
      static_cast<std::size_t>(spectral_shape[0]) *
      static_cast<std::size_t>(spectral_shape[1]) *
      static_cast<std::size_t>(spectral_shape[2]);
  require(operators.scratchBytes() == 2 * spectral_count * sizeof(Complex),
          "exclusive scratch size mismatch");

  Field<double> a("sloth_a", real_shape[0], real_shape[1], real_shape[2]);
  Field<double> gx("sloth_gx", real_shape[0], real_shape[1], real_shape[2]);
  Field<double> gy("sloth_gy", real_shape[0], real_shape[1], real_shape[2]);
  Field<double> gz("sloth_gz", real_shape[0], real_shape[1], real_shape[2]);
  Field<double> vx("sloth_vx", real_shape[0], real_shape[1], real_shape[2]);
  Field<double> vy("sloth_vy", real_shape[0], real_shape[1], real_shape[2]);
  Field<double> vz("sloth_vz", real_shape[0], real_shape[1], real_shape[2]);
  Field<double> out("sloth_out", real_shape[0], real_shape[1], real_shape[2]);
  Field<double> filtered("sloth_filtered", real_shape[0], real_shape[1], real_shape[2]);
  Field<double> div("sloth_div", real_shape[0], real_shape[1], real_shape[2]);
  Field<Complex> spectrum("sloth_spectrum", spectral_shape[0], spectral_shape[1],
                          spectral_shape[2]);
  Field<Complex> filtered_spectrum("sloth_filtered_spectrum", spectral_shape[0],
                                   spectral_shape[1], spectral_shape[2]);

  // Constants: all derivatives vanish and both filter entry points preserve the mode.
  fillField(a, origin, [](int, int, int) { return 1.25; });
  const std::vector<double> constant_before(a.hostData(), a.hostData() + a.size());
  operators.gradient(a, gx, gy, gz);
  expectZero(gx, origin, comm, "constant gradient x");
  expectZero(gy, origin, comm, "constant gradient y");
  expectZero(gz, origin, comm, "constant gradient z");
  operators.laplacian(a, out);
  expectZero(out, origin, comm, "constant Laplacian");
  operators.divergence(gx, gy, gz, div);
  expectZero(div, origin, comm, "constant divergence");
  operators.filter(a, filtered);
  expectField(filtered, origin, [](int, int, int) { return 1.25; }, comm,
              "constant real filter");
  expectUnchanged(a, constant_before, comm, "constant input");
  plan.forward(a, spectrum);
  const std::vector<Complex> spectrum_before(spectrum.hostData(),
                                             spectrum.hostData() + spectrum.size());
  operators.filterSpectrum(spectrum, filtered_spectrum);
  expectUnchanged(spectrum, spectrum_before, comm, "spectral filter input");
  plan.inverse(filtered_spectrum, filtered);
  expectField(filtered, origin, [](int, int, int) { return 1.25; }, comm,
              "constant spectral filter");

  // Independent analytic mixed-mode reference with non-unit physical lengths.
  const std::array<int, 3> modes{1, 1, shape[2] > 1 ? 1 : 0};
  const std::array<double, 3> amplitudes{0.4, 0.25, 0.2};
  const std::array<double, 3> phases{0.2, -0.1, 0.3};
  const auto angle = [&](int axis, int global_i, int global_j, int global_k) {
    const int index = localIndex(axis, global_i, global_j, global_k);
    return kTwoPi * modes[static_cast<std::size_t>(axis)] * index /
               shape[static_cast<std::size_t>(axis)] +
           phases[static_cast<std::size_t>(axis)];
  };
  const auto term = [&](int axis, int global_i, int global_j, int global_k) {
    if (modes[static_cast<std::size_t>(axis)] == 0) return 0.0;
    const double value = angle(axis, global_i, global_j, global_k);
    return amplitudes[static_cast<std::size_t>(axis)] *
           (axis == 1 ? std::sin(value) : std::cos(value));
  };
  const auto analytic_value = [&](int global_i, int global_j, int global_k) {
    return 0.6 + term(0, global_i, global_j, global_k) +
           term(1, global_i, global_j, global_k) +
           term(2, global_i, global_j, global_k);
  };
  const auto analytic_derivative = [&](int axis, int global_i, int global_j,
                                       int global_k) {
    const int mode = modes[static_cast<std::size_t>(axis)];
    if (mode == 0) return 0.0;
    const double k = kTwoPi * mode / lengths[static_cast<std::size_t>(axis)];
    const double value = angle(axis, global_i, global_j, global_k);
    return axis == 1
               ? amplitudes[static_cast<std::size_t>(axis)] * k * std::cos(value)
               : -amplitudes[static_cast<std::size_t>(axis)] * k * std::sin(value);
  };
  const auto analytic_laplacian = [&](int global_i, int global_j, int global_k) {
    double result = 0.0;
    for (int axis = 0; axis < 3; ++axis) {
      const int mode = modes[static_cast<std::size_t>(axis)];
      if (mode == 0) continue;
      const double k = kTwoPi * mode / lengths[static_cast<std::size_t>(axis)];
      result -= k * k * term(axis, global_i, global_j, global_k);
    }
    return result;
  };

  fillField(a, origin, analytic_value);
  const std::vector<double> analytic_before(a.hostData(), a.hostData() + a.size());
  operators.gradient(a, gx, gy, gz);
  expectField(gx, origin,
              [&](int i, int j, int k) { return analytic_derivative(0, i, j, k); },
              comm, "analytic gradient x");
  expectField(gy, origin,
              [&](int i, int j, int k) { return analytic_derivative(1, i, j, k); },
              comm, "analytic gradient y");
  expectField(gz, origin,
              [&](int i, int j, int k) { return analytic_derivative(2, i, j, k); },
              comm, "analytic gradient z");
  operators.laplacian(a, out);
  expectField(out, origin, analytic_laplacian, comm, "analytic Laplacian");
  operators.divergence(gx, gy, gz, div);
  expectField(div, origin, analytic_laplacian, comm, "divergence of analytic gradient");
  expectUnchanged(a, analytic_before, comm, "analytic input");

  // Even-axis Nyquist modes: first derivative zero, real -k^2 Laplacian retained.
  for (int axis = 0; axis < 3; ++axis) {
    const int extent = shape[static_cast<std::size_t>(axis)];
    if (extent % 2 != 0) continue;
    const int mode = extent / 2;
    const auto nyquist_value = [&](int global_i, int global_j, int global_k) {
      const int index = localIndex(axis, global_i, global_j, global_k);
      return std::cos(kTwoPi * mode * index / extent);
    };
    fillField(a, origin, nyquist_value);
    const std::vector<double> nyquist_before(a.hostData(), a.hostData() + a.size());
    operators.gradient(a, gx, gy, gz);
    expectZero(gx, origin, comm, "Nyquist gradient x");
    expectZero(gy, origin, comm, "Nyquist gradient y");
    expectZero(gz, origin, comm, "Nyquist gradient z");
    const double k = kTwoPi * mode / lengths[static_cast<std::size_t>(axis)];
    operators.laplacian(a, out);
    expectField(out, origin,
                [&](int i, int j, int k_index) {
                  return -k * k * nyquist_value(i, j, k_index);
                },
                comm, "Nyquist Laplacian");
    operators.filter(a, filtered);
    expectZero(filtered, origin, comm, "Nyquist filter");
    expectUnchanged(a, nyquist_before, comm, "Nyquist input");
  }

  // Both sides of floor(N/3), on every nontrivial axis and for both FFT kinds.
  for (int axis = 0; axis < 3; ++axis) {
    const int extent = shape[static_cast<std::size_t>(axis)];
    if (extent < 4) continue;
    const int edge = extent / 3;
    for (const int mode : {edge, edge + 1}) {
      const bool retained = mode == edge;
      const auto cutoff_value = [&](int global_i, int global_j, int global_k) {
        const int index = localIndex(axis, global_i, global_j, global_k);
        return std::cos(kTwoPi * mode * index / extent + 0.15);
      };
      const auto cutoff_derivative = [&](int global_i, int global_j, int global_k) {
        const int index = localIndex(axis, global_i, global_j, global_k);
        const double k = kTwoPi * mode / lengths[static_cast<std::size_t>(axis)];
        return -k * std::sin(kTwoPi * mode * index / extent + 0.15);
      };
      fillField(a, origin, cutoff_value);
      operators.filter(a, filtered);
      expectField(filtered, origin,
                  [&](int i, int j, int k) {
                    return retained ? cutoff_value(i, j, k) : 0.0;
                  },
                  comm, "cutoff real filter");
      const double k = kTwoPi * mode / lengths[static_cast<std::size_t>(axis)];
      operators.laplacian(a, out, SpectralFilter::TwoThirds);
      expectField(out, origin,
                  [&](int i, int j, int k_index) {
                    return retained ? -k * k * cutoff_value(i, j, k_index) : 0.0;
                  },
                  comm, "cutoff filtered Laplacian");
      if (axis == 0) {
        operators.gradient(a, gx, gy, gz, SpectralFilter::TwoThirds);
        expectField(gx, origin,
                    [&](int i, int j, int k_index) {
                      return retained ? cutoff_derivative(i, j, k_index) : 0.0;
                    },
                    comm, "cutoff filtered gradient");
        expectZero(gy, origin, comm, "cutoff filtered gradient y");
        expectZero(gz, origin, comm, "cutoff filtered gradient z");
        fillField(vx, origin, cutoff_value);
        fillField(vy, origin, [](int, int, int) { return 0.0; });
        fillField(vz, origin, [](int, int, int) { return 0.0; });
        operators.divergence(vx, vy, vz, div, SpectralFilter::TwoThirds);
        expectField(div, origin,
                    [&](int i, int j, int k_index) {
                      return retained ? cutoff_derivative(i, j, k_index) : 0.0;
                    },
                    comm, "cutoff filtered divergence");
      }
    }
  }

  // Discrete adjoint <grad a, v> = -<a, div v>, including even Nyquist content.
  fillField(a, origin, [&](int global_i, int global_j, int global_k) {
    double value = analytic_value(global_i, global_j, global_k);
    for (int axis = 0; axis < 3; ++axis) {
      const int extent = shape[static_cast<std::size_t>(axis)];
      if (extent % 2 == 0) {
        const int index = localIndex(axis, global_i, global_j, global_k);
        value += 0.07 * static_cast<double>(axis + 1) *
                 std::cos(kTwoPi * (extent / 2) * index / extent);
      }
    }
    return value;
  });
  fillField(vx, origin, [&](int global_i, int global_j, int) {
    return std::sin(kTwoPi * global_i / shape[0]) +
           0.3 * std::cos(kTwoPi * global_j / shape[1]) +
           (shape[0] % 2 == 0 ? 0.2 * std::cos(std::numbers::pi_v<double> * global_i) : 0.0);
  });
  fillField(vy, origin, [&](int, int global_j, int global_k) {
    return std::cos(kTwoPi * global_j / shape[1]) -
           0.2 * std::sin(kTwoPi * global_k / shape[2]);
  });
  fillField(vz, origin, [&](int global_i, int, int global_k) {
    return 0.4 * std::cos(kTwoPi * global_i / shape[0]) +
           0.1 * std::sin(kTwoPi * global_k / shape[2]);
  });
  operators.gradient(a, gx, gy, gz);
  operators.divergence(vx, vy, vz, div);
  const std::array<const Field<double>*, 3> gradient_fields{&gx, &gy, &gz};
  const std::array<const Field<double>*, 3> vector_fields{&vx, &vy, &vz};
  const double left = globalDot(gradient_fields, vector_fields, comm);
  const double right = globalDot(a, div, comm);
  const double adjoint_scale = std::max({1.0, std::abs(left), std::abs(right)});
  require(std::abs(left + right) <= kAdjointTolerance * adjoint_scale,
          "gradient/divergence adjoint identity failed");

  // Spectral and real filter entry points agree and preserve their inputs.
  fillField(a, origin, analytic_value);
  plan.forward(a, spectrum);
  const std::vector<Complex> reusable_spectrum(spectrum.hostData(),
                                               spectrum.hostData() + spectrum.size());
  operators.filterSpectrum(spectrum, filtered_spectrum);
  plan.inverse(filtered_spectrum, out);
  operators.filter(a, filtered);
  expectSame(out, filtered, comm, "real/spectral filter equivalence");
  expectUnchanged(spectrum, reusable_spectrum, comm, "reused spectral input");

  // Repeated evaluations reuse the plan and both exclusive scratch allocations.
  const std::size_t real_allocations = Field<double>::totalAllocations();
  const std::size_t complex_allocations = Field<Complex>::totalAllocations();
  const std::size_t plan_bytes = plan.workspaceBytes();
  const std::size_t scratch_bytes = operators.scratchBytes();
  for (int repeat = 0; repeat < 2; ++repeat) {
    operators.gradient(a, gx, gy, gz);
    operators.divergence(vx, vy, vz, div);
    operators.laplacian(a, out);
    operators.filter(a, filtered);
    operators.filterSpectrum(spectrum, filtered_spectrum);
  }
  require(Field<double>::totalAllocations() == real_allocations,
          "repeated real operations allocated a Field");
  require(Field<Complex>::totalAllocations() == complex_allocations,
          "repeated spectral operations allocated a Field");
  require(plan.workspaceBytes() == plan_bytes && operators.scratchBytes() == scratch_bytes,
          "repeated operations changed workspace ownership");
  require(&operators.plan() == &plan, "repeated operations created a replacement plan");

  // Rank-local bad operands and selections must fail on every rank before an FFT.
  Field<double> wrong("sloth_wrong", rank == 0 ? real_shape[0] + 1 : real_shape[0],
                      real_shape[1], real_shape[2]);
  expectCollectiveFailure(
      [&] {
        const Field<double>& input = rank == 0 ? wrong : a;
        operators.laplacian(input, out);
      },
      comm, "rank-local shape mismatch");
  if (shape[2] == 1) {
    expectCollectiveFailure(
        [&] {
          const Field<double>& z_input = rank == 0 ? wrong : vz;
          operators.divergence(vx, vy, z_input, div);
        },
        comm, "2D divergence z input validation");
  }
  expectCollectiveFailure(
      [&] { operators.laplacian(a, rank == 0 ? a : out); }, comm,
      "rank-local input/output alias");
  std::vector<double> offset_storage(a.size() + 1, 0.0);
  Field<double> offset_input{alouette::FieldBinding::contiguous(
      "sloth_offset_input", offset_storage.data(), real_shape, origin)};
  Field<double> offset_output{alouette::FieldBinding::contiguous(
      "sloth_offset_output", offset_storage.data() + 1, real_shape, origin,
      alouette::FieldAccessMode::ReadWrite)};
  expectCollectiveFailure(
      [&] {
        const Field<double>& input = rank == 0 ? offset_input : a;
        Field<double>& output = rank == 0 ? offset_output : out;
        operators.laplacian(input, output);
      },
      comm, "rank-local offset partial alias");
  std::vector<Complex> ro_spectral_storage(spectrum.size());
  Field<Complex> ro_spectrum{alouette::FieldBinding::contiguous(
      "sloth_ro_spectrum", ro_spectral_storage.data(), spectral_shape, origin,
      alouette::FieldAccessMode::ReadOnly,
      alouette::FieldScalarType::ComplexFloat64)};
  expectCollectiveFailure(
      [&] {
        Field<Complex>& output = rank == 0 ? ro_spectrum : spectrum;
        plan.forward(a, output);
      },
      comm, "rank-local RO forward output");
  std::vector<double> ro_real_storage(out.size());
  Field<double> ro_real{alouette::FieldBinding::contiguous(
      "sloth_ro_real", ro_real_storage.data(), real_shape, origin,
      alouette::FieldAccessMode::ReadOnly)};
  expectCollectiveFailure(
      [&] {
        Field<double>& output = rank == 0 ? ro_real : out;
        plan.inverse(spectrum, output);
      },
      comm, "rank-local RO inverse output");
  const SpectralFilter bad_filter =
      rank == 0 ? static_cast<SpectralFilter>(99) : SpectralFilter::None;
  expectCollectiveFailure(
      [&] { operators.laplacian(a, out, bad_filter); }, comm,
      "rank-local filter mismatch");
  auto bad_lengths = lengths;
  if (rank == 0) bad_lengths[0] = -1.0;
  expectCollectiveFailure(
      [&] { SpectralOperators invalid(plan, bad_lengths); }, comm,
      "rank-local physical lengths");

  FieldFft rank_local_plan(kind, shape, alouette::Runtime::mpiComm(),
                           alouette::ExecutionKind::Host);
  std::optional<FieldFft> moved_plan;
  SpectralOperators rank_local_operators(rank_local_plan, lengths);
  if (rank == 0) {
    moved_plan.emplace(std::move(rank_local_plan));
  }
  require(rank_local_plan.valid() == (rank != 0),
          "moved-from plan validity mismatch");
  expectCollectiveFailure(
      [&] { SpectralOperators invalid(rank_local_plan, lengths); }, comm,
      "rank-local moved-from plan setup");
  expectCollectiveFailure(
      [&] { rank_local_operators.laplacian(a, out); }, comm,
      "rank-local moved-from plan transform");

  // A valid collective call still succeeds after all coordinated refusals.
  operators.laplacian(a, out);
  expectField(out, origin, analytic_laplacian, comm, "post-failure reusable plan");
}

void runLiveSolverSuite(FftKind kind, MPI_Comm comm) {
  constexpr int nx = 8;
  constexpr int ny = 8;
  const std::array<int, 3> shape{nx, ny, 1};
  const std::array<double, 3> lengths{2.3, 3.1, 1.0};
  alouette::SpectralGrid grid(nx, ny, lengths[0], lengths[1]);
  alouette::EquationSystem system("sloth_fft_live");
  system.addField("phi", alouette::FieldLayout::Conserved, 1.0, 0.125)
      .addBulkEnergy(alouette::doubleWellSymmetric("f", "phi", 1.0))
      .addEquation(alouette::cahnHilliard("phi", 1.0, 0.125, "f"));
  auto model = alouette::assembleSpectral(system);
  alouette::StabilizedSemiImplicit solver(grid, *model, 0.01,
                                           alouette::Runtime::mpiComm(), kind);

  const auto real_shape = solver.localShape();
  const auto spectral_shape =
      kind == FftKind::R2C
          ? std::array<int, 3>{shape[0] / 2 + 1, real_shape[1], real_shape[2]}
          : real_shape;
  const std::array<int, 3> origin{solver.grid().ox0, solver.grid().oy0,
                                  solver.grid().oz0};
  auto& operators = solver.spectralOperators();
  require(operators.plan().globalShape() == shape,
          "live solver operator global shape mismatch");
  require(operators.plan().realShape() == real_shape,
          "live solver operator real layout is not the solver pencil");
  require(operators.plan().spectralShape() == spectral_shape,
          "live solver operator spectral layout is not the solver outbox");
  require(operators.plan().origin() == origin,
          "live solver operator origin is not the solver grid origin");
  require(operators.lengths() == lengths,
          "live solver operator physical lengths mismatch");
  const auto& const_solver = solver;
  require(&const_solver.spectralOperators() == &operators,
          "const and mutable live solver accessors returned different facades");

  Field<double> gx("sloth_live_gx", real_shape[0], real_shape[1], real_shape[2]);
  Field<double> gy("sloth_live_gy", real_shape[0], real_shape[1], real_shape[2]);
  Field<double> gz("sloth_live_gz", real_shape[0], real_shape[1], real_shape[2]);
  Field<double> mu("sloth_live_mu", real_shape[0], real_shape[1], real_shape[2]);

  // SLOTH line 2584: a live solver field, without dealiasing.
  auto& input = solver.field(0);
  const auto value = [](int global_i, int global_j, int) {
    return 0.3 + 0.4 * std::cos(kTwoPi * global_i / nx + 0.2) +
           0.2 * std::sin(kTwoPi * global_j / ny - 0.1);
  };
  fillField(input, origin, value);
  const std::vector<double> input_before(input.hostData(),
                                         input.hostData() + input.size());
  operators.gradient(input, gx, gy, gz);
  expectField(gx, origin,
              [](int global_i, int, int) {
                return -0.4 * (kTwoPi / 2.3) *
                       std::sin(kTwoPi * global_i / nx + 0.2);
              },
              comm, "live solver field gradient x");
  expectField(gy, origin,
              [](int, int global_j, int) {
                return 0.2 * (kTwoPi / 3.1) *
                       std::cos(kTwoPi * global_j / ny - 0.1);
              },
              comm, "live solver field gradient y");
  expectZero(gz, origin, comm, "live solver field gradient z");
  expectUnchanged(input, input_before, comm, "live solver field input");

  // SLOTH line 1826: an auxiliary slab with the configured two-thirds filter.
  fillField(mu, origin, [](int global_i, int, int) {
    return std::cos(kTwoPi * 3 * global_i / nx + 0.15);
  });
  operators.gradient(mu, gx, gy, gz, SpectralFilter::TwoThirds);
  expectZero(gx, origin, comm, "live auxiliary rejected gradient x");
  expectZero(gy, origin, comm, "live auxiliary rejected gradient y");
  expectZero(gz, origin, comm, "live auxiliary rejected gradient z");
  fillField(mu, origin, [](int global_i, int, int) {
    return std::cos(kTwoPi * 2 * global_i / nx + 0.15);
  });
  operators.gradient(mu, gx, gy, gz, SpectralFilter::TwoThirds);
  expectField(gx, origin,
              [](int global_i, int, int) {
                return -(kTwoPi * 2 / 2.3) *
                       std::sin(kTwoPi * 2 * global_i / nx + 0.15);
              },
              comm, "live auxiliary cutoff gradient x");
  expectZero(gy, origin, comm, "live auxiliary cutoff gradient y");
  expectZero(gz, origin, comm, "live auxiliary cutoff gradient z");

  const std::size_t real_allocations = Field<double>::totalAllocations();
  const std::size_t complex_allocations = Field<Complex>::totalAllocations();
  auto& repeated = solver.spectralOperators();
  require(&repeated == &operators, "live solver accessor rebuilt its facade");
  operators.gradient(input, gx, gy, gz);
  operators.gradient(mu, gx, gy, gz, SpectralFilter::TwoThirds);
  require(Field<double>::totalAllocations() == real_allocations,
          "live solver repeated gradient allocated a real Field");
  require(Field<Complex>::totalAllocations() == complex_allocations,
          "live solver repeated gradient allocated a spectral Field");
}

}  // namespace

/**
 * \brief Run 2D odd/even suites before 3D for R2C and C2C on the current MPI size.
 * \param argc Process argument count.
 * \param argv Process argument vector.
 * \return Zero when every installed-consumer check passes.
 */
int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank = 0;
  int ranks = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  alouette::Runtime::init(argc, argv);
  int rc = 0;
  {
    try {
      testCutoffPredicate();
      testRebindOffsetContract();
      for (const FftKind kind : {FftKind::R2C, FftKind::C2C}) {
        runSuite(kind, {9, 9, 1}, {2.3, 3.1, 1.0}, MPI_COMM_WORLD, rank);
        runSuite(kind, {8, 8, 1}, {2.3, 3.1, 1.0}, MPI_COMM_WORLD, rank);
        runLiveSolverSuite(kind, MPI_COMM_WORLD);
        runSuite(kind, {7, 8, 5}, {2.3, 3.1, 1.7}, MPI_COMM_WORLD, rank);
      }
      if (rank == 0) {
        std::printf("PASS: embedding.fft (np=%d, R2C+C2C+live, tol=%.1e, adjoint=%.1e)\n",
                    ranks, kTolerance, kAdjointTolerance);
      }
    } catch (const std::exception& error) {
      std::fprintf(stderr, "FAIL [rank %d]: %s\n", rank, error.what());
      rc = 1;
    }
  }
  alouette::Runtime::finalize();
  MPI_Finalize();
  return rc;
}
