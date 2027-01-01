// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file SpectralOperators.cxx
 * \brief Host spectral operators with collective validation and reusable exclusive scratch.
 * \author Tommaso Barani
 */
#include "alouette/fft/SpectralOperators.h"

#include "core/MpiComm.h"
#include "alouette/core/Collective.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <string>

namespace alouette {
namespace {

using Complex = std::complex<double>;
constexpr double kTwoPi = 2.0 * std::numbers::pi_v<double>;

int signedMode(int index, int extent) noexcept {
  return index < extent / 2 + extent % 2 ? index : index - extent;
}

bool rejectedUnchecked(int index, int extent) noexcept {
  const int mode = signedMode(index, extent);
  const int edge = extent / 3;
  return mode < -edge || mode > edge;
}

bool rejectedHalfBandUnchecked(int index, int extent) noexcept {
  if (extent <= 1) return false;
  const int mode = signedMode(index, extent);
  const int edge = (extent - 1) / 4;
  return mode < -edge || mode > edge;
}

bool rejectedMode(int global_i, int global_j, int global_k,
                  const std::array<int, 3>& global_shape,
                  SpectralFilter filter_selection) noexcept {
  if (filter_selection == SpectralFilter::TwoThirds) {
    return rejectedUnchecked(global_i, global_shape[0]) ||
           rejectedUnchecked(global_j, global_shape[1]) ||
           rejectedUnchecked(global_k, global_shape[2]);
  }
  if (filter_selection == SpectralFilter::HalfBand) {
    return rejectedHalfBandUnchecked(global_i, global_shape[0]) ||
           rejectedHalfBandUnchecked(global_j, global_shape[1]) ||
           rejectedHalfBandUnchecked(global_k, global_shape[2]);
  }
  return false;
}

double waveNumber(int index, int extent, double length) noexcept {
  return kTwoPi * static_cast<double>(signedMode(index, extent)) / length;
}

bool isNyquist(int index, int extent) noexcept {
  return extent % 2 == 0 && index == extent / 2;
}

int axisIndex(int axis, int global_i, int global_j, int global_k) noexcept {
  return axis == 0 ? global_i : (axis == 1 ? global_j : global_k);
}

template <typename Fn>
void spectralLoop(const std::array<int, 3>& shape,
                  const std::array<int, 3>& origin, Fn&& fn) {
  for (int k = 0; k < shape[2]; ++k) {
    for (int j = 0; j < shape[1]; ++j) {
      for (int i = 0; i < shape[0]; ++i) {
        const std::size_t flat =
            (static_cast<std::size_t>(k) * static_cast<std::size_t>(shape[1]) +
             static_cast<std::size_t>(j)) *
                static_cast<std::size_t>(shape[0]) +
            static_cast<std::size_t>(i);
        fn(flat, origin[0] + i, origin[1] + j, origin[2] + k);
      }
    }
  }
}

void validateFilter(SpectralFilter filter_selection) {
  switch (filter_selection) {
    case SpectralFilter::None:
    case SpectralFilter::TwoThirds:
    case SpectralFilter::HalfBand:
      return;
    default:
      throw std::invalid_argument("SpectralOperators: unknown filter selection");
  }
}

void validatePlan(const FieldFft& plan) {
  if (!plan.valid()) {
    throw std::logic_error("SpectralOperators: moved-from FFT plan");
  }
}

int broadcastFilter(void* mpi_comm, SpectralFilter filter_selection) {
  int root = static_cast<int>(filter_selection);
  MPI_Bcast(&root, 1, MPI_INT, 0, core::toMpiComm(mpi_comm));
  return root;
}

void validateFilterAgreement(SpectralFilter filter_selection, int root) {
  if (static_cast<int>(filter_selection) != root) {
    throw std::invalid_argument("SpectralOperators: ranks disagree on filter selection");
  }
  validateFilter(filter_selection);
}

template <typename T>
void checkLayout(const Field<T>& field, const std::array<int, 3>& shape,
                 const char* label) {
  if (field.shape3() != shape) {
    throw std::invalid_argument(std::string("SpectralOperators: ") + label +
                                " local shape does not match the plan");
  }
  if (field.residency() != FieldResidency::Host) {
    throw std::invalid_argument(std::string("SpectralOperators: ") + label +
                                " must be Host-resident");
  }
}

template <typename T>
const T* inputData(const Field<T>& field, const std::array<int, 3>& shape,
                   const char* label) {
  checkLayout(field, shape, label);
  return field.hostData();
}

template <typename T>
T* outputData(Field<T>& field, const std::array<int, 3>& shape, const char* label) {
  checkLayout(field, shape, label);
  return field.hostData();
}

struct ByteRange {
  std::uintptr_t begin;
  std::uintptr_t end;
};

template <typename T>
ByteRange accessedBytes(const Field<T>& field) {
  if (field.size() > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
    throw std::invalid_argument("SpectralOperators: field byte count overflows size_t");
  }
  const std::size_t bytes = field.size() * sizeof(T);
  const auto begin =
      std::bit_cast<std::uintptr_t>(static_cast<const void*>(field.hostData()));
  const auto max = std::numeric_limits<std::uintptr_t>::max();
  if (bytes > max || begin > max - static_cast<std::uintptr_t>(bytes)) {
    throw std::invalid_argument("SpectralOperators: field byte range overflows address space");
  }
  return {begin, begin + static_cast<std::uintptr_t>(bytes)};
}

template <typename T>
void requireDistinct(const Field<T>& first, const Field<T>& second, const char* message) {
  if (first.size() == 0 || second.size() == 0) return;
  const ByteRange a = accessedBytes(first);
  const ByteRange b = accessedBytes(second);
  if (a.begin < b.end && b.begin < a.end) {
    throw std::invalid_argument(message);
  }
}

void applyDerivative(Complex* data, const std::array<int, 3>& spectral_shape,
                     const std::array<int, 3>& origin,
                     const std::array<int, 3>& global_shape,
                     const std::array<double, 3>& lengths, int axis,
                     SpectralFilter filter_selection) noexcept {
  spectralLoop(spectral_shape, origin,
               [&](std::size_t flat, int global_i, int global_j, int global_k) {
                 if (rejectedMode(global_i, global_j, global_k, global_shape,
                                  filter_selection)) {
                   data[flat] = Complex{0.0, 0.0};
                   return;
                 }
                 const int index = axisIndex(axis, global_i, global_j, global_k);
                 const int extent = global_shape[static_cast<std::size_t>(axis)];
                 if (isNyquist(index, extent)) {
                   data[flat] = Complex{0.0, 0.0};
                   return;
                 }
                 const double k = waveNumber(
                     index, extent, lengths[static_cast<std::size_t>(axis)]);
                 const Complex value = data[flat];
                 data[flat] = Complex{-k * value.imag(), k * value.real()};
               });
}

void accumulateDerivative(const Complex* data, Complex* accumulator,
                          const std::array<int, 3>& spectral_shape,
                          const std::array<int, 3>& origin,
                          const std::array<int, 3>& global_shape,
                          const std::array<double, 3>& lengths, int axis,
                          SpectralFilter filter_selection) noexcept {
  spectralLoop(spectral_shape, origin,
               [&](std::size_t flat, int global_i, int global_j, int global_k) {
                 if (rejectedMode(global_i, global_j, global_k, global_shape,
                                  filter_selection)) {
                   return;
                 }
                 const int index = axisIndex(axis, global_i, global_j, global_k);
                 const int extent = global_shape[static_cast<std::size_t>(axis)];
                 if (isNyquist(index, extent)) {
                   return;
                 }
                 const double k = waveNumber(
                     index, extent, lengths[static_cast<std::size_t>(axis)]);
                 const Complex value = data[flat];
                 accumulator[flat] +=
                     Complex{-k * value.imag(), k * value.real()};
               });
}

void applyLaplacian(Complex* data, const std::array<int, 3>& spectral_shape,
                    const std::array<int, 3>& origin,
                    const std::array<int, 3>& global_shape,
                    const std::array<double, 3>& lengths,
                    SpectralFilter filter_selection) noexcept {
  spectralLoop(spectral_shape, origin,
               [&](std::size_t flat, int global_i, int global_j, int global_k) {
                 if (rejectedMode(global_i, global_j, global_k, global_shape,
                                  filter_selection)) {
                   data[flat] = Complex{0.0, 0.0};
                   return;
                 }
                 const double kx = waveNumber(global_i, global_shape[0], lengths[0]);
                 const double ky = waveNumber(global_j, global_shape[1], lengths[1]);
                 const double kz = waveNumber(global_k, global_shape[2], lengths[2]);
                 const double symbol = -(kx * kx + ky * ky + kz * kz);
                 data[flat] *= symbol;
               });
}

void applyFilterMask(Complex* data, const std::array<int, 3>& spectral_shape,
                     const std::array<int, 3>& origin,
                     const std::array<int, 3>& global_shape,
                     SpectralFilter filter_selection) noexcept {
  if (filter_selection == SpectralFilter::None) return;
  spectralLoop(spectral_shape, origin,
               [&](std::size_t flat, int global_i, int global_j, int global_k) {
                 if (rejectedMode(global_i, global_j, global_k, global_shape,
                                  filter_selection)) {
                   data[flat] = Complex{0.0, 0.0};
                 }
               });
}

}  // namespace

/// \cond INTERNAL
struct SpectralOperators::Impl {
  explicit Impl(const FieldFft& plan)
      : spectrum("spectral_operators_spectrum", plan.spectralShape()[0],
                 plan.spectralShape()[1], plan.spectralShape()[2],
                 FieldResidency::Host),
        work("spectral_operators_work", plan.spectralShape()[0],
             plan.spectralShape()[1], plan.spectralShape()[2],
             FieldResidency::Host) {}

  Field<Complex> spectrum;
  Field<Complex> work;
};
/// \endcond

SpectralOperators::SpectralOperators(FieldFft& plan, std::array<double, 3> lengths)
    : plan_(&plan), global_shape_(plan.globalShape()), lengths_(lengths) {
  auto root_lengths = lengths_;
  MPI_Bcast(root_lengths.data(), static_cast<int>(root_lengths.size()), MPI_DOUBLE, 0,
            core::toMpiComm(plan_->mpiComm()));
  core::collectiveGuard(plan_->mpiComm(), "SpectralOperators setup", [&] {
    validatePlan(*plan_);
    for (const double length : root_lengths) {
      if (!(length > 0.0) || !std::isfinite(length)) {
        throw std::invalid_argument(
            "SpectralOperators: physical lengths must be positive and finite");
      }
    }
    if (lengths_ != root_lengths) {
      throw std::invalid_argument("SpectralOperators: ranks disagree on physical lengths");
    }
    if (plan_->execution() != ExecutionKind::Host) {
      throw std::invalid_argument(
          "SpectralOperators: Device plans require separate qualification; use a Host plan");
    }
    if (plan_->kind() != FftKind::R2C && plan_->kind() != FftKind::C2C) {
      throw std::invalid_argument("SpectralOperators: unknown FFT kind");
    }
    const auto origin = plan_->origin();
    const auto check_box = [&](const std::array<int, 3>& local_shape) {
      for (std::size_t axis = 0; axis < local_shape.size(); ++axis) {
        if (local_shape[axis] <= 0 || origin[axis] < 0 ||
            origin[axis] + local_shape[axis] > global_shape_[axis]) {
          throw std::invalid_argument("SpectralOperators: plan box exceeds the global grid");
        }
      }
    };
    check_box(plan_->realShape());
    check_box(plan_->spectralShape());
    if (plan_->kind() == FftKind::R2C &&
        plan_->spectralShape()[0] != global_shape_[0] / 2 + 1) {
      throw std::invalid_argument("SpectralOperators: invalid R2C half-spectrum layout");
    }
    impl_ = std::make_unique<Impl>(*plan_);
  });
}

SpectralOperators::~SpectralOperators() = default;

std::size_t SpectralOperators::scratchBytes() const noexcept {
  return (impl_->spectrum.size() + impl_->work.size()) * sizeof(Complex);
}

bool SpectralOperators::twoThirdsRejects(int global_index, int extent) {
  if (extent <= 0 || global_index < 0 || global_index >= extent) {
    throw std::invalid_argument(
        "SpectralOperators::twoThirdsRejects: require 0 <= index < extent");
  }
  return rejectedUnchecked(global_index, extent);
}

bool SpectralOperators::halfBandRejects(int global_index, int extent) {
  if (extent <= 0 || global_index < 0 || global_index >= extent) {
    throw std::invalid_argument(
        "SpectralOperators::halfBandRejects: require 0 <= index < extent");
  }
  return rejectedHalfBandUnchecked(global_index, extent);
}

void SpectralOperators::gradient(const Field<double>& in, Field<double>& out_x,
                                 Field<double>& out_y, Field<double>& out_z,
                                 SpectralFilter filter_selection) {
  const int root_filter = broadcastFilter(plan_->mpiComm(), filter_selection);
  std::array<double*, 3> output_ptrs{};
  Complex* spectrum = nullptr;
  Complex* work = nullptr;
  core::collectiveGuard(plan_->mpiComm(), "SpectralOperators::gradient validation", [&] {
    validatePlan(*plan_);
    validateFilterAgreement(filter_selection, root_filter);
    inputData(in, plan_->realShape(), "gradient input");
    output_ptrs[0] = outputData(out_x, plan_->realShape(), "gradient x output");
    output_ptrs[1] = outputData(out_y, plan_->realShape(), "gradient y output");
    output_ptrs[2] = outputData(out_z, plan_->realShape(), "gradient z output");
    requireDistinct(in, out_x, "SpectralOperators::gradient: input aliases out_x");
    requireDistinct(in, out_y, "SpectralOperators::gradient: input aliases out_y");
    requireDistinct(in, out_z, "SpectralOperators::gradient: input aliases out_z");
    requireDistinct(out_x, out_y,
                    "SpectralOperators::gradient: output components alias");
    requireDistinct(out_x, out_z,
                    "SpectralOperators::gradient: output components alias");
    requireDistinct(out_y, out_z,
                    "SpectralOperators::gradient: output components alias");
    spectrum = impl_->spectrum.hostData();
    work = impl_->work.hostData();
  });

  plan_->forward(in, impl_->spectrum);
  const std::array<Field<double>*, 3> outputs{&out_x, &out_y, &out_z};
  for (int axis = 0; axis < 3; ++axis) {
    if (global_shape_[static_cast<std::size_t>(axis)] == 1) {
      std::fill_n(output_ptrs[static_cast<std::size_t>(axis)], out_x.size(), 0.0);
      continue;
    }
    std::copy_n(spectrum, impl_->work.size(), work);
    applyDerivative(work, plan_->spectralShape(), plan_->origin(), global_shape_,
                    lengths_, axis, filter_selection);
    plan_->inverse(impl_->work, *outputs[static_cast<std::size_t>(axis)]);
  }
}

void SpectralOperators::divergence(const Field<double>& in_x,
                                   const Field<double>& in_y,
                                   const Field<double>& in_z, Field<double>& out,
                                   SpectralFilter filter_selection) {
  const int root_filter = broadcastFilter(plan_->mpiComm(), filter_selection);
  Complex* accumulator = nullptr;
  Complex* work = nullptr;
  core::collectiveGuard(plan_->mpiComm(), "SpectralOperators::divergence validation", [&] {
    validatePlan(*plan_);
    validateFilterAgreement(filter_selection, root_filter);
    inputData(in_x, plan_->realShape(), "divergence x input");
    inputData(in_y, plan_->realShape(), "divergence y input");
    inputData(in_z, plan_->realShape(), "divergence z input");
    outputData(out, plan_->realShape(), "divergence output");
    requireDistinct(in_x, out, "SpectralOperators::divergence: input aliases output");
    requireDistinct(in_y, out, "SpectralOperators::divergence: input aliases output");
    requireDistinct(in_z, out, "SpectralOperators::divergence: input aliases output");
    accumulator = impl_->spectrum.hostData();
    work = impl_->work.hostData();
  });

  std::fill_n(accumulator, impl_->spectrum.size(), Complex{0.0, 0.0});
  const std::array<const Field<double>*, 3> inputs{&in_x, &in_y, &in_z};
  for (int axis = 0; axis < 3; ++axis) {
    if (global_shape_[static_cast<std::size_t>(axis)] == 1) {
      continue;
    }
    plan_->forward(*inputs[static_cast<std::size_t>(axis)], impl_->work);
    accumulateDerivative(work, accumulator, plan_->spectralShape(), plan_->origin(),
                         global_shape_, lengths_, axis, filter_selection);
  }
  plan_->inverse(impl_->spectrum, out);
}

void SpectralOperators::laplacian(const Field<double>& in, Field<double>& out,
                                  SpectralFilter filter_selection) {
  const int root_filter = broadcastFilter(plan_->mpiComm(), filter_selection);
  Complex* work = nullptr;
  core::collectiveGuard(plan_->mpiComm(), "SpectralOperators::laplacian validation", [&] {
    validatePlan(*plan_);
    validateFilterAgreement(filter_selection, root_filter);
    inputData(in, plan_->realShape(), "Laplacian input");
    outputData(out, plan_->realShape(), "Laplacian output");
    requireDistinct(in, out, "SpectralOperators::laplacian: input aliases output");
    work = impl_->work.hostData();
  });

  plan_->forward(in, impl_->work);
  applyLaplacian(work, plan_->spectralShape(), plan_->origin(), global_shape_, lengths_,
                 filter_selection);
  plan_->inverse(impl_->work, out);
}

void SpectralOperators::filter(const Field<double>& in, Field<double>& out,
                               SpectralFilter filter_selection) {
  const int root_filter = broadcastFilter(plan_->mpiComm(), filter_selection);
  Complex* spectrum = nullptr;
  Complex* work = nullptr;
  core::collectiveGuard(plan_->mpiComm(), "SpectralOperators::filter validation", [&] {
    validatePlan(*plan_);
    validateFilterAgreement(filter_selection, root_filter);
    inputData(in, plan_->realShape(), "filter input");
    outputData(out, plan_->realShape(), "filter output");
    requireDistinct(in, out, "SpectralOperators::filter: input aliases output");
    spectrum = impl_->spectrum.hostData();
    work = impl_->work.hostData();
  });

  plan_->forward(in, impl_->spectrum);
  std::copy_n(spectrum, impl_->work.size(), work);
  applyFilterMask(work, plan_->spectralShape(), plan_->origin(), global_shape_,
                  filter_selection);
  plan_->inverse(impl_->work, out);
}

void SpectralOperators::filterSpectrum(
    const Field<std::complex<double>>& in, Field<std::complex<double>>& out,
    SpectralFilter filter_selection) {
  const int root_filter = broadcastFilter(plan_->mpiComm(), filter_selection);
  const Complex* input = nullptr;
  Complex* output = nullptr;
  core::collectiveGuard(plan_->mpiComm(), "SpectralOperators::filterSpectrum validation", [&] {
    validatePlan(*plan_);
    validateFilterAgreement(filter_selection, root_filter);
    input = inputData(in, plan_->spectralShape(), "spectral filter input");
    output = outputData(out, plan_->spectralShape(), "spectral filter output");
    requireDistinct(in, out,
                    "SpectralOperators::filterSpectrum: input aliases output");
  });

  spectralLoop(plan_->spectralShape(), plan_->origin(),
               [&](std::size_t flat, int global_i, int global_j, int global_k) {
                 output[flat] =
                     rejectedMode(global_i, global_j, global_k, global_shape_,
                                  filter_selection)
                         ? Complex{0.0, 0.0}
                         : input[flat];
               });
}

}  // namespace alouette
