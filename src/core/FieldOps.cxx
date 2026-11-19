// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file FieldOps.cxx
 * \brief Synchronous CUDA real-field kernels.
 * \author Tommaso Barani
 */
#include "FieldOps.h"

#ifdef ALOUETTE_HAVE_GPU
#include <stdexcept>

namespace alouette::detail {
namespace {
using Range = Kokkos::RangePolicy<Kokkos::Cuda, Kokkos::IndexType<std::size_t>>;
}

void FieldOps::fill(Field<double>& field, double value) {
  field.require_cuda_staging();
  if (field.size() == 0) return;
  const auto dst = view(field, false);
  const Kokkos::Cuda exec;
  Kokkos::parallel_for("alouette::FieldOps::fill", Range(exec, 0, field.size()),
                       KOKKOS_LAMBDA(std::size_t i) { dst(i) = value; });
  exec.fence();
  device_written(field);
}

void FieldOps::axpy(Field<double>& y, double alpha, const Field<double>& x) {
  y.require_cuda_staging();
  x.require_cuda_staging();
  if (x.shape3() != y.shape3()) throw std::invalid_argument("FieldOps::axpy: local shapes differ");
  if (y.size() == 0) return;
  const auto dst = view(y, true);
  const View::const_type src = view(x, true);
  const Kokkos::Cuda exec;
  Kokkos::parallel_for("alouette::FieldOps::axpy", Range(exec, 0, y.size()),
                       KOKKOS_LAMBDA(std::size_t i) { dst(i) += alpha * src(i); });
  exec.fence();
  device_written(y);
}

double FieldOps::sum_squares(const Field<double>& field) {
  field.require_cuda_staging();
  if (field.size() == 0) return 0.0;
  const View::const_type src = view(field, true);
  double result = 0.0;
  const Kokkos::Cuda exec;
  Kokkos::parallel_reduce(
      "alouette::FieldOps::sum_squares", Range(exec, 0, field.size()),
      KOKKOS_LAMBDA(std::size_t i, double& sum) { sum += src(i) * src(i); }, result);
  exec.fence();
  return result;
}

}  // namespace alouette::detail
#endif
