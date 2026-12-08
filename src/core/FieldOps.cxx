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

struct DotPair {
  using value_type = double[];
  int value_count = 2;
  Kokkos::View<const double*, Kokkos::CudaSpace> x, y, z;
  KOKKOS_INLINE_FUNCTION void operator()(std::size_t i, double* sum) const {
    sum[0] += x(i) * y(i);
    sum[1] += x(i) * z(i);
  }
};
}

void FieldOps::fill(Field<double>& field, double value) {
  field.require_cuda_staging();
  if (field.size() == 0) return;
  const auto dst = view(field, false);
  const Kokkos::Cuda exec;
  Kokkos::parallel_for("alouette::FieldOps::fill", Range(exec, 0, field.size()),
                       KOKKOS_LAMBDA(std::size_t i) { dst(i) = value; });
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

void FieldOps::combine(Field<double>& y, const Field<double>& x, double beta) {
  check(x);
  check(y);
  if (y.shape3() != x.shape3()) throw std::invalid_argument("FieldOps::combine: local shapes differ");
  const View::const_type src = view(x, true);
  const auto dst = view(y, beta != 0.0);
  const Kokkos::Cuda exec;
  Kokkos::parallel_for("alouette::FieldOps::combine", Range(exec, 0, y.size()),
      KOKKOS_LAMBDA(std::size_t i) {
        dst(i) = beta == 0.0 ? src(i) : src(i) + beta * dst(i);
      });
  device_written(y);
}

double FieldOps::dot(const Field<double>& x, const Field<double>& y) {
  check(x);
  check(y);
  if (x.shape3() != y.shape3()) throw std::invalid_argument("FieldOps::dot: local shapes differ");
  if (x.size() == 0) return 0.0;
  const View::const_type a = view(x, true);
  const View::const_type b = view(y, true);
  double result = 0.0;
  const Kokkos::Cuda exec;
  Kokkos::parallel_reduce(
      "alouette::FieldOps::dot", Range(exec, 0, x.size()),
      KOKKOS_LAMBDA(std::size_t i, double& sum) { sum += a(i) * b(i); }, result);
  exec.fence();
  return result;
}

std::array<double, 2> FieldOps::dot_pair(const Field<double>& x, const Field<double>& y,
                                         const Field<double>& z) {
  check(x);
  check(y);
  check(z);
  if (x.shape3() != y.shape3() || x.shape3() != z.shape3())
    throw std::invalid_argument("FieldOps::dot_pair: local shapes differ");
  std::array<double, 2> result{};
  Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged> output(result.data(), result.size());
  Kokkos::parallel_reduce("alouette::FieldOps::dot_pair", Range(0, x.size()),
                         DotPair{2, view(x, true), view(y, true), view(z, true)}, output);
  return result;
}

bool FieldOps::finite(const Field<double>& x) {
  check(x);
  const View::const_type src = view(x, true);
  std::size_t bad = 0;
  Kokkos::parallel_reduce("alouette::FieldOps::finite", Range(0, x.size()),
      KOKKOS_LAMBDA(std::size_t i, std::size_t& count) {
        if (!Kokkos::isfinite(src(i))) ++count;
      }, bad);
  return bad == 0;
}

std::array<double, 2> FieldOps::positive_extrema(const Field<double>& x) {
  check(x);
  const View::const_type src = view(x, true);
  using MinMax = Kokkos::MinMax<double>;
  MinMax::value_type result{};
  Kokkos::parallel_reduce("alouette::positive_extrema", Range(0, x.size()),
      KOKKOS_LAMBDA(std::size_t i, MinMax::value_type& r) {
    const double v = src(i);
    const double safe = v > 0.0 && Kokkos::isfinite(v) ? v : 0.0;
    if (safe < r.min_val) r.min_val = safe;
    if (safe > r.max_val) r.max_val = safe;
  }, MinMax(result));
  return {result.min_val, result.max_val};
}

double FieldOps::sum(const Field<double>& x) {
  check(x);
  const View::const_type src = view(x, true);
  double result = 0.0;
  Kokkos::parallel_reduce("alouette::field_sum", Range(0, x.size()),
      KOKKOS_LAMBDA(std::size_t i, double& r) { r += src(i); }, result);
  return result;
}

void FieldOps::set_dc(Field<std::complex<double>>& spectrum, double dc) {
  check(spectrum);
  if (spectrum.size() == 0) throw std::invalid_argument("FieldOps::set_dc: empty spectrum");
  const auto dst = view(spectrum, true);
  const Kokkos::Cuda exec;
  Kokkos::parallel_for("alouette::set_dc", Range(exec, 0, 1),
      KOKKOS_LAMBDA(std::size_t) { dst(0) = {dc, 0.0}; });
  device_written(spectrum);
}

}  // namespace alouette::detail
#endif
