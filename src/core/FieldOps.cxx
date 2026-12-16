// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file FieldOps.cxx
 * \brief Portable Kokkos field kernels across Host and Device execution spaces.
 * \author Tommaso Barani
 */
#include "FieldOps.h"
#include "FieldAccess.h"

#include <stdexcept>

namespace alouette::detail {
namespace {

ExecutionKind exec_of(FieldResidency r) noexcept {
  return r == FieldResidency::Host ? ExecutionKind::Host : ExecutionKind::Device;
}

template <class Exec>
struct DotPair {
  using value_type = double[];
  int value_count = 2;
  ConstRealView<Exec> x, y, z;
  KOKKOS_INLINE_FUNCTION void operator()(std::size_t i, double* sum) const {
    sum[0] += x(i) * y(i);
    sum[1] += x(i) * z(i);
  }
};

template <class Exec>
void fill_impl(Field<double>& field, double value) {
  FieldAccess::check<Exec>(field);
  if (field.size() == 0) return;
  const auto dst = FieldAccess::view<Exec>(field, false);
  const Exec exec;
  Kokkos::parallel_for("alouette::FieldOps::fill", RangePolicy<Exec>(exec, 0, field.size()),
                       KOKKOS_LAMBDA(std::size_t i) { dst(i) = value; });
  FieldAccess::mark_written<Exec>(field);
}

template <class Exec>
void axpy_impl(Field<double>& y, double alpha, const Field<double>& x) {
  FieldAccess::check<Exec>(y);
  FieldAccess::check<Exec>(x);
  if (x.shape3() != y.shape3()) throw std::invalid_argument("FieldOps::axpy: local shapes differ");
  if (y.size() == 0) return;
  const auto dst = FieldAccess::view<Exec>(y, true);
  const ConstRealView<Exec> src = FieldAccess::view<Exec>(x, true);
  const Exec exec;
  Kokkos::parallel_for("alouette::FieldOps::axpy", RangePolicy<Exec>(exec, 0, y.size()),
                       KOKKOS_LAMBDA(std::size_t i) { dst(i) += alpha * src(i); });
  FieldAccess::mark_written<Exec>(y);
}

template <class Exec>
double sum_squares_impl(const Field<double>& field) {
  FieldAccess::check<Exec>(field);
  if (field.size() == 0) return 0.0;
  const ConstRealView<Exec> src = FieldAccess::view<Exec>(field, true);
  double result = 0.0;
  const Exec exec;
  Kokkos::parallel_reduce(
      "alouette::FieldOps::sum_squares", RangePolicy<Exec>(exec, 0, field.size()),
      KOKKOS_LAMBDA(std::size_t i, double& sum) { sum += src(i) * src(i); }, result);
  return result;
}

template <class Exec>
void combine_impl(Field<double>& y, const Field<double>& x, double beta) {
  FieldAccess::check<Exec>(x);
  FieldAccess::check<Exec>(y);
  if (y.shape3() != x.shape3())
    throw std::invalid_argument("FieldOps::combine: local shapes differ");
  if (y.size() == 0) return;
  const ConstRealView<Exec> src = FieldAccess::view<Exec>(x, true);
  const auto dst = FieldAccess::view<Exec>(y, beta != 0.0);
  const Exec exec;
  Kokkos::parallel_for("alouette::FieldOps::combine", RangePolicy<Exec>(exec, 0, y.size()),
                       KOKKOS_LAMBDA(std::size_t i) {
                         dst(i) = beta == 0.0 ? src(i) : src(i) + beta * dst(i);
                       });
  FieldAccess::mark_written<Exec>(y);
}

template <class Exec>
double dot_impl(const Field<double>& x, const Field<double>& y) {
  FieldAccess::check<Exec>(x);
  FieldAccess::check<Exec>(y);
  if (x.shape3() != y.shape3()) throw std::invalid_argument("FieldOps::dot: local shapes differ");
  if (x.size() == 0) return 0.0;
  const ConstRealView<Exec> a = FieldAccess::view<Exec>(x, true);
  const ConstRealView<Exec> b = FieldAccess::view<Exec>(y, true);
  double result = 0.0;
  const Exec exec;
  Kokkos::parallel_reduce(
      "alouette::FieldOps::dot", RangePolicy<Exec>(exec, 0, x.size()),
      KOKKOS_LAMBDA(std::size_t i, double& sum) { sum += a(i) * b(i); }, result);
  return result;
}

template <class Exec>
std::array<double, 2> dot_pair_impl(const Field<double>& x, const Field<double>& y,
                                    const Field<double>& z) {
  FieldAccess::check<Exec>(x);
  FieldAccess::check<Exec>(y);
  FieldAccess::check<Exec>(z);
  if (x.shape3() != y.shape3() || x.shape3() != z.shape3())
    throw std::invalid_argument("FieldOps::dot_pair: local shapes differ");
  std::array<double, 2> result{};
  if (x.size() == 0) return result;
  Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged> output(result.data(),
                                                                           result.size());
  const Exec exec;
  Kokkos::parallel_reduce("alouette::FieldOps::dot_pair", RangePolicy<Exec>(exec, 0, x.size()),
                          DotPair<Exec>{2, FieldAccess::view<Exec>(x, true),
                                        FieldAccess::view<Exec>(y, true),
                                        FieldAccess::view<Exec>(z, true)},
                          output);
  return result;
}

template <class Exec>
bool finite_impl(const Field<double>& x) {
  FieldAccess::check<Exec>(x);
  if (x.size() == 0) return true;
  const ConstRealView<Exec> src = FieldAccess::view<Exec>(x, true);
  std::size_t bad = 0;
  const Exec exec;
  Kokkos::parallel_reduce(
      "alouette::FieldOps::finite", RangePolicy<Exec>(exec, 0, x.size()),
      KOKKOS_LAMBDA(std::size_t i, std::size_t& count) {
        if (!Kokkos::isfinite(src(i))) ++count;
      },
      bad);
  return bad == 0;
}

template <class Exec>
std::array<double, 2> positive_extrema_impl(const Field<double>& x) {
  FieldAccess::check<Exec>(x);
  const ConstRealView<Exec> src = FieldAccess::view<Exec>(x, true);
  using MinMax = Kokkos::MinMax<double>;
  MinMax::value_type result{};
  const Exec exec;
  Kokkos::parallel_reduce(
      "alouette::positive_extrema", RangePolicy<Exec>(exec, 0, x.size()),
      KOKKOS_LAMBDA(std::size_t i, MinMax::value_type& r) {
        const double v = src(i);
        const double safe = v > 0.0 && Kokkos::isfinite(v) ? v : 0.0;
        if (safe < r.min_val) r.min_val = safe;
        if (safe > r.max_val) r.max_val = safe;
      },
      MinMax(result));
  return {result.min_val, result.max_val};
}

template <class Exec>
double sum_impl(const Field<double>& x) {
  FieldAccess::check<Exec>(x);
  if (x.size() == 0) return 0.0;
  const ConstRealView<Exec> src = FieldAccess::view<Exec>(x, true);
  double result = 0.0;
  const Exec exec;
  Kokkos::parallel_reduce(
      "alouette::field_sum", RangePolicy<Exec>(exec, 0, x.size()),
      KOKKOS_LAMBDA(std::size_t i, double& r) { r += src(i); }, result);
  return result;
}

template <class Exec>
void set_dc_impl(Field<std::complex<double>>& spectrum, double dc) {
  FieldAccess::check<Exec>(spectrum);
  if (spectrum.size() == 0) throw std::invalid_argument("FieldOps::set_dc: empty spectrum");
  const auto dst = FieldAccess::complex_span<Exec>(spectrum, true);
  const Exec exec;
  Kokkos::parallel_for("alouette::set_dc", RangePolicy<Exec>(exec, 0, 1),
                       KOKKOS_LAMBDA(std::size_t) { dst.store(0, Kokkos::complex<double>(dc, 0.0)); });
  FieldAccess::mark_written<Exec>(spectrum);
}

}  // namespace

void FieldOps::fill(Field<double>& field, double value) {
  dispatch_exec(exec_of(field.residency()),
                [&](auto tag) { fill_impl<typename decltype(tag)::type>(field, value); });
}

void FieldOps::axpy(Field<double>& y, double alpha, const Field<double>& x) {
  if (x.residency() != y.residency())
    throw std::invalid_argument("FieldOps::axpy: field residencies differ");
  dispatch_exec(exec_of(y.residency()),
                [&](auto tag) { axpy_impl<typename decltype(tag)::type>(y, alpha, x); });
}

double FieldOps::sum_squares(const Field<double>& field) {
  return dispatch_exec(exec_of(field.residency()),
                       [&](auto tag) { return sum_squares_impl<typename decltype(tag)::type>(field); });
}

void FieldOps::combine(Field<double>& y, const Field<double>& x, double beta) {
  if (x.residency() != y.residency())
    throw std::invalid_argument("FieldOps::combine: field residencies differ");
  dispatch_exec(exec_of(y.residency()),
                [&](auto tag) { combine_impl<typename decltype(tag)::type>(y, x, beta); });
}

double FieldOps::dot(const Field<double>& x, const Field<double>& y) {
  if (x.residency() != y.residency())
    throw std::invalid_argument("FieldOps::dot: field residencies differ");
  return dispatch_exec(exec_of(x.residency()),
                       [&](auto tag) { return dot_impl<typename decltype(tag)::type>(x, y); });
}

std::array<double, 2> FieldOps::dot_pair(const Field<double>& x, const Field<double>& y,
                                         const Field<double>& z) {
  if (x.residency() != y.residency() || x.residency() != z.residency())
    throw std::invalid_argument("FieldOps::dot_pair: field residencies differ");
  return dispatch_exec(exec_of(x.residency()),
                       [&](auto tag) { return dot_pair_impl<typename decltype(tag)::type>(x, y, z); });
}

bool FieldOps::finite(const Field<double>& x) {
  return dispatch_exec(exec_of(x.residency()),
                       [&](auto tag) { return finite_impl<typename decltype(tag)::type>(x); });
}

std::array<double, 2> FieldOps::positive_extrema(const Field<double>& x) {
  return dispatch_exec(exec_of(x.residency()),
                       [&](auto tag) { return positive_extrema_impl<typename decltype(tag)::type>(x); });
}

double FieldOps::sum(const Field<double>& x) {
  return dispatch_exec(exec_of(x.residency()),
                       [&](auto tag) { return sum_impl<typename decltype(tag)::type>(x); });
}

void FieldOps::set_dc(Field<std::complex<double>>& spectrum, double dc) {
  dispatch_exec(exec_of(spectrum.residency()),
                [&](auto tag) { set_dc_impl<typename decltype(tag)::type>(spectrum, dc); });
}

}  // namespace alouette::detail
