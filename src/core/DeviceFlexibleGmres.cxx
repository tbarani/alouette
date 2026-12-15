// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file DeviceFlexibleGmres.cxx
 * \brief Portable FGMRES across Host and Device with MGS or CGS2 and true residuals.
 * \author Tommaso Barani
 */
#include "DeviceFlexibleGmres.h"
#include "ExecSpace.h"
#include "FieldAccess.h"
#include "FieldOps.h"
#include "MpiComm.h"
#include "alouette/core/Collective.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <mpi.h>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace alouette::detail {
namespace {
constexpr int kProjectionTiles = 32;

struct BasisPointer { const double* data; };
using HostDots = Kokkos::View<double*, Kokkos::HostSpace>;

template <class Exec>
void scale_copy_impl(const ConstRealView<Exec>& src, const RealView<Exec>& dst, double alpha) {
  const auto n = dst.extent(0);
  if (n == 0) return;
  const Exec exec;
  Kokkos::parallel_for("FGMRES normalize", RangePolicy<Exec>(exec, 0, n),
      KOKKOS_LAMBDA(std::size_t i) { dst(i) = src(i) * alpha; });
}

template <class Exec>
void local_projections_device_impl(
    const ConstRealView<Exec>& w,
    const Kokkos::View<const BasisPointer*, typename Exec::memory_space>& basis,
    int count, const RealView<Exec>& partials, const RealView<Exec>& dots,
    const HostDots& host) {
  if (count <= 0) return;
  const auto n = w.extent(0);
  if (n == 0) {
    for (int i = 0; i < count; ++i) host(i) = 0.0;
    return;
  }
  const Exec exec;
  using Team = Kokkos::TeamPolicy<Exec>;
  // Parallelize each projection over several teams so even a single basis
  // vector can occupy the accelerator. Only the reduced scalars leave device.
  Kokkos::parallel_for("FGMRES projection partials",
      Team(exec, count * kProjectionTiles, Kokkos::AUTO),
      KOKKOS_LAMBDA(const typename Team::member_type& team) {
        const int lane = team.league_rank();
        const auto* b = basis(lane / kProjectionTiles).data;
        const auto tile = static_cast<std::size_t>(lane % kProjectionTiles);
        const auto lo = tile * n / kProjectionTiles, hi = (tile + 1) * n / kProjectionTiles;
        double sum = 0.0;
        Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team, lo, hi),
            [&](std::size_t i, double& accum) { accum += w(i) * b[i]; }, sum);
        Kokkos::single(Kokkos::PerTeam(team), [&] { partials(lane) = sum; });
      });
  Kokkos::parallel_for("FGMRES finish projections", RangePolicy<Exec>(exec, 0, count),
      KOKKOS_LAMBDA(std::size_t i) {
        double sum = 0.0;
        for (int k = 0; k < kProjectionTiles; ++k) sum += partials(i * kProjectionTiles + k);
        dots(i) = sum;
      });
  const std::pair<std::size_t, std::size_t> used{0, static_cast<std::size_t>(count)};
  Kokkos::deep_copy(exec, Kokkos::subview(host, used), Kokkos::subview(dots, used));
  exec.fence();
}

void local_projections_host_impl(
    const ConstRealView<HostExec>& w,
    const Kokkos::View<const BasisPointer*, HostExec::memory_space>& basis,
    int count, const HostDots& host) {
  if (count <= 0) return;
  const auto n = w.extent(0);
  if (n == 0) {
    for (int i = 0; i < count; ++i) host(i) = 0.0;
    return;
  }
  const HostExec exec;
  for (int i = 0; i < count; ++i) {
    const auto* b = basis(i).data;
    double sum = 0.0;
    Kokkos::parallel_reduce("FGMRES host projection", RangePolicy<HostExec>(exec, 0, n),
        [=](std::size_t c, double& accum) { accum += w(c) * b[c]; }, sum);
    host(i) = sum;
  }
}

template <class Exec>
void subtract_projections_device_impl(
    const RealView<Exec>& w,
    const Kokkos::View<const BasisPointer*, typename Exec::memory_space>& basis,
    int count, const ConstRealView<Exec>& dots) {
  if (count <= 0) return;
  const auto n = w.extent(0);
  if (n == 0) return;
  // The coefficients returned by MPI have been uploaded into dots. Use the
  // same ordered corrections as the Host CGS2 pass, in a single vector kernel.
  const Exec exec;
  Kokkos::parallel_for("FGMRES update CGS2", RangePolicy<Exec>(exec, 0, n),
      KOKKOS_LAMBDA(std::size_t c) {
        double v = w(c);
        for (int i = 0; i < count; ++i) v -= dots(i) * basis(i).data[c];
        w(c) = v;
      });
}

void subtract_projections_host_impl(
    const RealView<HostExec>& w,
    const Kokkos::View<const BasisPointer*, HostExec::memory_space>& basis,
    int count, const HostDots& host) {
  if (count <= 0) return;
  const auto n = w.extent(0);
  if (n == 0) return;
  const HostExec exec;
  Kokkos::parallel_for("FGMRES update CGS2", RangePolicy<HostExec>(exec, 0, n),
      [=](std::size_t c) {
        double v = w(c);
        for (int i = 0; i < count; ++i) v -= host(i) * basis(i).data[c];
        w(c) = v;
      });
}
}  // namespace

/// \cond INTERNAL
template <class Exec>
struct FieldFlexibleGmres<Exec>::Impl {
  using View = RealView<Exec>;
  using Basis = Kokkos::View<BasisPointer*, typename Exec::memory_space>;

  Impl(const std::array<int, 3>& s, int cap, void* communicator)
      : shape(s), capacity(cap), opaque(communicator),
        comm(core::to_mpi_comm(communicator)) {  // Opaque handle value.
    core::collective_guard(opaque, "FGMRES workspace", [&] {
      if (cap < 1 || cap > std::numeric_limits<int>::max() / kProjectionTiles)
        throw std::invalid_argument("invalid basis capacity");
      constexpr FieldResidency residency =
          is_device_exec_v<Exec> ? FieldResidency::Device : FieldResidency::Host;
      auto make = [&] {
        return Field<double>("FGMRES vector", shape[0], shape[1], shape[2], residency);
      };
      v.reserve(static_cast<std::size_t>(cap) + 1);
      z.reserve(cap);
      for (int i = 0; i < cap; ++i) {
        v.push_back(make());
        z.push_back(make());
      }
      v.push_back(make());
      r = std::make_unique<Field<double>>(make());
      ax = std::make_unique<Field<double>>(make());
      w = std::make_unique<Field<double>>(make());
      candidate = std::make_unique<Field<double>>(make());
      const auto m = static_cast<std::size_t>(cap);
      h.resize((m + 1) * m);
      cs.resize(m);
      sn.resize(m);
      g.resize(m + 1);
      y.resize(m + 1);
      basis = Basis("FGMRES basis pointers", m + 1);
      auto mirror = Kokkos::create_mirror_view(basis);
      for (std::size_t j = 0; j <= m; ++j)
        mirror(j) = {FieldAccess::view<Exec>(v[j], false).data()};
      Kokkos::deep_copy(basis, mirror);
      host_dots = HostDots("FGMRES host projections", m);
      if constexpr (is_device_exec_v<Exec>) {
        projections = View("FGMRES device projections", m);
        partials = View("FGMRES team projections", m * kProjectionTiles);
      }
    });
  }

  void check(const Field<double>& f) const {
    FieldAccess::check<Exec>(f);
    if (f.shape3() != shape) throw std::invalid_argument("wrong FGMRES slab shape");
  }

  void normalize(const Field<double>& a, Field<double>& b, double norm) const {
    scale_copy_impl<Exec>(FieldAccess::view<Exec>(a, true),
                          FieldAccess::view<Exec>(b, false), 1.0 / norm);
    FieldAccess::mark_written<Exec>(b);
  }

  double dot(const Field<double>& a, const Field<double>& b) const {
    const double local = &a == &b ? FieldOps::sum_squares(a) : FieldOps::dot(a, b);
    double global = 0.0;
    MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM, comm);
    if (!std::isfinite(global)) throw std::runtime_error("FGMRES: nonfinite dot product");
    return global;
  }

  void project(int count) {
    if (count <= 0) return;
    if constexpr (is_device_exec_v<Exec>) {
      local_projections_device_impl<Exec>(FieldAccess::view<Exec>(*w, true), basis, count,
                                          partials, projections, host_dots);
    } else {
      local_projections_host_impl(FieldAccess::view<Exec>(*w, true), basis, count,
                                  host_dots);
    }
    MPI_Allreduce(MPI_IN_PLACE, host_dots.data(), count, MPI_DOUBLE, MPI_SUM, comm);
    if (!std::all_of(host_dots.data(), host_dots.data() + count,
                     [](double d) { return std::isfinite(d); }))
      throw std::runtime_error("FGMRES: nonfinite packed projection");
    if constexpr (is_device_exec_v<Exec>) {
      if (w->size() > 0) {
        const std::pair<std::size_t, std::size_t> used{0, static_cast<std::size_t>(count)};
        Kokkos::deep_copy(Exec{}, Kokkos::subview(projections, used),
                          Kokkos::subview(host_dots, used));
      }
      subtract_projections_device_impl<Exec>(FieldAccess::view<Exec>(*w, true), basis, count,
                                             projections);
    } else {
      subtract_projections_host_impl(FieldAccess::view<Exec>(*w, true), basis, count,
                                     host_dots);
    }
    FieldAccess::mark_written<Exec>(*w);
  }

  std::array<int, 3> shape;
  int capacity;
  void* opaque;
  MPI_Comm comm;
  std::vector<Field<double>> v, z;
  std::unique_ptr<Field<double>> r, ax, w, candidate;
  std::vector<double> h, cs, sn, g, y;
  Basis basis;
  HostDots host_dots;
  View projections, partials;
};
/// \endcond

template <class Exec>
FieldFlexibleGmres<Exec>::FieldFlexibleGmres(
    const std::array<int, 3>& shape, int capacity, void* comm)
    : impl_(std::make_unique<Impl>(shape, capacity, comm)) {}

template <class Exec>
FieldFlexibleGmres<Exec>::~FieldFlexibleGmres() = default;

template <class Exec>
int FieldFlexibleGmres<Exec>::solve(
    const Action& apply, const Action& precondition, const Field<double>& rhs,
    Field<double>& x, core::FlexibleGmresParams p, core::FlexibleGmresStats* stats) {
  auto& s = *impl_;
  const int m = std::min(p.restart, p.max_iter);
  core::collective_guard(s.opaque, "FGMRES", [&] {
    s.check(rhs);
    s.check(x);
    if (&rhs == &x || m < 1 || m > s.capacity || !(p.rtol > 0.0 && p.rtol < 1.0))
      throw std::invalid_argument("invalid controls or aliased rhs/solution");
    if (!apply || !precondition) throw std::invalid_argument("missing action");
  });
  const double packed[8] = {
      static_cast<double>(p.restart), static_cast<double>(p.max_iter),
      p.rtol, p.cgs2 ? 1.0 : 0.0,
      -static_cast<double>(p.restart), -static_cast<double>(p.max_iter),
      -p.rtol, p.cgs2 ? -1.0 : 0.0};
  double reduced[8]{};
  MPI_Allreduce(packed, reduced, 8, MPI_DOUBLE, MPI_MIN, s.comm);
  for (int i = 0; i < 4; ++i) {
    if (reduced[i] != -reduced[4 + i])
      throw std::invalid_argument("FGMRES: rank-disagreeing controls");
  }
  core::FlexibleGmresStats tally;
  auto publish = [&](int total) {
    x.copy_from(*s.candidate);
    tally.iterations = total;
    if (stats) *stats = tally;
    return total;
  };
  const double bnorm = std::sqrt(s.dot(rhs, rhs));
  FieldOps::fill(*s.candidate, 0.0);
  if (bnorm == 0.0) return publish(0);
  const double stop = p.rtol * bnorm;
  FieldOps::combine(*s.r, rhs, 0.0);
  int total = 0;
  while (total < p.max_iter) {
    const double beta = std::sqrt(s.dot(*s.r, *s.r));
    if (beta <= stop) return publish(total);
    ++tally.restarts;
    std::fill(s.h.begin(), s.h.end(), 0.0);
    std::fill(s.g.begin(), s.g.end(), 0.0);
    auto H = [&](int i, int j) -> double& { return s.h[i + (std::size_t(m) + 1) * j]; };
    s.normalize(*s.r, s.v[0], beta);
    s.g[0] = beta;
    int used = 0;
    for (int j = 0; j < m && total < p.max_iter; ++j) {
      precondition(s.v[j], s.z[j]);
      apply(s.z[j], *s.w);
      ++tally.preconditioner_calls;
      ++tally.operator_calls;
      ++total;
      used = j + 1;
      for (int pass = 0; pass < 2; ++pass) {
        if (p.cgs2) {
          s.project(j + 1);
          for (int i = 0; i <= j; ++i) H(i, j) += s.host_dots(i);
          ++tally.arnoldi_reductions;
        } else {
          for (int i = 0; i <= j; ++i) {
            const double t = s.dot(*s.w, s.v[i]);
            H(i, j) += t;
            FieldOps::axpy(*s.w, -t, s.v[i]);
            ++tally.arnoldi_reductions;
          }
        }
      }
      const double tail = H(j + 1, j) = std::sqrt(s.dot(*s.w, *s.w));
      ++tally.arnoldi_reductions;
      if (tail > 0.0) s.normalize(*s.w, s.v[j + 1], tail);
      for (int i = 0; i < j; ++i) {
        const double t = s.cs[i] * H(i, j) + s.sn[i] * H(i + 1, j);
        H(i + 1, j) = -s.sn[i] * H(i, j) + s.cs[i] * H(i + 1, j);
        H(i, j) = t;
      }
      const double len = std::hypot(H(j, j), tail);
      if (!std::isfinite(len) || !(len > 0.0))
        throw std::runtime_error("FGMRES: singular or nonfinite Arnoldi factor");
      s.cs[j] = H(j, j) / len;
      s.sn[j] = tail / len;
      H(j, j) = len;
      H(j + 1, j) = 0.0;
      s.g[j + 1] = -s.sn[j] * s.g[j];
      s.g[j] *= s.cs[j];
      if (std::abs(s.g[j + 1]) <= stop || tail == 0.0) break;
    }
    for (int i = used - 1; i >= 0; --i) {
      s.y[i] = s.g[i];
      for (int j = i + 1; j < used; ++j) s.y[i] -= H(i, j) * s.y[j];
      s.y[i] /= H(i, i);
    }
    for (int j = 0; j < used; ++j) FieldOps::axpy(*s.candidate, s.y[j], s.z[j]);
    apply(*s.candidate, *s.ax);
    ++tally.operator_calls;
    ++tally.true_residual_checks;
    FieldOps::combine(*s.r, rhs, 0.0);
    FieldOps::axpy(*s.r, -1.0, *s.ax);
    if (std::sqrt(s.dot(*s.r, *s.r)) <= stop) return publish(total);
  }
  throw std::runtime_error("FGMRES: iteration cap exhausted (true residual)");
}

template class FieldFlexibleGmres<HostExec>;
#ifdef ALOUETTE_HAVE_GPU
template class FieldFlexibleGmres<DeviceExec>;
#endif
}  // namespace alouette::detail
