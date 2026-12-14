// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file DeviceBoundaryStencil.cxx
 * \brief CUDA harmonic-face stencil and non-wrapping row exchange.
 * \author Tommaso Barani
 */
#include "DeviceBoundaryStencil.h"
#include "alouette/core/Collective.h"
#include "../core/ExecSpace.h"
#include "../core/FieldAccess.h"
#include "../core/MpiComm.h"

#include <algorithm>
#include <cmath>
#include <mpi.h>
#include <stdexcept>

namespace alouette::detail {
namespace {
using Range = RangePolicy<DeviceExec>;

KOKKOS_INLINE_FUNCTION double harmonic(double a, double b) {
  return 2.0 * a * b / (a + b);
}

bool positive_conductivity(const ConstRealView<DeviceExec>& k) {
  std::size_t bad = 0;
  Kokkos::parallel_reduce("boundary check conductivity", Range(0, k.extent(0)),
      KOKKOS_LAMBDA(std::size_t i, std::size_t& count) {
        if (!Kokkos::isfinite(k(i)) || k(i) <= 0.0) ++count;
      }, bad);
  return bad == 0;
}

struct StencilAction {
  ConstRealView<DeviceExec> u, k, kh, uh;
  RealView<DeviceExec> out;
  int nx, ny, gy0, gy;
  double ax, ay;
  bool xd, yd, diag;
  KOKKOS_INLINE_FUNCTION void operator()(std::size_t c) const {
    const int i = static_cast<int>(c % nx), j = static_cast<int>(c / nx);
    const double kc = k(c);
    const double v = diag ? 1.0 : u(c);
    double acc = 0.0;
    if (i > 0) acc += harmonic(kc, k(c - 1)) * (diag ? 1.0 : v - u(c - 1)) * ax;
    else if (xd) acc += 2.0 * kc * v * ax;
    if (i + 1 < nx) acc += harmonic(kc, k(c + 1)) * (diag ? 1.0 : v - u(c + 1)) * ax;
    else if (xd) acc += 2.0 * kc * v * ax;
    if (j + gy0 > 0) {
      const double kn = j > 0 ? k(c - nx) : kh(i);
      const double diff = diag ? 1.0 : v - (j > 0 ? u(c - nx) : uh(i));
      acc += harmonic(kc, kn) * diff * ay;
    } else if (yd) acc += 2.0 * kc * v * ay;
    if (j + gy0 + 1 < gy) {
      const double kn = j + 1 < ny ? k(c + nx) : kh(nx + i);
      const double diff = diag ? 1.0 : v - (j + 1 < ny ? u(c + nx) : uh(nx + i));
      acc += harmonic(kc, kn) * diff * ay;
    } else if (yd) acc += 2.0 * kc * v * ay;
    out(c) = acc;
  }
};
}  // namespace

DeviceBoundaryStencil::DeviceBoundaryStencil(const core::BoundaryGrid& grid,
                                         const thermal::BoundaryData& faces,
                                         const Field<double>& conductivity,
                                         DeviceTransport transport)
    : grid_(grid), faces_(faces),
      conductivity_("boundary conductivity", grid.nx(), grid.local_ny(), 1,
                    FieldResidency::Cuda),
      k_halos_("boundary coefficient halos", 2 * std::size_t(grid.nx())),
      u_halos_("boundary iterate halos", 2 * std::size_t(grid.nx())),
      rows_(grid, 1, transport) {
  core::collective_guard(grid_.communicator(), "CUDA boundary faces", [&] {
    const auto supported = [](thermal::FaceKind kind) {
      return kind == thermal::FaceKind::Dirichlet || kind == thermal::FaceKind::Insulated;
    };
    const bool xd = faces_.x_faces == thermal::FaceKind::Dirichlet;
    const bool yd = faces_.y_faces == thermal::FaceKind::Dirichlet;
    if (!supported(faces_.x_faces) || !supported(faces_.y_faces) || xd == yd ||
        (!xd && (faces_.left != 0.0 || faces_.right != 0.0)) ||
        (!yd && (faces_.bottom != 0.0 || faces_.top != 0.0)))
      throw std::invalid_argument("expected exactly one Dirichlet axis, with no insulated face data");
    for (auto value : {faces_.left, faces_.right, faces_.bottom, faces_.top})
      if (!std::isfinite(value)) throw std::invalid_argument("nonfinite face value");
  });
  if (grid_.size() > 1) {
    const double packed[12] = {
        static_cast<double>(faces_.x_faces), static_cast<double>(faces_.y_faces),
        faces_.left, faces_.right, faces_.bottom, faces_.top,
        -static_cast<double>(faces_.x_faces), -static_cast<double>(faces_.y_faces),
        -faces_.left, -faces_.right, -faces_.bottom, -faces_.top};
    double reduced[12]{};
    const auto comm = core::to_mpi_comm(grid_.communicator());
    MPI_Allreduce(packed, reduced, 12, MPI_DOUBLE, MPI_MIN, comm);
    for (int k = 0; k < 6; ++k) {
      if (reduced[k] != -reduced[k + 6])
        throw std::invalid_argument("DeviceBoundaryStencil: boundary faces differ across ranks");
    }
  }
  set_conductivity(conductivity);
}

void DeviceBoundaryStencil::set_conductivity(const Field<double>& conductivity) {
  core::collective_guard(grid_.communicator(), "CUDA boundary conductivity", [&] {
    check(conductivity);
    if (!positive_conductivity(FieldAccess::view<DeviceExec>(conductivity, true)))
      throw std::invalid_argument("conductivity must be finite and positive");
  });
  conductivity_.copy_from(conductivity);
  rows_.exchange({{FieldAccess::view<DeviceExec>(conductivity_, true), 0, k_halos_}});
}

void DeviceBoundaryStencil::check(const Field<double>& field) const {
  FieldAccess::check<DeviceExec>(field);
  if (field.shape3() != conductivity_.shape3())
    throw std::invalid_argument("CUDA boundary stencil: wrong local slab shape");
}

void DeviceBoundaryStencil::apply(const Field<double>& input, Field<double>& output) {
  core::collective_guard(grid_.communicator(), "CUDA boundary apply", [&] {
    check(input);
    check(output);
    if (&input == &output) throw std::invalid_argument("operator cannot apply in place");
  });
  apply_unchecked(input, output);
}

void DeviceBoundaryStencil::apply_unchecked(const Field<double>& input, Field<double>& output) {
  rows_.exchange({{FieldAccess::view<DeviceExec>(input, true), 0, u_halos_}});
  evaluate(&input, output);
}

void DeviceBoundaryStencil::diagonal(Field<double>& output) const {
  check(output);
  evaluate(nullptr, output);
}

void DeviceBoundaryStencil::evaluate(const Field<double>* input, Field<double>& output) const {
  const bool diag = input == nullptr;
  const ConstRealView<DeviceExec> u = diag ? View{} : FieldAccess::view<DeviceExec>(*input, true);
  const ConstRealView<DeviceExec> k = FieldAccess::view<DeviceExec>(conductivity_, true);
  const ConstRealView<DeviceExec> kh = k_halos_, uh = u_halos_;
  const auto out = FieldAccess::view<DeviceExec>(output, false);
  const int nx = grid_.nx(), ny = grid_.local_ny(), gy0 = grid_.local_y0(), gy = grid_.ny();
  const double ax = 1.0 / (grid_.hx() * grid_.hx());
  const double ay = 1.0 / (grid_.hy() * grid_.hy());
  const bool xd = faces_.x_faces == thermal::FaceKind::Dirichlet;
  const bool yd = faces_.y_faces == thermal::FaceKind::Dirichlet;
  const DeviceExec exec;
  Kokkos::parallel_for("boundary homogeneous stencil", Range(exec, 0, output.size()),
                       StencilAction{u, k, kh, uh, out, nx, ny, gy0, gy, ax, ay, xd, yd, diag});
  FieldAccess::mark_written<DeviceExec>(output);
}

void DeviceBoundaryStencil::rhs(const Field<double>& source, Field<double>& output) const {
  check(source);
  check(output);
  if (&source == &output) throw std::invalid_argument("CUDA boundary RHS requires distinct buffers");
  const ConstRealView<DeviceExec> s = FieldAccess::view<DeviceExec>(source, true);
  const ConstRealView<DeviceExec> k = FieldAccess::view<DeviceExec>(conductivity_, true);
  const auto out = FieldAccess::view<DeviceExec>(output, false);
  const auto faces = faces_;
  const bool xd = faces.x_faces == thermal::FaceKind::Dirichlet;
  const bool yd = faces.y_faces == thermal::FaceKind::Dirichlet;
  const int nx = grid_.nx(), gy0 = grid_.local_y0(), gy = grid_.ny();
  const double ax = 1.0 / (grid_.hx() * grid_.hx());
  const double ay = 1.0 / (grid_.hy() * grid_.hy());
  const DeviceExec exec;
  Kokkos::parallel_for("boundary face forcing", Range(exec, 0, output.size()),
      KOKKOS_LAMBDA(std::size_t c) {
        const int i = static_cast<int>(c % nx), j = gy0 + static_cast<int>(c / nx);
        double acc = s(c);
        if (xd && i == 0) acc += 2.0 * k(c) * faces.left * ax;
        if (xd && i + 1 == nx) acc += 2.0 * k(c) * faces.right * ax;
        if (yd && j == 0) acc += 2.0 * k(c) * faces.bottom * ay;
        if (yd && j + 1 == gy) acc += 2.0 * k(c) * faces.top * ay;
        out(c) = acc;
      });
  FieldAccess::mark_written<DeviceExec>(output);
}

void DeviceBoundaryStencil::lift(Field<double>& output) const {
  check(output);
  const auto dst = FieldAccess::view<DeviceExec>(output, false);
  const int nx = grid_.nx(), ny = grid_.ny(), y0 = grid_.local_y0();
  const bool xd = faces_.x_faces == thermal::FaceKind::Dirichlet;
  const double low = xd ? faces_.left : faces_.bottom;
  const double high = xd ? faces_.right : faces_.top;
  const DeviceExec exec;
  Kokkos::parallel_for("boundary linear lift", Range(exec, 0, output.size()),
      KOKKOS_LAMBDA(std::size_t c) {
        const double t = xd ? (static_cast<double>(c % nx) + 0.5) / nx
                            : (static_cast<double>(y0 + c / nx) + 0.5) / ny;
        dst(c) = low + (high - low) * t;
      });
  FieldAccess::mark_written<DeviceExec>(output);
}
}  // namespace alouette::detail
