// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file DeviceBoundaryStencil.cxx
 * \brief Portable Kokkos Host/Device harmonic-face stencil and non-wrapping row exchange.
 * \author Tommaso Barani
 */
#include "DeviceBoundaryStencil.h"
#include "alouette/core/Collective.h"
#include "../core/ExecSpace.h"
#include "../core/FieldAccess.h"
#include "../core/MpiComm.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <mpi.h>
#include <stdexcept>

namespace alouette::detail {
namespace {

template <class Exec>
using Policy2D = Kokkos::MDRangePolicy<
    Exec, Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>;

KOKKOS_INLINE_FUNCTION double harmonic(double a, double b) {
  return 2.0 * a * b / (a + b);
}

template <class Exec>
bool positiveConductivity(const ConstRealView<Exec>& k) {
  if (k.extent(0) == 0) return true;
  std::size_t bad = 0;
  const Exec exec;
  Kokkos::parallel_reduce("boundary check conductivity",
      RangePolicy<Exec>(exec, 0, k.extent(0)),
      KOKKOS_LAMBDA(std::size_t i, std::size_t& count) {
        if (!Kokkos::isfinite(k(i)) || k(i) <= 0.0) ++count;
      }, bad);
  return bad == 0;
}

template <class Exec>
struct BuildFaceWeights {
  ConstRealView<Exec> k, kh;
  RealView<Exec> w_west, w_south, w_north_halo, w_bc;
  int nx, ny, gy0, gy;
  double ax, ay;
  bool xd, yd;
  KOKKOS_INLINE_FUNCTION void operator()(int j, int i) const {
    const std::size_t c = static_cast<std::size_t>(j) * static_cast<std::size_t>(nx) +
                          static_cast<std::size_t>(i);
    const double kc = k(c);
    w_west(c) = (i > 0) ? harmonic(kc, k(c - 1)) * ax : 0.0;
    if (j + gy0 > 0) {
      const double ks = (j > 0) ? k(c - static_cast<std::size_t>(nx)) : kh(i);
      w_south(c) = harmonic(kc, ks) * ay;
    } else {
      w_south(c) = 0.0;
    }
    if (j + 1 == ny) {
      w_north_halo(i) = (j + gy0 + 1 < gy) ? harmonic(kc, kh(nx + i)) * ay : 0.0;
    }
    double bc = 0.0;
    if (xd && i == 0) bc += 2.0 * kc * ax;
    if (xd && i + 1 == nx) bc += 2.0 * kc * ax;
    if (yd && j + gy0 == 0) bc += 2.0 * kc * ay;
    if (yd && j + gy0 + 1 == gy) bc += 2.0 * kc * ay;
    w_bc(c) = bc;
  }
};

template <class Exec>
struct BuildDiagonal {
  ConstRealView<Exec> w_west, w_south, w_north_halo, w_bc;
  RealView<Exec> diag;
  int nx, ny;
  KOKKOS_INLINE_FUNCTION void operator()(int j, int i) const {
    const std::size_t c = static_cast<std::size_t>(j) * static_cast<std::size_t>(nx) +
                          static_cast<std::size_t>(i);
    double acc = w_bc(c) + w_west(c) + w_south(c);
    if (i + 1 < nx) acc += w_west(c + 1);
    acc += (j + 1 < ny) ? w_south(c + static_cast<std::size_t>(nx)) : w_north_halo(i);
    diag(c) = acc;
  }
};

template <class Exec>
struct StencilAction {
  ConstRealView<Exec> u, uh, w_west, w_south, w_north_halo, w_bc;
  RealView<Exec> out;
  int nx, ny, gy0, gy;
  KOKKOS_INLINE_FUNCTION void operator()(int j, int i) const {
    const std::size_t c = static_cast<std::size_t>(j) * static_cast<std::size_t>(nx) +
                          static_cast<std::size_t>(i);
    const double v = u(c);
    double acc = w_bc(c) * v;
    if (i > 0) acc += w_west(c) * (v - u(c - 1));
    if (i + 1 < nx) acc += w_west(c + 1) * (v - u(c + 1));
    if (j + gy0 > 0) {
      const double un = (j > 0) ? u(c - static_cast<std::size_t>(nx)) : uh(i);
      acc += w_south(c) * (v - un);
    }
    if (j + gy0 + 1 < gy) {
      const double un = (j + 1 < ny) ? u(c + static_cast<std::size_t>(nx)) : uh(nx + i);
      const double wn = (j + 1 < ny) ? w_south(c + static_cast<std::size_t>(nx)) : w_north_halo(i);
      acc += wn * (v - un);
    }
    out(c) = acc;
  }
};

template <class Exec>
void rhsImpl(const Exec& exec, ConstRealView<Exec> s, ConstRealView<Exec> k,
             RealView<Exec> out, thermal::BoundaryData faces,
             int nx, int ny, int gy0, int gy, double ax, double ay) {
  if (nx == 0 || ny == 0) return;
  const bool xd = faces.x_faces == thermal::FaceKind::Dirichlet;
  const bool yd = faces.y_faces == thermal::FaceKind::Dirichlet;
  Kokkos::parallel_for("boundary face forcing", Policy2D<Exec>(exec, {0, 0}, {ny, nx}),
      KOKKOS_LAMBDA(int j, int i) {
        const std::size_t c = static_cast<std::size_t>(j) * static_cast<std::size_t>(nx) +
                              static_cast<std::size_t>(i);
        const int gj = gy0 + j;
        double acc = s(c);
        if (xd && i == 0) acc += 2.0 * k(c) * faces.left * ax;
        if (xd && i + 1 == nx) acc += 2.0 * k(c) * faces.right * ax;
        if (yd && gj == 0) acc += 2.0 * k(c) * faces.bottom * ay;
        if (yd && gj + 1 == gy) acc += 2.0 * k(c) * faces.top * ay;
        out(c) = acc;
      });
}

template <class Exec>
void liftImpl(const Exec& exec, RealView<Exec> dst,
              int nx, int local_ny, int ny, int y0, bool xd,
              double low, double high) {
  if (nx == 0 || local_ny == 0 || ny == 0) return;
  Kokkos::parallel_for("boundary linear lift", Policy2D<Exec>(exec, {0, 0}, {local_ny, nx}),
      KOKKOS_LAMBDA(int j, int i) {
        const std::size_t c = static_cast<std::size_t>(j) * static_cast<std::size_t>(nx) +
                              static_cast<std::size_t>(i);
        const double t = xd ? (static_cast<double>(i) + 0.5) / nx
                            : (static_cast<double>(y0 + j) + 0.5) / ny;
        dst(c) = low + (high - low) * t;
      });
}
}  // namespace

template <class Exec>
BoundaryStencil<Exec>::BoundaryStencil(const core::BoundaryGrid& grid,
                                       const thermal::BoundaryData& faces,
                                       const Field<double>& conductivity,
                                       DeviceTransport transport)
    : grid_(grid), faces_(faces),
      conductivity_("boundary conductivity", grid.nx(), grid.localNy(), 1,
                    is_device_exec_v<Exec> ? FieldResidency::Device : FieldResidency::Host),
      k_halos_("boundary coefficient halos", 2 * std::size_t(grid.nx())),
      u_halos_("boundary iterate halos", 2 * std::size_t(grid.nx())),
      w_west_("boundary west weights", std::size_t(grid.nx()) * std::size_t(grid.localNy())),
      w_south_("boundary south weights", std::size_t(grid.nx()) * std::size_t(grid.localNy())),
      w_north_halo_("boundary north halo weights", std::size_t(grid.nx())),
      w_bc_("boundary dirichlet weights", std::size_t(grid.nx()) * std::size_t(grid.localNy())),
      diag_("boundary diagonal cache", std::size_t(grid.nx()) * std::size_t(grid.localNy())),
      rows_(grid, 1, transport) {
  core::collectiveGuard(grid_.communicator(), "boundary faces", [&] {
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
    const auto comm = core::toMpiComm(grid_.communicator());
    MPI_Allreduce(packed, reduced, 12, MPI_DOUBLE, MPI_MIN, comm);
    for (int k = 0; k < 6; ++k) {
      if (reduced[k] != -reduced[k + 6])
        throw std::invalid_argument("BoundaryStencil: boundary faces differ across ranks");
    }
  }
  setConductivity(conductivity);
}

template <class Exec>
void BoundaryStencil<Exec>::rebuildCoefficients() {
  const int nx = grid_.nx();
  const int ny = grid_.localNy();
  if (nx == 0 || ny == 0) return;
  const int gy0 = grid_.localY0();
  const int gy = grid_.ny();
  const double ax = 1.0 / (grid_.hx() * grid_.hx());
  const double ay = 1.0 / (grid_.hy() * grid_.hy());
  const bool xd = faces_.x_faces == thermal::FaceKind::Dirichlet;
  const bool yd = faces_.y_faces == thermal::FaceKind::Dirichlet;
  const ConstRealView<Exec> k = FieldAccess::view<Exec>(conductivity_, true);
  const Exec exec;
  Kokkos::parallel_for(
      "boundary build face weights", Policy2D<Exec>(exec, {0, 0}, {ny, nx}),
      BuildFaceWeights<Exec>{k, k_halos_, w_west_, w_south_, w_north_halo_, w_bc_,
                             nx, ny, gy0, gy, ax, ay, xd, yd});
  Kokkos::parallel_for(
      "boundary build diagonal", Policy2D<Exec>(exec, {0, 0}, {ny, nx}),
      BuildDiagonal<Exec>{w_west_, w_south_, w_north_halo_, w_bc_, diag_, nx, ny});
}

template <class Exec>
void BoundaryStencil<Exec>::setConductivity(const Field<double>& conductivity) {
  core::collectiveGuard(grid_.communicator(), "boundary conductivity", [&] {
    check(conductivity);
    if (!positiveConductivity<Exec>(FieldAccess::view<Exec>(conductivity, true)))
      throw std::invalid_argument("conductivity must be finite and positive");
  });
  conductivity_.copyFrom(conductivity);
  if (grid_.size() > 1) {
    rows_.exchange({{FieldAccess::view<Exec>(conductivity_, true), 0, k_halos_}});
  }
  rebuildCoefficients();
}

template <class Exec>
void BoundaryStencil<Exec>::check(const Field<double>& field) const {
  FieldAccess::check<Exec>(field);
  if (field.shape3() != conductivity_.shape3())
    throw std::invalid_argument("boundary stencil: wrong local slab shape");
}

template <class Exec>
void BoundaryStencil<Exec>::apply(const Field<double>& input, Field<double>& output) {
  core::collectiveGuard(grid_.communicator(), "boundary apply", [&] {
    check(input);
    check(output);
    if (&input == &output) throw std::invalid_argument("operator cannot apply in place");
  });
  applyUnchecked(input, output);
}

template <class Exec>
void BoundaryStencil<Exec>::applyUnchecked(const Field<double>& input, Field<double>& output) {
  if (grid_.size() > 1) {
    rows_.exchange({{FieldAccess::view<Exec>(input, true), 0, u_halos_}});
  }
  evaluate(&input, output);
}

template <class Exec>
void BoundaryStencil<Exec>::diagonal(Field<double>& output) const {
  check(output);
  if (output.size() > 0) {
    const Exec exec;
    Kokkos::deep_copy(exec, FieldAccess::view<Exec>(output, false), diag_);
  }
  FieldAccess::markWritten<Exec>(output);
}

template <class Exec>
void BoundaryStencil<Exec>::evaluate(const Field<double>* input, Field<double>& output) const {
  const std::size_t n = output.size();
  const int nx = grid_.nx();
  const int ny = grid_.localNy();
  if (n == 0 || nx == 0 || ny == 0) {
    FieldAccess::markWritten<Exec>(output);
    return;
  }
  if (input == nullptr) {
    const Exec exec;
    Kokkos::deep_copy(exec, FieldAccess::view<Exec>(output, false), diag_);
    FieldAccess::markWritten<Exec>(output);
    return;
  }
  const ConstRealView<Exec> u = FieldAccess::view<Exec>(*input, true);
  const auto out = FieldAccess::view<Exec>(output, false);
  const int gy0 = grid_.localY0(), gy = grid_.ny();
  const Exec exec;
  Kokkos::parallel_for(
      "boundary homogeneous stencil", Policy2D<Exec>(exec, {0, 0}, {ny, nx}),
      StencilAction<Exec>{u, u_halos_, w_west_, w_south_, w_north_halo_, w_bc_,
                          out, nx, ny, gy0, gy});
  FieldAccess::markWritten<Exec>(output);
}

template <class Exec>
void BoundaryStencil<Exec>::rhs(const Field<double>& source, Field<double>& output) const {
  check(source);
  check(output);
  if (&source == &output) throw std::invalid_argument("boundary RHS requires distinct buffers");
  const int nx = grid_.nx();
  const int ny = grid_.localNy();
  if (nx > 0 && ny > 0) {
    const ConstRealView<Exec> s = FieldAccess::view<Exec>(source, true);
    const ConstRealView<Exec> k = FieldAccess::view<Exec>(conductivity_, true);
    const auto out = FieldAccess::view<Exec>(output, false);
    const int gy0 = grid_.localY0(), gy = grid_.ny();
    const double ax = 1.0 / (grid_.hx() * grid_.hx());
    const double ay = 1.0 / (grid_.hy() * grid_.hy());
    const Exec exec;
    rhsImpl<Exec>(exec, s, k, out, faces_, nx, ny, gy0, gy, ax, ay);
  }
  FieldAccess::markWritten<Exec>(output);
}

template <class Exec>
void BoundaryStencil<Exec>::lift(Field<double>& output) const {
  check(output);
  const int nx = grid_.nx(), local_ny = grid_.localNy(), ny = grid_.ny(), y0 = grid_.localY0();
  if (nx > 0 && local_ny > 0 && ny > 0) {
    const auto dst = FieldAccess::view<Exec>(output, false);
    const bool xd = faces_.x_faces == thermal::FaceKind::Dirichlet;
    const double low = xd ? faces_.left : faces_.bottom;
    const double high = xd ? faces_.right : faces_.top;
    const Exec exec;
    liftImpl<Exec>(exec, dst, nx, local_ny, ny, y0, xd, low, high);
  }
  FieldAccess::markWritten<Exec>(output);
}

template class BoundaryStencil<HostExec>;
#ifdef ALOUETTE_HAVE_GPU
template class BoundaryStencil<DeviceExec>;
#endif

}  // namespace alouette::detail
