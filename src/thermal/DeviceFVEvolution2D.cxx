// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file DeviceFVEvolution2D.cxx
 * \brief Portable Kokkos resident 2D mixed-boundary FV evolution implementation.
 * \author Tommaso Barani
 */
#include "DeviceFVEvolution2D.h"

#include "../core/ExecSpace.h"
#include "../core/FieldAccess.h"
#include "../core/MpiComm.h"
#include "alouette/core/Collective.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace alouette::detail {
namespace {

constexpr int kFaceBottom = 0;
constexpr int kFaceTop = 1;
constexpr int kFaceLeft = 2;
constexpr int kFaceCount = 4;

template <class Exec>
using Policy2D = Kokkos::MDRangePolicy<
    Exec, Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>;

template <class Exec>
Field<double> makeSlab(const core::BoundaryGrid& g, const char* name) {
  const FieldResidency residency =
      is_device_exec_v<Exec> ? FieldResidency::Device : FieldResidency::Host;
  return Field<double>(name, g.nx(), g.localNy(), 1, residency);
}

KOKKOS_INLINE_FUNCTION double harmonicNonNeg(double a, double b) {
  const double s = a + b;
  return (s > 0.0) ? (2.0 * a * b / s) : 0.0;
}

template <class Exec>
bool allFiniteNonNeg(const ConstRealView<Exec>& k) {
  if (k.extent(0) == 0) {
    return true;
  }
  std::size_t bad = 0;
  const Exec exec;
  Kokkos::parallel_reduce(
      "fv2d check diffusivity", RangePolicy<Exec>(exec, 0, k.extent(0)),
      KOKKOS_LAMBDA(std::size_t i, std::size_t& count) {
        if (!Kokkos::isfinite(k(i)) || k(i) < 0.0) {
          ++count;
        }
      },
      bad);
  return bad == 0;
}

template <class Exec>
bool allFinitePositive(const ConstRealView<Exec>& d) {
  if (d.extent(0) == 0) {
    return true;
  }
  std::size_t bad = 0;
  const Exec exec;
  Kokkos::parallel_reduce(
      "fv2d check diagonal", RangePolicy<Exec>(exec, 0, d.extent(0)),
      KOKKOS_LAMBDA(std::size_t i, std::size_t& count) {
        if (!Kokkos::isfinite(d(i)) || !(d(i) > 0.0)) {
          ++count;
        }
      },
      bad);
  return bad == 0;
}

template <class Exec>
struct EvalExprKernel {
  CompiledExpr expr;
  ConstRealView<Exec> u;
  RealView<Exec> out;
  KOKKOS_INLINE_FUNCTION void operator()(std::size_t i) const {
    const double val = u(i);
    out(i) = expr.eval(&val);
  }
};

template <class Exec>
struct BuildWeightsKernel {
  ConstRealView<Exec> k, kh;
  RealView<Exec> w_west, w_south, w_north_halo, w_bc;
  int nx, ny, gy0, gy;
  double ax, ay;
  bool xd, yd;
  KOKKOS_INLINE_FUNCTION void operator()(int j, int i) const {
    const std::size_t c =
        static_cast<std::size_t>(j) * static_cast<std::size_t>(nx) +
        static_cast<std::size_t>(i);
    const double kc = k(c);
    w_west(c) = (i > 0) ? harmonicNonNeg(kc, k(c - 1)) * ax : 0.0;
    if (j + gy0 > 0) {
      const double ks = (j > 0) ? k(c - static_cast<std::size_t>(nx)) : kh(i);
      w_south(c) = harmonicNonNeg(kc, ks) * ay;
    } else {
      w_south(c) = 0.0;
    }
    if (j + 1 == ny) {
      w_north_halo(i) =
          (j + gy0 + 1 < gy) ? harmonicNonNeg(kc, kh(nx + i)) * ay : 0.0;
    }
    double bc = 0.0;
    if (xd && i == 0) {
      bc += 2.0 * kc * ax;
    }
    if (xd && i + 1 == nx) {
      bc += 2.0 * kc * ax;
    }
    if (yd && j + gy0 == 0) {
      bc += 2.0 * kc * ay;
    }
    if (yd && j + gy0 + 1 == gy) {
      bc += 2.0 * kc * ay;
    }
    w_bc(c) = bc;
  }
};

template <class Exec>
struct BuildDiagonalKernel {
  ConstRealView<Exec> w_west, w_south, w_north_halo, w_bc;
  RealView<Exec> diag;
  int nx, ny;
  double mass_val;
  KOKKOS_INLINE_FUNCTION void operator()(int j, int i) const {
    const std::size_t c =
        static_cast<std::size_t>(j) * static_cast<std::size_t>(nx) +
        static_cast<std::size_t>(i);
    double acc = mass_val + w_bc(c) + w_west(c) + w_south(c);
    if (i + 1 < nx) {
      acc += w_west(c + 1);
    }
    acc += (j + 1 < ny) ? w_south(c + static_cast<std::size_t>(nx))
                        : w_north_halo(i);
    diag(c) = acc;
  }
};

template <class Exec>
struct BuildRhsKernel {
  ConstRealView<Exec> u_prev, reaction, k;
  RealView<Exec> rhs;
  bool has_reaction;
  double mass_val, ax, ay;
  int nx, ny, gy0, gy;
  bool xd, yd;
  double left, right, bottom, top;
  KOKKOS_INLINE_FUNCTION void operator()(int j, int i) const {
    const std::size_t c =
        static_cast<std::size_t>(j) * static_cast<std::size_t>(nx) +
        static_cast<std::size_t>(i);
    const int gj = gy0 + j;
    double acc = mass_val * u_prev(c) + (has_reaction ? reaction(c) : 0.0);
    const double kc = k(c);
    if (xd && i == 0) {
      acc += 2.0 * kc * left * ax;
    }
    if (xd && i + 1 == nx) {
      acc += 2.0 * kc * right * ax;
    }
    if (yd && gj == 0) {
      acc += 2.0 * kc * bottom * ay;
    }
    if (yd && gj + 1 == gy) {
      acc += 2.0 * kc * top * ay;
    }
    rhs(c) = acc;
  }
};

template <class Exec>
struct ApplyEvolutionKernel {
  ConstRealView<Exec> u, uh, w_west, w_south, w_north_halo, w_bc;
  RealView<Exec> out;
  int nx, ny, gy0, gy;
  double mass_val;
  KOKKOS_INLINE_FUNCTION void operator()(int j, int i) const {
    const std::size_t c =
        static_cast<std::size_t>(j) * static_cast<std::size_t>(nx) +
        static_cast<std::size_t>(i);
    const double v = u(c);
    double acc = (mass_val + w_bc(c)) * v;
    if (i > 0) {
      acc += w_west(c) * (v - u(c - 1));
    }
    if (i + 1 < nx) {
      acc += w_west(c + 1) * (v - u(c + 1));
    }
    if (j + gy0 > 0) {
      const double un = (j > 0) ? u(c - static_cast<std::size_t>(nx)) : uh(i);
      acc += w_south(c) * (v - un);
    }
    if (j + gy0 + 1 < gy) {
      const double un =
          (j + 1 < ny) ? u(c + static_cast<std::size_t>(nx)) : uh(nx + i);
      const double wn =
          (j + 1 < ny) ? w_south(c + static_cast<std::size_t>(nx))
                       : w_north_halo(i);
      acc += wn * (v - un);
    }
    out(c) = acc;
  }
};

template <class Exec>
struct JacobiInvKernel {
  ConstRealView<Exec> r, d;
  RealView<Exec> z;
  KOKKOS_INLINE_FUNCTION void operator()(std::size_t i) const {
    z(i) = r(i) / d(i);
  }
};

template <class Exec>
struct SumFieldKernel {
  ConstRealView<Exec> f;
  KOKKOS_INLINE_FUNCTION void operator()(std::size_t i, double& acc) const {
    acc += f(i);
  }
};

template <class Exec>
struct FaceFluxYKernel {
  ConstRealView<Exec> k, u;
  int row_offset;
  double q_area, t_face;
  KOKKOS_INLINE_FUNCTION void operator()(int i, double& acc) const {
    const std::size_t c =
        static_cast<std::size_t>(row_offset) + static_cast<std::size_t>(i);
    acc += q_area * k(c) * (u(c) - t_face);
  }
};

template <class Exec>
struct FaceFluxXKernel {
  ConstRealView<Exec> k, u;
  int nx, col;
  double q_area, t_face;
  KOKKOS_INLINE_FUNCTION void operator()(int j, double& acc) const {
    const std::size_t c =
        static_cast<std::size_t>(col) +
        static_cast<std::size_t>(nx) * static_cast<std::size_t>(j);
    acc += q_area * k(c) * (u(c) - t_face);
  }
};

MPI_Comm commOf(const core::BoundaryGrid& g) {
  return core::toMpiComm(g.communicator());
}

}  // namespace

template <class Exec>
FVEvolution2D<Exec>::FVEvolution2D(const core::BoundaryGrid& grid,
                                   DeviceTransport transport)
    : grid_(grid),
      d_(makeSlab<Exec>(grid, "fv2d_d")),
      rhs_(makeSlab<Exec>(grid, "fv2d_rhs")),
      x_(makeSlab<Exec>(grid, "fv2d_x")),
      res_(makeSlab<Exec>(grid, "fv2d_res")),
      z_(makeSlab<Exec>(grid, "fv2d_z")),
      p_(makeSlab<Exec>(grid, "fv2d_p")),
      ap_(makeSlab<Exec>(grid, "fv2d_ap")),
      diag_(makeSlab<Exec>(grid, "fv2d_diag")),
      k_halos_("fv2d_k_halos", 2 * static_cast<std::size_t>(grid.nx())),
      u_halos_("fv2d_u_halos", 2 * static_cast<std::size_t>(grid.nx())),
      w_west_("fv2d_w_west", static_cast<std::size_t>(grid.nx()) *
                                 static_cast<std::size_t>(grid.localNy())),
      w_south_("fv2d_w_south", static_cast<std::size_t>(grid.nx()) *
                                   static_cast<std::size_t>(grid.localNy())),
      w_north_halo_("fv2d_w_north_halo", static_cast<std::size_t>(grid.nx())),
      w_bc_("fv2d_w_bc", static_cast<std::size_t>(grid.nx()) *
                             static_cast<std::size_t>(grid.localNy())),
      rows_(grid, 1, transport) {}

template <class Exec>
void FVEvolution2D<Exec>::checkField(const Field<double>& field,
                                     const char* label) const {
  FieldAccess::check<Exec>(field);
  if (field.shape3() != d_.shape3()) {
    throw std::invalid_argument(std::string("FVEvolution2D: ") + label +
                                " local slab shape mismatch");
  }
}

template <class Exec>
void FVEvolution2D<Exec>::validateFaces(const core::BoundaryData& faces) const {
  core::collectiveGuard(grid_.communicator(), "FVEvolution2D faces", [&] {
    const auto supported = [](core::FaceKind kind) {
      return kind == core::FaceKind::Insulated ||
             kind == core::FaceKind::Dirichlet;
    };
    if (!supported(faces.x_faces) || !supported(faces.y_faces)) {
      throw std::invalid_argument("invalid FaceKind");
    }
    if (faces.x_faces == core::FaceKind::Insulated &&
        (faces.left != 0.0 || faces.right != 0.0)) {
      throw std::invalid_argument("non-zero value on insulated x face");
    }
    if (faces.y_faces == core::FaceKind::Insulated &&
        (faces.bottom != 0.0 || faces.top != 0.0)) {
      throw std::invalid_argument("non-zero value on insulated y face");
    }
    for (double v : {faces.left, faces.right, faces.bottom, faces.top}) {
      if (!std::isfinite(v)) {
        throw std::invalid_argument("non-finite boundary face value");
      }
    }
  });
}

template <class Exec>
void FVEvolution2D<Exec>::exchangeAndBuildWeights(
    const core::BoundaryData& faces, bool uniform_constant, double const_val) {
  const int nx = grid_.nx();
  const int ny = grid_.localNy();
  if (uniform_constant) {
    Kokkos::deep_copy(Exec(), k_halos_, const_val);
  } else if (grid_.size() > 1) {
    rows_.exchange({{FieldAccess::view<Exec>(d_, true), 0, k_halos_}});
  }
  if (nx > 0 && ny > 0) {
    const int gy0 = grid_.localY0();
    const int gy = grid_.ny();
    const double ax = 1.0 / (grid_.hx() * grid_.hx());
    const double ay = 1.0 / (grid_.hy() * grid_.hy());
    const bool xd = (faces.x_faces == core::FaceKind::Dirichlet);
    const bool yd = (faces.y_faces == core::FaceKind::Dirichlet);
    const ConstRealView<Exec> k = FieldAccess::view<Exec>(d_, true);
    const Exec exec;
    Kokkos::parallel_for(
        "fv2d build face weights", Policy2D<Exec>(exec, {0, 0}, {ny, nx}),
        BuildWeightsKernel<Exec>{k, k_halos_, w_west_, w_south_, w_north_halo_,
                                 w_bc_, nx, ny, gy0, gy, ax, ay, xd, yd});
  }
  cached_faces_ = faces;
  has_d_ = true;
}

template <class Exec>
void FVEvolution2D<Exec>::setDiffusivity(const Field<double>& diffusivity,
                                         const core::BoundaryData& faces) {
  validateFaces(faces);
  core::collectiveGuard(grid_.communicator(), "FVEvolution2D diffusivity", [&] {
    checkField(diffusivity, "diffusivity");
    if (!allFiniteNonNeg<Exec>(FieldAccess::view<Exec>(diffusivity, true))) {
      throw std::invalid_argument(
          "diffusivity must be finite and non-negative");
    }
  });
  d_.copyFrom(diffusivity);
  exchangeAndBuildWeights(faces, false, 0.0);
}

template <class Exec>
void FVEvolution2D<Exec>::setDiffusivityConstant(
    double constant_D, const core::BoundaryData& faces) {
  validateFaces(faces);
  core::collectiveGuard(grid_.communicator(), "FVEvolution2D diffusivity", [&] {
    if (!std::isfinite(constant_D) || constant_D < 0.0) {
      throw std::invalid_argument(
          "constant diffusivity must be finite and non-negative");
    }
  });
  FieldOps::fill(d_, constant_D);
  exchangeAndBuildWeights(faces, true, constant_D);
}

template <class Exec>
void FVEvolution2D<Exec>::evaluateDiffusivityExpr(
    const CompiledExpr& expr, const Field<double>& u,
    const core::BoundaryData& faces) {
  validateFaces(faces);
  core::collectiveGuard(grid_.communicator(), "FVEvolution2D diffusivity expr",
                        [&] {
                          if (expr.n_vars > 1) {
                            throw std::invalid_argument(
                                "diffusivity expression accepts at most 1 "
                                "variable");
                          }
                          checkField(u, "u");
                        });
  if (u.size() > 0) {
    const ConstRealView<Exec> uv = FieldAccess::view<Exec>(u, true);
    const RealView<Exec> dv = FieldAccess::view<Exec>(d_, false);
    const Exec exec;
    Kokkos::parallel_for("fv2d eval diffusivity expr",
                         RangePolicy<Exec>(exec, 0, u.size()),
                         EvalExprKernel<Exec>{expr, uv, dv});
    exec.fence();
  }
  FieldAccess::markWritten<Exec>(d_);
  core::collectiveGuard(grid_.communicator(), "FVEvolution2D diffusivity expr",
                        [&] {
                          if (!allFiniteNonNeg<Exec>(
                                  FieldAccess::view<Exec>(d_, true))) {
                            throw std::invalid_argument(
                                "diffusivity expression produced negative or "
                                "non-finite value");
                          }
                        });
  exchangeAndBuildWeights(faces, false, 0.0);
}

template <class Exec>
void FVEvolution2D<Exec>::applyOperator(const Field<double>& in,
                                        double mass_val, Field<double>& out) {
  if (grid_.size() > 1) {
    rows_.exchange({{FieldAccess::view<Exec>(in, true), 0, u_halos_}});
  }
  const int nx = grid_.nx();
  const int ny = grid_.localNy();
  if (nx > 0 && ny > 0) {
    const ConstRealView<Exec> uv = FieldAccess::view<Exec>(in, true);
    const RealView<Exec> ov = FieldAccess::view<Exec>(out, false);
    const int gy0 = grid_.localY0();
    const int gy = grid_.ny();
    const Exec exec;
    Kokkos::parallel_for(
        "fv2d apply evolution", Policy2D<Exec>(exec, {0, 0}, {ny, nx}),
        ApplyEvolutionKernel<Exec>{uv, u_halos_, w_west_, w_south_,
                                   w_north_halo_, w_bc_, ov, nx, ny, gy0, gy,
                                   mass_val});
  }
  FieldAccess::markWritten<Exec>(out);
}

template <class Exec>
double FVEvolution2D<Exec>::inner(const Field<double>& a,
                                  const Field<double>& b) const {
  const double sum = (&a == &b) ? FieldOps::sumSquares(a) : FieldOps::dot(a, b);
  const double local = sum * grid_.cellMeasure();
  double global = 0.0;
  MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM, commOf(grid_));
  return global;
}

template <class Exec>
BoundaryConductionReport FVEvolution2D<Exec>::solveStep(
    const Field<double>& u_prev, const Field<double>* reaction, double mass_val,
    const core::BoundaryData& faces, Field<double>& u_next, int max_iter,
    double rtol, double atol) {
  validateFaces(faces);
  core::collectiveGuard(grid_.communicator(), "FVEvolution2D solveStep", [&] {
    if (!has_d_) {
      throw std::logic_error("diffusivity has not been set");
    }
    checkField(u_prev, "u_prev");
    checkField(u_next, "u_next");
    if (reaction != nullptr) {
      checkField(*reaction, "reaction");
    }
    if (!std::isfinite(mass_val) || !(mass_val > 0.0)) {
      throw std::invalid_argument("mass_val must be finite and > 0");
    }
    if (max_iter < 1 || !std::isfinite(rtol) || rtol < 0.0 ||
        !std::isfinite(atol) || atol < 0.0) {
      throw std::invalid_argument("invalid PCG parameters");
    }
    if (!FieldOps::finite(u_prev)) {
      throw std::invalid_argument("non-finite u_prev");
    }
    if (reaction != nullptr && !FieldOps::finite(*reaction)) {
      throw std::invalid_argument("non-finite reaction");
    }
  });

  const int nx = grid_.nx();
  const int ny = grid_.localNy();
  if (nx > 0 && ny > 0) {
    const int gy0 = grid_.localY0();
    const int gy = grid_.ny();
    const double ax = 1.0 / (grid_.hx() * grid_.hx());
    const double ay = 1.0 / (grid_.hy() * grid_.hy());
    const bool xd = (faces.x_faces == core::FaceKind::Dirichlet);
    const bool yd = (faces.y_faces == core::FaceKind::Dirichlet);
    const ConstRealView<Exec> uv = FieldAccess::view<Exec>(u_prev, true);
    const ConstRealView<Exec> kv = FieldAccess::view<Exec>(d_, true);
    const ConstRealView<Exec> rv =
        reaction != nullptr ? FieldAccess::view<Exec>(*reaction, true)
                            : ConstRealView<Exec>();
    const RealView<Exec> rhsv = FieldAccess::view<Exec>(rhs_, false);
    const RealView<Exec> dv = FieldAccess::view<Exec>(diag_, false);
    const Exec exec;
    Kokkos::parallel_for(
        "fv2d build rhs", Policy2D<Exec>(exec, {0, 0}, {ny, nx}),
        BuildRhsKernel<Exec>{uv, rv, kv, rhsv, reaction != nullptr, mass_val,
                             ax, ay, nx, ny, gy0, gy, xd, yd, faces.left,
                             faces.right, faces.bottom, faces.top});
    Kokkos::parallel_for(
        "fv2d build diag", Policy2D<Exec>(exec, {0, 0}, {ny, nx}),
        BuildDiagonalKernel<Exec>{w_west_, w_south_, w_north_halo_, w_bc_, dv,
                                  nx, ny, mass_val});
  }
  FieldAccess::markWritten<Exec>(rhs_);
  FieldAccess::markWritten<Exec>(diag_);

  core::collectiveGuard(grid_.communicator(), "FVEvolution2D diagonal", [&] {
    if (!allFinitePositive<Exec>(FieldAccess::view<Exec>(diag_, true))) {
      throw std::runtime_error("non-positive or non-finite Jacobi diagonal");
    }
  });

  // Initial guess x_ = u_prev, initial residual res_ = rhs_ - A x_.
  x_.copyFrom(u_prev);
  applyOperator(x_, mass_val, ap_);
  FieldOps::combine(res_, rhs_, 0.0);
  FieldOps::axpy(res_, -1.0, ap_);

  const auto bb_rr = FieldOps::dotPair(rhs_, rhs_, res_);
  double local_norms[2] = {bb_rr[0] * grid_.cellMeasure(),
                           bb_rr[1] * grid_.cellMeasure()};
  double global_norms[2] = {0.0, 0.0};
  MPI_Allreduce(local_norms, global_norms, 2, MPI_DOUBLE, MPI_SUM,
                commOf(grid_));
  const double rhs_norm = std::sqrt(std::max(global_norms[0], 0.0));
  double r_norm = std::sqrt(std::max(global_norms[1], 0.0));
  const double target = atol + rtol * rhs_norm;
  if (!std::isfinite(rhs_norm) || !std::isfinite(r_norm) ||
      !std::isfinite(target)) {
    throw std::runtime_error("FVEvolution2D: non-finite initial residual norm");
  }

  auto accept = [&](int it, double residual) {
    const std::string refusal = core::collectiveFailure(
        FieldOps::finite(x_), "FVEvolution2D: non-finite solution",
        grid_.communicator());
    if (!refusal.empty()) {
      throw std::runtime_error(refusal);
    }
    u_next.copyFrom(x_);
    return BoundaryConductionReport{it, residual, rhs_norm};
  };

  if (r_norm <= target) {
    return accept(0, r_norm);
  }

  auto apply_jacobi = [&]() {
    if (z_.size() > 0) {
      const Exec exec;
      Kokkos::parallel_for(
          "fv2d jacobi inv", RangePolicy<Exec>(exec, 0, z_.size()),
          JacobiInvKernel<Exec>{FieldAccess::view<Exec>(res_, true),
                                FieldAccess::view<Exec>(diag_, true),
                                FieldAccess::view<Exec>(z_, false)});
    }
    FieldAccess::markWritten<Exec>(z_);
  };

  auto start_dir = [&]() {
    apply_jacobi();
    const double rz = inner(res_, z_);
    if (!std::isfinite(rz) || rz <= 0.0) {
      throw std::runtime_error(
          "FVEvolution2D: non-positive/non-finite r.P^-1.r");
    }
    FieldOps::combine(p_, z_, 0.0);
    return rz;
  };

  double rz = start_dir();
  for (int it = 0; it < max_iter; ++it) {
    applyOperator(p_, mass_val, ap_);
    const double pap = inner(p_, ap_);
    if (!std::isfinite(pap) || pap <= 0.0) {
      throw std::runtime_error(
          "FVEvolution2D: PCG breakdown at iteration " +
          std::to_string(it + 1));
    }
    const double alpha = rz / pap;
    FieldOps::axpy(x_, alpha, p_);
    FieldOps::axpy(res_, -alpha, ap_);

    apply_jacobi();
    const auto pair = FieldOps::dotPair(res_, res_, z_);
    double local[2] = {pair[0] * grid_.cellMeasure(),
                       pair[1] * grid_.cellMeasure()};
    double global[2] = {0.0, 0.0};
    MPI_Allreduce(local, global, 2, MPI_DOUBLE, MPI_SUM, commOf(grid_));
    r_norm = std::sqrt(std::max(global[0], 0.0));
    if (!std::isfinite(r_norm) || !std::isfinite(global[1])) {
      throw std::runtime_error("FVEvolution2D: non-finite PCG residual");
    }
    if (r_norm <= target) {
      applyOperator(x_, mass_val, ap_);
      FieldOps::combine(res_, rhs_, 0.0);
      FieldOps::axpy(res_, -1.0, ap_);
      r_norm = std::sqrt(std::max(inner(res_, res_), 0.0));
      if (!std::isfinite(r_norm)) {
        throw std::runtime_error("FVEvolution2D: non-finite true residual");
      }
      if (r_norm <= target) {
        return accept(it + 1, r_norm);
      }
      rz = start_dir();
    } else {
      if (global[1] <= 0.0) {
        throw std::runtime_error("FVEvolution2D: non-positive r.P^-1.r");
      }
      FieldOps::combine(p_, z_, global[1] / rz);
      rz = global[1];
    }
  }
  throw std::runtime_error("FVEvolution2D: PCG failed to converge in " +
                           std::to_string(max_iter) +
                           " iterations (residual=" + std::to_string(r_norm) +
                           ")");
}

template <class Exec>
double FVEvolution2D<Exec>::boundaryFluxOut(
    int face, const Field<double>& u, const core::BoundaryData& faces) const {
  if (face < 0 || face >= kFaceCount) {
    throw std::invalid_argument(
        "FVEvolution2D::boundaryFluxOut: face must be 0 bottom, 1 top, "
        "2 left, 3 right");
  }
  if (!has_d_) {
    throw std::logic_error(
        "FVEvolution2D::boundaryFluxOut: diffusivity has not been set");
  }
  checkField(u, "u");
  const bool y_face = (face == kFaceBottom || face == kFaceTop);
  if (y_face && faces.y_faces != core::FaceKind::Dirichlet) {
    return 0.0;
  }
  if (!y_face && faces.x_faces != core::FaceKind::Dirichlet) {
    return 0.0;
  }
  const int nx = grid_.nx();
  const int ny = grid_.localNy();
  const int gj0 = grid_.localY0();
  double local = 0.0;
  const Exec exec;
  const ConstRealView<Exec> kv = FieldAccess::view<Exec>(d_, true);
  const ConstRealView<Exec> uv = FieldAccess::view<Exec>(u, true);
  if (y_face) {
    const bool is_bottom = (face == kFaceBottom);
    const double t_face = is_bottom ? faces.bottom : faces.top;
    const int row = is_bottom ? 0 : ny - 1;
    const bool owns = is_bottom ? (gj0 == 0) : (gj0 + ny == grid_.ny());
    if (owns && ny > 0 && nx > 0) {
      const double q_area = grid_.hx() / (0.5 * grid_.hy());
      Kokkos::parallel_reduce(
          "fv2d flux y", RangePolicy<Exec>(exec, 0, nx),
          FaceFluxYKernel<Exec>{kv, uv, row * nx, q_area, t_face}, local);
    }
  } else {
    const bool is_left = (face == kFaceLeft);
    const double t_face = is_left ? faces.left : faces.right;
    const int col = is_left ? 0 : nx - 1;
    if (ny > 0 && nx > 0) {
      const double q_area = grid_.hy() / (0.5 * grid_.hx());
      Kokkos::parallel_reduce(
          "fv2d flux x", RangePolicy<Exec>(exec, 0, ny),
          FaceFluxXKernel<Exec>{kv, uv, nx, col, q_area, t_face}, local);
    }
  }
  double global = 0.0;
  MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM, commOf(grid_));
  return global;
}

template <class Exec>
double FVEvolution2D<Exec>::integrateField(const Field<double>& f) const {
  checkField(f, "f");
  double local = 0.0;
  if (f.size() > 0) {
    const Exec exec;
    Kokkos::parallel_reduce(
        "fv2d integrate", RangePolicy<Exec>(exec, 0, f.size()),
        SumFieldKernel<Exec>{FieldAccess::view<Exec>(f, true)}, local);
  }
  local *= grid_.cellMeasure();
  double global = 0.0;
  MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM, commOf(grid_));
  return global;
}

template class FVEvolution2D<HostExec>;
#ifdef ALOUETTE_HAVE_GPU
template class FVEvolution2D<DeviceExec>;
#endif

}  // namespace alouette::detail
