// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file FVOperator2D.cxx
 * \brief Cell-centred 2D mixed-boundary finite-volume operator implementation.
 * \author Tommaso Barani
 */
#include "alouette/core/FVOperator2D.h"

#include "alouette/core/Collective.h"
#include "MpiComm.h"

#include <algorithm>
#include <cmath>
#include <mpi.h>
#include <stdexcept>
#include <string>

namespace alouette::core {
namespace {

constexpr int kFaceBottom = 0;
constexpr int kFaceTop = 1;
constexpr int kFaceLeft = 2;
constexpr int kFaceCount = 4;

bool valid_face_kind(FaceKind kind) noexcept {
  return kind == FaceKind::Insulated || kind == FaceKind::Dirichlet;
}

}  // namespace

FVOperator2D::FVOperator2D(BoundaryGrid grid, BoundaryData faces)
    : grid_(std::move(grid)),
      faces_(faces),
      exchanger_(grid_) {
  if (!valid_face_kind(faces_.x_faces) || !valid_face_kind(faces_.y_faces)) {
    throw std::invalid_argument("FVOperator2D: invalid FaceKind");
  }
  if (faces_.x_faces == FaceKind::Insulated && (faces_.left != 0.0 || faces_.right != 0.0)) {
    throw std::invalid_argument("FVOperator2D: non-zero prescribed data on insulated x faces");
  }
  if (faces_.y_faces == FaceKind::Insulated && (faces_.bottom != 0.0 || faces_.top != 0.0)) {
    throw std::invalid_argument("FVOperator2D: non-zero prescribed data on insulated y faces");
  }
  for (const double v : {faces_.left, faces_.right, faces_.bottom, faces_.top}) {
    if (!std::isfinite(v)) {
      throw std::invalid_argument("FVOperator2D: non-finite boundary value");
    }
  }
}

void FVOperator2D::check_host_slab(const Field<double>& f, const char* what) const {
  const auto want = std::array<int, 3>{grid_.nx(), grid_.local_ny(), 1};
  if (f.residency() != FieldResidency::Host || f.shape3() != want) {
    throw std::invalid_argument(std::string("FVOperator2D: ") + what +
                                " must be a Host slab matching (nx, local_ny, 1)");
  }
}

void FVOperator2D::set_conductivity(const Field<double>& k, bool allow_zero) {
  const auto want = std::array<int, 3>{grid_.nx(), grid_.local_ny(), 1};
  bool shape_ok = (k.residency() == FieldResidency::Host && k.shape3() == want);
  if (!shape_ok) {
    const std::string refusal = collective_failure(
        false, "conductivity must be a Host slab matching (nx, local_ny, 1)",
        grid_.communicator());
    throw std::invalid_argument("FVOperator2D::set_conductivity: " + refusal);
  }
  set_conductivity(std::span<const double>(k.host_data(), k.size()), allow_zero);
}

void FVOperator2D::set_conductivity(std::span<const double> k, bool allow_zero) {
  const std::size_t n = static_cast<std::size_t>(grid_.nx()) *
                        static_cast<std::size_t>(grid_.local_ny());
  bool local_ok = (k.size() == n);
  std::string why;
  if (!local_ok) {
    why = "conductivity slab length mismatch";
  } else {
    for (std::size_t c = 0; c < n; ++c) {
      const double v = k[c];
      if (!std::isfinite(v) || (allow_zero ? (v < 0.0) : (v <= 0.0))) {
        local_ok = false;
        why = std::string("conductivity must be finite and ") +
              (allow_zero ? "non-negative" : "positive") + " at every cell";
        break;
      }
    }
  }
  const std::string refusal = collective_failure(local_ok, why, grid_.communicator());
  if (!refusal.empty()) {
    throw std::invalid_argument("FVOperator2D::set_conductivity: " + refusal);
  }

  k_.assign(k.begin(), k.end());
  exchanger_.exchange_into(k_.data(), k_halo_);
  const SlabHaloView kh = k_halo_.view();

  const int nx = grid_.nx();
  const int ny = grid_.local_ny();
  const int gy0 = grid_.local_y0();
  const int gy = grid_.ny();
  face_x_.resize(n);
  face_y_.resize(n + static_cast<std::size_t>(nx));

  for (int j = 0; j < ny; ++j) {
    const int gj = gy0 + j;
    const double* krow = kh.row_ptr(j);
    const double* kbelow = kh.below_row(j);
    const std::size_t row_off = static_cast<std::size_t>(nx) * static_cast<std::size_t>(j);
    for (int i = 0; i < nx; ++i) {
      const std::size_t c = row_off + static_cast<std::size_t>(i);
      face_x_[c] = (i > 0) ? harmonic_face(krow[i], krow[i - 1]) : 0.0;
      face_y_[c] = (gj > 0) ? harmonic_face(krow[i], kbelow[i]) : 0.0;
    }
  }
  if (ny > 0) {
    const int jlast = ny - 1;
    const int gj = gy0 + jlast;
    const double* krow = kh.row_ptr(jlast);
    const double* kabove = kh.above;
    const std::size_t base = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
    for (int i = 0; i < nx; ++i) {
      face_y_[base + static_cast<std::size_t>(i)] =
          (gj + 1 < gy) ? harmonic_face(krow[i], kabove[i]) : 0.0;
    }
  }
  has_k_ = true;
}

void FVOperator2D::apply(const Field<double>* mass, const Field<double>& u,
                         Field<double>& out) const {
  check_host_slab(u, "input");
  check_host_slab(out, "output");
  std::span<const double> mass_span;
  if (mass != nullptr) {
    check_host_slab(*mass, "mass");
    mass_span = std::span<const double>(mass->host_data(), mass->size());
  }
  apply(mass_span, std::span<const double>(u.host_data(), u.size()),
        std::span<double>(out.host_data(), out.size()));
}

void FVOperator2D::apply(std::span<const double> mass, std::span<const double> u,
                         std::span<double> out) const {
  if (!has_k_) {
    throw std::invalid_argument("FVOperator2D::apply: conductivity has not been set");
  }
  const std::size_t n = k_.size();
  if (u.size() != n || out.size() != n || (!mass.empty() && mass.size() != n)) {
    throw std::invalid_argument("FVOperator2D::apply: slab size mismatch");
  }
  if (u.data() == out.data()) {
    throw std::invalid_argument("FVOperator2D::apply: output must not alias input");
  }
  const SlabHaloView uh = exchanger_.exchange(u.data());
  const int nx = grid_.nx();
  const int ny = grid_.local_ny();
  const int gy0 = grid_.local_y0();
  const int gy = grid_.ny();
  const double ihx2 = 1.0 / (grid_.hx() * grid_.hx());
  const double ihy2 = 1.0 / (grid_.hy() * grid_.hy());
  const bool x_dir = (faces_.x_faces == FaceKind::Dirichlet);
  const bool y_dir = (faces_.y_faces == FaceKind::Dirichlet);
  const bool has_mass = !mass.empty();
  const double* m = has_mass ? mass.data() : nullptr;
  const double* kd = k_.data();
  const double* fx = face_x_.data();
  const double* fy = face_y_.data();
  double* w = out.data();

  for (int j = 0; j < ny; ++j) {
    const int gj = gy0 + j;
    const bool has_below = (gj > 0);
    const bool has_above = (gj + 1 < gy);
    const double* urow = uh.row_ptr(j);
    const double* ubelow = uh.below_row(j);
    const double* uabove = uh.above_row(j);
    const std::size_t row_off = static_cast<std::size_t>(nx) * static_cast<std::size_t>(j);
    for (int i = 0; i < nx; ++i) {
      const std::size_t c = row_off + static_cast<std::size_t>(i);
      const double uc = urow[i];
      const double kc = kd[c];
      double acc = has_mass ? m[c] * uc : 0.0;

      if (i > 0) {
        acc += fx[c] * (uc - urow[i - 1]) * ihx2;
      } else if (x_dir) {
        acc += 2.0 * kc * uc * ihx2;
      }
      if (i + 1 < nx) {
        acc += fx[c + 1] * (uc - urow[i + 1]) * ihx2;
      } else if (x_dir) {
        acc += 2.0 * kc * uc * ihx2;
      }
      if (has_below) {
        acc += fy[c] * (uc - ubelow[i]) * ihy2;
      } else if (y_dir) {
        acc += 2.0 * kc * uc * ihy2;
      }
      if (has_above) {
        acc += fy[c + static_cast<std::size_t>(nx)] * (uc - uabove[i]) * ihy2;
      } else if (y_dir) {
        acc += 2.0 * kc * uc * ihy2;
      }
      w[c] = acc;
    }
  }
}

void FVOperator2D::diagonal(const Field<double>* mass, Field<double>& out) const {
  check_host_slab(out, "output");
  std::span<const double> mass_span;
  if (mass != nullptr) {
    check_host_slab(*mass, "mass");
    mass_span = std::span<const double>(mass->host_data(), mass->size());
  }
  diagonal(mass_span, std::span<double>(out.host_data(), out.size()));
}

void FVOperator2D::diagonal(std::span<const double> mass, std::span<double> out) const {
  if (!has_k_) {
    throw std::invalid_argument("FVOperator2D::diagonal: conductivity has not been set");
  }
  const std::size_t n = k_.size();
  if (out.size() != n || (!mass.empty() && mass.size() != n)) {
    throw std::invalid_argument("FVOperator2D::diagonal: slab size mismatch");
  }
  const int nx = grid_.nx();
  const int ny = grid_.local_ny();
  const int gy0 = grid_.local_y0();
  const int gy = grid_.ny();
  const double ihx2 = 1.0 / (grid_.hx() * grid_.hx());
  const double ihy2 = 1.0 / (grid_.hy() * grid_.hy());
  const bool x_dir = (faces_.x_faces == FaceKind::Dirichlet);
  const bool y_dir = (faces_.y_faces == FaceKind::Dirichlet);
  const bool has_mass = !mass.empty();

  for (int j = 0; j < ny; ++j) {
    const int gj = gy0 + j;
    const bool has_below = (gj > 0);
    const bool has_above = (gj + 1 < gy);
    const std::size_t row_off = static_cast<std::size_t>(nx) * static_cast<std::size_t>(j);
    for (int i = 0; i < nx; ++i) {
      const std::size_t c = row_off + static_cast<std::size_t>(i);
      const double kc = k_[c];
      double d = has_mass ? mass[c] : 0.0;
      if (i > 0) d += face_x_[c] * ihx2;
      else if (x_dir) d += 2.0 * kc * ihx2;
      if (i + 1 < nx) d += face_x_[c + 1] * ihx2;
      else if (x_dir) d += 2.0 * kc * ihx2;
      if (has_below) d += face_y_[c] * ihy2;
      else if (y_dir) d += 2.0 * kc * ihy2;
      if (has_above) d += face_y_[c + static_cast<std::size_t>(nx)] * ihy2;
      else if (y_dir) d += 2.0 * kc * ihy2;
      out[c] = d;
    }
  }
}

void FVOperator2D::boundary_rhs(Field<double>& out) const {
  check_host_slab(out, "output");
  boundary_rhs(std::span<double>(out.host_data(), out.size()));
}

void FVOperator2D::boundary_rhs(std::span<double> out) const {
  if (!has_k_) {
    throw std::invalid_argument("FVOperator2D::boundary_rhs: conductivity has not been set");
  }
  if (out.size() != k_.size()) {
    throw std::invalid_argument("FVOperator2D::boundary_rhs: slab size mismatch");
  }
  std::fill(out.begin(), out.end(), 0.0);
  const int nx = grid_.nx();
  const int ny = grid_.local_ny();
  const int gj0 = grid_.local_y0();
  const double ihx2 = 1.0 / (grid_.hx() * grid_.hx());
  const double ihy2 = 1.0 / (grid_.hy() * grid_.hy());

  if (faces_.y_faces == FaceKind::Dirichlet) {
    if (gj0 == 0 && ny > 0) {
      for (int i = 0; i < nx; ++i) {
        const std::size_t c = static_cast<std::size_t>(i);
        out[c] += 2.0 * k_[c] * faces_.bottom * ihy2;
      }
    }
    if (gj0 + ny == grid_.ny() && ny > 0) {
      const std::size_t row_off = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny - 1);
      for (int i = 0; i < nx; ++i) {
        const std::size_t c = row_off + static_cast<std::size_t>(i);
        out[c] += 2.0 * k_[c] * faces_.top * ihy2;
      }
    }
  }
  if (faces_.x_faces == FaceKind::Dirichlet && nx > 0) {
    for (int j = 0; j < ny; ++j) {
      const std::size_t c = static_cast<std::size_t>(nx) * static_cast<std::size_t>(j);
      out[c] += 2.0 * k_[c] * faces_.left * ihx2;
      const std::size_t cr = c + static_cast<std::size_t>(nx - 1);
      out[cr] += 2.0 * k_[cr] * faces_.right * ihx2;
    }
  }
}

void FVOperator2D::evaluate_lift(Field<double>& ell) const {
  check_host_slab(ell, "lift");
  evaluate_lift(std::span<double>(ell.host_data(), ell.size()));
}

void FVOperator2D::evaluate_lift(std::span<double> ell) const {
  const bool x_dir = (faces_.x_faces == FaceKind::Dirichlet);
  const bool y_dir = (faces_.y_faces == FaceKind::Dirichlet);
  if (x_dir == y_dir) {
    throw std::invalid_argument(
        "FVOperator2D::evaluate_lift: requires exactly one Dirichlet axis");
  }
  const int nx = grid_.nx();
  const int ny = grid_.local_ny();
  if (ell.size() != static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny)) {
    throw std::invalid_argument("FVOperator2D::evaluate_lift: slab size mismatch");
  }
  if (y_dir) {
    for (int j = 0; j < ny; ++j) {
      const double t = (static_cast<double>(grid_.local_y0() + j) + 0.5) /
                       static_cast<double>(grid_.ny());
      const double value = faces_.bottom + (faces_.top - faces_.bottom) * t;
      const std::size_t row_off = static_cast<std::size_t>(nx) * static_cast<std::size_t>(j);
      for (int i = 0; i < nx; ++i) {
        ell[row_off + static_cast<std::size_t>(i)] = value;
      }
    }
  } else {
    for (int i = 0; i < nx; ++i) {
      const double t = (static_cast<double>(i) + 0.5) / static_cast<double>(nx);
      const double value = faces_.left + (faces_.right - faces_.left) * t;
      for (int j = 0; j < ny; ++j) {
        ell[static_cast<std::size_t>(i) + static_cast<std::size_t>(nx) * static_cast<std::size_t>(j)] =
            value;
      }
    }
  }
}

double FVOperator2D::boundary_flux_out(int face, const Field<double>& u) const {
  check_host_slab(u, "field");
  return boundary_flux_out(face, std::span<const double>(u.host_data(), u.size()));
}

double FVOperator2D::boundary_flux_out(int face, std::span<const double> u) const {
  if (face < 0 || face >= kFaceCount) {
    throw std::invalid_argument(
        "FVOperator2D::boundary_flux_out: face must be 0 bottom, 1 top, 2 left, 3 right");
  }
  if (!has_k_) {
    throw std::invalid_argument("FVOperator2D::boundary_flux_out: conductivity has not been set");
  }
  if (u.size() != k_.size()) {
    throw std::invalid_argument("FVOperator2D::boundary_flux_out: slab size mismatch");
  }
  const bool y_face = (face == kFaceBottom || face == kFaceTop);
  if (y_face && faces_.y_faces != FaceKind::Dirichlet) return 0.0;
  if (!y_face && faces_.x_faces != FaceKind::Dirichlet) return 0.0;

  const int nx = grid_.nx();
  const int ny = grid_.local_ny();
  const int gj0 = grid_.local_y0();
  double local = 0.0;
  if (y_face) {
    const bool is_bottom = (face == kFaceBottom);
    const double t_face = is_bottom ? faces_.bottom : faces_.top;
    const int row = is_bottom ? 0 : ny - 1;
    const bool owns_face = is_bottom ? (gj0 == 0) : (gj0 + ny == grid_.ny());
    if (owns_face && ny > 0) {
      const double q_area = grid_.hx() / (0.5 * grid_.hy());
      const std::size_t row_off = static_cast<std::size_t>(nx) * static_cast<std::size_t>(row);
      for (int i = 0; i < nx; ++i) {
        const std::size_t c = row_off + static_cast<std::size_t>(i);
        local += q_area * k_[c] * (u[c] - t_face);
      }
    }
  } else {
    const bool is_left = (face == kFaceLeft);
    const double t_face = is_left ? faces_.left : faces_.right;
    const int col = is_left ? 0 : nx - 1;
    const double q_area = grid_.hy() / (0.5 * grid_.hx());
    for (int j = 0; j < ny; ++j) {
      const std::size_t c =
          static_cast<std::size_t>(col) + static_cast<std::size_t>(nx) * static_cast<std::size_t>(j);
      local += q_area * k_[c] * (u[c] - t_face);
    }
  }
  double global = 0.0;
  MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM,
                to_mpi_comm(grid_.communicator()));
  return global;
}

}  // namespace alouette::core
