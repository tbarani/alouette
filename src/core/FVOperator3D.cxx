// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file FVOperator3D.cxx
 * \brief Implementation of the Host constant-coefficient 3D Cartesian FV prototype.
 * \author Tommaso Barani
 */
#include "alouette/core/FVOperator3D.h"

#include "core/MpiComm.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace alouette::core {
namespace {

bool validKind(FaceKind k) noexcept {
  return k == FaceKind::Insulated || k == FaceKind::Dirichlet;
}

constexpr int kTagDown = 310;
constexpr int kTagUp = 311;

}  // namespace

FVOperator3D::FVOperator3D(BoundaryGrid3D grid, BoundaryData3D faces,
                           double diffusivity)
    : grid_(std::move(grid)),
      faces_(faces),
      diffusivity_(diffusivity),
      below_plane_(static_cast<std::size_t>(grid_.nx()) *
                       static_cast<std::size_t>(grid_.ny()),
                   0.0),
      above_plane_(static_cast<std::size_t>(grid_.nx()) *
                       static_cast<std::size_t>(grid_.ny()),
                   0.0) {
  if (!std::isfinite(diffusivity_) || diffusivity_ < 0.0) {
    throw std::invalid_argument(
        "FVOperator3D: diffusivity must be finite and >= 0");
  }
  if (!validKind(faces_.x_faces) || !validKind(faces_.y_faces) ||
      !validKind(faces_.z_faces)) {
    throw std::invalid_argument("FVOperator3D: invalid FaceKind");
  }
  if (faces_.x_faces == FaceKind::Insulated &&
      (faces_.left != 0.0 || faces_.right != 0.0)) {
    throw std::invalid_argument(
        "FVOperator3D: non-zero prescribed data on insulated x faces");
  }
  if (faces_.y_faces == FaceKind::Insulated &&
      (faces_.south != 0.0 || faces_.north != 0.0)) {
    throw std::invalid_argument(
        "FVOperator3D: non-zero prescribed data on insulated y faces");
  }
  if (faces_.z_faces == FaceKind::Insulated &&
      (faces_.bottom != 0.0 || faces_.top != 0.0)) {
    throw std::invalid_argument(
        "FVOperator3D: non-zero prescribed data on insulated z faces");
  }
  for (double v : {faces_.left, faces_.right, faces_.south, faces_.north,
                   faces_.bottom, faces_.top}) {
    if (!std::isfinite(v)) {
      throw std::invalid_argument("FVOperator3D: non-finite boundary value");
    }
  }
}

void FVOperator3D::validateSteadySolvable() const {
  if (diffusivity_ <= 0.0) {
    throw std::invalid_argument(
        "FVOperator3D: steady solve requires strictly positive diffusivity");
  }
  if (faces_.x_faces == FaceKind::Insulated &&
      faces_.y_faces == FaceKind::Insulated &&
      faces_.z_faces == FaceKind::Insulated) {
    throw std::invalid_argument(
        "FVOperator3D: all-Insulated steady problem is singular (constant null "
        "space)");
  }
}

void FVOperator3D::checkHostSlab(const Field<double>& f,
                                 const char* label) const {
  const std::array<int, 3> want{grid_.nx(), grid_.ny(), grid_.localNz()};
  if (f.residency() != FieldResidency::Host || f.shape3() != want) {
    throw std::invalid_argument(
        std::string("FVOperator3D: ") + label +
        " must be a Host slab matching (nx, ny, localNz)");
  }
}

void FVOperator3D::exchangeZHalos(std::span<const double> u) const {
  if (grid_.size() <= 1) {
    return;
  }
  const int nx = grid_.nx();
  const int ny = grid_.ny();
  const int lnz = grid_.localNz();
  const int plane_n = nx * ny;
  const int rank = grid_.rank();
  const int size = grid_.size();
  const int below_rank = (rank > 0) ? (rank - 1) : MPI_PROC_NULL;
  const int above_rank = (rank + 1 < size) ? (rank + 1) : MPI_PROC_NULL;
  MPI_Comm comm = toMpiComm(grid_.communicator());

  const double* send_bottom = u.data();
  const double* send_top =
      u.data() + static_cast<std::size_t>(lnz - 1) * static_cast<std::size_t>(plane_n);

  MPI_Sendrecv(send_bottom, plane_n, MPI_DOUBLE, below_rank, kTagDown,
               above_plane_.data(), plane_n, MPI_DOUBLE, above_rank, kTagDown,
               comm, MPI_STATUS_IGNORE);
  MPI_Sendrecv(send_top, plane_n, MPI_DOUBLE, above_rank, kTagUp,
               below_plane_.data(), plane_n, MPI_DOUBLE, below_rank, kTagUp,
               comm, MPI_STATUS_IGNORE);
}

void FVOperator3D::apply(double mass, const Field<double>& u,
                         Field<double>& out) const {
  checkHostSlab(u, "input");
  checkHostSlab(out, "output");
  apply(mass, std::span<const double>(u.hostData(), u.size()),
        std::span<double>(out.hostData(), out.size()));
}

void FVOperator3D::apply(double mass, std::span<const double> u,
                         std::span<double> out) const {
  if (!std::isfinite(mass) || mass < 0.0) {
    throw std::invalid_argument("FVOperator3D::apply: mass must be finite >= 0");
  }
  const std::size_t nx = static_cast<std::size_t>(grid_.nx());
  const std::size_t ny = static_cast<std::size_t>(grid_.ny());
  const std::size_t lnz = static_cast<std::size_t>(grid_.localNz());
  const std::size_t plane = nx * ny;
  const std::size_t total = plane * lnz;
  if (u.size() != total || out.size() != total) {
    throw std::invalid_argument("FVOperator3D::apply: slab size mismatch");
  }
  if (u.data() == out.data()) {
    throw std::invalid_argument(
        "FVOperator3D::apply: output must not alias input");
  }

  exchangeZHalos(u);
  const double dx_coeff = diffusivity_ / (grid_.hx() * grid_.hx());
  const double dy_coeff = diffusivity_ / (grid_.hy() * grid_.hy());
  const double dz_coeff = diffusivity_ / (grid_.hz() * grid_.hz());
  const bool xd = (faces_.x_faces == FaceKind::Dirichlet);
  const bool yd = (faces_.y_faces == FaceKind::Dirichlet);
  const bool zd = (faces_.z_faces == FaceKind::Dirichlet);
  const int gz0 = grid_.localZ0();
  const int gz = grid_.nz();

  for (std::size_t k = 0; k < lnz; ++k) {
    const int gk = gz0 + static_cast<int>(k);
    const bool has_below = (gk > 0);
    const bool has_above = (gk + 1 < gz);
    const double* u_below_plane =
        (k > 0) ? (u.data() + (k - 1) * plane) : below_plane_.data();
    const double* u_above_plane =
        (k + 1 < lnz) ? (u.data() + (k + 1) * plane) : above_plane_.data();
    for (std::size_t j = 0; j < ny; ++j) {
      const std::size_t row = k * plane + j * nx;
      for (std::size_t i = 0; i < nx; ++i) {
        const std::size_t p = j * nx + i;
        const std::size_t c = row + i;
        const double uc = u[c];
        double acc = mass * uc;

        if (i > 0) {
          acc += dx_coeff * (uc - u[c - 1]);
        } else if (xd) {
          acc += 2.0 * dx_coeff * uc;
        }
        if (i + 1 < nx) {
          acc += dx_coeff * (uc - u[c + 1]);
        } else if (xd) {
          acc += 2.0 * dx_coeff * uc;
        }
        if (j > 0) {
          acc += dy_coeff * (uc - u[c - nx]);
        } else if (yd) {
          acc += 2.0 * dy_coeff * uc;
        }
        if (j + 1 < ny) {
          acc += dy_coeff * (uc - u[c + nx]);
        } else if (yd) {
          acc += 2.0 * dy_coeff * uc;
        }
        if (has_below) {
          acc += dz_coeff * (uc - u_below_plane[p]);
        } else if (zd) {
          acc += 2.0 * dz_coeff * uc;
        }
        if (has_above) {
          acc += dz_coeff * (uc - u_above_plane[p]);
        } else if (zd) {
          acc += 2.0 * dz_coeff * uc;
        }
        out[c] = acc;
      }
    }
  }
}

void FVOperator3D::diagonal(double mass, Field<double>& out) const {
  checkHostSlab(out, "output");
  diagonal(mass, std::span<double>(out.hostData(), out.size()));
}

void FVOperator3D::diagonal(double mass, std::span<double> out) const {
  if (!std::isfinite(mass) || mass < 0.0) {
    throw std::invalid_argument(
        "FVOperator3D::diagonal: mass must be finite >= 0");
  }
  const std::size_t nx = static_cast<std::size_t>(grid_.nx());
  const std::size_t ny = static_cast<std::size_t>(grid_.ny());
  const std::size_t lnz = static_cast<std::size_t>(grid_.localNz());
  const std::size_t plane = nx * ny;
  if (out.size() != plane * lnz) {
    throw std::invalid_argument("FVOperator3D::diagonal: slab size mismatch");
  }
  const double dx_coeff = diffusivity_ / (grid_.hx() * grid_.hx());
  const double dy_coeff = diffusivity_ / (grid_.hy() * grid_.hy());
  const double dz_coeff = diffusivity_ / (grid_.hz() * grid_.hz());
  const bool xd = (faces_.x_faces == FaceKind::Dirichlet);
  const bool yd = (faces_.y_faces == FaceKind::Dirichlet);
  const bool zd = (faces_.z_faces == FaceKind::Dirichlet);
  const int gz0 = grid_.localZ0();
  const int gz = grid_.nz();

  for (std::size_t k = 0; k < lnz; ++k) {
    const int gk = gz0 + static_cast<int>(k);
    double dz_diag = 0.0;
    if (gk > 0) {
      dz_diag += dz_coeff;
    } else if (zd) {
      dz_diag += 2.0 * dz_coeff;
    }
    if (gk + 1 < gz) {
      dz_diag += dz_coeff;
    } else if (zd) {
      dz_diag += 2.0 * dz_coeff;
    }
    for (std::size_t j = 0; j < ny; ++j) {
      double dy_diag = 0.0;
      if (j > 0) {
        dy_diag += dy_coeff;
      } else if (yd) {
        dy_diag += 2.0 * dy_coeff;
      }
      if (j + 1 < ny) {
        dy_diag += dy_coeff;
      } else if (yd) {
        dy_diag += 2.0 * dy_coeff;
      }
      const std::size_t row = k * plane + j * nx;
      for (std::size_t i = 0; i < nx; ++i) {
        double dx_diag = 0.0;
        if (i > 0) {
          dx_diag += dx_coeff;
        } else if (xd) {
          dx_diag += 2.0 * dx_coeff;
        }
        if (i + 1 < nx) {
          dx_diag += dx_coeff;
        } else if (xd) {
          dx_diag += 2.0 * dx_coeff;
        }
        out[row + i] = mass + dx_diag + dy_diag + dz_diag;
      }
    }
  }
}

void FVOperator3D::boundaryRhs(Field<double>& out) const {
  checkHostSlab(out, "output");
  boundaryRhs(std::span<double>(out.hostData(), out.size()));
}

void FVOperator3D::boundaryRhs(std::span<double> out) const {
  const std::size_t nx = static_cast<std::size_t>(grid_.nx());
  const std::size_t ny = static_cast<std::size_t>(grid_.ny());
  const std::size_t lnz = static_cast<std::size_t>(grid_.localNz());
  const std::size_t plane = nx * ny;
  if (out.size() != plane * lnz) {
    throw std::invalid_argument(
        "FVOperator3D::boundaryRhs: slab size mismatch");
  }
  std::fill(out.begin(), out.end(), 0.0);
  const double dx_rhs = 2.0 * diffusivity_ / (grid_.hx() * grid_.hx());
  const double dy_rhs = 2.0 * diffusivity_ / (grid_.hy() * grid_.hy());
  const double dz_rhs = 2.0 * diffusivity_ / (grid_.hz() * grid_.hz());
  const int gz0 = grid_.localZ0();
  const int gz = grid_.nz();

  if (faces_.z_faces == FaceKind::Dirichlet) {
    if (gz0 == 0) {
      for (std::size_t p = 0; p < plane; ++p) {
        out[p] += dz_rhs * faces_.bottom;
      }
    }
    if (gz0 + static_cast<int>(lnz) == gz) {
      const std::size_t base = (lnz - 1) * plane;
      for (std::size_t p = 0; p < plane; ++p) {
        out[base + p] += dz_rhs * faces_.top;
      }
    }
  }
  if (faces_.y_faces == FaceKind::Dirichlet) {
    for (std::size_t k = 0; k < lnz; ++k) {
      const std::size_t zbase = k * plane;
      const std::size_t nbase = zbase + (ny - 1) * nx;
      for (std::size_t i = 0; i < nx; ++i) {
        out[zbase + i] += dy_rhs * faces_.south;
        out[nbase + i] += dy_rhs * faces_.north;
      }
    }
  }
  if (faces_.x_faces == FaceKind::Dirichlet) {
    for (std::size_t k = 0; k < lnz; ++k) {
      const std::size_t zbase = k * plane;
      for (std::size_t j = 0; j < ny; ++j) {
        const std::size_t row = zbase + j * nx;
        out[row] += dx_rhs * faces_.left;
        out[row + nx - 1] += dx_rhs * faces_.right;
      }
    }
  }
}

double FVOperator3D::boundaryFluxOut(int face, const Field<double>& u) const {
  checkHostSlab(u, "field");
  return boundaryFluxOut(face, std::span<const double>(u.hostData(), u.size()));
}

double FVOperator3D::boundaryFluxOut(int face, std::span<const double> u) const {
  if (face < 0 || face >= kFaceCount) {
    throw std::invalid_argument(
        "FVOperator3D::boundaryFluxOut: face must be in 0..5");
  }
  const std::size_t nx = static_cast<std::size_t>(grid_.nx());
  const std::size_t ny = static_cast<std::size_t>(grid_.ny());
  const std::size_t lnz = static_cast<std::size_t>(grid_.localNz());
  const std::size_t plane = nx * ny;
  if (u.size() != plane * lnz) {
    throw std::invalid_argument(
        "FVOperator3D::boundaryFluxOut: slab size mismatch");
  }

  double local = 0.0;
  const int gz0 = grid_.localZ0();
  const int gz = grid_.nz();
  if (face == kFaceBottom || face == kFaceTop) {
    if (faces_.z_faces != FaceKind::Dirichlet) {
      return 0.0;
    }
    const bool is_bottom = (face == kFaceBottom);
    const bool owns = is_bottom ? (gz0 == 0) : (gz0 + static_cast<int>(lnz) == gz);
    if (owns) {
      const double q = (grid_.hx() * grid_.hy()) / (0.5 * grid_.hz()) * diffusivity_;
      const double t_face = is_bottom ? faces_.bottom : faces_.top;
      const std::size_t base = is_bottom ? 0 : (lnz - 1) * plane;
      for (std::size_t p = 0; p < plane; ++p) {
        local += q * (u[base + p] - t_face);
      }
    }
  } else if (face == kFaceSouth || face == kFaceNorth) {
    if (faces_.y_faces != FaceKind::Dirichlet) {
      return 0.0;
    }
    const bool is_south = (face == kFaceSouth);
    const double q = (grid_.hx() * grid_.hz()) / (0.5 * grid_.hy()) * diffusivity_;
    const double t_face = is_south ? faces_.south : faces_.north;
    const std::size_t j = is_south ? 0 : (ny - 1);
    for (std::size_t k = 0; k < lnz; ++k) {
      const std::size_t row = k * plane + j * nx;
      for (std::size_t i = 0; i < nx; ++i) {
        local += q * (u[row + i] - t_face);
      }
    }
  } else {
    if (faces_.x_faces != FaceKind::Dirichlet) {
      return 0.0;
    }
    const bool is_left = (face == kFaceLeft);
    const double q = (grid_.hy() * grid_.hz()) / (0.5 * grid_.hx()) * diffusivity_;
    const double t_face = is_left ? faces_.left : faces_.right;
    const std::size_t i = is_left ? 0 : (nx - 1);
    for (std::size_t k = 0; k < lnz; ++k) {
      const std::size_t zbase = k * plane;
      for (std::size_t j = 0; j < ny; ++j) {
        local += q * (u[zbase + j * nx + i] - t_face);
      }
    }
  }

  double global = 0.0;
  MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM,
                toMpiComm(grid_.communicator()));
  return global;
}

}  // namespace alouette::core
