// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file bc_dense_oracle.h
 * \brief An independently transcribed dense assembly of the mixed-boundary
 *        conduction operator, for the boundary gates to compare against.
 * \author Tommaso Barani
 *
 * This header exists so the oracle and the production code can be written by
 * different hands and disagree. It is a direct transcription of
 * the discrete positive operator A = -div(a grad) with no reference to
 * thermal::BoundaryConduction, and it is O(n^3): fine on the tiny grids here and
 * useless beyond them, which is the correct trade-off for a check.
 */
#pragma once

#include "alouette/thermal/BoundaryConduction.h"

#include <cmath>
#include <stdexcept>
#include <vector>

namespace bcoracle {

/**
 * \brief A row-major dense matrix with the few operations the oracle needs.
 */
class Matrix {
 public:
  /// \brief Square `n x n`, zero-initialised.
  /// \param n Order of the matrix.
  explicit Matrix(int n) : n_(n), d_(static_cast<std::size_t>(n) * n, 0.0) {}
  /// \brief Mutable (i, j) entry.
  /// \param i Row.
  /// \param j Column.
  /// \return A reference to the entry.
  double& at(int i, int j) { return d_[static_cast<std::size_t>(i) * n_ + j]; }
  /// \brief Const (i, j) entry.
  /// \param i Row.
  /// \param j Column.
  /// \return The entry.
  double at(int i, int j) const { return d_[static_cast<std::size_t>(i) * n_ + j]; }
  /// \brief Order of the square matrix.
  /// \return `n_`.
  int size() const { return n_; }
  /// \brief The row-major storage, for the Gaussian elimination to work in place.
  /// \return A reference to the `n * n` entries.
  std::vector<double>& data() { return d_; }

  /**
   * \brief Multiply by a vector.
   * \param x   Length `size()`.
   * \param y   Length `size()`, overwritten.
   */
  void apply(const std::vector<double>& x, std::vector<double>& y) const {
    for (int i = 0; i < n_; ++i) {
      double s = 0.0;
      for (int j = 0; j < n_; ++j) s += at(i, j) * x[j];
      y[i] = s;
    }
  }

  /**
   * \brief Solve `M x = b` (Gaussian elimination, partial pivoting).
   * \param b Right-hand side, length `size()`.
   * \return The solution.
   * \throws std::runtime_error On a zero pivot.
   */
  std::vector<double> solve(const std::vector<double>& b) const {
    std::vector<double> a(d_);
    std::vector<double> x(b);
    auto e = [&](int i, int j) -> double& {
      return a[static_cast<std::size_t>(i) * n_ + j];
    };
    for (int kk = 0; kk < n_; ++kk) {
      int piv = kk;
      double best = std::abs(e(kk, kk));
      for (int i = kk + 1; i < n_; ++i) {
        if (std::abs(e(i, kk)) > best) {
          best = std::abs(e(i, kk));
          piv = i;
        }
      }
      if (best == 0.0) throw std::runtime_error("bcoracle: zero pivot");
      if (piv != kk) {
        for (int j = 0; j < n_; ++j) std::swap(e(kk, j), e(piv, j));
        std::swap(x[kk], x[piv]);
      }
      for (int i = kk + 1; i < n_; ++i) {
        const double f = e(i, kk) / e(kk, kk);
        if (f == 0.0) continue;
        for (int j = kk; j < n_; ++j) e(i, j) -= f * e(kk, j);
        x[i] -= f * x[kk];
      }
    }
    for (int i = n_ - 1; i >= 0; --i) {
      double s = x[i];
      for (int j = i + 1; j < n_; ++j) s -= e(i, j) * x[j];
      x[i] = s / e(i, i);
    }
    return x;
  }

 private:
  int n_;
  std::vector<double> d_;
};

/// Flatten (i, j) in the x-fastest order the fields use.
/// \param i Column index along the fast axis.
/// \param j Row index along the slow axis.
/// \param nx Cells along the fast axis.
/// \return The flat index in that order.
inline int index_of(int i, int j, int nx) {
  return i + nx * j;
}

/**
 * \brief Assemble `A_hom`: the cell-centred operator with the HOMOGENEOUS face
 *        conditions, from the section 4.1 rules.
 *
 * \param nx     Cells along x.
 * \param ny     Cells along y.
 * \param hx     Cell size along x.
 * \param hy     Cell size along y.
 * \param k      Cell conductivities, x-fastest, length nx*ny (all > 0).
 * \param faces  The face kinds.
 * \return The matrix.
 */
inline Matrix assemble(const int nx, const int ny, const double hx,
                       const double hy, const std::vector<double>& k,
                       const alouette::thermal::BoundaryData& faces) {
  using alouette::thermal::FaceKind;
  Matrix m(nx * ny);
  const double ihx2 = 1.0 / (hx * hx);
  const double ihy2 = 1.0 / (hy * hy);
  const bool xd = (faces.x_faces == FaceKind::Dirichlet);
  const bool yd = (faces.y_faces == FaceKind::Dirichlet);
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      const int c = index_of(i, j, nx);
      const double kc = k[c];
      // x direction: an interior bond, or the half-cell to a prescribed face.
      // NO wrap: cell 0 has no left neighbour and cell nx-1 has no right one.
      if (i > 0) {
        const double kf = 2.0 * kc * k[c - 1] / (kc + k[c - 1]);
        m.at(c, c) += kf * ihx2;
        m.at(c, c - 1) -= kf * ihx2;
      } else if (xd) {
        m.at(c, c) += 2.0 * kc * ihx2;
      }
      if (i < nx - 1) {
        const double kf = 2.0 * kc * k[c + 1] / (kc + k[c + 1]);
        m.at(c, c) += kf * ihx2;
        m.at(c, c + 1) -= kf * ihx2;
      } else if (xd) {
        m.at(c, c) += 2.0 * kc * ihx2;
      }
      // y direction.
      if (j > 0) {
        const double kf = 2.0 * kc * k[c - nx] / (kc + k[c - nx]);
        m.at(c, c) += kf * ihy2;
        m.at(c, c - nx) -= kf * ihy2;
      } else if (yd) {
        m.at(c, c) += 2.0 * kc * ihy2;
      }
      if (j < ny - 1) {
        const double kf = 2.0 * kc * k[c + nx] / (kc + k[c + nx]);
        m.at(c, c) += kf * ihy2;
        m.at(c, c + nx) -= kf * ihy2;
      } else if (yd) {
        m.at(c, c) += 2.0 * kc * ihy2;
      }
    }
  }
  return m;
}

/**
 * \brief The boundary-data right-hand side `b_bc` (the prescribed values, and
 *        nothing else: the homogeneous matrix carries no data of its own).
 *
 * \param nx   Cells along x.
 * \param ny   Cells along y.
 * \param hx   Cell size along x.
 * \param hy   Cell size along y.
 * \param k    Cell conductivities.
 * \param faces Face kinds and prescribed temperatures.
 * \return The vector.
 */
inline std::vector<double> boundary_rhs(
    const int nx, const int ny, const double hx, const double hy,
    const std::vector<double>& k,
    const alouette::thermal::BoundaryData& faces) {
  using alouette::thermal::FaceKind;
  std::vector<double> b(static_cast<std::size_t>(nx) * ny, 0.0);
  const double ihx2 = 1.0 / (hx * hx);
  const double ihy2 = 1.0 / (hy * hy);
  if (faces.y_faces == FaceKind::Dirichlet) {
    for (int i = 0; i < nx; ++i) {
      b[index_of(i, 0, nx)] += 2.0 * k[index_of(i, 0, nx)] * faces.bottom * ihy2;
      const int top = index_of(i, ny - 1, nx);
      b[top] += 2.0 * k[top] * faces.top * ihy2;
    }
  }
  if (faces.x_faces == FaceKind::Dirichlet) {
    for (int j = 0; j < ny; ++j) {
      const int l = index_of(0, j, nx);
      const int r = index_of(nx - 1, j, nx);
      b[l] += 2.0 * k[l] * faces.left * ihx2;
      b[r] += 2.0 * k[r] * faces.right * ihx2;
    }
  }
  return b;
}

/**
 * \brief The linear lift at cell centres (relative coordinate, as section 4.3).
 *
 * \param nx    Cells along x.
 * \param ny    Cells along y.
 * \param faces Which axis carries the prescribed pair.
 * \return The lift, x-fastest.
 */
inline std::vector<double> lift(const int nx, const int ny,
                                const alouette::thermal::BoundaryData& faces) {
  using alouette::thermal::FaceKind;
  std::vector<double> ell(static_cast<std::size_t>(nx) * ny, 0.0);
  if (faces.y_faces == FaceKind::Dirichlet) {
    for (int j = 0; j < ny; ++j) {
      const double t = (j + 0.5) / static_cast<double>(ny);
      const double v = faces.bottom + (faces.top - faces.bottom) * t;
      for (int i = 0; i < nx; ++i) ell[index_of(i, j, nx)] = v;
    }
  } else {
    for (int i = 0; i < nx; ++i) {
      const double t = (i + 0.5) / static_cast<double>(nx);
      const double v = faces.left + (faces.right - faces.left) * t;
      for (int j = 0; j < ny; ++j) ell[index_of(i, j, nx)] = v;
    }
  }
  return ell;
}

/**
 * \brief Solve the mixed-boundary problem DIRECTLY (dense, O(n^3)) and return the
 *        temperature `T = ell + theta`.
 *
 * The system being solved is the lift-subtracted one, `A_hom theta = S + b_bc -
 * A_hom ell`, whose unknown is the PERTURBATION. Adding the lift back is what
 * makes the result a temperature. This is not a formality: the version of this
 * helper that omitted it returned a smooth, plausible, positive field that
 * satisfied its own system to round-off and was offset from the answer by the
 * lift itself (here ~415 K). A check that compared residuals would have called it
 * correct; only a field-to-field comparison sees it, which is why that is the
 * form used.
 *
 * \param nx    Cells along x.
 * \param ny    Cells along y.
 * \param hx    Cell size along x.
 * \param hy    Cell size along y.
 * \param k     Cell conductivities.
 * \param s     Cell sources.
 * \param faces Face data.
 * \return The temperature field, x-fastest.
 */
inline std::vector<double> solve(const int nx, const int ny, const double hx,
                                const double hy, const std::vector<double>& k,
                                const std::vector<double>& s,
                                const alouette::thermal::BoundaryData& faces) {
  const Matrix a = assemble(nx, ny, hx, hy, k, faces);
  std::vector<double> rhs = s;
  const std::vector<double> b = boundary_rhs(nx, ny, hx, hy, k, faces);
  for (std::size_t c = 0; c < rhs.size(); ++c) rhs[c] += b[c];
  const std::vector<double> ell = lift(nx, ny, faces);
  std::vector<double> ae(ell.size(), 0.0);
  a.apply(ell, ae);
  for (std::size_t c = 0; c < rhs.size(); ++c) rhs[c] -= ae[c];
  std::vector<double> theta = a.solve(rhs);
  for (std::size_t c = 0; c < theta.size(); ++c) theta[c] += ell[c];  // T = ell + theta
  return theta;
}

}  // namespace bcoracle
