// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_boundary_transform.cxx
 * \brief Gates for BoundaryGrid and the serial DCT-II/DST-II transform: direct
 *        definitions, eigenvectors and eigenvalues against an independently
 *        assembled finite-volume matrix, normalization, refusals.
 * \author Tommaso Barani
 */
#include "alouette/core/BoundaryGrid.h"
#include "alouette/core/Runtime.h"
#include "alouette/fft/RealTransform.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;

/// A round trip and a dense-matrix eigenpair comparison at O(1) amplitudes.
/// Both are floating-point identities on <= 64x64 double data, so the budget is
/// roundoff accumulated over the transforms and the matrix-vector products, not
/// a discretisation error: these are the handoff's checks, and a wrong basis is
/// NOT allowed to pass them.
constexpr double kRoundTripTol = 1e-12;
constexpr double kEigenpairTol = 1e-12;
constexpr double kCoefficientTol = 1e-13;

/// A failure counter, so one run reports every problem instead of stopping at
/// the first (the house's test shape: assert, then keep going where it is free).
int failures = 0;

/**
 * \brief Report a failed expectation.
 * \param condition The predicate that should have held.
 * \param what      Description, printed either way.
 * \return void
 */
void expect(bool condition, const std::string& what) {
  if (condition) {
    std::printf("  ok   %s\n", what.c_str());
  } else {
    std::printf("  FAIL %s\n", what.c_str());
    ++failures;
  }
}

/**
 * \brief Relative L2 norm of (a - b) over equal-length buffers.
 * \param a   First array.
 * \param b   Second array.
 * \param n   Element count.
 * \return `||a - b||_2 / max(||b||_2, tiny)`.
 */
double relative_l2(const double* a, const double* b, std::size_t n) {
  double num = 0.0;
  double den = 0.0;
  for (std::size_t c = 0; c < n; ++c) {
    const double d = a[c] - b[c];
    num += d * d;
    den += b[c] * b[c];
  }
  return std::sqrt(num) / std::max(std::sqrt(den), 1e-300);
}

/// The cosine basis vector `cos(pi p (i + 1/2) / n)`, in the normalization the
/// transform's OWN coefficient convention implies (unnormalized modes: the test
/// compares eigenvectors, and an eigenvector may be scaled freely).
double cosine_vector(int i, int p, int n) {
  return std::cos(kPi * static_cast<double>(p) * (static_cast<double>(i) + 0.5) /
                  static_cast<double>(n));
}

/// The sine basis vector `sin(pi (q + 1) (j + 1/2) / n)`.
double sine_vector(int j, int q, int n) {
  return std::sin(kPi * (static_cast<double>(q) + 1.0) *
                  (static_cast<double>(j) + 0.5) / static_cast<double>(n));
}

/**
 * \brief The basis vector of one axis, by basis kind.
 * \param basis The axis basis.
 * \param i     Cell index.
 * \param mode  Mode index.
 * \param n     Cells along the axis.
 * \return The basis value.
 */
double basis_vector(alouette::fft::RealBasis basis, int i, int mode, int n) {
  return (basis == alouette::fft::RealBasis::CosineII) ? cosine_vector(i, mode, n)
                                                       : sine_vector(i, mode, n);
}

/**
 * \brief A tiny dense row-major matrix.
 *
 * Deliberately dumb: the independent oracle for the eigenvector/eigenvalue and
 * dense-solve checks must be readable at a glance, and a LAPACK dependency to
 * diagonalize a 16x16 matrix would be a worse oracle, not a better one.
 */
class Dense {
 public:
  Dense(int n, int m) : n_(n), m_(m), d_(static_cast<std::size_t>(n) * m, 0.0) {}

  double& at(int i, int j) { return d_[static_cast<std::size_t>(i) * m_ + j]; }
  double at(int i, int j) const { return d_[static_cast<std::size_t>(i) * m_ + j]; }
  int rows() const { return n_; }
  int cols() const { return m_; }

  /**
   * \brief Matrix-vector product `y = M x`.
   * \param x   Input vector, length `cols()`.
   * \param y   Output vector, length `rows()`.
   */
  void apply(const double* x, double* y) const {
    for (int i = 0; i < n_; ++i) {
      double s = 0.0;
      for (int j = 0; j < m_; ++j) s += at(i, j) * x[j];
      y[i] = s;
    }
  }

  /// Largest absolute entry (the scale the eigenpair residual is measured
  /// against, as the handoff specifies).
  double scale() const {
    double s = 0.0;
    for (const double v : d_) s = std::max(s, std::abs(v));
    return s;
  }

  /**
   * \brief Solve `M x = b` by Gaussian elimination with partial pivoting.
   * \param b   Right-hand side, length `rows()` (must equal `cols()`).
   * \return The solution.
   *
   * Only used on the SPD reference operators, which are nonsingular by
   * construction; a zero pivot therefore means the test built the wrong matrix,
   * and it throws rather than returning nonsense.
   */
  std::vector<double> solve(const std::vector<double>& b) const {
    const int n = n_;
    std::vector<double> a(d_);
    std::vector<double> x(b);
    auto aat = [&](int i, int j) -> double& {
      return a[static_cast<std::size_t>(i) * m_ + j];
    };
    for (int k = 0; k < n; ++k) {
      int piv = k;
      double best = std::abs(aat(k, k));
      for (int i = k + 1; i < n; ++i) {
        if (std::abs(aat(i, k)) > best) {
          best = std::abs(aat(i, k));
          piv = i;
        }
      }
      if (best == 0.0) {
        throw std::runtime_error("Dense::solve: zero pivot (singular matrix)");
      }
      if (piv != k) {
        for (int j = 0; j < m_; ++j) std::swap(aat(k, j), aat(piv, j));
        std::swap(x[k], x[piv]);
      }
      for (int i = k + 1; i < n; ++i) {
        const double f = aat(i, k) / aat(k, k);
        if (f == 0.0) continue;
        for (int j = k; j < m_; ++j) aat(i, j) -= f * aat(k, j);
        x[i] -= f * x[k];
      }
    }
    for (int i = n - 1; i >= 0; --i) {
      double s = x[i];
      for (int j = i + 1; j < m_; ++j) s -= aat(i, j) * x[j];
      x[i] = s / aat(i, i);
    }
    return x;
  }

 private:
  int n_;
  int m_;
  std::vector<double> d_;
};

/**
 * \brief Assemble the 1D cell-centred `-div(a grad)` matrix per section 4.1.
 *
 * INDEPENDENTLY transcribed from the handoff's rules (interior face
 * `a_face (u_c - u_n)/h^2`; insulated face: no contribution and NO wrap;
 * Dirichlet face: `+2 a_c/h^2` on the diagonal, `+2 a_c u_b/h^2` on the right).
 * The point of writing it here, cell by cell, is that it shares no line of code
 * with the transform, so a shared mistake cannot hide.
 *
 * \param n     Cells.
 * \param h     Cell size.
 * \param a     Cell coefficient (constant here: the operator the basis
 *              diagonalizes is the constant-coefficient one).
 * \param lower Boundary kind at the first face.
 * \param upper Boundary kind at the last face.
 * \return The `n x n` matrix.
 */
Dense assemble_1d(int n, double h, double a, alouette::fft::RealBasis lower,
                  alouette::fft::RealBasis upper) {
  using alouette::fft::RealBasis;
  Dense m(n, n);
  const double ih2 = 1.0 / (h * h);
  for (int c = 0; c < n; ++c) {
    // Interior faces: the flux between c and its neighbour. Both sides are the
    // same constant a here, so the harmonic face is a itself.
    if (c > 0) {
      m.at(c, c) += a * ih2;
      m.at(c, c - 1) -= a * ih2;
    }
    if (c < n - 1) {
      m.at(c, c) += a * ih2;
      m.at(c, c + 1) -= a * ih2;
    }
    // Boundary faces. CosineII == the insulated (Neumann) axis: the face
    // contribution is zero and there is no periodic wrap. SineII == the
    // homogeneous Dirichlet axis: the diagonal gets 2 a_c / h^2 (the
    // centre-to-face distance is h/2), and the boundary VALUE is the RHS term,
    // which is zero in the homogeneous problem whose eigenvectors these are.
    if (c == 0 && lower == RealBasis::SineII) m.at(c, c) += 2.0 * a * ih2;
    if (c == n - 1 && upper == RealBasis::SineII) m.at(c, c) += 2.0 * a * ih2;
  }
  return m;
}

/**
 * \brief The 2D operator as the Kronecker sum of the two 1D operators.
 *
 * The tensor structure is itself part of what is under test: if the transform's
 * x pass were really transforming along y, the eigenpairs of this matrix would
 * not match the transform's modes.
 *
 * \param ax   1D matrix along x.
 * \param ay   1D matrix along y.
 * \param nx   Cells along x.
 * \param ny   Cells along y.
 * \return The `(nx*ny) x (nx*ny)` matrix in x-fastest order.
 */
Dense kron_sum(const Dense& ax, const Dense& ay, int nx, int ny) {
  Dense m(nx * ny, nx * ny);
  for (int q = 0; q < ny; ++q) {
    for (int p = 0; p < ny; ++p) {
      const double e = ay.at(q, p);
      if (e == 0.0) continue;
      for (int i = 0; i < nx; ++i) {
        m.at(q * nx + i, p * nx + i) += e;
      }
    }
  }
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      for (int i2 = 0; i2 < nx; ++i2) {
        m.at(j * nx + i, j * nx + i2) += ax.at(i, i2);
      }
    }
  }
  return m;
}

/**
 * \brief Check the transform's eigenpairs against the dense matrix, per axis.
 *
 * The residual is the relative eigenpair defect
 * \verbatim
 *   max_i |(A v)_i - lambda v_i| / max_i max(|(A v)_i|, |lambda v_i|),
 * \endverbatim
 * i.e. scale-free in the amplitude of the (deliberately unnormalized) basis
 * vector. The all-insulated constant mode has A v = lambda v = 0, where the
 * numerator must simply BE zero: the denominator is then floored so a real
 * failure still reads as a failure rather than as a 0/0 pass.
 *
 * \param n     Cells.
 * \param h     Cell size.
 * \param basis Axis basis.
 * \param label Case label.
 */
void check_axis_eigenpairs(int n, double h, alouette::fft::RealBasis basis,
                           const std::string& label) {
  using alouette::fft::real_eigenvalue;
  const Dense a = assemble_1d(n, h, 1.0, basis, basis);
  double worst = 0.0;
  for (int mode = 0; mode < n; ++mode) {
    std::vector<double> v(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) v[i] = basis_vector(basis, i, mode, n);
    std::vector<double> av(static_cast<std::size_t>(n), 0.0);
    a.apply(v.data(), av.data());
    const double lambda = real_eigenvalue(basis, mode, n, h);

    double num = 0.0;
    double den = 0.0;
    for (int i = 0; i < n; ++i) {
      // The DIFFEREND is signed: (A v)_i and lambda*v_i are both signed, and
      // taking the absolute value of either inside the difference turns every
      // negative component into a spurious 2.0 "sign flip". The absolute values
      // belong to the denominator (the scale) only.
      const double lv = lambda * v[i];
      num = std::max(num, std::abs(av[i] - lv));
      den = std::max(den, std::max(std::abs(av[i]), std::abs(lv)));
    }
    if (den == 0.0) den = (num == 0.0) ? 1.0 : 1e-300;
    worst = std::max(worst, num / den);
  }
  std::printf("       %-16s n=%-4d h=%-10g worst eigenpair residual=%.3e\n",
              label.c_str(), n, h, worst);
  expect(worst <= kEigenpairTol, label + " eigenpairs match the FV matrix (n=" +
                                    std::to_string(n) + ")");
}

/**
 * \brief Check the 2D eigenpairs (the Kronecker structure and the basis
 *        pairing) for one basis combination.
 *
 * \param nx   Cells along x.
 * \param ny   Cells along y.
 * \param hx   Cell size along x.
 * \param hy   Cell size along y.
 * \param bx   Basis along x.
 * \param by   Basis along y.
 */
void check_box_eigenpairs(int nx, int ny, double hx, double hy,
                          alouette::fft::RealBasis bx,
                          alouette::fft::RealBasis by) {
  using alouette::fft::RealTransform;
  const Dense ax = assemble_1d(nx, hx, 1.0, bx, bx);
  const Dense ay = assemble_1d(ny, hy, 1.0, by, by);
  const Dense a = kron_sum(ax, ay, nx, ny);
  const RealTransform t(nx, ny, hx, hy, bx, by);

  double worst = 0.0;
  std::vector<double> v(static_cast<std::size_t>(nx) * ny, 0.0);
  std::vector<double> av(v.size(), 0.0);
  for (int q = 0; q < ny; ++q) {
    for (int p = 0; p < nx; ++p) {
      std::fill(v.begin(), v.end(), 0.0);
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          v[static_cast<std::size_t>(i) + static_cast<std::size_t>(nx) * j] =
              basis_vector(bx, i, p, nx) * basis_vector(by, j, q, ny);
        }
      }
      a.apply(v.data(), av.data());
      const double lambda = t.eigenvalue(p, q);
      // The same scale-free relative eigenpair defect as the 1D check, with the
      // same signed-difference discipline.
      double num = 0.0;
      double den = 0.0;
      for (std::size_t c = 0; c < v.size(); ++c) {
        const double lv = lambda * v[c];
        num = std::max(num, std::abs(av[c] - lv));
        den = std::max(den, std::max(std::abs(av[c]), std::abs(lv)));
      }
      if (den == 0.0) den = (num == 0.0) ? 1.0 : 1e-300;
      worst = std::max(worst, num / den);
    }
  }
  const std::string label = "2D eigenpairs nx=" + std::to_string(nx) + " ny=" +
                            std::to_string(ny);
  std::printf("       worst 2D eigenpair residual=%.3e\n", worst);
  expect(worst <= kEigenpairTol, label);
}

/**
 * \brief The direct O(N^2) DCT-II / DST-II definitions, as the transform's
 *        independent transcription.
 *
 * \param u     Input samples.
 * \param n     Length.
 * \param basis Which basis.
 * \return The coefficients, `c_m = 2 sum_i u_i v_m(i)`.
 */
std::vector<double> direct_forward(const std::vector<double>& u, int n,
                                   alouette::fft::RealBasis basis) {
  std::vector<double> c(static_cast<std::size_t>(n), 0.0);
  for (int m = 0; m < n; ++m) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += u[i] * basis_vector(basis, i, m, n);
    c[m] = 2.0 * s;
  }
  return c;
}

/**
 * \brief The direct inverse: `u_i = (1/(2n)) [chi_m endpoint weight]`, i.e. the
 *        DCT-III / DST-III sum with the same endpoint weighting FFTW uses.
 *
 * The endpoint rule is the part that a round-trip-only test cannot see, so it
 * is written out here rather than inferred: DCT-III weights the `p = 0` term by
 * 1 and every other term by 2; DST-III weights the LAST mode by 1 (it is the
 * `sin(pi (i+1/2)) = +/-1` mode) and every earlier term by 2.
 *
 * \param c     Coefficients.
 * \param n     Length.
 * \param basis Which basis.
 * \return The samples.
 */
std::vector<double> direct_inverse(const std::vector<double>& c, int n,
                                   alouette::fft::RealBasis basis) {
  std::vector<double> u(static_cast<std::size_t>(n), 0.0);
  const double norm = 1.0 / (2.0 * static_cast<double>(n));
  for (int i = 0; i < n; ++i) {
    double s = 0.0;
    for (int m = 0; m < n; ++m) {
      double weight = 2.0;
      if (basis == alouette::fft::RealBasis::CosineII && m == 0) weight = 1.0;
      if (basis == alouette::fft::RealBasis::SineII && m == n - 1) weight = 1.0;
      s += weight * c[m] * basis_vector(basis, i, m, n);
    }
    u[i] = norm * s;
  }
  return u;
}

/**
 * \brief Line-transform checks: definitions, round trip, input preservation.
 *
 * \param n     Elements per line.
 * \param basis Axis basis.
 * \param label Case label.
 * \param rng   Deterministic generator.
 */
void check_line_transform(int n, alouette::fft::RealBasis basis,
                          const std::string& label, std::mt19937_64& rng) {
  using alouette::fft::RealLineTransform;
  const int howmany = 3;
  const int istride = 2;  // deliberately strided: also exercises the batch layout
  const int idist = 2 * n + 1;
  const RealLineTransform t(n, basis, howmany, istride, idist);
  const int span = t.span();
  std::uniform_real_distribution<double> dist(-1.0, 1.0);

  std::vector<double> in(static_cast<std::size_t>(span), 0.0);
  for (int line = 0; line < howmany; ++line) {
    for (int i = 0; i < n; ++i) {
      in[static_cast<std::size_t>(line * idist + i * istride)] = dist(rng);
    }
  }
  const std::vector<double> frozen = in;

  // Forward vs the direct definition. The measure is a relative L2 per line, NOT
  // a per-coefficient relative error: the coefficients of an O(1) random line
  // span orders of magnitude, and a near-zero coefficient's relative error is
  // dominated by the summation order of the reference sum, not by the transform.
  std::vector<double> coeff(static_cast<std::size_t>(span), 0.0);
  t.forward(in.data(), coeff.data());
  double worst_fwd = 0.0;
  for (int line = 0; line < howmany; ++line) {
    std::vector<double> u(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
      u[i] = in[static_cast<std::size_t>(line * idist + i * istride)];
    }
    const std::vector<double> want = direct_forward(u, n, basis);
    std::vector<double> got(static_cast<std::size_t>(n));
    for (int m = 0; m < n; ++m) {
      got[m] = coeff[static_cast<std::size_t>(line * idist + m * istride)];
    }
    worst_fwd = std::max(worst_fwd, relative_l2(got.data(), want.data(), n));
  }

  // Input bytes must survive the call (the API contract, and the measured
  // heFFTe r2c hazard this project already documents for the other backend).
  bool input_intact = true;
  for (int line = 0; line < howmany; ++line) {
    for (int i = 0; i < n; ++i) {
      const std::size_t c = static_cast<std::size_t>(line * idist + i * istride);
      if (in[c] != frozen[c]) input_intact = false;
    }
  }

  // Inverse vs the direct DCT-III/DST-III (the endpoint weights are the point),
  // and the round trip. Same relative-L2 discipline as the forward.
  std::vector<double> back(static_cast<std::size_t>(span), 0.0);
  t.inverse(coeff.data(), back.data());
  double worst_inv = 0.0;
  double worst_rt = 0.0;
  for (int line = 0; line < howmany; ++line) {
    std::vector<double> c(static_cast<std::size_t>(n));
    std::vector<double> u(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
      c[i] = coeff[static_cast<std::size_t>(line * idist + i * istride)];
      u[i] = in[static_cast<std::size_t>(line * idist + i * istride)];
    }
    const std::vector<double> want = direct_inverse(c, n, basis);
    std::vector<double> got(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
      got[i] = back[static_cast<std::size_t>(line * idist + i * istride)];
    }
    worst_inv = std::max(worst_inv, relative_l2(got.data(), want.data(), n));
    worst_rt = std::max(worst_rt, relative_l2(got.data(), u.data(), n));
  }

  std::printf("       %-16s n=%-4d fwd=%.2e inv=%.2e rt=%.2e\n", label.c_str(),
              n, worst_fwd, worst_inv, worst_rt);
  expect(worst_fwd <= kCoefficientTol, label + " forward matches the definition");
  expect(worst_inv <= kCoefficientTol, label + " inverse matches DCT-III/DST-III");
  expect(worst_rt <= kRoundTripTol, label + " forward/inverse round trip");
  expect(input_intact, label + " input bytes preserved");
}

/**
 * \brief Check `apply_inverse` against the dense solve of the same system.
 *
 * \param nx   Cells along x.
 * \param ny   Cells along y.
 * \param hx   Cell size along x.
 * \param hy   Cell size along y.
 * \param bx   Basis along x.
 * \param by   Basis along y.
 * \param mass The mass term.
 * \param scale The operator scale.
 * \param rng  Deterministic generator.
 */
void check_apply_inverse(int nx, int ny, double hx, double hy,
                         alouette::fft::RealBasis bx,
                         alouette::fft::RealBasis by, double mass, double scale,
                         std::mt19937_64& rng) {
  using alouette::fft::RealTransform;
  const Dense ax = assemble_1d(nx, hx, scale, bx, bx);
  const Dense ay = assemble_1d(ny, hy, scale, by, by);
  Dense a = kron_sum(ax, ay, nx, ny);
  for (int i = 0; i < a.rows(); ++i) a.at(i, i) += mass;

  std::uniform_real_distribution<double> dist(-1.0, 1.0);
  std::vector<double> rhs(static_cast<std::size_t>(nx) * ny, 0.0);
  for (double& v : rhs) v = dist(rng);
  const std::vector<double> want = a.solve(rhs);

  RealTransform t(nx, ny, hx, hy, bx, by);
  alouette::Field<double> rhs_f("rhs", nx, ny);
  alouette::Field<double> out_f("out", nx, ny);
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) rhs_f.host(i, j) = rhs[static_cast<std::size_t>(i) +
                                                         static_cast<std::size_t>(nx) * j];
  }
  t.apply_inverse(rhs_f, out_f, mass, scale);
  std::vector<double> got(rhs.size(), 0.0);
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      got[static_cast<std::size_t>(i) + static_cast<std::size_t>(nx) * j] =
          out_f.host(i, j);
    }
  }
  const double err = relative_l2(got.data(), want.data(), got.size());
  const std::string label = "apply_inverse matches the dense solve nx=" +
                            std::to_string(nx) + " ny=" + std::to_string(ny);
  std::printf("       dense-solve relative L2 = %.3e\n", err);
  expect(err <= kRoundTripTol, label);
}

/**
 * \brief Check the tensor-product forward against the direct 2D double sum.
 *
 * This is the rectangular test that fixes the axis pairing: with `nx != ny` a
 * transposed implementation cannot pass, and with `hx != hy` an implementation
 * that mixed the two eigenvalues could not pass either.
 *
 * \param nx   Cells along x.
 * \param ny   Cells along y.
 * \param hx   Cell size along x.
 * \param hy   Cell size along y.
 * \param bx   Basis along x.
 * \param by   Basis along y.
 * \param rng  Deterministic generator.
 */
void check_2d_definition(int nx, int ny, double hx, double hy,
                         alouette::fft::RealBasis bx,
                         alouette::fft::RealBasis by, std::mt19937_64& rng) {
  using alouette::fft::RealTransform;
  std::uniform_real_distribution<double> dist(-1.0, 1.0);
  alouette::Field<double> u("u", nx, ny);
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) u.host(i, j) = dist(rng);
  }
  RealTransform t(nx, ny, hx, hy, bx, by);
  alouette::Field<double> c("c", nx, ny);
  const std::vector<double> frozen(u.host_data(),
                                   u.host_data() + u.size());
  t.forward(u, c);

  double num = 0.0;
  double den = 0.0;
  for (int q = 0; q < ny; ++q) {
    for (int p = 0; p < nx; ++p) {
      double s = 0.0;
      for (int j = 0; j < ny; ++j) {
        const double vy = basis_vector(by, j, q, ny);
        for (int i = 0; i < nx; ++i) {
          s += u.host(i, j) * basis_vector(bx, i, p, nx) * vy;
        }
      }
      const double want = 4.0 * s;  // the per-axis factor 2 squared
      const double d = c.host(p, q) - want;
      num += d * d;
      den += want * want;
    }
  }
  const double worst = std::sqrt(num) / std::max(std::sqrt(den), 1e-300);
  bool input_intact =
      std::equal(u.host_data(), u.host_data() + u.size(), frozen.begin());
  std::printf("       2D forward vs the direct double sum: relative L2 %.2e\n",
              worst);
  expect(worst <= kCoefficientTol, "2D forward matches the direct double sum");
  expect(input_intact, "2D forward preserves its input");

  // Round trip, and the full 1/(4 nx ny): the inverse of the forward must be the
  // identity, which is the assertion that the two per-axis 1/(2n) together are
  // the handoff's 1/(4 nx ny).
  alouette::Field<double> back("back", nx, ny);
  t.inverse(c, back);
  const double worst_rt =
      relative_l2(back.host_data(), u.host_data(), u.size());
  std::printf("       2D round trip: relative L2 %.2e\n", worst_rt);
  expect(worst_rt <= kRoundTripTol, "2D round trip is the identity");
}

/**
 * \brief The refusal surface.
 * \return void
 */
void check_refusals() {
  using alouette::core::BoundaryGrid;
  using alouette::fft::RealBasis;
  using alouette::fft::RealLineTransform;
  using alouette::fft::RealTransform;
  using alouette::fft::real_eigenvalue;

  auto refuses = [](const char* what, const std::function<void()>& body) {
    bool threw = false;
    std::string message;
    try {
      body();
    } catch (const std::exception& e) {
      threw = true;
      message = e.what();
    }
    std::printf("       %s\n", what);
    std::printf("           -> %s\n",
                threw ? message.c_str() : "ACCEPTED (expected a refusal)");
    expect(threw, std::string(what));
  };

  void* comm = alouette::Runtime::mpi_comm();
  refuses("BoundaryGrid nx = 0",
          [&] { BoundaryGrid g(0, 8, 1.0, 1.0, comm); (void)g; });
  refuses("BoundaryGrid ny = 0",
          [&] { BoundaryGrid g(8, 0, 1.0, 1.0, comm); (void)g; });
  refuses("BoundaryGrid lx = 0",
          [&] { BoundaryGrid g(8, 8, 0.0, 1.0, comm); (void)g; });
  refuses("BoundaryGrid ly = NaN", [&] {
    BoundaryGrid g(8, 8, 1.0, std::numeric_limits<double>::quiet_NaN(), comm);
    (void)g;
  });
  refuses("BoundaryGrid null communicator", [&] {
    BoundaryGrid g(8, 8, 1.0, 1.0, nullptr);
    (void)g;
  });
  refuses("BoundaryGrid x_center out of range", [&] {
    BoundaryGrid g(8, 8, 1.0, 1.0, comm);
    (void)g.x_center(8);
  });
  refuses("real_eigenvalue n = 0",
          [&] { (void)real_eigenvalue(RealBasis::CosineII, 0, 0, 1.0); });
  refuses("real_eigenvalue h = 0",
          [&] { (void)real_eigenvalue(RealBasis::CosineII, 0, 4, 0.0); });
  refuses("real_eigenvalue mode == n",
          [&] { (void)real_eigenvalue(RealBasis::CosineII, 4, 4, 1.0); });
  refuses("real_eigenvalue mode < 0",
          [&] { (void)real_eigenvalue(RealBasis::SineII, -1, 4, 1.0); });
  refuses("RealLineTransform n = 0",
          [&] { RealLineTransform t(0, RealBasis::CosineII, 1, 1, 1); });
  refuses("RealLineTransform istride = 0",
          [&] { RealLineTransform t(4, RealBasis::CosineII, 2, 0, 4); });

  // The singular all-insulated reference operator: no mass, no Dirichlet axis.
  RealTransform nn(4, 4, 0.25, 0.25, RealBasis::CosineII, RealBasis::CosineII);
  alouette::Field<double> rhs("rhs", 4, 4);
  alouette::Field<double> out("out", 4, 4);
  for (int j = 0; j < 4; ++j) {
    for (int i = 0; i < 4; ++i) rhs.host(i, j) = 1.0;
  }
  refuses("apply_inverse on a singular all-insulated box", [&] {
    nn.apply_inverse(rhs, out, 0.0, 1.0);
  });
  // ... and the same box with any mass at all is fine (the refusal is the
  // singularity, not the basis).
  nn.apply_inverse(rhs, out, 1e-6, 1.0);

  RealTransform t(4, 4, 0.25, 0.25, RealBasis::CosineII, RealBasis::SineII);
  refuses("apply_inverse negative mass",
          [&] { t.apply_inverse(rhs, out, -1.0, 1.0); });
  refuses("apply_inverse negative scale",
          [&] { t.apply_inverse(rhs, out, 1.0, -1.0); });

  alouette::Field<double> wrong("wrong", 5, 4);
  refuses("forward on an extent-mismatched field", [&] { t.forward(wrong, out); });
  alouette::Field<double> three_d("3d", 4, 4, 2);
  refuses("forward on a 3D field", [&] { t.forward(three_d, out); });

  // The aliased-buffer refusal: this transform keeps its input read-only, so it
  // cannot be asked to run in place.
  refuses("RealLineTransform in-place (aliased) call", [&] {
    RealLineTransform line(4, RealBasis::CosineII, 1, 1, 4);
    std::vector<double> v(4, 1.0);
    line.forward(v.data(), v.data());
  });
}

/**
 * \brief BoundaryGrid geometry and partition checks (serial: one rank here).
 * \return void
 */
void check_grid() {
  using alouette::core::BoundaryGrid;
  void* comm = alouette::Runtime::mpi_comm();
  // The reference geometry: 8 x 16 cells on 25 um x 150 um (SI-ish, but the
  // check is scale-free).
  BoundaryGrid g(8, 16, 25e-6, 150e-6, comm, -1e-6, 3e-6);
  expect(g.hx() == 25e-6 / 8.0, "hx = Lx/Nx");
  expect(g.hy() == 150e-6 / 16.0, "hy = Ly/Ny");
  expect(g.cell_measure() == g.hx() * g.hy(), "cell measure = hx hy");
  expect(g.x_center(0) == -1e-6 + 0.5 * g.hx(), "x_center(0) is the first CENTRE");
  expect(g.y_center(15) == 3e-6 + 15.5 * g.hy(), "y_center(Ny-1) is half a cell in");
  // Consecutive centres differ by hx to roundoff, not bit-exactly: the sum is
  // `x0 + (i+1/2)hx - (x0 + (i-1+1/2)hx)`, and with a non-zero origin each term
  // carries a rounding of its own before the (exact) subtraction. The bound is
  // therefore a few ulps of the COORDINATES, not of hx.
  const double center_err =
      std::abs((g.x_center(4) - g.x_center(3)) - g.hx());
  const double center_scale =
      std::abs(g.x_center(4)) + std::abs(g.x_center(3)) + g.hx();
  expect(center_err <= 8.0 * std::numeric_limits<double>::epsilon() * center_scale,
         "centres are spaced by hx");

  // The partition identity: the blocks tile [0, n) exactly, in order, and the
  // first `n % size` ranks are the ones carrying the extra cell.
  const int sizes[] = {1, 2, 3, 5, 8};
  for (const int n : {1, 7, 16, 25}) {
    for (const int s : sizes) {
      if (s > n) continue;
      int cursor = 0;
      bool ok = true;
      for (int r = 0; r < s; ++r) {
        ok = ok && (BoundaryGrid::block_start(n, s, r) == cursor);
        cursor += BoundaryGrid::block_count(n, s, r);
      }
      expect(ok && cursor == n,
             "block partition tiles n=" + std::to_string(n) + " over " +
                 std::to_string(s) + " ranks");
    }
  }
  // An uneven split really is uneven, and the extra cells are at the FRONT.
  expect(BoundaryGrid::block_count(7, 3, 0) == 3 &&
             BoundaryGrid::block_count(7, 3, 2) == 2,
         "n=7 over 3 ranks is 3/2/2");
  expect(BoundaryGrid::block_start(7, 3, 1) == 3 &&
             BoundaryGrid::block_start(7, 3, 2) == 5,
         "n=7 over 3 ranks starts at 0/3/5");

  bool threw = false;
  try {
    (void)BoundaryGrid::block_count(7, 3, 3);
  } catch (const std::exception&) {
    threw = true;
  }
  expect(threw, "block_count refuses rank == size");
}

}  // namespace

/**
 * \brief Test body.
 * \return 0 on success, non-zero if any check failed.
 */
static int run() {
  std::mt19937_64 rng(0xB0A7DAFEULL);
  using alouette::fft::RealBasis;
  const RealBasis cos = RealBasis::CosineII;
  const RealBasis sin = RealBasis::SineII;

  std::printf("-- BoundaryGrid geometry and rank partition\n");
  check_grid();

  // The handoff's small-case battery: n = 1 (the degenerate single-cell
  // boundary row), odd and even, square and anisotropic, all four basis pairs.
  std::printf("-- 1D eigenpairs against the independently assembled FV matrix\n");
  for (const int n : {1, 2, 3, 4, 5, 8, 9, 16}) {
    check_axis_eigenpairs(n, 1.0 / static_cast<double>(n), cos, "CosineII");
    check_axis_eigenpairs(n, 1.0 / static_cast<double>(n), sin, "SineII");
  }
  // Anisotropic spacing: an eigenvalue that forgot one of the two h's, or used
  // the wrong axis's n, cannot survive this.
  check_axis_eigenpairs(7, 0.3, cos, "CosineII hx=0.3");
  check_axis_eigenpairs(7, 0.013, sin, "SineII hy=13e-3");

  std::printf("-- 2D eigenpairs (Kronecker structure + basis pairing)\n");
  check_box_eigenpairs(4, 4, 0.25, 0.25, cos, sin);
  check_box_eigenpairs(3, 7, 1.0 / 3.0, 1.0 / 7.0, cos, sin);
  check_box_eigenpairs(5, 5, 0.3, 0.11, sin, sin);
  check_box_eigenpairs(2, 6, 0.5, 0.25, cos, cos);
  check_box_eigenpairs(1, 4, 1.0, 0.25, cos, sin);  // Nx == 1: x is the constant

  std::printf("-- FFTW line transforms vs the definitions\n");
  for (const int n : {1, 2, 3, 4, 5, 8, 9, 16, 33}) {
    check_line_transform(n, cos, "CosineII", rng);
    check_line_transform(n, sin, "SineII", rng);
  }

  std::printf("-- 2D transform vs the direct double sum (rectangular: fixes the "
              "axis pairing)\n");
  check_2d_definition(5, 3, 0.2, 0.4, cos, sin, rng);
  check_2d_definition(3, 5, 0.4, 0.2, sin, cos, rng);
  check_2d_definition(8, 8, 0.125, 0.125, cos, sin, rng);
  check_2d_definition(1, 6, 1.0, 0.17, cos, sin, rng);

  std::printf("-- apply_inverse vs a dense solve\n");
  check_apply_inverse(4, 4, 0.25, 0.25, cos, sin, 0.0, 1.0, rng);
  check_apply_inverse(3, 5, 1.0 / 3.0, 1.0 / 5.0, cos, sin, 2.0, 3.0, rng);
  check_apply_inverse(5, 3, 0.2, 0.5, sin, sin, 0.0, 2.5, rng);
  check_apply_inverse(4, 4, 0.25, 0.25, cos, cos, 1.5, 1.0, rng);
  check_apply_inverse(1, 4, 1.0, 0.25, cos, sin, 0.5, 1.0, rng);

  std::printf("-- refusals\n");
  check_refusals();

  return failures == 0 ? 0 : 1;
}

/**
 * \brief Entry point: initialise the runtime, run the checks, finalize.
 * \param argc Argument count.
 * \param argv Argument vector.
 * \return 0 on success.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  const int rc = run();
  alouette::Runtime::finalize();
  std::printf("%s: boundary transform (%d failures)\n", rc == 0 ? "PASS" : "FAIL",
              failures);
  std::fflush(stdout);
  return rc;
}
