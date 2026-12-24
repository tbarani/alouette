// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file RealTransform.h
 * \brief RealTransform: the tensor-product cosine/sine transform of the
 *        cell-centred mixed-boundary path, and its serial reference inverse.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/Field.h"

#include <memory>

namespace alouette {
namespace fft {

/**
 * \brief Which real basis one axis carries.
 *
 * Both bases are the eigenvectors of the cell-centred two-point-flux
 * finite-volume Laplacian on `n` cells, with the homogeneous version of the
 * axis's own face condition. The
 * unknowns are CELL CENTRES, which is what fixes the half-index in both
 * formulas and rules out DST-I (that basis belongs to a nodal placement).
 *
 * \verbatim
 *   CosineII  (both faces insulated):  v_p(i) = cos( pi p     (i + 1/2) / n )
 *                                      p = 0 .. n-1,  mode 0 is the constant
 *   SineII    (both faces Dirichlet):  v_q(j) = sin( pi (q+1) (j + 1/2) / n )
 *                                      q = 0 .. n-1,  NO constant mode
 * \endverbatim
 */
enum class RealBasis { CosineII, SineII };

/**
 * \brief The eigenvalue of the unit-coefficient operator for one axis mode.
 *
 * \verbatim
 *   lambda(p) = 4 sin^2( pi * m / (2 n) ) / h^2,
 *   m = p       for CosineII,   m = q + 1  for SineII
 * \endverbatim
 *
 * \param basis The axis basis.
 * \param mode  The mode index, `0 <= mode < n`.
 * \param n     Cells along the axis (>= 1).
 * \param h     Cell size along the axis (> 0).
 * \return The eigenvalue of `A_unit u = -div(grad u)` for that mode.
 * \throws std::invalid_argument On a non-positive `n` or `h`, or an
 *         out-of-range mode.
 */
double realEigenvalue(RealBasis basis, int mode, int n, double h);

namespace detail {
struct RealLineTransformImpl;  // opaque; defined in RealTransform.cxx
}  // namespace detail

/**
 * \brief A batched, strided, one-axis real transform (host r2r, RAII).
 *
 * The backend is selected at configure time by `ALOUETTE_HOST_FFT_BACKEND`
 * (`FFTW` or `POCKETFFT`); both implement the same conventions, which are
 * FFTW's own and are the ones the mixed-boundary path is written against:
 *
 * \verbatim
 *   CosineII:  forward  REDFT10  c_p = 2   sum_i u_i cos(pi p (i+1/2)/n)
 *              inverse  REDFT01  u_i = (1/2n) [ c_0 + 2 sum_{p>=1} c_p cos(...) ]
 *   SineII:    forward  RODFT10  c_q = 2   sum_j u_j sin(pi (q+1)(j+1/2)/n)
 *              inverse  RODFT01  u_j = (1/2n) [ 2 sum_{q<=n-2} c_q sin(...) + c_{n-1} sin(...) ]
 * \endverbatim
 *
 * The forward transform is UNNORMALISED (the factor 2 is FFTW's, not a
 * normalisation); `inverse()` applies the `1/(2n)` itself, so a
 * forward/inverse pair is the identity -- which is what the tests pin, and
 * what makes a tensor product of per-axis inverses carry the full
 * `1/(4 nx ny)` without any axis knowing about the other.
 *
 * The plan is built once, at construction, for ONE batch signature
 * (`howmany` lines of `n` elements at `istride`, `idist` apart), because an
 * FFTW plan is tied to that signature. Callers therefore construct one object
 * per usage (rows, then columns), which is also what keeps planning out of
 * any parallel or collective region.
 *
 * Inputs stay read-only: the data are staged into FFTW-allocated aligned
 * buffers and the plan runs out-of-place between them. This is deliberate.
 * An FFTW plan may be applied to different storage only when the alignment
 * matches, the caller's buffer is Kokkos-allocated, and FFTW's r2r routines
 * are free to overwrite their input at some plan kinds -- staging removes all
 * three hazards at the cost of two linear copies.
 */
class RealLineTransform {
 public:
  /**
   * \brief Plan one batched axis transform.
   *
   * \param n       Elements per line (>= 1).
   * \param basis   The axis basis.
   * \param howmany Lines in the batch (>= 1).
   * \param istride Stride between consecutive elements of one line (>= 1).
   * \param idist   Stride between consecutive lines (>= 1).
   * \throws std::invalid_argument On a non-positive `n`, `howmany`, `istride`
   *         or `idist`.
   * \throws std::runtime_error If FFTW refuses the plan.
   */
  RealLineTransform(int n, RealBasis basis, int howmany, int istride,
                    int idist);
  ~RealLineTransform();

  /// Move-only: an FFTW plan owns buffers no one else may alias.
  RealLineTransform(RealLineTransform&&) noexcept;
  /// \copydoc RealLineTransform(RealLineTransform&&)
  /// \return `*this`, holding the plans; the source is left empty.
  RealLineTransform& operator=(RealLineTransform&&) noexcept;
  RealLineTransform(const RealLineTransform&) = delete;
  RealLineTransform& operator=(const RealLineTransform&) = delete;

  /// Elements per line.
  /// \return `n_`.
  int n() const { return n_; }
  /// The axis basis.
  /// \return `basis_`.
  RealBasis basis() const { return basis_; }
  /// Lines in the batch.
  /// \return `howmany_`.
  int howmany() const { return howmany_; }
  /// Stride between elements of one line.
  /// \return `istride_`.
  int istride() const { return istride_; }
  /// Stride between lines.
  /// \return `idist_`.
  int idist() const { return idist_; }
  /**
   * \brief Elements spanned by one batch.
   * \return `(howmany - 1) * idist + (n - 1) * istride + 1`: the buffer a
   *         `forward`/`inverse` call reads and writes.
   */
  int span() const { return span_; }

  /**
   * \brief Forward transform: samples to coefficients, unnormalised.
   * \param in  Batch of `howmany` lines, `span()` elements, read-only.
   * \param out Batch of `howmany` coefficient lines, same layout. Must not
   *            alias `in`.
   * \throws std::invalid_argument If `in` and `out` alias.
   *
   * Thread safety: on FFTW builds the plans execute on instance-owned staging
   * buffers, so concurrent `forward`/`inverse` calls on ONE instance are not
   * safe (existing behavior); the PocketFFT backend carries no per-instance
   * state and reads/writes the caller's buffers directly.
   */
  void forward(const double* in, double* out) const;

  /**
   * \brief Inverse transform: coefficients to samples, with `1/(2n)`.
   * \param in  Batch of `howmany` coefficient lines, `span()` elements,
   *            read-only.
   * \param out Batch of `howmany` sample lines, same layout. Must not alias
   *            `in`.
   * \throws std::invalid_argument If `in` and `out` alias.
   */
  void inverse(const double* in, double* out) const;

 private:
  /// Stage, execute, unstage. `backward` selects the kind and the `1/(2n)`.
  void execute(const double* in, double* out, bool backward) const;

  int n_ = 0;
  int howmany_ = 0;
  int istride_ = 1;
  int idist_ = 1;
  int span_ = 0;
  RealBasis basis_ = RealBasis::CosineII;
  std::unique_ptr<detail::RealLineTransformImpl> impl_;
};

/**
 * \brief The serial tensor-product transform of a full 2D box, and the
 *        reference inverse of `mass * I + scale * A_unit`.
 *
 * The two axes are independent, so the 2D transform is the composition of two
 * `RealLineTransform` batches: rows first (contiguous, `istride = 1`,
 * `idist = nx`), then columns (`istride = nx`, `idist = 1`). The tensor
 * product diagonalises the CONSTANT-coefficient operator:
 *
 * \verbatim
 *   (A_unit u)_(p,q) = ( lambda_x(p) + lambda_y(q) ) * u_hat(p, q)
 * \endverbatim
 *
 * It does NOT diagonalise a variable coefficient: `A(x) u = b` is solved by
 * the iterative solver in `thermal::BoundaryConduction`, which uses this
 * object only as its preconditioner. There is no claim of spectral spatial
 * accuracy anywhere here: the basis is exact for the reference operator and an
 * approximation of the physical one, at the discretisation level of the
 * finite-volume scheme.
 *
 * The mixed Dirichlet/Neumann problem has NO zero eigenvalue, because a SineII
 * axis starts at mode 1. An all-Neumann box DOES have one (the constant mode),
 * and `applyInverse` refuses a singular diagonal rather than inventing a
 * gauge.
 *
 * This is the SERIAL implementation: it holds the whole box, so it is also the
 * independent oracle that `fft::DistributedRealTransform` is checked against.
 *
 * The three transform calls are NOT const and NOT thread-safe: each one
 * rewires the object's scratch buffer. They are also the reason a rank owns
 * one of these rather than sharing one.
 */
class RealTransform {
 public:
  /**
   * \brief Build the tensor-product transform of an `nx x ny` box.
   *
   * \param nx Cells along the fast axis (>= 1).
   * \param ny Cells along the slow axis (>= 1).
   * \param hx Cell size along the fast axis (> 0).
   * \param hy Cell size along the slow axis (> 0).
   * \param bx Basis along the fast axis.
   * \param by Basis along the slow axis.
   * \throws std::invalid_argument On a non-positive extent or cell size.
   * \throws std::runtime_error If FFTW refuses a plan.
   */
  RealTransform(int nx, int ny, double hx, double hy, RealBasis bx,
                RealBasis by);

  /// Cells along the fast axis.
  /// \return `nx_`.
  int nx() const { return nx_; }
  /// Cells along the slow axis.
  /// \return `ny_`.
  int ny() const { return ny_; }
  /// Cell size along the fast axis.
  /// \return `hx_`.
  double hx() const { return hx_; }
  /// Cell size along the slow axis.
  /// \return `hy_`.
  double hy() const { return hy_; }
  /// Basis along the fast axis.
  /// \return `bx_`.
  RealBasis basisX() const { return bx_; }
  /// Basis along the slow axis.
  /// \return `by_`.
  RealBasis basisY() const { return by_; }

  /**
   * \brief The 2D eigenvalue `lambda_x(p) + lambda_y(q)` of `A_unit`.
   * \param p Fast-axis mode index.
   * \param q Slow-axis mode index.
   * \return The eigenvalue.
   * \throws std::invalid_argument On an out-of-range mode (through
   *         realEigenvalue).
   */
  double eigenvalue(int p, int q) const;

  /**
   * \brief Forward transform of a whole box.
   * \param in    Physical samples, extents `(nx, ny)`.
   * \param coeff Coefficients, extents `(nx, ny)` (a FULL real array: no
   *              Hermitian half-spectrum and no Nyquist-column rule --
   *              contrast FftBackend's r2c).
   * \throws std::invalid_argument On an extent mismatch.
   */
  void forward(const Field<double>& in, Field<double>& coeff);

  /**
   * \brief Inverse transform of a whole box (the `1/(4 nx ny)` comes from the
   *        two per-axis `1/(2n)` factors).
   * \param coeff Coefficients, extents `(nx, ny)`.
   * \param out   Physical samples, extents `(nx, ny)`.
   * \throws std::invalid_argument On an extent mismatch.
   */
  void inverse(const Field<double>& coeff, Field<double>& out);

  /**
   * \brief Apply `(mass * I + scale * A_unit)^{-1}` to a whole box.
   *
   * This is the reference-inverse/preconditioner step: one forward transform,
   * one division by the diagonal `mass + scale * (lambda_x + lambda_y)`, one
   * inverse transform.
   *
   * \param rhs      Right-hand side, extents `(nx, ny)`, read-only.
   * \param out      Result, extents `(nx, ny)`.
   * \param mass     The constant diagonal (mass/reaction) part, >= 0.
   * \param scale    The coefficient of `A_unit`, >= 0 (the reference
   *                 conductivity, or the reference mobility).
   * \throws std::invalid_argument On an extent mismatch, on a negative or
   *         non-finite `mass`/`scale`, or when the diagonal vanishes (an
   *         all-Neumann box with `scale > 0` and `mass == 0` has a constant
   *         null mode: it needs a compatibility condition and a gauge, which
   *         this API deliberately does not invent).
   */
  void applyInverse(const Field<double>& rhs, Field<double>& out,
                     double mass, double scale);

 private:
  /**
   * \brief x-then-y through the scratch buffer.
   * \param in    Input box (the caller's storage).
   * \param coeff Output coefficient box; must be neither `in` nor the scratch.
   */
  void forwardBuffers(const double* in, double* coeff);
  /**
   * \brief y-then-x through the scratch buffer.
   * \param coeff Input coefficient box; must not be the scratch.
   * \param out   Output box; may be `coeff` (the y pass consumes the whole
   *              input before the x pass writes anything).
   */
  void inverseBuffers(const double* coeff, double* out);
  /**
   * \brief Divide a coefficient array in place by the reference diagonal.
   * \param coefficients The coefficient box (overwritten).
   * \param mass   The constant diagonal part.
   * \param scale  The coefficient of `A_unit`.
   */
  void divideDiagonal(double* coefficients, double mass, double scale) const;

  int nx_ = 0;
  int ny_ = 0;
  double hx_ = 0.0;
  double hy_ = 0.0;
  RealBasis bx_ = RealBasis::CosineII;
  RealBasis by_ = RealBasis::CosineII;
  std::unique_ptr<RealLineTransform> line_x_;
  std::unique_ptr<RealLineTransform> line_y_;
  /// The one intermediate box every call passes through. Allocated once, here:
  /// a PCG iteration calls `applyInverse` thousands of times and a per-call
  /// allocation would make the preconditioner cost a malloc per iteration.
  Field<double> scratch_;
};

}  // namespace fft
}  // namespace alouette
