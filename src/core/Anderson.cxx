// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file Anderson.cxx
 * \brief Anderson acceleration: the implementation.
 * \author Tommaso Barani
 *
 * See Anderson.h for the contract. Two pieces carry the design.
 *
 * THE KKT SOLVE. The constrained least squares
 *
 *   min_alpha  || sum_j alpha_j f_j ||^2   s.t.   sum_j alpha_j = 1
 *
 * is the dense (k+1) x (k+1) system [G e; e^T 0] [alpha; lambda] = [0; 1],
 * solved by Gaussian elimination with partial pivoting on an assembled copy
 * (solve_in_place). A normal-equations solve would square the condition number
 * of an already ill-conditioned Gram matrix; for k <= 10 the dense solve is far
 * from the conditioning danger zone. A singular system falls back to
 * alpha = (1, 0, ..., 0), i.e. the newest g(x) alone -- always a legal
 * fixed-point step, and never worse than not mixing.
 *
 * THE REDUCTION BUDGET. Every history slot is a full local slab, so what costs
 * is the collectives, not the algebra. step() performs exactly ONE
 * MPI_Allreduce (the residual norm) and mix() exactly one more: the k x k Gram
 * partial sums are accumulated LOCALLY into one packed contiguous buffer,
 * reduced in a single call, and unpacked. The previous revision reduced once
 * per Gram entry (k^2 collectives per step) and once per slot to probe liveness
 * (m more); at 10^3+ ranks that latency dwarfs the FFT the accelerator exists
 * to amortize. Liveness is the header's `live_` counter, which also retires the
 * zeroed-buffer convention: slots above `live_` are stale but never read, and
 * the FIFO shift overwrites them before mix() can reach them.
 *
 * The local sums are SERIAL on purpose, and must stay so: they accumulate into
 * a single double, which a Kokkos parallel_for over an OpenMP host space would
 * race on (the same reasoning as StabilizedSemiImplicit::lyapunov()).
 *
 * STAGNATION (the new residual did not decrease) drops the history to
 * live_ = 1 -- slot 0, the newest entry, alone -- so a direction that stopped
 * making progress is not mixed back in. The previous revision zeroed slots
 * 0..m-1 on that path right after storing the newest g into slot 0, destroying
 * the one entry a restart must keep.
 */
#include "alouette/core/Anderson.h"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace alouette {
namespace core {

namespace {

/// Sentinel for "no step has been taken yet" (Anderson.h's convention).
constexpr double kNoResidualNorm2 = -1.0;

/**
 * \brief Solve a dense linear system A x = b in place.
 *
 * Gaussian elimination with partial pivoting on a row-major n x n matrix: `a`
 * is overwritten by the elimination, `b` becomes the solution. n is m() + 1 at
 * most (11 for the default AA(10)), so the O(n^3) cost is negligible and a
 * dense direct solve is the right tool -- an iterative one would have to be
 * warmed up for every k.
 *
 * \param a Row-major n x n matrix; overwritten.
 * \param b Right-hand side on entry, solution on exit.
 * \param n System dimension (rows and columns of `a`).
 * \return false on an exactly-singular pivot column, true otherwise.
 */
bool solve_in_place(std::vector<double>& a, std::vector<double>& b, int n) {
  const std::size_t n_size = static_cast<std::size_t>(n);
  const auto at = [n_size](int i, int j) {
    return static_cast<std::size_t>(i) * n_size + static_cast<std::size_t>(j);
  };
  for (int k = 0; k < n; ++k) {
    // Pivot: largest magnitude in column k from row k down.
    int pivot = k;
    double max_abs = std::fabs(a[at(k, k)]);
    for (int i = k + 1; i < n; ++i) {
      const double v = std::fabs(a[at(i, k)]);
      if (v > max_abs) {
        max_abs = v;
        pivot = i;
      }
    }
    if (max_abs == 0.0) {
      return false;  // the column is identically zero: singular system
    }
    if (pivot != k) {
      for (int j = 0; j < n; ++j) {
        std::swap(a[at(k, j)], a[at(pivot, j)]);
      }
      std::swap(b[static_cast<std::size_t>(k)],
                b[static_cast<std::size_t>(pivot)]);
    }
    // Eliminate below the pivot.
    for (int i = k + 1; i < n; ++i) {
      const double factor = a[at(i, k)] / a[at(k, k)];
      if (factor == 0.0) {
        continue;
      }
      for (int j = k + 1; j < n; ++j) {
        a[at(i, j)] -= factor * a[at(k, j)];
      }
      b[static_cast<std::size_t>(i)] -=
          factor * b[static_cast<std::size_t>(k)];
    }
  }
  // Back-substitute.
  for (int i = n - 1; i >= 0; --i) {
    double s = b[static_cast<std::size_t>(i)];
    for (int j = i + 1; j < n; ++j) {
      s -= a[at(i, j)] * b[static_cast<std::size_t>(j)];
    }
    b[static_cast<std::size_t>(i)] = s / a[at(i, i)];
  }
  return true;
}

/**
 * \brief Serial local squared L2 norm of a per-axis field vector.
 *
 * sum over axes and cells of v[axis][i]^2, on THIS rank only. The loops are
 * plain and serial because they accumulate into a single double, which a
 * Kokkos parallel_for over an OpenMP host space would race on (see
 * StabilizedSemiImplicit::lyapunov for the same reasoning). The caller does the
 * one MPI_Allreduce that makes the value global (house rule 8).
 *
 * \param v Per-axis fields (this rank's slabs); not modified.
 * \return The local (this-rank) squared norm.
 */
double local_squared_norm(const std::vector<Field<double>*>& v) {
  double sum = 0.0;
  for (const Field<double>* f : v) {
    const double* p = f->data();
    const std::size_t n = f->size();
    for (std::size_t i = 0; i < n; ++i) {
      sum += p[i] * p[i];
    }
  }
  return sum;
}

/**
 * \brief Elementwise copy between two per-axis field vectors.
 *
 * Per-axis data() loops rather than Field assignment: the destination fields
 * already own their storage (the caller's iterate), and a Field copy would
 * allocate a whole new buffer for what is a memcpy-shaped job.
 *
 * \param src Source fields (not modified); same shape as `dst`.
 * \param dst Destination fields; overwritten per axis.
 */
void copy_fields(const std::vector<Field<double>*>& src,
                 const std::vector<Field<double>*>& dst) {
  for (std::size_t ax = 0; ax < src.size(); ++ax) {
    const double* sp = src[ax]->data();
    double* dp = dst[ax]->data();
    const std::size_t n = src[ax]->size();
    for (std::size_t i = 0; i < n; ++i) {
      dp[i] = sp[i];
    }
  }
}

/**
 * \brief Refuse a step() operand whose shape cannot be stored in the history.
 *
 * Each of step()'s three operands must hold d() fields, and every field must be
 * a slab of exactly the extents the accelerator was constructed for. Without
 * the check, a mismatched operand is read out of bounds through data() -- a
 * silently wrong result, not a crash. Anderson.h declares both refusals, and
 * the house rule is exceptions (not assert) for user errors.
 *
 * \param v    The operand to check.
 * \param d    Expected number of per-axis fields.
 * \param nx   Expected extent along axis 0.
 * \param ny   Expected extent along axis 1.
 * \param nz   Expected extent along axis 2.
 * \param what Operand name, used in the exception message.
 * \throws std::invalid_argument On a field-count or slab-extent mismatch.
 */
void validate_operand(const std::vector<Field<double>*>& v, int d, int nx,
                      int ny, int nz, const char* what) {
  if (static_cast<int>(v.size()) != d) {
    throw std::invalid_argument(std::string("Anderson::step: ") + what +
                                " must hold d() fields");
  }
  for (const Field<double>* f : v) {
    if (f->extent(0) != nx || f->extent(1) != ny || f->extent(2) != nz) {
      throw std::invalid_argument(std::string("Anderson::step: ") + what +
                                  " field has the wrong slab extents");
    }
  }
}

}  // namespace

/**
 * \brief Construct an AA(m) accelerator over one local slab.
 *
 * All m() slots x d() fields are allocated up front under the
 * "aa_g_<slot>_<axis>" / "aa_f_<slot>_<axis>" labels (backend debug output);
 * `live_` starts at 0, so the next step() fills slot 0 and behaves as if the
 * accelerator had just been reset.
 *
 * Parameter documentation and the refusal conditions live on the declaration
 * in Anderson.h: repeating them here would create a second parameter section
 * for the same argument, which Doxygen reports as a warning.
 */
Anderson::Anderson(int nx, int ny, int nz, int d, int m_history, void* mpi_comm)
    : m_(m_history), d_(d), nx_(nx), ny_(ny), nz_(nz), comm_(mpi_comm) {
  if (nx_ <= 0 || ny_ <= 0 || nz_ <= 0) {
    throw std::invalid_argument("Anderson: extents must be positive");
  }
  if (d_ < 1) {
    throw std::invalid_argument("Anderson: d must be >= 1");
  }
  if (m_ < 1) {
    throw std::invalid_argument("Anderson: m_history must be >= 1");
  }
  if (comm_ == nullptr) {
    throw std::invalid_argument("Anderson: mpi_comm must not be null");
  }
  hist_g_.reserve(static_cast<std::size_t>(m_));
  hist_f_.reserve(static_cast<std::size_t>(m_));
  for (int j = 0; j < m_; ++j) {
    std::vector<Field<double>> g_row;
    std::vector<Field<double>> f_row;
    g_row.reserve(static_cast<std::size_t>(d_));
    f_row.reserve(static_cast<std::size_t>(d_));
    for (int ax = 0; ax < d_; ++ax) {
      const std::string tag_g =
          "aa_g_" + std::to_string(j) + "_" + std::to_string(ax);
      const std::string tag_f =
          "aa_f_" + std::to_string(j) + "_" + std::to_string(ax);
      g_row.emplace_back(tag_g, nx_, ny_, nz_);
      f_row.emplace_back(tag_f, nx_, ny_, nz_);
    }
    hist_g_.push_back(std::move(g_row));
    hist_f_.push_back(std::move(f_row));
  }
}

/**
 * \brief Clear the history.
 *
 * Only the two pieces of liveness state are reset; the next step() starts a
 * fresh run. The buffers are deliberately NOT zeroed: `live_` is what governs
 * which slots may be read, a stale slot is always overwritten by the FIFO
 * shift before mix() can reach it, and zeroing m() x d() slabs per reset was
 * pure memory traffic.
 */
void Anderson::reset() {
  live_ = 0;
  last_residual_norm2_ = kNoResidualNorm2;
}

/**
 * \brief Apply a fixed-point step.
 *
 * On entry `iterate` holds x^k, `g_of_x` holds g(x^k) and `residual` holds
 * f^k = g(x^k) - x^k; on exit `iterate` holds x^{k+1}. The history (which owns
 * its storage) receives copies of g(x^k) and f^k in slot 0, older entries
 * advance one slot. A stagnated residual norm, or a history of one, yields the
 * plain step g(x^k); otherwise mix() applies the constrained LS combination.
 *
 * The return value and the refusal conditions are documented on the
 * declaration in Anderson.h.
 */
double Anderson::step(const std::vector<Field<double>*>& iterate,
                      const std::vector<Field<double>*>& g_of_x,
                      const std::vector<Field<double>*>& residual) {
  validate_operand(iterate, d_, nx_, ny_, nz_, "iterate");
  validate_operand(g_of_x, d_, nx_, ny_, nz_, "g_of_x");
  validate_operand(residual, d_, nx_, ny_, nz_, "residual");

  // ONE collective for the norm: the local squared norm (a serial sum; see
  // local_squared_norm) reduced globally, so the value does not depend on the
  // decomposition (house rule 8).
  MPI_Comm comm = reinterpret_cast<MPI_Comm>(comm_);
  const double local_norm2 = local_squared_norm(residual);
  double norm2 = 0.0;
  MPI_Allreduce(&local_norm2, &norm2, 1, MPI_DOUBLE, MPI_SUM, comm);

  // FIFO shift by object moves: moving a row swaps buffers, no data traffic.
  // Slot m-1 is dropped, every other row advances one slot.
  for (int j = m_ - 1; j > 0; --j) {
    const std::size_t jd = static_cast<std::size_t>(j);
    hist_g_[jd] = std::move(hist_g_[jd - 1]);
    hist_f_[jd] = std::move(hist_f_[jd - 1]);
  }

  // Slot 0 receives the newest entry: fresh rows under the constructor's name
  // scheme, filled from the caller's fields with data() loops.
  std::vector<Field<double>> g_row;
  std::vector<Field<double>> f_row;
  g_row.reserve(static_cast<std::size_t>(d_));
  f_row.reserve(static_cast<std::size_t>(d_));
  for (int ax = 0; ax < d_; ++ax) {
    const std::string suffix = std::to_string(ax);
    g_row.emplace_back("aa_g_0_" + suffix, nx_, ny_, nz_);
    f_row.emplace_back("aa_f_0_" + suffix, nx_, ny_, nz_);
  }
  for (int ax = 0; ax < d_; ++ax) {
    const std::size_t ad = static_cast<std::size_t>(ax);
    const double* gp = g_of_x[ad]->data();
    const double* rp = residual[ad]->data();
    double* gd = g_row[ad].data();
    double* fd = f_row[ad].data();
    const std::size_t n = g_row[ad].size();
    for (std::size_t i = 0; i < n; ++i) {
      gd[i] = gp[i];
      fd[i] = rp[i];
    }
  }
  hist_g_[0] = std::move(g_row);
  hist_f_[0] = std::move(f_row);

  // The newest entry is live; older ones age out at m().
  live_ = std::min(live_ + 1, m_);

  // Stagnation: a previous step exists (last_residual_norm2_ > 0.0 excludes the
  // -1 "no step yet" sentinel) and the residual did not decrease. Drop the
  // history to the newest entry alone and take the plain step g(x^k) DIRECTLY
  // from the caller's field -- no mixing, no stale directions, nothing
  // overwritten.
  if (last_residual_norm2_ > 0.0 && norm2 >= last_residual_norm2_) {
    live_ = 1;
    copy_fields(g_of_x, iterate);
    last_residual_norm2_ = norm2;
    return norm2;
  }

  // One live entry: the constrained LS is trivial (alpha = (1)), so write
  // g(x^k) without paying for the solve.
  if (live_ == 1) {
    copy_fields(g_of_x, iterate);
    last_residual_norm2_ = norm2;
    return norm2;
  }

  mix(iterate);
  last_residual_norm2_ = norm2;
  return norm2;
}

/**
 * \brief Solve the constrained LS over the live slots and write the mixture.
 *
 * Contract (see Anderson.h): on return `iterate` holds
 * x^{k+1} = sum_{a < k} alpha_a g(x_a) with (alpha, lambda) the solution of
 * [G e; e^T 0] [alpha; lambda] = [0; 1], G_ab = <f_a, f_b> reduced globally.
 * All k x k Gram partial sums travel in ONE packed MPI_Allreduce; a singular
 * KKT system falls back to alpha = (1, 0, ..., 0), the newest g(x) alone.
 *
 * Precondition, guaranteed by step(): live_ >= 2, so slots 0..live_-1 are the
 * live_-most recent entries (newest first) and all of them have been written.
 */
void Anderson::mix(std::vector<Field<double>*> iterate) {
  const int k = live_;
  const std::size_t k_size = static_cast<std::size_t>(k);
  MPI_Comm comm = reinterpret_cast<MPI_Comm>(comm_);

  // Packed local Gram partial sums, entry (a, b) at index a*k + b: one pass per
  // axis over the slabs, then ONE collective for the whole block and an unpack
  // -- not one global inner product per entry.
  std::vector<double> packed(k_size * k_size, 0.0);
  for (int ax = 0; ax < d_; ++ax) {
    const std::size_t ad = static_cast<std::size_t>(ax);
    std::vector<const double*> fp(k_size);
    for (std::size_t a = 0; a < k_size; ++a) {
      fp[a] = hist_f_[a][ad].data();
    }
    const std::size_t n = hist_f_[0][ad].size();
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t a = 0; a < k_size; ++a) {
        const double fa = fp[a][i];
        for (std::size_t b = 0; b < k_size; ++b) {
          packed[a * k_size + b] += fa * fp[b][i];
        }
      }
    }
  }
  std::vector<double> gram(packed.size(), 0.0);
  MPI_Allreduce(packed.data(), gram.data(), static_cast<int>(packed.size()),
                MPI_DOUBLE, MPI_SUM, comm);

  // Assemble [G e; e^T 0] and [0; ...; 0; 1] into one row-major buffer. `sol`
  // holds the right-hand side, then the solution: alpha = sol[0..k-1], the
  // Lagrange multiplier = sol[k].
  const int n = k + 1;
  const std::size_t n_size = static_cast<std::size_t>(n);
  std::vector<double> kkt(n_size * n_size, 0.0);
  std::vector<double> sol(n_size, 0.0);
  for (std::size_t a = 0; a < k_size; ++a) {
    for (std::size_t b = 0; b < k_size; ++b) {
      kkt[a * n_size + b] = gram[a * k_size + b];
    }
    kkt[a * n_size + k_size] = 1.0;  // e column
    kkt[k_size * n_size + a] = 1.0;  // e^T row
  }
  sol[k_size] = 1.0;

  if (!solve_in_place(kkt, sol, n)) {
    // Singular Gram: mix nothing. alpha = (1, 0, ..., 0) is the newest g(x)
    // alone -- always a legal fixed-point step, never worse than not mixing.
    std::fill(sol.begin(), sol.end(), 0.0);
    sol[0] = 1.0;
  }

  // x^{k+1} = sum_{a < k} alpha_a g(x_a), alpha from the first k entries.
  for (int ax = 0; ax < d_; ++ax) {
    const std::size_t ad = static_cast<std::size_t>(ax);
    std::vector<const double*> gp(k_size);
    for (std::size_t a = 0; a < k_size; ++a) {
      gp[a] = hist_g_[a][ad].data();
    }
    double* ip = iterate[ad]->data();
    const std::size_t n_cells = iterate[ad]->size();
    for (std::size_t i = 0; i < n_cells; ++i) {
      double acc = 0.0;
      for (std::size_t a = 0; a < k_size; ++a) {
        acc += sol[a] * gp[a][i];
      }
      ip[i] = acc;
    }
  }
}

}  // namespace core
}  // namespace alouette
