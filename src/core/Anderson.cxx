// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file Anderson.cxx
 * \brief Anderson acceleration: the implementation.
 * \author Tommaso Barani
 */
#include "alouette/core/Anderson.h"
#include "alouette/core/Collective.h"
#include "FieldOps.h"
#include "MpiComm.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace alouette {
namespace core {

namespace {

/// Sentinel for "no step has been taken yet" (Anderson.h's convention).
constexpr double kNoResidualNorm2 = -1.0;

/// Backward-error tolerance for the KKT solve. The KKT constraint makes the
/// system nonsingular even when the Gram block is rank-deficient, so an
/// exact-zero pivot test is not a useful conditioning guard; instead mix()
/// checks the solved system's residual against this relative tolerance and
/// falls back to the newest entry when the solve is inaccurate.
constexpr double kKktBackwardTolerance = 1e-10;

#ifdef ALOUETTE_HAVE_GPU
constexpr int kFusedHistory = 5;   // Both cell solvers use AA(5).
constexpr int kFusedComponents = 6;
using CudaRange = Kokkos::RangePolicy<Kokkos::Cuda, Kokkos::IndexType<std::size_t>>;
using Rows = Kokkos::Array<const double*, kFusedHistory*kFusedComponents>;

struct CudaGram {
  using value_type = double[];
  int value_count, history;
  std::size_t cells;
  Rows residual;
  KOKKOS_INLINE_FUNCTION void operator()(std::size_t j, double* out) const {
    const auto axis = j / cells, cell = j % cells;
    const auto row = axis * history;
    double sample[kFusedHistory];
    for (int a = 0; a < history; ++a) sample[a] = residual[row+a][cell];
    int p = 0;
    for (int a = 0; a < history; ++a)
      for (int b = a; b < history; ++b) out[p++] += sample[a]*sample[b];
  }
};

struct CudaMix {
  Rows image;
  Kokkos::Array<double*, kFusedComponents> iterate;
  Kokkos::Array<double, kFusedHistory> coefficient;
  std::size_t cells;
  int history;
  KOKKOS_INLINE_FUNCTION void operator()(std::size_t j) const {
    const auto axis = j / cells, cell = j % cells;
    const auto row = axis * history;
    double value = 0.0;
    for (int a = 0; a < history; ++a) value += coefficient[a]*image[row+a][cell];
    iterate[axis][cell] = value;
  }
};
#endif

/**
 * \brief Solve a dense linear system A x = b in place.
 *
 * Gaussian elimination with partial pivoting on a row-major n x n matrix: `a`
 * is overwritten by the elimination, `b` becomes the solution. n is m() + 1 at
 * most (11 for the default AA(10)), so the O(n^3) cost is negligible and a
 * dense direct solve is the right tool -- an iterative one would have to be
 * warmed up for every k.
 *
 * This routine only refuses an exactly-singular pivot column. A relative pivot
 * floor was tried and rejected: it fired 6308 times on the legitimate
 * high-contrast M4 laminate history and destroyed the acceleration. The
 * meaningful guard is mix()'s backward-error check on the SOLVED system, which
 * is scale-aware and does not reject an ill-conditioned but accurate solve.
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
    if (src[ax]->residency() == FieldResidency::Cuda) {
      dst[ax]->copy_from(*src[ax]);
      continue;
    }
    const double* sp = src[ax]->data();
    double* dp = dst[ax]->data();
    const std::size_t n = src[ax]->size();
    for (std::size_t i = 0; i < n; ++i) {
      dp[i] = sp[i];
    }
  }
}

/**
 * \brief Copy a per-axis operand into an existing history row.
 *
 * The row's Fields already own their storage (allocated at construction), so
 * this is the memcpy-shaped job the circular history needs: no Field is
 * constructed, no slab is allocated, and the oldest slot is simply overwritten.
 *
 * \param src Source fields (not modified); same shape as `dst`.
 * \param dst Destination history row; overwritten per axis.
 */
void copy_into_history(const std::vector<Field<double>*>& src,
                       std::vector<Field<double>>& dst) {
  for (std::size_t ax = 0; ax < src.size(); ++ax) {
    if (src[ax]->residency() == FieldResidency::Cuda) {
      dst[ax].copy_from(*src[ax]);
      continue;
    }
    const double* sp = src[ax]->data();
    double* dp = dst[ax].data();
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
 * \param residency Expected residency.
 * \param what Operand name, used in the exception message.
 * \throws std::invalid_argument On a field-count or slab-extent mismatch.
 */
void validate_operand(const std::vector<Field<double>*>& v, int d, int nx,
                      int ny, int nz, FieldResidency residency, const char* what) {
  if (v.size() != static_cast<std::size_t>(d)) {
    throw std::invalid_argument(std::string("Anderson::step: ") + what +
                                " must hold d() fields");
  }
  for (const Field<double>* f : v) {
    if (!f || f->residency() != residency) {
      throw std::invalid_argument(std::string("Anderson::step: ") + what +
                                  " field is null or has the wrong residency");
    }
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
 * `live_` starts at 0 and `head_` at m() - 1, so the next step() fills slot 0
 * and behaves as if the accelerator had just been reset. The history is
 * circular: a step overwrites the oldest slot instead of shifting rows, and
 * the dense mix scratch is sized here, so a steady-state step allocates
 * nothing.
 *
 * Parameter documentation and the refusal conditions live on the declaration
 * in Anderson.h: repeating them here would create a second parameter section
 * for the same argument, which Doxygen reports as a warning.
 */
Anderson::Anderson(int nx, int ny, int nz, int d, int m_history, void* mpi_comm,
                   FieldResidency residency)
    : m_(m_history), d_(d), nx_(nx), ny_(ny), nz_(nz), comm_(mpi_comm),
      residency_(residency) {
  if (nx_ <= 0 || ny_ <= 0 || nz_ <= 0) {
    throw std::invalid_argument("Anderson: extents must be positive");
  }
  if (d_ < 1) {
    throw std::invalid_argument("Anderson: d must be >= 1");
  }
  if (m_ < 1 || m_ > std::numeric_limits<int>::max() / m_) {
    throw std::invalid_argument("Anderson: m_history must be positive and its square fit an MPI count");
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
      g_row.emplace_back(tag_g, nx_, ny_, nz_, residency_);
      f_row.emplace_back(tag_f, nx_, ny_, nz_, residency_);
    }
    hist_g_.push_back(std::move(g_row));
    hist_f_.push_back(std::move(f_row));
  }

  // Circular history: the first step writes slot 0, so the newest slot starts
  // at m_ - 1. The scratch is sized for m() once; mix() reuses it, so a
  // steady-state step allocates no slab and no dense scratch.
  head_ = m_ - 1;
  const std::size_t mm = static_cast<std::size_t>(m_);
  packed_.assign(mm * mm, 0.0);
  gram_.assign(mm * mm, 0.0);
  const std::size_t nn = mm + 1;
  kkt_orig_.assign(nn * nn, 0.0);
  kkt_.assign(nn * nn, 0.0);
  sol_.assign(nn, 0.0);
  fp_.assign(mm, nullptr);
  gp_.assign(mm, nullptr);
}

/**
 * \brief Clear the history.
 *
 * Only the two pieces of liveness state are reset; the next step() starts a
 * fresh run. The buffers are deliberately NOT zeroed: `live_` is what governs
 * which slots may be read, a stale slot is always overwritten by the circular
 * write before mix() can reach it, and zeroing m() x d() slabs per reset was
 * pure memory traffic.
 */
void Anderson::reset() {
  live_ = 0;
  head_ = m_ - 1;
  last_residual_norm2_ = kNoResidualNorm2;
}

/**
 * \brief Apply a fixed-point step.
 *
 * On entry `iterate` holds x^k, `g_of_x` holds g(x^k) and `residual` holds
 * f^k = g(x^k) - x^k; on exit `iterate` holds x^{k+1}. The history (which owns
 * its storage) receives copies of g(x^k) and f^k in the next circular slot; the
 * oldest slot is overwritten when the history is full. A stagnated residual
 * norm, or a history of one, yields the plain step g(x^k); otherwise mix()
 * applies the constrained LS combination.
 *
 * The return value and the refusal conditions are documented on the
 * declaration in Anderson.h.
 */
double Anderson::step(const std::vector<Field<double>*>& iterate,
                      const std::vector<Field<double>*>& g_of_x,
                      const std::vector<Field<double>*>& residual) {
  // Pack the preflight verdict with the local norm to keep one collective
  // on the successful path. Refuse everywhere before changing history.
  std::array<double, 2> local{};
  std::string reason;
  try {
    validate_operand(iterate, d_, nx_, ny_, nz_, residency_, "iterate");
    validate_operand(g_of_x, d_, nx_, ny_, nz_, residency_, "g_of_x");
    validate_operand(residual, d_, nx_, ny_, nz_, residency_, "residual");
#ifdef ALOUETTE_HAVE_GPU
    if (residency_ == FieldResidency::Cuda) {
      for (auto it = iterate.begin(); it != iterate.end(); ++it) {
        if (std::find(iterate.begin(), it, *it) != it)
          throw std::invalid_argument("Anderson::step: CUDA iterate components must be distinct");
      }
      for (const auto* operands : {&iterate, &g_of_x, &residual})
        for (const auto* field : *operands) detail::FieldOps::check(*field);
      for (const auto* f : residual) local[0] += detail::FieldOps::sum_squares(*f);
    } else
#endif
    {
      local[0] = local_squared_norm(residual);
    }
  } catch (const std::exception& error) {
    reason = error.what();
    local[1] = 1.0;
  }
  MPI_Comm comm = to_mpi_comm(comm_);
  std::array<double, 2> global{};
  MPI_Allreduce(local.data(), global.data(), static_cast<int>(local.size()),
                MPI_DOUBLE, MPI_SUM, comm);
  if (global[1] != 0.0) {
    throw std::invalid_argument(collective_failure(local[1] == 0.0, reason, comm_));
  }
  const double norm2 = global[0];
  if (!std::isfinite(norm2)) {
    reset();
    throw std::runtime_error("Anderson::step: non-finite residual norm");
  }

  // Circular history: advance to the next physical slot and overwrite it.
  // When the history is full this is the oldest entry, so nothing is shifted,
  // allocated or freed. The logical order is newest-first: logical j lives at
  // (head_ - j + m_) % m_.
  head_ = (head_ + 1) % m_;
  copy_into_history(g_of_x, hist_g_[static_cast<std::size_t>(head_)]);
  copy_into_history(residual, hist_f_[static_cast<std::size_t>(head_)]);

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
 * x^{k+1} = sum_{a < k} alpha_a g(x_{slot(a)}) with (alpha, lambda) the
 * solution of [G e; e^T 0] [alpha; lambda] = [0; 1], G_ab = <f_a, f_b>
 * reduced globally. The logical index a is newest-first; `slot(a)` maps it to
 * the circular history.
 *
 * Only the upper triangle of the local Gram block is accumulated, then
 * mirrored before the ONE packed MPI_Allreduce: the products are commutative,
 * so G_ba is bitwise identical to G_ab and the reduction payload is unchanged.
 * The dense scratch is owned by the accelerator (sized for m() at
 * construction), so a steady-state mix allocates nothing. A singular KKT solve,
 * or one whose backward error exceeds `kKktBackwardTolerance`, falls back to
 * alpha = (1, 0, ..., 0), the newest g(x) alone. The backward-error check is
 * the scale-aware conditioning guard: a hard rank floor on the Gram was
 * measured to reject legitimate high-contrast histories.
 *
 * Precondition, guaranteed by step(): 2 <= live_ <= m(), so logical slots
 * 0..live_-1 are the live_-most recent entries (newest first) and all of them
 * have been written.
 */
void Anderson::mix(const std::vector<Field<double>*>& iterate) {
  const int k = live_;
  const std::size_t k_size = static_cast<std::size_t>(k);
  const std::size_t kk = k_size * k_size;
  MPI_Comm comm = to_mpi_comm(comm_);

  // Packed local Gram partial sums, entry (a, b) at index a*k + b. Only the
  // upper triangle is accumulated; the lower triangle is mirrored before the
  // collective because the products are commutative.
  std::fill(packed_.begin(), packed_.begin() + kk, 0.0);
#ifdef ALOUETTE_HAVE_GPU
  const bool fused = residency_ == FieldResidency::Cuda && k <= kFusedHistory &&
                     d_ <= kFusedComponents;
  if (fused) {
    const auto cells = hist_f_[0][0].size();
    CudaGram op{k*(k+1)/2, k, cells, {}};
    for (int ax = 0; ax < d_; ++ax)
      for (int a = 0; a < k; ++a)
        op.residual[ax*k+a] = detail::FieldOps::view(hist_f_[slot(a)][ax], true).data();
    std::array<double, kFusedHistory*(kFusedHistory+1)/2> triangle{};
    Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>
        output(triangle.data(), op.value_count);
    Kokkos::parallel_reduce("Anderson Gram", CudaRange(0, cells*d_), op, output);
    int p = 0;
    for (int a = 0; a < k; ++a)
      for (int b = a; b < k; ++b) packed_[a*k+b] = triangle[p++];
  } else
#endif
  for (int ax = 0; ax < d_; ++ax) {
    const std::size_t ad = static_cast<std::size_t>(ax);
#ifdef ALOUETTE_HAVE_GPU
    if (residency_ == FieldResidency::Cuda) {
      const auto field = [&](std::size_t j) -> const Field<double>& {
        return hist_f_[static_cast<std::size_t>(slot(static_cast<int>(j)))][ad];
      };
      for (std::size_t a = 0; a < k_size; ++a) {
        for (std::size_t b = a; b < k_size; b += 2) {
          const bool paired = b + 1 < k_size;
          if (paired) {
            const auto sums = detail::FieldOps::dot_pair(field(a), field(b), field(b + 1));
            packed_[a * k_size + b] += sums[0];
            packed_[a * k_size + b + 1] += sums[1];
          } else {
            packed_[a * k_size + b] += (a == b)
                ? detail::FieldOps::sum_squares(field(a))
                : detail::FieldOps::dot(field(a), field(b));
          }
        }
      }
      continue;
    }
#endif
    for (std::size_t a = 0; a < k_size; ++a) {
      fp_[a] =
          hist_f_[static_cast<std::size_t>(slot(static_cast<int>(a)))][ad]
              .data();
    }
    const std::size_t n =
        hist_f_[static_cast<std::size_t>(slot(0))][ad].size();
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t a = 0; a < k_size; ++a) {
        const double fa = fp_[a][i];
        for (std::size_t b = a; b < k_size; ++b) {
          packed_[a * k_size + b] += fa * fp_[b][i];
        }
      }
    }
  }
  for (std::size_t a = 0; a < k_size; ++a) {
    for (std::size_t b = a + 1; b < k_size; ++b) {
      packed_[b * k_size + a] = packed_[a * k_size + b];
    }
  }
  MPI_Allreduce(packed_.data(), gram_.data(), static_cast<int>(kk), MPI_DOUBLE,
                MPI_SUM, comm);

  // Assemble [G e; e^T 0] and [0; ...; 0; 1] into the preallocated row-major
  // buffer. `sol_` holds the right-hand side, then the solution: alpha =
  // sol_[0..k-1], the Lagrange multiplier = sol_[k]. The KKT constraint makes
  // the system nonsingular even when the Gram block is rank-deficient, so the
  // meaningful guard is the backward error of the solved system, not a pivot
  // floor on the Gram (a relative pivot floor was measured to reject 6308
  // legitimate high-contrast histories in m4.laminate_2d and destroy the
  // acceleration).
  const int n = k + 1;
  const std::size_t n_size = static_cast<std::size_t>(n);
  const std::size_t nn = n_size * n_size;
  std::fill(kkt_.begin(), kkt_.begin() + nn, 0.0);
  std::fill(sol_.begin(), sol_.begin() + n_size, 0.0);
  for (std::size_t a = 0; a < k_size; ++a) {
    for (std::size_t b = 0; b < k_size; ++b) {
      kkt_[a * n_size + b] = gram_[a * k_size + b];
    }
    kkt_[a * n_size + k_size] = 1.0;  // e column
    kkt_[k_size * n_size + a] = 1.0;  // e^T row
  }
  sol_[k_size] = 1.0;
  std::copy_n(kkt_.begin(), nn, kkt_orig_.begin());

  const auto finite = [](double x) { return std::isfinite(x); };
  bool usable = std::all_of(kkt_.begin(), kkt_.begin() + nn, finite) &&
                solve_in_place(kkt_, sol_, n) &&
                std::all_of(sol_.begin(), sol_.begin() + n_size, finite);
  if (usable) {
    // Backward-error check on the SOLVED system: ||A x - b||_inf against
    // ||A||_inf ||x||_inf n + ||b||_inf. This is scale-aware and does not
    // reject an ill-conditioned but accurate solve.
    double max_a = 0.0;
    double max_x = 0.0;
    for (int i = 0; i < n; ++i) {
      max_x = std::max(max_x, std::fabs(sol_[static_cast<std::size_t>(i)]));
      for (int j = 0; j < n; ++j) {
        max_a = std::max(
            max_a, std::fabs(kkt_orig_[static_cast<std::size_t>(i) * n_size +
                                        static_cast<std::size_t>(j)]));
      }
    }
    double max_r = 0.0;
    for (int i = 0; i < n; ++i) {
      double row = 0.0;
      for (int j = 0; j < n; ++j) {
        row += kkt_orig_[static_cast<std::size_t>(i) * n_size +
                         static_cast<std::size_t>(j)] *
               sol_[static_cast<std::size_t>(j)];
      }
      const double rhs = (i == k) ? 1.0 : 0.0;
      max_r = std::isfinite(row) ? std::max(max_r, std::fabs(row - rhs))
                                 : std::numeric_limits<double>::infinity();
    }
    const double denom = max_a * max_x * static_cast<double>(n) + 1.0;
    usable = std::isfinite(denom) && max_r <= kKktBackwardTolerance * denom;
  }
  if (!usable) {
    // Singular or inaccurate KKT solve: mix nothing. alpha = (1, 0, ..., 0)
    // is the newest g(x) alone -- always a legal fixed-point step, never worse
    // than not mixing.
    auto& newest = hist_g_[static_cast<std::size_t>(head_)];
    for (std::size_t ax = 0; ax < newest.size(); ++ax)
      iterate[ax]->copy_from(newest[ax]);
    return;
  }

  // x^{k+1} = sum_{a < k} alpha_a g(x_{slot(a)}), alpha from the first k
  // entries.
#ifdef ALOUETTE_HAVE_GPU
  if (fused) {
    const auto cells = iterate[0]->size();
    CudaMix op{{}, {}, {}, cells, k};
    for (int a = 0; a < k; ++a) op.coefficient[a] = sol_[a];
    for (int ax = 0; ax < d_; ++ax) {
      op.iterate[ax] = detail::FieldOps::view(*iterate[ax], false).data();
      for (int a = 0; a < k; ++a)
        op.image[ax*k+a] = detail::FieldOps::view(hist_g_[slot(a)][ax], true).data();
    }
    const Kokkos::Cuda exec;
    Kokkos::parallel_for("Anderson mix", CudaRange(exec, 0, cells*d_), op);
    for (auto* f : iterate) detail::FieldOps::device_written(*f);
    return;
  }
#endif
  for (int ax = 0; ax < d_; ++ax) {
    const std::size_t ad = static_cast<std::size_t>(ax);
#ifdef ALOUETTE_HAVE_GPU
    if (residency_ == FieldResidency::Cuda) {
      auto& dst = *iterate[ad];
      detail::FieldOps::fill(dst, 0.0);
      for (std::size_t a = 0; a < k_size; ++a)
        detail::FieldOps::axpy(dst, sol_[a],
            hist_g_[static_cast<std::size_t>(slot(static_cast<int>(a)))][ad]);
      continue;
    }
#endif
    for (std::size_t a = 0; a < k_size; ++a) {
      gp_[a] =
          hist_g_[static_cast<std::size_t>(slot(static_cast<int>(a)))][ad]
              .data();
    }
    double* ip = iterate[ad]->data();
    const std::size_t n_cells = iterate[ad]->size();
    for (std::size_t i = 0; i < n_cells; ++i) {
      double acc = 0.0;
      for (std::size_t a = 0; a < k_size; ++a) {
        acc += sol_[a] * gp_[a][i];
      }
      ip[i] = acc;
    }
  }
}

}  // namespace core
}  // namespace alouette
