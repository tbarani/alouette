// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file Anderson.h
 * \brief Anderson acceleration (AA(m)) for fixed-point iterations on
 *        distributed Fields, with the Gram matrix reduced globally.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/Field.h"

#include <vector>

namespace alouette {
namespace core {

/**
 * \brief Anderson acceleration (AA(m)) over per-axis distributed Fields.
 *
 * A physics-agnostic fixed-point accelerator: the driver supplies the
 * iterate, its image under the fixed-point map, and the residual, and this
 * class owns the history and the small constrained least-squares solve.
 * The history stays in the selected residency. The small globally reduced
 * Gram matrix and constrained least-squares solve stay on the host.
 */
class Anderson {
 public:
  /**
   * \brief Construct an AA(m) accelerator.
   * \param nx        Local slab extent along axis 0.
   * \param ny        Local slab extent along axis 1.
   * \param nz        Local slab extent along axis 2.
   * \param d         Number of field components (e.g. 2 for a 2D cell, 3 for 3D).
   * \param m_history Maximum number of residuals kept (the standard AA(m) knob).
   * \param mpi_comm  The MPI communicator (opaque void*, reinterpreted to
   *                  MPI_Comm in the .cxx -- the sanctioned boundary that
   *                  keeps mpi.h out of public headers).
   * \param residency Storage for the history and all step operands.
   * \throws std::invalid_argument On non-positive extents, on d < 1, on
   *         m_history < 1 or its square exceeding an MPI count, or on a null communicator.
   */
  Anderson(int nx, int ny, int nz, int d, int m_history, void* mpi_comm,
           FieldResidency residency = FieldResidency::Host);

  /**
   * \brief The AA(m) parameter.
   * \return The history depth requested at construction.
   */
  int m() const { return m_; }

  /**
   * \brief Number of components (axes) the iterate carries.
   * \return The d passed to the constructor (2 or 3 for the cell problem).
   */
  int d() const { return d_; }

  /**
   * \brief Number of LIVE history entries (0 .. m()).
   *
   * The rest of the allocated slots are stale and never read (fixed after
   * the rewrite review caught the old body returning the allocated size,
   * i.e. always m()).
   *
   * \return The number of slots the next mix() may use.
   */
  int historySize() const { return live_; }

  /// Clear the history; the next step starts a fresh run.
  void reset();

  /**
   * \brief Apply a fixed-point step.
   *
   * On entry, `iterate` holds the previous iterate x^k (one Field per axis),
   * `g_of_x` holds the proposed next iterate g(x^k) (same layout), and
   * `residual` holds the newest fixed-point residual f^k = g(x^k) - x^k.
   * On exit, `iterate` holds the mixed next iterate x^{k+1}: if the history
    * has at least two usable entries, the constrained LS combination;
    * otherwise, simply g(x^k).
   *
   * The history buffers are updated from copies of g_of_x and residual.
   *
   * \param iterate  In/out: the iterate (one Field per axis).
   * \param g_of_x   In: the proposed next iterate (one Field per axis, not
   *                 modified). Must have the same shape as iterate.
   * \param residual In: the fixed-point residual f^k = g(x^k) - x^k. Must
   *                 have the same shape as iterate.
   * \return The squared L2 norm of the supplied residual, globally reduced
   *         (house rule 8). The driver uses this for stagnation detection
   *         and as the convergence monitor's raw value.
   * \throws std::invalid_argument If any rank supplies an invalid operand
   *         (including wrong residency or active CUDA staging).
   */
  double step(const std::vector<Field<double>*>& iterate,
              const std::vector<Field<double>*>& g_of_x,
              const std::vector<Field<double>*>& residual);

 private:
  int m_;
  int d_;
  int nx_, ny_, nz_;
  void* comm_;  // MPI_Comm as void*; cast in the .cxx
  FieldResidency residency_;

  // History: hist_g_[slot][a] = g(x) for axis a; same for hist_f_. The rows
  // are allocated ONCE at construction and never resized: the history is
  // circular, so a step overwrites the oldest slot instead of shifting rows.
  // `head_` is the physical slot of the newest entry; logical index j (0 =
  // newest) lives at (head_ - j + m_) % m_.
  std::vector<std::vector<Field<double>>> hist_g_;
  std::vector<std::vector<Field<double>>> hist_f_;

  // Squared L2 norm of the residual passed to the LAST step, globally
  // reduced. -1.0 marks "no step yet". Used for stagnation detection.
  double last_residual_norm2_ = -1.0;

  // Number of LIVE history slots (0 .. m()). The newest `live_` logical
  // entries are valid; a stagnation reset drops this to 1 (the newest entry
  // only). This replaces probing the slots' norms -- probing would cost m
  // global reductions per step.
  int live_ = 0;

  // Physical slot of the newest history entry. Starts at m_ - 1 so the first
  // step writes slot 0; reset() restores that state.
  int head_ = 0;

  // Reusable dense scratch for step()/mix(): the physical-slot-indexed
  // symmetric Gram cache (m_ * m_, entry p * m_ + q), the single-row reduction
  // buffers (length m_), the original KKT matrix for the backward-error check,
  // and the KKT solution. Sized for m() at construction, so a steady-state step
  // allocates no slab and no dense scratch.
  std::vector<double> gram_cache_;
  std::vector<double> row_local_;
  std::vector<double> row_global_;
  std::vector<double> kkt_orig_;
  std::vector<double> kkt_;
  std::vector<double> sol_;

  /// \brief Physical slot of logical history entry `j` (0 = newest).
  /// \param j Logical index in 0..live_-1.
  /// \return The slot in 0..m()-1.
  int slot(int j) const { return (head_ - j + m_) % m_; }

  // Solve the (k+1) x (k+1) KKT system for the constrained LS and write
  // x_{k+1} = sum alpha_j hist_g_[slot(j)] back into `iterate`. Caller
  // guarantees 2 <= live_ <= m().
  void mix(const std::vector<Field<double>*>& iterate);
};

}  // namespace core
}  // namespace alouette
