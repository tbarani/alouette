// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file Anderson.h
 * \brief Anderson acceleration (AA(m)) for fixed-point iterations on
 *        distributed Fields, with the Gram matrix reduced globally.
 * \author Tommaso Barani
 *
 * The accelerator is PHYSICS-AGNOSTIC: it operates on a user-supplied list of
 * Field<double> (the iterate, one entry per axis) plus the same-shape residual
 * Field<double>. It owns the history buffers and the small least-squares
 * solve; the driver owns the per-iteration cost (the FFT, the pointwise
 * product, ...). This is the piece M4 and M5 contractually share (the plan
 * names Anderson for both M4's `div(flux)` and M5's `div τ`), so it lives in
 * core/, the module both siblings depend on; the dependency DAG stays
 * `core -> fft -> models|thermal|mechanics -> ...`.
 *
 * The Gram matrix <f_a, f_b> is a GLOBAL inner product over the full grid
 * (house rule 8: not per-rank). The driver calls step() each iteration, which
 * (a) copies the proposed iterate and the residual into the history, and
 * (b) when the history is full, solves the CONSTRAINED least squares
 *
 *   min_alpha  || sum_j alpha_j f_j ||^2  s.t.  sum_j alpha_j = 1
 *
 * over the most recent m residuals and writes the next iterate as the
 * corresponding combination of the stored g(x) values:
 *
 *   x^{k+1} = sum_j alpha_j g(x_j) .
 *
 * For m = 5 the (m+1) x (m+1) KKT system is solved by Gaussian elimination
 * in double; a 5 x 5 system is far from the conditioning danger zone. History
 * is restarted on stagnation (the supplied residual norm did not decrease)
 * and on demand via reset().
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
 * The rationale (the reduction budget, the KKT solve, the stagnation
 * policy) is in the file header above; the per-method contracts are on
 * the methods.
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
   * \throws std::invalid_argument On non-positive extents, on d < 1, on
   *         m_history < 1, or on a null communicator.
   */
  Anderson(int nx, int ny, int nz, int d, int m_history, void* mpi_comm);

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
  int history_size() const { return live_; }

  /// Clear the history; the next step starts a fresh run.
  void reset();

  /**
   * \brief Apply a fixed-point step.
   *
   * On entry, `iterate` holds the previous iterate x^k (one Field per axis),
   * `g_of_x` holds the proposed next iterate g(x^k) (same layout), and
   * `residual` holds the newest fixed-point residual f^k = g(x^k) - x^k.
   * On exit, `iterate` holds the mixed next iterate x^{k+1}: if the history
   * is full, the constrained LS combination; if not, simply g(x^k).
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
   * \throws std::invalid_argument If the field counts or shapes disagree.
   */
  double step(const std::vector<Field<double>*>& iterate,
              const std::vector<Field<double>*>& g_of_x,
              const std::vector<Field<double>*>& residual);

 private:
  int m_;
  int d_;
  int nx_, ny_, nz_;
  void* comm_;  // MPI_Comm as void*; cast in the .cxx

  // History: hist_g_[j][a] = g(x_j) at slot j, axis a; same for hist_f_.
  // The slab-extent Fields are owned by Anderson and constructed at ctor.
  std::vector<std::vector<Field<double>>> hist_g_;
  std::vector<std::vector<Field<double>>> hist_f_;

  // Squared L2 norm of the residual passed to the LAST step, globally
  // reduced. -1.0 marks "no step yet". Used for stagnation detection.
  double last_residual_norm2_ = -1.0;

  // Number of LIVE history slots (0 .. m()). Slots are filled FIFO; a
  // stagnation reset drops this to 1 (the newest entry only). This
  // replaces probing the slots' norms -- probing would cost m global
  // reductions per step.
  int live_ = 0;

  // Solve the (m+1) x (m+1) KKT system for the constrained LS and write
  // x_{k+1} = sum alpha_j hist_g_[j] back into `iterate`. Caller guarantees
  // hist_f_.size() == m().
  void mix(std::vector<Field<double>*> iterate);
};

}  // namespace core
}  // namespace alouette
