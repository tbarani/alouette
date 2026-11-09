// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file AdamsBashforthMoulton.h
 * \brief AdamsBashforthMoulton: semi-implicit Adams-Bashforth-Moulton time integrator.
 * \author Tommaso Barani
 *
 * This is the scheme Marlin calls `[TensorSolver] type = AdamsBashforthMoulton`
 * (and which its benchmarks 02a use). It is SEMI-IMPLICIT, not explicit: the
 * stiff linear term is still treated implicitly, and only the nonlinear term
 * gets the multistep extrapolation. Per substep, per field a:
 *
 *   predictor (Adams-Bashforth):
 *     uhat_a^* = [ uhat_a^n + h * sum_{i=0}^{p-1} beta_i * Nhat_a^{n-i} ]
 *                / [ 1 - h * Lhat_a(k) ]
 *
 *   corrector (Adams-Moulton, optional, `corrector_steps` times):
 *     uhat_a^{n+1} = [ uhat_a^n + h * sum_{i=0}^{q-1} alpha_i * Nhat_a^{n+1-i} ]
 *                    / [ 1 - h * Lhat_a(k) ]
 *
 * The coefficients are the standard AB/AM ones, identical to Marlin's:
 *
 *   beta  : AB1 {1}, AB2 {3/2, -1/2}, AB3 {23/12, -16/12, 5/12}, ...
 *   alpha : AM1 {1}, AM2 {1/2, 1/2}, AM3 {5/12, 8/12, -1/12}, ...
 *
 * Notes
 *   * There is NO stabilization constant S here -- Marlin's scheme has none.
 *     Stability comes from the implicit linear term plus substepping
 *     (`set_substeps`), which is why Marlin runs these cases with
 *     `substeps = 2000`.
 *   * Requested order k selects the ABk rule: the predictor sums k samples
 *     (the current one plus k - 1 past values), so the row index is k - 1 and
 *     the implemented order ramps 1, 2, ..., k as the history fills (audit F03
 *     fixed an off-by-one that ran AB(k+1) for a request of ABk).
 *   * A CHANGE OF STEP SIZE DISCARDS the history and ramps back up on
 *     new-spacing samples (audit F05). A one-update fallback that kept the old
 *     history would later run equal-spacing weights over mixed spacings; the
 *     changed update itself runs AB1 with its corrector capped at AM2 (the
 *     current interval's two samples are the only compatible ones).
 *   * The corrector evaluates the manufactured source at the stage END t + h,
 *     where t is the stage time handed to apply_update -- NOT at time_ + h,
 *     which during substeps is the outer step's start and coincides only at
 *     substep zero (audit F06).
 *   * Only `apply_update` differs from the base class, so the FFT plumbing,
 *     dealiasing, source term and Lyapunov gather are shared.
 */
#pragma once

#include "alouette/core/SpectralGrid.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include <complex>
#include <vector>

namespace alouette {

/**
 * \brief Semi-implicit Adams-Bashforth-Moulton integrator: Marlin's scheme,
 *        available but NOT the default.
 *
 * SEMI-IMPLICIT, not explicit: the stiff linear term is still treated
 * implicitly and only the nonlinear term gets the multistep extrapolation.
 * Per substep, per field a, the predictor is
 *
 *   uhat_a^* = [ uhat_a^n + h * sum_{i=0}^{p-1} beta_i * Nhat_a^{n-i} ]
 *              / [ 1 - h * Lhat_a(k) ]
 *
 * and, when corrector_steps() > 0, the corrector is
 *
 *   uhat_a^{n+1} = [ uhat_a^n + h * sum_{i=0}^{q-1} alpha_i * Nhat_a^{n+1-i} ]
 *                  / [ 1 - h * Lhat_a(k) ] ,
 *
 * with the standard AB/AM weights listed in the file header (identical to
 * Marlin's `beta` and `alpha`).
 *
 * There is NO stabilization constant S here -- Marlin's scheme has none.
 * Stability comes from the implicit linear term plus substepping
 * (set_substeps), which is why Marlin runs these cases with substeps = 2000.
 *
 * Requested order k selects the ABk rule (k samples in the sum). A change of
 * step size DISCARDS the multistep history and the scheme ramps back up on
 * new-spacing samples; the changed update runs AB1 with its corrector capped
 * at AM2. The corrector evaluates the manufactured source at the stage END
 * t + h, with t the stage time handed to apply_update (audit F03/F05/F06).
 *
 * The scheme is FIRST ORDER regardless of predictor_order, because the
 * backward-Euler linear term caps the order (measured: AB1/AB2/AB3 dt-halving
 * ratios all about 2.0). That measurement is why the stabilized scheme remains
 * the default.
 *
 * Only apply_update differs from the base class, so the FFT plumbing,
 * dealiasing, source term and Lyapunov gather are shared.
 */
class AdamsBashforthMoulton : public StabilizedSemiImplicit {
 public:
  /// Highest supported AB/AM order (Marlin's `max_order`).
  static constexpr int kMaxOrder = 5;

  /**
   * \brief Construct the scheme and pre-allocate its multistep history.
   *
   * The history cannot be sized lazily -- Field has no default constructor --
   * so it is allocated here: kMaxOrder - 1 past Nhat values per field plus one
   * uhat^n copy per field. All of them are SPECTRAL, so they are sized from
   * the backend's outbox (snx/sny/snz): a half-spectrum solver must allocate
   * Nx/2+1 modes per line, not Nx (docs/DESIGN_R2C.md A2).
   *
   * \param grid  Global box, copied by the base constructor (use grid()).
   * \param model Model to integrate. Must outlive the solver.
   * \param dt    Initial time step.
   * \param mpi_comm Communicator for every collective (the FFT backend,
   *         lyapunov(), both checkpoint paths), inherited from the base
   *         constructor and used nowhere else here: this scheme overrides only
   *         apply_update. `nullptr`, the default, means Runtime::mpi_comm()
   *         and is byte-identical to the pre-parameter behaviour.
   * \param kind  Transform kind (FftKind::R2C default, FftKind::C2C full
   *         spectrum), forwarded to the base constructor (docs/DESIGN_R2C.md
   *         D7/A5).
   * \throws std::invalid_argument Propagated from the base constructor: dt
   *         <= 0, or a model with no fields, or a refused decomposition.
   */
  AdamsBashforthMoulton(const SpectralGrid2D& grid, const Model& model,
                        double dt, void* mpi_comm = nullptr,
                        FftKind kind = FftKind::R2C);

  /**
   * \brief Adams-Bashforth predictor order, 1..kMaxOrder. Default 2.
   *
   * Order k selects the ABk rule (k samples: the current value plus k - 1
   * past ones), so the implemented order ramps up as history accumulates. The
   * scheme ramps up from AB1 on the first update and after any change of step
   * size (the history is discarded), so a higher order buys no accuracy while
   * the linear term stays backward-Euler.
   *
   * \param order Requested order.
   * \throws std::invalid_argument If order is outside 1..kMaxOrder.
   */
  void set_predictor_order(int order);
  /**
   * \brief Adams-Moulton corrector order, 1..kMaxOrder. Default 2.
   * \param order Requested corrector order.
   * \throws std::invalid_argument If order is outside 1..kMaxOrder.
   */
  void set_corrector_order(int order);
  /**
   * \brief Number of corrector iterations. Default 0, i.e. predictor only --
   *        which is what Marlin's benchmarks use.
   *
   * Each iteration re-evaluates Nhat at the current iterate and re-applies the
   * update from u^n, not from the predicted value.
   *
   * \param steps Number of corrector iterations per substep.
   * \throws std::invalid_argument If steps < 0.
   */
  void set_corrector_steps(int steps);

  /**
   * \brief Requested Adams-Bashforth predictor order.
   * \return pred_order_, in 1..kMaxOrder.
   */
  int predictor_order() const { return pred_order_; }
  /**
   * \brief Requested Adams-Moulton corrector order.
   * \return corr_order_, in 1..kMaxOrder.
   */
  int corrector_order() const { return corr_order_; }
  /**
   * \brief Number of corrector iterations per substep.
   * \return corr_steps_; 0 means predictor only.
   */
  int corrector_steps() const { return corr_steps_; }

  /**
   * \brief Restore the fields and the clock, then DROP the extrapolation
   *        history.
   *
   * The history is Nhat at previous steps, and Nhat = P_a * FFT(n_a) with
   * P_a = -M k^2 for a conserved field -- which vanishes at k = 0 and is
   * therefore not invertible, so the history cannot be recovered from a stored
   * state. A restarted run re-initialises the multistep scheme: AB1 on the
   * first step, then ramping up to the requested order. That is a property of
   * the scheme, not a defect of the checkpoint, and it is why a restart of an
   * order>1 ABM run is close to -- but not bit-identical to -- the
   * uninterrupted run (measured deviation 1.44e-04).
   *
   * \param path HDF5 file written by save_checkpoint().
   * \throws std::runtime_error Propagated from the base class if the file does
   *         not match this solver or holds a different model.
   */
  void load_checkpoint(const std::string& path) override;

 protected:
  /**
   * \brief One Adams-Bashforth predictor plus optional Adams-Moulton
   *        corrector iterations.
   *
   * Overrides the base hook and nothing else, so the transforms, dealiasing,
   * source term and Lyapunov gather stay shared. A change of step size
   * discards the multistep history, so the changed update runs AB1 (with its
   * corrector capped at AM2) and the order ramps back up on new-spacing
   * samples; u^n is kept because the corrector re-applies the update from u^n
   * rather than from the predicted value.
   *
   * \param h Length of this update.
   * \param t Physical time at the START of this update; the corrector
   *          evaluates the manufactured source at the stage END t + h.
   */
  void apply_update(double h, double t) override;

 private:
  /// Requested Adams-Bashforth predictor order (default 2).
  int pred_order_{2};
  /// Requested Adams-Moulton corrector order (default 2).
  int corr_order_{2};
  /// Number of corrector iterations per substep (0 = predictor only).
  int corr_steps_{0};

  /// Nhat history per field, most recent first: hist_[a][0] is Nhat^{n-1}.
  ///
  /// The slots are pre-allocated (Field has no default constructor), so
  /// `hist_len_` -- not size() -- says how many are actually valid.
  std::vector<std::vector<Field<std::complex<double>>>> hist_;
  /// Number of valid history slots per field; ramps up from 0, which selects
  /// AB1.
  int hist_len_{0};

  /// uhat^n, saved because the corrector re-applies the update from u^n rather
  /// than from the predicted value.
  std::vector<Field<std::complex<double>>> un_;

  /// The h of the previous update; a change resets the predictor to AB1.
  double last_h_{-1.0};
};

}  // namespace alouette
