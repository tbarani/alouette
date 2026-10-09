// AdamsBashforthMoulton: semi-implicit Adams-Bashforth-Moulton time integrator.
//
// This is the scheme Marlin calls `[TensorSolver] type = AdamsBashforthMoulton`
// (and which its benchmarks 02a use). It is SEMI-IMPLICIT, not explicit: the
// stiff linear term is still treated implicitly, and only the nonlinear term
// gets the multistep extrapolation. Per substep, per field a:
//
//   predictor (Adams-Bashforth):
//     uhat_a^* = [ uhat_a^n + h * sum_{i=0}^{p-1} beta_i * Nhat_a^{n-i} ]
//                / [ 1 - h * Lhat_a(k) ]
//
//   corrector (Adams-Moulton, optional, `corrector_steps` times):
//     uhat_a^{n+1} = [ uhat_a^n + h * sum_{i=0}^{q-1} alpha_i * Nhat_a^{n+1-i} ]
//                    / [ 1 - h * Lhat_a(k) ]
//
// The coefficients are the standard AB/AM ones, identical to Marlin's:
//
//   beta  : AB1 {1}, AB2 {3/2, -1/2}, AB3 {23/12, -16/12, 5/12}, ...
//   alpha : AM1 {1}, AM2 {1/2, 1/2}, AM3 {5/12, 8/12, -1/12}, ...
//
// Notes
//   * There is NO stabilization constant S here -- Marlin's scheme has none.
//     Stability comes from the implicit linear term plus substepping
//     (`set_substeps`), which is why Marlin runs these cases with
//     `substeps = 2000`.
//   * The predictor order falls back to AB1 when the step size changes, as
//     Marlin does (`dt_changed`), because the multistep weights assume a
//     constant h.
//   * Only `apply_update` differs from the base class, so the FFT plumbing,
//     dealiasing, source term and Lyapunov gather are shared.
#pragma once

#include "alouette/core/SpectralGrid.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include <complex>
#include <vector>

namespace alouette {

class AdamsBashforthMoulton : public StabilizedSemiImplicit {
 public:
  // Highest supported AB/AM order (Marlin's `max_order`).
  static constexpr int kMaxOrder = 5;

  AdamsBashforthMoulton(const SpectralGrid2D& grid, const Model& model,
                        double dt);

  // Adams-Bashforth predictor order, 1..kMaxOrder. Default 2.
  void set_predictor_order(int order);
  // Adams-Moulton corrector order, 1..kMaxOrder. Default 2.
  void set_corrector_order(int order);
  // Number of corrector iterations. Default 0, i.e. predictor only -- which is
  // what Marlin's benchmarks use.
  void set_corrector_steps(int steps);

  int predictor_order() const { return pred_order_; }
  int corrector_order() const { return corr_order_; }
  int corrector_steps() const { return corr_steps_; }

  // Restore the fields and the clock, then DROP the extrapolation history.
  //
  // The history is Nhat at previous steps, and Nhat = P_a * FFT(n_a) with
  // P_a = -M k^2 for a conserved field -- which vanishes at k = 0 and is
  // therefore not invertible, so the history cannot be recovered from a stored
  // state. A restarted run re-initialises the multistep scheme: AB1 on the
  // first step, then ramping up to the requested order. That is a property of
  // the scheme, not a defect of the checkpoint, and it is why a restart of an
  // order>1 ABM run is close to -- but not bit-identical to -- the
  // uninterrupted run.
  void load_checkpoint(const std::string& path) override;

 protected:
  void apply_update(double h) override;

 private:
  int pred_order_{2};
  int corr_order_{2};
  int corr_steps_{0};

  // Nhat history per field, most recent first: hist_[a][0] is Nhat^{n-1}.
  // The slots are pre-allocated (Field has no default constructor), so
  // `hist_len_` -- not size() -- says how many are actually valid.
  std::vector<std::vector<Field<std::complex<double>>>> hist_;
  int hist_len_{0};

  // uhat^n, saved because the corrector re-applies the update from u^n rather
  // than from the predicted value.
  std::vector<Field<std::complex<double>>> un_;

  // The h of the previous update; a change resets the predictor to AB1.
  double last_h_{-1.0};
};

}  // namespace alouette
