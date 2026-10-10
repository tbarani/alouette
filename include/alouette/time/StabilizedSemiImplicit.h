// StabilizedSemiImplicit: spectral IMEX time integrator for phase-field models.
//
// Update, per field a, in Fourier space (see docs/DEVELOPMENT_PLAN.md §5):
//
//   uhat_a^{n+1} = [ (1 + S_a dt) uhat_a^n + dt * Nhat_a^n ]
//                  / [ 1 + dt (S_a - Lhat_a(k)) ]
//
// with Lhat_a the diagonal linear symbol (Model::linear_symbol) and Nhat_a
// the transform of the explicit nonlinear term built from
// Model::explicit_rhs (local density) and Model::nonlinear_symbol (the
// spectral operator applied to it). The 2/3-rule dealiasing is applied both
// to the band-limited state used to evaluate the nonlinearity and to the
// transformed nonlinear term.
//
// This class is also the BASE for other spectral schemes (see
// time/AdamsBashforthMoulton.h): the step driver is
//
//     forward_state() -> compute_nhat() -> apply_update() -> inverse_state()
//
// and a subclass only overrides `apply_update`, so the FFT plumbing, the
// dealiasing, the source term and the Lyapunov gather are shared rather than
// duplicated.
//
// The class owns its FFT backend (RAII) and copies of the state fields.
// Nothing here is Kokkos-facing: all elementwise work goes through
// Field<T>::host and Runtime::for_each_3d.
#pragma once

#include "alouette/core/Field.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/FftBackend.h"
#include "alouette/models/Model.h"

#include <complex>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace alouette {

class StabilizedSemiImplicit {
 public:
  StabilizedSemiImplicit(const SpectralGrid2D& grid, const Model& model,
                         double dt);
  virtual ~StabilizedSemiImplicit();

  StabilizedSemiImplicit(const StabilizedSemiImplicit&) = delete;
  StabilizedSemiImplicit& operator=(const StabilizedSemiImplicit&) = delete;
  StabilizedSemiImplicit(StabilizedSemiImplicit&&) = delete;
  StabilizedSemiImplicit& operator=(StabilizedSemiImplicit&&) = delete;

  int n_fields() const { return static_cast<int>(u_.size()); }
  double dt() const { return dt_; }
  double time() const { return time_; }
  void set_time(double t) { time_ = t; }

  // Change the time step between steps. The update reads dt at each step, so
  // changing it mid-run is safe; this exists so a caller can mirror an
  // adaptive schedule (the Marlin / PFHub benchmarks use one).
  void set_dt(double dt) {
    if (!(dt > 0.0)) {
      throw std::invalid_argument("StabilizedSemiImplicit::set_dt: dt > 0");
    }
    dt_ = dt;
  }

  // Optional substepping, mirroring Marlin's `spectral_solve_substeps`: each
  // step() advances the clock by dt() but performs `n` internal updates of
  // dt()/n. Default 1, i.e. off.
  //
  // This is NOT needed for stability -- the stabilized scheme is
  // unconditionally stable -- it is for accuracy when the outer dt is large,
  // and it is how the Marlin benchmarks are run. With n = 1 the update is
  // bit-identical to before.
  void set_substeps(int n) {
    if (n < 1) {
      throw std::invalid_argument(
          "StabilizedSemiImplicit::set_substeps: n >= 1");
    }
    substeps_ = n;
  }
  int substeps() const { return substeps_; }

  Field<double>& field(int a) { return u_.at(static_cast<std::size_t>(a)); }
  const Field<double>& field(int a) const {
    return u_.at(static_cast<std::size_t>(a));
  }

  // The grid the solver actually uses, i.e. with ox0/oy0 set to this rank's
  // pencil origin. Callers MUST use this (not their own grid) to learn the
  // decomposition: the constructor works on a copy, so the grid passed in is
  // never modified.
  const SpectralGrid2D& grid() const { return grid_; }

  // Global index of this rank's local (0,0) cell. Convenience over grid().
  int local_x0() const { return grid_.ox0; }
  int local_y0() const { return grid_.oy0; }
  int local_z0() const { return grid_.oz0; }

  // Advance one step. The model's manufactured source (if any) is added at
  // time `time()`.
  void step();

  // One update of size `h` at physical time `t`. step() calls this
  // `substeps()` times with h = dt/substeps. Not virtual: the scheme-specific
  // part is `apply_update`.
  void advance(double h, double t);

  // The declared Lyapunov functional evaluated on the current state.
  double lyapunov() const;

  // Collective checkpoint/restart of the full solver state: every field and
  // the clock. The file stores the GLOBAL field in canonical order, so a
  // checkpoint written on np ranks restarts on any np. Collective over the
  // solver's communicator -- every rank must call it. See io/Checkpoint.h.
  //
  // `load_checkpoint` is virtual so a multistep scheme can reset whatever
  // extrapolation history it keeps (that history is not physical state).
  void save_checkpoint(const std::string& path) const;
  virtual void load_checkpoint(const std::string& path);

  void set_dealiasing(bool on) { dealias_ = on; }
  bool dealiasing() const { return dealias_; }

 protected:
  // ---- scheme hook -------------------------------------------------------
  // Turn the current uhat_ (u^n) and nhat_ (N^n) into the next uhat_.
  // Subclasses override this and nothing else.
  virtual void apply_update(double h);

  // ---- shared spectral plumbing ------------------------------------------
  // u_ -> uhat_ (forward transform of the state).
  void forward_state();
  // uhat_ -> nhat_: band-limited inverse transform, the model's local
  // nonlinear density, its transform, dealiasing and the P_a symbol, plus the
  // manufactured source at time `t`.
  void compute_nhat(double t);
  // uhat_ -> u_.
  void inverse_state();

  void apply_dealias(Field<std::complex<double>>& f) const;
  ConstFields ubl_view() const;
  Fields nloc_view();

  int lnx() const { return u_.empty() ? 0 : u_.front().extent(0); }
  int lny() const { return u_.empty() ? 0 : u_.front().extent(1); }
  int lnz() const { return u_.empty() ? 0 : u_.front().extent(2); }

  SpectralGrid2D grid_;
  const Model* model_{nullptr};
  double dt_{0.0};
  int substeps_{1};
  double time_{0.0};
  bool dealias_{true};

  // The transform is mutable because lyapunov() is logically const (it does
  // not change the state) yet needs a forward transform to evaluate the
  // gradient energy spectrally.
  mutable std::unique_ptr<FftBackend> fft_;

  std::vector<Field<double>> u_;       // current real state
  std::vector<Field<double>> ubl_;     // band-limited copies (nonlinear)
  std::vector<Field<double>> nloc_;    // local densities
  std::vector<Field<double>> src_;     // manufactured source scratch
  std::vector<Field<std::complex<double>>> uhat_;  // forward transform of u
  std::vector<Field<std::complex<double>>> nhat_;  // explicit term (spectral)
  std::vector<Field<std::complex<double>>> Lhat_;  // linear symbol
  std::vector<Field<std::complex<double>>> Phat_;  // nonlinear symbol

  // Scratch spectral buffers (owned; Field has no default constructor, so
  // these are heap-allocated after the grid is known).
  std::unique_ptr<Field<std::complex<double>>> work_hat_;
  std::unique_ptr<Field<std::complex<double>>> in_cplx_;
  std::vector<double> S_;

 private:
  // Lazily allocated scratch for the spectral Lyapunov evaluation: the bulk
  // density and one transform buffer. Kept mutable because lyapunov() is
  // logically const.
  void ensure_lyapunov_scratch() const;

  mutable std::unique_ptr<Field<double>> lyap_bulk_;
  mutable std::unique_ptr<Field<std::complex<double>>> lyap_cplx_;
  mutable std::unique_ptr<Field<std::complex<double>>> lyap_hat_;
};

}  // namespace alouette
