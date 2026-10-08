// StabilizedSemiImplicit: spectral IMEX time integrator for phase-field
// models (M1, serial / single-rank 2D).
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
// The class owns its FFT backend (RAII) and copies of the state fields.
// Nothing here is Kokkos-facing: all elementwise work goes through
// Field<T>::host and Runtime::for_each_2d.
#pragma once

#include "alouette/core/Field.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/FftBackend.h"
#include "alouette/models/Model.h"

#include <complex>
#include <memory>
#include <vector>

namespace alouette {

class StabilizedSemiImplicit {
 public:
  StabilizedSemiImplicit(const SpectralGrid2D& grid, const Model& model,
                         double dt);
  ~StabilizedSemiImplicit();

  StabilizedSemiImplicit(const StabilizedSemiImplicit&) = delete;
  StabilizedSemiImplicit& operator=(const StabilizedSemiImplicit&) = delete;
  StabilizedSemiImplicit(StabilizedSemiImplicit&&) = delete;
  StabilizedSemiImplicit& operator=(StabilizedSemiImplicit&&) = delete;

  int n_fields() const { return static_cast<int>(u_.size()); }
  double dt() const { return dt_; }
  double time() const { return time_; }
  void set_time(double t) { time_ = t; }

  Field<double>& field(int a) { return u_.at(static_cast<std::size_t>(a)); }
  const Field<double>& field(int a) const {
    return u_.at(static_cast<std::size_t>(a));
  }

  // Advance one step. The model's manufactured source (if any) is added at
  // time `time()`.
  void step();

  // The declared Lyapunov functional evaluated on the current state.
  double lyapunov() const;

  void set_dealiasing(bool on) { dealias_ = on; }
  bool dealiasing() const { return dealias_; }

 private:
  void apply_dealias(Field<std::complex<double>>& f) const;
  ConstFields ubl_view() const;
  Fields nloc_view();

  SpectralGrid2D grid_;
  const Model* model_{nullptr};
  double dt_{0.0};
  double time_{0.0};
  bool dealias_{true};

  std::unique_ptr<FftBackend> fft_;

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
};

}  // namespace alouette
