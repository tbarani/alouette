// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_cuda_step.cxx
 * \brief Compare one stabilized CUDA stage and its constituent buffers to Host.
 * \author Tommaso Barani
 */
#include "alouette/time/StabilizedSemiImplicit.h"
#include "alouette/models/FissionGas.h"
#include "alouette/models/PoreMigration.h"
#include "alouette/models/ThermalPhaseField.h"
#include "../src/models/DeviceThermodynamics.h"
#include "free_energy_registry.h"
#include "test_free_energy_registry.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
using namespace alouette;
using Complex = std::complex<double>;
using Shape = std::array<int, 3>;
constexpr double kTolerance = 1e-11;
constexpr double kNegativeControlFloor = 0.05;
constexpr double kDt = 0.017;
constexpr double kStageTime = 0.61;

class Probe final : public StabilizedSemiImplicit {
 public:
  using StabilizedSemiImplicit::StabilizedSemiImplicit;
  void prepare(double t) { forward_state(); compute_nhat(t); }
  void zero_stabilization() { std::fill(S_.begin(), S_.end(), 0.0); }
  const auto& transformed(int a) const { return uhat_[a]; }
  const auto& band(int a) const { return ubl_[a]; }
  const auto& density(int a) const { return nloc_[a]; }
  const auto& explicit_term(int a) const { return nhat_[a]; }
  const auto& linear(int a) const { return Lhat_[a]; }
  const auto& nonlinear(int a) const { return Phat_[a]; }
  const auto& source(int a) const { return src_[a]; }
  std::size_t flux_count() const { return flux_.size(); }
  bool need_derivs() const { return need_derivs_; }
  const auto& flux(int b) const { return flux_[static_cast<std::size_t>(b)]; }
  const auto& gradient(int a, int c) const {
    return grad_[static_cast<std::size_t>(a) * derivs_.dim + c];
  }
};

void require(bool ok, std::string_view what) {
  if (!ok) throw std::runtime_error(std::string(what));
}

std::unique_ptr<Model> make_any_model(const std::string& name) {
  if (auto model = generated::make_model(name)) return model;
  return test_generated::make_model(name);
}

struct Errors {
  double uhat{}, band{}, density{}, nhat{}, source{}, output{}, mass{}, energy{};
  double flux{}, grad{}, zero_mode{}, thermal_derived{}, thermal_enthalpy{};
  double fission_derived{}, pore_derived{}, pore_temperature{}, pore_clamp{};
  double pore_nhat_off{}, pore_nhat_on{};
};

template <class T>
double compare(const Field<T>& host, const Field<T>& device, std::string_view label,
               double tolerance = kTolerance) {
  require(host.shape3() == device.shape3(), "unexpected spectrum/field shape");
  const auto [nx, ny, nz] = host.shape3();
  Field<T> staged("readback", nx, ny, nz);
  staged.copy_from(device);
  double worst = 0;
  std::size_t worst_index = 0;
  for (std::size_t i = 0; i < host.size(); ++i) {
    const auto scale = std::max(1.0, std::abs(host.data()[i]));
    const double error = std::abs(staged.data()[i] - host.data()[i]) / scale;
    require(std::isfinite(error), label);
    if (error > worst) {
      worst = error;
      worst_index = i;
    }
  }
  if (!(worst < tolerance)) {
    std::ostringstream message;
    message.precision(17);
    message << label << ": worst_scaled_error=" << worst << " tolerance=" << tolerance
            << " at flat_index=" << worst_index << " host=" << host.data()[worst_index]
            << " device=" << staged.data()[worst_index];
    require(false, message.str());
  }
  return worst;
}

template <class T>
double peak(const Field<T>& field) {
  double value = 0.0;
  for (std::size_t i = 0; i < field.size(); ++i)
    value = std::max(value, std::abs(field.data()[i]));
  return value;
}

// Restates the solver's legacy two-thirds rule (src/time/StabilizedMath.h) for
// the DIAGNOSTIC REPORT only; the gate never uses it as a threshold.
bool two_thirds_rejected(int index, int n) {
  const int mode = index < n / 2 + n % 2 ? index : index - n;
  return mode < -(n / 3) || mode > n / 3;
}

// The Nhat gate, derived from MEASURED inputs.
//
//   Nhat_a = P_a . FFT(n_a) + sum_c i k_c FFT(J_c)      (the D3 flux terms)
//
// Host and device are shown the same state and evaluate the same pointwise
// model, so their real-space inputs -- the density n_a and the flux components
// J_c -- agree only to roundoff. Those differences are MEASURED below, and the
// transform is LINEAR, so the spectral difference they must produce is exactly
// the direct DFT of the measured delta; subtracting it is linearity, not a
// claimed theorem. What remains is each implementation's own transform
// rounding, allowed for by an OPERATIONAL error envelope from the butterfly's
// operation count -- not a claim about any vendor library:
//
//   * every intermediate of a Cooley-Tukey butterfly is a partial DFT sum,
//     hence bounded in modulus by ||x||_1;
//   * one rounded twiddle multiply and one rounded add per level, over
//     O(log2(cells)) levels, is O(eps log2(cells) ||x||_1) per coefficient
//     (unit roundoff eps/2);
//   * TWO independent transforms compare, and a mixed-radix or padded
//     (Bluestein) transform changes the level count only by a constant.
//
// The constant below is that envelope rounded up over the derived constant of
// order one (8x), and `pair_l1` sums BOTH sides' transformed-input norms, so
// the comparison is against twice a single transform's scale. It is a FLOOR
// added to the strict relative bound, never a replacement: the strict bound
// still runs on every mode and catches any error proportional to the symbol.
//
// Teeth are preserved. A masking-policy disagreement is NOT a linear function
// of the measured input delta (one side drops modes the other keeps), so it
// survives the subtraction and lands in the rejected band; a wrong symbol, a
// chain-rule error or a stale buffer likewise stays in the residual.
constexpr double kFftRounding = 8.0;

// FFT order of a stored index (src/core/SpectralGrid.cxx fft_wavenumbers).
int fft_mode(int index, int n) { return index < (n + 1) / 2 ? index : index - n; }

// The unnormalised forward DFT coefficient at one STORED spectral index, with
// the FFTW sign convention exp(-2*pi*I*m*n/N). Only measured DELTAS (~eps) are
// transformed this way, so the direct sum's own rounding is negligible.
Complex direct_dft(const Field<double>& f, int i, int j, int k, const Shape& shape) {
  const auto [nx, ny, nz] = shape;
  const double ax = 2.0 * std::numbers::pi * fft_mode(i, nx) / nx;
  const double ay = 2.0 * std::numbers::pi * fft_mode(j, ny) / ny;
  const double az = 2.0 * std::numbers::pi * fft_mode(k, nz) / nz;
  Complex sum{};
  for (int kk = 0; kk < nz; ++kk)
    for (int jj = 0; jj < ny; ++jj)
      for (int ii = 0; ii < nx; ++ii) {
        const double phase = ax * ii + ay * jj + az * kk;
        sum += f.host(ii, jj, kk) * Complex(std::cos(phase), -std::sin(phase));
      }
  return sum;
}

// `delta` = device - host. Returns ||host||_1 + ||device||_1 -- the scale of
// the pair of transforms this input feeds (see kFftRounding) -- and stores
// ||delta||_1 in `delta_l1`: the L1 norm of the UNNORMALISED DFT input
// difference itself, which bounds every coefficient of its transform.
double measured_delta(const Field<double>& host, const Field<double>& device,
                      Field<double>& delta, double& delta_l1) {
  Field<double> staged("delta-readback", delta.extent(0), delta.extent(1),
                       delta.extent(2));
  staged.copy_from(device);
  double l1 = 0.0;
  delta_l1 = 0.0;
  for (std::size_t q = 0; q < delta.size(); ++q) {
    delta.data()[q] = staged.data()[q] - host.data()[q];
    l1 += std::abs(host.data()[q]) + std::abs(staged.data()[q]);
    delta_l1 += std::abs(delta.data()[q]);
  }
  return l1;
}

// A spectrum comparison that EXPLAINS a failure rather than only naming the
// quantity: the FFT kind, the field, the worst spectral index, both complex
// values (Host = expected, device = actual), the measured input propagation,
// the rounding floor it was granted, and the error split across the two-thirds
// cutoff (the masking-policy discriminator).
struct SpectrumDiff {
  double scaled{};
  double margin{};
  double predicted{};
  double residual{};
  double allowance{};
  double rounding{};
  double pair_l1{};
  double input_l1{};
  int i{}, j{}, k{};
  Complex host{}, device{};
  double host_peak{}, device_peak{};
  double kept_abs{}, rejected_abs{};
  int kept_count{}, rejected_count{};

  std::string render(std::string_view label, FftKind fft, int field,
                     const Shape& shape) const;
};

std::string SpectrumDiff::render(std::string_view label, FftKind fft, int field,
                                 const Shape& shape) const {
  std::ostringstream out;
  out.precision(17);
  out << label << ": fft=" << (fft == FftKind::R2C ? "r2c" : "c2c")
      << " field=" << field << " grid=" << shape[0] << "x" << shape[1] << "x"
      << shape[2] << " worst_mode=(" << i << ',' << j << ',' << k << ')'
      << " host=(" << host.real() << ',' << host.imag() << ')'
      << " device=(" << device.real() << ',' << device.imag() << ')'
      << " max_scaled_error=" << scaled << " |predicted|=" << predicted
      << " residual=" << residual << " allowance=" << allowance
      << " fraction_of_allowance=" << margin
      << " rounding_floor=" << rounding << " input_l1_pair=" << pair_l1
      << " input_delta_l1=" << input_l1
      << " peak host/device=" << host_peak << '/' << device_peak
      << " | kept: max_abs=" << kept_abs << " modes_over=" << kept_count
      << " | rejected: max_abs=" << rejected_abs
      << " modes_over=" << rejected_count;
  return out.str();
}

// The serial gate holds the whole box, so a local spectral index IS the global
// mode. `density_delta` and `flux_deltas` are the MEASURED device - host input
// differences; `density_l1`/`flux_l1` carry their PAIR norms (the scale of the
// two transforms each input feeds) and `density_delta_l1`/`flux_delta_l1` the
// L1 norm of the difference itself, aligned with the flux components (axis
// 0, 1, ...). `symbol` is the diagonal P_a each side applies to the density
// spectrum.
SpectrumDiff spectrum_diff(const Field<Complex>& host_spectrum,
                           const Field<Complex>& device_spectrum,
                           const Field<Complex>& symbol,
                           const Field<double>& density_delta, double density_l1,
                           double density_delta_l1,
                           const std::vector<Field<double>>& flux_deltas,
                           const std::vector<double>& flux_l1,
                           const std::vector<double>& flux_delta_l1,
                           const Shape& shape, const std::array<double, 3>& length,
                           FftKind fft) {
  require(host_spectrum.shape3() == device_spectrum.shape3(),
          "unexpected spectrum shape");
  const auto [sx, sy, sz] = host_spectrum.shape3();
  const auto [nx, ny, nz] = shape;
  require(sy == ny && sz == nz, "spectrum shape disagrees with the gate shape");
  require(sx == (fft == FftKind::R2C ? nx / 2 + 1 : nx),
          "spectral width disagrees with the transform kind");
  require(flux_deltas.size() == flux_l1.size(), "flux delta list is inconsistent");
  require(flux_delta_l1.size() == flux_deltas.size(),
          "flux delta norm list is inconsistent");
  Field<Complex> staged("readback", sx, sy, sz);
  staged.copy_from(device_spectrum);
  double pair_l1 = density_l1;
  for (double value : flux_l1) pair_l1 += value;
  double input_l1 = density_delta_l1;
  for (double value : flux_delta_l1) input_l1 += value;
  const double cells = static_cast<double>(nx) * ny * nz;
  const double rounding = kFftRounding * std::numeric_limits<double>::epsilon() *
                          std::log2(cells) * pair_l1;
  SpectrumDiff diff;
  diff.rounding = rounding;
  diff.pair_l1 = pair_l1;
  diff.input_l1 = input_l1;
  for (int k = 0; k < sz; ++k)
    for (int j = 0; j < sy; ++j)
      for (int i = 0; i < sx; ++i) {
        const Complex h = host_spectrum.host(i, j, k);
        const Complex d = staged.host(i, j, k);
        // The exact image of the measured input differences, added with the
        // same symbols the solver applies (P_a . FFT(n_a) + sum i k_c FFT(J_c)).
        Complex anticipated =
            symbol.host(i, j, k) * direct_dft(density_delta, i, j, k, shape);
        for (std::size_t c = 0; c < flux_deltas.size(); ++c) {
          const int index = c == 0 ? i : (c == 1 ? j : k);
          const double kc =
              2.0 * std::numbers::pi * fft_mode(index, shape[c]) / length[c];
          anticipated += Complex(0.0, kc) * direct_dft(flux_deltas[c], i, j, k, shape);
        }
        const Complex difference = d - h;
        const double error = std::abs(difference);
        const double residual = std::abs(difference - anticipated);
        const double scaled = error / std::max(1.0, std::abs(h));
        const double allowance =
            kTolerance * std::max(1.0, std::abs(h)) + rounding;
        const double margin = residual / allowance;
        diff.host_peak = std::max(diff.host_peak, std::abs(h));
        diff.device_peak = std::max(diff.device_peak, std::abs(d));
        const bool rejected = two_thirds_rejected(i, shape[0]) ||
                              two_thirds_rejected(j, shape[1]) ||
                              two_thirds_rejected(k, shape[2]);
        if (rejected) {
          diff.rejected_abs = std::max(diff.rejected_abs, error);
          diff.rejected_count += static_cast<int>(margin >= 1.0);
        } else {
          diff.kept_abs = std::max(diff.kept_abs, error);
          diff.kept_count += static_cast<int>(margin >= 1.0);
        }
        diff.scaled = std::max(diff.scaled, scaled);
        if (margin > diff.margin) {
          diff.margin = margin;
          diff.i = i;
          diff.j = j;
          diff.k = k;
          diff.host = h;
          diff.device = d;
          diff.predicted = std::abs(anticipated);
          diff.residual = residual;
          diff.allowance = allowance;
        }
      }
  return diff;
}

template <class Fn>
void no_bulk_transfers(Fn action) {
  const auto before = field_transfers();
  action();
  const auto after = field_transfers();
  require(before.host_to_device_bytes == after.host_to_device_bytes &&
          before.device_to_host_bytes == after.device_to_host_bytes,
          "resident CUDA step or diagnostic staged a whole field");
}

struct Mode {
  int axis;
  int harmonic;
  double amplitude;

  double at(const Shape& shape, const Shape& point) const {
    return amplitude * std::cos(2.0 * std::numbers::pi * harmonic *
                                point[axis] / shape[axis]);
  }
};

std::vector<Mode> modes(const Shape& shape) {
  std::vector<Mode> result;
  for (int axis = 0; axis < 3; ++axis) {
    const auto n = shape[axis];
    if (n == 1) continue;
    result.push_back({axis, 1, 0.09});
    result.push_back({axis, n / 3, 0.12});
    result.push_back({axis, n / 3 + 1, 0.13});
    if (n % 2 == 0 && n / 2 != n / 3 + 1) result.push_back({axis, n / 2, 0.04});
  }
  return result;
}

double scaled_error(double a, double b) { return std::abs(a-b) / std::max(1.0, std::abs(b)); }

// A NON-DIMENSIONAL three-phase fixture: the bubble plus two grains, a
// symmetric interaction table with UNEQUAL off-diagonals, and transport
// parameters that differ from every default, so a companion that hardcodes
// Kim's SI set cannot pass. `production` is the gas rate; the vacancy rate is
// half of it, so a zero leg pins conservation and an active leg pins feeding.
FissionGasParams fission_gas_fixture(double production) {
  FissionGasParams p;
  p.phases = 3;
  p.interaction = {0.0, 0.6, 1.1,
                   0.6, 0.0, 2.4,
                   1.1, 2.4, 0.0};
  p.barrier_coeff = 1.9;
  p.kappa = 0.35;
  p.mobility = 0.08;
  p.atomic_volume = 0.5;
  p.gas = FissionGasSpecies{1.3, 4.1, 0.02, 0.47};
  p.vacancy = FissionGasSpecies{1.7, 3.6, 0.01, 0.53};
  p.diffusivity_gas = 0.21;
  p.diffusivity_vacancy = 0.34;
  p.reference_diffusivity_gas = 0.19;
  p.reference_diffusivity_vacancy = 0.29;
  p.production_gas = production;
  p.production_vacancy = 0.5 * production;
  p.stabilization = 0.15;
  return p;
}

void check_step(const Shape& shape, FftKind fft, std::string_view name, bool zero_s,
                bool filter, Errors& worst, double production = 0.0) {
  const auto [nx, ny, nz] = shape;
  const std::array lengths{8.5, 7.4, 5.3};
  // Deliberately bogus incoming slab origins: the actual serial FFT box wins.
  const SpectralGrid grid(nx, ny, nz, lengths[0], lengths[1], lengths[2], 2, 1, 1);
  const bool thermal = name == "thermal";
  const bool fission = name == "fission_gas";
  std::unique_ptr<Model> model;
  if (thermal) {
    model = std::make_unique<ThermalPhaseField>(ThermalPhaseFieldParams{
        .alpha_alpha = 1.6, .alpha_beta = 0.35, .latent = 0.52, .melting = 1.3,
        .cp = 1.75, .W = 0.91, .kappa = 0.26, .L_phi = 0.73, .stabilization = 0.3});
  } else if (fission) {
    model = std::make_unique<FissionGas>(fission_gas_fixture(production));
  } else {
    model = make_any_model(std::string(name));
  }
  Probe host(grid, *model, kDt, nullptr, fft);
  Probe device(grid, *model, kDt, nullptr, fft, ExecutionKind::Cuda);
  require(host.execution() == ExecutionKind::Host && device.execution() == ExecutionKind::Cuda,
          "execution selection was not explicit");
  require(device.local_x0() == 0 && device.local_y0() == 0 && device.local_z0() == 0,
          "CUDA used unresolved grid origins");
  require(device.transformed(0).extent(0) == (fft == FftKind::R2C ? nx / 2 + 1 : nx),
          "wrong CUDA spectral width");
  host.set_dealiasing(filter);
  device.set_dealiasing(filter);
  host.set_time(kStageTime);
  device.set_time(kStageTime);
  if (zero_s) {
    host.zero_stabilization();
    device.zero_stabilization();
  }

  const auto waves = modes(shape);
  const auto initial = device.state_diagnostics(0);
  require(initial.finite && initial.mass == 0, "CUDA state did not initialize to zero");
  const auto dV = grid.dx * grid.dy * grid.dz;
  const auto volume = lengths[0] * lengths[1] * lengths[2];
  double analytical_energy = 0.0;
  for (int a = 0; a < model->n_fields(); ++a) {
    require(device.field(a).residency() == FieldResidency::Cuda, "state did not reside on CUDA");
    for (int k = 0; k < nz; ++k)
      for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) {
          double value = fission ? 0.34 + 0.08*a : 0.27 - 0.06*a;
          for (const auto& wave : waves)
            value += (fission ? 0.25 : 1.0) * wave.at(shape, {i,j,k}) / (a+1);
          // A distinct phase/coordinate dependence pins multiphase field packing.
          if (a) value += 0.013*a*std::sin(2*std::numbers::pi*(i+2*j)/nx);
          host.field(a).host(i, j, k) = value;
          if (name == "spinodal_ch") {
            const auto well = value*value - 1;
            analytical_energy += dV * well*well/4;
          }
        }
    device.field(a).copy_from(host.field(a));
  }
  double energy = 0.0;
  no_bulk_transfers([&] { energy = device.lyapunov(); });
  if (name == "spinodal_ch") {
    for (const auto& wave : waves) {
      const auto w = 2*std::numbers::pi*wave.harmonic / lengths[wave.axis];
      const auto avg = wave.harmonic * 2 == shape[wave.axis] ? 1.0 : 0.5;
      analytical_energy += volume*0.125*0.5*w*w*wave.amplitude*wave.amplitude*avg;
    }
    require(scaled_error(energy, analytical_energy) < kTolerance, "analytical Helmholtz/Hermitian weights");
  }
  worst.energy = std::max(worst.energy, scaled_error(energy, host.lyapunov()));
  require(worst.energy < kTolerance, "initial Host/CUDA energy mismatch");

  host.prepare(kStageTime);
  no_bulk_transfers([&] { device.prepare(kStageTime); });
  if (host.flux_count() != 0) {
    for (int a = 0; a < model->n_fields(); ++a)
      for (int c = 0; c < (nz == 1 ? 2 : 3); ++c)
        worst.grad = std::max(worst.grad, compare(host.gradient(a, c), device.gradient(a, c), "gradient"));
    for (std::size_t b = 0; b < host.flux_count(); ++b) {
      worst.flux = std::max(worst.flux, compare(host.flux(static_cast<int>(b)),
                                                 device.flux(static_cast<int>(b)), "flux"));
    }
  }
  // The complete explicit term includes the transformed reference density.
  // Its constant mode is zero up to roundoff, unlike the divergence alone.
  if (name == "gp_varmob") {
    for (int a = 0; a < model->n_fields(); ++a) {
      // Only the fields that opt into the flux hook: an Allen-Cahn force has a
      // nonzero mean by design, so its zero mode is not required to vanish.
      if (!model->has_flux(a)) continue;
      const auto& hat = device.explicit_term(a);
      Field<std::complex<double>> readback("nhat0", hat.extent(0), hat.extent(1), hat.extent(2));
      readback.copy_from(hat);
      // Forward FFT is unnormalized (heffte::scale::none); divide by cells to check the mean rate.
      const double cells = static_cast<double>(nx) * ny * nz;
      const double magnitude = std::abs(readback.host(0, 0, 0)) / cells;
      require(magnitude < 1e-15, "composition Nhat zero mode");
      worst.zero_mode = std::max(worst.zero_mode, magnitude);
    }
  }
  for (int a = 0; a < model->n_fields(); ++a) {
    compare(host.linear(a), device.linear(a), "linear symbol");
    compare(host.nonlinear(a), device.nonlinear(a), "nonlinear symbol");
    worst.uhat = std::max(worst.uhat, compare(host.transformed(a), device.transformed(a), "uhat"));
    worst.band = std::max(worst.band, compare(host.band(a), device.band(a), "band-limited state"));
    worst.density = std::max(worst.density, compare(host.density(a), device.density(a), "density"));
    worst.nhat = std::max(worst.nhat, compare(host.explicit_term(a), device.explicit_term(a), "Nhat"));
    if (model->has_source()) {
      worst.source = std::max(worst.source, compare(host.source(a), device.source(a), "MMS source"));
    }
  }

  // Independent spectral filter anchor, NOT the Host mask implementation. A
  // deliberately strict cutoff removes exact 1/3 modes and must disagree.
  if (name == "spinodal_ch" && filter) {
    Field<double> readback("filtered", nx, ny, nz);
    readback.copy_from(device.band(0));
    double negative_gap = 0.0;
    for (int k = 0; k < nz; ++k)
      for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) {
          double expected = 0.27, wrong = 0.27;
          for (const auto& wave : waves) {
            const auto value = wave.at(shape, {i,j,k});
            if (3*wave.harmonic <= shape[wave.axis]) expected += value;
            if (3*wave.harmonic < shape[wave.axis]) wrong += value;
          }
          const auto actual = readback.host(i,j,k);
          require(std::abs(actual - expected) < kTolerance, "independent filtered-state anchor");
          negative_gap = std::max(negative_gap, std::abs(actual - wrong));
        }
    require(negative_gap >= kNegativeControlFloor, "strict filter negative control lacks teeth");
  }

  const auto allocations = Field<double>::total_allocations();
  host.step();
  no_bulk_transfers([&] { device.step(); });
  require(Field<double>::total_allocations() == allocations, "warm step allocated a Field");
  require(device.time() == host.time() && device.time() == kStageTime + kDt,
          "CUDA step clock differs");
  for (int a = 0; a < model->n_fields(); ++a) {
    worst.output = std::max(worst.output, compare(host.field(a), device.field(a), "state after one step"));
    StateDiagnostics diag;
    no_bulk_transfers([&] { diag = device.state_diagnostics(a); });
    const auto ref = host.state_diagnostics(a);
    require(diag.finite && ref.finite, "nonfinite state after finite step");
    worst.mass = std::max(worst.mass, scaled_error(diag.mass, ref.mass));
    require(worst.mass < kTolerance, "mass reduction differs");
    if (name == "spinodal_ch")
      require(scaled_error(diag.mass, 0.27*volume) < kTolerance, "CH mass moved");
  }
  no_bulk_transfers([&] { energy = device.lyapunov(); });
  worst.energy = std::max(worst.energy, scaled_error(energy, host.lyapunov()));
  require(worst.energy < kTolerance, "updated Host/CUDA energy mismatch");

  if (fission) {
    const int conserved = model->n_nonconserved();
    std::vector<double> initial_mass;
    for (int a = conserved; a < model->n_fields(); ++a)
      initial_mass.push_back(device.state_diagnostics(a).mass);
    double trajectory_mass = 0.0;
    for (int step = 1; step < 6; ++step) {
      host.step();
      no_bulk_transfers([&] { device.step(); });
      for (int a = 0; a < model->n_fields(); ++a) {
        worst.output = std::max(worst.output, compare(host.field(a), device.field(a),
                                                      "fission-gas trajectory"));
        StateDiagnostics diag;
        no_bulk_transfers([&] { diag = device.state_diagnostics(a); });
        const auto ref = host.state_diagnostics(a);
        require(diag.finite && ref.finite, "nonfinite fission-gas trajectory");
        trajectory_mass = std::max(trajectory_mass, scaled_error(diag.mass, ref.mass));
      }
    }
    require(trajectory_mass < kTolerance, "fission-gas trajectory mass reduction differs");
    worst.mass = std::max(worst.mass, trajectory_mass);
    for (int a = conserved; a < model->n_fields(); ++a) {
      const auto before = initial_mass[static_cast<std::size_t>(a - conserved)];
      const auto after = device.state_diagnostics(a).mass;
      if (production == 0.0) {
        // The inventories are conserved and this fixture produces nothing: any
        // drift is a k = 0 leak in the flux divergence or the reference split.
        require(std::abs(after - before) < kTolerance * std::max(1.0, std::abs(before)),
                "fission-gas inventory moved with production off");
      } else {
        // Active production must FEED the inventories (the matrix weight
        // 1 - h is strictly positive on this state).
        require(after - before > 1e-3, "fission-gas production did not feed the inventory");
      }
    }
    if (production != 0.0) {
      // The declared vacancy rate is half the gas rate, so the increments must
      // carry the same ratio: a companion that dropped one species' feed fails.
      const auto gas = device.state_diagnostics(conserved).mass - initial_mass[0];
      const auto vacancy =
          device.state_diagnostics(conserved + 1).mass - initial_mass[1];
      require(std::abs(vacancy - 0.5 * gas) < 1e-9 * std::max(1.0, std::abs(gas)),
              "fission-gas production ratio");
    }
    // Every derived field the companion exposes, compared against the Host
    // model on the SAME evolved state; each is written on the device, with no
    // whole-field staging.
    const auto hooks = detail::cuda_handwritten(*model);
    require(hooks.has_value(), "missing fission-gas companion");
    ConstFields inputs, host_inputs;
    for (int a = 0; a < model->n_fields(); ++a) {
      inputs.emplace_back(std::cref(device.field(a)));
      host_inputs.emplace_back(std::cref(host.field(a)));
    }
    Field<double> recovered("fission-derived-device", nx, ny, nz, FieldResidency::Cuda);
    Field<double> reference("fission-derived-host", nx, ny, nz);
    for (const auto* label : {"mu_g", "mu_v", "chi_g", "chi_v", "h", "rho_g", "rho_v"}) {
      require(model->derived_field(label, host_inputs, reference),
              "missing Host fission-gas field");
      no_bulk_transfers([&] {
        require(hooks->derived_field(label, inputs, recovered),
                "missing CUDA fission-gas field");
      });
      worst.fission_derived =
          std::max(worst.fission_derived, compare(reference, recovered, label));
    }
  }

  if (thermal) {
    const double initial_enthalpy = 0.21 * volume;
    for (int step = 1; step < 6; ++step) {
      host.step();
      no_bulk_transfers([&] { device.step(); });
    }
    for (int a = 0; a < model->n_fields(); ++a)
      worst.output = std::max(worst.output, compare(host.field(a), device.field(a),
                                                   "thermal trajectory"));
    StateDiagnostics enthalpy;
    no_bulk_transfers([&] { enthalpy = device.state_diagnostics(1); });
    const double drift = scaled_error(enthalpy.mass, initial_enthalpy);
    require(enthalpy.finite && drift < kTolerance, "thermal enthalpy changed");
    worst.thermal_enthalpy = std::max(worst.thermal_enthalpy, drift);

    const auto hooks = detail::cuda_handwritten(*model);
    require(hooks.has_value(), "missing thermal derived hooks");
    const ConstFields inputs{std::cref(device.field(0)), std::cref(device.field(1))};
    const ConstFields host_inputs{std::cref(host.field(0)), std::cref(host.field(1))};
    Field<double> recovered("thermal-derived-device", nx, ny, nz, FieldResidency::Cuda);
    Field<double> reference("thermal-derived-host", nx, ny, nz);
    for (const auto* label : {"T", "alpha"}) {
      require(model->derived_field(label, host_inputs, reference), "missing Host thermal field");
      no_bulk_transfers([&] {
        require(hooks->derived_field(label, inputs, recovered), "missing CUDA thermal field");
      });
      worst.thermal_derived = std::max(worst.thermal_derived, compare(reference, recovered, label));
    }
  }
}

// The periodic PoreMigration companion in a NON-DIMENSIONAL fixture
// (PoreMigration::nondim_parameters), in frozen (mode 0), transient (mode 1),
// 2D affine (mode 2), and 2D potential-primary (mode 3) modes. The frozen and
// potential-primary legs use an initially hostile overshoot of both phase
// bounds (range [-0.5, 1.5]) so the clamped constitutional law and the q clamp
// are live; the transient leg uses the stable profile so the conduction
// trajectory does not run away. In frozen and potential-primary modes, T
// carries no dynamics: its linear symbol and explicit term vanish and the
// evolved T stays at its initial profile to roundoff.
void check_pore(FftKind fft, int mode, int nz, Errors& worst) {
  constexpr int nx = 16;
  constexpr int ny = 12;
  constexpr double length = 2 * std::numbers::pi;
  constexpr double kFrozenTolerance = 1e-13;
  const bool transient = mode == 1 || mode == 2;
  const bool affine = mode == 2;
  const bool potential = mode == 3;
  const int dim = nz == 1 ? 2 : 3;
  auto params = PoreMigration::nondim_parameters();
  params.stabilization = 0.25;
  params.mobility = 0.05;
  params.evolve_temperature = transient;
  if (affine) params.imposed_gradient = 0.05;
  if (potential) params.evolve_potential = true;
  PoreMigration model(params);
  if (affine) {
    PoreGeometryLayout layout;
    layout.origin_y = 0.0;
    layout.dy = length / ny;
    layout.ly = length;
    layout.local_y0 = 0;
    layout.ny = ny;
    model.set_geometry(layout);
  }
  require(model.n_fields() == 3 &&
              model.n_nonconserved() == (potential ? 3 : 2) &&
              model.n_conserved() == (potential ? 0 : 1) &&
              model.conserves_mass(2) == !potential,
          "unexpected PoreMigration layout");
  // Deliberately bogus incoming slab origins: the actual serial FFT box wins.
  const SpectralGrid grid(nx, ny, nz, length, length, length, 2, 1, 1);
  Probe host(grid, model, kDt, nullptr, fft);
  Probe device(grid, model, kDt, nullptr, fft, ExecutionKind::Cuda);
  require(host.execution() == ExecutionKind::Host && device.execution() == ExecutionKind::Cuda,
          "execution selection was not explicit");
  require(device.transformed(0).extent(0) == (fft == FftKind::R2C ? nx / 2 + 1 : nx),
          "wrong CUDA spectral width");
  host.set_dealiasing(false);
  device.set_dealiasing(false);
  host.set_time(kStageTime);
  device.set_time(kStageTime);

  Field<double> phi("pore_phi", nx, ny, nz), temperature("pore_T", nx, ny, nz);
  Field<double> rho("pore_rho", nx, ny, nz);
  int above = 0, below = 0;
  for (int k = 0; k < nz; ++k)
    for (int j = 0; j < ny; ++j)
    for (int i = 0; i < nx; ++i) {
      const double x = length * i / nx;
      const double y = length * j / ny;
      const double z = length * k / nz;
      // Overshoot of both phase bounds by design in the frozen leg (range
      // [-0.5, 1.5]); the transient leg uses the stable profile so the
      // conduction trajectory does not run away.
      const double value = (transient ? 0.5 + 0.08 * std::cos(x) + 0.05 * std::sin(y)
                                      : 0.5 + 0.62 * std::cos(x) + 0.38 * std::sin(y)) +
                           0.04 * std::sin(z);
      const double temp = (transient ? 0.8 + 0.06 * std::cos(y) + 0.03 * std::sin(x)
                                     : 0.8 + 0.12 * std::cos(y) + 0.05 * std::sin(x)) +
                          0.025 * std::sin(z + z);
      require(temp > 0.0, "pore fixture temperature is not positive");
      phi.host(i, j, k) = value;
      temperature.host(i, j, k) = temp;
      // Positive everywhere and off equilibrium everywhere, while small enough
      // that the Allen-Cahn reaction stays a smooth O(1) rate.
      const double modulation = std::cos(2.0 * x) * std::sin(y + z);
      rho.host(i, j, k) = potential
          ? model.psi_eq(temp) + 0.05 * modulation
          : model.rho_eq(value, temp) * (1.0 + 0.05 * modulation);
      above += value >= 1.0;
      below += value <= 0.0;
    }
  if (!transient)
    require(above > 0 && below > 0, "pore fixture does not overshoot both phase bounds");
  host.field(0).copy_from(phi);
  host.field(1).copy_from(temperature);
  host.field(2).copy_from(rho);
  for (int a = 0; a < model.n_fields(); ++a) {
    require(device.field(a).residency() == FieldResidency::Cuda, "state did not reside on CUDA");
    device.field(a).copy_from(host.field(a));
  }

  const auto hooks = detail::cuda_handwritten(model);
  require(hooks.has_value(), "missing frozen PoreMigration companion");
  ConstFields inputs, host_inputs;
  for (int a = 0; a < model.n_fields(); ++a) {
    inputs.emplace_back(std::cref(device.field(a)));
    host_inputs.emplace_back(std::cref(host.field(a)));
  }
  Field<double> recovered("pore-derived-device", nx, ny, nz, FieldResidency::Cuda);
  Field<double> reference("pore-derived-host", nx, ny, nz);
  Field<double> derived_T("pore-T-device", nx, ny, nz);
  Field<double> derived_rho_eq("pore-rho_eq-device", nx, ny, nz);
  Field<double> derived_mobility("pore-M_psi-device", nx, ny, nz);
  auto compare_derived = [&] {
    for (const auto* label : {"psi", "mu", "T", "rho_eq", "chi", "M_psi", "rho"}) {
      require(model.derived_field(label, host_inputs, reference),
              "missing Host PoreMigration field");
      no_bulk_transfers([&] {
        require(hooks->derived_field(label, inputs, recovered),
                "missing CUDA PoreMigration field");
      });
      worst.pore_derived =
          std::max(worst.pore_derived, compare(reference, recovered, label));
      const std::string_view name(label);
      if (name == "T") derived_T.copy_from(recovered);
      if (name == "rho_eq") derived_rho_eq.copy_from(recovered);
      if (name == "M_psi") derived_mobility.copy_from(recovered);
    }
  };
  compare_derived();

  // "Theta" exists only in the affine mode: answered there (and checked
  // against the Host's own derived Theta below), refused in the free modes.
  {
    Field<double> theta_dev("pore-theta-device", nx, ny, nz, FieldResidency::Cuda);
    Field<double> theta_host("pore-theta-host", nx, ny, nz);
    bool device_has = false;
    if (affine)
      no_bulk_transfers([&] { device_has = hooks->derived_field("Theta", inputs, theta_dev); });
    else
      device_has = hooks->derived_field("Theta", inputs, theta_dev);
    const bool host_has = model.derived_field("Theta", host_inputs, theta_host);
    require(device_has == affine && host_has == affine, "Theta availability differs");
    if (affine) {
      worst.pore_derived = std::max(worst.pore_derived,
                                    compare(theta_host, theta_dev, "Theta"));
      const auto staged = theta_dev.read_host();
      // Closed-form anchor: Theta = T - G (y - Ly/2) at the global row.
      double anchor = 0.0;
      for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) {
          const double y = length * j / ny;
          const double expect = temperature.host(i, j, 0) - 0.05 * (y - 0.5 * length);
          anchor = std::max(anchor, std::abs(staged.values()[j * nx + i] - expect));
        }
      require(anchor < kTolerance, "affine Theta closed-form anchor");
      worst.pore_clamp = std::max(worst.pore_clamp, anchor);
    }
  }

  // The constitutional clamp, anchored on closed forms rather than on the Host
  // companion: at phi >= 1 the solid fraction pins to one, so rho_eq is
  // rhos_tilde and M_psi vanishes (1 - clamp(q,0,1) = 0); at phi <= 0 the
  // vapor branch pins, so rho_eq is rho_vap_eq(T) and M_psi its gas value.
  // Frozen leg only: it needs the overshoot fixture.
  if (!transient) {
    double clamp_gap = 0.0;
    for (std::size_t i = 0; i < phi.size(); ++i) {
      const double value = phi.data()[i];
      const double temp = temperature.data()[i];
      const double rho_eq = derived_rho_eq.data()[i];
      const double mobility = derived_mobility.data()[i];
      if (value >= 1.0) {
        clamp_gap = std::max(clamp_gap, std::abs(rho_eq - params.rhos_tilde));
        clamp_gap = std::max(clamp_gap, std::abs(mobility));
      } else if (value <= 0.0) {
        const double vapor = model.rho_vap_eq(temp);
        clamp_gap = std::max(clamp_gap, scaled_error(rho_eq, vapor));
        clamp_gap = std::max(clamp_gap, scaled_error(
            mobility, params.xi * params.diffusivity_vapor * vapor / params.gas_constant));
      }
    }
    require(clamp_gap < kTolerance, "clamped constitutional law outside [0, 1]");
    worst.pore_clamp = std::max(worst.pore_clamp, clamp_gap);
  }

  host.prepare(kStageTime);
  no_bulk_transfers([&] { device.prepare(kStageTime); });
  require(host.flux_count() == static_cast<std::size_t>(model.n_fields() * dim),
          "PoreMigration flux layout");
  for (int a = 0; a < model.n_fields(); ++a)
    for (int c = 0; c < dim; ++c)
      worst.grad = std::max(worst.grad,
                            compare(host.gradient(a, c), device.gradient(a, c), "pore gradient"));
  for (std::size_t b = 0; b < host.flux_count(); ++b)
    worst.flux = std::max(worst.flux, compare(host.flux(static_cast<int>(b)),
                                              device.flux(static_cast<int>(b)), "pore flux"));
  for (int a = 0; a < model.n_fields(); ++a) {
    compare(host.linear(a), device.linear(a), "pore linear symbol");
    compare(host.nonlinear(a), device.nonlinear(a), "pore nonlinear symbol");
    worst.uhat = std::max(worst.uhat, compare(host.transformed(a), device.transformed(a), "uhat"));
    worst.band = std::max(worst.band, compare(host.band(a), device.band(a), "band-limited state"));
    worst.density = std::max(worst.density, compare(host.density(a), device.density(a), "density"));
  }
  // Nhat is the only compared quantity assembled from BOTH an FFT of a
  // model-owned density and, for the conserved field, a flux divergence. The
  // gate runs at BOTH masking settings: the device filter and the Host's
  // apply_dealias() must agree with each other whether the mask is on or off,
  // so an unconditional device mask passes the "on" leg and fails the "off"
  // one. Each leg measures the real-space input differences (density and, for
  // a flux-carrying field, every flux component), subtracts their exact linear
  // image, and gates the residual against the strict relative bound plus the
  // transform-rounding envelope (see spectrum_diff above). The failure report
  // also splits the residual across the two-thirds cutoff, where a
  // masking-policy disagreement lives.
  const Shape shape{nx, ny, nz};
  const std::array<double, 3> length_xyz{length, length, length};
  auto check_nhat = [&](bool filtering) {
    host.set_dealiasing(filtering);
    device.set_dealiasing(filtering);
    host.prepare(kStageTime);
    no_bulk_transfers([&] { device.prepare(kStageTime); });
    std::string report;
    bool failed = false;
    double worst_margin = 0.0;
    for (int a = 0; a < model.n_fields(); ++a) {
      Field<double> density_delta("pore-density-delta", nx, ny, nz);
      double density_delta_l1 = 0.0;
      const double density_l1 = measured_delta(host.density(a), device.density(a),
                                               density_delta, density_delta_l1);
      std::vector<Field<double>> flux_deltas;
      std::vector<double> flux_l1;
      std::vector<double> flux_delta_l1;
      if (model.has_flux(a)) {
        for (int c = 0; c < dim; ++c) {
          flux_deltas.emplace_back("pore-flux-delta", nx, ny, nz);
          double component_l1 = 0.0;
          flux_l1.push_back(measured_delta(host.flux(a * dim + c),
                                           device.flux(a * dim + c),
                                           flux_deltas.back(), component_l1));
          flux_delta_l1.push_back(component_l1);
        }
      }
      const auto diff = spectrum_diff(host.explicit_term(a), device.explicit_term(a),
                                      host.nonlinear(a), density_delta, density_l1,
                                      density_delta_l1, flux_deltas, flux_l1,
                                      flux_delta_l1, shape, length_xyz, fft);
      std::cout << diff.render("Nhat", fft, a, shape) << '\n';
      worst_margin = std::max(worst_margin, diff.margin);
      const bool field_failed = !(diff.margin < 1.0);
      failed = failed || field_failed;
      report += std::string("filtering ") + (filtering ? "ON" : "OFF") + ": ";
      report += diff.render("Nhat", fft, a, shape);
      report += field_failed ? " FAIL\n" : " ok\n";
    }
    require(!failed, report);
    return worst_margin;
  };
  worst.pore_nhat_off = std::max(worst.pore_nhat_off, check_nhat(false));
  worst.pore_nhat_on = std::max(worst.pore_nhat_on, check_nhat(true));
  // Restore the unfiltered state the trajectory below runs in.
  host.set_dealiasing(false);
  device.set_dealiasing(false);
  host.prepare(kStageTime);
  no_bulk_transfers([&] { device.prepare(kStageTime); });
  // Teeth: the fixture's gradients and concentration flux are far from zero.
  Field<double> gradient_phi("pore_grad_phi", nx, ny, nz);
  Field<double> flux_rho("pore_flux_rho", nx, ny, nz);
  gradient_phi.copy_from(device.gradient(0, dim - 1));
  flux_rho.copy_from(device.flux(2 * dim + dim - 1));
  require(peak(gradient_phi) > 1e-2, "pore fixture has no phi gradient");
  require(peak(flux_rho) > 1e-4, "pore fixture has no concentration flux");

  // The temperature's dynamics are mode-shaped: frozen means L = N = 0
  // exactly; transient means the reference symbol is the nonzero -A_T k^2.
  {
    const Field<Complex>* spectra[] = {&device.linear(1), &device.explicit_term(1)};
    const char* labels[] = {"pore-L_T", "pore-Nhat_T"};
    for (int q = 0; q < 2; ++q) {
      const auto& spectrum = *spectra[q];
      Field<Complex> readback(labels[q], spectrum.extent(0), spectrum.extent(1),
                              spectrum.extent(2));
      readback.copy_from(spectrum);
      if (transient) {
        if (q == 0)
          require(peak(readback) > 1e-3, "transient temperature has no linear symbol");
      } else {
        require(peak(readback) < 1e-15, "frozen temperature is not inert");
      }
    }
  }

  constexpr int kSteps = 5;
  // A stable trajectory fixture, kept separate from the clamp/spectral fixture
  // above: that one overshoots both phase bounds, and its explicit rate with
  // dt = 0.017 is too large for a five-step comparison. This state stays near
  // the barrier top with a small off-equilibrium concentration modulation.
  for (int k = 0; k < nz; ++k)
    for (int j = 0; j < ny; ++j)
    for (int i = 0; i < nx; ++i) {
      const double x = length * i / nx;
      const double y = length * j / ny;
      const double z = length * k / nz;
      const double value = 0.5 + 0.08 * std::cos(x) + 0.05 * std::sin(y) + 0.04 * std::sin(z);
      const double temp = 0.8 + 0.06 * std::cos(y) + 0.03 * std::sin(x) + 0.025 * std::sin(z);
      phi.host(i, j, k) = value;
      temperature.host(i, j, k) = temp;
      const double modulation = std::cos(2.0 * x) * std::sin(y + z);
      rho.host(i, j, k) = potential
          ? model.psi_eq(temp) + 0.005 * modulation
          : model.rho_eq(value, temp) * (1.0 + 0.005 * modulation);
    }
  host.field(0).copy_from(phi);
  host.field(1).copy_from(temperature);
  host.field(2).copy_from(rho);
  for (int a = 0; a < model.n_fields(); ++a) device.field(a).copy_from(host.field(a));
  compare_derived();
  for (int step = 0; step < kSteps; ++step) {
    host.step();
    no_bulk_transfers([&] { device.step(); });
    for (int a = 0; a < model.n_fields(); ++a) {
      worst.output = std::max(worst.output,
                              compare(host.field(a), device.field(a), "pore trajectory",
                                      5e-11));
      StateDiagnostics diag;
      no_bulk_transfers([&] { diag = device.state_diagnostics(a); });
      const auto ref = host.state_diagnostics(a);
      require(diag.finite && ref.finite, "nonfinite PoreMigration trajectory");
      worst.mass = std::max(worst.mass, scaled_error(diag.mass, ref.mass));
      require(worst.mass < kTolerance, "PoreMigration trajectory mass differs");
    }
  }
  require(device.time() == host.time(), "PoreMigration CUDA clock differs");
  // The trajectory must have moved: a companion that quietly froze the state
  // would pass every comparison above.
  Field<double> phi_end("pore_phi_end", nx, ny, nz);
  phi_end.copy_from(device.field(0));
  double moved = 0.0;
  for (std::size_t i = 0; i < phi_end.size(); ++i)
    moved = std::max(moved, std::abs(phi_end.data()[i] - phi.data()[i]));
  require(moved > 1e-3, "pore fixture barely evolves");

  // Temperature bookkeeping per mode: frozen means the evolved field sits at
  // its initial profile to ROUNDOFF (a pure FFT round trip); transient means
  // it genuinely diffuses, so both executors must have MOVED it.
  Field<double> T_end("pore_T_end", nx, ny, nz);
  T_end.copy_from(device.field(1));
  double t_moved = 0.0;
  for (std::size_t i = 0; i < T_end.size(); ++i)
    t_moved = std::max(t_moved, std::abs(T_end.data()[i] - temperature.data()[i]));
  if (transient) {
    require(t_moved > 1e-6, "transient temperature did not evolve");
    worst.pore_temperature = std::max(
        worst.pore_temperature,
        compare(host.field(1), device.field(1), "transient CUDA temperature", kTolerance));
  } else {
    worst.pore_temperature =
        std::max(worst.pore_temperature,
                 compare(temperature, host.field(1), "frozen Host temperature", kFrozenTolerance));
    worst.pore_temperature =
        std::max(worst.pore_temperature,
                 compare(temperature, device.field(1), "frozen CUDA temperature", kFrozenTolerance));
  }

  compare_derived();
  double min_temperature = std::numeric_limits<double>::max();
  for (std::size_t i = 0; i < derived_T.size(); ++i) {
    require(std::isfinite(derived_T.data()[i]), "derived temperature is not finite");
    min_temperature = std::min(min_temperature, derived_T.data()[i]);
  }
  require(min_temperature > 0.0, "derived temperature is not positive");
  double mobility_floor = std::numeric_limits<double>::max();
  for (std::size_t i = 0; i < derived_mobility.size(); ++i) {
    require(std::isfinite(derived_mobility.data()[i]), "derived M_psi is not finite");
    mobility_floor = std::min(mobility_floor, derived_mobility.data()[i]);
  }
  require(mobility_floor >= 0.0 && peak(derived_mobility) > 1e-4,
          "derived M_psi lost its clamped positivity");
  const double host_bulk_gradient = host.lyapunov();
  double cuda_bulk_gradient = 0;
  no_bulk_transfers([&] { cuda_bulk_gradient = device.lyapunov(); });
  const double energy_error = scaled_error(cuda_bulk_gradient, host_bulk_gradient);
  require(energy_error < kTolerance, "PoreMigration bulk/gradient diagnostic differs");
  worst.energy = std::max(worst.energy, energy_error);
}

// A pure axis mode with k²=1 on [0,2π). The exact split RHS is
// (Dref-D) u_hat and the update divides by 1+dt Dref. Comparing both the stage
// and the complete evolving field distinguishes an incorrect split from a
// stale/frozen state. No Host kernel or FFT defines the oracle.
double diffusion_mode(const Model& model, int field, const std::vector<double>& means,
                      double diffusivity, double reference, FftKind fft, int nz) {
  constexpr int nx = 12, ny = 9;
  constexpr double length = 2 * std::numbers::pi;
  constexpr double initial_amplitude = 0.03;
  constexpr int steps = 5;
  const SpectralGrid grid(nx, ny, nz, length, length, length);
  Probe device(grid, model, kDt, nullptr, fft, ExecutionKind::Cuda);
  const auto mode = [nz](int j, int k) {
    return std::cos(length * (nz == 1 ? static_cast<double>(j) / ny
                                      : static_cast<double>(k) / nz));
  };
  Field<double> values("analytic diffusion", nx, ny, nz);
  auto fill_mode = [&](double mean, double amplitude) {
    for (int k = 0; k < nz; ++k)
      for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i)
          values.host(i, j, k) = mean + amplitude * mode(j, k);
  };
  for (int a = 0; a < model.n_fields(); ++a) {
    fill_mode(means.at(a), a == field ? initial_amplitude : 0.0);
    device.field(a).copy_from(values);
  }
  no_bulk_transfers([&] { device.prepare(0.0); });
  const auto& term = device.explicit_term(field);
  const auto [sx, sy, sz] = term.shape3();
  Field<Complex> stage("analytic nonlinear spectrum", sx, sy, sz);
  const double coeff = (reference - diffusivity) * (nx * ny * nz) * initial_amplitude / 2;
  require(std::abs(coeff) > 1e-3, "analytic diffusion fixture must exercise the split");
  stage.host(0, nz == 1 ? 1 : 0, nz == 1 ? 0 : 1) = coeff;
  stage.host(0, nz == 1 ? ny - 1 : 0, nz == 1 ? 0 : nz - 1) = coeff;
  double worst = compare(stage, term, "analytic diffusion RHS");
  double amplitude = initial_amplitude;
  for (int step = 0; step < steps; ++step) {
    amplitude *= (1 + kDt * (reference - diffusivity)) / (1 + kDt * reference);
    no_bulk_transfers([&] { device.step(); });
    fill_mode(means.at(field), amplitude);
    worst = std::max(worst, compare(values, device.field(field), "analytic diffusion trajectory"));
  }
  return worst;
}

void check_handwritten_diffusion(FftKind fft, int nz) {
  auto p = PoreMigration::nondim_parameters();
  p.mobility = 0.0;
  p.reference_diffusivity_rho = 0.37;
  p.reference_diffusivity_T = 1.1;
  // In the pure vapour the model gives M_psi / (T chi) = xi D_v and
  // k/c = xi kappa_g/cp_g. Turning off the phase rate decouples heat.
  const double rho = diffusion_mode(PoreMigration(p), 2, {0.0, 0.8, 0.25},
      p.xi * p.diffusivity_vapor, p.reference_diffusivity_rho, fft, nz);
  p.evolve_temperature = true;
  const double temperature = diffusion_mode(PoreMigration(p), 1, {0.0, 0.8, 0.25},
      p.xi * p.kappa_g / p.cp_g, p.reference_diffusivity_T, fft, nz);
  double potential_psi = 0.0;
  if (nz == 1) {
    auto pot = PoreMigration::nondim_parameters();
    pot.mobility = 0.0;
    pot.reference_diffusivity_rho = 0.37;
    pot.evolve_potential = true;
    potential_psi = diffusion_mode(PoreMigration(pot), 2, {0.0, 0.8, 0.25},
        pot.xi * pot.diffusivity_vapor, pot.reference_diffusivity_rho, fft, nz);
  }
  // At a uniform phase, chi * d(mu)/dc = 1/Va for both species, so
  // their physical diffusion coefficients are exactly the parameters.
  auto f = fission_gas_fixture(0.0);
  f.mobility = 0.0;
  const FissionGas gas(f);
  const double gas_error = diffusion_mode(gas, 3, {1.0, 0.0, 0.0, 0.31, 0.38},
      f.diffusivity_gas, f.reference_diffusivity_gas, fft, nz);
  const double vacancy_error = diffusion_mode(gas, 4, {1.0, 0.0, 0.0, 0.31, 0.38},
      f.diffusivity_vacancy, f.reference_diffusivity_vacancy, fft, nz);
  std::cout << "PASS analytic CUDA diffusion " << (nz == 1 ? "2D " : "3D ")
            << (fft == FftKind::R2C ? "r2c" : "c2c") << " pore rho=" << rho
            << " T=" << temperature;
  if (nz == 1) std::cout << " potential_psi=" << potential_psi;
  std::cout << " fission gas=" << gas_error
            << " vacancy=" << vacancy_error << '\n';
}

// Linearize the two PDEs about phi=1/2 and T=Tm. Compare to the discrete
// update, not to the continuum exponential; the implicit denominators differ.
double thermal_mode(FftKind fft, int nz) {
  constexpr double length = 2 * std::numbers::pi;
  constexpr double eps = 2e-6;
  constexpr double hp = 1.5;
  constexpr double tolerance = 1e-10;
  const ThermalPhaseFieldParams p{
      .alpha_alpha = 1.6, .alpha_beta = 0.35, .latent = 0.52, .melting = 1.3,
      .cp = 1.75, .W = 0.0, .kappa = 0.26, .L_phi = 0.73, .stabilization = 0.3};
  const ThermalPhaseField model(p);
  const SpectralGrid grid(12, 9, nz, length, length, length);
  Probe cuda(grid, model, kDt, nullptr, fft, ExecutionKind::Cuda);
  const double H0 = p.cp * p.melting - 0.5 * p.latent;
  const auto cos_mode = [nz](int j, int k) {
    return std::cos(length * (nz == 1 ? j / 9.0 : static_cast<double>(k) / nz));
  };
  double v = eps, h = -eps / 3;
  Field<double> phi("mode_phi", 12, 9, nz), H("mode_H", 12, 9, nz);
  for (int k = 0; k < nz; ++k)
    for (int j = 0; j < 9; ++j)
      for (int i = 0; i < 12; ++i) {
        phi.host(i,j,k) = 0.5 + v * cos_mode(j,k);
        H.host(i,j,k) = H0 + h * cos_mode(j,k);
      }
  cuda.field(0).copy_from(phi);
  cuda.field(1).copy_from(H);
  const double A = 0.5 * (p.alpha_alpha + p.alpha_beta) / p.cp;
  double worst = 0;
  for (int step = 0; step < 20; ++step) {
    // k²=1 for this single harmonic. The H part of the explicit flux
    // cancels the reference subtraction at linear order.
    const double dT = (h + p.latent * hp * v) / p.cp;
    const double next_v = ((1 + kDt * p.stabilization) * v -
        kDt * p.L_phi * p.latent * hp / p.melting * dT) /
        (1 + kDt * (p.stabilization + p.L_phi * p.kappa));
    const double next_h = (h - kDt * A * p.latent * hp * v) / (1 + kDt * A);
    v = next_v;
    h = next_h;
    no_bulk_transfers([&] { cuda.step(); });
    phi.copy_from(cuda.field(0));
    H.copy_from(cuda.field(1));
    for (int k = 0; k < nz; ++k)
      for (int j = 0; j < 9; ++j)
        for (int i = 0; i < 12; ++i) {
          const double mode = cos_mode(j,k);
          const double e = std::max(std::abs(phi.host(i,j,k) - (0.5 + v * mode)),
                                    std::abs(H.host(i,j,k) - (H0 + h * mode)));
          require(e < tolerance, "thermal discrete linearized trajectory");
          worst = std::max(worst, e);
        }
  }
  require(std::abs(v - eps) > 100 * tolerance, "thermal linearized fixture barely evolves");
  return worst;
}

// Precompute a manufactured state whose exact c, mu and div(M grad mu)
// contain only harmonics 0..4, all strictly below the 2/3 cutoff.
double gp_operator(FftKind fft, bool three_d) {
  constexpr double period = 2 * std::numbers::pi;
  constexpr int points = 18;
  constexpr double equilibrium_mu = 0.1;
  constexpr double concentration_beta = 0.2;
  constexpr double concentration_gap = 0.5;
  constexpr double mobility = 0.05;
  const Shape shape{points, 9, three_d ? points : 1};
  const auto [nx, ny, nz] = shape;
  const SpectralGrid grid(nx, ny, nz, period, period, period);
  struct Case {
    const char* model;
    double dref;
    bool variable;
    bool equilibrium;
  };
  double worst = 0;
  for (const auto spec : {Case{"gp_fixture", 0.0625, false, true},
                          Case{"gp_fixture", 0.0625, false, false},
                          Case{"gp_fixture_dref", 0.5, false, false},
                          Case{"gp_varmob", 0.0625, true, false}}) {
    const auto model = make_any_model(spec.model);
    Probe cuda(grid, *model, kDt, nullptr, fft, ExecutionKind::Cuda);
    Field<double> phi("phi", nx, ny, nz), c("c", nx, ny, nz);
    std::array<double, points> values{}, exact_rhs{};
    double rhs_peak = 0;
    for (int i = 0; i < points; ++i) {
      const double x = period * i / points;
      const double v = 0.45 + 0.14 * std::cos(x);
      const double dx_v = -0.14 * std::sin(x);
      const double h = v * v * (3 - 2 * v);
      const double dx_h = 6 * v * (1 - v) * dx_v;
      const double delta_mu = spec.equilibrium ? 0.0 : 0.02 + 0.035 * std::sin(x);
      const double dx_mu = spec.equilibrium ? 0.0 : 0.035 * std::cos(x);
      const double lap_mu = spec.equilibrium ? 0.0 : -0.035 * std::sin(x);
      const double M = mobility * (spec.variable ? 1 - 0.5 * h : 1);
      const double dx_M = spec.variable ? -0.5 * mobility * dx_h : 0;
      values[i] = concentration_beta + concentration_gap * h + (1.2 - 0.4 * h) * delta_mu;
      exact_rhs[i] = M * lap_mu + dx_M * dx_mu;
      rhs_peak = std::max(rhs_peak, std::abs(exact_rhs[i]));
    }
    for (int k = 0; k < nz; ++k)
      for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) {
          const int sample = three_d ? k : i;
          phi.host(i,j,k) = 0.45 + 0.14 * std::cos(period * sample / points);
          c.host(i,j,k) = values[sample];
        }
    cuda.field(0).copy_from(phi);
    cuda.field(1).copy_from(c);
    if (spec.equilibrium) {
      Field<double> mu("recovered mu", nx, ny, nz, FieldResidency::Cuda);
      const ConstFields state{std::cref(cuda.field(0)), std::cref(cuda.field(1))};
      const auto hooks = detail::cuda_thermodynamics(*model);
      no_bulk_transfers([&] { require(hooks.derived_field("mu", state, mu), "missing GP mu"); });
      phi.copy_from(mu);
      for (std::size_t i = 0; i < phi.size(); ++i)
        require(std::abs(phi.data()[i] - equilibrium_mu) < kTolerance, "GP coexistence mu");
    } else {
      require(rhs_peak > 1e-3, "GP manufactured operator fixture is too weak");
    }
    no_bulk_transfers([&] { cuda.prepare(kStageTime); });
    const auto [sx, sy, sz] = cuda.explicit_term(1).shape3();
    Field<Complex> n("nhat", sx, sy, sz), u("chat", sx, sy, sz), l("Lhat", sx, sy, sz);
    n.copy_from(cuda.explicit_term(1));
    u.copy_from(cuda.transformed(1));
    l.copy_from(cuda.linear(1));
    const double cells = static_cast<double>(nx) * ny * nz;
    for (int k = 0; k < sz; ++k)
      for (int j = 0; j < sy; ++j)
        for (int i = 0; i < sx; ++i) {
          const int mode = three_d ? k : i;
          Complex expected{};
          if (j == 0 && (three_d ? i == 0 : k == 0)) {
            for (int q = 0; q < points; ++q)
              expected += exact_rhs[q] * std::polar(1.0, -period * mode * q / points) /
                          static_cast<double>(points);
            // The below-cut reference terms cancel; the applied L still
            // carries the declared diffusivity (including the 8x fixture).
            if (mode <= 4)
              require(std::abs(l.host(i,j,k) + spec.dref * mode * mode) < kTolerance,
                      "GP reference diffusivity symbol");
          }
          const auto assembled = (l.host(i,j,k) * u.host(i,j,k) + n.host(i,j,k)) / cells;
          const double error = std::abs(assembled - expected);
          require(error < kTolerance, "GP manufactured composition operator");
          worst = std::max(worst, error);
        }
  }
  return worst;
}

template <class Error, class Fn>
void must_refuse(Fn run, std::string_view reason) {
  try {
    run();
  } catch (const Error& error) {
    require(std::string_view(error.what()).find(reason) != std::string_view::npos,
            error.what());
    return;
  }
  throw std::runtime_error("expected refusal");
}

void check_refusals_and_nonfinite() {
  const SpectralGrid grid(12, 9, 6.0, 5.0);
  // The manufactured-source callback has no device representation: the fission
  // companion refuses the model at preflight instead of silently dropping the
  // source (which would make an MMS gate pass on the wrong operator).
  auto mms = FissionGas::kim_parameters(1);
  mms.manufactured_source = [](int, double, double, double, double, double& value) {
    value = 0.0;
    return true;
  };
  must_refuse<std::invalid_argument>([&] {
    const FissionGas gas(mms);
    Probe solver(grid, gas, kDt, nullptr, FftKind::R2C, ExecutionKind::Cuda);
  }, "manufactured (MMS) source");
  // An affine CUDA companion must have a layout before construction.
  PoreMigrationParams affine;
  affine.evolve_temperature = true;
  affine.imposed_gradient = 1.0;
  const PoreMigration missing_layout(affine);
  must_refuse<std::invalid_argument>([&] {
    Probe solver(grid, missing_layout, kDt, nullptr, FftKind::R2C, ExecutionKind::Cuda);
  }, "PoreMigration::set_geometry");
  auto potential = PoreMigration::nondim_parameters();
  potential.evolve_potential = true;
  const PoreMigration potential_model(potential);
  {
    const SpectralGrid grid3d(12, 9, 6, 6.0, 5.0, 4.0);
    Probe potential_3d(grid3d, potential_model, kDt, nullptr, FftKind::R2C,
                       ExecutionKind::Cuda);
    must_refuse<std::runtime_error>([&] { potential_3d.prepare(kStageTime); },
                                    "2D");
  }
  {
    Probe potential_2d(grid, potential_model, kDt, nullptr, FftKind::R2C,
                       ExecutionKind::Cuda);
    potential_2d.set_dealiasing(false);
    Field<double> phi("pot_phi", 12, 9), temp("pot_T", 12, 9),
        psi("pot_psi", 12, 9);
    std::fill_n(phi.data(), phi.size(), 0.5);
    std::fill_n(temp.data(), temp.size(), 0.8);
    std::fill_n(psi.data(), psi.size(), potential_model.psi_eq(0.8));
    temp.host(3, 2) = -0.1;
    potential_2d.field(0).copy_from(phi);
    potential_2d.field(1).copy_from(temp);
    potential_2d.field(2).copy_from(psi);
    const auto hooks = detail::cuda_handwritten(potential_model);
    require(hooks.has_value(), "missing potential PoreMigration companion");
    const ConstFields state{std::cref(potential_2d.field(0)),
                            std::cref(potential_2d.field(1)),
                            std::cref(potential_2d.field(2))};
    Field<double> out("pot_derived_out", 12, 9, 1, FieldResidency::Cuda);
    must_refuse<std::runtime_error>([&] {
      hooks->derived_field("rho", state, out);
    }, "temperature");
    must_refuse<std::runtime_error>([&] {
      potential_2d.prepare(kStageTime);
    }, "temperature");
  }
  const auto ch = make_any_model("spinodal_ch");
  Probe solver(grid, *ch, kDt, nullptr, FftKind::R2C, ExecutionKind::Cuda);
  for (double invalid : {std::numeric_limits<double>::quiet_NaN(),
                         std::numeric_limits<double>::infinity()}) {
    Field<double> bad("nonfinite_input", 12, 9);
    std::fill_n(bad.data(), bad.size(), 1.0);
    bad.data()[bad.size()-2] = invalid;
    solver.field(0).copy_from(bad);
    StateDiagnostics diag;
    no_bulk_transfers([&] { diag = solver.state_diagnostics(0); });
    require(!diag.finite && std::isnan(diag.mass), "nonfinite field escaped device diagnostics");
  }
}
}  // namespace

/**
 * \brief Run the single-step CUDA assembly gate.
 * \param argc Argument count forwarded to Runtime.
 * \param argv First argument selects the dimension.
 * \return Zero on success.
 */
int main(int argc, char** argv) {
  const auto mode = argc == 2 ? std::string_view(argv[1]) : "2";
  Runtime::init(argc, argv);
  int status = 0;
  try {
    const auto nz = mode == "3" ? 6 : 1;
    Errors errors;
    double thermal_linear = 0, grand_potential_operator = 0;
    for (auto fft : {FftKind::R2C, FftKind::C2C}) {
      for (auto shape : {Shape{12,9,nz}, Shape{9,11,nz}}) {
        check_step(shape, fft, "spinodal_ch", true, true, errors);
        check_step(shape, fft, "spinodal_ch", false, true, errors);
      }
      check_step({12,9,nz}, fft, "spinodal_ch", false, false, errors);
      check_step({9,11,nz}, fft, "mms_ac", false, true, errors);
      check_step({12,9,nz}, fft, "grain_growth", false, true, errors);
      check_step({12,9,nz}, fft, "gp_fixture", false, true, errors);
      check_step({12,9,nz}, fft, "gp_varmob", false, true, errors);
      check_step({12,9,nz}, fft, "thermal", false, true, errors);
      // Both dimensions run the fission-gas fixture: the three-phase state with
      // production off pins conservation, the active leg pins the feed, and the
      // 3D shape carries z waves so the assembly cannot hide a 2D kernel.
      check_step({12,9,nz}, fft, "fission_gas", false, true, errors);
      check_step({12,9,nz}, fft, "fission_gas", false, true, errors, 0.05);
      check_pore(fft, 0, nz, errors);
      check_pore(fft, 1, nz, errors);
      if (nz == 1) {
        check_pore(fft, 2, nz, errors);
        check_pore(fft, 3, nz, errors);
      }
      check_handwritten_diffusion(fft, nz);
      thermal_linear = std::max(thermal_linear, thermal_mode(fft, nz));
      grand_potential_operator = std::max(grand_potential_operator, gp_operator(fft, nz > 1));
    }
    if (nz == 1) check_refusals_and_nonfinite();
    if (nz > 1) {
      // The affine held-gradient mode is 2D-only by specification: a 3D
      // GLOBAL grid must be refused at the first kernel call. The matching
      // one-plane-per-rank case is covered by the distributed test.
      for (auto fft : {FftKind::R2C, FftKind::C2C}) {
        PoreMigrationParams affine;
        affine.evolve_temperature = true;
        affine.imposed_gradient = 0.05;
        PoreMigration model(affine);
        PoreGeometryLayout layout;
        layout.origin_y = 0.0;
        layout.dy = 1.0;
        layout.ly = 6.0;
        layout.local_y0 = 0;
        layout.ny = 9;
        model.set_geometry(layout);
        const SpectralGrid grid(12, 9, nz, 8.0, 7.0, 5.0);
        Probe device(grid, model, kDt, nullptr, fft, ExecutionKind::Cuda);
        must_refuse<std::runtime_error>([&] { device.prepare(kStageTime); },
                                        "2D only");

        auto potential = PoreMigration::nondim_parameters();
        potential.evolve_potential = true;
        const PoreMigration potential_model(potential);
        Probe potential_device(grid, potential_model, kDt, nullptr, fft,
                               ExecutionKind::Cuda);
        must_refuse<std::runtime_error>([&] { potential_device.prepare(kStageTime); },
                                        "2D");
      }
    }
    std::cout << "PASS CUDA " << mode << "D step, maximum scaled errors:"
              << " uhat=" << errors.uhat << " band=" << errors.band
              << " density=" << errors.density << " nhat=" << errors.nhat
              << " source=" << errors.source << " output=" << errors.output
              << " mass=" << errors.mass << " energy=" << errors.energy
              << " flux=" << errors.flux << " grad=" << errors.grad
              << " zero_mode=" << errors.zero_mode
              << " thermal_derived=" << errors.thermal_derived
              << " fission_derived=" << errors.fission_derived
              << " pore_derived=" << errors.pore_derived
              << " pore_temperature=" << errors.pore_temperature
              << " pore_clamp=" << errors.pore_clamp
              << " thermal_enthalpy=" << errors.thermal_enthalpy
              << " thermal_linear=" << thermal_linear
              << " gp_operator=" << grand_potential_operator << '\n';
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    status = 1;
  }
  Runtime::finalize();
  return status;
}
