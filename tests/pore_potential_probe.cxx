// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file pore_potential_probe.cxx
 * \brief Experimental frozen-temperature potential-primary pore comparison.
 * \author Tommaso Barani
 */
#include "alouette/core/Collective.h"
#include "alouette/core/Runtime.h"
#include "alouette/models/PoreMigration.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace alouette;
constexpr double kPi = 3.14159265358979323846;
constexpr double kLx = 1.5e-5;
constexpr double kLy = 3e-5;
constexpr double kRadius = 3e-6;

bool root() {
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  return rank == 0;
}

void refuse(bool failed, const char* message) {
  const auto reason = core::collective_failure(!failed, message, Runtime::mpi_comm());
  if (!reason.empty()) throw std::runtime_error(reason);
}

// Research-only Model, deliberately not registered or exposed to frontends.
// Fields are phi, frozen T, psi (NOT rho). See the onset note for derivation.
class PotentialProbe final : public Model {
 public:
  explicit PotentialProbe(const PoreMigrationParams& p) : law(p), p_(p) {
    if (p.evolve_temperature || p.imposed_gradient != 0.0) {
      throw std::invalid_argument("probe supports frozen periodic T only");
    }
  }
  int n_nonconserved() const override { return 3; }
  int n_conserved() const override { return 0; }
  bool conserves_mass(int) const override { return false; }
  bool needs_gradients() const override { return true; }
  bool has_flux(int a) const override { return a == 2; }
  std::string name() const override { return "experimental_pore_potential"; }
  double stabilization(int a) const override { return law.stabilization(a); }
  double gradient_coeff(int a) const override { return law.gradient_coeff(a); }
  void linear_symbol(int a, const SpectralGrid2D& g,
                     Field<std::complex<double>>& out) const override {
    law.linear_symbol(a, g, out);
  }
  void nonlinear_symbol(int a, const SpectralGrid2D& g,
                        Field<std::complex<double>>& out) const override {
    law.nonlinear_symbol(a, g, out);
  }
  void bulk_density(const ConstFields&, Field<double>&) const override {
    throw std::logic_error("probe does not declare a Lyapunov functional");
  }
  void explicit_rhs(const ConstFields&, const Fields&) const override {
    throw std::logic_error("probe requires derivatives");
  }
  void explicit_rhs(const ConstFields& u, const FieldDerivatives& d,
                    const Fields& out) const override {
    cells(u, [&](Index3D q, double ph, double t, double psi) {
      const double c = t * law.susceptibility(ph, t);
      const double m = law.potential_mobility(ph, t);
      const double nph = -p_.mobility * law.double_well_prime(ph) +
          p_.mobility * PoreMigration::interpolation_prime(ph) * p_.rhos * t *
              (psi - law.psi_eq(t));
      const double rate = nph + p_.mobility * law.lambda() *
          d.laplacian(0).host(q.i, q.j, q.k);
      const double b = PoreMigration::interpolation_prime(ph) * p_.xi *
          p_.rhos_tilde;
      // C = rho_v/R (1-p+p/k). The property derivative uses the existing
      // clamped-law convention; dynamical b above is NOT clamped.
      const double pp = (ph > 0.0 && ph < 1.0) ?
          PoreMigration::interpolation_prime(ph) : 0.0;
      const double cp = law.rho_vap_eq(t) / p_.gas_constant *
          (1.0 / p_.curvature_ratio - 1.0) * pp;
      const double ct = c * law.drho_vap_eq_dT(t) / law.rho_vap_eq(t);
      double correction = 0.0;
      for (int axis = 0; axis < d.dim; ++axis) {
        const double gradc = cp * d.d(0, axis).host(q.i, q.j, q.k) +
            ct * d.d(1, axis).host(q.i, q.j, q.k);
        correction += m / (c * c) * gradc *
            d.d(2, axis).host(q.i, q.j, q.k);
      }
      const double npsi = -reference() * d.laplacian(2).host(q.i, q.j, q.k) +
          correction - b / c * rate;
      if (!std::isfinite(nph) || !std::isfinite(npsi)) {
        throw std::runtime_error("non-finite potential RHS");
      }
      out[0].get().host(q.i, q.j, q.k) = nph;
      out[1].get().host(q.i, q.j, q.k) = 0.0;
      out[2].get().host(q.i, q.j, q.k) = npsi;
    });
  }
  void flux_density(const ConstFields& u, const FieldDerivatives& d,
                    Fields& out) const override {
    cells(u, [&](Index3D q, double ph, double t, double) {
      const double a = law.potential_mobility(ph, t) /
          (t * law.susceptibility(ph, t));
      for (int axis = 0; axis < d.dim; ++axis) {
        const double j = a * d.d(2, axis).host(q.i, q.j, q.k);
        if (!std::isfinite(j)) throw std::runtime_error("non-finite flux");
        out[static_cast<std::size_t>(2 * d.dim + axis)].get().host(
            q.i, q.j, q.k) = j;
      }
    });
  }
  double reference() const { return 0.5 * p_.xi * p_.diffusivity_vapor; }
  const PoreMigration law;

 private:
  const PoreMigrationParams p_;
  template <class F>
  void cells(const ConstFields& u, const F& body) const {
    std::atomic<bool> failed{false};
    Runtime::for_each_3d(u[0].get().extent(0), u[0].get().extent(1),
                         u[0].get().extent(2), [&](Index3D q) {
      try {
        const double ph = u[0].get().host(q.i, q.j, q.k);
        const double t = u[1].get().host(q.i, q.j, q.k);
        const double psi = u[2].get().host(q.i, q.j, q.k);
        if (!std::isfinite(ph) || !std::isfinite(t) ||
            !std::isfinite(psi) || t <= 0.0) {
          throw std::runtime_error("invalid state");
        }
        body(q, ph, t, psi);
      } catch (...) { failed.store(true, std::memory_order_relaxed); }
    });
    refuse(failed.load(), "potential probe: cell refused");
  }
};

// Compare the kernel's split against an independently differentiated flux and
// the ORIGINAL phase kernel on matching rho. Numerical partials deliberately
// avoid repeating the candidate's C_phi/C_T formulas in the reference.
void check_heterogeneous() {
  const auto p = PoreMigration::sloth_parameters();
  const PotentialProbe model(p);
  std::vector<Field<double>> u, n, grad, lap, flux;
  for (int a = 0; a < 3; ++a) {
    u.emplace_back("u", 1, 1, 1); n.emplace_back("n", 1, 1, 1);
    lap.emplace_back("lap", 1, 1, 1);
  }
  for (int a = 0; a < 6; ++a) {
    grad.emplace_back("grad", 1, 1, 1); flux.emplace_back("flux", 1, 1, 1);
  }
  ConstFields us;
  Fields ns, js;
  FieldDerivatives d;
  d.dim = 2; d.n_fields = 3;
  for (int a = 0; a < 3; ++a) {
    us.push_back(std::cref(u[a])); ns.push_back(std::ref(n[a]));
    d.lap.push_back(std::cref(lap[a]));
    lap[a].host(0, 0) = (a + 1) * 1e10;
  }
  for (int a = 0; a < 6; ++a) {
    d.grad.push_back(std::cref(grad[a])); js.push_back(std::ref(flux[a]));
    grad[a].host(0, 0) = (a + 1) * 1e5;
  }
  double max_error = 0.0, correction_share = 0.0, latent_share = 0.0;
  for (int state = 0; state < 20; ++state) {
    const double ph = 0.05 + 0.9 * state / 19;
    const double t = 1990 + state, psi = model.law.psi_eq(t) + 0.05;
    u[0].host(0, 0) = ph; u[1].host(0, 0) = t; u[2].host(0, 0) = psi;
    model.explicit_rhs(us, d, ns); model.flux_density(us, d, js);
    const double npsi = n[2].host(0, 0), nph = n[0].host(0, 0);
    const double c = t * model.law.susceptibility(ph, t);
    const double m = model.law.potential_mobility(ph, t);
    const auto capacity = [&](double f, double temp) {
      return temp * model.law.susceptibility(f, temp);
    };
    const auto mobility = [&](double f, double temp) {
      return model.law.potential_mobility(f, temp);
    };
    const double hp = 1e-6, ht = 1e-3;
    const double cp = (capacity(ph + hp, t) - capacity(ph - hp, t)) / (2 * hp);
    const double ct = (capacity(ph, t + ht) - capacity(ph, t - ht)) / (2 * ht);
    const double mp = (mobility(ph + hp, t) - mobility(ph - hp, t)) / (2 * hp);
    const double mt = (mobility(ph, t + ht) - mobility(ph, t - ht)) / (2 * ht);
    double divergence_scaled_flux = m / c * lap[2].host(0, 0);
    double divergence_physical_flux = m * lap[2].host(0, 0);
    double correction = 0.0;
    for (int axis = 0; axis < 2; ++axis) {
      const double gf = grad[axis].host(0, 0), gt = grad[2 + axis].host(0, 0);
      const double gp = grad[4 + axis].host(0, 0);
      const double gc = cp * gf + ct * gt, gm = mp * gf + mt * gt;
      divergence_scaled_flux += (gm / c - m * gc / (c * c)) * gp;
      divergence_physical_flux += gm * gp;
      correction += m * gc * gp / (c * c);
      const double actual = flux[4 + axis].host(0, 0);
      if (std::abs(actual - m / c * gp) > 1e-14 * std::max(1.0, std::abs(actual)))
        throw std::runtime_error("heterogeneous flux mismatch");
    }
    // Compare the PHASE kernel too: no callable mirror is silently trusted.
    u[2].host(0, 0) = model.law.rho_of(ph, psi, t);
    model.law.explicit_rhs(us, d, ns);
    const double phase_error = std::abs(n[0].host(0, 0) - nph) / std::max(1.0, std::abs(nph));
    if (phase_error > 1e-8) throw std::runtime_error("phase kernel mismatch");
    const double rate = n[0].host(0, 0) + p.mobility * model.law.lambda() * lap[0].host(0, 0);
    const double latent = PoreMigration::interpolation_prime(ph) * p.xi * p.rhos_tilde / c * rate;
    const double expected = divergence_physical_flux / c - latent;
    const double assembled = npsi + model.reference() * lap[2].host(0, 0) + divergence_scaled_flux;
    const double scale = std::max({1.0, std::abs(expected), std::abs(correction), std::abs(latent)});
    max_error = std::max(max_error, std::abs(assembled - expected) / scale);
    correction_share = std::max(correction_share, std::abs(correction) / scale);
    latent_share = std::max(latent_share, std::abs(latent) / scale);
  }
  if (max_error > 1e-7 || correction_share < 0.01 || latent_share < 0.01)
    throw std::runtime_error("heterogeneous identity or live-term check failed");
  if (root()) std::printf("heterogeneous error %.9g correction share %.9g latent share %.9g PASS\n",
                          max_error, correction_share, latent_share);
  if (root()) u[0].host(0, 0) = std::numeric_limits<double>::quiet_NaN();
  bool refused = false;
  try { model.explicit_rhs(us, d, ns); }
  catch (const std::runtime_error&) { refused = true; }
  int all_refused = refused ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &all_refused, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if (!all_refused) throw std::runtime_error("rank-local NaN was not refused collectively");
  if (root()) std::printf("rank-local NaN refusal PASS\n");
}

// Exact uniform-coefficient Fourier update, using the real integrator/kernel.
void check_mode() {
  auto p = PoreMigration::sloth_parameters();
  p.mobility = 0.0;
  const PotentialProbe model(p);
  const SpectralGrid2D grid(48, 48, kLx, kLy);
  constexpr double dt = 1e-12;
  constexpr int steps = 20;
  StabilizedSemiImplicit solver(grid, model, dt);
  const auto& g = solver.grid();
  const double k = 2.0 * kPi / kLy;
  const double diffusivity = model.law.potential_mobility(0.4, p.temp_ref) /
      (p.temp_ref * model.law.susceptibility(0.4, p.temp_ref));
  const double gain = (1.0 - dt * (diffusivity - model.reference()) * k * k) /
      (1.0 + dt * model.reference() * k * k);
  for (int j = 0; j < solver.field(0).extent(1); ++j) {
    for (int i = 0; i < solver.field(0).extent(0); ++i) {
      solver.field(0).host(i, j) = 0.4;
      solver.field(1).host(i, j) = p.temp_ref;
      solver.field(2).host(i, j) = std::cos(k * (j + g.oy0) * kLy / 48);
    }
  }
  for (int n = 0; n < steps; ++n) solver.step();
  double error = 0.0;
  for (int j = 0; j < solver.field(0).extent(1); ++j) {
    for (int i = 0; i < solver.field(0).extent(0); ++i) {
      error = std::max(error, std::abs(solver.field(2).host(i, j) -
          std::pow(gain, steps) * std::cos(k * (j + g.oy0) * kLy / 48)));
    }
  }
  MPI_Allreduce(MPI_IN_PLACE, &error, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  if (error > 1e-12) throw std::runtime_error("Fourier update mismatch");
  if (root()) std::printf("uniform-mode max error %.17g PASS\n", error);
}

// Promotion gate: the production core must reproduce the already measured
// frozen prototype, rather than replacing its archived trajectory unchecked.
void check_core() {
  auto p = PoreMigration::sloth_parameters();
  const PotentialProbe reference(p);
  p.evolve_potential = true;
  const PoreMigration core(p);
  const SpectralGrid2D grid(48, 48, kLx, kLy);
  StabilizedSemiImplicit a(grid, reference, 1e-12), b(grid, core, 1e-12);
  for (int j = 0; j < a.field(0).extent(1); ++j) {
    for (int i = 0; i < a.field(0).extent(0); ++i) {
      const double x = 2 * kPi * (i + a.grid().ox0) / 48;
      const double y = 2 * kPi * (j + a.grid().oy0) / 48;
      const double t = 2000 + 0.5 * std::sin(y);
      const double values[] = {0.5 + 0.45 * std::cos(x) * std::cos(y),
                               t, core.psi_eq(t) + 0.01 * std::cos(x)};
      for (int f = 0; f < 3; ++f) {
        a.field(f).host(i, j) = values[f]; b.field(f).host(i, j) = values[f];
      }
    }
  }
  for (int n = 0; n < 20; ++n) { a.step(); b.step(); }
  bool changed = false;
  for (int f = 0; f < 3; ++f) {
    for (int j = 0; j < a.field(f).extent(1); ++j) {
      for (int i = 0; i < a.field(f).extent(0); ++i)
        changed = changed || a.field(f).host(i, j) != b.field(f).host(i, j);
    }
  }
  refuse(changed, "production potential core differs from frozen prototype");
  if (core.name() == reference.law.name() || core.n_nonconserved() != 3 ||
      core.n_conserved() != 0 || core.conserves_mass(2))
    throw std::runtime_error("potential core layout/name mismatch");
  // Each unsupported combination must refuse THROUGH the potential guard, not
  // incidentally: the affine mode has its own constructor rule, so the message
  // is what tells the two apart.
  struct BadCase { bool thermal; double gradient; int q_order; };
  for (const BadCase bad : {BadCase{true, 0.0, 5}, BadCase{true, 1.0, 5},
                            BadCase{false, 0.0, 1}, BadCase{false, 0.0, 3}}) {
    auto p_bad = p;
    p_bad.evolve_temperature = bad.thermal;
    p_bad.imposed_gradient = bad.gradient;
    p_bad.q_order = bad.q_order;
    std::string message = "no exception";
    bool refused = false;
    try { const PoreMigration invalid(p_bad); }
    catch (const std::invalid_argument& error) {
      refused = true;
      message = error.what();
    }
    if (!refused || message.find("evolve_potential") == std::string::npos) {
      throw std::runtime_error(
          "an unsupported potential-primary combination was accepted or was "
          "refused by another rule: " + message);
    }
  }
  bool self_refused = true;
  if (root()) {
    // Sanctioned opaque MPI_Comm -> void* boundary, matching Runtime::mpi_comm.
    void* self = reinterpret_cast<void*>(MPI_COMM_SELF);
    PoreMigration isolated(p);
    isolated.set_mpi_comm(self);
    StabilizedSemiImplicit cell(grid, isolated, 1e-12, self);
    for (int j = 0; j < cell.field(0).extent(1); ++j) {
      for (int i = 0; i < cell.field(0).extent(0); ++i) {
        cell.field(0).host(i, j) = 0.5;
        cell.field(1).host(i, j) = p.temp_ref;
        cell.field(2).host(i, j) = isolated.psi_eq(p.temp_ref);
      }
    }
    cell.field(0).host(0, 0) = std::numeric_limits<double>::quiet_NaN();
    self_refused = false;
    try { cell.step(); }
    catch (const std::runtime_error&) { self_refused = true; }
  }
  refuse(!self_refused, "potential-primary refusal ignored MPI_COMM_SELF");
  if (root()) std::printf("production core matches frozen prototype exactly PASS\n");
}

void run(int argc, char** argv) {
  if (argc == 2 && std::string(argv[1]) == "--check") {
    check_heterogeneous(); check_mode(); check_core(); return;
  }
  if (argc != 8) throw std::invalid_argument(
      "usage: pore_potential_probe density|potential nx ny dt steps cadence NEW_DIR");
  const std::string kind(argv[1]);
  if (kind != "density" && kind != "potential") throw std::invalid_argument("kind");
  const bool potential = kind == "potential";
  const int nx = std::stoi(argv[2]), ny = std::stoi(argv[3]);
  const double dt = std::stod(argv[4]);
  const int steps = std::stoi(argv[5]), cadence = std::stoi(argv[6]);
  if (nx < 8 || ny < 8 || steps < 1 || cadence < 1 || !std::isfinite(dt) || dt <= 0)
    throw std::invalid_argument("invalid run settings");
  const std::filesystem::path out(argv[7]);
  bool failed = false;
  std::ofstream csv;
  if (root()) {
    try {
      if (!std::filesystem::create_directory(out)) throw std::runtime_error("exists");
      csv.exceptions(std::ios::badbit | std::ios::failbit);
      csv.open(out / "metrics.csv");
      csv << std::setprecision(17)
          << "step,time_s,phi_min,phi_max,psi_departure_max,mean_rho,soft_y_m,balance_defect_mean\n";
      std::ofstream config(out / "command.txt");
      for (int i = 0; i < argc; ++i) config << argv[i] << '\n';
    } catch (...) { failed = true; }
  }
  refuse(failed, "cannot create NEW probe directory");
  const auto p = PoreMigration::sloth_parameters();
  const PoreMigration original(p);
  auto core_params = p;
  core_params.evolve_potential = potential;
  const PoreMigration production(core_params);
  const Model& model = production;
  StabilizedSemiImplicit solver(SpectralGrid2D(nx, ny, kLx, kLy), model, dt);
  const auto& g = solver.grid();
  const int local_nx = solver.field(0).extent(0), local_ny = solver.field(0).extent(1);
  const std::size_t count = static_cast<std::size_t>(local_nx) * local_ny;
  std::vector<double> oldphi(count), oldrho(count), coefficient(count);
  for (int j = 0; j < local_ny; ++j) {
    for (int i = 0; i < local_nx; ++i) {
      const double x = (i + g.ox0) * kLx / nx, y = (j + g.oy0) * kLy / ny;
      const double ph = 0.5 * (1 + std::tanh(2 *
          (std::hypot(x - kLx / 2, y - kLy / 2) - kRadius) / p.thickness));
      const double t = PoreMigration::initial_temperature(y, kLy, kRadius, p,
          PoreMigration::TemperatureProfile::Sine);
      solver.field(0).host(i, j) = ph;
      solver.field(1).host(i, j) = t;
      solver.field(2).host(i, j) = potential ? original.psi_eq(t) : original.rho_eq(ph, t);
    }
  }
  double balance = 0.0;
  int step = 0;
  try {
    for (; step <= steps; ++step) {
      double lo = 1e300, hi = -1e300, departure = 0.0;
      double sums[4] = {0, 0, 0, 0};
      bool bad = false;
      for (int j = 0; j < local_ny; ++j) {
        for (int i = 0; i < local_nx; ++i) {
          const auto idx = static_cast<std::size_t>(j) * local_nx + i;
          const double ph = solver.field(0).host(i, j), t = solver.field(1).host(i, j);
          const double z = solver.field(2).host(i, j);
          const double rho = potential ? original.rho_of(ph, z, t) : z;
          const double psi = potential ? z : original.psi_of(ph, rho, t);
          bad = bad || !std::isfinite(ph) || !std::isfinite(t) ||
              !std::isfinite(rho) || !std::isfinite(psi) || t <= 0;
          lo = std::min(lo, ph); hi = std::max(hi, ph);
          departure = std::max(departure, std::abs(psi - original.psi_eq(t)));
          sums[0] += rho; sums[1] += 1 - ph;
          sums[2] += (1 - ph) * (j + g.oy0) * kLy / ny;
          if (step > 0) sums[3] += rho - oldrho[idx] -
              coefficient[idx] * (ph - oldphi[idx]);
          oldphi[idx] = ph; oldrho[idx] = rho;
          coefficient[idx] = original.rho_phi(ph, rho, t) -
              PoreMigration::interpolation_prime(ph) * p.xi * p.rhos_tilde;
        }
      }
      refuse(bad, "non-finite probe sample");
      MPI_Allreduce(MPI_IN_PLACE, sums, 4, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
      balance += sums[3] / (static_cast<double>(nx) * ny);
      if (step % cadence == 0 || step == steps) {
        MPI_Allreduce(MPI_IN_PLACE, &lo, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &hi, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &departure, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        failed = false;
        if (root()) {
          try {
            csv << step << ',' << solver.time() << ',' << lo << ',' << hi << ','
                << departure << ',' << sums[0] / (static_cast<double>(nx) * ny)
                << ',' << sums[2] / sums[1] << ',' << balance << '\n';
            csv.flush();
          } catch (...) { failed = true; }
        }
        refuse(failed, "probe CSV write failed");
      }
      if (step < steps) solver.step();
    }
    solver.save_checkpoint((out / "final.h5").string());
    // Portable analysis through numpy without an h5py dependency: four global
    // x-fastest float64 arrays in phi,T,rho,psi order (native endianness).
    int size = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    const int local_count = static_cast<int>(count), origin = g.oy0 * nx;
    std::vector<int> counts(static_cast<std::size_t>(size)), origins(counts.size());
    MPI_Allgather(&local_count, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
    MPI_Allgather(&origin, 1, MPI_INT, origins.data(), 1, MPI_INT, MPI_COMM_WORLD);
    std::vector<double> local(count), global(root() ? static_cast<std::size_t>(nx) * ny : 0);
    std::ofstream binary;
    core::collective_guard(Runtime::mpi_comm(), "open final snapshot", [&] {
      if (root()) {
        binary.exceptions(std::ios::badbit | std::ios::failbit);
        binary.open(out / "final.bin", std::ios::binary);
      }
    });
    for (int a = 0; a < 4; ++a) {
      for (int j = 0; j < local_ny; ++j) {
        for (int i = 0; i < local_nx; ++i) {
          const double ph = solver.field(0).host(i, j), t = solver.field(1).host(i, j);
          const double z = solver.field(2).host(i, j);
          local[static_cast<std::size_t>(j) * local_nx + i] = a == 0 ? ph : a == 1 ? t :
              a == 2 ? (potential ? original.rho_of(ph, z, t) : z) :
              (potential ? z : original.psi_of(ph, z, t));
        }
      }
      MPI_Gatherv(local.data(), local_count, MPI_DOUBLE, global.data(), counts.data(),
                   origins.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
      core::collective_guard(Runtime::mpi_comm(), "write final snapshot", [&] {
        if (root()) {
          for (const double value : global) {
            const auto bytes = std::bit_cast<std::array<char, sizeof(double)>>(value);
            binary.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
          }
        }
      });
    }
    core::collective_guard(Runtime::mpi_comm(), "close final snapshot", [&] {
      if (root()) binary.close();
    });
    if (root()) {
      std::ofstream status(out / "status.txt");
      status << "completed " << steps << " steps\n";
    }
  } catch (...) {
    if (root()) {
      std::ofstream status(out / "status.txt");
      status << "refused at attempted step " << step << '\n';
    }
    throw;
  }
}
}  // namespace

/**
 * \brief Run the isolated research probe or its kernel contract checks.
 * \param argc Number of command-line arguments.
 * \param argv Probe kind and numerical/output settings, or --check.
 * \return Zero on completion, one on refusal or a failed check.
 */
int main(int argc, char** argv) {
  alouette::Runtime::init(argc, argv);
  int result = 0;
  try { run(argc, argv); }
  catch (const std::exception& e) {
    if (root()) std::fprintf(stderr, "%s\n", e.what());
    result = 1;
  }
  alouette::Runtime::finalize();
  return result;
}
