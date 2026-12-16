// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file DeviceBoundaryPore.cxx
 * \brief Transactional resident joint Newton, steady heat and raw-rho schedule.
 * \author Tommaso Barani
 */
#include "alouette/time/BoundaryPoreSolver.h"
#include "DeviceBoundaryPore.h"
#include "../core/ExecSpace.h"
#include "../core/FieldAccess.h"
#include "../core/FieldOps.h"
#include "../models/PoreConstitutive.h"
#include "alouette/core/Collective.h"
#include "alouette/core/NewtonKrylov.h"
#include "../core/MpiComm.h"
#include "pore_test6_generated.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <mpi.h>
#include <stdexcept>

namespace alouette::detail {
namespace {
namespace gen = time::test6_generated;
template <class Exec>
using View = RealView<Exec>;
template <class Exec>
using CV = ConstRealView<Exec>;
using Index = std::size_t;
template <class Exec>
using Range = RangePolicy<Exec>;
constexpr double kArmijo = 1e-4;

template <class Exec>
Field<double> slab(const core::BoundaryGrid& g, const char* name, int nz = 1) {
  return Field<double>(name, g.nx(), g.local_ny(), nz,
                       is_device_exec_v<Exec> ? FieldResidency::Device : FieldResidency::Host);
}

template <class Exec>
void copy_real(const Exec& exec, const Field<double>& src, Field<double>& dst) {
  Kokkos::deep_copy(exec, FieldAccess::view<Exec>(dst, false),
                    FieldAccess::view<Exec>(src, true));
  FieldAccess::mark_written<Exec>(dst);
}

template <class Exec>
Field<double> initial_k(const core::BoundaryGrid& g, double k) {
  auto f = slab<Exec>(g, "joint heat seed k");
  FieldOps::fill(f, k);
  return f;
}

thermal::BoundaryData faces(const time::BoundaryPoreStepParams& p) {
  return {thermal::FaceKind::Insulated, thermal::FaceKind::Dirichlet, 0, 0, p.t_bottom, p.t_top};
}

KOKKOS_INLINE_FUNCTION gen::TemperatureData local_temperature(double t, const PoreConstitutive& law) {
  return {t, law.rho_vap_eq(t), law.psi_eq(t)};
}

void validate(const core::BoundaryGrid& g, const Field<double>& f, const char* what) {
  const auto why = core::collective_failure(FieldOps::finite(f), what, g.communicator());
  if (!why.empty()) throw std::runtime_error(why);
}

template <class Exec>
bool positive_temperature(CV<Exec> T) {
  if (T.extent(0) == 0) return true;
  Index bad = 0;
  const Exec exec;
  Kokkos::parallel_reduce("joint positive temperature", Range<Exec>(exec, 0, T.extent(0)),
      KOKKOS_LAMBDA(Index c, Index& count) { if (!Kokkos::isfinite(T(c)) || T(c) <= 0.0) ++count; },
      bad);
  return bad == 0;
}

template <class Exec>
void reconstruct(CV<Exec> f, CV<Exec> psi, CV<Exec> T, View<Exec> rho, PoreConstitutive law) {
  if (rho.extent(0) == 0) return;
  const Exec exec;
  Kokkos::parallel_for("joint raw mixture", Range<Exec>(exec, 0, rho.extent(0)),
      KOKKOS_LAMBDA(Index c) {
        rho(c) = gen::evaluate_law(f(c), psi(c), local_temperature(T(c), law),
                                   law.params, law.omega()).rho;
      });
}

template <class Exec>
void prepare_heat(CV<Exec> f, CV<Exec> psi, CV<Exec> increment, View<Exec> phi_new,
                  View<Exec> psi_new, View<Exec> conductivity, View<Exec> latent,
                  PoreConstitutive law, double dt) {
  const auto n = f.extent(0);
  if (n == 0) return;
  const auto& p = law.params;
  const double alpha = p.evap_enthalpy * p.xi * p.rhos_tilde;
  const Exec exec;
  Kokkos::parallel_for("joint accepted Newton trial and heat load", Range<Exec>(exec, 0, n),
      KOKKOS_LAMBDA(Index c) {
        const double phi = f(c) + increment(c);
        phi_new(c) = phi;
        psi_new(c) = psi(c) + increment(n + c);
        conductivity(c) = law.conductivity(phi);
        latent(c) = alpha * (phi - f(c)) / dt;
      });
}

template <class Exec>
void fixed_conductivity(CV<Exec> phi, View<Exec> k, PoreConstitutive law) {
  if (k.extent(0) == 0) return;
  const Exec exec;
  Kokkos::parallel_for("joint initial conductivity", Range<Exec>(exec, 0, k.extent(0)),
      KOKKOS_LAMBDA(Index c) { k(c) = law.conductivity(phi(c)); });
}

template <class Exec>
void equilibrium_potential(CV<Exec> T, View<Exec> psi, PoreConstitutive law) {
  if (psi.extent(0) == 0) return;
  const Exec exec;
  Kokkos::parallel_for("joint initial potential", Range<Exec>(exec, 0, psi.extent(0)),
      KOKKOS_LAMBDA(Index c) { psi(c) = law.psi_eq(T(c)); });
}

template <class Exec>
std::pair<double, double> conductivity_range(CV<Exec> k, void* opaque) {
  Kokkos::MinMaxScalar<double> local;
  local.min_val = std::numeric_limits<double>::infinity();
  local.max_val = -std::numeric_limits<double>::infinity();
  if (k.extent(0) > 0) {
    const Exec exec;
    Kokkos::parallel_reduce("joint heat conductivity extremes", Range<Exec>(exec, 0, k.extent(0)),
        KOKKOS_LAMBDA(Index c, Kokkos::MinMaxScalar<double>& s) {
          if (k(c) < s.min_val) s.min_val = k(c);
          if (k(c) > s.max_val) s.max_val = k(c);
        }, Kokkos::MinMax<double>(local));
  }
  const double packed[2] = {local.min_val, -local.max_val};
  double reduced[2]{};
  const auto comm = core::to_mpi_comm(opaque);  // Opaque MPI handle.
  MPI_Allreduce(packed, reduced, 2, MPI_DOUBLE, MPI_MIN, comm);
  return {reduced[0], -reduced[1]};
}

enum BudgetSlot : int { Flux, Capacity, Phase, History, Latent, BottomHeat, TopHeat, Count };
template <class Exec>
struct Budgets {
  using value_type = double[];
  int value_count = Count;
  CV<Exec> f_old, psi_old, T_old, T_history, f, psi, T, inc, k, latent;
  PoreConstitutive law;
  double dt, bot, top, tb, tt, dv, area_over_h;
  int nx, y0, ny;
  Index n;

  KOKKOS_INLINE_FUNCTION void operator()(Index c, double* sum) const {
    const auto ta = T_old(c);
    const auto td = local_temperature(ta, law);
    const auto q = gen::evaluate_law(f(c), psi(c), td, law.params, law.omega());
    const auto old = gen::evaluate_law(f_old(c), psi_old(c), td, law.params, law.omega());
    const int j = y0 + static_cast<int>(c / nx);
    if (j == 0) {
      sum[Flux] += 2 * q.m * (psi(c) - bot) * area_over_h;
      sum[BottomHeat] += 2 * k(c) * (T(c) - tb) * area_over_h;
    }
    if (j + 1 == ny) {
      sum[Flux] += 2 * q.m * (psi(c) - top) * area_over_h;
      sum[TopHeat] += 2 * k(c) * (T(c) - tt) * area_over_h;
    }
    sum[Capacity] += old.C * inc(n + c) / dt * dv;
    sum[Phase] += q.L * inc(c) / dt * dv;
    sum[History] += q.theta * (ta - T_history(c)) / dt * dv;
    sum[Latent] += latent(c) * dv;
  }
};

template <class Exec>
struct InitialFlux {
  using value_type = double[];
  int value_count = 2;
  CV<Exec> T, k;
  double bottom, top, factor;
  int nx, y0, ny;
  KOKKOS_INLINE_FUNCTION void operator()(Index c, double* sum) const {
    const int y = y0 + static_cast<int>(c / nx);
    if (y == 0) sum[0] += factor * k(c) * (T(c) - bottom);
    if (y + 1 == ny) sum[1] += factor * k(c) * (T(c) - top);
  }
};

template <class Exec>
struct Moments {
  using value_type = double[];
  int value_count = 4;
  CV<Exec> phi;
  int nx, y0;
  double x_origin, y_origin, hx, hy;
  KOKKOS_INLINE_FUNCTION void operator()(Index c, double* sum) const {
    const double f = phi(c);
    const double w = Kokkos::max(0.5 - f, 0.0);
    sum[0] += w;
    sum[1] += w * (x_origin + (static_cast<double>(c % nx) + 0.5) * hx);
    sum[2] += w * (y_origin + (static_cast<double>(y0 + c / nx) + 0.5) * hy);
    if (f < 0.5) sum[3] += hx * hy;
  }
};

template <class Exec, std::size_t N, class Kernel>
std::array<double, N> global_reduction(const core::BoundaryGrid& g, Index count,
                                       const char* label, const Kernel& k) {
  std::array<double, N> local{}, total{};
  if (count > 0) {
    const Exec exec;
    Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged> sums(local.data(), local.size());
    Kokkos::parallel_reduce(label, Range<Exec>(exec, 0, count), k, sums);
  }
  const auto comm = core::to_mpi_comm(g.communicator());  // Opaque MPI handle.
  MPI_Allreduce(local.data(), total.data(), static_cast<int>(N), MPI_DOUBLE, MPI_SUM, comm);
  return total;
}

void merge(time::BoundaryPoreProfile& a, const time::BoundaryPoreProfile& p) {
  a.steps += p.steps;
  a.step_total += p.step_total;
  a.entry += p.entry;
  a.initial_residual += p.initial_residual;
  a.linearize += p.linearize;
  a.krylov += p.krylov;
  a.line_search += p.line_search;
  a.heat += p.heat;
  a.reconstruction += p.reconstruction;
  a.budgets += p.budgets;
  a.commit += p.commit;
  a.newton_iterations += p.newton_iterations;
  a.krylov_iterations += p.krylov_iterations;
  a.residual_evaluations += p.residual_evaluations;
  a.jacobian_actions += p.jacobian_actions;
  a.preconditioner_applications += p.preconditioner_applications;
  a.schur_iterations += p.schur_iterations;
  a.schur_cap_hits += p.schur_cap_hits;
  a.heat_iterations += p.heat_iterations;
  a.heat_setup_count += p.heat_setup_count;
  a.line_search_evaluations += p.line_search_evaluations;
  a.halo_exchanges += p.halo_exchanges;
  a.fgmres_restarts += p.fgmres_restarts;
  a.fgmres_true_residual_checks += p.fgmres_true_residual_checks;
}
}  // namespace

template <class Exec>
BoundaryPoreDriver<Exec>::BoundaryPoreDriver(time::BoundaryPoreSolver& s)
    : op_(s.grid_, s.model_, s.step_, s.device_transport()),
      gmres_({s.grid_.nx(), s.grid_.local_ny(), 2},
             std::min(s.step_.krylov_restart, s.step_.krylov_max_iter),
             s.grid_.communicator()),
      transform_(s.grid_, fft::RealBasis::CosineII, fft::RealBasis::SineII,
                 is_device_exec_v<Exec> ? ExecutionKind::Device : ExecutionKind::Host,
                 s.device_transport()),
      increment_(slab<Exec>(s.grid_, "joint increment", 2)),
      residual_(slab<Exec>(s.grid_, "joint residual", 2)),
      rhs_(slab<Exec>(s.grid_, "joint rhs", 2)),
      correction_(slab<Exec>(s.grid_, "joint correction", 2)),
      trial_(slab<Exec>(s.grid_, "joint line search trial", 2)),
      trial_residual_(slab<Exec>(s.grid_, "joint line search residual", 2)),
      phi_(slab<Exec>(s.grid_, "joint trial phi")),
      psi_(slab<Exec>(s.grid_, "joint trial psi")),
      temperature_(slab<Exec>(s.grid_, "joint trial temperature")),
      rho_(slab<Exec>(s.grid_, "joint raw rho")),
      k_(slab<Exec>(s.grid_, "joint heat conductivity")),
      latent_(slab<Exec>(s.grid_, "joint latent source")),
      heat_(s.grid_, faces(s.step_), initial_k<Exec>(s.grid_, s.model_.params().kappa_s),
            s.device_transport()) {}

template <class Exec>
void BoundaryPoreDriver<Exec>::check_accepted(const time::BoundaryPoreSolver& s) {
  core::collective_guard(s.grid_.communicator(), "joint accepted fields", [&] {
    for (const auto* f : {&s.phi_, &s.psi_, &s.T_, &s.rho_, &s.phi_old_, &s.psi_old_, &s.T_old_})
      FieldAccess::check<Exec>(*f);
  });
}

template <class Exec>
void BoundaryPoreDriver<Exec>::import_state(time::BoundaryPoreSolver& s,
                                            const time::BoundaryPoreState& st) {
  check_accepted(s);
  phi_.copy_from(st.phi);
  psi_.copy_from(st.psi);
  temperature_.copy_from(st.temperature);
  reconstruct<Exec>(FieldAccess::view<Exec>(phi_, true), FieldAccess::view<Exec>(psi_, true),
                    FieldAccess::view<Exec>(temperature_, true),
                    FieldAccess::view<Exec>(rho_, false), {s.model_.params()});
  FieldAccess::mark_written<Exec>(rho_);
  validate(s.grid_, rho_, "nonfinite restored raw concentration");
  s.phi_.copy_from(phi_);
  s.psi_.copy_from(psi_);
  s.T_.copy_from(temperature_);
  s.rho_.copy_from(rho_);
  s.phi_old_.copy_from(st.phi_history);
  s.psi_old_.copy_from(st.psi_history);
  s.T_old_.copy_from(st.temperature_history);
  s.time_ = st.time;
}

template <class Exec>
time::BoundaryPoreInitialHeat BoundaryPoreDriver<Exec>::prepare(
    time::BoundaryPoreSolver& s, const time::BoundaryPoreState* seed,
    const time::BoundaryPoreInitialObserver& observe) {
  check_accepted(s);
  const auto& g = s.grid_;
  const auto& p = s.step_;
  const PoreConstitutive law{s.model_.params()};
  if (seed) phi_.copy_from(seed->phi);
  const auto f = FieldAccess::view<Exec>(seed ? phi_ : s.phi_, true);
  fixed_conductivity<Exec>(f, FieldAccess::view<Exec>(k_, false), law);
  FieldAccess::mark_written<Exec>(k_);
  FieldOps::fill(latent_, 0.0);
  heat_.set_conductivity(k_);
  const auto [lo, hi] = conductivity_range<Exec>(FieldAccess::view<Exec>(k_, true), g.communicator());
  const auto result = heat_.solve(latent_, temperature_, p.max_iter, p.rtol, p.atol,
      [&](const auto& in, auto& out) { transform_.apply_inverse_unchecked(in, out, 0.0, 0.5 * (lo + hi)); });
  const auto T = FieldAccess::view<Exec>(temperature_, true);
  const auto why = core::collective_failure(positive_temperature<Exec>(T),
                                            "invalid prepared temperature",
                                            g.communicator());
  if (!why.empty()) throw std::runtime_error(why);
  equilibrium_potential<Exec>(T, FieldAccess::view<Exec>(psi_, false), law);
  FieldAccess::mark_written<Exec>(psi_);
  validate(g, psi_, "nonfinite prepared potential");
  reconstruct<Exec>(f, FieldAccess::view<Exec>(psi_, true), T, FieldAccess::view<Exec>(rho_, false), law);
  FieldAccess::mark_written<Exec>(rho_);
  validate(g, rho_, "nonfinite prepared concentration");
  const auto fluxes = global_reduction<Exec, 2>(g, s.phi_.size(), "joint initial heat flux",
      InitialFlux<Exec>{2, T, FieldAccess::view<Exec>(k_, true), p.t_bottom, p.t_top,
                        2 * g.hx() / g.hy(), g.nx(), g.local_y0(), g.ny()});
  if (!std::isfinite(fluxes[0]) || !std::isfinite(fluxes[1]))
    throw std::runtime_error("JointTest6: nonfinite initial heat flux");
  if (seed && observe) {
    Field<double> temperature("prepared temperature", g.nx(), g.local_ny());
    Field<double> potential("prepared potential", g.nx(), g.local_ny());
    temperature.copy_from(temperature_);
    potential.copy_from(psi_);
    observe("after_steady_heat", seed->phi, temperature, seed->psi);
    observe("after_potential_update", seed->phi, temperature, potential);
  }
  if (seed) {
    s.phi_.copy_from(phi_);
    s.phi_old_.copy_from(phi_);
    s.T_old_.copy_from(seed->temperature);
    s.time_ = 0.0;
  }
  s.T_.copy_from(temperature_);
  s.psi_.copy_from(psi_);
  s.psi_old_.copy_from(psi_);
  s.rho_.copy_from(rho_);
  return {result.iterations, result.residual, fluxes[0], fluxes[1]};
}

template <class Exec>
std::array<double, 4> BoundaryPoreDriver<Exec>::moments(const time::BoundaryPoreSolver& s) const {
  const auto& g = s.grid_;
  return global_reduction<Exec, 4>(g, s.phi_.size(), "joint pore contour",
      Moments<Exec>{4, FieldAccess::view<Exec>(s.phi_, true), g.nx(), g.local_y0(),
                    g.x_origin(), g.y_origin(), g.hx(), g.hy()});
}

template <class Exec>
void BoundaryPoreDriver<Exec>::step(time::BoundaryPoreSolver& s) {
  const auto start = MPI_Wtime();
  auto t0 = start;
  time::BoundaryPoreProfile prof;
  const auto& g = s.grid_;
  const auto& p = s.step_;
  const PoreConstitutive law{s.model_.params()};
  check_accepted(s);
  op_.begin(s.phi_, s.psi_, s.T_, s.T_old_, p.dt);
  FieldOps::fill(increment_, 0.0);
  prof.entry = MPI_Wtime() - t0;

  core::NewtonKrylovParams nk_params;
  nk_params.max_iter = p.newton_max_iter;
  nk_params.rtol = p.newton_rtol;
  nk_params.atol = p.newton_atol;
  nk_params.line_search_max_backtracks = p.line_search_max_backtracks;
  nk_params.armijo_c1 = kArmijo;
  nk_params.label = "JointTest6";

  core::NewtonKrylovWorkspace<Field<double>> nk_ws{
      &residual_, &rhs_, &correction_, &trial_, &trial_residual_};

  core::NewtonKrylovCallbacks callbacks{
      [&](const Field<double>& u, Field<double>& out) { op_.residual(u, out); },
      [&](const Field<double>& u) { op_.linearize(u); },
      [&](const Field<double>& v, Field<double>& out) { op_.jacobian_unchecked(v, out); },
      [&](const Field<double>& v, Field<double>& out) { op_.precondition(v, out); },
      [&](const Field<double>& r) { return op_.norms(r); },
      [&](const auto& jac, const auto& prec, const Field<double>& rhs, Field<double>& corr) {
        core::FlexibleGmresStats st;
        const int it = gmres_.solve(
            jac, prec, rhs, corr,
            {p.krylov_restart, p.krylov_max_iter, p.krylov_rtol, p.fgmres_cgs2}, &st);
        prof.fgmres_restarts += st.restarts;
        prof.fgmres_true_residual_checks += st.true_residual_checks;
        return it;
      },
      [&](Field<double>& y, double alpha, const Field<double>& x) { FieldOps::axpy(y, alpha, x); },
      [&](const Field<double>& src, Field<double>& dst) { FieldOps::combine(dst, src, 0.0); }};

  const core::NewtonKrylovStats nk_stats =
      core::newton_krylov_solve(nk_params, increment_, nk_ws, callbacks);
  prof.initial_residual = nk_stats.initial_residual_time;
  prof.linearize = nk_stats.linearize_time;
  prof.krylov = nk_stats.krylov_time;
  prof.line_search = nk_stats.line_search_time;
  prof.line_search_evaluations = nk_stats.line_search_evaluations;
  const int newton = nk_stats.newton_iterations;
  const int krylov = nk_stats.krylov_iterations;
  const auto norms = nk_stats.final_norms;

  t0 = MPI_Wtime();
  prepare_heat<Exec>(FieldAccess::view<Exec>(s.phi_, true), FieldAccess::view<Exec>(s.psi_, true),
                     FieldAccess::view<Exec>(increment_, true), FieldAccess::view<Exec>(phi_, false),
                     FieldAccess::view<Exec>(psi_, false), FieldAccess::view<Exec>(k_, false),
                     FieldAccess::view<Exec>(latent_, false), law, p.dt);
  for (auto* f : {&phi_, &psi_, &k_, &latent_}) FieldAccess::mark_written<Exec>(*f);
  validate(g, phi_, "nonfinite post-Newton phase");
  validate(g, psi_, "nonfinite post-Newton potential");
  heat_.set_conductivity(k_);
  const auto kr = conductivity_range<Exec>(FieldAccess::view<Exec>(k_, true), g.communicator());
  const double k0 = 0.5 * (kr.first + kr.second);
  const auto heat = heat_.solve(latent_, temperature_, p.max_iter, p.rtol, p.atol,
      [&](const auto& in, auto& out) { transform_.apply_inverse_unchecked(in, out, 0.0, k0); });
  const auto t_error = core::collective_failure(
      positive_temperature<Exec>(FieldAccess::view<Exec>(temperature_, true)),
      "nonpositive or nonfinite post-heat T", g.communicator());
  if (!t_error.empty()) throw std::runtime_error(t_error);
  prof.heat = MPI_Wtime() - t0;
  t0 = MPI_Wtime();
  reconstruct<Exec>(FieldAccess::view<Exec>(phi_, true), FieldAccess::view<Exec>(psi_, true),
                    FieldAccess::view<Exec>(temperature_, true),
                    FieldAccess::view<Exec>(rho_, false), law);
  FieldAccess::mark_written<Exec>(rho_);
  validate(g, rho_, "nonfinite reconstructed rho");
  prof.reconstruction = MPI_Wtime() - t0;

  t0 = MPI_Wtime();
  const auto n = phi_.size();
  const auto total = global_reduction<Exec, Count>(g, n, "joint physical budgets",
      Budgets<Exec>{Count, FieldAccess::view<Exec>(s.phi_, true), FieldAccess::view<Exec>(s.psi_, true),
                    FieldAccess::view<Exec>(s.T_, true), FieldAccess::view<Exec>(s.T_old_, true),
                    FieldAccess::view<Exec>(phi_, true), FieldAccess::view<Exec>(psi_, true),
                    FieldAccess::view<Exec>(temperature_, true), FieldAccess::view<Exec>(increment_, true),
                    FieldAccess::view<Exec>(k_, true), FieldAccess::view<Exec>(latent_, true),
                    law, p.dt, s.model_.psi_eq(p.t_bottom), s.model_.psi_eq(p.t_top),
                    p.t_bottom, p.t_top, g.cell_measure(), g.hx() / g.hy(),
                    g.nx(), g.local_y0(), g.ny(), n});
  if (!std::isfinite(s.time_ + p.dt) ||
      !std::all_of(total.begin(), total.end(), [](double v) { return std::isfinite(v); }))
    throw std::runtime_error("JointTest6: nonfinite clock or budget");
  prof.budgets = MPI_Wtime() - t0;

  t0 = MPI_Wtime();
  const Exec exec;
  copy_real<Exec>(exec, s.phi_, s.phi_old_);
  copy_real<Exec>(exec, s.psi_, s.psi_old_);
  copy_real<Exec>(exec, s.T_, s.T_old_);
  copy_real<Exec>(exec, phi_, s.phi_);
  copy_real<Exec>(exec, psi_, s.psi_);
  copy_real<Exec>(exec, temperature_, s.T_);
  copy_real<Exec>(exec, rho_, s.rho_);
  s.time_ += p.dt;
  s.phi_residual_ = norms.first;
  s.psi_residual_ = norms.second;
  s.T_residual_ = heat.residual;
  s.latent_integral_ = total[Latent];
  s.heat_out_bottom_ = total[BottomHeat];
  s.heat_out_top_ = total[TopHeat];
  s.thermal_balance_error_ = total[Latent] - total[BottomHeat] - total[TopHeat];
  s.potential_flux_out_ = total[Flux];
  s.potential_capacity_term_ = total[Capacity];
  s.potential_phase_source_ = total[Phase];
  s.potential_thermal_source_ = total[History];
  s.potential_reservoir_budget_ = total[Flux] + total[Capacity] + total[Phase] + total[History];
  s.newton_iterations_ = newton;
  s.krylov_iterations_ = krylov;
  prof.commit = MPI_Wtime() - t0;
  prof.steps = 1;
  prof.step_total = MPI_Wtime() - start;
  prof.newton_iterations = newton;
  prof.krylov_iterations = krylov;
  prof.residual_evaluations = op_.stats().residual_evaluations;
  prof.jacobian_actions = op_.stats().jacobian_actions;
  prof.preconditioner_applications = op_.stats().preconditioner_applications;
  prof.schur_iterations = op_.stats().schur_iterations;
  prof.schur_cap_hits = op_.stats().schur_cap_hits;
  prof.heat_iterations = heat.iterations;
  prof.halo_exchanges = op_.stats().halo_exchanges;
  merge(s.profile_, prof);
}

std::unique_ptr<BoundaryPoreDriverBase> make_boundary_pore_driver(
    ExecutionKind exec, time::BoundaryPoreSolver& solver) {
  return dispatch_exec(exec, [&](auto tag) -> std::unique_ptr<BoundaryPoreDriverBase> {
    using Exec = typename decltype(tag)::type;
    return std::make_unique<BoundaryPoreDriver<Exec>>(solver);
  });
}

template class BoundaryPoreDriver<HostExec>;
#ifdef ALOUETTE_HAVE_GPU
template class BoundaryPoreDriver<DeviceExec>;
#endif
}  // namespace alouette::detail
