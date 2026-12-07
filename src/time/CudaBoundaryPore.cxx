// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file CudaBoundaryPore.cxx
 * \brief Transactional resident joint Newton, steady heat and raw-rho schedule.
 * \author Tommaso Barani
 */
#include "CudaBoundaryPore.h"
#include "../models/CudaPoreConstitutive.h"
#include "alouette/core/Collective.h"
#include "../core/MpiComm.h"
#include "pore_test6_generated.h"

#include <algorithm>
#include <cmath>
#include <mpi.h>
#include <sstream>
#include <stdexcept>

namespace alouette::detail {
namespace {
namespace gen = time::test6_generated;
using View = Kokkos::View<double*, Kokkos::CudaSpace>;
using CV = View::const_type;
using Index = std::size_t;
using Range = Kokkos::RangePolicy<Kokkos::Cuda, Kokkos::IndexType<Index>>;
constexpr double kArmijo = 1e-4;

Field<double> slab(const core::BoundaryGrid& g, const char* name, int nz = 1) {
  return Field<double>(name, g.nx(), g.local_ny(), nz, FieldResidency::Cuda);
}

Field<double> initial_k(const core::BoundaryGrid& g, double k) {
  auto f = slab(g, "joint heat seed k");
  FieldOps::fill(f, k);
  return f;
}

thermal::BoundaryData faces(const time::BoundaryPoreStepParams& p) {
  return {thermal::FaceKind::Insulated, thermal::FaceKind::Dirichlet, 0, 0, p.t_bottom, p.t_top};
}

KOKKOS_INLINE_FUNCTION gen::TemperatureData local_temperature(double t, const CudaPoreConstitutive& law) {
  return {t, law.rho_vap_eq(t), law.psi_eq(t)};
}

void validate(const core::BoundaryGrid& g, const Field<double>& f, const char* what) {
  const auto why = core::collective_failure(FieldOps::finite(f), what, g.communicator());
  if (!why.empty()) throw std::runtime_error(why);
}

bool positive_temperature(CV T) {
  Index bad = 0;
  Kokkos::parallel_reduce("joint positive temperature", Range(0, T.extent(0)),
      KOKKOS_LAMBDA(Index c, Index& count) { if (!Kokkos::isfinite(T(c)) || T(c) <= 0) ++count; }, bad);
  return bad == 0;
}

void reconstruct(CV f, CV psi, CV T, View rho, CudaPoreConstitutive law) {
  const Kokkos::Cuda exec;
  Kokkos::parallel_for("joint raw mixture", Range(exec, 0, rho.extent(0)),
      KOKKOS_LAMBDA(Index c) {
        rho(c) = gen::evaluate_law(f(c), psi(c), local_temperature(T(c), law),
                                   law.params, law.omega()).rho;
      });
  exec.fence();
}

void prepare_heat(CV f, CV psi, CV increment, View phi_new, View psi_new,
                  View conductivity, View latent, CudaPoreConstitutive law, double dt) {
  const auto n = f.extent(0);
  const auto& p = law.params;
  const double alpha = p.evap_enthalpy * p.xi * p.rhos_tilde;
  const Kokkos::Cuda exec;
  Kokkos::parallel_for("joint accepted Newton trial and heat load", Range(exec, 0, n),
      KOKKOS_LAMBDA(Index c) {
        const double phi = f(c) + increment(c);
        phi_new(c) = phi;
        psi_new(c) = psi(c) + increment(n + c);
        conductivity(c) = law.conductivity(phi);
        latent(c) = alpha * (phi - f(c)) / dt;
      });
  exec.fence();
}

void fixed_conductivity(CV phi, View k, CudaPoreConstitutive law) {
  const Kokkos::Cuda exec;
  Kokkos::parallel_for("joint initial conductivity", Range(exec, 0, k.extent(0)),
      KOKKOS_LAMBDA(Index c) { k(c) = law.conductivity(phi(c)); });
  exec.fence();
}

void equilibrium_potential(CV T, View psi, CudaPoreConstitutive law) {
  const Kokkos::Cuda exec;
  Kokkos::parallel_for("joint initial potential", Range(exec, 0, psi.extent(0)),
      KOKKOS_LAMBDA(Index c) { psi(c) = law.psi_eq(T(c)); });
  exec.fence();
}

std::pair<double, double> conductivity_range(CV k, void* opaque) {
  Kokkos::MinMaxScalar<double> local;
  Kokkos::parallel_reduce("joint heat conductivity extremes", Range(0, k.extent(0)),
      KOKKOS_LAMBDA(Index c, Kokkos::MinMaxScalar<double>& s) {
        if (k(c) < s.min_val) s.min_val = k(c);
        if (k(c) > s.max_val) s.max_val = k(c);
      }, Kokkos::MinMax<double>(local));
  double lo = 0.0, hi = 0.0;
  const auto comm = core::to_mpi_comm(opaque);  // Opaque MPI handle.
  MPI_Allreduce(&local.min_val, &lo, 1, MPI_DOUBLE, MPI_MIN, comm);
  MPI_Allreduce(&local.max_val, &hi, 1, MPI_DOUBLE, MPI_MAX, comm);
  return {lo, hi};
}

enum BudgetSlot : int { Flux, Capacity, Phase, History, Latent, BottomHeat, TopHeat, Count };
struct Budgets {
  using value_type = double[];
  int value_count = Count;
  CV f_old, psi_old, T_old, T_history, f, psi, T, inc, k, latent;
  CudaPoreConstitutive law;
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

struct InitialFlux {
  using value_type = double[];
  int value_count = 2;
  CV T, k;
  double bottom, top, factor;
  int nx, y0, ny;
  KOKKOS_INLINE_FUNCTION void operator()(Index c, double* sum) const {
    const int y = y0 + static_cast<int>(c / nx);
    if (y == 0) sum[0] += factor * k(c) * (T(c) - bottom);
    if (y + 1 == ny) sum[1] += factor * k(c) * (T(c) - top);
  }
};

struct Moments {
  using value_type = double[];
  int value_count = 4;
  CV phi;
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

template<std::size_t N, class Kernel>
std::array<double, N> global_reduction(const core::BoundaryGrid& g, Index count,
                                      const char* label, const Kernel& k) {
  std::array<double, N> local{}, total{};
  Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged> sums(local.data(), local.size());
  Kokkos::parallel_reduce(label, Range(0, count), k, sums);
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
  a.line_search_evaluations += p.line_search_evaluations;
  a.halo_exchanges += p.halo_exchanges;
  a.fgmres_restarts += p.fgmres_restarts;
  a.fgmres_true_residual_checks += p.fgmres_true_residual_checks;
}
}  // namespace

CudaBoundaryPore::CudaBoundaryPore(time::BoundaryPoreSolver& s)
    : op_(s.grid_, s.model_, s.step_),
      gmres_({s.grid_.nx(), s.grid_.local_ny(), 2}, std::min(s.step_.krylov_restart,
          s.step_.krylov_max_iter), s.grid_.communicator()),
      transform_(s.grid_, fft::RealBasis::CosineII, fft::RealBasis::SineII),
      increment_(slab(s.grid_, "joint increment", 2)), residual_(slab(s.grid_, "joint residual", 2)),
      rhs_(slab(s.grid_, "joint rhs", 2)), correction_(slab(s.grid_, "joint correction", 2)),
      trial_(slab(s.grid_, "joint line search trial", 2)),
      trial_residual_(slab(s.grid_, "joint line search residual", 2)),
      phi_(slab(s.grid_, "joint trial phi")), psi_(slab(s.grid_, "joint trial psi")),
      temperature_(slab(s.grid_, "joint trial temperature")), rho_(slab(s.grid_, "joint raw rho")),
      k_(slab(s.grid_, "joint heat conductivity")), latent_(slab(s.grid_, "joint latent source")),
      heat_(s.grid_, faces(s.step_), initial_k(s.grid_, s.model_.params().kappa_s)) {}

void CudaBoundaryPore::check_accepted(const time::BoundaryPoreSolver& s) {
  core::collective_guard(s.grid_.communicator(), "CUDA joint accepted fields", [&] {
    for (const auto* f : {&s.phi_, &s.psi_, &s.T_, &s.rho_, &s.phi_old_, &s.psi_old_, &s.T_old_})
      FieldOps::check(*f);
  });
}

void CudaBoundaryPore::import_state(time::BoundaryPoreSolver& s, const time::BoundaryPoreState& st) {
  check_accepted(s);
  phi_.copy_from(st.phi);
  psi_.copy_from(st.psi);
  temperature_.copy_from(st.temperature);
  reconstruct(FieldOps::view(phi_, true), FieldOps::view(psi_, true), FieldOps::view(temperature_, true),
              FieldOps::view(rho_, false), {s.model_.params()});
  FieldOps::device_written(rho_);
  validate(s.grid_, rho_, "nonfinite CUDA restored raw concentration");
  s.phi_.copy_from(phi_);
  s.psi_.copy_from(psi_);
  s.T_.copy_from(temperature_);
  s.rho_.copy_from(rho_);
  s.phi_old_.copy_from(st.phi_history);
  s.psi_old_.copy_from(st.psi_history);
  s.T_old_.copy_from(st.temperature_history);
  s.time_ = st.time;
}

time::BoundaryPoreInitialHeat CudaBoundaryPore::prepare(time::BoundaryPoreSolver& s,
    const time::BoundaryPoreState* seed, const time::BoundaryPoreInitialObserver& observe) {
  check_accepted(s);
  const auto& g = s.grid_;
  const auto& p = s.step_;
  const CudaPoreConstitutive law{s.model_.params()};
  if (seed) phi_.copy_from(seed->phi);
  const auto f = FieldOps::view(seed ? phi_ : s.phi_, true);
  fixed_conductivity(f, FieldOps::view(k_, false), law);
  FieldOps::device_written(k_);
  FieldOps::fill(latent_, 0.0);
  heat_.set_conductivity(k_);
  const auto [lo, hi] = conductivity_range(FieldOps::view(k_, true), g.communicator());
  const auto result = heat_.solve(latent_, temperature_, p.max_iter, p.rtol, p.atol,
      [&](const auto& in, auto& out) { transform_.apply_inverse(in, out, 0.0, 0.5 * (lo + hi)); });
  const auto T = FieldOps::view(temperature_, true);
  const auto why = core::collective_failure(positive_temperature(T), "invalid prepared CUDA temperature",
                                            g.communicator());
  if (!why.empty()) throw std::runtime_error(why);
  equilibrium_potential(T, FieldOps::view(psi_, false), law);
  FieldOps::device_written(psi_);
  validate(g, psi_, "nonfinite prepared CUDA potential");
  reconstruct(f, FieldOps::view(psi_, true), T, FieldOps::view(rho_, false), law);
  FieldOps::device_written(rho_);
  validate(g, rho_, "nonfinite prepared CUDA concentration");
  const auto fluxes = global_reduction<2>(g, s.phi_.size(), "joint initial heat flux",
      InitialFlux{2, T, FieldOps::view(k_, true), p.t_bottom, p.t_top, 2 * g.hx() / g.hy(),
                  g.nx(), g.local_y0(), g.ny()});
  if (!std::isfinite(fluxes[0]) || !std::isfinite(fluxes[1]))
    throw std::runtime_error("CUDA JointTest6: nonfinite initial heat flux");
  if (seed && observe) {
    Field<double> temperature("prepared CUDA temperature", g.nx(), g.local_ny());
    Field<double> potential("prepared CUDA potential", g.nx(), g.local_ny());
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

std::array<double, 4> CudaBoundaryPore::moments(const time::BoundaryPoreSolver& s) {
  const auto& g = s.grid_;
  return global_reduction<4>(g, s.phi_.size(), "joint pore contour",
      Moments{4, FieldOps::view(s.phi_, true), g.nx(), g.local_y0(),
              g.x_origin(), g.y_origin(), g.hx(), g.hy()});
}

void CudaBoundaryPore::step(time::BoundaryPoreSolver& s) {
  const auto start = MPI_Wtime();
  auto t0 = start;
  time::BoundaryPoreProfile prof;
  const auto& g = s.grid_;
  const auto& p = s.step_;
  const CudaPoreConstitutive law{s.model_.params()};
  check_accepted(s);
  op_.begin(s.phi_, s.psi_, s.T_, s.T_old_, p.dt);
  FieldOps::fill(increment_, 0.0);
  prof.entry = MPI_Wtime() - t0;
  t0 = MPI_Wtime();
  op_.residual(increment_, residual_);
  auto norms = op_.norms(residual_);
  prof.initial_residual = MPI_Wtime() - t0;
  const double fstop = p.newton_atol + p.newton_rtol * norms.first;
  const double qstop = p.newton_atol + p.newton_rtol * norms.second;
  auto merit = [&](const auto& n) { return std::hypot(n.first / fstop, n.second / qstop); };
  auto converged = [&] { return norms.first <= fstop && norms.second <= qstop; };
  int newton = 0, krylov = 0;
  for (; newton < p.newton_max_iter && !converged(); ++newton) {
    t0 = MPI_Wtime();
    op_.linearize(increment_);
    prof.linearize += MPI_Wtime() - t0;
    FieldOps::fill(rhs_, 0);
    FieldOps::axpy(rhs_, -1.0, residual_);
    core::FlexibleGmresStats st;
    t0 = MPI_Wtime();
    krylov += gmres_.solve([&](const auto& v, auto& out) { op_.jacobian(v, out); },
                            [&](const auto& v, auto& out) { op_.precondition(v, out); },
                            rhs_, correction_, {p.krylov_restart, p.krylov_max_iter, p.krylov_rtol,
                                                p.fgmres_cgs2}, &st);
    prof.krylov += MPI_Wtime() - t0;
    prof.fgmres_restarts += st.restarts;
    prof.fgmres_true_residual_checks += st.true_residual_checks;
    double alpha = 1.0;
    bool accepted = false;
    t0 = MPI_Wtime();
    for (int bt = 0; bt <= p.line_search_max_backtracks; ++bt) {
      FieldOps::combine(trial_, increment_, 0.0);
      FieldOps::axpy(trial_, alpha, correction_);
      op_.residual(trial_, trial_residual_);
      ++prof.line_search_evaluations;
      const auto next = op_.norms(trial_residual_);
      if (merit(next) <= (1.0 - kArmijo * alpha) * merit(norms)) {
        std::swap(increment_, trial_);
        std::swap(residual_, trial_residual_);
        norms = next;
        accepted = true;
        break;
      }
      alpha *= 0.5;
    }
    prof.line_search += MPI_Wtime() - t0;
    if (!accepted) {
      std::ostringstream msg;
      msg << "CUDA JointTest6: Armijo line search exhausted at Newton " << newton
          << " with normalized residuals " << norms.first << ',' << norms.second;
      throw std::runtime_error(msg.str());
    }
  }
  if (!converged()) throw std::runtime_error("CUDA JointTest6: Newton iteration cap exhausted");

  t0 = MPI_Wtime();
  prepare_heat(FieldOps::view(s.phi_, true), FieldOps::view(s.psi_, true),
               FieldOps::view(increment_, true), FieldOps::view(phi_, false), FieldOps::view(psi_, false),
               FieldOps::view(k_, false), FieldOps::view(latent_, false), law, p.dt);
  for (auto* f : {&phi_, &psi_, &k_, &latent_}) FieldOps::device_written(*f);
  validate(g, phi_, "nonfinite CUDA post-Newton phase");
  validate(g, psi_, "nonfinite CUDA post-Newton potential");
  heat_.set_conductivity(k_);
  const auto kr = conductivity_range(FieldOps::view(k_, true), g.communicator());
  const double k0 = 0.5 * (kr.first + kr.second);
  const auto heat = heat_.solve(latent_, temperature_, p.max_iter, p.rtol, p.atol,
      [&](const auto& in, auto& out) { transform_.apply_inverse(in, out, 0.0, k0); });
  const auto t_error = core::collective_failure(positive_temperature(FieldOps::view(temperature_, true)),
                                               "nonpositive or nonfinite CUDA post-heat T", g.communicator());
  if (!t_error.empty()) throw std::runtime_error(t_error);
  prof.heat = MPI_Wtime() - t0;
  t0 = MPI_Wtime();
  reconstruct(FieldOps::view(phi_, true), FieldOps::view(psi_, true), FieldOps::view(temperature_, true),
              FieldOps::view(rho_, false), law);
  FieldOps::device_written(rho_);
  validate(g, rho_, "nonfinite CUDA reconstructed rho");
  prof.reconstruction = MPI_Wtime() - t0;

  t0 = MPI_Wtime();
  const auto n = phi_.size();
  const auto total = global_reduction<Count>(g, n, "joint physical budgets",
      Budgets{Count, FieldOps::view(s.phi_, true), FieldOps::view(s.psi_, true),
              FieldOps::view(s.T_, true), FieldOps::view(s.T_old_, true), FieldOps::view(phi_, true),
              FieldOps::view(psi_, true), FieldOps::view(temperature_, true),
              FieldOps::view(increment_, true), FieldOps::view(k_, true), FieldOps::view(latent_, true),
              law, p.dt, s.model_.psi_eq(p.t_bottom), s.model_.psi_eq(p.t_top), p.t_bottom, p.t_top,
              g.cell_measure(), g.hx() / g.hy(), g.nx(), g.local_y0(), g.ny(), n});
  if (!std::isfinite(s.time_ + p.dt) ||
      !std::all_of(total.begin(), total.end(), [](double v) { return std::isfinite(v); }))
    throw std::runtime_error("CUDA JointTest6: nonfinite clock or budget");
  prof.budgets = MPI_Wtime() - t0;

  t0 = MPI_Wtime();
  s.phi_old_.copy_from(s.phi_);
  s.psi_old_.copy_from(s.psi_);
  s.T_old_.copy_from(s.T_);
  s.phi_.copy_from(phi_);
  s.psi_.copy_from(psi_);
  s.T_.copy_from(temperature_);
  s.rho_.copy_from(rho_);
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
}  // namespace alouette::detail
