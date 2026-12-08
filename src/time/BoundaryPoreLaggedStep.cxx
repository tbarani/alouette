// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file BoundaryPoreLaggedStep.cxx
 * \brief Persistent-workspace LaggedV1 step for BoundaryPoreSolver.
 * \author Tommaso Barani
 */
#include "alouette/time/BoundaryPoreSolver.h"

#include "alouette/core/Collective.h"
#include "alouette/core/ConjugateGradient.h"
#include "alouette/core/FVOperator2D.h"
#include "../core/MpiComm.h"
#include "alouette/fft/DistributedRealTransform.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <mpi.h>
#include <span>
#include <stdexcept>
#include <string>

namespace alouette::time {
namespace {

using thermal::BoundaryData;
using thermal::FaceKind;

BoundaryData y_dirichlet_faces(double bottom, double top) {
  BoundaryData faces;
  faces.y_faces = FaceKind::Dirichlet;
  faces.bottom = bottom;
  faces.top = top;
  return faces;
}

}  // namespace

/// \cond INTERNAL
struct BoundaryPoreSolver::LaggedWorkspace {
  fft::DistributedRealTransform neumann_transform;
  fft::DistributedRealTransform dirichlet_y_transform;
  thermal::BoundaryConduction lagged_heat;
  core::PcgWorkspace pcg_ws;
  core::FVOperator2D phase_op;
  core::FVOperator2D potential_op;
  Field<double> phi_new;
  Field<double> T_new;
  Field<double> psi_new;
  Field<double> rho_new;
  Field<double> mass_phi;
  Field<double> rhs_phi;
  Field<double> k_heat;
  Field<double> s_heat;
  Field<double> C;
  Field<double> M;
  Field<double> mass_psi;
  Field<double> rhs_psi;
  Field<double> bc_psi;
  double phase_mobility = 0.0;

  LaggedWorkspace(const core::BoundaryGrid& grid, const PoreMigration& model,
                  const BoundaryPoreStepParams& step)
      : neumann_transform(grid, fft::RealBasis::CosineII, fft::RealBasis::CosineII),
        dirichlet_y_transform(grid, fft::RealBasis::CosineII, fft::RealBasis::SineII),
        lagged_heat(grid, y_dirichlet_faces(step.t_bottom, step.t_top)),
        phase_op(grid, BoundaryData{}),
        potential_op(grid, y_dirichlet_faces(model.psi_eq(step.t_bottom),
                                             model.psi_eq(step.t_top))),
        phi_new("lagged_phi_new", grid.nx(), grid.local_ny()),
        T_new("lagged_T_new", grid.nx(), grid.local_ny()),
        psi_new("lagged_psi_new", grid.nx(), grid.local_ny()),
        rho_new("lagged_rho_new", grid.nx(), grid.local_ny()),
        mass_phi("lagged_mass_phi", grid.nx(), grid.local_ny()),
        rhs_phi("lagged_rhs_phi", grid.nx(), grid.local_ny()),
        k_heat("lagged_kT", grid.nx(), grid.local_ny()),
        s_heat("lagged_sT", grid.nx(), grid.local_ny()),
        C("lagged_C", grid.nx(), grid.local_ny()),
        M("lagged_M", grid.nx(), grid.local_ny()),
        mass_psi("lagged_mass_psi", grid.nx(), grid.local_ny()),
        rhs_psi("lagged_rhs_psi", grid.nx(), grid.local_ny()),
        bc_psi("lagged_bc_psi", grid.nx(), grid.local_ny()),
        phase_mobility(model.params().mobility * model.lambda()) {
    std::vector<double> k_const(phi_new.size(), phase_mobility);
    phase_op.set_conductivity(std::span<const double>(k_const), true);
  }
};
/// \endcond

void BoundaryPoreSolver::destroy_lagged(LaggedWorkspace* p) {
  delete p;
}

void BoundaryPoreSolver::step_lagged_v1() {
  LaggedWorkspace* ws = lagged_workspace();
  if (ws == nullptr) {
    auto created = std::unique_ptr<LaggedWorkspace, void (*)(LaggedWorkspace*)>(
        new LaggedWorkspace(grid_, model_, step_), &BoundaryPoreSolver::destroy_lagged);
    ws = created.get();
    set_lagged_workspace(std::move(created));
  }

  const int nx = grid_.nx();
  const int ny = grid_.local_ny();
  const std::size_t n = phi_.size();
  const double dt = step_.dt;
  const auto& p = model_.params();

  double phi_res = 0.0, psi_res = 0.0, T_res = 0.0, latent = 0.0;
  double heat_bottom = 0.0, heat_top = 0.0, heat_balance = 0.0;
  double pot_flux = 0.0, pot_capacity = 0.0, pot_phase = 0.0;
  double pot_thermal = 0.0, pot_budget = 0.0;

  // 1. phi: (1/dt + S + M lambda A_N) phi_new = (1/dt + S) phi_prev + source.
  {
    const double phase_mass = 1.0 / dt + step_.stabilization;
    std::fill_n(ws->mass_phi.host_data(), n, phase_mass);
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double ph = phi_.host(i, j);
        const double T = T_.host(i, j);
        const double ps = psi_.host(i, j);
        const double source =
            -p.mobility * model_.double_well_prime(ph) +
            p.mobility * PoreMigration::interpolation_prime(ph) * p.rhos * T *
                (ps - model_.psi_eq(T));
        ws->rhs_phi.host(i, j) = phase_mass * ph + source;
      }
    }
    ws->phi_new.copy_from(phi_);

    core::PcgParams pcg_params;
    pcg_params.max_iter = step_.max_iter;
    pcg_params.rtol = step_.rtol;
    pcg_params.atol = step_.atol;
    pcg_params.weight = grid_.cell_measure();
    pcg_params.zero_initial_guess = false;
    pcg_params.check_initial_residual = true;
    pcg_params.verify_true_residual = true;
    pcg_params.throw_on_cap = true;
    pcg_params.throw_on_breakdown = true;
    pcg_params.label = "BoundaryPoreSolver::pcg_solve(phase)";

    const std::span<const double> mass_span(ws->mass_phi.host_data(), n);
    const core::PcgStats stats = core::preconditioned_cg(
        [&](std::span<const double> u, std::span<double> out) {
          ws->phase_op.apply(mass_span, u, out);
        },
        [&](std::span<const double> r, std::span<double> z) {
          ws->neumann_transform.apply_inverse(r.data(), z.data(), phase_mass, ws->phase_mobility);
        },
        std::span<const double>(ws->rhs_phi.host_data(), n),
        std::span<double>(ws->phi_new.host_data(), n),
        grid_.communicator(),
        pcg_params,
        &ws->pcg_ws);
    phi_res = stats.residual / (stats.rhs_norm + 1e-300);
  }
  const std::string phi_refusal = validate_field(ws->phi_new, false, "trial phi");
  if (!phi_refusal.empty()) throw std::runtime_error("BoundaryPoreSolver: " + phi_refusal);

  // 2. Steady heat with the test5-exact latent source.
  {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double ph = ws->phi_new.host(i, j);
        const double pc = PoreMigration::interpolation_clamped(ph);
        ws->k_heat.host(i, j) = p.xi * (pc * p.kappa_s + (1.0 - pc) * p.kappa_g);
        ws->s_heat.host(i, j) = p.evap_enthalpy * p.xi * p.rhos_tilde *
                                (ph - phi_.host(i, j)) / dt;
      }
    }
    ws->lagged_heat.set_conductivity(ws->k_heat);
    ws->lagged_heat.set_source(ws->s_heat);
    ws->lagged_heat.solve(step_.max_iter, step_.rtol, step_.atol);
    ws->T_new.copy_from(ws->lagged_heat.temperature());
    T_res = ws->lagged_heat.residual();
    latent = ws->lagged_heat.source_integral();
    heat_bottom = ws->lagged_heat.boundary_heat_out(0);
    heat_top = ws->lagged_heat.boundary_heat_out(1);
    heat_balance = latent - (heat_bottom + heat_top);
  }
  const std::string T_refusal = validate_field(ws->T_new, true, "trial T");
  if (!T_refusal.empty()) throw std::runtime_error("BoundaryPoreSolver: " + T_refusal);

  // 3. Potential: (C/dt + A_M) psi_new = C psi_prev/dt + b_bc - b dphi/dt - theta dT/dt.
  {
    const bool trial_theta = (step_.potential_theta == PotentialTheta::Trial);
    double cmin = std::numeric_limits<double>::max();
    double cmax = -std::numeric_limits<double>::max();
    double mmin = std::numeric_limits<double>::max();
    double mmax = -std::numeric_limits<double>::max();
    bool positive = true;

    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double ph = ws->phi_new.host(i, j);
        const double T = ws->T_new.host(i, j);
        const double cc = T * model_.susceptibility(ph, T) / dt;
        const double mm = model_.potential_mobility(ph, T);
        double mmass = cc;
        if (trial_theta) {
          const double dT = T - T_.host(i, j);
          mmass += model_.dtheta_dpsi(ph, T) * dT / dt;
        }
        ws->C.host(i, j) = cc;
        ws->M.host(i, j) = mm;
        ws->mass_psi.host(i, j) = mmass;
        if (!(mmass > 0.0) || !std::isfinite(mmass)) positive = false;
        cmin = std::min(cmin, mmass);
        cmax = std::max(cmax, mmass);
        mmin = std::min(mmin, mm);
        mmax = std::max(mmax, mm);
      }
    }
    const std::string mass_refusal = core::collective_failure(
        positive,
        "BoundaryPoreSolver: the trial-theta potential mass C + dtheta/dpsi "
        "(T_new - T_old) is not positive and finite; the potential subproblem "
        "would not be SPD",
        grid_.communicator());
    if (!mass_refusal.empty()) throw std::runtime_error(mass_refusal);

    ws->potential_op.set_conductivity(ws->M, true);

    const double packed[4] = {cmin, mmin, -cmax, -mmax};
    double reduced[4] = {0.0, 0.0, 0.0, 0.0};
    MPI_Allreduce(packed, reduced, 4, MPI_DOUBLE, MPI_MIN,
                  core::to_mpi_comm(grid_.communicator()));
    const double mass_ref = 0.5 * (reduced[0] - reduced[2]);
    const double m_ref = 0.5 * (reduced[1] - reduced[3]);

    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double ph = ws->phi_new.host(i, j);
        const double T = ws->T_new.host(i, j);
        const double ps_old = psi_.host(i, j);
        const double b = PoreMigration::interpolation_prime(ph) * p.xi * p.rhos_tilde;
        const double theta = trial_theta ? model_.theta_ref(ph, 0.0, T)
                                         : model_.theta_ref(ph, ps_old, T);
        const double dphi = (ph - phi_.host(i, j)) / dt;
        const double dT = (T - T_.host(i, j)) / dt;
        ws->rhs_psi.host(i, j) = ws->C.host(i, j) * ps_old - b * dphi - theta * dT;
      }
    }
    ws->potential_op.boundary_rhs(ws->bc_psi);
    double* rpsi = ws->rhs_psi.host_data();
    const double* bc = ws->bc_psi.host_data();
    for (std::size_t c = 0; c < n; ++c) rpsi[c] += bc[c];
    ws->psi_new.copy_from(psi_);

    core::PcgParams pcg_params;
    pcg_params.max_iter = step_.max_iter;
    pcg_params.rtol = step_.rtol;
    pcg_params.atol = step_.atol;
    pcg_params.weight = grid_.cell_measure();
    pcg_params.zero_initial_guess = false;
    pcg_params.check_initial_residual = true;
    pcg_params.verify_true_residual = true;
    pcg_params.throw_on_cap = true;
    pcg_params.throw_on_breakdown = true;
    pcg_params.label = "BoundaryPoreSolver::pcg_solve(potential)";

    const std::span<const double> mass_span(ws->mass_psi.host_data(), n);
    const core::PcgStats stats = core::preconditioned_cg(
        [&](std::span<const double> u, std::span<double> out) {
          ws->potential_op.apply(mass_span, u, out);
        },
        [&](std::span<const double> r, std::span<double> z) {
          ws->dirichlet_y_transform.apply_inverse(r.data(), z.data(), mass_ref, m_ref);
        },
        std::span<const double>(ws->rhs_psi.host_data(), n),
        std::span<double>(ws->psi_new.host_data(), n),
        grid_.communicator(),
        pcg_params,
        &ws->pcg_ws);
    psi_res = stats.residual / (stats.rhs_norm + 1e-300);

    const auto& pot_faces = ws->potential_op.faces();
    double flux_local = 0.0;
    const double ih_half_y = 2.0 / grid_.hy();
    if (grid_.local_y0() == 0) {
      for (int i = 0; i < nx; ++i) {
        flux_local += ws->M.host(i, 0) * (ws->psi_new.host(i, 0) - pot_faces.bottom) *
                      ih_half_y * grid_.hx();
      }
    }
    if (grid_.local_y0() + ny == grid_.ny()) {
      for (int i = 0; i < nx; ++i) {
        flux_local += ws->M.host(i, ny - 1) * (ws->psi_new.host(i, ny - 1) - pot_faces.top) *
                      ih_half_y * grid_.hx();
      }
    }
    double cap_local = 0.0, phase_local = 0.0, thermal_local = 0.0;
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double ph = ws->phi_new.host(i, j);
        const double T = ws->T_new.host(i, j);
        const double b = PoreMigration::interpolation_prime(ph) * p.xi * p.rhos_tilde;
        const double theta =
            trial_theta ? model_.theta_ref(ph, ws->psi_new.host(i, j), T)
                        : model_.theta_ref(ph, psi_.host(i, j), T);
        cap_local += ws->C.host(i, j) * (ws->psi_new.host(i, j) - psi_.host(i, j));
        phase_local += b * (ph - phi_.host(i, j)) / dt;
        thermal_local += theta * (T - T_.host(i, j)) / dt;
      }
    }
    const double cell = grid_.cell_measure();
    const double local_terms[4] = {flux_local, cap_local * cell, phase_local * cell,
                                   thermal_local * cell};
    double global_terms[4] = {0.0, 0.0, 0.0, 0.0};
    MPI_Allreduce(local_terms, global_terms, 4, MPI_DOUBLE, MPI_SUM,
                  core::to_mpi_comm(grid_.communicator()));
    pot_flux = global_terms[0];
    pot_capacity = global_terms[1];
    pot_phase = global_terms[2];
    pot_thermal = global_terms[3];
    pot_budget = pot_capacity + pot_phase + pot_thermal + pot_flux;
  }

  const std::string psi_refusal = validate_field(ws->psi_new, false, "trial psi");
  if (!psi_refusal.empty()) throw std::runtime_error("BoundaryPoreSolver: " + psi_refusal);

  for (std::size_t c = 0; c < n; ++c) {
    ws->rho_new.host_data()[c] = model_.rho_of(ws->phi_new.host_data()[c],
                                               ws->psi_new.host_data()[c],
                                               ws->T_new.host_data()[c]);
  }
  const std::string rho_refusal = validate_field(ws->rho_new, false, "trial rho");
  if (!rho_refusal.empty()) throw std::runtime_error("BoundaryPoreSolver: " + rho_refusal);

  // Commit in-place to preserve OutputSeries raw pointers.
  phi_old_.copy_from(phi_);
  T_old_.copy_from(T_);
  psi_old_.copy_from(psi_);
  phi_.copy_from(ws->phi_new);
  T_.copy_from(ws->T_new);
  psi_.copy_from(ws->psi_new);
  rho_.copy_from(ws->rho_new);
  time_ += dt;
  phi_residual_ = phi_res;
  psi_residual_ = psi_res;
  T_residual_ = T_res;
  latent_integral_ = latent;
  heat_out_bottom_ = heat_bottom;
  heat_out_top_ = heat_top;
  thermal_balance_error_ = heat_balance;
  potential_flux_out_ = pot_flux;
  potential_capacity_term_ = pot_capacity;
  potential_phase_source_ = pot_phase;
  potential_thermal_source_ = pot_thermal;
  potential_reservoir_budget_ = pot_budget;
}

}  // namespace alouette::time
