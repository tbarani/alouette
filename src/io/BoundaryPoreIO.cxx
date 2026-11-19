// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file BoundaryPoreIO.cxx
 * \brief Checkpoint identity and save/load for the mixed-boundary pore driver.
 * \author Tommaso Barani
 */
#include "alouette/io/BoundaryPoreIO.h"
#include "alouette/core/Collective.h"

#include <iomanip>
#include <optional>
#include <sstream>
#include <vector>

namespace alouette {
namespace {

/// Inner iteration cap hard-coded before Schur controls were exposed.
constexpr int kOriginalSchurMaxIter = 100;
/// Inner relative tolerance hard-coded before Schur controls were exposed.
constexpr double kOriginalSchurRtol = 1e-2;

/**
 * \brief Serialize the boundary-pore checkpoint identity.
 * \param solver Solver whose configuration is recorded.
 * \param include_schur Include explicit Schur controls; omit only for legacy reads.
 * \return Exact model identity.
 */
std::string checkpoint_identity(const time::BoundaryPoreSolver& solver,
                                bool include_schur) {
  const core::BoundaryGrid& g = solver.grid();
  const time::BoundaryPoreStepParams& s = solver.step_params();
  const PoreMigrationParams& p = solver.model().params();
  std::ostringstream o;
  o << std::setprecision(17);
  o << "pore_migration_mixed_bc_v1"
    // Corrected inter-rank FV bonds: old MPI checkpoints evolved a different
    // operator and must not masquerade as exact-continuation restarts.
    << "|fv=2"
    << "|x0=" << g.x_origin() << "|y0=" << g.y_origin()
    << "|dt=" << s.dt << "|tb=" << s.t_bottom << "|tt=" << s.t_top
    << "|mi=" << s.max_iter << "|rtol=" << s.rtol << "|atol=" << s.atol
    << "|stab=" << s.stabilization
    << "|theta=" << (s.potential_theta == time::PotentialTheta::Trial ? "trial" : "lagged")
    << "|R=" << p.gas_constant << "|NA=" << p.avogadro << "|h=" << p.planck
    << "|M=" << p.molar_mass_uo2 << "|eps=" << p.thickness << "|sig=" << p.sigma
    << "|mob=" << p.mobility << "|S=" << p.stabilization << "|Dv=" << p.diffusivity_vapor
    << "|xi=" << p.xi << "|k=" << p.curvature_ratio << "|rhos=" << p.rhos
    << "|rhost=" << p.rhos_tilde << "|p0=" << p.p0 << "|dH=" << p.evap_enthalpy
    << "|q=" << p.q_order << "|Tref=" << p.temp_ref << "|gT=" << p.grad_temp
    << "|E=" << p.imposed_gradient << "|ks=" << p.kappa_s << "|kg=" << p.kappa_g
    << "|cps=" << p.cp_s << "|cpg=" << p.cp_g << "|eT=" << p.evolve_temperature
    << "|Dr=" << p.reference_diffusivity_rho << "|DT=" << p.reference_diffusivity_T
    << "|ep=" << p.evolve_potential;
  if (s.scheme==time::BoundaryPoreScheme::JointTest6) {
    o << "|scheme=joint-test6-v1|rates=increments|Thistory=previous|rho=raw"
      << "|newton=" << s.newton_max_iter << ',' << s.newton_rtol << ',' << s.newton_atol
      << "|fgmres=" << s.krylov_max_iter << ',' << s.krylov_restart << ',' << s.krylov_rtol
      << "|backtracks=" << s.line_search_max_backtracks;
    if (include_schur)
      o << "|schur=" << s.schur_max_iter << ',' << s.schur_rtol
        << "|schurpc=" << (s.schur_pc==time::SchurPreconditioner::Spectral ? "spectral" : "jacobi");
    if (s.fgmres_cgs2)
      o << "|cgs2=1";
  }
  return o.str();
}

}  // namespace

std::string boundary_pore_checkpoint_identity(
    const time::BoundaryPoreSolver& solver) {
  return checkpoint_identity(solver, true);
}

void save_boundary_pore_checkpoint(const time::BoundaryPoreSolver& solver,
                                   const std::string& path, void* mpi_comm) {
  std::optional<time::BoundaryPoreState> staging;
  core::collective_guard(mpi_comm, "boundary pore checkpoint staging",
                        [&] { staging.emplace(solver.snapshot()); });
  const auto& st = *staging;
  const OutputGrid g = output_grid(solver.grid());
  const std::vector<NamedField> fields = {
      {"phi", &st.phi},       {"T", &st.temperature}, {"psi", &st.psi},
      {"rho", &st.rho},       {"phi_old", &st.phi_history},
      {"T_old", &st.temperature_history}, {"psi_old", &st.psi_history}};
  write_checkpoint(path, g, fields, st.time,
                   boundary_pore_checkpoint_identity(solver), mpi_comm);
}

void load_boundary_pore_checkpoint(time::BoundaryPoreSolver& solver,
                                   const std::string& path, void* mpi_comm) {
  time::BoundaryPoreState st(solver.grid());
  std::vector<Field<double>*> fields = {
      &st.phi, &st.temperature, &st.psi, &st.rho,
      &st.phi_history, &st.temperature_history, &st.psi_history};
  const OutputGrid g = output_grid(solver.grid());
  const auto& s = solver.step_params();
  std::string compatible_model;
  if (s.scheme == time::BoundaryPoreScheme::JointTest6 && !s.fgmres_cgs2 &&
      s.schur_pc == time::SchurPreconditioner::Jacobi &&
      s.schur_max_iter == kOriginalSchurMaxIter && s.schur_rtol == kOriginalSchurRtol) {
    compatible_model = checkpoint_identity(solver, false);
  }
  // The historical-identity alias is passed LAST so the call cannot bind to
  // `expected_physics`: this checkpoint carries a name-style identity, not a
  // canonical physics definition, so `expected_physics` stays empty (opt-out).
  const CheckpointInfo info =
      read_checkpoint(path, g, fields,
                      boundary_pore_checkpoint_identity(solver), mpi_comm, {},
                      {}, {}, compatible_model);
  st.time = info.time;
  solver.restore_state(st);
}

}  // namespace alouette
