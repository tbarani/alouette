// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_boundary_pore_potential.cxx
 * \brief W05 gates: the potential subsolve's evaluation states, Jacobian,
 *        dense reference and history controls (roadmap W05 remainder).
 * \author Tommaso Barani
 */
#include "alouette/core/Runtime.h"
#include "alouette/io/BoundaryPoreIO.h"
#include "alouette/time/BoundaryPoreSolver.h"
#include "bc_dense_oracle.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <mpi.h>

namespace {
using alouette::Field;
using alouette::PoreMigration;
using alouette::PoreMigrationParams;
using alouette::core::BoundaryGrid;
using alouette::thermal::BoundaryData;
using alouette::thermal::FaceKind;
using alouette::time::BoundaryPoreSolver;
using alouette::time::BoundaryPoreState;
using alouette::time::BoundaryPoreStepParams;
using alouette::time::PotentialTheta;
using alouette::load_boundary_pore_checkpoint;
using alouette::save_boundary_pore_checkpoint;

// Reference-state transcription tolerance: the solver's PCG stops at
// rtol=1e-11, so the independent residual is small, not roundoff.
constexpr double kSolvedTol = 2e-8;
// A wrong evaluation state must move the residual by a clearly measurable
// fraction of its own scale (the driver gate uses 1e-4 for the same idea).
constexpr double kDiscriminatingTol = 1e-4;

void check(bool ok, const char* label, MPI_Comm comm) {
  int local = ok ? 0 : 1, failed = 0, rank = 0;
  MPI_Allreduce(&local, &failed, 1, MPI_INT, MPI_MAX, comm);
  MPI_Comm_rank(comm, &rank);
  if (rank == 0) std::printf("%s %s\n", failed ? "FAIL" : "ok", label);
  if (failed) throw std::runtime_error(label);
}

double l2(const std::vector<double>& v) {
  double s = 0.0;
  for (double x : v) s += x * x;
  return std::sqrt(s);
}

std::vector<double> gather_oracle(const Field<double>& f, const BoundaryGrid& g,
                                  MPI_Comm comm) {
  std::vector<int> counts(g.size()), displacements(g.size());
  for (int r = 0; r < g.size(); ++r) {
    counts[r] = g.nx() * BoundaryGrid::block_count(g.ny(), g.size(), r);
    displacements[r] = g.nx() * BoundaryGrid::block_start(g.ny(), g.size(), r);
  }
  std::vector<double> all(static_cast<std::size_t>(g.nx()) * g.ny());
  MPI_Allgatherv(f.host_data(), static_cast<int>(f.size()), MPI_DOUBLE, all.data(),
                 counts.data(), displacements.data(), MPI_DOUBLE, comm);
  return all;
}

PoreMigrationParams nondim() {
  auto p = PoreMigration::nondim_parameters();
  p.temp_ref = 1.0;
  p.mobility = 1.0;
  p.thickness = 0.05;
  p.sigma = 1.0;
  p.diffusivity_vapor = 1.0;
  p.xi = 1.0;
  p.rhos = 1.0;
  p.rhos_tilde = 1e-3;
  p.kappa_s = 2.0;
  p.kappa_g = 0.5;
  p.evap_enthalpy = 0.1;
  return p;
}

BoundaryPoreStepParams step_params(double dt, double bottom, double top) {
  BoundaryPoreStepParams s;
  s.t_bottom = bottom;
  s.t_top = top;
  s.dt = dt;
  s.max_iter = 800;
  s.rtol = 1e-11;
  s.atol = 1e-13;
  return s;
}

// Nonuniform pore-like state on a y temperature gradient (same fixture shape
// as the driver gate).
void make_pore_state(const BoundaryGrid& g, const PoreMigration& model,
                     double bottom, double top, Field<double>& phi,
                     Field<double>& T, Field<double>& psi) {
  const double lx = g.lx(), ly = g.ly();
  const double cx = 0.5 * lx, cy = 0.5 * ly, radius = 0.22 * std::min(lx, ly);
  const double eps = 2.0 * std::max(g.hx(), g.hy());
  for (int j = 0; j < g.local_ny(); ++j) {
    const int y = j + g.local_y0();
    const double yy = g.y_center(y);
    const double tlin = bottom + (top - bottom) * (yy - g.y_origin()) / ly;
    for (int i = 0; i < g.nx(); ++i) {
      const double xx = g.x_center(i);
      const double r = std::hypot(xx - cx, yy - cy);
      phi.host(i, j) = 0.5 + 0.5 * std::tanh((r - radius) / eps);
      T.host(i, j) = tlin;
      psi.host(i, j) = model.psi_eq(tlin);
    }
  }
}

/// Set the pore fixture as the initial state and return the pre-step snapshot.
BoundaryPoreState run_one_step_setup(const BoundaryGrid& g, const PoreMigration& model,
                                     const BoundaryPoreStepParams& sp,
                                     BoundaryPoreSolver& solver) {
  Field<double> phi("phi", g.nx(), g.local_ny()), T("T", g.nx(), g.local_ny()),
      psi("psi", g.nx(), g.local_ny());
  make_pore_state(g, model, sp.t_bottom, sp.t_top, phi, T, psi);
  solver.set_initial_state(phi, T, psi);
  return solver.snapshot();
}

/**
 * \brief Independent transcription of the potential residual
 *        `R = C (psi-psi_old)/dt + A_M psi - b_bc + b dphi/dt + theta dT/dt`,
 *        with selectable evaluation states.
 *
 * \param coeffs_at_old_phi Evaluate C, M, b at (phi_old, T_new) instead of
 *                          (phi_new, T_new) -- the negative control that must
 *                          not be what the test5 reference does (capacity is
 *                          Explicit but its phi/T auxiliaries are current).
 * \param theta_at_old_psi  Evaluate theta at psi_old (Lagged) instead of at
 *                          the trial psi (Trial).
 */
std::vector<double> potential_residual(
    const BoundaryGrid& g, const PoreMigration& model, const BoundaryPoreStepParams& sp,
    const std::vector<double>& phi_new, const std::vector<double>& T_new,
    const std::vector<double>& psi_new, const std::vector<double>& phi_old,
    const std::vector<double>& T_old, const std::vector<double>& psi_old,
    bool coeffs_at_old_phi, bool theta_at_old_psi, double& denom_out) {
  const int nx = g.nx(), ny = g.ny(), n = nx * ny;
  const double dt = sp.dt;
  const auto& p = model.params();
  BoundaryData fp;
  fp.y_faces = FaceKind::Dirichlet;
  fp.bottom = model.psi_eq(sp.t_bottom);
  fp.top = model.psi_eq(sp.t_top);
  const std::vector<double>& phiC = coeffs_at_old_phi ? phi_old : phi_new;
  std::vector<double> C(n), M(n), b(n), th(n);
  for (int c = 0; c < n; ++c) {
    C[c] = T_new[c] * model.susceptibility(phiC[c], T_new[c]);
    M[c] = model.potential_mobility(phiC[c], T_new[c]);
    b[c] = PoreMigration::interpolation_prime(phiC[c]) * p.xi * p.rhos_tilde;
    th[c] = model.theta_ref(phiC[c], theta_at_old_psi ? psi_old[c] : psi_new[c], T_new[c]);
  }
  auto Am = bcoracle::assemble(nx, ny, g.hx(), g.hy(), M, fp);
  std::vector<double> am(n, 0.0);
  Am.apply(psi_new, am);
  const auto bp = bcoracle::boundary_rhs(nx, ny, g.hx(), g.hy(), M, fp);
  std::vector<double> r(n, 0.0), cap(n), bterm(n), thterm(n);
  double denom = 0.0;
  for (int c = 0; c < n; ++c) {
    const double dphi = (phi_new[c] - phi_old[c]) / dt;
    const double dT = (T_new[c] - T_old[c]) / dt;
    cap[c] = C[c] * (psi_new[c] - psi_old[c]) / dt;
    bterm[c] = b[c] * dphi;
    thterm[c] = th[c] * dT;
    r[c] = cap[c] + am[c] - bp[c] + bterm[c] + thterm[c];
    denom += cap[c] * cap[c] + am[c] * am[c] + bp[c] * bp[c] + bterm[c] * bterm[c] +
             thterm[c] * thterm[c];
  }
  denom_out = std::sqrt(denom + 1e-300);
  return r;
}

/// Assemble the dense potential matrix the reference says is solved:
/// `(C/dt + A_M)` plus the Trial-theta diagonal `dtheta/dpsi * dT`.
bcoracle::Matrix potential_matrix(const BoundaryGrid& g, const PoreMigration& model,
                                  const BoundaryPoreStepParams& sp, bool trial_theta,
                                  const std::vector<double>& phi_new,
                                  const std::vector<double>& T_new,
                                  const std::vector<double>& T_old) {
  const int nx = g.nx(), ny = g.ny(), n = nx * ny;
  const double dt = sp.dt;
  BoundaryData fp;
  fp.y_faces = FaceKind::Dirichlet;
  fp.bottom = model.psi_eq(sp.t_bottom);
  fp.top = model.psi_eq(sp.t_top);
  std::vector<double> C(n), M(n);
  for (int c = 0; c < n; ++c) {
    C[c] = T_new[c] * model.susceptibility(phi_new[c], T_new[c]);
    M[c] = model.potential_mobility(phi_new[c], T_new[c]);
  }
  auto J = bcoracle::assemble(nx, ny, g.hx(), g.hy(), M, fp);
  for (int c = 0; c < n; ++c) {
    const double dT = (T_new[c] - T_old[c]) / dt;
    J.at(c, c) += C[c] / dt + (trial_theta ? model.dtheta_dpsi(phi_new[c], T_new[c]) * dT : 0.0);
  }
  return J;
}

std::vector<double> potential_rhs(const BoundaryGrid& g, const PoreMigration& model,
                                  const BoundaryPoreStepParams& sp, bool trial_theta,
                                  const std::vector<double>& phi_new,
                                  const std::vector<double>& T_new,
                                  const std::vector<double>& psi_new,
                                  const std::vector<double>& phi_old,
                                  const std::vector<double>& T_old,
                                  const std::vector<double>& psi_old) {
  const int nx = g.nx(), ny = g.ny(), n = nx * ny;
  const double dt = sp.dt;
  const auto& p = model.params();
  BoundaryData fp;
  fp.y_faces = FaceKind::Dirichlet;
  fp.bottom = model.psi_eq(sp.t_bottom);
  fp.top = model.psi_eq(sp.t_top);
  std::vector<double> M(n), b(n);
  for (int c = 0; c < n; ++c) {
    M[c] = model.potential_mobility(phi_new[c], T_new[c]);
    b[c] = PoreMigration::interpolation_prime(phi_new[c]) * p.xi * p.rhos_tilde;
  }
  const auto bp = bcoracle::boundary_rhs(nx, ny, g.hx(), g.hy(), M, fp);
  std::vector<double> C(n), rhs(n, 0.0);
  for (int c = 0; c < n; ++c) {
    C[c] = T_new[c] * model.susceptibility(phi_new[c], T_new[c]);
    const double dphi = (phi_new[c] - phi_old[c]) / dt;
    const double dT = (T_new[c] - T_old[c]) / dt;
    const double theta_rhs =
        trial_theta ? model.theta_ref(phi_new[c], 0.0, T_new[c])
                    : model.theta_ref(phi_new[c], psi_old[c], T_new[c]);
    rhs[c] = C[c] * psi_old[c] / dt + bp[c] - b[c] * dphi - theta_rhs * dT;
  }
  (void)psi_new;
  return rhs;
}

double max_abs_diff(const std::vector<double>& a, const std::vector<double>& b) {
  double d = 0.0;
  for (std::size_t c = 0; c < a.size(); ++c) d = std::max(d, std::abs(a[c] - b[c]));
  return d;
}

// ---------------------------------------------------------------- gate bodies

void states_gate(MPI_Comm comm) {
  const int nx = 6, ny = 8, n = nx * ny;
  BoundaryGrid g(nx, ny, 6.0, 8.0, alouette::Runtime::mpi_comm());
  PoreMigration model(nondim());

  // Part 1 (solver-side pin): after a real step, the independent residual
  // evaluated at the solver's own states -- coefficients at (phi_new, T_new),
  // theta at psi_old (Lagged) / psi_new (Trial) -- is small.
  for (const bool trial : {false, true}) {
    BoundaryPoreStepParams sp = step_params(1e-3, 1.1, 0.9);
    sp.potential_theta = trial ? PotentialTheta::Trial : PotentialTheta::Lagged;
    BoundaryPoreSolver solver(g, model, sp);
    const BoundaryPoreState before = run_one_step_setup(g, model, sp, solver);
    solver.step();
    const BoundaryPoreState after = solver.snapshot();
    double denom = 0.0;
    const auto r_ok = potential_residual(
        g, model, sp, gather_oracle(after.phi, g, comm),
        gather_oracle(after.temperature, g, comm), gather_oracle(after.psi, g, comm),
        gather_oracle(before.phi, g, comm), gather_oracle(before.temperature, g, comm),
        gather_oracle(before.psi, g, comm), false, !trial, denom);
    check(l2(r_ok) / denom < kSolvedTol,
          trial ? "trial-theta step residual at the solver's evaluation states"
                : "lagged-theta step residual at the solver's evaluation states",
          comm);
  }

  // Part 2 (prescribed-state discrimination): a single step's increments are
  // O(dt), so swapping an evaluation state changes the residual only at second
  // order. As in the driver gate's theta probe, use prescribed states with
  // O(1) increments (100 K, psi offset) and compare the dense solves: the
  // wrong-state system must produce a measurably different psi.
  auto tp = nondim();
  tp.temp_ref = 2000.0;     // rho_vap_eq must not underflow (T = 1 does)
  tp.rhos_tilde = 2.0e-10;  // keeps the latent scale irrelevant here
  PoreMigration tm(tp);
  const double bottom = 2051.0, top = 2049.0;
  BoundaryPoreStepParams sp = step_params(1e-3, bottom, top);
  sp.max_iter = 5000;
  constexpr double kPi = 3.14159265358979323846;
  std::vector<double> ph_new(n), ph_old(n), T_new(n), T_old(n), psi_old(n);
  for (int j = 0; j < ny; ++j)
    for (int i = 0; i < nx; ++i) {
      const int c = i + nx * j;
      ph_new[c] = 0.99 + 0.01 * std::sin(2.0 * kPi * (i + 0.5) / nx) *
                              std::cos(2.0 * kPi * (j + 0.5) / ny);
      ph_old[c] = ph_new[c] - 0.02;  // O(1)-scale phase increment
      T_old[c] = 1950.0 + std::cos(2.0 * kPi * (j + 0.5) / ny);
      T_new[c] = T_old[c] + 100.0;  // deliberate large temperature increment
      psi_old[c] = tm.psi_eq(T_old[c]);
    }
  BoundaryData fp;
  fp.y_faces = FaceKind::Dirichlet;
  fp.bottom = tm.psi_eq(bottom);
  fp.top = tm.psi_eq(top);
  // Dense potential solve with selectable evaluation states. theta_trial
  // selects the theta convention: Trial (theta at psi=0 on the RHS plus the
  // beta*dT diagonal) or Lagged (theta at psi_old on the RHS, no diagonal).
  auto solve_with = [&](bool coeffs_at_old_phi, bool theta_trial) {
    std::vector<double> C(n), M(n), b(n);
    const auto& phC = coeffs_at_old_phi ? ph_old : ph_new;
    for (int c = 0; c < n; ++c) {
      C[c] = T_new[c] * tm.susceptibility(phC[c], T_new[c]);
      M[c] = tm.potential_mobility(phC[c], T_new[c]);
      b[c] = PoreMigration::interpolation_prime(phC[c]) * tp.xi * tp.rhos_tilde;
    }
    auto full = bcoracle::assemble(nx, ny, g.hx(), g.hy(), M, fp);
    const auto bp = bcoracle::boundary_rhs(nx, ny, g.hx(), g.hy(), M, fp);
    std::vector<double> rhs(n, 0.0);
    for (int c = 0; c < n; ++c) {
      const double dphi = (ph_new[c] - ph_old[c]) / sp.dt;
      const double dT = (T_new[c] - T_old[c]) / sp.dt;
      const double theta_rhs = theta_trial ? tm.theta_ref(phC[c], 0.0, T_new[c])
                                           : tm.theta_ref(phC[c], psi_old[c], T_new[c]);
      full.at(c, c) += C[c] / sp.dt +
                       (theta_trial ? tm.dtheta_dpsi(phC[c], T_new[c]) * dT : 0.0);
      rhs[c] = C[c] * psi_old[c] / sp.dt + bp[c] - b[c] * dphi - theta_rhs * dT;
    }
    return full.solve(rhs);
  };
  for (const bool trial : {false, true}) {
    const auto correct = solve_with(false, trial);
    const auto wrong_phi = solve_with(true, trial);
    const auto wrong_theta = solve_with(false, !trial);
    double inc = 0.0;
    for (int c = 0; c < n; ++c) inc = std::max(inc, std::abs(correct[c] - psi_old[c]));
    const double d_phi = max_abs_diff(correct, wrong_phi) / (inc + 1e-300);
    const double d_theta = max_abs_diff(correct, wrong_theta) / (inc + 1e-300);
    check(d_phi > kDiscriminatingTol,
          trial ? "capacity/mobility at old phi is discriminated (trial)"
                : "capacity/mobility at old phi is discriminated (lagged)",
          comm);
    check(d_theta > kDiscriminatingTol,
          trial ? "theta at old psi is discriminated (trial)"
                : "theta at trial psi is discriminated (lagged)",
          comm);
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    if (rank == 0)
      std::printf("MEASURE theta=%s increment=%.3e wrong_phi=%.3e wrong_theta=%.3e\n",
                  trial ? "trial" : "lagged", inc, d_phi, d_theta);
  }
}

void jacobian_gate(MPI_Comm comm) {
  const int nx = 6, ny = 8, n = nx * ny;
  BoundaryGrid g(nx, ny, 6.0, 8.0, alouette::Runtime::mpi_comm());
  PoreMigration model(nondim());
  for (const bool trial : {false, true}) {
    BoundaryPoreStepParams sp = step_params(1e-3, 1.1, 0.9);
    sp.potential_theta = trial ? PotentialTheta::Trial : PotentialTheta::Lagged;
    BoundaryPoreSolver solver(g, model, sp);
    const BoundaryPoreState before = run_one_step_setup(g, model, sp, solver);
    solver.step();
    const BoundaryPoreState after = solver.snapshot();

    const auto phi = gather_oracle(after.phi, g, comm);
    const auto T = gather_oracle(after.temperature, g, comm);
    const auto psi = gather_oracle(after.psi, g, comm);
    const auto phi_old = gather_oracle(before.phi, g, comm);
    const auto T_old = gather_oracle(before.temperature, g, comm);
    const auto psi_old = gather_oracle(before.psi, g, comm);

    const auto J = potential_matrix(g, model, sp, trial, phi, T, T_old);
    // Deterministic direction.
    std::vector<double> v(n);
    unsigned long long s = 88172645463325252ull;
    for (int c = 0; c < n; ++c) {
      s ^= s << 13; s ^= s >> 7; s ^= s << 17;
      v[c] = static_cast<double>(s % 2001 - 1000) / 1000.0;
    }
    std::vector<double> Jv(n, 0.0);
    J.apply(v, Jv);
    const double h = 1e-6;
    std::vector<double> psi_p = psi, psi_m = psi;
    double denom_p = 0.0, denom_m = 0.0;
    for (int c = 0; c < n; ++c) { psi_p[c] += h * v[c]; psi_m[c] -= h * v[c]; }
    const auto rp = potential_residual(g, model, sp, phi, T, psi_p, phi_old, T_old,
                                        psi_old, false, !trial, denom_p);
    const auto rm = potential_residual(g, model, sp, phi, T, psi_m, phi_old, T_old,
                                        psi_old, false, !trial, denom_m);
    double num = 0.0, den = 0.0;
    for (int c = 0; c < n; ++c) {
      const double fd = (rp[c] - rm[c]) / (2.0 * h);
      num = std::max(num, std::abs(fd - Jv[c]));
      den = std::max(den, std::abs(Jv[c]));
    }
    // R is affine in psi_new, so the finite difference is exact to roundoff;
    // the check pins the diagonal (including the trial-theta beta*dT entry).
    check(num < 1e-6 * (1.0 + den),
          trial ? "potential Jacobian matches the dense directional derivative (trial)"
                : "potential Jacobian matches the dense directional derivative (lagged)",
          comm);
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    if (rank == 0)
      std::printf("MEASURE theta=%s jacobian_fd_err=%.3e scale=%.3e\n",
                  trial ? "trial" : "lagged", num, den);
  }
}

void dense_gate(MPI_Comm comm) {
  const int nx = 6, ny = 8, n = nx * ny;
  BoundaryGrid g(nx, ny, 6.0, 8.0, alouette::Runtime::mpi_comm());
  PoreMigration model(nondim());
  for (const bool trial : {false, true}) {
    BoundaryPoreStepParams sp = step_params(1e-3, 1.1, 0.9);
    sp.potential_theta = trial ? PotentialTheta::Trial : PotentialTheta::Lagged;
    BoundaryPoreSolver solver(g, model, sp);
    const BoundaryPoreState before = run_one_step_setup(g, model, sp, solver);
    solver.step();
    const BoundaryPoreState after = solver.snapshot();

    const auto phi = gather_oracle(after.phi, g, comm);
    const auto T = gather_oracle(after.temperature, g, comm);
    const auto psi = gather_oracle(after.psi, g, comm);
    const auto phi_old = gather_oracle(before.phi, g, comm);
    const auto T_old = gather_oracle(before.temperature, g, comm);
    const auto psi_old = gather_oracle(before.psi, g, comm);

    const auto J = potential_matrix(g, model, sp, trial, phi, T, T_old);
    const auto rhs = potential_rhs(g, model, sp, trial, phi, T, psi, phi_old, T_old, psi_old);
    const auto sol = J.solve(rhs);
    const double err = max_abs_diff(sol, psi);
    check(err < 1e-9, trial ? "dense reference reproduces the solved psi (trial)"
                             : "dense reference reproduces the solved psi (lagged)",
          comm);
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    if (rank == 0)
      std::printf("MEASURE theta=%s dense_err=%.3e solver_psi_res=%.3e\n",
                  trial ? "trial" : "lagged", err, solver.psi_residual());
  }
  (void)n;
}

void history_gate(MPI_Comm comm) {
  const int nx = 6, ny = 8;
  BoundaryGrid g(nx, ny, 6.0, 8.0, alouette::Runtime::mpi_comm());
  PoreMigration model(nondim());
  BoundaryPoreStepParams sp = step_params(1e-3, 1.1, 0.9);
  BoundaryPoreSolver solver(g, model, sp);
  const BoundaryPoreState before = run_one_step_setup(g, model, sp, solver);
  solver.step();
  const BoundaryPoreState after = solver.snapshot();

  // The accepted step's history fields ARE the previous accepted state.
  check(max_abs_diff(gather_oracle(after.phi_history, g, comm),
                     gather_oracle(before.phi, g, comm)) < 1e-12,
        "phi history is the previous accepted phi", comm);
  check(max_abs_diff(gather_oracle(after.temperature_history, g, comm),
                     gather_oracle(before.temperature, g, comm)) < 1e-12,
        "T history is the previous accepted T", comm);
  check(max_abs_diff(gather_oracle(after.psi_history, g, comm),
                     gather_oracle(before.psi, g, comm)) < 1e-12,
        "psi history is the previous accepted psi", comm);
  check(std::abs(after.time - (before.time + sp.dt)) < 1e-15, "clock advanced by dt", comm);

  // Checkpoint round trip: fields, histories and clock preserved.
  const std::string path = "bc_potential_history_ckpt.h5";
  save_boundary_pore_checkpoint(solver, path, alouette::Runtime::mpi_comm());
  BoundaryPoreSolver restored(g, model, sp);
  load_boundary_pore_checkpoint(restored, path, alouette::Runtime::mpi_comm());
  const BoundaryPoreState re = restored.snapshot();
  check(max_abs_diff(gather_oracle(re.phi, g, comm), gather_oracle(after.phi, g, comm)) < 1e-15 &&
            max_abs_diff(gather_oracle(re.psi, g, comm), gather_oracle(after.psi, g, comm)) < 1e-15 &&
            max_abs_diff(gather_oracle(re.psi_history, g, comm),
                         gather_oracle(after.psi_history, g, comm)) < 1e-15,
        "restart restores fields and histories byte-close", comm);
  check(re.time == after.time, "restart preserves the clock", comm);

  // The next step must consume the restored histories: the independent
  // potential residual of step 2, transcribed with (after) as the old state,
  // is small.
  restored.step();
  const BoundaryPoreState after2 = restored.snapshot();
  double denom = 0.0;
  const auto r2 = potential_residual(
      g, model, sp, gather_oracle(after2.phi, g, comm),
      gather_oracle(after2.temperature, g, comm), gather_oracle(after2.psi, g, comm),
      gather_oracle(after.phi, g, comm), gather_oracle(after.temperature, g, comm),
      gather_oracle(after.psi, g, comm), false, true, denom);
  check(l2(r2) / denom < kSolvedTol,
        "post-restart step consumes the restored histories (lagged potential residual)", comm);
  check(restored.psi_residual() < kSolvedTol, "post-restart psi solve converged", comm);

  int rank = 0;
  MPI_Comm_rank(comm, &rank);
  if (rank == 0) std::remove(path.c_str());
  MPI_Barrier(comm);
}

}  // namespace

/**
 * \brief Run the W05 potential gates.
 * \param argc Argument count.
 * \param argv Optional case: `states`, `jacobian`, `dense`, `history`; no
 *             argument runs all four.
 * \return Zero on success; aborts the test communicator on failure.
 */
int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  alouette::Runtime::init(argc, argv);
  MPI_Comm comm = reinterpret_cast<MPI_Comm>(alouette::Runtime::mpi_comm());
  try {
    const std::string which = argc > 1 ? argv[1] : "all";
    if (which == "states" || which == "all") states_gate(comm);
    if (which == "jacobian" || which == "all") jacobian_gate(comm);
    if (which == "dense" || which == "all") dense_gate(comm);
    if (which == "history" || which == "all") history_gate(comm);
    if (which != "all" && which != "states" && which != "jacobian" && which != "dense" &&
        which != "history")
      throw std::invalid_argument("unknown case '" + which + "'");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "boundary pore potential: %s\n", e.what());
    MPI_Abort(comm, 1);
  }
  alouette::Runtime::finalize();
  return 0;
}
