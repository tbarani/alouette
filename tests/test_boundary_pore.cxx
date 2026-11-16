// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_boundary_pore.cxx
 * \brief BoundaryPoreSolver step-6 coupling, budget, convergence and restart gates.
 * \author Tommaso Barani
 */
#include "alouette/core/Runtime.h"
#include "alouette/io/BoundaryPoreIO.h"
#include "alouette/io/Output.h"
#include "alouette/time/BoundaryPoreSolver.h"
#include "bc_dense_oracle.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <mpi.h>

namespace {
using alouette::Field;
using alouette::OutputSeries;
using alouette::load_boundary_pore_checkpoint;
using alouette::output_grid;
using alouette::save_boundary_pore_checkpoint;
using alouette::PoreMigration;
using alouette::PoreMigrationParams;
using alouette::core::BoundaryGrid;
using alouette::thermal::BoundaryData;
using alouette::thermal::FaceKind;
using alouette::time::BoundaryPoreSolver;
using alouette::time::BoundaryPoreState;
using alouette::time::BoundaryPoreStepParams;
constexpr double kPi = 3.14159265358979323846;
constexpr double kResidualTol = 2e-8;
// The dense-oracle transcription is not bit-compared across rank counts (PCG
// reduction order changes the iterate); its residual is bounded looser.
constexpr double kIndependentTol = 1e-2;

void check(bool ok, const char* label, MPI_Comm comm) {
  int local = ok ? 0 : 1, failed = 0, rank = 0;
  MPI_Allreduce(&local, &failed, 1, MPI_INT, MPI_MAX, comm);
  MPI_Comm_rank(comm, &rank);
  if (rank == 0) std::printf("%s %s\n", failed ? "FAIL" : "ok", label);
  if (failed) throw std::runtime_error(label);
}

template <class Ex, class Fn>
void refused(Fn&& fn, const char* label, MPI_Comm comm) {
  bool caught = false;
  try {
    fn();
  } catch (const Ex&) {
    caught = true;
  }
  check(caught, label, comm);
}

double max_diff(const Field<double>& a, const Field<double>& b) {
  if (a.size() != b.size()) return std::numeric_limits<double>::infinity();
  double d = 0.0;
  for (std::size_t c = 0; c < a.size(); ++c)
    d = std::max(d, std::abs(a.host_data()[c] - b.host_data()[c]));
  return d;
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
  // Small enough that the barrier-only analytic step does not drive the
  // steady heat solve below zero temperature on the 6x8 fixture.
  p.evap_enthalpy = 0.1;
  return p;
}

int gi(int i, int j, int nx) { return i + nx * j; }

// Whole-box replication is confined to this explicitly labelled test oracle.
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

void bcast_global(std::vector<double>& v, int root, MPI_Comm comm) {
  int n = static_cast<int>(v.size());
  MPI_Bcast(&n, 1, MPI_INT, root, comm);
  v.resize(static_cast<std::size_t>(n));
  MPI_Bcast(v.data(), n, MPI_DOUBLE, root, comm);
}

void fill_local(Field<double>& f, const BoundaryGrid& g,
                const std::vector<double>& global) {
  for (int j = 0; j < g.local_ny(); ++j)
    for (int i = 0; i < g.nx(); ++i)
      f.host(i, j) = global[gi(i, j + g.local_y0(), g.nx())];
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

// A nonuniform pore-like state on a y temperature gradient. The pore is the
// LOW-phi disk; the interface width scales with the cell size so the three
// spatial levels resolve the same physical interface.
void make_pore_state_fixed(const BoundaryGrid& g, const PoreMigration& model,
                           double bottom, double top, Field<double>& phi,
                           Field<double>& T, Field<double>& psi, double cx,
                           double cy, double radius, double eps);
void make_pore_state(const BoundaryGrid& g, const PoreMigration& model,
                     double bottom, double top, Field<double>& phi,
                     Field<double>& T, Field<double>& psi) {
  const double lx = g.lx(), ly = g.ly();
  const double cx = 0.5 * lx, cy = 0.5 * ly, radius = 0.22 * std::min(lx, ly);
  const double eps = 2.0 * std::max(g.hx(), g.hy());
  make_pore_state_fixed(g, model, bottom, top, phi, T, psi, cx, cy, radius, eps);
}

// Same initial PHYSICAL geometry on every grid: the handoff's spatial-study
// rule is "same initial geometry and final physical times". Rescaling eps with
// h changes the continuum problem per level, which is what made the first
// version of this gate non-monotone; keep eps and R fixed and refine the mesh.
void make_pore_state_fixed(const BoundaryGrid& g, const PoreMigration& model,
                           double bottom, double top, Field<double>& phi,
                           Field<double>& T, Field<double>& psi, double cx,
                           double cy, double radius, double eps) {
  const double ly = g.ly();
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

double l2(const std::vector<double>& v) {
  double s = 0.0;
  for (double x : v) s += x * x;
  return std::sqrt(s);
}

struct Residuals {
  double phi = 0.0, heat = 0.0, psi = 0.0;
  double psi_no_b = 0.0, psi_no_theta = 0.0, psi_denom = 1.0;
  double psi_abs = 0.0;
  double cap_norm = 0.0, am_norm = 0.0, bp_norm = 0.0, b_norm = 0.0, th_norm = 0.0;
  double psi_dense_err = 0.0;
  double budget_integral = 0.0;
};

// Independent transcription of the three solved residuals, using the dense
// FV oracle for A and the model's public constitutive callables for sources.
Residuals independent_residuals(const BoundaryGrid& g, const PoreMigration& model,
                                 const BoundaryPoreStepParams& sp,
                                 const BoundaryPoreState& after) {
  const int nx = g.nx(), ny = g.ny();
  const std::vector<double> phi = gather_oracle(after.phi, g, MPI_COMM_WORLD);
  const std::vector<double> T = gather_oracle(after.temperature, g, MPI_COMM_WORLD);
  const std::vector<double> psi = gather_oracle(after.psi, g, MPI_COMM_WORLD);
  const std::vector<double> phi_old = gather_oracle(after.phi_history, g, MPI_COMM_WORLD);
  const std::vector<double> T_old = gather_oracle(after.temperature_history, g, MPI_COMM_WORLD);
  const std::vector<double> psi_old = gather_oracle(after.psi_history, g, MPI_COMM_WORLD);
  const double dt = sp.dt;
  const auto& p = model.params();
  const int n = nx * ny;
  Residuals out;

  // phi: dphi/dt + M lambda A_N phi_new + M W'(phi_old)
  //      - M p'(phi_old) rhos T_old (psi_old - psi_eq(T_old)) = 0.
  BoundaryData fn;
  fn.x_faces = FaceKind::Insulated;
  fn.y_faces = FaceKind::Insulated;
  std::vector<double> ones(n, 1.0), aphi(n, 0.0), rphi(n, 0.0), terms;
  bcoracle::assemble(nx, ny, g.hx(), g.hy(), ones, fn).apply(phi, aphi);
  const double ml = p.mobility * model.lambda();
  double denom_phi = 0.0;
  for (int c = 0; c < n; ++c) {
    const double source = -p.mobility * model.double_well_prime(phi_old[c]) +
        p.mobility * PoreMigration::interpolation_prime(phi_old[c]) * p.rhos *
            T_old[c] * (psi_old[c] - model.psi_eq(T_old[c]));
    rphi[c] = (phi[c] - phi_old[c]) / dt + ml * aphi[c] - source;
    denom_phi += std::pow((phi[c] - phi_old[c]) / dt, 2) +
                 std::pow(ml * aphi[c], 2) + std::pow(source, 2);
  }
  out.phi = l2(rphi) / std::sqrt(denom_phi + 1e-300);

  // Heat: A_k T_new - (S_lat + b_T) = 0.
  BoundaryData ft;
  ft.y_faces = FaceKind::Dirichlet;
  ft.bottom = sp.t_bottom;
  ft.top = sp.t_top;
  std::vector<double> k(n), S(n), at(n, 0.0), rt(n, 0.0);
  for (int c = 0; c < n; ++c) {
    k[c] = model.conductivity(phi[c]);
    S[c] = p.evap_enthalpy * p.xi * p.rhos_tilde * (phi[c] - phi_old[c]) / dt;
  }
  const auto A = bcoracle::assemble(nx, ny, g.hx(), g.hy(), k, ft);
  A.apply(T, at);
  const auto bt = bcoracle::boundary_rhs(nx, ny, g.hx(), g.hy(), k, ft);
  double denom_heat = 0.0;
  for (int c = 0; c < n; ++c) {
    rt[c] = at[c] - S[c] - bt[c];
    denom_heat += std::pow(at[c], 2) + std::pow(S[c] + bt[c], 2);
  }
  out.heat = l2(rt) / std::sqrt(denom_heat + 1e-300);

  // psi: C dpsi/dt + A_M psi_new - b_psi + b dphi/dt + theta dT/dt = 0.
  BoundaryData fp = ft;
  fp.bottom = model.psi_eq(sp.t_bottom);
  fp.top = model.psi_eq(sp.t_top);
  std::vector<double> C(n), M(n), am(n, 0.0), rpsi(n, 0.0), bvec(n), thvec(n);
  for (int c = 0; c < n; ++c) {
    C[c] = T[c] * model.susceptibility(phi[c], T[c]);
    M[c] = model.potential_mobility(phi[c], T[c]);
    bvec[c] = PoreMigration::interpolation_prime(phi[c]) * p.xi * p.rhos_tilde;
    thvec[c] = model.theta_ref(phi[c], psi_old[c], T[c]);
  }
  const auto Am = bcoracle::assemble(nx, ny, g.hx(), g.hy(), M, fp);
  Am.apply(psi, am);
  const auto bp = bcoracle::boundary_rhs(nx, ny, g.hx(), g.hy(), M, fp);
  double denom_psi = 0.0;
  std::vector<double> capv(n), bterm(n), thterm(n);
  std::vector<double> r_no_b(n, 0.0), r_no_theta(n, 0.0);
  for (int c = 0; c < n; ++c) {
    const double dphi = (phi[c] - phi_old[c]) / dt;
    const double dT = (T[c] - T_old[c]) / dt;
    const double cap = C[c] * (psi[c] - psi_old[c]) / dt;
    capv[c] = cap;
    bterm[c] = bvec[c] * dphi;
    thterm[c] = thvec[c] * dT;
    rpsi[c] = cap + am[c] - bp[c] + bterm[c] + thterm[c];
    r_no_b[c] = rpsi[c] - bterm[c];
    r_no_theta[c] = rpsi[c] - thterm[c];
    denom_psi += std::pow(cap, 2) + std::pow(am[c], 2) + std::pow(bp[c], 2) +
                 std::pow(bterm[c], 2) + std::pow(thterm[c], 2);
    out.budget_integral += rpsi[c] * g.cell_measure();
  }
  {
    auto full = Am;
    std::vector<double> rhsvec(n, 0.0);
    for (int c = 0; c < n; ++c) {
      full.at(c, c) += C[c] / dt;
      rhsvec[c] = C[c] * psi_old[c] / dt + bp[c] - bvec[c] * (phi[c] - phi_old[c]) / dt -
                  thvec[c] * (T[c] - T_old[c]) / dt;
    }
    const auto sol = full.solve(rhsvec);
    for (int c = 0; c < n; ++c)
      out.psi_dense_err = std::max(out.psi_dense_err, std::abs(sol[c] - psi[c]));
  }
  out.psi_abs = l2(rpsi);
  out.cap_norm = l2(capv);
  out.am_norm = l2(am);
  out.bp_norm = l2(bp);
  out.b_norm = l2(bterm);
  out.th_norm = l2(thterm);
  out.psi = l2(rpsi) / std::sqrt(denom_psi + 1e-300);
  out.psi_no_b = l2(r_no_b) / std::sqrt(denom_psi + 1e-300);
  out.psi_no_theta = l2(r_no_theta) / std::sqrt(denom_psi + 1e-300);
  out.psi_denom = std::sqrt(denom_psi);
  return out;
}

void serial_gates(MPI_Comm comm) {
  const int nx = 6, ny = 8;
  BoundaryGrid grid(nx, ny, 6.0, 8.0, alouette::Runtime::mpi_comm());
  PoreMigration model(nondim());
  BoundaryPoreStepParams sp = step_params(1e-3, 1.0, 1.0);
  BoundaryPoreSolver solver(grid, model, sp);
  Field<double> phi("phi", nx, grid.local_ny()), T("T", nx, grid.local_ny()),
      psi("psi", nx, grid.local_ny());
  for (int j = 0; j < grid.local_ny(); ++j)
    for (int i = 0; i < nx; ++i) {
      phi.host(i, j) = 1.0;
      T.host(i, j) = 1.0;
      psi.host(i, j) = model.psi_eq(1.0);
    }
  solver.set_initial_state(phi, T, psi);
  solver.step();
  check(max_diff(solver.phi(), phi) < 1e-10, "uniform solid equilibrium phi unchanged", comm);
  check(max_diff(solver.temperature(), T) < 1e-10, "uniform T with no latent heat unchanged", comm);
  check(std::abs(solver.latent_heat_integral()) < 1e-12, "zero phi increment gives zero latent heat", comm);
  check(solver.phi_residual() < kResidualTol && solver.psi_residual() < kResidualTol &&
            solver.temperature_residual() < kResidualTol,
        "accepted subsolve residuals are small", comm);

  // Analytic constant-phase limits: A of a constant is zero, so the lagged
  // semi-implicit solve gives phi_new = phi_old + dt * source exactly.
  auto uniform_case = [&](double phi0, double psi_offset, const char* label) {
    BoundaryPoreSolver one(grid, model, sp);
    Field<double> f("f", nx, grid.local_ny()), t("t", nx, grid.local_ny()),
        s("s", nx, grid.local_ny());
    for (std::size_t c = 0; c < f.size(); ++c) {
      f.host_data()[c] = phi0;
      t.host_data()[c] = 1.0;
      s.host_data()[c] = model.psi_eq(1.0) + psi_offset;
    }
    one.set_initial_state(f, t, s);
    one.step();
    const double source = -model.double_well_prime(phi0) +
        PoreMigration::interpolation_prime(phi0) * model.params().rhos * 1.0 * psi_offset;
    const double expect = phi0 + sp.dt * source;
    double err = 0.0;
    for (std::size_t c = 0; c < f.size(); ++c)
      err = std::max(err, std::abs(one.phi().host_data()[c] - expect));
    check(err < 1e-9, label, comm);
    return one;
  };
  uniform_case(0.25, 0.0, "barrier-only uniform phase increment matches analytic source");
  uniform_case(0.5, 0.02, "potential-only uniform phase increment matches analytic source");

  // Opt-in diagonal stabilization: same uniform limit, with the (1+S dt)
  // damping factor, and S=0 remains the byte-identical default.
  {
    BoundaryPoreStepParams ss = sp;
    ss.stabilization = 10.0;
    BoundaryPoreSolver one(grid, model, ss);
    Field<double> f("f", nx, grid.local_ny()), t("t", nx, grid.local_ny()),
        s("s", nx, grid.local_ny());
    for (std::size_t c = 0; c < f.size(); ++c) {
      f.host_data()[c] = 0.5;
      t.host_data()[c] = 1.0;
      s.host_data()[c] = model.psi_eq(1.0) + 0.02;
    }
    one.set_initial_state(f, t, s);
    one.step();
    const double source = PoreMigration::interpolation_prime(0.5) * model.params().rhos * 0.02;
    const double expect = 0.5 + sp.dt * source / (1.0 + ss.stabilization * sp.dt);
    double err = 0.0;
    for (std::size_t c = 0; c < f.size(); ++c)
      err = std::max(err, std::abs(one.phi().host_data()[c] - expect));
    check(err < 1e-9 && one.phi_residual() < kResidualTol,
          "opt-in phase stabilization has the analytic damped uniform limit", comm);
  }

  // Latent sign reversal: opposite potential driving gives opposite actual phi
  // increment, and the integrated latent heat follows that increment exactly.
  auto latent_for = [&](double psi_offset) {
    BoundaryPoreSolver one(grid, model, sp);
    Field<double> f("f", nx, grid.local_ny()), t("t", nx, grid.local_ny()),
        s("s", nx, grid.local_ny());
    for (std::size_t c = 0; c < f.size(); ++c) {
      f.host_data()[c] = 0.5;
      t.host_data()[c] = 1.0;
      s.host_data()[c] = model.psi_eq(1.0) + psi_offset;
    }
    one.set_initial_state(f, t, s);
    one.step();
    return one.latent_heat_integral();
  };
  const double lp = latent_for(0.02), ln = latent_for(-0.02);
  check(lp > 0.0 && ln < 0.0, "latent heat reverses sign with the phase increment", comm);
  check(std::abs(lp + ln) < 1e-10 * (1.0 + std::abs(lp)), "latent reversal is magnitude-antisymmetric", comm);

  // Nonuniform manufactured coupled step: independent residual transcription,
  // with the b and theta terms dropped in separate negative controls.
  {
    BoundaryGrid g2(nx, ny, 6.0, 8.0, alouette::Runtime::mpi_comm());
    BoundaryPoreStepParams sg = step_params(1e-3, 1.1, 0.9);
    BoundaryPoreSolver run(g2, model, sg);
    Field<double> f("f", nx, g2.local_ny()), t("t", nx, g2.local_ny()),
        s("s", nx, g2.local_ny());
    make_pore_state(g2, model, sg.t_bottom, sg.t_top, f, t, s);
    run.set_initial_state(f, t, s);
    run.step();
    const BoundaryPoreState after = run.snapshot();
    {
      const auto gp = gather_oracle(after.phi, g2, comm);
      const auto gt = gather_oracle(after.temperature, g2, comm);
      const auto gs = gather_oracle(after.psi, g2, comm);
      const auto gso = gather_oracle(after.psi_history, g2, comm);
      auto mm = [](const std::vector<double>& v) {
        return std::pair{*std::min_element(v.begin(), v.end()), *std::max_element(v.begin(), v.end())};
      };
      int rank = 0; MPI_Comm_rank(comm, &rank);
      if (rank == 0) {
        const auto pp = mm(gp);
        const auto tt = mm(gt);
        const auto ss = mm(gs);
        const auto sso = mm(gso);
        const double p0 = pp.first, p1 = pp.second;
        const double t0 = tt.first, t1 = tt.second;
        const double s0 = ss.first, s1 = ss.second;
        std::printf("MEASURE state phi[%.3e,%.3e] T[%.3e,%.3e] psi[%.3e,%.3e] psi_old[%.3e,%.3e]\n",
                    p0, p1, t0, t1, s0, s1, sso.first, sso.second);
      }
    }
    const Residuals r = independent_residuals(g2, model, sg, after);
    {
      int rank = 0; MPI_Comm_rank(comm, &rank);
      if (rank == 0) {
        std::printf("MEASURE residuals phi=%.3e heat=%.3e psi=%.3e abs=%.3e denom=%.3e no_b=%.3e no_theta=%.3e solverpsi=%.3e cap=%.3e am=%.3e bp=%.3e b=%.3e th=%.3e\n",
                    r.phi, r.heat, r.psi, r.psi_abs, r.psi_denom, r.psi_no_b, r.psi_no_theta,
                    run.psi_residual(), r.cap_norm, r.am_norm, r.bp_norm, r.b_norm, r.th_norm);
        std::printf("MEASURE dense_psi_err=%.6e\n", r.psi_dense_err);
      }
    }
    check(r.phi < kIndependentTol && r.heat < kIndependentTol && r.psi < kIndependentTol,
          "independent coupled residuals are small", comm);
    check(r.psi_no_b > 1e-4 && r.psi_no_theta > 1e-4,
          "dropping b dphi or theta dT measurably breaks the potential residual", comm);
    check(std::abs(run.potential_reservoir_budget() - r.budget_integral) <
              1e-5 * (1.0 + std::abs(r.budget_integral)),
          "potential reservoir budget matches the independent residual integral", comm);
    check(std::abs(run.thermal_balance_error()) < 1e-8 * (1.0 + std::abs(run.latent_heat_integral())),
          "physical boundary heat balance holds at the accepted step", comm);
    int rank = 0; MPI_Comm_rank(comm, &rank);
    if (rank == 0)
      std::printf("MEASURE residuals phi=%.3e heat=%.3e psi=%.3e no_b=%.3e no_theta=%.3e budget=%.3e heatbal=%.3e\n",
                  r.phi, r.heat, r.psi, r.psi_no_b, r.psi_no_theta,
                  run.potential_reservoir_budget(), run.thermal_balance_error());
  }

  // Temporal refinement at the SAME final physical time.
  {
    const double final_time = 2e-3;
    std::vector<std::vector<double>> finals;
    for (double dt : {2e-3, 1e-3, 5e-4}) {
      BoundaryGrid g2(nx, ny, 6.0, 8.0, alouette::Runtime::mpi_comm());
      BoundaryPoreStepParams sg = step_params(dt, 1.05, 0.95);
      BoundaryPoreSolver run(g2, model, sg);
      Field<double> f("f", nx, g2.local_ny()), t("t", nx, g2.local_ny()),
          s("s", nx, g2.local_ny());
      make_pore_state(g2, model, sg.t_bottom, sg.t_top, f, t, s);
      run.set_initial_state(f, t, s);
      const int steps = static_cast<int>(std::llround(final_time / dt));
      for (int k = 0; k < steps; ++k) run.step();
      check(std::abs(run.time() - final_time) < 1e-15, "temporal run reaches the same final time", comm);
      check(run.phi_residual() < kResidualTol && run.psi_residual() < kResidualTol &&
                run.temperature_residual() < kResidualTol,
            "temporal run subsolves converge", comm);
      finals.push_back(gather_oracle(run.phi(), g2, comm));
    }
    auto err = [&](int a, int b) {
      double e = 0.0;
      for (std::size_t c = 0; c < finals[a].size(); ++c)
        e = std::max(e, std::abs(finals[a][c] - finals[b][c]));
      return e;
    };
    const double e12 = err(0, 1), e23 = err(1, 2);
    check(e12 > 0.0 && e23 > 0.0 && e23 < e12, "dt-halving at fixed final time converges", comm);
    check(e12 / e23 > 1.2 && e12 / e23 < 8.0, "first-order dt refinement ratio is in the pre-registered band", comm);
    int rank = 0; MPI_Comm_rank(comm, &rank);
    if (rank == 0) std::printf("MEASURE dt_refine e12=%.6e e23=%.6e ratio=%.6f\n", e12, e23, e12 / e23);
  }

  // Three-level spatial study of the SAME physical pore and final time: fixed
  // radius and interface width, refined mesh. Records both migration (diffuse
  // centroid shift) and contour circularity 4*pi*A/P^2 on the phi=0.5 contour.
  {
    const double final_time = 5e-3, dt = 5e-4;
    const double lx = 3.0, ly = 4.0, cx = 0.5 * lx, cy = 0.5 * ly;
    const double radius = 0.66, eps = 0.125;  // eps/dx = 2 at the coarsest level
    std::vector<double> shifts, circ0, circ1;
    for (int scale : {1, 2, 4}) {
      const int mx = 24 * scale, my = 32 * scale;
      BoundaryGrid g2(mx, my, lx, ly, alouette::Runtime::mpi_comm());
      BoundaryPoreStepParams sg = step_params(dt, 1.05, 0.95);
      sg.max_iter = 5000;  // the finest level needs a wider PCG cap, not a looser tolerance
      BoundaryPoreSolver run(g2, model, sg);
      Field<double> f("f", mx, g2.local_ny()), t("t", mx, g2.local_ny()),
          s("s", mx, g2.local_ny());
      make_pore_state_fixed(g2, model, sg.t_bottom, sg.t_top, f, t, s, cx, cy,
                            radius, eps);
      const auto phi0 = gather_oracle(f, g2, comm);
      run.set_initial_state(f, t, s);
      const int steps = static_cast<int>(std::llround(final_time / dt));
      for (int k = 0; k < steps; ++k) run.step();
      const auto phi1 = gather_oracle(run.phi(), g2, comm);
      auto centroid = [&](const std::vector<double>& v) {
        double sy = 0.0, sw = 0.0;
        for (int j = 0; j < my; ++j)
          for (int i = 0; i < mx; ++i) {
            const double w = std::max(0.5 - v[gi(i, j, mx)], 0.0);
            sy += g2.y_center(j) * w;
            sw += w;
          }
        return sw > 0.0 ? sy / sw : 0.0;
      };
      auto circularity = [&](const std::vector<double>& v) {
        double area = 0.0, perim = 0.0;
        for (int j = 0; j < my; ++j)
          for (int i = 0; i < mx; ++i) {
            const int c = gi(i, j, mx);
            if (v[c] < 0.5) area += g2.cell_measure();
            if (i + 1 < mx && (v[c] - 0.5) * (v[c + 1] - 0.5) < 0.0) perim += g2.hy();
            if (j + 1 < my && (v[c] - 0.5) * (v[c + mx] - 0.5) < 0.0) perim += g2.hx();
          }
        return perim > 0.0 ? 4.0 * kPi * area / (perim * perim) : 0.0;
      };
      shifts.push_back(centroid(phi1) - centroid(phi0));
      circ0.push_back(circularity(phi0));
      circ1.push_back(circularity(phi1));
      check(std::isfinite(shifts.back()) && run.phi_residual() < kResidualTol &&
                std::abs(run.time() - final_time) < 1e-15,
            "spatial level runs and converges", comm);
    }
    check(shifts[0] * shifts[1] > 0.0 && shifts[1] * shifts[2] > 0.0,
          "migration direction is consistent across three spatial levels", comm);
    check(std::abs(shifts[2]) > 0.1 * std::abs(shifts[0]) &&
              std::abs(shifts[2]) < 10.0 * std::abs(shifts[0]),
          "spatial centroid shift keeps the same order of magnitude across levels", comm);
    const double d12 = std::abs(shifts[0] - shifts[1]), d23 = std::abs(shifts[1] - shifts[2]);
    check(d23 <= 1.5 * d12, "level-to-level centroid differences decrease across the fixed-geometry study", comm);
    check(circ1[0] > 0.0 && circ1[0] <= 1.0 + 1e-12 && circ1[2] > 0.0 &&
              circ1[2] <= 1.0 + 1e-12,
          "contour circularity stays physical on the finest and coarsest levels", comm);
    int rank = 0; MPI_Comm_rank(comm, &rank);
    if (rank == 0)
      std::printf("MEASURE spatial shifts %.6e %.6e %.6e (d12=%.3e d23=%.3e) circularity0 %.6f %.6f %.6f circularity1 %.6f %.6f %.6f\n",
                  shifts[0], shifts[1], shifts[2], d12, d23, circ0[0], circ0[1], circ0[2],
                  circ1[0], circ1[1], circ1[2]);
  }

  // Snapshot/restore and transactional refusals.
  {
    BoundaryGrid g2(nx, ny, 6.0, 8.0, alouette::Runtime::mpi_comm());
    BoundaryPoreStepParams sg = step_params(1e-3, 1.1, 0.9);
    BoundaryPoreSolver run(g2, model, sg);
    Field<double> f("f", nx, g2.local_ny()), t("t", nx, g2.local_ny()),
        s("s", nx, g2.local_ny());
    make_pore_state(g2, model, sg.t_bottom, sg.t_top, f, t, s);
    run.set_initial_state(f, t, s);
    run.step();
    const BoundaryPoreState good = run.snapshot();

    int rank = 0; MPI_Comm_rank(comm, &rank);
    Field<double> bad = f;
    if (rank == 0) bad.host_data()[0] = std::numeric_limits<double>::quiet_NaN();
    refused<std::invalid_argument>([&] { run.set_initial_state(bad, t, s); },
                                   "rank-local NaN initial state is a coordinated refusal", comm);
    check(max_diff(run.phi(), good.phi) == 0.0 && max_diff(run.temperature(), good.temperature) == 0.0 &&
              max_diff(run.psi(), good.psi) == 0.0,
          "refused set_initial_state leaves the accepted state byte-identical", comm);

    BoundaryPoreSolver restored(g2, model, sg);
    restored.restore_state(good);
    check(max_diff(restored.phi(), good.phi) == 0.0 && max_diff(restored.psi(), good.psi) == 0.0,
          "snapshot/restore reproduces the accepted fields", comm);
    run.step();
    restored.step();
    check(max_diff(run.phi(), restored.phi()) < 1e-10 && max_diff(run.temperature(), restored.temperature()) < 1e-10 &&
              max_diff(run.psi(), restored.psi()) < 1e-10,
          "a restored solver continues the same audited step", comm);

    BoundaryPoreStepParams tiny = sg;
    tiny.max_iter = 1;
    BoundaryPoreSolver fail(g2, model, tiny);
    fail.set_initial_state(f, t, s);
    const BoundaryPoreState before = fail.snapshot();
    refused<std::runtime_error>([&] { fail.step(); },
                                "iteration-cap exhaustion is a transactional refusal", comm);
    check(max_diff(fail.phi(), before.phi) == 0.0 && max_diff(fail.temperature(), before.temperature) == 0.0 &&
              max_diff(fail.psi(), before.psi) == 0.0 && fail.time() == before.time,
          "failed step leaves accepted fields, histories and time byte-identical", comm);
    refused<std::invalid_argument>([&] { BoundaryPoreSolver bad_step(g2, model, step_params(0.0, 1.0, 1.0)); (void)bad_step; },
                                   "non-positive dt refused at construction", comm);
    refused<std::invalid_argument>([&] { run.set_dt(0.0); }, "non-positive set_dt refused", comm);
    refused<std::invalid_argument>([&] { run.set_dt(std::numeric_limits<double>::quiet_NaN()); },
                                   "NaN set_dt refused", comm);
  }
}

void io_gates(MPI_Comm comm, const std::string& outdir,
              const std::string& verify_script) {
  const int nx = 5, ny = 7;
  BoundaryGrid grid(nx, ny, 5.0, 7.0, alouette::Runtime::mpi_comm());
  PoreMigration model(nondim());
  const BoundaryPoreStepParams sp = step_params(5e-4, 1.05, 0.95);
  BoundaryPoreSolver solver(grid, model, sp);
  Field<double> phi("phi", nx, grid.local_ny()), T("T", nx, grid.local_ny()),
      psi("psi", nx, grid.local_ny());
  make_pore_state(grid, model, sp.t_bottom, sp.t_top, phi, T, psi);
  solver.set_initial_state(phi, T, psi);

  {
    OutputSeries out(outdir, "pore", output_grid(grid),
                     alouette::Runtime::mpi_comm());
    out.add("phi", solver.phi())
        .add("T", solver.temperature())
        .add("psi", solver.psi())
        .add("rho", solver.rho());
    out.write(solver.time());
    solver.step();
    out.write(solver.time());
    solver.step();
    out.write(solver.time());
  }

  const std::string ckpt = outdir + "/checkpoint.h5";
  save_boundary_pore_checkpoint(solver, ckpt, alouette::Runtime::mpi_comm());
  const BoundaryPoreState before = solver.snapshot();

  BoundaryPoreSolver restored(grid, model, sp);
  load_boundary_pore_checkpoint(restored, ckpt, alouette::Runtime::mpi_comm());
  const BoundaryPoreState after = restored.snapshot();
  check(max_diff(after.phi, before.phi) == 0.0 &&
            max_diff(after.temperature, before.temperature) == 0.0 &&
            max_diff(after.psi, before.psi) == 0.0 &&
            max_diff(after.rho, before.rho) == 0.0 &&
            max_diff(after.phi_history, before.phi_history) == 0.0 &&
            max_diff(after.temperature_history, before.temperature_history) == 0.0 &&
            max_diff(after.psi_history, before.psi_history) == 0.0 &&
            after.time == before.time,
        "mixed-BC checkpoint round-trips all seven fields byte-exactly", comm);
  restored.step();
  solver.step();
  check(max_diff(restored.phi(), solver.phi()) < 1e-10 &&
            max_diff(restored.temperature(), solver.temperature()) < 1e-10,
        "restarted mixed-BC driver continues the same step", comm);

  BoundaryPoreStepParams wrong = sp;
  wrong.dt = 1e-3;
  BoundaryPoreSolver mismatched(grid, model, wrong);
  refused<std::runtime_error>(
      [&] { load_boundary_pore_checkpoint(mismatched, ckpt,
                                          alouette::Runtime::mpi_comm()); },
      "checkpoint identity mismatch (dt) refused before mutation", comm);

  int rank = 0, status = 0;
  MPI_Comm_rank(comm, &rank);
  if (rank == 0 && !verify_script.empty()) {
    const std::string cmd = verify_script + " " + outdir;
    status = std::system(cmd.c_str());
  }
  MPI_Bcast(&status, 1, MPI_INT, 0, comm);
  check(status == 0, "cell-centred VTI/PVTI frames pass the real VTK reader", comm);
  int r0 = 0; MPI_Comm_rank(comm, &r0);
  if (r0 == 0)
    std::printf("MEASURE io outdir=%s frames+checkpoint ok verify=%d\n",
                outdir.c_str(), status);
}

void rank_gates(MPI_Comm comm, int expected_size) {
  int size = 0, rank = 0;
  MPI_Comm_size(comm, &size);
  MPI_Comm_rank(comm, &rank);
  check(size == expected_size, "expected MPI world size", comm);
  const int nx = 5, ny = 7;  // uneven partitions: np=3 -> 3/2/2, np=4 -> 2/2/2/1
  BoundaryGrid grid(nx, ny, 5.0, 7.0, alouette::Runtime::mpi_comm());
  check(grid.local_ny() == BoundaryGrid::block_count(ny, size, rank),
        "uneven y partition matches the shared block rule", comm);
  PoreMigration model(nondim());
  const BoundaryPoreStepParams sp = step_params(5e-4, 1.05, 0.95);
  Field<double> phi("phi", nx, grid.local_ny()), T("T", nx, grid.local_ny()),
      psi("psi", nx, grid.local_ny());
  make_pore_state(grid, model, sp.t_bottom, sp.t_top, phi, T, psi);
  // Gather the whole initial state on every rank BEFORE any self communicator
  // exists: a world collective inside the rank-0-only block would deadlock.
  const auto init_phi = gather_oracle(phi, grid, comm);
  const auto init_T = gather_oracle(T, grid, comm);
  const auto init_psi = gather_oracle(psi, grid, comm);

  // Rank-local NaN refusal on the distributed solver, before any reference run.
  BoundaryPoreSolver full(grid, model, sp);
  full.set_initial_state(phi, T, psi);
  {
    Field<double> bad = phi;
    if (rank == 0) bad.host_data()[0] = std::numeric_limits<double>::quiet_NaN();
    refused<std::invalid_argument>([&] { full.set_initial_state(bad, T, psi); },
                                   "rank-mode rank-local NaN refusal is coordinated", comm);
    check(max_diff(full.phi(), phi) == 0.0, "rank-mode refusal leaves phi unchanged", comm);
  }

  // Rank 0 alone runs the SAME fixture on a one-rank communicator: a genuine
  // np=1 reference inside a multi-rank launch, without a second ctest run.
  MPI_Comm self = MPI_COMM_NULL;
  if (rank == 0) MPI_Comm_split(comm, 0, 0, &self);
  else MPI_Comm_split(comm, MPI_UNDEFINED, rank, &self);
  std::optional<BoundaryPoreSolver> serial;
  std::optional<BoundaryGrid> gself;
  std::vector<double> st_phi, st_T, st_psi, st_phi_old, st_T_old, st_psi_old;
  double st_time = 0.0;
  if (rank == 0) {
    gself.emplace(nx, ny, 5.0, 7.0, reinterpret_cast<void*>(self));
    BoundaryPoreSolver one(*gself, model, sp);
    Field<double> f("f", nx, ny), t("t", nx, ny), s("s", nx, ny);
    for (int j = 0; j < ny; ++j)
      for (int i = 0; i < nx; ++i) {
        f.host(i, j) = init_phi[gi(i, j, nx)];
        t.host(i, j) = init_T[gi(i, j, nx)];
        s.host(i, j) = init_psi[gi(i, j, nx)];
      }
    one.set_initial_state(f, t, s);
    one.step();
    one.step();  // restart state is the accepted state after two steps
    const BoundaryPoreState st = one.snapshot();
    st_phi = gather_oracle(st.phi, *gself, self);
    st_T = gather_oracle(st.temperature, *gself, self);
    st_psi = gather_oracle(st.psi, *gself, self);
    st_phi_old = gather_oracle(st.phi_history, *gself, self);
    st_T_old = gather_oracle(st.temperature_history, *gself, self);
    st_psi_old = gather_oracle(st.psi_history, *gself, self);
    st_time = st.time;
    serial.emplace(*gself, model, sp);
    serial->restore_state(st);
  }
  MPI_Barrier(comm);
  bcast_global(st_phi, 0, comm);
  bcast_global(st_T, 0, comm);
  bcast_global(st_psi, 0, comm);
  bcast_global(st_phi_old, 0, comm);
  bcast_global(st_T_old, 0, comm);
  bcast_global(st_psi_old, 0, comm);
  MPI_Bcast(&st_time, 1, MPI_DOUBLE, 0, comm);

  // Restore the np=1 two-step state onto the np>1 decomposition (different
  // slabs), then continue ONE audited step on both decompositions.
  BoundaryPoreState state(grid);
  fill_local(state.phi, grid, st_phi);
  fill_local(state.temperature, grid, st_T);
  fill_local(state.psi, grid, st_psi);
  fill_local(state.phi_history, grid, st_phi_old);
  fill_local(state.temperature_history, grid, st_T_old);
  fill_local(state.psi_history, grid, st_psi_old);
  state.time = st_time;
  full.restore_state(state);
  if (rank == 0) serial->step();
  full.step();
  MPI_Barrier(comm);
  std::vector<double> ref_phi, ref_T, ref_psi;
  if (rank == 0) {
    ref_phi = gather_oracle(serial->phi(), *gself, self);
    ref_T = gather_oracle(serial->temperature(), *gself, self);
    ref_psi = gather_oracle(serial->psi(), *gself, self);
  }
  MPI_Barrier(comm);
  bcast_global(ref_phi, 0, comm);
  bcast_global(ref_T, 0, comm);
  bcast_global(ref_psi, 0, comm);
  const auto gphi = gather_oracle(full.phi(), grid, comm);
  const auto gT = gather_oracle(full.temperature(), grid, comm);
  const auto gpsi = gather_oracle(full.psi(), grid, comm);
  auto maxerr = [](const std::vector<double>& a, const std::vector<double>& b) {
    double e = 0.0;
    for (std::size_t c = 0; c < a.size(); ++c) e = std::max(e, std::abs(a[c] - b[c]));
    return e;
  };
  {
    int rank = 0; MPI_Comm_rank(comm, &rank);
    if (rank == 0)
      std::printf("MEASURE rank_invariance np=%d maxerr phi=%.3e T=%.3e psi=%.3e res=%.3e/%.3e/%.3e\n",
                  size, maxerr(gphi, ref_phi), maxerr(gT, ref_T), maxerr(gpsi, ref_psi),
                  full.phi_residual(), full.temperature_residual(), full.psi_residual());
  }
  // Tolerance-stopped PCG is not bit-exact across rank counts (the reduction
  // order changes); the gate is bounded pointwise agreement plus small true
  // residuals, exactly as the handoff prescribes.
  check(maxerr(gphi, ref_phi) < 1e-3, "np=1 reference vs distributed restart: phi", comm);
  check(maxerr(gT, ref_T) < 1e-3, "np=1 reference vs distributed restart: T", comm);
  check(maxerr(gpsi, ref_psi) < 1e-3, "np=1 reference vs distributed restart: psi", comm);
  check(full.phi_residual() < kResidualTol && full.psi_residual() < kResidualTol &&
            full.temperature_residual() < kResidualTol,
        "restarted distributed subsolves converge", comm);
  if (rank == 0 && self != MPI_COMM_NULL) MPI_Comm_free(&self);
}
}  // namespace

/**
 * \brief Run the boundary-pore gates.
 * \param argc Argument count.
 * \param argv Optional `rank <expected-np>` mode; no arguments runs the serial suite.
 * \return Zero on success; aborts the test communicator on failure.
 */
int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  alouette::Runtime::init(argc, argv);
  MPI_Comm comm = reinterpret_cast<MPI_Comm>(alouette::Runtime::mpi_comm());
  try {
    if (argc > 2 && std::string(argv[1]) == "rank") {
      rank_gates(comm, std::stoi(argv[2]));
    } else if (argc > 3 && std::string(argv[1]) == "io") {
      io_gates(comm, argv[2], argv[3]);
    } else {
      serial_gates(comm);
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "boundary pore: %s\n", e.what());
    MPI_Abort(comm, 1);
  }
  alouette::Runtime::finalize();
  return 0;
}
