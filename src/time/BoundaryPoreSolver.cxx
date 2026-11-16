// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file BoundaryPoreSolver.cxx
 * \brief BoundaryPoreSolver: audited staggered phi -> steady T -> psi driver.
 * \author Tommaso Barani
 */
#include "alouette/time/BoundaryPoreSolver.h"

#include "alouette/core/Collective.h"
#include "alouette/fft/DistributedRealTransform.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <mpi.h>

namespace alouette {
namespace time {
namespace {

using thermal::BoundaryData;
using thermal::FaceKind;

/// Volume-weighted global inner product `<a,b>_V`.
double weighted_inner(const core::BoundaryGrid& g, const Field<double>& a,
                      const Field<double>& b) {
  const double* x = a.host_data();
  const double* y = b.host_data();
  double local = 0.0;
  const std::size_t n = a.size();
  for (std::size_t c = 0; c < n; ++c) local += x[c] * y[c];
  local *= g.cell_measure();
  double global = 0.0;
  MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM,
                reinterpret_cast<MPI_Comm>(g.communicator()));
  return global;
}

/// Volume-weighted global L2 norm.
double weighted_norm(const core::BoundaryGrid& g, const Field<double>& v) {
  return std::sqrt(weighted_inner(g, v, v));
}

/// Harmonic face conductance; zero when both sides are zero (mobility may vanish).
double harmonic_face(double kc, double kn) {
  const double s = kc + kn;
  return (s > 0.0) ? 2.0 * kc * kn / s : 0.0;
}

}  // namespace

BoundaryPoreSolver::BoundaryPoreSolver(core::BoundaryGrid grid,
                                       const PoreMigration& model,
                                       BoundaryPoreStepParams step)
    : grid_(std::move(grid)),
      model_(model),
      step_(step),
      phi_("bc_phi", grid_.nx(), grid_.local_ny()),
      T_("bc_T", grid_.nx(), grid_.local_ny()),
      psi_("bc_psi", grid_.nx(), grid_.local_ny()),
      rho_("bc_rho", grid_.nx(), grid_.local_ny()),
      phi_old_("bc_phi_old", grid_.nx(), grid_.local_ny()),
      T_old_("bc_T_old", grid_.nx(), grid_.local_ny()),
      psi_old_("bc_psi_old", grid_.nx(), grid_.local_ny()) {
  if (!std::isfinite(step_.dt) || step_.dt <= 0.0 || step_.max_iter < 1 ||
      !std::isfinite(step_.rtol) || step_.rtol < 0.0 ||
      !std::isfinite(step_.atol) || step_.atol <= 0.0 ||
      !std::isfinite(step_.stabilization) || step_.stabilization < 0.0 ||
      !std::isfinite(step_.t_bottom) || !std::isfinite(step_.t_top) ||
      step_.t_bottom <= 0.0 || step_.t_top <= 0.0) {
    throw std::invalid_argument(
        "BoundaryPoreSolver: invalid step parameters (need finite positive dt, "
        "t_bottom, t_top and atol, max_iter >= 1, finite rtol >= 0)");
  }
  for (std::size_t c = 0; c < phi_.size(); ++c) {
    phi_.host_data()[c] = 0.0;
    T_.host_data()[c] = step_.t_bottom;
    psi_.host_data()[c] = 0.0;
    rho_.host_data()[c] = 0.0;
    phi_old_.host_data()[c] = 0.0;
    T_old_.host_data()[c] = step_.t_bottom;
    psi_old_.host_data()[c] = 0.0;
  }
}

std::string BoundaryPoreSolver::validate_field(const Field<double>& f,
                                               bool require_positive,
                                               const char* name) const {
  const auto want = phi_.shape3();
  bool ok = (f.shape3() == want);
  std::string why;
  if (!ok) {
    why = std::string(name) + " has wrong local slab shape";
  } else {
    const double* v = f.host_data();
    for (std::size_t c = 0; c < f.size(); ++c) {
      if (!std::isfinite(v[c]) || (require_positive && v[c] <= 0.0)) {
        ok = false;
        why = std::string(name) + " must be finite" +
              (require_positive ? " and positive" : "") + " at every cell";
        break;
      }
    }
  }
  return core::collective_failure(ok, why, grid_.communicator());
}

void BoundaryPoreSolver::set_initial_state(const Field<double>& phi,
                                           const Field<double>& T,
                                           const Field<double>& psi) {
  for (const auto& item : {std::pair{&phi, "phi"}, std::pair{&psi, "psi"}}) {
    const std::string refusal = validate_field(*item.first, false, item.second);
    if (!refusal.empty()) throw std::invalid_argument("BoundaryPoreSolver: " + refusal);
  }
  const std::string refusal = validate_field(T, true, "T");
  if (!refusal.empty()) throw std::invalid_argument("BoundaryPoreSolver: " + refusal);
  phi_ = phi;
  T_ = T;
  psi_ = psi;
  phi_old_ = phi;
  T_old_ = T;
  psi_old_ = psi;
  rho_ = psi;  // replaced below; keeps the buffer initialised
  const int nx = grid_.nx();
  const int ny = grid_.local_ny();
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      rho_.host(i, j) = model_.rho_of(phi_.host(i, j), psi_.host(i, j), T_.host(i, j));
    }
  }
  time_ = 0.0;
}

void BoundaryPoreSolver::set_dt(double dt) {
  bool ok = std::isfinite(dt) && dt > 0.0;
  std::string refusal =
      core::collective_failure(ok, "dt must be positive and finite", grid_.communicator());
  if (!refusal.empty()) throw std::invalid_argument("BoundaryPoreSolver: " + refusal);
  double mn = dt, mx = dt;
  MPI_Comm comm = reinterpret_cast<MPI_Comm>(grid_.communicator());
  MPI_Allreduce(&dt, &mn, 1, MPI_DOUBLE, MPI_MIN, comm);
  MPI_Allreduce(&dt, &mx, 1, MPI_DOUBLE, MPI_MAX, comm);
  refusal = core::collective_failure(mn == mx, "dt differs across ranks",
                                     grid_.communicator());
  if (!refusal.empty()) throw std::invalid_argument("BoundaryPoreSolver: " + refusal);
  step_.dt = dt;
}

BoundaryPoreState BoundaryPoreSolver::snapshot() const {
  BoundaryPoreState state(grid_);
  state.phi = phi_;
  state.temperature = T_;
  state.psi = psi_;
  state.rho = rho_;
  state.phi_history = phi_old_;
  state.temperature_history = T_old_;
  state.psi_history = psi_old_;
  state.time = time_;
  return state;
}

void BoundaryPoreSolver::restore_state(const BoundaryPoreState& state) {
  const auto want = phi_.shape3();
  bool ok = state.time >= 0.0 && std::isfinite(state.time);
  std::string why = ok ? "" : "state time must be finite and non-negative";
  const Field<double>* fields[7] = {&state.phi, &state.temperature, &state.psi,
                                    &state.rho, &state.phi_history,
                                    &state.temperature_history, &state.psi_history};
  const char* names[7] = {"phi", "temperature", "psi", "rho", "phi history",
                          "temperature history", "psi history"};
  const bool positive[7] = {false, true, false, false, false, true, false};
  for (int f = 0; f < 7 && ok; ++f) {
    if (fields[f]->shape3() != want) {
      ok = false;
      why = std::string(names[f]) + " has wrong local slab shape";
      break;
    }
    const double* v = fields[f]->host_data();
    for (std::size_t c = 0; c < fields[f]->size(); ++c) {
      if (!std::isfinite(v[c]) || (positive[f] && v[c] <= 0.0)) {
        ok = false;
        why = std::string(names[f]) + " must be finite" +
              (positive[f] ? " and positive" : "") + " at every cell";
        break;
      }
    }
  }
  const std::string refusal =
      core::collective_failure(ok, why, grid_.communicator());
  if (!refusal.empty()) throw std::invalid_argument("BoundaryPoreSolver: " + refusal);
  phi_ = state.phi;
  T_ = state.temperature;
  psi_ = state.psi;
  phi_old_ = state.phi_history;
  T_old_ = state.temperature_history;
  psi_old_ = state.psi_history;
  time_ = state.time;
  const int nx = grid_.nx();
  const int ny = grid_.local_ny();
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      rho_.host(i, j) = model_.rho_of(phi_.host(i, j), psi_.host(i, j), T_.host(i, j));
    }
  }
}

void BoundaryPoreSolver::pad_y_slab(const double* slab,
                                    std::vector<double>& padded) const {
  const int local_ny = grid_.local_ny();
  const int nx = grid_.nx();
  const std::size_t row = static_cast<std::size_t>(nx);
  padded.assign(row * static_cast<std::size_t>(local_ny + 2), 0.0);
  std::copy(slab, slab + row * static_cast<std::size_t>(local_ny),
            padded.begin() + static_cast<std::ptrdiff_t>(row));
  MPI_Comm comm = reinterpret_cast<MPI_Comm>(grid_.communicator());
  int rank = grid_.rank();
  const int below = (rank == 0) ? MPI_PROC_NULL : rank - 1;
  const int above = (rank == grid_.size() - 1) ? MPI_PROC_NULL : rank + 1;
  MPI_Sendrecv(&padded[row], nx, MPI_DOUBLE, below, 0,
               &padded[row * static_cast<std::size_t>(local_ny + 1)], nx, MPI_DOUBLE,
               above, 0, comm, MPI_STATUS_IGNORE);
  MPI_Sendrecv(&padded[row * static_cast<std::size_t>(local_ny)], nx, MPI_DOUBLE, above,
               0, &padded[0], nx, MPI_DOUBLE, below, 0, comm, MPI_STATUS_IGNORE);
}

void BoundaryPoreSolver::apply_fv(const Field<double>& k, const Field<double>& mass,
                                  const BoundaryData& faces, const Field<double>& u,
                                  Field<double>& out) const {
  if (k.shape3() != u.shape3() || mass.shape3() != u.shape3() ||
      out.shape3() != u.shape3()) {
    throw std::invalid_argument("BoundaryPoreSolver::apply_fv: slab shape mismatch");
  }
  if (faces.x_faces == FaceKind::Dirichlet) {
    throw std::invalid_argument("BoundaryPoreSolver: x-Dirichlet is not a v1 case");
  }
  const int nx = grid_.nx();
  const int ny = grid_.local_ny();
  const double ihx2 = 1.0 / (grid_.hx() * grid_.hx());
  const double ihy2 = 1.0 / (grid_.hy() * grid_.hy());
  const bool yd = (faces.y_faces == FaceKind::Dirichlet);
  std::vector<double> kp, up;
  pad_y_slab(k.host_data(), kp);
  pad_y_slab(u.host_data(), up);
  const std::size_t row = static_cast<std::size_t>(nx);
  const double* m = mass.host_data();
  const double* kd = k.host_data();
  const double* ud = u.host_data();
  double* w = out.host_data();
  for (int j = 0; j < ny; ++j) {
    const int gj = grid_.local_y0() + j;
    const std::size_t pr = row * static_cast<std::size_t>(j + 1);  // padded row of local j
    for (int i = 0; i < nx; ++i) {
      const std::size_t c = static_cast<std::size_t>(i) + row * static_cast<std::size_t>(j);
      const double kc = kd[c];
      double v = m[c] * ud[c];
      if (i > 0) {
        const double kf = harmonic_face(kc, kp[pr + static_cast<std::size_t>(i - 1)]);
        v += kf * (ud[c] - up[pr + static_cast<std::size_t>(i - 1)]) * ihx2;
      }
      if (i < nx - 1) {
        const double kf = harmonic_face(kc, kp[pr + static_cast<std::size_t>(i + 1)]);
        v += kf * (ud[c] - up[pr + static_cast<std::size_t>(i + 1)]) * ihx2;
      }
      if (j > 0) {
        const double kf = harmonic_face(kc, kp[pr - row + static_cast<std::size_t>(i)]);
        v += kf * (ud[c] - up[pr - row + static_cast<std::size_t>(i)]) * ihy2;
      } else if (yd && gj == 0) {
        v += 2.0 * kc * ihy2 * ud[c];
      }
      if (j < ny - 1) {
        const double kf = harmonic_face(kc, kp[pr + row + static_cast<std::size_t>(i)]);
        v += kf * (ud[c] - up[pr + row + static_cast<std::size_t>(i)]) * ihy2;
      } else if (yd && gj == grid_.ny() - 1) {
        v += 2.0 * kc * ihy2 * ud[c];
      }
      w[c] = v;
    }
  }
}

void BoundaryPoreSolver::boundary_rhs(const Field<double>& k, const BoundaryData& faces,
                                      Field<double>& b) const {
  const int nx = grid_.nx();
  const int ny = grid_.local_ny();
  const double ihy2 = 1.0 / (grid_.hy() * grid_.hy());
  const double* kd = k.host_data();
  double* w = b.host_data();
  for (std::size_t c = 0; c < b.size(); ++c) w[c] = 0.0;
  if (faces.y_faces != FaceKind::Dirichlet) return;
  if (grid_.local_y0() == 0) {
    for (int i = 0; i < nx; ++i) w[i] += 2.0 * kd[i] * faces.bottom * ihy2;
  }
  if (grid_.local_y0() + ny == grid_.ny()) {
    for (int i = 0; i < nx; ++i) {
      const std::size_t c = static_cast<std::size_t>(i) +
                            static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny - 1);
      w[c] += 2.0 * kd[c] * faces.top * ihy2;
    }
  }
}

int BoundaryPoreSolver::pcg_solve(const Field<double>& k, const Field<double>& mass,
                                  double mass_ref, const BoundaryData& faces,
                                  const Field<double>& rhs, Field<double>& x) {
  const fft::RealBasis bx = (faces.x_faces == FaceKind::Dirichlet)
                                ? fft::RealBasis::SineII
                                : fft::RealBasis::CosineII;
  const fft::RealBasis by = (faces.y_faces == FaceKind::Dirichlet)
                                ? fft::RealBasis::SineII
                                : fft::RealBasis::CosineII;
  fft::DistributedRealTransform tr(grid_, bx, by);
  double kmin = *std::min_element(k.host_data(), k.host_data() + k.size());
  double kmax = *std::max_element(k.host_data(), k.host_data() + k.size());
  double kmin_global = 0.0, kmax_global = 0.0;
  MPI_Allreduce(&kmin, &kmin_global, 1, MPI_DOUBLE, MPI_MIN,
                reinterpret_cast<MPI_Comm>(grid_.communicator()));
  MPI_Allreduce(&kmax, &kmax_global, 1, MPI_DOUBLE, MPI_MAX,
                reinterpret_cast<MPI_Comm>(grid_.communicator()));
  kmin = kmin_global;
  kmax = kmax_global;
  const double k0 = 0.5 * (kmin + kmax);

  Field<double> ax("ax", x.shape().data()[0], x.shape().data()[1]);
  Field<double> r("r", ax.shape().data()[0], ax.shape().data()[1]);
  Field<double> z("z", ax.shape().data()[0], ax.shape().data()[1]);
  Field<double> p("p", ax.shape().data()[0], ax.shape().data()[1]);
  apply_fv(k, mass, faces, x, ax);
  const double* rh = rhs.host_data();
  double* rp = r.host_data();
  for (std::size_t c = 0; c < r.size(); ++c) rp[c] = rh[c] - ax.host_data()[c];
  const double rhs_norm = weighted_norm(grid_, rhs);
  double r_norm = weighted_norm(grid_, r);
  const double stop = step_.atol + step_.rtol * rhs_norm;
  int it = 0;
  if (r_norm <= stop) return 0;
  tr.apply_inverse(rp, z.host_data(), mass_ref, k0);
  std::copy(z.host_data(), z.host_data() + z.size(), p.host_data());
  double rz = weighted_inner(grid_, r, z);
  for (it = 1; it <= step_.max_iter; ++it) {
    apply_fv(k, mass, faces, p, ax);
    const double pap = weighted_inner(grid_, p, ax);
    if (!(pap > 0.0) || !std::isfinite(pap)) {
      throw std::runtime_error("BoundaryPoreSolver::pcg_solve: non-SPD or non-finite pAp");
    }
    const double alpha = rz / pap;
    double* xd = x.host_data();
    double* pd = p.host_data();
    for (std::size_t c = 0; c < x.size(); ++c) xd[c] += alpha * pd[c];
    for (std::size_t c = 0; c < r.size(); ++c) rp[c] -= alpha * ax.host_data()[c];
    r_norm = weighted_norm(grid_, r);
    if (r_norm <= stop) return it;
    tr.apply_inverse(rp, z.host_data(), mass_ref, k0);
    const double rz_new = weighted_inner(grid_, r, z);
    const double beta = rz_new / rz;
    for (std::size_t c = 0; c < p.size(); ++c) pd[c] = z.host_data()[c] + beta * pd[c];
    rz = rz_new;
  }
  throw std::runtime_error("BoundaryPoreSolver::pcg_solve: PCG cap exhausted");
}

void BoundaryPoreSolver::step() {
  const int nx = grid_.nx();
  const int ny = grid_.local_ny();
  const double dt = step_.dt;
  const auto& p = model_.params();

  // The audited schedule reads the OLD accepted fields as history and writes
  // trial fields only. Nothing below commits until every subsolve has
  // succeeded on every rank, so the references stay valid for the whole step.
  const Field<double>& phi_prev = phi_;
  const Field<double>& T_prev = T_;
  const Field<double>& psi_prev = psi_;
  Field<double> phi_new("phi_new", nx, ny);
  Field<double> T_new("T_new", nx, ny);
  Field<double> psi_new("psi_new", nx, ny);
  double phi_res = 0.0, psi_res = 0.0, T_res = 0.0, latent = 0.0;
  double heat_bottom = 0.0, heat_top = 0.0, heat_balance = 0.0;
  double pot_flux = 0.0, pot_capacity = 0.0, pot_phase = 0.0;
  double pot_thermal = 0.0, pot_budget = 0.0;

  // 1. phi: (1/dt + M lambda A_N) phi_new = phi_prev/dt + source(phi_prev,...).
  {
    Field<double> kconst("kphi", nx, ny), mass("mphi", nx, ny), rhs("rphi", nx, ny);
    const double ml = p.mobility * model_.lambda();
    const double phase_mass = 1.0 / dt + step_.stabilization;
    for (std::size_t c = 0; c < kconst.size(); ++c) {
      kconst.host_data()[c] = ml;
      mass.host_data()[c] = phase_mass;
    }
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double ph = phi_prev.host(i, j);
        const double T = T_prev.host(i, j);
        const double ps = psi_prev.host(i, j);
        const double source =
            -p.mobility * model_.double_well_prime(ph) +
            p.mobility * PoreMigration::interpolation_prime(ph) * p.rhos * T *
                (ps - model_.psi_eq(T));
        rhs.host(i, j) = phi_prev.host(i, j) / dt +
                        step_.stabilization * phi_prev.host(i, j) + source;
      }
    }
    BoundaryData faces;  // all insulated
    phi_new = phi_prev;
    pcg_solve(kconst, mass, phase_mass, faces, rhs, phi_new);
    Field<double> ax("ax", nx, ny), r("r", nx, ny);
    apply_fv(kconst, mass, faces, phi_new, ax);
    for (std::size_t c = 0; c < r.size(); ++c) r.host_data()[c] = rhs.host_data()[c] - ax.host_data()[c];
    phi_res = weighted_norm(grid_, r) / (weighted_norm(grid_, rhs) + 1e-300);
  }

  // 2. Steady heat with the test5-exact latent source (no p' factor), using the
  //    ACTUAL trial-minus-accepted phase increment.
  {
    BoundaryData faces;
    faces.y_faces = FaceKind::Dirichlet;
    faces.bottom = step_.t_bottom;
    faces.top = step_.t_top;
    thermal::BoundaryConduction heat(grid_, faces);
    Field<double> k("kT", nx, ny), s("sT", nx, ny);
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double ph = phi_new.host(i, j);
        const double pc = PoreMigration::interpolation_clamped(ph);
        k.host(i, j) = p.xi * (pc * p.kappa_s + (1.0 - pc) * p.kappa_g);
        s.host(i, j) = p.evap_enthalpy * p.xi * p.rhos_tilde *
                       (phi_new.host(i, j) - phi_prev.host(i, j)) / dt;
      }
    }
    heat.set_conductivity(k);
    heat.set_source(s);
    heat.solve(step_.max_iter, step_.rtol, step_.atol);
    T_new = heat.temperature();
    T_res = heat.residual();
    latent = heat.source_integral();
    heat_bottom = heat.boundary_heat_out(0);
    heat_top = heat.boundary_heat_out(1);
    heat_balance = latent - (heat_bottom + heat_top);  // x faces are insulated
  }

  // 3. Potential: (C/dt + A_M) psi_new = C psi_prev/dt + b_bc
  //          - b (phi_new-phi_prev)/dt - theta (T_new-T_prev)/dt.
  // The Dirichlet data enter through the boundary RHS; no lift is subtracted,
  // so the solved unknown IS psi (not a perturbation).
  {
    BoundaryData faces;
    faces.y_faces = FaceKind::Dirichlet;
    faces.bottom = model_.psi_eq(step_.t_bottom);
    faces.top = model_.psi_eq(step_.t_top);
    // The mass field IS C/dt: apply_fv multiplies it by the unknown directly,
    // so the matrix diagonal is C/dt, not C.
    Field<double> C("C", nx, ny), M("M", nx, ny), rhs("rpsi", nx, ny), bc("bc", nx, ny);
    double cmin = std::numeric_limits<double>::max(), cmax = 0.0;
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double ph = phi_new.host(i, j);
        const double T = T_new.host(i, j);
        const double cc = T * model_.susceptibility(ph, T) / dt;
        const double mm = model_.potential_mobility(ph, T);
        C.host(i, j) = cc;
        M.host(i, j) = mm;
        cmin = std::min(cmin, cc);
        cmax = std::max(cmax, cc);
      }
    }
    double cmin_global = 0.0, cmax_global = 0.0;
    MPI_Allreduce(&cmin, &cmin_global, 1, MPI_DOUBLE, MPI_MIN,
                  reinterpret_cast<MPI_Comm>(grid_.communicator()));
    MPI_Allreduce(&cmax, &cmax_global, 1, MPI_DOUBLE, MPI_MAX,
                  reinterpret_cast<MPI_Comm>(grid_.communicator()));
    cmin = cmin_global;
    cmax = cmax_global;
    double cap_local = 0.0, phase_local = 0.0, thermal_local = 0.0;
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double ph = phi_new.host(i, j);
        const double T = T_new.host(i, j);
        const double ps_old = psi_prev.host(i, j);
        const double b = PoreMigration::interpolation_prime(ph) * p.xi * p.rhos_tilde;
        const double theta = model_.theta_ref(ph, ps_old, T);
        const double dphi = (phi_new.host(i, j) - phi_prev.host(i, j)) / dt;
        const double dT = (T_new.host(i, j) - T_prev.host(i, j)) / dt;
        rhs.host(i, j) = C.host(i, j) * ps_old - b * dphi - theta * dT;
      }
    }
    boundary_rhs(M, faces, bc);
    for (std::size_t c = 0; c < rhs.size(); ++c) rhs.host_data()[c] += bc.host_data()[c];
    psi_new = psi_prev;
    pcg_solve(M, C, 0.5 * (cmin + cmax), faces, rhs, psi_new);
    Field<double> ax("axp", nx, ny), r("rp", nx, ny);
    apply_fv(M, C, faces, psi_new, ax);
    for (std::size_t c = 0; c < r.size(); ++c) r.host_data()[c] = rhs.host_data()[c] - ax.host_data()[c];
    psi_res = weighted_norm(grid_, r) / (weighted_norm(grid_, rhs) + 1e-300);

    // Reservoir budget with the ACTUAL FV boundary flux and all three terms.
    double flux_local = 0.0;
    const double ih_half_y = 2.0 / grid_.hy();
    if (grid_.local_y0() == 0) {
      for (int i = 0; i < nx; ++i) {
        flux_local += M.host(i, 0) * (psi_new.host(i, 0) - faces.bottom) * ih_half_y * grid_.hx();
      }
    }
    if (grid_.local_y0() + ny == grid_.ny()) {
      for (int i = 0; i < nx; ++i) {
        flux_local += M.host(i, ny - 1) * (psi_new.host(i, ny - 1) - faces.top) * ih_half_y * grid_.hx();
      }
    }
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double ph = phi_new.host(i, j);
        const double T = T_new.host(i, j);
        const double b = PoreMigration::interpolation_prime(ph) * p.xi * p.rhos_tilde;
        const double theta = model_.theta_ref(ph, psi_prev.host(i, j), T);
        cap_local += C.host(i, j) * (psi_new.host(i, j) - psi_prev.host(i, j));
        phase_local += b * (phi_new.host(i, j) - phi_prev.host(i, j)) / dt;
        thermal_local += theta * (T_new.host(i, j) - T_prev.host(i, j)) / dt;
      }
    }
    const double cell = grid_.cell_measure();
    double local_terms[4] = {flux_local, cap_local * cell, phase_local * cell,
                             thermal_local * cell};
    double global_terms[4] = {0, 0, 0, 0};
    MPI_Allreduce(local_terms, global_terms, 4, MPI_DOUBLE, MPI_SUM,
                  reinterpret_cast<MPI_Comm>(grid_.communicator()));
    pot_flux = global_terms[0];
    pot_capacity = global_terms[1];
    pot_phase = global_terms[2];
    pot_thermal = global_terms[3];
    pot_budget = pot_capacity + pot_phase + pot_thermal + pot_flux;
  }

  // Commit only now: accepted fields, histories, clock and diagnostics.
  phi_old_ = phi_prev;
  T_old_ = T_prev;
  psi_old_ = psi_prev;
  phi_ = phi_new;
  T_ = T_new;
  psi_ = psi_new;
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      rho_.host(i, j) = model_.rho_of(phi_.host(i, j), psi_.host(i, j), T_.host(i, j));
    }
  }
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

}  // namespace time
}  // namespace alouette
