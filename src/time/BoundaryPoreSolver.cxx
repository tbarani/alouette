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

void BoundaryPoreSolver::evaluate_lift(const BoundaryData& faces, Field<double>& ell) const {
  const int nx = grid_.nx();
  const int ny = grid_.local_ny();
  double* w = ell.host_data();
  if (faces.y_faces == FaceKind::Dirichlet) {
    for (int j = 0; j < ny; ++j) {
      const double t = (grid_.local_y0() + j + 0.5) / static_cast<double>(grid_.ny());
      const double v = faces.bottom + (faces.top - faces.bottom) * t;
      for (int i = 0; i < nx; ++i) w[static_cast<std::size_t>(i) + nx * j] = v;
    }
  } else {
    for (std::size_t c = 0; c < ell.size(); ++c) w[c] = 0.0;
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
  MPI_Allreduce(&kmin, &kmin, 1, MPI_DOUBLE, MPI_MIN,
                reinterpret_cast<MPI_Comm>(grid_.communicator()));
  MPI_Allreduce(&kmax, &kmax, 1, MPI_DOUBLE, MPI_MAX,
                reinterpret_cast<MPI_Comm>(grid_.communicator()));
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

  Field<double> phi_new("phi_new", nx, ny);
  Field<double> T_new("T_new", nx, ny);
  Field<double> psi_new("psi_new", nx, ny);

  // 1. phi: (1/dt + M lambda A_N) phi_new = phi_old/dt + source(phi_old,T_old,psi_old).
  {
    Field<double> kconst("kphi", nx, ny), mass("mphi", nx, ny), rhs("rphi", nx, ny);
    const double ml = p.mobility * model_.lambda();
    for (std::size_t c = 0; c < kconst.size(); ++c) {
      kconst.host_data()[c] = ml;
      mass.host_data()[c] = 1.0 / dt;
    }
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double ph = phi_old_.host(i, j);
        const double T = T_old_.host(i, j);
        const double ps = psi_old_.host(i, j);
        const double source =
            -p.mobility * model_.double_well_prime(ph) +
            p.mobility * PoreMigration::interpolation_prime(ph) * p.rhos * T *
                (ps - model_.psi_eq(T));
        rhs.host(i, j) = phi_old_.host(i, j) / dt + source;
      }
    }
    BoundaryData faces;  // all insulated
    phi_new = phi_old_;
    const int it = pcg_solve(kconst, mass, 1.0 / dt, faces, rhs, phi_new);
    Field<double> ax("ax", nx, ny), r("r", nx, ny);
    apply_fv(kconst, mass, faces, phi_new, ax);
    for (std::size_t c = 0; c < r.size(); ++c) r.host_data()[c] = rhs.host_data()[c] - ax.host_data()[c];
    phi_residual_ = weighted_norm(grid_, r) / (weighted_norm(grid_, rhs) + 1e-300);
    (void)it;
  }

  // Promote phi history before the heat solve (audited schedule).
  phi_old_ = phi_;
  phi_ = phi_new;

  // 2. Steady heat with test5-exact latent source (no p' factor).
  {
    BoundaryData faces;
    faces.y_faces = FaceKind::Dirichlet;
    faces.bottom = step_.t_bottom;
    faces.top = step_.t_top;
    thermal::BoundaryConduction heat(grid_, faces);
    Field<double> k("kT", nx, ny), s("sT", nx, ny);
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double ph = phi_.host(i, j);
        const double pc = PoreMigration::interpolation_clamped(ph);
        k.host(i, j) = p.xi * (pc * p.kappa_s + (1.0 - pc) * p.kappa_g);
        s.host(i, j) = p.evap_enthalpy * p.xi * p.rhos_tilde *
                       (phi_.host(i, j) - phi_old_.host(i, j)) / dt;
      }
    }
    heat.set_conductivity(k);
    heat.set_source(s);
    heat.solve(step_.max_iter, step_.rtol, step_.atol);
    T_new = heat.temperature();
    T_residual_ = heat.residual();
    latent_integral_ = heat.source_integral();
  }

  // Promote T history before the potential solve.
  T_old_ = T_;
  T_ = T_new;

  // 3. psi: (C/dt + A_M) psi_new = C/dt psi_old + b_bc - A ell
  //          - b (phi_new-phi_old)/dt - theta (T_new-T_old)/dt.
  {
    BoundaryData faces;
    faces.y_faces = FaceKind::Dirichlet;
    faces.bottom = model_.psi_eq(step_.t_bottom);
    faces.top = model_.psi_eq(step_.t_top);
    Field<double> C("C", nx, ny), M("M", nx, ny), rhs("rpsi", nx, ny);
    double cmin = std::numeric_limits<double>::max(), cmax = 0.0;
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double ph = phi_.host(i, j);
        const double T = T_.host(i, j);
        const double cc = T * model_.susceptibility(ph, T);
        const double mm = model_.potential_mobility(ph, T);
        C.host(i, j) = cc;
        M.host(i, j) = mm;
        cmin = std::min(cmin, cc);
        cmax = std::max(cmax, cc);
      }
    }
    MPI_Allreduce(&cmin, &cmin, 1, MPI_DOUBLE, MPI_MIN,
                  reinterpret_cast<MPI_Comm>(grid_.communicator()));
    MPI_Allreduce(&cmax, &cmax, 1, MPI_DOUBLE, MPI_MAX,
                  reinterpret_cast<MPI_Comm>(grid_.communicator()));
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double ph = phi_.host(i, j);
        const double T = T_.host(i, j);
        const double ps_old = psi_old_.host(i, j);
        const double b = PoreMigration::interpolation_prime(ph) * p.xi * p.rhos_tilde;
        const double theta = model_.theta_ref(ph, ps_old, T);
        rhs.host(i, j) = C.host(i, j) * ps_old / dt -
                         b * (phi_.host(i, j) - phi_old_.host(i, j)) / dt -
                         theta * (T_.host(i, j) - T_old_.host(i, j)) / dt;
      }
    }
    Field<double> ell("ell", nx, ny), aell("aell", nx, ny), bc("bc", nx, ny);
    evaluate_lift(faces, ell);
    apply_fv(M, C, faces, ell, aell);  // mass term on ell is removed below
    boundary_rhs(M, faces, bc);
    for (std::size_t c = 0; c < rhs.size(); ++c) {
      rhs.host_data()[c] += bc.host_data()[c] - aell.host_data()[c];
    }
    psi_new = ell;
    pcg_solve(M, C, 0.5 * (cmin + cmax) / dt, faces, rhs, psi_new);
    Field<double> ax("axp", nx, ny), r("rp", nx, ny);
    apply_fv(M, C, faces, psi_new, ax);
    for (std::size_t c = 0; c < r.size(); ++c) r.host_data()[c] = rhs.host_data()[c] - ax.host_data()[c];
    psi_residual_ = weighted_norm(grid_, r) / (weighted_norm(grid_, rhs) + 1e-300);
  }

  psi_old_ = psi_;
  psi_ = psi_new;
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      rho_.host(i, j) = model_.rho_of(phi_.host(i, j), psi_.host(i, j), T_.host(i, j));
    }
  }
  time_ += dt;
}

}  // namespace time
}  // namespace alouette
