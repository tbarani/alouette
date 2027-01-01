// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file test_imex_bdf2.cxx
 * \brief Verification suite for variable-step stabilized ImexBdf2 integrator.
 * \author Tommaso Barani
 */

#include "alouette/core/Execution.h"
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/io/Checkpoint.h"
#include "alouette/models/FissionGas.h"
#include "alouette/models/Model.h"
#include "alouette/time/AdamsBashforthMoulton.h"
#include "alouette/time/ImexBdf2.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "fission_gas_interpolation.h"
#include "free_energy_gp_mms.h"
#include "free_energy_mms_ac.h"
#include "free_energy_mms_ch.h"
#include "free_energy_registry.h"
#include "free_energy_spinodal_ch.h"

#include <hdf5.h>
#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double kTwoPi = 2.0 * std::numbers::pi;

void requireAll(bool cond, const std::string& msg, MPI_Comm comm) {
  int local = cond ? 1 : 0;
  int global = 0;
  MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_LAND, comm);
  if (global == 0) {
    throw std::runtime_error("test_imex_bdf2: " + msg);
  }
}

struct Norms {
  double l2{0.0};
  double linf{0.0};
  bool finite{true};
};

double mmsSinSin(double x, double y, double t) {
  return std::exp(-t) * std::sin(x) * std::sin(y);
}

namespace gpfx {
constexpr double kCaEq = 0.7;
constexpr double kCbEq = 0.2;
constexpr double kChiA = 0.8;
constexpr double kChiB = 1.2;
constexpr double kMuEq = 0.1;
constexpr double kAphi = 0.05;
constexpr double kAmu = 0.02;

double h(double p) { return p * p * (3.0 - 2.0 * p); }
double phiStar(double x, double t) {
  return 0.5 + kAphi * std::sin(x) * std::cos(t);
}
double muStar(double x, double t) {
  return kMuEq + kAmu * std::cos(x) * std::sin(t);
}
double cStar(double x, double t) {
  const double p = phiStar(x, t);
  const double hp = h(p);
  const double ceq = hp * kCaEq + (1.0 - hp) * kCbEq;
  const double chi = hp * kChiA + (1.0 - hp) * kChiB;
  return ceq + chi * (muStar(x, t) - kMuEq);
}
}  // namespace gpfx

Norms computeGlobalNorms(const alouette::Field<double>& field,
                         const std::vector<double>& ref,
                         const alouette::SpectralGrid& g, MPI_Comm comm) {
  const bool is_dev = (field.residency() == alouette::FieldResidency::Device);
  std::vector<double> host_vals(field.size(), 0.0);
  if (is_dev) {
    auto lease = field.readHost();
    std::copy(lease.values().begin(), lease.values().end(), host_vals.begin());
  } else {
    std::copy_n(field.hostData(), field.size(), host_vals.begin());
  }

  double local_sq = 0.0;
  double local_max = 0.0;
  int local_ok = 1;
  for (std::size_t i = 0; i < host_vals.size(); ++i) {
    if (!std::isfinite(host_vals[i]) || !std::isfinite(ref[i])) {
      local_ok = 0;
      break;
    }
    const double d = std::abs(host_vals[i] - ref[i]);
    local_sq += d * d;
    local_max = std::max(local_max, d);
  }
  int global_ok = 0;
  MPI_Allreduce(&local_ok, &global_ok, 1, MPI_INT, MPI_LAND, comm);
  if (global_ok == 0) {
    return {0.0, 0.0, false};
  }
  double global_sq = 0.0;
  double global_max = 0.0;
  MPI_Allreduce(&local_sq, &global_sq, 1, MPI_DOUBLE, MPI_SUM, comm);
  MPI_Allreduce(&local_max, &global_max, 1, MPI_DOUBLE, MPI_MAX, comm);
  const double dV = g.dx * g.dy * g.dz;
  return {std::sqrt(global_sq * dV), global_max, true};
}

Norms computeFieldDiffNorms(const alouette::Field<double>& a,
                            const alouette::Field<double>& b, MPI_Comm comm) {
  std::vector<double> va(a.size(), 0.0);
  std::vector<double> vb(b.size(), 0.0);
  if (a.residency() == alouette::FieldResidency::Device) {
    auto la = a.readHost();
    std::copy(la.values().begin(), la.values().end(), va.begin());
  } else {
    std::copy_n(a.hostData(), a.size(), va.begin());
  }
  if (b.residency() == alouette::FieldResidency::Device) {
    auto lb = b.readHost();
    std::copy(lb.values().begin(), lb.values().end(), vb.begin());
  } else {
    std::copy_n(b.hostData(), b.size(), vb.begin());
  }
  double local_sq = 0.0;
  double local_max = 0.0;
  int local_ok = (va.size() == vb.size()) ? 1 : 0;
  if (local_ok) {
    for (std::size_t i = 0; i < va.size(); ++i) {
      if (!std::isfinite(va[i]) || !std::isfinite(vb[i])) {
        local_ok = 0;
        break;
      }
      const double d = std::abs(va[i] - vb[i]);
      local_sq += d * d;
      local_max = std::max(local_max, d);
    }
  }
  int global_ok = 0;
  MPI_Allreduce(&local_ok, &global_ok, 1, MPI_INT, MPI_LAND, comm);
  if (global_ok == 0) {
    return {0.0, 0.0, false};
  }
  double global_sq = 0.0;
  double global_max = 0.0;
  MPI_Allreduce(&local_sq, &global_sq, 1, MPI_DOUBLE, MPI_SUM, comm);
  MPI_Allreduce(&local_max, &global_max, 1, MPI_DOUBLE, MPI_MAX, comm);
  return {std::sqrt(global_sq), global_max, true};
}

double convOrder(double e_coarse, double e_fine, double r = 2.0) {
  return std::log(e_coarse / e_fine) / std::log(r);
}

void writeFieldHostOrDev(alouette::Field<double>& f,
                         const std::vector<double>& vals) {
  if (f.residency() == alouette::FieldResidency::Device) {
    auto edit = f.overwriteHost();
    std::copy(vals.begin(), vals.end(), edit.values().begin());
    edit.commit();
  } else {
    std::copy(vals.begin(), vals.end(), f.hostData());
  }
}

void seedSinSin(alouette::StabilizedSemiImplicit& solver) {
  const auto& g = solver.grid();
  auto& f = solver.field(0);
  std::vector<double> vals(f.size(), 0.0);
  for (int j = 0; j < f.extent(1); ++j) {
    for (int i = 0; i < f.extent(0); ++i) {
      const double x = (solver.localX0() + i) * g.dx;
      const double y = (solver.localY0() + j) * g.dy;
      vals[static_cast<std::size_t>(j) * f.extent(0) + i] = mmsSinSin(x, y, 0.0);
    }
  }
  writeFieldHostOrDev(f, vals);
}

std::vector<double> exactSinSinVec(const alouette::StabilizedSemiImplicit& solver,
                                   double t) {
  const auto& g = solver.grid();
  const auto& f = solver.field(0);
  std::vector<double> ref(f.size(), 0.0);
  for (int j = 0; j < f.extent(1); ++j) {
    for (int i = 0; i < f.extent(0); ++i) {
      const double x = (solver.localX0() + i) * g.dx;
      const double y = (solver.localY0() + j) * g.dy;
      ref[static_cast<std::size_t>(j) * f.extent(0) + i] = mmsSinSin(x, y, t);
    }
  }
  return ref;
}

void seedSpinodal(alouette::StabilizedSemiImplicit& solver, bool is_3d = false) {
  const auto& g = solver.grid();
  auto& f = solver.field(0);
  std::vector<double> vals(f.size(), 0.0);
  const int nx = f.extent(0);
  const int ny = f.extent(1);
  const int nz = f.extent(2);
  for (int k = 0; k < nz; ++k) {
    const double z = (solver.localZ0() + k) * g.dz;
    for (int j = 0; j < ny; ++j) {
      const double y = (solver.localY0() + j) * g.dy;
      for (int i = 0; i < nx; ++i) {
        const double x = (solver.localX0() + i) * g.dx;
        const double v =
            is_3d ? 0.1 * (std::cos(x) * std::sin(y) + 0.5 * std::cos(2.0 * z))
                  : 0.15 * std::cos(x) * std::sin(y) + 0.05 * std::cos(2.0 * x + y);
        vals[(static_cast<std::size_t>(k) * ny + j) * nx + i] = v;
      }
    }
  }
  writeFieldHostOrDev(f, vals);
}

void seedGpFixture(alouette::StabilizedSemiImplicit& solver) {
  const auto& g = solver.grid();
  auto& phi = solver.field(0);
  auto& c = solver.field(1);
  const int nx = phi.extent(0);
  const int ny = phi.extent(1);
  std::vector<double> vp(phi.size(), 0.0);
  std::vector<double> vc(c.size(), 0.0);
  for (int j = 0; j < ny; ++j) {
    const double y = (solver.localY0() + j) * g.dy;
    for (int i = 0; i < nx; ++i) {
      const double x = (solver.localX0() + i) * g.dx;
      const std::size_t idx = static_cast<std::size_t>(j) * nx + i;
      vp[idx] = 0.5 + 0.25 * std::sin(x) * std::cos(y);
      vc[idx] = 0.35 + 0.1 * std::cos(x) + 0.05 * std::sin(y);
    }
  }
  writeFieldHostOrDev(phi, vp);
  writeFieldHostOrDev(c, vc);
}

double switchingWeight(double bubble, double grain) {
  const double q = bubble * bubble + grain * grain;
  return bubble * bubble / q;
}

/// Thin wrapper overriding stabilization() while forwarding all virtual overloads.
class StabilizedModelWrapper final : public alouette::Model {
 public:
  StabilizedModelWrapper(const alouette::Model& base, double s)
      : base_(base), s_(s) {}

  std::string name() const override { return base_.name(); }
  int nNonconserved() const override { return base_.nNonconserved(); }
  int nConserved() const override { return base_.nConserved(); }
  std::string fieldName(int a) const override { return base_.fieldName(a); }
  bool conservesMass(int a) const override { return base_.conservesMass(a); }
  bool hasSource() const override { return base_.hasSource(); }
  double stabilization(int /*a*/) const override { return s_; }
  double gradientCoeff(int a) const override { return base_.gradientCoeff(a); }
  void linearSymbol(int a, const alouette::SpectralGrid2D& g,
                    alouette::Field<std::complex<double>>& Lhat) const override {
    base_.linearSymbol(a, g, Lhat);
  }
  void nonlinearSymbol(int a, const alouette::SpectralGrid2D& g,
                       alouette::Field<std::complex<double>>& Phat) const override {
    base_.nonlinearSymbol(a, g, Phat);
  }
  void explicitRhs(const alouette::ConstFields& us,
                   const alouette::Fields& ns) const override {
    base_.explicitRhs(us, ns);
  }
  void explicitRhs(const alouette::ConstFields& us,
                   const alouette::FieldDerivatives& d,
                   const alouette::Fields& ns) const override {
    base_.explicitRhs(us, d, ns);
  }
  void bulkDensity(const alouette::ConstFields& us,
                   alouette::Field<double>& out) const override {
    base_.bulkDensity(us, out);
  }
  void source(int a, const alouette::SpectralGrid2D& g, double t,
              alouette::Field<double>& src) const override {
    base_.source(a, g, t, src);
  }
  bool derivedField(const std::string& nm, const alouette::ConstFields& us,
                    alouette::Field<double>& out) const override {
    return base_.derivedField(nm, us, out);
  }
  std::string physicsDefinition() const override {
    return base_.physicsDefinition();
  }

 private:
  const alouette::Model& base_;
  double s_;
};

void testArs222StartupOrder(MPI_Comm comm, int rank) {
  void* opaque = reinterpret_cast<void*>(comm);  // MPI_Comm handle as void*.
  alouette::generated::FreeEnergy_mms_ac model;
  const std::vector<double> hs = {0.04, 0.02, 0.01};
  std::vector<Norms> errs;
  for (double h : hs) {
    alouette::SpectralGrid grid(32, 32, kTwoPi, kTwoPi);
    alouette::ImexBdf2 solver(grid, model, h, opaque);
    seedSinSin(solver);
    solver.step();
    errs.push_back(
        computeGlobalNorms(solver.field(0), exactSinSinVec(solver, h),
                           solver.grid(), comm));
    requireAll(errs.back().finite, "ARS(2,2,2) startup non-finite", comm);
  }
  const double p1 = convOrder(errs[0].l2, errs[1].l2);
  const double p2 = convOrder(errs[1].l2, errs[2].l2);
  if (rank == 0) {
    std::cout << "[ARS222 startup] local L2 orders: " << p1 << ", " << p2 << "\n";
  }
  requireAll(p2 >= 2.85 && p2 <= 3.15,
             "ARS(2,2,2) single-step local order out of [2.85, 3.15]", comm);
}

void testMmsAcConvergence(MPI_Comm comm, int rank) {
  void* opaque = reinterpret_cast<void*>(comm);  // MPI_Comm handle as void*.
  alouette::generated::FreeEnergy_mms_ac base_model;
  constexpr double kT = 0.4;
  const std::vector<double> dts = {0.04, 0.02, 0.01, 0.005};

  for (double s_val : {0.0, 0.25}) {
    StabilizedModelWrapper wrapped(base_model, s_val);
    const alouette::Model& model =
        (s_val == 0.0) ? static_cast<const alouette::Model&>(base_model)
                       : static_cast<const alouette::Model&>(wrapped);
    std::vector<Norms> errs;
    for (double dt : dts) {
      alouette::SpectralGrid grid(32, 32, kTwoPi, kTwoPi);
      alouette::ImexBdf2 solver(grid, model, dt, opaque);
      seedSinSin(solver);
      const int steps = static_cast<int>(std::lround(kT / dt));
      for (int s = 0; s < steps; ++s) {
        solver.step();
      }
      errs.push_back(computeGlobalNorms(
          solver.field(0), exactSinSinVec(solver, kT), solver.grid(), comm));
      requireAll(errs.back().finite, "MMS AC non-finite", comm);
    }
    const double pl2 = convOrder(errs[2].l2, errs[3].l2);
    const double plinf = convOrder(errs[2].linf, errs[3].linf);
    if (rank == 0) {
      std::cout << "[MMS AC S=" << s_val << "] L2=" << errs[3].l2
                << " p(L2)=" << pl2 << " p(Linf)=" << plinf << "\n";
    }
    requireAll(pl2 >= 1.90 && pl2 <= 2.10 && plinf >= 1.90 && plinf <= 2.10,
               "MMS AC order out of [1.90, 2.10] for S=" + std::to_string(s_val),
               comm);
  }
}

void testMmsChAndMassConservation(MPI_Comm comm, int rank) {
  void* opaque = reinterpret_cast<void*>(comm);  // MPI_Comm handle as void*.
  alouette::generated::FreeEnergy_mms_ch model;
  constexpr double kT = 0.2;
  const std::vector<double> dts = {4e-3, 2e-3, 1e-3, 5e-4};
  std::vector<Norms> errs;
  for (double dt : dts) {
    alouette::SpectralGrid grid(32, 32, kTwoPi, kTwoPi);
    alouette::ImexBdf2 solver(grid, model, dt, opaque);
    seedSinSin(solver);
    const int steps = static_cast<int>(std::lround(kT / dt));
    for (int s = 0; s < steps; ++s) {
      solver.step();
    }
    errs.push_back(computeGlobalNorms(
        solver.field(0), exactSinSinVec(solver, kT), solver.grid(), comm));
    requireAll(errs.back().finite, "MMS CH non-finite", comm);
  }
  const double pl2 = convOrder(errs[2].l2, errs[3].l2);
  const double plinf = convOrder(errs[2].linf, errs[3].linf);

  // Compare against SSI at finest dt.
  alouette::SpectralGrid grid(32, 32, kTwoPi, kTwoPi);
  alouette::StabilizedSemiImplicit ssi(grid, model, dts.back(), opaque);
  seedSinSin(ssi);
  const int steps = static_cast<int>(std::lround(kT / dts.back()));
  for (int s = 0; s < steps; ++s) {
    ssi.step();
  }
  const Norms ssi_err = computeGlobalNorms(
      ssi.field(0), exactSinSinVec(ssi, kT), ssi.grid(), comm);
  if (rank == 0) {
    std::cout << "[MMS CH] ImexBdf2 L2=" << errs[3].l2 << " p(L2)=" << pl2
              << " p(Linf)=" << plinf << " vs SSI L2=" << ssi_err.l2 << "\n";
  }
  requireAll(pl2 >= 1.90 && pl2 <= 2.10 && plinf >= 1.90 && plinf <= 2.10,
             "MMS CH order out of [1.90, 2.10]", comm);
  requireAll(errs[3].l2 < 0.05 * ssi_err.l2,
             "ImexBdf2 should be much more accurate than SSI on MMS CH", comm);

  // Source-free spinodal_ch mass conservation.
  alouette::generated::FreeEnergy_spinodal_ch sp_model;
  alouette::SpectralGrid sp_grid(32, 32, kTwoPi, kTwoPi);
  alouette::ImexBdf2 sp(sp_grid, sp_model, 0.02, opaque);
  seedSpinodal(sp);
  const auto m0 = sp.stateDiagnostics(0);
  for (int s = 0; s < 25; ++s) {
    sp.step();
  }
  const auto m1 = sp.stateDiagnostics(0);
  const double drift = std::abs(m1.mass - m0.mass);
  if (rank == 0) {
    std::cout << "[spinodal_ch mass] drift=" << drift << "\n";
  }
  requireAll(m0.finite && m1.finite && drift <= 1e-13,
             "spinodal_ch mass drift exceeded 1e-13", comm);
}

void testGpMmsConvergence(MPI_Comm comm, int rank) {
  void* opaque = reinterpret_cast<void*>(comm);  // MPI_Comm handle as void*.
  alouette::generated::FreeEnergy_gp_mms model;
  constexpr double kT = 0.5;
  const std::vector<int> nsteps = {16, 32, 64, 128};
  std::vector<Norms> ep, ec, em;
  for (int steps : nsteps) {
    const double dt = kT / static_cast<double>(steps);
    alouette::SpectralGrid grid(32, 32, kTwoPi, kTwoPi);
    alouette::ImexBdf2 solver(grid, model, dt, opaque);
    auto& phi = solver.field(0);
    auto& c = solver.field(1);
    const auto& g = solver.grid();
    for (int j = 0; j < phi.extent(1); ++j) {
      for (int i = 0; i < phi.extent(0); ++i) {
        const double x = (solver.localX0() + i) * g.dx;
        phi.host(i, j, 0) = gpfx::phiStar(x, 0.0);
        c.host(i, j, 0) = gpfx::cStar(x, 0.0);
      }
    }
    for (int s = 0; s < steps; ++s) {
      solver.step();
    }
    alouette::Field<double> mu("mu", phi.extent(0), phi.extent(1), 1);
    alouette::ConstFields us{std::cref(phi), std::cref(c)};
    requireAll(model.derivedField("mu", us, mu), "gp_mms missing mu", comm);
    std::vector<double> rp, rc, rm;
    rp.reserve(phi.size());
    rc.reserve(c.size());
    rm.reserve(mu.size());
    for (int j = 0; j < phi.extent(1); ++j) {
      for (int i = 0; i < phi.extent(0); ++i) {
        const double x = (solver.localX0() + i) * g.dx;
        rp.push_back(gpfx::phiStar(x, kT));
        rc.push_back(gpfx::cStar(x, kT));
        rm.push_back(gpfx::muStar(x, kT));
      }
    }
    ep.push_back(computeGlobalNorms(phi, rp, g, comm));
    ec.push_back(computeGlobalNorms(c, rc, g, comm));
    em.push_back(computeGlobalNorms(mu, rm, g, comm));
  }
  const double pp = convOrder(ep[2].l2, ep[3].l2);
  const double pc = convOrder(ec[2].l2, ec[3].l2);
  const double pm = convOrder(em[2].l2, em[3].l2);
  const double ppi = convOrder(ep[2].linf, ep[3].linf);
  const double pci = convOrder(ec[2].linf, ec[3].linf);
  const double pmi = convOrder(em[2].linf, em[3].linf);
  if (rank == 0) {
    std::cout << "[GP MMS] p(phi)=" << pp << "/" << ppi
              << " p(c)=" << pc << "/" << pci
              << " p(mu)=" << pm << "/" << pmi << "\n";
  }
  requireAll(pp >= 1.90 && pp <= 2.10 && ppi >= 1.90 && ppi <= 2.10 &&
                 pc >= 1.90 && pc <= 2.10 && pci >= 1.90 && pci <= 2.10 &&
                 pm >= 1.90 && pm <= 2.10 && pmi >= 1.90 && pmi <= 2.10,
             "GP MMS per-field order out of [1.90, 2.10]", comm);
}

void testVariableStepConvergence(MPI_Comm comm, int rank) {
  void* opaque = reinterpret_cast<void*>(comm);  // MPI_Comm handle as void*.
  const std::array<double, 5> factors = {1.0, 1.4, 0.7, 1.2, 0.8};

  auto run_var = [&](const alouette::Model& model, double T,
                     double base_dt) -> Norms {
    alouette::SpectralGrid grid(32, 32, kTwoPi, kTwoPi);
    alouette::ImexBdf2 solver(grid, model, base_dt, opaque);
    seedSinSin(solver);
    std::size_t idx = 0;
    while (solver.time() < T - 1e-14) {
      double dt = base_dt * factors[idx % factors.size()];
      if (solver.time() + dt > T) {
        dt = T - solver.time();
      }
      solver.setDt(dt);
      solver.step();
      ++idx;
    }
    return computeGlobalNorms(solver.field(0), exactSinSinVec(solver, T),
                              solver.grid(), comm);
  };

  alouette::generated::FreeEnergy_mms_ac ac_model;
  const Norms ac_c = run_var(ac_model, 0.4, 0.01);
  const Norms ac_f = run_var(ac_model, 0.4, 0.005);
  const double p_ac = convOrder(ac_c.l2, ac_f.l2);

  alouette::generated::FreeEnergy_mms_ch ch_model;
  const Norms ch_c = run_var(ch_model, 0.2, 2e-3);
  const Norms ch_f = run_var(ch_model, 0.2, 1e-3);
  const double p_ch = convOrder(ch_c.l2, ch_f.l2);

  if (rank == 0) {
    std::cout << "[Variable-step] p(AC)=" << p_ac << " p(CH)=" << p_ch << "\n";
  }
  requireAll(p_ac >= 1.90 && p_ac <= 2.10 && p_ch >= 1.90 && p_ch <= 2.10,
             "Variable-step order out of [1.90, 2.10]", comm);
}

void testFissionGasEquilibrium(MPI_Comm comm, int rank,
                               alouette::ExecutionKind exec) {
  void* opaque = reinterpret_cast<void*>(comm);  // MPI_Comm handle as void*.
  alouette::SpectralGrid grid(64, 64, kTwoPi, kTwoPi);
  constexpr double dt = 0.0005;
  const std::array<double, 5> factors = {1.0, 1.3, 0.75, 1.2, 0.85};

  for (double reference : {0.0, 0.5, 1.0, 2.0}) {
    alouette::FissionGasParams params;
    params.phases = 2;
    params.barrier_coeff = 1.0;
    params.kappa = 1.0;
    params.interaction = {0.0, 0.922, 0.922, 0.0};
    params.mobility = 0.0;
    params.stabilization = 0.25;
    params.atomic_volume = 0.8;
    params.gas = {1.0, 4.0, 0.0, 0.5};
    params.vacancy = {2.0, 3.0, 0.03, 0.4};
    params.diffusivity_gas = 1.0;
    params.diffusivity_vacancy = 0.5;
    params.reference_diffusivity_gas = reference * params.diffusivity_gas;
    params.reference_diffusivity_vacancy =
        reference * params.diffusivity_vacancy;
    params.production_gas = 0.0;
    params.production_vacancy = 0.0;

    const alouette::FissionGas model(params);
    alouette::ImexBdf2 solver(grid, model, dt, opaque, alouette::FftKind::R2C,
                              exec);
    const auto& g = solver.grid();
    std::array<std::vector<double>, 4> init;
    for (int a = 0; a < 4; ++a) {
      init[a].resize(solver.field(a).size(), 0.0);
    }
    const int nx = solver.field(0).extent(0);
    const int ny = solver.field(0).extent(1);
    for (int j = 0; j < ny; ++j) {
      const double y = (solver.localY0() + j) * g.dy;
      for (int i = 0; i < nx; ++i) {
        const double x = (solver.localX0() + i) * g.dx;
        const double bubble = 0.5 + 0.2 * std::cos(x) + 0.15 * std::sin(24.0 * y);
        const double grain = 1.0 - bubble;
        const double h = switchingWeight(bubble, grain);
        const auto& v = params.vacancy;
        const double vac =
            (1.0 - h) * v.equilibrium_matrix + h * v.equilibrium_bubble +
            0.02 / params.atomic_volume *
                ((1.0 - h) / v.curvature_matrix + h / v.curvature_bubble);
        const std::size_t idx = static_cast<std::size_t>(j) * nx + i;
        init[0][idx] = bubble;
        init[1][idx] = grain;
        init[2][idx] = h * params.gas.equilibrium_bubble;
        init[3][idx] = vac;
      }
    }
    for (int a = 0; a < 4; ++a) {
      writeFieldHostOrDev(solver.field(a), init[a]);
    }
    for (int s = 0; s < 10; ++s) {
      solver.setDt(dt * factors[static_cast<std::size_t>(s) % factors.size()]);
      solver.step();
    }
    double local_worst = 0.0;
    for (int a = 0; a < 4; ++a) {
      const Norms nrm = computeGlobalNorms(solver.field(a), init[a], g, comm);
      requireAll(nrm.finite, "FissionGas equilibrium non-finite", comm);
      local_worst = std::max(local_worst, nrm.linf);
    }
    if (rank == 0) {
      std::cout << "[FissionGas eq ref=" << reference
                << "] worst=" << local_worst << "\n";
    }
    requireAll(local_worst <= 1e-13,
               "FissionGas equilibrium drift exceeded 1e-13", comm);
  }
}

void testDirectCheckpointAndRefusals(MPI_Comm comm, int rank,
                                     alouette::ExecutionKind exec) {
  void* opaque = reinterpret_cast<void*>(comm);  // MPI_Comm handle as void*.
  const std::filesystem::path scratch =
      std::filesystem::temp_directory_path() /
      ("alouette_imex_bdf2_ckpt_" +
       std::string(exec == alouette::ExecutionKind::Device ? "gpu" : "host"));
  if (rank == 0) {
    std::filesystem::create_directories(scratch);
  }
  MPI_Barrier(comm);

  const double tol = (exec == alouette::ExecutionKind::Device) ? 1e-12 : 1e-13;
  alouette::generated::FreeEnergy_spinodal_ch sp_model;
  auto gp_model = alouette::generated::makeModel("gp_fixture");

  const std::array<int, 3> splits = {1, 5, 15};
  constexpr int kTotal = 25;
  constexpr double kDt = 0.005;

  auto run_split = [&](const std::string& label, const alouette::Model& model,
                       bool is_gp) {
    alouette::SpectralGrid grid(32, 32, kTwoPi, kTwoPi);
    alouette::ImexBdf2 cont(grid, model, kDt, opaque, alouette::FftKind::R2C, exec);
    if (is_gp) {
      seedGpFixture(cont);
    } else {
      seedSpinodal(cont);
    }
    for (int s = 0; s < kTotal; ++s) {
      cont.step();
    }

    for (int split : splits) {
      const std::string path =
          (scratch / (label + "_s" + std::to_string(split) + ".h5")).string();
      alouette::ImexBdf2 p1(grid, model, kDt, opaque, alouette::FftKind::R2C, exec);
      if (is_gp) {
        seedGpFixture(p1);
      } else {
        seedSpinodal(p1);
      }
      for (int s = 0; s < split; ++s) {
        p1.step();
      }
      p1.saveCheckpoint(path);

      alouette::ImexBdf2 p2(grid, model, kDt, opaque, alouette::FftKind::R2C, exec);
      p2.loadCheckpoint(path);
      for (int s = split; s < kTotal; ++s) {
        p2.step();
      }
      for (int a = 0; a < model.nFields(); ++a) {
        const Norms nrm = computeFieldDiffNorms(p2.field(a), cont.field(a), comm);
        requireAll(nrm.finite && nrm.linf <= tol,
                   "Checkpoint split mismatch for " + label + " s=" +
                       std::to_string(split),
                   comm);
      }
    }
  };

  run_split("spinodal", sp_model, false);
  run_split("gp", *gp_model, true);

  // Variable-dt restart WITHOUT allow_history_reset.
  {
    alouette::SpectralGrid grid(32, 32, kTwoPi, kTwoPi);
    const std::array<double, 5> factors = {1.0, 1.3, 0.7, 1.2, 0.85};
    alouette::ImexBdf2 cont(grid, sp_model, kDt, opaque, alouette::FftKind::R2C, exec);
    seedSpinodal(cont);
    for (int s = 0; s < 12; ++s) {
      cont.setDt(kDt * factors[static_cast<std::size_t>(s) % factors.size()]);
      cont.step();
    }

    const std::string path = (scratch / "var_dt.h5").string();
    alouette::ImexBdf2 p1(grid, sp_model, kDt, opaque, alouette::FftKind::R2C, exec);
    seedSpinodal(p1);
    for (int s = 0; s < 5; ++s) {
      p1.setDt(kDt * factors[static_cast<std::size_t>(s) % factors.size()]);
      p1.step();
    }
    p1.saveCheckpoint(path);

    // Caller configured with a DIFFERENT dt; variable-step BDF2 keeps its history!
    alouette::ImexBdf2 p2(grid, sp_model, kDt * 0.6, opaque, alouette::FftKind::R2C, exec);
    alouette::CheckpointRestartOptions opts;
    opts.allow_timestep_change = true;
    opts.allow_history_reset = false;
    const auto info = p2.loadCheckpoint(path, opts);
    requireAll(info.timestep_changed && !info.history_reset && p2.hasHistory(),
               "Variable-dt restart should preserve IMEX-BDF2 history", comm);
    for (int s = 5; s < 12; ++s) {
      p2.setDt(kDt * factors[static_cast<std::size_t>(s) % factors.size()]);
      p2.step();
    }
    const Norms nrm = computeFieldDiffNorms(p2.field(0), cont.field(0), comm);
    requireAll(nrm.finite && nrm.linf <= tol,
               "Variable-dt restart trajectory mismatch", comm);
  }

  // Refusals (cross-scheme, omitted history, non-finite history).
  {
    alouette::SpectralGrid grid(16, 16, kTwoPi, kTwoPi);
    const std::string imex_path = (scratch / "refuse_imex.h5").string();
    const std::string empty_hist_path = (scratch / "refuse_empty_hist.h5").string();
    alouette::ImexBdf2 imex_src(grid, sp_model, kDt, opaque, alouette::FftKind::R2C, exec);
    seedSpinodal(imex_src);
    imex_src.saveCheckpoint(empty_hist_path);
    imex_src.step();
    imex_src.step();
    imex_src.saveCheckpoint(imex_path);

    alouette::StabilizedSemiImplicit ssi(grid, sp_model, kDt, opaque, alouette::FftKind::R2C, exec);
    bool ssi_refused = false;
    try {
      ssi.loadCheckpoint(imex_path);
    } catch (const std::exception&) {
      ssi_refused = true;
    }
    requireAll(ssi_refused, "SSI must refuse ImexBdf2 checkpoint", comm);

    alouette::AdamsBashforthMoulton abm(grid, sp_model, kDt, opaque, alouette::FftKind::R2C, exec);
    bool abm_refused = false;
    try {
      abm.loadCheckpoint(imex_path);
    } catch (const std::exception&) {
      abm_refused = true;
    }
    requireAll(abm_refused, "ABM must refuse ImexBdf2 checkpoint", comm);

    alouette::ImexBdf2 imex_dst(grid, sp_model, kDt, opaque, alouette::FftKind::R2C, exec);
    seedSpinodal(imex_dst);
    bool empty_refused = false;
    try {
      imex_dst.loadCheckpoint(empty_hist_path);
    } catch (const std::exception&) {
      empty_refused = true;
    }
    requireAll(empty_refused,
               "ImexBdf2 must refuse omitted history without allow_history_reset",
               comm);

    // Non-finite history payload refusal leaves live state and history untouched.
    const std::string nan_path = (scratch / "refuse_nan_hist.h5").string();
    if (rank == 0) {
      std::filesystem::copy_file(imex_path, nan_path,
                                 std::filesystem::copy_options::overwrite_existing);
      hid_t file = H5Fopen(nan_path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
      hid_t dset = H5Dopen2(file, "abm_hist_s0_f0", H5P_DEFAULT);
      double nan_val = std::numeric_limits<double>::quiet_NaN();
      hsize_t coord[3] = {0, 0, 0};
      hid_t fspace = H5Dget_space(dset);
      H5Sselect_elements(fspace, H5S_SELECT_SET, 1, coord);
      hsize_t one = 1;
      hid_t mspace = H5Screate_simple(1, &one, nullptr);
      H5Dwrite(dset, H5T_NATIVE_DOUBLE, mspace, fspace, H5P_DEFAULT, &nan_val);
      H5Sclose(mspace);
      H5Sclose(fspace);
      H5Dclose(dset);
      H5Fclose(file);
    }
    MPI_Barrier(comm);
    alouette::ImexBdf2 live(grid, sp_model, kDt, opaque, alouette::FftKind::R2C, exec);
    seedSpinodal(live);
    live.step();
    live.step();
    alouette::ImexBdf2 twin(grid, sp_model, kDt, opaque, alouette::FftKind::R2C, exec);
    seedSpinodal(twin);
    twin.step();
    twin.step();
    bool nan_refused = false;
    try {
      live.loadCheckpoint(nan_path);
    } catch (const std::exception&) {
      nan_refused = true;
    }
    requireAll(nan_refused, "ImexBdf2 must refuse non-finite history payload", comm);
    live.step();
    twin.step();
    const Norms intact = computeFieldDiffNorms(live.field(0), twin.field(0), comm);
    requireAll(intact.finite && intact.linf == 0.0,
               "Failed non-finite history load must leave live state and history untouched",
               comm);
  }

  if (exec == alouette::ExecutionKind::Device) {
    // Host <-> Device checkpoint roundtrip.
    alouette::SpectralGrid grid(16, 16, kTwoPi, kTwoPi);
    const std::string hd_path = (scratch / "hd_roundtrip.h5").string();
    alouette::ImexBdf2 host_ref(grid, sp_model, kDt, opaque, alouette::FftKind::R2C,
                                alouette::ExecutionKind::Host);
    seedSpinodal(host_ref);
    for (int s = 0; s < 10; ++s) host_ref.step();

    alouette::ImexBdf2 h1(grid, sp_model, kDt, opaque, alouette::FftKind::R2C,
                          alouette::ExecutionKind::Host);
    seedSpinodal(h1);
    for (int s = 0; s < 4; ++s) h1.step();
    h1.saveCheckpoint(hd_path);

    alouette::ImexBdf2 d2(grid, sp_model, kDt, opaque, alouette::FftKind::R2C,
                          alouette::ExecutionKind::Device);
    d2.loadCheckpoint(hd_path);
    for (int s = 4; s < 10; ++s) d2.step();
    const Norms h2d = computeFieldDiffNorms(d2.field(0), host_ref.field(0), comm);
    requireAll(h2d.finite && h2d.linf <= 1e-12, "Host->Device restart mismatch", comm);

    const std::string dh_path = (scratch / "dh_roundtrip.h5").string();
    alouette::ImexBdf2 d1(grid, sp_model, kDt, opaque, alouette::FftKind::R2C,
                          alouette::ExecutionKind::Device);
    seedSpinodal(d1);
    for (int s = 0; s < 4; ++s) d1.step();
    d1.saveCheckpoint(dh_path);

    alouette::ImexBdf2 h2(grid, sp_model, kDt, opaque, alouette::FftKind::R2C,
                          alouette::ExecutionKind::Host);
    h2.loadCheckpoint(dh_path);
    for (int s = 4; s < 10; ++s) h2.step();
    const Norms d2h = computeFieldDiffNorms(h2.field(0), host_ref.field(0), comm);
    requireAll(d2h.finite && d2h.linf <= 1e-12, "Device->Host restart mismatch", comm);
  }

  MPI_Barrier(comm);
  if (rank == 0) {
    std::error_code ec;
    std::filesystem::remove_all(scratch, ec);
  }
}

void test3dAndWorkloadReport(MPI_Comm comm, int rank,
                             alouette::ExecutionKind exec) {
  void* opaque = reinterpret_cast<void*>(comm);  // MPI_Comm handle as void*.
  alouette::generated::FreeEnergy_spinodal_ch sp_model;
  alouette::SpectralGrid grid(16, 16, 16, kTwoPi, kTwoPi, kTwoPi);
  alouette::ImexBdf2 solver(grid, sp_model, 0.01, opaque, alouette::FftKind::R2C, exec);
  const auto wr = solver.workloadReport();
  const std::size_t expected_hist =
      2u * static_cast<std::size_t>(solver.nFields()) *
      wr.local_spectral_modes * sizeof(std::complex<double>);
  requireAll(wr.scheme == "imex_bdf2" && wr.scheme_history_bytes == expected_hist,
             "Workload report mismatch for ImexBdf2", comm);
  seedSpinodal(solver, true);
  const auto m0 = solver.stateDiagnostics(0);
  for (int s = 0; s < 10; ++s) solver.step();
  const auto m1 = solver.stateDiagnostics(0);
  requireAll(m0.finite && m1.finite && std::abs(m1.mass - m0.mass) <= 1e-13,
             "3D spinodal_ch ImexBdf2 mass conservation failed", comm);
  if (rank == 0) {
    std::cout << "[3D spinodal_ch] mass drift=" << std::abs(m1.mass - m0.mass)
              << " history_bytes=" << wr.scheme_history_bytes << "\n";
  }
}

void testDeviceParity(MPI_Comm comm, int rank) {
  void* opaque = reinterpret_cast<void*>(comm);  // MPI_Comm handle as void*.
  alouette::generated::FreeEnergy_spinodal_ch sp_model;
  alouette::generated::FreeEnergy_mms_ac ac_model;
  auto gp_model = alouette::generated::makeModel("gp_fixture");

  alouette::SpectralGrid grid(32, 32, kTwoPi, kTwoPi);
  {
    alouette::ImexBdf2 h(grid, ac_model, 0.01, opaque, alouette::FftKind::R2C,
                         alouette::ExecutionKind::Host);
    alouette::ImexBdf2 d(grid, ac_model, 0.01, opaque, alouette::FftKind::R2C,
                         alouette::ExecutionKind::Device);
    seedSinSin(h);
    seedSinSin(d);
    for (int s = 0; s < 10; ++s) {
      h.step();
      d.step();
    }
    const Norms nrm = computeFieldDiffNorms(h.field(0), d.field(0), comm);
    if (rank == 0) std::cout << "[GPU parity mms_ac] Linf=" << nrm.linf << "\n";
    requireAll(nrm.finite && nrm.linf <= 1e-12, "GPU parity mms_ac failed", comm);
  }
  {
    alouette::ImexBdf2 h(grid, sp_model, 0.01, opaque, alouette::FftKind::R2C,
                         alouette::ExecutionKind::Host);
    alouette::ImexBdf2 d(grid, sp_model, 0.01, opaque, alouette::FftKind::R2C,
                         alouette::ExecutionKind::Device);
    seedSpinodal(h);
    seedSpinodal(d);
    for (int s = 0; s < 10; ++s) {
      h.step();
      d.step();
    }
    const Norms nrm = computeFieldDiffNorms(h.field(0), d.field(0), comm);
    if (rank == 0) std::cout << "[GPU parity spinodal_ch] Linf=" << nrm.linf << "\n";
    requireAll(nrm.finite && nrm.linf <= 1e-12, "GPU parity spinodal_ch failed", comm);
  }
  {
    alouette::ImexBdf2 h(grid, *gp_model, 0.005, opaque, alouette::FftKind::R2C,
                         alouette::ExecutionKind::Host);
    alouette::ImexBdf2 d(grid, *gp_model, 0.005, opaque, alouette::FftKind::R2C,
                         alouette::ExecutionKind::Device);
    seedGpFixture(h);
    seedGpFixture(d);
    for (int s = 0; s < 10; ++s) {
      h.step();
      d.step();
    }
    for (int a = 0; a < gp_model->nFields(); ++a) {
      const Norms nrm = computeFieldDiffNorms(h.field(a), d.field(a), comm);
      requireAll(nrm.finite && nrm.linf <= 1e-12, "GPU parity gp_fixture failed", comm);
    }
  }
}

}  // namespace

/**
 * \brief Entry point for the IMEX-BDF2 verification suite.
 * \param argc Argument count.
 * \param argv Argument vector (`--device` enables CUDA tests).
 * \return 0 on pass, non-zero on failure.
 */
int main(int argc, char** argv) {
  bool use_device = false;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--device") {
      use_device = true;
    }
  }
  alouette::Runtime::init(argc, argv);
  MPI_Comm comm = MPI_COMM_WORLD;
  int rank = 0;
  MPI_Comm_rank(comm, &rank);

  int rc = 0;
  try {
    const auto exec =
        use_device ? alouette::ExecutionKind::Device : alouette::ExecutionKind::Host;
    if (use_device) {
      testDeviceParity(comm, rank);
      testFissionGasEquilibrium(comm, rank, exec);
      testDirectCheckpointAndRefusals(comm, rank, exec);
      test3dAndWorkloadReport(comm, rank, exec);
    } else {
      testArs222StartupOrder(comm, rank);
      testMmsAcConvergence(comm, rank);
      testMmsChAndMassConservation(comm, rank);
      testGpMmsConvergence(comm, rank);
      testVariableStepConvergence(comm, rank);
      testFissionGasEquilibrium(comm, rank, exec);
      testDirectCheckpointAndRefusals(comm, rank, exec);
      test3dAndWorkloadReport(comm, rank, exec);
    }
    if (rank == 0) {
      std::cout << "PASS test_imex_bdf2"
                << (use_device ? " (--device)" : "") << "\n";
    }
  } catch (const std::exception& e) {
    std::cerr << "FAIL rank " << rank << ": " << e.what() << "\n";
    rc = 1;
  }
  alouette::Runtime::finalize();
  return rc;
}
