// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file installed_legacy_test.cxx
 * \brief Standalone installed-prefix consumer test protecting the legacy
 *        Model, solver, runtime, checkpoint-history, and cell API contracts.
 * \author Tommaso Barani
 */

#include "alouette/core/BuildInfo.h"
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/FftBackend.h"
#include "alouette/homogenization/mechanics/MechanicsCell.h"
#include "alouette/homogenization/thermal/ThermalCell.h"
#include "alouette/models/Model.h"
#include "alouette/time/AdamsBashforthMoulton.h"
#include "alouette/time/StabilizedSemiImplicit.h"
#include "free_energy_registry.h"

#include <mpi.h>
#include <nlohmann/json.hpp>

#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double kTwoPi = 2.0 * std::numbers::pi;

/**
 * \brief Throw when a contract check fails.
 * \param condition Required condition.
 * \param msg       Diagnostic text.
 */
void require(bool condition, const std::string& msg) {
  if (!condition) {
    throw std::runtime_error("installed_legacy_test failed: " + msg);
  }
}

/**
 * \brief Throw when two scalar values differ by more than `tol`.
 * \param got      Observed value.
 * \param expected Reference value.
 * \param tol      Maximum allowed absolute error.
 * \param msg      Check description.
 */
void requireClose(double got, double expected, double tol,
                  const std::string& msg) {
  const double err = std::fabs(got - expected);
  if (!(err <= tol)) {
    throw std::runtime_error(
        "installed_legacy_test mismatch in " + msg + ": got " +
        std::to_string(got) + ", expected " + std::to_string(expected) +
        " (err=" + std::to_string(err) + ", tol=" + std::to_string(tol) + ")");
  }
}

/**
 * \brief External Model subclass mimicking a coupled consumer's contract.
 *
 * Maps user order `(c, phi)` to canonical model order `(0: phi [nonconserved],
 * 1: c [conserved])`, supplies custom `L`, `P`, selective gradient/flux
 * capabilities, asymmetric forcing, and caller-communicator plumbing.
 */
class PermutedCoupledModel final : public alouette::Model {
 public:
  /**
   * \brief Construct the external coupled model.
   * \param L_phi   Order-parameter mobility.
   * \param kappa   Gradient coefficient on `phi`.
   * \param D_a     Diffusivity at `phi = 1`.
   * \param D_b     Diffusivity at `phi = 0`.
   * \param D_ref   Reference diffusivity for the semi-implicit split.
   * \param W       Double-well height on `phi`.
   */
  PermutedCoupledModel(double L_phi, double kappa, double D_a, double D_b,
                       double D_ref, double W)
      : L_phi_(L_phi),
        kappa_(kappa),
        D_a_(D_a),
        D_b_(D_b),
        D_ref_(D_ref),
        W_(W) {}

  /// \return 1 non-conserved field (`phi`).
  int nNonconserved() const override { return 1; }
  /// \return 1 conserved field (`c`).
  int nConserved() const override { return 1; }
  /// \param field Canonical field index.
  /// \return `"phi"` for 0, `"c"` for 1.
  std::string fieldName(int field) const override {
    return field == 0 ? "phi" : "c";
  }

  /// \return Model index corresponding to user slot `(0: c, 1: phi)`.
  int modelIndexForUserSlot(int user_slot) const {
    return user_slot == 0 ? 1 : 0;
  }

  /// \return Always true (gradient required for `J_c`).
  bool needsGradients() const override { return true; }

  /// \param field Canonical field index.
  /// \return Selective capabilities (gradient on both, flux on `c` only).
  alouette::FieldCapabilities fieldCapabilities(int field) const override {
    if (field == 0) {
      return alouette::FieldCapabilities{true, false, false, false};
    }
    return alouette::FieldCapabilities{true, false, true, false};
  }

  /// \param field Canonical field index.
  /// \return True for `c` (index 1).
  bool hasFlux(int field) const override { return field == 1; }

  /// \return True (asymmetric manufactured forcing).
  bool hasSource() const override { return true; }

  /// \param field Canonical field index.
  /// \return True for `c`.
  bool conservesMass(int field) const override { return field == 1; }

  /// \param field Canonical field index.
  /// \return Stabilization constant (0.05 for `phi`, 0.0 for `c`).
  double stabilization(int field) const override {
    return field == 0 ? 0.05 : 0.0;
  }

  /// \param field Canonical field index.
  /// \return Gradient energy coefficient (`kappa` for `phi`, 0.0 for `c`).
  double gradientCoeff(int field) const override {
    return field == 0 ? kappa_ : 0.0;
  }

  /// \param mpi_comm Caller communicator (opaque `void*`).
  void setMpiComm(void* mpi_comm) override { mpi_comm_ = mpi_comm; }

  /// \return Stored communicator pointer for verification.
  void* storedMpiComm() const noexcept { return mpi_comm_; }

  /// \return Model label.
  std::string name() const override { return "external_permuted_coupled"; }

  /**
   * \brief Diagonal linear symbol for `phi` (`-L_phi kappa k^2`) and `c` (`-D_ref k^2`).
   * \param field Canonical field index.
   * \param grid  Authoritative solver grid with global offsets.
   * \param L     Output spectral symbol slab.
   */
  void linearSymbol(int field, const alouette::SpectralGrid2D& grid,
                    alouette::Field<std::complex<double>>& L) const override {
    const int nx = L.extent(0);
    const int ny = L.extent(1);
    const int nz = L.extent(2);
    const double coeff = field == 0 ? -L_phi_ * kappa_ : -D_ref_;
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          const double q = grid.ksq(i, j, k);
          L.host(i, j, k) = std::complex<double>(coeff * q, 0.0);
        }
      }
    }
  }

  /**
   * \brief Nonlinear symbol multiplier (`1` for `phi`, `-k^2` for `c`).
   * \param field Canonical field index.
   * \param grid  Authoritative solver grid with global offsets.
   * \param P     Output spectral symbol slab.
   */
  void nonlinearSymbol(int field, const alouette::SpectralGrid2D& grid,
                       alouette::Field<std::complex<double>>& P) const override {
    const int nx = P.extent(0);
    const int ny = P.extent(1);
    const int nz = P.extent(2);
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          const double val = field == 0 ? 1.0 : -grid.ksq(i, j, k);
          P.host(i, j, k) = std::complex<double>(val, 0.0);
        }
      }
    }
  }

  /**
   * \brief Unsupported derivative-free entry point (always throws).
   * \param u Real fields.
   * \param N Output densities.
   */
  void explicitRhs(const alouette::ConstFields& u,
                   const alouette::Fields& N) const override {
    (void)u;
    (void)N;
    throw std::logic_error(
        "PermutedCoupledModel requires derivative-aware explicitRhs");
  }

  /**
   * \brief Derivative-aware local density (`phi` relaxes; `c` uses flux + source).
   * \param u Real fields `(phi, c)`.
   * \param d Field derivatives (reads `d(0, 0)` only to ensure availability).
   * \param N Output densities.
   */
  void explicitRhs(const alouette::ConstFields& u,
                   const alouette::FieldDerivatives& d,
                   const alouette::Fields& N) const override {
    const auto& phi = u[0].get();
    const auto& c = u[1].get();
    auto& n_phi = N[0].get();
    auto& n_c = N[1].get();
    const int nx = phi.extent(0);
    const int ny = phi.extent(1);
    const int nz = phi.extent(2);
    (void)d.d(0, 0);  // Exercise selective gradient indexing for phi.
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          const double p = phi.host(i, j, k);
          const double gp = 2.0 * p * (1.0 - p) * (1.0 - 2.0 * p);
          n_phi.host(i, j, k) = -L_phi_ * (W_ * gp + 0.05 * (c.host(i, j, k) - 0.5));
          n_c.host(i, j, k) = 0.0;
        }
      }
    }
  }

  /**
   * \brief Flux density `J_{1,axis} = (D(phi) - D_ref) * d(c)/dx_axis`.
   * \param u Real fields `(phi, c)`.
   * \param d Field derivatives.
   * \param J Output flux buffers indexed `field * dim + axis`.
   */
  void fluxDensity(const alouette::ConstFields& u,
                   const alouette::FieldDerivatives& d,
                   alouette::Fields& J) const override {
    const auto& phi = u[0].get();
    const int nx = phi.extent(0);
    const int ny = phi.extent(1);
    const int nz = phi.extent(2);
    for (int axis = 0; axis < d.dim; ++axis) {
      const auto& dc = d.d(1, axis);
      auto& jc = J[static_cast<std::size_t>(d.dim + axis)].get();
      for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
          for (int i = 0; i < nx; ++i) {
            const double p = phi.host(i, j, k);
            const double h = p * p * (3.0 - 2.0 * p);
            const double D = h * D_a_ + (1.0 - h) * D_b_;
            jc.host(i, j, k) = (D - D_ref_) * dc.host(i, j, k);
          }
        }
      }
    }
  }

  /**
   * \brief Spatially asymmetric forcing on `c` using global offsets.
   * \param field Canonical field index.
   * \param grid  Authoritative solver grid.
   * \param t     Current stage time.
   * \param out   Output forcing slab.
   */
  void source(int field, const alouette::SpectralGrid2D& grid, double t,
              alouette::Field<double>& out) const override {
    const int nx = out.extent(0);
    const int ny = out.extent(1);
    const int nz = out.extent(2);
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        const double y = (grid.oy0 + j) * grid.dy;
        for (int i = 0; i < nx; ++i) {
          const double x = (grid.ox0 + i) * grid.dx;
          if (field == 1) {
            out.host(i, j, k) =
                0.01 * std::cos(t) * std::sin(kTwoPi * x / grid.Lx) *
                std::cos(kTwoPi * y / grid.Ly);
          } else {
            out.host(i, j, k) = 0.0;
          }
        }
      }
    }
  }

  /**
   * \brief Bulk free-energy density for Lyapunov diagnostics.
   * \param u   Real fields `(phi, c)`.
   * \param out Output energy density slab.
   */
  void bulkDensity(const alouette::ConstFields& u,
                   alouette::Field<double>& out) const override {
    const auto& phi = u[0].get();
    const int nx = phi.extent(0);
    const int ny = phi.extent(1);
    const int nz = phi.extent(2);
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          const double p = phi.host(i, j, k);
          const double g = p * p * (1.0 - p) * (1.0 - p);
          out.host(i, j, k) = W_ * g;
        }
      }
    }
  }

 private:
  double L_phi_{1.0};
  double kappa_{0.02};
  double D_a_{1.2};
  double D_b_{0.4};
  double D_ref_{0.8};
  double W_{0.5};
  void* mpi_comm_{nullptr};
};

/**
 * \brief Global max absolute difference between two distributed field slabs.
 * \param a    First field.
 * \param b    Second field.
 * \param comm MPI communicator covering both slabs.
 * \return Global maximum `|a - b|`.
 */
double globalMaxDiff(const alouette::Field<double>& a,
                     const alouette::Field<double>& b, MPI_Comm comm) {
  require(a.extent(0) == b.extent(0) && a.extent(1) == b.extent(1) &&
              a.extent(2) == b.extent(2),
          "globalMaxDiff shape mismatch");
  double local_max = 0.0;
  for (int k = 0; k < a.extent(2); ++k) {
    for (int j = 0; j < a.extent(1); ++j) {
      for (int i = 0; i < a.extent(0); ++i) {
        local_max = std::fmax(local_max,
                              std::fabs(a.host(i, j, k) - b.host(i, j, k)));
      }
    }
  }
  double global_max = 0.0;
  MPI_Allreduce(&local_max, &global_max, 1, MPI_DOUBLE, MPI_MAX, comm);
  return global_max;
}

/**
 * \brief Global arithmetic mean of a distributed real field.
 * \param f            Local field slab.
 * \param global_cells Total cell count across `comm`.
 * \param comm         MPI communicator.
 * \return Global mean.
 */
double globalMean(const alouette::Field<double>& f, std::size_t global_cells,
                  MPI_Comm comm) {
  double local_sum = 0.0;
  for (int k = 0; k < f.extent(2); ++k) {
    for (int j = 0; j < f.extent(1); ++j) {
      for (int i = 0; i < f.extent(0); ++i) {
        local_sum += f.host(i, j, k);
      }
    }
  }
  double global_sum = 0.0;
  MPI_Allreduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, comm);
  return global_sum / static_cast<double>(global_cells);
}

/**
 * \brief Seed an asymmetric 2D field using global coordinates from `solver.grid()`.
 * \param solver Target solver owning the slab.
 * \param field  Field index.
 * \param offset Constant shift distinguishing independent instances.
 */
void seedAsymmetric(alouette::StabilizedSemiImplicit& solver, int field,
                    double offset) {
  const auto& g = solver.grid();
  auto& f = solver.field(field);
  for (int k = 0; k < f.extent(2); ++k) {
    for (int j = 0; j < f.extent(1); ++j) {
      const double y = (solver.localY0() + j) * g.dy;
      for (int i = 0; i < f.extent(0); ++i) {
        const double x = (solver.localX0() + i) * g.dx;
        f.host(i, j, k) =
            offset + 0.15 * std::sin(kTwoPi * x / g.Lx) +
            0.07 * std::cos(2.0 * kTwoPi * y / g.Ly) +
            0.03 * std::sin(kTwoPi * (x / g.Lx + 2.0 * y / g.Ly));
      }
    }
  }
}

/**
 * \brief Exercise the external SLOTH-like Model on MPI_COMM_WORLD and asymmetrically on MPI_COMM_SELF.
 * \param world_comm Caller-owned MPI_COMM_WORLD handle.
 * \param rank       Caller rank in `world_comm`.
 */
void testExternalModel(MPI_Comm world_comm, int rank) {
  void* opaque_world =
      reinterpret_cast<void*>(world_comm);  // MPI_Comm handle as void*

  PermutedCoupledModel model_a(1.0, 0.02, 1.2, 0.4, 0.8, 0.5);
  PermutedCoupledModel model_b(1.0, 0.02, 1.2, 0.4, 0.8, 0.5);
  model_a.setMpiComm(opaque_world);
  model_b.setMpiComm(opaque_world);
  require(model_a.storedMpiComm() == opaque_world, "setMpiComm stores world");
  require(model_a.modelIndexForUserSlot(0) == 1 &&
              model_a.modelIndexForUserSlot(1) == 0,
          "nontrivial user<->model permutation");

  alouette::SpectralGrid grid(16, 16, 2.0, 2.0);
  alouette::StabilizedSemiImplicit s_a(grid, model_a, 1e-3, opaque_world);
  alouette::StabilizedSemiImplicit s_b(grid, model_b, 1e-3, opaque_world);
  seedAsymmetric(s_a, 0, 0.45);
  seedAsymmetric(s_a, 1, 0.30);
  seedAsymmetric(s_b, 0, 0.60);
  seedAsymmetric(s_b, 1, 0.70);

  for (int step = 0; step < 3; ++step) {
    s_a.step();
    s_b.step();
  }
  const auto diag0 = s_a.stateDiagnostics(0);
  const auto diag1 = s_a.stateDiagnostics(1);
  require(diag0.finite && diag1.finite, "external model finite diagnostics");
  require(std::isfinite(s_a.lyapunov()) && std::isfinite(s_b.lyapunov()),
          "external model finite lyapunov");
  require(globalMaxDiff(s_a.field(1), s_b.field(1), world_comm) > 0.1,
          "two concurrent instances stay independent");

  // Asymmetric MPI_COMM_SELF solve on rank 0 only (no hidden world collective).
  if (rank == 0) {
    MPI_Comm self_comm = MPI_COMM_SELF;
    void* opaque_self =
        reinterpret_cast<void*>(self_comm);  // MPI_Comm handle as void*
    PermutedCoupledModel self_model(1.0, 0.02, 1.2, 0.4, 0.8, 0.5);
    self_model.setMpiComm(opaque_self);
    alouette::StabilizedSemiImplicit s_self(grid, self_model, 1e-3, opaque_self);
    seedAsymmetric(s_self, 0, 0.5);
    seedAsymmetric(s_self, 1, 0.4);
    s_self.step();
    require(s_self.stateDiagnostics(0).finite &&
                s_self.stateDiagnostics(1).finite,
            "asymmetric MPI_COMM_SELF finite diagnostics");
    require(std::isfinite(s_self.lyapunov()),
            "asymmetric MPI_COMM_SELF finite lyapunov");
  }
  MPI_Barrier(world_comm);
}

/**
 * \brief Exercise registered legacy model SSI and ABM save-trial-restore-retry.
 * \param world_comm Caller-owned MPI_COMM_WORLD handle.
 */
void testRegisteredModelRetry(MPI_Comm world_comm) {
  void* opaque_world =
      reinterpret_cast<void*>(world_comm);  // MPI_Comm handle as void*
  auto model = alouette::generated::makeModel("spinodal_ch");
  alouette::SpectralGrid grid(16, 16, kTwoPi, kTwoPi);

  // 1) SSI clock vs advance semantics and save-trial-restore-retry.
  {
    alouette::StabilizedSemiImplicit s_ref(grid, *model, 0.005, opaque_world);
    alouette::StabilizedSemiImplicit s_tri(grid, *model, 0.005, opaque_world);
    seedAsymmetric(s_ref, 0, 0.0);
    seedAsymmetric(s_tri, 0, 0.0);

    const double t_before = s_ref.time();
    s_ref.advance(0.005, t_before);
    requireClose(s_ref.time(), t_before, 0.0,
                 "advance() does not move the clock");
    s_ref.setTime(t_before + 0.005);
    s_tri.step();
    requireClose(s_tri.time(), t_before + 0.005, 1e-15,
                 "step() advances the clock by dt");
    require(globalMaxDiff(s_ref.field(0), s_tri.field(0), world_comm) <= 1e-13,
            "advance(dt,t) matches step()");

    // Snapshot, run rejected trial, restore, and retry.
    const alouette::Field<double> saved_u(s_tri.field(0));
    const double saved_t = s_tri.time();
    s_tri.setDt(0.02);
    s_tri.step();
    require(globalMaxDiff(s_tri.field(0), saved_u, world_comm) > 1e-5,
            "SSI rejected trial modifies state");

    s_tri.field(0).copyFrom(saved_u);
    s_tri.setTime(saved_t);
    s_tri.setDt(0.005);
    s_ref.step();
    s_tri.step();
    require(globalMaxDiff(s_ref.field(0), s_tri.field(0), world_comm) <= 1e-13,
            "SSI restore-retry matches reference");
  }

  // 2) ABM save-trial-restore-retry with nontrivial multistep history.
  {
    alouette::AdamsBashforthMoulton ref(grid, *model, 0.005, opaque_world);
    alouette::AdamsBashforthMoulton tri(grid, *model, 0.005, opaque_world);
    for (auto* s : {&ref, &tri}) {
      s->setPredictorOrder(2);
      s->setCorrectorOrder(2);
      s->setCorrectorSteps(1);
      s->setSubsteps(2);
      seedAsymmetric(*s, 0, 0.0);
    }

    // Build nontrivial multistep history.
    ref.step();
    tri.step();
    ref.step();
    tri.step();
    require(tri.integrationMetadata().history == "saved",
            "ABM history metadata reports saved");

    // Snapshot live state, clock, and multistep history.
    const alouette::Field<double> saved_u(tri.field(0));
    const double saved_t = tri.time();
    const alouette::CheckpointHistoryPayload saved_hist =
        tri.stageCheckpointHistory();
    require(saved_hist.hist_len > 0, "ABM saved hist_len > 0");

    // Rejected trial with altered dt.
    tri.setDt(0.02);
    tri.step();
    require(globalMaxDiff(tri.field(0), saved_u, world_comm) > 1e-5,
            "ABM rejected trial modifies state");

    // Restore and retry.
    tri.field(0).copyFrom(saved_u);
    tri.setTime(saved_t);
    tri.setDt(0.005);
    tri.stageCheckpointHistoryRestore(saved_hist);
    tri.commitStagedCheckpointHistory();

    ref.step();
    tri.step();
    ref.step();
    tri.step();
    const double abm_err =
        globalMaxDiff(ref.field(0), tri.field(0), world_comm);
    require(abm_err <= 1e-12, "ABM restore-retry matches reference");
    requireClose(tri.stateDiagnostics(0).mass, ref.stateDiagnostics(0).mass,
                 1e-12, "ABM restore-retry mass matches");
  }
}

/**
 * \brief Exercise reusable ThermalCell and MechanicsCell solves on SELF and WORLD.
 * \param world_comm Caller-owned MPI_COMM_WORLD handle.
 * \param np         World communicator size.
 */
void testReusableCells(MPI_Comm world_comm, int np) {
  constexpr int kNx = 16;
  constexpr int kNy = 16;
  alouette::SpectralGrid grid(kNx, kNy, 1.0, 1.0);
  auto pf_model = alouette::generated::makeModel("spinodal_ch");
  void* opaque_world =
      reinterpret_cast<void*>(world_comm);  // MPI_Comm handle as void*
  alouette::StabilizedSemiImplicit pf_guard(grid, *pf_model, 1e-3,
                                            opaque_world);
  seedAsymmetric(pf_guard, 0, 0.2);
  const alouette::Field<double> pf_before(pf_guard.field(0));

  auto run_cells = [&](MPI_Comm comm) {
    void* opaque_comm =
        reinterpret_cast<void*>(comm);  // MPI_Comm handle as void*

    // ThermalCell: two-layer laminate along x (Reuss series mean = 1.8).
    auto layout = alouette::makeHeffteBackend(alouette::FftKind::R2C, kNx, kNy,
                                              1, opaque_comm);
    const auto tlo = layout->inboxLow();
    const auto thi = layout->inboxHigh();
    const int lnx = thi[0] - tlo[0] + 1;
    const int lny = thi[1] - tlo[1] + 1;
    const int lnz = thi[2] - tlo[2] + 1;
    require(lnx > 0 && lny > 0 && lnz == 1, "ThermalCell local box bounds");

    alouette::Field<double> lam("lambda", lnx, lny, lnz);
    for (int j = 0; j < lny; ++j) {
      for (int i = 0; i < lnx; ++i) {
        const int gx = tlo[0] + i;
        lam.host(i, j, 0) = (gx < kNx / 2) ? 1.0 : 9.0;
      }
    }
    alouette::homogenization::thermal::ThermalCell tcell(
        grid, opaque_comm, lam,
        alouette::homogenization::thermal::GreenOperatorKind::WillotFD,
        alouette::homogenization::thermal::FaceRule::HarmonicMean);
    require(tcell.localLow() == tlo && tcell.localHigh() == thi,
            "ThermalCell local box matches backend inbox");
    tcell.setMacroGradient({2.0, 0.0, 0.0}, /*reset_iterate=*/true);
    require(tcell.solve(2000, 1e-10), "ThermalCell laminate solve");
    requireClose(tcell.meanCurrent(0), 1.8 * 2.0, 1e-8,
                 "ThermalCell Reuss meanCurrent(0)");
    requireClose(globalMean(tcell.flux(0), kNx * kNy, comm), 1.8 * 2.0, 1e-8,
                 "ThermalCell global mean flux(0)");

    // Reuse same cell with updated homogeneous conductivity k = 4.0.
    alouette::Field<double> lam_hom("lambda_hom", lnx, lny, lnz);
    for (int j = 0; j < lny; ++j) {
      for (int i = 0; i < lnx; ++i) {
        lam_hom.host(i, j, 0) = 4.0;
      }
    }
    tcell.updateConductivity(lam_hom);
    tcell.setMacroGradient({-1.5, 0.5, 0.0}, /*reset_iterate=*/true);
    require(tcell.solve(2000, 1e-10), "ThermalCell updated solve");
    requireClose(tcell.meanCurrent(0), -6.0, 1e-10,
                 "ThermalCell updated meanCurrent(0)");
    requireClose(tcell.meanCurrent(1), 2.0, 1e-10,
                 "ThermalCell updated meanCurrent(1)");

    // MechanicsCell: homogeneous isotropic lambda=3, mu=2 (true tensor shear).
    alouette::Field<double> lam_m("lam_m", lnx, lny, lnz);
    alouette::Field<double> mu_m("mu_m", lnx, lny, lnz);
    for (int j = 0; j < lny; ++j) {
      for (int i = 0; i < lnx; ++i) {
        lam_m.host(i, j, 0) = 3.0;
        mu_m.host(i, j, 0) = 2.0;
      }
    }
    alouette::homogenization::mechanics::MechanicsCell mcell(
        grid, opaque_comm, lam_m, mu_m,
        alouette::homogenization::mechanics::GreenOperatorKind::WillotHEX1);
    const auto mlo = mcell.localLow();
    const auto mhi = mcell.localHigh();
    require(mlo == tlo && mhi == thi, "MechanicsCell local box matches");

    mcell.setMacroStrain({0.01, -0.005, 0.0, 0.01, 0.0, 0.0},
                         /*reset_iterate=*/true);
    require(mcell.solve(2000, 1e-10), "MechanicsCell solve 1");
    requireClose(mcell.meanStress(0), 0.055, 1e-11,
                 "MechanicsCell sigma_xx");
    requireClose(mcell.meanStress(1), -0.005, 1e-11,
                 "MechanicsCell sigma_yy");
    requireClose(mcell.meanStress(3), 0.04, 1e-11,
                 "MechanicsCell true tensor shear sigma_xy = 2*mu*eps_xy");

    // Reuse same MechanicsCell with updated reference moduli and second load.
    mcell.setReferenceModuli(4.0, 2.5);
    mcell.setMacroStrain({0.0, 0.0, 0.0, -0.02, 0.0, 0.0},
                         /*reset_iterate=*/true);
    require(mcell.solve(2000, 1e-10), "MechanicsCell solve 2");
    requireClose(mcell.meanStress(3), -0.08, 1e-11,
                 "MechanicsCell second-load true tensor shear");
  };

  run_cells(MPI_COMM_SELF);
  if (np <= 2 && kNy >= np) {
    run_cells(world_comm);
  }

  require(globalMaxDiff(pf_guard.field(0), pf_before, world_comm) == 0.0,
          "read-only cell solves must not modify phase-field solver state");
}

}  // namespace

/**
 * \brief Entry point for standalone installed-prefix legacy consumer test.
 * \param argc Argument count.
 * \param argv Argument vector.
 * \return 0 on success, 1 on failure.
 */
int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank = 0;
  int np = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &np);

  alouette::Runtime::init(argc, argv);
  int rc = 0;
  {
    try {
      require(alouette::Runtime::usable(), "Runtime::usable() after init");
      const auto info = nlohmann::json::parse(alouette::buildInfoJson());
      require(info.contains("fft"), "buildInfoJson contains 'fft' metadata");

      testExternalModel(MPI_COMM_WORLD, rank);
      testRegisteredModelRetry(MPI_COMM_WORLD);
      testReusableCells(MPI_COMM_WORLD, np);

      if (rank == 0) {
        std::printf(
            "PASS: eq.installed_legacy (np=%d, direct_fft=%s, periodic_fft=%s)\n",
            np, info["fft"].value("direct_backend", "unknown").c_str(),
            info["fft"].value("periodic_backend", "unknown").c_str());
      }
    } catch (const std::exception& e) {
      std::fprintf(stderr, "FAIL [rank %d]: %s\n", rank, e.what());
      rc = 1;
    }
  }
  alouette::Runtime::finalize();
  MPI_Finalize();
  return rc;
}
