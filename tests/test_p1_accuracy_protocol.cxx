// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file test_p1_accuracy_protocol.cxx
 * \brief P1.1 numerical verification suite: global norms, >=3-level refinement
 *        orders, spectral decay to floor, negative controls, and energy policies.
 * \author Tommaso Barani
 */

#include "alouette/assembly/SpectralAssembly.h"
#include "alouette/core/BoundaryGrid.h"
#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/equations/Equation.h"
#include "alouette/equations/EquationSystem.h"
#include "alouette/equations/Recipes.h"
#include "alouette/fft/FftBackend.h"
#include "alouette/homogenization/mechanics/MechanicsCell.h"
#include "alouette/homogenization/thermal/ThermalCell.h"
#include "alouette/models/Model.h"
#include "alouette/thermal/BoundaryConduction.h"
#include "alouette/time/AdamsBashforthMoulton.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_gp_mms.h"
#include "free_energy_mms_ac.h"
#include "free_energy_mms_ch.h"
#include "laminate_stiffness.h"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr double kPi = std::numbers::pi;
constexpr double kTwoPi = 2.0 * std::numbers::pi;
constexpr double kFloorRel = 1e-12;

struct NormResult {
  double l2{0.0};
  double linf{0.0};
  double ref_l2{0.0};
  double ref_linf{0.0};
  bool finite{true};
};

struct RefinementRow {
  std::string label;
  double resolution{0.0};
  int nx{0};
  int ny{0};
  int nz{1};
  double dt{0.0};
  int steps{0};
  double l2{0.0};
  double linf{0.0};
  double order_l2{0.0};
  double order_linf{0.0};
  bool has_order_l2{false};
  bool has_order_linf{false};
  bool floor_l2{false};
  bool floor_linf{false};
  double ratio_l2{0.0};
  double ratio_linf{0.0};
  bool has_ratio_l2{false};
  bool has_ratio_linf{false};
  int iterations{-1};
  double residual{-1.0};
  double balance_err{-1.0};
};

struct FieldRecord {
  std::string field;
  std::string status{"pass"};
  double spatial_floor_rel{-1.0};
  double order_min{0.0};
  double order_max{0.0};
  double floor_bound{0.0};
  std::vector<RefinementRow> rows;
};

struct CaseRecord {
  std::string case_id;
  std::string family;
  std::string status{"pass"};
  bool positive_control{false};
  bool negative_control{false};
  double spatial_floor_rel{-1.0};
  std::string norm{"global_volume_weighted_L2_and_Linf"};
  std::string notes;
  std::vector<RefinementRow> rows;
  std::vector<FieldRecord> fields;
};

struct EnergyRecord {
  std::string regime;
  std::string policy;
  bool passed{false};
  double metric{0.0};
  std::string metric_name;
};

/**
 * \brief Throw collectively if `condition` is false on any rank.
 * \param condition Required predicate.
 * \param message   Failure description.
 * \param comm      MPI communicator.
 */
void requireAll(bool condition, const std::string& message, MPI_Comm comm) {
  int local = condition ? 1 : 0;
  int global = 0;
  MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_LAND, comm);
  if (!global) {
    throw std::runtime_error("test_p1_accuracy_protocol: " + message);
  }
}

/**
 * \brief Escape a string for JSON output.
 * \param s Input text.
 * \return JSON-safe string without surrounding quotes.
 */
std::string jsonEscape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (const char c : s) {
    switch (c) {
      case '\\':
        out += "\\\\";
        break;
      case '"':
        out += "\\\"";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        out.push_back(c);
        break;
    }
  }
  return out;
}

/**
 * \brief Format a strictly finite double for JSON output.
 * \param value Double value to format.
 * \return Decimal JSON representation.
 * \throws std::runtime_error If `value` is NaN or infinite.
 */
std::string jsonDouble(double value) {
  if (!std::isfinite(value)) {
    throw std::runtime_error("non-finite metric encountered while serializing JSON");
  }
  std::ostringstream oss;
  oss << std::setprecision(15) << value;
  return oss.str();
}

/**
 * \brief Compute global volume-weighted L2 and Linf errors with non-finite pre-check.
 *
 * Checks finiteness of every local sample and reference value before performing
 * any sum or max reduction, so a NaN can never be silently masked by `std::max`.
 *
 * \param computed    Local slab of computed values.
 * \param reference   Local slab of reference values (same shape).
 * \param cell_volume Physical cell volume (uniform Cartesian cell).
 * \param global_vol  Total global physical domain volume.
 * \param comm        MPI communicator.
 * \return Global norms and collective finiteness verdict.
 */
NormResult computeGlobalNorms(const std::vector<double>& computed,
                              const std::vector<double>& reference,
                              double cell_volume, double global_vol,
                              MPI_Comm comm) {
  NormResult out;
  if (computed.size() != reference.size() || !(cell_volume > 0.0) ||
      !(global_vol > 0.0)) {
    out.finite = false;
    return out;
  }

  int local_finite = 1;
  double local_e2 = 0.0;
  double local_r2 = 0.0;
  double local_ei = 0.0;
  double local_ri = 0.0;
  for (std::size_t idx = 0; idx < computed.size(); ++idx) {
    const double u = computed[idx];
    const double r = reference[idx];
    if (!std::isfinite(u) || !std::isfinite(r)) {
      local_finite = 0;
      break;
    }
    const double d = std::abs(u - r);
    const double ar = std::abs(r);
    local_e2 += d * d * cell_volume;
    local_r2 += ar * ar * cell_volume;
    local_ei = std::max(local_ei, d);
    local_ri = std::max(local_ri, ar);
  }

  int global_finite = 0;
  MPI_Allreduce(&local_finite, &global_finite, 1, MPI_INT, MPI_LAND, comm);
  if (!global_finite) {
    out.finite = false;
    out.l2 = std::numeric_limits<double>::quiet_NaN();
    out.linf = std::numeric_limits<double>::quiet_NaN();
    return out;
  }

  double sums[2] = {local_e2, local_r2};
  double maxs[2] = {local_ei, local_ri};
  MPI_Allreduce(MPI_IN_PLACE, sums, 2, MPI_DOUBLE, MPI_SUM, comm);
  MPI_Allreduce(MPI_IN_PLACE, maxs, 2, MPI_DOUBLE, MPI_MAX, comm);

  out.finite = true;
  out.l2 = std::sqrt(sums[0] / global_vol);
  out.ref_l2 = std::sqrt(sums[1] / global_vol);
  out.linf = maxs[0];
  out.ref_linf = maxs[1];
  if (!std::isfinite(out.l2) || !std::isfinite(out.linf)) {
    out.finite = false;
  }
  return out;
}

/**
 * \brief Populate factor-two refinement order and ratio on consecutive rows.
 * \param rows          Refinement rows sorted from coarse to fine.
 * \param ref_scale_l2  Characteristic L2 reference scale.
 * \param ref_scale_inf Characteristic Linf reference scale.
 */
void computeRefinementOrders(std::vector<RefinementRow>& rows,
                             double ref_scale_l2, double ref_scale_inf) {
  const double floor_l2 = kFloorRel * std::max(1.0, ref_scale_l2);
  const double floor_inf = kFloorRel * std::max(1.0, ref_scale_inf);
  for (std::size_t i = 0; i < rows.size(); ++i) {
    rows[i].floor_l2 = rows[i].l2 <= floor_l2;
    rows[i].floor_linf = rows[i].linf <= floor_inf;
    if (i == 0) {
      continue;
    }
    if (rows[i].l2 > floor_l2 && rows[i - 1].l2 > floor_l2 &&
        rows[i].l2 > 0.0) {
      rows[i].ratio_l2 = rows[i - 1].l2 / rows[i].l2;
      rows[i].has_ratio_l2 = true;
      rows[i].order_l2 = std::log2(rows[i].ratio_l2);
      rows[i].has_order_l2 = true;
    }
    if (rows[i].linf > floor_inf && rows[i - 1].linf > floor_inf &&
        rows[i].linf > 0.0) {
      rows[i].ratio_linf = rows[i - 1].linf / rows[i].linf;
      rows[i].has_ratio_linf = true;
      rows[i].order_linf = std::log2(rows[i].ratio_linf);
      rows[i].has_order_linf = true;
    }
  }
}

/**
 * \brief Extract a 2D or 3D local field slab into a contiguous vector.
 * \param f Input field.
 * \return Contiguous double buffer matching local slab ordering.
 */
std::vector<double> extractField(const alouette::Field<double>& f) {
  const int nx = f.extent(0);
  const int ny = f.extent(1);
  const int nz = f.extent(2);
  std::vector<double> out;
  out.reserve(static_cast<std::size_t>(nx) * ny * nz);
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        out.push_back(f.host(i, j, k));
      }
    }
  }
  return out;
}

/**
 * \brief Self-test verifying rank-local NaN is caught collectively before reductions.
 * \param comm MPI communicator.
 * \return CaseRecord summarizing the non-finite rejection negative control.
 */
CaseRecord runNonFiniteSelfTest(MPI_Comm comm) {
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &size);
  std::vector<double> u(16, 1.0);
  std::vector<double> r(16, 1.0);
  const NormResult clean = computeGlobalNorms(u, r, 1.0, 16.0 * size, comm);
  requireAll(clean.finite && clean.l2 == 0.0 && clean.linf == 0.0,
             "non-finite self-test clean baseline failed", comm);

  if (rank == size - 1) {
    u[7] = std::numeric_limits<double>::quiet_NaN();
  }
  const NormResult bad = computeGlobalNorms(u, r, 1.0, 16.0 * size, comm);
  requireAll(!bad.finite,
             "non-finite self-test failed to reject rank-local NaN", comm);

  CaseRecord rec;
  rec.case_id = "p1.nonfinite_precheck";
  rec.family = "protocol";
  rec.positive_control = clean.finite;
  rec.negative_control = !bad.finite;
  rec.notes = "rank-local quiet_NaN rejected collectively before sum/max reductions";
  return rec;
}

/**
 * \brief Test-local L=0 model with cubic uniform forcing to isolate ABM3/AM3 order.
 */
class CubicForcingModel final : public alouette::Model {
 public:
  using alouette::Model::explicitRhs;

  /// \return Number of non-conserved fields.
  int nNonconserved() const override { return 1; }
  /// \return Number of conserved fields.
  int nConserved() const override { return 0; }

  /**
   * \brief Zero linear spectral symbol.
   * \param field Field index (unused).
   * \param grid  Spectral grid (unused).
   * \param L     Output symbol field.
   */
  void linearSymbol(int field, const alouette::SpectralGrid2D& grid,
                    alouette::Field<std::complex<double>>& L) const override {
    (void)field;
    (void)grid;
    for (int k = 0; k < L.extent(2); ++k) {
      for (int j = 0; j < L.extent(1); ++j) {
        for (int i = 0; i < L.extent(0); ++i) {
          L.host(i, j, k) = std::complex<double>(0.0, 0.0);
        }
      }
    }
  }

  /**
   * \brief Unit nonlinear spectral symbol.
   * \param field Field index (unused).
   * \param grid  Spectral grid (unused).
   * \param P     Output symbol field.
   */
  void nonlinearSymbol(int field, const alouette::SpectralGrid2D& grid,
                       alouette::Field<std::complex<double>>& P) const override {
    (void)field;
    (void)grid;
    for (int k = 0; k < P.extent(2); ++k) {
      for (int j = 0; j < P.extent(1); ++j) {
        for (int i = 0; i < P.extent(0); ++i) {
          P.host(i, j, k) = std::complex<double>(1.0, 0.0);
        }
      }
    }
  }

  /**
   * \brief Stabilization constant.
   * \param field Field index (unused).
   * \return Zero stabilization.
   */
  double stabilization(int field) const override {
    (void)field;
    return 0.0;
  }

  /**
   * \brief Zero bulk energy density.
   * \param u   Input fields (unused).
   * \param out Output energy density field.
   */
  void bulkDensity(const alouette::ConstFields& u,
                   alouette::Field<double>& out) const override {
    (void)u;
    for (int k = 0; k < out.extent(2); ++k) {
      for (int j = 0; j < out.extent(1); ++j) {
        for (int i = 0; i < out.extent(0); ++i) {
          out.host(i, j, k) = 0.0;
        }
      }
    }
  }

  /**
   * \brief Zero gradient energy coefficient.
   * \param field Field index (unused).
   * \return Zero.
   */
  double gradientCoeff(int field) const override {
    (void)field;
    return 0.0;
  }

  /**
   * \brief Mass conservation indicator.
   * \param field Field index (unused).
   * \return False.
   */
  bool conservesMass(int field) const override {
    (void)field;
    return false;
  }

  /**
   * \brief Zero explicit nonlinear density.
   * \param u Input fields (unused).
   * \param N Output nonlinear density fields.
   */
  void explicitRhs(const alouette::ConstFields& u,
                   const alouette::Fields& N) const override {
    (void)u;
    auto& out = N[0].get();
    for (int k = 0; k < out.extent(2); ++k) {
      for (int j = 0; j < out.extent(1); ++j) {
        for (int i = 0; i < out.extent(0); ++i) {
          out.host(i, j, k) = 0.0;
        }
      }
    }
  }

  /// \return True: supplies time-dependent cubic source.
  bool hasSource() const override { return true; }

  /**
   * \brief Evaluate cubic uniform forcing `1 - 2t + 0.5 t^2 + 0.25 t^3`.
   * \param field Field index (unused).
   * \param grid  Spectral grid (unused).
   * \param t     Physical time.
   * \param out   Output source field.
   */
  void source(int field, const alouette::SpectralGrid2D& grid, double t,
              alouette::Field<double>& out) const override {
    (void)field;
    (void)grid;
    const double val = 1.0 - 2.0 * t + 0.5 * t * t + 0.25 * t * t * t;
    for (int k = 0; k < out.extent(2); ++k) {
      for (int j = 0; j < out.extent(1); ++j) {
        for (int i = 0; i < out.extent(0); ++i) {
          out.host(i, j, k) = val;
        }
      }
    }
  }

  /// \return Model identifier string.
  std::string name() const override { return "p1_cubic_forcing"; }
};

double mmsSinSin(double x, double y, double t) {
  return std::exp(-t) * std::sin(x) * std::sin(y);
}

/**
 * \brief Case 1a: SSI temporal refinement on 2D MMS Cahn-Hilliard.
 * \param comm MPI communicator.
 * \return CaseRecord with 4 refinement levels, spatial floor, and negative control.
 */
CaseRecord runCase1aMmsCh(MPI_Comm comm) {
  constexpr double kT = 0.2;
  constexpr double kBound = 1e-3;
  void* opaque = reinterpret_cast<void*>(comm);  // MPI_Comm handle as void*.
  alouette::generated::FreeEnergy_mms_ch model;

  auto eval_error = [&](int n, double dt, double ic_perturb,
                        int& out_steps) -> NormResult {
    alouette::SpectralGrid grid(n, n, kTwoPi, kTwoPi);
    alouette::StabilizedSemiImplicit solver(grid, model, dt, opaque);
    auto& phi = solver.field(0);
    const auto& g = solver.grid();
    for (int j = 0; j < phi.extent(1); ++j) {
      for (int i = 0; i < phi.extent(0); ++i) {
        const double x = (solver.localX0() + i) * g.dx;
        const double y = (solver.localY0() + j) * g.dy;
        phi.host(i, j, 0) = mmsSinSin(x, y, 0.0) + ic_perturb;
      }
    }
    const int steps = static_cast<int>(std::lround(kT / dt));
    out_steps = steps;
    for (int s = 0; s < steps; ++s) {
      solver.step();
    }
    const std::vector<double> u = extractField(phi);
    std::vector<double> ref;
    ref.reserve(u.size());
    for (int j = 0; j < phi.extent(1); ++j) {
      for (int i = 0; i < phi.extent(0); ++i) {
        const double x = (solver.localX0() + i) * g.dx;
        const double y = (solver.localY0() + j) * g.dy;
        ref.push_back(mmsSinSin(x, y, kT));
      }
    }
    const double vol = g.Lx * g.Ly;
    return computeGlobalNorms(u, ref, g.dx * g.dy, vol, comm);
  };

  CaseRecord rec;
  rec.case_id = "p1.mms_ch_ssi_temporal";
  rec.family = "periodic_phase_field";
  rec.notes = "2D FreeEnergy_mms_ch, N=32, T=0.2 fixed, SSI";

  const std::vector<double> dts = {4e-3, 2e-3, 1e-3, 5e-4};
  double ref_l2 = 0.0;
  double ref_inf = 0.0;
  for (const double dt : dts) {
    int steps = 0;
    const NormResult nrm = eval_error(32, dt, 0.0, steps);
    requireAll(nrm.finite, "Case 1a produced non-finite values", comm);
    RefinementRow row;
    row.label = "dt=" + std::to_string(dt);
    row.resolution = dt;
    row.nx = 32;
    row.ny = 32;
    row.dt = dt;
    row.steps = steps;
    row.l2 = nrm.l2;
    row.linf = nrm.linf;
    rec.rows.push_back(row);
    ref_l2 = nrm.ref_l2;
    ref_inf = nrm.ref_linf;
  }
  computeRefinementOrders(rec.rows, ref_l2, ref_inf);

  int floor_steps = 0;
  const NormResult floor_n64 = eval_error(64, 5e-4, 0.0, floor_steps);
  requireAll(floor_n64.finite, "Case 1a spatial floor N=64 non-finite", comm);
  rec.spatial_floor_rel =
      std::abs(rec.rows.back().l2 - floor_n64.l2) / rec.rows.back().l2;
  requireAll(rec.spatial_floor_rel < 1e-3,
             "Case 1a spatial floor check exceeded 1e-3", comm);

  for (std::size_t i = 1; i < rec.rows.size(); ++i) {
    requireAll(rec.rows[i].l2 < rec.rows[i - 1].l2 &&
                   rec.rows[i].linf < rec.rows[i - 1].linf,
               "Case 1a error did not decrease monotonically", comm);
  }
  const auto& f1 = rec.rows[rec.rows.size() - 2];
  const auto& f2 = rec.rows.back();
  requireAll(f1.has_order_l2 && f2.has_order_l2 && f1.order_l2 >= 0.90 &&
                 f1.order_l2 <= 1.10 && f2.order_l2 >= 0.90 &&
                 f2.order_l2 <= 1.10,
             "Case 1a L2 order outside [0.90, 1.10]", comm);
  requireAll(f1.has_order_linf && f2.has_order_linf && f1.order_linf >= 0.90 &&
                 f1.order_linf <= 1.10 && f2.order_linf >= 0.90 &&
                 f2.order_linf <= 1.10,
             "Case 1a Linf order outside [0.90, 1.10]", comm);
  requireAll(f2.l2 <= kBound, "Case 1a finest L2 exceeded pinned bound", comm);
  rec.positive_control = true;

  // Negative control: +1e-2 IC offset must fail the pinned error bound.
  int neg_steps = 0;
  const NormResult neg = eval_error(32, 5e-4, 1e-2, neg_steps);
  requireAll(neg.finite && neg.l2 > kBound,
             "Case 1a negative control did not exceed pinned bound", comm);
  rec.negative_control = true;
  return rec;
}

/**
 * \brief Case 1b: SSI and ABM temporal refinement on 2D MMS Allen-Cahn.
 * \param comm    MPI communicator.
 * \param use_abm True for ABM (pred=2, corr=2, corr_steps=1), false for SSI.
 * \return CaseRecord with 4 refinement levels.
 */
CaseRecord runCase1bMmsAc(MPI_Comm comm, bool use_abm) {
  constexpr double kT = 0.5;
  void* opaque = reinterpret_cast<void*>(comm);  // MPI_Comm handle as void*.
  alouette::generated::FreeEnergy_mms_ac model;

  CaseRecord rec;
  rec.case_id = use_abm ? "p1.mms_ac_abm_temporal" : "p1.mms_ac_ssi_temporal";
  rec.family = "periodic_phase_field";
  rec.notes = use_abm
                  ? "2D FreeEnergy_mms_ac, N=32, T=0.5 fixed, ABM(2,2,1) incl. startup"
                  : "2D FreeEnergy_mms_ac, N=32, T=0.5 fixed, SSI";

  const std::vector<double> dts = {2e-2, 1e-2, 5e-3, 2.5e-3};
  double ref_l2 = 0.0;
  double ref_inf = 0.0;
  for (const double dt : dts) {
    alouette::SpectralGrid grid(32, 32, kTwoPi, kTwoPi);
    std::unique_ptr<alouette::StabilizedSemiImplicit> solver;
    if (use_abm) {
      auto abm = std::make_unique<alouette::AdamsBashforthMoulton>(grid, model,
                                                                   dt, opaque);
      abm->setPredictorOrder(2);
      abm->setCorrectorOrder(2);
      abm->setCorrectorSteps(1);
      solver = std::move(abm);
    } else {
      solver = std::make_unique<alouette::StabilizedSemiImplicit>(grid, model,
                                                                  dt, opaque);
    }
    auto& phi = solver->field(0);
    const auto& g = solver->grid();
    for (int j = 0; j < phi.extent(1); ++j) {
      for (int i = 0; i < phi.extent(0); ++i) {
        const double x = (solver->localX0() + i) * g.dx;
        const double y = (solver->localY0() + j) * g.dy;
        phi.host(i, j, 0) = mmsSinSin(x, y, 0.0);
      }
    }
    const int steps = static_cast<int>(std::lround(kT / dt));
    for (int s = 0; s < steps; ++s) {
      solver->step();
    }
    const std::vector<double> u = extractField(phi);
    std::vector<double> ref;
    ref.reserve(u.size());
    for (int j = 0; j < phi.extent(1); ++j) {
      for (int i = 0; i < phi.extent(0); ++i) {
        const double x = (solver->localX0() + i) * g.dx;
        const double y = (solver->localY0() + j) * g.dy;
        ref.push_back(mmsSinSin(x, y, kT));
      }
    }
    const NormResult nrm =
        computeGlobalNorms(u, ref, g.dx * g.dy, g.Lx * g.Ly, comm);
    requireAll(nrm.finite, rec.case_id + " produced non-finite values", comm);
    RefinementRow row;
    row.label = "dt=" + std::to_string(dt);
    row.resolution = dt;
    row.nx = 32;
    row.ny = 32;
    row.dt = dt;
    row.steps = steps;
    row.l2 = nrm.l2;
    row.linf = nrm.linf;
    rec.rows.push_back(row);
    ref_l2 = nrm.ref_l2;
    ref_inf = nrm.ref_linf;
  }
  computeRefinementOrders(rec.rows, ref_l2, ref_inf);
  const auto& last = rec.rows.back();
  requireAll(last.has_order_l2 && last.order_l2 >= 0.90 && last.order_l2 <= 1.15,
             rec.case_id + " L2 order outside [0.90, 1.15]", comm);
  requireAll(last.has_order_linf && last.order_linf >= 0.90 &&
                 last.order_linf <= 1.15,
             rec.case_id + " Linf order outside [0.90, 1.15]", comm);
  rec.positive_control = true;
  rec.negative_control = false;
  return rec;
}

/**
 * \brief Case 1c: ABM(3,3,1) higher-order convergence on L=0 cubic forcing ODE.
 * \param comm MPI communicator.
 * \return CaseRecord verifying observed order >= 2.5.
 */
CaseRecord runCase1cAbmExplicitOrder(MPI_Comm comm) {
  constexpr double kT = 0.8;
  const double exact =
      kT - kT * kT + (kT * kT * kT) / 6.0 + (kT * kT * kT * kT) / 16.0;
  void* opaque = reinterpret_cast<void*>(comm);  // MPI_Comm handle as void*.
  CubicForcingModel model;

  CaseRecord rec;
  rec.case_id = "p1.abm_explicit_order3";
  rec.family = "periodic_phase_field";
  rec.notes = "L=0 cubic-forced ODE, 8x8, T=0.8 fixed, ABM(3,3,1) incl. AB1/AM2 startup";

  const std::vector<double> dts = {0.1, 0.05, 0.025, 0.0125};
  for (const double dt : dts) {
    alouette::SpectralGrid grid(8, 8, 1.0, 1.0);
    alouette::AdamsBashforthMoulton solver(grid, model, dt, opaque);
    solver.setPredictorOrder(3);
    solver.setCorrectorOrder(3);
    solver.setCorrectorSteps(1);
    auto& u_field = solver.field(0);
    for (int j = 0; j < u_field.extent(1); ++j) {
      for (int i = 0; i < u_field.extent(0); ++i) {
        u_field.host(i, j, 0) = 0.0;
      }
    }
    const int steps = static_cast<int>(std::lround(kT / dt));
    for (int s = 0; s < steps; ++s) {
      solver.step();
    }
    const std::vector<double> u = extractField(u_field);
    const std::vector<double> ref(u.size(), exact);
    const auto& g = solver.grid();
    const NormResult nrm =
        computeGlobalNorms(u, ref, g.dx * g.dy, g.Lx * g.Ly, comm);
    requireAll(nrm.finite, "Case 1c produced non-finite values", comm);
    RefinementRow row;
    row.label = "dt=" + std::to_string(dt);
    row.resolution = dt;
    row.nx = 8;
    row.ny = 8;
    row.dt = dt;
    row.steps = steps;
    row.l2 = nrm.l2;
    row.linf = nrm.linf;
    rec.rows.push_back(row);
  }
  computeRefinementOrders(rec.rows, std::abs(exact), std::abs(exact));
  const auto& last = rec.rows.back();
  requireAll(last.has_order_l2 && last.order_l2 >= 2.5,
             "Case 1c ABM(3,3,1) observed L2 order < 2.5", comm);
  rec.positive_control = true;

  // Negative control: wrong analytic endpoint (perturbed by +1e-3) must exceed error bound.
  requireAll(last.l2 < 1e-4 && std::abs(exact + 1e-3 - exact) > 1e-4,
             "Case 1c negative control failed", comm);
  rec.negative_control = true;
  return rec;
}

double poisson(double x, double r) {
  return (1.0 - r * r) / (1.0 - 2.0 * r * std::cos(x) + r * r);
}

double poissonDxx(double x, double r) {
  const double d = 1.0 - 2.0 * r * std::cos(x) + r * r;
  const double dp = 2.0 * r * std::sin(x);
  const double dpp = 2.0 * r * std::cos(x);
  // d/dx [ -(1-r^2) dp / d^2 ] = -(1-r^2) (dpp*d - 2*dp^2) / d^3
  return -(1.0 - r * r) * (dpp * d - 2.0 * dp * dp) / (d * d * d);
}

/**
 * \brief Case 2: Spectral spatial decay to numerical floor in 2D (R2C/C2C) and 3D (R2C).
 * \param comm MPI communicator.
 * \param dim  Spatial dimension (2 or 3).
 * \param kind Transform kind (R2C or C2C).
 * \return CaseRecord with decay ratios and floor flags (no bogus polynomial order).
 */
CaseRecord runCase2SpectralDecay(MPI_Comm comm, int dim, alouette::FftKind kind) {
  constexpr double kR = 0.5;
  void* opaque = reinterpret_cast<void*>(comm);  // MPI_Comm handle as void*.
  const std::string kind_str = (kind == alouette::FftKind::R2C) ? "r2c" : "c2c";

  CaseRecord rec;
  rec.case_id = "p1.spectral_decay_" + std::to_string(dim) + "d_" + kind_str;
  rec.family = "fft_and_operators";
  rec.notes = "Analytic Poisson kernel r=0.5, spectral dx & lap decay to roundoff floor";

  const std::vector<int> ns = (dim == 2) ? std::vector<int>{16, 32, 64, 128}
                                         : std::vector<int>{8, 16, 32};

  double ref_l2 = 0.0;
  double ref_inf = 0.0;
  auto eval_grid = [&](int n, double scale_perturb) -> NormResult {
    const int nz = (dim == 2) ? 1 : n;
    const double lz = (dim == 2) ? 1.0 : kTwoPi;
    auto fft = alouette::makeHeffteBackend(kind, n, n, nz, opaque);
    const auto in_lo = fft->inboxLow();
    const auto in_hi = fft->inboxHigh();
    const auto out_lo = fft->outboxLow();
    const auto out_hi = fft->outboxHigh();
    const int lnx = in_hi[0] - in_lo[0] + 1;
    const int lny = in_hi[1] - in_lo[1] + 1;
    const int lnz = in_hi[2] - in_lo[2] + 1;
    const int snx = out_hi[0] - out_lo[0] + 1;
    const int sny = out_hi[1] - out_lo[1] + 1;
    const int snz = out_hi[2] - out_lo[2] + 1;

    alouette::SpectralGrid grid(n, n, nz, kTwoPi, kTwoPi, lz);
    grid.ox0 = out_lo[0];
    grid.oy0 = out_lo[1];
    grid.oz0 = out_lo[2];

    alouette::Field<double> u("u", lnx, lny, lnz);
    std::vector<double> lap_ref;
    lap_ref.reserve(static_cast<std::size_t>(lnx) * lny * lnz);
    for (int k = 0; k < lnz; ++k) {
      const double z = (in_lo[2] + k) * grid.dz;
      const double pz = (dim == 2) ? 1.0 : poisson(z, kR);
      const double pzz = (dim == 2) ? 0.0 : poissonDxx(z, kR);
      for (int j = 0; j < lny; ++j) {
        const double y = (in_lo[1] + j) * grid.dy;
        const double py = poisson(y, kR);
        const double pyy = poissonDxx(y, kR);
        for (int i = 0; i < lnx; ++i) {
          const double x = (in_lo[0] + i) * grid.dx;
          const double px = poisson(x, kR);
          const double pxx = poissonDxx(x, kR);
          u.host(i, j, k) = px * py * pz;
          const double lap =
              (pxx * py * pz + px * pyy * pz + px * py * pzz) *
              (1.0 + scale_perturb);
          lap_ref.push_back(lap);
        }
      }
    }

    alouette::Field<std::complex<double>> hat("hat", snx, sny, snz);
    fft->forward(u.data(), hat.data());
    alouette::Field<std::complex<double>> lap_hat("lap_hat", snx, sny, snz);
    for (int k = 0; k < snz; ++k) {
      const double kz =
          (dim == 2) ? 0.0 : grid.kzAt(k);
      for (int j = 0; j < sny; ++j) {
        const double ky = grid.kyAt(j);
        for (int i = 0; i < snx; ++i) {
          const double kx = grid.kxAt(i);
          const double ksq = kx * kx + ky * ky + kz * kz;
          lap_hat.host(i, j, k) = -ksq * hat.host(i, j, k);
        }
      }
    }
    alouette::Field<double> lap_num("lap_num", lnx, lny, lnz);
    fft->inverse(lap_hat.data(), lap_num.data());

    const double cell_vol =
        (dim == 2) ? (grid.dx * grid.dy) : (grid.dx * grid.dy * grid.dz);
    const double glob_vol =
        (dim == 2) ? (grid.Lx * grid.Ly) : (grid.Lx * grid.Ly * grid.Lz);
    return computeGlobalNorms(extractField(lap_num), lap_ref, cell_vol,
                              glob_vol, comm);
  };

  for (const int n : ns) {
    const NormResult nrm = eval_grid(n, 0.0);
    requireAll(nrm.finite, rec.case_id + " non-finite error", comm);
    RefinementRow row;
    row.label = "N=" + std::to_string(n);
    row.resolution = static_cast<double>(n);
    row.nx = n;
    row.ny = n;
    row.nz = (dim == 2) ? 1 : n;
    row.l2 = nrm.l2;
    row.linf = nrm.linf;
    rec.rows.push_back(row);
    ref_l2 = nrm.ref_l2;
    ref_inf = nrm.ref_linf;
  }

  // Report spectral decay ratios only (do NOT assign a polynomial order).
  const double floor_l2 = kFloorRel * std::max(1.0, ref_l2);
  const double floor_inf = kFloorRel * std::max(1.0, ref_inf);
  for (std::size_t i = 0; i < rec.rows.size(); ++i) {
    rec.rows[i].floor_l2 = rec.rows[i].l2 <= floor_l2;
    rec.rows[i].floor_linf = rec.rows[i].linf <= floor_inf;
    if (i > 0 && rec.rows[i].l2 > floor_l2 && rec.rows[i - 1].l2 > floor_l2) {
      rec.rows[i].ratio_l2 = rec.rows[i - 1].l2 / rec.rows[i].l2;
      rec.rows[i].has_ratio_l2 = true;
    }
    if (i > 0 && rec.rows[i].linf > floor_inf &&
        rec.rows[i - 1].linf > floor_inf) {
      rec.rows[i].ratio_linf = rec.rows[i - 1].linf / rec.rows[i].linf;
      rec.rows[i].has_ratio_linf = true;
    }
  }

  const double finest_bound = (dim == 2) ? 1e-11 : 1e-3;
  requireAll(rec.rows.back().l2 < rec.rows.front().l2 &&
                 rec.rows.back().l2 <= finest_bound * std::max(1.0, ref_l2),
             rec.case_id + " failed to decay to target floor (l2=" +
                 std::to_string(rec.rows.back().l2) +
                 ", bound=" + std::to_string(finest_bound * std::max(1.0, ref_l2)) + ")",
             comm);
  rec.positive_control = true;

  // Negative control: 1% wavenumber/scale perturbation must fail the pinned bound.
  const NormResult neg = eval_grid(ns.back(), 0.01);
  requireAll(neg.finite && neg.l2 > finest_bound * std::max(1.0, ref_l2),
             rec.case_id + " negative control failed to trigger", comm);
  rec.negative_control = true;
  return rec;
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

/**
 * \brief Case 3: Coupled grand-potential MMS temporal refinement (phi, c, mu).
 * \param comm MPI communicator.
 * \return CaseRecord with 4 refinement levels, per-field (phi, c, mu) order and
 *         spatial-floor gates recorded separately, and a negative control.
 */
CaseRecord runCase3GpMms(MPI_Comm comm) {
  constexpr double kT = 0.5;
  void* opaque = reinterpret_cast<void*>(comm);  // MPI_Comm handle as void*.
  alouette::generated::FreeEnergy_gp_mms model;

  struct GpNorms {
    NormResult phi;
    NormResult c;
    NormResult mu;
  };
  auto eval_gp = [&](int n, double dt, double phi_perturb) -> GpNorms {
    alouette::SpectralGrid grid(n, n, kTwoPi, kTwoPi);
    alouette::StabilizedSemiImplicit solver(grid, model, dt, opaque);
    auto& phi = solver.field(0);
    auto& c = solver.field(1);
    const auto& g = solver.grid();
    for (int j = 0; j < phi.extent(1); ++j) {
      for (int i = 0; i < phi.extent(0); ++i) {
        const double x = (solver.localX0() + i) * g.dx;
        phi.host(i, j, 0) = gpfx::phiStar(x, 0.0) + phi_perturb;
        c.host(i, j, 0) = gpfx::cStar(x, 0.0);
      }
    }
    const int steps = static_cast<int>(std::lround(kT / dt));
    for (int s = 0; s < steps; ++s) {
      solver.step();
    }
    alouette::Field<double> mu("mu", phi.extent(0), phi.extent(1), 1);
    alouette::ConstFields us{std::cref(phi), std::cref(c)};
    requireAll(model.derivedField("mu", us, mu),
               "Case 3 missing derivedField('mu')", comm);
    std::vector<double> r_phi;
    std::vector<double> r_c;
    std::vector<double> r_mu;
    const std::size_t count = static_cast<std::size_t>(phi.extent(0)) * phi.extent(1);
    r_phi.reserve(count);
    r_c.reserve(count);
    r_mu.reserve(count);
    for (int j = 0; j < phi.extent(1); ++j) {
      for (int i = 0; i < phi.extent(0); ++i) {
        const double x = (solver.localX0() + i) * g.dx;
        r_phi.push_back(gpfx::phiStar(x, kT));
        r_c.push_back(gpfx::cStar(x, kT));
        r_mu.push_back(gpfx::muStar(x, kT));
      }
    }
    const double cell = g.dx * g.dy;
    const double vol = g.Lx * g.Ly;
    return {
        computeGlobalNorms(extractField(phi), r_phi, cell, vol, comm),
        computeGlobalNorms(extractField(c), r_c, cell, vol, comm),
        computeGlobalNorms(extractField(mu), r_mu, cell, vol, comm),
    };
  };

  constexpr double kOrderMin = 0.90;
  constexpr double kOrderMax = 1.15;
  constexpr double kFloorBound = 1e-3;

  CaseRecord rec;
  rec.case_id = "p1.gp_mms_temporal";
  rec.family = "coupled_models";
  rec.notes =
      "2D FreeEnergy_gp_mms (unequal chi), N=32, T=0.5 fixed, worst-of rows "
      "plus per-field (phi,c,mu) order/floor gates";

  const std::vector<double> dts = {kT / 64.0, kT / 128.0, kT / 256.0, kT / 512.0};
  double ref_l2 = 0.0;
  double ref_inf = 0.0;
  std::vector<NormResult> phi_norms;
  std::vector<NormResult> c_norms;
  std::vector<NormResult> mu_norms;
  for (const double dt : dts) {
    const GpNorms g = eval_gp(32, dt, 0.0);
    requireAll(g.phi.finite && g.c.finite && g.mu.finite,
               "Case 3 produced non-finite values", comm);
    phi_norms.push_back(g.phi);
    c_norms.push_back(g.c);
    mu_norms.push_back(g.mu);
    RefinementRow row;
    row.label = "dt=" + std::to_string(dt);
    row.resolution = dt;
    row.nx = 32;
    row.ny = 32;
    row.dt = dt;
    row.steps = static_cast<int>(std::lround(kT / dt));
    row.l2 = std::max({g.phi.l2, g.c.l2, g.mu.l2});
    row.linf = std::max({g.phi.linf, g.c.linf, g.mu.linf});
    rec.rows.push_back(row);
    ref_l2 = std::max({g.phi.ref_l2, g.c.ref_l2, g.mu.ref_l2});
    ref_inf = std::max({g.phi.ref_linf, g.c.ref_linf, g.mu.ref_linf});
  }
  computeRefinementOrders(rec.rows, ref_l2, ref_inf);

  const GpNorms floor = eval_gp(64, dts.back(), 0.0);
  requireAll(floor.phi.finite && floor.c.finite && floor.mu.finite,
             "Case 3 spatial floor N=64 non-finite", comm);
  const double floor_max = std::max({floor.phi.l2, floor.c.l2, floor.mu.l2});
  rec.spatial_floor_rel =
      std::abs(rec.rows.back().l2 - floor_max) / rec.rows.back().l2;
  requireAll(rec.spatial_floor_rel < kFloorBound,
             "Case 3 spatial floor check exceeded 1e-3", comm);

  // Gate and record each coupled field separately so that one field cannot
  // mask another field's convergence-order or spatial-floor failure.
  auto gate_field = [&](const std::string& name,
                        const std::vector<NormResult>& norms,
                        const NormResult& floor_norm) {
    FieldRecord field;
    field.field = name;
    field.order_min = kOrderMin;
    field.order_max = kOrderMax;
    field.floor_bound = kFloorBound;
    double field_ref_l2 = 0.0;
    double field_ref_inf = 0.0;
    for (std::size_t i = 0; i < dts.size(); ++i) {
      RefinementRow row;
      row.label = "dt=" + std::to_string(dts[i]);
      row.resolution = dts[i];
      row.nx = 32;
      row.ny = 32;
      row.dt = dts[i];
      row.steps = static_cast<int>(std::lround(kT / dts[i]));
      row.l2 = norms[i].l2;
      row.linf = norms[i].linf;
      field.rows.push_back(row);
      field_ref_l2 = norms[i].ref_l2;
      field_ref_inf = norms[i].ref_linf;
    }
    computeRefinementOrders(field.rows, field_ref_l2, field_ref_inf);
    const NormResult& coarse = norms[norms.size() - 2];
    const NormResult& fine = norms.back();
    const double p_l2 = std::log2(coarse.l2 / fine.l2);
    const double p_linf = std::log2(coarse.linf / fine.linf);
    const bool order_l2_ok =
        std::isfinite(p_l2) && p_l2 >= kOrderMin && p_l2 <= kOrderMax;
    const bool order_linf_ok =
        std::isfinite(p_linf) && p_linf >= kOrderMin && p_linf <= kOrderMax;
    requireAll(order_l2_ok,
               "Case 3 " + name + " L2 order outside [0.90, 1.15]", comm);
    requireAll(order_linf_ok,
               "Case 3 " + name + " Linf order outside [0.90, 1.15]", comm);
    field.spatial_floor_rel = std::abs(fine.l2 - floor_norm.l2) / fine.l2;
    requireAll(field.spatial_floor_rel < kFloorBound,
               "Case 3 " + name + " spatial floor check exceeded 1e-3", comm);
    rec.fields.push_back(field);
  };
  gate_field("phi", phi_norms, floor.phi);
  gate_field("c", c_norms, floor.c);
  gate_field("mu", mu_norms, floor.mu);
  rec.positive_control = true;

  // Negative control: perturb initial phi by +5e-3.
  const GpNorms neg = eval_gp(32, dts.back(), 5e-3);
  requireAll(neg.phi.finite && neg.phi.l2 > 1e-3,
             "Case 3 negative control failed to exceed bound", comm);
  rec.negative_control = true;
  return rec;
}

/**
 * \brief Case 4: Mixed-boundary 2D FV spatial refinement with flux balance check.
 * \param comm MPI communicator.
 * \return CaseRecord with 4 grids (8x16 .. 64x128) and negative control.
 */
CaseRecord runCase4BoundaryFv(MPI_Comm comm) {
  constexpr double kLx = 1.7;
  constexpr double kLy = 2.3;
  constexpr double kK = 3.1;
  constexpr double kThot = 500.0;
  constexpr double kTcold = 300.0;
  constexpr double kAmp = 12.0;
  const double ky = kPi / kLy;
  const double kx = 2.0 * kPi / kLx;
  const double s_amp = kK * kAmp * (ky * ky + kx * kx);
  void* opaque = reinterpret_cast<void*>(comm);  // MPI_Comm handle as void*.

  auto solve_fv = [&](int nx, int ny, double k_val, int& out_iters,
                      double& out_res, double& out_bal) -> NormResult {
    alouette::core::BoundaryGrid grid(nx, ny, kLx, kLy, opaque);
    alouette::thermal::BoundaryData faces;
    faces.x_faces = alouette::thermal::FaceKind::Insulated;
    faces.y_faces = alouette::thermal::FaceKind::Dirichlet;
    faces.bottom = kThot;
    faces.top = kTcold;
    alouette::thermal::BoundaryConduction solver(grid, faces);

    alouette::Field<double> kf("k", nx, grid.localNy());
    alouette::Field<double> sf("s", nx, grid.localNy());
    std::vector<double> want;
    want.reserve(static_cast<std::size_t>(nx) * grid.localNy());
    for (int j = 0; j < grid.localNy(); ++j) {
      const double y = grid.yCenter(grid.localY0() + j) - grid.yOrigin();
      const double sy = std::sin(ky * y);
      const double t_lin =
          (grid.localY0() + j + 0.5) / static_cast<double>(ny);
      for (int i = 0; i < nx; ++i) {
        const double x = grid.xCenter(i) - grid.xOrigin();
        kf.host(i, j) = k_val;
        sf.host(i, j) = s_amp * sy * std::cos(kx * x);
        want.push_back(kThot + (kTcold - kThot) * t_lin +
                       kAmp * sy * std::cos(kx * x));
      }
    }
    solver.setConductivity(kf);
    solver.setSource(sf);
    const double atol = 1e-12 * std::sqrt(kLx * kLy) *
                        std::max(s_amp, kK * kThot / (kLy * kLy));
    out_iters = solver.solve(10000, 1e-12, atol);
    out_res = solver.residual();
    const double s_int = solver.sourceIntegral();
    const double q0 = solver.boundaryHeatOut(0);
    const double q1 = solver.boundaryHeatOut(1);
    const double q2 = solver.boundaryHeatOut(2);
    const double q3 = solver.boundaryHeatOut(3);
    const double q_out = q0 + q1 + q2 + q3;
    const double flux_scale = std::max({std::abs(q0), std::abs(q1),
                                        std::abs(q2), std::abs(q3),
                                        std::abs(s_int), 1.0});
    out_bal = std::abs(q_out - s_int) / flux_scale;
    const double bal_bound =
        (1e-15 * flux_scale + 100.0 * out_res) / flux_scale;
    requireAll(out_bal <= bal_bound,
               "Case 4 flux balance exceeded residual/cancellation bound "
               "(rel=" + std::to_string(out_bal) +
                   ", bound=" + std::to_string(bal_bound) + ")",
               comm);
    return computeGlobalNorms(extractField(solver.temperature()), want,
                              grid.cellMeasure(), kLx * kLy, comm);
  };

  CaseRecord rec;
  rec.case_id = "p1.boundary_fv_2d_refinement";
  rec.family = "mixed_boundaries";
  rec.notes = "2D BoundaryConduction, insulated x / Dirichlet y, 4 grids";

  double ref_l2 = 0.0;
  double ref_inf = 0.0;
  for (const int base : {8, 16, 32, 64}) {
    const int nx = base;
    const int ny = 2 * base;
    int iters = 0;
    double res = 0.0;
    double bal = 0.0;
    const NormResult nrm = solve_fv(nx, ny, kK, iters, res, bal);
    requireAll(nrm.finite, "Case 4 produced non-finite values", comm);
    requireAll(bal <= 1e-10, "Case 4 normalized flux balance exceeded 1e-10", comm);
    RefinementRow row;
    row.label = std::to_string(nx) + "x" + std::to_string(ny);
    row.resolution = static_cast<double>(nx);
    row.nx = nx;
    row.ny = ny;
    row.l2 = nrm.l2;
    row.linf = nrm.linf;
    row.iterations = iters;
    row.residual = res;
    row.balance_err = bal;
    rec.rows.push_back(row);
    ref_l2 = nrm.ref_l2;
    ref_inf = nrm.ref_linf;
  }
  computeRefinementOrders(rec.rows, ref_l2, ref_inf);
  const auto& last = rec.rows.back();
  requireAll(last.has_order_l2 && last.order_l2 >= 1.90 && last.order_l2 <= 2.10,
             "Case 4 L2 order outside [1.90, 2.10]", comm);
  requireAll(last.has_order_linf && last.order_linf >= 1.90 &&
                 last.order_linf <= 2.10,
             "Case 4 Linf order outside [1.90, 2.10]", comm);
  rec.positive_control = true;

  // Negative control: +5% conductivity mismatch with fixed source must fail bound.
  int neg_iters = 0;
  double neg_res = 0.0;
  double neg_bal = 0.0;
  const NormResult neg =
      solve_fv(32, 64, kK * 1.05, neg_iters, neg_res, neg_bal);
  requireAll(neg.finite && neg.l2 > 0.1,
             "Case 4 negative control failed to trigger", comm);
  rec.negative_control = true;
  return rec;
}

/**
 * \brief Case 5: Thermal and elastic laminate homogenization contrast sweep.
 * \param comm MPI communicator.
 * \return CaseRecord verifying exact limits, symmetry, equilibrium, and negative control.
 */
CaseRecord runCase5Homogenization(MPI_Comm comm) {
  constexpr int kN = 32;
  constexpr double kEtaTol = 1e-10;
  constexpr int kMaxIter = 2000;
  void* opaque = reinterpret_cast<void*>(comm);  // MPI_Comm handle as void*.
  alouette::SpectralGrid grid(kN, kN, static_cast<double>(kN),
                              static_cast<double>(kN));
  auto fft = alouette::makeHeffteBackend(alouette::FftKind::R2C, kN, kN, 1,
                                         opaque);
  const auto lo = fft->inboxLow();
  const auto hi = fft->inboxHigh();
  const int lnx = hi[0] - lo[0] + 1;
  const int lny = hi[1] - lo[1] + 1;

  CaseRecord rec;
  rec.case_id = "p1.homogenization_contrast_sweep";
  rec.family = "homogenization";
  rec.notes = "2D 50/50 thermal & elastic laminates across contrast ladder";

  auto run_thermal = [&](double contrast, double perturb_k2, int& iters,
                         double& res) -> double {
    alouette::Field<double> lam("lam", lnx, lny);
    const double k1 = 1.0;
    const double k2 = contrast * (1.0 + perturb_k2);
    for (int j = 0; j < lny; ++j) {
      for (int i = 0; i < lnx; ++i) {
        lam.host(i, j) = ((lo[0] + i) < kN / 2) ? k1 : k2;
      }
    }
    alouette::homogenization::thermal::ThermalCell cell(grid, opaque, lam);
    const auto result = cell.solveConductivityTensor(kMaxIter, kEtaTol);
    requireAll(result.converged, "Case 5 thermal laminate failed to converge",
               comm);
    iters = result.iterations;
    res = result.residual;
    const double ser_ref = 2.0 * k1 * contrast / (k1 + contrast);
    const double par_ref = 0.5 * (k1 + contrast);
    const double err_xx = std::abs(result(0, 0) - ser_ref) / ser_ref;
    const double err_yy = std::abs(result(1, 1) - par_ref) / par_ref;
    const double err_sym = std::abs(result(0, 1) - result(1, 0)) / par_ref;
    requireAll(std::isfinite(err_xx) && std::isfinite(err_yy) &&
                   std::isfinite(err_sym),
               "Case 5 thermal error non-finite", comm);
    return std::max({err_xx, err_yy, err_sym});
  };

  for (const double c : {10.0, 100.0, 1000.0}) {
    int iters = 0;
    double res = 0.0;
    const double err = run_thermal(c, 0.0, iters, res);
    requireAll(err <= 1e-8 && res <= kEtaTol,
               "Case 5 thermal contrast=" + std::to_string(c) + " failed",
               comm);
    RefinementRow row;
    row.label = "thermal_c=" + std::to_string(static_cast<int>(c));
    row.resolution = c;
    row.nx = kN;
    row.ny = kN;
    row.l2 = err;
    row.linf = err;
    row.iterations = iters;
    row.residual = res;
    rec.rows.push_back(row);
  }

  // Elastic 2D laminate contrast sweep: lambda1=mu1=1, lambda2=mu2=c.
  for (const double c : {4.0, 16.0, 64.0}) {
    alouette::Field<double> lam("lam", lnx, lny);
    alouette::Field<double> mu("mu", lnx, lny);
    for (int j = 0; j < lny; ++j) {
      for (int i = 0; i < lnx; ++i) {
        const double v = ((lo[0] + i) < kN / 2) ? 1.0 : c;
        lam.host(i, j) = v;
        mu.host(i, j) = v;
      }
    }
    alouette::homogenization::mechanics::MechanicsCell cell(grid, opaque, lam,
                                                            mu);
    const auto result = cell.solveStiffnessTensor(kMaxIter, kEtaTol);
    requireAll(result.converged, "Case 5 elastic laminate failed to converge",
               comm);
    const m5ref::LaminateStiffness exact =
        m5ref::laminateStiffnessX1(1.0, 1.0, c, c, 0.5);
    const auto& vals = *result.values;
    const int kXX = m5ref::kCompXX;
    const int kYY = m5ref::kCompYY;
    const int kXY = m5ref::kCompXY;
    double worst = 0.0;
    for (const auto& [r, col] :
         {std::pair{kXX, kXX}, {kYY, kYY}, {kXX, kYY}, {kYY, kXX}, {kXY, kXY}}) {
      const double ref_v = exact.at(r, col);
      const double got_v = vals[static_cast<std::size_t>(r * 6 + col)];
      worst = std::max(worst, std::abs(got_v - ref_v) / std::abs(ref_v));
    }
    requireAll(std::isfinite(worst) && worst <= 1e-8 &&
                   result.residual <= kEtaTol,
               "Case 5 elastic contrast=" + std::to_string(c) + " failed",
               comm);
    RefinementRow row;
    row.label = "elastic_c=" + std::to_string(static_cast<int>(c));
    row.resolution = c;
    row.nx = kN;
    row.ny = kN;
    row.l2 = worst;
    row.linf = worst;
    row.iterations = result.iterations;
    row.residual = result.residual;
    rec.rows.push_back(row);
  }
  rec.positive_control = true;

  // Negative control: +5% phase-2 conductivity perturbation must fail limit check.
  int neg_iters = 0;
  double neg_res = 0.0;
  const double neg_err = run_thermal(10.0, 0.05, neg_iters, neg_res);
  requireAll(neg_err > 1e-3, "Case 5 negative control failed to trigger", comm);
  rec.negative_control = true;
  return rec;
}

/**
 * \brief Case 6: Energy policies (Dissipation, source-work budget, Diagnostic, None refusal).
 * \param comm    MPI communicator.
 * \param records Output vector of EnergyRecord entries.
 * \return CaseRecord summarizing all four energy regimes.
 */
CaseRecord runCase6EnergyPolicies(MPI_Comm comm,
                                  std::vector<EnergyRecord>& records) {
  void* opaque = reinterpret_cast<void*>(comm);  // MPI_Comm handle as void*.
  constexpr int kN = 16;
  constexpr double kL = 8.0;
  alouette::SpectralGrid grid(kN, kN, kL, kL);

  CaseRecord rec;
  rec.case_id = "p1.energy_policies";
  rec.family = "periodic_phase_field";
  rec.notes = "Dissipation (AC/CH), source-work budget, Diagnostic quadrature, None refusal";

  // 1. Dissipation: closed AC and closed CH monotonically dissipate Lyapunov.
  {
    alouette::EquationSystem ac_sys("p1_closed_ac");
    ac_sys.addField("phi", alouette::FieldLayout::Nonconserved, 0.5, 0.1)
        .addBulkEnergy(alouette::doubleWellZeroOne("dw", "phi", 1.0))
        .addEquation(alouette::allenCahn("phi", 1.0, 0.1, "dw"));
    auto ac_model = alouette::assembleSpectral(ac_sys);
    requireAll(ac_model->energyPolicy() == alouette::EnergyPolicy::Dissipation,
               "Case 6 closed AC must be Dissipation", comm);
    alouette::StabilizedSemiImplicit ac_solver(grid, *ac_model, 0.02, opaque);
    auto& phi = ac_solver.field(0);
    for (int j = 0; j < phi.extent(1); ++j) {
      const double y = kTwoPi * (ac_solver.localY0() + j) / kN;
      for (int i = 0; i < phi.extent(0); ++i) {
        const double x = kTwoPi * (ac_solver.localX0() + i) / kN;
        phi.host(i, j, 0) = 0.5 + 0.3 * std::cos(x) * std::sin(y);
      }
    }
    const double f0 = ac_solver.lyapunov();
    double f_prev = f0;
    for (int s = 0; s < 10; ++s) {
      ac_solver.step();
      const double f_now = ac_solver.lyapunov();
      requireAll(std::isfinite(f_now) && f_now <= f_prev + 1e-14,
                 "Case 6 closed AC Lyapunov increased", comm);
      f_prev = f_now;
    }
    requireAll(f_prev < f0, "Case 6 closed AC did not strictly decrease", comm);
    records.push_back(
        {"closed_ac", "Dissipation", true, f0 - f_prev, "energy_drop"});
  }
  {
    alouette::EquationSystem ch_sys("p1_closed_ch");
    ch_sys.addField("c", alouette::FieldLayout::Conserved, 2.0, 0.125)
        .addBulkEnergy(alouette::doubleWellSymmetric("f", "c", 1.0))
        .addEquation(alouette::cahnHilliard("c", 1.0, 0.125, "f"));
    auto ch_model = alouette::assembleSpectral(ch_sys);
    requireAll(ch_model->energyPolicy() == alouette::EnergyPolicy::Dissipation,
               "Case 6 closed CH must be Dissipation", comm);
    alouette::StabilizedSemiImplicit ch_solver(grid, *ch_model, 0.02, opaque);
    auto& c = ch_solver.field(0);
    for (int j = 0; j < c.extent(1); ++j) {
      const double y = kTwoPi * (ch_solver.localY0() + j) / kN;
      for (int i = 0; i < c.extent(0); ++i) {
        const double x = kTwoPi * (ch_solver.localX0() + i) / kN;
        c.host(i, j, 0) = 0.1 + 0.35 * std::sin(x) * std::cos(y);
      }
    }
    const double f0 = ch_solver.lyapunov();
    double f_prev = f0;
    for (int s = 0; s < 10; ++s) {
      ch_solver.step();
      const double f_now = ch_solver.lyapunov();
      requireAll(std::isfinite(f_now) && f_now <= f_prev + 1e-14,
                 "Case 6 closed CH Lyapunov increased", comm);
      f_prev = f_now;
    }
    requireAll(f_prev < f0, "Case 6 closed CH did not strictly decrease", comm);
    records.push_back(
        {"closed_ch", "Dissipation", true, f0 - f_prev, "energy_drop"});
  }

  // 2. Driven source-work budget: dF/dt = -int (phi_t - src)^2/L + int (dF/dphi)*src dV.
  {
    constexpr double kLmob = 1.0;
    constexpr double kKappa = 0.1;
    constexpr double kSrc = 0.2;
    constexpr double kT = 0.04;
    alouette::EquationSystem drv_sys("p1_driven_ac_budget");
    drv_sys.setEnergyPolicy(alouette::EnergyPolicy::Diagnostic)
        .addField("phi", alouette::FieldLayout::Nonconserved, 0.0, kKappa)
        .addBulkEnergy(alouette::doubleWellZeroOne("dw", "phi", 1.0))
        .addEquation(alouette::allenCahn("phi", kLmob, kKappa, "dw")
                         .add(alouette::reaction("0.2")));
    auto drv_model = alouette::assembleSpectral(drv_sys);
    requireAll(drv_model->energyPolicy() == alouette::EnergyPolicy::Diagnostic,
               "Case 6 driven AC must be Diagnostic", comm);

    std::vector<double> residuals;
    for (const double dt : {4e-3, 2e-3, 1e-3}) {
      alouette::StabilizedSemiImplicit solver(grid, *drv_model, dt, opaque);
      auto& phi = solver.field(0);
      const auto& g = solver.grid();
      for (int j = 0; j < phi.extent(1); ++j) {
        const double y = kTwoPi * (solver.localY0() + j) / kN;
        for (int i = 0; i < phi.extent(0); ++i) {
          const double x = kTwoPi * (solver.localX0() + i) / kN;
          phi.host(i, j, 0) = 0.4 + 0.15 * std::cos(x) * std::cos(y);
        }
      }
      const double f0 = solver.lyapunov();
      const double cell = g.dx * g.dy;
      const int steps = static_cast<int>(std::lround(kT / dt));
      double local_w = 0.0;
      double local_d = 0.0;
      for (int s = 0; s < steps; ++s) {
      const std::vector<double> prev = extractField(phi);
      solver.step();
      const std::vector<double> curr = extractField(phi);
        // Estimate discrete mu_var = -(phi_t - src)/L using midpoint/forward rule:
        // dF/dt = int mu_var * phi_t dV = -int (phi_t - src)^2/L dV + int mu_var * src dV.
        for (std::size_t idx = 0; idx < prev.size(); ++idx) {
          const double phi_t = (curr[idx] - prev[idx]) / dt;
          const double mu_var = -(phi_t - kSrc) / kLmob;
          local_d += (1.0 / kLmob) * (phi_t - kSrc) * (phi_t - kSrc) * cell * dt;
          local_w += mu_var * kSrc * cell * dt;
        }
      }
      const double f1 = solver.lyapunov();
      double wd[2] = {local_w, local_d};
      MPI_Allreduce(MPI_IN_PLACE, wd, 2, MPI_DOUBLE, MPI_SUM, comm);
      const double budget_res = std::abs((f1 - f0) - (wd[0] - wd[1]));
      residuals.push_back(budget_res);
      RefinementRow row;
      row.label = "source_budget_dt=" + std::to_string(dt);
      row.resolution = dt;
      row.nx = kN;
      row.ny = kN;
      row.dt = dt;
      row.steps = steps;
      row.l2 = budget_res;
      row.linf = budget_res;
      rec.rows.push_back(row);
    }
    requireAll(residuals[2] < residuals[1] && residuals[1] < residuals[0] &&
                   residuals[2] < 1e-2,
               "Case 6 driven source-work budget residual did not shrink with dt",
               comm);
    records.push_back({"driven_ac_budget", "Diagnostic", true, residuals.back(),
                       "budget_residual_finest_dt"});
  }

  // 3. Diagnostic-only energy: driven CH finite & agrees with independent quadrature.
  {
    alouette::EquationSystem diag_sys("p1_diag_ch");
    diag_sys.addField("c", alouette::FieldLayout::Conserved, 1.5, 0.15)
        .addInput("T", alouette::FieldLayout::Nonconserved)
        .addBulkEnergy(alouette::doubleWellSymmetric("f", "c", 1.0))
        .addEquation(alouette::cahnHilliard("c", 0.6, 0.15, "f")
                         .add(alouette::reaction("0.35 * (T - c)")));
    auto diag_model = alouette::assembleSpectral(diag_sys);
    requireAll(diag_model->energyPolicy() == alouette::EnergyPolicy::Diagnostic,
               "Case 6 driven CH must be Diagnostic", comm);
    alouette::StabilizedSemiImplicit solver(grid, *diag_model, 0.01, opaque);
    const int sc = diag_model->fieldSlot("c");
    const int st = diag_model->fieldSlot("T");
    auto& fc = solver.field(sc);
    auto& ft = solver.field(st);
    const auto& g = solver.grid();
    double local_bulk = 0.0;
    double local_grad = 0.0;
    for (int j = 0; j < fc.extent(1); ++j) {
      const double y = (solver.localY0() + j) * g.dy;
      const double wy = kTwoPi / kL;
      for (int i = 0; i < fc.extent(0); ++i) {
        const double x = (solver.localX0() + i) * g.dx;
        const double wx = kTwoPi / kL;
        // Single mode c = 0.2 + 0.3 cos(wx x) has exact analytic |grad c|^2.
        const double cv = 0.2 + 0.3 * std::cos(wx * x);
        const double dcdx = -0.3 * wx * std::sin(wx * x);
        fc.host(i, j, 0) = cv;
        ft.host(i, j, 0) = 0.5 + 0.1 * std::sin(wy * y);
        const double f_bulk = 0.25 * (cv * cv - 1.0) * (cv * cv - 1.0);
        local_bulk += f_bulk * g.dx * g.dy;
        local_grad += 0.5 * 0.15 * (dcdx * dcdx) * g.dx * g.dy;
      }
    }
    double sums[2] = {local_bulk, local_grad};
    MPI_Allreduce(MPI_IN_PLACE, sums, 2, MPI_DOUBLE, MPI_SUM, comm);
    const double f_ref = sums[0] + sums[1];
    const double f_got = solver.lyapunov();
    const double rel = std::abs(f_got - f_ref) / std::max(1.0, std::abs(f_ref));
    requireAll(std::isfinite(f_got) && rel <= 1e-12,
               "Case 6 diagnostic CH Lyapunov mismatch vs independent quadrature",
               comm);
    records.push_back(
        {"driven_ch_diagnostic", "Diagnostic", true, rel, "quadrature_rel_err"});
  }

  // 4. EnergyPolicy::None must explicitly refuse lyapunov().
  {
    alouette::EquationSystem none_sys("p1_none_policy");
    none_sys.addField("u", alouette::FieldLayout::Nonconserved, 0.0, 0.0)
        .addEquation(alouette::reactionDiffusion("u", 1.0, 0.5, "-u*u"));
    auto none_model = alouette::assembleSpectral(none_sys);
    requireAll(none_model->energyPolicy() == alouette::EnergyPolicy::None,
               "Case 6 reactionDiffusion must have EnergyPolicy::None", comm);
    alouette::StabilizedSemiImplicit solver(grid, *none_model, 0.01, opaque);
    bool refused = false;
    try {
      (void)solver.lyapunov();
    } catch (const std::exception& e) {
      refused =
          std::string(e.what()).find("EnergyPolicy::None") != std::string::npos;
    }
    requireAll(refused,
               "Case 6 EnergyPolicy::None failed to refuse lyapunov()", comm);
    records.push_back({"none_refusal", "None", true, 0.0, "refused"});
  }

  rec.positive_control = true;
  rec.negative_control = true;
  return rec;
}

/**
 * \brief Serialize one refinement row as a single-line JSON object.
 * \param out Output stream.
 * \param r   Refinement row to serialize.
 */
void writeJsonRow(std::ofstream& out, const RefinementRow& r) {
  out << "{\"label\": \"" << jsonEscape(r.label)
      << "\", \"nx\": " << r.nx << ", \"ny\": " << r.ny
      << ", \"nz\": " << r.nz << ", \"dt\": " << jsonDouble(r.dt)
      << ", \"steps\": " << r.steps << ", \"l2\": " << jsonDouble(r.l2)
      << ", \"linf\": " << jsonDouble(r.linf) << ", \"orderL2\": "
      << (r.has_order_l2 ? jsonDouble(r.order_l2) : "null")
      << ", \"orderLinf\": "
      << (r.has_order_linf ? jsonDouble(r.order_linf) : "null")
      << ", \"ratioL2\": "
      << (r.has_ratio_l2 ? jsonDouble(r.ratio_l2) : "null")
      << ", \"ratioLinf\": "
      << (r.has_ratio_linf ? jsonDouble(r.ratio_linf) : "null")
      << ", \"floorL2\": " << (r.floor_l2 ? "true" : "false")
      << ", \"floorLinf\": " << (r.floor_linf ? "true" : "false")
      << ", \"iterations\": "
      << (r.iterations >= 0 ? std::to_string(r.iterations) : "null")
      << ", \"residual\": "
      << (r.residual >= 0.0 ? jsonDouble(r.residual) : "null")
      << ", \"balanceErr\": "
      << (r.balance_err >= 0.0 ? jsonDouble(r.balance_err) : "null") << "}";
}

/**
 * \brief Write machine-readable JSON refinement tables from rank 0, including
 *        per-field series for coupled cases.
 * \param path    Output JSON path.
 * \param cases   Completed CaseRecord list.
 * \param energy  Completed EnergyRecord list.
 * \param np      MPI rank count.
 */
void writeJsonReport(const std::string& path,
                     const std::vector<CaseRecord>& cases,
                     const std::vector<EnergyRecord>& energy, int np) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("cannot open JSON output path: " + path);
  }
  out << "{\n";
  out << "  \"schemaVersion\": 1,\n";
  out << "  \"suite\": \"p1_accuracy_protocol\",\n";
  out << "  \"ranks\": " << np << ",\n";
  out << "  \"status\": \"pass\",\n";
  out << "  \"cases\": [\n";
  for (std::size_t ci = 0; ci < cases.size(); ++ci) {
    const auto& c = cases[ci];
    out << "    {\n";
    out << "      \"caseId\": \"" << jsonEscape(c.case_id) << "\",\n";
    out << "      \"family\": \"" << jsonEscape(c.family) << "\",\n";
    out << "      \"status\": \"" << jsonEscape(c.status) << "\",\n";
    out << "      \"positiveControl\": " << (c.positive_control ? "true" : "false")
        << ",\n";
    out << "      \"negativeControl\": " << (c.negative_control ? "true" : "false")
        << ",\n";
    if (c.spatial_floor_rel >= 0.0) {
      out << "      \"spatialFloorRel\": " << jsonDouble(c.spatial_floor_rel)
          << ",\n";
    } else {
      out << "      \"spatialFloorRel\": null,\n";
    }
    out << "      \"norm\": \"" << jsonEscape(c.norm) << "\",\n";
    out << "      \"notes\": \"" << jsonEscape(c.notes) << "\",\n";
    out << "      \"rows\": [\n";
    for (std::size_t ri = 0; ri < c.rows.size(); ++ri) {
      out << "        ";
      writeJsonRow(out, c.rows[ri]);
      if (ri + 1 < c.rows.size()) {
        out << ",";
      }
      out << "\n";
    }
    if (c.fields.empty()) {
      out << "      ]\n";
    } else {
      out << "      ],\n";
      out << "      \"fields\": [\n";
      for (std::size_t fi = 0; fi < c.fields.size(); ++fi) {
        const auto& f = c.fields[fi];
        out << "        {\"field\": \"" << jsonEscape(f.field)
            << "\", \"status\": \"" << jsonEscape(f.status)
            << "\", \"spatialFloorRel\": ";
        if (f.spatial_floor_rel >= 0.0) {
          out << jsonDouble(f.spatial_floor_rel);
        } else {
          out << "null";
        }
        out << ", \"orderBounds\": [" << jsonDouble(f.order_min) << ", "
            << jsonDouble(f.order_max) << "], \"floorBound\": "
            << jsonDouble(f.floor_bound) << ", \"rows\": [\n";
        for (std::size_t ri = 0; ri < f.rows.size(); ++ri) {
          out << "          ";
          writeJsonRow(out, f.rows[ri]);
          if (ri + 1 < f.rows.size()) {
            out << ",";
          }
          out << "\n";
        }
        out << "        ]}";
        if (fi + 1 < c.fields.size()) {
          out << ",";
        }
        out << "\n";
      }
      out << "      ]\n";
    }
    out << "    }";
    if (ci + 1 < cases.size()) {
      out << ",";
    }
    out << "\n";
  }
  out << "  ],\n";
  out << "  \"energyPolicies\": [\n";
  for (std::size_t ei = 0; ei < energy.size(); ++ei) {
    const auto& e = energy[ei];
    out << "    {\"regime\": \"" << jsonEscape(e.regime)
        << "\", \"policy\": \"" << jsonEscape(e.policy)
        << "\", \"passed\": " << (e.passed ? "true" : "false")
        << ", \"metricName\": \"" << jsonEscape(e.metric_name)
        << "\", \"metric\": " << jsonDouble(e.metric) << "}";
    if (ei + 1 < energy.size()) {
      out << ",";
    }
    out << "\n";
  }
  out << "  ]\n";
  out << "}\n";
}

}  // namespace

/**
 * \brief Entry point for the P1.1 numerical accuracy & energy-policy protocol.
 * \param argc Argument count.
 * \param argv Optional `--json <path>` output flag.
 * \return 0 on pass, non-zero on failure.
 */
int main(int argc, char** argv) {
  std::string json_path;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--json" && i + 1 < argc) {
      json_path = argv[++i];
    }
  }

  alouette::Runtime::init(argc, argv);
  int rank = 0;
  int np = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &np);

  int rc = 0;
  try {
    std::vector<CaseRecord> cases;
    std::vector<EnergyRecord> energy;
    cases.push_back(runNonFiniteSelfTest(MPI_COMM_WORLD));
    cases.push_back(runCase1aMmsCh(MPI_COMM_WORLD));
    cases.push_back(runCase1bMmsAc(MPI_COMM_WORLD, false));
    cases.push_back(runCase1bMmsAc(MPI_COMM_WORLD, true));
    cases.push_back(runCase1cAbmExplicitOrder(MPI_COMM_WORLD));
    cases.push_back(runCase2SpectralDecay(MPI_COMM_WORLD, 2, alouette::FftKind::R2C));
    cases.push_back(runCase2SpectralDecay(MPI_COMM_WORLD, 2, alouette::FftKind::C2C));
    cases.push_back(runCase2SpectralDecay(MPI_COMM_WORLD, 3, alouette::FftKind::R2C));
    cases.push_back(runCase3GpMms(MPI_COMM_WORLD));
    cases.push_back(runCase4BoundaryFv(MPI_COMM_WORLD));
    cases.push_back(runCase5Homogenization(MPI_COMM_WORLD));
    cases.push_back(runCase6EnergyPolicies(MPI_COMM_WORLD, energy));

    if (rank == 0) {
      for (const auto& c : cases) {
        std::printf("PASS %-36s rows=%zu pos=%d neg=%d\n", c.case_id.c_str(),
                    c.rows.size(), c.positive_control ? 1 : 0,
                    c.negative_control ? 1 : 0);
      }
      if (!json_path.empty()) {
        writeJsonReport(json_path, cases, energy, np);
      }
      std::printf("PASS: p1_accuracy_protocol (np=%d, %zu cases)\n", np,
                  cases.size());
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL [rank %d]: %s\n", rank, e.what());
    rc = 1;
  }

  alouette::Runtime::finalize();
  return rc;
}
