// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file JointPoreOperator.cxx
 * \brief Test6 FV residual and generated four-block Jacobian with physical halos.
 * \author Tommaso Barani
 */
#include "alouette/time/JointPoreOperator.h"

#include "alouette/core/Collective.h"
#include "alouette/core/ConjugateGradient.h"
#include "alouette/core/FVOperator2D.h"
#include "../core/MpiComm.h"
#include "alouette/core/SlabHalo2D.h"
#include "alouette/fft/DistributedRealTransform.h"
#include "pore_test6_generated.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <mpi.h>
#include <span>
#include <stdexcept>
#include <string>

namespace alouette::time {
namespace {
using Vec = core::KrylovVector;
using test6_generated::Coeff;
}  // namespace

/// \cond INTERNAL
struct JointPoreOperator::Impl {
  core::BoundaryGrid g;
  const PoreMigration& model;
  BoundaryPoreStepParams p;
  core::SlabHaloExchanger2D exchanger;
  std::size_t n = 0;
  Vec entry_phi, entry_psi, entry_T, entry_Th;
  Vec C, sp, sq, inc, phi, psi, m, A, B, G, D, schur, diagonal;
  std::vector<Coeff> coeff;
  /// Temperature-only constitutive data for the accepted joint temperature.
  std::vector<test6_generated::TemperatureData> temp_data;
  bool begun = false;
  bool linearized = false;
  double bottom = 0.0, top = 0.0, ml = 0.0;
  Vec ml_vec;
  mutable JointPoreStats stats;

  // Reusable action scratch.
  mutable core::SlabHaloBuffer s_kp_buf, s_vp_buf, s_dp_buf;
  mutable core::SlabHaloBuffer s_f_buf, s_psi_buf, s_dm_buf;
  mutable Vec s_phi, s_psi, s_mob, s_fp, s_base_flux, s_inc_flux, s_res_dv;
  mutable Vec s_f, s_psi_dir, s_dm, s_fq, s_fm, s_fm_inc;
  mutable Vec s_pb, s_px, s_pinv;
  mutable core::PcgWorkspace schur_pcg_ws;
  mutable std::vector<Coeff> s_coeff;

  // Frozen per-step / per-linearization fields and halos.
  Vec frozen_psin, frozen_dv;
  mutable core::SlabHaloBuffer cached_psin_buf, cached_dv_buf;
  mutable bool cached_psin_valid = false;
  mutable bool cached_dv_valid = false;

  mutable core::SlabHaloBuffer cached_m_buf;
  mutable bool cached_m_valid = false;
  mutable core::SlabHaloBuffer cached_ml_buf;
  mutable Vec face_x_ml, face_y_ml;
  mutable Vec face_x_m, face_y_m;
  mutable bool face_m_valid = false;

  // Persistent spectral Schur preconditioner (built once if selected).
  std::unique_ptr<fft::DistributedRealTransform> schur_transform;
  double schur_mass_ref = 0.0, schur_scale_ref = 0.0;

  Impl(const core::BoundaryGrid& grid, const PoreMigration& model_,
       const BoundaryPoreStepParams& params)
      : g(grid),
        model(model_),
        p(params),
        exchanger(grid),
        n(static_cast<std::size_t>(grid.nx()) * static_cast<std::size_t>(grid.local_ny())),
        entry_phi(n),
        entry_psi(n),
        entry_T(n),
        entry_Th(n),
        C(n),
        sp(n, p.dt),
        sq(n),
        inc(2 * n, 0.0),
        phi(n),
        psi(n),
        m(n),
        A(n),
        B(n),
        G(n),
        D(n),
        schur(n),
        diagonal(n),
        coeff(n),
        temp_data(n),
        bottom(model.psi_eq(p.t_bottom)),
        top(model.psi_eq(p.t_top)),
        ml(model.params().mobility * model.lambda()),
        ml_vec(n, ml),
        frozen_psin(n),
        frozen_dv(n) {
    // Precompute constant phase mobility halo and harmonic faces once.
    exchanger.exchange_into(ml_vec.data(), cached_ml_buf);
    const core::SlabHaloView mlp = cached_ml_buf.view();
    face_x_ml.resize(n);
    face_y_ml.resize(n + static_cast<std::size_t>(g.nx()));
    const int nx = g.nx();
    const int ny = g.local_ny();
    for (int j = 0; j < ny; ++j) {
      const int gj = j + g.local_y0();
      const double* row = mlp.row_ptr(j);
      const double* below = mlp.below_row(j);
      const std::size_t off = static_cast<std::size_t>(nx) * static_cast<std::size_t>(j);
      for (int i = 0; i < nx; ++i) {
        const std::size_t c = off + static_cast<std::size_t>(i);
        face_x_ml[c] = (i > 0) ? core::harmonic_face(row[i], row[i - 1]) : 0.0;
        face_y_ml[c] = (gj > 0) ? core::harmonic_face(row[i], below[i]) : 0.0;
      }
    }
    if (ny > 0) {
      const int jlast = ny - 1;
      const int gj = g.local_y0() + jlast;
      const double* row = mlp.row_ptr(jlast);
      const double* above = mlp.above;
      const std::size_t off = static_cast<std::size_t>(nx) * static_cast<std::size_t>(jlast);
      for (int i = 0; i < nx; ++i) {
        const std::size_t c = off + static_cast<std::size_t>(i);
        face_y_ml[c + static_cast<std::size_t>(nx)] =
            (gj + 1 < g.ny()) ? core::harmonic_face(row[i], above[i]) : 0.0;
      }
    }
    if (p.schur_pc == SchurPreconditioner::Spectral) {
      schur_transform = std::make_unique<fft::DistributedRealTransform>(
          g, fft::RealBasis::CosineII, fft::RealBasis::SineII);
    }
  }

  void exchange_one(const double* src, core::SlabHaloBuffer& out) const {
    exchanger.exchange_into(src, out);
    stats.halo_exchanges += 2;
  }

  void exchange_two(const double* a, const double* b,
                    core::SlabHaloBuffer& ba, core::SlabHaloBuffer& bb) const {
    const double* in[2] = {a, b};
    core::SlabHaloBuffer* out[2] = {&ba, &bb};
    exchanger.exchange_into(in, out);
    stats.halo_exchanges += 2;
  }

  void exchange_three(const double* a, const double* b, const double* c,
                      core::SlabHaloBuffer& ba, core::SlabHaloBuffer& bb,
                      core::SlabHaloBuffer& bc) const {
    const double* in[3] = {a, b, c};
    core::SlabHaloBuffer* out[3] = {&ba, &bb, &bc};
    exchanger.exchange_into(in, out);
    stats.halo_exchanges += 2;
  }

  void check(const Vec& v, std::size_t size) const {
    bool valid = v.size() == size;
    if (valid) {
      for (double x : v) valid = valid && std::isfinite(x);
    }
    const auto why = core::collective_failure(valid, "JointPoreOperator: invalid vector", g.communicator());
    if (!why.empty()) throw std::runtime_error(why);
  }

  void diffusion(const Vec& k, const Vec& u, bool dirichlet, double bot, double up,
                 const Vec* dk, Vec& out,
                 const core::SlabHaloView* u_halo = nullptr,
                 const core::SlabHaloView* k_halo = nullptr) const {
    const bool is_m = (&k == &m);
    const bool is_ml = (&k == &ml_vec);
    const bool cached_faces = !dk && ((is_m && face_m_valid) || is_ml);
    core::SlabHaloView kh{};
    if (!cached_faces) {
      if (k_halo != nullptr) {
        kh = *k_halo;
      } else if (is_m && cached_m_valid) {
        kh = cached_m_buf.view();
      } else if (is_ml) {
        kh = cached_ml_buf.view();
      } else {
        exchange_one(k.data(), s_kp_buf);
        if (is_m) {
          cached_m_buf = s_kp_buf;
          cached_m_valid = true;
          kh = cached_m_buf.view();
        } else {
          kh = s_kp_buf.view();
        }
      }
    }
    core::SlabHaloView vh{};
    if (u_halo != nullptr) {
      vh = *u_halo;
    } else {
      exchange_one(u.data(), s_vp_buf);
      vh = s_vp_buf.view();
    }
    core::SlabHaloView dh{};
    if (dk != nullptr) {
      exchange_one(dk->data(), s_dp_buf);
      dh = s_dp_buf.view();
    }
    out.resize(n);
    const int nx = g.nx(), ny = g.local_ny();
    const double ix = 1.0 / (g.hx() * g.hx()), iy = 1.0 / (g.hy() * g.hy());
#pragma omp parallel for
    for (int j = 0; j < ny; ++j) {
      const int gj = j + g.local_y0();
      const double* urow = vh.row_ptr(j);
      const double* ubelow = vh.below_row(j);
      const double* uabove = vh.above_row(j);
      const double* krow = cached_faces ? nullptr : kh.row_ptr(j);
      const double* kbelow = cached_faces ? nullptr : kh.below_row(j);
      const double* kabove = cached_faces ? nullptr : kh.above_row(j);
      const double* drow = dk ? dh.row_ptr(j) : nullptr;
      const double* dbelow = dk ? dh.below_row(j) : nullptr;
      const double* dabove = dk ? dh.above_row(j) : nullptr;
      const std::size_t off = static_cast<std::size_t>(nx) * static_cast<std::size_t>(j);
      for (int i = 0; i < nx; ++i) {
        const std::size_t c = off + static_cast<std::size_t>(i);
        double result = 0.0;
        if (i > 0) {
          const double kf = cached_faces ? 0.0 : dk
              ? test6_generated::harmonic_direction(krow[i], krow[i - 1], drow[i], drow[i - 1])
              : core::harmonic_face(krow[i], krow[i - 1]);
          result += cached_faces
              ? (is_ml ? face_x_ml[c] : face_x_m[c]) * (urow[i] - urow[i - 1]) * ix
              : kf * (urow[i] - urow[i - 1]) * ix;
        }
        if (i + 1 < nx) {
          const double kf = cached_faces ? 0.0 : dk
              ? test6_generated::harmonic_direction(krow[i], krow[i + 1], drow[i], drow[i + 1])
              : core::harmonic_face(krow[i], krow[i + 1]);
          result += cached_faces
              ? (is_ml ? face_x_ml[c + 1] : face_x_m[c + 1]) * (urow[i] - urow[i + 1]) * ix
              : kf * (urow[i] - urow[i + 1]) * ix;
        }
        if (gj > 0) {
          const double kf = cached_faces ? 0.0 : dk
              ? test6_generated::harmonic_direction(krow[i], kbelow[i], drow[i], dbelow[i])
              : core::harmonic_face(krow[i], kbelow[i]);
          result += cached_faces
              ? (is_ml ? face_y_ml[c] : face_y_m[c]) * (urow[i] - ubelow[i]) * iy
              : kf * (urow[i] - ubelow[i]) * iy;
        } else if (dirichlet) {
          result += 2.0 * (dk ? (*dk)[c] : k[c]) * (u[c] - bot) * iy;
        }
        if (gj + 1 < g.ny()) {
          const double kf = cached_faces ? 0.0 : dk
              ? test6_generated::harmonic_direction(krow[i], kabove[i], drow[i], dabove[i])
              : core::harmonic_face(krow[i], kabove[i]);
          result += cached_faces
              ? (is_ml ? face_y_ml[c + nx] : face_y_m[c + nx]) * (urow[i] - uabove[i]) * iy
              : kf * (urow[i] - uabove[i]) * iy;
        } else if (dirichlet) {
          result += 2.0 * (dk ? (*dk)[c] : k[c]) * (u[c] - up) * iy;
        }
        out[c] = result;
      }
    }
  }

  void apply_schur(std::span<const double> d, std::span<double> out) const {
    exchange_one(d.data(), s_vp_buf);
    const core::SlabHaloView vh = s_vp_buf.view();
    const int nx = g.nx(), ny = g.local_ny();
    const double ix = 1.0 / (g.hx() * g.hx()), iy = 1.0 / (g.hy() * g.hy());
#pragma omp parallel for
    for (int j = 0; j < ny; ++j) {
      const int gj = j + g.local_y0();
      const double* urow = vh.row_ptr(j);
      const double* ubelow = vh.below_row(j);
      const double* uabove = vh.above_row(j);
      const std::size_t off = static_cast<std::size_t>(nx) * static_cast<std::size_t>(j);
      for (int i = 0; i < nx; ++i) {
        const std::size_t c = off + static_cast<std::size_t>(i);
        double result = schur[c] * urow[i];
        if (i > 0) result += face_x_m[c] * (urow[i] - urow[i - 1]) * ix;
        if (i + 1 < nx) result += face_x_m[c + 1] * (urow[i] - urow[i + 1]) * ix;
        if (gj > 0) result += face_y_m[c] * (urow[i] - ubelow[i]) * iy;
        else result += 2.0 * m[c] * urow[i] * iy;
        if (gj + 1 < g.ny()) result += face_y_m[c + nx] * (urow[i] - uabove[i]) * iy;
        else result += 2.0 * m[c] * urow[i] * iy;
        out[c] = result;
      }
    }
  }

  void fused_block_action(const Vec& psi_dir, const Vec& psin,
                          const Vec& dv, const Vec& dm,
                          const core::SlabHaloView& f_p, const core::SlabHaloView& psi_p,
                          const core::SlabHaloView& psin_p,
                          const core::SlabHaloView& dv_p, const core::SlabHaloView& dm_p,
                          Vec& fp, Vec& fq, Vec& fm, Vec& fminc) const {
    fp.resize(n);
    fq.resize(n);
    fm.resize(n);
    fminc.resize(n);
    const int nx = g.nx(), ny = g.local_ny();
    const double ix = 1.0 / (g.hx() * g.hx()), iy = 1.0 / (g.hy() * g.hy());
    const core::SlabHaloView mp = cached_m_buf.view();
#pragma omp parallel for
    for (int j = 0; j < ny; ++j) {
      const int gj = j + g.local_y0();
      const double* mrow = mp.row_ptr(j);
      const double* mbelow = mp.below_row(j);
      const double* mabove = mp.above_row(j);
      const double* frow = f_p.row_ptr(j);
      const double* fbelow = f_p.below_row(j);
      const double* fabove = f_p.above_row(j);
      const double* qrow = psi_p.row_ptr(j);
      const double* qbelow = psi_p.below_row(j);
      const double* qabove = psi_p.above_row(j);
      const double* psrow = psin_p.row_ptr(j);
      const double* psbelow = psin_p.below_row(j);
      const double* psabove = psin_p.above_row(j);
      const double* dvrow = dv_p.row_ptr(j);
      const double* dvbelow = dv_p.below_row(j);
      const double* dvabove = dv_p.above_row(j);
      const double* dmrow = dm_p.row_ptr(j);
      const double* dmbelow = dm_p.below_row(j);
      const double* dmabove = dm_p.above_row(j);
      const std::size_t off = static_cast<std::size_t>(nx) * static_cast<std::size_t>(j);
      for (int i = 0; i < nx; ++i) {
        const std::size_t c = off + static_cast<std::size_t>(i);
        double rfp = 0.0, rfq = 0.0, rfm = 0.0, rfmi = 0.0;
        if (i > 0) {
          rfp += face_x_ml[c] * (frow[i] - frow[i - 1]) * ix;
          rfq += face_x_m[c] * (qrow[i] - qrow[i - 1]) * ix;
          const double kfm = test6_generated::harmonic_direction(
              mrow[i], mrow[i - 1], dmrow[i], dmrow[i - 1]);
          rfm += kfm * (psrow[i] - psrow[i - 1]) * ix;
          rfmi += kfm * (dvrow[i] - dvrow[i - 1]) * ix;
        }
        if (i + 1 < nx) {
          rfp += face_x_ml[c + 1] * (frow[i] - frow[i + 1]) * ix;
          rfq += face_x_m[c + 1] * (qrow[i] - qrow[i + 1]) * ix;
          const double kfm = test6_generated::harmonic_direction(
              mrow[i], mrow[i + 1], dmrow[i], dmrow[i + 1]);
          rfm += kfm * (psrow[i] - psrow[i + 1]) * ix;
          rfmi += kfm * (dvrow[i] - dvrow[i + 1]) * ix;
        }
        if (gj > 0) {
          rfp += face_y_ml[c] * (frow[i] - fbelow[i]) * iy;
          rfq += face_y_m[c] * (qrow[i] - qbelow[i]) * iy;
          const double kfm = test6_generated::harmonic_direction(
              mrow[i], mbelow[i], dmrow[i], dmbelow[i]);
          rfm += kfm * (psrow[i] - psbelow[i]) * iy;
          rfmi += kfm * (dvrow[i] - dvbelow[i]) * iy;
        } else {
          rfq += 2.0 * m[c] * (psi_dir[c] - 0.0) * iy;
          rfm += 2.0 * dm[c] * (psin[c] - bottom) * iy;
          rfmi += 2.0 * dm[c] * (dv[c] - 0.0) * iy;
        }
        if (gj + 1 < g.ny()) {
          rfp += face_y_ml[c + nx] * (frow[i] - fabove[i]) * iy;
          rfq += face_y_m[c + nx] * (qrow[i] - qabove[i]) * iy;
          const double kfm = test6_generated::harmonic_direction(
              mrow[i], mabove[i], dmrow[i], dmabove[i]);
          rfm += kfm * (psrow[i] - psabove[i]) * iy;
          rfmi += kfm * (dvrow[i] - dvabove[i]) * iy;
        } else {
          rfq += 2.0 * m[c] * (psi_dir[c] - 0.0) * iy;
          rfm += 2.0 * dm[c] * (psin[c] - top) * iy;
          rfmi += 2.0 * dm[c] * (dv[c] - 0.0) * iy;
        }
        fp[c] = rfp;
        fq[c] = rfq;
        fm[c] = rfm;
        fminc[c] = rfmi;
      }
    }
  }

  const std::vector<Coeff>& evaluate(const Vec& u, Vec& f, Vec& ps, Vec& mobility) const {
    check(u, 2 * n);
    f.resize(n);
    ps.resize(n);
    mobility.resize(n);
    s_coeff.resize(n);
#pragma omp parallel for
    for (std::size_t c = 0; c < n; ++c) {
      f[c] = entry_phi[c] + u[c];
      ps[c] = entry_psi[c] + u[n + c];
      s_coeff[c] = test6_generated::evaluate(f[c], ps[c], temp_data[c], model);
      mobility[c] = s_coeff[c].m;
    }
    check(mobility, n);
    return s_coeff;
  }
};
/// \endcond

JointPoreOperator::JointPoreOperator(const core::BoundaryGrid& grid,
                                     const PoreMigration& model,
                                     const BoundaryPoreStepParams& params)
    : impl_(std::make_unique<Impl>(grid, model, params)) {}

JointPoreOperator::JointPoreOperator(const core::BoundaryGrid& grid,
                                     const PoreMigration& model,
                                     const BoundaryPoreStepParams& params,
                                     const BoundaryPoreState& state)
    : impl_(std::make_unique<Impl>(grid, model, params)) {
  begin(state.phi, state.psi, state.temperature, state.temperature_history, params.dt);
}

JointPoreOperator::~JointPoreOperator() = default;

void JointPoreOperator::begin(const Field<double>& phi, const Field<double>& psi,
                              const Field<double>& T, const Field<double>& T_history,
                              double dt) {
  auto& a = *impl_;
  const auto shape = std::array<int, 3>{a.g.nx(), a.g.local_ny(), 1};
  bool ok = std::isfinite(dt) && dt > 0.0 &&
            phi.residency() == FieldResidency::Host && phi.shape3() == shape &&
            psi.residency() == FieldResidency::Host && psi.shape3() == shape &&
            T.residency() == FieldResidency::Host && T.shape3() == shape &&
            T_history.residency() == FieldResidency::Host && T_history.shape3() == shape;
  if (ok) {
    const double* pd = phi.host_data();
    const double* qd = psi.host_data();
    const double* td = T.host_data();
    const double* thd = T_history.host_data();
    for (std::size_t c = 0; c < a.n; ++c) {
      if (!std::isfinite(pd[c]) || !std::isfinite(qd[c]) ||
          !std::isfinite(td[c]) || td[c] <= 0.0 ||
          !std::isfinite(thd[c]) || thd[c] <= 0.0) {
        ok = false;
        break;
      }
    }
  }
  const auto why = core::collective_failure(
      ok, "JointPoreOperator: invalid entry state or dt", a.g.communicator());
  if (!why.empty()) throw std::invalid_argument(why);

  std::copy_n(phi.host_data(), a.n, a.entry_phi.data());
  std::copy_n(psi.host_data(), a.n, a.entry_psi.data());
  std::copy_n(a.entry_psi.data(), a.n, a.frozen_psin.data());
  std::copy_n(T.host_data(), a.n, a.entry_T.data());
  std::copy_n(T_history.host_data(), a.n, a.entry_Th.data());

  a.p.dt = dt;
  a.sp.assign(a.n, dt);
  a.stats = {};
  a.linearized = false;
  a.cached_psin_valid = false;
  a.cached_dv_valid = false;
  a.cached_m_valid = false;
  a.face_m_valid = false;

  const double diag_scale = 2.0 * (1.0 / (a.g.hx() * a.g.hx()) + 1.0 / (a.g.hy() * a.g.hy()));
  for (std::size_t c = 0; c < a.n; ++c) {
    a.temp_data[c] = test6_generated::temperature_data(a.entry_T[c], a.model);
    const auto q = test6_generated::evaluate(a.entry_phi[c], a.entry_psi[c],
                                             a.temp_data[c], a.model);
    a.C[c] = q.C;
    a.m[c] = q.m;
    a.sq[c] = 1.0 / (a.C[c] / dt + diag_scale * q.m);
  }
  a.begun = true;
}

void JointPoreOperator::residual(const Vec& u, Vec& out, bool scaled) const {
  const auto& a = *impl_;
  if (!a.begun) throw std::logic_error("JointPoreOperator: begin before residual");
  ++a.stats.residual_evaluations;
  const auto& cf = a.evaluate(u, a.s_phi, a.s_psi, a.s_mob);
  a.diffusion(a.ml_vec, a.s_phi, false, 0.0, 0.0, nullptr, a.s_fp);

  a.s_res_dv.assign(u.begin() + static_cast<std::ptrdiff_t>(a.n), u.end());
  if (!a.cached_psin_valid) {
    a.exchange_one(a.entry_psi.data(), a.cached_psin_buf);
    a.cached_psin_valid = true;
  }
  // Exchange s_mob and s_res_dv in one packed Sendrecv pair, leaving frozen_dv untouched.
  a.exchange_two(a.s_mob.data(), a.s_res_dv.data(), a.s_kp_buf, a.s_vp_buf);
  const core::SlabHaloView psin_view = a.cached_psin_buf.view();
  const core::SlabHaloView mob_view = a.s_kp_buf.view();
  const core::SlabHaloView dv_view = a.s_vp_buf.view();
  a.diffusion(a.s_mob, a.entry_psi, true, a.bottom, a.top, nullptr,
              a.s_base_flux, &psin_view, &mob_view);
  a.diffusion(a.s_mob, a.s_res_dv, true, 0.0, 0.0, nullptr,
              a.s_inc_flux, &dv_view, &mob_view);

  out.resize(2 * a.n);
#pragma omp parallel for
  for (std::size_t c = 0; c < a.n; ++c) {
    const double dT = (a.entry_T[c] - a.entry_Th[c]) / a.p.dt;
    const auto base = test6_generated::evaluate(a.s_phi[c], a.entry_psi[c],
                                                a.temp_data[c], a.model);
    const double phase = base.phase + base.phase_psi * a.s_res_dv[c];
    const double theta = base.theta + base.theta_psi * a.s_res_dv[c];
    out[c] = (u[c] / a.p.dt + a.s_fp[c] + phase) * (scaled ? a.sp[c] : 1.0);
    out[a.n + c] = (a.C[c] * a.s_res_dv[c] / a.p.dt + a.s_base_flux[c] +
                    a.s_inc_flux[c] + cf[c].L * u[c] / a.p.dt + theta * dT) *
                   (scaled ? a.sq[c] : 1.0);
  }
  a.check(out, 2 * a.n);
}

void JointPoreOperator::linearize(const Vec& u) {
  auto& a = *impl_;
  if (!a.begun) throw std::logic_error("JointPoreOperator: begin before linearize");
  a.cached_m_valid = false;
  a.face_m_valid = false;
  a.cached_dv_valid = false;
  a.evaluate(u, a.phi, a.psi, a.m);
  std::copy(a.s_coeff.begin(), a.s_coeff.end(), a.coeff.begin());
  std::copy(u.begin(), u.end(), a.inc.begin());
  std::copy_n(a.inc.data() + a.n, a.n, a.frozen_dv.data());
  for (std::size_t c = 0; c < a.n; ++c) {
    const auto& q = a.coeff[c];
    const double dT = (a.entry_T[c] - a.entry_Th[c]) / a.p.dt;
    a.A[c] = 1.0 / a.p.dt + q.phase_f;
    a.B[c] = q.phase_psi;
    a.G[c] = q.L / a.p.dt + q.L_f * u[c] / a.p.dt + q.theta_f * dT;
    a.D[c] = a.C[c] / a.p.dt + q.theta_psi * dT;
    const double ap = std::max(std::abs(a.A[c]), 1.0 / a.p.dt);
    a.schur[c] = std::max(std::abs(a.D[c] - a.G[c] * a.B[c] / ap), a.C[c] / a.p.dt);
  }
  if (!a.cached_psin_valid) {
    a.exchange_three(a.m.data(), a.frozen_dv.data(), a.entry_psi.data(),
                     a.cached_m_buf, a.cached_dv_buf, a.cached_psin_buf);
    a.cached_psin_valid = true;
  } else {
    a.exchange_two(a.m.data(), a.frozen_dv.data(),
                   a.cached_m_buf, a.cached_dv_buf);
  }
  a.cached_m_valid = true;
  a.cached_dv_valid = true;

  const int nx = a.g.nx(), ny = a.g.local_ny();
  a.face_x_m.resize(a.n);
  a.face_y_m.resize(a.n + static_cast<std::size_t>(nx));
  const core::SlabHaloView mp = a.cached_m_buf.view();
  const double ix = 1.0 / (a.g.hx() * a.g.hx()), iy = 1.0 / (a.g.hy() * a.g.hy());
  for (int j = 0; j < ny; ++j) {
    const int gj = j + a.g.local_y0();
    const double* mrow = mp.row_ptr(j);
    const double* mbelow = mp.below_row(j);
    const double* mabove = mp.above_row(j);
    const std::size_t off = static_cast<std::size_t>(nx) * static_cast<std::size_t>(j);
    for (int i = 0; i < nx; ++i) {
      const std::size_t c = off + static_cast<std::size_t>(i);
      const double fx = (i > 0) ? core::harmonic_face(mrow[i], mrow[i - 1]) : 0.0;
      const double fy = (gj > 0) ? core::harmonic_face(mrow[i], mbelow[i]) : 0.0;
      a.face_x_m[c] = fx;
      a.face_y_m[c] = fy;
      double diag = a.schur[c];
      if (i > 0) diag += fx * ix;
      if (i + 1 < nx) diag += core::harmonic_face(mrow[i], mrow[i + 1]) * ix;
      diag += (gj > 0 ? fy : 2.0 * mrow[i]) * iy;
      diag += (gj + 1 < a.g.ny() ? core::harmonic_face(mrow[i], mabove[i]) : 2.0 * mrow[i]) * iy;
      a.diagonal[c] = diag;
    }
  }
  if (ny > 0) {
    const int jlast = ny - 1;
    const int gj = a.g.local_y0() + jlast;
    const double* mrow = mp.row_ptr(jlast);
    const double* mabove = mp.above;
    const std::size_t off = static_cast<std::size_t>(nx) * static_cast<std::size_t>(jlast);
    for (int i = 0; i < nx; ++i) {
      const std::size_t c = off + static_cast<std::size_t>(i);
      a.face_y_m[c + static_cast<std::size_t>(nx)] =
          (gj + 1 < a.g.ny()) ? core::harmonic_face(mrow[i], mabove[i]) : 0.0;
    }
  }
  a.face_m_valid = true;
  a.check(a.diagonal, a.n);

  if (a.p.schur_pc == SchurPreconditioner::Spectral) {
    double smin = std::numeric_limits<double>::infinity();
    double smax = -std::numeric_limits<double>::infinity();
    double mmin = std::numeric_limits<double>::infinity();
    double mmax = -std::numeric_limits<double>::infinity();
    bool local_finite = (a.schur.size() == a.n && a.m.size() == a.n);
    if (local_finite) {
      for (std::size_t c = 0; c < a.n; ++c) {
        const double sc = a.schur[c];
        const double mc = a.m[c];
        if (!std::isfinite(sc) || !std::isfinite(mc)) {
          local_finite = false;
          break;
        }
        smin = std::min(smin, sc);
        smax = std::max(smax, sc);
        mmin = std::min(mmin, mc);
        mmax = std::max(mmax, mc);
      }
    }
    const std::string finite_why = core::collective_failure(
        local_finite, "JointPoreOperator: non-finite spectral Schur data",
        a.g.communicator());
    if (!finite_why.empty()) {
      throw std::runtime_error(finite_why);
    }
    const double packed[4] = {smin, mmin, -smax, -mmax};
    double reduced[4] = {0.0, 0.0, 0.0, 0.0};
    MPI_Allreduce(packed, reduced, 4, MPI_DOUBLE, MPI_MIN,
                  core::to_mpi_comm(a.g.communicator()));
    a.schur_mass_ref = 0.5 * (reduced[0] - reduced[2]);
    a.schur_scale_ref = 0.5 * (reduced[1] - reduced[3]);
    if (!std::isfinite(a.schur_mass_ref) || !std::isfinite(a.schur_scale_ref) ||
        !(a.schur_mass_ref >= 0.0 && a.schur_scale_ref >= 0.0 &&
          (a.schur_mass_ref > 0.0 || a.schur_scale_ref > 0.0)))
      throw std::runtime_error("JointPoreOperator: spectral Schur reference is singular");
  }

  a.linearized = true;
}

void JointPoreOperator::jacobian(const Vec& v, Vec& out, bool scaled) const {
  const auto& a = *impl_;
  if (!a.linearized) throw std::logic_error("JointPoreOperator: linearize before action");
  a.check(v, 2 * a.n);
  ++a.stats.jacobian_actions;
  a.s_f.assign(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(a.n));
  a.s_psi_dir.assign(v.begin() + static_cast<std::ptrdiff_t>(a.n), v.end());
  a.s_dm.resize(a.n);
  for (std::size_t c = 0; c < a.n; ++c) a.s_dm[c] = a.coeff[c].m_f * a.s_f[c];

  a.exchange_three(a.s_f.data(), a.s_psi_dir.data(), a.s_dm.data(),
                   a.s_f_buf, a.s_psi_buf, a.s_dm_buf);
  if (!a.cached_dv_valid || !a.cached_psin_valid) {
    throw std::logic_error("JointPoreOperator: frozen Jacobian halos missing");
  }
  a.fused_block_action(a.s_psi_dir, a.frozen_psin, a.frozen_dv, a.s_dm,
                       a.s_f_buf.view(), a.s_psi_buf.view(),
                       a.cached_psin_buf.view(), a.cached_dv_buf.view(), a.s_dm_buf.view(),
                       a.s_fp, a.s_fq, a.s_fm, a.s_fm_inc);
  out.resize(2 * a.n);
#pragma omp parallel for
  for (std::size_t c = 0; c < a.n; ++c) {
    out[c] = (a.A[c] * a.s_f[c] + a.B[c] * a.s_psi_dir[c] + a.s_fp[c]) *
             (scaled ? a.sp[c] : 1.0);
    out[a.n + c] = (a.G[c] * a.s_f[c] + a.D[c] * a.s_psi_dir[c] + a.s_fq[c] +
                    a.s_fm[c] + a.s_fm_inc[c]) *
                   (scaled ? a.sq[c] : 1.0);
  }
  a.check(out, 2 * a.n);
}

void JointPoreOperator::precondition(const Vec& rhs, Vec& out) const {
  const auto& a = *impl_;
  if (!a.linearized) throw std::logic_error("JointPoreOperator: linearize before precondition");
  a.check(rhs, 2 * a.n);
  ++a.stats.preconditioner_applications;
  a.s_pb.resize(a.n);
  a.s_px.resize(a.n);
  a.s_pinv.resize(a.n);
  Vec& b = a.s_pb;
  Vec& x = a.s_px;
  Vec& inv = a.s_pinv;
  for (std::size_t c = 0; c < a.n; ++c) {
    inv[c] = 1.0 / std::max(std::abs(a.A[c]), 1.0 / a.p.dt);
    b[c] = rhs[a.n + c] / a.sq[c] - a.G[c] * rhs[c] / a.sp[c] * inv[c];
  }

  core::PcgParams pcg_params;
  pcg_params.max_iter = a.p.schur_max_iter;
  pcg_params.rtol = a.p.schur_rtol;
  pcg_params.atol = 0.0;
  pcg_params.weight = 1.0;
  pcg_params.zero_initial_guess = true;
  pcg_params.check_initial_residual = false;
  pcg_params.verify_true_residual = false;
  pcg_params.throw_on_cap = false;
  pcg_params.throw_on_breakdown = false;
  pcg_params.label = "JointPoreOperator::precondition";

  const core::PcgStats pcg_stats = core::preconditioned_cg(
      [&](std::span<const double> d, std::span<double> out_ap) {
        a.apply_schur(d, out_ap);
      },
      [&](std::span<const double> rr, std::span<double> zz) {
        if (a.p.schur_pc == SchurPreconditioner::Spectral) {
          a.schur_transform->apply_inverse(rr.data(), zz.data(),
                                           a.schur_mass_ref, a.schur_scale_ref);
        } else {
          for (std::size_t c = 0; c < a.n; ++c) zz[c] = rr[c] / a.diagonal[c];
        }
      },
      std::span<const double>(b),
      std::span<double>(x),
      a.g.communicator(),
      pcg_params,
      &a.schur_pcg_ws);

  a.stats.schur_iterations += static_cast<std::size_t>(pcg_stats.iterations);
  if (pcg_stats.hit_cap) {
    ++a.stats.schur_cap_hits;
  }

  out.resize(2 * a.n);
  for (std::size_t c = 0; c < a.n; ++c) {
    out[c] = inv[c] * (rhs[c] / a.sp[c] - a.B[c] * x[c]);
    out[a.n + c] = x[c];
  }
  a.check(out, 2 * a.n);
}

std::pair<double, double> JointPoreOperator::norms(const Vec& r) const {
  const auto& a = *impl_;
  if (!a.begun) throw std::logic_error("JointPoreOperator: begin before norms");
  if (r.size() != 2 * a.n) {
    throw std::invalid_argument("JointPoreOperator::norms: vector size mismatch");
  }
  double local[2] = {0.0, 0.0}, total[2] = {0.0, 0.0};
  for (std::size_t c = 0; c < a.n; ++c) {
    local[0] += r[c] * r[c];
    local[1] += r[a.n + c] * r[a.n + c];
  }
  MPI_Allreduce(local, total, 2, MPI_DOUBLE, MPI_SUM,
                core::to_mpi_comm(a.g.communicator()));
  if (!std::isfinite(total[0]) || !std::isfinite(total[1])) {
    throw std::runtime_error("JointPoreOperator::norms: nonfinite residual norm");
  }
  const double count = static_cast<double>(a.g.nx()) * static_cast<double>(a.g.ny());
  return {std::sqrt(total[0] / count), std::sqrt(total[1] / count)};
}

const JointPoreStats& JointPoreOperator::stats() const { return impl_->stats; }

}  // namespace alouette::time
