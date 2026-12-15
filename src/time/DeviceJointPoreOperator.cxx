// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file DeviceJointPoreOperator.cxx
 * \brief Generated locally evaluated laws and resident physical-face kernels.
 * \author Tommaso Barani
 */
#include "DeviceJointPoreOperator.h"
#include "../core/DevicePhysicalRows.h"
#include "../core/ExecSpace.h"
#include "../core/FieldAccess.h"
#include "../core/FieldOps.h"
#include "../fft/FieldRealTransform.h"
#include "../models/PoreConstitutive.h"
#include "alouette/core/Collective.h"
#include "../core/MpiComm.h"
#include "pore_test6_generated.h"

#include <cmath>
#include <limits>
#include <mpi.h>
#include <stdexcept>

namespace alouette::detail {
namespace {
namespace gen = time::test6_generated;
template <class Exec>
using View = RealView<Exec>;
template <class Exec>
using CV = ConstRealView<Exec>;
using Index = std::size_t;
template <class Exec>
using Range = RangePolicy<Exec>;
template <class Exec>
using Temps = Kokkos::View<gen::TemperatureData*, typename Exec::memory_space>;
template <class Exec>
using Coeffs = Kokkos::View<gen::Coeff*, typename Exec::memory_space>;

template <class Exec>
struct Slab {
  CV<Exec> cell, halo;
  Index offset = 0;
};
struct Layout {
  int nx, ny, y0, global_ny;
  double ix, iy;
};
template <class Exec>
struct Cell {
  Index c;
  int i, j;
  Layout g;
  KOKKOS_INLINE_FUNCTION double get(const Slab<Exec>& a) const { return a.cell(a.offset + c); }
  KOKKOS_INLINE_FUNCTION double neighbor(const Slab<Exec>& a, int dir) const {
    if (dir == 0) return a.cell(a.offset + c - 1);
    if (dir == 1) return a.cell(a.offset + c + 1);
    if (dir == 2) return j > 0 ? a.cell(a.offset + c - g.nx) : a.halo(i);
    return j + 1 < g.ny ? a.cell(a.offset + c + g.nx) : a.halo(g.nx + i);
  }
  KOKKOS_INLINE_FUNCTION bool interior(int dir) const {
    if (dir == 0) return i > 0;
    if (dir == 1) return i + 1 < g.nx;
    if (dir == 2) return g.y0 + j > 0;
    return g.y0 + j + 1 < g.global_ny;
  }
  KOKKOS_INLINE_FUNCTION double inv_h2(int dir) const { return dir < 2 ? g.ix : g.iy; }
  KOKKOS_INLINE_FUNCTION double delta(const Slab<Exec>& a, int dir, double bottom, double top) const {
    return get(a) - (interior(dir) ? neighbor(a, dir) : (dir == 2 ? bottom : top));
  }
  KOKKOS_INLINE_FUNCTION double conductance(const Slab<Exec>& k, int dir) const {
    return (interior(dir) ? gen::harmonic(get(k), neighbor(k, dir)) : 2.0 * get(k)) * inv_h2(dir);
  }
  KOKKOS_INLINE_FUNCTION double mobility_direction(const Slab<Exec>& k, const Slab<Exec>& dk, int dir) const {
    return (interior(dir) ? gen::harmonic_direction(get(k), neighbor(k, dir),
                                                   get(dk), neighbor(dk, dir))
                          : 2.0 * get(dk)) * inv_h2(dir);
  }
};
template <class Exec>
KOKKOS_INLINE_FUNCTION Cell<Exec> cell(Index c, Layout g) {
  return {c, static_cast<int>(c % g.nx), static_cast<int>(c / g.nx), g};
}

template <class Exec, class Action>
void launch(const char* label, Index n, const Action& f) {
  if (n == 0) return;
  const Exec exec;
  Kokkos::parallel_for(label, Range<Exec>(exec, 0, n), f);
}

template <class Exec>
struct Setup {
  CV<Exec> f, psi, T;
  Temps<Exec> temp;
  View<Exec> C, sq;
  PoreConstitutive law;
  double dt, diagonal_scale;
  KOKKOS_INLINE_FUNCTION void operator()(Index c) const {
    const auto t = T(c);
    const gen::TemperatureData td{t, law.rho_vap_eq(t), law.psi_eq(t)};
    temp(c) = td;
    const auto q = gen::evaluate_law(f(c), psi(c), td, law.params, law.omega());
    C(c) = q.C;
    sq(c) = 1.0 / (q.C / dt + diagonal_scale * q.m);
  }
};

template <class Exec>
struct Trial {
  CV<Exec> f, psi, u;
  typename Temps<Exec>::const_type temp;
  View<Exec> phase, mob;
  Coeffs<Exec> coefficients;
  PoreConstitutive law;
  Index n;
  bool linearizing;
  KOKKOS_INLINE_FUNCTION void operator()(Index c) const {
    const double fnew = f(c) + u(c);
    const double q = linearizing ? psi(c) + u(n + c) : psi(c);
    phase(c) = fnew;
    const auto coeff = gen::evaluate_law(fnew, q, temp(c), law.params, law.omega());
    coefficients(c) = coeff;
    mob(c) = coeff.m;
  }
};

template <class Exec>
struct Residual {
  Slab<Exec> f, psi, dpsi, m;
  CV<Exec> u, C, sq, T, Th;
  typename Coeffs<Exec>::const_type coef;
  View<Exec> out;
  Layout g;
  Index n;
  double dt, ml, bot, top;
  bool scaled;
  KOKKOS_INLINE_FUNCTION void operator()(Index c) const {
    const auto x = cell<Exec>(c, g);
    double phase_flux = 0, base_flux = 0, inc_flux = 0;
    for (int d = 0; d < 4; ++d) {
      const bool internal = x.interior(d);
      if (internal) phase_flux += ml * x.delta(f, d, 0, 0) * x.inv_h2(d);
      if (internal || d >= 2) {
        const double k = x.conductance(m, d);
        base_flux += k * x.delta(psi, d, bot, top);
        inc_flux += k * x.delta(dpsi, d, 0, 0);
      }
    }
    const auto q = coef(c);
    const double dv = u(n + c), dT = (T(c) - Th(c)) / dt;
    const double phase = q.phase + q.phase_psi * dv;
    const double theta = q.theta + q.theta_psi * dv;
    out(c) = (u(c) / dt + phase_flux + phase) * (scaled ? dt : 1.0);
    out(n + c) = (C(c) * dv / dt + base_flux + inc_flux + q.L * u(c) / dt + theta * dT) *
                 (scaled ? sq(c) : 1.0);
  }
};

template <class Exec>
struct LocalJacobian {
  CV<Exec> u, C, T, Th;
  typename Coeffs<Exec>::const_type coef;
  View<Exec> A, B, G, D, schur;
  double dt;
  KOKKOS_INLINE_FUNCTION void operator()(Index c) const {
    const auto q = coef(c);
    const double dT = (T(c) - Th(c)) / dt;
    A(c) = 1 / dt + q.phase_f;
    B(c) = q.phase_psi;
    G(c) = q.L / dt + q.L_f * u(c) / dt + q.theta_f * dT;
    D(c) = C(c) / dt + q.theta_psi * dT;
    const auto a = Kokkos::max(Kokkos::abs(A(c)), 1 / dt);
    schur(c) = Kokkos::max(Kokkos::abs(D(c) - G(c) * B(c) / a), C(c) / dt);
  }
};

template <class Exec>
struct FrozenFaces {
  Slab<Exec> m;
  CV<Exec> schur;
  View<Exec> west, south, diagonal;
  Layout g;
  KOKKOS_INLINE_FUNCTION void operator()(Index c) const {
    const auto x = cell<Exec>(c, g);
    west(c) = x.i > 0 ? x.conductance(m, 0) : 0.0;
    south(c) = x.conductance(m, 2);
    const double east = x.interior(1) ? x.conductance(m, 1) : 0.0;
    const double north = x.conductance(m, 3);
    if (x.j + 1 == g.ny) south(c + g.nx) = north;
    diagonal(c) = schur(c) + west(c) + east + south(c) + north;
  }
};
template <class Exec>
KOKKOS_INLINE_FUNCTION double face(const Cell<Exec>& x, CV<Exec> west, CV<Exec> south, int d) {
  if (d == 0) return west(x.c);
  if (d == 1) return west(x.c + 1);
  if (d == 2) return south(x.c);
  return south(x.c + x.g.nx);
}

template <class Exec>
struct MobilityDirection {
  CV<Exec> v;
  typename Coeffs<Exec>::const_type coef;
  View<Exec> dm;
  KOKKOS_INLINE_FUNCTION void operator()(Index c) const { dm(c) = coef(c).m_f * v(c); }
};
template <class Exec>
struct CopyPotential {
  CV<Exec> v;
  View<Exec> dst;
  Index n;
  KOKKOS_INLINE_FUNCTION void operator()(Index c) const { dst(c) = v(n + c); }
};
template <class Exec>
struct Jacobian {
  Slab<Exec> df, dq, dm, m, psi, dpsi;
  CV<Exec> A, B, G, D, sq, west, south;
  View<Exec> out;
  Layout g;
  Index n;
  double dt, ml, bot, top;
  bool scaled;
  KOKKOS_INLINE_FUNCTION void operator()(Index c) const {
    const auto x = cell<Exec>(c, g);
    double fp = 0, fq = 0, fm = 0, fmi = 0;
    for (int d = 0; d < 4; ++d) {
      const bool internal = x.interior(d);
      if (internal) fp += ml * x.delta(df, d, 0, 0) * x.inv_h2(d);
      if (internal || d >= 2) {
        fq += face<Exec>(x, west, south, d) * x.delta(dq, d, 0, 0);
        const double km = x.mobility_direction(m, dm, d);
        fm += km * x.delta(psi, d, bot, top);
        fmi += km * x.delta(dpsi, d, 0, 0);
      }
    }
    out(c) = (A(c) * x.get(df) + B(c) * x.get(dq) + fp) * (scaled ? dt : 1.0);
    out(n + c) = (G(c) * x.get(df) + D(c) * x.get(dq) + fq + fm + fmi) *
                 (scaled ? sq(c) : 1.0);
  }
};

template <class Exec>
struct SchurRhs {
  CV<Exec> rhs, A, G, sq;
  View<Exec> inv, b;
  Index n;
  double dt;
  KOKKOS_INLINE_FUNCTION void operator()(Index c) const {
    inv(c) = 1.0 / Kokkos::max(Kokkos::abs(A(c)), 1.0 / dt);
    b(c) = rhs(n + c) / sq(c) - G(c) * rhs(c) / dt * inv(c);
  }
};
template <class Exec>
struct SchurMatrix {
  Slab<Exec> u;
  CV<Exec> schur, west, south;
  View<Exec> dst;
  Layout g;
  KOKKOS_INLINE_FUNCTION void operator()(Index c) const {
    const auto x = cell<Exec>(c, g);
    double val = 0.0;
    for (int d = 0; d < 4; ++d)
      if (d >= 2 || x.interior(d)) val += face<Exec>(x, west, south, d) * x.delta(u, d, 0, 0);
    dst(c) = val + schur(c) * x.get(u);
  }
};
template <class Exec>
struct SchurJacobi {
  CV<Exec> r, diagonal;
  View<Exec> z;
  KOKKOS_INLINE_FUNCTION void operator()(Index c) const { z(c) = r(c) / diagonal(c); }
};
template <class Exec>
struct SchurFinish {
  CV<Exec> rhs, B, inv, x;
  View<Exec> out;
  Index n;
  double dt;
  KOKKOS_INLINE_FUNCTION void operator()(Index c) const {
    out(c) = inv(c) * (rhs(c) / dt - B(c) * x(c));
    out(n + c) = x(c);
  }
};
template <class Exec>
struct RmsPair {
  using value_type = double[];
  int value_count = 2;
  Index n;
  CV<Exec> r;
  KOKKOS_INLINE_FUNCTION void operator()(Index c, double* s) const {
    s[0] += r(c) * r(c);
    s[1] += r(n + c) * r(n + c);
  }
};

constexpr double kInf = std::numeric_limits<double>::infinity();

struct LinearizeMetrics {
  bool diag_ok = true;
  bool spectral_ok = true;
  double smin = kInf;
  double smax = -kInf;
  double mmin = kInf;
  double mmax = -kInf;

  KOKKOS_INLINE_FUNCTION void operator+=(const LinearizeMetrics& rhs) {
    diag_ok = diag_ok && rhs.diag_ok;
    spectral_ok = spectral_ok && rhs.spectral_ok;
    if (rhs.smin < smin) smin = rhs.smin;
    if (rhs.smax > smax) smax = rhs.smax;
    if (rhs.mmin < mmin) mmin = rhs.mmin;
    if (rhs.mmax > mmax) mmax = rhs.mmax;
  }

  KOKKOS_INLINE_FUNCTION void operator+=(const volatile LinearizeMetrics& rhs) volatile {
    diag_ok = diag_ok && rhs.diag_ok;
    spectral_ok = spectral_ok && rhs.spectral_ok;
    if (rhs.smin < smin) smin = rhs.smin;
    if (rhs.smax > smax) smax = rhs.smax;
    if (rhs.mmin < mmin) mmin = rhs.mmin;
    if (rhs.mmax > mmax) mmax = rhs.mmax;
  }
};

template <class Exec>
struct LinearizeCheck {
  using value_type = LinearizeMetrics;
  CV<Exec> diagonal, schur, m;
  bool check_spectral;

  KOKKOS_INLINE_FUNCTION void init(value_type& dst) const { dst = value_type{}; }

  KOKKOS_INLINE_FUNCTION void join(value_type& dst, const value_type& src) const {
    dst += src;
  }

  KOKKOS_INLINE_FUNCTION void join(volatile value_type& dst,
                                   const volatile value_type& src) const {
    dst += src;
  }

  KOKKOS_INLINE_FUNCTION void operator()(Index c, value_type& acc) const {
    const double d = diagonal(c);
    if (!Kokkos::isfinite(d) || d <= 0.0) acc.diag_ok = false;
    if (!check_spectral) return;
    const double sc = schur(c);
    const double mc = m(c);
    if (!Kokkos::isfinite(sc) || !Kokkos::isfinite(mc)) {
      acc.spectral_ok = false;
      return;
    }
    if (sc < acc.smin) acc.smin = sc;
    if (sc > acc.smax) acc.smax = sc;
    if (mc < acc.mmin) acc.mmin = mc;
    if (mc > acc.mmax) acc.mmax = mc;
  }
};

template <class Exec>
std::pair<double, double> extrema(CV<Exec> a) {
  if (a.extent(0) == 0) {
    return {std::numeric_limits<double>::infinity(),
            -std::numeric_limits<double>::infinity()};
  }
  Kokkos::MinMaxScalar<double> limits;
  const Exec exec;
  Kokkos::parallel_reduce("joint extrema", Range<Exec>(exec, 0, a.extent(0)),
      KOKKOS_LAMBDA(Index i, Kokkos::MinMaxScalar<double>& mm) {
        if (a(i) < mm.min_val) mm.min_val = a(i);
        if (a(i) > mm.max_val) mm.max_val = a(i);
      }, Kokkos::MinMax<double>(limits));
  return {limits.min_val, limits.max_val};
}
}  // namespace

/// \cond INTERNAL
template <class Exec>
struct JointPoreOperatorDriver<Exec>::Impl {
  using ViewT = RealView<Exec>;
  using TempsT = Temps<Exec>;
  using CoeffsT = Coeffs<Exec>;

  Impl(const core::BoundaryGrid& g, const PoreMigration& model, const time::BoundaryPoreStepParams& p,
       DeviceTransport transport)
      : grid(g), comm(core::to_mpi_comm(g.communicator())),  // Opaque handle.
        controls(p), law{model.params()}, n(std::size_t(g.nx()) * g.local_ny()),
        layout{g.nx(), g.local_ny(), g.local_y0(), g.ny(), 1 / (g.hx() * g.hx()), 1 / (g.hy() * g.hy())},
        ml(model.params().mobility * model.lambda()), bot(model.psi_eq(p.t_bottom)),
        top(model.psi_eq(p.t_top)), rows(g, 3, transport), temp("joint temperature data", n),
        coef("joint linearization", n), trial_coef("joint residual coefficients", n),
        C("joint capacity", n), sq("joint potential scale", n), phase("joint trial phase", n),
        mob("joint trial mobility", n), m("joint frozen mobility", n),
        dpsi("joint frozen increment", n), dm("joint mobility direction", n),
        A("joint A", n), B("joint B", n), G("joint G", n), D("joint D", n),
        schur("joint Schur mass", n), inv("joint inverse phase", n),
        diagonal("joint Schur diagonal", n), west("joint west faces", n),
        south("joint south faces", n + g.nx()), hp(halo()), hq(halo()), hm(halo()),
        hdm(halo()), hfrozen(halo()), hpsi(halo()), hinc(halo()),
        b(slab()), r(slab()), z(slab()), x(slab()), dir(slab()), ap(slab()),
        f_owned("joint accepted phase", n), psi_owned("joint accepted potential", n),
        T_owned("joint accepted temperature", n), Th_owned("joint temperature history", n) {
    if (p.schur_pc == time::SchurPreconditioner::Spectral) {
      const ExecutionKind exec_kind =
          is_device_exec_v<Exec> ? ExecutionKind::Device : ExecutionKind::Host;
      spectral = std::make_unique<FieldRealTransform>(
          grid, fft::RealBasis::CosineII, fft::RealBasis::SineII, exec_kind, transport);
    }
  }
  ViewT halo() const { return ViewT("joint exchange rows", 2 * std::size_t(grid.nx())); }
  Field<double> slab() const {
    return Field<double>("joint Schur workspace", grid.nx(), grid.local_ny(), 1,
                         is_device_exec_v<Exec> ? FieldResidency::Device : FieldResidency::Host);
  }
  void check(const Field<double>& in, int nz) const {
    FieldAccess::check<Exec>(in);
    if (in.shape3() != std::array{grid.nx(), grid.local_ny(), nz})
      throw std::invalid_argument("wrong joint slab shape");
  }
  void check_io(const Field<double>& in, const Field<double>& out) const {
    core::collective_guard(grid.communicator(), "JointTest6", [&] {
      check(in, 2);
      check(out, 2);
      if (&in == &out || !begun) throw std::invalid_argument("aliased arrays or no accepted state");
      if (!FieldOps::finite(in)) throw std::runtime_error("nonfinite direction or increment");
    });
  }
  void finite_output(const Field<double>& f) const {
    const auto why = core::collective_failure(FieldOps::finite(f), "JointTest6: nonfinite action",
                                              grid.communicator());
    if (!why.empty()) throw std::runtime_error(why);
  }
  void exchange(std::initializer_list<typename PhysicalRows<Exec>::Component> components) {
    rows.exchange(components);
    if (!is_device_exec_v<Exec> || grid.size() > 1) stats.halo_exchanges += 2;
  }
  std::array<double, 2> global_pair(std::array<double, 2> local) const {
    std::array<double, 2> total{};
    MPI_Allreduce(local.data(), total.data(), 2, MPI_DOUBLE, MPI_SUM, comm);
    if (!std::isfinite(total[0]) || !std::isfinite(total[1]))
      throw std::runtime_error("JointTest6: nonfinite packed reduction");
    return total;
  }
  double dot(const Field<double>& a, const Field<double>& b_) const {
    double local = &a == &b_ ? FieldOps::sum_squares(a) : FieldOps::dot(a, b_);
    double total = 0;
    MPI_Allreduce(&local, &total, 1, MPI_DOUBLE, MPI_SUM, comm);
    if (!std::isfinite(total)) throw std::runtime_error("JointTest6: nonfinite inner product");
    return total;
  }
  void apply_z() {
    if (spectral) spectral->apply_inverse_unchecked(r, z, mass_ref, scale_ref);
    else {
      launch<Exec>("Schur Jacobi", n,
                   SchurJacobi<Exec>{FieldAccess::view<Exec>(r, true), diagonal,
                                     FieldAccess::view<Exec>(z, false)});
      FieldAccess::mark_written<Exec>(z);
    }
  }
  void jacobian_action(const Field<double>& v, Field<double>& out, bool scaled) {
    if (!linearized) throw std::logic_error("JointTest6: linearize before Jacobian action");
    ++stats.jacobian_actions;
    const auto in = FieldAccess::view<Exec>(v, true);
    launch<Exec>("joint mobility derivative", n, MobilityDirection<Exec>{in, coef, dm});
    exchange({{in, 0, hp}, {in, n, hq}, {dm, 0, hdm}});
    launch<Exec>("joint Jacobian", n,
                 Jacobian<Exec>{{in, hp}, {in, hq, n}, {dm, hdm}, {m, hfrozen}, {psi_owned, hpsi},
                                {dpsi, hinc}, A, B, G, D, sq, west, south,
                                FieldAccess::view<Exec>(out, false), layout, n, controls.dt, ml,
                                bot, top, scaled});
    FieldAccess::mark_written<Exec>(out);
  }

  core::BoundaryGrid grid;
  MPI_Comm comm;
  time::BoundaryPoreStepParams controls;
  PoreConstitutive law;
  Index n;
  Layout layout;
  double ml, bot, top, mass_ref = 0, scale_ref = 0;
  PhysicalRows<Exec> rows;
  TempsT temp;
  CoeffsT coef, trial_coef;
  ViewT C, sq, phase, mob, m, dpsi, dm, A, B, G, D, schur, inv, diagonal, west, south;
  ViewT hp, hq, hm, hdm, hfrozen, hpsi, hinc;
  Field<double> b, r, z, x, dir, ap;
  ViewT f_owned, psi_owned, T_owned, Th_owned;
  std::unique_ptr<FieldRealTransform> spectral;
  time::JointPoreStats stats;
  bool begun = false, linearized = false;
};
/// \endcond

template <class Exec>
JointPoreOperatorDriver<Exec>::JointPoreOperatorDriver(const core::BoundaryGrid& grid,
    const PoreMigration& model, const time::BoundaryPoreStepParams& p, DeviceTransport transport)
    : impl_(std::make_unique<Impl>(grid, model, p, transport)) {}

template <class Exec>
JointPoreOperatorDriver<Exec>::~JointPoreOperatorDriver() = default;

template <class Exec>
void JointPoreOperatorDriver<Exec>::begin(const Field<double>& f, const Field<double>& psi,
    const Field<double>& T, const Field<double>& Th, double dt) {
  auto& a = *impl_;
  core::collective_guard(a.grid.communicator(), "JointTest6 entry", [&] {
    if (!std::isfinite(dt) || dt <= 0.0) throw std::invalid_argument("invalid dt");
    for (const auto* v : {&f, &psi, &T, &Th}) {
      a.check(*v, 1);
      if (!FieldOps::finite(*v)) throw std::invalid_argument("nonfinite accepted state");
    }
    if (!(extrema<Exec>(FieldAccess::view<Exec>(T, true)).first > 0.0 &&
          extrema<Exec>(FieldAccess::view<Exec>(Th, true)).first > 0.0))
      throw std::invalid_argument("nonpositive temperature or temperature history");
  });
  const Exec exec;
  Kokkos::deep_copy(exec, a.f_owned, FieldAccess::view<Exec>(f, true));
  Kokkos::deep_copy(exec, a.psi_owned, FieldAccess::view<Exec>(psi, true));
  Kokkos::deep_copy(exec, a.T_owned, FieldAccess::view<Exec>(T, true));
  Kokkos::deep_copy(exec, a.Th_owned, FieldAccess::view<Exec>(Th, true));
  a.stats = {};
  a.controls.dt = dt;
  a.linearized = false;
  launch<Exec>("joint entry coefficients", a.n,
               Setup<Exec>{a.f_owned, a.psi_owned, a.T_owned, a.temp, a.C, a.sq, a.law, dt,
                           2 * (a.layout.ix + a.layout.iy)});
  a.exchange({{a.psi_owned, 0, a.hpsi}});
  a.begun = true;
}

template <class Exec>
void JointPoreOperatorDriver<Exec>::residual(const Field<double>& u, Field<double>& out, bool scaled) {
  auto& a = *impl_;
  a.check_io(u, out);
  ++a.stats.residual_evaluations;
  const auto v = FieldAccess::view<Exec>(u, true);
  launch<Exec>("joint trial coefficients", a.n,
               Trial<Exec>{a.f_owned, a.psi_owned, v, a.temp, a.phase, a.mob, a.trial_coef, a.law,
                           a.n, false});
  a.exchange({{a.phase, 0, a.hp}, {a.mob, 0, a.hm}, {v, a.n, a.hq}});
  launch<Exec>("joint residual", a.n,
               Residual<Exec>{{a.phase, a.hp}, {a.psi_owned, a.hpsi}, {v, a.hq, a.n}, {a.mob, a.hm},
                              v, a.C, a.sq, a.T_owned, a.Th_owned, a.trial_coef,
                              FieldAccess::view<Exec>(out, false), a.layout, a.n, a.controls.dt,
                              a.ml, a.bot, a.top, scaled});
  FieldAccess::mark_written<Exec>(out);
  a.finite_output(out);
}

template <class Exec>
void JointPoreOperatorDriver<Exec>::linearize(const Field<double>& u) {
  auto& a = *impl_;
  core::collective_guard(a.grid.communicator(), "JointTest6 linearize", [&] {
    a.check(u, 2);
    if (!a.begun || !FieldOps::finite(u)) throw std::invalid_argument("invalid linearization state");
  });
  a.linearized = false;
  const auto v = FieldAccess::view<Exec>(u, true);
  launch<Exec>("joint frozen coefficients", a.n,
               Trial<Exec>{a.f_owned, a.psi_owned, v, a.temp, a.phase, a.m, a.coef, a.law, a.n,
                           true});
  launch<Exec>("joint local Jacobian", a.n,
               LocalJacobian<Exec>{v, a.C, a.T_owned, a.Th_owned, a.coef, a.A, a.B, a.G, a.D,
                                   a.schur, a.controls.dt});
  launch<Exec>("joint freeze potential delta", a.n, CopyPotential<Exec>{v, a.dpsi, a.n});
  a.exchange({{a.m, 0, a.hfrozen}, {a.dpsi, 0, a.hinc}});
  launch<Exec>("joint frozen faces", a.n,
               FrozenFaces<Exec>{{a.m, a.hfrozen}, a.schur, a.west, a.south, a.diagonal, a.layout});
  LinearizeMetrics metrics{};
  if (a.n > 0) {
    const Exec exec;
    Kokkos::parallel_reduce(
        "joint linearize checks", Range<Exec>(exec, 0, a.n),
        LinearizeCheck<Exec>{a.diagonal, a.schur, a.m, static_cast<bool>(a.spectral)}, metrics);
  }
  if (a.spectral) {
    const double smin_safe = metrics.spectral_ok ? metrics.smin : 0.0;
    const double smax_safe = metrics.spectral_ok ? metrics.smax : 0.0;
    const double mmin_safe = metrics.spectral_ok ? metrics.mmin : 0.0;
    const double mmax_safe = metrics.spectral_ok ? metrics.mmax : 0.0;
    const double packed[6] = {
        metrics.diag_ok ? 1.0 : 0.0, metrics.spectral_ok ? 1.0 : 0.0,
        smin_safe, mmin_safe, -smax_safe, -mmax_safe};
    double reduced[6]{};
    MPI_Allreduce(packed, reduced, 6, MPI_DOUBLE, MPI_MIN, a.comm);
    if (reduced[0] == 0.0) {
      throw std::runtime_error(core::collective_failure(
          metrics.diag_ok, "JointTest6: invalid Schur diagonal", a.grid.communicator()));
    }
    if (reduced[1] == 0.0) {
      throw std::runtime_error(core::collective_failure(
          metrics.spectral_ok, "JointTest6: non-finite spectral Schur data",
          a.grid.communicator()));
    }
    a.mass_ref = 0.5 * (reduced[2] - reduced[4]);
    a.scale_ref = 0.5 * (reduced[3] - reduced[5]);
    if (!std::isfinite(a.mass_ref) || !std::isfinite(a.scale_ref) ||
        a.mass_ref < 0.0 || a.scale_ref < 0.0 ||
        !(a.mass_ref > 0.0 || a.scale_ref > 0.0))
      throw std::runtime_error("JointPoreOperatorDriver: spectral Schur reference is singular");
  } else {
    const auto why = core::collective_failure(metrics.diag_ok,
        "JointTest6: invalid Schur diagonal", a.grid.communicator());
    if (!why.empty()) throw std::runtime_error(why);
  }
  a.linearized = true;
}

template <class Exec>
void JointPoreOperatorDriver<Exec>::jacobian(const Field<double>& v, Field<double>& out, bool scaled) {
  auto& a = *impl_;
  a.check_io(v, out);
  a.jacobian_action(v, out, scaled);
  a.finite_output(out);
}

template <class Exec>
void JointPoreOperatorDriver<Exec>::jacobian_unchecked(const Field<double>& v, Field<double>& out,
                                                       bool scaled) {
  auto& a = *impl_;
  FieldAccess::check<Exec>(v);
  FieldAccess::check<Exec>(out);
  a.jacobian_action(v, out, scaled);
}

template <class Exec>
void JointPoreOperatorDriver<Exec>::precondition(const Field<double>& rhs, Field<double>& out) {
  auto& a = *impl_;
  a.check_io(rhs, out);
  if (!a.linearized) throw std::logic_error("JointTest6: linearize before Schur action");
  ++a.stats.preconditioner_applications;
  const auto v = FieldAccess::view<Exec>(rhs, true);
  launch<Exec>("Schur rhs", a.n,
               SchurRhs<Exec>{v, a.A, a.G, a.sq, a.inv, FieldAccess::view<Exec>(a.b, false), a.n,
                              a.controls.dt});
  FieldAccess::mark_written<Exec>(a.b);
  FieldOps::combine(a.r, a.b, 0);
  FieldOps::fill(a.x, 0);
  a.apply_z();
  FieldOps::combine(a.dir, a.z, 0);
  const auto initial = a.global_pair(FieldOps::dot_pair(a.r, a.r, a.z));
  const double bnorm = std::sqrt(initial[0]);
  double rz = initial[1];
  int used = 0;
  bool converged = false;
  for (int it = 0; it < a.controls.schur_max_iter && bnorm > 0.0; ++it) {
    ++used;
    const auto p = FieldAccess::view<Exec>(a.dir, true);
    a.exchange({{p, 0, a.hq}});
    launch<Exec>("Schur image", a.n,
                 SchurMatrix<Exec>{{p, a.hq}, a.schur, a.west, a.south,
                                   FieldAccess::view<Exec>(a.ap, false), a.layout});
    FieldAccess::mark_written<Exec>(a.ap);
    const double pap = a.dot(a.dir, a.ap);
    if (!(pap > 0.0 && rz > 0.0)) break;
    const double alpha = rz / pap;
    FieldOps::axpy(a.x, alpha, a.dir);
    FieldOps::axpy(a.r, -alpha, a.ap);
    a.apply_z();
    const auto rr_next = a.global_pair(FieldOps::dot_pair(a.r, a.r, a.z));
    if (std::sqrt(rr_next[0]) <= a.controls.schur_rtol * bnorm) {
      converged = true;
      break;
    }
    FieldOps::combine(a.dir, a.z, rr_next[1] / rz);
    rz = rr_next[1];
  }
  a.stats.schur_iterations += static_cast<std::size_t>(used);
  if (bnorm > 0.0 && !converged && used == a.controls.schur_max_iter) ++a.stats.schur_cap_hits;
  launch<Exec>("Schur reconstruct direction", a.n,
               SchurFinish<Exec>{v, a.B, a.inv, FieldAccess::view<Exec>(a.x, true),
                                 FieldAccess::view<Exec>(out, false), a.n, a.controls.dt});
  FieldAccess::mark_written<Exec>(out);
  a.finite_output(out);
}

template <class Exec>
std::pair<double, double> JointPoreOperatorDriver<Exec>::norms(const Field<double>& r) const {
  const auto& a = *impl_;
  if (!a.begun) throw std::logic_error("JointTest6: begin before norms");
  a.check(r, 2);
  std::array<double, 2> local{};
  if (a.n > 0) {
    Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged> output(local.data(), local.size());
    const Exec exec;
    Kokkos::parallel_reduce("joint RMS", Range<Exec>(exec, 0, a.n),
                            RmsPair<Exec>{2, a.n, FieldAccess::view<Exec>(r, true)}, output);
  }
  const auto sum = a.global_pair(local);
  const double count = static_cast<double>(a.grid.nx()) * a.grid.ny();
  return {std::sqrt(sum[0] / count), std::sqrt(sum[1] / count)};
}

template <class Exec>
const time::JointPoreStats& JointPoreOperatorDriver<Exec>::stats() const {
  return impl_->stats;
}

template class JointPoreOperatorDriver<HostExec>;
#ifdef ALOUETTE_HAVE_GPU
template class JointPoreOperatorDriver<DeviceExec>;
#endif
}  // namespace alouette::detail
