// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file ComposedModel.cxx
 * \brief MFEM-style explicit multiphysics model assembly implementation.
 * \author Tommaso Barani
 */
#include "alouette/physics/ComposedModel.h"

#include "../core/ExecSpace.h"
#include "../core/FieldAccess.h"
#include "alouette/core/ScalarExpr.h"
#include "alouette/models/PhysicsIdentity.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <complex>
#include <cstddef>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace alouette {
namespace {

constexpr double kZero = 0.0;
constexpr double kHalf = 0.5;
constexpr double kOne = 1.0;
constexpr double kTwo = 2.0;
constexpr double kThree = 3.0;
constexpr double kSix = 6.0;
constexpr double kTen = 10.0;
constexpr double kMinusFifteen = -15.0;
constexpr double kThirty = 30.0;
constexpr double kQuarter = 0.25;
constexpr double kAutoSentinel = -1.0;
constexpr double kSwitchEps = 1e-30;
constexpr double kMobilityTol = 1e-15;

// ---- string helpers for enums ----------------------------------------------

const char* interpKindName(InterpKind kind) noexcept {
  switch (kind) {
    case InterpKind::Cubic:
      return "cubic";
    case InterpKind::Quintic:
      return "quintic";
    case InterpKind::MultiPhaseSwitch:
      return "multi_phase_switch";
  }
  return "unknown";
}

const char* doubleWellKindName(DoubleWellKind kind) noexcept {
  switch (kind) {
    case DoubleWellKind::ZeroOne:
      return "zero_one";
    case DoubleWellKind::MinusOneOne:
      return "minus_one_one";
  }
  return "unknown";
}

// ---- validation helpers ----------------------------------------------------

void requireNonNegativeFinite(double v, const char* label) {
  if (!std::isfinite(v) || v < kZero) {
    throw std::invalid_argument(std::string(label) +
                                " must be finite and non-negative");
  }
}

void requirePositiveFinite(double v, const char* label) {
  if (!std::isfinite(v) || !(v > kZero)) {
    throw std::invalid_argument(std::string(label) +
                                " must be finite and positive");
  }
}

void requireFinite(double v, const char* label) {
  if (!std::isfinite(v)) {
    throw std::invalid_argument(std::string(label) + " must be finite");
  }
}

bool isAutoOverride(double v) noexcept { return v == kAutoSentinel; }

bool isBuiltinFunction(const std::string& ident) {
  static const std::set<std::string> kBuiltins = {
      "sin", "cos",   "tanh", "exp", "log", "sqrt", "abs", "min",
      "max", "hypot", "clamp", "h3", "h5",  "g",    "mix"};
  return kBuiltins.find(ident) != kBuiltins.end();
}

std::vector<std::string> extractIdentifiers(const std::string& expr) {
  std::vector<std::string> ids;
  std::set<std::string> seen;
  const std::size_t n = expr.size();
  std::size_t i = 0;
  while (i < n) {
    const unsigned char ch = static_cast<unsigned char>(expr[i]);
    if (std::isdigit(ch) ||
        (expr[i] == '.' && i + 1 < n &&
         std::isdigit(static_cast<unsigned char>(expr[i + 1])))) {
      while (i < n &&
             (std::isdigit(static_cast<unsigned char>(expr[i])) ||
              expr[i] == '.')) {
        ++i;
      }
      if (i < n && (expr[i] == 'e' || expr[i] == 'E')) {
        ++i;
        if (i < n && (expr[i] == '+' || expr[i] == '-')) {
          ++i;
        }
        while (i < n && std::isdigit(static_cast<unsigned char>(expr[i]))) {
          ++i;
        }
      }
      continue;
    }
    if (std::isalpha(ch) || expr[i] == '_') {
      const std::size_t start = i;
      while (i < n &&
             (std::isalnum(static_cast<unsigned char>(expr[i])) ||
              expr[i] == '_')) {
        ++i;
      }
      std::string ident = expr.substr(start, i - start);
      std::size_t j = i;
      while (j < n && std::isspace(static_cast<unsigned char>(expr[j]))) {
        ++j;
      }
      const bool is_call = (j < n && expr[j] == '(');
      if (is_call && isBuiltinFunction(ident)) {
        continue;
      }
      if (seen.insert(ident).second) {
        ids.push_back(std::move(ident));
      }
      continue;
    }
    ++i;
  }
  return ids;
}

// ---- device-safe mathematical primitives -----------------------------------

KOKKOS_INLINE_FUNCTION double evalInterp(InterpKind kind, double phi) noexcept {
  if (kind == InterpKind::Cubic) {
    return phi * phi * (kThree - kTwo * phi);
  }
  return phi * phi * phi * (kTen + phi * (kMinusFifteen + kSix * phi));
}

KOKKOS_INLINE_FUNCTION double evalInterpPrime(InterpKind kind,
                                                double phi) noexcept {
  if (kind == InterpKind::Cubic) {
    return kSix * phi * (kOne - phi);
  }
  const double om = kOne - phi;
  return kThirty * phi * phi * om * om;
}

KOKKOS_INLINE_FUNCTION double evalDoubleWell(DoubleWellKind kind,
                                               double phi) noexcept {
  if (kind == DoubleWellKind::ZeroOne) {
    const double om = kOne - phi;
    return phi * phi * om * om;
  }
  const double t = phi * phi - kOne;
  return kQuarter * t * t;
}

KOKKOS_INLINE_FUNCTION double evalDoubleWellPrime(DoubleWellKind kind,
                                                     double phi) noexcept {
  if (kind == DoubleWellKind::ZeroOne) {
    return kTwo * phi * (kOne - phi) * (kOne - kTwo * phi);
  }
  return phi * (phi * phi - kOne);
}

KOKKOS_INLINE_FUNCTION double evalDw01(double phi) noexcept {
  const double om = kOne - phi;
  return phi * phi * om * om;
}

KOKKOS_INLINE_FUNCTION double evalDw01Prime(double phi) noexcept {
  return kTwo * phi * (kOne - phi) * (kOne - kTwo * phi);
}

// ---- trivially-copyable POD kernel descriptors -----------------------------

struct ConstPtrPack {
  const double* ptrs[ComposedModel::kMaxFields]{};
  int count{0};
};

struct MutPtrPack {
  double* ptrs[ComposedModel::kMaxFields]{};
  int count{0};
};

struct ExprBinding {
  CompiledExpr program{};
  int field_idx[CompiledExpr::kMaxVars]{};
  double const_val[CompiledExpr::kMaxVars]{};
  int n_vars{0};

  KOKKOS_INLINE_FUNCTION double evalAt(const ConstPtrPack& u,
                                        std::size_t cell) const noexcept {
    double vars[CompiledExpr::kMaxVars]{};
    for (int v = 0; v < n_vars; ++v) {
      const int fi = field_idx[v];
      vars[v] = (fi >= 0) ? u.ptrs[fi][cell] : const_val[v];
    }
    return program.eval(vars);
  }
};

struct AllenCahnPod {
  int field_idx{0};
  bool frozen{false};
  double mobility{0.0};
  double barrier_W{0.0};
  DoubleWellKind variant{DoubleWellKind::ZeroOne};
};

struct CahnHilliardPod {
  int field_idx{0};
  bool frozen{false};
  double barrier_W{0.0};
  DoubleWellKind variant{DoubleWellKind::ZeroOne};
};

struct GrandPotentialPod {
  int phi_idx[GrandPotentialTerm::kMaxPhases]{};
  bool phi_frozen[GrandPotentialTerm::kMaxPhases]{};
  int n_phi{0};
  int comp_idx{0};
  bool comp_frozen{false};
  ParabolicPhaseSpec phases[GrandPotentialTerm::kMaxPhases]{};
  int n_phases{0};
  double mobility{0.0};
  double phi_mobility{1.0};
  InterpKind interp_kind{InterpKind::Quintic};
  double barrier_W{0.0};
  double D_ref{0.0};
};

struct FluxTransportPod {
  int field_idx{0};
  int phi_idx{0};
  bool field_frozen{false};
  double alpha_a{1.0};
  double alpha_b{1.0};
  InterpKind interp_kind{InterpKind::Cubic};
  double cp{1.0};
  double latent{0.0};
  double A{1.0};
};

struct LatentHeatPod {
  int phi_idx{0};
  int enthalpy_idx{0};
  bool phi_frozen{false};
  double cp{1.0};
  double latent{0.0};
  double T_m{1.0};
  double mobility{1.0};
  InterpKind interp_kind{InterpKind::Cubic};
};

struct ReactionSourcePod {
  int field_idx{0};
  bool field_frozen{false};
  ExprBinding binding{};
};

static_assert(std::is_trivially_copyable_v<ConstPtrPack>);
static_assert(std::is_trivially_copyable_v<MutPtrPack>);
static_assert(std::is_trivially_copyable_v<ExprBinding>);
static_assert(std::is_trivially_copyable_v<AllenCahnPod>);
static_assert(std::is_trivially_copyable_v<CahnHilliardPod>);
static_assert(std::is_trivially_copyable_v<GrandPotentialPod>);
static_assert(std::is_trivially_copyable_v<FluxTransportPod>);
static_assert(std::is_trivially_copyable_v<LatentHeatPod>);
static_assert(std::is_trivially_copyable_v<ReactionSourcePod>);

ExprBinding compileExprBinding(const std::string& expr,
                                 const std::vector<std::string>& deps,
                                 const ComposedContext& ctx,
                                 const std::string& label) {
  std::vector<std::string> var_names = deps;
  if (var_names.empty()) {
    var_names = extractIdentifiers(expr);
  }
  if (var_names.size() > static_cast<std::size_t>(CompiledExpr::kMaxVars)) {
    throw std::invalid_argument(label + ": too many variables (" +
                                std::to_string(var_names.size()) +
                                ", max " +
                                std::to_string(CompiledExpr::kMaxVars) + ")");
  }

  ExprBinding binding{};
  binding.n_vars = static_cast<int>(var_names.size());
  for (int v = 0; v < binding.n_vars; ++v) {
    const std::string& dep = var_names[static_cast<std::size_t>(v)];
    const auto fit = ctx.field_indices.find(dep);
    if (fit != ctx.field_indices.end()) {
      binding.field_idx[v] = fit->second;
      binding.const_val[v] = kZero;
      continue;
    }
    if (ctx.params != nullptr && ctx.params->contains(dep)) {
      const double val = ctx.params->getDouble(dep);
      if (!std::isfinite(val)) {
        throw std::invalid_argument(label + ": parameter '" + dep +
                                    "' is not finite");
      }
      binding.field_idx[v] = -1;
      binding.const_val[v] = val;
      continue;
    }
    throw std::invalid_argument(label + ": unknown dependency '" + dep + "'");
  }

  const ScalarExpr compiled = ScalarExpr::compile(expr, var_names);
  binding.program = compiled.program();
  return binding;
}

// ---- device-safe grand-potential state evaluation --------------------------

struct GPState {
  double mu{0.0};
  double chi{0.0};
  double c_eq{0.0};
  double omega{0.0};
  double bulk{0.0};
};

KOKKOS_INLINE_FUNCTION GPState evalGpPoint(const GrandPotentialPod& gp,
                                             const ConstPtrPack& u,
                                             std::size_t cell) noexcept {
  GPState s{};
  const double c = u.ptrs[gp.comp_idx][cell];

  if (gp.n_phi == 1 && gp.n_phases == 2) {
    const double phi = u.ptrs[gp.phi_idx[0]][cell];
    const double h0 = evalInterp(gp.interp_kind, phi);
    const double h1 = kOne - h0;
    const ParabolicPhaseSpec p0 = gp.phases[0];
    const ParabolicPhaseSpec p1 = gp.phases[1];

    s.c_eq = h0 * p0.c_eq + h1 * p1.c_eq;
    s.chi = h0 * p0.chi + h1 * p1.chi;
    s.mu = (c - s.c_eq) / s.chi;

    const double mu2 = s.mu * s.mu;
    const double w0 = p0.offset - s.mu * p0.c_eq - kHalf * p0.chi * mu2;
    const double w1 = p1.offset - s.mu * p1.c_eq - kHalf * p1.chi * mu2;
    s.omega = h0 * w0 + h1 * w1;

    const double f0 = kHalf * p0.chi * mu2 + p0.offset;
    const double f1 = kHalf * p1.chi * mu2 + p1.offset;
    s.bulk = gp.barrier_W * evalDw01(phi) + h0 * f0 + h1 * f1;
    return s;
  }

  double sum_eta2 = kZero;
  for (int a = 0; a < gp.n_phases; ++a) {
    const double eta = u.ptrs[gp.phi_idx[a]][cell];
    sum_eta2 += eta * eta;
  }
  const double inv_n = kOne / static_cast<double>(gp.n_phases);
  const bool valid_sum = (sum_eta2 > kSwitchEps);

  double barrier = kZero;
  for (int a = 0; a < gp.n_phases; ++a) {
    const double eta = u.ptrs[gp.phi_idx[a]][cell];
    const double ha = valid_sum ? (eta * eta / sum_eta2) : inv_n;
    const ParabolicPhaseSpec pa = gp.phases[a];
    s.c_eq += ha * pa.c_eq;
    s.chi += ha * pa.chi;
    barrier += evalDw01(eta);
  }
  s.mu = (c - s.c_eq) / s.chi;

  const double mu2 = s.mu * s.mu;
  double f_mix = kZero;
  for (int a = 0; a < gp.n_phases; ++a) {
    const double eta = u.ptrs[gp.phi_idx[a]][cell];
    const double ha = valid_sum ? (eta * eta / sum_eta2) : inv_n;
    const ParabolicPhaseSpec pa = gp.phases[a];
    const double wa = pa.offset - s.mu * pa.c_eq - kHalf * pa.chi * mu2;
    const double fa = kHalf * pa.chi * mu2 + pa.offset;
    s.omega += ha * wa;
    f_mix += ha * fa;
  }
  s.bulk = gp.barrier_W * barrier + f_mix;
  return s;
}

// ---- execution-space dispatch helpers --------------------------------------

ExecutionKind executionForResidency(FieldResidency residency) {
  switch (residency) {
    case FieldResidency::Host:
      return ExecutionKind::Host;
    case FieldResidency::Device:
      return ExecutionKind::Device;
  }
  throw std::invalid_argument("ComposedModel: unknown FieldResidency");
}

void checkSameShapeAndResidency(const Field<double>& a,
                                    const Field<double>& b,
                                    const char* caller) {
  if (a.residency() != b.residency()) {
    throw std::invalid_argument(std::string(caller) +
                                ": mixed Host and Device field residencies");
  }
  if (a.shape3() != b.shape3()) {
    throw std::invalid_argument(std::string(caller) +
                                ": field shape mismatch");
  }
}

template <class Exec>
detail::RealView<Exec> copyWavenumbers(
    const std::vector<double>& table, int offset, int count,
    const char* label) {
  if (offset < 0 || count < 0 ||
      static_cast<std::size_t>(offset) + static_cast<std::size_t>(count) >
          table.size()) {
    throw std::out_of_range(
        "ComposedModel: wavenumber slice exceeds SpectralGrid table");
  }
  detail::RealView<Exec> view(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(label)),
      static_cast<std::size_t>(count));
  auto mirror = Kokkos::create_mirror_view(view);
  for (int i = 0; i < count; ++i) {
    mirror(static_cast<std::size_t>(i)) =
        table[static_cast<std::size_t>(offset + i)];
  }
  Kokkos::deep_copy(view, mirror);
  return view;
}

template <class Exec, class Fn>
void runCells(const char* label, std::size_t n, Fn&& fn) {
  if (n == 0) {
    return;
  }
  Kokkos::parallel_for(label, detail::RangePolicy<Exec>(0, n),
                       std::forward<Fn>(fn));
  Exec().fence();
}

template <class Exec>
void fillRealZero(Field<double>& field, std::size_t n) {
  auto view = detail::FieldAccess::view<Exec>(field, false);
  double* ptr = view.data();
  runCells<Exec>("composed_zero_real", n,
                  KOKKOS_LAMBDA(std::size_t idx) { ptr[idx] = kZero; });
  detail::FieldAccess::markWritten<Exec>(field);
}

template <class Exec>
void launchLinearSymbol(Field<std::complex<double>>& L,
                          const SpectralGrid2D& grid, double c2, double c4,
                          bool frozen) {
  const int nx = L.extent(0);
  const int ny = L.extent(1);
  const int nz = L.extent(2);
  const std::size_t total = L.size();
  auto out_span = detail::FieldAccess::complexSpan<Exec>(L, false);
  if (frozen || (c2 == kZero && c4 == kZero)) {
    runCells<Exec>("composed_linear_zero", total,
                    KOKKOS_LAMBDA(std::size_t idx) {
                      out_span.store(idx, Kokkos::complex<double>(kZero, kZero));
                    });
  } else {
    auto d_kx = copyWavenumbers<Exec>(grid.kx, grid.ox0, nx, "ckx");
    auto d_ky = copyWavenumbers<Exec>(grid.ky, grid.oy0, ny, "cky");
    auto d_kz = copyWavenumbers<Exec>(grid.kz, grid.oz0, nz, "ckz");
    const std::size_t unx = static_cast<std::size_t>(nx);
    const std::size_t uny = static_cast<std::size_t>(ny);
    runCells<Exec>(
        "composed_linear_symbol", total, KOKKOS_LAMBDA(std::size_t idx) {
          const std::size_t i = idx % unx;
          const std::size_t j = (idx / unx) % uny;
          const std::size_t k = idx / (unx * uny);
          const double kx = d_kx(i);
          const double ky = d_ky(j);
          const double kz = d_kz(k);
          const double k2 = kx * kx + ky * ky + kz * kz;
          const double val = c2 * k2 + c4 * k2 * k2;
          out_span.store(idx, Kokkos::complex<double>(val, kZero));
        });
  }
  detail::FieldAccess::markWritten<Exec>(L);
}

template <class Exec>
void launchNonlinearSymbol(Field<std::complex<double>>& P,
                             const SpectralGrid2D& grid,
                             NonlinearSymbolKind sk, double mob, bool frozen) {
  const int nx = P.extent(0);
  const int ny = P.extent(1);
  const int nz = P.extent(2);
  const std::size_t total = P.size();
  auto out_span = detail::FieldAccess::complexSpan<Exec>(P, false);
  if (frozen) {
    runCells<Exec>("composed_nonlinear_zero", total,
                    KOKKOS_LAMBDA(std::size_t idx) {
                      out_span.store(idx, Kokkos::complex<double>(kZero, kZero));
                    });
  } else if (sk == NonlinearSymbolKind::Any ||
             sk == NonlinearSymbolKind::One) {
    runCells<Exec>("composed_nonlinear_one", total,
                    KOKKOS_LAMBDA(std::size_t idx) {
                      out_span.store(idx, Kokkos::complex<double>(kOne, kZero));
                    });
  } else {
    const double scale =
        (sk == NonlinearSymbolKind::NegK2) ? (-kOne) : (-mob);
    auto d_kx = copyWavenumbers<Exec>(grid.kx, grid.ox0, nx, "nkx");
    auto d_ky = copyWavenumbers<Exec>(grid.ky, grid.oy0, ny, "nky");
    auto d_kz = copyWavenumbers<Exec>(grid.kz, grid.oz0, nz, "nkz");
    const std::size_t unx = static_cast<std::size_t>(nx);
    const std::size_t uny = static_cast<std::size_t>(ny);
    runCells<Exec>(
        "composed_nonlinear_symbol", total, KOKKOS_LAMBDA(std::size_t idx) {
          const std::size_t i = idx % unx;
          const std::size_t j = (idx / unx) % uny;
          const std::size_t k = idx / (unx * uny);
          const double kx = d_kx(i);
          const double ky = d_ky(j);
          const double kz = d_kz(k);
          const double k2 = kx * kx + ky * ky + kz * kz;
          out_span.store(idx, Kokkos::complex<double>(scale * k2, kZero));
        });
  }
  detail::FieldAccess::markWritten<Exec>(P);
}

template <class Exec>
void launchZeroRhs(const MutPtrPack& n_pack, std::size_t n_cells) {
  runCells<Exec>(
      "composed_rhs_zero", n_cells, KOKKOS_LAMBDA(std::size_t idx) {
        for (int f = 0; f < n_pack.count; ++f) {
          n_pack.ptrs[f][idx] = kZero;
        }
      });
}

template <class Exec>
void launchAcRhs(const ConstPtrPack& u_pack, const MutPtrPack& n_pack,
                   const AllenCahnPod& ac, std::size_t n_cells) {
  runCells<Exec>(
      "composed_ac_rhs", n_cells, KOKKOS_LAMBDA(std::size_t idx) {
        const double phi = u_pack.ptrs[ac.field_idx][idx];
        n_pack.ptrs[ac.field_idx][idx] +=
            -ac.mobility * ac.barrier_W *
            evalDoubleWellPrime(ac.variant, phi);
      });
}

template <class Exec>
void launchChRhs(const ConstPtrPack& u_pack, const MutPtrPack& n_pack,
                   const CahnHilliardPod& ch, std::size_t n_cells) {
  runCells<Exec>(
      "composed_ch_rhs", n_cells, KOKKOS_LAMBDA(std::size_t idx) {
        const double phi = u_pack.ptrs[ch.field_idx][idx];
        n_pack.ptrs[ch.field_idx][idx] +=
            ch.barrier_W * evalDoubleWellPrime(ch.variant, phi);
      });
}

template <class Exec>
void launchGpRhs(const ConstPtrPack& u_pack, const MutPtrPack& n_pack,
                   const GrandPotentialPod& gp, std::size_t n_cells) {
  runCells<Exec>(
      "composed_gp_rhs", n_cells, KOKKOS_LAMBDA(std::size_t idx) {
        const GPState st = evalGpPoint(gp, u_pack, idx);
        const double mu2 = st.mu * st.mu;
        if (gp.n_phi == 1 && gp.n_phases == 2) {
          if (!gp.phi_frozen[0]) {
            const double phi = u_pack.ptrs[gp.phi_idx[0]][idx];
            const double dh0 = evalInterpPrime(gp.interp_kind, phi);
            const double dh1 = -dh0;
            const double w0 = gp.phases[0].offset -
                              st.mu * gp.phases[0].c_eq -
                              kHalf * gp.phases[0].chi * mu2;
            const double w1 = gp.phases[1].offset -
                              st.mu * gp.phases[1].c_eq -
                              kHalf * gp.phases[1].chi * mu2;
            n_pack.ptrs[gp.phi_idx[0]][idx] +=
                -gp.phi_mobility *
                (gp.barrier_W * evalDw01Prime(phi) + dh0 * w0 + dh1 * w1);
          }
        } else {
          double sum_eta2 = kZero;
          for (int a = 0; a < gp.n_phases; ++a) {
            const double eta = u_pack.ptrs[gp.phi_idx[a]][idx];
            sum_eta2 += eta * eta;
          }
          const bool valid_sum = (sum_eta2 > kSwitchEps);
          for (int b = 0; b < gp.n_phases; ++b) {
            if (gp.phi_frozen[b]) {
              continue;
            }
            const double eta_b = u_pack.ptrs[gp.phi_idx[b]][idx];
            const double wb = gp.phases[b].offset -
                              st.mu * gp.phases[b].c_eq -
                              kHalf * gp.phases[b].chi * mu2;
            const double d_interp =
                valid_sum ? ((kTwo * eta_b / sum_eta2) * (wb - st.omega))
                          : kZero;
            n_pack.ptrs[gp.phi_idx[b]][idx] +=
                -gp.phi_mobility *
                (gp.barrier_W * evalDw01Prime(eta_b) + d_interp);
          }
        }
        if (!gp.comp_frozen) {
          const double c = u_pack.ptrs[gp.comp_idx][idx];
          n_pack.ptrs[gp.comp_idx][idx] += gp.mobility * st.mu - gp.D_ref * c;
        }
      });
}

template <class Exec>
void launchLatentRhs(const ConstPtrPack& u_pack, const MutPtrPack& n_pack,
                       const LatentHeatPod& lh, std::size_t n_cells) {
  runCells<Exec>(
      "composed_latent_rhs", n_cells, KOKKOS_LAMBDA(std::size_t idx) {
        const double phi = u_pack.ptrs[lh.phi_idx][idx];
        const double H = u_pack.ptrs[lh.enthalpy_idx][idx];
        const double h = evalInterp(lh.interp_kind, phi);
        const double hp = evalInterpPrime(lh.interp_kind, phi);
        const double T = (H + lh.latent * h) / lh.cp;
        n_pack.ptrs[lh.phi_idx][idx] +=
            -lh.mobility * (lh.latent / lh.T_m) * (T - lh.T_m) * hp;
      });
}

template <class Exec>
void launchReactionRhs(const ConstPtrPack& u_pack, const MutPtrPack& n_pack,
                         const ReactionSourcePod& rx, std::size_t n_cells) {
  runCells<Exec>(
      "composed_reaction_rhs", n_cells, KOKKOS_LAMBDA(std::size_t idx) {
        n_pack.ptrs[rx.field_idx][idx] += rx.binding.evalAt(u_pack, idx);
      });
}

template <class Exec>
void launchFluxRefRhs(const MutPtrPack& n_pack, int field_idx, double A,
                         const double* lap_ptr, std::size_t n_cells) {
  runCells<Exec>(
      "composed_flux_ref_rhs", n_cells, KOKKOS_LAMBDA(std::size_t idx) {
        n_pack.ptrs[field_idx][idx] += -A * lap_ptr[idx];
      });
}

template <class Exec>
void launchFluxDensity(const ConstPtrPack& u_pack, const FluxTransportPod& ft,
                         const double* gf_ptr, const double* gp_ptr,
                         double* j_ptr, std::size_t n_cells) {
  runCells<Exec>(
      "composed_flux_density", n_cells, KOKKOS_LAMBDA(std::size_t idx) {
        const double phi = u_pack.ptrs[ft.phi_idx][idx];
        const double h = evalInterp(ft.interp_kind, phi);
        const double hp = evalInterpPrime(ft.interp_kind, phi);
        const double alpha = h * ft.alpha_a + (kOne - h) * ft.alpha_b;
        const double gT = (gf_ptr[idx] + ft.latent * hp * gp_ptr[idx]) / ft.cp;
        j_ptr[idx] += alpha * gT;
      });
}

template <class Exec>
void launchZeroBuf(double* out_ptr, std::size_t n_cells) {
  runCells<Exec>("composed_bulk_zero", n_cells,
                  KOKKOS_LAMBDA(std::size_t idx) { out_ptr[idx] = kZero; });
}

template <class Exec>
void launchAcBulk(const ConstPtrPack& u_pack, double* out_ptr,
                    const AllenCahnPod& ac, std::size_t n_cells) {
  runCells<Exec>(
      "composed_ac_bulk", n_cells, KOKKOS_LAMBDA(std::size_t idx) {
        const double phi = u_pack.ptrs[ac.field_idx][idx];
        out_ptr[idx] += ac.barrier_W * evalDoubleWell(ac.variant, phi);
      });
}

template <class Exec>
void launchChBulk(const ConstPtrPack& u_pack, double* out_ptr,
                    const CahnHilliardPod& ch, std::size_t n_cells) {
  runCells<Exec>(
      "composed_ch_bulk", n_cells, KOKKOS_LAMBDA(std::size_t idx) {
        const double phi = u_pack.ptrs[ch.field_idx][idx];
        out_ptr[idx] += ch.barrier_W * evalDoubleWell(ch.variant, phi);
      });
}

template <class Exec>
void launchGpBulk(const ConstPtrPack& u_pack, double* out_ptr,
                    const GrandPotentialPod& gp, std::size_t n_cells) {
  runCells<Exec>(
      "composed_gp_bulk", n_cells, KOKKOS_LAMBDA(std::size_t idx) {
        const GPState st = evalGpPoint(gp, u_pack, idx);
        out_ptr[idx] += st.bulk;
      });
}

template <class Exec>
void launchLatentBulk(const ConstPtrPack& u_pack, double* out_ptr,
                        const LatentHeatPod& lh, std::size_t n_cells) {
  runCells<Exec>(
      "composed_latent_bulk", n_cells, KOKKOS_LAMBDA(std::size_t idx) {
        const double phi = u_pack.ptrs[lh.phi_idx][idx];
        const double H = u_pack.ptrs[lh.enthalpy_idx][idx];
        const double h = evalInterp(lh.interp_kind, phi);
        const double T = (H + lh.latent * h) / lh.cp;
        out_ptr[idx] += (lh.latent / lh.T_m) * (T - lh.T_m) * h;
      });
}

template <class Exec>
void launchDerivedExpr(const ConstPtrPack& u_pack, double* out_ptr,
                         const ExprBinding& binding, std::size_t n_cells) {
  runCells<Exec>(
      "composed_derived_expr", n_cells, KOKKOS_LAMBDA(std::size_t idx) {
        out_ptr[idx] = binding.evalAt(u_pack, idx);
      });
}

template <class Exec>
void launchGpDerived(const ConstPtrPack& u_pack, double* out_ptr,
                       const GrandPotentialPod& gp, int which,
                       std::size_t n_cells) {
  runCells<Exec>(
      "composed_gp_derived", n_cells, KOKKOS_LAMBDA(std::size_t idx) {
        const GPState st = evalGpPoint(gp, u_pack, idx);
        out_ptr[idx] = (which == 0)   ? st.mu
                       : (which == 1) ? st.chi
                       : (which == 2) ? st.c_eq
                                      : st.omega;
      });
}

template <class Exec>
void launchThermalDerived(const ConstPtrPack& u_pack, double* out_ptr,
                            const FluxTransportPod& ft, bool want_T,
                            std::size_t n_cells) {
  runCells<Exec>(
      "composed_thermal_derived", n_cells, KOKKOS_LAMBDA(std::size_t idx) {
        const double phi = u_pack.ptrs[ft.phi_idx][idx];
        const double h = evalInterp(ft.interp_kind, phi);
        if (want_T) {
          const double H = u_pack.ptrs[ft.field_idx][idx];
          out_ptr[idx] = (H + ft.latent * h) / ft.cp;
        } else {
          out_ptr[idx] = h * ft.alpha_a + (kOne - h) * ft.alpha_b;
        }
      });
}

std::string resolveInterpPhaseField(const std::string& target, int field_idx,
                                       const ComposedContext& ctx) {
  if (ctx.field_indices.find(target) != ctx.field_indices.end()) {
    return target;
  }
  for (const auto& d : ctx.derived) {
    if (d.name != target) {
      continue;
    }
    std::vector<std::string> field_deps;
    std::vector<std::string> source_deps =
        d.deps.empty() ? extractIdentifiers(d.expr) : d.deps;
    for (const auto& dep : source_deps) {
      const auto it = ctx.field_indices.find(dep);
      if (it != ctx.field_indices.end() && it->second != field_idx) {
        if (std::find(field_deps.begin(), field_deps.end(), dep) ==
            field_deps.end()) {
          field_deps.push_back(dep);
        }
      }
    }
    if (field_deps.size() == 1) {
      return field_deps.front();
    }
    throw std::invalid_argument(
        "FluxTransportTerm: derived field '" + target +
        "' must reference exactly one phase field distinct from the "
        "transported field");
  }
  throw std::invalid_argument(
      "FluxTransportTerm: unknown field or derived name '" + target + "'");
}

}  // namespace

// ============================================================================
// ComposedContext
// ============================================================================

int ComposedContext::requireField(const std::string& field_name) const {
  const auto it = field_indices.find(field_name);
  if (it == field_indices.end()) {
    throw std::invalid_argument("ComposedModel: unknown field '" + field_name +
                                "'");
  }
  return it->second;
}

// ============================================================================
// AllenCahnTerm
// ============================================================================

AllenCahnTerm::AllenCahnTerm(std::string field, double mobility, double kappa,
                             double double_well_W, DoubleWellKind variant)
    : field_(std::move(field)),
      mobility_(mobility),
      kappa_(kappa),
      barrier_W_(double_well_W),
      variant_(variant) {
  if (field_.empty()) {
    throw std::invalid_argument("AllenCahnTerm: field name must not be empty");
  }
  requireNonNegativeFinite(mobility_, "AllenCahnTerm: mobility");
  requireNonNegativeFinite(kappa_, "AllenCahnTerm: kappa");
  requireNonNegativeFinite(barrier_W_, "AllenCahnTerm: double_well_W");
}

std::string AllenCahnTerm::termKind() const { return "allen_cahn"; }

void AllenCahnTerm::resolve(const ComposedContext& ctx) {
  field_idx_ = ctx.requireField(field_);
  if (ctx.fields[static_cast<std::size_t>(field_idx_)].conserved) {
    throw std::invalid_argument("AllenCahnTerm: field '" + field_ +
                                "' must be non-conserved");
  }
}

double AllenCahnTerm::linearCoeffK2(int field) const {
  return (field == field_idx_) ? (-mobility_ * kappa_) : kZero;
}

NonlinearSymbolKind AllenCahnTerm::nonlinearSymbolKind(
    int field, double& mobility_out) const {
  mobility_out = kZero;
  return (field == field_idx_) ? NonlinearSymbolKind::One
                               : NonlinearSymbolKind::Any;
}

double AllenCahnTerm::gradientCoeffHint(int field) const {
  return (field == field_idx_) ? kappa_ : kZero;
}

std::string AllenCahnTerm::toJson() const {
  return nlohmann::json{{"kind", termKind()},
                        {"field", field_},
                        {"mobility", mobility_},
                        {"kappa", kappa_},
                        {"double_well_W", barrier_W_},
                        {"variant", doubleWellKindName(variant_)}}
      .dump();
}

// ============================================================================
// CahnHilliardTerm
// ============================================================================

CahnHilliardTerm::CahnHilliardTerm(std::string field, double mobility,
                                   double kappa, double double_well_W,
                                   DoubleWellKind variant)
    : field_(std::move(field)),
      mobility_(mobility),
      kappa_(kappa),
      barrier_W_(double_well_W),
      variant_(variant) {
  if (field_.empty()) {
    throw std::invalid_argument(
        "CahnHilliardTerm: field name must not be empty");
  }
  requireNonNegativeFinite(mobility_, "CahnHilliardTerm: mobility");
  requireNonNegativeFinite(kappa_, "CahnHilliardTerm: kappa");
  requireNonNegativeFinite(barrier_W_, "CahnHilliardTerm: double_well_W");
}

std::string CahnHilliardTerm::termKind() const { return "cahn_hilliard"; }

void CahnHilliardTerm::resolve(const ComposedContext& ctx) {
  field_idx_ = ctx.requireField(field_);
  if (!ctx.fields[static_cast<std::size_t>(field_idx_)].conserved) {
    throw std::invalid_argument("CahnHilliardTerm: field '" + field_ +
                                "' must be conserved");
  }
}

double CahnHilliardTerm::linearCoeffK4(int field) const {
  return (field == field_idx_) ? (-mobility_ * kappa_) : kZero;
}

NonlinearSymbolKind CahnHilliardTerm::nonlinearSymbolKind(
    int field, double& mobility_out) const {
  if (field == field_idx_) {
    mobility_out = mobility_;
    return NonlinearSymbolKind::NegMK2;
  }
  mobility_out = kZero;
  return NonlinearSymbolKind::Any;
}

double CahnHilliardTerm::gradientCoeffHint(int field) const {
  return (field == field_idx_) ? kappa_ : kZero;
}

std::string CahnHilliardTerm::toJson() const {
  return nlohmann::json{{"kind", termKind()},
                        {"field", field_},
                        {"mobility", mobility_},
                        {"kappa", kappa_},
                        {"double_well_W", barrier_W_},
                        {"variant", doubleWellKindName(variant_)}}
      .dump();
}

// ============================================================================
// GrandPotentialTerm
// ============================================================================

GrandPotentialTerm::GrandPotentialTerm(std::string phi_field,
                                       std::string comp_field,
                                       std::vector<ParabolicPhaseSpec> phases,
                                       double mobility, InterpKind interp_kind,
                                       double barrier_W, double kappa,
                                       double D_ref_override,
                                       double phi_mobility)
    : phi_fields_{std::move(phi_field)},
      comp_field_(std::move(comp_field)),
      phases_(std::move(phases)),
      mobility_(mobility),
      phi_mobility_(phi_mobility),
      interp_kind_(interp_kind),
      barrier_W_(barrier_W),
      kappa_(kappa),
      D_ref_override_(D_ref_override) {
  validateConstruction();
}

GrandPotentialTerm::GrandPotentialTerm(std::vector<std::string> phi_fields,
                                       std::string comp_field,
                                       std::vector<ParabolicPhaseSpec> phases,
                                       double mobility, InterpKind interp_kind,
                                       double barrier_W, double kappa,
                                       double D_ref_override,
                                       double phi_mobility)
    : phi_fields_(std::move(phi_fields)),
      comp_field_(std::move(comp_field)),
      phases_(std::move(phases)),
      mobility_(mobility),
      phi_mobility_(phi_mobility),
      interp_kind_(interp_kind),
      barrier_W_(barrier_W),
      kappa_(kappa),
      D_ref_override_(D_ref_override) {
  validateConstruction();
}

void GrandPotentialTerm::validateConstruction() {
  if (phi_fields_.empty()) {
    throw std::invalid_argument(
        "GrandPotentialTerm: at least one order-parameter field is required");
  }
  if (comp_field_.empty()) {
    throw std::invalid_argument(
        "GrandPotentialTerm: composition field name must not be empty");
  }
  if (phases_.size() < 2 ||
      phases_.size() > static_cast<std::size_t>(kMaxPhases)) {
    throw std::invalid_argument(
        "GrandPotentialTerm: number of phases must be in [2, " +
        std::to_string(kMaxPhases) + "]");
  }
  std::set<std::string> seen;
  for (const auto& name : phi_fields_) {
    if (name.empty()) {
      throw std::invalid_argument(
          "GrandPotentialTerm: order-parameter field name must not be empty");
    }
    if (!seen.insert(name).second) {
      throw std::invalid_argument(
          "GrandPotentialTerm: duplicate order-parameter field '" + name +
          "'");
    }
    if (name == comp_field_) {
      throw std::invalid_argument(
          "GrandPotentialTerm: composition field '" + comp_field_ +
          "' must be distinct from order-parameter fields");
    }
  }
  if (phi_fields_.size() == 1) {
    if (phases_.size() != 2) {
      throw std::invalid_argument(
          "GrandPotentialTerm: single order parameter supports exactly 2 "
          "phases");
    }
    if (interp_kind_ == InterpKind::MultiPhaseSwitch) {
      throw std::invalid_argument(
          "GrandPotentialTerm: MultiPhaseSwitch requires at least 2 "
          "order-parameter fields");
    }
  } else {
    if (phi_fields_.size() != phases_.size()) {
      throw std::invalid_argument(
          "GrandPotentialTerm: multi-OP field count must match phase count");
    }
    if (interp_kind_ != InterpKind::MultiPhaseSwitch) {
      throw std::invalid_argument(
          "GrandPotentialTerm: multi-OP formulation requires "
          "InterpKind::MultiPhaseSwitch");
    }
  }

  requireNonNegativeFinite(mobility_, "GrandPotentialTerm: mobility");
  requireNonNegativeFinite(phi_mobility_,
                              "GrandPotentialTerm: phiMobility");
  requireNonNegativeFinite(barrier_W_, "GrandPotentialTerm: barrier_W");
  requireNonNegativeFinite(kappa_, "GrandPotentialTerm: kappa");
  requireFinite(D_ref_override_, "GrandPotentialTerm: D_ref_override");
  if (!isAutoOverride(D_ref_override_) && D_ref_override_ < kZero) {
    throw std::invalid_argument(
        "GrandPotentialTerm: D_ref_override must be -1.0 (auto) or >= 0");
  }

  double min_chi = phases_[0].chi;
  for (std::size_t a = 0; a < phases_.size(); ++a) {
    requirePositiveFinite(phases_[a].chi, "GrandPotentialTerm: phase chi");
    requireFinite(phases_[a].c_eq, "GrandPotentialTerm: phase c_eq");
    requireFinite(phases_[a].offset, "GrandPotentialTerm: phase offset");
    min_chi = std::min(min_chi, phases_[a].chi);
  }
  D_ref_ = isAutoOverride(D_ref_override_) ? (mobility_ / min_chi)
                                             : D_ref_override_;
  requireFinite(D_ref_, "GrandPotentialTerm: resolved D_ref");
}

std::string GrandPotentialTerm::termKind() const { return "grandPotential"; }

void GrandPotentialTerm::resolve(const ComposedContext& ctx) {
  phi_indices_.clear();
  phi_indices_.reserve(phi_fields_.size());
  for (const auto& name : phi_fields_) {
    const int idx = ctx.requireField(name);
    if (ctx.fields[static_cast<std::size_t>(idx)].conserved) {
      throw std::invalid_argument("GrandPotentialTerm: order parameter '" +
                                  name + "' must be non-conserved");
    }
    phi_indices_.push_back(idx);
  }
  comp_idx_ = ctx.requireField(comp_field_);
  if (!ctx.fields[static_cast<std::size_t>(comp_idx_)].conserved) {
    throw std::invalid_argument("GrandPotentialTerm: composition field '" +
                                comp_field_ + "' must be conserved");
  }
}

double GrandPotentialTerm::linearCoeffK2(int field) const {
  if (field == comp_idx_) {
    return -D_ref_;
  }
  for (int idx : phi_indices_) {
    if (field == idx) {
      return -phi_mobility_ * kappa_;
    }
  }
  return kZero;
}

NonlinearSymbolKind GrandPotentialTerm::nonlinearSymbolKind(
    int field, double& mobility_out) const {
  mobility_out = kZero;
  if (field == comp_idx_) {
    return NonlinearSymbolKind::NegK2;
  }
  for (int idx : phi_indices_) {
    if (field == idx) {
      return NonlinearSymbolKind::One;
    }
  }
  return NonlinearSymbolKind::Any;
}

double GrandPotentialTerm::gradientCoeffHint(int field) const {
  for (int idx : phi_indices_) {
    if (field == idx) {
      return kappa_;
    }
  }
  return kZero;
}

std::string GrandPotentialTerm::toJson() const {
  nlohmann::json phases_json = nlohmann::json::array();
  for (const auto& p : phases_) {
    phases_json.push_back(
        {{"chi", p.chi}, {"c_eq", p.c_eq}, {"offset", p.offset}});
  }
  return nlohmann::json{{"kind", termKind()},
                        {"phiFields", phi_fields_},
                        {"compField", comp_field_},
                        {"phases", phases_json},
                        {"mobility", mobility_},
                        {"phiMobility", phi_mobility_},
                        {"interpKind", interpKindName(interp_kind_)},
                        {"barrier_W", barrier_W_},
                        {"kappa", kappa_},
                        {"D_ref_override", D_ref_override_},
                        {"D_ref", D_ref_}}
      .dump();
}

// ============================================================================
// FluxTransportTerm
// ============================================================================

FluxTransportTerm::FluxTransportTerm(std::string field,
                                     std::string temp_field_or_derived,
                                     double alpha_a, double alpha_b,
                                     InterpKind interp_kind, double cp,
                                     double latent, double ref_diffusivity)
    : field_(std::move(field)),
      temp_field_or_derived_(std::move(temp_field_or_derived)),
      alpha_a_(alpha_a),
      alpha_b_(alpha_b),
      interp_kind_(interp_kind),
      cp_(cp),
      latent_(latent),
      ref_diffusivity_override_(ref_diffusivity) {
  if (field_.empty()) {
    throw std::invalid_argument(
        "FluxTransportTerm: field name must not be empty");
  }
  if (temp_field_or_derived_.empty()) {
    throw std::invalid_argument(
        "FluxTransportTerm: tempFieldOrDerived must not be empty");
  }
  if (interp_kind_ == InterpKind::MultiPhaseSwitch) {
    throw std::invalid_argument(
        "FluxTransportTerm: MultiPhaseSwitch is not supported; use Cubic or "
        "Quintic");
  }
  requireNonNegativeFinite(alpha_a_, "FluxTransportTerm: alphaA");
  requireNonNegativeFinite(alpha_b_, "FluxTransportTerm: alphaB");
  requirePositiveFinite(cp_, "FluxTransportTerm: cp");
  requireFinite(latent_, "FluxTransportTerm: latent");
  requireFinite(ref_diffusivity_override_,
                 "FluxTransportTerm: refDiffusivity");
  if (!isAutoOverride(ref_diffusivity_override_) &&
      ref_diffusivity_override_ < kZero) {
    throw std::invalid_argument(
        "FluxTransportTerm: refDiffusivity must be -1.0 (auto) or >= 0");
  }
  A_ = isAutoOverride(ref_diffusivity_override_)
           ? (kHalf * (alpha_a_ + alpha_b_) / cp_)
           : ref_diffusivity_override_;
  requireFinite(A_, "FluxTransportTerm: resolved reference diffusivity");
}

std::string FluxTransportTerm::termKind() const { return "flux_transport"; }

void FluxTransportTerm::resolve(const ComposedContext& ctx) {
  field_idx_ = ctx.requireField(field_);
  const std::string phi_name =
      resolveInterpPhaseField(temp_field_or_derived_, field_idx_, ctx);
  phi_idx_ = ctx.requireField(phi_name);
}

FieldCapabilities FluxTransportTerm::fieldCapabilitiesContrib(
    int field) const {
  FieldCapabilities c{};
  if (field == field_idx_) {
    c.needs_gradient = true;
    c.needs_laplacian = true;
    c.has_flux = true;
  } else if (field == phi_idx_) {
    c.needs_gradient = true;
    c.needs_laplacian = true;
  }
  return c;
}

double FluxTransportTerm::linearCoeffK2(int field) const {
  return (field == field_idx_) ? (-A_) : kZero;
}

NonlinearSymbolKind FluxTransportTerm::nonlinearSymbolKind(
    int field, double& mobility_out) const {
  mobility_out = kZero;
  return (field == field_idx_) ? NonlinearSymbolKind::One
                               : NonlinearSymbolKind::Any;
}

std::string FluxTransportTerm::toJson() const {
  return nlohmann::json{{"kind", termKind()},
                        {"field", field_},
                        {"tempFieldOrDerived", temp_field_or_derived_},
                        {"alphaA", alpha_a_},
                        {"alphaB", alpha_b_},
                        {"interpKind", interpKindName(interp_kind_)},
                        {"cp", cp_},
                        {"latent", latent_},
                        {"ref_diffusivity_override", ref_diffusivity_override_},
                        {"refDiffusivity", A_}}
      .dump();
}

// ============================================================================
// LatentHeatSourceTerm
// ============================================================================

LatentHeatSourceTerm::LatentHeatSourceTerm(std::string phi_field,
                                           std::string enthalpy_field,
                                           double cp, double latent, double T_m,
                                           double mobility,
                                           InterpKind interp_kind)
    : phi_field_(std::move(phi_field)),
      enthalpy_field_(std::move(enthalpy_field)),
      cp_(cp),
      latent_(latent),
      T_m_(T_m),
      mobility_(mobility),
      interp_kind_(interp_kind) {
  if (phi_field_.empty() || enthalpy_field_.empty()) {
    throw std::invalid_argument(
        "LatentHeatSourceTerm: field names must not be empty");
  }
  if (phi_field_ == enthalpy_field_) {
    throw std::invalid_argument(
        "LatentHeatSourceTerm: phiField and enthalpyField must be distinct");
  }
  if (interp_kind_ == InterpKind::MultiPhaseSwitch) {
    throw std::invalid_argument(
        "LatentHeatSourceTerm: MultiPhaseSwitch is not supported; use Cubic or "
        "Quintic");
  }
  requirePositiveFinite(cp_, "LatentHeatSourceTerm: cp");
  requirePositiveFinite(T_m_, "LatentHeatSourceTerm: T_m");
  requireNonNegativeFinite(mobility_, "LatentHeatSourceTerm: mobility");
  requireFinite(latent_, "LatentHeatSourceTerm: latent");
}

std::string LatentHeatSourceTerm::termKind() const {
  return "latent_heat_source";
}

void LatentHeatSourceTerm::resolve(const ComposedContext& ctx) {
  phi_idx_ = ctx.requireField(phi_field_);
  enthalpy_idx_ = ctx.requireField(enthalpy_field_);
}

std::string LatentHeatSourceTerm::toJson() const {
  return nlohmann::json{{"kind", termKind()},
                        {"phiField", phi_field_},
                        {"enthalpyField", enthalpy_field_},
                        {"cp", cp_},
                        {"latent", latent_},
                        {"T_m", T_m_},
                        {"mobility", mobility_},
                        {"interpKind", interpKindName(interp_kind_)}}
      .dump();
}

// ============================================================================
// ReactionSourceTerm
// ============================================================================

ReactionSourceTerm::ReactionSourceTerm(std::string field, std::string expr,
                                       std::vector<std::string> deps)
    : field_(std::move(field)), expr_(std::move(expr)), deps_(std::move(deps)) {
  if (field_.empty()) {
    throw std::invalid_argument(
        "ReactionSourceTerm: field name must not be empty");
  }
  if (expr_.empty()) {
    throw std::invalid_argument(
        "ReactionSourceTerm: expression must not be empty");
  }
}

std::string ReactionSourceTerm::termKind() const { return "reaction_source"; }

void ReactionSourceTerm::resolve(const ComposedContext& ctx) {
  field_idx_ = ctx.requireField(field_);
  (void)compileExprBinding(expr_, deps_, ctx, "ReactionSourceTerm");
}

std::string ReactionSourceTerm::toJson() const {
  return nlohmann::json{{"kind", termKind()},
                        {"field", field_},
                        {"expr", expr_},
                        {"deps", deps_}}
      .dump();
}

// ============================================================================
// ComposedModel::Impl
// ============================================================================

/// \cond INTERNAL
struct ComposedModel::Impl {
  struct CompiledDerived {
    std::string name;
    std::string expr;
    std::vector<std::string> deps;
    ExprBinding binding{};
  };

  std::vector<AllenCahnPod> ac_terms;
  std::vector<CahnHilliardPod> ch_terms;
  std::vector<GrandPotentialPod> gp_terms;
  std::vector<FluxTransportPod> flux_terms;
  std::vector<LatentHeatPod> latent_terms;
  std::vector<ReactionSourcePod> reaction_terms;
  std::vector<const EquationTerm*> custom_terms;
  std::vector<CompiledDerived> derived;

  template <class Exec>
  void runExplicitRhs(const ConstFields& u, const FieldDerivatives* d,
                        const Fields& N, int n_fields, std::size_t n_cells,
                        bool has_grad) const {
    std::vector<detail::ConstRealView<Exec>> u_views;
    std::vector<detail::RealView<Exec>> n_views;
    u_views.reserve(static_cast<std::size_t>(n_fields));
    n_views.reserve(static_cast<std::size_t>(n_fields));
    ConstPtrPack u_pack{};
    MutPtrPack n_pack{};
    u_pack.count = n_fields;
    n_pack.count = n_fields;
    for (int f = 0; f < n_fields; ++f) {
      u_views.push_back(detail::FieldAccess::view<Exec>(
          u[static_cast<std::size_t>(f)].get(), true));
      n_views.push_back(detail::FieldAccess::view<Exec>(
          N[static_cast<std::size_t>(f)].get(), false));
      u_pack.ptrs[f] = u_views.back().data();
      n_pack.ptrs[f] = n_views.back().data();
    }

    launchZeroRhs<Exec>(n_pack, n_cells);

    for (const auto& ac : ac_terms) {
      if (ac.frozen) {
        continue;
      }
      launchAcRhs<Exec>(u_pack, n_pack, ac, n_cells);
    }

    for (const auto& ch : ch_terms) {
      if (ch.frozen) {
        continue;
      }
      launchChRhs<Exec>(u_pack, n_pack, ch, n_cells);
    }

    for (const auto& gp : gp_terms) {
      launchGpRhs<Exec>(u_pack, n_pack, gp, n_cells);
    }

    for (const auto& lh : latent_terms) {
      if (lh.phi_frozen) {
        continue;
      }
      launchLatentRhs<Exec>(u_pack, n_pack, lh, n_cells);
    }

    for (const auto& rx : reaction_terms) {
      if (rx.field_frozen) {
        continue;
      }
      launchReactionRhs<Exec>(u_pack, n_pack, rx, n_cells);
    }

    if (has_grad && !flux_terms.empty()) {
      if (d == nullptr) {
        throw std::logic_error(
            "ComposedModel::explicitRhs: missing FieldDerivatives for "
            "flux_transport term");
      }
      for (const auto& ft : flux_terms) {
        if (ft.field_frozen) {
          continue;
        }
        const Field<double>& lap_field = d->laplacian(ft.field_idx);
        checkSameShapeAndResidency(
            N[static_cast<std::size_t>(ft.field_idx)].get(), lap_field,
            "ComposedModel::explicitRhs");
        auto lap_view =
            detail::FieldAccess::view<Exec>(lap_field, true);
        launchFluxRefRhs<Exec>(n_pack, ft.field_idx, ft.A,
                                  lap_view.data(), n_cells);
      }
    }

    for (int f = 0; f < n_fields; ++f) {
      detail::FieldAccess::markWritten<Exec>(
          N[static_cast<std::size_t>(f)].get());
    }

    if (!custom_terms.empty()) {
      if constexpr (!detail::is_device_exec_v<Exec>) {
        FieldDerivatives empty{};
        const FieldDerivatives& dref = (d != nullptr) ? *d : empty;
        for (const auto* term : custom_terms) {
          term->addExplicitRhs(u, dref, N);
        }
      } else {
        throw std::invalid_argument(
            "ComposedModel::explicitRhs: custom EquationTerm subclasses are "
            "Host-only");
      }
    }
  }

  template <class Exec>
  void runFluxDensity(const ConstFields& u, const FieldDerivatives& d,
                        Fields& J, const std::vector<FieldCapabilities>& caps,
                        int n_fields, std::size_t n_cells) const {
    const int dim = d.dim;
    std::vector<detail::ConstRealView<Exec>> u_views;
    u_views.reserve(static_cast<std::size_t>(n_fields));
    ConstPtrPack u_pack{};
    u_pack.count = n_fields;
    for (int f = 0; f < n_fields; ++f) {
      u_views.push_back(detail::FieldAccess::view<Exec>(
          u[static_cast<std::size_t>(f)].get(), true));
      u_pack.ptrs[f] = u_views.back().data();
    }

    for (int f = 0; f < n_fields; ++f) {
      if (!caps[static_cast<std::size_t>(f)].has_flux ||
          caps[static_cast<std::size_t>(f)].frozen) {
        continue;
      }
      for (int c = 0; c < dim; ++c) {
        Field<double>& jc =
            J[static_cast<std::size_t>(f * dim + c)].get();
        fillRealZero<Exec>(jc, n_cells);
      }
    }

    for (const auto& ft : flux_terms) {
      if (ft.field_frozen) {
        continue;
      }
      for (int c = 0; c < dim; ++c) {
        const Field<double>& g_field = d.d(ft.field_idx, c);
        const Field<double>& g_phi = d.d(ft.phi_idx, c);
        Field<double>& jc =
            J[static_cast<std::size_t>(ft.field_idx * dim + c)].get();
        checkSameShapeAndResidency(u[0].get(), g_field,
                                       "ComposedModel::fluxDensity");
        checkSameShapeAndResidency(u[0].get(), g_phi,
                                       "ComposedModel::fluxDensity");
        checkSameShapeAndResidency(u[0].get(), jc,
                                       "ComposedModel::fluxDensity");
        auto gf_view = detail::FieldAccess::view<Exec>(g_field, true);
        auto gp_view = detail::FieldAccess::view<Exec>(g_phi, true);
        auto j_view = detail::FieldAccess::view<Exec>(jc, true);
        launchFluxDensity<Exec>(u_pack, ft, gf_view.data(),
                                  gp_view.data(), j_view.data(), n_cells);
        detail::FieldAccess::markWritten<Exec>(jc);
      }
    }

    if (!custom_terms.empty()) {
      if constexpr (!detail::is_device_exec_v<Exec>) {
        for (const auto* term : custom_terms) {
          term->addFluxDensity(u, d, J);
        }
      } else {
        throw std::invalid_argument(
            "ComposedModel::fluxDensity: custom EquationTerm subclasses are "
            "Host-only");
      }
    }
  }

  template <class Exec>
  void runBulkDensity(const ConstFields& u, Field<double>& out, int n_fields,
                        std::size_t n_cells) const {
    std::vector<detail::ConstRealView<Exec>> u_views;
    u_views.reserve(static_cast<std::size_t>(n_fields));
    ConstPtrPack u_pack{};
    u_pack.count = n_fields;
    for (int f = 0; f < n_fields; ++f) {
      u_views.push_back(detail::FieldAccess::view<Exec>(
          u[static_cast<std::size_t>(f)].get(), true));
      u_pack.ptrs[f] = u_views.back().data();
    }

    auto out_view = detail::FieldAccess::view<Exec>(out, false);
    double* out_ptr = out_view.data();
    launchZeroBuf<Exec>(out_ptr, n_cells);

    for (const auto& ac : ac_terms) {
      launchAcBulk<Exec>(u_pack, out_ptr, ac, n_cells);
    }

    for (const auto& ch : ch_terms) {
      launchChBulk<Exec>(u_pack, out_ptr, ch, n_cells);
    }

    for (const auto& gp : gp_terms) {
      launchGpBulk<Exec>(u_pack, out_ptr, gp, n_cells);
    }

    for (const auto& lh : latent_terms) {
      launchLatentBulk<Exec>(u_pack, out_ptr, lh, n_cells);
    }

    detail::FieldAccess::markWritten<Exec>(out);

    if (!custom_terms.empty()) {
      if constexpr (!detail::is_device_exec_v<Exec>) {
        for (const auto* term : custom_terms) {
          term->addBulkDensity(u, out);
        }
      } else {
        throw std::invalid_argument(
            "ComposedModel::bulkDensity: custom EquationTerm subclasses are "
            "Host-only");
      }
    }
  }

  template <class Exec>
  bool runDerivedField(const std::string& req_name, const ConstFields& u,
                         Field<double>& out, int n_fields,
                         std::size_t n_cells) const {
    auto load_u = [&](std::vector<detail::ConstRealView<Exec>>& u_views,
                      ConstPtrPack& u_pack) {
      u_views.reserve(static_cast<std::size_t>(n_fields));
      u_pack.count = n_fields;
      for (int f = 0; f < n_fields; ++f) {
        u_views.push_back(detail::FieldAccess::view<Exec>(
            u[static_cast<std::size_t>(f)].get(), true));
        u_pack.ptrs[f] = u_views.back().data();
      }
    };

    for (const auto& d : derived) {
      if (d.name != req_name) {
        continue;
      }
      std::vector<detail::ConstRealView<Exec>> u_views;
      ConstPtrPack u_pack{};
      load_u(u_views, u_pack);
      auto out_view = detail::FieldAccess::view<Exec>(out, false);
      launchDerivedExpr<Exec>(u_pack, out_view.data(), d.binding, n_cells);
      detail::FieldAccess::markWritten<Exec>(out);
      return true;
    }

    if (!gp_terms.empty() &&
        (req_name == "mu" || req_name == "chi" || req_name == "c_eq" ||
         req_name == "omega")) {
      const GrandPotentialPod gp = gp_terms.front();
      const int which = (req_name == "mu")     ? 0
                        : (req_name == "chi")  ? 1
                        : (req_name == "c_eq") ? 2
                                               : 3;
      std::vector<detail::ConstRealView<Exec>> u_views;
      ConstPtrPack u_pack{};
      load_u(u_views, u_pack);
      auto out_view = detail::FieldAccess::view<Exec>(out, false);
      launchGpDerived<Exec>(u_pack, out_view.data(), gp, which, n_cells);
      detail::FieldAccess::markWritten<Exec>(out);
      return true;
    }

    if (!flux_terms.empty() && (req_name == "T" || req_name == "alpha")) {
      const FluxTransportPod ft = flux_terms.front();
      const bool want_T = (req_name == "T");
      std::vector<detail::ConstRealView<Exec>> u_views;
      ConstPtrPack u_pack{};
      load_u(u_views, u_pack);
      auto out_view = detail::FieldAccess::view<Exec>(out, false);
      launchThermalDerived<Exec>(u_pack, out_view.data(), ft, want_T,
                                   n_cells);
      detail::FieldAccess::markWritten<Exec>(out);
      return true;
    }

    return false;
  }
};
/// \endcond

// ============================================================================
// ComposedModel
// ============================================================================

ComposedModel::ComposedModel(std::string name, Parameters params,
                             ExecutionKind execution)
    : name_(std::move(name)),
      params_(std::move(params)),
      execution_(execution),
      impl_(std::make_unique<Impl>()) {
  if (name_.empty()) {
    throw std::invalid_argument("ComposedModel: model name must not be empty");
  }
  if (execution_ == ExecutionKind::Cuda && !cudaExecutionCompiled()) {
    throw std::invalid_argument(
        "ComposedModel: CUDA/Device execution requested, but "
        "ALOUETTE_WITH_GPU=OFF");
  }
}

ComposedModel::~ComposedModel() = default;
ComposedModel::ComposedModel(ComposedModel&&) noexcept = default;
ComposedModel& ComposedModel::operator=(ComposedModel&&) noexcept = default;

void ComposedModel::requireMutable(const char* caller) const {
  if (finalized_) {
    throw std::logic_error(std::string("ComposedModel::") + caller +
                           ": cannot mutate model after finalize()");
  }
}

void ComposedModel::requireFinalized(const char* caller) const {
  if (!finalized_) {
    throw std::logic_error(std::string("ComposedModel::") + caller +
                           ": finalize() must be called before querying model");
  }
}

void ComposedModel::requireFieldRange(int field, const char* caller) const {
  if (field < 0 || field >= static_cast<int>(fields_.size())) {
    throw std::out_of_range(std::string("ComposedModel::") + caller +
                            ": field index " + std::to_string(field) +
                            " out of range [0, " +
                            std::to_string(fields_.size()) + ")");
  }
}

void ComposedModel::addField(const std::string& name, bool conserved,
                              double stabilization, double gradient_coeff,
                              bool frozen) {
  requireMutable("addField");
  if (name.empty()) {
    throw std::invalid_argument(
        "ComposedModel::addField: field name must not be empty");
  }
  if (pending_fields_.size() >= static_cast<std::size_t>(kMaxFields)) {
    throw std::invalid_argument(
        "ComposedModel::addField: maximum field count (" +
        std::to_string(kMaxFields) + ") exceeded");
  }
  for (const auto& f : pending_fields_) {
    if (f.name == name) {
      throw std::invalid_argument("ComposedModel::addField: duplicate field '" +
                                  name + "'");
    }
  }
  for (const auto& d : pending_derived_) {
    if (d.name == name) {
      throw std::invalid_argument(
          "ComposedModel::addField: field '" + name +
          "' collides with existing derived name");
    }
  }
  requireFinite(stabilization, "ComposedModel::addField: stabilization");
  requireNonNegativeFinite(gradient_coeff,
                              "ComposedModel::addField: gradientCoeff");
  pending_fields_.push_back(
      ComposedFieldInfo{name, conserved, stabilization, gradient_coeff, frozen});
}

void ComposedModel::addDerived(const std::string& name,
                                const std::string& expr,
                                const std::vector<std::string>& deps) {
  requireMutable("addDerived");
  if (name.empty()) {
    throw std::invalid_argument(
        "ComposedModel::addDerived: derived name must not be empty");
  }
  if (expr.empty()) {
    throw std::invalid_argument(
        "ComposedModel::addDerived: expression must not be empty");
  }
  for (const auto& f : pending_fields_) {
    if (f.name == name) {
      throw std::invalid_argument(
          "ComposedModel::addDerived: derived name '" + name +
          "' collides with existing field");
    }
  }
  for (const auto& d : pending_derived_) {
    if (d.name == name) {
      throw std::invalid_argument(
          "ComposedModel::addDerived: duplicate derived name '" + name + "'");
    }
  }
  pending_derived_.push_back(ComposedDerivedInfo{name, expr, deps});
}

void ComposedModel::setParameter(const std::string& name, double value) {
  requireMutable("setParameter");
  if (name.empty()) {
    throw std::invalid_argument(
        "ComposedModel::setParameter: parameter name must not be empty");
  }
  requireFinite(value, "ComposedModel::setParameter: value");
  params_.set(name, value);
}

void ComposedModel::addTerm(std::unique_ptr<EquationTerm> term) {
  requireMutable("addTerm");
  if (!term) {
    throw std::invalid_argument("ComposedModel::addTerm: term must not be null");
  }
  terms_.push_back(std::move(term));
}

void ComposedModel::finalize() {
  if (finalized_) {
    throw std::logic_error("ComposedModel::finalize: already finalized");
  }
  if (pending_fields_.empty()) {
    throw std::logic_error(
        "ComposedModel::finalize: at least one field must be registered");
  }

  // Canonical layout: non-conserved fields first, conserved fields second.
  fields_.clear();
  fields_.reserve(pending_fields_.size());
  field_indices_.clear();
  n_nonconserved_ = 0;
  n_conserved_ = 0;

  for (const auto& f : pending_fields_) {
    if (!f.conserved) {
      field_indices_[f.name] = static_cast<int>(fields_.size());
      fields_.push_back(f);
      ++n_nonconserved_;
    }
  }
  for (const auto& f : pending_fields_) {
    if (f.conserved) {
      field_indices_[f.name] = static_cast<int>(fields_.size());
      fields_.push_back(f);
      ++n_conserved_;
    }
  }

  const int nf = static_cast<int>(fields_.size());
  ComposedContext ctx{};
  ctx.fields = fields_;
  ctx.field_indices = field_indices_;
  ctx.derived = pending_derived_;
  ctx.params = &params_;
  ctx.execution = execution_;

  // Resolve and validate all terms.
  for (auto& term : terms_) {
    term->resolve(ctx);
  }

  // Compile derived expressions.
  impl_->derived.clear();
  impl_->derived.reserve(pending_derived_.size());
  for (const auto& d : pending_derived_) {
    ExprBinding binding = compileExprBinding(
        d.expr, d.deps, ctx, "ComposedModel::addDerived('" + d.name + "')");
    impl_->derived.push_back(
        Impl::CompiledDerived{d.name, d.expr, d.deps, binding});
  }

  // Aggregate per-field capabilities, linear symbols, nonlinear symbols, kappa.
  caps_.assign(static_cast<std::size_t>(nf), FieldCapabilities{});
  linear_k2_.assign(static_cast<std::size_t>(nf), kZero);
  linear_k4_.assign(static_cast<std::size_t>(nf), kZero);
  symbol_kind_.assign(static_cast<std::size_t>(nf), NonlinearSymbolKind::Any);
  symbol_mobility_.assign(static_cast<std::size_t>(nf), kZero);
  needs_gradients_ = false;

  for (int f = 0; f < nf; ++f) {
    const std::size_t uf = static_cast<std::size_t>(f);
    FieldCapabilities c{};
    c.frozen = fields_[uf].frozen;
    double kappa_hint = kZero;

    for (const auto& term : terms_) {
      const FieldCapabilities tc = term->fieldCapabilitiesContrib(f);
      c.needs_gradient = c.needs_gradient || tc.needs_gradient;
      c.needs_laplacian = c.needs_laplacian || tc.needs_laplacian;
      c.has_flux = c.has_flux || tc.has_flux;

      linear_k2_[uf] += term->linearCoeffK2(f);
      linear_k4_[uf] += term->linearCoeffK4(f);

      const double kh = term->gradientCoeffHint(f);
      if (kh > kZero && kappa_hint == kZero) {
        kappa_hint = kh;
      }

      double mob = kZero;
      const NonlinearSymbolKind sk = term->nonlinearSymbolKind(f, mob);
      if (sk != NonlinearSymbolKind::Any) {
        if (symbol_kind_[uf] == NonlinearSymbolKind::Any) {
          symbol_kind_[uf] = sk;
          symbol_mobility_[uf] = mob;
        } else if (symbol_kind_[uf] != sk ||
                   (sk == NonlinearSymbolKind::NegMK2 &&
                    std::fabs(symbol_mobility_[uf] - mob) > kMobilityTol)) {
          throw std::invalid_argument(
              "ComposedModel::finalize: conflicting nonlinearSymbol "
              "conventions on field '" +
              fields_[uf].name + "'");
        }
      }
    }

    if (c.frozen) {
      c.has_flux = false;
      linear_k2_[uf] = kZero;
      linear_k4_[uf] = kZero;
    }

    if (fields_[uf].gradient_coeff == kZero && kappa_hint > kZero) {
      fields_[uf].gradient_coeff = kappa_hint;
    }

    caps_[uf] = c;
    needs_gradients_ =
        needs_gradients_ || c.needs_gradient || c.needs_laplacian || c.has_flux;
  }

  // Lower built-in terms into trivially-copyable POD kernel descriptors.
  impl_->ac_terms.clear();
  impl_->ch_terms.clear();
  impl_->gp_terms.clear();
  impl_->flux_terms.clear();
  impl_->latent_terms.clear();
  impl_->reaction_terms.clear();
  impl_->custom_terms.clear();

  for (const auto& term : terms_) {
    if (const auto* ac = dynamic_cast<const AllenCahnTerm*>(term.get())) {
      const std::size_t uf = static_cast<std::size_t>(ac->fieldIndex());
      impl_->ac_terms.push_back(AllenCahnPod{
          ac->fieldIndex(), fields_[uf].frozen, ac->mobility(),
          ac->barrierW(), ac->variant()});
    } else if (const auto* ch =
                   dynamic_cast<const CahnHilliardTerm*>(term.get())) {
      const std::size_t uf = static_cast<std::size_t>(ch->fieldIndex());
      impl_->ch_terms.push_back(CahnHilliardPod{
          ch->fieldIndex(), fields_[uf].frozen, ch->barrierW(),
          ch->variant()});
    } else if (const auto* gp =
                   dynamic_cast<const GrandPotentialTerm*>(term.get())) {
      GrandPotentialPod pod{};
      const auto& pidx = gp->phiIndices();
      pod.n_phi = static_cast<int>(pidx.size());
      for (int a = 0; a < pod.n_phi; ++a) {
        const int fi = pidx[static_cast<std::size_t>(a)];
        pod.phi_idx[a] = fi;
        pod.phi_frozen[a] = fields_[static_cast<std::size_t>(fi)].frozen;
      }
      pod.comp_idx = gp->compIndex();
      pod.comp_frozen = fields_[static_cast<std::size_t>(pod.comp_idx)].frozen;
      const auto& ph = gp->phases();
      pod.n_phases = static_cast<int>(ph.size());
      for (int a = 0; a < pod.n_phases; ++a) {
        pod.phases[a] = ph[static_cast<std::size_t>(a)];
      }
      pod.mobility = gp->mobility();
      pod.phi_mobility = gp->phiMobility();
      pod.interp_kind = gp->interpKind();
      pod.barrier_W = gp->barrierW();
      pod.D_ref = gp->referenceDiffusivity();
      impl_->gp_terms.push_back(pod);
    } else if (const auto* ft =
                   dynamic_cast<const FluxTransportTerm*>(term.get())) {
      const std::size_t uf = static_cast<std::size_t>(ft->fieldIndex());
      impl_->flux_terms.push_back(FluxTransportPod{
          ft->fieldIndex(), ft->phiIndex(), fields_[uf].frozen, ft->alphaA(),
          ft->alphaB(), ft->interpKind(), ft->cp(), ft->latent(),
          ft->referenceDiffusivity()});
    } else if (const auto* lh =
                   dynamic_cast<const LatentHeatSourceTerm*>(term.get())) {
      const std::size_t uf = static_cast<std::size_t>(lh->phiIndex());
      impl_->latent_terms.push_back(LatentHeatPod{
          lh->phiIndex(), lh->enthalpyIndex(), fields_[uf].frozen, lh->cp(),
          lh->latent(), lh->T_m(), lh->mobility(), lh->interpKind()});
    } else if (const auto* rx =
                   dynamic_cast<const ReactionSourceTerm*>(term.get())) {
      const std::size_t uf = static_cast<std::size_t>(rx->fieldIndex());
      ExprBinding binding = compileExprBinding(
          rx->expr(), rx->deps(), ctx,
          "ReactionSourceTerm('" + rx->field() + "')");
      impl_->reaction_terms.push_back(
          ReactionSourcePod{rx->fieldIndex(), fields_[uf].frozen, binding});
    } else {
      impl_->custom_terms.push_back(term.get());
    }
  }

  finalized_ = true;
}

int ComposedModel::fieldIndex(const std::string& name) const {
  requireFinalized("fieldIndex");
  const auto it = field_indices_.find(name);
  if (it == field_indices_.end()) {
    throw std::invalid_argument("ComposedModel::fieldIndex: unknown field '" +
                                name + "'");
  }
  return it->second;
}

int ComposedModel::nNonconserved() const {
  requireFinalized("nNonconserved");
  return n_nonconserved_;
}

int ComposedModel::nConserved() const {
  requireFinalized("nConserved");
  return n_conserved_;
}

bool ComposedModel::needsGradients() const {
  requireFinalized("needsGradients");
  return needs_gradients_;
}

std::string ComposedModel::fieldName(int field) const {
  requireFinalized("fieldName");
  requireFieldRange(field, "fieldName");
  return fields_[static_cast<std::size_t>(field)].name;
}

FieldCapabilities ComposedModel::fieldCapabilities(int field) const {
  requireFinalized("fieldCapabilities");
  requireFieldRange(field, "fieldCapabilities");
  return caps_[static_cast<std::size_t>(field)];
}

void ComposedModel::linearSymbol(int field, const SpectralGrid2D& grid,
                                  Field<std::complex<double>>& L) const {
  requireFinalized("linearSymbol");
  requireFieldRange(field, "linearSymbol");
  const std::size_t uf = static_cast<std::size_t>(field);
  const double c2 = linear_k2_[uf];
  const double c4 = linear_k4_[uf];
  const bool frozen = caps_[uf].frozen;

  detail::dispatchExec(
      executionForResidency(L.residency()), [&](auto tag) {
        using Exec = typename decltype(tag)::type;
        launchLinearSymbol<Exec>(L, grid, c2, c4, frozen);
      });
}

void ComposedModel::nonlinearSymbol(int field, const SpectralGrid2D& grid,
                                     Field<std::complex<double>>& P) const {
  requireFinalized("nonlinearSymbol");
  requireFieldRange(field, "nonlinearSymbol");
  const std::size_t uf = static_cast<std::size_t>(field);
  const NonlinearSymbolKind sk = symbol_kind_[uf];
  const double mob = symbol_mobility_[uf];
  const bool frozen = caps_[uf].frozen;

  detail::dispatchExec(
      executionForResidency(P.residency()), [&](auto tag) {
        using Exec = typename decltype(tag)::type;
        launchNonlinearSymbol<Exec>(P, grid, sk, mob, frozen);
      });
}

double ComposedModel::stabilization(int field) const {
  requireFinalized("stabilization");
  requireFieldRange(field, "stabilization");
  const std::size_t uf = static_cast<std::size_t>(field);
  return caps_[uf].frozen ? kZero : fields_[uf].stabilization;
}

double ComposedModel::gradientCoeff(int field) const {
  requireFinalized("gradientCoeff");
  requireFieldRange(field, "gradientCoeff");
  return fields_[static_cast<std::size_t>(field)].gradient_coeff;
}

bool ComposedModel::conservesMass(int field) const {
  requireFinalized("conservesMass");
  requireFieldRange(field, "conservesMass");
  return fields_[static_cast<std::size_t>(field)].conserved;
}

bool ComposedModel::hasFlux(int field) const {
  requireFinalized("hasFlux");
  if (field < 0 || field >= static_cast<int>(caps_.size())) {
    return false;
  }
  return caps_[static_cast<std::size_t>(field)].has_flux;
}

void ComposedModel::explicitRhs(const ConstFields& u, const Fields& N) const {
  requireFinalized("explicitRhs");
  if (needs_gradients_) {
    throw std::logic_error(
        "ComposedModel::explicitRhs: derivative-free overload called, but "
        "needsGradients() is true");
  }
  const int nf = static_cast<int>(fields_.size());
  if (static_cast<int>(u.size()) != nf || static_cast<int>(N.size()) != nf) {
    throw std::invalid_argument(
        "ComposedModel::explicitRhs: expected " + std::to_string(nf) +
        " fields in u and N");
  }
  for (int f = 0; f < nf; ++f) {
    checkSameShapeAndResidency(u[0].get(), u[static_cast<std::size_t>(f)].get(),
                                   "ComposedModel::explicitRhs");
    checkSameShapeAndResidency(u[0].get(), N[static_cast<std::size_t>(f)].get(),
                                   "ComposedModel::explicitRhs");
  }
  const std::size_t n_cells = u[0].get().size();
  detail::dispatchExec(
      executionForResidency(u[0].get().residency()), [&](auto tag) {
        using Exec = typename decltype(tag)::type;
        impl_->runExplicitRhs<Exec>(u, nullptr, N, nf, n_cells, false);
      });
}

void ComposedModel::explicitRhs(const ConstFields& u,
                                 const FieldDerivatives& d,
                                 const Fields& N) const {
  requireFinalized("explicitRhs");
  const int nf = static_cast<int>(fields_.size());
  if (static_cast<int>(u.size()) != nf || static_cast<int>(N.size()) != nf) {
    throw std::invalid_argument(
        "ComposedModel::explicitRhs: expected " + std::to_string(nf) +
        " fields in u and N");
  }
  for (int f = 0; f < nf; ++f) {
    checkSameShapeAndResidency(u[0].get(), u[static_cast<std::size_t>(f)].get(),
                                   "ComposedModel::explicitRhs");
    checkSameShapeAndResidency(u[0].get(), N[static_cast<std::size_t>(f)].get(),
                                   "ComposedModel::explicitRhs");
  }
  const std::size_t n_cells = u[0].get().size();
  detail::dispatchExec(
      executionForResidency(u[0].get().residency()), [&](auto tag) {
        using Exec = typename decltype(tag)::type;
        impl_->runExplicitRhs<Exec>(u, &d, N, nf, n_cells, needs_gradients_);
      });
}

void ComposedModel::fluxDensity(const ConstFields& u,
                                 const FieldDerivatives& d, Fields& J) const {
  requireFinalized("fluxDensity");
  const int nf = static_cast<int>(fields_.size());
  if (static_cast<int>(u.size()) != nf) {
    throw std::invalid_argument(
        "ComposedModel::fluxDensity: expected " + std::to_string(nf) +
        " fields in u");
  }
  if (d.dim != 2 && d.dim != 3) {
    throw std::invalid_argument(
        "ComposedModel::fluxDensity: FieldDerivatives::dim must be 2 or 3");
  }
  if (J.size() != static_cast<std::size_t>(nf) * static_cast<std::size_t>(d.dim)) {
    throw std::invalid_argument(
        "ComposedModel::fluxDensity: expected " +
        std::to_string(nf * d.dim) + " flux slabs");
  }
  for (int f = 0; f < nf; ++f) {
    checkSameShapeAndResidency(u[0].get(), u[static_cast<std::size_t>(f)].get(),
                                   "ComposedModel::fluxDensity");
  }
  const std::size_t n_cells = u[0].get().size();
  detail::dispatchExec(
      executionForResidency(u[0].get().residency()), [&](auto tag) {
        using Exec = typename decltype(tag)::type;
        impl_->runFluxDensity<Exec>(u, d, J, caps_, nf, n_cells);
      });
}

void ComposedModel::bulkDensity(const ConstFields& u,
                                 Field<double>& out) const {
  requireFinalized("bulkDensity");
  const int nf = static_cast<int>(fields_.size());
  if (static_cast<int>(u.size()) != nf) {
    throw std::invalid_argument(
        "ComposedModel::bulkDensity: expected " + std::to_string(nf) +
        " fields in u");
  }
  for (int f = 0; f < nf; ++f) {
    checkSameShapeAndResidency(u[0].get(), u[static_cast<std::size_t>(f)].get(),
                                   "ComposedModel::bulkDensity");
  }
  checkSameShapeAndResidency(u[0].get(), out, "ComposedModel::bulkDensity");
  const std::size_t n_cells = out.size();
  detail::dispatchExec(
      executionForResidency(out.residency()), [&](auto tag) {
        using Exec = typename decltype(tag)::type;
        impl_->runBulkDensity<Exec>(u, out, nf, n_cells);
      });
}

bool ComposedModel::derivedField(const std::string& req_name,
                                  const ConstFields& u,
                                  Field<double>& out) const {
  requireFinalized("derivedField");
  const int nf = static_cast<int>(fields_.size());
  if (static_cast<int>(u.size()) != nf) {
    throw std::invalid_argument(
        "ComposedModel::derivedField: expected " + std::to_string(nf) +
        " fields in u");
  }
  for (int f = 0; f < nf; ++f) {
    checkSameShapeAndResidency(u[0].get(), u[static_cast<std::size_t>(f)].get(),
                                   "ComposedModel::derivedField");
  }
  checkSameShapeAndResidency(u[0].get(), out,
                                 "ComposedModel::derivedField");
  const std::size_t n_cells = out.size();
  bool found = false;
  detail::dispatchExec(
      executionForResidency(out.residency()), [&](auto tag) {
        using Exec = typename decltype(tag)::type;
        found = impl_->runDerivedField<Exec>(req_name, u, out, nf, n_cells);
      });
  return found;
}

std::string ComposedModel::name() const { return name_; }

std::string ComposedModel::physicsDefinition() const {
  requireFinalized("physicsDefinition");
  nlohmann::json fields_json = nlohmann::json::array();
  for (std::size_t i = 0; i < fields_.size(); ++i) {
    const auto& f = fields_[i];
    const auto& c = caps_[i];
    fields_json.push_back(
        {{"name", f.name},
         {"conserved", f.conserved},
         {"stabilization", f.stabilization},
         {"gradientCoeff", f.gradient_coeff},
         {"frozen", f.frozen},
         {"capabilities",
          {{"needs_gradient", c.needs_gradient},
           {"needs_laplacian", c.needs_laplacian},
           {"hasFlux", c.has_flux},
           {"frozen", c.frozen}}}});
  }

  nlohmann::json terms_json = nlohmann::json::array();
  for (const auto& term : terms_) {
    terms_json.push_back(nlohmann::json::parse(term->toJson()));
  }

  nlohmann::json derived_json = nlohmann::json::array();
  for (const auto& d : pending_derived_) {
    derived_json.push_back(
        {{"name", d.name}, {"expr", d.expr}, {"deps", d.deps}});
  }

  const nlohmann::json spec = {
      {"name", name_},
      {"formulation", "composed_model_v1"},
      {"fields", fields_json},
      {"parameters", nlohmann::json::parse(params_.toJsonString())},
      {"terms", terms_json},
      {"derived", derived_json}};
  return canonicalPhysicsDefinition(spec.dump());
}

}  // namespace alouette
