// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file KernelDescriptors.h
 * \brief Private trivially-copyable POD kernel packs and portable Kokkos
 *        launchers lowered from `ResolvedSystem`.
 * \author Tommaso Barani
 */
#pragma once

#include "../core/ExecSpace.h"
#include "alouette/core/ScalarExpr.h"
#include "alouette/equations/EquationSystem.h"
#include "alouette/physics/MaterialLaw.h"

#include <Kokkos_Core.hpp>

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <type_traits>
#include <vector>

namespace alouette::detail {

static_assert(kMaxEquationFields == 16,
              "KernelDescriptors assumes kMaxEquationFields == 16");
static_assert(kMaxEquationExprVars == CompiledExpr::kMaxVars,
              "kMaxEquationExprVars must match CompiledExpr::kMaxVars");
static_assert(kMaxBulkLawFields == MultiPhaseBarrier::kMaxPhases,
              "kMaxBulkLawFields must match MultiPhaseBarrier::kMaxPhases");

/**
 * \brief Discriminator for the pointwise evaluator backing a `LocalReactionPod`.
 */
enum class LocalTermEvalKind : std::uint8_t {
  ScalarExpr,                    ///< Compiled `ScalarExpr` bytecode.
  BulkDerivative,                ///< Verified `BulkLawPod` partial derivative.
  GrandPotentialPhase,           ///< GP order-parameter driving density.
  GrandPotentialComposition,     ///< Compensated GP composition density.
  GrandPotentialChemicalPotential  ///< Law-backed chemical-potential output.
};

/**
 * \brief Read-only device-copyable array of field pointers in canonical slot order.
 */
struct ConstFieldPack {
  const double* ptrs[kMaxEquationFields + kMaxEquationDerived]{};  ///< Field then derived slots.
  int n_fields{0};  ///< Number of physical fields.
  std::size_t n_cells{0};  ///< Local real slab size for checked assembly dispatch.
};

/**
 * \brief Writable device-copyable array of field pointers in canonical slot order.
 */
struct MutFieldPack {
  double* ptrs[kMaxEquationFields]{};  ///< Slot pointers (null if unused).
  int n_fields{0};  ///< Active field count in `[0, kMaxEquationFields]`.
};

/**
 * \brief Trivially-copyable bulk free-energy descriptor backed by `MaterialLaw.h`.
 *
 * Delegates all energy and derivative evaluations to `alouette::DoubleWell` and
 * `alouette::MultiPhaseBarrier` so no duplicate free-energy derivative formulas
 * are hand-coded.
 */
struct BulkLawPod {
  BulkEnergyKind kind{BulkEnergyKind::DoubleWellZeroOne};  ///< Law family.
  int n_fields{0};  ///< Active argument count in `[1, kMaxBulkLawFields]`.
  int field_slots[kMaxBulkLawFields]{};  ///< Canonical slot indices for arguments.
  DoubleWell double_well{};  ///< Verified `W * phi^2 * (1 - phi)^2` potential.
  MultiPhaseBarrier barrier{};  ///< Verified Moelans barrier (also handles symmetric double well for `n_fields == 1`).
  GrandPotentialInterpolation gp_interpolation{GrandPotentialInterpolation::Cubic};
  ParabolicPhase gp_phases[2]{};  ///< Legendre-shifted shared parabolic laws.
  MoelansCubic gp_cubic{};
  MoelansQuintic gp_quintic{};

  /**
   * \brief Evaluate the GP interpolation h(phi).
   * \param phi Order-parameter value.
   * \return Interpolation value.
   */
  KOKKOS_INLINE_FUNCTION double evalGpInterpolation(double phi) const noexcept {
    if (gp_interpolation == GrandPotentialInterpolation::Quintic) {
      return gp_quintic.eval(phi);
    }
    return gp_cubic.eval(phi);
  }

  /**
   * \brief Evaluate the GP interpolation derivative h'(phi).
   * \param phi Order-parameter value.
   * \return Interpolation derivative.
   */
  KOKKOS_INLINE_FUNCTION double evalGpInterpolationDeriv(double phi) const noexcept {
    if (gp_interpolation == GrandPotentialInterpolation::Quintic) {
      return gp_quintic.deriv(phi);
    }
    return gp_cubic.deriv(phi);
  }

  /**
   * \brief Recover chemical potential from stored composition.
   * \param u    Read-only field pointer pack.
   * \param cell Flattened local cell index.
   * \return Constitutive chemical potential at `cell`.
   */
  KOKKOS_INLINE_FUNCTION double evalGpMu(const ConstFieldPack& u,
                                         std::size_t cell) const noexcept {
    if (n_fields != 2) {
      return 0.0;
    }
    const double phi = u.ptrs[field_slots[0]][cell];
    const double c = u.ptrs[field_slots[1]][cell];
    const double h = evalGpInterpolation(phi);
    const double c_eq = h * gp_phases[0].c_eq + (1.0 - h) * gp_phases[1].c_eq;
    const double chi = h * gp_phases[0].chi + (1.0 - h) * gp_phases[1].chi;
    // Reuse the shared parabolic derivative for the interpolated law rather
    // than duplicating its constitutive inversion in the assembly layer.
    auto mixture = gp_phases[0];
    mixture.c_eq = c_eq;
    mixture.chi = chi;
    return mixture.deriv(c);
  }

  /**
   * \brief Evaluate the GP order-parameter driving density.
   * \param u    Read-only field pointer pack.
   * \param cell Flattened local cell index.
   * \param mu   Chemical potential from the shared derived slot.
   * \return Barrier plus interpolation-weighted grand-potential driving force.
   */
  KOKKOS_INLINE_FUNCTION double evalGpPhaseDensity(const ConstFieldPack& u,
                                                   std::size_t cell,
                                                   double mu) const noexcept {
    const double phi = u.ptrs[field_slots[0]][cell];
    const double dh = evalGpInterpolationDeriv(phi);
    const double omega_alpha = gp_phases[0].omegaOfMu(mu);
    const double omega_beta = gp_phases[1].omegaOfMu(mu);
    return double_well.deriv(phi) + dh * (omega_alpha - omega_beta);
  }

  /**
   * \brief Evaluate the compensated constant-mobility composition density.
   * \param u         Read-only field pointer pack.
   * \param cell      Flattened local cell index.
   * \param mu        Chemical potential from the shared derived slot.
   * \param mobility  Constant chemical mobility M.
   * \param reference Numerical reference diffusivity D_ref.
   * \return `M * mu - D_ref * c` at `cell`.
   */
  KOKKOS_INLINE_FUNCTION double evalGpCompositionDensity(const ConstFieldPack& u,
                                                         std::size_t cell,
                                                         double mu,
                                                         double mobility,
                                                         double reference) const noexcept {
    const double c = u.ptrs[field_slots[1]][cell];
    return mobility * mu - reference * c;
  }

  /**
   * \brief Evaluate the diagnostic GP bulk energy through shared phase laws.
   * \param u    Read-only field pointer pack.
   * \param cell Flattened local cell index.
   * \return Barrier plus interpolation-weighted phase free energy.
   */
  KOKKOS_INLINE_FUNCTION double evalGpEnergy(const ConstFieldPack& u,
                                             std::size_t cell) const noexcept {
    const double phi = u.ptrs[field_slots[0]][cell];
    const double h = evalGpInterpolation(phi);
    const double mu = evalGpMu(u, cell);
    const double c_alpha = gp_phases[0].cOfMu(mu);
    const double c_beta = gp_phases[1].cOfMu(mu);
    return double_well.eval(phi) +
           h * gp_phases[0].eval(c_alpha) +
           (1.0 - h) * gp_phases[1].eval(c_beta);
  }

  /**
   * \brief Evaluate bulk energy density \verbatim f(u[cell]) \endverbatim.
   * \param u    Read-only field pointer pack.
   * \param cell Flattened local cell index.
   * \return Energy density value at `cell`.
   */
  KOKKOS_INLINE_FUNCTION double evalEnergy(const ConstFieldPack& u,
                                           std::size_t cell) const noexcept {
    if (kind == BulkEnergyKind::GrandPotentialParabolic) {
      return evalGpEnergy(u, cell);
    }
    if (kind == BulkEnergyKind::DoubleWellZeroOne) {
      return (n_fields >= 1) ? double_well.eval(u.ptrs[field_slots[0]][cell])
                             : 0.0;
    }
    double eta[kMaxBulkLawFields]{};
    for (int i = 0; i < n_fields; ++i) {
      eta[i] = u.ptrs[field_slots[i]][cell];
    }
    return barrier.eval(eta, n_fields);
  }

  /**
   * \brief Evaluate partial derivative \verbatim df/d(u[arg_index]) \endverbatim.
   * \param u         Read-only field pointer pack.
   * \param cell      Flattened local cell index.
   * \param arg_index Argument index in `[0, n_fields)`.
   * \return Partial derivative value at `cell`.
   */
  KOKKOS_INLINE_FUNCTION double evalDeriv(const ConstFieldPack& u,
                                          std::size_t cell,
                                          int arg_index) const noexcept {
    if (arg_index < 0 || arg_index >= n_fields ||
        kind == BulkEnergyKind::GrandPotentialParabolic) {
      return 0.0;
    }
    if (kind == BulkEnergyKind::DoubleWellZeroOne) {
      return double_well.deriv(u.ptrs[field_slots[0]][cell]);
    }
    double eta[kMaxBulkLawFields]{};
    for (int i = 0; i < n_fields; ++i) {
      eta[i] = u.ptrs[field_slots[i]][cell];
    }
    return barrier.deriv(eta, n_fields, arg_index);
  }
};

/**
 * \brief Bound scalar expression pairing bytecode with field slots or constants.
 */
struct BoundScalarExprPod {
  CompiledExpr program{};  ///< Portable stack-VM bytecode.
  int field_idx[kMaxEquationExprVars]{};  ///< Canonical slot, or `-1` for constant.
  double const_val[kMaxEquationExprVars]{};  ///< Constant value when `field_idx[v] < 0`.
  int n_vars{0};  ///< Number of bound variables in `[0, kMaxEquationExprVars]`.
  LocalTermEvalKind eval_kind{LocalTermEvalKind::ScalarExpr};  ///< Derived evaluator family.
  int bulk_law_idx{-1};  ///< Law index for a law-backed derived value.

  /**
   * \brief Evaluate the bound expression at one flattened cell index.
   * \param u    Read-only field pointer pack.
   * \param cell Flattened local cell index.
   * \return Evaluated scalar value.
   */
  KOKKOS_INLINE_FUNCTION double eval(const ConstFieldPack& u,
                                     std::size_t cell) const noexcept {
    double vars[kMaxEquationExprVars]{};
    for (int v = 0; v < n_vars; ++v) {
      const int fi = field_idx[v];
      vars[v] = (fi >= 0) ? u.ptrs[fi][cell] : const_val[v];
    }
    return program.eval(vars);
  }
};

/**
 * \brief One normalized local term (expression or bulk derivative) lowered for Host/Device.
 */
struct LocalReactionPod {
  int target_slot{0};  ///< Canonical slot index of target equation.
  LocalTermEvalKind eval_kind{LocalTermEvalKind::ScalarExpr};  ///< Evaluator family.
  int bulk_law_idx{-1};  ///< Index into `ResolvedSystemData::bulk_laws` when `BulkDerivative`.
  int bulk_arg_idx{-1};  ///< Field argument index within the bulk law when `BulkDerivative`.
  int mu_slot{-1};  ///< Absolute pack slot for the shared GP chemical potential.
  double mobility{0.0};  ///< Constant GP chemical mobility M.
  double reference{0.0};  ///< Numerical GP reference diffusivity D_ref.
  double scale{1.0};  ///< Normalized multiplier \verbatim sign * coeff / C \endverbatim.
  BoundScalarExprPod expr{};  ///< Bound expression or derived-slot dependency.

  /**
   * \brief Evaluate \verbatim scale * expr(u[cell]) \endverbatim.
   * \param u    Read-only field pointer pack.
   * \param cell Flattened local cell index.
   * \return Scaled reaction contribution at `cell`.
   */
  KOKKOS_INLINE_FUNCTION double evalScaled(const ConstFieldPack& u,
                                           std::size_t cell) const noexcept {
    return scale * expr.eval(u, cell);
  }
};

/**
 * \brief Diagonal spectral linear symbol descriptor for one canonical slot.
 */
struct FieldLinearSymbolPod {
  int target_slot{0};  ///< Canonical slot index.
  bool frozen{false};  ///< True for read-only input fields.
  double coeff_k2{0.0};  ///< Normalized coefficient multiplying \verbatim k^2 \endverbatim.
  double coeff_k4{0.0};  ///< Normalized coefficient multiplying \verbatim k^4 \endverbatim.
  double stabilization{0.0};  ///< Stabilization constant \verbatim S_a \endverbatim.
};

/// One pointwise flux addend using an already sampled spectral gradient.
struct TransportPod {
  int target_slot{0};  ///< Evolved target receiving the divergence.
  int input_slot{0};  ///< Physical gradient operand.
  bool assign{false};  ///< First addend for this target overwrites its flux.
  double scale{1.0};  ///< Signed inverse time coefficient.
  BoundScalarExprPod coefficient{};  ///< Pointwise scalar flux coefficient.
};

/**
 * \brief Fixed-size table of diagonal linear symbols across all system slots.
 */
struct LinearSystemPackPod {
  FieldLinearSymbolPod fields[kMaxEquationFields]{};  ///< Per-slot descriptors.
  int n_fields{0};  ///< Active slot count.
};

/**
 * \brief Ordered pack of identity-multiplier local reactions sharing one target.
 */
struct ReactionGroupPackPod {
  int target_slot{0};  ///< Canonical slot index receiving the accumulated sum.
  MultiplierKind multiplier_kind{MultiplierKind::Identity};  ///< Multiplier kind.
  double const_factor{1.0};  ///< Constant multiplier term (`1.0` for `Identity`).
  double k2_factor{0.0};  ///< Multiplier term for \verbatim |k|^2 \endverbatim.
  int n_terms{0};  ///< Active term count in `[0, kMaxEquationReactionsPerTarget]`.
  bool repeated_reaction{false};  ///< Resolver proved identical pure local terms.
  LocalReactionPod terms[kMaxEquationReactionsPerTarget]{};  ///< Ordered terms.

  /**
   * \brief Evaluate the ordered sum of all reactions in this group at `cell`.
   * \param u    Read-only field pointer pack.
   * \param cell Flattened local cell index.
   * \return Accumulated reaction density at `cell`.
   */
  KOKKOS_INLINE_FUNCTION double evalSum(const ConstFieldPack& u,
                                        std::size_t cell) const noexcept {
    double sum = 0.0;
    for (int t = 0; t < n_terms; ++t) {
      sum += terms[t].evalScaled(u, cell);
    }
    return sum;
  }
};

static_assert(std::is_trivially_copyable_v<ConstFieldPack>);
static_assert(std::is_trivially_copyable_v<MutFieldPack>);
static_assert(std::is_trivially_copyable_v<BulkLawPod>);
static_assert(std::is_trivially_copyable_v<BoundScalarExprPod>);
static_assert(std::is_trivially_copyable_v<LocalReactionPod>);
static_assert(std::is_trivially_copyable_v<TransportPod>);
static_assert(std::is_trivially_copyable_v<FieldLinearSymbolPod>);
static_assert(std::is_trivially_copyable_v<LinearSystemPackPod>);
static_assert(std::is_trivially_copyable_v<ReactionGroupPackPod>);

/**
 * \brief Identity metadata for one law-backed derived value.
 */
struct DerivedLawIdentity {
  std::string kind;
  std::string bulk_law_id;
  std::string bulk_law_version;
};

/**
 * \brief Private immutable storage backing `ResolvedSystem`.
 */
struct ResolvedSystemData {
  std::string name;  ///< System identifier.
  int n_nonconserved{0};  ///< Leading nonconserved field count.
  int n_conserved{0};  ///< Trailing conserved field count.
  int n_evolved{0};  ///< Evolved field count.
  int n_inputs{0};  ///< Frozen input field count.

  std::vector<ResolvedField> fields;  ///< Canonical slot metadata.
  std::map<std::string, int> name_to_slot;  ///< Semantic name -> canonical slot.
  std::vector<std::string> slot_to_name;  ///< Canonical slot -> semantic name.
  std::map<std::string, double> parameters;  ///< Sorted parameter map.
  std::vector<ResolvedEquation> equations;  ///< Equations ordered by target slot.
  std::vector<int> slot_to_eq_index;  ///< Slot -> index in `equations`, or `-1`.
  std::vector<std::string> read_fields;  ///< Distinct read field names.
  std::vector<std::string> write_fields;  ///< Evolved field names.
  EnergyPolicy energy_policy{EnergyPolicy::None};  ///< Energy declaration.
  ExecutionCapabilityReport exec_caps{};  ///< Execution capability summary.

  std::string physics_definition;  ///< Canonical `equation_system_v1` JSON.
  std::string fingerprint;  ///< Diagnostic FNV-1a-64 fingerprint.

  std::vector<ResolvedBulkEnergy> resolved_bulk_energies;  ///< Public bulk-law metadata.
  std::vector<BulkLawPod> bulk_laws;  ///< Lowered bulk free-energy descriptors.
  LinearSystemPackPod linear_pack{};  ///< Lowered diagonal linear symbols.
  std::vector<ReactionGroupPackPod> reaction_groups;  ///< Lowered density groups.
  std::vector<std::string> derived_names;  ///< Names in topological order.
  std::map<std::string, std::pair<std::string, std::map<std::string, double>>>
      derived_identity;  ///< Named source expressions and their constant bindings.
  std::map<std::string, DerivedLawIdentity> derived_law_identity;
  std::vector<BoundScalarExprPod> derived_exprs;  ///< Same order as `derived_names`.
  std::vector<unsigned> derived_masks;  ///< Each slot and all its transitive prerequisites.
  unsigned stage_derived_mask{0};  ///< Derived slots needed by active density groups.
  std::vector<TransportPod> transport_terms;  ///< Flux addends in target/RHS order.
  double transport_reference[kMaxEquationFields]{};  ///< Summed normalized reference per target.
  int slot_group_offset[kMaxEquationFields]{};  ///< First group index per slot.
  int slot_group_count[kMaxEquationFields]{};  ///< Number of groups per slot.
};

/**
 * \brief Launch portable Kokkos evaluation for one density group (expressions + bulk derivatives).
 *
 * Identical local reactions share one traversal. Otherwise launch per-term
 * kernels so each device lambda captures only a small
 * trivially-copyable pack (`BulkLawPod` or `LocalReactionPod`, well below
 * GPU kernel-argument limits). When `assign_first` is true, term 0 overwrites
 * `out` directly without a separate zeroing pass.
 *
 * \tparam Exec         Execution space (`HostExec` or `DeviceExec`).
 * \param group         Trivially-copyable density group descriptor.
 * \param bulk_laws     Lowered bulk free-energy law table owned by the resolved system.
 * \param u             Field pointer pack accessible from `Exec`.
 * \param out           Output density array accessible from `Exec`.
 * \param n_cells       Number of flattened cells to process.
 * \param assign_first  When true, overwrite `out` on the first term instead of adding.
 */
template <class Exec>
void evalDensityGroupPack(const ReactionGroupPackPod& group,
                          const std::vector<BulkLawPod>& bulk_laws,
                          const ConstFieldPack& u, double* out,
                          std::size_t n_cells, bool assign_first) {
  if (n_cells == 0 || out == nullptr) {
    return;
  }
  if (group.n_terms <= 0) {
    if (assign_first) {
      Kokkos::parallel_for(
          "alouette::equations::zeroEmptyGroup",
          RangePolicy<Exec>(0, n_cells),
          KOKKOS_LAMBDA(const std::size_t idx) { out[idx] = 0.0; });
      Exec().fence();
    }
    return;
  }
  if (group.repeated_reaction) {
    const auto term = group.terms[0];
    const int count = group.n_terms;
    Kokkos::parallel_for(
        "alouette::equations::repeatedReaction", RangePolicy<Exec>(0, n_cells),
        KOKKOS_LAMBDA(const std::size_t idx) {
          const double value = term.evalScaled(u, idx);
          // Keep the original addition order, including a pre-existing density.
          double sum = assign_first ? value : out[idx] + value;
          for (int t = 1; t < count; ++t) {
            sum += value;
          }
          out[idx] = sum;
        });
    Exec().fence();
    return;
  }
  for (int t = 0; t < group.n_terms; ++t) {
    const bool overwrite = assign_first && (t == 0);
    const LocalReactionPod term = group.terms[t];
    if (term.eval_kind == LocalTermEvalKind::BulkDerivative) {
      const BulkLawPod law =
          bulk_laws[static_cast<std::size_t>(term.bulk_law_idx)];
      const int arg_idx = term.bulk_arg_idx;
      const double scale = term.scale;
      if (overwrite) {
        Kokkos::parallel_for(
            "alouette::equations::evalBulkDerivAssign",
            RangePolicy<Exec>(0, n_cells),
            KOKKOS_LAMBDA(const std::size_t idx) {
              out[idx] = scale * law.evalDeriv(u, idx, arg_idx);
            });
      } else {
        Kokkos::parallel_for(
            "alouette::equations::evalBulkDerivAdd",
            RangePolicy<Exec>(0, n_cells),
            KOKKOS_LAMBDA(const std::size_t idx) {
              out[idx] += scale * law.evalDeriv(u, idx, arg_idx);
            });
      }
    } else if (term.eval_kind == LocalTermEvalKind::GrandPotentialPhase ||
               term.eval_kind == LocalTermEvalKind::GrandPotentialComposition) {
      const BulkLawPod law =
          bulk_laws[static_cast<std::size_t>(term.bulk_law_idx)];
      const bool phase = term.eval_kind == LocalTermEvalKind::GrandPotentialPhase;
      const int mu_slot = term.mu_slot;
      const double mobility = term.mobility;
      const double reference = term.reference;
      const double scale = term.scale;
      Kokkos::parallel_for(
          "alouette::equations::evalGrandPotential",
          RangePolicy<Exec>(0, n_cells),
          KOKKOS_LAMBDA(const std::size_t idx) {
            const double mu = u.ptrs[mu_slot][idx];
            const double value = phase
                ? law.evalGpPhaseDensity(u, idx, mu)
                : law.evalGpCompositionDensity(u, idx, mu, mobility, reference);
            if (overwrite) {
              out[idx] = scale * value;
            } else {
              out[idx] += scale * value;
            }
          });
    } else {
      if (overwrite) {
        Kokkos::parallel_for(
            "alouette::equations::evalScalarExprAssign",
            RangePolicy<Exec>(0, n_cells),
            KOKKOS_LAMBDA(const std::size_t idx) {
              out[idx] = term.evalScaled(u, idx);
            });
      } else {
        Kokkos::parallel_for(
            "alouette::equations::evalScalarExprAdd",
            RangePolicy<Exec>(0, n_cells),
            KOKKOS_LAMBDA(const std::size_t idx) {
              out[idx] += term.evalScaled(u, idx);
            });
      }
    }
  }
  Exec().fence();
}

/**
 * \brief Launch a portable Kokkos accumulation kernel for one reaction-only group.
 * \tparam Exec Execution space (`HostExec` or `DeviceExec`).
 * \param group   Trivially-copyable reaction group descriptor.
 * \param u       Field pointer pack accessible from `Exec`.
 * \param out     Output density array accessible from `Exec` (accumulated in place).
 * \param n_cells Number of flattened cells to process.
 */
template <class Exec>
void evalReactionGroupPack(const ReactionGroupPackPod& group,
                           const ConstFieldPack& u, double* out,
                           std::size_t n_cells) {
  static const std::vector<BulkLawPod> kNoBulkLaws;
  evalDensityGroupPack<Exec>(group, kNoBulkLaws, u, out, n_cells, false);
}

/**
 * \brief Launch portable Kokkos evaluation summing every declared bulk law ONCE.
 * \tparam Exec     Execution space (`HostExec` or `DeviceExec`).
 * \param bulk_laws Lowered bulk free-energy descriptors declared once on the system.
 * \param u         Field pointer pack accessible from `Exec`.
 * \param out       Writable bulk energy density array accessible from `Exec`.
 * \param n_cells   Number of flattened cells to process.
 */
template <class Exec>
void evalBulkEnergyPack(const std::vector<BulkLawPod>& bulk_laws,
                        const ConstFieldPack& u, double* out,
                        std::size_t n_cells) {
  if (n_cells == 0 || out == nullptr) {
    return;
  }
  if (bulk_laws.empty()) {
    Kokkos::parallel_for(
        "alouette::equations::zeroBulkEnergy",
        RangePolicy<Exec>(0, n_cells),
        KOKKOS_LAMBDA(const std::size_t idx) { out[idx] = 0.0; });
    Exec().fence();
    return;
  }
  for (std::size_t b = 0; b < bulk_laws.size(); ++b) {
    const BulkLawPod law = bulk_laws[b];
    if (b == 0) {
      Kokkos::parallel_for(
          "alouette::equations::evalBulkEnergyAssign",
          RangePolicy<Exec>(0, n_cells),
          KOKKOS_LAMBDA(const std::size_t idx) {
            out[idx] = law.evalEnergy(u, idx);
          });
    } else {
      Kokkos::parallel_for(
          "alouette::equations::evalBulkEnergyAdd",
          RangePolicy<Exec>(0, n_cells),
          KOKKOS_LAMBDA(const std::size_t idx) {
            out[idx] += law.evalEnergy(u, idx);
          });
    }
  }
  Exec().fence();
}

/**
 * \brief Dispatch `evalReactionGroupPack` onto `HostExec` or `DeviceExec`.
 * \param group   Reaction group descriptor.
 * \param u       Field pointer pack matching `exec`.
 * \param out     Output array matching `exec` (accumulated in place).
 * \param n_cells Number of flattened cells.
 * \param exec    Requested execution backend.
 * \throws std::invalid_argument If `exec` is unsupported in this build.
 */
void evalReactionGroup(const ReactionGroupPackPod& group,
                       const ConstFieldPack& u, double* out,
                       std::size_t n_cells, ExecutionKind exec);

}  // namespace alouette::detail
