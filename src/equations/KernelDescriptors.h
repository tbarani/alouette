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

#include <Kokkos_Core.hpp>

#include <cstddef>
#include <map>
#include <string>
#include <type_traits>
#include <vector>

namespace alouette::detail {

static_assert(kMaxEquationFields == 16,
              "KernelDescriptors assumes kMaxEquationFields == 16");
static_assert(kMaxEquationExprVars == CompiledExpr::kMaxVars,
              "kMaxEquationExprVars must match CompiledExpr::kMaxVars");

/**
 * \brief Read-only device-copyable array of field pointers in canonical slot order.
 */
struct ConstFieldPack {
  const double* ptrs[kMaxEquationFields]{};  ///< Slot pointers (null if unused).
  int n_fields{0};  ///< Active field count in `[0, kMaxEquationFields]`.
};

/**
 * \brief Writable device-copyable array of field pointers in canonical slot order.
 */
struct MutFieldPack {
  double* ptrs[kMaxEquationFields]{};  ///< Slot pointers (null if unused).
  int n_fields{0};  ///< Active field count in `[0, kMaxEquationFields]`.
};

/**
 * \brief Bound scalar expression pairing bytecode with field slots or constants.
 */
struct BoundScalarExprPod {
  CompiledExpr program{};  ///< Portable stack-VM bytecode.
  int field_idx[kMaxEquationExprVars]{};  ///< Canonical slot, or `-1` for constant.
  double const_val[kMaxEquationExprVars]{};  ///< Constant value when `field_idx[v] < 0`.
  int n_vars{0};  ///< Number of bound variables in `[0, kMaxEquationExprVars]`.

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
 * \brief One normalized local reaction term lowered for Host/Device execution.
 */
struct LocalReactionPod {
  int target_slot{0};  ///< Canonical slot index of target equation.
  double scale{1.0};  ///< Normalized multiplier \verbatim sign / C \endverbatim.
  BoundScalarExprPod expr{};  ///< Bound scalar expression descriptor.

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
static_assert(std::is_trivially_copyable_v<BoundScalarExprPod>);
static_assert(std::is_trivially_copyable_v<LocalReactionPod>);
static_assert(std::is_trivially_copyable_v<FieldLinearSymbolPod>);
static_assert(std::is_trivially_copyable_v<LinearSystemPackPod>);
static_assert(std::is_trivially_copyable_v<ReactionGroupPackPod>);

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

  LinearSystemPackPod linear_pack{};  ///< Lowered diagonal linear symbols.
  std::vector<ReactionGroupPackPod> reaction_groups;  ///< Lowered density groups.
  int slot_group_offset[kMaxEquationFields]{};  ///< First group index per slot.
  int slot_group_count[kMaxEquationFields]{};  ///< Number of groups per slot.
};

/**
 * \brief Launch a portable Kokkos accumulation kernel for one reaction group.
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
  if (n_cells == 0 || group.n_terms <= 0 || out == nullptr) {
    return;
  }
  Kokkos::parallel_for(
      "alouette::equations::evalReactionGroupPack",
      RangePolicy<Exec>(0, n_cells),
      KOKKOS_LAMBDA(const std::size_t idx) {
        out[idx] += group.evalSum(u, idx);
      });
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
