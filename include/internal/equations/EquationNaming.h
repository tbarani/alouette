// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file EquationNaming.h
 * \brief Shared private enum-to-string labels and zero canonicalization for equations.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/equations/EquationSystem.h"

namespace alouette::detail {

/**
 * \brief Canonicalize negative zero to positive zero.
 * \param value Input floating-point value.
 * \return `+0.0` when `value == 0.0`, otherwise `value`.
 */
inline double cleanZero(double value) noexcept {
  constexpr double kZero = 0.0;
  return (value == kZero) ? kZero : value;
}

/**
 * \brief Convert a field layout enum to its canonical string label.
 * \param layout Field layout value.
 * \return `"nonconserved"` or `"conserved"`.
 */
inline const char* layoutName(FieldLayout layout) noexcept {
  return layout == FieldLayout::Conserved ? "conserved" : "nonconserved";
}

/**
 * \brief Convert a field role enum to its canonical string label.
 * \param role Field role value.
 * \return `"evolved"` or `"input"`.
 */
inline const char* roleName(FieldRole role) noexcept {
  return role == FieldRole::Input ? "input" : "evolved";
}

/**
 * \brief Convert a balance class enum to its canonical string label.
 * \param balance Balance class value.
 * \return Lower-case canonical label.
 */
inline const char* balanceName(BalanceClass balance) noexcept {
  switch (balance) {
    case BalanceClass::Auto:
      return "auto";
    case BalanceClass::Closed:
      return "closed";
    case BalanceClass::Driven:
      return "driven";
    case BalanceClass::Unspecified:
      return "unspecified";
  }
  return "unspecified";
}

/**
 * \brief Convert an energy policy enum to its canonical string label.
 * \param policy Energy policy value.
 * \return Lower-case canonical label.
 */
inline const char* energyPolicyName(EnergyPolicy policy) noexcept {
  switch (policy) {
    case EnergyPolicy::None:
      return "none";
    case EnergyPolicy::Diagnostic:
      return "diagnostic";
    case EnergyPolicy::Dissipation:
      return "dissipation";
  }
  return "none";
}

/**
 * \brief Convert a bulk-energy kind enum to its canonical string label.
 * \param kind Bulk energy law family.
 * \return Lower-case canonical label.
 */
inline const char* bulkEnergyKindName(BulkEnergyKind kind) noexcept {
  switch (kind) {
    case BulkEnergyKind::DoubleWellZeroOne:
      return "double_well_zero_one";
    case BulkEnergyKind::DoubleWellSymmetric:
      return "double_well_symmetric";
    case BulkEnergyKind::MultiPhaseBarrier:
      return "multi_phase_barrier";
    case BulkEnergyKind::GrandPotentialParabolic:
      return "grand_potential_parabolic";
  }
  return "unknown";
}

/**
 * \brief Convert a bulk-energy kind enum to its versioned identity string.
 * \param kind Bulk energy law family.
 * \return Versioned law identifier string.
 */
inline const char* bulkEnergyVersionName(BulkEnergyKind kind) noexcept {
  switch (kind) {
    case BulkEnergyKind::DoubleWellZeroOne:
      return "double_well_zero_one_v1";
    case BulkEnergyKind::DoubleWellSymmetric:
      return "double_well_symmetric_v1";
    case BulkEnergyKind::MultiPhaseBarrier:
      return "multi_phase_barrier_v1";
    case BulkEnergyKind::GrandPotentialParabolic:
      return "grand_potential_parabolic_v1";
  }
  return "unknown_v1";
}

/**
 * \brief Convert a contribution kind enum to its canonical string label.
 * \param kind Contribution kind value.
 * \return Lower-case canonical label.
 */
inline const char* contributionKindName(ContributionKind kind) noexcept {
  switch (kind) {
    case ContributionKind::SelfDiffusion:
      return "self_diffusion";
    case ContributionKind::LocalReaction:
      return "local_reaction";
    case ContributionKind::DissipativeBiharmonic:
      return "dissipative_biharmonic";
    case ContributionKind::ScaledLaplacian:
      return "scaled_laplacian";
    case ContributionKind::BulkDerivative:
      return "bulk_derivative";
    case ContributionKind::ScaledLaplacianBulkDerivative:
      return "scaled_laplacian_bulk_derivative";
    case ContributionKind::ConservativeTransport:
      return "conservative_transport";
    case ContributionKind::GrandPotentialPhase:
      return "grand_potential_phase";
    case ContributionKind::GrandPotentialComposition:
      return "grand_potential_composition";
    case ContributionKind::GrandPotentialVariableComposition:
      return "grand_potential_variable_composition";
  }
  return "unknown";
}

/**
 * \brief Convert a grand-potential interpolation enum to its canonical label.
 * \param interpolation Interpolation scheme value.
 * \return Lower-case canonical label.
 */
inline const char* grandPotentialInterpolationName(
    GrandPotentialInterpolation interpolation) noexcept {
  switch (interpolation) {
    case GrandPotentialInterpolation::Cubic:
      return "cubic";
    case GrandPotentialInterpolation::Quintic:
      return "quintic";
    case GrandPotentialInterpolation::MultiPhaseSwitch:
      return "multi_phase_switch";
  }
  return "unknown";
}

/**
 * \brief Convert a law-backed derived kind enum to its canonical label.
 * \param kind Derived law kind value.
 * \return Lower-case canonical label.
 */
inline const char* derivedLawKindName(DerivedLawKind kind) noexcept {
  switch (kind) {
    case DerivedLawKind::GrandPotentialChemicalPotential:
      return "grand_potential_chemical_potential";
    case DerivedLawKind::GrandPotentialSwitchDenominator:
      return "grand_potential_switch_denominator";
    case DerivedLawKind::GrandPotentialWeightedOmega:
      return "grand_potential_weighted_omega";
  }
  return "unknown";
}

}  // namespace alouette::detail
