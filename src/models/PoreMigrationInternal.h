// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file PoreMigrationInternal.h
 * \brief Internal Kokkos-portable derived-field and affine-temperature helpers
 *        shared across PoreMigration translation units.
 * \author Tommaso Barani
 */
#pragma once

#include "PoreConstitutive.h"

#include <Kokkos_Core.hpp>

namespace alouette::detail {

/**
 * \brief One cell's requested derived field, by name.
 *
 * The values match the Host `PoreMigration::derived_field` branches; "Theta"
 * is available only in affine mode.
 */
enum DerivedKind : int {
  kPsi = 0,
  kMu = 1,
  kTemperature = 2,
  kRhoEq = 3,
  kChi = 4,
  kMobility = 5,
  kRho = 6,
  kTheta = 7
};

/**
 * \brief Evaluate one derived field.
 * \param law Constitutive algebra.
 * \param kind Requested kind.
 * \param potential Whether field 2 is potential `psi` rather than `rho`.
 * \param phi Order parameter.
 * \param field_2 Conserved concentration `rho` or potential `psi`.
 * \param T Temperature [K], selected by the caller for the requested field.
 * \return The derived value, exactly as the Host branch computes it.
 */
KOKKOS_INLINE_FUNCTION double derived_value(const PoreConstitutive& law,
                                            int kind, bool potential,
                                            double phi, double field_2,
                                            double T) {
  switch (kind) {
    case kPsi:
      return potential ? field_2 : law.psi_of(phi, field_2, T);
    case kMu:
      return T * (potential ? field_2 : law.psi_of(phi, field_2, T));
    case kTemperature:
      return T;
    case kRhoEq:
      return law.rho_eq(phi, T);
    case kChi:
      return law.susceptibility(phi, T);
    case kMobility:
      return law.potential_mobility(phi, T);
    case kTheta:
      // Only meaningful in the affine mode, where T is Theta; the caller
      // (the derived hook) only selects this kind when affine is set.
      return T;
    default:
      return potential ? law.rho_of(phi, field_2, T) : field_2;
  }
}

/**
 * \brief The physical temperature at a cell, Host affine_temperature verbatim.
 * \param G Imposed mean gradient.
 * \param origin_y Global y origin of the layout.
 * \param dy Cell height.
 * \param ly Global length in y.
 * \param local_y0 This rank's first global row.
 * \param T_periodic The evolved periodic temperature field value.
 * \param local_j This cell's local y index.
 * \return Theta = T - G (origin_y + (local_y0 + local_j) dy - Ly/2).
 */
KOKKOS_INLINE_FUNCTION double affine_theta(double G, double origin_y, double dy,
                                           double ly, int local_y0,
                                           double T_periodic, int local_j) {
  const double y = origin_y +
                   static_cast<double>(local_y0 + local_j) * dy;
  return T_periodic - G * (y - 0.5 * ly);
}

}  // namespace alouette::detail
