// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file PoreMigrationAffine.cxx
 * \brief Pore migration in UO2: communicator plumbing, geometry layout and
 *        affine held-gradient helpers.
 * \author Tommaso Barani
 */
#include "alouette/models/PoreMigration.h"
#include "PoreMigrationInternal.h"

#include "alouette/core/Collective.h"
#include "alouette/core/Runtime.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace alouette {

void* PoreMigration::guard_comm() const {
  // At CALL TIME, on purpose: an un-set model resolves exactly what the
  // pre-plumb path read, so the default behaviour is unchanged.
  return (mpi_comm_ != nullptr) ? mpi_comm_ : Runtime::mpi_comm();
}

void PoreMigration::set_mpi_comm(void* mpi_comm) { mpi_comm_ = mpi_comm; }

bool PoreMigration::affine_mode() const {
  return p_.evolve_temperature && p_.imposed_gradient != 0.0;
}

double PoreMigration::affine_temperature(double T_periodic,
                                         int local_j) const {
  // y = origin_y + (local_y0 + j) dy, and Theta = T - G (y - Ly/2). The
  // GLOBAL index is what makes every rank evaluate the same physical
  // coordinate (the M2 lesson); the affine offset is time-independent, so
  // d_t Theta == d_t T_periodic and the thermal rate needs no correction.
  return detail::affine_theta(p_.imposed_gradient, geometry_.origin_y,
                              geometry_.dy, geometry_.ly, geometry_.local_y0,
                              T_periodic, local_j);
}

void PoreMigration::require_affine_kernel(int ny, int nz, int dim,
                                          const char* what) const {
  if (!affine_mode()) {
    return;
  }
  // A uniform per-rank verdict, reduced before the cell loops: the failure is
  // normally identical on every rank, and even when it is not (a caller that
  // set the layout on one rank only) the reduction is what turns it into a
  // uniform refusal instead of the F07 hang.
  bool ok = true;
  std::string message;
  if (dim != 2) {
    // The LOCAL extent cannot see this: the solver keeps the GLOBAL
    // dimensionality in `FieldDerivatives::dim`, and a 3D grid split into
    // one-plane slabs has `nz == 1` on every rank (the audit-F01 lesson).
    ok = false;
    message =
        "the affine held-gradient mode is 2D only (a 3D GLOBAL grid was "
        "found: the derivatives' dim != 2, even though this rank's slab may "
        "be a single plane)";
  } else if (nz > 1) {
    ok = false;
    message =
        "the affine held-gradient mode is 2D only (a local nz > 1 was "
        "found)";
  } else if (!geometry_set_) {
    ok = false;
    message =
        "the affine held-gradient mode requires PoreMigration::set_geometry: "
        "the physical Theta cannot be formed from the periodic field alone";
  } else if (geometry_.ny != ny) {
    ok = false;
    message =
        "the caller's layout.ny (" + std::to_string(geometry_.ny) +
        ") disagrees with this rank's local y extent (" + std::to_string(ny) +
        "): the layout is caller-owned and a mismatch evaluates Theta at the "
        "wrong physical coordinate";
  }
  const std::string refusal = core::collective_failure(
      ok, std::string("pore-migration: ") + what + ": " + message,
      guard_comm());
  if (!refusal.empty()) {
    throw std::runtime_error(refusal);
  }
}

void PoreMigration::set_geometry(const PoreGeometryLayout& layout) {
  if (!std::isfinite(layout.origin_y)) {
    throw std::invalid_argument(
        "PoreMigration::set_geometry: origin_y must be finite");
  }
  if (!(layout.ly > 0.0) || !std::isfinite(layout.ly)) {
    throw std::invalid_argument(
        "PoreMigration::set_geometry: ly must be positive and finite");
  }
  if (!(layout.dy > 0.0) || !std::isfinite(layout.dy)) {
    throw std::invalid_argument(
        "PoreMigration::set_geometry: dy must be positive and finite");
  }
  if (layout.ny <= 0) {
    throw std::invalid_argument(
        "PoreMigration::set_geometry: ny must be positive");
  }
  if (layout.local_y0 < 0) {
    throw std::invalid_argument(
        "PoreMigration::set_geometry: local_y0 must be non-negative");
  }
  const bool same =
      geometry_set_ &&
      layout.origin_y == geometry_.origin_y && layout.dy == geometry_.dy &&
      layout.ly == geometry_.ly && layout.local_y0 == geometry_.local_y0 &&
      layout.ny == geometry_.ny;
  if (geometry_set_ && !same) {
    throw std::invalid_argument(
        "PoreMigration::set_geometry: a DIFFERENT layout was already set ON "
        "THIS MODEL (the geometry is caller-owned and fixed for the run; a "
        "re-set with a different y origin would silently change the physical "
        "temperature this model evaluates. This is a per-model check: the "
        "setter cannot see any other rank's layout)");
  }
  geometry_ = layout;
  geometry_set_ = true;
}

bool PoreMigration::has_geometry() const { return geometry_set_; }

}  // namespace alouette
