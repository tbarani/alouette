// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file FVOperator3D.h
 * \brief Host constant-coefficient 3D Cartesian mixed-boundary FV prototype.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/BoundaryGrid3D.h"
#include "alouette/core/Field.h"

#include <span>
#include <vector>

namespace alouette::core {

/**
 * \brief Host-only constant-coefficient 3D cell-centred finite-volume operator
 *        `(mass * I - D * lap) u` with six insulated/Dirichlet faces.
 *
 * Face numbering: `0: bottom (zmin)`, `1: top (zmax)`, `2: south (ymin)`,
 * `3: north (ymax)`, `4: left (xmin)`, `5: right (xmax)`. Uses non-wrapping
 * single-plane z-halos supporting `local_nz == 1`. This is a P5.4 feasibility
 * prototype pending separate design review before variable coefficients,
 * transforms, frontend exposure, or Device support.
 */
class FVOperator3D {
 public:
  /// Face index constants matching `docs/DESIGN_FV_3D_FEASIBILITY.md`.
  static constexpr int kFaceBottom = 0;  ///< `zmin` (`k = 0`).
  static constexpr int kFaceTop = 1;     ///< `zmax` (`k = nz - 1`).
  static constexpr int kFaceSouth = 2;   ///< `ymin` (`j = 0`).
  static constexpr int kFaceNorth = 3;   ///< `ymax` (`j = ny - 1`).
  static constexpr int kFaceLeft = 4;    ///< `xmin` (`i = 0`).
  static constexpr int kFaceRight = 5;   ///< `xmax` (`i = nx - 1`).
  static constexpr int kFaceCount = 6;   ///< Total box faces.

  /**
   * \brief Construct the constant-coefficient 3D FV operator.
   * \param grid        Distributed 3D z-slab boundary grid.
   * \param faces       Matching-axis face kinds and prescribed values.
   * \param diffusivity Finite non-negative scalar diffusivity `D >= 0`.
   * \throws std::invalid_argument On negative/non-finite diffusivity, invalid
   *         face kinds, non-finite face values, or non-zero values on insulated
   *         axes.
   */
  FVOperator3D(BoundaryGrid3D grid, BoundaryData3D faces, double diffusivity);

  /**
   * \brief Refuse singular steady solves (`D == 0` or all-Insulated null space).
   * \throws std::invalid_argument If steady `-D lap u = S` is singular.
   */
  void validateSteadySolvable() const;

  /**
   * \brief Apply `(mass * I - D * lap_hom) u` into `out` (`Field` overload).
   * \param mass Non-negative diagonal mass coefficient (`>= 0`, finite).
   * \param u    Input Host slab `(nx, ny, local_nz)`.
   * \param out  Distinct output Host slab `(nx, ny, local_nz)`.
   */
  void apply(double mass, const Field<double>& u, Field<double>& out) const;

  /**
   * \brief Apply `(mass * I - D * lap_hom) u` into `out` (span overload).
   * \param mass Non-negative diagonal mass coefficient (`>= 0`, finite).
   * \param u    Input span of length `nx * ny * local_nz`.
   * \param out  Distinct output span of length `nx * ny * local_nz`.
   */
  void apply(double mass, std::span<const double> u,
             std::span<double> out) const;

  /**
   * \brief Compute the diagonal of `(mass * I - D * lap_hom)` (`Field` overload).
   * \param mass Non-negative diagonal mass coefficient.
   * \param out  Output Host slab `(nx, ny, local_nz)`.
   */
  void diagonal(double mass, Field<double>& out) const;

  /**
   * \brief Compute the diagonal of `(mass * I - D * lap_hom)` (span overload).
   * \param mass Non-negative diagonal mass coefficient.
   * \param out  Output span of length `nx * ny * local_nz`.
   */
  void diagonal(double mass, std::span<double> out) const;

  /**
   * \brief Assemble the Dirichlet boundary forcing `b_bc` (`Field` overload).
   * \param out Output Host slab `(nx, ny, local_nz)`, overwritten.
   */
  void boundaryRhs(Field<double>& out) const;

  /**
   * \brief Assemble the Dirichlet boundary forcing `b_bc` (span overload).
   * \param out Output span of length `nx * ny * local_nz`, overwritten.
   */
  void boundaryRhs(std::span<double> out) const;

  /**
   * \brief Compute integrated outward flux `-D grad(u) . n_face` (`Field` overload).
   * \param face Face index in `0..5`.
   * \param u    Local Host slab `(nx, ny, local_nz)`.
   * \return Globally reduced outward flux across `face`.
   */
  double boundaryFluxOut(int face, const Field<double>& u) const;

  /**
   * \brief Compute integrated outward flux `-D grad(u) . n_face` (span overload).
   * \param face Face index in `0..5`.
   * \param u    Local span of length `nx * ny * local_nz`.
   * \return Globally reduced outward flux across `face`.
   */
  double boundaryFluxOut(int face, std::span<const double> u) const;

  /// \return Distributed 3D grid bound to this operator.
  const BoundaryGrid3D& grid() const noexcept { return grid_; }
  /// \return Six-face boundary data bound to this operator.
  const BoundaryData3D& faces() const noexcept { return faces_; }
  /// \return Constant diffusivity `D >= 0`.
  double diffusivity() const noexcept { return diffusivity_; }

 private:
  void checkHostSlab(const Field<double>& f, const char* label) const;
  void exchangeZHalos(std::span<const double> u) const;

  BoundaryGrid3D grid_;
  BoundaryData3D faces_;
  double diffusivity_{0.0};
  mutable std::vector<double> below_plane_;
  mutable std::vector<double> above_plane_;
};

}  // namespace alouette::core
