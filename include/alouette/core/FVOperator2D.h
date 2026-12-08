// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file FVOperator2D.h
 * \brief Cell-centred 2D mixed-boundary finite-volume operator with cached faces.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/BoundaryFaces.h"
#include "alouette/core/BoundaryGrid.h"
#include "alouette/core/Field.h"
#include "alouette/core/SlabHalo2D.h"

#include <span>
#include <vector>

namespace alouette::core {

/**
 * \brief Harmonic-mean face conductance of two nonnegative cell coefficients.
 * \param a First cell coefficient.
 * \param b Second cell coefficient.
 * \return `2 * a * b / (a + b)` when `a + b > 0`, otherwise `0`.
 */
inline double harmonic_face(double a, double b) noexcept {
  const double s = a + b;
  return (s > 0.0) ? (2.0 * a * b / s) : 0.0;
}

/**
 * \brief Distributed 2D cell-centred finite-volume diffusion operator
 *        `mass * I - div(k grad .)` with insulated/Dirichlet faces.
 *
 * Exchanges conductivity halos once inside `set_conductivity` and caches the
 * resulting harmonic x- and y-face conductances (`face_x_`, `face_y_`), so
 * subsequent operator applications exchange only the iterate's y-halo.
 */
class FVOperator2D {
 public:
  /**
   * \brief Construct the operator on a distributed 2D rectangle.
   * \param grid  Cell-centred rectangle and communicator.
   * \param faces Per-axis face kinds and prescribed values.
   * \throws std::invalid_argument On invalid face kinds, non-finite face values,
   *         or non-zero prescribed values on an insulated axis.
   */
  FVOperator2D(BoundaryGrid grid, BoundaryData faces);

  /**
   * \brief Cache the per-cell coefficient field and precompute harmonic faces.
   * \param k          Local Host slab `(nx, local_ny, 1)`.
   * \param allow_zero If true, allow zero coefficients (e.g. vanishing mobility);
   *                   if false, require strictly positive coefficients.
   * \throws std::invalid_argument On shape/residency mismatch or invalid values,
   *         coordinated collectively across ranks.
   */
  void set_conductivity(const Field<double>& k, bool allow_zero = false);

  /**
   * \brief Cache per-cell coefficients from a contiguous local slab span.
   * \param k          Contiguous `(nx * local_ny)` x-fastest local slab.
   * \param allow_zero If true, allow zero coefficients; if false, require strictly positive.
   * \throws std::invalid_argument On length mismatch or invalid values,
   *         coordinated collectively across ranks.
   */
  void set_conductivity(std::span<const double> k, bool allow_zero = false);

  /**
   * \brief Apply `(mass * I + A_hom) u` into `out` (`Field` overload).
   * \param mass Optional diagonal mass slab `(nx, local_ny, 1)`, or `nullptr` for zero mass.
   * \param u    Input Host slab `(nx, local_ny, 1)`.
   * \param out  Distinct output Host slab `(nx, local_ny, 1)`.
   * \throws std::invalid_argument If conductivity is unset, shapes/residencies mismatch,
   *         or `out` aliases `u`.
   */
  void apply(const Field<double>* mass, const Field<double>& u, Field<double>& out) const;

  /**
   * \brief Apply `(mass * I + A_hom) u` into `out` (span overload).
   * \param mass Optional diagonal mass span of length `nx * local_ny` (empty for zero mass).
   * \param u    Input span of length `nx * local_ny`.
   * \param out  Distinct output span of length `nx * local_ny`.
   * \throws std::invalid_argument If conductivity is unset, lengths mismatch,
   *         or `out` aliases `u`.
   */
  void apply(std::span<const double> mass, std::span<const double> u,
             std::span<double> out) const;

  /**
   * \brief Extract the diagonal of `(mass * I + A_hom)` (`Field` overload).
   * \param mass Optional diagonal mass slab `(nx, local_ny, 1)`, or `nullptr` for zero mass.
   * \param out  Output Host slab `(nx, local_ny, 1)`.
   */
  void diagonal(const Field<double>* mass, Field<double>& out) const;

  /**
   * \brief Extract the diagonal of `(mass * I + A_hom)` (span overload).
   * \param mass Optional diagonal mass span (empty for zero mass).
   * \param out  Output span of length `nx * local_ny`.
   */
  void diagonal(std::span<const double> mass, std::span<double> out) const;

  /**
   * \brief Assemble the Dirichlet boundary right-hand side `b_bc` (`Field` overload).
   * \param out Output Host slab `(nx, local_ny, 1)`, overwritten.
   */
  void boundary_rhs(Field<double>& out) const;

  /**
   * \brief Assemble the Dirichlet boundary right-hand side `b_bc` (span overload).
   * \param out Output span of length `nx * local_ny`, overwritten.
   */
  void boundary_rhs(std::span<double> out) const;

  /**
   * \brief Evaluate the 1D linear Dirichlet lift on the local slab (`Field` overload).
   * \param ell Output Host slab `(nx, local_ny, 1)`.
   * \throws std::invalid_argument If `faces().x_faces == faces().y_faces`.
   */
  void evaluate_lift(Field<double>& ell) const;

  /**
   * \brief Evaluate the 1D linear Dirichlet lift on the local slab (span overload).
   * \param ell Output span of length `nx * local_ny`.
   * \throws std::invalid_argument If `faces().x_faces == faces().y_faces`.
   */
  void evaluate_lift(std::span<double> ell) const;

  /**
   * \brief Compute the integrated outward flux `-k grad(u) . n_face` over one face.
   * \param face Face index: `0` bottom, `1` top, `2` left, `3` right.
   * \param u    Local Host slab `(nx, local_ny, 1)`.
   * \return Globally reduced integrated outward flux.
   * \throws std::invalid_argument On invalid face index, unset conductivity, or shape mismatch.
   */
  double boundary_flux_out(int face, const Field<double>& u) const;

  /**
   * \brief Compute the integrated outward flux `-k grad(u) . n_face` over one face (span overload).
   * \param face Face index: `0` bottom, `1` top, `2` left, `3` right.
   * \param u    Local span of length `nx * local_ny`.
   * \return Globally reduced integrated outward flux.
   * \throws std::invalid_argument On invalid face index, unset conductivity, or length mismatch.
   */
  double boundary_flux_out(int face, std::span<const double> u) const;

  /// \return The distributed grid bound to this operator.
  const BoundaryGrid& grid() const noexcept { return grid_; }
  /// \return The face configuration bound to this operator.
  const BoundaryData& faces() const noexcept { return faces_; }
  /// \return True after `set_conductivity` has succeeded.
  bool has_conductivity() const noexcept { return has_k_; }
  /// \return Cached x-face harmonic conductances (length `nx * local_ny`).
  const std::vector<double>& face_x() const noexcept { return face_x_; }
  /// \return Cached y-face harmonic conductances (length `nx * (local_ny + 1)`).
  const std::vector<double>& face_y() const noexcept { return face_y_; }
  /// \return Cached cell conductivity values (length `nx * local_ny`).
  const std::vector<double>& conductivity() const noexcept { return k_; }

 private:
  void check_host_slab(const Field<double>& f, const char* what) const;

  BoundaryGrid grid_;
  BoundaryData faces_;
  SlabHaloExchanger2D exchanger_;
  std::vector<double> k_;
  std::vector<double> face_x_;
  std::vector<double> face_y_;
  SlabHaloBuffer k_halo_;
  bool has_k_ = false;
};

}  // namespace alouette::core
