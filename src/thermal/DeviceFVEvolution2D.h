// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file DeviceFVEvolution2D.h
 * \brief Portable Kokkos resident 2D mixed-boundary FV evolution solver.
 * \author Tommaso Barani
 */
#pragma once

#include "DeviceBoundaryConduction.h"
#include "../core/DevicePhysicalRows.h"
#include "../core/ExecSpace.h"
#include "../core/FieldOps.h"
#include "alouette/core/BoundaryFaces.h"
#include "alouette/core/BoundaryGrid.h"
#include "alouette/core/ScalarExpr.h"

namespace alouette::detail {

/**
 * \brief Resident 2D cell-centred mixed-boundary finite-volume evolution engine
 *        solving `(mass * I - div(D grad .)) u_next = mass * u_prev + R + b_bc`.
 *
 * Supports all four matching-axis boundary combinations (Insulated/Dirichlet on
 * x and y) and non-negative cell diffusivity `D >= 0` with harmonic interior
 * face conductances. Uses non-wrapping row halos via `PhysicalRows<Exec>` and
 * volume-weighted Jacobi-preconditioned CG with true-residual verification.
 *
 * \tparam Exec Kokkos execution space (`HostExec` or `DeviceExec`).
 */
template <class Exec>
class FVEvolution2D {
 public:
  /**
   * \brief Construct reusable resident buffers and halo exchange state.
   * \param grid      Distributed 2D cell-centred boundary grid.
   * \param transport MPI buffer location (`Staged` default; `Aware` opt-in).
   */
  explicit FVEvolution2D(const core::BoundaryGrid& grid,
                         DeviceTransport transport = DeviceTransport::Staged);

  /**
   * \brief Cache a resident non-negative diffusivity field and rebuild faces.
   * \param diffusivity Resident slab `(nx, local_ny, 1)` with finite `D >= 0`.
   * \param faces       Matching-axis boundary kinds and prescribed values.
   */
  void setDiffusivity(const Field<double>& diffusivity,
                      const core::BoundaryData& faces);

  /**
   * \brief Fill a uniform non-negative diffusivity directly on `Exec`.
   * \param constant_D Finite non-negative diffusivity value.
   * \param faces      Matching-axis boundary kinds and prescribed values.
   */
  void setDiffusivityConstant(double constant_D,
                              const core::BoundaryData& faces);

  /**
   * \brief Evaluate a 1-variable `CompiledExpr` pointwise on resident `u`.
   * \param expr Compiled scalar expression accepting one input variable (`u`).
   * \param u    Resident slab `(nx, local_ny, 1)`.
   * \param faces Matching-axis boundary kinds and prescribed values.
   */
  void evaluateDiffusivityExpr(const CompiledExpr& expr, const Field<double>& u,
                               const core::BoundaryData& faces);

  /**
   * \brief Solve one backward-Euler FV step with Jacobi-preconditioned CG.
   *
   * On convergence and collective finiteness verification, writes `u_next`.
   * Leaves `u_next` unchanged on any refusal or breakdown.
   *
   * \param u_prev   Resident previous-step slab `(nx, local_ny, 1)`.
   * \param reaction Optional resident volumetric reaction slab, or null for 0.
   * \param mass_val Positive finite mass coefficient `c / dt`.
   * \param faces    Matching-axis boundary kinds and prescribed values.
   * \param u_next   Resident destination slab (may alias `u_prev`).
   * \param max_iter Maximum PCG iterations (`>= 1`).
   * \param rtol     Relative residual tolerance (`>= 0`, finite).
   * \param atol     Absolute residual floor (`> 0`, finite).
   * \return Accepted PCG iteration count, residual norm, and RHS norm.
   */
  BoundaryConductionReport solveStep(const Field<double>& u_prev,
                                     const Field<double>* reaction,
                                     double mass_val,
                                     const core::BoundaryData& faces,
                                     Field<double>& u_next, int max_iter,
                                     double rtol, double atol);

  /**
   * \brief Compute the integrated outward flux `-D grad(u) . n` over one face.
   * \param face  Face index: `0` bottom, `1` top, `2` left, `3` right.
   * \param u     Resident slab `(nx, local_ny, 1)`.
   * \param faces Matching-axis boundary kinds and prescribed values.
   * \return Globally reduced outward heat/mass flux.
   */
  double boundaryFluxOut(int face, const Field<double>& u,
                         const core::BoundaryData& faces) const;

  /**
   * \brief Integrate a resident slab over the global 2D domain (`hx * hy * sum`).
   * \param f Resident slab `(nx, local_ny, 1)`.
   * \return Globally reduced domain integral.
   */
  double integrateField(const Field<double>& f) const;

  /// \return Cached resident diffusivity field.
  const Field<double>& diffusivity() const noexcept { return d_; }

 private:
  using View = RealView<Exec>;

  void checkField(const Field<double>& field, const char* label) const;
  void validateFaces(const core::BoundaryData& faces) const;
  void exchangeAndBuildWeights(const core::BoundaryData& faces,
                               bool uniform_constant, double const_val);
  void applyOperator(const Field<double>& in, double mass_val,
                     Field<double>& out);
  double inner(const Field<double>& a, const Field<double>& b) const;

  core::BoundaryGrid grid_;
  Field<double> d_;
  Field<double> rhs_;
  Field<double> x_;
  Field<double> res_;
  Field<double> z_;
  Field<double> p_;
  Field<double> ap_;
  Field<double> diag_;
  View k_halos_;
  View u_halos_;
  View w_west_;
  View w_south_;
  View w_north_halo_;
  View w_bc_;
  PhysicalRows<Exec> rows_;
  core::BoundaryData cached_faces_{};
  bool has_d_{false};
};

extern template class FVEvolution2D<HostExec>;
#ifdef ALOUETTE_HAVE_GPU
extern template class FVEvolution2D<DeviceExec>;
/// Convenience alias for the Device 2D FV evolution engine.
using DeviceFVEvolution2D = FVEvolution2D<DeviceExec>;
#endif

}  // namespace alouette::detail
