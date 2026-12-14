// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file FieldOps.h
 * \brief Internal Kokkos operations on owning fields (Host and Device).
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/Field.h"

#include <array>

#ifdef ALOUETTE_HAVE_GPU
#include <Kokkos_Core.hpp>
#include <cufft.h>

namespace alouette { class CudaFft; }
namespace alouette::homogenization::thermal { class GreenOperator; class ThermalCell; }
namespace alouette::homogenization::mechanics { class GreenOperator; class MechanicsCell; class IsotropicLaw; }
namespace alouette::homogenization::composite { class PhaseFieldMap; class LaminateLaw; }
#endif

namespace alouette::detail {

/// Internal portable field operations (Host and Device); no device pointer escapes.
class FieldOps {
 public:
  /**
   * \brief Overwrite a field in its resident memory space.
   * \param field Field to fill, with no active staging lease.
   * \param value Value to assign to each cell.
   */
  static void fill(Field<double>& field, double value);

  /**
   * \brief Compute y += alpha * x in the resident memory space. Aliasing is supported.
   * \param y Destination field, with no active staging lease.
   * \param alpha Multiplier.
   * \param x Source field of the same shape and residency.
   */
  static void axpy(Field<double>& y, double alpha, const Field<double>& x);

  /**
   * \brief Reduce squares on the local slab; no MPI reduction is performed.
   * \param field Field to read, with no active staging lease.
   * \return The local sum of squares (zero on an empty slab).
   */
  static double sum_squares(const Field<double>& field);

  /// \brief Overwrite y with x + beta*y; aliasing is supported.
  /// \param y Destination and, when beta is nonzero, input.
  /// \param x Source of the same shape and residency.
  /// \param beta Coefficient on the previous destination.
  static void combine(Field<double>& y, const Field<double>& x, double beta);

  /// \brief Compute a rank-local dot product.
  /// \param x Left operand.
  /// \param y Right operand.
  /// \return The inner product, without MPI reduction.
  static double dot(const Field<double>& x, const Field<double>& y);

  /// \brief Compute two rank-local dot products against the same left operand.
  /// \param x Left operand.
  /// \param y First right operand.
  /// \param z Second right operand.
  /// \return The two products, without MPI reduction.
  static std::array<double, 2> dot_pair(const Field<double>& x, const Field<double>& y,
                                        const Field<double>& z);

  /// \brief Check all local entries for finiteness.
  /// \param x Field to inspect.
  /// \return True if every entry is finite.
  static bool finite(const Field<double>& x);

  /// \brief Rank-local extrema, treating any nonpositive or nonfinite entry as zero.
  /// \param x Field to inspect.
  /// \return Minimum and maximum.
  static std::array<double, 2> positive_extrema(const Field<double>& x);

  /// \brief Sum a field on this rank.
  /// \param x Field to sum.
  /// \return Sum (not globally reduced).
  static double sum(const Field<double>& x);

  /// \brief Overwrite a nonempty spectrum's first value.
  /// \param spectrum Complex spectrum field.
  /// \param dc Real DC coefficient.
  static void set_dc(Field<std::complex<double>>& spectrum, double dc);

#ifdef ALOUETTE_HAVE_GPU
 private:
  // Legacy CUDA bridge for subsystems not yet collapsed in Phase 4 (Slices 2-6).
  // New/unified code uses FieldAccess.h directly.
  friend class ::alouette::CudaFft;
  friend class ::alouette::homogenization::thermal::GreenOperator;
  friend class ::alouette::homogenization::thermal::ThermalCell;
  friend class ::alouette::homogenization::mechanics::GreenOperator;
  friend class ::alouette::homogenization::mechanics::MechanicsCell;
  friend class ::alouette::homogenization::mechanics::IsotropicLaw;
  friend class ::alouette::homogenization::composite::PhaseFieldMap;
  friend class ::alouette::homogenization::composite::LaminateLaw;
  friend struct CudaThermodynamics;
  friend struct ThermalHooks;
  friend struct FissionHooks;
  friend struct PoreHooks;
  friend class CudaStep;
  friend class CudaBoundaryStencil;
  friend class CudaBoundaryConduction;
  friend class CudaRealTransform;
  friend class CudaFlexibleGmres;
  friend class CudaJointPoreOperator;
  friend class CudaBoundaryPore;
  using View = Kokkos::View<double*, Kokkos::DefaultExecutionSpace::memory_space>;
  using ComplexView = Kokkos::View<cufftDoubleComplex*, Kokkos::DefaultExecutionSpace::memory_space>;
  static void check(const Field<double>& field);
  static void check(const Field<std::complex<double>>& field);
  static View view(const Field<double>& field, bool preserve);
  static ComplexView view(const Field<std::complex<double>>& field, bool preserve);
  static void device_written(Field<double>& field) noexcept;
  static void device_written(Field<std::complex<double>>& field) noexcept;
#endif
};

}  // namespace alouette::detail
