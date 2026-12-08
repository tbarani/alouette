// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file FieldOps.h
 * \brief Internal synchronous CUDA operations on owning real fields.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/Field.h"

#ifdef ALOUETTE_HAVE_GPU
#include <array>
#include <Kokkos_Core.hpp>
#include <cufft.h>

namespace alouette { class CudaFft; }
namespace alouette::core { class Anderson; }
namespace alouette::homogenization::thermal { class GreenOperator; class ThermalCell; }
namespace alouette::homogenization::mechanics { class GreenOperator; class MechanicsCell; class IsotropicLaw; }
namespace alouette::homogenization::composite { class PhaseFieldMap; class LaminateLaw; }

namespace alouette::detail {

/// Internal CUDA real-field operations; no device pointer or view escapes.
class FieldOps {
 public:
  /**
   * \brief Overwrite a field on device, without uploading discarded edits.
   * \param field CUDA field to fill, with no active staging lease.
   * \param value Value to assign to each cell.
   */
  static void fill(Field<double>& field, double value);

  /**
   * \brief Compute y += alpha * x on device. Aliasing is supported.
   * \param y Destination CUDA field, with no active staging lease.
   * \param alpha Multiplier.
   * \param x Source CUDA field of the same shape, with no active staging lease.
   */
  static void axpy(Field<double>& y, double alpha, const Field<double>& x);

  /**
   * \brief Reduce squares on the local CUDA slab; no MPI reduction is performed.
   * \param field CUDA field to read, with no active staging lease.
   * \return The local sum of squares (zero on an empty slab).
   */
  static double sum_squares(const Field<double>& field);

  /// \brief Overwrite y with x + beta*y; aliasing is supported.
  /// \param y Destination and, when beta is nonzero, input.
  /// \param x Source of the same shape.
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
  /// \param x CUDA field.
  /// \return True if every entry is finite.
  static bool finite(const Field<double>& x);

  /// \brief Rank-local extrema, treating any nonpositive or nonfinite entry as zero.
  /// \param x Device field.
  /// \return Minimum and maximum.
  static std::array<double, 2> positive_extrema(const Field<double>& x);

  /// \brief Sum a field on this rank.
  /// \param x Device field.
  /// \return Sum (not globally reduced).
  static double sum(const Field<double>& x);

  /// \brief Overwrite a nonempty spectrum's first value.
  /// \param spectrum Device spectrum.
  /// \param dc Real DC coefficient.
  static void set_dc(Field<std::complex<double>>& spectrum, double dc);

 private:
  friend class ::alouette::CudaFft;
  friend class ::alouette::core::Anderson;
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
  using View = Kokkos::View<double*, Kokkos::CudaSpace>;
  using ComplexView = Kokkos::View<cufftDoubleComplex*, Kokkos::CudaSpace>;
  static void check(const Field<double>& field);
  static void check(const Field<std::complex<double>>& field);
  static View view(const Field<double>& field, bool preserve);
  static ComplexView view(const Field<std::complex<double>>& field, bool preserve);
  static void device_written(Field<double>& field) noexcept;
  static void device_written(Field<std::complex<double>>& field) noexcept;
};

}  // namespace alouette::detail
#endif
