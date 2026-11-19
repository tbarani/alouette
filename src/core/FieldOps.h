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
#include <Kokkos_Core.hpp>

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

 private:
  using View = Kokkos::View<double*, Kokkos::CudaSpace>;
  static View view(const Field<double>& field, bool preserve);
  static void device_written(Field<double>& field) noexcept;
};

}  // namespace alouette::detail
#endif
